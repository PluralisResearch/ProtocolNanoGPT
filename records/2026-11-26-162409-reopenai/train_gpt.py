"""
train_gpt.py

Upgraded for Protocol NanoGPT:
- 16L x 768D (stage layers: 2,2,2,2,2,2,3,1) + Smear + Bigram + Stage0/Stage7 Value Embeddings + Stage7 MTP
- XSA + Attention Sigmoid Gate + ResFormer v0 residual + Zero-init
- Learned K=128 boundary bottleneck + 16x16 Block-WHT + 4-bit fwd / 4-bit (or 3-bit) SR bwd
- ContinuousAsync1F1B (M=8, 5-step async blocks) + FRESCO orthogonal update projection
- AnvilNorMuon (5-step Polar Express + NorMuon row-norm + Twin-rail + Cautious WD) + Tail EMA
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # CPU checks use the equivalent PyTorch implementation.


########################################
#              Dataloader              #
########################################

# ===== FROZEN: the dataloader — do not edit between these markers =====
def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024):
    files = sorted(Path.cwd().glob(filename_pattern))
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos:][:batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)
# ===== END FROZEN =====


########################################
#          Hyperparams & Wire          #
########################################

WIRE_DIM = 128                 # bottleneck dimension across stage boundaries (multiple of 16)
FWD_BITS = 4                   # forward quantization bitwidth (4 -> 66 B/tok)
BWD_BITS = 4                   # bidirectional payload: 4 -> 132 B/tok, 3 -> 116 B/tok
PAYLOAD_BF16_DIM = 33          # max(66, 66) / 2 = 33 bf16 elements = 66 bytes/token container
ASYNC_BLOCK_STEPS = 5          # 5 divides val_step_freq 10, 25, 125 cleanly
FRESCO_RANK = 8                # low-rank activation subspace dimension for FRESCO
FRESCO_UPDATE_EVERY = 8        # refresh each block's basis once per eight training microbatches
HEAD_LOSS_CHUNK = 4096         # local tokens per output-loss tile; no extra wire messages
FUSED_HEAD_LOSS = True         # False restores checkpointed CE for comparisons
MTP_SAMPLE_DIVISOR = 4         # 4: random quarter of valid positions; 1: full MTP
STAGE_LAYERS = [2, 2, 2, 2, 2, 2, 3, 1]


########################################
#             Architecture             #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x):
        b = self.bias.type_as(x) if self.bias is not None else None
        return F.linear(x, self.weight.type_as(x), b)

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

@torch.compiler.disable
def _update_fresco_basis(q_basis: Tensor, x: Tensor):
    """Maintain top-r orthonormal basis of recent input activations for FRESCO."""
    with torch.no_grad():
        flat = x.detach().reshape(-1, x.size(-1))
        step = max(1, flat.size(0) // 256)
        sub = flat[::step][:256].float()
        if sub.size(0) == 0:
            return
        # 1-step subspace iteration
        z = sub @ q_basis.float()          # [N, r]
        sketch = sub.t() @ z               # [D, r]
        mixed = 0.9 * q_basis.float() + 0.1 * (sketch / (sketch.norm() + 1e-6))
        q_new, _ = torch.linalg.qr(mixed, mode="reduced")
        q_basis.copy_(q_new.type_as(q_basis))

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim, bias=False)
        self.k = Linear(dim, hdim, bias=False)
        self.v = Linear(dim, hdim, bias=False)
        self.proj = Linear(hdim, dim, bias=False)
        self.attn_gate = Linear(16, self.num_heads, bias=True)
        self.ve_gate = Linear(16, self.num_heads, bias=True)
        self.v_res_lambda = nn.Parameter(torch.tensor(0.2))
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor, v0: Tensor = None, ve: Tensor = None):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)

        # Stage-local ResFormer value residual
        if v0 is not None:
            lam = torch.sigmoid(self.v_res_lambda).type_as(v)
            v = (1 - lam) * v + lam * v0
        v_raw = v

        # Optional Value Embedding injection (Stage 0 and Stage 7)
        if ve is not None:
            ve_heads = ve.view(B, T, self.num_heads, self.head_dim)
            vg = 2.0 * torch.sigmoid(self.ve_gate(x[..., :16])).unsqueeze(-1)
            v = v + vg.type_as(v) * ve_heads.type_as(v)

        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            scale=0.12, is_causal=True
        ).transpose(1, 2)

        # Exclusive Self-Attention (XSA): remove self-value projection
        v_dir = F.normalize(v.float(), dim=-1, eps=1e-6).type_as(y)
        y = y - (y * v_dir).sum(dim=-1, keepdim=True) * v_dir

        # Sigmoid attention output gate (suppresses attention sinks / outliers)
        ag = torch.sigmoid(self.attn_gate(x[..., :16]) + 1.0).unsqueeze(-1)
        y = (y * ag.type_as(y)).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.proj(y), v_raw

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim, bias=False)
        self.proj = Linear(hdim, dim, bias=False)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.resid_lambda = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("fresco_q_attn", torch.linalg.qr(torch.randn(dim, FRESCO_RANK))[0].bfloat16())
        self.register_buffer("fresco_q_mlp", torch.linalg.qr(torch.randn(dim, FRESCO_RANK))[0].bfloat16())

    def forward(self, x: Tensor, v0: Tensor = None, ve: Tensor = None, refresh_fresco: bool = False):
        xn1 = self.norm1(x)
        if self.training and refresh_fresco:
            _update_fresco_basis(self.fresco_q_attn, xn1)
        a_out, v_raw = self.attn(xn1, v0=v0, ve=ve)
        x = self.resid_lambda.type_as(x) * x + a_out
        xn2 = self.norm2(x)
        if self.training and refresh_fresco:
            _update_fresco_basis(self.fresco_q_mlp, xn2)
        x = x + self.mlp(xn2)
        return x, v_raw

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.bigram_embed = nn.Embedding(vocab_size, 64).bfloat16()
        self.ve_embed_first = nn.Embedding(vocab_size, 64).bfloat16()
        self.ve_embed_last = nn.Embedding(vocab_size, 64).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size, bias=False)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)


########################################
#             Pipeline wire            #
########################################

_WHT16_CACHE = {}

def _get_wht16(device: torch.device) -> Tensor:
    h = _WHT16_CACHE.get(device)
    if h is None:
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        for _ in range(4):  # 2^4 = 16
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = (h / 4.0).bfloat16()
        _WHT16_CACHE[device] = h
    return h

def _apply_block_wht16(t: Tensor) -> Tensor:
    # t: [..., WIRE_DIM], WIRE_DIM must be divisible by 16
    H = _get_wht16(t.device).type_as(t)
    orig_shape = t.shape
    return (t.view(*orig_shape[:-1], -1, 16) @ H).view(orig_shape)

def encode(x: Tensor) -> Tensor:
    """In-graph normalization before boundary quantization."""
    return F.rms_norm(x, (x.size(-1),))

def decode(x: Tensor) -> Tensor:
    """In-graph identity on receive (followed by learned dec_proj in GPTStage)."""
    return x

def _bytes_per_token(bits: int) -> int:
    # WIRE_DIM coords * bits / 8 + 2 bytes FP16 absmax scale
    return (WIRE_DIM * bits) // 8 + 2

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Block-16 Walsh-Hadamard transform + 4-bit RTN fwd / 4-or-3-bit Stochastic Rounding bwd."""
    bits = BWD_BITS if backward else FWD_BITS
    B, T, D = t.shape
    assert D == WIRE_DIM and D % 16 == 0

    rot = _apply_block_wht16(t.detach())
    flat = rot.reshape(B * T, D).float()
    absmax = flat.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)  # [N, 1]
    scale_fp16 = absmax.squeeze(-1).to(torch.float16)

    qmax = (1 << bits) - 1
    half = qmax * 0.5
    normed = (flat / absmax) * half + half
    if backward:
        normed = normed + torch.empty_like(normed).uniform_(-0.5, 0.5)
    q = normed.round().clamp(0, qmax).to(torch.uint8)  # [N, D]

    if bits == 4:
        packed_codes = q[:, 0::2] | (q[:, 1::2] << 4)  # [N, D // 2]
    elif bits == 3:
        g = q.view(B * T, D // 8, 8)
        b0 = g[..., 0] | (g[..., 1] << 3) | ((g[..., 2] & 3) << 6)
        b1 = (g[..., 2] >> 2) | (g[..., 3] << 1) | (g[..., 4] << 4) | ((g[..., 5] & 1) << 7)
        b2 = (g[..., 5] >> 1) | (g[..., 6] << 2) | (g[..., 7] << 5)
        packed_codes = torch.stack([b0, b1, b2], dim=-1).view(B * T, -1)  # [N, D * 3 // 8]
    else:
        raise ValueError(f"Unsupported bits: {bits}")

    bpt = _bytes_per_token(bits)
    n_bytes = B * T * bpt
    payload = torch.zeros((B, T, PAYLOAD_BF16_DIM), dtype=torch.bfloat16, device=t.device)
    out_u8 = payload.view(torch.uint8).view(-1)[:n_bytes].view(B * T, bpt)
    out_u8[:, :2].copy_(scale_fp16.view(torch.uint8).view(B * T, 2))
    out_u8[:, 2:].copy_(packed_codes)
    return payload, n_bytes

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    B, T, D = shape
    bits = BWD_BITS if backward else FWD_BITS
    bpt = _bytes_per_token(bits)
    n_bytes = B * T * bpt

    in_u8 = payload.view(torch.uint8).view(-1)[:n_bytes].view(B * T, bpt)
    scale = in_u8[:, :2].contiguous().view(torch.float16).view(B * T, 1).float()
    codes = in_u8[:, 2:]

    if bits == 4:
        q = torch.empty((B * T, D), dtype=torch.uint8, device=payload.device)
        q[:, 0::2] = codes & 0x0F
        q[:, 1::2] = (codes >> 4) & 0x0F
    elif bits == 3:
        c = codes.view(B * T, D // 8, 3)
        b0, b1, b2 = c[..., 0], c[..., 1], c[..., 2]
        q = torch.empty((B * T, D // 8, 8), dtype=torch.uint8, device=payload.device)
        q[..., 0] = b0 & 7
        q[..., 1] = (b0 >> 3) & 7
        q[..., 2] = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
        q[..., 3] = (b1 >> 1) & 7
        q[..., 4] = (b1 >> 4) & 7
        q[..., 5] = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
        q[..., 6] = (b2 >> 2) & 7
        q[..., 7] = (b2 >> 5) & 7
        q = q.view(B * T, D)
    else:
        raise ValueError(f"Unsupported bits: {bits}")

    qmax = (1 << bits) - 1
    half = qmax * 0.5
    deq = ((q.float() - half) / half) * scale
    return _apply_block_wht16(deq.view(B, T, D).to(dtype))

# ===== FROZEN: the wire frame — do not edit between these markers =====
class _WirePack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t: Tensor):
        # compress activations -> (payload, count), sent to the NEXT stage
        ctx.meta = (t.shape, t.dtype)
        payload, n = pack(t, backward=False)
        return payload, torch.tensor([float(n)], dtype=torch.float64, device=t.device)

    @staticmethod
    def backward(ctx, g_payload: Tensor, g_used: Tensor):
        # decompress the activation gradients received FROM the next stage
        # (the meter already zeroed g_payload past g_used)
        return unpack(g_payload, ctx.meta, backward=True)

class _WireUnpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, payload: Tensor, used: Tensor, meta):
        # decompress the activations received FROM the previous stage
        # (`used` was already consumed by the meter: zero + bill)
        return unpack(payload, meta, backward=False)

    @staticmethod
    def backward(ctx, g: Tensor):
        # compress activation gradients -> (payload, count), sent to the PREVIOUS stage
        payload, n = pack(g, backward=True)   # the count travels as the gradient of `used`
        return payload, torch.tensor([float(n)], dtype=torch.float64, device=g.device), None

# Keep out of torch.compile: the compiler (Inductor) cannot generate code for byte-level
# dtype reinterpretation (view(torch.uint8) <-> view(torch.bfloat16)) or data-dependent sizes.
@torch.compiler.disable
def wire_pack(t: Tensor):
    return _WirePack.apply(t)

@torch.compiler.disable
def wire_unpack(x: Tensor, used: Tensor, meta) -> Tensor:
    return _WireUnpack.apply(x, used, meta)
# ===== END FROZEN =====


########################################
#           Pipeline stages            #
########################################

if triton is not None:
    @triton.jit
    def _softcap_ce_kernel(logits, targets, losses, VOCAB: tl.constexpr, BLOCK: tl.constexpr):
        """One row per program: full-vocabulary loss, then overwrite logits with dLogits."""
        row = tl.program_id(0)
        offsets = tl.arange(0, BLOCK)
        target = tl.load(targets + row)
        target_logit = tl.load(logits + row * VOCAB + target).to(tl.float32)
        target_cap = 15.0 * target_logit * tl.rsqrt(target_logit * target_logit + 225.0)
        sums = tl.full((BLOCK,), 0.0, tl.float32)
        # Softcap is bounded by [-15, 15], so a fixed max of 15 is stable.
        for part in range(tl.cdiv(VOCAB, BLOCK)):
            cols = part * BLOCK + offsets
            raw = tl.load(logits + row * VOCAB + cols, cols < VOCAB, other=0).to(tl.float32)
            capped = 15.0 * raw * tl.rsqrt(raw * raw + 225.0)
            sums += tl.where(cols < VOCAB, tl.exp(capped - 15.0), 0.0)
        denominator = tl.sum(sums, 0)
        tl.store(losses + row, tl.log(denominator) + 15.0 - target_cap)
        for part in range(tl.cdiv(VOCAB, BLOCK)):
            cols = part * BLOCK + offsets
            raw = tl.load(logits + row * VOCAB + cols, cols < VOCAB, other=0).to(tl.float32)
            inv = tl.rsqrt(raw * raw + 225.0)
            probability = tl.exp(15.0 * raw * inv - 15.0) / denominator
            # d(15*z / sqrt(z*z + 225))/dz = 3375 / (z*z + 225) ** 1.5
            grad = (probability - (cols == target).to(tl.float32)) * (3375.0 * inv * inv * inv)
            tl.store(logits + row * VOCAB + cols, grad, cols < VOCAB)


def _softcap_ce_loss_grad(logits: Tensor, targets: Tensor):
    if logits.is_cuda and triton is not None:
        losses = torch.empty(logits.size(0), dtype=torch.float32, device=logits.device)
        _softcap_ce_kernel[(logits.size(0),)](logits, targets, losses,
                                           VOCAB=logits.size(1), BLOCK=4096, num_warps=8)
        return losses.sum(), logits  # logits now contains dLogits, in the GEMM dtype.

    # Portable reference/fallback with the same softcap and derivative.
    raw = logits.float()
    inv = (raw.square() + 225.0).rsqrt()
    capped = 15.0 * raw * inv
    loss = F.cross_entropy(capped, targets, reduction="sum")
    grad = capped.softmax(-1)
    grad[torch.arange(targets.numel(), device=targets.device), targets] -= 1.0
    grad.mul_(3375.0 * inv * inv * inv)
    return loss, grad.to(logits.dtype)


class FusedLinearCE(torch.autograd.Function):
    """Compute tile gradients while logits are live; backward needs no head recomputation."""
    @staticmethod
    def forward(ctx, h, weight, targets, chunk_size):
        w = weight.to(h.dtype)
        grad_h = torch.empty_like(h) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        loss = h.new_zeros((), dtype=torch.float32)
        for start in range(0, targets.numel(), chunk_size):
            end = min(start + chunk_size, targets.numel())
            hc = h[start:end]
            logits = F.linear(hc, w)
            part, grad_logits = _softcap_ce_loss_grad(logits, targets[start:end])
            loss.add_(part)
            if grad_h is not None:
                torch.mm(grad_logits, w, out=grad_h[start:end])
            if grad_w is not None:
                if h.is_cuda and h.dtype in (torch.bfloat16, torch.float16):
                    torch.addmm(grad_w, grad_logits.t(), hc, out=grad_w, out_dtype=torch.float32)
                else:
                    grad_w.add_(torch.mm(grad_logits.t(), hc).float())
            del logits, grad_logits
        if grad_w is not None:
            grad_w = grad_w.to(weight.dtype)
        ctx.save_for_backward(grad_h, grad_w)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        grad_h, grad_w = ctx.saved_tensors
        return (grad_h * grad_output if grad_h is not None else None,
                grad_w * grad_output if grad_w is not None else None, None, None)


class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.refresh_fresco = False  # set outside compiled forward by the schedule
        dim = gpt.blocks[0].attn.q.in_features
        assert len(STAGE_LAYERS) == num_stages
        assert sum(STAGE_LAYERS) == len(gpt.blocks)
        start = sum(STAGE_LAYERS[:stage_index])
        end = start + STAGE_LAYERS[stage_index]
        self.blocks = nn.ModuleList(gpt.blocks[start:end])

        if self.is_first:
            self.embed = gpt.embed
            self.norm1 = gpt.norm1
            self.bigram_embed = gpt.bigram_embed
            self.bigram_proj = Linear(64, dim, bias=False)
            self.smear_lambda = nn.Parameter(torch.tensor(-2.0))
            self.ve_embed = gpt.ve_embed_first
            self.ve_proj = Linear(64, dim, bias=False)
        else:
            self.dec_proj = Linear(WIRE_DIM, dim, bias=False)
            self.wire_meta = ((mbs, 1024, WIRE_DIM), torch.bfloat16)

        if not self.is_last:
            self.enc_norm = RMSNorm(dim)
            self.enc_proj = Linear(dim, WIRE_DIM, bias=False)
        else:
            self.norm2 = gpt.norm2
            self.proj = gpt.proj
            self.ve_embed = gpt.ve_embed_last
            self.ve_proj = Linear(64, dim, bias=False)
            self.mtp_proj = Linear(dim, dim, bias=False)
            self.mtp_norm = RMSNorm(dim)
            self.register_buffer("mtp_weight", torch.tensor(0.20, dtype=torch.float32))

    def _loss_chunk(self, h: Tensor, targets: Tensor):
        logits = self.proj(h).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits, targets, reduction="sum")

    @torch.compiler.disable
    def _head_loss(self, h: Tensor, targets: Tensor):
        # Both paths stay on this GPU and retain at most one tile's logits.
        h = h.reshape(-1, h.size(-1))
        targets = targets.reshape(-1)
        if torch.is_grad_enabled() and FUSED_HEAD_LOSS:
            return FusedLinearCE.apply(h, self.proj.weight, targets, HEAD_LOSS_CHUNK)
        loss = h.new_zeros((), dtype=torch.float32)
        for start in range(0, targets.numel(), HEAD_LOSS_CHUNK):
            hc = h[start:start + HEAD_LOSS_CHUNK]
            tc = targets[start:start + HEAD_LOSS_CHUNK]
            if torch.is_grad_enabled():
                part = checkpoint(self._loss_chunk, hc, tc, use_reentrant=False,
                                  preserve_rng_state=False)
            else:
                part = self._loss_chunk(hc, tc)
            loss = loss + part
        return loss

    @torch.compiler.disable
    def _mtp_loss(self, h: Tensor, targets: Tensor):
        if MTP_SAMPLE_DIVISOR == 1:
            mtp_h = self.mtp_norm(self.mtp_proj(h[:, :-1]))
            return self._head_loss(mtp_h, targets[:, 1:])

        positions_per_seq = h.size(1) - 1
        num_positions = h.size(0) * positions_per_seq
        num_samples = max(1, num_positions // MTP_SAMPLE_DIVISOR)
        # Sample without replacement before the MTP projection and head loss.
        selected = torch.randperm(num_positions, device=h.device)[:num_samples]
        batch_idx = selected // positions_per_seq
        token_idx = selected % positions_per_seq
        mtp_h = self.mtp_norm(self.mtp_proj(h[batch_idx, token_idx]))
        sampled_targets = targets[batch_idx, token_idx + 1]
        # _head_loss returns a sum: inverse sampling probability preserves its expectation.
        return self._head_loss(mtp_h, sampled_targets) * (num_positions / num_samples)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        ve = None
        if self.is_first:
            tok = x
            x = self.embed(tok)
            # Smear: mix 1-token lookback right after embedding
            x_prev = F.pad(x[:, :-1], (0, 0, 1, 0))
            x = x + torch.sigmoid(self.smear_lambda).type_as(x) * x_prev
            # Hashed Bigram shortcut
            tok_prev = F.pad(tok[:, :-1], (1, 0), value=0)
            bigram_idx = ((tok_prev.to(torch.int64) * 1315423911 + tok.to(torch.int64)) & 0x7FFFFFFF) % 50304
            x = x + self.bigram_proj(self.bigram_embed(bigram_idx))
            x = self.norm1(x)
            ve = self.ve_proj(self.ve_embed(tok))
        else:
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x = self.dec_proj(decode(x))

        if self.is_last and targets is not None:
            # Reconstruct 99.9% of inputs causally from targets[:, :-1] (position 0 masked to 0)
            prev_tok = F.pad(targets[:, :-1], (1, 0), value=0)
            ve_raw = self.ve_proj(self.ve_embed(prev_tok))
            mask = torch.ones((prev_tok.size(0), prev_tok.size(1), 1), dtype=ve_raw.dtype, device=ve_raw.device)
            mask[:, 0] = 0
            ve = ve_raw * mask

        v0 = None
        for idx, blk in enumerate(self.blocks):
            blk_ve = ve if (ve is not None and (idx == 0 or self.is_last)) else None
            x, v_raw = blk(x, v0=v0, ve=blk_ve, refresh_fresco=self.refresh_fresco)
            if idx == 0:
                v0 = v_raw

        if self.is_last:
            if targets is None:
                return self.proj(self.norm2(x)).sum() * 0.0
            h = self.norm2(x)
            loss = self._head_loss(h, targets)
            if self.training and h.size(1) > 1:
                mtp_loss = self._mtp_loss(h, targets)
                loss = loss + self.mtp_weight.float() * mtp_loss
            return loss

        x = encode(self.enc_proj(self.enc_norm(x)))
        # ===== FROZEN: the wire send — do not edit this line =====
        return wire_pack(x)
        # ===== END FROZEN =====

# ===== FROZEN: the meter — do not edit between these markers =====
WAN_MODE = os.environ.get("WAN_MODE", "off")
assert WAN_MODE in ("on", "off"), f"WAN_MODE must be 'on' or 'off', got {WAN_MODE!r}"
LINK_BANDWIDTH = 200e6
LINK_LATENCY = 0.05
simulating = WAN_MODE == "on"
TARGET_LOSS = 3.276

class SimPipelineStage(PipelineStage):
    """Receiver-side link simulation, schedule-agnostic via the overridden _retrieve_recv_* methods. A message ending in a 1D float64 counts vector is a frame: the meter zeroes each payload past its count and bills only the counts (_billable), so under-declaring destroys the sender's own data. Each message carries an 8-byte sent_at stamp so the delay is billed from the sender's clock, letting compute and communication overlap on the receive side."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arrives_at = 0.0     # wall clock at which the last message on this rank's inbound wire lands
        self.sent_at = {}         # chunk key -> float64[1] CUDA buffer holding the sender's wall clock
        self.wire_bits = 0        # payload bits billed against this rank's inbound wire

    def _with_sent_at(self, ops, key=None):
        if simulating and ops:
            t = (torch.tensor([time.time()], dtype=torch.float64, device=self.device) if key is None
                 else self.sent_at.setdefault(key, torch.empty(1, dtype=torch.float64, device=self.device)))
            ops = ops + [dist.P2POp(ops[0].op, t, group=self.group, group_peer=ops[0].group_peer)]
        return ops

    def get_fwd_send_ops(self, fwd_chunk_id):
        return self._with_sent_at(super().get_fwd_send_ops(fwd_chunk_id))

    def get_bwd_send_ops(self, bwd_chunk_id):
        return self._with_sent_at(super().get_bwd_send_ops(bwd_chunk_id))

    def get_fwd_recv_ops(self, fwd_chunk_id):
        return self._with_sent_at(super().get_fwd_recv_ops(fwd_chunk_id), ("f", fwd_chunk_id))

    def get_bwd_recv_ops(self, bwd_chunk_id):
        return self._with_sent_at(super().get_bwd_recv_ops(bwd_chunk_id), ("b", bwd_chunk_id))

    def _billable(self, tensors):
        framed = (len(tensors) >= 2 and tensors[-1] is not None
                  and tensors[-1].dtype == torch.float64 and tensors[-1].ndim == 1
                  and tensors[-1].numel() == len(tensors) - 1)
        if not framed:
            return sum(t.element_size() * t.numel() for t in tensors if t is not None)
        *slots, used = tensors
        with torch.no_grad():
            counts = used.detach().to(torch.int64).tolist()
            total = used.numel() * used.element_size()
            for t, k in zip(slots, counts):
                if t is None:
                    continue
                flat = t.detach().view(torch.uint8).view(-1)
                k = min(max(int(k), 0), flat.numel())
                flat[k:].zero_()   # destroy every byte past the declared count: only billed bytes are readable
                total += k
        return total

    def add_delay(self, nbytes, key):
        evt = torch.cuda.Event(); evt.record(); evt.synchronize()   # payload and sent_at have landed
        total_bits = 8 * nbytes
        self.wire_bits += total_bits
        sent_at = self.sent_at.pop(key).item() if key in self.sent_at else time.time()
        starts_at = max(self.arrives_at, sent_at)        # data is ready AND the wire is free
        self.arrives_at = starts_at + total_bits / LINK_BANDWIDTH + LINK_LATENCY
        time.sleep(max(0.0, self.arrives_at - time.time()))

    def _retrieve_recv_activations(self, fwd_chunk_id):
        acts = super()._retrieve_recv_activations(fwd_chunk_id)
        nbytes = self._billable(list(acts))
        if simulating:
            self.add_delay(nbytes, ("f", fwd_chunk_id))
        return acts

    def _retrieve_recv_grads(self, bwd_chunk_id):
        grads = super()._retrieve_recv_grads(bwd_chunk_id)
        nbytes = self._billable(list(grads))
        if simulating:
            self.add_delay(nbytes, ("b", bwd_chunk_id))
        return grads

    def forward_one_chunk(self, fwd_chunk_id, *args, **kwargs):
        out = super().forward_one_chunk(fwd_chunk_id, *args, **kwargs)
        if simulating:
            # 1F1B's mixed send/recv batching stalls the pipe without this
            evt = torch.cuda.Event(); evt.record(); evt.synchronize()
        return out

    def backward_one_chunk(self, bwd_chunk_id, *args, **kwargs):
        out = super().backward_one_chunk(bwd_chunk_id, *args, **kwargs)
        if simulating:
            evt = torch.cuda.Event(); evt.record(); evt.synchronize()
        return out

# ===== END FROZEN =====


########################################
#   Continuous Async 1F1B Schedule     #
########################################

class ContinuousAsync1F1B:
    """
    Directly drives SimPipelineStage with pre-allocated stage infra slots,
    then runs continuous async 1F1B blocks of `block_steps` steps.
    """
    def __init__(self, stage: SimPipelineStage, n_microbatches: int, block_steps: int,
                 rank: int, world_size: int):
        self.stage = stage
        self.M = n_microbatches
        self.B = block_steps
        self.P = world_size
        self.r = rank
        self.fresco_forwards = 0

        self._scheds = {}
        self._last_mode = None

        # Async block state
        self.in_block = False
        self.k_in_block = 0
        self.cur_B = block_steps
        self.held_bwd_cid = None
        self.pending_sends = []
        self.last_losses = {}
        self.bwd_done = 0

        # Tail EMA state
        self.ema_params = None
        self.ema_active = False

    def set_ema(self, ema_params, active: bool):
        self.ema_params = ema_params
        self.ema_active = active

    def _run_recv(self, ops):
        works = [op.op(op.tensor, op.peer, group=op.group, tag=op.tag) for op in ops]
        for work in works:
            work.wait()

    def _launch_send(self, ops):
        # Keep tensors alive until their asynchronous sends have completed.
        works = [op.op(op.tensor, op.peer, group=op.group, tag=op.tag) for op in ops]
        self.pending_sends.append((ops, works))

    def _drain_sends(self):
        for _, works in self.pending_sends:
            for work in works:
                work.wait()
        self.pending_sends.clear()

    def _forward_one_chunk(self, chunk_id, args=(), kwargs=None):
        module = self.stage.submod
        training = module.training and torch.is_grad_enabled()
        module.refresh_fresco = training and self.fresco_forwards % FRESCO_UPDATE_EVERY == 0
        if training:
            self.fresco_forwards += 1
        return self.stage.forward_one_chunk(chunk_id, args=args, kwargs=kwargs or {})

    def _ensure_infra(self, n_chunks: int, has_backward: bool,
                      inputs: Tensor = None, targets: Tensor = None):
        import inspect
        assert n_chunks >= self.P and n_chunks % self.M == 0
        self.stage.has_backward = has_backward
        sched = self._scheds.get(n_chunks)
        if sched is None:
            sched = Schedule1F1B(self.stage, n_microbatches=n_chunks,
                                 loss_fn=lambda out, tgt: out, scale_grads=False)
            self._scheds[n_chunks] = sched
        for attr, val in (
            ("_has_backward", has_backward),
            ("_stage_initialized", False),
            ("_stage_forward_initialized", False),
            ("_stage_backward_initialized", False),
        ):
            if hasattr(sched, attr):
                setattr(sched, attr, val)
        repeat_factor = n_chunks // self.M
        rep_in = inputs.repeat(repeat_factor, 1) if (self.r == 0 and inputs is not None) else None
        rep_tgt = targets.repeat(repeat_factor, 1) if (self.r == self.P - 1 and targets is not None) else None
        init_args = (rep_in,) if self.r == 0 else ()
        init_kwargs = {"targets": rep_tgt} if self.r == self.P - 1 else {}
        if "target" in inspect.signature(sched._initialize_stage).parameters:
            sched._initialize_stage(init_args, init_kwargs, target=rep_tgt)
        else:
            sched._initialize_stage(init_args, init_kwargs)


    def eval(self, *args, **kwargs):
        inp = args[0] if (self.r == 0 and len(args) > 0) else None
        tgt = kwargs.get("targets", kwargs.get("target")) if self.r == self.P - 1 else None
        losses = kwargs.get("losses") if self.r == self.P - 1 else None

        if self._last_mode != "eval":
            self._ensure_infra(max(self.P, self.M), has_backward=False, inputs=inp, targets=tgt)
            self._last_mode = "eval"

        backup = None
        if self.ema_active and self.ema_params is not None:
            backup = {n: p.data.clone() for n, p in self.stage.submod.named_parameters()}
            for n, p in self.stage.submod.named_parameters():
                p.data.copy_(self.ema_params[n])
        try:
            in_chunks = inp.chunk(self.M) if self.r == 0 else None
            tgt_chunks = tgt.chunk(self.M) if self.r == self.P - 1 else None
            for m in range(self.M):
                if self.r > 0:
                    self._run_recv(self.stage.get_fwd_recv_ops(m))
                if self.r == 0:
                    self._forward_one_chunk(m, args=(in_chunks[m],), kwargs={})
                elif self.r == self.P - 1:
                    out = self._forward_one_chunk(m, args=(), kwargs={"targets": tgt_chunks[m]})
                    if losses is not None:
                        losses.append(out.detach())
                else:
                    self._forward_one_chunk(m, args=(), kwargs={})
                if self.r < self.P - 1:
                    self._launch_send(self.stage.get_fwd_send_ops(m))
            self._drain_sends()
            self.stage.clear_runtime_states()
        finally:
            if backup is not None:
                for n, p in self.stage.submod.named_parameters():
                    p.data.copy_(backup[n])

    def run_step(self, step: int, inputs: Tensor = None, targets: Tensor = None,
                 on_step_ready=None, block_steps_override: int = None):
        # Step 0 accumulates the full batch with one live microbatch per stage.
        if step == 0:
            self._ensure_infra(max(self.P, self.M), has_backward=True, inputs=inputs, targets=targets)
            self._last_mode = "train_sync"
            in_chunks = inputs.chunk(self.M) if self.r == 0 else None
            tgt_chunks = targets.chunk(self.M) if self.r == self.P - 1 else None
            step0_losses = {}
            for m in range(self.M):
                if self.r > 0:
                    self._run_recv(self.stage.get_fwd_recv_ops(m))
                if self.r == 0:
                    self._forward_one_chunk(m, args=(in_chunks[m],), kwargs={})
                elif self.r == self.P - 1:
                    step0_losses[m] = self._forward_one_chunk(m, args=(), kwargs={"targets": tgt_chunks[m]})
                else:
                    self._forward_one_chunk(m, args=(), kwargs={})
                if self.r < self.P - 1:
                    self._launch_send(self.stage.get_fwd_send_ops(m))
                if self.r < self.P - 1:
                    self._run_recv(self.stage.get_bwd_recv_ops(m))
                loss_arg = step0_losses.pop(m) if self.r == self.P - 1 else None
                self.stage.backward_one_chunk(m, loss=loss_arg, full_backward=True)
                if self.r > 0:
                    self._launch_send(self.stage.get_bwd_send_ops(m))
            self._drain_sends()
            self.stage.clear_runtime_states()
            on_step_ready()
            return

        if not self.in_block:
            self.in_block = True
            self.k_in_block = 0
            self.cur_B = block_steps_override if block_steps_override is not None else self.B
            self.held_bwd_cid = None
            self.bwd_done = 0
            self.last_losses.clear()
            self._ensure_infra(self.cur_B * self.M, has_backward=True, inputs=inputs, targets=targets)
            self._last_mode = "train_async"

        k = self.k_in_block
        N = self.cur_B * self.M
        w_bwd = max(1, self.P - 1 - self.r)
        is_last_in_block = (k == self.cur_B - 1)

        in_chunks = inputs.chunk(self.M) if self.r == 0 else None
        tgt_chunks = targets.chunk(self.M) if self.r == self.P - 1 else None

        # Post held backward send from previous step in this block
        if self.held_bwd_cid is not None:
            self._launch_send(self.stage.get_bwd_send_ops(self.held_bwd_cid))
            self.held_bwd_cid = None

        for m in range(self.M):
            c = k * self.M + m
            b_cid = c - w_bwd

            # 1) Backward (if warmup satisfied)
            if c >= w_bwd:
                if self.r < self.P - 1:
                    self._run_recv(self.stage.get_bwd_recv_ops(b_cid))
                loss_arg = self.last_losses.pop(b_cid) if self.r == self.P - 1 else None
                self.stage.backward_one_chunk(b_cid, loss=loss_arg, full_backward=True)
                self.bwd_done += 1
                if self.bwd_done % self.M == 0:
                    on_step_ready()

                if self.r > 0:
                    if m == self.M - 1 and not is_last_in_block and self.r < self.P - 1:
                        self.held_bwd_cid = b_cid
                    else:
                        self._launch_send(self.stage.get_bwd_send_ops(b_cid))

            # 2) Forward
            if self.r > 0:
                self._run_recv(self.stage.get_fwd_recv_ops(c))

            if self.r == 0:
                self._forward_one_chunk(c, args=(in_chunks[m],), kwargs={})
            elif self.r == self.P - 1:
                out = self._forward_one_chunk(c, args=(), kwargs={"targets": tgt_chunks[m]})
                self.last_losses[c] = out
            else:
                self._forward_one_chunk(c, args=(), kwargs={})

            if self.r < self.P - 1:
                self._launch_send(self.stage.get_fwd_send_ops(c))

        # 3) Cooldown drain at end of block
        if is_last_in_block:
            for b_cid in range(max(0, N - w_bwd), N):
                if self.r < self.P - 1:
                    self._run_recv(self.stage.get_bwd_recv_ops(b_cid))
                loss_arg = self.last_losses.pop(b_cid) if self.r == self.P - 1 else None
                self.stage.backward_one_chunk(b_cid, loss=loss_arg, full_backward=True)
                self.bwd_done += 1
                if self.bwd_done % self.M == 0:
                    on_step_ready()
                if self.r > 0:
                    self._launch_send(self.stage.get_bwd_send_ops(b_cid))

            self._drain_sends()
            self.stage.clear_runtime_states()
            self.in_block = False
        else:
            self.k_in_block += 1

########################################
#              Optimizer               #
########################################

# 5-step minimax optimal Polar Express coefficients (arXiv:2505.16932)
POLAR_EXPRESS_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

def polar_express_5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_EXPRESS_COEFFS:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def anvil_normuon_update(grad: Tensor, m_fast: Tensor, m_slow: Tensor,
                         row_var: Tensor, mu_fast=0.92, mu_slow=0.985, beta2=0.95):
    m_fast.lerp_(grad, 1 - mu_fast)
    m_slow.lerp_(grad, 1 - mu_slow)
    # Twin-rail blend with Nesterov lookahead
    blend = grad.lerp(m_fast, mu_fast) * 0.85 + m_slow * 0.15
    u = polar_express_5(blend).float()
    # NorMuon row-wise variance normalization (preserves update Frobenius energy)
    v_norm_sq = u.square().mean(dim=-1, keepdim=True)
    row_var.lerp_(v_norm_sq, 1 - beta2)
    denom = row_var.sqrt().add_(1e-8)
    u_normed = u / denom
    scale = (u.norm() / (u_normed.norm() + 1e-8)) * max(1.0, grad.size(-2) / grad.size(-1)) ** 0.5
    return (u_normed * scale).type_as(grad), m_slow

class AnvilNorMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.025, weight_decay=0.05, mu_fast=0.92, mu_slow=0.985,
                 fresco_map=None, fresco_alpha=0.0):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu_fast=mu_fast, mu_slow=mu_slow)
        super().__init__(params, defaults)
        self.fresco_map = fresco_map or {}
        self.fresco_alpha = fresco_alpha

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mu_f = group["mu_fast"]
            mu_s = group["mu_slow"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["m_fast"] = torch.zeros_like(p)
                    state["m_slow"] = torch.zeros_like(p)
                    state["row_var"] = torch.ones((p.size(0), 1), dtype=torch.float32, device=p.device)
                update, slow = anvil_normuon_update(
                    p.grad, state["m_fast"], state["m_slow"], state["row_var"],
                    mu_fast=mu_f, mu_slow=mu_s
                )
                # FRESCO: project update orthogonal to in-flight input activation subspace
                if self.fresco_alpha > 0.0 and p in self.fresco_map:
                    q_basis = self.fresco_map[p].to(update)
                    if q_basis.size(0) == update.size(-1):
                        proj = (update @ q_basis) @ q_basis.t()
                        update = update - self.fresco_alpha * proj

                # Slow-rail gated cautious weight decay
                if wd > 0:
                    mask = (slow * p >= 0).type_as(p)
                    p.addcmul_(p, mask, value=-lr * wd)
                p.add_(update, alpha=-lr)


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
rank = dist.get_rank()
world_size = dist.get_world_size()

# ===== FROZEN: self-logging — do not edit between these markers =====
# rule 5's mechanism: the logfile must contain everything needed to reproduce the run,
# starting with this file's own source
if rank == 0:
    os.makedirs("logs", exist_ok=True)
    logfile = f"logs/{uuid.uuid4()}.txt"
    print(logfile)
def print0(s, console=False, log=True):
    if rank == 0:
        if console:
            print(s)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)
print0(code)
# ===== END FROZEN =====
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {world_size} schedule wan_mode {WAN_MODE}"
       + f" link {LINK_BANDWIDTH:.4g}bits/s")
print0("="*100)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====
mbs = 64                   # sequences per microbatch -> M = 8; reduce activation memory
n_microbatches = batch_size // 1024 // mbs
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, num_layers=sum(STAGE_LAYERS), model_dim=768)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
stage_mod.compile(dynamic=False)

# Declare explicit wire examples so SimPipelineStage allocates fixed-shape slots cleanly
payload_ex = torch.empty((mbs, 1024, PAYLOAD_BF16_DIM), dtype=torch.bfloat16, device=device, requires_grad=True)
used_ex = torch.empty((1,), dtype=torch.float64, device=device, requires_grad=True)
if rank == 0:
    stage_in = torch.empty((mbs, 1024), dtype=torch.int32, device=device)
    stage_out = (payload_ex, used_ex)
elif rank == world_size - 1:
    stage_in = (payload_ex, used_ex)
    stage_out = torch.empty((), dtype=torch.float32, device=device, requires_grad=True)
else:
    stage_in = (payload_ex, used_ex)
    stage_out = (payload_ex.detach().clone().requires_grad_(True),
                 used_ex.detach().clone().requires_grad_(True))

# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
# ===== FROZEN: per-stage parameter budget — do not edit between these markers =====
# Body parameters are trainable parameters without a dimension of the vocabulary size 50304, so the embeddings and the LM head are excluded.
# Every stage holds between 5% and 25% of the whole model's body, counted on the module the meter runs.
stage_params = list(stage.submod.parameters())
stage_counts = torch.tensor([sum(p.numel() for p in stage_params),
                             sum(p.numel() for p in stage_params if p.requires_grad and 50304 not in p.shape)], device=device)
all_counts = [torch.zeros_like(stage_counts) for _ in range(world_size)]
dist.all_gather(all_counts, stage_counts)
stage_totals, stage_bodies = zip(*(c.tolist() for c in all_counts))
print0("stage params: " + ", ".join(f"{t:,}" for t in stage_totals), console=True)
print0("stage body params: " + ", ".join(f"{b:,}" for b in stage_bodies), console=True)
assert sum(stage_totals) <= BASELINE_PARAMS, f"rule 2: stages hold {sum(stage_totals):,} params, over the baseline"
model_body = sum(stage_bodies)
for i, b in enumerate(stage_bodies):
    assert 20 * b >= model_body and 4 * b <= model_body, \
        f"rule 2: stage {i} holds {b:,} of {model_body:,} body params, outside 5% to 25%"
# ===== END FROZEN =====

schedule = ContinuousAsync1F1B(stage, n_microbatches=n_microbatches,
                               block_steps=ASYNC_BLOCK_STEPS, rank=rank, world_size=world_size)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    train_steps = 2200
    schedule.fresco_forwards = 0

    # Initialize model parameters cleanly
    for name, p in stage_mod.named_parameters():
        w = p.data
        if "enc_proj" in name:
            # Orthogonal initialization aligned across stage boundary
            torch.manual_seed(1000 + rank)
            q_init, _ = torch.linalg.qr(torch.randn(w.size(1), w.size(0), device="cpu"))
            w.copy_(q_init.t().to(device=w.device, dtype=w.dtype))
        elif "dec_proj" in name:
            torch.manual_seed(1000 + (rank - 1))
            q_init, _ = torch.linalg.qr(torch.randn(w.size(0), w.size(1), device="cpu"))
            w.copy_(q_init.to(device=w.device, dtype=w.dtype))
        elif name.endswith("weight"):
            if "proj" in name and ("attn.proj" in name or "mlp.proj" in name or "mtp_proj" in name):
                w.zero_()
            elif "embed" in name:
                w.normal_(std=0.02)
            elif "attn_gate" in name or "ve_gate" in name:
                w.zero_()
            else:
                w.normal_(std=0.5 / (w.size(-1) ** 0.5))
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.fill_(1.0)
        elif "smear_lambda" in name:
            w.fill_(-2.0)
        elif "v_res_lambda" in name:
            w.fill_(0.0)
        elif "resid_lambda" in name:
            w.fill_(1.0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    # Build FRESCO map from block input-facing 2D weights to each block's orthonormal basis Q
    fresco_map = {}
    for blk in stage_mod.blocks:
        fresco_map[blk.attn.q.weight] = blk.fresco_q_attn
        fresco_map[blk.attn.k.weight] = blk.fresco_q_attn
        fresco_map[blk.attn.v.weight] = blk.fresco_q_attn
        fresco_map[blk.mlp.fc.weight] = blk.fresco_q_mlp
    fresco_alpha = 0.5 * (world_size - 1 - rank) / (world_size - 1)

    # Create optimizers: AdamW (embeddings / head / scalars) + AnvilNorMuon (2D matrices)
    adamw_groups = []
    adamw_set = set()
    def _add_adam(ps, lr, wd=0.001):
        ps = [p for p in ps if id(p) not in adamw_set]
        for p in ps:
            adamw_set.add(id(p))
        if ps:
            adamw_groups.append(dict(params=ps, lr=lr, weight_decay=wd))

    if stage_mod.is_first:
        _add_adam([stage_mod.embed.weight], lr=0.6)
        _add_adam([stage_mod.bigram_embed.weight, stage_mod.ve_embed.weight], lr=0.4)
    if stage_mod.is_last:
        _add_adam([stage_mod.proj.weight], lr=0.008)
        _add_adam([stage_mod.ve_embed.weight], lr=0.4)
    _add_adam([p for p in stage_mod.parameters() if p.ndim < 2], lr=0.015, wd=0.0)

    muon_params = [p for p in stage_mod.parameters() if p.ndim >= 2 and id(p) not in adamw_set]
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, fused=True)
    optimizer2 = AnvilNorMuon(muon_params, lr=0.025, weight_decay=0.05,
                              fresco_map=fresco_map, fresco_alpha=fresco_alpha)
    optimizers = [optimizer1, optimizer2]

    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # Tail EMA state
    ema_params = {n: p.data.clone() for n, p in stage_mod.named_parameters()}
    ema_start_step = int(0.70 * train_steps)
    schedule.set_ema(ema_params, active=False)

    # Trapezoidal LR schedule + raised tail floor (for Tail EMA) + MTP weight decay
    def set_hparams(opt_step, cooldown_frac=0.45, final_lr_frac=0.15):
        progress = min(opt_step / train_steps, 0.999999)
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            frac = (1 - progress) / cooldown_frac
            eta = final_lr_frac + (1.0 - final_lr_frac) * frac
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
        # Warmup AnvilNorMuon fast momentum 0.85 -> 0.94
        mu_f = 0.85 + min(opt_step / 300.0, 1.0) * (0.94 - 0.85)
        for group in optimizer2.param_groups:
            group["mu_fast"] = mu_f
        if stage_mod.is_last:
            # Decay MTP auxiliary loss weight smoothly to ~0 in the final 20%
            mtp_w = max(1e-4, 0.20 * max(0.0, 1.0 - progress / 0.80))
            stage_mod.mtp_weight.fill_(mtp_w)

    local_opt_step = 0
    def on_step_ready():
        global local_opt_step
        set_hparams(local_opt_step)
        for opt in optimizers:
            opt.step()
        stage_mod.zero_grad(set_to_none=True)
        # Update Tail EMA in final 30%
        if local_opt_step >= ema_start_step:
            with torch.no_grad():
                if local_opt_step == ema_start_step:
                    for n, p in stage_mod.named_parameters():
                        ema_params[n].copy_(p.data)
                    schedule.set_ema(ema_params, active=True)
                else:
                    for n, p in stage_mod.named_parameters():
                        ema_params[n].lerp_(p.data, 0.02)
        local_opt_step += 1


    ########################################
    #        Training and Validation       #
    ########################################

    # ===== FROZEN: data + clock — do not edit between these markers =====
    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    # start the clock
    training_time = 0
    last_val_step = 0
    windows = []  # per-window step_avg of the timing run
    dist.barrier()
    t0 = time.perf_counter()
    # ===== END FROZEN =====
    for step in range(train_steps + 1):

        # --------------- VALIDATION SECTION -----------------
        # ===== FROZEN: val cadence + clock stop — do not edit between these markers =====
        val_step_freq = 10 if WAN_MODE == "on" else (125 if step / train_steps < 0.9 else 25)
        if step == train_steps or step % val_step_freq == 0:
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            simulating = False  # clock is stopped: run val at full link speed
            # ===== END FROZEN =====
            val_loss = torch.zeros((), device=device)
            with torch.no_grad():
                stage_mod.eval()
                assert val_tokens % batch_size == 0
                for i in range(val_tokens // batch_size):
                    sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                    if stage_mod.is_first:
                        schedule.eval(val_inputs[sl])
                    elif stage_mod.is_last:
                        losses = []  # filled with the per-microbatch losses
                        schedule.eval(target=val_targets[sl], losses=losses,
                                      targets=val_targets[sl], return_outputs=False)
                        val_loss += sum(l.float() for l in losses)
                    else:
                        schedule.eval()
                stage_mod.train()
            # ===== FROZEN: scoring + clock restart — do not edit between these markers =====
            val_loss /= val_tokens
            dist.broadcast(val_loss, src=world_size - 1)  # loss materializes on the last rank
            print0(f"step:{step}/{train_steps} val_loss:{val_loss.item():.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            if step == train_steps:
                reached = "REACHED" if float(val_loss) <= TARGET_LOSS else "MISSED"
                print0(f"TARGET {TARGET_LOSS} {reached} final val_loss:{float(val_loss):.5f}",
                       console=True)
            # steady state: the three latest windows agree within 1% (window 1 is compile and never counts).
            if WAN_MODE == "on" and step > val_step_freq:
                windows.append(step_avg)
                wire = torch.tensor([float(stage.wire_bits)], dtype=torch.float64, device=device)
                dist.all_reduce(wire)   # each rank counts only its own inbound wire
                if len(windows) >= 3 and max(windows[-3:]) / min(windows[-3:]) - 1 < 0.01:
                    steady = sorted(windows[-3:])[1]
                    T = train_steps * steady
                    bytes_per_token = wire.item() / 8 / (world_size - 1) / (batch_size * step)
                    print0(f"STEADY at step:{step} step_avg:{1000*steady:.2f}ms"
                           + f" bytes_per_token:{bytes_per_token:.1f}")
                    print0(f"T = {train_steps} steps x {steady:.4f}s = {T:.1f}s", console=True)
                    break
            # start the clock again
            simulating = WAN_MODE == "on"
            dist.barrier()
            t0 = time.perf_counter()
            # ===== END FROZEN =====

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        # First async block after step 0 is steps 1..4 (length 4), then blocks of 5 (5..9, 10..14, ...)
        block_override = 4 if step == 1 else ASYNC_BLOCK_STEPS
        schedule.run_step(
            step,
            inputs=inputs if stage_mod.is_first else None,
            targets=targets if stage_mod.is_last else None,
            on_step_ready=on_step_ready,
            block_steps_override=block_override,
        )
        if step == 0:
            # Verify parameter updates occurred cleanly on step 0
            assert local_opt_step == 1
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
