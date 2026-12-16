"""
Protocol NanoGPT training, kept in one file so the run log contains all source.

Reading order:
  1. Hyperparameters: model layout, boundary widths and training schedule.
  2. Model and codec: Transformer blocks, 4-bit forward / 3-bit backward payloads.
  3. GPTStage: the local model on each GPU; TokenIdTransfer sends IDs from 7 to 5.
  4. ContinuousAsync1F1B: receive -> compute -> send, with five-step async blocks.
  5. Training helpers: initialization, AdamW, AnvilNorMuon, StiefelMuon, LR and EMA.
  6. Setup and main loop: validate, load a batch, run one pipeline step.

Model: 37 layers, 512D; Smear, Bigram, Value Embeddings, XSA and sliding copy head.
Communication: learned boundary projections + block WHT quantization + document-start bits.
FROZEN sections contain competition checks, metering and timing; keep them intact.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import math
from pathlib import Path
from contextlib import contextmanager

import torch
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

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

WIRE_DIMS = [80, 80, 80, 80, 80, 80, 80]  # boundary i connects stage i to stage i + 1
TOKEN_EMBED_DIM = 512          # Stage0 table width, projected locally to 512D
TOKEN_STAGE = 5                # receives complete input IDs directly from Stage7's dataloader
EOT_TOKEN_ID = 50256           # FineWeb prepends this GPT-2 separator to each document
PREFIX_SCALE = 0.0             # Stage5 ignores decoded prefix context in its embedding sum
FWD_BITS = 4                   # 42.125 B/token, including FP16 scale and document-start bits
BWD_BITS = 3                   # 32 B/token, including FP16 scale (no token gradient)
ASYNC_BLOCK_STEPS = 5          # 5 divides val_step_freq 10, 25, 125 cleanly
FRESCO_RANK = 8                # low-rank activation subspace dimension for FRESCO
FRESCO_UPDATE_EVERY = 8        # refresh each block's basis on both passes every eighth training microbatch
HEAD_LOSS_CHUNK = 4096         # local tokens per output-loss tile; no extra wire messages
FUSED_HEAD_LOSS = True         # False restores checkpointed CE for comparisons
COPY_WINDOW = 128              # known input tokens, including the current token predicting t+1
COPY_INPUT_DIM = 32            # small feature slice keeps the copy head within the parameter cap
COPY_HEAD_DIM = 16
STAGE_LAYERS = [2, 2, 2, 2, 2, 9, 9, 9]  # body shares: stages 0-4 ~5% each, stages 5-7 ~25% each
# Staged total including the copy head: 203,824,644 params, 3,708 below the cap.
STAGE_FFN_DIMS = [1652, 1792, 1792, 1792, 1792, 2136, 2136, 2136]  # per-stage widths enforce the body allocation
STAGE_LOOPS = 1                # run local blocks once before sending to the next GPU

# Optimizer steps are zero-based; every group shares the same LR multiplier.
TRAIN_STEPS = 5000             # stop earlier when validation reaches TARGET_LOSS
MAX_LR = 0.03
EMBEDDING_LR = 0.2
HEAD_LR = 0.006
PROJECTOR_LR_SCALE = 0.1        # separate Stiefel updates, initially 0.003
LR_SCHEDULE = ((500, 0.03), (1500, 0.01), (2500, 0.006), (3500, 0.002))
MIN_LR = 0.001                 # absolute body LR floor at the last update
EMA_START_FRACTION = 0.70
EMA_UPDATE_RATE = 0.02


def _bytes_per_token(dim: int, bits: int) -> int:
    return dim * bits // 8 + 2  # packed codes + one FP16 scale


def _payload_bf16_dim(dim: int, with_documents: bool = False) -> int:
    bits = max(8 * _bytes_per_token(dim, FWD_BITS) + int(with_documents),
               8 * _bytes_per_token(dim, BWD_BITS))
    return (bits + 15) // 16


assert len(WIRE_DIMS) == len(STAGE_LAYERS) - 1
assert len(STAGE_FFN_DIMS) == len(STAGE_LAYERS)
assert 0 < TOKEN_STAGE < len(STAGE_LAYERS)
assert all(dim >= 8 and dim % 8 == 0 for dim in WIRE_DIMS)
assert FWD_BITS in (3, 4) and BWD_BITS in (3, 4)
assert all(0.0 < rate <= MAX_LR for _, rate in LR_SCHEDULE)
assert 0.0 <= MIN_LR <= LR_SCHEDULE[-1][1]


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

_compiled_flex_attention = torch.compile(flex_attention)


@torch.compiler.disable
def make_document_mask(tokens: Tensor = None, document_starts: Tensor = None):
    """EOT starts a new document. Build once per stage/microbatch, reuse across blocks."""
    if document_starts is None:
        document_starts = tokens == EOT_TOKEN_ID
    B, T = document_starts.shape
    doc_id = document_starts.cumsum(dim=-1)
    if document_starts.is_cuda:
        def document_causal(b, h, q_idx, kv_idx):
            # Block-mask construction can visit padding past the last real token.
            same_doc = doc_id[b, q_idx.clamp(max=T - 1)] == doc_id[b, kv_idx.clamp(max=T - 1)]
            return (q_idx < T) & (kv_idx < T) & (q_idx >= kv_idx) & same_doc

        return create_block_mask(document_causal, B=B, H=None, Q_LEN=T, KV_LEN=T,
                                 device=str(document_starts.device), _compile=True)
    # Dense reference for CPU checks; CUDA uses the sparse block mask above.
    pos = torch.arange(T, device=document_starts.device)
    same_doc = doc_id[:, :, None] == doc_id[:, None, :]
    return (same_doc & (pos[:, None] >= pos[None, :]))[:, None]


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

    def forward(self, x: Tensor, v0: Tensor = None, ve: Tensor = None, doc_mask=None):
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
        qh, kh, vh = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if x.is_cuda and doc_mask is not None:
            y = _compiled_flex_attention(qh, kh, vh, block_mask=doc_mask, scale=0.12)
        else:
            y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=doc_mask,
                                               scale=0.12, is_causal=doc_mask is None)
        y = y.transpose(1, 2)

        # Exclusive Self-Attention (XSA): remove self-value projection
        v_dir = F.normalize(v.float(), dim=-1, eps=1e-6).type_as(y)
        y = y - (y * v_dir).sum(dim=-1, keepdim=True) * v_dir

        # Sigmoid attention output gate (suppresses attention sinks / outliers)
        ag = torch.sigmoid(self.attn_gate(x[..., :16]) + 1.0).unsqueeze(-1)
        y = (y * ag.type_as(y)).contiguous().view(B, T, self.num_heads * self.head_dim)
        return self.proj(y), v_raw

class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        hdim = hidden_dim
        self.fc = Linear(dim, hdim, bias=False)
        self.proj = Linear(hdim, dim, bias=False)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim, hidden_dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.resid_lambda = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("fresco_q_attn", torch.linalg.qr(torch.randn(dim, FRESCO_RANK))[0].bfloat16())
        self.register_buffer("fresco_q_mlp", torch.linalg.qr(torch.randn(dim, FRESCO_RANK))[0].bfloat16())

    def forward(self, x: Tensor, v0: Tensor = None, ve: Tensor = None, refresh_fresco: bool = False,
                doc_mask=None):
        xn1 = self.norm1(x)
        if self.training and refresh_fresco:
            _update_fresco_basis(self.fresco_q_attn, xn1)
        a_out, v_raw = self.attn(xn1, v0=v0, ve=ve, doc_mask=doc_mask)
        x = self.resid_lambda.type_as(x) * x + a_out
        xn2 = self.norm2(x)
        if self.training and refresh_fresco:
            _update_fresco_basis(self.fresco_q_mlp, xn2)
        x = x + self.mlp(xn2)
        return x, v_raw

class SlidingCopy(nn.Module):
    """A normalized pointer over the last W known tokens, never across an EOT boundary."""
    def __init__(self):
        super().__init__()
        self.query = Linear(COPY_INPUT_DIM, COPY_HEAD_DIM)
        self.key = Linear(COPY_INPUT_DIM, COPY_HEAD_DIM)
        self.gate = Linear(16, 1, bias=True)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -3.0)  # start with about 5% copy probability

    def forward(self, h: Tensor, tokens: Tensor, targets: Tensor):
        window = min(COPY_WINDOW, tokens.size(1))
        features = h[..., :COPY_INPUT_DIM]
        q = F.rms_norm(self.query(features), (COPY_HEAD_DIM,)).float()
        k = F.rms_norm(self.key(features), (COPY_HEAD_DIM,)).float()
        keys = F.pad(k, (0, 0, window - 1, 0)).unfold(1, window, 1)
        scores = torch.einsum("btd,btdw->btw", q, keys) * (COPY_HEAD_DIM ** -0.5)

        doc_id = (tokens == EOT_TOKEN_ID).cumsum(dim=-1)
        docs = F.pad(doc_id, (window - 1, 0), value=-1).unfold(1, window, 1)
        ids = F.pad(tokens.long(), (window - 1, 0), value=-1).unfold(1, window, 1)
        weights = scores.masked_fill(docs != doc_id.unsqueeze(-1), float("-inf")).softmax(-1)
        # Targets only select the supervised probability; scores/masks never read labels.
        copy_prob = (weights * (ids == targets.unsqueeze(-1))).sum(-1)
        return copy_prob, self.gate(h[..., :16]).squeeze(-1).float()


def copy_mixture_loss(lm_nll: Tensor, copy_prob: Tensor, gate_logit: Tensor):
    """-log((1-g)*P_LM(target) + g*P_copy(target)), evaluated stably in log space."""
    no_match = copy_prob == 0
    log_copy = F.logsigmoid(gate_logit) + copy_prob.masked_fill(no_match, 1.0).log()
    log_copy = log_copy.masked_fill(no_match, float("-inf"))
    log_lm = F.logsigmoid(-gate_logit) - lm_nll
    return -torch.logaddexp(log_lm, log_copy)


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, TOKEN_EMBED_DIM).bfloat16()
        self.embed_proj = Linear(TOKEN_EMBED_DIM, model_dim, bias=False)
        self.token_embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.bigram_embed = nn.Embedding(vocab_size, 64).bfloat16()
        self.ve_embed_first = nn.Embedding(vocab_size, 64).bfloat16()
        self.ve_embed_last = nn.Embedding(vocab_size, 64).bfloat16()
        assert num_layers == sum(STAGE_LAYERS)
        self.blocks = nn.ModuleList([
            Block(model_dim, hidden_dim)
            for count, hidden_dim in zip(STAGE_LAYERS, STAGE_FFN_DIMS)
            for _ in range(count)
        ])
        self.proj = Linear(model_dim, vocab_size, bias=False)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)
        self.copy_head = SlidingCopy()


########################################
#             Pipeline wire            #
########################################

_WHT_CACHE = {}

def _get_wht(device: torch.device, dim: int):
    key = (device, dim)
    if key not in _WHT_CACHE:
        # Exact-width orthogonal blocks: 80 = 64 + 16, with no wire padding.
        # Power-of-two dimensions retain the original full Hadamard transform.
        blocks = []
        remaining = dim
        while remaining:
            block_dim = 1 << (remaining.bit_length() - 1)
            h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
            while h.size(0) < block_dim:
                h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
            blocks.append(h / block_dim**0.5)
            remaining -= block_dim
        h = torch.block_diag(*blocks)
        # A private CPU generator gives both peers the same signs without changing training RNG.
        rng = torch.Generator().manual_seed(1729 + dim)
        signs = torch.randint(0, 2, (dim,), generator=rng).to(device=device, dtype=torch.bfloat16)
        _WHT_CACHE[key] = (h.bfloat16(), signs * 2 - 1)
    return _WHT_CACHE[key]

def _apply_wht(t: Tensor, inverse: bool = False) -> Tensor:
    h, signs = _get_wht(t.device, t.size(-1))
    h, signs = h.type_as(t), signs.type_as(t)
    # Forward is D @ H; its inverse is H @ D (the order matters).
    return (t @ h) * signs if inverse else (t * signs) @ h

def encode(x: Tensor) -> Tensor:
    """In-graph normalization before boundary quantization."""
    return F.rms_norm(x, (x.size(-1),))

def decode(x: Tensor) -> Tensor:
    """In-graph identity on receive (followed by learned dec_proj in GPTStage)."""
    return x

@torch.compiler.disable
def attach_document_starts(x: Tensor, starts: Tensor) -> Tensor:
    """This local slot becomes one bit per token on the wire; it contains no token ID."""
    return torch.cat((x, starts.to(x.dtype).unsqueeze(-1)), dim=-1)


@torch.compiler.disable
def split_document_starts(x: Tensor) -> tuple[Tensor, Tensor]:
    return x[..., :-1], x[..., -1].bool()


def _pack_document_bits(starts: Tensor) -> Tensor:
    flat = starts.reshape(-1).to(torch.uint8)
    flat = F.pad(flat, (0, -flat.numel() % 8)).view(-1, 8)
    shifts = torch.arange(8, device=starts.device, dtype=torch.uint8)
    return (flat << shifts).sum(-1).to(torch.uint8)


def _unpack_document_bits(bits: Tensor, shape) -> Tensor:
    shifts = torch.arange(8, device=bits.device, dtype=torch.uint8)
    return ((bits[:, None] >> shifts) & 1).flatten()[:math.prod(shape)].view(shape).bool()


def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Randomized block WHT + uniform RTN forward / stochastic rounding backward."""
    bits = BWD_BITS if backward else FWD_BITS
    B, T, D = t.shape
    with_documents = D % 2 == 1
    D -= int(with_documents)
    assert D in WIRE_DIMS

    rot = _apply_wht(t.detach()[..., :D])
    flat = rot.reshape(B * T, D).float()
    absmax = flat.abs().amax(dim=-1)  # one scale per token
    scale_fp16 = absmax.to(torch.float16)
    # Round the transmitted scale upward so it covers the extrema on both peers.
    scale_fp16 = torch.where(
        scale_fp16.float() < absmax,
        torch.nextafter(scale_fp16, torch.full_like(scale_fp16, float("inf"))),
        scale_fp16,
    )
    scale = scale_fp16.float().unsqueeze(-1)

    qmax = (1 << bits) - 1
    half = qmax * 0.5
    # A zero scale is stored as zero and decodes to exactly zero; avoid a 0/0 here.
    normed = (flat / scale.clamp_min(2**-24)) * half + half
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

    bpt = _bytes_per_token(D, bits)
    data_bytes = B * T * bpt
    doc_bytes = (B * T + 7) // 8 if with_documents and not backward else 0
    n_bytes = data_bytes + doc_bytes
    payload = torch.zeros((B, T, _payload_bf16_dim(D, with_documents)), dtype=torch.bfloat16, device=t.device)
    flat_u8 = payload.view(torch.uint8).view(-1)
    out_u8 = flat_u8[:data_bytes].view(B * T, bpt)
    out_u8[:, :2].copy_(scale_fp16.view(torch.uint8).view(B * T, 2))
    out_u8[:, 2:2 + packed_codes.size(1)].copy_(packed_codes)
    if doc_bytes:
        flat_u8[data_bytes:n_bytes].copy_(_pack_document_bits(t.detach()[..., -1].bool()))
    return payload, n_bytes

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    B, T, D = shape
    with_documents = D % 2 == 1
    D -= int(with_documents)
    bits = BWD_BITS if backward else FWD_BITS
    code_bytes = D * bits // 8
    bpt = _bytes_per_token(D, bits)
    data_bytes = B * T * bpt
    flat_u8 = payload.view(torch.uint8).view(-1)
    in_u8 = flat_u8[:data_bytes].view(B * T, bpt)
    scale = in_u8[:, :2].contiguous().view(torch.float16).view(B * T, 1).float()
    codes = in_u8[:, 2:2 + code_bytes]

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
    restored = _apply_wht(deq.view(B, T, D).to(dtype), inverse=True)
    if with_documents:
        starts = (torch.zeros((B, T), dtype=torch.bool, device=payload.device) if backward else
                  _unpack_document_bits(flat_u8[data_bytes:data_bytes + (B * T + 7) // 8], (B, T)))
        restored = attach_document_starts(restored, starts)
    return restored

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
        return losses, logits  # per-token NLL; logits now contains dLogits, in the GEMM dtype.

    # Portable reference/fallback with the same softcap and derivative.
    raw = logits.float()
    inv = (raw.square() + 225.0).rsqrt()
    capped = 15.0 * raw * inv
    loss = F.cross_entropy(capped, targets, reduction="none")
    grad = capped.softmax(-1)
    grad[torch.arange(targets.numel(), device=targets.device), targets] -= 1.0
    grad.mul_(3375.0 * inv * inv * inv)
    return loss, grad.to(logits.dtype)


class FusedLinearCE(torch.autograd.Function):
    """Compute tile gradients while logits are live; backward needs no head recomputation."""
    @staticmethod
    def forward(ctx, h, weight, targets, chunk_size, copy_prob=None, gate_logit=None):
        w = weight.to(h.dtype)
        grad_h = torch.empty_like(h) if ctx.needs_input_grad[0] else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        grad_copy = torch.empty_like(copy_prob) if copy_prob is not None and ctx.needs_input_grad[4] else None
        grad_gate = torch.empty_like(gate_logit) if gate_logit is not None and ctx.needs_input_grad[5] else None
        loss = h.new_zeros((), dtype=torch.float32)
        for start in range(0, targets.numel(), chunk_size):
            end = min(start + chunk_size, targets.numel())
            hc = h[start:end]
            logits = F.linear(hc, w)
            part, grad_logits = _softcap_ce_loss_grad(logits, targets[start:end])
            if copy_prob is not None:
                pc, gate = copy_prob[start:end], gate_logit[start:end]
                mixed = copy_mixture_loss(part, pc, gate)
                lm_share = (F.logsigmoid(-gate) - part + mixed).exp()
                grad_logits.mul_(lm_share[:, None].to(grad_logits.dtype))
                if grad_copy is not None:
                    # No matching token means the copy-head derivative is identically zero.
                    grad_copy[start:end] = torch.where(pc > 0, -(F.logsigmoid(gate) + mixed).exp(), 0.0)
                if grad_gate is not None:
                    grad_gate[start:end] = gate.sigmoid() - (1.0 - lm_share)
                part = mixed
            loss.add_(part.sum())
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
        ctx.save_for_backward(grad_h, grad_w, grad_copy, grad_gate)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        grad_h, grad_w, grad_copy, grad_gate = ctx.saved_tensors
        grads = (grad_h * grad_output if grad_h is not None else None,
                 grad_w * grad_output if grad_w is not None else None, None, None,
                 grad_copy * grad_output if grad_copy is not None else None,
                 grad_gate * grad_output if grad_gate is not None else None)
        return grads[:len(ctx.needs_input_grad)]


class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.stage_index = stage_index
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.refresh_fresco = False  # set outside compiled forward by the schedule
        dim = gpt.blocks[0].attn.q.in_features
        assert len(STAGE_LAYERS) == num_stages
        assert len(WIRE_DIMS) == num_stages - 1
        assert sum(STAGE_LAYERS) == len(gpt.blocks)
        start = sum(STAGE_LAYERS[:stage_index])
        end = start + STAGE_LAYERS[stage_index]
        self.blocks = nn.ModuleList(gpt.blocks[start:end])

        if self.is_first:
            self.embed = gpt.embed
            self.embed_proj = gpt.embed_proj
            self.norm1 = gpt.norm1
            self.bigram_embed = gpt.bigram_embed
            self.bigram_proj = Linear(64, dim, bias=False)
            self.smear_lambda = nn.Parameter(torch.tensor(-2.0))
            self.ve_embed = gpt.ve_embed_first
            self.ve_proj = Linear(64, dim, bias=False)
        else:
            in_dim = WIRE_DIMS[stage_index - 1]
            self.dec_proj = Linear(in_dim, dim, bias=False)
            self.decode_gain = (dim / in_dim)**0.5  # compensate orthogonal K -> dim initialization
            self.wire_meta = ((mbs, 1024, in_dim + 1), torch.bfloat16)

        if stage_index == TOKEN_STAGE:
            self.token_embed = gpt.token_embed

        if not self.is_last:
            self.enc_norm = RMSNorm(dim)
            self.enc_proj = Linear(dim, WIRE_DIMS[stage_index], bias=False)
        else:
            self.norm2 = gpt.norm2
            self.proj = gpt.proj
            self.ve_embed = gpt.ve_embed_last
            self.ve_proj = Linear(64, dim, bias=False)
            self.copy_head = gpt.copy_head

    def _loss_chunk(self, h: Tensor, targets: Tensor, copy_prob=None, gate_logit=None):
        logits = self.proj(h).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        losses = F.cross_entropy(logits, targets, reduction="none")
        if copy_prob is not None:
            losses = copy_mixture_loss(losses, copy_prob, gate_logit)
        return losses.sum()

    @torch.compiler.disable
    def _head_loss(self, h: Tensor, targets: Tensor, tokens: Tensor = None):
        # Both paths stay on this GPU and retain at most one tile's logits.
        copy_prob, gate_logit = None, None
        if tokens is not None:
            copy_prob, gate_logit = self.copy_head(h, tokens, targets)
            copy_prob, gate_logit = copy_prob.reshape(-1), gate_logit.reshape(-1)
        h = h.reshape(-1, h.size(-1))
        targets = targets.reshape(-1)
        if torch.is_grad_enabled() and FUSED_HEAD_LOSS:
            return FusedLinearCE.apply(h, self.proj.weight, targets, HEAD_LOSS_CHUNK,
                                       copy_prob, gate_logit)
        loss = h.new_zeros((), dtype=torch.float32)
        for start in range(0, targets.numel(), HEAD_LOSS_CHUNK):
            hc = h[start:start + HEAD_LOSS_CHUNK]
            tc = targets[start:start + HEAD_LOSS_CHUNK]
            pc = copy_prob[start:start + HEAD_LOSS_CHUNK] if copy_prob is not None else None
            gate = gate_logit[start:start + HEAD_LOSS_CHUNK] if gate_logit is not None else None
            if torch.is_grad_enabled():
                part = checkpoint(self._loss_chunk, hc, tc, pc, gate, use_reentrant=False,
                                  preserve_rng_state=False)
            else:
                part = self._loss_chunk(hc, tc, pc, gate)
            loss = loss + part
        return loss

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None,
                input_ids: Tensor = None):
        ve = None
        if self.is_first:
            tok = x
            document_starts = tok == EOT_TOKEN_ID
            x = self.embed_proj(self.embed(tok))
            # Smear: mix 1-token lookback right after embedding
            x_prev = F.pad(x[:, :-1], (0, 0, 1, 0))
            continues_doc = tok != EOT_TOKEN_ID
            x_prev = x_prev * continues_doc.unsqueeze(-1)
            x = x + torch.sigmoid(self.smear_lambda).type_as(x) * x_prev
            # Hashed Bigram shortcut
            tok_prev = F.pad(tok[:, :-1], (1, 0), value=0)
            tok_prev = tok_prev.masked_fill(~continues_doc, 0)
            bigram_idx = ((tok_prev.to(torch.int64) * 1315423911 + tok.to(torch.int64)) & 0x7FFFFFFF) % 50304
            x = x + self.bigram_proj(self.bigram_embed(bigram_idx))
            x = self.norm1(x)
            ve = self.ve_proj(self.ve_embed(tok))
        else:
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, document_starts = split_document_starts(x)
            tok = input_ids
            x = self.dec_proj(decode(x)) * self.decode_gain
            if self.stage_index == TOKEN_STAGE:
                if tok is None:
                    raise RuntimeError("Stage5 requires input_ids from the Stage7 side link")
                x = self.token_embed(tok) + PREFIX_SCALE * x

        if self.is_last and targets is not None:
            # Reconstruct 99.9% of inputs causally from targets[:, :-1] (position 0 masked to 0)
            prev_tok = F.pad(targets[:, :-1], (1, 0), value=0)
            ve_raw = self.ve_proj(self.ve_embed(prev_tok))
            mask = torch.ones((prev_tok.size(0), prev_tok.size(1), 1), dtype=ve_raw.dtype, device=ve_raw.device)
            mask[:, 0] = 0
            ve = ve_raw * mask

        doc_mask = make_document_mask(document_starts=document_starts)
        # Reuse the same weights without detaching x; boundary codecs and heads run once.
        for _ in range(STAGE_LOOPS):
            v0 = None  # each pass has its own first-block value residual
            for idx, blk in enumerate(self.blocks):
                blk_ve = ve if (ve is not None and (idx == 0 or self.is_last)) else None
                x, v_raw = blk(x, v0=v0, ve=blk_ve, refresh_fresco=self.refresh_fresco,
                              doc_mask=doc_mask)
                if idx == 0:
                    v0 = v_raw

        if self.is_last:
            if targets is None:
                return self.proj(self.norm2(x)).sum() * 0.0
            if tok is None:
                raise RuntimeError("Stage7 requires complete input_ids from its dataloader")
            h = self.norm2(x)
            return self._head_loss(h, targets, tok)

        x = encode(self.enc_proj(self.enc_norm(x)))
        x = attach_document_starts(x, document_starts)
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

class TokenIdTransfer:
    """One async Stage7 -> Stage5 transfer per batch, on a separate process group.

    Stage5 posts its receive before waiting for pipeline activations. A separate
    instance of the unchanged WAN meter accounts for this independent link, so
    its transmission can overlap the five earlier stages without becoming free.
    """
    def __init__(self, stage, rank, group, batch_shape, n_microbatches):
        self.stage, self.rank, self.group = stage, rank, group
        self.shape, self.M = batch_shape, n_microbatches
        self.source = len(STAGE_LAYERS) - 1
        self.pending = []
        self.tokens = None
        self.payload = self.stamp = None
        self.link = object.__new__(SimPipelineStage)
        self.link.arrives_at, self.link.wire_bits, self.link.sent_at = 0.0, 0, {}

    def finish(self):
        for work in self.pending:
            work.wait()
        self.pending.clear()

    def begin(self, input_ids=None):
        self.finish()
        device = self.stage.device
        if self.rank == self.source:
            if input_ids is None or tuple(input_ids.shape) != tuple(self.shape):
                raise ValueError("Stage7 must provide the complete input_ids batch")
            self.tokens = input_ids
            # NCCL has no int16 (Short) transport type. Send the same 16 bits as
            # two uint8 bytes; a numeric float16 cast would corrupt large IDs.
            self.payload = self.tokens.to(torch.int16).contiguous().view(torch.uint8).reshape(-1)
            self.stamp = torch.tensor([time.time()], dtype=torch.float64, device=device)
            op, peer = dist.isend, TOKEN_STAGE
        else:
            self.tokens = None
            self.payload = torch.empty(2 * math.prod(self.shape), dtype=torch.uint8, device=device)
            self.stamp = torch.empty(1, dtype=torch.float64, device=device)
            op, peer = dist.irecv, self.source
        ops = [dist.P2POp(op, self.payload, peer, group=self.group),
               dist.P2POp(op, self.stamp, peer, group=self.group)]
        self.pending = dist.batch_isend_irecv(ops)

    def chunk(self, chunk_id):
        if self.tokens is None:
            self.finish()
            if simulating:
                key = ("token_ids", 0)
                self.link.sent_at[key] = self.stamp
                nbytes = self.link._billable([self.payload]) + self.stamp.numel() * self.stamp.element_size()
                before = self.link.wire_bits
                self.link.add_delay(nbytes, key)
                self.stage.wire_bits += self.link.wire_bits - before
            # Reinterpret bytes locally, then restore unsigned IDs above 32767.
            self.tokens = self.payload.view(torch.int16).view(self.shape).to(torch.int64) & 0xffff
        return self.tokens.chunk(self.M)[chunk_id % self.M]


class ContinuousAsync1F1B:
    """第 0 步逐个 microbatch 前后向；之后每 5 步组成一个连续流水线块。

    每完成一批反向就调用 on_step_ready；块末排空后才能验证或切换 EMA。
    """
    def __init__(self, stage: SimPipelineStage, n_microbatches: int, block_steps: int,
                 rank: int, world_size: int, token_group=None, batch_shape=None,
                 eval_inputs=None):
        self.stage = stage
        self.microbatches = n_microbatches
        self.block_steps = block_steps
        self.num_stages = world_size
        self.rank = rank
        self.fresco_forwards = 0
        self.eval_inputs, self.eval_offset = eval_inputs, 0
        self.token_transfer = (TokenIdTransfer(stage, rank, token_group, batch_shape, n_microbatches)
                               if token_group is not None and rank in (TOKEN_STAGE, world_size - 1)
                               else None)
        self._infra_schedules = {}
        self._last_mode = None
        self.in_block = False
        self.step_in_block = 0
        self.current_block_steps = block_steps
        self.pending_backward_chunk = None
        self.pending_sends = []
        self.chunk_losses = {}
        self.backward_count = 0
        self.step_loss_sum = None
        self.ema_params = None
        self.ema_active = False

    @property
    def is_first(self):
        return self.rank == 0

    @property
    def is_last(self):
        return self.rank == self.num_stages - 1

    def set_ema(self, ema_params, active: bool):
        self.ema_params = ema_params
        self.ema_active = active

    @contextmanager
    def _ema_weights(self):
        """验证临时使用 EMA，结束或抛出异常时恢复训练权重。"""
        params = dict(self.stage.submod.named_parameters())
        backup = None
        if self.ema_active and self.ema_params is not None:
            backup = {name: p.data.clone() for name, p in params.items()}
            for name, p in params.items():
                p.data.copy_(self.ema_params[name])
        try:
            yield
        finally:
            if backup is not None:
                for name, p in params.items():
                    p.data.copy_(backup[name])

    def _run_recv(self, ops):
        for work in [op.op(op.tensor, op.peer, group=op.group, tag=op.tag) for op in ops]:
            work.wait()

    def _launch_send(self, ops):
        # 保留张量引用，直到异步发送完成。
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
        kwargs = dict(kwargs or {})
        if self.token_transfer is not None:
            kwargs["input_ids"] = self.token_transfer.chunk(chunk_id)
        return self.stage.forward_one_chunk(chunk_id, args=args, kwargs=kwargs)

    def _backward_one_chunk(self, chunk_id, loss):
        if loss is not None:
            value = loss.detach().float()
            self.step_loss_sum = value if self.step_loss_sum is None else self.step_loss_sum + value
        self.stage.backward_one_chunk(chunk_id, loss=loss, full_backward=True)

    def _forward_chunk(self, chunk_id, input_chunks, target_chunks):
        """统一三种阶段的前向：接收 → 本地计算 → 发送。"""
        index = chunk_id % self.microbatches
        if not self.is_first:
            self._run_recv(self.stage.get_fwd_recv_ops(chunk_id))
        args = (input_chunks[index],) if self.is_first else ()
        kwargs = {"targets": target_chunks[index]} if self.is_last else {}
        output = self._forward_one_chunk(chunk_id, args=args, kwargs=kwargs)
        if not self.is_last:
            self._launch_send(self.stage.get_fwd_send_ops(chunk_id))
        return output

    def _backward_chunk(self, chunk_id):
        if not self.is_last:
            self._run_recv(self.stage.get_bwd_recv_ops(chunk_id))
        loss = self.chunk_losses.pop(chunk_id) if self.is_last else None
        self._backward_one_chunk(chunk_id, loss)

    def _send_backward(self, chunk_id, hold=False):
        if not self.is_first:
            if hold:
                self.pending_backward_chunk = chunk_id
            else:
                self._launch_send(self.stage.get_bwd_send_ops(chunk_id))

    def _finish_step(self, on_step_ready):
        on_step_ready(self.step_loss_sum)
        self.step_loss_sum = None

    def _count_backward(self, on_step_ready):
        self.backward_count += 1
        if self.backward_count % self.microbatches == 0:
            self._finish_step(on_step_ready)

    def _ensure_infra(self, n_chunks: int, has_backward: bool,
                      inputs: Tensor = None, targets: Tensor = None):
        import inspect
        assert n_chunks >= self.num_stages and n_chunks % self.microbatches == 0
        self.stage.has_backward = has_backward
        schedule = self._infra_schedules.get(n_chunks)
        if schedule is None:
            schedule = Schedule1F1B(self.stage, n_microbatches=n_chunks,
                                    loss_fn=lambda out, tgt: out, scale_grads=False)
            self._infra_schedules[n_chunks] = schedule
        for attr, value in (("_has_backward", has_backward), ("_stage_initialized", False),
                            ("_stage_forward_initialized", False), ("_stage_backward_initialized", False)):
            if hasattr(schedule, attr):
                setattr(schedule, attr, value)
        repeats = n_chunks // self.microbatches
        full_inputs = inputs.repeat(repeats, 1) if self.is_first and inputs is not None else None
        full_targets = targets.repeat(repeats, 1) if self.is_last and targets is not None else None
        args = (full_inputs,) if self.is_first else ()
        kwargs = {"targets": full_targets} if self.is_last else {}
        if "target" in inspect.signature(schedule._initialize_stage).parameters:
            schedule._initialize_stage(args, kwargs, target=full_targets)
        else:
            schedule._initialize_stage(args, kwargs)

    def eval(self, *args, **kwargs):
        inputs = args[0] if self.is_first and args else None
        targets = kwargs.get("targets", kwargs.get("target")) if self.is_last else None
        losses = kwargs.get("losses") if self.is_last else None
        if self.token_transfer is not None:
            if self.is_last:
                # 冻结验证循环只传 labels；完整 inputs 来自已有的验证数据。
                end = self.eval_offset + targets.size(0)
                inputs = self.eval_inputs[self.eval_offset:end]
                self.eval_offset = end % self.eval_inputs.size(0)
            self.token_transfer.begin(inputs)
        if self._last_mode != "eval":
            self._ensure_infra(max(self.num_stages, self.microbatches), False, inputs, targets)
            self._last_mode = "eval"
        with self._ema_weights():
            input_chunks = inputs.chunk(self.microbatches) if self.is_first else None
            target_chunks = targets.chunk(self.microbatches) if self.is_last else None
            for chunk in range(self.microbatches):
                output = self._forward_chunk(chunk, input_chunks, target_chunks)
                if self.is_last and losses is not None:
                    losses.append(output.detach())
            self._drain_sends()
            if self.token_transfer is not None:
                self.token_transfer.finish()
            self.stage.clear_runtime_states()

    def _run_first_step(self, inputs, targets, on_step_ready):
        """先用同步的一步建立运行状态，每个阶段只保留一个在途 microbatch。"""
        self._ensure_infra(max(self.num_stages, self.microbatches), True, inputs, targets)
        self._last_mode = "train_sync"
        input_chunks = inputs.chunk(self.microbatches) if self.is_first else None
        target_chunks = targets.chunk(self.microbatches) if self.is_last else None
        for chunk in range(self.microbatches):
            output = self._forward_chunk(chunk, input_chunks, target_chunks)
            if self.is_last:
                self.chunk_losses[chunk] = output
            self._backward_chunk(chunk)
            self._send_backward(chunk)
        self._drain_sends()
        if self.token_transfer is not None:
            self.token_transfer.finish()
        self.stage.clear_runtime_states()
        self._finish_step(on_step_ready)

    def _start_block(self, inputs, targets, block_steps_override):
        self.in_block = True
        self.step_in_block = 0
        self.current_block_steps = self.block_steps if block_steps_override is None else block_steps_override
        self.pending_backward_chunk = None
        self.backward_count = 0
        self.chunk_losses.clear()
        self._ensure_infra(self.current_block_steps * self.microbatches, True, inputs, targets)
        self._last_mode = "train_async"

    def run_step(self, step: int, inputs: Tensor = None, targets: Tensor = None,
                 on_step_ready=None, block_steps_override: int = None):
        if self.token_transfer is not None:
            self.token_transfer.begin(inputs)
        if step == 0:
            self._run_first_step(inputs, targets, on_step_ready)
            return
        if not self.in_block:
            self._start_block(inputs, targets, block_steps_override)

        input_chunks = inputs.chunk(self.microbatches) if self.is_first else None
        target_chunks = targets.chunk(self.microbatches) if self.is_last else None
        backward_lag = max(1, self.num_stages - 1 - self.rank)
        last_step = self.step_in_block == self.current_block_steps - 1

        if self.pending_backward_chunk is not None:
            self._send_backward(self.pending_backward_chunk)
            self.pending_backward_chunk = None

        for index in range(self.microbatches):
            chunk = self.step_in_block * self.microbatches + index
            if chunk >= backward_lag:
                backward_chunk = chunk - backward_lag
                self._backward_chunk(backward_chunk)
                self._count_backward(on_step_ready)
                hold = index == self.microbatches - 1 and not last_step and not self.is_last
                self._send_backward(backward_chunk, hold=hold)
            output = self._forward_chunk(chunk, input_chunks, target_chunks)
            if self.is_last:
                self.chunk_losses[chunk] = output

        if last_step:
            total_chunks = self.current_block_steps * self.microbatches
            for chunk in range(max(0, total_chunks - backward_lag), total_chunks):
                self._backward_chunk(chunk)
                self._count_backward(on_step_ready)
                self._send_backward(chunk)
            self._drain_sends()
            self.stage.clear_runtime_states()
            self.in_block = False
        else:
            self.step_in_block += 1
        if self.token_transfer is not None:
            self.token_transfer.finish()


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


def is_boundary_projector(name):
    return name in ("enc_proj.weight", "dec_proj.weight")


def stiefel_tangent(point: Tensor, direction: Tensor) -> Tensor:
    """Project onto the tangent space at a column-orthonormal tall matrix."""
    inner = point.mT @ direction
    return direction - point @ ((inner + inner.mT) * 0.5)


def stiefel_retract(weight: Tensor) -> Tensor:
    """FP32 QR with continuous signs; wide matrices retain orthonormal rows."""
    wide = weight.size(0) < weight.size(1)
    tall = weight.mT if wide else weight
    q, r = torch.linalg.qr(tall.float(), mode="reduced")
    # Positive R diagonal makes retraction the identity at an orthonormal point.
    signs = torch.where(r.diagonal() < 0, -1.0, 1.0)
    q = q * signs.unsqueeze(0)
    return q.mT if wide else q


class StiefelMuon(torch.optim.Optimizer):
    """Independent orthogonal codecs, with tangent momentum and QR retraction.

    Encoder and decoder stay independent; this does not implement MAPL's shared,
    synchronized boundary basis. No weight decay or row-wise scaling is applied.
    """
    def __init__(self, params, lr, momentum=0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                wide = p.size(0) < p.size(1)
                point = (p.mT if wide else p).float()
                grad = (p.grad.mT if wide else p.grad).float()
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(point)
                momentum = state["momentum"]
                # Reproject old momentum at the current point before blending.
                momentum.copy_(stiefel_tangent(point, momentum))
                momentum.lerp_(stiefel_tangent(point, grad), 1 - group["momentum"])
                direction = stiefel_tangent(point, polar_express_5(momentum).float())
                point = stiefel_retract(point - group["lr"] * direction)
                # Projection transport keeps optimizer state in the new tangent space.
                momentum.copy_(stiefel_tangent(point, momentum))
                p.copy_((point.mT if wide else point).to(p))


########################################
#          Training helpers            #
########################################

@torch.no_grad()
def initialize_parameters(module, rank):
    """保持原初始化顺序；相邻阶段用相同随机种子对齐边界投影。"""
    for name, parameter in module.named_parameters():
        weight = parameter.data
        if name == "copy_head.gate.bias":
            weight.fill_(-3.0)
        elif name == "copy_head.gate.weight":
            weight.zero_()
        elif "enc_proj" in name or "dec_proj" in name:
            encoding = "enc_proj" in name
            torch.manual_seed(1000 + rank - int(not encoding))
            rows, cols = weight.shape
            shape = (cols, rows) if encoding else (rows, cols)
            basis, _ = torch.linalg.qr(torch.randn(*shape, device="cpu"))
            weight.copy_((basis.t() if encoding else basis).to(weight))
        elif name.endswith("weight"):
            if "attn.proj" in name or "mlp.proj" in name:
                weight.zero_()
            elif "embed" in name:
                weight.normal_(std=0.02)
            elif "attn_gate" in name or "ve_gate" in name:
                weight.zero_()
            else:
                weight.normal_(std=0.5 / weight.size(-1)**0.5)
        elif name.endswith("bias"):
            weight.zero_()
        elif name.endswith("gains") or "resid_lambda" in name:
            weight.fill_(1.0)
        elif "smear_lambda" in name:
            weight.fill_(-2.0)
        elif "v_res_lambda" in name:
            weight.zero_()
        else:
            raise ValueError(f"Uninitialized parameter: {name}")


def create_optimizers(module, rank, world_size, max_lr=MAX_LR):
    """AdamW for tables/head/scalars, Anvil for body, StiefelMuon for codecs."""
    groups, assigned = [], set()

    def add_adam(parameters, lr=max_lr, weight_decay=0.001):
        parameters = [p for p in parameters if id(p) not in assigned]
        assigned.update(id(p) for p in parameters)
        if parameters:
            groups.append(dict(params=parameters, lr=lr, weight_decay=weight_decay))

    if module.is_first:
        add_adam([module.embed.weight], lr=EMBEDDING_LR)
        add_adam([module.bigram_embed.weight, module.ve_embed.weight], lr=EMBEDDING_LR)
    if hasattr(module, "token_embed"):
        add_adam([module.token_embed.weight], lr=EMBEDDING_LR)
    if module.is_last:
        add_adam([module.proj.weight], lr=HEAD_LR)
        add_adam([module.ve_embed.weight], lr=EMBEDDING_LR)
        add_adam(module.copy_head.parameters(), lr=0.003)
    add_adam([p for p in module.parameters() if p.ndim < 2], weight_decay=0.0)

    projectors = [p for name, p in module.named_parameters() if is_boundary_projector(name)]
    assigned.update(id(p) for p in projectors)
    fresco_map = {}
    for block in module.blocks:
        for projection in (block.attn.q, block.attn.k, block.attn.v):
            fresco_map[projection.weight] = block.fresco_q_attn
        fresco_map[block.mlp.fc.weight] = block.fresco_q_mlp
    matrices = [p for p in module.parameters() if p.ndim >= 2 and id(p) not in assigned]
    adam = AdamW(groups, betas=(0.8, 0.95), eps=1e-10, fused=True)
    anvil = AnvilNorMuon(matrices, lr=max_lr, weight_decay=0.05, fresco_map=fresco_map,
                         fresco_alpha=0.5 * (world_size - 1 - rank) / (world_size - 1))
    projector = StiefelMuon(projectors, lr=PROJECTOR_LR_SCALE * max_lr)
    optimizers = [adam, anvil, projector]
    parameters = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(parameters) == len(set(parameters))
    assert set(parameters) == set(module.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizers


def learning_rate_multiplier(step, train_steps=TRAIN_STEPS):
    if train_steps < 1:
        raise ValueError("train_steps must be positive")
    step = max(step, 0)
    for until_step, rate in LR_SCHEDULE:
        if step < until_step:
            return rate / MAX_LR
    # Linearly decay the last plateau to its floor at the last actual update.
    decay_start, rate = LR_SCHEDULE[-1]
    decay_steps = max(train_steps - 1 - decay_start, 1)
    progress = min((step - decay_start) / decay_steps, 1.0)
    return (rate + (MIN_LR - rate) * progress) / MAX_LR


def set_learning_rates(optimizers, step, train_steps=TRAIN_STEPS):
    multiplier = learning_rate_multiplier(step, train_steps)
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * multiplier
    momentum = 0.85 + min(step / 300.0, 1.0) * (0.94 - 0.85)
    for group in optimizers[1].param_groups:
        group["mu_fast"] = momentum


class TrainingUpdate:
    """流水线每完成一批反向，执行：调学习率 → 更新参数 → EMA → 日志。"""
    def __init__(self, module, schedule, optimizers, train_steps, batch_size, rank, elapsed_time, log):
        self.module, self.schedule, self.optimizers = module, schedule, optimizers
        self.train_steps, self.batch_size, self.rank = train_steps, batch_size, rank
        self.elapsed_time, self.log = elapsed_time, log
        self.completed_steps = 0
        self.ema_start_step = int(EMA_START_FRACTION * train_steps)
        self.ema_params = {name: p.data.clone() for name, p in module.named_parameters()}
        schedule.set_ema(self.ema_params, active=False)

    @torch.no_grad()
    def _update_ema(self, step):
        if step < self.ema_start_step:
            return
        for name, p in self.module.named_parameters():
            if step == self.ema_start_step:
                self.ema_params[name].copy_(p.data)
            else:
                self.ema_params[name].lerp_(p.data, EMA_UPDATE_RATE)
                if is_boundary_projector(name):
                    # An ordinary EMA of orthogonal matrices leaves the manifold.
                    self.ema_params[name].copy_(stiefel_retract(self.ema_params[name]))
        if step == self.ema_start_step:
            self.schedule.set_ema(self.ema_params, active=True)

    def __call__(self, train_loss_sum=None):
        set_learning_rates(self.optimizers, self.completed_steps, self.train_steps)
        for optimizer in self.optimizers:
            optimizer.step()
        self.module.zero_grad(set_to_none=True)
        self._update_ema(self.completed_steps)
        self.completed_steps += 1
        self._log_step(train_loss_sum)

    def _log_step(self, train_loss_sum):
        if not (self.module.is_first or self.module.is_last):
            return
        adam_lr, anvil_lr, projector_lr = [",".join(f"{g['lr']:.6g}" for g in opt.param_groups)
                                           for opt in self.optimizers]
        message = f"step:{self.completed_steps}/{self.train_steps} stage:{self.rank}"
        if self.module.is_last:
            message += f" train_loss:{(train_loss_sum / self.batch_size).item():.5f}"
        message += f" lr_adamw:[{adam_lr}] lr_anvil:[{anvil_lr}]"
        message += f" lr_projector:[{projector_lr}]"
        if self.module.is_first:
            elapsed = self.elapsed_time()
            self.log(message + f" train_time:{elapsed:.3f}s"
                     + f" step_avg:{1000*elapsed/self.completed_steps:.2f}ms", console=True, log=False)
        else:
            print(message, flush=True)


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
mbs = int(os.environ.get("MICROBATCH_SIZE", "32"))  # smaller microbatches reduce live activation memory
assert 0 < mbs <= 128 and (batch_size // 1024) % mbs == 0, \
    "MICROBATCH_SIZE must divide 512 and be between 1 and 128"
n_microbatches = batch_size // 1024 // mbs
print0(f"microbatch: {mbs} sequences, {n_microbatches} microbatches/step, "
       f"{STAGE_LOOPS} local passes", console=True)
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, num_layers=sum(STAGE_LAYERS), model_dim=512)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
stage_mod.compile(dynamic=False)

# Each boundary has its own fixed carrier shape, shared by its sender and receiver.
def wire_example(dim: int, with_documents: bool = False):
    payload = torch.empty((mbs, 1024, _payload_bf16_dim(dim, with_documents)), dtype=torch.bfloat16,
                          device=device, requires_grad=True)
    used = torch.empty((1,), dtype=torch.float64, device=device, requires_grad=True)
    return payload, used


stage_in = (torch.empty((mbs, 1024), dtype=torch.int32, device=device) if rank == 0
            else wire_example(WIRE_DIMS[rank - 1], with_documents=True))
stage_out = (torch.empty((), dtype=torch.float32, device=device, requires_grad=True)
             if rank == world_size - 1 else wire_example(WIRE_DIMS[rank], with_documents=True))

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

# Every rank participates in group creation; only Stage5 and Stage7 use it.
token_group = dist.new_group(ranks=[TOKEN_STAGE, world_size - 1])
schedule = ContinuousAsync1F1B(stage, n_microbatches=n_microbatches,
                               block_steps=ASYNC_BLOCK_STEPS, rank=rank, world_size=world_size,
                               token_group=token_group, batch_shape=(batch_size // 1024, 1024),
                               eval_inputs=val_inputs if rank == world_size - 1 else None)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    train_steps = TRAIN_STEPS
    schedule.fresco_forwards = 0
    initialize_parameters(stage_mod, rank)
    optimizers = create_optimizers(stage_mod, rank, world_size)
    trainer = TrainingUpdate(
        stage_mod, schedule, optimizers, train_steps, batch_size, rank,
        elapsed_time=lambda: training_time + (time.perf_counter() - t0), log=print0,
    )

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

        # Validation broadcasts the same loss to every rank; stop together at a drained boundary.
        if step < train_steps and last_val_step == step and float(val_loss) <= TARGET_LOSS:
            print0(f"TARGET {TARGET_LOSS} REACHED at step:{step}/{train_steps}; stopping early.",
                   console=True)
            break

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        # First async block after step 0 is steps 1..4 (length 4), then blocks of 5 (5..9, 10..14, ...)
        block_override = 4 if step == 1 else ASYNC_BLOCK_STEPS
        schedule.run_step(
            step,
            inputs=inputs if stage_mod.is_first or stage_mod.is_last else None,
            targets=targets if stage_mod.is_last else None,
            on_step_ready=trainer,
            block_steps_override=block_override,
        )
        if step == 0:
            # Verify parameter updates occurred cleanly on step 0
            assert trainer.completed_steps == 1

dist.destroy_process_group()
