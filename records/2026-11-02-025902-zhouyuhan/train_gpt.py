"""
train_gpt_ssn_v2c.py  (= train_gpt_ssn_v2.py + continuous 1F1B schedule)

Continuous 1F1B: the pipeline never drains between optimizer steps. The forwards of step k+1
fill the bubble of step k's backwards; a microbatch forwarded before the previous update was
published is at most one version stale, and its backward uses the exact weights of its forward
(weight stashing in K=2 replicas). 8 microbatches of 64 sequences per step.

ReparamSSN K160, plus:
  * full-rank attention write inside each stage (MLA-style: the stage's MLP reads the full-rank
    residual; only the subspace part crosses the boundary, as before);
  * per-stage low-rank value embeddings (stages 1..7 own a V x 128 table, indexed by the token
    ids that already ride the wire: zero extra comm);
  * transport codec: int8 activations (RTN) + int4 gradients (stochastic rounding), one bf16
    scale per token: 164 + 82 B/token instead of 322 + 322.
Loss runs checkpoint every CKPT_EVERY steps and resume with RESUME=1 (see "Crash safety").

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
This version replaces data parallelism with real pipeline parallelism — one stage per rank
via torch.distributed.pipelining plus simulated slow links via receiver-side delays.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import copy
# Load every CUDA module up front: a lazy first-launch module load stalls behind NCCL kernels
# that spin on peers, and with cross-step P2P always in flight that is a cross-rank deadlock.
os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, ScheduleGPipe
from torch.distributed.pipelining.schedules import _batch_p2p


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
#        SSN (subspace network)        #
########################################

VOCAB_SIZE = 50304
NUM_LAYERS = 8
MODEL_DIM = 1024
SSN_K = 160             # subspace rank
assert 0 < SSN_K < MODEL_DIM and SSN_K % 8 == 0

VE_DIM = 128            # value-embedding rank (stages 1..7)
LOOP = 2                # stages 0..6 apply their block LOOP times with shared weights: spends
                        # the compute a stage otherwise idles away waiting on the link
FFN_HIDDEN = 6244       # widest FFN that keeps the total under the cap

ssn = dict(U=None, fixed=None)

def ssn_setup():
    """Seed-derived on every rank, so no comm is owed."""
    gen = torch.Generator().manual_seed(1337)  # CPU: identical on every rank
    U = torch.linalg.qr(torch.randn(MODEL_DIM, SSN_K, generator=gen))[0]
    fixed = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=gen)
    ssn["U"] = U.cuda()
    ssn["fixed"] = fixed.to(torch.bfloat16).cuda()

class SubspaceLinear(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(SSN_K, in_features))
        self.bias = nn.Parameter(torch.empty(SSN_K))

    def forward(self, x):
        z = F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        return F.linear(z, ssn["U"].type_as(x))

class SubspaceEmbedding(nn.Module):
    def __init__(self, num_embeddings):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, SSN_K, dtype=torch.bfloat16))

    def forward(self, tokens):
        return F.embedding(tokens, self.weight) @ ssn["U"].T.type_as(self.weight)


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
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128, ve=False):
        super().__init__()
        if ve:
            self.ve_embed = nn.Embedding(VOCAB_SIZE, VE_DIM).bfloat16()
            self.ve_proj = Linear(VE_DIM, dim)   # "proj" -> zero init: starts as a no-op
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)   # full rank: read by this stage's MLP before encode
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor, tokens: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x)
        if hasattr(self, "ve_embed"):
            v = v + self.ve_proj(self.ve_embed(tokens).type_as(x))
        v = v.view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int, subspace=False):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if subspace else Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, hdim: int, subspace=False, ve=False):
        super().__init__()
        self.attn = CausalSelfAttention(dim, ve=ve)
        self.mlp = MLP(dim, hdim, subspace=subspace)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, tokens: Tensor):
        x = x + self.attn(self.norm1(x), tokens)
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = SubspaceEmbedding(vocab_size)
        self.blocks = nn.ModuleList([Block(model_dim, FFN_HIDDEN,  # last block is full-rank
                                           subspace=i < num_layers - 1, ve=i > 0)
                                     for i in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)  # stock full V x d head
        self.norm2 = RMSNorm(model_dim)

########################################
#             Pipeline wire            #
########################################
# Everything that crosses a pipeline stage boundary leaves through wire_pack and arrives
# through wire_unpack. The meter bills what arrives: the full tensors, or just the
# declared used bytes when the message is framed. Two pairs of functions are yours to edit:
#
#   encode / decode  --  "in-graph" transforms: changes to the activations, done under autograd.
#       Anything whose gradient matters goes here: subspace projection, rank drop, dtype
#       cast. Fixed-rate compression is this pair (the message shrinks because encode's
#       output is smaller). A quantizer whose backward needs the forward value also goes
#       here, written as a custom autograd.Function with ctx.save_for_backward.
#
#   pack / unpack    --  the "transport codec": changes to the raw bytes, done outside autograd.
#       Byte coding that autograd must not see goes here: quantization (round-to-nearest
#       forward, stochastic rounding on the gradient leg via the backward flag) and
#       variable-length compression (entropy coding, sparsity). NCCL needs fixed shapes,
#       so pack returns a fixed-size zero-padded tensor plus the byte count actually used,
#       and the meter bills only the used bytes. The wire carries floating tensors, so
#       integer codes ride bitcast into a bfloat16 container (bits, not numbers).

# eager: Inductor cannot lower the uint16 <-> bf16 id bitcasts
@torch.compiler.disable
def encode(x: Tensor, tokens: Tensor) -> Tensor:
    """-> [mbs, 1024, SSN_K + 1] bf16: the k coordinates of x around the fixed embedding,
    and the token ids bitcast into the last slot. The coordinates carry the gradient."""
    fixed = F.embedding(tokens, ssn["fixed"]).type_as(x)
    coords = ((x - fixed) @ ssn["U"].type_as(x)).to(torch.bfloat16)
    id_slot = tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)
    return torch.cat([coords, id_slot], dim=-1)

@torch.compiler.disable
def decode(x: Tensor):
    """[mbs, 1024, SSN_K + 1] off the wire -> (activations, token ids)."""
    # clamp: torch's shape inference runs the stage once on an uninitialized recv buffer
    tokens = x[..., SSN_K].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
    # contiguous: a strided GEMM input picks a different cuBLAS path (different bf16 bits)
    coords = x[..., :SSN_K].contiguous()
    U = ssn["U"].type_as(coords)
    return coords @ U.T + F.embedding(tokens, ssn["fixed"]).type_as(coords), tokens

# Transport codec. Per token: SSN_K codes + one bf16 scale (symmetric, scale = amax / QMAX).
#   activation leg: FWD_BITS codes, round-to-nearest, + the 2-byte id. 8 bits: int8 bytes;
#     6 bits: offset by 32, four codes packed into three bytes.
#     layout [codes N*FWD_CB][scales N*2][ids N*2], declares N*(FWD_CB+4) bytes.
#   gradient leg: int4 codes (two per byte, offset by 8), stochastic rounding (unbiased); the id
#     slot's gradient is always zero (decode detaches the ids), so it is not sent.
#     layout [nibbles N*K/2][scales N*2][zero padding], declares N*(K/2+2) bytes.
# Both legs use the same payload size (the gradient of the payload has the payload's shape).
FWD_BITS = 6
assert FWD_BITS in (6, 8) and SSN_K % 4 == 0
QMAX_FWD, QMAX_BWD = 2 ** (FWD_BITS - 1) - 1, 7
FWD_CB = SSN_K * FWD_BITS // 8          # code bytes per token, activation leg
PAY = FWD_CB + 4                        # payload bytes per token (both legs)

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    t = t.detach()
    N = t.numel() // (SSN_K + 1)
    qmax = QMAX_BWD if backward else QMAX_FWD
    y = t.reshape(N, SSN_K + 1)[:, :SSN_K].float()
    s = (y.abs().amax(-1, keepdim=True) / qmax).to(torch.bfloat16)
    y = y / s.float().clamp_min(1e-30)
    y = torch.floor(y + torch.rand_like(y)) if backward else torch.round(y)
    y = y.clamp_(-qmax, qmax)
    scales = s.view(torch.uint8).reshape(-1)
    if backward:
        u = (y + 8).to(torch.uint8).reshape(N, SSN_K // 2, 2)
        codes = (u[..., 0] | (u[..., 1] << 4)).reshape(-1)
        n = N * (SSN_K // 2 + 2)
        pad = torch.zeros(N * PAY - n, dtype=torch.uint8, device=t.device)   # never billed
        buf = torch.cat([codes, scales, pad])
    else:
        ids = t.reshape(N, SSN_K + 1)[:, SSN_K:].contiguous().view(torch.uint8).reshape(-1)
        if FWD_BITS == 8:
            codes = y.to(torch.int8).view(torch.uint8).reshape(-1)
        else:
            u = (y + 32).to(torch.int32).reshape(N, SSN_K // 4, 4)
            v = u[..., 0] | (u[..., 1] << 6) | (u[..., 2] << 12) | (u[..., 3] << 18)
            codes = torch.stack([v & 255, (v >> 8) & 255, v >> 16], dim=-1).to(torch.uint8).reshape(-1)
        buf = torch.cat([codes, scales, ids])
        n = N * PAY
    return buf.view(torch.bfloat16), n

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    N = torch.Size(shape).numel() // (SSN_K + 1)
    buf = payload.view(torch.uint8).reshape(-1)
    if backward:
        nb = N * SSN_K // 2
        b = buf[:nb].reshape(N, SSN_K // 2)
        q = torch.stack([b & 15, b >> 4], dim=-1).reshape(N, SSN_K).float() - 8
        s = buf[nb:nb + 2 * N].view(torch.bfloat16).reshape(N, 1).float()
        ids = torch.zeros(N, 1, dtype=dtype, device=payload.device)
    else:
        nb = N * FWD_CB
        if FWD_BITS == 8:
            q = buf[:nb].view(torch.int8).reshape(N, SSN_K).float()
        else:
            b = buf[:nb].reshape(N, SSN_K // 4, 3).to(torch.int32)
            v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
            q = torch.stack([v & 63, (v >> 6) & 63, (v >> 12) & 63, v >> 18], dim=-1).reshape(N, SSN_K).float() - 32
        s = buf[nb:nb + 2 * N].view(torch.bfloat16).reshape(N, 1).float()
        ids = buf[nb + 2 * N:nb + 4 * N].view(dtype).reshape(N, 1)
    coords = (q * s).to(dtype)
    return torch.cat([coords, ids], dim=-1).view(shape)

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

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        if self.is_first:
            self.embed = gpt.embed
        self.block = gpt.blocks[stage_index]              # 1 layer per stage
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, SSN_K + 1), torch.bfloat16)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.embed(tokens) + F.embedding(tokens, ssn["fixed"])
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, tokens = decode(x)

        for _ in range(1 if self.is_last else LOOP):   # shared-weight repeats: no params, no comm
            x = self.block(x, tokens)
        if self.is_last:                 # returns the per-microbatch loss scalar
            logits = self.proj(self.norm2(x)).float()
            logits = 15 * logits * (logits.square() + 15**2).rsqrt()
            return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        x = encode(x, tokens)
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
#              Optimizer               #
########################################

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                # mu as a tensor: the momentum warmup must not retrigger compilation
                update = muon_update(p.grad, state["momentum"], mu=p.new_tensor(group["mu"]))
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


########################################
#       Continuous 1F1B schedule       #
########################################
# Rank r runs warm[r] forwards, then alternates B, F forever; its optimizer step closes after
# the backward of the last microbatch of a batch. Version v of the weights lives in replica
# slot v % K; the optimizer updates the master copy (`core`), which is then published.
# P2P runs on one-directional "lanes" (own NCCL comm each), so every comm carries one
# direction between disjoint pairs and no FIFO can couple a send with an unrelated recv.

class VersionedStage(nn.Module):
    def __init__(self, core: nn.Module, K: int):
        super().__init__()
        self.core = core                      # master weights: init + optimizer, never run
        self.reps = nn.ModuleList([copy.deepcopy(core) for _ in range(K)])
        self.cur = 0                          # replica slot used by new forwards
        self.is_first, self.is_last = core.is_first, core.is_last

    def forward(self, *args, **kwargs):
        return self.reps[self.cur](*args, **kwargs)

    @torch.no_grad()
    def gather_grads(self):
        """Sum replica grads (one optimizer batch) into the master grads."""
        for mp, *rps in zip(self.core.parameters(), *[r.parameters() for r in self.reps]):
            gs = [p.grad for p in rps if p.grad is not None]
            mp.grad = gs[0] if len(gs) == 1 else (torch.stack(gs).sum(0) if gs else None)
            for p in rps:
                p.grad = None

    @torch.no_grad()
    def publish(self, slot: int):
        for mp, rp in zip(self.core.parameters(), self.reps[slot].parameters()):
            rp.copy_(mp)
        self.cur = slot

def make_lane():
    g = dist.new_group(list(range(world_size)))
    ops, z = [], torch.zeros(1, device=device)
    for peer in (rank - 1, rank + 1):   # connect p2p channels now, in the same order everywhere
        if 0 <= peer < world_size:
            ops += [dist.P2POp(dist.isend, z, peer, g), dist.P2POp(dist.irecv, torch.zeros(1, device=device), peer, g)]
    for w in dist.batch_isend_irecv(ops):
        w.wait()
    return g

def max_staleness(W, n, steps=12):
    ver, fver, worst = 0, {}, 0
    acts = [("F", g) for g in range(W)] + [a for b in range(steps * n) for a in (("B", b), ("F", W + b))]
    for kind, g in acts:
        if kind == "F":
            fver[g] = ver
        else:
            worst = max(worst, ver - fver.pop(g))
            if g % n == n - 1:
                ver += 1
    return worst

class ContinuousSchedule:
    def __init__(self, stage, vmod, n, warm, loader, lanes):
        self.stage, self.vmod, self.n, self.loader = stage, vmod, n, loader
        r = stage.stage_index
        self.W = warm[r]
        self.NS = max(n, max(warm))           # recv/cache slots: slot g % NS is reused only after B(g)
        LF, LB, EF = lanes
        self.l_fsend, self.l_frecv = LF[r % 2], LF[(r - 1) % 2]
        self.l_bsend, self.l_brecv = LB[r % 2], LB[(r + 1) % 2]
        self.l_esend, self.l_erecv = EF[r % 2], EF[(r - 1) % 2]
        self.first, self.last = stage.is_first, stage.is_last
        self.K = len(vmod.reps)
        self.ver = 0                          # number of optimizer updates published
        self.chunk_ver = {}                   # in-flight slot -> weight version of its forward
        self.losses, self.batches, self.sends = {}, {}, []
        self.gen = self._actions(0)

    def _ops(self, kind, c, g):
        st = self.stage
        st.group = st._downstream_group = st._upstream_group = g
        return getattr(st, f"get_{kind}_ops")(c)

    def _actions(self, b0):
        """Action stream from the start of step b0 / n (b0 = 0: from the very beginning)."""
        if b0 == 0:
            for g in range(self.W):
                yield "F", g
        else:
            yield "F", b0 + self.W - 1
        b, f = b0, b0 + self.W
        while True:
            yield "B", b; b += 1
            yield "F", f; f += 1

    def _mb(self, g):
        b, j = divmod(g, self.n)
        if b not in self.batches:
            inp, tgt = next(self.loader)
            self.batches[b] = (inp.chunk(self.n), tgt.chunk(self.n))
        inp, tgt = self.batches[b][0][j], self.batches[b][1][j]
        if j == self.n - 1:
            del self.batches[b]
        return inp, tgt

    def _fwd(self, g):
        c = g % self.NS
        if not self.first:
            for w in _batch_p2p(self._ops("fwd_recv", c, self.l_frecv)):
                w.wait()
        args, kwargs = (), {}
        if self.first or self.last:
            inp, tgt = self._mb(g)
            if self.first:
                args = (inp,)
            if self.last:
                kwargs = {"targets": tgt}
        assert c not in self.chunk_ver
        self.chunk_ver[c] = self.ver
        out = self.stage.forward_one_chunk(c, args, kwargs, save_forward_output=False)
        if self.last:
            self.losses[c] = out
        else:
            self.sends += _batch_p2p(self._ops("fwd_send", c, self.l_fsend))

    def _bwd(self, g):
        c = g % self.NS
        if not self.last:
            for w in _batch_p2p(self._ops("bwd_recv", c, self.l_brecv)):
                w.wait()
        self.stage.backward_one_chunk(c, loss=self.losses.pop(c, None), last_backward=False)
        del self.chunk_ver[c]
        if self.first:
            self.stage.bwd_cache.pop(c, None)
        else:
            self.sends += _batch_p2p(self._ops("bwd_send", c, self.l_bsend))
        self.sends = [w for w in self.sends if not w.is_completed()]

    def step(self):
        """Run actions until this rank finishes the backward of one whole batch."""
        self.stage.has_backward = True
        while True:
            kind, g = next(self.gen)
            if kind == "F":
                self._fwd(g)
            else:
                self._bwd(g)
            if kind == "B" and g % self.n == self.n - 1:
                return

    def publish(self):
        """After the optimizer step: copy master weights into a slot no in-flight chunk uses."""
        slot = (self.ver + 1) % self.K
        assert all(v % self.K != slot for v in self.chunk_ver.values()), "K too small for warmup"
        self.ver += 1
        self.vmod.publish(slot)

    def resume(self, k):
        """Rebuild the in-flight state at the end of step k, exactly: every chunk in flight then
        was forwarded with version k-1 (K=2 bounds the staleness at 1), so re-run those
        forwards (g in [k*n, k*n + W - 1)) with the restored version-(k-1) replica, then
        publish version k (already in the master copy) and continue the action stream."""
        self.stage.has_backward = True
        self.ver, self.vmod.cur = k - 1, (k - 1) % self.K
        for g in range(k * self.n, k * self.n + self.W - 1):
            self._fwd(g)
        self.publish()
        self.gen = self._actions(k * self.n)

    @torch.no_grad()
    def eval(self, inputs, targets):
        """Forward-only pass on dedicated lanes (in-flight training traffic stays untouched)."""
        total = torch.zeros((), device=device)
        if not self.first:
            bufs = [torch.empty_like(i.buffer) for i in self.stage.args_recv_info[0]]
        sends = []
        for j, (inp, tgt) in enumerate(zip(inputs.chunk(self.n), targets.chunk(self.n))):
            if self.first:
                out = self.vmod(inp)
            else:
                ops = [dist.P2POp(dist.irecv, b, rank - 1, self.l_erecv) for b in bufs]
                for w in _batch_p2p(ops):
                    w.wait()
                self.stage._billable(list(bufs))       # same zeroing past the declared count
                out = self.vmod(*bufs, targets=tgt) if self.last else self.vmod(*bufs)
            if self.last:
                total += out.float()
            else:
                out = [t.detach().clone() for t in out]
                sends += _batch_p2p([dist.P2POp(dist.isend, t, rank + 1, self.l_esend) for t in out])
        for w in sends:
            w.wait()
        return total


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
# rule 4's mechanism: the logfile must contain everything needed to reproduce the run,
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
mbs = 64                   # sequences per microbatch (8 microbatches)
n_microbatches = batch_size // 1024 // mbs
STOP_AFTER = int(os.environ.get("STOP_AFTER", 0))   # dev only: quit early for smoke tests

# Crash safety (loss run only; nothing here touches the numerics or the timing run).
#   CKPT_EVERY: every rank saves its master weights, the version-(k-1) replica that the chunks
#     still in flight were forwarded with, optimizer state, RNG state and the step to CKPT_DIR
#     (atomic: write .tmp, barrier, rename). RESUME=1 picks the run up from the latest checkpoint:
#     restores everything, fast-forwards the train loader by the steps already consumed, and
#     re-runs the in-flight forwards (ContinuousSchedule.resume), so the pipeline state is rebuilt.
#   The checkpoint is tied to this exact source (sha256), so a stale one from another file is refused.
import hashlib
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", 250))   # multiple of 125: lands on a val step
CKPT_DIR = os.environ.get("CKPT_DIR", "ckpt/ssn_v2c")
RESUME = int(os.environ.get("RESUME", 0))
code_sha = hashlib.sha256(code.encode()).hexdigest()

def train_steps_available(B):
    """Steps the train loader can serve before it runs out of shards (same rule as the loader)."""
    n = 0
    for f in sorted(Path.cwd().glob("data/fineweb10B/fineweb_train_*.bin")):
        L = int(torch.from_file(str(f), False, 256, dtype=torch.int32)[2])
        n += max(0, -(-(L - 1) // B) - 1)
    return n

def ckpt_path(r):
    return os.path.join(CKPT_DIR, f"rank{r}.pt")

def save_ckpt(step_done, training_time):
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save(dict(step=step_done, training_time=training_time, code_sha=code_sha,
                    model=core.state_dict(), old=stage_mod.reps[(step_done - 1) % K].state_dict(),
                    opt=[o.state_dict() for o in optimizers],
                    cuda_rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state()),
               ckpt_path(rank) + ".tmp")
    dist.barrier()
    os.replace(ckpt_path(rank) + ".tmp", ckpt_path(rank))
    dist.barrier()

def load_ckpt():
    """-> (start_step, training_time); (0, 0.0) when there is nothing to resume."""
    have = torch.tensor([float(os.path.exists(ckpt_path(rank)))], device=device)
    dist.all_reduce(have, op=dist.ReduceOp.MIN)
    if not RESUME or have.item() == 0:
        return 0, 0.0
    ck = torch.load(ckpt_path(rank), map_location=device, weights_only=False)
    assert ck["code_sha"] == code_sha, "checkpoint was written by a different train script"
    steps = torch.tensor([float(ck["step"])], device=device)
    lo, hi = steps.clone(), steps.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN); dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    assert lo.item() == hi.item(), "ranks hold checkpoints from different steps"
    core.load_state_dict(ck["model"])
    for slot in range(K):
        stage_mod.publish(slot)
    stage_mod.reps[(int(ck["step"]) - 1) % K].load_state_dict(ck["old"])
    for o, sd in zip(optimizers, ck["opt"]):
        o.load_state_dict(sd)
    torch.cuda.set_rng_state(ck["cuda_rng"].cpu()); torch.set_rng_state(ck["cpu_rng"].cpu())
    return int(ck["step"]), float(ck["training_time"])
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(model.blocks) == world_size, "one stage (= one layer) per rank"
ssn_setup()  # seed-derived constants, identical on every rank and every trial
# rank r warms up with S - r forwards (standard 1F1B); replicas = 1 + max staleness of any forward
warm = [world_size - r for r in range(world_size)]
K = 1 + max(max_staleness(w, n_microbatches) for w in warm)
# keep only this rank's stage on the device. Every rank owns disjoint params
core = GPTStage(model, rank, world_size).cuda()
del model
stage_mod = VersionedStage(core, K)
for rep in stage_mod.reps:
    rep.compile(dynamic=False)
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
stage_in, stage_out = None, None
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
# stage infra (recv buffers, shape inference) for NS slots, using a val microbatch
NS = max(n_microbatches, max(warm))
_init = ScheduleGPipe(stage, n_microbatches=NS, loss_fn=lambda out, tgt: out, scale_grads=False)
stage.has_backward = True
_inp, _tgt = val_inputs[:mbs], val_targets[:mbs]
_init._initialize_stage((_inp,) if rank == 0 else (), {"targets": _tgt} if rank == world_size - 1 else {},
                        _tgt if rank == world_size - 1 else None)
stage_mod.zero_grad(set_to_none=True)
lanes = ([make_lane(), make_lane()], [make_lane(), make_lane()], [make_lane(), make_lane()])
print0(f"continuous 1F1B: mbs {mbs} x {n_microbatches} warm {warm} replicas {K} slots {NS}", console=True)

def prewarm(optimizers):
    """Run every replica's fwd+bwd and every optimizer kernel once on throwaway data."""
    for rep in stage_mod.reps:
        kw = {"targets": _tgt} if core.is_last else {}
        if core.is_first:
            args = (_inp,)
        else:
            args = [torch.zeros_like(i.buffer).requires_grad_(i.buffer.is_floating_point())
                    for i in stage.args_recv_info[0]]
        out = rep(*args, **kw)
        if core.is_last:
            out.backward()
        else:
            torch.autograd.backward(out[0], torch.zeros_like(out[0]))
        with torch.no_grad():   # eval graph (no_grad compiles separately)
            rep(*[a.detach() for a in args], **kw)
    stage_mod.gather_grads()
    for opt in optimizers:   # same kernels on clones: real weights and states stay untouched
        groups = [dict(g, params=[torch.nn.Parameter(p.detach().clone()) for p in g["params"]])
                  for g in opt.param_groups]
        for g in groups:
            for p in g["params"]:
                p.grad = torch.zeros_like(p)
        if isinstance(opt, Muon):
            Muon(groups[0]["params"], lr=0.0).step()
        else:
            AdamW(groups, fused=True).step()
    core.zero_grad(set_to_none=True)
    stage_mod.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    dist.barrier()


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 9500

    # initialize model parameters
    for name, p in core.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    # create the optimizer(s): stage-conditional groups
    adamw_groups = []
    if core.is_first:
        adamw_groups.append(dict(params=[core.embed.weight], lr=0.525))
    ve_tables = [core.block.attn.ve_embed.weight] if hasattr(core.block.attn, "ve_embed") else []
    if ve_tables:   # embedding tables learn like the input embedding (AdamW), not Muon
        adamw_groups.append(dict(params=ve_tables, lr=0.525))
    if core.is_last:
        adamw_groups.append(dict(params=[core.proj.weight], lr=0.003))
    adamw_groups.append(dict(params=[p for p in core.parameters() if p.ndim < 2], lr=0.01125))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([p for p in core.block.parameters() if p.ndim >= 2 and all(p is not t for t in ve_tables)],
                      lr=0.02, weight_decay=0.05)
    optimizers = [optimizer1, optimizer2]
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(core.parameters())
    prewarm(optimizers)   # compile + load every kernel now, while no P2P is in flight
    for slot in range(K):   # every replica starts from the initial weights
        stage_mod.publish(slot)
    stage_mod.cur = 0
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    assert train_steps_available(batch_size) >= train_steps, \
        f"only {train_steps_available(batch_size)} train steps of data on disk, need {train_steps}"
    start_step, resumed_time = load_ckpt()

    # learning rate schedule: decay from the start
    def set_hparams(step, cooldown_frac=1.0):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
        for group in optimizer2.param_groups:  # Muon momentum warmup
            group["mu"] = 0.85 + 0.12 * min(step / 500, 1.0)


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
    schedule = ContinuousSchedule(stage, stage_mod, n_microbatches, warm, train_loader, lanes)
    if start_step:
        for _ in range(start_step):   # the loader is deterministic: skip what was already trained on
            next(train_loader)
        schedule.resume(start_step)   # re-run the forwards that were in flight at the checkpoint
        # resuming on a val step re-runs that val (a free exactness check against the crashed log);
        # back last_val_step off by one so the frozen step_avg never divides by zero
        on_val = start_step % (125 if start_step / train_steps < 0.9 else 25) == 0
        training_time, last_val_step = resumed_time, start_step - on_val
        print0(f"RESUMED at step:{start_step} from {CKPT_DIR} (source sha256 {code_sha[:12]})", console=True)
    for step in range(start_step, train_steps + 1):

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
                assert val_tokens % batch_size == 0
                for i in range(val_tokens // batch_size):
                    sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                    val_loss += schedule.eval(val_inputs[sl], val_targets[sl])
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
        schedule.step()   # pulls its own batches from train_loader, one step ahead
        stage_mod.gather_grads()
        if step == 0:
            for name, p in core.named_parameters():
                assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(step)
        for opt in optimizers:
            opt.step()
        core.zero_grad(set_to_none=True)
        schedule.publish()
        if WAN_MODE == "off" and CKPT_EVERY and (step + 1) % CKPT_EVERY == 0 and step + 1 < train_steps:
            save_ckpt(step + 1, training_time + (time.perf_counter() - t0))
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)
        if STOP_AFTER and step + 1 >= STOP_AFTER:
            break

# in-flight cross-step sends never complete: skip the comm teardown
torch.cuda.current_stream().synchronize()
sys.stdout.flush()
os._exit(0)
