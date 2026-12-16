"""
train_gpt_submit.py  --  MAPL (learned subspace compression) on the Protocol NanoGPT pipeline baseline.

Submission configuration: projector rank 160, rank-64 factorized token embedding that doubles as the stage-0
anchor, seven more rank-64 anchor tables (AdamW lr 0.3), FFN 5592, 8500-step horizon. Loss run crossed 3.276 at
step 8250 (8x H100, see records/). Everything else is the baseline recipe.
This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py) via ProtocolNanoGPT/train_gpt.py.

Every stage boundary i carries `(alpha_r*x_in + beta*h_out - anchor_i[tok]) @ A_i` as R_PROJ
bf16 coordinates plus the token ids; the receiver reconstructs `coords @ A_i^T + anchor_{i+1}[tok]`
and feeds `alpha_m * that` to its layer.
  * A_i  (d x R_PROJ)      -- orthonormal columns, learned on the Stiefel manifold (SPEL). Owned by
                             the SENDING rank; the receiving rank holds a mirror that is overwritten
                             from the wire every step (bf16 A rides in the first forward microbatch)
                             and ships its partial gradient back in the first backward microbatch.
                             The owner applies SPEL to (own + neighbour) gradient, one step stale.
  * anchor_i = E_i @ P_i^T -- factorized per-stage token anchor: E_i (V x R_ANCHOR) trainable, P_i
                             (d x R_ANCHOR) frozen seed-derived orthonormal. Lives on ONE rank.
  * alpha_r, beta, alpha_m -- the three hyper-connection scalars per boundary.
The FFN width is reduced from 4096 to FFN_HIDDEN so the total stays under the parameter cap.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B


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
#            MAPL configuration          #
########################################

VOCAB_SIZE = 50304
MODEL_DIM = 1024
NUM_LAYERS = 8
R_PROJ = 160            # boundary projector rank (v2 variant; SSN's rank): wire carries 2*(R_PROJ+1) bytes/token each way
R_ANCHOR = 64           # factorized anchor rank (E_i is VOCAB_SIZE x R_ANCHOR per stage)
FFN_HIDDEN = 5592       # v2 had 5600; 8 units trimmed to pay for the 7 x 1024 x 32 extra projector columns. 4096 in the baseline; the full-rank embedding is gone (stage 0's anchor table
                        # E_0 @ P_0^T IS the token embedding, SSN-style), and the freed budget widens the FFN
ALPHA_R_INIT = 1.0      # 1.0 = carry-forward (recipe used in the MAPL runs); 0.0 = pre-norm variant
ANCHOR_LR = 0.3         # AdamW lr for the anchor tables E_1..E_7 (swept 0.005..0.7 on 2000-step proxies: plateau 0.2-0.4)
EMBED_LR = 0.3          # AdamW lr for E_0, which is both the embedding (baseline: 0.7, scale-free after norm1)
                        # and the stage-0 anchor (scale matters) -- a compromise, tunable
SPEL_LR_SCALE = 0.1     # SPEL lr = SPEL_LR_SCALE * Muon lr (paper recipe)
HEADER = 8                    # bf16 slots: 4 magic int16 + step (lo, hi) + leg kind + pad
EXTRA = HEADER + MODEL_DIM * R_PROJ   # elements piggybacked on a leg's first microbatches (A or grad A)
MAGIC = (0x4D41, 0x504C, 0x2D41, 0x5359)   # "MAPL-ASY"
KIND_A, KIND_G = 1, 2

# Cross-rank bookkeeping for the projector sync. Filled by GPTStage / SPEL, read by pack/unpack.
# The piggyback is tagged (magic, step, kind) and validated on receipt: torch.distributed.pipelining
# re-runs shape inference on a torch.empty buffer after every eval<->train switch, so neither call
# order nor buffer contents can be trusted. The tag is billed like every other byte.
SYNC = dict(phase="eval", step=-1, fwd_pack=0, fwd_unpack=0, bwd_pack=0, bwd_unpack=0,
            A_out=None, A_in=None, grad_outbox=None, grad_inbox=None)

def sync_begin_step(step: int):
    SYNC.update(phase="train", step=step, fwd_pack=0, fwd_unpack=0, bwd_pack=0, bwd_unpack=0)

def sync_header(kind: int, device) -> Tensor:
    step = SYNC["step"]
    vals = list(MAGIC) + [step & 0x7FFF, (step >> 15) & 0x7FFF, kind, 0]
    return torch.tensor(vals, dtype=torch.int16, device=device).view(torch.bfloat16)

def sync_header_ok(hdr: Tensor, kind: int) -> bool:
    h = hdr.view(torch.int16).tolist()
    step = SYNC["step"]
    return tuple(h[:4]) == MAGIC and h[4] == (step & 0x7FFF) and h[5] == ((step >> 15) & 0x7FFF) and h[6] == kind

def sync_end_step():
    SYNC["phase"] = "eval"

def orthonormal_columns(rows: int, cols: int, seed: int) -> Tensor:
    """(rows, cols) with orthonormal columns, seed-derived on CPU so every rank agrees."""
    gen = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(rows, cols, generator=gen))[0][:, :cols].contiguous()

def anchor_lookup(tokens: Tensor, E: Tensor, P: Tensor, dtype: torch.dtype) -> Tensor:
    """anchor[tok] = E[tok] @ P^T  -> [mbs, 1024, d]. On stage 0 this is also the token embedding."""
    return F.embedding(tokens, E.to(dtype)) @ P.to(dtype).T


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
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = FFN_HIDDEN
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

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

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        # no nn.Embedding: the token embedding is anchor_E[0] @ P_0^T (rank R_ANCHOR), see GPTStage
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)
        # MAPL bridge parameters, held here so the parameter cap counts them.
        n_bound = num_layers - 1
        self.bridge_A = nn.ParameterList([nn.Parameter(torch.empty(model_dim, R_PROJ)) for _ in range(n_bound)])
        self.anchor_E = nn.ParameterList([nn.Parameter(torch.empty(vocab_size, R_ANCHOR)) for _ in range(num_layers)])
        self.alpha_r = nn.ParameterList([nn.Parameter(torch.empty(1)) for _ in range(n_bound)])
        self.beta = nn.ParameterList([nn.Parameter(torch.empty(1)) for _ in range(n_bound)])
        self.alpha_m = nn.ParameterList([nn.Parameter(torch.empty(1)) for _ in range(n_bound)])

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
def encode(x: Tensor, tokens: Tensor, A: Tensor) -> Tensor:
    """-> [mbs, 1024, R_PROJ + 1] bf16: coordinates of x in the column space of A, and the token
    ids bitcast into the last slot. The coordinates carry the gradient (to x and to A)."""
    coords = (x @ A.type_as(x)).to(torch.bfloat16)
    id_slot = tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)
    return torch.cat([coords, id_slot], dim=-1)

@torch.compiler.disable
def decode(x: Tensor, A: Tensor):
    """[mbs, 1024, R_PROJ + 1] off the wire -> (reconstruction coords @ A^T, token ids)."""
    # clamp: torch's shape inference runs the stage once on an uninitialized recv buffer
    tokens = x[..., R_PROJ].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
    coords = x[..., :R_PROJ].contiguous()
    return coords @ A.type_as(coords).T, tokens

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Flat bf16 payload = the coded tensor followed by EXTRA slots. In a training step the first
    TWO calls of each leg fill the slots with a tagged block (forward: the owner's current A as
    bf16; backward: the mirror's partial grad of A as bf16) and pay for them; every other
    microbatch leaves them zero and pays only for the coded tensor. Two calls, because the
    pipelining library's shape-inference forward may consume the first one."""
    flat = t.detach().reshape(-1)
    n_base = flat.numel()
    payload = torch.zeros(n_base + EXTRA, dtype=torch.bfloat16, device=t.device)
    payload[:n_base] = flat
    used = n_base * 2
    if SYNC["phase"] == "train":
        key = "bwd_pack" if backward else "fwd_pack"
        i = SYNC[key]
        SYNC[key] = i + 1
        if i < 2:
            if backward:
                body = SYNC["grad_outbox"]                       # mirror -> owner: dL/dA (partial)
            else:
                A = SYNC["A_out"]
                body = None if A is None else A.detach().to(torch.bfloat16)    # owner -> mirror: A
            if body is not None:
                payload[n_base:n_base + HEADER] = sync_header(KIND_G if backward else KIND_A, t.device)
                payload[n_base + HEADER:] = body.reshape(-1)
                used += EXTRA * 2
    return payload, used

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    n_base = math.prod(shape)
    if SYNC["phase"] == "train":
        key = "bwd_unpack" if backward else "fwd_unpack"
        i = SYNC[key]
        SYNC[key] = i + 1
        if i < 3 and sync_header_ok(payload[n_base:n_base + HEADER], KIND_G if backward else KIND_A):
            body = payload[n_base + HEADER:n_base + EXTRA].view(MODEL_DIM, R_PROJ)
            if backward:
                if SYNC.get("grad_inbox") is None:
                    SYNC["grad_inbox"] = body.clone()            # owner receives the mirror's partial grad
            elif SYNC["A_in"] is not None:
                SYNC["A_in"].data.copy_(body)                    # mirror adopts the owner's A (bf16-exact)
    return payload[:n_base].view(dtype).view(shape)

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
            self.norm1 = gpt.norm1
        self.block = gpt.blocks[stage_index]              # 1 layer per stage
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        # MAPL: this stage's anchor table (+ frozen seed-derived P), and its share of the bridges
        self.anchor = gpt.anchor_E[stage_index]
        self.register_buffer("P", orthonormal_columns(MODEL_DIM, R_ANCHOR, seed=2000 + stage_index))
        if not self.is_last:    # outbound boundary: this rank OWNS A_i and learns it with SPEL
            self.A_out = gpt.bridge_A[stage_index]
            self.alpha_r = gpt.alpha_r[stage_index]
            self.beta = gpt.beta[stage_index]
            SYNC["A_out"] = self.A_out
        if not self.is_first:   # inbound boundary: this rank MIRRORS A_{i-1} (overwritten from the wire)
            self.A_in = gpt.bridge_A[stage_index - 1]
            self.alpha_m = gpt.alpha_m[stage_index - 1]
            SYNC["A_in"] = self.A_in
            self.wire_meta = ((mbs, 1024, R_PROJ + 1), torch.bfloat16)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            h = self.norm1(anchor_lookup(tokens, self.anchor, self.P, torch.bfloat16))   # E_0 P_0^T is the embedding
            h_eff = h
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            h, tokens = decode(x, self.A_in)
            h = h + anchor_lookup(tokens, self.anchor, self.P, h.dtype)   # destination anchor
            h_eff = self.alpha_m.type_as(h) * h

        h_out = self.block(h_eff)
        if self.is_last:                 # returns the per-microbatch loss scalar
            logits = self.proj(self.norm2(h_out)).float()
            logits = 15 * logits * (logits.square() + 15**2).rsqrt()
            return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        z = self.alpha_r.type_as(h) * h + self.beta.type_as(h) * h_out   # hyper-connection update
        z = z - anchor_lookup(tokens, self.anchor, self.P, z.dtype)       # source anchor
        x = encode(z, tokens, self.A_out)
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
                update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


def polar_retract(X: Tensor, steps: int = 7) -> Tensor:
    """Cubic polar Newton-Schulz X <- 0.5 X (3I - X^T X): projects X back onto St(d, r)."""
    Xf = X.float()
    # spectral norm via power iteration so the iteration starts inside its basin
    v = torch.ones(Xf.size(1), 1, device=Xf.device) / Xf.size(1) ** 0.5   # deterministic start
    for _ in range(5):
        v = Xf.T @ (Xf @ v)
        v = v / (v.norm() + 1e-12)
    sigma = (Xf @ v).norm()
    Xf = Xf / (sigma * 1.01 + 1e-7)
    eye = torch.eye(Xf.size(1), device=Xf.device)
    for _ in range(steps):
        Xf = 0.5 * Xf @ (3 * eye - Xf.T @ Xf)
    return Xf.to(X.dtype)

class SPEL(torch.optim.Optimizer):
    """Stiefel-manifold steepest descent (MCSD with spectral-norm LMO) for the boundary projectors.

    role="owner"  : the sending rank. Combines its own partial dL/dA with the mirror's partial
                    (arrived on the wire during this step, one step stale), takes a Riemannian
                    Muon step and retracts. Its A is shipped to the mirror in the next step.
    role="mirror" : the receiving rank. Never updates A itself; exports its partial dL/dA so
                    the next backward leg carries it to the owner."""

    def __init__(self, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=0.0))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            A = group["params"][0]
            partial = None if A.grad is None else A.grad.detach().clone()
            A.grad = None
            if group["role"] == "mirror":
                SYNC["grad_outbox"] = None if partial is None else partial.to(torch.bfloat16)
                continue
            state = self.state[A]
            inbox = SYNC["grad_inbox"]
            SYNC["grad_inbox"] = None
            if "stash" in state and inbox is not None:
                g = state["stash"] + inbox.float()                # full gradient of the previous step
                buf = state.setdefault("momentum", torch.zeros_like(A))
                XtG = A.T @ g
                g_R = g - A @ (0.5 * (XtG + XtG.T))               # tangent projection at A
                buf.lerp_(g_R, 1 - group["momentum"])
                update = g_R.lerp_(buf, group["momentum"])          # nesterov, Muon convention
                update = zeropower_via_newtonschulz5(update).float()
                update *= max(1, A.size(-2) / A.size(-1)) ** 0.5
                A.sub_(group["lr"] * update)
                A.copy_(polar_retract(A))
            state["stash"] = partial

def ortho_residual(A: Tensor) -> float:
    return float(torch.linalg.norm(A.float().T @ A.float() - torch.eye(A.size(1), device=A.device)))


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
mbs = 16                   # sequences per microbatch
n_microbatches = batch_size // 1024 // mbs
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
print0(f"MAPL: R_PROJ={R_PROJ} R_ANCHOR={R_ANCHOR} FFN_HIDDEN={FFN_HIDDEN} | projector A {sum(p.numel() for p in model.bridge_A):,}"
       + f" | anchors E {sum(p.numel() for p in model.anchor_E):,} (E_0 doubles as the embedding) | hc scalars {3 * (NUM_LAYERS - 1)}"
       + f" | wire {2 * (R_PROJ + 1)} B/token/leg (+~{EXTRA * 2 * 4} B/step/boundary for the A sync)", console=True)
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
stage_mod.compile(dynamic=False)
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
stage_in, stage_out = None, None
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
schedule = Schedule1F1B(stage, n_microbatches=n_microbatches,
                        loss_fn=lambda out, tgt: out,
                        scale_grads=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 8500     # crosses 3.276 at step 8250 (Rule 5 picks the earliest val <= 3.276)

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name in ("A_out", "A_in"):     # same seed on both sides of a boundary -> identical init
            boundary = rank if name == "A_out" else rank - 1
            w.copy_(orthonormal_columns(MODEL_DIM, R_PROJ, seed=1000 + boundary))
        elif name == "anchor":            # stage 0: default-torch embedding init (norm1 follows); others: anchor output std 0.02
            w.normal_(std=1.0 if stage_mod.is_first else 0.02 * (MODEL_DIM / R_ANCHOR) ** 0.5)
        elif name == "alpha_r":
            w.fill_(ALPHA_R_INIT)
        elif name in ("beta", "alpha_m"):
            w.fill_(1.0)
        elif name.endswith("weight"):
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
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.004))
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2], lr=0.015))
    adamw_groups.append(dict(params=[stage_mod.anchor], lr=EMBED_LR if stage_mod.is_first else ANCHOR_LR))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    muon_lr = 0.025
    optimizer2 = Muon([p for p in stage_mod.block.parameters() if p.ndim >= 2],
                      lr=muon_lr, weight_decay=0.05)
    spel_groups = []
    if not stage_mod.is_last:
        spel_groups.append(dict(params=[stage_mod.A_out], role="owner"))
    if not stage_mod.is_first:
        spel_groups.append(dict(params=[stage_mod.A_in], role="mirror"))
    optimizer3 = SPEL(spel_groups, lr=SPEL_LR_SCALE * muon_lr)
    optimizers = [optimizer1, optimizer2, optimizer3]
    SYNC.update(grad_outbox=None, grad_inbox=None)
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=0.7):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta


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
            if not stage_mod.is_last:   # log only: A_0 stays on the manifold and its columns keep moving
                print0(f"step:{step} boundary_{rank} ortho_residual:{ortho_residual(stage_mod.A_out):.2e}"
                       + f" alpha_r:{float(stage_mod.alpha_r):.3f} beta:{float(stage_mod.beta):.3f}")
            with torch.no_grad():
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
        sync_begin_step(step)  # first microbatches of each leg carry tagged A / grad A (see pack/unpack)
        if stage_mod.is_first:
            schedule.step(inputs)
        elif stage_mod.is_last:
            # targets= is microbatched by the schedule into GPTStage.forward
            schedule.step(target=targets, targets=targets, return_outputs=False)
        else:
            schedule.step()
        sync_end_step()
        if step == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(step)
        for opt in optimizers:
            opt.step()
        stage_mod.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
