"""
train_gpt_ssn_stream_k2.py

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
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe
from torch.utils.checkpoint import checkpoint
from torch.func import functional_call
from torch.distributed.pipelining.schedules import _batch_p2p, _wait_batch_p2p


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
SSN_K = 2               # research: very narrow context; convergence unverified
assert 0 < SSN_K < MODEL_DIM 

FFN_HIDDEN = 12288
# Research variant: smaller forward payload; convergence is not yet verified.
FORWARD_BITS = 1
BACKWARD_BITS = 1
assert FORWARD_BITS == BACKWARD_BITS == 1
# Fixed forward scale; capacity also covers grouped backward scales.
WIRE_BYTES_PER_TOKEN = (SSN_K + 7) // 8 + 2
GRAD_SCALE_GROUP = 64
LOSS_CHUNK_TOKENS = 4096
FLUSH_BATCHES = 10
MICROBATCHES_PER_UPDATE = 1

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
        # Keep the update in native subspace coordinates. Lift only when an
        # attention/MLP input actually needs the full residual representation.
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class SubspaceEmbedding(nn.Module):
    def __init__(self, num_embeddings):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, SSN_K, dtype=torch.bfloat16))

    def forward(self, tokens):
        return F.embedding(tokens, self.weight)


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
    def __init__(self, dim: int, head_dim=128, subspace=False):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if subspace else Linear(hdim, dim)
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
    def __init__(self, dim: int, hdim: int, subspace=False):
        super().__init__()
        self.subspace = subspace
        self.attn = CausalSelfAttention(dim, subspace=subspace)
        self.mlp = MLP(dim, hdim, subspace=subspace)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, tokens: Tensor = None):
        if self.subspace:
            basis = ssn["U"].type_as(x)
            fixed = F.embedding(tokens, ssn["fixed"]).type_as(x)
            full = x @ basis.T + fixed
            x = x + self.attn(self.norm1(full))
            full = x @ basis.T + fixed
            return x + self.mlp(self.norm2(full))
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = SubspaceEmbedding(vocab_size)
        self.blocks = nn.ModuleList([Block(model_dim, FFN_HIDDEN,  # last block is full-rank
                                           subspace=i < num_layers - 1)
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

def normalize_wire_coordinates(coords: Tensor) -> Tensor:
    """Architectural per-token normalization, with its derivative in autograd."""
    return (F.rms_norm(coords.float(), (SSN_K,), eps=1e-4) / SSN_K**0.5).to(torch.bfloat16)

@torch.compiler.disable
def encode(coords: Tensor, tokens: Tensor) -> Tensor:
    # There is no full-width subtraction/projection at the boundary. The raw
    # state already is the exact low-dimensional architectural residual.
    ids = tokens.to(torch.uint16).contiguous().view(torch.bfloat16).unsqueeze(-1)
    return torch.cat((normalize_wire_coordinates(coords), ids), dim=-1)


@torch.compiler.disable
def decode(raw: Tensor):
    tokens = raw[..., SSN_K].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
    return raw[..., :SSN_K].contiguous(), tokens


def _stored_bf16_scale(peak: Tensor, qmax: int) -> Tensor:
    exact = torch.where(peak == 0, torch.ones_like(peak), peak / qmax)
    scale = exact.to(torch.bfloat16)
    return torch.where(scale.float() < exact, scale * (1 + 1 / 128), scale)


_BIT_SHIFTS = {}


def _bit_shifts(device):
    if device not in _BIT_SHIFTS:
        _BIT_SHIFTS[device] = torch.arange(8, dtype=torch.int16, device=device)
    return _BIT_SHIFTS[device]


def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    coords = t.detach()[..., :SSN_K].float()
    rows = coords.numel() // SSN_K
    if backward:
        count = (rows + GRAD_SCALE_GROUP - 1) // GRAD_SCALE_GROUP
        flat = coords.reshape(rows,SSN_K)
        padded = flat if rows % GRAD_SCALE_GROUP == 0 else F.pad(flat,(0,0,0,count*GRAD_SCALE_GROUP-rows))
        peak = padded.reshape(count,-1).abs().amax(-1)
        stored = torch.where(peak == 0, torch.zeros_like(peak, dtype=torch.bfloat16), _stored_bf16_scale(peak,1))
        denom = torch.where(stored == 0,torch.ones_like(stored),stored)
        scaled = (padded.reshape(count,GRAD_SCALE_GROUP,SSN_K)/denom.float().reshape(count,1,1))
        scaled = scaled.reshape(-1,SSN_K)[:rows].view_as(coords).clamp(-1,1)
        codes = (torch.rand_like(scaled) < (scaled+1)*.5).to(torch.uint8).flatten()
    else:
        codes = (coords >= 0).to(torch.uint8).flatten()
    if codes.numel()%8:
        codes = F.pad(codes,(0,8-codes.numel()%8))
    groups = codes.reshape(-1,8)
    packed = (groups << _bit_shifts(t.device)).sum(-1,dtype=torch.int16).to(torch.uint8)
    if packed.numel()%2:
        packed=F.pad(packed,(0,1))
    if backward:
        data=torch.cat((packed,stored.contiguous().view(torch.uint8).flatten()))
    else:
        ids=t.detach()[...,SSN_K].clone(memory_format=torch.contiguous_format)
        data=torch.cat((packed,ids.view(torch.uint8).flatten()))
    capacity=(rows*WIRE_BYTES_PER_TOKEN+1)//2*2
    assert data.numel()<=capacity
    payload=torch.zeros(capacity,dtype=torch.uint8,device=t.device)
    payload[:data.numel()].copy_(data)
    return payload.view(torch.bfloat16),data.numel()


def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape,dtype=meta
    assert shape[-1]==SSN_K+1 and dtype==torch.bfloat16
    rows=1
    for dim in shape[:-1]:
        rows*=dim
    qbytes=(rows*SSN_K+7)//8
    data=payload.detach().view(torch.uint8).flatten()
    codes=((data[:qbytes,None] >> _bit_shifts(payload.device)) & 1).flatten()[:rows*SSN_K]
    signs=(codes.reshape(rows,SSN_K).float()*2-1)
    offset=(qbytes+1)//2*2
    if backward:
        count=(rows+GRAD_SCALE_GROUP-1)//GRAD_SCALE_GROUP
        stored=data[offset:offset+2*count].view(torch.bfloat16)
        if rows%GRAD_SCALE_GROUP==0:
            coords=(signs.reshape(count,GRAD_SCALE_GROUP,SSN_K)*stored.float().reshape(count,1,1)).reshape(rows,SSN_K).to(dtype)
        else:
            coords=(signs*stored.repeat_interleave(GRAD_SCALE_GROUP)[:rows,None].float()).to(dtype)
        ids=torch.zeros(rows,1,dtype=dtype,device=payload.device)
    else:
        coords=signs.to(dtype)
        ids=data[offset:offset+2*rows].view(dtype).reshape(rows,1)
    return torch.cat((coords,ids),dim=-1).view(shape)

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

@torch.compile
def output_loss(x: Tensor, targets: Tensor, norm_weight: Tensor, proj_weight: Tensor, proj_bias: Tensor):
    x = F.rms_norm(x, (x.size(-1),), weight=norm_weight.type_as(x))
    logits = F.linear(x, proj_weight.type_as(x), proj_bias.type_as(x)).float()
    logits = 15 * logits * (logits.square() + 15**2).rsqrt()
    return F.cross_entropy(logits, targets, reduction="sum")



def checkpoint_module(module, *args):
    # Capture the actual version's tensors while functional_call has installed
    # them. Recompute must never silently use the newest live weights.
    parameters = dict(module.named_parameters())
    def run(*values):
        return functional_call(module, parameters, values)
    return checkpoint(run, *args, use_reentrant=False, preserve_rng_state=False)


class WeightVersions:
    def configure_versions(self, optimizers, set_hparams):
        self._versions = {}
        self._captured_updates = {}
        self._live_parameters = dict(self.named_parameters())
        self._optimizers = optimizers
        self._set_hparams = set_hparams
        self.optimizer_updates = 0
        self.max_staleness = 0

    def select_version(self, batch_id):
        if batch_id not in self._versions:
            self._versions[batch_id] = {
                name: p.detach().clone().requires_grad_(p.requires_grad)
                for name, p in self._live_parameters.items()}
            self._captured_updates[batch_id] = self.optimizer_updates
        self._active_version = batch_id

    def finish_version(self, batch_id):
        assert batch_id == self.optimizer_updates, (batch_id, self.optimizer_updates)
        parameters = self._versions.pop(batch_id)
        lag = self.optimizer_updates - self._captured_updates.pop(batch_id)
        self.max_staleness = max(self.max_staleness, lag)
        for name, p in self._live_parameters.items():
            grad = parameters[name].grad
            assert grad is not None, name
            p.grad = grad
        self._set_hparams(self.optimizer_updates)
        for optimizer in self._optimizers:
            optimizer.step()
        self.zero_grad(set_to_none=True)
        self.optimizer_updates += 1


class GPTStage(WeightVersions, nn.Module):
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
        if (not torch.is_grad_enabled() or not hasattr(self, "_versions")
                or getattr(self, "_functional_dispatch", False)):
            return self._forward_impl(x, used, targets)
        self._functional_dispatch = True
        try:
            return functional_call(self, self._versions[self._active_version],
                                   (x, used, targets))
        finally:
            self._functional_dispatch = False

    def _forward_impl(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.embed(tokens)
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, tokens = decode(x)

        if self.is_last:
            x = x @ ssn["U"].T.type_as(x) + F.embedding(tokens, ssn["fixed"]).type_as(x)
        # Checkpoints retain narrow coordinates on the first seven stages.
        x = (checkpoint_module(self.block, x, tokens)
             if torch.is_grad_enabled() else self.block(x, tokens))
        if self.is_last:                 # returns the per-microbatch loss scalar
            # Bound peak vocabulary-logit memory independently of the microbatch
            # size. Checkpointing recomputes each chunk during backward.
            flat = x.reshape(-1, x.size(-1))
            target = targets.reshape(-1)
            loss = torch.zeros((), dtype=torch.float32, device=x.device)
            for start in range(0, target.numel(), LOSS_CHUNK_TOKENS):
                args = (flat[start:start + LOSS_CHUNK_TOKENS], target[start:start + LOSS_CHUNK_TOKENS], self.norm2.gains, self.proj.weight, self.proj.bias)
                loss = loss + (checkpoint(output_loss, *args, use_reentrant=False)
                               if torch.is_grad_enabled() else output_loss(*args))
            return loss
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
#                Setup                 #
########################################


# The following schedule adapts PyTorch 2.14 Schedule1F1B, BSD-3-Clause.
# Copyright (c) 2016-present, Facebook, Inc. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice,
#    this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 3. Neither the name of the copyright holder nor the names of its contributors
#    may be used to endorse or promote products derived from this software
#    without specific prior written permission.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
class ScheduleStashed1F1B(Schedule1F1B):
    def __init__(self, stage, n_microbatches, loss_fn, scale_grads=False):
        assert not scale_grads
        super().__init__(stage, n_microbatches=n_microbatches,
                         loss_fn=loss_fn, scale_grads=False)
        self.batch_offset = 0
        # Validation is forward-only; GPipe permits two chunks on eight stages.
        self._validation_schedule = ScheduleGPipe(
            stage, n_microbatches=MICROBATCHES_PER_UPDATE,
            loss_fn=loss_fn, scale_grads=False)

    def _initialize_stage(self, args, kwargs, target=None, loss_kwargs=None):
        # Other drain windows share this stage and can replace its backward
        # buffers/chunk limit. Restore infrastructure before reusing a window.
        if (self._stage_backward_initialized
                and self._stage.chunks != self._n_microbatches):
            self._stage_backward_initialized = False
        super()._initialize_stage(args, kwargs, target, loss_kwargs=loss_kwargs)

    def eval(self, *args, **kwargs):
        assert not self._stage.submod._versions
        return self._validation_schedule.eval(*args, **kwargs)

    def _step_microbatches(self, arg_mbs: list | None=None, kwarg_mbs: list | None=None, target_mbs: list | None=None, losses: list | None=None, return_outputs: bool=True, loss_kwargs: dict[str, Any] | None=None):
        """
        Run one iteration of the pipeline schedule with list of microbatches.
        Will go through all the microbatches according to the 1F1B schedule.

        Args:
            microbatches: list of microbatch args.
            return_outputs: whether to return the outputs from the last stage.
            loss_kwargs: extra keyword arguments forwarded to the loss function.
        """
        arg_mbs, kwarg_mbs = self._check_inputs(arg_mbs, kwarg_mbs, target_mbs, losses)
        maybe_first_target = target_mbs[0] if target_mbs is not None else None
        self._initialize_stage(arg_mbs[0], kwarg_mbs[0], maybe_first_target, loss_kwargs)
        warmup_chunks = min(self._n_microbatches, self._num_stages - self._stage.stage_index)
        fwd_mb_index = 0
        bwd_mb_index = 0
        send_work: list[dist.Work] = []
        fwd_sends = []
        for _ in range(warmup_chunks):
            fwd_recvs = self._stage.get_fwd_recv_ops(fwd_mb_index)
            _wait_batch_p2p(_batch_p2p(fwd_recvs, desc='fwd_recv'))
            self._stage.submod.select_version(self.batch_offset + fwd_mb_index // MICROBATCHES_PER_UPDATE)
            output = self._stage.forward_one_chunk(fwd_mb_index, arg_mbs[fwd_mb_index], kwarg_mbs[fwd_mb_index], save_forward_output=return_outputs)
            _wait_batch_p2p(send_work)
            fwd_sends = self._stage.get_fwd_send_ops(fwd_mb_index)
            if fwd_mb_index != warmup_chunks - 1:
                send_work = _batch_p2p(fwd_sends, desc='fwd_send')
            self._maybe_compute_loss(self._stage, output, target_mbs, fwd_mb_index, loss_kwargs)
            fwd_mb_index += 1
        while True:
            bwd_recvs = self._stage.get_bwd_recv_ops(bwd_mb_index)
            _wait_batch_p2p(_batch_p2p(fwd_sends + bwd_recvs, desc='fwd_send_bwd_recv'))
            loss = self._maybe_get_loss(self._stage, bwd_mb_index)
            self._stage.backward_one_chunk(bwd_mb_index, loss=loss, last_backward=bwd_mb_index == self._n_microbatches - 1)
            if (bwd_mb_index + 1) % MICROBATCHES_PER_UPDATE == 0:
                self._stage.submod.finish_version(self.batch_offset + bwd_mb_index // MICROBATCHES_PER_UPDATE)
            bwd_sends = self._stage.get_bwd_send_ops(bwd_mb_index)
            bwd_mb_index += 1
            if fwd_mb_index == self._n_microbatches:
                break
            fwd_recvs = self._stage.get_fwd_recv_ops(fwd_mb_index)
            _wait_batch_p2p(_batch_p2p(bwd_sends + fwd_recvs, desc='bwd_send_fwd_recv'))
            self._stage.submod.select_version(self.batch_offset + fwd_mb_index // MICROBATCHES_PER_UPDATE)
            output = self._stage.forward_one_chunk(fwd_mb_index, arg_mbs[fwd_mb_index], kwarg_mbs[fwd_mb_index], save_forward_output=return_outputs)
            self._maybe_compute_loss(self._stage, output, target_mbs, fwd_mb_index, loss_kwargs)
            fwd_sends = self._stage.get_fwd_send_ops(fwd_mb_index)
            fwd_mb_index += 1
        send_work = _batch_p2p(bwd_sends, desc='bwd_send')
        while bwd_mb_index < self._n_microbatches:
            bwd_recvs = self._stage.get_bwd_recv_ops(bwd_mb_index)
            _wait_batch_p2p(_batch_p2p(bwd_recvs, desc='bwd_recv'))
            loss = self._maybe_get_loss(self._stage, bwd_mb_index)
            self._stage.backward_one_chunk(bwd_mb_index, loss=loss, last_backward=bwd_mb_index == self._n_microbatches - 1)
            if (bwd_mb_index + 1) % MICROBATCHES_PER_UPDATE == 0:
                self._stage.submod.finish_version(self.batch_offset + bwd_mb_index // MICROBATCHES_PER_UPDATE)
            _wait_batch_p2p(send_work)
            bwd_sends = self._stage.get_bwd_send_ops(bwd_mb_index)
            send_work = _batch_p2p(bwd_sends, desc='bwd_send')
            bwd_mb_index += 1
        _wait_batch_p2p(send_work)
        self._update_losses(self._stage, losses)
        self._stage.perform_reduce_grad(self._n_microbatches if self.scale_grads else 1)


def next_flush_batches(step: int, total_steps: int, wan_mode: str) -> int:
    """Drain at every original validation boundary without changing update size."""
    assert 0 <= step < total_steps and wan_mode in ('on', 'off')
    cooldown_start = (9 * total_steps + 9) // 10
    frequency = 10 if wan_mode == 'on' else (125 if step < cooldown_start else 25)
    boundary = min(total_steps, (step // frequency + 1) * frequency)
    if wan_mode == 'off' and step < cooldown_start:
        boundary = min(boundary, cooldown_start)
    return min(FLUSH_BATCHES, boundary - step)

def stream_program(rank, stages, total, pauses):
    """Pure scheduling program; both CPU simulation and NCCL execute these events."""
    fwd = bwd = 0
    send_work = None
    fwd_sends = []
    warmup = min(total, stages - rank)
    for _ in range(warmup):
        recvs = yield ('recv_ops', 'f', fwd)
        work = yield ('post', recvs)
        yield ('wait', work)
        yield ('forward', fwd)
        yield ('wait', send_work)
        fwd_sends = yield ('send_ops', 'f', fwd)
        if fwd != warmup - 1:
            send_work = yield ('post', fwd_sends)
        fwd += 1
    while True:
        recvs = yield ('recv_ops', 'b', bwd)
        work = yield ('post', fwd_sends + recvs)
        yield ('wait', work)
        yield ('backward', bwd)
        bwd_sends = yield ('send_ops', 'b', bwd)
        bwd += 1
        if bwd in pauses and bwd < total:
            recvs = (yield ('recv_ops', 'f', fwd)) if fwd < total else []
            work = yield ('post', bwd_sends + recvs)
            yield ('wait', work)
            bwd_sends = []
            prepared = fwd < total
            if prepared:
                # Run the normal frozen forward (receive + bill + compute)
                # BEFORE the clock stops. Only its unsent output is retained.
                yield ('forward', fwd)
                fwd += 1
            yield ('pause', bwd)
            if prepared:
                # Create the send stamp AFTER validation; no training message
                # is in flight, or its link delay hidden, during evaluation.
                fwd_sends = yield ('send_ops', 'f', fwd - 1)
                continue
        if fwd == total:
            break
        recvs = yield ('recv_ops', 'f', fwd)
        work = yield ('post', bwd_sends + recvs)
        yield ('wait', work)
        yield ('forward', fwd)
        fwd_sends = yield ('send_ops', 'f', fwd)
        fwd += 1
    send_work = yield ('post', bwd_sends)
    while bwd < total:
        recvs = yield ('recv_ops', 'b', bwd)
        work = yield ('post', recvs)
        yield ('wait', work)
        yield ('backward', bwd)
        yield ('wait', send_work)
        bwd_sends = yield ('send_ops', 'b', bwd)
        bwd += 1
        if bwd in pauses and bwd < total:
            work = yield ('post', bwd_sends)
            yield ('wait', work)
            bwd_sends = []
            yield ('pause', bwd)
        send_work = yield ('post', bwd_sends)
    yield ('wait', send_work)
    yield ('pause', total)


class StreamRuntime:
    """Keep future forward graphs across validation on one frozen training meter.

    At a pause all posted communication has completed, every receive is billed,
    and all ranks have the same optimizer update count. The last prepared
    forward output is sent only after evaluation and clock restart. No frozen
    method is overridden, skipped, or called twice for the same receive.
    """
    def __init__(self, stage, evaluation_stage, module, slots=32):
        self.stage, self.evaluation_stage, self.module = stage, evaluation_stage, module
        self.slots = slots
        self.initializer = ScheduleGPipe(stage, n_microbatches=slots,
            loss_fn=lambda out, target: out, scale_grads=False)
        self.validator = ScheduleGPipe(evaluation_stage, n_microbatches=1,
            loss_fn=lambda out, target: out, scale_grads=False)

    def configure(self, next_batch, total, pauses):
        self.next_batch, self.total = next_batch, total
        self.program = stream_program(self.stage.stage_index, self.stage.num_stages, total, set(pauses))
        self.response = None
        self.started = False
        self.forwarded = 0
        self.head_losses = {}
        self.stage.clear_runtime_states()
        self.stage.bwd_cache.clear()

    def eval(self, *args, **kwargs):
        # The evaluation stage owns separate buffers, preserving training graphs.
        return self.validator.eval(*args, **kwargs)

    def advance(self, target):
        if not self.started:
            self.first_batch = self.next_batch()
            inputs, targets = self.first_batch
            self.stage.has_backward = True
            self.initializer._initialize_stage(
                (inputs,) if self.stage.is_first else (),
                {'targets': targets} if self.stage.is_last else {},
                target=targets if self.stage.is_last else None)
            self.started = True
        while True:
            event = self.program.send(self.response)
            self.response = None
            kind = event[0]
            if kind in ('recv_ops', 'send_ops'):
                _, leg, batch = event
                slot = batch % self.slots
                if kind == 'recv_ops' and leg == 'f':
                    assert slot not in self.stage.fwd_cache, 'live activation ring overwritten'
                    for info in self.stage.args_recv_info[slot]:
                        if not info.is_root_arg and info.buffer is not None:
                            info.buffer.grad = None
                method = ('get_fwd_' if leg == 'f' else 'get_bwd_') + ('recv_ops' if kind == 'recv_ops' else 'send_ops')
                self.response = getattr(self.stage, method)(slot)
            elif kind == 'post':
                self.response = _batch_p2p(event[1])
            elif kind == 'wait':
                _wait_batch_p2p(event[1] or [])
            elif kind == 'forward':
                batch = event[1]
                assert batch == self.forwarded
                inputs, targets = self.first_batch if batch == 0 else self.next_batch()
                self.module.select_version(batch)
                slot = batch % self.slots
                assert slot not in self.stage.fwd_cache
                out = self.stage.forward_one_chunk(slot,
                    (inputs,) if self.stage.is_first else (),
                    {'targets': targets} if self.stage.is_last else {},
                    save_forward_output=False)
                if self.stage.is_last:
                    self.head_losses[slot] = out
                self.forwarded += 1
            elif kind == 'backward':
                batch = event[1]
                slot = batch % self.slots
                loss = self.head_losses.pop(slot) if self.stage.is_last else None
                self.stage.backward_one_chunk(slot, loss=loss)
                self.module.finish_version(batch)
            elif kind == 'pause':
                assert event[1] == target == self.module.optimizer_updates
                assert not self.stage.sent_at, 'unbilled training receive crosses pause'
                return
            else:
                raise RuntimeError(event)


# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl")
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
mbs = 512                  # one microbatch/update; still exactly 524288 tokens
n_microbatches = batch_size // 1024 // mbs
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

torch.manual_seed(20261031 + rank)
model = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(model.blocks) == world_size, "one stage (= one layer) per rank"
ssn_setup()  # seed-derived constants, identical on every rank and every trial
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
stage_mod.block.compile(dynamic=False)
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
wire_example = torch.zeros(mbs * 1024 * WIRE_BYTES_PER_TOKEN // 2,
                           dtype=torch.bfloat16, device=device, requires_grad=True)
used_example = torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True)
stage_in = (torch.zeros((mbs, 1024), dtype=torch.int32, device=device) if rank == 0
            else (wire_example, used_example))
stage_out = (torch.zeros((), dtype=torch.float32, device=device, requires_grad=True)
             if rank == world_size - 1 else (wire_example, used_example))
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
evaluation_stage = SimPipelineStage(stage_mod, rank, world_size, device,
    input_args=stage_in, output_args=stage_out)
schedule = StreamRuntime(stage, evaluation_stage, stage_mod)



num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 3000  # exploratory native-coordinate horizon; no target-loss claim

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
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
    if stage_mod.is_first:
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.525))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.003))
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2], lr=0.01125))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([p for p in stage_mod.block.parameters() if p.ndim >= 2],
                      lr=0.02, weight_decay=0.05)
    optimizers = [optimizer1, optimizer2]
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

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
    assert train_steps % 5 == 0
    stage_mod.configure_versions(optimizers, set_hparams)
    boundaries = []
    boundary = 0
    while boundary < train_steps:
        boundary += next_flush_batches(boundary, train_steps, WAN_MODE)
        boundaries.append(boundary)
    schedule.configure(lambda: next(train_loader), train_steps, boundaries)

    step = 0
    while step <= train_steps:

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
        # The drain window adapts to the unchanged validation boundaries.
        # Every original batch still produces its own optimizer update.
        flush_batches = next_flush_batches(step, train_steps, WAN_MODE)
        schedule.advance(step + flush_batches)
        assert stage_mod.optimizer_updates == step + flush_batches
        if step + flush_batches == train_steps:
            assert not stage_mod._versions
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+flush_batches}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + flush_batches):.2f}ms", console=True, log=False)
        step += flush_batches

dist.destroy_process_group()
