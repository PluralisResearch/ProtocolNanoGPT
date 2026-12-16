"""
train_gpt.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
Seven width-64 stages (FFN 768) feed nine width-1024 blocks (FFN 3072).
Token IDs are relayed losslessly for an additional final-stage embedding.
Every boundary transmits 64 quantized coordinates: 8/4-bit or 4/4-bit forward/backward.
Scales and byte counts travel in the frozen metered wire; no token-ID side channel.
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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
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
    def __init__(self, dim: int, ffn_dim=None):
        super().__init__()
        hdim = ffn_dim if ffn_dim is not None else 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, ffn_dim=None, embedding_skip=False):
        super().__init__()
        self.attn = CausalSelfAttention(dim, head_dim=min(128, dim))
        self.mlp = MLP(dim, ffn_dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        self.embedding_mix = (nn.Parameter(torch.tensor([1., 0.]))
                              if embedding_skip else None)

    def forward(self, x: Tensor, x0: Tensor = None):
        if self.embedding_mix is not None:
            a, b = self.embedding_mix.to(x.dtype).unbind()
            x = a * x + b * x0
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

def wire_config():
    # Modal snapshots change this literal for the 4/4 experiment, keeping the
    # submitted source self-contained and identical between WAN off/on.
    return dict(forward_bits=4, backward_bits=4, width=64)


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int,
                 boundary_dim: int = 64, num_stages: int = 8,
                 ffn_dim=None, narrow_ffn_dim=None, final_token_embedding=False):
        super().__init__()
        assert boundary_dim == wire_config()["width"]
        assert num_layers >= num_stages and model_dim % 128 == 0
        self.num_stages = num_stages
        self.boundary_dim = boundary_dim
        self.relay_tokens = final_token_embedding
        assert not final_token_embedding or vocab_size <= 65536
        self.final_embed = (nn.Embedding(vocab_size, model_dim).bfloat16()
                            if final_token_embedding else None)
        self.embed = nn.Embedding(vocab_size, boundary_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(boundary_dim, narrow_ffn_dim) for _ in range(num_stages - 1)]
                                   + [Block(model_dim, ffn_dim, embedding_skip=final_token_embedding) for _ in range(num_layers - num_stages + 1)])
        self.expand = Linear(boundary_dim, model_dim)
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(boundary_dim)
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

def encode(x: Tensor) -> Tensor:
    """May take any arguments but must return exactly ONE tensor."""
    return x

def decode(x: Tensor) -> Tensor:
    """Inverse of encode on the receiving stage. Receives wire_unpack's ONE tensor."""
    return x

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Symmetric per-token INT8/INT4, with float32 scales in the billed prefix.

    Forward uses nearest rounding; backward uses stochastic rounding. The BF16
    carrier holds raw bytes (possibly NaN bit patterns), never numeric codes.
    """
    if t.shape[-1] == wire_config()["width"] + 1:
        # The extra BF16 slot holds raw uint16 token IDs; gradients are zero.
        coords, ids = t[..., :-1].contiguous(), t[..., -1:].contiguous()
        payload, used = pack(coords, backward)
        carrier = torch.zeros_like(t, dtype=torch.bfloat16)
        raw = carrier.view(torch.uint8).flatten()
        raw[:used].copy_(payload.view(torch.uint8).flatten()[:used])
        if not backward:
            token_bytes = ids.view(torch.uint8).flatten()
            raw[used:used + token_bytes.numel()].copy_(token_bytes)
            used += token_bytes.numel()
        return carrier, used
    bits = wire_config()["backward_bits" if backward else "forward_bits"]
    assert bits in (4, 8) and t.shape[-1] == wire_config()["width"]
    values = t.detach().float()
    qmax = (1 << (bits - 1)) - 1
    maximum = values.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(maximum > 0, maximum.clamp_min(1e-30) / qmax,
                        torch.ones_like(maximum))
    normalized = (values / scale).clamp(-qmax, qmax)
    if backward:
        lower = normalized.floor()
        rounded = lower + (torch.rand_like(normalized) < normalized - lower)
    else:
        rounded = normalized.round()
    codes = (rounded.to(torch.int16) + qmax).to(torch.uint8).flatten()
    if bits == 4:
        codes = codes[0::2] | (codes[1::2] << 4)
    scales = scale.contiguous().view(torch.uint8).flatten()
    payload = torch.zeros_like(t, dtype=torch.bfloat16)
    raw = payload.view(torch.uint8).flatten()
    used = codes.numel() + scales.numel()
    assert used <= raw.numel()
    raw[:codes.numel()].copy_(codes)
    raw[codes.numel():used].copy_(scales)
    return payload, used


def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    if shape[-1] == wire_config()["width"] + 1:
        coord_shape = (*shape[:-1], shape[-1]-1)
        coords = unpack(payload, (coord_shape, dtype), backward)
        ids = torch.zeros((*shape[:-1], 1), dtype=torch.bfloat16, device=payload.device)
        if not backward:
            tokens = ids.numel()
            offset = tokens * (wire_config()["width"] * wire_config()["forward_bits"] // 8 + 4)
            raw = payload.contiguous().view(torch.uint8).flatten()
            ids.view(torch.uint8).flatten().copy_(raw[offset:offset+2*tokens])
        return torch.cat((coords, ids.to(dtype)), dim=-1)
    bits = wire_config()["backward_bits" if backward else "forward_bits"]
    count = 1
    for length in shape:
        count *= length
    assert shape[-1] == wire_config()["width"]
    n_codes = count * bits // 8
    n_scales = count // shape[-1]
    raw = payload.contiguous().view(torch.uint8).flatten()
    codes = raw[:n_codes]
    if bits == 4:
        codes = torch.stack((codes & 15, codes >> 4), dim=-1).flatten()
    scales = raw[n_codes:n_codes + 4 * n_scales].clone().view(torch.float32)
    values = codes.to(torch.float32).reshape(shape) - ((1 << (bits - 1)) - 1)
    return (values * scales.reshape(*shape[:-1], 1)).to(dtype)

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
        assert num_stages == gpt.num_stages
        self.compute_chunk_size = int(os.environ.get("FINAL_COMPUTE_CHUNK_SIZE", "64"))
        if self.compute_chunk_size < 1:
            raise ValueError("FINAL_COMPUTE_CHUNK_SIZE must be positive")
        self.boundary_dim = gpt.boundary_dim
        self.relay_tokens = gpt.relay_tokens
        if not self.is_first:
            self.wire_meta = ((mbs, 1024, self.boundary_dim + int(self.relay_tokens)), torch.bfloat16)
        if self.is_first:
            self.embed, self.norm1 = gpt.embed, gpt.norm1
        start = stage_index
        stop = len(gpt.blocks) if self.is_last else start + 1
        self.blocks = nn.ModuleList(list(gpt.blocks[start:stop]))
        if self.is_last:
            self.expand = gpt.expand
            self.final_embed = gpt.final_embed
            self.norm2, self.proj = gpt.norm2, gpt.proj

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:
            ids = x
            x = self.norm1(self.embed(x))
        else:
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x = decode(x)
            if self.relay_tokens:
                ids = (x[..., -1:].contiguous().view(torch.int16).to(torch.int32) & 65535).squeeze(-1)
                x = x[..., :-1].contiguous()

        if self.is_last:
            # One wire message can contain several local compute chunks. Save
            # only checkpoint inputs; backward recomputes one chunk at a time.
            loss = x.new_zeros((), dtype=torch.float32)
            for start in range(0, x.size(0), self.compute_chunk_size):
                sl = slice(start, start + self.compute_chunk_size)
                chunk_ids = ids[sl] if self.final_embed is not None else None
                args = (x[sl], chunk_ids, targets[sl])
                if torch.is_grad_enabled() and x.size(0) > self.compute_chunk_size:
                    loss = loss + checkpoint(self._final_loss, *args, use_reentrant=False)
                else:
                    loss = loss + self._final_loss(*args)
            return loss
        for block in self.blocks:
            x = block(x, None)
        if self.relay_tokens:
            id_bits = ids.to(torch.int16).contiguous().view(torch.bfloat16).unsqueeze(-1)
            x = torch.cat((x, id_bits), dim=-1)
        x = encode(x)
        # ===== FROZEN: the wire send — do not edit this line =====
        return wire_pack(x)
        # ===== END FROZEN =====

    def _final_loss(self, x, ids, targets):
        x = self.expand(x)
        x0 = self.final_embed(ids) if self.final_embed is not None else None
        if x0 is not None:
            x = x + x0
        for block in self.blocks:
            x = block(x, x0)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.reshape(-1), reduction="sum")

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


def stage_io_examples(stage_index, num_stages, microbatch_size, seq_len, device, relay_tokens=False):
    """Declare fixed BF16 carriers and FP64 count frames without running a forward."""
    shape = (microbatch_size, seq_len)
    frame = (torch.empty((*shape, wire_config()["width"] + int(relay_tokens)), dtype=torch.bfloat16, device=device, requires_grad=True),
             torch.empty(1, dtype=torch.float64, device=device, requires_grad=True))
    inputs = (torch.empty(shape, dtype=torch.int32, device=device)
              if stage_index == 0 else frame)
    outputs = (torch.empty((), dtype=torch.float32, device=device, requires_grad=True)
               if stage_index == num_stages - 1 else frame)
    return inputs, outputs


def make_stage_optimizers(stage_mod, *, fused=True):
    """Each stage owns its blocks; the last stage also optimizes the expansion."""
    adamw_groups = []
    if stage_mod.is_first:
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.7))
    if stage_mod.is_last:
        if stage_mod.final_embed is not None:
            adamw_groups.append(dict(params=[stage_mod.final_embed.weight], lr=0.7))
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.004))
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2], lr=0.015))
    adam = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10,
                 weight_decay=0.001, fused=fused)
    matrices = [p for name, p in stage_mod.named_parameters()
                if p.ndim >= 2 and name not in ("embed.weight", "final_embed.weight", "proj.weight")]
    muon = Muon(matrices, lr=0.025, weight_decay=0.05)
    return [adam, muon]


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
n_microbatches = int(os.environ.get("PIPELINE_MICROBATCHES", "8"))
if n_microbatches < world_size or (batch_size // 1024) % n_microbatches:
    raise ValueError("PIPELINE_MICROBATCHES must divide 512 and be at least 8 for 1F1B")
mbs = batch_size // 1024 // n_microbatches
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, num_layers=16, model_dim=1024, ffn_dim=3072,
            narrow_ffn_dim=768, final_token_embedding=True)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
print0(f"Mixed pipeline: blocks [1,1,1,1,1,1,1,9], widths [64]*7 + [1024], FFNs [768]*7 + [3072]*9, final embedding enabled; wire {wire_config()}", console=True)
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
async_enabled = os.environ.get("PIPELINE_ASYNC", "1") == "1"
upstream_grad_drop = float(os.environ.get("PIPELINE_GRAD_DROP", "0"))
if not async_enabled and upstream_grad_drop != 0:
    raise ValueError("PIPELINE_GRAD_DROP requires PIPELINE_ASYNC=1")
# functional_call stashes upstream parameters; keep that small path eager.
if not async_enabled or stage_mod.is_last:
    stage_mod.compile(dynamic=False)
# Static metadata describes the quantized carriers without executing the model.
stage_in, stage_out = stage_io_examples(rank, world_size, mbs, 1024, device, relay_tokens=stage_mod.relay_tokens)
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
schedule_cls = Schedule1F1B
print0(f"Pipeline: {schedule_cls.__name__}, {n_microbatches} communication microbatches, "
       f"{mbs} sequences/message, final compute chunks {stage_mod.compute_chunk_size}", console=True)
schedule = schedule_cls(stage, n_microbatches=n_microbatches,
                        loss_fn=lambda out, tgt: out,
                        scale_grads=False)

async_runner = None
if async_enabled:
    from experiments.async_pipeline import Async1F1B
    import experiments.async_pipeline as async_source
    print0("Async scheduler source:\n" + Path(async_source.__file__).read_text())
    async_runner = Async1F1B(stage, stage_mod, n_microbatches, drop_fraction=upstream_grad_drop)
    print0(f"Async 1F1B: batch-stashed upstream weights; drain at validation; "
           f"upstream gradients first {async_runner.keep_count}/{n_microbatches} microbatches (drop tail), "
           f"scale {n_microbatches / async_runner.keep_count:g}; GPU 8 trains on all", console=True)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 3500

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
        elif name.endswith("embedding_mix"):
            w.copy_(w.new_tensor([1., 0.]))
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    optimizers = make_stage_optimizers(stage_mod)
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
            if async_runner is not None:
                assert not async_runner.active, "Training must drain before validation"
                # Async windows prepare different chunk metadata; rebuild eval infra.
                schedule = Schedule1F1B(stage, n_microbatches=n_microbatches,
                                       loss_fn=lambda out, tgt: out, scale_grads=False)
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
        inputs, targets = (next(train_loader) if async_runner is None or not async_runner.active
                           else (None, None))
        train_loss = torch.zeros((), device=device)
        if async_runner is not None:
            # Stop exactly before the next frozen validation boundary.
            window_end = step + 1
            while window_end < train_steps:
                freq = 10 if WAN_MODE == "on" else (125 if window_end / train_steps < 0.9 else 25)
                if window_end % freq == 0:
                    break
                window_end += 1
            window_end = min(window_end, globals().get("_async_window_limit", train_steps))
            losses = []
            async_runner.step(inputs, targets, train_loader, window_end - step, losses)
            if stage_mod.is_last:
                train_loss = sum(loss.float() for loss in losses) / batch_size
        elif stage_mod.is_first:
            schedule.step(inputs)
        elif stage_mod.is_last:
            # targets= is microbatched by the schedule into GPTStage.forward
            losses = []
            schedule.step(target=targets, targets=targets, losses=losses, return_outputs=False)
            # Each microbatch returns a summed token loss; normalize once over
            # the whole global batch, independently of the microbatch count.
            train_loss = sum(loss.detach().float() for loss in losses) / batch_size
        else:
            schedule.step()
        if step == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(step)
        for opt in optimizers:
            opt.step()
        stage_mod.zero_grad(set_to_none=True)
        if async_runner is not None:
            async_runner.finish_step()
        # Monitoring scalar only: the loss lives on the final pipeline stage.
        if async_runner is None:
            dist.broadcast(train_loss, src=world_size - 1)
        # A collective here would reintroduce a per-update pipeline barrier.
        train_loss_value = train_loss.item() if async_runner is None or stage_mod.is_last else float("nan")
        approx_training_time = training_time + (time.perf_counter() - t0)
        log_train = ((lambda text, **kwargs: print(text, flush=True)) if async_runner is not None and stage_mod.is_last else
                     (lambda *args, **kwargs: None) if async_runner is not None else print0)
        log_train(f"step:{step+1}/{train_steps} train_loss:{train_loss_value:.5f} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True)

dist.destroy_process_group()
