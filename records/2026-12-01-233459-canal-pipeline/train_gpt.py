"""Protocol NanoGPT. k52 direct exits, repeated blocks, F6/B4 and versioned 1F1B.

Based on PluralisResearch/ProtocolNanoGPT, commit 3236399445fe80d17e12b28259705ac4d408c85a.
Derived from the NanoGPT speedrun (KellerJordan/modded-nanogpt).

MIT License

Copyright (c) 2026 Pluralis Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import math
import os
import time
import uuid
from pathlib import Path
from types import MethodType

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

MB = 64
WIRE_RANK = 52
EMBEDDING_RANK = 72
MLP_WIDTH = 4944
PERFORMANCE_PROFILE = "full"
HEAD_TRAIN_CHUNK = 8192 if PERFORMANCE_PROFILE == "full" else 2048
TRAIN_STEPS = 5500
TIMING_LIMIT = 80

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
    def __init__(self, dim):
        super().__init__()
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

    def forward(self, x):
        pos = torch.arange(x.size(1), dtype=torch.float32, device=x.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x.float().chunk(2, dim=-1)
        return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), 3).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim, head_dim=128, attention_scale=0.12, attention_width=None):
        super().__init__()
        attention_width = dim if attention_width is None else attention_width
        if attention_width <= 0 or head_dim <= 0 or head_dim % 4 or attention_width % head_dim:
            raise ValueError("head_dim must divide attention width and be a positive multiple of 4 for RoPE")
        if not math.isfinite(attention_scale) or attention_scale <= 0:
            raise ValueError("attention_scale must be finite and positive")
        self.num_heads, self.head_dim = attention_width // head_dim, head_dim
        self.attention_width = attention_width
        self.attention_scale = attention_scale
        self.q, self.k, self.v = Linear(dim, attention_width), Linear(dim, attention_width), Linear(dim, attention_width)
        self.proj, self.rotary = Linear(attention_width, dim), Rotary(head_dim)

    def forward(self, x):
        b, t, d = x.shape
        shape = (b, t, self.num_heads, self.head_dim)
        q, k, v = self.q(x).view(shape), self.k(x).view(shape), self.v(x).view(shape)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            scale=self.attention_scale, is_causal=True,
        ).transpose(1, 2)
        return self.proj(y.contiguous().view(b, t, self.attention_width))


class MLP(nn.Module):
    def __init__(self, dim, intermediate_dim):
        super().__init__()
        self.fc, self.proj = Linear(dim, intermediate_dim), Linear(intermediate_dim, dim)

    def forward(self, x):
        return self.proj(self.fc(x).relu().square())


class Block(nn.Module):
    def __init__(self, dim, intermediate_dim, *, head_dim=128, attention_scale=0.12,
                 attention_width=None):
        super().__init__()
        self.attn = CausalSelfAttention(dim, head_dim, attention_scale, attention_width)
        self.mlp = MLP(dim, intermediate_dim)
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def logits_loss(logits, targets):
    logits = logits.float()
    logits = 15 * logits * (logits.square() + 15**2).rsqrt()
    return F.cross_entropy(logits.view(targets.numel(), -1), targets.reshape(-1), reduction="sum")


def head_loss(norm, proj, x, targets):
    return logits_loss(proj(norm(x)), targets)


@torch.no_grad()
def initialize(model):
    for name, p in model.named_parameters():
        if name.endswith("weight"):
            if "proj" in name:
                p.zero_()
            elif "embed" in name:
                p.normal_()
            else:
                p.normal_(std=0.33**0.5 / p.size(-1)**0.5)
        elif name.endswith("bias"):
            p.zero_()
        elif name.endswith("gains"):
            p.normal_(mean=1, std=0)
        else:
            raise RuntimeError(f"Uninitialized parameter: {name}")


def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    x = update.bfloat16()
    if update.size(-2) > update.size(-1):
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(12):
        a = x @ x.mT
        b = -1.5 * a + 0.5 * a @ a
        x = 2 * x + b @ x
    if update.size(-2) > update.size(-1):
        x = x.mT
    return x * max(1, grad.size(-2) / grad.size(-1))**0.5


class Muon(torch.optim.Optimizer):
    def __init__(self, params, compiled=True, tensor_momentum=False):
        params = sorted(list(params), key=lambda p: p.size(), reverse=True)
        super().__init__(params, dict(lr=0.025, weight_decay=0.05, mu=0.95))
        self.update_fn = torch.compile(muon_update, dynamic=False) if compiled else muon_update
        self.tensor_momentum = tensor_momentum

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    raise RuntimeError("A Muon parameter has no gradient")
                state = self.state[p]
                if not state:
                    state["momentum"] = torch.zeros_like(p)
                mu = p.new_tensor(group["mu"]) if self.tensor_momentum else group["mu"]
                update = self.update_fn(p.grad, state["momentum"], mu=mu)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])

def ssn_encode(hidden, tokens, state):
    fixed = F.embedding(tokens, state.fixed).type_as(hidden)
    coordinates = ((hidden - fixed) @ state.U.type_as(hidden)).to(torch.bfloat16)
    # Bit reinterpretation is essential: numeric BF16 conversion loses token IDs.
    token_slot = tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)
    return torch.cat((coordinates, token_slot), dim=-1)


def ssn_decode(payload, state):
    rank = state.U.shape[1]
    tokens = payload[..., rank].detach().contiguous().view(torch.uint16).int()
    coordinates = payload[..., :rank].contiguous()
    hidden = (coordinates @ state.U.T.type_as(coordinates)
              + F.embedding(tokens, state.fixed).type_as(coordinates))
    return hidden, tokens

def generate_ssn_state(width, rank):
    # The reference used two identical CPU streams and discarded the same prefix.
    rng = torch.Generator(device="cpu").manual_seed(1337)
    basis = torch.linalg.qr(torch.randn(width, 256, generator=rng))[0][:, :rank].contiguous()
    fixed = torch.randn(50304, width, generator=rng).to(torch.bfloat16)
    return basis, fixed

def payload_layout(rank, bits, rows, backward=False, *, token_ids=True):
    if rank <= 0 or bits not in (2, 4, 6, 8, 16) or rank % (8 if bits == 2 else 4) or rows <= 0:
        raise ValueError("unsupported rank, precision or row count")
    coordinates = rows * rank * bits // 8
    scales = 0 if bits == 16 else rows * 2
    id_bytes = rows * 2 if token_ids and not backward else 0
    return dict(coordinates=coordinates, scales=scales, token_ids=id_bytes,
                used_bytes=coordinates + scales + id_bytes,
                metered_bytes=coordinates + scales + id_bytes + 8)


class CoordinateCodec:
    """Stateless packet codec; stochastic rounding uses checkpointed torch RNG."""
    fields = ["step", "boundary", "direction", "messages", "tokens", "metered_bytes",
              "bytes_per_token", "relative_rmse", "cosine_similarity"]

    def __init__(self, rank, forward_bits=4, backward_bits=4,
                 backward_rounding="stochastic", stats_every=0, *, token_ids=True):
        payload_layout(rank, forward_bits, 1, token_ids=token_ids)
        payload_layout(rank, backward_bits, 1, backward=True, token_ids=token_ids)
        if backward_rounding not in ("nearest", "stochastic") or stats_every < 0:
            raise ValueError("Invalid rounding policy or diagnostic interval")
        self.rank, self.forward_bits, self.backward_bits = rank, forward_bits, backward_bits
        self.token_ids = token_ids
        self.payload_width = rank + int(token_ids)
        self.backward_rounding, self.stats_every = backward_rounding, stats_every
        self.samples, self.step, self.file = None, None, None

    @torch.no_grad()
    def pack(self, tensor, backward=False):
        if tensor.dtype != torch.bfloat16 or tensor.shape[-1] != self.payload_width:
            raise ValueError("Codec needs BF16 tensors with its configured payload width")
        bits = self.backward_bits if backward else self.forward_bits
        rows = tensor.numel() // self.payload_width
        layout = payload_layout(self.rank, bits, rows, backward, token_ids=self.token_ids)
        values = tensor.reshape(rows, self.payload_width)
        coords = values[:, :self.rank].contiguous()
        pieces = []
        if bits == 16:
            pieces.append(coords.view(torch.uint8).reshape(-1))
        else:
            qmax = (1 << (bits - 1)) - 1
            full = coords.float()
            maximum = full.abs().amax(dim=-1, keepdim=True)
            scale = (maximum / qmax).to(torch.bfloat16)
            # Use the serialized scale during quantization, too. Rounding it
            # upward prevents an accidentally smaller range and biased clipping.
            scale = torch.where(scale.float() * qmax < maximum,
                                torch.nextafter(scale, torch.full_like(scale, float("inf"))), scale)
            scale = torch.where(maximum == 0, torch.ones_like(scale), scale)
            normalized = (full / scale.float()).clamp(-qmax, qmax)
            if backward and self.backward_rounding == "stochastic":
                lower = normalized.floor()
                quantized = lower + (torch.rand_like(normalized) < normalized - lower)
            else:
                quantized = normalized.round()
            codes = (quantized.to(torch.int16) + qmax).to(torch.uint8)
            if bits == 6:
                # Little-endian bit stream: four codes fill three bytes.
                a, b, c, d = codes.reshape(-1, 4).unbind(dim=1)
                packed = torch.stack((a | (b << 6), (b >> 2) | (c << 4),
                                      (c >> 4) | (d << 2)), dim=1).flatten()
            else:
                lanes = 8 // bits
                grouped = codes.reshape(-1, lanes)
                packed = grouped[:, 0].clone()
                for lane in range(1, lanes):
                    packed.bitwise_or_(grouped[:, lane] << (bits * lane))
            pieces.extend((packed, scale.contiguous().view(torch.uint8).reshape(-1)))
        if self.token_ids and not backward:
            # Token IDs can have NaN bit patterns as BF16. Never perform numeric
            # operations on this lane, including casts through floating point.
            pieces.append(values[:, self.rank:].contiguous().view(torch.uint8).reshape(-1))
        raw = torch.cat(pieces)
        if raw.numel() != layout["used_bytes"]:
            raise RuntimeError("Packet length differs from the byte budget")
        container = torch.zeros_like(tensor, memory_format=torch.contiguous_format)
        container.view(torch.uint8).reshape(-1)[:raw.numel()].copy_(raw)
        return container, raw.numel()

    @torch.no_grad()
    def unpack(self, container, meta, backward=False):
        shape, dtype = meta
        if dtype != torch.bfloat16 or shape[-1] != self.payload_width:
            raise ValueError("Invalid decoded tensor metadata")
        rows = math.prod(shape[:-1])
        bits = self.backward_bits if backward else self.forward_bits
        layout = payload_layout(self.rank, bits, rows, backward, token_ids=self.token_ids)
        raw = container.contiguous().view(torch.uint8).reshape(-1)
        if raw.numel() < layout["used_bytes"]:
            raise ValueError("Truncated packet container")
        count = layout["coordinates"]
        if bits == 16:
            coords = raw[:count].view(torch.bfloat16).reshape(rows, self.rank).clone()
        else:
            mask, qmax = (1 << bits) - 1, (1 << (bits - 1)) - 1
            if bits == 6:
                a, b, c = raw[:count].reshape(-1, 3).unbind(dim=1)
                lanes = (a & mask, ((a >> 6) | (b << 2)) & mask,
                         ((b >> 4) | (c << 4)) & mask, c >> 2)
            else:
                lanes = [(raw[:count] >> shift).bitwise_and(mask) for shift in range(0, 8, bits)]
            codes = torch.stack(lanes, dim=-1).reshape(rows, self.rank)
            scale_bytes = raw[count:count + layout["scales"]]
            if scale_bytes.storage_offset() % 2:
                scale_bytes = scale_bytes.clone()
            scale = scale_bytes.view(torch.bfloat16).reshape(rows, 1)
            coords = ((codes.to(torch.int16) - qmax).float() * scale.float()).to(dtype)
        if not self.token_ids:
            return coords.reshape(shape)
        if backward:
            ids = torch.zeros((rows, 1), dtype=dtype, device=container.device)
        else:
            offset = count + layout["scales"]
            id_bytes = raw[offset:offset + layout["token_ids"]]
            if id_bytes.storage_offset() % 2:
                id_bytes = id_bytes.clone()
            ids = id_bytes.view(dtype).reshape(rows, 1).clone()
        return torch.cat((coords, ids), dim=-1).reshape(shape)

codec = CoordinateCodec(WIRE_RANK, 6, 4)
pack, unpack = codec.pack, codec.unpack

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

class _SplitLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, layer):
        ctx.save_for_backward(x, weight)
        # Deposit dW and db on the weight version used by this forward.
        ctx.weight_leaf, ctx.bias_leaf = weight, bias
        ctx.queue = layer._early_queue
        return F.linear(x, weight.to(x.dtype), bias.to(x.dtype))

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dx = dy.matmul(weight.to(dy.dtype)) if ctx.needs_input_grad[0] else None
        ctx.queue.pending.append((ctx.weight_leaf, ctx.bias_leaf, x, dy))
        return dx, None, None, None


@torch.compiler.disable
def _linear_forward(module, x):
    if not torch.is_grad_enabled():
        return F.linear(x, module.weight.to(x.dtype), module.bias.to(x.dtype))
    return _SplitLinear.apply(x, module.weight, module.bias, module)


class EarlyGradient:
    def __init__(self):
        self.pending = []

    def install_linears(self, modules):
        for module in modules:
            module._early_queue = self
            module.forward = MethodType(_linear_forward, module)

    def install(self, block, *, attention=False):
        modules = (block.mlp.fc, block.mlp.proj)
        if attention:
            a = block.attn
            modules += (a.q, a.k, a.v, a.proj)
        self.install_linears(modules)
        return len(modules)

    @torch.no_grad()
    def after_send(self):
        if not self.pending:
            raise RuntimeError("Upstream send has no deferred weight gradients")
        for weight, bias, x, dy in self.pending:
            x = x.reshape(-1, x.size(-1))
            dy = dy.reshape(-1, dy.size(-1))
            for parameter, grad in ((weight, dy.T @ x), (bias, dy.sum(dim=0))):
                grad = grad.to(parameter.dtype)
                if parameter.grad is None:
                    parameter.grad = grad
                else:
                    parameter.grad.add_(grad)
        self.pending.clear()

class CoordinateOutputBlock(nn.Module):
    """Return the full attention residual and the MLP update in wire coordinates."""

    def __init__(self, block, rank):
        super().__init__()
        self.attn = block.attn
        self.mlp = block.mlp
        self.mlp.proj = Linear(self.mlp.fc.out_features, rank)
        self.norm1, self.norm2 = block.norm1, block.norm2

    def forward(self, hidden):
        residual = hidden + self.attn(self.norm1(hidden))
        return residual, self.mlp(self.norm2(residual))


class Full(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50304, EMBEDDING_RANK, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList(Block(864, MLP_WIDTH, head_dim=96) for _ in range(16))
        self.proj, self.norm2 = Linear(864, 50304), RMSNorm(864)
        # The DAS reference replaces the seven exit projections after
        # constructing the full model and before seeded initialization.
        for index in range(1, 14, 2):
            self.blocks[index] = CoordinateOutputBlock(self.blocks[index], WIRE_RANK)

def block_pair(block, x):
    return block(block(x))


def coordinate_pair(block, x, basis):
    residual, update = block(x)
    return block(residual + F.linear(update, basis.type_as(residual)))

class RepeatedBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, basis=None):
        if basis is None:
            return pair_fn(self.block, x)
        return coordinate_pair_fn(self.block, x, basis)


class OutputHead(nn.Module):
    def __init__(self, norm, proj):
        super().__init__()
        self.norm, self.proj = norm, proj

    def forward(self, x, targets):
        return head_fn(self.norm, self.proj, x, targets)


def run_module(module, *args, recompute=False):
    if recompute and torch.is_grad_enabled():
        # Re-enter the exact forward version during backward recomputation.
        weights = dict(module.named_parameters())
        return checkpoint(functional_call, module, weights, args,
                          use_reentrant=False, preserve_rng_state=False)
    return module(*args)

def encode_stage_exit(x, tokens, state, coordinate_update):
    payload = ssn_encode(x, tokens, state)
    if coordinate_update is not None:
        payload = torch.cat((payload[..., :-1] + coordinate_update, payload[..., -1:]), dim=-1)
    return payload

class Core(nn.Module):
    def __init__(self, full, index):
        super().__init__()
        self.is_first, self.is_last = index == 0, index == 7
        self.wire_meta = ((MB, 1024, codec.payload_width), torch.bfloat16)
        self.state = nn.Module()
        u, fixed = generate_ssn_state(864, EMBEDDING_RANK)
        self.register_buffer("embedding_basis", u)
        self.state.register_buffer("U", u[:, :WIRE_RANK].contiguous())
        self.state.register_buffer("fixed", fixed)
        if self.is_first:
            self.embed = full.embed
        self.blocks = nn.ModuleList(RepeatedBlock(block) for block in full.blocks[2*index:2*index+2])
        if self.is_last:
            self.head = OutputHead(full.norm2, full.proj)

    def forward(self, x, used=None, targets=None):
        if self.is_first:
            tokens = x
            x = self.embed(tokens) @ self.embedding_basis.T.to(torch.bfloat16) + F.embedding(tokens, self.state.fixed)
        else:
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, tokens = ssn_decode(x, self.state)
        recompute = self.is_first or PERFORMANCE_PROFILE == "baseline"
        x = run_module(self.blocks[0], x, recompute=recompute)
        if self.is_last:
            x = run_module(self.blocks[1], x, recompute=recompute)
            training = torch.is_grad_enabled()
            chunk = HEAD_TRAIN_CHUNK if training else 2048
            rows = zip(x.reshape(-1, 864).split(chunk), targets.reshape(-1).split(chunk))
            if training and PERFORMANCE_PROFILE == "full":
                # Save the projection and recompute the loss to bound FP32 logits.
                return sum(checkpoint(logits_fn, self.head.proj(self.head.norm(h)), y,
                                      use_reentrant=False, preserve_rng_state=False) for h, y in rows)
            return sum(run_module(self.head, h, y, recompute=training) for h, y in rows)
        x, update = run_module(self.blocks[1], x, self.state.U, recompute=recompute)
        x = encode_stage_exit(x, tokens, self.state, update)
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

def learning_rates(update):
    if update <= 4200:
        scale = 1 - (update - 1) / 5800
        return scale, scale
    anchor = 1 - 4200 / 5800
    def cooldown(end):
        return 0.01 + (anchor - 0.01) * (1 - math.sqrt(min(1., (update - 4200) / (end - 4200))))
    return cooldown(5400), cooldown(5200)


class VersionedStage(nn.Module):
    """Optimize one model and retain the two latest forward weight versions."""
    def __init__(self, core, index, count):
        super().__init__()
        self.core = core
        self.is_first, self.is_last = core.is_first, core.is_last
        self.prefix = 7 - index
        self.count = count
        self.version = self.fwd = self.bwd = 0
        self.stale_counts = {}
        self.snapshots = {0: self.snapshot()}
        self.early = EarlyGradient()
        self.deferred = 0
        if not self.is_first:
            full = PERFORMANCE_PROFILE == "full"
            self.deferred = 2 * self.early.install(core.blocks[0].block, attention=full)
            if full:
                self.deferred += 2 * self.early.install(core.blocks[1].block, attention=True)
            if full and self.is_last:
                self.early.install_linears((core.head.proj,))
                self.deferred += math.ceil(MB * 1024 / HEAD_TRAIN_CHUNK)
        groups = [dict(params=[p for p in core.parameters() if p.ndim < 2], lr=.01125)]
        if self.is_first:
            groups.append(dict(params=[core.embed.weight], lr=.525))
        if self.is_last:
            groups.append(dict(params=[core.head.proj.weight], lr=.003))
        adam = torch.optim.AdamW(groups, betas=(.8, .95), eps=1e-10, weight_decay=.001, fused=True)
        muon = Muon((p for p in core.blocks.parameters() if p.ndim >= 2), tensor_momentum=True)
        muon.param_groups[0]["lr"] = .02
        self.opts = (adam, muon)
        owned = []
        for optimizer in self.opts:
            for group in optimizer.param_groups:
                group["initial_lr"] = group["lr"]
                owned.extend(group["params"])
        assert len(owned) == len(set(owned)) and set(owned) == set(self.parameters())

    @torch.no_grad()
    def snapshot(self):
        # These plain tensors are working copies, outside the module and optimizer.
        return {name: p.detach().clone().requires_grad_() for name, p in self.core.named_parameters()}

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.core(*args, **kwargs)
        step, mb = divmod(self.fwd, self.count)
        lag = int(step > 0 and mb < self.prefix)
        wanted = step - lag
        self.stale_counts[step] = self.stale_counts.get(step, 0) + lag
        self.fwd += 1
        return functional_call(self.core, self.snapshots[wanted], args, kwargs)

    @torch.no_grad()
    def finished_backward(self):
        self.bwd += 1
        if self.bwd % self.count:
            return
        assert self.stale_counts.pop(self.version) == (self.prefix if self.version else 0)
        bank0 = self.snapshots.get(self.version - self.version % 2, {})
        bank1 = self.snapshots.get(self.version - (1 - self.version % 2), {})
        for name, parameter in self.core.named_parameters():
            a, b = bank0.get(name), bank1.get(name)
            grad0, grad1 = (leaf.grad if leaf is not None else None for leaf in (a, b))
            grad = grad0 if grad1 is None else grad1 if grad0 is None else grad0.add_(grad1)
            assert grad is not None, name
            parameter.grad = grad
            for leaf in (a, b):
                if leaf is not None:
                    leaf.grad = None
        if self.version == 0:
            assert torch.stack([p.grad.detach().abs().amax().isfinite() for p in self.parameters()]).all().item()
        adamw, muon = self.opts
        muon.param_groups[0]["mu"] = .85 + .12 * min(self.version / 500, 1.)
        for opt, scale in zip(self.opts, learning_rates(self.version + 1)):
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * scale
            opt.step()
        self.core.zero_grad(set_to_none=True)
        self.version += 1
        self.snapshots.pop(self.version - 2, None)
        self.snapshots[self.version] = self.snapshot()


def attach_training_hooks(stage, mod):
    # All actual P2P operations, frames and delays use the official stage.
    forward, backward, send = stage.forward_one_chunk, stage.backward_one_chunk, stage.get_bwd_send_ops
    pending = None
    prepared = False

    def send_ops(bwd_chunk_id):
        nonlocal prepared
        ops = send(bwd_chunk_id)
        if not mod.is_first:
            assert pending == bwd_chunk_id and ops and not prepared
            prepared = True
        return ops

    def finish():
        nonlocal pending, prepared
        if pending is not None:
            assert prepared and len(mod.early.pending) == mod.deferred
            mod.early.after_send()
            mod.finished_backward()
            pending, prepared = None, False

    def forward_one(fwd_chunk_id, *args, **kwargs):
        finish()
        return forward(fwd_chunk_id, *args, **kwargs)

    def backward_one(bwd_chunk_id, *args, **kwargs):
        nonlocal pending
        finish()
        result = backward(bwd_chunk_id, *args, **kwargs)
        if mod.is_first:
            mod.finished_backward()
        else:
            pending = bwd_chunk_id
        return result

    stage.get_bwd_send_ops = send_ops
    stage.forward_one_chunk = forward_one
    stage.backward_one_chunk = backward_one
    return finish

code = Path(__file__).read_text()
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group("nccl", device_id=device)
rank, world_size = dist.get_rank(), dist.get_world_size()
assert rank == device.index and torch.cuda.device_count() == 8
assert "H100" in torch.cuda.get_device_name(device) and torch.cuda.is_bf16_supported()
train_steps = TRAIN_STEPS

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

print0("=" * 100)
print0(f"Running PyTorch {torch.__version__} CUDA {torch.version.cuda} on {torch.cuda.get_device_name(device)} "
       f"with world_size {world_size} schedule 1F1B wan_mode {WAN_MODE}", console=True)
print0(f"Performance profile: {PERFORMANCE_PROFILE}", console=True)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====

# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

torch.manual_seed(42)
model = Full()
initialize(model)

# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====

assert num_params == 203_671_660
core = Core(model, rank).to(device)
del model
pair_fn = torch.compile(block_pair, dynamic=False)
coordinate_pair_fn = torch.compile(coordinate_pair, dynamic=False)
head_fn = torch.compile(head_loss, dynamic=False)
logits_fn = torch.compile(logits_loss, dynamic=False)
n_microbatches = batch_size // (MB * 1024)
stage_mod = VersionedStage(core, rank, n_microbatches)
frame = (torch.empty(core.wire_meta[0], dtype=torch.bfloat16, device=device, requires_grad=True),
         torch.empty(1, dtype=torch.float64, device=device, requires_grad=True))
stage_in = torch.empty((MB, 1024), dtype=torch.int32, device=device) if rank == 0 else frame
stage_out = torch.empty((), dtype=torch.float32, device=device, requires_grad=True) if rank == 7 else frame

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

assert sum(stage_totals) == num_params
finish_backward = attach_training_hooks(stage, stage_mod)
validation_stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
val_schedule = Schedule1F1B(validation_stage, n_microbatches=n_microbatches,
                            loss_fn=lambda out, target: out, scale_grads=False)
torch.cuda.manual_seed(42 + rank)


def train():
    global simulating
    group_start = 0
    pending_x, pending_y = [], []
    schedule = None
    scheduled_updates = 0
    # ===== FROZEN: data + clock — do not edit between these markers =====
    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    # start the clock
    training_time = 0
    last_val_step = 0
    windows = []  # per-window step_avg of the timing run
    steady_found = False
    dist.barrier()
    t0 = time.perf_counter()
    # ===== END FROZEN =====
    for step in range(train_steps + 1):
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
            assert not pending_x and not pending_y and stage_mod.version == step
            val_loss = torch.zeros((), device=device)
            with torch.no_grad():
                for x, y in zip(val_inputs.split(512), val_targets.split(512), strict=True):
                    if rank == 0:
                        val_schedule.eval(x)
                    elif rank == 7:
                        losses = []
                        val_schedule.eval(target=y, targets=y, losses=losses, return_outputs=False)
                        val_loss += sum(value.float() for value in losses)
                    else:
                        val_schedule.eval()
            # ===== FROZEN: scoring + steady state — do not edit between these markers =====
            val_loss /= val_tokens
            dist.broadcast(val_loss, src=world_size - 1)  # loss materializes on the last rank
            print0(f"step:{step}/{train_steps} val_loss:{val_loss.item():.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            if step == train_steps:
                reached = "REACHED" if float(val_loss) <= TARGET_LOSS else "MISSED"
                print0(f"TARGET {TARGET_LOSS} {reached} final val_loss:{float(val_loss):.5f}",
                       console=True)
            # steady state: the three latest windows agree within 1% (window 1 is compile and never counts).
            if WAN_MODE == "on" and step == val_step_freq:
                wire_start, time_start = stage.wire_bits, training_time
            if WAN_MODE == "on" and step > val_step_freq and not steady_found:
                windows.append(step_avg)
                wire = torch.tensor([float(stage.wire_bits - wire_start)], dtype=torch.float64, device=device)
                dist.all_reduce(wire)   # each rank counts only its own inbound wire
                if len(windows) >= 3 and max(windows[-3:]) / min(windows[-3:]) - 1 < 0.01:
                    steady = sorted(windows[-3:])[1]
                    T = train_steps * steady
                    bytes_per_token = wire.item() / 8 / (world_size - 1) / (batch_size * (step - val_step_freq))
                    print0(f"STEADY at step:{step} step_avg:{1000*steady:.2f}ms"
                           + f" bytes_per_token:{bytes_per_token:.1f}")
                    print0(f"T = {train_steps} steps x {steady:.4f}s = {T:.1f}s", console=True)
                    steady_found = True
            # a run timed to the end also prints its average step after window 1: T = q x this step_avg
            if WAN_MODE == "on" and step == train_steps:
                full_avg = (training_time - time_start) / (step - val_step_freq)
                wire = torch.tensor([float(stage.wire_bits - wire_start)], dtype=torch.float64, device=device)
                dist.all_reduce(wire)
                bytes_per_token = wire.item() / 8 / (world_size - 1) / (batch_size * (step - val_step_freq))
                print0(f"FULL at step:{step} step_avg:{1000*full_avg:.2f}ms bytes_per_token:{bytes_per_token:.1f}", console=True)
            # ===== END FROZEN =====
            if steady_found:
                break
            if WAN_MODE == "off" and val_loss.item() <= TARGET_LOSS:
                print0(f"First passing validation: step={step} loss={val_loss.item():.9f}", console=True)
                break
            if WAN_MODE == "on" and step == TIMING_LIMIT:
                raise RuntimeError(f"No qualifying steady window in {TIMING_LIMIT} updates")
            # ===== FROZEN: clock restart — do not edit between these markers =====
            # start the clock again
            simulating = WAN_MODE == "on"
            dist.barrier()
            t0 = time.perf_counter()
            # ===== END FROZEN =====

        if step == train_steps:
            break
        inputs, targets = next(train_loader)
        if rank == 0:
            pending_x.append(inputs)
        if rank == 7:
            pending_y.append(targets)
        end = step + 1
        next_freq = 10 if WAN_MODE == "on" else (125 if end / train_steps < .9 else 25)
        group = end - group_start
        # Bound receive-buffer allocations in both runs. Preserve version
        # selection across every drain, including official validation boundaries.
        if group < 10 and end != train_steps and end % next_freq:
            continue
        if group != scheduled_updates:
            schedule = Schedule1F1B(stage, n_microbatches=n_microbatches * group,
                                    loss_fn=lambda out, target: out, scale_grads=False)
            scheduled_updates = group
        if rank == 0:
            schedule.step(torch.cat(pending_x), return_outputs=False)
        elif rank == 7:
            y = torch.cat(pending_y)
            schedule.step(target=y, targets=y, return_outputs=False)
        else:
            schedule.step(return_outputs=False)
        finish_backward()
        torch.cuda.synchronize()
        assert stage_mod.version == end
        if end == 10:
            local_peak = torch.tensor([torch.cuda.max_memory_allocated() / 2**30], device=device)
            peaks = [torch.empty_like(local_peak) for _ in range(world_size)]
            dist.all_gather(peaks, local_peak)
            print0("First-window peak allocated GiB: " + ", ".join(f"{p.item():.2f}" for p in peaks),
                   console=True)
        pending_x.clear()
        pending_y.clear()
        group_start = end


train()
dist.barrier()
dist.destroy_process_group()

