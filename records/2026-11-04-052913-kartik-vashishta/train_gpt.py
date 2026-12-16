"""
train_gpt.py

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

# Configure cuBLAS before torch or CUDA initialization.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
if torch.cuda.is_initialized():
    raise RuntimeError("CUDA was initialized before deterministic configuration")
torch.use_deterministic_algorithms(True, warn_only=False)
if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
    raise RuntimeError("strict deterministic algorithms are unavailable")
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B


"""Per-rank, drained table-pipeline checkpoints; segment clocks remain untouched."""
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


def _table_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _table_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _table_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _table_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_table_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_table_cpu(item) for item in value)
    return copy.deepcopy(value)


def table_optimizer_identity(model, optimizers):
    names = {id(p): name for name, p in model.named_parameters()}
    seen, result = [], []
    for optimizer in optimizers:
        groups = []
        for group in optimizer.param_groups:
            if 'initial_lr' not in group:
                raise ValueError('optimizer initial_lr is required')
            parameters = [names.get(id(p)) for p in group['params']]
            if None in parameters:
                raise ValueError('optimizer parameter is not owned by model')
            seen.extend(parameters)
            options = {k: v for k, v in group.items() if k not in ('params', 'lr', 'initial_lr')}
            groups.append({'names': parameters, 'initial_lr': group['initial_lr'], 'options': options})
        result.append({'optimizer': type(optimizer).__module__ + '.' + type(optimizer).__qualname__, 'groups': groups})
    if len(seen) != len(set(seen)) or set(seen) != set(names.values()):
        raise ValueError('optimizer ownership is not an exact partition')
    return json.loads(_table_json(result))


def table_require_drained(model, stage, adapter):
    coordinator = getattr(model, '_split_compilation', None)
    if coordinator is None or getattr(coordinator, 'active', True):
        raise ValueError('table coordinator is missing or active')
    coordinator.assert_drained()
    if getattr(adapter, 'active', True) or getattr(adapter, 'chunks', None):
        raise ValueError('pipeline adapter is active or retains chunks')
    if getattr(stage, 'fwd_cache', None) or getattr(stage, 'backward_state', None):
        raise ValueError('pipeline stage retains forward/backward work')
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError('model gradients have not been cleared')


def table_capture_rng():
    numpy = np.random.get_state()
    return {'python': random.getstate(),
            'numpy': [numpy[0], torch.tensor(numpy[1].astype(np.int64)), *numpy[2:]],
            'cpu': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            'cuda_device': torch.cuda.current_device() if torch.cuda.is_available() else None}


def table_restore_rng(state):
    random.Random().setstate(state['python'])
    name, keys, position, has_gauss, cached = state['numpy']
    np.random.RandomState().set_state((name, keys.numpy().astype(np.uint32), position, has_gauss, cached))
    cpu = state['cpu']
    if not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8 or cpu.shape != torch.get_rng_state().shape:
        raise ValueError('CPU RNG state differs')
    cuda = state['cuda']
    if torch.cuda.is_available():
        if (state['cuda_device'] != torch.cuda.current_device() or not isinstance(cuda, torch.Tensor)
            or cuda.dtype != torch.uint8 or cuda.shape != torch.cuda.get_rng_state().shape):
            raise ValueError('CUDA RNG device or state differs')
    elif cuda is not None or state['cuda_device'] is not None:
        raise ValueError('CUDA RNG unavailable for checkpoint')
    random.setstate(state['python'])
    np.random.set_state((name, keys.numpy().astype(np.uint32), position, has_gauss, cached))
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state(cuda, device=state['cuda_device'])


def table_loader_cursor(shard_token_counts, batch_size, consumed_batches):
    if (type(batch_size) is not int or batch_size <= 0 or type(consumed_batches) is not int
        or consumed_batches < 0 or not shard_token_counts
        or any(type(n) is not int or n <= batch_size for n in shard_token_counts)):
        raise ValueError('invalid frozen loader cursor')
    shard = position = 0
    for _ in range(consumed_batches):
        if position + batch_size + 1 >= shard_token_counts[shard]:
            shard, position = shard + 1, 0
        if shard >= len(shard_token_counts):
            raise ValueError('checkpoint consumes beyond dataset')
        position += batch_size
    return {'consumed_batches': consumed_batches, 'shard_index': shard, 'token_position': position,
            'batch_size': batch_size, 'shard_token_counts': list(shard_token_counts)}


def table_batch_hash(batch):
    digest = hashlib.sha256()
    def visit(value):
        if isinstance(value, torch.Tensor):
            header = _table_json({'shape': list(value.shape), 'dtype': str(value.dtype)}).encode()
            raw = value.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
            digest.update(b'T' + len(header).to_bytes(8, 'big') + header + len(raw).to_bytes(8, 'big') + raw)
        elif isinstance(value, (tuple, list)):
            digest.update((b'(' if isinstance(value, tuple) else b'[') + len(value).to_bytes(8, 'big'))
            for child in value: visit(child)
        else:
            raise TypeError('loader batch must contain tensors and tuples/lists')
    visit(batch)
    return digest.hexdigest()


def table_peek_loader(loader):
    iterator = iter(loader)
    batch = next(iterator)
    return itertools.chain((batch,), iterator), table_batch_hash(batch)


def table_replay_loader(loader, consumed_batches, expected_next_hash):
    if type(consumed_batches) is not int or consumed_batches < 0:
        raise ValueError('invalid replay batch count')
    iterator = iter(loader)
    for _ in range(consumed_batches): next(iterator)
    replayed, observed = table_peek_loader(iterator)
    if observed != expected_next_hash:
        raise ValueError('next frozen-loader batch differs')
    return replayed, observed


def _table_write_once(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    claim = path.with_name(path.name + '.claim')
    claim.mkdir()
    temp = None
    try:
        if path.exists(): raise FileExistsError(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.tmp-', delete=False) as handle:
            temp = Path(handle.name)
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(temp, path)
    finally:
        if temp is not None: temp.unlink(missing_ok=True)
        claim.rmdir()


def _table_write_json(path, value):
    _table_write_once(path, lambda handle: handle.write((_table_json(value) + '\n').encode()))


class TableCheckpointStore:
    """Caller handles CUDA synchronization, cross-rank barriers, and durable volume commits."""
    def __init__(self, root, rank, world_size=8):
        if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
            raise ValueError('invalid checkpoint rank/world size')
        self.root, self.rank, self.world_size = Path(root), rank, world_size

    def _folder(self, generation):
        if type(generation) is not int or generation < 0:
            raise ValueError('invalid checkpoint generation')
        return self.root / f'generation-{generation:012d}'

    def save_generation(self, generation, model, optimizers, stage, adapter, identity, cursor, next_batch_hash,
                        *, trial=0, horizon=3000, segment=0):
        table_require_drained(model, stage, adapter)
        if (type(generation) is not int or not 0 < generation <= horizon or horizon != 3000
            or type(trial) is not int or trial < 0 or type(segment) is not int or segment < 0
            or not isinstance(identity, dict) or not all(k in identity for k in ('source','data','runtime','config'))
            or not isinstance(next_batch_hash, str) or len(next_batch_hash) != 64
            or any(c not in '0123456789abcdef' for c in next_batch_hash)):
            raise ValueError('invalid checkpoint identity or generation')
        expected = table_loader_cursor(cursor['shard_token_counts'], cursor['batch_size'], cursor['consumed_batches'])
        if cursor != expected or cursor['consumed_batches'] != generation:
            raise ValueError('checkpoint loader cursor differs')
        common = json.loads(_table_json({'schema': 'table-checkpoint-v1', 'generation': generation,
            'world_size': self.world_size, 'identity': identity, 'cursor': cursor, 'next_batch_hash': next_batch_hash,
            'trial': trial, 'horizon': horizon, 'segment': segment,
            'phase': 'post_optimizer_drained_next_update'}))
        metadata = dict(common, rank=self.rank)
        state = {'metadata': metadata, 'model': _table_cpu(model.state_dict()),
                 'optimizers': _table_cpu([o.state_dict() for o in optimizers]),
                 'optimizer_identity': table_optimizer_identity(model, optimizers), 'rng': table_capture_rng()}
        folder = self._folder(generation); path = folder / f'rank-{self.rank:05d}.pt'
        _table_write_once(path, lambda handle: torch.save(state, handle))
        receipt = {'metadata': metadata, 'file': path.name, 'sha256': _table_sha(path), 'bytes': path.stat().st_size}
        _table_write_json(folder / f'rank-{self.rank:05d}.json', receipt)
        return receipt

    def _verify(self, generation, identity):
        folder = self._folder(generation); receipts = []; common = None
        for rank in range(self.world_size):
            receipt = json.loads((folder / f'rank-{rank:05d}.json').read_text())
            metadata = receipt['metadata']; current = {k: v for k, v in metadata.items() if k != 'rank'}
            if (metadata['rank'] != rank or metadata['generation'] != generation
                or metadata['world_size'] != self.world_size or metadata['identity'] != identity
                or metadata['schema'] != 'table-checkpoint-v1' or receipt['file'] != f'rank-{rank:05d}.pt'
                or (common is not None and current != common)):
                raise ValueError('mixed checkpoint generation or identity')
            common = current
            path = folder / receipt['file']
            if receipt['bytes'] != path.stat().st_size or receipt['sha256'] != _table_sha(path):
                raise ValueError('checkpoint rank file changed')
            payload = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            if payload['metadata'] != metadata:
                raise ValueError('checkpoint payload metadata differs')
            receipts.append(receipt)
        return common, receipts

    def commit_generation(self, generation, identity):
        if self.rank != 0: raise ValueError('only rank zero can commit')
        common, receipts = self._verify(generation, identity)
        manifest = {'metadata': common, 'ranks': receipts}
        path = self._folder(generation) / 'manifest.json'
        _table_write_json(path, manifest)
        return {'manifest': manifest, 'sha256': _table_sha(path)}

    def load_generation(self, generation, model, optimizers, stage, adapter, identity):
        table_require_drained(model, stage, adapter)
        folder = self._folder(generation)
        manifest = json.loads((folder / 'manifest.json').read_text())
        common, receipts = self._verify(generation, identity)
        if manifest != {'metadata': common, 'ranks': receipts}:
            raise ValueError('committed manifest differs')
        state = torch.load(folder / receipts[self.rank]['file'], map_location='cpu', weights_only=True, mmap=True)
        if state['optimizer_identity'] != table_optimizer_identity(model, optimizers):
            raise ValueError('optimizer identity differs')
        if len(state['optimizers']) != len(optimizers): raise ValueError('optimizer count differs')
        model.load_state_dict(state['model'], strict=True, assign=False)
        for optimizer, saved in zip(optimizers, state['optimizers']): optimizer.load_state_dict(saved)
        table_restore_rng(state['rng'])
        return common


# Checkpoint controls are separate from the fixed learning configuration.
_table_process_start = time.monotonic()


def _table_checkpoint_identity(batch_size):
    import platform
    files = None
    if rank == 0:
        files = []
        for path in sorted(Path("data/fineweb10B").glob("fineweb_*.bin")):
            with path.open("rb") as stream:
                header = np.frombuffer(stream.read(1024), dtype="<i4")
            if len(header) != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
                raise ValueError("checkpoint dataset header differs")
            tokens = int(header[2])
            if path.stat().st_size != 1024 + 2 * tokens:
                raise ValueError("checkpoint dataset size differs")
            files.append({"name": path.name, "sha256": _table_sha(path),
                          "bytes": path.stat().st_size, "tokens": tokens})
        if not files:
            raise ValueError("checkpoint dataset is empty")
    shared = [files]
    dist.broadcast_object_list(shared, src=0)
    runtime = {"python": platform.python_version(), "torch": str(torch.__version__),
               "torch_git": torch.version.git_version, "cuda": torch.version.cuda,
               "cudnn": torch.backends.cudnn.version(),
               "strict": torch.are_deterministic_algorithms_enabled(),
               "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
               "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
               "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
               "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
               "efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
               "math_sdp": torch.backends.cuda.math_sdp_enabled(),
               "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
               "cudnn_tf32": torch.backends.cudnn.allow_tf32,
               "matmul_precision": torch.get_float32_matmul_precision(),
               "math_reduction": torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()}
    identity = {"source": hashlib.sha256(code.encode()).hexdigest(), "data": shared[0],
                "runtime": runtime, "config": {"horizon": 3000, "seed": 12345,
                "world_size": world_size, "batch_size": batch_size,
                "n_microbatches": n_microbatches, "wan_mode": WAN_MODE}}
    identities = [None] * world_size
    dist.all_gather_object(identities, identity)
    if any(other != identity for other in identities):
        raise ValueError("checkpoint rank identities differ")
    return identity


def _table_controls():
    root = os.environ.get("TABLE_CHECKPOINT_ROOT", "")
    resume = int(os.environ.get("TABLE_RESUME_GENERATION", "0"))
    stop = int(os.environ.get("TABLE_STOP_AFTER_UPDATES", "0"))
    checkpoint = int(os.environ.get("TABLE_CHECKPOINT_AFTER_UPDATES", "0"))
    seconds = int(os.environ.get("TABLE_SEGMENT_SECONDS", "0"))
    segment = int(os.environ.get("TABLE_SEGMENT_INDEX", "0"))
    if (not 0 <= resume < 3000 or not 0 <= stop <= 3000 or not 0 <= checkpoint < 3000
        or (checkpoint and checkpoint <= resume) or seconds < 0 or segment < 0
        or (stop and stop <= resume) or (resume and not segment)
        or (segment and not resume)):
        raise ValueError("invalid checkpoint segment controls")
    if (resume or stop or checkpoint or seconds or segment) and not root:
        raise ValueError("checkpoint controls require a checkpoint root")
    if root and (WAN_MODE != "off" or num_trials != 1):
        raise ValueError("checkpoint continuation requires one loss trajectory")
    return root, resume, stop, seconds, segment, checkpoint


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
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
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
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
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
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    return t.detach().clone(), t.numel() * t.element_size()

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    return payload.view(dtype).view(shape)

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
            self.embed, self.norm1 = gpt.embed, gpt.norm1
        self.block = gpt.blocks[stage_index]              # 1 layer per stage
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, gpt.blocks[stage_index].attn.q.in_features), torch.bfloat16)

    def clear_evaluation_losses(self):
        self._split_compilation.assert_drained()
        if self._split_compilation.active:
            raise RuntimeError("cannot clear validation losses during an active batch")
        self.evaluation_losses.clear()

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        mode = getattr(self, "_transport_mode", None)
        coordinator = getattr(self, "_split_compilation", None) if mode else None
        if mode:
            coordinator.assert_compiled_owner(self)
        if self.is_first:
            x = initial_raw(x) if mode == "owner" else self.norm1(self.embed(x))
        else:
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x = decode(x)
        if mode == "owner":
            frame = None if coordinator.bypassing or not torch.is_grad_enabled() else coordinator.next_forward()
            x = self.owner(x, frame)
        elif mode == "dense":
            if coordinator.bypassing:
                losses = tuple(coordinator.worker._tile_loss(x[start:start + 8], targets[start:start + 8], None)
                               for start in range(0, x.shape[0], 8))
                return torch.stack(losses).sum()
            if not torch.is_grad_enabled():
                losses = coordinator.worker.evaluate(x, targets)
                self.evaluation_losses.extend(loss.detach() for loss in losses)
                return torch.stack(losses).sum()
            if not x.requires_grad:
                raise RuntimeError("dense frame transport must require input gradients")
            return _DenseFunction.apply(x, targets, coordinator, coordinator.next_forward())
        else:
            x = self.block(x)
            if self.is_last:
                logits = self.proj(self.norm2(x)).float()
                logits = 15 * logits * (logits.square() + 15**2).rsqrt()
                return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        x = encode(x)
        # ===== FROZEN: the wire send — do not edit this line =====
        return wire_pack(x)
        # ===== END FROZEN =====


class _DenseGPTStage(GPTStage):
    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [64, 1024]
            x = self.norm1(self.embed(x))
        else:                            # x is the wire payload and used is its declared byte count
            x = local_dense_unpack(x, used, self.wire_meta)
            x = decode(x)

        x = self.block(x)
        if self.is_last:                 # returns the per-microbatch loss scalar
            logits = self.proj(self.norm2(x)).float()
            logits = 15 * logits * (logits.square() + 15**2).rsqrt()
            return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        x = encode(x)
        return local_dense_pack(x)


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
mbs = 64                   # sequences per wire frame
n_microbatches = batch_size // 1024 // mbs
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, num_layers=8, model_dim=1024)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
"""Partition an AOT backward graph so parameter gradients run on a later call.

This is a PyTorch 2.14 research primitive for pure, single-call stage cores. It
does not by itself prove that arbitrary custom/fused backward code defers dW.
"""

from collections import deque
from contextlib import contextmanager
import operator

import torch
from functorch.compile import make_boxed_func
from torch._functorch.aot_autograd import aot_function
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_arg


def _dependencies(values):
    found = set()

    def visit(value):
        if isinstance(value, Node) and value not in found:
            found.add(value)
            map_arg((value.args, value.kwargs), visit)
        return value

    map_arg(values, visit)
    return found


def _input_signature(value):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            raise RuntimeError("only strided tensor inputs are admitted")
        return ("tensor", tuple(value.shape), tuple(value.stride()), value.dtype,
                value.device, value.layout, value.requires_grad)
    if value is None or isinstance(value, (bool, int, float, str)):
        return (type(value), value)
    raise RuntimeError("compiled inputs must be tensors or immutable scalar values")


def _partition_backward(module, input_count, parameters):
    """Cut the input-gradient closure from the parameter-gradient outputs."""
    nodes = list(module.graph.nodes)
    outputs = next(n for n in nodes if n.op == "output").args[0]
    if not isinstance(outputs, (list, tuple)) or len(outputs) != input_count + len(parameters):
        raise RuntimeError("unexpected AOT backward output signature")
    inputs, weights = outputs[:input_count], outputs[input_count:]
    if any(weight is None for weight in weights):
        raise RuntimeError("all compiled parameters must contribute a gradient")

    dx_nodes = _dependencies(inputs)
    dw_nodes = _dependencies(weights)
    if any(isinstance(weight, Node) and weight in dx_nodes for weight in weights):
        raise RuntimeError("a complete weight gradient is needed by input backward")
    shapes = {tuple(param.shape) for param in parameters}
    structural_ops = {
        operator.getitem,
        torch.ops.aten.alias.default, torch.ops.aten.detach.default,
        torch.ops.aten.t.default, torch.ops.aten.transpose.int,
        torch.ops.aten.view.default, torch.ops.aten.reshape.default,
        torch.ops.aten.permute.default, torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.dim, torch.ops.aten.squeeze.default,
        torch.ops.aten.expand.default, torch.ops.aten.slice.Tensor,
        torch.ops.aten.select.int, torch.ops.aten.as_strided.default,
        torch.ops.aten._to_copy.default, torch.ops.aten.clone.default,
        torch.ops.prims.convert_element_type.default,
        torch.ops.prims.iota.default,
    }
    for node in nodes:
        if node.op not in {"placeholder", "call_function", "output"}:
            raise RuntimeError(f"unsupported backward graph operation: {node.op}")
        schema = getattr(node.target, "_schema", None)
        if schema is not None and schema.is_mutable:
            raise RuntimeError(f"mutable backward operation is unsupported: {node.target}")
        # A fused backward can return both dX and a complete dW in one call.
        # A getitem-level cut does not defer that operation. Conservatively
        # reject a shared tuple-producing op with any parameter-shaped output.
        value = node.meta.get("val")
        if node in dx_nodes and node in dw_nodes and node.op == "call_function":
            shape = tuple(value.shape) if isinstance(value, torch.Tensor) else None
            if shape is not None and (shape in shapes or shape[::-1] in shapes) and node.target not in structural_ops:
                raise RuntimeError(f"shared parameter-shaped operation may compute weight gradients early: {node.target}")
        if node in dx_nodes and node in dw_nodes and isinstance(value, (tuple, list)):
            if any(isinstance(item, torch.Tensor) and
                   (tuple(item.shape) in shapes or tuple(item.shape)[::-1] in shapes)
                   for item in value):
                raise RuntimeError(f"shared fused backward may compute weight gradients early: {node.target}")

    # dW-only nodes consume placeholders or values already produced by dX.
    # Preserve only the crossing frontier, not a second copy of the dX graph.
    dw_only = dw_nodes - dx_nodes
    frontier = set()

    def crossing(node):
        if isinstance(node, Node) and node in dx_nodes:
            frontier.add(node)
        return node

    for node in nodes:
        if node in dw_only:
            map_arg((node.args, node.kwargs), crossing)
    map_arg(weights, crossing)
    frontier = [node for node in nodes if node in frontier and node.op != "placeholder"]
    placeholders = [node for node in nodes if node.op == "placeholder"]

    dx_graph, dx_map = Graph(), {}
    # Keep all original placeholders: the AOT boxed call supplies these in order.
    for node in nodes:
        if node.op == "placeholder" or node in dx_nodes:
            dx_map[node] = dx_graph.node_copy(node, lambda value: dx_map[value])
    dx_graph.output((map_arg(inputs, lambda value: dx_map[value]),
                     tuple(dx_map[value] for value in frontier)))
    dx_module = GraphModule(module, dx_graph)

    dw_graph, dw_map = Graph(), {}
    for node in placeholders:
        if node in dw_nodes:
            dw_map[node] = dw_graph.placeholder(node.name)
    for node in frontier:
        dw_map[node] = dw_graph.placeholder("saved_" + node.name)
    for node in nodes:
        if node in dw_only and node.op != "placeholder":
            dw_map[node] = dw_graph.node_copy(node, lambda value: dw_map[value])
    dw_graph.output(map_arg(weights, lambda value: dw_map[value]))
    # The original dW closure includes ancestors of nodes now supplied by the
    # dX frontier. Those ancestors are not necessarily needed by the cut graph.
    # Keep the boxed-call selection exactly aligned with its live placeholders.
    selected = []
    for index, node in enumerate(placeholders):
        if node not in dw_nodes:
            continue
        copied = dw_map[node]
        if copied.users:
            selected.append(index)
        else:
            dw_graph.erase_node(copied)
    dw_module = GraphModule(module, dw_graph)
    return dx_module, dw_module, selected


class CompiledSplit:
    """Compile `function(*inputs, *params)` and queue a split weight backward.

    Parameters must be the same leaves passed to the user's optimizer. A call to
    ``dw_builder()`` must immediately follow each autograd backward, and its
    returned callable must run exactly once after the upstream send was posted.
    """

    def __init__(self, function, parameters, input_count, backend="aot_eager"):
        if torch.__version__.split("+")[0] != "2.14.0":
            raise RuntimeError("compiled split is source-pinned to PyTorch 2.14.0")
        if backend not in {"aot_eager", "inductor"}:
            raise ValueError("backend must be aot_eager or inductor")
        self.parameters = tuple(parameters)
        if not self.parameters or any(not p.is_leaf or not p.requires_grad for p in self.parameters):
            raise ValueError("parameters must be trainable leaves")
        if len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError("parameter identities must be unique")
        if input_count < 1:
            raise ValueError("at least one input is required")
        self.input_count = input_count
        self.backend = backend
        self.original_function = function
        self.pending = deque()
        self.outstanding = set()
        self._bypass_depth = 0
        self._training_signature = None
        self.dx_graph = self.dw_graph = None

        def compile_graph(graph):
            if backend == "inductor":
                return torch.compile(graph, backend="inductor", fullgraph=True, dynamic=False)
            return graph.forward

        def fw_compiler(graph, _examples):
            return make_boxed_func(compile_graph(graph))

        def bw_compiler(graph, _examples):
            dx_graph, dw_graph, selected = _partition_backward(
                graph, input_count, self.parameters)
            self.dx_graph, self.dw_graph = dx_graph, dw_graph
            dx, dw = compile_graph(dx_graph), compile_graph(dw_graph)

            def backward(*args):
                if self.pending:
                    raise RuntimeError("previous deferred backward was not captured by dw_builder")
                if torch.is_grad_enabled():
                    raise RuntimeError("higher-order gradients are unsupported")
                if any(p._backward_hooks or p._post_accumulate_grad_hooks for p in self.parameters):
                    raise RuntimeError("parameter backward hooks are unsupported")
                dx_values, frontier = dx(*args)
                retained = tuple(args[index] for index in selected) + tuple(frontier)
                versions = tuple(param._version for param in self.parameters)
                saved_versions = tuple(value._version if isinstance(value, torch.Tensor) else None
                                       for value in retained)
                ticket = object()
                self.outstanding.add(ticket)

                def run_weights():
                    if ticket not in self.outstanding:
                        raise RuntimeError("deferred weight backward already executed")
                    if any(p._version != v for p, v in zip(self.parameters, versions)):
                        raise RuntimeError("parameters changed before deferred weight backward")
                    if any(isinstance(value, torch.Tensor) and value._version != version
                           for value, version in zip(retained, saved_versions)):
                        raise RuntimeError("saved backward input changed before deferred weight backward")
                    with torch.no_grad():
                        gradients = dw(*retained)
                        if len(gradients) != len(self.parameters) or any(g is None for g in gradients):
                            raise RuntimeError("compiled parameter gradient is missing")
                        if any(not isinstance(g, torch.Tensor) or g.shape != p.shape or
                               g.dtype != p.dtype or g.device != p.device
                               for p, g in zip(self.parameters, gradients, strict=True)):
                            raise RuntimeError("compiled parameter gradient metadata mismatch")
                        for param, grad in zip(self.parameters, gradients, strict=True):
                            if param.grad is None:
                                # Distinct parameters may receive the same graph
                                # output or an alias of an input; optimizer
                                # updates must not mutate other gradients.
                                param.grad = grad.detach().clone(memory_format=torch.preserve_format)
                            else:
                                param.grad.add_(grad)
                    self.outstanding.remove(ticket)

                self.pending.append(run_weights)
                return tuple(dx_values) + (None,) * len(self.parameters)

            return make_boxed_func(backward)

        self.function = aot_function(function, fw_compiler=fw_compiler, bw_compiler=bw_compiler)

    def __call__(self, *inputs):
        if len(inputs) != self.input_count:
            raise ValueError("incorrect number of core inputs")
        # PipelineStage probes shapes and runs validation without gradients.
        # Do not let that initialize aot_function's training cache as inference.
        if self._bypass_depth or not torch.is_grad_enabled():
            return self.original_function(*inputs, *self.parameters)
        signature = tuple(_input_signature(value) for value in (*inputs, *self.parameters))
        if self._training_signature is None:
            self._training_signature = signature
        elif signature != self._training_signature:
            raise RuntimeError("compiled training input or parameter metadata changed")
        return self.function(*inputs, *self.parameters)

    @contextmanager
    def bypass(self):
        """Run real eager forward/backward for pipeline metadata initialization."""
        self.assert_drained()
        self._bypass_depth += 1
        try:
            yield
        finally:
            self._bypass_depth -= 1

    def dw_builder(self):
        if len(self.pending) != 1:
            raise RuntimeError("expected one newly deferred weight backward")
        return self.pending.popleft()

    def assert_drained(self):
        if self.pending or self.outstanding:
            raise RuntimeError("compiled weight backward is not drained")


"""Intercept the original PyTorch 2.14 stage compiler's backward only.

The split graph and compiler contracts are private and experimental.  Captures
are source/identity mapped; no gradient values are used to infer their slots.
"""

import copy
import operator
import weakref
from contextlib import contextmanager

import torch
from torch._inductor.compile_fx import compile_fx, compile_fx_inner



def _snapshot_storages(values):
    """Isolate tensors while retaining each storage's aliases, offsets and strides."""
    storages, result = {}, []
    with torch.no_grad():
        for value in values:
            if not isinstance(value, torch.Tensor):
                if value is not None and not isinstance(value, (bool, int, float)):
                    raise RuntimeError("unsupported saved backward value")
                result.append(value)
                continue
            if value.layout != torch.strided or value.is_conj() or value.is_neg():
                raise RuntimeError("unsupported saved backward tensor layout")
            storage = value.untyped_storage()
            key = (value.device, storage._cdata)
            if key not in storages:
                data = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
                    storage, 0, (storage.nbytes(),), (1,))
                storages[key] = data.clone()
            restored = torch.empty(0, dtype=value.dtype, device=value.device).set_(
                storages[key].untyped_storage(), value.storage_offset(), value.size(), value.stride())
            result.append(restored)
    return tuple(result)


def _compile_pure_inference_partition(graph):
    """Compile a pure partition with non-donated inputs, or fail closed.

    Inductor 2.14 represents inference inputs as InputBuffer, not
    DonatedBuffer, and its wrapper forbids reuse of those inputs. A mutation
    metadata check alone would not catch backward buffer donation.
    """
    for node in graph.graph.nodes:
        if node.op != "call_function":
            continue
        if node.target is operator.getitem:
            continue
        schema = getattr(node.target, "_schema", None)
        if schema is None or schema.is_mutable or not schema.name.startswith(("aten::", "prims::")):
            raise RuntimeError(f"untrusted inference partition operation: {node.target}")

    def backend(gm, inputs):
        def inner(partition, examples, **kwargs):
            if kwargs.get("is_inference") is not True or kwargs.get("is_backward", False):
                raise RuntimeError("split partition was not compiled as inference")
            cudagraphs = kwargs.get("cudagraphs")
            if cudagraphs is None or getattr(cudagraphs, "value", None) is not False:
                raise RuntimeError("CUDA graphs are unsupported for split partitions")
            compiled = compile_fx_inner(partition, examples, **kwargs)
            mutated = getattr(compiled, "mutated_input_idxs", None)
            if mutated is None or tuple(mutated):
                raise RuntimeError("split inference partition may mutate an input")
            return compiled

        with torch._functorch.config.patch(enable_autograd_cache=False), torch._inductor.config.patch(fx_graph_cache=False):
            return compile_fx(gm, inputs, inner_compile=inner)

    return torch.compile(graph, backend=backend, fullgraph=True, dynamic=False)


class FullStageCompiled:
    def __init__(self, module, *, native_deferred=False):
        if type(native_deferred) is not bool:
            raise ValueError("native_deferred must be an explicit boolean")
        if torch.__version__.split("+")[0] != "2.14.0":
            raise RuntimeError("full-stage split is source-pinned to PyTorch 2.14.0")
        if hasattr(module, "_split_compilation"):
            raise ValueError("stage already has split compilation")
        if any(getattr(child, "_compiled_call_impl", None) is not None or hasattr(child, "_orig_mod")
               for child in module.modules()):
            raise ValueError("install on an uncompiled stage")
        self.owner = weakref.ref(module)
        self.named = tuple(module.named_parameters(remove_duplicate=False))
        self.parameters = tuple(param for _, param in self.named)
        self.buffers = tuple((name, id(value)) for name, value in module.named_buffers(remove_duplicate=False))
        self.forwards = tuple((id(child), getattr(child.forward, "__func__", child.forward))
                              for child in module.modules())
        if not self.parameters or any(not p.is_leaf or not p.requires_grad for p in self.parameters):
            raise ValueError("all stage parameters must be trainable leaves")
        if len({id(p) for p in self.parameters}) != len(self.parameters):
            raise ValueError("tied parameters are unsupported")
        if len({(p.device, p.untyped_storage()._cdata) for p in self.parameters}) != len(self.parameters):
            raise ValueError("shared parameter storage is unsupported")
        self.names_by_id = {id(param): name for name, param in self.named}
        self.pending = []
        self.outstanding = set()
        self.captures = []
        self.bypass_depth = 0
        self.grad_snapshot = None
        self.audit_hook = None
        self.native_deferred = native_deferred
        module.compile(backend=self._backend, dynamic=False)
        self.compiled_call = module._compiled_call_impl
        module._split_compilation = self

    def assert_compiled_owner(self, module):
        if self.owner() is not module or getattr(module, "_split_compilation", None) is not self:
            raise RuntimeError("full-stage compiled owner changed")
        if module._compiled_call_impl is not self.compiled_call or hasattr(module, "_orig_mod"):
            raise RuntimeError("full-stage compiled callable changed")
        if tuple((name, id(p)) for name, p in module.named_parameters(remove_duplicate=False)) != tuple(
            (name, id(p)) for name, p in self.named
        ):
            raise RuntimeError("full-stage parameter identities changed")
        if tuple((name, id(value)) for name, value in module.named_buffers(remove_duplicate=False)) != self.buffers:
            raise RuntimeError("full-stage buffer identities changed")
        if tuple((id(child), getattr(child.forward, "__func__", child.forward))
                 for child in module.modules()) != self.forwards:
            raise RuntimeError("full-stage forward implementation changed")
        if any(getattr(child, "_compiled_call_impl", None) is not None or hasattr(child, "_orig_mod")
               for child in module.modules() if child is not module):
            raise RuntimeError("nested compiled modules are unsupported")
        if any(not p.requires_grad or p._backward_hooks or p._post_accumulate_grad_hooks for p in self.parameters):
            raise RuntimeError("frozen parameters and parameter backward hooks are unsupported")

    def _backend(self, graph, inputs):
        owner = self.owner()
        if owner is None:
            raise RuntimeError("compiled stage owner expired")
        self.assert_compiled_owner(owner)
        placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
        if len(placeholders) != len(inputs):
            raise RuntimeError("unexpected Dynamo forward input signature")
        for node in graph.graph.nodes:
            schema = getattr(node.target, "_schema", None)
            if schema is not None and schema.is_mutable:
                raise RuntimeError("mutable Dynamo forward graph is unsupported")
            if node.op == "call_method" and str(node.target).endswith("_") and not str(node.target).startswith("__"):
                raise RuntimeError("mutable Dynamo forward graph is unsupported")
        storages = [(value.device, value.untyped_storage()._cdata)
                    for value in inputs if isinstance(value, torch.Tensor)]
        if len(set(storages)) != len(storages):
            raise RuntimeError("aliased Dynamo inputs are unsupported")
        param_slots, sources = {}, []
        for index, (node, value) in enumerate(zip(placeholders, inputs, strict=True)):
            if isinstance(value, torch.Tensor) and type(value) not in (torch.Tensor, torch.nn.Parameter):
                raise RuntimeError("Dynamo tensor subclasses are unsupported")
            grapharg = node.meta.get("grapharg")
            source = getattr(getattr(grapharg, "source", None), "name", None)
            if not isinstance(source, str):
                raise RuntimeError("Dynamo input lacks trusted source identity")
            sources.append(source)
            if isinstance(value, torch.nn.Parameter):
                name = self.names_by_id.get(id(value))
                if name is None or "._parameters[" not in source or name in param_slots:
                    raise RuntimeError("unmapped or duplicate Dynamo parameter")
                param_slots[name] = index
            elif not isinstance(value, (torch.Tensor, bool, int, float)):
                raise RuntimeError("unsupported Dynamo forward input")
        requires_grad = tuple(isinstance(value, torch.Tensor) and value.requires_grad for value in inputs)

        def inner(gm, example_inputs, **kwargs):
            context = torch._guards.TracingContext.try_get()
            metadata = None if context is None else getattr(context, "fw_metadata", None)
            input_info = None if metadata is None else getattr(metadata, "input_info", None)
            if input_info is None or len(input_info) != len(inputs):
                raise RuntimeError("AOT forward input metadata is unavailable or changed")
            if any(info.mutates_data or info.mutates_metadata or info.mutates_storage_metadata or
                   info.mutation_inductor_storage_resize or info.mutation_is_shallow_copy_data
                   for info in input_info):
                raise RuntimeError("AOT input mutation is unsupported")
            if kwargs.get("is_backward", False) and tuple(info.requires_grad for info in input_info) != requires_grad:
                raise RuntimeError("AOT input gradient metadata does not match Dynamo inputs")
            backward_graph = copy.deepcopy(gm) if kwargs.get("is_backward", False) else None
            with torch._inductor.config.patch(fx_graph_cache=False):
                compiled = compile_fx_inner(gm, example_inputs, **kwargs)
            if backward_graph is None:
                return compiled
            outputs = next(n for n in backward_graph.graph.nodes if n.op == "output").args[0]
            if not isinstance(outputs, (tuple, list)) or len(outputs) != len(inputs):
                raise RuntimeError("AOT backward output slots do not match Dynamo inputs")
            if any((outputs[i] is None) != (not requires_grad[i]) for i in range(len(outputs))):
                raise RuntimeError("AOT backward gradient slots do not match input metadata")
            if not param_slots:
                raise RuntimeError("training graph contains no mapped parameters")
            slots = set(param_slots.values())
            nonparam = [index for index in range(len(outputs)) if index not in slots]
            params = tuple(dict(self.named)[name] for name in param_slots)
            if self.native_deferred:
                # This mode preserves the joint native kernel. Parameter dW is
                # computed now; only its application is deferred until send.
                self.captures.append(dict(parameter_slots=dict(param_slots), input_sources=sources,
                    output_count=len(outputs), backward_mode="native_deferred",
                    native_graph=str(backward_graph.graph)))
                native = compiled.current_callable

                def native_backward(boxed):
                    if self.bypass_depth:
                        return native(boxed)
                    return self._defer_native(native, boxed, params, tuple(param_slots.values()), len(outputs))

                compiled.current_callable = native_backward
                return compiled
            reordered = backward_graph
            output_node = next(n for n in reordered.graph.nodes if n.op == "output")
            original = output_node.args[0]
            output_node.args = (tuple(original[i] for i in nonparam) +
                                tuple(original[i] for i in param_slots.values()),)
            reordered.recompile()
            dx_graph, dw_graph, selected = _partition_backward(reordered, len(nonparam), params)
            dx = _compile_pure_inference_partition(dx_graph)
            dw = _compile_pure_inference_partition(dw_graph)
            self.captures.append(dict(parameter_slots=dict(param_slots), input_sources=sources,
                                      output_count=len(outputs), dx_graph=str(dx_graph.graph),
                                      dw_graph=str(dw_graph.graph)))
            native = compiled.current_callable

            def backward(boxed):
                if self.bypass_depth:
                    return native(boxed)
                if self.grad_snapshot is None:
                    raise RuntimeError("compiled backward was not started by the split scheduler")
                if torch.is_grad_enabled():
                    raise RuntimeError("higher-order gradients are unsupported")
                arguments = tuple(boxed)
                ticket = object()
                audit = self.audit_hook
                if audit is not None:
                    audit("before_dx", ticket, arguments, None, None)
                with torch.no_grad():
                    dx_values, frontier = dx(*arguments)
                if audit is not None:
                    audit("after_dx", ticket, arguments, dx_values, frontier)
                retained = tuple(arguments[i] for i in selected) + tuple(frontier)
                audit_values = (arguments, dx_values, frontier) if audit is not None else None
                versions = tuple(param._version for param in params)
                saved_versions = tuple(value._version if isinstance(value, torch.Tensor) else None
                                       for value in retained)
                self.outstanding.add(ticket)

                def run():
                    if ticket not in self.outstanding:
                        raise RuntimeError("deferred weight backward already executed")
                    if any(p._version != version for p, version in zip(params, versions, strict=True)):
                        raise RuntimeError("parameters changed before deferred backward")
                    if any(isinstance(value, torch.Tensor) and value._version != version
                           for value, version in zip(retained, saved_versions, strict=True)):
                        raise RuntimeError("saved backward input changed before deferred backward")
                    if audit is not None:
                        audit("before_dw", ticket, *audit_values)
                    with torch.no_grad():
                        gradients = dw(*retained)
                        if audit is not None:
                            audit("after_dw", ticket, *audit_values)
                        if len(gradients) != len(params) or any(
                            not isinstance(g, torch.Tensor) or g.shape != p.shape or g.dtype != p.dtype or g.device != p.device
                            for p, g in zip(params, gradients, strict=True)
                        ):
                            raise RuntimeError("compiled parameter gradient metadata mismatch")
                        for param, grad in zip(params, gradients, strict=True):
                            if param.grad is None:
                                param.grad = grad.detach().clone(memory_format=torch.preserve_format)
                            else:
                                param.grad.add_(grad)
                    self.outstanding.remove(ticket)

                self.pending.append((set(id(p) for p in params), run))
                result = [None] * len(outputs)
                for index, value in zip(nonparam, dx_values, strict=True):
                    result[index] = value
                return tuple(result)

            compiled.current_callable = backward
            return compiled

        # Prevent cached native joint backward from bypassing the interception.
        with torch._functorch.config.patch(enable_autograd_cache=False), torch._inductor.config.patch(fx_graph_cache=False):
            return compile_fx(graph, inputs, inner_compile=inner)

    def _defer_native(self, native, boxed, params, slots, output_count):
        if self.grad_snapshot is None:
            raise RuntimeError("compiled backward was not started by the split scheduler")
        if torch.is_grad_enabled():
            raise RuntimeError("higher-order gradients are unsupported")
        arguments = tuple(boxed)
        ticket = object()
        audit = self.audit_hook
        if audit is not None:
            audit("before_native", ticket, arguments, None, None)
        # Native backward may donate saved buffers without incrementing versions.
        # Isolate all saved storage for this exceptional joint-backward region.
        isolated = list(_snapshot_storages(arguments))
        with torch.no_grad():
            result = list(native(isolated))
            if len(result) != output_count:
                raise RuntimeError("native backward output signature changed")
            gradients = tuple(result[index] for index in slots)
            if any(not isinstance(g, torch.Tensor) or g.shape != p.shape or g.dtype != p.dtype
                   or g.device != p.device for p, g in zip(params, gradients, strict=True)):
                raise RuntimeError("native parameter gradient metadata mismatch")
            # Independent storage prevents later native calls or table-gradient
            # consumers from modifying the deferred parameter-gradient values.
            gradients = tuple(g.detach().clone(memory_format=torch.preserve_format) for g in gradients)
        if audit is not None:
            audit("after_native", ticket, arguments, tuple(result), gradients)
        versions = tuple(p._version for p in params)
        grad_versions = tuple(g._version for g in gradients)
        self.outstanding.add(ticket)

        def finish():
            if ticket not in self.outstanding:
                raise RuntimeError("native deferred backward already executed")
            if tuple(p._version for p in params) != versions or tuple(g._version for g in gradients) != grad_versions:
                raise RuntimeError("native deferred parameter or gradient changed")
            if audit is not None:
                audit("before_native_accumulate", ticket, (), (), gradients)
            with torch.no_grad():
                for param, grad in zip(params, gradients, strict=True):
                    if param.grad is None:
                        param.grad = grad.clone(memory_format=torch.preserve_format)
                    else:
                        param.grad.add_(grad)
            if audit is not None:
                audit("after_native_accumulate", ticket, (), (), gradients)
            self.outstanding.remove(ticket)

        self.pending.append((set(id(p) for p in params), finish))
        for index in slots:
            result[index] = None
        return tuple(result)

    def begin_backward(self):
        owner = self.owner()
        if owner is None:
            raise RuntimeError("compiled stage owner expired")
        self.assert_compiled_owner(owner)
        if self.bypass_depth or self.grad_snapshot is not None or self.pending:
            raise RuntimeError("compiled backward lifecycle is not idle")
        self.grad_snapshot = tuple((id(p.grad), p.grad._version) if p.grad is not None else None
                                   for p in self.parameters)

    def dw_builder(self):
        if self.grad_snapshot is None:
            raise RuntimeError("compiled backward was not started")
        current = tuple((id(p.grad), p.grad._version) if p.grad is not None else None
                        for p in self.parameters)
        if current != self.grad_snapshot:
            raise RuntimeError("parameter gradient changed before deferred backward")
        covered = set()
        for ids, _ in self.pending:
            if covered.intersection(ids):
                raise RuntimeError("parameter belongs to multiple compiled backward graphs")
            covered.update(ids)
        if covered != set(self.names_by_id):
            raise RuntimeError("compiled backward does not cover every stage parameter")
        runners = [run for _, run in self.pending]
        self.pending.clear()
        self.grad_snapshot = None
        done = False

        def finish():
            nonlocal done
            if done:
                raise RuntimeError("deferred stage backward already executed")
            for run in runners:
                run()
            done = True

        return finish

    def assert_drained(self):
        owner = self.owner()
        if owner is None:
            raise RuntimeError("compiled stage owner expired")
        self.assert_compiled_owner(owner)
        if self.pending or self.outstanding or self.grad_snapshot is not None:
            raise RuntimeError("full-stage compiled backward is not drained")

    @contextmanager
    def bypass(self):
        self.assert_drained()
        self.bypass_depth += 1
        try:
            yield
        finally:
            self.bypass_depth -= 1


def install_full_stage_compiled(stage_module, *, native_deferred=False):
    return FullStageCompiled(stage_module, native_deferred=native_deferred)


"""PyTorch 2.14 single-stage 1F1B with dW after the actual upstream send post.

The P2P pairing follows PyTorch's BSD-licensed Schedule1F1B. This changes neither
the wire nor the optimizer recurrence. A method trace alone is not a GEMM trace.
"""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.distributed.pipelining import Schedule1F1B
from torch.distributed.pipelining.schedules import _batch_p2p, _wait_batch_p2p


class DependencyTrace:
    def __init__(self, stage_index):
        self.stage_index = stage_index
        self.events = []
        self.batch = -1
        self.phase = None
        self.chunk = None

    def record(self, event, chunk=None, **details):
        self.events.append(dict(seq=len(self.events), stage=self.stage_index,
                                batch=self.batch, chunk=chunk, event=event, **details))

    def record_computation(self, kind, **details):
        self.record("compute", self.chunk, kind=kind, phase=self.phase, **details)

    def write_json(self, path):
        Path(path).write_text(json.dumps(self.events, indent=2) + "\n")


def validate_trace(events, stage_index, n_microbatches):
    """Validate event order; real operation instrumentation must supply compute events."""
    if n_microbatches < 1 or not events:
        raise ValueError("empty trace or invalid microbatch count")
    active, chunks, batches = False, {}, 0
    for seq, event in enumerate(events):
        if event.get("seq") != seq or event.get("stage") != stage_index:
            raise ValueError("trace sequence or stage mismatch")
        name, chunk = event["event"], event.get("chunk")
        if name == "batch_start":
            if active or event["batch"] != batches:
                raise ValueError("overlapping or nonconsecutive batch")
            active, chunks = True, {}
            continue
        if not active or event["batch"] != batches:
            raise ValueError("event outside active batch")
        if name == "batch_drained":
            expected = {"dx_start", "dx_done", "bwd_send_posted", "dw_start",
                        "dw_done", "bwd_send_done"}
            if set(chunks) != set(range(n_microbatches)) or any(v != expected for v in chunks.values()):
                raise ValueError("batch drained with incomplete backward/send")
            active, batches = False, batches + 1
            continue
        if chunk not in range(n_microbatches):
            raise ValueError("invalid microbatch")
        seen = chunks.setdefault(chunk, set())
        if name == "compute":
            if event.get("kind") in {"dw", "weight_gemm", "weight_gradient_gemm"}:
                if event.get("phase") != "dw" or "dw_start" not in seen or "dw_done" in seen:
                    raise ValueError("weight GEMM executed outside deferred dW phase")
                if "bwd_send_posted" not in seen:
                    raise ValueError("weight GEMM before upstream send post")
            continue
        requirements = {
            "dx_start": set(), "dx_done": {"dx_start"},
            "bwd_send_posted": {"dx_done"}, "dw_start": {"bwd_send_posted"},
            "dw_done": {"dw_start"}, "bwd_send_done": {"dw_done"},
        }
        if name not in requirements or name in seen or not requirements[name] <= seen:
            raise ValueError(f"invalid or duplicate dependency: {name}")
        if name == "bwd_send_posted":
            count = event.get("send_ops", 0)
            if (stage_index == 0 and count != 0) or (stage_index != 0 and count <= 0):
                raise ValueError("missing or unexpected upstream send")
        seen.add(name)
    if active or batches == 0:
        raise ValueError("trace ends before drain")
    return dict(batches=batches, microbatches=batches * n_microbatches,
                weight_gemms=sum(e.get("kind") in {"dw", "weight_gemm", "weight_gradient_gemm"}
                                 for e in events if e["event"] == "compute"))


class SplitBackwardAdapter:
    def __init__(self, stage, n_microbatches, trace=None):
        if n_microbatches < 1:
            raise ValueError("at least one microbatch is required")
        self.stage, self.n_microbatches, self.trace = stage, n_microbatches, trace
        self.chunks = {}
        self.active = False

    def _record(self, event, chunk=None, **details):
        if self.trace is not None:
            self.trace.record(event, chunk, **details)

    def _phase(self, phase, chunk=None):
        if self.trace is not None:
            self.trace.phase, self.trace.chunk = phase, chunk

    def check_compiled_drain(self):
        module = getattr(self.stage, "submod", None)
        coordinator = getattr(module, "_split_compilation", None)
        if coordinator is not None:
            if hasattr(coordinator, "assert_compiled_owner"):
                coordinator.assert_compiled_owner(module)
            if getattr(getattr(self.stage, "dw_builder", None), "__self__", None) is not coordinator:
                raise RuntimeError("split compiled stage requires its deferred weight builder")
            coordinator.assert_drained()
            if getattr(self.stage, "dw_runner", {}):
                raise RuntimeError("compiled stage retains deferred weight callbacks")

    def begin_batch(self):
        if self.active or self.chunks or getattr(self.stage, "backward_state", {}):
            raise RuntimeError("previous backward batch is not drained")
        self.check_compiled_drain()
        module = getattr(self.stage, "submod", None)
        compiled = module is not None and any(
            getattr(child, "_compiled_call_impl", None) is not None or hasattr(child, "_orig_mod")
            for child in module.modules()
        )
        coordinator = getattr(module, "_split_compilation", None)
        if compiled and not callable(getattr(coordinator, "assert_compiled_owner", None)):
            raise RuntimeError("compiled modules are not admitted: dW deferral requires an operation-level check")
        self.active = True
        if self.trace is not None:
            self.trace.batch += 1
        self._record("batch_start")

    def backward_input(self, chunk, loss=None):
        if not self.active or chunk not in range(self.n_microbatches) or chunk in self.chunks:
            raise RuntimeError("invalid or duplicate input backward")
        self.chunks[chunk] = dict(input_done=False, posted=False, weighted=False, waited=False, ops=None, work=None)
        self._phase("dx", chunk)
        self._record("dx_start", chunk)
        try:
            coordinator = getattr(self.stage.submod, "_split_compilation", None)
            if callable(getattr(coordinator, "begin_backward", None)):
                coordinator.begin_backward()
            self.stage.backward_one_chunk(chunk, loss=loss, full_backward=False, last_backward=False)
        finally:
            self._phase(None)
        self.chunks[chunk]["input_done"] = True
        self._record("dx_done", chunk)

    def post_backward(self, chunk, recv_ops=()):
        state = self.chunks[chunk]
        if not state["input_done"] or state["posted"]:
            raise RuntimeError("backward send requires one completed input backward")
        # get_bwd_send_ops consumes cached gradients and stamps the frozen sender
        # clock. Post its compatible P2P batch immediately, before any dW work.
        sends = self.stage.get_bwd_send_ops(chunk)
        ops = sends + list(recv_ops)
        work = _batch_p2p(ops, desc="split_bwd_send_fwd_recv")
        state.update(posted=True, ops=ops, work=work)
        self._record("bwd_send_posted", chunk, send_ops=len(sends))

    def backward_weight(self, chunk):
        state = self.chunks[chunk]
        if not state["posted"] or state["weighted"]:
            raise RuntimeError("dW requires exactly one posted input-gradient send")
        self._phase("dw", chunk)
        self._record("dw_start", chunk)
        try:
            self.stage.backward_weight_one_chunk(chunk, last_backward=chunk == self.n_microbatches - 1)
        finally:
            self._phase(None)
        state["weighted"] = True
        self._record("dw_done", chunk)

    def wait_backward(self, chunk):
        state = self.chunks[chunk]
        if not state["weighted"] or state["waited"]:
            raise RuntimeError("invalid or duplicate backward send wait")
        _wait_batch_p2p(state["work"])
        # P2POps own the send tensor references until the work has completed.
        state.update(waited=True, work=None, ops=None)
        self._record("bwd_send_done", chunk)

    def finish_batch(self):
        if not self.active or set(self.chunks) != set(range(self.n_microbatches)):
            raise RuntimeError("incomplete backward batch")
        if any(not (s["posted"] and s["weighted"] and s["waited"]) for s in self.chunks.values()):
            raise RuntimeError("pending backward work or sends at batch boundary")
        if getattr(self.stage, "backward_state", {}) or getattr(self.stage, "fwd_cache", {}):
            raise RuntimeError("stage retains unfinished forward/backward state")
        self.check_compiled_drain()
        # PyTorch 2.14 leaves dw_runner placeholders on its default path. Our own
        # exactly-once bookkeeping plus backward_state is the completion fence.
        self._record("batch_drained")
        self.chunks.clear()
        self.active = False


class SplitBackward1F1B(Schedule1F1B):
    """Same 1F1B forward/backward pairing, with local dW between P2P post and wait."""

    def __init__(self, *args, trace=None, **kwargs):
        if torch.__version__.split("+")[0] != "2.14.0":
            raise RuntimeError("split backward is source-pinned to PyTorch 2.14.0")
        super().__init__(*args, **kwargs)
        self.split_backward = SplitBackwardAdapter(self._stage, self._n_microbatches, trace)
        self.trace = trace

    def _step_microbatches(self, arg_mbs=None, kwarg_mbs=None, target_mbs=None,
                          losses=None, return_outputs=True, loss_kwargs=None):
        if not self._has_backward:
            if self.split_backward.active:
                raise RuntimeError("evaluation cannot start with pending backward work")
            self.split_backward.check_compiled_drain()
            # The reference stage makes backward methods no-ops during eval.
            # Preserve its forward-only cache lifecycle without a training ledger.
            return super()._step_microbatches(
                arg_mbs, kwarg_mbs, target_mbs, losses, return_outputs, loss_kwargs)
        arg_mbs, kwarg_mbs = self._check_inputs(arg_mbs, kwarg_mbs, target_mbs, losses)
        self.split_backward.check_compiled_drain()
        coordinator = getattr(self._stage.submod, "_split_compilation", None)
        # Metadata initialization performs its own real autograd.grad probe.
        # It must not leave deferred training callbacks behind.
        with coordinator.bypass() if coordinator is not None else nullcontext():
            self._initialize_stage(arg_mbs[0], kwarg_mbs[0],
                                   target_mbs[0] if target_mbs is not None else None, loss_kwargs)
        adapter, stage = self.split_backward, self._stage
        adapter.begin_batch()
        warmup = min(self._n_microbatches, self._num_stages - stage.stage_index)
        fwd, bwd, send_work, fwd_sends = 0, 0, [], []

        for _ in range(warmup):
            _wait_batch_p2p(_batch_p2p(stage.get_fwd_recv_ops(fwd), desc="fwd_recv"))
            output = stage.forward_one_chunk(fwd, arg_mbs[fwd], kwarg_mbs[fwd],
                                             save_forward_output=return_outputs)
            _wait_batch_p2p(send_work)
            fwd_sends = stage.get_fwd_send_ops(fwd)
            if fwd != warmup - 1:
                send_work = _batch_p2p(fwd_sends, desc="fwd_send")
            self._maybe_compute_loss(stage, output, target_mbs, fwd, loss_kwargs)
            fwd += 1

        while True:
            _wait_batch_p2p(_batch_p2p(fwd_sends + stage.get_bwd_recv_ops(bwd),
                                      desc="fwd_send_bwd_recv"))
            adapter.backward_input(bwd, self._maybe_get_loss(stage, bwd))
            # Keep the reference's paired send/receive ordering. Waiting on a
            # standalone send here can deadlock with the neighboring rank.
            recv_ops = stage.get_fwd_recv_ops(fwd) if fwd < self._n_microbatches else []
            adapter.post_backward(bwd, recv_ops)
            adapter.backward_weight(bwd)
            if fwd == self._n_microbatches:
                break
            adapter.wait_backward(bwd)
            bwd += 1
            output = stage.forward_one_chunk(fwd, arg_mbs[fwd], kwarg_mbs[fwd],
                                             save_forward_output=return_outputs)
            self._maybe_compute_loss(stage, output, target_mbs, fwd, loss_kwargs)
            fwd_sends = stage.get_fwd_send_ops(fwd)
            fwd += 1

        previous = bwd
        bwd += 1
        while bwd < self._n_microbatches:
            _wait_batch_p2p(_batch_p2p(stage.get_bwd_recv_ops(bwd), desc="bwd_recv"))
            adapter.backward_input(bwd, self._maybe_get_loss(stage, bwd))
            adapter.wait_backward(previous)
            adapter.post_backward(bwd)
            adapter.backward_weight(bwd)
            previous = bwd
            bwd += 1
        adapter.wait_backward(previous)
        adapter.finish_batch()
        self._update_losses(stage, losses)
        stage.perform_reduce_grad(self._n_microbatches if self.scale_grads else 1)


"""Exact embedding-column sharding and transport prototype; CPU falsifier first."""

import torch
from contextlib import contextmanager
from torch import nn
import torch.nn.functional as F


def initial_raw(token_ids):
    return torch.stack((token_ids.to(torch.float32), torch.zeros_like(token_ids, dtype=torch.float32)), dim=-1)


class BF16EmbeddingInput(nn.Module):
    """Recreate the baseline embedding's BF16 output inside compiled stage 0."""
    def forward(self, value):
        return value.to(torch.bfloat16)


class Owner(nn.Module):
    def __init__(self, weight, rank, vocab_size):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())
        self.rank = rank
        self.vocab_size = vocab_size

    def forward(self, raw):
        token = raw[..., 0].to(torch.long)
        local = torch.div(token, 7, rounding_mode="floor").clamp_max(self.weight.shape[0] - 1)
        value = F.embedding(local, self.weight)[..., 0].to(torch.float32)
        scalar = torch.where(token.remainder(7) == self.rank, value, raw[..., 1])
        return torch.stack((raw[..., 0], scalar), dim=-1)


class Residual(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())

    def forward(self, raw):
        token = raw[..., 0].to(torch.long)
        scalar = raw[..., 1:2].to(torch.bfloat16)
        return torch.cat((scalar, F.embedding(token, self.weight)), dim=-1)


def make_embedding_shards(weight):
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.shape[0] < 7:
        raise ValueError("expected BF16 embedding with at least seven rows")
    owners = tuple(Owner(weight[rank::7, :1], rank, weight.shape[0]) for rank in range(7))
    return owners, Residual(weight[:, 1:])


class _DeferredEmbedding:
    """Per-frame deferred tile accumulation; caller must post dX before claim runs."""
    def _init_deferred(self, tile_size, backward_dtype):
        if tile_size != 8:
            raise ValueError("canonical embedding tiles contain eight sequences")
        if backward_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("embedding backward dtype must be BF16 or FP32")
        self.tile_size = tile_size
        self.backward_dtype = backward_dtype
        self._admitted_backward_dtype = backward_dtype
        self._batch_frames = None
        self._issued = set()
        self._pending = {}
        self._claimed = set()
        self._next_frame = 0
        self._bypass_depth = 0

    def begin_batch(self, frame_count):
        if self._batch_frames is not None or self._bypass_depth:
            raise RuntimeError("previous embedding batch is not drained")
        if type(frame_count) is not int or frame_count <= 0:
            raise ValueError("frame count must be positive")
        self._batch_frames = frame_count
        self._issued.clear()
        self._next_frame = 0

    def _issue(self, raw, frame):
        self._check_backward_dtype()
        if (self._batch_frames is None or type(frame) is not int or
                not 0 <= frame < self._batch_frames or frame in self._issued):
            raise RuntimeError("invalid or duplicate embedding frame")
        if (raw.dtype != torch.float32 or raw.ndim != 3 or raw.shape[-1] != 2 or
                raw.shape[0] % self.tile_size):
            raise ValueError("embedding frame must contain complete eight-sequence tiles")
        if (not self.weight.requires_grad or self.weight._backward_hooks or
                self.weight._post_accumulate_grad_hooks):
            raise RuntimeError("frozen embedding weights and backward hooks are unsupported")
        self._issued.add(frame)

    def _enqueue(self, frame, token, grad, weight, version):
        self._check_backward_dtype()
        if frame in self._pending or frame in self._claimed:
            raise RuntimeError("duplicate deferred embedding backward")
        self._pending[frame] = (token, grad, weight, version, token._version, grad._version)

    def claim(self, frame):
        self._check_backward_dtype()
        if frame not in self._pending or frame in self._claimed:
            raise RuntimeError("missing or already claimed embedding backward")
        self._claimed.add(frame)
        done = False

        def run():
            nonlocal done
            self._check_backward_dtype()
            if done:
                raise RuntimeError("deferred embedding backward already executed")
            if frame != self._next_frame:
                raise RuntimeError("embedding backward frames must run in order")
            token, grad, weight, version, token_version, grad_version = self._pending[frame]
            if self.weight is not weight or self.weight._version != version:
                raise RuntimeError("embedding parameter changed before deferred backward")
            if (not weight.requires_grad or weight._backward_hooks or weight._post_accumulate_grad_hooks):
                raise RuntimeError("frozen embedding weights and backward hooks are unsupported")
            if token._version != token_version or grad._version != grad_version:
                raise RuntimeError("saved embedding backward input changed")
            with torch.no_grad():
                for start in range(0, token.shape[0], self.tile_size):
                    tile_token = token[start:start + self.tile_size]
                    tile_grad = grad[start:start + self.tile_size]
                    if isinstance(self, DeferredOwner):
                        mask = tile_token.remainder(7) == self.rank
                        index = torch.div(tile_token, 7, rounding_mode="floor").clamp_max(self.weight.shape[0] - 1)
                        tile_grad = torch.where(mask.unsqueeze(-1), tile_grad, torch.zeros_like(tile_grad))
                    else:
                        index = tile_token
                    value = torch.ops.aten.embedding_dense_backward.default(
                        tile_grad, index, self.weight.shape[0], -1, False)
                    value = value.to(self.weight.dtype)
                    if self.weight.grad is None:
                        self.weight.grad = value
                    else:
                        self.weight.grad.add_(value)
            del self._pending[frame]
            self._claimed.remove(frame)
            self._next_frame += 1
            done = True

        return run

    def _check_backward_dtype(self):
        if self.backward_dtype is not self._admitted_backward_dtype:
            raise RuntimeError("embedding backward dtype changed")

    def finish_batch(self):
        if (self._batch_frames is None or self._pending or self._claimed or
                len(self._issued) != self._batch_frames or self._next_frame != self._batch_frames):
            raise RuntimeError("embedding batch is not drained")
        self._batch_frames = None

    @contextmanager
    def bypass(self):
        """Run ordinary autograd during pipeline metadata probing, with no ledger."""
        if self._batch_frames is not None:
            raise RuntimeError("cannot bypass during an active embedding batch")
        self._bypass_depth += 1
        try:
            yield
        finally:
            self._bypass_depth -= 1


class _DeferredOwnerFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, weight, module, frame):
        token = raw[..., 0].to(torch.long)
        local = torch.div(token, 7, rounding_mode="floor").clamp_max(weight.shape[0] - 1)
        value = F.embedding(local, weight)[..., 0].to(torch.float32)
        scalar = torch.where(token.remainder(7) == module.rank, value, raw[..., 1])
        ctx.save_for_backward(token)
        ctx.module, ctx.frame, ctx.weight, ctx.version = module, frame, weight, weight._version
        return torch.stack((raw[..., 0], scalar), dim=-1)

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("higher-order embedding gradients are unsupported")
        (token,) = ctx.saved_tensors
        mask = token.remainder(7) == ctx.module.rank
        scalar = gradient[..., 1]
        dx = torch.stack((torch.zeros_like(gradient[..., 0]),
                          torch.where(mask, torch.zeros_like(scalar), scalar)), dim=-1)
        ctx.module._enqueue(ctx.frame, token, scalar.to(ctx.module.backward_dtype).unsqueeze(-1), ctx.weight, ctx.version)
        return dx, None, None, None


class _DeferredResidualFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, weight, module, frame):
        token = raw[..., 0].to(torch.long)
        ctx.save_for_backward(token)
        ctx.module, ctx.frame, ctx.weight, ctx.version = module, frame, weight, weight._version
        result = torch.cat((raw[..., 1:2].to(torch.bfloat16), F.embedding(token, weight)), dim=-1)
        return result.to(module.backward_dtype)

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("higher-order embedding gradients are unsupported")
        (token,) = ctx.saved_tensors
        dx = torch.stack((torch.zeros_like(gradient[..., 0], dtype=torch.float32),
                          gradient[..., 0].to(torch.float32)), dim=-1)
        ctx.module._enqueue(ctx.frame, token, gradient[..., 1:], ctx.weight, ctx.version)
        return dx, None, None, None


class DeferredOwner(_DeferredEmbedding, Owner):
    def __init__(self, weight, rank, vocab_size, tile_size=8, backward_dtype=torch.bfloat16):
        super().__init__(weight, rank, vocab_size)
        self._init_deferred(tile_size, backward_dtype)

    def forward(self, raw, frame):
        self._check_backward_dtype()
        if not torch.is_grad_enabled() or self._bypass_depth:
            if self._batch_frames is not None:
                raise RuntimeError("cannot evaluate during an active embedding batch")
            return Owner.forward(self, raw)
        self._issue(raw, frame)
        return _DeferredOwnerFunction.apply(raw, self.weight, self, frame)


class DeferredResidual(_DeferredEmbedding, Residual):
    def __init__(self, weight, tile_size=8, backward_dtype=torch.bfloat16):
        super().__init__(weight)
        self._init_deferred(tile_size, backward_dtype)

    def forward(self, raw, frame):
        self._check_backward_dtype()
        if not torch.is_grad_enabled() or self._bypass_depth:
            if self._batch_frames is not None:
                raise RuntimeError("cannot evaluate during an active embedding batch")
            return Residual.forward(self, raw).to(self.backward_dtype)
        self._issue(raw, frame)
        return _DeferredResidualFunction.apply(raw, self.weight, self, frame)


def make_deferred_embedding_shards(weight, backward_dtype=torch.bfloat16):
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.shape[0] < 7:
        raise ValueError("expected BF16 embedding with at least seven rows")
    owners = tuple(DeferredOwner(weight[rank::7, :1], rank, weight.shape[0], backward_dtype=backward_dtype) for rank in range(7))
    return owners, DeferredResidual(weight[:, 1:], backward_dtype=backward_dtype)


def pack(raw, backward=False, backward_dtype=torch.bfloat16):
    """Store 4N forward or 2N backward bytes in an 8N-byte FP32 payload."""
    if raw.dtype == torch.bfloat16 and raw.ndim == 3 and raw.shape[-1] > 2:
        return raw.detach().clone(), raw.numel() * raw.element_size()
    if raw.dtype != torch.float32 or raw.shape[-1] != 2:
        raise ValueError("raw wire frame must have two FP32 fields")
    if backward_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("wire backward dtype must be BF16 or FP32")
    n = raw.numel() // 2
    payload = torch.zeros_like(raw, memory_format=torch.contiguous_format)
    octets = payload.view(torch.uint8).view(-1)
    if backward:
        width = 2 if backward_dtype == torch.bfloat16 else 4
        octets[:width*n].copy_(raw[..., 1].contiguous().to(backward_dtype).view(torch.uint8).view(-1))
        return payload, width*n
    ids = raw[..., 0].contiguous().to(torch.uint16)
    scalar = raw[..., 1].contiguous().to(torch.bfloat16)
    octets[:2*n].copy_(ids.view(torch.uint8).view(-1))
    octets[2*n:4*n].copy_(scalar.view(torch.uint8).view(-1))
    return payload, 4*n


def unpack(payload, meta, backward=False, backward_dtype=torch.bfloat16):
    shape, dtype = meta
    if dtype == torch.bfloat16 and len(shape) == 3 and shape[-1] > 2:
        return payload.view(dtype).view(shape)
    if dtype != torch.float32 or not shape or shape[-1] != 2:
        raise ValueError("raw wire frame metadata must be FP32 with two fields")
    if backward_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("wire backward dtype must be BF16 or FP32")
    n = payload.numel() // 2
    octets = payload.contiguous().view(torch.uint8).view(-1)
    if backward:
        ids = torch.zeros(n, dtype=torch.float32, device=payload.device)
        width = 2 if backward_dtype == torch.bfloat16 else 4
        scalar = octets[:width*n].view(backward_dtype).to(torch.float32)
    else:
        ids = octets[:2*n].view(torch.uint16).to(torch.float32)
        scalar = octets[2*n:4*n].view(torch.bfloat16).to(torch.float32)
    return torch.stack((ids, scalar), dim=-1).view(shape)


def pack_fp32(raw, backward=False):
    return pack(raw, backward=backward, backward_dtype=torch.float32)


def unpack_fp32(payload, meta, backward=False):
    return unpack(payload, meta, backward=backward, backward_dtype=torch.float32)


"""Private same-device BF16 boundaries for co-located compiled dense regions.

This is not the pipeline wire. The physical rank links retain the frozen meter.
"""
import torch

def _local_dense_check(t, meta=None, _pack=pack, _unpack=unpack):
    if pack is not _pack or unpack is not _unpack:
        raise RuntimeError('local dense identity codec changed')
    if not isinstance(t, torch.Tensor) or t.dtype != torch.bfloat16 or t.ndim != 3 or t.shape[-1] <= 2:
        raise ValueError('local dense wire requires a three-dimensional full-width BF16 tensor')
    if meta is not None and (tuple(meta[0]) != tuple(t.shape) or meta[1] != t.dtype):
        raise ValueError('local dense wire metadata mismatch')


class _LocalDensePack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t):
        _local_dense_check(t)
        ctx.meta = (t.shape, t.dtype)
        return t.detach().clone()

    @staticmethod
    def backward(ctx, grad):
        _local_dense_check(grad, ctx.meta)
        return grad.view(ctx.meta[1]).view(ctx.meta[0])


class _LocalDenseUnpack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, payload, meta):
        _local_dense_check(payload, meta)
        ctx.meta = meta
        return payload.view(meta[1]).view(meta[0])

    @staticmethod
    def backward(ctx, grad):
        _local_dense_check(grad, ctx.meta)
        return grad.detach().clone(), None


@torch.compiler.disable
def local_dense_pack(t):
    return _LocalDensePack.apply(t), None


@torch.compiler.disable
def local_dense_unpack(payload, used, meta):
    if used is not None:
        raise ValueError('local dense wire does not accept a transport count')
    return _LocalDenseUnpack.apply(payload, meta)


"""Route completed BF16 embedding-row gradients through real scalar owners.

The full table is a transient differentiable tensor for one eight-sequence
tile, never a parameter. This research primitive has CPU controls only.
"""
import torch
from torch import nn
import torch.nn.functional as F



class TableStage(nn.Module):
    """Original first dense stage with its lookup supplied as a tensor input."""
    def __init__(self, original_stage, wire_pack, encode):
        super().__init__()
        if not original_stage.is_first or original_stage.is_last:
            raise ValueError("table stage requires the original first dense stage")
        self.is_first, self.is_last = True, False
        self.norm1, self.block = original_stage.norm1, original_stage.block
        self._wire_pack, self._encode = wire_pack, encode

    def forward(self, tokens, table):
        x = self.norm1(F.embedding(tokens, table))
        x = self.block(x)
        return self._wire_pack(self._encode(x))


def _canonical(ids, vocab):
    """Return each present token's row and first occurrence within this tile."""
    flat = ids.reshape(-1)
    if flat.numel() == 0 or torch.any(flat < 0) or torch.any(flat >= vocab):
        raise ValueError("token IDs must be valid and nonempty")
    positions = torch.arange(flat.numel(), device=flat.device, dtype=torch.long)
    first = torch.full((vocab,), flat.numel(), device=flat.device, dtype=torch.long)
    first.scatter_reduce_(0, flat, positions, reduce="amin", include_self=True)
    rows = torch.nonzero(first != flat.numel(), as_tuple=False).flatten()
    return rows, first[rows]


def _assemble(raw, weight, *, validate_duplicates=True):
    ids = raw[..., 0].to(torch.long)
    rows, positions = _canonical(ids, weight.shape[0])
    values = raw[..., 1].reshape(-1).to(torch.bfloat16)
    column = torch.zeros(weight.shape[0], device=weight.device, dtype=torch.bfloat16)
    column = column.index_copy(0, rows, values[positions])
    # Repeated occurrences are copies of one owned parameter, including its
    # signed-zero bit. Fail closed if the upstream frame violates that premise.
    if validate_duplicates and not torch.equal(column[ids.reshape(-1)].view(torch.int16), values.view(torch.int16)):
        raise RuntimeError("repeated token scalar values do not match")
    return torch.cat((column.unsqueeze(-1), weight), dim=-1), rows, positions


def _claim_table(module, frame, build):
    module._check_backward_dtype()
    if frame not in module._pending or frame in module._claimed:
        raise RuntimeError("missing or already claimed embedding backward")
    module._claimed.add(frame)
    done = False

    def run():
        nonlocal done
        module._check_backward_dtype()
        if done:
            raise RuntimeError("deferred embedding backward already executed")
        if frame != module._next_frame:
            raise RuntimeError("embedding backward frames must run in order")
        token, grad, weight, version, token_version, grad_version = module._pending[frame]
        if module.weight is not weight or weight._version != version:
            raise RuntimeError("embedding parameter changed before deferred backward")
        if not weight.requires_grad or weight._backward_hooks or weight._post_accumulate_grad_hooks:
            raise RuntimeError("frozen embedding weights and backward hooks are unsupported")
        if token._version != token_version or grad._version != grad_version:
            raise RuntimeError("saved embedding backward input changed")
        with torch.no_grad():
            for value in build(token, grad):
                if value.shape != weight.shape or value.dtype != torch.bfloat16:
                    raise RuntimeError("completed embedding row gradient has wrong metadata")
                if weight.grad is None:
                    weight.grad = value.clone(memory_format=torch.preserve_format)
                else:
                    weight.grad.add_(value)
        del module._pending[frame]
        module._claimed.remove(frame)
        module._next_frame += 1
        done = True

    return run


class TableOwner(DeferredOwner):
    """Forward all occurrences; copy the completed canonical row gradient once."""
    def claim(self, frame):
        def completed_tiles(ids, gradients):
            for start in range(0, ids.shape[0], self.tile_size):
                tile_ids = ids[start:start + self.tile_size]
                rows, positions = _canonical(tile_ids, self.vocab_size)
                owned = rows.remainder(7) == self.rank
                indices = torch.div(rows[owned], 7, rounding_mode="floor")
                values = gradients[start:start + self.tile_size].reshape(-1, 1)[positions[owned]]
                output = torch.zeros_like(self.weight)
                output.index_copy_(0, indices, values)
                yield output

        return _claim_table(self, frame, completed_tiles)


class _TableFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, weight, module, tile):
        table, rows, positions = _assemble(raw, weight)
        ctx.save_for_backward(rows, positions)
        ctx.module, ctx.tile, ctx.weight, ctx.version = module, tile, weight, weight._version
        ctx.raw_shape = raw.shape
        return table

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("higher-order embedding gradients are unsupported")
        if (gradient.dtype != torch.bfloat16 or gradient.shape !=
                (ctx.weight.shape[0], ctx.weight.shape[1] + 1)):
            raise RuntimeError("completed table gradient must be full-width BF16")
        rows, positions = ctx.saved_tensors
        dx = torch.zeros(ctx.raw_shape, dtype=torch.float32, device=gradient.device)
        dx.reshape(-1, 2)[:, 1].index_copy_(0, positions, gradient[rows, 0].float())
        ctx.module._enqueue(ctx.tile, rows, gradient[:, 1:], ctx.weight, ctx.version)
        return dx, None, None, None


class TableResidual(DeferredResidual):
    """Assemble one tile's BF16 table and defer its completed residual gradient."""
    def forward(self, raw, tile):
        self._check_backward_dtype()
        if raw.ndim != 3 or raw.shape[0] != self.tile_size or raw.shape[-1] != 2 or raw.dtype != torch.float32:
            raise ValueError("table assembly requires one eight-sequence FP32 raw tile")
        if not torch.is_grad_enabled() or self._bypass_depth:
            if self._batch_frames is not None:
                raise RuntimeError("cannot evaluate during an active embedding batch")
            # Pipeline metadata probes may synthesize inconsistent copies for
            # repeated IDs. Only the explicit probe bypass may admit those.
            return _assemble(raw, self.weight, validate_duplicates=not self._bypass_depth)[0]
        self._issue(raw, tile)
        return _TableFunction.apply(raw, self.weight, self, tile)

    def claim(self, tile):
        return _claim_table(self, tile, lambda rows, gradient: (gradient,))


def make_table_embedding_shards(weight):
    if weight.ndim != 2 or weight.dtype != torch.bfloat16 or weight.shape[0] < 7:
        raise ValueError("expected BF16 embedding with at least seven rows")
    owners = tuple(TableOwner(weight[rank::7, :1], rank, weight.shape[0]) for rank in range(7))
    return owners, TableResidual(weight[:, 1:])


"""Explicit eight-sequence dense work inside larger scalar wire frames.

This is an integration primitive, not a PipelineStage replacement. The caller
owns communication and must post the returned frame dX before invoking dW.
"""
from dataclasses import dataclass

import torch
from torch import nn



@dataclass
class Frame:
    index: int
    raws: tuple
    losses: tuple
    consumed: bool = False


class DenseFrameRunner:
    """Retain ordinary forward graphs, then explicitly backpropagate tile order."""
    def __init__(self, stages, residual, frame_sequences=64, compiled=True, dense_backward="split"):
        if dense_backward not in ("split", "native"):
            raise ValueError("dense backward mode must be split or native")
        self.stages = nn.ModuleList(stages)
        self.residual = residual
        self.frame_sequences = frame_sequences
        self.dense_backward = dense_backward
        if (len(stages) != 8 or not stages[0].is_first or stages[0].is_last
                or not stages[-1].is_last or stages[-1].is_first
                or any(stage.is_first or stage.is_last for stage in stages[1:-1])):
            raise ValueError("dense runner requires the original eight stage roles")
        if frame_sequences <= 0 or frame_sequences % 8:
            raise ValueError("wire frames must contain complete eight-sequence tiles")
        self.table_mode = isinstance(stages[0], TableStage)
        if self.table_mode:
            if not isinstance(residual, TableResidual) or residual.backward_dtype != torch.bfloat16:
                raise ValueError("table bridge requires its BF16 completed-row residual")
        elif isinstance(stages[0].embed, BF16EmbeddingInput):
            if residual.backward_dtype != torch.float32:
                raise ValueError("FP32 bridge requires FP32 residual gradients")
        elif isinstance(stages[0].embed, nn.Identity):
            if residual.backward_dtype != torch.bfloat16:
                raise ValueError("identity bridge requires BF16 residual gradients")
        else:
            raise ValueError("first dense stage must consume reconstructed embeddings")
        all_params = [p for stage in stages for p in stage.parameters()] + [residual.weight]
        if len({id(p) for p in all_params}) != len(all_params):
            raise ValueError("dense regions must own disjoint parameters")
        if len({(p.device, p.untyped_storage()._cdata) for p in all_params}) != len(all_params):
            raise ValueError("dense regions must own disjoint parameter storage")
        if not compiled:
            raise ValueError("dense frame runner requires compiled split regions")
        self.coordinators = tuple(install_full_stage_compiled(
            stage, native_deferred=(dense_backward == "native" or (self.table_mode and index == 0)))
            for index, stage in enumerate(stages))
        self._frames = None
        self._issued = set()
        self._next_backward = self._next_dw = 0
        self._pending = set()

    def begin_batch(self, frames):
        if self._frames is not None or type(frames) is not int or frames <= 0:
            raise RuntimeError("invalid or undrained dense batch")
        for coordinator in self.coordinators:
            coordinator.assert_drained()
        self.residual.begin_batch(frames * (self.frame_sequences // 8))
        self._frames = frames
        self._issued.clear()
        self._next_backward = self._next_dw = 0

    def _tile_loss(self, raw, targets, index):
        if self.table_mode and self.residual._bypass_depth:
            # Pipeline metadata probes use arbitrary synthetic payload bytes.
            # Normalize IDs only in that explicit probe, before BOTH table
            # assembly and lookup; the scalar's differentiable path stays live.
            ids = raw[..., 0].to(torch.long).remainder(self.residual.weight.shape[0])
            raw = torch.stack((ids.to(torch.float32), raw[..., 1]), dim=-1)
        hidden = self.residual(raw, index)
        if self.table_mode:
            payload, used = self.stages[0](raw[..., 0].to(torch.long), hidden)
        else:
            payload, used = self.stages[0](hidden)
        for stage in self.stages[1:-1]:
            payload, used = stage(payload, used)
        return self.stages[-1](payload, used, targets=targets)

    def forward(self, raw, targets, frame):
        if (self._frames is None or frame in self._issued or
                type(frame) is not int or not 0 <= frame < self._frames):
            raise RuntimeError("invalid or duplicate dense frame")
        if raw.shape != (*targets.shape, 2) or raw.shape[0] != self.frame_sequences:
            raise ValueError("dense frame and target shapes differ")
        if not torch.is_grad_enabled():
            raise RuntimeError("training forward requires gradients; use evaluate")
        self._issued.add(frame)
        raws, losses = [], []
        tiles = self.frame_sequences // 8
        for tile, start in enumerate(range(0, self.frame_sequences, 8)):
            # This runner is the explicit pipeline boundary: return its dX to
            # the transport caller instead of connecting upstream autograd.
            part = raw[start:start + 8].detach().clone().requires_grad_()
            loss = self._tile_loss(part, targets[start:start + 8], frame * tiles + tile)
            raws.append(part)
            losses.append(loss)
        return Frame(frame, tuple(raws), tuple(losses))

    def backward(self, frame):
        if frame.consumed or frame.index != self._next_backward:
            raise RuntimeError("dense backwards must run once in frame order")
        frame.consumed = True
        callbacks, gradients = [], []
        tiles = self.frame_sequences // 8
        for tile, (raw, loss) in enumerate(zip(frame.raws, frame.losses, strict=True)):
            for coordinator in self.coordinators:
                coordinator.begin_backward()
            # Preserve original summed-loss unit seed and eight-sequence order.
            loss.backward()
            callbacks.append(tuple(coordinator.dw_builder() for coordinator in self.coordinators)
                             + (self.residual.claim(frame.index * tiles + tile),))
            if raw.grad is None:
                raise RuntimeError("dense tile did not return scalar input gradient")
            gradients.append(raw.grad)
        dx = torch.cat(gradients, dim=0)
        self._next_backward += 1
        self._pending.add(frame.index)
        done = False

        def finish():
            nonlocal done
            if done or frame.index != self._next_dw:
                raise RuntimeError("dense weight backwards must run once in frame order")
            for tile_callbacks in callbacks:
                for callback in tile_callbacks:
                    callback()
            callbacks.clear()
            self._pending.remove(frame.index)
            self._next_dw += 1
            done = True

        return dx, finish

    def finish_batch(self):
        if (self._frames is None or self._pending or len(self._issued) != self._frames
                or self._next_backward != self._frames or self._next_dw != self._frames):
            raise RuntimeError("dense batch is not drained")
        self.residual.finish_batch()
        for coordinator in self.coordinators:
            coordinator.assert_drained()
        self._frames = None

    @torch.no_grad()
    def evaluate(self, raw, targets):
        if self._frames is not None:
            raise RuntimeError("evaluation requires a drained dense batch")
        if raw.shape != (*targets.shape, 2) or raw.shape[0] % 8:
            raise ValueError("evaluation requires complete eight-sequence tiles")
        return tuple(self._tile_loss(raw[start:start + 8], targets[start:start + 8], None)
                     for start in range(0, raw.shape[0], 8))


"""Local ordinary-autograd control for the table-bridge dense frame.

Dense parameter gradients are computed before the upstream send. The optional
immediate residual mode also accumulates its table gradient before the send.
Only callback bookkeeping drains after posting; no ordinary GEMM is deferred.
"""
import copy
import torch
from torch import nn



class OrdinaryDenseFrameRunner(DenseFrameRunner):
    """Eight ordinary compiled stages with explicit residual accumulation mode."""

    _ordinary_dense_runner_marker = True

    def __init__(self, stages, residual, frame_sequences=64):
        if (len(stages) != 8 or not isinstance(stages[0], TableStage)
                or not isinstance(residual, TableResidual)
                or residual.backward_dtype != torch.bfloat16
                or not stages[0].is_first or stages[0].is_last
                or not stages[-1].is_last or stages[-1].is_first
                or any(s.is_first or s.is_last for s in stages[1:-1])):
            raise ValueError('ordinary runner requires eight table-bridge stage roles')
        if type(frame_sequences) is not int or frame_sequences <= 0 or frame_sequences % 8:
            raise ValueError('frame sequences must contain complete eight-sequence tiles')
        params = [p for stage in stages for p in stage.parameters()] + [residual.weight]
        if (len({id(p) for p in params}) != len(params)
                or len({(p.device, p.untyped_storage()._cdata) for p in params}) != len(params)):
            raise ValueError('dense regions require disjoint parameter storage')
        if any(getattr(stage, '_compiled_call_impl', None) is not None for stage in stages):
            raise ValueError('ordinary stages must be uncompiled and unwrapped')
        if any(not p.requires_grad or p._backward_hooks or p._post_accumulate_grad_hooks for p in params):
            raise ValueError('frozen parameters and gradient hooks are unsupported')
        self.stages = nn.ModuleList(stages)
        self.residual = residual
        self.frame_sequences = frame_sequences
        self.table_mode = True
        # These are ordinary Module.compile calls, with the upstream backend and
        # dynamic=False. No split compiler or native-deferred adapter is installed.
        for stage in stages:
            stage.compile(dynamic=False)
        self.coordinators = ()
        self._frames = None
        self._issued = set()
        self._next_backward = self._next_dw = 0
        self._pending = set()
        self._owned_frames = {}
        self._stages_id, self._residual_id = id(self.stages), id(self.residual)
        self._table_wire = (self.stages[0]._wire_pack, self.stages[0]._encode)
        self._wire_meta = tuple(copy.deepcopy(stage.wire_meta) for stage in self.stages[1:])
        self._stage_ids = tuple(id(stage) for stage in self.stages)
        self._compiled_calls = tuple(stage._compiled_call_impl for stage in self.stages)
        self._module_signatures = self._capture_modules()
        self._parameter_signatures = self._capture_parameters()
        self._buffer_signatures = self._capture_buffers()
        self._batch_versions = None
        self.assert_compiled_ownership()

    def _capture_modules(self):
        return tuple((i, name, id(module), getattr(module.forward, '__func__', module.forward),
                      id(getattr(module, '_compiled_call_impl', None)))
                     for i, stage in enumerate(self.stages) for name, module in stage.named_modules())

    def _capture_parameters(self):
        return tuple((i, name, id(p)) for i, stage in enumerate(self.stages)
                     for name, p in stage.named_parameters()) + (('residual', 'weight', id(self.residual.weight)),)

    def _capture_buffers(self):
        return tuple((i, name, id(value)) for i, stage in enumerate(self.stages)
                     for name, value in stage.named_buffers())

    def _parameters_and_buffers(self):
        return tuple(p for stage in self.stages for p in stage.parameters()) + (self.residual.weight,) + tuple(
            value for stage in self.stages for value in stage.buffers())

    def assert_compiled_ownership(self):
        if (id(self.stages) != self._stages_id or id(self.residual) != self._residual_id
                or (self.stages[0]._wire_pack, self.stages[0]._encode) != self._table_wire
                or tuple(stage.wire_meta for stage in self.stages[1:]) != self._wire_meta
                or tuple(id(stage) for stage in self.stages) != self._stage_ids
                or tuple(stage._compiled_call_impl for stage in self.stages) != self._compiled_calls
                or self._capture_modules() != self._module_signatures
                or self._capture_parameters() != self._parameter_signatures
                or self._capture_buffers() != self._buffer_signatures):
            raise RuntimeError('ordinary dense compiled ownership changed')
        for stage in self.stages:
            for module in stage.modules():
                if (hasattr(module, '_orig_mod') or module._forward_hooks or module._forward_pre_hooks
                        or module._backward_hooks or module._backward_pre_hooks):
                    raise RuntimeError('ordinary dense module hooks or wrappers are unsupported')
            for p in stage.parameters():
                if not p.requires_grad or p._backward_hooks or p._post_accumulate_grad_hooks:
                    raise RuntimeError('ordinary dense parameter hooks or freezing are unsupported')
        weight = self.residual.weight
        if not weight.requires_grad or weight._backward_hooks or weight._post_accumulate_grad_hooks:
            raise RuntimeError('ordinary residual parameter hooks or freezing are unsupported')
        if self._batch_versions is not None and tuple(x._version for x in self._parameters_and_buffers()) != self._batch_versions:
            raise RuntimeError('ordinary dense parameter or buffer changed during batch')

    def begin_batch(self, frames):
        self.assert_compiled_ownership()
        super().begin_batch(frames)
        self._batch_versions = tuple(x._version for x in self._parameters_and_buffers())
        self._owned_frames.clear()

    def forward(self, raw, targets, frame):
        self.assert_compiled_ownership()
        state = super().forward(raw, targets, frame)
        self.assert_compiled_ownership()
        self._owned_frames[frame] = state
        return state

    def _tile_loss(self, raw, targets, index):
        self.assert_compiled_ownership()
        result = super()._tile_loss(raw, targets, index)
        self.assert_compiled_ownership()
        return result

    def evaluate(self, raw, targets):
        self.assert_compiled_ownership()
        return super().evaluate(raw, targets)

    def finish_batch(self):
        self.assert_compiled_ownership()
        super().finish_batch()
        self._batch_versions = None

    def backward(self, frame):
        self.assert_compiled_ownership()
        if (self._frames is None or self._owned_frames.get(frame.index) is not frame
                or frame.consumed or frame.index != self._next_backward):
            raise RuntimeError('dense backwards must run once in frame order')
        frame.consumed = True
        del self._owned_frames[frame.index]
        callbacks, gradients = [], []
        tiles = self.frame_sequences // 8
        for tile, (raw, loss) in enumerate(zip(frame.raws, frame.losses, strict=True)):
            # Native autograd accumulates every dense parameter now. The table
            # bridge separately retains completed row gradients for its claim.
            self.assert_compiled_ownership()
            loss.backward()
            self.assert_compiled_ownership()
            callbacks.append(self.residual.claim(frame.index * tiles + tile))
            if raw.grad is None:
                raise RuntimeError('dense tile did not return scalar input gradient')
            gradients.append(raw.grad)
        dx = torch.cat(gradients, dim=0)
        self._next_backward += 1
        self._pending.add(frame.index)
        done = False

        def finish():
            nonlocal done
            self.assert_compiled_ownership()
            if done or frame.index != self._next_dw:
                raise RuntimeError('dense weight callbacks must run once in frame order')
            for callback in callbacks:
                callback()
            callbacks.clear()
            self._pending.remove(frame.index)
            self._next_dw += 1
            done = True

        return dx, finish


class _ImmediateTableFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, weight, module, tile):
        table, rows, positions = _assemble(raw, weight)
        ctx.save_for_backward(rows, positions)
        ctx.module, ctx.tile, ctx.weight, ctx.version = module, tile, weight, weight._version
        ctx.raw_shape = raw.shape
        return table

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError('higher-order embedding gradients are unsupported')
        if (gradient.dtype != torch.bfloat16 or gradient.shape !=
                (ctx.weight.shape[0], ctx.weight.shape[1] + 1)):
            raise RuntimeError('completed table gradient must be full-width BF16')
        rows, positions = ctx.saved_tensors
        dx = torch.zeros(ctx.raw_shape, dtype=torch.float32, device=gradient.device)
        dx.reshape(-1, 2)[:, 1].index_copy_(0, positions, gradient[rows, 0].float())
        ctx.module._record_immediate(ctx.tile, ctx.weight, ctx.version)
        # Autograd owns accumulation now; the noncontiguous view is not queued
        # for later use by our Python callback.
        return dx, gradient[:, 1:], None, None


class ImmediateTableResidual(TableResidual):
    """Local-only table bridge accumulating the residual gradient in backward."""

    def begin_batch(self, frame_count):
        super().begin_batch(frame_count)
        self._next_computed = 0

    def forward(self, raw, tile):
        self._check_backward_dtype()
        if raw.ndim != 3 or raw.shape[0] != self.tile_size or raw.shape[-1] != 2 or raw.dtype != torch.float32:
            raise ValueError('table assembly requires one eight-sequence FP32 raw tile')
        if not torch.is_grad_enabled() or self._bypass_depth:
            return super().forward(raw, tile)
        self._issue(raw, tile)
        return _ImmediateTableFunction.apply(raw, self.weight, self, tile)

    def _record_immediate(self, tile, weight, version):
        self._check_backward_dtype()
        if (tile != self._next_computed or tile not in self._issued or tile in self._pending
                or tile in self._claimed or self.weight is not weight or weight._version != version):
            raise RuntimeError('invalid or mutated immediate residual backward')
        if not weight.requires_grad or weight._backward_hooks or weight._post_accumulate_grad_hooks:
            raise RuntimeError('frozen embedding weights and backward hooks are unsupported')
        self._pending[tile] = (weight, version)
        self._next_computed += 1

    def claim(self, tile):
        self._check_backward_dtype()
        if tile not in self._pending or tile in self._claimed:
            raise RuntimeError('missing or already claimed immediate residual backward')
        self._claimed.add(tile)
        done = False

        def finish():
            nonlocal done
            self._check_backward_dtype()
            if done or tile != self._next_frame:
                raise RuntimeError('immediate residual callbacks must drain once in order')
            weight, version = self._pending[tile]
            if self.weight is not weight or weight._version != version:
                raise RuntimeError('embedding parameter changed before drain')
            if not weight.requires_grad or weight._backward_hooks or weight._post_accumulate_grad_hooks:
                raise RuntimeError('frozen embedding weights and backward hooks are unsupported')
            del self._pending[tile]
            self._claimed.remove(tile)
            self._next_frame += 1
            done = True

        return finish


"""Research PipelineStage wrappers for scalar-wire embedding repartition.

The caller supplies the frozen wire functions and owns the original validation
reduction over ``DenseFinalStage.evaluation_losses``. This is CPU-tested
integration scaffolding, not a submitted trainer. In ordinary dense mode,
parameter gradients accumulate before send; post-send callbacks only drain state.
"""
from contextlib import ExitStack, contextmanager
import copy
import weakref

import torch
from torch import nn



def _wire_class(function, expected_name):
    """Resolve the frozen autograd class referenced by the unwrapped wire call."""
    seen = set()
    while getattr(function, "__wrapped__", None) is not None:
        if id(function) in seen:
            raise RuntimeError("cyclic wire decorator")
        seen.add(id(function))
        function = function.__wrapped__
    code = getattr(function, "__code__", None)
    namespace = getattr(function, "__globals__", None)
    if code is None or namespace is None or "apply" not in code.co_names:
        raise RuntimeError("wire function does not reference a frozen autograd class")
    classes = {namespace[name] for name in code.co_names if name in namespace and
               isinstance(namespace[name], type) and issubclass(namespace[name], torch.autograd.Function)
               and namespace[name].__name__ == expected_name}
    if len(classes) != 1:
        raise RuntimeError("wire function has an ambiguous frozen autograd class")
    return classes.pop()


def _wire_binding(module, backward_dtype):
    unpack_cls = _wire_class(module.wire_unpack, "_WireUnpack")
    unpack_forward, unpack_backward = unpack_cls.forward, unpack_cls.backward
    actual_unpack = unpack_forward.__globals__.get("unpack")
    actual_pack = unpack_backward.__globals__.get("pack")
    pack_fn = getattr(module, "wire_pack", None)
    pack_cls = _wire_class(pack_fn, "_WirePack") if pack_fn is not None else None
    pack_forward = None if pack_cls is None else pack_cls.forward
    pack_backward = None if pack_cls is None else pack_cls.backward
    if pack_cls is not None and (pack_forward.__globals__.get("pack") is not actual_pack or
                                 pack_backward.__globals__.get("unpack") is not actual_unpack):
        raise RuntimeError("frozen wire pack and unpack namespaces disagree")
    expected = (pack, unpack) if backward_dtype is torch.bfloat16 else (
        (pack_fp32, unpack_fp32) if backward_dtype is torch.float32 else None)
    if expected is None or (actual_pack, actual_unpack) != expected:
        raise RuntimeError("embedding shard and frozen wire backward dtypes disagree")
    if backward_dtype is torch.float32 and (pack_fp32.__globals__.get("pack") is not pack or
                                             unpack_fp32.__globals__.get("unpack") is not unpack):
        raise RuntimeError("FP32 wire codec delegation changed")
    return (pack_cls, pack_forward, pack_backward, unpack_cls, unpack_forward,
            unpack_backward, actual_pack, actual_unpack)


class _Coordinator:
    def __init__(self, module, worker, dense=False, dense_gradient_policy="deferred"):
        if dense_gradient_policy not in ("deferred", "ordinary"):
            raise ValueError("unsupported dense gradient policy")
        if dense_gradient_policy == "ordinary" and (not dense or not isinstance(worker, OrdinaryDenseFrameRunner)
                or not isinstance(worker.residual, ImmediateTableResidual)):
            raise ValueError("ordinary gradient policy requires the immediate ordinary dense runner")
        if dense and getattr(worker, "_ordinary_dense_runner_marker", False) and dense_gradient_policy != "ordinary":
            raise ValueError("ordinary dense runner requires ordinary gradient policy")
        self.dense_gradient_policy = self._admitted_gradient_policy = dense_gradient_policy
        self.owner = weakref.ref(module)
        self.worker = worker
        self.dense = dense
        self.parameters = tuple((name, id(p)) for name, p in module.named_parameters())
        self.modules = tuple((name, id(child), getattr(child.forward, "__func__", child.forward))
                             for name, child in module.named_modules())
        self.wire_unpack = module.wire_unpack
        self.wire_pack = getattr(module, "wire_pack", None)
        self.wire_meta = copy.deepcopy(module.wire_meta)
        self.shard = worker.residual if dense else worker
        self.backward_dtype = self.shard.backward_dtype
        self.wire_binding = _wire_binding(module, self.backward_dtype)
        self.active = False
        self.bypassing = 0
        self.forward_index = self.backward_index = 0
        self.frame_count = 0
        self.current_snapshot = None
        self.pending = {}
        self.outstanding = set()

    def assert_compiled_owner(self, module):
        if (self.dense_gradient_policy != self._admitted_gradient_policy or
                self.dense_gradient_policy not in ("deferred", "ordinary")):
            raise RuntimeError("embedding pipeline gradient policy changed")
        if self.owner() is not module or getattr(module, "_split_compilation", None) is not self:
            raise RuntimeError("embedding pipeline owner changed")
        if tuple((name, id(p)) for name, p in module.named_parameters()) != self.parameters:
            raise RuntimeError("embedding pipeline parameter identity changed")
        if tuple((name, id(child), getattr(child.forward, "__func__", child.forward))
                 for name, child in module.named_modules()) != self.modules:
            raise RuntimeError("embedding pipeline module topology or forward changed")
        if getattr(module, "_compiled_call_impl", None) is not None or hasattr(module, "_orig_mod"):
            raise RuntimeError("outer embedding pipeline module must not be compiled")
        if (module.wire_unpack is not self.wire_unpack or
                getattr(module, "wire_pack", None) is not self.wire_pack or module.wire_meta != self.wire_meta):
            raise RuntimeError("embedding pipeline wire contract changed")
        if self.shard.backward_dtype is not self.backward_dtype:
            raise RuntimeError("embedding pipeline backward dtype changed")
        if _wire_binding(module, self.backward_dtype) != self.wire_binding:
            raise RuntimeError("embedding pipeline frozen wire binding changed")
        if self.dense:
            if module.stages is not self.worker.stages or module.residual is not self.worker.residual:
                raise RuntimeError("dense frame regions changed")
            if self.dense_gradient_policy == "ordinary":
                if not isinstance(self.worker, OrdinaryDenseFrameRunner) or not isinstance(self.worker.residual, ImmediateTableResidual):
                    raise RuntimeError("ordinary dense runner changed")
                for child in module.modules():
                    if child._forward_hooks or child._forward_pre_hooks or child._backward_hooks or child._backward_pre_hooks:
                        raise RuntimeError("ordinary embedding module hooks are unsupported")
                self.worker.assert_compiled_ownership()
            else:
                for stage, coordinator in zip(self.worker.stages, self.worker.coordinators, strict=True):
                    coordinator.assert_compiled_owner(stage)
        elif module.owner is not self.worker:
            raise RuntimeError("embedding owner changed")

    def begin_batch(self, frames):
        self.assert_drained()
        if self.active or self.bypassing:
            raise RuntimeError("embedding pipeline batch already active")
        self.worker.begin_batch(frames)
        self.active, self.frame_count = True, frames
        self.forward_index = self.backward_index = 0

    def next_forward(self):
        if not self.active or self.forward_index >= self.frame_count:
            raise RuntimeError("invalid embedding pipeline forward")
        frame = self.forward_index
        self.forward_index += 1
        return frame

    def begin_backward(self):
        if not self.active or self.current_snapshot is not None or self.backward_index >= self.forward_index:
            raise RuntimeError("invalid embedding pipeline backward")
        owner = self.owner()
        self.assert_compiled_owner(owner)
        self.current_snapshot = tuple((id(p.grad), p.grad._version) if p.grad is not None else None
                                      for p in owner.parameters())

    def queue_dense(self, frame, callback):
        if self.current_snapshot is None or frame != self.backward_index or frame in self.pending:
            raise RuntimeError("invalid dense frame backward")
        self.pending[frame] = callback

    def dw_builder(self):
        if self.current_snapshot is None:
            raise RuntimeError("embedding backward was not started")
        owner = self.owner()
        self.assert_compiled_owner(owner)
        current = tuple((id(p.grad), p.grad._version) if p.grad is not None else None
                        for p in owner.parameters())
        if self.dense_gradient_policy != "ordinary" and current != self.current_snapshot:
            raise RuntimeError("embedding parameter gradient changed before send post")
        frame = self.backward_index
        callback = self.pending.pop(frame) if self.dense else self.worker.claim(frame)
        self.current_snapshot = None
        self.backward_index += 1
        ticket = object()
        self.outstanding.add(ticket)

        def finish():
            if ticket not in self.outstanding:
                raise RuntimeError("embedding frame callback already executed")
            self.assert_compiled_owner(self.owner())
            callback()
            self.outstanding.remove(ticket)

        return finish

    def assert_drained(self):
        owner = self.owner()
        if owner is None:
            raise RuntimeError("embedding pipeline owner expired")
        self.assert_compiled_owner(owner)
        if self.current_snapshot is not None or self.pending or self.outstanding:
            raise RuntimeError("embedding pipeline has pending backward work")

    def finish_batch(self):
        self.assert_drained()
        if not self.active or self.forward_index != self.frame_count or self.backward_index != self.frame_count:
            raise RuntimeError("embedding pipeline batch is incomplete")
        self.worker.finish_batch()
        self.active = False

    @contextmanager
    def bypass(self):
        self.assert_drained()
        if self.active:
            raise RuntimeError("cannot bypass an active embedding batch")
        self.bypassing += 1
        try:
            with ExitStack() as stack:
                if self.dense:
                    stack.enter_context(self.worker.residual.bypass())
                    for coordinator in self.worker.coordinators:
                        stack.enter_context(coordinator.bypass())
                else:
                    stack.enter_context(self.worker.bypass())
                yield
        finally:
            self.bypassing -= 1


class OwnerStage(nn.Module):
    def __init__(self, owner, rank, wire_pack, wire_unpack, wire_meta):
        super().__init__()
        if rank not in range(7) or owner.rank != rank:
            raise ValueError("owner rank mismatch")
        self.owner = owner
        self.is_first, self.is_last = rank == 0, False
        self.wire_pack, self.wire_unpack, self.wire_meta = wire_pack, wire_unpack, wire_meta
        self._split_compilation = _Coordinator(self, owner)

    def forward(self, x, used=None, targets=None):
        self._split_compilation.assert_compiled_owner(self)
        raw = initial_raw(x) if self.is_first else self.wire_unpack(x, used, self.wire_meta)
        coordinator = self._split_compilation
        frame = None if coordinator.bypassing or not torch.is_grad_enabled() else coordinator.next_forward()
        return self.wire_pack(self.owner(raw, frame))


class _DenseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, targets, coordinator, frame):
        with torch.enable_grad():
            saved = coordinator.worker.forward(raw, targets, frame)
        ctx.coordinator, ctx.frame = coordinator, saved
        return torch.stack(tuple(loss.detach() for loss in saved.losses)).sum()

    @staticmethod
    def backward(ctx, gradient):
        if torch.is_grad_enabled():
            raise RuntimeError("higher-order dense frame gradients are unsupported")
        if gradient.ndim != 0 or not torch.equal(gradient, torch.ones_like(gradient)):
            raise RuntimeError("dense frame backward requires a unit loss seed")
        dx, finish = ctx.coordinator.worker.backward(ctx.frame)
        ctx.coordinator.queue_dense(ctx.frame.index, finish)
        return dx, None, None, None


class DenseFinalStage(nn.Module):
    def __init__(self, runner, wire_unpack, wire_meta, *, dense_gradient_policy="deferred"):
        super().__init__()
        self.stages, self.residual = runner.stages, runner.residual
        self.is_first, self.is_last = False, True
        self.wire_unpack, self.wire_meta = wire_unpack, wire_meta
        self.evaluation_losses = []
        self._split_compilation = _Coordinator(self, runner, dense=True, dense_gradient_policy=dense_gradient_policy)

    def clear_evaluation_losses(self):
        self._split_compilation.assert_drained()
        if self._split_compilation.active:
            raise RuntimeError("cannot clear validation losses during an active embedding batch")
        self.evaluation_losses.clear()

    def forward(self, x, used=None, targets=None):
        self._split_compilation.assert_compiled_owner(self)
        raw = self.wire_unpack(x, used, self.wire_meta)
        coordinator = self._split_compilation
        if coordinator.bypassing:
            losses = tuple(coordinator.worker._tile_loss(raw[start:start + 8], targets[start:start + 8], None)
                           for start in range(0, raw.shape[0], 8))
            return torch.stack(losses).sum()
        if not torch.is_grad_enabled():
            losses = coordinator.worker.evaluate(raw, targets)
            self.evaluation_losses.extend(loss.detach() for loss in losses)
            return torch.stack(losses).sum()
        if not raw.requires_grad:
            raise RuntimeError("dense frame transport must require input gradients")
        return _DenseFunction.apply(raw, targets, coordinator, coordinator.next_forward())


class _EmbeddingAdapter(SplitBackwardAdapter):
    def begin_batch(self):
        super().begin_batch()
        self.stage.submod._split_compilation.begin_batch(self.n_microbatches)

    def finish_batch(self):
        super().finish_batch()
        self.stage.submod._split_compilation.finish_batch()


class EmbeddingPipelineSchedule(SplitBackward1F1B):
    def __init__(self, stage, n_microbatches, *args, trace=None, **kwargs):
        coordinator = getattr(stage.submod, "_split_compilation", None)
        if not isinstance(coordinator, _Coordinator):
            raise ValueError("stage needs an embedding pipeline coordinator")
        stage.dw_builder = coordinator.dw_builder
        super().__init__(stage, n_microbatches, *args, trace=trace, **kwargs)
        if self.scale_grads:
            raise ValueError("embedding pipeline requires unscaled summed gradients")
        self.split_backward = _EmbeddingAdapter(stage, n_microbatches, trace)

    def eval(self, *args, **kwargs):
        with torch.no_grad():
            return super().eval(*args, **kwargs)

    def _initialize_stage(self, *args, **kwargs):
        # Schedule1F1B initializes eval metadata too. Its probe must not append
        # fake validation losses, just as train probing must not queue dW.
        with self._stage.submod._split_compilation.bypass():
            return super()._initialize_stage(*args, **kwargs)


def _configure_candidate_compiler():
    # Eight instances share GPTStage.forward's code object; the default cache
    # limit silently falls back to eager before all regions are compiled.
    import torch._dynamo.config as dynamo_config
    if not hasattr(dynamo_config, "fail_on_recompile_limit_hit"):
        raise RuntimeError("unsupported Dynamo configuration")
    dynamo_config.recompile_limit = 64
    dynamo_config.fail_on_recompile_limit_hit = True
    cuda_backend = torch.backends.cuda
    names = ("cudnn_sdp_enabled", "enable_cudnn_sdp", "flash_sdp_enabled",
             "mem_efficient_sdp_enabled", "math_sdp_enabled", "fp16_bf16_reduction_math_sdp_allowed")
    if any(not callable(getattr(cuda_backend, name, None)) for name in names):
        raise RuntimeError("unsupported SDPA configuration API")
    def other_settings():
        return (cuda_backend.flash_sdp_enabled(), cuda_backend.mem_efficient_sdp_enabled(),
                cuda_backend.math_sdp_enabled(), cuda_backend.fp16_bf16_reduction_math_sdp_allowed(),
                cuda_backend.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
                torch.is_deterministic_algorithms_warn_only_enabled())
    prior = other_settings()
    if not any(prior[:3]):
        raise RuntimeError("no non-cuDNN SDPA backend is enabled")
    cuda_backend.enable_cudnn_sdp(False)
    if cuda_backend.cudnn_sdp_enabled() or other_settings() != prior:
        raise RuntimeError("no-cuDNN SDPA profile could not be applied without changing other settings")


def _initialize_canonical(model, trial):
    # Each rank initializes the same complete CPU model in the same order.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12345 + trial)
        with torch.no_grad():
            for index in range(8):
                for name, p in GPTStage(model, index, 8).named_parameters():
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


def _reset_canonical(stage_module, rank, trial):
    stage_module._split_compilation.assert_drained()
    if stage_module._split_compilation.active:
        raise RuntimeError("cannot reset active pipeline")
    fresh = GPT(vocab_size=50304, num_layers=8, model_dim=1024)
    _initialize_canonical(fresh, trial)
    with torch.no_grad():
        if rank < 7:
            stage_module.owner.weight.copy_(fresh.embed.weight[rank::7, :1])
        else:
            stage_module.residual.weight.copy_(fresh.embed.weight[:, 1:])
            for index, destination in enumerate(stage_module.stages):
                original = dict(GPTStage(fresh, index, 8).named_parameters())
                for name, parameter in destination.named_parameters():
                    parameter.copy_(original[name])


def _candidate_optimizers(stage_module, rank):
    if rank < 7:
        groups = [dict(params=[stage_module.owner.weight], lr=0.7)]
        return [AdamW(groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)]
    stages = stage_module.stages
    opts = []
    for index, layer in enumerate(stages):
        groups = []
        if index == 0:
            groups.append(dict(params=[stage_module.residual.weight], lr=0.7))
        if index == 7:
            groups.append(dict(params=[layer.proj.weight], lr=0.004))
        groups.append(dict(params=[p for p in layer.parameters() if p.ndim < 2], lr=0.015))
        opts.append(AdamW(groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True))
        opts.append(Muon([p for p in layer.block.parameters() if p.ndim >= 2],
                         lr=0.025, weight_decay=0.05))
    return opts


def _make_candidate_stage(model, rank, device, sequence_length=1024, frame_sequences=64):
    if len(model.blocks) != 8 or rank not in range(8):
        raise ValueError("candidate requires eight stages and a valid rank")
    if sequence_length <= 0 or frame_sequences <= 0 or frame_sequences % 8:
        raise ValueError("candidate frames require complete eight-sequence tiles")
    width = model.blocks[0].attn.q.in_features
    stage_module = GPTStage(model, rank, 8)
    del stage_module.block
    if stage_module.is_first:
        del stage_module.embed, stage_module.norm1
    if stage_module.is_last:
        del stage_module.norm2, stage_module.proj
    stage_module.wire_meta = ((frame_sequences, sequence_length, 2), torch.float32)
    stage_module.wire_pack, stage_module.wire_unpack = wire_pack, wire_unpack
    if rank < 7:
        stage_module.owner = TableOwner(model.embed.weight[rank::7, :1], rank,
                                        model.embed.weight.shape[0]).to(device)
        stage_module._transport_mode = "owner"
        stage_module._split_compilation = _Coordinator(stage_module, stage_module.owner)
    else:
        dense_model = copy.deepcopy(model)
        original_stages = [_DenseGPTStage(dense_model, i, 8) for i in range(8)]
        dense_stages = [TableStage(original_stages[0], local_dense_pack, encode), *original_stages[1:]]
        for region in dense_stages[1:]:
            region.wire_meta = ((8, sequence_length, width), torch.bfloat16)
        for region in dense_stages:
            region.to(device)
        residual = ImmediateTableResidual(model.embed.weight[:, 1:]).to(device)
        runner = OrdinaryDenseFrameRunner(dense_stages, residual, frame_sequences=frame_sequences)
        stage_module.stages, stage_module.residual = runner.stages, runner.residual
        stage_module.evaluation_losses = []
        stage_module._transport_mode = "dense"
        stage_module._split_compilation = _Coordinator(stage_module, runner, dense=True, dense_gradient_policy="ordinary")
    return stage_module


_configure_candidate_compiler()
assert len(model.blocks) == world_size
_initialize_canonical(model, 0)
stage_mod = _make_candidate_stage(model, rank, device)
# The full model is used for canonical construction and parameter accounting only.
del model
stage_in, stage_out = None, None
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
schedule = EmbeddingPipelineSchedule(stage, n_microbatches=n_microbatches,
                        loss_fn=lambda out, tgt: out,
                        scale_grads=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for trial_index in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 3000

    if trial_index:
        _reset_canonical(stage_mod, rank, trial_index)
    optimizers = _candidate_optimizers(stage_mod, rank)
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
    _table_root, _table_start_step, _table_stop_step, _table_seconds, _table_segment, _table_checkpoint_step = _table_controls()
    _table_store = TableCheckpointStore(_table_root, rank, world_size) if _table_root else None
    if _table_store is not None:
        _table_identity = _table_checkpoint_identity(batch_size)
        _table_counts = [row["tokens"] for row in _table_identity["data"]
                         if row["name"].startswith("fineweb_train_")]
        _table_parent = None
        if _table_start_step:
            _table_resume = _table_store.load_generation(_table_start_step, stage_mod, optimizers,
                                                        stage, schedule.split_backward, _table_identity)
            if _table_resume["trial"] != trial_index or _table_resume["segment"] + 1 != _table_segment:
                raise ValueError("checkpoint trajectory segment differs")
            _table_expected_cursor = table_loader_cursor(_table_counts, batch_size, _table_start_step)
            if _table_resume["cursor"] != _table_expected_cursor:
                raise ValueError("checkpoint cursor does not match dataset")
            train_loader, _ = table_replay_loader(train_loader, _table_start_step,
                                                  _table_resume["next_batch_hash"])
            _table_parent = _table_sha(_table_store._folder(_table_start_step) / "manifest.json")
        print0(("RESUMED SEGMENT " if _table_start_step else "INITIAL SEGMENT ") + _table_json({
            "index": _table_segment, "start_update": _table_start_step, "horizon": train_steps,
            "parent_manifest_sha256": _table_parent, "source": _table_identity["source"],
            "clock_scope": "this process only; original frozen clocks unchanged"}), console=True)
    for step in range(_table_start_step, train_steps + 1):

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
                        stage_mod.clear_evaluation_losses()
                        schedule.eval(target=val_targets[sl],
                                      targets=val_targets[sl], return_outputs=False)
                        val_loss += sum(l.float() for l in stage_mod.evaluation_losses)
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
        if stage_mod.is_first:
            schedule.step(inputs)
        elif stage_mod.is_last:
            # targets= is microbatched by the schedule into GPTStage.forward
            schedule.step(target=targets, targets=targets, return_outputs=False)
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
        if _table_store is not None and step + 1 < train_steps:
            # Every rank takes the same branch; stopping is independent of loss.
            _table_stop = bool(_table_stop_step and step + 1 >= _table_stop_step)
            if _table_seconds and (step + 1) % 5 == 0:
                _table_expired = torch.tensor([int(rank == 0 and
                    time.monotonic() - _table_process_start >= _table_seconds)], device=device)
                dist.broadcast(_table_expired, src=0)
                _table_stop = _table_stop or bool(_table_expired.item())
            if _table_stop or step + 1 == _table_checkpoint_step:
                torch.cuda.synchronize()
                dist.barrier()
                train_loader, _table_next_hash = table_peek_loader(train_loader)
                _table_cursor = table_loader_cursor(_table_counts, batch_size, step + 1)
                _table_store.save_generation(step + 1, stage_mod, optimizers, stage,
                    schedule.split_backward, _table_identity, _table_cursor, _table_next_hash,
                    trial=trial_index, horizon=train_steps, segment=_table_segment)
                dist.barrier()
                if rank == 0:
                    _table_commit = _table_store.commit_generation(step + 1, _table_identity)
                    print0("CHECKPOINT COMMITTED " + _table_json({"generation": step + 1,
                        "manifest_sha256": _table_commit["sha256"], "segment": _table_segment,
                        "terminal": _table_stop,
                        "elapsed_process_seconds": time.monotonic() - _table_process_start}), console=True)
                dist.barrier()
                if _table_stop:
                    break
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
