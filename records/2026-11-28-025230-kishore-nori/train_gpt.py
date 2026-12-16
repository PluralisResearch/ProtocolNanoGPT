"""
Protocol NanoGPT submission, candidate 39 (2026-11-27).
ReparamSSN with a quantised, entropy-coded wire, two blocks per stage and pipelining across steps.

Model
  - Width d = 768 (6 heads of 128); SSN subspace k = 64; 203,703,836 parameters (cap 203,828,352).
  - Stage s runs block B_{s-1}'s MLP, all of block A_s, then block B_s's attention.
    Only that last write is confined to span(U) before the boundary.
  - The last stage runs B_6's MLP, three full blocks in the same stage budget, then the head.
  - The cap refit sets the MLP width: 3180 on stages 0-6, 3708 on the last stage.
  - Zero-byte side information on every stage, outside span(U):
      learned token tables (rank 96), position tables (rank 32), a learned gain on the fixed token code.
  - Each sender adds a small learned tanh correction to its k coordinates.
  - The last stage adds the head's own rows of its tokens (read without gradient) through a learned d x d map.
  - Attention runs over the microbatch's rows as one contiguous token stream (the frozen loader's order):
    causal, inside a document, window 2048 (modded-nanogpt record #12). No bytes, no parameters.
  - Partial key offset: the keys' zero-frequency RoPE dimensions take the previous token's values
    (modded-nanogpt record #49). No bytes, no parameters.

Wire (both legs Huffman-coded without loss; per-message tables, decoded chunk-parallel)
  - Forward: 4-bit coordinates (nearest) with an 8-bit per-token scale 2^(e/8).
    The codes are predicted along the sequence from their decoded neighbours (lossless) before coding.
  - Gradient: 3-bit coordinates on one step per message, with subtractive dither (unbiased, no bytes).
  - Token ids are not sent: every rank runs the frozen loader, and each stage takes its microbatch's ids
    as an argument, as the last stage takes its targets.
  - 33 + 24 = 57 bytes per token before coding; about 44.4 billed.
  - Code lengths and the predictor are rebuilt every 8 messages (lengths sooner if a symbol has no code).
    Both travel in every frame, so decoding is always exact.

Training
  - NorMuon on the block matrices (rate 0.015, x2 on the maps into span(U)), one CUDA graph per stage.
  - AdamW elsewhere (embedding and head rates x2).
  - WSD schedule, 70% cooldown, over a 3375-step plan; per-stage init seeds.
  - 1F1B as one stream of microbatches across steps, no flush (weight stashing), 128 sequences per microbatch.
    Step 0 alone is synchronous; every later step runs the same stream, so the steady-state estimate applies.
  - The head's loss runs in chunks of 16384 tokens; its weight gradient runs after the input gradient is sent.

Validation pauses the stream instead of draining it
  - Each rank stops right after the forward that follows its update before a validation step.
  - At that point every message sent so far has been received and billed with the clock running.
  - The held outputs are sent (and stamped) after the clock restarts. Training and the meter are unchanged.

Environment
  - WAN_MODE, TRAIN_STEPS, MAX_STEPS; VAL_PAUSE=0 (the drained timing, for comparison).
  - Checks: MEM_REPORT, OPT_TIME, ENTROPY_VERIFY, XROW_VERIFY.
  - CPU checks only: COMPILE, COMPUTE_DTYPE, MBS, SSN_K, PARAM_CAP, NOFLUSH_SYNC.
"""
import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from pathlib import Path

import copy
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
#        SSN (subspace network)        #
########################################

VOCAB_SIZE = 50304
NUM_LAYERS = 8
MODEL_DIM = 768
# Lines that set a baseline value and then ours (SSN_K, mbs, train_steps): the CPU-check tools
# patch the baseline line, so it stays.
SSN_K = 160             # subspace rank
SSN_K = int(os.environ.get("SSN_K", 64))
assert 0 < SSN_K < MODEL_DIM and SSN_K % 8 == 0

# the FFN width is refit below so that the model uses the parameter cap
FFN_HIDDEN = 11292
BLOCKS = 2               # blocks per stage
LAST_BLOCKS = 3          # blocks on the last stage, in the same stage budget
ANCHOR_OUT = 96          # rank of each stage's token table outside span(U)
POS_OUT = 32             # rank of each stage's position table outside span(U)
ENC_MLP = 64             # hidden width of each sender's tanh correction
FWD_BITS, BWD_BITS = 4, 3
SOFTCAP = 15.0
HEAD_CHUNK = 16384       # tokens per chunk of the head's loss

# Activation/GEMM dtype: bf16 on the GPU (fp32 for the CPU checks). Master weights stay fp32.
COMPUTE_DTYPE = {"bf16": torch.bfloat16, "fp32": torch.float32}[
    os.environ.get("COMPUTE_DTYPE") or "bf16"]
COMPILE = os.environ.get("COMPILE", "1") == "1"   # COMPILE=0: eager (CPU checks)

ssn = dict(U=None, fixed=None)

def ssn_setup():
    """Seed-derived on every rank, so no comm is owed."""
    gen = torch.Generator().manual_seed(1337)  # CPU: identical on every rank
    U = torch.linalg.qr(torch.randn(MODEL_DIM, SSN_K, generator=gen))[0]
    fixed = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=gen)
    ssn["U"] = U.cuda()
    # per-stage fixed bases orthogonal to U for the token and position tables (own generators)
    for key, r, seed in (("Qout", ANCHOR_OUT, 2000), ("Qpos", POS_OUT, 4000)):
        ssn[key] = []
        for st in range(NUM_LAYERS):
            G = torch.randn(MODEL_DIM, r, generator=torch.Generator().manual_seed(seed + st))
            G = G - U @ (U.T @ G)
            ssn[key].append(torch.linalg.qr(G)[0].to(ssn["U"].device))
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
        return F.embedding(tokens, self.weight).to(COMPUTE_DTYPE) @ ssn["U"].to(COMPUTE_DTYPE).T

class EncMLP(nn.Module):
    """Sender correction f(x_d) = proj(tanh(fc(RMSNorm(x_d)))), d -> r -> k; proj starts at 0."""
    def __init__(self, dim, r, k):
        super().__init__()
        self.fc = nn.Linear(dim, r)
        self.proj = nn.Linear(r, k)

    def forward(self, xd):
        h = torch.tanh(F.linear(F.rms_norm(xd, (xd.size(-1),)), self.fc.weight.type_as(xd),
                                self.fc.bias.type_as(xd)))
        return F.linear(h, self.proj.weight.type_as(xd), self.proj.bias.type_as(xd))


# The head's weight gradient runs after the input gradient has been sent (the stream turns the
# store on).
DEFER = True
wstore = {"on": False, "q": []}

def _weight_grads(x, g):
    g2 = g.reshape(-1, g.size(-1))
    return g2.T @ x.reshape(-1, x.size(-1)), g2.sum(0)

def run_deferred_weight_grads():
    """Queued head dW, db (x, g, w, b, loss scale) since the last call, into the .grad fields."""
    q, wstore["q"] = wstore["q"], []
    with torch.no_grad():
        for x, g, w, b, s in q:
            gw, gb = _weight_grads(x, g)
            gw, gb = gw * s, gb * s
            for p, d in ((w, gw), (b, gb)):
                d = d.to(p.dtype)
                p.grad = d if p.grad is None else p.grad.add_(d)

# Head, softcap and loss in chunks: only the bf16 gradient of each chunk's logits is kept, the fp32
# temporaries die with the chunk. In GPipe order (the synchronous step) dX, dW, db are formed in the
# forward and G dropped at once.
headmode = {"eager": False}

def _softcap_ce(z, t, cap: float, need_grad: bool):
    """Summed cross-entropy of cap * z / sqrt(z^2 + cap^2) against t and (need_grad) its gradient
    w.r.t. z in z's dtype: (softmax(y) - onehot(t)) * dy/dz, dy/dz = cap^3 (z^2 + cap^2)^(-3/2)."""
    zf = z.float()
    r = torch.rsqrt(zf * zf + cap * cap)
    y = cap * zf * r
    lse = torch.logsumexp(y, dim=-1)
    loss = (lse - y.gather(-1, t[:, None]).squeeze(-1)).sum()
    if not need_grad:
        return loss, None
    p = torch.exp(y - lse[:, None]).scatter_add(-1, t[:, None],
                                               torch.full((t.numel(), 1), -1.0, device=z.device))
    return loss, (p * (cap ** 3) * r ** 3).to(z.dtype)

_softcap_ce_c = torch.compile(_softcap_ce, dynamic=False) if COMPILE else _softcap_ce

class _ChunkedHeadLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, w, b, t, need_grad):
        x, t = h.reshape(-1, h.size(-1)), t.reshape(-1).long()
        wc, bc = w.type_as(x), b.type_as(x)
        loss, xs, gs = x.new_zeros((), dtype=torch.float32), [], []
        eager = need_grad and headmode["eager"]
        dxs, gw, gb = [], None, None
        for i in range(0, x.size(0), HEAD_CHUNK):
            xi = x[i:i + HEAD_CHUNK]
            l, g = _softcap_ce_c(F.linear(xi, wc, bc), t[i:i + HEAD_CHUNK], SOFTCAP, need_grad)
            loss = loss + l
            if eager:   # GPipe order: the chunk's gradients now, G dropped
                dxs.append(g @ wc)
                gwi = (g.T @ xi).float()
                gw = gwi if gw is None else gw.add_(gwi)
                gbi = g.sum(0).float()
                gb = gbi if gb is None else gb.add_(gbi)
            elif need_grad:
                xs.append(xi); gs.append(g)
        ctx.xs, ctx.gs, ctx.wc, ctx.w, ctx.b, ctx.hshape = xs, gs, wc, w, b, h.shape
        ctx.eager = (torch.cat(dxs), gw, gb) if eager else None
        return loss

    @staticmethod
    def backward(ctx, gout):
        xs, gs, wc, w, b = ctx.xs, ctx.gs, ctx.wc, ctx.w, ctx.b
        ctx.xs = ctx.gs = None
        if ctx.eager is not None:   # formed in the forward pass (GPipe order)
            dx, gw, gb = ctx.eager
            ctx.eager = None
            return ((dx * gout.to(dx.dtype)).view(ctx.hshape), (gw * gout).to(w.dtype),
                    (gb * gout).to(b.dtype), None, None)
        dx = torch.cat([g @ wc for g in gs]) * gout.to(wc.dtype)
        if wstore["on"]:   # dW, db after the send, chunk by chunk
            wstore["q"].extend((x, g, w, b, gout) for x, g in zip(xs, gs))
            return dx.view(ctx.hshape), None, None, None, None
        gw = sum(g.reshape(-1, g.size(-1)).T @ x for x, g in zip(xs, gs)) * gout
        gb = sum(g.sum(0) for g in gs) * gout
        return dx.view(ctx.hshape), gw.to(w.dtype), gb.to(b.dtype), None, None

@torch.compiler.disable
def chunked_head_loss(h, w, b, targets):
    need = torch.is_grad_enabled() and (h.requires_grad or w.requires_grad)
    return _ChunkedHeadLoss.apply(h, w, b, targets, need)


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

# ----- Attention across the rows of a microbatch -----
# The frozen loader yields each step as one contiguous chunk of text, viewed as rows of 1024 tokens.
# So a microbatch's rows are consecutive text, and every stage already holds all of them.
# Attention runs over the microbatch as ONE stream of mbs x 1024 tokens:
#   - causal, inside a document (documents start at the end-of-text id), within the last XROW positions;
#   - RoPE positions run along the stream (relative, so the offset is immaterial);
#   - microbatches stay independent (the first row sees no earlier rows).
# FlexAttention on the GPU; the block mask is built once per microbatch and shared by the stage's attentions.
# The CPU checks use dense SDPA with the same mask (FlexAttention has no CPU backward).
XROW = 2048              # attention window, in tokens
XROW_TILE = 128          # FlexAttention's block size
EOT_ID = 50256           # end-of-text id: each document starts with it
XROW_VERIFY = os.environ.get("XROW_VERIFY", "0") == "1"   # debug: check the mask cache and the tile mask
xrow = {"key": None, "mask": None, "wt": None}

from torch.nn.attention.flex_attention import flex_attention, create_block_mask
from torch.nn.attention.flex_attention import _create_sparse_block_from_block_mask
_flex_compiled = {}

def xrow_tile_block_mask(docs: Tensor, n: int, mask_mod):
    """The BlockMask that create_block_mask(mask_mod, ..., BLOCK_SIZE=128) returns, built from tile-level
    document ids instead of an N x N pass.
    Query tile i, key tile j (positions [128 i, 128 i + 127]; docs non-decreasing):
      - j > i: empty; j = i: partial (q >= k only);
      - j < i: some pair exists iff the key tile's last document = the query tile's first,
        and the closest pair is inside the window (128 (i - j) - 127 < w);
      - full iff the key tile's first document = the query tile's last (one document spans both),
        and the farthest pair is inside the window (128 (i - j) + 127 < w)."""
    S, w = XROW_TILE, XROW
    first, last = docs[0::S], docs[S - 1::S]
    t = torch.arange(n // S, device=docs.device)
    qi, kj = t[:, None], t[None, :]
    below = kj < qi
    full = below & (first[None, :] == last[:, None]) & (S * (qi - kj) + (S - 1) < w)
    some = (kj == qi) | (below & (last[None, :] == first[:, None]) & (S * (qi - kj) - (S - 1) < w))
    partial = some & ~full
    tiles = (partial.to(torch.int8)[None, None], full.to(torch.int8)[None, None])
    return _create_sparse_block_from_block_mask(tiles, mask_mod, (n, n), S, S)

@torch.compiler.disable
def xrow_block_mask(tokens: Tensor):
    """BlockMask over the flattened stream, cached by the identity of the microbatch's token tensor
    (each stage makes a fresh one per microbatch), so the reuse costs no host sync."""
    flat = tokens.reshape(-1)
    key = xrow["key"]
    if key is not None and key[0] is tokens:
        if XROW_VERIFY:
            assert torch.equal(key[1], flat), "XROW block-mask cache: tokens changed in place"
        return xrow["mask"]
    docs = (flat == EOT_ID).cumsum(0)
    if xrow["wt"] is None or xrow["wt"].device != flat.device:
        # made once: a host-to-device copy waits for the stream
        xrow["wt"] = torch.tensor(XROW, device=flat.device, dtype=docs.dtype)
    wt = xrow["wt"]
    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (docs[q_idx] == docs[kv_idx]) & (q_idx - kv_idx < wt)
    n = flat.numel()
    if n % XROW_TILE == 0:   # from the tiles' first and last documents: no N x N pass
        bm = xrow_tile_block_mask(docs, n, mask_mod)
        if XROW_VERIFY:
            ref = create_block_mask(mask_mod, None, None, n, n, device=flat.device, _compile=flat.is_cuda,
                                    BLOCK_SIZE=XROW_TILE)
            for name in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices",
                         "q_num_blocks", "q_indices", "full_q_num_blocks", "full_q_indices"):
                assert torch.equal(getattr(bm, name), getattr(ref, name)), f"XROW tile mask differs: {name}"
            assert bm.BLOCK_SIZE == ref.BLOCK_SIZE and bm.seq_lengths == ref.seq_lengths
    else:
        bm = create_block_mask(mask_mod, None, None, n, n, device=flat.device, _compile=flat.is_cuda,
                               BLOCK_SIZE=n)
    xrow["key"], xrow["mask"] = (tokens, flat.clone() if XROW_VERIFY else None), bm
    return bm

def xrow_dense(q: Tensor, k: Tensor, v: Tensor, tokens: Tensor, scale: float) -> Tensor:
    """The same attention as dense-mask SDPA (CPU checks; O(N^2) memory)."""
    flat = tokens.reshape(-1)
    i = torch.arange(flat.numel(), device=flat.device)
    docs = (flat == EOT_ID).cumsum(0)
    m = (i[:, None] >= i[None, :]) & (docs[:, None] == docs[None, :]) & (i[:, None] - i[None, :] < XROW)
    y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                       scale=scale, attn_mask=m[None, None])
    return y.transpose(1, 2)

@torch.compiler.disable
def xrow_attention(q: Tensor, k: Tensor, v: Tensor, tokens: Tensor, scale: float) -> Tensor:
    """q, k, v [1, N, H, D] (normed, rotated) -> [1, N, H, D]."""
    if not q.is_cuda:
        return xrow_dense(q, k, v, tokens, scale)
    bm = xrow_block_mask(tokens)
    fn = _flex_compiled.setdefault("f", torch.compile(flex_attention, dynamic=False))
    y = fn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), block_mask=bm, scale=scale)
    return y.transpose(1, 2)

def key_offset(k: Tensor) -> Tensor:
    """Partial key offset: the keys' zero-frequency dimensions of the half-truncated RoPE table
    ([D/4, D/2) and [3D/4, D)) take the previous token's values, so one layer can do an induction step
    (match the token before, copy the one after). Position 0 of the stream keeps its own."""
    D = k.size(-1)
    keep = torch.ones(D, dtype=torch.bool, device=k.device)
    keep[D // 4:D // 2] = False
    keep[D // 2 + D // 4:] = False
    shifted = torch.cat([k[:, :1], k[:, :-1]], dim=1)
    return torch.where(keep, k, shifted)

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

    def forward(self, x: Tensor, tokens: Tensor):
        B, T, H, D = x.size(0), x.size(1), self.num_heads, self.head_dim
        q = self.q(x).view(B, T, H, D)
        k = self.k(x).view(B, T, H, D)
        v = self.v(x).view(B, T, H, D)
        q, k = F.rms_norm(q, (D,)), F.rms_norm(k, (D,))
        # one stream of B * T tokens: RoPE positions, the key offset and the mask run along it
        q, k, v = (t.reshape(1, B * T, H, D) for t in (q, k, v))
        q, k = self.rotary(q), self.rotary(k)
        k = key_offset(k)
        y = xrow_attention(q, k, v, tokens, 0.12).reshape(B, T, H * D)
        return self.proj(y)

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
    def __init__(self, dim: int, hdim: int, subspace=False, attn_sub=None):
        super().__init__()
        self.attn = CausalSelfAttention(dim, subspace=subspace if attn_sub is None else attn_sub)
        self.mlp = MLP(dim, hdim, subspace=subspace)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, tokens: Tensor):
        x = x + self.attn(self.norm1(x), tokens)
        x = x + self.mlp(self.norm2(x))
        return x

def _fit_width(count, target):
    """Largest FFN width (a multiple of 4) with count(width) <= target (count is nearly affine)."""
    with torch.device("meta"):
        c1, c2 = count(1000), count(2000)
        b1 = (c2 - c1) // 1000
        hdim = (target - (c1 - 1000 * b1)) // b1 // 4 * 4
        while hdim > 4 and count(hdim) > target:
            hdim -= 4
    assert hdim > 0
    return hdim

def _nparams(m):
    return sum(q.numel() for q in m.parameters())

def _stage_blocks(dim, subspace, nb=BLOCKS, adj=0):
    """nb blocks in one stage's baseline budget plus adj parameters; with subspace the last block
    writes into span(U)."""
    flags = [subspace and b == nb - 1 for b in range(nb)]
    with torch.device("meta"):
        target = _nparams(Block(dim, FFN_HIDDEN, subspace=subspace)) + adj
    hdim = _fit_width(lambda h: sum(_nparams(Block(dim, h, subspace=f)) for f in flags), target)
    return nn.Sequential(*[Block(dim, hdim, subspace=f) for f in flags])

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int, reference=False):
        super().__init__()
        self.embed = SubspaceEmbedding(vocab_size)
        L = num_layers
        if reference:
            # the model the parameter cap is fitted on: two blocks per stage, the last block of
            # each stage but the last writing into span(U)
            self.blocks = nn.ModuleList([_stage_blocks(model_dim, subspace=i < L - 1)
                                         for i in range(L)])
        else:
            # stages 0..6: [A full; B with attention into span(U), MLP full], refit to the
            # reference's stage budget; the last stage: LAST_BLOCKS full blocks in its budget,
            # less the d x d map of the head's rows
            with torch.device("meta"):
                target = _nparams(_stage_blocks(model_dim, subspace=True))
            hdim = _fit_width(lambda h: (BLOCKS - 1) * _nparams(Block(model_dim, h))
                              + _nparams(Block(model_dim, h, attn_sub=True)), target)
            print(f"CUT=attn BLOCKS={BLOCKS}: FFN width of stages 0..{L - 2} refit to {hdim}")
            self.blocks = nn.ModuleList(
                [nn.Sequential(*[Block(model_dim, hdim) for _ in range(BLOCKS - 1)],
                               Block(model_dim, hdim, attn_sub=True))
                 for _ in range(L - 1)]
                + [_stage_blocks(model_dim, subspace=False, nb=LAST_BLOCKS, adj=-model_dim ** 2)])
            self.head_in = nn.Linear(model_dim, model_dim, bias=False)
        self.proj = Linear(model_dim, vocab_size)  # stock full V x d head
        # stage-local tables (held here so the official parameter count sees them), the fixed-code
        # gains, the senders' corrections
        self.anchor_outs = nn.ModuleList([nn.Embedding(vocab_size, ANCHOR_OUT) for _ in range(L)])
        self.anchor_poss = nn.ModuleList([nn.Embedding(1024, POS_OUT) for _ in range(L)])
        self.fix_gainss = nn.ParameterList([nn.Parameter(torch.empty(model_dim)) for _ in range(L)])
        self.enc_mlps = nn.ModuleList([EncMLP(model_dim, ENC_MLP, SSN_K) for _ in range(L - 1)])
        self.norm2 = RMSNorm(model_dim)

# Refit FFN_HIDDEN so that the reference model has PARAM_CAP parameters (PARAM_CAP=0 keeps it: CPU
# checks).
PARAM_CAP = int(os.environ.get("PARAM_CAP", 203_828_352))
if PARAM_CAP:
    def _model_params(h):
        global FFN_HIDDEN
        FFN_HIDDEN = h
        with torch.device("meta"):
            return _nparams(GPT(VOCAB_SIZE, NUM_LAYERS, MODEL_DIM, reference=True))
    _h1, _h2 = 8000, 16000   # parameters are affine in the FFN width
    _t1, _t2 = _model_params(_h1), _model_params(_h2)
    FFN_HIDDEN = (_h1 + (PARAM_CAP - _t1) * (_h2 - _h1) // (_t2 - _t1)) // 4 * 4
    while FFN_HIDDEN > 4 and _model_params(FFN_HIDDEN) > PARAM_CAP:
        FFN_HIDDEN -= 4
    assert FFN_HIDDEN > 0 and _model_params(FFN_HIDDEN) <= PARAM_CAP
    print(f"PARAM_CAP={PARAM_CAP:,}: FFN width {FFN_HIDDEN} "
          f"({_model_params(FFN_HIDDEN):,} parameters)")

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
    """-> [mbs, 1024, SSN_K + 1] bf16: the k coordinates of x around the fixed embedding, and the token ids
    bitcast into the last slot. The coordinates carry the gradient.
    pack never sends the id slot (each stage reads its ids from its own loader); it only keeps the shape."""
    fixed = F.embedding(tokens, ssn["fixed"]).type_as(x)
    coords = ((x - fixed) @ ssn["U"].type_as(x)).to(torch.bfloat16)
    id_slot = tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)
    return torch.cat([coords, id_slot], dim=-1)

@torch.compiler.disable
def decode(x: Tensor, ids: Tensor):
    """[mbs, 1024, SSN_K + 1] off the wire, and the microbatch's ids from this rank's loader
    -> (activations, token ids)."""
    # a fresh tensor: the attention mask cache keys on its identity
    tokens = ids.to(torch.int32, copy=True).reshape(x.shape[:-1]).clamp_(0, VOCAB_SIZE - 1)
    # contiguous: a strided GEMM input picks a different cuBLAS path (different bf16 bits)
    coords = x[..., :SSN_K].contiguous().to(COMPUTE_DTYPE)   # a no-op in bf16
    fixed = F.embedding(tokens, ssn["fixed"]).type_as(coords)
    return coords @ ssn["U"].type_as(coords).T + fixed, tokens

# ----- Forward leg: quantiser -----
# Per-token absmax codes, 4 bits, rounded to nearest, two codes per byte.
# The scale is 2^(e/8) with e = round(8 log2 s) an int8 (1/8 octave), sent as one coded byte.
# Rounding it up or down clips the top coordinate by at most 4.4%.
# 2^(e/8) is exact in bf16 to 2^-9, so both ends quantise against the same bf16 value.
def _quantise(c: Tensor, bits: int):
    qmax = 2 ** (bits - 1) - 1
    scale = c.abs().amax(dim=1, keepdim=True) / qmax
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    scale = torch.exp2(torch.round(8 * torch.log2(scale)).clamp_(-128, 127) / 8)
    scale = scale.to(torch.bfloat16).float()
    q = torch.round(c / scale).clamp_(-qmax, qmax)
    return _pack_u(q + 2 ** (bits - 1), bits), scale.reshape(-1)

def _pack_u(u: Tensor, bits: int) -> Tensor:
    """Unsigned 4-bit codes [n, k] -> bytes, two codes per byte."""
    assert bits == 4
    u = u.to(torch.uint8)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).reshape(-1)

def _unpack_u(codes: Tensor, bits: int, n: int, k: int) -> Tensor:
    """Inverse of _pack_u: bytes -> unsigned codes [n, k] (int64)."""
    assert bits == 4
    b = codes.reshape(n, k // 2)
    return torch.stack([(b & 15), (b >> 4)], dim=-1).reshape(n, k).long()

def _s8_code(sc: Tensor) -> Tensor:
    """bf16 scale bytes [2n], each bf16(2^(e/8)) -> e + 128, uint8 [n]."""
    v = sc.view(torch.bfloat16).float()
    v = torch.nan_to_num(v, nan=1.0, posinf=2.0 ** 16, neginf=1.0).clamp_min(2.0 ** -17)
    return (torch.round(8 * torch.log2(v)).clamp(-128, 127) + 128).to(torch.uint8)

def _s8_bytes(e8: Tensor) -> Tensor:
    """e + 128, uint8 [n] -> the bf16 scale bytes [2n] the sender quantised against."""
    return torch.exp2((e8.float() - 128) / 8).to(torch.bfloat16).view(torch.uint8)

# ----- Lossless Huffman coding of each message -----
# Forward leg here; the gradient leg has its own frame ("Gradient leg" below), built from the same kernels.
# Two streams, each with its own table built from the message's histogram and shipped with it:
#   - the 4-bit codes (after prediction, below), 16 symbols;
#   - the 8-bit scale codes, 256 symbols.
# Streams are cut into chunks of ENT_CHUNK symbols. The chunks' bit lengths travel in the header,
# so the receiver decodes every chunk in parallel.
# Layout: [code lengths, one byte per symbol][chunk lengths in bits, int16][predictor matrices]
#         [pad to 4 bytes][data].
# Canonical codes, bit-reversed, LSB first, at most _ENT_LMAX = 12 bits.
# One host sync per pack, none per unpack.
_ENT_LMAX = 12
ENT_CHUNK = 1024
ENTROPY_VERIFY = int(os.environ.get("ENTROPY_VERIFY", 0))   # every n-th message: decode at once and compare
_ent_verify = {"n": 0, "checked": 0, "bad": 0}

# Host work reused across messages (the coder's main cost besides the kernels):
#   - Huffman code lengths: rebuilt every ENT_REUSE messages, or sooner if a symbol present has no code;
#   - the forward predictor's least-squares fit: redone every FP_REFIT messages.
# Both travel in every frame, so any lengths and any predictor decode exactly; reuse only sets the bytes.
ENT_REUSE = 8
FP_REFIT = 8
_reuse = {}

def _reuse_lengths(key, hists: list) -> list:
    """Huffman lengths for each stream's histogram: the last ones under `key` while still valid and
    used fewer than ENT_REUSE times, else rebuilt."""
    st = _reuse.get(key)
    if (st is not None and st["n"] < ENT_REUSE and len(st["Ls"]) == len(hists)
            and all(l > 0 or h == 0 for L, hs in zip(st["Ls"], hists) for h, l in zip(hs, L))):
        st["n"] += 1
        return st["Ls"]
    Ls = [_huff_lengths(h) for h in hists]
    _reuse[key] = {"Ls": Ls, "n": 1}
    return Ls

def _refit_due(key) -> bool:
    """True on every FP_REFIT-th message under `key`, the first included."""
    c = _reuse.get(("fp",) + key, 0)
    _reuse[("fp",) + key] = c + 1
    return c % FP_REFIT == 0

def _huff_lengths(counts: list) -> list:
    """Huffman code lengths for a histogram (0 for absent symbols), limited to _ENT_LMAX bits by
    halving the counts."""
    A = len(counts)
    c = list(counts)
    while True:
        live = sorted((v, i) for i, v in enumerate(c) if v > 0)
        L = [0] * A
        if len(live) <= 1:
            for _, i in live:
                L[i] = 1
            return L
        m = len(live)
        w = [v for v, _ in live] + [0] * (m - 1)
        parent = [0] * (2 * m - 1)
        # two queues: leaves in order, internal nodes in creation order
        a, b = 0, m
        for t in range(m, 2 * m - 1):
            pick = []
            for _ in range(2):
                if a < m and (b >= t or w[a] <= w[b]):
                    pick.append(a); a += 1
                else:
                    pick.append(b); b += 1
            w[t] = w[pick[0]] + w[pick[1]]
            parent[pick[0]] = parent[pick[1]] = t
        depth = [0] * (2 * m - 1)
        for t in range(2 * m - 3, -1, -1):
            depth[t] = depth[parent[t]] + 1
        for j, (_, i) in enumerate(live):
            L[i] = depth[j]
        if max(L) <= _ENT_LMAX:
            return L
        c = [(v + 1) // 2 for v in c]

_ent2_cache = {}

def _ent2_rev(dev) -> Tensor:
    key = ("rev", str(dev))
    if key not in _ent2_cache:
        t = torch.arange(1 << _ENT_LMAX)
        r = torch.zeros_like(t)
        for b in range(_ENT_LMAX):
            r |= ((t >> b) & 1) << (_ENT_LMAX - 1 - b)
        _ent2_cache[key] = r.to(dev)
    return _ent2_cache[key]

# ----- Forward leg: lossless prediction along the sequence -----
# The quantiser is unchanged (the receiver's values are bit-identical without it);
# only the symbols given to the Huffman coder change.
# Dyadic levels j = 1..FWD_PRED:
#   - a position t with t mod 2^j = 2^(j-1) is predicted from the decoded codes of all k coordinates
#     of its neighbours t - 2^(j-1) and t + 2^(j-1);
#   - positions that are multiples of 2^FWD_PRED are sent plain.
#   z = round(64 q_nb s_nb / s_t), clamped to int16
#   P = (z W_j + 2^15) >> 16
#   symbol = (u - P) mod 2^bits
# W_j is an int16 [2k, k] matrix, a least-squares fit by the sender (redone every FP_REFIT messages).
# It travels in every frame (FWD_PRED x 4 k^2 bytes, billed).
# z and W are integers, so the float64 product is exact on every device and both ends get the same P.
# The receiver decodes level FWD_PRED first and level 1 last.
# Any W decodes losslessly; the fit only sets the bytes.
FWD_PRED = 3
PRED_SEQ = 1024          # sequence length: messages whose token count is not a multiple go plain
_fp_cache = {}

def _fp_on(n: int) -> bool:
    return n % PRED_SEQ == 0

def _fp_idx(j: int, dev):
    """Level j: predicted positions, left and right neighbours (right clamped), right valid."""
    key = (j, str(dev))
    if key not in _fp_cache:
        T, h = PRED_SEQ, 1 << (j - 1)
        idx = torch.arange(h, T, 2 * h, device=dev)
        _fp_cache[key] = (idx, idx - h, (idx + h).clamp_max(T - 1), ((idx + h) < T).view(1, -1, 1))
    return _fp_cache[key]

def _fp_feats(q: Tensor, sv: Tensor, j: int) -> Tensor:
    """q [B, T, k] fp32 integer-valued codes, sv [B, T, 1] fp32 scales -> z [B, T / 2^j, 2k] fp32,
    integer-valued. Elementwise IEEE operations only (one division, one product, a power-of-two
    scaling, a rounding), so every device gets the same z."""
    idx, il, ir, okr = _fp_idx(j, q.device)
    st = sv[:, idx]
    def z(nb):
        rho = torch.nan_to_num(sv[:, nb] / st, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.round((q[:, nb] * rho) * 64.0).clamp(-32767.0, 32767.0)
    return torch.cat([z(il), torch.where(okr, z(ir), torch.zeros((), device=q.device))], dim=-1)

def _fp_pred(z: Tensor, W: Tensor) -> Tensor:
    """P [.., k] int64 = (z W + 2^15) >> 16: integers below 2^53 in float64, exact in any order."""
    return ((z.double() @ W.double()).long() + 32768) >> 16

def _fp_split(u: Tensor, sc: Tensor, n: int, k: int):
    B = n // PRED_SEQ
    sv = torch.nan_to_num(sc.view(torch.bfloat16).float(), nan=0.0, posinf=0.0, neginf=0.0)
    return u.view(B, PRED_SEQ, k), sv.view(B, PRED_SEQ, 1)

def _fp_fit(u: Tensor, sc: Tensor, n: int, k: int, bits: int) -> Tensor:
    """The sender's fit (eager, never inside a CUDA graph): W int16 [FWD_PRED, 2k, k] with
    q ~ (z / 64) (W / 1024)."""
    uu, sv = _fp_split(u, sc, n, k)
    q = (uu - (1 << (bits - 1))).float()
    Ws = []
    for j in range(1, FWD_PRED + 1):
        z = _fp_feats(q, sv, j).double().reshape(-1, 2 * k)
        y = q[:, _fp_idx(j, q.device)[0]].double().reshape(-1, k)
        G = z.T @ z
        eye = torch.eye(2 * k, dtype=G.dtype, device=G.device)
        G = G + (1e-6 * G.diagonal().mean() + 1e-12) * eye
        W = torch.linalg.solve_ex(G, z.T @ y, check_errors=False)[0] * (64.0 * 1024.0)
        W = torch.nan_to_num(torch.round(W), nan=0.0, posinf=0.0, neginf=0.0)
        Ws.append(W.clamp(-32767, 32767))
    return torch.stack(Ws).to(torch.int16)

def _fp_fwd(u: Tensor, sc: Tensor, W: Tensor, n: int, k: int, bits: int) -> Tensor:
    """Sender: unsigned codes u [n, k] -> the symbols to code (residuals at predicted positions)."""
    uu, sv = _fp_split(u, sc, n, k)
    q = (uu - (1 << (bits - 1))).float()
    out = uu.clone()
    for j in range(1, FWD_PRED + 1):
        idx = _fp_idx(j, u.device)[0]
        out[:, idx] = (uu[:, idx] - _fp_pred(_fp_feats(q, sv, j), W[j - 1])) & ((1 << bits) - 1)
    return out.view(n, k)

def _fp_inv(r: Tensor, sc: Tensor, W: Tensor, n: int, k: int, bits: int) -> Tensor:
    """Receiver: decoded symbols -> unsigned codes, level FWD_PRED first (its neighbours are
    plain), level 1 last."""
    rr, sv = _fp_split(r, sc, n, k)
    uu = rr.clone()
    for j in range(FWD_PRED, 0, -1):
        idx = _fp_idx(j, r.device)[0]
        q = (uu - (1 << (bits - 1))).float()
        uu[:, idx] = (uu[:, idx] + _fp_pred(_fp_feats(q, sv, j), W[j - 1])) & ((1 << bits) - 1)
    return uu.view(n, k)

def _ent2_layout(n: int, k: int, bits: int, dev) -> dict:
    """The forward frame's layout: streams [codes, scale codes], their alphabets (A), symbol counts (N),
    chunk counts (nch), offsets, and the header length."""
    key = (n, k, bits, str(dev))
    if key not in _ent2_cache:
        A, N = [1 << bits, 256], [n * k, n]
        nch = [-(-x // ENT_CHUNK) for x in N]
        S, tA, NC = len(A), sum(A), sum(nch)
        npred = FWD_PRED * 4 * k * k if _fp_on(n) else 0   # the predictor matrices, after the chunk lengths
        hdr = tA + 2 * NC + npred
        _ent2_cache[key] = dict(
            A=A, N=N, nch=nch, npred=npred, S=S, tA=tA, NC=NC,
            base=[sum(A[:j]) for j in range(S)],
            cbase=[sum(nch[:j]) * ENT_CHUNK for j in range(S)], hdr4=-(-hdr // 4) * 4,
            # stream j, symbol i -> row j of the [S, 256] length table
            lidx=torch.cat([torch.arange(a) + 256 * j for j, a in enumerate(A)]).to(dev),
            toff=(torch.arange(S, dtype=torch.int32) << _ENT_LMAX).repeat_interleave(
                torch.tensor(nch)).to(dev))
    return _ent2_cache[key]

def _ent2_canon(L: Tensor, tables: bool):
    """Code lengths [S, 256] int64 (0: absent) -> encode entries rcode | L << 16 [S, 256] int32;
    with tables also the decode tables sym | len << 16 [S, 2^12] int32 and a validity flag
    (Kraft, length limit, a live symbol)."""
    S, dev, M = L.size(0), L.device, _ENT_LMAX
    i = torch.arange(256, device=dev)
    Lc = L.clamp(0, M + 1)
    order = torch.where(Lc > 0, Lc * 256 + i, (M + 2) * 256 + i).argsort(dim=1)
    Ls = Lc.gather(1, order)
    w = torch.where((Ls > 0) & (Ls <= M),
                    torch.bitwise_left_shift(torch.ones_like(Ls), (M - Ls).clamp(min=0)), 0)
    start = torch.cumsum(w, 1) - w
    rev = _ent2_rev(dev)
    enc_s = torch.where(Ls > 0, rev[start.clamp(max=(1 << M) - 1)] | (Ls << 16), 0)
    enc = torch.empty_like(enc_s).scatter_(1, order, enc_s).to(torch.int32)
    if not tables:
        return enc
    idx = torch.searchsorted(start, rev.expand(S, -1).contiguous(), right=True)
    idx = idx.sub_(1).clamp_(min=0)
    table = (order.gather(1, idx) | (Ls.gather(1, idx).clamp(1, M) << 16)).to(torch.int32)
    ok = (L <= M).all() & (w.sum(1) <= (1 << M)).all() & (L > 0).any(1).all()
    return enc, table, ok

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None

if triton is not None:
    @triton.jit
    def _huff_bits_kernel(sym, lut, cb, C: tl.constexpr):
        c = tl.program_id(0)
        e = tl.load(lut + tl.load(sym + c * C + tl.arange(0, C)))
        tl.store(cb + c, tl.sum(e >> 16, axis=0))

    @triton.jit
    def _huff_enc_kernel(sym, lut, cstart, out, C: tl.constexpr):
        c = tl.program_id(0)
        e = tl.load(lut + tl.load(sym + c * C + tl.arange(0, C)))
        ln = e >> 16
        pos = tl.load(cstart + c) + tl.cumsum(ln, axis=0) - ln
        v = (e & 0xFFFF).to(tl.int64) << (pos & 31).to(tl.int64)
        lo = v & 0xFFFFFFFF
        lo = tl.where(lo >= 0x80000000, lo - 0x100000000, lo).to(tl.int32)
        hi = (v >> 32).to(tl.int32)
        wd = pos >> 5
        live = ln > 0
        tl.atomic_or(out + wd, lo, mask=live & (lo != 0))
        tl.atomic_or(out + wd + 1, hi, mask=live & (hi != 0))

    @triton.jit
    def _huff_dec2_kernel(data, starts, toff, table, out, nch, nbytes, C,
                          BLOCK: tl.constexpr, LMASK: tl.constexpr):
        ch = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = ch < nch
        pos = tl.load(starts + ch, mask=m, other=0)
        tb = tl.load(toff + ch, mask=m, other=0)
        for i in range(0, C):
            b = tl.maximum(tl.minimum(pos >> 3, nbytes - 3), 0)
            w = (tl.load(data + b, mask=m, other=0).to(tl.int32)
                 | (tl.load(data + b + 1, mask=m, other=0).to(tl.int32) << 8)
                 | (tl.load(data + b + 2, mask=m, other=0).to(tl.int32) << 16))
            e = tl.load(table + tb + ((w >> (pos & 7)) & LMASK), mask=m, other=0)
            tl.store(out + ch * C + i, e & 0xFFFF, mask=m)
            pos += e >> 16
_ent2_triton = {"bits": None, "enc": None, "dec": None}
ENT_DEC_BLOCK, ENT_DEC_WARPS = 32, 1

def _huff_bits_torch(sym: Tensor, lut: Tensor) -> Tensor:
    return (lut[sym.long()] >> 16).view(-1, ENT_CHUNK).sum(1, dtype=torch.int32)

def _huff_enc_torch(sym: Tensor, lut: Tensor, cstart: Tensor, out: Tensor):
    """Reference encoder: ORs every code into out (uint8, little-endian, zeros on entry) at its
    bit position."""
    e = lut[sym.long()].long()
    l2 = (e >> 16).view(-1, ENT_CHUNK)
    pos = (cstart.long().unsqueeze(1) + torch.cumsum(l2, 1) - l2).reshape(-1)
    v, at = (e & 0xFFFF) << (pos & 7), (pos >> 3).clamp(max=out.numel())
    acc = torch.zeros(out.numel() + 3, dtype=torch.int64, device=out.device)
    # bit fields never overlap, so the sums are ORs (padding symbols add zeros)
    for sh in range(3):
        acc.scatter_add_(0, at + sh, (v >> (8 * sh)) & 255)
    out.copy_(acc[:out.numel()].to(torch.uint8))

def _huff_dec2_torch(data: Tensor, starts: Tensor, toff: Tensor, table: Tensor) -> Tensor:
    C, d = ENT_CHUNK, data.to(torch.int64)
    pos, tb = starts.to(torch.int64), toff.to(torch.int64)
    out = torch.empty(starts.numel(), C, dtype=torch.int32, device=data.device)
    hi = d.numel() - 3
    for i in range(C):
        b = (pos >> 3).clamp(0, hi)
        w = (d[b] | (d[b + 1] << 8) | (d[b + 2] << 16)) >> (pos & 7)
        e = table[tb + (w & ((1 << _ENT_LMAX) - 1))].long()
        out[:, i] = e & 0xFFFF
        pos += e >> 16
    return out.reshape(-1)

def _ent2_triton_ok(name: str, fast, ref) -> bool:
    """First use of a Triton kernel: run it and the reference, keep it only if they agree."""
    if _ent2_triton[name] is None:
        try:
            a = fast()
            _ent2_triton[name] = bool(torch.equal(a, ref()))
            verdict = "matches" if _ent2_triton[name] else "DIFFERS from"
            print(f"ENTROPY_FAST triton {name} {verdict} the reference", flush=True)
        except Exception as ex:
            print(f"ENTROPY_FAST triton {name} unavailable "
                  f"({type(ex).__name__}: {ex}); using torch", flush=True)
            _ent2_triton[name] = False
    return _ent2_triton[name]

def _ent_pack2(codes: Tensor, sc: Tensor, n: int, k: int, bits: int, buf: Tensor) -> int:
    """Eager pack: writes the coded body into buf (uint8, zeros) and returns its length in bytes."""
    dev, C = codes.device, ENT_CHUNK
    y = _ent2_layout(n, k, bits, dev)
    A, tA, NC, base, cb0 = y["A"], y["tA"], y["NC"], y["base"], y["cbase"]
    sym = torch.full((NC * C,), tA, dtype=torch.int32, device=dev)
    u = _unpack_u(codes, bits, n, k)
    if y["npred"]:
        fk = ("e", n, k, bits, str(dev))
        if _refit_due(fk) or ("W",) + fk not in _reuse:
            _reuse[("W",) + fk] = _fp_fit(u, sc, n, k, bits)
        Wp = _reuse[("W",) + fk]
        u = _fp_fwd(u, sc, Wp, n, k, bits)
    sym[:n * k] = u.reshape(-1)
    sym[cb0[1]:cb0[1] + n] = _s8_code(sc).to(torch.int32) + base[1]
    # the one host sync
    hist = torch.bincount(sym, minlength=tA + 1)[:tA].tolist()
    Ls = _reuse_lengths(("f", n, k, bits), [hist[b:b + a] for a, b in zip(A, base)])
    nbits = sum(h * l for h, l in zip(hist, sum(Ls, [])))
    Lm = torch.tensor([L + [0] * (256 - len(L)) for L in Ls], dtype=torch.int64)
    Lm = Lm.to(dev, non_blocking=True)
    lut = torch.cat([_ent2_canon(Lm, False).view(-1)[y["lidx"]],
                     torch.zeros(1, dtype=torch.int32, device=dev)])
    use = sym.is_cuda and triton is not None and _ent2_triton["enc"] is not False
    def bits_fast():
        cb = torch.empty(NC, dtype=torch.int32, device=dev)
        _huff_bits_kernel[(NC,)](sym, lut, cb, C=C)
        return cb
    # first use: both encoder kernels must work, or neither is used
    if use and _ent2_triton["bits"] is None:
        use = _ent2_triton_ok("bits", bits_fast, lambda: _huff_bits_torch(sym, lut))
        if not use:
            _ent2_triton["enc"] = False
    cb = bits_fast() if use else _huff_bits_torch(sym, lut)
    cstart = torch.cumsum(cb, 0, dtype=torch.int32) - cb
    h4, nb = y["hdr4"], -(-nbits // 8)
    nw = -(-nbits // 32)
    assert h4 + 4 * nw <= buf.numel(), "coded message longer than the payload buffer"
    buf[:tA] = Lm.view(-1)[y["lidx"]].to(torch.uint8)
    buf[tA:tA + 2 * NC] = cb.to(torch.int16).view(torch.uint8)
    if y["npred"]:
        o = tA + 2 * NC
        buf[o:o + y["npred"]] = Wp.reshape(-1).view(torch.uint8)
    region = buf[h4:h4 + 4 * nw]
    if use and _ent2_triton["enc"] is None:
        def fast():
            w = torch.zeros(nw, dtype=torch.int32, device=dev)
            _huff_enc_kernel[(NC,)](sym, lut, cstart, w, C=C)
            return w.view(torch.uint8)
        def ref():
            w = torch.zeros(4 * nw, dtype=torch.uint8, device=dev)
            _huff_enc_torch(sym, lut, cstart, w)
            return w
        use = _ent2_triton_ok("enc", fast, ref)
    if use:
        _huff_enc_kernel[(NC,)](sym, lut, cstart, region.view(torch.int32), C=C)
    else:
        _huff_enc_torch(sym, lut, cstart, region)
    return h4 + nb

def _ent_unpack2(raw: Tensor, n: int, k: int, bits: int):
    """Coded body -> (unsigned codes [n, k] int32, bf16 scale bytes [2n]). No host sync.
    Zeros if the tables are invalid: torch's shape inference runs the stage once on a receive buffer
    no sender wrote."""
    dev, C = raw.device, ENT_CHUNK
    y = _ent2_layout(n, k, bits, dev)
    S, tA, NC, h4, cb0 = y["S"], y["tA"], y["NC"], y["hdr4"], y["cbase"]
    Lm = torch.zeros(S * 256, dtype=torch.int64, device=dev)
    Lm[y["lidx"]] = raw[:tA].long()
    _, table, ok = _ent2_canon(Lm.view(S, 256), True)
    cb = raw[tA:tA + 2 * NC].view(torch.int16).to(torch.int32)
    ok = ok & (cb >= 0).all() & (cb.sum() <= 8 * (raw.numel() - h4))
    starts = torch.cumsum(cb, 0, dtype=torch.int32) - cb
    data, table = raw[h4:], table.view(-1)
    use = data.is_cuda and triton is not None and _ent2_triton["dec"] is not False
    def fast():
        out = torch.empty(NC * C, dtype=torch.int32, device=dev)
        _huff_dec2_kernel[(-(-NC // ENT_DEC_BLOCK),)](
            data, starts, y["toff"], table, out, NC, data.numel(), C,
            BLOCK=ENT_DEC_BLOCK, LMASK=(1 << _ENT_LMAX) - 1, num_warps=ENT_DEC_WARPS)
        return out
    if use and _ent2_triton["dec"] is None:
        use = _ent2_triton_ok("dec", fast, lambda: _huff_dec2_torch(data, starts, y["toff"], table))
    out = fast() if use else _huff_dec2_torch(data, starts, y["toff"], table)
    z = torch.zeros((), dtype=out.dtype, device=dev)
    u = torch.where(ok, out[:n * k], z).view(n, k)
    e8 = torch.where(ok, out[cb0[1]:cb0[1] + n], z).to(torch.uint8)
    sc = torch.where(ok, _s8_bytes(e8), torch.zeros((), dtype=torch.uint8, device=dev))
    if y["npred"]:   # the symbols are residuals at the predicted positions (invalid frame: zeros)
        o = tA + 2 * NC
        Wp = raw[o:o + y["npred"]].clone().view(torch.int16).view(FWD_PRED, 2 * k, k)
        Wp = torch.where(ok, Wp, torch.zeros((), dtype=Wp.dtype, device=dev))
        u = _fp_inv(u.long(), sc, Wp, n, k, bits).to(out.dtype)
    return u, sc

# The same coder as CUDA graphs: same kernels and bytes, a few launches per message (the coder is
# bound by kernel launches).
_ent2_graphs = {}

def _ent2_sym(codes, sc, n, k, bits, y, Wp=None):
    """Pack's first half on the GPU: the symbols to code, and the raw header bytes (the predictor)."""
    C, tA, NC, base, cb0 = ENT_CHUNK, y["tA"], y["NC"], y["base"], y["cbase"]
    sym = torch.full((NC * C,), tA, dtype=torch.int32, device=codes.device)
    u = _unpack_u(codes, bits, n, k)
    if y["npred"]:   # Wp was fitted eagerly by the caller
        u = _fp_fwd(u, sc, Wp, n, k, bits)
    sym[:n * k] = u.reshape(-1)
    sym[cb0[1]:cb0[1] + n] = _s8_code(sc).to(torch.int32) + base[1]
    lows = Wp.reshape(-1).view(torch.uint8) if y["npred"] else sc.new_zeros(0)
    return sym, lows

def _ent2_write(sym, Lm, lows, y, buf):
    """Pack's second half on the GPU: tables from the lengths Lm, chunk lengths, header, codes."""
    C, tA, NC, h4 = ENT_CHUNK, y["tA"], y["NC"], y["hdr4"]
    lut = torch.cat([_ent2_canon(Lm, False).view(-1)[y["lidx"]],
                     torch.zeros(1, dtype=torch.int32, device=sym.device)])
    cb = torch.empty(NC, dtype=torch.int32, device=sym.device)
    _huff_bits_kernel[(NC,)](sym, lut, cb, C=C)
    cstart = torch.cumsum(cb, 0, dtype=torch.int32) - cb
    buf.zero_()
    buf[:tA] = Lm.view(-1)[y["lidx"]].to(torch.uint8)
    buf[tA:tA + 2 * NC] = cb.to(torch.int16).view(torch.uint8)
    buf[tA + 2 * NC:tA + 2 * NC + lows.numel()] = lows
    nwm = (buf.numel() - h4) // 4
    _huff_enc_kernel[(NC,)](sym, lut, cstart, buf[h4:h4 + 4 * nwm].view(torch.int32), C=C)

def _ent2_graph_ok(dev) -> bool:
    return (dev.type == "cuda" and triton is not None
            and all(_ent2_triton[k] is True for k in ("bits", "enc", "dec")))

def _ent2_capture(fn):
    """Warm up fn on a side stream, then capture it into a CUDA graph."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g

def _ent_pack2_graph(codes, sc, n, k, bits, nbuf):
    """_ent_pack2 with its GPU halves replayed: (payload, used bytes), or None if unavailable."""
    dev = codes.device
    key = ("pack", n, k, bits, nbuf, codes.numel(), str(dev))
    G = _ent2_graphs.get(key)
    y = _ent2_layout(n, k, bits, dev)
    if G is None:
        try:
            st = dict(codes=codes.clone(), sc=sc.clone(),
                      buf=torch.zeros(nbuf, dtype=torch.uint8, device=dev),
                      # zero lengths: warm-up writes nothing
                      Lm=torch.zeros(y["S"], 256, dtype=torch.int64, device=dev))
            if y["npred"]:
                st["Wp"] = torch.zeros(FWD_PRED, 2 * k, k, dtype=torch.int16, device=dev)
            def a():
                st["sym"], st["lows"] = _ent2_sym(st["codes"], st["sc"], n, k, bits, y, st.get("Wp"))
            def b():
                _ent2_write(st["sym"], st["Lm"], st["lows"], y, st["buf"])
            ga = _ent2_capture(a)
            gb = _ent2_capture(b)
            G = _ent2_graphs[key] = (ga, gb, st)
        except Exception as ex:   # eager stays exact
            print(f"ENT_GRAPH pack capture failed ({type(ex).__name__}: {ex}); eager", flush=True)
            _ent2_graphs[key] = False
            return None
    if G is False:
        return None
    ga, gb, st = G
    st["codes"].copy_(codes); st["sc"].copy_(sc)
    # the predictor's fit runs eagerly (a linear solve) every FP_REFIT messages; the graph reads st["Wp"]
    if y["npred"] and _refit_due(("g", n, k, bits, str(dev))):
        st["Wp"].copy_(_fp_fit(_unpack_u(codes, bits, n, k), sc, n, k, bits))
    ga.replay()
    A, base, tA = y["A"], y["base"], y["tA"]
    # the one host sync
    hist = torch.bincount(st["sym"], minlength=tA + 1)[:tA].tolist()
    Ls = _reuse_lengths(("f", n, k, bits), [hist[b_:b_ + a_] for a_, b_ in zip(A, base)])
    nbits = sum(h * l for h, l in zip(hist, sum(Ls, [])))
    assert y["hdr4"] + 4 * -(-nbits // 32) <= nbuf, "coded message longer than the payload buffer"
    st["Lm"].copy_(torch.tensor([L + [0] * (256 - len(L)) for L in Ls], dtype=torch.int64))
    gb.replay()
    return st["buf"].clone(), y["hdr4"] + -(-nbits // 8)

def _ent2_unpack_out(raw, n, k, bits, shape, dtype):
    """Frame -> the raw message [.., k + 1]: dequantised coordinates and a zero id slot."""
    u, sc = _ent_unpack2(raw, n, k, bits)
    coords = (u.float() - 2 ** (bits - 1)) * sc.view(torch.bfloat16).float().view(n, 1)
    ids = torch.zeros(n, 1, dtype=dtype, device=raw.device)
    return torch.cat([coords.to(dtype), ids], dim=1).view(shape)

def _ent_unpack2_graph(raw, n, k, bits, shape, dtype):
    dev = raw.device
    key = ("unpack", n, k, bits, raw.numel(), tuple(shape), dtype, str(dev))
    G = _ent2_graphs.get(key)
    if G is None:
        try:
            st = dict(raw=raw.clone())
            def f():
                st["out"] = _ent2_unpack_out(st["raw"], n, k, bits, shape, dtype)
            G = _ent2_graphs[key] = (_ent2_capture(f), st)
        except Exception as ex:
            print(f"ENT_GRAPH unpack capture failed ({type(ex).__name__}: {ex}); eager", flush=True)
            _ent2_graphs[key] = False
            return None
    if G is False:
        return None
    g, st = G
    st["raw"].copy_(raw)
    g.replay()
    return st["out"].clone()

# ----- Gradient leg: one step per message -----
# Every gradient coordinate of a message is rounded on ONE step, not a step per token:
# small-gradient tokens land on few codes, which the Huffman code makes cheap.
# Base step = 0.96 x the RMS over tokens of the per-token 3-bit step (absmax / 3),
# which matches a per-token code's error.
# Rounding uses subtractive dither:
#   - the sender sends q = round(c / step + u), the receiver uses (q - u) x step;
#   - u is uniform on [-1/2, 1/2), known to both ends at zero bytes
#     (a hash keyed by the step's fp32 bits, which the frame carries);
#   - unbiased like stochastic rounding, but the error variance is step^2 / 12 instead of step^2 / 6,
#     so the step is sqrt(2) times larger at the same noise power and the codes are cheaper.
# Symbols: q + 127 for |q| <= ESC_AT = 127; larger |q| (rare) send symbol 255 plus q as raw int16.
# Layout: [code lengths, 256 B][chunk lengths in bits, int16][step fp32][escape count int32]
#         [pad to 4 bytes][escapes][data].
# The data follows the escapes: chunk starts shift 16 bits per escape.
GRAD_STEP_C = 0.96
DITHER_C = 2 ** 0.5
ESC_AT = 127
ESC_SYM = 2 * ESC_AT + 1
_dither_base = {}

def _dither(step: Tensor, N: int) -> Tensor:
    """u [N] fp32 in [-1/2, 1/2): murmur3's 32-bit finaliser of (index, the step's fp32 bits).
    Integer arithmetic only, so both ends get the same bits on any device; no host sync (it runs
    inside the coder's CUDA graphs)."""
    key = (N, str(step.device))
    if key not in _dither_base:
        _dither_base[key] = torch.arange(N, dtype=torch.int64, device=step.device) * 0x9E3779B1
    M = 0xFFFFFFFF
    seed = step.float().reshape(1).view(torch.int32).to(torch.int64) & M
    x = (_dither_base[key] + seed * 0x85EBCA77 + 0x165667B1) & M
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & M
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & M
    x = x ^ (x >> 16)
    return (x >> 8).float() * (1.0 / 16777216.0) - 0.5

def _grad_layout(n: int, k: int, dev) -> dict:
    key = ("grad", n, k, str(dev))
    if key not in _ent2_cache:
        N = n * k
        NC = -(-N // ENT_CHUNK)   # chunks
        _ent2_cache[key] = dict(N=N, NC=NC, hdr4=-(-(256 + 2 * NC + 8) // 4) * 4,
                                toff=torch.zeros(NC, dtype=torch.int32, device=dev))
    return _ent2_cache[key]

def _grad_symbols(coords: Tensor, y: dict):
    """Round on one step. Returns symbols, header bytes (step, escape count), escape list (in
    order; zeros after the count), escape count, and q."""
    # torch's shape inference after a validation runs a backward on placeholder buffers whose bytes
    # may be NaN: zero any non-finite value (no effect on real gradients)
    coords = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
    qmax = 2 ** (BWD_BITS - 1) - 1
    step = (coords.abs().amax(dim=1) / qmax).square().mean().sqrt().clamp(1e-30, 1e30) * GRAD_STEP_C
    step = (step * DITHER_C).float()   # the fp32 value the frame carries keys the dither
    u = _dither(step, coords.numel()).view(coords.shape)
    q = torch.floor(coords / step + u + 0.5).clamp_(-32767, 32767)
    q = q.reshape(-1).to(torch.int32)
    esc = q.abs() > ESC_AT
    sym = torch.full((y["NC"] * ENT_CHUNK,), 256, dtype=torch.int32, device=q.device)   # 256: pad
    sym[:y["N"]] = torch.where(esc, ESC_SYM, q + ESC_AT)
    count = esc.sum(dtype=torch.int32)
    order = torch.cumsum(esc, 0, dtype=torch.int32) - 1
    escapes = torch.zeros(y["N"] + 1, dtype=torch.int16, device=q.device)   # slot N: discard
    escapes.scatter_(0, torch.where(esc, order, y["N"]).long(), q.to(torch.int16))
    head = torch.cat([step.float().reshape(1).view(torch.uint8),
                      count.reshape(1).view(torch.uint8)])
    return sym, head, escapes, count, q

def _grad_lengths(sym: Tensor, y: dict, nbuf: int):
    """The one host sync: Huffman code lengths and the used bytes (checked before any write)."""
    hist = torch.bincount(sym, minlength=257)[:256].tolist()
    L = _reuse_lengths(("sh",) + tuple(sym.shape), [hist])[0]
    nbits = sum(h * l for h, l in zip(hist, L))
    used = y["hdr4"] + 2 * hist[ESC_SYM] + -(-nbits // 8)
    assert used + 8 <= nbuf, "coded message longer than the payload buffer"
    return L, used

def _grad_write(sym, Lm, head, escapes, count, y, buf, fast: bool):
    """Write the frame into buf: code lengths Lm [1, 256], chunk lengths, header, escapes, data."""
    NC, h4 = y["NC"], y["hdr4"]
    lut = torch.cat([_ent2_canon(Lm, False).view(-1),
                     torch.zeros(1, dtype=torch.int32, device=sym.device)])
    if fast:
        cb = torch.empty(NC, dtype=torch.int32, device=sym.device)
        _huff_bits_kernel[(NC,)](sym, lut, cb, C=ENT_CHUNK)
    else:
        cb = _huff_bits_torch(sym, lut)
    cstart = torch.cumsum(cb, 0, dtype=torch.int32) - cb + 16 * count
    buf.zero_()
    buf[:256] = Lm.view(-1).to(torch.uint8)
    buf[256:256 + 2 * NC] = cb.to(torch.int16).view(torch.uint8)
    buf[256 + 2 * NC:256 + 2 * NC + 8] = head
    body = buf[h4:h4 + 4 * ((buf.numel() - h4) // 4)]
    if fast:
        _huff_enc_kernel[(NC,)](sym, lut, cstart, body.view(torch.int32), C=ENT_CHUNK)
    else:
        _huff_enc_torch(sym, lut, cstart, body)
    m = min(y["N"], body.numel() // 2)
    body[:2 * m].bitwise_or_(escapes[:m].view(torch.uint8))   # the escapes, before the data

def _grad_kernels_ok(sym: Tensor, lut: Tensor, y: dict) -> bool:
    """First use on this rank: run both Triton encoder kernels against the torch reference."""
    dev, NC = sym.device, y["NC"]
    if not (sym.is_cuda and triton is not None and _ent2_triton["enc"] is not False):
        return False
    if _ent2_triton["bits"] is None:
        def bits_fast():
            cb = torch.empty(NC, dtype=torch.int32, device=dev)
            _huff_bits_kernel[(NC,)](sym, lut, cb, C=ENT_CHUNK)
            return cb
        if not _ent2_triton_ok("bits", bits_fast, lambda: _huff_bits_torch(sym, lut)):
            _ent2_triton["enc"] = False
            return False
    if _ent2_triton["enc"] is None:
        cb = _huff_bits_torch(sym, lut)
        cstart = torch.cumsum(cb, 0, dtype=torch.int32) - cb
        nw = -(-int(cb.sum()) // 32)
        def enc_fast():
            w = torch.zeros(nw + 1, dtype=torch.int32, device=dev)
            _huff_enc_kernel[(NC,)](sym, lut, cstart, w, C=ENT_CHUNK)
            return w.view(torch.uint8)[:4 * nw]
        def enc_ref():
            w = torch.zeros(4 * nw, dtype=torch.uint8, device=dev)
            _huff_enc_torch(sym, lut, cstart, w)
            return w
        return _ent2_triton_ok("enc", enc_fast, enc_ref)
    return True

def _grad_pack_graph(coords: Tensor, y: dict, nbuf: int):
    """_grad_pack's GPU work as two CUDA graphs around the host sync: (payload, used, q) or None."""
    dev = coords.device
    key = ("gradpack", tuple(coords.shape), nbuf, str(dev))
    G = _ent2_graphs.get(key)
    if G is None:
        try:
            st = dict(coords=coords.clone(), buf=torch.zeros(nbuf, dtype=torch.uint8, device=dev),
                      Lm=torch.zeros(1, 256, dtype=torch.int64, device=dev))
            def a():
                st["sym"], st["head"], st["escapes"], st["count"], st["q"] = _grad_symbols(
                    st["coords"], y)
            def b():
                _grad_write(st["sym"], st["Lm"], st["head"], st["escapes"], st["count"], y,
                            st["buf"], fast=True)
            G = _ent2_graphs[key] = (_ent2_capture(a), _ent2_capture(b), st)
        except Exception as ex:   # eager stays exact
            print(f"ENT_GRAPH pack capture failed ({type(ex).__name__}: {ex}); eager", flush=True)
            _ent2_graphs[key] = False
            return None
    if G is False:
        return None
    ga, gb, st = G
    st["coords"].copy_(coords)
    ga.replay()
    L, used = _grad_lengths(st["sym"], y, nbuf)
    st["Lm"].copy_(torch.tensor([L], dtype=torch.int64))
    gb.replay()
    return st["buf"].clone(), used, st["q"]

def _grad_pack(t: Tensor, coords: Tensor) -> tuple[Tensor, int]:
    n, k = coords.shape
    dev, nbuf = coords.device, t.numel() * t.element_size()
    y = _grad_layout(n, k, dev)
    r = _grad_pack_graph(coords, y, nbuf) if _ent2_graph_ok(dev) else None
    if r is not None:
        buf, used, q = r
    else:
        sym, head, escapes, count, q = _grad_symbols(coords, y)
        L, used = _grad_lengths(sym, y, nbuf)
        Lm = torch.tensor([L], dtype=torch.int64).to(dev)
        lut = torch.cat([_ent2_canon(Lm, False).view(-1),
                         torch.zeros(1, dtype=torch.int32, device=dev)])
        buf = torch.zeros(nbuf, dtype=torch.uint8, device=dev)
        _grad_write(sym, Lm, head, escapes, count, y, buf, fast=_grad_kernels_ok(sym, lut, y))
    if ENTROPY_VERIFY:
        _ent_verify["n"] += 1
        if _ent_verify["n"] % ENTROPY_VERIFY == 0:
            vb = torch.zeros_like(buf)
            vb[:used] = buf[:used]
            q2, _, ok = _grad_decode(vb, n, k)
            ok = bool(ok) and torch.equal(q2, q)
            _ent_verify["checked"] += 1
            _ent_verify["bad"] += 0 if ok else 1
            if not ok or _ent_verify["checked"] % 100 == 0:
                print(f"ENTROPY_VERIFY checked:{_ent_verify['checked']} "
                      f"mismatches:{_ent_verify['bad']}" + ("" if ok else " (this one: bwd)"),
                      flush=True)
    return buf.view(t.dtype).view(t.shape), used

def _grad_decode(raw: Tensor, n: int, k: int):
    """Frame -> (q int32 [n * k], step [1], ok). q and step are zero if the frame is invalid
    (torch's shape inference runs a stage once on a buffer no sender wrote). No host sync."""
    dev = raw.device
    y = _grad_layout(n, k, dev)
    N, NC, h4 = y["N"], y["NC"], y["hdr4"]
    _, table, ok = _ent2_canon(raw[:256].long().view(1, 256), True)
    table = table.view(-1)
    cb = raw[256:256 + 2 * NC].clone().view(torch.int16).to(torch.int32)
    head = raw[256 + 2 * NC:256 + 2 * NC + 8].clone()
    step, count = head[:4].view(torch.float32), head[4:].view(torch.int32)
    data = raw[h4:]
    ok = (ok & (cb >= 0).all() & (count >= 0).all()
          & (cb.sum() + 16 * count.sum() <= 8 * data.numel()))
    starts = torch.cumsum(cb, 0, dtype=torch.int32) - cb + 16 * count
    fast = data.is_cuda and triton is not None and _ent2_triton["dec"] is not False
    def dec_fast():
        out = torch.empty(NC * ENT_CHUNK, dtype=torch.int32, device=dev)
        _huff_dec2_kernel[(-(-NC // ENT_DEC_BLOCK),)](
            data, starts, y["toff"], table, out, NC, data.numel(), ENT_CHUNK,
            BLOCK=ENT_DEC_BLOCK, LMASK=(1 << _ENT_LMAX) - 1, num_warps=ENT_DEC_WARPS)
        return out
    def dec_ref():
        return _huff_dec2_torch(data, starts, y["toff"], table)
    if fast and _ent2_triton["dec"] is None:
        fast = _ent2_triton_ok("dec", dec_fast, dec_ref)
    sym = (dec_fast() if fast else dec_ref())[:N]
    esc = sym == ESC_SYM
    escapes = data[:data.numel() // 2 * 2].view(torch.int16)
    order = (torch.cumsum(esc, 0, dtype=torch.int64) - 1).clamp_(0, escapes.numel() - 1)
    q = torch.where(esc, escapes[order].to(torch.int32), sym - ESC_AT)
    z = torch.zeros((), dtype=torch.int32, device=dev)
    return torch.where(ok, q, z), torch.where(ok, step, torch.zeros_like(step)), ok

def _grad_unpack_out(raw: Tensor, shape, dtype) -> Tensor:
    n, k = torch.Size(shape[:-1]).numel(), shape[-1] - 1
    q, step, _ = _grad_decode(raw, n, k)
    q = q.view(n, k).float()
    coords = (q - _dither(step, q.numel()).view(q.shape)) * step
    ids = torch.zeros_like(coords[:, :1])   # no ids on the gradient leg
    return torch.cat([coords.to(dtype), ids.to(dtype)], dim=1).view(shape)

def _grad_unpack(payload: Tensor, shape, dtype) -> Tensor:
    raw = payload.contiguous().view(torch.uint8).reshape(-1)
    if not _ent2_graph_ok(raw.device):
        return _grad_unpack_out(raw, shape, dtype)
    key = ("gradunpack", raw.numel(), tuple(shape), dtype, str(raw.device))
    G = _ent2_graphs.get(key)
    if G is None:
        try:
            st = dict(raw=raw.clone())
            def f():
                st["out"] = _grad_unpack_out(st["raw"], shape, dtype)
            G = _ent2_graphs[key] = (_ent2_capture(f), st)
        except Exception as ex:   # eager stays exact
            print(f"ENT_GRAPH unpack capture failed ({type(ex).__name__}: {ex}); eager",
                  flush=True)
            G = _ent2_graphs[key] = False
    if G is False:
        return _grad_unpack_out(raw, shape, dtype)
    g, st = G
    st["raw"].copy_(raw)
    g.replay()
    return st["out"].clone()

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    x = t.detach()
    k = x.size(-1) - 1
    coords = x[..., :k].float().reshape(-1, k)
    if backward:
        return _grad_pack(t, coords)
    # forward leg: per-token codes and scales (the id slot is not sent)
    bits = FWD_BITS
    n = coords.size(0)
    codes, scale = _quantise(coords, bits)
    sc = scale.to(torch.bfloat16).view(torch.uint8)
    nbuf = t.numel() * t.element_size()
    r = _ent_pack2_graph(codes, sc, n, k, bits, nbuf) if _ent2_graph_ok(t.device) else None
    if r is not None:
        buf, nbody = r
    else:
        buf = torch.zeros(nbuf, dtype=torch.uint8, device=t.device)
        nbody = _ent_pack2(codes, sc, n, k, bits, buf)
    if ENTROPY_VERIFY:
        _ent_verify["n"] += 1
        if _ent_verify["n"] % ENTROPY_VERIFY == 0:
            vb = torch.zeros_like(buf)
            vb[:nbody] = buf[:nbody]
            u2, s2 = _ent_unpack2(vb, n, k, bits)
            ok = torch.equal(_pack_u(u2.long(), bits), codes) and torch.equal(s2, sc)
            _ent_verify["checked"] += 1
            _ent_verify["bad"] += 0 if ok else 1
            if not ok or _ent_verify["checked"] % 100 == 0:
                print(f"ENTROPY_VERIFY checked:{_ent_verify['checked']} "
                      f"mismatches:{_ent_verify['bad']}"
                      + ("" if ok else " (this one: fwd)"), flush=True)
    return buf.view(t.dtype).view(t.shape), nbody

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    if backward:
        return _grad_unpack(payload, shape, dtype)
    bits = FWD_BITS
    n, k = torch.Size(shape[:-1]).numel(), shape[-1] - 1
    raw = payload.contiguous().view(torch.uint8).reshape(-1)
    out = _ent_unpack2_graph(raw, n, k, bits, shape, dtype) if _ent2_graph_ok(raw.device) else None
    return out if out is not None else _ent2_unpack_out(raw, n, k, bits, shape, dtype)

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

class CutStage(nn.Module):
    """The cut after attention: a stage runs the previous stage's last MLP (not on stage 0), its own
    full blocks, then its last block's attention; the last stage also runs that block's MLP."""
    def __init__(self, prev, cur, last: bool):
        super().__init__()
        self.inner = nn.ModuleList(list(cur)[:-1])
        cur = cur[-1]
        if prev is not None:
            self.pre_norm, self.pre_mlp = prev[-1].norm2, prev[-1].mlp
        self.norm1, self.attn = cur.norm1, cur.attn
        if last:
            self.norm2, self.mlp = cur.norm2, cur.mlp

    def forward(self, x, tokens):
        if hasattr(self, "pre_mlp"):
            x = x + self.pre_mlp(self.pre_norm(x))
        for blk in self.inner:
            x = blk(x, tokens)
        x = x + self.attn(self.norm1(x), tokens)
        if hasattr(self, "mlp"):
            x = x + self.mlp(self.norm2(x))
        return x

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.sidx = stage_index
        self.is_last = stage_index == num_stages - 1
        if self.is_first:
            self.embed = gpt.embed
        self.block = CutStage(gpt.blocks[stage_index - 1] if stage_index > 0 else None,
                              gpt.blocks[stage_index], self.is_last)
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, SSN_K + 1), torch.bfloat16)
        # held by GPT, so the official parameter count sees them
        self.fix_gains = gpt.fix_gainss[stage_index]
        if self.is_last:
            self.head_in = gpt.head_in
        self.anchor_out = gpt.anchor_outs[stage_index]
        self.anchor_pos = gpt.anchor_poss[stage_index]
        if not self.is_last:
            self.enc_mlp = gpt.enc_mlps[stage_index]

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, ids: Tensor = None):
        """Stage 0: x = token ids. Later stages: x = the wire payload, used = its byte count,
        ids = the microbatch's token ids (from this rank's loader); the last stage also takes targets."""
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.embed(tokens) + F.embedding(tokens, ssn["fixed"]).to(COMPUTE_DTYPE) * (
                self.fix_gains.to(COMPUTE_DTYPE))
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, tokens = decode(x, ids)
            # this stage's own weighting of the fixed token code
            fe = F.embedding(tokens, ssn["fixed"]).type_as(x)
            x = fe * self.fix_gains.type_as(x) + (x - fe)

        if self.is_last:
            # the head's own rows as a full-rank token embedding: M N(W_head[t]), read without
            # gradient (the head learns only from its loss); M starts at zero
            h = F.embedding(tokens.long(), self.proj.weight.detach()).type_as(x)
            x = x + F.linear(F.rms_norm(h, (h.size(-1),)), self.head_in.weight.type_as(x))
        # the stage-local token and position tables, outside span(U): encode drops them again
        # (no bytes)
        a = F.embedding(tokens.long(), self.anchor_out.weight)
        x = x + a.type_as(x) @ ssn["Qout"][self.sidx].type_as(x).T
        pe = self.anchor_pos.weight[:tokens.size(-1)]
        x = x + (pe.type_as(x) @ ssn["Qpos"][self.sidx].type_as(x).T).unsqueeze(0)
        x = self.block(x, tokens)
        if self.is_last:                 # returns the per-microbatch loss scalar
            return chunked_head_loss(self.norm2(x), self.proj.weight, self.proj.bias, targets)
        # encode subtracts T_fix[t]: make it this stage's own copy
        fe = F.embedding(tokens, ssn["fixed"]).type_as(x)
        x = x - fe * (self.fix_gains.type_as(x) - 1)
        # c = U^T x_d + f(x_d), as x += U f(x_d) (U^T U = I)
        xd = x - F.embedding(tokens, ssn["fixed"]).type_as(x)
        x = x + self.enc_mlp(xd) @ ssn["U"].type_as(x).T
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
    X = G.bfloat16() if COMPUTE_DTYPE == torch.bfloat16 else G.float()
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

@(torch.compile if COMPILE else (lambda f: f))
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

def normuon_scale(update: Tensor, v: Tensor, beta2: float = 0.95) -> Tensor:
    """NorMuon (modded-nanogpt's form): per-neuron statistics along the larger dimension, v their
    EMA, renormalised to the update's norm (so v's zero start is harmless)."""
    red = -1 if update.size(-2) >= update.size(-1) else -2
    u = update.float()
    v.lerp_(u.square().mean(dim=red, keepdim=True), 1 - beta2)
    s = v.clamp_min(1e-10).rsqrt()
    s = s * (u.norm() / (u * s).norm().clamp_min(1e-10))
    return (u * s).type_as(update)

def _opt_graph_usable(opt):
    return torch.cuda.is_available() and all(p.is_cuda and p.grad is not None
                                             for g in opt.param_groups for p in g["params"])

class _MuonGraph:
    """The whole Muon + NorMuon step of a stage as one CUDA graph (same arithmetic; the update was
    launch-bound). Captured at the first update after a warm-up on copies; recaptured if a state
    tensor is replaced."""

    def __init__(self, opt):
        self.params = [p for g in opt.param_groups for p in g["params"]]
        self.gidx = [gi for gi, g in enumerate(opt.param_groups) for _ in g["params"]]
        dev = self.params[0].device
        for p in self.params:   # the state the eager loop would create at its first step
            st = opt.state[p]
            if "momentum" not in st:
                st["momentum"] = torch.zeros_like(p)
            if "v" not in st:
                red = -1 if p.size(-2) >= p.size(-1) else -2
                st["v"] = torch.zeros_like(p, dtype=torch.float32).mean(dim=red, keepdim=True)
        self.state = [opt.state[p] for p in self.params]
        groups = opt.param_groups
        # as the eager mu_t
        self.mu = [torch.zeros((), dtype=g["params"][0].dtype, device=dev) for g in groups]
        self.neg_lr = [torch.zeros((), dtype=torch.float32, device=dev) for g in groups]
        self.decay = [torch.ones((), dtype=torch.float32, device=dev) for g in groups]
        self.grads = [torch.zeros_like(p) for p in self.params]
        self.ptrs = self.key(opt)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        # warm-up on copies: compiles, initialises cuBLAS on this stream, moves nothing
        with torch.cuda.stream(side):
            for _ in range(2):
                self.body(scratch=True)
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
            self.body()

    def key(self, opt):
        return tuple((p.data_ptr(), opt.state[p]["momentum"].data_ptr(),
                      opt.state[p]["v"].data_ptr()) for p in self.params)

    def body(self, scratch=False):
        for p, gi, g, st in zip(self.params, self.gidx, self.grads, self.state):
            mom, v = st["momentum"], st["v"]
            if scratch:
                p, mom, v = p.detach().clone(), mom.clone(), v.clone()
            update = muon_update(g, mom, mu=self.mu[gi])
            update = normuon_scale(update, v)
            # = the eager p.mul_(1 - lr wd) and p.add_(update, alpha=-lr) on fp32 weights
            p.mul_(self.decay[gi])
            p.addcmul_(update, self.neg_lr[gi])

    def step(self, opt):
        for gi, group in enumerate(opt.param_groups):
            self.mu[gi].fill_(group["mu"])
            self.neg_lr[gi].fill_(-group["lr"])
            self.decay[gi].fill_(1 - group["lr"] * group["weight_decay"])
        torch._foreach_copy_(self.grads, [p.grad for p in self.params])
        self.graph.replay()

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        # param groups
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], dict)
        params = [dict(g, params=sorted(g["params"], key=lambda x: x.size(), reverse=True))
                  for g in params if g["params"]]
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        if _opt_graph_usable(self):
            mg = getattr(self, "_graph", None)
            if mg is None or mg.ptrs != mg.key(self):
                mg = self._graph = _MuonGraph(self)
            mg.step(self)
            return
        # mu as a device tensor filled in place (no host-to-device copy per matrix)
        if not hasattr(self, "_mu_t"):
            self._mu_t = {}
        for gi, group in enumerate(self.param_groups):
            p0 = group["params"][0]
            mu_t = self._mu_t.get(gi)
            if mu_t is None:
                mu_t = self._mu_t[gi] = torch.zeros((), dtype=p0.dtype, device=p0.device)
            mu_t.fill_(group["mu"])
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                # mu as a tensor: the momentum warmup must not retrigger compilation
                update = muon_update(p.grad, state["momentum"], mu=mu_t)
                if "v" not in state:
                    red = -1 if p.size(-2) >= p.size(-1) else -2
                    state["v"] = torch.zeros_like(p, dtype=torch.float32).mean(dim=red,
                                                                               keepdim=True)
                update = normuon_scale(update, state["v"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


########################################
#       Init & Optim Hyperparams       #
########################################

mbs = 16                   # sequences per microbatch (the baseline's; ours on the next line)
mbs = int(os.environ.get("MBS", 128))
# the planned run length (sets the schedule): the baseline's, then ours
train_steps = 9500
train_steps = int(os.environ.get("TRAIN_STEPS", 3375))
# stop early (after that val), same schedule: checks
MAX_STEPS = int(os.environ.get("MAX_STEPS", train_steps))
MUON_LR, MUON_SUB_LR = 0.015, 2.0   # MUON_SUB_LR: multiplier for the maps that write into span(U)
ADAM_EH_LR = 2.0                    # multiplier for the embedding and head rates
TABLE_LR = 2.0                      # the stage-local token and position tables
# WSD: constant, then a linear cooldown over the last 70% of the plan
COOLDOWN_FRAC = 0.7

def init_params(stage_mod, generator=None):
    """Each stage draws from its own generator (seed 1000 + stage): stages 1-7 differ at start.
    The generator argument is ignored (the DDP twin passes one)."""
    generator = torch.Generator(device=next(stage_mod.parameters()).device)
    generator.manual_seed(1000 + stage_mod.sidx)
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name.endswith("weight"):
            # the tables start at zero, as the output maps do
            if "proj" in name or "anchor" in name or "head_in" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_(generator=generator)  # default torch init
            else:
                # default torch init
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5, generator=generator)
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):   # ones; normal_ also advances the generator, as in every timed run
            w.normal_(mean=1, std=0, generator=generator)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

def build_optimizers(stage_mod):
    """Stage-conditional groups; every stage param lands in exactly one optimizer."""
    adamw_groups = []
    if stage_mod.is_first:
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.525 * ADAM_EH_LR))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.003 * ADAM_EH_LR))
    adamw_groups.append(dict(params=[stage_mod.anchor_out.weight], lr=TABLE_LR))
    adamw_groups.append(dict(params=[stage_mod.anchor_pos.weight], lr=TABLE_LR))
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2], lr=0.01125))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    muon_params = ([p for p in stage_mod.block.parameters() if p.ndim >= 2]
                   + ([stage_mod.head_in.weight] if stage_mod.is_last else [])
                   + [p for n, p in stage_mod.named_parameters()
                      if n.startswith("enc_mlp") and p.ndim >= 2])
    sub = {id(m.weight) for m in stage_mod.modules() if isinstance(m, SubspaceLinear)}
    optimizer2 = Muon([dict(params=[p for p in muon_params if id(p) in sub],
                            lr=MUON_LR * MUON_SUB_LR),
                       dict(params=[p for p in muon_params if id(p) not in sub], lr=MUON_LR)],
                      lr=MUON_LR, weight_decay=0.05)
    optimizers = [optimizer1, optimizer2]
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizers

# learning rate schedule: WSD (constant, then a linear cooldown)
def set_hparams(step, optimizers):
    progress = step / train_steps
    assert 0 <= progress < 1
    eta = 1.0 if progress < 1 - COOLDOWN_FRAC else (1 - progress) / COOLDOWN_FRAC
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
    for opt in optimizers:
        if isinstance(opt, Muon):  # Muon momentum warmup
            for group in opt.param_groups:
                group["mu"] = 0.85 + 0.12 * min(step / 500, 1.0)

# ----- end of the code shared verbatim with the DDP twin (tools/train_twin.py execs up to here)
# -----


########################################
#                Setup                 #
########################################

# synchronous first steps (step 0 also arms buffers)
NOFLUSH_SYNC = max(1, int(os.environ.get("NOFLUSH_SYNC", 1)))
# VAL_PAUSE=1 pauses the stream at validation instead of draining it (disclosed in the README,
# drained step alongside).
VAL_PAUSE = os.environ.get("VAL_PAUSE", "1") == "1"
assert not VAL_PAUSE or hasattr(PipelineStage, "_pre_metadata_inference_backup"), \
    "VAL_PAUSE is built and tested for torch 2.14's pipelining only (shape inference, eval, re-arm)"
# diagnostics: mean update time per rank (syncs the GPU)
OPT_TIME = os.environ.get("OPT_TIME", "0") not in ("", "0")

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
       + f" link {LINK_BANDWIDTH:.4g}bits/s compute {COMPUTE_DTYPE} compile {COMPILE}"
       + f" noflush after {NOFLUSH_SYNC} sync steps"
       # the log says how validation was timed
       + f" microbatch {mbs} val_pause {'on' if VAL_PAUSE else 'off'}")
print0("="*100)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====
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
ssn_setup()  # seed-derived constants, identical on every rank and every trial
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
# Module buffers (RoPE frequencies) become plain attributes:
# torch's shape inference restores buffers with copy_() at every train <-> eval switch,
# which would invalidate a buffer saved by a graph held across validation (VAL_PAUSE).
for _m in stage_mod.modules():
    for _name in list(_m._buffers):
        _t = _m._buffers.pop(_name)
        if _t is not None:
            _m.__dict__[_name] = _t
assert not list(stage_mod.buffers())
# Weight stashing (g = microbatches per step, w = stages after this one):
#   - g <= w: a microbatch can be up to ceil(w / g) updates stale: keep that many copies plus one;
#   - g > w: two copies; the last stage: none.
_g_upd = batch_size // 1024 // mbs
_w_stage = world_size - 1 - rank
_n_stash = (2 if _g_upd > _w_stage else -(-_w_stage // _g_upd) + 1) if rank < world_size - 1 else 0
stash_mods = [copy.deepcopy(stage_mod) for _ in range(_n_stash)]
if COMPILE:
    stage_mod.compile(dynamic=False)
    for mod in stash_mods:
        mod.compile(dynamic=False)
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
stage_in, stage_out = None, None
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
# torch's 1F1B needs at least as many microbatches as stages. With 4 per step (microbatch 128):
#   - the schedule gets world_size chunk slots;
#   - validation feeds world_size // n_microbatches batches per call;
#   - the no-flush stream uses the same slots.
_sched_mb = max(n_microbatches, world_size)
assert _sched_mb % n_microbatches == 0
schedule = Schedule1F1B(stage, n_microbatches=_sched_mb,
                        loss_fn=lambda out, tgt: out,
                        scale_grads=False)


_PAUSED = object()   # VAL_PAUSE: what the stream yields at the cut before a val step
_opt_time = {"s": 0.0, "n": 0}


class NoFlushStream:
    """1F1B as one stream of microbatches across steps, no flush between them.
    Stage s updates for step k right after its last backward of step k.
    A microbatch whose backward comes after an update runs forward and backward on a stashed copy of
    the weights it started with; its gradient is up to ceil(w / g) updates stale (w = 7 - s)."""

    def __init__(self, schedule, stage, live, stash, m, chunks):
        self.sched, self.st, self.live, self.stash, self.m = schedule, stage, live, stash, m
        self.w = stage.num_stages - 1 - stage.stage_index
        self.g = m
        # chunk ids are stream indices mod ch: distinct while <= ch microbatches are in flight
        self.ch = chunks
        assert self.ch >= self.w + 1, "chunk ids would collide: the schedule needs more chunks"
        # Short steps (g <= w): the stash is version-keyed (a copy per number of updates applied)
        # and each microbatch's gradients wait in a buffer for its own step's update.
        self.multi = self.g <= self.w
        if self.multi:
            assert len(stash) >= -(-self.w // self.g) + 1, "too few stash copies for this staleness"
        self.version, self.stash_ver, self.used, self.gbuf = 0, [None] * len(stash), {}, {}
        self.loss = {}
        self.pause_steps, self.paused, self._held = set(), False, None   # VAL_PAUSE

    def pause_save(self):
        """VAL_PAUSE, at the cut: check nothing is pending and keep the held state that
        Schedule.eval would clear."""
        st = self.st
        # the first stage sends no backward, so torch never pops its cache: stale entries remain
        assert st.is_first or not st.bwd_cache, "VAL_PAUSE: a backward result has not been sent"
        assert not wstore["q"], "VAL_PAUSE: deferred weight gradients are still queued"
        assert all(p.grad is None for mod in [self.live] + self.stash for p in mod.parameters()), \
            "VAL_PAUSE: gradients pending at the cut (the update just ran, then only a forward)"
        self._held = (dict(st.fwd_cache), list(st.output_chunks))
        assert not any(True for mod in [self.live] + self.stash for _ in mod.buffers()), \
            "VAL_PAUSE: module buffers"
        self.paused = True

    def rearm(self, args0, kwargs0):
        """Re-arm the schedule for training (torch's shape inference runs a real forward and
        backward): the deferred head queue is off around it, so its dW, db skip the next update."""
        on, wstore["on"] = wstore["on"], False
        try:
            self.sched._initialize_stage(args0, kwargs0, kwargs0.get("targets"))
        finally:
            wstore["on"] = on
        assert not wstore["q"], "re-arm: shape inference queued deferred weight gradients"

    def pause_resume(self, batch, step):
        """VAL_PAUSE, after the clock restarts: re-arm as a drained segment's start does, then put
        back the held microbatches (the forward cache of those awaiting backward)."""
        st = self.st
        fwd_cache, out_chunks = self._held
        st.has_backward = True
        args0, kwargs0 = self._mb(step * self.g, batch)
        self.rearm(args0, kwargs0)
        assert all(p.grad is None for mod in [self.live] + self.stash for p in mod.parameters()), \
            "VAL_PAUSE: re-arming the schedule left gradients behind"
        st.fwd_cache.clear()
        st.fwd_cache.update(fwd_cache)
        st.output_chunks[:] = out_chunks
        self._held, self.paused = None, False

    def _mb(self, n, batch):   # microbatch n of the stream = microbatch n % m of step n // m
        k, j = divmod(n, self.m)
        inputs, targets = batch(k)
        ids = inputs.tensor_split(self.m)[j]
        if self.st.is_first:
            return (ids,), {}
        kwargs = {"ids": ids}   # every later stage reads its ids from its own loader
        if self.st.is_last:
            kwargs["targets"] = targets.tensor_split(self.m)[j]
        return (), kwargs

    def _forward(self, n, a, batch):
        G, i = divmod(n, self.g)
        c = n % self.ch
        mod = self.live
        self.used.pop(c, None)
        if self.multi:
            # updates land before this microbatch's backward: run it on this version's copy
            if self.version < G:
                idx = self.version % len(self.stash)
                mod = self.stash[idx]
                # first use of this version: copy the live weights
                if self.stash_ver[idx] != self.version:
                    with torch.no_grad():
                        for p, q in zip(mod.parameters(), self.live.parameters()):
                            p.copy_(q)
                    self.stash_ver[idx] = self.version
                self.used[c] = (idx, G)
        # update G-1 lands before this microbatch's backward: run it on a stashed copy
        elif i < self.w and G > a:
            mod = self.stash[G % 2]
            if i == 0:   # the copy's previous graphs (step G-2) finished long ago: g > w
                with torch.no_grad():
                    for p, q in zip(mod.parameters(), self.live.parameters()):
                        p.copy_(q)
        args, kwargs = self._mb(n, batch)
        self.st.submod = mod
        try:
            out = self.st.forward_one_chunk(c, args, kwargs, save_forward_output=False)
        finally:
            self.st.submod = self.live
        if self.st.is_last:
            self.loss[c] = out

    def _backward(self, n):
        c = n % self.ch
        self.st.backward_one_chunk(c, loss=self.loss.pop(c, None), last_backward=False)
        if self.multi and c in self.used:   # move this microbatch's gradients to its step's buffer
            idx, G = self.used.pop(c)
            buf = self.gbuf.setdefault(G, [None] * len(list(self.live.parameters())))
            for t, q in enumerate(self.stash[idx].parameters()):
                if q.grad is not None:
                    buf[t] = q.grad if buf[t] is None else buf[t].add_(q.grad)
                    q.grad = None

    def _update(self, G, update):
        if not OPT_TIME:
            return self._update_(G, update)
        sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
        sync()
        t = time.perf_counter()
        self._update_(G, update)
        sync()
        _opt_time["s"] += time.perf_counter() - t
        _opt_time["n"] += 1
        if _opt_time["n"] % 50 == 0:
            print(f"OPT_TIME rank:{dist.get_rank()} updates:{_opt_time['n']} "
                  f"mean_ms:{1000 * _opt_time['s'] / 50:.2f}", flush=True)
            _opt_time["s"] = 0.0

    def _update_(self, G, update):
        if self.multi:
            for p, gq in zip(self.live.parameters(), self.gbuf.pop(G, [])):
                if gq is not None:
                    p.grad = gq if p.grad is None else p.grad.add_(gq)
            update(G)
            self.version = G + 1
            return
        if self.stash:   # gradients of step G's first w microbatches, taken at the stashed weights
            for p, q in zip(self.live.parameters(), self.stash[G % 2].parameters()):
                if q.grad is not None:
                    p.grad = q.grad if p.grad is None else p.grad.add_(q.grad)
                    q.grad = None
        update(G)

    def segment(self, a, b, batch, update):
        """Generator over steps [a, b): yields k after this stage's update for step k. The last
        yield comes after every send has completed, so the caller may run val right after it."""
        try:
            wstore["on"] = DEFER
            yield from self._segment(a, b, batch, update)
        finally:
            wstore["on"] = False
            assert not wstore["q"]

    def _segment(self, a, b, batch, update):
        st, m, g = self.st, self.ch, self.g   # m: the chunk-id modulus from here on
        st.has_backward = True
        st.clear_runtime_states()
        args0, kwargs0 = self._mb(a * g, batch)
        self.rearm(args0, kwargs0)   # re-arms training after a val's eval
        lo, hi = a * g, b * g
        self.version = a   # updates 0..a-1 are applied (the previous segment drained)
        # a segment shorter than the pipeline (microbatch 128: m 4 < 8 stages)
        if hi - lo < st.num_stages:
            yield from self._segment_gpipe(a, lo, hi, batch, update)
            return
        warm = min(hi - lo, st.num_stages - st.stage_index)
        fwd_n = bwd_n = lo
        send_work, fwd_sends, bwd_sends = [], [], []
        for i in range(warm):   # warm-up, as in Schedule1F1B
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(fwd_n % m)))
            self._forward(fwd_n, a, batch)
            _wait_batch_p2p(send_work)
            fwd_sends = st.get_fwd_send_ops(fwd_n % m)
            if i != warm - 1:
                send_work = _batch_p2p(fwd_sends)
            fwd_n += 1
        # 1B1F: fwd sends fused with the next bwd recv, bwd sends with the next fwd recv
        while True:
            _wait_batch_p2p(_batch_p2p(fwd_sends + st.get_bwd_recv_ops(bwd_n % m)))
            self._backward(bwd_n)
            bwd_sends = st.get_bwd_send_ops(bwd_n % m)
            bwd_n += 1
            if fwd_n == hi:
                break
            # dX leaves now; dW and the update
            works = _batch_p2p(bwd_sends + st.get_fwd_recv_ops(fwd_n % m))
            # run while it is on the wire
            run_deferred_weight_grads()
            if bwd_n % g == 0:
                self._update(bwd_n // g - 1, update)
                yield bwd_n // g - 1
            _wait_batch_p2p(works)
            self._forward(fwd_n, a, batch)
            # VAL_PAUSE: the cut, before any send op exists
            if bwd_n % g == 0 and bwd_n // g in self.pause_steps:
                yield _PAUSED
            # after a pause: created, and stamped, with the clock running
            fwd_sends = st.get_fwd_send_ops(fwd_n % m)
            fwd_n += 1
        send_work = _batch_p2p(bwd_sends)
        run_deferred_weight_grads()
        while True:   # cool-down (the drain), updating as each step's last backward lands
            if bwd_n == hi:
                _wait_batch_p2p(send_work)
            if bwd_n % g == 0:
                self._update(bwd_n // g - 1, update)
                yield bwd_n // g - 1
            if bwd_n == hi:
                return
            _wait_batch_p2p(_batch_p2p(st.get_bwd_recv_ops(bwd_n % m)))
            self._backward(bwd_n)
            _wait_batch_p2p(send_work)
            send_work = _batch_p2p(st.get_bwd_send_ops(bwd_n % m))
            run_deferred_weight_grads()
            bwd_n += 1

    def _segment_gpipe(self, a, lo, hi, batch, update):
        """GPipe order for segments with fewer microbatches than stages (1F1B's mismatched warm-up
        batches hang NCCL's grouped P2P): all forwards, then all backwards, each message in its own
        batch."""
        st, m, g = self.st, self.ch, self.g
        # the last stage forms its head gradients in the forward (all forwards come first)
        headmode["eager"] = True
        try:
            for n in range(lo, hi):
                _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(n % m)))
                self._forward(n, a, batch)
                _wait_batch_p2p(_batch_p2p(st.get_fwd_send_ops(n % m)))
        finally:
            headmode["eager"] = False
        for n in range(lo, hi):
            _wait_batch_p2p(_batch_p2p(st.get_bwd_recv_ops(n % m)))
            self._backward(n)
            works = _batch_p2p(st.get_bwd_send_ops(n % m))
            run_deferred_weight_grads()
            _wait_batch_p2p(works)
            if (n + 1) % g == 0:
                self._update((n + 1) // g - 1, update)
                yield (n + 1) // g - 1


def _batch_p2p(ops):
    return dist.batch_isend_irecv(ops) if ops else []

def _wait_batch_p2p(works):
    for w in works:
        w.wait()

def _is_val_step(s):   # the FROZEN loop's val cadence
    return s % (10 if WAN_MODE == "on" else (125 if s / train_steps < 0.9 else 25)) == 0

def _pausable(s):
    """VAL_PAUSE: the stream can pause before val step s only while still in its steady 1F1B loop
    there (the cut needs one more forward on every rank before the segment's own end)."""
    end = min(train_steps, MAX_STEPS)
    return VAL_PAUSE and s * n_microbatches + world_size <= end * n_microbatches

def noflush_segment_end(a):
    """First step after a where the stream must drain: unpausable val step, the end, MAX_STEPS."""
    s = a + 1
    while not (s >= train_steps or s >= MAX_STEPS or (_is_val_step(s) and not _pausable(s))):
        s += 1
    return s

noflush = NoFlushStream(schedule, stage, stage_mod, stash_mods, n_microbatches,
                        chunks=max(n_microbatches, world_size))


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    init_params(stage_mod)
    optimizers = build_optimizers(stage_mod)
    stream, stream_end, batches = None, None, {}

    # the stream reads one step ahead on the first stage; every rank still reads them in order
    def get_batch(k):
        if k not in batches:
            batches[k] = next(train_loader)
        return batches[k]

    # this stage's update for step k (no cross-rank sync: ranks update at their own time)
    def noflush_update(k):
        if k == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        set_hparams(k, optimizers)
        # step 0 (synchronous) apart
        if k == 0 and os.environ.get("MEM_REPORT") == "1" and torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"MEM_REPORT_STEP0 rank:{rank} peak_allocated_GiB:{peak:.1f}", flush=True)
            torch.cuda.reset_peak_memory_stats()
        for opt in optimizers:
            opt.step()
        stage_mod.zero_grad(set_to_none=True)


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
                # = batch_size unless microbatches are few
                vchunk = batch_size * (_sched_mb // n_microbatches)
                assert val_tokens % vchunk == 0
                for i in range(val_tokens // vchunk):
                    sl = slice(i * vchunk // 1024, (i + 1) * vchunk // 1024)
                    if stage_mod.is_first:
                        schedule.eval(val_inputs[sl])
                    elif stage_mod.is_last:
                        losses = []  # filled with the per-microbatch losses
                        schedule.eval(target=val_targets[sl], losses=losses, targets=val_targets[sl],
                                      ids=val_inputs[sl], return_outputs=False)
                        val_loss += sum(l.float() for l in losses)
                    else:
                        schedule.eval(ids=val_inputs[sl])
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

        if step == train_steps or step >= MAX_STEPS:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = get_batch(step)
        # the no-flush stream (also step 0 when m < 8)
        if step >= NOFLUSH_SYNC or n_microbatches < world_size:
            if step < NOFLUSH_SYNC:   # a synchronous step: a flushed segment of its own
                assert list(noflush.segment(step, step + 1, get_batch, noflush_update)) == [step]
            else:
                if stream is None:
                    stream_end = noflush_segment_end(step)
                    noflush.pause_steps = {s for s in range(step + 1, stream_end)
                                           if _is_val_step(s)}
                    assert not noflush.pause_steps or VAL_PAUSE
                    stream = noflush.segment(step, stream_end, get_batch, noflush_update)
                # VAL_PAUSE: the clock runs again; re-arm and continue the same stream
                elif noflush.paused:
                    noflush.pause_resume(get_batch, step)
                assert next(stream) == step
                if step + 1 == stream_end:
                    stream = None
                # VAL_PAUSE: run on to the cut, then validate
                elif step + 1 in noflush.pause_steps:
                    assert next(stream) is _PAUSED
                    noflush.pause_save()
            batches.pop(step)
            approx_training_time = training_time + (time.perf_counter() - t0)
            print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
                   + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms",
                   console=True, log=False)
            continue
        batches.pop(step)   # a synchronous step with m >= 8 microbatches: torch's flushed 1F1B
        if stage_mod.is_first:
            schedule.step(inputs)
        elif stage_mod.is_last:
            # targets= is microbatched by the schedule into GPTStage.forward
            schedule.step(target=targets, targets=targets, ids=inputs, return_outputs=False)
        else:
            schedule.step(ids=inputs)
        if step == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(step, optimizers)
        for opt in optimizers:
            opt.step()
        stage_mod.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

# peak GPU memory per rank (H100s have 80 GB)
if os.environ.get("MEM_REPORT") == "1" and torch.cuda.is_available():
    alloc = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    print(f"MEM_REPORT rank:{rank} peak_allocated_GiB:{alloc:.1f} peak_reserved_GiB:{reserved:.1f}",
          flush=True)
dist.destroy_process_group()
