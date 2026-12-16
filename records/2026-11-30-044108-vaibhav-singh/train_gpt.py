"""
Eight local language models pass quantized context and token IDs through the
metered pipeline. The terminal stage also fits its batch of main-loss code
gradients to an affine function of the quantized codes. It sends this matrix
through the final backward link. The penultimate stage applies the fitted
gradient to the encoder projection which produced those codes, using its
saved hidden states and pre-update weights. Attention blocks alternate document-aligned partitions of up to 6,144 tokens.
Training uses adaptive samples averaging 9,728 rows per query, split
into exact and two frequency-sampled strata. Validation normalizes all
50,304 classes. The sliding causal copy head uses windows of 2,048 tokens. The final three decoder
blocks remove the attention component parallel to the current value.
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
from torch.nn.attention.varlen import varlen_attn
import torch.distributed as dist
import torch.distributed.config as dist_config
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.distributed.pipelining.schedules import _batch_p2p, _wait_batch_p2p


def env(k, d):
    v = os.environ.get(k)
    return d if v is None else type(d)(v)

# ---- configuration (the defaults are the submitted configuration) ----
STAGES = '640x1x5.0,640x1x5.0,640x1x5.0,640x1x5.0,640x1x5.0,768x4x3.55,768x4x3.55,768x4'  # width x layers [x mlp ratio]
EMB = '16,16,16,16,16,256,256,768'   # token-embedding dim per stage (0 = none)
KOUT = '16,16,16,16,64,64,64'     # code dims per boundary
BITS = '4,4,4,4,2,2,2'                        # bits per code dim per boundary
LSUB = '1'                        # local loss on every LSUB-th sequence of a chunk (1 = all tokens)
VE = '0,0,0,0,0,64,64,0'                          # value-embedding dim per stage (0 = off)
SEQ = 2048                        # attention context length (the batch stays 524,288 tokens)
AUXNET = '384x1'                       # "widthxlayers": auxiliary blocks between the code and the local head
AUXON = '5,6'                     # stages with the auxiliary net
LHR = 64                          # local head rank when the auxiliary net is on
X0 = 1                            # per-layer learnable shortcut from the stage input
TIE = 1                           # last stage: token embedding = normalised rows of its LM head
NOIN = 1                          # no norm on the input of non-first stages
NOOUT = 1                         # no norm before the code projection
CH = 32                           # sequences per compute chunk
TRAIN_STEPS = 4050
LR_SCHEDULE_STEPS = 4150
ATTENTION_SPAN = 6144
COPY_WINDOW = 4096
COPY_STRIDE = 512
COOLDOWN = 0.7
LR_MUON = 0.025
LR_AUXM = 0.025
LR_EMB = 0.7
LR_HEAD = 0.004
LR_LHEAD = 0.004
LR_SCAL = 0.015
WD_MUON = 0.05
PROFILE = 0
V = 50304
NSEQ, SEQ_LEN = 512, 1024
NTOK = NSEQ * SEQ_LEN

def plist(s, n, cast=int):
    xs = [cast(x) for x in str(s).split(",")]
    return xs * n if len(xs) == 1 else xs

spec = []
for _tok in STAGES.split(","):
    _p = _tok.split("x")
    spec.append((int(_p[0]), int(_p[1]), float(_p[2]) if len(_p) > 2 else 4.0))
NS = len(spec)
embs, kouts, bits, lsubs = plist(EMB, NS), plist(KOUT, NS - 1), plist(BITS, NS - 1), plist(LSUB, NS - 1)
ves = plist(VE, NS)
auxon = [int(x) for x in AUXON.split(",")] if AUXNET else []
QCLIP = {1: 1.0, 2: 1.99, 3: 2.34, 4: 2.68, 5: 3.0, 6: 3.3, 8: 4.0}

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
    def __init__(self, in_features, out_features, bias=True, kind="blk"):
        super().__init__(in_features, out_features, bias=bias)
        self.kind = kind

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), None if self.bias is None else self.bias.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor, positions):
        pos = positions.float()
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

def document_layout(ids):
    # Each compute chunk is one contiguous piece of the fixed batch. The
    # position and both partitions depend only on the preceding input IDs.
    index = torch.arange(ids.numel(), device=ids.device, dtype=torch.int32)
    starts = torch.where(ids.flatten() == 50256, index, 0).cummax(0).values
    positions = index - starts
    phase = positions.remainder(ATTENTION_SPAN)
    def offsets(mask):
        cut = mask.nonzero().flatten().to(torch.int32)
        return torch.cat((cut, cut.new_full((1,), ids.numel())))
    regular = offsets(phase == 0)
    shifted = offsets((positions == 0) | (phase == ATTENTION_SPAN // 2))
    return positions, regular, shifted


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128, ve=False):
        super().__init__()
        if ve:
            self.lam = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.exclude_self = False
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.proj.zero = True
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor, offsets, positions, ve=None):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x)
        if ve is not None:               # token value embedding mixed into the attention values
            lam = self.lam.type_as(x)
            v = lam[0] * v + lam[1] * ve
        v = v.view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q, positions), self.rotary(k, positions)
        q, k, v = [t.reshape(B * T, self.num_heads, self.head_dim).contiguous()
                   for t in (q, k, v)]
        y = varlen_attn(q, k, v, offsets, offsets, ATTENTION_SPAN, ATTENTION_SPAN, scale=0.12, window_size=(-1, 0))
        if self.exclude_self:
            attended, current = y.float(), v.float()
            projection = (attended * current).sum(-1, keepdim=True)
            projection = projection / current.square().sum(-1, keepdim=True).clamp_min(1e-8)
            y = (attended - projection * current).to(y.dtype)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float):
        super().__init__()
        hdim = int(ratio * dim)
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.proj.zero = True

    def forward(self, x: Tensor):
        padding = (-self.fc.out_features) % 64
        if padding:
            w1 = F.pad(self.fc.weight, (0, 0, 0, padding)).type_as(x)
            b1 = F.pad(self.fc.bias, (0, padding)).type_as(x)
            w2 = F.pad(self.proj.weight, (0, padding)).type_as(x)
            h = F.linear(x, w1, b1).relu().square()
            return F.linear(h, w2, self.proj.bias.type_as(x))
        return self.proj(self.fc(x).relu().square())

class Block(nn.Module):
    def __init__(self, dim: int, ratio: float, ve=False):
        super().__init__()
        self.attn = CausalSelfAttention(dim, ve=ve)
        self.mlp = MLP(dim, ratio)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, offsets, positions, ve=None):
        x = x + self.attn(self.norm1(x), offsets, positions, ve)
        x = x + self.mlp(self.norm2(x))
        return x

def softcap(logits):
    logits = logits.float()
    return 15 * logits * (logits.square() + 15**2).rsqrt()


class SampledPartition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw, gold, target_col, near_shift, far_shift, exact_size, near_sample):
        columns = torch.arange(raw.size(-1), device=raw.device)
        correction = torch.where(columns < exact_size, 0., torch.where(
            columns < exact_size + near_sample, near_shift[..., None], far_shift[..., None]))
        log_mass = (softcap(raw) + correction).masked_fill(columns == target_col[..., None], -torch.inf)
        total = torch.logaddexp(log_mass.logsumexp(-1), gold)
        ctx.save_for_backward(raw, gold, total, target_col, near_shift, far_shift)
        ctx.exact_size, ctx.near_sample = exact_size, near_sample
        return total

    @staticmethod
    def backward(ctx, derivative):
        raw, gold, total, target_col, near_shift, far_shift = ctx.saved_tensors
        columns = torch.arange(raw.size(-1), device=raw.device)
        correction = torch.where(columns < ctx.exact_size, 0., torch.where(
            columns < ctx.exact_size + ctx.near_sample, near_shift[..., None], far_shift[..., None]))
        r = raw.float()
        inv = (r.square() + 225.).rsqrt()
        score = 15. * r * inv
        probability = (score + correction - total[..., None]).exp()
        probability = probability.masked_fill(columns == target_col[..., None], 0.)
        slope = (15. * inv).pow(3)
        grad_raw = (derivative[..., None] * probability * slope).type_as(raw)
        grad_gold = derivative * (gold - total).exp()
        return grad_raw, grad_gold, None, None, None, None, None


class CommonPartition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, raw):
        total = softcap(raw).logsumexp(-1)
        ctx.save_for_backward(raw, total)
        return total

    @staticmethod
    def backward(ctx, derivative):
        raw, total = ctx.saved_tensors
        r = raw.float()
        inv = (r.square() + 225.).rsqrt()
        probability = (15. * r * inv - total[:, None]).exp()
        return (derivative[:, None] * probability * (15. * inv).pow(3)).type_as(raw)


def adaptive_tail(x, target, rank, rare_gold, head, near_ids, far_ids,
                  common_size, near_size, far_size):
    rows = torch.cat((near_ids, far_ids))
    row_index = torch.full((head.weight.shape[0],), -1, dtype=torch.long, device=x.device)
    row_index.scatter_(0, rows, torch.arange(rows.numel(), device=x.device))
    col = row_index[target]
    near = (rank >= common_size) & (rank < common_size + near_size)
    far = rank >= common_size + near_size
    near_shift = ((near_size - near.float()) / (len(near_ids) - (near & (col >= 0)).float())).log()
    far_shift = ((far_size - far.float()) / (len(far_ids) - (far & (col >= 0)).float())).log()
    bias = None if head.bias is None else head.bias.index_select(0, rows).type_as(x)
    raw = F.linear(x, head.weight.index_select(0, rows).type_as(x), bias)
    return SampledPartition.apply(raw, rare_gold, col, near_shift, far_shift, 0, len(near_ids))


def adaptive_vocab_statistics(x, targets, head, frequency_rank, exact_size=6144, near_size=8192,
                             easy_sample=512, hard_sample=3072, scout_size=128):
    labels = targets.reshape(-1)
    features = x.reshape(-1, x.size(-1))
    vocab_size = head.weight.size(0)
    far_size = vocab_size - exact_size - near_size
    counts = torch.zeros_like(frequency_rank, dtype=torch.int32)
    counts.scatter_add_(0, labels, torch.ones_like(labels, dtype=counts.dtype))
    order = (frequency_rank - (counts >= 2).long() * vocab_size).argsort()
    class_rank = torch.empty_like(order)
    class_rank.scatter_(0, order, torch.arange(vocab_size, device=x.device))
    rank = class_rank[labels]
    common = order[:exact_size]
    bias = None if head.bias is None else head.bias.index_select(0, common).type_as(x)
    raw = F.linear(features, head.weight.index_select(0, common).type_as(x), bias)
    common_z = CommonPartition.apply(raw)
    exact_gold = softcap(raw.gather(-1, rank.clamp_max(exact_size-1)[:, None]).squeeze(-1))
    direct = (features.float() * F.embedding(labels, head.weight).float()).sum(-1)
    if head.bias is not None:
        direct = direct + head.bias[labels].float()
    gold = torch.where(rank < exact_size, exact_gold, softcap(direct.type_as(x)))
    rare_gold = gold.masked_fill(rank < exact_size, -torch.inf)

    # Higher common-class mass predicts lower sensitivity to tail sampling.
    # Budget assignment uses only exact scores, before drawing either tail.
    scout = softcap(raw[:, :scout_size].detach()).logsumexp(-1)
    perm = scout.argsort(descending=True, stable=True)
    inverse = torch.empty_like(perm)
    inverse.scatter_(0, perm, torch.arange(perm.numel(), device=x.device))
    near = order[exact_size + torch.randperm(near_size, device=x.device)[:hard_sample]]
    far = order[exact_size + near_size + torch.randperm(far_size, device=x.device)[:hard_sample]]
    midpoint = labels.numel() // 2
    tail_z = []
    for query, budget in ((perm[:midpoint], easy_sample), (perm[midpoint:], hard_sample)):
        tail_z.append(adaptive_tail(features[query], labels[query], rank[query], rare_gold[query],
                                    head, near[:budget], far[:budget], exact_size, near_size, far_size))
    total = torch.logaddexp(common_z, torch.cat(tail_z)[inverse])
    return gold.view_as(targets), total.view_as(targets)


def vocab_statistics(x, targets, head, frequency_rank):
    if not torch.is_grad_enabled():
        logits = softcap(head(x))
        return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1), logits.logsumexp(-1)
    return adaptive_vocab_statistics(x, targets, head, frequency_rank)


import triton
import triton.language as tl


@triton.jit
def _copy_forward(Q, K, DOC, STARTS, IDS, Y, SINK, Z, C, T: tl.constexpr, D: tl.constexpr,
                  W: tl.constexpr, STRIDE: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    qpos = tile * BQ + tl.arange(0, BQ)
    d = tl.arange(0, D)
    q = tl.load(Q + qpos[:, None]*D + d[None, :])
    doc = tl.load(DOC + qpos)
    gold = tl.load(Y + qpos)
    sink = tl.load(SINK)
    m = tl.full((BQ,), 0., tl.float32) + sink
    total = tl.full((BQ,), 1., tl.float32)
    hits = tl.full((BQ,), 0., tl.float32)
    first = (tile*BQ // STRIDE)*STRIDE - (W - STRIDE)
    first_tile = tl.maximum(first // BK, tl.load(STARTS + tile))
    for j in range(first_tile, tile + 1):
        pos = j*BK + tl.arange(0, BK)
        keep = (pos >= 0) & (pos < T)
        k = tl.load(K + pos[:, None]*D + d[None, :], mask=keep[:, None], other=0.)
        kd = tl.load(DOC + pos, mask=keep, other=-1)
        tok = tl.load(IDS + pos, mask=keep, other=-1)
        score = tl.dot(q,tl.trans(k)).to(q.dtype).to(tl.float32) * (D**-.5)
        legal = keep[None, :] & (pos[None, :] <= qpos[:, None]) & (doc[:, None] == kd[None, :])
        score = tl.where(legal,score,-float('inf'))
        newmax = tl.maximum(m,tl.max(score,1))
        decay = tl.exp(m-newmax)
        weight = tl.exp(score-newmax[:, None])
        total = total*decay + tl.sum(weight,1)
        hits = hits*decay + tl.sum(tl.where(gold[:,None]==tok[None,:],weight,0.),1)
        m = newmax
    tl.store(Z+qpos,m+tl.log(total))
    tl.store(C+qpos,hits/total)


@triton.jit
def _copy_dq(Q, K, DOC, STARTS, IDS, Y, Z, C, DZ, DC, DQ, T: tl.constexpr, D: tl.constexpr,
             W: tl.constexpr, STRIDE: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    qpos = tile*BQ + tl.arange(0,BQ)
    d = tl.arange(0,D)
    q = tl.load(Q + qpos[:,None]*D + d[None,:])
    doc, gold = tl.load(DOC+qpos), tl.load(Y+qpos)
    z, c = tl.load(Z+qpos), tl.load(C+qpos)
    dz, dc = tl.load(DZ+qpos), tl.load(DC+qpos)
    fixed = dz - dc*c
    dq = tl.full((BQ,D),0.,tl.float32)
    first = (tile*BQ//STRIDE)*STRIDE - (W-STRIDE)
    first_tile = tl.maximum(first // BK, tl.load(STARTS + tile))
    for j in range(first_tile, tile + 1):
        pos = j*BK + tl.arange(0,BK)
        keep = (pos>=0)&(pos<T)
        k = tl.load(K + pos[:,None]*D + d[None,:],mask=keep[:,None],other=0.)
        kd = tl.load(DOC+pos,mask=keep,other=-1)
        tok = tl.load(IDS+pos,mask=keep,other=-1)
        score = tl.dot(q,tl.trans(k)).to(q.dtype).to(tl.float32)*(D**-.5)
        legal = keep[None,:] & (pos[None,:]<=qpos[:,None]) & (doc[:,None]==kd[None,:])
        prob = tl.exp(tl.where(legal,score-z[:,None],-float('inf')))
        slope = (fixed[:,None]+tl.where(gold[:,None]==tok[None,:],dc[:,None],0.))*prob*(D**-.5)
        dq += tl.dot(slope.to(q.dtype),k)
    tl.store(DQ+qpos[:,None]*D+d[None,:],dq.to(q.dtype))


@triton.jit
def _copy_dk(Q, K, DOC, ENDS, IDS, Y, Z, C, DZ, DC, DK, T: tl.constexpr, D: tl.constexpr,
             W: tl.constexpr, STRIDE: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0)
    kpos = tile*BK + tl.arange(0,BK)
    d = tl.arange(0,D)
    k = tl.load(K + kpos[:,None]*D + d[None,:])
    kd,tok = tl.load(DOC+kpos),tl.load(IDS+kpos)
    dk = tl.full((BK,D),0.,tl.float32)
    first = (tile*BK//STRIDE)*STRIDE
    last_tile = tl.minimum((first + W) // BQ, tl.load(ENDS + tile))
    for j in range(tile, last_tile):
        pos = j*BQ + tl.arange(0,BQ)
        keep = pos<T
        q = tl.load(Q+pos[:,None]*D+d[None,:],mask=keep[:,None],other=0.)
        doc = tl.load(DOC+pos,mask=keep,other=-1)
        gold = tl.load(Y+pos,mask=keep,other=-1)
        z,c = tl.load(Z+pos,mask=keep,other=0.),tl.load(C+pos,mask=keep,other=0.)
        dz,dc = tl.load(DZ+pos,mask=keep,other=0.),tl.load(DC+pos,mask=keep,other=0.)
        score = tl.dot(q,tl.trans(k)).to(q.dtype).to(tl.float32)*(D**-.5)
        legal = keep[:,None] & (pos[:,None]>=kpos[None,:]) & (doc[:,None]==kd[None,:])
        # For this aligned key tile, j spans exactly the STRIDE groups
        # that can include its keys in the original window layout.
        prob = tl.exp(tl.where(legal,score-z[:,None],-float('inf')))
        slope = ((dz-dc*c)[:,None]+tl.where(gold[:,None]==tok[None,:],dc[:,None],0.))*prob*(D**-.5)
        dk += tl.dot(tl.trans(slope.to(k.dtype)),q)
    tl.store(DK+kpos[:,None]*D+d[None,:],dk.to(k.dtype))


class TiledCopyStatistics(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, docs, ids, labels, sink, window, stride):
        length, width = q.shape
        assert length % stride == 0 and stride % 64 == 0 and window % stride == 0
        z = torch.empty(length, device=q.device, dtype=torch.float32)
        c = torch.empty_like(z)
        # Document IDs are monotone across the flattened rows. The first
        # document in a query tile bounds its earliest useful key tile.
        starts = torch.searchsorted(docs, docs[::64].contiguous(), out_int32=True) // 64
        ends = (torch.searchsorted(docs, docs[63::64].contiguous(), right=True, out_int32=True) + 63) // 64
        _copy_forward[(length//64,)](q,k,docs,starts,ids,labels,sink,z,c,length,width,window,stride,64,64)
        ctx.save_for_backward(q,k,docs,ids,labels,sink,z,c,starts,ends)
        ctx.window,ctx.stride = window,stride
        return z,c

    @staticmethod
    def backward(ctx, dz, dc):
        q,k,docs,ids,labels,sink,z,c,starts,ends = ctx.saved_tensors
        length,width = q.shape
        dq,dk = torch.empty_like(q),torch.empty_like(k)
        args = (ids,labels,z,c,dz.contiguous(),dc.contiguous())
        cfg = (length,width,ctx.window,ctx.stride,64,64)
        _copy_dq[(length//64,)](q,k,docs,starts,*args,dq,*cfg)
        _copy_dk[(length//64,)](q,k,docs,ends,*args,dk,*cfg)
        ds = ((sink.float()-z).exp()*(dz-dc*c)).sum().reshape_as(sink)
        return dq,dk,None,None,None,ds,None,None


def copy_sink_loss(gold, normalizer, hidden, tokens, targets, qw, kw, gain, sink, gate_w, gate_b):
    batch, length = tokens.shape
    width = qw.shape[0]
    window, stride = COPY_WINDOW, COPY_STRIDE
    assert length % stride == 0
    groups = length // stride
    prefix = window - stride
    query = F.rms_norm(F.linear(hidden, qw.type_as(hidden)), (width,), eps=1e-5)
    key = F.rms_norm(F.linear(hidden, kw.type_as(hidden)), (width,), eps=1e-5)
    query = (query * gain.type_as(query)).contiguous()
    docs = (tokens == 50256).int().cumsum(1, dtype=torch.int32)
    if query.is_cuda and stride % 64 == 0:
        # Give each row disjoint document indices when multiple rows are supplied.
        docs = docs + torch.arange(batch, device=tokens.device, dtype=torch.int32)[:, None] * (length + 1)
        flat_z, flat_copy = TiledCopyStatistics.apply(
            query.reshape(-1, width), key.reshape(-1, width).contiguous(), docs.flatten(),
            tokens.reshape(-1).contiguous(), targets.reshape(-1).contiguous(), sink, window, stride)
        copy_prob = flat_copy.reshape(batch, length)
        sink_logp = (sink.float() - flat_z.reshape(batch, length)).clamp_min(math.log(1e-38))
    else:
        query = query.reshape(batch, groups, stride, width)
        keys = F.pad(key, (0, 0, prefix, 0)).unfold(1, window, stride)
        scores = (query @ keys).float() * width**-0.5

        query_docs = docs.reshape(batch, groups, stride, 1)
        key_docs = F.pad(docs, (prefix, 0), value=-1).unfold(1, window, stride)
        causal = torch.arange(window, device=tokens.device)[None, :] <= (
            prefix + torch.arange(stride, device=tokens.device)[:, None])
        scores = scores.masked_fill(~(causal & (query_docs == key_docs[:, :, None, :])), -torch.inf)
        weights = torch.cat((scores, sink.float().expand(*scores.shape[:-1], 1)), dim=-1).softmax(-1)
        key_tokens = F.pad(tokens, (prefix, 0), value=-1).unfold(1, window, stride)
        matches = targets.reshape(batch, groups, stride, 1) == key_tokens[:, :, None, :]
        copy_prob = (weights[..., :-1] * matches).sum(-1).reshape(batch, length)
        sink_logp = weights[..., -1].reshape(batch, length).clamp_min(1e-38).log()
    copy_logp = copy_prob.clamp_min(1e-38).log().masked_fill(copy_prob == 0, -torch.inf)
    copy_score = F.linear(hidden, gate_w.type_as(hidden), gate_b.type_as(hidden)).float().squeeze(-1)
    copy_score = 15 * copy_score * (copy_score.square() + 15**2).rsqrt()
    gate = copy_score - normalizer
    fallback = torch.logaddexp(F.logsigmoid(-gate), F.logsigmoid(gate) + sink_logp)
    return -torch.logaddexp(fallback + gold - normalizer, F.logsigmoid(gate) + copy_logp).sum()

class Body(nn.Module):
    """One stage's network on a chunk of sequences: ids (+ incoming code indices) -> outgoing code indices, local loss."""
    def __init__(self, i: int):
        super().__init__()
        D, L, ratio = spec[i]
        self.i, self.D, self.e = i, D, embs[i]
        self.first, self.last = i == 0, i == NS - 1
        self.tie = bool(TIE) and self.last
        if self.tie:
            self.e = 0
        if self.e > 0:
            self.embed = nn.Embedding(V, self.e).bfloat16()
            if self.e != D:
                self.embproj = Linear(self.e, D, bias=False, kind="aux")
        if not self.first:
            self.kin, self.bin = kouts[i - 1], bits[i - 1]
            self.dec = Linear(self.kin, D, bias=False, kind="aux")
        self.norm_in = RMSNorm(D)
        self.ve = ves[i] > 0
        if self.ve:
            self.vemb = nn.Embedding(V, ves[i]).bfloat16()
            self.veproj = Linear(ves[i], D, bias=False, kind="aux") if ves[i] != D else None
        self.blocks = nn.ModuleList([Block(D, ratio, ve=self.ve) for _ in range(L)])
        if self.last:
            for block in self.blocks[-3:]:
                block.attn.exclude_self = True
        if X0:
            self.x0lam = nn.Parameter(torch.zeros(L))
        self.norm_out = RMSNorm(D)
        if self.last:
            self.head = Linear(D, V, kind="head")
            self.pointer_q = Linear(D, 128, bias=False)
            self.pointer_k = Linear(D, 128, bias=False)
            self.pointer_gain = nn.Parameter(torch.ones(128))
            self.pointer_sink = nn.Parameter(torch.zeros(1))
            self.copy_gate = Linear(D, 1, kind="head")
        else:
            self.K, self.b = kouts[i], bits[i]
            self.enc = Linear(D, self.K, bias=False, kind="aux")
            self.aux = i in auxon
            if self.aux:   # a small stand-in for the next stage, used only by this stage's local loss
                A, AL = [int(x) for x in AUXNET.split("x")]
                self.auxdec = Linear(self.K, A, bias=False, kind="aux")
                self.auxemb = Linear(self.e, A, bias=False, kind="aux")
                self.auxnorm = RMSNorm(A)
                self.auxblocks = nn.ModuleList([Block(A, 4.0) for _ in range(AL)])
                self.auxnorm2 = RMSNorm(A)
                self.auxproj = Linear(A, LHR, bias=False, kind="aux")
                self.lhead = Linear(LHR, V, bias=False, kind="lhead")
                self.hs = (1024 / LHR) ** 0.5
            else:
                self.lhead = Linear(self.K, V, bias=False, kind="lhead")
                self.hs = (1024 / self.K) ** 0.5

    def forward(self, ids, codes, targets, ls: int, positions, regular, shifted, frequency_rank, capture_encoder=False):
        x = 0
        if self.e > 0:
            t = self.embed(ids)
            x = self.embproj(t) if self.e != self.D else t
        if self.tie:
            x = F.rms_norm(F.embedding(ids, self.head.weight).to(torch.bfloat16), (self.D,))
        if not self.first:   # dequantize the received indices: bin centers of a uniform quantizer on [-c, c]
            c = QCLIP[self.bin]
            d = 2 * c / 2 ** self.bin
            x = x + self.dec(((codes.float() + 0.5) * d - c).to(torch.bfloat16))
        if self.first or not NOIN:
            x = self.norm_in(x)
        ve = None
        if self.ve:
            ve = self.vemb(ids)
            if self.veproj is not None:
                ve = self.veproj(ve)
        x0 = x
        for li, blk in enumerate(self.blocks):
            if X0:
                x = x + self.x0lam[li].type_as(x) * x0
            phase = self.i if len(self.blocks) == 1 else li
            x = blk(x, shifted if phase % 2 else regular, positions, ve)
        if self.last:
            hidden = self.norm_out(x)
            gold, normalizer = vocab_statistics(hidden, targets, self.head, frequency_rank)
            return None, copy_sink_loss(gold, normalizer, hidden, ids, targets,
                                        self.pointer_q.weight, self.pointer_k.weight,
                                        self.pointer_gain, self.pointer_sink,
                                        self.copy_gate.weight, self.copy_gate.bias)
        z = F.rms_norm(self.enc(x if NOOUT else self.norm_out(x)), (self.K,))
        c = QCLIP[self.b]
        Lv = 2 ** self.b
        d = 2 * c / Lv
        u = torch.clamp(torch.floor((z.float() + c) / d), 0, Lv - 1)
        q = ((u + 0.5) * d - c).type_as(z)
        zq = z + (q - z).detach()                      # straight-through: the local head sees what the next stage sees
        if self.aux:
            y = self.auxnorm(self.auxemb(t[::ls]) + self.auxdec(zq[::ls]))
            for blk in self.auxblocks:
                y = blk(y, regular, positions)
            y = F.rms_norm(self.auxproj(self.auxnorm2(y)), (LHR,))
            features = y * self.hs
        else:
            features = zq[::ls] * self.hs
        gold, normalizer = vocab_statistics(features, targets[::ls], self.lhead, frequency_rank)
        loss = ls * (normalizer - gold).sum()
        if capture_encoder:
            assert NOOUT and not self.last
            return u.to(torch.uint8), loss, x.detach()
        return u.to(torch.uint8), loss

########################################
#             Pipeline wire            #
########################################
# Message layout (bytes): token ids, uint16 little-endian (2 * NTOK) | the target of the last
# position, uint16 (2) | code indices, `bits` bits per dim, bit-packed (NTOK * K * bits / 8).
# Everything in it is discrete, so the receiver reads exactly what the sender's local head saw.

def msg_bytes(K, b):
    return 2 * NTOK + 2 + (NTOK * K * b + 7) // 8

def container_numel(K, b):
    return (msg_bytes(K, b) + 1) // 2

def _bitpack(u: Tensor, b: int) -> Tensor:
    """u: flat uint8 codes in [0, 2^b) -> uint8 bytes."""
    if b == 8:
        return u
    if 8 % b == 0:
        per = 8 // b
        pad = (-u.numel()) % per
        if pad:
            u = torch.cat([u, u.new_zeros(pad)])
        u = u.view(-1, per)
        out = u[:, 0].clone()
        for j in range(1, per):
            out |= u[:, j] << (j * b)
        return out
    n = u.numel()
    pad = (-n) % 8
    u = u.to(torch.int64)
    if pad:
        u = torch.cat([u, u.new_zeros(pad)])
    u = u.view(-1, 8)
    shifts = torch.arange(8, device=u.device, dtype=torch.int64) * b
    word = (u << shifts).sum(1)
    bshift = torch.arange(b, device=u.device, dtype=torch.int64) * 8
    return ((word[:, None] >> bshift) & 255).to(torch.uint8).view(-1)[: (n * b + 7) // 8]

def _bitunpack(by: Tensor, b: int, n: int) -> Tensor:
    if b == 8:
        return by[:n]
    if 8 % b == 0:
        per = 8 // b
        mask = (1 << b) - 1
        out = torch.stack([(by >> (j * b)) & mask for j in range(per)], 1)
        return out.view(-1)[:n]
    groups = (n + 7) // 8
    need = groups * b
    if by.numel() < need:
        by = torch.cat([by, by.new_zeros(need - by.numel())])
    by = by[:need].view(-1, b).to(torch.int64)
    bshift = torch.arange(b, device=by.device, dtype=torch.int64) * 8
    word = (by << bshift).sum(1)
    shifts = torch.arange(8, device=by.device, dtype=torch.int64) * b
    return ((word[:, None] >> shifts) & ((1 << b) - 1)).view(-1)[:n].to(torch.uint8)

@torch.no_grad()
def encode(ids: Tensor, targets: Tensor, u: Tensor, b: int) -> Tensor:
    """ids int32 [NSEQ, SEQ_LEN], targets int64 (same shape), u uint8 [NSEQ, SEQ_LEN, K] -> one bf16 container."""
    t = torch.cat([ids.reshape(-1).to(torch.int32), targets.reshape(-1)[-1:].to(torch.int32)])
    idb = torch.stack([(t & 255).to(torch.uint8), (t >> 8).to(torch.uint8)], 1).view(-1)
    body = torch.cat([idb, _bitpack(u.reshape(-1), b)])
    if body.numel() % 2:
        body = torch.cat([body, body.new_zeros(1)])
    return body.view(torch.bfloat16)

@torch.no_grad()
def decode(x: Tensor, K: int, b: int):
    """Inverse of encode on the receiving stage: -> ids int32, targets int64, code indices uint8."""
    by = x.detach().contiguous().view(torch.uint8)
    idb = by[: 2 * NTOK + 2].view(-1, 2).to(torch.int32)
    t = idb[:, 0] | (idb[:, 1] << 8)
    ids = t[:NTOK].view(NSEQ, SEQ_LEN)
    targets = t[1:].to(torch.int64).view(NSEQ, SEQ_LEN)
    u = _bitunpack(by[2 * NTOK + 2: msg_bytes(K, b)], b, NTOK * K).view(NSEQ, SEQ_LEN, K)
    return ids, targets, u

# Fit the downstream gradient to the quantized codes of this batch. This one
# small matrix travels through the timed backward link. The sending stage
# uses the matching batch's hidden states and its original encoder weights.
FEEDBACK_WIDTH = kouts[-1]
FEEDBACK_BYTES = 2 * (FEEDBACK_WIDTH + 1) * FEEDBACK_WIDTH


def feedback_features(indices):
    levels = bits[-1]
    clip = QCLIP[levels]
    codes = (indices.float().reshape(-1, FEEDBACK_WIDTH) + 0.5) * (2 * clip / 2**levels) - clip
    return torch.cat((codes, torch.ones_like(codes[:, :1])), dim=1)


def fit_feedback(gram, cross):
    eye = torch.eye(gram.shape[0], device=gram.device)
    ridge = 0.001 * gram.diagonal().mean().clamp_min(1)
    return torch.linalg.solve_ex(gram + ridge * eye, cross).result


def encode_feedback(matrix, shape):
    packet = torch.zeros(shape, device=matrix.device, dtype=torch.bfloat16)
    packed = matrix.to(torch.bfloat16).reshape(-1)
    assert 2 * packed.numel() == FEEDBACK_BYTES
    packet.flatten()[:packed.numel()].copy_(packed)
    return packet


def decode_feedback(packet):
    return packet.detach().flatten()[:FEEDBACK_BYTES // 2].reshape(FEEDBACK_WIDTH + 1, FEEDBACK_WIDTH).float()


class FeedbackLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packet, loss, coefficients):
        ctx.packet_shape = packet.shape
        ctx.save_for_backward(coefficients)
        return loss

    @staticmethod
    def backward(ctx, coefficient):
        (matrix,) = ctx.saved_tensors
        return encode_feedback(matrix * coefficient, ctx.packet_shape), None, None


class FeedbackCodes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packet, hidden, indices, weight):
        # The ordinary local-loss backward has already run. Only the encoder
        # projection also receives the delayed main-loss derivative.
        ctx.save_for_backward(hidden.detach(), indices.detach(), weight.detach().clone())
        return packet

    @staticmethod
    def backward(ctx, gradient_packet):
        hidden, indices, previous = ctx.saved_tensors
        matrix = decode_feedback(gradient_packet)
        gradient = torch.zeros_like(previous)
        with torch.enable_grad():
            weight = previous.requires_grad_()
            for x, u in zip(hidden.unbind(0), indices.unbind(0)):
                projected = F.linear(x, weight.type_as(x))
                normalized = F.rms_norm(projected, (FEEDBACK_WIDTH,))
                cotangent = (feedback_features(u) @ matrix).reshape_as(normalized)
                update = torch.autograd.grad(normalized, weight, cotangent.type_as(normalized))[0]
                gradient.add_(update)
        return None, None, None, 0.5 * gradient


def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    return t.detach().clone(), FEEDBACK_BYTES if backward else OUT_BYTES


def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    return payload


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
    def __init__(self, body: Body, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.idx = stage_index
        self.body = body
        self.cbody = torch.compile(body)
        self.register_buffer("label_counts", torch.zeros(V, dtype=torch.int64), persistent=False)
        self.wire_meta = None
        self.loss_sum = None

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [512, 1024], targets from the loader
            ids, codes = x, None
        else:                            # x is the wire payload and used is its declared byte count
                        # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            ids, targets, codes = decode(x, self.body.kin, self.body.bin)
        train = self.training
        frequency_rank = None
        if train:
            order = self.label_counts.argsort(descending=True, stable=True)
            frequency_rank = torch.empty_like(order)
            frequency_rank.scatter_(0, order, torch.arange(V, device=ids.device))
        use_feedback = train and self.idx >= NS - 2
        capture = use_feedback and self.idx == NS - 2
        ls = lsubs[self.idx] if (train and not self.is_last) else 1
        assert ls == 1
        outs, saved_hidden = [], []
        total = torch.zeros((), device=ids.device)
        if use_feedback and self.is_last:
            gram = torch.zeros((FEEDBACK_WIDTH + 1, FEEDBACK_WIDTH + 1), device=ids.device)
            cross = torch.zeros((FEEDBACK_WIDTH + 1, FEEDBACK_WIDTH), device=ids.device)
        for j in range(0, NSEQ, CH):
            sl = slice(j, j + CH)
            tokens = ids[sl].reshape(1, -1)
            positions, regular, shifted = document_layout(tokens)
            torch._dynamo.mark_dynamic(regular, 0)
            torch._dynamo.mark_dynamic(shifted, 0)
            incoming = None if codes is None else codes[sl].reshape(1, -1, codes.size(-1))
            with torch.set_grad_enabled(train):
                if use_feedback and self.is_last:
                    incoming = incoming.float().detach().requires_grad_(True)
                result = self.cbody(tokens, incoming, targets[sl].reshape_as(tokens), ls, positions, regular, shifted, frequency_rank,
                                    capture_encoder=capture)
                u, loss = result[:2]
                if train:
                    loss.backward()
                    if self.is_last:
                        delta = 2 * QCLIP[self.body.bin] / (2 ** self.body.bin)
                        features = feedback_features(incoming.detach())
                        actual = incoming.grad.detach().reshape(-1, FEEDBACK_WIDTH) / delta
                        gram.addmm_(features.T, features)
                        cross.addmm_(features.T, actual)
            total += loss.detach().float()
            if u is not None:
                outs.append(u)
            if capture:
                saved_hidden.append(result[2])
        if train:
            labels = targets.flatten()
            self.label_counts.scatter_add_(0, labels, torch.ones_like(labels))
        self.loss_sum = total
        if self.is_last:
            if use_feedback:
                return FeedbackLoss.apply(x, total, fit_feedback(gram, cross))
            return total
        indices = torch.stack(outs)
        x = encode(ids, targets, indices, self.body.b)
        if capture:
            x = FeedbackCodes.apply(x, torch.stack(saved_hidden), indices, self.body.enc.weight)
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
    return update

class Muon(torch.optim.Optimizer):
    def __init__(self, groups):
        super().__init__(groups, dict(lr=0.02, weight_decay=0.0, mu=0.95, aspect=True))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                if group["aspect"]:
                    update = update * max(1, p.size(-2) / p.size(-1))**0.5
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.type_as(p), alpha=-group["lr"])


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
print0("config: " + " ".join(f"{k}={globals()[k]}" for k in
       ["STAGES", "EMB", "KOUT", "BITS", "LSUB", "VE", "SEQ", "AUXNET", "AUXON", "LHR", "CH", "TRAIN_STEPS", "COOLDOWN", "LR_MUON", "LR_AUXM",
        "LR_EMB", "LR_HEAD", "LR_LHEAD", "LR_SCAL", "WD_MUON"]), console=True)
print0("="*100)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====
assert batch_size == NTOK and NS == world_size
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = nn.ModuleList([Body(i) for i in range(NS)])
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model[rank], rank, world_size).cuda()
del model
OUT_BYTES = 0 if stage_mod.is_last else msg_bytes(kouts[rank], bits[rank])   # billed size of this rank's outgoing message
EVAL_ID = 8  # eight training slots also hold the last boundary until its adjoint arrives
dist_config.pipeline_per_direction_p2p = True
if stage_mod.is_first:
    stage_in = (torch.zeros(NSEQ, SEQ_LEN, dtype=torch.int32, device=device),)
else:
    stage_in = (torch.zeros(container_numel(kouts[rank - 1], bits[rank - 1]), dtype=torch.bfloat16, device=device, requires_grad=stage_mod.is_last),
                torch.zeros(1, dtype=torch.float64, device=device, requires_grad=stage_mod.is_last))
if stage_mod.is_last:
    stage_out = (torch.zeros((), dtype=torch.float32, device=device, requires_grad=True),)
else:
    sends_feedback_codes = rank == world_size - 2
    stage_out = (torch.zeros(container_numel(kouts[rank], bits[rank]), dtype=torch.bfloat16, device=device, requires_grad=sends_feedback_codes),
                 torch.zeros(1, dtype=torch.float64, device=device, requires_grad=sends_feedback_codes))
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
_init_sched = Schedule1F1B(stage, n_microbatches=EVAL_ID + 1, loss_fn=lambda out, tgt: out, scale_grads=False)
_init_sched._initialize_stage(stage_in, {}, None)
stage.has_backward = rank >= world_size - 2


class ForwardPipe:
    """At global step k, rank r computes batch k - 2r. The last stage
    returns its selected input derivative through the native backward channel.
    On rank six that derivative is applied four steps after its forward."""
    def __init__(self, stage):
        self.stage = stage

    def step(self, k, inputs, targets):
        st, r = self.stage, rank
        batch = k - 2 * r
        slot = batch % EVAL_ID
        ops = []
        if not st.is_last and batch >= 1:
            ops += st.get_fwd_send_ops((batch - 1) % EVAL_ID)
        if not st.is_first and batch >= -1:
            ops += st.get_fwd_recv_ops((batch + 1) % EVAL_ID)
        returned = k - 2 * (world_size - 1) - 1
        if returned >= 0:
            if st.is_last:
                ops += st.get_bwd_send_ops(returned % EVAL_ID)
            elif r == world_size - 2:
                ops += st.get_bwd_recv_ops(returned % EVAL_ID)
        if ops:
            _wait_batch_p2p(_batch_p2p(ops))
        if batch < 0:
            return False
        args = (inputs,) if st.is_first else ()
        kw = dict(targets=targets) if st.is_first else {}
        out = st.forward_one_chunk(slot, args, kw, save_forward_output=False)
        if st.is_last:
            st.backward_one_chunk(slot, loss=out, last_backward=False)
        elif r == world_size - 2 and returned >= 1:
            prior = (returned - 1) % EVAL_ID
            st.backward_one_chunk(prior, last_backward=False)
            st.bwd_cache.pop(prior, None)
        return True

    @torch.no_grad()
    def evaluate(self, inputs, targets):
        """Validation: every 512-sequence batch flows through all stages on a reserved chunk id. Returns the summed loss (last stage)."""
        st = self.stage
        total = torch.zeros((), device=device)
        local = torch.zeros((), device=device)
        send = []
        stage_mod.eval()
        for i in range(inputs.size(0) // NSEQ):
            sl = slice(i * NSEQ, (i + 1) * NSEQ)
            if not st.is_first:
                _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(EVAL_ID)))
            if st.is_first:
                out = st.forward_one_chunk(EVAL_ID, (inputs[sl],), dict(targets=targets[sl]), save_forward_output=False)
            else:
                out = st.forward_one_chunk(EVAL_ID, (), {}, save_forward_output=False)
            local += stage_mod.loss_sum
            if st.is_last:
                total += out.float()
            else:
                _wait_batch_p2p(send)
                send = _batch_p2p(st.get_fwd_send_ops(EVAL_ID))
        _wait_batch_p2p(send)
        st.fwd_cache.pop(EVAL_ID, None)
        stage_mod.train()
        self.local_val = local.item() / inputs.numel()
        return total


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for trial in range(num_trials):
    stage_mod.label_counts.zero_()
    torch.manual_seed(7309 + 97 * trial + rank)


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = TRAIN_STEPS

    # initialize model parameters
    emb_p, head_p, lhead_p, scal_p, blk_p, aux_p = [], [], [], [], [], []
    for m in stage_mod.body.modules():
        if isinstance(m, Linear):
            if getattr(m, "zero", False) or m.kind in ("head", "lhead"):
                m.weight.data.zero_()
            else:
                m.weight.data.normal_(std=0.33**0.5 / m.weight.size(-1)**0.5)
            {"head": head_p, "lhead": lhead_p, "blk": blk_p, "aux": aux_p}[m.kind].append(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
                scal_p.append(m.bias)
        elif isinstance(m, nn.Embedding):
            m.weight.data.normal_()
            emb_p.append(m.weight)
        elif isinstance(m, RMSNorm):
            m.gains.data.fill_(1.0)
            scal_p.append(m.gains)
    if stage_mod.is_last:
        stage_mod.body.copy_gate.bias.data.fill_(math.log(0.05 / 0.95 * V))
    _seen = set(id(p) for p in emb_p + head_p + lhead_p + scal_p + blk_p + aux_p)
    scal_p += [p for p in stage_mod.parameters() if id(p) not in _seen]   # remaining scalars (value-embedding mix)

    # create the optimizer(s): stage-conditional groups
    adamw_groups = [dict(params=scal_p, lr=LR_SCAL)]
    if emb_p:
        adamw_groups.append(dict(params=emb_p, lr=LR_EMB))
    if head_p:
        adamw_groups.append(dict(params=head_p, lr=LR_HEAD))
    if lhead_p:
        adamw_groups.append(dict(params=lhead_p, lr=LR_LHEAD))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([dict(params=sorted(blk_p, key=lambda x: x.size(), reverse=True), lr=LR_MUON, weight_decay=WD_MUON, aspect=True),
                       dict(params=aux_p, lr=LR_AUXM, weight_decay=WD_MUON, aspect=False)])
    optimizers = [optimizer1, optimizer2]
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=COOLDOWN):
        progress = step / LR_SCHEDULE_STEPS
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
    steady_found = False
    dist.barrier()
    t0 = time.perf_counter()
    # ===== END FROZEN =====
    pipe = ForwardPipe(stage)
    prof = [0.0, 0.0]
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
            assert val_tokens % batch_size == 0
            val_loss += pipe.evaluate(val_inputs, val_targets)
            if not stage_mod.is_last:
                print(f"local val rank{rank} step:{step} loss:{pipe.local_val:.4f}", flush=True)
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
            # The timing run stops at steady state. Delete this line to run WAN_MODE=on to the end.
            if steady_found: break
            # ===== FROZEN: clock restart — do not edit between these markers =====
            # start the clock again
            simulating = WAN_MODE == "on"
            dist.barrier()
            t0 = time.perf_counter()
            # ===== END FROZEN =====

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        _t = time.perf_counter()
        active = pipe.step(step, inputs, targets)
        prof[0] += time.perf_counter() - _t
        # set optimization hyperparameters and take a step
        set_hparams(step)
        if active:
            _t = time.perf_counter()
            for opt in optimizers:
                opt.step()
            stage_mod.zero_grad(set_to_none=True)
            if PROFILE:
                torch.cuda.synchronize()
            prof[1] += time.perf_counter() - _t
        if PROFILE and step % 10 == 9:
            print(f"PROF rank{rank} step{step} pipe={prof[0]/10:.3f} opt={prof[1]/10:.3f}", flush=True)
            prof = [0.0, 0.0]
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
