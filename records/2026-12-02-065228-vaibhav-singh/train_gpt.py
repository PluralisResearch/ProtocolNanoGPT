"""
Eight local language models pass quantized context and token IDs through the
metered pipeline. The terminal stage also fits its batch of main-loss code
gradients to an affine function of the quantized codes. It sends this matrix
through the final backward link. The penultimate stage applies the fitted
gradient to the encoder projection which produced those codes, using its
saved hidden states and pre-update weights. Attention blocks alternate document-aligned partitions of up to 6,144 tokens.
The training head sums softcapped exponentials in FP32 and combines the
common gold and normalization gradients. Training uses adaptive samples averaging 9,728 rows per query, split
into exact and two frequency-sampled strata. Validation normalizes all
50,304 classes. The sliding causal copy head uses document-bounded windows of 4,096 tokens. The final three decoder
blocks remove the attention component parallel to the current value. Each
stage validates with its 32-update exponential moving average. The optimizer
processes up to four equal-sized, independent Muon matrices in a batch.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import math
from contextlib import contextmanager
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
BITS = '3,3,3,3,88,64,88'                        # early bits per coordinate; late total bits for 64 coordinates
LSUB = '1'                        # local loss on every LSUB-th sequence of a chunk (1 = all tokens)
VE = '0,0,0,0,0,64,64,0'                          # value-embedding dim per stage (0 = off)
SEQ = 2048                        # attention context length (the batch stays 524,288 tokens)
AUXNET = '256x2'                       # "widthxlayers": auxiliary blocks between the code and the local head
AUXON = '5,6'                     # stages with the auxiliary net
LHR = 256                          # local head rank when the auxiliary net is on
DECODER_WORD_STD = 1 / 128
X0 = 1                            # per-layer learnable shortcut from the stage input
TIE = 1                           # last stage: token embedding = normalised rows of its LM head
NOIN = 1                          # no norm on the input of non-first stages
NOOUT = 1                         # no norm before the code projection
CH = 128                           # sequences per compute chunk
TRAIN_STEPS = 3200
DECAY_STEPS = 3100
ATTENTION_SPAN = 6144
COPY_WINDOW = 4096
COPY_STRIDE = 512
COOLDOWN = 0.665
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

def batch_document_layout(ids):
    # The model resets document positions at the start of every compute chunk.
    # Build the same segments in bulk, keeping both sets of variable-length
    # offsets on the GPU and reading their lengths on the host once per batch.
    chunks = ids.reshape(-1, CH * SEQ_LEN)
    width = chunks.shape[1]
    index = torch.arange(width, device=ids.device, dtype=torch.int32)
    starts = torch.where(chunks == 50256, index, 0).cummax(1).values
    positions = index - starts
    phase = positions.remainder(ATTENTION_SPAN)
    masks = torch.stack((phase == 0, (positions == 0) | (phase == ATTENTION_SPAN // 2)), dim=1)
    masks = F.pad(masks, (0, 1), value=True)
    lengths = masks.sum(-1, dtype=torch.int32).flatten()
    packed = masks.flatten().nonzero().flatten().remainder(width + 1).to(torch.int32)
    boundaries = packed.split(lengths.tolist())
    return zip(positions.unbind(), boundaries[::2], boundaries[1::2])


class ConditionalForecast(nn.Module):
    """A normalized two-step training head, conditioned on the intervening word."""
    def __init__(self, context_width, vocab_size, hidden=64):
        super().__init__()
        assert vocab_size % 128 == 0
        self.rows = vocab_size // 128
        self.lexical_width = min(context_width, hidden)
        self.context = Linear(context_width, hidden, bias=False, kind="aux")
        self.word = Linear(self.lexical_width, hidden, bias=False, kind="aux")
        self.root = Linear(hidden, self.rows, bias=True, kind="aux")
        self.group = nn.Embedding(self.rows, hidden)
        self.leaf = Linear(hidden, 128, bias=True, kind="aux")

    def raw_scores(self, features, intervening, group, main_head):
        # Only this training loss sees the intervening ground-truth token.
        token = F.embedding(intervening, main_head.weight[:, :self.lexical_width]).type_as(features)
        token = F.rms_norm(token, (self.lexical_width,), eps=1e-5)
        u = self.context(features) + self.word(token)
        u = F.rms_norm(u, (u.size(-1),), eps=1e-5)
        root = softcap(self.root(u))
        embedding = self.group(group).type_as(u)
        leaf_state = F.rms_norm(u + .25 * embedding, (u.size(-1),), eps=1e-5)
        return root, softcap(self.leaf(leaf_state))

    def forward(self, features, ids, targets, head):
        second = targets[:, 1:]
        group = second // 128
        root, leaf = self.raw_scores(features[:, :-1], targets[:, :-1], group, head)
        first_loss = root.logsumexp(-1) - root.gather(-1, group[...,None]).squeeze(-1)
        local_loss = leaf.logsumexp(-1) - leaf.gather(-1, (second % 128)[...,None]).squeeze(-1)
        return ((first_loss + local_loss) * (ids[:, 1:] != 50256)).sum()


def preceding_key_components(k, positions):
    """Carry the final quarter of each key forward one token inside the document."""
    prefix, tail = k.split((3 * k.size(-1) // 4, k.size(-1) // 4), dim=-1)
    previous = F.pad(tail[:, :-1], (0, 0, 0, 0, 1, 0))
    previous = previous * (positions != 0)[None, :, None, None].to(k.dtype)
    return torch.cat((prefix, previous), dim=-1)


@torch.library.custom_op("packed_document_attention::forward", mutates_args=())
def packed_attention_forward(q: Tensor, k: Tensor, v: Tensor, offsets: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    offsets = F.pad(offsets, (0, (1 - offsets.numel()) % 256), value=q.size(0))
    result = torch.ops.aten._cudnn_attention_forward(
        query=q, key=k, value=v, attn_bias=None, cum_seq_q=offsets, cum_seq_k=offsets,
        max_q=ATTENTION_SPAN, max_k=ATTENTION_SPAN, compute_log_sumexp=True,
        dropout_p=0., is_causal=True, return_debug_mask=False, scale=0.12)
    return result[0], result[1], result[6], result[7]


@packed_attention_forward.register_fake
def _(q, k, v, offsets):
    lse = q.new_empty((q.size(1), q.size(0)), dtype=torch.float32)
    return torch.empty_like(q), lse, q.new_empty((), dtype=torch.int64), q.new_empty((), dtype=torch.int64)


@torch.library.custom_op("packed_document_attention::backward", mutates_args=())
def packed_attention_backward(dy: Tensor, q: Tensor, k: Tensor, v: Tensor, out: Tensor,
                              lse: Tensor, offsets: Tensor, seed: Tensor, counter: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    offsets = F.pad(offsets, (0, (1 - offsets.numel()) % 256), value=q.size(0))
    return torch.ops.aten._cudnn_attention_backward(
        grad_out=dy.contiguous(), query=q, key=k, value=v, out=out, logsumexp=lse,
        philox_seed=seed, philox_offset=counter, attn_bias=None, cum_seq_q=offsets, cum_seq_k=offsets,
        max_q=ATTENTION_SPAN, max_k=ATTENTION_SPAN, dropout_p=0., is_causal=True, scale=0.12)


@packed_attention_backward.register_fake
def _(dy, q, k, v, out, lse, offsets, seed, counter):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


class PackedDocumentAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, offsets):
        out, lse, seed, counter = packed_attention_forward(q, k, v, offsets)
        ctx.save_for_backward(q, k, v, out, lse, offsets, seed, counter)
        return out

    @staticmethod
    def backward(ctx, dy):
        dq, dk, dv = packed_attention_backward(dy, *ctx.saved_tensors)
        return dq, dk, dv, None


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128, ve=False):
        super().__init__()
        if ve:
            self.lam = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.exclude_self = False
        self.left_window = -1
        self.use_preceding_key = False
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.proj.zero = True
        self.rotary = Rotary(head_dim)
        self.position_table = None

    def forward(self, x: Tensor, offsets, positions, ve=None):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        fused_shift = (self.use_preceding_key and self.training and self.position_table is not None
                       and q.is_cuda and q.dtype == torch.bfloat16)
        if self.use_preceding_key and not fused_shift:
            k = preceding_key_components(k, positions)
        v = self.v(x)
        if self.exclude_self and ve is not None:
            v = v + ve * self.word_value_gain.flatten().type_as(v)
        elif ve is not None:               # token value embedding mixed into the attention values
            lam = self.lam.type_as(x)
            v = lam[0] * v + lam[1] * ve
        v = v.view(B, T, self.num_heads, self.head_dim)
        if fused_shift:
            q,k=PairedQKRotary.apply(q.reshape(-1,self.num_heads,self.head_dim),
                                    k.reshape(-1,self.num_heads,self.head_dim),positions,
                                    self.position_table)
        else:
            q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
            q, k = self.rotary(q, positions), self.rotary(k, positions)
        q, k, v = [t.reshape(B * T, self.num_heads, self.head_dim).contiguous()
                   for t in (q, k, v)]
        if self.left_window == -1 and self.training and q.is_cuda and q.dtype == torch.bfloat16 and self.num_heads in (2, 3, 6):
            y = PackedDocumentAttention.apply(q, k, v, offsets)
        else:
            y = varlen_attn(q, k, v, offsets, offsets, ATTENTION_SPAN, ATTENTION_SPAN, scale=0.12, window_size=(self.left_window, 0))
        if (self.exclude_self and self.training and y.is_cuda and y.dtype == torch.bfloat16
                and y.size(-1) == 128 and y.is_contiguous() and v.is_contiguous()):
            y = FusedValueProjection.apply(y, v)
        elif self.exclude_self:
            attended, current = y.float(), v.float()
            projection = (attended * current).sum(-1, keepdim=True)
            projection = projection / current.square().sum(-1, keepdim=True).clamp_min(1e-8)
            y = (attended - projection * current).to(y.dtype)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

import triton
import triton.language as tl

@triton.jit
def _value_projection(Y,V,G,O,DV,ROWS:tl.constexpr,D:tl.constexpr,B:tl.constexpr,BACK:tl.constexpr):
    r=tl.program_id(0)*B+tl.arange(0,B)
    ix=r[:,None]*D+tl.arange(0,D)[None,:]
    mask=r[:,None]<ROWS
    y=tl.load(Y+ix,mask,0).to(tl.float32)
    v=tl.load(V+ix,mask,0).to(tl.float32)
    norm=tl.sum(v*v,1)
    den=tl.maximum(norm,1.e-8)
    a=tl.sum(y*v,1)/den
    if BACK:
        g=tl.load(G+ix,mask,0).to(tl.float32)
        coeff=tl.sum(g*v,1)/den
        dy=g-coeff[:,None]*v
        dv=-a[:,None]*g-coeff[:,None]*y+tl.where(norm>=1.e-8,2*a*coeff,0.)[:,None]*v
        tl.store(O+ix,dy,mask)
        tl.store(DV+ix,dv,mask)
    else:
        tl.store(O+ix,y-a[:,None]*v,mask)


class FusedValueProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, v):
        width = y.size(-1)
        rows = y.numel() // width
        out = torch.empty_like(y)
        _value_projection[(triton.cdiv(rows, 4),)](
            y, v, y, out, out, rows, width, 4, False, enable_fp_fusion=False)
        ctx.save_for_backward(y, v)
        return out

    @staticmethod
    def backward(ctx, grad):
        y, v = ctx.saved_tensors
        width = y.size(-1)
        rows = y.numel() // width
        dy, dv = torch.empty_like(y), torch.empty_like(v)
        _value_projection[(triton.cdiv(rows, 4),)](
            y, v, grad.contiguous(), dy, dv, rows, width, 4, True, enable_fp_fusion=False)
        return dy, dv

@triton.jit
def _fp8_rows_columns(X, R, T, EXTRA, SUMS, SCALE, M: tl.constexpr, N: tl.constexpr,
                      MODE: tl.constexpr, DERIVATIVE: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    rows = tl.program_id(0)*BR + tl.arange(0,BR)
    cols = tl.program_id(1)*BC + tl.arange(0,BC)
    ix = rows[:,None]*N + cols[None,:]
    valid = (rows[:,None] < M) & (cols[None,:] < N)
    value = tl.load(X+ix,valid,other=0.).to(tl.float32)
    if MODE == 1:
        value = tl.maximum(value,0.)
        value = value*value
    elif MODE == 2:
        pre = tl.load(EXTRA+ix,valid,other=0.).to(tl.float32)
        value = value * (2 * tl.maximum(pre,0.))
    inv = 1. / tl.load(SCALE)
    if DERIVATIVE:
        tl.store(SUMS+tl.program_id(0)*N+cols,tl.sum(value,axis=0),cols<N)
        q = tl.minimum(57344.,tl.maximum(-57344.,value*inv)).to(tl.float8e5)
    else:
        q = tl.minimum(448.,tl.maximum(-448.,value*inv)).to(tl.float8e4nv)
    tl.store(R+ix,q,valid)
    tl.store(T+cols[:,None]*M+rows[None,:],tl.trans(q),tl.trans(valid))


def dual_fp8_layout(value, scale, mode=0, derivative=False, extra=None):
    value = value.contiguous()
    m,n = value.shape
    dtype = torch.float8_e5m2 if derivative else torch.float8_e4m3fn
    rows = torch.empty((m,n),dtype=dtype,device=value.device)
    transposed = torch.empty((n,m),dtype=dtype,device=value.device)
    # These are the three full-token activations checked for byte-exact FP8 transposition on H100.
    br, bc, warps = (64, 256, 8) if m == 131072 and n in (768, 2752, 3072) else (32, 64, 4)
    sums = torch.empty((triton.cdiv(m,br),n),device=value.device,dtype=torch.float32) if derivative else value
    _fp8_rows_columns[(triton.cdiv(m,br),triton.cdiv(n,bc))](
        value,rows,transposed,extra if extra is not None else value,sums,scale,
        m,n,mode,derivative,br,bc,num_warps=warps)
    return (rows,transposed,sums.sum(0)) if derivative else (rows,transposed)


@torch.library.custom_op("protocol_fp8_mlp::forward", mutates_args=())
def compiled_fp8_forward(x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor,
                         sx: Tensor, sh: Tensor, sw1: Tensor, sw2: Tensor) -> tuple[Tensor,Tensor,Tensor,Tensor]:
    xf,xt = dual_fp8_layout(x,sx)
    pre = torch._scaled_mm(xf,w1.T,sx,sw1,bias=b1,out_dtype=torch.bfloat16,use_fast_accum=True)
    h,ht = dual_fp8_layout(pre,sh,mode=1)
    out = torch._scaled_mm(h,w2.T,sh,sw2,bias=b2,out_dtype=torch.bfloat16,use_fast_accum=True)
    return out,xt,pre,ht


@compiled_fp8_forward.register_fake
def _(x,w1,b1,w2,b2,sx,sh,sw1,sw2):
    n,d=x.shape
    h=w1.shape[0]
    return (x.new_empty((n,w2.shape[0]),dtype=torch.bfloat16),
            x.new_empty((d,n),dtype=torch.float8_e4m3fn),
            x.new_empty((n,h),dtype=torch.bfloat16),
            x.new_empty((h,n),dtype=torch.float8_e4m3fn))


@torch.library.custom_op("protocol_fp8_mlp::backward", mutates_args=())
def compiled_fp8_backward(dy: Tensor, xt: Tensor, pre: Tensor, ht: Tensor, wt1: Tensor,
                          wt2: Tensor, sx: Tensor, sh: Tensor, sg: Tensor, sw1: Tensor,
                          sw2: Tensor) -> tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
    grad,gt,db2 = dual_fp8_layout(dy,sg,derivative=True)
    dw2 = torch._scaled_mm(gt,ht.T,sg,sh,out_dtype=torch.float32,use_fast_accum=False)
    dh = torch._scaled_mm(grad,wt2.T,sg,sw2,out_dtype=torch.bfloat16,use_fast_accum=False)
    dr,dt,db1 = dual_fp8_layout(dh,sg,mode=2,derivative=True,extra=pre)
    dx = torch._scaled_mm(dr,wt1.T,sg,sw1,out_dtype=torch.bfloat16,use_fast_accum=False)
    dw1 = torch._scaled_mm(dt,xt.T,sg,sx,out_dtype=torch.float32,use_fast_accum=False)
    return dx,dw1,db1,dw2,db2


@compiled_fp8_backward.register_fake
def _(dy,xt,pre,ht,wt1,wt2,sx,sh,sg,sw1,sw2):
    return (dy.new_empty((dy.shape[0],xt.shape[0]),dtype=torch.bfloat16),
            dy.new_empty((pre.shape[1],xt.shape[0]),dtype=torch.float32),
            dy.new_empty((pre.shape[1],),dtype=torch.float32),
            dy.new_empty((dy.shape[1],pre.shape[1]),dtype=torch.float32),
            dy.new_empty((dy.shape[1],),dtype=torch.float32))


@triton.jit
def _headwise_rotation(A, DA, OUT, tokens, heads: tl.constexpr, input_stride: tl.constexpr,
                       cosine, sine, BACK: tl.constexpr, valid, dims: tl.constexpr, rid, fid, SHIFT: tl.constexpr, pos, next_pos):
    token = rid // heads
    head = rid % heads
    ix = token[:,None]*input_stride + head[:,None]*dims + fid[None,:]
    mask = valid[:,None]
    a = tl.load(A + ix, mask, other=0.).to(tl.float32)
    if SHIFT:
        moved = fid[None,:] >= dims//4
        address = ix + dims//2 - tl.where(moved, input_stride, 0)
        b = tl.load(A + address, mask & (~moved | ((pos[:,None] != 0) & (token[:,None] > 0))), other=0.).to(tl.float32)
    else:
        b = tl.load(A + ix + dims//2, mask, other=0.).to(tl.float32)
    r = tl.rsqrt(tl.sum(a*a+b*b,axis=1)/dims + 1.1920928955078125e-7)
    n1, n2 = a*r[:,None], b*r[:,None]
    if BACK:
        dense_ix = rid[:,None]*dims + fid[None,:]
        du = tl.load(DA+dense_ix,mask,other=0.).to(tl.float32)
        dv = tl.load(DA+dense_ix+dims//2,mask,other=0.).to(tl.float32)
        g1 = (du*cosine - dv*sine).to(tl.bfloat16).to(tl.float32)
        g2 = (du*sine + dv*cosine).to(tl.bfloat16).to(tl.float32)
        dot = tl.sum(n1*g1+n2*g2,axis=1)/dims
        y1 = r[:,None]*(g1-n1*dot[:,None])
        y2 = r[:,None]*(g2-n2*dot[:,None])
    else:
        u = n1.to(tl.bfloat16).to(tl.float32)
        v = n2.to(tl.bfloat16).to(tl.float32)
        y1 = u*cosine + v*sine
        y2 = v*cosine - u*sine
    out_ix = rid[:,None]*dims + fid[None,:]
    tl.store(OUT+out_ix,y1,mask)
    if SHIFT and BACK:
        tl.store(OUT+out_ix+dims//2, y2, mask & ~moved)
        tl.store(OUT+out_ix+dims//2-heads*dims, y2, mask & moved & (pos[:,None] != 0) & (token[:,None] > 0))
        tl.store(OUT+out_ix+dims//2, 0., mask & moved & (next_pos[:,None] == 0))
    else:
        tl.store(OUT+out_ix+dims//2,y2,mask)


@triton.jit
def _paired_qk_rotary(Q,K,DQ,DK,YQ,YK,POSITIONS,TABLE,
                      TOKENS:tl.constexpr,HEADS:tl.constexpr,DIM:tl.constexpr,
                      QS:tl.constexpr,KS:tl.constexpr,BACK:tl.constexpr,ROWS:tl.constexpr):
    rid = tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    fid = tl.arange(0,DIM//2)
    valid = rid < TOKENS*HEADS
    pos = tl.load(POSITIONS+rid//HEADS,valid,other=0)
    # Only the first quarter of a head has nonzero angular frequencies.
    addr = 2*(pos[:,None]*(DIM//4)+fid[None,:])
    mask = valid[:,None] & (fid[None,:] < DIM//4)
    cosine = tl.load(TABLE+addr, mask, other=1.)
    sine = tl.load(TABLE+addr+1, mask, other=0.)
    if BACK:
        next_pos = tl.load(POSITIONS + rid//HEADS + 1, rid//HEADS+1<TOKENS, other=0)
    else:
        next_pos = pos
    _headwise_rotation(Q,DQ,YQ,TOKENS,HEADS,QS,cosine,sine,BACK,valid,DIM,rid,fid,False,pos,next_pos)
    _headwise_rotation(K,DK,YK,TOKENS,HEADS,KS,cosine,sine,BACK,valid,DIM,rid,fid,True,pos,next_pos)


def _launch_rotary(q,k,dq,dk,positions,table,back):
    tokens, heads, dim = q.shape
    out_q = q.new_empty(q.shape)
    out_k = k.new_empty(k.shape)
    _paired_qk_rotary[(triton.cdiv(tokens*heads,16),)](
        q,k,dq,dk,out_q,out_k,positions,table,tokens,heads,dim,
        q.stride(0),k.stride(0),back,16,num_warps=4,enable_fp_fusion=False)
    return out_q,out_k


@torch.library.custom_op("protocol_qk_rotary::forward", mutates_args=())
def fused_qk(q:Tensor,k:Tensor,positions:Tensor,table:Tensor) -> tuple[Tensor,Tensor]:
    return _launch_rotary(q,k,q,k,positions,table,False)


@fused_qk.register_fake
def _(q,k,positions,table):
    return q.new_empty(q.shape),k.new_empty(k.shape)


@torch.library.custom_op("protocol_qk_rotary::backward", mutates_args=())
def fused_qk_vjp(q:Tensor,k:Tensor,dq:Tensor,dk:Tensor,positions:Tensor,table:Tensor) -> tuple[Tensor,Tensor]:
    return _launch_rotary(q,k,dq.contiguous(),dk.contiguous(),positions,table,True)


@fused_qk_vjp.register_fake
def _(q,k,dq,dk,positions,table):
    return q.new_empty(q.shape),k.new_empty(k.shape)


class PairedQKRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,positions,table):
        ctx.save_for_backward(q,k,positions,table)
        return fused_qk(q,k,positions,table)

    @staticmethod
    def backward(ctx,dq,dk):
        q,k,positions,table=ctx.saved_tensors
        dq,dk=fused_qk_vjp(q,k,dq,dk,positions,table)
        return dq,dk,None,None


@torch.no_grad()
def make_rotary_table(rotary,width):
    freq=rotary.angular_freq[:rotary.angular_freq.numel()//2]
    positions=torch.arange(width,device=freq.device,dtype=torch.float32)
    angle=positions[:,None]*freq
    return torch.stack((angle.cos(),angle.sin()),dim=-1).contiguous()


class CachedFP8MLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2, cache):
        a,at,b,bt,sx,sh,sg,sa,sb,bias1,bias2 = cache
        flat = x.reshape(-1,x.size(-1))
        out,xt,pre,ht = compiled_fp8_forward(flat,a,bias1,b,bias2,sx,sh,sa,sb)
        ctx.save_for_backward(xt,pre,ht,at,bt,sx,sh,sg,sa,sb)
        ctx.input_shape,ctx.width = x.shape,w1.shape[0]
        return out.reshape(*x.shape[:-1],w2.shape[0])

    @staticmethod
    def backward(ctx, dy):
        dx,dw1,db1,dw2,db2 = compiled_fp8_backward(dy.reshape(-1,dy.size(-1)).contiguous(),*ctx.saved_tensors)
        h=ctx.width
        return dx.reshape(ctx.input_shape),dw1[:h],db1[:h],dw2[:,:h],db2,None


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float):
        super().__init__()
        hdim = int(ratio * dim)
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.fp8_scales = self.fp8_weights = None
        self.fp8_hidden_scale = 1.
        self.proj.zero = True

    @torch.no_grad()
    def prepare_fp8_weights(self):
        w1,b1,w2,b2 = self.fc.weight,self.fc.bias,self.proj.weight,self.proj.bias
        pad = (-w1.size(0)) % 64
        if pad:
            w1 = F.pad(w1,(0,0,0,pad))
            b1 = F.pad(b1,(0,pad))
            w2 = F.pad(w2,(0,pad))
        sa = (w1.abs().amax()/448.).clamp_min(1.e-10)
        sb = (w2.abs().amax()/448.).clamp_min(1.e-10)
        a,at = dual_fp8_layout(w1,sa)
        b,bt = dual_fp8_layout(w2,sb)
        if self.fp8_scales is None:
            self.fp8_scales = tuple(w1.new_tensor(s,dtype=torch.float32) for s in (1/16,self.fp8_hidden_scale,1/64))
        self.fp8_weights = (a,at,b,bt,*self.fp8_scales,sa,sb,b1.bfloat16(),b2.bfloat16())

    def forward(self, x: Tensor):
        if self.training and torch.is_grad_enabled() and self.fp8_weights is not None and x.is_cuda:
            return CachedFP8MLP.apply(x,self.fc.weight,self.fc.bias,self.proj.weight,self.proj.bias,self.fp8_weights)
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


@triton.jit
def _head_weight_rows(W, OUT, SCALE, N:tl.constexpr, TILE:tl.constexpr):
    i = tl.program_id(0)*TILE+tl.arange(0,TILE)
    v = tl.load(W+i,i<N,other=0.).to(tl.float32)/tl.load(SCALE)
    tl.store(OUT+i,tl.minimum(448.,tl.maximum(-448.,v)).to(tl.float8e4nv),i<N)


@torch.no_grad()
def prepare_word_cache(head, activation_scale=1/16):
    weight = head.weight
    scale = (weight.abs().amax()/448.).clamp_min(1.e-10)
    q = torch.empty_like(weight,dtype=torch.float8_e4m3fn)
    _head_weight_rows[(triton.cdiv(weight.numel(),1024),)](weight,q,scale,weight.numel(),1024)
    head.word_cache = (q,scale,weight.new_tensor(activation_scale),weight.new_tensor(1/4096))


@triton.jit
def _head_common_stats(RAW,COL,Z,GOLD,INV,K:tl.constexpr,TILE:tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0,TILE)
    r = tl.load(RAW+row*K+c,c<K,other=0.).to(tl.float32)
    score = 15*r*tl.rsqrt(r*r+225.)
    mass = tl.sum(tl.where(c<K,tl.exp(score),0.),axis=0)
    choice = tl.load(COL+row)
    selected = tl.load(RAW+row*K+choice).to(tl.float32)
    tl.store(GOLD+row,15*selected*tl.rsqrt(selected*selected+225.))
    tl.store(Z+row,tl.log(mass))
    tl.store(INV+row,1./mass)


@triton.jit
def _head_common_grad(RAW,COL,INV,DZ,DG,SCALE,ROW,TRANS,PART,N:tl.constexpr,K:tl.constexpr,
                      BR:tl.constexpr,BC:tl.constexpr):
    r = tl.program_id(0)*BR+tl.arange(0,BR)
    c = tl.program_id(1)*BC+tl.arange(0,BC)
    ix = r[:,None]*K+c[None,:]
    valid = (r[:,None]<N)&(c[None,:]<K)
    raw = tl.load(RAW+ix,valid,other=0.).to(tl.float32)
    inv = tl.rsqrt(raw*raw+225.)
    selected = tl.load(COL+r,r<N,other=-1)
    dz = tl.load(DZ+r,r<N,other=0.)*tl.load(INV+r,r<N,other=0.)
    dg = tl.load(DG+r,r<N,other=0.)
    q = tl.exp(15.*raw*inv)*dz[:,None]+tl.where(c[None,:]==selected[:,None],dg[:,None],0.)
    slope = 15.*inv
    grad = tl.where(valid,q*slope*slope*slope,0.)
    tl.store(PART+tl.program_id(0)*K+c,tl.sum(grad,axis=0),c<K)
    f8 = tl.minimum(57344.,tl.maximum(-57344.,grad/tl.load(SCALE))).to(tl.float8e5)
    tl.store(ROW+ix,f8,valid)
    tl.store(TRANS+c[:,None]*N+r[None,:],tl.trans(f8),tl.trans(valid))


@torch.library.custom_op("protocol_fp8_head::terms", mutates_args=())
def fp8_common_terms(x:Tensor, word:Tensor, bias:Tensor, col:Tensor, sx:Tensor, sw:Tensor) -> tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
    xf,xt = dual_fp8_layout(x,sx)
    raw = torch._scaled_mm(xf,word.T,sx,sw,bias=bias,out_dtype=torch.bfloat16,use_fast_accum=True)
    n,k = raw.shape
    terms = [torch.empty(n,device=x.device,dtype=torch.float32) for _ in range(3)]
    z,gold,inverse = terms
    _head_common_stats[(n,)](raw,col,z,gold,inverse,k,triton.next_power_of_2(k),num_warps=8)
    return z,gold,inverse,raw,xt


@fp8_common_terms.register_fake
def _(x,word,bias,col,sx,sw):
    n,d = x.shape
    z = x.new_empty(n,dtype=torch.float32)
    return (z,torch.empty_like(z),torch.empty_like(z),x.new_empty((n,word.size(0)),dtype=torch.bfloat16),
            x.new_empty((d,n),dtype=torch.float8_e4m3fn))


@torch.library.custom_op("protocol_fp8_head::derivatives", mutates_args=())
def fp8_common_derivatives(raw:Tensor, xt:Tensor, wt:Tensor, col:Tensor, inverse:Tensor, dz:Tensor,
                           dg:Tensor,sx:Tensor,sw:Tensor,sg:Tensor) -> tuple[Tensor,Tensor,Tensor]:
    n,k = raw.shape
    row = torch.empty((n,k),dtype=torch.float8_e5m2,device=raw.device)
    trans = torch.empty((k,n),dtype=torch.float8_e5m2,device=raw.device)
    br,bc,warps = (64,128,8) if (n,k)==(131072,8192) else (32,64,4)
    sums = torch.empty((triton.cdiv(n,br),k),device=raw.device)
    _head_common_grad[(triton.cdiv(n,br),triton.cdiv(k,bc))](raw,col,inverse,dz.contiguous(),dg.contiguous(),
                                    sg,row,trans,sums,n,k,br,bc,num_warps=warps)
    dx = torch._scaled_mm(row,wt.T,sg,sw,out_dtype=torch.bfloat16,use_fast_accum=False)
    dw = torch._scaled_mm(trans,xt.T,sg,sx,out_dtype=torch.float32,use_fast_accum=False)
    return dx,dw,sums.sum(0)


@fp8_common_derivatives.register_fake
def _(raw,xt,wt,col,inverse,dz,dg,sx,sw,sg):
    return (raw.new_empty((raw.size(0),xt.size(0)),dtype=torch.bfloat16),
            raw.new_empty((raw.size(1),xt.size(0)),dtype=torch.float32),
            raw.new_empty((raw.size(1),),dtype=torch.float32))


class FP8CommonHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master_weight, master_bias, ids, column, cache):
        q,sw,sx,sg = cache
        # Gather the master head's quantized rows in the sampled class order.
        rows = q.view(torch.uint8).index_select(0,ids).view(torch.float8_e4m3fn)
        columns = rows.T.contiguous()
        b = master_bias.index_select(0,ids).to(x.dtype)
        z,g,inverse,raw,xt = fp8_common_terms(x.contiguous(),rows,b,column,sx,sw)
        ctx.save_for_backward(raw,xt,columns,column,inverse,ids,sx,sw,sg)
        ctx.shape,ctx.master_dtype = master_weight.shape,master_weight.dtype
        return z,g

    @staticmethod
    def backward(ctx, dz, dg):
        raw,xt,wt,col,inverse,ids,sx,sw,sg = ctx.saved_tensors
        dx,selected,bias = fp8_common_derivatives(raw,xt,wt,col,inverse,dz,dg,sx,sw,sg)
        dw = torch.zeros(ctx.shape,device=raw.device,dtype=ctx.master_dtype)
        db = torch.zeros(ctx.shape[0],device=raw.device,dtype=ctx.master_dtype)
        dw.index_copy_(0,ids,selected.to(dw.dtype))
        db.index_copy_(0,ids,bias.to(db.dtype))
        return dx,dw,db,None,None,None


class CommonClassStatistics(torch.autograd.Function):
    """Return the common-class log partition and selected logit with one raw gradient."""
    @staticmethod
    def forward(ctx, raw, column):
        scores = softcap(raw)
        # Softcapping confines every logit to [-15, 15]. Even the largest
        # legal vocabulary sum fits in FP32 without subtracting a row max.
        mass = scores.exp().sum(-1)
        selected = scores.gather(-1, column[:, None]).squeeze(-1)
        ctx.save_for_backward(raw, column, mass.reciprocal())
        return mass.log(), selected

    @staticmethod
    def backward(ctx, dz, dselected):
        raw, column, inverse_mass = ctx.saved_tensors
        r = raw.float()
        inv = (r.square() + 225.).rsqrt()
        probability = (15. * r * inv).exp() * inverse_mass[:, None]
        columns = torch.arange(r.size(-1), device=r.device)
        derivative = dz[:, None] * probability + dselected[:, None] * (columns == column[:, None])
        return (derivative * (15. * inv).pow(3)).type_as(raw), None


class CappedTailStatistics(torch.autograd.Function):
    """Sum the two sampled tails and exact gold term in the positive domain."""
    @staticmethod
    def forward(ctx, raw, gold, column, near_shift, far_shift, near_sample):
        columns = torch.arange(raw.size(-1), device=raw.device)
        # Apply the exclusion before reducing. A large sampled gold logit
        # can otherwise swallow the rest of the tail through cancellation.
        terms = softcap(raw).exp().masked_fill(columns == column[:, None], 0.)
        near_weight = near_shift.exp()
        far_weight = far_shift.exp()
        gold_mass = gold.exp()
        mass = (terms[:, :near_sample].sum(-1) * near_weight
                + terms[:, near_sample:].sum(-1) * far_weight + gold_mass)
        ctx.save_for_backward(raw, column, near_weight, far_weight, gold_mass, mass.reciprocal())
        ctx.near_sample = near_sample
        return mass.log()

    @staticmethod
    def backward(ctx, derivative):
        raw, column, near_weight, far_weight, gold_mass, inverse_mass = ctx.saved_tensors
        columns = torch.arange(raw.size(-1), device=raw.device)
        scale = derivative * inverse_mass
        weights = torch.where(columns < ctx.near_sample,
                              (scale * near_weight)[:, None], (scale * far_weight)[:, None])
        r = raw.float()
        inv = (r.square() + 225.).rsqrt()
        grad = (15. * r * inv).exp() * weights * (15. * inv).pow(3)
        grad = grad.masked_fill(columns == column[:, None], 0.)
        return grad.type_as(raw), scale * gold_mass, None, None, None, None


@triton.jit
def _sampled_tail_mass(RAW, COL, NEAR, FAR, GOLD, Z, INV, K: tl.constexpr,
                       MID: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, TILE)
    raw = tl.load(RAW + row * K + c, c < K, other=0.).to(tl.float32)
    selected = tl.load(COL + row)
    weight = tl.where(c < MID, tl.load(NEAR + row), tl.load(FAR + row))
    soft = 15. * raw * tl.rsqrt(raw * raw + 225.)
    negative = tl.where((c < K) & (c != selected), tl.exp(soft) * weight, 0.)
    mass = tl.sum(negative, axis=0) + tl.load(GOLD + row)
    tl.store(Z + row, tl.log(mass))
    tl.store(INV + row, 1. / mass)


@triton.jit
def _sampled_tail_grad(RAW, COL, NEAR, FAR, INV, DZ, SCALE, ROW, TRANS, PART,
                       N: tl.constexpr, K: tl.constexpr, MID: tl.constexpr,
                       BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    idx = r[:, None] * K + c[None, :]
    valid = (r[:, None] < N) & (c[None, :] < K)
    raw = tl.load(RAW + idx, valid, other=0.).to(tl.float32)
    inv = tl.rsqrt(raw * raw + 225.)
    col = tl.load(COL + r, r < N, other=-1)
    upstream = tl.load(DZ + r, r < N, other=0.) * tl.load(INV + r, r < N, other=0.)
    near = tl.load(NEAR + r, r < N, other=0.)
    far = tl.load(FAR + r, r < N, other=0.)
    weight = tl.where(c[None, :] < MID, near[:, None], far[:, None])
    slope = 15. * inv
    grad = tl.exp(15. * raw * inv) * weight * upstream[:, None] * slope * slope * slope
    grad = tl.where(valid & (c[None, :] != col[:, None]), grad, 0.)
    tl.store(PART + tl.program_id(0) * K + c, tl.sum(grad, axis=0), c < K)
    fp8 = tl.minimum(57344., tl.maximum(-57344., grad / tl.load(SCALE))).to(tl.float8e5)
    tl.store(ROW + idx, fp8, valid)
    tl.store(TRANS + c[:, None] * N + r[None, :], tl.trans(fp8), tl.trans(valid))


@torch.library.custom_op("protocol_sampled_tail::terms", mutates_args=())
def tail_fp8_terms(x: Tensor, word: Tensor, bias: Tensor, col: Tensor, near: Tensor, far: Tensor,
                   gold: Tensor, sx: Tensor, sw: Tensor, mid: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    xf, xt = dual_fp8_layout(x, sx)
    raw = torch._scaled_mm(xf, word.T, sx, sw, bias=bias, out_dtype=torch.bfloat16, use_fast_accum=True)
    n, k = raw.shape
    z = torch.empty(n, device=x.device, dtype=torch.float32)
    inverse = torch.empty_like(z)
    _sampled_tail_mass[(n,)](raw, col, near, far, gold, z, inverse, k, mid, triton.next_power_of_2(k),
                              num_warps=8)
    return z, inverse, raw, xt


@tail_fp8_terms.register_fake
def _(x, word, bias, col, near, far, gold, sx, sw, mid):
    n, d = x.shape
    z = x.new_empty(n, dtype=torch.float32)
    return z, torch.empty_like(z), x.new_empty((n, word.size(0)), dtype=torch.bfloat16), x.new_empty((d, n), dtype=torch.float8_e4m3fn)


@torch.library.custom_op("protocol_sampled_tail::derivatives", mutates_args=())
def tail_fp8_derivatives(raw: Tensor, xt: Tensor, wt: Tensor, col: Tensor, near: Tensor, far: Tensor,
                         inverse: Tensor, dz: Tensor, sx: Tensor, sw: Tensor, sg: Tensor,
                         mid: int) -> tuple[Tensor, Tensor, Tensor]:
    n, k = raw.shape
    br, bc = 64, 128
    row = torch.empty((n, k), dtype=torch.float8_e5m2, device=raw.device)
    trans = torch.empty((k, n), dtype=torch.float8_e5m2, device=raw.device)
    sums = torch.empty((triton.cdiv(n, br), k), device=raw.device, dtype=torch.float32)
    _sampled_tail_grad[(triton.cdiv(n, br), triton.cdiv(k, bc))](
        raw, col, near, far, inverse, dz.contiguous(), sg, row, trans, sums,
        n, k, mid, br, bc, num_warps=8)
    dx = torch._scaled_mm(row, wt.T, sg, sw, out_dtype=torch.bfloat16, use_fast_accum=False)
    dw = torch._scaled_mm(trans, xt.T, sg, sx, out_dtype=torch.float32, use_fast_accum=False)
    return dx, dw, sums.sum(0)


@tail_fp8_derivatives.register_fake
def _(raw, xt, wt, col, near, far, inverse, dz, sx, sw, sg, mid):
    return (raw.new_empty((raw.size(0), xt.size(0)), dtype=torch.bfloat16),
            raw.new_empty((raw.size(1), xt.size(0)), dtype=torch.float32),
            raw.new_empty((raw.size(1),), dtype=torch.float32))


class FP8SampledTail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master_weight, master_bias, ids, col, rare_gold, near_shift, far_shift, mid, cache):
        quantized, sw, sx, sg = cache
        word = quantized.view(torch.uint8).index_select(0, ids).view(torch.float8_e4m3fn)
        bias = master_bias.index_select(0, ids).to(x.dtype)
        near, far, gold = near_shift.exp(), far_shift.exp(), rare_gold.exp()
        z, inverse, raw, xt = tail_fp8_terms(x.contiguous(), word, bias, col, near, far, gold, sx, sw, mid)
        ctx.save_for_backward(raw, xt, word.T.contiguous(), col, near, far, gold, inverse, ids, sx, sw, sg)
        ctx.shape, ctx.master_dtype, ctx.mid = master_weight.shape, master_weight.dtype, mid
        return z

    @staticmethod
    def backward(ctx, dz):
        raw, xt, wt, col, near, far, gold, inverse, ids, sx, sw, sg = ctx.saved_tensors
        dx, selected, bias = tail_fp8_derivatives(raw, xt, wt, col, near, far, inverse, dz, sx, sw, sg, ctx.mid)
        dw = torch.zeros(ctx.shape, device=raw.device, dtype=ctx.master_dtype)
        db = torch.zeros(ctx.shape[0], device=raw.device, dtype=ctx.master_dtype)
        dw.index_copy_(0, ids, selected.to(dw.dtype))
        db.index_copy_(0, ids, bias.to(db.dtype))
        return dx, dw, db, None, None, dz * inverse * gold, None, None, None, None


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
    if x.is_cuda and getattr(head, "word_cache", None) is not None:
        return FP8SampledTail.apply(x, head.weight, head.bias, rows, col, rare_gold, near_shift, far_shift,
                                    len(near_ids), head.word_cache)
    bias = None if head.bias is None else head.bias.index_select(0, rows).type_as(x)
    raw = F.linear(x, head.weight.index_select(0, rows).type_as(x), bias)
    return CappedTailStatistics.apply(raw, rare_gold, col, near_shift, far_shift, len(near_ids))



@triton.jit
def _rare_gold_forward(X, W, B, IDS, RANK, OUT, WIDTH: tl.constexpr,
                       COMMON: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0)
    if tl.load(RANK + i) >= COMMON:
        j = tl.arange(0, TILE)
        word = tl.load(IDS + i).to(tl.int32)
        x = tl.load(X + i * WIDTH + j, j < WIDTH, other=0.).to(tl.float32)
        w = tl.load(W + word * WIDTH + j, j < WIDTH, other=0.).to(tl.float32)
        score = tl.sum(x * w, axis=0) + tl.load(B + word)
        tl.store(OUT + i, score)
    else:
        tl.store(OUT + i, 0.)


@triton.jit
def _rare_gold_backward(X, W, IDS, RANK, DY, DX, DW, DB, WIDTH: tl.constexpr,
                        COMMON: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0)
    if tl.load(RANK + i) >= COMMON:
        j = tl.arange(0, TILE)
        word = tl.load(IDS + i).to(tl.int32)
        derivative = tl.load(DY + i).to(tl.float32)
        x = tl.load(X + i * WIDTH + j, j < WIDTH, other=0.).to(tl.float32)
        w = tl.load(W + word * WIDTH + j, j < WIDTH, other=0.).to(tl.float32)
        tl.store(DX + i * WIDTH + j, w * derivative, j < WIDTH)
        tl.atomic_add(DW + word * WIDTH + j, x * derivative, j < WIDTH, sem="relaxed")
        tl.atomic_add(DB + word, derivative, sem="relaxed")


@torch.library.custom_op("protocol_rare_gold::forward", mutates_args=())
def rare_gold_forward(x: Tensor, w: Tensor, b: Tensor, ids: Tensor, rank: Tensor, common: int) -> Tensor:
    n, d = x.shape
    scores = torch.empty((n,), device=x.device, dtype=torch.float32)
    _rare_gold_forward[(n,)](x,w,b,ids,rank,scores,d,common,triton.next_power_of_2(d),num_warps=4)
    return scores


@rare_gold_forward.register_fake
def _(x,w,b,ids,rank,common):
    return x.new_empty((x.size(0),),dtype=torch.float32)


@torch.library.custom_op("protocol_rare_gold::backward", mutates_args=())
def rare_gold_backward(x: Tensor, w: Tensor, ids: Tensor, rank: Tensor, dy: Tensor, common: int) -> tuple[Tensor,Tensor,Tensor]:
    n,d = x.shape
    dx = torch.zeros_like(x)
    dw = torch.zeros_like(w)
    db = w.new_zeros(w.size(0))
    _rare_gold_backward[(n,)](x,w,ids,rank,dy,dx,dw,db,d,common,triton.next_power_of_2(d),num_warps=4)
    return dx,dw,db


@rare_gold_backward.register_fake
def _(x,w,ids,rank,dy,common):
    return torch.empty_like(x),torch.empty_like(w),w.new_empty(w.size(0))


class RareGold(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, ids, rank, common):
        ctx.save_for_backward(x,w,ids,rank)
        ctx.common = common
        return rare_gold_forward(x,w,b,ids,rank,common)

    @staticmethod
    def backward(ctx, dy):
        x,w,ids,rank = ctx.saved_tensors
        dx,dw,db = rare_gold_backward(x,w,ids,rank,dy.contiguous(),ctx.common)
        return dx,dw,db,None,None,None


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
    column = rank.clamp_max(exact_size-1)
    if x.is_cuda and getattr(head, "word_cache", None) is not None:
        common_z,exact_gold = FP8CommonHead.apply(features,head.weight,head.bias,common,column,head.word_cache)
        scout_ids = common[:scout_size]
        scout_bias = None if head.bias is None else head.bias.detach().index_select(0,scout_ids).type_as(x)
        scout_raw = F.linear(features.detach(),head.weight.detach().index_select(0,scout_ids).type_as(x),scout_bias)
    else:
        bias = None if head.bias is None else head.bias.index_select(0, common).type_as(x)
        raw = F.linear(features, head.weight.index_select(0, common).type_as(x), bias)
        common_z,exact_gold = CommonClassStatistics.apply(raw,column)
        scout_raw = raw[:, :scout_size].detach()
    if features.is_cuda and getattr(head, "word_cache", None) is not None:
        direct = RareGold.apply(features.contiguous(), head.weight, head.bias, labels.contiguous(),
                                rank.contiguous(), exact_size)
    else:
        direct = (features.float() * F.embedding(labels, head.weight).float()).sum(-1)
        if head.bias is not None:
            direct = direct + head.bias[labels].float()
    gold = torch.where(rank < exact_size, exact_gold, softcap(direct.type_as(x)))
    rare_gold = gold.masked_fill(rank < exact_size, -torch.inf)

    # Higher common-class mass predicts lower sensitivity to tail sampling.
    # Budget assignment uses only exact scores, before drawing either tail.
    scout = softcap(scout_raw).logsumexp(-1)
    perm = scout.argsort(descending=True, stable=True)
    inverse = torch.empty_like(perm)
    inverse.scatter_(0, perm, torch.arange(perm.numel(), device=x.device))

    if getattr(head, "expanded_training_vocabulary", False):
        budgets = (1536, 4096, 7168)
        def stratified_groups(size,offset):
            strata=128
            width=size//strata
            assert size%strata==0 and all(n%strata==0 and n<=size for n in budgets)
            noise=torch.rand((strata,width),device=x.device)
            by_rank=noise.argsort(dim=1)+torch.arange(strata,device=x.device)[:,None]*width
            draw=by_rank.T.reshape(-1)
            cursor=0
            groups=[]
            for count in budgets:
                selected=draw[(torch.arange(count,device=x.device)+cursor)%size]
                groups.append(order[offset+selected])
                cursor+=count
            return groups
        near_groups=stratified_groups(near_size,exact_size)
        far_groups=stratified_groups(far_size,exact_size+near_size)
        half=perm.numel()//2
        upper=half+perm.numel()//4
        query_groups=(perm[:half],perm[half:upper],perm[upper:])
        tail_z=[adaptive_tail(features[query], labels[query], rank[query], rare_gold[query],
                              head, near, far, exact_size, near_size, far_size)
                for query,near,far in zip(query_groups,near_groups,far_groups)]
    else:
        def draw_tail(size, offset):
            draw = torch.randperm(size, device=x.device)[:hard_sample]
            return order[offset+draw[:easy_sample]], order[offset+draw]
        near_easy, near_hard = draw_tail(near_size, exact_size)
        far_easy, far_hard = draw_tail(far_size, exact_size+near_size)
        midpoint = labels.numel() // 2
        tail_z = []
        for query, near, far in ((perm[:midpoint], near_easy, far_easy), (perm[midpoint:], near_hard, far_hard)):
            tail_z.append(adaptive_tail(features[query], labels[query], rank[query], rare_gold[query],
                                        head, near, far, exact_size, near_size, far_size))
    total = torch.logaddexp(common_z, torch.cat(tail_z)[inverse])
    return gold.view_as(targets), total.view_as(targets)


def vocab_statistics(x, targets, head, frequency_rank):
    if not torch.is_grad_enabled():
        # Score every vocabulary entry for every token while bounding the
        # memory of this inference-only head on long transformer chunks.
        flat = x.reshape(-1, x.size(-1))
        labels = targets.flatten()
        gold, norm = [], []
        for part, target in zip(flat.split(8192), labels.split(8192)):
            logits = softcap(head(part))
            gold.append(logits.gather(-1, target[:,None]).squeeze(1))
            norm.append(logits.logsumexp(-1))
        return torch.cat(gold).reshape_as(targets), torch.cat(norm).reshape_as(targets)
    if getattr(head, "expanded_training_vocabulary", False):
        return adaptive_vocab_statistics(x, targets, head, frequency_rank, exact_size=8192,
                                         easy_sample=2048, hard_sample=6144)
    return adaptive_vocab_statistics(x, targets, head, frequency_rank)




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
        self.shared_local_width = 128 if i in (5,6) else 0
        self.tie = bool(TIE) and self.last
        if self.tie:
            self.e = 0
        if self.e > 0:
            self.embed = nn.Embedding(V, self.e - self.shared_local_width).bfloat16()
            if self.e != D:
                self.embproj = Linear(self.e, D, bias=False, kind="aux")
        if i < 5:
            self.word_group_proj = Linear(8 * self.e, D, bias=False, kind="aux")
            self.word_group_proj.zero = True
            self.register_buffer("word_group", torch.zeros(V, dtype=torch.long))
            self.register_buffer("group_gain", torch.zeros(()))
        if not self.first:
            self.kin, self.bin = kouts[i - 1], bits[i - 1]
            self.dec = Linear(self.kin, D, bias=False, kind="aux")
        self.norm_in = RMSNorm(D)
        self.ve = ves[i] > 0
        if self.ve:
            if not self.shared_local_width:
                self.vemb = nn.Embedding(V, ves[i]).bfloat16()
            self.veproj = Linear(ves[i], D, bias=False, kind="aux") if ves[i] != D else None
        self.blocks = nn.ModuleList([Block(D, ratio, ve=self.ve) for _ in range(L)])
        if i in (5,6):
            # Static per-stage ranges cover large positive squared activations without
            # making the causal forward depend on the other tokens in a batch.
            for block in self.blocks:
                block.mlp.fp8_hidden_scale = 8. if i == 5 else 16.
        self.register_buffer("future_weight", torch.zeros(()), persistent=False)
        if i in (5, 6, 7):
            self.previous_token_gain = nn.Parameter(torch.full((D,), 0.125))
        if i >= 4:
            for block in self.blocks:
                block.attn.use_preceding_key = True
            self.blocks[0].attn.left_window = 511
        if self.last:
            for block in self.blocks[-3:]:
                block.attn.exclude_self = True
                block.attn.word_value_gain = nn.Parameter(torch.zeros(block.attn.num_heads, block.attn.head_dim))
        if X0:
            self.x0lam = nn.Parameter(torch.zeros(L))
        self.norm_out = RMSNorm(D)
        if self.last:
            self.head = Linear(D, V, kind="head")
            self.head.expanded_training_vocabulary = True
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
                for block in self.auxblocks:
                    block.mlp.fp8_hidden_scale = 4.
                self.auxnorm2 = RMSNorm(A)
                self.auxproj = Linear(A, LHR, bias=False, kind="aux")
                self.lhead = Linear(LHR, V, bias=True, kind="lhead")
                self.hs = (1024 / LHR) ** 0.5
            else:
                self.lhead = Linear(self.K, V, bias=True, kind="lhead")
                self.hs = (1024 / self.K) ** 0.5

        width = D if self.last else (LHR if self.aux else self.K)
        self.forecast = None if i in (6, 7) else ConditionalForecast(width, V)

    @torch.no_grad()
    def fit_word_groups(self, counts):
        # Only preceding training batches determine this stage's token grouping.
        words = counts.argsort(descending=True, stable=True)[:8192]
        vectors = F.normalize(self.embed.weight.detach().float(), dim=1)
        frequent = vectors[words]
        masses = counts[words].float().sqrt()
        init = torch.randperm(8192, generator=torch.Generator(device="cpu").manual_seed(11417),
                              device="cpu")[:8].to(words.device)
        centers = frequent[init]
        for _ in range(15):
            labels = (frequent @ centers.T).argmax(1)
            votes = F.one_hot(labels, 8).float().T @ (frequent * masses[:, None])
            centers = torch.where(votes.norm(dim=1, keepdim=True) > 0, F.normalize(votes, dim=1), centers)
        self.word_group.copy_((vectors @ centers.T).argmax(1))

    def forward(self, ids, codes, targets, ls: int, positions, regular, shifted, frequency_rank, capture_encoder=False):
        x = 0
        if self.e > 0:
            t = self.embed(ids)
            if self.shared_local_width:
                # The local classifier retains independent output coordinates as
                # well as these shared lexical features. Free input rows complement them.
                common = F.embedding(ids, self.lhead.weight[:, :self.shared_local_width]).to(t.dtype)
                common = F.rms_norm(common, (self.shared_local_width,), eps=1.e-5)
                t = torch.cat((t, common), dim=-1)
            x = self.embproj(t) if self.e != self.D else t
            if self.i < 5:
                gate = F.one_hot(self.word_group[ids.long()], 8).to(t.dtype)
                grouped = (gate.unsqueeze(-1) * t.unsqueeze(-2)).flatten(-2)
                x = x + self.group_gain.to(x.dtype) * self.word_group_proj(grouped)
        if self.tie:
            x = F.rms_norm(F.embedding(ids, self.head.weight).to(torch.bfloat16), (self.D,), eps=0.001953125)
        token_values = x if self.last else None
        if self.i in (5, 6, 7):
            previous = F.pad(x[:, :-1], (0, 0, 1, 0))
            valid = (positions != 0).reshape(1, -1, 1)
            x = x + previous * valid * self.previous_token_gain.type_as(x)
        if not self.first:   # dequantize the received indices: bin centers of a uniform quantizer on [-c, c]
            x = x + self.dec(code_centers(codes, self.bin).to(torch.bfloat16))
        if self.first or not NOIN:
            x = self.norm_in(x)
        ve = None
        if self.ve:
            if self.shared_local_width:
                width = ves[self.i]
                ve = F.embedding(ids, self.lhead.weight[:, -width:]).to(torch.bfloat16)
                ve = F.rms_norm(ve, (width,), eps=1.e-5)
            else:
                ve = self.vemb(ids)
            if self.veproj is not None:
                ve = self.veproj(ve)
        x0 = x
        for li, blk in enumerate(self.blocks):
            if X0:
                x = x + self.x0lam[li].type_as(x) * x0
            phase = self.i if len(self.blocks) == 1 else li
            x = blk(x, shifted if phase % 2 else regular, positions, token_values if self.last and li else ve)
        if self.last:
            hidden = self.norm_out(x)
            gold, normalizer = vocab_statistics(hidden, targets, self.head, frequency_rank)
            loss = copy_sink_loss(gold, normalizer, hidden, ids, targets,
                                        self.pointer_q.weight, self.pointer_k.weight,
                                        self.pointer_gain, self.pointer_sink,
                                        self.copy_gate.weight, self.copy_gate.bias)
            if self.forecast is not None and torch.is_grad_enabled():
                other = self.forecast(hidden, ids, targets, self.head)
                loss = (loss + self.future_weight * other) / (1 + self.future_weight)
            return None, loss
        z = F.rms_norm(self.enc(x if NOOUT else self.norm_out(x)), (self.K,))
        u, q = encoder_code(z, self.b)
        zq = z + (q - z).detach()                      # straight-through: the local head sees what the next stage sees
        if self.aux:
            y = self.auxnorm(self.auxemb(t[::ls]) + self.auxdec(zq[::ls]))
            for li, blk in enumerate(self.auxblocks):
                y = blk(y, shifted if li % 2 else regular, positions)
            y = F.rms_norm(self.auxproj(self.auxnorm2(y)), (LHR,))
            features = y * self.hs
        else:
            features = zq[::ls] * self.hs
        gold, normalizer = vocab_statistics(features, targets[::ls], self.lhead, frequency_rank)
        loss = ls * (normalizer - gold).sum()
        if self.forecast is not None and torch.is_grad_enabled():
            other = ls * self.forecast(features, ids[::ls], targets[::ls], self.lhead)
            loss = (loss + self.future_weight * other) / (1 + self.future_weight)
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

# On the three 64-coordinate boundaries, b gives the complete fixed bit budget.
# Each coordinate gets a sign bit and the first b-64 coordinates get a magnitude bit.
def code_geometry(x, b):
    if b == 64:
        b = 80
    if x.size(-1) == 64 and b > 8:
        fine = torch.arange(64, device=x.device) < (32 if b == 90 else b - 64)
        clip = torch.where(fine, 1.99, 1.70)
        levels = torch.where(fine, 4., 2.)
        return clip, 2 * clip / levels, levels
    clip = QCLIP[b]
    return clip, 2 * clip / (2 ** b), 2 ** b



def group88_indices(z):
    grouped = z.reshape(*z.shape[:-1], 8, 8)
    winner = grouped.abs().argmax(-1, keepdim=True)
    high = torch.arange(8, device=z.device) == winner
    return torch.where(grouped >= 0, 2 + high.to(torch.uint8),
                       1 - high.to(torch.uint8)).reshape_as(z)


def group88_pack(indices):
    groups = indices.reshape(-1, 8, 8)
    shifts = torch.arange(8, device=indices.device, dtype=torch.int32)
    signs = ((groups >= 2).int() << shifts).sum(-1, dtype=torch.int32)
    high = (groups == 0) | (groups == 3)
    # Each group has exactly one outer magnitude. Its index needs three bits.
    winners = (high.int() * shifts).sum(-1, dtype=torch.int32)
    packed = (winners << (3 * shifts)).sum(-1, dtype=torch.int32)
    byte_shifts = torch.arange(3, device=indices.device, dtype=torch.int32) * 8
    magnitudes = (packed[:, None] >> byte_shifts) & 255
    return torch.cat((signs, magnitudes), dim=-1).to(torch.uint8).flatten()


def group88_unpack(raw):
    words = raw.reshape(-1, 11).int()
    shifts = torch.arange(8, device=raw.device, dtype=torch.int32)
    signs = ((words[:, :8, None] >> shifts) & 1).bool()
    packed = words[:, 8] | (words[:, 9] << 8) | (words[:, 10] << 16)
    winners = (packed[:, None] >> (3 * shifts)) & 7
    high = (winners[:, :, None] == shifts).to(torch.uint8)
    return torch.where(signs, 2 + high, 1 - high).reshape(-1, 64)


compiled_group88_pack = torch.compile(group88_pack, dynamic=False)
compiled_group88_unpack = torch.compile(group88_unpack, dynamic=False)

def code_centers(x, b):
    if b == 3:
        i = x.int()
        level = torch.where(i >= 4, i - 4, 3 - i)
        m = torch.where(level < 2, torch.where(level == 0, 0.2451, 0.7560), torch.where(level == 2, 1.3439, 2.1519))
        return torch.where(i >= 4, m, -m)
    if b == 88 and x.size(-1) == 64:
        xf = x.float()
        magnitude = torch.where((xf == 0) | (xf == 3), 1.79012, 0.65958)
        center = torch.where(xf >= 2, magnitude, -magnitude)
        return center + (xf - xf.detach())
    clip, step, _ = code_geometry(x, b)
    return (x.float() + .5) * step - clip


def syndrome_packet(q,r):
    mag=((q[...,:32]==0)|(q[...,:32]==3)).reshape(-1,2,16)
    sign=torch.cat((q[...,:32]>=2,q[...,32:].bool()),-1).reshape(-1,64)
    return torch.cat((sign,mag[:,:,:16-r].reshape(len(sign),-1)),-1)

def syndrome_restore(payload,r,columns):
    sign=payload[:,:64]
    known=payload[:,64:].reshape(-1,2,16-r)
    last=[(known & ((columns[:16-r] & (1<<k))!=0)).sum(-1)%2 for k in range(r)]
    mag=torch.cat((known,torch.stack(last,-1)),-1).reshape(-1,32).to(torch.uint8)
    return torch.cat((torch.where(sign[:,:32],2+mag,1-mag),sign[:,32:].to(torch.uint8)),-1)

def syndrome_columns_90(device):
    return torch.tensor((3,5,6,7,1,2,4,3,5,6,7,1,2,1,2,4),device=device)

def reference_syndrome90(z):
    v=z[...,:32].reshape(-1,16).float()
    outer=v.abs()>=.995
    cols=syndrome_columns_90(z.device)
    syn=sum((((outer & ((cols & (1<<k))!=0)).sum(-1)%2)<<k) for k in range(3))
    costs=(v.abs()-.995).abs()
    dp=torch.full((len(v),8),1.e9,device=z.device);dp[:,0]=0
    flips=torch.zeros_like(dp,dtype=torch.long)
    states=torch.arange(8,device=z.device)
    for k in range(1,8):
        cost,target=costs.masked_fill(cols!=k,1.e9).min(-1)
        alternate=states^k
        proposed=dp[:,alternate]+cost[:,None]
        flips=torch.where(proposed<dp,flips[:,alternate]|(1<<target[:,None]),flips)
        dp=torch.minimum(dp,proposed)
    selected=flips.gather(1,syn[:,None])
    mag=(outer^(((selected>>torch.arange(16,device=z.device))&1)!=0)).to(torch.uint8)
    q=torch.where(v>=0,2+mag,1-mag).reshape(*z.shape[:-1],32)
    return torch.cat((q,(z[...,32:]>=0).to(torch.uint8)),-1)

def reference_pack90(q):
    bits=syndrome_packet(q,3)
    return torch.cat((_bitpack(bits[:,:64].reshape(-1).to(torch.uint8),1),
                      _bitpack(bits[:,64:].reshape(-1).to(torch.uint8),1)))

def reference_unpack90(raw,n):
    a=_bitunpack(raw[:n*8],1,n*64).reshape(n,64)
    b=_bitunpack(raw[n*8:],1,n*26).reshape(n,26)
    return syndrome_restore(torch.cat((a,b),1).bool(),3,syndrome_columns_90(raw.device))
@triton.jit
def _synd_signs(Q,P,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.full((B,),0,tl.int32)
    for k in tl.static_range(8):
        j=i*8+k
        q=tl.load(Q+j,i<N*8,other=0)
        v=v|((q.to(tl.int32)>=(1+(j%64<32).to(tl.int32))).to(tl.int32)<<k)
    tl.store(P+i,v,i<N*8)


@triton.jit
def _synd90_code(Z,OUT,ROWS:tl.constexpr,BR:tl.constexpr):
    rr=tl.program_id(0)*BR+tl.arange(0,BR)
    j=tl.arange(0,16)
    row=rr//2
    zz=tl.load(Z+row[:,None]*64+(rr%2)[:,None]*16+j[None,:],rr[:,None]<2*ROWS,other=0).to(tl.float32)
    # Three-bit columns with the identity matrix in the last three positions.
    mod=j%7
    col=tl.where(mod==0,3,tl.where(mod==1,5,tl.where(mod==2,6,tl.where(mod==3,7,tl.where(mod==4,1,tl.where(mod==5,2,4))))))
    col=tl.where(j>=13,1<<tl.maximum(j-13,0),col)
    outer=tl.abs(zz)>=.995
    syn=tl.xor_sum(tl.where(outer,col[None,:],0),axis=1)
    distance=tl.abs(tl.abs(zz)-.995)
    state=tl.arange(0,8)
    # dp[s] minimizes distortion among all bit flips producing syndrome s.
    dp=tl.where(state[None,:]+0*rr[:,None]==0,0.,1.e9)
    flips=tl.full((BR,8),0,tl.int32)
    for k in tl.static_range(1,8):
        cost=tl.where(col[None,:]==k,distance,1.e9)
        best=tl.min(cost,axis=1)
        target=tl.argmin(cost,axis=1,tie_break_left=True)
        alternate=tl.broadcast_to((state^k)[None,:],(BR,8))
        offer=tl.gather(dp,alternate,axis=1)+best[:,None]
        mask=tl.gather(flips,alternate,axis=1)|(1<<target[:,None])
        flips=tl.where(offer<dp,mask,flips)
        dp=tl.minimum(dp,offer)
    applied=tl.sum(tl.where(state[None,:]==syn[:,None],flips,0),axis=1)
    mag=outer^(((applied[:,None]>>j[None,:])&1)!=0)
    q=tl.where(zz>=0,2+mag.to(tl.int32),1-mag.to(tl.int32))
    tl.store(OUT+row[:,None]*64+(rr%2)[:,None]*16+j[None,:],q,rr[:,None]<ROWS*2)
    high=tl.load(Z+row[:,None]*64+32+(rr%2)[:,None]*16+j[None,:],rr[:,None]<ROWS*2,other=0)
    tl.store(OUT+row[:,None]*64+32+(rr%2)[:,None]*16+j[None,:],high>=0,rr[:,None]<ROWS*2)

def syndrome90_indices(z):
    z=z.contiguous()
    n=z.numel()//64
    out=torch.empty_like(z,dtype=torch.uint8)
    _synd90_code[(triton.cdiv(n*2,16),)](z,out,n,16)
    return out

@triton.jit
def _synd90_bytes(Q,P,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    v=tl.full((B,),0,tl.int32)
    for k in tl.static_range(8):
        j=i*8+k
        q=tl.load(Q+(j//26)*64+((j%26)//13)*16+j%13,i<N*26//8,other=0)
        v=v|(((q==0)|(q==3)).to(tl.int32)<<k)
    tl.store(P+N*8+i,v,i<N*26//8)

@triton.jit
def _synd90_decode(P,Q,N:tl.constexpr,B:tl.constexpr):
    j=tl.program_id(0)*B+tl.arange(0,B)
    i=j//64
    c=j%64
    sign=(tl.load(P+j//8,i<N,other=0).to(tl.int32)>>(c%8))&1
    start=i*26+((c%32)//16)*13
    pos=N*8+start//8
    a=tl.load(P+pos,(i<N)&(c<32),other=0).to(tl.int32)
    d=tl.load(P+pos+1,(pos+1<N*90//8)&(c<32),other=0).to(tl.int32)
    e=tl.load(P+pos+2,(pos+2<N*90//8)&(c<32),other=0).to(tl.int32)
    bits=((a|(d<<8)|(e<<16))>>(start%8))&8191
    col=c%16
    known=bits & tl.where(col==13,3483,tl.where(col==14,5805,1870))
    v=known^(known>>8);v=v^(v>>4);v=v^(v>>2);v=v^(v>>1)
    mag=tl.where(col>=13,v,bits>>col)&1
    q=tl.where(c<32,tl.where(sign==1,2+mag,1-mag),sign)
    tl.store(Q+j,q,i<N)

@triton.jit
def _tag_counts(P, COUNTS, N:tl.constexpr, BLOCK:tl.constexpr):
    block=tl.program_id(0)
    i=block*BLOCK+tl.arange(0,BLOCK)
    packed=tl.load(P+8753+i//4,i<N,other=0).to(tl.int32)
    tag=(packed>>((i%4)*2))&3
    for kind in tl.static_range(4):
        tl.store(COUNTS+block*4+kind,tl.sum(((i<N)&(tag==kind)).to(tl.int32),0))

@triton.jit
def _unpack_tokens(P, START, OUT,N:tl.constexpr,BLOCK:tl.constexpr):
    block=tl.program_id(0)
    i=block*BLOCK+tl.arange(0,BLOCK)
    packed=tl.load(P+8753+i//4,i<N,other=0).to(tl.int32)
    tag=(packed>>((i%4)*2))&3
    # Four little-endian unaligned uint32 bucket sizes follow the mode byte.
    data=8753+(N+3)//4
    word=tl.full((BLOCK,),0,tl.int32)
    for kind in tl.static_range(4):
        used=(i<N)&(tag==kind)
        j=tl.load(START+block*4+kind)+tl.cumsum(used.to(tl.int32),0)-1
        bits=(4,8,12,16)[kind]
        byte=data+j*bits//8
        lo=tl.load(P+byte,used,other=0).to(tl.int32)
        if kind>=2:
            lo=lo | (tl.load(P+byte+1,used,other=0).to(tl.int32)<<8)
        value=(lo>>((j*bits)%8))&((1<<bits)-1)
        if kind<3:
            address=17+2*(value+(0,16,272)[kind])
            value=tl.load(P+address,used,other=0).to(tl.int32) | (tl.load(P+address+1,used,other=0).to(tl.int32)<<8)
        word=tl.where(used,value,word)
        if kind<3:
            size=tl.full((1,),0,tl.int32)
            for k in tl.static_range(4):
                size=size | (tl.load(P+1+kind*4+k).to(tl.int32)<<(8*k))
            data=data+(size*bits+7)//8
    tl.store(OUT+i,word,i<N)

def unpack_frame_words(blob,n):
    block=256
    blocks=triton.cdiv(n,block)
    counts=torch.empty((blocks,4),dtype=torch.int32,device=blob.device)
    _tag_counts[(blocks,)](blob,counts,n,block)
    start=counts.cumsum(0,dtype=torch.int32)-counts
    out=torch.empty(n,dtype=torch.int32,device=blob.device)
    _unpack_tokens[(blocks,)](blob,start,out,n,block)
    return out

def middle_parity_indices(z):
    clip, step, levels = code_geometry(z, 64)
    u = torch.minimum(torch.floor((z.float() + clip) / step).clamp_min(0), levels - 1)
    center = (u + 0.5) * step - clip
    signs = (center >= 0).unflatten(-1, (8, 8))
    costs = (z.float().abs() * center.abs()).unflatten(-1, (8, 8))
    # Columns 1,2,3,1,2,3,1,2 of the two-row binary parity-check matrix.
    a = signs[..., 0] ^ signs[..., 3] ^ signs[..., 6]
    b = signs[..., 1] ^ signs[..., 4] ^ signs[..., 7]
    c = signs[..., 2] ^ signs[..., 5]
    syndrome = (a ^ c).int() + 2 * (b ^ c).int()
    best = [costs[..., offset::3].min(-1) for offset in range(3)]
    pairs = [(1,2), (0,2), (0,1)]
    single = [best[i].values <= best[j].values + best[k].values
              for i,(j,k) in enumerate(pairs)]
    pos = torch.arange(8, device=z.device)
    flip = torch.zeros_like(signs)
    for i,(j,k) in enumerate(pairs):
        needed = ((syndrome == i+1) & single[i]) | ((syndrome == j+1) & ~single[j]) | ((syndrome == k+1) & ~single[k])
        flip = flip | (needed[..., None] & (pos == (3 * best[i].indices + i)[..., None]))
    return torch.where(flip.flatten(-2), levels - 1 - u, u).to(torch.uint8)


def middle_parity_pack(indices):
    u = indices.reshape(-1, 64)
    signs = torch.cat((u[:, :16] >= 2, u[:, 16:].bool()), 1).reshape(-1, 8, 8)
    high = (u[:, :16] == 0) | (u[:, :16] == 3)
    bits = torch.cat((signs[:, :, :6].reshape(-1, 48), high), dim=1).to(torch.uint8)
    return _bitpack(bits.reshape(-1), 1)


def middle_parity_unpack(raw):
    bits = _bitunpack(raw, 1, 8 * raw.numel()).reshape(-1, 64)
    six = bits[:, :48].reshape(-1, 8, 6)
    shared = six[:, :, 2] ^ six[:, :, 5]
    seventh = six[:, :, 0] ^ six[:, :, 3] ^ shared
    eighth = six[:, :, 1] ^ six[:, :, 4] ^ shared
    signs = torch.cat((six, seventh[:, :, None], eighth[:, :, None]), 2).reshape(-1, 64)
    high = bits[:, 48:]
    fine = torch.where(signs[:, :16] != 0, 2 + high, 1 - high)
    return torch.cat((fine, signs[:, 16:]), dim=1)


compiled_middle_parity_pack = torch.compile(middle_parity_pack, dynamic=False)
compiled_middle_parity_unpack = torch.compile(middle_parity_unpack, dynamic=False)


def encoder_code(z, b):
    if b == 3:
        m = z.float().abs()
        level = (m > 0.50055).to(torch.uint8) + (m > 1.04995).to(torch.uint8) + (m > 1.7479).to(torch.uint8)
        u = torch.where(z >= 0, 4 + level, 3 - level)
        return u, code_centers(u, b).type_as(z)
    if b == 64:
        u = middle_parity_indices(z)
        return u, code_centers(u, b).to(z.dtype)
    if b == 88 and z.size(-1) == 64:
        indices = group88_indices(z)
        return indices, code_centers(indices, b).to(z.dtype)
    if b == 90 and z.size(-1) == 64:
        codes=syndrome90_indices(z) if z.is_cuda else reference_syndrome90(z)
        return codes,code_centers(codes,b).to(z.dtype)
    clip, step, levels = code_geometry(z, b)
    codes = torch.minimum(torch.floor((z.float() + clip) / step).clamp_min(0),
                          torch.as_tensor(levels, device=z.device) - 1)
    return codes, ((codes + .5) * step - clip).to(z.dtype)


def pack_three(indices):
    a,b,c,d,e,f,g,h = indices.reshape(-1,8).unbind(-1)
    return torch.stack((a | (b << 3) | (c << 6), (c >> 2) | (d << 1) | (e << 4) | (f << 7), (f >> 1) | (g << 2) | (h << 5)), -1).flatten()


def unpack_three(raw):
    a,b,c = raw.reshape(-1,3).unbind(-1)
    return torch.stack((a & 7, (a >> 3) & 7, (a >> 6) | ((b & 1) << 2), (b >> 1) & 7, (b >> 4) & 7, (b >> 7) | ((c & 3) << 1), (c >> 2) & 7, c >> 5), -1).flatten()


compiled_pack_three = torch.compile(pack_three)
compiled_unpack_three = torch.compile(unpack_three)


def pack_indices(indices, b):
    if b == 3:
        return compiled_pack_three(indices) if indices.is_cuda else pack_three(indices)
    if b == 64:
        return compiled_middle_parity_pack(indices) if indices.is_cuda else middle_parity_pack(indices)
    if b == 88 and indices.size(-1) == 64:
        return compiled_group88_pack(indices) if indices.is_cuda else group88_pack(indices)
    if b==90 and indices.size(-1)==64:
        if not indices.is_cuda:return reference_pack90(indices)
        q=indices.contiguous()
        n=q.numel()//64
        out=torch.empty(n*90//8,device=q.device,dtype=torch.uint8)
        _synd_signs[(triton.cdiv(n*8,256),)](q,out,n,256)
        _synd90_bytes[(triton.cdiv(n*26//8,256),)](q,out,n,256)
        return out
    if indices.size(-1) == 64 and b > 8:
        fine = b - 64
        return torch.cat((_bitpack(indices[..., :fine].reshape(-1), 2),
                          _bitpack(indices[..., fine:].reshape(-1), 1)))
    return _bitpack(indices.reshape(-1), b)


def unpack_indices(raw, width, b):
    if b == 3:
        unpacked = compiled_unpack_three(raw) if raw.is_cuda else unpack_three(raw)
        return unpacked.reshape(-1,width)
    if b == 64:
        return compiled_middle_parity_unpack(raw) if raw.is_cuda else middle_parity_unpack(raw)
    if b == 88 and width == 64:
        return compiled_group88_unpack(raw) if raw.is_cuda else group88_unpack(raw)
    if b==90 and width==64:
        if not raw.is_cuda:return reference_unpack90(raw,NTOK)
        out=torch.empty((NTOK,64),device=raw.device,dtype=torch.uint8)
        _synd90_decode[(triton.cdiv(NTOK*64,512),)](raw,out,NTOK,512)
        return out
    if width == 64 and b > 8:
        fine = b - width
        split = NTOK * fine // 4
        first = _bitunpack(raw[:split], 2, NTOK * fine).reshape(NTOK, fine)
        rest = _bitunpack(raw[split:], 1, NTOK * (width - fine)).reshape(NTOK, width - fine)
        return torch.cat((first, rest), dim=-1)
    return _bitunpack(raw, b, NTOK * width).reshape(NTOK, width)


def msg_bytes(K, b):
    bits_per_token = abs(b) if K == 64 and abs(b) > 8 else K * b
    return 2 * NTOK + 2 + (NTOK*bits_per_token + 7)//8 + 5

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

def _ids_u16(values):
    values=values.to(torch.int32)
    return torch.stack(((values&255).to(torch.uint8),(values>>8).to(torch.uint8)),dim=-1).reshape(-1)


def _read_ids_u16(raw):
    pairs=raw.reshape(-1,2).to(torch.int32)
    return pairs[:,0] | (pairs[:,1]<<8)


def _ids_u12(values):
    n=values.numel()
    if n%2:
        values=F.pad(values,(0,1))
    a,b=values.to(torch.int32).reshape(-1,2).unbind(1)
    parts=torch.stack((a&255,(a>>8)|((b&15)<<4),b>>4),dim=-1)
    return parts.to(torch.uint8).reshape(-1)[:(3*n+1)//2]


def _read_ids_u12(raw,n):
    if n%2:
        raw=F.pad(raw,(0,1))
    a,b,c=raw.to(torch.int32).reshape(-1,3).unbind(1)
    return torch.stack((a|((b&15)<<8),(b>>4)|(c<<4)),dim=-1).reshape(-1)[:n]


@torch.no_grad()
def encode_id_blob(tokens):
    # Exact source words only. Neither the class choices nor dictionary rows enter the model.
    raw=tokens.new_zeros(1,dtype=torch.uint8)
    if tokens.numel()<=4368:
        return torch.cat((raw,_ids_u16(tokens)))
    freq=torch.bincount(tokens.long(),minlength=V)
    dictionary=freq.argsort(descending=True,stable=True)[:4368]
    reverse=torch.full((V,),4368,dtype=torch.int32,device=tokens.device)
    reverse[dictionary]=torch.arange(4368,dtype=torch.int32,device=tokens.device)
    ranks=reverse[tokens.long()]
    tags=(ranks>=16).to(torch.uint8)+(ranks>=272).to(torch.uint8)+(ranks>=4368).to(torch.uint8)
    pieces=[ranks[tags==0],ranks[tags==1]-16,ranks[tags==2]-272,tokens[tags==3]]
    counts=[p.numel() for p in pieces]
    tag_bytes=(tokens.numel()+3)//4
    compressed_bytes=1+16+8736+tag_bytes+(counts[0]+1)//2+counts[1]+(3*counts[2]+1)//2+2*counts[3]
    if compressed_bytes >= 1+2*tokens.numel():
        return torch.cat((raw,_ids_u16(tokens)))
    count_bytes=torch.tensor(counts,device=tokens.device,dtype=torch.int32).view(torch.uint8)
    return torch.cat((raw+1,count_bytes,_ids_u16(dictionary),_bitpack(tags,2),
                      _bitpack(pieces[0].to(torch.uint8),4),pieces[1].to(torch.uint8),
                      _ids_u12(pieces[2]),_ids_u16(pieces[3])))


def decode_id_blob(blob,n):
    if int(blob[0].item())==0:
        assert blob.numel()==1+2*n
        return _read_ids_u16(blob[1:])
    if blob.is_cuda:
        return unpack_frame_words(blob,n)
    counts=blob[1:17].clone().view(torch.int32).tolist()
    assert len(counts)==4 and sum(counts)==n
    dictionary=_read_ids_u16(blob[17:17+8736])
    start=17+8736
    tag_bytes=(n+3)//4
    tags=_bitunpack(blob[start:start+tag_bytes],2,n)
    start+=tag_bytes
    sizes=[(counts[0]+1)//2,counts[1],(3*counts[2]+1)//2,2*counts[3]]
    assert start+sum(sizes)==blob.numel()
    a,b,c,d=blob[start:].split(sizes)
    values=(_bitunpack(a,4,counts[0]).long(),b.long()+16,_read_ids_u12(c,counts[2]).long()+272)
    tokens=blob.new_empty(n,dtype=torch.int32)
    for bucket,idx in enumerate(values):
        tokens[tags==bucket]=dictionary[idx]
    tokens[tags==3]=_read_ids_u16(d)
    return tokens


@torch.no_grad()
def encode(ids: Tensor, targets: Tensor, u: Tensor, b: int, id_blob=None) -> Tensor:
    # One rank encodes the IDs. Every later rank forwards the identical metered subframe.
    if id_blob is None:
        words=torch.cat((ids.flatten().int(),targets.flatten()[-1:].int()))
        id_blob=encode_id_blob(words)
    code=pack_indices(u,b)
    used=4+code.numel()+id_blob.numel()
    output=torch.zeros(2*container_numel(u.size(-1),b),dtype=torch.uint8,device=ids.device)
    assert used<=output.numel()
    output[:4]=torch.tensor([used],device=ids.device,dtype=torch.int32).view(torch.uint8)
    output[4:4+code.numel()]=code
    output[4+code.numel():used]=id_blob
    return output.view(torch.bfloat16)


@torch.no_grad()
def decode(x: Tensor,K: int,b: int,return_blob=False):
    raw=x.detach().contiguous().view(torch.uint8)
    used=int(raw[:4].view(torch.int32).item())
    encoded_size=msg_bytes(K,b)-5-2*(NTOK+1)
    assert 4+encoded_size<used<=msg_bytes(K,b)
    code=unpack_indices(raw[4:4+encoded_size],K,b).view(NSEQ,SEQ_LEN,K)
    blob=raw[4+encoded_size:used]
    words=decode_id_blob(blob,NTOK+1)
    ids,targets=words[:-1].view(NSEQ,SEQ_LEN),words[1:].long().view(NSEQ,SEQ_LEN)
    if return_blob:
        return ids,targets,code,blob
    return ids,targets,code


# Fit the downstream gradient to the quantized codes of this batch. This one
# small matrix travels through the timed backward link. The sending stage
# uses the matching batch's hidden states and its original encoder weights.
FEEDBACK_WIDTH = kouts[-1]
FEEDBACK_BYTES = 2 * (FEEDBACK_WIDTH + 1) * FEEDBACK_WIDTH


def feedback_features(indices):
    codes = code_centers(indices, bits[-1]).reshape(-1, FEEDBACK_WIDTH)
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
        return None, None, None, 1.5 * gradient


def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    if backward:
        return t.detach().clone(), FEEDBACK_BYTES
    counted = int(t.detach().contiguous().view(torch.uint8)[:4].view(torch.int32).item())
    assert 0 < counted <= 2*t.numel()
    return t.detach().clone(), counted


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
        self.register_buffer("applied_prior", torch.zeros(V, dtype=torch.float32), persistent=False)
        self.wire_meta = None
        self.loss_sum = None

    @torch.no_grad()
    def update_word_prior(self):
        # Only counts accumulated after completed training forwards contribute.
        freq = self.label_counts.float() + .5
        prior = (freq * (V / freq.sum())).log()
        readout = self.body.head if self.is_last else self.body.lhead
        readout.bias.add_(prior - self.applied_prior)
        self.applied_prior.copy_(prior)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        id_blob = None
        if self.is_first:                # x: int32 token ids [512, 1024], targets from the loader
            ids, codes = x, None
        else:                            # x is the wire payload and used is its declared byte count
                        # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            ids, targets, codes, id_blob = decode(x, self.body.kin, self.body.bin, return_blob=True)
        train = self.training
        if train and self.idx >= 5 and ids.is_cuda and self.body.blocks[0].attn.position_table is None:
            table = make_rotary_table(self.body.blocks[0].attn.rotary, CH*SEQ_LEN)
            for block in self.body.blocks:
                block.attn.position_table = table
            if getattr(self.body, "aux", False):
                for block in self.body.auxblocks:
                    block.attn.position_table = table
        if train and self.idx >= 5 and ids.is_cuda:
            # These weights belong only to this stage and are rebuilt on the
            # training clock after every optimizer update, before all four chunks.
            for block in self.body.blocks:
                block.mlp.prepare_fp8_weights()
            if getattr(self.body, "aux", False):
                for block in self.body.auxblocks:
                    block.mlp.prepare_fp8_weights()
            if self.is_last:
                prepare_word_cache(self.body.head)
            elif self.body.aux:
                prepare_word_cache(self.body.lhead, activation_scale=1/8)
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
        for chunk, (positions, regular, shifted) in enumerate(batch_document_layout(ids)):
            sl = slice(chunk * CH, (chunk + 1) * CH)
            tokens = ids[sl].reshape(1, -1)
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
                        if self.body.bin == 88:
                            delta = 1.0
                        else:
                            _, delta, _ = code_geometry(incoming, self.body.bin)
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
        x = encode(ids, targets, indices, self.body.b, id_blob)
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

def polar_direction(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Five-step Polar Express polynomial (Amsel et al., arXiv:2505.16932).
    # Coefficients follow the modded-nanogpt RefineSkip training record.
    X = X / (1.02 * X.norm(dim=(-2, -1), keepdim=True) + 1e-6)
    coefficients = (
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    )
    for a, b, c in coefficients:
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
    update = polar_direction(update)
    return update

@torch.compile(dynamic=False)
def orthogonalize_batch(nesterov):
    return polar_direction(nesterov)


class StageWeightAverage:
    """An FP32 exponential average of the stage's optimizer iterates."""
    def __init__(self, parameters, span=32):
        self.params = list(parameters)
        self.shadow = [p.detach().float().clone() for p in self.params]
        self.span = span
        self.updates = 0

    @torch.no_grad()
    def update(self):
        self.updates += 1
        current = [p.detach().float() for p in self.params]
        torch._foreach_lerp_(self.shadow, current, 1.0 / min(self.updates, self.span))

    @contextmanager
    def for_validation(self):
        with torch.no_grad():
            restore = [p.detach().clone() for p in self.params]
            try:
                torch._foreach_copy_(self.params, self.shadow)
                yield
            finally:
                torch._foreach_copy_(self.params, restore)


@torch.compile(dynamic=False)
def normalize_neuron_updates(update, row_second_moment):
    # NorMuon (Li et al.). Preserve each parameter matrix's update norm.
    direction = update.float()
    row_power = direction.square().mean(dim=-1, keepdim=True)
    row_second_moment.lerp_(row_power, 0.05)
    adjusted = direction * row_second_moment.clamp_min(1e-16).rsqrt()
    ratio = direction.norm() / adjusted.norm().clamp_min(1e-12)
    return (adjusted * ratio).to(update.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, groups):
        super().__init__(groups, dict(lr=0.02, weight_decay=0.0, mu=0.95, aspect=True))
        self.batches = []
        for group in self.param_groups:
            by_shape = {}
            for p in group["params"]:
                by_shape.setdefault((tuple(p.shape), p.dtype, p.device), []).append(p)
            self.batches.append([ps[i:i+4] for ps in by_shape.values() for i in range(0, len(ps), 4)])

    @torch.no_grad()
    def step(self):
        for group, batches in zip(self.param_groups, self.batches):
            mu = group["mu"]
            for params in batches:
                momenta = []
                for p in params:
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                        state["row_second_moment"] = torch.zeros((p.shape[0], 1), device=p.device, dtype=torch.float32)
                    momenta.append(state["momentum"])
                if len(params) == 1:
                    updates = (muon_update(params[0].grad, momenta[0], mu=mu),)
                else:
                    grads = [p.grad for p in params]
                    torch._foreach_lerp_(momenta, grads, 1-mu)
                    torch._foreach_lerp_(grads, momenta, mu)
                    # The matrix norm and polynomial are independent along
                    # the batch dimension. Each parameter keeps its own state.
                    updates = orthogonalize_batch(torch.stack(grads)).unbind()
                updates = [normalize_neuron_updates(u, self.state[p]["row_second_moment"])
                           for p, u in zip(params, updates)]
                rows, cols = params[0].shape
                aspect = max(1, rows/cols)**0.5 if group["aspect"] else 1.0
                if aspect != 1.0:
                    updates = torch._foreach_mul(updates, aspect)
                updates = [u.type_as(p) for u, p in zip(updates, params)]
                torch._foreach_mul_(params, 1 - group["lr"] * group["weight_decay"])
                torch._foreach_add_(params, updates, alpha=-group["lr"])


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
        self.pending_exchange = None

    def exchange(self, k):
        st, r = self.stage, rank
        batch = k - 2 * r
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
        return _batch_p2p(ops) if ops else None

    def step(self, k, inputs, targets, post_next=False):
        st, r = self.stage, rank
        batch = k - 2*r
        slot = batch % EVAL_ID
        returned = k - 2*(world_size-1) - 1
        if self.pending_exchange is None:
            work = self.exchange(k)
        else:
            expected,work = self.pending_exchange
            assert k == expected
            self.pending_exchange = None
        if work is not None:
            _wait_batch_p2p(work)
        if batch < 0:
            if post_next:
                self.pending_exchange = (k+1,self.exchange(k+1))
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
        if post_next:
            # Complete the producers before the frozen meter stamps the real send.
            # The next receive and immutable output frame can transfer during the optimizer.
            if simulating:
                torch.cuda.current_stream().synchronize()
            self.pending_exchange = (k+1,self.exchange(k+1))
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
    stage_mod.applied_prior.zero_()
    if rank < 5:
        stage_mod.body.word_group.zero_()
        stage_mod.body.group_gain.zero_()
    torch.manual_seed(11417 + 97 * trial + rank)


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
    if stage_mod.body.shared_local_width:
        stage_mod.body.lhead.weight.data[:, :stage_mod.body.shared_local_width].normal_(std=1/64)
        stage_mod.body.lhead.weight.data[:, -ves[rank]:].normal_(std=1/64)
    if stage_mod.is_last:
        stage_mod.body.head.weight.data.normal_(std=DECODER_WORD_STD)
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

    weight_average = StageWeightAverage(stage_mod.parameters(), span=32)

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=COOLDOWN):
        progress = min(step / DECAY_STEPS, 1.)
        assert 0 <= progress <= 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = max(0.025, (1 - progress) / cooldown_frac)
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
            with weight_average.for_validation():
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
        local_update = max(0, step - 2 * rank)
        if rank < 5:
            if local_update == 125:
                stage_mod.body.fit_word_groups(stage_mod.label_counts)
            stage_mod.body.group_gain.fill_(min(1., max(0., (local_update - 125) / 32)))
        stage_mod.body.future_weight.fill_(0.24 * max(0., 1. - local_update / (.80 * DECAY_STEPS)))
        following = step + 1
        # Finish inter-step communication inside each measured interval.
        post_next = following < train_steps and following % val_step_freq != 0
        if WAN_MODE == "off" and following % 25 == 0:
            post_next = False
        active = pipe.step(step, inputs, targets, post_next=post_next)
        prof[0] += time.perf_counter() - _t
        # set optimization hyperparameters and take a step
        set_hparams(step)
        if active:
            _t = time.perf_counter()
            for opt in optimizers:
                opt.step()
            stage_mod.update_word_prior()
            weight_average.update()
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

# Save this trial's final weights for offline training-document comparisons.
# All official loss evaluations and timing windows have already finished.
if WAN_MODE == "off":
    directory = Path("weights_after_training")
    directory.mkdir(exist_ok=True)
    def save_local_state(label):
        path = directory / f"{label}_stage_{rank}.pt"
        temporary = path.with_suffix(".tmp")
        torch.save({k: v.detach().cpu() for k, v in stage_mod.body.state_dict().items()}, temporary)
        temporary.replace(path)
    save_local_state("online")
    with weight_average.for_validation():
        save_local_state("average")

dist.destroy_process_group()
