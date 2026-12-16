"""
train_gpt_ssn.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
This version replaces data parallelism with real pipeline parallelism — one stage per rank
via torch.distributed.pipelining plus simulated slow links via receiver-side delays.
"""

import os
import math
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from collections import deque
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe
from torch.distributed.pipelining.schedules import PipelineScheduleSingle, _batch_p2p, _wait_batch_p2p
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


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
HEAD_DIM = 128
assert MODEL_DIM % HEAD_DIM == 0
SSN_K = 96
K_LIST = [32,32,32,32,32,24,56]
assert len(K_LIST) == NUM_LAYERS - 1 and all(0 < k < MODEL_DIM and k % 8 == 0 for k in K_LIST)
NOBN = False
WIRE_K = MODEL_DIM if NOBN else SSN_K
BLOCK_LOOPS = 2
UNSHARED = True
FFN_PASS = 3712
STAGE_LOOPS = [int(v) for v in "1,1,1,1,2,2,4,4".split(",")]
SHARED_REPS = [int(v) for v in "1,1,1,1,2,2,2,1".split(",")]
REP_EMB = True
UNET_SKIP = True
VE_DIM = 24
VE_STAGES = {int(v) for v in "6,7".split(",") if v}
ANCHOR_VE = False
WP_MUON_ONLY = True
assert len(STAGE_LOOPS) == NUM_LAYERS and min(STAGE_LOOPS) >= 1
assert len(SHARED_REPS) == NUM_LAYERS and min(SHARED_REPS) >= 1
CODEC_STEP = 0.18
RATE_LAMBDA = 0
assert 0 < SSN_K < MODEL_DIM and SSN_K % 8 == 0

B6 = "full"
XSA = True
assert B6 in ("full", "basis")
BIGRAM_BUCKETS = 49152
FFN_HIDDEN = (10880 if B6 == "full" else 11584) - 640
FFN_HIDDEN = 0 or FFN_HIDDEN
MLP_FULL = 1
BASIS_OPT = "freeze"
assert BASIS_OPT in ("muon", "muon_sym", "spel", "freeze")
TIE_RW = False
ANCHOR_PROJ_SYM = True
FIXED_SCALE = 1.0
ANCHOR_DIM = 64
ANCHOR0_DIM = 0
COMPACT_FRAME = True
SCALE_8BIT = True
LAG_STEP = 1
LAG_LIST = [LAG_STEP * (NUM_LAYERS - 1 - r) + 1 for r in range(NUM_LAYERS)]
assert len(LAG_LIST) == NUM_LAYERS and LAG_LIST[-1] == 1 and all(LAG_LIST[r] - LAG_LIST[r + 1] in (1, 2) for r in range(NUM_LAYERS - 1))
X0_SKIP = True
LATE_SMEAR = True
LR_SCHED = "trap"
WARM_CONST = 0.2
STAGE_WP = 0
STAGE_WP_EMA = 0.0
MU_END = 0.96
MICRO_SHIFTED = True
SOAP_EMBED = True
SOAP_HEAD = True
SOAP_FREQ = 10
SOAP_BETA = 0.95
SOAP_BODY_STAGES = {int(v) for v in "".split(",") if v}
LR_SOAP_BODY = 0.003
WD_SOAP_BODY = 0.01
SOAP_B1 = 0.90
STALE_LR_DECAY = 0.0
STAGE_LR = [1.0] * 8
assert len(STAGE_LR) == 8
EF_ALPHA = 1.0
_fl8 = lambda name: None
EF_ALPHA_LIST = _fl8("EF_ALPHA_LIST")
MU_LIST = _fl8("MU_LIST")
CLIP_STAGES = {int(v) for v in "0,1,2,3,4,5,6,7".split(",") if v}
CLIP_NORM = 2.0
V0_INIT = 0.0
EMBED_FP32 = False
SOAP_NESTEROV = False
BG_ANCHOR_STAGES = {int(v) for v in "".split(",") if v}
BG_ANCHOR_DIM = 48
BG_ANCHOR_BUCKETS = 49152
FFN_PASS_LIST = None
assert FFN_PASS_LIST is None or len(FFN_PASS_LIST) == 8
DMIX_STAGES = {int(v) for v in "".split(",") if v}
SMEAR_STAGES = None
ENTRY_CONV_STAGES = {int(v) for v in "".split(",") if v}
CKPT_STAGES = {int(v) for v in "0,1,2,3,4,5".split(",") if v}
from torch.utils.checkpoint import checkpoint as _ckpt
ACT_BUDGET = {int(k): float(v) for k, v in (x.split(":") for x in "6:0.5".split(",") if x)}
assert EF_ALPHA_LIST is None or len(EF_ALPHA_LIST) == 8
assert MU_LIST is None or len(MU_LIST) == 8
EMBED_DIM = 0 or SSN_K
DOC_MASK = True
CROSS_ROW = 1
AR1_WIRE = True
CROSS_ROW_STAGES = {int(v) for v in "0,1,2,3,4,5,6,7".split(",") if v}
ROPE_BASE = 1024
CROSS_ROW_PLAIN_DOC = True
CROSS_ROW_LAYERS = {int(st): {int(l) for l in ls.split(",") if l} for st, ls in (x.split(":") for x in "".split(";") if x)}
CROSS_ROW_FLEX = True
if CROSS_ROW_FLEX:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
V0_SKIP = True
LOGIT_CAP = 15.0
B6_BASIS_LR = 0.002

ssn = dict(U=None, fixed=None)

def ssn_setup():
    """Seed-derived on every rank, so no comm is owed."""
    gen = torch.Generator().manual_seed(1337)  # CPU: identical on every rank
    k_max = max([SSN_K, EMBED_DIM] + K_LIST)
    U = torch.linalg.qr(torch.randn(MODEL_DIM, k_max, generator=gen))[0]
    fixed = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=gen)
    ssn["U"] = U.cuda()
    ssn["fixed"] = fixed.to(torch.bfloat16).cuda()

class SubspaceLinear(nn.Module):
    def __init__(self, in_features, k: int = None):
        super().__init__()
        k = k or SSN_K
        self.weight = nn.Parameter(torch.empty(k, in_features))
        self.bias = nn.Parameter(torch.empty(k))

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class Basis(nn.Module):
    def __init__(self, out_features, in_features):
        super().__init__()
        self.basis = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x):
        return F.linear(x, self.basis.type_as(x))

class SubspaceEmbedding(nn.Module):
    def __init__(self, num_embeddings):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, EMBED_DIM, dtype=torch.float32 if EMBED_FP32 else torch.bfloat16))
        self.bigram_embed = nn.Parameter(torch.empty(BIGRAM_BUCKETS, SSN_K, dtype=torch.float32 if EMBED_FP32 else torch.bfloat16))

    def forward(self, tokens):
        prev = torch.cat([tokens[:, :1], tokens[:, :-1]], dim=1)
        bucket = (prev.long() * 36313 + tokens.long()) % BIGRAM_BUCKETS
        e = F.embedding(tokens, self.weight.to(torch.bfloat16))
        bg = F.embedding(bucket, self.bigram_embed.to(torch.bfloat16))
        if EMBED_DIM > SSN_K:
            bg = F.pad(bg, (0, EMBED_DIM - SSN_K))
        return e + bg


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
        angular_freq = (1 / ROPE_BASE) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor, offset: int = 0):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device) + offset
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

@torch.compiler.disable
def _cross_row_block_mask(tokens, B: int, T: int, n: int, device):
    doc = None
    if tokens is not None:
        ext = torch.cat([tokens.roll(j, dims=0) for j in range(n, 0, -1)] + [tokens], dim=1)
        doc = F.pad((ext == 50256)[:, :-1].to(torch.int32).cumsum(dim=1), (1, 0))
    def mask_mod(b, h, q_idx, kv_idx):
        back = n - kv_idx // T
        ok = ((back > 0) & (b >= back)) | ((back == 0) & (kv_idx - n * T <= q_idx))
        if doc is not None:
            ok = ok & (doc[b, n * T + q_idx] == doc[b, kv_idx])
        return ok
    return create_block_mask(mask_mod, B, None, T, (n + 1) * T, device=device, _compile=True)

def _cross_row_doc_mask(tokens: Tensor, n: int) -> Tensor:
    B, T = tokens.shape
    ext = torch.cat([tokens.roll(j, dims=0) for j in range(n, 0, -1)] + [tokens], dim=1)
    doc = F.pad((ext == 50256)[:, :-1].to(torch.int32).cumsum(dim=1), (1, 0))
    same = doc[:, n * T:, None] == doc[:, None, :]
    return _cross_row_mask(B, T, tokens.device, n) & same[:, None]

def _cross_row_mask(B: int, T: int, device, n: int = 1) -> Tensor:
    q_idx = torch.arange(T, device=device)
    kv_idx = torch.arange((n + 1) * T, device=device)
    blk = kv_idx // T
    back = n - blk
    prev_ok = (torch.arange(B, device=device)[:, None] >= back[None, :]) & (back > 0)[None, :]
    cur_ok = (back == 0)[None, :] & ((kv_idx - n * T)[None, :] <= q_idx[:, None])
    return prev_ok[:, None, None, :] | cur_ok[None, None]

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128, subspace=False, use_ve=False):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if subspace and B6 == "basis" else Linear(hdim, dim)
        self.rotary = Rotary(head_dim)
        if use_ve:
            self.ve_gate = nn.Linear(12, self.num_heads, bias=False)

    def forward(self, x: Tensor, ve: Tensor = None, attn_mask: Tensor = None, v0: Tensor = None, v0_lam: Tensor = None, return_v: bool = False):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        v_raw = v if return_v else None
        if v0 is not None and v0_lam is not None:
            lam = v0_lam.type_as(v)
            v = (1.0 - lam) * v + lam * v0
        if ve is not None:
            g = 2.0 * torch.sigmoid(F.linear(x[..., :12], self.ve_gate.weight.type_as(x)))
            v = v + g.unsqueeze(-1).type_as(v) * ve
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        n = getattr(self, "cross_rows", CROSS_ROW)
        if n:
            ks = [self.rotary(k, offset=-j * T).roll(j, dims=0) for j in range(n, 0, -1)]
            vs = [v.roll(j, dims=0) for j in range(n, 0, -1)]
            q, k = self.rotary(q), self.rotary(k)
            k_cat = torch.cat(ks + [k], dim=1)
            v_cat = torch.cat(vs + [v], dim=1)
            if CROSS_ROW_FLEX:
                bm = attn_mask if attn_mask is not None else _cross_row_block_mask(None, B, T, n, q.device)
                y = flex_attention(q.transpose(1, 2), k_cat.transpose(1, 2), v_cat.transpose(1, 2),
                                   block_mask=bm, scale=0.12).transpose(1, 2)
            else:
                y = F.scaled_dot_product_attention(q.transpose(1, 2), k_cat.transpose(1, 2), v_cat.transpose(1, 2),
                                                   attn_mask=_cross_row_mask(B, T, q.device, n) if attn_mask is None else attn_mask,
                                                   scale=0.12).transpose(1, 2)
        else:
            q, k = self.rotary(q), self.rotary(k)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), attn_mask=attn_mask, scale=0.12,
                                               is_causal=(attn_mask is None)).transpose(1, 2)
        if XSA:
            vn = F.normalize(v.float(), dim=-1)
            y = (y.float() - (y.float() * vn).sum(-1, keepdim=True) * vn).type_as(y)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return (y, v_raw) if return_v else y

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int, subspace=False, k_out: int = None):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim, k=k_out) if subspace else Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    _read = lambda self, z: _block_read(self, z)
    def __init__(self, dim: int, hdim: int, subspace=False, smear=False, loops: int = BLOCK_LOOPS,
                 anchored=False, adim: int = 0, first: bool = False,
                 reps: int = 1, k_in: int = None, k_out: int = None, use_ve: bool = False,
                 bg_anchor: bool = False, ffn: int = None, dmix: bool = False, entry_conv: bool = False):
        super().__init__()
        k_in = k_in or SSN_K
        k_out = k_out or SSN_K
        self.anchored = anchored
        if anchored:
            ad = adim or ANCHOR_DIM
            self.anchor_embed = nn.Parameter(torch.empty(VOCAB_SIZE, ad))
            self.anchor_proj = nn.Parameter(torch.empty(dim, ad))
        self.bg_anchored = bg_anchor
        self.entry_conv = nn.Parameter(torch.empty(dim, 3)) if entry_conv else None
        if bg_anchor:
            self.bg_anchor_embed = nn.Parameter(torch.empty(BG_ANCHOR_BUCKETS, BG_ANCHOR_DIM))
            self.bg_anchor_proj = nn.Parameter(torch.empty(dim, BG_ANCHOR_DIM))
        self.use_ve = use_ve
        self.ve_from_anchor = use_ve and ANCHOR_VE and anchored and VE_DIM == 0
        if use_ve:
            if self.ve_from_anchor:
                self.ve_proj = nn.Parameter(torch.empty(dim, adim or ANCHOR_DIM))
            else:
                self.ve_embed = nn.Parameter(torch.empty(VOCAB_SIZE, VE_DIM))
                self.ve_proj = nn.Parameter(torch.empty(dim, VE_DIM))
        self.loops = loops
        self.reps = reps
        if reps > 1 and REP_EMB:
            self.rep_emb = nn.Parameter(torch.empty(reps, dim))
        self.n_passes = reps * loops
        self.dmix = nn.Parameter(torch.empty(self.n_passes, self.n_passes)) if dmix and self.n_passes >= 2 else None
        self.use_unet = UNET_SKIP and self.n_passes >= 4
        if self.use_unet:
            self.unet_w = nn.Parameter(torch.zeros(self.n_passes // 2))
        self.use_x0 = X0_SKIP and self.n_passes >= 4
        if self.use_x0:
            self.x0_lambdas = nn.Parameter(torch.empty(self.n_passes, 2))
        self.use_v0 = V0_SKIP and self.n_passes >= 2
        if self.use_v0:
            self.v0_lambdas = nn.Parameter(torch.zeros(self.n_passes))
        self.smear = smear
        if smear:
            self.smear_gate = nn.Linear(12, 1, bias=False)
            self.smear_lambda = nn.Parameter(torch.zeros(()))
        if UNSHARED:
            self.attns = nn.ModuleList([CausalSelfAttention(dim, head_dim=HEAD_DIM, subspace=subspace, use_ve=use_ve) for _ in range(loops)])
            self.mlps = nn.ModuleList([MLP(dim, ffn or FFN_PASS, subspace=subspace and not (MLP_FULL == 1 or (MLP_FULL == 2 and i < loops - 1)), k_out=k_out)
                                       for i in range(loops)])
            self.norm1s = nn.ModuleList([RMSNorm(dim) for _ in range(loops)])
            self.norm2s = nn.ModuleList([RMSNorm(dim) for _ in range(loops)])
        else:
            self.attn = CausalSelfAttention(dim, head_dim=HEAD_DIM, subspace=subspace, use_ve=use_ve)
            assert MLP_FULL != 2, "MLP_FULL=2 needs UNSHARED"
            self.mlp = MLP(dim, hdim, subspace=subspace and MLP_FULL != 1, k_out=k_out)
            self.norm1 = RMSNorm(dim)
            self.norm2 = RMSNorm(dim)
        self.subspace = subspace
        if first or (not NOBN and not TIE_RW):
            self.read = Basis(dim, k_in)
            if BASIS_OPT == "freeze":
                self.read.basis.requires_grad_(False)
        if subspace and B6 == "full":
            self.write = Basis(k_out, dim)
            if BASIS_OPT == "freeze":
                self.write.basis.requires_grad_(False)
            self.codec_logb = nn.Parameter(torch.empty(k_out))

    def forward(self, z: Tensor, fixed: Tensor, tokens: Tensor = None):
        fx = fixed * FIXED_SCALE if FIXED_SCALE != 1.0 else fixed
        x = z if (NOBN and z.size(-1) == fixed.size(-1)) else fx + self._read(z)
        ae = None
        if self.anchored:
            ae = F.embedding(tokens, self.anchor_embed).type_as(x)
            x = x + F.linear(ae, self.anchor_proj.type_as(x))
        if self.bg_anchored:
            prev = torch.cat([tokens[:, :1], tokens[:, :-1]], dim=1)
            bucket = (prev.long() * 36313 + tokens.long()) % BG_ANCHOR_BUCKETS
            x = x + F.linear(F.embedding(bucket, self.bg_anchor_embed).type_as(x), self.bg_anchor_proj.type_as(x))
        if self.entry_conv is not None:
            w = self.entry_conv.type_as(x)
            x = x + w[:, 0] * x + w[:, 1] * F.pad(x[:, :-1], (0, 0, 1, 0)) + w[:, 2] * F.pad(x[:, :-2], (0, 0, 2, 0))
        ve = None
        if self.use_ve:
            B, T = x.size(0), x.size(1)
            ve_src = ae if self.ve_from_anchor else F.embedding(tokens, self.ve_embed).type_as(x)
            ve = F.linear(ve_src, self.ve_proj.type_as(x)).view(B, T, x.size(-1) // HEAD_DIM, HEAD_DIM)
        if self.smear:
            g = torch.sigmoid(F.linear(x[:, 1:, :12], self.smear_gate.weight.type_as(x)))
            x = torch.cat([x[:, :1], x[:, 1:] + self.smear_lambda.type_as(x) * g * x[:, :-1]], dim=1)
        attn_mask = None
        cross_mask = None
        n_cross = max([getattr(a, "cross_rows", CROSS_ROW) for a in self.attns] if UNSHARED else [getattr(self.attn, "cross_rows", CROSS_ROW)])
        if CROSS_ROW_FLEX and n_cross:
            cross_mask = _cross_row_block_mask(tokens if DOC_MASK else None, x.size(0), x.size(1), n_cross, x.device)
        elif DOC_MASK and tokens is not None and n_cross:
            cross_mask = _cross_row_doc_mask(tokens, n_cross)
        has_plain = any(not getattr(a, "cross_rows", 0) for a in (self.attns if UNSHARED else [self.attn]))
        if DOC_MASK and tokens is not None and has_plain and (CROSS_ROW_PLAIN_DOC or not n_cross):
            eot = (tokens == 50256)
            doc_id = F.pad(eot[:, :-1].to(torch.int32).cumsum(dim=1), (1, 0))
            T_seq = tokens.size(1)
            causal = torch.ones((T_seq, T_seq), dtype=torch.bool, device=x.device).tril()
            attn_mask = ((doc_id[:, :, None] == doc_id[:, None, :]) & causal).unsqueeze(1)
        AM = lambda a: cross_mask if getattr(a, "cross_rows", 0) else attn_mask
        A = (lambda i: self.attns[i]) if UNSHARED else (lambda i: self.attn)
        M = (lambda i: self.mlps[i]) if UNSHARED else (lambda i: self.mlp)
        N1 = (lambda i: self.norm1s[i]) if UNSHARED else (lambda i: self.norm1)
        N2 = (lambda i: self.norm2s[i]) if UNSHARED else (lambda i: self.norm2)
        if not self.subspace:
            skips = [] if self.use_unet else None
            hist = []
            x0 = x if self.use_x0 else None
            v0 = None
            half = self.n_passes // 2
            p_idx = 0
            for rep in range(self.reps):
                if self.reps > 1 and REP_EMB:
                    x = x + self.rep_emb[rep].type_as(x)
                for i in range(self.loops):
                    if self.dmix is not None and p_idx > 0:
                        x = x + sum(self.dmix[p_idx, j].type_as(x) * hist[j] for j in range(p_idx))
                    if self.use_x0:
                        x = self.x0_lambdas[p_idx, 0].type_as(x) * x + self.x0_lambdas[p_idx, 1].type_as(x) * x0
                    if self.use_unet and p_idx >= self.n_passes - half:
                        j_s = p_idx - (self.n_passes - half)
                        x = x + self.unet_w[j_s].type_as(x) * skips[half - 1 - j_s]
                    if self.use_v0:
                        res = A(i)(N1(i)(x), ve=ve, attn_mask=AM(A(i)), v0=v0,
                                   v0_lam=self.v0_lambdas[p_idx] if v0 is not None else None, return_v=(v0 is None))
                        a_out, v0 = res if v0 is None else (res, v0)
                        x = x + a_out
                    else:
                        x = x + A(i)(N1(i)(x), ve=ve, attn_mask=AM(A(i)))
                    x = x + M(i)(N2(i)(x))
                    if self.dmix is not None:
                        hist.append(x)
                    if self.use_unet and p_idx < half:
                        skips.append(x)
                    p_idx += 1
            return x
        if B6 == "full":
            if self.reps > 1 or ((self.use_unet or self.use_x0 or self.use_v0) and MLP_FULL == 1):
                assert MLP_FULL == 1, "SHARED_REPS > 1 / UNET_SKIP / X0_SKIP on subspace stage requires MLP_FULL=1"
                skips = [] if self.use_unet else None
                hist = []
                x0 = x if self.use_x0 else None
                v0 = None
                half = self.n_passes // 2
                p_idx = 0
                for rep in range(self.reps):
                    if self.reps > 1 and REP_EMB:
                        x = x + self.rep_emb[rep].type_as(x)
                    for i in range(self.loops):
                        if self.dmix is not None and p_idx > 0:
                            x = x + sum(self.dmix[p_idx, j].type_as(x) * hist[j] for j in range(p_idx))
                        if self.use_x0:
                            x = self.x0_lambdas[p_idx, 0].type_as(x) * x + self.x0_lambdas[p_idx, 1].type_as(x) * x0
                        if self.use_unet and p_idx >= self.n_passes - half:
                            j_s = p_idx - (self.n_passes - half)
                            x = x + self.unet_w[j_s].type_as(x) * skips[half - 1 - j_s]
                        if self.use_v0:
                            res = A(i)(N1(i)(x), ve=ve, attn_mask=AM(A(i)), v0=v0,
                                       v0_lam=self.v0_lambdas[p_idx] if v0 is not None else None, return_v=(v0 is None))
                            a_out, v0 = res if v0 is None else (res, v0)
                            h = x + a_out
                        else:
                            h = x + A(i)(N1(i)(x), ve=ve, attn_mask=AM(A(i)))
                        x = h + M(i)(N2(i)(h))
                        if self.dmix is not None:
                            hist.append(x)
                        if self.use_unet and p_idx < half:
                            skips.append(x)
                        p_idx += 1
                return rate_quantize(self.write(x - fx), self.codec_logb, self.index)
            for i in range(self.loops - 1):
                h = x + A(i)(N1(i)(x), ve=ve, attn_mask=AM(A(i)))
                x = h + (M(i)(N2(i)(h)) if MLP_FULL else self._read(M(i)(N2(i)(h))))
            j = self.loops - 1
            h = x + A(j)(N1(j)(x), ve=ve, attn_mask=AM(A(j)))
            if MLP_FULL == 1:
                return rate_quantize(self.write(h + M(j)(N2(j)(h)) - fx), self.codec_logb, self.index)
            return rate_quantize(self.write(h - fx) + M(j)(N2(j)(h)), self.codec_logb, self.index)
        z = z + self.attn(self.norm1(x), ve=ve, attn_mask=attn_mask)
        return z + self.mlp(self.norm2(fx + self._read(z)))

def _block_read(self, z):
    tied = getattr(self, "_tied_write", None)
    if TIE_RW and tied:
        return F.linear(z, tied[0].basis.t().type_as(z))
    return self.read(z)

class _AuxLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, aux):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return g, torch.ones((), dtype=g.dtype, device=g.device)

@torch.compiler.disable
def rate_quantize(c: Tensor, logb: Tensor, boundary: int = 0):
    rms = c.float().pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
    if RMS_ALPHA != 1:
        ref = rms.mean().clamp_min(1e-30)
        rms = ref * (rms / ref).pow(RMS_ALPHA)
    scale = (rms * fwd_step(boundary)).to(torch.bfloat16).float()
    y = c.float() / scale
    q = y.round().clamp(-127, 127)
    c_hat = (y + (q - y).detach()) * scale
    if torch.is_grad_enabled():
        yt = y + torch.rand_like(y) - 0.5
        b = logb.float().exp()
        F = lambda v: 0.5 + 0.5 * torch.sign(v) * (1 - torch.exp(-v.abs() / b))
        bits = -torch.log2((F(yt + 0.5) - F(yt - 0.5)).clamp_min(1e-9)).sum()
        c_hat = _AuxLoss.apply(c_hat, RATE_LAMBDA * bits)
    return c_hat.type_as(c), scale

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = SubspaceEmbedding(vocab_size)
        self.blocks = nn.ModuleList([Block(model_dim, FFN_HIDDEN,
                                           subspace=(not NOBN) and i < num_layers - 1,
                                           smear=(i in SMEAR_STAGES) if SMEAR_STAGES is not None else ((i == 0) or (LATE_SMEAR and i >= num_layers - 2)), loops=STAGE_LOOPS[i],
                                           anchored=(not NOBN) and ((ANCHOR_DIM > 0 and i > 0) or (ANCHOR0_DIM > 0 and i == 0)),
                                           adim=ANCHOR0_DIM if i == 0 else ANCHOR_DIM, first=i == 0,
                                           reps=SHARED_REPS[i],
                                           k_in=EMBED_DIM if i == 0 else K_LIST[i - 1],
                                           k_out=K_LIST[i] if i < num_layers - 1 else SSN_K,
                                           use_ve=(not NOBN) and ((VE_DIM > 0 and i in VE_STAGES) or (ANCHOR_VE and ANCHOR_DIM > 0 and i > 0)),
                                           bg_anchor=i in BG_ANCHOR_STAGES,
                                           ffn=FFN_PASS_LIST[i] if FFN_PASS_LIST is not None else None,
                                           dmix=i in DMIX_STAGES, entry_conv=i in ENTRY_CONV_STAGES)
                                     for i in range(num_layers)])
        for i, b in enumerate(self.blocks):
            b.index = i
            for mod in b.modules():
                if isinstance(mod, CausalSelfAttention):
                    mod.cross_rows = CROSS_ROW if i in CROSS_ROW_STAGES else 0
            if i in CROSS_ROW_LAYERS and UNSHARED:
                for li, att in enumerate(b.attns):
                    att.cross_rows = att.cross_rows if li in CROSS_ROW_LAYERS[i] else 0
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
def encode(x: Tensor, tokens: Tensor, scale: Tensor = None) -> Tensor:
    coords = x.to(torch.bfloat16)
    id_slot = tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)
    return torch.cat([coords, scale.to(torch.bfloat16), id_slot], dim=-1)

@torch.compiler.disable
def decode(x: Tensor):
    k = x.shape[-1] - 2
    # clamp: torch's shape inference runs the stage once on an uninitialized recv buffer
    tokens = x[..., k + 1].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
    # contiguous: a strided GEMM input picks a different cuBLAS path (different bf16 bits)
    coords = x[..., :k].contiguous()
    return coords, tokens

RANS_L, PROB_BITS = 1 << 16, 12
PROB_SCALE = 1 << PROB_BITS
LANES = 512 if COMPACT_FRAME else 4096

def rans_table(sym: Tensor, k: int):
    cnt = torch.bincount(sym, minlength=k).to(torch.int64)
    f = cnt * PROB_SCALE // cnt.sum()
    f = torch.where((cnt > 0) & (f == 0), torch.ones_like(f), f)
    f[torch.argmax(f)] += PROB_SCALE - f.sum()
    cum = torch.cumsum(f, 0) - f
    return f, cum

def _encode_torch(sym, f, cum, lanes):
    W = sym.numel() // lanes
    s = sym.view(lanes, W)
    x = torch.full((lanes,), RANS_L, dtype=torch.int64, device=sym.device)
    words = torch.zeros(lanes, W, dtype=torch.int64, device=sym.device)
    cnt = torch.zeros(lanes, dtype=torch.int64, device=sym.device)
    ar = torch.arange(lanes, device=sym.device)
    for i in range(W - 1, -1, -1):
        fi, ci = f[s[:, i]], cum[s[:, i]]
        emit = x >= (fi << 20)
        words[ar[emit], cnt[emit]] = x[emit] & 0xFFFF
        cnt += emit
        x = torch.where(emit, x >> 16, x)
        x = (x // fi) * PROB_SCALE + x % fi + ci
    return words, cnt, x

def _decode_torch(stream, offs, cnt, states, f, cum, symtab, lanes, W):
    x = states.clone()
    ptr = offs + cnt - 1
    out = torch.empty(lanes, W, dtype=torch.int64, device=stream.device)
    for i in range(W):
        slot = x & (PROB_SCALE - 1)
        s = symtab[slot]
        out[:, i] = s
        x = f[s] * (x >> PROB_BITS) + slot - cum[s]
        need = x < RANS_L
        w = stream[ptr.clamp(0, max(stream.numel() - 1, 0))] if stream.numel() else torch.zeros_like(ptr)
        x = torch.where(need, (x << 16) | w, x)
        ptr = ptr - need.long()
    return out.view(-1)

if triton is not None:
    @triton.jit
    def _encode_kernel(sym_ptr, f_ptr, cum_ptr, words_ptr, cnt_ptr, state_ptr, lanes, W, BLOCK: tl.constexpr):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = lane < lanes
        x = tl.full((BLOCK,), 65536, tl.int64)
        c = tl.zeros((BLOCK,), tl.int64)
        for j in range(W):
            i = W - 1 - j
            s = tl.load(sym_ptr + lane.to(tl.int64) * W + i, mask=ok, other=0)
            fi = tl.load(f_ptr + s, mask=ok, other=1)
            ci = tl.load(cum_ptr + s, mask=ok, other=0)
            emit = (x >= (fi << 20)) & ok
            tl.store(words_ptr + lane.to(tl.int64) * W + c, x & 0xFFFF, mask=emit)
            c = c + emit.to(tl.int64)
            x = tl.where(emit, x >> 16, x)
            x = (x // fi) * 4096 + x % fi + ci
        tl.store(cnt_ptr + lane, c, mask=ok)
        tl.store(state_ptr + lane, x, mask=ok)

    @triton.jit
    def _decode_kernel(stream_ptr, off_ptr, cnt_ptr, state_ptr, f_ptr, cum_ptr, tab_ptr, out_ptr, lanes, W, n_words,
                       BLOCK: tl.constexpr):
        lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = lane < lanes
        x = tl.load(state_ptr + lane, mask=ok, other=65536)
        ptr = tl.load(off_ptr + lane, mask=ok, other=0) + tl.load(cnt_ptr + lane, mask=ok, other=0) - 1
        for i in range(W):
            slot = x & 4095
            s = tl.load(tab_ptr + slot, mask=ok, other=0)
            tl.store(out_ptr + lane.to(tl.int64) * W + i, s, mask=ok)
            x = tl.load(f_ptr + s, mask=ok, other=1) * (x >> 12) + slot - tl.load(cum_ptr + s, mask=ok, other=0)
            need = (x < 65536) & ok
            w = tl.load(stream_ptr + tl.minimum(tl.maximum(ptr, 0), n_words - 1), mask=need & (n_words > 0), other=0)
            x = tl.where(need, (x << 16) | w, x)
            ptr = ptr - need.to(tl.int64)

    @triton.jit
    def _ar1_decode_kernel(sym_ptr, a_ptr, out_ptr, B, T, K, BLOCK: tl.constexpr):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = idx < (B * K)
        b = idx // K
        j = idx % K
        a = tl.load(a_ptr + j, mask=ok, other=0).to(tl.int32)
        base = b.to(tl.int64) * T * K + j.to(tl.int64)
        prev = tl.zeros((BLOCK,), tl.int32)
        for t in range(T):
            off = base + t * K
            s = tl.load(sym_ptr + off, mask=ok, other=256).to(tl.int32)
            pred = (prev * a) >> 7
            r = ((pred + s) & 511) - 256
            tl.store(out_ptr + off, r, mask=ok)
            prev = r

def ar1_decode(sym_btk: Tensor, a_i8: Tensor) -> Tensor:
    B, T, K = sym_btk.shape
    sym32 = sym_btk.contiguous().to(torch.int32)
    a8 = a_i8.contiguous()
    if triton is not None and sym32.is_cuda:
        out = torch.empty((B, T, K), dtype=torch.int32, device=sym32.device)
        _ar1_decode_kernel[(triton.cdiv(B * K, 128),)](sym32, a8, out, B, T, K, BLOCK=128)
        return out
    out = torch.empty((B, T, K), dtype=torch.int32, device=sym32.device)
    a32 = a8.to(torch.int32)
    prev = torch.zeros((B, K), dtype=torch.int32, device=sym32.device)
    for t in range(T):
        pred = (prev * a32) >> 7
        r = ((pred + sym32[:, t, :]) & 511) - 256
        out[:, t, :] = r
        prev = r
    return out

def rans_encode(sym: Tensor, k: int, use_triton=None):
    sym = sym.reshape(-1).to(torch.int64).clamp_(0, k - 1)
    lanes, W = LANES, sym.numel() // LANES
    f, cum = rans_table(sym, k)
    if use_triton is None:
        use_triton = triton is not None and sym.is_cuda
    if use_triton:
        words = torch.zeros(lanes, W, dtype=torch.int64, device=sym.device)
        cnt = torch.empty(lanes, dtype=torch.int64, device=sym.device)
        st = torch.empty(lanes, dtype=torch.int64, device=sym.device)
        _encode_kernel[(triton.cdiv(lanes, 32),)](sym, f, cum, words, cnt, st, lanes, W, BLOCK=32)
    else:
        words, cnt, st = _encode_torch(sym, f, cum, lanes)
    stream = words[torch.arange(W, device=sym.device)[None, :] < cnt[:, None]]
    return f, stream, cnt, st

def rans_decode(f: Tensor, stream: Tensor, cnt: Tensor, states: Tensor, n: int, use_triton=None):
    lanes, W = LANES, n // LANES
    f = f.to(torch.int64).clamp(0, PROB_SCALE)
    cum = torch.cumsum(f, 0) - f
    symtab = torch.searchsorted(torch.cumsum(f, 0), torch.arange(PROB_SCALE, device=f.device), right=True).clamp_(max=f.numel() - 1)
    cnt = cnt.clamp(0, W)
    offs = torch.cumsum(cnt, 0) - cnt
    if use_triton is None:
        use_triton = triton is not None and stream.is_cuda
    if use_triton:
        out = torch.empty(lanes * W, dtype=torch.int64, device=stream.device)
        _decode_kernel[(triton.cdiv(lanes, 32),)](stream, offs, cnt, states, f, cum, symtab, out, lanes, W, stream.numel(), BLOCK=32)
        return out
    return _decode_torch(stream, offs, cnt, states, f, cum, symtab, lanes, W)

def _u16(x: Tensor) -> Tensor:
    return torch.stack([x & 255, (x >> 8) & 255], dim=-1).to(torch.uint8).reshape(-1)

def _from_u16(b: Tensor) -> Tensor:
    b = b.reshape(-1, 2).to(torch.int64)
    return b[:, 0] | (b[:, 1] << 8)

def _u32(x: Tensor) -> Tensor:
    return torch.stack([(x >> (8 * i)) & 255 for i in range(4)], dim=-1).to(torch.uint8).reshape(-1)

def _from_u32(b: Tensor) -> Tensor:
    b = b.reshape(-1, 4).to(torch.int64)
    return b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)

def rans_frame(sym: Tensor, k: int, side: Tensor) -> Tensor:
    f, stream, cnt, st = rans_encode(sym, k)
    return torch.cat([_u16(f), _u16(cnt), _u32(st), side.reshape(-1), _u16(stream)])

def rans_unframe(buf: Tensor, n: int, k: int, side_bytes: int):
    o = 0
    f = _from_u16(buf[o:o + 2 * k]); o += 2 * k
    cnt = _from_u16(buf[o:o + 2 * LANES]); o += 2 * LANES
    st = _from_u32(buf[o:o + 4 * LANES]); o += 4 * LANES
    side = buf[o:o + side_bytes]; o += side_bytes
    m = n
    stream = _from_u16(buf[o:o + 2 * min(m, (buf.numel() - o) // 2)])
    return rans_decode(f, stream, cnt, st, n), side

FRAME = SSN_K + 4
GRAD_FRAME = SSN_K // 2 + 2
GRAD_MAX = 7
GRAD_ROT = False
_HAD = {}
GRAD_DITHER_C = 1.15
_flist = lambda name: None
CODEC_STEPS = _flist("CODEC_STEPS") or [0.20,0.20,0.20,0.20,0.20,0.20,0.26]
GRAD_DITHER_CS = _flist("GRAD_DITHER_CS")
GRAD_ABS = True
ANNEAL_STEPS = 0
ANNEAL_FRAC = 0.95
LR_TAIL = 0.03
LR_SCALE = 1
TRAIN_STEPS = 0
RMS_ALPHA = 1
PHASE_UNTIL = 0
PHASE_CODEC_STEP = 0
PHASE_DITHER_C = 0
_STEP = dict(now=0, total=1)
_MY_STAGE = dict(i=0)

def _phase1() -> bool:
    return PHASE_UNTIL > 0 and _STEP["now"] < PHASE_UNTIL * _STEP["total"]

def fwd_step(boundary: int) -> float:
    if _phase1() and PHASE_CODEC_STEP > 0:
        return PHASE_CODEC_STEP
    return CODEC_STEPS[boundary] if CODEC_STEPS else CODEC_STEP

def grad_c(boundary: int) -> float:
    if _phase1() and PHASE_DITHER_C > 0:
        return PHASE_DITHER_C
    return GRAD_DITHER_CS[boundary] if GRAD_DITHER_CS else GRAD_DITHER_C
_DITHER = dict(n=int.from_bytes(os.urandom(4), "little") >> 1)

def _dither(shape, seed: int, device) -> Tensor:
    g = torch.Generator(device=device); g.manual_seed(seed)
    return torch.rand(shape, generator=g, device=device) - 0.5

def hadamard(device, k: int = SSN_K) -> Tensor:
    key = (device, k)
    if key not in _HAD:
        H = torch.ones(1, 1)
        while H.size(0) < k:
            H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
        _HAD[key] = (H / k**0.5).to(device)
    return _HAD[key]

B27_ALPHA = 0.05
_B27 = dict(train=False, replay=False, stage=0, b={})

@torch.compiler.disable
def _b27_flags(stage: int):
    _B27["train"] = torch.is_grad_enabled()
    _B27["replay"] = torch._C._current_graph_task_id() != -1
    _B27["stage"] = stage

def _b27_state(boundary: int, k: int, device) -> dict:
    st = _B27["b"].get(boundary)
    if st is None or st["send"].device != device or st["send"].size(1) != k:
        z = lambda: torch.zeros(VOCAB_SIZE, k, dtype=torch.float32, device=device)
        st = _B27["b"][boundary] = dict(send=z(), recv=z(), sent=0, recvd=0, skip_send=True, skip_recv=True, cache={})
    return st

def _b27_update(T: Tensor, tok: Tensor, q: Tensor):
    uniq, inv = torch.unique(tok, return_inverse=True)
    sums = torch.zeros(uniq.numel(), q.size(1), dtype=torch.int64, device=q.device).index_add_(0, inv, q.to(torch.int64))
    cnt = torch.bincount(inv, minlength=uniq.numel()).to(torch.float32).unsqueeze(1)
    T[uniq] += B27_ALPHA * (sums.to(torch.float32) / cnt - T[uniq])

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    if NOBN:
        return t.detach().clone(), t.numel() * t.element_size()
    k = t.shape[-1] - 2
    rows = t.detach().reshape(-1, k + 2)
    coords = rows[:, :k].float()
    if backward and GRAD_DITHER_C > 0:
        C = grad_c(_MY_STAGE["i"] - 1)
        if GRAD_ABS:
            scale = (coords.pow(2).mean().sqrt() * C).clamp_min(1e-30).to(torch.bfloat16).reshape(1, 1).expand(coords.shape[0], 1)
        else:
            scale = (coords.pow(2).mean(dim=1, keepdim=True).sqrt() * C).clamp_min(1e-30).to(torch.bfloat16)
        _DITHER["n"] += 1
        seed = (_DITHER["n"] * 0x9E3779B1) % (1 << 31)
        q = (coords / scale.float() + _dither(coords.shape, seed, coords.device)).round().clamp_(-127, 127)
        hdr = torch.tensor([seed], dtype=torch.int32).view(torch.uint8).to(coords.device)
        side = scale[:1].contiguous().view(torch.uint8) if GRAD_ABS else scale.contiguous().view(torch.uint8)
        frame = torch.cat([hdr, rans_frame((q + 127).to(torch.int64), 256, side)])
    elif backward:
        if GRAD_ROT:
            coords = coords @ hadamard(coords.device, k)
        scale = (coords.abs().amax(dim=1, keepdim=True) / GRAD_MAX).clamp_min(1e-30).to(torch.bfloat16)
        q = (coords / scale.float() + torch.rand_like(coords)).floor().clamp_(-GRAD_MAX, GRAD_MAX)
        codes = (q + GRAD_MAX).to(torch.int64)
        frame = rans_frame(codes, 16, scale.view(torch.uint8))
    else:
        scale = rows[:, k:k + 1].contiguous()
        if COMPACT_FRAME and SCALE_8BIT:
            sc_i = (scale.float().clamp_min(1e-12).log2() * 16.0).round().clamp(-128, 127)
            sc_u8 = (sc_i + 128.0).to(torch.int64).view(-1)
            sc_dec = torch.exp2(sc_i / 16.0)
            q = (coords / sc_dec).round().clamp_(-127, 127).nan_to_num_(0)
        else:
            q = (coords / scale.float().clamp_min(1e-30)).round().clamp_(-127, 127).nan_to_num_(0)
        side = torch.cat([scale.view(torch.uint8), rows[:, k + 1:].contiguous().view(torch.uint8)], dim=1)
        tok = rows[:, k + 1].contiguous().view(torch.uint16).to(torch.int64).clamp_(max=VOCAB_SIZE - 1)
        st = _b27_state(_B27["stage"] + 1, k, t.device)
        T = st["send"]
        r = (q - T[tok].round().clamp(-127, 127)).clamp(-254, 254) if _B27["train"] else q
        live = _B27["train"] and not _B27["replay"]
        skip = live and st["skip_send"]
        hdr_val = -1 if skip else st["sent"]
        if COMPACT_FRAME and SCALE_8BIT:
            if AR1_WIRE and t.ndim == 3:
                B_w, T_w = t.shape[0], t.shape[1]
                sc_bt = sc_u8.view(B_w, T_w)
                sc_enc = torch.cat([sc_bt[:, :1], (sc_bt[:, 1:] - sc_bt[:, :-1]) & 255], dim=1).reshape(-1)
                hi_sym = torch.cat([sc_enc, side[:, 3].to(torch.int64)])
                lo_raw = side[:, 2].contiguous()
                hi_frame = rans_frame(hi_sym, 256, lo_raw)
                r_bt = r.to(torch.int32).view(B_w, T_w, k)
                rp, rc = r_bt[:, :-1, :].float(), r_bt[:, 1:, :].float()
                a_i8 = ((rc * rp).sum((0, 1)) / (rp * rp).sum((0, 1)).clamp_min(1e-6) * 128.0).round().clamp(-120, 120).to(torch.int8)
                pred = torch.zeros_like(r_bt)
                pred[:, 1:, :] = (r_bt[:, :-1, :] * a_i8.to(torch.int32)) >> 7
                sym = ((r_bt - pred + 256) & 511).reshape(-1).to(torch.int64)
                code_frame = rans_frame(sym, 512, a_i8.view(torch.uint8))
            else:
                hi_sym = torch.cat([sc_u8, side[:, 3].to(torch.int64)])
                lo_raw = side[:, 2].contiguous()
                hi_frame = rans_frame(hi_sym, 256, lo_raw)
                code_frame = rans_frame((r + 254).to(torch.int64), 512, torch.empty(0, dtype=torch.uint8, device=t.device))
            hdr = torch.tensor([hdr_val, hi_frame.numel()], dtype=torch.int32).view(torch.uint8).to(t.device)
            frame = torch.cat([hdr, hi_frame, code_frame])
        elif COMPACT_FRAME:
            hi_sym = torch.cat([side[:, 1], side[:, 3]]).to(torch.int64)
            lo_raw = torch.cat([side[:, 0], side[:, 2]])
            hi_frame = rans_frame(hi_sym, 256, lo_raw)
            code_frame = rans_frame((r + 254).to(torch.int64), 512, torch.empty(0, dtype=torch.uint8, device=t.device))
            hdr = torch.tensor([hdr_val, hi_frame.numel()], dtype=torch.int32).view(torch.uint8).to(t.device)
            frame = torch.cat([hdr, hi_frame, code_frame])
        else:
            hdr = torch.tensor([hdr_val], dtype=torch.int32).view(torch.uint8).to(t.device)
            frame = torch.cat([hdr, rans_frame((r + 254).to(torch.int64), 512, side)])
        if skip:
            st["skip_send"] = False
        elif live:
            _b27_update(T, tok, q)
            st["sent"] += 1
    payload = t.new_zeros(t.shape)
    cap = payload.numel() * payload.element_size()
    assert frame.numel() <= cap, f"coded frame {frame.numel()} B exceeds payload {cap} B"
    payload.view(-1).view(torch.uint8)[:frame.numel()] = frame
    return payload, frame.numel()

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    if NOBN:
        return payload.view(dtype).view(shape)
    k = shape[-1] - 2
    n = torch.Size(shape).numel() // shape[-1]
    buf = payload.reshape(-1).view(torch.uint8)
    if backward and GRAD_DITHER_C > 0:
        seed = int(buf[:4].cpu().view(torch.int32)[0])
        codes, side = rans_unframe(buf[4:], n * k, 256, 2 if GRAD_ABS else n * 2)
        scale = side.view(-1, 2).contiguous().view(torch.bfloat16).expand(n, 1) if GRAD_ABS else side.view(n, 2).contiguous().view(torch.bfloat16)
        u = _dither((n, k), seed, buf.device)
        coords = ((codes.view(n, k).float() - 127 - u) * scale.float())
        coords = torch.where(scale.float() > 1e-29, coords, torch.zeros_like(coords)).to(dtype)
        return torch.cat([coords, coords.new_zeros(n, 2)], dim=1).view(shape)
    if backward:
        codes, side = rans_unframe(buf, n * k, 16, n * 2)
        scale = side.view(n, 2).contiguous().view(torch.bfloat16)
        coords = (codes.view(n, k).float() - GRAD_MAX) * scale.float()
        if GRAD_ROT:
            coords = coords @ hadamard(coords.device, k)
        coords = coords.to(dtype)
        return torch.cat([coords, coords.new_zeros(n, 2)], dim=1).view(shape)
    if COMPACT_FRAME and SCALE_8BIT:
        hdr_i32 = buf[:8].cpu().view(torch.int32)
        hdr = int(hdr_i32[0])
        hi_len = int(hdr_i32[1])
        min_code = 2 * 512 + 6 * LANES + (k if (AR1_WIRE and len(shape) == 3) else 0)
        off = min(max(8 + hi_len, 8), max(8, buf.numel() - min_code))
        hi_sym, lo_raw = rans_unframe(buf[8:], 2 * n, 256, n)
        sc_u8_dec = hi_sym[:n]
        if AR1_WIRE and len(shape) == 3:
            sc_u8_dec = (torch.cumsum(sc_u8_dec.view(shape[0], shape[1]), dim=1) & 255).reshape(-1)
        scale = torch.exp2((sc_u8_dec.float() - 128.0) / 16.0).unsqueeze(1)
        tok_u8 = torch.stack([lo_raw, hi_sym[n:].to(torch.uint8)], dim=1).contiguous()
        tok = tok_u8.view(torch.uint16).view(-1).to(torch.int64).clamp_(max=VOCAB_SIZE - 1)
        if AR1_WIRE and len(shape) == 3:
            codes, a_raw = rans_unframe(buf[off:], n * k, 512, k)
            r_dec = ar1_decode(codes.view(shape[0], shape[1], k), a_raw.view(torch.int8)).view(n, k).float()
        else:
            codes, _ = rans_unframe(buf[off:], n * k, 512, 0)
            r_dec = codes.view(n, k).float() - 254
        id_slot = tok_u8.view(dtype)
    elif COMPACT_FRAME:
        hdr_i32 = buf[:8].cpu().view(torch.int32)
        hdr = int(hdr_i32[0])
        hi_len = int(hdr_i32[1])
        min_code = 2 * 512 + 6 * LANES
        off = min(max(8 + hi_len, 8), max(8, buf.numel() - min_code))
        hi_sym, lo_raw = rans_unframe(buf[8:], 2 * n, 256, 2 * n)
        scale = torch.stack([lo_raw[:n], hi_sym[:n].to(torch.uint8)], dim=1).contiguous().view(torch.bfloat16)
        tok_u8 = torch.stack([lo_raw[n:], hi_sym[n:].to(torch.uint8)], dim=1).contiguous()
        tok = tok_u8.view(torch.uint16).view(-1).to(torch.int64).clamp_(max=VOCAB_SIZE - 1)
        codes, _ = rans_unframe(buf[off:], n * k, 512, 0)
        r_dec = codes.view(n, k).float() - 254
        id_slot = tok_u8.view(dtype)
    else:
        hdr = int(buf[:4].cpu().view(torch.int32)[0])
        codes, side = rans_unframe(buf[4:], n * k, 512, n * 4)
        side = side.view(n, 4)
        scale = side[:, :2].contiguous().view(torch.bfloat16)
        tok = side[:, 2:].contiguous().view(torch.uint16).view(-1).to(torch.int64).clamp_(max=VOCAB_SIZE - 1)
        r_dec = codes.view(n, k).float() - 254
        id_slot = side[:, 2:].contiguous().view(dtype)
    st = _b27_state(_B27["stage"], k, payload.device)
    T = st["recv"]
    if _B27["train"] and _B27["replay"]:
        q = st["cache"][hdr].float()
    else:
        q = (r_dec + (T[tok].round().clamp(-127, 127) if _B27["train"] else 0)).clamp(-127, 127)
    if _B27["train"] and not _B27["replay"]:
        if st["skip_recv"]:
            st["skip_recv"] = False
        else:
            if hdr != st["recvd"]:
                raise RuntimeError(f"predictor desync: frame counter {hdr}, receiver counter {st['recvd']}")
            _b27_update(T, tok, q)
            st["recvd"] += 1
        st["cache"][hdr] = q.to(torch.int16)
        for ck in [ck for ck in st["cache"] if ck < hdr - 32]:
            del st["cache"][ck]
    coords = (q * scale.float()).to(dtype)
    return torch.cat([coords, coords.new_zeros(n, 1), id_slot], dim=1).view(shape)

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
        self.stage_index = stage_index
        _MY_STAGE["i"] = stage_index
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        if self.is_first:
            self.embed = gpt.embed
        self.block = gpt.blocks[stage_index]              # 1 layer per stage
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            k_in = MODEL_DIM if NOBN else K_LIST[stage_index - 1]
            self.wire_meta = ((mbs, 1024, k_in + 2), torch.bfloat16)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        _b27_flags(self.stage_index)
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.embed(tokens)
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, tokens = decode(x)

        x = self.block(x, F.embedding(tokens, ssn["fixed"]).type_as(x), tokens)
        if self.is_last:                 # returns the per-microbatch loss scalar
            logits = self.proj(self.norm2(x)).float()
            logits = LOGIT_CAP * logits * (logits.square() + LOGIT_CAP**2).rsqrt()
            return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        if NOBN:
            x, scale = x, x.new_ones(x.shape[:-1] + (1,))
        else:
            x, scale = x
        x = encode(x, tokens, scale)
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
def muon_update(grad, momentum, second_momentum, mu=0.95, beta2=0.95, nesterov=True, aspect_scale=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update).float()
    norm0 = update.norm()
    second_momentum.lerp_(update.square().mean(dim=-1, keepdim=True), 1 - beta2)
    update = update / (second_momentum.sqrt() + 1e-10)
    update = update * (norm0 / (update.norm() + 1e-10))
    if aspect_scale:
        update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

EMA_NEST_BETA = 0.5
EMA_NEST_GAMMA = 0.99
EMA_NEST_WARM = 0.16
EMA_NEST_REST = 0.76

class EMANesterov:
    def __init__(self, params, wp_alpha: float = 0.0):
        self.params = list(params)
        self.param_groups = [dict(params=[], lr=1.0)]
        self.x = [p.detach().float().clone() for p in self.params]
        self.m = [torch.zeros_like(x) for x in self.x]
        self.wp_alpha = wp_alpha
        self.d = [torch.zeros_like(x) for x in self.x] if wp_alpha > 0 else None
        self.wp_off = [torch.zeros_like(x) for x in self.x] if wp_alpha > 0 else None

    @torch.no_grad()
    def step(self):
        t1 = _STEP["now"] + 1
        frac = t1 / max(_STEP["total"], 1)
        beta = EMA_NEST_BETA * self.param_groups[0]["lr"] if (EMA_NEST_BETA > 0 and EMA_NEST_WARM < frac <= EMA_NEST_REST) else 0.0
        wp = self.wp_alpha if (self.wp_alpha > 0 and frac < 0.95) else 0.0
        for i, (p, x, m) in enumerate(zip(self.params, self.x, self.m)):
            new = p.float()
            if self.wp_off is not None:
                new = new - self.wp_off[i]
            dx = new - x
            m.mul_(EMA_NEST_GAMMA).add_(dx, alpha=1 - EMA_NEST_GAMMA)
            x.copy_(new)
            out = (new + beta * m) if beta else new
            if self.d is not None:
                d = self.d[i]
                d.mul_(STAGE_WP_EMA).add_(dx, alpha=1 - STAGE_WP_EMA)
                off = wp * d if wp else torch.zeros_like(d)
                self.wp_off[i].copy_(off)
                out = out + off
            p.copy_(out)

def _polar32(G: Tensor) -> Tensor:
    X = G.float()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm() + 1e-7)
    for _ in range(16):
        A = X @ X.mT
        X = 1.5 * X - 0.5 * A @ X
    return X.mT if tall else X

class SPEL(torch.optim.Optimizer):
    def __init__(self, params, lr=0.002, mu=0.95, **_):
        super().__init__(params, dict(lr=lr, mu=mu))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                t = p.size(0) < p.size(1)
                A = (p.mT if t else p).float()
                g = (p.grad.mT if t else p.grad).float()
                gR = g - A @ (0.5 * (A.mT @ g + g.mT @ A))
                st = self.state[p]
                m = st.setdefault("m", torch.zeros_like(gR))
                m.mul_(group["mu"]).add_(gR, alpha=1 - group["mu"])
                A = _polar32(A - group["lr"] * _polar32(m))
                p.copy_((A.mT if t else A).to(p.dtype))

class ClipGradNorm(torch.optim.Optimizer):
    def __init__(self, params, max_norm):
        super().__init__(list(params), dict(lr=0.0, max_norm=max_norm))
        self.ema, self.n = 0.0, 0

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            ps = [p for p in g["params"] if p.grad is not None]
            norm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in ps])))
            if self.n >= 50 and norm > g["max_norm"] * self.ema:
                for p in ps:
                    p.grad.mul_(g["max_norm"] * self.ema / norm)
                norm = g["max_norm"] * self.ema
            self.ema = norm if self.n == 0 else 0.95 * self.ema + 0.05 * norm
            self.n += 1

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95, aspect_scale=True):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu, aspect_scale=aspect_scale)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            asc = group["aspect_scale"]
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                    state["second_momentum"] = torch.zeros(p.size(-2), 1, device=p.device, dtype=torch.float32)
                # mu as a tensor: the momentum warmup must not retrigger compilation
                update = muon_update(p.grad, state["momentum"], state["second_momentum"],
                                     mu=p.new_tensor(group["mu"]), aspect_scale=asc)
                mask = (update * p > 0).to(p.dtype)
                p.addcmul_(p, mask, value=-group["lr"] * group["weight_decay"])
                p.add_(update.to(p.dtype), alpha=-group["lr"])


########################################
########################################

class BasisRotatedAdamW(torch.optim.Optimizer):

    def __init__(self, params, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, beta_r=0.95, freq=10, two_sided=False, max_dim=1536):
        super().__init__(params, dict(lr=0.0, betas=betas, eps=eps, weight_decay=weight_decay,
                                      beta_r=beta_r, freq=freq, two_sided=two_sided, max_dim=max_dim))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, (b1, b2), eps, wd = g["lr"], g["betas"], g["eps"], g["weight_decay"]
            br, freq, two_sided, max_dim = g["beta_r"], g["freq"], g["two_sided"], g["max_dim"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                orig_shape = p.grad.shape
                grad = p.grad.float().reshape(-1, orig_shape[-1])
                m_dim, n_dim = grad.shape
                use_l = (two_sided and m_dim <= max_dim) or (m_dim < n_dim and m_dim <= max_dim)
                use_r = (two_sided and n_dim <= max_dim) or (not use_l)
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(grad)
                    st["v"] = torch.zeros_like(grad)
                    if use_l:
                        st["L"] = torch.zeros((m_dim, m_dim), dtype=torch.float32, device=grad.device)
                        st["QL"] = torch.eye(m_dim, dtype=torch.float32, device=grad.device)
                    if use_r:
                        st["R"] = torch.zeros((n_dim, n_dim), dtype=torch.float32, device=grad.device)
                        st["QR"] = torch.eye(n_dim, dtype=torch.float32, device=grad.device)
                st["step"] += 1
                t = st["step"]
                if use_l:
                    st["L"].mul_(br).addmm_(grad, grad.t(), alpha=1.0 - br)
                    if t == 1 or t % freq == 0:
                        eye = torch.eye(m_dim, dtype=torch.float32, device=grad.device)
                        _, st["QL"] = torch.linalg.eigh(0.5 * (st["L"] + st["L"].t()) + 1e-8 * eye)
                if use_r:
                    st["R"].mul_(br).addmm_(grad.t(), grad, alpha=1.0 - br)
                    if t == 1 or t % freq == 0:
                        eye = torch.eye(n_dim, dtype=torch.float32, device=grad.device)
                        _, st["QR"] = torch.linalg.eigh(0.5 * (st["R"] + st["R"].t()) + 1e-8 * eye)
                st["m"].mul_(b1).add_(grad, alpha=1.0 - b1)
                g_rot = grad
                m_rot = st["m"].mul(b1).add_(grad, alpha=1.0 - b1) if SOAP_NESTEROV else st["m"]
                if use_l:
                    QL = st["QL"]
                    g_rot = QL.t() @ g_rot
                    m_rot = QL.t() @ m_rot
                if use_r:
                    QR = st["QR"]
                    g_rot = g_rot @ QR
                    m_rot = m_rot @ QR
                st["v"].mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)
                bc1, bc2 = 1.0 - b1**t, 1.0 - b2**t
                u = (m_rot / bc1) / ((st["v"] / bc2).sqrt() + eps)
                if use_l:
                    u = st["QL"] @ u
                if use_r:
                    u = u @ st["QR"].t()
                if wd:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(u.reshape(orig_shape).type_as(p.data), alpha=-lr)


class Schedule1F1BAsync(Schedule1F1B):

    def __init__(self, *args, **kwargs):
        PipelineScheduleSingle.__init__(self, *args, **kwargs)
        M, P = self._n_microbatches, self._num_stages
        self.lags = LAG_LIST
        r = self._stage.stage_index
        self.lag = self.lags[r]
        self.p_in = (self.lags[r - 1] - self.lags[r] - 1) if r > 0 else 0
        self.p_out = (self.lags[r] - self.lags[r + 1] - 1) if r < P - 1 else 0
        max_lag = max(self.lags) + 3
        self.slots = M * (-(-max_lag // M) + 1)
        self.fwd_done, self.bwd_done = 0, 0
        self.fwd_recvd = 0
        self.fwd_sends = []
        self.bwd_sends = []
        self.prefetched_bwd = []

    def _initialize_stage(self, *args, **kwargs):
        n = self._n_microbatches
        self._n_microbatches = self.slots
        try:
            super()._initialize_stage(*args, **kwargs)
        finally:
            self._n_microbatches = n

    def _get_fwd_recv(self):
        if self._stage.is_first:
            return []
        slot = self.fwd_recvd % self.slots
        self.fwd_recvd += 1
        return self._stage.get_fwd_recv_ops(slot)

    def _get_bwd_recv(self, chunk):
        if self._stage.is_last:
            return []
        if self.prefetched_bwd and self.prefetched_bwd[0] == chunk:
            self.prefetched_bwd.pop(0)
            return []
        return self._stage.get_bwd_recv_ops(chunk)

    def _backward(self):
        stage, chunk = self._stage, self.bwd_done % self.slots
        ops = self.fwd_sends + self._get_bwd_recv(chunk)
        self.fwd_sends = []
        if ops:
            _wait_batch_p2p(_batch_p2p(ops, desc="fwd_send_bwd_recv"))
        loss = self._maybe_get_loss(stage, len(self._internal_losses) - 1)
        stage.backward_one_chunk(chunk, loss=loss, last_backward=False)
        sends = stage.get_bwd_send_ops(chunk)
        self.bwd_done += 1
        return sends

    def _clear_grads(self, chunk):
        for recv in self._stage.args_recv_info[chunk]:
            if not recv.is_root_arg and recv.buffer is not None:
                recv.buffer.grad = None

    def _forward(self, recv_with, args, kwargs, targets, chunk, n_recv=1):
        stage, slot = self._stage, self.fwd_done % self.slots
        if (self._stage.is_first or self.fwd_recvd > self.fwd_done) and n_recv > 0:
            output = stage.forward_one_chunk(slot, args[chunk], kwargs[chunk], save_forward_output=False)
            self._maybe_compute_loss(stage, output, targets, chunk)
            self.fwd_done += 1
            fwd_s = stage.get_fwd_send_ops(slot)
            ops = list(recv_with)
            for _ in range(n_recv):
                ops += self._get_fwd_recv()
            if ops:
                _wait_batch_p2p(_batch_p2p(ops, desc="bwd_send_fwd_recv"))
            return fwd_s
        ops = list(recv_with)
        for _ in range(n_recv):
            ops += self._get_fwd_recv()
        if ops:
            _wait_batch_p2p(_batch_p2p(ops, desc="bwd_send_fwd_recv"))
        output = stage.forward_one_chunk(slot, args[chunk], kwargs[chunk], save_forward_output=False)
        self._maybe_compute_loss(stage, output, targets, chunk)
        self.fwd_done += 1
        return stage.get_fwd_send_ops(slot)

    def step(self, *args, target=None, **kwargs):
        if not self._has_backward:
            return super().step(*args, target=target, **kwargs)
        self._stage.has_backward = self._has_backward
        args_mb, kwargs_mb, targets = self._get_microbatch_inputs(args, kwargs, target, None, None, None)
        args_mb, kwargs_mb = self._check_inputs(args_mb, kwargs_mb, targets, None)
        self._initialize_stage(args_mb[0], kwargs_mb[0], targets[0] if targets is not None else None)
        step_end = self.fwd_done + self._n_microbatches
        for chunk in range(self._n_microbatches):
            if self.fwd_done - self.bwd_done < self.lag:
                sends = self.fwd_sends + self.bwd_sends
                self.fwd_sends, self.bwd_sends = [], []
                n_recv = 1 if self.fwd_recvd <= self.fwd_done else 0
                self.fwd_sends = self._forward(sends, args_mb, kwargs_mb, targets, chunk, n_recv=n_recv)
                if self.p_in == 1 and self.fwd_done - self.bwd_done == self.lag and self.fwd_recvd == self.fwd_done and self.fwd_recvd < step_end:
                    ops = self._get_fwd_recv()
                    if ops:
                        _wait_batch_p2p(_batch_p2p(ops, desc="prefetch_in"))
            else:
                done = self.bwd_done % self.slots
                sends = self._backward()
                self._clear_grads(done)
                if self.bwd_sends:
                    sends = self.bwd_sends + sends
                    self.bwd_sends = []
                target_recvd = min(step_end, self.fwd_done + 1 + self.p_in)
                n_recv = max(0, target_recvd - self.fwd_recvd)
                if n_recv == 0 and sends:
                    self.bwd_sends = sends
                    sends = []
                self.fwd_sends = self._forward(sends, args_mb, kwargs_mb, targets, chunk, n_recv=n_recv)
            if self._stage.is_last:
                del self._internal_losses[:-1]
        if self.p_out == 1 and self.fwd_sends:
            ops = self.fwd_sends
            self.fwd_sends = []
            if self.bwd_done + len(self.prefetched_bwd) < self.fwd_done - self.lag + 2 and self.fwd_done >= self.lag:
                slot = (self.bwd_done + len(self.prefetched_bwd)) % self.slots
                ops = ops + self._stage.get_bwd_recv_ops(slot)
                self.prefetched_bwd.append(slot)
            _wait_batch_p2p(_batch_p2p(ops, desc="step_end_pout"))

    def flush(self):
        stage = self._stage
        ops = self.fwd_sends + self.bwd_sends
        self.fwd_sends, self.bwd_sends = [], []
        if not stage.is_last and self.bwd_done < self.fwd_done:
            r_next_bwd = max(0, self.fwd_done - self.lags[stage.stage_index + 1])
            while self.bwd_done + len(self.prefetched_bwd) < r_next_bwd:
                slot = (self.bwd_done + len(self.prefetched_bwd)) % self.slots
                ops = ops + stage.get_bwd_recv_ops(slot)
                self.prefetched_bwd.append(slot)
        if ops:
            _wait_batch_p2p(_batch_p2p(ops, desc="flush"))

    def drain(self):
        self.flush()
        while self.bwd_done < self.fwd_done:
            done = self.bwd_done % self.slots
            sends = self._backward()
            if sends:
                _wait_batch_p2p(_batch_p2p(sends, desc="bwd_send"))
            self._clear_grads(done)
        self._internal_losses.clear()


class ScheduleMicroShifted(Schedule1F1B):

    def __init__(self, *args, **kwargs):
        PipelineScheduleSingle.__init__(self, *args, **kwargs)
        M, P = self._n_microbatches, self._num_stages
        r = self._stage.stage_index
        self.P, self.r = P, r
        self.lag = 2 * (P - 1 - r) + 1
        self.slots = M * (-(-(self.lag + 4) // M) + 1)
        self.tick = 0
        self.total_mb = 0
        self.inited = False
        self._tgt_q = deque()
        self._kw_q = deque()

    def _initialize_stage(self, *args, **kwargs):
        if self.inited:
            return
        n = self._n_microbatches
        self._n_microbatches = self.slots
        try:
            super()._initialize_stage(*args, **kwargs)
        finally:
            self._n_microbatches = n
        self.inited = True

    def _clear_grads(self, slot):
        for recv in self._stage.args_recv_info[slot]:
            if not recv.is_root_arg and recv.buffer is not None:
                recv.buffer.grad = None

    def _run_tick(self, arg_c=(), kw_c=None, tgt_c=None, draining=False):
        torch.cuda.synchronize()
        stage, r, P, T = self._stage, self.r, self.P, self.tick
        k_f = T - r
        k_b = T - (2 * (P - 1) - r)
        max_k = self.total_mb
        fwd_send_ops, bwd_send_ops = [], []
        if 0 <= k_f < max_k:
            f_slot = k_f % self.slots
            if stage.is_last:
                tgt_use = self._tgt_q.popleft()
                kw_use = self._kw_q.popleft()
                out = stage.forward_one_chunk(f_slot, (), kw_use, save_forward_output=False)
                self._maybe_compute_loss(stage, out, [tgt_use], 0)
            else:
                out = stage.forward_one_chunk(f_slot, arg_c, kw_c or {}, save_forward_output=False)
                fwd_send_ops = stage.get_fwd_send_ops(f_slot)
        if 0 <= k_b < max_k:
            b_slot = k_b % self.slots
            loss = self._maybe_get_loss(stage, len(self._internal_losses) - 1)
            stage.backward_one_chunk(b_slot, loss=loss, last_backward=False)
            if stage.is_last:
                del self._internal_losses[:-1]
            if not stage.is_first:
                bwd_send_ops = stage.get_bwd_send_ops(b_slot)
            self._clear_grads(b_slot)
        fwd_recv_ops, bwd_recv_ops = [], []
        k_fn = T - (r - 1)
        if not stage.is_first and 0 <= k_fn < max_k:
            fwd_recv_ops = stage.get_fwd_recv_ops(k_fn % self.slots)
        k_bn = T - (2 * (P - 1) - (r + 1))
        if not stage.is_last and 0 <= k_bn < max_k:
            bwd_recv_ops = stage.get_bwd_recv_ops(k_bn % self.slots)
        ops = fwd_send_ops + bwd_recv_ops + bwd_send_ops + fwd_recv_ops
        if ops:
            _wait_batch_p2p(_batch_p2p(ops, desc="micro_shifted"))
        torch.cuda.synchronize()
        self.tick += 1

    def step(self, *args, target=None, **kwargs):
        if not self._has_backward:
            return super().step(*args, target=target, **kwargs)
        self._stage.has_backward = self._has_backward
        args_mb, kwargs_mb, targets = self._get_microbatch_inputs(args, kwargs, target, None, None, None)
        args_mb, kwargs_mb = self._check_inputs(args_mb, kwargs_mb, targets, None)
        self._initialize_stage(args_mb[0], kwargs_mb[0], targets[0] if targets is not None else None)
        M = self._n_microbatches
        self.total_mb += M
        if self._stage.is_last:
            for c in range(M):
                self._tgt_q.append(targets[c])
                self._kw_q.append(kwargs_mb[c])
        for c in range(M):
            self._run_tick(args_mb[c], kwargs_mb[c], targets[c] if targets is not None else None)

    def flush(self):
        pass

    def drain(self):
        for _ in range(2 * (self.P - 1)):
            self._run_tick(draining=True)
        self._internal_losses.clear()


class SnapshotStage(nn.Module):

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        self.snaps = []
        max_lag = max(max(LAG_LIST), 2 * (NUM_LAYERS - 1) + 1 if MICRO_SHIFTED else 0) + 2
        self.depth = -(-max_lag // n_microbatches) + 2
        self._fc = torch.compile(lambda P, a, kw: torch.func.functional_call(self.inner, P, a, kw), dynamic=False)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["inner"], name)

    def forward(self, *args, **kwargs):
        P = self.snaps[-1] if self.snaps else dict(self.inner.named_parameters())
        if self.inner.stage_index in CKPT_STAGES and torch.is_grad_enabled():
            return _ckpt(self._fc, P, args, kwargs, use_reentrant=False)
        return self._fc(P, args, kwargs)

    @torch.no_grad()
    def refresh(self):
        self.snaps.append({n: p.detach().clone().requires_grad_(p.requires_grad) for n, p in self.inner.named_parameters()})
        if len(self.snaps) > self.depth:
            self.snaps.pop(0)

    @torch.no_grad()
    def collect_grads(self):
        for n, p in self.inner.named_parameters():
            if not p.requires_grad:
                continue
            g = None
            for S in self.snaps:
                if S[n].grad is not None:
                    g = S[n].grad if g is None else g.add_(S[n].grad)
                    S[n].grad = None
            p.grad = g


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
mbs = 128
assert mbs in (32, 64, 128, 256, 512), f"MBS must be 32, 64, 128, 256, or 512, got {mbs}"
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
if rank in ACT_BUDGET:
    import torch._functorch.config
    torch._functorch.config.activation_memory_budget = ACT_BUDGET[rank]
stage_mod = SnapshotStage(GPTStage(model, rank, world_size).cuda())
del model
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
stage_in, stage_out = None, None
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
_SchedCls = ScheduleMicroShifted if MICRO_SHIFTED else Schedule1F1BAsync
schedule = _SchedCls(stage, n_microbatches=n_microbatches,
                     loss_fn=lambda out, tgt: out,
                     scale_grads=False)
eval_group = dist.new_group(list(range(world_size)))
eval_stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in,
                              output_args=stage_out, group=eval_group)
eval_schedule = (Schedule1F1B if n_microbatches >= world_size else ScheduleGPipe)(
    eval_stage, n_microbatches=n_microbatches, loss_fn=lambda out, tgt: out, scale_grads=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 3000
    train_steps = TRAIN_STEPS or train_steps

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name.endswith(("bigram_embed", "dmix", "entry_conv")) or "smear" in name or "ve_gate" in name:
            w.zero_()
        elif name.endswith(("anchor_embed", "ve_embed")):
            w.normal_()
        elif name.endswith(("anchor_proj", "ve_proj")):
            w.zero_()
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
        elif name.endswith("codec_logb"):
            w.fill_(math.log(1 / CODEC_STEP / 2**0.5))
        elif name.endswith("v0_lambdas"):
            w.fill_(V0_INIT)
        elif name.endswith(("rep_emb", "unet_w")):
            w.zero_()
        elif name.endswith("x0_lambdas"):
            w[:, 0].fill_(1.0)
            w[:, 1].zero_()
        elif name.endswith("read.basis"):
            w.copy_(ssn["U"][:, :w.size(1)])
        elif name.endswith("write.basis"):
            w.copy_(ssn["U"][:, :w.size(0)].T)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    # create the optimizer(s): stage-conditional groups
    _LR_DEFAULTS = {"LR_HEAD": "1.35", "LR_ANCHOR_PROJ": "2.0"}
    _lr = lambda k: float(_LR_DEFAULTS.get(k, "1"))
    my_lag = (2 * (NUM_LAYERS - 1 - rank) + 1) if MICRO_SHIFTED else LAG_LIST[rank]
    _stale_scale = 1.0 / (1.0 + STALE_LR_DECAY * (my_lag - 1) / n_microbatches) if STALE_LR_DECAY > 0 else 1.0
    adamw_groups, soap_groups = [], []
    if stage_mod.is_first:
        grp = dict(params=[stage_mod.embed.weight, stage_mod.embed.bigram_embed], lr=0.525 * _lr("LR_EMBED") * _stale_scale)
        (soap_groups if SOAP_EMBED else adamw_groups).append(grp)
    if stage_mod.is_last:
        grp = dict(params=[stage_mod.proj.weight], lr=0.003 * _lr("LR_HEAD") * _stale_scale)
        (soap_groups if SOAP_HEAD else adamw_groups).append(grp)
    adamw_groups.append(dict(params=[p for n, p in stage_mod.named_parameters()
                                     if p.ndim < 2 or "smear" in n or "rep_emb" in n or "ve_gate" in n or "x0_lambdas" in n
                                     or n.endswith(("dmix", "entry_conv"))],
                             lr=0.01125 * _lr("LR_SCALAR") * _stale_scale))
    anchors = [p for n, p in stage_mod.named_parameters() if n.endswith(("anchor_embed", "ve_embed"))]
    if anchors:
        grp = dict(params=anchors, lr=0.525 * _lr("LR_ANCHOR") * _stale_scale)
        (soap_groups if SOAP_EMBED else adamw_groups).append(grp)
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True) if adamw_groups else None
    muon_main = [p for n, p in stage_mod.block.named_parameters()
                 if p.requires_grad and p.ndim >= 2 and not n.endswith(("basis", "anchor_embed", "ve_embed"))
                 and "smear" not in n and "rep_emb" not in n and "ve_gate" not in n and "x0_lambdas" not in n
                 and not n.endswith(("dmix", "entry_conv"))
                 and not (ANCHOR_PROJ_SYM and n.endswith(("anchor_proj", "ve_proj")))]
    extra_opts = []
    if rank in SOAP_BODY_STAGES and muon_main:
        optimizer2 = None
        extra_opts.append(BasisRotatedAdamW(
            [dict(params=muon_main, lr=LR_SOAP_BODY * _stale_scale)],
            betas=(SOAP_B1, 0.95), eps=1e-10, weight_decay=WD_SOAP_BODY, beta_r=SOAP_BETA, freq=SOAP_FREQ, two_sided=True,
        ))
    else:
        optimizer2 = Muon(muon_main, lr=0.02 * _lr("LR_MUON") * _stale_scale, weight_decay=0.05 * _lr("WD_MUON"))
    if soap_groups:
        extra_opts.append(BasisRotatedAdamW(soap_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, beta_r=SOAP_BETA, freq=SOAP_FREQ))
    if ANCHOR_PROJ_SYM:
        ap = [p for n, p in stage_mod.block.named_parameters() if p.requires_grad and n.endswith(("anchor_proj", "ve_proj"))]
        if ap:
            extra_opts.append(Muon(ap, lr=0.02 * _lr("LR_MUON") * _lr("LR_ANCHOR_PROJ") * _stale_scale, weight_decay=0.05 * _lr("WD_MUON"), aspect_scale=False))
    bases = [p for n, p in stage_mod.block.named_parameters() if p.requires_grad and n.endswith("basis")]
    if bases:
        if BASIS_OPT == "spel":
            optimizer3 = SPEL(bases, lr=B6_BASIS_LR * _lr("LR_BASIS"))
        elif BASIS_OPT == "muon_sym":
            optimizer3 = Muon(bases, lr=B6_BASIS_LR * _lr("LR_BASIS"), weight_decay=0, aspect_scale=False)
        else:
            optimizer3 = Muon(bases, lr=B6_BASIS_LR * _lr("LR_BASIS"), weight_decay=0)
    else:
        optimizer3 = None
    optimizers = [o for o in ([optimizer1, optimizer2, optimizer3] + extra_opts) if o is not None]
    wp_alpha = EF_ALPHA_LIST[rank] if EF_ALPHA_LIST is not None else (EF_ALPHA if rank < NUM_LAYERS - 1 else 0.0) if EF_ALPHA > 0 else (STAGE_WP * (my_lag - 1) / n_microbatches if STAGE_WP > 0 else 0.0)
    if EMA_NEST_BETA > 0 or wp_alpha > 0:
        if WP_MUON_ONLY and wp_alpha > 0:
            muon_set = set(muon_main)
            ema_m = [p for n, p in stage_mod.named_parameters() if p.requires_grad and p in muon_set]
            ema_o = [p for n, p in stage_mod.named_parameters() if p.requires_grad and p not in muon_set and not (BASIS_OPT == "spel" and n.endswith("basis"))]
            if ema_m:
                optimizers.append(EMANesterov(ema_m, wp_alpha=wp_alpha))
            if ema_o and EMA_NEST_BETA > 0:
                optimizers.append(EMANesterov(ema_o, wp_alpha=0.0))
        else:
            ema_params = [p for n, p in stage_mod.named_parameters()
                          if p.requires_grad and not (BASIS_OPT == "spel" and n.endswith("basis"))]
            optimizers.append(EMANesterov(ema_params, wp_alpha=wp_alpha))
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    req_params = [p for p in stage_mod.parameters() if p.requires_grad]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(req_params)
    if rank in CLIP_STAGES:
        optimizers.insert(0, ClipGradNorm(req_params, CLIP_NORM))
    for opt in optimizers:
        for group in opt.param_groups:
            if not isinstance(opt, EMANesterov):
                group["lr"] = group["lr"] * STAGE_LR[rank]
            group["initial_lr"] = group["lr"]

    def set_hparams(step, cooldown_frac=1.0):
        progress = step / train_steps
        assert 0 <= progress < 1
        _STEP["now"], _STEP["total"] = step, train_steps
        anneal = ANNEAL_STEPS or int(round(ANNEAL_FRAC * train_steps))
        progress_lr = min(step / anneal, 1.0)
        if LR_SCHED == "trap":
            eta = 1.0 if progress_lr < WARM_CONST else max((1.0 - progress_lr) / max(1.0 - WARM_CONST, 1e-6), LR_TAIL)
        elif LR_SCHED == "sqrt":
            eta = max(1.0 - progress_lr**0.5, LR_TAIL)
        elif progress_lr < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = max((1 - progress_lr) / cooldown_frac, LR_TAIL)
        eta *= LR_SCALE
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
        mu_opts = [o for o in ([optimizer2, optimizer3] + extra_opts) if o is not None and isinstance(o, Muon)]
        for group in [g for o in mu_opts for g in o.param_groups]:
            group["mu"] = 0.85 + ((MU_LIST[rank] if MU_LIST is not None else MU_END) - 0.85) * min(step / 500, 1.0)


    ########################################
    #        Training and Validation       #
    ########################################

    stage_mod.refresh()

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
                        eval_schedule.eval(val_inputs[sl])
                    elif stage_mod.is_last:
                        losses = []  # filled with the per-microbatch losses
                        eval_schedule.eval(target=val_targets[sl], losses=losses,
                                      targets=val_targets[sl], return_outputs=False)
                        val_loss += sum(l.float() for l in losses)
                    else:
                        eval_schedule.eval()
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
        if stage_mod.is_first:
            schedule.step(inputs)
        elif stage_mod.is_last:
            # targets= is microbatched by the schedule into GPTStage.forward
            schedule.step(target=targets, targets=targets)
        else:
            schedule.step()
        next_val = 10 if WAN_MODE == "on" else (125 if (step + 1) / train_steps < 0.9 else 25)
        if step + 1 == train_steps:
            schedule.drain()
        elif (step + 1) % next_val == 0:
            schedule.flush()
        stage_mod.collect_grads()
        has_grads = any(p.grad is not None for p in stage_mod.parameters() if p.requires_grad)
        if has_grads:
            for name, p in stage_mod.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(step)
        for opt in optimizers if has_grads else []:
            opt.step()
        stage_mod.zero_grad(set_to_none=True)
        stage_mod.refresh()
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
