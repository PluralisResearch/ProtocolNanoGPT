"""
train_gpt.py -- Protocol NanoGPT entry.

Descends from the official ProtocolNanoGPT train_gpt.py (itself from modded-nanogpt).
Changes outside the frozen blocks:
  * Asynchronous (flush-free) 1F1B pipeline across optimizer steps with weight stashing:
    every stage runs F(j+W_s), B(j) pairs, so the pipeline never drains between steps and
    the step time is set by the link throughput, not the 14-hop round-trip latency.
    Each stage's forward of microbatch m and its backward use the same weight snapshot
    (PipeDream-style), the backward recomputes the stage from the saved (small) input.
  * Few, large microbatches per step (fewer 50 ms messages).
  * Boundary codec: k-dim learned bottleneck around a seed-fixed token embedding
    (every rank already holds the token ids from its own data loader), quantized to
    a few bits per coordinate (round-to-nearest forward, stochastic rounding backward),
    with per-channel scales per message.
"""

import os
# ---- baked configuration of this entry (defaults; WAN_MODE still selects loss vs timing run) ----
os.environ.setdefault("SYNC", "0")
os.environ.setdefault("N_MB", "4")
os.environ.setdefault("WA", "1")
os.environ.setdefault("STALE_RHO", "0.5")
os.environ.setdefault("K", "32")
os.environ.setdefault("FWD_BITS", "4")
os.environ.setdefault("BWD_BITS", "4")
os.environ.setdefault("MODEL_DIM", "768")
os.environ.setdefault("EMBS", "128")
os.environ.setdefault("LAYOUT", "1,1,1,2,2,3,3,4")
os.environ.setdefault("FREEZE_AT", "0")
os.environ.setdefault("NOREC", "1")
os.environ.setdefault("TRAIN_STEPS", "9100")
os.environ.setdefault("COOLDOWN", "0.5")
os.environ.setdefault("LR_MUON", "0.032")
os.environ.setdefault("CAUSAL_F", "1")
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
import torch.distributed.config as dist_config
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.distributed.pipelining.schedules import _batch_p2p, _wait_batch_p2p

def env(name, default):
    v = os.environ.get(name)
    return type(default)(v) if v is not None else default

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
#            Configuration             #
########################################

VOCAB_SIZE = 50304
LPS = int(os.environ.get("LPS", 1))          # transformer layers per pipeline stage (only the 7 stage boundaries are metered)
NUM_STAGES = 8
LAYOUT = [int(v) for v in os.environ.get("LAYOUT", ",".join([str(LPS)] * NUM_STAGES)).split(",")]   # layers per stage
assert len(LAYOUT) == NUM_STAGES
NUM_LAYERS = sum(LAYOUT)
LSTART = [sum(LAYOUT[:i]) for i in range(NUM_STAGES)]
LPS = LAYOUT[int(os.environ.get("RANK", "0"))]   # this rank's layer count (used inside the stage functions)
MODEL_DIM = int(os.environ.get("MODEL_DIM", 1024))
SEQ_LEN = 1024
K = env("K", 32)                    # bottleneck width at every stage boundary
FWD_BITS = env("FWD_BITS", 6)       # bits per coordinate, activations
BWD_BITS = env("BWD_BITS", 4)       # bits per coordinate, gradients
CLIP_F = env("CLIP_F", 4.0)         # clip range in per-channel rms units
CLIP_B = env("CLIP_B", 3.0)
N_MB = env("N_MB", 2)               # microbatches per optimizer step
EXTRA = env("EXTRA", 0)             # extra in-flight microbatches per stage
CHUNK = env("CHUNK", 64)            # sequences per compute chunk (memory bound)
HEAD_CHUNK = env("HEAD_CHUNK", 32)
TRAIN_STEPS = env("TRAIN_STEPS", 3000)
COOLDOWN = env("COOLDOWN", 0.7)
LR_MUON = env("LR_MUON", 0.025)
LR_EMBED = env("LR_EMBED", 0.7)
LR_HEAD = env("LR_HEAD", 0.004)
LR_SCALAR = env("LR_SCALAR", 0.015)
WD_MUON = env("WD_MUON", 0.05)
SUB_FIXED = env("SUB_FIXED", 1)
DEBUG = env("DEBUG", 0)
EMB0 = env("EMB0", MODEL_DIM)            # stage-0 learned embedding width (1024 = baseline embedding)
EMBS = env("EMBS", 0)               # per-stage trainable anchor rank on stages 1..7: anchor_s(tok) = fixed(tok) + T_s[tok] @ P_s (P_s frozen); added at input, subtracted before coding (0 = none)
LR_SEMB = env("LR_SEMB", 0.3)
DEC_LR_MULT = env("DEC_LR_MULT", 1.0)
SYNC = env("SYNC", 0)
ENC_FIXED = env("ENC_FIXED", 1)
AUX_W = env("AUX_W", 0.0)            # weight (per token, relative to the main loss) of each stage's local next-token loss
AUX_END = env("AUX_END", 0.6)        # fraction of training over which the aux weight decays linearly to 0
AUX_SEQ = env("AUX_SEQ", 8)          # sequences per compute chunk that get the aux loss (subsample for compute)
AUXW = {"w": AUX_W}
KLT = env("KLT", 0)                  # 1: adaptive transform codec (per-message KLT + reverse water-filling bit allocation)
FWD_AVG = env("FWD_AVG", 4.0)        # KLT codec: average bits per coordinate, activations
BWD_AVG = env("BWD_AVG", 3.0)        # KLT codec: average bits per coordinate, gradients
MAXB = env("MAXB", 8)
QUANT = env("QUANT", 1)
QUANT_F = env("QUANT_F", 1)          # per-leg switches (diagnostic): 0 = raw bf16 on that leg
QUANT_B = env("QUANT_B", 1)
NOREC = env("NOREC", 0)              # 1: keep each stashed forward graph (no recompute in the backward)
FREEZE_AT = env("FREEZE_AT", 0)      # progressive freezing: from this step on, stages < FREEZE_N stop training (0 = never)
FREEZE_N = env("FREEZE_N", 0)
FRZ = {"on": False}
MUON_MU = env("MUON_MU", 0.95)
WARMUP = env("WARMUP", 0)
SCHED = env("SCHED", "lin")
LR_FLOOR = env("LR_FLOOR", 0.0)
MU_WARM = env("MU_WARM", 0)
MU_START = env("MU_START", 0.85)
ADAM_B1 = env("ADAM_B1", 0.8)
WPRED = env("WPRED", 0)              # 1: async weight prediction: forward on w + d_s * EMA(per-step update) (d_s = this stage's delay in steps)
WPRED_BETA = env("WPRED_BETA", 0.9)
PRED = {"d": 0.0, "u": None}
STALE_RHO = env("STALE_RHO", 0.0)    # async: this stage's LRs x 1/(1 + rho * delay_steps), delay = W_s / N_MB
WA = env("WA", 1)                    # in-flight depth: stage s keeps W_s = WA*(S-1-s) (+EXTRA, not on the last stage) forwards ahead
SPLIT_SENDS = env("SPLIT_SENDS", 0)   # 1: sends are fire-and-forget; a stage only ever waits on its receives
PROFILE = env("PROFILE", 0)
NLDEC = env("NLDEC", 0)              # hidden width of each receiving stage's nonlinear code decoder (0 = off): x += W2 relu^2(W1 c)
LR_NLDEC = env("LR_NLDEC", 0.004)
BIGRAM = env("BIGRAM", 0)            # rank of each stage's hashed (prev token, token) anchor table (0 = off); local, zero wire
BUCKETS = env("BUCKETS", 65536)
ANCH0 = env("ANCH0", 1)              # 1: no dense embedding; every stage (incl. 0) owns anchor_s(tok) = fixed(tok) + T_s[tok] @ P_s,
                                     #    added at input / subtracted before coding, so token identity never needs the wire
TOKSCALE = env("TOKSCALE", 1)
CAUSAL_F = env("CAUSAL_F", 1)       # forward channel scales from PAST microbatches only (EMA), never the current one
CAUSAL_DECAY = env("CAUSAL_DECAY", 0.98)
_CRMS_F = {}
TS_F = env("TS_F", TOKSCALE)          # per-leg codec: 1 = per-token absmax (unbiased), 2 = per-token rms + Gaussian-optimal levels
TS_B = env("TS_B", TOKSCALE)        # 1: per-token absmax scale (1-byte log code per token), no clipping (scalar codec)
MAPL = env("MAPL", 0)                # 1: MAPL reference (arXiv 2606.05484): per-boundary Stiefel projector (SPEL) + per-stage trainable anchors
LR_SPEL = env("LR_SPEL", 0.0025)     # projector step (0.1 x Muon LR in the paper)
TX, RX = {}, {}                      # projector used to encode the message being packed / decoded from the last unpacked header
SEND_IDS = 1   # stages 1..7 get token ids only from the billed payload (stage 0: official inputs; last stage: official targets)              # 0: send the K coordinates as raw bf16 (diagnostic)      # 1: boundary projection is a fixed orthonormal U (skip path exactly identity)                # 1: flushed 1F1B inside each step (no staleness), for diagnosis     # 1: boundary codes x - fixed_embed(token); receiver adds it back
assert K % 8 == 0


########################################
#             Architecture             #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))

class Block(nn.Module):
    def __init__(self, dim: int, hdim: int, head_dim=128):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.q, self.k, self.v, self.attnproj = (Linear(dim, dim) for _ in range(4))
        self.norm2 = RMSNorm(dim)
        self.fc = Linear(dim, hdim)
        self.mlpproj = Linear(hdim, dim)

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int, hdim: int):
        super().__init__()
        if not ANCH0:
            self.embed = nn.Embedding(vocab_size, EMB0).bfloat16()
            self.up0 = nn.Parameter(torch.empty(model_dim, EMB0)) if EMB0 < model_dim else None
            self.norm0 = RMSNorm(model_dim)
        if EMBS:
            self.semb = nn.ParameterList([nn.Parameter(torch.empty(vocab_size, EMBS, dtype=torch.bfloat16)) for _ in range(NUM_STAGES if (MAPL or ANCH0) else NUM_STAGES - 1)])
        if NLDEC:
            self.nd1 = nn.ParameterList([nn.Parameter(torch.empty(NLDEC, K)) for _ in range(NUM_STAGES - 1)])
            self.nd2 = nn.ParameterList([nn.Parameter(torch.empty(model_dim, NLDEC)) for _ in range(NUM_STAGES - 1)])
        if BIGRAM:
            self.sbig = nn.ParameterList([nn.Parameter(torch.empty(BUCKETS, BIGRAM, dtype=torch.bfloat16)) for _ in range(NUM_STAGES)])
        if MAPL:
            self.mapl_A = nn.ParameterList([nn.Parameter(torch.empty(model_dim, K)) for _ in range(NUM_STAGES - 1)])
        self.blocks = nn.ModuleList([Block(model_dim, hdim) for _ in range(num_layers)])
        # boundary s -> s+1: encoder on stage s (D x K), decoder on stage s+1 (K x D)
        if not ENC_FIXED:
            self.enc = nn.ParameterList([nn.Parameter(torch.empty(K, model_dim)) for _ in range(NUM_STAGES - 1)])
            self.dec = nn.ParameterList([nn.Parameter(torch.empty(model_dim, K)) for _ in range(NUM_STAGES - 1)])
        self.normf = RMSNorm(model_dim)
        self.head = Linear(model_dim, vocab_size)

def block_param_count(dim, hdim):
    return 2 * dim + 4 * (dim * dim + dim) + dim * hdim + hdim + hdim * dim + dim

def pick_hdim():
    fixed = VOCAB_SIZE * MODEL_DIM + (0 if ANCH0 else VOCAB_SIZE * EMB0 + (MODEL_DIM * EMB0 if EMB0 < MODEL_DIM else 0)) - (MODEL_DIM if ANCH0 else 0) \
        + VOCAB_SIZE + 2 * MODEL_DIM + (0 if ENC_FIXED else 2 * (NUM_STAGES - 1) * K * MODEL_DIM) \
        + (NUM_STAGES if (MAPL or ANCH0) else NUM_STAGES - 1) * EMBS * VOCAB_SIZE + NUM_STAGES * BUCKETS * BIGRAM + (NUM_STAGES - 1) * NLDEC * (K + MODEL_DIM) + (MAPL * (NUM_STAGES - 1) * MODEL_DIM * K)
    h = 4 * MODEL_DIM
    while fixed + NUM_LAYERS * block_param_count(MODEL_DIM, h) > 203_828_352:
        h -= 64
    return h

# ----- functional core (params passed explicitly so a stashed snapshot can be used) -----

ROT = {}
def rotary_tables(device):
    if "cos" not in ROT:
        head_dim = 128
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=head_dim//4, dtype=torch.float32)
        angular_freq = torch.cat([angular_freq, angular_freq.new_zeros(head_dim//4)])
        pos = torch.arange(SEQ_LEN, dtype=torch.float32)
        theta = torch.outer(pos, angular_freq)[None, :, None, :]
        ROT["cos"], ROT["sin"] = theta.cos().to(device), theta.sin().to(device)
    return ROT["cos"], ROT["sin"]

def rotary(x, cos, sin):
    x1, x2 = x.to(dtype=torch.float32).chunk(2, dim=-1)
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), 3).type_as(x)

def lin(x, w, b):
    return F.linear(x, w.type_as(x), b.type_as(x))

def block_f(x, p, cos, sin):
    (g1, qw, qb, kw, kb, vw, vb, ow, ob, g2, fw, fb, pw, pb) = p
    B, T, D = x.shape
    h = F.rms_norm(x, (D,), weight=g1.type_as(x))
    q = lin(h, qw, qb).view(B, T, D // 128, 128)
    k = lin(h, kw, kb).view(B, T, D // 128, 128)
    v = lin(h, vw, vb).view(B, T, D // 128, 128)
    q, k = F.rms_norm(q, (128,)), F.rms_norm(k, (128,))
    q, k = rotary(q, cos, sin), rotary(k, cos, sin)
    y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                       scale=0.12, is_causal=True).transpose(1, 2).reshape(B, T, D)
    x = x + lin(y, ow, ob)
    h = F.rms_norm(x, (D,), weight=g2.type_as(x))
    x = x + lin(lin(h, fw, fb).relu().square(), pw, pb)
    return x

def aux_loss(x, fixed, targets):
    """Local next-token loss through the fixed random embedding used as an output layer (no params, no wire)."""
    h = F.rms_norm(x[:AUX_SEQ], (MODEL_DIM,))
    logits = (h @ fixed.T.type_as(h)).float() * (1.0 / MODEL_DIM**0.5)
    logits = 15 * logits * (logits.square() + 15**2).rsqrt()
    return F.cross_entropy(logits.view(-1, logits.size(-1)), targets[:AUX_SEQ].reshape(-1), reduction="sum")

def bigram_hash(tokens):
    t = tokens.long()
    prev = torch.cat([torch.zeros_like(t[:, :1]), t[:, :-1]], 1)
    return (prev * 50311 + t * 7919 + 1) % BUCKETS

def stage_first_anchor_f(tokens, targets, fixed, cos, sin, Ud, Ue, Ps, Pb, se0, *rest):
    anchor = F.embedding(tokens, fixed) + F.embedding(tokens, se0) @ Ps.type_as(se0)
    if BIGRAM:
        sb, rest = rest[0], rest[1:]
        anchor = anchor + F.embedding(bigram_hash(tokens), sb) @ Pb.type_as(sb)
    bp = rest[:14 * LPS]
    enc = Ue.T
    x = anchor
    for i in range(LPS):
        x = block_f(x, bp[14 * i: 14 * i + 14], cos, sin)
    aux = aux_loss(x, fixed, targets) if AUX_W > 0 else None
    return F.linear(x - anchor, enc.type_as(x)), aux

def stage_first_f(tokens, targets, fixed, cos, sin, Ud, Ue, Ps, Pb, emb, *rest):
    if EMB0 < MODEL_DIM:
        up0, rest = rest[0], rest[1:]
        e = F.linear(F.embedding(tokens, emb), up0.type_as(emb))
    else:
        e = F.embedding(tokens, emb)
    g0, rest = rest[0], rest[1:]
    if MAPL and EMBS:
        se0, rest = rest[0], rest[1:]
    bp = rest[:14 * LPS]
    enc = Ue.T if ENC_FIXED else rest[14 * LPS]
    x = F.rms_norm(e, (MODEL_DIM,), weight=g0.type_as(emb))
    for i in range(LPS):
        x = block_f(x, bp[14 * i: 14 * i + 14], cos, sin)
    aux = aux_loss(x, fixed, targets) if AUX_W > 0 else None
    if SUB_FIXED:
        x = x - F.embedding(tokens, fixed)
    if MAPL and EMBS:
        x = x - F.embedding(tokens, se0) @ Ps.type_as(se0)
    return F.linear(x, enc.type_as(x)), aux

def stage_mid_f(c, tokens, targets, fixed, cos, sin, Ud, Ue, Ps, Pb, *rest):
    if ENC_FIXED:
        dec = Ud
    else:
        dec, rest = rest[0], rest[1:]
    x = F.linear(c, dec.type_as(c))
    if NLDEC:
        n1, n2, rest = rest[0], rest[1], rest[2:]
        x = x + F.linear(F.linear(F.rms_norm(c, (K,)), n1.type_as(c)).relu().square(), n2.type_as(c))
    anchor = F.embedding(tokens, fixed) if SUB_FIXED else None
    if EMBS:
        se, rest = rest[0], rest[1:]
        a2 = F.embedding(tokens, se) @ Ps.type_as(se)
        anchor = a2 if anchor is None else anchor + a2
    if BIGRAM:
        sb, rest = rest[0], rest[1:]
        anchor = anchor + F.embedding(bigram_hash(tokens), sb) @ Pb.type_as(sb)
    bp = rest[:14 * LPS]
    enc = Ue.T if ENC_FIXED else rest[14 * LPS]
    if anchor is not None:
        x = x + anchor
    for i in range(LPS):
        x = block_f(x, bp[14 * i: 14 * i + 14], cos, sin)
    aux = aux_loss(x, fixed, targets) if AUX_W > 0 else None
    if anchor is not None:
        x = x - anchor
    return F.linear(x, enc.type_as(x)), aux

def stage_last_f(c, tokens, targets, fixed, cos, sin, Ud, Ue, Ps, Pb, *rest):
    if ENC_FIXED:
        dec = Ud
    else:
        dec, rest = rest[0], rest[1:]
    x = F.linear(c, dec.type_as(c))
    if NLDEC:
        n1, n2, rest = rest[0], rest[1], rest[2:]
        x = x + F.linear(F.linear(F.rms_norm(c, (K,)), n1.type_as(c)).relu().square(), n2.type_as(c))
    anchor = F.embedding(tokens, fixed) if SUB_FIXED else None
    if EMBS:
        se, rest = rest[0], rest[1:]
        a2 = F.embedding(tokens, se) @ Ps.type_as(se)
        anchor = a2 if anchor is None else anchor + a2
    if BIGRAM:
        sb, rest = rest[0], rest[1:]
        anchor = anchor + F.embedding(bigram_hash(tokens), sb) @ Pb.type_as(sb)
    bp, gf, hw, hb = rest[:14 * LPS], rest[14 * LPS], rest[14 * LPS + 1], rest[14 * LPS + 2]
    if anchor is not None:
        x = x + anchor
    for i in range(LPS):
        x = block_f(x, bp[14 * i: 14 * i + 14], cos, sin)
    x = F.rms_norm(x, (MODEL_DIM,), weight=gf.type_as(x))
    logits = lin(x, hw, hb).float()
    logits = 15 * logits * (logits.square() + 15**2).rsqrt()
    return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")

stage_first_c = torch.compile(stage_first_anchor_f if ANCH0 else stage_first_f, dynamic=False)
stage_mid_c = torch.compile(stage_mid_f, dynamic=False)
stage_last_c = torch.compile(stage_last_f, dynamic=False)


########################################
#             Pipeline wire            #
########################################
# Everything that crosses a pipeline stage boundary leaves through wire_pack and arrives
# through wire_unpack. The meter bills what arrives: the full tensors, or just the
# declared used bytes when the message is framed.
#
# encode/decode are folded into the stage functions above (the k-dim bottleneck);
# pack/unpack quantize the k coordinates with per-channel scales: round-to-nearest on
# activations, stochastic rounding on gradients. Codes are bit-packed into bytes that
# ride bitcast in a bfloat16 container; the first 4K bytes hold the K fp32 step sizes.

def encode(x: Tensor) -> Tensor:
    return x

def decode(x: Tensor) -> Tensor:
    return x

def _payload_bytes(n_tokens, bits):
    return 4 * K + n_tokens + (n_tokens * K * bits + 7) // 8

def _container_numel(n_tokens):
    return _code_container_numel(n_tokens) + n_tokens + 2 + (MODEL_DIM * K if MAPL else 0)

def _code_container_numel(n_tokens):
    nb = max(_payload_bytes(n_tokens, FWD_BITS), _payload_bytes(n_tokens, BWD_BITS))
    if KLT:
        nb = _klt_container_bytes(n_tokens)
    if not (QUANT and QUANT_F and QUANT_B):
        nb = max(nb, 2 * n_tokens * K)
    return (nb + 1) // 2

def _bitpack(u: Tensor, bits: int) -> Tensor:
    """u: flat int64 codes in [0, 2^bits) -> uint8 bytes, 8 codes per `bits` bytes."""
    n = u.numel()
    pad = (-n) % 8
    if pad:
        u = torch.cat([u, u.new_zeros(pad)])
    u = u.view(-1, 8)
    shifts = torch.arange(8, device=u.device, dtype=torch.int64) * bits
    word = (u << shifts).sum(1)                                   # <= 64 bits
    bshift = torch.arange(bits, device=u.device, dtype=torch.int64) * 8
    return ((word[:, None] >> bshift) & 255).to(torch.uint8).view(-1)[: (n * bits + 7) // 8]

def _bitunpack(b: Tensor, bits: int, n: int) -> Tensor:
    groups = (n + 7) // 8
    need = groups * bits
    if b.numel() < need:
        b = torch.cat([b, b.new_zeros(need - b.numel())])
    b = b[:need].view(-1, bits).to(torch.int64)
    bshift = torch.arange(bits, device=b.device, dtype=torch.int64) * 8
    word = (b << bshift).sum(1)
    shifts = torch.arange(8, device=b.device, dtype=torch.int64) * bits
    return ((word[:, None] >> shifts) & ((1 << bits) - 1)).view(-1)[:n]

# ----- adaptive transform codec -----
# Per message: subtract the channel mean, rotate onto the principal axes of this message's K x K
# covariance (KLT), give each component an integer bit width by greedy reverse water-filling
# (each extra bit goes to the component with the largest remaining distortion lambda * 4^-b) under
# a fixed budget of round(K * avg) bits per token, and quantize with the MSE-optimal uniform step of a
# Gaussian at that width (midrise; stochastic rounding on the gradient leg). Components that get 0 bits
# are not sent. Header: mean (fp32 K), sigma (fp32 K), rotation (fp16 K x K); the receiver re-derives
# the identical allocation from sigma.
_DELTA = {1: 1.596, 2: 0.996, 3: 0.586, 4: 0.335, 5: 0.188, 6: 0.104, 7: 0.057, 8: 0.031}

def _klt_header_bytes():
    return 8 * K + 2 * K * K

def _allocate(sigma: Tensor, avg: float):
    import numpy as np
    lam = sigma.detach().double().cpu().numpy() ** 2
    b = np.zeros(K, dtype=np.int64)
    budget = int(round(K * avg))
    d = lam.copy()
    for _ in range(budget):
        d_masked = np.where(b < MAXB, d, -1.0)
        i = int(np.argmax(d_masked))
        if d_masked[i] <= 0:
            break
        b[i] += 1
        d[i] /= 4.0
    return b

def _klt_container_bytes(n_tokens):
    return _klt_header_bytes() + n_tokens + (n_tokens * K * MAXB + 7) // 8 + 8 * MAXB

def pack_klt(t: Tensor, backward: bool):
    avg = BWD_AVG if backward else FWD_AVG
    x = t.detach().float().reshape(-1, K)
    n = x.size(0)
    if TOKSCALE:
        trms = x.square().mean(1).sqrt()
        tcode = torch.round(torch.log2(trms.clamp_min(2.0 ** -60)) * 4).clamp(-512, 508)
        tcode8 = ((tcode + 512) // 4).clamp(0, 255)          # 1 byte per token
        x = x / torch.exp2((tcode8 * 4 - 512) / 4)[:, None]
    mu = x.mean(0)
    xc = x - mu
    cov = (xc.T @ xc).double() / n
    evals, evecs = torch.linalg.eigh(cov)
    R = evecs.flip(1).to(torch.float16)                       # descending variance
    sigma = evals.flip(0).clamp_min(0).sqrt().float()
    z = xc @ R.float()
    bits = _allocate(sigma, avg)
    out = torch.zeros(2 * ((_klt_container_bytes(n) + 1) // 2), dtype=torch.uint8, device=t.device)
    hdr = torch.cat([mu.contiguous().view(torch.uint8), sigma.contiguous().view(torch.uint8),
                     R.contiguous().view(torch.uint8).view(-1)])
    out[: hdr.numel()] = hdr
    pos = hdr.numel()
    if TOKSCALE:
        out[pos: pos + n] = tcode8.to(torch.uint8)
        pos += n
    for bw in range(MAXB, 0, -1):
        idx = [i for i in range(K) if bits[i] == bw]
        if not idx:
            continue
        ii = torch.tensor(idx, device=t.device)
        step = (_DELTA[bw] * sigma[ii]).clamp_min(1e-30)
        y = z[:, ii] / step - 0.5
        q = torch.floor(y + torch.rand_like(y)) if backward else torch.round(y)
        half = 1 << (bw - 1)
        u = (q.clamp(-half, half - 1) + half).to(torch.int64).reshape(-1)
        body = _bitpack(u, bw)
        out[pos: pos + body.numel()] = body
        pos += body.numel()
    return out.view(torch.bfloat16), pos

def unpack_klt(payload: Tensor, meta, backward: bool):
    shape, dtype = meta
    avg = BWD_AVG if backward else FWD_AVG
    b = payload.detach().contiguous().view(torch.uint8)
    n = math.prod(shape) // K
    mu = b[: 4 * K].clone().view(torch.float32)
    sigma = b[4 * K: 8 * K].clone().view(torch.float32)
    R = b[8 * K: 8 * K + 2 * K * K].clone().view(torch.float16).view(K, K).float()
    bits = _allocate(sigma, avg)
    z = torch.zeros(n, K, dtype=torch.float32, device=payload.device)
    pos = _klt_header_bytes()
    if TOKSCALE:
        tscale = torch.exp2((b[pos: pos + n].to(torch.float32) * 4 - 512) / 4)
        pos += n
    for bw in range(MAXB, 0, -1):
        idx = [i for i in range(K) if bits[i] == bw]
        if not idx:
            continue
        ii = torch.tensor(idx, device=payload.device)
        nbytes = (n * len(idx) * bw + 7) // 8
        u = _bitunpack(b[pos: pos + nbytes], bw, n * len(idx)).view(n, len(idx))
        pos += nbytes
        half = 1 << (bw - 1)
        z[:, ii] = (u.to(torch.float32) - half + 0.5) * (_DELTA[bw] * sigma[ii])
    x = z @ R.T + mu
    if TOKSCALE:
        x = x * tscale[:, None]
    return x.to(dtype).view(shape)

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Wire tensor [.., K+1]: K code coordinates + the token ids bitcast into the last column.
    Forward leg: 2 bytes of ids per token, then the coded coordinates. Gradient leg: coordinates only."""
    n_tok = t.numel() // (K + 1)
    code = t[..., :K]
    pl, used = pack_code(code, backward)
    out = torch.zeros(_container_numel(n_tok), dtype=torch.bfloat16, device=t.device)   # fixed size both legs
    ob = out.view(torch.uint8)
    if backward:
        ob[:used] = pl.view(torch.uint8)[:used]
        return out, used
    ids = t[..., K].detach().contiguous().view(torch.uint8).view(-1)
    ob[: ids.numel()] = ids
    h = ids.numel()
    if MAPL:
        a = TX.pop("A").to(torch.bfloat16).contiguous().view(torch.uint8).view(-1)
        ob[h: h + a.numel()] = a
        h += a.numel()
    ob[h: h + used] = pl.view(torch.uint8)[:used]
    return out, h + used

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    cshape = (*shape[:-1], K)
    n_tok = math.prod(cshape) // K
    if backward:
        code = unpack_code(payload, (cshape, dtype), backward)
        return torch.cat([code, torch.zeros(*cshape[:-1], 1, dtype=code.dtype, device=code.device)], -1)
    b = payload.detach().contiguous().view(torch.uint8)
    ids = b[: 2 * n_tok].clone().view(torch.bfloat16).view(*cshape[:-1], 1)
    h = 2 * n_tok
    if MAPL:
        RX["A"] = b[h: h + 2 * MODEL_DIM * K].clone().view(torch.bfloat16).view(MODEL_DIM, K)
        h += 2 * MODEL_DIM * K
    code = unpack_code(b[h:].clone().view(torch.bfloat16), (cshape, dtype), backward)
    return torch.cat([code, ids], -1)

def _tok_scale_code(amax):
    """absmax per token -> uint8 log2 code (1/8-octave steps, rounded up so the scale never clips)."""
    c = torch.ceil(torch.log2(amax.clamp_min(2.0 ** -60)) * 8).clamp(-128 * 4, 127 * 4)
    return c

def pack_tok2(t: Tensor, backward: bool):
    """Per-token rms scale (1-byte log code) + all 2^b midrise levels with the Gaussian-MSE-optimal step."""
    bits = BWD_BITS if backward else FWD_BITS
    x = t.detach().float().reshape(-1, K)
    n = x.size(0)
    crms = x.square().mean(0).sqrt().clamp_min(1e-30)
    xn = x / crms
    trms = xn.square().mean(1).sqrt()
    code8 = ((torch.round(torch.log2(trms.clamp_min(2.0 ** -60)) * 4) + 512) // 4).clamp(0, 255)
    s_tok = torch.exp2((code8 * 4 - 512) / 4)
    half = 1 << (bits - 1)
    y = xn / (s_tok[:, None] * _DELTA[bits]) - 0.5
    q = torch.floor(y + torch.rand_like(y)) if backward else torch.round(y)
    u = (q.clamp(-half, half - 1) + half).to(torch.int64).view(-1)
    body = _bitpack(u, bits)
    out = torch.zeros(2 * _code_container_numel(n), dtype=torch.uint8, device=t.device)
    out[: 4 * K] = crms.contiguous().view(torch.uint8)
    out[4 * K: 4 * K + n] = code8.to(torch.uint8)
    out[4 * K + n: 4 * K + n + body.numel()] = body
    return out.view(torch.bfloat16), 4 * K + n + body.numel()

def unpack_tok2(payload: Tensor, meta, backward: bool):
    shape, dtype = meta
    bits = BWD_BITS if backward else FWD_BITS
    b = payload.detach().contiguous().view(torch.uint8)
    n = math.prod(shape) // K
    crms = b[: 4 * K].clone().view(torch.float32)
    s_tok = torch.exp2((b[4 * K: 4 * K + n].to(torch.float32) * 4 - 512) / 4)
    half = 1 << (bits - 1)
    u = _bitunpack(b[4 * K + n:], bits, n * K).view(n, K)
    x = (u.to(torch.float32) - half + 0.5) * _DELTA[bits] * s_tok[:, None] * crms
    return x.to(dtype).view(shape)

def pack_tok(t: Tensor, backward: bool):
    bits = BWD_BITS if backward else FWD_BITS
    x = t.detach().float().reshape(-1, K)
    n = x.size(0)
    cur = x.square().mean(0)
    if CAUSAL_F and not backward:
        # causal: the decoded value of every position may depend only on that position and the past.
        # Channel scales come from an EMA over previous microbatches (sender state); the current batch updates it after use.
        ema = _CRMS_F.get("ms")
        crms = (ema.sqrt() if ema is not None else torch.ones_like(cur)).clamp_min(1e-30)
        _CRMS_F["ms"] = cur.clone() if ema is None else ema * CAUSAL_DECAY + cur * (1 - CAUSAL_DECAY)
    else:
        crms = cur.sqrt().clamp_min(1e-30)                       # per-channel normalization first
    xn = x / crms
    c = _tok_scale_code(xn.abs().amax(1))                        # per-token, no clipping
    code8 = ((c + 512) // 4).clamp(0, 255)                       # 1 byte: half-octave resolution after //4
    s_tok = torch.exp2((code8 * 4 - 512) / 8)                    # >= amax (rounded up)
    lv = (1 << (bits - 1)) - 1                                   # symmetric levels -lv..lv
    y = xn / s_tok[:, None] * lv
    q = torch.floor(y + torch.rand_like(y)) if backward else torch.round(y)
    u = (q.clamp(-lv, lv) + lv).to(torch.int64).view(-1)
    body = _bitpack(u, bits)
    out = torch.zeros(2 * _code_container_numel(n), dtype=torch.uint8, device=t.device)
    out[: 4 * K] = crms.contiguous().view(torch.uint8)
    out[4 * K: 4 * K + n] = code8.to(torch.uint8)
    out[4 * K + n: 4 * K + n + body.numel()] = body
    return out.view(torch.bfloat16), 4 * K + n + body.numel()

def unpack_tok(payload: Tensor, meta, backward: bool):
    shape, dtype = meta
    bits = BWD_BITS if backward else FWD_BITS
    b = payload.detach().contiguous().view(torch.uint8)
    n = math.prod(shape) // K
    crms = b[: 4 * K].clone().view(torch.float32)
    code8 = b[4 * K: 4 * K + n].to(torch.float32)
    s_tok = torch.exp2((code8 * 4 - 512) / 8)
    lv = (1 << (bits - 1)) - 1
    u = _bitunpack(b[4 * K + n:], bits, n * K).view(n, K)
    x = (u.to(torch.float32) - lv) / lv * s_tok[:, None] * crms
    return x.to(dtype).view(shape)

def pack_code(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    if not QUANT or (backward and not QUANT_B) or (not backward and not QUANT_F):
        raw = t.detach().to(torch.bfloat16).contiguous().view(torch.uint8).view(-1)
        out = torch.zeros(2 * _code_container_numel(raw.numel() // (2 * K)), dtype=torch.uint8, device=t.device)
        out[: raw.numel()] = raw
        return out.view(torch.bfloat16), raw.numel()
    if KLT:
        return pack_klt(t, backward)
    ts = TS_B if backward else TS_F
    if ts == 2:
        return pack_tok2(t, backward)
    if ts:
        return pack_tok(t, backward)
    bits, clip = (BWD_BITS, CLIP_B) if backward else (FWD_BITS, CLIP_F)
    x = t.detach().float().reshape(-1, K)
    n_tokens = x.size(0)
    rms = x.square().mean(0).sqrt().clamp_min(1e-20)
    half = 1 << (bits - 1)
    step = (clip * rms / half).contiguous()
    y = x / step
    if backward:
        q = torch.floor(y + torch.rand_like(y))
    else:
        q = torch.round(y)
    u = (q.clamp(-half, half - 1) + half).to(torch.int64).view(-1)
    body = _bitpack(u, bits)
    out = torch.zeros(2 * _code_container_numel(n_tokens), dtype=torch.uint8, device=t.device)
    out[: 4 * K] = step.view(torch.uint8)
    out[4 * K: 4 * K + body.numel()] = body
    return out.view(torch.bfloat16), 4 * K + body.numel()

def unpack_code(payload: Tensor, meta, backward: bool = False) -> Tensor:
    if not QUANT or (backward and not QUANT_B) or (not backward and not QUANT_F):
        shape, dtype = meta
        n = math.prod(shape)
        return payload.detach()[:n].contiguous().view(shape).to(dtype)
    if KLT:
        return unpack_klt(payload, meta, backward)
    ts = TS_B if backward else TS_F
    if ts == 2:
        return unpack_tok2(payload, meta, backward)
    if ts:
        return unpack_tok(payload, meta, backward)
    shape, dtype = meta
    bits = BWD_BITS if backward else FWD_BITS
    b = payload.detach().contiguous().view(torch.uint8)
    step = b[: 4 * K].clone().view(torch.float32)
    n = math.prod(shape)
    u = _bitunpack(b[4 * K:], bits, n)
    half = 1 << (bits - 1)
    x = (u.to(torch.float32) - half).view(-1, K) * step
    return x.to(dtype).view(shape)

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

class StashedStage(torch.autograd.Function):
    """Runs the stage body on a snapshot of the weights taken at forward time, saving only the
    (small) stage input. The backward recomputes in chunks with the same snapshot, so the
    gradient is exact for the weights the forward used, even if the optimizer moved since."""
    @staticmethod
    def forward(ctx, runner, x, *params):
        if WPRED and PRED["u"] is not None and PRED["d"] > 0:
            snap = [(p.detach().float() + PRED["d"] * u).to(torch.bfloat16) for p, u in zip(params, PRED["u"])]
        else:
            snap = [p.detach().to(torch.bfloat16) if p.dtype != torch.bfloat16 else p.detach().clone() for p in params]
        if MAPL and not runner.stage.is_last:
            TX["A"] = snap[-1]
        ctx.runner = runner
        ctx.x_req = x.requires_grad and not (FRZ["on"] and rank == FREEZE_N)   # nothing upstream to send to once frozen
        if runner.stage.is_last:
            # the last stage runs F and B back to back on the same weights: do both now, no recompute
            ctx.fused = runner.run_backward(x, snap, None, ctx.x_req)
            return ctx.fused[2]
        ctx.fused = None
        if NOREC:
            st = runner.stage
            st.ctx = runner.ctx
            nseq = st.ctx["tokens"].size(0)
            with torch.enable_grad():
                leaves = [t.requires_grad_(True) for t in snap]
                xi_full = None if st.is_first else x.detach().requires_grad_(ctx.x_req)
                codes = []
                for i in range(0, nseq, CHUNK):
                    sl = slice(i, i + CHUNK)
                    codes.append(st._body_chunk(None if st.is_first else xi_full[sl], leaves, sl)[0])
            ctx.graph = (xi_full, leaves, codes)
            return torch.cat([c.detach() for c in codes])
        ctx.save_for_backward(x, *snap)
        with torch.no_grad():
            return runner.run(x, snap)

    @staticmethod
    def backward(ctx, g):
        if ctx.fused is not None:
            gx, gps, _ = ctx.fused
            ctx.fused = None
            return (None, None if gx is None else gx * g.to(gx.dtype), *[gp * g.to(gp.dtype) for gp in gps])
        if NOREC:
            xi_full, leaves, codes = ctx.graph
            ctx.graph = None
            use_x = xi_full is not None and ctx.x_req
            inputs = ([xi_full] if use_x else []) + leaves
            gouts = [g[i * CHUNK:(i + 1) * CHUNK] for i in range(len(codes))]
            grads = torch.autograd.grad(codes, inputs, gouts, allow_unused=True)
            gx = grads[0] if use_x else None
            plist = ctx.runner.stage.plist
            gps = [(gr if gr is not None else torch.zeros_like(p)).to(p.dtype) for gr, p in zip(grads[1:] if use_x else grads, plist)]
            return (None, gx, *gps)
        x, *snap = ctx.saved_tensors
        gx, gps, _ = ctx.runner.run_backward(x, snap, g, ctx.x_req)
        return (None, gx, *gps)

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int, n_tokens_mb: int):
        super().__init__()
        self.idx = stage_index
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.blocks = nn.ModuleList(gpt.blocks[LSTART[stage_index]: LSTART[stage_index] + LAYOUT[stage_index]])
        names = []
        if self.is_first:
          if ANCH0:
            self.semb = gpt.semb[0]
            names += [self.semb]
            if BIGRAM:
                self.sbig = gpt.sbig[0]
                names += [self.sbig]
          else:
            self.embed, self.norm0 = gpt.embed, gpt.norm0
            names += [self.embed.weight]
            if EMB0 < MODEL_DIM:
                self.up0 = gpt.up0
                names += [self.up0]
            names += [self.norm0.gains]
            if MAPL and EMBS:
                self.semb = gpt.semb[0]
                names += [self.semb]
        else:
            if not ENC_FIXED:
                self.dec = gpt.dec[stage_index - 1]
                names += [self.dec]
            if NLDEC:
                self.nd1, self.nd2 = gpt.nd1[stage_index - 1], gpt.nd2[stage_index - 1]
                names += [self.nd1, self.nd2]
            if EMBS:
                self.semb = gpt.semb[stage_index if (MAPL or ANCH0) else stage_index - 1]
                names += [self.semb]
            if BIGRAM:
                self.sbig = gpt.sbig[stage_index]
                names += [self.sbig]
        for blk in self.blocks:
          names += [blk.norm1.gains, blk.q.weight, blk.q.bias, blk.k.weight, blk.k.bias, blk.v.weight, blk.v.bias,
                  blk.attnproj.weight, blk.attnproj.bias, blk.norm2.gains, blk.fc.weight, blk.fc.bias,
                  blk.mlpproj.weight, blk.mlpproj.bias]
        if self.is_last:
            self.normf, self.head = gpt.normf, gpt.head
            names += [self.normf.gains, self.head.weight, self.head.bias]
        else:
            if not ENC_FIXED:
                self.enc = gpt.enc[stage_index]
                names += [self.enc]
        if MAPL and not self.is_last:
            self.mapl_A = gpt.mapl_A[stage_index]
            names += [self.mapl_A]                 # always last in plist
        self.plist = names
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((n_tokens_mb // SEQ_LEN, SEQ_LEN, K + 1), torch.bfloat16)
        self.ctx = {}           # tokens / targets for the microbatch being run

    def run(self, x, snap):
        nseq = self.ctx["tokens"].size(0)
        cb = HEAD_CHUNK if self.is_last else CHUNK
        outs = [self._body_chunk(None if x is None else x[i:i + cb], snap, slice(i, i + cb)) for i in range(0, nseq, cb)]
        return torch.stack(outs).sum() if self.is_last else torch.cat([o[0] for o in outs])

    def run_backward(self, x, snap, g, x_req):
        nseq = self.ctx_b["tokens"].size(0)
        saved_ctx = self.ctx
        self.ctx = self.ctx_b
        cb = HEAD_CHUNK if self.is_last else CHUNK
        leaves = [s.detach().requires_grad_(True) for s in snap]
        gps = [torch.zeros_like(p, dtype=torch.float32) for p in self.plist]
        gx = torch.empty_like(x) if x_req else None
        loss_acc = None
        with torch.enable_grad():
            for i in range(0, nseq, cb):
                sl = slice(i, i + cb)
                if x_req:
                    xi = x[sl].detach().requires_grad_(True)
                else:
                    xi = None if x is None else x[sl].detach()   # input needed, its gradient not
                out = self._body_chunk(xi, leaves, sl)
                if self.is_last:
                    loss_acc = out.detach() if loss_acc is None else loss_acc + out.detach()
                inputs = ([xi] if x_req else []) + leaves
                if self.is_last:
                    gout = torch.ones_like(out) if g is None else g
                    grads = torch.autograd.grad(out, inputs, gout, allow_unused=True)
                else:
                    code, aux = out
                    if aux is not None and AUXW["w"] > 0:
                        wt = torch.tensor(AUXW["w"] * cb / AUX_SEQ, dtype=aux.dtype, device=aux.device)
                        grads = torch.autograd.grad([code, aux], inputs, [g[sl], wt], allow_unused=True)
                    else:
                        grads = torch.autograd.grad(code, inputs, g[sl], allow_unused=True)
                if x_req:
                    gx[sl] = grads[0]
                    grads = grads[1:]
                for acc, gr in zip(gps, grads):
                    if gr is not None:
                        acc += gr.float()
        self.ctx = saved_ctx
        return gx, [gp.to(p.dtype) for gp, p in zip(gps, self.plist)], loss_acc

    def _body_chunk(self, xi, snap, sl):
        cos, sin = rotary_tables(device)
        tok = self.ctx["tokens"][sl]
        Ud = self.ctx.get("Ad", FIXED["U"])
        if MAPL and not self.is_last:
            Ue, snap = snap[-1], snap[:-1]
        else:
            Ue = FIXED["U"]
        if self.is_first:
            return stage_first_c(tok, self.ctx["targets"][sl], FIXED["E"], cos, sin, Ud, Ue, FIXED["P"], FIXED["Pb"], *snap)
        if self.is_last:
            return stage_last_c(xi[..., :K], tok, self.ctx["targets"][sl], FIXED["E"], cos, sin, Ud, Ue, FIXED["P"], FIXED["Pb"], *snap)
        return stage_mid_c(xi[..., :K], tok, self.ctx["targets"][sl], FIXED["E"], cos, sin, Ud, Ue, FIXED["P"], FIXED["Pb"], *snap)

    def forward(self, x: Tensor, used: Tensor = None, tokens: Tensor = None, targets: Tensor = None):
        if self.is_first:
            tokens = x                   # official stage-0 input
        if not self.is_first:            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            tokens = ids_from_col(x[..., K])          # token ids arrive inside the billed payload
            ad = RX.pop("A", None) if MAPL else None   # MAPL: the sender's projector arrives in the same billed header
        if not self.is_last:
            targets = torch.cat([tokens[:, 1:].long(), torch.full_like(tokens[:, :1], -100).long()], 1)  # aux targets from ids only
        self.ctx = dict(tokens=tokens, targets=targets)
        if MAPL and not self.is_first:
            self.ctx["Ad"] = ad
        if torch.is_grad_enabled():
            self.ctx_b = self.ctx
            runner = _Runner(self, dict(self.ctx))
            x = StashedStage.apply(runner, x if not self.is_first else torch.zeros(()), *self.plist)
        else:
            snap = [p.detach() if p.dtype == torch.bfloat16 else p.detach().to(torch.bfloat16) for p in self.plist]
            if MAPL and not self.is_last:
                TX["A"] = snap[-1]
            x = self.run(x if not self.is_first else None, snap)
        if self.is_last:                 # returns the per-microbatch loss scalar
            return x
        x = torch.cat([x, ids_to_col(tokens).unsqueeze(-1)], -1)    # ids ride along to the next stage
        # ===== FROZEN: the wire send — do not edit this line =====
        return wire_pack(x)
        # ===== END FROZEN =====

@torch.compiler.disable
def ids_to_col(tokens):
    t = tokens.to(torch.int32)
    return torch.where(t > 32767, t - 65536, t).to(torch.int16).view(torch.bfloat16)

@torch.compiler.disable
def ids_from_col(col):
    return (col.detach().contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).clamp_(max=VOCAB_SIZE - 1)

class _Runner:
    """Binds a stage to the tokens/targets of one microbatch for its forward and later backward."""
    def __init__(self, stage, ctx):
        self.stage, self.ctx = stage, ctx
    def run(self, x, snap):
        self.stage.ctx = self.ctx
        return self.stage.run(None if self.stage.is_first else x, snap)
    def run_backward(self, x, snap, g, x_req):
        self.stage.ctx_b = self.ctx
        return self.stage.run_backward(None if self.stage.is_first else x, snap, g, x_req and not self.stage.is_first)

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

class SPEL(torch.optim.Optimizer):
    """Stiefel projector update (MAPL): tangent projection, heavy-ball momentum, spectral (orthogonalized)
    direction, polar retraction (exact, via SVD)."""
    def __init__(self, params, lr=0.0025, beta=0.9):
        super().__init__(params, dict(lr=lr, beta=beta))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                A, g = p.float(), p.grad.float()
                sym = 0.5 * (A.T @ g + g.T @ A)
                gR = g - A @ sym
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(gR)
                st["m"].mul_(group["beta"]).add_(gR, alpha=1 - group["beta"])
                d = zeropower_via_newtonschulz5(st["m"]).float()
                Uu, _, Vh = torch.linalg.svd(A - group["lr"] * d, full_matrices=False)
                p.copy_(Uu @ Vh)

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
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
       ["K", "FWD_BITS", "BWD_BITS", "CLIP_F", "CLIP_B", "N_MB", "EXTRA", "CHUNK", "HEAD_CHUNK", "TRAIN_STEPS",
        "COOLDOWN", "LR_MUON", "LR_EMBED", "LR_HEAD", "LR_SCALAR", "WD_MUON", "SUB_FIXED", "EMB0", "EMBS", "LR_SEMB", "DEC_LR_MULT", "SYNC", "ENC_FIXED", "AUX_W", "AUX_END", "AUX_SEQ", "KLT", "FWD_AVG", "BWD_AVG", "MAXB", "QUANT", "QUANT_F", "QUANT_B", "TOKSCALE", "TS_F", "TS_B", "ANCH0", "SEND_IDS", "MAPL", "LR_SPEL", "LPS", "MODEL_DIM", "LAYOUT", "BIGRAM", "BUCKETS", "NLDEC", "LR_NLDEC", "SPLIT_SENDS", "PROFILE", "WA", "STALE_RHO", "WPRED", "WPRED_BETA", "MUON_MU", "ADAM_B1", "FREEZE_AT", "FREEZE_N", "NOREC", "WARMUP", "SCHED", "LR_FLOOR", "MU_WARM", "MU_START", "CAUSAL_F", "CAUSAL_DECAY"]), console=True)
print0("="*100)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====
mbs = 512 // N_MB          # sequences per microbatch
n_microbatches = N_MB
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

HDIM = pick_hdim()
model = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM, hdim=HDIM)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
print0(f"mlp hidden {HDIM}", console=True)
assert len(model.blocks) == NUM_LAYERS and LPS == LAYOUT[rank]
# seed-fixed token embedding, identical on every rank (a constant, not a parameter: never trained)
FIXED = {}
_gen = torch.Generator().manual_seed(1337)
FIXED["E"] = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=_gen).to(torch.bfloat16).to(device)
_U = torch.linalg.qr(torch.randn(MODEL_DIM, K, generator=_gen))[0]   # shared boundary subspace (fixed, or init of enc/dec)
FIXED["U"] = _U.to(torch.bfloat16).to(device)
_gp = torch.Generator().manual_seed(4242 + rank)   # this stage's frozen anchor basis (local; never communicated)
_gb = torch.Generator().manual_seed(5151 + rank)
FIXED["Pb"] = (torch.linalg.qr(torch.randn(MODEL_DIM, max(BIGRAM, 8), generator=_gb))[0].T * MODEL_DIM**0.5 / max(BIGRAM, 8)**0.5).to(torch.bfloat16).to(device)
FIXED["P"] = (torch.linalg.qr(torch.randn(MODEL_DIM, max(EMBS, 8), generator=_gp))[0].T * MODEL_DIM**0.5 / max(EMBS, 8)**0.5).to(torch.bfloat16).to(device)
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size, mbs * SEQ_LEN).cuda()
del model
N_SLOTS = WA * (NUM_STAGES - 1) + EXTRA + 2 * N_MB + 8      # rotating chunk ids for in-flight microbatches
EVAL_ID = N_SLOTS
dist_config.pipeline_per_direction_p2p = True   # separate fwd / bwd communicators
pl_numel = _container_numel(mbs * SEQ_LEN)
if stage_mod.is_first:
    stage_in = (torch.zeros(mbs, SEQ_LEN, dtype=torch.int32, device=device),)
else:
    stage_in = (torch.zeros(pl_numel, dtype=torch.bfloat16, device=device, requires_grad=True),
                torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True))
if stage_mod.is_last:
    stage_out = (torch.zeros((), dtype=torch.float32, device=device, requires_grad=True),)
else:
    stage_out = (torch.zeros(pl_numel, dtype=torch.bfloat16, device=device, requires_grad=True),
                 torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True))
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
_init_sched = Schedule1F1B(stage, n_microbatches=N_SLOTS + 1, loss_fn=lambda out, tgt: out, scale_grads=False)
_init_sched._initialize_stage(stage_in, {}, None)
stage.has_backward = True


class AsyncPipe:
    """Flush-free 1F1B. Rank s runs F_0..F_{W-1} once, then pairs (F_{j+W}, B_j) forever, W = S-1-s+EXTRA.
    One call = N_MB pairs = one optimizer step. Every message posted in a call is matched in
    the same call, so nothing waits across the (frozen) validation barrier."""
    def __init__(self, stage, loader_fn):
        self.stage, self.loader_fn = stage, loader_fn
        self.W = WA * (world_size - 1 - rank) + (EXTRA if rank < world_size - 1 else 0)
        self.batches = {}
        self.next_batch = 0
        self.posted = {}        # op -> works for its inbound message
        self.sends = []
        self.loss = {}
        self.first_call = True
        self.prof = {}
        self.dbg_loss = []

    def _batch(self, b):
        while self.next_batch <= b:
            self.batches[self.next_batch] = self.loader_fn()
            self.next_batch += 1
        return self.batches[b]

    def _mb(self, m):
        inputs, targets = self._batch(m // N_MB)
        sl = slice((m % N_MB) * mbs, (m % N_MB + 1) * mbs)
        return inputs[sl], targets[sl]

    def _recv_ops(self, op):
        kind, m = op
        c = m % N_SLOTS
        if kind == "F":
            return [] if self.stage.is_first else self.stage.get_fwd_recv_ops(c)
        return [] if self.stage.is_last else self.stage.get_bwd_recv_ops(c)

    def _run(self, op):
        kind, m = op
        c = m % N_SLOTS
        if kind == "F":
            tokens, targets = self._mb(m)
            for b in [b for b in self.batches if b < m // N_MB - 1]:
                del self.batches[b]
            if FRZ["on"] and rank < FREEZE_N:
                args = (tokens,) if self.stage.is_first else ()
                kw = dict(targets=targets) if self.stage.is_last else {}
                with torch.no_grad():
                    self.stage.forward_one_chunk(c, args, kw, save_forward_output=False)
                sends = [] if self.stage.is_last else self.stage.get_fwd_send_ops(c)
                self.stage.fwd_cache.pop(c, None)
                return sends
            args = (tokens,) if self.stage.is_first else ()
            kw = dict(targets=targets) if self.stage.is_last else {}
            out = self.stage.forward_one_chunk(c, args, kw, save_forward_output=False)
            if self.stage.is_last:
                self.loss[m] = out
                self.dbg_loss.append(out.detach())
            return [] if self.stage.is_last else self.stage.get_fwd_send_ops(c)
        self.stage.backward_one_chunk(c, loss=self.loss.pop(m, None), last_backward=False)
        if FRZ["on"] and rank == FREEZE_N:
            self.stage.bwd_cache.pop(c, None)          # upstream is frozen: no gradient message
            return []
        return [] if self.stage.is_first else self.stage.get_bwd_send_ops(c)

    def call(self, k):
        ops = []
        if SYNC:
            base, w = k * N_MB, min(N_MB, world_size - rank)
            ops += [("F", base + i) for i in range(w)]
            for j in range(N_MB):
                ops.append(("B", base + j))
                if j + w < N_MB:
                    ops.append(("F", base + j + w))
            nxt_after = None
        else:
            if self.first_call:
                ops += [("F", m) for m in range(self.W)]
                self.first_call = False
            frozen_here = FRZ["on"] and rank < FREEZE_N
            for j in range(k * N_MB, (k + 1) * N_MB):
                ops += [("F", j + self.W)] if frozen_here else [("F", j + self.W), ("B", j)]
            nxt_after = ("F", (k + 1) * N_MB + self.W)
        for i, op in enumerate(ops):
            t0 = time.perf_counter()
            if op not in self.posted:
                r = self._recv_ops(op)
                self.posted[op] = _batch_p2p(r) if r else []
            _wait_batch_p2p(self.posted.pop(op))
            t1 = time.perf_counter()
            sends = self._run(op)
            t2 = time.perf_counter()
            if PROFILE:
                self.prof[op[0] + "wait"] = self.prof.get(op[0] + "wait", 0.0) + (t1 - t0)
                self.prof[op[0] + "run"] = self.prof.get(op[0] + "run", 0.0) + (t2 - t1)
            nxt = ops[i + 1] if i + 1 < len(ops) else nxt_after
            r = self._recv_ops(nxt) if (nxt is not None and nxt not in self.posted) else []
            if SPLIT_SENDS:
                if sends:
                    self.sends.append(_batch_p2p(sends))
                if r:
                    self.posted[nxt] = _batch_p2p(r)
                continue
            works = _batch_p2p(sends + r) if (sends or r) else []
            if r:
                self.posted[nxt] = works
            else:
                self.sends.append(works)
        if not SYNC and not self.stage.is_first:
            # match every forward message the upstream stage sent in this call (it runs W_up - W ahead),
            # so nothing is left in flight across the validation barrier
            up = rank - 1
            W_up = WA * (world_size - 1 - up) + (EXTRA if up < world_size - 1 else 0)
            for m in range((k + 1) * N_MB + self.W, (k + 1) * N_MB + W_up):
                op = ("F", m)
                if op not in self.posted:
                    r = self._recv_ops(op)
                    self.posted[op] = _batch_p2p(r) if r else []
        for w in self.sends:
            _wait_batch_p2p(w)
        self.sends = []

    @torch.no_grad()
    def evaluate(self, inputs, targets):
        """Forward-only pass over the validation set on a reserved chunk id. Returns the summed loss on the last stage."""
        total = torch.zeros((), device=device)
        send = []
        for i in range(inputs.size(0) // mbs):
            sl = slice(i * mbs, (i + 1) * mbs)
            if not self.stage.is_first:
                _wait_batch_p2p(_batch_p2p(self.stage.get_fwd_recv_ops(EVAL_ID)))
            args = (inputs[sl],) if self.stage.is_first else ()
            kw = dict(targets=targets[sl]) if self.stage.is_last else {}
            out = self.stage.forward_one_chunk(EVAL_ID, args, kw, save_forward_output=False)
            if self.stage.is_last:
                total += out.float()
            else:
                _wait_batch_p2p(send)
                send = _batch_p2p(self.stage.get_fwd_send_ops(EVAL_ID))
            self.stage.fwd_cache.pop(EVAL_ID, None)
        _wait_batch_p2p(send)
        return total


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = TRAIN_STEPS

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name == "nd1":
            w.normal_(std=1 / K**0.5)
        elif name == "nd2":
            w.zero_()
        elif name == "sbig":
            w.zero_()
        elif name == "mapl_A":
            w.copy_(_U)
        elif name == "semb":
            w.zero_()
        elif name == "up0":
            w.normal_(std=1 / w.size(-1)**0.5)
        elif name.startswith("enc"):
            w.copy_(_U.T)
        elif name.startswith("dec"):
            w.copy_(_U)
        elif name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()  # default torch init
            elif "head" in name:
                w.zero_()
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
        if not ANCH0:
            adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=LR_EMBED))
    if EMBS and (MAPL or ANCH0 or not stage_mod.is_first):
        adamw_groups.append(dict(params=[stage_mod.semb], lr=LR_SEMB))
    if BIGRAM:
        adamw_groups.append(dict(params=[stage_mod.sbig], lr=LR_SEMB))
    if NLDEC and not stage_mod.is_first:
        adamw_groups.append(dict(params=[stage_mod.nd1, stage_mod.nd2], lr=LR_NLDEC))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.head.weight], lr=LR_HEAD))
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2], lr=LR_SCALAR))
    optimizer1 = AdamW(adamw_groups, betas=(ADAM_B1, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    muon_params = [p for p in stage_mod.blocks.parameters() if p.ndim >= 2]
    muon_params += [stage_mod.enc] if (not stage_mod.is_last and not ENC_FIXED) else []
    muon_params += [stage_mod.up0] if (stage_mod.is_first and EMB0 < MODEL_DIM) else []
    muon_groups = [dict(params=muon_params)]
    if not stage_mod.is_first and not ENC_FIXED:
        muon_groups.append(dict(params=[stage_mod.dec], lr=LR_MUON * DEC_LR_MULT))
    optimizer2 = Muon(muon_groups, lr=LR_MUON, weight_decay=WD_MUON, mu=MUON_MU)
    optimizers = [optimizer1, optimizer2]
    if MAPL and not stage_mod.is_last:
        optimizers.append(SPEL([stage_mod.mapl_A], lr=LR_SPEL))
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    _delay = 0 if SYNC else (WA * (world_size - 1 - rank) + (EXTRA if rank < world_size - 1 else 0)) / N_MB
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"] / (1 + STALE_RHO * _delay)

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=COOLDOWN):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
            if SCHED == "cos":
                eta = 0.5 * (1 - math.cos(math.pi * eta))
        eta = LR_FLOOR + (1 - LR_FLOOR) * eta
        if WARMUP and step < WARMUP:
            eta *= (step + 1) / WARMUP
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
                if MU_WARM and "mu" in group:
                    f = min(step / MU_WARM, 1.0)
                    group["mu"] = (1 - f) * MU_START + f * MUON_MU
        AUXW["w"] = AUX_W * max(0.0, 1 - progress / AUX_END)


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
    pipe = AsyncPipe(stage, lambda: next(train_loader))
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
        if FREEZE_AT and step == FREEZE_AT:
            FRZ["on"] = True
            print0(f"freezing stages < {FREEZE_N} at step {step}", console=True)
        pipe.call(step)
        if PROFILE and step % 10 == 9:
            print(f"PROF rank{rank} step{step} " + " ".join(f"{k}={v / 10:.3f}" for k, v in sorted(pipe.prof.items())), flush=True)
            pipe.prof = {}
        if step == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(step)
        if DEBUG and step < DEBUG:
            gn = {n: round(p.grad.float().norm().item(), 4) for n, p in stage_mod.named_parameters()}
            pn = {n: round(p.float().norm().item(), 3) for n, p in stage_mod.named_parameters() if n in ("enc", "dec", "head.weight", "head.bias", "embed.weight")}
            ls = [round(v.item() / (mbs * SEQ_LEN), 4) for v in pipe.dbg_loss] if stage_mod.is_last else []
            print(f"DBG rank{rank} step{step} loss {ls} grad {gn} pnorm {pn}", flush=True)
        pipe.dbg_loss = []
        if WPRED:
            _prev = [p.detach().float().clone() for p in stage_mod.plist]
        for opt in ([] if (FRZ["on"] and rank < FREEZE_N) else optimizers):
            opt.step()
        if WPRED:
            with torch.no_grad():
                if PRED["u"] is None:
                    PRED["u"] = [torch.zeros_like(q) for q in _prev]
                    PRED["d"] = 0.0 if SYNC else math.ceil(pipe.W / N_MB)
                for u, q, p in zip(PRED["u"], _prev, stage_mod.plist):
                    u.mul_(WPRED_BETA).add_(p.detach().float() - q, alpha=1 - WPRED_BETA)
            del _prev
        stage_mod.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
