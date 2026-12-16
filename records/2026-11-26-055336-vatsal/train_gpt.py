"""
train_gpt.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
This version replaces data parallelism with real pipeline parallelism — one stage per rank
via torch.distributed.pipelining plus simulated slow links via receiver-side delays.
Stage boundaries use MAPL (learned Stiefel projectors + factorised anchors, arXiv 2606.05484) and the pipeline
runs a continuous (cross-step) 1F1B schedule. The last stage mixes a copy-sink pointer LM (CPLM) into its head and
validation reads out an EMA of the weights (late phase).
Campaign-7/Wave-1 candidate options: MBS = 128 (N = 4 microbatches, 3 working weight sets in WeightBuffers),
IDS_LOCAL (no token ids on the wire), SCALE_BITS = 8 (8-bit log2 per-row scales), STAGE_BLOCKS (per-stage block counts),
HEAD_LOSS_CHUNK = 32 (chunked head loss), ANCHOR_FROZEN_RANK (seed-derived frozen interior anchors + Muon M),
and SOAP + NORM_CONTROL in Muon.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import base64
import zlib
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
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
#   MAPL (learned stage boundaries)    #
########################################
# Janson et al., "Learned Subspace Compression for Communication-Efficient Pipeline Parallelism"
# (arXiv 2606.05484, eqs. 1-7). The blocks are ordinary full-rank blocks. At boundary p (stage p -> p+1):
#   sender   (eq. 1):  Z  = (X - anchor_p[ids]) . A_p                 -> [rows, K] on the wire (+ exact token ids
#                                                                          unless IDS_LOCAL: then every stage reads
#                                                                          the ids from its own copy of the batch)
#   receiver (eq. 2):  X^ = Z . A_p^T + anchor_{p+1}[ids]
# anchor_s[ids] = E_small_s[ids] . P_s: E_small_s [V, ANCHOR_RANK] is trained (bf16, AdamW), P_s [ANCHOR_RANK, d]
# is frozen with orthonormal rows and seed-derived (free). Every stage owns one anchor (used by its own decode and
# its own encode); stage 0's anchor IS its input embedding. A_p [d, K] (fp32, used as bf16) lives on the Stiefel
# manifold, is owned by the SENDER (rank p), counts towards the parameter cap and is trained by SPEL (below).
#
# How A_p travels. Nothing crosses a boundary except through the metered wire (wire_pack / wire_unpack):
#  * The receiver must decode every microbatch with the EXACT A_p its sender encoded that microbatch with (under
#    the continuous schedule the first S-1-p forwards of step k+1 are encoded with the pre-update A_p).
#    After an update, rank p ships bf16(A_p) piggybacked on its next forward message (in pack's payload, billed
#    through the used-byte count). EVERY forward message carries a 4-byte header (version << 1 | has_blob),
#    version = number of optimizer steps rank p had applied when it encoded the microbatch. Messages are
#    consumed in order, so the receiver keeps the last installed copy; asserts: has_blob  =>  version >=
#    installed, no blob  =>  version == installed (a mismatch means sender and receiver bookkeeping diverged).
#    After every validation the sender re-ships the current A_p on the first TRAINING message, so the (unbilled,
#    clock-stopped) validation traffic never makes a training step's A_p transfer free.
#  * The receiver's decode path contributes dL/dA_p = sum over tokens of dX^^T Z. It accumulates it (fp32) over
#    its n microbatches of step k inside the decode backward and ships it (bf16) piggybacked on its LAST
#    backward message of step k (header = step + 1, billed). Rank p's last backward of step k is the backward
#    that CONSUMES that very message (1F1B backwards arrive in microbatch order), and its optimizer step for
#    step k comes after it, so the blob always arrives before the SPEL step (asserted).
# Per step and boundary this costs 2 x d x K x 2 B (= 1 MiB at K=256) on top of the packed coordinate traffic.

BOUNDARY = "mapl"       # learned Stiefel boundaries (the fixed-basis SSN scheme of c4_*.py is not in this file)
assert BOUNDARY == "mapl"

VOCAB_SIZE = 50304
MODEL_DIM = 1024
NUM_STAGES = 8          # one per rank
BLOCKS_PER_STAGE = 2 # transformer blocks per pipeline stage
_stage_blocks_env = os.environ.get("STAGE_BLOCKS", "1,1,1,1,1,3,4,4").strip()
STAGE_BLOCKS = (tuple(int(x) for x in _stage_blocks_env.split(",")) if _stage_blocks_env
                else (BLOCKS_PER_STAGE,) * NUM_STAGES)
LOOPS = int(os.environ.get("LOOPS", "2"))
_stage_loops_env = os.environ.get("STAGE_LOOPS", "2,2,2,2,2,2,3,3").strip()
STAGE_LOOPS = (tuple(int(x) for x in _stage_loops_env.split(",")) if _stage_loops_env
               else (LOOPS,) * NUM_STAGES)
NUM_LAYERS = sum(STAGE_BLOCKS)
K = int(os.environ.get("K", "48"))
_boundary_ks_env = os.environ.get("BOUNDARY_KS", "48,48,48,48,64,64,96").strip()
BOUNDARY_KS = (tuple(int(x) for x in _boundary_ks_env.split(",")) if _boundary_ks_env
               else (K,) * (NUM_STAGES - 1))
ANCHOR_RANK = 64 # r_a of the factorised anchors E_small [V, r_a] . P [r_a, d]
ANCHOR_CONTEXT = int(os.environ.get("ANCHOR_CONTEXT", "4"))
ANCHOR_FROZEN_RANK = int(os.environ.get("ANCHOR_FROZEN_RANK", "0"))
HEAD_LOSS_CHUNK = int(os.environ.get("HEAD_LOSS_CHUNK", "32"))
PKO = bool(int(os.environ.get("PKO", "1")))
XSA = bool(int(os.environ.get("XSA", "1")))
LOGIT_MAP = os.environ.get("LOGIT_MAP", "asym").strip()
LOOP_REINJECT = bool(int(os.environ.get("LOOP_REINJECT", "1")))
VE_ANCHOR = bool(int(os.environ.get("VE_ANCHOR", "1")))
VALUE_GATE = bool(int(os.environ.get("VALUE_GATE", "1")))
FWD_ROTATE = os.environ.get("FWD_ROTATE", "hadamard").strip()
BWD_ROTATE = os.environ.get("BWD_ROTATE", "hadamard").strip()
ROT_SEED = int(os.environ.get("ROT_SEED", "4242"))
ZERO_DRAIN_VAL = bool(int(os.environ.get("ZERO_DRAIN_VAL", "0")))
assert len(STAGE_BLOCKS) == NUM_STAGES and all(b >= 1 for b in STAGE_BLOCKS)
assert len(STAGE_LOOPS) == NUM_STAGES and all(l >= 1 for l in STAGE_LOOPS)
assert len(BOUNDARY_KS) == NUM_STAGES - 1 and all(0 < k_i <= MODEL_DIM and k_i % 8 == 0 for k_i in BOUNDARY_KS)
assert 0 < K <= MODEL_DIM and K % 8 == 0 and 1 <= ANCHOR_RANK <= MODEL_DIM and BLOCKS_PER_STAGE >= 1 and LOOPS >= 1
assert ANCHOR_CONTEXT >= 1 and ANCHOR_FROZEN_RANK >= 0 and HEAD_LOSS_CHUNK >= 1
assert LOGIT_MAP in ("isru15", "asym") and FWD_ROTATE in ("none", "hadamard") and BWD_ROTATE in ("none", "hadamard")

# ---- last stage: CPLM copy-sink pointer LM (section "CPLM" below); its params are counted by mapl_param_count ----
CPLM = True             # False: the stock cross-entropy head (and the base FFN width)
CPLM_DIM = 128          # pointer q/k width -> 2*CPLM_DIM*MODEL_DIM + CPLM_DIM + 1 params (128: 262,273 -> FFN 1776;
                        # 32: 65,569 still fits the base FFN 1792)
CPLM_COPY_ID = 50257    # head row used as the <copy> slot: the first padding row of the 50304-row head (never a target)
CPLM_EOT_ID = 50256     # GPT-2 <|endoftext|>: FineWeb puts one in front of every document
CPLM_LR = 0.008         # AdamW lr of the pointer params (PR #379: Adam 0.008, betas (0.9, 0.99)), same lr schedule
assert CPLM_EOT_ID < CPLM_COPY_ID < VOCAB_SIZE and CPLM_DIM >= 1

def cplm_param_count() -> int:
    """W_q, W_k [2, CPLM_DIM, d] + sink key [CPLM_DIM] + query gain [1] (last stage only); 0 without CPLM."""
    return 2 * CPLM_DIM * MODEL_DIM + CPLM_DIM + 1 if CPLM else 0

PARAM_CAP = 203_828_352   # == BASELINE_PARAMS of the frozen cap check below (asserted there); used to size the FFN

def _block_param_count(ffn: int) -> int:
    d = MODEL_DIM
    n_heads = d // 128
    ext = (n_heads if XSA else 0) + ((d * ANCHOR_RANK + n_heads * 12) if VE_ANCHOR else 0) + ((d + n_heads) if VALUE_GATE else 0)
    return 4 * (d * d + d) + (d * ffn + ffn) + (ffn * d + d) + 2 * d + ext

def mapl_param_count(ffn: int | tuple[int, ...]) -> int:
    """Exact parameter count of the model for FFN width `ffn` (or per-stage tuple)."""
    d = MODEL_DIM
    ffns = (ffn,) * NUM_STAGES if isinstance(ffn, int) else ffn
    blocks_total = sum(nb * _block_param_count(f_s) for nb, f_s in zip(STAGE_BLOCKS, ffns))
    anchor_params = (VOCAB_SIZE * ANCHOR_RANK + (NUM_STAGES - 1) * ANCHOR_FROZEN_RANK * d
                     if ANCHOR_FROZEN_RANK > 0 else NUM_STAGES * VOCAB_SIZE * ANCHOR_RANK)
    if ANCHOR_CONTEXT > 1:
        n_ctx_stages = 1 if ANCHOR_FROZEN_RANK > 0 else NUM_STAGES
        anchor_params += n_ctx_stages * (ANCHOR_CONTEXT - 1) * ANCHOR_RANK
    reinject_params = sum((l_s - 1) * d for l_s in STAGE_LOOPS) if LOOP_REINJECT else 0
    return (blocks_total                             # full-rank blocks
            + anchor_params                          # stage 0 E_small + stages 1..7 E_small or FrozenAnchor.M
            + sum(d * k_i for k_i in BOUNDARY_KS)    # A_p, one per boundary (counts towards the cap)
            + reinject_params                        # optional loop re-injection gates
            + VOCAB_SIZE * d + VOCAB_SIZE + d        # head (weight + bias) + final RMSNorm gain
            + cplm_param_count())                    # CPLM pointer (last stage)

def _largest_ffn() -> int:
    ffn = 16
    while mapl_param_count(ffn + 16) <= PARAM_CAP:
        ffn += 16
    return ffn

_stage_ffn_env = os.environ.get("STAGE_FFN", "1776,1776,1776,1776,1776,1760,1728,1728").strip()
if _stage_ffn_env:
    STAGE_FFN = tuple(int(x) for x in _stage_ffn_env.split(","))
    assert len(STAGE_FFN) == NUM_STAGES and all(f >= 16 and f % 16 == 0 for f in STAGE_FFN)
    FFN_HIDDEN = STAGE_FFN[0]
    assert mapl_param_count(STAGE_FFN) <= PARAM_CAP
else:
    FFN_HIDDEN = _largest_ffn()   # largest multiple of 16 under the cap (== proxy_train.py --auto-ffn)
    STAGE_FFN = (FFN_HIDDEN,) * NUM_STAGES
    assert FFN_HIDDEN % 16 == 0 and mapl_param_count(FFN_HIDDEN) <= PARAM_CAP < mapl_param_count(FFN_HIDDEN + 16)

ANCHOR_P_SEED = 9100    # frozen anchor projector P_s of stage s: seed 9100 + s
A_INIT_SEED = 9200      # A_p of boundary p: common initial orthonormal basis, seed 1337; independently trained
ANCHOR_R_SEED = 9500    # frozen anchor table R_s of stage s: seed 9500 + s (== proxy_diag_t3.py)
ANCHOR_M_SEED = 9550    # frozen anchor projection M_s init of stage s: seed 9500 + 50 + s (== proxy_diag_t3.py)

def anchor_projector(dim: int, rank: int, idx: int) -> Tensor:
    """Frozen P_s in R^{r_a x d} with orthonormal rows (seed-derived, fp32, CPU)."""
    gen = torch.Generator().manual_seed(ANCHOR_P_SEED + idx)
    return torch.linalg.qr(torch.randn(dim, rank, generator=gen))[0].T.contiguous()

def random_stiefel(dim: int, rank: int, boundary: int) -> Tensor:
    """Random orthonormal A_p in R^{d x r} (fp32, CPU)."""
    gen = torch.Generator().manual_seed(1337)  # shared initial basis, independently trained per boundary
    max_k = max((rank,) + BOUNDARY_KS)
    return torch.linalg.qr(torch.randn(dim, max_k, generator=gen))[0][:, :rank].contiguous()

def init_frozen_anchor_m(dim: int, frank: int, anchor_rank: int, idx: int) -> Tensor:
    """Initial M_s in R^{frank x d} for FrozenAnchor of stage idx (matches proxy_diag_t3.py init_stages)."""
    gen = torch.Generator().manual_seed(ANCHOR_M_SEED + idx)
    q = torch.linalg.qr(torch.randn(max(frank, dim), min(frank, dim), generator=gen))[0]
    return ((q.T if frank <= dim else q) * (anchor_rank / min(frank, dim)) ** 0.5).contiguous()

class FactorAnchor(nn.Module):
    """anchor[ids] = E_small[ids] . P. E_small: trainable [V, r_a] (bf16, like c4's embedding); P: frozen buffer.
    Output dtype = E_small's (bf16): the residual stream dtype."""
    def __init__(self, vocab: int, rank: int, dim: int, idx: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, rank, dtype=torch.bfloat16))
        self.register_buffer("P", anchor_projector(dim, rank, idx), persistent=False)
        if ANCHOR_CONTEXT > 1:
            self.context_weight = nn.Parameter(torch.zeros((ANCHOR_CONTEXT - 1) * rank))

    def forward(self, tokens):
        e = F.embedding(tokens, self.weight)
        mixed = e
        if ANCHOR_CONTEXT > 1:
            weights = self.context_weight.view(ANCHOR_CONTEXT - 1, -1).type_as(e)
            for lag in range(1, ANCHOR_CONTEXT):
                shifted = F.pad(e[:, :-lag], (0, 0, lag, 0))
                mixed = mixed + shifted * weights[lag - 1]
        return mixed @ self.P.type_as(self.weight)

class FrozenAnchor(nn.Module):
    """anchor[ids] = R[ids] . M: R is a frozen seed-derived N(0,1) [V, frank] bf16 buffer (persistent=False,
    outside the parameter cap), M [frank, d] is a trainable Muon parameter. Output dtype = bf16."""
    def __init__(self, vocab: int, frank: int, dim: int, idx: int):
        super().__init__()
        self.M = nn.Parameter(torch.empty(frank, dim))
        gen = torch.Generator().manual_seed(ANCHOR_R_SEED + idx)
        R = torch.randn(vocab, frank, generator=gen).to(torch.bfloat16)
        self.register_buffer("R", R, persistent=False)

    def forward(self, tokens):
        return F.embedding(tokens, self.R) @ self.M.type_as(self.R)

########################################
#  CPLM: copy-sink pointer LM (last)   #
########################################
# modded-nanogpt PR #379 ("CPLM on record 92", shipped config CPLM=1 CPLM_QK_NORM=1, softmax gate), ported from
# proxy_train.py (--cplm --cplm-dim CPLM_DIM; band 0 = whole row, no gate warm-up):
#     p(y) = p_lm(y) * (1 - a * (1 - a_sink)) + a * p_copy(y)
#   a       : softmax mass of the <copy> slot = head row CPLM_COPY_ID (a padding row), same softcap as every logit;
#   p_lm    : the head's softmax renormalised over every column except <copy> (p_lm = p_full / (1 - a));
#   p_copy  : one pointer head (q/k width CPLM_DIM) on the normed final hidden state (the head's input) attending over
#             STRICTLY earlier positions j < i of the same document of the same 1024-token row (a document starts at
#             every EOT -- the EOT belongs to the document it opens -- and at position 0), plus a learned sink key;
#             p_copy(y) = attention mass on sources whose token x_j == y; the sink mass a_sink goes back to the LM.
#             q/k RMS-normed (fp32) with a learnable query gain, scores scaled by CPLM_DIM^-0.5.
# Loss = -log p(target), summed over the microbatch (the plain head's reduction), mixed in log space from per-row
# scalars of the softcapped logits (target logit, <copy> logit, logsumexp over the other columns):
#     log p = logaddexp( log p_lm(y) + log(1 - a (1 - a_sink)),  log a + log p_copy(y) ).
# Everything is local to the last stage: `tokens` are the exact ids that arrived with the activations (already on the
# wire for the anchors; with IDS_LOCAL the stage's own copy of the batch) and `targets` are the stage's own targets ->
# zero extra wire bytes. Validation uses the same
# mixture (the frozen loop only sums the per-microbatch losses this stage returns).
# Params (last stage only, in module._parameters, so WeightBuffers versions them like every other weight):
# W_q, W_k [2, CPLM_DIM, d] (AdamW, lr CPLM_LR, betas (0.9, 0.99), the AdamW weight decay), sink key [CPLM_DIM] and
# query gain [1] (same, no weight decay). No head rows are added (<copy> reuses a padding row).
CPLM_NEG = -1e9   # finite "masked" score: exp underflows to exactly 0 and the gradients stay finite

def cplm_valid_mask(tokens: Tensor) -> Tensor:
    """[mb, T(query i), T(source j)] bool: j < i and the same document (EOT-delimited) of the same row."""
    T = tokens.size(1)
    doc = (tokens == CPLM_EOT_ID).cumsum(1)                     # [mb, T] document index within the row
    pos = torch.arange(T, device=tokens.device)
    ok = pos[None, :] < pos[:, None]                            # [i, j]: strictly earlier source
    return ok[None] & (doc[:, None, :] == doc[:, :, None])

class CopyPointer(nn.Module):
    """The CPLM pointer head (PR #379 copy_qk_bank / copy_k_sink / copy_qk_gain): one head of width cdim."""
    def __init__(self, dim: int, cdim: int):
        super().__init__()
        self.cdim = cdim
        self.qk = nn.Parameter(torch.empty(2, cdim, dim))      # [W_q; W_k]
        self.k_sink = nn.Parameter(torch.empty(cdim))
        self.q_gain = nn.Parameter(torch.ones(1))

    def forward(self, xn: Tensor, tokens: Tensor, targets: Tensor):
        """xn: [mb, T, d] normed final hidden state; tokens/targets: [mb, T].
        Returns (log p_copy(target), log a_sink), both [mb, T] fp32."""
        q, k = F.linear(xn, self.qk.flatten(0, 1).type_as(xn)).float().chunk(2, dim=-1)
        q = F.rms_norm(q, (self.cdim,)) * self.q_gain
        k = F.rms_norm(k, (self.cdim,))
        scale = self.cdim ** -0.5
        s = torch.matmul(q, k.transpose(1, 2)) * scale         # [mb, T(i), T(j)] fp32
        s0 = (q @ self.k_sink.float()) * scale                  # [mb, T] sink score
        valid = cplm_valid_mask(tokens)
        match = valid & (tokens[:, None, :] == targets[:, :, None])
        log_z = torch.logaddexp(torch.logsumexp(s.masked_fill(~valid, CPLM_NEG), -1), s0)
        log_pc = torch.logsumexp(s.masked_fill(~match, CPLM_NEG), -1) - log_z   # ~ -1e9 when nothing matches
        return log_pc, s0 - log_z

def cplm_nll(z: Tensor, targets: Tensor, log_pc: Tensor, log_as: Tensor) -> Tensor:
    """Per-token -log p(target). z: softcapped logits [N, V] fp32 (read only through per-row scalars); targets,
    log_pc, log_as: [N]. Equals proxy_train.cplm_mixture(...)["nll"] at gate scale lambda = 1 (no warm-up)."""
    z_y = z.gather(1, targets[:, None]).squeeze(1)
    z_c = z[:, CPLM_COPY_ID]
    lse_nc = torch.logsumexp(z[:, :CPLM_COPY_ID], -1)          # log-sum-exp over every column except <copy>
    if CPLM_COPY_ID + 1 < z.size(1):
        lse_nc = torch.logaddexp(lse_nc, torch.logsumexp(z[:, CPLM_COPY_ID + 1:], -1))
    u = z_c - lse_nc                                           # a = sigmoid(u) exactly (no 1 - a cancellation)
    log_a, log_1m_a = F.logsigmoid(u), F.logsigmoid(-u)
    log_pt = z_y - lse_nc                                      # log p_lm(y), renormalised without <copy>
    lm = log_pt + torch.logaddexp(log_1m_a, log_a + log_as)    # p_lm(y) (1 - a + a a_sink)
    cp = log_a + log_pc                                        # a p_copy(y)
    return -torch.logaddexp(lm, cp)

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
        self.xsa_alpha = nn.Parameter(torch.zeros(self.num_heads)) if XSA else None
        if VE_ANCHOR:
            self.ve_proj = nn.Parameter(torch.empty(hdim, ANCHOR_RANK))
            self.ve_gate = nn.Parameter(torch.zeros(self.num_heads * 12))
        else:
            self.ve_proj = None
            self.ve_gate = None
        if VALUE_GATE:
            self.vgate_w = nn.Parameter(torch.zeros(self.num_heads * self.head_dim))
            self.vgate_b = nn.Parameter(torch.full((self.num_heads,), 4.0))
        else:
            self.vgate_w = None
            self.vgate_b = None

    def forward(self, x: Tensor, ve_code: Tensor = None):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if self.ve_proj is not None and ve_code is not None:
            ve = F.linear(ve_code.type_as(x), self.ve_proj.type_as(x))
            g = 2 * torch.sigmoid(F.linear(torch.cat([x[..., :6], ve[..., :6]], -1),
                                           self.ve_gate.view(self.num_heads, 12).type_as(x)))
            v = v + g[..., None] * ve.view(B, T, self.num_heads, self.head_dim)
        if self.vgate_w is not None:
            gw = self.vgate_w.view(1, 1, self.num_heads, self.head_dim).float()
            gb = self.vgate_b.view(1, 1, self.num_heads, 1).float()
            v = (v.float() * torch.sigmoid((v.float() * gw).sum(-1, keepdim=True) + gb)).to(v.dtype)
        if PKO:
            a, b = self.head_dim // 4, self.head_dim // 2
            prev = torch.cat([k[:, :1], k[:, :-1]], dim=1)
            k = torch.cat([k[..., :a], prev[..., a:b], k[..., b:b + a], prev[..., b + a:]], dim=-1)
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        if self.xsa_alpha is not None:
            dot = (y * v).sum(-1, keepdim=True)
            denom = v.square().sum(-1, keepdim=True).clamp_min(1e-8)
            y = y - torch.tanh(self.xsa_alpha).type_as(y).view(1, 1, self.num_heads, 1) * (dot / denom) * v
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, hdim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim, hdim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, ve_code: Tensor = None):
        x = x + self.attn(self.norm1(x), ve_code)
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.anchors = nn.ModuleList([
            FrozenAnchor(vocab_size, ANCHOR_FROZEN_RANK, model_dim, s) if (ANCHOR_FROZEN_RANK > 0 and s > 0)
            else FactorAnchor(vocab_size, ANCHOR_RANK, model_dim, s)
            for s in range(NUM_STAGES)
        ])
        self.A = nn.ParameterList([nn.Parameter(torch.empty(model_dim, BOUNDARY_KS[s])) for s in range(NUM_STAGES - 1)])
        block_ffns = [STAGE_FFN[s] for s in range(NUM_STAGES) for _ in range(STAGE_BLOCKS[s])]
        if len(block_ffns) != num_layers:
            block_ffns = [FFN_HIDDEN] * num_layers
        self.blocks = nn.ModuleList([Block(model_dim, f_i) for f_i in block_ffns])  # all full-rank
        self.proj = Linear(model_dim, vocab_size)  # stock full V x d head
        self.norm2 = RMSNorm(model_dim)
        if CPLM:   # registered last: counted by the frozen cap check; owned by the last stage
            self.cplm = CopyPointer(model_dim, CPLM_DIM)
        if LOOP_REINJECT:
            self.reinject_gates = nn.ModuleList([
                nn.ParameterList([nn.Parameter(torch.zeros(model_dim)) for _ in range( max(0, STAGE_LOOPS[s] - 1) )])
                for s in range(NUM_STAGES)
            ])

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

# Quantized MAPL-coordinate transport with exact uint16 token IDs.
CODEC = 'lean'
WIRE_BITS = 4 # forward bits per coordinate: 4 | 6 | 8 (round-to-nearest) | 16 (bf16 verbatim)
BACKWARD_BITS = 4 # backward bits per coordinate: 4 | 6 | 8 (stochastic rounding) | 16
assert WIRE_BITS in (3, 4, 5, 6, 8, 16) and BACKWARD_BITS in (3, 4, 5, 6, 8, 16)
# IDS_LOCAL: no token ids on the forward wire (-2 B/token). The frozen data loader hands EVERY rank the identical batch
# (`next(train_loader)` on all ranks, and `val_inputs` on all ranks), so each receiving stage takes the ids of the
# microbatch it decodes from its own copy: the schedule passes them as the `tokens` kwarg, split by the same
# microbatching as stage 0's inputs (training: the segment's per-step batches; validation: schedule.eval's split of
# val_inputs). Debug (env IDS_CHECK=1, never in scored runs): the ids ARE still shipped (and billed) and every receiver
# asserts, for every training and validation microbatch, that its local ids equal the shipped ones.
IDS_LOCAL = bool(int(os.environ.get("IDS_LOCAL", "0"))) # True: token ids are not shipped (local lookup)
IDS_CHECK = bool(int(os.environ.get("IDS_CHECK", "0"))) and IDS_LOCAL
ID_SLOTS = 0 if (IDS_LOCAL and not IDS_CHECK) else 1   # bf16 id slots per row on the forward wire
WIRE_COLS = K + ID_SLOTS                              # columns of the in-graph wire tensor (coordinates + id slot)
# SCALE_BITS: per-row scales of the lean codec, both legs: 16 = bf16 | 8 = an 8-bit code c per row and one
# int32 reference exponent per message (4 B): scale = 2^((ref - c) / SCALE_LOG_STEPS), the smallest grid point >= the
# row's absmax / qmax (no clipping; exact power-of-two arithmetic, identical on sender and receiver). 256 codes span
# 256 / SCALE_LOG_STEPS octaves below the message's largest row; rows below that range get a coarser (still
# non-clipping) step. -1 B per row and leg = -2 B/token.
SCALE_BITS = int(os.environ.get("SCALE_BITS", "16")) # 16 (bf16) | 8 (log2 code)
SCALE_LOG_STEPS = 16 # SCALE_BITS = 8: grid points per octave (2^(1/16) = 4.4% steps; 16 octaves of row range)
assert SCALE_BITS in (8, 16) and (SCALE_BITS == 16 or CODEC == 'lean') and 1 <= SCALE_LOG_STEPS <= 128
# CODEC = 'entropy': m dense bits per coordinate + n 1-byte escape slots per row (round-to-nearest forward,
# stochastic rounding backward). Row bytes = 2 (bf16 step) + K*m/8 + n, the same for every row and message.
FWD_DENSE_BITS = 4 # m, forward (2..8)
FWD_ESCAPES = 4 # n, forward (0..K)
BWD_DENSE_BITS = 3 # m, backward (2..8)
BWD_ESCAPES = 2 # n, backward (0..K)
assert CODEC in ('lean', 'entropy')
assert 2 <= FWD_DENSE_BITS <= 8 and 2 <= BWD_DENSE_BITS <= 8 and 0 <= FWD_ESCAPES <= K and 0 <= BWD_ESCAPES <= K

def _pack_codes(codes: Tensor, bits: int) -> Tensor:
    """uint8 codes (< 2**bits), flat -> bit-packed uint8 bytes (bits*len/8 of them)."""
    if bits == 4:
        return codes[0::2] | (codes[1::2] << 4)
    if bits == 6:   # 4 codes -> 3 bytes (24 bits, little-endian)
        c = codes.view(-1, 4).to(torch.int32)
        v = c[:, 0] | (c[:, 1] << 6) | (c[:, 2] << 12) | (c[:, 3] << 18)
        return torch.stack((v & 255, (v >> 8) & 255, v >> 16), dim=-1).to(torch.uint8).flatten()
    if bits in (3, 5):
        c = codes.view(-1, 8).to(torch.int64)
        v = c[:, 0]
        for i in range(1, 8):
            v = v | (c[:, i] << (bits * i))
        return torch.stack([(v >> (8*i)) & 255 for i in range(bits)], -1).to(torch.uint8).flatten()
    assert bits == 8
    return codes

def _unpack_codes(packed: Tensor, bits: int) -> Tensor:
    if bits == 4:
        return torch.stack((packed & 15, packed >> 4), dim=-1).flatten()
    if bits == 6:
        b = packed.view(-1, 3).to(torch.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        return torch.stack((v & 63, (v >> 6) & 63, (v >> 12) & 63, v >> 18), dim=-1).flatten()
    if bits in (3, 5):
        b = packed.view(-1, bits).to(torch.int64)
        v = b[:, 0]
        for i in range(1, bits):
            v = v | (b[:, i] << (8*i))
        return torch.stack([(v >> (bits*i)) & ((1 << bits)-1) for i in range(8)], -1).to(torch.uint8).flatten()
    return packed

def _hadamard_block(n: int) -> Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.size(0) < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0) * (0.5 ** 0.5)
    return h

_ROT_CACHE = {}

def _get_rot(k_dim: int, backward: bool, device) -> Tensor | None:
    rot_mode = BWD_ROTATE if backward else FWD_ROTATE
    if rot_mode != "hadamard":
        return None
    key = (k_dim, backward, str(device))
    if key not in _ROT_CACHE:
        b = k_dim & -k_dim
        hb = _hadamard_block(b)
        H = torch.block_diag(*([hb] * (k_dim // b)))
        gen = torch.Generator().manual_seed(ROT_SEED + int(backward))
        signs = torch.randint(0, 2, (k_dim,), generator=gen, dtype=torch.float32) * 2 - 1
        _ROT_CACHE[key] = (H * signs[None, :]).to(device)
    return _ROT_CACHE[key]

@torch.compile
def quantize_coords(values: Tensor, backward: bool):
    values = values.float()
    rot = _get_rot(values.size(-1), backward, values.device)
    if rot is not None:
        values = values @ rot.T
    bits = BACKWARD_BITS if backward else WIRE_BITS
    qmax = (1 << (bits - 1)) - 1
    scales = (values.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-30)
    scales = scales.to(SCALE_DTYPE).float()
    scaled = (values / scales).clamp(-qmax, qmax)
    rounded = torch.floor(scaled + torch.rand_like(scaled)) if backward else scaled.round()
    codes = (rounded + qmax).to(torch.uint8).flatten()
    return _pack_codes(codes, bits), scales.to(SCALE_DTYPE).flatten()

@torch.compile
def dequantize_coords(codes: Tensor, scales: Tensor, backward: bool, k_dim: int = K):
    bits = BACKWARD_BITS if backward else WIRE_BITS
    codes = _unpack_codes(codes, bits)
    qmax = (1 << (bits - 1)) - 1
    out = (codes.float().reshape(-1, k_dim) - qmax) * scales[:, None]
    rot = _get_rot(k_dim, backward, out.device)
    return out @ rot if rot is not None else out

# ---- SCALE_BITS = 8: 8-bit log2 per-row scales (lean codec) ----
_LOG_FRAC = [2.0 ** (j / SCALE_LOG_STEPS) for j in range(SCALE_LOG_STEPS)]   # 2^(j/F), j < F: the fp32 mantissa table

def log_scale(e: Tensor) -> Tensor:
    """int32 exponent index e -> fp32 2^(e / SCALE_LOG_STEPS) as (fp32 table value in [1, 2)) x (an exact power of two
    built from its bits): bit-exact and device independent, so sender and receiver use the very same step."""
    q = torch.div(e, SCALE_LOG_STEPS, rounding_mode="floor")
    frac = torch.tensor(_LOG_FRAC, dtype=torch.float32, device=e.device)[(e - q * SCALE_LOG_STEPS).long()]
    return frac * ((q.clamp(-126, 127) + 127) << 23).to(torch.int32).view(torch.float32)

@torch.compile
def quantize_coords_log8(values: Tensor, backward: bool):
    """-> (packed codes, uint8 per-row scale codes c, int32 [1] reference exponent ref): row scale 2^((ref - c)/F),
    the smallest grid point >= absmax / qmax (so neither leg clips: the stochastic leg stays exactly unbiased)"""
    values = values.float()
    rot = _get_rot(values.size(-1), backward, values.device)
    if rot is not None:
        values = values @ rot.T
    bits = BACKWARD_BITS if backward else WIRE_BITS
    qmax = (1 << (bits - 1)) - 1
    t = (values.abs().amax(dim=-1) / qmax).clamp_min(2.0 ** -126)
    e = torch.ceil(torch.log2(t) * SCALE_LOG_STEPS).to(torch.int32)
    e = e + (log_scale(e) < t).to(torch.int32)          # fp32 log2 rounding: make e the smallest index with
    e = e - (log_scale(e - 1) >= t).to(torch.int32)     # 2^(e/F) >= t
    ref = e.amax()
    c = (ref - e).clamp(0, 255)
    scales = log_scale(ref - c)
    scaled = (values / scales[:, None]).clamp(-qmax, qmax)
    rounded = torch.floor(scaled + torch.rand_like(scaled)) if backward else scaled.round()
    codes = (rounded + qmax).to(torch.uint8).flatten()
    return _pack_codes(codes, bits), c.to(torch.uint8), ref.reshape(1).to(torch.int32)

@torch.compile
def dequantize_coords_log8(codes: Tensor, c: Tensor, ref: Tensor, backward: bool, k_dim: int = K):
    bits = BACKWARD_BITS if backward else WIRE_BITS
    codes = _unpack_codes(codes, bits)
    qmax = (1 << (bits - 1)) - 1
    out = (codes.float().reshape(-1, k_dim) - qmax) * log_scale(ref - c.to(torch.int32))[:, None]
    rot = _get_rot(k_dim, backward, out.device)
    return out @ rot if rot is not None else out

def lean_roundtrip(coords: Tensor, backward: bool):
    """(decoded coordinates, packed codes) of the lean codec with the configured scales (CODEC_STATS / tests)"""
    if SCALE_BITS == 8:
        codes, c, ref = quantize_coords_log8(coords, backward)
        return dequantize_coords_log8(codes, c, ref, backward), codes
    codes, scales = quantize_coords(coords, backward)
    return dequantize_coords(codes, scales, backward), codes

# ---- constant-rate entropy codec (CODEC = 'entropy'): every row of K coordinates -> exactly ec_row_bytes bytes ----
#   [0, 2)       bf16 step D (little-endian bit pattern)
#   K*m/8 bytes  dense codes, m bits each, 8 codes -> m bytes little-endian: c in [0, 2L] -> q = c - L,
#                L = 2^(m-1) - 1; c = 2^m - 1 is ESCAPE
#   n bytes      escape slots: the j-th ESCAPE of the row (coordinate order) reads slot j,
#                slot = (|q| - L - 1) | 128 * (q < 0), so |q| in [L+1, E], E = L + 128; unused slots are 0
#   x^ = q * D. Escape positions are implied by the ESCAPE symbol (no index bytes).
# Rate control picks the smallest D for which the row fits: t = the (n+1)-th largest |x| of the row, amax = its max,
#   D = bf16_ceil(max(t / (L + h), amax / (E + h))), one bf16 ulp more if fp32 rounding left t/D or amax/D over,
#   h = 0 for stochastic rounding (backward), min(1/2, (K-1)/(12 L)) for round-to-nearest (forward; MSE-optimal).
# Every |x| <= t then lands in the dense range, at most n coordinates escape and no escape is clipped, so the row
# always fits its fixed budget and the stochastic leg is exactly unbiased (E[x^] = x). The two clamps below are
# guards that provably never fire. The codec only sees [rows, width] float rows (width = K here; any multiple of 8).
def _ec_cfg(backward: bool):
    return (BWD_DENSE_BITS, BWD_ESCAPES) if backward else (FWD_DENSE_BITS, FWD_ESCAPES)

def ec_row_bytes(backward: bool, width: int = K) -> int:
    m, n_esc = _ec_cfg(backward)
    return 2 + width * m // 8 + n_esc

def _ec_pack_bits(codes: Tensor, m: int) -> Tensor:
    """int [rows, width] codes < 2**m -> uint8 [rows, width*m/8] (8 codes -> m bytes, little-endian)."""
    c = codes.to(torch.int64).view(codes.shape[0], codes.shape[1] // 8, 8)
    v = c[..., 0]
    for i in range(1, 8):
        v = v | (c[..., i] << (m * i))
    return torch.stack([(v >> (8 * j)) & 255 for j in range(m)], dim=-1).view(codes.shape[0], -1).to(torch.uint8)

def _ec_unpack_bits(packed: Tensor, m: int) -> Tensor:
    b = packed.to(torch.int64).reshape(packed.shape[0], -1, m)
    v = b[..., 0]
    for j in range(1, m):
        v = v | (b[..., j] << (8 * j))
    return torch.stack([(v >> (m * i)) & ((1 << m) - 1) for i in range(8)], dim=-1).view(packed.shape[0], -1)

@torch.compile
def ec_encode(values: Tensor, backward: bool) -> Tensor:
    """[rows, width] -> uint8 [rows * ec_row_bytes(backward, width)]; stochastic rounding on the gradient leg."""
    m, n_esc = _ec_cfg(backward)
    L, ESC = (1 << (m - 1)) - 1, (1 << m) - 1
    E = L + 128
    x = values.float()
    a = x.abs()
    if n_esc > 0:
        top = torch.topk(a, n_esc + 1, dim=1).values
        amax, t = top[:, 0], top[:, n_esc]
    else:
        amax = t = a.amax(dim=1)
    h = 0.0 if backward else min(0.5, (x.shape[1] - 1) / (12 * L))
    sb = (torch.maximum(t / (L + h), amax / (E + h)).clamp_min(2.0 ** -100).view(torch.int32) + 0xFFFF) & -65536
    over_lim = torch.ge if (not backward and h == 0.5) else torch.gt   # RTN must stay strictly below L + 1/2
    step = sb.view(torch.float32)
    sb = sb + (over_lim(t / step, L + h) | over_lim(amax / step, E + h)).to(torch.int32) * 65536
    s = x / sb.view(torch.float32)[:, None]
    q = (torch.floor(s + torch.rand_like(s)) if backward else torch.round(s)).clamp(-E, E).to(torch.int32)
    esc = q.abs() > L
    slot = torch.cumsum(esc.to(torch.int32), dim=1)                   # 1-based escape number of each coordinate
    over = esc & (slot > n_esc)
    q = torch.where(over, torch.where(q < 0, -L, L), q)
    esc = esc & ~over
    hi = sb >> 16
    parts = [torch.stack((hi & 255, hi >> 8), dim=1).to(torch.uint8), _ec_pack_bits(torch.where(esc, ESC, q + L), m)]
    if n_esc > 0:
        mag = q.abs() - (L + 1)
        byte = torch.where(q < 0, mag + 128, mag)
        parts.append(torch.stack([torch.where(esc & (slot == j + 1), byte, 0).sum(dim=1) for j in range(n_esc)],
                                 dim=1).to(torch.uint8))
    return torch.cat(parts, dim=1).flatten()

@torch.compile
def ec_decode(raw: Tensor, rows: int, backward: bool, width: int = K) -> Tensor:
    """uint8 [rows * ec_row_bytes(backward, width)] -> fp32 [rows, width]."""
    m, n_esc = _ec_cfg(backward)
    L, ESC, nd = (1 << (m - 1)) - 1, (1 << m) - 1, width * m // 8
    p = raw.view(rows, 2 + nd + n_esc).to(torch.int32)
    step = ((p[:, 0] | (p[:, 1] << 8)) << 16).view(torch.float32)
    dense = _ec_unpack_bits(p[:, 2:2 + nd], m)
    q = dense - L
    if n_esc > 0:
        esc = dense == ESC
        idx = (torch.cumsum(esc.to(torch.int32), dim=1) - 1).clamp(0, n_esc - 1).to(torch.int64)
        b = torch.gather(p[:, 2 + nd:], 1, idx)
        val = (b & 127) + (L + 1)
        q = torch.where(esc, torch.where(b >= 128, -val, val), q)
    return q.float() * step[:, None]

# ---- byte layout of one message (rows = mbs * 1024 token rows; the container has the same size both ways) ----
#   [0:4)     int32 header. forward: (A version << 1) | has_blob. backward: 0, or (step + 1) with a blob attached
#   rows * 2  bf16 per-row scales   | (bits < 16)           rows * K * bits / 8  packed codes
#     (SCALE_BITS = 8: 4 B int32 reference exponent, then rows * 1 B scale codes, then the codes)
#   rows * 2K bf16 coordinates      | (bits == 16, no scales)
#   rows * ec_row_bytes(leg)        | CODEC == 'entropy' (step + dense codes + escape slots, row-major, see above)
#   rows * 2  uint16 token ids (forward only; backward reconstructs exact zeros); absent when IDS_LOCAL
#   2*d*K     optional blob: bf16 A_p (forward) / bf16 dL/dA_p (backward); only counted in `used` when attached
# Scales are rounded to their transmitted bf16 value BEFORE quantizing coordinates.
# Token IDs are detached integers, so their backward gradient is identically zero.
# Forward IDs and both projector blobs remain explicit, metered payloads.
SCALE_DTYPE = torch.bfloat16
SCALE_BYTES = 2 if SCALE_BITS == 16 else 1
SCALE_REF_BYTES = 0 if SCALE_BITS == 16 else 4   # per message, on a leg with bits < 16 (lean codec)
HDR_BYTES = 4
MAX_K = max((K,) + BOUNDARY_KS)
BLOB_BYTES = MODEL_DIM * MAX_K * 2

def _coord_row_bytes(bits: int, k_dim: int = K) -> int:
    return 2 * k_dim if bits >= 16 else SCALE_BYTES + k_dim * bits // 8

def _msg_ref_bytes(backward: bool) -> int:
    """per-message scale reference bytes of one leg (SCALE_BITS = 8, lean codec, quantized leg)"""
    bits = BACKWARD_BITS if backward else WIRE_BITS
    return SCALE_REF_BYTES if (CODEC == 'lean' and bits < 16) else 0

def coord_row_bytes(backward: bool, k_dim: int = K) -> int:
    """Coordinate bytes per row of one leg; constant per row (and so per message) for both codecs."""
    if CODEC == 'entropy':
        return ec_row_bytes(backward, k_dim)
    return _coord_row_bytes(BACKWARD_BITS if backward else WIRE_BITS, k_dim)

def wire_capacity(rows: int) -> int:
    """Fixed container size in bytes: header (+ scale reference) + rows x (the larger leg + 2 B id) + one blob."""
    if CODEC == 'entropy':   # the larger leg: forward (coordinates + 2 B id) or backward (coordinates)
        return HDR_BYTES + rows * max(ec_row_bytes(False, MAX_K) + 2 * ID_SLOTS, ec_row_bytes(True, MAX_K)) + BLOB_BYTES
    return (HDR_BYTES + SCALE_REF_BYTES
            + rows * (max(_coord_row_bytes(WIRE_BITS, MAX_K), _coord_row_bytes(BACKWARD_BITS, MAX_K)) + 2 * ID_SLOTS) + BLOB_BYTES)

def wire_bytes_per_token(rows: int, tokens_per_step: int) -> float:
    """What the frozen meter reports as bytes_per_token (WAN mode): per boundary and token, both legs. Every
    message bills its used bytes + the 8 B float64 count; per step and boundary one A_p and one dL/dA_p blob:
    coord_row_bytes(fwd) + 2 (id, unless IDS_LOCAL) + coord_row_bytes(bwd) + 2 * (HDR_BYTES + 8) / rows
    (+ the per-message scale references / rows when SCALE_BITS = 8) + 2 * BLOB_BYTES * UPDATES_PER_STEP / tokens."""
    if ID_SLOTS == 1 and SCALE_REF_BYTES == 0:
        return (coord_row_bytes(False) + 2 + coord_row_bytes(True) + 2 * (HDR_BYTES + 8) / rows
                + 2 * BLOB_BYTES * UPDATES_PER_STEP / tokens_per_step)
    return (coord_row_bytes(False) + 2 * ID_SLOTS + coord_row_bytes(True)
            + (2 * (HDR_BYTES + 8) + _msg_ref_bytes(False) + _msg_ref_bytes(True)) / rows
            + 2 * BLOB_BYTES * UPDATES_PER_STEP / tokens_per_step)

class MaplState:
    """Per-rank bookkeeping of the two MAPL boundaries a rank touches: its OUTGOING A_rank (sender) and its
    INCOMING A_{rank-1} (receiver). One instance per process (`mapl`); tests swap it per simulated rank."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.step = 0         # optimizer steps completed on this rank == version of this rank's own A
        # ---- sender side (outgoing boundary) ----
        self.tx_A = None      # bf16 [d, K]: the A the forward in flight encodes with (set by mapl_encode)
        self.tx_ver = -1      # its version
        self.tx_shipped = -1  # version whose blob last went on the wire; reset to -1 after validation (re-ship)
        self.grad_in = None   # fp32 [d, K]: the receiver's decode-path dL/dA for this step (backward blob)
        # ---- receiver side (incoming boundary) ----
        self.rx_A = None      # bf16 [d, K]: installed copy of the incoming A (version of the last header)
        self.rx_ver = -1
        self.rx_gacc = None   # fp32 [d, K]: decode-path dL/dA accumulated over this step's microbatches
        self.n_bwd = 0        # backward messages packed since the last blob (n per step)

    # forward leg, receiver: header (+ blob) of an arriving activation message
    def install(self, hdr: int, blob, k_dim: int = K):
        ver, has = hdr >> 1, hdr & 1
        assert 0 <= ver < (1 << 30), f"corrupt wire header {hdr}"
        if has:
            assert ver >= self.rx_ver, f"A version went backwards: {ver} < installed {self.rx_ver}"
            self.rx_A = blob.view(torch.bfloat16).view(MODEL_DIM, k_dim).clone()   # clone: recv buffers are reused
            self.rx_ver = ver
        else:
            assert self.rx_A is not None and ver == self.rx_ver, (
                f"sender encoded with A version {ver}, receiver holds {self.rx_ver} and no blob arrived")

    # backward leg, sender: header (+ blob) of an arriving gradient message
    def recv_grad_blob(self, hdr: int, blob, k_dim: int = K):
        if hdr == 0:
            return
        assert hdr == self.step + 1, f"dL/dA blob of step {hdr - 1} arrived during step {self.step}"
        assert self.grad_in is None, "two dL/dA blobs within one step"
        self.grad_in = blob.view(torch.bfloat16).view(MODEL_DIM, k_dim).float()    # .float(): a copy

    def take_grad_in(self) -> Tensor:
        g, self.grad_in = self.grad_in, None
        assert g is not None, "the receiver's dL/dA blob did not arrive before the optimizer step"
        return g

    # receiver: decode-path gradient (called from _MaplDecode.backward, i.e. strictly before the same
    # microbatch's backward message is packed)
    def add_gacc(self, gA: Tensor):
        if self.rx_gacc is None or self.rx_gacc.shape != gA.shape:
            self.rx_gacc = torch.zeros_like(gA, dtype=torch.float32)
        self.rx_gacc.add_(gA.float())

    def pop_gacc(self) -> Tensor:
        assert self.rx_gacc is not None
        blob = self.rx_gacc.to(torch.bfloat16)
        self.rx_gacc.zero_()
        return blob

mapl = MaplState()

# debug only (unset in scored runs; consumes extra RNG): on every packed message, the sender also codes its rows
# with BOTH codecs and accumulates the reconstruction error; printed per rank at every validation.
CODEC_STATS = bool(int(os.environ.get("CODEC_STATS", "0")))
_codec_stats = {}

@torch.no_grad()
def codec_stats_add(coords: Tensor, backward: bool):
    x, rows = coords.float(), coords.shape[0]
    bits = BACKWARD_BITS if backward else WIRE_BITS
    m, n_esc = _ec_cfg(backward)
    if bits < 16:
        lean, codes = lean_roundtrip(coords, backward)
        hist = torch.bincount(_unpack_codes(codes, bits).long(), minlength=1 << bits).double()
    else:   # bf16 verbatim
        lean = coords.to(torch.bfloat16).float()
        hist = torch.zeros(1, dtype=torch.float64, device=coords.device)
    ent_raw = ec_encode(coords, backward)
    ent = ec_decode(ent_raw, rows, backward)
    p = ent_raw.view(rows, 2 + K * m // 8 + n_esc)
    ec_dense = _ec_unpack_bits(p[:, 2:2 + K * m // 8], m)
    esc = ec_dense == (1 << m) - 1
    ec_hist = torch.bincount(ec_dense.reshape(-1).long(), minlength=1 << m).double()
    row_esc = torch.bincount(esc.sum(dim=1).clamp_max(n_esc).long(), minlength=n_esc + 1).double()
    leg = "bwd" if backward else "fwd"
    s = _codec_stats.get(leg)
    if s is None:
        s = _codec_stats[leg] = dict(rows=0, x2=0.0, lean_e2=0.0, ent_e2=0.0, hist=torch.zeros_like(hist),
                                     ec_hist=torch.zeros_like(ec_hist), row_esc=torch.zeros_like(row_esc))
    s["rows"] += rows
    s["x2"] += float((x * x).sum())
    s["lean_e2"] += float(((lean - x) ** 2).sum())
    s["ent_e2"] += float(((ent - x) ** 2).sum())
    s["hist"] += hist
    s["ec_hist"] += ec_hist
    s["row_esc"] += row_esc

def _shannon_bits(hist: Tensor) -> float:
    p = hist[hist > 0] / hist.sum()
    return float(-(p * torch.log2(p)).sum())

def codec_stats_report(step: int):
    for leg in ("fwd", "bwd"):
        s = _codec_stats.get(leg)
        if not s or s["rows"] == 0:
            continue
        bwd = leg == "bwd"
        bits = BACKWARD_BITS if bwd else WIRE_BITS
        m, n_esc = _ec_cfg(bwd)
        h_lean = _shannon_bits(s["hist"]) if bits < 16 else 16.0
        h_ec = _shannon_bits(s["ec_hist"])
        re = s["row_esc"] / s["row_esc"].sum()
        mean_esc = float((re * torch.arange(len(re), device=re.device)).sum())
        full_esc = float(re[-1])
        print(f"[codec rank {rank} step {step} {leg}] rows={s['rows']}"
              f" | lean {bits}b ({_coord_row_bytes(bits)} B/row): NMSE={s['lean_e2']/max(s['x2'], 1e-30):.4e}"
              f" H={h_lean:.2f}b ({2 + K * h_lean / 8:.2f} B/row ideal)"
              f" | entropy m{m}+{n_esc}esc ({ec_row_bytes(bwd)} B/row): NMSE={s['ent_e2']/max(s['x2'], 1e-30):.4e}"
              f" H_dense={h_ec:.2f}b escapes/row={mean_esc:.2f} (at_cap={full_esc:.3f})", flush=True)

def pack(t: Tensor, backward: bool = False):
    # t: [mbs, 1024, k_dim + ID_SLOTS] bf16: k_dim coordinates (+ 1 slot of uint16 token ids on the forward leg unless IDS_LOCAL)
    rows = t.shape[0] * t.shape[1]
    w_cols = t.shape[-1]
    k_dim = w_cols - ID_SLOTS
    coords = t.view(rows, w_cols)[:, :k_dim]
    if CODEC_STATS:
        codec_stats_add(coords.detach(), backward)
    if CODEC == 'entropy':
        coord_bytes = ec_encode(coords, backward)
    else:
        bits = BACKWARD_BITS if backward else WIRE_BITS
        if bits >= 16:
            coord_bytes = coords.contiguous().view(torch.uint8).flatten()
        elif SCALE_BITS == 8:
            codes, c, ref = quantize_coords_log8(coords, backward)
            coord_bytes = torch.cat([ref.view(torch.uint8), c, codes])
        else:
            codes, scales = quantize_coords(coords, backward)
            coord_bytes = torch.cat([scales.view(torch.uint8), codes])
    if backward:
        mapl.n_bwd += 1
        last_mb = mapl.n_bwd == update_microbatches
        if last_mb:
            mapl.n_bwd = 0
        send_gA = last_mb and (not FREEZE_A or not torch.is_grad_enabled())
        hdr = (mapl.step + 1) if (last_mb and not FREEZE_A) else 0
        parts = [torch.tensor([hdr], dtype=torch.int32, device=t.device).view(torch.uint8), coord_bytes]
        if last_mb and not FREEZE_A:
            parts.append(mapl.pop_gacc().view(torch.uint8).flatten())
        elif last_mb and mapl.rx_gacc is not None:
            mapl.rx_gacc.zero_()
    else:
        assert mapl.tx_A is not None
        send_A = (mapl.tx_ver != mapl.tx_shipped) and not FREEZE_A
        if mapl.tx_ver != mapl.tx_shipped:
            mapl.tx_shipped = mapl.tx_ver
        hdr = (mapl.tx_ver << 1) | int(send_A)
        parts = [torch.tensor([hdr], dtype=torch.int32, device=t.device).view(torch.uint8), coord_bytes]
        if ID_SLOTS:
            id_bytes = t.view(rows, w_cols)[:, k_dim].contiguous().view(torch.uint8).flatten()
            parts.append(id_bytes)
        if send_A:
            parts.append(mapl.tx_A.contiguous().view(torch.uint8).flatten())
    raw = torch.cat(parts)
    used = int(raw.numel())
    cap = wire_capacity(rows)
    assert used <= cap, (used, cap)
    buf = torch.zeros(cap, dtype=torch.uint8, device=t.device)
    buf[:used] = raw
    return buf.view(torch.bfloat16), used

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    rows = shape[0] * shape[1]
    k_dim = shape[-1] - ID_SLOTS
    blob_bytes_cur = MODEL_DIM * k_dim * 2
    raw = payload.view(torch.uint8).flatten()
    hdr = int(raw[:HDR_BYTES].view(torch.int32).item())
    pos = HDR_BYTES
    if CODEC == 'entropy':
        nb = rows * ec_row_bytes(backward, k_dim)
        coords = ec_decode(raw[pos:pos + nb], rows, backward, k_dim)
        pos += nb
    else:
        bits = BACKWARD_BITS if backward else WIRE_BITS
        if bits >= 16:
            nb = rows * k_dim * 2
            coords = raw[pos:pos + nb].view(torch.bfloat16).view(rows, k_dim).float()
            pos += nb
        elif SCALE_BITS == 8:
            ref = raw[pos:pos + 4].view(torch.int32)
            pos += 4
            c = raw[pos:pos + rows]
            pos += rows
            code_bytes = rows * k_dim * bits // 8
            codes = raw[pos:pos + code_bytes]
            pos += code_bytes
            coords = dequantize_coords_log8(codes, c, ref, backward, k_dim)
        else:
            scale_bytes = rows * 2
            code_bytes = rows * k_dim * bits // 8
            scales = raw[pos:pos + scale_bytes].view(SCALE_DTYPE).float()
            pos += scale_bytes
            codes = raw[pos:pos + code_bytes]
            pos += code_bytes
            coords = dequantize_coords(codes, scales, backward, k_dim)
    if backward:
        if hdr != 0:
            mapl.recv_grad_blob(hdr, raw[pos:pos + blob_bytes_cur], k_dim)
        if ID_SLOTS == 0:
            return coords.to(dtype).view(shape)
        zeros = torch.zeros(rows, 1, dtype=dtype, device=payload.device)
        return torch.cat([coords.to(dtype), zeros], dim=-1).view(shape)
    if ID_SLOTS:
        id_slot = raw[pos:pos + rows * 2].view(dtype).view(rows, 1)
        pos += rows * 2
    if hdr & 1:
        mapl.install(hdr, raw[pos:pos + blob_bytes_cur], k_dim)
    else:
        mapl.install(hdr, None, k_dim)
    if ID_SLOTS == 0:
        return coords.to(dtype).view(shape)
    return torch.cat([coords.to(dtype), id_slot], dim=-1).view(shape)

class _MaplDecode(torch.autograd.Function):
    """eq. (2): X^ = Z A^T + anchor, with A the receiver's bf16 copy of the version this microbatch was encoded
    with. Its backward ALSO accumulates the decode-path gradient dL/dA = sum_tokens dX^^T Z into mapl.rx_gacc
    (fp32); because _MaplDecode is downstream of _WireUnpack in the forward graph, its backward runs strictly
    before the microbatch's backward message is packed. Same ops/dtypes as autograd's `z @ A.T + anchor`."""
    @staticmethod
    def forward(ctx, z: Tensor, anchor: Tensor, A: Tensor):
        ctx.save_for_backward(z, A)
        return z @ A.T + anchor.type_as(z)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        z, A = ctx.saved_tensors
        go = grad_out.to(z.dtype)
        gz = go @ A
        gA = go.reshape(-1, go.size(-1)).T @ z.reshape(-1, z.size(-1))   # [d, K], bf16 matmul
        mapl.add_gacc(gA)
        return gz, go, None

def mapl_split(x: Tensor):
    """Unpack wire tensor [mbs, 1024, k_dim + 1] bf16 -> (coords [mbs, 1024, k_dim] bf16, token ids [mbs, 1024] int32).
    Detaching the id slot zeroes its gradient in the backward message."""
    k_dim = x.size(-1) - 1
    coords = x[..., :k_dim]
    tokens = x[..., k_dim].detach().contiguous().view(torch.uint16).to(torch.int32)
    return coords, tokens

_ids_check = {"train": 0, "val": 0}

@torch.compiler.disable
def mapl_local_ids(x: Tensor, tokens: Tensor) -> Tensor:
    """IDS_LOCAL receiver: `tokens` came from this stage's own batch split; with IDS_CHECK=1 the wire still carries
    the sender's ids and we assert they are identical for every microbatch."""
    if not IDS_CHECK:
        return x
    coords, shipped = mapl_split(x)
    assert torch.equal(shipped, tokens.int()), (
        f"IDS_CHECK rank {rank}: locally looked-up token ids differ from the ids the sender shipped "
        f"({int((shipped != tokens.int()).sum())} of {shipped.numel()} differ)")
    leg = "train" if torch.is_grad_enabled() else "val"
    if _ids_check["train"] + _ids_check["val"] == 0:
        print(f"[ids-check rank {rank}] first {leg} microbatch: local ids == shipped ids ({shipped.numel()} tokens)",
              flush=True)
    _ids_check[leg] += 1
    return coords

@torch.compiler.disable
def mapl_decode(coords: Tensor, anchor: Tensor) -> Tensor:
    """paper eq. (2) with the incoming A_{p-1} that unpack just installed for this very message."""
    assert mapl.rx_A is not None
    return _MaplDecode.apply(coords, anchor, mapl.rx_A)

def mapl_project(h: Tensor, anchor: Tensor, A: Tensor) -> Tensor:
    """paper eq. (1): Z = (X - anchor_p[ids]) A_p, using bf16(A_p) exactly like the receiver's copy."""
    return (h - anchor.type_as(h)) @ A.type_as(h)

@torch.compiler.disable
def mapl_encode(h: Tensor, anchor: Tensor, A: Tensor, tokens: Tensor) -> Tensor:
    """-> [mbs, 1024, K + 1] bf16: the K coordinates (they carry the gradient) and the token ids bitcast into the
    last slot. Registers bf16(A) and its version for `pack`, which runs right after in the same forward."""
    mapl.tx_A, mapl.tx_ver = A.type_as(h).detach(), (0 if FREEZE_A else mapl.step)
    coords = mapl_project(h, anchor, A).to(torch.bfloat16)
    if ID_SLOTS == 0:   # IDS_LOCAL: the receiver has the ids already
        return coords
    id_slot = tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)
    return torch.cat([coords, id_slot], dim=-1)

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
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.loops = STAGE_LOOPS[stage_index]
        self.anchor = gpt.anchors[stage_index]   # every stage owns one anchor; stage 0's is its input embedding
        if not self.is_last:
            self.A = gpt.A[stage_index]          # the sender owns the Stiefel projector of its outgoing boundary
        b0, b1 = sum(STAGE_BLOCKS[:stage_index]), sum(STAGE_BLOCKS[:stage_index + 1])
        self.blocks = nn.ModuleList(gpt.blocks[b0:b1])
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
            if CPLM:   # registered LAST: its init draws come after every other parameter's (the rest init as before)
                self.cplm = gpt.cplm
        if LOOP_REINJECT and hasattr(gpt, "reinject_gates"):
            self.reinject_gates = gpt.reinject_gates[stage_index]
        else:
            self.reinject_gates = None
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            k_in = BOUNDARY_KS[stage_index - 1]
            self.wire_meta = ((mbs, 1024, k_in + ID_SLOTS), torch.bfloat16)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, tokens: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            anchor = self.anchor(tokens)
            x = anchor                   # the anchor is the input embedding
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            if IDS_LOCAL:                # tokens: this microbatch's ids from the stage's own copy of the batch
                coords = mapl_local_ids(x, tokens)
            else:
                coords, tokens = mapl_split(x)
            anchor = self.anchor(tokens)
            x = mapl_decode(coords, anchor)  # Z A_{p-1}^T + anchor_p[ids]

        ve_code = F.embedding(tokens, self.anchor.weight) if (VE_ANCHOR and hasattr(self.anchor, "weight")) else None
        h0 = x
        for l_idx in range(self.loops):
            if l_idx > 0 and self.reinject_gates is not None and l_idx - 1 < len(self.reinject_gates):
                x = x + self.reinject_gates[l_idx - 1].type_as(x) * h0
            for blk in self.blocks:
                # Recompute block activations during backward, preserving microbatch weight versions.
                x = checkpoint(blk, x, ve_code, use_reentrant=False) if torch.is_grad_enabled() else blk(x, ve_code)
        if self.is_last:                 # returns the per-microbatch loss scalar
            return self.head_loss(x, tokens, targets)
        x = mapl_encode(x, anchor, self.A, tokens)   # (X - anchor_p[ids]) A_p, token ids in the last slot
        # ===== FROZEN: the wire send — do not edit this line =====
        return wire_pack(x)
        # ===== END FROZEN =====

    def _head_loss_chunk(self, x: Tensor, tokens: Tensor, targets: Tensor) -> Tensor:
        xn = self.norm2(x)
        logits = self.proj(xn).float()
        logits = (23 * torch.sigmoid((logits + 5) / 7.5) if LOGIT_MAP == "asym"
                  else 15 * logits * (logits.square() + 15**2).rsqrt())
        if CPLM:
            log_pc, log_as = self.cplm(xn, tokens, targets)
            return cplm_nll(logits.view(targets.numel(), -1), targets.reshape(-1),
                            log_pc.reshape(-1), log_as.reshape(-1)).sum()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.reshape(-1), reduction="sum")

    def head_loss(self, x: Tensor, tokens: Tensor, targets: Tensor) -> Tensor:
        """last stage: summed NLL of the microbatch -- the CPLM mixture, or the stock softcapped cross-entropy,
        evaluated in chunks of at most HEAD_LOSS_CHUNK sequences along dim=0."""
        def chunk_loss(xc, tc, yc):
            return (checkpoint(self._head_loss_chunk, xc, tc, yc, use_reentrant=False)
                    if torch.is_grad_enabled() else self._head_loss_chunk(xc, tc, yc))
        if x.size(0) <= HEAD_LOSS_CHUNK:
            return chunk_loss(x, tokens, targets)
        x_chunks = x.split(HEAD_LOSS_CHUNK, dim=0)
        tok_chunks = (None,) * len(x_chunks) if tokens is None else tokens.split(HEAD_LOSS_CHUNK, dim=0)
        return sum(chunk_loss(xc, tc, yc)
                   for xc, tc, yc in zip(x_chunks, tok_chunks, targets.split(HEAD_LOSS_CHUNK, dim=0)))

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
#   Continuous (cross-step) 1F1B       #
########################################
# Stock Schedule1F1B fills and drains the pipeline every training step. Here the 1F1B steady state
# runs straight across step boundaries: microbatch stream m = k*n + j (step k, chunk j), the op order
# on every rank is exactly torch's Schedule1F1B order over a stream of (steps in segment)*n
# microbatches, with the fused send/recv batching kept as is. Each rank applies its optimizer step
# right after its own last backward of step k, before its next forward, so the forwards of step k+1
# that were already issued (the first S-1-rank of them) used the not-yet-updated weights; their
# backwards come after the update and their gradients accumulate into step k+1's gradient.
# The pipeline is only filled/drained around validation steps and the end of training.
#
# Weight versioning: an autograd graph of an in-flight microbatch must keep the weights of its own
# forward (torch.compile'd graphs save the parameters themselves for backward: an in-place update
# either raises a version-counter error or, with p.data = ..., silently recomputes from the new
# values). So the optimizers update MASTER parameters that never appear in any graph, and the stage
# computes with WORKING COPIES, a ring sized for the update frequency: after an update an idle set (its last
# readers all finished their backward) is refreshed from the masters and bound into the modules.
# Gradients of every microbatch land on its working copy and are folded into the master's .grad
# right after its backward.

CONTINUOUS = bool(int(os.environ.get("CONTINUOUS", "1")))             # False: stock Schedule1F1B
DRAIN_EVERY_STEP = bool(int(os.environ.get("DRAIN_EVERY_STEP", "0"))) # debug: continuous code path, but drain each step
EARLY_BWD_SEND = True # fire the boundary backward send before the optimizer step
# Organizer permission: fixed data steps may contain several disjoint optimizer updates.
# Every inner update and projector transfer remains inside the unchanged training clock/meter.
UPDATES_PER_STEP = int(os.environ.get("UPDATES_PER_STEP", "1"))
SUBSTEP_LR_SCALE = float(os.environ.get("SUBSTEP_LR_SCALE", "1"))
SUBSTEP_HALFLIFE = os.environ.get("SUBSTEP_HALFLIFE", "none")
assert UPDATES_PER_STEP in (1, 2, 4, 8)
assert SUBSTEP_LR_SCALE > 0 and SUBSTEP_HALFLIFE in ("none", "beta2", "all")
assert CONTINUOUS or UPDATES_PER_STEP == 1
# INFLIGHT_EXTRA: in-flight cap W_r = S - r + INFLIGHT_EXTRA microbatches per rank (0 = the torch order above). With
# INFLIGHT_EXTRA > 0 every rank REPLAYS a static per-rank op order (REPLAY_ORDERS below; generated offline by the
# meter simulator with the dynamic backward-priority policy at the PCIe calibration, campaign7/work/sched_bytes/
# order_tool.py): mostly B/F alternation with an occasional B,B then F,F. The order, not the timing, fixes which weight
# version every forward uses, so the loss runs (fast links) and the timing run (WAN) see the same staleness. Checked
# when loaded (replay_check): counts, causality, the in-flight cap, max staleness 1 and the two-weight-buffer condition
# (cap <= n + 1). Posting plan (_replay): before every op ONE fused batch = the previous op's send + this op's recv
# (torch's 1F1B pattern); at a step's last backward that batch is posted before the optimizer step (the gradient
# leaves before the update, like EARLY_BWD_SEND). order_tool.py verifies this plan is deadlock-free with ONE p2p FIFO
# per rank and rendezvous sends (the conservative NCCL model).
INFLIGHT_EXTRA = 0 # 0 | 1; the working-copy ring grows for the cap and update frequency
assert INFLIGHT_EXTRA in (0, 1)
REPLAY_STRICT = bool(int(os.environ.get("REPLAY_STRICT", "0")))   # debug: replay the strict torch order (cap S-r+extra)
CONT_DEBUG = bool(int(os.environ.get("CONT_DEBUG", "0")))
MAPL_CHECK_DIR = os.environ.get("MAPL_CHECK_DIR")   # debug only (unset in real runs): per-rank A_p / version dumps + logs
MAPL_CHECK_EVERY = int(os.environ.get("MAPL_CHECK_EVERY", "10"))

def strict_order(n: int, steps: int, r: int, S: int, extra: int) -> str:
    """the torch Schedule1F1B op order over a segment's microbatch stream (what `segment` runs without replay)"""
    M = n * steps
    W = min(M, S - r + extra)
    out, fi = ["F"] * W, W
    for _ in range(M):
        out.append("B")
        if fi < M:
            out.append("F")
            fi += 1
    return "".join(out)

def replay_check(orders: list, n: int, steps: int, extra: int, updates: int = UPDATES_PER_STEP):
    """Check causality, cap, update-age bounds and working-copy reuse for the exact replayed order."""
    S, M = len(orders), n * steps
    assert updates in (1, 2, 4, 8) and n % updates == 0
    assert extra in (0, 1), "only the tested inflight caps are supported"
    update_n = n // updates
    for r, s in enumerate(orders):
        assert len(s) == 2 * M and s.count("F") == M and set(s) <= {"F", "B"}, f"rank {r}: malformed order"
        nf = nb = ver = 0
        max_age = (S - 1 - r + extra + update_n - 1) // update_n
        buffers = max(2, max_age + 1)
        used = {}
        for c in s:
            if c == "F":
                assert nf - nb < S - r + extra, f"rank {r}: in-flight cap exceeded at forward {nf}"
                assert 0 <= nf // update_n - ver <= max_age, f"rank {r}: forward {nf} would be {nf // update_n - ver} updates stale"
                used[nf] = ver
                nf += 1
            else:
                assert nb < nf, f"rank {r}: backward {nb} before its forward"
                del used[nb]
                nb += 1
                if nb % update_n == 0:
                    ver += 1
                    assert all(v % buffers != ver % buffers for v in used.values()), f"rank {r}: live weight buffer would be overwritten"

_replay_cache = {}

def replay_order(n: int, steps: int, r: int, S: int) -> str:
    """this rank's op order for a segment of `steps` steps (string over {F, B}), checked once per segment length"""
    key = (n, INFLIGHT_EXTRA, steps)
    if key not in _replay_cache:
        if REPLAY_STRICT:
            orders = [strict_order(n, steps, q, S, INFLIGHT_EXTRA) for q in range(S)]
        else:
            assert key in REPLAY_ORDERS, (f"no replayed op order for (n, extra, steps) = {key}: regenerate REPLAY_ORDERS"
                                          " with campaign7/work/sched_bytes/order_tool.py embed --lengths ...")
            orders = zlib.decompress(base64.b64decode(REPLAY_ORDERS[key])).decode().split("|")
        assert len(orders) == S, (len(orders), S)
        replay_check(orders, n, steps, INFLIGHT_EXTRA)
        _replay_cache[key] = orders
    return _replay_cache[key][r]

class WeightBuffers:
    def __init__(self, stage_mod, n_buffers=2):
        self.slots = [(m, k) for m in stage_mod.modules() for k, p in m._parameters.items() if p is not None]
        self.master = [m._parameters[k] for m, k in self.slots]
        self.sets = [[nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad) for p in self.master]
                     for _ in range(n_buffers)]
        self.active = 0
        self.version = 0          # number of optimizer updates reflected in the active working set
        self.inflight = [0] * n_buffers  # live readers prevent reuse of a weight version
        self._bind(0)

    def _bind(self, i):
        for (m, k), q in zip(self.slots, self.sets[i]):
            m._parameters[k] = q
        self.active = i

    @torch.no_grad()
    def refresh(self):
        """after the masters were updated: copy them into the idle working set and activate it"""
        j = (self.active + 1) % len(self.sets)
        assert self.inflight[j] == 0, "a pending backward still needs the weight set about to be overwritten"
        torch._foreach_copy_([q.data for q in self.sets[j]], [p.data for p in self.master])
        self._bind(j)
        self.version += 1

    @torch.no_grad()
    def flush_grads(self):
        """fold working-copy grads (of whichever set a finished backward used) into the masters' .grad"""
        for qs in self.sets:
            for p, q in zip(self.master, qs):
                if q.grad is not None:
                    if p.grad is None:
                        p.grad = q.grad
                    else:
                        p.grad.add_(q.grad)
                    q.grad = None

    def restore(self):
        for (m, k), p in zip(self.slots, self.master):
            m._parameters[k] = p

class ContinuousSchedule1F1B(Schedule1F1B):
    """Schedule1F1B whose training entry point is `segment`: a generator running `n_steps` consecutive
    training steps as one 1F1B stream. Eval (validation) is inherited unchanged."""
    def __init__(self, stage, n_microbatches, **kwargs):
        # Storage covers in-flight work independently of the fixed batch subdivision.
        slots = max(n_microbatches, stage.num_stages + INFLIGHT_EXTRA)
        super().__init__(stage, n_microbatches=slots, **kwargs)
        self._n_microbatches = n_microbatches

    weights = None   # WeightBuffers or None
    debug = False    # CONT_DEBUG: staleness statistics + weight-set sanity checks
    stale = total = 0
    replay = False   # INFLIGHT_EXTRA > 0 (or REPLAY_STRICT): run the replayed per-rank op order

    @property
    def n_slots(self) -> int:
        """stage chunk slots (recv buffers, caches): microbatch m uses slot m % n_slots; >= the in-flight cap"""
        return max(self._n_microbatches, self._num_stages + INFLIGHT_EXTRA)

    def _initialize_stage(self, *args, **kwargs):
        if self.n_slots == self._n_microbatches:
            return super()._initialize_stage(*args, **kwargs)
        n = self._n_microbatches   # the stage's per-chunk infra for n_slots chunks; eval still splits into n
        self._n_microbatches = self.n_slots
        try:
            return super()._initialize_stage(*args, **kwargs)
        finally:
            self._n_microbatches = n

    def segment(self, n_steps, get_batch):
        """Yields after this rank's last backward of each optimizer-update subset (the caller runs the optimizer
        step); after the final yield, resuming completes the drain (last send) and ends.
        get_batch(i) -> (inputs, targets) of the i-th step of the segment, called in order."""
        stage, n, S = self._stage, self._n_microbatches, self._num_stages
        ns = self.n_slots
        M = n_steps * n
        update_n = n // UPDATES_PER_STEP
        assert n % UPDATES_PER_STEP == 0
        W = min(M, S - stage.stage_index)
        stage.has_backward = self._has_backward
        stage.clear_runtime_states()
        cache, losses, set_log = {}, {}, {}
        v0 = self.weights.version if self.weights is not None else 0

        def mb(m):
            k, j = divmod(m, n)
            if k not in cache:
                inputs, targets = get_batch(k)
                ids = {"tokens": inputs} if IDS_LOCAL else {}   # split like stage 0's inputs: microbatch j's rows
                if stage.is_first:
                    a, kw, t = (inputs,), {}, None
                elif stage.is_last:
                    a, kw, t = (), {"targets": targets, **ids}, targets
                else:
                    a, kw, t = (), ids, None
                cache[k] = self._get_microbatch_inputs(a, kw, t, None, None, None)
            a, kw, t = cache[k]
            return a[j], kw[j], (t[j] if t is not None else None)

        a0, kw0, t0 = mb(0)
        self._initialize_stage(a0, kw0, t0)

        # Every compute and communication operation uses m % ns. Batch splitting still uses n;
        # ns covers all in-flight work even when fewer than S microbatches form an outer step.
        def fwd(m):
            a, kw, t = mb(m)
            c = m % ns
            assert c not in getattr(stage, "fwd_cache", getattr(stage, "_forward_chunk_states", ())), f"chunk slot {c} still in flight at microbatch {m}"
            out = stage.forward_one_chunk(c, a, kw, save_forward_output=False)
            if stage.is_last:
                losses[m] = self._compute_loss(out, t)
            if self.weights is not None:
                set_log[m] = self.weights.active
                self.weights.inflight[set_log[m]] += 1
            if self.debug:   # staleness: weights older than the version step m//n is supposed to see
                self.total += 1
                self.stale += self.weights.version < v0 + m // update_n
            if self.replay and self.weights is not None:
                max_age = (S - 1 - stage.stage_index + INFLIGHT_EXTRA + update_n - 1) // update_n
                assert self.weights.version >= v0 + m // update_n - max_age, f"microbatch {m}: stale weight bound exceeded"
            for k in [k for k in cache if k < m // n]:
                del cache[k]

        def bwd(m):
            stage.backward_one_chunk(m % ns, loss=losses.pop(m) if stage.is_last else None, last_backward=False)
            if self.weights is not None:
                used = set_log.pop(m)
                self.weights.inflight[used] -= 1
                if self.debug:   # the backward must have hit the working set its own forward used
                    for i, qs in enumerate(self.weights.sets):
                        assert any(q.grad is not None for q in qs) == (i == used), f"microbatch {m}: grads on the wrong weight set"
                self.weights.flush_grads()

        if self.replay:
            yield from self._replay(replay_order(n, n_steps, stage.stage_index, S), n, ns, fwd, bwd)
            return

        send_work, fwd_sends, bwd_sends = [], [], []
        fwd_i = bwd_i = 0
        # ---- warmup (as torch)
        for _ in range(W):
            _wait_batch_p2p(_batch_p2p(stage.get_fwd_recv_ops(fwd_i % ns), desc="fwd_recv"))
            fwd(fwd_i)
            _wait_batch_p2p(send_work)
            fwd_sends = stage.get_fwd_send_ops(fwd_i % ns)
            if fwd_i != W - 1:
                send_work = _batch_p2p(fwd_sends, desc="fwd_send")
            fwd_i += 1
        # ---- 1B1F steady state, continuing across step boundaries
        last_sent = False
        while True:
            bwd_recvs = stage.get_bwd_recv_ops(bwd_i % ns)
            _wait_batch_p2p(_batch_p2p(fwd_sends + bwd_recvs, desc="fwd_send_bwd_recv"))
            bwd(bwd_i)
            bwd_sends = stage.get_bwd_send_ops(bwd_i % ns)
            bwd_i += 1
            early = []
            if bwd_i % update_n == 0:
                if bwd_i == M:            # segment's last backward: send first, the update is off the critical path
                    send_work = _batch_p2p(bwd_sends, desc="bwd_send")
                    last_sent = True
                elif EARLY_BWD_SEND:
                    early = _batch_p2p(bwd_sends, desc="bwd_send")
                    bwd_sends = []
                yield
            if fwd_i == M:
                break
            fwd_recvs = stage.get_fwd_recv_ops(fwd_i % ns)
            _wait_batch_p2p(_batch_p2p(bwd_sends + fwd_recvs, desc="bwd_send_fwd_recv"))
            if early:
                _wait_batch_p2p(early)
            fwd(fwd_i)
            fwd_sends = stage.get_fwd_send_ops(fwd_i % ns)
            fwd_i += 1
        if not last_sent:
            send_work = _batch_p2p(bwd_sends, desc="bwd_send")
        # ---- cooldown
        while bwd_i < M:
            _wait_batch_p2p(_batch_p2p(stage.get_bwd_recv_ops(bwd_i % ns), desc="bwd_recv"))
            bwd(bwd_i)
            _wait_batch_p2p(send_work)
            send_work = _batch_p2p(stage.get_bwd_send_ops(bwd_i % ns), desc="bwd_send")
            bwd_i += 1
            if bwd_i % update_n == 0:
                yield
        _wait_batch_p2p(send_work)

    def _replay(self, order, n, ns, fwd, bwd):
        """Run this rank's static op order (string over {F, B}; forwards and backwards each in microbatch order).
        Posting plan (== order_tool.plan_replay, verified deadlock-free there): before every op one batch = the
        previous op's send + this op's recv, waited; the op; its send ops are built (sent_at stamped) right after the
        compute. After a step's last backward the batch (its send + the next op's recv) is posted BEFORE the yield
        (optimizer step) and waited after it; after the segment's last op the final send is posted before the yield
        and waited when the generator is resumed (the drain)."""
        stage = self._stage
        update_n = n // UPDATES_PER_STEP
        cap = self._num_stages - stage.stage_index + INFLIGHT_EXTRA
        idx, fi, bi = [], 0, 0
        for c in order:
            idx.append(fi if c == "F" else bi)
            fi, bi = (fi + 1, bi) if c == "F" else (fi, bi + 1)

        def recv_ops(i):
            if i >= len(order):
                return []
            s = idx[i] % ns
            return stage.get_fwd_recv_ops(s) if order[i] == "F" else stage.get_bwd_recv_ops(s)

        posted, pending = None, []
        fi = bi = 0
        for i, c in enumerate(order):
            m = idx[i]
            if posted is None:
                posted = _batch_p2p(pending + recv_ops(i), desc="replay")
            _wait_batch_p2p(posted)
            posted, pending = None, []
            if c == "F":
                assert fi - bi < cap and m == fi, (fi, bi, cap, m)
                fwd(m)
                fi += 1
                pending = stage.get_fwd_send_ops(m % ns)
            else:
                assert bi < fi and m == bi, (fi, bi, m)
                bwd(m)
                bi += 1
                pending = stage.get_bwd_send_ops(m % ns)
                if bi % update_n == 0:   # every optimizer subset: all sends remain metered before the update
                    posted, pending = _batch_p2p(pending + recv_ops(i + 1), desc="replay_step_end"), []
                    yield
        assert not pending and fi == bi == len(order) // 2
        _wait_batch_p2p(posted or [])


# ---- REPLAY_ORDERS (generated by order_tool.py: xsim dynamic backward-priority policy, cap S - r + extra, PCIe calibration f16=5 ms, bytes/token fwd 37.1877 + bwd 25.1877 = 62.3755; per rank a string over {F, B}, zlib + base64 of '|'.join(8 strings); do not edit by hand) ----
REPLAY_ORDERS = {
    (8, 1, 10): (
        "eNrNjsENACAIxHa7B1M5vEZBDhY4IOHRlKRmPjDgXl4diVmlr38pSQt0ozlawoHfYEdOMpCMdAaQCCxGOCPIC2wGJpETiNm7"
        "ATpzV3Q="
    ),
    (8, 1, 25): (
        "eNrt0bkNwDAMQ9HdWHCqDB8kkGMdPZ2CFuDigd0n44HA++ezqATxrtKjLy06aUGWcuwsIilBtnLsLCJJQbJy7Cwi+YJU5dhZ"
        "RBJBulqOyRMEvj/dDbrXVZI="
    ),
    (8, 1, 50): (
        "eNrt2LENADEIQ9HdKJiK4SNFkAAr+MfSFc+0bs49n7nZ/fYgiKbUi7GPfY0gqrIGks28RhBdGQN5Tb9GEGVpA2nNv0YQbXkD"
        "GU1dI4i65EBWYwiC5EJi/+QihPwc2K+nvw=="
    ),
    (8, 1, 75): (
        "eNrt1LENgDAMBMDdXGQqhgdBguwsgJEuL6W4l9sfY74YEfefQwgh38t6R9mr/YIQQjrINlizrReEENJDymC9bb4ghJAukgYr"
        "taknhJA+sgartKsnhJBW8gzW1gYhhHSUa7BCROQfOQFlN/ns"
    ),
    (8, 1, 100): (
        "eNrt1TEKwCAQBMC/XeGrfHxCoqiHEtLPLVgMa72ltIsS8bxzCCGEkFX61WU/8i9CCCEkSxqQ1kgdQgghpOwXpKb9mDuEEELI"
        "VsaATI3RIYQQQg7SB2Rp9A4hhBBylHdAUiMIIYSQL7kHJERERP7nAmBcTCg="
    ),
    (8, 1, 125): (
        "eNrt1bENwCAMBMDdXDBVhk+UQDBMgKXzSy5O339r/aJFvD+HEEIIIUdLv2vZ871HCCGEkMNlHfTeWnuEEEIIOV7yoP+t3COE"
        "EEJIAZmDnlqzRwghhJASMgZ9aY0eIYQQQorIN+hbKwghhBBSS55BDxEREameG8oenlU="
    ),
}
# ---- END REPLAY_ORDERS ----


########################################
#     Horizon + EMA weight readout     #
########################################
TRAIN_STEPS = 2900

# EMA readout (39.9 s record's tail EMA; == proxy_train.py --ema --no-ema-a). Every rank keeps an fp32 average of its
# own MASTER parameters, avg <- beta avg + (1 - beta) theta, updated right after every optimizer step from step
# int(EMA_START_FRAC * train_steps) on (seeded with theta at the first update: no bias correction). Every validation
# after the first update evaluates theta_eval = EMA_BLEND * avg + (1 - EMA_BLEND) * theta (theta = the masters): in
# the editable validation body (clock stopped, pipeline drained) theta_eval is written into the weights the stage
# actually computes with (the working set WeightBuffers currently binds), the validation runs, then the exact
# pre-swap values are copied back -- masters, optimizer state, the idle working set and the training trajectory are
# untouched. The reported val_loss (and so the final TARGET line) is the EMA readout; the plain weights' loss is
# printed to the console only (EMA_RAW_VAL). Purely local: no communication, nothing crosses a stage boundary.
# Averaged: every parameter of the stage EXCEPT the MAPL projector A_p (the proxy's --no-ema-a):
#  * A_p is shared state: the receiver decodes with its own installed bf16 copy of the sender's A_p, and the sender
#    re-ships it only when its version counter changes. An averaged A_p swapped in at an unchanged version would be
#    encoded with but never received (a silent desync the version asserts cannot see; e.g. the second validation
#    pass ships no blob), and a blend of Stiefel points is not orthonormal anyway. So A_p keeps its current value on
#    both sides.
#  * The anchors E_small_p are local (stage p subtracts and adds back its OWN anchor), so averaging them is
#    consistent; likewise the blocks, norms, head and the CPLM pointer.
# Cost: one fp32 copy of the stage's parameters (+ a transient copy in their own dtypes during validation); one lerp
# over the stage's parameters per step in the last (1 - EMA_START_FRAC) of training.
EMA = False
EMA_BETA = 1 - 2 / 299  # rate 2/(K+1), K = 298 (the record's TAIL_EMA_WINDOW)
EMA_START_FRAC = 0.8    # first update after optimizer step int(EMA_START_FRAC * train_steps)
EMA_BLEND = 0.65        # theta_eval = EMA_BLEND * avg + (1 - EMA_BLEND) * theta
EMA_RAW_VAL = True      # diagnostics: also evaluate the plain weights once the EMA is live (console only, off the clock)
assert 0 <= EMA_BETA < 1 and 0 <= EMA_BLEND <= 1 and 0 <= EMA_START_FRAC <= 1

class WeightEMA:
    """fp32 EMA of a stage's MASTER parameters (all but its A_p) + exact swap-in/out of the readout. Create it BEFORE
    WeightBuffers binds working copies: it captures the (module, key) slots and their current tensors as masters.
    swap_in/swap_out act on whatever tensor each slot holds at that time (the bound working copy; the master itself
    without the continuous schedule)."""
    def __init__(self, stage_mod: nn.Module, beta: float, blend: float):
        self.slots = [(m, k) for m in stage_mod.modules() for k, p in m._parameters.items()
                      if p is not None and not (m is stage_mod and k == "A")]
        self.master = [m._parameters[k] for m, k in self.slots]
        self.beta, self.blend = beta, blend
        self.avg, self.backup, self.updates = None, None, 0

    @torch.no_grad()
    def update(self):
        """after an optimizer step: avg <- lerp(avg, master, 1 - beta) (fp32; seeded with the masters)"""
        if self.avg is None:
            self.avg = [p.detach().float().clone() for p in self.master]
        else:
            for a, p in zip(self.avg, self.master):
                a.lerp_(p.detach().float(), 1 - self.beta)
        self.updates += 1

    @torch.no_grad()
    def swap_in(self):
        """bound weights <- blend * avg + (1 - blend) * master (cast to the slot's dtype); keeps an exact backup"""
        assert self.avg is not None and self.backup is None
        live = [m._parameters[k] for m, k in self.slots]
        self.backup = [(q, q.detach().clone()) for q in live]
        for q, p, a in zip(live, self.master, self.avg):
            q.copy_(torch.lerp(p.detach().float(), a, self.blend))

    @torch.no_grad()
    def swap_out(self):
        """restore the exact pre-swap values"""
        for q, b in self.backup:
            q.copy_(b)
        self.backup = None

########################################
#              Optimizer               #
########################################

SOAP = bool(int(os.environ.get("SOAP", "1")))
SOAP_FREQ = int(os.environ.get("SOAP_FREQ", "4"))
SOAP_BETA2 = 0.90
SOAP_TRUST_GATE = True
NORM_CONTROL = bool(int(os.environ.get("NORM_CONTROL", "1")))
UW_FLOOR = 0.3825
ROW_FLOOR = True
RADIAL_BRAKE = 0.5
RADIUS_PIN = True
CWD = 0.025

T3_SOAP_EPS = 1e-8
T3_SOAP_DENOM_POWER = 0.50
T3_TRUST_FLOOR, T3_TRUST_CAP = 0.45, 0.85
T3_TRUST_FLOOR_END_FRAC, T3_TRUST_FADE_END_FRAC = 1375 / 2690, 1625 / 2690
T3_TRUST_MIN_AGREE, T3_TRUST_MIN_GRAD_ALIGN = 0.20, 0.00

def gram_frobenius_norm(G: Tensor, keepdim: bool = False, eps: float = 1e-10) -> Tensor:
    """T3 #44+ (gram_frobenius_norm_estimate): ||G G^T||_F^1/2 = (sum sigma^4)^1/4, the Schatten-4 norm (fp32)."""
    X = G.float()
    gram = X.mT @ X if X.size(-2) > X.size(-1) else X @ X.mT
    return gram.norm(dim=(-2, -1), keepdim=keepdim).sqrt().clamp_min(eps)

def t3_soap_init_state(p: Tensor, state: dict):
    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
    state["row_gg"] = torch.zeros(p.size(0), p.size(0), dtype=torch.float32, device=p.device)
    state["col_gg"] = torch.zeros(p.size(1), p.size(1), dtype=torch.float32, device=p.device)
    state["q_row"] = None
    state["q_col"] = None
    state["soap_step"] = 0

def t3_soap_eigenbasis(mat: Tensor) -> Tensor:
    """Eigenvectors of a symmetric PSD matrix, columns in DESCENDING eigenvalue order (T3 soap_eigenbasis)."""
    try:
        _, q = torch.linalg.eigh(mat + 1e-30 * torch.eye(mat.size(0), device=mat.device))
    except RuntimeError:
        _, q = torch.linalg.eigh(mat.double() + 1e-30 * torch.eye(mat.size(0), device=mat.device, dtype=torch.float64))
        q = q.float()
    return torch.flip(q, [1])

def t3_soap_basis_qr(row_gg, col_gg, q_row, q_col, exp_avg_sq):
    """One power-iteration refresh of both eigenbases (SOAP): re-sort the current basis by its Rayleigh quotients
    (permuting the second moment with it), then Q <- qr(GG Q).Q."""
    row_eig = torch.diag(q_row.T @ row_gg @ q_row)
    row_sort = torch.argsort(row_eig, descending=True)
    q_row = q_row[:, row_sort]
    exp_avg_sq = exp_avg_sq.index_select(0, row_sort)
    q_row, _ = torch.linalg.qr(row_gg @ q_row)
    col_eig = torch.diag(q_col.T @ col_gg @ q_col)
    col_sort = torch.argsort(col_eig, descending=True)
    q_col = q_col[:, col_sort]
    exp_avg_sq = exp_avg_sq.index_select(1, col_sort)
    q_col, _ = torch.linalg.qr(col_gg @ q_col)
    return q_row, q_col, exp_avg_sq

def t3_soap_precondition(update: Tensor, state: dict, beta2: float, eps: float = T3_SOAP_EPS) -> Tensor:
    """SOAP-Muon (T3 soap_precondition_momentum): rotate the Nesterov momentum U into the eigenbases,
    P = Qr^T U Qc;  V = beta2 V + (1-beta2) P^2 (no bias correction);  U' = Qr (P / max(V, eps^2)^1/2) Qc^T,
    rescaled to the Schatten-4 norm of U.  Identity until the first basis exists (the first optimiser step)."""
    if state["q_row"] is None:
        return update
    uf = update.float()
    q_row, q_col = state["q_row"], state["q_col"]
    projected = q_row.T @ uf @ q_col
    state["exp_avg_sq"].mul_(beta2).add_(projected.square(), alpha=1 - beta2)
    denom = state["exp_avg_sq"].clamp_min(eps * eps).pow(T3_SOAP_DENOM_POWER)
    precond = q_row @ (projected / denom) @ q_col.T
    precond.mul_(gram_frobenius_norm(uf, eps=eps) / gram_frobenius_norm(precond, eps=eps))
    return precond.to(update.dtype)

def t3_soap_update_preconditioner(grad: Tensor, state: dict, beta: float, freq: int):
    """After the step: Lr = lerp(Lr, G G^T, 1-beta), Lc = lerp(Lc, G^T G, 1-beta) from the RAW gradient; first call:
    exact eigenbases (eigh); afterwards one QR power-iteration refresh every `freq` calls."""
    g = grad.float()
    state["row_gg"].lerp_(g @ g.T, 1 - beta)
    state["col_gg"].lerp_(g.T @ g, 1 - beta)
    if state["q_row"] is None:
        state["q_row"] = t3_soap_eigenbasis(state["row_gg"])
        state["q_col"] = t3_soap_eigenbasis(state["col_gg"])
    elif state["soap_step"] > 0 and state["soap_step"] % freq == 0:
        state["q_row"], state["q_col"], state["exp_avg_sq"] = t3_soap_basis_qr(
            state["row_gg"], state["col_gg"], state["q_row"], state["q_col"], state["exp_avg_sq"])
    state["soap_step"] += 1

def t3_tensor_cosine(a: Tensor, b: Tensor, eps: float = 1e-8) -> Tensor:
    a_f, b_f = a.float(), b.float()
    return (a_f * b_f).sum() / (a_f.norm() * b_f.norm()).clamp_min(eps)

def t3_trust_gate(raw: Tensor, soap: Tensor, grad: Tensor, eps: float = 1e-8) -> Tensor:
    """T3 #16: trust the SOAP direction when it agrees with raw momentum and is at least as gradient-aligned."""
    raw_grad = t3_tensor_cosine(raw, grad, eps)
    soap_grad = t3_tensor_cosine(soap, grad, eps)
    soap_raw = t3_tensor_cosine(soap, raw, eps)
    agree_gate = ((soap_raw - T3_TRUST_MIN_AGREE) / (1 - T3_TRUST_MIN_AGREE)).clamp(0, 1)
    denom = (raw_grad - T3_TRUST_MIN_GRAD_ALIGN).clamp_min(eps)
    grad_gate = ((soap_grad - T3_TRUST_MIN_GRAD_ALIGN) / denom).clamp(0, 1)
    return (agree_gate * grad_gate).clamp(0, 1)

def t3_bounded_trust_gate(gate: Tensor, step: int, floor_end: int, fade_end: int) -> Tensor:
    """Early floor 0.45 (to floor_end, then a linear fade to 0 at fade_end) and cap 0.85 (until fade_end)."""
    if fade_end <= floor_end:
        floor = 0.0 if step >= fade_end else T3_TRUST_FLOOR
    elif step < floor_end:
        floor = T3_TRUST_FLOOR
    elif step >= fade_end:
        floor = 0.0
    else:
        floor = T3_TRUST_FLOOR * (fade_end - step) / (fade_end - floor_end)
    cap = T3_TRUST_CAP if step < fade_end else 1.0
    return gate.clamp(min=floor, max=cap)

def t3_norm_preserving_blend(raw: Tensor, soap: Tensor, gate: Tensor, eps: float = 1e-8) -> Tensor:
    blended = raw + (soap - raw) * gate.to(raw.dtype)
    ratio = gram_frobenius_norm(raw, eps=eps) / gram_frobenius_norm(blended, eps=eps)
    return (blended * ratio.to(blended.dtype)).to(raw.dtype)

def t3_scale_radial(update: Tensor, param: Tensor, outward_scale: float, eps: float = 1e-12) -> Tensor:
    """T3 #29 radial brake: u = c W + u_t (c = <u,W>/<W,W>); the step is -lr u, so c < 0 moves W outward: then the
    radial part is multiplied by outward_scale (0.5); inward radial movement and the tangential part are kept."""
    u = update.float()
    w = param.float()
    coeff = (u * w).sum() / (w * w).sum().clamp_min(eps)
    radial = coeff * w
    scale = torch.where(coeff < 0, u.new_tensor(outward_scale), u.new_tensor(1.0))
    return (u - radial + scale * radial).to(update.dtype)

def t3_uw_floor(update: Tensor, param: Tensor, target: float, per_row: bool) -> Tensor:
    """T3 #9 u/w floor: if ||u||_F < target ||W||_F lift u to target ||W||_F.  per_row (RowFloor, #46): every output
    row with ||u_i|| < target ||W_i|| is lifted to that target, other rows untouched (no Frobenius renorm)."""
    if per_row and param.ndim == 2:
        r_row = param.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        s_row = update.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        f_row = torch.clamp(target * r_row / s_row, min=1.0)
        return (update.float() * f_row).to(update.dtype)
    p_fro = param.float().norm().clamp_min(1e-8)
    u_fro = update.float().norm().clamp_min(1e-8)
    scale = torch.where(u_fro / p_fro < target, target * p_fro / u_fro, torch.ones_like(p_fro))
    return update * scale.to(update.dtype)

def t3_target_radius(param: Tensor, update: Tensor, lr: float, eps: float = 1e-8) -> Tensor:
    """T3 #29 radius pin target: the first-order radial change of W -> W - lr u, ||W|| - lr <u, W>/||W||."""
    w = param.float()
    before = w.norm().clamp_min(eps)
    return (before - lr * (update.float() * w).sum() / before).clamp_min(eps)

def t3_rescale_to_radius(param: Tensor, target: Tensor, eps: float = 1e-8):
    param.mul_((target / param.float().norm().clamp_min(eps)).to(param.dtype))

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

@torch.compile(dynamic=False)
def zeropower_via_newtonschulz5_compiled(G: Tensor) -> Tensor:
    return zeropower_via_newtonschulz5(G)

@torch.compile(dynamic=False)
def muon_update(grad, momentum, mu=0.95, nesterov=True, rescale=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    if rescale:
        update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

@torch.compile(dynamic=False)
def normuon_scale(update: Tensor, v: Tensor, beta2: float) -> Tensor:
    """NorMuon: per-output-neuron (row) second moment of the orthogonalised update,
    v <- lerp(v, mean_cols(O^2), 1-beta2) (no bias correction); O <- O / sqrt(v); then rescale so the
    Frobenius norm of the whole update equals that of the plain orthogonalised update."""
    u = update.float()
    n0 = u.norm()
    v.lerp_(u.square().mean(dim=-1, keepdim=True), 1 - beta2)
    out = u * v.clamp_min(1e-10).rsqrt()
    out = out * (n0 / out.norm().clamp_min(1e-10))
    return out.to(update.dtype)

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95, normuon_beta2=0.95,
                 soap=None, soap_freq=None, soap_beta2=None, soap_trust_gate=None,
                 norm_control=None, uw_floor=None, row_floor=None, radial_brake=None,
                 radius_pin=None, cwd=None, train_steps=None, attn_ids=None, attn_proj_ids=None):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.beta2 = normuon_beta2
        self.soap = SOAP if soap is None else bool(soap)
        self.soap_freq = SOAP_FREQ if soap_freq is None else int(soap_freq)
        self.soap_beta2 = SOAP_BETA2 if soap_beta2 is None else float(soap_beta2)
        self.soap_trust_gate = SOAP_TRUST_GATE if soap_trust_gate is None else bool(soap_trust_gate)
        self.norm_control = NORM_CONTROL if norm_control is None else bool(norm_control)
        self.uw_floor = UW_FLOOR if uw_floor is None else float(uw_floor)
        self.row_floor = ROW_FLOOR if row_floor is None else bool(row_floor)
        self.radial_brake = RADIAL_BRAKE if radial_brake is None else float(radial_brake)
        self.radius_pin = RADIUS_PIN if radius_pin is None else bool(radius_pin)
        self.cwd = CWD if cwd is None else float(cwd)
        self.train_steps = TRAIN_STEPS if train_steps is None else int(train_steps)
        self.cur_step = 0
        self.attn_ids = set() if attn_ids is None else set(attn_ids)
        self.attn_proj_ids = set() if attn_proj_ids is None else set(attn_proj_ids)

    @torch.no_grad()
    def step(self):
        if self.soap or self.norm_control:
            return self._step_t3()
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                    state["v"] = torch.zeros(p.size(-2), 1, device=p.device, dtype=torch.float32)
                # mu as a tensor: the momentum warmup must not retrigger compilation
                update = muon_update(p.grad, state["momentum"], mu=p.new_tensor(group["mu"]), rescale=False)
                update = normuon_scale(update, state["v"], self.beta2)
                update = update * max(1, p.size(-2) / p.size(-1))**0.5
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])

    @torch.no_grad()
    def _step_t3(self):
        """Track-3 Muon step (matches proxy_diag_t3.py Muon._step_t3): SOAP eigenbasis preconditioning + trust gate,
        Newton-Schulz polar step + NorMuon row scaling, and Track-3 norm control (RadialBrake + RowFloor + RadiusPin + CWD)."""
        step = self.cur_step
        floor_end = round(T3_TRUST_FLOOR_END_FRAC * self.train_steps)
        fade_end = round(T3_TRUST_FADE_END_FRAC * self.train_steps)
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                g = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                    state["v"] = torch.zeros(p.size(-2), 1, device=p.device, dtype=torch.float32)
                    if self.soap:
                        t3_soap_init_state(p, state)
                mu = p.new_tensor(group["mu"])
                m = state["momentum"]
                m.lerp_(g, 1 - mu)
                u = g.lerp(m, mu)
                if self.soap:
                    s = t3_soap_precondition(u, state, self.soap_beta2)
                    if self.soap_trust_gate and id(p) in self.attn_ids:
                        if id(p) in self.attn_proj_ids:
                            gate = t3_bounded_trust_gate(t3_trust_gate(u, s, g), step, floor_end, fade_end)
                        else:
                            gate = torch.ones((), dtype=torch.float32, device=p.device)
                        s = t3_norm_preserving_blend(u, s, gate)
                    u = s
                update = zeropower_via_newtonschulz5_compiled(u)
                update = normuon_scale(update, state["v"], self.beta2)
                update = update * max(1, p.size(-2) / p.size(-1))**0.5
                if self.norm_control:
                    if self.radial_brake != 1.0:
                        update = t3_scale_radial(update, p, self.radial_brake)
                    if self.uw_floor > 0:
                        update = t3_uw_floor(update, p, self.uw_floor, self.row_floor)
                    if self.radius_pin:
                        target = t3_target_radius(p, update, lr)
                    if self.cwd > 0:
                        cwd_mask = (update.float() * p.float() > 0).to(p.dtype)
                p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr)
                if self.norm_control:
                    if self.radius_pin:
                        t3_rescale_to_radius(p, target)
                    if self.cwd > 0:
                        p.mul_(1.0 - (lr * self.cwd) * cwd_mask)
                if self.soap:
                    t3_soap_update_preconditioner(g, state, self.soap_beta2, self.soap_freq)



# SPEL (MAPL paper, Algorithm 1 / eqs. 4-7): spectral steepest descent on the Stiefel manifold, per A_p [d, K]:
#   g_R = g - A sym(A^T g);  m = beta m + (1-beta) g_R;  d = PolarExpress(m);  A <- PolarExpress(A - lr d)
# All math in fp32 (eager: a few ms per step), no weight decay. The direction uses 5 Polar Express steps, the
# retraction 7 (paper) plus 2 steps of the converged quintic so that A^T A = I holds to ~1e-6.
POLAR_RAW = [  # Polar Express (Amsel et al. 2025), degree-5, l=1e-3
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]
SPEL_LR_MULT = float(os.environ.get("SPEL_LR_MULT", "0.0")) # alpha = SPEL_LR_MULT x Muon lr, same schedule
FREEZE_A = (SPEL_LR_MULT == 0.0) or bool(int(os.environ.get("FREEZE_A", "1")))
SPEL_BETA = 0.95
SPEL_DIR_ITERS, SPEL_RET_ITERS, SPEL_CLEAN_ITERS = 5, 7, 2

def polar_coeffs(iters: int):
    sf = 1.01   # safety factor on all but the last polynomial, as in the paper's code
    lst = [(a / sf, b / sf**3, c / sf**5) for (a, b, c) in POLAR_RAW[:-1]] + [POLAR_RAW[-1]]
    return lst[:iters] if iters <= len(lst) else lst + [lst[-1]] * (iters - len(lst))

def polar_orthogonalize(G: Tensor, coeffs) -> Tensor:
    X = G.float()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for a, b, c in coeffs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

def spel_tangent(A: Tensor, g: Tensor) -> Tensor:
    """paper eq. (4): g_R = g - A sym(A^T g)."""
    M = A.mT @ g
    return g - A @ ((M + M.mT) * 0.5)

class SPEL(torch.optim.Optimizer):
    def __init__(self, param_groups, beta=SPEL_BETA):
        super().__init__([dict(g) for g in param_groups], dict(lr=0.002))
        self.beta = beta
        self.dir_coeffs = polar_coeffs(SPEL_DIR_ITERS)
        self.ret_coeffs = polar_coeffs(SPEL_RET_ITERS) + [POLAR_RAW[-1]] * SPEL_CLEAN_ITERS

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
                A = p.float()
                gR = spel_tangent(A, p.grad.float())
                m = state["momentum"]
                m.mul_(self.beta).add_(gR, alpha=1 - self.beta)
                if group["lr"] == 0:          # lr 0: A must not move at all (also no re-polarisation)
                    continue
                d = polar_orthogonalize(m, self.dir_coeffs)
                p.copy_(polar_orthogonalize(A - group["lr"] * d, self.ret_coeffs))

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
MBS = 128  # fixed for source-matched loss and WAN runs; four microbatches per outer step
mbs = MBS
n_microbatches = batch_size // 1024 // mbs
assert n_microbatches * mbs * 1024 == batch_size and n_microbatches >= 4
assert n_microbatches >= 8 or INFLIGHT_EXTRA == 0, "N4 has no tested extra-inflight replay table"
assert n_microbatches % UPDATES_PER_STEP == 0
update_microbatches = n_microbatches // UPDATES_PER_STEP
assert UPDATES_PER_STEP == 1 or not EMA, "multi-update candidate excludes unresolved EMA readout"
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

torch.manual_seed(1337 + rank)
model = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(model.blocks) == sum(STAGE_BLOCKS) and len(STAGE_BLOCKS) == world_size, "STAGE_BLOCKS layers across ranks"
assert world_size == NUM_STAGES and PARAM_CAP == BASELINE_PARAMS
assert num_params == mapl_param_count(STAGE_FFN), (num_params, mapl_param_count(STAGE_FFN))
print0(f"MAPL boundary: K={K} anchor_rank={ANCHOR_RANK} anchor_frozen_rank={ANCHOR_FROZEN_RANK}"
       f" stage_blocks={STAGE_BLOCKS} loops={LOOPS} ffn={FFN_HIDDEN}"
       f" wire fwd {WIRE_BITS}b / bwd {BACKWARD_BITS}b; A_p blob {BLOB_BYTES} B per direction per step", console=True)
print0(f"CPLM: {CPLM} dim={CPLM_DIM} params={cplm_param_count():,} copy_id={CPLM_COPY_ID} eot_id={CPLM_EOT_ID}"
       f" lr={CPLM_LR} | SOAP={SOAP} freq={SOAP_FREQ} NORM_CONTROL={NORM_CONTROL}"
       f" | EMA readout: {EMA} beta={EMA_BETA:.6f} start_frac={EMA_START_FRAC} blend={EMA_BLEND}"
       f" (A_p not averaged) | train_steps={TRAIN_STEPS}", console=True)
if CODEC == 'entropy':
    print0(f"wire codec: entropy (constant rate) fwd m{FWD_DENSE_BITS}+{FWD_ESCAPES}esc = {ec_row_bytes(False)} B/row"
           f" (+2 B id), bwd m{BWD_DENSE_BITS}+{BWD_ESCAPES}esc = {ec_row_bytes(True)} B/row; expected meter"
           f" bytes_per_token {wire_bytes_per_token(mbs * 1024, batch_size):.4f}", console=True)
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
stage_mod.compile(dynamic=False)
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
wire_bytes = wire_capacity(mbs * 1024)   # header + rows x (larger leg + id) + one A_p / dL/dA_p blob
assert wire_bytes % 2 == 0
payload_example = torch.zeros(wire_bytes // 2, device=device, dtype=torch.bfloat16,
                              requires_grad=True)
count_example = torch.zeros(1, device=device, dtype=torch.float64, requires_grad=True)
stage_in = ((torch.zeros(mbs, 1024, device=device, dtype=torch.int32),) if rank == 0
            else (payload_example, count_example))
stage_out = (torch.zeros((), device=device, requires_grad=True) if rank == world_size - 1
             else (payload_example, count_example))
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
schedule = (ContinuousSchedule1F1B if CONTINUOUS else Schedule1F1B)(
    stage, n_microbatches=n_microbatches, loss_fn=lambda out, tgt: out, scale_grads=False)
eval_stage = (PipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
              if ZERO_DRAIN_VAL else None)
eval_schedule = (Schedule1F1B(eval_stage, n_microbatches=n_microbatches, loss_fn=lambda out, tgt: out, scale_grads=False)
                 if ZERO_DRAIN_VAL else None)
assert CONTINUOUS or INFLIGHT_EXTRA == 0, "INFLIGHT_EXTRA needs the continuous schedule"
if CONTINUOUS:
    schedule.replay = INFLIGHT_EXTRA > 0 or REPLAY_STRICT
if IDS_LOCAL or SCALE_BITS != 16 or INFLIGHT_EXTRA or REPLAY_STRICT:
    print0(f"campaign-7 options: IDS_LOCAL={IDS_LOCAL} (ids check {IDS_CHECK}) SCALE_BITS={SCALE_BITS}"
           f" (log steps {SCALE_LOG_STEPS}) INFLIGHT_EXTRA={INFLIGHT_EXTRA} replay={getattr(schedule, 'replay', False)}"
           f"{' (strict order)' if REPLAY_STRICT else ''}; expected meter bytes_per_token"
           f" {wire_bytes_per_token(mbs * 1024, batch_size):.4f}", console=True)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = TRAIN_STEPS

    mapl.reset()   # fresh A_p versions / accumulators for this trial
    if FREEZE_A and not stage_mod.is_first:
        k_in = BOUNDARY_KS[rank - 1]
        mapl.rx_A = random_stiefel(MODEL_DIM, k_in, rank - 1).to(device=device, dtype=torch.bfloat16)
        mapl.rx_ver = 0

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name == "A":
            w.copy_(random_stiefel(MODEL_DIM, w.size(1), rank))   # common initial subspace; each boundary owns and trains its own A_p
        elif name == "anchor.weight":
            w.normal_()  # E_small ~ N(0,1) like c4's embedding
        elif name == "anchor.context_weight":
            w.zero_()
        elif name == "anchor.M":
            w.copy_(init_frozen_anchor_m(MODEL_DIM, w.size(0), ANCHOR_RANK, rank))
        elif name == "cplm.qk":       # PR #379: uniform(+-sqrt(3) d^-1/2), i.e. std d^-1/2
            bound = 3 ** 0.5 * MODEL_DIM ** -0.5
            w.uniform_(-bound, bound)
        elif name == "cplm.k_sink":   # PR #379: randn * cdim^-1/2
            w.normal_(std=CPLM_DIM ** -0.5)
        elif name == "cplm.q_gain":
            w.fill_(1.0)
        elif name.endswith(("xsa_alpha", "ve_gate", "vgate_w")) or name.startswith("reinject_gates."):
            w.zero_()
        elif name.endswith("vgate_b"):
            w.fill_(4.0)
        elif name.endswith("ve_proj"):
            b_idx = int(name.split(".")[1])
            gen = torch.Generator().manual_seed(9700 + rank * 32 + b_idx)
            w.copy_(torch.randn(w.shape, generator=gen) * (0.01 / (w.size(1) ** 0.5)))
        elif name.endswith("weight"):
            if "proj" in name:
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
    if hasattr(stage_mod.anchor, "weight"):
        # anchors: stage 0's is the input embedding (embedding lr); the other stages' anchors use the same lr
        adamw_groups.append(dict(params=[stage_mod.anchor.weight], lr=0.525 if stage_mod.is_first else 0.525))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.003))
    cplm_mod = stage_mod.cplm if (CPLM and stage_mod.is_last) else None
    cplm_params = [] if cplm_mod is None else list(cplm_mod.parameters())   # MASTERS (WeightBuffers not yet bound)
    cplm_ids = {id(p) for p in cplm_params}
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2 and id(p) not in cplm_ids],
                             lr=0.01125))
    if cplm_mod is not None:   # PR #379: Adam lr 0.008, betas (0.9, 0.99); no weight decay on the sink key / query gain
        adamw_groups.append(dict(params=[cplm_mod.qk], lr=CPLM_LR, betas=(0.9, 0.99)))
        adamw_groups.append(dict(params=[cplm_mod.k_sink, cplm_mod.q_gain], lr=CPLM_LR, betas=(0.9, 0.99),
                                 weight_decay=0.0))
    use_fused = next(stage_mod.parameters()).is_cuda
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=use_fused)
    muon_params = [p for blk in stage_mod.blocks for p in blk.parameters() if p.ndim >= 2]
    if isinstance(stage_mod.anchor, FrozenAnchor):
        muon_params.append(stage_mod.anchor.M)
    attn = [blk.attn for blk in stage_mod.blocks]
    optimizer2 = Muon(muon_params, lr=0.02, weight_decay=0.0 if NORM_CONTROL else 0.05,
                      train_steps=train_steps,
                      attn_ids={id(getattr(a, n).weight) for a in attn for n in ("q", "k", "v", "proj")},
                      attn_proj_ids={id(a.proj.weight) for a in attn})
    optimizers = [optimizer1, optimizer2]
    a_master = None   # this rank's MASTER A_p (bound to the module until WeightBuffers swaps in working copies)
    if not stage_mod.is_last:   # SPEL on the Stiefel projector: alpha = SPEL_LR_MULT x Muon lr, same schedule
        a_master = stage_mod.A
        optimizers.append(SPEL([dict(params=[a_master], lr=SPEL_LR_MULT * 0.02)], SPEL_BETA))
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    if UPDATES_PER_STEP > 1 and SUBSTEP_HALFLIFE != "none":
        # beta^(1/K) preserves the decay horizon in tokens, including CPLM's own Adam betas.
        for group in optimizer1.param_groups:
            b1, b2 = group["betas"]
            group["betas"] = (b1 ** (1 / UPDATES_PER_STEP) if SUBSTEP_HALFLIFE == "all" else b1,
                              b2 ** (1 / UPDATES_PER_STEP))
        optimizer2.beta2 **= 1 / UPDATES_PER_STEP
        if SUBSTEP_HALFLIFE == "all":
            for opt in optimizers:
                if isinstance(opt, SPEL):
                    opt.beta **= 1 / UPDATES_PER_STEP
    # EMA readout: captures the MASTER params (all but A_p) before WeightBuffers binds the working copies
    ema = WeightEMA(stage_mod, EMA_BETA, EMA_BLEND) if EMA else None
    ema_start = int(EMA_START_FRAC * train_steps)
    if CONTINUOUS:   # from here on the stage computes with working copies of the (master) parameters
        # The ring covers the in-flight cap at this inner-update frequency.
        n_buffers = max(2, (world_size - 1 - rank + INFLIGHT_EXTRA + update_microbatches - 1) // update_microbatches + 1)
        wbuf = schedule.weights = WeightBuffers(stage_mod, n_buffers=n_buffers)
        schedule.debug = CONT_DEBUG
        assert all(any(p is q for q in wbuf.master) for p in cplm_params)   # the pointer is versioned too
        if ema is not None:   # same masters; WeightBuffers versions every EMA slot (and A_p, which is not averaged)
            assert ema.slots == [s for s in wbuf.slots if s != (stage_mod, "A")]
            assert all(p is q for p, q in zip(ema.master, (q for s, q in zip(wbuf.slots, wbuf.master)
                                                         if s != (stage_mod, "A"))))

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
        optimizer2.cur_step = step
        for group in optimizer2.param_groups:  # Muon momentum warmup
            group["mu"] = 0.85 + 0.12 * min(step / 500, 1.0)
            if UPDATES_PER_STEP > 1 and SUBSTEP_HALFLIFE == "all":
                group["mu"] **= 1 / UPDATES_PER_STEP
        if SUBSTEP_LR_SCALE != 1:
            for opt in optimizers:
                for group in opt.param_groups:
                    group["lr"] *= SUBSTEP_LR_SCALE

    # mirror of the validation cadence in the frozen loop below: a continuous segment must end
    # (pipeline fully drained) right before every validation step
    def is_val_step(s):
        return s == train_steps or s % (10 if WAN_MODE == "on" else (125 if s / train_steps < 0.9 else 25)) == 0

    def segment_end(step):
        if DRAIN_EVERY_STEP:
            return step + 1
        if ZERO_DRAIN_VAL:
            return train_steps
        s = step + 1
        while not is_val_step(s):
            s += 1
        return s

    def mapl_add_receiver_grad():
        """add the receiver's decode-path dL/dA (it arrived with its last backward message of this step, i.e.
        before this rank's own last backward) to this rank's encode-path gradient of the master A_p"""
        if a_master is None or FREEZE_A:
            return
        g_rx = mapl.take_grad_in()
        if a_master.grad is None:
            a_master.grad = g_rx
        else:
            a_master.grad.add_(g_rx)

    def mapl_check_log(s):
        """debug (MAPL_CHECK_DIR): orthonormality of this rank's master A_p and the version counters"""
        if a_master is None:
            return
        with torch.no_grad():
            err = float((a_master.T @ a_master - torch.eye(K, device=device)).abs().max())
        print(f"[mapl rank {rank}] step {s}: max|A^T A - I| = {err:.2e}  tx_ver={mapl.tx_ver} shipped={mapl.tx_shipped}"
              f"  rx_ver={mapl.rx_ver} step_ctr={mapl.step}", flush=True)

    def mapl_dump_check(s):
        """debug (MAPL_CHECK_DIR): after a validation pass (pipeline drained, every receiver holds its sender's
        newest A_p): dump this rank's A_p (as shipped: bf16) and its installed incoming copy for an offline compare"""
        os.makedirs(MAPL_CHECK_DIR, exist_ok=True)
        torch.save(dict(step=s, ctr=mapl.step, rx_ver=mapl.rx_ver,
                        tx=None if a_master is None else a_master.detach().to(torch.bfloat16).cpu(),
                        rx=None if mapl.rx_A is None else mapl.rx_A.cpu()),
                   f"{MAPL_CHECK_DIR}/step{s}_rank{rank}.pt")

    def run_validation():
        """one pass over the validation tokens with the weights currently bound (the base validation body);
        -> the summed loss on the last rank, zeros elsewhere"""
        total = torch.zeros((), device=device)
        val_sched = eval_schedule if (ZERO_DRAIN_VAL and eval_schedule is not None) else schedule
        pause_in_place = ZERO_DRAIN_VAL and CONTINUOUS and (seg_gen is not None)
        if pause_in_place:
            t_pause0 = time.time()
            saved_active = wbuf.active
            wbuf.restore()
            saved_mapl = (mapl.step, mapl.tx_A, mapl.tx_ver, mapl.tx_shipped, mapl.rx_A, mapl.rx_ver, mapl.n_bwd)
            if not FREEZE_A:
                mapl.tx_shipped = -1
        try:
            with torch.no_grad():
                assert val_tokens % batch_size == 0
                for i in range(val_tokens // batch_size):
                    sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                    ids = {"tokens": val_inputs[sl]} if IDS_LOCAL else {}   # split by eval exactly like stage 0's inputs
                    if stage_mod.is_first:
                        val_sched.eval(val_inputs[sl])
                    elif stage_mod.is_last:
                        losses = []  # filled with the per-microbatch losses
                        val_sched.eval(target=val_targets[sl], losses=losses,
                                       targets=val_targets[sl], return_outputs=False, **ids)
                        total += sum(l.float() for l in losses)
                    else:
                        val_sched.eval(**ids)
        finally:
            if pause_in_place:
                wbuf._bind(saved_active)
                mapl.step, mapl.tx_A, mapl.tx_ver, mapl.tx_shipped, mapl.rx_A, mapl.rx_ver, mapl.n_bwd = saved_mapl
                dt_pause = max(0.0, time.time() - t_pause0)
                if stage.arrives_at > 0.0:
                    stage.arrives_at += dt_pause
                for ts_buf in stage.sent_at.values():
                    ts_buf.add_(dt_pause)
        return total

    class BatchFeed:
        """the training section still consumes exactly one next(train_loader) per step, in order; rank 0
        (inputs) and the last rank (targets) need step k+1's batch before iteration k+1 starts"""
        def __init__(self, loader):
            self.loader, self.count, self.batches = loader, 0, {}
        def get(self, k):
            while self.count <= k:
                self.batches[self.count] = next(self.loader)
                self.count += 1
            for old in [i for i in self.batches if i < k]:
                del self.batches[old]
            return self.batches[k]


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
    feed = BatchFeed(train_loader)
    seg_gen, seg_first, seg_end = None, 0, 0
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
            if ema is not None and ema.avg is not None:
                # EMA readout (clock stopped, pipeline drained): evaluate blend*avg + (1-blend)*master in the bound
                # working weights, then restore them exactly. A_p is not swapped (see WeightEMA).
                assert seg_gen is None and (not CONTINUOUS or not any(wbuf.inflight)), "EMA swap needs a drained pipe"
                if EMA_RAW_VAL:   # diagnostics: the plain weights' loss (console only)
                    raw_loss = run_validation() / val_tokens
                    dist.broadcast(raw_loss, src=world_size - 1)
                    print0(f"ema-off val loss at step {step}: {raw_loss.item():.5f} (the val_loss below is the EMA"
                           f" readout: {ema.updates} updates, blend {EMA_BLEND})", console=True, log=False)
                ema.swap_in()
                try:
                    val_loss = run_validation()
                finally:
                    ema.swap_out()
            else:
                val_loss = run_validation()
            if MAPL_CHECK_DIR:
                mapl_dump_check(step)
            if CODEC_STATS:
                codec_stats_report(step)
            if IDS_CHECK and rank > 0:
                print(f"[ids-check rank {rank} step {step}] local ids == shipped ids for {_ids_check['train']} training"
                      f" and {_ids_check['val']} validation microbatches", flush=True)
            if not (ZERO_DRAIN_VAL and CONTINUOUS and seg_gen is not None) and not FREEZE_A:
                mapl.tx_shipped = -1   # validation ran off the clock: re-ship A_p on the first training message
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
        if CONTINUOUS:
            if seg_gen is None:   # (re)fill the pipeline: a segment runs up to the next validation step
                seg_first, seg_end = step, segment_end(step)
                seg_gen = schedule.segment(seg_end - seg_first, lambda i: feed.get(seg_first + i))
            for inner_update in range(UPDATES_PER_STEP):
                next(seg_gen)         # runs this rank's ops up to and including the last backward of this disjoint subset
                if step == 0 and inner_update == 0:
                    for name, p in zip((n_ for m_, n_ in wbuf.slots), wbuf.master):
                        assert p.grad is not None, name
                # set optimization hyperparameters and take a step (masters), then refresh the working weights;
                # forwards already issued for the next step keep the old working set
                mapl_add_receiver_grad()
                set_hparams(step)
                for opt in optimizers:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                if ema is not None and step >= ema_start and inner_update == UPDATES_PER_STEP - 1:
                    ema.update()      # fp32 average of the masters after this step's update
                wbuf.refresh()
                mapl.step += 1   # A_p version: the working set just activated holds the A_p of this version
                assert mapl.step == wbuf.version, (mapl.step, wbuf.version)
            if MAPL_CHECK_DIR and (step + 1) % MAPL_CHECK_EVERY == 0:
                mapl_check_log(step + 1)
            if step + 1 == seg_end:   # finish the drain (last backward send) before validation
                assert next(seg_gen, None) is None
                seg_gen = None
                if CONT_DEBUG:
                    print(f"[rank {rank}] step {step + 1}: stale-forward microbatches {schedule.stale}/{schedule.total}"
                          f" ({schedule.stale / schedule.total:.3f}), weight version {wbuf.version}", flush=True)
        else:
            inputs, targets = feed.get(step)
            ids = {"tokens": inputs} if IDS_LOCAL else {}
            if stage_mod.is_first:
                schedule.step(inputs)
            elif stage_mod.is_last:
                # targets= is microbatched by the schedule into GPTStage.forward
                schedule.step(target=targets, targets=targets, return_outputs=False, **ids)
            else:
                schedule.step(**ids)
            if step == 0:
                for name, p in stage_mod.named_parameters():
                    assert p.grad is not None, name
            # set optimization hyperparameters and take a step
            mapl_add_receiver_grad()
            set_hparams(step)
            for opt in optimizers:
                opt.step()
            if ema is not None and step >= ema_start:
                ema.update()
            stage_mod.zero_grad(set_to_none=True)
            mapl.step += 1
            if MAPL_CHECK_DIR and (step + 1) % MAPL_CHECK_EVERY == 0:
                mapl_check_log(step + 1)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

    if CONTINUOUS:
        wbuf.restore()

dist.destroy_process_group()
