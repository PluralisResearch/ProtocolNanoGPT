"""
train_gpt.py -- Protocol NanoGPT entry

Descends from the official baseline (itself from modded-nanogpt's train_gpt_simple.py).
What is different from the baseline:

  1. Boundary codec (learned low-rank bottleneck around a fixed token anchor).
     At every stage boundary the residual stream x is sent as k coordinates:
         z = (x - A[tok]) @ E_p        (E_p: learned d x k, on the sending stage)
         x^ = z @ D_p + A[tok]         (D_p: learned k x d, on the receiving stage)
     A is a fixed seed-derived random embedding (a buffer, not a parameter), rebuilt on
     every stage from the token ids that ride along in the message.
  2. Transport coding in pack/unpack: a fixed random rotation, then per-token RMS scaling
     and a Lloyd-Max (Gaussian-optimal) scalar quantizer on the forward leg; per-token
     absmax scaling and unbiased stochastic rounding on the gradient leg. Bits are packed
     densely and the meter bills only the used bytes.
  3. Asynchronous ("no-flush") 1F1B pipeline. The pipe stays full across optimizer steps
     and only drains before validation. Each stage steps its optimizer as soon as it has
     all M microbatch gradients of a step. Weight stashing keeps gradients consistent: a
     stage's forward saves only its input and the weight version; backward recomputes with
     that exact version.
  4. Few, large microbatches (each message costs 50 ms of serialized latency) with a fused,
     chunked LM-head + cross-entropy so the last stage never materializes all logits.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import math
from pathlib import Path
from collections import defaultdict

import torch
from torch import Tensor, nn
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
import torch._dynamo
torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)   # 8 stages x shapes (twin)
if hasattr(torch._dynamo.config, 'recompile_limit'):
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
_flex_attention_c = None
def flex_attn(q, k, v, block_mask, scale=None):
    """flex attention as a standalone compiled kernel (eager flex would materialize S x S scores)"""
    global _flex_attention_c
    if _flex_attention_c is None:
        _flex_attention_c = torch.compile(flex_attention, dynamic=False)
    return _flex_attention_c(q, k, v, block_mask=block_mask, scale=scale)
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.distributed.pipelining.schedules import PipelineScheduleSingle, _batch_p2p, _wait_batch_p2p
PROF = int(os.environ.get("PROF", 0))   # 1: per-rank time breakdown (CUDA-synchronized; slows the run a little), printed every 10 steps
_PROF = {}
def _prof_add(k, t0):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    _PROF[k] = _PROF.get(k, 0.0) + (time.perf_counter() - t0)
def _prof_t0():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()
if PROF:
    _wait_raw = _wait_batch_p2p
    def _wait_batch_p2p(work):
        t0 = _prof_t0()
        _wait_raw(work)
        _prof_add("wait", t0)


########################################
#                Config                #
########################################
# Every knob reads an env override so sweeps need no edits; the resolved values are
# printed into the log. The defaults are the submitted configuration.

def _env(name, default, cast=int):
    return cast(os.environ.get(name, default))

VOCAB_SIZE   = 50304
NUM_LAYERS   = 8
MODEL_DIM    = int(os.environ.get("MODEL_DIM", "768"))   # residual width (24x640 shape: MODEL_DIM=640 HEAD_DIM=64 BPS=3)
HEAD_DIM     = int(os.environ.get("HEAD_DIM", "128"))      # attention head size
BPS          = int(os.environ.get("BPS", 1))             # distinct transformer blocks per pipeline stage
BPS_LIST     = [int(v) for v in os.environ.get("BPS_LIST", "1:1:1:1:1:4:4:4").split(":") if v]   # per-stage block counts (overrides BPS)
def stage_blocks(s):   # block index range of stage s
    if BPS_LIST:
        a = sum(BPS_LIST[:s]); return range(a, a + BPS_LIST[s])
    return range(s * BPS, (s + 1) * BPS)
N_BLOCKS = lambda num_layers: sum(BPS_LIST) if BPS_LIST else num_layers * BPS
BLOCK_STAGE = lambda i, num_layers: next(s for s in range(num_layers) if i in stage_blocks(s))
CODEC_K      = _env("CODEC_K", 88)          # boundary rank (coordinates per token)
FWD_BITS     = _env("FWD_BITS", 4)          # bits per coordinate, activations
BWD_BITS     = _env("BWD_BITS", 3)          # bits per coordinate, gradients (stochastic)
BWD_BITS_W   = {int(k): int(v) for k, v in (kv.split("=") for kv in os.environ.get("BWD_BITS_W", "").split(",") if kv)}
                                            # per link width: gradient bits for links of that width, e.g. "112=2"
FWD_BITS_W   = {int(k): int(v) for k, v in (kv.split("=") for kv in os.environ.get("FWD_BITS_W", "").split(",") if kv)}
                                            # per link width: activation bits (diagnostics, e.g. "1024=8")
BWD_EDEN_W   = {int(v) for v in os.environ.get("BWD_EDEN_W", "88").split(":") if v}
                                            # link widths whose gradients use 2-bit EDEN (fresh seeded rotation per message, BF16 scale)
_EDEN_LEVELS = (-1.51042, -0.45278, 0.45278, 1.51042)
BWD_EDEN1_W  = {int(v) for v in os.environ.get("BWD_EDEN1_W", "").split(":") if v}
                                            # link widths whose gradients use 1-bit EDEN (sign after a seeded rotation)
_EDEN1_LEVELS = (-0.79788, 0.79788)
def _eden_bits(k: int) -> int:
    return 1 if k in BWD_EDEN1_W else 2
def _eden_levels(k: int):
    return _EDEN1_LEVELS if k in BWD_EDEN1_W else _EDEN_LEVELS
LINK_FWD_BITS = [int(v) for v in os.environ.get("LINK_FWD_BITS", "").split(":") if v]
                                            # per link index (sender stage): activation bits, e.g. "4:4:4:4:4:3:4"; overrides FWD_BITS_W
def _fwd_bits(k: int, link: int = None) -> int:
    if LINK_FWD_BITS and link is not None:
        return LINK_FWD_BITS[link]
    return FWD_BITS_W.get(k, FWD_BITS)
def _eden_rot(seed: int, k: int, device):
    """Haar rotation from a transmitted seed: CPU float64 Gaussian QR with a fixed diagonal-sign convention."""
    gen = torch.Generator().manual_seed(int(seed))
    q, r = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r)).clamp_min(0).mul(2).sub(1)[None, :]).float().to(device)
FWD_ECSQ     = _env("FWD_ECSQ", 0.0, float) # >0: forward = uniform quantizer with this step (in units of the token's RMS), symbols meant to be
                                            # entropy-coded (twin: sent as int8 bytes; the real wire byte count is the symbol entropy)
FWD_LM       = _env("FWD_LM", 3)            # 2|3|4: forward = fixed-rate Gaussian Lloyd-Max levels on RMS-normalized rotated coords
_LM_POS      = {2: (0.4528, 1.5104), 3: (0.2451, 0.7560, 1.3440, 2.1520),
                4: (0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326)}
AUX_STAGES   = [int(v) for v in os.environ.get("AUX_STAGES", "").split(":") if v]   # AUX only on these stages (empty = all)
def _bwd_bits(k: int) -> int:
    return BWD_BITS_W.get(k, BWD_BITS)
FWD_QUANT    = os.environ.get("FWD_QUANT", "absmax")  # "absmax": uniform grid spanning each token's max (never clips)
                                                      # "lm": Lloyd-Max on RMS-normalized coords (clips past ~2.7 sigma)
N_MICRO      = _env("N_MICRO", 4)           # microbatches per step (each costs 2 x 50 ms per wire)
LINK_K       = [int(v) for v in os.environ.get("LINK_K", "88:88:88:88:88:88:88").replace(",", ":").split(":") if v]   # graded widths, one per
                                            # boundary (sender 0..6), e.g. 4:4:8:12:20:28:36; CODEC_K must equal max(LINK_K)
CTXA         = _env("CTXA", 0)              # E1: rank of a per-stage CONTEXT-keyed anchor table (hashed bigram + trigram keys,
                                            #     2 hash heads each), lifted by a fixed random factor; added on entry, subtracted
                                            #     before the wire like the token table. 0 = off. Table rank auto-fit keeps params fixed
VE_LAYERS    = [int(v) for v in os.environ.get("VE_LAYERS", "5:6:7:14:15:16").split(":") if v]   # Jan-2025 value embeddings: global block ids
EMBED_FULL   = _env("EMBED_FULL", 0)        # 1: stage 0 also learns a full-width input embedding (record: lr 0.6, N(0,1), rms-normed)
EMBED_LR     = _env("EMBED_LR", 0.6, float)
VE_LR        = _env("VE_LR", 0.6, float)    # value-embedding table LR (0 = ANCHOR_LR)
VE_STD       = _env("VE_STD", 3.46, float)   # value-embedding table init std (0 = zeros; record-like: sqrt(d / r))
WIN_STEPS    = _env("WIN_STEPS", 1395)         # window reaches WIN_MAX at this step (0 = at the end of training)
LR_FLOOR     = _env("LR_FLOOR", 0.1, float)  # final LR as a fraction of peak (record: 0.1)
ANCHOR_RANKS = [int(v) for v in os.environ.get("ANCHOR_RANKS", "128:16:16:16:16:48:48").split(":") if v]   # per-stage token-table ranks
                                            # (stages 0..6 with TIE_HEAD); empty = one auto-fit rank for all
KEEP_GRAPH   = _env("KEEP_GRAPH", 1)       # 1: weight stashing without recompute: forward on a per-version weight copy, keep its graph
KEEP_GRAPH_SKIP = [int(v) for v in os.environ.get("KEEP_GRAPH_SKIP", "").split(":") if v]   # stage indices that keep recomputing (memory)
UNET_LOCAL   = _env("UNET_LOCAL", 0)       # 1: U-net skips between the blocks of one stage (block i -> block n-1-i), learned weights (record: init 1)
BACKOUT      = _env("BACKOUT", 0)          # 1: last stage subtracts a learned share of its entry residual before the final norm (record "backout")
X0MIX        = _env("X0MIX", 1)            # 1: every block mixes in this stage's local token embedding x0 (record: x = l0*x + l1*x0)
VE_RANK      = _env("VE_RANK", 112)          #    each such block owns a V x r token table, lifted by a fixed r x d factor
SOFTCAP_SIG  = _env("SOFTCAP_SIG", 1)       # 1: logits = 30 * sigmoid(z / 7.5) (Jan-2025 record) instead of c*z/sqrt(z^2+c^2)
SOFTCAP      = _env("SOFTCAP", 15.0, float)  # logit cap c: c*z/sqrt(z^2+c^2) (public speedrun recipe: 30)
DOCWIN       = _env("DOCWIN", 1)            # 1: flex attention, causal + same-document + sliding window that grows
WIN_MIN      = _env("WIN_MIN", 128)          #    linearly from WIN_MIN to WIN_MAX tokens over training (public recipe)
WIN_MAX      = _env("WIN_MAX", 1792)
ATTN_SCALE   = _env("ATTN_SCALE", 0.12, float)   # 0 = 1/sqrt(head_dim)
ADAM_HEAD_LR = _env("ADAM_HEAD_LR", 0.008, float)  # non-T3 optimizer: head / scalar LRs, weight decays
ADAM_SCAL_LR = _env("ADAM_SCAL_LR", 0.04, float)
ADAM_WD      = _env("ADAM_WD", 0, float)
MUON_WD      = _env("MUON_WD", 0, float)
HS_LR_MULT   = _env("HS_LR_MULT", 1.0, float)   # E2: multiplier on the AdamW LR of the head and of all scalar/1-D params
TOKSHIFT     = _env("TOKSHIFT", 2)          # n: every stage also adds its own token table looked up at the n previous tokens
                                            # (gated per dimension, gate starts at 0): local context costs zero bytes
INDUCT       = _env("INDUCT", 2)            # 1: each stage adds its table at the local copying candidate (the token that followed
                                            # the last earlier occurrence of the current token); 2: also the bigram candidate. 0 bytes
NGH          = [int(v) for v in os.environ.get("NGH", "3:5:8").replace(",", ":").split(":") if v]   # n-gram hint orders, e.g. 3:5:8
NGH_BITS     = _env("NGH_BITS", 25)         # slots per order = 2**NGH_BITS (int32 token + int32 tag each)
CENTER       = _env("CENTER", 0)            # 1: sender subtracts a learned K-vector before normalizing, receiver adds its own
STAG_WARM    = _env("STAG_WARM", 0)         # >0: linear lr warm-up, last stage first: stage s ramps over STAG_WARM + STAG_PER*(7-s) steps
STAG_PER     = _env("STAG_PER", 25)
STALE_LR     = _env("STALE_LR", 0, float)   # async: lr *= 1/(1 + STALE_LR*d_s), d_s = stage's weight delay in steps
STALE_MU     = _env("STALE_MU", 0, float)
MAPL         = _env("MAPL", 0)              # 1: each link learns its own orthonormal d x K basis (MAPL, Janson et al. 2026): SPEL update
MAPL_LR      = _env("MAPL_LR", 0.1, float)  #    (tangent projection, momentum, orthogonalized step, polar retraction), lr = MAPL_LR x Muon lr
STAGE_LR     = [float(v) for v in os.environ.get("STAGE_LR", "").split(":") if v]   # per-stage LR multipliers (stage 0 first);
                                            # missing entries = 1. Early stages get the stalest, most-compressed gradients   # async: Muon momentum horizon 1/(1-mu) shortened by STALE_MU*d_s steps
ASYNC        = _env("ASYNC", 1)             # 1 = no-flush pipeline between val steps, 0 = flush every step
TRAIN_STEPS  = _env("TRAIN_STEPS", 2750)
COOLDOWN     = _env("COOLDOWN", 0.45, float)
CODEC_LR     = _env("CODEC_LR", 0, float) # Muon lr multiplier for the E_p / D_p matrices (0 = fixed projection)
CODEC_STIEFEL = _env("CODEC_STIEFEL", 1)    # retract E_p / D_p to orthonormal after every update (MAPL)
CODEC_SHARED = _env("CODEC_SHARED", 1)      # all boundaries start in ONE subspace: an unbroken residual path
ANCHOR_R     = _env("ANCHOR_R", 0)          # rank of each receiving stage's learned token anchor (0 = off)
ANCHOR_LR    = _env("ANCHOR_LR", 0.05, float)
ANCHOR_ALL   = _env("ANCHOR_ALL", 1)        # v2: EVERY stage owns a learned token table G_s (V x r, lifted by a fixed P_s). Stage 0's
                                            # full embedding is replaced by its table, the projection is the fixed buffer U, and r
                                            # is auto-fit so the model sits exactly under the parameter cap.
TIE_HEAD     = _env("TIE_HEAD", 1)          # v2: the last stage's token table is the head matrix itself (full rank, zero extra params)
OPT_T3       = _env("OPT_T3", 0)            # modded-nanogpt track-3 record #46 optimizer stack (stage-local parts)
NODRAIN      = _env("NODRAIN", 1)           # 1: the pipe never drains for validation (one window for the whole run);
                                            #    validation runs on reserved chunk ids while training microbatches stay in flight
WARM_ADD     = _env("WARM_ADD", 0)          # extra microbatches in flight per stage (1F1B warmup P-s+WARM_ADD): hides wire latency, adds staleness
T3_REFRESH   = _env("T3_REFRESH", 1)        # SOAP basis (QR power step) refreshed every N optimizer steps; covariances still accumulate every step
OPT_ROT      = _env("OPT_ROT", 0)           # 1: block matrices use eigenbasis-Adam (basis rotation) instead of SOAP->Newton-Schulz
TAIL_EMA     = _env("TAIL_EMA", 1)          # evaluate 0.4*w + 0.6*EMA(w) over the last 17% of training (track-3 #45/#46)
FFN          = _env("FFN", 3072)               # MLP width override (0 = automatic)
FFN_LIST     = [int(v) for v in os.environ.get("FFN_LIST", "2432:2432:2432:2432:2432:3072:3072:3072").split(":") if v]   # per-stage MLP widths (rule 2: each stage 5%-25% of the body)
AUX_W        = _env("AUX_W", 0.0, float)    # local next-token loss on every non-last stage (every rank holds the targets), through
                                            # its own token table as a zero-parameter head: an uncompressed learning signal for
                                            # stages whose backward signal crossed up to 7 compressed 3-bit hops. Weight ramps
AUX_END      = _env("AUX_END", 0.5, float)  # linearly from AUX_W to 0 at this fraction of training (the final model is the true objective)
DGAIN_NORM   = _env("DGAIN_NORM", 0)         # 1: receiver gain init 4*sqrt(64/K), so a wide boundary decodes to the same size as K=64
RECIRC       = _env("RECIRC", 0)            # Jacobi recirculation (ICLR 2027 submission) inside a stage: pass 1 is the plain block;
                                            # each later pass re-runs the block on the stage INPUT h0 while its attention reads
                                            # keys/values from m = (1-a) h0 + a (|h0|/|s|) s, s = the previous pass's output, so
                                            # every token sees earlier tokens' deeper state. LOOP passes = LOOP-1 Jacobi rounds.
RC_ALPHA     = _env("RC_ALPHA", 0.5, float) # mixing strength a (convex rule, norm-matched source)
WARM_MODE    = os.environ.get("WARM_MODE", "")   # architecture warm-up (Taming Curvature, ICLR 2026): some block applications start as
                                            # identity and are blended in later. "loop": every stage's 2nd..LOOP-th pass;
                                            # "stage": odd stages' blocks (1,3,5,7); "both": half the passes either way.
WARM_STEPS   = _env("WARM_STEPS", 300)      # first unlock at this step ("stage"/"both": 2nd group unlocks at 2x)
WARM_RAMP    = _env("WARM_RAMP", 100)       # linear blend-in length, steps
LOOP_LAST    = _env("LOOP_LAST", 1)         # passes on the LAST stage only (0 = same as LOOP): that rank also runs the 50k-way head, so it sets the compute floor
LOCAL_W      = _env("LOCAL_W", 0)           # >0: on LOCAL_STAGES, the first LOCAL_HEADS heads see only the last LOCAL_W tokens
LOCAL_HEADS  = _env("LOCAL_HEADS", 4)       #     (hard local window: forces previous-token / local-phrase heads in the early layers)
LOCAL_STAGES = [int(v) for v in os.environ.get("LOCAL_STAGES", "0:1:2").split(":") if v]
PAIR         = _env("PAIR", 0)              # 1: Pair Hourglass. Stage 0 reads every token, links carry one state per token
                                            # pair (the state after its 2nd token); stages 1..P-2 run on pairs; the last stage
                                            # expands with a causal shift (1st token of a pair sees the PREVIOUS pair) and predicts all
LOOP         = _env("LOOP", 1)              # apply each stage's block this many times (shared weights): the GPUs idle
                                            # most of a step waiting on the 200 Mb/s link, so extra depth costs no bytes, no params
CTX_ROWS     = _env("CTX_ROWS", 128)          # attention treats this many consecutive rows as ONE sequence (rows are contiguous
                                            # text in the frozen loader), so tokens early in a row keep their real context
CODEC_TIED   = _env("CODEC_TIED", 0)        # decoder of boundary p IS encoder p transposed (MAPL); twin-only for now
BOUNDARY_NORM = _env("BOUNDARY_NORM", 1)
BNORM_MAG     = _env("BNORM_MAG", 0)   # 1: keep each token's relative message size (vs the microbatch mean, clamped 1/4..4,
                                       #    1/16-octave steps, no gradient) in the per-token scale byte the wire already sends
BNORM_EPS     = float(os.environ.get("BNORM_EPS", 1.0))    # soft floor (rms 1; healthy boundary rms is ~4) for the boundary RMS norm: a stage whose
                                                          # update is ~0 (stage 0 at init: anchors in, anchors out)
                                                          # must not have it amplified 1/sqrt(eps_fp32) ~ 2900x
SUBSPACE     = _env("SUBSPACE", 0)          # SSN-native: every block's output projection writes only into the
                                            # fixed shared boundary subspace U; saved parameters widen the MLP
NGRAM        = _env("NGRAM", 0)             # 2: add fixed random bigram codes to the token anchor; 3: bigram + trigram
NGRAM_BUCKETS = _env("NGRAM_BUCKETS", 1 << 19)  # hash buckets per n-gram order (buffer: buckets x d bf16, not parameters)
EMBED_SUB    = _env("EMBED_SUB", 0)         # stage-0 embedding stored as V x K coordinates in U (frees ~45M params)    # RMS-normalize the K coordinates in-graph; receiver re-scales by a learned gain
MUON_LR      = _env("MUON_LR", 0.05, float)
LOSS_CHUNK   = _env("LOSS_CHUNK", 8192)     # tokens per LM-head chunk on the last stage
COMPILE      = _env("COMPILE", 1)
SPARSE       = _env("SPARSE", 0)            # m > 0: sparse superposition message. The residual update is rotated into
                                            # n = CODEC_K * m fixed directions, cut into CODEC_K groups of m, and only each
                                            # group's largest-magnitude coordinate crosses the wire: its index (log2 m bits)
                                            # and value (FWD_BITS). The gradient comes back for those CODEC_K values only.
IDX_BITS     = max(1, (SPARSE - 1).bit_length()) if SPARSE else 0
LMK_S        = _env("LMK_S", 0)             # landmark stride S > 0: every S-th position of a row (t % S == S-1, fixed by index,
LMK_W        = _env("LMK_W", 0)             # so nothing data-dependent) crosses the boundary with LMK_W coordinates instead of
                                            # CODEC_K. Slow context (topic, entities) is then sent once per S tokens at high rank
                                            # instead of re-sent by every token, and the receiving block's causal attention
                                            # carries it to the following positions for free. Narrow lanes use U[:, :K], landmarks
                                            # U[:, :LMK_W] (a prefix-nested basis), so the two share their first K directions.
LMK_EQ       = _env("LMK_EQ", 1)            # 1: every token's coordinates have the same total norm (sqrt K), so a landmark carries
                                            # more DIRECTIONS, not a bigger vector (0: unit RMS per used slot -> a landmark's
                                            # residual is sqrt(W/K) x louder and the receiving block barely moves it)
VQ_G         = _env("VQ_G", 0)              # > 0: FULL-WIDTH product VQ instead of the K-dim subspace. The normalized 1024-d residual is
                                            # cut into VQ_G groups; each group sends one index into its own VQ_N-entry codebook (k-means,
                                            # EMA-updated from training data), plus one bf16 gain per token. Straight-through gradient.
VQ_N         = _env("VQ_N", 256)            # codebook entries per group (<= 256: one byte per index)
VQ_DECAY     = _env("VQ_DECAY", 0.95, float) # EMA decay of the k-means codebook statistics (one update per optimizer step)
VQ_BETA      = _env("VQ_BETA", 0.1, float)  # commitment pull of the residual toward its code, relative to the task gradient's size
VQ_BWD_R     = _env("VQ_BWD_R", 0)          # backward leg: 0 = exact bf16 1024-d gradient (diagnostic, 2048 B/token);
                                            # r > 0 = per-microbatch rank-r basis (bf16, sent once) + BWD_BITS stochastic coefficients
ADAPT        = _env("ADAPT", 0)             # 1: per-microbatch adaptive basis (top-CODEC_K eigvecs of this message's residual Gram,
                                            # sent once in bf16) instead of the fixed U; bwd projects onto the same basis. Twin only.
CW           = MODEL_DIM if (VQ_G or ADAPT) else (LMK_W if LMK_S else CODEC_K)   # coordinate slots in the wire tensor
WIRE_W       = CW + 2 + (CODEC_K if SPARSE else 0) + (VQ_G + 1 if VQ_G else 0)   # values | token id (2) | winners (sparse) | codes + gain (vq)
assert not (RECIRC and WARM_MODE), "recirculation and warm-up are separate experiments"
assert not VQ_G or (not SPARSE and not LMK_S and ANCHOR_ALL and BOUNDARY_NORM == 1 and MODEL_DIM % VQ_G == 0
                    and 2 <= VQ_N <= 256), "vq: dense mode, ANCHOR_ALL=1, BOUNDARY_NORM=1, G | 1024, N <= 256"
TOK_PER_MSG  = 524288 // N_MICRO            # tokens in one boundary message (one microbatch)
assert CODEC_K % 8 == 0 and 1 <= FWD_BITS <= 8 and 1 <= BWD_BITS <= 8
assert not SPARSE or (SPARSE == 1 << IDX_BITS and IDX_BITS <= 8 and CODEC_K * SPARSE <= 1024 and BOUNDARY_NORM == 1)
assert not LMK_S or (not SPARSE and BOUNDARY_NORM == 1 and 1024 % LMK_S == 0 and LMK_W % CODEC_K == 0
                     and CODEC_K < LMK_W <= 1024 and FWD_QUANT == "absmax"), "landmarks: dense absmax codec, BOUNDARY_NORM=1, S | 1024, K | W"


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

def maybe_compile(fn):
    return torch.compile(fn, dynamic=False) if COMPILE else fn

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

class SubspaceLinear(nn.Module):
    """in_features -> K coordinates -> lifted into the shared boundary subspace U (a fixed d x K buffer).
    Whatever a block writes this way crosses the next boundary losslessly."""
    def __init__(self, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(CODEC_K, in_features))
        self.bias = nn.Parameter(torch.empty(CODEC_K))

    def forward(self, x):
        z = F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        return z @ codec["U"].mT.type_as(x)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=None, sub=False):
        super().__init__()
        head_dim = head_dim or HEAD_DIM
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if sub else Linear(hdim, dim)
        self.rotary = Rotary(head_dim)
        self.local_w = 0   # set by GPTStage when LOCAL_W applies to this layer

    def forward(self, x: Tensor, kv: Tensor = None, bm=None, ve=None, vlam=None):
        """kv (recirculation): keys/values come from this (deeper, mixed) state instead of x."""
        B, T = x.size(0), x.size(1)
        kv = x if kv is None else kv
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(kv).view(B, T, self.num_heads, self.head_dim)
        v = self.v(kv).view(B, T, self.num_heads, self.head_dim)
        if ve is not None:   # Jan-2025 value embeddings: v = l0 * v + l1 * ve(token)
            v = vlam[0].type_as(v) * v + vlam[1].type_as(v) * ve.view_as(v)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        if self.local_w:
            hl = LOCAL_HEADS
            i = torch.arange(T, device=x.device)
            band = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < self.local_w)
            q_, k_, v_ = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            yl = F.scaled_dot_product_attention(q_[:, :hl], k_[:, :hl], v_[:, :hl], attn_mask=band, scale=0.12)
            yg = F.scaled_dot_product_attention(q_[:, hl:], k_[:, hl:], v_[:, hl:], scale=0.12, is_causal=True)
            y = torch.cat([yl, yg], 1).transpose(1, 2)
        elif bm is not None:
            y = flex_attn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), bm,
                               scale=ATTN_SCALE or None).transpose(1, 2)
        else:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), scale=ATTN_SCALE or None, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int, sub=False):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if sub else Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, hdim: int, sub=False, layer_idx: int = -1):
        super().__init__()
        self.layer_idx = layer_idx
        if layer_idx in VE_LAYERS:   # token-indexed value embedding (local: every stage has the ids)
            self.vtab = nn.Parameter(torch.zeros(VOCAB_SIZE, VE_RANK))
            self.vlam = nn.Parameter(torch.tensor([0.5, 0.5]))
        if X0MIX:
            self.xlam = nn.Parameter(torch.tensor([1.0, 0.0]))
        self.attn = CausalSelfAttention(dim, sub=sub)
        self.mlp = MLP(dim, hdim, sub=sub)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, kv: Tensor = None, bm=None, tok=None):
        if X0MIX and X0_CUR.get("x0") is not None:
            x = self.xlam[0].type_as(x) * x + self.xlam[1].type_as(x) * X0_CUR["x0"]
        ve = None
        if hasattr(self, "vtab") and tok is not None:
            ve = F.embedding(tok, self.vtab.type_as(x)) @ codec["ve_P"][self.layer_idx].type_as(x)
        x = x + self.attn(self.norm1(x), None if kv is None else self.norm1(kv), bm, ve, getattr(self, "vlam", None))
        x = x + self.mlp(self.norm2(x))
        return x

X0_CUR = {}   # the current stage's x0 (set by GPTStage.trunk before its blocks run)

def _kg_call(stage, pdict, x):
    return torch.func.functional_call(stage, pdict, (x,), {"_core": True})

class StageStack(nn.Module):
    """BPS distinct blocks applied in order inside one pipeline stage (no wire between them)."""
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        if UNET_LOCAL and len(blocks) >= 2:
            self.uskip = nn.Parameter(torch.ones(len(blocks) // 2))

    @property
    def attn(self):   # first block's attention/MLP, for the diagnostic hooks
        return self.blocks[0].attn

    @property
    def mlp(self):
        return self.blocks[0].mlp

    def forward(self, x, kv=None, bm=None, tok=None):
        assert kv is None, "recirculation is single-block only"
        n = len(self.blocks)
        if hasattr(self, "uskip"):   # U-net inside the stage: outputs of the first half feed the mirrored blocks of the second
            saved = []
            for i, b in enumerate(self.blocks):
                j = n - 1 - i
                if j < i and j < len(self.uskip):
                    x = x + self.uskip[j].type_as(x) * saved[j]
                x = b(x, bm=bm, tok=tok)
                if i < n // 2:
                    saved.append(x)
            return x
        for b in self.blocks:
            x = b(x, bm=bm, tok=tok)
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int, hidden: int = None, arank: int = None):
        super().__init__()
        hidden = hidden or FFN_HIDDEN
        # the last block feeds the head, not a boundary, so it keeps full-width outputs
        assert not FFN_LIST or len(FFN_LIST) == num_layers, "FFN_LIST needs one width per stage"
        assert not BPS_LIST or len(BPS_LIST) == num_layers, "BPS_LIST needs one count per stage"
        self.blocks = nn.ModuleList([Block(model_dim, FFN_LIST[BLOCK_STAGE(i, num_layers)] if FFN_LIST else hidden,
                                           sub=bool(SUBSPACE) and BLOCK_STAGE(i, num_layers) < num_layers - 1, layer_idx=i)
                                     for i in range(N_BLOCKS(num_layers))])
        self.proj = Linear(model_dim, vocab_size)
        self.norm2 = RMSNorm(model_dim)
        if ANCHOR_ALL:
            # one learned token table per stage; with TIE_HEAD the last stage reuses the head matrix instead
            arank = arank or ANCHOR_RANK
            nt = num_layers - (1 if TIE_HEAD else 0)
            assert not ANCHOR_RANKS or len(ANCHOR_RANKS) == nt, f"ANCHOR_RANKS needs {nt} ranks"
            self.tok = nn.ParameterList([nn.Parameter(torch.empty(vocab_size, ANCHOR_RANKS[i] if ANCHOR_RANKS else arank))
                                         for i in range(nt)])
            if TIE_HEAD:
                self.anorm = RMSNorm(model_dim)
            if MAPL:   # one learned basis per link (sender owns it; the receiver gets the updated copy once per step)
                self.mapl_A = nn.ParameterList([nn.Parameter(torch.empty(model_dim, CODEC_K)) for _ in range(num_layers - 1)])
        else:
            self.embed = nn.Embedding(vocab_size, CODEC_K if EMBED_SUB else model_dim).bfloat16()
            self.norm1 = RMSNorm(model_dim)
            if not SUBSPACE:
                # boundary p sits between stage p and p+1: enc on the sender, dec on the receiver
                self.enc = nn.ParameterList([nn.Parameter(torch.empty(model_dim, CODEC_K)) for _ in range(num_layers - 1)])
                if not CODEC_TIED:
                    self.dec = nn.ParameterList([nn.Parameter(torch.empty(CODEC_K, model_dim)) for _ in range(num_layers - 1)])
            # learned token anchors of stages 1..7 (MAPL's factorized anchors): tok[s-1][id] @ P
            if ANCHOR_R:
                self.tok = nn.ParameterList([nn.Parameter(torch.empty(vocab_size, ANCHOR_R)) for _ in range(num_layers - 1)])
        if TOKSHIFT:   # per-stage gates for the shifted token-table lookups (1-D: AdamW, not Muon)
            self.tshift = nn.ParameterList([nn.Parameter(torch.zeros(TOKSHIFT * model_dim)) for _ in range(num_layers)])
        if EMBED_FULL:
            self.embed_full = nn.Embedding(vocab_size, model_dim)
        if CTXA:   # per-stage context-keyed anchor tables
            self.ctab = nn.ParameterList([nn.Parameter(torch.zeros(vocab_size, CTXA)) for _ in range(num_layers)])
        if NGH:
            self.tngh = nn.ParameterList([nn.Parameter(torch.zeros(len(NGH) * model_dim)) for _ in range(num_layers)])
        if INDUCT:
            self.tinduct = nn.ParameterList([nn.Parameter(torch.zeros(INDUCT * model_dim)) for _ in range(num_layers)])
        if CENTER:     # sender offsets (removed before the wire) and receiver offsets (added after it)
            self.cbias = nn.ParameterList([nn.Parameter(torch.zeros(CODEC_K)) for _ in range(num_layers - 1)])
            self.rbias = nn.ParameterList([nn.Parameter(torch.zeros(CODEC_K)) for _ in range(num_layers - 1)])
        if BOUNDARY_NORM == 1:   # per-coordinate gain the receiver applies to the unit-RMS coordinates
            self.dgain = nn.ParameterList([nn.Parameter(torch.empty(CW)) for _ in range(num_layers - 1)])
        elif BOUNDARY_NORM == 2:   # per-coordinate scale of the sender's normalized update (the carry is untouched)
            assert ANCHOR_ALL, "BOUNDARY_NORM=2 needs the fixed shared U (ANCHOR_ALL=1)"
            self.ualpha = nn.ParameterList([nn.Parameter(torch.empty(CODEC_K)) for _ in range(num_layers - 1)])

PARAM_CAP = 203_828_352

def count_params(hidden: int, arank: int = None) -> int:
    with torch.device("meta"):
        return sum(p.numel() for p in GPT(VOCAB_SIZE, NUM_LAYERS, MODEL_DIM, hidden, arank).parameters())

def _fit_hidden():
    """Widest MLP (multiple of 64) that keeps the whole model under the parameter cap."""
    lo, hi = 1, 1024   # in units of 64
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count_params(64 * mid) <= PARAM_CAP else (lo, mid - 1)
    return 64 * lo

def _fit_rank(hidden: int):
    """Largest token-table rank (<= model width) that keeps the whole model under the parameter cap."""
    lo, hi = 1, MODEL_DIM
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count_params(hidden, mid) <= PARAM_CAP else (lo, mid - 1)
    return lo

ANCHOR_RANK = 1   # placeholder while the MLP width is being fit
FFN_HIDDEN = FFN or (4032 if ANCHOR_ALL else _fit_hidden())
ANCHOR_RANK = (max(ANCHOR_RANKS) if ANCHOR_RANKS else _fit_rank(FFN_HIDDEN)) if ANCHOR_ALL else 0

########################################
#             Pipeline wire            #
########################################
# Everything that crosses a pipeline stage boundary leaves through wire_pack and arrives
# through wire_unpack. The meter bills what arrives: the full tensors, or just the
# declared used bytes when the message is framed. Two pairs of functions are yours to edit:
#
#   encode / decode  --  "in-graph" transforms: changes to the activations, done under autograd.
#   pack / unpack    --  the "transport codec": changes to the raw bytes, done outside autograd.
#
# Here encode/decode are the learned bottleneck (they run inside the stage core, under the
# weight-stash autograd function below) and pack/unpack are the quantizer + bit packer.
# The wire tensor between encode and pack is [mbs, 1024, K + 2] bf16: K coordinates, then the
# token id as two exactly-representable bf16 integers (id // 256, id % 256).

codec = {}  # seed-derived constants, identical on every rank (no communication owed)

def lloyd_max(bits: int):
    """Gaussian-optimal scalar quantizer levels for N(0,1), by Lloyd iteration on a fine grid."""
    x = torch.linspace(-8, 8, 160001, dtype=torch.float64)
    w = torch.exp(-0.5 * x * x)
    n = 2 ** bits
    levels = torch.distributions.Normal(0., 1.).icdf((torch.arange(n, dtype=torch.float64) + 0.5) / n)
    for _ in range(300):
        bounds = 0.5 * (levels[1:] + levels[:-1])
        cell = torch.bucketize(x, bounds)
        levels = torch.zeros(n, dtype=torch.float64).index_add_(0, cell, w * x) / \
                 torch.zeros(n, dtype=torch.float64).index_add_(0, cell, w)
    return levels.float(), (0.5 * (levels[1:] + levels[:-1])).float()

def codec_setup(device):
    gen = torch.Generator().manual_seed(1337)  # CPU: identical on every rank
    codec["anchor"] = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=gen).to(torch.bfloat16).to(device)
    codec["rot"] = torch.linalg.qr(torch.randn(CODEC_K, CODEC_K, generator=gen, dtype=torch.float64))[0].float().to(device)
    if LINK_K:   # one fixed rotation per link width (seeded by the width, identical on every rank)
        codec["rot_k"] = {k: codec["rot"] if k == CODEC_K else
                          torch.linalg.qr(torch.randn(k, k, generator=torch.Generator().manual_seed(7919 + k),
                                                      dtype=torch.float64))[0].float().to(device) for k in set(LINK_K)}
    lv, bd = lloyd_max(FWD_BITS)
    codec["fwd_levels"], codec["fwd_bounds"] = lv.to(device), bd.to(device)
    codec["U"] = boundary_init(0).to(device)   # the shared boundary subspace (fixed, seed-derived)
    if VQ_G:
        vq_setup(NUM_LAYERS - 1)
    if VE_LAYERS:
        codec["ve_P"] = {i: torch.linalg.qr(torch.randn(MODEL_DIM, VE_RANK, generator=gen, dtype=torch.float64))[0].T.float().to(device)
                         for i in VE_LAYERS}
    codec["attn_win"] = torch.tensor(WIN_MAX if not DOCWIN else WIN_MIN, dtype=torch.int, device=device)
    if CTXA:   # fixed orthonormal CTXA x d lift per stage for its context table
        codec["ctx_P"] = torch.stack([torch.linalg.qr(torch.randn(MODEL_DIM, CTXA, generator=gen, dtype=torch.float64))[0].T.float()
                                      for _ in range(NUM_LAYERS)]).to(device)
    if ANCHOR_ALL:   # one fixed orthonormal r x d lift per stage for its learned token table
        codec["anchor_P"] = torch.stack([torch.linalg.qr(torch.randn(MODEL_DIM, ANCHOR_RANK, generator=gen, dtype=torch.float64))[0].T.float()
                                         for _ in range(NUM_LAYERS)]).to(device)
    elif ANCHOR_R:   # fixed orthonormal r x d lift for the learned anchors (legacy: shared by stages 1..7)
        codec["anchor_P"] = torch.linalg.qr(torch.randn(MODEL_DIM, ANCHOR_R, generator=gen, dtype=torch.float64))[0].T.float().to(device)
    for n in range(2, NGRAM + 1):   # fixed random n-gram codes: local context every stage rebuilds from the ids
        codec[f"ngram{n}"] = torch.randn(NGRAM_BUCKETS, MODEL_DIM, generator=gen).to(torch.bfloat16).to(device)

def token_anchor(tokens: Tensor) -> Tensor:
    """The part of the residual stream every stage can rebuild from token ids alone: a fixed random code
    per token, plus (NGRAM) fixed random codes for the hashed (previous, current) and (prev2, prev, current)
    tuples within the sequence. Subtracted before the wire, added back after it."""
    a = F.embedding(tokens, codec["anchor"])
    if NGRAM >= 2:
        prev = F.pad(tokens[..., :-1], (1, 0), value=VOCAB_SIZE)   # position 0 has no previous token in its row
        a = a + F.embedding((prev * 1000003 + tokens) % NGRAM_BUCKETS, codec["ngram2"])
        if NGRAM >= 3:
            prev2 = F.pad(prev[..., :-1], (1, 0), value=VOCAB_SIZE)
            a = a + F.embedding(((prev2 * 1000003 + prev) * 999983 + tokens) % NGRAM_BUCKETS, codec["ngram3"])
    return a

def boundary_init(p: int):
    """Orthonormal d x k encoder for boundary p; its decoder starts as the transpose. With
    CODEC_SHARED every boundary starts in the same subspace, so what stage p's decoder writes is
    exactly what stage p+1's encoder reads: the residual stream passes through untouched."""
    gen = torch.Generator().manual_seed(4242 + (0 if CODEC_SHARED else p))
    return torch.linalg.qr(torch.randn(MODEL_DIM, CW if LMK_S else CODEC_K * max(1, SPARSE), generator=gen, dtype=torch.float64))[0].float()

def lmk_mask(T: int, device):
    """[T] bool: which positions of a row are landmarks. Fixed by index only (never by content)."""
    return (torch.arange(T, device=device) % LMK_S) == LMK_S - 1

########## n-gram hints (Brunborg 2026, online version) ##########
# Every rank holds the whole batch, so every rank builds the same table locally from the text it has already
# trained on: for each order n, hash(last n tokens) -> the token that followed it most recently. Zero bytes on
# the wire, no parameters (a direct-mapped hash table with a 32-bit tag). Looked up before the batch is used for
# training and updated after, so a hint never comes from the batch it is applied to (validation is never added).
ngh = {}

def _ngh_hash(tokens: Tensor, n: int) -> Tensor:
    """[B, T] -> [B, T] int64 hash of the n tokens ending at each position (positions < n-1 are masked by callers)."""
    t = tokens.long()
    h = torch.zeros_like(t)
    for i in range(n):
        sh = F.pad(t[..., :t.size(-1) - i], (i, 0), value=0) if i else t
        h = (h * 0x100000001B3) ^ (sh + 0x9E3779B1 * (i + 1))
    h = h ^ (h >> 29)
    return h * 0xBF58476D1CE4E5B9

def _ngh_table(n: int, device):
    if n not in ngh:
        ngh[n] = (torch.full((1 << NGH_BITS,), -1, dtype=torch.int32, device=device),
                  torch.zeros(1 << NGH_BITS, dtype=torch.int32, device=device))
    return ngh[n]

@torch.no_grad()
def ngh_lookup(tokens: Tensor):
    out = []
    for n in NGH:
        tok_t, tag_t = _ngh_table(n, tokens.device)
        h = _ngh_hash(tokens, n)
        slot = (h & ((1 << NGH_BITS) - 1)).long()
        cand = tok_t[slot]
        has = (cand >= 0) & (tag_t[slot] == (h >> 32).to(torch.int32))
        has[..., :n - 1] = False
        out.append((cand.clamp_min(0).long(), has))
    return out

@torch.no_grad()
def ngh_update(tokens: Tensor, targets: Tensor):
    """Add a training batch (inputs [B, T] and their next tokens) to every order's table."""
    for n in NGH:
        tok_t, tag_t = _ngh_table(n, tokens.device)
        h = _ngh_hash(tokens, n)[..., n - 1:].reshape(-1)
        slot = (h & ((1 << NGH_BITS) - 1)).long()
        tok_t[slot] = targets[..., n - 1:].reshape(-1).to(torch.int32)
        tag_t[slot] = (h >> 32).to(torch.int32)

_ngh_q = []
def ngh_push(inputs: Tensor, targets: Tensor, lag: int = _env("NGH_LAG", 5)):   # must exceed the deepest forward delay in steps (ceil(in-flight/M)+1)
    """Queue a training batch; add the one from `lag` steps ago. With the async pipeline a step's microbatches can
    still be forwarding up to (P + WARM_ADD)/M steps later, so the lag guarantees no batch ever sees its own targets."""
    _ngh_q.append((inputs.detach().clone(), targets.detach().clone()))
    if len(_ngh_q) > lag:
        ngh_update(*_ngh_q.pop(0))

@torch.no_grad()
def induction_candidates(tokens: Tensor, ctx_rows: int = 1, order: int = 1):
    """tokens [B, T] -> (cand, has) [B, T]. For each position t, the most recent earlier k < t whose last `order`
    tokens equal those ending at t; cand = token at k + 1 (<= t, so causal). Sort-based, O(T log T) per context."""
    B, T = tokens.shape
    G, L = B // ctx_rows, ctx_rows * T
    tok = tokens.reshape(G, L).long()
    key = tok if order == 1 else (F.pad(tok[:, :-1], (1, 0), value=-1) + 1) * 65536 + tok
    pos = torch.arange(L, device=tok.device).expand(G, L)
    o = (key * L + pos).argsort(dim=1)
    ks, ps = key.gather(1, o), pos.gather(1, o)
    same = torch.zeros_like(ks, dtype=torch.bool)
    same[:, 1:] = ks[:, 1:] == ks[:, :-1]
    prevpos = torch.zeros_like(ps)
    prevpos[:, 1:] = ps[:, :-1]
    kk = torch.empty_like(ps).scatter_(1, o, torch.where(same, prevpos, torch.full_like(ps, -1)))
    if order == 2:
        kk = torch.where(pos >= 1, kk, torch.full_like(kk, -1))
    cand = tok.gather(1, (kk + 1).clamp(0, L - 1))
    return cand.reshape(B, T), (kk >= 0).reshape(B, T)

def encode(x: Tensor, tokens: Tensor, enc: Tensor, anchor=None, carry=None, alpha=None, center=None) -> Tensor:
    """residual stream [B, T, d] -> wire tensor [B, T, K + 2] (coordinates + token id slots).
    The sender's token anchor is subtracted first: the receiver rebuilds its own from the ids."""
    if VQ_G:   # enc is this boundary's index: full-width residual -> unit RMS -> product VQ
        u = F.rms_norm(x - token_anchor(tokens).type_as(x) - (0 if anchor is None else anchor), (x.size(-1),), eps=BNORM_EPS)
        y, idx, gain = vq_quantize(u, enc)
        ids = torch.stack([tokens // 256, tokens % 256], dim=-1).to(y.dtype)
        return torch.cat([y, ids, idx.to(y.dtype), gain.to(y.dtype)], dim=-1)
    if ADAPT:   # full-width unit-RMS residual; the wire (twin) picks this message's top-K basis
        u = F.rms_norm(x - token_anchor(tokens).type_as(x) - (0 if anchor is None else anchor), (x.size(-1),), eps=BNORM_EPS)
        ids = torch.stack([tokens // 256, tokens % 256], dim=-1).to(u.dtype)
        return torch.cat([u, ids], dim=-1)
    z = (x - token_anchor(tokens).type_as(x) - (0 if anchor is None else anchor)) @ enc.type_as(x)
    if SPARSE:   # one winner per group of m directions: n-term (nonlinear) approximation instead of a fixed subspace
        zg = z.unflatten(-1, (CODEC_K, SPARSE))
        widx = zg.detach().abs().argmax(-1)
        v = F.rms_norm(zg.gather(-1, widx.unsqueeze(-1)).squeeze(-1), (CODEC_K,), eps=BNORM_EPS)
        ids = torch.stack([tokens // 256, tokens % 256], dim=-1).to(v.dtype)
        return torch.cat([v, ids, widx.to(v.dtype)], dim=-1)
    if LMK_S:   # narrow lanes keep only the first K coordinates; each token is RMS-normalized over the slots it uses
        lm = lmk_mask(z.size(-2), z.device)                                    # [T]
        keep = (torch.arange(CW, device=z.device) < CODEC_K) | lm[:, None]     # [T, CW]
        z = z * keep.to(z.dtype)
        used = torch.where(lm & (LMK_EQ == 0), float(CW), float(CODEC_K)).to(torch.float32)[:, None]
        z = z * torch.rsqrt(z.float().square().sum(-1, keepdim=True) / used + BNORM_EPS).to(z.dtype)
    elif BOUNDARY_NORM == 1:   # the size of what crosses the wire is fixed: it cannot run away
        if center is not None:   # a learned constant offset would otherwise eat the normalization and the quantizer's range
            z = z - center[:z.size(-1)].type_as(z)
        if BNORM_MAG:
            r = z.detach().float().square().mean(-1, keepdim=True).sqrt()
            g = (r / r.mean().clamp_min(1e-6)).clamp(0.25, 4.0)
            g = torch.exp2(torch.round(16 * torch.log2(g)) / 16)
        z = F.rms_norm(z, (z.size(-1),), eps=BNORM_EPS)
        if BNORM_MAG:
            z = z * g.to(z.dtype)
    elif BOUNDARY_NORM == 2:
        # z = carry + U^T(block update) because U^T U = I. Normalize only the update, so the
        # carried state keeps its per-token amplitude (the wire's per-token scale byte sends it)
        # and d z_out / d carry = I + (update branch). eps=1e-2 is a soft floor: an update far
        # below rms 0.1 (e.g. zero-init projections at step 0) is shrunk, not blown up.
        c = 0 if carry is None else carry[..., :z.size(-1)]   # LINK_K: inbound lanes past this link's width are dropped
        z = c + alpha[:z.size(-1)].type_as(z) * F.rms_norm(z - c, (z.size(-1),), eps=1e-2)
    if LINK_K and z.size(-1) < CODEC_K:   # narrower link: exact zeros past this link's width (pack drops them)
        z = F.pad(z, (0, CODEC_K - z.size(-1)))
    ids = torch.stack([tokens // 256, tokens % 256], dim=-1).to(z.dtype)
    return torch.cat([z, ids], dim=-1)

def decode(x: Tensor, dec: Tensor, gain=None):
    """wire tensor [B, T, K + 2] -> (residual stream [B, T, d], token ids [B, T])."""
    ids = x[..., CW:CW + 2].detach().float()
    # clamp: metadata inference runs the stage once on an uninitialized recv buffer
    tokens = torch.nan_to_num(ids[..., 0] * 256 + ids[..., 1]).round().long().clamp(0, VOCAB_SIZE - 1)
    c = x[..., :CW] if gain is None else x[..., :CW] * gain.type_as(x)   # narrow lanes arrive with zeros past K
    if LINK_K:   # this link's width: coordinates past it carry nothing, and get exactly zero gradient
        c = c[..., :dec.size(0)]
    if VQ_G or ADAPT:   # already full width: no lift
        return c + token_anchor(tokens).type_as(x), tokens
    if SPARSE:   # put each group's value back at its winner's slot; everything else in the group is zero
        widx = torch.nan_to_num(x[..., CODEC_K + 2:].detach().float()).round().long().clamp(0, SPARSE - 1)
        slot = widx + torch.arange(CODEC_K, device=x.device) * SPARSE
        c = torch.zeros(*c.shape[:-1], CODEC_K * SPARSE, dtype=c.dtype, device=c.device).scatter(-1, slot, c)
    h = c @ dec.type_as(x) + token_anchor(tokens).type_as(x)
    return h, tokens

########## full-width product VQ (VQ_G > 0) ##########
# codec["vq_C"][b]: [G, N, d] fp32 codebook of boundary b (sender b -> receiver b+1). The receiver needs the
# same table: in the twin it is shared memory; a real pipeline would stream the EMA updates (~0.06 B/token
# at a 16-step refresh) and use versioned snapshots. codec["vq_cur"]: the boundary unpack() decodes.
# Statistics are collected only on the training forward (codec["vq_collect"] and no autograd), so the
# stashed-backward recompute and validation never touch the codebook.

def _vq_nearest(u: Tensor, C: Tensor, chunk: int = 16384) -> Tensor:
    """u [N, G, d], C [G, n, d] -> nearest code index [N, G] (squared Euclidean), chunked over tokens."""
    cn = C.square().sum(-1)                                     # [G, n]
    out = []
    for s in range(0, u.size(0), chunk):
        ug = u[s:s + chunk].transpose(0, 1)                     # [G, c, d]
        out.append((cn[:, None, :] - 2 * torch.bmm(ug, C.transpose(1, 2))).argmin(-1).T)   # [c, G]
    return torch.cat(out)

class _VQ(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, b, collect):
        N, D = u.numel() // u.size(-1), u.size(-1)
        G, d = VQ_G, D // VQ_G
        uf = u.detach().float().reshape(N, G, d)
        # centre: the per-boundary running mean of u is a shared constant (in a real pipeline, streamed with the
        # codebook); only the per-token deviation is coded, at unit RMS, and its size travels in the bf16 gain
        if codec["vq_mu"][b] is None:
            codec["vq_mu"][b] = uf.mean(0).reshape(-1).clone()
        mu = codec["vq_mu"][b]
        w = uf - mu.reshape(1, G, d)
        sw = w.square().mean((-1, -2)).sqrt().clamp_min(1e-12)                     # [N]
        wn = w / sw[:, None, None]
        if codec["vq_C"][b] is None:   # data init: VQ_N random training tokens' groups
            pick = torch.randperm(N, device=u.device)[:VQ_N]
            codec["vq_C"][b] = wn[pick].transpose(0, 1).contiguous()
            codec["vq_ema"][b] = (torch.ones(G, VQ_N, device=u.device), codec["vq_C"][b].clone())
        C = codec["vq_C"][b]
        idx = _vq_nearest(wn, C)                                                   # [N, G]
        q = C[torch.arange(G, device=u.device)[None, :], idx]                     # [N, G, d]
        gain = ((w * q).sum((-1, -2)) / q.square().sum((-1, -2)).clamp_min(1e-12)).clamp_min(0)   # [N] least-squares gain
        gain = gain.to(torch.bfloat16).float()                                     # exactly what the wire carries
        yq = q * gain[:, None, None] + mu.reshape(1, G, d)
        if collect:
            flat = (idx + torch.arange(G, device=u.device) * VQ_N).reshape(-1)    # [N*G] in [0, G*n)
            st = codec["vq_stats"][b]
            cnt = torch.bincount(flat, minlength=G * VQ_N).float().reshape(G, VQ_N)
            sm = torch.zeros(G * VQ_N, d, device=u.device).index_add_(0, flat, wn.reshape(-1, d)).reshape(G, VQ_N, d)
            err, nrm = (uf - yq).square().sum(), w.square().sum()                # error relative to the per-token part
            usum = uf.sum(0).reshape(-1)
            if st is None:
                codec["vq_stats"][b] = [cnt, sm, err, nrm, wn[torch.randperm(N, device=u.device)[:4 * VQ_N]], usum, N]
            else:
                st[0] += cnt; st[1] += sm; st[2] += err; st[3] += nrm; st[5] += usum; st[6] += N
        y = yq.reshape(u.shape)
        ctx.save_for_backward(uf, yq)
        ctx.shape = u.shape
        idx_o, gain_o = idx.reshape(*u.shape[:-1], G), gain.reshape(u.shape[:-1] + (1,))
        ctx.mark_non_differentiable(idx_o, gain_o)
        return y.to(u.dtype), idx_o, gain_o

    @staticmethod
    def backward(ctx, gy, gidx, ggain):
        uf, q = ctx.saved_tensors
        gu = gy.float()
        if VQ_BETA > 0:   # straight-through + a commitment pull toward the selected code, sized relative to the task gradient
            r = (uf - q).reshape(ctx.shape)
            gu = gu + VQ_BETA * gu.square().mean().sqrt() * r / r.square().mean().sqrt().clamp_min(1e-12)
        return gu.to(gy.dtype), None, None

@torch.compiler.disable
def vq_quantize(u: Tensor, b: int):
    # statistics only on the training forward: the stashed-backward recompute runs with grad enabled
    return _VQ.apply(u, b, bool(codec.get("vq_collect")) and not torch.is_grad_enabled())

def vq_setup(num_boundaries: int):
    codec["vq_C"] = [None] * num_boundaries
    codec["vq_ema"] = [None] * num_boundaries
    codec["vq_stats"] = [None] * num_boundaries
    codec["vq_mu"] = [None] * num_boundaries   # set on first use (device known then)
    codec["vq_diag"] = [{} for _ in range(num_boundaries)]

@torch.no_grad()
def vq_update():
    """One k-means EMA step per boundary from this optimizer step's statistics; dead codes restart from data."""
    for b, st in enumerate(codec["vq_stats"]):
        if st is None:
            continue
        cnt, sm, err, nrm, sample, usum, nt = st
        codec["vq_mu"][b].mul_(VQ_DECAY).add_(usum / nt, alpha=1 - VQ_DECAY)
        ec, es = codec["vq_ema"][b]
        ec.mul_(VQ_DECAY).add_(cnt, alpha=1 - VQ_DECAY)
        es.mul_(VQ_DECAY).add_(sm, alpha=1 - VQ_DECAY)
        C = es / ec.clamp_min(1e-6)[..., None]
        dead = ec < 1e-3 * ec.sum(-1, keepdim=True) / VQ_N      # [G, n]: used < 0.1% of a uniform share
        if dead.any():
            G, n = dead.shape
            src = sample[torch.randint(0, sample.size(0), (G, n), device=C.device), torch.arange(G, device=C.device)[:, None]]
            C = torch.where(dead[..., None], src, C)
            es.copy_(torch.where(dead[..., None], src * ec.clamp_min(1e-6)[..., None], es))
        codec["vq_C"][b] = C.contiguous()
        p = cnt / cnt.sum(-1, keepdim=True).clamp_min(1)
        ppl = torch.exp(-(p * p.clamp_min(1e-12).log()).sum(-1))
        codec["vq_diag"][b] = dict(ppl=ppl.mean().item(), dead=dead.float().mean().item(), nmse=(err / nrm).item())
        codec["vq_stats"][b] = None

def _pack_bits(v: Tensor, bits: int) -> Tensor:
    """values in [0, 2^bits) (numel % 8 == 0) -> dense uint8 stream, 8 values per `bits` bytes."""
    v = v.reshape(-1, 8).to(torch.int64)
    word = (v << (torch.arange(8, device=v.device) * bits)).sum(-1)
    out = (word.unsqueeze(-1) >> (torch.arange(bits, device=v.device) * 8)) & 255
    return out.to(torch.uint8).reshape(-1)

def _unpack_bits(b: Tensor, bits: int) -> Tensor:
    b = b.reshape(-1, bits).to(torch.int64)
    word = (b << (torch.arange(bits, device=b.device) * 8)).sum(-1)
    return ((word.unsqueeze(-1) >> (torch.arange(8, device=b.device) * bits)) & ((1 << bits) - 1)).reshape(-1)

def wire_bytes(n_tokens: int):
    """(forward, backward, buffer) bytes for n_tokens (a whole number of rows when LMK_S is on)."""
    if VQ_G:   # codes (1 B each) + bf16 gain + 2-byte token id | exact bf16 gradient, or basis + col scales + coefficients + scale byte
        fwd = n_tokens * (VQ_G + 2 + 2)
        bwd = n_tokens * MODEL_DIM * 2 if not VQ_BWD_R else \
            MODEL_DIM * VQ_BWD_R * 2 + VQ_BWD_R * 4 + n_tokens * (VQ_BWD_R * BWD_BITS // 8 + 1)
        return fwd, bwd, max(fwd, bwd) + (max(fwd, bwd) & 1)
    fwd =n_tokens * (CODEC_K * FWD_BITS // 8 + 1 + 2 + CODEC_K * IDX_BITS // 8)  # coords + 1-byte scale + 2-byte token id (+ winner indices)
    bwd = n_tokens * (CODEC_K * BWD_BITS // 8 + 1)      # coords + 1-byte scale
    if LMK_S:   # the landmarks' extra W - K coordinates
        n_l = n_tokens // LMK_S
        fwd += n_l * (CW - CODEC_K) * FWD_BITS // 8
        bwd += n_l * (CW - CODEC_K) * BWD_BITS // 8
    if LINK_K:   # capacity for the widest link at its own bits + 2-byte width header (+ 4-byte EDEN seed)
        fwd = n_tokens * (max((k if FWD_ECSQ > 0 else k * (FWD_LM or _fwd_bits(k, i)) // 8) for i, k in enumerate(LINK_K)) + 1 + 2) + 2
        bwd = n_tokens * max((k * _eden_bits(k) // 8 + 2) if (k in BWD_EDEN_W or k in BWD_EDEN1_W) else (k * _bwd_bits(k) // 8 + 1) for k in LINK_K) + (6 if (BWD_EDEN_W or BWD_EDEN1_W) else 2)
    return fwd, bwd, max(fwd, bwd) + (max(fwd, bwd) & 1)

def bytes_per_token():
    if LINK_K:   # average over the links of (k/2 + 3) fwd + (3k/8 + 1) bwd
        # the scored quantity: the busiest inbound wire = this rank's forward link + the next link's gradients
        f_ = [k * (FWD_LM or _fwd_bits(k, i)) / 8 + 3 for i, k in enumerate(LINK_K)]
        b_ = [(k * _eden_bits(k) / 8 + 2) if (k in BWD_EDEN_W or k in BWD_EDEN1_W) else k * _bwd_bits(k) / 8 + 1 for k in LINK_K]
        return max([b_[0]] + [f_[i] + (b_[i + 1] if i + 1 < len(LINK_K) else 0) for i in range(len(LINK_K))])
    n = TOK_PER_MSG if VQ_G else 1024   # VQ's per-message basis is amortized over a whole microbatch
    return sum(wire_bytes(n)[:2]) / n

def _rot(c: Tensor, inverse: bool = False) -> Tensor:
    """The fixed K x K rotation, applied to each K-wide chunk of the coordinates."""
    r = codec["rot"].T if inverse else codec["rot"]
    return (c.reshape(c.size(0), -1, CODEC_K) @ r).reshape(c.shape)

def _lmk_rows(N: int, T: int, device):
    """[N] bool over flattened tokens (row-major [rows, T]): which are landmarks."""
    return lmk_mask(T, device).repeat(N // T)

def _split(idx: Tensor, lm: Tensor):
    """[N, CW] quantizer indices -> (all tokens' first K, landmarks' remaining W - K), each flattened."""
    return idx[:, :CODEC_K].reshape(-1), idx[lm, CODEC_K:].reshape(-1)

def _merge(narrow: Tensor, extra: Tensor, lm: Tensor, N: int) -> Tensor:
    """Inverse of _split with float values; slots a narrow token never sent are exactly zero."""
    out = torch.zeros(N, CW, dtype=narrow.dtype, device=narrow.device)
    out[:, :CODEC_K] = narrow.reshape(N, CODEC_K)
    out[lm, CODEC_K:] = extra.reshape(-1, CW - CODEC_K)
    return out

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    K, N = CODEC_K, t.numel() // t.size(-1)
    if LMK_S:
        return _pack_lmk(t, backward)
    if VQ_G:
        return _pack_vq(t, backward)
    if LINK_K:
        return _pack_link(t, backward)
    c = torch.nan_to_num(t[..., :K].float()).reshape(N, K) @ codec["rot"]
    if not backward and FWD_QUANT == "absmax":   # deterministic, uniform grid over [-max, max]: no clipping,
        L = 2 ** FWD_BITS - 1                     # so the straight-through gradient is never a lie
        e = torch.ceil(4 * torch.log2(c.abs().amax(-1).clamp_min(1e-38))).clamp(-128, 127)
        idx = torch.round((c / torch.exp2(e / 4)[:, None] + 1) * (L / 2)).clamp(0, L)
        ids = torch.nan_to_num(t[..., K:K + 2].float()).reshape(N, 2).round().clamp(0, 255).to(torch.uint8)
        parts = [_pack_bits(idx, FWD_BITS), (e + 128).to(torch.uint8), ids.reshape(-1)]
        if SPARSE:
            parts.append(_pack_bits(torch.nan_to_num(t[..., K + 2:].float()).reshape(N, K).round().clamp(0, SPARSE - 1), IDX_BITS))
    elif not backward:   # deterministic Lloyd-Max on RMS-normalized coordinates
        e = torch.round(8 * torch.log2(c.square().mean(-1).sqrt().clamp_min(1e-30))).clamp(-128, 127)
        idx = torch.bucketize(c / torch.exp2(e / 8)[:, None], codec["fwd_bounds"])
        ids = torch.nan_to_num(t[..., K:K + 2].float()).reshape(N, 2).round().clamp(0, 255).to(torch.uint8)
        parts = [_pack_bits(idx, FWD_BITS), (e + 128).to(torch.uint8), ids.reshape(-1)]
    else:              # unbiased stochastic rounding on an absmax grid
        L = 2 ** BWD_BITS - 1
        e = torch.ceil(2 * torch.log2(c.abs().amax(-1).clamp_min(1e-38))).clamp(-128, 127)
        y = (c / torch.exp2(e / 2)[:, None] + 1) * (L / 2)
        idx = torch.floor(y + torch.rand_like(y)).clamp(0, L)
        parts = [_pack_bits(idx, BWD_BITS), (e + 128).to(torch.uint8)]
    payload = torch.cat(parts)
    out = torch.zeros(wire_bytes(N)[2], dtype=torch.uint8, device=t.device)
    out[:payload.numel()] = payload
    return out.view(torch.bfloat16), payload.numel()

def _link_width(t: Tensor) -> int:
    """This message's link width: the zero padding past it is exact on both legs (encode pads, decode slices)."""
    K, N = CODEC_K, t.numel() // t.size(-1)
    nz = torch.nan_to_num(t[..., :K].float()).reshape(N, K).ne(0).any(0).nonzero()
    k = int(nz.max()) + 1 if nz.numel() else 1
    return min(w for w in set(LINK_K) if w >= k)

########## per-message canonical Huffman for ECSQ symbols (forward wire) ##########
# payload: [u32 n][u16 m][m x (u8 symbol, u8 length)][u32 bit offset of every _HCH-th symbol][bitstream]
_HMAX, _HCH = 16, 512

def _huff_lengths(counts):
    import heapq
    syms = [i for i, c in enumerate(counts) if c > 0]
    if len(syms) == 1:
        return {syms[0]: 1}
    cnt = {s_: counts[s_] for s_ in syms}
    while True:
        heap = [(c, i, (s_,)) for i, (s_, c) in enumerate(cnt.items())]
        heapq.heapify(heap)
        depth, uid = {s_: 0 for s_ in cnt}, len(heap)
        while len(heap) > 1:
            c1, _, a = heapq.heappop(heap)
            c2, _, b = heapq.heappop(heap)
            for s_ in a + b:
                depth[s_] += 1
            heapq.heappush(heap, (c1 + c2, uid, a + b))
            uid += 1
        if max(depth.values()) <= _HMAX:
            return depth
        top = max(cnt.values())
        cnt = {s_: max(c, top >> (_HMAX - 2)) for s_, c in cnt.items()}

def _huff_canon(lengths):
    items = sorted(lengths.items(), key=lambda kv: (kv[1], kv[0]))
    codes, code, prev = {}, 0, items[0][1]
    for i, (s_, L) in enumerate(items):
        if i:
            code = (code + 1) << (L - prev)
        codes[s_] = (code, L)
        prev = L
    return codes

def huff_encode(sym: Tensor) -> Tensor:
    dev, n = sym.device, sym.numel()
    codes = _huff_canon(_huff_lengths(torch.bincount(sym.long(), minlength=256).tolist()))
    code_t, len_t = torch.zeros(256, dtype=torch.int64), torch.zeros(256, dtype=torch.int64)
    for s_, (c, L) in codes.items():
        code_t[s_], len_t[s_] = c, L
    code_t, len_t = code_t.to(dev), len_t.to(dev)
    L, C = len_t[sym.long()], code_t[sym.long()]
    start = torch.cumsum(L, 0) - L
    total = int((start[-1] + L[-1]).item())
    j = torch.arange(_HMAX, device=dev)
    bits = torch.zeros(((total + 7) // 8) * 8, dtype=torch.uint8, device=dev)
    for b0 in range(0, n, 1 << 20):
        Lb, Cb, Sb = L[b0:b0 + (1 << 20)], C[b0:b0 + (1 << 20)], start[b0:b0 + (1 << 20)]
        valid = j[None, :] < Lb[:, None]
        bit = (Cb[:, None] >> (Lb[:, None] - 1 - j[None, :]).clamp_min(0)) & 1
        bits[(Sb[:, None] + j[None, :])[valid]] = bit[valid].to(torch.uint8)
    stream = (bits.view(-1, 8) << torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)).sum(1).to(torch.uint8)
    offs = start[::_HCH].to(torch.int32).view(torch.uint8)
    table = torch.tensor([v for s_, (c, L_) in sorted(codes.items()) for v in (s_, L_)], dtype=torch.uint8, device=dev)
    head = torch.tensor([n & 255, (n >> 8) & 255, (n >> 16) & 255, (n >> 24) & 255, len(codes) & 255, len(codes) >> 8],
                        dtype=torch.uint8, device=dev)
    return torch.cat([head, table, offs, stream])

def huff_decode(p: Tensor, n_expect: int) -> Tensor:
    """Inverse of huff_encode. A payload that is not a valid message for n_expect symbols (the uninitialised recv
    buffer the pipeline feeds each stage once at start-up for shape inference) decodes to the zero symbol (127)."""
    dev = p.device
    zero = torch.full((n_expect,), 127, dtype=torch.uint8, device=dev)
    if p.numel() < 6:
        return zero
    h = p[:6].tolist()
    n, m = h[0] | h[1] << 8 | h[2] << 16 | h[3] << 24, h[4] | h[5] << 8
    if n != n_expect or not 1 <= m <= 256 or 6 + 2 * m + 4 * ((n + _HCH - 1) // _HCH) > p.numel():
        return zero
    tab = p[6:6 + 2 * m].view(-1, 2).tolist()
    if any(not 1 <= L <= _HMAX for _, L in tab) or len({s_ for s_, _ in tab}) != m:
        return zero
    o = 6 + 2 * m
    n_ch = (n + _HCH - 1) // _HCH
    posn = p[o:o + 4 * n_ch].clone().view(torch.int32).long()
    stream = p[o + 4 * n_ch:]
    lut_sym, lut_len = torch.zeros(1 << _HMAX, dtype=torch.uint8), torch.zeros(1 << _HMAX, dtype=torch.int64)
    for s_, (c, L) in _huff_canon({a: b for a, b in tab}).items():
        lo = c << (_HMAX - L)
        lut_sym[lo:lo + (1 << (_HMAX - L))], lut_len[lo:lo + (1 << (_HMAX - L))] = s_, L
    lut_sym, lut_len = lut_sym.to(dev), lut_len.to(dev)
    bits = ((stream[:, None] >> torch.arange(7, -1, -1, device=dev, dtype=torch.uint8)) & 1).reshape(-1).to(torch.int32)
    bits = torch.cat([bits, torch.zeros(_HMAX, dtype=torch.int32, device=dev)])
    keys = torch.zeros(bits.numel() - _HMAX + 1, dtype=torch.int32, device=dev)   # 16-bit window at every bit position
    for i in range(_HMAX):
        keys = keys * 2 + bits[i:i + keys.numel()]
    out = torch.zeros(n_ch, _HCH, dtype=torch.uint8, device=dev)
    lim = keys.numel() - 1
    for t_ in range(_HCH):
        k_ = keys[posn.clamp_max(lim)].long()
        out[:, t_] = lut_sym[k_]
        posn = posn + lut_len[k_]
    return out.reshape(-1)[:n]

def _pack_link(t: Tensor, backward: bool):
    """Graded-width wire: 1 header byte (the width k) | the usual absmax payload over k coordinates."""
    N = t.numel() // t.size(-1)
    k = _link_width(t)
    fb = _fwd_bits(k, codec.get("vq_cur")) if not backward else 0
    hdr = torch.tensor([k % 256, k // 256 + 16 * fb], dtype=torch.uint8, device=t.device)   # width (11 bits) | fwd bits (high nibble)
    if backward and (k in BWD_EDEN_W or k in BWD_EDEN1_W):   # EDEN: rotate by a fresh seeded Haar matrix, 4 (2) non-uniform levels, unbiased scale
        g_ = torch.nan_to_num(t[..., :k].float()).reshape(N, k)
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        R = _eden_rot(seed, k, t.device)
        y = g_ @ R
        n2 = g_.square().sum(-1)
        z = y * (k ** 0.5) * torch.rsqrt(n2.clamp_min(1e-30))[:, None]
        lev = torch.tensor(_eden_levels(k), device=t.device)
        idx = torch.bucketize(z, (lev[:-1] + lev[1:]) / 2)
        dot = (y * lev[idx]).sum(-1)
        scale = torch.where(n2 > 0, n2 / dot.clamp_min(1e-30), torch.zeros_like(n2)).to(torch.bfloat16)
        sb = torch.tensor([(seed >> (8 * i)) & 255 for i in range(4)], dtype=torch.uint8, device=t.device)
        parts = [hdr, sb, scale.view(torch.uint8), _pack_bits(idx, _eden_bits(k))]
        payload = torch.cat(parts)
        out = torch.zeros(wire_bytes(N)[2], dtype=torch.uint8, device=t.device)
        out[:payload.numel()] = payload
        return out.view(torch.bfloat16), payload.numel()
    c = torch.nan_to_num(t[..., :k].float()).reshape(N, k) @ codec["rot_k"][k]
    if not backward and FWD_LM:
        pos = torch.tensor(_LM_POS[FWD_LM], device=t.device)
        lev = torch.cat([-pos.flip(0), pos])
        e = torch.round(4 * torch.log2(c.square().mean(-1).sqrt().clamp_min(1e-38))).clamp(-128, 127)
        idx = torch.bucketize(c / torch.exp2(e / 4)[:, None], (lev[:-1] + lev[1:]) / 2)
        ids = torch.nan_to_num(t[..., CODEC_K:CODEC_K + 2].float()).reshape(N, 2).round().clamp(0, 255).to(torch.uint8)
        parts = [hdr, _pack_bits(idx, FWD_LM), (e + 128).to(torch.uint8), ids.reshape(-1)]
        payload = torch.cat(parts)
        out = torch.zeros(wire_bytes(N)[2], dtype=torch.uint8, device=t.device)
        out[:payload.numel()] = payload
        return out.view(torch.bfloat16), payload.numel()
    if not backward and FWD_ECSQ > 0:
        e = torch.round(4 * torch.log2(c.square().mean(-1).sqrt().clamp_min(1e-38))).clamp(-128, 127)
        idx = torch.round(c / (torch.exp2(e / 4)[:, None] * FWD_ECSQ)).clamp(-127, 127)
        ids = torch.nan_to_num(t[..., CODEC_K:CODEC_K + 2].float()).reshape(N, 2).round().clamp(0, 255).to(torch.uint8)
        parts = [hdr, (e + 128).to(torch.uint8), ids.reshape(-1), huff_encode((idx + 127).to(torch.uint8).reshape(-1))]
        payload = torch.cat(parts)
        out = torch.zeros(wire_bytes(N)[2], dtype=torch.uint8, device=t.device)
        out[:payload.numel()] = payload
        return out.view(torch.bfloat16), payload.numel()
    if not backward:
        L = 2 ** fb - 1
        e = torch.ceil(4 * torch.log2(c.abs().amax(-1).clamp_min(1e-38))).clamp(-128, 127)
        idx = torch.round((c / torch.exp2(e / 4)[:, None] + 1) * (L / 2)).clamp(0, L)
        ids = torch.nan_to_num(t[..., CODEC_K:CODEC_K + 2].float()).reshape(N, 2).round().clamp(0, 255).to(torch.uint8)
        parts = [hdr, _pack_bits(idx, fb), (e + 128).to(torch.uint8), ids.reshape(-1)]
    else:
        bb = _bwd_bits(k)
        L = 2 ** bb - 1
        e = torch.ceil(2 * torch.log2(c.abs().amax(-1).clamp_min(1e-38))).clamp(-128, 127)
        y = (c / torch.exp2(e / 2)[:, None] + 1) * (L / 2)
        idx = torch.floor(y + torch.rand_like(y)).clamp(0, L)
        parts = [hdr, _pack_bits(idx, bb), (e + 128).to(torch.uint8)]
    payload = torch.cat(parts)
    out = torch.zeros(wire_bytes(N)[2], dtype=torch.uint8, device=t.device)
    out[:payload.numel()] = payload
    return out.view(torch.bfloat16), payload.numel()

def _unpack_link(payload: Tensor, meta, backward: bool):
    shape, dtype = meta
    N = math.prod(shape[:-1])
    buf = payload.contiguous().view(torch.uint8)
    k = int(buf[0]) + 256 * (int(buf[1]) % 16)
    fb = int(buf[1]) // 16
    buf = buf[2:]
    out = torch.zeros(N, WIRE_W, dtype=torch.float32, device=payload.device)
    if k not in LINK_K or (not backward and not 1 <= fb <= 8):   # not a real message (start-up shape inference on an empty buffer)
        return out.to(dtype).view(shape)
    if backward and (k in BWD_EDEN_W or k in BWD_EDEN1_W):
        seed = sum(int(v) << (8 * i) for i, v in enumerate(buf[:4].tolist()))
        R = _eden_rot(seed, k, payload.device)
        scale = buf[4:4 + 2 * N].clone().view(torch.bfloat16).float()
        eb = _eden_bits(k)
        idx = _unpack_bits(buf[4 + 2 * N:4 + 2 * N + N * k * eb // 8], eb).long().reshape(N, k)
        lev = torch.tensor(_eden_levels(k), device=payload.device)
        out[:, :k] = (lev[idx] * scale[:, None]) @ R.T
        return out.to(dtype).view(shape)
    if not backward and FWD_LM:
        pos = torch.tensor(_LM_POS[FWD_LM], device=payload.device)
        lev = torch.cat([-pos.flip(0), pos])
        nb = N * k * FWD_LM // 8
        idx = _unpack_bits(buf[:nb], FWD_LM).long().reshape(N, k)
        scale = torch.exp2((buf[nb:nb + N].float() - 128) / 4)
        out[:, :k] = (lev[idx] * scale[:, None]) @ codec["rot_k"][k].T
        out[:, CODEC_K:CODEC_K + 2] = buf[nb + N:nb + 3 * N].reshape(N, 2).float()
        return out.to(dtype).view(shape)
    if not backward and FWD_ECSQ > 0:
        scale = torch.exp2((buf[:N].float() - 128) / 4) * FWD_ECSQ
        out[:, CODEC_K:CODEC_K + 2] = buf[N:3 * N].reshape(N, 2).float()
        idx = huff_decode(buf[3 * N:], N * k).float().reshape(N, k) - 127
        out[:, :k] = (idx * scale[:, None]) @ codec["rot_k"][k].T
        return out.to(dtype).view(shape)
    bits = _bwd_bits(k) if backward else fb
    L = 2 ** bits - 1
    nb = N * k * bits // 8
    idx = _unpack_bits(buf[:nb], bits).float().reshape(N, k)
    scale = torch.exp2((buf[nb:nb + N].float() - 128) / (2 if backward else 4))
    out[:, :k] = ((idx * (2 / L) - 1) * scale[:, None]) @ codec["rot_k"][k].T
    if not backward:
        out[:, CODEC_K:CODEC_K + 2] = buf[nb + N:nb + 3 * N].reshape(N, 2).float()
    return out.to(dtype).view(shape)

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    K, N = CODEC_K, math.prod(shape[:-1])
    if LMK_S:
        return _unpack_lmk(payload, meta, backward)
    if VQ_G:
        return _unpack_vq(payload, meta, backward)
    if LINK_K:
        return _unpack_link(payload, meta, backward)
    buf =payload.contiguous().view(torch.uint8)
    out = torch.zeros(N, WIRE_W, dtype=torch.float32, device=payload.device)
    if not backward:
        nb = N * K * FWD_BITS // 8
        idx = _unpack_bits(buf[:nb], FWD_BITS)
        if FWD_QUANT == "absmax":
            L = 2 ** FWD_BITS - 1
            scale = torch.exp2((buf[nb:nb + N].float() - 128) / 4)
            vals = (idx.float().reshape(N, K) * (2 / L) - 1) * scale[:, None]
        else:
            scale = torch.exp2((buf[nb:nb + N].float() - 128) / 8)
            vals = codec["fwd_levels"][idx].reshape(N, K) * scale[:, None]
        out[:, :K] = vals @ codec["rot"].T
        out[:, K:K + 2] = buf[nb + N:nb + 3 * N].reshape(N, 2).float()
        if SPARSE:
            out[:, K + 2:] = _unpack_bits(buf[nb + 3 * N:nb + 3 * N + N * K * IDX_BITS // 8], IDX_BITS).float().reshape(N, K)
    else:
        L = 2 ** BWD_BITS - 1
        nb = N * K * BWD_BITS // 8
        idx = _unpack_bits(buf[:nb], BWD_BITS).float().reshape(N, K)
        scale = torch.exp2((buf[nb:nb + N].float() - 128) / 2)
        out[:, :K] = ((idx * (2 / L) - 1) * scale[:, None]) @ codec["rot"].T
    return out.to(dtype).view(shape)

def _pack_vq(t: Tensor, backward: bool):
    """VQ wire. Forward: N*G code bytes | N bf16 gains | N*2 token-id bytes.
    Backward, exact: the 1024-d gradient in bf16. Backward, rank r: top-r right singular basis B of this
    microbatch's gradient matrix (eigh of the 1024x1024 Gram), sent once in bf16; coefficients fitted against
    the DECODED basis, column-normalized (r fp32 scales), then per-token absmax + unbiased stochastic rounding."""
    D, N = MODEL_DIM, t.numel() // t.size(-1)
    if not backward:
        idx = torch.nan_to_num(t[..., D + 2:D + 2 + VQ_G].float()).reshape(-1).round().clamp(0, VQ_N - 1).to(torch.uint8)
        gain = t[..., D + 2 + VQ_G].reshape(-1).to(torch.bfloat16).contiguous().view(torch.uint8)
        ids = torch.nan_to_num(t[..., D:D + 2].float()).reshape(-1).round().clamp(0, 255).to(torch.uint8)
        parts = [idx, gain, ids]
    else:
        g = torch.nan_to_num(t[..., :D].float()).reshape(N, D)
        if not VQ_BWD_R:
            parts = [g.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)]
        else:
            r, L = VQ_BWD_R, 2 ** BWD_BITS - 1
            evec = torch.linalg.eigh(g.T @ g)[1][:, -r:]                       # [D, r] top-r right singular vectors
            Bw = evec.to(torch.bfloat16)
            Bf = Bw.float()
            Z = torch.linalg.solve(Bf.T @ Bf, (g @ Bf).T).T                    # [N, r] least squares vs the decoded basis
            sig = Z.square().mean(0).sqrt().clamp_min(1e-30)                   # [r]
            Zn = Z / sig
            e = torch.ceil(2 * torch.log2(Zn.abs().amax(-1).clamp_min(1e-38))).clamp(-128, 127)
            y = (Zn / torch.exp2(e / 2)[:, None] + 1) * (L / 2)
            qi = torch.floor(y + torch.rand_like(y)).clamp(0, L)
            parts = [Bw.contiguous().view(torch.uint8).reshape(-1), sig.contiguous().view(torch.uint8).reshape(-1),
                     _pack_bits(qi, BWD_BITS), (e + 128).to(torch.uint8)]
    payload = torch.cat(parts)
    out = torch.zeros(wire_bytes(N)[2], dtype=torch.uint8, device=t.device)
    out[:payload.numel()] = payload
    return out.view(torch.bfloat16), payload.numel()

def _unpack_vq(payload: Tensor, meta, backward: bool):
    shape, dtype = meta
    D, N = MODEL_DIM, math.prod(shape[:-1])
    buf = payload.contiguous().view(torch.uint8)
    out = torch.zeros(N, WIRE_W, dtype=torch.float32, device=payload.device)
    if not backward:
        G = VQ_G
        idx = buf[:N * G].long().reshape(N, G)
        gain = buf[N * G:N * G + 2 * N].view(torch.bfloat16).float()
        C = codec["vq_C"][codec["vq_cur"]]
        q = C[torch.arange(G, device=buf.device)[None, :], idx]               # [N, G, d]
        out[:, :D] = q.reshape(N, D) * gain[:, None] + codec["vq_mu"][codec["vq_cur"]]
        out[:, D:D + 2] = buf[N * G + 2 * N:N * G + 4 * N].reshape(N, 2).float()
        out[:, D + 2:D + 2 + G] = idx.float()
        out[:, D + 2 + G] = gain
    elif not VQ_BWD_R:
        out[:, :D] = buf[:N * D * 2].view(torch.bfloat16).float().reshape(N, D)
    else:
        r, L = VQ_BWD_R, 2 ** BWD_BITS - 1
        o = D * r * 2
        Bf = buf[:o].view(torch.bfloat16).float().reshape(D, r)
        sig = buf[o:o + 4 * r].view(torch.float32)
        o += 4 * r
        nb = N * r * BWD_BITS // 8
        qi = _unpack_bits(buf[o:o + nb], BWD_BITS).float().reshape(N, r)
        scale = torch.exp2((buf[o + nb:o + nb + N].float() - 128) / 2)
        Z = (qi * (2 / L) - 1) * scale[:, None] * sig
        out[:, :D] = Z @ Bf.T
    return out.to(dtype).view(shape)

def _pack_lmk(t: Tensor, backward: bool):
    """Landmark wire: every token's first K rotated coordinates, then the landmarks' other W - K, then one
    scale byte per token (absmax over the slots it uses), then (forward) the 2-byte token ids. Same
    quantizers as the dense wire: deterministic absmax forward, unbiased stochastic absmax backward."""
    N, T = t.numel() // t.size(-1), t.size(-2)
    lm = _lmk_rows(N, T, t.device)
    keep = (torch.arange(CW, device=t.device) < CODEC_K)[None] | lm[:, None]
    c = _rot(torch.nan_to_num(t[..., :CW].float()).reshape(N, CW) * keep)   # a narrow lane's slots past K are not sent
    bits = BWD_BITS if backward else FWD_BITS
    L, q = 2 ** bits - 1, (2 if backward else 4)
    e = torch.ceil(q * torch.log2(c.abs().amax(-1).clamp_min(1e-38))).clamp(-128, 127)
    y = (c / torch.exp2(e / q)[:, None] + 1) * (L / 2)
    idx = (torch.floor(y + torch.rand_like(y)) if backward else torch.round(y)).clamp(0, L)
    n_idx, x_idx = _split(idx, lm)
    parts = [_pack_bits(n_idx, bits), _pack_bits(x_idx, bits), (e + 128).to(torch.uint8)]
    if not backward:
        parts.append(torch.nan_to_num(t[..., CW:CW + 2].float()).reshape(-1).round().clamp(0, 255).to(torch.uint8))
    payload = torch.cat(parts)
    out = torch.zeros(wire_bytes(N)[2], dtype=torch.uint8, device=t.device)
    out[:payload.numel()] = payload
    return out.view(torch.bfloat16), payload.numel()

def _unpack_lmk(payload: Tensor, meta, backward: bool):
    shape, dtype = meta
    N, T = math.prod(shape[:-1]), shape[-2]
    lm = _lmk_rows(N, T, payload.device)
    buf = payload.contiguous().view(torch.uint8)
    bits = BWD_BITS if backward else FWD_BITS
    L, q = 2 ** bits - 1, (2 if backward else 4)
    nb_n, nb_x = N * CODEC_K * bits // 8, int(lm.sum()) * (CW - CODEC_K) * bits // 8
    o = nb_n + nb_x
    scale = torch.exp2((buf[o:o + N].float() - 128) / q)
    vn = (_unpack_bits(buf[:nb_n], bits).float().reshape(N, CODEC_K) * (2 / L) - 1) * scale[:, None]
    vx = (_unpack_bits(buf[nb_n:o], bits).float().reshape(-1, CW - CODEC_K) * (2 / L) - 1) * scale[lm][:, None]
    out = torch.zeros(N, WIRE_W, dtype=torch.float32, device=payload.device)
    out[:, :CW] = _rot(_merge(vn, vx, lm, N), inverse=True)
    if not backward:
        out[:, CW:CW + 2] = buf[o + N:o + 3 * N].reshape(N, 2).float()
    return out.to(dtype).view(shape)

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
#      Weight stash + fused LM head    #
########################################

class _StashedCore(torch.autograd.Function):
    """Runs a stage's parameterized core without keeping its graph. Saves only the input and
    the weight version; backward recomputes under exactly that version (PipeDream-style
    weight stashing), so optimizer steps may land while microbatches are still in flight."""

    @staticmethod
    def forward(ctx, stage, x, *params):
        ctx.stage, ctx.version, ctx.x = stage, stage.version, x.detach()
        ctx.aux = (stage.aux_y, stage.aux_lam) if (stage.aux_y is not None and stage.aux_lam > 0) else None
        stage.inflight[stage.version] += 1
        with torch.no_grad():
            return stage.core_c(x)

    @staticmethod
    def backward(ctx, g):
        stage, v = ctx.stage, ctx.version
        params = stage.core_params
        swap = v != stage.version
        if swap:
            live = [p.detach().clone() for p in params]
            with torch.no_grad():
                for p, s in zip(params, stage.snapshots[v]):
                    p.copy_(s)
        x = ctx.x
        with torch.enable_grad():
            xin = x.detach().requires_grad_(x.is_floating_point())
            wrt = ([xin] if xin.requires_grad else []) + params
            if ctx.aux is None:
                out = stage.core_c(xin)
                grads = torch.autograd.grad(out, wrt, g, allow_unused=True)
            else:   # the stage's own next-token loss joins the gradient from downstream, locally
                y, lam = ctx.aux
                out, aux = stage.core_aux(xin, y)
                stage.aux_last = aux.detach() / y.numel()
                grads = torch.autograd.grad([out, aux], wrt, [g, torch.tensor(lam, dtype=aux.dtype, device=aux.device)],
                                            allow_unused=True)
        if swap:
            with torch.no_grad():
                for p, s in zip(params, live):
                    p.copy_(s)
        stage.inflight[v] -= 1
        if stage.inflight[v] == 0:
            stage.inflight.pop(v)
            stage.snapshots.pop(v, None)
        gx = grads[0] if xin.requires_grad else None
        return (None, gx, *grads[len(wrt) - len(params):])

def _head_chunk_grad(x, w, b, tgt):
    if SOFTCAP_SIG:   # logits = 30 * sigmoid(z / 7.5); d/dz = 4 * s * (1 - s)
        z = (x @ w.T + b).float()
        sg = torch.sigmoid(z / 7.5)
        zc = 30.0 * sg
        lse = torch.logsumexp(zc, dim=-1)
        loss = (lse - zc.gather(1, tgt[:, None]).squeeze(1)).sum()
        p = torch.exp(zc - lse[:, None])
        p = p.scatter_add(1, tgt[:, None], torch.full_like(tgt[:, None], -1, dtype=p.dtype))
        dz = (p * 4.0 * sg * (1 - sg)).to(x.dtype)
        return loss, dz @ w, dz.T @ x, dz.float().sum(0)
    z = (x @ w.T + b).float()
    u = torch.rsqrt(z * z + SOFTCAP * SOFTCAP)
    zc = SOFTCAP * z * u   # softcap, as in the baseline: c * z / sqrt(z^2 + c^2)
    lse = torch.logsumexp(zc, dim=-1)
    loss = (lse - zc.gather(1, tgt[:, None]).squeeze(1)).sum()
    p = torch.exp(zc - lse[:, None])
    p = p.scatter_add(1, tgt[:, None], torch.full_like(tgt[:, None], -1, dtype=p.dtype))
    dz = (p * (SOFTCAP ** 3) * u * u * u).to(x.dtype)
    return loss, dz @ w, dz.T @ x, dz.float().sum(0)

def _head_chunk_loss(x, w, b, tgt):
    if SOFTCAP_SIG:
        zc = 30.0 * torch.sigmoid((x @ w.T + b).float() / 7.5)
        return (torch.logsumexp(zc, dim=-1) - zc.gather(1, tgt[:, None]).squeeze(1)).sum()
    z = (x @ w.T + b).float()
    zc = SOFTCAP * z * torch.rsqrt(z * z + SOFTCAP * SOFTCAP)
    return (torch.logsumexp(zc, dim=-1) - zc.gather(1, tgt[:, None]).squeeze(1)).sum()

head_chunk_grad = maybe_compile(_head_chunk_grad)
head_chunk_loss = maybe_compile(_head_chunk_loss)

class _HeadLoss(torch.autograd.Function):
    """Summed softcapped cross-entropy of x @ W.T + b, computed chunk by chunk. Gradients are
    produced during forward (the last stage always runs backward right after), so the
    [tokens x vocab] logits never exist all at once."""

    @staticmethod
    def forward(ctx, x, w, b, tgt):
        wb, bb = w.to(x.dtype), b.to(x.dtype)
        gx = torch.empty_like(x)
        gw = torch.zeros(w.shape, dtype=torch.float32, device=x.device)
        gb = torch.zeros(b.shape, dtype=torch.float32, device=x.device)
        loss = torch.zeros((), dtype=torch.float32, device=x.device)
        C = min(LOSS_CHUNK, x.size(0))
        for s in range(0, x.size(0), C):
            l, gxc, gwc, gbc = head_chunk_grad(x[s:s + C], wb, bb, tgt[s:s + C])
            loss += l
            gx[s:s + C] = gxc
            gw += gwc
            gb += gbc
        ctx.save_for_backward(gx, gw, gb)
        return loss

    @staticmethod
    def backward(ctx, g):
        gx, gw, gb = ctx.saved_tensors
        return gx * g.to(gx.dtype), gw * g, gb * g, None

def head_loss(x, w, b, tgt):
    if torch.is_grad_enabled() and x.requires_grad:
        return _HeadLoss.apply(x, w, b, tgt)
    wb, bb = w.to(x.dtype), b.to(x.dtype)
    C = min(LOSS_CHUNK, x.size(0))
    return sum(head_chunk_loss(x[s:s + C], wb, bb, tgt[s:s + C]) for s in range(0, x.size(0), C))


########################################
#           Pipeline stages            #
########################################

def doc_window_mask(tok):
    """tok: [1, S] ids of one contiguous context -> BlockMask (causal & same document & q - kv < window)."""
    assert tok.size(0) == 1, "DOCWIN expects one context per microbatch (CTX_ROWS = rows per microbatch)"
    docs = (tok[0] == 50256).cumsum(0)
    win = codec["attn_win"]
    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (docs[q_idx] == docs[kv_idx]) & (q_idx - kv_idx < win)
    S = tok.size(1)
    return create_block_mask(mask_mod, None, None, S, S, device=tok.device, _compile=True)

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.stage_index = stage_index
        if ANCHOR_ALL:
            if self.is_last and TIE_HEAD:
                self.anorm = gpt.anorm
            else:
                self.tok = gpt.tok[stage_index]
            if BOUNDARY_NORM == 1 and not self.is_first:
                self.dgain = gpt.dgain[stage_index - 1]
            if BOUNDARY_NORM == 2 and not self.is_last:
                self.ualpha = gpt.ualpha[stage_index]
        elif self.is_first:
            self.embed, self.norm1 = gpt.embed, gpt.norm1
        else:
            if SUBSPACE:
                pass         # decoder is the fixed U
            elif CODEC_TIED:   # the previous stage's encoder, set by the caller; a plain list so it is not registered here
                self._dec_src = [None]
            else:
                self.dec = gpt.dec[stage_index - 1]
            if ANCHOR_R:
                self.tok = gpt.tok[stage_index - 1]
            if BOUNDARY_NORM == 1:
                self.dgain = gpt.dgain[stage_index - 1]
        if TOKSHIFT:
            self.tshift = gpt.tshift[stage_index]
        if CTXA:
            self.ctab = gpt.ctab[stage_index]
        if EMBED_FULL and stage_index == 0:
            self.embed_full = gpt.embed_full
        if INDUCT:
            self.tinduct = gpt.tinduct[stage_index]
        if NGH:
            self.tngh = gpt.tngh[stage_index]
        if CENTER:
            if not self.is_last:
                self.cbias = gpt.cbias[stage_index]
            if not self.is_first:
                self.rbias = gpt.rbias[stage_index - 1]
        _r = stage_blocks(stage_index)
        self.block = gpt.blocks[_r.start] if (BPS == 1 and not BPS_LIST) else StageStack(gpt.blocks[_r.start:_r.stop])
        if BACKOUT and self.is_last:
            self.bout = nn.Parameter(torch.zeros(1))
        if MAPL:
            if not self.is_last:
                self.mapl_A = gpt.mapl_A[stage_index]
            if not self.is_first:
                self._mapl_dec = [gpt.mapl_A[stage_index - 1]]   # plain list: not registered on the receiver
        if LOCAL_W and stage_index in LOCAL_STAGES:
            self.block.attn.local_w = LOCAL_W
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        elif not SUBSPACE and not ANCHOR_ALL:
            self.enc = gpt.enc[stage_index]
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, WIRE_W), torch.bfloat16)
        # weight-stash bookkeeping (see _StashedCore)
        self.version = 0
        self.inflight = defaultdict(int)
        self.aux_y, self.aux_lam, self.aux_last = None, 0.0, None   # set per microbatch by the schedule when AUX_W > 0
        self.snapshots = {}
        self.register_buffer("wgate", torch.ones(LOOP), persistent=False)   # per-pass blend weight (architecture warm-up)

    def set_warm(self, step):
        """Blend weight of each of this stage's block passes at `step` (1 = normal block, 0 = identity)."""
        if not WARM_MODE:
            return
        ramp = lambda t0: min(1.0, max(0.0, (step - t0) / max(1, WARM_RAMP)))
        w = []
        for i in range(LOOP):
            t0 = None
            if WARM_MODE == "loop" and i >= 1:
                t0 = WARM_STEPS
            elif WARM_MODE == "stage" and self.stage_index % 2 == 1:
                t0 = WARM_STEPS * (1 if self.stage_index in (1, 5) else 2)
            elif WARM_MODE == "both" and i >= 1:
                t0 = WARM_STEPS * (1 if self.stage_index % 2 == 0 else 2)
            w.append(1.0 if t0 is None else ramp(t0))
        self.wgate.copy_(torch.tensor(w))

    def _passes(self, h):
        if RECIRC:
            h0, s = h, self.block(h)
            n0 = h0.float().norm(dim=-1, keepdim=True)
            for _ in range(LOOP - 1):
                f = s.float() * (n0 / s.float().norm(dim=-1, keepdim=True).clamp_min(1e-6))
                m = ((1 - RC_ALPHA) * h0.float() + RC_ALPHA * f).to(h0.dtype)
                s = self.block(h0, kv=m)
            return s
        bm = getattr(self, "_bm", None)
        tok = getattr(self, "_tok", None) if VE_LAYERS else None
        for i in range(LOOP_LAST if (LOOP_LAST and self.is_last) else LOOP):
            h = torch.lerp(h, self.block(h), self.wgate[i].to(h.dtype)) if WARM_MODE else self.block(h, bm=bm, tok=tok)
        return h

    def decoder(self):
        if MAPL and not self.is_first:   # the receiver's copy of the sender's basis (no gradient: the sender owns it)
            k = LINK_K[self.stage_index - 1] if LINK_K else CODEC_K
            return self._mapl_dec[0].detach()[:, :k].mT
        if LINK_K and not self.is_first:
            return codec["U"][:, :LINK_K[self.stage_index - 1]].mT
        if SUBSPACE or ANCHOR_ALL:
            return codec["U"].mT
        return self._dec_src[0].mT if CODEC_TIED else self.dec

    def encoder(self):
        if VQ_G:   # VQ: encode() takes this stage's outbound boundary index instead of a matrix
            return self.stage_index
        if MAPL and not self.is_last:
            return self.mapl_A[:, :LINK_K[self.stage_index]] if LINK_K else self.mapl_A
        if LINK_K and not self.is_last:
            return codec["U"][:, :LINK_K[self.stage_index]]
        return codec["U"] if SUBSPACE or ANCHOR_ALL else self.enc

    def setup(self):
        tied = [self._dec_src[0]] if CODEC_TIED and not SUBSPACE and not ANCHOR_ALL and not self.is_first else []
        self.core_params = [p for p in self.parameters()] + tied if not self.is_last else None
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
        if hasattr(torch._dynamo.config, 'recompile_limit'):
            torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)
        torch._dynamo.config.accumulated_cache_size_limit = max(getattr(torch._dynamo.config, 'accumulated_cache_size_limit', 256), 4096)
        self.core_c = maybe_compile(self.core)
        self.trunk_c = maybe_compile(self.trunk)
        self._kg_on = bool(KEEP_GRAPH) and not self.is_last and self.stage_index not in KEEP_GRAPH_SKIP
        if self._kg_on:
            self._kg_names = [n for n, _ in self.named_parameters()]
            self._kg_live = dict(self.named_parameters())
            self._kg_ver, self._kg_w = None, None
            stage_ref = self
            def _core_fn(pdict, x):
                return _kg_call(stage_ref, pdict, x)
            self._kg_fn = maybe_compile(_core_fn)

    def trunk(self, x):
        """decode + block (+ final norm on the last stage) -> residual stream, token ids."""
        if self.is_first:
            tokens = x.long()
            if ANCHOR_ALL:   # fixed code + this stage's learned token table
                h = token_anchor(tokens)
                h = h + self.learned_anchor(tokens, h)
                if EMBED_FULL:   # full learned input embedding (rms-normed, as in the record)
                    e = self.embed_full(tokens)
                    h = h + F.rms_norm(e, (e.size(-1),)).type_as(h)
            elif EMBED_SUB:   # learned K-dim embedding lifted into U, on top of the fixed anchor
                e = self.embed(x)
                h = token_anchor(tokens) + e @ codec["U"].mT.type_as(e)
            else:
                h = token_anchor(tokens) + self.norm1(self.embed(x))
        elif PAIR:
            h, tokens = decode(x, self.decoder(), getattr(self, "dgain", None))
            a_full = self.learned_anchor(tokens, h)
            if self.is_last:   # expand: position 2p+1 uses pair p, position 2p uses pair p-1 (pair p would contain its target)
                deep = h - token_anchor(tokens).type_as(h)
                B, T, D = deep.shape
                cr = max(1, CTX_ROWS)
                odd = deep.reshape(B // cr, T * cr, D)[:, 1::2]
                prev = torch.cat([torch.zeros_like(odd[:, :1]), odd[:, :-1]], 1)
                h = torch.stack([prev, odd], 2).reshape(B, T, D) + token_anchor(tokens).type_as(h) + a_full
            else:              # a middle stage works on the pair states only
                h = (h + a_full)[:, 1::2]
        else:
            h, tokens = decode(x, self.decoder(), getattr(self, "dgain", None))
            if CENTER:
                dec = self.decoder()
                h = h + self.rbias[:dec.size(0)].type_as(h) @ dec.type_as(h)
            h = h + self.learned_anchor(tokens, h)
        if X0MIX:   # local x0 = normed (fixed code + this stage's tables [+ the full embedding on stage 0])
            if self.is_first:
                x0 = h
            else:
                x0 = token_anchor(tokens).type_as(h) + self.learned_anchor(tokens, h)
            x0 = F.rms_norm(x0, (x0.size(-1),))
            if CTX_ROWS > 1:
                B_, T_, D_ = x0.shape
                x0 = x0.reshape(B_ // CTX_ROWS, T_ * CTX_ROWS, D_)
            X0_CUR["x0"] = x0
        if VE_LAYERS:   # the ids, laid out like the attention context (rows of one context joined)
            self._tok = tokens.reshape(-1, tokens.size(-1) * max(1, CTX_ROWS)) if CTX_ROWS > 1 else tokens
        if DOCWIN:   # one flex-attention block mask per context: causal, same document, inside the current window
            self._bm = doc_window_mask(tokens.reshape(-1, tokens.size(-1) * max(1, CTX_ROWS)))
        h_entry = h if (self.is_last and BACKOUT) else None
        if CTX_ROWS > 1:   # consecutive rows are contiguous text: let attention see across them
            B, T, D = h.shape
            h = self._passes(h.reshape(B // CTX_ROWS, T * CTX_ROWS, D)).reshape(B, T, D)
        else:
            h = self._passes(h)
        X0_CUR["x0"] = None
        if self.is_last and BACKOUT:
            h = h - self.bout.type_as(h) * h_entry
        if self.is_last:
            h = self.norm2(h)
        return h, tokens

    def learned_anchor(self, tokens, like):
        """What this stage knows about each token on its own: added on entry, subtracted before the wire."""
        if ANCHOR_ALL:
            a = self._table(tokens, like)
            if CTXA:   # local context (bigram / trigram ending here), hashed into this stage's vocab-row table
                a = a + self._ctx(tokens, like)
            if TOKSHIFT:   # the same table at the previous tokens of the row, each through its own per-dim gate
                gates = self.tshift.view(TOKSHIFT, -1).type_as(like)
                for i in range(1, TOKSHIFT + 1):
                    a = a + self._table(F.pad(tokens[..., :-i], (i, 0)), like) * gates[i - 1]
            if NGH:      # what followed this n-gram most recently anywhere in the training text seen so far
                gates = self.tngh.view(len(NGH), -1).type_as(like)
                for o, (cand, has) in enumerate(ngh_lookup(tokens)):
                    a = a + self._table(cand, like) * gates[o] * has.unsqueeze(-1).type_as(like)
            if INDUCT:   # what followed the last occurrence of this token (and of this token pair) in the context
                gates = self.tinduct.view(INDUCT, -1).type_as(like)
                for o in range(1, INDUCT + 1):
                    cand, has = induction_candidates(tokens, max(1, CTX_ROWS), o)
                    a = a + self._table(cand, like) * gates[o - 1] * has.unsqueeze(-1).type_as(like)
            return a
        if not ANCHOR_R or self.is_first:
            return 0
        return (F.embedding(tokens, self.tok.type_as(like)) @ codec["anchor_P"].type_as(like))

    def _ctx(self, tokens, like):
        V = self.ctab.size(0)
        t0 = tokens.long()
        t1 = F.pad(t0[..., :-1], (1, 0), value=VOCAB_SIZE)
        t2 = F.pad(t1[..., :-1], (1, 0), value=VOCAB_SIZE)
        e = 0
        for j, (m1, m2, m3) in enumerate(((1000003, 999983, 0), (998244353 % 4093033, 1234577, 0),
                                          (1000003, 999983, 9999991), (2654435761 % 4093033, 40503, 7777777))):
            key = (t0 * m1 + t1 * m2 + (t2 * m3 if m3 else 0) + 97 * j) % V
            e = e + F.embedding(key, self.ctab.type_as(like))
        return e @ codec["ctx_P"][self.stage_index].type_as(like)

    def _table(self, tokens, like):
        if self.is_last and TIE_HEAD:
            return self.anorm(F.embedding(tokens, self.proj.weight.type_as(like)))
        return F.embedding(tokens, self.tok.type_as(like)) @ codec["anchor_P"][self.stage_index][:self.tok.size(1)].type_as(like)

    def core_aux(self, x, y):
        """core() plus this stage's local next-token loss: rmsnorm(h) -> r dims via its fixed lift P_s -> logits
        through its own token table (V x r). Zero new parameters; summed over tokens like the main loss."""
        h, tokens = self.trunk(x)
        a = self.learned_anchor(tokens, h)
        out = encode(h, tokens, self.encoder(), None if isinstance(a, int) else a)
        hr = F.rms_norm(h, (h.size(-1),)) @ codec["anchor_P"][self.stage_index][:self.tok.size(1)].T.type_as(h)
        zero_b = torch.zeros(self.tok.size(0), dtype=hr.dtype, device=hr.device)
        aux = head_loss(hr.flatten(0, 1), self.tok, zero_b, y.reshape(-1))
        return out, aux

    def core(self, x):
        if PAIR:
            return self._pair_core(x)
        h, tokens = self.trunk(x)
        a = self.learned_anchor(tokens, h)
        if BOUNDARY_NORM == 2:   # carry = the coordinates this stage received (none on stage 0)
            carry = None if self.is_first else x[..., :CODEC_K].type_as(h)
            return encode(h, tokens, self.encoder(), None if isinstance(a, int) else a, carry, self.ualpha)
        return encode(h, tokens, self.encoder(), None if isinstance(a, int) else a, center=getattr(self, "cbias", None))

    def _pair_core(self, x):
        """Pair Hourglass sender: only odd positions (the state after each pair's 2nd token) carry coordinates;
        every position keeps its token id so the receiver's local tables see all tokens."""
        h, tokens = self.trunk(x)
        if self.is_first:
            out = encode(h, tokens, self.encoder(), self.learned_anchor(tokens, h))
            keep = torch.ones(out.size(1), out.size(2), dtype=out.dtype, device=out.device)
            keep[0::2, :CW] = 0
            return out * keep
        tb = tokens[:, 1::2]
        o = encode(h, tb, self.encoder(), self.learned_anchor(tokens, h)[:, 1::2])
        B = tokens.size(0)
        ids = torch.stack([tokens // 256, tokens % 256], dim=-1).to(o.dtype)
        full = torch.stack([torch.zeros_like(o), o], 2).reshape(B, tokens.size(1), o.size(-1))
        full = torch.cat([full[..., :CW], ids, full[..., CW + 2:]], -1)
        return full

    @torch.no_grad()
    def tail_ema_update(self, step, train_steps):
        """EMA of every non-embedding parameter over the last 17% of training (track-3 Tail-EMA)."""
        if not TAIL_EMA or step + 1 < int(2400 / 2900 * train_steps):
            return
        tau = 150 / 2900 * train_steps
        if not hasattr(self, "_ema"):
            self._ema = {n: p.detach().float().clone() for n, p in self.named_parameters()
                         if n not in ("tok", "embed.weight")}
        else:
            for n, p in self.named_parameters():
                if n in self._ema:
                    self._ema[n].add_(p.detach().float() - self._ema[n], alpha=1.0 / tau)

    @torch.no_grad()
    def ema_swap(self, on):
        """on=True: load 0.4*w + 0.6*EMA(w) for evaluation; on=False: restore the live weights."""
        if not hasattr(self, "_ema"):
            return
        if on:
            self._live = {n: p.detach().clone() for n, p in self.named_parameters() if n in self._ema}
            for n, p in self.named_parameters():
                if n in self._ema:
                    p.copy_((0.4 * p.float() + 0.6 * self._ema[n]).to(p.dtype))
        else:
            for n, p in self.named_parameters():
                if n in self._live:
                    p.copy_(self._live[n])
            del self._live

    def _kg_forward(self, x):
        """Weight stashing without recompute: this version's weights are copied once (detached leaves), the forward
        runs on the copy with its graph kept, and each copy's gradient is added to the live parameter when backward
        reaches it. Optimizer steps may land in between: the graph only references the copy."""
        if self._kg_ver != self.version:
            ws = {}
            for n in self._kg_names:
                live = self._kg_live[n]
                w = live.detach().clone().requires_grad_(live.requires_grad)
                if live.requires_grad:
                    def hook(t, live=live):
                        live.grad = t.grad if live.grad is None else live.grad + t.grad
                        t.grad = None
                    w.register_post_accumulate_grad_hook(hook)
                ws[n] = w
            self._kg_ver, self._kg_w = self.version, ws
        return self._kg_fn(self._kg_w, x)

    def before_update(self):
        if self.inflight.get(self.version, 0) > 0:   # someone still needs these weights
            self.snapshots[self.version] = [p.detach().clone() for p in self.core_params]

    @torch.no_grad()
    def project_codec(self):
        """Keep E_p (columns) and D_p (rows) orthonormal: an isometric map cannot blow up the
        coordinates, and the scale symmetry between E and D can no longer drift."""
        if not CODEC_STIEFEL:
            return
        for name in ("enc", "dec"):
            w = self._parameters.get(name)
            if w is not None:
                U, _, Vh = torch.linalg.svd(w.float(), full_matrices=False)
                w.copy_(U @ Vh)

    def after_update(self):
        self.project_codec()
        self.version += 1

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, _core: bool = False):
        if _core:                        # KEEP_GRAPH: functional_call entry point, runs only the parameterized core
            return self.core(x)
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            pass
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====

        if self.is_last:                 # returns the per-microbatch loss scalar
            h, _ = self.trunk_c(x)
            return head_loss(h.flatten(0, 1), self.proj.weight, self.proj.bias, targets.reshape(-1))
        if torch.is_grad_enabled() and self._kg_on:
            x = self._kg_forward(x)
        elif torch.is_grad_enabled():
            x = _StashedCore.apply(self, x, *self.core_params)
        else:
            x = self.core_c(x)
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
#     Asynchronous (no-flush) 1F1B     #
########################################

class AsyncPipe(PipelineScheduleSingle):
    """1F1B whose microbatch stream runs across optimizer steps.

    A *window* is the run of training steps between two validations. Inside a window the
    stage executes exactly torch's Schedule1F1B over (window_steps x M) microbatches -- same
    warmup, same fused send/recv batches, same cooldown -- except that (a) it yields back to
    the training loop whenever it needs a microbatch whose data has not arrived yet, and
    (b) it steps its optimizer right after the backward of the last microbatch of each step.
    With window_steps = 1 this is the ordinary flush-every-step 1F1B (ASYNC=0)."""

    def __init__(self, stage, n_micro: int, ring: int, opt_step):
        # chunk ids [0, ring) carry training microbatches; [ring, ring + M) are reserved for validation, so a
        # validation pass between two steps never touches the buffers / caches of microbatches still in flight
        super().__init__(stage, n_microbatches=ring + n_micro, loss_fn=lambda out, tgt: out, scale_grads=False)
        self.M, self.R, self.opt_step = n_micro, ring, opt_step
        self.gen = None

    def _step_microbatches(self, *args, **kwargs):
        raise NotImplementedError("use train_step / eval")

    def _ensure_init(self, first_args, kwargs, target):
        with torch.enable_grad():
            self._initialize_stage(first_args, kwargs, target)

    def _mb(self, inputs, targets):
        st = self._stage
        ins = inputs.chunk(self.M) if inputs is not None else [None] * self.M
        tgs = targets.chunk(self.M) if targets is not None else [None] * self.M
        args = [(i,) if st.is_first else () for i in ins]
        kwargs = [{"targets": t} if st.is_last else {} for t in tgs]
        return args, kwargs, tgs

    def train_step(self, step, inputs, targets, window_steps):
        st = self._stage
        args, kwargs, tgs = self._mb(inputs, targets)
        if self.gen is None:   # pipe is empty: open a new window
            self._ensure_init(args[0], kwargs[0], tgs[0])
            st.has_backward = True
            st.clear_runtime_states()
            st.submod.inflight.clear(); st.submod.snapshots.clear()
            self.args, self.kwargs, self.avail = [], [], 0
            self.win_start, self.n_total = step, window_steps * self.M
            self.gen = self._window()
        self.args += args
        self.kwargs += kwargs
        self.avail += self.M
        try:
            next(self.gen)
        except StopIteration:
            self.gen = None

    def _window(self):
        st, n, R = self._stage, self.n_total, self.R
        warmup = min(n, st.num_stages - st.stage_index + WARM_ADD)
        losses = {}

        def fwd(i):
            t0 = _prof_t0() if PROF else 0
            out = st.forward_one_chunk(i % R, self.args[i], self.kwargs[i], save_forward_output=False)
            if PROF:
                _prof_add("fwd", t0)
            self.args[i] = self.kwargs[i] = None
            if st.is_last:
                losses[i] = out

        def bwd(i):
            t0 = _prof_t0() if PROF else 0
            st.backward_one_chunk(i % R, loss=losses.pop(i, None))
            if PROF:
                _prof_add("bwd", t0)
            if (i + 1) % self.M == 0:
                self.opt_step(self.win_start + i // self.M)

        f = b = 0
        send_work, fwd_sends = [], []
        for _ in range(warmup):
            while f >= self.avail:
                yield
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(f % R)))
            fwd(f)
            _wait_batch_p2p(send_work)
            fwd_sends = st.get_fwd_send_ops(f % R)
            if f != warmup - 1:
                send_work = _batch_p2p(fwd_sends)
            f += 1
        while True:
            _wait_batch_p2p(_batch_p2p(fwd_sends + st.get_bwd_recv_ops(b % R)))
            bwd(b)
            b += 1
            if f == n:
                bwd_sends = st.get_bwd_send_ops((b - 1) % R)
                break
            while f >= self.avail:
                yield
            # created (and so time-stamped) only now: a pause between steps (validation) is never billed as transfer time
            bwd_sends = st.get_bwd_send_ops((b - 1) % R)
            _wait_batch_p2p(_batch_p2p(bwd_sends + st.get_fwd_recv_ops(f % R)))
            fwd(f)
            fwd_sends = st.get_fwd_send_ops(f % R)
            f += 1
        send_work = _batch_p2p(bwd_sends)
        while b < n:
            _wait_batch_p2p(_batch_p2p(st.get_bwd_recv_ops(b % R)))
            bwd(b)
            _wait_batch_p2p(send_work)
            send_work = _batch_p2p(st.get_bwd_send_ops(b % R))
            b += 1
        _wait_batch_p2p(send_work)

    def eval(self, *args, target=None, losses=None, return_outputs=True, **kwargs):
        assert self.gen is None or NODRAIN, "validation must only run on a drained pipe"
        st = self._stage
        mb_args, mb_kwargs, tgs = self._mb(args[0] if args else None, kwargs.get("targets"))
        if self.gen is None:
            self._ensure_init(mb_args[0], mb_kwargs[0], tgs[0])
        st.has_backward = True
        works = []
        for i in range(self.M):
            c = self.R + i   # reserved validation chunk id
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(c)))
            out = st.forward_one_chunk(c, mb_args[i], mb_kwargs[i], save_forward_output=False)
            works += _batch_p2p(st.get_fwd_send_ops(c))
            st.fwd_cache.pop(c, None)
            if st.is_last and losses is not None:
                losses.append(out)
        _wait_batch_p2p(works)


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

def _muon_update(grad, momentum, mu, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

muon_update = maybe_compile(_muon_update)

class Muon(torch.optim.Optimizer):
    def __init__(self, param_groups, lr=0.02, weight_decay=0, mu=0.95):
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(param_groups, defaults)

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
#   Track-3 optimizer stack (ported)   #
########################################
# From modded-nanogpt records/track_3_optimization record #46 (2,690 steps vs 3,250 tuned baseline on this
# exact model and batch). Every piece below is local to one stage, so nothing crosses the wire. Its absolute
# step constants were tuned for a 2,900-step schedule; they are rescaled to TRAIN_STEPS here.
# Left out: EMA-Nesterov (look-ahead weights conflict with weight stashing) and the init tweaks.

T3_MUON_LR, T3_TARGET_UW, T3_CWD, T3_SOAP_BETA2 = _env("T3_LR", 0.0375, float), 0.3825, 0.025, 0.90
T3_RADIAL_OUT = 0.5

def _gram_fro(G, eps=1e-10):
    # sqrt(||X^T X||_F), computed on X / ||X||_F and scaled back: the same value, but the Gram entries stay O(1),
    # so a large raw gradient (e.g. a stage at init whose boundary amplifies it) cannot overflow fp32 to inf -> NaN
    X = G.float()
    s = X.norm().clamp_min(1e-30)
    X = X / s
    gram = X.mT @ X if X.size(-2) > X.size(-1) else X @ X.mT
    return (s * gram.norm().sqrt()).clamp_min(eps)

def _cos(a, b, eps=1e-8):
    a, b = a.float(), b.float()
    return (a * b).sum() / (a.norm() * b.norm()).clamp_min(eps)

def _trust_gate(raw, soap, grad, step, train_steps):
    """attn.proj only: trust the SOAP direction when it agrees with raw momentum and with the gradient."""
    agree = ((_cos(soap, raw) - 0.20) / 0.80).clamp(0, 1)
    gate = (agree * (_cos(soap, grad) / _cos(raw, grad).clamp_min(1e-8)).clamp(0, 1)).clamp(0, 1)
    f_end, fade_end = 1375 / 2900 * train_steps, 1625 / 2900 * train_steps
    floor = 0.45 if step < f_end else (0.0 if step >= fade_end else 0.45 * (fade_end - step) / (fade_end - f_end))
    return gate.clamp(min=floor, max=0.85 if step < fade_end else 1.0)

def _soap_eig(mat):
    try:
        _, q = torch.linalg.eigh(mat + 1e-30 * torch.eye(mat.size(0), device=mat.device))
    except RuntimeError:
        _, q = torch.linalg.eigh(mat.double() + 1e-30 * torch.eye(mat.size(0), device=mat.device))
        q = q.float()
    return torch.flip(q, [1])

def _soap_precondition(update, st):
    if st["q_row"] is None:
        return update
    u = update.float()
    proj = st["q_row"].T @ u @ st["q_col"]
    st["exp_avg_sq"].mul_(T3_SOAP_BETA2).add_(proj.square(), alpha=1 - T3_SOAP_BETA2)
    pre = st["q_row"] @ (proj / st["exp_avg_sq"].clamp_min(1e-16).sqrt()) @ st["q_col"].T
    pre.mul_(_gram_fro(u) / _gram_fro(pre))
    return pre.to(update.dtype)

def _soap_refresh(grad, st, basis=True):
    g = grad.float()
    st["row_gg"].lerp_(g @ g.T, 1 - T3_SOAP_BETA2)
    st["col_gg"].lerp_(g.T @ g, 1 - T3_SOAP_BETA2)
    if not basis and st["q_row"] is not None:
        return
    if st["q_row"] is None:
        st["q_row"], st["q_col"] = _soap_eig(st["row_gg"]), _soap_eig(st["col_gg"])
        return
    for side, gg, dim in (("q_row", st["row_gg"], 0), ("q_col", st["col_gg"], 1)):
        q = st[side]
        order = torch.argsort(torch.diag(q.T @ gg @ q), descending=True)
        st["exp_avg_sq"] = st["exp_avg_sq"].index_select(dim, order)
        st[side], _ = torch.linalg.qr(gg @ q[:, order])

class MuonT3(torch.optim.Optimizer):
    """SOAP-Muon + radial brake + per-row u/w floor + radius pin + post-pin cautious weight decay."""
    def __init__(self, named_params, lr=T3_MUON_LR, mu=0.95, train_steps=1):
        self.attn_proj = {p for n, p in named_params if n.endswith("attn.proj.weight")}
        self.step_count, self.train_steps = 0, train_steps
        super().__init__([p for _, p in sorted(named_params, key=lambda np_: np_[1].size(), reverse=True)],
                         dict(lr=lr, mu=mu))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mu = group["lr"], group["mu"]
            for p in group["params"]:
                st = self.state[p]
                if not st:
                    st.update(momentum=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p, dtype=torch.float32),
                              row_gg=torch.zeros(p.size(0), p.size(0), device=p.device),
                              col_gg=torch.zeros(p.size(1), p.size(1), device=p.device), q_row=None, q_col=None)
                grad = p.grad
                st["momentum"].lerp_(grad, 1 - mu)
                raw = grad.lerp(st["momentum"], mu)
                soap = _soap_precondition(raw, st)
                if p in self.attn_proj and st["q_row"] is not None:
                    gate = _trust_gate(raw, soap, grad, self.step_count, self.train_steps)
                    blended = raw + (soap - raw) * gate.to(raw.dtype)
                    soap = (blended * (_gram_fro(raw) / _gram_fro(blended)).to(blended.dtype)).to(raw.dtype)
                if OPT_ROT and st["q_row"] is not None:
                    # basis rotation (Jung, Shin & Lee, ICML 2026): Adam in the gradient eigenbasis, no Newton-Schulz;
                    # rescaled to the Frobenius norm an orthogonalized update would have, so the LR schedule carries over
                    u = soap.float()
                    update = (u * (min(u.shape) ** 0.5 / u.norm().clamp_min(1e-12))).to(soap.dtype)
                else:
                    update = zeropower_via_newtonschulz5(soap)
                update *= max(1, update.size(-2) / update.size(-1)) ** 0.5
                # radial brake: halve the part of the step that would grow |W|
                uf, pf = update.float(), p.float()
                coeff = (uf * pf).sum() / (pf * pf).sum().clamp_min(1e-12)
                update = (uf - coeff * pf + torch.where(coeff < 0, T3_RADIAL_OUT, 1.0) * coeff * pf).to(update.dtype)
                # per-row update/weight floor
                r_row = p.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                s_row = update.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                update = (update.float() * torch.clamp(T3_TARGET_UW * r_row / s_row, min=1.0)).to(update.dtype)
                before = p.float().norm().clamp_min(1e-8)
                target = (before - lr * (update.float() * p.float()).sum() / before).clamp_min(1e-8)
                cwd_mask = (update.float() * p.float() > 0).to(p.dtype)
                p.add_(update, alpha=-lr)
                p.mul_((target / p.float().norm().clamp_min(1e-8)).to(p.dtype))   # radius pin
                p.mul_(1.0 - (lr * T3_CWD) * cwd_mask)                           # cautious weight decay
                _soap_refresh(grad, st, self.step_count % T3_REFRESH == 0)
        self.step_count += 1

class SPEL(torch.optim.Optimizer):
    """Stiefel steepest descent for the MAPL link bases: Riemannian gradient (tangent projection), heavy-ball momentum,
    orthogonalized (spectral) direction, polar retraction back onto A^T A = I."""
    def __init__(self, params, lr, beta=0.9):
        super().__init__(params, dict(lr=lr, beta=beta))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                A, G = p.float(), p.grad.float()
                S = A.T @ G
                GR = G - A @ (0.5 * (S + S.T))
                st = self.state[p]
                m = st.setdefault("m", torch.zeros_like(GR))
                m.mul_(group["beta"]).add_(GR, alpha=1 - group["beta"])
                d = zeropower_via_newtonschulz5(m).float()
                U_, _, Vh = torch.linalg.svd(A - group["lr"] * d, full_matrices=False)
                p.copy_((U_ @ Vh).to(p.dtype))

class AdamNoBC(torch.optim.Optimizer):
    """Bias-correction-free Adam for gains and biases (track-3 aux optimizer)."""
    def __init__(self, groups, lr=0.01, betas=(0.8, 0.99), eps=1e-10):
        super().__init__(groups, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st.update(m=torch.zeros_like(p), v=torch.zeros_like(p, dtype=torch.float32))
                st["m"].lerp_(p.grad, 1 - b1)
                st["v"].lerp_(p.grad.float().square(), 1 - b2)
                p.add_((st["m"].float() / (st["v"].sqrt() + group["eps"])).to(p.dtype), alpha=-group["lr"])

def _powercool(step, train_steps, lr0, flat_frac, power=1.2):
    """flat at lr0 until flat_frac of training, then lr0 * ((T - step) / ((1 - flat_frac) T))^power."""
    c = lr0 / ((1 - flat_frac) * train_steps) ** power
    return min(lr0, c * max(0.0, train_steps - step) ** power)


def init_stage_params(stage_mod, rank):
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name == "mapl_A":   # start from the shared fixed basis
            w.copy_(codec["U"].to(w.device))
        elif name == "enc":
            w.copy_(boundary_init(rank))
        elif name == "dec":
            w.copy_(boundary_init(rank - 1).T)
        elif name.endswith("vtab"):
            w.normal_(std=VE_STD) if VE_STD else w.zero_()
        elif name in ("tok", "ctab"):
            w.zero_()
        elif name.endswith("vlam"):
            w.copy_(torch.tensor([0.5, 0.5]))
        elif name.endswith("xlam"):
            w.copy_(torch.tensor([1.0, 0.0]))
        elif name.endswith("uskip"):
            w.fill_(1.0)
        elif name == "bout":
            w.zero_()
        elif name in ("tshift", "tinduct", "tngh", "cbias", "rbias"):
            w.zero_()
        elif name in ("dgain", "ualpha"):   # ualpha 4.0: the first hop arrives at the same size as BOUNDARY_NORM=1
            w.fill_(1.0 if (VQ_G or ADAPT) else 4.0 * (64 / CODEC_K) ** 0.5 if (SPARSE or DGAIN_NORM) else 4.0)   # same decoded norm as 64 dense coordinates (VQ: already full width)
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
        else:
            raise Exception(f"Uninitialized parameter: {name}")
    stage_mod.version = 0

def build_optimizers(stage_mod, device, train_steps=None):
    named = dict(stage_mod.named_parameters())
    if OPT_T3:
        return _build_optimizers_t3(stage_mod, device, named, train_steps or TRAIN_STEPS)
    adamw_groups = []
    if stage_mod.is_first and hasattr(stage_mod, "embed"):
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.7))
    if hasattr(stage_mod, "embed_full"):
        adamw_groups.append(dict(params=[stage_mod.embed_full.weight], lr=EMBED_LR))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=ADAM_HEAD_LR))
    if "tok" in named:
        adamw_groups.append(dict(params=[named["tok"]], lr=ANCHOR_LR))
    vt = [p for n, p in named.items() if n.endswith("vtab")]
    if vt:
        adamw_groups.append(dict(params=vt, lr=VE_LR or ANCHOR_LR))
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2], lr=ADAM_SCAL_LR))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=ADAM_WD,
                       fused=device.type == "cuda")
    codec_params = [p for n, p in named.items() if n in ("enc", "dec")]
    muon_groups = [dict(params=sorted([p for n, p in stage_mod.block.named_parameters() if p.ndim >= 2 and not n.endswith("vtab")],
                                      key=lambda x: x.size(), reverse=True), lr=MUON_LR)]
    if codec_params:
        muon_groups.append(dict(params=codec_params, lr=MUON_LR * CODEC_LR))
    optimizer2 = Muon(muon_groups, lr=MUON_LR, weight_decay=MUON_WD)
    optimizers = [optimizer1, optimizer2]
    if "mapl_A" in named:   # MAPL learned link bases: Stiefel steepest descent at MAPL_LR x the Muon lr (paper: 0.1)
        optimizers.append(SPEL([dict(params=[named["mapl_A"]], lr=MAPL_LR * MUON_LR)], lr=MAPL_LR * MUON_LR))
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizers

def _build_optimizers_t3(stage_mod, device, named, train_steps):
    adamw_groups = []
    if stage_mod.is_first and hasattr(stage_mod, "embed"):
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.3, flat=0.513))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=HS_LR_MULT / 320, flat=0.513))
    if "tok" in named:
        adamw_groups.append(dict(params=[named["tok"]], lr=ANCHOR_LR, flat=0.513))
    if "ctab" in named:
        adamw_groups.append(dict(params=[named["ctab"]], lr=ANCHOR_LR, flat=0.513))
    opts = []
    if adamw_groups:
        opts.append(AdamW(adamw_groups, betas=(0.8, 0.99), eps=1e-10, weight_decay=0, fused=device.type == "cuda"))
    gains = [p for n, p in named.items() if p.ndim < 2 and n.endswith("gains")]
    apb = [p for n, p in named.items() if n.endswith("attn.proj.bias")]
    other = [p for n, p in named.items() if p.ndim < 2 and not n.endswith("gains") and not n.endswith("attn.proj.bias")]
    aux = [dict(params=ps, lr=0.01 * HS_LR_MULT, betas=(0.8, b2), flat=0.513) for ps, b2 in ((gains, 0.99), (other, 0.997), (apb, 0.9965)) if ps]
    opts.append(AdamNoBC(aux))
    muon = MuonT3([(n, p) for n, p in stage_mod.block.named_parameters() if p.ndim >= 2], train_steps=train_steps)
    muon.param_groups[0]["flat"] = 0.177
    if "mapl_A" in named:
        opts.append(SPEL([dict(params=[named["mapl_A"]], lr=MAPL_LR * T3_MUON_LR, flat=0.177)], lr=MAPL_LR * T3_MUON_LR))
    codec = [p for n, p in named.items() if n in ("enc", "dec")]
    if codec:   # legacy learned-codec modes keep plain Muon for E/D
        opts.append(Muon([dict(params=codec, lr=MUON_LR * CODEC_LR, flat=0.3)], lr=MUON_LR, weight_decay=0.05))
    opts.append(muon)
    opt_params = [p for opt in opts for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params)) and set(opt_params) == set(stage_mod.parameters())
    for opt in opts:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return opts

def schedule_hparams(optimizers, step, train_steps, cooldown_frac=COOLDOWN, stage=None):
    if DOCWIN:
        w_ = 64 * int((min(1.0, step / (WIN_STEPS or train_steps)) * (WIN_MAX - WIN_MIN) + WIN_MIN) // 64)
        if codec.get("attn_win_py") != w_:   # a NEW tensor, never an in-place write: kept graphs (KEEP_GRAPH) saved the old one
            codec["attn_win"] = torch.tensor(w_, dtype=torch.int, device=codec["attn_win"].device)
            codec["attn_win_py"] = w_
    _schedule_hparams(optimizers, step, train_steps, cooldown_frac)
    if STAG_WARM and stage is not None:   # stale early stages take small steps while the stages after them settle
        w = min(1.0, (step + 1) / (STAG_WARM + STAG_PER * (7 - stage)))
        if w < 1.0:
            for opt in optimizers:
                for group in opt.param_groups:
                    group["lr"] *= w
    if STAGE_LR and stage is not None and stage < len(STAGE_LR) and STAGE_LR[stage] != 1.0:
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] *= STAGE_LR[stage]
    if ASYNC and stage is not None and stage < 7 and (STALE_LR or STALE_MU):
        d = (8 - stage + WARM_ADD - 1) / N_MICRO          # steps between a microbatch's forward and its update
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] /= 1 + STALE_LR * d
                if STALE_MU and "mu" in group:
                    h = max(2.0, 1 / (1 - group["mu"]) - STALE_MU * d)
                    group["mu"] = 1 - 1 / h


def _schedule_hparams(optimizers, step, train_steps, cooldown_frac=COOLDOWN):
    """learning rate: stable then linear decay; Muon momentum warmup 0.85 -> 0.95 over 300 steps."""
    if OPT_T3:   # PowerCool per group; Muon momentum 0.85 -> 0.95 over 300 steps, back to 0.85 over the last 200
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = _powercool(step, train_steps, group["initial_lr"], group["flat"])
                if "mu" in group:
                    cd = train_steps - 200
                    group["mu"] = (0.85 + 0.10 * step / 300 if step < 300 else
                                   0.95 - 0.10 * (step - cd) / 200 if step > cd else 0.95)
        return
    progress = step / train_steps
    assert 0 <= progress < 1
    eta = 1.0 if progress < 1 - cooldown_frac else (1 - progress) / cooldown_frac
    eta = LR_FLOOR + (1 - LR_FLOOR) * eta   # record (Jan 2025): decay to 0.1 of peak, not to 0
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
    for group in optimizers[1].param_groups:
        group["mu"] = 0.85 + 0.10 * min(step / 300, 1.0)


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
n_microbatches = N_MICRO
mbs = batch_size // 1024 // n_microbatches   # sequences per microbatch
assert mbs % CTX_ROWS == 0
assert mbs * 1024 * n_microbatches == batch_size
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, num_layers=8, model_dim=MODEL_DIM)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(model.blocks) == N_BLOCKS(world_size), "every block belongs to exactly one stage"
assert not ANCHOR_ALL or (CODEC_LR == 0 and not CODEC_TIED), "ANCHOR_ALL uses the fixed projection U"
assert not (TOKSHIFT or CENTER or INDUCT or NGH) or (ANCHOR_ALL and BOUNDARY_NORM == 1), "TOKSHIFT/CENTER need ANCHOR_ALL and BOUNDARY_NORM=1"
assert not LINK_K or (len(LINK_K) == NUM_LAYERS - 1 and max(LINK_K) == CODEC_K and ANCHOR_ALL and FWD_QUANT == "absmax"
                      and not (LMK_S or VQ_G or SPARSE or ADAPT) and BOUNDARY_NORM == 1
                      and all(k * min(FWD_BITS, BWD_BITS) % 8 == 0 for k in LINK_K)), "LINK_K: one width per boundary, max = CODEC_K"
# ANCHOR_ALL + SUBSPACE = SSN hybrid: blocks write only into U, and each stage swaps in its own learned token table
# on entry and subtracts it before the wire, so what crosses every boundary lies exactly in span(U) (lossless up to quantization)
assert not (CODEC_TIED and not SUBSPACE), "CODEC_TIED needs the in-band projector sync, which only the twin emulates so far"
codec_setup(device)
fwd_b, bwd_b = (b / 1024 for b in wire_bytes(1024)[:2])
print0(f"config: K={CODEC_K} lmk_s={LMK_S} lmk_w={LMK_W} lmk_eq={LMK_EQ} fwd_bits={FWD_BITS} bwd_bits={BWD_BITS} M={N_MICRO} mbs={mbs} async={ASYNC}"
       + f" stiefel={CODEC_STIEFEL} shared={CODEC_SHARED} anchor_r={ANCHOR_R} anchor_lr={ANCHOR_LR} fwd_quant={FWD_QUANT} bnorm={BOUNDARY_NORM} tied={CODEC_TIED} subspace={SUBSPACE} embed_sub={EMBED_SUB} ngram={NGRAM}/{NGRAM_BUCKETS}"
       + f" local_w={LOCAL_W}/{LOCAL_HEADS}@{LOCAL_STAGES} bwd_bits_w={BWD_BITS_W} aux_stages={AUX_STAGES} loop={LOOP} loop_last={LOOP_LAST} aux_w={AUX_W} aux_end={AUX_END} anchor_all={ANCHOR_ALL} anchor_rank={ANCHOR_RANK} tie_head={TIE_HEAD} ctx_rows={CTX_ROWS} opt_t3={OPT_T3} opt_rot={OPT_ROT} t3_refresh={T3_REFRESH} warm_add={WARM_ADD} tail_ema={TAIL_EMA}"
       + f" stag_warm={STAG_WARM}/{STAG_PER} ngh={':'.join(map(str, NGH)) or '-'}/{NGH_BITS} tokshift={TOKSHIFT} induct={INDUCT} center={CENTER} link_k={':'.join(map(str, LINK_K)) or '-'} stale_lr={STALE_LR} stale_mu={STALE_MU} train_steps={TRAIN_STEPS} cooldown={COOLDOWN} codec_lr={CODEC_LR} muon_lr={MUON_LR}"
       + f" ffn_hidden={FFN_HIDDEN} wire B/token fwd={fwd_b} bwd={bwd_b} total={fwd_b + bwd_b}", console=True)
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).to(device)
codec["vq_cur"] = rank   # this rank sends on link `rank` (LINK_FWD_BITS / VQ read it)
del model
stage_mod.setup()
# Declared wire shapes. None means shape inference.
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

def is_val_step(s, train_steps):
    """Mirror of the frozen validation cadence below."""
    freq = 10 if WAN_MODE == "on" else (125 if s / train_steps < 0.9 else 25)
    return s == train_steps or s % freq == 0


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = TRAIN_STEPS

    # initialize model parameters, create the optimizer(s)
    init_stage_params(stage_mod, rank)
    optimizers = build_optimizers(stage_mod, device, TRAIN_STEPS)
    if hasattr(stage_mod, "_ema"):
        del stage_mod._ema

    def optimizer_step(step):
        """Called by the pipe on this stage once all M gradients of `step` have accumulated."""
        t0 = _prof_t0() if PROF else 0
        schedule_hparams(optimizers, step, train_steps, stage=rank)
        stage_mod.before_update()
        for opt in optimizers:
            opt.step()
        stage_mod.zero_grad(set_to_none=True)
        stage_mod.after_update()
        stage_mod.tail_ema_update(step, train_steps)
        if PROF:
            _prof_add("opt", t0)

    schedule = AsyncPipe(stage, n_micro=n_microbatches, ring=2 * (world_size + WARM_ADD), opt_step=optimizer_step)

    def window_steps(s):
        """Training steps from s up to the next validation (the pipe drains before each)."""
        if not ASYNC:
            return 1
        if NODRAIN:
            return train_steps - s
        e = s + 1
        while not is_val_step(e, train_steps):
            e += 1
        return e - s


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
            # fail fast: pack() maps non-finite coordinates to 0, so a dead stage would otherwise train on silently
            bad = [n for n, p in stage_mod.named_parameters() if not bool(torch.isfinite(p).all())]
            assert not bad, f"rank {rank}: non-finite parameters at step {step}: {bad[:6]}"
            val_loss = torch.zeros((), device=device)
            stage_mod.ema_swap(True)   # every stage evaluates its own tail-EMA blend (no-op before the tail)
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
            stage_mod.ema_swap(False)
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
        # The pipe runs forward/backward and steps each stage's optimizer itself, as soon as that
        # stage holds all of a step's gradients; it drains before every validation step.
        if PROF:
            tw0 = _prof_t0()
            if step % 10 == 1:
                _PROF.clear(); _PROF["t_start"] = tw0; _PROF["n0"] = step
        tp0 = _prof_t0() if PROF else 0.0   # never reuse t0: it is the frozen clock's start
        inputs, targets = next(train_loader)
        if PROF:
            _prof_add("data", tp0)
        schedule.train_step(step, inputs, targets,
                            window_steps(step) if schedule.gen is None else None)
        if NGH:   # every rank holds the batch: each builds the same hint table locally (0 bytes)
            tp0 = _prof_t0() if PROF else 0.0
            ngh_push(inputs.view(-1, 1024), targets.view(-1, 1024))
            if PROF:
                _prof_add("ngh", tp0)
        if PROF and step % 10 == 0 and "t_start" in _PROF and step > _PROF["n0"]:
            n_ = step - _PROF["n0"] + 1
            wall = time.perf_counter() - _PROF["t_start"]
            parts = {k: _PROF.get(k, 0.0) / n_ for k in ("fwd", "bwd", "opt", "wait", "data", "ngh")}
            other = wall / n_ - sum(parts.values())
            print(f"PROF step:{step}/ rank {rank} per-step s: wall {wall / n_:.3f} " + " ".join(f"{k} {v:.3f}" for k, v in parts.items())
                  + f" other {other:.3f}", flush=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

if os.environ.get("SAVE_DIR"):   # after training (clock already stopped): every rank saves its stage for later analysis
    _sd = os.environ["SAVE_DIR"]
    os.makedirs(_sd, exist_ok=True)
    _ck = {"rank": rank, "step": train_steps, "version": stage_mod.version,
           "stage": {k: v.detach().cpu() for k, v in stage_mod.state_dict().items()},
           "ema": {k: v.detach().cpu() for k, v in getattr(stage_mod, "_ema", {}).items()},
           "codec": {k: v.detach().cpu() for k, v in codec.items() if isinstance(v, torch.Tensor)},
           "env": {k: v for k, v in os.environ.items() if k.isupper() and len(v) < 300}}
    if rank == 0 and NGH:
        _ck["ngh"] = {n: (a.cpu(), b.cpu()) for n, (a, b) in ngh.items()}
    torch.save(_ck, os.path.join(_sd, f"stage{rank}.pt"))
    print(f"SAVED stage {rank} -> {_sd}", flush=True)

dist.destroy_process_group()
