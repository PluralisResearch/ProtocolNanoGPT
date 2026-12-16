"""
train_gpt.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py) through the Protocol NanoGPT baseline.
One stage per rank via torch.distributed.pipelining plus simulated slow links (frozen meter).

What this version changes (every FROZEN region is byte-identical to the baseline):
  * AsyncPipe: 1F1B whose order is extended across steps with no flush (a static op order, so
    WAN_MODE=on and WAN_MODE=off follow the same training trajectory), driven directly on the
    frozen SimPipelineStage; sends due after a validation are created after it (no free transfer).
  * Weight stashing via versioned weight copies (forward and backward of a chunk see the same
    weights), optional delay-scaled lookahead, update-level error feedback, update cadences,
    co-located replicas with periodic in-GPU averaging, EMA readout.
  * Wire codec: per-stage token anchors, learned/fixed projection to R dims, seeded rotation,
    Lloyd-Max round-to-nearest forward, stochastic-rounding backward, bit packing.
Defaults of the CONFIG section are the submitted configuration; env vars override them.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import datetime
import gc
import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
import torch.utils.checkpoint as torch_ckpt
from torch.nn.attention.varlen import varlen_attn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.distributed.pipelining.schedules import _batch_p2p, _wait_batch_p2p


# ---- CONFIG BEGIN (env overrides; defaults are the submitted configuration) ----
_ENV_OVERRIDES = {}                                  # every env override, logged: a submission must have none
def _env(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    _ENV_OVERRIDES[name] = raw
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, tuple):
        kind = type(default[0]) if default else int
        return tuple(kind(v) for v in raw.split(",") if v.strip())
    return raw

NUM_STAGES = 8
BOUNDARIES = NUM_STAGES - 1
_SEED_PROJ, _SEED_ROT, _SEED_ANCHOR = 7_000_001, 8_000_001, 9_000_001
_SEED_CODE = 10_000_001
_SEED_NGRAM = 11_000_001
_SEED_VE = 12_000_001
_SEED_HEAD = 13_000_001
VOCAB_SIZE = 50304
SEQ_LEN = _env("SEQ_LEN", 1024)                      # tests only; the contest data is 1024
EOT_ID = 50256
MODEL_DIM = _env("MODEL_DIM", 640)
HEAD_DIM = _env("HEAD_DIM", 128)
LAYERS = _env("LAYERS", (2, 2, 1, 1, 1, 2, 4, 4))      # transformer blocks per stage
LOOPS = _env("LOOPS", (1, 1, 1, 1, 1, 1, 1, 1))        # weight-shared repeats of a stage's blocks
FFN_HIDDEN = _env("FFN_HIDDEN", 0)                   # 0 = widest multiple of 64 that fits the cap
DOC_MASK = _env("DOC_MASK", False)                   # attend within documents only
KEY_OFFSET = _env("KEY_OFFSET", True)               # every block: the keys' non-rotating RoPE dims come from the previous
                                                     #   position (parameter-free): key t then advertises token t-1's content
                                                     #   while its value stays token t's, an induction step in one layer
XROW = _env("XROW", 1024)                               # w > 0: cross-row attention. A chunk's rows are consecutive windows of one token
                                                     #   stream (the frozen loader), so every block reads the rows of a body group as
                                                     #   one stream: each token attends to itself and the w tokens before it, across
                                                     #   row boundaries (causal sliding window). The group is BODY_SPLIT's in training,
                                                     #   the whole chunk in validation; its first row starts fresh. RoPE positions
                                                     #   run along the stream; KEY_OFFSET shifts along it. No bytes on any wire.
                                                     #   PATCH phases: the window is w / K patches (the same w tokens back).
                                                     #   GPU: flash varlen_attn, window (w, 0); CPU: the same band, dense. 0 = off
XROW_VAL = _env("XROW_VAL", True)                    # XROW: False = validation reads every 1,024-token row alone (row attention, positions
                                                     #   0..1023, no cross-row context) while training keeps the stream: the gain that
                                                     #   survives a per-row reading of the problem
XROW_FLEX = _env("XROW_FLEX", True)                 # XROW on the GPU: the window through FlexAttention with a block mask of the band
                                                     #   (full tiles computed unmasked, only the edge tiles masked; compiled with the
                                                     #   body, autotuned in WARM_SHAPES) instead of varlen_attn's windowed flash
                                                     #   kernel, which masks every tile: -17% fwd+bwd at 128 rows x 1,024 on an H100
                                                     #   (tools/bench_xrow_attn.py). The same attention; its rounding differs
VE_GATE = _env("VE_GATE", True)                   # the value embedding enters per head and token through 2 sigmoid(W h[:12])
                                                     #   (W starts at 0: gate 1), h the block's normed input
XSA = _env("XSA", True)                             # exclusive self attention with a learned gate: each head's output loses
                                                     #   tanh(alpha) x its component along the token's own value (alpha starts 0)
CANON = _env("CANON", "")                            # Canon layers (Physics of Language Models 4.1, arXiv 2512.17351) at these sites of
                                                     #   every block of CANON_STAGES: A = the attention's normed input, C = the MLP's;
                                                     #   h_t <- h_t + sum_k w_k h_{t-k}, k = 0..3, one weight per channel and tap,
                                                     #   positions before a row's start read 0 (nothing crosses a row, XROW's streams
                                                     #   included). The taps start at 0 (the block unchanged) and train with Adam in
                                                     #   the scalar group (SCALAR_LR). "" = off
CANON_STAGES = _env("CANON_STAGES", (-1,))           # CANON: the stages with Canon layers; (-1,) = every stage
MLP_DEPTH = _env("MLP_DEPTH", (1, 1, 1, 1, 1, 1, 1, 3))              # per stage m: each block's MLP becomes m pre-norm residual MLPs in sequence, each as
                                                     #   wide as fits the block's MLP parameters (a multiple of 64; at 4,672: m = 2 gives
                                                     #   2 x 2,304); one attention per block as before
BACKOUT = _env("BACKOUT", -1)                        # k >= 0: the last stage subtracts a learned scalar (starting at 0) times its residual
                                                     #   stream after its block k (0 = the blocks' input) from the final state, before
                                                     #   the head's norm, in training and validation alike. -1 = off
GATE_LR = _env("GATE_LR", 0.008)                     # Adam lr of the VE_GATE matrices
ATTN_INIT = _env("ATTN_INIT", "base")                # base (q, k, v normal, attn.proj zero) | uniform (q, k, v and attn.proj
                                                     #   uniform with std 0.5 / sqrt(d): the attention output starts non-zero)
SOFTCAP = _env("SOFTCAP", "base")                    # base: c z / sqrt(z^2 + c^2), c = SOFTCAP_VALUE | asym: 23 sigmoid((z + 5) / 7.5)
SOFTCAP_VALUE = _env("SOFTCAP_VALUE", 15.0)          # the base softcap's bound c on the LM head's logits (15: the baseline's)
assert ATTN_INIT in ("base", "uniform") and SOFTCAP in ("base", "asym"), "ATTN_INIT: base | uniform; SOFTCAP: base | asym"
assert SOFTCAP_VALUE > 0, "SOFTCAP_VALUE: the softcap's bound, > 0"
COMPILE = _env("COMPILE", True)
COMPILE_MODE = _env("COMPILE_MODE", 'max-autotune-no-cudagraphs')              # torch.compile mode of the block stack, the head and Muon: "" = torch's default
                                                     #   (the verified entry); max-autotune-no-cudagraphs = autotuned GEMM tiles and
                                                     #   fused epilogues (same math; compile time is in the first, uncounted window)
assert COMPILE_MODE in ("", "default", "max-autotune-no-cudagraphs"), "COMPILE_MODE: '' | default | max-autotune-no-cudagraphs"
PG_TIMEOUT_MIN = _env("PG_TIMEOUT_MIN", 60)            # > 0: the process group's collective / P2P timeout in minutes (torch's
                                                     #   default, 10, fired while rank 7 was still autotuning under COMPILE_MODE)
SEED = _env("SEED", 0)

# schedule
CHUNKS = _env("CHUNKS", 2)                           # M: chunks (microbatches) per step; stage s is ~(7-s)/M
                                                     # steps stale (docs/hyperparams.md: M=2 over M=4 and M=1)
WARMUP = _env("WARMUP", ())                          # forwards before first backward, per stage; () = 8 - s
RECV_AHEAD = _env("RECV_AHEAD", 1)                   # a > 0: the last rank posts its activation receives up to a chunks ahead
                                                     #   of their forwards and pairs each gradient send with the farthest one, so
                                                     #   the 6 <-> 7 round trip hides behind rank 7's compute; ranks 0..6 run a
                                                     #   more forwards ahead (default warm-up 8 - s + a). 0: off (the 1F1B pairing).
                                                     #   a >= CHUNKS only with PAUSE_DELIVER (the assert after CUT_SKEW)
PIPE_PROFILE = _env("PIPE_PROFILE", False)            # diagnostics only, never in a scored run: every rank prints, per validation
                                                     #   window, its seconds per step split into compute, the meter's simulated
                                                     #   link time, P2P waits, optimizer update and the rest (it synchronizes the
                                                     #   GPU after each op, so the profiled window is a little slower)
TRACE_STEPS = _env("TRACE_STEPS", ())                # diagnostics only, never in a scored run: "first,last" data steps that each rank
                                                     #   of TRACE_RANKS records with torch.profiler (CPU and CUDA activity; every op,
                                                     #   wait, update, early recompute and meter sleep a named range), exported to
                                                     #   TRACE_DIR as a Chrome trace plus each meter retrieval's message, bytes,
                                                     #   sent_at, arrival and call times (wall clock). No added synchronization
TRACE_RANKS = _env("TRACE_RANKS", (4, 5, 6, 7))
TRACE_DIR = _env("TRACE_DIR", "traces")
assert not TRACE_STEPS or (len(TRACE_STEPS) == 2 and 0 <= TRACE_STEPS[0] <= TRACE_STEPS[1]), "TRACE_STEPS: first,last"
GC_EVERY = _env("GC_EVERY", 0)                      # n > 0: Python's automatic garbage collection off; the young generations are
                                                     #   collected at the start of every n-th data step on every rank, so no rank of
                                                     #   the lock-step chain stalls the others at a random moment (OLMo 2, sec. 6.4)
FAST_UPDATE = _env("FAST_UPDATE", True)             # the per-parameter bookkeeping around each optimizer update (gradient accumulation,
                                                     #   EF's copies and corrections, EMA_LOOK, the version copies, the tail EMA) as
                                                     #   multi-tensor torch._foreach_* calls: the same math in a few launches instead of
                                                     #   ~10 per parameter (bitwise identical on CPU; on GPU the fused kernels may round
                                                     #   an op differently by an ulp)
WARM_SHAPES = _env("WARM_SHAPES", True)             # before the clock starts, every rank runs its training forward and backward once per
                                                     #   training shape (each PATCH phase, then token level) on dummy data and throwaway
                                                     #   weight copies, and warms the compiled Muon update, so torch.compile builds and
                                                     #   autotunes every graph before the clock (no recompilation at the patch switch).
                                                     #   No parameter, optimizer, hint-table or RNG state changes
SYNC = _env("SYNC", False)                           # flush every step (no staleness)
assert RECV_AHEAD >= 0 and (RECV_AHEAD == 0 or not SYNC), "RECV_AHEAD: a >= 0, async engine only"
assert not (RECV_AHEAD and WARMUP) or WARMUP[-2] - WARMUP[-1] == 1 + RECV_AHEAD, \
    "RECV_AHEAD with an explicit WARMUP: the last two warm-ups must differ by 1 + RECV_AHEAD (rank 6's 1F1B pairing)"
RECOMPUTE = _env("RECOMPUTE", True)                  # store only stage inputs, recompute in backward
BODY_SPLIT = _env("BODY_SPLIT", 2)                   # RECOMPUTE: checkpoint the stage body in this many groups of sequences. The
                                                     #   backward recomputes and frees one group at a time, so peak memory is that
                                                     #   of mbs / BODY_SPLIT sequences; sequences do not interact: same gradients
EARLY_RECOMPUTE = _env("EARLY_RECOMPUTE", True)     # RECOMPUTE ranks re-run a chunk's forward (its cached input, its weights version, the
                                                     #   same body groups, no checkpoint) at the start of B, before the gradient is
                                                     #   retrieved: the recompute overlaps the gradient's link time (the meter bills
                                                     #   from the sender's clock and sleeps only the remainder) instead of following
                                                     #   it, and the backward runs on that graph. Same activations, the same gradients
                                                     #   bit for bit; one chunk's activations are held at a time
SEND_BEFORE_UPDATE = _env("SEND_BEFORE_UPDATE", True)   # B(j)'s gradient send is created (stamped) right after its backward and before
                                                     #   the optimizer update that follows it, not after that update; posting still
                                                     #   waits for the next op's receives as before. The meter bills from the stamp,
                                                     #   so the update no longer delays the gradient on the link (a send deferred
                                                     #   across a validation pause is stamped after the pause as before). The update
                                                     #   never touches the gradient being sent: same op order, the same math
PAUSE_DELIVER = _env("PAUSE_DELIVER", True)         # receive-ahead engine: at a validation pause, rank 6 does not defer the activation that is
                                                     #   rank 7's first forward after the pause; rank 7 posts its receive ahead as at a
                                                     #   step boundary without validation and, once its own sends are flushed, retrieves
                                                     #   it through the meter (billed and slept for) before the pause, inside the clock;
                                                     #   its forward after the pause reads the same buffers without a second retrieval.
                                                     #   Only when rank 6 ran that forward before the pause. Same op order, same math
assert not PAUSE_DELIVER or (RECV_AHEAD >= 1 and not SYNC), \
    "PAUSE_DELIVER: with RECV_AHEAD (rank 7 posts that receive ahead; otherwise rank 6's send waits for rank 7's cut)"
ROPE_TABLE = _env("ROPE_TABLE", True)               # RoPE reads cos and sin from [T, head_dim // 2] float32 tables built once per row length
                                                     #   outside the compiled blocks (the same float32 ops as before) instead of
                                                     #   computing them inside the fused norm + rotation kernels for every element of
                                                     #   q and k, forward and backward. Bitwise the same on CPU; compiled, the
                                                     #   tables' cos and sin come from ATen instead of inductor's kernels
CE_SEQS = _env("CE_SEQS", 16)                        # sequences per LM-head sub-chunk. Under HEAD_SET (and HEAD_SAMPLE) also the
                                                     #   rows one candidate set serves, so it changes the estimator: 32 rows per
                                                     #   10,240 set trained worse than 16 (docs/ideas_round_nov30.md sec. 23)
FUSED_HEAD = _env("FUSED_HEAD", True)                # LM-head grads taken in the forward: no head recompute
HEAD_SAMPLE = _env("HEAD_SAMPLE", 0)                 # training only: > 0 = the LM head's partition function from the HEAD_FREQ
                                                     #   most frequent tokens (exact) plus this many tokens sampled from the rest
                                                     #   per sub-chunk, each standing for (rest / HEAD_SAMPLE) of them. Targets and
                                                     #   hinted tokens always get their own exact logit. Validation: full softmax
HEAD_FREQ = _env("HEAD_FREQ", 8192)                  # frequent set: by this rank's own counts of the targets it has trained on
HEAD_SET = _env("HEAD_SET", (10240,))                      # training only (the speedrun's sampled softmax): per CE sub-chunk, the LM head's softmax
                                                     #   runs over a candidate set of this many tokens per phase (e.g. 10240,14336,24576):
                                                     #   the sub-chunk's distinct targets, its distinct hinted tokens, then negatives
                                                     #   in a fixed stride order of the vocabulary; no importance weights. A target
                                                     #   left out of the set (more distinct targets than the set holds) gets its own
                                                     #   exact column; a hint left out counts as no hint. The full head after the
                                                     #   last HEAD_SET_END and in validation. In a PATCH phase the set holds every
                                                     #   position's K targets (no hints at patch level)
HEAD_SET_END = _env("HEAD_SET_END", (1.0,))          # HEAD_SET: the fraction of training at which each phase ends (increasing, in (0, 1])
HEAD_SET_STRIDE = _env("HEAD_SET_STRIDE", 20011)     # HEAD_SET: the negatives' order, token i * stride mod the vocabulary (coprime with it)
HEAD_SET_LOGQ = _env("HEAD_SET_LOGQ", True)         # HEAD_SET: the n stride negatives stand for all V - m tokens outside the sub-chunk's m
                                                     #   targets and hinted tokens: + log((V - m) / n) on their logits (sampled softmax's
                                                     #   log Q correction: the set's partition function estimates the full one)
HEAD_SPARSE_GATHER = _env("HEAD_SPARSE_GATHER", True)   # the head's few gathered logits (the target and the hinted tokens; in a patch phase the
                                                     #   K targets) come from x and their rows of W, rounded to bf16 like the matmul's
                                                     #   logits, and log Z from logsumexp, instead of gathers from the [N, V] logits:
                                                     #   the same values up to rounding, and the backward no longer scatters them into a
                                                     #   dense [N, V] zero tensor (16 ms per chunk on stage 7 in the Nov 30 profile)
HEAD_FUSED = _env("HEAD_FUSED", True)               # training, token level: the head's loss and gradients by hand per CE sub-chunk (in
                                                     #   FusedHeadLoss): log Z by one fused reduction over the logits, the target's and
                                                     #   hints' logits gathered from those logits (no row gathers), the backward in one
                                                     #   pass over them (softmax, then a sparse correction at the target and hint
                                                     #   columns), two GEMMs, and W's gradient added once per sub-chunk (HEAD_SET:
                                                     #   index_added on the set's rows). The full head is "the set is every token".
                                                     #   Same math up to rounding; patch phases and validation keep head_loss_fn
HEAD_FUSED_FULL = _env("HEAD_FUSED_FULL", True)      # HEAD_FUSED: the full head too (False: only HEAD_SET's sub-chunks go by hand, the full head
                                                     #   keeps head_loss_fn, with HEAD_SPARSE_GATHER's row gathers if set): pick by the
                                                     #   GPU check (tools/check_head_set_gpu.py prints both full heads)
HEAD_FP32 = _env("HEAD_FP32", False)                 # twin test of the head's precision: the last stage's final state enters the head in
                                                     #   float32, so the final norm and its gains, the head's weights, matmul and logits
                                                     #   are float32 on every head path (full, HEAD_SET, HEAD_FUSED, PATCH), training and
                                                     #   validation alike (the head's code follows its input's dtype). Off: the norm's
                                                     #   output and the logits are rounded to bf16 as before. Costly on a GPU (float32
                                                     #   matmuls, no TF32): for twins
_HEAD_EPS = torch.finfo(torch.bfloat16).eps if HEAD_FP32 else None   # HEAD_FP32: the bf16 norm's epsilon kept, only precision moves
MTP = _env("MTP", (0.0,))                           # multi-token prediction (training only): weights of the extra targets two,
                                                     #   three, ... tokens ahead, read off the same logits as the next token's
                                                     #   (e.g. 0.5,0.25). Annealed to 0 by MTP_END, the farthest target first: with
                                                     #   K extra targets [0, MTP_END] splits into K equal parts and each weight
                                                     #   falls linearly to 0 within its own part (0.5,0.25 and 2/3: the speedrun's
                                                     #   [1,.5,.25->0] -> [1,.5->0] -> [1] over thirds). Validation: next token only
MTP_END = _env("MTP_END", 0.667)
PATCH = _env("PATCH", (1,))                          # patch-level phase(s): patch sizes K, coarse to fine (e.g. 4 or 4,2), each used
                                                     #   until its entry of PATCH_END (fractions of training, increasing; e.g. 0.5 or
                                                     #   0.25,0.5). In a patch phase every stage runs on SEQ_LEN / K positions: a
                                                     #   position is the mean of K consecutive tokens' vectors (embedding, anchors,
                                                     #   value tables), messages carry K times fewer rows, and the last stage scores
                                                     #   each output on the K tokens of the next patch. After the last entry, and in
                                                     #   every validation, the same weights run at token level. Hints are looked up
                                                     #   at token level only (the tables keep filling during the patch phases)
PATCH_END = _env("PATCH_END", (0.0,))
_PATCH_ON = any(k > 1 for k in PATCH)
VAL_PATCH = _env("VAL_PATCH", False)                 # PATCH: a validation inside a patch phase runs at that phase's patch size (the phase of
                                                     #   the validation's step: every rank the same K), so its forward has the training
                                                     #   forward's shape (upstream's pending val/train forward check); its loss is then
                                                     #   the phase's patch-level loss (each patch scored on its K next tokens, divided by
                                                     #   val_tokens as always). Token level after the last phase, as before; training is
                                                     #   untouched. The twin still validates at token level
assert not VAL_PATCH or _PATCH_ON, "VAL_PATCH: only with a PATCH phase"
FUSED_LAST = _env("FUSED_LAST", True)               # the last stage's body gradients too: its loss gradient is local, so nothing
                                                     #   waits on the wire between its forward and backward. The body runs once,
                                                     #   with its graph, instead of once without and again in the backward
TRAIN_STEPS = _env("TRAIN_STEPS", 1950)

# wire codec
R_DIM = _env("R_DIM", 64)                            # coordinates per token on the wire
PROJ = _env("PROJ", 'fixed')                        # none (full width) | fixed | untied | pca | spel (pca, spel: twin-only experiments)
                                                     # spel: one learned projector per boundary on the Stiefel manifold, shared by
                                                     #   sender and receiver (MAPL's SPEL: tangent-projected gradient, Muon step at
                                                     #   CODEC_LR_MULT x lr, polar retraction); owned and updated by the sender
SHORTEN = _env("SHORTEN", 1)                         # k > 1 (twin-only experiment): stage 0 packs k consecutive tokens into one wire
                                                     #   vector (k*d -> R), stages 1..6 run on the k x shorter sequence, stage 7 shifts
                                                     #   the coarse vectors causally back to every token: k x fewer vectors per boundary
SSN = _env("SSN", False)                             # subspace network (as the ReparamSSN reference): every block of stages 0..6 writes only
                                                     #   into one shared seeded R_DIM-dim subspace U around the frozen token code, so a
                                                     #   boundary carries the residual exactly in R_DIM coordinates; stage 0 adds a learned
                                                     #   V x R_DIM subspace embedding; the last stage's blocks stay full rank. Needs
                                                     #   PROJ=fixed, PROJ_SHARED=1, ANCHOR=mapl, ANCHOR_CODE>0 (EMBED_CODE=0 keeps stage 0's learned embedding)
VALUE_ANCHOR = _env("VALUE_ANCHOR", 0.5)            # >0: every block adds lambda x its stage's token vector (stage 0: its token input,
                                                     #   later stages: their anchor) to the attention values, value-embedding style;
                                                     #   lambda is learned per block and starts at this value. 0 = off
VE_RANK = _env("VE_RANK", 0)                         # >0 (needs VALUE_ANCHOR > 0): the values get a dedicated learned token table per
                                                     #   stage, V x VE_RANK times a frozen seeded projection (a value embedding), instead
                                                     #   of the stage's anchor vector
X0_SKIP = _env("X0_SKIP", True)                     # every block adds a learned scalar (starting at 0) times its stage's token vector
                                                     #   to its input: the embedding skip of the NanoGPT speedrun, local to the stage
UNET = _env("UNET", 1.0)                             # >0: U-net skips inside every stage of >= 2 blocks: the output of block i (first
                                                     #   half) is added to the input of block n-1-i, times a learned weight from UNET
VRES = _env("VRES", 0.0)                             # >0: value residual inside a stage: every block after the stage's first mixes that
                                                     #   block's attention values into its own, v <- (1-l) v + l v1, l learned from VRES
ATTN_RES = _env("ATTN_RES", False)                   # inside every stage of >= 2 blocks, softmax attention over depth replaces the
                                                     #   residual sum (Kimi AttnRes, full form, eq. 1-4): each attention / MLP
                                                     #   sublayer reads sum_i a_i v_i over the stage input, the token vector (X0_SKIP)
                                                     #   and the earlier sublayer outputs, a = softmax_i(w . rms_norm(v_i)) with a
                                                     #   learned query w per sublayer (from 0: uniform); the stage output is one more
                                                     #   such read. It subsumes the U-net and x0 skips of those stages (left unused)
VE_RANKS = _env("VE_RANKS", (0, 0, 0, 0, 0, 0, 128, 128))                      # per-stage value-table rank (8 values, 0 = that stage feeds its anchor vector to
                                                     #   the values instead); () = VE_RANK on every stage
VE_S = tuple(VE_RANKS) if VE_RANKS else (VE_RANK,) * NUM_STAGES
assert len(VE_S) == NUM_STAGES and all(0 <= r <= MODEL_DIM for r in VE_S), "VE_RANKS: one rank in 0..MODEL_DIM per stage"
assert not any(VE_S) or VALUE_ANCHOR > 0, "VE_RANK(S) needs VALUE_ANCHOR > 0 (the per-block weight of the value embedding)"
assert not (X0_SKIP or UNET > 0 or VRES > 0 or any(VE_S)) or (not SSN and SHORTEN == 1), "X0_SKIP / UNET / VRES / VE_RANK: no SSN, no SHORTEN"
NG_ORDERS = _env("NG_ORDERS", (2, 3, 4, 5, 6, 8, 11, 14))                    # online n-gram hints on the last stage: context lengths, e.g. 3,4,6,9,14.
                                                     #   Non-trainable statistics (context -> most frequent next token, counts) of the
                                                     #   training tokens this rank has already processed, built from its own loader:
                                                     #   no wire bytes, no parameters. A chunk is looked up before it is inserted;
                                                     #   validation only looks up. Learned gates per (order, count, purity) bucket add
                                                     #   the hinted token to the logits and, under NG_INPUT, its vector to the stage input
NG_SLOTS_LOG2 = _env("NG_SLOTS_LOG2", 28)            # hashed table slots per order (2^28 x 8 bytes = 2.1 GB of GPU memory each)
NG_SLOTS = _env("NG_SLOTS", (26, 27, 27, 28, 28, 30, 30, 30))                      # log2 slots per order (long contexts are mostly distinct and want bigger tables);
                                                     #   () = NG_SLOTS_LOG2 for every order
NG_SL = tuple(NG_SLOTS) if NG_SLOTS else (NG_SLOTS_LOG2,) * len(NG_ORDERS)
assert len(NG_SL) == len(NG_ORDERS), "NG_SLOTS: one log2 size per order"
NG_INPUT = _env("NG_INPUT", True)
NG_SPREAD = _env("NG_SPREAD", True)                 # NG_INPUT: a hint column's misses (bucket 0, gate exactly 0) read spread rows of
                                                     #   the anchor table instead of row 0, so its embedding backward has no giant
                                                     #   row-0 segment (summed serially, ~1 ms a column on rank 7). Same values: a
                                                     #   miss adds 0 either way; on the GPU only the order of the table gradient's sums
NG_FUSE = _env("NG_FUSE", False)                     # NG_INPUT: the hint vector (_hint_vec_fn: K gathered anchor rows and K frozen
                                                     #   code rows, gated and summed) compiled into a few fused kernels instead of
                                                     #   ~60 eager ones per body group (~37 ms a step on rank 7, traced). The same
                                                     #   sums up to rounding (float32 inside a kernel; E's gradient by scatter-add)
NG_CTX = _env("NG_CTX", ())                          # in-window copy hints on the last stage: context lengths, e.g. 2,4,8. Per
                                                     #   order the token that followed the latest earlier occurrence, in the same
                                                     #   1,024-token window, of the context ending here: a fixed function of the
                                                     #   stage's input tokens (no table, no state). Same gates as NG_ORDERS, with
                                                     #   buckets (earlier occurrences) x (distance to the latest one)
NG_TOP2 = _env("NG_TOP2", ())                        # orders of NG_ORDERS whose table also keeps a runner-up continuation per slot
                                                     #   (+4 bytes a slot); its hint is one more column right after the table's first
                                                     #   candidates, with its own gates and NG_DYN row. Candidate 1 is unchanged. On
                                                     #   FB1's data orders 2-3 carry nearly all of it: 5.3% more positions with a right
                                                     #   hint, at ~5% precision (tools/ngram_stats.py --top2)
NG_UP = _env("NG_UP", ())                            # earlier stages (1..6) that also keep a table (their rank's own, filled from
                                                     #   its own loader like the last stage's) and add the hinted tokens' vectors
                                                     #   to their input, each with its own gates. The logit bonus stays on the last
NG_DYN = _env("NG_DYN", True)                       # the logit bonus of a hint also reads the last stage's final state:
                                                     #   bonus = gate[order, bucket] + x_norm . d[order], d learned from zero (how
                                                     #   far to trust each order in this context)
NG_DYN_LR = _env("NG_DYN_LR", 0.004)                 # Adam lr of d (the LM head's: the same read of the same state)
NG_BONUS_CAP = _env("NG_BONUS_CAP", 30.0)             # c > 0: the total bonus B_u that a position's hints put on token u becomes
                                                     #   c tanh(B_u / c), so exp() in the loss stays below e^c however many hints
                                                     #   agree (uncapped, agreeing orders with NG_DYN reads overflowed fp32: loss
                                                     #   inf at step 2,710 of nan_k2_67); 0 = off
NG_SHARE = _env("NG_SHARE", False)                   # twin shortcut (one GPU): one table for all hinted stages, filled by the last
                                                     #   stage; the same hints when SYNC=1, one chunk behind otherwise
NG_LR = _env("NG_LR", 0.05)                          # Adam lr of the hint gates
NG_CB, NG_PB = 6, 4                                  # count buckets (1, 2-3, 4-7, 8-15, 16-63, 64+) x purity buckets (<.5, <.8, <.95, >=.95)
NG_NBK = 1 + NG_CB * NG_PB                           # bucket 0 = no hint
PRED_PASS = _env("PRED_PASS", 0)                     # k > 0: stage 6 also sends its k most likely next tokens (16-bit id + 4-bit
                                                     #   log-prob code each: 2.5k B/token on the boundary-6 forward) and the last
                                                     #   stage reads them as k more hint columns (own gates per (rank, code), NG_DYN
                                                     #   reads). The guesses come from a probe on stage 6's output, detached (its CE
                                                     #   trains the probe only), run once per chunk outside the body's checkpoint
PRED_RANK = _env("PRED_RANK", 64)                    # the probe: logits softcap(rms_norm(x) P^T E^T), E [V, r] (vocab-sized), P [r, d]
PRED_LR = _env("PRED_LR", 0.004)                     # Adam lr of the probe (the LM head's)
PRED_S = NUM_STAGES - 2                              # the predicting stage; its outbound boundary carries the guesses
_PRED_Q = 2.5                                        # log-prob codes per nat: code = min(15, floor(-2.5 log p)), hint bucket 1 + code
_NG_P1 = 0x9E3779B97F4A7C15 - (1 << 64)              # odd 64-bit hash multipliers, written as wrapped int64
_NG_P2 = 0xC2B2AE3D27D4EB4F - (1 << 64)
SSN_FREE = _env("SSN_FREE", 0)                       # SSN: the first SSN_FREE blocks of each stage 0..6 write full rank (a stage-local
                                                     #   scratch: only its U-part crosses the boundary); 0 = every block constrained
PROJ_SHARED = _env("PROJ_SHARED", False)            # fixed/untied: one seeded projection for every boundary, so the wire part of the
                                                     #   residual stream passes a stage unchanged (U^T U = I) instead of being re-projected
AUX_LOSS = _env("AUX_LOSS", 0.0)                    # twin-only: weight of an auxiliary next-token loss on every middle stage's
AUX_STRIDE = _env("AUX_STRIDE", 16)                  #   input (decoded message + anchors), logits against the frozen token code,
                                                     #   on every AUX_STRIDE-th token (scaled back up): messages learn to carry
                                                     #   next-token context directly
PCA_EVERY = _env("PCA_EVERY", 50)                    # PROJ=pca: data steps between refreshes of each boundary's basis to the top
PCA_FIRST = _env("PCA_FIRST", 10)                    #   R eigenvectors of its outgoing vectors' EMA covariance; first refresh after
PCA_BETA = _env("PCA_BETA", 0.5)                     #   PCA_FIRST steps. Sender and receiver share the basis in-process (twin only).
if PROJ == "none":
    R_DIM = MODEL_DIM
ROTATE = _env("ROTATE", True)                        # seeded R x R rotation before quantization
ANCHOR = _env("ANCHOR", 'mapl')                      # none | mapl | add
ANCHOR_ONCE = _env("ANCHOR_ONCE", True)             # stages after the first compute their anchor vector once per body group and
                                                     #   share it among the decode, the token vector (VALUE_ANCHOR / X0_SKIP) and
                                                     #   the encode (mapl): up to three computations become one. The same values; the
                                                     #   uses' gradients then add in bf16 at the shared vector before one backward
                                                     #   (instead of up to three backwards adding into the tables in fp32)
ANCHOR_RANK = _env("ANCHOR_RANK", 32)
ANCHOR_RANKS = _env("ANCHOR_RANKS", (8, 8, 8, 8, 8, 8, 256, 256))              # per-stage anchor rank, 8 values (stage 0's applies under EMBED_CODE); () = ANCHOR_RANK
                                                     #   on every stage. A rank of MODEL_DIM is a full learned token table (rotated basis)
AR_S = tuple(ANCHOR_RANKS) if ANCHOR_RANKS else (ANCHOR_RANK,) * NUM_STAGES
assert len(AR_S) == NUM_STAGES and all(1 <= r <= MODEL_DIM for r in AR_S), "ANCHOR_RANKS: one rank in 1..MODEL_DIM per stage"
NGRAM = _env("NGRAM", 0)                             # >1: every Anchor (stages 1..7; stage 0 under EMBED_CODE) also adds hashed n-gram
                                                     #   tables, n = 2..NGRAM: E_n[hash(ids[t-n+1..t])] @ P_n (learned NGRAM_BUCKETS x
                                                     #   NGRAM_RANK, frozen seeded P_n): causal local context at zero wire bytes
NGRAM_BUCKETS = _env("NGRAM_BUCKETS", 65536)
NGRAM_RANK = _env("NGRAM_RANK", 64)
EMBED_CODE = _env("EMBED_CODE", True)               # stage 0's token input is the same frozen code x gains + a rank-ANCHOR_RANK
                                                     #   learned table (as the ReparamSSN reference's fixed embedding): the
                                                     #   V x d learned embedding's 51.5M parameters go to FFN width
ANCHOR_CODE = _env("ANCHOR_CODE", 1.0)                # >0: anchors also add a frozen seeded full-width token code (unit RMS per
                                                     #   token; a seed-derived constant, not a parameter) times learned
                                                     #   per-coordinate gains initialized to this value: full token identity at
                                                     #   every stage, where the rank-ANCHOR_RANK table alone gives 32 dims
FWD_BITS = _env("FWD_BITS", 4)
FWD_LEVELS = _env("FWD_LEVELS", "lloyd")             # lloyd (per-token RMS) | uniform (per-token absmax)
SCALE_BYTES = _env("SCALE_BYTES", 1)                 # bytes of each quantized row's scale: 2 = bf16; 1 = one log-domain byte under
                                                     #   a float32 header per message (the largest log2 scale), steps of 1/8 octave
                                                     #   (backward rounded up, so stochastic rounding stays unbiased), 255 = zero row
assert SCALE_BYTES in (1, 2), "SCALE_BYTES: 1 | 2"
BWD_BITS = _env("BWD_BITS", 2)                       # unbiased stochastic rounding
SPARSE_BWD = _env("SPARSE_BWD", 1.0)                 # <1: send this fraction of token-gradient rows, importance-
                                                     # sampled and scaled by 1/pi (unbiased); 1 = every row
EDGE_BOOST = _env("EDGE_BOOST", False)               # boundary 0 grads and boundary 6 acts get fwd+bwd bits
                                                     # (wansim sec. 13: costs 7-11%, mostly the boundary-6 leg)
R_DIMS = _env("R_DIMS", (8, 8, 8, 8, 4, 4, 32))                          # per-boundary codec ("mixed boundary ranks"): 7 values each, boundary b joins
FWD_BITS_B = _env("FWD_BITS_B", (4, 4, 4, 4, 4, 4, 3))                  #   stages b and b+1: coordinates, forward bits, backward bits and backward row
BWD_BITS_B = _env("BWD_BITS_B", (2, 2, 2, 2, 2, 2, 2))                  #   fraction. () / (-1.0,) = the scalar flag above on every boundary
SPARSE_BWD_B = _env("SPARSE_BWD_B", (-1.0,))
R_B = tuple(R_DIMS) if R_DIMS else (R_DIM,) * BOUNDARIES
FB_B = tuple(FWD_BITS_B) if FWD_BITS_B else (FWD_BITS,) * BOUNDARIES
BB_B = tuple(BWD_BITS_B) if BWD_BITS_B else (BWD_BITS,) * BOUNDARIES
SP_B = tuple(SPARSE_BWD_B) if SPARSE_BWD_B != (-1.0,) else (SPARSE_BWD,) * BOUNDARIES
assert len(R_B) == len(FB_B) == len(BB_B) == len(SP_B) == BOUNDARIES, "per-boundary codec flags take one value per boundary"
assert not R_DIMS or (PROJ in ("fixed", "untied", "spel") and not PROJ_SHARED and not SSN and SHORTEN == 1), \
    "R_DIMS needs an independent projection per boundary: PROJ fixed/untied/spel, no PROJ_SHARED, SSN or SHORTEN"
assert all(b == 16 or (r * b) % 8 == 0 for r, fb, bb in zip(R_B, FB_B, BB_B) for b in (fb, bb)), \
    "coordinates x bits must fill whole bytes on every leg"
BWD_EDEN = _env("BWD_EDEN", (6,))                      # boundaries whose backward leg uses EDEN instead of stochastic rounding: a fresh random
                                                     #   rotation per message, two rounds of random signs + Hadamard (one round leaves a
                                                     #   ~1% bias at 2 bits; its 2R sign bits ride in the header), round to
                                                     #   nearest onto the Lloyd-Max grid against the row's RMS, and the row's scale
                                                     #   times ||y||^2 / <y, y_hat>, rounded stochastically between neighbouring codes
                                                     #   of the 1-byte log grid: unbiased over the rotation, at well below stochastic
                                                     #   rounding's MSE at equal bits (EDEN, arXiv 2108.08842; Quartet II's MS-EDEN)
assert all(0 <= b < BOUNDARIES and BB_B[b] != 16 and R_B[b] >= 8 and R_B[b] & (R_B[b] - 1) == 0 for b in BWD_EDEN) \
    and (not BWD_EDEN or SCALE_BYTES == 1), "BWD_EDEN: quantized backward legs of boundaries 0..6 with R a power of 2 >= 8; SCALE_BYTES=1"
LOCAL_IDS = _env("LOCAL_IDS", True)                  # gray zone: token ids from each rank's own loader
STRIDE_B = _env("STRIDE_B", ())                      # twin experiment, per boundary: only every k-th position (the last of each group
                                                     #   of k tokens) crosses, at the boundary's full R: k x fewer vectors. The receiver
                                                     #   puts them back at those positions (zeros elsewhere) and its attention reads
                                                     #   them. () = every position
ROT_B = _env("ROT_B", ())                            # per boundary: position t is projected onto slice (t mod k) of one seeded
                                                     #   orthonormal basis (k * R <= d), so k neighbouring positions together cover
                                                     #   k * R dimensions at the bytes of R. () = one fixed projection
DEC_NORM = _env("DEC_NORM", False)                   # the receiver soft-normalizes the decoded message, x / sqrt(mean(x^2) + 0.01),
                                                     #   and scales it by learned per-coordinate gains before adding its anchor
DEC_MLP = _env("DEC_MLP", 0)                         # >0: the receiver adds a learned nonlinear expansion of the R coordinates,
                                                     #   W2 relu(W1 z)^2 with DEC_MLP hidden units (W2 starts at zero)
ST_B = tuple(STRIDE_B) if STRIDE_B else (1,) * BOUNDARIES
RT_B = tuple(ROT_B) if ROT_B else (1,) * BOUNDARIES
assert len(ST_B) == len(RT_B) == BOUNDARIES, "STRIDE_B / ROT_B take one value per boundary"
assert all(k == 1 for k in ST_B + RT_B) or (PROJ == "fixed" and not PROJ_SHARED and not SSN and SHORTEN == 1 and LOCAL_IDS), \
    "STRIDE_B / ROT_B need PROJ=fixed with independent projections and local token ids"
assert all(SEQ_LEN % k == 0 for k in ST_B + RT_B) and all(k * r <= MODEL_DIM for k, r in zip(RT_B, R_B)), \
    "STRIDE_B / ROT_B: k must divide the sequence length, and ROT_B needs k * R <= MODEL_DIM"
assert all(a == 1 or b == 1 for a, b in zip(ST_B, RT_B)), "STRIDE_B and ROT_B are alternatives on a boundary"
assert not (DEC_NORM or DEC_MLP) or (PROJ == "fixed" and not SSN and SHORTEN == 1), "DEC_NORM / DEC_MLP: PROJ=fixed, no SSN or SHORTEN"

# optimization (baseline values where they exist)
MUON_LR = _env("MUON_LR", 0.03)
MUON_WD = _env("MUON_WD", 0.05)
MUON_MU = _env("MUON_MU", 0.95)
MUON_MU0 = _env("MUON_MU0", 0.85)                    # momentum warmup start
MUON_MU_WARM = _env("MUON_MU_WARM", 300)             # steps of momentum warmup
NS_ITERS = _env("NS_ITERS", 12)
NS_POLAR = _env("NS_POLAR", 7)                       # k > 0: Muon orthogonalizes with k Polar Express steps (arXiv 2505.16932: per step the
                                                     #   minimax odd quintic for the current singular-value interval, from [2^-12, 1],
                                                     #   cushion 0.02, safety 1.01) instead of NS_ITERS steps of the quintic (2, -1.5,
                                                     #   0.5). k = 7 maps [2^-12, 1] to 1 +- 0.002 (12 of the old steps leave 2^-12 at
                                                     #   0.80 and 1e-4 at 0.39; 7 Polar steps give 0.998 and 0.68) at 7/12 of the matmuls
NORMUON = _env("NORMUON", 0.95)                       # > 0: after the orthogonalisation, divide the update by the root of an EMA
                                                     #   (this decay, e.g. 0.95) of its squared entries per neuron (rows of a tall
                                                     #   matrix, columns of a wide one), then restore its Frobenius norm
MUON_CWD = _env("MUON_CWD", False)                   # cautious weight decay: Muon decays only the entries whose update has the
                                                     #   weight's sign (the step is already shrinking them)
NORMUON_STAGES = _env("NORMUON_STAGES", (-1.0,))     # per-stage NORMUON decay (0 = plain Muon on that stage); (-1.0,) = NORMUON on every
                                                     #   stage. NorMuon tolerates delay worse than Muon (Zmushko et al.): e.g. on
                                                     #   stages 6-7 only, whose gradients are fresh
MUON_MU_STAGES = _env("MUON_MU_STAGES", (-1.0,))     # per-stage Muon momentum target (the warm-up still starts at MUON_MU0); (-1.0,) =
                                                     #   MUON_MU on every stage. Higher momentum helps stale stages under delay
MUON_HYPERBALL = _env("MUON_HYPERBALL", False)       # MuonH (arXiv 2606.16899): each Muon matrix lives on the Frobenius sphere of
                                                     #   its initial norm R: the update is scaled to norm R (step lr * R), no weight
                                                     #   decay, and the weight is projected back after error feedback; a matrix that
                                                     #   starts at zero keeps plain Muon with weight decay
MUON_SPLIT = _env("MUON_SPLIT", False)               # Muon orthogonalizes each attention head's rows of q, k and v apart ("Muon Split",
                                                     #   GLM-5 p. 5; DeepSeek V4.1, Kimi K3): every head moves at the same scale instead
                                                     #   of the strong heads dominating. A head's block is better conditioned than the
                                                     #   stack, so Newton-Schulz converges further: q/k/v steps also grow (toward
                                                     #   sqrt(rows) in Frobenius norm)
assert NORMUON_STAGES == (-1.0,) or len(NORMUON_STAGES) == NUM_STAGES, "NORMUON_STAGES: one decay per stage"
assert MUON_MU_STAGES == (-1.0,) or len(MUON_MU_STAGES) == NUM_STAGES, "MUON_MU_STAGES: one momentum per stage"
EMBED_LR = _env("EMBED_LR", 0.7)
HEAD_LR = _env("HEAD_LR", 0.004)
SCALAR_LR = _env("SCALAR_LR", 0.015)
ANCHOR_LR = _env("ANCHOR_LR", 0.7)
OPT = _env("OPT", "muon")                            # muon (baseline) | track3 (Track-3 record #46 stack)
assert not MUON_SPLIT or OPT == "muon", "MUON_SPLIT: OPT=muon"
MUON_BATCH = _env("MUON_BATCH", True)               # Muon.step orthogonalizes the matrices of one shape (MUON_SPLIT: of one head-block
                                                     #   shape) in one batched call instead of one call each (fewer launches: rank 7's
                                                     #   update was launch-bound, 9.4 ms of wall over 5.6 ms of kernels); the same math,
                                                     #   rounded by batched instead of single matmuls
assert not ATTN_RES or (all(k == 1 for k in LOOPS) and not SSN), "ATTN_RES: no LOOPS, no SSN"
assert set(CANON) <= set("AC") and len(set(CANON)) == len(CANON), "CANON: sites A (attention input) and/or C (MLP input)"
assert not CANON or (not SSN and not ATTN_RES and (CANON_STAGES == (-1,) or all(0 <= s < NUM_STAGES for s in CANON_STAGES))), \
    "CANON: stages 0..7 (or -1 = all); not with SSN or ATTN_RES"
assert len(MLP_DEPTH) == NUM_STAGES and all(m >= 1 for m in MLP_DEPTH), "MLP_DEPTH: one depth >= 1 per stage"
assert all(m == 1 for m in MLP_DEPTH) or not (SSN or ATTN_RES), "MLP_DEPTH: not with SSN or ATTN_RES"
assert "C" not in CANON or all(m == 1 for s, m in enumerate(MLP_DEPTH) if CANON_STAGES == (-1,) or s in CANON_STAGES), \
    "CANON site C and MLP_DEPTH > 1 on one stage: not combined (which of the MLPs would it feed?)"
assert BACKOUT == -1 or (0 <= BACKOUT <= LAYERS[-1] and LOOPS[-1] == 1 and not ATTN_RES), \
    "BACKOUT: -1, or 0..the last stage's blocks; the last stage without LOOPS or ATTN_RES"

def canon_sites(s):
    """CANON: the sites ("A", "C") of stage s's blocks."""
    return CANON if CANON_STAGES == (-1,) or s in CANON_STAGES else ""
assert OPT != "track3" or not any(VE_S), "VE_RANK(S): the Track-3 wiring has no role for the value tables yet"
assert OPT != "track3" or not (NG_ORDERS or NG_CTX), "NG_ORDERS / NG_CTX: the Track-3 wiring has no role for the hint gates yet"
assert BODY_SPLIT >= 1 and (BODY_SPLIT == 1 or PROJ != "pca"), "BODY_SPLIT: not with PROJ=pca (its statistics count calls)"
assert not VE_GATE or VALUE_ANCHOR > 0, "VE_GATE needs VALUE_ANCHOR > 0"
assert not NG_DYN or NG_ORDERS or NG_CTX, "NG_DYN needs NG_ORDERS or NG_CTX"
assert HEAD_SAMPLE == 0 or (0 < HEAD_FREQ and HEAD_FREQ + HEAD_SAMPLE < VOCAB_SIZE), "HEAD_SAMPLE: frequent + sampled tokens below the vocabulary"
assert not _PATCH_ON or (len(PATCH) == len(PATCH_END) and all(k >= 1 and SEQ_LEN % k == 0 for k in PATCH)
                         and all(0 < e <= 1 for e in PATCH_END) and list(PATCH_END) == sorted(PATCH_END)
                         and LOCAL_IDS and not DOC_MASK and SHORTEN == 1 and not SSN and NGRAM < 2 and not NG_UP and not NG_CTX
                         and HEAD_SAMPLE == 0 and AUX_LOSS == 0 and all(k == 1 for k in ST_B + RT_B) and all(q == 1 for q in SP_B)), \
    "PATCH: sizes that divide SEQ_LEN with as many increasing PATCH_END in (0, 1]; local ids; no DOC_MASK, SHORTEN, SSN, NGRAM, NG_UP, NG_CTX, HEAD_SAMPLE, AUX_LOSS, strides, sparse backward"
assert XROW >= 0 and (XROW == 0 or (not DOC_MASK and SHORTEN == 1 and all(k == 1 for k in ST_B) and all(XROW % k == 0 for k in PATCH))), \
    "XROW: w >= 0, a multiple of every PATCH size; not with DOC_MASK, SHORTEN or STRIDE_B (one position per token or patch)"
assert not XROW_FLEX or XROW > 0, "XROW_FLEX: needs XROW"
assert not any(MTP) or (HEAD_SAMPLE == 0 and all(w >= 0 for w in MTP) and 0 < MTP_END <= 1), "MTP: weights >= 0, 0 < MTP_END <= 1, not with HEAD_SAMPLE"
assert not HEAD_SET or (len(HEAD_SET) == len(HEAD_SET_END) and all(0 < n <= VOCAB_SIZE for n in HEAD_SET)
                        and all(a < b for a, b in zip((0.0,) + tuple(HEAD_SET_END), HEAD_SET_END)) and HEAD_SET_END[-1] <= 1
                        and HEAD_SAMPLE == 0 and not any(MTP) and math.gcd(HEAD_SET_STRIDE, VOCAB_SIZE) == 1) \
    and (HEAD_SET or not HEAD_SET_LOGQ), \
    "HEAD_SET: one size in 1..V per phase, increasing HEAD_SET_END in (0, 1]; not with HEAD_SAMPLE or MTP; a stride coprime with V; HEAD_SET_LOGQ needs HEAD_SET"
assert not HEAD_FUSED or (FUSED_HEAD and HEAD_SAMPLE == 0 and not any(MTP)), "HEAD_FUSED: with FUSED_HEAD; not with HEAD_SAMPLE or MTP"
assert not NG_UP or ((NG_ORDERS or NG_CTX) and NG_INPUT and all(1 <= u <= NUM_STAGES - 2 for u in NG_UP)), \
    "NG_UP: middle stages only, with NG_ORDERS or NG_CTX and NG_INPUT"
assert not (NG_ORDERS or NG_CTX) or (NGRAM < 2 and LOCAL_IDS and ANCHOR != "none" and not SSN and SHORTEN == 1), \
    "NG_ORDERS / NG_CTX: local token ids and anchors (the hinted token's vector); not with the learned NGRAM tables, SSN or SHORTEN"
assert GC_EVERY >= 0, "GC_EVERY: 0 (automatic collection) or a period in data steps"
assert set(NG_TOP2) <= set(NG_ORDERS), "NG_TOP2: a subset of NG_ORDERS"
assert 0 <= NG_BONUS_CAP < 80, "NG_BONUS_CAP: 0 (off) or a cap well below fp32's exp limit (88.7)"
assert PRED_PASS >= 0 and (PRED_PASS == 0 or (NG_ORDERS and PRED_RANK > 0 and OPT == "muon" and not _PATCH_ON
                                              and ST_B[PRED_S] == 1 and PROJ in ("fixed", "untied", "none"))), \
    "PRED_PASS: k >= 0; with NG_ORDERS (the last stage's hint path), OPT=muon, no PATCH or stride on boundary 6"
T3_HORIZON = _env("T3_HORIZON", 0)                   # track3 schedule end; 0 = TRAIN_STEPS / 0.928 (as in #46)
ANCHOR_LR_T3 = _env("ANCHOR_LR_T3", 0.1)             # track3: Adam lr of the anchor tables (embed role)
CODEC_LR_MULT = _env("CODEC_LR_MULT", 1.0)           # Muon lr multiplier for encoder/decoder
ADAM_WD = _env("ADAM_WD", 0.001)
ADAM_B_TOK = _env("ADAM_B_TOK", (0.8, 0.95))         # Adam betas of the vocabulary tables (embedding, head, anchor, value tables)
ADAM_B_SCAL = _env("ADAM_B_SCAL", (0.8, 0.95))       # Adam betas of the 1-D parameters (gains, biases, per-block scalars)
assert len(ADAM_B_TOK) == 2 and len(ADAM_B_SCAL) == 2, "ADAM_B_TOK / ADAM_B_SCAL: beta1,beta2"
COOLDOWN = _env("COOLDOWN", 0.7)                     # fraction of training in linear decay
COOLDOWN_ADAM = _env("COOLDOWN_ADAM", -1.0)          # >= 0: the Adam groups' own cooldown fraction (the matrices keep COOLDOWN)
LR_FLOOR = _env("LR_FLOOR", 0.0)                     # the cooldown ends at this fraction of the peak lr instead of 0
LR_POWER = _env("LR_POWER", 1.0)                     # cooldown shape: floor + (1 - floor) * (remaining fraction) ** LR_POWER
MUON_MU_COOL = _env("MUON_MU_COOL", 0)               # Muon momentum returns to MUON_MU0 over this many final steps
EMA_LOOK = _env("EMA_LOOK", 0.6)                     # > 0: EMA-Nesterov lookahead for the Muon/Adam path. The forward (and the
                                                     #   gradient) is taken at x + s b, b the EMA of the per-update displacement,
                                                     #   s = EMA_LOOK x (lr / peak lr); the update then starts from that point
EMA_LOOK_BETA = _env("EMA_LOOK_BETA", 0.99)
EMA_LOOK_START = _env("EMA_LOOK_START", 300)         # first data step with the lookahead on
EMA_LOOK_END = _env("EMA_LOOK_END", 0.67)            # ... and the fraction of training after which it is off
LR_STAGE = _env("LR_STAGE", (1.0,) * NUM_STAGES)     # per-stage multiplier on every learning rate of the stage
assert len(LR_STAGE) == NUM_STAGES and all(m > 0 for m in LR_STAGE), "LR_STAGE: one positive multiplier per stage"

# staleness handling, cadence, replicas, readout
LOOKAHEAD = _env("LOOKAHEAD", (0.0,) * 8)            # per-stage lambda: forward at x_v + lambda*tau*dx
EF = _env("EF", 1.0)                                 # update-level error feedback: x <- x - (1+c) u + c u_prev
EF_DELAY = _env("EF_DELAY", False)                    # c = EF * mean staleness (in updates) of the update's gradients,
                                                     # the per-stage-delay EF of the PipeDream study; False: c = EF
UPDATES_PER_STEP = _env("UPDATES_PER_STEP", 1)       # gray zone: >1 = several updates per data step
CADENCE = _env("CADENCE", 'pipetempo')                 # uniform | pipetempo (gray zone) | lastfine (twin experiment: the last stage
                                                     #   updates after every chunk, the others as UPDATES_PER_STEP says. With many
                                                     #   chunks this is what the last stage could do alone on sub-batches of one
                                                     #   message: it needs no gradient from the wire, so its updates cost no messages)
UPDATE_WINDOWS = _env("UPDATE_WINDOWS", ())          # per-stage chunks per optimizer update, replacing the cadence's windows (pipetempo
                                                     #   at 8 stages: 7,6,5,4,3,2,1,1); e.g. 7,6,5,4,3,2,2,2 = one update per step on
                                                     #   ranks 6 and 7 instead of one per chunk. One replica. The lr scale and the
                                                     #   staleness in updates follow each stage's window as for any cadence
assert not UPDATE_WINDOWS or (len(UPDATE_WINDOWS) == NUM_STAGES and min(UPDATE_WINDOWS) >= 1), \
    "UPDATE_WINDOWS: one window (chunks per update, >= 1) per stage"
LR_BATCH_EXP = _env("LR_BATCH_EXP", 0.5)             # lr scale (window/step)^exp, for shorter and longer windows
EF_ADAM = _env("EF_ADAM", True)                      # False: EF on the Muon matrices only, not on the Adam groups (embedding, head,
                                                     # anchors, scalars): Adam is the delay-sensitive optimizer and stage 0 the stalest
EF_STAGES = _env("EF_STAGES", (-1.0,))               # per-stage constant EF coefficients c_0..c_7 (overrides EF / EF_DELAY);
                                                     # (-1.0,) = off. Measured: c = delay over-corrects, a constant c = 1-2 helps
assert EF_STAGES == (-1.0,) or len(EF_STAGES) == NUM_STAGES, "EF_STAGES: one coefficient per stage"
_EF_ON = EF > 0 or (EF_STAGES != (-1.0,) and any(c > 0 for c in EF_STAGES))
EF_RAMP = _env("EF_RAMP", 300)                         # > 0: the EF coefficient ramps linearly from 0 over this many data steps
                                                     #   (async runs bump early, where updates are large); 0: off
ZCLIP = _env("ZCLIP", 0.0)                           # > 0: per-stage adaptive gradient clipping (ZClip, arXiv 2504.02507): the norm
                                                     #   of each update's accumulated gradient is tested against EMAs of its mean and
                                                     #   variance; a z-score above ZCLIP scales the gradient down to mean + ZCLIP * std
ZCLIP_ALPHA = _env("ZCLIP_ALPHA", 0.97)              # EMA factor of the norm statistics
ZCLIP_WARM = _env("ZCLIP_WARM", 25)                  # updates that only collect statistics
assert EF_RAMP >= 0 and ZCLIP >= 0 and 0 < ZCLIP_ALPHA < 1, "EF_RAMP >= 0, ZCLIP >= 0, 0 < ZCLIP_ALPHA < 1"
ANCHOR_INIT_RMS = _env("ANCHOR_INIT_RMS", 0.0)        # >0: anchors start as random token codes of this per-coordinate RMS (an
                                                     # embedding-like scale is 1), not zero, so later stages see token identity at step 0
LR_WARMUP = _env("LR_WARMUP", 0)                     # linear lr warmup over this many data steps (0: none, as the baseline)
REPLICAS = _env("REPLICAS", 1)                       # gray zone: co-located replicas per stage
SYNC_EVERY = _env("SYNC_EVERY", 50)                  # replica averaging period in steps
OUTER_LR = _env("OUTER_LR", 1.0)
OUTER_MOM = _env("OUTER_MOM", 0.0)
OUTER_EVERY = _env("OUTER_EVERY", 0)                 # H > 0 with REPLICAS=1: DiLoCo with one replica. A slow copy of each stage takes an
                                                     #   outer step lr * (delta + mom * m), m <- mom * m + delta (OUTER_LR, OUTER_MOM),
                                                     #   at the first update at or after every H-th data step; the trained (inner)
                                                     #   weights restart from it. No data split. Validation reads the inner weights
assert OUTER_EVERY >= 0 and (OUTER_EVERY == 0 or (REPLICAS == 1 and OPT == "muon")), \
    "OUTER_EVERY: one replica (REPLICAS=1; replicas sync every SYNC_EVERY) and OPT=muon"
EMA_READOUT = _env("EMA_READOUT", 0.0)               # gray zone: >0 = validate EMA weights (decay per step)
EMA_TAIL = _env("EMA_TAIL", 0.6)                     # lam > 0 (gray zone; the user's call, Nov 28): validate (1 - lam) x + lam EMA(x),
                                                     #   Track 3's Tail-EMA readout. The EMA of every tensor but the token embedding
                                                     #   starts at EMA_TAIL_START of training (as a copy) and moves 1 / EMA_TAIL_TAU
                                                     #   of the way to the weights after every data step. Training is unchanged
EMA_TAIL_TAU = _env("EMA_TAIL_TAU", 150.0)
EMA_TAIL_START = _env("EMA_TAIL_START", 0.8)
assert EMA_TAIL == 0 or (0 < EMA_TAIL <= 1 and EMA_TAIL_TAU >= 1 and 0 <= EMA_TAIL_START < 1 and EMA_READOUT == 0 and OPT == "muon"), \
    "EMA_TAIL: lam in (0, 1], tau >= 1, start in [0, 1); not with EMA_READOUT; OPT=muon (track3 has its own Tail-EMA)"
CUT_SKEW = _env("CUT_SKEW", 0.625)                   # rank s runs round(CUT_SKEW*s) extra pairs per step (wansim sec. 13-14)
assert RECV_AHEAD < max(CHUNKS, 1) or RECV_AHEAD == 0 or (
    PAUSE_DELIVER and RECV_AHEAD + round(CUT_SKEW * (NUM_STAGES - 2)) - round(CUT_SKEW * (NUM_STAGES - 1)) <= CHUNKS), \
    "RECV_AHEAD >= CHUNKS: with a >= M rank 6 sends, in a step with no validation, activations that rank 7 consumes two " \
    "steps later, past the next pause; the send is not deferred and deadlocks the pause (tests/test_wansim.py). Only with " \
    "PAUSE_DELIVER and a + round(CUT_SKEW * 6) - round(CUT_SKEW * 7) <= CHUNKS: then the one such activation per step is " \
    "rank 7's first forward of its step, the chunk PAUSE_DELIVER receives before the pause (AsyncPipe checks it)"
SNAPSHOTS = CUT_SKEW > 0                             # skewed cuts validate per-stage snapshots of x_V
assert EMA_LOOK == 0 or (REPLICAS == 1 and OPT == "muon"), "EMA_LOOK: one replica, OPT=muon (track3 has its own lookahead)"
assert not ROPE_TABLE or not DOC_MASK, "ROPE_TABLE: rows without document masks (the tables travel where the masks would)"
assert not EARLY_RECOMPUTE or (RECOMPUTE and REPLICAS == 1 and not NG_UP and not PRED_PASS and AUX_LOSS == 0), \
    "EARLY_RECOMPUTE: needs RECOMPUTE; not with replicas or forward side effects on stages 0..6 (NG_UP hint tables, PRED_PASS, AUX_LOSS)"
# ---- CONFIG END ----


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
#        Seeded constants (no comm)    #
########################################

def _seeded_orthonormal(rows, cols, seed):
    """rows x cols with orthonormal columns (rows >= cols), identical on every rank."""
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(rows, cols, generator=g, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    return q.to(torch.float32)

def _lloyd_max_gaussian(bits, iters=300):
    """Optimal 2**bits-level quantizer for N(0, 1): returns levels (ascending)."""
    n = 2 ** bits
    cdf = lambda t: 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))
    pdf = lambda t: math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)
    levels = [-3.0 + 6.0 * (i + 0.5) / n for i in range(n)]
    for _ in range(iters):
        th = [-math.inf] + [(levels[i] + levels[i + 1]) / 2 for i in range(n - 1)] + [math.inf]
        new = []
        for i in range(n):
            a, b = th[i], th[i + 1]
            pa = 0.0 if a == -math.inf else pdf(a)
            pb = 0.0 if b == math.inf else pdf(b)
            mass = (1.0 if b == math.inf else cdf(b)) - (0.0 if a == -math.inf else cdf(a))
            new.append((pa - pb) / max(mass, 1e-300))
        levels = new
    return torch.tensor(levels, dtype=torch.float32)



########################################
#             Architecture             #
########################################

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim: int, out_dim: int = 0):
        super().__init__()
        self.q = Linear(dim, dim)
        self.k = Linear(dim, dim)
        self.v = Linear(dim, dim)
        self.proj = Linear(dim, out_dim or dim)      # SSN: out_dim = R_DIM coordinates, mapped to the model width by U

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int, out_dim: int = 0):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, out_dim or dim)

class Block(nn.Module):
    def __init__(self, dim: int, hdim: int, head_dim: int, out_dim: int = 0, vres: bool = False, canon: str = "",
                 depth: int = 1):
        super().__init__()
        self.attn = CausalSelfAttention(dim, head_dim, out_dim)
        self.mlp = MLP(dim, hdim, out_dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        for k in range(1, depth):                        # MLP_DEPTH: the block's further MLPs, each behind its own norm
            setattr(self, f"mlp_{k}", MLP(dim, hdim, out_dim))
            setattr(self, f"norm2_{k}", RMSNorm(dim))
        for site in canon:                               # CANON: 4 taps per channel, flat (Adam's scalar group), zero at first
            setattr(self, f"canon_{site.lower()}", nn.Parameter(torch.zeros(4 * dim)))
        if VALUE_ANCHOR > 0:
            self.ve_lambda = nn.Parameter(torch.full((1,), float(VALUE_ANCHOR)))
        if X0_SKIP:
            self.x0_lambda = nn.Parameter(torch.zeros(1))
        if VE_GATE:
            self.ve_gate = nn.Parameter(torch.zeros(dim // head_dim, 12))
        if XSA:
            self.xsa_alpha = nn.Parameter(torch.zeros(dim // head_dim))
        if vres:                                         # VRES: every block of a stage but its first
            self.vres_lambda = nn.Parameter(torch.full((1,), float(VRES)))

class ValueTable(nn.Module):
    """VE_RANK: a per-stage value embedding E[ids] @ P; E is vocab-sized (learned), P a frozen seeded projection."""
    def __init__(self, rank: int, dim: int, stage: int):
        super().__init__()
        self.E = nn.Parameter(torch.zeros(VOCAB_SIZE, rank))
        self.register_buffer("P", _seeded_orthonormal(dim, rank, _SEED_VE + stage).T.contiguous(), persistent=False)

class Anchor(nn.Module):
    """Per-stage token anchor E[ids] @ P (MAPL factorized anchor); E is vocab-sized."""
    def __init__(self, rank_a: int, dim: int, stage: int):
        super().__init__()
        self.E = nn.Parameter(torch.zeros(VOCAB_SIZE, rank_a))
        self.register_buffer("P", _seeded_orthonormal(dim, rank_a, _SEED_ANCHOR + stage).T.contiguous(),
                             persistent=False)
        if ANCHOR_CODE > 0:
            self.code_gains = nn.Parameter(torch.full((dim,), float(ANCHOR_CODE)))
        for n in range(2, NGRAM + 1):
            setattr(self, f"E{n}", nn.Parameter(torch.zeros(NGRAM_BUCKETS, NGRAM_RANK)))
            self.register_buffer(f"P{n}", _seeded_orthonormal(dim, NGRAM_RANK, _SEED_NGRAM + 100 * stage + n).T.contiguous(),
                                 persistent=False)

def _ngram_ids(ids, n):
    """Bucket of the n-gram that ends at each position (positions before the sequence start read the pad id VOCAB_SIZE):
    a prime-weighted sum mod 2^31-1 (no int64 overflow), then mod NGRAM_BUCKETS."""
    mults = (1_000_003, 998_244_353, 1_000_000_007, 1_000_000_009)
    T = ids.size(1)
    h = torch.zeros_like(ids, dtype=torch.int64)
    for j in range(n):
        prev = F.pad(ids.long(), (j, 0), value=VOCAB_SIZE)[:, :T]
        h = h + prev * mults[j]
    return (h % 2_147_483_647) % NGRAM_BUCKETS

_AUX = []  # AUX_LOSS: the middle stages' auxiliary loss terms of the current chain, summed into its loss by the twin

def _aux_ce(x, targets):
    """Next-token cross-entropy (sum) of activations x against the frozen token code as output embedding (softcap 15)."""
    h = F.rms_norm(x, (x.size(-1),))
    logits = (h @ _token_code(x.device).T.to(h.dtype)).float() / math.sqrt(x.size(-1))
    logits = 15 * logits * (logits.square() + 15**2).rsqrt()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")

_CODE = {}
def _token_code(device):
    """ANCHOR_CODE's frozen token code, VOCAB_SIZE x MODEL_DIM with unit RMS per row; every rank derives it from one seed."""
    key = str(device)
    if key not in _CODE:
        c = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=torch.Generator().manual_seed(_SEED_CODE))
        _CODE[key] = (c * c.square().mean(-1, keepdim=True).rsqrt()).to(device=device, dtype=torch.bfloat16)
    return _CODE[key]

def stage_layer_ranges():
    starts, s = [], 0
    for n in LAYERS:
        starts.append((s, s + n))
        s += n
    return starts

def _ngram_params():
    """NGRAM tables: (NGRAM - 1) x NGRAM_BUCKETS x NGRAM_RANK per Anchor module (stages 1..7, and stage 0 under EMBED_CODE)."""
    if NGRAM < 2:
        return 0
    mods = (NUM_STAGES - 1 if ANCHOR != "none" else 0) + (1 if EMBED_CODE else 0)
    return mods * (NGRAM - 1) * NGRAM_BUCKETS * NGRAM_RANK

def fit_ffn_hidden(dim=MODEL_DIM):
    """Largest multiple of 64 FFN width such that the full model fits the baseline cap."""
    if FFN_HIDDEN > 0:
        return FFN_HIDDEN
    if SSN:
        return _fit_ffn_hidden_ssn(dim)
    n_layers = sum(LAYERS)
    embed = VOCAB_SIZE * AR_S[0] + dim if EMBED_CODE else VOCAB_SIZE * dim          # EMBED_CODE: rank table + code gains
    fixed = embed + VOCAB_SIZE * dim + VOCAB_SIZE + 2 * dim                         # embed, head(+bias), norm1/norm2
    fixed += n_layers * (4 * (dim * dim + dim) + 2 * dim + dim + (VALUE_ANCHOR > 0) + int(X0_SKIP))   # attn + norms + mlp.proj bias (+ per-block scalars)
    fixed += (n_layers - NUM_STAGES) * int(VRES > 0)                                 # value-residual weights
    fixed += n_layers * (dim // HEAD_DIM) * (12 * int(VE_GATE) + int(XSA))           # value-embedding gates, XSA gates
    fixed += VOCAB_SIZE * sum(VE_S)                                                  # value embeddings
    if UNET > 0:
        fixed += sum(n // 2 for n in LAYERS if n >= 2)                               # U-net skip weights
    if ATTN_RES:
        fixed += sum((2 * n + 1) * dim for n in LAYERS if n >= 2)                    # depth queries
    fixed += (len(NG_ORDERS) + len(NG_TOP2) + len(NG_CTX)) * NG_NBK * (1 + int(NG_INPUT) + len(NG_UP))   # hint gates
    fixed += (len(NG_ORDERS) + len(NG_TOP2) + len(NG_CTX)) * dim * int(NG_DYN)                           # ... their state reads
    if PRED_PASS:                                                                    # the guess columns' gates and reads (last stage), the probe
        fixed += PRED_PASS * (NG_NBK * (1 + int(NG_INPUT)) + dim * int(NG_DYN)) + PRED_RANK * (VOCAB_SIZE + dim)
    if ANCHOR != "none":
        fixed += VOCAB_SIZE * sum(AR_S[1:]) + (NUM_STAGES - 1) * (dim if ANCHOR_CODE > 0 else 0)
    fixed += _ngram_params()
    if PROJ == "untied":
        fixed += 2 * dim * sum(R_B)
    if PROJ == "spel":
        fixed += dim * sum(R_B)
    if DEC_NORM:
        fixed += BOUNDARIES * dim
    if DEC_MLP > 0:
        fixed += sum(DEC_MLP * r + dim * DEC_MLP for r in R_B)
    fixed += sum(4 * dim * len(canon_sites(s)) * n for s, n in enumerate(LAYERS))   # CANON's taps
    fixed += int(BACKOUT >= 0)                                                       # BACKOUT's scalar
    per_hidden = n_layers * (2 * dim + 1)
    return int((203_828_352 - fixed) // per_hidden) // 64 * 64

def mlp_depth_hidden(hdim, m, dim=MODEL_DIM):
    """MLP_DEPTH: the width of each of a block's m MLPs, so that their weights, biases and norms take no more than the one
    MLP of width hdim and its norm: the largest multiple of 64 (of 8 below 64, for test-sized models) with
    m ((2 dim + 1) h + dim) + m dim <= (2 dim + 1) hdim + 2 dim."""
    if m == 1:
        return hdim
    h = ((2 * dim + 1) * hdim + 2 * dim - 2 * m * dim) // (m * (2 * dim + 1))
    return h // 64 * 64 if h >= 64 else h // 8 * 8

def _ssn_constrained(i):
    """SSN: does global block i write into the shared subspace? Every block outside the last stage does, except the first
    SSN_FREE blocks of each stage (full-rank writes that the next boundary projects onto U)."""
    if not SSN or i >= sum(LAYERS) - LAYERS[-1]:
        return False
    lo = 0
    for n in LAYERS:
        if i < lo + n:
            return i - lo >= SSN_FREE
        lo += n
    return True

def _fit_ffn_hidden_ssn(dim):
    """fit_ffn_hidden for SSN: constrained blocks' output projections are R_DIM x in (+ R_DIM bias); stage 0 adds a
    V x R_DIM subspace embedding; anchors, code gains and the stage-0 rank table as in the dense model."""
    K = R_DIM
    embed = VOCAB_SIZE * AR_S[0] + dim if EMBED_CODE else VOCAB_SIZE * dim          # EMBED_CODE: rank table + code gains
    fixed = embed + VOCAB_SIZE * K                                    # stage-0 token input + subspace embedding
    fixed += VOCAB_SIZE * dim + VOCAB_SIZE + 2 * dim                  # head (+bias), norm1/norm2
    fixed += VOCAB_SIZE * sum(AR_S[1:]) + (NUM_STAGES - 1) * dim     # anchors + their code gains
    fixed += _ngram_params()
    per_hidden = 0
    for i in range(sum(LAYERS)):
        fixed += int(VALUE_ANCHOR > 0)                                    # ve_lambda
        if _ssn_constrained(i):
            fixed += 3 * (dim * dim + dim) + (K * dim + K) + 2 * dim + K  # q,k,v; attn.proj to K; norms; mlp.proj bias
            per_hidden += dim + 1 + K                                     # mlp.fc row + bias, mlp.proj column (K)
        else:
            fixed += 4 * (dim * dim + dim) + 2 * dim + dim
            per_hidden += 2 * dim + 1
    return int((203_828_352 - fixed) // per_hidden) // 64 * 64

_SSN_U = {}
def _ssn_basis(device, dtype=torch.float32):
    """SSN's shared subspace: the PROJ_SHARED boundary basis (seed _SEED_PROJ), d x R_DIM orthonormal."""
    key = (str(device), dtype)
    if key not in _SSN_U:
        _SSN_U[key] = _seeded_orthonormal(MODEL_DIM, R_DIM, _SEED_PROJ).to(device=device, dtype=dtype)
    return _SSN_U[key]

class GPT(nn.Module):
    """The full model, built on every rank for the frozen parameter cap; stages take their parts."""
    def __init__(self, vocab_size: int = VOCAB_SIZE, model_dim: int = MODEL_DIM):
        super().__init__()
        hdim = fit_ffn_hidden(model_dim)
        if EMBED_CODE:
            assert ANCHOR_CODE > 0, "EMBED_CODE: the code gains start at ANCHOR_CODE"
            self.embed = Anchor(AR_S[0], model_dim, 0)
        else:
            self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        if NGRAM > 1:
            assert ANCHOR != "none" and SHORTEN == 1 and OPT != "track3", "NGRAM: needs anchors; no SHORTEN, no track3"
        firsts = {lo for lo, _ in stage_layer_ranges()}   # the first block of each stage (VRES: it is the source)
        stage_of = [s for s, n in enumerate(LAYERS) for _ in range(n)]
        self.blocks = nn.ModuleList([Block(model_dim, mlp_depth_hidden(hdim, MLP_DEPTH[stage_of[i]], model_dim), HEAD_DIM,
                                           R_DIM if _ssn_constrained(i) else 0, vres=VRES > 0 and i not in firsts,
                                           canon=canon_sites(stage_of[i]), depth=MLP_DEPTH[stage_of[i]])
                                     for i in range(sum(LAYERS))])
        if SSN:
            assert PROJ == "fixed" and PROJ_SHARED and ANCHOR == "mapl" and ANCHOR_CODE > 0, \
                "SSN needs PROJ=fixed PROJ_SHARED=1 ANCHOR=mapl ANCHOR_CODE>0 (EMBED_CODE=0: stage 0 keeps a learned embedding)"
            assert 0 <= SSN_FREE < min(LAYERS[:-1]), "SSN_FREE: every stage 0..6 keeps at least one constrained block"
            self.sub_embed = nn.Parameter(torch.empty(vocab_size, R_DIM))
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)
        if any(VE_S):
            self.ves = nn.ModuleDict({str(s): ValueTable(VE_S[s], model_dim, s) for s in range(NUM_STAGES) if VE_S[s] > 0})
        self.anchors = nn.ModuleDict({str(s): Anchor(AR_S[s], model_dim, s)
                                      for s in range(1, NUM_STAGES)} if ANCHOR != "none" else {})
        if PROJ == "untied":
            self.enc = nn.ParameterDict({str(b): nn.Parameter(torch.empty(R_B[b], model_dim))
                                         for b in range(BOUNDARIES)})
            self.dec = nn.ParameterDict({str(b): nn.Parameter(torch.empty(model_dim, R_B[b]))
                                         for b in range(BOUNDARIES)})


########################################
#        Online n-gram hints           #
########################################

class NgramHints:
    """NG_ORDERS: per order n a hashed table  (the n tokens ending at a position) -> (candidate next token, how often it
    followed, how often the context was seen), kept as plain tensors on this rank's GPU. They are statistics of training
    tokens this rank has already processed, read from its own loader: nothing here is trained and nothing crosses a wire.
    One update per slot per call (the earliest occurrence in the chunk); a slot's candidate is replaced when it stops being
    the majority continuation; a colliding context ages the slot by one and takes it over once it is down to one sighting."""
    def __init__(self, orders, slots_log2, device, top2=()):
        self.orders = tuple(orders)
        sizes = tuple(slots_log2) if isinstance(slots_log2, (tuple, list)) else (slots_log2,) * len(self.orders)
        self.masks = [(1 << b) - 1 for b in sizes]
        # 8 bytes per slot, all int16: a 15-bit signature of the context (0 = empty), the token id minus 32768,
        # and the two counts (they saturate at 32767). The orders may differ in size. Each field is one flat buffer of
        # the orders' segments, 2^b + 1 elements each: an order's table is the first 2^b elements of its segment, and
        # insert writes the updates it discards to the last (the dump), which nothing reads (lookup's slots are
        # h & mask < 2^b, and every reader sees the per-order views). So one gather reads a field for every order, and one
        # sort orders a chunk's updates of every order.
        self.top2 = [n in tuple(top2) for n in self.orders]          # NG_TOP2: a runner-up (token, count) per slot, listed orders
        seg = [(1 << b) + 1 for b in sizes]
        self.offsets = [sum(seg[:k]) for k in range(len(seg))]
        self._flat = {name: torch.zeros(sum(seg), dtype=torch.int16, device=device) for name in ("sig", "tok", "agree", "total")}
        self._full = {name: [f[o:o + n] for o, n in zip(self.offsets, seg)] for name, f in self._flat.items()}
        buf = lambda b, on: torch.zeros((1 << b) + 1, dtype=torch.int16, device=device) if on else None   # noqa: E731
        self._full.update({name: [buf(b, t) for b, t in zip(sizes, self.top2)] for name in ("tok2", "agree2")})   # per order
        self.sig, self.tok, self.agree, self.total, self.tok2, self.agree2 = (
            [None if t is None else t[:-1] for t in self._full[name]] for name in ("sig", "tok", "agree", "total", "tok2", "agree2"))
        col = lambda v: torch.tensor(v, dtype=torch.int64, device=device).view(-1, 1, 1)   # noqa: E731  [orders, 1, 1]
        self._n, self._mask, self._off = col(self.orders), col(self.masks), col(self.offsets)
        self._dump = self._off + self._mask + 1                          # each order's dump in the flat buffers
        self._cb = torch.tensor([2, 4, 8, 16, 64], dtype=torch.int16, device=device)          # count bucket edges
        self._pb = torch.tensor([0.5, 0.8, 0.95], dtype=torch.float32, device=device)         # purity bucket edges

    @staticmethod
    def _hash(ids, n):
        """ids [B, T] int64 -> hash [B, T] of the n tokens ending at each position, and which positions have n tokens."""
        T = ids.size(1)
        h = torch.zeros_like(ids)
        for j in range(n):
            h = (h ^ F.pad(ids, (j, 0), value=0)[:, :T]) * _NG_P1 + (j + 1)
        h = (h ^ (h >> 29)) * _NG_P2
        return h ^ (h >> 32), (torch.arange(T, device=ids.device) >= n - 1).expand_as(ids)

    def _slot_sig(self, h, k):
        return h & self.masks[k], (((h >> 40) & 0x7FFF) | 1).to(torch.int16)   # slot, nonzero signature

    def hashes(self, ids):
        """ids [B, T] -> every order's hash [orders, B, T] (int64): _hash(ids, n) for each order n, from one chain of the
        longest order's steps (order n's chain is its first n steps), kept at each order and finished once for all."""
        ids = ids.long()
        T, N = ids.size(1), max(self.orders)
        p = F.pad(ids, (N - 1, 0), value=0)                              # p[:, N-1-j : N-1-j+T]: ids shifted right by j
        h, kept = None, {}
        for j in range(N):
            s = p[:, N - 1 - j:N - 1 - j + T]
            h = (s if h is None else h ^ s) * _NG_P1 + (j + 1)           # (0 ^ s = s: the chain starts from zeros)
            if j + 1 in self.orders:
                kept[j + 1] = h
        h = torch.stack([kept[n] for n in self.orders])
        h = (h ^ (h >> 29)) * _NG_P2
        return h ^ (h >> 32)

    def _buckets(self, agree, total):
        """1 + count bucket * NG_PB + purity bucket (int64), from a candidate's count and its slot's total (int16)."""
        cb = torch.bucketize(agree, self._cb, right=True)               # the edges at or below the count
        pb = torch.bucketize(agree.float() / total.clamp(min=1).float(), self._pb, right=True)
        return 1 + cb * NG_PB + pb

    @torch.no_grad()
    def lookup(self, ids, h=None):
        """-> hinted token [B, T, K] (int64) and bucket [B, T, K] (int64; 0 = no hint, else 1 + count bucket * NG_PB + purity bucket).
        h: hashes(ids), if made already. Every order at once, from one gather per field."""
        h = self.hashes(ids) if h is None else h
        T = h.size(-1)
        valid = torch.arange(T, device=h.device) >= self._n - 1          # [orders, 1, T]: the positions with n tokens
        slot = (h & self._mask) + self._off                              # [orders, B, T] in the flat buffers
        sig = (((h >> 40) & 0x7FFF) | 1).to(torch.int16)
        F_ = self._flat
        osig, agree, total = F_["sig"][slot], F_["agree"][slot], F_["total"][slot]
        hit = valid & (osig == sig) & (agree > 0)
        toks = [torch.where(hit, F_["tok"][slot].long() + 32768, 0)]
        bkts = [torch.where(hit, self._buckets(agree, total), 0)]
        for k in range(len(self.orders)):                                # NG_TOP2: the runner-ups, after every first candidate
            if not self.top2[k]:
                continue
            s = slot[k] - self.offsets[k]
            ag2 = self.agree2[k][s]
            hit2 = valid[k] & (osig[k] == sig[k]) & (ag2 > 0)
            toks.append(torch.where(hit2, self.tok2[k][s].long() + 32768, 0)[None])
            bkts.append(torch.where(hit2, self._buckets(ag2, total[k]), 0)[None])
        return torch.cat(toks).permute(1, 2, 0).contiguous(), torch.cat(bkts).permute(1, 2, 0).contiguous()

    @torch.no_grad()
    def insert(self, ids, targets, h=None):
        """Every order at once, fixed shapes, no host synchronization: each position computes its slot's update (positions
        without n tokens: their order's dump), in slot order across all orders; the earliest occurrence of each slot (the
        first in one stable sort) writes it, the others write their order's dump. The same tables as selecting each order's
        earliest occurrences first. h: hashes(ids), if made already."""
        h = self.hashes(ids) if h is None else h
        O, B, T = h.shape
        n = B * T
        valid = torch.arange(T, device=h.device) >= self._n - 1
        slot = torch.where(valid, (h & self._mask) + self._off, self._dump).reshape(-1)   # in the flat buffers
        sig = (((h >> 40) & 0x7FFF) | 1).to(torch.int16).reshape(-1)
        order = torch.argsort(slot, stable=True)                          # order k's positions: places k*n .. (k+1)*n - 1
        ss = slot[order]
        first = torch.ones_like(ss, dtype=torch.bool)
        first[1:] = ss[1:] != ss[:-1]                                    # the earliest occurrence of each slot in this chunk
        slot, sig = ss, sig[order]
        y = (targets.long().reshape(-1) - 32768).to(torch.int16)[order % n]
        dst = torch.where(first.view(O, n), ss.view(O, n), self._dump.view(O, 1)).reshape(-1)   # its slot or its order's dump
        F_ = self._flat
        osig, otok = F_["sig"][slot], F_["tok"][slot]
        oag, otot = F_["agree"][slot].int(), F_["total"][slot].int()
        same = (osig == sig) & (otot > 0)
        cont = same & (otok == y)                                        # the candidate followed again
        lost = same & ~cont & (2 * oag < otot + 1)                       # another token followed and the candidate is no longer the majority
        take = ~same & (otot <= 1)                                       # empty slot, or a colliding context seen once: take it over
        fresh = lost | take
        one = torch.ones_like(otot)
        F_["sig"][dst] = torch.where(fresh, sig, osig)
        F_["tok"][dst] = torch.where(fresh, y, otok)
        nag = torch.where(fresh, one, torch.where(cont, oag + 1, torch.where(same, oag, torch.minimum(oag, otot - 1))))
        ntot = torch.where(fresh, one, torch.where(same, otot + 1, otot - 1))
        sat = ntot > 32767                                               # saturate: halve both counts, keeping their ratio
        F_["agree"][dst] = torch.where(sat, nag // 2, nag).to(torch.int16)
        F_["total"][dst] = torch.where(sat, ntot // 2, ntot).to(torch.int16)
        for k in range(O):     # NG_TOP2 runner-up: a replaced candidate 1 (count 1), else the latest other token while its own
            if not self.top2[k]:                                         # count is <= 1 (a stronger one decays); per order
                continue
            r = slice(k * n, (k + 1) * n)
            s, d = slot[r] - self.offsets[k], dst[r] - self.offsets[k]   # in this order's own buffers (dump: 2^b)
            otok2, oag2 = self._full["tok2"][k][s], self._full["agree2"][k][s].int()
            same_, cont_, lost_, take_ = same[r], cont[r], lost[r], take[r]
            cont2 = same_ & ~cont_ & ~lost_ & (otok2 == y[r]) & (oag2 > 0)
            other = same_ & ~cont_ & ~lost_ & ~cont2
            ntok2 = torch.where(lost_, otok[r], torch.where(other & (oag2 <= 1), y[r], otok2))
            nag2 = torch.where(lost_, one[r], torch.where(cont2, oag2 + 1, torch.where(other, torch.where(oag2 <= 1, one[r], oag2 - 1),
                                                                                       oag2)))
            nag2 = torch.where(take_, torch.zeros_like(nag2), torch.where(~same_ & ~take_, torch.minimum(nag2, ntot[r]), nag2))
            self._full["tok2"][k][d] = ntok2
            self._full["agree2"][k][d] = torch.where(sat[r], nag2 // 2, nag2).clamp(max=32767).to(torch.int16)

@torch.no_grad()
def context_hints(ids, orders):
    """NG_CTX: -> hinted token [B, T, K] and bucket [B, T, K] (int64; 0 = the context did not occur earlier in the window,
    else 1 + count bucket * NG_PB + distance bucket). The hint at position t is ids[p + 1] for the latest p < t whose n
    tokens ending at p equal the n tokens ending at t, so it reads nothing after t."""
    ids = ids.long()
    T = ids.size(1)
    pos = torch.arange(T, device=ids.device).expand_as(ids)
    toks, bkts = [], []
    for n in orders:
        h, valid = NgramHints._hash(ids, n)
        h = torch.where(valid, h, -1 - pos)                              # a position without n tokens matches nothing
        order = torch.argsort(h, dim=1, stable=True)                     # equal contexts become neighbours, positions ascending
        hs = h.gather(1, order)
        same = F.pad(hs[:, 1:] == hs[:, :-1], (1, 0))                    # the sorted neighbour is the latest earlier occurrence
        seen_s = pos - torch.where(same, torch.zeros_like(pos), pos).cummax(1).values   # earlier occurrences so far
        prev_s = torch.where(same, F.pad(order[:, :-1], (1, 0)), torch.zeros_like(pos))
        seen, prev = torch.empty_like(pos).scatter_(1, order, seen_s), torch.empty_like(pos).scatter_(1, order, prev_s)
        hit, dist = seen > 0, pos - prev
        cb = (seen >= 2).long() + (seen >= 4) + (seen >= 8) + (seen >= 16) + (seen >= 64)
        pb = (dist <= 256).long() + (dist <= 64) + (dist <= 16)
        bkts.append(torch.where(hit, 1 + cb * NG_PB + pb, torch.zeros_like(cb)))
        toks.append(torch.where(hit, ids.gather(1, (prev + 1).clamp(max=T - 1)), torch.zeros_like(cb)))
    return torch.stack(toks, -1), torch.stack(bkts, -1)

_NG = {}
def _ngram_hints(device, stage=NUM_STAGES - 1):
    key = str(device) if NG_SHARE or stage == NUM_STAGES - 1 else (str(device), stage)
    if key not in _NG:
        _NG[key] = NgramHints(NG_ORDERS, NG_SL, device, top2=NG_TOP2)
    return _NG[key]

def _hint_vec_fn(gate, rows, ht, E, P, code=None, gains=None):
    """GPTStage._hint_vec's arithmetic: sum_k gate[..., k] * E[rows[..., k]] @ P (+ gains * sum_k gate[..., k] * code[ht[..., k]]
    under ANCHOR_CODE), the K columns one after another in bf16. NG_FUSE compiles it: inductor fuses each sum's gathers,
    products and adds into one kernel (in float32, rounded once), and the backward into reductions plus one scatter-add
    into E; the same sums up to rounding."""
    K = ht.size(-1)
    a = sum(gate[..., k:k + 1] * F.embedding(rows[..., k], E).to(torch.bfloat16) for k in range(K))
    a = a @ P.to(torch.bfloat16)
    if code is not None:
        a = a + sum(gate[..., k:k + 1] * F.embedding(ht[..., k], code) for k in range(K)) * gains.to(torch.bfloat16)
    return a

_SPREAD = {}
def _spread_rows(shape, device):
    """NG_SPREAD: a table row for every slot of a hint tensor's shape, consecutive slots on consecutive rows (mod V), so no
    row takes more than ceil(numel / V) of them."""
    key = (tuple(shape), str(device))
    if key not in _SPREAD:
        _SPREAD[key] = torch.arange(math.prod(shape), device=device).view(shape) % VOCAB_SIZE
    return _SPREAD[key]


########################################
#        Functional compute kernels    #
########################################

def _lin(x, w, b=None):
    return F.linear(x, w.type_as(x), None if b is None else b.type_as(x))

def _rope_freq(head_dim, device):
    f = (1 / 1024) ** torch.linspace(0, 1, steps=head_dim // 4, dtype=torch.float32, device=device)
    return torch.cat([f, f.new_zeros(head_dim // 4)])

def _rotary(x_BTHD, freq):
    pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
    theta = torch.outer(pos, freq)[None, :, None, :]
    cos, sin = theta.cos(), theta.sin()
    x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat((y1, y2), 3).type_as(x_BTHD)

_ROPE = {}
def _rope_table(T, freq):
    """ROPE_TABLE: _rotary's cos and sin for positions 0 .. T-1, [T, head_dim // 2] float32, by _rotary's own ops; built once
    per (T, device) outside the compiled blocks. Every stage's freq is _rope_freq(HEAD_DIM)."""
    key = (T, str(freq.device))
    if key not in _ROPE:
        theta = torch.outer(torch.arange(T, dtype=torch.float32, device=freq.device), freq)
        _ROPE[key] = (theta.cos(), theta.sin())
    return _ROPE[key]

def _rotary_tab(x_BTHD, cos, sin):
    """_rotary with its cos and sin given as [T, head_dim // 2] tables (ROPE_TABLE)."""
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat((y1, y2), 3).type_as(x_BTHD)

_XROW = {}
def _xrow_ctx(B, T, freq, w=None):
    """XROW's constants for a group of B rows of T positions: RoPE cos and sin [B * T, head_dim // 2] at positions 0 .. B*T-1
    along the stream (angles in float64, so the far positions keep their precision), varlen_attn's offsets [0, B * T] (on
    the GPU under XROW_FLEX: the band's block mask instead) and the window in positions, w (XROW // K in a PATCH phase;
    default XROW). Built outside the compiled blocks, once per shape."""
    w = XROW if w is None else w
    key = (B, T, w, str(freq.device))
    if key not in _XROW:
        n = B * T
        theta = torch.outer(torch.arange(n, dtype=torch.float64, device=freq.device), freq.double())
        cu = _xrow_band(n, w, freq.device) if XROW_FLEX and freq.is_cuda else \
            torch.tensor([0, n], dtype=torch.int32, device=freq.device)
        _XROW[key] = (theta.cos().float(), theta.sin().float(), cu, w)
    return _XROW[key]

_XBAND = {}
def _xrow_band(n, w, device):
    """XROW_FLEX: FlexAttention's block mask of the band over a stream of n positions (each attends to itself and the w
    before it), once per (n, w, device)."""
    key = (n, w, str(device))
    if key not in _XBAND:
        def band(b, h, qi, ki):
            return (qi >= ki) & (qi - ki <= w)
        _XBAND[key] = create_block_mask(band, None, None, n, n, device=device, _compile=torch.device(device).type == "cuda")
    return _XBAND[key]

def _xrow_flex(q, k, v, bm):
    """XROW_FLEX: q, k, v [B, T, H, D] as one stream, attention under the band's block mask bm (scale 0.12)."""
    B, T, H, D = q.shape
    y = flex_attention(*(t.reshape(1, B * T, H, D).transpose(1, 2) for t in (q, k, v)), block_mask=bm, scale=0.12)
    return y.transpose(1, 2).reshape(B, T, H, D)

def _rotary_at(x_BTHD, cos, sin):
    """_rotary with the angles' cos and sin given per position: [B * T, head_dim // 2] (XROW's positions along the stream)."""
    B, T = x_BTHD.shape[:2]
    cos, sin = cos.view(B, T, 1, -1), sin.view(B, T, 1, -1)
    x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), 3).type_as(x_BTHD)

def _xrow_attn(q, k, v, cu, w):
    """XROW: the B rows of q, k, v [B, T, H, D] as one stream of B*T positions, each attending to itself and the w
    positions before it (scale 0.12, as the row attention). Returns [B, T, H, D]."""
    B, T, H, D = q.shape
    n = B * T
    if q.is_cuda and XROW_FLEX:                          # cu: the band's block mask (_xrow_ctx)
        return _xrow_flex(q, k, v, cu)
    if q.is_cuda:
        y = varlen_attn(q.reshape(n, H, D), k.reshape(n, H, D), v.reshape(n, H, D), cu, cu, n, n, scale=0.12,
                        window_size=(w, 0))
        return y.view(B, T, H, D)
    pos = torch.arange(n, device=q.device)
    band = (pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] <= w)
    y = F.scaled_dot_product_attention(*(t.reshape(1, n, H, D).transpose(1, 2) for t in (q, k, v)), attn_mask=band, scale=0.12)
    return y.transpose(1, 2).reshape(B, T, H, D)

def block_fn(x, W, p, freq, doc, U=None, ve=None, x0=None, v1=None):
    """One transformer block (the baseline's math) on weights W[p + name]. SSN: an output projection with R_DIM rows
    writes R_DIM subspace coordinates, mapped to the model width by U (d x R_DIM). Returns (x, the attention values)."""
    if x0 is not None:                                   # X0_SKIP: the stage's token vector re-enters at every block
        x = x + W[p + "x0_lambda"].type_as(x) * x0
    a, v = _attn_sub(x, W, p, freq, doc, U, ve, v1)
    x = x + a
    x = x + _mlp_sub(x, W, p, U)
    k = 1
    while f"{p}mlp_{k}.fc.weight" in W:                  # MLP_DEPTH: the block's further MLPs, each a residual step
        x = x + _mlp_sub(x, W, p, U, k)
        k += 1
    return x, v

def _canon(h, w):
    """CANON: h + a depthwise causal convolution of h along each row, taps w (4 x D, flat): h_t + sum_k w_k h_{t-k} for
    k = 0..3, positions before the row's start reading 0 (nothing crosses a row)."""
    w = w.view(4, -1).type_as(h)
    T = h.size(1)
    out = h + w[0] * h
    for k in range(1, 4):
        out = out + w[k] * F.pad(h, (0, 0, k, 0))[:, :T]
    return out

def _attn_sub(x, W, p, freq, doc, U=None, ve=None, v1=None):
    """block_fn's attention sublayer on its pre-norm input x: (its update to the residual stream, the attention values).
    doc: None, DOC_MASK's document ids [B, T], or under XROW the group's constants (_xrow_ctx)."""
    B, T, D = x.shape
    nh, hd = D // HEAD_DIM, HEAD_DIM
    h = F.rms_norm(x, (D,), weight=W[p + "norm1.gains"].type_as(x))
    if p + "canon_a" in W:                               # CANON site A
        h = _canon(h, W[p + "canon_a"])
    q = _lin(h, W[p + "attn.q.weight"], W[p + "attn.q.bias"]).view(B, T, nh, hd)
    k = _lin(h, W[p + "attn.k.weight"], W[p + "attn.k.bias"]).view(B, T, nh, hd)
    v = _lin(h, W[p + "attn.v.weight"], W[p + "attn.v.bias"]).view(B, T, nh, hd)
    if ve is not None:                                   # VALUE_ANCHOR: token identity straight into the values
        vev = ve.view(B, T, nh, hd)
        if VE_GATE:                                      # ... per head and token, through a gate read from 12 input channels
            vev = vev * (2 * torch.sigmoid(_lin(h[..., :12], W[p + "ve_gate"]))).unsqueeze(-1)
        v = v + W[p + "ve_lambda"].type_as(v) * vev
    if v1 is not None:                                   # VRES: mix in the values of the stage's first block
        lam = W[p + "vres_lambda"].type_as(v)
        v = (1 - lam) * v + lam * v1
    q, k = F.rms_norm(q, (hd,)), F.rms_norm(k, (hd,))
    xrow = XROW and isinstance(doc, tuple) and len(doc) == 4   # doc: XROW's constants for this group (_xrow_ctx); None = rows alone
    if xrow:
        q, k = _rotary_at(q, doc[0], doc[1]), _rotary_at(k, doc[0], doc[1])
    elif isinstance(doc, tuple):                         # ROPE_TABLE: the rows' cos and sin tables (_rope_table); rows alone
        q, k = _rotary_tab(q, *doc), _rotary_tab(k, *doc)
        doc = None
    else:
        q, k = _rotary(q, freq), _rotary(k, freq)
    if KEY_OFFSET:                                       # the dims RoPE leaves unrotated (freq 0) take the previous position's key
        still = (freq == 0).repeat(2)
        if xrow:                                         # ... along the stream: a row's first key takes the previous row's last
            kf = k.reshape(B * T, nh, hd)
            k = torch.where(still, torch.cat((kf[:1], kf[:-1]), 0), kf).view(B, T, nh, hd)
        else:
            k = torch.where(still, torch.cat((k[:, :1], k[:, :-1]), 1), k)
    if xrow:
        y = _xrow_attn(q, k, v, doc[2], doc[3])
    elif doc is None:
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           scale=0.12, is_causal=True).transpose(1, 2)
    else:
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        mask = (doc[:, :, None] == doc[:, None, :]) & causal
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=mask[:, None], scale=0.12).transpose(1, 2)
    if XSA:                                              # remove (a learned share of) each head's output along the token's own value
        vf, yf = v.float(), y.float()
        along = (yf * vf).sum(-1, keepdim=True) / vf.square().sum(-1, keepdim=True).clamp(min=1e-8)
        y = (yf - torch.tanh(W[p + "xsa_alpha"]).float().view(1, 1, nh, 1) * along * vf).type_as(y)
    y = y.contiguous().view(B, T, nh * hd)
    a = _lin(y, W[p + "attn.proj.weight"], W[p + "attn.proj.bias"])
    return (a if a.size(-1) == D else a @ U.T.type_as(a)), v

def _mlp_sub(x, W, p, U=None, k=0):
    """block_fn's MLP sublayer on its pre-norm input x: its update to the residual stream. k: MLP_DEPTH's k-th MLP."""
    D = x.size(-1)
    n, f = ("norm2", "mlp") if k == 0 else (f"norm2_{k}", f"mlp_{k}")
    h = F.rms_norm(x, (D,), weight=W[p + n + ".gains"].type_as(x))
    if k == 0 and p + "canon_c" in W:                    # CANON site C (not with MLP_DEPTH > 1)
        h = _canon(h, W[p + "canon_c"])
    h = _lin(h, W[p + f + ".fc.weight"], W[p + f + ".fc.bias"]).relu().square()
    m = _lin(h, W[p + f + ".proj.weight"], W[p + f + ".proj.bias"])
    return m if m.size(-1) == D else m @ U.T.type_as(m)

def _attnres_mix(vals, w):
    """ATTN_RES: sum_i a_i vals[i], a = softmax over i of w . rms_norm(vals[i]), per token (the RMSNorm keeps large outputs
    from dominating the weights)."""
    logits = torch.stack([(F.rms_norm(v.float(), (v.size(-1),)) * w.float()).sum(-1) for v in vals])
    a = logits.softmax(0).to(vals[0].dtype)
    out = a[0].unsqueeze(-1) * vals[0]
    for i in range(1, len(vals)):
        out = out + a[i].unsqueeze(-1) * vals[i]
    return out

def blocks_fn(x, W, prefixes, loops, freq, doc, U=None, ve=None, x0=None, unet_w=None, snap=-1):
    """A stage's blocks, `loops` times. unet_w (UNET): the outputs of the first n // 2 blocks re-enter, weighted, at the
    inputs of the last n // 2 in reverse order. VRES: blocks after the first receive the first block's attention values.
    snap >= 0 (BACKOUT; one loop): returns (x, the residual stream after block `snap`, 0 = the input)."""
    if snap >= 0:
        xs = x if snap == 0 else None
        v1, skips, n = None, [], len(prefixes)
        for i, p in enumerate(prefixes):
            if unet_w is not None and i >= n - n // 2:
                x = x + unet_w[i - (n - n // 2)].type_as(x) * skips.pop()
            x, v = block_fn(x, W, p, freq, doc, U, ve, x0, v1)
            if VRES > 0 and i == 0:
                v1 = v
            if unet_w is not None and i < n // 2:
                skips.append(x)
            if i + 1 == snap:
                xs = x
        return x, xs
    n = len(prefixes)
    if ATTN_RES and "attnres_w" in W:                    # softmax over depth instead of the residual sum (and the U-net/x0 skips)
        w = W["attnres_w"]
        vals, v1 = [x] + ([x0] if x0 is not None else []), None
        for i, p in enumerate(prefixes):
            a, v = _attn_sub(_attnres_mix(vals, w[2 * i]), W, p, freq, doc, U, ve, v1)
            if VRES > 0 and i == 0:
                v1 = v
            vals.append(a)
            vals.append(_mlp_sub(_attnres_mix(vals, w[2 * i + 1]), W, p, U))
        return _attnres_mix(vals, w[2 * n])
    for _ in range(loops):
        v1, skips = None, []
        for i, p in enumerate(prefixes):
            if unet_w is not None and i >= n - n // 2:
                x = x + unet_w[i - (n - n // 2)].type_as(x) * skips.pop()
            x, v = block_fn(x, W, p, freq, doc, U, ve, x0, v1)
            if VRES > 0 and i == 0:
                v1 = v
            if unet_w is not None and i < n // 2:
                skips.append(x)
    return x

_HEAD = {}
@torch.no_grad()
def head_subsets(device, targets, n_sub):
    """HEAD_SAMPLE: token ids [n_sub, HEAD_FREQ + HEAD_SAMPLE] per sub-chunk: the frequent set (this rank's running target
    counts, updated with this chunk), then a uniform sample without replacement from all other tokens. The samples of
    a chunk are consecutive blocks of one fresh random order of those tokens (wrapping around), so over a chunk every
    token is sampled the same number of times, give or take one, instead of a Poisson number."""
    key = str(device)
    if key not in _HEAD:
        _HEAD[key] = (torch.zeros(VOCAB_SIZE, dtype=torch.int64, device=device), torch.Generator(device=device).manual_seed(_SEED_HEAD))
    cnt, gen = _HEAD[key]
    cnt += torch.bincount(targets.reshape(-1), minlength=VOCAB_SIZE)
    freq = cnt.topk(HEAD_FREQ).indices
    score = torch.rand(VOCAB_SIZE, device=device, generator=gen)
    score[freq] = 2.0                                                        # the frequent tokens sort last
    rest = score.argsort()[:VOCAB_SIZE - HEAD_FREQ]                          # a random order of all other tokens
    at = (torch.arange(n_sub, device=device)[:, None] * HEAD_SAMPLE + torch.arange(HEAD_SAMPLE, device=device)) % rest.numel()
    return torch.cat((freq.expand(n_sub, -1), rest[at]), 1)

def head_set_size(frac):
    """HEAD_SET: the candidate set's size at this fraction of training; 0 = the full head."""
    return next((n for n, end in zip(HEAD_SET, HEAD_SET_END) if frac < end), 0)

_HSET = {}
@torch.no_grad()
def head_sets(device, targets, ht, hbk, n_sub, size):
    """HEAD_SET: token ids [n_sub, size], one candidate set per CE sub-chunk of the chunk's rows (targets [n, ...]: tokens, or
    in a PATCH phase each patch's K next tokens with -1 beyond the window): its distinct targets
    first, then its distinct hinted tokens (bucket > 0), then the other tokens in the order i * HEAD_SET_STRIDE mod V,
    each sub-chunk starting `size` places after the previous one (from where the previous call stopped). Fixed shape, no
    host sync; the warm-up (WARM_SHAPES) leaves the start where it was."""
    V, E, n = VOCAB_SIZE, CE_SEQS, targets.size(0)
    key = str(device)
    if key not in _HSET:
        perm = torch.arange(V, device=device) * HEAD_SET_STRIDE % V
        _HSET[key] = [0, torch.empty_like(perm).scatter_(0, perm, torch.arange(V, device=device))]   # start, each token's place
    start, place = _HSET[key]

    def per_sub(t):                                      # [n, ...] -> [n_sub, rest], rows past n filled with the dump column V
        t = t.reshape(n, -1)
        if n_sub * E > n:
            t = torch.cat((t, t.new_full((n_sub * E - n, t.size(1)), V)))
        return t.reshape(n_sub, -1)
    prio = torch.full((n_sub, V + 1), 2, dtype=torch.int64, device=device)   # 0 target, 1 hinted, 2 other; column V: dump
    if ht is not None:
        prio.scatter_(1, per_sub(torch.where(hbk > 0, ht, V)), 1)
    prio.scatter_(1, per_sub(torch.where(targets >= 0, targets.long(), V)), 0)   # -1 (PATCH: beyond the window): none
    starts = (start + torch.arange(n_sub, device=device) * size) % V
    order = (place[None, :] - starts[:, None]) % V
    if not _WARMING[0]:
        _HSET[key][0] = (start + n_sub * size) % V
    return (prio[:, :V] * V + order).topk(size, dim=1, largest=False).indices

def _softcap(z):
    if SOFTCAP == "asym":                # range (0, 23), centred at z = -5: more room above a typical logit than below
        return 23 * torch.sigmoid((z + 5) / 7.5)
    return SOFTCAP_VALUE * z * (z.square() + SOFTCAP_VALUE**2).rsqrt()

def _softcap_grad(z):
    """d _softcap / d z."""
    if SOFTCAP == "asym":
        s = torch.sigmoid((z + 5) / 7.5)
        return (23 / 7.5) * s * (1 - s)
    return SOFTCAP_VALUE**3 * (z.square() + SOFTCAP_VALUE**2).rsqrt().pow(3)

def _hf_lse(pre, off):
    """HEAD_FUSED: log Z over the columns: logsumexp of softcap(pre) (+ HEAD_SET_LOGQ's offsets), one fused reduction."""
    c = _softcap(pre.float())
    return (c if off is None else c + off).logsumexp(-1)

def _hf_dpre(pre, off, lse, a):
    """HEAD_FUSED: a * softmax over the columns times softcap', in pre's dtype: the backward's one pass over the logits."""
    z = pre.float()
    c = _softcap(z)
    return (a[:, None] * torch.exp((c if off is None else c + off) - lse[:, None]) * _softcap_grad(z)).to(pre.dtype)

def _head_set_cols(S, t, h, V, per_sub):
    """HEAD_FUSED with HEAD_SET, for every CE sub-chunk of a chunk at once: each position's target column in its sub-chunk's
    set, tp [n] (-1: outside the set), its hinted tokens' columns, hp [n, K] (-1: no hint, or outside) or None, and
    HEAD_SET_LOGQ's offsets of the columns, off [n_sub, m] (0 on a target or hinted column, else log((V - k) / (m - k)) with
    k such columns) or None. S [n_sub, m] the sets (distinct tokens), t [n] targets, h [n, K] hinted tokens (-1: none) or
    None; per_sub positions per sub-chunk (the last may hold fewer). The same values as each sub-chunk's own map."""
    n_sub, m = S.shape
    dev = t.device
    col = torch.full((n_sub, V), -1, dtype=torch.int64, device=dev).scatter_(1, S, torch.arange(m, device=dev).expand(n_sub, m))
    sub = torch.arange(t.size(0), device=dev) // per_sub                 # each position's sub-chunk
    tp = col[sub, t]
    hp = None if h is None else torch.where(h >= 0, col[sub[:, None], h.clamp(min=0)], -1)
    off = None
    if HEAD_SET_LOGQ:                                                    # the set's columns that are neither a target nor
        must = torch.zeros(n_sub * (m + 1), dtype=torch.bool, device=dev)   # a hinted token (column m: the dump)
        must.scatter_(0, sub * (m + 1) + torch.where(tp >= 0, tp, m), True)
        if hp is not None:
            must.scatter_(0, (sub[:, None] * (m + 1) + torch.where(hp >= 0, hp, m)).reshape(-1), True)
        must = must.view(n_sub, m + 1)[:, :m]
        mm = must.sum(1)
        off = torch.where(must, 0.0, torch.log((V - mm) / (m - mm).clamp(min=1))[:, None])
    return tp, hp, off

def _head_set_outside(S, targets, V):
    """HEAD_SET: does some target (targets [n, T]) lie outside its CE sub-chunk's set (S [n_sub, m]; V the head's rows)? A
    bool tensor on the device: reading it on the host waits for everything queued before it."""
    inset = torch.zeros(S.size(0), V, dtype=torch.bool, device=S.device).scatter_(1, S, True)
    sub = torch.arange(targets.size(0), device=S.device) // CE_SEQS
    return (~inset[sub[:, None].expand_as(targets), targets.long()]).any()

class _HostFlag:
    """A bool made on the GPU and read on the host later: copied to pinned memory without blocking and read after its event,
    which has normally long passed by then, so the read drains nothing (bool() on the tensor itself would wait for all the
    work queued before it). On the CPU: the tensor itself."""
    def __init__(self, t):
        self.t, self.ev = t, None
        if t.is_cuda:
            self.t = torch.empty((), dtype=torch.bool, pin_memory=True)
            self.t.copy_(t, non_blocking=True)
            self.ev = torch.cuda.Event()
            self.ev.record()

    def __bool__(self):
        if self.ev is not None:
            self.ev.synchronize()
        return bool(self.t)

def _head_fused_sub(xi, gains, Wb, bb, t, h, b, setcols, Wh, bh, own_needed):
    """HEAD_FUSED: one CE sub-chunk's loss and gradients by hand. xi [n, T, D] activations; Wb [m, D] (xi's dtype), bb [m]:
    the head's rows of the columns (HEAD_SET's set, or every token); t [N] targets; h [N, K] hinted tokens (-1: none) and
    b [N, K] their bonuses, or None; setcols: HEAD_SET's (tp, hp, off) of this sub-chunk (_head_set_cols), or None for every
    token; own_needed: some target of the chunk lies outside its set (it then gets its own exact column, as in
    head_loss_fn). Returns the loss, dx, d gains, dWb [m, D], dbb [m] (float32), the own columns' (rows, dW rows, db) or
    None, and d b."""
    D = xi.size(-1)
    with torch.enable_grad():
        xg, gg = xi.detach().requires_grad_(True), gains.detach().requires_grad_(True)
        xn = F.rms_norm(xg, (D,), weight=gg.type_as(xg), eps=_HEAD_EPS).reshape(-1, D)
    xd = xn.detach()
    pre = F.linear(xd, Wb, bb.type_as(xd))                       # [N, m]: the head's matmul over the columns
    tp, hp, off = (t, h, None) if setcols is None else setcols
    lse = _maybe_compile(_hf_lse)(pre, off)
    zt = _softcap(pre.gather(1, tp.clamp(min=0)[:, None]).float()).squeeze(1)
    if own_needed:                                               # a target outside the set: its own column, from its row
        outside = tp < 0
        wt = Wh[t].to(xd.dtype)
        zo_pre = ((wt.float() * xd.float()).sum(-1) + bh[t].float()).to(xd.dtype).float()
        zo = _softcap(zo_pre)
        lz = torch.logaddexp(lse, torch.where(outside, zo, float("-inf")))
        tl = torch.where(outside, zo, zt)
    else:
        lz, tl = lse, zt
    with torch.enable_grad():                                    # the loss on the gathered values, differentiated by autograd
        lz_, tl_ = lz.detach().requires_grad_(True), tl.detach().requires_grad_(True)
        if h is not None:
            valid = hp >= 0                                      # a hint outside the set counts as no hint
            hl_ = _softcap(pre.gather(1, hp.clamp(min=0)).float()).requires_grad_(True)
            b_ = b.detach().float().requires_grad_(True)
            L = (lz_ - tl_ + _hint_correction(hl_ - lz_[:, None], torch.where(valid, h, -1), b_ * valid, t)).sum()
            g_lz, g_tl, g_hl, g_b = torch.autograd.grad(L, [lz_, tl_, hl_, b_])
        else:
            L = (lz_ - tl_).sum()
            g_lz, g_tl = torch.autograd.grad(L, [lz_, tl_])
            g_b = None
    dpre = _maybe_compile(_hf_dpre)(pre, off, lse, g_lz * torch.exp(lse - lz))
    cols, vals = tp.clamp(min=0)[:, None], torch.where(tp >= 0, g_tl, 0.0)[:, None]
    if h is not None:
        cols, vals = torch.cat((cols, hp.clamp(min=0)), 1), torch.cat((vals, torch.where(valid, g_hl, 0.0)), 1)
    dpre.scatter_add_(1, cols, (vals * _softcap_grad(pre.gather(1, cols).float())).to(dpre.dtype))
    dxn = (dpre @ Wb).float()
    dWb = (dpre.t() @ xd).float()
    dbb = dpre.sum(0, dtype=torch.float32)                      # summed in float32 without a float32 copy of dpre ([N, V] at V)
    own = None
    if own_needed:
        g_own = torch.where(outside, g_lz * torch.exp(zo - lz) + g_tl, 0.0) * _softcap_grad(zo_pre)
        dxn = dxn + g_own[:, None] * wt.float()
        own = (t, g_own[:, None] * xd.float(), g_own)
    torch.autograd.backward(xn, dxn.to(xn.dtype))
    return L.detach(), xg.grad, gg.grad, dWb, dbb, own, g_b

def _hint_correction(lp, h, b, t):
    """What the hint bonuses add to a position's loss, from K values: lp [N, K] log p of the hinted tokens h without the
    bonuses b, targets t [N]. With B_u the total bonus on token u the bonuses scale the partition function by 1 + D,
    D = sum over hinted tokens u of p_u (exp(B_u) - 1); several hints may name one token."""
    same = (h[:, :, None] == h[:, None, :]).to(b.dtype).tril()               # [N, K, K]: earlier hints of the same token
    inc = torch.einsum("nkj,nj->nk", same, b)                                # that token's bonus up to and including hint k
    if NG_BONUS_CAP > 0:   # hint k's share becomes cap(inc) - cap(inc - b): the shares of token u sum to cap(B_u) exactly
        c = NG_BONUS_CAP
        hi, lo = c * torch.tanh(inc / c), c * torch.tanh((inc - b) / c)
        D = (lp.exp() * (hi.exp() - lo.exp())).sum(1)
        return torch.log1p(D) - ((h == t[:, None]).to(b.dtype) * (hi - lo)).sum(1)
    D = (lp.exp() * (inc.exp() - (inc - b).exp())).sum(1)
    return torch.log1p(D) - ((h == t[:, None]).to(b.dtype) * b).sum(1)

def mtp_weights(progress):
    """MTP: the extra targets' weights at this fraction of training (see the flag). Target k of K (k = K-1 the farthest)
    keeps its weight until part K-1-k of [0, MTP_END] begins and falls linearly to 0 within that part."""
    K = len(MTP)
    part = MTP_END / K
    return [w * min(1.0, max(0.0, 1.0 - (progress - (K - 1 - k) * part) / part)) for k, w in enumerate(MTP)]

def _row_logits(x, Wh, bh, idx):
    """HEAD_SPARSE_GATHER: softcap(x . W[idx] + b[idx]) for idx [N, k] and normed x [N, D], rounded to x's dtype before the
    softcap as the matmul's logits are; the backward touches only those rows of W."""
    w = F.embedding(idx, Wh.type_as(x))                              # [N, k, D]
    z = (w.float() * x.float()[:, None, :]).sum(-1) + bh.type_as(x)[idx].float()
    return _softcap(z.to(x.dtype).float())

def head_loss_fn(x, gains, Wh, bh, targets, ht=None, hb=None, S=None, mtp=None, patch=False):
    """Sum cross entropy of the baseline head (RMSNorm, linear, softcap 15) on a sub-chunk. NG_ORDERS: ht [n, T, K] are the
    hinted tokens and hb [n, T, K] their learned logit bonuses (0 where there is no hint), added after the softcap.
    The bonused logits are never built: the loss is the plain cross entropy plus a correction from K gathered logits per
    position (the same value as scattering hb onto the logits). HEAD_SAMPLE (S: the sub-chunk's token subset): the
    partition function is estimated on S instead of the vocabulary; see head_subsets. MTP (mtp [K]: the current weights):
    position t's logits, without hint bonuses, are also scored on the tokens at t+2 .. t+K+1 (targets[t+1 .. t+K]), for
    the positions that have them inside the window. PATCH (patch=True): x has one row per patch and targets [n, P, K]
    holds the K tokens of the next patch (-1 where they lie beyond the window); every one of them is scored on that row."""
    x = F.rms_norm(x, (x.size(-1),), weight=gains.type_as(x), eps=_HEAD_EPS)
    if patch and S is not None and HEAD_SET:   # each position's K targets against the set; a target outside it: its own column
        n_s = S.numel()
        c = _softcap(_lin(x, Wh[S], bh[S]).float()).view(-1, n_s)
        col = torch.full((Wh.size(0),), -1, dtype=torch.int64, device=S.device).scatter(0, S, torch.arange(n_s, device=S.device))
        tk = targets.reshape(-1, targets.size(-1))
        ok = tk >= 0
        tp = torch.where(ok, col[tk.clamp(min=0)], -1)
        if HEAD_SET_LOGQ:
            must = torch.zeros(n_s + 1, dtype=torch.bool, device=S.device).scatter_(0, torch.where(tp >= 0, tp, n_s).reshape(-1), True)
            m = must[:n_s].sum()
            c = c + torch.where(must[:n_s], 0.0, torch.log((Wh.size(0) - m) / (n_s - m).clamp(min=1)))
        ct = _row_logits(x.reshape(-1, x.size(-1)), Wh, bh, tk.clamp(min=0))
        first = ~(tk[:, :, None] == tk[:, None, :]).tril(-1).any(-1)      # a token named twice in a position: one column
        own = torch.where(ok & (tp < 0) & first, ct, float("-inf")).logsumexp(-1)
        lz = torch.logaddexp(c.logsumexp(-1), own)
        return ((lz[:, None] - ct) * ok).sum()
    if patch:
        c = _softcap(_lin(x, Wh, bh).float())
        c = c.view(-1, c.size(-1))
        tk = targets.reshape(-1, targets.size(-1))
        if HEAD_SPARSE_GATHER:
            ct = _row_logits(x.reshape(-1, x.size(-1)), Wh, bh, tk.clamp(min=0))
            return ((c.logsumexp(-1)[:, None] - ct) * (tk >= 0)).sum()
        return ((c.logsumexp(-1)[:, None] - c.gather(1, tk.clamp(min=0))) * (tk >= 0)).sum()
    t = targets.reshape(-1)
    if S is not None and HEAD_SET:   # the softmax over the set: c feeds log Z alone (fused as the full head's); the target's and
        n_s = S.numel()               # hints' logits come from their rows (as HEAD_SPARSE_GATHER's); a target outside the set adds
        c = _softcap(_lin(x, Wh[S], bh[S]).float()).view(-1, n_s)    # its own column to log Z, a hint outside it counts as none
        col = torch.full((Wh.size(0),), -1, dtype=torch.int64, device=S.device).scatter(0, S, torch.arange(n_s, device=S.device))
        tp = col[t]
        if ht is not None:
            K = ht.size(-1)
            h = ht.reshape(-1, K)                        # -1: no hint (the caller marks them)
            hp = torch.where(h >= 0, col[h.clamp(min=0)], -1)
            h = torch.where(hp >= 0, h, -1)              # a hint outside the set counts as no hint
        if HEAD_SET_LOGQ:                                # the set's columns that are neither a target nor a hinted token
            must = torch.zeros(n_s + 1, dtype=torch.bool, device=S.device).scatter_(0, torch.where(tp >= 0, tp, n_s), True)
            if ht is not None:
                must.scatter_(0, torch.where(hp >= 0, hp, n_s).reshape(-1), True)
            m = must[:n_s].sum()
            c = c + torch.where(must[:n_s], 0.0, torch.log((Wh.size(0) - m) / (n_s - m).clamp(min=1)))
        ck = _row_logits(x.reshape(-1, x.size(-1)), Wh, bh, t[:, None] if ht is None else torch.cat((t[:, None], h.clamp(min=0)), 1))
        lz = torch.logaddexp(c.logsumexp(-1), torch.where(tp >= 0, float("-inf"), ck[:, 0]))
        if ht is None:
            return (lz - ck[:, 0]).sum()
        b = hb.reshape(-1, K).to(c.dtype) * (hp >= 0)
        return (lz - ck[:, 0] + _hint_correction(ck[:, 1:] - lz[:, None], h, b, t)).sum()
    if S is not None:
        V, n_f, n_s = Wh.size(0), HEAD_FREQ, S.numel()
        xf = x.reshape(-1, x.size(-1)).float()
        c = _softcap(_lin(x, Wh[S], bh[S]).float()).view(-1, n_s)            # [N, frequent | sampled]
        ct = _softcap((F.embedding(t, Wh).float() * xf).sum(-1) + bh[t].float())   # every target's own logit, exactly
        pos = torch.full((V,), -1, dtype=torch.int64, device=S.device).scatter(0, S, torch.arange(n_s, device=S.device))[t]
        col = torch.arange(n_s, device=S.device)
        logw = (col >= n_f).to(c.dtype) * math.log((V - n_f) / (n_s - n_f))  # a sampled token stands for rest / sample of them
        hit = (col[None, :] == pos[:, None]) & (col[None, :] >= n_f)         # the target among the sampled: it has its own term
        own = pos.ge(0) & pos.lt(n_f)                                        # the target is a frequent token: its column
        ext = torch.cat(((c + logw).masked_fill(hit, float("-inf")), torch.where(own, torch.full_like(ct, float("-inf")), ct)[:, None]), 1)
        nll = F.cross_entropy(ext, torch.where(own, pos, torch.full_like(pos, n_s)), reduction="none")
        if ht is None:
            return nll.sum()
        K = ht.size(-1)
        h, b = ht.reshape(-1, K), hb.reshape(-1, K).to(c.dtype)
        ck = _softcap((F.embedding(h, Wh).float() * xf[:, None, :]).sum(-1) + bh[h].float())
        logz = nll + torch.where(own, c.gather(1, pos.clamp(min=0)[:, None]).squeeze(1), ct)
        return (nll + _hint_correction(ck - logz[:, None], h, b, t)).sum()
    logits = _softcap(_lin(x, Wh, bh).float())
    c = logits.view(-1, logits.size(-1))
    if ht is None and mtp is None:
        return F.cross_entropy(c, t, reduction="sum")
    if HEAD_SPARSE_GATHER and ht is not None and mtp is None:   # log Z densely; the target's and hints' logits from their rows
        K = ht.size(-1)
        h, b = ht.reshape(-1, K), hb.reshape(-1, K).to(c.dtype)
        ck = _row_logits(x.reshape(-1, x.size(-1)), Wh, bh, torch.cat((t[:, None], h), 1))
        lz = c.logsumexp(-1)
        return (lz - ck[:, 0] + _hint_correction(ck[:, 1:] - lz[:, None], h, b, t)).sum()
    nll = F.cross_entropy(c, t, reduction="none")
    if ht is None:
        loss, lz = nll.sum(), nll + c.gather(1, t[:, None]).squeeze(1)       # nll + target logit = log Z
    else:
        K = ht.size(-1)
        h, b = ht.reshape(-1, K), hb.reshape(-1, K).to(c.dtype)
        ck = c.gather(1, torch.cat((t[:, None], h), 1))                      # logits of the target and of the hinted tokens
        lz = nll + ck[:, 0]
        loss = (nll + _hint_correction(ck[:, 1:] - lz[:, None], h, b, t)).sum()
    if mtp is not None:
        n, T = targets.shape
        c3, lz2 = c.view(n, T, -1), lz.view(n, T)
        for k in range(mtp.numel()):                                         # the token k + 2 ahead is the target k + 1 further on
            far = targets[:, k + 1:].long()
            loss = loss + mtp[k] * (lz2[:, :T - k - 1] - c3[:, :T - k - 1].gather(2, far[:, :, None]).squeeze(2)).sum()
    return loss

class FusedHeadLoss(torch.autograd.Function):
    """Sum of head_loss_fn over CE_SEQS-sequence sub-chunks, differentiated inside the forward.
    Each sub-chunk runs the same (compiled) forward and backward as the checkpointed path, so the
    loss and the input gradient are bitwise identical; only the order in which the head parameters'
    sub-chunk gradients are summed (fp32) differs. The backward replays nothing: it returns the
    stored gradients times the incoming gradient (1 for a loss)."""
    @staticmethod
    def forward(ctx, x, gains, Wh, bh, targets, ht=None, hb=None, S=None, mtp=None, patch=False, outside=None):
        # outside: HEAD_SET under FUSED_LAST, whether some target lies outside its sub-chunk's set, made before the body
        # (_HostFlag; GPTStage._head_sets_ahead). None: found here, with one sync
        fn = _maybe_compile(head_loss_fn)
        kw = {} if mtp is None else {"mtp": mtp}                              # MTP: the extra targets' current weights
        if patch:                                                             # PATCH: targets are [n, P, K] next-patch tokens
            kw["patch"] = True
        params = [p.detach().requires_grad_(True) for p in (gains, Wh, bh)]
        loss = x.new_zeros((), dtype=torch.float32)
        dx = torch.empty_like(x)
        dps = [None] * len(params)
        dhb = torch.empty_like(hb) if ht is not None else None       # NG_ORDERS: gradient of the hint bonuses
        if HEAD_FUSED and not patch and mtp is None and (S is not None or HEAD_FUSED_FULL):
            E, K = CE_SEQS, (ht.size(-1) if ht is not None else 0)
            Wfb = Wh.detach().to(x.dtype) if S is None else None     # the full head's rows, cast once per chunk
            own_needed, setcols, T = False, None, targets[0].numel()
            if S is not None:            # HEAD_SET: every sub-chunk's head rows, gathered and cast at once, and its columns
                WS, bS = Wh.detach()[S].to(x.dtype), bh.detach()[S]
                tp, hp, off = _head_set_cols(S, targets.reshape(-1).long(), None if ht is None else ht.reshape(-1, K),
                                             Wh.size(0), E * T)
                # does any target lie outside its sub-chunk's set? FUSED_LAST: the flag made before the body; else one sync
                own_needed = bool(outside if outside is not None else _head_set_outside(S, targets, Wh.size(0)))
            dg, dW, db = torch.zeros_like(gains, dtype=torch.float32), torch.zeros_like(Wh, dtype=torch.float32), \
                torch.zeros_like(bh, dtype=torch.float32)
            for i in range(0, x.size(0), E):
                Si = None if S is None else S[i // E]
                hi = None if ht is None else ht[i:i + E].reshape(-1, K)
                bi = None if ht is None else hb[i:i + E].reshape(-1, K)
                if S is not None:
                    p = slice(i * T, min(i + E, x.size(0)) * T)                 # this sub-chunk's positions
                    setcols = (tp[p], None if hp is None else hp[p], None if off is None else off[i // E])
                li, gx, gg, dWb, dbb, own, gb = _head_fused_sub(
                    x[i:i + E], gains, Wfb if Si is None else WS[i // E], bh.detach() if Si is None else bS[i // E],
                    targets[i:i + E].reshape(-1).long(), hi, bi, setcols, Wh.detach(), bh.detach(), own_needed)
                dx[i:i + E] = gx
                dg += gg.float()
                if Si is None:
                    dW += dWb
                    db += dbb
                else:
                    dW.index_add_(0, Si, dWb)
                    db.index_add_(0, Si, dbb)
                if own is not None:
                    dW.index_add_(0, own[0], own[1])
                    db.index_add_(0, own[0], own[2])
                if gb is not None:
                    dhb[i:i + E] = gb.view(dhb[i:i + E].shape).to(dhb.dtype)
                loss = loss + li
            ctx.hints = ht is not None
            ctx.save_for_backward(dx, dg.to(gains.dtype), dW.to(Wh.dtype), db.to(bh.dtype), *([dhb] if ctx.hints else []))
            return loss
        with torch.enable_grad():
            for i in range(0, x.size(0), CE_SEQS):
                xi = x[i:i + CE_SEQS].detach().requires_grad_(True)
                sub = () if S is None else (S[i // CE_SEQS],)                # HEAD_SAMPLE: this sub-chunk's token subset
                if ht is None:
                    li = fn(xi, *params, targets[i:i + CE_SEQS], *((None, None) if sub else ()), *sub, **kw)
                    gx, *gps = torch.autograd.grad(li, [xi] + params)
                else:
                    hbi = hb[i:i + CE_SEQS].detach().requires_grad_(True)
                    li = fn(xi, *params, targets[i:i + CE_SEQS], ht[i:i + CE_SEQS], hbi, *sub, **kw)
                    gx, *gps, ghb = torch.autograd.grad(li, [xi] + params + [hbi])
                    dhb[i:i + CE_SEQS] = ghb
                dx[i:i + CE_SEQS] = gx
                dps = [g if d is None else d.add_(g) for d, g in zip(dps, gps)]
                loss = loss + li.detach()
        ctx.hints = ht is not None
        ctx.save_for_backward(dx, *dps, *([dhb] if ctx.hints else []))
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        saved = ctx.saved_tensors
        out = [None] * len(ctx.needs_input_grad)                     # inputs: x, gains, Wh, bh, targets[, ht, hb[, S[, mtp[, patch]]]]
        out[:4] = [t * grad_loss if need else None for t, need in zip(saved[:4], ctx.needs_input_grad)]
        if ctx.hints and ctx.needs_input_grad[6]:
            out[6] = saved[4] * grad_loss
        return tuple(out)

_PSPLIT = [None]   # PIPE_PROFILE: the running window's seconds by kind while AsyncPipe runs a training forward, else None

def _pstart():
    """PIPE_PROFILE: a start time for _psplit (the GPU drained first), or None when not profiling a training forward."""
    if _PSPLIT[0] is None or not torch.is_grad_enabled():
        return None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

def _psplit(kind, t0):
    """PIPE_PROFILE: add the seconds since t0 (GPU work included) to the window's `kind`; returns the next start."""
    if t0 is None or _PSPLIT[0] is None:
        return None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    _PSPLIT[0][kind] = _PSPLIT[0].get(kind, 0.0) + t - t0
    return t

class FusedLastStage(torch.autograd.Function):
    """FUSED_LAST: body, head and all their gradients of the last stage inside the forward, one group of sequences at a
    time (BODY_SPLIT). Same loss and gradients as the checkpointed path, without that path's gradient-free first pass
    through the body. The backward returns the stored gradients times the incoming one (1 for a loss)."""
    @staticmethod
    def forward(ctx, stage, names, x, ids, targets, ht, hbk, K, *ws):
        W = dict(zip(names, (w.detach().requires_grad_(True) for w in ws)))
        n = -(-x.size(0) // BODY_SPLIT)
        cut = lambda t, i: None if t is None else t[i:i + n]
        loss, dx, dws = x.new_zeros((), dtype=torch.float32), torch.empty_like(x), [None] * len(names)
        with torch.enable_grad():
            for i in range(0, x.size(0), n):
                xi = x[i:i + n].detach().requires_grad_(True)
                ahead = None if K > 1 else stage._head_sets_ahead(cut(targets, i), cut(ht, i), cut(hbk, i),
                                                                  W["proj.weight"].size(0))   # HEAD_SET: before the body
                tq = _pstart()                                   # PIPE_PROFILE: body forward / head / body backward
                hb_ = stage._body(xi, W, cut(ids, i), None, cut(ht, i), cut(hbk, i), K)
                tq = _psplit("f_body", tq)
                li = stage._head(hb_, W, cut(targets, i), cut(ht, i), cut(hbk, i), K, ahead=ahead)
                tq = _psplit("f_head", tq)
                gx, *gws = torch.autograd.grad(li, [xi] + list(W.values()), allow_unused=True)
                _psplit("f_bwd", tq)
                dx[i:i + n] = gx
                dws = [g if d is None else d if g is None else d.add_(g) for d, g in zip(dws, gws)]
                loss = loss + li.detach()
        ctx.used = [d is not None for d in dws]
        ctx.save_for_backward(dx, *(d for d in dws if d is not None))
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        dx, *ds = ctx.saved_tensors
        need_dx = ctx.needs_input_grad[2]
        scaled = torch._foreach_mul(([dx] if need_dx else []) + ds, grad_loss)   # one multi-tensor launch per dtype, not ~220
        it = iter(scaled[1:] if need_dx else scaled)
        gws = [next(it) if u else None for u in ctx.used]
        return (None, None, scaled[0] if need_dx else None, None, None, None, None, None, *gws)

def probe_fn(x, E, P, targets=None):
    """PRED_PASS: the probe on a sub-chunk x [n, T, d] of stage PRED_S's output, logits softcap(rms_norm(x) P^T E^T) in
    fp32. Returns the cross-entropy sum against targets (None without targets), and the top-PRED_PASS tokens of every
    position [n T, k] with their log-probabilities."""
    h = F.rms_norm(x, (x.size(-1),))
    c = _softcap(_lin(_lin(h, P), E).float()).view(-1, E.size(0))
    lse = c.logsumexp(-1)
    top, ids = c.topk(PRED_PASS, dim=-1)
    loss = None if targets is None else (lse - c.gather(1, targets.reshape(-1, 1).long()).squeeze(1)).sum()
    return loss, ids, top - lse[:, None]

class _ProbeGrads(torch.autograd.Function):
    """PRED_PASS: y unchanged; its backward also returns the probe's gradients dE, dP, taken in the forward. The probe's
    loss thus enters the stage's objective with weight 1 and its gradients arrive once per backward of the chunk, with
    the stage's own (the probe reads the body's output detached, so the body gets nothing from it)."""
    @staticmethod
    def forward(ctx, y, E, P, dE, dP):
        ctx.save_for_backward(dE, dP)
        return y.clone()

    @staticmethod
    def backward(ctx, g):
        dE, dP = ctx.saved_tensors
        return g, dE, dP, None, None

_compiled = {}
def _maybe_compile(fn):
    if not COMPILE:
        return fn
    if fn not in _compiled:
        if COMPILE_MODE:
            _compiled[fn] = torch.compile(fn, dynamic=False, mode=COMPILE_MODE)
        else:
            _compiled[fn] = torch.compile(fn, dynamic=False)
    return _compiled[fn]


########################################
#             Pipeline wire            #
########################################
# Boundary b joins stage b (sender of activations) and stage b+1 (sender of gradients).
# encode/decode are in-graph (projection, anchors); pack/unpack are the byte codec (quantization).
# Payload bytes, in order: per-token bf16 scale | bit-packed codes | (forward, LOCAL_IDS=0) uint16 ids.

_LEVELS = {}
def _levels(bits, device):
    key = (bits, str(device))
    if key not in _LEVELS:
        lv = _lloyd_max_gaussian(bits)
        _LEVELS[key] = (lv.to(device), ((lv[1:] + lv[:-1]) / 2).to(device))
    return _LEVELS[key]

def wire_bits(boundary: int, backward: bool) -> int:
    if EDGE_BOOST and backward and boundary == 0:
        return min(8, FB_B[boundary] + BB_B[boundary])
    if EDGE_BOOST and not backward and boundary == BOUNDARIES - 1:
        return min(8, FB_B[boundary] + BB_B[boundary])
    return BB_B[boundary] if backward else FB_B[boundary]

def raw_width(boundary: int = 0):
    return R_B[boundary] + (0 if LOCAL_IDS else 1) + (3 * PRED_PASS if boundary == PRED_S else 0)

def sparse_k(n_tokens: int, boundary: int = 0) -> int:
    """Gradient rows per backward message of a boundary whose row fraction is < 1: a multiple of 8, at most n_tokens."""
    assert n_tokens % 16 == 0, "the row mask must fill whole bf16 elements"
    return min(n_tokens, 8 * math.ceil(SP_B[boundary] * n_tokens / 8))

def _row_bytes(bits: int, R: int) -> int:
    return 2 * R if bits == 16 else SCALE_BYTES + R * bits // 8       # 16 = raw bf16, no scale

def leg_bytes(n_tokens: int, boundary: int, backward: bool) -> int:
    b, R = wire_bits(boundary, backward), R_B[boundary]
    hdr = 4 if SCALE_BYTES == 1 and b != 16 else 0                    # SCALE_BYTES=1: one float32 header per message
    if backward and boundary in BWD_EDEN:                            # BWD_EDEN: + the rotation's 2R sign bits
        hdr += R // 4
    if backward and SP_B[boundary] < 1:
        return n_tokens // 8 + hdr + sparse_k(n_tokens, boundary) * _row_bytes(b, R)   # row mask + kept rows
    n = hdr + n_tokens * _row_bytes(b, R)
    if not backward and not LOCAL_IDS:
        n += 2 * n_tokens
    if not backward and PRED_PASS and boundary == PRED_S:            # PRED_PASS: k uint16 ids + k 4-bit codes per token
        n += 2 * PRED_PASS * n_tokens + PRED_PASS * n_tokens // 2
    return n

def payload_numel(n_tokens: int, boundary: int) -> int:
    cap = max(leg_bytes(n_tokens, boundary, False), leg_bytes(n_tokens, boundary, True))
    return (cap + 1) // 2        # bf16 container elements

def _pack_codes(codes, bits):
    """codes: integer tensor with values < 2**bits, numel divisible by the group -> uint8 bytes."""
    g = 8 // math.gcd(8, bits)                  # codes per group
    nb = g * bits // 8                          # bytes per group
    flat = codes.reshape(-1, g).to(torch.int64)
    word = (flat << (torch.arange(g, device=codes.device, dtype=torch.int64) * bits)).sum(-1)
    out = (word[:, None] >> (torch.arange(nb, device=codes.device, dtype=torch.int64) * 8)) & 0xFF
    return out.to(torch.uint8).reshape(-1)

def _unpack_codes(data, bits, n_codes):
    g = 8 // math.gcd(8, bits)
    nb = g * bits // 8
    by = data[: n_codes // g * nb].reshape(-1, nb).to(torch.int64)
    word = (by << (torch.arange(nb, device=data.device, dtype=torch.int64) * 8)).sum(-1)
    codes = (word[:, None] >> (torch.arange(g, device=data.device, dtype=torch.int64) * bits)) & ((1 << bits) - 1)
    return codes.reshape(-1)[:n_codes]

def _bf16_bytes(x):
    return x.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)

def _sparse_rows(z: Tensor, k: int):
    """Fixed-size importance sample of k of the N rows of z, for an unbiased (Horvitz-Thompson)
    estimate z_i * 1{i kept} / pi_i. pi_i = min(1, c |z_i|) with sum(pi) = k, the variance-optimal
    choice; rows are drawn by systematic sampling, so P(i kept) = pi_i and exactly k are kept.
    Returns (kept row indices in order, their pi, the packed N-bit row mask)."""
    w = z.norm(dim=-1).double()
    w = w + w.max() * 1e-9 + 1e-300                 # every row eligible: k are kept even if few are nonzero
    ws = torch.sort(w, descending=True).values
    tail = ws.flip(0).cumsum(0).flip(0)             # tail[m] = sum(ws[m:])
    m = torch.arange(k, device=z.device)
    ok = (k - m) * ws[:k] <= tail[:k]               # capping the m largest at 1 leaves every other pi <= 1
    m_star = torch.argmax(ok.to(torch.uint8))       # the first such m (m = k-1 always qualifies)
    pi = torch.clamp(w * ((k - m_star) / tail[m_star]), max=1.0)
    C = torch.cumsum(pi, 0)
    C = C * (k / C[-1])                             # sum(pi) = k up to rounding
    u = torch.rand((), dtype=torch.float64, device=z.device)
    sel = torch.floor(C - u) > torch.floor(torch.cat([C.new_zeros(1), C[:-1]]) - u)
    idx = torch.argsort((~sel).to(torch.uint8), stable=True)[:k]
    return idx, pi[idx], _pack_codes(sel.to(torch.int64), 1)

def guess_columns(ids: Tensor, lp: Tensor) -> Tensor:
    """PRED_PASS: guesses ids [N, k] with log-probs lp [N, k] -> [N, 3k] columns (id >> 8, id & 255, code) per guess, small
    integers that bf16 holds exactly; code = min(15, floor(-_PRED_Q log p))."""
    code = torch.floor(-lp * _PRED_Q).clamp_(0, 15).to(torch.int64)
    return torch.stack((ids >> 8, ids & 0xFF, code), -1).reshape(ids.size(0), -1)

def guess_hints(x: Tensor):
    """PRED_PASS, last stage: the decoded message [..., raw_width] -> hinted tokens [..., k] and hint buckets 1 + code."""
    c0 = R_B[PRED_S] + (0 if LOCAL_IDS else 1)
    g = x[..., c0:c0 + 3 * PRED_PASS].float().to(torch.int64).unflatten(-1, (PRED_PASS, 3))
    return (g[..., 0] * 256 + g[..., 1]).clamp_(0, VOCAB_SIZE - 1), 1 + g[..., 2]

def _pack_guesses(out: Tensor, g: Tensor) -> int:
    """PRED_PASS: guess columns g [N, 3k] -> out: N k uint16 ids (little-endian), then N k 4-bit codes. Returns the bytes."""
    assert g.numel() % 6 == 0, "PRED_PASS: an even number of 4-bit codes per message"
    g = g.float().to(torch.int64).view(-1, 3)
    ib = torch.stack((g[:, 1], g[:, 0]), -1).to(torch.uint8).reshape(-1)      # (id & 255, id >> 8)
    cb = _pack_codes(g[:, 2], 4)
    out[:ib.numel()] = ib
    out[ib.numel():ib.numel() + cb.numel()] = cb
    return ib.numel() + cb.numel()

def _unpack_guesses(data: Tensor, N: int) -> Tensor:
    """Inverse of _pack_guesses: bytes -> guess columns [N, 3k] (int64)."""
    m = N * PRED_PASS
    ib = data[:2 * m].to(torch.int64).view(m, 2)
    codes = _unpack_codes(data[2 * m:2 * m + m // 2], 4, m)
    return torch.stack((ib[:, 1], ib[:, 0], codes), -1).view(N, 3 * PRED_PASS)

def pack_boundary(t: Tensor, backward: bool, boundary: int):
    N = t.numel() // t.size(-1)
    bits = wire_bits(boundary, backward)
    # PATCH: a patch-phase message has SEQ_LEN / K rows per sequence; it travels in the token-level container (the
    # pipeline's buffers have one fixed size) and declares only its own leading bytes
    cap = t.size(0) * SEQ_LEN if _PATCH_ON and t.dim() == 3 else N
    out = torch.zeros(2 * payload_numel(cap, boundary), dtype=torch.uint8, device=t.device)
    R = R_B[boundary]
    z = t[..., :R].reshape(N, R)
    n = 0
    if backward and SP_B[boundary] < 1:               # row mask, then only the kept rows, scaled by 1/pi
        idx, pi, mask = _sparse_rows(z.float(), sparse_k(N, boundary))
        out[:mask.numel()] = mask
        n = mask.numel()
        z = (z.double()[idx] / pi[:, None]).float()
    if bits == 16:                                    # raw bf16 passthrough (reference / tests)
        rb = _bf16_bytes(z)
        out[n:n + rb.numel()] = rb
        n += rb.numel()
    else:
        n += _quantize_into(out[n:], z, backward, bits, eden=backward and boundary in BWD_EDEN)
    if not backward and not LOCAL_IDS:
        ib = t[..., R].contiguous().view(torch.uint8).reshape(-1)       # uint16 ids bitcast in bf16
        out[n:n + ib.numel()] = ib
        n += ib.numel()
    if not backward and PRED_PASS and boundary == PRED_S:
        c0 = R + (0 if LOCAL_IDS else 1)
        n += _pack_guesses(out[n:], t[..., c0:c0 + 3 * PRED_PASS].reshape(N, 3 * PRED_PASS))
    return out.view(torch.bfloat16), n

_SCALE_STEPS = 8                                     # SCALE_BYTES=1: scale codes per octave (254 codes cover ~32 octaves)

def _log_scale_codes(raw: Tensor, up: bool):
    """SCALE_BYTES=1. raw: per-row scales >= 0 (0: an all-zero row). Returns the message header h (float32, the largest
    log2 scale), the row codes c = (h - log2 raw) * 8 rounded (up: floor, so the decoded scale is >= raw) and clamped to
    0..254, 255 for a zero row, and the decoded scales 2**(h - c/8) (0 for a zero row) the receiver will compute."""
    zero = raw <= 0
    e = torch.log2(raw.clamp_min(1e-30))
    h = e.masked_fill(zero, float("-inf")).max()
    h = torch.where(torch.isfinite(h), h, torch.zeros_like(h)).float()
    o = (h - e) * _SCALE_STEPS
    c = (torch.floor(o) if up else torch.round(o)).clamp_(0, 254).masked_fill(zero, 255)
    return h.reshape(1), c.to(torch.uint8), _log_scale_decode(h, c)

def _log_scale_decode(h: Tensor, c: Tensor) -> Tensor:
    return torch.exp2(h - c.float() / _SCALE_STEPS).masked_fill(c == 255, 0.0)

def _quantize_into_logscale(out, z, backward, bits):
    """SCALE_BYTES=1: rows z (n x R) -> out[0:]: float32 header | one scale code per row | bit-packed codes. The codes are
    taken against the decoded scale, so sender and receiver agree on every reconstructed value."""
    L = 2 ** bits - 1
    if backward:
        h, c, a = _log_scale_codes(z.abs().amax(-1) * (1 + 2.0 ** -7), up=True)
        x = (z / a.clamp_min(1e-30)[:, None] + 1) * (L / 2)
        codes = torch.floor(x + torch.rand_like(x)).clamp_(0, L)
    elif FWD_LEVELS == "uniform":
        h, c, a = _log_scale_codes(z.abs().amax(-1), up=True)
        codes = torch.round((z / a.clamp_min(1e-30)[:, None] + 1) * (L / 2)).clamp_(0, L)
    else:
        h, c, s = _log_scale_codes(z.square().mean(-1).sqrt(), up=False)
        _, th = _levels(bits, z.device)
        codes = torch.bucketize(z / s.clamp_min(1e-30)[:, None], th)
    out[0:4] = h.view(torch.uint8)
    out[4:4 + c.numel()] = c
    n = 4 + c.numel()
    cb = _pack_codes(codes, bits)
    out[n:n + cb.numel()] = cb
    return n + cb.numel()

_HAD = {}
def _hadamard(R, device):
    """Sylvester Hadamard matrix R x R (R a power of 2), entries +-1: H @ H = R I."""
    key = (R, str(device))
    if key not in _HAD:
        H = torch.ones(1, 1)
        while H.size(0) < R:
            H = torch.cat((torch.cat((H, H), 1), torch.cat((H, -H), 1)), 0)
        _HAD[key] = H.to(device)
    return _HAD[key]

def _log_scale_codes_sr(raw: Tensor):
    """_log_scale_codes with an unbiased stochastic choice between the two neighbouring codes: E[decoded scale] = raw."""
    zero = raw <= 0
    e = torch.log2(raw.clamp_min(1e-30))
    h = e.masked_fill(zero, float("-inf")).max()
    h = torch.where(torch.isfinite(h), h, torch.zeros_like(h)).float()
    lo = torch.floor((h - e) * _SCALE_STEPS).clamp_(0, 253)
    d_lo, d_hi = torch.exp2(h - lo / _SCALE_STEPS), torch.exp2(h - (lo + 1) / _SCALE_STEPS)
    p_hi = ((d_lo - raw) / (d_lo - d_hi)).clamp_(0, 1)              # probability of the smaller scale
    c = (lo + (torch.rand_like(raw) < p_hi).float()).masked_fill(zero, 255)
    return h.reshape(1), c.to(torch.uint8)

def _eden_rotate(z, sig, inverse=False):
    """BWD_EDEN's rotation of rows z (n x R): two rounds of y <- (y * (1 - 2 sig[k])) @ H / sqrt(R); sig [2, R] in {0, 1}."""
    H, R = _hadamard(z.size(-1), z.device).to(z.dtype), z.size(-1)
    sign = 1 - 2 * sig.to(z.dtype)
    if inverse:
        return ((z @ H * R ** -0.5) * sign[1]) @ H * R ** -0.5 * sign[0]
    return ((z * sign[0]) @ H * R ** -0.5 * sign[1]) @ H * R ** -0.5

def _quantize_into_eden(out, z, bits):
    """BWD_EDEN: rows z (n x R) -> out[0:]: float32 header | 2R sign bits | one scale code per row | bit-packed codes."""
    R = z.size(-1)
    sig = torch.randint(0, 2, (2, R), device=z.device, dtype=torch.uint8)   # this message's rotation
    y = _eden_rotate(z, sig)
    s = y.square().mean(-1).sqrt()
    lv, th = _levels(bits, z.device)
    codes = torch.bucketize(y / s.clamp_min(1e-30)[:, None], th)
    yh = lv[codes] * s[:, None]
    unb = y.square().sum(-1) / (y * yh).sum(-1).clamp_min(1e-30)        # ||y||^2 / <y, y_hat>: unbiased over the rotation
    h, c = _log_scale_codes_sr(s * unb)
    out[0:4] = h.view(torch.uint8)
    sb = _pack_codes(sig, 1)
    out[4:4 + sb.numel()] = sb
    n = 4 + sb.numel()
    out[n:n + c.numel()] = c
    n += c.numel()
    cb = _pack_codes(codes, bits)
    out[n:n + cb.numel()] = cb
    return n + cb.numel()

def _quantize_into(out, z, backward, bits, eden=False):
    """Rows z (n x R) -> out[0:]: per-row bf16 scale | bit-packed codes. Returns the bytes written."""
    z = z.float()
    if eden:
        return _quantize_into_eden(out, z, bits)
    if SCALE_BYTES == 1:
        return _quantize_into_logscale(out, z, backward, bits)
    if backward:
        # unbiased stochastic rounding onto 2**bits uniform levels over [-a, a], a >= per-token absmax
        a = (z.abs().amax(-1) * (1 + 2.0 ** -7)).to(torch.bfloat16).float().clamp_min(1e-30)
        L = 2 ** bits - 1
        x = (z / a[:, None] + 1) * (L / 2)
        codes = torch.floor(x + torch.rand_like(x)).clamp_(0, L)
        scale = a
    elif FWD_LEVELS == "uniform":
        a = z.abs().amax(-1).to(torch.bfloat16).float().clamp_min(1e-30)
        L = 2 ** bits - 1
        codes = torch.round((z / a[:, None] + 1) * (L / 2)).clamp_(0, L)
        scale = a
    else:
        s = z.square().mean(-1).sqrt().to(torch.bfloat16).float().clamp_min(1e-30)
        _, th = _levels(bits, z.device)
        codes = torch.bucketize(z / s[:, None], th)
        scale = s
    n = 0
    sb = _bf16_bytes(scale)
    out[n:n + sb.numel()] = sb
    n += sb.numel()
    cb = _pack_codes(codes, bits)
    out[n:n + cb.numel()] = cb
    n += cb.numel()
    return n

def unpack_boundary(payload: Tensor, meta, backward: bool, boundary: int):
    shape, dtype = meta
    N = math.prod(shape[:-1])
    bits = wire_bits(boundary, backward)
    data = payload.view(torch.uint8).reshape(-1)
    R = R_B[boundary]
    n, rows, idx = 0, N, None
    if backward and SP_B[boundary] < 1:
        rows, n = sparse_k(N, boundary), N // 8
        sel = _unpack_codes(data[:n], 1, N).bool()
        idx = torch.argsort((~sel).to(torch.uint8), stable=True)[:rows]
    if bits == 16:
        z = data[n:n + 2 * rows * R].view(torch.bfloat16).view(rows, R)
        n += 2 * rows * R
    else:
        eden = backward and boundary in BWD_EDEN
        if eden:                                      # BWD_EDEN: header | R sign bits | scale codes | codes
            h = data[n:n + 4].clone().view(torch.float32)
            sig = _unpack_codes(data[n + 4:n + 4 + R // 4], 1, 2 * R).view(2, R)
            n += 4 + R // 4
            scale = _log_scale_decode(h, data[n:n + rows])
            n += rows
        elif SCALE_BYTES == 1:
            h = data[n:n + 4].clone().view(torch.float32)
            scale = _log_scale_decode(h, data[n + 4:n + 4 + rows])
            n += 4 + rows
        else:
            scale = data[n:n + 2 * rows].view(torch.bfloat16).float()
            n += 2 * rows
        nc = rows * R * bits // 8
        codes = _unpack_codes(data[n:n + nc], bits, rows * R).view(rows, R)
        n += nc
        if eden:                                      # Lloyd-Max values, then the inverse rotation
            lv, _ = _levels(bits, payload.device)
            z = _eden_rotate(lv[codes] * scale[:, None], sig, inverse=True)
        elif backward or FWD_LEVELS == "uniform":
            L = 2 ** bits - 1
            z = (codes.float() * (2.0 / L) - 1.0) * scale[:, None]
        else:
            lv, _ = _levels(bits, payload.device)
            z = lv[codes] * scale[:, None]
    out = torch.zeros(N, shape[-1], dtype=dtype, device=payload.device)
    if idx is None:
        out[:, :R] = z.to(dtype)
    else:
        out[idx, :R] = z.to(dtype)
    if not backward and not LOCAL_IDS:
        out[:, R] = data[n:n + 2 * N].view(dtype)
        n += 2 * N
    if not backward and PRED_PASS and boundary == PRED_S:
        c0 = R + (0 if LOCAL_IDS else 1)
        out[:, c0:c0 + 3 * PRED_PASS] = _unpack_guesses(data[n:], N).to(dtype)
    return out.view(shape)

def encode(x: Tensor) -> Tensor:
    """In-graph part is done by GPTStage.encode_out; this keeps the baseline's name."""
    return x

def decode(x: Tensor) -> Tensor:
    return x

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    return pack_boundary(t, backward, (rank - 1) if backward else rank)

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor."""
    return unpack_boundary(payload, meta, backward, rank if backward else (rank - 1))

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

_SPEL = {}  # PROJ=spel: boundary -> the sender's projector version of the chunk in flight (the twin runs a chunk's stages in order)

def _polar(A):
    """Nearest matrix with orthonormal columns (the polar factor U V^T of A's thin SVD)."""
    U, _, Vh = torch.linalg.svd(A.float(), full_matrices=False)
    return (U @ Vh).to(A.dtype)

_PCA = {}  # PROJ=pca: boundary -> {U: basis d x R or None, C: EMA covariance, W: window sum, chunks, refreshes}

def _pca_basis(b, default):
    st = _PCA.get(b)
    return default if st is None or st["U"] is None else st["U"]

@torch.no_grad()
def _pca_observe(b, v, default):
    """Sender side of boundary b: accumulate the covariance of the pre-projection vectors v (..., d). After PCA_FIRST data steps,
    then every PCA_EVERY, set the basis to the top-R eigenvectors of the EMA covariance. The reconstruction U U^T v does not
    depend on the eigenvectors' signs or rotation within the subspace, so a refresh moves only the subspace."""
    st = _PCA.setdefault(b, dict(U=None, C=None, W=None, chunks=0, refreshes=0))
    v2 = v.reshape(-1, v.size(-1))[::4].float()      # every 4th token: plenty for a d x d covariance, 4x cheaper
    cw = v2.T @ v2 / v2.size(0)
    st["W"] = cw if st["W"] is None else st["W"] + cw
    st["chunks"] += 1
    if st["chunks"] >= (PCA_FIRST if st["refreshes"] == 0 else PCA_EVERY) * CHUNKS:
        win = st["W"] / st["chunks"]
        st["C"] = win if st["C"] is None else PCA_BETA * st["C"] + (1 - PCA_BETA) * win
        _, evecs = torch.linalg.eigh(st["C"])
        st["U"] = evecs[:, -R_DIM:].flip(-1).contiguous().to(default.device, default.dtype)
        st["W"], st["chunks"] = None, 0
        st["refreshes"] += 1

class WeightSource:
    """The weights a stage's forward reads: None = the module's own parameters."""
    def __init__(self):
        self.current = None

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.s = stage_index
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        lo, hi = stage_layer_ranges()[stage_index]
        self.blocks = nn.ModuleList([gpt.blocks[i] for i in range(lo, hi)])
        self.prefixes = [f"blocks.{i}." for i in range(hi - lo)]
        self.loops = LOOPS[stage_index]
        self.train_frac = 0.0            # fraction of training done at the chunk in the forward (set by StageTrainer; MTP)
        self.val_frac = None             # VAL_PATCH: the running validation's step / TRAIN_STEPS (set by AsyncPipe.evaluate)
        self.early_body = False          # EARLY_RECOMPUTE: AsyncPipe's re-run of a chunk's forward (the body groups without checkpoint)
        if self.is_first:
            self.embed, self.norm1 = gpt.embed, gpt.norm1
            if SSN:
                self.sub_embed = gpt.sub_embed
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
            if BACKOUT >= 0:                             # BACKOUT: the share of the snapshot taken back out, 0 at first
                self.backout = nn.Parameter(torch.zeros(1))
        if ANCHOR != "none" and not self.is_first:
            self.anchor = gpt.anchors[str(stage_index)]
        if VE_S[stage_index] > 0:
            self.ve = gpt.ves[str(stage_index)]
        if UNET > 0 and hi - lo >= 2:
            self.unet_w = nn.Parameter(torch.full(((hi - lo) // 2,), float(UNET)))
        if ATTN_RES and hi - lo >= 2:                    # one depth query per sublayer, one for the stage output
            self.attnres_w = nn.Parameter(torch.zeros(2 * (hi - lo) + 1, MODEL_DIM))
        if (NG_ORDERS or NG_CTX) and self.is_last:       # hint gates, one per (order, bucket): logit bonus and input weight
            nh = len(NG_ORDERS) + len(NG_TOP2) + len(NG_CTX) + PRED_PASS  # NG_TOP2 after the table; PRED_PASS last
            self.ng_out = nn.Parameter(torch.zeros(nh * NG_NBK))
            if NG_INPUT:
                self.ng_in = nn.Parameter(torch.zeros(nh * NG_NBK))
            if NG_DYN:
                self.ng_dyn = nn.Parameter(torch.zeros(nh, MODEL_DIM))
        if PRED_PASS and stage_index == PRED_S:          # the probe whose top-k guesses cross boundary PRED_S
            self.probe_E = nn.Parameter(torch.zeros(VOCAB_SIZE, PRED_RANK))
            self.probe_P = nn.Parameter(torch.zeros(PRED_RANK, MODEL_DIM))
            self._probe_x = []                           # the body's output of the chunk in the forward, left for the probe
        if stage_index in NG_UP:                         # an earlier stage reads the hints too: input gates only
            self.ng_in = nn.Parameter(torch.zeros((len(NG_ORDERS) + len(NG_TOP2) + len(NG_CTX)) * NG_NBK))
        if PROJ == "untied":
            if not self.is_last:
                self.enc = nn.Parameter(gpt.enc[str(stage_index)].data)
            if not self.is_first:
                self.dec = nn.Parameter(gpt.dec[str(stage_index - 1)].data)
        out_b, in_b = stage_index, stage_index - 1
        pj_out, pj_in = (0, 0) if PROJ_SHARED else (out_b, in_b)
        r_out = R_B[out_b] if not self.is_last else 0    # coordinates on the outbound / inbound boundary
        r_in = R_B[in_b] if not self.is_first else 0
        if PROJ == "spel" and not self.is_last:
            self.proj_A = nn.Parameter(_seeded_orthonormal(MODEL_DIM, r_out, _SEED_PROJ + pj_out))
        if SHORTEN > 1:
            assert PROJ == "fixed" and not DOC_MASK and SEQ_LEN % SHORTEN == 0, "SHORTEN: PROJ=fixed, no DOC_MASK"
            if not self.is_first and not self.is_last:   # coarse anchors: token i of a chunk enters through its own rotation
                self.register_buffer("Q_off", torch.stack([_seeded_orthonormal(MODEL_DIM, MODEL_DIM, _SEED_ANCHOR + 1000 + i)
                                                           for i in range(SHORTEN)]), persistent=False)
        if not self.is_last:
            out_rows = MODEL_DIM * (SHORTEN if self.is_first else 1)
            U_out = self._basis(out_rows, r_out, RT_B[out_b], _SEED_PROJ + pj_out)
            if SSN and SHORTEN > 1 and self.is_first:   # each token's exact subspace coordinates, then one squeeze k*R -> R
                U = _seeded_orthonormal(MODEL_DIM, R_DIM, _SEED_PROJ)
                U_out = torch.block_diag(*([U] * SHORTEN)) @ _seeded_orthonormal(SHORTEN * R_DIM, R_DIM, _SEED_PROJ + 999)
            self.register_buffer("U_out", U_out, persistent=False)
            self.register_buffer("Q_out", _seeded_orthonormal(r_out, r_out, _SEED_ROT + out_b), persistent=False)
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.register_buffer("U_in", self._basis(MODEL_DIM, r_in, RT_B[in_b], _SEED_PROJ + pj_in), persistent=False)
            self.register_buffer("Q_in", _seeded_orthonormal(r_in, r_in, _SEED_ROT + in_b), persistent=False)
            self.wire_meta = ((mbs, SEQ_LEN // SHORTEN // ST_B[in_b], raw_width(in_b)), torch.bfloat16)
            self.wire_meta_tok = self.wire_meta          # PATCH: the token-level shape (wire_meta follows the chunk's patch size)
            if DEC_NORM:
                self.dec_gains = nn.Parameter(torch.ones(MODEL_DIM))
            if DEC_MLP > 0:
                self.decm_fc = nn.Parameter(torch.empty(DEC_MLP, r_in))
                self.decm_proj = nn.Parameter(torch.empty(MODEL_DIM, DEC_MLP))
        self.register_buffer("freq", _rope_freq(HEAD_DIM, torch.device("cpu")), persistent=False)
        self.wsrc = WeightSource()

    def weights(self):
        return self.wsrc.current if self.wsrc.current is not None else dict(self.named_parameters())

    @staticmethod
    def _basis(rows, r, rot, seed):
        """The boundary's seeded projection: rows x r, or under ROT_B (rot > 1) rot slices of one orthonormal basis, [rot, rows, r]
        (slice j serves the positions t with t mod rot == j). Sender and receiver derive the same tensor from the seed."""
        if rot == 1:
            return _seeded_orthonormal(rows, r, seed)
        return _seeded_orthonormal(rows, rot * r, seed).view(rows, rot, r).permute(1, 0, 2).contiguous()

    @staticmethod
    def _project(x, U, rot):
        """x [B, T, d] -> coordinates [B, T, r]: x @ U, or position t through slice t mod rot."""
        if rot == 1:
            return x @ U.to(x.dtype)
        B, T, D = x.shape
        return torch.einsum("bnkd,kdr->bnkr", x.reshape(B, T // rot, rot, D), U.to(x.dtype)).reshape(B, T, -1)

    @staticmethod
    def _expand(z, U, rot):
        """Coordinates [B, T, r] -> model width [B, T, d]: z @ U^T, or position t through slice t mod rot."""
        if rot == 1:
            return z @ U.T.to(z.dtype)
        B, T, R = z.shape
        return torch.einsum("bnkr,kdr->bnkd", z.reshape(B, T // rot, rot, R), U.to(z.dtype)).reshape(B, T, -1)

    # -- in-graph codec ------------------------------------------------------------------------
    @staticmethod
    def _table_vec(W, prefix, mod, ids):
        """E[ids] @ P (+ the frozen token code x gains under ANCHOR_CODE) for the module at `prefix` (anchor or embed)."""
        a = F.embedding(ids, W[prefix + ".E"]).to(torch.bfloat16) @ mod.P.to(torch.bfloat16)
        if ANCHOR_CODE > 0:
            a = a + F.embedding(ids, _token_code(ids.device)) * W[prefix + ".code_gains"].to(torch.bfloat16)
        for n in range(2, NGRAM + 1):
            a = a + F.embedding(_ngram_ids(ids, n), W[f"{prefix}.E{n}"]).to(torch.bfloat16) @ getattr(mod, f"P{n}").to(torch.bfloat16)
        return a

    def _hint_vec(self, W, ht, gate, hbk=None):
        """sum_k gate[..., k] * (the anchor vector of token ht[..., k]): what K _table_vec calls would add, with the gated sum
        taken on the table rows, so there is one projection instead of K (the vector is linear in the row). NG_SPREAD (hbk
        given): the misses (bucket 0, whose gate is exactly 0) read spread rows of the table instead of row 0 (the same
        zeros in the sum; the table's gradient gets zeros there instead of in one giant row-0 segment)."""
        rows = torch.where(hbk > 0, ht, _spread_rows(ht.shape, ht.device)) if NG_SPREAD and hbk is not None else ht
        code = (_token_code(ht.device), W["anchor.code_gains"]) if ANCHOR_CODE > 0 else (None, None)
        fn = _maybe_compile(_hint_vec_fn) if NG_FUSE else _hint_vec_fn
        return fn(gate, rows, ht, W["anchor.E"], self.anchor.P, *code)

    @staticmethod
    def _pool(v, K):
        """PATCH: [B, T, d] token vectors -> [B, T / K, d], the mean over each patch of K tokens."""
        return v if K == 1 else v.view(v.size(0), v.size(1) // K, K, v.size(2)).mean(2)

    def patch_k(self):
        """Patch size of the chunk in the forward: the PATCH entry whose phase the chunk falls in, 1 after the last phase
        and in validation (VAL_PATCH: in validation, the entry whose phase the validation's step falls in)."""
        frac = self.train_frac if torch.is_grad_enabled() else (self.val_frac if VAL_PATCH else None)
        if _PATCH_ON and frac is not None:
            for k, end in zip(PATCH, PATCH_END):
                if frac < end:
                    return k
        return 1

    def anchor_vec(self, W, ids, K=1):
        if SHORTEN > 1 and not self.is_first and not self.is_last:   # one vector per chunk of k tokens
            k = SHORTEN
            return sum(self._table_vec(W, "anchor", self.anchor, ids[:, i::k]) @ self.Q_off[i].to(torch.bfloat16)
                       for i in range(k)) * (1.0 / math.sqrt(k))
        return self._pool(self._table_vec(W, "anchor", self.anchor, ids), K)

    def decode_in(self, z_raw, W, ids, K=1, keep_anchor=False):
        R = R_B[self.s - 1]
        z = z_raw[..., :R]
        if not LOCAL_IDS:
            ids = z_raw[..., R].contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
        if PROJ == "none":
            x = z
        else:
            if ROTATE:
                z = z @ self.Q_in.T.to(z.dtype)
            if PROJ == "untied":
                x = _lin(z, W["dec"])
            elif PROJ == "spel":
                x = z @ _SPEL[self.s - 1].T.to(z.dtype)
            else:
                U = _pca_basis(self.s - 1, self.U_in) if PROJ == "pca" else self.U_in
                x = self._expand(z, U, RT_B[self.s - 1])
            if DEC_MLP > 0:                              # learned nonlinear expansion of the (un-rotated) coordinates
                x = x + _lin(_lin(z, W["decm_fc"]).relu().square(), W["decm_proj"])
            if DEC_NORM:
                x = x * (x.float().square().mean(-1, keepdim=True) + 1e-2).rsqrt().to(x.dtype) * W["dec_gains"].to(x.dtype)
        if ST_B[self.s - 1] > 1:                         # the vectors go back to the last position of each group of k tokens
            k = ST_B[self.s - 1]
            full = x.new_zeros(x.size(0), x.size(1) * k, x.size(2))
            full[:, k - 1::k] = x
            x = full
        if SHORTEN > 1 and self.is_last:  # token t may use chunk c only once the chunk has ended: c = (t + 1) // k - 1
            k = SHORTEN
            up = x.repeat_interleave(k, dim=1)                          # up[:, t] = chunk t // k
            x = torch.cat([torch.zeros_like(up[:, :k - 1]), up[:, :up.size(1) - (k - 1)]], dim=1)
        anc = None
        if ANCHOR != "none":
            anc = self.anchor_vec(W, ids, K)
            x = x + anc
        return (x, ids, anc) if keep_anchor else (x, ids)       # keep_anchor (ANCHOR_ONCE): the vector, for its other uses

    def encode_out(self, x, W, ids, x_first, K=1, anc=None):
        if ANCHOR == "mapl":                             # anc: the anchor vector the decode computed (ANCHOR_ONCE)
            x = x - (x_first if self.is_first else anc if anc is not None else self.anchor_vec(W, ids, K))
        if SHORTEN > 1 and self.is_first:
            B, T, D = x.shape
            x = x.reshape(B, T // SHORTEN, SHORTEN * D)
        if ST_B[self.s] > 1:                             # only the last position of each group of k tokens crosses
            x = x[:, ST_B[self.s] - 1::ST_B[self.s]]
        if PROJ == "none":
            z = x
        else:
            if PROJ == "untied":
                z = _lin(x, W["enc"])
            elif PROJ == "spel":
                _SPEL[self.s] = W["proj_A"]
                z = x @ W["proj_A"].to(x.dtype)
            else:
                if PROJ == "pca" and torch.is_grad_enabled() and torch._C._current_graph_task_id() == -1:
                    _pca_observe(self.s, x.detach(), self.U_out)   # training forwards only: not evals, not RECOMPUTE's rerun in backward
                U = _pca_basis(self.s, self.U_out) if PROJ == "pca" else self.U_out
                z = self._project(x, U, RT_B[self.s])
            if ROTATE:
                z = z @ self.Q_out.to(z.dtype)
        z = z.to(torch.bfloat16)
        if not LOCAL_IDS:
            z = torch.cat([z, ids.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)], dim=-1)
        return z

    # -- the stage body (checkpointed when RECOMPUTE) -------------------------------------------
    @staticmethod
    def _hint_gates(g, hbk):
        """Gate of every hint: g[k * NG_NBK + bucket], 0 where the bucket is 0 (no hint). g [K * NG_NBK], hbk [B, T, K]."""
        off = torch.arange(hbk.size(-1), device=hbk.device) * NG_NBK
        return g.float().gather(0, (hbk + off).view(-1)).view(hbk.shape) * (hbk > 0)   # gather: its backward is one scatter_add

    def _body(self, h_or_ids, W, ids, doc, ht=None, hbk=None, K=1):
        anc = None                                       # ANCHOR_ONCE: the anchor vector of this group, computed once
        if self.is_first:
            ids = h_or_ids
            e = self._table_vec(W, "embed", self.embed, ids) if EMBED_CODE else F.embedding(ids, W["embed.weight"])
            e = self._pool(e, K)                         # PATCH: a position is the mean of its K token embeddings
            x = F.rms_norm(e, (MODEL_DIM,), weight=W["norm1.gains"].to(torch.bfloat16))
            x_first = x
            if SSN:   # the residual starts in the subspace: the boundary subtracts x_first and carries these coordinates
                x = x + F.embedding(ids, W["sub_embed"]).to(torch.bfloat16) @ _ssn_basis(ids.device, torch.bfloat16).T
        else:
            if ANCHOR_ONCE:
                x, ids, anc = self.decode_in(h_or_ids, W, ids, K, keep_anchor=True)
            else:
                x, ids = self.decode_in(h_or_ids, W, ids, K)
            x_first = None
            if ht is not None and NG_INPUT:              # NG_ORDERS / NG_CTX: the hinted next tokens' vectors enter the stream, gated
                x = x + self._hint_vec(W, ht, self._hint_gates(W["ng_in"], hbk).to(x.dtype), hbk)
        if doc is None and DOC_MASK:
            doc = torch.cumsum((ids == EOT_ID).int(), dim=1)
        if XROW and (XROW_VAL or torch.is_grad_enabled()):   # this group's rows are one stream (built outside the compiled blocks);
            doc = _xrow_ctx(x.size(0), x.size(1), self.freq, XROW // K)   # XROW_VAL=0: validation (grad off) reads rows alone
        if ROPE_TABLE and doc is None:                   # rows alone: RoPE's tables for this row length (outside the compiled blocks)
            doc = _rope_table(x.size(1), self.freq)
        U = _ssn_basis(x.device, torch.bfloat16) if SSN else None
        tok = None                                       # the stage's token vector: stage 0's input, later stages' anchor
        own_table = VE_S[self.s] > 0                     # this stage has a dedicated value table
        if (VALUE_ANCHOR > 0 and not own_table) or X0_SKIP:
            tok = x_first if self.is_first else anc if anc is not None else (
                self.anchor_vec(W, ids, K) if ANCHOR != "none" else None)
        ve = None
        if VALUE_ANCHOR > 0:
            ve = self._pool(F.embedding(ids, W["ve.E"]).to(torch.bfloat16) @ self.ve.P.to(torch.bfloat16), K) if own_table else tok
        x0 = tok if X0_SKIP else None
        unet_w = W["unet_w"] if "unet_w" in W else None
        if self.is_last and BACKOUT >= 0:                # BACKOUT: the final state less its share of the snapshot
            x, xs = _maybe_compile(blocks_fn)(x, W, self.prefixes, self.loops, self.freq, doc, U, ve, x0, unet_w, BACKOUT)
            return x - W["backout"].type_as(x) * xs
        x = _maybe_compile(blocks_fn)(x, W, self.prefixes, self.loops, self.freq, doc, U, ve, x0, unet_w)
        if self.is_last:
            return x
        if PRED_PASS and self.s == PRED_S and torch._C._current_graph_task_id() == -1:
            self._probe_x.append(x.detach())             # read once per chunk by _pass_guesses (not by RECOMPUTE's rerun in backward)
        return self.encode_out(x, W, ids, x_first, K, anc=anc)

    def _head_sets_ahead(self, targets, ht, hbk, V):
        """FUSED_LAST with HEAD_SET and HEAD_FUSED (not in a PATCH phase): a body group's candidate sets, made before its body
        (the call _head would make after it, in the same order: the same sets), and whether some target lies outside its
        sub-chunk's set (V: the head's rows), which FusedHeadLoss reads after the body is queued (_HostFlag) instead of a
        sync that drains the queue. None where _head makes its own sets."""
        if not (HEAD_FUSED and HEAD_SET and head_set_size(self.train_frac)):
            return None
        S = head_sets(targets.device, targets, ht, hbk, -(-targets.size(0) // CE_SEQS), head_set_size(self.train_frac))
        return S, _HostFlag(_head_set_outside(S, targets, V))

    def _head(self, x, W, targets, ht=None, hbk=None, K=1, ahead=None):
        """The last stage's loss sum on a chunk, in CE_SEQS-sequence sub-chunks. ahead: _head_sets_ahead's sets and flag."""
        if HEAD_FP32:                    # the whole head in float32 (its gradient returns to the body in the body's dtype)
            x = x.float()
        if K > 1:                       # PATCH: patch p's output is scored on tokens (p+1)K .. (p+2)K-1 = targets[(p+1)K-1 ...]
            tk = F.pad(targets[:, K - 1:].long(), (0, K - 1), value=-1).view(targets.size(0), -1, K)
            S = None
            if HEAD_SET and torch.is_grad_enabled() and head_set_size(self.train_frac):
                S = head_sets(x.device, tk, None, None, -(-x.size(0) // CE_SEQS), head_set_size(self.train_frac))
            if FUSED_HEAD and torch.is_grad_enabled():
                return FusedHeadLoss.apply(x, W["norm2.gains"], W["proj.weight"], W["proj.bias"], tk, None, None, S, None, True)
            loss = x.new_zeros((), dtype=torch.float32)
            fn = _maybe_compile(head_loss_fn)
            for i in range(0, x.size(0), CE_SEQS):
                args = (x[i:i + CE_SEQS], W["norm2.gains"], W["proj.weight"], W["proj.bias"], tk[i:i + CE_SEQS],
                        *(() if S is None else (None, None, S[i // CE_SEQS])))
                if torch.is_grad_enabled():
                    loss = loss + torch_ckpt.checkpoint(fn, *args, use_reentrant=False, patch=True)
                else:
                    loss = loss + fn(*args, patch=True)
            return loss
        hint = ()
        if ht is not None:
            hb = self._hint_gates(W["ng_out"], hbk)
            if NG_DYN:                   # ... plus each order's read of the final state, where that order has a hint
                hb = hb + (F.rms_norm(x.float(), (x.size(-1),)) @ W["ng_dyn"].float().T) * (hbk > 0)
            hint = (ht, hb)
        S = None
        if HEAD_SAMPLE > 0 and torch.is_grad_enabled():
            S = head_subsets(x.device, targets, -(-x.size(0) // CE_SEQS))
            hint = hint or (None, None)
        elif HEAD_SET and torch.is_grad_enabled() and head_set_size(self.train_frac):
            S = head_sets(x.device, targets, ht, hbk, -(-x.size(0) // CE_SEQS), head_set_size(self.train_frac)) \
                if ahead is None else ahead[0]
            hint = (torch.where(hbk > 0, ht, -1), hint[1]) if hint else (None, None)   # slots without a hint: -1
        mtp = None
        if any(MTP) and torch.is_grad_enabled():
            w = mtp_weights(self.train_frac)
            mtp = x.new_tensor(w, dtype=torch.float32) if any(w) else None   # all annealed away: the plain head again
        if FUSED_HEAD and torch.is_grad_enabled():
            extra = (*hint, *(() if S is None else (S,))) if mtp is None else (*(hint or (None, None)), S, mtp)
            if ahead is not None:                                            # the outside-the-set flag made before the body
                extra = (*hint, S, None, False, ahead[1])
            return FusedHeadLoss.apply(x, W["norm2.gains"], W["proj.weight"], W["proj.bias"], targets, *extra)
        loss = x.new_zeros((), dtype=torch.float32)
        fn = _maybe_compile(head_loss_fn)
        kw = {} if mtp is None else {"mtp": mtp}
        for i in range(0, x.size(0), CE_SEQS):
            args = (x[i:i + CE_SEQS], W["norm2.gains"], W["proj.weight"], W["proj.bias"], targets[i:i + CE_SEQS],
                    *(None if h is None else h[i:i + CE_SEQS] for h in hint), *(() if S is None else (S[i // CE_SEQS],)))
            if torch.is_grad_enabled():
                loss = loss + torch_ckpt.checkpoint(fn, *args, use_reentrant=False, **kw)
            else:
                loss = loss + fn(*args, **kw)
        return loss

    def _pass_guesses(self, z, W, targets):
        """PRED_PASS, stage PRED_S: the outbound coordinates z [B, T, r] with the probe's top-k guesses appended as 3k
        columns (see guess_columns). The probe reads the body's output detached, in CE_SEQS-sequence sub-chunks; in a
        training forward (targets given, grad on) it also takes its own gradients there, which ride on z's backward."""
        xs, self._probe_x = self._probe_x, []
        assert xs, "PRED_PASS: no body output was left for the probe"
        x = xs[0] if len(xs) == 1 else torch.cat(xs)
        train = torch.is_grad_enabled() and targets is not None
        E, P = W["probe_E"], W["probe_P"]
        params = [p.detach().requires_grad_(train) for p in (E, P)]
        fn = _maybe_compile(probe_fn)
        T = x.size(1)
        ids = torch.empty(x.size(0) * T, PRED_PASS, dtype=torch.int64, device=x.device)
        lp = torch.empty(x.size(0) * T, PRED_PASS, dtype=torch.float32, device=x.device)
        grads = [None, None]
        with torch.set_grad_enabled(train):
            for i in range(0, x.size(0), CE_SEQS):
                li, ki, vi = fn(x[i:i + CE_SEQS], *params, targets[i:i + CE_SEQS] if train else None)
                ids[i * T:i * T + ki.size(0)] = ki
                lp[i * T:i * T + ki.size(0)] = vi.detach()
                if train:
                    grads = [g if d is None else d.add_(g) for d, g in zip(grads, torch.autograd.grad(li, params))]
        z = torch.cat((z, guess_columns(ids, lp).view(*z.shape[:-1], -1).to(z.dtype)), -1)
        return _ProbeGrads.apply(z, E, P, *grads) if train else z

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, ids: Tensor = None):
        tp = _pstart()                   # PIPE_PROFILE: this training forward's parts (unpack, hints, the rest)
        W = self.weights()
        K = self.patch_k()               # PATCH: this chunk's patch size (1: token level)
        if _PATCH_ON and not self.is_first:   # the inbound message has one row per patch
            m, dt = self.wire_meta_tok
            self.wire_meta = ((m[0], m[1] // K, m[2]), dt)
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            pass
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x = decode(x)
            if AUX_LOSS > 0 and torch.is_grad_enabled() and targets is not None and not self.is_last:
                xin, _ = self.decode_in(x, W, ids)
                k = AUX_STRIDE
                _AUX.append(AUX_LOSS * k * torch_ckpt.checkpoint(_aux_ce, xin[:, ::k], targets[:, ::k], use_reentrant=False))
        tp = _psplit("f_unpack", tp)
        ht = hbk = None
        hinted = self.is_last or self.s in NG_UP
        if NG_ORDERS and hinted:         # hints come from tokens processed before this chunk; training then adds the chunk
            ng = _ngram_hints(x.device, self.s)
            add = (self.is_last or not NG_SHARE) and torch.is_grad_enabled() and targets is not None and not _WARMING[0]
            hh = ng.hashes(ids) if K == 1 or add else None   # one hash chain for the lookup and the insert
            if K == 1:                   # PATCH: no hints at patch level; the table still takes the chunk
                ht, hbk = ng.lookup(ids, hh)
            if add:
                ng.insert(ids, targets, hh)
        if NG_CTX and hinted:            # in-window copy hints: appended after the table's columns
            ct, cbk = context_hints(ids, NG_CTX)
            ht, hbk = (ct, cbk) if ht is None else (torch.cat((ht, ct), -1), torch.cat((hbk, cbk), -1))
        if PRED_PASS and self.is_last:   # stage PRED_S's guesses, from the message: appended last
            gt, gbk = guess_hints(x)
            ht, hbk = (gt, gbk) if ht is None else (torch.cat((ht, gt), -1), torch.cat((hbk, gbk), -1))
        tp = _psplit("f_hints", tp)
        if self.is_last and FUSED_LAST and FUSED_HEAD and torch.is_grad_enabled() and targets is not None:
            names = list(W)
            return FusedLastStage.apply(self, names, x, ids, targets, ht, hbk, K, *(W[k] for k in names))
        if RECOMPUTE and torch.is_grad_enabled():
            n = -(-x.size(0) // BODY_SPLIT)              # sequences per checkpointed group
            cut = lambda t, i: None if t is None else t[i:i + n]
            if self.early_body:                          # EARLY_RECOMPUTE: the same groups, their graphs kept for the backward
                parts = [self._body(x[i:i + n], W, cut(ids, i), None, cut(ht, i), cut(hbk, i), K) for i in range(0, x.size(0), n)]
            else:
                parts = [torch_ckpt.checkpoint(self._body, x[i:i + n], W, cut(ids, i), None, cut(ht, i), cut(hbk, i), K,
                                               use_reentrant=False) for i in range(0, x.size(0), n)]
            x = parts[0] if len(parts) == 1 else torch.cat(parts)
        else:
            x = self._body(x, W, ids, None, ht, hbk, K)
        if self.is_last:                 # returns the per-chunk loss sum
            return self._head(x, W, targets, ht, hbk, K)
        if PRED_PASS and self.s == PRED_S:
            x = self._pass_guesses(x, W, targets)
        x = encode(x)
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

def _remez_odd_quintic(a, b, iters=100):
    """The minimax odd quintic p(x) = c1 x + c3 x^3 + c5 x^5 approximating 1 on [a, b] (Remez: equioscillation at a, two
    interior extrema and b). Pure Python, so the coefficients are the same constants on every device."""
    xs = [a, a + 0.3 * (b - a), a + 0.75 * (b - a), b]
    sol, e_prev = None, None
    for _ in range(iters):
        M = [[x, x ** 3, x ** 5, sg, 1.0] for x, sg in zip(xs, (1.0, -1.0, 1.0, -1.0))]
        for i in range(4):                              # Gauss-Jordan with partial pivoting on the 4 x 5 augmented system
            piv = max(range(i, 4), key=lambda r: abs(M[r][i]))
            M[i], M[piv] = M[piv], M[i]
            for r in range(4):
                if r != i:
                    f = M[r][i] / M[i][i]
                    M[r] = [u - f * v for u, v in zip(M[r], M[i])]
        sol = [M[i][4] / M[i][i] for i in range(4)]
        c1, c3, c5, e = sol
        disc = 9 * c3 * c3 - 20 * c5 * c1               # interior extrema: c1 + 3 c3 x^2 + 5 c5 x^4 = 0
        if c5 == 0 or disc <= 0:
            break
        ts = sorted(t for t in ((-3 * c3 - math.sqrt(disc)) / (10 * c5), (-3 * c3 + math.sqrt(disc)) / (10 * c5)) if a * a < t < b * b)
        if len(ts) != 2:
            break
        xs = [a, math.sqrt(ts[0]), math.sqrt(ts[1]), b]
        if e_prev is not None and abs(e - e_prev) < 1e-15:
            break
        e_prev = e
    return sol[:3]

_POLAR = {}
def polar_express_coeffs(k, low=2.0 ** -12, cushion=0.02, safety=1.01):
    """NS_POLAR: k (a, b, c) steps X <- a X + (b A + c A^2) X. Each step's quintic is the minimax one on [max(l, cushion u),
    u], rescaled so its range on [l, u] is centred on 1; all but the last see their input shrunk by `safety`; then
    [l, u] becomes that range."""
    if k not in _POLAR:
        grid = [low + (1.0 - low) * i / 20000 for i in range(20001)]
        l, u, out = low, 1.0, []
        for step in range(k):
            c = _remez_odd_quintic(max(l, cushion * u), u)
            g = [x for x in grid if l <= x <= u] + [l, u]
            vals = [c[0] * x + c[1] * x ** 3 + c[2] * x ** 5 for x in g]
            sc = 2.0 / (min(vals) + max(vals))
            c = [v * sc for v in c]
            if step < k - 1:
                c = [c[0] / safety, c[1] / safety ** 3, c[2] / safety ** 5]
            vals = [c[0] * x + c[1] * x ** 3 + c[2] * x ** 5 for x in g]
            l, u = min(vals), max(vals)
            grid = [l + (u - l) * i / 20000 for i in range(20001)]
            out.append(tuple(c))
        _POLAR[k] = out
    return _POLAR[k]

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    if NS_POLAR:                                         # Polar Express: per-step quintics (coefficients cached at Muon init)
        X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
        for a, b, c in polar_express_coeffs(NS_POLAR):
            A = X @ X.mT
            B = b * A + c * A @ A
            X = a * X + B @ X
        if G.size(-2) > G.size(-1):
            X = X.mT
        return X
    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = 2, -1.5, 0.5
    for _ in range(NS_ITERS):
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

def _normuon(update, v, beta2):
    """NORMUON: equalise the orthogonalised update across neurons. v: EMA of the mean squared update per row (tall or
    square matrix) or per column (wide matrix), no bias correction; the update's Frobenius norm is kept."""
    u = update.float()
    n0 = u.norm(dim=(-2, -1), keepdim=True)
    v.lerp_(u.square().mean(-1 if u.size(-2) >= u.size(-1) else -2, keepdim=True), 1 - beta2)
    u = u / v.clamp(min=1e-10).sqrt()
    return u * (n0 / u.norm(dim=(-2, -1), keepdim=True).clamp(min=1e-10))

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95, normuon=None, split=None):
        assert isinstance(params, list) and len(params) >= 1
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu, normuon=NORMUON if normuon is None else normuon)
        super().__init__(params, defaults)
        self.split = split or {}                 # MUON_SPLIT: id(param) -> row blocks (attention heads), orthogonalized apart
        if NS_POLAR:
            polar_express_coeffs(NS_POLAR)       # computed here, outside any compiled region; the steps read the cached constants

    @torch.no_grad()
    def step(self):
        fn = _maybe_compile(_muon_update)
        for group in self.param_groups:
            todo = []                                     # (p, its state, update rows view shape or None)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                    state["mu"] = torch.zeros((), device=p.device)
                state["mu"].fill_(group["mu"])  # tensor: the momentum schedule must not retrigger compilation
                heads = self.split.get(id(p), 0)
                todo.append((p, state, (heads, p.size(-2) // heads, p.size(-1)) if heads else None))
            updates = {}
            if MUON_BATCH:                                # one orthogonalization per shape: the stacked matrices
                by_shape = {}
                for p, state, rows in todo:
                    by_shape.setdefault(tuple(rows or p.shape), []).append((p, state, rows))
                for shape, items in by_shape.items():
                    n, pshape = len(items), items[0][0].shape
                    g = torch.stack([p.grad.view(shape) for p, _, _ in items])
                    m = torch.stack([state["momentum"].view(shape) for _, state, _ in items])
                    u = fn(g.reshape(-1, *shape[-2:]), m.reshape(-1, *shape[-2:]), items[0][1]["mu"]).reshape(n, *pshape)
                    for k, (_, state, _) in enumerate(items):
                        state["momentum"].view(shape).copy_(m[k])
                    if group["normuon"] > 0:              # NorMuon on the stack (per matrix: its rows' or columns' EMA)
                        for p, state, _ in items:
                            if "v" not in state:
                                tall = p.size(-2) >= p.size(-1)
                                state["v"] = torch.zeros(*p.shape[:-2], p.size(-2) if tall else 1, 1 if tall else p.size(-1),
                                                         device=p.device)
                        v = torch.stack([state["v"] for _, state, _ in items])
                        u = _normuon(u, v, group["normuon"])
                        for k, (_, state, _) in enumerate(items):
                            state["v"].copy_(v[k])
                    for k, (p, _, _) in enumerate(items):
                        updates[id(p)] = u[k]
            for p, state, rows in todo:
                if id(p) in updates:
                    update = updates[id(p)]
                else:
                    if rows:                     # MUON_SPLIT: one orthogonalization per head's rows (views share the buffers)
                        update = fn(p.grad.view(rows), state["momentum"].view(rows), state["mu"]).view(p.shape)
                    else:
                        update = fn(p.grad, state["momentum"], state["mu"])
                    if group["normuon"] > 0:
                        if "v" not in state:
                            tall = p.size(-2) >= p.size(-1)
                            state["v"] = torch.zeros(*p.shape[:-2], p.size(-2) if tall else 1, 1 if tall else p.size(-1),
                                                     device=p.device)
                        update = _normuon(update, state["v"], group["normuon"])
                if MUON_HYPERBALL:
                    if "R" not in state:                     # the sphere's radius: the matrix's norm at its first update
                        state["R"] = float(p.norm())
                    if state["R"] > 0:                       # a step of Frobenius norm lr * R, no weight decay; Inner.update
                        u = update.float()                   # projects the weight back onto the sphere after error feedback
                        p.add_((u * (state["R"] / u.norm().clamp_min(1e-30))).to(p.dtype), alpha=-group["lr"])
                        continue
                if MUON_CWD:                                 # decay only where the update already moves the weight to zero
                    p.addcmul_(p, (update * p >= 0).to(p.dtype), value=-group["lr"] * group["weight_decay"])
                else:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update.to(p.dtype), alpha=-group["lr"])


########################################
#   Track-3 record #46 optimizer stack #
########################################
# Verbatim copy of dev/track3_optim.py (tests/test_track3_embed.py asserts byte equality), executed in
# its own namespace so its helpers do not shadow the baseline Muon above. Contest rule 5: all code in
# this one file, no third-party optimizer imports.
_TRACK3_SRC = r'''"""
Stage-local port of the optimizer stack of modded-nanogpt Track 3 record #46
(2,690 steps to 3.28 on 12x768: SOAP-Muon + RowFloor + radius pin + post-pin CWD +
PowerCool + Muon-mu schedule + EMA-Nesterov + Tail-EMA readout + tuned aux Adam).

Reference (what the tests in tests/test_track3_optim.py compare against):
  KellerJordan/modded-nanogpt @ 4ea6b937337a4889b8cfe3f38a93d120048d8f71
  records/track_3_optimization/results/20260619_cwd_rowfloor_tailema/
      A40_seed0_5c87fa44-7ca7-4d54-971d-d952f9b15792.txt
  i.e. the env-gated trainer embedded in that log, launched (per the record's README) with
  ROWFLOOR=1 ROWFLOOR_FROB=0 ROWFLOOR_RHO=1.0 CWD=0.025 CWD_POST=1 TAILEMA_TAU=150 TAILEMA_LAMBDA=0.6.

One Track3Optimizer owns one pipeline stage's parameters (any subset of the model). It uses torch
only, issues no collectives, and draws no random numbers. Per training step t:

    w_fwd = opt.lookahead_weights()   # EMA-Nesterov forward point  y_t = x_t + s_t * b_t
    ... forward/backward at w_fwd -> grads ...
    opt.step(grads)                   # x_{t+1} = Inner(y_t; grads); then b and the Tail-EMA update
    w_val = opt.readout_weights()     # (1 - lam) * x + lam * EMA(x) once the Tail-EMA exists

The numerics below are copied from the reference with module globals turned into arguments; the
operation order and dtypes (bf16 Newton-Schulz output, fp32 SOAP statistics, param-dtype
EMA-Nesterov buffers) are kept so that the port reproduces the reference trajectory.
See docs/track3_port.md for each technique, its hyperparameters and the horizon rescaling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

REF_HORIZON = 2900  # FINAL_SCHEDULE_STEPS = FINAL_TRAIN_STEPS in record #46

# PowerCool constants of record #46, valid at REF_HORIZON with power 1.2. Each encodes the cooldown
# length (flat_lr / power_c) ** (1 / 1.2): Muon 2387.0 steps (flat until step ~514), every Adam group
# 1413.4 steps (flat until step ~1487).
MUON_POWER_C = 3.3169534699576625e-06
ADAM_EMBED_POWER_C = 4.976805410800738e-05
ADAM_PROJ_POWER_C = 5.184172302917436e-07
ADAM_OTHER_POWER_C = 1.6589351369335795e-06

HIDDEN_SUFFIXES = (".attn.q.weight", ".attn.k.weight", ".attn.v.weight", ".attn.proj.weight",
                   ".mlp.fc.weight", ".mlp.proj.weight")
ATTN_SUFFIXES = (".attn.q.weight", ".attn.k.weight", ".attn.v.weight", ".attn.proj.weight")
ROLES = ("embed", "head", "hidden", "gains", "attn_proj_bias", "aux")


########################################
#     Reference numerics (record #46)  #
########################################

def gram_frobenius_norm_estimate(G: Tensor, keepdim: bool = False, eps: float = 1e-10) -> Tensor:
    X = G.float()
    gram = X.mT @ X if X.size(-2) > X.size(-1) else X @ X.mT
    return gram.norm(dim=(-2, -1), keepdim=keepdim).sqrt().clamp_min(eps)


def _ns_inner(X: Tensor) -> Tensor:
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X


def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    """Muon Newton-Schulz in bf16, pre-scaled by sqrt(||X X^T||_F) (tighter than ||X||_F)."""
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / gram_frobenius_norm_estimate(X, keepdim=True, eps=1e-7).to(X.dtype)
    X = _ns_inner(X)
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def muon_update(update: Tensor, aspect_scale: bool = True) -> Tensor:
    """Newton-Schulz orthogonalization, then the sqrt(max(1, rows/cols)) aspect-ratio scale."""
    update = zeropower_via_newtonschulz5(update)
    if aspect_scale:
        update *= max(1, update.size(-2) / update.size(-1))**0.5
    return update


def tensor_cosine(a: Tensor, b: Tensor, eps: float = 1e-8) -> Tensor:
    a_f, b_f = a.float(), b.float()
    return (a_f * b_f).sum() / (a_f.norm() * b_f.norm()).clamp_min(eps)


def trust_gate(raw: Tensor, soap: Tensor, grad: Tensor, min_agree: float = 0.20,
               min_grad_align: float = 0.0, power: float = 1.0, eps: float = 1e-8) -> Tensor:
    """SOAP is trusted when it agrees with raw momentum and is at least as gradient-aligned."""
    raw_grad = tensor_cosine(raw, grad, eps)
    soap_grad = tensor_cosine(soap, grad, eps)
    soap_raw = tensor_cosine(soap, raw, eps)
    agree_gate = ((soap_raw - min_agree) / (1 - min_agree)).clamp(0, 1)
    denom = (raw_grad - min_grad_align).clamp_min(eps)
    grad_gate = ((soap_grad - min_grad_align) / denom).clamp(0, 1)
    gate = (agree_gate * grad_gate).clamp(0, 1)
    if power != 1.0:
        gate = gate.pow(power)
    return gate


def early_trust_floor_for_step(step: int, floor: float, end: int, fade_end: int) -> float:
    if fade_end <= end:
        return 0.0 if step >= fade_end else floor
    if step < end:
        return floor
    if step >= fade_end:
        return 0.0
    return floor * (fade_end - step) / (fade_end - end)


def bounded_trust_gate(gate: Tensor, step: int, floor: float, cap: float, end: int,
                       fade_end: int) -> Tensor:
    lo = early_trust_floor_for_step(step, floor, end, fade_end)
    hi = cap if step < fade_end else 1.0
    return gate.clamp(min=lo, max=hi)


def norm_preserving_blend(raw: Tensor, soap: Tensor, gate: Tensor, eps: float = 1e-8) -> Tensor:
    blended = raw + (soap - raw) * gate.to(raw.dtype)
    raw_norm = gram_frobenius_norm_estimate(raw, eps=eps)
    blended_norm = gram_frobenius_norm_estimate(blended, eps=eps)
    return (blended * (raw_norm / blended_norm).to(blended.dtype)).to(raw.dtype)


def scale_radial_update(update: Tensor, param: Tensor, outward_scale: float = 0.5,
                        inward_scale: float = 1.0, eps: float = 1e-12) -> Tensor:
    """Radial brake: scale the component of `update` along `param`; outward movement (coeff < 0,
    since the step is p - lr * update) by `outward_scale`, inward by `inward_scale`."""
    update_f = update.float()
    param_f = param.float()
    denom = (param_f * param_f).sum().clamp_min(eps)
    coeff = (update_f * param_f).sum() / denom
    radial = coeff * param_f
    tangential = update_f - radial
    radial_scale = torch.where(
        coeff < 0,
        update_f.new_tensor(outward_scale),
        update_f.new_tensor(inward_scale),
    )
    return (tangential + radial_scale * radial).to(update.dtype)


def target_radius_after_update(param: Tensor, update: Tensor, lr: float, eps: float = 1e-8) -> Tensor:
    """||p|| plus the first-order radius change of the radial component only."""
    param_f = param.float()
    update_f = update.float()
    before_norm = param_f.norm().clamp_min(eps)
    radial_delta = -lr * (update_f * param_f).sum() / before_norm
    return (before_norm + radial_delta).clamp_min(eps)


def rescale_to_radius(param: Tensor, target_norm: Tensor, eps: float = 1e-8) -> None:
    after_norm = param.float().norm().clamp_min(eps)
    param.mul_((target_norm / after_norm).to(param.dtype))


def soap_eigenbasis(mat: Tensor) -> Tensor:
    try:
        _, q = torch.linalg.eigh(mat + 1e-30 * torch.eye(mat.size(0), device=mat.device))
    except RuntimeError:
        _, q = torch.linalg.eigh(mat.double() + 1e-30 * torch.eye(mat.size(0), device=mat.device))
        q = q.float()
    return torch.flip(q, [1])


def soap_basis_qr(row_gg: Tensor, col_gg: Tensor, q_row: Tensor, q_col: Tensor, exp_avg_sq: Tensor):
    """One power-iteration + QR refresh of both eigenbases; exp_avg_sq follows the re-sort."""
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


def soap_precondition_momentum(update: Tensor, state: dict, beta2: float = 0.90,
                               denom_power: float = 0.50, eps: float = 1e-8) -> Tensor:
    """Adam in the gradient-Gram eigenbasis applied to the Nesterov momentum, then rescaled to the
    momentum's Gram-Frobenius norm. Identity until the first basis exists (after step 0)."""
    update_f = update.float()
    if state["q_row"] is None:
        return update
    q_row, q_col = state["q_row"], state["q_col"]
    projected = q_row.T @ update_f @ q_col
    state["exp_avg_sq"].mul_(beta2).add_(projected.square(), alpha=1 - beta2)
    denom = state["exp_avg_sq"].clamp_min(eps * eps).pow(denom_power)
    precond = q_row @ (projected / denom) @ q_col.T
    precond.mul_(gram_frobenius_norm_estimate(update_f, eps=eps) / gram_frobenius_norm_estimate(precond, eps=eps))
    return precond.to(update.dtype)


def soap_update_preconditioner(grad: Tensor, state: dict, shampoo_beta: float = 0.90,
                               precondition_frequency: int = 1) -> None:
    """EMA of G G^T and G^T G from the raw gradient; eigh on the first call, then a QR refresh every
    `precondition_frequency` calls. Runs after the parameter update (the basis lags one step)."""
    grad_f = grad.float()
    state["row_gg"].lerp_(grad_f @ grad_f.T, 1 - shampoo_beta)
    state["col_gg"].lerp_(grad_f.T @ grad_f, 1 - shampoo_beta)
    if state["q_row"] is None:
        state["q_row"] = soap_eigenbasis(state["row_gg"])
        state["q_col"] = soap_eigenbasis(state["col_gg"])
    elif state["soap_step"] > 0 and state["soap_step"] % precondition_frequency == 0:
        state["q_row"], state["q_col"], state["exp_avg_sq"] = soap_basis_qr(
            state["row_gg"], state["col_gg"], state["q_row"], state["q_col"], state["exp_avg_sq"]
        )
    state["soap_step"] += 1


########################################
#              Schedules               #
########################################

def powercool_lr(step: int, flat_lr: float, power_c: float, t_end: int, power: float = 1.2) -> float:
    """Record #46 `_lr`: min(flat_lr, power_c * (t_end - step)^power); reaches 0 at t_end."""
    downward_lr = power_c * max(0.0, t_end - step) ** power
    return min(flat_lr, downward_lr)


def rescale_power_c(power_c: float, flat_lr: float, t_end: int, power: float,
                    ref_t_end: int = REF_HORIZON, ref_power: float = 1.2) -> float:
    """PowerCool constant for horizon `t_end` and exponent `power` that keeps the cooldown a fixed
    fraction of the horizon. Returns `power_c` unchanged at (ref_t_end, ref_power). For
    t_end == ref_t_end and power != ref_power this is the reference's LR_POWER recalibration."""
    if t_end == ref_t_end and power == ref_power:
        return power_c
    gap = (flat_lr / power_c) ** (1.0 / ref_power)  # cooldown length at the reference horizon
    if t_end != ref_t_end:
        gap = gap * (t_end / ref_t_end)
    return flat_lr / (gap ** power)


def muon_mu_at_step(step: int, train_steps: int, mu_min: float = 0.85, mu_max: float = 0.95,
                    warmup_steps: int = 300, cooldown_steps: int = 200,
                    cooldown_end: float = 0.85) -> float:
    """Muon momentum: mu_min -> mu_max over the first `warmup_steps`, then mu_max -> cooldown_end
    over the last `cooldown_steps` before `train_steps`."""
    cd_start = train_steps - cooldown_steps
    if step < warmup_steps:
        frac = step / max(warmup_steps, 1)
        return mu_min + frac * (mu_max - mu_min)
    elif step > cd_start:
        frac = (step - cd_start) / max(cooldown_steps, 1)
        return mu_max - frac * (mu_max - cooldown_end)
    else:
        return mu_max


########################################
#               Config                 #
########################################

@dataclass
class Track3Config:
    """Record #46 hyperparameters. Defaults reproduce the record at horizon 2900. Use
    `Track3Config.record46(horizon)` to rescale every horizon-tied step count; passing `horizon`
    directly rescales only the PowerCool constants and leaves the step-count fields as given."""
    horizon: int = REF_HORIZON           # schedule endpoint t_end: LR reaches 0, mu cooldown ends here
    # Muon core
    muon_lr: float = 0.0375
    aspect_scale: bool = True            # update *= sqrt(max(1, rows/cols))
    # SOAP-Muon (all hidden matrices)
    soap: bool = True
    soap_beta2: float = 0.90             # Gram EMA and eigenbasis second moment
    soap_precondition_frequency: int = 1
    soap_denom_power: float = 0.50
    trust_gate: bool = True              # attn.proj only; other attention matrices blend with gate 1
    trust_min_agree: float = 0.20
    trust_min_grad_align: float = 0.0
    trust_power: float = 1.0
    trust_floor: float = 0.45            # gate clamped to [floor, cap] early on
    trust_cap: float = 0.85
    trust_floor_end: int = 1375          # floor fades linearly to 0 over [end, fade_end]
    trust_floor_fade_end: int = 1625     # cap is lifted to 1 at fade_end
    # norm control on the orthogonalized update
    uw_floor: float = 0.3825             # update/weight floor; 0 disables any floor
    row_floor: bool = True               # per-output-row floor (RowFloor); False = scalar floor
    row_floor_rho: float = 1.0
    radial_brake: bool = True
    radial_outward_scale: float = 0.5
    radial_inward_scale: float = 1.0
    radius_pin: bool = True              # rescale p to ||p|| + first-order radial change
    cwd: float = 0.025                   # cautious weight decay coefficient; 0 disables
    cwd_post: bool = True                # apply CWD after the radius pin
    # LR schedule
    lr_schedule: str = "powercool"       # "powercool" | "flat"
    lr_power: float = 1.2
    power_c_ref_horizon: int = REF_HORIZON
    power_c_ref_power: float = 1.2
    muon_power_c: float = MUON_POWER_C
    embed_power_c: float = ADAM_EMBED_POWER_C
    head_power_c: float = ADAM_PROJ_POWER_C
    aux_power_c: float = ADAM_OTHER_POWER_C
    # Muon momentum schedule
    mu: float = 0.95                     # mu_max; the constant value when mu_schedule is off
    mu_schedule: bool = True
    mu_min: float = 0.85
    mu_warmup_steps: int = 300
    mu_cooldown_steps: int = 200
    mu_cooldown_end: float = 0.85
    # EMA-Nesterov wrapper (all parameters of the stage)
    ema_nesterov: bool = True
    lookahead: float = 0.3               # s_t = lookahead * lr_embed(t-1) / embed_lr
    lookahead_ema: float = 0.99          # EMA of the per-step displacement
    lookahead_start: int = 300           # active when t + 1 > start (prefill)
    lookahead_end: int = 1950            # ... and t < end (= train_steps - 950 in #46)
    lookahead_scheduled: bool = True
    # Tail-EMA readout (every parameter except the token embedding)
    tail_ema: bool = True
    tail_ema_tau: float = 150.0
    tail_ema_lambda: float = 0.6
    tail_ema_start: int = 2400           # updated after step t when start <= t + 1 < end
    tail_ema_end: int = 2900
    # aux Adam: torch AdamW (bias-corrected) for embedding and LM head ...
    embed_lr: float = 0.3
    head_lr: float = 1 / 320
    adamw_betas: tuple = (0.8, 0.99)
    adamw_eps: float = 1e-10
    adamw_weight_decay: float = 0.0
    adamw_fused: bool | None = True      # the reference uses fused=True
    # ... and bias-correction-free Adam for gains and biases
    aux_lr: float = 0.01
    aux_beta1: float = 0.8
    aux_beta2_split: bool = True         # False: every 1-D group uses gains_beta2 (pre-#44)
    gains_beta2: float = 0.99
    bias_beta2: float = 0.997
    attn_proj_bias_beta2: float = 0.9965
    aux_eps: float = 1e-10

    def __post_init__(self):
        if self.lr_schedule not in ("powercool", "flat"):
            raise ValueError(f"lr_schedule must be 'powercool' or 'flat', got {self.lr_schedule!r}")
        if self.soap_precondition_frequency < 1:
            raise ValueError("soap_precondition_frequency must be >= 1")
        if self.tail_ema and self.tail_ema_tau <= 0:
            raise ValueError("tail_ema_tau must be > 0 when tail_ema is on")
        self.adamw_betas = tuple(self.adamw_betas)

    @classmethod
    def record46(cls, horizon: int = REF_HORIZON, **overrides) -> "Track3Config":
        """Record #46 with every horizon-tied step count scaled by r = horizon / 2900.

        Scaled: PowerCool cooldown lengths (via power_c), the mu cooldown length, the EMA-Nesterov end
        (horizon - 950 r), the trust-floor window (1375 r, 1625 r), the Tail-EMA window
        (horizon - 500 r, horizon) and tau (150 r). Kept in absolute steps: the mu warmup (300) and
        the EMA-Nesterov prefill (300). horizon=2900 returns exactly the record's constants.
        """
        if horizon == REF_HORIZON:
            return cls(**overrides)
        r = horizon / REF_HORIZON
        kw = dict(
            horizon=horizon,
            trust_floor_end=int(round(1375 * r)),
            trust_floor_fade_end=int(round(1625 * r)),
            mu_cooldown_steps=int(round(200 * r)),
            lookahead_end=horizon - int(round(950 * r)),
            tail_ema_start=horizon - int(round(500 * r)),
            tail_ema_end=horizon,
            tail_ema_tau=150.0 * r,
        )
        kw.update(overrides)
        return cls(**kw)


########################################
#             Optimizer                #
########################################

def classify_param(name: str, p: Tensor) -> str:
    """Role of a parameter by name, following record #46's grouping. Names may carry any prefix
    ("blocks.3.attn.q.weight", "block.attn.q.weight", "attn.q.weight")."""
    n = "." + name
    if n.endswith(".embed.weight"):
        return "embed"
    if p.ndim == 2:
        if n.endswith(HIDDEN_SUFFIXES):
            return "hidden"
        if n.endswith(".proj.weight"):
            return "head"
        raise ValueError(f"{name}: 2-D parameter with no known role; pass roles={{{name!r}: ...}}")
    if p.ndim < 2:
        if n.endswith(".gains"):
            return "gains"
        if n.endswith(".attn.proj.bias"):
            return "attn_proj_bias"
        return "aux"
    raise ValueError(f"{name}: {p.ndim}-D parameters are not supported")


class Track3Optimizer:
    """Record #46 optimizer stack over one stage's parameters (no collectives, deterministic).

    Roles (see classify_param): "hidden" -> Muon (+ SOAP on the six block matrices), "embed" and
    "head" -> torch AdamW, "gains"/"attn_proj_bias"/"aux" -> bias-correction-free Adam. Every role
    is wrapped by EMA-Nesterov; all but "embed" feed the Tail-EMA readout.

    The parameters hold the master weights x_t. `lookahead_weights()` returns the forward point
    y_t = x_t + s_t b_t without touching them; `step()` moves them to y_t and takes the inner step
    from there (record #46 semantics), so gradients passed to `step()` must be taken at y_t.
    """

    def __init__(self, named_params, config: Track3Config | None = None,
                 roles: Mapping[str, str] | None = None):
        self.cfg = cfg = config if config is not None else Track3Config()
        roles = dict(roles or {})
        self.names: list[str] = []
        self.params: dict[str, Tensor] = {}
        self.role: dict[str, str] = {}
        for name, p in named_params:
            if name in self.params:
                raise ValueError(f"duplicate parameter name {name!r}")
            role = roles.pop(name, None) or classify_param(name, p)
            if role not in ROLES:
                raise ValueError(f"{name}: unknown role {role!r}")
            if role in ("embed", "head", "hidden") and p.ndim != 2:
                raise ValueError(f"{name}: role {role!r} needs a 2-D parameter, got {tuple(p.shape)}")
            self.names.append(name)
            self.params[name] = p
            self.role[name] = role
        if roles:
            raise ValueError(f"roles given for unknown parameters: {sorted(roles)}")
        if not self.names:
            raise ValueError("no parameters")

        n_dot = {name: "." + name for name in self.names}
        self.soap_on = {n: self.role[n] == "hidden" and cfg.soap and n_dot[n].endswith(HIDDEN_SUFFIXES)
                        for n in self.names}
        self.is_attn = {n: n_dot[n].endswith(ATTN_SUFFIXES) for n in self.names}
        self.is_attn_proj = {n: n_dot[n].endswith(".attn.proj.weight") for n in self.names}

        # PowerCool constants at this horizon (exactly the record's at 2900 and power 1.2)
        def c(power_c, flat):
            return rescale_power_c(power_c, flat, cfg.horizon, cfg.lr_power,
                                   cfg.power_c_ref_horizon, cfg.power_c_ref_power)
        self.power_c = dict(muon=c(cfg.muon_power_c, cfg.muon_lr), embed=c(cfg.embed_power_c, cfg.embed_lr),
                            head=c(cfg.head_power_c, cfg.head_lr), aux=c(cfg.aux_power_c, cfg.aux_lr))
        self.flat_lr = dict(muon=cfg.muon_lr, embed=cfg.embed_lr, head=cfg.head_lr, aux=cfg.aux_lr)

        # torch AdamW for the embedding and LM head (only the groups this stage holds)
        self._adamw_names: list[list[str]] = []
        adamw_groups = []
        for role in ("embed", "head"):
            names = [n for n in self.names if self.role[n] == role]
            if names:
                adamw_groups.append(dict(params=[self.params[n] for n in names], lr=self.flat_lr[role], role=role))
                self._adamw_names.append(names)
        self._adamw = (torch.optim.AdamW(adamw_groups, betas=cfg.adamw_betas, eps=cfg.adamw_eps,
                                         weight_decay=cfg.adamw_weight_decay, fused=cfg.adamw_fused)
                       if adamw_groups else None)

        self.state: dict[str, dict] = {n: {} for n in self.names}  # Muon / aux-Adam state per name
        self.t = 0
        # EMA-Nesterov buffers in the parameter dtype, as in the reference
        self._prev: dict[str, Tensor] = {}
        self._buf: dict[str, Tensor] = {}
        if cfg.ema_nesterov:
            with torch.no_grad():
                for n in self.names:
                    self._prev[n] = self.params[n].detach().clone()
                    self._buf[n] = torch.zeros_like(self.params[n])
        self._tail: dict[str, Tensor | None] | None = None

    # ------------------------------------------------------------------ schedules
    def lr(self, group: str, t: int | None = None) -> float:
        """LR of group "muon" | "embed" | "head" | "aux" at step t."""
        t = self.t if t is None else t
        if self.cfg.lr_schedule == "flat":
            return self.flat_lr[group]
        return powercool_lr(t, self.flat_lr[group], self.power_c[group], self.cfg.horizon, self.cfg.lr_power)

    def mu(self, t: int | None = None) -> float:
        t = self.t if t is None else t
        cfg = self.cfg
        if not cfg.mu_schedule:
            return cfg.mu
        return muon_mu_at_step(t, cfg.horizon, cfg.mu_min, cfg.mu, cfg.mu_warmup_steps,
                               cfg.mu_cooldown_steps, cfg.mu_cooldown_end)

    def lookahead_active(self, t: int | None = None) -> bool:
        t = self.t if t is None else t
        cfg = self.cfg
        return cfg.ema_nesterov and t + 1 > cfg.lookahead_start and t < cfg.lookahead_end

    def lookahead_scale(self, t: int | None = None) -> float:
        """s_t. In the reference the scale reads the embedding group's LR, which set_hparams last
        wrote at step t - 1 (the LR at construction, i.e. ratio 1, at t = 0). Every stage uses the
        embedding schedule, whether or not it holds the embedding."""
        t = self.t if t is None else t
        if not self.lookahead_active(t):
            return 0.0
        cfg = self.cfg
        if not cfg.lookahead_scheduled:
            return cfg.lookahead
        ratio = 1.0 if t == 0 else self.lr("embed", t - 1) / cfg.embed_lr
        return cfg.lookahead * ratio

    # ------------------------------------------------------------------ weights
    def master_weights(self) -> dict[str, Tensor]:
        """x_t: detached views of the parameters (they change in place at every step())."""
        return {n: self.params[n].detach() for n in self.names}

    @torch.no_grad()
    def lookahead_weights(self, scale: float | None = None) -> dict[str, Tensor]:
        """Forward weights y_t = x_t + s_t * b_t as new tensors (x_t itself, copied, when the
        lookahead is inactive). `scale` overrides s_t; pass the same value to step()."""
        if scale is not None and not self.cfg.ema_nesterov:
            raise ValueError("a lookahead scale was given but ema_nesterov is off")
        if scale is None and not self.lookahead_active():
            return {n: self.params[n].detach().clone() for n in self.names}
        s = self.lookahead_scale() if scale is None else scale
        return {n: self.params[n].detach().add(self._buf[n], alpha=s) for n in self.names}

    def lookahead_direction(self) -> dict[str, Tensor]:
        """b_t: the EMA (lookahead_ema) of the per-step displacement x_{t+1} - x_t."""
        return dict(self._buf)

    @torch.no_grad()
    def readout_weights(self) -> dict[str, Tensor]:
        """Validation weights: (1 - lam) x + lam EMA(x) for every tracked tensor once the Tail-EMA
        has started, otherwise x_t (copied). The token embedding is never blended."""
        if self._tail is None:
            return {n: self.params[n].detach().clone() for n in self.names}
        lam = self.cfg.tail_ema_lambda
        out = {}
        for n in self.names:
            p, ema = self.params[n], self._tail[n]
            out[n] = p.detach().clone() if ema is None else ((1.0 - lam) * p.float() + lam * ema).to(p.dtype)
        return out

    def ema_weights(self) -> dict[str, Tensor | None] | None:
        """The raw Tail-EMA buffers (fp32; None for the embedding), or None before the window."""
        return None if self._tail is None else dict(self._tail)

    # ------------------------------------------------------------------ step
    def _collect_grads(self, grads) -> dict[str, Tensor]:
        if grads is None:
            out = {n: self.params[n].grad for n in self.names}
        elif isinstance(grads, Mapping):
            out = {n: grads.get(n) for n in self.names}
        elif isinstance(grads, Sequence):
            if len(grads) != len(self.names):
                raise ValueError(f"expected {len(self.names)} gradients, got {len(grads)}")
            out = dict(zip(self.names, grads))
        else:
            raise TypeError("grads must be None, a mapping name -> tensor, or a sequence in parameter order")
        for n, g in out.items():
            p = self.params[n]
            if g is None:
                raise ValueError(f"missing gradient for {n}")
            if g.shape != p.shape:
                raise ValueError(f"gradient shape {tuple(g.shape)} != parameter shape {tuple(p.shape)} for {n}")
            out[n] = g.to(p.dtype)
        return out

    @torch.no_grad()
    def step(self, grads=None, lookahead_scale: float | None = None) -> None:
        """One training step at t = self.t. `grads`: mapping name -> tensor, a sequence in parameter
        order, or None to read p.grad. They must be gradients at lookahead_weights()."""
        cfg, t = self.cfg, self.t
        g = self._collect_grads(grads)
        if lookahead_scale is not None and not cfg.ema_nesterov:
            raise ValueError("a lookahead scale was given but ema_nesterov is off")

        # EMA-Nesterov: move x_t to the forward point y_t (the reference's nesterov_step)
        if lookahead_scale is not None or self.lookahead_active(t):
            s = self.lookahead_scale(t) if lookahead_scale is None else lookahead_scale
            for n in self.names:
                self.params[n].add_(self._buf[n], alpha=s)

        # inner optimizers at step t (the reference's set_hparams(t) + opt.step())
        lr_muon, mu = self.lr("muon", t), self.mu(t)
        lr_aux = self.lr("aux", t)
        for n in self.names:
            role = self.role[n]
            if role == "hidden":
                self._muon_param_step(n, g[n], lr_muon, mu, t)
            elif role in ("gains", "attn_proj_bias", "aux"):
                beta2 = cfg.gains_beta2
                if cfg.aux_beta2_split and role == "aux":
                    beta2 = cfg.bias_beta2
                elif cfg.aux_beta2_split and role == "attn_proj_bias":
                    beta2 = cfg.attn_proj_bias_beta2
                self._aux_adam_param_step(n, g[n], lr_aux, cfg.aux_beta1, beta2, cfg.aux_eps)
        if self._adamw is not None:
            saved = {}
            for group, names in zip(self._adamw.param_groups, self._adamw_names):
                group["lr"] = self.lr(group["role"], t)
                for n in names:
                    p = self.params[n]
                    saved[n] = p.grad
                    p.grad = g[n]
            self._adamw.step()
            for n, old in saved.items():
                self.params[n].grad = old

        # EMA-Nesterov: b <- lerp(b, x_{t+1} - x_t, 1 - ema); remember x_{t+1}
        if cfg.ema_nesterov:
            for n in self.names:
                p = self.params[n]
                look = p.add(self._prev[n], alpha=-1)
                self._buf[n].lerp_(look, 1 - cfg.lookahead_ema)
                self._prev[n].copy_(p)

        # Tail-EMA: initialised from x_{t+1} when t + 1 == start, then ema += (x - ema) / tau
        if cfg.tail_ema and cfg.tail_ema_start <= t + 1 < cfg.tail_ema_end:
            if self._tail is None:
                self._tail = {n: (None if self.role[n] == "embed" else self.params[n].detach().float().clone())
                              for n in self.names}
            else:
                for n in self.names:
                    ema = self._tail[n]
                    if ema is not None:
                        ema.add_(self.params[n].detach().float() - ema, alpha=1.0 / cfg.tail_ema_tau)
        self.t = t + 1

    def _muon_param_step(self, n: str, grad: Tensor, lr: float, mu: float, t: int) -> None:
        cfg, p, state = self.cfg, self.params[n], self.state[n]
        use_soap = self.soap_on[n]
        if len(state) == 0:
            state["momentum"] = torch.zeros_like(p)
            if use_soap:
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                state["row_gg"] = torch.zeros(p.size(0), p.size(0), dtype=torch.float32, device=p.device)
                state["col_gg"] = torch.zeros(p.size(1), p.size(1), dtype=torch.float32, device=p.device)
                state["q_row"] = None
                state["q_col"] = None
                state["soap_step"] = 0
        state["momentum"].lerp_(grad, 1 - mu)
        momentum_update = grad.lerp(state["momentum"], mu)
        if use_soap:
            if self.is_attn[n]:
                soap_update = soap_precondition_momentum(momentum_update, state, cfg.soap_beta2, cfg.soap_denom_power)
                if self.is_attn_proj[n] and cfg.trust_gate:
                    gate = bounded_trust_gate(
                        trust_gate(momentum_update, soap_update, grad, cfg.trust_min_agree,
                                   cfg.trust_min_grad_align, cfg.trust_power),
                        t, cfg.trust_floor, cfg.trust_cap, cfg.trust_floor_end, cfg.trust_floor_fade_end)
                else:
                    gate = torch.ones((), dtype=torch.float32, device=p.device)
                momentum_update = norm_preserving_blend(momentum_update, soap_update, gate)
            else:
                momentum_update = soap_precondition_momentum(momentum_update, state, cfg.soap_beta2, cfg.soap_denom_power)
        update = muon_update(momentum_update, cfg.aspect_scale)
        if cfg.radial_brake:
            update = scale_radial_update(update, p, cfg.radial_outward_scale, cfg.radial_inward_scale)
        if cfg.uw_floor > 0.0:
            if cfg.row_floor:
                # RowFloor: lift every output row with ||u_i|| < uw_floor * ||p_i|| to that target
                r_row = p.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                s_row = update.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
                f_row = torch.clamp(cfg.uw_floor * r_row / s_row, min=1.0).pow(cfg.row_floor_rho)
                update = (update.float() * f_row).to(update.dtype)
            else:
                # scalar u/w floor: lift ||u||_F to uw_floor * ||p||_F
                p_fro = p.float().norm().clamp_min(1e-8)
                u_fro = update.float().norm().clamp_min(1e-8)
                cur_uw = u_fro / p_fro
                scale = torch.where(cur_uw < cfg.uw_floor, cfg.uw_floor * p_fro / u_fro, torch.ones_like(p_fro))
                update = update * scale.to(update.dtype)
        if cfg.radius_pin:
            target_radius = target_radius_after_update(p, update, lr)
        if cfg.cwd > 0.0:
            # cautious mask: coordinates the step p - lr * update already shrinks
            cwd_mask = (update.float() * p.float() > 0).to(p.dtype)
        p.add_(update, alpha=-lr)
        if cfg.cwd > 0.0 and not cfg.cwd_post:
            p.mul_(1.0 - (lr * cfg.cwd) * cwd_mask)
        if cfg.radius_pin:
            rescale_to_radius(p, target_radius)
        if cfg.cwd > 0.0 and cfg.cwd_post:
            p.mul_(1.0 - (lr * cfg.cwd) * cwd_mask)
        if use_soap:
            soap_update_preconditioner(grad, state, cfg.soap_beta2, cfg.soap_precondition_frequency)

    def _aux_adam_param_step(self, n: str, grad: Tensor, lr: float, beta1: float, beta2: float,
                             eps: float) -> None:
        p, state = self.params[n], self.state[n]
        if len(state) == 0:
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        exp_avg.lerp_(grad, 1 - beta1)
        exp_avg_sq.lerp_(grad.float().square(), 1 - beta2)
        adam_dir = exp_avg.float() / (exp_avg_sq.sqrt() + eps)
        p.add_(adam_dir.to(p.dtype), alpha=-lr)

    # ------------------------------------------------------------------ bookkeeping
    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params.values():
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    def state_dict(self) -> dict:
        """Everything needed to resume bit-exactly (tensors are references, not copies)."""
        return {
            "t": self.t,
            "names": list(self.names),
            "config": asdict(self.cfg),
            "state": {n: dict(st) for n, st in self.state.items()},
            "adamw": None if self._adamw is None else self._adamw.state_dict(),
            "prev": dict(self._prev),
            "buf": dict(self._buf),
            "tail": None if self._tail is None else dict(self._tail),
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict) -> None:
        if list(sd["names"]) != self.names:
            raise ValueError("parameter names differ from the saved optimizer")
        cfg_now, cfg_saved = asdict(self.cfg), sd["config"]
        diff = sorted(k for k in cfg_now if k not in cfg_saved or not _field_eq(cfg_now[k], cfg_saved[k]))
        if diff:
            raise ValueError(f"config differs from the saved optimizer in {diff}")

        def clone(v):
            return v.detach().clone() if isinstance(v, Tensor) else v
        self.t = int(sd["t"])
        self.state = {n: {k: clone(v) for k, v in st.items()} for n, st in sd["state"].items()}
        if self._adamw is not None:
            self._adamw.load_state_dict(sd["adamw"])
        for n in self._prev:
            self._prev[n].copy_(sd["prev"][n])
            self._buf[n].copy_(sd["buf"][n])
        self._tail = None if sd["tail"] is None else {n: clone(v) for n, v in sd["tail"].items()}


def _field_eq(a, b) -> bool:
    """Config field equality that treats lists and tuples alike (asdict round trips)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return tuple(a) == tuple(b)
    return a == b
'''
def _load_track3():
    """Execute the embedded source as a registered module (dataclasses resolve annotations there)."""
    import types
    name = "_train_gpt_track3"
    if name not in sys.modules:
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        exec(compile(_TRACK3_SRC, "track3_optim", "exec"), mod.__dict__)
    return sys.modules[name].__dict__


########################################
#        Stage-local training state    #
########################################

def init_stage_params(stage_mod):
    """Baseline init for baseline parameters; codec matrices start as the seeded projection."""
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name == "enc":
            w.copy_(stage_mod.U_out.T)
        elif name == "dec":
            w.copy_(stage_mod.U_in)
        elif name == "proj_A":
            w.copy_(_seeded_orthonormal(MODEL_DIM, R_B[stage_mod.s], _SEED_PROJ + (0 if PROJ_SHARED else stage_mod.s)))
        elif name == "decm_fc":
            w.normal_(std=0.33**0.5 / w.size(-1)**0.5)
        elif name == "decm_proj":
            w.zero_()
        elif name == "sub_embed":
            w.normal_()                  # as the ReparamSSN reference's subspace embedding
        elif name in ("anchor.code_gains", "embed.code_gains"):
            w.fill_(ANCHOR_CODE)
        elif name.endswith("ve_lambda"):
            w.fill_(VALUE_ANCHOR)
        elif name.endswith("x0_lambda"):
            w.zero_()
        elif name.endswith("vres_lambda"):
            w.fill_(VRES)
        elif name == "unet_w":
            w.fill_(UNET)
        elif name == "attnres_w":                        # uniform weights over depth at the start
            w.zero_()
        elif name.endswith(("ve_gate", "xsa_alpha", "canon_a", "canon_c")) or name == "backout":
            w.zero_()                                    # CANON's taps and BACKOUT's scalar start at 0 too
        elif name in ("ng_out", "ng_in", "ng_dyn"):
            w.zero_()
        elif name == "probe_E":                          # PRED_PASS: uniform guesses at first (their gates start at 0 too)
            w.zero_()
        elif name == "probe_P":
            w.normal_(std=w.size(-1) ** -0.5)            # unit-variance coordinates of the normalized state
        elif name in ("anchor.E", "embed.E", "ve.E") or name.startswith(("anchor.E", "embed.E")):   # E[ids] @ P has |E[ids]| (P: orthonormal rows) -> per-coordinate RMS |E|/sqrt(d)
            if ANCHOR_INIT_RMS > 0:
                w.normal_(std=ANCHOR_INIT_RMS * (MODEL_DIM / w.size(-1)) ** 0.5)
            else:
                w.zero_()
        elif ATTN_INIT == "uniform" and ".attn." in name and name.endswith("weight"):
            w.uniform_(-1.0, 1.0).mul_(3**0.5 * 0.5 / w.size(-1)**0.5)       # std 0.5 / sqrt(fan_in), attn.proj included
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

def _is_muon(name, p):
    if name.endswith("ve_gate"):                         # a small gate matrix: Adam
        return False
    return p.ndim >= 2 and (name.startswith("blocks.") or name in ("enc", "dec", "proj_A", "decm_fc", "decm_proj"))

def lr_eta(progress, cooldown=None):
    """Baseline schedule: stable, then linear decay to 0 over the last COOLDOWN fraction. LR_FLOOR / LR_POWER: the decay
    ends at the floor and follows (remaining fraction) ** LR_POWER."""
    cooldown = COOLDOWN if cooldown is None else cooldown
    progress = min(max(progress, 0.0), 1.0)
    if progress < 1 - cooldown:
        return 1.0
    return LR_FLOOR + (1 - LR_FLOOR) * ((1 - progress) / cooldown) ** LR_POWER

class Inner:
    """One trainable copy of a stage's weights (REPLICAS copies when using replicas)."""
    def __init__(self, params: dict, window_chunks: int, stage: int = 0):
        self.params = params                      # name -> leaf tensor (fp32 or bf16 embed)
        self.window = window_chunks               # chunks per optimizer update
        self.stage = stage                        # pipeline stage (per-stage EF coefficient)
        # lr x (window / data step)^LR_BATCH_EXP for any window: below 1 for windows shorter than a step, above 1 for
        # PipeTempo's long early-stage windows (its gamma_s = gamma * sqrt(m_s); stage 0 at M=2: x sqrt(3.5))
        self.lr_mult = (window_chunks / CHUNKS) ** LR_BATCH_EXP * LR_STAGE[stage]
        named = list(params.items())
        self.t3 = None
        self.look_buf = self.look_prev = None             # EMA_LOOK: EMA of the per-update displacement, weights after the last update
        self.look_s = 0.0                                 # ... and the scale of the current forward point
        if EMA_LOOK > 0:
            self.look_buf = {n: torch.zeros_like(p) for n, p in named}
            self.look_prev = {n: p.detach().clone() for n, p in named}
        if OPT == "track3":
            assert window_chunks * REPLICAS == CHUNKS, "track3: one update per data step (per replica)"
            T3 = _load_track3()
            horizon = T3_HORIZON or int(round(TRAIN_STEPS / 0.928))
            table = "anchor.E" if "anchor.E" in params else "embed.E" if "embed.E" in params else None
            over = {} if "embed.weight" in params or "sub_embed" in params or table is None else {"embed_lr": ANCHOR_LR_T3}
            cfg = T3["Track3Config"].record46(horizon=horizon, **over)
            roles = {n: "hidden" for n in params if n in ("enc", "dec", "proj_A", "decm_fc", "decm_proj")}   # Muon without SOAP
            if table is not None:
                roles[table] = "embed"
            if "sub_embed" in params:
                roles["sub_embed"] = "embed"
            self.t3 = T3["Track3Optimizer"](named, cfg, roles=roles)
            self.opts = []
            self.acc = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named}
            self.acc_chunks = 0
            self.tau_sum = 0
            self.updates = 0
            self.epoch = 0
            self.prev_update = {n: torch.zeros_like(p) for n, p in named} if _EF_ON else None   # EF after Track-3's step
            self.last_delta = {n: torch.zeros_like(p) for n, p in named} if any(LOOKAHEAD) else None
            return
        adam = []
        for n, p in named:
            if n == "embed.weight":
                adam.append(dict(params=[p], lr=EMBED_LR, betas=ADAM_B_TOK))
            elif n == "proj.weight":
                adam.append(dict(params=[p], lr=HEAD_LR, betas=ADAM_B_TOK))
            elif n in ("anchor.E", "embed.E", "ve.E") or n.startswith(("anchor.E", "embed.E")):
                adam.append(dict(params=[p], lr=ANCHOR_LR, betas=ADAM_B_TOK))
            elif n == "sub_embed":
                adam.append(dict(params=[p], lr=EMBED_LR, betas=ADAM_B_TOK))
            elif n in ("ng_out", "ng_in"):
                adam.append(dict(params=[p], lr=NG_LR))
            elif n == "ng_dyn":
                adam.append(dict(params=[p], lr=NG_DYN_LR))
            elif n == "attnres_w":
                adam.append(dict(params=[p], lr=SCALAR_LR, betas=ADAM_B_SCAL))
            elif n in ("probe_E", "probe_P"):
                adam.append(dict(params=[p], lr=PRED_LR, betas=ADAM_B_TOK))
            elif n.endswith("ve_gate"):
                adam.append(dict(params=[p], lr=GATE_LR, betas=ADAM_B_SCAL))
        scal = [p for n, p in named if p.ndim < 2 and n not in ("ng_out", "ng_in")]
        if scal:
            adam.append(dict(params=scal, lr=SCALAR_LR, betas=ADAM_B_SCAL))
        muon = [p for n, p in named if _is_muon(n, p)]
        codec = [p for n, p in named if n in ("enc", "dec", "proj_A")]
        self.opts = [AdamW(adam, betas=(0.8, 0.95), eps=1e-10, weight_decay=ADAM_WD, fused=True)]
        if muon:
            codec_ids = {id(p) for p in codec}
            groups = [g for g in ([p for p in muon if id(p) not in codec_ids], codec) if g]
            nm = NORMUON_STAGES[stage] if NORMUON_STAGES != (-1.0,) else NORMUON
            split = {id(p): p.size(-2) // HEAD_DIM for n, p in named
                     if MUON_SPLIT and n.endswith((".attn.q.weight", ".attn.k.weight", ".attn.v.weight"))}
            self.opts.append(Muon(groups[0], lr=MUON_LR, weight_decay=MUON_WD, mu=MUON_MU, normuon=nm, split=split))
            if len(groups) > 1:
                self.opts[-1].add_param_group(dict(params=groups[1], lr=MUON_LR * CODEC_LR_MULT,
                                                   weight_decay=MUON_WD, mu=MUON_MU, normuon=nm))
        seen = [p for o in self.opts for g in o.param_groups for p in g["params"]]
        assert len(seen) == len(set(seen)) and set(seen) == set(params.values()), "every param in one optimizer"
        for o in self.opts:
            for g in o.param_groups:
                g["initial_lr"] = g["lr"]
        self.acc = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in named}
        self.acc_chunks = 0
        self.tau_sum = 0                          # sum over accumulated chunks of their staleness tau (updates)
        self.updates = 0
        self.epoch = 0                            # bumps whenever params change (update or sync)
        self.prev_update = {n: torch.zeros_like(p) for n, p in named} if _EF_ON else None
        self.last_delta = {n: torch.zeros_like(p) for n, p in named} if any(LOOKAHEAD) else None
        self.zc = [0.0, 0.0, 0]                   # ZCLIP: EMA mean and variance of the update's gradient norm, updates seen
        self.names = list(params)                 # FAST_UPDATE: one fixed order for the multi-tensor calls
        self.before_buf = None

    @torch.no_grad()
    def _zclip(self):
        """ZCLIP. g = norm of this update's accumulated gradient (all of the stage's parameters). After ZCLIP_WARM updates,
        a z-score (g - m) / sqrt(v) above ZCLIP scales the gradient by c / g, c = m + ZCLIP sqrt(v). Then, with the clipped
        norm g': v <- a v + (1 - a)(g' - m)^2, m <- a m + (1 - a) g' (a = ZCLIP_ALPHA; the first update sets m = g)."""
        accs = [a for n, a in self.acc.items() if not n.startswith("probe_")]   # PRED_PASS: the probe's own loss stays out
        g = math.sqrt(sum(float(a.float().square().sum()) for a in accs))
        m, v, k = self.zc
        if k >= ZCLIP_WARM and v > 0 and (g - m) > ZCLIP * math.sqrt(v):
            c = m + ZCLIP * math.sqrt(v)
            for a in accs:
                a.mul_(c / g)
            g = c
        if k == 0:
            m, v = g, 0.0
        else:
            v = ZCLIP_ALPHA * v + (1 - ZCLIP_ALPHA) * (g - m) ** 2
            m = ZCLIP_ALPHA * m + (1 - ZCLIP_ALPHA) * g
        self.zc = [m, v, k + 1]

    @torch.no_grad()
    def _hyperball_project(self):
        """MUON_HYPERBALL: every Muon matrix with a non-zero radius back onto its sphere, after error feedback."""
        for o in self.opts:
            if isinstance(o, Muon):
                for gr in o.param_groups:
                    for p in gr["params"]:
                        R = o.state[p].get("R", 0.0) if p in o.state else 0.0
                        if R > 0:
                            p.mul_((R / p.float().norm().clamp_min(1e-30)).to(p.dtype))

    def _ef_coef(self):
        """EF coefficient c of this update: the stage's constant from EF_STAGES if given, else EF * mean tau (EF_DELAY:
        the gradients were taken tau updates before the weights they now move; 0 on a stage with no staleness), else EF."""
        if EF_STAGES != (-1.0,):
            return EF_STAGES[self.stage]
        return EF * self.tau_sum / max(self.acc_chunks, 1) if EF_DELAY else EF

    def _apply_ef(self, n, p, u, ef):
        if self.prev_update is not None and (EF_ADAM or _is_muon(n, p)):   # x <- x - (1+c) u + c u_prev
            if ef:
                p.add_(u - self.prev_update[n], alpha=-ef)
            self.prev_update[n].copy_(u)

    @torch.no_grad()
    def update(self, progress: float, step_float: float):
        if self.t3 is not None:                   # Track-3 keeps its own schedules (step counter t); EF acts after its step
            need = self.last_delta is not None or self.prev_update is not None
            before = {n: p.detach().clone() for n, p in self.params.items()} if need else None
            ef = self._ef_coef()
            if EF_RAMP > 0:
                ef *= min(1.0, step_float / EF_RAMP)
            self._spel_tangent()
            self.t3.step(self.acc)
            for n, p in self.params.items():
                self.acc[n].zero_()
                if before is not None:
                    self._apply_ef(n, p, before[n] - p.detach(), ef)
                    if self.last_delta is not None:
                        self.last_delta[n].copy_(p.detach() - before[n])
            self._spel_retract()
            self.acc_chunks = 0
            self.tau_sum = 0
            self.updates += 1
            self.epoch += 1
            return
        warm = self.lr_mult * (min(1.0, step_float / LR_WARMUP) if LR_WARMUP > 0 else 1.0)
        eta = lr_eta(progress) * warm
        eta_adam = lr_eta(progress, COOLDOWN_ADAM) * warm if COOLDOWN_ADAM >= 0 else eta
        mu_top = MUON_MU_STAGES[self.stage] if MUON_MU_STAGES != (-1.0,) else MUON_MU
        mu = MUON_MU0 + (mu_top - MUON_MU0) * min(step_float / max(MUON_MU_WARM, 1), 1.0)
        if MUON_MU_COOL > 0:                              # ... and back down over the last MUON_MU_COOL steps
            mu = min(mu, MUON_MU0 + (mu_top - MUON_MU0) * min((1 - progress) * TRAIN_STEPS / MUON_MU_COOL, 1.0))
        for o in self.opts:
            for g in o.param_groups:
                g["lr"] = g["initial_lr"] * (eta if "mu" in g else eta_adam)
                if "mu" in g:
                    g["mu"] = mu
        if self.look_buf is not None and self.look_s > 0:  # the weights move to the point their gradients were taken at
            if FAST_UPDATE:
                torch._foreach_add_([self.params[n] for n in self.names], [self.look_buf[n] for n in self.names],
                                    alpha=self.look_s)
            else:
                for n, p in self.params.items():
                    p.add_(self.look_buf[n], alpha=self.look_s)
        before = None
        if _EF_ON or self.last_delta is not None:
            if FAST_UPDATE:
                if self.before_buf is None:
                    self.before_buf = {n: torch.empty_like(self.params[n]) for n in self.names}
                torch._foreach_copy_([self.before_buf[n] for n in self.names], [self.params[n].detach() for n in self.names])
                before = self.before_buf
            else:
                before = {n: p.detach().clone() for n, p in self.params.items()}
        ef = self._ef_coef()
        if EF_RAMP > 0:
            ef *= min(1.0, step_float / EF_RAMP)
        self._spel_tangent()
        if ZCLIP > 0:
            self._zclip()
        for n, p in self.params.items():
            p.grad = self.acc[n].to(p.dtype)
        for o in self.opts:
            o.step()
        if FAST_UPDATE:
            self._post_step_fast(before, ef)
        else:
            for n, p in self.params.items():
                p.grad = None
                self.acc[n].zero_()
                if before is not None:
                    self._apply_ef(n, p, before[n] - p.detach(), ef)   # u: this update's displacement (positive = step taken)
                    if self.last_delta is not None:
                        self.last_delta[n].copy_(p.detach() - before[n])
        if MUON_HYPERBALL:
            self._hyperball_project()
        self._spel_retract()
        if self.look_buf is not None:                     # b <- EMA of x_{t+1} - x_t; the next forward point's scale follows the lr
            if FAST_UPDATE:
                lb, lp = [self.look_buf[n] for n in self.names], [self.look_prev[n] for n in self.names]
                pd = [self.params[n].detach() for n in self.names]
                torch._foreach_lerp_(lb, torch._foreach_sub(pd, lp), 1 - EMA_LOOK_BETA)
                torch._foreach_copy_(lp, pd)
            else:
                for n, p in self.params.items():
                    self.look_buf[n].lerp_(p.detach() - self.look_prev[n], 1 - EMA_LOOK_BETA)
                    self.look_prev[n].copy_(p.detach())
            on = step_float + 1 > EMA_LOOK_START and progress < EMA_LOOK_END
            self.look_s = EMA_LOOK * lr_eta(progress) if on else 0.0
        self.acc_chunks = 0
        self.tau_sum = 0
        self.updates += 1
        self.epoch += 1

    def _post_step_fast(self, before, ef):
        """FAST_UPDATE: the per-parameter loop after the optimizer step (grads off, accumulators zeroed, EF, LOOKAHEAD's
        displacement) as multi-tensor calls, in the same order of operations."""
        names = self.names
        for n in names:
            self.params[n].grad = None
        torch._foreach_zero_([self.acc[n] for n in names])
        if before is None:
            return
        efn = [n for n in names if self.prev_update is not None and (EF_ADAM or _is_muon(n, self.params[n]))]
        if efn:                                   # x <- x - c (u - u_prev), u = before - x; then u_prev <- u (as _apply_ef)
            us = torch._foreach_sub([before[n] for n in efn], [self.params[n].detach() for n in efn])
            if ef:
                torch._foreach_add_([self.params[n] for n in efn], torch._foreach_sub(us, [self.prev_update[n] for n in efn]),
                                    alpha=-ef)
            torch._foreach_copy_([self.prev_update[n] for n in efn], us)
        if self.last_delta is not None:
            pd = [self.params[n].detach() for n in names]
            torch._foreach_copy_([self.last_delta[n] for n in names], torch._foreach_sub(pd, [before[n] for n in names]))

    @torch.no_grad()
    def _spel_tangent(self):
        """PROJ=spel: project the projector's accumulated gradient onto the Stiefel tangent space, G - A sym(A^T G)."""
        if "proj_A" in self.params:
            A, G = self.params["proj_A"].detach().float(), self.acc["proj_A"]
            S = A.T @ G
            G.sub_(A @ (S + S.T) / 2)

    @torch.no_grad()
    def _spel_retract(self):
        """PROJ=spel: retract the projector onto the manifold (orthonormal columns) after the update."""
        if "proj_A" in self.params:
            p = self.params["proj_A"]
            p.copy_(_polar(p.detach()))


class StageTrainer:
    """Versioned weights (stashing), gradient accumulation, updates, replicas, EMA readout."""
    def __init__(self, stage_mod, stage_index, warm):
        self.m = stage_mod
        self.s = stage_index
        self.warm = warm
        self.lookahead = LOOKAHEAD[stage_index] if LOOKAHEAD else 0.0
        self.master = dict(stage_mod.named_parameters())
        self.K = REPLICAS
        assert CHUNKS % self.K == 0, "CHUNKS must be divisible by REPLICAS"
        per_rep = CHUNKS // self.K
        assert CADENCE in ("uniform", "pipetempo", "lastfine"), "CADENCE: uniform | pipetempo | lastfine"
        assert not (CADENCE != "uniform" and self.K > 1), "pipetempo and lastfine cadences with replicas are not supported"
        assert not (OPT == "track3" and CADENCE != "uniform"), "track3: uniform cadence (replicas each keep their own Track-3 state)"
        assert not (UPDATE_WINDOWS and (self.K > 1 or OPT == "track3")), "UPDATE_WINDOWS: one replica, not track3"
        if UPDATE_WINDOWS:
            window = UPDATE_WINDOWS[stage_index]
        elif CADENCE == "pipetempo":
            window = max(1, NUM_STAGES - 1 - stage_index)
        elif CADENCE == "lastfine" and stage_index == NUM_STAGES - 1:
            window = 1
        else:
            assert per_rep % UPDATES_PER_STEP == 0, "chunks per replica must divide into updates"
            window = per_rep // UPDATES_PER_STEP
        if self.K == 1 and not OUTER_EVERY:
            self.inner = [Inner(self.master, window, stage_index)]
        else:                                             # replicas, or OUTER_EVERY's trained copy next to the slow master
            self.inner = [Inner({n: nn.Parameter(p.detach().clone()) for n, p in self.master.items()}, window, stage_index)
                          for _ in range(self.K)]
            self.outer_mom = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in self.master.items()}
        self.next_outer = OUTER_EVERY                     # OUTER_EVERY: the data step at or after which the next outer step falls
        self.versions = [dict() for _ in range(self.K)]   # (epoch, tau) -> weight dict
        self.refs = [dict() for _ in range(self.K)]
        self.used = {}                                    # chunk -> (replica, key)
        self.tau_of = {}                                  # chunk -> staleness tau in updates
        self.tail = None                                  # EMA_TAIL: the Tail-EMA buffers once its window has started
        self.ema = None
        if EMA_READOUT > 0:
            self.ema = {n: p.detach().clone().float() for n, p in self.master.items()}
        self.snaps = {}                                   # step -> readout weights at the end of step-1
        self.steps_done = 0

    def replica_of(self, j):
        return (j % CHUNKS) // (CHUNKS // self.K)

    def _make_version(self, k, key):
        inner = self.inner[k]
        _, tau = key
        W = {}
        base = inner.t3.lookahead_weights() if inner.t3 is not None else None   # EMA-Nesterov point
        if FAST_UPDATE and base is None:
            names = inner.names
            src = [inner.params[n].detach() for n in names]
            if inner.look_buf is not None and inner.look_s > 0:
                ws = torch._foreach_add(src, [inner.look_buf[n].to(t.dtype) for n, t in zip(names, src)], alpha=inner.look_s)
            else:
                ws = [t.clone() for t in src]
            if tau > 0 and self.lookahead > 0 and inner.last_delta is not None:
                torch._foreach_add_(ws, [inner.last_delta[n].to(w.dtype) for n, w in zip(names, ws)],
                                    alpha=self.lookahead * tau)
            return {n: w.requires_grad_(True) for n, w in zip(names, ws)}
        for n, p in inner.params.items():
            w = (base[n] if base is not None else p).detach().clone()
            if inner.look_buf is not None and inner.look_s > 0:   # EMA_LOOK: the forward point x + s b
                w.add_(inner.look_buf[n].to(w.dtype), alpha=inner.look_s)
            if tau > 0 and self.lookahead > 0 and inner.last_delta is not None:
                w.add_(inner.last_delta[n].to(w.dtype), alpha=self.lookahead * tau)
            W[n] = w.requires_grad_(True)
        return W

    def forward_weights(self, j):
        self.m.train_frac = j / (TRAIN_STEPS * CHUNKS)    # chunk j's place in training, for schedules inside the stage (MTP)
        k = self.replica_of(j)
        inner = self.inner[k]
        v = inner.updates
        # chunk j's gradient lands in the update whose window contains j (counting this replica's chunks)
        own = self._own_index(j, k)
        tau = max(0, own // inner.window - v)
        key = (inner.epoch, tau if self.lookahead > 0 else 0)
        if key not in self.versions[k]:
            self.versions[k][key] = self._make_version(k, key)
            self.refs[k][key] = 0
        self.refs[k][key] += 1
        self.used[j] = (k, key)
        self.tau_of[j] = tau                               # staleness of chunk j's gradient, for the EF coefficient
        return self.versions[k][key]

    def _own_index(self, j, k):
        """Index of chunk j among replica k's chunks (0, 1, 2, ... in data order)."""
        per_rep = CHUNKS // self.K
        return (j // CHUNKS) * per_rep + (j % CHUNKS) % per_rep

    @torch.no_grad()
    def after_backward(self, j, total_chunks):
        k, key = self.used.pop(j)
        W = self.versions[k][key]
        inner = self.inner[k]
        if FAST_UPDATE:
            got = [(n, w) for n, w in W.items() if w.grad is not None]
            if got:
                torch._foreach_add_([inner.acc[n] for n, _ in got], [w.grad.float() for _, w in got])
                for _, w in got:
                    w.grad = None
        else:
            for n, w in W.items():
                if w.grad is not None:
                    inner.acc[n].add_(w.grad.float())
                    w.grad = None
        self.refs[k][key] -= 1
        inner.acc_chunks += 1
        inner.tau_sum += self.tau_of.pop(j)
        own = self._own_index(j, k)
        last_own = total_chunks // self.K - 1
        if (own + 1) % inner.window == 0 or own == last_own:
            progress = (j + 1) / total_chunks
            inner.update(progress, (j + 1) / CHUNKS)
            self._gc(k)
            if self.K > 1 and k == self.K - 1 and ((j + 1) // CHUNKS) % SYNC_EVERY == 0 and (j + 1) % CHUNKS == 0:
                self._outer_sync()
            elif OUTER_EVERY and (j + 1) / CHUNKS >= self.next_outer:   # one replica: the first update at or after step H, 2H, ...
                self._outer_sync()
                while self.next_outer <= (j + 1) / CHUNKS:
                    self.next_outer += OUTER_EVERY
            if self.ema is not None and k == self.K - 1 and (j + 1) % CHUNKS == 0:
                self._ema_update()
        if (j + 1) % CHUNKS == 0:                         # this stage finished step (j+1)//CHUNKS - 1
            self.steps_done = (j + 1) // CHUNKS
            if EMA_TAIL > 0 and self.steps_done >= int(EMA_TAIL_START * TRAIN_STEPS):
                self._tail_update()
            if SNAPSHOTS:
                self.snaps[self.steps_done] = {n: w.clone() for n, w in self.readout().items()}
                keep = int(round(CUT_SKEW * self.s)) // CHUNKS + 2      # a rank may run past V by delta_s pairs
                for old in [t for t in self.snaps if t < self.steps_done - keep]:
                    del self.snaps[old]
        return

    @torch.no_grad()
    def snapshot(self, step):
        """Readout weights after all updates of steps < step (the stage may already be past it)."""
        if step is None or step == self.steps_done:
            return self.readout()
        return self.snaps[step]

    def _gc(self, k):
        cur = self.inner[k].epoch
        for key in [key for key, c in self.refs[k].items() if c == 0 and key[0] < cur]:
            del self.versions[k][key]
            del self.refs[k][key]

    @torch.no_grad()
    def _outer_sync(self):
        for n, p in self.master.items():
            avg = torch.stack([inn.params[n].detach().float() for inn in self.inner]).mean(0)
            delta = avg - p.detach().float()
            self.outer_mom[n].mul_(OUTER_MOM).add_(delta)
            step = OUTER_LR * (delta + OUTER_MOM * self.outer_mom[n]) if OUTER_MOM > 0 else OUTER_LR * delta
            p.add_(step.to(p.dtype))
            for inn in self.inner:
                inn.params[n].copy_(p.detach())
                if inn.last_delta is not None:          # displacement history does not survive a sync
                    inn.last_delta[n].zero_()
                if inn.prev_update is not None:
                    inn.prev_update[n].zero_()
                if OUTER_EVERY and inn.look_prev is not None:   # EMA_LOOK: the outer jump is not one of the inner updates
                    inn.look_prev[n].copy_(p.detach())
        for k, inn in enumerate(self.inner):
            inn.epoch += 1
            self._gc(k)

    @torch.no_grad()
    def _tail_update(self):
        """EMA_TAIL: once per data step, on this stage's weights as they stand after the step's last backward."""
        src = self.readout_raw()
        if self.tail is None:
            self.tail = {n: w.detach().float().clone() for n, w in src.items() if n != "embed.weight"}
            return
        if FAST_UPDATE:
            bufs = list(self.tail.values())
            torch._foreach_add_(bufs, torch._foreach_sub([src[n].detach().float() for n in self.tail], bufs),
                                alpha=1.0 / EMA_TAIL_TAU)
            return
        for n, buf in self.tail.items():
            buf.add_(src[n].detach().float() - buf, alpha=1.0 / EMA_TAIL_TAU)

    def _ema_update(self):
        src = self.readout_raw()
        for n, e in self.ema.items():
            e.lerp_(src[n].float(), 1 - EMA_READOUT)

    @torch.no_grad()
    def readout_raw(self):
        if self.K == 1:
            if self.inner[0].t3 is not None:
                return self.inner[0].t3.readout_weights()                    # Tail-EMA readout
            if OUTER_EVERY:                                                  # the trained weights (the master is the slow copy)
                return {n: p.detach() for n, p in self.inner[0].params.items()}
            return {n: p.detach() for n, p in self.master.items()}
        srcs = [inn.t3.readout_weights() if inn.t3 is not None else {n: q.detach() for n, q in inn.params.items()}
                for inn in self.inner]                        # Track-3: each replica's own Tail-EMA readout
        return {n: torch.stack([s[n].float() for s in srcs]).mean(0).to(p.dtype) for n, p in self.master.items()}

    @torch.no_grad()
    def readout(self):
        src = self.readout_raw()
        if self.tail is not None:
            return {n: (((1 - EMA_TAIL) * w.float() + EMA_TAIL * self.tail[n]).to(w.dtype) if n in self.tail else w) for n, w in src.items()}
        if self.ema is None:
            return src
        return {n: self.ema[n].to(src[n].dtype) for n in src}


########################################
#             AsyncPipe                #
########################################

def default_warmup(s):
    return (WARMUP[s] if WARMUP else NUM_STAGES - s + (RECV_AHEAD if s < NUM_STAGES - 1 else 0))

_WARMING = [False]   # WARM_SHAPES: the warm-up pass is running (the hint tables take no tokens)

def warm_shapes(st, mbs, device):
    """WARM_SHAPES: this rank's training forward and backward once per training shape (each PATCH phase, then token
    level), on dummy data and throwaway copies of the weights, plus the compiled Muon update on every Muon shape, so that
    every torch.compile graph exists before the clock starts. Parameters, optimizer state, hint tables, the chunk's
    train_frac and the global RNG states are left exactly as they were."""
    if not WARM_SHAPES:
        return
    rng = torch.get_rng_state()
    crng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    frac0 = st.train_frac
    if HEAD_SET:                                          # every phase start (patch and set phases), then the end
        fracs = sorted({0.0, *(e for e in (list(PATCH_END) if _PATCH_ON else []) + list(HEAD_SET_END) if e < 1.0)}) + [1.0]
    else:
        ends = list(PATCH_END) if _PATCH_ON else []
        fracs = ([0.0] + ends[:-1] if ends else []) + [1.0]   # the start of every patch phase, then token level
    gen = torch.Generator(device=device).manual_seed(0)
    _WARMING[0] = True
    try:
        for frac in fracs:
            st.train_frac = frac
            K = st.patch_k()
            T = SEQ_LEN // K
            W = {n: p.detach().clone().requires_grad_(True) for n, p in st.named_parameters()}
            st.wsrc.current = W
            ids = torch.randint(0, VOCAB_SIZE, (mbs, SEQ_LEN), generator=gen, device=device, dtype=torch.int32)
            kw = {}
            if st.is_last or st.s in NG_UP or (PRED_PASS and st.s == PRED_S):
                kw["targets"] = torch.randint(0, VOCAB_SIZE, (mbs, SEQ_LEN), generator=gen, device=device)
            if not st.is_first and LOCAL_IDS:
                kw["ids"] = ids
            if st.is_first:
                out = st(ids)
            else:
                raw = torch.randn(mbs, T, raw_width(st.s - 1), generator=gen, device=device).to(torch.bfloat16)
                if PRED_PASS and st.is_last:   # valid guess columns: small integers
                    raw[..., R_B[PRED_S]:] = 0
                payload, n = pack_boundary(raw, False, st.s - 1)
                out = st(payload.requires_grad_(True), torch.tensor([float(n)], dtype=torch.float64, device=device), **kw)
            if st.is_last:
                out.backward()
            else:
                g = torch.randn(mbs, T, raw_width(st.s), generator=gen, device=device).to(torch.bfloat16)
                gp, _ = pack_boundary(g, True, st.s)
                torch.autograd.backward(out[0], gp)
            if (XROW_FLEX and XROW_VAL or NG_FUSE) and frac == fracs[-1]:   # validation's forward too (no grad, the whole
                st.wsrc.current = {n: p.detach().clone() for n, p in st.named_parameters()}   # chunk, weights without grad
                with torch.no_grad():                         # as the readout's: its own flex and hint-vector graphs)
                    st(ids) if st.is_first else \
                        st(payload, torch.tensor([float(n)], dtype=torch.float64, device=device), **kw)
            st.wsrc.current = None
            del W, out
        if COMPILE:                                       # the Muon update compiles per matrix shape (and per head split),
            fn = _maybe_compile(_muon_update)             #   under no_grad as in Muon.step (dynamo guards on grad mode: a
            shapes = {tuple(p.shape) for n, p in st.named_parameters() if _is_muon(n, p)}   # graph built with grad on would
            if MUON_SPLIT:                                                                   # compile again at the 1st update)
                shapes |= {(p.size(-2) // HEAD_DIM, HEAD_DIM, p.size(-1)) for n, p in st.named_parameters()
                           if n.endswith((".attn.q.weight", ".attn.k.weight", ".attn.v.weight"))}
            if MUON_BATCH:                                # Muon.step's stacks instead: per optimizer group (Inner: the codec's
                stacks = {}                               #   matrices apart) and update shape, every matrix with a gradient
                for n, p in st.named_parameters():
                    if _is_muon(n, p):
                        h = p.size(-2) // HEAD_DIM if MUON_SPLIT and n.endswith((".attn.q.weight", ".attn.k.weight",
                                                                                  ".attn.v.weight")) else 0
                        key = (n in ("enc", "dec", "proj_A"), (h, p.size(-2) // h, p.size(-1)) if h else tuple(p.shape))
                        stacks[key] = stacks.get(key, 0) + 1
                shapes = {(c * math.prod(s[:-2]), *s[-2:]) for (_, s), c in stacks.items()}
            with torch.no_grad():
                for shape in shapes:
                    fn(torch.zeros(shape, device=device), torch.zeros(shape, device=device), torch.zeros((), device=device))
    finally:
        _WARMING[0] = False
        st.wsrc.current = None
        st.train_frac = frac0
        torch.set_rng_state(rng)
        if crng is not None:
            torch.cuda.set_rng_state(crng, device)

def gc_step(t):
    """GC_EVERY: collect generations 0 and 1 at the start of every GC_EVERY-th data step (automatic collection is off)."""
    if GC_EVERY and t % GC_EVERY == 0:
        gc.collect(1)

def build_ops(s, train_steps):
    """Rank s's op order over the whole run: torch 1F1B continued across steps (no flush), or a
    standalone torch 1F1B per step when SYNC."""
    M = CHUNKS
    C = train_steps * M
    ops = []
    if SYNC:
        w = min(M, NUM_STAGES - s)
        for t in range(train_steps):
            base = t * M
            ops += [("F", base + i) for i in range(w)]
            for c in range(M):
                ops.append(("B", base + c))
                if c + w < M:
                    ops.append(("F", base + c + w))
        return ops
    W = min(default_warmup(s), C)
    ops += [("F", j) for j in range(W)]
    for c in range(C):
        ops.append(("B", c))
        if c + W < C:
            ops.append(("F", c + W))
    return ops

def step_bounds(s, ops, train_steps):
    """bounds[t] = index of rank s's first op of data step t (len(ops) at t = train_steps).
    Async: step t starts at pair B(t*M + delta_s); delta_s = round(CUT_SKEW * s) extra pairs keep
    the pipeline's natural skew across a validation pause. SYNC: step t starts at F(t*M)."""
    M = CHUNKS
    C = train_steps * M
    pos = {op: i for i, op in enumerate(ops)}
    delta = 0 if SYNC else int(round(CUT_SKEW * s))
    bounds = [0]
    for t in range(1, train_steps):
        if SYNC:
            bounds.append(pos[("F", t * M)])
        else:
            c = t * M + delta
            bounds.append(pos[("B", c)] if c < C else len(ops))
    bounds.append(len(ops))
    return bounds

def late_activations(o6, b6, o7, b7, deliver):
    """RECV_AHEAD >= CHUNKS: the activations rank 6 sends in its step t that rank 7 reads in its step t + 2 or later, other
    than PAUSE_DELIVER's chunk (rank 7's first forward of step t + 2, which it receives before a pause after step t + 1).
    Such a send is not deferred (no pause follows step t) but would wait across a pause after step t + 1 for a receive
    rank 7 posts only after it. (chunk, rank 6's step, rank 7's step) each; o6, b6 / o7, b7: build_ops and step_bounds."""
    def step_of(ops, b):
        st = [0] * len(ops)
        for t in range(len(b) - 1):
            st[b[t]:b[t + 1]] = [t] * (b[t + 1] - b[t])
        return st
    s6, s7 = step_of(o6, b6), step_of(o7, b7)
    p7 = {op: i for i, op in enumerate(o7)}
    late = []
    for i, (kind, j) in enumerate(o6):
        if kind == "F" and ("F", j) in p7:
            t6, t7 = s6[i], s7[p7[("F", j)]]
            if t7 - t6 > 2 or (t7 - t6 == 2 and deliver.get(t7 - 1) != j):
                late.append((j, t6, t7))
    return late

class AsyncPipe:
    """1F1B extended across steps without a flush, driven directly on the frozen stage.

    Each rank precomputes its op order (build_ops) and its neighbours', and the per-step boundaries
    (step_bounds). train_step(t) runs ops [bounds[t], bounds[t+1]). A send whose consumer op lies
    beyond the receiving rank's boundary for this step is created (stamped) only at the start of
    the next step, i.e. after any validation pause: no message rides the pause for free.
    Validation reads per-stage snapshots of the weights at the end of step V-1 (StageTrainer.snap).
    """

    def __init__(self, stage, trainer, train_steps, fetch_batch, mbs):
        self.st = stage
        self.tr = trainer
        self.s = stage.stage_index
        self.S = stage.num_stages
        self.M = CHUNKS
        self.T = train_steps
        self.C = train_steps * CHUNKS
        if not SYNC and self.s + 1 < self.S:
            assert min(default_warmup(self.s), self.C) >= min(default_warmup(self.s + 1), self.C), \
                "warm-up depths must be non-increasing"
        self.K = max(default_warmup(r) for r in range(self.S)) + 2
        self.ops = build_ops(self.s, train_steps)
        self.bounds = step_bounds(self.s, self.ops, train_steps)
        self.nbr = {}
        nbr_ops = {}
        for r in (self.s - 1, self.s + 1):
            if 0 <= r < self.S:
                o = build_ops(r, train_steps)
                self.nbr[r] = ({op: i for i, op in enumerate(o)}, step_bounds(r, o, train_steps))
                nbr_ops[r] = o
        # PAUSE_DELIVER: per data step t, the chunk of rank 7's first forward after a pause at the end of step t, when rank 6
        # runs that forward before the pause (in its own step t); rank 6 sends it then and rank 7 retrieves it then
        self.deliver = {}
        if PAUSE_DELIVER and self.s >= self.S - 2:
            o7, b7 = (self.ops, self.bounds) if self.st.is_last else (nbr_ops[self.S - 1], self.nbr[self.S - 1][1])
            pos6, b6 = self.nbr[self.S - 2] if self.st.is_last else ({op: i for i, op in enumerate(self.ops)}, self.bounds)
            for t in range(train_steps - 1):
                j = next((jj for kind, jj in o7[b7[t + 1]:b7[t + 2]] if kind == "F"), None)
                if j is not None and pos6[("F", j)] < b6[t + 1]:
                    self.deliver[t] = j
        if not SYNC and RECV_AHEAD >= self.M and self.s >= self.S - 2:   # see late_activations
            o7, b7 = (self.ops, self.bounds) if self.st.is_last else (nbr_ops[self.S - 1], self.nbr[self.S - 1][1])
            o6, b6 = (nbr_ops[self.S - 2], self.nbr[self.S - 2][1]) if self.st.is_last else (self.ops, self.bounds)
            late = late_activations(o6, b6, o7, b7, self.deliver)
            assert not late, f"RECV_AHEAD >= CHUNKS: activations (chunk, rank 6's step, rank 7's step) {late[:4]} would wait " \
                             "across a pause for a receive posted after it"
        self.pre_j = None                                 # PAUSE_DELIVER, rank 7: the chunk retrieved before the pause
        self.fetch = fetch_batch
        self.mbs = mbs
        self.batches = {}
        self.next_batch = 0
        self.pending = []          # [(peer, [P2POp])] to fire at the next transition, in order
        self.deferred = []         # [(peer, kind, chunk)] created at the start of the next step
        self.send_works = []
        self.losses = {}
        # RECV_AHEAD (last rank only): chunk -> works of the batch its activation receive was posted in; next chunk to post
        self.ahead_on = RECV_AHEAD > 0 and self.st.is_last and not SYNC
        self.ahead = {}
        self.next_recv = 0
        self.pos = {op: i for i, op in enumerate(self.ops)} if self.ahead_on else None
        self.early = EARLY_RECOMPUTE and not self.st.is_last   # EARLY_RECOMPUTE: chunk -> (weights, kwargs) of its forward
        self.fw_ctx = {}
        if GC_EVERY:
            gc.disable()                           # GC_EVERY: collections only where gc_step puts them
        self.prof = {} if PIPE_PROFILE else None   # PIPE_PROFILE: seconds per kind in the current window, its start
        self.prof_t0 = self.prof_step = None
        if PIPE_PROFILE and hasattr(self.st, "add_delay"):   # the meter's link sleep, timed around the unchanged call
            delay = self.st.add_delay

            def timed_delay(nbytes, key, _delay=delay):
                t0 = time.perf_counter()
                _delay(nbytes, key)
                self.prof["wire_" + key[0]] = self.prof.get("wire_" + key[0], 0.0) + time.perf_counter() - t0
            self.st.add_delay = timed_delay
        self.trace = None                          # TRACE_STEPS: the running torch.profiler; the meter's retrievals while it runs
        self.trace_on = bool(TRACE_STEPS) and self.s in TRACE_RANKS
        self.meter_log, self.trace_wall = [], []
        if self.trace_on and hasattr(self.st, "add_delay"):   # each meter call a named range and a log entry (unchanged call)
            delay = self.st.add_delay

            def traced_delay(nbytes, key, _delay=delay):
                if self.trace is None:
                    return _delay(nbytes, key)
                sent = self.st.sent_at.get(key)            # the stamp's tensor (the meter pops it; read after its sync)
                t0 = time.time()
                with torch.profiler.record_function(f"meter {key[0]} {nbytes}B"):
                    _delay(nbytes, key)
                self.meter_log.append(dict(kind=key[0], key=str(key), bytes=int(nbytes), t_call=t0, t_return=time.time(),
                                           sent_at=None if sent is None else float(sent.item()),
                                           arrival=float(self.st.arrives_at)))
            self.st.add_delay = traced_delay

    def _timed(self, kind, fn, *args):
        """PIPE_PROFILE: fn(*args) with its time (GPU work included) added to kind; a plain call otherwise. TRACE_STEPS: the
        same call as a named range of the trace (an op's name carries its chunk)."""
        if self.trace is not None:
            with torch.profiler.record_function(f"{kind} {args[0]}" if args and isinstance(args[0], int) else kind):
                return self._timed_call(kind, fn, *args)
        return self._timed_call(kind, fn, *args)

    def _timed_call(self, kind, fn, *args):
        if self.prof is None:
            return fn(*args)
        t0 = time.perf_counter()
        out = fn(*args)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.prof[kind] = self.prof.get(kind, 0.0) + time.perf_counter() - t0
        return out

    def _report_profile(self, step):
        """PIPE_PROFILE: print this rank's seconds per step over the window that ends at this validation."""
        g = lambda k: self.prof.get(k, 0.0)
        wall = time.perf_counter() - self.prof_t0
        parts = dict(compute_f=g("fwd") - g("wire_f"), compute_b=g("bwd") - g("update") - g("wire_b"), update=g("update"),
                     wire_f=g("wire_f"), wire_b=g("wire_b"), wait_recv=g("wait_recv"), wait_send=g("wait_send"),
                     other=wall - g("fwd") - g("bwd") - g("wait_recv") - g("wait_send"))
        n = max(step - self.prof_step, 1)
        print(f"pipe_profile rank:{self.s} steps:{self.prof_step}-{step} wall:{wall / n:.4f} "
              + " ".join(f"{k}:{v / n:.4f}" for k, v in parts.items()), flush=True)
        split = {k: g(k) for k in ("f_fetch", "f_weights", "f_call", "f_unpack", "f_hints", "f_body", "f_head", "f_bwd")}
        split["f_rest"] = split["f_call"] - g("wire_f") - sum(split[k] for k in ("f_unpack", "f_hints", "f_body", "f_head", "f_bwd"))
        print(f"pipe_profile_split rank:{self.s} steps:{self.prof_step}-{step} "   # inside fwd; f_call includes wire_f
              + " ".join(f"{k}:{v / n:.4f}" for k, v in split.items()), flush=True)
        self.prof, self.prof_t0 = {}, None

    # -- slots and data -----------------------------------------------------------------------------
    def slot(self, j):
        return j % self.K

    def _batch(self, t):
        while self.next_batch <= t:
            self.batches[self.next_batch] = self.fetch()
            self.next_batch += 1
        return self.batches[t]

    def _chunk_data(self, j):
        inputs, targets = self._batch(j // self.M)
        n = inputs.size(0) // self.M
        r = (j % self.M) * n
        return inputs[r:r + n], targets[r:r + n]

    # -- P2P helpers --------------------------------------------------------------------------------
    @staticmethod
    def _fire(ops):
        return _batch_p2p(ops) if ops else []

    @staticmethod
    def _wait(works):
        _wait_batch_p2p(works)

    def _recv_ops(self, kind, j):
        if kind == "F":
            return (self.s - 1, self.st.get_fwd_recv_ops(self.slot(j))) if not self.st.is_first else (None, [])
        return (self.s + 1, self.st.get_bwd_recv_ops(self.slot(j))) if not self.st.is_last else (None, [])

    def _send_ops(self, kind, j):
        if kind == "F":
            return self.st.get_fwd_send_ops(self.slot(j))
        return self.st.get_bwd_send_ops(self.slot(j))

    def _fire_alone(self, sends):
        if sends:
            self._timed("wait_send", self._wait, self.send_works)
            self.send_works = self._fire(sends)

    def _transition(self, recv_peer, recvs):
        """Fire pending sends with the next op's recvs: sends to the recv's peer are coalesced with
        it (as torch 1F1B fuses fwd_send+bwd_recv); sends to the other peer go first, alone."""
        same = [o for peer, ops in self.pending if peer == recv_peer and recvs for o in ops]
        other = [o for peer, ops in self.pending if not (peer == recv_peer and recvs) for o in ops]
        self.pending = []
        self._fire_alone(other)
        if same:
            self._timed("wait_recv", self._wait, self._fire(same + recvs))
        elif recvs:
            self._timed("wait_recv", self._wait, self._fire(recvs))

    def _ahead_transition(self, j, t, cut):
        """RECV_AHEAD on the last rank, before F(j). Post the activation receives of chunks next_recv .. j + a in order;
        the pending gradient sends go in one batch with the receive of chunk j + a, as rank 6's 1F1B (warm-up 2 + a)
        pairs send act(c + 1 + a) with recv grad(c). Receives still missing after the start or a validation pause are
        posted alone, before that batch. Then wait only for chunk j. A receive is posted only for a forward of this step
        or, when no validation pause follows this step, of the next one: its send may be deferred past a pause
        (_crosses), the caller announces a pause one step at a time, and validation messages on the same channel must
        never be matched to a training receive."""
        a = RECV_AHEAD
        sends = [o for _, ops in self.pending for o in ops]
        self.pending = []
        hi = min(j + a, self.C - 1)
        lim = self.bounds[t + 1] if cut else self.bounds[min(t + 2, len(self.bounds) - 1)]
        while hi > j and self.pos[("F", hi)] >= lim and not (cut and self.deliver.get(t) == hi):
            hi -= 1                                       # PAUSE_DELIVER: that one is sent before the pause
        for i in range(self.next_recv, hi):
            self.ahead[i] = self._fire(self._recv_ops("F", i)[1])
        if self.next_recv <= hi:
            recvs = self._recv_ops("F", hi)[1]
            if sends and hi == j + a:
                self.ahead[hi] = self._fire(sends + recvs)
                sends = []
            else:
                self.ahead[hi] = self._fire(recvs)
            self.next_recv = hi + 1
        self._fire_alone(sends)
        if j != self.pre_j:                               # PAUSE_DELIVER: that chunk's receive completed before the pause
            self._timed("wait_recv", self._wait, self.ahead.pop(j))

    def _crosses(self, kind, j, t):
        """Does the consumer of this op's output run after the receiving rank's step-t boundary?"""
        peer = self.s + 1 if kind == "F" else self.s - 1
        pos, bounds = self.nbr[peer]
        return pos[(kind, j)] >= bounds[t + 1], peer

    # -- ops ------------------------------------------------------------------------------------------
    def _forward(self, j):
        _PSPLIT[0] = self.prof                            # PIPE_PROFILE: the split of this forward (None otherwise)
        tp = _pstart()
        sl = self.slot(j)
        ids, targets = self._chunk_data(j)
        tp = _psplit("f_fetch", tp)
        W = self.tr.forward_weights(j)
        tp = _psplit("f_weights", tp)
        self.st.submod.wsrc.current = W
        kwargs = {}
        if self.st.is_last or self.tr.s in NG_UP or (PRED_PASS and self.s == PRED_S):   # NG_UP: the stage fills its own
            kwargs["targets"] = targets                  # hint table from its loader's targets; PRED_PASS: the probe's loss
        if not self.st.is_first and LOCAL_IDS:
            kwargs["ids"] = ids
        args = (ids,) if self.st.is_first else ()
        if j == self.pre_j:                               # PAUSE_DELIVER: retrieved (billed, slept for) before the pause
            own = self.st.__dict__.get("_retrieve_recv_activations")
            self.st._retrieve_recv_activations = super(type(self.st), self.st)._retrieve_recv_activations
            try:
                out = self.st.forward_one_chunk(sl, args, kwargs, save_forward_output=False)
            finally:
                if own is None:
                    del self.st._retrieve_recv_activations
                else:
                    self.st._retrieve_recv_activations = own
            self.pre_j = None
        else:
            out = self.st.forward_one_chunk(sl, args, kwargs, save_forward_output=False)
        _psplit("f_call", tp)                             # the stage call: retrieval, wire_f, the parts above, the rest
        _PSPLIT[0] = None
        self.st.submod.wsrc.current = None
        if self.early:
            self.fw_ctx[j] = (W, kwargs)
        if self.st.is_last:
            self.losses[j] = out
        return out

    def _early_recompute(self, j):
        """EARLY_RECOMPUTE: re-run chunk j's forward on the input the stage cached for it, with the same weights version, kwargs
        and chunk position (train_frac: the patch phase), the body groups without checkpoint; the stage's cache then holds
        that graph, so backward_one_chunk retrieves the gradient (the meter's link sleep) after the recompute instead of
        before it and does not recompute."""
        sl = self.slot(j)
        W, kwargs = self.fw_ctx.pop(j)
        _, inputs = self.st.fwd_cache[sl]
        assert all(torch.is_tensor(v) for v in kwargs.values())
        n_args = len(inputs) - len(kwargs)                 # the cache holds the flattened args, then the kwargs' tensors
        m = self.st.submod
        frac = m.train_frac
        m.train_frac, m.wsrc.current, m.early_body = j / (TRAIN_STEPS * CHUNKS), W, True
        try:
            out = m(*inputs[:n_args], **kwargs)
        finally:
            m.train_frac, m.wsrc.current, m.early_body = frac, None, False
        self.st.fwd_cache[sl] = (tuple(out) if isinstance(out, (tuple, list)) else (out,), inputs)

    def _backward(self, j, before_update=None):
        sl = self.slot(j)
        loss = self.losses.pop(j) if self.st.is_last else None
        if self.early and self.trace is not None:
            with torch.profiler.record_function(f"recompute {j}"):
                self._early_recompute(j)
        elif self.early:
            self._early_recompute(j)
        self.st.backward_one_chunk(sl, loss=loss, full_backward=True, last_backward=False)
        if before_update is not None:                 # SEND_BEFORE_UPDATE: create (stamp) this chunk's gradient send
            before_update()
        self._timed("update", self.tr.after_backward, j, self.C)

    def train_step(self, t, cut=True):
        """Run this rank's ops of data step t. cut=True: a validation pause (frozen barrier) follows
        this step, so sends crossing it are stamped after it and everything posted is completed.
        At other step boundaries posting simply continues (the skew of the pipeline is kept)."""
        self.st.has_backward = True
        gc_step(t)
        if self.prof is not None and self.prof_t0 is None:   # PIPE_PROFILE: a window starts with its first step
            self.prof_t0, self.prof_step = time.perf_counter(), t
        if self.trace_on and t == TRACE_STEPS[0]:
            self._trace_start()
        for peer, kind, j in self.deferred:           # stamped now, after the validation pause
            self.pending.append((peer, self._send_ops(kind, j)))
        self.deferred = []
        for kind, j in self.ops[self.bounds[t]:self.bounds[t + 1]]:
            if self.ahead_on and kind == "F":
                self._ahead_transition(j, t, cut)
            else:
                peer, recvs = self._recv_ops(kind, j)
                self._transition(peer, [] if (kind == "F" and j == self.pre_j) else recvs)
            sends = not ((kind == "F" and self.st.is_last) or (kind == "B" and self.st.is_first))
            crosses, to = self._crosses(kind, j, t) if sends else (False, None)
            defer = crosses and cut                   # defer only across a validation pause
            if defer and kind == "F" and self.deliver.get(t) == j and not self.st.is_last:
                defer = False                         # PAUSE_DELIVER: rank 7 retrieves it before the pause
            early_send = SEND_BEFORE_UPDATE and kind == "B" and sends and not defer
            if kind == "F":
                self._timed("fwd", self._forward, j)
            elif early_send:
                self._timed("bwd", self._backward, j, lambda: self.pending.append((to, self._send_ops(kind, j))))
            else:
                self._timed("bwd", self._backward, j)
            if not sends or early_send:
                continue
            if defer:
                self.deferred.append((to, kind, j))
            else:
                self.pending.append((to, self._send_ops(kind, j)))
        if cut:   # before a validation: flush (receivers consume these before their own cut)
            self._fire_alone([o for _, ops in self.pending for o in ops])
            self.pending = []
            self._timed("wait_send", self._wait, self.send_works)
            self.send_works = []
            if self.st.is_last and t in self.deliver:  # PAUSE_DELIVER: the first post-pause activation, through the meter now
                j = self.deliver[t]
                works = self.ahead.pop(j) if j in self.ahead else self._fire(self._recv_ops("F", j)[1])
                self._timed("wait_recv", self._wait, works)
                self._timed("fwd", self.st._retrieve_recv_activations, self.slot(j))
                self.pre_j = j
                if self.ahead_on:
                    self.next_recv = max(self.next_recv, j + 1)
        for old in [k for k in self.batches if k < (t - 1)]:
            del self.batches[old]
        if self.trace is not None and t == TRACE_STEPS[1]:
            self._trace_stop()

    def _trace_start(self):
        """TRACE_STEPS: start torch.profiler on this rank (CPU and, on a GPU, CUDA activity), with a zero-length range named
        by the wall clock to align the ranks' traces with each other and with the meter log."""
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        self.trace = profile(activities=acts)
        self.trace.start()
        self.trace_wall = [time.time()]
        with torch.profiler.record_function(f"wall {self.trace_wall[0]:.6f}"):
            pass

    def _trace_stop(self):
        """TRACE_STEPS: let the queued kernels land, stop, and write TRACE_DIR/trace_r{rank}_steps{a}-{b}.json (Chrome trace)
        and meter_r{rank}_steps{a}-{b}.json (the meter's retrievals, wall clock, link constants)."""
        import json
        with torch.profiler.record_function(f"wall {time.time():.6f}"):
            pass
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.trace.stop()
        self.trace_wall.append(time.time())
        a, b = TRACE_STEPS
        os.makedirs(TRACE_DIR, exist_ok=True)
        self.trace.export_chrome_trace(os.path.join(TRACE_DIR, f"trace_r{self.s}_steps{a}-{b}.json"))
        with open(os.path.join(TRACE_DIR, f"meter_r{self.s}_steps{a}-{b}.json"), "w") as f:
            json.dump(dict(rank=self.s, steps=[a, b], wall=self.trace_wall, link_bandwidth=LINK_BANDWIDTH,
                           link_latency=LINK_LATENCY, retrievals=self.meter_log), f)
        self.trace, self.meter_log = None, []

    @torch.no_grad()
    def evaluate(self, inputs, targets, step=None):
        """Forward-only pass over validation chunks of the training chunk shape; returns loss sum.
        Reads the weights this stage had at the end of step `step`-1 (all updates of steps < step)."""
        assert not self.pending and not self.send_works
        assert not self.ahead, "RECV_AHEAD: a training receive is outstanding across validation"
        if self.prof is not None and self.prof_t0 is not None:
            self._report_profile(step)
        self.st.has_backward = False
        W = self.tr.snapshot(step)
        self.st.submod.val_frac = None if step is None else step / TRAIN_STEPS   # VAL_PATCH: this validation's patch phase
        n = self.mbs
        total = torch.zeros((), device=inputs.device, dtype=torch.float32)
        works = []
        for i in range(inputs.size(0) // n):
            sl = self.K + (i % 2)
            ids, tg = inputs[i * n:(i + 1) * n], targets[i * n:(i + 1) * n]
            if not self.st.is_first:
                self._wait(self._fire(self.st.get_fwd_recv_ops(sl)))
            self.st.submod.wsrc.current = W
            kwargs = {}
            if self.st.is_last:
                kwargs["targets"] = tg
            if not self.st.is_first and LOCAL_IDS:
                kwargs["ids"] = ids
            out = self.st.forward_one_chunk(sl, (ids,) if self.st.is_first else (), kwargs, save_forward_output=False)
            self.st.submod.wsrc.current = None
            if self.st.is_last:
                total += out.float()
            else:
                sends = self.st.get_fwd_send_ops(sl)
                self._wait(works)
                works = self._fire(sends)
            self.st.fwd_cache.pop(sl, None)
        self._wait(works)
        self.st.has_backward = True
        return total


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device,
                        **({"timeout": datetime.timedelta(minutes=PG_TIMEOUT_MIN)} if PG_TIMEOUT_MIN > 0 else {}))
dist.barrier()
rank = dist.get_rank()
world_size = dist.get_world_size()
torch.manual_seed(SEED * 1000 + rank)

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
assert (batch_size // SEQ_LEN) % CHUNKS == 0, "CHUNKS must divide the 512 sequences of a step"
mbs = batch_size // SEQ_LEN // CHUNKS                 # sequences per chunk
n_microbatches = CHUNKS
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, model_dim=MODEL_DIM)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(LAYERS) == world_size == NUM_STAGES, "one stage per rank"
assert PROJ != "pca", "PROJ=pca is a twin-only experiment: the pipeline would have to ship each refreshed basis through the metered wire"
assert AUX_LOSS == 0, "AUX_LOSS is a twin-only experiment: the pipeline's backward would have to add the stage's auxiliary term"
assert PROJ != "spel", "PROJ=spel is a twin-only experiment: the pipeline would have to ship the projector and its decoder gradient"
assert SHORTEN == 1, "SHORTEN is a twin-only experiment: the pipeline's payload buffers are sized for full-length messages"
assert not NG_SHARE, "NG_SHARE is a twin shortcut: in the pipeline every hinted rank has its own table"
assert all(k == 1 for k in ST_B), "STRIDE_B is a twin-only experiment: the pipeline's payload buffers are sized for full-length messages"
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
# Declared wire shapes (static metadata, no shape inference).
def _payload_example(boundary):
    return (torch.empty(payload_numel(mbs * SEQ_LEN, boundary), dtype=torch.bfloat16, device=device, requires_grad=True),
            torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True))
stage_in = (torch.zeros(mbs, SEQ_LEN, dtype=torch.int32, device=device),) if rank == 0 else _payload_example(rank - 1)
stage_out = (torch.zeros((), dtype=torch.float32, device=device, requires_grad=True),) if rank == world_size - 1 else _payload_example(rank)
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
# rule 5: the file alone reproduces the run only if no config key came from the environment
print0("config overrides: " + (" ".join(f"{k}={v}" for k, v in sorted(_ENV_OVERRIDES.items())) or "none"), console=True)
_init_sched = Schedule1F1B(stage, n_microbatches=max(default_warmup(r) for r in range(world_size)) + 4,
                           loss_fn=lambda out, tgt: out, scale_grads=False)
_init_sched._initialize_stage((stage_in[0],) if rank == 0 else (), {}, None)
stage.has_backward = True


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = TRAIN_STEPS

    init_stage_params(stage_mod)
    trainer = StageTrainer(stage_mod, rank, default_warmup(rank))
    warm_shapes(stage_mod, mbs, device)               # WARM_SHAPES: compile every training shape before the clock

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
    pipe = AsyncPipe(stage, trainer, train_steps, lambda: next(train_loader), mbs)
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
            val_loss = pipe.evaluate(val_inputs, val_targets, step)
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
        nxt = step + 1                                # the frozen val cadence, for the next iteration
        nxt_freq = 10 if WAN_MODE == "on" else (125 if nxt / train_steps < 0.9 else 25)
        pipe.train_step(step, cut=(nxt == train_steps or nxt % nxt_freq == 0))
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
