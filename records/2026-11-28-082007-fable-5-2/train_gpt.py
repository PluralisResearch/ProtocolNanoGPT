"""
train_gpt.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
This version replaces data parallelism with real pipeline parallelism — one stage per rank
via torch.distributed.pipelining plus simulated slow links via receiver-side delays.

pipeline/train_pipe.py: upstream train_gpt.py with the flushing Schedule1F1B replaced by
ContinuousSchedule (a never-draining 1F1B pipeline, see the "Continuous schedule" section).
Every FROZEN block is byte-identical to upstream (pipeline/check_frozen.py). With every knob at its
default the model, codec (identity) and optimizer are upstream's. Ported from the twin
(twin/train_twin.py, branch integration), each behind knobs documented in its section:
  model shape and stream document-masked attention  -> "Architecture" (MODEL_PRESET, MODEL_DIM, ...)
  boundary codec (low-rank, anchors, ids in-band, quantisation with dither, both legs) -> "Pipeline wire"
  (CODEC, CODEC_K, CODEC_PROJ, CODEC_ANCHOR, CODEC_FWD_BITS, CODEC_BWD_BITS, CODEC_*_CLIP, CODEC_TSCALE, ...)
Schedule knobs (environment):
  PIPE_M          microbatches per tick (512 rows / PIPE_M rows each), any divisor of 512; default 8
  PIPE_MB_ROWS    rows per message (0 uses PIPE_M). Multiples of 16 up to 512; complete messages may
                  span loader ticks. Fractional messages/tick need explicit optimizer windows and PIPE_VAL=cut.
                  For equal message counts in every 10-tick timing window, choose a divisor of 5120.
  PIPE_UPDATE     tick | mb : one optimizer update per tick, or one per microbatch (PipeDream)
  PIPE_K          in-flight depth gap between neighbouring stages: stage r keeps up to
                  W_r = 1 + PIPE_K*(7-r) + PIPE_EXTRA microbatches in flight (1 = torch 1F1B depth;
                  2 keeps every inbound wire saturated, see notes/timing_study.md); default 1
  PIPE_EXTRA      extra in-flight depth on every stage; default 0
  PIPE_W          explicit in-flight depths W_0,...,W_7 (neighbour differences in 0..PIPE_K), e.g.
                  13,12,10,8,6,4,2,1 with PIPE_K=2: gap 1 on the two end pairs (notes/schedule_overlap_answer.md)
  PIPE_RECOMPUTE  1: early stages keep only their stage input per in-flight microbatch and
                  recompute the forward (with the stashed weights) right before its backward
  FAST_REPLAY_INPUT 1: retain the unpacked inbound frame for replay on middle stages
  FAST_ROPE      1: share fp32 stream rotary angle tables across Q, K and loop iterations
  FAST_FP8_MLP   1: E4M3 forward for aligned MLP projections on supported CUDA devices, bf16 backward
  FAST_FP8_UP_ONLY 1: with FAST_FP8_MLP, use FP8 up and BF16 down on every stage (overrides FAST_FP8_WIDE_DOWN)
  FAST_FP8_WIDE_DOWN 1: widen FP8 body down-projection range and use BF16 for head down projections
  FAST_SOFTCAP   1: combine the vocabulary softcap derivative with the CE/pointer LM statistics
  VAL_HEAD_ROWS  N > 0 (needs FAST_SOFTCAP=1): last stage, no-grad (validation) only -- run the vocabulary
                  projection and softcap statistics over chunks of N rows, so only one chunk's full-vocabulary
                  buffers are alive; the pointer still sees the whole message. 0 (default) = unchanged
  FAST_EARLY_REPLAY 1: post backward receive, replay on the stashed weights, then join the receive
  FAST_SOAP_STREAMS 0 or 1 for serial refresh, 2–16 for experimental concurrent refresh.
                  Concurrent QR can change the preconditioned update. See notes/compute_soap.md.
  FAST_SOAP_BF16_PRECOND 1: use bf16 GEMMs for projection into and out of the SOAP basis.
  FAST_SOAP_BF16 1: use bf16 operands and fp32 output for the warm SOAP basis power iteration.
  OPT_STAGE_VARIANT "v0,...,v7", v in soap | muon: per-rank rule for the stage's model matrices (see "Optimizer").
  FAST_EVENT_TRACE 1: record host, CUDA and meter timestamps for FAST_TRACE_TICKS ticks starting
                  at FAST_TRACE_TICK (defaults 6 and 22). See pipeline/analyze_stage_trace.py.
  PIPE_SPLIT      1: zero-bubble split backward (input grad, send, then weight grad);
                  eager stages only (needs PIPE_COMPILE=0)
  PIPE_VAL        cut | drain : how in-flight microbatches are handled at a val tick
  PIPE_LR_SCALE   multiplies every learning rate (per-microbatch updates with M updates per tick)
  PIPE_LR_MUON    base LR of model matrices only (default 0.025, twin LR_MUON)
  PIPE_TRAIN_STEPS  train_steps (default 3000, as upstream)
  PIPE_COMPILE    0 disables stage_mod.compile (default 1, as upstream)
  PIPE_BACKEND    nccl | gloo (gloo: local functional tests with several ranks on one GPU)
  PIPE_LOG_TRAIN  1: the last rank prints the train loss of every tick
  PIPE_LOG_MEM    1: every rank prints its in-flight count and CUDA memory after every tick
  PIPE_FLUSH      1: reference mode, flush the pipeline every tick (synchronous semantics of the
                  upstream Schedule1F1B: every microbatch of a tick sees the same weights)
  PIPE_PG_TIMEOUT seconds before the NCCL watchdog aborts a pending op, every process group
                  (default 3600; the longest legitimate wait is ~ (W_0 + 8) message slots at
                  pipeline fill, see notes/timing_study.md)
  PIPE_DEBUG_DIMS TEST ONLY: ship just the first N of 1024 channels across every boundary
                  (fast WAN-on tests; ruins the model)
  PIPE_LOG_WIRE   1: every rank prints its inbound billed bytes/token per val window
  PIPE_TRACE      1: every rank logs every comm op; SIGUSR1 dumps the Python stack
  PIPE_STOP_AFTER N>0: functional tests only. The N-th tick drains the pipeline, prints the
                  meter's bytes/token over all ticks (the frozen formula) and stops the run;
                  PIPE_STOP_VAL=1 also runs a val there
  STOP_AFTER_TARGET 1: stop the run right after the first val <= 3.276 (loss runs; the twin's knob)
  PIPE_OPT_OVERLAP 1 (default): the SOAP eigenbasis refresh of an update runs spread over the following ops,
                  overlapping their wire waits (bitwise the same optimizer math; 0 = inline as in the twin)
  TIMING_DETAIL   1: synchronise around the timed regions (per-rank TIMING lines at every val and at the end
                  are printed always; this makes their compute / optimizer / codec split exact)
  PIPE_ACCUM_MB   A>0 (PIPE_UPDATE=tick): one optimizer step every A microbatches (the twin's ACCUM_MB); A may
                  exceed PIPE_M and need not divide it (windows span ticks). See "Optimizer windows" below.
  PIPE_PIPETEMPO  floor >0: stage s steps every max(floor, lag_s) microbatches (0 = off)
  PIPE_ACCUM_MB_STAGES  eight positive windows, one per stage, instead of PIPE_PIPETEMPO. Either overrides
                  PIPE_ACCUM_MB, needs PIPE_UPDATE=tick, and scales each stage's LRs by sqrt(window/min_window).
  EF, EF_LAMBDA, WP_C, EMAN_GAMMA, COMP_STAGES   (twin names) error feedback / weight prediction on a subset of
                  stages, see "Optimizer windows"
"""

import os
import sys
import heapq
from contextlib import contextmanager
from contextvars import ContextVar
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import math
import datetime
from pathlib import Path

# configuration of this entry (set before torch is imported; an exported variable still takes precedence)
for _k, _v in (
    ('MODEL_PRESET', 'STREAM+A'),
    ('SIDE_RANK', '96'),
    ('ATTN_WINDOW', '1792'),
    ('ATTN_WINDOW_START', '1792'),
    ('ATTN_WINDOW_WARMUP', '1500'),
    ('EMBED_RANK', '128'),
    ('SIDE', 'lowrank'),
    ('SIDE_TARGET', 'value'),
    ('LR_SIDE', '0.5'),
    ('CODEC', 'lowrank'),
    ('CODEC_PROJ', 'fixed'),
    ('CODEC_ANCHOR', 'fixed'),
    ('CODEC_K', '44'),
    ('CODEC_FWD_BITS', '5'),
    ('CODEC_BWD_BITS', '4'),
    ('CODEC_TSCALE', 'both'),
    ('CODEC_HUFF', '4'),
    ('CODEC_IDS', 'local'),
    ('PIPE_BACKEND', 'nccl'),
    ('PIPE_UPDATE', 'tick'),
    ('PIPE_K', '2'),
    ('PIPE_RECOMPUTE', '1'),
    ('PIPE_VAL', 'cut'),
    ('PIPE_M', '4'),
    ('PIPE_MB_ROWS', '0'),
    ('PIPE_PIPETEMPO', '2'),
    ('PIPE_LR_MUON', '0.01768'),
    ('PIPE_LR_SCALE', '1'),
    ('PIPE_SCHED_END', '2375'),
    ('PIPE_TRAIN_STEPS', '2225'),
    ('LOOP_INJECT', '1'),
    ('LOOP_NORM', '1'),
    ('STAGE_LOOPS', '6,6,6,6,6,6,6,2'),
    ('VE_GATE', '12'),
    ('PTR', '1'),
    ('SOAP', '1'),
    ('SOAP_REFRESH', 'tick'),
    ('MUON_MU_WARMUP', '300'),
    ('EF', 'var'),
    ('COMP_STAGES', '4,5,6,7'),
    ('FAST_SOFTCAP', '1'),
    ('FAST_REPLAY_INPUT', '1'),
    ('FAST_EARLY_REPLAY', '0'),
    ('FAST_ROPE', '1'),
    ('FAST_FP8_MLP', '0'),
    ('FAST_SOAP_STREAMS', '4'),
    ('FAST_SOAP_BF16', '0'),
    ('FAST_SOAP_BF16_PRECOND', '1'),
    ('CUBLAS_WORKSPACE_CONFIG', ':4096:8'),
    ('PYTORCH_ALLOC_CONF', 'expandable_segments:True'),
):
    os.environ.setdefault(_k, _v)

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
#             Architecture             #
########################################
# upstream's model; with the default knobs every op and every parameter (names, shapes, order, init
# stream) is the upstream one. Model knobs ported from twin/train_twin.py (feat/model, branch integration):
#   MODEL_PRESET   A (d 768, MLP 3456, 2 blocks per stage) | STREAM (ATTN=stream); combine with '+'
#   MODEL_DIM, HEAD_DIM, NUM_HEADS (0 = d/HEAD_DIM), MLP_HIDDEN (0 = 4d)
#   STAGE_LAYERS   blocks per stage, e.g. 2,2,2,2,2,2,2,2;  STAGE_LOOPS  re-apply a stage's blocks r times;
#   LOOP_INJECT, LOOP_NORM  loop iteration k>0 adds a_k * (stage input) (a_k init 1) / starts with an RMSNorm
#   ATTN           rows (upstream: causal inside each 1024-token row) | stream: the rows of ONE pipeline
#                  microbatch are one sequence, mask = causal AND same document (a document starts at
#                  every token 50256 and at the microbatch start) AND q - kv < ATTN_WINDOW
#   ATTN_WINDOW    1024;  VAL_CTX_ROWS  stream val: uncounted left-context rows per val message (-1 = auto)
#   HEAD_BIAS      0 drops the 50,304-parameter head bias
#   ATTN_WINDOW_START, ATTN_WINDOW_WARMUP  window warmup: W grows linearly from START to ATTN_WINDOW over WARMUP
#                  ticks (a microbatch uses the window of its data tick; val the window of the last trained tick)
#   EMBED_RANK     >0: input embedding 50304 x r + learned r -> d map `tok_up` (Muon, stage-0 body)
#   SIDE           none | rand | lowrank: token-id side input on SIDE_STAGES (default 1..7); SIDE_TARGET resid (add at
#                  stage entry) | value (add to V of every block of the stage) | both; lowrank = P[ids] @ U^T,
#                  P 50304 x SIDE_RANK (AdamW, LR_SIDE; cap, not body), U d x SIDE_RANK (Muon, init 0, body);
#                  rand = seeded table (SIDE_SEED, free) x learned per-dim gain (init 0)
# Token ids for the stream mask: stage 0 has them; later stages take them from the wire (the codec ships
# them in-band when an anchor is on). Without ids on the wire, ATTN=stream reads them from the frozen
# loader on every rank (PIPE_LOCAL_IDS, open rule question 2; printed in the log).

def _env(name, default, typ=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if typ is bool:
        return v.lower() in ("1", "true", "yes", "on")
    return typ(v)

MODEL_PRESETS = {
    "A": dict(MODEL_DIM=768, MLP_HIDDEN=3456, STAGE_LAYERS="2,2,2,2,2,2,2,2"),
    "STREAM": dict(ATTN="stream"),
}
# (twin feat/loops @47982bd, verbatim) the twin's other presets; the param counts in the comments are the twin's with the
# Sval extras (EMBED_RANK=128, value tables, fixed codec K=40), use as STREAM+A+<name>; SIDE_RANK is the cap filler
MODEL_PRESETS.update({
    "B": dict(MODEL_DIM=640, MLP_HIDDEN=2560, STAGE_LAYERS="3,3,4,4,4,4,4,2"),
    "C": dict(STAGE_LOOPS="2,2,2,2,2,2,2,1"),
    "Cn": dict(STAGE_LOOPS="2,2,2,2,2,2,2,1", LOOP_INJECT=True, LOOP_NORM=True, HEAD_BIAS=False),
    "SIDE": dict(EMBED_RANK=256, SIDE="lowrank", SIDE_RANK=104),
    "N640": dict(MODEL_DIM=640, MLP_HIDDEN=2560, STAGE_LAYERS="3,3,3,3,3,3,3,3", SIDE_RANK=128),  # 202,547,208
    "N512": dict(MODEL_DIM=512, MLP_HIDDEN=2048, STAGE_LAYERS="5,5,5,5,5,5,5,5", SIDE_RANK=124),  # 202,474,632
    "L1W": dict(STAGE_LAYERS="1,1,1,1,1,1,1,1", MLP_HIDDEN=8560, SIDE_RANK=96),
    "L4N": dict(STAGE_LAYERS="4,4,4,4,4,4,4,4", MLP_HIDDEN=960, SIDE_RANK=96),
    "Q768E": dict(STAGE_LAYERS="3,3,1,1,1,1,3,2", MLP_HIDDEN=3840, SIDE_RANK=96),
    "Q768P": dict(STAGE_LAYERS="4,3,1,1,1,1,4,2", MLP_HIDDEN=3200, SIDE_RANK=96),
    "Q640E": dict(MODEL_DIM=640, MLP_HIDDEN=2560, STAGE_LAYERS="6,6,2,2,2,2,4,2", SIDE_RANK=96),
    "Q512E": dict(MODEL_DIM=512, MLP_HIDDEN=2048, STAGE_LAYERS="8,8,3,3,3,3,8,7", SIDE_RANK=96),
    "Q640M": dict(MODEL_DIM=640, MLP_HIDDEN=2560, STAGE_LAYERS="4,3,3,3,3,3,3,4", SIDE_RANK=96),
    "Q1W": dict(STAGE_LAYERS="1,1,1,1,1,1,1,1", MLP_HIDDEN=8448, SIDE_RANK=96),
})
_mpreset = {}
for _p in filter(None, os.environ.get("MODEL_PRESET", "").split("+")):
    _mpreset.update(MODEL_PRESETS[_p])
_menv = lambda name, default, typ=str: _env(name, _mpreset.get(name, default), typ)
mcfg = dict(
    MODEL_PRESET=os.environ.get("MODEL_PRESET", ""),
    MODEL_DIM=_menv("MODEL_DIM", 1024, int),
    HEAD_DIM=_menv("HEAD_DIM", 128, int),
    NUM_HEADS=_menv("NUM_HEADS", 0, int),
    MLP_HIDDEN=_menv("MLP_HIDDEN", 0, int),
    STAGE_LAYERS=_menv("STAGE_LAYERS", "1,1,1,1,1,1,1,1"),
    STAGE_LOOPS=_menv("STAGE_LOOPS", "1,1,1,1,1,1,1,1"),
    LOOP_INJECT=_menv("LOOP_INJECT", False, bool),    # loop iteration k>0 adds a_k * (stage input), a_k init 1
    LOOP_NORM=_menv("LOOP_NORM", False, bool),        # RMSNorm (own gains) between loop iterations
    ATTN=_menv("ATTN", "rows"),
    ATTN_WINDOW=_menv("ATTN_WINDOW", 1024, int),
    VAL_CTX_ROWS=_menv("VAL_CTX_ROWS", -1, int),
    HEAD_BIAS=_menv("HEAD_BIAS", True, bool),
    ATTN_WINDOW_START=_menv("ATTN_WINDOW_START", 0, int),
    ATTN_WINDOW_WARMUP=_menv("ATTN_WINDOW_WARMUP", 0, int),
    EMBED_RANK=_menv("EMBED_RANK", 0, int),
    SIDE=_menv("SIDE", "none"),
    SIDE_RANK=_menv("SIDE_RANK", 64, int),
    SIDE_TARGET=_menv("SIDE_TARGET", "resid"),
    VE_GATE=_env("VE_GATE", 0, int),  # residual channels per head for gating token-id value embeddings
    SIDE_STAGES=_menv("SIDE_STAGES", "1,2,3,4,5,6,7"),
    SIDE_SEED=_menv("SIDE_SEED", 1337, int),
    LR_SIDE=_menv("LR_SIDE", 0.1, float),
)
assert mcfg["SIDE"] in ("none", "rand", "lowrank") and mcfg["SIDE_TARGET"] in ("resid", "value", "both")
SIDE_STAGES = {int(v) for v in mcfg["SIDE_STAGES"].split(",") if v != ""}
assert mcfg["ATTN"] in ("rows", "stream"), mcfg["ATTN"]
STAGE_LAYERS = [int(v) for v in mcfg["STAGE_LAYERS"].split(",")]
STAGE_LOOPS = [int(v) for v in mcfg["STAGE_LOOPS"].split(",")]
assert len(STAGE_LAYERS) == 8 and len(STAGE_LOOPS) == 8 and min(STAGE_LAYERS + STAGE_LOOPS) >= 1
# (twin feat/loops @47982bd) LOOP_WEIGHT none | geom:<lam>: Loopback Eq. 13 decay on looped stages (STAGE_LOOPS > 1),
# after every pass (after its blocks; LOOP_NORM / LOOP_INJECT start passes k > 0 as before) h <- x + lam (F(h) - x),
# x = stage input, written as the twin does: h - (1 - lam) (h - x). No parameters; `learned` is not ported.
mcfg["LOOP_WEIGHT"] = _env("LOOP_WEIGHT", "none")
assert mcfg["LOOP_WEIGHT"] == "none" or mcfg["LOOP_WEIGHT"].startswith("geom:"), "LOOP_WEIGHT: none | geom:<lam>"
LOOP_LAMBDA = None if mcfg["LOOP_WEIGHT"] == "none" else float(mcfg["LOOP_WEIGHT"].split(":")[1])
assert LOOP_LAMBDA is None or 0.0 < LOOP_LAMBDA <= 1.0, mcfg["LOOP_WEIGHT"]
EOT_TOKEN = 50256
NUM_STAGES = 8
STREAM = mcfg["ATTN"] == "stream"
if STREAM:
    from torch.nn.attention.flex_attention import flex_attention, BlockMask
# several stage call variants (train / val, grad / no-grad) per compiled stage
torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
torch._dynamo.config.accumulated_recompile_limit = max(torch._dynamo.config.accumulated_recompile_limit, 512)

# ---- (twin feat/arch5 @f09a06c) copy-pointer mixture on the last stage; PTR unset = the file as before. Only the
# pointer knobs of the twin's A5 block are ported (same names and defaults). The pointer lives entirely on the last
# stage: it reads that stage's final normed hidden state, its soft-capped logits, its targets and the microbatch's
# input token ids (decoded from the wire with codec ids in-band, or read locally with PIPE_LOCAL_IDS); it adds no
# wire bytes and nothing new crosses a stage boundary.
A5 = dict(
    PTR=_env("PTR", False, bool),              # copy-pointer mixture on the last stage (CPLM, modded-nanogpt PR#379):
                                               #   p(y) = p_lm(y) (1 - a (1 - a_sink)) + a p_copy(y); p_copy(y) = pointer
                                               #   attention mass on earlier same-document positions holding token y
    PTR_DIM=_env("PTR_DIM", 128, int),         # pointer q/k width per head
    PTR_HEADS=_env("PTR_HEADS", 1, int),       # H > 1: H pointer heads in ONE softmax over (head, position) pairs plus the
                                               #   sink, i.e. the score of a source is logsumexp over heads
    PTR_BAND=_env("PTR_BAND", 2048, int),      # training lookback band in tokens (a query sees L..2L tokens back)
    PTR_EVAL_BAND=_env("PTR_EVAL_BAND", 8192, int),   # same at validation (no-grad)
    PTR_MAXBACK=_env("PTR_MAXBACK", 0, int),   # > 0: sources at most this many tokens back (train and eval), e.g. the
                                               #   attention window; 0 = the band alone decides
    PTR_SCOPE=_env("PTR_SCOPE", "stream"),     # stream | row: row = the pointer never leaves its own 1024-token row
    PTR_GATE=_env("PTR_GATE", "slot"),         # slot: a = softmax mass of padding row 50257, p_lm renormalised (PR default)
                                               # ext: a = sigmoid(w.h + b), b = logit(PTR_GATE_INIT) | one: a = 1 (sink only)
    PTR_GATE_INIT=_env("PTR_GATE_INIT", 0.05, float),
    PTR_SINK_INIT=_env("PTR_SINK_INIT", 12.0, float),  # PTR_GATE=one: initial sink bias (sink mass ~ 1 at init)
    PTR_KEY2=_env("PTR_KEY2", False, bool),    # key_j += W_k2 h_{j-1}: the key also reads the state that predicted x_j
    PTR_SELF=_env("PTR_SELF", False, bool),    # sources j <= t instead of j < t (may copy the current input token)
)
assert A5["PTR_GATE"] in ("slot", "ext", "one") and A5["PTR_SCOPE"] in ("stream", "row")
assert A5["PTR_BAND"] % 1024 == 0 and A5["PTR_EVAL_BAND"] % 1024 == 0
PTR_SLOT = 50257                               # first padding row of the 50304-row head (never a token, never a target)
SEQ_LEN = 1024                                 # (twin name) tokens per row, used by the pointer code only

FAST_SOFTCAP = _env("FAST_SOFTCAP", False, bool)
VAL_HEAD_ROWS = _env("VAL_HEAD_ROWS", 0, int)   # no-grad last-stage head over row chunks; 0 = off
assert VAL_HEAD_ROWS >= 0 and (VAL_HEAD_ROWS == 0 or FAST_SOFTCAP), "VAL_HEAD_ROWS needs FAST_SOFTCAP=1"
FAST_ROPE = _env("FAST_ROPE", False, bool)
FLEX_BLOCK = 128

def window_at(step: int) -> int:
    """(twin) attention window at a tick: linear warmup from ATTN_WINDOW_START over ATTN_WINDOW_WARMUP ticks."""
    w0, w1, n = mcfg["ATTN_WINDOW_START"], mcfg["ATTN_WINDOW"], mcfg["ATTN_WINDOW_WARMUP"]
    if w0 <= 0 or n <= 0:
        return w1
    return int(round(w0 + (w1 - w0) * min(1.0, step / n)))

def stream_attn_ctx(ids: Tensor, window: int, stream_len: int, shard_start=None):
    """Block-sparse mask over the flattened rows: causal AND same document (a document starts at each
    EOT, stream start or shard switch) AND q - kv < window. Built at 128x128-block level
    from the doc ids (no T x T tensor). Returns (block_mask, positions)."""
    ids = ids.reshape(-1)
    T = ids.numel()
    nb = T // FLEX_BLOCK
    pos = torch.arange(T, device=ids.device)
    starts = (ids == EOT_TOKEN) | (pos % stream_len == 0)
    if shard_start is not None:
        starts = starts | (pos == shard_start)
    docs = starts.to(torch.int32).cumsum(0)

    def mask_mod(b, h, q, kv):
        return (q >= kv) & (docs[q] == docs[kv]) & (q - kv < window)

    dlo, dhi = docs.view(nb, FLEX_BLOCK)[:, 0], docs.view(nb, FLEX_BLOCK)[:, -1]
    bi = torch.arange(nb, device=ids.device)
    i, j = bi[:, None], bi[None, :]
    any_ = (j <= i) & (dlo[:, None] <= dhi[None, :]) & ((i - j) * FLEX_BLOCK - (FLEX_BLOCK - 1) < window)
    single = dlo == dhi
    full = ((j < i) & single[:, None] & single[None, :] & (dlo[:, None] == dlo[None, :])
            & ((i - j) * FLEX_BLOCK + (FLEX_BLOCK - 1) < window))

    def ordered(m):
        n = m.sum(-1, dtype=torch.int32)
        idx = m.to(torch.int8).argsort(dim=-1, descending=True, stable=True).to(torch.int32)
        return n[None, None].contiguous(), idx[None, None].contiguous()

    kn, ki = ordered(any_ & ~full)
    fn, fi = ordered(full)
    return BlockMask.from_kv_blocks(kn, ki, fn, fi, BLOCK_SIZE=FLEX_BLOCK, mask_mod=mask_mod), pos

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

def _e4m3(x, multiplier):
    return (x.float() * multiplier).clamp(-448., 448.).to(torch.float8_e4m3fn)


class BodyFP8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, activation_multiplier):
        # Fixed binary scales avoid an activation-wide reduction on every loop and replay.
        a = _e4m3(x, activation_multiplier)
        b = _e4m3(w, 256.)
        sa = torch.full((), 1. / activation_multiplier, device=x.device, dtype=torch.float32)
        sb = torch.full_like(sa, 1. / 256.)
        ctx.has_bias = bias is not None
        ctx.save_for_backward(x, w)
        return torch._scaled_mm(a, b.T, sa, sb, bias=bias, out_dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        return grad @ w, grad.T @ x, grad.sum(0) if ctx.has_bias else None, None


class Linear(nn.Linear):
    fp8_body = False
    fp8_activation_multiplier = 4.

    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        if self.fp8_body and x.is_cuda and x.dtype == torch.bfloat16 and x.numel() // x.size(-1) % 16 == 0:
            y = BodyFP8Matmul.apply(x.reshape(-1, x.size(-1)), self.weight.type_as(x),
                                    self.bias.type_as(x) if self.bias is not None else None, self.fp8_activation_multiplier)
            return y.view(*x.shape[:-1], self.out_features)
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x) if self.bias is not None else None)

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def stream_angles(self, pos):
        # Complex64 keeps both fp32 components in one materialized table under Inductor.
        theta = torch.outer(pos.double(), self.angular_freq.double()).float()
        return torch.polar(torch.ones_like(theta), theta)[None, :, None, :]

    def forward(self, x_BTHD: Tensor, pos: Tensor = None, angles: Tensor = None):
        if angles is None:
            if pos is None:
                pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
                theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
            else:   # large stream positions need fp64 multiplication before evaluating sin and cos in fp32
                theta = torch.outer(pos.double(), self.angular_freq.double()).float()[None, :, None, :]
            cos, sin = theta.cos(), theta.sin()
        else:
            cos, sin = angles.real, angles.imag
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

def head_gate(x: Tensor, w: Tensor, heads: int) -> Tensor:
    """Per-head gate on the value side input, initialized to one."""
    n = w.numel() // heads
    return 2 * torch.sigmoid(F.linear(x[..., :n], w.view(heads, n).type_as(x))).unsqueeze(-1)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128, num_heads=0):
        super().__init__()
        self.num_heads = num_heads or dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)
        self.ve_gate = None

    def forward(self, x: Tensor, actx=None, ve: Tensor = None):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        if self.ve_gate is not None and ve is not None:
            ve = ve.view_as(v) * head_gate(x, self.ve_gate, self.num_heads)
        if ve is not None:   # token-id value embedding (SIDE_TARGET=value|both)
            v = v + ve.view_as(v)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if actx is None:     # upstream: causal within each 1024-token row
            q, k = self.rotary(q), self.rotary(k)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        else:                # stream: the B rows are one sequence of B*T tokens, block-sparse mask
            block_mask, pos = actx[:2]
            angles = actx[2] if len(actx) == 3 else None
            q, k, v = (t.reshape(1, B * T, self.num_heads, self.head_dim) for t in (q, k, v))
            q, k = self.rotary(q, pos, angles), self.rotary(k, pos, angles)
            y = flex_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                               block_mask=block_mask, scale=0.12).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 0):
        super().__init__()
        hdim = hidden or 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, head_dim=128, num_heads=0, hidden=0):
        super().__init__()
        self.attn = CausalSelfAttention(dim, head_dim, num_heads)
        self.mlp = MLP(dim, hidden)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, actx=None, ve: Tensor = None):
        x = x + self.attn(self.norm1(x), actx, ve)
        x = x + self.mlp(self.norm2(x))
        return x

class StageBody(nn.Module):
    """(twin) The blocks of one stage (STAGE_LAYERS[s]), applied STAGE_LOOPS[s] times with shared weights. Loop
    iteration k > 0 optionally starts with an RMSNorm (own gains, LOOP_NORM) and/or adds a_k * (stage input)
    (LOOP_INJECT, a_k init 1)."""
    def __init__(self, layers, loops=1, inject=False, loop_norm=False, dim=1024):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.loops = loops
        self.loop_norms = nn.ModuleList([RMSNorm(dim) for _ in range(loops - 1)]) if loop_norm and loops > 1 else None
        self.loop_inject = nn.Parameter(torch.ones(loops - 1)) if inject and loops > 1 else None

    def forward(self, x: Tensor, actx=None, ve: Tensor = None):
        if FAST_ROPE and actx is not None:
            contexts = [(*actx, layer.attn.rotary.stream_angles(actx[1])) for layer in self.layers]
        else:
            contexts = [actx] * len(self.layers)
        h = x
        for it in range(self.loops):
            if it > 0:
                if self.loop_norms is not None:
                    h = self.loop_norms[it - 1](h)
                if self.loop_inject is not None:
                    h = h + self.loop_inject[it - 1].type_as(h) * x
            for layer, ctx in zip(self.layers, contexts):
                h = layer(h, ctx, ve)
            if LOOP_LAMBDA is not None and self.loops > 1:   # LOOP_WEIGHT=geom (twin: beta = 1 - lam, h - beta (h - x))
                h = h - (1.0 - LOOP_LAMBDA) * (h - x)
        return h

_RAND_TABLES = {}

def seeded_token_table(dim: int, device) -> Tensor:
    """(twin) Free (non-parameter) 50304 x dim N(0,1) bf16 table from SIDE_SEED."""
    key = (dim, str(device))
    if key not in _RAND_TABLES:
        g = torch.Generator(device="cpu").manual_seed(mcfg["SIDE_SEED"] + dim)
        _RAND_TABLES[key] = torch.randn(50304, dim, generator=g, device="cpu").to(device=device, dtype=torch.bfloat16)
    return _RAND_TABLES[key]

class SideInput(nn.Module):
    """(twin, verbatim) Token-id side input of width d_out from the stage's token ids.
    rand: g * R[ids], R a seeded buffer (free), g a learned per-dim gain (init 0).
    lowrank: P[ids] @ U^T, P 50304 x r (bf16, AdamW lr LR_SIDE; counts toward the cap, not the body),
    U d_out x r (Muon; body of its stage, init 0)."""
    def __init__(self, kind: str, d_out: int, rank: int):
        super().__init__()
        self.kind = kind
        if kind == "rand":
            self.register_buffer("table", seeded_token_table(d_out, torch.get_default_device()), persistent=False)
            self.side_gain = nn.Parameter(torch.zeros(d_out))
        else:
            self.side_table = nn.Parameter(torch.empty(50304, rank, dtype=torch.bfloat16))
            self.side_up = nn.Parameter(torch.empty(d_out, rank))

    def forward(self, ids: Tensor):
        if self.kind == "rand":
            t = self.table[ids]
            return t * self.side_gain.type_as(t)
        t = self.side_table[ids]
        return F.linear(t, self.side_up.type_as(t))

# ---- (twin feat/arch5 @f09a06c, verbatim: PtrHead, ptr_probs, LmStats, ptr_loss, largest_divisor_leq) ----
class PtrHead(nn.Module):
    """(twin feat/arch5, verbatim) copy pointer (CPLM, modded-nanogpt PR#379), parameters only; lives on the last stage.
    One attention head of width d over the final normed hidden state plus a learned sink key."""
    def __init__(self, dim: int, d: int):
        super().__init__()
        d = d * A5["PTR_HEADS"]
        self.ptr_q = Linear(dim, d)
        self.ptr_k = Linear(dim, d)
        self.ptr_k2 = Linear(dim, d) if A5["PTR_KEY2"] else None
        self.ptr_sink = nn.Parameter(torch.empty(d))
        self.ptr_gain = nn.Parameter(torch.ones(1))            # query gain (temperature) after the RMS norm
        self.ptr_gate = nn.Parameter(torch.zeros(dim + 1)) if A5["PTR_GATE"] == "ext" else None
        self.ptr_sink_b = nn.Parameter(torch.zeros(1)) if A5["PTR_GATE"] == "one" else None
        # validation diagnostics, summed over counted tokens: count, nll, LM-only nll, a, a_sink, copy share of p(y)
        self.register_buffer("diag", torch.zeros(6, dtype=torch.float32), persistent=False)

def ptr_probs(q: Tensor, k: Tensor, sink_s: Tensor, tok: Tensor, tgt: Tensor, doc: Tensor, L: int, self_ok: bool,
              heads: int = 1, maxback: int = 0):
    """Copy-sink pointer probabilities on a flat stream of N = nb * L positions (reference form of PR#379's
    copy_sink_probs). q, k: [N, d] fp32; sink_s: [N] sink scores; tok: [N] source token at each position; tgt: [N]
    targets; doc: [N] document index (non-decreasing; a new index at every stream start). Query i attends to positions
    j < i (j <= i with self_ok) of its own document inside key blocks b-1 and b (lookback L..2L) plus the sink.
    heads > 1: q, k are [N, heads * d] and the score of source j is logsumexp over heads of q_h . k_h / sqrt(d).
    Returns p_copy[i] = sum_j attn[i, j] [tok[j] == tgt[i]] and a_sink[i]."""
    N, d = q.shape
    nb = N // L
    dev = q.device
    scale = (d // heads) ** -0.5
    kb = k.view(nb, L, d)
    kk = torch.cat([torch.cat([kb.new_zeros(1, L, d), kb[:-1]]), kb], dim=1)            # [nb, 2L, d]
    doc_k = torch.cat([doc.new_full((L,), -1), doc]).unfold(0, 2 * L, L)                # [nb, 2L]
    tok_k = torch.cat([tok.new_full((L,), -1), tok]).unfold(0, 2 * L, L)
    qpos = torch.arange(L, device=dev)[:, None] + L                                     # query position in its window
    kpos = torch.arange(2 * L, device=dev)[None, :]
    causal = (kpos <= qpos) if self_ok else (kpos < qpos)
    if maxback > 0:
        causal = causal & (qpos - kpos <= maxback)
    qb, docq, tgtq, sinkb = q.view(nb, L, d), doc.view(nb, L, 1), tgt.view(nb, L, 1), sink_s.view(nb, L)
    step = max(1, (1 << 27) // (2 * L * L * heads))    # blocks per pass: bounds the [*, L, 2L] score tensor (eval band 8192)
    pc, sk = [], []
    for b in range(0, nb, step):
        e_ = slice(b, b + step)
        if heads == 1:
            scores = torch.bmm(qb[e_], kk[e_].transpose(1, 2)) * scale                  # [*, L, 2L]
        else:
            qh = qb[e_].reshape(-1, L, heads, d // heads).transpose(1, 2)               # [*, H, L, d]
            kh = kk[e_].reshape(-1, 2 * L, heads, d // heads).permute(0, 2, 3, 1)       # [*, H, d, 2L]
            scores = ((qh @ kh) * scale).logsumexp(dim=1)
        valid = causal[None] & (doc_k[e_, None, :] == docq[e_])
        match = valid & (tok_k[e_, None, :] == tgtq[e_])
        scores = scores.masked_fill(~valid, float("-inf"))
        m = torch.maximum(scores.amax(dim=-1), sinkb[e_]).detach()
        e = torch.exp(scores - m[..., None])
        e_sink = torch.exp(sinkb[e_] - m)
        Z = e.sum(dim=-1) + e_sink
        pc.append((e * match).sum(dim=-1) / Z)
        sk.append(e_sink / Z)
    return torch.cat(pc).view(N), torch.cat(sk).view(N)

class SoftcapStats(torch.autograd.Function):
    """Reduce raw head outputs and save only the bf16 projection and per-token statistics."""
    @staticmethod
    def forward(ctx, raw, idx, skip):
        x = raw.float()
        z = 15 * x * (x.square() + 225).rsqrt()
        selected = z.gather(1, idx)
        if skip >= 0:
            lse = torch.logaddexp(z[:, :skip].logsumexp(-1), z[:, skip + 1:].logsumexp(-1))
        else:
            lse = z.logsumexp(-1)
        ctx.save_for_backward(raw, idx, lse)
        ctx.skip = skip
        return lse, selected

    @staticmethod
    def backward(ctx, g_lse, g_selected):
        raw, idx, lse = ctx.saved_tensors
        x = raw.float()
        inv = (x.square() + 225).rsqrt()
        z = 15 * x * inv
        cols = torch.arange(x.size(-1), device=x.device)
        dz = (z - lse[:, None]).exp() * g_lse[:, None]
        if ctx.skip >= 0:
            dz = torch.where(cols == ctx.skip, 0., dz)
        # One target column, plus the gate slot for PTR_GATE=slot. Sum both for duplicate indices.
        for j in range(idx.size(1)):
            dz = dz + torch.where(cols == idx[:, j:j+1], g_selected[:, j:j+1], 0.)
        # Preserve the fp32 operation order of autograd through the original softcap.
        grad = (dz * inv) * 15 + (-0.5 * (dz * (15 * x)) * inv.pow(3)) * (2 * x)
        return grad.to(raw.dtype), None, None


class LmStats(torch.autograd.Function):
    """One-pass LM statistics for the pointer mixture: from soft-capped logits z [N, V] returns lse [N] = logsumexp
    over the rows v != skip (skip < 0: all rows) and zg [N, M] = z[n, idx[n, m]]. Backward writes ONE [N, V] tensor:
    dz[n, v] = g_lse[n] softmax_noskip(z)[n, v] + sum_m g_zg[n, m] [v == idx[n, m]] (the torch-op form of PR#379's
    fused softcap-lse-gather kernel); plain autograd keeps ~4 such tensors alive for the same loss."""
    @staticmethod
    def forward(ctx, z: Tensor, idx: Tensor, skip: int):
        if skip >= 0:   # two views, no copy: exact (no 1 - p cancellation)
            lse = torch.logaddexp(z[:, :skip].logsumexp(-1), z[:, skip + 1:].logsumexp(-1))
        else:
            lse = z.logsumexp(-1)
        ctx.save_for_backward(z, idx, lse)
        ctx.skip = skip
        return lse, z.gather(1, idx)

    @staticmethod
    def backward(ctx, g_lse, g_zg):
        z, idx, lse = ctx.saved_tensors
        g = z - lse[:, None]
        g.exp_()
        if g_lse is None:
            g.zero_()
        else:
            g.mul_(g_lse[:, None])
            if ctx.skip >= 0:
                g[:, ctx.skip] = 0
        if g_zg is not None:
            g.scatter_add_(1, idx, g_zg.to(g.dtype))
        return g, None, None

def _head_chunk(proj, h: Tensor, idx: Tensor, skip: int):
    return SoftcapStats.apply(proj(h).flatten(0, 1), idx, skip)

_HEAD_CHUNK = []

# Outside the stage graph, one compiled graph per chunk: unrolled inside the stage graph, Inductor fuses the per-chunk
# gathers into one kernel and keeps every chunk's [rows * 1024, V] head output alive at once.
@torch.compiler.disable
def head_stats_rows(proj, hn: Tensor, idx: Tensor, skip: int, rows: int):
    """(VAL_HEAD_ROWS, no-grad only) SoftcapStats of proj(hn) computed over chunks of `rows` rows of hn [R, T, d], so
    only one chunk's [rows * T, V] head outputs are alive at a time. Per-position results equal the unchunked ones."""
    assert not torch.is_grad_enabled()
    if not _HEAD_CHUNK:
        _HEAD_CHUNK.append(torch.compile(_head_chunk, dynamic=False) if PIPE_COMPILE else _head_chunk)
    T = hn.size(1)
    lse, sel = [], []
    for r0 in range(0, hn.size(0), rows):
        a, b = r0 * T, min(hn.size(0), r0 + rows) * T
        l_, s_ = _HEAD_CHUNK[0](proj, hn[r0:r0 + rows], idx[a:b], skip)
        lse.append(l_)
        sel.append(s_)
    return torch.cat(lse), torch.cat(sel)

def ptr_loss(ptr: PtrHead, hn: Tensor, logits: Tensor, targets: Tensor, ids: Tensor, stream_rows: int, mtp_w,
             shard_start=None, raw_logits=False, head=None):
    """Per-chunk SUM of -log p(y) under the copy-pointer mixture (targets -100 are skipped). hn: final normed hidden
    state [rows, 1024, d]; logits: softcapped fp32 [rows, 1024, 50304]; ids: this chunk's input tokens. The mixture
    sums to 1 over the vocabulary: the LM side carries 1 - a (1 - a_sink), the pointer side a (1 - a_sink).
    head=(proj, rows) (VAL_HEAD_ROWS, no-grad): logits is None; the raw head outputs are made by head_stats_rows."""
    rows, T = ids.shape
    N = rows * T
    grad = torch.is_grad_enabled()
    if A5["PTR_SCOPE"] == "row":   # every row is its own stream for the pointer
        stream_rows = 0
    band_rows = (A5["PTR_BAND"] if grad else A5["PTR_EVAL_BAND"]) // SEQ_LEN
    L = SEQ_LEN * largest_divisor_leq(rows, max(1, min(band_rows, stream_rows or 1)))
    flat_ids = ids.reshape(-1)
    pos = torch.arange(N, device=ids.device)
    start = pos % ((stream_rows or 1) * SEQ_LEN) == 0
    if shard_start is not None:
        start = start | (pos == shard_start)
    doc = ((flat_ids == EOT_TOKEN) | start).to(torch.int32).cumsum(0)
    h = hn.reshape(N, -1)
    q, k = ptr.ptr_q(h), ptr.ptr_k(h)
    if ptr.ptr_k2 is not None:   # h_{j-1}, zero at stream and document starts (h_{j-1} belongs to another document)
        hp = torch.cat([h.new_zeros(1, h.size(1)), h[:-1]]).masked_fill((start | (flat_ids == EOT_TOKEN))[:, None], 0.0)
        k = k + ptr.ptr_k2(hp)
    H = A5["PTR_HEADS"]
    if H == 1:
        q = F.rms_norm(q.float(), (q.size(-1),)) * ptr.ptr_gain
        k = F.rms_norm(k.float(), (k.size(-1),))
        sink_s = (q @ ptr.ptr_sink.float()) * q.size(-1) ** -0.5
    else:        # per-head RMS norm; the sink competes with every head through its own per-head key
        dh = q.size(-1) // H
        q = (F.rms_norm(q.float().view(N, H, dh), (dh,)) * ptr.ptr_gain)
        k = F.rms_norm(k.float().view(N, H, dh), (dh,)).reshape(N, H * dh)
        sink_s = ((q * ptr.ptr_sink.float().view(H, dh)).sum(-1) * dh ** -0.5).logsumexp(-1)
        q = q.reshape(N, H * dh)
    if ptr.ptr_sink_b is not None:
        sink_s = sink_s + ptr.ptr_sink_b
    tg = targets.reshape(-1)
    p_copy, a_sink = ptr_probs(q, k, sink_s, flat_ids.long(), tg, doc, L, A5["PTR_SELF"], H, A5["PTR_MAXBACK"])
    if head is not None:
        assert mtp_w is None and not grad
        stats = lambda _flat, idx, skip: head_stats_rows(head[0], hn, idx, skip, head[1])
        flat = None
    else:
        flat = logits.view(N, -1)
        stats = SoftcapStats.apply if raw_logits else LmStats.apply
    ok = tg >= 0
    if A5["PTR_GATE"] == "slot":
        # LM renormalised over the rows other than the slot: logsumexp without the slot row, so neither 1 - a nor the
        # renormalisation is computed by cancellation (exact for a -> 1)
        gidx = torch.stack([tg.clamp_min(0), torch.full_like(tg, PTR_SLOT)], dim=1)
        lse, zg = stats(flat, gidx, PTR_SLOT)
        zy = zg[:, 0]
        dz = zg[:, 1] - lse
        alpha = torch.sigmoid(dz)
        p_lm = torch.exp(zy - lse)
        p = p_lm * (torch.sigmoid(-dz) + alpha * a_sink) + alpha * p_copy
    elif A5["PTR_GATE"] == "ext":
        lse, zg = stats(flat, tg.clamp_min(0)[:, None], -1)
        p_lm = torch.exp(zg[:, 0] - lse)
        g = ptr.ptr_gate
        alpha = torch.sigmoid(F.linear(h, g[None, :-1].type_as(h)).squeeze(-1).float() + g[-1])
        p = p_lm * (1.0 - alpha + alpha * a_sink) + alpha * p_copy
    else:
        lse, zg = stats(flat, tg.clamp_min(0)[:, None], -1)
        p_lm = torch.exp(zg[:, 0] - lse)
        alpha = torch.ones_like(a_sink)
        p = p_lm * a_sink + p_copy
    nll = -torch.log(p.clamp_min(1e-30))
    loss = torch.where(ok, nll, torch.zeros_like(nll)).sum()
    if not grad:
        okf = ok.float()
        ptr.diag.add_(torch.stack([okf.sum(), loss, (-torch.log(p_lm.clamp_min(1e-30)) * okf).sum(), (alpha * okf).sum(),
                                   (a_sink * okf).sum(), (alpha * p_copy / p.clamp_min(1e-30) * okf).sum()]))
    if mtp_w is not None:        # MTP offsets keep the plain softmax CE (as mtp_loss)
        if raw_logits:
            flat = 15 * flat.float() * (flat.float().square() + 225).rsqrt()
        aux = torch.zeros((), device=logits.device, dtype=flat.dtype)
        for j in range(1, mtp_w.numel() + 1):
            tk = F.pad(targets[:, j:], (0, j), value=-100)
            aux = aux + mtp_w[j - 1] * F.cross_entropy(flat, tk.reshape(-1), reduction="sum")
        loss = loss + (aux - aux.detach())
    return loss

def ptr_diag_line(ptr: PtrHead, step) -> str:
    """(twin validate) pointer diagnostics of the scored val pass, means over the counted tokens."""
    dg = ptr.diag
    n_ = dg[0].item()
    return (f"step:{step} ptr_diag nll:{dg[1].item() / n_:.5f} lm_nll:{dg[2].item() / n_:.5f} alpha:{dg[3].item() / n_:.4f}"
            f" a_sink:{dg[4].item() / n_:.4f} copy_share:{dg[5].item() / n_:.4f} gain:{ptr.ptr_gain.item():.3f}")

def largest_divisor_leq(n: int, cap: int) -> int:
    for c in range(min(n, cap), 0, -1):
        if n % c == 0:
            return c
    return 1

def init_model_extra(name: str, w: Tensor) -> bool:
    """(twin) Init of the parameters the upstream init rule does not know; False = use the upstream rule."""
    # (twin feat/arch5, verbatim but for the seed lookup) zero / constant inits draw nothing from the RNG; the pointer's
    # random init uses its own generator (the twin's SEED env knob, default 0; this file's init is otherwise unseeded),
    # so every pre-existing parameter draws from the same RNG stream as in a run without PTR
    if "ptr_" in name:
        if name.endswith("ptr_gain"):
            w.fill_(1.0)
        elif name.endswith("ptr_sink_b"):
            w.fill_(A5["PTR_SINK_INIT"])
        elif name.endswith("ptr_gate"):
            w.zero_()
            w[-1] = math.log(A5["PTR_GATE_INIT"] / (1 - A5["PTR_GATE_INIT"]))
        elif name.endswith("bias"):
            w.zero_()
        else:   # ptr_q / ptr_k / ptr_k2 weights (upstream's linear std) and the sink key
            g = torch.Generator(device="cpu").manual_seed(_env("SEED", 0, int) + 7919 + sum(map(ord, name)))
            std = (w.size(-1) // A5["PTR_HEADS"]) ** -0.5 if w.ndim == 1 else 0.33 ** 0.5 / w.size(-1) ** 0.5
            w.copy_(torch.randn(w.shape, generator=g) * std)
        return True
    if name.endswith(("side_gain", "side_up", ".ve_gate")):
        w.zero_()
    elif name.endswith("side_table"):
        w.normal_()
    elif name.endswith("loop_inject"):
        w.fill_(1.0)
    else:
        return False
    return True

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        # num_layers is kept for the upstream signature; the layout comes from STAGE_LAYERS / STAGE_LOOPS
        self.model_dim = model_dim
        r_emb = mcfg["EMBED_RANK"]
        self.embed = nn.Embedding(vocab_size, r_emb or model_dim).bfloat16()
        self.tok_up = Linear(r_emb, model_dim) if r_emb else None
        self.bodies = nn.ModuleList([
            StageBody([Block(model_dim, mcfg["HEAD_DIM"], mcfg["NUM_HEADS"], mcfg["MLP_HIDDEN"]) for _ in range(n)], r,
                      mcfg["LOOP_INJECT"], mcfg["LOOP_NORM"], model_dim)
            for n, r in zip(STAGE_LAYERS, STAGE_LOOPS)])
        self.proj = Linear(model_dim, vocab_size)
        if not mcfg["HEAD_BIAS"]:
            self.proj.bias = None
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)
        if mcfg["SIDE"] != "none":   # (twin) token-id side inputs, one module per stage
            hdim = self.bodies[0].layers[0].attn.num_heads * mcfg["HEAD_DIM"]
            side = lambda d: SideInput(mcfg["SIDE"], d, mcfg["SIDE_RANK"])
            self.side_resid = nn.ModuleList([side(model_dim) if s in SIDE_STAGES and mcfg["SIDE_TARGET"] != "value"
                                             else nn.Identity() for s in range(NUM_STAGES)])
            self.side_value = nn.ModuleList([side(hdim) if s in SIDE_STAGES and mcfg["SIDE_TARGET"] != "resid"
                                             else nn.Identity() for s in range(NUM_STAGES)])
            if mcfg["VE_GATE"]:
                for body, value in zip(self.bodies, self.side_value):
                    if isinstance(value, SideInput):
                        for block in body.layers:
                            block.attn.ve_gate = nn.Parameter(torch.zeros(block.attn.num_heads * mcfg["VE_GATE"]))
        self.ptr = PtrHead(model_dim, A5["PTR_DIM"]) if A5["PTR"] else None   # (twin feat/arch5) copy pointer
        # boundary codec parameters of all 8 stages (each stage module takes its own; counted by the cap)
        if CODEC_ON:
            self.codec = nn.ModuleList([StageCodec(s, 8) for s in range(8)])

    @property
    def blocks(self):   # flat list of unique blocks (upstream name)
        return [b for body in self.bodies for b in body.layers]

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

# ---- boundary codec, ported verbatim from twin/train_twin.py (branch integration) ----
# ---- codec knobs (one contiguous block; default = identity, i.e. the uncompressed baseline) ----
CODEC = dict(
    CODEC=_env("CODEC", "identity"),               # identity | lowrank
    K=_env("CODEC_K", 32, int),                    # coordinates per token on the wire
    PROJ=_env("CODEC_PROJ", "fixed"),              # fixed: seed-derived orthonormal U shared by all boundaries
                                                   # learned: untied encoder (sender) / decoder (receiver), init U / U^T
    ORTHO=_env("CODEC_ORTHO", True, bool),         # learned: retract the encoder to orthonormal columns after each update
    LR=_env("CODEC_LR", 0.0025, float),            # Muon LR of learned encoder/decoder/anchor map (MAPL: 0.1 x Muon LR)
    ANCHOR=_env("CODEC_ANCHOR", "fixed"),          # none | fixed (seed table V x d, learned per-stage gain, injected at
                                                   # stage 0 like SSN) | learned (per-stage V x r table @ r x d map, MAPL)
    ANCHOR_R=_env("CODEC_ANCHOR_R", 16, int),      # learned anchor rank r (8 x 50304 x r params)
    ANCHOR_MAP=_env("CODEC_ANCHOR_MAP", "fixed"),  # learned anchor: r x d map fixed (seed, MAPL) | learned (Muon)
    LR_ANCHOR=_env("CODEC_LR_ANCHOR", 0.1, float), # AdamW LR of the learned anchor tables
    IDS=_env("CODEC_IDS", "wire"),                 # token ids: wire (2 B/token in-band, forward) | local (rule-dependent)
    FWD_BITS=_env("CODEC_FWD_BITS", "none"),       # none (bf16) | 1..8 bits per coordinate, forward leg
    BWD_BITS=_env("CODEC_BWD_BITS", "none"),       # same, gradient leg
    FWD_ROUND=_env("CODEC_FWD_ROUND", "dither"),   # rtn | sr (stochastic rounding) | dither (subtractive, shared seed)
    BWD_ROUND=_env("CODEC_BWD_ROUND", "dither"),
    FWD_CLIP=_env("CODEC_FWD_CLIP", "absmax"),     # absmax (no clipping; safe default) | auto (Gaussian MSE-optimal range
    BWD_CLIP=_env("CODEC_BWD_CLIP", "absmax"),     # x RMS: clips the rare energy-heavy tokens, use only with TSCALE) | <float>
    SCALE=_env("CODEC_SCALE", "channel"),          # channel: one bf16 step per channel per message (header)
                                                   # row: one per channel per row (sequence) of the message
    MSG_ROWS=_env("CODEC_MSG_ROWS", 0, int),       # rows of one real message as seen by this process (0 = whole
                                                   # tensor); the twin sets it to 512/M/G, the pipeline to mbs
    SEED=_env("CODEC_SEED", 1337, int),            # seed of the fixed basis / anchor table / anchor maps
    ENTROPY=_env("CODEC_ENTROPY", False, bool),    # accumulate symbol histograms -> ideal entropy-coder estimate
    CAP=_env("CODEC_CAP", "strict"),               # strict: assert total params <= 203,828,352 | warn: print overage
    ESCAPE=_env("CODEC_ESCAPE", 0, int),           # per row, the n tokens of largest norm travel raw (bf16 + 2 B index)
                                                   # and are excluded from the scale statistics (outlier / sink tokens)
    TSCALE=_env("CODEC_TSCALE", "none"),           # per-token log2 scale byte (1/4-octave grid): none | fwd | bwd | both
    DIAG=_env("CODEC_DIAG", False, bool),          # accumulate quantiser diagnostics, printed at every val
    AE=_env("CODEC_AE", 0, int),                   # >0: ResBM-style nonlinear paths of this hidden width added to the
                                                   # linear ones: z += W2 relu^2(W1 rmsnorm(x-a)), x^ += W4 relu^2(W3 rmsnorm(z));
                                                   # W2, W4 start at 0 (= the linear codec)
    AE_LR=_env("CODEC_AE_LR", 0.025, float),       # Muon LR of the AE matrices (blocks' LR)
    FWD_LEVELS=_env("CODEC_FWD_LEVELS", 0, int),   # feat/comp "tokmax" quantiser on this leg (0 = off: *_BITS path).
    BWD_LEVELS=_env("CODEC_BWD_LEVELS", 0, int),   # L uniform levels over +-(the token's own absmax): no clipping, no
                                                   # range wasted on the message-wide maximum; subtractive dither; the
                                                   # token scale is a 6-bit code on a 1/8-octave grid below the message
                                                   # maximum (rounded up); codes packed in mixed radix, ~log2(L) bits per
                                                   # coordinate (L need not be a power of two). Replaces *_BITS, *_CLIP,
                                                   # *_ROUND, TSCALE, SCALE and ESCAPE on that leg
    HUFF=_env("CODEC_HUFF", 0, int),               # feat/comp g > 0: lossless entropy coding of the *_BITS quantiser's
                                                   # output (codes and per-token scale bytes): per-frame Huffman tables,
                                                   # one per channel (code lengths <= 12 travel in the header), tokens
                                                   # in sync lanes of g tokens whose bit lengths travel too, so the
                                                   # receiver decodes all lanes in parallel. Training is unchanged bit
                                                   # for bit; only `used` shrinks. 0 = off
    GRAD_PROJ=_env("CODEC_GRAD_PROJ", 0, int),     # feat/comp diagnostic, K > 0 with CODEC=identity: the forward crosses
                                                   # every boundary untouched, the gradient is projected on a fixed
                                                   # K-dim subspace there (g <- g U U^T). Separates "the next stage sees
                                                   # too little" from "the previous stage learns from too little"
    COARSE=_env("CODEC_COARSE", ""),               # feat/comp screening knob, "Kc:f:b": the last Kc wire coordinates are
                                                   # quantised with f (forward) / b (backward) bits instead of *_BITS
                                                   # (their step is 2^(BITS - f) times wider; the frame keeps the wide
                                                   # code width, so read the real cost from CODEC_ENTROPY, not `used`)
    VAL_EXTRA=_env("CODEC_VAL_EXTRA", ""),         # feat/comp measurement: comma list of extra val passes, printed next
                                                   # to the normal one (which keeps the training codec): "noquant" = same
                                                   # projection, coordinates cross the boundary unquantised (bf16);
                                                   # "full" = no codec at all at val (the whole residual crosses).
                                                   # Late vals only (last quarter of the run and every 500th tick)
    HUFF_CHECK=_env("CODEC_HUFF_CHECK", False, bool),   # debug: every coded frame is decoded again by the sender and
                                                   # compared with the symbols it encoded (assert); costs one decode
    HUFF_FAST=_env("CODEC_HUFF_FAST", True, bool), # feat/comp-fast: CODEC_HUFF through fused Triton kernels (same bytes,
                                                   # same symbols); falls back to the torch path by itself where the
                                                   # kernels are unavailable (CPU, no Triton, failed self-test). 0 = torch path
    NGRAM=_env("CODEC_NGRAM", 0, int),             # fixed anchor only: also add free seed codes of the previous n tokens
                                                   # of the row (channel-permuted views of the same table, own gains)
)
CODEC_ON = CODEC["CODEC"] != "identity"
assert CODEC["CODEC"] in ("identity", "lowrank"), CODEC["CODEC"]
assert CODEC["PROJ"] in ("fixed", "learned") and CODEC["ANCHOR"] in ("none", "fixed", "learned")
assert CODEC["ANCHOR_MAP"] in ("fixed", "learned") and CODEC["IDS"] in ("wire", "local")
assert CODEC["SCALE"] in ("channel", "row") and CODEC["CAP"] in ("strict", "warn")
assert CODEC["FWD_ROUND"] in ("rtn", "sr", "dither") and CODEC["BWD_ROUND"] in ("rtn", "sr", "dither")
assert CODEC["TSCALE"] in ("none", "fwd", "bwd", "both") and CODEC["ESCAPE"] >= 0
CODEC_VOCAB, CODEC_DIM, CODEC_T = 50304, mcfg["MODEL_DIM"], 1024   # pipeline file: its model_dim (integration)

def codec_refresh():
    """Derived flags (call again after editing CODEC, e.g. in tests). Ids ride in-band only when a receiver
    needs them (anchors); with ANCHOR=none no ids are sent."""
    global CODEC_ON, CODEC_IDS_ON_WIRE, CODEC_LOCAL_IDS
    CODEC_ON = CODEC["CODEC"] != "identity"
    CODEC_IDS_ON_WIRE = CODEC_ON and CODEC["ANCHOR"] != "none" and CODEC["IDS"] == "wire"
    CODEC_LOCAL_IDS = CODEC_ON and CODEC["ANCHOR"] != "none" and CODEC["IDS"] == "local"
codec_refresh()
# MSE-optimal clipping half-range (x RMS) of a 2^b-level midrise uniform quantizer for a Gaussian (Max 1960;
# recomputed numerically 2026-11-23)
_GAUSS_CLIP = {1: 1.595, 2: 1.990, 3: 2.345, 4: 2.680, 5: 3.010, 6: 3.330, 7: 3.640, 8: 3.940}

def _tscale(backward: bool) -> bool:
    return CODEC["TSCALE"] in ("both", "bwd" if backward else "fwd")

def _leg(backward: bool):
    """(bits or None, rounding, clip) of one leg."""
    b = CODEC["BWD_BITS" if backward else "FWD_BITS"]
    bits = None if str(b).lower() in ("none", "bf16", "16", "0") else int(b)
    assert bits is None or 1 <= bits <= 8, b
    return bits, CODEC["BWD_ROUND" if backward else "FWD_ROUND"], CODEC["BWD_CLIP" if backward else "FWD_CLIP"]

_VALM = ["codec"]    # twin-only switch (CODEC_VAL_EXTRA); constant in the pipeline

def _levels(backward: bool) -> int:
    lev = CODEC["BWD_LEVELS" if backward else "FWD_LEVELS"]
    assert lev == 0 or 2 <= lev <= 4096, lev
    return lev if _VALM[0] == "codec" else 0

_RADIX_PLANS = {}

def _radix_plan(lev: int, K: int):
    """Mixed-radix packing of K base-`lev` digits: (g, bits_g, rem, bits_rem) -- g digits share one bits_g-bit
    integer (lev^g <= 2^bits_g <= 2^62), the K mod g left-over digits share one bits_rem-bit integer. g is the
    group size with the fewest bits per token."""
    key = (lev, K)
    if key not in _RADIX_PLANS:
        best = None
        for g in range(1, min(K, 16) + 1):
            bg = (lev ** g - 1).bit_length()
            if bg > 62:
                break
            rem = K % g
            brem = (lev ** rem - 1).bit_length() if rem else 0
            tot = (K // g) * bg + brem
            if best is None or tot < best[0]:
                best = (tot, g, bg, rem, brem)
        _RADIX_PLANS[key] = best[1:]
    return _RADIX_PLANS[key]

def codec_wire_dim(d: int = CODEC_DIM) -> int:
    """Last dim of encode's output: K coordinates (+1 bf16 slot carrying the uint16 token id)."""
    return CODEC["K"] + int(CODEC_IDS_ON_WIRE) if CODEC_ON else d

def codec_layout(rows: int, backward: bool, T: int = CODEC_T) -> dict:
    """Byte layout of ONE message frame of `rows` sequences: [seed][scales][tscale][esc_idx][esc_val][codes][ids].
    Pure function of the shape and the knobs, so sender and receiver agree without sending lengths.
    total = billed `used`."""
    K = CODEC["K"]
    lev = _levels(backward)
    if lev:
        g, bg, rem, brem = _radix_plan(lev, K)
        ntok = rows * T
        L = dict(seed=4, scales=4, tscale=(6 * ntok + 7) // 8, esc_idx=0, esc_val=0,
                 codes=(ntok * (K // g) * bg + 7) // 8 + (ntok * brem + 7) // 8)
        L["ids"] = 2 * rows * T if (CODEC_IDS_ON_WIRE and not backward) else 0
        L["total"] = sum(L.values())
        return L
    bits, rnd, _ = _leg(backward)
    n = rows * T * K
    if bits is None:
        L = dict(seed=0, scales=0, tscale=0, esc_idx=0, esc_val=0, codes=2 * n)
    else:
        groups = 1 if CODEC["SCALE"] == "channel" else rows
        e = CODEC["ESCAPE"]
        L = dict(seed=4 if rnd == "dither" else 0, scales=2 * groups * K, tscale=rows * T if _tscale(backward) else 0,
                 esc_idx=2 * rows * e, esc_val=2 * rows * e * K, codes=(n * bits + 7) // 8)
    L["ids"] = 2 * rows * T if (CODEC_IDS_ON_WIRE and not backward) else 0
    if _huff(backward):   # variable-length frame: this is its capacity; the billed size is the measured `used`
        assert bits is not None and CODEC["ESCAPE"] == 0, "CODEC_HUFF codes the *_BITS quantiser (no ESCAPE)"
        L["huff"] = 8      # frame length (4) + body flag (1) + slack; the coded body never exceeds the plain one
    L["total"] = sum(L.values())
    return L

def _huff(backward: bool) -> bool:
    return CODEC["HUFF"] > 0 and not _levels(backward) and _leg(backward)[0] is not None

def codec_message_bytes(rows: int, backward: bool) -> int:
    """`used` bytes the frozen meter bills for one real message of `rows` sequences (excl. the 8-byte count)."""
    if not CODEC_ON:
        return rows * CODEC_T * CODEC_DIM * 2
    return codec_layout(rows, backward)["total"]

def _frame_rows(rows: int) -> int:
    m = CODEC["MSG_ROWS"]
    return rows if m <= 0 else math.gcd(rows, m)

def codec_payload_shape(rows: int) -> tuple[int, int]:
    """Fixed payload container [rows, E] bf16, identical on both legs (the gradient of the payload must have
    the payload's shape); declare it to NCCL / PipelineStage as the stage output example."""
    fr = _frame_rows(rows)
    nbytes = (rows // fr) * max(codec_layout(fr, False)["total"], codec_layout(fr, True)["total"])
    return rows, -(-nbytes // (2 * rows))

# ---- seed-derived constants (free: not parameters, identical on every rank, like SSN's U / fixed) ----
_CC = {}

def codec_setup(device):
    if not CODEC_ON or _CC:
        return
    gen = torch.Generator().manual_seed(CODEC["SEED"])          # CPU: identical on every rank
    _CC["U"] = torch.linalg.qr(torch.randn(CODEC_DIM, CODEC["K"], generator=gen))[0].to(device)
    if CODEC["ANCHOR"] == "fixed":
        _CC["A"] = torch.randn(CODEC_VOCAB, CODEC_DIM, generator=gen).to(torch.bfloat16).to(device)
        _CC["perm"] = [torch.randperm(CODEC_DIM, generator=gen).to(device) for _ in range(CODEC["NGRAM"])]
    if CODEC["ANCHOR"] == "learned":   # per-stage r x d map with orthonormal rows (MAPL's frozen P_p)
        _CC["P"] = [torch.linalg.qr(torch.randn(CODEC_DIM, CODEC["ANCHOR_R"], generator=gen))[0].T.contiguous()
                    .to(device) for _ in range(NUM_STAGES)]

class StageCodec(nn.Module):
    """A stage's codec parameters: encoder (outbound boundary), decoder (inbound boundary) and the stage's
    anchor (added on receive, subtracted on send, as MAPL's per-stage E_p). Parameter names start with
    `codec.`; their init is init_codec, not upstream's init rule."""
    def __init__(self, stage_index: int, num_stages: int):
        super().__init__()
        self.stage_index = stage_index
        K, d, r = CODEC["K"], CODEC_DIM, CODEC["ANCHOR_R"]
        learned = CODEC["PROJ"] == "learned"
        has_out, has_in = stage_index < num_stages - 1, stage_index > 0
        self.enc = nn.Parameter(torch.empty(d, K)) if learned and has_out else None
        self.dec = nn.Parameter(torch.empty(K, d)) if learned and has_in else None
        self.anchor_table = nn.Parameter(torch.empty(CODEC_VOCAB, r)) if CODEC["ANCHOR"] == "learned" else None
        self.anchor_map = (nn.Parameter(torch.empty(r, d)) if CODEC["ANCHOR"] == "learned"
                           and CODEC["ANCHOR_MAP"] == "learned" else None)
        self.anchor_gain = nn.Parameter(torch.ones(1 + CODEC["NGRAM"])) if CODEC["ANCHOR"] == "fixed" else None
        h = CODEC["AE"]
        self.ae_w1 = nn.Parameter(torch.empty(d, h)) if h and has_out else None
        self.ae_w2 = nn.Parameter(torch.empty(h, K)) if h and has_out else None
        self.ae_w3 = nn.Parameter(torch.empty(K, h)) if h and has_in else None
        self.ae_w4 = nn.Parameter(torch.empty(h, d)) if h and has_in else None

@torch.no_grad()
def init_codec(stages):
    for st in stages:
        c = getattr(st, "codec", None)
        if c is None:
            continue
        if c.enc is not None:
            c.enc.copy_(_CC["U"])
        if c.dec is not None:
            c.dec.copy_(_CC["U"].T)
        if c.anchor_table is not None:
            c.anchor_table.zero_()       # starts as "no anchor"; the table learns, the map is orthonormal
        if c.anchor_map is not None:
            c.anchor_map.copy_(_CC["P"][c.stage_index])
        for w in (c.ae_w1, c.ae_w3):
            if w is not None:
                w.normal_(std=0.33**0.5 / w.size(0)**0.5)
        for w in (c.ae_w2, c.ae_w4):
            if w is not None:
                w.zero_()
        if c.anchor_gain is not None:
            c.anchor_gain.fill_(1.0)

def codec_params(module: nn.Module) -> list:
    return [p for n, p in module.named_parameters() if n.startswith("codec.")]

def _anchor(c: StageCodec, tokens: Tensor, like: Tensor):
    if CODEC["ANCHOR"] == "fixed":
        g = c.anchor_gain.type_as(like)
        a = F.embedding(tokens, _CC["A"]).type_as(like) * g[0]
        for k in range(1, CODEC["NGRAM"] + 1):   # code of token t-k (same row; zero for the first k positions)
            prev = F.embedding(tokens[:, :-k], _CC["A"])[..., _CC["perm"][k - 1]].type_as(like)
            a = a + F.pad(prev, (0, 0, k, 0)) * g[k]
        return a
    if CODEC["ANCHOR"] == "learned":
        m = c.anchor_map if c.anchor_map is not None else _CC["P"][c.stage_index]
        return F.embedding(tokens, c.anchor_table).type_as(like) @ m.type_as(like)
    return None

@torch.compiler.disable
def _codec_inject(x: Tensor, tokens: Tensor, c: StageCodec) -> Tensor:
    return x + _anchor(c, tokens, x)

def codec_inject(x: Tensor, tokens: Tensor, c) -> Tensor:
    """Stage 0, after norm1(embed): the fixed seed table (x learned gain) joins the residual stream, as in
    SSN, so that the receivers' fixed anchor restores real content. Identity for every other setting."""
    if CODEC_ON and CODEC["ANCHOR"] == "fixed":
        return _codec_inject(x, tokens, c)
    return x

@torch.compiler.disable
def _encode(x: Tensor, tokens: Tensor, c: StageCodec) -> Tensor:
    a = _anchor(c, tokens, x)
    if a is not None:
        x = x - a
    E = c.enc if c.enc is not None else _CC["U"]
    z = x @ E.type_as(x)
    if c.ae_w1 is not None:
        z = z + F.relu(F.rms_norm(x, (x.size(-1),)) @ c.ae_w1.type_as(x)).square() @ c.ae_w2.type_as(x)
    z = z.to(torch.bfloat16)
    if CODEC_IDS_ON_WIRE:   # uint16 id bitcast into one bf16 slot (bits, not a number; carries no gradient)
        z = torch.cat([z, tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)], dim=-1)
    return z

@torch.compiler.disable
def _decode(x: Tensor, c: StageCodec, tokens: Tensor):
    K = CODEC["K"]
    if CODEC_IDS_ON_WIRE:
        tokens = x[..., K].detach().contiguous().view(torch.uint16).int().clamp_(max=CODEC_VOCAB - 1)
        x = x[..., :K].contiguous()
    D = c.dec if c.dec is not None else _CC["U"].T
    xh = x @ D.type_as(x)
    if c.ae_w3 is not None:
        xh = xh + F.relu(F.rms_norm(x, (x.size(-1),)) @ c.ae_w3.type_as(x)).square() @ c.ae_w4.type_as(x)
    if CODEC["ANCHOR"] != "none":
        assert tokens is not None, "anchor needs token ids (CODEC_IDS=wire, or pass tokens with CODEC_IDS=local)"
        xh = xh + _anchor(c, tokens, xh)
    return xh, tokens

def encode(x: Tensor, tokens: Tensor = None, c=None) -> Tensor:
    """Sender, in-graph: [rows, T, d] -> [rows, T, K(+1)] bf16 = ((x - anchor_s(ids)) @ E_s, ids). Returns ONE tensor."""
    if not CODEC_ON:
        if PIPE_DEBUG_DIMS:   # TEST ONLY: ship the first PIPE_DEBUG_DIMS channels (fast WAN-on tests)
            return x[..., :PIPE_DEBUG_DIMS].contiguous()
        return x
    return _encode(x, tokens, c)

def decode(x: Tensor, c=None, tokens: Tensor = None):
    """Receiver, in-graph: wire_unpack's ONE tensor -> (z @ D_s + anchor_s(ids), ids). Identity: (x, tokens)."""
    if not CODEC_ON:
        if PIPE_DEBUG_DIMS:   # TEST ONLY: zero-pad the missing channels back
            return F.pad(x, (0, CODEC_DIM - x.size(-1))), tokens
        return x, tokens
    return _decode(x, c, tokens)

# ---- transport codec: quantise the K coordinates, bit-pack, header; outside autograd (STE for free) ----
_ARANGE8 = {}
_CODEC_SEQ = [0]
_CODEC_STATS = {}   # leg -> [K, 2^bits] float64 symbol histogram (CODEC_ENTROPY=1; measurement only)

def _ar(n, device):
    key = (n, device)
    if key not in _ARANGE8:
        _ARANGE8[key] = torch.arange(n, dtype=torch.uint8, device=device)
    return _ARANGE8[key]

def _bitpack(q: Tensor, bits: int) -> Tensor:
    """uint8 codes < 2^bits, flat -> ceil(n*bits/8) bytes, LSB first."""
    if bits == 8:
        return q
    b = ((q.unsqueeze(1) >> _ar(bits, q.device)) & 1).view(-1)
    b = F.pad(b, (0, (-b.numel()) % 8))
    return (b.view(-1, 8) << _ar(8, q.device)).sum(1, dtype=torch.int32).to(torch.uint8)

def _bitunpack(by: Tensor, n: int, bits: int) -> Tensor:
    if bits == 8:
        return by[:n]
    b = ((by.unsqueeze(1) >> _ar(8, by.device)) & 1).view(-1)[:n * bits].view(n, bits)
    return (b << _ar(bits, by.device)).sum(1, dtype=torch.int32).to(torch.uint8)

def _next_seed(backward: bool) -> int:
    _CODEC_SEQ[0] += 1
    rank = int(os.environ.get("RANK", "0"))
    return (_CODEC_SEQ[0] * 2654435761 + rank * 40503 + int(backward) * 7919 + CODEC["SEED"]) & 0x7FFFFFFF

def _dither(seed: int, shape, device) -> Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return torch.rand(shape, generator=g, device=device) - 0.5     # U[-1/2, 1/2), identical on both sides

def _step(z: Tensor, bits: int, clip, keep: Tensor = None) -> Tensor:
    """Quantiser step per (scale group, channel), rounded to bf16 (what the header carries). z: [rows, T, K];
    keep: [rows, T] bool, tokens that enter the statistics (escaped outliers excluded)."""
    red = (0, 1) if CODEC["SCALE"] == "channel" else (1,)
    w = keep.unsqueeze(-1).to(z.dtype) if keep is not None else torch.ones_like(z[..., :1])
    if clip == "absmax":
        half = (z.abs() * w).amax(dim=red, keepdim=True)
    else:
        c = _GAUSS_CLIP[bits] if clip == "auto" else float(clip)
        half = c * ((z.square() * w).sum(dim=red, keepdim=True) / w.sum(dim=red, keepdim=True).clamp_min(1)).sqrt()
    step = (2.0 * half / 2 ** bits).to(torch.bfloat16)
    return torch.where(step > 0, step, torch.ones_like(step))       # all-zero group: any step reconstructs 0

def _tscale_decode(e: Tensor) -> Tensor:
    """uint8 per-token exponent -> scale 2^((e-128)/4); e=0 means an all-zero token."""
    return torch.where(e == 0, torch.zeros((), device=e.device), torch.exp2((e.float() - 128) / 4))

def _diag(leg: str, z: Tensor, zh: Tensor, codes: Tensor, bits: int, clipped: Tensor = None):
    """CODEC_DIAG: accumulate rel. MSE over all tokens and over the 99% smallest-norm tokens, outlier ratio
    max/median token norm, and the share of codes in the two central levels (on device; read at val time)."""
    nrm = z.square().sum(-1).view(-1)
    err = (zh - z).square().sum(-1).view(-1)
    thr = torch.quantile(nrm.float()[:: max(1, nrm.numel() // 65536)], 0.99)
    typ = nrm <= thr
    half = 2 ** (bits - 1)
    v = torch.stack([err.sum(), nrm.sum(), (err * typ).sum(), (nrm * typ).sum(),
                     nrm.max().sqrt() / nrm.median().sqrt().clamp_min(1e-30),
                     ((codes == half) | (codes == half - 1)).float().mean(), torch.ones((), device=z.device),
                     clipped.float().mean() if clipped is not None else torch.zeros((), device=z.device),
                     ((zh - z).square() * clipped).sum() if clipped is not None else torch.zeros((), device=z.device)])
    key = ("diag", leg)
    _CODEC_STATS[key] = _CODEC_STATS.get(key, 0) + v.double()

# ---- feat/comp: Huffman layer (CODEC_HUFF). Canonical codes, <= 12 bits, read LSB-first ----
_HUFF_MAXLEN = 12
_HUFF_CHECKED = [0]     # frames verified by CODEC_HUFF_CHECK on this rank
_REV12 = {}

def _rev12(device) -> Tensor:
    if device not in _REV12:
        v = torch.arange(1 << _HUFF_MAXLEN, dtype=torch.int64)
        r = torch.zeros_like(v)
        for i in range(_HUFF_MAXLEN):
            r |= ((v >> i) & 1) << (_HUFF_MAXLEN - 1 - i)
        _REV12[device] = r.to(device)
    return _REV12[device]

def _huff_lengths(hist: Tensor) -> Tensor:
    """[S, A] symbol counts (CPU) -> [S, A] uint8 Huffman code lengths, 0 for unused symbols, max 12 (counts are
    floored and the tree rebuilt until the longest code fits). Two-queue construction on sorted counts."""
    S, A = hist.shape
    srt, perm = hist.sort(dim=1)
    srt, perm = srt.tolist(), perm.tolist()
    rows = []
    for s_ in range(S):
        ws, pm = srt[s_], perm[s_]
        z = 0
        while z < A and ws[z] == 0:
            z += 1
        n = A - z
        row = [0] * A
        if n <= 1:
            if n == 1:
                row[pm[z]] = 1
            rows.append(row)
            continue
        tot, floor = sum(ws), 0
        while True:
            w = [x if x > floor else floor for x in ws[z:]] if floor else ws[z:]
            parent = [0] * (2 * n - 1)
            li, ni, nxt = 0, n, n                       # leaf head, internal-node head, next internal node
            while nxt < 2 * n - 1:
                a = b = 0
                for which in (0, 1):
                    if li < n and (ni >= nxt or w[li] <= w[ni]):
                        pick = li
                        li += 1
                    else:
                        pick = ni
                        ni += 1
                    parent[pick] = nxt
                    if which == 0:
                        a = w[pick]
                    else:
                        b = w[pick]
                w.append(a + b)
                nxt += 1
            depth = [0] * (2 * n - 1)
            for i in range(2 * n - 3, -1, -1):
                depth[i] = depth[parent[i]] + 1
            if max(depth[:n]) <= _HUFF_MAXLEN:
                break
            floor = max(2 * floor, tot >> 14, 1)
        for i in range(n):
            row[pm[z + i]] = depth[i]
        rows.append(row)
    return torch.tensor(rows, dtype=torch.uint8)

def _huff_tables(lengths: Tensor, want_lut: bool):
    """[S, A] code lengths -> (codes [S, A] int64, bit-reversed so the first code bit is bit 0 of the stream;
    lut [S, 4096] int64 = symbol | length << 8, indexed by the next 12 stream bits). Same tensor ops on both sides."""
    L = lengths.long()
    S, A = L.shape
    dev = L.device
    cnt = torch.zeros(S, _HUFF_MAXLEN + 1, dtype=torch.int64, device=dev).scatter_add_(1, L, torch.ones_like(L))
    cnt[:, 0] = 0
    first = torch.zeros(S, _HUFF_MAXLEN + 1, dtype=torch.int64, device=dev)
    rank = torch.zeros_like(L)
    code = torch.zeros(S, dtype=torch.int64, device=dev)
    for l in range(1, _HUFF_MAXLEN + 1):
        code = (code + cnt[:, l - 1]) << 1
        first[:, l] = code
        m = (L == l)
        rank = rank + (m.cumsum(1) - 1) * m
    msb = (first.gather(1, L) + rank) << (_HUFF_MAXLEN - L)        # code left-aligned in 12 bits (junk where L == 0)
    msb = torch.where(L > 0, msb, torch.zeros_like(msb))
    codes = _rev12(dev)[msb]
    if not want_lut:
        return codes, None
    key = torch.where(L > 0, msb, torch.full_like(msb, 1 << 20))
    starts, perm = key.sort(dim=1, stable=True)
    q = torch.arange(1 << _HUFF_MAXLEN, device=dev).expand(S, -1).contiguous()
    pos = (torch.searchsorted(starts, q, right=True) - 1).clamp_min(0)
    sym = perm.gather(1, pos)
    lut_msb = sym | (L.gather(1, sym) << 8)
    return codes, lut_msb[:, _rev12(dev)]

_REV8 = {}

def _rev8(device) -> Tensor:
    if device not in _REV8:
        v = torch.arange(256, dtype=torch.int64)
        r = torch.zeros_like(v)
        for i in range(8):
            r |= ((v >> i) & 1) << (7 - i)
        _REV8[device] = r.to(torch.uint8).to(device)
    return _REV8[device]

def _huff_scatter(cd: Tensor, off: Tensor, nbytes: int) -> Tensor:
    """Codes (<= 12 bits, LSB first) at bit offsets `off` -> int32 byte buffer [nbytes + 3] (bits never overlap)."""
    val = cd << (off & 7)
    bi = off >> 3
    buf = torch.zeros(nbytes + 3, dtype=torch.int32, device=cd.device)
    buf.index_add_(0, bi, (val & 255).int())
    buf.index_add_(0, bi + 1, ((val >> 8) & 255).int())
    buf.index_add_(0, bi + 2, (val >> 16).int())
    return buf

def _huff_encode(sym: Tensor, alph: list, g: int) -> Tensor:
    """sym [n, S] int64 (column j < alph[j]) -> blob bytes: [code lengths, 4 bits each][lane base i32][lane field
    width u8][lane bit lengths][bit stream]. Lanes are g consecutive tokens; symbols go token by token, column by
    column. Each lane is written from both ends: its first half forward from the lane start, its second half
    backward from the lane end (last symbol first), so the receiver decodes the two halves at the same time."""
    n, S = sym.shape
    dev = sym.device
    A = max(alph)
    idx = sym + A * torch.arange(S, device=dev)
    hist = torch.bincount(idx.view(-1), minlength=S * A).view(S, A)
    lengths = _huff_lengths(hist.cpu()).to(dev)
    codes, _ = _huff_tables(lengths, False)
    nl, gs = n // g, g * S
    h = (gs + 1) // 2
    ln = lengths.view(-1)[idx].long().view(nl, gs)
    cd = codes.view(-1)[idx].view(nl, gs)
    lane = ln.sum(1)
    end = lane.cumsum(0)
    start = end - lane
    nbytes = (int(end[-1]) + 7) // 8
    lna = ln[:, :h]
    offa = start.unsqueeze(1) + lna.cumsum(1) - lna
    fwd = _huff_scatter(cd[:, :h].reshape(-1), offa.reshape(-1), nbytes)
    lnb = ln[:, h:].flip(1)                                    # the reversed stream starts each lane with its last symbol
    offb = (8 * nbytes - end).unsqueeze(1) + lnb.cumsum(1) - lnb
    rev = _huff_scatter(cd[:, h:].flip(1).reshape(-1), offb.reshape(-1), nbytes)
    stream = fwd[:nbytes].to(torch.uint8) | _rev8(dev)[rev[:nbytes].long()].flip(0)
    base = int(lane.min())
    w = max(1, int(lane.max() - base).bit_length())
    nib = torch.cat([lengths[j, :alph[j]] for j in range(S)])
    return torch.cat([_bitpack(nib, 4), torch.tensor([base], dtype=torch.int32, device=dev).view(torch.uint8),
                      torch.tensor([w], dtype=torch.uint8, device=dev), _bitpack_wide(lane - base, w), stream])

def _huff_decode(by: Tensor, n: int, alph: list, g: int):
    """Inverse of _huff_encode -> (sym [n, S] int64, bytes consumed). ceil(g*S/2) sequential table steps: every lane
    is read from both ends at once (2 * n/g read heads in parallel)."""
    S, dev = len(alph), by.device
    A = max(alph)
    tot = sum(alph)
    nib = _bitunpack(by[:(tot + 1) // 2], tot, 4)
    lengths = torch.zeros(S, A, dtype=torch.uint8, device=dev)
    o = 0
    for j in range(S):
        lengths[j, :alph[j]] = nib[o:o + alph[j]]
        o += alph[j]
    _, lut = _huff_tables(lengths, True)
    lut = lut.view(-1)
    o = (tot + 1) // 2
    base = int(by[o:o + 4].clone().view(torch.int32).item())
    w = int(by[o + 4].item())
    o += 5
    nl, gs = n // g, g * S
    h = (gs + 1) // 2
    nb = (nl * w + 7) // 8
    lane = _bitunpack_wide(by[o:o + nb], nl, w) + base
    o += nb
    end = lane.cumsum(0)
    nbytes = (int(end[-1]) + 7) // 8
    raw = by[o:o + nbytes]
    pad = torch.zeros(4, dtype=torch.uint8, device=dev)
    bs = torch.cat([raw, pad, _rev8(dev)[raw.long()].flip(0), pad]).to(torch.int64)   # stream, then its bit reversal
    win = bs[:-2] | (bs[1:-1] << 8) | (bs[2:] << 16)
    off = torch.cat([end - lane, 8 * (nbytes + 4) + 8 * nbytes - end])                 # forward heads, backward heads
    st = torch.arange(h, device=dev)
    bases = torch.cat([(st % S).view(h, 1).expand(h, nl), ((gs - 1 - st).clamp_min(0) % S).view(h, 1).expand(h, nl)], 1) << 12
    outs = []
    for k in range(h):
        e = lut[((win[off >> 3] >> (off & 7)) & 4095) + bases[k]]
        outs.append(e & 255)
        off = off + (e >> 8)
    out = torch.stack(outs)                                    # [h, 2 nl]
    sym = torch.cat([out[:, :nl].T, out[:gs - h, nl:].T.flip(1)], 1)
    return sym.reshape(n, S), o + nbytes

# ---- feat/comp-fast: the same wire bytes from fused Triton kernels (CODEC_HUFF_FAST). _huff_encode / _huff_decode above
# stay the reference implementation and the automatic fallback (CPU, no Triton, a kernel that fails its self-test) ----
_HUFF_FAST = {}         # CUDA device index -> dict of compiled kernels | False (fast path unavailable on that device)
_HUFF_CONST = {}        # (alphabet, device) -> constants derived from the alphabet alone

def _huff_fast_build():
    """The kernels of the fast path, defined lazily (Triton is optional). All bit positions are int32."""
    import triton
    import triton.language as tl

    def jit(fn):        # no specialisation on argument values (== 1) or pointer alignment: one binary per kernel
        names = [a for a in fn.__code__.co_varnames[:fn.__code__.co_argcount] if a not in ("BLOCK", "CG")]
        return triton.jit(do_not_specialize=names, do_not_specialize_on_alignment=names)(fn)

    @triton.jit
    def rev12(x):       # bit reversal of a 12-bit value
        x = ((x & 0x5555) << 1) | ((x >> 1) & 0x5555)
        x = ((x & 0x3333) << 2) | ((x >> 2) & 0x3333)
        x = ((x & 0x0F0F) << 4) | ((x >> 4) & 0x0F0F)
        x = ((x & 0x00FF) << 8) | ((x >> 8) & 0x00FF)
        return x >> 4

    @triton.jit
    def put(buf, pos, val, mask):       # OR the int64 `val` (< 2^32) into the int32 word buffer at bit `pos`, LSB first
        v = val << (pos & 31).to(tl.int64)
        hi = (v >> 32).to(tl.int32)
        tl.atomic_or(buf + (pos >> 5), v.to(tl.int32), mask=mask)
        tl.atomic_or(buf + (pos >> 5) + 1, hi, mask=mask & (hi != 0))

    @triton.jit
    def load4(bs, b, mask, nbytes):     # bytes b .. b+3 of the stream as one little-endian int64 (0 outside it)
        x = tl.load(bs + b, mask=mask & (b >= 0) & (b < nbytes), other=0).to(tl.int64)
        x |= tl.load(bs + b + 1, mask=mask & (b >= -1) & (b + 1 < nbytes), other=0).to(tl.int64) << 8
        x |= tl.load(bs + b + 2, mask=mask & (b >= -2) & (b + 2 < nbytes), other=0).to(tl.int64) << 16
        x |= tl.load(bs + b + 3, mask=mask & (b >= -3) & (b + 3 < nbytes), other=0).to(tl.int64) << 24
        return x

    @jit
    def k_hist(sym, hist, N, S, A, BLOCK: tl.constexpr, CG: tl.constexpr):
        """hist[s, a] += occurrences of symbol a in column s, for CG adjacent columns over BLOCK tokens (< 65536) per
        program: four symbols per reduction, counted in the 16-bit fields of one int64 per column, from each
        column's smallest symbol in the block up to its largest."""
        s = tl.program_id(0) * CG + tl.arange(0, CG)
        t = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        m = (t[:, None] < N) & (s[None, :] < S)
        v = tl.load(sym + t[:, None] * S + s[None, :], mask=m, other=0).to(tl.int32)
        lo = tl.min(tl.where(m, v, 255), axis=0)
        v = v - lo[None, :]
        j = tl.arange(0, 4)
        for a0 in range(0, tl.max(tl.where(m, v, 0)) + 1, 4):
            d = v - a0
            x = tl.where(m & (d >= 0) & (d < 4), tl.full([BLOCK, CG], 1, tl.int64) << (16 * (d & 3)).to(tl.int64), 0)
            c = tl.sum(x, axis=0)
            a = lo[:, None] + a0 + j[None, :]
            tl.atomic_add(hist + s[:, None] * A + a, ((c[:, None] >> (16 * j[None, :]).to(tl.int64)) & 0xFFFF).to(tl.int32),
                          mask=(s[:, None] < S) & (a < A))

    @jit
    def k_len(ws, wsc, scr, tot, S, A, BLOCK: tl.constexpr):
        """_huff_lengths after its sort, every rebuild round at once: element (table s, round c) builds the tree of
        table s under the floor of round c (0, f, 2f, 4f, ...; f = max(tot >> 14, 1)) with the same two-queue merge
        and tie rule; k_codes then takes the first round that fits 12 bits, where _huff_lengths stops.
        ws[s] = [counts ascending [A] | position of every symbol in that order [A]] int32. Scratch per element:
        wsc int64 [A] weights of the internal nodes; scr int32 [3A] = parent (an internal-node index) of the n leaves,
        then of the internal nodes | depth of leaf 0 (the longest code) at 2A - 1 | depths of the internal nodes [A]."""
        e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        s = e // 16
        c = e % 16
        me = s < S
        wsp = ws + s * (2 * A)
        lo = tl.zeros([BLOCK], tl.int32)
        hi = lo + A
        for _ in tl.static_range(9):                        # z = unused symbols = the zeros that lead the row
            mid = (lo + hi) >> 1
            zr = (lo < hi) & (tl.load(wsp + mid, mask=me & (lo < hi), other=1) == 0)
            hi = tl.where((lo < hi) & (~zr), mid, hi)
            lo = tl.where(zr, mid + 1, lo)
        z = lo
        n = A - z
        floor = tl.where(c == 0, 0, ((tl.zeros([BLOCK], tl.int64) + tl.maximum(tot >> 14, 1)) << c.to(tl.int64)) >> 1)
        act = me & (n > 1)
        nmax = tl.max(tl.where(act, n, 0), axis=0)
        W = wsc + e * A
        P = scr + e * (3 * A)
        D = P + 2 * A
        li = tl.zeros([BLOCK], tl.int32)                    # leaf head
        ni = tl.zeros([BLOCK], tl.int32)                    # internal-node head
        nx = tl.zeros([BLOCK], tl.int32)                    # next internal node
        for _i in range(nmax - 1):
            go = act & (nx < n - 1)
            cl = li < n
            wl = tl.maximum(tl.load(wsp + z + li, mask=go & cl, other=0).to(tl.int64), floor)
            wn = tl.load(W + ni, mask=go & (ni < nx), other=0)
            tk = cl & ((ni >= nx) | (wl <= wn))
            a = tl.where(tk, wl, wn)
            tl.store(P + tl.where(tk, li, n + ni), nx, mask=go)
            li += tk.to(tl.int32)
            ni += (~tk).to(tl.int32)
            cl = li < n
            wl = tl.maximum(tl.load(wsp + z + li, mask=go & cl, other=0).to(tl.int64), floor)
            wn = tl.load(W + ni, mask=go & (ni < nx), other=0)
            tk = cl & ((ni >= nx) | (wl <= wn))
            b = tl.where(tk, wl, wn)
            tl.store(P + tl.where(tk, li, n + ni), nx, mask=go)
            li += tk.to(tl.int32)
            ni += (~tk).to(tl.int32)
            tl.store(W + nx, a + b, mask=go)
            nx += go.to(tl.int32)
        tl.store(D + (n - 2), tl.zeros([BLOCK], tl.int32), mask=act)        # the root
        for j in range(nmax - 2):
            ci = n - 3 - j
            mi = act & (ci >= 0)
            tl.store(D + ci, tl.load(D + tl.load(P + n + ci, mask=mi, other=0), mask=mi, other=0) + 1, mask=mi)
        d0 = tl.load(D + tl.load(P, mask=act, other=0), mask=act, other=0) + 1
        tl.store(P + 2 * A - 1, tl.where(act, d0, 0), mask=me)

    @jit
    def k_codes(ws, scr, tab, hdr, meta, A, hflag, BLOCK: tl.constexpr):
        """Code lengths of table s = program_id(0) from k_len's trees, then its canonical codes as _huff_tables:
        tab[s, a] = code bit-reversed (LSB first) | code << 12 | length << 24; the 4-bit lengths of the table's
        alphabet go to the header words (hdr[hflag] != 0: no round fitted, the caller must not use the result)."""
        s = tl.program_id(0)
        a = tl.arange(0, BLOCK)
        ma = a < A
        row = ws + s * (2 * A)
        z = tl.sum((tl.load(row + a, mask=ma, other=1) == 0).to(tl.int32), 0)
        r = 16
        for cc in tl.static_range(16):                      # the first round whose longest code fits
            r = tl.where(tl.load(scr + (s * 16 + 15 - cc) * (3 * A) + 2 * A - 1) <= 12, 15 - cc, r)
        tl.atomic_or(hdr + hflag, (r == 16).to(tl.int32))
        P = scr + (s * 16 + tl.minimum(r, 15)) * (3 * A)
        inv = tl.load(row + A + a, mask=ma, other=0)
        used = ma & (inv >= z)
        tree = used & (A - z > 1)
        L = tl.load(P + 2 * A + tl.load(P + (inv - z), mask=tree, other=0), mask=tree, other=0) + 1
        L = tl.where(used, tl.where(tree, L, 1), 0)         # a lone symbol gets a 1-bit code
        code = 0
        cnt = 0
        cw = tl.zeros([BLOCK], tl.int32)
        for l in tl.static_range(1, 13):
            code = (code + cnt) << 1
            mm = (L == l).to(tl.int32)
            cw = tl.where(L == l, code + tl.cumsum(mm, 0) - 1, cw)
            cnt = tl.sum(mm, 0)
        tl.store(tab + s * A + a, rev12(cw << (12 - L)) | (cw << 12) | (L << 24), mask=ma)
        ni = tl.load(meta + 2 * s + 1) + a                  # nibble index of (s, a) in the header
        tl.atomic_or(hdr + (ni >> 3), L << ((ni & 7) * 4), mask=a < tl.load(meta + 2 * s))

    @jit
    def k_lanelen(sym, tab, lane, st, nl, gs, S, A, BLOCK: tl.constexpr):
        """Bit length of every lane (gs consecutive symbols); st += [all bits | 12 gs - shortest lane | longest lane]."""
        l = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = l < nl
        acc = tl.zeros([BLOCK], tl.int32)
        for k in range(gs):
            v = tl.load(sym + l * gs + k, mask=m, other=0).to(tl.int32)
            acc += tl.load(tab + (k % S) * A + v, mask=m, other=0) >> 24
        tl.store(lane + l, acc, mask=m)
        tl.atomic_add(st, tl.sum(acc, 0))
        tl.atomic_max(st + 1, tl.max(tl.where(m, 12 * gs - acc, 0), 0))
        tl.atomic_max(st + 2, tl.max(acc, 0))

    @jit
    def k_write(sym, tab, end, lane, buf, nl, gs, S, A, h, hbit, w, base, BLOCK: tl.constexpr):
        """Everything after the code lengths, into the zeroed int32 words of the blob: [base i32][w u8] at bit hbit,
        the lane fields (w bits each), then the stream: each lane's first h symbols upwards from its start, the rest
        downwards from its end (last symbol first, most significant code bit first = the reversed half of
        _huff_encode). Each direction collects its bits in an int64 and ORs out whole words."""
        l = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = l < nl
        e = tl.load(end + l, mask=m, other=0)
        ln = tl.load(lane + l, mask=m, other=0)
        one = tl.full([BLOCK], 1, tl.int64)
        put(buf, hbit + 0 * l, one * base, m & (l == 0))
        put(buf, hbit + 32 + 0 * l, one * w, m & (l == 0))
        put(buf, hbit + 40 + l * w, (ln - base).to(tl.int64), m)
        pb = hbit + 40 + 8 * ((nl * w + 7) // 8) + e        # one past the top bit of the next downward code
        pf = pb - ln                                        # (bit of the next upward code)
        wf = pf >> 5                                        # upwards: word in progress, af = its bits, ff of them set
        ff = pf & 31
        af = tl.zeros([BLOCK], tl.int64)
        wb = (pb - 1) >> 5                                  # downwards: ab = words wb - 1 (low half) and wb (high half)
        ab = tl.zeros([BLOCK], tl.int64)
        sf = wf - 1 + (ff != 0).to(tl.int32)                # a completed word is this lane's alone (plain store) unless
        sb = wb + 1 - ((pb & 31) != 0).to(tl.int32)         # it is the first one and starts / ends inside a neighbour
        for k in range(h):
            v = tl.load(sym + l * gs + k, mask=m, other=0).to(tl.int32)
            t = tl.load(tab + (k % S) * A + v, mask=m, other=0)
            af |= (t & 4095).to(tl.int64) << ff.to(tl.int64)
            ff += t >> 24
            fl = m & (ff >= 32)
            tl.store(buf + wf, af.to(tl.int32), mask=fl & (wf > sf))
            tl.atomic_or(buf + wf, af.to(tl.int32), mask=fl & (wf <= sf))
            af = tl.where(fl, af >> 32, af)
            ff = tl.where(fl, ff - 32, ff)
            wf += fl.to(tl.int32)
            kb = gs - 1 - k
            mb = m & (kb >= h)
            v = tl.load(sym + l * gs + kb, mask=mb, other=0).to(tl.int32)
            t = tl.load(tab + (kb % S) * A + v, mask=mb, other=0)
            pb -= t >> 24
            ab |= ((t >> 12) & 4095).to(tl.int64) << tl.minimum(pb - 32 * (wb - 1), 63).to(tl.int64)
            fl = mb & (pb <= 32 * wb)
            tl.store(buf + wb, (ab >> 32).to(tl.int32), mask=fl & (wb < sb))
            tl.atomic_or(buf + wb, (ab >> 32).to(tl.int32), mask=fl & (wb >= sb))
            ab = tl.where(fl, ab << 32, ab)
            wb -= fl.to(tl.int32)
        tl.atomic_or(buf + wf, af.to(tl.int32), mask=m & (af != 0))
        tl.atomic_or(buf + wb, (ab >> 32).to(tl.int32), mask=m & ((ab >> 32) != 0))
        tl.atomic_or(buf + wb - 1, ab.to(tl.int32), mask=m & (ab.to(tl.int32) != 0))

    @jit
    def k_dtab(by, dt, meta, A, BLOCK: tl.constexpr):
        """The header's 4-bit code lengths of table s = program_id(0) -> its canonical code as _huff_tables assigns
        it: the codes of length l fill [limit[l-1], limit[l]) of the 12-bit code space (most significant bit first)
        in symbol order. dt[s] = [limit[0..12] | offs[l] = symbols shorter than l, at 16 + l | symbols used at 29 |
        longest length at 30 | the symbols by (length, symbol) from 32]."""
        s = tl.program_id(0)
        a = tl.arange(0, BLOCK)
        ni = tl.load(meta + 2 * s + 1) + a
        L = (tl.load(by + (ni >> 1), mask=a < tl.load(meta + 2 * s), other=0).to(tl.int32) >> ((ni & 1) * 4)) & 15
        row = dt + s * (32 + A)
        lim = 0
        off = 0
        lmax = 0
        tl.store(row, lim)
        for l in tl.static_range(1, 13):
            mm = (L == l).to(tl.int32)
            cnt = tl.sum(mm, 0)
            tl.store(row + 32 + off + tl.cumsum(mm, 0) - 1, a, mask=L == l)
            tl.store(row + 16 + l, off)
            lim += cnt << (12 - l)
            tl.store(row + l, lim)
            off += cnt
            lmax = tl.where(cnt > 0, l, lmax)
        tl.store(row + 29, off)
        tl.store(row + 30, lmax)

    @jit
    def k_lut(dt, lut, S, A, BLOCK: tl.constexpr):
        """Decode tables of table s = program_id(0) from k_dtab's description: lut[0, s, i] = symbol | length << 8 is
        indexed by the next 12 stream bits LSB first (= _huff_tables' lut), lut[1, s, i] by the same bits most
        significant first (the backward read heads)."""
        s = tl.program_id(0)
        i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        row = dt + s * (32 + A)
        q = tl.where(i < 4096, rev12(i), i - 4096)
        ln = tl.full([BLOCK], 1, tl.int32)
        lo = tl.zeros([BLOCK], tl.int32)
        for l in tl.static_range(1, 12):
            lm = tl.load(row + l)
            ln += (q >= lm).to(tl.int32)
            lo = tl.where(q >= lm, lm, lo)
        ok = q < tl.load(row + 12)                          # else: past an incomplete code -> its last symbol
        idx = tl.load(row + 16 + ln) + ((q - lo) >> (12 - ln))
        idx = tl.where(ok, idx, tl.load(row + 29) - 1)
        ln = tl.where(ok, ln, tl.load(row + 30))
        sy = tl.load(row + 32 + tl.minimum(tl.maximum(idx, 0), A - 1))
        tl.store(lut + tl.where(i < 4096, s, S + s) * 4096 + (i & 4095), (sy | (ln << 8)).to(tl.int16))

    @jit
    def k_lanes(by, lane, nl, w, wmask, base, nb, BLOCK: tl.constexpr):
        """_bitunpack_wide of the lane fields (w <= 31 bits each) + base."""
        l = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = l < nl
        b = (l * w) >> 3
        acc = load4(by, b, m, nb) | (tl.load(by + b + 4, mask=m & (b + 4 < nb), other=0).to(tl.int64) << 32)
        tl.store(lane + l, ((acc >> ((l * w) & 7).to(tl.int64)) & wmask).to(tl.int32) + base, mask=m)

    @jit
    def k_dec(bs, lut, end, lane, out, nl, gs, S, h, nbytes, BLOCK: tl.constexpr):
        """All table steps of all read heads in one launch: per lane a forward head (symbols 0..h-1, stream bits
        upwards) and a backward head (symbols gs-1..h, bits downwards), as in _huff_decode. Each head keeps its
        next bits in an int64 and refills it four bytes at a time; bs holds >= nbytes bytes. A lane's symbols are
        stored four at a time, as the bytes of ceil(gs / 4) int32 words of out."""
        l = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = l < nl
        e = tl.load(end + l, mask=m, other=0)
        pf = e - tl.load(lane + l, mask=m, other=0)
        bf = (pf >> 3) + 1                                  # forward: rf = the next nf stream bits, bytes from bf unread
        nf = 8 - (pf & 7)
        rf = tl.load(bs + bf - 1, mask=m & (bf <= nbytes), other=0).to(tl.int64) >> (pf & 7).to(tl.int64)
        bb = e >> 3                                         # backward: rb = the nk bits below its position (the next
        nk = e & 7                                          # symbol starts at the top), bytes below bb unread
        rb = tl.load(bs + bb, mask=m & (nk > 0) & (bb < nbytes), other=0).to(tl.int64) & ((1 << nk) - 1).to(tl.int64)
        o = out + l * ((gs + 3) // 4)
        of = tl.zeros([BLOCK], tl.int32)
        ob = tl.zeros([BLOCK], tl.int32)
        for k in range(h):
            need = m & (nf < 12)
            rf |= load4(bs, bf, need, nbytes) << nf.to(tl.int64)
            nf = tl.where(need, nf + 32, nf)
            bf = tl.where(need, bf + 4, bf)
            t = tl.load(lut + (k % S) * 4096 + (rf & 4095).to(tl.int32), mask=m, other=0).to(tl.int32)
            of |= (t & 255) << (8 * (k & 3))
            tl.store(o + (k >> 2), of, mask=m & ((k & 3) == 3))
            of = tl.where((k & 3) == 3, 0, of)
            rf = rf >> (t >> 8).to(tl.int64)
            nf -= t >> 8
            kb = gs - 1 - k
            mb = m & (kb >= h)
            need = mb & (nk < 12)
            rb = tl.where(need, (rb << 32) | load4(bs, bb - 4, need, nbytes), rb)
            nk = tl.where(need, nk + 32, nk)
            bb = tl.where(need, bb - 4, bb)
            x = (rb >> tl.maximum(nk - 12, 0).to(tl.int64)) & 4095
            t = tl.load(lut + (S + kb % S) * 4096 + x.to(tl.int32), mask=mb, other=0).to(tl.int32)
            ob |= (t & 255) << (8 * (kb & 3))
            tl.store(o + (kb >> 2), ob, mask=mb & ((kb & 3) == 0))
            ob = tl.where((kb >= h) & ((kb & 3) == 0), 0, ob)
            nk -= t >> 8
        tl.store(o + (h >> 2), of | ob, mask=m & ((h & 3) != 0))       # the word both heads end in

    return dict(hist=k_hist, len=k_len, codes=k_codes, lanelen=k_lanelen, write=k_write, dtab=k_dtab, lut=k_lut,
                lanes=k_lanes, dec=k_dec)

def _huff_const(alph: list, dev):
    """Per-alphabet constants: [alphabet size, first header nibble] of every table (on dev); arange rows (CPU)."""
    key = (tuple(alph), dev)
    if key not in _HUFF_CONST:
        meta, pre = [], 0
        for a in alph:
            meta += [a, pre]
            pre += a
        _HUFF_CONST[key] = (torch.tensor(meta, dtype=torch.int32, device=dev),
                            torch.arange(max(alph)).expand(len(alph), -1).contiguous())
    return _HUFF_CONST[key]

def _huff_encode_fast(K, sym: Tensor, alph: list, g: int):
    """_huff_encode, byte for byte: sym [n, S] uint8 on CUDA -> blob (None: leave this message to the reference).
    Two host syncs: the histogram, for the CPU sort that fixes the tie order of the code lengths, and the stream
    length."""
    n, S = sym.shape
    dev, A, tot = sym.device, max(alph), sum(alph)
    nl, gs = n // g, g * S
    sym = sym.contiguous()
    meta, ar = _huff_const(alph, dev)
    hist = torch.zeros(S * A, dtype=torch.int32, device=dev)
    K["hist"][((S + 7) // 8, (n + 255) // 256)](sym, hist, n, S, A, BLOCK=256, CG=8, num_warps=4)
    srt, perm = hist.cpu().to(torch.int64).view(S, A).sort(dim=1)      # the very sort of _huff_lengths (same ties)
    ws = torch.cat([srt, torch.empty_like(perm).scatter_(1, perm, ar)], 1).to(torch.int32).to(dev)
    scr = torch.empty(S * 16 * 3 * A, dtype=torch.int32, device=dev)
    K["len"][((S * 16 + 63) // 64,)](ws, torch.empty(S * 16 * A, dtype=torch.int64, device=dev), scr, n, S, A,
                                     BLOCK=64, num_warps=2)
    hn = (tot + 1) // 2
    hw = (hn + 3) // 4
    hdr = torch.zeros(hw + 4, dtype=torch.int32, device=dev)      # + [no fit flag | stream bits | 12 gs - min lane | max lane]
    tab = torch.empty(S * A, dtype=torch.int32, device=dev)
    K["codes"][(S,)](ws, scr, tab, hdr, meta, A, hw, BLOCK=256, num_warps=1)
    lane = torch.empty(nl, dtype=torch.int32, device=dev)
    K["lanelen"][((nl + 63) // 64,)](sym, tab, lane, hdr[hw + 1:], nl, gs, S, A, BLOCK=64, num_warps=2)
    end = torch.cumsum(lane, 0, dtype=torch.int32)
    bad, bits, base, top = hdr[hw:].tolist()
    if bad:
        return None
    base = 12 * gs - base
    w = max(1, (top - base).bit_length())
    total = hn + 5 + (nl * w + 7) // 8 + (bits + 7) // 8
    buf = torch.zeros((total + 3) // 4 + 2, dtype=torch.int32, device=dev)
    buf[:hw] = hdr[:hw]
    K["write"][((nl + 63) // 64,)](sym, tab, end, lane, buf, nl, gs, S, A, (gs + 1) // 2, 8 * hn, w, base,
                                   BLOCK=64, num_warps=2)
    return buf.view(torch.uint8)[:total]

def _huff_decode_fast(K, by: Tensor, n: int, alph: list, g: int, need_used: bool):
    """_huff_decode -> (sym [n, S] uint8, bytes consumed or None), or None for a header only the reference reads.
    One host sync (lane base and field width); the tables are built on the GPU from the header, then one launch
    runs every table step of every read head."""
    S, dev = len(alph), by.device
    A, hn = max(alph), (sum(alph) + 1) // 2
    hb = by[hn:hn + 5].tolist()
    base, w = int.from_bytes(bytes(hb[:4]), "little", signed=True), hb[4]
    if not 1 <= w <= 31:        # wider than any lane field of this encoder
        return None
    dt = torch.empty(S * (32 + A), dtype=torch.int32, device=dev)
    K["dtab"][(S,)](by, dt, _huff_const(alph, dev)[0], A, BLOCK=256, num_warps=1)
    lut = torch.empty(2 * S * 4096, dtype=torch.int16, device=dev)
    K["lut"][(S, 8)](dt, lut, S, A, BLOCK=1024)
    nl, gs = n // g, g * S
    o = hn + 5
    nb = (nl * w + 7) // 8
    lane = torch.empty(nl, dtype=torch.int32, device=dev)
    K["lanes"][((nl + 255) // 256,)](by[o:], lane, nl, w, (1 << w) - 1, base, nb, BLOCK=256)
    end = torch.cumsum(lane, 0, dtype=torch.int32)
    o += nb
    gw = (gs + 3) // 4
    out = torch.empty(nl * gw, dtype=torch.int32, device=dev)
    K["dec"][((nl + 63) // 64,)](by[o:], lut, end, lane, out, nl, gs, S, (gs + 1) // 2, by.numel() - o,
                                 BLOCK=64, num_warps=2)
    return out.view(torch.uint8).view(nl, 4 * gw)[:, :gs].reshape(n, S), (o + (int(end[-1]) + 7) // 8 if need_used else None)

def _huff_fast_battery():
    """The messages of _huff_fast's self-test: [(alphabet, g, sym [n, S] int64 on the CPU)], the same in every process.
    Shapes: the real ones (scale byte + 6-bit or 4-bit codes, with and without the scale byte) at g = 1, 2, 4, 8, wide
    256- and 128-symbol tables, tiny and odd ones (one column, lanes of 1..9 symbols, alphabets that are not powers
    of two). Columns cycle through the kinds below, shifted by one per message so that every kind meets the scale
    byte; the last lane of every message carries each column's largest symbol, so that the stream ends in 1 bits."""
    gen = torch.Generator().manual_seed(0)

    def counts(c, n):           # n symbols with the counts c (times n // sum(c); cut off at n), shuffled
        c = torch.as_tensor(c, dtype=torch.int64)
        c = c * max(1, n // int(c.sum()))
        v = torch.repeat_interleave(torch.arange(c.numel()), torch.minimum(c, (n - c.cumsum(0) + c).clamp_min(0)))
        return torch.cat([v, v.new_full((n - v.numel(),), c.numel() - 1)])[torch.randperm(n, generator=gen)]

    def column(kind, a, n):
        if kind == 0:           # near-Gaussian
            return (torch.randn(n, generator=gen) * a / 9 + a / 2).round().long()
        if kind == 1:           # uniform: every symbol used when n >> a, near-equal counts
            return torch.randint(0, a, (n,), generator=gen)
        if kind == 2:           # a lone symbol (1-bit code, incomplete table)
            return torch.full((n,), a - 1)
        if kind == 3:           # counts n/2, n/4, ..., 1: codes past 12 bits and rebuild rounds once n > 4096
            t = torch.arange(1, n + 1)
            return torch.log2((t & -t).float()).long()
        if kind == 4:           # Fibonacci counts: the deepest tree, several rebuild rounds
            w = [1, 1]
            while len(w) < min(a, 24):
                w.append(w[-1] + w[-2])
            return counts(w[:a], n)
        if kind == 5:           # frequent 12-bit codes: a flat tail under a chain of doubling counts
            q = next((q for q in range(a) if q + math.ceil(math.log2(a - q)) >= 12), a - 1)
            return counts([1] * (a - q) + [2 ** (math.ceil(math.log2(a - q)) + i) for i in range(q)], n)
        if kind == 6:           # one symbol almost always, rare others
            return torch.where(torch.rand(n, generator=gen) < 0.995, 0, torch.randint(0, a, (n,), generator=gen))
        if kind == 7:           # counts 1 1 2 2 4 4 ...: leaves tie with internal nodes at every merge
            return counts([2 ** min(i // 2, 20) for i in range(a)], n)
        if kind == 8:           # a narrow band in the middle (the scale byte)
            return (torch.randn(n, generator=gen) * 2 + a / 2).round().long()
        return 1 + torch.arange(n) % max(a - 1, 1)      # every symbol but one: 1 unused symbol in a full-width table

    out = []
    for ci, (alph, n, g) in enumerate((
            ([256] + [64] * 40, 16384, 4), ([256] + [16] * 40, 8192, 8), ([256] + [64] * 40, 1024, 1),
            ([256] + [16] * 40, 1024, 2), ([64] * 40, 2048, 4), ([16] * 40, 2048, 2), ([256] * 12, 4096, 4),
            ([128] * 24, 1024, 8), ([256] * 10, 510, 2), ([256, 4, 2], 999, 3), ([6] * 5, 14, 2), ([5, 9], 12, 3),
            ([2] * 3, 30, 3), ([2, 2], 64, 2), ([256], 64, 1), ([2], 17, 1), ([3], 9, 3))):
        sym = torch.stack([column((j + ci) % 10, a, n).clamp(0, a - 1) for j, a in enumerate(alph)], 1)
        sym[-g:] = torch.tensor(alph) - 1
        out.append((alph, g, sym))
    out.append(([256] * 8, 8, torch.stack([column(5, 256, 4096) for _ in range(8)], 1)))     # 6% 12-bit codes
    cols = []                   # tables that _huff_lengths rebuilds 0, 1, 2, 3, 4 and 5 times (truncated geometric)
    for mm, r in ((12, 2.0), (15, 2.5), (14, 2.2), (14, 2.0), (17, 1.8), (14, 1.8)):
        pr = torch.tensor([r ** -i for i in range(mm)], dtype=torch.float64)
        c = torch.floor(pr / pr.sum() * 32768).long().clamp_min(1)
        c[0] += 32768 - c.sum()
        cols.append(counts(c, 32768))
    out.append(([64] * 6, 4, torch.stack(cols, 1)))
    return out

def _huff_fast(dev):
    """The kernels if the fast path may run on `dev`, else None. First use on a device compiles them and checks them
    against the reference on the battery above: the encoder's bytes against _huff_encode, the decoder's symbols and
    consumed length against _huff_decode, from an exactly sized buffer and from the inside of a larger one. Any
    failure switches the fast path off for good on that device. One line is printed either way."""
    if not CODEC["HUFF_FAST"] or dev.type != "cuda":
        return None
    key = torch.cuda.current_device() if dev.index is None else dev.index
    if key != torch.cuda.current_device():      # Triton launches on the current device: this message takes the torch path
        return None
    K = _HUFF_FAST.get(key)
    if K is None:
        try:
            t0 = time.perf_counter()
            K = _huff_fast_build()
            cases = _huff_fast_battery()
            for alph, g, sym in cases:
                n, sym = sym.shape[0], sym.to(dev)
                ref = _huff_encode(sym, alph, g)
                back, used = _huff_decode(ref, n, alph, g)
                assert used == ref.numel() and torch.equal(back, sym), "the reference does not round-trip"
                blob = _huff_encode_fast(K, sym.to(torch.uint8), alph, g)
                assert blob is not None and torch.equal(blob, ref), "encoder bytes differ from the reference"
                for by in (ref, F.pad(ref, (3, 9), value=255)[3:]):
                    r = _huff_decode_fast(K, by, n, alph, g, True)
                    assert r is not None and r[1] == used and torch.equal(r[0].long(), back), "decoder differs from the reference"
            _huff_fast_note(f"CODEC_HUFF_FAST: Triton kernels active on {dev} (self-test of {len(cases)} cases passed; "
                            f"{time.perf_counter() - t0:.2f} s with loading / compiling the kernels)")
        except Exception as e:
            _huff_fast_note(f"CODEC_HUFF_FAST unavailable on {dev} ({type(e).__name__}: {str(e)[:300]}); using the torch path")
            K = False
        _HUFF_FAST[key] = K
    return K or None

_HUFF_FAST_NOTES = []   # state changes of the fast path, also drained into the run log by codec_diag_report()

def _huff_fast_note(msg: str):
    print(msg, flush=True)
    _HUFF_FAST_NOTES.append(msg)

def _huff_fast_failed(dev, e: Exception):
    """A kernel raised after the start-up self-test had passed: this device stays on the torch path from now on (the
    caller redoes the current message with the reference, so nothing wrong leaves the process)."""
    _HUFF_FAST[torch.cuda.current_device() if dev.index is None else dev.index] = False
    _huff_fast_note(f"CODEC_HUFF_FAST switched OFF on {dev} after a kernel error ({type(e).__name__}: {str(e)[:300]}); "
                    f"using the torch path")

def _huff_fast_fits(n: int, alph: list, g: int) -> bool:
    """Shapes the kernels cover: whole lanes, byte symbols, every bit position of the blob within int32, every
    launch grid within CUDA's limits."""
    return n >= g and n % g == 0 and max(alph) <= 256 and (12 * len(alph) + 32) * n + 8 * sum(alph) < 2 ** 30 \
        and n <= 65535 * 256        # k_hist's launch grid: at most 65535 blocks of 256 tokens

def _huff_enc(sym: Tensor, alph: list, g: int) -> Tensor:
    """Entropy-code sym [n, S] uint8 (column j < alph[j]) -> blob bytes; the format is in _huff_encode."""
    K = _huff_fast(sym.device)
    if K is not None and _huff_fast_fits(sym.shape[0], alph, g):
        try:
            blob = _huff_encode_fast(K, sym, alph, g)
        except Exception as e:
            _huff_fast_failed(sym.device, e)
            blob = None
        if blob is not None:
            return blob
    return _huff_encode(sym.long(), alph, g)

def _huff_dec(by: Tensor, n: int, alph: list, g: int, need_used: bool = False):
    """Inverse of _huff_enc -> (sym [n, len(alph)] of an integer dtype, bytes consumed (fast path: only on request))."""
    K = _huff_fast(by.device)
    if K is not None and _huff_fast_fits(n, alph, g) and by.numel() >= (sum(alph) + 1) // 2 + 5:
        try:
            r = _huff_decode_fast(K, by.contiguous(), n, alph, g, need_used)
        except Exception as e:
            _huff_fast_failed(by.device, e)
            r = None
        if r is not None:
            return r
    return _huff_decode(by, n, alph, g)

def _bitpack_wide(v: Tensor, bits: int) -> Tensor:
    """int64 values < 2^bits (bits <= 62), flat -> ceil(n*bits/8) bytes, LSB first."""
    sh = torch.arange(bits, dtype=torch.int64, device=v.device)
    b = ((v.view(-1, 1) >> sh) & 1).to(torch.uint8).view(-1)
    b = F.pad(b, (0, (-b.numel()) % 8))
    return (b.view(-1, 8) << _ar(8, v.device)).sum(1, dtype=torch.int32).to(torch.uint8)

def _bitunpack_wide(by: Tensor, n: int, bits: int) -> Tensor:
    b = ((by.unsqueeze(1) >> _ar(8, by.device)) & 1).view(-1)[:n * bits].view(n, bits).to(torch.int64)
    return (b << torch.arange(bits, dtype=torch.int64, device=by.device)).sum(1)

_TOKMAX_ZERO = 63      # scale code of an all-zero token (reconstructed as exact zeros)

def _tokmax_scale(base: Tensor, code: Tensor) -> Tensor:
    """Token scale from the header maximum and the 6-bit code: base * 2^(-code/8). Same float32 ops on both sides."""
    return base * torch.exp2(code.to(torch.float32) * (-1.0 / 8.0))

def _tokmax_radix(lev: int, g: int, device) -> Tensor:
    return torch.tensor([lev ** i for i in range(g)], dtype=torch.int64, device=device)

def _encode_frame_tokmax(seg: Tensor, backward: bool, lev: int) -> Tensor:
    """tokmax frame: [seed 4][base f32 4][6-bit scale codes][mixed-radix codes][ids]. z_hat = (q + 1/2 - u -
    (L-1)/2) * step_t with step_t = 2 scale_t / (L-1), scale_t >= absmax_t, u ~ U[0,1) shared: the error is uniform
    in (-step_t/2, step_t/2], zero-mean, and no value is ever clipped."""
    K = CODEC["K"]
    fr, T = seg.shape[0], seg.shape[1]
    z = seg[..., :K].float()
    amax = z.abs().amax(-1)                                               # [fr, T]
    base = amax.max().clamp_min(1e-30).to(torch.float32).view(1)
    code = torch.floor(8.0 * torch.log2(base / amax.clamp_min(1e-38))).clamp_(0, _TOKMAX_ZERO - 1)
    code = torch.where(amax > 0, code, torch.full_like(code, _TOKMAX_ZERO)).to(torch.uint8)
    scale = _tokmax_scale(base, code)
    # the grid point just below the exact ratio can fall short by float rounding: step one grid point up
    short = (scale < amax) & (code > 0) & (code < _TOKMAX_ZERO)
    code = torch.where(short, code - 1, code)
    scale = _tokmax_scale(base, code)
    step = (2.0 / (lev - 1)) * scale.unsqueeze(-1)
    seed = _next_seed(backward)
    u = _dither(seed, z.shape, z.device) + 0.5                            # U[0, 1)
    q = torch.floor(z / step + 0.5 * (lev - 1) + u).clamp_(0, lev - 1)
    if CODEC["DIAG"]:
        zh = (q + 0.5 - u - 0.5 * (lev - 1)) * step
        zh = torch.where((code == _TOKMAX_ZERO).unsqueeze(-1), torch.zeros_like(zh), zh)
        _diag("bwd" if backward else "fwd", z, zh, q, 1)
    q = q.to(torch.int64).view(fr * T, K)
    g, bg, rem, brem = _radix_plan(lev, K)
    parts = [torch.tensor([seed], dtype=torch.int32, device=seg.device).view(torch.uint8), base.view(torch.uint8),
             _bitpack(code.view(-1), 6)]
    ng = K // g
    parts.append(_bitpack_wide((q[:, :ng * g].reshape(-1, g) * _tokmax_radix(lev, g, seg.device)).sum(1), bg))
    if rem:
        parts.append(_bitpack_wide((q[:, ng * g:] * _tokmax_radix(lev, rem, seg.device)).sum(1), brem))
    if CODEC_IDS_ON_WIRE and not backward:
        parts.append(seg[..., K].contiguous().view(torch.uint8).view(-1))
    return torch.cat(parts)

def _decode_frame_tokmax(by: Tensor, fr: int, T: int, C: int, backward: bool, lev: int) -> Tensor:
    K = CODEC["K"]
    L = codec_layout(fr, backward, T)
    ntok = fr * T
    out = torch.zeros(fr, T, C, dtype=torch.bfloat16, device=by.device)
    seed = int(by[0:4].clone().view(torch.int32).item())
    base = by[4:8].clone().view(torch.float32)
    o = 8
    code = _bitunpack(by[o:o + L["tscale"]], ntok, 6).view(fr, T)
    o += L["tscale"]
    g, bg, rem, brem = _radix_plan(lev, K)
    ng = K // g
    nb = (ntok * ng * bg + 7) // 8
    v = _bitunpack_wide(by[o:o + nb], ntok * ng, bg)
    q = (torch.div(v.unsqueeze(1), _tokmax_radix(lev, g, by.device), rounding_mode="floor") % lev).view(ntok, ng * g)
    o += nb
    if rem:
        v = _bitunpack_wide(by[o:o + (ntok * brem + 7) // 8], ntok, brem)
        q = torch.cat([q, torch.div(v.unsqueeze(1), _tokmax_radix(lev, rem, by.device), rounding_mode="floor") % lev], 1)
    step = (2.0 / (lev - 1)) * _tokmax_scale(base, code).unsqueeze(-1)
    u = _dither(seed, (fr, T, K), by.device) + 0.5
    zh = (q.view(fr, T, K).float() + 0.5 - u - 0.5 * (lev - 1)) * step
    zh = torch.where((code == _TOKMAX_ZERO).unsqueeze(-1), torch.zeros_like(zh), zh)
    out[..., :K] = zh.to(torch.bfloat16)
    o = L["total"] - L["ids"]
    if L["ids"]:
        out[..., K] = by[o:o + L["ids"]].clone().view(torch.bfloat16).view(fr, T)
    return out

def _encode_frame(seg: Tensor, backward: bool) -> Tensor:
    """[fr, T, C] bf16 -> frame bytes (uint8, length codec_layout(fr, backward)['total'])."""
    K = CODEC["K"]
    if _levels(backward):
        return _encode_frame_tokmax(seg, backward, _levels(backward))
    bits, rnd, clip = _leg(backward)
    fr, T = seg.shape[0], seg.shape[1]
    z = seg[..., :K]
    parts = []
    if bits is None:
        parts.append(z.contiguous().view(torch.uint8).view(-1))
    else:
        zf = z.float()
        keep, esc_parts = None, []
        if CODEC["ESCAPE"] > 0:      # the largest-norm tokens of every row travel raw and leave the statistics
            idx = zf.square().sum(-1).topk(CODEC["ESCAPE"], dim=1).indices                 # [fr, e]
            keep = torch.ones(fr, T, dtype=torch.bool, device=seg.device)
            keep.scatter_(1, idx, False)
            vals = torch.gather(z, 1, idx.unsqueeze(-1).expand(-1, -1, K)).contiguous()   # [fr, e, K] bf16
            esc_parts = [idx.to(torch.int16).contiguous().view(torch.uint8).view(-1), vals.view(torch.uint8).view(-1)]
        ts_bytes = None
        if _tscale(backward):        # per-token log2 scale, then per-channel steps on the normalised tokens
            rms = zf.square().mean(-1).sqrt()
            e = torch.where(rms > 0, (4 * torch.log2(rms.clamp_min(1e-38))).round() + 128,
                            torch.zeros_like(rms)).clamp(0, 255)
            e = torch.where((rms > 0) & (e == 0), torch.ones_like(e), e).to(torch.uint8)
            ts = _tscale_decode(e).unsqueeze(-1)
            zf = zf / torch.where(ts > 0, ts, torch.ones_like(ts))
            ts_bytes = e.view(-1)
        step = _step(zf, bits, clip, keep)
        y = zf / step.float()
        half = 2 ** (bits - 1)
        u = None
        if rnd == "rtn":
            q = torch.floor(y)
        elif rnd == "sr":
            q = torch.floor(y - 0.5 + torch.rand_like(y))
        else:
            seed = _next_seed(backward)
            u = _dither(seed, y.shape, y.device)
            q = torch.floor(y + u)
            parts.append(torch.tensor([seed], dtype=torch.int32, device=seg.device).view(torch.uint8))
        clipped = ((q < -half) | (q > half - 1)) if CODEC["DIAG"] else None
        q = (q.clamp_(-half, half - 1) + half).to(torch.uint8)
        if CODEC["ENTROPY"]:
            key = ("bwd" if backward else "fwd", bits)
            if key not in _CODEC_STATS:
                _CODEC_STATS[key] = torch.zeros(K * 2 ** bits, dtype=torch.float64, device=seg.device)
            idx_e = q.view(-1, K).long() + (2 ** bits) * torch.arange(K, device=seg.device)
            _CODEC_STATS[key] += torch.bincount(idx_e.view(-1), minlength=K * 2 ** bits).double()
        if CODEC["DIAG"]:
            r = q.float() - half + 0.5 - (u if u is not None else 0)
            zh = r * step.float()
            if ts_bytes is not None:
                zh = zh * _tscale_decode(ts_bytes.view(fr, T)).unsqueeze(-1)
            if keep is not None:
                zh = torch.where(keep.unsqueeze(-1), zh, z.float())
            if keep is not None:
                clipped = clipped & keep.unsqueeze(-1)
            _diag("bwd" if backward else "fwd", z.float(), zh, q, bits, clipped)
        parts.append(step.contiguous().view(torch.uint8).view(-1))
        if _huff(backward):     # lossless: the same scale bytes and codes, entropy-coded
            cols = ([ts_bytes.view(-1, 1)] if ts_bytes is not None else []) + [q.view(-1, K)]
            alph = ([256] if ts_bytes is not None else []) + [2 ** bits] * K
            blob = _huff_enc(torch.cat(cols, 1), alph, CODEC["HUFF"])
            plain = (fr * T if ts_bytes is not None else 0) + (fr * T * K * bits + 7) // 8
            if blob.numel() < plain:        # flag byte 0: entropy-coded
                parts += [torch.zeros(1, dtype=torch.uint8, device=seg.device), blob]
                if CODEC["HUFF_CHECK"]:
                    back, nused = _huff_dec(F.pad(blob, (0, 8)), fr * T, alph, CODEC["HUFF"], True)
                    assert nused == blob.numel() and torch.equal(back.to(torch.uint8), torch.cat(cols, 1)), "CODEC_HUFF round trip"
                    if _huff_fast(blob.device) is not None:     # and the reference decoder reads the fast encoder's bytes
                        back, nused = _huff_decode(F.pad(blob, (0, 8)), fr * T, alph, CODEC["HUFF"])
                        assert nused == blob.numel() and torch.equal(back.to(torch.uint8), torch.cat(cols, 1)), "CODEC_HUFF reference decode"
                    _HUFF_CHECKED[0] += 1
            else:                           # flag byte 1: the plain fixed-width body (never larger than without HUFF + 5 B)
                parts.append(torch.ones(1, dtype=torch.uint8, device=seg.device))
                if ts_bytes is not None:
                    parts.append(ts_bytes)
                parts.append(_bitpack(q.view(-1), bits))
        else:
            if ts_bytes is not None:
                parts.append(ts_bytes)
            parts += esc_parts
            parts.append(_bitpack(q.view(-1), bits))
    if CODEC_IDS_ON_WIRE and not backward:
        parts.append(seg[..., K].contiguous().view(torch.uint8).view(-1))
    if _huff(backward):         # variable-length frame: its own length leads
        body = torch.cat(parts)
        return torch.cat([torch.tensor([body.numel() + 4], dtype=torch.int32, device=seg.device).view(torch.uint8), body])
    return torch.cat(parts)

def _decode_frame(by: Tensor, fr: int, T: int, C: int, backward: bool) -> Tensor:
    """Inverse of _encode_frame: frame bytes -> [fr, T, C] bf16 (id slot carries the ids forward, 0 backward)."""
    K = CODEC["K"]
    if _levels(backward):
        return _decode_frame_tokmax(by, fr, T, C, backward, _levels(backward))
    bits, rnd, _ = _leg(backward)
    L = codec_layout(fr, backward, T)
    out = torch.zeros(fr, T, C, dtype=torch.bfloat16, device=by.device)
    if bits is None:
        out[..., :K] = by[:L["codes"]].clone().view(torch.bfloat16).view(fr, T, K)
    else:
        hf = _huff(backward)
        if hf:                  # [frame length 4] leads; ids are the frame's last bytes
            flen = int(by[0:4].clone().view(torch.int32).item())
            by = by[4:flen]
        seed = int(by[0:4].clone().view(torch.int32).item()) if L["seed"] else None
        o = L["seed"]
        groups = 1 if CODEC["SCALE"] == "channel" else fr
        step = by[o:o + L["scales"]].clone().view(torch.bfloat16).float().view(groups, 1, K)
        o += L["scales"]
        if hf:
            raw_body = int(by[o].item()) == 1
            o += 1
            if raw_body:
                ts = _tscale_decode(by[o:o + L["tscale"]].view(fr, T)).unsqueeze(-1) if L["tscale"] else None
                o += L["tscale"]
                qh = _bitunpack(by[o:o + L["codes"]], fr * T * K, bits).view(fr, T, K).float() - 2 ** (bits - 1) + 0.5
            else:
                alph = ([256] if L["tscale"] else []) + [2 ** bits] * K
                symh, _used = _huff_dec(by[o:], fr * T, alph, CODEC["HUFF"])
                ts = _tscale_decode(symh[:, 0].to(torch.uint8).view(fr, T)).unsqueeze(-1) if L["tscale"] else None
                qh = symh[:, -K:].reshape(fr, T, K).float() - 2 ** (bits - 1) + 0.5
            if seed is not None:
                qh = qh - _dither(seed, qh.shape, qh.device)
            zh = qh * step
            if ts is not None:
                zh = zh * ts
            out[..., :K] = zh.to(torch.bfloat16)
            if L["ids"]:
                out[..., K] = by[by.numel() - L["ids"]:].clone().view(torch.bfloat16).view(fr, T)
            return out
        ts = _tscale_decode(by[o:o + L["tscale"]].view(fr, T)).unsqueeze(-1) if L["tscale"] else None
        o += L["tscale"]
        e = CODEC["ESCAPE"]
        if e:
            idx = by[o:o + L["esc_idx"]].clone().view(torch.int16).long().view(fr, e)
            o += L["esc_idx"]
            vals = by[o:o + L["esc_val"]].clone().view(torch.bfloat16).view(fr, e, K)
            o += L["esc_val"]
        q = _bitunpack(by[o:o + L["codes"]], fr * T * K, bits).view(fr, T, K).float() - 2 ** (bits - 1) + 0.5
        if seed is not None:
            q = q - _dither(seed, q.shape, q.device)
        zh = q * step
        if ts is not None:
            zh = zh * ts
        zh = zh.to(torch.bfloat16)
        if e:
            zh.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, K), vals)
        out[..., :K] = zh
    o = L["total"] - L["ids"]
    if L["ids"]:
        out[..., K] = by[o:o + L["ids"]].clone().view(torch.bfloat16).view(fr, T)
    return out

def codec_diag_report() -> list[str]:
    lines = [f"CODEC_HUFF_CHECK frames verified on this rank: {_HUFF_CHECKED[0]}"] if _HUFF_CHECKED[0] else []
    lines += _HUFF_FAST_NOTES       # fast-path state changes since the last report (this rank)
    _HUFF_FAST_NOTES.clear()
    for leg in ("fwd", "bwd"):
        v = _CODEC_STATS.get(("diag", leg))
        if v is None:
            continue
        v = v.clone()
        if dist.is_initialized():
            dist.all_reduce(v)
        n = v[6].item()
        lines.append(f"CODEC_DIAG {leg}: relMSE all {v[0].item() / max(v[1].item(), 1e-30):.3e}, 99%-typical tokens "
                     f"{v[2].item() / max(v[3].item(), 1e-30):.3e}; max/median token norm {v[4].item() / n:.1f}; "
                     f"codes in the 2 central levels {v[5].item() / n:.3f}; clipped values {v[7].item() / n:.2e} "
                     f"carrying {v[8].item() / max(v[0].item(), 1e-30):.3f} of the error; frames {int(n)}")
        _CODEC_STATS[("diag", leg)] = torch.zeros_like(v)
    return lines

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes.
    lowrank: t is [rows, T, K(+1)]; one frame per real message (CODEC["MSG_ROWS"] rows), frames back to back,
    payload = [rows, E] bf16 container of the bytes (same shape on both legs), n = exact frame bytes."""
    if not CODEC_ON:
        return t.detach().clone(), t.numel() * t.element_size()
    rows, T, C = t.shape
    fr = _frame_rows(rows)
    frames = [_encode_frame(t[i:i + fr].detach(), backward) for i in range(0, rows, fr)]
    flat = torch.cat(frames)
    shape = codec_payload_shape(rows)
    payload = torch.zeros(shape[0] * shape[1] * 2, dtype=torch.uint8, device=t.device)
    assert flat.numel() <= payload.numel(), (flat.numel(), payload.numel())
    payload[:flat.numel()] = flat
    return payload.view(torch.bfloat16).view(shape), flat.numel()

# Only the two synchronous stage calls for a given training message share this frame.
FAST_REPLAY_INPUT = _env("FAST_REPLAY_INPUT", False, bool)
_replay_input = ContextVar("replay_input", default=None)

@contextmanager
def replay_input_scope(frame):
    if frame is None:
        yield
        return
    token = _replay_input.set(frame)
    try:
        yield
    finally:
        _replay_input.reset(token)

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    if not CODEC_ON:
        return payload.view(dtype).view(shape)
    frame = _replay_input.get() if FAST_REPLAY_INPUT and not backward else None
    if frame:
        return frame.pop()
    rows, T, C = shape
    fr = _frame_rows(rows)
    by = payload.contiguous().view(torch.uint8).view(-1)
    F_ = codec_layout(fr, backward, T)["total"]
    if _huff(backward):         # variable-length frames back to back, each led by its own length
        outs, o = [], 0
        for _ in range(rows // fr):
            flen = int(by[o:o + 4].clone().view(torch.int32).item())
            outs.append(_decode_frame(by[o:o + flen], fr, T, C, backward))
            o += flen
        out = torch.cat(outs).to(dtype)
    else:
        out = torch.cat([_decode_frame(by[j * F_:(j + 1) * F_], fr, T, C, backward) for j in range(rows // fr)]).to(dtype)
    if frame is not None:
        frame.append(out.detach())
    return out

def codec_entropy_report() -> list[str]:
    """Ideal (empirical, per-channel static) entropy of the quantised symbols vs the fixed-width bits."""
    lines = []
    for (leg, bits), h in sorted((k, v) for k, v in _CODEC_STATS.items() if k[0] != "diag"):
        h = h.view(CODEC["K"], 2 ** bits)
        p = h / h.sum(1, keepdim=True).clamp_min(1)
        H_ch = -(p * p.clamp_min(1e-30).log2()).sum(1).mean().item()
        pp = h.sum(0) / h.sum().clamp_min(1)
        H_pool = -(pp * pp.clamp_min(1e-30).log2()).sum().item()
        lines.append(f"CODEC_ENTROPY {leg}: {bits} bits/coord fixed; empirical entropy per-channel {H_ch:.3f}, pooled "
                     f"{H_pool:.3f} bits/coord -> ideal coder saves {CODEC['K'] * (bits - H_ch) / 8:.2f} B/token "
                     f"on this leg (K={CODEC['K']}; symbols counted {int(h.sum().item()):,})")
    return lines


# ---- TIMING_DETAIL: time spent in the codec (encode / decode in-graph, pack / unpack on the wire), per rank ----
CODEC_TIME = [0.0]

def _codec_timed(fn):
    @torch.compiler.disable   # the codec functions are already outside the compiled graph (graph break)
    def wrapped(*a, **k):
        if os.environ.get("TIMING_DETAIL", "0") != "1":
            return fn(*a, **k)
        torch.cuda.current_stream().synchronize()
        t0 = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.current_stream().synchronize()
        CODEC_TIME[0] += time.perf_counter() - t0
        return out
    wrapped.__name__ = fn.__name__
    return wrapped

if CODEC_ON:   # the frozen frame calls the module-level pack / unpack at call time, so it sees the wrappers
    encode, decode, pack, unpack = map(_codec_timed, (encode, decode, pack, unpack))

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
        if self.is_first:
            self.embed, self.norm1 = gpt.embed, gpt.norm1
            if gpt.tok_up is not None:
                self.tok_up = gpt.tok_up
        self.block = gpt.bodies[stage_index]              # STAGE_LAYERS[s] blocks (upstream: 1 layer per stage)
        if _env("FAST_FP8_MLP", False, bool) and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
            up_only = _env("FAST_FP8_UP_ONLY", False, bool)
            wide_down = _env("FAST_FP8_WIDE_DOWN", False, bool)
            for layer in self.block.layers:
                for linear in (layer.mlp.fc, layer.mlp.proj):
                    linear.fp8_body = linear.in_features % 16 == linear.out_features % 16 == 0
                if up_only or (wide_down and self.is_last):
                    layer.mlp.proj.fp8_body = False
                elif wide_down:
                    # Trained squared-ReLU tails grow sharply on the penultimate stage.
                    layer.mlp.proj.fp8_activation_multiplier = 1. / 16 if stage_index == num_stages - 2 else 0.5
        if mcfg["SIDE"] != "none":                        # (twin) token-id side inputs; nn.Identity = off
            self.side_resid = gpt.side_resid[stage_index]
            self.side_value = gpt.side_value[stage_index]

        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
            if gpt.ptr is not None:   # (twin feat/arch5) copy pointer: parameters of the last stage
                self.ptr = gpt.ptr
        # boundary codec: encoder of the outbound boundary, decoder of the inbound one, this stage's anchor
        self.codec = gpt.codec[stage_index] if CODEC_ON else None   # its parameters are named "codec.*"
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, PIPE_DEBUG_DIMS or codec_wire_dim(gpt.model_dim)), torch.bfloat16)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, ids: Tensor = None,
                win: Tensor = None, shard_start: Tensor = None):
        # win: int32 scalar tensor, the attention window of this microbatch (stream attention; a graph input, so the
        #   window warmup recompiles nothing, and every microbatch keeps its own tensor until its backward)
        # ids: this microbatch's token ids read from the loader -- only with PIPE_LOCAL_IDS (stream attention
        # without ids on the wire); otherwise stage 0 has them and later stages decode them from the wire
        tokens = None
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.embed(x)
            if mcfg["EMBED_RANK"]:
                x = self.tok_up(x)
            x = self.norm1(x)
            x = codec_inject(x, tokens, self.codec)
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, tokens = decode(x, self.codec, ids if CODEC_LOCAL_IDS else None)
        if ids is not None:
            tokens = ids
        actx = stream_attn_ctx(tokens, win, x.size(0) * 1024, shard_start) if STREAM else None
        ve = None
        if mcfg["SIDE"] != "none":
            if isinstance(self.side_resid, SideInput):
                x = x + self.side_resid(tokens)            # (twin) + side_s(ids) at the stage entry
            if isinstance(self.side_value, SideInput):
                ve = self.side_value(tokens)               # (twin) added to V of every block of the stage

        x = self.block(x, actx, ve)
        if self.is_last:                 # returns the per-microbatch loss scalar
            if FAST_SOFTCAP:
                hn = self.norm2(x)
                if VAL_HEAD_ROWS and not torch.is_grad_enabled():   # validation: head over row chunks
                    if A5["PTR"]:
                        return ptr_loss(self.ptr, hn, None, targets, tokens, x.size(0) if STREAM else 0, None,
                                        shard_start, raw_logits=True, head=(self.proj, VAL_HEAD_ROWS))
                    t = targets.reshape(-1)
                    keep = t != -100
                    lse, selected = head_stats_rows(self.proj, hn, torch.where(keep, t, 0)[:, None], -1, VAL_HEAD_ROWS)
                    return torch.where(keep, lse - selected[:, 0], 0.).sum()
                raw = self.proj(hn)
                if A5["PTR"]:
                    return ptr_loss(self.ptr, hn, raw, targets, tokens, x.size(0) if STREAM else 0, None,
                                    shard_start, raw_logits=True)
                t = targets.reshape(-1)
                keep = t != -100
                idx = torch.where(keep, t, 0)[:, None]
                lse, selected = SoftcapStats.apply(raw.flatten(0, 1), idx, -1)
                return torch.where(keep, lse - selected[:, 0], 0.).sum()
            if A5["PTR"]:                # (twin feat/arch5) copy-pointer mixture replaces the next-token CE. The pointer's
                # stream is this stage's attention stream: the whole message with ATTN=stream, one row otherwise
                hn = self.norm2(x)
                logits = self.proj(hn).float()
                logits = 15 * logits * (logits.square() + 15**2).rsqrt()
                return ptr_loss(self.ptr, hn, logits, targets, tokens, x.size(0) if STREAM else 0, None, shard_start)
            logits = self.proj(self.norm2(x)).float()
            logits = 15 * logits * (logits.square() + 15**2).rsqrt()
            return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        x = encode(x, tokens, self.codec)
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
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.plus = None   # options of muon_plus_step (SOAP / mu schedule); None = upstream's step below, verbatim

    @torch.no_grad()
    def step(self):
        if self.plus is not None:
            return muon_plus_step(self)
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])


# ---- Muon "plus" path, ported from twin/train_twin.py (feat/arch @4d2eaa1): SOAP preconditioning of the
# Nesterov momentum before Newton-Schulz, and a Muon momentum schedule. Knob names and defaults as the twin's
# (only these optimizer knobs are ported; the twin's NorMuon / norm controls / sharding / batching are not).
#   SOAP           1: two-sided SOAP on the Nesterov momentum before NS (twin "plus" step: eager momentum, compiled NS)
#   SOAP_REFRESH   tick (= one refresh per tick: every update at PIPE_UPDATE=tick, every M at mb) | integer updates
#   SOAP_BETA, SOAP_BETA2   0.9, 0.9 (EMA of the Kronecker factors per refresh; second moment of the projection)
#   MUON_MU        0.95 (upstream's value);  MUON_MU_WARMUP  ticks of linear warmup from MUON_MU_START (0.85);
#   MUON_MU_COOLDOWN, MUON_MU_END  last ticks before the schedule end over which mu goes linearly to MUON_MU_END
# Any of SOAP / mu warmup / mu cooldown switches Muon (and the codec's CodecMuon, mu only) to the plus step, as in
# the twin. Per stage: every rank runs it on its own stage's matrices (the twin runs it on all, same per-matrix math).
ocfg = dict(
    SOAP=_env("SOAP", False, bool),
    SOAP_REFRESH=_env("SOAP_REFRESH", "tick"),
    SOAP_BETA=_env("SOAP_BETA", 0.9, float),
    SOAP_BETA2=_env("SOAP_BETA2", 0.9, float),
    MUON_MU=_env("MUON_MU", 0.95, float),
    MUON_MU_WARMUP=_env("MUON_MU_WARMUP", 0, int),
    MUON_MU_START=_env("MUON_MU_START", 0.85, float),
    MUON_MU_COOLDOWN=_env("MUON_MU_COOLDOWN", 0, int),
    MUON_MU_END=_env("MUON_MU_END", 0.85, float),
    # delay compensation (twin feat/optim + feat/bigbatch CDP-v2), see "Optimizer windows"
    EF=_env("EF", "none"),             # none | var | const
    EF_LAMBDA=_env("EF_LAMBDA", 1.0, float),
    WP_C=_env("WP_C", 0.0, float),
    EMAN_GAMMA=_env("EMAN_GAMMA", 0.99, float),   # beta of the WP velocity B (the twin shares it with EMAN, not ported)
    COMP_STAGES=_env("COMP_STAGES", ""),          # stages on which EF and WP act ("" = every delayed stage)
    OPT_STAGE_VARIANT=_env("OPT_STAGE_VARIANT", ""),
)
assert ocfg["EF"] in ("none", "var", "const"), ocfg["EF"]
# (twin feat/twin-asm OPT_STAGE_VARIANT, plain entries soap | muon only) "v0,...,v7": rank r's model Muon (the
# stage's matrices) runs SOAP-Muon (`soap`, needs SOAP=1) or plain Muon (`muon`: Nesterov momentum -> NS -> scale,
# no SOAP state, nothing queued for the deferred refresh). Momentum and its schedule, WD, LR and the per-stage
# window rule, AdamW groups, EF / WP and the codec's Muons are unchanged. As in the twin, a set knob switches every
# rank to the plus step. "" (default) = today's optimizer. Twin's split entries soap@S+V and eqr/arbor/aurora: not ported.
STAGE_VARIANTS = [v.strip() for v in ocfg["OPT_STAGE_VARIANT"].split(",")] if ocfg["OPT_STAGE_VARIANT"] else None
if STAGE_VARIANTS is not None:
    assert len(STAGE_VARIANTS) == NUM_STAGES and all(v in ("soap", "muon") for v in STAGE_VARIANTS), \
        f"OPT_STAGE_VARIANT={ocfg['OPT_STAGE_VARIANT']!r}: expected {NUM_STAGES} entries, each soap | muon " \
        "(the twin's eqr / arbor / aurora and split soap@S+V entries are not ported to the pipeline)"
    assert ocfg["SOAP"] or "soap" not in STAGE_VARIANTS, "OPT_STAGE_VARIANT: a 'soap' stage needs SOAP=1"
MUON_PLUS = bool(ocfg["SOAP"] or ocfg["MUON_MU_WARMUP"] > 0 or ocfg["MUON_MU_COOLDOWN"] > 0
                 or STAGE_VARIANTS is not None)

def stage_soap(r: int):
    """SOAP switch of rank r's model Muon: None = the SOAP knob (knob unset), else its OPT_STAGE_VARIANT entry."""
    return None if STAGE_VARIANTS is None else STAGE_VARIANTS[r] == "soap"
_NS_COMPILED = []

def _ns(X: Tensor) -> Tensor:
    """Newton-Schulz of one matrix, compiled per shape (no float arguments, so no recompiles on schedules)."""
    if not _NS_COMPILED:
        _NS_COMPILED.append(torch.compile(zeropower_via_newtonschulz5, dynamic=False))
    return _NS_COMPILED[0](X)

FAST_SOAP_BF16 = _env("FAST_SOAP_BF16", False, bool)
FAST_SOAP_BF16_PRECOND = _env("FAST_SOAP_BF16_PRECOND", False, bool)


def soap_accumulate(st, g: Tensor):
    """Kronecker statistics of the raw gradient, summed until the next eigenbasis refresh."""
    g = g.float()
    if "SL" not in st:
        st["SL"] = torch.zeros(g.size(0), g.size(0), device=g.device)
        st["SR"] = torch.zeros(g.size(1), g.size(1), device=g.device)
        st["cnt"] = 0
    st["SL"].addmm_(g, g.T)
    st["SR"].addmm_(g.T, g)
    st["cnt"] += 1

def soap_precondition(st, U: Tensor, beta2: float) -> Tensor:
    """Adam-style whitening of U in the eigenbasis (Q_L, Q_R); Frobenius norm of U restored. Identity before the first
    basis exists. V is the second moment of the projected momentum (track 3 #44), no bias correction."""
    if "QL" not in st:
        return U
    QL, QR = st["QL"], st["QR"]
    Uf = U.float()
    if FAST_SOAP_BF16_PRECOND:
        QL, QR = QL.bfloat16(), QR.bfloat16()
        left = QL.T @ Uf.bfloat16()
        P = torch.mm(left, QR, out_dtype=torch.float32) if Uf.is_cuda else left.float() @ QR.float()
    else:
        P = QL.T @ Uf @ QR
    st["V"].mul_(beta2).addcmul_(P, P, value=1 - beta2)
    white = P / st["V"].clamp_min(1e-16).sqrt()
    if FAST_SOAP_BF16_PRECOND:
        left = QL @ white.bfloat16()
        Ut = torch.mm(left, QR.T, out_dtype=torch.float32) if Uf.is_cuda else left.float() @ QR.T.float()
    else:
        Ut = QL @ white @ QR.T
    return Ut * (Uf.norm() / Ut.norm().clamp_min(1e-30))

def soap_maybe_refresh(st, period: int, beta_s: float):
    """Every `period` updates: L, R <- EMA of the mean accumulated statistics; the basis is a full eigh the first time
    the statistics are non-zero, then one power iteration + QR per side, columns sorted by diag(Q^T L Q) with V
    permuted to match."""
    if st.get("cnt", 0) < period:
        return
    SL, SR = st["SL"] / st["cnt"], st["SR"] / st["cnt"]
    if "L" not in st:
        st["L"], st["R"] = SL, SR
    else:
        st["L"].lerp_(SL, 1 - beta_s)
        st["R"].lerp_(SR, 1 - beta_s)
    st["SL"].zero_(); st["SR"].zero_(); st["cnt"] = 0
    if "QL" not in st:
        if st["L"].trace().item() <= 0:      # e.g. fc behind a zero-initialised mlp.proj: no signal yet
            return
        for side, key in (("L", "QL"), ("R", "QR")):
            try:     # fp32 eigh (fp64 is ~60x slower on L40S); fp64 only if cuSOLVER fails to converge
                _, Q = torch.linalg.eigh(st[side])
            except Exception:
                _, Q = torch.linalg.eigh(st[side].double())
            st[key] = Q.flip(-1).float().contiguous()   # descending eigenvalues
        st["V"] = torch.zeros(st["L"].size(0), st["R"].size(0), device=st["L"].device)
        return
    for side, key, dim in (("L", "QL", 0), ("R", "QR", 1)):
        if FAST_SOAP_BF16:
            stat, basis = st[side].bfloat16(), st[key].bfloat16()
            # CPU reference rounds the inputs identically and has no mixed-output GEMM.
            LQ = torch.mm(stat, basis, out_dtype=torch.float32) if stat.is_cuda else stat.float() @ basis.float()
        else:
            LQ = st[side] @ st[key]
        order = torch.argsort((st[key] * LQ).sum(0), descending=True)
        st[key] = torch.linalg.qr(LQ[:, order])[0].contiguous()
        st["V"] = st["V"].index_select(dim, order)

def muon_plus_options(updates_per_tick: float, soap: bool = None) -> dict:
    """(twin muon_plus_options, single rank, BETA_UNITS=update) refresh period and betas of the plus step."""
    # (twin) updates_per_tick < 1 with PIPE_ACCUM_MB > PIPE_M: "tick" then means every step
    refresh = max(1, updates_per_tick) if ocfg["SOAP_REFRESH"] == "tick" else int(ocfg["SOAP_REFRESH"])
    return dict(soap=ocfg["SOAP"] if soap is None else soap, soap_refresh=refresh,
                soap_beta=ocfg["SOAP_BETA"], soap_beta2=ocfg["SOAP_BETA2"])

# Deferred SOAP refresh (PIPE_OPT_OVERLAP=1, default). soap_maybe_refresh (eigenbasis power iteration + QR, the
# expensive part of the SOAP step) only consumes the statistics accumulated by this update and produces the basis
# the NEXT update preconditions with; it does not touch any weight. So the update applies the weights at once (the
# next forward needs them) and queues the refreshes; the schedule runs them one matrix per following op, issued
# right before that op's message retrieval, where the GPU work overlaps the wait for the wire. Every queued refresh
# is completed before the next update starts (start of muon_plus_step). Same operations on the same tensors in the
# same order per matrix as inline: bitwise the same optimizer trajectory (pipeline/check_soap_defer.py).
PIPE_OPT_OVERLAP = os.environ.get("PIPE_OPT_OVERLAP", "1") == "1"
FAST_SOAP_STREAMS = _env("FAST_SOAP_STREAMS", 0, int)  # concurrent independent deferred matrix refreshes
assert 0 <= FAST_SOAP_STREAMS <= 16
_SOAP_STREAMS = {}
SOAP_DEFERRED = []   # (state, period, beta_s) of matrices whose refresh is still pending

@torch.no_grad()
def soap_flush_deferred(n: int = None):
    """Run up to n (all if None) pending SOAP refreshes, oldest first."""
    k = len(SOAP_DEFERRED) if n is None else min(n, len(SOAP_DEFERRED))
    if FAST_SOAP_STREAMS > 1 and k > 1:
        st, period, _ = SOAP_DEFERRED[0]
        if st["SL"].is_cuda and st["cnt"] >= period:
            device = st["SL"].device
            current = torch.cuda.current_stream(device)
            if device not in _SOAP_STREAMS:
                _SOAP_STREAMS[device] = [torch.cuda.Stream(device=device) for _ in range(FAST_SOAP_STREAMS)]
            workers = _SOAP_STREAMS[device][:k]
            for stream in workers:
                stream.wait_stream(current)
            for i in range(k):
                st, period, beta = SOAP_DEFERRED.pop(0)
                worker = workers[i % len(workers)]
                with torch.cuda.stream(worker):
                    # A later partial flush can assign a matrix to a different worker. Its old
                    # basis and moment may lose their last reference while this worker reads them.
                    for key in ("QL", "QR", "V"):
                        if key in st:
                            st[key].record_stream(worker)
                    soap_maybe_refresh(st, period, beta)
            for stream in workers:
                current.wait_stream(stream)
            return
    for _ in range(k):
        st, period, beta_s = SOAP_DEFERRED.pop(0)
        soap_maybe_refresh(st, period, beta_s)

@torch.no_grad()
def muon_plus_step(opt: "Muon"):
    """(twin muon_plus_step without sharding / batching / NorMuon / norm controls) Muon with optional SOAP
    preconditioning; mu read per group every step (eager momentum, compiled NS)."""
    P = opt.plus
    if P["soap"]:   # the previous update's refreshes must be done before this update accumulates; a non-SOAP
        soap_flush_deferred()   # plus step (the codec's Muon, stepped right after) must not drain the queue
    items = [(p, g) for g in opt.param_groups for p in g["params"] if p.grad is not None]
    Us = []
    for p, g in items:
        st = opt.state[p]
        if "momentum" not in st:
            st["momentum"] = torch.zeros_like(p)
        grad = p.grad
        if P["soap"]:
            soap_accumulate(st, grad)
        st["momentum"].lerp_(grad, 1 - g["mu"])
        U = grad.lerp_(st["momentum"], g["mu"])
        if P["soap"]:
            U = soap_precondition(st, U, P["soap_beta2"])
        Us.append(U)
    Os = [_ns(U) for U in Us]
    for (p, g), O in zip(items, Os):
        st = opt.state[p]
        O = O * max(1, p.size(-2) / p.size(-1))**0.5
        if P["soap"]:
            if P.get("defer"):
                SOAP_DEFERRED.append((st, P["soap_refresh"], P["soap_beta"]))
            else:
                soap_maybe_refresh(st, P["soap_refresh"], P["soap_beta"])
        if g["weight_decay"]:
            p.mul_(1 - g["lr"] * g["weight_decay"])
        p.add_(O, alpha=-g["lr"])

def muon_mu_at(tick: float) -> float:
    """(twin) Muon momentum at a tick: warmup from MUON_MU_START, cooldown to MUON_MU_END before the schedule end."""
    mu = ocfg["MUON_MU"]
    w = ocfg["MUON_MU_WARMUP"]
    if w > 0 and tick < w:
        mu = ocfg["MUON_MU_START"] + (mu - ocfg["MUON_MU_START"]) * tick / w
    cdn = ocfg["MUON_MU_COOLDOWN"]
    end = PIPE_TRAIN_STEPS
    if cdn > 0 and tick > end - cdn:
        mu = mu + (ocfg["MUON_MU_END"] - mu) * min(1.0, (tick - (end - cdn)) / cdn)
    return mu


class CodecMuon(Muon):
    """(twin) Muon on the codec matrices (encoder d x K, decoder K x d, learned anchor map r x d); with
    CODEC_ORTHO the encoders are retracted to orthonormal columns (polar factor, fp32 Newton-Schulz) after
    every update."""
    def __init__(self, params, retract, **kw):
        super().__init__(params, **kw)
        self.retract = retract

    @torch.no_grad()
    def step(self):
        super().step()
        for p in self.retract:
            if p.grad is not None:   # polar factor by fp32 Newton-Schulz (cuSOLVER SVD fails on ~orthonormal input)
                X = p.float()
                X = X / (X.norm() / X.size(1) ** 0.5)
                for _ in range(8):
                    X = 1.5 * X - 0.5 * X @ (X.T @ X)
                p.copy_(X)

def build_codec_optimizers(stages) -> list:
    """(twin, with the twin's baseline hyperparameters written in) The codec parameters of the given stages:
    encoder/decoder/anchor map by CodecMuon (CODEC_LR, no weight decay), AE matrices by CodecMuon (CODEC_AE_LR),
    anchor tables (CODEC_LR_ANCHOR) and anchor gains (0.015) by AdamW without weight decay. They follow the LR
    schedule like every other group. In the pipeline each rank passes its own stage only: the encoder of
    boundary s -> s+1 is trained on rank s, the decoder on rank s+1, each by its own rank's optimizer."""
    if not CODEC_ON:
        return []
    cs = [st.codec for st in stages]
    mats = [p for c in cs for p in (c.enc, c.dec, c.anchor_map) if p is not None]
    encs = [c.enc for c in cs if c.enc is not None] if CODEC["ORTHO"] else []
    tables = [c.anchor_table for c in cs if c.anchor_table is not None]
    gains = [c.anchor_gain for c in cs if c.anchor_gain is not None]
    opts = []
    aes = [p for c in cs for p in (c.ae_w1, c.ae_w2, c.ae_w3, c.ae_w4) if p is not None]
    if aes:
        opts.append(CodecMuon(aes, [], lr=CODEC["AE_LR"], weight_decay=0.0, mu=0.95))
    if mats:
        opts.append(CodecMuon(mats, encs, lr=CODEC["LR"], weight_decay=0.0, mu=0.95))
    groups = ([dict(params=tables, lr=CODEC["LR_ANCHOR"])] if tables else []) + \
             ([dict(params=gains, lr=0.015)] if gains else [])
    if groups:
        opts.append(AdamW(groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0, fused=True))
    return opts


########################################
#         Continuous schedule          #
########################################
# A 1F1B pipeline that never drains. Design notes (numbers: notes/timing_study.md):
#
# * Op stream. Stage r runs F(0..W_r-1), then B(j), F(j+W_r), B(j+1), ... over the GLOBAL
#   microbatch index g = tick*M + i. W_r = 1 + K*(7-r) + EXTRA is the in-flight depth (K=1 is
#   torch 1F1B's warmup; K=2 doubles the depth gap between neighbours, which the simulator shows
#   keeps every inbound wire saturated). Microbatches in flight carry over tick boundaries.
# * Tick accounting. Tick t on stage r ends right before F((t+1)M - a_r), a_r = ceil(K r / 2):
#   the stage's position in the steady state at the moment stage 0 runs out of data. step(t) runs
#   the stage's stream up to that point; nothing else synchronises the ranks between val ticks.
#   Each tick consumes exactly the frozen loader's 512 rows (stage 0 forwards them, the last stage
#   uses their targets, possibly a tick later; middle stages ignore them).
# * Val ticks (PIPE_VAL=cut, default): a snapshot cut. In the tick before a val, every stage
#   stops at its tick end, then also processes every message its neighbours sent before THEIR
#   cut (at most one extra F and one extra B per stage) and HOLDS the resulting sends. So when
#   the frozen barrier stops the clock, no message is on any link and every message sent so far
#   has been received and billed by the meter inside the timed window. After val, the held sends
#   go out first, stamped after the barrier, i.e. billed inside the next window. The in-flight
#   microbatches simply wait in their stages during val (val uses the current weights and its own
#   chunk slot). PIPE_VAL=drain instead completes every forward and backward before the val
#   (exact flush, costs a pipeline fill + drain per val window).
# * Weight stashing. The optimizer updates the master parameters in place (upstream optimizers,
#   unchanged), possibly between a microbatch's F and B. Each forward runs on a snapshot
#   ("version") of the stage parameters, installed into the module; a new snapshot is made only
#   after an update. The microbatch's autograd graph keeps its version alive until its backward;
#   the backward runs with that version installed, and its parameter gradients are moved into
#   the masters' .grad right after. Hence F and B of a microbatch see the same weights
#   (PipeDream weight stashing); old versions are freed when the last microbatch using them has
#   finished. Needed because the compiled stage saves the fp32 masters for backward
#   (pipeline/check_stash.py: in-place updates then raise in backward). Cost: one copy of the
#   stage parameters per update; memory: one copy per distinct live version.
# * Recompute (PIPE_RECOMPUTE=1). Early stages hold up to W_r microbatch graphs; with recompute
#   the forward runs under no_grad and only the received payload (the chunk's recv buffer) is
#   kept; right before the backward the forward is re-run locally on that buffer with the stashed
#   version. The metered retrieval happens once, in the real forward; the recompute moves no data.
# * Transport. One 2-rank process group per link and direction, so a stage's sends never queue
#   behind an unrelated receive (no head-of-line blocking or cross-direction deadlock); each
#   message is the stage's own P2P op list (payload, frame count, sent_at stamp) posted in order.
#   Receives are posted only for messages inside the current step's targets, so no receive is
#   ever pending across a val barrier.

PIPE_M = int(os.environ.get("PIPE_M", "8"))
PIPE_MB_ROWS = int(os.environ.get("PIPE_MB_ROWS", "0"))
ROWS_PER_TICK = 512
assert 0 <= PIPE_MB_ROWS <= ROWS_PER_TICK and PIPE_MB_ROWS % 16 == 0, "PIPE_MB_ROWS must be 0 or 16..512 by 16"
CROSS_TICK = bool(PIPE_MB_ROWS and ROWS_PER_TICK % PIPE_MB_ROWS)
PIPE_UPDATE = os.environ.get("PIPE_UPDATE", "tick")
PIPE_K = int(os.environ.get("PIPE_K", "1"))
PIPE_EXTRA = int(os.environ.get("PIPE_EXTRA", "0"))
PIPE_W = os.environ.get("PIPE_W", "")   # optional explicit W_0,...,W_7 overriding 1 + PIPE_K*(7-r) + PIPE_EXTRA
PIPE_RECOMPUTE = os.environ.get("PIPE_RECOMPUTE", "0") == "1"
FAST_EARLY_REPLAY = _env("FAST_EARLY_REPLAY", False, bool)
PIPE_SPLIT = os.environ.get("PIPE_SPLIT", "0") == "1"
PIPE_VAL = os.environ.get("PIPE_VAL", "cut")
PIPE_LR_MUON = _env("PIPE_LR_MUON", 0.025, float)
PIPE_LR_SCALE = float(os.environ.get("PIPE_LR_SCALE", "1.0"))
PIPE_TRAIN_STEPS = int(os.environ.get("PIPE_TRAIN_STEPS", "3000"))
PIPE_COMPILE = os.environ.get("PIPE_COMPILE", "1") == "1"
PIPE_BACKEND = os.environ.get("PIPE_BACKEND", "nccl")
PIPE_LOG_TRAIN = os.environ.get("PIPE_LOG_TRAIN", "0") == "1"
PIPE_LOG_MEM = os.environ.get("PIPE_LOG_MEM", "0") == "1"
PIPE_FLUSH = os.environ.get("PIPE_FLUSH", "0") == "1"
PIPE_STOP_AFTER = int(os.environ.get("PIPE_STOP_AFTER", "0"))
PIPE_STOP_VAL = os.environ.get("PIPE_STOP_VAL", "0") == "1"   # test only: val at the PIPE_STOP_AFTER tick
STOP_AFTER_TARGET = os.environ.get("STOP_AFTER_TARGET", "0") == "1"   # (twin name) stop at the first val <= 3.276
PIPE_DEBUG_DIMS = int(os.environ.get("PIPE_DEBUG_DIMS", "0"))      # TEST ONLY, see encode()
PIPE_PG_TIMEOUT = float(os.environ.get("PIPE_PG_TIMEOUT", "3600"))  # seconds, every process group
PIPE_LOG_WIRE = os.environ.get("PIPE_LOG_WIRE", "0") == "1"
PIPE_TRACE = os.environ.get("PIPE_TRACE", "0") == "1"
# stream attention and side inputs need every stage to know the microbatch's token ids; they travel in-band with the codec
# anchor (CODEC_IDS=wire). Otherwise every rank reads them from the frozen loader (open rule question 2).
PIPE_LOCAL_IDS = ((STREAM or mcfg["SIDE"] != "none") and not CODEC_IDS_ON_WIRE) or CODEC_LOCAL_IDS
# (twin feat/arch5) the copy pointer reads the microbatch's input token ids on the last stage; with neither source
# the last stage's `tokens` is None
assert not A5["PTR"] or CODEC_IDS_ON_WIRE or PIPE_LOCAL_IDS, \
    "PTR=1 needs token ids on the last stage: codec ids on the wire or PIPE_LOCAL_IDS"
PIPE_TIMING_DETAIL = os.environ.get("TIMING_DETAIL", "0") == "1"   # synchronize around timed regions
PIPE_ACCUM_MB = int(os.environ.get("PIPE_ACCUM_MB", "0"))           # >0: optimizer window of A microbatches
assert PIPE_ACCUM_MB >= 0 and not (PIPE_ACCUM_MB and PIPE_UPDATE == "mb"), "PIPE_ACCUM_MB needs PIPE_UPDATE=tick"
PIPE_PIPETEMPO = _env("PIPE_PIPETEMPO", 0, int)
# (twin SCHED_END) tick where the LR schedule ends; 0 = PIPE_TRAIN_STEPS. A run with PIPE_TRAIN_STEPS < PIPE_SCHED_END is the
# longer run cut short: identical up to the last tick, the LR never reaches zero.
PIPE_SCHED_END = _env("PIPE_SCHED_END", 0, int)
assert PIPE_SCHED_END >= 0
_window_spec = os.getenv("PIPE_ACCUM_MB_STAGES", "")
PIPE_ACCUM_MB_STAGES = [int(v) for v in _window_spec.split(",")] if _window_spec else []
assert PIPE_PIPETEMPO >= 0, "PIPE_PIPETEMPO must be nonnegative"
assert not (PIPE_PIPETEMPO and PIPE_ACCUM_MB_STAGES), "choose PIPE_PIPETEMPO or PIPE_ACCUM_MB_STAGES"
if PIPE_ACCUM_MB_STAGES:
    assert len(PIPE_ACCUM_MB_STAGES) == NUM_STAGES and min(PIPE_ACCUM_MB_STAGES) > 0, "expected eight positive windows"
PIPE_STAGE_WINDOWS = bool(PIPE_PIPETEMPO or PIPE_ACCUM_MB_STAGES)
assert not CROSS_TICK or PIPE_ACCUM_MB or PIPE_STAGE_WINDOWS, "fractional messages/tick need an explicit optimizer window"
assert not PIPE_STAGE_WINDOWS or PIPE_UPDATE == "tick", "per-stage windows need PIPE_UPDATE=tick"
# hparams indexed by the window's apply clock (the twin's microbatch clock) whenever the twin's semantics are asked for
PIPE_CLOCK_HPARAMS = PIPE_STAGE_WINDOWS or PIPE_ACCUM_MB > 0 or ocfg["EF"] != "none" or ocfg["WP_C"] > 0
# the lag L_r = W_r - 1 that the clock, EF (d_r = L_r / A) and WP assume exists only in the cut mode
assert not PIPE_CLOCK_HPARAMS or (PIPE_VAL == "cut" and not PIPE_FLUSH), \
    "Optimizer windows / EF / WP_C need PIPE_VAL=cut and PIPE_FLUSH=0 (drain and flush remove the cross-tick lag)"
for _k in ("EMAN_S0", "DS_LR_POWER", "DS_MU_MAX", "ACCUM_MB", "ACCUM_TICKS", "DELAY_MB"):   # twin-only knobs
    assert os.environ.get(_k, "") in ("", "0", "0.0", "1" if _k == "ACCUM_TICKS" else "0"), \
        f"{_k} is a twin knob that train_pipe.py does not implement (PIPE_ACCUM_MB is the window knob)"
assert os.environ.get("BETA_UNITS", "update") in ("", "update"), "BETA_UNITS=tick is not ported"


if PIPE_TRACE:
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=False)


def _trace(*a):
    if PIPE_TRACE:
        print(f"[trace r{dist.get_rank()} {time.time():.3f}]", *a, flush=True)
assert PIPE_UPDATE in ("tick", "mb") and PIPE_VAL in ("cut", "drain") and PIPE_K >= 1


class _StagedWork:
    """gloo cannot move CUDA tensors point-to-point: stage through host memory."""
    def __init__(self, work, host, dev=None):
        self.work, self.host, self.dev = work, host, dev

    def is_completed(self):
        return self.work.is_completed()

    def wait(self):
        self.work.wait()
        if self.dev is not None:
            with torch.no_grad():   # the recv buffer may be an autograd leaf from its last use
                self.dev.copy_(self.host)
            self.dev = None


class LinkTransport:
    """One process group per (link, direction): down[i] carries activations i -> i+1, up[i]
    carries gradients i+1 -> i. Collective constructor: every rank creates all groups."""
    def __init__(self, world, staged=False):
        self.staged = staged
        to = datetime.timedelta(seconds=PIPE_PG_TIMEOUT)
        self.down = [dist.new_group([i, i + 1], timeout=to) for i in range(world - 1)]
        self.up = [dist.new_group([i, i + 1], timeout=to) for i in range(world - 1)]

    def warmup(self, rank, world, payload_shape, device):
        """Connect every link communicator before the schedule starts.

        NCCL sets up a communicator's point-to-point connection lazily, at the FIRST send/recv
        on it, and that setup blocks the calling host thread until the peer reaches its own first
        op on the same communicator. The schedule's first op on up[r] (stage r pre-posting the
        receive of gradient 0) can come before stage r has produced every activation stage r+1
        needs before its first backward (true for PIPE_K=2: stage r+1 runs W_{r+1} forwards
        first), so stage r waits in the handshake for stage r+1, which waits for an activation
        from stage r: a deadlock across two communicators (observed: K=2 hung under NCCL, gloo
        connects when the group is created and never showed it). Here each link is connected in
        a fixed order (link 0, 1, ..., both directions), each rank finishing link r-1 before
        link r, with full-size messages so all channels a payload uses are connected."""
        bufs = [torch.zeros(payload_shape, dtype=torch.bfloat16, device=device),
                torch.zeros(1, dtype=torch.float64, device=device),
                torch.zeros(1, dtype=torch.float64, device=device)]
        for i in range(world - 1):
            if rank not in (i, i + 1):
                continue
            works = []
            for t in bufs:   # activations i -> i+1, then gradients i+1 -> i
                works.append(self.isend(t, i + 1, self.down[i]) if rank == i else self.irecv(t, i, self.down[i]))
            for w in works:
                w.wait()
            works = []
            for t in bufs:
                works.append(self.isend(t, i, self.up[i]) if rank == i + 1 else self.irecv(t, i + 1, self.up[i]))
            for w in works:
                w.wait()
            torch.cuda.synchronize()

    def isend(self, t, peer, group):
        if self.staged:
            host = t.detach().to("cpu")
            return _StagedWork(dist.isend(host, dst=peer, group=group), host)
        return dist.isend(t, dst=peer, group=group)

    def irecv(self, t, peer, group):
        if self.staged:
            host = torch.empty(t.shape, dtype=t.dtype, device="cpu")
            return _StagedWork(dist.irecv(host, src=peer, group=group), host, t)
        return dist.irecv(t, src=peer, group=group)


class WeightStash:
    """Per-version parameter snapshots installed into the stage module (see notes above)."""
    def __init__(self, module):
        self.slots = [(m, n) for m in module.modules() for n, p in m._parameters.items() if p is not None]
        self.masters = [m._parameters[n] for m, n in self.slots]
        self.current = None      # list of version params
        self.dirty = True
        self.versions_made = 0
        self.pred = {}           # coef -> predicted version W + coef*B (weight prediction), until the next update

    def latest(self, wp=None):
        """The current version; with wp = (B, coef) the predicted version W + coef*B (twin DelayComp.predict:
        clone of the master, then add_(B, alpha=coef) in the master's dtype), one per coef until the next update."""
        if self.dirty:
            self.current = [nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad) for p in self.masters]
            self.dirty = False
            self.versions_made += 1
            self.pred = {}
        if wp is None:
            return self.current
        B, coef = wp
        if coef not in self.pred:
            self.pred[coef] = [nn.Parameter(p.detach().clone().add_(B[p], alpha=coef), requires_grad=p.requires_grad)
                               for p in self.masters]
        return self.pred[coef]

    def install(self, version):
        for (m, n), v in zip(self.slots, version):
            m._parameters[n] = v

    def harvest(self, version):
        """Move the gradients a backward accumulated into `version` onto the masters."""
        with torch.no_grad():
            for v, p in zip(version, self.masters):
                if v.grad is not None:
                    if p.grad is None:
                        p.grad = v.grad
                    else:
                        p.grad.add_(v.grad)
                    v.grad = None

    def restore(self):
        self.install(self.masters)


# ---------------------------------------------------------------- Optimizer windows
# PIPE_ACCUM_MB = A (twin ACCUM_MB, feat/bigbatch CDP-v2). Window g = the A microbatches gA..gA+A-1 (global
# microbatch index, A any size vs PIPE_M: windows span ticks). Stage r applies window g right after its own
# backward of microbatch (g+1)A-1 completes (the gradients of the window are summed in the master .grad, partial
# windows carry over across ticks and val). In 1F1B with in-flight depth W_r the forward of microbatch n runs right
# after the backward of n - W_r, so it sees exactly v(n) = #{g : (g+1)A-1 < n - (W_r-1)} stage-r updates: the twin's
# clock with lag L_r = W_r - 1 microbatches (PIPE_K=2, no PIPE_W/EXTRA: L_r = 2(7-r) = the twin's DELAY_MB=pipe2),
# apply clock c = (g+1)A-1+L_r. Weight stashing keeps each microbatch's backward on its forward's version.
# With per-stage windows, A throughout is this stage's window. The twin uses the smallest window for
# SOAP_REFRESH=tick and the first stage due at c for the shared Muon momentum schedule.
# Schedule indexing (twin do_update / apply_schedule) whenever optimizer windows, EF or WP_C are set
# (PIPE_CLOCK_HPARAMS): progress = (c+1-A) / (PIPE_M * train_steps), LR factor eta(progress), Muon mu =
# muon_mu_at(progress * train_steps); a clock past the schedule end (drained stop tick, or A = 1 on the last tick)
# is clamped to progress 1. Otherwise (default) hparams at the rank's integer tick, bit for bit as before.
# SOAP_REFRESH=tick: every max(1, PIPE_M/min_window) updates. These modes need PIPE_VAL=cut and PIPE_FLUSH=0 (asserted):
# drain / flush remove the cross-tick lag that d_r and c assume. Twin-only knobs (EMAN_S0, DS_*, ACCUM_MB,
# DELAY_MB, BETA_UNITS=tick) are refused at startup.
# Val: no flush. A val cut leaves partial windows in .grad; val reads the masters, i.e. every window whose last
# backward this stage ran before the cut (incl. the cut's late ops). The cut is per stage, the twin's val clock
# (t+1)M is global, so per stage val reads up to about ceil(7/A) windows fewer or more than the twin's val would
# (+-1 for A >= 8; up to 2 at A=4, up to 4 at A=2; mostly the late stages, which are behind). Matching the twin
# exactly would need, per stage, the version holding the windows with clock <= (t+1)M-1: for a stage ahead, a kept
# snapshot of the version before those windows (one extra weight copy, cheap); for a stage behind, backwards that
# have not run at the cut, i.e. extra late ops past the cut (a partial drain: schedule and wire change), not cheap.
# The version pattern of training equals the twin's recurrence exactly (pipeline/check_accum_clock.py), cuts
# included, except one case on the integer tick path: at PIPE_K=2 stage 0 runs one late backward past its normal
# position at a cut. Its first forward sees one window early iff a window ends on that backward ((t+1)M - 13 = 0 mod A:
# never for even A with even M). For odd A the trajectory therefore depends on the val cadence (WAN on: every 10
# ticks; off: 125 / 25), and a warning is printed at startup.
# With fractional messages per tick, the cut holds outgoing messages at the peer's 1F1B boundary. Each stage
# stays on its normal sequence of forwards and backwards even when a cut lands on an odd microbatch.
# EF / WP (twin DelayComp; EMAN not ported): d_r = L_r / A updates of delay; EF var a = EF_LAMBDA*d_r, const
# a = EF_LAMBDA*min(d_r, 1); u_t = W_before - W_after (whole step incl. weight decay and the codec retraction);
# from the stage's 2nd update on W += a*(u_{t-1} - u_t). WP_C: microbatch n runs fwd and bwd at
# W + WP_C*k*B, k = n//A - (updates applied) = stage-r updates still to land before its own gradient, B = EMA
# (EMAN_GAMMA) of W - W_prev per update. COMP_STAGES: stages where EF and WP act (default every delayed stage).
# Codec encoders are re-retracted after EF exactly when the twin does (some stage has a > 0).
class StageComp:
    def __init__(self, params, r: int, d_all: list):
        lam, ef = ocfg["EF_LAMBDA"], ocfg["EF"]
        alphas = [0.0 if ef == "none" or d <= 0 else lam * (d if ef == "var" else min(d, 1.0)) for d in d_all]
        on = [True] * len(d_all) if not ocfg["COMP_STAGES"] else \
            [s in {int(x) for x in ocfg["COMP_STAGES"].split(",")} for s in range(len(d_all))]
        alphas = [a if o else 0.0 for a, o in zip(alphas, on)]
        self.params, self.alpha, self.on = params, alphas[r], on[r]
        self.moves_weights = any(a > 0 for a in alphas)   # twin comp_moves_weights (global)
        self.wp = ocfg["WP_C"] > 0 and self.on
        self.gamma = ocfg["EMAN_GAMMA"]
        self.n_upd = 0
        self.before, self.prev_u, self.B, self.Wprev = {}, {}, {}, {}
        if self.wp:
            for p in params:
                self.B[p] = torch.zeros_like(p, dtype=torch.promote_types(p.dtype, torch.float32))
                self.Wprev[p] = p.detach().clone()
        self.retract = []   # codec encoders (CodecMuon.retract), set by the training script

    def wp_arg(self, k: int):
        return (self.B, ocfg["WP_C"] * k) if self.wp and k > 0 else None

    @torch.no_grad()
    def pre_step(self):
        if self.alpha > 0:
            for p in self.params:
                if p not in self.before:
                    self.before[p] = torch.empty_like(p)
                self.before[p].copy_(p)

    @torch.no_grad()
    def post_step(self):
        a = self.alpha
        for p in self.params:
            if a > 0:
                u = self.before[p].sub_(p)          # u_t, in the consumed before-buffer
                if self.n_upd >= 1:
                    p.add_(self.prev_u[p], alpha=a).sub_(u, alpha=a)
                    self.prev_u[p].copy_(u)
                else:
                    self.prev_u[p] = u.clone()
            if self.wp:
                self.B[p].mul_(self.gamma).add_(p.to(self.B[p].dtype) - self.Wprev[p].to(self.B[p].dtype),
                                                alpha=1 - self.gamma)
                self.Wprev[p].copy_(p)
        self.n_upd += 1
        if self.moves_weights:   # twin codec_retract_after_comp (same polar retraction as CodecMuon.step)
            for p in self.retract:
                X = p.float()
                X = X / (X.norm() / X.size(1) ** 0.5)
                for _ in range(8):
                    X = 1.5 * X - 0.5 * X @ (X.T @ X)
                p.copy_(X)


def pipe_window(M: int) -> int:
    """Microbatches per optimizer update: PIPE_ACCUM_MB, else M (PIPE_UPDATE=tick) or 1 (mb)."""
    return PIPE_ACCUM_MB or (1 if PIPE_UPDATE == "mb" else M)


def pipe_updates_per_tick(M: float, window=None):
    """Twin SOAP clock: reference window is the shortest stage window, or the uniform window."""
    if PIPE_UPDATE == "mb":
        return M
    window = pipe_window(M) if window is None else window
    return 1 if window == M else M / window


class OptimizerClock:
    """Stage depths and the corresponding optimizer clocks (all in global microbatch indices)."""
    def __init__(self, M, P):
        self.depths = [1 + PIPE_K * (P - 1 - i) + PIPE_EXTRA for i in range(P)]
        if PIPE_W:
            self.depths = [int(v) for v in PIPE_W.split(",")]
            assert len(self.depths) == P and self.depths[-1] >= 1 and all(
                0 <= a - b <= PIPE_K for a, b in zip(self.depths, self.depths[1:])), self.depths
        self.lags = [w - 1 for w in self.depths]
        if PIPE_ACCUM_MB_STAGES:
            self.windows = PIPE_ACCUM_MB_STAGES
        elif PIPE_PIPETEMPO:
            self.windows = [max(PIPE_PIPETEMPO, lag) for lag in self.lags]
        else:
            self.windows = [pipe_window(M)] * P
        anchor = min(self.windows)
        self.lr_mult = [(k / anchor) ** 0.5 for k in self.windows]
        self.delays = [lag / k for lag, k in zip(self.lags, self.windows)]
        self.updates_per_tick = pipe_updates_per_tick(M, anchor)

    def first_due_window(self, c):
        # twin do_update: shared mu uses Ks[due[0]], even when this stage's own LR uses a different K.
        return next(k for lag, k in zip(self.lags, self.windows) if c + 1 - lag >= k and (c + 1 - lag) % k == 0)


def make_optimizer_update(optimizers, masters, train_steps: int, M: float, rank=0, clock=None):
    """The per-stage LR / mu schedule and the update called at (tick, apply clock c).
    Clock-indexed updates use the start of the applied window; progress past the end is clamped to one."""
    clock = clock or OptimizerClock(M, NUM_STAGES)
    A = clock.windows[rank]
    lr_mult = clock.lr_mult[rank]

    def set_hparams(step, cooldown_frac=0.7, progress=None, mu_progress=None):
        if progress is None:
            progress = step / train_steps
            assert 0 <= progress < 1
        else:             # (twin apply_schedule) indexed by the window's apply clock
            assert progress >= 0
            progress = min(progress, 1.0)
            step = progress * train_steps
        lr_progress = min(progress * train_steps / PIPE_SCHED_END, 1.0) if PIPE_SCHED_END > 0 else progress
        if lr_progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - lr_progress) / cooldown_frac
        mu = muon_mu_at(step if mu_progress is None else min(mu_progress, 1.0) * train_steps)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta * PIPE_LR_SCALE
                if lr_mult != 1.0:
                    group["lr"] *= lr_mult
                if MUON_PLUS and "mu" in group:   # (twin apply_schedule) mu read per group by the plus step
                    group["mu"] = mu

    def optimizer_update(tick, c):
        if not getattr(optimizer_update, "checked", False):
            for p in masters:
                assert p.grad is not None, "a stage parameter received no gradient"
            optimizer_update.checked = True
        if PIPE_CLOCK_HPARAMS:   # twin do_update: progress = (c + 1 - K) / (M * train_steps)
            mu_progress = None
            if PIPE_STAGE_WINDOWS and MUON_PLUS:
                mu_progress = (c + 1 - clock.first_due_window(c)) / (M * train_steps)
            set_hparams(None, progress=(c + 1 - A) / (M * train_steps), mu_progress=mu_progress)
        else:
            set_hparams(tick)
        for opt in optimizers:
            opt.step()
        for p in masters:
            p.grad = None

    return set_hparams, optimizer_update


def codec_retract_params(optimizers) -> list:
    """The codec encoders that CodecMuon retracts; StageComp re-retracts them after EF (twin)."""
    return [p for opt in optimizers for p in getattr(opt, "retract", ())]


_WIN_T = {}

def window_tensor(tick: int) -> Tensor:
    """One immutable int32 device tensor per window value (shared by the microbatches of equal window)."""
    w = window_at(tick)
    if w not in _WIN_T:
        _WIN_T[w] = torch.tensor(w, dtype=torch.int32, device=torch.cuda.current_device())
    return _WIN_T[w]


def val_ctx_rows() -> int:
    """(twin) Stream val: uncounted left-context rows per val message; exact for depth*W <= ctx*1024."""
    if mcfg["VAL_CTX_ROWS"] >= 0:
        return mcfg["VAL_CTX_ROWS"]
    depth = sum(n * r for n, r in zip(STAGE_LAYERS, STAGE_LOOPS))
    return min(8, math.ceil(depth * mcfg["ATTN_WINDOW"] / 1024))


def val_messages(val_inputs, val_targets):
    """Val messages of mbs rows (the wire shape). rows attention: consecutive slices. stream attention: the val
    tokens are one contiguous stream; each message is mbs consecutive rows whose first `ctx` rows are uncounted
    left context (targets -100), as the twin's stream val (twin: 32 scored rows per chunk; here mbs - ctx)."""
    n_all = val_inputs.size(0)
    if not STREAM:
        for i in range(0, n_all, mbs):
            xs, ys = val_inputs[i:i + mbs], val_targets[i:i + mbs]
            if xs.size(0) < mbs:
                pad = (0, 0, 0, mbs - xs.size(0))
                xs, ys = F.pad(xs, pad), F.pad(ys, pad, value=-100)
            yield xs, ys
        return
    ctx = min(val_ctx_rows(), mbs // 2)
    S = mbs - ctx
    for g0 in range(0, n_all, S):
        a = min(max(0, g0 - ctx), n_all - mbs)
        ys = val_targets[a:a + mbs].clone()
        ys[:g0 - a] = -100
        ys[g0 - a + S:] = -100
        yield val_inputs[a:a + mbs], ys


def message_geometry():
    """Return rows per wire message and messages per loader tick (integer on the original clock)."""
    if PIPE_MB_ROWS:
        rate = ROWS_PER_TICK / PIPE_MB_ROWS if CROSS_TICK else ROWS_PER_TICK // PIPE_MB_ROWS
        return PIPE_MB_ROWS, rate
    assert PIPE_M > 0 and ROWS_PER_TICK % PIPE_M == 0, f"PIPE_M={PIPE_M} must divide 512"
    return ROWS_PER_TICK // PIPE_M, PIPE_M


def buffer_messages(tick, tail, messages, g):
    """Index complete messages starting at g; only a message spanning ticks needs a copy."""
    if tail is not None:
        take = PIPE_MB_ROWS - tail.size(0)
        messages[g] = torch.cat((tail, tick[:take]))
        tick = tick[take:]
        g += 1
    full = tick.size(0) // PIPE_MB_ROWS
    for i in range(full):
        messages[g + i] = tick[i * PIPE_MB_ROWS:(i + 1) * PIPE_MB_ROWS]
    return tick[full * PIPE_MB_ROWS:] if tick.size(0) % PIPE_MB_ROWS else None


def next_train_tick(loader, batch_size):
    inputs, targets = next(loader)
    # The frozen generator advances pos before yielding. The first batch of a shard ends at
    # batch_size, even when its first token equals the previous shard's last target.
    shard_start = CROSS_TICK and STREAM and loader.gi_frame.f_locals["pos"] == batch_size
    return inputs, targets, shard_start


class ContinuousSchedule:
    def __init__(self, stage, transport, n_microbatches, on_update, clock=None):
        from torch.distributed.pipelining._utils import InferenceMode
        self.stage, self.tr, self.M, self.on_update = stage, transport, n_microbatches, on_update
        self.r, self.P = stage.stage_index, stage.num_stages
        r, P, K = self.r, self.P, PIPE_K
        clock = clock or OptimizerClock(self.M, P)
        self.W = clock.depths
        self.lag = [(K * i + 1) // 2 for i in range(P)]
        if CROSS_TICK:
            self.lag = [(self.W[0] - w + 1) // 2 for w in self.W]
        self.input_tail = self.target_tail = None
        self.shard_starts = {}              # message -> token offset, only for a switch inside a message
        if CROSS_TICK and STREAM:
            # Keep the compiled training signature fixed when the first shard switch arrives.
            self.no_shard_start = torch.tensor(-1, device=stage.device, dtype=torch.int32)
        self.nslot = self.W[r] + K + 3      # chunk slots for training microbatches (ring)
        self.vslot = self.nslot             # one more slot for val microbatches
        # static metadata + per-slot recv buffers (no shape-inference handshake)
        stage._inference_mode = InferenceMode.STATIC
        stage.has_backward = True
        stage._prepare_forward_infra(self.nslot + 1, None, None, has_backward=True)
        stage._prepare_backward_infra(self.nslot + 1)
        # gradients are received one at a time (at most one receive pending, consumed by the next
        # backward), so two gradient buffers serve all slots; activation buffers stay per slot
        # (a received activation is the autograd leaf of its microbatch until its backward)
        for slot in range(2, self.nslot + 1):
            stage.grad_recv_info[slot] = stage.grad_recv_info[slot % 2]
        self.stash = WeightStash(stage.submod)
        # optimizer windows (see "Optimizer windows"): A microbatches per update, lag L_r = W_r - 1 microbatches
        self.A = clock.windows[r]
        self.L = clock.lags
        self.comp = StageComp(self.stash.masters, r, clock.delays)
        self.nf = self.nb = 0               # forwards / backwards done (global microbatch index)
        self.inputs, self.targets = {}, {}  # g -> microbatch (stage 0 / last stage)
        self.losses, self.ver, self.rc = {}, {}, {}   # slot -> loss / version / recompute args
        self.fver, self.nupd, self.stale = {}, 0, []  # staleness bookkeeping (updates F->B)
        self.recv_posted = {}               # ("f"|"b", g) -> works
        self.sends = []                     # pending send works (+ tensors kept alive)
        self.held = []                      # ("f"|"b", global microbatch) sends held for a later tick
        self.tick = 0
        self.train_loss = None
        self.recompute = PIPE_RECOMPUTE and r < P - 1
        self.defer_quota = 1
        self.just_updated = False
        self._timing_reset()

    # ---------------------------------------------------------------- timing
    # Per rank and per timing window (val to val): wall seconds per tick split into compute (forward / backward /
    # recompute, without the time the meter held the rank waiting for its inbound wire), optimizer step, wire wait,
    # and the rest (P2P posting, Python). Wire wait of one retrieval = max(0, arrives_at after it - its start time):
    # the meter sleeps until arrives_at, read from the stage, nothing in the meter is changed. Wire busy per tick =
    # billed bits / 2e8 + 0.05 s per retrieved message (the meter's own formula); idle = wall - busy.
    # TIMING_DETAIL=1 synchronises the compute stream at every measured boundary (exact GPU time; slows the run a
    # little). Never a device-wide torch.cuda.synchronize(): it would also wait for pre-posted NCCL receives, whose
    # peers may be waiting for this rank (that deadlocked the first local test).
    # A retrieval region that includes replay can charge some useful replay to wire_wait.
    # FAST_EVENT_TRACE distinguishes the host meter call, compute-stream replay and modeled wire.
    def _tic(self):
        if PIPE_TIMING_DETAIL:
            torch.cuda.current_stream().synchronize()
        return time.perf_counter(), time.time()

    def _toc(self, t0, retrieved=False, key="compute"):
        if PIPE_TIMING_DETAIL:
            torch.cuda.current_stream().synchronize()
        dt = time.perf_counter() - t0[0]
        wait = 0.0
        if retrieved and simulating:
            wait = min(dt, max(0.0, self.stage.arrives_at - t0[1]))
            self.tm["msgs"] += 1
        self.tm["wire_wait"] += wait
        self.tm[key] += dt - wait

    def _timing_reset(self):
        self.tm = dict(compute=0.0, opt=0.0, wire_wait=0.0, msgs=0)
        self.tm_t0 = None
        self.tm_tick0 = self.tick
        self.tm_codec0 = CODEC_TIME[0]
        self.tm_bits0 = self.stage.wire_bits

    def timing_report(self, label):
        if self.tm_t0 is None:
            return
        wall = time.perf_counter() - self.tm_t0
        n = max(1, self.tick + 1 - self.tm_tick0)
        tm = self.tm
        busy = (self.stage.wire_bits - self.tm_bits0) / LINK_BANDWIDTH + LINK_LATENCY * tm["msgs"]
        other = wall - tm["compute"] - tm["opt"] - tm["wire_wait"]
        codec = (f" (of which codec {(CODEC_TIME[0] - self.tm_codec0) / n:.3f})" if PIPE_TIMING_DETAIL and CODEC_ON
                 else "")
        print(f"TIMING [stage {self.r}] {label} ticks {self.tm_tick0}..{self.tick}: s/tick wall {wall / n:.3f} = "
              f"compute {tm['compute'] / n:.3f}{codec} + optimizer {tm['opt'] / n:.3f} + wire wait "
              f"{tm['wire_wait'] / n:.3f} + other {other / n:.3f}; inbound wire busy {busy / n:.3f} idle "
              f"{(wall - busy) / n:.3f} ({tm['msgs']} msgs){' [synchronized]' if PIPE_TIMING_DETAIL else ''}",
              flush=True)

    # ---------------------------------------------------------------- targets
    def mb_end(self, t):
        return (t + 1) * ROWS_PER_TICK // PIPE_MB_ROWS if CROSS_TICK else (t + 1) * self.M

    def targets_for(self, t, val_next, drain=False):
        r, P, W, a = self.r, self.P, self.W, self.lag
        end = self.mb_end(t)
        f_own = end - a[r]
        b_own = max(0, f_own - (W[r] - 1))
        f_t, b_t = f_own, b_own
        if drain or (val_next and PIPE_VAL == "drain"):
            f_t = b_t = end
            f_own = b_own = 1 << 60          # nothing is held
        elif val_next and not CROSS_TICK:
            if r > 0:      # consume every activation the previous stage sent before its cut
                f_t = end - a[r - 1]
            if r < P - 1:  # consume every gradient the next stage sent before its cut
                b_t = max(0, end - a[r + 1] - (W[r + 1] - 1))
        return f_t, b_t, f_own, b_own

    # ---------------------------------------------------------------- comms
    def _poll_sends(self, wait=False, max_pending=None):
        """Drop completed sends; wait=True waits for all; max_pending waits for the oldest ones
        until at most that many send ops are outstanding (flow control for val)."""
        if max_pending is not None:
            while len(self.sends) > max_pending:
                self.sends.pop(0)[0].wait()
        keep = []
        for w, tensors in self.sends:
            if wait:
                w.wait()
            elif not w.is_completed():
                keep.append((w, tensors))
        self.sends = keep

    def _send(self, kind, slot):
        st = self.stage
        if kind == "f":
            ops, peer, group = st.get_fwd_send_ops(slot), self.r + 1, self.tr.down[self.r]
        else:
            ops, peer, group = st.get_bwd_send_ops(slot), self.r - 1, self.tr.up[self.r - 1]
        _trace("send", kind, slot, "n_ops", len(ops))
        for op in ops:
            assert op.peer == peer, (op.peer, peer)
            # keep the device tensor alive until the send completes (a staged send owns a host copy)
            self.sends.append((self.tr.isend(op.tensor, peer, group), None if self.tr.staged else op.tensor))
        if kind == "f" and self.recompute and slot != self.vslot:
            st.fwd_cache.pop(slot, None)     # sent; the backward recomputes it
        # gloo reports a send complete only once waited on; NCCL sends normally complete long
        # before the bound (waiting on the oldest is deadlock-free: its receiver needs nothing more
        # from this stage before posting the matching receive)
        self._poll_sends(max_pending=3 * (self.W[self.r] + 4))

    def _post_recv(self, kind, g):
        key = (kind, g)
        if key in self.recv_posted:
            return
        st, slot = self.stage, g % self.nslot if g >= 0 else self.vslot
        if kind == "f":
            ops, peer, group = st.get_fwd_recv_ops(slot), self.r - 1, self.tr.down[self.r - 1]
        else:
            ops, peer, group = st.get_bwd_recv_ops(slot), self.r + 1, self.tr.up[self.r]
        _trace("post_recv", kind, g, "slot", slot, "n_ops", len(ops))
        works = []
        for op in ops:
            assert op.peer == peer, (op.peer, peer)
            works.append(self.tr.irecv(op.tensor, peer, group))
        self.recv_posted[key] = works

    def _wait_recv(self, kind, g):
        _trace("wait_recv", kind, g)
        self._post_recv(kind, g)
        for w in self.recv_posted.pop((kind, g)):
            w.wait()

    def _release_held(self, send_f, send_b):
        remaining = []
        for kind, g in self.held:
            if g < (send_f if kind == "f" else send_b):
                self._send(kind, g % self.nslot)
            else:
                remaining.append((kind, g))
        self.held = remaining

    # ---------------------------------------------------------------- compute
    def _deferred_opt_work(self, kind):
        """Pending SOAP refreshes, issued before this op's retrieval so their GPU time overlaps the wire wait (the
        meter syncs the stream, then sleeps only for what is left until the message's arrival). Only before ops
        that wait for a message and are not the forward right after the update (that forward is what the update
        exists for): backwards on stages 0..6, forwards on the last stage. A quota per op spreads the queue over
        the M-1 such ops before the next update; whatever is left runs at the start of the next update."""
        first = self.just_updated
        self.just_updated = False
        if not SOAP_DEFERRED or first:
            return
        if (kind == "f") != (self.r == self.P - 1):
            return
        t0 = self._tic()
        soap_flush_deferred(self.defer_quota)
        self._toc(t0, key="opt")

    def _fwd(self, hold, f_t):
        st, r, g = self.stage, self.r, self.nf
        slot = g % self.nslot
        self._deferred_opt_work("f")
        if r > 0:
            self._wait_recv("f", g)
        version = self.stash.latest(self.comp.wp_arg(g // self.A - self.nupd))
        self.stash.install(version)
        self.ver[slot] = version
        self.fver[slot] = self.nupd
        x = self.inputs.pop(g, None)
        args = (x,) if r == 0 else ()
        kwargs = {"targets": self.targets.pop(g)} if r == self.P - 1 else {}
        if PIPE_LOCAL_IDS and r > 0:
            kwargs["ids"] = x
        if STREAM:
            kwargs["win"] = window_tensor(g * PIPE_MB_ROWS // ROWS_PER_TICK if CROSS_TICK else g // self.M)
            if CROSS_TICK:
                kwargs["shard_start"] = self.shard_starts.pop(g, self.no_shard_start)
        t0 = self._tic()
        if self.recompute:
            frame = [] if FAST_REPLAY_INPUT and CODEC_ON and r > 0 else None
            with torch.no_grad(), replay_input_scope(frame):
                st.forward_one_chunk(slot, args, kwargs, save_forward_output=False)
            self.rc[slot] = (args, kwargs, frame)
            self._toc(t0, retrieved=r > 0)
        else:
            out = st.forward_one_chunk(slot, args, kwargs, save_forward_output=False)
            self._toc(t0, retrieved=r > 0)
            if r == self.P - 1:
                self.losses[slot] = out
                d = out.detach().float()
                self.train_loss = d if self.train_loss is None else self.train_loss + d
        self.nf += 1
        _trace("F done", g, "hold", hold)
        if r < self.P - 1:
            if hold:
                self.held.append(("f", g))
            else:
                self._send("f", slot)
        if r > 0 and self.nf < f_t:
            self._post_recv("f", self.nf)          # prefetch the next activation

    def _recompute_forward(self, slot):
        from torch.distributed.pipelining.stage import _normalize_model_output_as_tuple
        from torch.distributed.pipelining._utils import flatten_args
        st = self.stage
        args, kwargs, frame = self.rc.pop(slot)
        if self.r > 0:   # the chunk's recv buffers still hold the received payload + count
            args = tuple(info.buffer.requires_grad_(True) for info in st.args_recv_info[slot])
        with torch.enable_grad(), replay_input_scope(frame):
            out = st.submod(*args, **kwargs)
        st.fwd_cache[slot] = (_normalize_model_output_as_tuple(out), flatten_args(args) + flatten_args(kwargs))

    def _bwd(self, hold, b_t, t):
        st, r, j = self.stage, self.r, self.nb
        slot = j % self.nslot
        self._deferred_opt_work("b")
        early = self.recompute and FAST_EARLY_REPLAY
        if early:
            self._post_recv("b", j)
        elif r < self.P - 1:
            self._wait_recv("b", j)
        version = self.ver.pop(slot)
        self.stash.install(version)          # backward (and recompute) run on the forward's weights
        t0 = self._tic()
        if self.recompute:
            self._recompute_forward(slot)
            if early:
                self._toc(t0)
                self._wait_recv("b", j)
                t0 = self._tic()
        loss = self.losses.pop(slot) if r == self.P - 1 else None
        st.backward_one_chunk(slot, loss=loss, full_backward=not PIPE_SPLIT)
        self._toc(t0, retrieved=r < self.P - 1)
        _trace("B done", j, "hold", hold)
        if r > 0:
            if hold:
                self.held.append(("b", j))
            else:
                self._send("b", slot)
        if PIPE_SPLIT:
            st.backward_weight_one_chunk(slot)
        if r > 0:
            for info in st.args_recv_info[slot]:
                info.buffer.grad = None
        self.stash.harvest(version)
        self.stale.append(self.nupd - self.fver.pop(slot))
        self.nb += 1
        if self.nb % self.A == 0:           # window g = nb/A - 1 complete on this stage: apply it now
            c = self.nb - 1 + self.L[r]     # its apply clock on the twin's microbatch clock
            t0 = self._tic()
            self.comp.pre_step()
            self.on_update(t, c)
            self.comp.post_step()
            self._toc(t0, key="opt")
            span = self.M if PIPE_UPDATE == "mb" else self.A  # preserve the original mb overlap cadence
            self.defer_quota = max(1, math.ceil(len(SOAP_DEFERRED) / max(1, span - 1)))
            self.just_updated = True
            self.stash.dirty = True
            self.nupd += 1
        if r < self.P - 1 and self.nb < b_t:
            self._post_recv("b", self.nb)          # prefetch the next gradient

    # ---------------------------------------------------------------- one tick
    def step(self, t, inputs=None, targets=None, val_next=False, drain=False, shard_switch=False):
        """Run this stage's ops of tick t. val_next: the next loop iteration is a val tick (cut).
        drain: complete every forward and backward of ticks <= t (flush)."""
        r, M, W = self.r, self.M, self.W[self.r]
        if self.tm_t0 is None:
            self.tm_t0 = time.perf_counter()
            self.tm_tick0 = t
        drain = drain or PIPE_FLUSH
        val_next = val_next or drain
        self.tick = t
        f_t, b_t, f_own, b_own = self.targets_for(t, val_next, drain)
        send_f = send_b = math.inf
        if CROSS_TICK and not drain:
            # Keep the exact 1F1B prefix, even at an odd message boundary. Hold sends that the
            # peer cannot consume by the cut, instead of forcing an extra forward/backward on it.
            # On ordinary ticks the next tick is the earliest possible cut (also covers large K).
            horizon = self.mb_end(t if val_next else t + 1)
            if r < self.P - 1:
                send_f = horizon - self.lag[r + 1]
            if r > 0:
                send_b = horizon - self.lag[r - 1] - (self.W[r - 1] - 1)
        self._release_held(send_f, send_b)   # stamped now: billed inside this timed window
        if val_next and not CROSS_TICK:
            send_f, send_b = f_own, b_own
        if CROSS_TICK:
            g, offset = divmod(t * ROWS_PER_TICK, PIPE_MB_ROWS)
            if shard_switch and offset:
                self.shard_starts[g] = torch.tensor(offset * SEQ_LEN, device=self.stage.device, dtype=torch.int32)
            if inputs is not None:
                self.input_tail = buffer_messages(inputs, self.input_tail, self.inputs, g)
            if targets is not None:
                self.target_tail = buffer_messages(targets, self.target_tail, self.targets, g)
        else:
            if inputs is not None:
                for i, x in enumerate(inputs.chunk(M)):
                    self.inputs[t * M + i] = x
            if targets is not None:
                for i, y in enumerate(targets.chunk(M)):
                    self.targets[t * M + i] = y
        cap = W + PIPE_K if val_next else W  # late forwards may exceed the depth (by <= K)
        if r > 0 and self.nf < f_t:
            self._post_recv("f", self.nf)
        if r < self.P - 1 and self.nb < min(b_t, self.nf):
            self._post_recv("b", self.nb)
        self.train_loss = None
        nf0 = self.nf
        # phase 1: this stage's own ops of the tick (closed under dependencies: they only need
        # messages from the neighbours' own ops); phase 2 (val ticks only): the late ops, which
        # only consume messages the neighbours sent in their phase 1, outputs held
        for ft, bt in ((min(f_t, f_own), min(b_t, b_own)), (f_t, b_t)):
            while self.nf < ft or self.nb < bt:
                can_f = self.nf < ft and self.nf - self.nb < cap
                can_b = self.nb < bt and self.nb < self.nf
                # 1F1B order: forward while below the depth, otherwise backward
                do_f = can_f and (self.nf - self.nb < W or not can_b)
                assert can_f or can_b, ("schedule stuck", r, t, self.nf, self.nb, ft, bt)
                if do_f:
                    self._fwd(self.nf >= send_f, f_t)
                else:
                    self._bwd(self.nb >= send_b, b_t, t)
        if val_next:
            self._poll_sends(wait=True)      # every pre-cut message has been consumed by now
            assert not self.recv_posted, self.recv_posted.keys()
        if PIPE_LOG_MEM:
            print(f"[stage {r}] tick {t} in flight {self.nf - self.nb} (F {self.nf}, B {self.nb})"
                  f" mem alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
                  f" peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        if PIPE_LOG_TRAIN and r == self.P - 1 and self.train_loss is not None:
            n = (self.nf - nf0) * (PIPE_MB_ROWS * targets.size(1) if CROSS_TICK else targets.numel() // M)
            print(f"[last stage] tick {t} train_loss {self.train_loss.item() / n:.4f}"
                  f" (forwards {nf0}..{self.nf - 1})", flush=True)

    # ---------------------------------------------------------------- val
    def eval_val(self, val_inputs, val_targets):
        """Forward-only over the val set at the current master weights, through the metered
        wire frame (the frozen block has switched the link simulation off)."""
        st, r, P = self.stage, self.r, self.P
        assert not self.recv_posted, "a receive is pending across the val barrier"
        self.timing_report("window")
        self._timing_reset()
        if not getattr(self, "reported", False) and self.stale:
            print(f"[stage {r}] W={self.W[r]} lag={self.lag[r]} mean staleness (updates between F and B):"
                  f" {self.staleness():.2f}, parameter versions made: {self.stash.versions_made}", flush=True)
            self.reported = True
        if PIPE_LOG_WIRE:   # bytes billed on this rank's inbound wire since the previous val
            ticks = (self.tick + 1 - getattr(self, "wire_tick", 0)) if self.nf else 0
            bits = st.wire_bits - getattr(self, "wire_bits0", 0)
            if ticks > 0:
                print(f"[stage {r}] window ticks {getattr(self, 'wire_tick', 0)}..{self.tick}: inbound wire"
                      f" {bits / 8 / (ticks * batch_size):.3f} B/token (middle 4096, ends 2048 expected"
                      f" for the identity codec)", flush=True)
            if self.nf:
                self.wire_tick, self.wire_bits0 = self.tick + 1, st.wire_bits
        self.stash.install(self.stash.latest())
        loss = torch.zeros((), device=st.device)
        for i, (xs, ys) in enumerate(val_messages(val_inputs, val_targets)):
            if r > 0:
                self._wait_recv("f", -1 - i)
            args = (xs,) if r == 0 else ()
            kwargs = {"targets": ys} if r == P - 1 else {}
            if PIPE_LOCAL_IDS and r > 0:
                kwargs["ids"] = xs
            if STREAM:   # (twin) val uses the window of the last trained tick
                kwargs["win"] = window_tensor(self.tick)
            out = st.forward_one_chunk(self.vslot, args, kwargs, save_forward_output=False)
            if r == P - 1:
                loss += out.float()
            else:
                self._send("f", self.vslot)
                self._poll_sends(max_pending=6)   # at most ~2 val messages outstanding per link
        st.fwd_cache.pop(self.vslot, None)
        self._poll_sends(wait=True)
        return loss

    def finish(self):
        """Report staleness; reinstall the master parameters."""
        self.timing_report("final")
        self._poll_sends(wait=True)
        self.stash.restore()

    def staleness(self):
        s = self.stale[len(self.stale) // 2:]
        return sum(s) / max(1, len(s))


########################################
#                Setup                 #
########################################

# torchrun sets these env variables (several ranks may share a GPU for local functional tests)
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())
torch.cuda.set_device(device)
if PIPE_BACKEND == "nccl":
    dist.init_process_group(backend="nccl", device_id=device,
                            timeout=datetime.timedelta(seconds=PIPE_PG_TIMEOUT))
else:   # gloo: CUDA collectives work, CUDA point-to-point is staged through host memory below
    dist.init_process_group(backend="gloo", timeout=datetime.timedelta(seconds=PIPE_PG_TIMEOUT))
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
if STAGE_VARIANTS is not None:
    print0(f"OPT_STAGE_VARIANT per rank (model matrices): {','.join(STAGE_VARIANTS)}", console=True)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====
assert ROWS_PER_TICK == batch_size // SEQ_LEN
mbs, n_microbatches = message_geometry()
CODEC["MSG_ROWS"] = mbs                       # one codec frame per real message (one microbatch)
codec_setup(device)                           # seed-derived codec constants (identical on every rank)
assert not (PIPE_DEBUG_DIMS and CODEC_ON), "PIPE_DEBUG_DIMS is a test stand-in for the identity codec only"
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, num_layers=sum(STAGE_LAYERS), model_dim=mcfg["MODEL_DIM"])
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(model.bodies) == world_size, "one stage per rank"
print0("MODEL " + " ".join(f"{k}={v}" for k, v in mcfg.items()) + f"  local ids: {PIPE_LOCAL_IDS}", console=True)
print0("CODEC " + " ".join(f"{k}={v}" for k, v in CODEC.items()), console=True)
if A5["PTR"]:   # (twin feat/arch5) the pointer block L must divide the message, so the realised band can be shorter
    _sr = mbs if STREAM and A5["PTR_SCOPE"] == "stream" else 0
    _lr = lambda band: largest_divisor_leq(mbs, max(1, min(band // SEQ_LEN, _sr or 1)))
    print0("PTR " + " ".join(f"{k}={v}" for k, v in A5.items()) + f"  block rows (lookback L..2L): train "
           f"{_lr(A5['PTR_BAND'])}, val {_lr(A5['PTR_EVAL_BAND'])} of message {mbs} (asked {A5['PTR_BAND'] // SEQ_LEN} / "
           f"{A5['PTR_EVAL_BAND'] // SEQ_LEN})", console=True)
if CODEC_ON or PIPE_DEBUG_DIMS:
    _fw, _bw = codec_message_bytes(mbs, False) if CODEC_ON else 2 * mbs * 1024 * PIPE_DEBUG_DIMS, \
               codec_message_bytes(mbs, True) if CODEC_ON else 2 * mbs * 1024 * PIPE_DEBUG_DIMS
    print0(f"WIRE {'capacity (CODEC_HUFF: the meter bills the measured, smaller size)' if CODEC['HUFF'] else 'expected'}"
           f" per message ({mbs} rows): fwd {_fw} + 8 B, bwd {_bw} + 8 B -> "
           f"{n_microbatches * (_fw + _bw + 16) / batch_size:.3f} B/token round trip; wire seconds per tick "
           f"0.02097*b + 0.1*M = {0.02097 * n_microbatches * (_fw + _bw + 16) / batch_size + 0.1 * n_microbatches:.3f}",
           console=True)
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
# The split backward (PIPE_SPLIT) separates input and weight gradients by walking the autograd
# graph; a compiled stage is ONE autograd node, so the split cannot work there (it fails on
# donated buffers, and with donated buffers off it trained visibly worse in a local test).
assert not (PIPE_SPLIT and PIPE_COMPILE), "PIPE_SPLIT=1 requires PIPE_COMPILE=0"
if PIPE_COMPILE:
    stage_mod.compile(dynamic=False)
# Declared wire shapes (static metadata: the continuous schedule allocates its own chunk slots and
# never runs the dynamic shape-inference handshake). Meta tensors: shapes only, no memory.
def _wire_example():
    shape = codec_payload_shape(mbs) if CODEC_ON else (mbs, 1024, PIPE_DEBUG_DIMS or mcfg["MODEL_DIM"])
    return (torch.empty(*shape, dtype=torch.bfloat16, device="meta", requires_grad=True),
            torch.empty(1, dtype=torch.float64, device="meta", requires_grad=True))
stage_in = (torch.empty(mbs, 1024, dtype=torch.int32, device="meta") if rank == 0 else _wire_example())
stage_out = (torch.empty((), dtype=torch.float32, device="meta", requires_grad=True)
             if rank == world_size - 1 else _wire_example())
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
transport = LinkTransport(world_size, staged=(PIPE_BACKEND != "nccl"))
transport.warmup(rank, world_size, _wire_example()[0].shape, device)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = PIPE_TRAIN_STEPS

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name.startswith("codec."):    # boundary codec: init_codec below
            continue
        if init_model_extra(name, w):    # (twin) side inputs
            continue
        if name.endswith("weight"):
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
    init_codec([stage_mod])

    # create the optimizer(s): stage-conditional groups
    adamw_groups = []
    if stage_mod.is_first:
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.7))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.004))
    codec_ps = set(codec_params(stage_mod))   # boundary codec: own optimizers (build_codec_optimizers)
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters() if p.ndim < 2 and p not in codec_ps], lr=0.015))
    side_tables = [p for n, p in stage_mod.named_parameters() if n.endswith("side_table")]
    if side_tables:   # (twin) the 50304 x r side tables: AdamW at LR_SIDE
        adamw_groups.append(dict(params=side_tables, lr=mcfg["LR_SIDE"]))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    # Muon set = every >= 2-D parameter without a 50304 dim, codec excluded (twin model_matrix_params): with the
    # default knobs exactly the block matrices, in the same order; plus tok_up / side_up when those are on
    optimizer2 = Muon([p for n, p in stage_mod.named_parameters()
                       if p.ndim >= 2 and 50304 not in p.shape and not n.startswith("codec.")],
                      lr=PIPE_LR_MUON, weight_decay=0.05, mu=ocfg["MUON_MU"])
    optimizers = [optimizer1, optimizer2] + build_codec_optimizers([stage_mod])
    clock = OptimizerClock(n_microbatches, world_size)
    updates_per_tick = clock.updates_per_tick
    if MUON_PLUS:     # (twin) SOAP / mu schedule: the plus step; the codec's Muon gets it for its mu only
        for opt in optimizers:
            if isinstance(opt, Muon):
                opt.plus = muon_plus_options(updates_per_tick, soap=stage_soap(rank) if opt is optimizer2 else False)
                opt.plus["defer"] = PIPE_OPT_OVERLAP
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # learning rate schedule (stable then decay) and the update the schedule calls after every window of this stage
    # (every M-th backward at PIPE_UPDATE=tick, every backward at mb, every PIPE_ACCUM_MB-th): make_optimizer_update
    masters = list(stage_mod.parameters())
    set_hparams, optimizer_update = make_optimizer_update(optimizers, masters, train_steps, n_microbatches, rank, clock)

    schedule = ContinuousSchedule(stage, transport, n_microbatches, optimizer_update, clock)
    if _env("FAST_EVENT_TRACE", False, bool):
        import event_trace
        event_trace.attach(schedule, _env("FAST_TRACE_TICK", 22, int), _env("FAST_TRACE_TICKS", 6, int),
                           bandwidth=LINK_BANDWIDTH, latency=LINK_LATENCY)
    schedule.comp.retract = codec_retract_params(optimizers)
    if _ == 0:
        if not CROSS_TICK and (PIPE_ACCUM_MB or PIPE_STAGE_WINDOWS) and clock.windows[0] % 2 == 1:
            print0(f"WARNING: odd stage 0 window={clock.windows[0]}: at a val cut stage 0 may see one window early on its "
                   "first forward after the cut, so the trajectory depends on the val cadence (WAN on vs off)",
                   console=True)
        print0(f"WINDOWS microbatches per update A={schedule.A} lags_mb={schedule.L} "
               f"windows={clock.windows} delays_in_updates={[round(d, 4) for d in clock.delays]} "
               f"lr_mult={clock.lr_mult} matrix_base_lr={PIPE_LR_MUON} updates_per_tick="
               f"{updates_per_tick} EF={ocfg['EF']} EF_LAMBDA={ocfg['EF_LAMBDA']} WP_C={ocfg['WP_C']} "
               f"EMAN_GAMMA={ocfg['EMAN_GAMMA']} COMP_STAGES={ocfg['COMP_STAGES'] or 'all'} OPTIM "
               + " ".join(f"{k}={v}" for k, v in ocfg.items()), console=True)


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
                assert val_tokens % batch_size == 0
                # forward-only pass over the val set at the current weights; the pipeline is at a
                # val cut (no message on any link), in-flight training microbatches stay parked
                if A5["PTR"] and stage_mod.is_last:
                    stage_mod.ptr.diag.zero_()
                val_loss += schedule.eval_val(val_inputs, val_targets)
            if A5["PTR"] and stage_mod.is_last:   # the last rank's own stdout (print0 logs on rank 0 only)
                print(f"[stage {rank}] " + ptr_diag_line(stage_mod.ptr, step), flush=True)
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
        if STOP_AFTER_TARGET and step > 0 and float(val_loss) <= TARGET_LOSS and step % val_step_freq == 0:
            print0(f"STOP_AFTER_TARGET: val_loss {float(val_loss):.5f} <= {TARGET_LOSS} at step:{step}", console=True)
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets, shard_switch = next_train_tick(train_loader, batch_size)
        # the next loop iteration runs val iff (same cadence as the frozen val block)
        nxt = step + 1
        nxt_freq = 10 if WAN_MODE == "on" else (125 if nxt / train_steps < 0.9 else 25)
        val_next = nxt == train_steps or nxt % nxt_freq == 0
        # optimizer updates happen inside step(), at this rank's update points
        stop = PIPE_STOP_AFTER > 0 and step + 1 == PIPE_STOP_AFTER
        schedule.step(step, inputs if (stage_mod.is_first or PIPE_LOCAL_IDS) else None,
                      targets if stage_mod.is_last else None, val_next=val_next, drain=stop, shard_switch=shard_switch)
        if stop:   # functional-test exit: the pipeline is drained, so the meter must read exactly
            wire = torch.tensor([float(stage.wire_bits)], dtype=torch.float64, device=device)
            dist.all_reduce(wire)
            bpt = wire.item() / 8 / (world_size - 1) / (batch_size * (step + 1))
            print0(f"STOP after {step + 1} ticks (drained): meter bytes_per_token {bpt:.3f}"
                   + f" (WAN_MODE={WAN_MODE}; counted only while the simulation is on)", console=True)
            if PIPE_STOP_VAL:   # test only: one more val at the stop tick (outside the frozen cadence)
                simulating = False
                with torch.no_grad():
                    if A5["PTR"] and stage_mod.is_last:
                        stage_mod.ptr.diag.zero_()
                    stop_val = schedule.eval_val(val_inputs, val_targets) / val_tokens
                if A5["PTR"] and stage_mod.is_last:
                    print(f"[stage {rank}] " + ptr_diag_line(stage_mod.ptr, step + 1), flush=True)
                dist.broadcast(stop_val, src=world_size - 1)
                print0(f"STOP val_loss at step:{step + 1} {stop_val.item():.5f}", console=True)
            break
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

    schedule.finish()   # put the master parameters back into the module (next trial re-inits them)

dist.destroy_process_group()
