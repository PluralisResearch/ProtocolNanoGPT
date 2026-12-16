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
  FAST_ATTN_LAYOUT_RANKS optional comma-separated stage indices enabling the next two layout changes (default all)
  FAST_PACK_QKV_GRAD=1 writes normalized Q/K and value gradients into the packed projection layout
  FAST_BANDED_MASK=1 builds exact compact stream-attention block lists for the configured window
  FAST_CACHE_DOWN_BLOCKS number of trailing MLP down outputs saved per cached rank (-1 all; scalar or one per stage)
  FAST_CACHE_DOWN_RANKS comma-separated whole-replay ranks that retain the MLP down outputs per message
  FAST_RETAIN_RANKS comma-separated non-head ranks using a retained graph across the pipeline delay
  FAST_RETAIN_TAIL blocks kept uncheckpointed at the end of each selected stage (default 1; scalar or one per stage)
  FAST_RETAIN_OPS  prefix saves none (default), mm, attn, both or attn_down (attention + wide-to-narrow GEMM); scalar or one per stage
  FAST_REPLAY_INPUT 1: retain the unpacked inbound frame for replay on middle stages
  FAST_PACK_QKV  1: evaluate the three attention projections in one linear operation
  FAST_FP8_QKV   1: use a packed E4M3 Q/K/V projection with BF16 backward on supported devices
  FAST_FP8_ATTN_O 1: use E4M3 on the attention output projection, independently of Q/K/V
  FAST_QK_DIM    smaller Q/K width per head; V width and attention scale stay fixed (0 uses HEAD_DIM)
  FAST_QK_FUSE   1: fuse stream Q/K RMSNorm, split-half RoPE, and padding with FAST_ROPE=1.
  FAST_SIDE_PAD  1: align temporary BF16 value-table rows for an odd side rank, keeping every learned channel.
  FAST_ROPE      1: share fp32 stream rotary angle tables across Q, K and loop iterations
  FAST_MLP_IMPL  base | fused | lean | relu | gelu. Hopper GEMM epilogues for squared ReLU.
  FAST_MLP_BWD_FP8  1: current-scale E4M3 backward; 2: fused E5M2 gradient layouts.
  FAST_MLP_SAVE_FP8  1: retain compact E4M3 MLP inputs and squared activations with lean and FP8 backward 2.
  FAST_MLP_DUAL_LAYOUT 1: retile FP8 row/transpose conversion and fuse the down-bias reduction; 2: retile only.
  FAST_MLP_FUSE_DBIAS  1: reduce the up bias gradient inside the backward GEMM.
  FAST_FP8_MLP   1: E4M3 forward for aligned MLP projections on supported CUDA devices, bf16 backward
  FAST_FP8_UP_ONLY 1: with FAST_FP8_MLP, use FP8 up and BF16 down on every stage (overrides FAST_FP8_WIDE_DOWN)
  FAST_FP8_WIDE_DOWN 1: widen FP8 body down-projection range and use BF16 for head down projections
  FAST_VAL_EXACT 1: score validation with BF16 MLP and attention projections on the current weights.
  FAST_VAL_BOTH  1: log both training-precision and BF16 validation NLL with matched codec draws.
                    Both retain the configured codec and activation. A model trained with reduced Q/K width
                    evaluates those learned channels in BF16; channels omitted at training do not exist.
  FAST_VAL_PTR_BAND_STEPS  comma-separated validation steps to also measure NLL with PTR_BAND on each readout.
  FAST_SOFTCAP   1: combine the vocabulary softcap derivative with the CE/pointer LM statistics
  FAST_TRAIN_HEAD_DIRECT  1: one-pass bounded exponential sum and analytic mixed-loss VJP in training head chunks
  FAST_TRAIN_HEAD_ROWS  N > 0: accumulate head and whole-message pointer gradients over N-row vocabulary blocks
  VAL_HEAD_ROWS  N > 0 (needs FAST_SOFTCAP=1): last stage, no-grad (validation) only -- run the vocabulary
                  projection and softcap statistics over chunks of N rows, so only one chunk's full-vocabulary
                  buffers are alive; the pointer still sees the whole message. 0 (default) = unchanged
  FAST_CUT_ADVANCE 1: move the next 256-row activation into timed cut slack and preserve its original dither.
  FAST_CUT_R0_LOOKAHEAD 1: compute the next rank-0 body inside a timed 256-row cut; pack and send after restart.
  FAST_CUT_FWD_PREFETCH 1: receive one already-produced training activation through the meter before a validation cut.
  FAST_EARLY_REPLAY 1: post backward receive, replay on the stashed weights, then join the receive
  FAST_SOAP_STREAMS 0 or 1 for serial refresh, 2–16 for experimental concurrent refresh.
                  Concurrent QR can change the preconditioned update. See notes/compute_soap.md.
  FAST_SOAP_BF16_PRECOND 1: use bf16 GEMMs for projection into and out of the SOAP basis.
  FAST_SOAP_WARM_RESET N>=2: N-1 Jacobi/NS basis updates before a hard refresh.
  FAST_SOAP_CHOLQR 1: batched fp32 CholeskyQR3 for 768 factors, with Householder fallback.
  FAST_SOAP_STAGGER 1: distribute first refresh across each matrix's update period.
  FAST_NS_BATCH    1: batch Newton–Schulz over same-shaped matrices in the stage Muon optimizer.
  FAST_SOAP_ONE_SIDE 1: whiten 3456 x 768 MLP matrices only on their 768 side.
  FAST_SOAP_WIDE_EVERY N>=1: update the 3456 basis every N scheduled refreshes.
  FAST_SOAP_BF16 1: use bf16 operands and fp32 output for the warm SOAP basis power iteration.
  OPT_STAGE_VARIANT "v0,...,v7", v in soap | muon: per-rank rule for the stage's model matrices (see "Optimizer").
  FAST_EVENT_TRACE 1: record host, CUDA and meter timestamps for FAST_TRACE_TICKS ticks starting
                  at FAST_TRACE_TICK (defaults 6 and 22). See pipeline/analyze_stage_trace.py.
  PIPE_SPLIT      1: zero-bubble split backward (input grad, send, then weight grad);
                  eager stages only (needs PIPE_COMPILE=0)
  PIPE_VAL        cut | drain : how in-flight microbatches are handled at a val tick
  PIPE_LR_SCALE   multiplies every learning rate (per-microbatch updates with M updates per tick)
  PIPE_LR_MUON    base LR of model matrices only (default 0.025, twin LR_MUON)
  PIPE_NGRAM_HEAD  1: mix a training-stream trigram estimate into the last-stage pointer distribution.
  PIPE_INIT_SEED  optional base seed for reproducible real-pipeline initialization (SEED sets the pointer seed).
  TAIL_EMA_START  first completed tick included in the per-stage readout average (0 disables).
  TAIL_EMA_HORIZON, TAIL_EMA_MIX  exponential-average horizon in ticks (150) and validation blend fraction (0.6).
  TAIL_EMA_RAW    1: also record the unaveraged validation and both first crossings on this training trajectory.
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
                  (WAN_MODE=on stops at STEADY via the template's editable `if steady_found: break`; run_pipe.sh
                  WAN_RUN_TO_END=1 runs a copy without that line, which trains to the end and prints FULL)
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
from contextlib import contextmanager, nullcontext
from functools import partial
from contextvars import ContextVar
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import math
import datetime
import collections   # feat/comp-gpufuse
import gc
import json
import types
from pathlib import Path

# configuration of this entry (set before torch is imported; an exported variable still takes precedence)
for _k, _v in (
    ('ATTN_WINDOW', '1792'),
    ('ATTN_WINDOW_START', '128'),
    ('ATTN_WINDOW_WARMUP', '1500'),
    ('CODEC', 'lowrank'),
    ('CODEC_ANCHOR', 'fixed'),
    ('CODEC_ANS', 'both'),
    ('CODEC_BWD_BITS', '8'),
    ('CODEC_BWD_CLIP', '90'),
    ('CODEC_BWD_LATTICE', 'e8'),
    ('CODEC_DEC_FUSE', '1'),
    ('CODEC_ENC_FOLD', '1'),
    ('CODEC_FWD_BITS', '5.2,5.2,5.2,5.2,5.2,4.9,5.2'),
    ('CODEC_FWD_KLT', '1'),
    ('CODEC_FWD_LIFT_NMIN', '0'),
    ('CODEC_FWD_PRED', 'r1tk'),
    ('CODEC_FWD_TABLE_ONFAIL', 'resync'),
    ('CODEC_FWD_TABLE_VAL', 'frozen'),
    ('CODEC_FWD_TABLE_VAL_ONFAIL', 'zero'),
    ('CODEC_HDR_ONEREAD', '1'),
    ('CODEC_HUFF', '16'),
    ('CODEC_HUFF_CLASS', 'bwd'),
    ('CODEC_HUFF_CLASS_FUSED', '1'),
    ('CODEC_IDS', 'local'),
    ('CODEC_K', '32'),
    ('CODEC_PROJ', 'fixed'),
    ('CODEC_REPLAY_ENC', '1'),
    ('CODEC_TSCALE', 'none'),
    ('COMP_STAGES', '4,5,6,7'),
    ('CUBLAS_WORKSPACE_CONFIG', ':4096:8'),
    ('EF', 'var'),
    ('EMBED_RANK', '128'),
    ('FAST_ATTN_LAYOUT_RANKS', '0,1,2,3,4,5,6'),
    ('FAST_BANDED_MASK', '1'),
    ('FAST_CACHE_DOWN_BLOCKS', '1,2,2,3,3,0,0,0'),
    ('FAST_CACHE_DOWN_RANKS', '0,1,2,3,4'),
    ('FAST_CUT_ADVANCE', '1'),
    ('FAST_CUT_FWD_PREFETCH', '1'),
    ('FAST_EVENT_TRACE', '0'),
    ('FAST_FP8_ATTN_O', '0'),
    ('FAST_FP8_MLP', '1'),
    ('FAST_FP8_QKV', '0'),
    ('FAST_FP8_UP_ONLY', '1'),
    ('FAST_MLP_BWD_FP8', '2'),
    ('FAST_MLP_IMPL', 'lean'),
    ('FAST_MLP_SAVE_FP8', '1'),
    ('FAST_PACK_QKV', '1'),
    ('FAST_PACK_QKV_GRAD', '1'),
    ('FAST_QK_DIM', '0'),
    ('FAST_QK_FUSE', '1'),
    ('FAST_REPLAY_INPUT', '1'),
    ('FAST_REPLAY_SKIP_PACK', '1'),
    ('FAST_RETAIN_OPS', 'none,none,none,none,none,attn,attn_down,none'),
    ('FAST_RETAIN_RANKS', '5,6'),
    ('FAST_RETAIN_TAIL', '0'),
    ('FAST_ROPE', '1'),
    ('FAST_SOAP_BF16', '0'),
    ('FAST_SOAP_BF16_PRECOND', '0'),
    ('FAST_SOAP_CHOLQR', '0'),
    ('FAST_SOAP_ONE_SIDE', '0'),
    ('FAST_SOAP_STAGGER', '0'),
    ('FAST_SOAP_STREAMS', '4'),
    ('FAST_SOAP_WARM_RESET', '0'),
    ('FAST_SOAP_WIDE_EVERY', '1'),
    ('FAST_SOFTCAP', '1'),
    ('FAST_TRAIN_HEAD_DIRECT', '1'),
    ('FAST_TRAIN_HEAD_ROWS', '32'),
    ('LOOP_INJECT', '1'),
    ('LOOP_NORM', '1'),
    ('LR_SIDE', '0.5'),
    ('MLP_HIDDEN', '3712'),
    ('MODEL_PRESET', 'STREAM+A'),
    ('MUON_MU_WARMUP', '300'),
    ('NUM_HEADS', '5'),
    ('OMP_NUM_THREADS', '3'),
    ('OPT_STAGE_VARIANT', 'soap,soap,soap,soap,soap,soap,muon,muon'),
    ('PIPE_BACKEND', 'nccl'),
    ('PIPE_INIT_SEED', '20261201'),
    ('PIPE_K', '2'),
    ('PIPE_LOG_TRAIN', '0'),
    ('PIPE_LOG_WIRE', '1'),
    ('PIPE_LR_MUON', '0.01768'),
    ('PIPE_LR_SCALE', '1'),
    ('PIPE_M', '4'),
    ('PIPE_MBSW_FWD_BITS_1', '6.2,6.2,6.2,6.2,6.2,5.9,6.2'),
    ('PIPE_MBSW_FWD_LIFT_NMIN_1', '0'),
    ('PIPE_MBSW_FWD_PRED_1', 'r1tk'),
    ('PIPE_MBSW_SCHEDULE', '160@0,320@1000:cap6:lr=0.0125'),
    ('PIPE_MB_ROWS', '160'),
    ('PIPE_NGRAM_HEAD', '1'),
    ('PIPE_PIPETEMPO', '2'),
    ('PIPE_RECOMPUTE', '1'),
    ('PIPE_STOP_AFTER', '0'),
    ('PIPE_TRAIN_STEPS', '2375'),
    ('PIPE_UPDATE', 'tick'),
    ('PIPE_VAL', 'cut'),
    ('PTR', '1'),
    ('PTR_BAND', '4096'),
    ('PTR_EVAL_BAND', '8192'),
    ('PYTORCH_ALLOC_CONF', 'expandable_segments:True'),
    ('SEED', '20261201'),
    ('SIDE', 'lowrank'),
    ('SIDE_RANK', '96'),
    ('SIDE_TARGET', 'value'),
    ('SOAP', '1'),
    ('SOAP_REFRESH', 'tick'),
    ('STAGE_LOOPS', '4,4,4,4,4,4,4,2'),
    ('STOP_AFTER_TARGET', '0'),
    ('TAIL_EMA_HORIZON', '150'),
    ('TAIL_EMA_MIX', '0.6'),
    ('TAIL_EMA_RAW', '0'),
    ('TAIL_EMA_START', '1900'),
    ('TIMING_DETAIL', '0'),
    ('TORCHINDUCTOR_COMPILE_THREADS', '3'),
    ('VAL_CTX_ROWS', '0'),
    ('VAL_HEAD_ROWS', '32'),
    ('VE_GATE', '12'),
):
    os.environ.setdefault(_k, _v)

import numpy as np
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


def _env_lenient(name, default, typ=int):
    """feat/comp-lift: a knob that only some modes read: parsed when it parses, else kept as the raw string (checked
    only when a mode that reads it is scheduled: an unused misspelt value never stops start-up)."""
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        return typ(v)
    except ValueError:
        return v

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
FAST_TRAIN_HEAD_DIRECT = _env("FAST_TRAIN_HEAD_DIRECT", False, bool)
FAST_TRAIN_HEAD_ROWS = _env("FAST_TRAIN_HEAD_ROWS", 0, int)
assert FAST_TRAIN_HEAD_ROWS >= 0 and (not FAST_TRAIN_HEAD_ROWS or FAST_SOFTCAP), "FAST_TRAIN_HEAD_ROWS needs FAST_SOFTCAP=1"
VAL_HEAD_ROWS = _env("VAL_HEAD_ROWS", 0, int)   # no-grad last-stage head over row chunks; 0 = off
assert VAL_HEAD_ROWS >= 0 and (VAL_HEAD_ROWS == 0 or FAST_SOFTCAP), "VAL_HEAD_ROWS needs FAST_SOFTCAP=1"
FAST_SIDE_PAD = _env("FAST_SIDE_PAD", False, bool)
FAST_ROPE = _env("FAST_ROPE", False, bool)
FAST_PACK_QKV_GRAD = _env("FAST_PACK_QKV_GRAD", False, bool)
FAST_QK_DIM = _env("FAST_QK_DIM", 0, int)
FAST_PACK_QKV = _env("FAST_PACK_QKV", False, bool)
FAST_FP8_QKV = _env("FAST_FP8_QKV", False, bool)
FAST_FP8_ATTN_O = _env("FAST_FP8_ATTN_O", False, bool)
FAST_VAL_EXACT = _env("FAST_VAL_EXACT", False, bool)
FAST_VAL_BOTH = _env("FAST_VAL_BOTH", False, bool)
FAST_VAL_PTR_BAND_STEPS = {int(s) for s in os.environ.get("FAST_VAL_PTR_BAND_STEPS", "").split(",") if s}
if FAST_VAL_PTR_BAND_STEPS and (not A5["PTR"] or min(FAST_VAL_PTR_BAND_STEPS) < 0):
    raise ValueError("FAST_VAL_PTR_BAND_STEPS requires PTR=1 and nonnegative validation steps")
FAST_QK_FUSE = _env("FAST_QK_FUSE", False, bool)
FAST_BANDED_MASK = _env("FAST_BANDED_MASK", False, bool)
_attn_layout_ranks = os.environ.get("FAST_ATTN_LAYOUT_RANKS")
FAST_ATTN_LAYOUT_RANKS = None if _attn_layout_ranks is None else {int(rank) for rank in _attn_layout_ranks.split(",") if rank}

def _use_attn_layouts(stage_index):
    return FAST_ATTN_LAYOUT_RANKS is None or stage_index in FAST_ATTN_LAYOUT_RANKS

FLEX_BLOCK = 128

def window_at(step: int) -> int:
    """(twin) attention window at a tick: linear warmup from ATTN_WINDOW_START over ATTN_WINDOW_WARMUP ticks."""
    w0, w1, n = mcfg["ATTN_WINDOW_START"], mcfg["ATTN_WINDOW"], mcfg["ATTN_WINDOW_WARMUP"]
    if w0 <= 0 or n <= 0:
        return w1
    return int(round(w0 + (w1 - w0) * min(1.0, step / n)))

def _banded_stream_mask(starts, pos, window, window_limit):
    """A query attends to contiguous keys from lower[q] through q, inclusive."""
    block = FLEX_BLOCK
    tokens = pos.numel()
    count = tokens // block
    # External callers may supply an arbitrary scalar tensor. The scheduler knows its
    # window ceiling at compile time, so its index storage is proportional to that band.
    limit = (window if isinstance(window, int) else tokens) if window_limit is None else window_limit
    width = min(count, 1 + (max(1, limit) + block - 2) // block)
    coord = pos.int().view(count, block)
    heads = starts.view_as(coord)
    starts_at = torch.where(heads, coord, -1)
    last_in_block = starts_at.amax(dim=1)
    carry = F.pad(torch.cummax(last_in_block, 0)[0][:-1], (1, 0), value=-1)
    horizon = window.clamp_min(0) if isinstance(window, Tensor) else max(0, window)
    boundary = torch.maximum(starts_at, coord + 1 - horizon)
    # Separate scans of 128 tokens also materialize the row bounds the attention
    # kernel reads. A single scan over all 262,144 tokens is expensive on H100.
    lower = torch.cummax(torch.maximum(boundary, carry[:, None]), dim=1)[0].reshape(-1)

    def mask_mod(b, h, q, kv):
        return (kv <= q) & (kv >= lower[q])

    idx = torch.arange(count, device=pos.device, dtype=torch.int32)
    offset = torch.arange(width, device=pos.device, dtype=torch.int32)[None, :]
    row = idx[:, None]
    edges = lower.view(count, block)
    first = edges[:, 0] // block
    full_start = torch.minimum((edges[:, -1] + block - 1) // block, idx)

    # Forward rows contain partial left-edge blocks, full middle blocks and a
    # partial diagonal. Transposition inverts the two monotone left boundaries.
    full_n = idx - full_start
    full_k = torch.minimum(full_start[:, None] + offset, row)
    partial_n = full_start - first + 1
    partial_k = torch.where(offset < (partial_n - 1)[:, None], first[:, None] + offset, row)
    any_end = torch.searchsorted(first.contiguous(), idx, right=True, out_int32=True)
    full_end = torch.searchsorted(full_start.contiguous(), idx, right=True, out_int32=True)
    full_q_n = full_end - idx - 1
    full_q = (row + 1 + offset).clamp_max(count - 1)
    partial_q_n = any_end - full_end + 1
    partial_q = torch.where(offset == 0, row, (full_end[:, None] + offset - 1).clamp_max(count - 1))

    def layout(x):
        return x[None, None].contiguous()

    return BlockMask((tokens, tokens), layout(partial_n), layout(partial_k), layout(full_n), layout(full_k),
                     layout(partial_q_n), layout(partial_q), layout(full_q_n), layout(full_q),
                     BLOCK_SIZE=(block, block), mask_mod=mask_mod), pos


def stream_attn_ctx(ids: Tensor, window: int, stream_len: int, shard_start=None, window_limit=None, allow_layouts=True):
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
    if FAST_BANDED_MASK and allow_layouts:
        return _banded_stream_mask(starts, pos, window, window_limit)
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

if FAST_QK_FUSE:
    import triton
    import triton.language as tl

    @triton.jit
    def _stream_qk_kernel(Q, K, CQ, CK, GQ, GK, OQ, OK, ANGLES,
                          ROWS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
                          PAD: tl.constexpr, QST: tl.constexpr, QSH: tl.constexpr,
                          KST: tl.constexpr, KSH: tl.constexpr, GSTQ: tl.constexpr,
                          GSHQ: tl.constexpr, GSDQ: tl.constexpr, GSTK: tl.constexpr,
                          GSHK: tl.constexpr, GSDK: tl.constexpr, AST: tl.constexpr,
                          ASD: tl.constexpr, BACKWARD: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
                          PACK_GRAD: tl.constexpr, GV, VST: tl.constexpr,
                          VSH: tl.constexpr, VSD: tl.constexpr):
        row = tl.program_id(0) * M + tl.arange(0, M)
        token, head = row // HEADS, row % HEADS
        lane = tl.arange(0, D)
        if PACK_GRAD:
            if tl.program_id(1) == 2:
                vcol = tl.arange(0, PAD)
                mask = row[:, None] < ROWS
                value = tl.load(GV + (token * VST + head * VSH)[:, None] + vcol[None, :] * VSD, mask, other=0.)
                voff = token * HEADS * (2 * DIM + PAD) + 2 * HEADS * DIM + head * PAD
                tl.store(OQ + voff[:, None] + vcol[None, :], value, mask)
                return
        if tl.program_id(1) == 0:
            xptr, invptr, gptr, optr = Q, CQ, GQ, OQ
            xbase = token * QST + head * QSH
            gbase, gsd = token * GSTQ + head * GSHQ, GSDQ
        else:
            xptr, invptr, gptr, optr = K, CK, GK, OK
            xbase = token * KST + head * KSH
            gbase, gsd = token * GSTK + head * GSHK, GSDK
        mask = (row[:, None] < ROWS) & (lane[None, :] < DIM // 2)
        a = ANGLES + token[:, None] * AST + lane[None, :] * ASD
        c = tl.load(a, mask, other=0.)
        s = tl.load(a + 1, mask, other=0.)
        xp = xptr + xbase[:, None] + lane[None, :]
        x1 = tl.load(xp, mask, other=0.).to(tl.float32)
        x2 = tl.load(xp + DIM // 2, mask, other=0.).to(tl.float32)
        if BACKWARD:
            # Invert the saved rotation to recover unit-normalized x. The only
            # extra saved state is one fp32 reciprocal RMS per head and token.
            n1, n2 = x1 * c - x2 * s, x1 * s + x2 * c
            gp = gptr + gbase[:, None] + lane[None, :] * gsd
            g1 = tl.load(gp, mask, other=0.).to(tl.float32)
            g2 = tl.load(gp + (DIM // 2) * gsd, mask, other=0.).to(tl.float32)
            u1 = g1 * c - g2 * s
            u2 = g1 * s + g2 * c
            proj = tl.sum(u1 * n1 + u2 * n2, 1) / DIM
            inv = tl.load(invptr + row, row < ROWS, other=0.)
            y1, y2 = (u1 - n1 * proj[:, None]) * inv[:, None], (u2 - n2 * proj[:, None]) * inv[:, None]
            if PACK_GRAD:
                off = token * HEADS * (2 * DIM + PAD) + tl.program_id(1) * HEADS * DIM + head * DIM
                yp = OQ + off[:, None] + lane[None, :]
            else:
                yp = optr + row[:, None] * DIM + lane[None, :]
        else:
            inv = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, 1) / DIM + 1.1920928955078125e-7)
            tl.store(invptr + row, inv, row < ROWS)
            # Inductor's compiled RMSNorm+RoPE retains fp32 through the rotation.
            n1 = x1 * inv[:, None]
            n2 = x2 * inv[:, None]
            y1, y2 = n1 * c + n2 * s, -n1 * s + n2 * c
            yp = optr + row[:, None] * PAD + lane[None, :]
            if PAD > DIM:
                tl.store(yp + DIM, 0., (row[:, None] < ROWS) & (lane[None, :] < PAD - DIM))
        tl.store(yp, y1, mask)
        tl.store(yp + DIM // 2, y2, mask)

    class _StreamQK(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, angles, padded_dim):
            dim, heads = q.size(-1), q.size(-2)
            q3, k3 = q.reshape(-1, heads, dim), k.reshape(-1, heads, dim)
            rows = q3.size(0) * heads
            a = torch.view_as_real(angles).reshape(-1, dim // 2, 2)
            oq = q.new_empty((*q.shape[:-1], padded_dim))
            ok = k.new_empty((*k.shape[:-1], padded_dim))
            cq = q.new_empty((rows,), dtype=torch.float32)
            ck = k.new_empty((rows,), dtype=torch.float32)
            block = 32
            _stream_qk_kernel[(triton.cdiv(rows, block), 2)](
                q3, k3, cq, ck, q3, k3, oq, ok, a, rows, heads, dim, padded_dim,
                q3.stride(0), q3.stride(1), k3.stride(0), k3.stride(1),
                0, 0, 0, 0, 0, 0, a.stride(0), a.stride(1), False,
                block, triton.next_power_of_2(dim // 2), False, q3, 0, 0, 0, num_warps=4)
            ctx.save_for_backward(oq, ok, a, cq, ck)
            ctx.dim = dim
            return oq, ok

        @staticmethod
        def backward(ctx, grad_q, grad_k):
            oq, ok, a, cq, ck = ctx.saved_tensors
            dim, heads, padded_dim = ctx.dim, oq.size(-2), oq.size(-1)
            gq = grad_q.reshape(-1, heads, padded_dim)
            gk = grad_k.reshape(-1, heads, padded_dim)
            dq = oq.new_empty((*oq.shape[:-1], dim))
            dk = ok.new_empty((*ok.shape[:-1], dim))
            rows = cq.numel()
            block = 32
            _stream_qk_kernel[(triton.cdiv(rows, block), 2)](
                oq, ok, cq, ck, gq, gk, dq, dk, a, rows, heads, dim, padded_dim,
                heads * padded_dim, padded_dim, heads * padded_dim, padded_dim,
                *gq.stride(), *gk.stride(), a.stride(0), a.stride(1), True,
                block, triton.next_power_of_2(dim // 2), False, gq, 0, 0, 0, num_warps=4)
            return dq, dk, None, None

    class _PackedStreamQK(torch.autograd.Function):
        """Write all three VJPs into the contiguous input required by the projection GEMM."""

        @staticmethod
        def forward(ctx, packed, angles, heads, dim, padded):
            b, t, _ = packed.shape
            q, k, v = packed.split((heads * dim, heads * dim, heads * padded), dim=-1)
            oq, ok = _StreamQK.forward(ctx, q.view(b, t, heads, dim), k.view(b, t, heads, dim), angles, padded)
            return oq, ok, v.view(b, t, heads, padded)

        @staticmethod
        def backward(ctx, grad_q, grad_k, grad_v):
            oq, ok, a, cq, ck = ctx.saved_tensors
            dim = ctx.dim
            b, t, heads, padded = oq.shape
            grad = oq.new_empty((b, t, heads * (2 * dim + padded)))
            gq = grad_q.reshape(-1, heads, padded)
            gk = grad_k.reshape(-1, heads, padded)
            gv = grad_v.reshape(-1, heads, padded)
            block = 32
            _stream_qk_kernel[(triton.cdiv(cq.numel(), block), 3)](
                oq, ok, cq, ck, gq, gk, grad, grad, a, cq.numel(), heads, dim, padded,
                heads * padded, padded, heads * padded, padded, *gq.stride(), *gk.stride(),
                a.stride(0), a.stride(1), True, block, triton.next_power_of_2(dim // 2),
                True, gv, *gv.stride(), num_warps=4)
            return grad, None, None, None, None

    fused_qk_rope = _StreamQK.apply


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
        self.qk_dim = FAST_QK_DIM or head_dim
        if FAST_QK_DIM:
            assert 0 < self.qk_dim <= head_dim and self.qk_dim % 4 == 0
        self.q = Linear(dim, self.num_heads * self.qk_dim)
        self.k = Linear(dim, self.num_heads * self.qk_dim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(self.qk_dim)
        self.ve_gate = None
        self.fp8_qkv = False
        self.allow_attn_layouts = True

    def packed_qkv(self, x, flat_out=False):
        # Form these from the currently bound weights. A delayed backward
        # may be replaying a different parameter version than the last forward.
        w = torch.cat((self.q.weight, self.k.weight, self.v.weight)).type_as(x)
        b = torch.cat((self.q.bias, self.k.bias, self.v.bias)).type_as(x)
        flat = x.flatten(0, 1)
        if self.fp8_qkv and x.is_cuda and x.dtype == torch.bfloat16 and flat.size(0) % 16 == 0:
            y = BodyFP8Matmul.apply(flat, w, b, 4.)
        else:
            y = F.linear(flat, w, b)
        if flat_out:
            return y.view(*x.shape[:2], y.size(-1))
        widths = (self.q.out_features, self.k.out_features, self.v.out_features)
        return (t.view(*x.shape[:2], self.num_heads, -1) for t in y.split(widths, dim=1))

    def forward(self, x: Tensor, actx=None, ve: Tensor = None):
        B, T = x.size(0), x.size(1)
        packed_grad = (FAST_PACK_QKV_GRAD and self.allow_attn_layouts and FAST_PACK_QKV and FAST_QK_FUSE and FAST_ROPE
                       and torch.is_grad_enabled() and actx is not None and len(actx) == 3
                       and x.is_cuda and x.dtype == torch.bfloat16 and self.head_dim == self.qk_dim == 128)
        if packed_grad:
            q, k, v = _PackedStreamQK.apply(self.packed_qkv(x, flat_out=True), actx[2], self.num_heads,
                                            self.qk_dim, self.head_dim)
        elif FAST_PACK_QKV or self.fp8_qkv:
            q, k, v = self.packed_qkv(x)
        else:
            q = self.q(x).view(B, T, self.num_heads, self.qk_dim)
            k = self.k(x).view(B, T, self.num_heads, self.qk_dim)
            v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        if self.ve_gate is not None and ve is not None:
            ve = ve.view_as(v) * head_gate(x, self.ve_gate, self.num_heads)
        if ve is not None:   # token-id value embedding (SIDE_TARGET=value|both)
            v = v + ve.view_as(v)
        fused = (FAST_QK_FUSE and actx is not None and len(actx) == 3 and q.is_cuda
                 and q.dtype == torch.bfloat16 and q.size(-1) in (96, 128) and self.head_dim in (96, 128)
                 and q.stride(-1) == k.stride(-1) == 1)
        if not fused and not packed_grad:
            q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if actx is None:     # upstream: causal within each 1024-token row
            q, k = self.rotary(q), self.rotary(k)
            if self.qk_dim != self.head_dim:
                q, k = (F.pad(a, (0, self.head_dim - self.qk_dim)) for a in (q, k))
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        else:                # stream: the B rows are one sequence of B*T tokens, block-sparse mask
            block_mask, pos = actx[:2]
            angles = actx[2] if len(actx) == 3 else None
            q, k, v = (t.reshape(1, B * T, self.num_heads, t.size(-1)) for t in (q, k, v))
            if fused and not packed_grad:
                q, k = fused_qk_rope(q, k, angles, self.head_dim)
            elif not packed_grad:
                q, k = self.rotary(q, pos, angles), self.rotary(k, pos, angles)
                if self.qk_dim != self.head_dim:
                    q, k = (F.pad(a, (0, self.head_dim - self.qk_dim)) for a in (q, k))
            y = flex_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                               block_mask=block_mask, scale=0.12).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class CachedDownProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, activated, weight, bias, saved):
        ctx.save_for_backward(activated, weight)
        return saved

    @staticmethod
    def backward(ctx, grad):
        activated, weight = ctx.saved_tensors
        grad = grad.reshape(-1, grad.size(-1))
        return ((grad @ weight).reshape_as(activated), grad.T @ activated.reshape(-1, activated.size(-1)),
                grad.sum(0), None)


# Optional GEMM epilogues adapted from modded-nanogpt (MIT, Copyright 2024 Keller Jordan).
_MLP_IMPL = _env("FAST_MLP_IMPL", "base")
_MLP_DUAL_LAYOUT = _env("FAST_MLP_DUAL_LAYOUT", 0, int)
if _MLP_DUAL_LAYOUT not in (0, 1, 2):
    raise ValueError("FAST_MLP_DUAL_LAYOUT must be 0, 1 or 2")
_MLP_FUSE_DBIAS = _env("FAST_MLP_FUSE_DBIAS", False, bool)
_MLP_BWD_FP8 = _env("FAST_MLP_BWD_FP8", 0, int)
_MLP_SAVE_FP8 = _env("FAST_MLP_SAVE_FP8", False, bool)
if _MLP_SAVE_FP8 and (_MLP_IMPL != "lean" or _MLP_BWD_FP8 != 2):
    raise ValueError("FAST_MLP_SAVE_FP8 needs FAST_MLP_IMPL=lean and FAST_MLP_BWD_FP8=2")
if _MLP_BWD_FP8 not in (0, 1, 2):
    raise ValueError("FAST_MLP_BWD_FP8 must be 0, 1 or 2")
if _MLP_BWD_FP8 and _MLP_IMPL not in ("fused", "lean"):
    raise ValueError("FAST_MLP_BWD_FP8 needs FAST_MLP_IMPL=fused or lean")
if _MLP_IMPL not in ("base", "fused", "lean", "relu", "gelu"):
    raise ValueError("FAST_MLP_IMPL must be base, fused, lean, relu or gelu")

if _MLP_IMPL in ("fused", "lean"):
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    @triton.jit
    def _mlp_tile(acc, bias, out_desc, aux_desc, trans_desc, grad_scale, col, row, n, MODE: tl.constexpr,
                  LEAN: tl.constexpr, HALF: tl.constexpr):
        if MODE == 0 or MODE == 6 or MODE == 8:  # biased up projection and activation
            cols = col + tl.arange(0, HALF)
            pre = (acc + tl.load(bias + cols, mask=cols < n, other=0.)[None, :]).to(tl.bfloat16)
            pos = tl.maximum(pre.to(tl.float32), 0.)
            post = (pos * pos).to(tl.bfloat16)
            if MODE == 6 or MODE == 8:
                q = tl.minimum(post.to(tl.float32) / tl.load(grad_scale), 448.).to(tl.float8e4nv)
                trans_desc.store([col, row], q.T)
            if MODE != 8:  # replay with a cached down result needs only the transposed FP8 activation
                out_desc.store([row, col], post)
            if not LEAN:
                aux_desc.store([row, col], pre)
        else:  # dPost = dY @ Wdown; apply the activation derivative before writing dPre
            if MODE == 7:
                saved = aux_desc.load([col, row]).T.to(tl.float32) * tl.load(grad_scale + 1)
            else:
                saved = aux_desc.load([row, col]).to(tl.float32)
            if LEAN:
                pos = tl.sqrt(saved).to(tl.bfloat16).to(tl.float32)
            else:
                pos = tl.maximum(saved, 0.)
            dpre = acc.to(tl.bfloat16).to(tl.float32) * (2. * pos)
            dpre = dpre.to(tl.bfloat16)
            if MODE == 2 or MODE == 7:  # FP8 dPre in the row/column layouts consumed by dX and dWup
                scaled = dpre.to(tl.float32) / tl.load(grad_scale)
                q = tl.maximum(tl.minimum(scaled, 57344.), -57344.).to(tl.float8e5)
                out_desc.store([row, col], q)
                trans_desc.store([col, row], q.T)
            else:
                out_desc.store([row, col], dpre)
            if MODE == 2 or MODE == 3 or MODE == 7:
                cols = col + tl.arange(0, HALF)
                tile_bias = tl.sum(dpre.to(tl.float32), 0)
                tl.store(bias + row // dpre.shape[0] * n + cols, tile_bias, mask=cols < n)

    @triton.jit
    def _mlp_gemm_kernel(a_desc, w_desc, out_desc, aux_desc, trans_desc, bias, scale, grad_scale, m, n, k,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                         SMS: tl.constexpr, MODE: tl.constexpr, LEAN: tl.constexpr,
                         DEQUANT: tl.constexpr):
        pid = tl.program_id(0)
        nt = tl.cdiv(n, BN)
        store_tile = pid - SMS
        for tile in tl.range(pid, tl.cdiv(m, BM) * nt, SMS, flatten=True):
            row, col = tile // nt * BM, tile % nt * BN
            acc = tl.full((BM, BN), 0., tl.float32)
            for ki in range(tl.cdiv(k, BK)):
                a = a_desc.load([row, ki * BK])
                w = w_desc.load([col, ki * BK])
                acc = tl.dot(a, w.T, acc)
            if DEQUANT == 0.:
                acc = acc * tl.load(scale)
            elif DEQUANT != 1.:
                acc = acc * DEQUANT
            store_tile += SMS
            row, col = store_tile // nt * BM, store_tile % nt * BN
            left, right = tl.split(tl.permute(tl.reshape(acc, (BM, 2, BN // 2)), (0, 2, 1)))
            _mlp_tile(left, bias, out_desc, aux_desc, trans_desc, grad_scale, col, row, n, MODE, LEAN, BN // 2)
            _mlp_tile(right, bias, out_desc, aux_desc, trans_desc, grad_scale, col + BN // 2, row, n, MODE, LEAN, BN // 2)

    # A custom op preserves the external TMA kernel boundary in the stage's compiled graphs.
    # The caller handles the VJP, including the gradients of both ordinary Linear biases.
    @torch.library.custom_op("pnano_mlp::epilogue", mutates_args=())
    def _mlp_epilogue(a: Tensor, w: Tensor, bias: Tensor, saved: Tensor | None,
                      lean: bool, dequant: float, scale: Tensor | None = None, reduce_bias: bool = False) -> tuple[Tensor, Tensor]:
        m, k = a.shape
        n = w.size(0)
        bm, bn, bk = 128, 256, 64
        sms = torch.cuda.get_device_properties(a.device).multi_processor_count
        out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
        pre = torch.empty((m, n) if saved is None and not lean else (0,),
                          dtype=torch.bfloat16, device=a.device)
        if reduce_bias:
            pre = torch.empty((triton.cdiv(m, bm), n), dtype=torch.float32, device=a.device)
            bias = pre
        aux = saved if saved is not None else (out if lean else pre)
        desc = TensorDescriptor.from_tensor
        grid = (min(sms, triton.cdiv(m, bm) * triton.cdiv(n, bn)),)
        _mlp_gemm_kernel[grid](desc(a.contiguous(), [bm, bk]), desc(w.contiguous(), [bn, bk]),
                               desc(out, [bm, bn // 2]), desc(aux, [bm, bn // 2]), desc(out, [bm, bn // 2]), bias,
                               bias if scale is None else scale, bias, m, n, k,
                               bm, bn, bk, sms, 3 if reduce_bias else int(saved is not None), lean, dequant,
                               num_stages=4 if saved is None else 3, num_warps=8)
        return out, pre

    @_mlp_epilogue.register_fake
    def _mlp_epilogue_fake(a, w, bias, saved, lean, dequant, scale=None, reduce_bias=False):
        shape = (a.size(0), w.size(0))
        aux = a.new_empty(((a.size(0) + 127) // 128, w.size(0)), dtype=torch.float32) if reduce_bias else (
            a.new_empty(shape if saved is None and not lean else (0,), dtype=torch.bfloat16))
        return a.new_empty(shape, dtype=torch.bfloat16), aux

    @torch.library.custom_op("pnano_mlp::save_post", mutates_args=())
    def _mlp_save_post(a: Tensor, w: Tensor, bias: Tensor, scale: Tensor, dequant: float,
                       need_post: bool) -> tuple[Tensor, Tensor]:
        m, k = a.shape
        n = w.size(0)
        bm, bn, bk = 128, 256, 64
        sms = torch.cuda.get_device_properties(a.device).multi_processor_count
        trans = a.new_empty((n, m), dtype=torch.float8_e4m3fn)
        post = a.new_empty((m, n) if need_post else (0,), dtype=torch.bfloat16)
        desc = TensorDescriptor.from_tensor
        td = desc(trans, [bn // 2, bm])
        pd = desc(post, [bm, bn // 2]) if need_post else td
        grid = (min(sms, triton.cdiv(m, bm) * triton.cdiv(n, bn)),)
        _mlp_gemm_kernel[grid](desc(a.contiguous(), [bm, bk]), desc(w.contiguous(), [bn, bk]),
                               pd, pd, td, bias, bias, scale, m, n, k, bm, bn, bk, sms,
                               6 if need_post else 8, True, dequant, num_stages=3, num_warps=8)
        return post, trans

    @_mlp_save_post.register_fake
    def _mlp_save_post_fake(a, w, bias, scale, dequant, need_post):
        m, n = a.size(0), w.size(0)
        return (a.new_empty((m, n) if need_post else (0,), dtype=torch.bfloat16),
                a.new_empty((n, m), dtype=torch.float8_e4m3fn))

    @torch.library.custom_op("pnano_mlp::grad_epilogue", mutates_args=())
    def _mlp_quant_grad(a: Tensor, w: Tensor, saved: Tensor, scale: Tensor, grad_scale: Tensor,
                        lean: bool, packed: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        m, k = a.shape
        n = w.size(0)
        bm, bn, bk = 128, 256, 64
        sms = torch.cuda.get_device_properties(a.device).multi_processor_count
        out = a.new_empty((m, n), dtype=torch.float8_e5m2)
        trans = a.new_empty((n, m), dtype=torch.float8_e5m2)
        partial_bias = a.new_empty((triton.cdiv(m, bm), n), dtype=torch.float32)
        desc = TensorDescriptor.from_tensor
        grid = (min(sms, triton.cdiv(m, bm) * triton.cdiv(n, bn)),)
        _mlp_gemm_kernel[grid](desc(a.contiguous(), [bm, bk]), desc(w.contiguous(), [bn, bk]),
                               desc(out, [bm, bn // 2]), desc(saved, [bn // 2, bm] if packed else [bm, bn // 2]),
                               desc(trans, [bn // 2, bm]), partial_bias, scale, grad_scale, m, n, k,
                               bm, bn, bk, sms, 7 if packed else 2, lean, 0., num_stages=3, num_warps=8)
        return out, trans, partial_bias

    @_mlp_quant_grad.register_fake
    def _mlp_quant_grad_fake(a, w, saved, scale, grad_scale, lean, packed=False):
        m, n = a.size(0), w.size(0)
        return (a.new_empty((m, n), dtype=torch.float8_e5m2), a.new_empty((n, m), dtype=torch.float8_e5m2),
                a.new_empty(((m + 127) // 128, n), dtype=torch.float32))

    # A transposed copy is needed by dW and the original layout by dX. Load each tile once.
    @triton.jit
    def _mlp_dual_kernel(src, row, trans, scale, m, n, BM: tl.constexpr, BN: tl.constexpr,
                         partial_bias=None, REDUCE_BIAS: tl.constexpr = False):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        valid = (rows[:, None] < m) & (cols[None, :] < n)
        x = tl.load(src + rows[:, None] * n + cols[None, :], mask=valid, other=0.).to(tl.float32)
        q = tl.maximum(tl.minimum(x / tl.load(scale), 448.), -448.).to(tl.float8e4nv)
        tl.store(row + rows[:, None] * n + cols[None, :], q, mask=valid)
        tl.store(trans + cols[:, None] * m + rows[None, :], q.T, mask=valid.T)
        if REDUCE_BIAS:
            tl.store(partial_bias + tl.program_id(0) * n + cols, tl.sum(x, axis=0), mask=cols < n)

    @torch.library.custom_op("pnano_mlp::quant_dual", mutates_args=())
    def _mlp_dual(x: Tensor, scale: Tensor) -> tuple[Tensor, Tensor]:
        m, n = x.shape
        row = torch.empty((m, n), device=x.device, dtype=torch.float8_e4m3fn)
        trans = torch.empty((n, m), device=x.device, dtype=torch.float8_e4m3fn)
        if _MLP_DUAL_LAYOUT:
            _mlp_dual_kernel[(triton.cdiv(m, 64), triton.cdiv(n, 128))](
                x.contiguous(), row, trans, scale, m, n, 64, 128, num_warps=8)
        else:
            _mlp_dual_kernel[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
                x.contiguous(), row, trans, scale, m, n, 32, 64)
        return row, trans

    @_mlp_dual.register_fake
    def _mlp_dual_fake(x, scale):
        return x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty(x.T.shape, dtype=torch.float8_e4m3fn)

    @torch.library.custom_op("pnano_mlp::quant_dual_bias", mutates_args=())
    def _mlp_dual_bias(x: Tensor, scale: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        m, n = x.shape
        row = x.new_empty((m, n), dtype=torch.float8_e4m3fn)
        trans = x.new_empty((n, m), dtype=torch.float8_e4m3fn)
        partial = x.new_empty((triton.cdiv(m, 64), n), dtype=torch.float32)
        _mlp_dual_kernel[(triton.cdiv(m, 64), triton.cdiv(n, 128))](
            x.contiguous(), row, trans, scale, m, n, 64, 128, partial, True, num_warps=8)
        return row, trans, partial

    @_mlp_dual_bias.register_fake
    def _mlp_dual_bias_fake(x, scale):
        row, trans = _mlp_dual_fake(x, scale)
        return row, trans, x.new_empty(((x.size(0) + 63) // 64, x.size(1)), dtype=torch.float32)

    def _mlp_current_scale(x):
        return (x.detach().abs().amax().float().clamp_min(1.e-12) / 448.).view(1)

    def _mlp_quant_t(x, scale):
        return ((x.T.float() / scale).clamp(-448., 448.).to(torch.float8_e4m3fn)).contiguous()

    def _mlp_fp8_backward(dy, x, w1, w2, post, pre, lean, stored_scales=None):
        sy, sw1, sw2 = _mlp_current_scale(dy), _mlp_current_scale(w1), _mlp_current_scale(w2)
        if _MLP_DUAL_LAYOUT == 1:
            yq, yqt, down_bias = torch.ops.pnano_mlp.quant_dual_bias(dy, sy)
        else:
            yq, yqt = torch.ops.pnano_mlp.quant_dual(dy, sy)
        # Use current scales on this pipeline: weights change between delivery and replay.
        if stored_scales is None:
            sx, sh = _mlp_current_scale(x), _mlp_current_scale(post)
        else:
            sx, sh = stored_scales
        saved = post if lean else pre
        if _MLP_BWD_FP8 == 2:
            # Conservative current dPre bound from input, weight and post-activation maxima.
            # E5M2 covers this range without carrying mutable delayed scales between stashed versions.
            sd = ((sy * 448.) * (sw2 * 448.) * dy.size(1) * (sh * 448.).sqrt()
                  * (2.02 / 57344.)).clamp_min(1.e-30)
            grad_scales = torch.cat((sd, sh)) if stored_scales is not None else sd
            dq, dqt, partial_bias = torch.ops.pnano_mlp.grad_epilogue(yq, _mlp_quant_t(w2, sw2),
                                                                      saved, sy * sw2, grad_scales, lean,
                                                                      stored_scales is not None)
            db = partial_bias.sum(0).to(w1.dtype)
        else:
            dpre, partial_bias = torch.ops.pnano_mlp.epilogue(yq, _mlp_quant_t(w2, sw2), w1, saved,
                                                  lean, 0., sy * sw2, _MLP_FUSE_DBIAS)
            sd = _mlp_current_scale(dpre)
            dq, dqt = torch.ops.pnano_mlp.quant_dual(dpre, sd)
            db = partial_bias.sum(0).to(w1.dtype) if _MLP_FUSE_DBIAS else dpre.sum(0)
        dx = torch._scaled_mm(dq, _mlp_quant_t(w1, sw1).T, sd, sw1, out_dtype=torch.bfloat16)
        xt = x if stored_scales is not None else _mlp_quant_t(x, sx)
        ht = post if stored_scales is not None else _mlp_quant_t(post, sh)
        dw1 = torch._scaled_mm(dqt, xt.T, sd, sx, out_dtype=torch.bfloat16)
        dw2 = torch._scaled_mm(yqt, ht.T, sy, sh, out_dtype=torch.bfloat16)
        db2 = down_bias.sum(0).to(dy.dtype) if _MLP_DUAL_LAYOUT == 1 else dy.sum(0)
        return dx, dw1, db, dw2, db2

    class _FusedStageMLP(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w1, b1, w2, b2, up_scale, down_scale, lean, cached, compact):
            a, b, dequant = x, w1, 1.
            ctx.compact = compact
            ctx.lean = lean
            if compact:
                if up_scale:
                    sx = torch.full((1,), 1. / up_scale, device=x.device, dtype=torch.float32)
                    a, xt = torch.ops.pnano_mlp.quant_dual(x, sx)
                    b, dequant = _e4m3(w1, 256.), 1. / (up_scale * 256.)
                else:
                    sx = _mlp_current_scale(x)
                    xt = _mlp_quant_t(x, sx)
                # The largest row norms bound every up-projection dot product by Cauchy-Schwarz.
                # The margin covers BF16 accumulation and optional E4M3 up-operand rounding.
                xn = torch.linalg.vector_norm(x.float(), dim=1).amax()
                wn = torch.linalg.vector_norm(w1.float(), dim=1).amax()
                cap = xn * wn * (1.14 if up_scale else 1.01) + b1.abs().amax().float()
                sh = (cap.square() / 448.).clamp_min(1.e-15).view(1)
                post, ht = torch.ops.pnano_mlp.save_post(a, b, b1, sh, dequant, cached is None)
                ctx.save_for_backward(xt, w1, w2, ht, sx, sh)
            else:
                if up_scale:
                    a, b, dequant = _e4m3(x, up_scale), _e4m3(w1, 256.), 1. / (up_scale * 256.)
                post, pre = torch.ops.pnano_mlp.epilogue(a, b, b1, None, lean, dequant)
                ctx.save_for_backward(x, w1, w2, post, pre)
            if cached is not None:
                return cached
            if down_scale:
                return BodyFP8Matmul.apply(post, w2, b2, down_scale)
            return F.linear(post, w2, b2)

        @staticmethod
        def backward(ctx, dy):
            if ctx.compact:
                x, w1, w2, post, sx, sh = ctx.saved_tensors
                grads = _mlp_fp8_backward(dy, x, w1, w2, post, None, True, (sx, sh))
                return (*grads, None, None, None, None, None)
            x, w1, w2, post, pre = ctx.saved_tensors
            if _MLP_BWD_FP8:
                grads = _mlp_fp8_backward(dy, x, w1, w2, post, pre, ctx.lean)
                return (*grads, None, None, None, None, None)
            # Wdown is (dim, hidden) in this trainer. Only its small weight is transposed.
            dpre, partial_bias = torch.ops.pnano_mlp.epilogue(dy, w2.T, w1, post if ctx.lean else pre,
                                                           ctx.lean, 1., None, _MLP_FUSE_DBIAS)
            db = partial_bias.sum(0).to(w1.dtype) if _MLP_FUSE_DBIAS else dpre.sum(0)
            return dpre @ w1, dpre.T @ x, db, dy.T @ post, dy.sum(0), None, None, None, None, None


class _LtStageActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, gelu):
        out = torch._addmm_activation(bias, x, w.T, use_gelu=gelu)
        ctx.gelu = gelu
        ctx.save_for_backward(x, w, bias if gelu else out)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, w, saved = ctx.saved_tensors
        if ctx.gelu:
            pre = F.linear(x, w, saved)
            dz = torch.ops.aten.gelu_backward(dy, pre, approximate="tanh")
        else:
            dz = torch.where(saved > 0, dy, 0.)
        return dz @ w, dz.T @ x, dz.sum(0), None


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int = 0):
        super().__init__()
        hdim = hidden or 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor, down_cache=None):
        if (_MLP_IMPL in ("fused", "lean") and x.is_cuda and x.dtype == torch.bfloat16
                and self.fc.bias is not None and self.proj.bias is not None
                and torch.cuda.get_device_capability(x.device)[0] >= 9
                and x.size(-1) % 16 == self.fc.out_features % 16 == 0
                and x.numel() // x.size(-1) % 16 == 0):
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            cached = down_cache.pop(0).reshape_as(flat) if down_cache is not None and torch.is_grad_enabled() else None
            out = _FusedStageMLP.apply(flat, self.fc.weight.type_as(x), self.fc.bias.type_as(x),
                                       self.proj.weight.type_as(x), self.proj.bias.type_as(x),
                                       self.fc.fp8_activation_multiplier if self.fc.fp8_body else 0.,
                                       self.proj.fp8_activation_multiplier if self.proj.fp8_body else 0.,
                                       _MLP_IMPL == "lean" or not torch.is_grad_enabled(), cached,
                                       _MLP_SAVE_FP8 and torch.is_grad_enabled()).view(shape)
            if down_cache is not None and cached is None:
                down_cache.append(out)
            return out
        if _MLP_IMPL in ("relu", "gelu"):
            shape = x.shape
            h = _LtStageActivation.apply(x.reshape(-1, shape[-1]), self.fc.weight.type_as(x),
                                         self.fc.bias.type_as(x), _MLP_IMPL == "gelu")
            x = h.view(*shape[:-1], self.fc.out_features)
        else:
            x = self.fc(x)
            x = x.relu().square()
        if down_cache is not None and torch.is_grad_enabled():
            return CachedDownProjection.apply(x, self.proj.weight.type_as(x), self.proj.bias.type_as(x),
                                              down_cache.pop(0))
        x = self.proj(x)
        if down_cache is not None:
            down_cache.append(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int, head_dim=128, num_heads=0, hidden=0):
        super().__init__()
        self.attn = CausalSelfAttention(dim, head_dim, num_heads)
        self.mlp = MLP(dim, hidden)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, actx=None, ve: Tensor = None, down_cache=None):
        x = x + self.attn(self.norm1(x), actx, ve)
        x = x + self.mlp(self.norm2(x), down_cache)
        return x

def _retention_contexts(ops):
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    # Matrices in these ATen ops store the contracted dimension first. The optional fused MLP
    # up op takes a native [out, in] weight and can also return its preactivation.
    rhs_index = {"aten::mm": 1, "aten::addmm": 2, "aten::_addmm_activation": 2,
                 "aten::_scaled_mm": 1, "aten::_scaled_mm_v2": 1}

    def policy(ctx, op, *args, **kwargs):
        if op is torch.ops.higher_order.flex_attention and ops in ("attn", "both", "attn_down"):
            return CheckpointPolicy.MUST_SAVE
        name = op.name()
        if ops in ("mm", "both") and (name in rhs_index or name in ("pnano_mlp::epilogue", "pnano_mlp::save_post")):
            return CheckpointPolicy.MUST_SAVE
        if ops == "attn_down" and name in rhs_index:
            rhs = args[rhs_index[name]]
            if rhs.size(0) > rhs.size(1):
                return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return create_selective_checkpoint_contexts(policy)


class StageBody(nn.Module):
    """(twin) The blocks of one stage (STAGE_LAYERS[s]), applied STAGE_LOOPS[s] times with shared weights. Loop
    iteration k > 0 optionally starts with an RMSNorm (own gains, LOOP_NORM) and/or adds a_k * (stage input)
    (LOOP_INJECT, a_k init 1)."""
    def __init__(self, layers, loops=1, inject=False, loop_norm=False, dim=1024):
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.loops = loops
        self.cache_down_start = 0
        self.retain_tail = None
        self.retain_context = None
        self.loop_norms = nn.ModuleList([RMSNorm(dim) for _ in range(loops - 1)]) if loop_norm and loops > 1 else None
        self.loop_inject = nn.Parameter(torch.ones(loops - 1)) if inject and loops > 1 else None

    def forward(self, x: Tensor, actx=None, ve: Tensor = None, down_cache=None):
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
            for j, (layer, ctx) in enumerate(zip(self.layers, contexts)):
                if self.retain_tail is not None and torch.is_grad_enabled() and (
                    it * len(self.layers) + j < self.loops * len(self.layers) - self.retain_tail
                ):
                    from torch.utils.checkpoint import checkpoint
                    if self.retain_context is None:
                        h = checkpoint(layer, h, ctx, ve, use_reentrant=False, preserve_rng_state=False)
                    else:
                        h = checkpoint(layer, h, ctx, ve, use_reentrant=False, preserve_rng_state=False,
                                       context_fn=self.retain_context)
                else:
                    cache = down_cache if down_cache is not None and it * len(self.layers) + j >= self.cache_down_start else None
                    h = layer(h, ctx, ve, cache)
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
        if FAST_SIDE_PAD and self.side_table.size(1) % 8:
            # A physically aligned BF16 scatter destination permits packed atomic adds
            # for repeated token IDs. Padding is temporary and has no trainable entries.
            pad = -self.side_table.size(1) % 8
            t = F.pad(self.side_table, (0, pad))[ids]
            return F.linear(t, F.pad(self.side_up.type_as(t), (0, pad)))
        t = self.side_table[ids]
        return F.linear(t, self.side_up.type_as(t))

# Last-stage count mixture (variant A, fd2186f). Only the gate is a parameter.
PIPE_NGRAM_HEAD = _env("PIPE_NGRAM_HEAD", False, bool)
_NG_V = 50304

def _s64(x: int) -> int:
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x

_NG_MUL = _s64(0x9E3779B97F4A7C15)
_NG_M1, _NG_M2 = _s64(0xBF58476D1CE4E5B9), _s64(0x94D049BB133111EB)
_NG_SEED = [_s64(0x243F6A8885A308D3 * (2 * i + 1)) for i in range(8)]

def _ng_mix(h: Tensor, seed: int) -> Tensor:
    """splitmix64-style finaliser of the int64 key h (wrapping arithmetic, logical shifts emulated by masks)"""
    h = h ^ seed
    h = h * _NG_M1
    h = h ^ ((h >> 31) & ((1 << 33) - 1))
    h = h * _NG_M2
    return h ^ ((h >> 29) & ((1 << 35) - 1))

def _ng_key(cols: list) -> Tensor:
    """int64 key of a tuple of id columns (pads are -1)"""
    h = torch.full_like(cols[0], 0x5BD1E995, dtype=torch.int64)
    for c in cols:
        h = h * _NG_MUL + (c.long() + 2)
        h = h ^ ((h >> 27) & ((1 << 37) - 1))
    return h

def _ng_cols(ids: Tensor, n: int) -> list:
    """the n ids ending at position t (oldest first) within the row; -1 before the row start"""
    x = ids.long()
    return [F.pad(x[:, :x.size(1) - j], (j, 0), value=-1) if j else x for j in range(n - 1, -1, -1)]

def _ng_pack(cols):
    """Pack the joint key in token order. Row-start padding is masked by the caller."""
    key = cols[0].long()
    for token in cols[1:]:
        key = (key << 16) | token.long()
    return key

def _ng_candidates(key, mask):
    """Two reversible permutations: keep the quotient and XOR a seeded mix of it into the remainder."""
    quotient = key >> mask.bit_length()
    s1 = (key ^ _ng_mix(quotient, _NG_SEED[2])) & mask
    s2 = (key ^ _ng_mix(quotient, _NG_SEED[3])) & mask
    # The low tag bit distinguishes the two permutations, and zero denotes an empty slot.
    # XOR with the same seeded mix recovers the original low bits from the slot.
    # The largest tag is 2**(48 - index_bits + 1), including the empty sentinel.
    # At 27 index bits all tags fit int32. Tiny test banks check before narrowing.
    tag = quotient << 1
    if mask.bit_length() >= 19:
        tag = tag.int()
    return s1, tag + 1, s2, tag + 2

def _ng_joint_get(Jt: Tensor, Jc: Tensor, kj: Tensor, mask: int) -> Tensor:
    """Count of this packed key, or zero when neither candidate owns it."""
    s1, t1, s2, t2 = _ng_candidates(kj, mask)
    return torch.where(Jt[s1] == t1, Jc[s1], torch.where(Jt[s2] == t2, Jc[s2], torch.zeros_like(Jc[s1])))

def _ng_joint_add(Jt: Tensor, Jc: Tensor, uk: Tensor, cnt: Tensor, mask: int) -> Tensor:
    """Update resident keys, then claim empty slots in order. Return only first admissions."""
    s1, t1, s2, t2 = _ng_candidates(uk, mask)
    in1 = Jt[s1] == t1
    in2 = (Jt[s2] == t2) & ~in1
    c32 = cnt.to(torch.int32)
    Jc.index_add_(0, s1[in1], c32[in1])
    Jc.index_add_(0, s2[in2], c32[in2])
    new = ~(in1 | in2)
    rest = new.clone()
    for sl, tg in ((s1, t1), (s2, t2)):
        if tg.dtype == torch.int64:
            eligible = rest & (tg <= torch.iinfo(torch.int32).max)
        else:
            eligible = rest
        idx = (eligible & (Jt[sl] == 0)).nonzero().squeeze(1)
        if idx.numel() == 0:
            continue
        Jt.scatter_reduce_(0, sl[idx], tg[idx].int(), "amax")
        win = Jt[sl[idx]] == tg[idx]
        Jc.index_add_(0, sl[idx][win], c32[idx][win])
        rest[idx[win]] = False
    return new & ~rest


class NgramCounts:
    """Rank-local training-stream state, deliberately outside weight versions and EMA."""
    def __init__(self, bits=27):
        self.slots = 1 << bits
        self.tables = None
        self.rows = self.updates = 0

    def allocate(self, dev):
        if self.tables is not None:
            return self.tables
        K, J, C = 3, self.slots, self.slots
        z = lambda n: torch.zeros(n, dtype=torch.int32, device=dev)
        t = dict(U1=torch.zeros(_NG_V, dtype=torch.int64, device=dev), N1=torch.zeros((), dtype=torch.int64, device=dev),
                 C2=z(_NG_V), D2=z(_NG_V))
        for k in range(2, K + 1):
            t[f"Jt{k}"], t[f"Jc{k}"] = z(J), z(J)      # joint (ctx, y): 2-choice tagged slots (tag, count)
            if k >= 3:
                t[f"Ca{k}"], t[f"Cb{k}"], t[f"Da{k}"], t[f"Db{k}"] = z(C), z(C), z(C), z(C)
        self.tables = t
        return t

    @torch.no_grad()
    def lookup(self, ids, targets):
        tb = self.allocate(ids.device)
        K, mJ, mC = 3, self.slots - 1, self.slots - 1
        y = targets.long().clamp_min(0)
        p = (tb["U1"][y].float() + 1.0) / (tb["N1"].float() + _NG_V)
        feats = []
        for k in range(2, K + 1):
            cols = _ng_cols(ids, k - 1)
            valid = cols[0] >= 0
            if k == 2:
                Cn, Dn = tb["C2"][ids.long()], tb["D2"][ids.long()]
            else:
                kc = _ng_key(cols)
                sa, sb = _ng_mix(kc, _NG_SEED[0]) & mC, _ng_mix(kc, _NG_SEED[1]) & mC
                Cn = torch.minimum(tb[f"Ca{k}"][sa], tb[f"Cb{k}"][sb])
                Dn = torch.minimum(tb[f"Da{k}"][sa], tb[f"Db{k}"][sb])
            Jn = _ng_joint_get(tb[f"Jt{k}"], tb[f"Jc{k}"], _ng_pack(cols + [y]), mJ)
            Cn = torch.where(valid, Cn, 0).float()
            Dn = torch.where(Cn > 0, Dn.float().clamp_min(1.0), 0.0)
            Jn = torch.minimum(torch.where(valid, Jn, 0).float(), Cn)
            p = torch.where(Cn > 0, (Jn + Dn * p) / (Cn + Dn).clamp_min(1.0), p)
            feats += [torch.log1p(Cn), torch.log1p(Dn)]
        f = torch.stack(feats, -1).view(-1, len(feats)) * 0.1
        return p.reshape(-1), f

    @torch.no_grad()
    def update(self, ids, targets, row0):
        if row0 != self.rows:
            raise RuntimeError(f"ngram training row {row0}, expected {self.rows}")
        tb = self.allocate(ids.device)
        K, mJ, mC = 3, self.slots - 1, self.slots - 1
        x, yy = ids.long(), targets.long()
        y = yy.reshape(-1)
        tb["U1"].index_add_(0, y, torch.ones_like(y))
        tb["N1"] += y.numel()
        for k in range(2, K + 1):
            cols = _ng_cols(x, k - 1)
            valid = (cols[0] >= 0).reshape(-1)
            kj = _ng_pack(cols + [yy]).reshape(-1)[valid]
            uj, inv, cnt = torch.unique(kj, return_inverse=True, return_counts=True)
            fresh = _ng_joint_add(tb[f"Jt{k}"], tb[f"Jc{k}"], uj, cnt, mJ)
            pos = torch.empty_like(uj).scatter_(0, inv, torch.arange(kj.numel(), device=kj.device))   # one member each
            first = pos[fresh]
            one = lambda n: torch.ones(n, dtype=torch.int32, device=kj.device)
            if k == 2:
                cx = x.reshape(-1)[valid]
                tb["C2"].index_add_(0, cx, one(cx.numel()))
                tb["D2"].index_add_(0, cx[first], one(first.numel()))
            else:
                kc = _ng_key(cols).reshape(-1)[valid]
                uc, cc = torch.unique(kc, return_counts=True)
                ca, cb = _ng_mix(uc, _NG_SEED[0]) & mC, _ng_mix(uc, _NG_SEED[1]) & mC
                oc = torch.minimum(tb[f"Ca{k}"][ca], tb[f"Cb{k}"][cb])
                nc = (oc.long() + cc).clamp(max=2**31 - 1).to(torch.int32)
                tb[f"Ca{k}"].scatter_reduce_(0, ca, nc, "amax")
                tb[f"Cb{k}"].scatter_reduce_(0, cb, nc, "amax")
                ud, cd = torch.unique(kc[first], return_counts=True)       # distinct counts: count-min, conservative
                da, db = _ng_mix(ud, _NG_SEED[0]) & mC, _ng_mix(ud, _NG_SEED[1]) & mC
                nd = (torch.minimum(tb[f"Da{k}"][da], tb[f"Db{k}"][db]).long() + cd).clamp(max=2**31 - 1).to(torch.int32)
                tb[f"Da{k}"].scatter_reduce_(0, da, nd, "amax")
                tb[f"Db{k}"].scatter_reduce_(0, db, nd, "amax")
        self.rows += ids.size(0)
        self.updates += 1


@torch.compiler.disable
def ngram_loss(ptr, hn, ids, targets, prob, base_loss):
    """Train the gate against detached network probabilities and hidden states."""
    p_ng, features = ptr.ng_counts.lookup(ids, targets)
    h = hn.flatten(0, 1)
    w, dim = ptr.ng_gate, h.size(-1)
    z = (F.linear(h.detach(), w[None, :dim].type_as(h)).squeeze(-1).float()
         + features @ w[dim:-1].float() + w[-1].float())
    # Each weight keeps its own small tail derivative when the opposite sigmoid rounds to one.
    beta = F.logsigmoid(z).exp()
    mixed = F.logsigmoid(-z).exp() * prob.detach() + beta * p_ng
    ok = targets.reshape(-1) >= 0
    loss = torch.where(ok, -mixed.clamp_min(1e-30).log(), 0.).sum()
    if not torch.is_grad_enabled():
        ptr.ng_diag.add_(torch.stack((ok.sum(), loss, base_loss, (beta * ok).sum())))
    return loss + (base_loss - base_loss.detach())


@contextmanager
def ngram_rehearsal(ptr):
    """Drop the rehearsal's tables and diagnostics even when the training tick raises."""
    live, diag = ptr.ng_counts, ptr.ng_diag.clone()
    ptr.ng_counts = NgramCounts(live.slots.bit_length() - 1)
    try:
        yield
    finally:
        ptr.ng_counts = live
        ptr.ng_diag.copy_(diag)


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
        if PIPE_NGRAM_HEAD:
            self.ng_gate = nn.Parameter(torch.empty(dim + 4 + 1))
            self.register_buffer("ng_diag", torch.zeros(4), persistent=False)
            self.ng_counts = NgramCounts()
        self.band_sum = None  # temporary validation-only accumulator, outside parameters and weight versions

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

def _chunk_nll(raw, target, copy_prob, sink_prob, gate, mode):
    idx = target.clamp_min(0)[:, None]
    if mode == "slot":
        idx = torch.cat((idx, torch.full_like(idx, PTR_SLOT)), dim=1)
    lse, z = SoftcapStats.apply(raw, idx, PTR_SLOT if mode == "slot" else -1)
    if mode == "ce":
        nll = lse - z[:, 0]
    else:
        lm = torch.exp(z[:, 0] - lse)
        if mode == "slot":
            d = z[:, 1] - lse
            gate = torch.sigmoid(d)
            p = lm * (torch.sigmoid(-d) + gate * sink_prob) + gate * copy_prob
        elif mode == "ext":
            p = lm * (1 - gate + gate * sink_prob) + gate * copy_prob
        else:
            p = lm * sink_prob + copy_prob
        nll = -torch.log(p.clamp_min(1e-30))
    return torch.where(target >= 0, nll, 0.).sum()



def _chunk_unit_vjp(raw, target, copy_prob, sink_prob, gate, mode):
    """Unit gradient of the summed mixed loss. Softcap bounds every exponent to [-15, 15]."""
    x = raw.float()
    r = (x.square() + 225.).rsqrt()
    z = 15. * x * r
    cols = torch.arange(raw.size(-1), device=raw.device)
    tgt = target.clamp_min(0)
    zy = z.gather(1, tgt[:, None])[:, 0]
    exp_z = z.exp()
    if mode == "slot":
        exp_z = torch.where(cols == PTR_SLOT, 0., exp_z)
    lse = exp_z.sum(-1).log()
    ok = target >= 0
    optional_grads = ()
    if mode == "ce":
        loss = torch.where(ok, lse - zy, 0.).sum()
        dlse = ok.float()
        dy = -dlse
    else:
        lm = (zy - lse).exp()
        if mode == "slot":
            odds = z[:, PTR_SLOT] - lse
            alpha = torch.sigmoid(odds)
            other = torch.sigmoid(-odds)
        elif mode == "ext":
            alpha, other = gate, 1. - gate
        else:
            alpha, other = 1., 0.
        lm_weight = other + alpha * sink_prob
        prob = lm * lm_weight + alpha * copy_prob
        safe = prob.clamp_min(1e-30)
        loss = torch.where(ok, -safe.log(), 0.).sum()
        dprob = torch.where(ok & (prob >= 1e-30), -safe.reciprocal(), 0.)
        dy = dprob * lm * lm_weight
        dlse = -dy
        optional_grads = (dprob * alpha, dprob * lm * alpha)
        if mode in ("slot", "ext"):
            da = dprob * (copy_prob + lm * (sink_prob - 1.))
            if mode == "slot":
                dslot = da * alpha * other
                dlse = dlse - dslot
            else:
                optional_grads = (*optional_grads, da)
    dz = (exp_z * (-lse).exp()[:, None]) * dlse[:, None]
    dz = dz + torch.where(cols == tgt[:, None], dy[:, None], 0.)
    if mode == "slot":
        dz = dz + torch.where(cols == PTR_SLOT, dslot[:, None], 0.)
    draw = (dz * r) * 15 + (-0.5 * (dz * (15 * x)) * r.pow(3)) * (2 * x)
    if PIPE_NGRAM_HEAD:
        return loss, draw.to(raw.dtype), prob, *optional_grads
    return loss, draw.to(raw.dtype), *optional_grads


_TRAIN_CHUNK = []
_TRAIN_DIRECT = []


class ChunkedHeadLoss(torch.autograd.Function):
    """Compute the scalar loss and its unit cotangent one vocabulary block at a time."""
    @staticmethod
    def forward(ctx, hn, weight, bias, targets, copy_prob, sink_prob, gate, mode, rows):
        h = hn.flatten(0, 1)
        w = weight.to(h.dtype)
        b = bias.to(h.dtype) if bias is not None else None
        dh = torch.empty_like(h)
        dw = torch.zeros_like(weight, dtype=torch.float32)
        db = torch.zeros_like(bias, dtype=torch.float32) if bias is not None else None
        probs = [p for p in (copy_prob, sink_prob, gate) if p is not None]
        dprobs = [torch.empty_like(p) for p in probs]
        if PIPE_NGRAM_HEAD:
            net_prob = torch.empty_like(copy_prob)
        loss = h.new_zeros((), dtype=torch.float32)
        n = rows * hn.size(1)
        for start in range(0, h.size(0), n):
            s = slice(start, start + n)
            raw = F.linear(h[s], w, b)
            block = [p[s].detach() if p is not None else None for p in (copy_prob, sink_prob, gate)]
            if FAST_TRAIN_HEAD_DIRECT:
                value, dlogits, *dp = _TRAIN_DIRECT[0](raw, targets[s], *block, mode)
                if PIPE_NGRAM_HEAD:
                    net_prob[s] = dp.pop(0)
            else:
                raw.requires_grad_()
                leaves = [p.requires_grad_() for p in block if p is not None]
                with torch.enable_grad():
                    value = _TRAIN_CHUNK[0](raw, targets[s], *block, mode)
                    dlogits, *dp = torch.autograd.grad(value, [raw, *leaves])
            loss.add_(value.detach())
            dh[s] = dlogits @ w
            # Accumulate the cross-token reduction in fp32. Round once at the same
            # bf16 weight-cast boundary as the ordinary projection.
            if h.dtype in (torch.bfloat16, torch.float16) and h.is_cuda:
                dw.add_(torch.mm(dlogits.T, h[s], out_dtype=torch.float32))
            else:
                dw.add_(dlogits.T @ h[s])
            if db is not None:
                db.add_(dlogits.sum(0, dtype=torch.float32))
            for dest, source in zip(dprobs, dp):
                dest[s] = source
            del raw, dlogits, value
        ctx.save_for_backward(dh.view_as(hn), dw.to(w.dtype), db.to(b.dtype) if db is not None else None, *dprobs)
        if PIPE_NGRAM_HEAD:
            ctx.set_materialize_grads(False)
            ctx.mark_non_differentiable(net_prob)
            return loss, net_prob
        return loss

    @staticmethod
    def backward(ctx, scale, *unused):
        dh, dw, db, *dp = ctx.saved_tensors
        # The public loss is a scalar. Applying its cotangent here preserves AMP
        # loss scaling and the scheduler's microbatch normalization.
        grads = [p * scale for p in dp] + [None] * (3 - len(dp))
        return dh * scale, dw * scale, db * scale if db is not None else None, None, *grads, None, None


@torch.compiler.disable
def training_head_rows(proj, hn, targets, copy_prob=None, sink_prob=None, gate=None, mode="ce", rows=1):
    # Keep the chunk loop out of the outer graph so the compiler cannot retain
    # several vocabulary outputs. Compile the loss and its backward for each shape.
    if FAST_TRAIN_HEAD_DIRECT and not _TRAIN_DIRECT:
        _TRAIN_DIRECT.append(torch.compile(_chunk_unit_vjp, dynamic=False) if PIPE_COMPILE else _chunk_unit_vjp)
    if not FAST_TRAIN_HEAD_DIRECT and not _TRAIN_CHUNK:
        _TRAIN_CHUNK.append(torch.compile(_chunk_nll, dynamic=False) if PIPE_COMPILE else _chunk_nll)
    return ChunkedHeadLoss.apply(hn, proj.weight, proj.bias, targets.reshape(-1), copy_prob, sink_prob, gate, mode, rows)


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
    if head is not None and grad:
        assert mtp_w is None
        gate = None
        if A5["PTR_GATE"] == "ext":
            g = ptr.ptr_gate
            gate = torch.sigmoid(F.linear(h, g[None, :-1].type_as(h)).squeeze(-1).float() + g[-1])
        result = training_head_rows(head[0], hn, tg, p_copy, a_sink, gate, A5["PTR_GATE"], head[1])
        if PIPE_NGRAM_HEAD:
            base_loss, prob = result
            return ngram_loss(ptr, hn, ids, targets, prob, base_loss)
        return result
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
        if FAST_VAL_PTR_BAND_STEPS and ptr.band_sum is not None:
            # Alternate lookback on exactly this hidden state, LM distribution and learned gate.
            # Only the pointer's blocked causal attention changes; a second codec/body/head pass is unnecessary.
            train_rows = max(1, min(A5["PTR_BAND"] // SEQ_LEN, stream_rows or 1))
            train_L = SEQ_LEN * largest_divisor_leq(rows, train_rows)
            if train_L == L:
                alt_loss = loss
            else:
                alt_copy, alt_sink = ptr_probs(q, k, sink_s, flat_ids.long(), tg, doc, train_L,
                                               A5["PTR_SELF"], H, A5["PTR_MAXBACK"])
                if A5["PTR_GATE"] == "slot":
                    alt_p = p_lm * (torch.sigmoid(-dz) + alpha * alt_sink) + alpha * alt_copy
                elif A5["PTR_GATE"] == "ext":
                    alt_p = p_lm * (1.0 - alpha + alpha * alt_sink) + alpha * alt_copy
                else:
                    alt_p = p_lm * alt_sink + alt_copy
                alt_loss = torch.where(ok, -torch.log(alt_p.clamp_min(1e-30)), 0.).sum()
            ptr.band_sum.add_(alt_loss)
    if PIPE_NGRAM_HEAD:
        loss = ngram_loss(ptr, hn, ids, targets, p, loss)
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


def ptr_band_readout(schedule, readout, step, label, val_inputs, val_targets, *args):
    if step not in FAST_VAL_PTR_BAND_STEPS:
        return readout(val_inputs, val_targets, *args)
    alt = torch.zeros((), device=val_targets.device)
    ptr = schedule.stage.submod.ptr if schedule.r == schedule.P - 1 else None
    if ptr is not None:
        ptr.band_sum = alt
    try:
        scored = readout(val_inputs, val_targets, *args)
    finally:
        if ptr is not None:
            ptr.band_sum = None
    pair = torch.stack((alt, scored))
    dist.broadcast(pair, src=schedule.P - 1)
    if schedule.r == 0:
        narrow, ordinary = (pair.double() / val_targets.numel()).tolist()
        print0(f"FAST_VAL_PTR_BAND step:{step} weights:{label} train_band:{A5['PTR_BAND']} "
               f"eval_band:{A5['PTR_EVAL_BAND']} train_band_nll:{narrow:.12f} "
               f"eval_band_nll:{ordinary:.12f} delta:{narrow-ordinary:.12f}", console=True)
    return scored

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
    if name.endswith("ng_gate"):
        w.zero_()
        w[-1] = math.log(0.02 / 0.98)
        return True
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
    FWD_BITS=_env("CODEC_FWD_BITS", "none"),       # none (bf16) | 1..8 bits per coordinate, forward leg; also a
                                                   # fraction x (5.2): ceil(x)-bit codes, step widened by 2^(ceil(x)-x)
    BWD_BITS=_env("CODEC_BWD_BITS", "none"),       # same, gradient leg
    FWD_ROUND=_env("CODEC_FWD_ROUND", "dither"),   # rtn | sr (stochastic rounding) | dither (subtractive, shared seed)
    BWD_ROUND=_env("CODEC_BWD_ROUND", "dither"),
    FWD_CLIP=_env("CODEC_FWD_CLIP", "absmax"),     # absmax (no clipping; safe default) | auto (Gaussian MSE-optimal range
    BWD_CLIP=_env("CODEC_BWD_CLIP", "absmax"),     # x RMS: clips the rare energy-heavy tokens, use only with TSCALE) | <float>
                                                   # half-range in channel RMS; twin packages A / C (dir6 report):
                                                   # TSCALE=none FWD_BITS=5.2 BWD_BITS=8 BWD_CLIP=64 (step 0.5 RMS) / 90
    SCALE=_env("CODEC_SCALE", "channel"),          # channel: one bf16 step per channel per message (header)
                                                   # row: one per channel per row (sequence) of the message
    MSG_ROWS=_env("CODEC_MSG_ROWS", 0, int),       # rows of one real message as seen by this process (0 = whole
                                                   # tensor); the twin sets it to 512/M/G, the pipeline to mbs
    FRAME_ROWS=_env("CODEC_FRAME_ROWS", 0, int),   # independent fits per physical message; 0 preserves its whole frame
    BATCH_FRAMES=_env("CODEC_BATCH_FRAMES", True, bool),  # 0 selects the looped subframe reference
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
    FWD_KLT=_env("CODEC_FWD_KLT", False, bool),    # fit and ship a separate rotation for each forward frame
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
                                                   # for bit; only `used` shrinks. 0 = off. g must divide the 1024-token
                                                   # row (start-up check), so every frame is whole lanes; long lanes
                                                   # (feat/comp-lanes64: 16..64) send fewer lane fields but take g * K / 2
                                                   # sequential decoder steps per lane
    HUFF_FWD=_env("CODEC_HUFF_FWD", 0, int),       # feat/comp-lanes64: lane size g of the forward / gradient leg only
    HUFF_BWD=_env("CODEC_HUFF_BWD", 0, int),       # (0 = CODEC_HUFF's g). CODEC_HUFF > 0 still switches the layer on;
                                                   # e.g. CODEC_HUFF=4 CODEC_HUFF_FWD=64: long lanes on the activations,
                                                   # the class-coded gradient stays at 4. Same start-up check as CODEC_HUFF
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
    HUFF_CLASS=_env("CODEC_HUFF_CLASS", ""),       # feat/comp-classcoder: "" (off) | bwd | fwd | both: on these legs a
                                                   # frame may also take the class-conditional Huffman body (flag 2):
                                                   # tokens grouped by the size of their codes, one set of tables per
                                                   # group (format at _huff_class_enc). Lossless; only `used` shrinks.
                                                   # Needs CODEC_HUFF > 0 and the *_BITS quantiser on that leg, no ESCAPE
    HUFF_CLASS_FUSED=_env("CODEC_HUFF_CLASS_FUSED", False, bool),  # feat/classcoder-fuse: whole-message frames with
                                                   # CODEC_HUFF_CLASS code all streams of a frame (ordinary, class ids,
                                                   # every class) in shared Triton launches: same bytes, two host
                                                   # syncs per pack, one per unpack. Falls back to the code above
                                                   # whenever it cannot run (CPU, no fast path, a table needing the
                                                   # reference coder, a header it cannot read)
    ANS=_env("CODEC_ANS", "0"),                    # feat/comp-rans: 0 (off) | fwd | bwd | both: on these legs the frame
                                                   # body is interleaved rANS (flag 3) instead of Huffman; lossless,
                                                   # only `used` shrinks. Needs CODEC_HUFF > 0 on the leg (its frame
                                                   # format; Huffman stays the loud fallback), the *_BITS quantiser, no
                                                   # TSCALE on the leg. Format and contexts at _ans_body_enc
    ANS_TABLES=_env("CODEC_ANS_TABLES", "msg"),    # msg: every frame carries its own quantised tables (self-contained)
                                                   # prev: tables from the previous frame of this leg on this link
                                                   # (state on both ends, static tables for the first frame)
    ANS_CTX_FWD=_env("CODEC_ANS_CTX_FWD", "ch,u4"),   # rANS contexts per leg: any of ch (channel), cls (the class coder's
    ANS_CTX_BWD=_env("CODEC_ANS_CTX_BWD", "cls,u4"),  # token class, sent first) and u1/u2/u4/u8 (dither-value bins)
    ANS_STEPS=_env("CODEC_ANS_STEPS", 1280, int),  # at most this many symbols per main-stream rANS lane where the frame's
                                                   # token count has a power-of-two divisor that allows it (else the
                                                   # smallest lane count dividing it: e.g. 161 rows -> 161 steps); the
                                                   # class-id stream keeps its own lanes (>= 320 tokens each: 320 / 512
                                                   # steps at 160 / 256 rows), whatever this knob (fewer lanes: fewer state
                                                   # bytes, longer sequential decode); at 1280: 160-row frames 4096
                                                   # lanes of 1280 steps, 256-row frames 8192 lanes of 1024 steps
    PREWARM_ROWS=_env("CODEC_PREWARM_ROWS", ""),   # assembly: extra frame sizes (rows, comma list) the codec is
                                                   # pre-warmed for before the clock (a mid-run message-size switch);
                                                   # the seed budget is checked at the smallest of them and MSG_ROWS
    ANS_E8=_env("CODEC_ANS_E8", "cos"),            # assembly: an E8 leg (CODEC_*_LATTICE=e8) under CODEC_ANS takes the
                                                   # E8 rANS body (body type 3 + the E8 marker): dither bins of the E8
                                                   # cell dither, plus (cos) the groups' coset bits sent first as a
                                                   # context. ud: bins only
    NGRAM=_env("CODEC_NGRAM", 0, int),             # fixed anchor only: also add free seed codes of the previous n tokens
                                                   # of the row (channel-permuted views of the same table, own gains)
    FWD_PRED=_env("CODEC_FWD_PRED", "none"),       # feat/comp-r1: none | r1. Lossless prediction of the forward codes
                                                   # inside each frame (nothing kept between frames): per-frame id means
                                                   # (billed side info) + a lag-TAPS predictor along the row from the
                                                   # previously decoded tokens (matrices billed per frame). The entropy
                                                   # coder codes (q - q~) mod 2^bits instead of q; the receiver restores
                                                   # q bit for bit, so training is unchanged and only `used` shrinks.
                                                   # Needs CODEC_HUFF > 0, numeric CODEC_FWD_BITS with the dither, no
                                                   # forward TSCALE. Format and arithmetic at _r1_frame_encode
    FWD_PRED_MEANS=_env("CODEC_FWD_PRED_MEANS", True, bool),  # r1: per-frame id means on (needs the token ids at both
                                                   # ends: CODEC_IDS=local / PIPE_LOCAL_IDS, or ids on the wire); 0 =
                                                   # the id-free subset (lag prediction only)
    FWD_PRED_MIN=_env("CODEC_FWD_PRED_MIN", 4, int),   # r1: an id gets a mean when it occurs >= this many times in the frame
    FWD_PRED_TAPS=_env("CODEC_FWD_PRED_TAPS", 2, int), # r1: lag order 0..2 (0 = id means only)
    FWD_PRED_IMPL=_env("CODEC_FWD_PRED_IMPL", "fused"),  # r1 implementation: fused (CUDA: few Triton launches, one host
                                                   # sync per side for R1) | ref (the reviewed be7d6fa code path; also the
                                                   # CPU path). Same frame format; the bytes are equal (check_codec_r1)
    FWD_PRED_CHECK=_env("CODEC_FWD_PRED_CHECK", False, bool),  # r1 debug: the sender decodes its own frame (assert) and
                                                   # ships a checksum of q; the receiver compares its decoded q against it
                                                   # (mismatches counted and printed). Costs one decode per pack
    # feat/comp-tables (default off): CODEC_FWD_PRED=r1t | tab keeps a STORED per-id mean table at each end of each
    # forward boundary (decayed int64 sums of the decoded coordinates + counts, updated from every training frame on
    # both ends in the same order) and predicts with it instead of R1's per-frame means blob: r1t = table + R1's lag
    # scan (TAPS), tab = table only (no fit, no scan). Lossless as R1. Section "feat/comp-tables" below
    FWD_TABLE_HFRAC=_env("CODEC_FWD_TABLE_HFRAC", 0.05, float),   # table horizon H(t) = clamp(HFRAC * t, HMIN, HMAX)
    FWD_TABLE_HMIN=_env("CODEC_FWD_TABLE_HMIN", 1.0, float),      # ticks; a frame of r rows decays the table by
    FWD_TABLE_HMAX=_env("CODEC_FWD_TABLE_HMAX", 50.0, float),     # a = round(2^16 (r / 512) / H(t)) / 2^16
    FWD_TABLE_C0=_env("CODEC_FWD_TABLE_C0", 2.0, float),          # prediction = sum / (count + C0) (shrinks rare ids)
    FWD_TABLE_CHECK=_env("CODEC_FWD_TABLE_CHECK", 8, int),        # every N-th table frame carries an 8-byte fingerprint
                                                   # of the sender's table, compared by the receiver (0 = never)
    FWD_TABLE_ONFAIL=_env("CODEC_FWD_TABLE_ONFAIL", "raise"),     # a failed agreement check (table fingerprint, frame
                                                   # counter, token ids): raise | count (keep going on the receiver's own
                                                   # table, count it, one warning line per phase) | resync (count, a line
                                                   # per episode, and both ends reset the boundary's predictor state: a
                                                   # request bit on the next gradient frame, a reset-marked forward frame;
                                                   # a failure after a reset and before the first passing fingerprint
                                                   # check of a non-empty table raises; _tab_resync_take)
    FWD_TABLE_VAL=_env("CODEC_FWD_TABLE_VAL", "off"),   # validation frames: off (unmarked mode-0 frames, no
                                                   # prediction) | frozen (table frames that predict from a state both
                                                   # ends hold and update nothing; _tab_val_encode)
    FWD_TABLE_VAL_ONFAIL=_env("CODEC_FWD_TABLE_VAL_ONFAIL", "raise"),  # frozen validation receiver: raise | zero
    FWD_TABLE_ACCOUNT=_env("CODEC_FWD_TABLE_ACCOUNT", "strict"),   # end of run: table / validation frame accounting
                                                   # that does not add up raises on every rank (strict) or only prints
    FWD_TABLE_RING=_env("CODEC_FWD_TABLE_RING", 4, int),   # table states kept per end (the current one + RING - 1
                                                   # before it): validation tags and the end-of-run comparison;
                                                   # codec_table_ring_check refuses VAL=frozen when the plan needs more
    # feat/comp-lift (default off): CODEC_FWD_PRED=r1tl | tabl (fixed basis: table frames coded with R = I) and r1tk |
    # tabk (frame basis: today's frame KLT kept, decodes bit-identical to r1t / tab) = r1t | tab + per-id integer
    # lifting of the table symbols (each coordinate predicted from the token's earlier coordinates with per-id weights
    # from an LDL of per-id second moments; mod 2^bits; rANS context = per-(id, coordinate) scale class). Section
    # "feat/comp-lift" below; notes/dir6_lift.md. The lifting knobs are read (and checked, and signed) only in phases
    # with a lifting mode.
    FWD_LIFT_REFRESH=_env_lenient("CODEC_FWD_LIFT_REFRESH", 8),   # new version after every N-th lifted table frame
    FWD_LIFT_PS=_env_lenient("CODEC_FWD_LIFT_PS", 32),            # shrinkage pseudo-samples towards the pooled moments
    FWD_LIFT_S2ROWS=_env("CODEC_FWD_LIFT_S2ROWS", "all"),         # all | quarter: S2 from rows r = m mod 4 of a lifted
                                                   # frame m (x4 weight), a quarter of the update's GPU time; per phase
                                                   # (PIPE_MBSW_FWD_LIFT_S2ROWS_<i>)
    FWD_LIFT_DECAY_EVERY=_env_lenient("CODEC_FWD_LIFT_DECAY_EVERY", 4),   # S2 decays once per this many lifted
                                                   # frames by min(65535, their summed a // HMULT)
    FWD_LIFT_HMULT=_env_lenient("CODEC_FWD_LIFT_HMULT", 1),   # S2's horizon in multiples of the table's
    FWD_LIFT_NMIN=_env_lenient("CODEC_FWD_LIFT_NMIN", 8),     # frame basis: ids with fewer samples in S2 (at the
                                                   # publish) use the pooled matrix (one LDL per frame for all of them);
                                                   # per phase (PIPE_MBSW_FWD_LIFT_NMIN_<i>)
    FWD_LIFT_FMIN=_env_lenient("CODEC_FWD_LIFT_FMIN", 0),     # frame basis: ids with fewer than FMIN tokens in THIS
                                                   # frame use the pooled matrix too (their own weights are not derived:
                                                   # the per-frame derivation is the layer's main GPU cost). 0 / 1: off.
                                                   # Both ends know the frame's ids, so the rule needs no side info;
                                                   # per phase (PIPE_MBSW_FWD_LIFT_FMIN_<i>)
    FWD_LIFT_CHECK=_env_lenient("CODEC_FWD_LIFT_CHECK", 0),   # debug, frame basis: every N-th table frame carries the
                                                   # sender's code hash; the receiver checks codes and decode against
                                                   # today's mode-0 dequantisation (one host read per checked frame)
    FWD_LIFT_TEST_RI=_env("CODEC_FWD_LIFT_TEST_RI", False, bool),  # tests only: r1t / tab table frames with R = I (the
                                                   # bit-exact reference of a fixed-basis lifted frame's decode)
    FWD_LATTICE=_env("CODEC_FWD_LATTICE", "none"), # feat/comp-e8 (twin feat/r2-quant @0ce68ad): none (scalar) | e8: groups
    BWD_LATTICE=_env("CODEC_BWD_LATTICE", "none"), # of 8 consecutive coordinates (after the KLT on the forward leg) go to
                                                   # the E8 lattice scaled to the scalar quantiser's MSE (a = 1.0782
                                                   # steps), subtractive dither uniform over its Voronoi cell (frame
                                                   # seed). Needs *_ROUND=dither and an 8-bit container. Same layout,
                                                   # `used` and coders: the codes ride in the container (_e8_quantise)
    # feat/comp-gpufuse (default off; read at every call, so each can be switched between messages; same wire bytes
    # format; section "projection-side fusion" below):
    ENC_FOLD=_env("CODEC_ENC_FOLD", False, bool),  # sender: z = x E - g_s (A E)[id] in one Triton pass over x; the
                                                   # [V, K] table A E is derived once from the seeded A and E. Values
                                                   # change at bf16-rounding level (one rounding instead of three)
    DEC_FUSE=_env("CODEC_DEC_FUSE", False, bool),  # receiver: x^ = z E^T + g A[id] in one Triton pass over x^; backward
                                                   # dz = the old GEMM (bit-identical), dg in fp32 in one pass
    REPLAY_ENC=_env("CODEC_REPLAY_ENC", False, bool),  # recompute replay: the encode output is never sent, so its
                                                   # forward is skipped (zeros) and only its backward runs; gradients
                                                   # bit-identical to the knob-off replay (refused where they would not be)
    REPLAY_ENC_CHECK=_env("CODEC_REPLAY_ENC_CHECK", False, bool),  # debug: every skipped replay encode also builds
                                                   # the full encode graph in its backward and counts gradient mismatches
    HDR_ONEREAD=_env("CODEC_HDR_ONEREAD", False, bool),  # unpack: a Huffman frame's header (length, seed, body flag
                                                   # and the flag-0 Huffman lane header) in one host read instead of 4
)
CODEC_ON = CODEC["CODEC"] != "identity"
assert CODEC["CODEC"] in ("identity", "lowrank"), CODEC["CODEC"]
assert CODEC["PROJ"] in ("fixed", "learned") and CODEC["ANCHOR"] in ("none", "fixed", "learned")
assert CODEC["ANCHOR_MAP"] in ("fixed", "learned") and CODEC["IDS"] in ("wire", "local")
assert CODEC["SCALE"] in ("channel", "row") and CODEC["CAP"] in ("strict", "warn")
assert CODEC["FWD_ROUND"] in ("rtn", "sr", "dither") and CODEC["BWD_ROUND"] in ("rtn", "sr", "dither")
assert CODEC["TSCALE"] in ("none", "fwd", "bwd", "both") and CODEC["ESCAPE"] >= 0
assert CODEC["HUFF_CLASS"] in ("", "bwd", "fwd", "both"), CODEC["HUFF_CLASS"]
if CODEC["FWD_LATTICE"] not in ("none", "e8") or CODEC["BWD_LATTICE"] not in ("none", "e8"):   # feat/comp-e8
    raise ValueError(f"CODEC_FWD_LATTICE / CODEC_BWD_LATTICE: none | e8 (got {CODEC['FWD_LATTICE']!r}, "
                     f"{CODEC['BWD_LATTICE']!r})")
if CODEC["FWD_PRED"] not in ("none", "r1", "r1t", "tab", "r1u", "r1tl", "tabl", "r1tk", "tabk"):   # feat/comp-r1 (+ feat/comp-tables: r1t, tab, r1u)
    raise ValueError(f"CODEC_FWD_PRED: none | r1 | r1t | tab | r1u | r1tl | tabl | r1tk | tabk (got {CODEC['FWD_PRED']!r})")
CODEC_VOCAB, CODEC_DIM, CODEC_T = 50304, mcfg["MODEL_DIM"], 1024   # pipeline file: its model_dim (integration)

def codec_refresh():
    """Derived flags (call again after editing CODEC, e.g. in tests). Ids ride in-band only when a receiver
    needs them (anchors); with ANCHOR=none no ids are sent."""
    global CODEC_ON, CODEC_IDS_ON_WIRE, CODEC_LOCAL_IDS, CODEC_FWD_PRED_ON
    CODEC_ON = CODEC["CODEC"] != "identity"
    if CODEC["FWD_PRED"] != "none" and not CODEC_ON:      # feat/comp-r1: a requested predictor is never dropped silently
        raise ValueError(f"CODEC_FWD_PRED={CODEC['FWD_PRED']} needs CODEC=lowrank (CODEC={CODEC['CODEC']} sends raw "
                         f"activations: there is nothing to predict)")
    CODEC_IDS_ON_WIRE = CODEC_ON and CODEC["ANCHOR"] != "none" and CODEC["IDS"] == "wire"
    CODEC_LOCAL_IDS = CODEC_ON and CODEC["ANCHOR"] != "none" and CODEC["IDS"] == "local"
    # feat/comp-r1 (leg requirements: codec_check_pipe_knobs); feat/comp-tables: r1t / tab are R1 variants (same leg
    # requirements, the same id hand-off and marker), _tab_mode() tells them apart
    CODEC_FWD_PRED_ON = CODEC_ON and CODEC["FWD_PRED"] in ("r1", "r1t", "tab", "r1u", "r1tl", "tabl", "r1tk", "tabk")
codec_refresh()
# assembly: the token-id hand-off to pack / unpack that R1 frames need (GPTStage.forward -> _r1_ids): a RUN constant,
# on when R1 is on at start-up or in any pre-warmed phase (codec_prewarm_phases), so switching CODEC_FWD_PRED between
# messages neither changes a compiled stage's guards nor leaves a receiver without the ids an R1-marked frame needs
CODEC_R1_PLUMB = CODEC_FWD_PRED_ON
# MSE-optimal clipping half-range (x RMS) of a 2^b-level midrise uniform quantizer for a Gaussian (Max 1960;
# recomputed numerically 2026-11-23)
_GAUSS_CLIP = {1: 1.595, 2: 1.990, 3: 2.345, 4: 2.680, 5: 3.010, 6: 3.330, 7: 3.640, 8: 3.940}

def _tscale(backward: bool) -> bool:
    return CODEC["TSCALE"] in ("both", "bwd" if backward else "fwd")

# ---- fractional *_BITS (twin feat/comp2 @d00a920, commit 4f273e7): _bits_entries / _width / _leg / _bits_mult copied
# from the twin. A per-boundary CODEC_FWD_BITS list (7 entries) is supported: the FROZEN wire frame does not pass the
# boundary index, but a process serves exactly one stage s (_CODEC_STAGE, set in main from the rank), so pack / unpack
# derive it (_codec_bnd): forward out = boundary s, forward in = s-1. The step travels in the frame header, so only the
# sender needs the entry; container width W = ceil(max entry) on every boundary, as in the twin. A CODEC_BWD_BITS list
# stays refused at start-up (codec_check_pipe_knobs).
# The optional forward KLT uses the twin's 8-bit container and stores its FP32 rotation in each frame.
def _bits_entries(backward: bool):
    """CODEC_{FWD,BWD}_BITS -> None (bf16), or a list of entries: one (every boundary) or NUM_STAGES-1 (boundary
    b between stage b and b+1). Entries are integers or fractions in [1, 8]."""
    b = CODEC["BWD_BITS" if backward else "FWD_BITS"]
    if str(b).lower() in ("none", "bf16", "16", "0"):
        return None
    xs = [float(v) for v in str(b).split(",")]
    assert len(xs) in (1, NUM_STAGES - 1), \
        f"CODEC_{'BWD' if backward else 'FWD'}_BITS={b!r}: one value or exactly {NUM_STAGES - 1} (one per boundary)"
    assert all(1 <= x <= 8 for x in xs), f"CODEC_{'BWD' if backward else 'FWD'}_BITS={b!r}: entries must be in [1, 8]"
    return xs

def _klt(backward: bool) -> bool:
    """CODEC_FWD_KLT applies: forward leg, quantised (VAL_EXTRA=nq sets FWD_BITS=none -> bf16, no KLT)."""
    return CODEC["FWD_KLT"] and not backward and _bits_entries(False) is not None

def _width(backward: bool, xs) -> int:
    """Container width W: ceil(max entry); 8 on a KLT leg (the leading principal components need the headroom)."""
    return 8 if _klt(backward) else math.ceil(max(xs))

def _lattice(backward: bool) -> bool:
    """feat/comp-e8: CODEC_{FWD,BWD}_LATTICE=e8 applies to this leg (it is quantised: numeric *_BITS). Then it must
    use the dither, an 8-bit container, no ESCAPE and no *_LEVELS (asserted; also at import). A coordinate count that
    is not a multiple of 8 is served: the trailing k mod 8 coordinates take the scalar dither (_e8_quantise)."""
    if CODEC["BWD_LATTICE" if backward else "FWD_LATTICE"] != "e8":
        return False
    xs = _bits_entries(backward)
    if xs is None:
        return False
    if not (CODEC["BWD_ROUND" if backward else "FWD_ROUND"] == "dither" and _width(backward, xs) == 8
            and CODEC["ESCAPE"] == 0 and not CODEC["BWD_LEVELS" if backward else "FWD_LEVELS"]):   # also under -O
        raise ValueError("CODEC_*_LATTICE=e8 needs *_ROUND=dither, an 8-bit container (*_BITS 8, or CODEC_FWD_KLT), "
                         "CODEC_ESCAPE=0 and *_LEVELS=0")
    return True

def _leg(backward: bool, bnd: int = None):
    """(bits or None, rounding, clip) of one leg. bits = the container width W = ceil(max entry), the same for every
    boundary (the boundary-dependent part is _bits_mult)."""
    xs = _bits_entries(backward)
    bits = None if xs is None else _width(backward, xs)
    return bits, CODEC["BWD_ROUND" if backward else "FWD_ROUND"], CODEC["BWD_CLIP" if backward else "FWD_CLIP"]

def _bits_mult(backward: bool, bnd: int = None) -> float:
    """Step multiplier m_b = 2^(W - x_b) >= 1 of boundary bnd: x_b-bit step stored in a W-bit container.
    1.0 for integer entries equal to W (then the step is bit-identical to the plain W-bit quantiser)."""
    xs = _bits_entries(backward)
    if xs is None:
        return 1.0
    if len(xs) == 1:
        x = xs[0]
    else:
        assert bnd is not None and 0 <= bnd < len(xs), \
            f"per-boundary CODEC_{'BWD' if backward else 'FWD'}_BITS needs the boundary index (got bnd={bnd})"
        x = xs[bnd]
    return 2.0 ** (_width(backward, xs) - x)

_CODEC_STAGE = [None]   # this process's stage index (= rank), set once in main before the first message

def _codec_bnd(backward: bool, send: bool):
    """Boundary of a message handled on this rank: forward send s, forward recv s-1, gradient send s-1, gradient
    recv s. None (stage holder unused) unless this leg has a per-boundary *_BITS list."""
    xs = _bits_entries(backward)
    if xs is None or len(xs) == 1:
        return None
    s = _CODEC_STAGE[0]
    assert s is not None, (f"per-boundary CODEC_{'BWD' if backward else 'FWD'}_BITS needs this process's stage index: "
                           f"set _CODEC_STAGE[0] before pack / unpack")
    bnd = s - int(send == backward)
    assert 0 <= bnd < len(xs), f"stage {s} has no {'outgoing' if send != backward else 'incoming'} boundary (bnd={bnd})"
    return bnd

def _r1_check_knobs():
    """feat/comp-r1: start-up refusal of CODEC_FWD_PRED=r1 settings it does not implement (they would otherwise decode
    wrongly or be ignored). R1 is a transform between the forward quantiser's codes and its entropy coder. Explicit
    raises (ValueError), not asserts: they hold under python -O."""
    if not CODEC_FWD_PRED_ON:
        return

    def need(ok, msg):
        if not ok:
            raise ValueError(msg)
    xs = _bits_entries(False)
    need(xs is not None and CODEC["FWD_ROUND"] == "dither" and CODEC["FWD_LEVELS"] == 0,
         "CODEC_FWD_PRED=r1 predicts the dithered *_BITS codes of the forward leg: numeric CODEC_FWD_BITS, "
         "CODEC_FWD_ROUND=dither, CODEC_FWD_LEVELS=0")
    need(CODEC["HUFF"] > 0 and CODEC["ESCAPE"] == 0 and CODEC["TSCALE"] in ("none", "bwd"),
         "CODEC_FWD_PRED=r1 sits before the forward entropy coder: CODEC_HUFF > 0, CODEC_ESCAPE=0, no forward TSCALE")
    need(CODEC["SCALE"] == "channel", "CODEC_FWD_PRED=r1 is implemented for CODEC_SCALE=channel only")
    need(0 <= CODEC["FWD_PRED_TAPS"] <= 2, "CODEC_FWD_PRED_TAPS must be 0, 1 or 2 (int32 bounds: _r1_frame_encode)")
    need(1 <= CODEC["FWD_PRED_MIN"] <= 255, "CODEC_FWD_PRED_MIN must be in 1..255 (one header byte)")
    need(CODEC["FWD_PRED_IMPL"] in ("fused", "ref"), "CODEC_FWD_PRED_IMPL must be fused or ref")
    need(CODEC["FWD_PRED_TAPS"] * CODEC["K"] <= 64,
         "CODEC_FWD_PRED_TAPS x CODEC_K must be <= 64 (the predictor's sums stay below 2^31: _r1_frame_encode)")
    # Not implemented in combination (it would silently mis-predict): fail loudly. The E8 lattice quantiser on the
    # forward leg (CODEC_FWD_LATTICE) carries a coset bit in coordinate 7 of every group of 8 codes and reconstructs
    # lattice points, not q + 1/2 - u, so this predictor's arithmetic does not describe its codes. (E8 on the gradient
    # leg is independent of R1, which codes the forward leg only.)
    for v in (CODEC.get("FWD_LATTICE"),):   # (assembly: the installed phase's knob, not the launch environment)
        need(v in (None, "", "none"),
             "CODEC_FWD_PRED=r1 with CODEC_FWD_LATTICE=e8 is not implemented (lattice codes need a lattice-domain predictor)")
    # (assembly: R1 with a forward rANS body is supported: the rANS body codes R1's residual symbols, flag 3 | R1 mark)
    # R1 frames are coded one by one (_encode_frame). With sub-frames the knob-off path may take the batched sub-frame
    # coder, whose KLT is computed differently: R1 would then change the quantiser. Only the looped path is allowed.
    need(not (CODEC["FRAME_ROWS"] and CODEC["BATCH_FRAMES"]),
         "CODEC_FWD_PRED=r1 with CODEC_FRAME_ROWS needs CODEC_BATCH_FRAMES=0 (else R1 would change the sub-frames' KLT)")
    if CODEC["FWD_PRED"] in ("r1t", "tab", "r1u", "r1tl", "tabl", "r1tk", "tabk"):     # feat/comp-tables
        h = (CODEC["FWD_TABLE_HFRAC"], CODEC["FWD_TABLE_HMIN"], CODEC["FWD_TABLE_HMAX"], CODEC["FWD_TABLE_C0"])
        need(all(math.isfinite(v) and v > 0 for v in h) and h[1] <= h[2],
             f"CODEC_FWD_TABLE_HFRAC / HMIN / HMAX / C0 must be finite and > 0 with HMIN <= HMAX (got {h})")
        need(CODEC["FWD_TABLE_CHECK"] >= 0, "CODEC_FWD_TABLE_CHECK must be >= 0 (0 = no table fingerprints)")
        need(CODEC["FWD_TABLE_ONFAIL"] in ("raise", "count", "resync"), "CODEC_FWD_TABLE_ONFAIL: raise | count | resync")
        need(CODEC["FWD_TABLE_VAL"] in ("off", "frozen"), "CODEC_FWD_TABLE_VAL: off | frozen")
        need(CODEC["FWD_TABLE_VAL_ONFAIL"] in ("raise", "zero"), "CODEC_FWD_TABLE_VAL_ONFAIL: raise | zero")
        need(2 <= CODEC["FWD_TABLE_RING"] <= 64, "CODEC_FWD_TABLE_RING must be in 2..64")
        need(CODEC["FWD_TABLE_ACCOUNT"] in ("strict", "warn"), "CODEC_FWD_TABLE_ACCOUNT: strict | warn")
        if CODEC["FWD_PRED"] in ("r1tl", "tabl", "r1tk", "tabk"):     # feat/comp-lift (its knobs: only these modes)
            ints = {k: CODEC[k] for k in ("FWD_LIFT_REFRESH", "FWD_LIFT_PS", "FWD_LIFT_DECAY_EVERY", "FWD_LIFT_HMULT",
                                          "FWD_LIFT_NMIN", "FWD_LIFT_FMIN", "FWD_LIFT_CHECK")}
            need(all(isinstance(v, int) and not isinstance(v, bool) for v in ints.values()),
                 f"CODEC_FWD_LIFT_*: integers (got {ints})")
            need(CODEC["FWD_LIFT_S2ROWS"] in ("all", "quarter") and CODEC["FWD_LIFT_DECAY_EVERY"] >= 1 and
                 CODEC["FWD_LIFT_HMULT"] >= 1 and CODEC["FWD_LIFT_NMIN"] >= 0 and CODEC["FWD_LIFT_CHECK"] >= 0
                 and CODEC["FWD_LIFT_FMIN"] >= 0,
                 "CODEC_FWD_LIFT_S2ROWS: all | quarter; CODEC_FWD_LIFT_DECAY_EVERY >= 1; CODEC_FWD_LIFT_HMULT >= 1; "
                 "CODEC_FWD_LIFT_NMIN >= 0; CODEC_FWD_LIFT_FMIN >= 0; CODEC_FWD_LIFT_CHECK >= 0")
            need(CODEC["FWD_LIFT_REFRESH"] >= 1 and 1 <= CODEC["FWD_LIFT_PS"] <= 65536,
                 "CODEC_FWD_LIFT_REFRESH must be >= 1 and CODEC_FWD_LIFT_PS an integer in [1, 65536]")
            need(CODEC["K"] == 32, f"CODEC_FWD_PRED={CODEC['FWD_PRED']}: the lifting kernels are built for K = 32")
            need(CODEC["FWD_TABLE_ONFAIL"] in ("raise", "resync"),
                 f"CODEC_FWD_PRED={CODEC['FWD_PRED']}: CODEC_FWD_TABLE_ONFAIL=count cannot keep decoding when the "
                 f"scale classes disagree (the rANS body is then refused): raise or resync")
            need(CODEC["FWD_TABLE_VAL"] != "frozen" or CODEC["FWD_LIFT_REFRESH"] >= 4,
                 f"CODEC_FWD_PRED={CODEC['FWD_PRED']} with CODEC_FWD_TABLE_VAL=frozen: CODEC_FWD_LIFT_REFRESH >= 4 (the "
                 f"two kept versions must cover a validation tag up to three training frames back)")
        need(CODEC["FWD_TABLE_ONFAIL"] != "resync" or 1 <= CODEC["FWD_TABLE_CHECK"] <= 64,
             "CODEC_FWD_TABLE_ONFAIL=resync needs CODEC_FWD_TABLE_CHECK in 1..64: probation after a reset ends only at "
             "the first passing fingerprint check of a non-empty table (table frame CHECK of the new epoch)")
        need(CODEC["FWD_TABLE_ONFAIL"] != "resync" or (CODEC["HUFF"] > 0 and not CODEC["BWD_LEVELS"]
                                                        and _bits_entries(True) is not None),   # (= _huff(True) with
             # numeric bits; spelled out because this check also runs at import, before _huff is defined: the resync
             # canary 256411 died there with a NameError)
             "CODEC_FWD_TABLE_ONFAIL=resync carries its request in the gradient frame's flag byte: the gradient leg "
             "needs CODEC_HUFF > 0 and numeric CODEC_BWD_BITS")
        need(CODEC["FWD_PRED_IMPL"] == "fused", "CODEC_FWD_PRED=r1t / tab: CODEC_FWD_PRED_IMPL=fused only (CUDA)")
        k = CODEC["K"]          # what the table kernels can run (review B B4): tl.arange needs a power of two, the
        # fp32 rotation dots a dimension >= 16, r1t's int8 lag dots (taps >= 1) an inner dimension >= 32
        need(k & (k - 1) == 0 and 16 <= k <= 64,
             f"CODEC_FWD_PRED={CODEC['FWD_PRED']} needs CODEC_K a power of two in 16..64 (got {k})")
        need(not (CODEC["FWD_PRED"] in ("r1t", "r1u") and CODEC["FWD_PRED_TAPS"] > 0 and k < 32),
             f"CODEC_FWD_PRED={CODEC['FWD_PRED']} with CODEC_FWD_PRED_TAPS > 0 needs CODEC_K >= 32 (the int8 lag "
             f"dots; got {k})")
        # a receiver's recompute replay must not decode a table frame again (it would need the table as it was):
        # with recompute, the replay must reuse the first decode (FAST_REPLAY_INPUT=1)
        need(not (_env("PIPE_RECOMPUTE", False, bool) and not _env("FAST_REPLAY_INPUT", False, bool)),
             "CODEC_FWD_PRED=r1t / tab with PIPE_RECOMPUTE=1 needs FAST_REPLAY_INPUT=1 (a replayed decode of a table "
             "frame would need the table as it was at the first decode)")

# feat/comp-gpufuse: which codec configs the projection-side knobs support (refusal reasons)
def _gf_supported(replay: bool = False) -> str:
    """'' if the projection-side knobs can run on this codec config, else the reason. replay: CODEC_REPLAY_ENC, which
    also runs without an anchor when CODEC_ENC_FOLD is off (it launches no Triton kernel then)."""
    replay_only = replay and not CODEC["ENC_FOLD"]
    if not CODEC_ON or CODEC["CODEC"] != "lowrank":
        return "needs CODEC=lowrank"
    if CODEC["PROJ"] != "fixed" or CODEC["AE"] or CODEC["NGRAM"]:
        return "needs CODEC_PROJ=fixed, CODEC_AE=0, CODEC_NGRAM=0"
    if CODEC["ANCHOR"] != "fixed" and not (replay_only and CODEC["ANCHOR"] == "none"):
        return "needs CODEC_ANCHOR=fixed" + (" (or none)" if replay_only else "")
    return ""


_GF_BLK = dict(enc=(128, 64, 4), dec=(64, 0, 4), dg=(32, 0, 4))   # (BM, BD|BN, warps); BN 0: _gf_bn(d)


def _gf_dims(kind: str) -> str:
    """'' if the fused kernel `kind` (enc: the fold, dec: the decode and its dg pass) supports this K and model dim,
    else the reason. Triton needs power-of-two ranges and dot dimensions >= 16; the column blocks must divide d."""
    K, D = CODEC["K"], CODEC_DIM
    if K < 16 or K > 128 or K & (K - 1):
        return f"CODEC_K={K}: the fused kernels need a power of two in [16, 128]"
    if kind == "enc" and D % _GF_BLK["enc"][1]:
        return f"model dim {D} is not a multiple of {_GF_BLK['enc'][1]}"
    if kind == "dec" and not _gf_bn(D):
        return f"model dim {D} is not a multiple of 64"
    return ""


def _gf_bn(D: int) -> int:
    """Column block of the decode kernels: the largest of 256 / 128 / 64 dividing d (0: none)."""
    return next((b for b in (256, 128, 64) if D % b == 0), 0)


def _gf_check_knobs():
    for k, replay, kinds in (("ENC_FOLD", False, ("enc",)), ("DEC_FUSE", False, ("dec",)),
                             ("REPLAY_ENC", True, ("enc",) if CODEC["ENC_FOLD"] else ())):
        if CODEC[k]:
            why = _gf_supported(replay) or next((r for r in map(_gf_dims, kinds) if r), "")
            if why:           # an explicit raise: the refusal must survive python -O
                raise ValueError(f"CODEC_{k}=1 refused: {why}")


def codec_check_pipe_knobs():
    """Start-up refusal of twin codec settings the pipeline does not implement (they would otherwise be ignored)."""
    _bits_entries(False)     # forward: one value or one per boundary (asserted there)
    xs = _bits_entries(True)
    assert xs is None or len(xs) == 1, \
        (f"CODEC_BWD_BITS={CODEC['BWD_BITS']!r}: per-boundary lists are "
         f"twin-only (the frozen wire frame does not pass the boundary index); give one value")
    if CODEC["FWD_KLT"]:
        assert (_bits_entries(False) is not None and CODEC["SCALE"] == "channel" and CODEC["ESCAPE"] == 0
                and CODEC["FWD_LEVELS"] == 0), (
            "CODEC_FWD_KLT needs numeric forward bits, channel scales, no escape tokens and no tokmax override"
        )
    _lattice(False), _lattice(True)     # feat/comp-e8: an E8 leg's requirements, refused here rather than mid-run
    for bw in (False, True):            # and the knob on a bf16 leg, where it would do nothing
        if CODEC["BWD_LATTICE" if bw else "FWD_LATTICE"] == "e8" and _bits_entries(bw) is None:
            raise ValueError(f"CODEC_{'BWD' if bw else 'FWD'}_LATTICE=e8 on a bf16 leg (CODEC_{'BWD' if bw else 'FWD'}"
                             f"_BITS=none) would do nothing")
    # feat/comp-lanes64: every frame is fr whole rows of CODEC_T tokens and the Huffman layer codes whole lanes of g
    # tokens (the coders refuse or crash on n % g != 0), so g must divide the row: refused here, not mid-run
    for k in ("HUFF", "HUFF_FWD", "HUFF_BWD"):
        assert CODEC[k] >= 0 and (CODEC[k] == 0 or CODEC_T % CODEC[k] == 0), \
            f"CODEC_{k}={CODEC[k]}: lanes of g tokens must divide the {CODEC_T}-token row (e.g. 4, 8, 16, 32, 64)"
        # lanes of g <= 64 tokens have lane fields of <= 15 bits, which the start-up self-test exercises; longer lanes
        # reach 16-19 bits (untested) and buy ~0.02 B/token more for ~8 ms/tick: refused
        assert CODEC[k] <= 64, f"CODEC_{k}={CODEC[k]}: lanes of more than 64 tokens are refused (lane fields past 15 bits)"
    assert CODEC["HUFF"] > 0 or not (CODEC["HUFF_FWD"] or CODEC["HUFF_BWD"]), \
        "CODEC_HUFF_FWD / CODEC_HUFF_BWD only set a leg's lane size: switch the Huffman layer on with CODEC_HUFF > 0"
    _r1_check_knobs()
    _gf_check_knobs()        # feat/comp-gpufuse
codec_check_pipe_knobs()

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
    if _klt(backward):
        L["scales"], L["klt"] = 2, 4 * K * K
    if _huff(backward):   # variable-length frame: this is its capacity; the billed size is the measured `used`
        assert bits is not None and CODEC["ESCAPE"] == 0, "CODEC_HUFF codes the *_BITS quantiser (no ESCAPE)"
        L["huff"] = 8      # frame length (4) + body flag (1) + slack; the coded body never exceeds the plain one
        # (feat/comp-r1 added one capacity byte for its mode byte; assembly: a mode-1 R1 frame is marked and must fit
        # the knob-off capacity, else it falls back to the unmarked frame, so the layout and the payload shape do not
        # depend on CODEC_FWD_PRED and R1 can be switched between messages)
    L["total"] = sum(L.values())
    return L

def _huff(backward: bool) -> bool:
    return CODEC["HUFF"] > 0 and not _levels(backward) and _leg(backward)[0] is not None

def _huff_g(backward: bool) -> int:
    """Lane size g of this leg's Huffman layer (feat/comp-lanes64): CODEC_HUFF_BWD / CODEC_HUFF_FWD if set, else
    CODEC_HUFF. Sender and receiver of a leg read the same knob."""
    return CODEC["HUFF_BWD" if backward else "HUFF_FWD"] or CODEC["HUFF"]

def _huff_class(backward: bool) -> bool:
    """CODEC_HUFF_CLASS covers this leg (the class-conditional body may be used)."""
    if CODEC["HUFF_CLASS"] not in ("both", "bwd" if backward else "fwd"):
        return False
    assert _huff(backward) and CODEC["ESCAPE"] == 0, (
        f"CODEC_HUFF_CLASS={CODEC['HUFF_CLASS']!r} needs CODEC_HUFF > 0, the *_BITS quantiser (not *_LEVELS) on the "
        f"{'gradient' if backward else 'forward'} leg and CODEC_ESCAPE=0")
    assert _leg(backward)[0] >= 3, "CODEC_HUFF_CLASS needs a container of >= 3 bits"
    return True

def codec_message_bytes(rows: int, backward: bool) -> int:
    """Capacity of one message, excluding the frozen eight-byte count; Huffman bills actual packed bytes."""
    if not CODEC_ON:
        return rows * CODEC_T * CODEC_DIM * 2
    fr = _frame_rows(rows) if CODEC["FRAME_ROWS"] else rows
    return rows // fr * codec_layout(fr, backward)["total"]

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
    if CODEC["ENC_FOLD"] or (CODEC["REPLAY_ENC"] and _CODEC_REPLAY.get()):     # feat/comp-gpufuse
        z = _gf_encode(x, tokens, c)
        if CODEC_IDS_ON_WIRE:
            z = torch.cat([z, tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)], dim=-1)
        return z
    return _encode_ref(x, tokens, c)

def _encode_ref(x: Tensor, tokens: Tensor, c: StageCodec) -> Tensor:
    """The encode of 58841a4 (every feat/comp-gpufuse knob off)."""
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
    x = _lift_drop_hook(x)      # feat/comp-lift-soft: a dropped message sends back a zero gradient
    K = CODEC["K"]
    if CODEC_IDS_ON_WIRE:
        tokens = x[..., K].detach().contiguous().view(torch.uint16).int().clamp_(max=CODEC_VOCAB - 1)
        x = x[..., :K].contiguous()
    if CODEC["DEC_FUSE"]:                                                      # feat/comp-gpufuse
        if tokens is None:
            raise RuntimeError("anchor needs token ids (CODEC_IDS=wire, or pass tokens with CODEC_IDS=local)")
        return _gf_decode(x, tokens, c), tokens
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

# ---- feat/comp-gpufuse: projection-side fusion. Each knob is read at every call (CODEC dict), so it can change
# between messages; none changes the wire format. Supported only for the fixed seeded projection and fixed anchor
# (CODEC_PROJ=fixed, CODEC_ANCHOR=fixed, NGRAM=0, AE=0); REPLAY_ENC also with CODEC_ANCHOR=none. Anything else is
# refused at start-up and at the call.
#   ENC_FOLD  z = x E - g_s (A E)[id]. E = bf16(U) as today; AU = A E is a [V, K] fp32 table computed once per device
#             in float64 from the seeded A and U (no parameter, no buffer in any state dict: _CC, like U and A).
#             One Triton pass over x (fp32 accumulation, one bf16 rounding); today rounds g A, x - a and z separately.
#             Backward: dx = dz E^T, the very GEMM of today's autograd (bit-identical); dg = -sum dz . AU[id] in fp32
#             (analytically equal to today's -sum (dz E^T) . A[id], which today is a bf16 sum).
#   DEC_FUSE  x^ = z E^T + g A[id], one Triton pass over x^ (one rounding instead of three). Backward: dz = dx^ E, the
#             GEMM of today's autograd (bit-identical); dg = sum dx^ . A[id] in fp32, one Triton pass (today: bf16).
#   REPLAY_ENC  inside codec_replay_scope() (the schedule's recompute replay) the encode returns zeros of the right
#             shape (its value only reaches the replay's wire pack, whose payload is never sent) and its backward
#             computes exactly what today's autograd computes from dz (ENC_FOLD off: the same kernels in the same
#             order; ENC_FOLD on: the fold's backward). The dither counter is untouched (pack still runs).
_CODEC_REPLAY = ContextVar("codec_replay", default=False)
_GF = {}                     # lazily built Triton kernels
_GF_STATS = collections.Counter()


_GF_PATH_KNOBS = ("ENC_FOLD", "DEC_FUSE")   # the knobs that select the numeric path of encode / decode


def codec_path_flags() -> dict:
    """The projection-path knobs as they are now (saved per slot at its first forward)."""
    return {k: CODEC[k] for k in _GF_PATH_KNOBS}


@contextmanager
def codec_path_scope(flags):
    """Run a slot's replay (and so build its backward graph) on the projection path of its first forward: a
    per-phase override switched while the slot was in flight takes effect only for new forwards."""
    if not flags:
        yield
        return
    old = {k: CODEC[k] for k in flags}
    CODEC.update(flags)
    try:
        yield
    finally:
        CODEC.update(old)


@contextmanager
def codec_replay_scope():
    """The schedule's recompute replay (_recompute_forward): the forward is re-run only to rebuild its graph."""
    token = _CODEC_REPLAY.set(True)
    try:
        yield
    finally:
        _CODEC_REPLAY.reset(token)


def _gf_aligned(t: Tensor) -> Tensor:
    """Contiguous with a 16-byte aligned start: the kernels keep Triton's alignment specialisation, so a view at an odd
    offset is copied rather than compiling a second binary."""
    if t.is_contiguous() and t.data_ptr() % 16 == 0:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _gf_kernels():
    if _GF:
        return _GF
    import triton
    import triton.language as tl

    def jit(fn):        # no value specialisation on the token count: one binary for every message size
        return triton.jit(do_not_specialize=["n"])(fn)

    @jit
    def gf_enc(x, u, au, tok, gb, out, n, V: tl.constexpr, D: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
               BD: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        rm = rows < n
        r64 = rows.to(tl.int64)
        ks = tl.arange(0, K)
        acc = tl.zeros((BM, K), dtype=tl.float32)
        for d0 in range(0, D, BD):
            ds = d0 + tl.arange(0, BD)
            xt = tl.load(x + r64[:, None] * D + ds[None, :], mask=rm[:, None], other=0.0)
            ut = tl.load(u + ds[:, None] * K + ks[None, :])
            acc = tl.dot(xt, ut, acc)
        t = tl.load(tok + rows, mask=rm, other=0).to(tl.int64)
        vm = rm & (t >= 0) & (t < V)        # an id outside the table poisons its row with NaN (today: a device assert)
        a = tl.load(au + t[:, None] * K + ks[None, :], mask=vm[:, None], other=float("nan"))
        g = tl.load(gb).to(tl.float32)
        tl.store(out + r64[:, None] * K + ks[None, :], (acc - g * a).to(tl.bfloat16), mask=rm[:, None])

    @jit
    def gf_dec(z, u, a, tok, gb, out, n, V: tl.constexpr, D: tl.constexpr, K: tl.constexpr, BM: tl.constexpr,
               BN: tl.constexpr):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        rm = rows < n
        r64 = rows.to(tl.int64)
        ks = tl.arange(0, K)
        zt = tl.load(z + r64[:, None] * K + ks[None, :], mask=rm[:, None], other=0.0)
        ut = tl.load(u + cols[None, :] * K + ks[:, None])                  # [K, BN]: U[n, k]
        acc = tl.dot(zt, ut)
        t = tl.load(tok + rows, mask=rm, other=0).to(tl.int64)
        vm = rm & (t >= 0) & (t < V)        # an id outside the table poisons its row with NaN (today: a device assert)
        at = tl.load(a + t[:, None] * D + cols[None, :], mask=vm[:, None], other=float("nan")).to(tl.float32)
        g = tl.load(gb).to(tl.float32)
        tl.store(out + r64[:, None] * D + cols[None, :], (acc + g * at).to(tl.bfloat16), mask=rm[:, None])

    @jit
    def gf_dg(dx, a, tok, part, n, V: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BM + tl.arange(0, BM)
        rm = rows < n
        r64 = rows.to(tl.int64)
        t = tl.load(tok + rows, mask=rm, other=0).to(tl.int64)
        vm = rm & (t >= 0) & (t < V)
        bad = rm & ~vm                      # an id outside the table: NaN in dg (rows past n contribute 0)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for c0 in range(0, D, BN):
            cols = c0 + tl.arange(0, BN)
            d = tl.load(dx + r64[:, None] * D + cols[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
            av = tl.load(a + t[:, None] * D + cols[None, :], mask=vm[:, None], other=0.0).to(tl.float32)
            av = tl.where(bad[:, None], float("nan"), av)
            acc += d * av
        tl.store(part + pid, tl.sum(tl.sum(acc, axis=1), axis=0))

    _GF.update(enc=gf_enc, dec=gf_dec, dg=gf_dg)
    return _GF




def _gf_devkey(dev):
    """(type, index) of a device: torch.device('cuda') and cuda:<current> share one cached table."""
    dev = torch.device(dev)
    return dev.type, (torch.cuda.current_device() if dev.type == "cuda" and dev.index is None else dev.index)


def _gf_au(dev) -> Tensor:
    """(A E) [V, K] fp32 for E = bf16(U): float64 product of the seeded tables, rounded once (50304 x 32 = 1,609,728
    values, 6.4 MB per device). Derived state only: rebuilt from the seed on every rank, never saved."""
    key = ("AU",) + _gf_devkey(dev)
    if key not in _CC:
        # in vocabulary blocks of 4096 rows: the float64 copy of all of A would be a 309 MB temporary (the pre-warm
        # window is tight at 256 rows); each row's product is independent, so the table is the same
        Ub64 = _CC["U"].to(torch.bfloat16).to(dev).double()
        A = _CC["A"].to(dev)
        _CC[key] = torch.cat([(A[i:i + 4096].double() @ Ub64).float() for i in range(0, A.shape[0], 4096)]).contiguous()
    return _CC[key]


def _gf_tok(tokens: Tensor) -> Tensor:
    return _gf_aligned(tokens.reshape(-1).to(torch.int32))


def _gf_enc_launch(x: Tensor, tokens: Tensor, gain: Tensor) -> Tensor:
    K, D = CODEC["K"], x.shape[-1]
    why = _gf_dims("enc")
    if why:                   # explicit raise (a phase may change the config after start-up; asserts can be off)
        raise RuntimeError(f"CODEC_ENC_FOLD refused: {why}")
    if not (x.is_cuda and x.dtype == torch.bfloat16 and D == CODEC_DIM):     # explicit: survives python -O
        raise RuntimeError(f"CODEC_ENC_FOLD needs a bf16 CUDA input of width {CODEC_DIM}: {x.device} {x.dtype} {D}")
    k = _gf_kernels()
    xf = _gf_aligned(x.reshape(-1, D))
    n = xf.shape[0]
    out = torch.empty(n, K, dtype=torch.bfloat16, device=x.device)
    BM, BD, w = _GF_BLK["enc"]
    k["enc"][(triton_cdiv(n, BM),)](xf, _gf_ub(x.device), _gf_au(x.device), _gf_tok(tokens), gain.to(torch.bfloat16),
                                    out, n, V=CODEC_VOCAB, D=D, K=K, BM=BM, BD=BD, num_warps=w)
    return out.view(*x.shape[:-1], K)


def _gf_ub(dev) -> Tensor:
    key = ("Ub",) + _gf_devkey(dev)
    if key not in _CC:
        _CC[key] = _CC["U"].to(dev).to(torch.bfloat16).contiguous()      # [d, K], the values of U.type_as(bf16)
    return _CC[key]


def triton_cdiv(a: int, b: int) -> int:
    return -(-a // b)


class _GFEncode(torch.autograd.Function):
    """mode 'fold': z = x E - g AU[id]; 'fold_skip' / 'ref_skip': zeros (replay), with the backward of the fold / of
    today's _encode_ref."""

    @staticmethod
    def forward(ctx, x, gain, tokens, mode):
        K = CODEC["K"]
        if mode == "fold":
            z = _gf_enc_launch(x, tokens, gain)
            _GF_STATS["enc_fold"] += 1
        else:
            z = torch.zeros(*x.shape[:-1], K, dtype=torch.bfloat16, device=x.device)
            _GF_STATS["enc_skip"] += 1
        ctx.mode, ctx.xshape, ctx.xdtype = mode, x.shape, x.dtype
        ctx.check = mode != "fold" and CODEC["REPLAY_ENC_CHECK"]
        # The backward reads the ids again (today's backward reads only the saved gathered anchor). save_for_backward
        # makes autograd refuse an in-place write to these ids between this forward and its backward (version check).
        ctx.save_for_backward(tokens, gain, x if ctx.check else None)
        return z

    @staticmethod
    def backward(ctx, dz):
        tokens, gain, x = ctx.saved_tensors
        dx, dg = _gf_encode_backward(dz, tokens, gain, ctx.mode, ctx.xshape, ctx.xdtype)
        if ctx.check:
            _gf_replay_check(dz, x, tokens, gain, ctx.mode, dx, dg)
        return dx, dg, None, None


def _gf_encode_backward(dz, tokens, gain, mode, xshape, xdtype):
    K, D = CODEC["K"], xshape[-1]
    E = _CC["U"].to(dz.device).to(xdtype)                                    # today's E.type_as(x)
    gz = dz.to(xdtype)                                                       # today's backward of z.to(bfloat16)
    dx = gz.reshape(-1, K).mm(E.t()).view(xshape)                            # today's mm backward (mat1)
    if gain is None:
        return dx, None
    if mode == "ref_skip":      # today's autograd: sub -> neg, mul -> grad * emb, sum_to(()), select, to(fp32)
        emb = F.embedding(tokens, _CC["A"].to(dz.device)).type_as(dx)
        g0 = (dx.neg() * emb).sum(list(range(dx.dim())), keepdim=True).view(())
        dgl = torch.zeros(gain.shape, dtype=xdtype, device=dz.device)
        dgl.select(0, 0).copy_(g0)
        return dx, dgl.to(gain.dtype)
    au = F.embedding(_gf_tok(tokens), _gf_au(dz.device))                    # [n, K] fp32
    dg = -(dz.reshape(-1, K).float() * au).sum()
    dgl = torch.zeros(gain.shape, dtype=gain.dtype, device=dz.device)
    dgl[0] = dg
    return dx, dgl


def _gf_replay_check(dz, x, tokens, gain, mode, dx, dg):
    """CODEC_REPLAY_ENC_CHECK: the full graph of the encode this replay skipped, differentiated by autograd."""
    with torch.enable_grad():
        x_ = x.detach().requires_grad_(True)
        g_ = gain.detach().requires_grad_(True) if gain is not None else None
        if mode == "fold_skip":     # an independent spelling of the fold's backward (it must not call the code under
            # check): dx from autograd of x E, as today; dg = -sum dz . (A E)[id] in fp32
            dxr = torch.autograd.grad(x_ @ _CC["U"].to(x.device).to(x.dtype), x_, dz.to(x.dtype))[0]
            dgr = torch.zeros(gain.shape, dtype=gain.dtype, device=dz.device)
            dgr[0] = -(dz.reshape(-1, CODEC["K"]).float() * F.embedding(_gf_tok(tokens), _gf_au(dz.device))).sum()
            ok = torch.equal(dxr, dx) and torch.equal(dgr, dg)
            _GF_STATS["replay_checks"] += 1
            _GF_STATS["replay_mismatch"] += int(not ok)
            return
        else:
            c = types.SimpleNamespace(anchor_gain=g_, enc=None, ae_w1=None)
            z = _encode_ref(x_, tokens, c)
            if CODEC_IDS_ON_WIRE:
                z = z[..., :CODEC["K"]]
        ins = [x_] + ([g_] if g_ is not None else [])
        ref = torch.autograd.grad(z, ins, dz)
    ok = torch.equal(ref[0], dx) and (g_ is None or torch.equal(ref[1], dg))
    _GF_STATS["replay_checks"] += 1
    _GF_STATS["replay_mismatch"] += int(not ok)


def _gf_encode(x: Tensor, tokens: Tensor, c) -> Tensor:
    replay = CODEC["REPLAY_ENC"] and _CODEC_REPLAY.get()
    why = _gf_supported(replay)
    if why:
        raise RuntimeError(f"feat/comp-gpufuse encode refused: {why}")
    mode = ("fold_skip" if CODEC["ENC_FOLD"] else "ref_skip") if replay else "fold"
    gain = c.anchor_gain if CODEC["ANCHOR"] == "fixed" else None
    return _GFEncode.apply(x, gain, tokens, mode)


class _GFDecode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, gain, tokens):
        K, D = CODEC["K"], CODEC_DIM
        why = _gf_dims("dec")
        if why:
            raise RuntimeError(f"CODEC_DEC_FUSE refused: {why}")
        if not (z.is_cuda and z.dtype == torch.bfloat16 and z.shape[-1] == K):     # explicit: survives python -O
            raise RuntimeError(f"CODEC_DEC_FUSE needs a bf16 CUDA input of width {K}: {z.device} {z.dtype} {z.shape}")
        k = _gf_kernels()
        zf = _gf_aligned(z.reshape(-1, K))
        n = zf.shape[0]
        out = torch.empty(n, D, dtype=torch.bfloat16, device=z.device)
        BM, w, BN = _GF_BLK["dec"][0], _GF_BLK["dec"][2], _gf_bn(D)
        tok = _gf_tok(tokens)
        k["dec"][(triton_cdiv(n, BM), D // BN)](zf, _gf_ub(z.device), _CC["A"], tok, gain.to(torch.bfloat16), out, n,
                                                 V=CODEC_VOCAB, D=D, K=K, BM=BM, BN=BN, num_warps=w)
        _GF_STATS["dec_fuse"] += 1
        ctx.save_for_backward(tok, gain)       # tok: the int32 copy (or the ids themselves; autograd checks versions)
        ctx.zshape = z.shape
        return out.view(*z.shape[:-1], D)

    @staticmethod
    def backward(ctx, dxh):
        tok, gain = ctx.saved_tensors
        K, D = CODEC["K"], CODEC_DIM
        dz = dg = None
        if ctx.needs_input_grad[0]:     # today's mm backward (mat1) with today's D = U.T.type_as(z)
            Dm = _CC["U"].to(dxh.device).T.type_as(dxh)
            dz = dxh.reshape(-1, D).mm(Dm.t()).view(ctx.zshape)
        if ctx.needs_input_grad[1]:
            k = _gf_kernels()
            dxf = _gf_aligned(dxh.reshape(-1, D))
            n = dxf.shape[0]
            BM, w, BN = _GF_BLK["dg"][0], _GF_BLK["dg"][2], _gf_bn(D)
            part = torch.empty(triton_cdiv(n, BM), dtype=torch.float32, device=dxh.device)
            k["dg"][(part.numel(),)](dxf, _CC["A"], tok, part, n, V=CODEC_VOCAB, D=D, BM=BM, BN=BN, num_warps=w)
            dg = torch.zeros(gain.shape, dtype=gain.dtype, device=dxh.device)
            dg[0] = part.sum()
        return dz, dg, None


def _gf_decode(z: Tensor, tokens: Tensor, c) -> Tensor:
    why = _gf_supported()
    if why:
        raise RuntimeError(f"CODEC_DEC_FUSE refused: {why}")
    return _GFDecode.apply(z, c.anchor_gain, tokens)


def _gf_prewarm_kinds() -> list:
    """Fused kernels to compile before the clock: those of the knobs on now, plus CODEC_GPUFUSE_PREWARM (1 / all: both;
    or a comma list of enc, dec) for knobs a phase may switch on later. A kernel whose dimensions it does not support
    is refused loudly when its knob is on (start-up check) and skipped with a line when only requested here."""
    req = os.environ.get("CODEC_GPUFUSE_PREWARM", "").lower()
    want = set(("enc", "dec") if req in ("1", "all", "true") else [r for r in req.split(",") if r in ("enc", "dec")])
    if CODEC["ENC_FOLD"]:
        want.add("enc")
    if CODEC["DEC_FUSE"]:
        want.add("dec")
    return sorted(want)


def codec_gpufuse_prewarm(device, rows=None, kinds=None) -> None:
    """Compile the feat/comp-gpufuse kernels the run can use and run each once per message size (rows: list; default
    CODEC_GPUFUSE_PREWARM_ROWS or CODEC_MSG_ROWS), forward and backward, before the clock starts. The kernels take
    the token count as a run-time value, so one binary serves every size. CODEC_REPLAY_ENC alone needs no kernel."""
    kinds = _gf_prewarm_kinds() if kinds is None else list(kinds)
    if not (CODEC_ON and kinds and device.type == "cuda"):
        return
    if _gf_supported():
        print(f"CODEC_GPUFUSE rank {_CODEC_STAGE[0]}: no pre-warm ({_gf_supported()})", flush=True)
        return
    skipped = [(k, _gf_dims(k)) for k in kinds if _gf_dims(k)]
    kinds = [k for k in kinds if not _gf_dims(k)]
    t0 = time.perf_counter()
    if rows is None:
        env = os.environ.get("CODEC_GPUFUSE_PREWARM_ROWS", "")
        rows = [int(r) for r in env.split(",") if r] or [CODEC["MSG_ROWS"] or 1]
    K, D = CODEC["K"], CODEC_DIM
    # The kernels take the token count at run time (no size specialisation; test `sizes`), so one row per kernel
    # compiles everything a message of any size needs: no message-sized temporaries in the tight pre-warm window
    # (at 256 rows the old full-size pre-warm peaked at +1.2 GiB). The requested sizes are kept for the report line.
    gen = torch.Generator(device=device).manual_seed(5)
    gain = torch.ones(1, device=device, requires_grad=True)
    a0 = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    if kinds:
        tok = torch.randint(0, CODEC_VOCAB, (1, CODEC_T), generator=gen, device=device, dtype=torch.int32)
        if "enc" in kinds:
            x = torch.randn(1, CODEC_T, D, generator=gen, device=device, dtype=torch.bfloat16).requires_grad_(True)
            z = _GFEncode.apply(x, gain, tok, "fold")
            torch.autograd.grad(z, [x, gain], torch.ones_like(z))
            _GF_STATS["enc_fold"] -= 1
            del x, z
        if "dec" in kinds:
            zz = torch.randn(1, CODEC_T, K, generator=gen, device=device, dtype=torch.bfloat16).requires_grad_(True)
            xh = _GFDecode.apply(zz, gain, tok)
            torch.autograd.grad(xh, [zz, gain], torch.ones_like(xh))
            _GF_STATS["dec_fuse"] -= 1
            del zz, xh
        del tok
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - a0
    del gain
    torch.cuda.empty_cache()
    kept = torch.cuda.memory_allocated(device) - a0
    print(f"CODEC_GPUFUSE rank {_CODEC_STAGE[0]}: pre-warmed kernels {kinds or 'none'} for rows {rows} in "
          f"{time.perf_counter() - t0:.2f} s (peak +{peak / 2**20:.1f} MiB, kept +{kept / 2**20:.1f} MiB: the A E table "
          f"and bf16 E)" + "".join(f"; {k} skipped: {why}" for k, why in skipped), flush=True)


def codec_gpufuse_report(device) -> None:
    """Start-up line per rank: the knobs, the SHA-256 of E = bf16(U) and of the folded table A E (the seeded CPU QR
    behind U depends on the CPU thread count: every rank must run with the same thread count, and these hashes make
    a mismatch visible), and the diagnostics contract of the recompute replay."""
    if not CODEC_ON:
        return
    import hashlib
    h = lambda t: hashlib.sha256(t.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
    hu = h(_gf_ub(device)) if "U" in _CC else "-"
    hau = h(_gf_au(device)) if "U" in _CC and "A" in _CC else "-"
    diag = ""
    if CODEC["ENTROPY"] or CODEC["DIAG"] or CODEC["HUFF_CHECK"]:
        diag = ("; CODEC_ENTROPY / CODEC_DIAG / CODEC_HUFF_CHECK exclude recompute-replay packs (never sent), "
                "knob on or off")
    print(f"CODEC_GPUFUSE rank {_CODEC_STAGE[0]}: ENC_FOLD={int(CODEC['ENC_FOLD'])} DEC_FUSE={int(CODEC['DEC_FUSE'])} "
          f"REPLAY_ENC={int(CODEC['REPLAY_ENC'])} HDR_ONEREAD={int(CODEC['HDR_ONEREAD'])}; sha256 E {hu} A E {hau} "
          f"(torch threads {torch.get_num_threads()}){diag}", flush=True)


def codec_gpufuse_line(where: str) -> str:
    return f"CODEC_GPUFUSE rank {_CODEC_STAGE[0]} {where}: " + ", ".join(
        f"{k} {_GF_STATS[k]}" for k in ("enc_fold", "enc_skip", "dec_fuse", "replay_checks", "replay_mismatch",
                                        "hdr_oneread", "hdr_declined"))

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

def _seed_gap(ranks: int) -> int:
    """feat/comp-e8: the smallest sequence distance at which two (rank, leg) streams of _next_seed meet. The seed is
    (seq * 2654435761 + rank * 40503 + leg * 7919 + SEED) mod 2^31 and the multiplier is odd, so streams i, j collide
    exactly when seq_i - seq_j = (c_j - c_i) / 2654435761 mod 2^31; independent of CODEC_SEED. 1,487,813 for 8 ranks."""
    m = 2654435761 % 2 ** 31
    minv, cs = pow(m, -1, 2 ** 31), [r * 40503 + b * 7919 for r in range(ranks) for b in (0, 1)]
    return min(min(d, 2 ** 31 - d) for d in (((cj - ci) * minv) % 2 ** 31 for ci in cs for cj in cs if ci != cj))

_SEED_GAP = _seed_gap(max(8, int(os.environ.get("WORLD_SIZE", "8"))))

def _draws_seeds(backward: bool) -> bool:
    """feat/comp-e8: this leg's frames draw a dither seed from _next_seed (quantised with the dither or *_LEVELS; bf16,
    rtn and sr legs draw none)."""
    bits, rnd, _ = _leg(backward)
    return bool(CODEC_ON and (_levels(backward) or (bits is not None and rnd == "dither")))

def codec_check_seed_budget(train_steps: int, frame_rows, val_rows: int, trials: int = 1, phases=None, e8=None):
    """feat/comp-e8: the dither seeds one rank draws over its whole run must stay within _SEED_GAP (past it two
    (rank, leg) streams of _next_seed can share a seed). Only the legs that draw seeds count, over all `trials` (the
    sequence runs on across trials). Bound per rank and tick: the forward leg's ROWS_PER_TICK rows twice (the message
    and its PIPE_RECOMPUTE replay) plus two passes over the val rows every 10 ticks (the densest cadence), the gradient
    leg's ROWS_PER_TICK rows once; in frames of frame_rows rows (a list with a message-size schedule: its smallest).
    phases: [(ticks, frame_rows, forward leg draws seeds, gradient leg draws seeds), ...] for a run whose codec
    settings change (default: one phase of train_steps ticks with the current knobs, _draws_seeds). Past the gap:
    ValueError when an E8 leg is on (e8; default: the current knobs), else a one-line warning and no refusal (the
    inherited behaviour: without an E8 leg _next_seed does not raise either)."""
    if phases is None:
        phases = [(train_steps, frame_rows, _draws_seeds(False), _draws_seeds(True))]
    frames, ticks_all, smallest = 0, 0, None
    for ticks, frame_rows, fwd, bwd in phases:
        frame_rows = min(frame_rows) if isinstance(frame_rows, (list, tuple)) else frame_rows
        rows = ticks * (2 * int(fwd) + int(bwd)) * ROWS_PER_TICK + (ticks // 10 + 2) * 2 * val_rows * int(fwd)
        frames += -(-rows // max(1, frame_rows))
        ticks_all, smallest = ticks_all + ticks, frame_rows if smallest is None else min(smallest, frame_rows)
    frames *= max(1, trials)
    if frames > _SEED_GAP:
        msg = (f"dither seeds: up to {frames} frames per rank ({ticks_all} ticks, {smallest}-row frames"
               + (f", {trials} trials" if trials > 1 else "") + f") exceed the {_SEED_GAP} frames within which no two "
               f"(rank, leg) seeds can coincide; use larger frames (CODEC_FRAME_ROWS / PIPE_MB_ROWS) or fewer ticks")
        if (_lattice(False) or _lattice(True)) if e8 is None else e8:       # an E8 leg: refused
            raise ValueError(msg)
        print(f"CODEC WARNING: {msg} (no E8 leg: not refused, the scalar legs keep their inherited seeds)", flush=True)

def _next_seed(backward: bool) -> int:
    _CODEC_SEQ[0] += 1
    if _CODEC_SEQ[0] > _SEED_GAP:    # feat/comp-e8: never reuse a seed across (rank, leg) streams (refused at start-up)
        if _lattice(False) or _lattice(True):       # E8 legs only: without one, the inherited sequence, unchecked
            raise RuntimeError(f"dither seed sequence {_CODEC_SEQ[0]} past {_SEED_GAP}: two (rank, leg) streams could "
                               f"share a seed")
    rank = int(os.environ.get("RANK", "0"))
    return (_CODEC_SEQ[0] * 2654435761 + rank * 40503 + int(backward) * 7919 + CODEC["SEED"]) & 0x7FFFFFFF

def _dither(seed: int, shape, device) -> Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return torch.rand(shape, generator=g, device=device) - 0.5     # U[-1/2, 1/2), identical on both sides

# ---- feat/comp-e8: E8 lattice quantiser (CODEC_*_LATTICE=e8), the twin's _e8_* (feat/r2-quant @0ce68ad; notes/
# research/dir6_w2_quant.md, notes/dir6_e8.md). y = coordinates in units of the scalar step, groups of 8 consecutive
# channels. E8 = D8 u (D8 + 1/2), D8 = integer vectors with an even sum; G(E8) = 929/12960 at unit volume, so a E8 with
# a = sqrt((1/12)/G) has the per-coordinate MSE 1/12 of the unit scalar quantiser. Subtractive dither uniform over the
# Voronoi cell: ud = v - Q(v), v = 2 x the frame's torch.rand draw (the scalar dither's draw); p = Q(y/a + ud);
# reconstruction (p - ud) a. Container codes: n = floor(p) on coordinates 0..6, coordinate 7 carries 2 floor(n_7/2) +
# coset (n_7's parity is that of n_0 + .. + n_6), so layout, `used` and the Huffman coders are unchanged.
# Bit-exact rules (sender = receiver, Triton = torch, CPU = GPU): y/a is y * fl32(1/fl32(a)) (what ATen's CUDA division
# by a scalar computes, so the twin's CUDA codes match), sums of 8 squares run in the fixed order
# ((0+4)+(2+6))+((1+5)+(3+7)) (ATen's CUDA order of the twin's .sum(-1)), and the kernels run without FMA contraction.
# Containment: y is clamped to [-_E8_FAR, _E8_FAR] and a nonfinite y (NaN, +-inf) replaced by -+_E8_FAR (NaN: -) before
# the lattice, so every float op after it works on integers < 2^13 (exact: the parities never see an overflowed or
# rounded sum, and Triton = torch at any magnitude); such a coordinate lands on the container's edge code as in the
# scalar quantiser (NaN / -inf -> -128 or -127, +inf -> 127 or 126); every clamp keeps the code's parity, so a clamped
# or nonfinite coordinate changes no other coordinate of its group. Clamps, nonfinite inputs, finite inputs at or past
# the statistics bound +-_E8_STAT_MAX, and frames whose step itself is nonfinite (the shared scalar scaling: the decoder
# multiplies by it) are counted; any nonfinite or out-of-bound input or nonfinite step makes the report raise.
_E8_A = math.sqrt((1.0 / 12.0) / (929.0 / 12960.0))
_E8_INV = (torch.tensor(1.0) / torch.tensor(_E8_A)).item()
_E8_FAR = 1024.0         # |y| bound and stand-in for a nonfinite y (scalar steps): outside the container, so clamped
_E8_CLIP_MAX = 1e-4      # share of a leg's E8 codes clamped where the scalar quantiser (same y, same draw) would not
                         # have clipped, above which the val-cut report raises (clipping by design never raises)
_E8_STATS = {}           # (leg, device, rows) -> [E8 codes, scalar-tail codes (host ints), int64 [6] on the device:
                         # E8 codes clamped, scalar-tail codes clamped, nonfinite inputs, frames with a nonfinite step,
                         # E8 codes clamped where the scalar quantiser would not have clipped, finite inputs at or past
                         # +-_E8_STAT_MAX (the statistics bound)]
_E8_FAST = {}            # device index -> Triton kernels | False
_E8_FALLBACK = {}        # device -> why its Triton kernels failed (build or start-up self-test): the torch path runs
_E8_MARK = 0x80          # bit 7 of the body-flag byte (CODEC_HUFF > 0; body types 0 / 1 / 2 below it) marks an E8 frame;
                         # without a flag byte (CODEC_HUFF=0) bit 31 of the seed word does (seeds are 31-bit). Scalar
                         # frames carry neither, so knob-off bytes are c215569's; the receiver decodes by the marker.

_R1_MARK = 0x40          # assembly: bit 6 of the body-flag byte marks a mode-1 R1 frame (its R1 block follows the flag
                         # byte); R1's mode 0 is the unmarked frame. Body types (0..3) sit in bits 0..5.
_WMARK_SHIFT = 3        # assembly (F3): bits 3..5 of the body-flag byte = 8 - the leg's container width (0 for the
                        # recipe's 8-bit containers, so its bytes are unchanged); the body type lives in bits 0..2


def _wmark(bits: int) -> int:
    return ((8 - int(bits)) & 7) << _WMARK_SHIFT

def _r1_marked(marked, backward: bool) -> bool:
    """Receiver: the frame's R1 marker -> whether it carries an R1 block (whatever this rank's knob says now); raises if
    the marker is on a leg whose layout cannot carry R1 (the gradient leg, or a forward leg without the dither / with a
    forward TSCALE: not a frame this build writes)."""
    if marked and (backward or CODEC["FWD_ROUND"] != "dither" or _tscale(False) or CODEC["SCALE"] != "channel"
                   or _levels(False)):
        raise ValueError(f"CODEC: an R1-marked frame on the {'gradient' if backward else 'forward'} leg, whose layout "
                         f"cannot carry R1")
    return bool(marked)

class _E8FramesInBatch(Exception):
    """An E8-marked frame reached the batched sub-frame decoder (scalar frames only): unpack decodes the message frame
    by frame instead."""

def _e8_capable(backward: bool) -> bool:
    """This leg's layout can carry E8 frames (what _lattice requires, without the knob): dither, 8-bit container, no
    ESCAPE, no *_LEVELS."""
    xs = _bits_entries(backward)
    return (xs is not None and CODEC["BWD_ROUND" if backward else "FWD_ROUND"] == "dither" and _width(backward, xs) == 8
            and CODEC["ESCAPE"] == 0 and not CODEC["BWD_LEVELS" if backward else "FWD_LEVELS"])

def _e8_marked(marked, backward: bool) -> bool:
    """Receiver: the frame's E8 marker -> whether to decode it as E8 (whatever this rank's knob says now); raises if
    the marker asks for E8 on a leg whose layout cannot carry it (not a frame this build writes)."""
    if marked and not _e8_capable(backward):
        raise ValueError(f"CODEC: an E8-marked frame on the {'gradient' if backward else 'forward'} leg, whose layout "
                         f"cannot carry E8 (needs the dither, an 8-bit container, no ESCAPE, no *_LEVELS)")
    return bool(marked)

def _e8_entry(backward: bool, dev, rows: int) -> list:
    """_E8_STATS's entry of a leg at one message size (rows per frame), created on first use."""
    key = ("bwd" if backward else "fwd", str(dev), rows)
    if key not in _E8_STATS:
        _E8_STATS[key] = [0, 0, torch.zeros(6, dtype=torch.int64, device=dev)]
    return _E8_STATS[key]

def _e8_sum8(s: Tensor) -> Tensor:
    return ((s[..., 0] + s[..., 4]) + (s[..., 2] + s[..., 6])) + ((s[..., 1] + s[..., 5]) + (s[..., 3] + s[..., 7]))

def _d8_closest(x: Tensor) -> Tensor:
    """Closest point of D8 to every 8-vector x[..., 8] (Conway & Sloane, SPLAG ch. 20): round every coordinate; if
    the sum is odd, round the coordinate with the largest rounding error the other way."""
    f = torch.round(x)
    err = x - f
    i = err.abs().argmax(-1, keepdim=True)
    fix = f.gather(-1, i) + torch.where(err.gather(-1, i) >= 0, 1.0, -1.0)
    odd = f.sum(-1, keepdim=True).remainder(2) != 0
    return torch.where(odd, f.scatter(-1, i, fix), f)

def _e8_closest(x: Tensor) -> Tensor:
    """Closest point of E8 to x[..., 8]: the nearer of the closest points of D8 and of D8 + 1/2 (D8 on a tie)."""
    a = _d8_closest(x)
    b = _d8_closest(x - 0.5) + 0.5
    return torch.where(_e8_sum8((x - a).square()).unsqueeze(-1) <= _e8_sum8((x - b).square()).unsqueeze(-1), a, b)

def _e8_codes(p: Tensor) -> Tensor:
    """E8 points [..., 8] -> integer codes [..., 8]: n = floor(p) (n has an even sum in both cosets); coordinates 0..6
    carry n_i, coordinate 7 carries 2 floor(n_7 / 2) + coset."""
    n = torch.floor(p)
    c = (p[..., :1] - n[..., :1]) != 0                              # coset: half-integer point
    par = n[..., :7].sum(-1, keepdim=True).remainder(2)
    return torch.cat([n[..., :7], n[..., 7:] - par + c.to(n.dtype)], -1)

def _e8_points(m: Tensor) -> Tensor:
    """Inverse of _e8_codes (float codes [..., 8]) -> E8 points."""
    c = m[..., 7:].remainder(2)
    par = m[..., :7].sum(-1, keepdim=True).remainder(2)
    return torch.cat([m[..., :7], m[..., 7:] - c + par], -1) + 0.5 * c

def _e8_clamp(m: Tensor, half: int):
    """Container range [-half, half-1] for the codes [..., 8] -> (codes, clamped mask). Every code keeps its parity
    (to half-2 or half-1 above, -half or -half+1 below): coordinate 7's parity is the coset bit, and coordinates 0..6
    carry the parity n_7 is decoded from, so a clamp changes only the clamped coordinate and the group still decodes
    to an E8 point (the twin clamps plainly; the same codes when nothing is clamped)."""
    par = m.remainder(2)
    q = torch.where(m > half - 1, half - 2 + par, torch.where(m < -half, par - half, m))
    return q, q != m

def _e8_enc_torch(y: Tensor, r: Tensor, half: int):
    """Torch path of the encoder -> (codes, clamped mask, nonfinite mask, clamped where the scalar quantiser's code
    floor(y + r - 1/2) would not have clipped), all [..., K]."""
    s = torch.floor(y + (r - 0.5))
    sclip = (s < -half) | (s > half - 1)
    bad = ~torch.isfinite(y)
    y = torch.where(bad, torch.where(y > 0, _E8_FAR, -_E8_FAR), y.clamp(-_E8_FAR, _E8_FAR))
    v = (r * 2.0).view(*r.shape[:-1], -1, 8)
    q, clamped = _e8_clamp(_e8_codes(_e8_closest(y.view(v.shape) * _E8_INV + (v - _e8_closest(v)))).view(y.shape), half)
    return q, clamped, bad, clamped & ~sclip

def _e8_aligned(t: Tensor) -> Tensor:
    """t itself if its data starts on a 16-byte boundary (what the kernels are specialised on), else a copy: an offset
    view would otherwise compile another kernel variant at its first use."""
    return t if t.data_ptr() % 16 == 0 else t.clone()

def _e8_enc(y: Tensor, r: Tensor, half: int, cnt: Tensor, k=None, step: Tensor = None, biased: bool = False) -> Tensor:
    """y [..., K] float32 (scalar steps), r [..., K] the frame's torch.rand draw -> clamped float codes [..., K]
    (biased: the container bytes, uint8 code + half); adds the clamped codes to cnt[0], the nonfinite inputs to cnt[2]
    and the codes clamped beyond the scalar clip to cnt[4] (int64 [5]); with step (the frame's transmitted step,
    bf16), cnt[3] += 1 if any of it is nonfinite. k: the Triton kernels (bit-identical), else torch."""
    if k:
        q, n = torch.empty_like(y, dtype=torch.uint8 if biased else y.dtype), y.numel() // 8
        st = step.reshape(-1) if step is not None else y.new_ones(1, dtype=torch.bfloat16)
        k[0][(-(-n // 128),)](_e8_aligned(y), _e8_aligned(r), q, cnt, st, st.numel(), n, _E8_INV, _E8_FAR, half,
                              BIASED=biased, BLOCK=128, enable_fp_fusion=False)
        return q
    q, clamped, bad, excess = _e8_enc_torch(y, r, half)
    cnt[0] += clamped.sum()
    cnt[2] += bad.sum()
    cnt[4] += excess.sum()
    if step is not None:
        cnt[3] += (~torch.isfinite(step.float())).any().long()
    return (q + half).to(torch.uint8) if biased else q

def _e8_dec(m: Tensor, r: Tensor, k=None) -> Tensor:
    """Codes m [..., K] (float, container code - half), r the frame's draw -> (p - ud) a [..., K] in scalar steps."""
    if k:
        out, n = torch.empty_like(m), m.numel() // 8
        k[1][(-(-n // 128),)](_e8_aligned(m), _e8_aligned(r), out, n, _E8_A, BLOCK=128, enable_fp_fusion=False)
        return out
    v = (r * 2.0).view(*r.shape[:-1], -1, 8)
    return ((_e8_points(m.view(v.shape)) - (v - _e8_closest(v))) * _E8_A).view(m.shape)

def _e8_draw(seed: int, shape, device) -> Tensor:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return torch.rand(shape, generator=g, device=device)            # _dither's draw (before its - 1/2)

def _e8_quantise(y: Tensor, seed: int, half: int, backward: bool, diag: bool = False, step: Tensor = None,
                 biased: bool = False):
    """Sender: y [fr, T, k] float32 -> (float codes [fr, T, k], clipped mask [fr, T, k] with diag else None); biased
    (the pack path): where k is a multiple of 8 and not diag, the codes come as the container bytes (uint8, code +
    half) straight from the encoder. E8 codes are clamped here; codes, clamps and nonfinite inputs are counted per leg,
    and a frame whose step is nonfinite.
    k not a multiple of 8 (a rank schedule's active coordinates): E8 on the first 8 floor(k/8), the scalar dither on
    the rest (the same draw, the scalar quantiser's codes floor(y + r - 1/2), clamped by the caller and counted here).
    diag (CODEC_DIAG) is read-only: the codes come from the same path as without it; the mask of the codes the clamps
    changed is computed beside them by the torch path (bit-identical to the kernels, not counted twice)."""
    st = _e8_entry(backward, y.device, y.shape[0])                       # per message size (rows per frame)
    if _REPLAY.get():       # assembly: a recompute replay's pack is never sent: not counted (scratch counters)
        st = [0, 0, torch.zeros(6, dtype=torch.int64, device=y.device)]
    r, k = _e8_draw(seed, y.shape, y.device), y.shape[-1]
    ke, ntok = k // 8 * 8, y.numel() // k
    st[0] += ntok * ke
    st[1] += ntok * (k - ke)
    if ke == k and not diag:
        return _e8_enc(y.contiguous(), r, half, st[2], _e8_fast(y.device), step, biased), None
    if step is not None:
        st[2][3] += (~torch.isfinite(step.float())).any().long()
        step = None
    q = torch.floor(y + (r - 0.5))
    mask = (q < -half) | (q > half - 1)
    st[2][1] += mask[..., ke:].sum()
    st[2][2] += (~torch.isfinite(y[..., ke:])).sum()
    if ke:
        ye, re = y[..., :ke].contiguous(), r[..., :ke].contiguous()
        q[..., :ke] = _e8_enc(ye, re, half, st[2], _e8_fast(y.device), step)
        if diag:
            mask[..., :ke] = _e8_enc_torch(ye, re, half)[1]
    return q, (mask if diag else None)

def _e8_recon(m: Tensor, seed: int, r: Tensor = None) -> Tensor:
    """Receiver: float codes m [fr, T, k] (container code - half) -> reconstruction [fr, T, k] in scalar steps (k not
    a multiple of 8: the last k mod 8 coordinates as the scalar decoder, m + 1/2 - (r - 1/2))."""
    r = _e8_draw(seed, m.shape, m.device) if r is None else r.view(m.shape)   # assembly: the caller's draw (once)
    ke = m.shape[-1] // 8 * 8
    if ke == m.shape[-1]:
        return _e8_dec(m.contiguous(), r, _e8_fast(m.device))
    out = (m + 0.5) - (r - 0.5)
    if ke:
        out[..., :ke] = _e8_dec(m[..., :ke].contiguous(), r[..., :ke].contiguous(), _e8_fast(m.device))
    return out

def _e8_build():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def col(t, cols, j: tl.constexpr):              # t[:, j] (one nonzero term: exact)
        return tl.sum(tl.where(cols[None, :] == j, t, 0.0), axis=1)

    @triton.jit
    def sum8(s, cols):                              # _e8_sum8's order
        return ((col(s, cols, 0) + col(s, cols, 4)) + (col(s, cols, 2) + col(s, cols, 6))) + \
               ((col(s, cols, 1) + col(s, cols, 5)) + (col(s, cols, 3) + col(s, cols, 7)))

    @triton.jit
    def par(s):                                     # remainder(s, 2) of an integer-valued sum
        return s - 2.0 * tl.floor(0.5 * s)

    @triton.jit
    def d8(x, cols):                                # _d8_closest (argmax: first maximum, as torch)
        f = libdevice.rint(x)
        err = x - f
        sel = cols[None, :] == tl.argmax(tl.abs(err), axis=1, tie_break_left=True)[:, None]
        fix = tl.where(tl.sum(tl.where(sel, err, 0.0), axis=1) >= 0, 1.0, -1.0)
        odd = par(tl.sum(f, axis=1)) != 0
        return tl.where(sel & odd[:, None], f + fix[:, None], f)

    @triton.jit
    def e8(x, cols):                                # _e8_closest
        a = d8(x, cols)
        b = d8(x - 0.5, cols) + 0.5
        return tl.where((sum8((x - a) * (x - a), cols) <= sum8((x - b) * (x - b), cols))[:, None], a, b)

    # one binary for every message size and buffer offset (no compile after pre-warm): the size arguments and the
    # counter / step pointers are not specialised; the data pointers are, on 16-byte alignment (vector loads: 5x
    # faster on L40S), and _e8_aligned copies the rare offset view before a launch
    @triton.jit(do_not_specialize=["cnt_ptr", "s_ptr", "ns", "n"])
    def k_enc(y_ptr, r_ptr, q_ptr, cnt_ptr, s_ptr, ns, n, inv_a, far, HALF: tl.constexpr, BIASED: tl.constexpr,
              BLOCK: tl.constexpr):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        cols = tl.arange(0, 8)
        offs = rows[:, None] * 8 + cols[None, :]
        live = rows[:, None] < n
        rr = tl.load(r_ptr + offs, mask=live, other=0.0)
        v = rr * 2.0
        y = tl.load(y_ptr + offs, mask=live, other=0.0)
        sc = tl.floor(y + (rr - 0.5))                                         # the scalar code (_e8_enc_torch)
        sclip = (sc < -HALF) | (sc > HALF - 1)
        bad = (y * 0.0) != 0.0                                                # NaN, +-inf
        y = tl.where(bad, tl.where(y > 0, far, -far), tl.minimum(tl.maximum(y, -far), far))
        p = e8(y * inv_a + (v - e8(v, cols)), cols)
        m = tl.floor(p)                                                       # _e8_codes
        c = (col(p - m, cols, 0) != 0).to(tl.float32)
        m = tl.where(cols[None, :] == 7, m - par(tl.sum(tl.where(cols[None, :] < 7, m, 0.0), axis=1))[:, None]
                     + c[:, None], m)
        pm = par(m)                                                           # _e8_clamp
        q = tl.where(m > HALF - 1, HALF - 2 + pm, tl.where(m < -HALF, pm - HALF, m))
        if BIASED:                                                            # the container byte q + HALF
            tl.store(q_ptr + offs, (q + HALF).to(tl.uint8), mask=live)
        else:
            tl.store(q_ptr + offs, q, mask=live)
        tl.atomic_add(cnt_ptr, tl.sum(tl.sum(((q != m) & live).to(tl.int64), axis=1), axis=0))
        tl.atomic_add(cnt_ptr + 2, tl.sum(tl.sum((bad & live).to(tl.int64), axis=1), axis=0))
        tl.atomic_add(cnt_ptr + 4, tl.sum(tl.sum(((q != m) & ~sclip & live).to(tl.int64), axis=1), axis=0))
        if tl.program_id(0) == 0:                                             # the step's finiteness (_e8_enc)
            nbad = tl.sum(tl.zeros([128], dtype=tl.int64), axis=0)
            for i in range(0, ns, 128):
                o = i + tl.arange(0, 128)
                sv = tl.load(s_ptr + o, mask=o < ns, other=1.0).to(tl.float32)
                nbad += tl.sum(((sv * 0.0) != 0.0).to(tl.int64), axis=0)
            tl.atomic_add(cnt_ptr + 3, (nbad > 0).to(tl.int64))

    @triton.jit(do_not_specialize=["x_ptr", "o_ptr", "cnt_ptr", "n"])    # unspecialised: 12 us vs 19 us (L40S)
    def k_stat(x_ptr, o_ptr, cnt_ptr, n, lim, BLOCK: tl.constexpr):         # _e8_stat
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        live = offs < n
        x = tl.load(x_ptr + offs, mask=live, other=0.0)
        x = tl.where((x * 0.0) != 0.0, 0.0, x)                                # NaN, +-inf -> 0
        nbig = tl.sum(((tl.abs(x) >= lim) & live).to(tl.int64), axis=0)
        tl.store(o_ptr + offs, tl.minimum(tl.maximum(x, -lim), lim), mask=live)
        if nbig > 0:
            tl.atomic_add(cnt_ptr + 5, nbig)

    @triton.jit(do_not_specialize=["n"])
    def k_dec(m_ptr, r_ptr, o_ptr, n, a, BLOCK: tl.constexpr):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        cols = tl.arange(0, 8)
        offs = rows[:, None] * 8 + cols[None, :]
        live = rows[:, None] < n
        v = tl.load(r_ptr + offs, mask=live, other=0.0) * 2.0
        m = tl.load(m_ptr + offs, mask=live, other=0.0)
        c = par(col(m, cols, 7))                                              # _e8_points
        s = par(tl.sum(tl.where(cols[None, :] < 7, m, 0.0), axis=1))
        p = tl.where(cols[None, :] == 7, m - c[:, None] + s[:, None], m) + 0.5 * c[:, None]
        tl.store(o_ptr + offs, (p - (v - e8(v, cols))) * a, mask=live)

    return k_enc, k_dec, k_stat

_E8_SELFTEST = ((4099, (0.0, 0.3, 3.0, 40.0, 400.0, 2.0 ** 24, 1e38)),   # groups (a partial last tile; whole tiles of 128;
                 (4096, (3.0, 400.0)), (655360, (3.0, 40.0)))   # a 160 x 1024 x 32 message), input scales

def _e8_ties(n: int, gen) -> Tensor:
    """n draws r [n, 8] whose v = 2r sit on or within one ulp of a tie of the closest-point search: midway between a
    point a of D8 ({0, 1}^8, even sum) and a + (1/2)^8 (D8 vs its coset: the <= rule), or a and a + e_i + e_j (D8's
    rounding: half-to-even, the argmax tie); a quarter of the rows exact, the others nudged by +-1 ulp per coordinate."""
    a = torch.randint(0, 2, (n, 8), generator=gen).float()
    a[:, 7] = a[:, :7].sum(1).remainder(2)
    i = torch.randint(0, 8, (n,), generator=gen)
    j = (i + 1 + torch.randint(0, 7, (n,), generator=gen)) % 8
    d8 = torch.zeros(n, 8)
    d8[torch.arange(n), i] = 0.5
    d8[torch.arange(n), j] = 0.5
    v = a + torch.where(torch.randint(0, 2, (n, 1), generator=gen).bool(), torch.full_like(a, 0.25), d8)
    nudge = torch.randint(-1, 2, (n, 8), generator=gen) * (torch.rand(n, 1, generator=gen) > 0.25)
    v = torch.where(nudge > 0, torch.nextafter(v, v + 1), torch.where(nudge < 0, torch.nextafter(v, v - 1), v))
    return v / 2

def _e8_selftest(k, dev) -> int:
    """The kernels against the torch path, bit for bit: codes, all counters (incl. a nonfinite step), reconstructions,
    the statistics input and its count. Draws on a 1/8 grid make exact rounding / argmax / D8-vs-coset ties, _e8_ties
    draws exact and one-ulp near-ties (the summation order and the <= rule); scale 400 clamps every kind of coordinate,
    2^24 and 1e38 (partly overflowing to inf) test the input bound; 7 NaN / +-inf inputs per case, and the statistics
    bound's edge values; every code is decoded. Explicit checks (they also run under python -O)."""
    gen, tot = torch.Generator().manual_seed(8), 0
    lim = torch.tensor(_E8_STAT_MAX, dtype=torch.float32)
    edge = torch.stack([lim, -lim, torch.nextafter(lim, lim * 0), -torch.nextafter(lim, lim * 0), torch.tensor(-0.0),
                        torch.tensor(3e38), torch.tensor(-3e38)])
    for n, scales in _E8_SELFTEST:
        for scale in scales:
            y = torch.randn(n, 8, generator=gen) * scale
            y.view(-1)[torch.randint(0, 8 * n, (7,), generator=gen)] = torch.tensor([math.nan, math.inf, -math.inf] * 2 + [math.nan])
            y.view(-1)[torch.randint(0, 8 * n, (7,), generator=gen)] = edge
            y = y.to(dev)
            c0, c1 = torch.zeros(2, 6, dtype=torch.int64, device=dev)
            if not (torch.equal(_e8_stat(y, c0).view(torch.int32), _e8_stat(y, c1, k).view(torch.int32))
                    and torch.equal(c0, c1)):
                raise RuntimeError(f"E8 statistics input differs from the torch path ({n} groups, scale {scale})")
            for j, r in enumerate((torch.rand(n, 8, generator=gen), torch.randint(0, 8, (n, 8), generator=gen) / 8.0,
                                   _e8_ties(n, gen))):
                r = r.to(dev)
                c0, c1 = torch.zeros(2, 5, dtype=torch.int64, device=dev)
                st = torch.ones(300, dtype=torch.bfloat16, device=dev)    # a transmitted step (> one 128-wide chunk)
                st[250] = math.inf if j == 1 else 1.0
                if not (torch.equal(_e8_enc(y, r, 128, c0, None, st), _e8_enc(y, r, 128, c1, k, st))
                        and torch.equal(c0, c1) and int(c0[3]) == (j == 1)):
                    raise RuntimeError(f"E8 encoder differs from the torch path ({n} groups, scale {scale})")
                if not torch.equal(_e8_enc(y, r, 128, c0, None, st, True), _e8_enc(y, r, 128, c1, k, st, True)):
                    raise RuntimeError(f"E8 encoder's container bytes differ from the torch path ({n} groups)")
                m = torch.randint(-128, 128, (n, 8), generator=gen).float().to(dev)
                if not torch.equal(_e8_dec(m, r), _e8_dec(m, r, k)):
                    raise RuntimeError(f"E8 decoder differs from the torch path ({n} groups)")
                tot += 2 * n
    return tot

def _e8_fast(dev):
    """The E8 Triton kernels if they may run on `dev`, else None (CPU, no Triton, failed self-test: the torch path,
    bit-identical by construction). First use on a device builds them and runs _e8_selftest; one line either way."""
    if dev.type != "cuda":
        return None
    key = torch.cuda.current_device() if dev.index is None else dev.index
    if key != torch.cuda.current_device():          # Triton launches on the current device: torch path for this one
        return None
    k = _E8_FAST.get(key)
    if k is None:
        try:
            k = _e8_build()
            n = _e8_selftest(k, dev)
            print(f"CODEC_LATTICE: E8 Triton kernels active on {dev} (self-test: {n} groups bit-identical to the torch "
                  f"path)", flush=True)
        except Exception as e:
            _E8_FALLBACK[str(dev)] = f"{type(e).__name__}: {str(e)[:300]}"
            msg = (f"CODEC_LATTICE: E8 Triton kernels FAILED on {dev} ({_E8_FALLBACK[str(dev)]}); WARNING: every E8 "
                   f"frame on this device runs the torch path (bit-identical, slower); counted in every CODEC_LATTICE "
                   f"report line")
            print(f"{'!' * 120}\n{msg}\n{'!' * 120}", flush=True)
            print(msg, file=sys.stderr, flush=True)
            k = False
        _E8_FAST[key] = k
    return k or None

def _e8_stats_save() -> dict:
    """Copy of _E8_STATS (its device counters are updated in place) for a side pass that must not count."""
    return {key: [n, nt, c.clone()] for key, (n, nt, c) in _E8_STATS.items()}

def _e8_stats_load(saved: dict):
    _E8_STATS.clear()
    _E8_STATS.update(saved)

def codec_e8_line(where: str) -> str:
    """CODEC_*_LATTICE=e8: this rank's codes so far per leg (E8, scalar tail), how many the container clamped (and of
    the E8 ones, how many where the scalar quantiser would not have clipped), the nonfinite inputs, the finite inputs
    at or past the statistics bound +-_E8_STAT_MAX and the frames with a nonfinite step, and the devices whose Triton
    kernels failed (torch path); raises when a leg's share of E8 clamps beyond the scalar clip exceeds _E8_CLIP_MAX,
    or on any nonfinite input, any input at or past the statistics bound, or any nonfinite step. Clipping by design (a
    binding *_CLIP) is reported, not raised."""
    parts, bad = [], []
    for (leg, _, rows), (n, nt, c) in sorted(_E8_STATS.items()):
        ce, ct, nf, ns, cx, nh = c.tolist()
        leg = f"{leg}@{rows}"                       # per message size (a run may switch it)
        parts.append(f"{leg} {n} codes, {ce} clamped ({cx} beyond the scalar clip)"
                     + (f"; scalar tail {nt} codes, {ct} clamped" if nt else "")
                     + (f"; NONFINITE inputs {nf}" if nf else "") + (f"; inputs PAST +-{_E8_STAT_MAX:g} {nh}" if nh else "")
                     + (f"; NONFINITE step in {ns} frames" if ns else ""))
        why = (["clamped share"] if cx > _E8_CLIP_MAX * n else []) + \
              (["inputs past the statistics bound"] if nh else []) + \
              (["nonfinite inputs"] if nf else []) + (["nonfinite step"] if ns else [])
        bad += [f"{leg}: {', '.join(why)}"] if why else []
    line = f"CODEC_LATTICE rank {_CODEC_STAGE[0]} {where}: E8 " + (" | ".join(parts) or "no codes yet")
    if _E8_FALLBACK:                                # unmissable: a failed start-up self-test or build
        line += (f" | TRITON KERNELS FAILED on {len(_E8_FALLBACK)} device(s), torch path: "
                 + "; ".join(f"{d} ({why[:80]})" for d, why in sorted(_E8_FALLBACK.items())))
    if bad:
        raise RuntimeError(f"{line} -- limits {_E8_CLIP_MAX:g} clamped beyond the scalar clip, 0 nonfinite inputs, 0 inputs "
                           f"past +-{_E8_STAT_MAX:g}, 0 nonfinite steps exceeded ({'; '.join(bad)})")
    return line

def codec_e8_prewarm(device, rows=None) -> None:
    """CODEC_*_LATTICE=e8: build and self-test the kernels before the clock starts, then quantise and reconstruct one
    zero frame of each message size in rows (rows per frame; default CODEC["MSG_ROWS"]) on every E8 leg with that leg's
    real argument shapes (the step's shape included), so nothing compiles after it (the kernels are not specialised on
    sizes either). Counters and the seed sequence are left as they were; one line per rank."""
    legs = [name for name, bw in (("forward", False), ("gradient", True)) if CODEC_ON and _lattice(bw)]
    if not legs:
        return
    fast = device.type == "cuda" and _e8_fast(device) is not None
    saved, K = _e8_stats_save(), CODEC["K"]
    sizes = list(rows) if rows else [CODEC["MSG_ROWS"] or 1]
    for r in sizes:
        for bw in (False, True):
            if _lattice(bw):
                step = torch.ones((1, 1, 1) if _klt(bw) else (1 if CODEC["SCALE"] == "channel" else r, 1, K),
                                  dtype=torch.bfloat16, device=device)
                _e8_stat_input(torch.zeros(r, CODEC_T, K, device=device), bw)
                q = _e8_quantise(torch.zeros(r, CODEC_T, K, device=device), 1, 128, bw, CODEC["DIAG"], step, True)[0]
                _e8_recon(q.float() - 128 if q.dtype == torch.uint8 else q, 1)
    _e8_stats_load(saved)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"CODEC_LATTICE rank {_CODEC_STAGE[0]}: E8 on the {' and '.join(legs)} leg (a = {_E8_A:.4f} steps: the "
          f"scalar MSE); Triton kernels {'ON' if fast else 'FAILED (torch path, see the warning above)' if str(device) in _E8_FALLBACK else 'OFF (torch path)'}; pre-warmed at {sizes} rows", flush=True)

def _step(z: Tensor, bits: int, clip, keep: Tensor = None, mult: float = 1.0) -> Tensor:
    """Quantiser step per (scale group, channel), rounded to bf16 (what the header carries). z: [rows, T, K];
    keep: [rows, T] bool, tokens that enter the statistics (escaped outliers excluded); mult: step multiplier
    2^(W - x) of a fractional bit setting (applied before the bf16 rounding). Twin feat/comp2 @d00a920."""
    red = (0, 1) if CODEC["SCALE"] == "channel" else (1,)
    w = keep.unsqueeze(-1).to(z.dtype) if keep is not None else torch.ones_like(z[..., :1])
    if clip == "absmax":
        half = (z.abs() * w).amax(dim=red, keepdim=True)
    else:
        c = _GAUSS_CLIP[bits] if clip == "auto" else float(clip)
        half = c * ((z.square() * w).sum(dim=red, keepdim=True) / w.sum(dim=red, keepdim=True).clamp_min(1)).sqrt()
    step = 2.0 * half / 2 ** bits
    if mult != 1.0:
        step = step * mult
    step = step.to(torch.bfloat16)
    return torch.where(step > 0, step, torch.ones_like(step))       # all-zero group: any step reconstructs 0

def _tscale_decode(e: Tensor) -> Tensor:
    """uint8 per-token exponent -> scale 2^((e-128)/4); e=0 means an all-zero token."""
    return torch.where(e == 0, torch.zeros((), device=e.device), torch.exp2((e.float() - 128) / 4))

def _diag(leg: str, z: Tensor, zh: Tensor, codes: Tensor, bits: int, clipped: Tensor = None, clip_err: Tensor = None):
    """CODEC_DIAG: accumulate rel. MSE over all tokens and over the 99% smallest-norm tokens, outlier ratio
    max/median token norm, and the share of codes in the two central levels (on device; read at val time).
    A recompute replay's pack is never sent and is not measured (FAST_REPLAY_SKIP_PACK / CODEC_REPLAY_ENC on or off)."""
    if _REPLAY.get() or _CODEC_REPLAY.get():
        return
    nrm = z.square().sum(-1).view(-1)
    err = (zh - z).square().sum(-1).view(-1)
    thr = torch.quantile(nrm.float()[:: max(1, nrm.numel() // 65536)], 0.99)
    typ = nrm <= thr
    half = 2 ** (bits - 1)
    v = torch.stack([err.sum(), nrm.sum(), (err * typ).sum(), (nrm * typ).sum(),
                     nrm.max().sqrt() / nrm.median().sqrt().clamp_min(1e-30),
                     ((codes == half) | (codes == half - 1)).float().mean(), torch.ones((), device=z.device),
                     clipped.float().mean() if clipped is not None else torch.zeros((), device=z.device),
                     clip_err if clip_err is not None else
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
    # assembly (base hardening): code lengths <= _HUFF_MAXLEN and no over-full code (Kraft sum <= 2^MAXLEN) before
    # _huff_tables builds the decode tables (an invalid header otherwise reaches a device-side assert there)
    _nl = nib.long()
    _kr = torch.where(_nl > 0, 1 << (_HUFF_MAXLEN - _nl.clamp(1, _HUFF_MAXLEN)), 0)
    _kraft = torch.stack([_kr[sum(alph[:j]):sum(alph[:j + 1])].sum() for j in range(S)])
    if int(nib.max()) > _HUFF_MAXLEN or int(_kraft.max()) > (1 << _HUFF_MAXLEN) or int(_kraft.min()) == 0:
        raise ValueError("Huffman header: code length above the maximum or an over-full code")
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
    if w > 31:                  # assembly (base hardening): wider than any lane field this encoder writes
        raise ValueError(f"Huffman lanes: lane field width {w} above 31")
    o += 5
    nl, gs = n // g, g * S
    h = (gs + 1) // 2
    nb = (nl * w + 7) // 8
    lane = _bitunpack_wide(by[o:o + nb], nl, w) + base
    o += nb
    end = lane.cumsum(0)
    lo, hi = torch.stack([lane.min(), end[-1]]).tolist()     # assembly (base hardening): lanes >= 0, stream in the buffer
    if lo < 0 or hi > 8 * (by.numel() - o):
        raise ValueError("Huffman lanes: a negative lane or a stream beyond the buffer")
    nbytes = (int(end[-1]) + 7) // 8
    raw = by[o:o + nbytes]
    pad = torch.zeros(4, dtype=torch.uint8, device=dev)
    bs = torch.cat([raw, pad, _rev8(dev)[raw.long()].flip(0), pad]).to(torch.int64)   # stream, then its bit reversal
    win = bs[:-2] | (bs[1:-1] << 8) | (bs[2:] << 16)
    off = torch.cat([end - lane, 8 * (nbytes + 4) + 8 * nbytes - end])                 # forward heads, backward heads
    st = torch.arange(h, device=dev)
    bases = torch.cat([(st % S).view(h, 1).expand(h, nl), ((gs - 1 - st).clamp_min(0) % S).view(h, 1).expand(h, nl)], 1) << 12
    outs = []
    wl = win.numel() - 1        # assembly (base hardening): a tampered lane table cannot walk a head out of the
    off0, offb = off.clone(), None   # window (valid lanes never reach the clamp), and the two heads of every lane
    for k in range(h):               # must meet exactly (the second reviewer's fix)
        e = lut[((win[(off >> 3).clamp(0, wl)] >> (off & 7)) & 4095) + bases[k]]
        outs.append(e & 255)
        off = off + (e >> 8)
        if k == gs - h - 1:
            offb = off[nl:].clone()
    offb = off0[nl:] if offb is None else offb
    if bool((((off[:nl] - off0[:nl]) + (offb - off0[nl:])) != lane).any()):
        raise ValueError("Huffman lanes: the decoded symbols do not fill their lanes exactly")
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
        rf = tl.load(bs + bf - 1, mask=m & (bf >= 1) & (bf <= nbytes), other=0).to(tl.int64) >> (pf & 7).to(tl.int64)
        bb = e >> 3                                         # backward: rb = the nk bits below its position (the next
        nk = e & 7                                          # symbol starts at the top), bytes below bb unread
        rb = tl.load(bs + bb, mask=m & (nk > 0) & (bb >= 0) & (bb < nbytes), other=0).to(tl.int64) & ((1 << nk) - 1).to(tl.int64)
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

def _huff_encode_fast(K, sym: Tensor, alph: list, g: int, hist_host: Tensor = None):
    """_huff_encode, byte for byte: sym [n, S] uint8 on CUDA -> blob (None: leave this message to the reference).
    Two host syncs: the histogram, for the CPU sort that fixes the tie order of the code lengths, and the stream
    length. hist_host: sym's per-column histogram [S * A] (int64, CPU) when the caller already has it (feat/comp-r1:
    the residual symbols'), which saves the histogram kernel and its sync."""
    n, S = sym.shape
    dev, A, tot = sym.device, max(alph), sum(alph)
    nl, gs = n // g, g * S
    sym = sym.contiguous()
    meta, ar = _huff_const(alph, dev)
    if hist_host is None:
        hist = torch.zeros(S * A, dtype=torch.int32, device=dev)
        K["hist"][((S + 7) // 8, (n + 255) // 256)](sym, hist, n, S, A, BLOCK=256, CG=8, num_warps=4)
        hist_host = hist.cpu().to(torch.int64)
    srt, perm = hist_host.view(S, A).sort(dim=1)      # the very sort of _huff_lengths (same ties)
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

_LANE_SUM = {}

def _lane_sum_tables(w: int, nb: int):
    """Host tables for the sum of nb bytes of packed little-endian w-bit lane fields: tab[r, byte] = the byte's bits
    weighted 2^((r + t) mod w) (r = the bit offset of the byte within its field), idx[i] = (8 i) mod w."""
    key = (w, nb)
    if key not in _LANE_SUM:
        if w not in _LANE_SUM:
            r, t_, b = np.arange(w)[:, None, None], np.arange(8)[None, None, :], np.arange(256)[None, :, None]
            _LANE_SUM[w] = (((b >> t_) & 1) << ((r + t_) % w)).sum(2).astype(np.int64)
        _LANE_SUM[key] = (_LANE_SUM[w], (8 * np.arange(nb)) % w)
    return _LANE_SUM[key]


def _huff_decode_fast(K, by: Tensor, n: int, alph: list, g: int, need_used: bool, hb: list = None):
    """_huff_decode -> (sym [n, S] uint8, bytes consumed or None), or None for a header only the reference reads.
    One host sync (lane base and field width); the tables are built on the GPU from the header, then one launch
    runs every table step of every read head."""
    S, dev = len(alph), by.device
    A, hn = max(alph), (sum(alph) + 1) // 2
    used_host = None
    if hb is None and S == 32 and A == 256 and len(set(alph)) == 1 and g == 16 and by.is_cuda:
        # (confirmation review item 3, generalised: the summary kernel at the blob start does the header check and
        # the lane sum on the device; its small output is the one host read)
        nl_ = n // g
        cnt = -(-nl_ // 256)
        a = torch.empty(14 + 32 + cnt, device=dev, dtype=torch.int64)
        _gf_summary_kernel()[(max(32, cnt),)](by, a, by.numel(), -1, nl_, 32, 256)
        h = a.cpu().numpy()
        hb = [int(v) for v in h[9:14]]
        base, w = int.from_bytes(bytes(h[9:13].astype(np.uint8)), "little", signed=True), hb[4]
        if not 1 <= w <= 16 or h[14:46].any():
            return None     # (an invalid header, or a lane width the kernel does not read: the checked paths)
        if need_used:
            used_host = hn + 5 + (nl_ * w + 7) // 8 + (base * nl_ + int(h[46:].sum()) + 7) // 8
        hb = hb + ([used_host] if used_host is not None else [])
        hb_checked = True
    else:
        hb_checked = False
    if hb is None:      # (assembly, round-2 item 5: ONE host read, as the base's 5-byte read, of the code-length
        # header, the lane header and the largest possible lane-field block: the header check (as the torch path:
        # max length, Kraft) and the consumed length (from the lane fields) on the host, no extra launch or sync)
        nl_ = n // g
        hv = by[:min(by.numel(), hn + 5 + (nl_ * 31 + 7) // 8)].cpu().numpy()
        hb = hv[hn:hn + 5].tolist()
        base, w = int.from_bytes(bytes(hb[:4]), "little", signed=True), hb[4]
        if not 1 <= w <= 31:
            return None
        tot = sum(alph)
        nib = np.stack([hv[:hn] & 15, hv[:hn] >> 4], 1).reshape(-1)[:tot].astype(np.int64)
        kr = np.where(nib > 0, 1 << (_HUFF_MAXLEN - np.clip(nib, 1, _HUFF_MAXLEN)), 0)
        kc = np.add.reduceat(kr, np.cumsum([0] + alph[:-1]))
        if nib.max(initial=0) > _HUFF_MAXLEN or kc.max() > (1 << _HUFF_MAXLEN) or kc.min() == 0:   # (no code at all)
            return None     # an invalid code-length header: the torch path refuses it (ValueError), the fast path stays on
        nb_ = (nl_ * w + 7) // 8
        if need_used and hn + 5 + nb_ <= hv.size:
            seg = hv[hn + 5:hn + 5 + nb_].copy()
            if nb_ * 8 > nl_ * w:                       # padding bits of the last byte are not a field
                seg[-1] &= (1 << (8 - (nb_ * 8 - nl_ * w))) - 1
            tab, idx = _lane_sum_tables(w, nb_)
            used_host = hn + 5 + nb_ + (base * nl_ + int(tab[idx, seg].sum()) + 7) // 8
    elif len(hb) == 6:  # (the one-read summary: header validated and the consumed length known from the same read)
        used_host = hb[5]
    elif not hb_checked:   # (an unvalidated header read: not used for flag 0 any more; decline to the checked path)
        return None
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
    if need_used and used_host is None:
        used_host = o + (int(end[-1]) + 7) // 8          # (the one-read header path: one sync for the consumed length)
    return out.view(torch.uint8).view(nl, 4 * gw)[:, :gs].reshape(n, S), used_host

def _huff_fast_battery():
    """The messages of _huff_fast's self-test: [(alphabet, g, sym [n, S] int64 on the CPU)], the same in every process
    with the same CODEC_HUFF* (one extra case per configured lane size not among the g listed here).
    Shapes: the real ones (scale byte + 6-bit or 4-bit codes, with and without the scale byte) at g = 1, 2, 4, 8, the
    lanes64 shapes at g = 16, 32, 64 and the widest lane field (15 bits) at g = 64, wide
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
    # feat/comp-lanes64: long lanes (appended, so the cases above draw the same numbers as before). The real frame
    # shapes at g = 16 / 32 / 64 (8-bit codes with and without the scale byte, 6-bit codes, the class coder's id head
    # with and without the scale byte, a class alphabet) and any configured lane size (CODEC_HUFF, _FWD, _BWD) not here
    lanes = [([256] * 33, 2048, 64), ([256] * 32, 2048, 32), ([64] * 32, 1024, 16), ([7], 4096, 64),
             ([7, 256], 4096, 64), ([127] * 32, 1024, 64)]
    lanes.append(([256] * 32, 2048, 16))    # (assembly: the header-summary kernel's layout, its `used` cross-checked)
    for g0 in sorted({CODEC["HUFF"], CODEC["HUFF_FWD"], CODEC["HUFF_BWD"]} - {0}):
        if g0 not in {g for _, g, _ in out} | {g for _, _, g in lanes}:
            lanes.append(([256] + [64] * 32, 32 * g0, g0))
    for ci, (alph, n, g) in enumerate(lanes):
        sym = torch.stack([column((j + ci) % 10, a, n).clamp(0, a - 1) for j, a in enumerate(alph)], 1)
        sym[-g:] = torch.tensor(alph) - 1
        out.append((alph, g, sym))
    # ... and the widest lane field: kind-5 columns sorted by symbol, so the first lanes hold only the rare symbols
    # (12-bit codes) and the last ones only the most frequent (1-bit code): lanes of 64 x 32 symbols from 2048 to
    # 24576 bits, a 15-bit lane field (no lane of g <= 8 tokens needs more than 12 bits)
    out.append(([256] * 32, 64, torch.stack([column(5, 256, 4096).sort().values for _ in range(32)], 1)))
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
            _huff_fast_note(f"CODEC_HUFF_FAST: Triton kernels active on {dev} (self-test of {len(cases)} cases at g = "
                            f"{', '.join(map(str, sorted({g for _, g, _ in cases})))} passed; "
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

_HUFF_OUTSIDE = set()  # feat/comp-lanes64: (enc | dec, shape) already reported as outside the kernels on this rank

def _huff_fits_or_note(kind: str, n: int, alph: list, g: int) -> bool:
    """_huff_fast_fits with the fast path on; a shape outside it is reported once per (kind, shape) instead of
    silently taking the torch reference, whose decoder runs ceil(g * S / 2) host loop steps per blob (1024 at g = 64,
    S = 32)."""
    if _huff_fast_fits(n, alph, g):
        return True
    key = (kind, n, len(alph), max(alph), g)
    if key not in _HUFF_OUTSIDE:
        _HUFF_OUTSIDE.add(key)
        _huff_fast_note(f"CODEC_HUFF_FAST: {'encoding' if kind == 'enc' else 'decoding'} {n} tokens x {len(alph)} "
                        f"columns (largest alphabet {max(alph)}, lanes of g={g}) is outside the Triton kernels; such "
                        f"blobs take the torch reference coder")
    return False

def _huff_enc(sym: Tensor, alph: list, g: int, hist_host: Tensor = None) -> Tensor:
    """Entropy-code sym [n, S] uint8 (column j < alph[j]) -> blob bytes; the format is in _huff_encode. hist_host: see
    _huff_encode_fast."""
    K = _huff_fast(sym.device)
    if K is not None and _huff_fits_or_note("enc", sym.shape[0], alph, g):
        try:
            blob = _huff_encode_fast(K, sym, alph, g, hist_host)
        except Exception as e:
            _huff_fast_failed(sym.device, e)
            blob = None
        if blob is not None:
            return blob
    return _huff_encode(sym.long(), alph, g)

def _huff_dec(by: Tensor, n: int, alph: list, g: int, need_used: bool = False, hb: list = None):
    """Inverse of _huff_enc -> (sym [n, len(alph)] of an integer dtype, bytes consumed (fast path: only on request))."""
    K = _huff_fast(by.device)
    if K is not None and _huff_fits_or_note("dec", n, alph, g) and by.numel() >= (sum(alph) + 1) // 2 + 5:
        try:
            r = _huff_decode_fast(K, by.contiguous(), n, alph, g, need_used, hb)
        except Exception as e:
            _huff_fast_failed(by.device, e)
            r = None
        if r is not None:
            return r
    return _huff_decode(by, n, alph, g)

# ---- feat/comp-classcoder: class-conditional body (CODEC_HUFF_CLASS, frame body flag 2). Lossless re-coding of the
# same codes q (and scale bytes) as flags 0 / 1. With an absolute step most tokens give codes near the midpoint and a
# few give large ones; one table per channel fits that mixture badly, so tokens are grouped by the size of their codes
# and each group gets its own tables.
#   Token class, from the integer codes only: h = 2^(bits-1), m = sum_k |q_k - h|, c = min(floor(log2(1 + m)), CMAX),
#   CMAX = bits - 2 (bits = the leg's container width >= 3). For c < CMAX every |q_k - h| <= m <= 2^(c+1) - 2, so the
#   class codes the remapped symbol q_k - h + (2^(c+1) - 1) over an alphabet of 2^(c+2) - 1; class CMAX codes q_k over
#   the full 2^bits. Class 0 (every code equal to h) has no payload.
#   Body after the flag byte 2:
#     [i32 L0][class-id part: _huff_enc of n = fr*T tokens, columns (class id, alphabet CMAX + 1)
#                                             (+ the per-token scale byte, alphabet 256, on a TSCALE leg)]
#     then for every class c = 1 .. CMAX with n_c > 0, in increasing c:
#     [i32 Lc][class-c part: _huff_enc of the class's tokens in their frame order, K columns of the class alphabet,
#              padded with ceil(n_c / g) * g - n_c dummy tokens (every code = h) so the part is whole lanes of g]
#   The receiver gets n_c (hence the padded count) from the decoded class ids. Li = byte length of the part's blob.
# The encoder keeps this body only when it is shorter than both the flag-0 blob and the plain body, so the frame never
# outgrows codec_layout's container.

def _huff_class_ids(q: Tensor, bits: int) -> Tensor:
    """q [n, K] codes (offset by h) -> class ids [n] int64 = min(floor(log2(1 + m)), bits - 2), integer compares only."""
    m = (q.long() - 2 ** (bits - 1)).abs().sum(1) + 1
    c = torch.zeros_like(m)
    for j in range(1, bits - 1):
        c += (m >= (1 << j)).long()
    return c

def _huff_class_alph(c: int, bits: int) -> tuple:
    """(alphabet, symbol offset) of class c: symbol = q - h + offset; the top class keeps q (offset h)."""
    if c == bits - 2:
        return 2 ** bits, 2 ** (bits - 1)
    return 2 ** (c + 2) - 1, 2 ** (c + 1) - 1

def _i32(v: int, dev) -> Tensor:
    return torch.tensor([v], dtype=torch.int32, device=dev).view(torch.uint8)

def _huff_class_enc(q: Tensor, ts: Tensor, bits: int, g: int) -> Tensor:
    """q [n, K] uint8 codes, ts [n] uint8 scale bytes or None -> class-conditional body (without the flag byte)."""
    n, K = q.shape
    dev, h, cmax = q.device, 2 ** (bits - 1), bits - 2
    cls = _huff_class_ids(q, bits)
    head = torch.stack([cls.to(torch.uint8)] + ([ts.view(-1)] if ts is not None else []), 1)
    blob = _huff_enc(head, [cmax + 1] + ([256] if ts is not None else []), g)
    parts = [_i32(blob.numel(), dev), blob]
    cnt = torch.bincount(cls, minlength=cmax + 1).tolist()
    order = torch.argsort(cls, stable=True)
    start = [sum(cnt[:c]) for c in range(cmax + 1)]
    for c in range(1, cmax + 1):        # encoder: class parts in increasing class
        if cnt[c] == 0:
            continue
        a, off = _huff_class_alph(c, bits)
        sym = q[order[start[c]:start[c] + cnt[c]]].to(torch.int16) + (off - h)
        sym = F.pad(sym, (0, 0, 0, (-cnt[c]) % g), value=off).to(torch.uint8)     # dummy tokens: every code = h
        blob = _huff_enc(sym, [a] * K, g)
        parts += [_i32(blob.numel(), dev), blob]
    return torch.cat(parts)

def _huff_class_dec(by: Tensor, n: int, K: int, bits: int, has_ts: bool, g: int, ref: bool = False):
    """Inverse of _huff_class_enc -> (q [n, K] int64, ts [n] uint8 or None, bytes consumed). ref: torch reference
    decoder only (CODEC_HUFF_CHECK)."""
    dec = (lambda b, n_, a: _huff_decode(b, n_, a, g)) if ref else (lambda b, n_, a: _huff_dec(b, n_, a, g, True))
    h, cmax = 2 ** (bits - 1), bits - 2
    ln = int(by[0:4].clone().view(torch.int32).item())
    if not 0 < ln <= by.numel() - 4:          # (second reviewer's fix F2: every part consumes exactly its length)
        raise ValueError(f"class body: part length {ln} outside the body")
    head, _u = dec(by[4:4 + ln], n, [cmax + 1] + ([256] if has_ts else []))
    if _u != ln:
        raise ValueError(f"class body: the class-id part consumed {_u} of its {ln} bytes")
    o = 4 + ln
    cls = head[:, 0].long()
    ts = head[:, 1].to(torch.uint8) if has_ts else None
    cnt = torch.bincount(cls, minlength=cmax + 1).tolist()
    order = torch.argsort(cls, stable=True)
    start = [sum(cnt[:c]) for c in range(cmax + 1)]
    q = torch.full((n, K), h, dtype=torch.int64, device=by.device)
    for c in range(1, cmax + 1):        # decoder: class parts in increasing class
        if cnt[c] == 0:
            continue
        a, off = _huff_class_alph(c, bits)
        ln = int(by[o:o + 4].clone().view(torch.int32).item())
        if not 0 < ln <= by.numel() - o - 4:
            raise ValueError(f"class body: part length {ln} outside the body")
        sym, _u = dec(by[o + 4:o + 4 + ln], cnt[c] + (-cnt[c]) % g, [a] * K)
        if _u != ln:
            raise ValueError(f"class body: class {c} part consumed {_u} of its {ln} bytes")
        o += 4 + ln
        q[order[start[c]:start[c] + cnt[c]]] = sym[:cnt[c]].long() + (h - off)
    return q, ts, o

# ---- feat/classcoder-fuse: the class-conditional frame through shared launches (CODEC_HUFF_CLASS_FUSED) ----
# One frame codes up to 2 + CMAX streams: 0 = the ordinary candidate (flag 0), 1 = the class-id head, 1 + c = class c.
# The kernels of _huff_fast_build run unchanged inside wrappers whose program_id(2) selects a stream; each stream's
# shapes and scratch offsets come from a static table, its first symbol and token count from the device (the class
# sizes are never read by the host before the size sync). Every table is still sorted on the CPU at its exact
# [S, A] shape (ATen's CPU sort is not stable: its tie order fixes which of two equal-count symbols gets which
# length, so a GPU sort would give other bytes). Encoder: two host syncs (histograms; sizes), then only the winning
# candidate is written. Decoder: one host sync (the header check). Any case the batched path cannot reproduce
# byte for byte returns None and the caller runs the code above.
_HCF_NT = 16            # columns of the stream table
#   0 S, 1 A, 2 hist off, 3 ws off, 4 wsc off (int64 words), 5 scr off, 6 tab off, 7 hdr off, 8 hw, 9 meta off,
#   10 hn, 11 dtab off, 12 lut off, 13 decoder out off
_HCF_K = {}             # device index -> wrapper kernels | False
_HCF_L = {}             # (n, K, bits, has_ts, g, device) -> static layout
_HCF_OK = {}            # (device index, g, K) -> self-test passed (True) | failed (False)
# frames per path on this rank since the start (cumulative): fused encoder / decoder, frames the unfused coder took
# instead (fallback), and of the decoder fallbacks those refused by the header check (declined)
_HCF_STATS = dict(enc=0, dec=0, enc_fallback=0, dec_fallback=0, declined=0)
_HCF_WHY = [""]         # why the last _hcf_encode / _hcf_decode call returned None
_HCF_FIRST = set()      # "enc" / "dec": the first fallback of that kind was already reported on this rank


def _hcf_no(why: str):
    _HCF_WHY[0] = why
    return None


def _hcf_kernels(dev):
    K0 = _huff_fast(dev)
    if K0 is None:
        return None
    key = torch.cuda.current_device() if dev.index is None else dev.index
    if key in _HCF_K:
        return _HCF_K[key] or None
    try:
        import triton
        import triton.language as tl
        hist, lengths, codes, lanelen, write = (K0[k] for k in ("hist", "len", "codes", "lanelen", "write"))
        dtab, lut, lanes, dec = (K0[k] for k in ("dtab", "lut", "lanes", "dec"))

        def jit(fn):
            names = [a for a in fn.__code__.co_varnames[:fn.__code__.co_argcount] if a not in ("NT", "BLOCK", "KB")]
            return triton.jit(do_not_specialize=names, do_not_specialize_on_alignment=names)(fn)

        @jit
        def m_hist(sym, soff, ns, tb, hst, NT: tl.constexpr):
            f = tl.program_id(2)
            r = tb + f * NT
            hist(sym + tl.load(soff + f), hst + tl.load(r + 2), tl.load(ns + f), tl.load(r), tl.load(r + 1),
                 BLOCK=256, CG=8)

        @jit
        def m_len(ws, wsc, scr, ns, tb, NT: tl.constexpr):
            f = tl.program_id(2)
            r = tb + f * NT
            lengths(ws + tl.load(r + 3), wsc + tl.load(r + 4), scr + tl.load(r + 5), tl.load(ns + f), tl.load(r),
                    tl.load(r + 1), BLOCK=64)

        @jit
        def m_codes(ws, scr, tab, hdr, meta, tb, NT: tl.constexpr):
            f = tl.program_id(2)
            r = tb + f * NT
            if tl.program_id(0) < tl.load(r):
                codes(ws + tl.load(r + 3), scr + tl.load(r + 5), tab + tl.load(r + 6), hdr + tl.load(r + 7),
                      meta + tl.load(r + 9), tl.load(r + 1), tl.load(r + 8), BLOCK=256)

        @jit
        def m_lanelen(sym, soff, ns, tb, tab, lane, hdr, g, LMAX, NT: tl.constexpr):
            f = tl.program_id(2)
            r = tb + f * NT
            S = tl.load(r)
            lanelen(sym + tl.load(soff + f), tab + tl.load(r + 6), lane + f * LMAX,
                    hdr + tl.load(r + 7) + tl.load(r + 8) + 1, tl.load(ns + f) // g, g * S, S, tl.load(r + 1),
                    BLOCK=64)

        @jit
        def m_write(sym, soff, ns, tb, tab, end, lane, hdr, buf, wt, g, LMAX, NT: tl.constexpr):
            i = tl.program_id(2)
            f = tl.load(wt + 4 * i)
            r = tb + f * NT
            S = tl.load(r)
            hw = tl.load(r + 8)
            bo = buf + tl.load(wt + 4 * i + 3)
            if tl.program_id(0) == 0:               # the code-length words of the header (_huff_encode_fast: buf[:hw])
                for j0 in range(0, hw, 1024):
                    j = j0 + tl.arange(0, 1024)
                    v = tl.load(hdr + tl.load(r + 7) + j, mask=j < hw, other=0)
                    tl.atomic_or(bo + j, v, mask=(j < hw) & (v != 0))
            write(sym + tl.load(soff + f), tab + tl.load(r + 6), end + f * LMAX, lane + f * LMAX, bo,
                  tl.load(ns + f) // g, g * S, S, tl.load(r + 1), (g * S + 1) // 2, 8 * tl.load(r + 10),
                  tl.load(wt + 4 * i + 1), tl.load(wt + 4 * i + 2), BLOCK=64)

        @jit
        def m_dtab(by, boff, ns, tb, dt, meta, err, nbytes, NT: tl.constexpr):
            """Decode tables of stream f from its code-length header; a header past the end of the bytes is not
            read (err)."""
            f = tl.program_id(2)
            r = tb + f * NT
            inside = tl.load(boff + f) + tl.load(r + 10) <= nbytes
            live = tl.load(ns + f) > 0
            if tl.program_id(0) == 0:
                tl.atomic_or(err, (live & (~inside)).to(tl.int32))
            if (tl.program_id(0) < tl.load(r)) & inside:
                dtab(by + tl.load(boff + f), dt + tl.load(r + 11), meta + tl.load(r + 9), tl.load(r + 1), BLOCK=256)

        @jit
        def m_lut(tb, dt, lt, ns, err, NT: tl.constexpr):
            f = tl.program_id(2)
            r = tb + f * NT
            S = tl.load(r)
            if tl.program_id(0) < S:
                # an over-subscribed code-length header (Kraft sum > 1: the limit after 12 bits passes 4096) or a
                # column without any code sends k_lut to symbol-list entries no header defines: refused (err)
                row = dt + tl.load(r + 11) + tl.program_id(0) * (32 + tl.load(r + 1))
                bad = (tl.load(row + 12) > 4096) | (tl.load(row + 29) == 0)
                if tl.program_id(1) == 0:
                    tl.atomic_or(err, ((tl.load(ns + f) > 0) & bad).to(tl.int32))
                lut(dt + tl.load(r + 11), lt + tl.load(r + 12), S, tl.load(r + 1), BLOCK=1024)

        @jit
        def m_lanes(by, boff, ns, tb, lane, wb, err, nbytes, g, LMAX, cap, NT: tl.constexpr):
            """Lane fields of stream f; base and width read from its header on the device. A width the kernels
            do not read (outside 1..31, as _huff_decode_fast's check) or a header past the end flags err."""
            f = tl.program_id(2)
            r = tb + f * NT
            nl = tl.load(ns + f) // g
            b0 = tl.load(boff + f) + tl.load(r + 10)
            ok = b0 + 5 <= nbytes
            base = tl.load(by + b0, mask=ok, other=0).to(tl.int32) | (tl.load(by + b0 + 1, mask=ok, other=0).to(tl.int32) << 8) \
                | (tl.load(by + b0 + 2, mask=ok, other=0).to(tl.int32) << 16) | (tl.load(by + b0 + 3, mask=ok, other=0).to(tl.int32) << 24)
            w = tl.load(by + b0 + 4, mask=ok, other=0).to(tl.int32)
            if tl.program_id(0) == 0:
                tl.store(wb + f, w)
                tl.atomic_or(err, ((nl > 0) & ((w < 1) | (w > 31) | (~ok))).to(tl.int32))
            wc = tl.minimum(tl.maximum(w, 1), 31)
            nb = tl.minimum((nl * wc + 7) // 8, tl.maximum(nbytes - (b0 + 5), 0))     # never read past the bytes
            if tl.program_id(0) == 0:
                tl.atomic_or(err, ((nl > 0) & (nb < (nl * wc + 7) // 8)).to(tl.int32))
            lanes(by + b0 + 5, lane + f * LMAX, nl, wc, (1 << wc) - 1, base, nb, BLOCK=256)
            l = tl.program_id(0) * 256 + tl.arange(0, 256)    # the same lanes k_lanes just wrote (this program's)
            v = tl.load(lane + f * LMAX + l, mask=l < nl, other=0)
            bad = (v < 0) | (v > cap)                           # a lane length no encoder writes: refused, and
            tl.store(lane + f * LMAX + l, tl.minimum(tl.maximum(v, 0), cap), mask=l < nl)   # clamped so that the
            tl.atomic_or(err, tl.max(bad.to(tl.int32), axis=0))                             # read heads stay inside

        @jit
        def m_dec(by, boff, ns, tb, lt, end, lane, wb, out, err, nbytes, g, LMAX, NT: tl.constexpr):
            f = tl.program_id(2)
            r = tb + f * NT
            S = tl.load(r)
            nl = tl.load(ns + f) // g
            if nl > 0:
                wc = tl.minimum(tl.maximum(tl.load(wb + f), 1), 31)
                s = tl.load(boff + f) + tl.load(r + 10) + 5 + (nl * wc + 7) // 8
                size = (tl.load(end + f * LMAX + nl - 1) + 7) // 8
                if tl.program_id(0) == 0:
                    tl.atomic_or(err, (s + size > nbytes).to(tl.int32))
                    # the part's declared i32 length (the 4 bytes before its blob) must be what it uses: then the
                    # unfused decoder, which reads each part from a slice of its declared length, sees these bytes
                    b0 = tl.load(boff + f) - 4
                    okl = (b0 >= 0) & (b0 + 4 <= nbytes)
                    dl = tl.load(by + b0, mask=okl, other=0).to(tl.int32) \
                        | (tl.load(by + b0 + 1, mask=okl, other=0).to(tl.int32) << 8) \
                        | (tl.load(by + b0 + 2, mask=okl, other=0).to(tl.int32) << 16) \
                        | (tl.load(by + b0 + 3, mask=okl, other=0).to(tl.int32) << 24)
                    tl.atomic_or(err, ((~okl) | (dl != s + size - b0 - 4)).to(tl.int32))
                size = tl.minimum(size, tl.maximum(nbytes - s, 0))
                dec(by + s, lt + tl.load(r + 12), end + f * LMAX, lane + f * LMAX, out + tl.load(r + 13), nl, g * S,
                    S, (g * S + 1) // 2, size, BLOCK=64)

        @jit
        def m_walk(by, cnt, boff, ns, err, nbytes, cmax, g, want):
            """Byte offset of every class part's blob (after its i32 length) from the chain of lengths; the head's
            blob starts at 4. Empty classes have no part (offset of the next part, never read). want >= 0: the parts
            must end exactly there (feat/comp-rans: the frame's body length)."""
            o = 0
            ok = o + 4 <= nbytes
            ln = tl.load(by + o, mask=ok, other=0).to(tl.int32) | (tl.load(by + o + 1, mask=ok, other=0).to(tl.int32) << 8) \
                | (tl.load(by + o + 2, mask=ok, other=0).to(tl.int32) << 16) | (tl.load(by + o + 3, mask=ok, other=0).to(tl.int32) << 24)
            bad = (~ok) | (ln < 0)
            o = 4 + ln
            for c in range(1, cmax + 1):
                k = tl.load(cnt + c)
                tl.store(ns + c - 1, k + (g - k % g) % g)
                ok = (o >= 0) & (o + 4 <= nbytes)
                live = (k > 0) & ok
                ln = tl.load(by + o, mask=live, other=0).to(tl.int32) | (tl.load(by + o + 1, mask=live, other=0).to(tl.int32) << 8) \
                    | (tl.load(by + o + 2, mask=live, other=0).to(tl.int32) << 16) | (tl.load(by + o + 3, mask=live, other=0).to(tl.int32) << 24)
                bad = bad | ((k > 0) & ((~ok) | (ln < 0)))
                tl.store(boff + c - 1, tl.where(live, o + 4, 0))
                o = tl.where(live, o + 4 + ln, o)
            bad = bad | ((want >= 0) & (o != want))
            tl.atomic_or(err, bad.to(tl.int32))

        @jit
        def m_classify(q, cls, head, bc, n, K, h, cmax, Sh, nblk, BLOCK: tl.constexpr, KB: tl.constexpr):
            """_huff_class_ids of BLOCK tokens: class id -> cls (int32) and the head stream's first column; the
            block's count of every class -> bc[c, block]."""
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            k = tl.arange(0, KB)
            mi = i < n
            v = tl.load(q + i[:, None] * K + k[None, :], mask=mi[:, None] & (k[None, :] < K), other=h).to(tl.int32)
            m = tl.sum(tl.abs(v - h), axis=1) + 1
            c = tl.zeros([BLOCK], tl.int32)
            for j in tl.static_range(1, 7):
                c += ((m >= (1 << j)) & (j <= cmax)).to(tl.int32)
            tl.store(cls + i, c, mask=mi)
            tl.store(head + i * Sh, c.to(tl.uint8), mask=mi)
            j8 = tl.arange(0, 8)
            oh = ((c[:, None] == j8[None, :]) & mi[:, None]).to(tl.int32)
            tl.store(bc + j8 * nblk + tl.program_id(0), tl.sum(oh, axis=0), mask=j8 <= cmax)

        @jit
        def m_blockcount(head, hstride, cls, bc, err, n, C1, nblk, BLOCK: tl.constexpr):
            """Class ids from the decoded head bytes (stride hstride) -> cls int32, ids past C1 - 2 = CMAX flagged
            (err) and counted as C1 - 1; bc[c, block] = tokens of class c (< C1 <= 8) among the block's tokens."""
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            c = tl.load(head + i * hstride, mask=i < n, other=0).to(tl.int32)
            tl.atomic_or(err, tl.max(((c > C1 - 2) & (i < n)).to(tl.int32), axis=0))
            c = tl.minimum(c, C1 - 1)
            tl.store(cls + i, c, mask=i < n)
            c = tl.where(i < n, c, -1)
            j8 = tl.arange(0, 8)
            oh = (c[:, None] == j8[None, :]).to(tl.int32)
            tl.store(bc + j8 * nblk + tl.program_id(0), tl.sum(oh, axis=0), mask=j8 < C1)

        @jit
        def m_meta(cnt, ystart, ns, soff, Y, padv, n, K, cmax, g, ybase, nso, KB: tl.constexpr):
            """From the class counts: padded token count and first row of every class stream, the streams' symbol
            offsets and counts (0 ordinary, 1 head, 1 + c class c), and the padding tokens (every code = the class
            offset) after each class's own tokens."""
            k = tl.arange(0, KB)
            tl.store(ns, n)
            tl.store(ns + 1, n)
            tl.store(soff, 0)
            tl.store(soff + 1, nso)
            y = (tl.load(cnt) * 0).to(tl.int64)
            for c in range(1, cmax + 1):
                kc = tl.load(cnt + c)
                pad = (g - kc % g) % g
                tl.store(ystart + c - 1, y)
                tl.store(ns + 1 + c, kc + pad)
                tl.store(soff + 1 + c, ybase + y * K)
                pv = tl.load(padv + c - 1)
                for j in range(0, pad):
                    tl.store(Y + (y + kc + j) * K + k, tl.zeros([KB], tl.uint8) + pv, mask=k < K)
                y += kc + pad

        @jit
        def m_place(q, cls, cum, ystart, Y, delta, n, K, nblk, BLOCK: tl.constexpr, KB: tl.constexpr):
            """Every token of class c >= 1 to row ystart[c] + (its rank among the class's tokens in frame order) of
            the class streams, its codes shifted to the class alphabet (= q[order] of _huff_class_enc)."""
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            k = tl.arange(0, KB)
            c = tl.load(cls + i, mask=i < n, other=0)
            live = (i < n) & (c > 0)
            j8 = tl.arange(0, 8)
            oh = ((c[:, None] == j8[None, :]) & (i < n)[:, None]).to(tl.int32)
            inb = tl.sum(tl.cumsum(oh, axis=0) * oh, axis=1) - 1      # rank among this block's tokens of class c
            rank = tl.load(cum + c * nblk + tl.program_id(0), mask=live, other=0) + inb
            row = tl.load(ystart + c - 1, mask=live, other=0) + rank
            d = tl.load(delta + c, mask=live, other=0).to(tl.int32)
            mk = live[:, None] & (k[None, :] < K)
            v = tl.load(q + i[:, None] * K + k[None, :], mask=mk, other=0).to(tl.int32) + d[:, None]
            tl.store(Y + row[:, None] * K + k[None, :], v.to(tl.uint8), mask=mk)

        @jit
        def m_unplace(cls, cum, sym, q, delta, n, K, nblk, LMAX, g, GW4, h, cmax, BLOCK: tl.constexpr, KB: tl.constexpr):
            """Inverse of m_place on the decoded class streams (k_dec's layout: per stream LMAX lanes of GW4 bytes,
            g tokens of K symbols each): q[token] = symbols - shift, h for class 0."""
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            k = tl.arange(0, KB)
            mi = i < n
            c = tl.load(cls + i, mask=mi, other=0)
            live = mi & (c > 0) & (c <= cmax)
            j8 = tl.arange(0, 8)
            oh = ((c[:, None] == j8[None, :]) & mi[:, None]).to(tl.int32)
            inb = tl.sum(tl.cumsum(oh, axis=0) * oh, axis=1) - 1
            rank = tl.load(cum + c * nblk + tl.program_id(0), mask=live, other=0) + inb
            src = ((c - 1).to(tl.int64) * LMAX + rank // g) * GW4 + (rank % g) * K
            d = tl.load(delta + c, mask=live, other=0).to(tl.int32)
            mk = mi[:, None] & (k[None, :] < K)
            v = tl.load(sym + src[:, None] + k[None, :], mask=live[:, None] & mk, other=0).to(tl.int32) - d[:, None]
            v = tl.where(live[:, None], v, h)
            tl.store(q + i[:, None] * K + k[None, :], v.to(tl.uint8), mask=mk)

        @jit
        def m_scan(bc, cum, cnt, nblk, BLOCK: tl.constexpr):
            """Row c = program_id(0) of bc [C, nblk]: exclusive prefix sum -> cum, total -> cnt[c]."""
            c = tl.program_id(0)
            carry = tl.load(bc + c * nblk) * 0
            for b0 in range(0, nblk, BLOCK):
                b = b0 + tl.arange(0, BLOCK)
                v = tl.load(bc + c * nblk + b, mask=b < nblk, other=0)
                tl.store(cum + c * nblk + b, carry + tl.cumsum(v, axis=0) - v, mask=b < nblk)
                carry += tl.sum(v, axis=0)
            tl.store(cnt + c, carry)

        ks = dict(scan=m_scan, hist=m_hist, len=m_len, codes=m_codes, lanelen=m_lanelen, write=m_write, dtab=m_dtab, lut=m_lut,
                  lanes=m_lanes, dec=m_dec, walk=m_walk, classify=m_classify, meta=m_meta, place=m_place,
                  unplace=m_unplace, blockcount=m_blockcount)
    except Exception as e:
        _huff_fast_note(f"CODEC_HUFF_CLASS_FUSED unavailable on {dev} ({type(e).__name__}: {str(e)[:300]}); "
                        f"using the unfused class coder")
        ks = False
    _HCF_K[key] = ks
    return ks or None


def _hcf_ready(dev, g: int, K: int):
    """The wrapper kernels if the fused path may run for lane group g and K columns on dev, else None. The first
    call per (device, g, K) runs _hcf_selftest; a failure keeps the fused path off for that key (one line either
    way)."""
    ks = _hcf_kernels(dev)
    if ks is None:
        return _hcf_no("fused kernels unavailable on this device")
    key = (torch.cuda.current_device() if dev.index is None else dev.index, g, K)
    ok = _HCF_OK.get(key)
    if ok is None:
        _HCF_OK[key] = True                 # the self-test itself runs the fused path
        try:
            t0 = time.perf_counter()
            ncase = _hcf_selftest(dev, g, K)
            _huff_fast_note(f"CODEC_HUFF_CLASS_FUSED: batched class coder active on {dev} for g={g}, K={K} (self-test "
                            f"of {ncase} frames identical to the unfused coder; {time.perf_counter() - t0:.2f} s with "
                            f"compiling)")
            ok = True
        except Exception as e:
            _huff_fast_note(f"CODEC_HUFF_CLASS_FUSED self-test FAILED on {dev} for g={g}, K={K} ({type(e).__name__}: "
                            f"{str(e)[:300]}); using the unfused class coder")
            ok = False
        _HCF_OK[key] = ok
    return ks if ok else _hcf_no(f"self-test failed for g={g}, K={K}")


def _hcf_selftest(dev, g: int, K: int) -> int:
    """First use per (device, g, K): crafted frames through _hcf_encode / _hcf_decode against _huff_enc +
    _huff_class_enc + the frame rule and _huff_class_dec (8-, 4- and 3-bit codes, with and without the scale
    column, a tie-heavy frame, empty and tiny classes, a frame of more than 65536 tokens, class parts of g - 1 / g /
    g + 1 tokens, lane fields wider than 12 bits). Raises RuntimeError on any difference (explicit checks: they hold
    under python -O)."""
    gen = torch.Generator().manual_seed(0)
    cases = []
    for bits, has_ts in ((8, False), (8, True), (4, True), (3, False)):
        h = 2 ** (bits - 1)
        z = torch.randn(2048, K, generator=gen) * torch.exp2(torch.randn(2048, 1, generator=gen) * 1.5) * (h / 6)
        cases.append((bits, has_ts, (z.round() + h).clamp(0, 2 * h - 1)))
    tie = (torch.arange(1024).view(-1, 1) * (1 + torch.arange(K)).view(1, -1)) % 256
    cases.append((8, False, tie))
    few = torch.full((1024, K), 128)
    few[5, 0], few[700] = 131, 255                          # one class-1 token, one top-class token, rest class 0
    cases.append((8, False, few))
    big = torch.full((66560, K), 128)                       # > 1024 blocks of 64 tokens (the class scan's carry)
    pos = torch.randperm(66560, generator=gen)[:3000]
    big[pos, 0] = 128 + torch.randint(1, 40, (3000,), generator=gen)
    big[-3:, 1] = 255
    cases.append((8, False, big))
    # feat/comp-lanes64: class parts of g - 1, g and g + 1 tokens (classes 1, 2 and the top class; class 0 elsewhere):
    # one lane with 1 padding token, one whole lane, two lanes with g - 1 padding tokens
    ns = max(1024, 4 * g)
    straddle = torch.full((ns, K), 128)
    pos, o = torch.randperm(ns - g, generator=gen), 0      # inside the frame after the trim to whole lanes below
    for v, cnt in ((129, g - 1), (131, g), (200, g + 1)):  # m = 1, 3, 72: classes 1, 2, 6
        straddle[pos[o:o + cnt], 0] = v
        o += cnt
    cases.append((8, False, straddle))
    # ... and a top class whose first 128 tokens carry rare symbols (12-bit codes) and the other 3968 a chain of five
    # symbols with counts 2048 .. 128 (codes of 1..5 bits): from g = 16 on, a lane field wider than 12 bits in both
    # the ordinary and the class streams
    chain = torch.tensor([128] * 2048 + [127] * 1024 + [129] * 512 + [126] * 256 + [130] * 128)
    wide = torch.full((4096, K), 228)                       # channel 0: m >= 100 on every token, all in the top class
    wide[128:, 1:] = chain[torch.argsort(torch.rand(3968, K - 1, generator=gen), 0)]
    wide[:128, 1:] = torch.randint(0, 256, (128, K - 1), generator=gen)
    cases.append((8, False, wide))
    for bits, has_ts, q in cases:
        q = q[:q.shape[0] // g * g].to(torch.uint8).to(dev)
        n = q.shape[0]
        ts = torch.randint(120, 130, (n,), generator=gen).to(torch.uint8).to(dev) if has_ts else None
        cols = ([ts.view(-1, 1)] if has_ts else []) + [q]
        alph = ([256] if has_ts else []) + [2 ** bits] * K
        blob, cbody = _huff_enc(torch.cat(cols, 1), alph, g), _huff_class_enc(q, ts, bits, g)
        plain = (n if has_ts else 0) + (n * K * bits + 7) // 8
        want = 2 if cbody.numel() < min(plain, blob.numel()) else 0 if blob.numel() < plain else 1
        got = _hcf_encode(q, ts, bits, g, torch.cat(cols, 1), plain)
        ref = {0: blob, 1: None, 2: cbody}[want]
        if not (got is not None and got[0] == want and (ref is None) == (got[1] is None) and (
                ref is None or torch.equal(got[1], ref))):
            raise RuntimeError(f"encoder differs (bits {bits}, scale column {has_ts}, n {n}; {_HCF_WHY[0]})")
        r = _hcf_decode(F.pad(cbody, (0, 8)), n, K, bits, has_ts, g)
        if not (r is not None and torch.equal(r[0], q) and (ts is None or torch.equal(r[1], ts))):
            raise RuntimeError(f"decoder differs (bits {bits}, scale column {has_ts}, n {n}; {_HCF_WHY[0]})")
    return len(cases)


def _hcf_layout(n: int, K: int, bits: int, has_ts: bool, g: int, dev):
    """Static per-frame-shape description of the 2 + CMAX streams (nothing here depends on the data)."""
    key = (n, K, bits, has_ts, g, dev)
    if key in _HCF_L:
        return _HCF_L[key]
    import numpy as np
    if not 3 <= bits <= 8:      # uint8 codes, and CMAX + 2 <= 8 class slots in the kernels (tl.arange(0, 8))
        raise ValueError(f"fused class coder: codes of 3..8 bits only, got {bits}")
    h, cmax = 2 ** (bits - 1), bits - 2
    alphs = [([256] if has_ts else []) + [2 ** bits] * K, [cmax + 1] + ([256] if has_ts else [])]
    alphs += [[_huff_class_alph(c, bits)[0]] * K for c in range(1, cmax + 1)]
    lmax = n // g
    rows, metas, ars, o = [], [], [], dict(h=0, ws=0, wsc=0, scr=0, tab=0, hdr=0, meta=0, dt=0, lut=0, out=0)
    sumidx = []
    for alph in alphs:
        S, A = len(alph), max(alph)
        hn = (sum(alph) + 1) // 2
        hw = (hn + 3) // 4
        meta, ar = _huff_const(alph, dev)
        rows.append([S, A, o["h"], o["ws"], o["wsc"], o["scr"], o["tab"], o["hdr"], hw, o["meta"], hn, o["dt"],
                     o["lut"], o["out"], 0, 0])
        sumidx += [o["hdr"] + hw + j for j in range(4)]
        metas.append(meta)
        ars.append(ar)
        o["h"] += S * A
        o["ws"] += 2 * S * A
        o["wsc"] += S * 16 * A
        o["scr"] += S * 16 * 3 * A
        o["tab"] += S * A
        o["hdr"] += hw + 4
        o["meta"] += 2 * S
        o["dt"] += S * (32 + A)
        o["lut"] += 2 * S * 4096
        o["out"] += lmax * ((g * S + 3) // 4)
    So, Sh = len(alphs[0]), len(alphs[1])
    R = 2 * n + 2 * cmax * g          # class rows (<= n + cmax (g - 1)), then distinct rows that are never read
    offs = [_huff_class_alph(c, bits)[1] for c in range(1, cmax + 1)]
    L = dict(alphs=alphs, rows=rows, ars=ars, sizes=o, lmax=lmax, So=So, Sh=Sh, R=R, cmax=cmax, h=h, g=g,
             tb=torch.tensor(rows, dtype=torch.int32, device=dev).view(-1),
             meta=torch.cat(metas), sumidx=torch.tensor(sumidx, dtype=torch.int64, device=dev),
             ybase=n * So + n * Sh,
             # symbol shift per class (index = class, 0 unused): symbol = q + delta
             delta=torch.tensor([0] + [off - h for off in offs] + [0], dtype=torch.int16, device=dev),
             padv=torch.tensor(offs, dtype=torch.uint8, device=dev),
             head_boff=torch.tensor([4], dtype=torch.int64, device=dev),
             head_ns=torch.tensor([n], dtype=torch.int32, device=dev),
             ar_n=torch.arange(n, device=dev), ar_c=torch.arange(cmax + 1, dtype=torch.int32, device=dev),
             ar_c2=torch.arange(cmax + 2, dtype=torch.int32, device=dev),
             ars_np=[ar.numpy().astype(np.int32) for ar in ars])
    _HCF_L[key] = L
    return L


def triton_next_pow2(x: int) -> int:
    return 1 << max(0, (x - 1).bit_length())


def _hcf_rowscan(x: Tensor) -> Tensor:
    """Inclusive int32 prefix sum of every row of x [F, L] through one flat scan (torch's per-row scan of a few
    long rows is several times slower). The flat sums stay below 2^31 (_hcf_encode's size gate)."""
    flat = x.reshape(-1).cumsum(0, dtype=torch.int32).view(x.shape)
    if x.shape[0] == 1:
        return flat
    return flat - torch.cat([flat.new_zeros(1), flat[:-1, -1]]).unsqueeze(1)


def _hcf_choose(csize: int, osize: int, plain: int) -> int:
    """_encode_frame's body rule from the three lengths: class body only when strictly shorter than both others,
    then the Huffman blob when strictly shorter than the plain body, else the plain body."""
    if csize < min(plain, osize):
        return 2
    return 0 if osize < plain else 1


def _hcf_encode(q: Tensor, ts: Tensor, bits: int, g: int, ordinary: Tensor, plain: int):
    """The candidate choice of _encode_frame, byte for byte: q [n, K] uint8, ts [n] uint8 or None, ordinary = the
    flag-0 symbols [n, (1 +) K] (scale byte column first), plain = flag-1 body length -> (flag, body) with body the
    class body (flag 2), the Huffman blob (flag 0) or None (flag 1: the caller writes the plain body). None: this
    frame takes the unfused path (which then gives the same bytes)."""
    n, Kc = q.shape
    dev = q.device
    if dev.type != "cuda":
        return _hcf_no("not a CUDA tensor")
    if dev.index is not None and dev.index != torch.cuda.current_device():
        return _hcf_no("not the current CUDA device")
    if not 3 <= bits <= 8:
        return _hcf_no(f"{bits}-bit codes (the kernels take 3..8)")
    ks = _hcf_ready(dev, g, Kc)
    if ks is None:
        return None
    has_ts = ts is not None
    L = _hcf_layout(n, Kc, bits, has_ts, g, dev)
    if not _huff_fast_fits(n, L["alphs"][0], g) or not _huff_fast_fits(n, L["alphs"][1], g) \
            or 12 * (L["ybase"] + L["R"] * Kc) >= 2 ** 31:
        return _hcf_no(f"frame shape outside the kernels ({n} tokens, g={g})")
    import numpy as np
    cmax, h, R, lmax, So, Sh = L["cmax"], L["h"], L["R"], L["lmax"], L["So"], L["Sh"]
    F_, C1 = 2 + cmax, cmax + 1
    sz = L["sizes"]
    KB = triton_next_pow2(Kc)
    sym = torch.empty(L["ybase"] + R * Kc, dtype=torch.uint8, device=dev)
    sym[:n * So].view(n, So).copy_(ordinary)
    hv = sym[n * So:L["ybase"]].view(n, Sh)
    if has_ts:
        hv[:, 1] = ts.view(-1)
    q = q.contiguous()
    cls = torch.empty(n, dtype=torch.int32, device=dev)
    nblk = (n + 63) // 64
    bc = torch.empty(C1, nblk, dtype=torch.int32, device=dev)
    ks["classify"][(nblk,)](q, cls, hv, bc, n, Kc, h, cmax, Sh, nblk, BLOCK=64, KB=KB)
    cum = torch.empty_like(bc)                                  # tokens of the class in earlier blocks
    cnt = torch.empty(C1, dtype=torch.int32, device=dev)        # tokens per class
    ks["scan"][(C1,)](bc, cum, cnt, nblk, BLOCK=1024)
    ystart = torch.empty(cmax, dtype=torch.int64, device=dev)
    ns = torch.empty(F_, dtype=torch.int32, device=dev)
    soff = torch.empty(F_, dtype=torch.int64, device=dev)
    yv = sym[L["ybase"]:]
    ks["meta"][(1,)](cnt, ystart, ns, soff, yv, L["padv"], n, Kc, cmax, g, L["ybase"], n * So, KB=KB)
    ks["place"][(nblk,)](q, cls, cum, ystart, yv, L["delta"], n, Kc, nblk, BLOCK=64, KB=KB)
    tb, NT = L["tb"], _HCF_NT
    Smax = max(r[0] for r in L["rows"])
    hst = torch.zeros(sz["h"] + C1, dtype=torch.int32, device=dev)
    ks["hist"][((Smax + 7) // 8, (n + 255) // 256, F_)](sym, soff, ns, tb, hst, NT=NT, num_warps=4)
    hst[sz["h"]:].copy_(cnt)
    allh = hst.cpu()                                         # sync 1: the CPU sort fixes the tie order
    cnt_h = allh[sz["h"]:].tolist()
    allh = allh[:sz["h"]].to(torch.int64)
    wsn = np.zeros(sz["ws"], dtype=np.int32)

    def table(f):
        r, ar = L["rows"][f], L["ars_np"][f]
        S, A, ho, wo = r[0], r[1], r[2], r[3]
        srt, perm = allh[ho:ho + S * A].view(S, A).sort(dim=1)          # the very sort of _huff_encode_fast
        out = wsn[wo:wo + 2 * S * A].reshape(S, 2 * A)
        out[:, :A] = srt.numpy()
        np.put_along_axis(out[:, A:], perm.numpy(), ar, axis=1)        # = empty_like(perm).scatter_(1, perm, ar)

    for f in range(F_):
        if f < 2 or cnt_h[f - 1] > 0:                        # an empty class has no part: its tables are unused
            table(f)
    ws = torch.from_numpy(wsn).to(dev)
    scr = torch.empty(sz["scr"], dtype=torch.int32, device=dev)
    wsc = torch.empty(sz["wsc"], dtype=torch.int64, device=dev)
    ks["len"][((Smax * 16 + 63) // 64, 1, F_)](ws, wsc, scr, ns, tb, NT=NT, num_warps=2)
    hdr = torch.zeros(sz["hdr"], dtype=torch.int32, device=dev)
    tab = torch.empty(sz["tab"], dtype=torch.int32, device=dev)
    ks["codes"][(Smax, 1, F_)](ws, scr, tab, hdr, L["meta"], tb, NT=NT, num_warps=1)
    lane = torch.zeros(F_, lmax, dtype=torch.int32, device=dev)
    ks["lanelen"][((lmax + 63) // 64, 1, F_)](sym, soff, ns, tb, tab, lane, hdr, g, lmax, NT=NT, num_warps=2)
    end = _hcf_rowscan(lane)
    summ = hdr[L["sumidx"]].tolist()                         # sync 2: sizes of every stream
    sizes, wts = [], []
    for f in range(F_):
        bad, nbits, mn, top = summ[4 * f:4 * f + 4]
        nf = n if f < 2 else cnt_h[f - 1] + (-cnt_h[f - 1]) % g
        if f >= 2 and nf == 0:
            sizes.append(None)
            wts.append(None)
            continue
        if bad:                         # a table the 16 length-limiting rounds cannot fit: reference coder (old path)
            return _hcf_no(f"stream {f}: no code table within 12 bits after 16 rounds (reference coder)")
        S = L["rows"][f][0]
        base = 12 * g * S - mn
        w = max(1, (top - base).bit_length())
        sizes.append(L["rows"][f][10] + 5 + (nf // g * w + 7) // 8 + (nbits + 7) // 8)
        wts.append((w, base))
    parts = [f for f in range(1, F_) if sizes[f] is not None]
    flag = _hcf_choose(sum(4 + sizes[f] for f in parts), sizes[0], plain)
    if flag == 1:
        return 1, None
    chosen = parts if flag == 2 else [0]
    wt, bo = [], 0
    for f in chosen:
        wt += [f, wts[f][0], wts[f][1], bo]
        bo += (sizes[f] + 3) // 4 + 2
    lens = [sizes[f] for f in chosen]
    meta = torch.tensor(wt + lens, dtype=torch.int32).to(dev)
    buf = torch.zeros(bo, dtype=torch.int32, device=dev)
    ks["write"][((lmax + 63) // 64, 1, len(chosen))](sym, soff, ns, tb, tab, end, lane, hdr, buf, meta, g, lmax,
                                                     NT=NT, num_warps=2)
    bb = buf.view(torch.uint8)
    if flag == 0:
        return 0, bb[:sizes[0]]
    lb = meta[len(wt):].view(torch.uint8)
    out = []
    for i, f in enumerate(chosen):
        o = wt[4 * i + 3] * 4
        out += [lb[4 * i:4 * i + 4], bb[o:o + sizes[f]]]
    return 2, torch.cat(out)


def _hcf_decode(by: Tensor, n: int, K: int, bits: int, has_ts: bool, g: int, exact: bool = False):
    """_huff_class_dec without its per-part host reads -> (q [n, K] uint8, ts [n] uint8 or None), or None when the
    batched path does not apply or a header field is outside what the kernels read (the caller then runs
    _huff_class_dec on the same bytes). One host sync: that check."""
    dev = by.device
    if dev.type != "cuda" or (dev.index is not None and dev.index != torch.cuda.current_device()):
        return _hcf_no("not a CUDA tensor on the current device")
    if not 3 <= bits <= 8:
        return _hcf_no(f"{bits}-bit codes (the kernels take 3..8)")
    ks = _hcf_ready(dev, g, K)
    if ks is None:
        return None
    L = _hcf_layout(n, K, bits, has_ts, g, dev)
    if not _huff_fast_fits(n, L["alphs"][0], g) or not _huff_fast_fits(n, L["alphs"][1], g):
        return _hcf_no(f"frame shape outside the kernels ({n} tokens, g={g})")
    by = by.contiguous()
    nb = by.numel()
    cmax, h, lmax, Sh = L["cmax"], L["h"], L["lmax"], L["Sh"]
    sz, NT = L["sizes"], _HCF_NT
    tbh = L["tb"][NT:2 * NT]
    tbc = L["tb"][2 * NT:]
    err = torch.zeros(1, dtype=torch.int32, device=dev)
    dt = torch.zeros(sz["dt"], dtype=torch.int32, device=dev)     # zeros: tables of absent classes are read, unused
    lt = torch.empty(sz["lut"], dtype=torch.int16, device=dev)
    out = torch.empty(sz["out"], dtype=torch.int32, device=dev)
    wb = torch.zeros(1 + cmax, dtype=torch.int32, device=dev)
    lane = torch.zeros(1 + cmax, lmax, dtype=torch.int32, device=dev)
    meta = L["meta"]
    # the class-id head (stream 1 of the layout: its table offsets are absolute, so the same buffers serve)
    ks["dtab"][(Sh, 1, 1)](by, L["head_boff"], L["head_ns"], tbh, dt, meta, err, nb, NT=NT, num_warps=1)
    ks["lut"][(Sh, 8, 1)](tbh, dt, lt, L["head_ns"], err, NT=NT)
    ks["lanes"][((lmax + 255) // 256, 1, 1)](by, L["head_boff"], L["head_ns"], tbh, lane, wb, err, nb, g, lmax,
                                             12 * g * Sh, NT=NT)
    end = _hcf_rowscan(lane[:1])
    ks["dec"][((lmax + 63) // 64, 1, 1)](by, L["head_boff"], L["head_ns"], tbh, lt, end, lane, wb, out, err, nb, g,
                                         lmax, NT=NT, num_warps=2)
    o1 = L["rows"][1][13]
    gwh = (g * Sh + 3) // 4
    head = out[o1:o1 + lmax * gwh].view(torch.uint8).view(lmax, 4 * gwh)[:, :g * Sh].reshape(n, Sh)
    ts = head[:, 1].clone() if has_ts else None
    C2, nblk = cmax + 2, (n + 63) // 64
    cls = torch.empty(n, dtype=torch.int32, device=dev)
    bc = torch.empty(C2, nblk, dtype=torch.int32, device=dev)
    ks["blockcount"][(nblk,)](head, head.stride(0), cls, bc, err, n, C2, nblk, BLOCK=64)
    cum = torch.empty_like(bc)
    cnt = torch.empty(C2, dtype=torch.int32, device=dev)
    ks["scan"][(C2,)](bc, cum, cnt, nblk, BLOCK=1024)
    padded = torch.empty(cmax, dtype=torch.int32, device=dev)
    boff = torch.empty(cmax, dtype=torch.int64, device=dev)
    ks["walk"][(1,)](by, cnt, boff, padded, err, nb, cmax, g, nb if exact else -1)   # exact: `by` is the body
    lc = lane[1:]
    ks["dtab"][(K, 1, cmax)](by, boff, padded, tbc, dt, meta, err, nb, NT=NT, num_warps=1)
    ks["lut"][(K, 8, cmax)](tbc, dt, lt, padded, err, NT=NT)
    ks["lanes"][((lmax + 255) // 256, 1, cmax)](by, boff, padded, tbc, lc, wb[1:], err, nb, g, lmax, 12 * g * K,
                                                NT=NT)
    endc = _hcf_rowscan(lc)
    ks["dec"][((lmax + 63) // 64, 1, cmax)](by, boff, padded, tbc, lt, endc, lc, wb[1:], out, err, nb, g, lmax,
                                            NT=NT, num_warps=2)
    gw = (g * K + 3) // 4
    o2 = L["rows"][2][13]
    q = torch.empty(n, K, dtype=torch.uint8, device=dev)
    ks["unplace"][(nblk,)](cls, cum, out[o2:].view(torch.uint8), q, L["delta"], n, K, nblk, lmax, g,
                                     4 * gw, h, cmax, BLOCK=64, KB=triton_next_pow2(K))
    if int(err.item()):     # the one sync: a header the kernels must not trust
        _HCF_STATS["declined"] += 1
        return _hcf_no("declined: a header field or a declared part length disagrees with the bytes")
    return q, ts

def _hcf_failed(dev, e: Exception):
    """A fused kernel raised: this device leaves the fused path for good (the caller redoes the frame unfused)."""
    _HCF_K[torch.cuda.current_device() if dev.index is None else dev.index] = False
    _HCF_WHY[0] = f"error {type(e).__name__}: {str(e)[:200]} (fused path now off on this device)"
    _huff_fast_note(f"CODEC_HUFF_CLASS_FUSED switched OFF on {dev} after an error ({type(e).__name__}: {str(e)[:300]}); "
                    f"using the unfused class coder")


def _hcf_count(kind: str, fused: bool):
    """Frame counters; the first fallback of each kind is reported at once on this rank, with its reason."""
    if fused:
        _HCF_STATS[kind] += 1
        return
    _HCF_STATS[kind + "_fallback"] += 1
    if kind not in _HCF_FIRST:
        _HCF_FIRST.add(kind)
        print(f"CODEC_HUFF_CLASS_FUSED rank {_CODEC_STAGE[0]}: first {'encoder' if kind == 'enc' else 'decoder'} "
              f"fallback to the unfused coder: {_HCF_WHY[0]}", flush=True)


def codec_fused_line(where: str) -> str:
    """One line of this rank's cumulative fused-coder frame counts (CODEC_HUFF_CLASS_FUSED)."""
    return (f"CODEC_HUFF_CLASS_FUSED rank {_CODEC_STAGE[0]} {where}: frames " +
            ", ".join(f"{k} {v}" for k, v in _HCF_STATS.items()))


def codec_fused_prewarm(device) -> None:
    """CODEC_HUFF_CLASS_FUSED: compile the fused kernels, run their self-test and code one frame of the real
    message shape on each class-coded leg, before the clock starts (else this happens in tick 1's first backward)."""
    if not (CODEC_ON and CODEC["HUFF_CLASS_FUSED"] and device.type == "cuda"):
        return
    t0 = time.perf_counter()
    K, n = CODEC["K"], CODEC["MSG_ROWS"] * CODEC_T
    dkey = torch.cuda.current_device() if device.index is None else device.index
    done, oks = [], []
    for backward in (True, False):
        if not _huff_class(backward) or _levels(backward):
            continue
        bits, g = _leg(backward)[0], _huff_g(backward)
        if bits is None or not 3 <= bits <= 8 or n % g:
            continue
        has_ts = _tscale(backward)
        gen = torch.Generator().manual_seed(1)
        h = 2 ** (bits - 1)
        q = (torch.randn(n, K, generator=gen) * (h / 8) + h).round().clamp(0, 2 * h - 1).to(torch.uint8).to(device)
        ts = torch.randint(100, 140, (n,), generator=gen).to(torch.uint8).to(device) if has_ts else None
        cols = ([ts.view(-1, 1)] if has_ts else []) + [q]
        plain = (n if has_ts else 0) + (n * K * bits + 7) // 8
        r = _huff_class_frame_fused(q, ts, bits, g, torch.cat(cols, 1), plain)
        body = _huff_class_enc(q, ts, bits, g) if r is None or r[0] != 2 else r[1]
        _huff_class_dec_fused(F.pad(body, (0, 8)), n, K, bits, has_ts, g)
        done.append(("bwd" if backward else "fwd") + f" {bits}-bit")
        oks.append(_HCF_OK.get((dkey, g, K)))
    torch.cuda.synchronize(device)
    ok = bool(oks) and all(oks)
    fast = _huff_fast(device) is not None           # feat/comp-lanes64: both paths' state and each leg's g, one line
    lanes = ", ".join(f"{'bwd' if bw else 'fwd'} g={_huff_g(bw)}" for bw in (False, True) if _huff(bw))  # coded legs
    print(f"CODEC_HUFF_CLASS_FUSED rank {_CODEC_STAGE[0]}: pre-warmed {', '.join(done) or 'nothing'} at {n} tokens "
          f"per frame in {time.perf_counter() - t0:.2f} s; fused path {'ON' if ok else 'OFF'}; lanes "
          f"{lanes or 'none'}; Triton Huffman fast path {'ON' if fast else 'OFF'}", flush=True)


def _huff_class_frame_fused(q: Tensor, ts: Tensor, bits: int, g: int, ordinary: Tensor, plain: int):
    """See _hcf_encode; None = take the unfused path (also after an error, which switches the fused path off)."""
    try:
        return _hcf_encode(q, ts, bits, g, ordinary, plain)
    except Exception as e:
        _hcf_failed(q.device, e)
        return None


def _huff_class_dec_fused(by: Tensor, n: int, K: int, bits: int, has_ts: bool, g: int, exact: bool = False):
    """See _hcf_decode; None = take the unfused path (also after an error, which switches the fused path off).
    exact (feat/comp-rans): `by` is exactly the body; parts that end elsewhere decline the frame."""
    try:
        return _hcf_decode(by, n, K, bits, has_ts, g, exact)
    except Exception as e:
        _hcf_failed(by.device, e)
        return None

# ---- feat/comp-rans: interleaved rANS body (CODEC_ANS, frame body flag 3). Lossless re-coding of the same codes q as
# flags 0 / 1 / 2 (the quantiser, steps, dither and reconstruction are untouched); only `used` shrinks.
# Coder: 32-bit state in [2^16, 2^32), 16-bit renormalisation (at most one word per symbol), probabilities quantised to
# M = 2^12, integer arithmetic only (the same bytes on any device). Lanes are interleaved in groups of 32 that share one
# word stream: at step t the lanes of a group that renormalise read consecutive words in lane order (warp ballot; Giesen
# / DietGPU interleaving). Every lane must end on the encoder's start state 2^16 with every word of its group consumed
# and the decoded codes must match the body's code hash; the decoder checks all three (RuntimeError otherwise: a frame
# it cannot verify is never handed on).
#   Symbols of one stream: Y [S, L] uint8 (step t, lane j), contexts C [S, L]. Main stream of a frame q [n, K]:
#   lanes per channel P (a power of two, n / P >= CODEC_ANS_STEPS), L = K * P, Y[t, k * P + p] = q[t * P + p, k]: a lane
#   codes one channel. Context of a code = ((k if ch) * NC + (class of its token if cls)) * nb + (dither bin if u<nb>),
#   NC = bits - 1 classes of _huff_class_ids, dither bin = floor((u + 1/2) nb) of the frame's own dither (0 without).
#   With cls, the class ids travel first in their own stream: Lc lanes, lane j = tokens j * Sc .. j * Sc + Sc - 1 in
#   order, context = the previous token's class in the lane (0 for its first token).
# Body after the flag byte 3 (little-endian):
#   [u8 mode][u8 cfg = ch | cls << 1 | log2(nb) << 2][u8 log2 P][u8 log2 Lc, 255 = no class stream]
#   [u32 class stream bytes][u32 its table part][u32 main stream bytes][u32 its table part][u32 code hash]
#   modes 1 and 2 (CODEC_ANS_TABLES=prev) add [u32 tag of this frame][u32 tag of the frame whose tables it uses]
#   then the class stream (if any) and the main stream, each [table part][u32 word count per group of 32 lanes]
#   [u32 final state per lane][u16 words, group after group].
#   code hash = sum mod 2^32 over the codes q (row-major, index e) of mix(e, q), recomputed by the decoder from what it
#   decoded (a word error can keep every lane state: a slot shifted by exactly the cumulative frequency between two
#   equal-frequency symbols decodes one wrong code). mix (_ans_hash): x = e * 2654435761 + q * 2246822519 + 374761393,
#   then x ^= x >> 15, x *= 2246822519, x ^= x >> 13, x *= 3266489917, x ^= x >> 16 (uint32): a bijection of x, so a
#   single changed code always changes the hash; not linear in q, so rows exchanging positions change it too (a
#   linear sum of q * (2e + 1) misses two rows with equal sums swapping places).
#   modes 0 and 2, table part = [lo u8 per context][hi u8 per context][nibble count u16 per context][nibbles]: for
#     every context with symbols, its frequencies f(s) for lo <= s < hi as nibble varints (3 value bits, bit 3 =
#     more), low nibble first, contexts in order; f(hi) is M minus the others; an empty context has lo = 1, hi = 0
#     and no nibbles. Every symbol present in the frame has f >= 1. (The counts let the decoder parse every context
#     in parallel.)
#   mode 1, table part = [u32 escape count][escape symbols u8]: tables from the counts of the previous frame of this
#     leg on this link (both ends keep them; smoothed over each context's range +- 2, the last slot of every context is
#     the escape, whose symbol follows in the escape list, in symbol order; the class stream has no escapes: every
#     class keeps f >= 1). The first frame on a link (no state yet) is a mode-2 frame: self-contained (as mode 0)
#     plus its tag, so that it can be the next frame's source. The trainer refuses CODEC_ANS_TABLES=prev at start-up
#     (frames decoded out of order at a validation cut lose their source); tests and the offline bench reach it through
#     CODEC_ANS_PREV_TESTONLY=1 / _ANS_PREV_TESTONLY.
_ANS_PREC = 12
_ANS_M = 1 << _ANS_PREC
_ANS_GROUP = 32
_ANS_K = {}             # CUDA device index -> compiled kernels | False (self-test failed / Triton unavailable)
_ANS_OFF = set()        # (CUDA device index, tokens per frame): rANS switched off for frames of that size after an
                        # error (a frame or the pre-warm); they take the Huffman coder / the torch reference decoder
_ANS_WARM = {}          # CUDA device index -> compiled kernel variants at the end of the pre-warm
_ANS_STATS = dict(enc=0, dec=0, enc_fallback=0, enc_prev=0, dec_prev=0, replay_plain=0, check_ref=0, switched_off=0)
_ANS_CHECKED = [0, 0]   # CODEC_HUFF_CHECK: rANS frames verified per leg (forward, gradient): every 8th of a leg also
                        # by the torch reference decoder
_ANS_FIRST = set()      # fallback reasons already printed on this rank
_ANS_PREV = {}          # mode 1: (backward, "enc") -> (tag, source); (backward, "dec") -> {tag: source}; a source is
                        # (cfg, [counts per stream]) of a decoded / sent frame
_ANS_PREV_KEEP = 8      # receiver keeps the tables of its last 8 frames per leg (a frame decoded twice still finds its source)
_ANS_PREV_TESTONLY = [os.environ.get("CODEC_ANS_PREV_TESTONLY", "") == "1"]   # tests / offline bench only (see above)
_ANS_TAG = [0]
_ans_replay = ContextVar("ans_replay", default=False)   # a re-pack whose bytes are never sent (forward replay): no coding


def _ans(backward: bool) -> bool:
    """CODEC_ANS covers this leg (checked against the frame format at import, codec_check_ans_knobs)."""
    return CODEC["ANS"] in ("both", "bwd" if backward else "fwd") and _huff(backward)


def _ans_cfg(backward: bool) -> tuple:
    """(channel context, class context, dither bins) of a leg from CODEC_ANS_CTX_FWD / _BWD."""
    spec = CODEC["ANS_CTX_BWD" if backward else "ANS_CTX_FWD"]
    toks = [s.strip() for s in spec.split(",") if s.strip()]
    nb = [int(s[1:]) for s in toks if s.startswith("u")]
    assert set(toks) <= {"ch", "cls", "u1", "u2", "u4", "u8"} and len(nb) <= 1, f"CODEC_ANS_CTX: bad context set {spec!r}"
    return "ch" in toks, "cls" in toks, nb[0] if nb else 1


def _ans_lanes(n: int, K: int, steps: int = 0) -> int:
    """Lanes per channel P of the main stream: the smallest power of two dividing n with at most `steps` (default
    CODEC_ANS_STEPS) symbols per lane, n / P <= steps (the largest power of two dividing n if none does), at least
    enough for whole groups of 32 lanes. At 1280: 160 x 1024 tokens -> P = 128 (1280 steps), 256 x 1024 -> P = 256
    (1024 steps). (Before fix round 1: the largest P with n / P >= steps, the same P whenever n / steps is a power of
    two, e.g. 160 rows at 1280 or 640; 256 rows then kept 4096 lanes of 2048 steps.) P travels in the body."""
    st = steps or CODEC["ANS_STEPS"]
    P = 1
    while n % (2 * P) == 0 and n // P > st:
        P *= 2
    while (K * P) % _ANS_GROUP:
        P *= 2
    if n % P:
        raise ValueError(f"rANS: {n} tokens x {K} channels cannot form whole groups of {_ANS_GROUP} lanes")
    return P


def _ans_cls_lanes(n: int) -> int:
    """Lanes of the class-id stream: n / Lc >= 320 tokens per lane, a multiple of 32 dividing n."""
    if n % _ANS_GROUP:
        raise ValueError(f"rANS: {n} tokens cannot form whole groups of {_ANS_GROUP} class lanes")
    Lc = _ANS_GROUP
    while n % (2 * Lc) == 0 and n // (2 * Lc) >= 320:
        Lc *= 2
    return Lc


def _ans_ctx(cls, u, n: int, K: int, P: int, cfg: tuple, NC: int, dev) -> Tensor:
    """Contexts [S, L] int16 of the main stream (layout of _ans_body_enc's Y)."""
    use_ch, use_cls, nb = cfg
    S = n // P
    c = torch.zeros(S, K, P, dtype=torch.int32, device=dev)
    if use_ch:
        c += torch.arange(K, dtype=torch.int32, device=dev).view(1, K, 1) * NC
    if use_cls:
        c += cls.to(torch.int32).view(S, 1, P)
    c *= nb
    if nb > 1 and u is not None:
        c += torch.floor((u.reshape(S, P, K).permute(0, 2, 1) + 0.5) * nb).to(torch.int32).clamp_(0, nb - 1)
    return c.reshape(S, K * P).to(torch.int16)


def _ans_freqs(cnt: Tensor) -> Tensor:
    """Counts [R, A] -> frequencies [R, A] int64 summing to M per non-empty row (0 for an empty row), >= 1 for every
    counted symbol; remainder to the first largest. Integer arithmetic only."""
    c = cnt.long()
    n = c.sum(1, keepdim=True)
    pres = c > 0
    f = torch.where(pres, c * (_ANS_M - pres.sum(1, keepdim=True)) // n.clamp_min(1) + 1, torch.zeros_like(c))
    d = torch.where(n.squeeze(1) > 0, _ANS_M - f.sum(1), torch.zeros_like(n.squeeze(1)))
    f[torch.arange(f.shape[0], device=f.device), f.argmax(1)] += d
    return f


def _ans_prev_freqs(cnt: Tensor, full: bool) -> Tensor:
    """Mode 1: counts [R, A] of the source frame -> frequencies [R, A + 1] (the last column is the escape, f = 1 in
    the last slot): 8 * count + 1 over each context's range +- 2 (full: over the whole alphabet, so nothing escapes),
    normalised to M - 1."""
    R, A = cnt.shape
    c = cnt.long()
    ar = torch.arange(A, device=c.device)
    pres = c > 0
    lo = torch.where(pres, ar, A).amin(1, keepdim=True) - 2
    hi = torch.where(pres, ar, -1).amax(1, keepdim=True) + 2
    if full:
        lo, hi = torch.zeros_like(lo), torch.full_like(hi, A - 1)
    dead = ~pres.any(1, keepdim=True)        # a context the source frame never used: flat over the alphabet
    lo, hi = torch.where(dead, 0, lo), torch.where(dead, A - 1, hi)
    w = torch.where((ar >= lo) & (ar <= hi), 8 * c + 1, torch.zeros_like(c))
    W = w.sum(1, keepdim=True)
    live = w > 0
    f = torch.where(live, w * (_ANS_M - 1 - live.sum(1, keepdim=True)) // W.clamp_min(1) + 1, torch.zeros_like(w))
    d = torch.where(W.squeeze(1) > 0, _ANS_M - 1 - f.sum(1), torch.zeros_like(W.squeeze(1)))
    f[torch.arange(R, device=c.device), f.argmax(1)] += d
    return torch.cat([f, torch.ones(R, 1, dtype=f.dtype, device=f.device)], 1)


def _ans_enc_table(f: Tensor, A: int) -> Tensor:
    """[R, >= A] frequencies -> [R * A] int32 encoder entries (f - 1) | cum << 12; -1 where f = 0 (not codable)."""
    f = f.long()
    cum = f.cumsum(1) - f
    return torch.where(f[:, :A] > 0, (f[:, :A] - 1) | (cum[:, :A] << 12), torch.full_like(f[:, :A], -1)).int().view(-1)


def _ans_lut(f: Tensor) -> Tensor:
    """[R, A'] frequencies (rows summing to M; an empty row is never read) -> decoder LUT [R * M] int32 per (context,
    slot): symbol | (f - 1) << 8 | (slot - cum) << 20."""
    f = f.long()
    R, A = f.shape
    inc = f.cumsum(1)
    slot = torch.arange(_ANS_M, device=f.device).expand(R, _ANS_M).contiguous()
    sym = torch.searchsorted(inc, slot, right=True).clamp_max(A - 1)
    fs = f.gather(1, sym)
    lut = (sym & 255) | (((fs - 1) & 4095) << 8) | (((slot - (inc.gather(1, sym) - fs)) & 4095) << 20)
    return torch.where(lut >= 2 ** 31, lut - 2 ** 32, lut).int().view(-1)


def _ans_hdr_write(f: Tensor):
    """Mode 0 table part of frequencies f [R, A] (rows sum to M or are empty) -> (bytes uint8 of capacity size, byte
    length as a device scalar). No host sync."""
    R, A = f.shape
    dev = f.device
    pres = f > 0
    ar = torch.arange(A, device=dev)
    live = pres.any(1)
    lo = torch.where(live, torch.where(pres, ar, A).amin(1), 1)
    hi = torch.where(live, torch.where(pres, ar, -1).amax(1), 0)
    inr = ((ar >= lo.unsqueeze(1)) & (ar < hi.unsqueeze(1))).view(-1)
    v = torch.where(inr, f.view(-1), 0)
    nn = torch.where(inr, 1 + (v >= 8).long() + (v >= 64).long() + (v >= 512).long(), 0)
    end = nn.cumsum(0)
    pos = end - nn
    cap = 4 * R * A + 2
    nib = torch.zeros(cap + 1, dtype=torch.uint8, device=dev)
    for k in range(4):
        val = ((v >> (3 * k)) & 7) | torch.where(nn > k + 1, 8, 0)
        nib.scatter_(0, torch.where(nn > k, pos + k, cap), val.to(torch.uint8))
    nib = nib[:cap]
    body = nib[0::2] | (nib[1::2] << 4)
    nnc = nn.view(R, A).sum(1).to(torch.int16).view(torch.uint8)
    return torch.cat([lo.to(torch.uint8), hi.to(torch.uint8), nnc, body]), 4 * R + (end[-1] + 1) // 2


def _ans_hdr_read(hdr: Tensor, R: int, A: int):
    """Inverse of _ans_hdr_write (hdr = exactly the table part) -> (f [R, A] int64, error flag device bool)."""
    dev = hdr.device
    lo, hi = hdr[:R].long(), hdr[R:2 * R].long()
    nnc = hdr[2 * R:4 * R].clone().view(torch.int16).long()
    live = lo <= hi
    bad = (~live & ~((lo == 1) & (hi == 0))) | (live & (hi >= A))
    by = hdr[4 * R:].long()
    nib = torch.stack([by & 15, by >> 4], 1).view(-1)
    ar_n = torch.arange(nib.numel(), device=dev)
    term = (nib & 8) == 0
    vid = term.long().cumsum(0) - term.long()
    last = torch.cummax(torch.where(term, ar_n, -1), 0).values
    r = ar_n - torch.cat([last.new_full((1,), -1), last[:-1]]) - 1        # nibble's rank within its value
    ar = torch.arange(A, device=dev)
    inr = ((ar >= lo.unsqueeze(1)) & (ar < hi.unsqueeze(1)) & live.unsqueeze(1)).view(-1)
    V = inr.sum()
    vals = torch.zeros(R * A + 2, dtype=torch.int64, device=dev)
    vals.scatter_add_(0, vid.clamp_max(R * A + 1), (nib & 7) << (3 * r.clamp(0, 3)))
    nterm = term.sum()
    bad = bad.any() | (r > 3).any() | ~((nterm == V) | ((nterm == V + 1) & (nib[-1] == 0) if nib.numel() else False))
    # every context's values end exactly where its nibble count says
    span = torch.where(live, hi - lo, 0).clamp_min(0)
    endpos = torch.zeros(R * A + 2, dtype=torch.int64, device=dev).scatter_(
        0, torch.where(term, vid, R * A + 1).clamp_max(R * A + 1), ar_n + 1)
    cs, cn = span.cumsum(0), nnc.cumsum(0)
    bad = bad | (nnc < 0).any() | (cn[-1] > nib.numel()) | ((span == 0) & (nnc != 0)).any() \
        | ((span > 0) & (endpos[(cs - 1).clamp(0, R * A + 1)] != cn)).any()
    # the declared nibble total accounts for the whole table part: every nibble, or all but a zero pad nibble (the
    # rule of k_hdr, so that both decoders refuse the same table parts)
    nn_ = nib.numel()
    bad = bad | ~((cn[-1] == nn_) | ((cn[-1] == nn_ - 1) & ((nib[-1] == 0) if nn_ else False)))
    f = torch.where(inr, vals[(inr.long().cumsum(0) - inr.long()).clamp_max(R * A + 1)], 0).view(R, A)
    rest = _ANS_M - f.sum(1)
    bad = bad | (live & ((rest < 1) | (rest > _ANS_M))).any()
    f[torch.arange(R, device=dev), hi.clamp(0, A - 1)] += torch.where(live, rest, 0)
    return f, bad


def _ans_build():
    """The fused kernels, defined lazily (Triton is optional). Encoder: k_cls (class ids), k_hist (histogram per
    (context, symbol): per block a sort and one atomic per run), k_tables (one program: frequencies, encoder entries,
    table part), k_enc (one program = one group of 32 lanes = one warp; contexts computed from q, the class ids and
    the dither in place), k_compact (each group's words into the body). Decoder: k_hdr (one program: the table part ->
    frequencies), k_lut (per context: slot -> symbol bytes and the (f - 1) | cum << 12 entries), k_dec (as k_enc)."""
    import triton
    import triton.language as tl

    def jit(fn):        # no specialisation on runtime integers / pointer alignment: one binary per configuration
        # assembly fix: every non-constexpr parameter (the upper-case runtime offsets / counts WO, SO, DO, W, G, ... were
        # specialised on value 1 and divisibility by 16: data-dependent recompiles mid-run, e.g. W % 16 == 0)
        import inspect
        names = [a for a, prm in inspect.signature(fn).parameters.items()
                 if not (prm.annotation is tl.constexpr or str(prm.annotation).endswith("constexpr"))]
        return triton.jit(do_not_specialize=names, do_not_specialize_on_alignment=names)(fn)

    @triton.jit
    def mx(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def warp_rank(flag):
        """(number of set flags in lower lanes, number of set flags) over the 32 lanes of a one-warp program (one
        element per lane): vote.ballot + popc instead of a 5-step shuffle scan. The start-up self-test compares the
        kernels' bytes with the torch reference, so a different element-to-lane mapping would switch them off."""
        return tl.inline_asm_elementwise(
            asm="{ .reg .pred p; .reg .b32 m, lt; setp.ne.s32 p, $2, 0; vote.sync.ballot.b32 m, p, 0xffffffff; "
                "mov.u32 lt, %lanemask_lt; and.b32 lt, lt, m; popc.b32 $0, lt; popc.b32 $1, m; }",
            constraints="=r,=r,r", args=[flag], dtype=(tl.int32, tl.int32), is_pure=True, pack=1)

    @triton.jit
    def ctx_of(k, cl, uu, NC, NB: tl.constexpr, USE_CH: tl.constexpr, USE_CLS: tl.constexpr, HAS_U: tl.constexpr):
        c = k * 0
        if USE_CH:
            c += k * NC
        if USE_CLS:
            c += cl
        c = c * NB
        if HAS_U:
            c += tl.minimum(tl.maximum(tl.floor((uu + 0.5) * NB).to(tl.int32), 0), NB - 1)
        return c

    @triton.jit
    def entry_idx(Y, C, cls, j, t, L, Sc, A, CLS: tl.constexpr):
        """Table index context * A + symbol of lane j at step t (0 for t < 0, never used). Main stream: symbols Y and
        contexts C in lane layout [S, L]; class stream: lane j = tokens j * Sc ..., context = the previous class."""
        tt = j * 0 + t
        ok = tt >= 0
        if CLS:
            i = j * Sc + tt
            s = tl.load(cls + i, mask=ok, other=0).to(tl.int32)
            c = tl.load(cls + i - 1, mask=ok & (tt > 0), other=0).to(tl.int32)
        else:
            i = tt.to(tl.int64) * L + j
            s = tl.load(Y + i, mask=ok, other=0).to(tl.int32)
            c = tl.load(C + i, mask=ok, other=0).to(tl.int32)
        return tl.where(ok, c * A + s, 0)

    @jit
    def k_prep(q, u, cls, Y, C, K, P, L, NC, NB: tl.constexpr, USE_CH: tl.constexpr, USE_CLS: tl.constexpr,
               HAS_U: tl.constexpr, WY: tl.constexpr, PB: tl.constexpr, KP: tl.constexpr):
        """Step t (program 0 index): contexts (and, WY, symbols) of tokens t * P + p, channels k, to the lane layout
        C / Y [S, L] at t * L + k * P + p (lane k * P + p codes channel k)."""
        t = tl.program_id(0)
        p = tl.program_id(1) * PB + tl.arange(0, PB)
        k = tl.arange(0, KP)
        m = (p[:, None] < P) & (k[None, :] < K)
        i = t * P + p
        kk = k[None, :] + p[:, None] * 0
        cl = kk * 0
        uu = tl.zeros((PB, KP), tl.float32)
        if USE_CLS:
            cl = tl.load(cls + i, mask=p < P, other=0).to(tl.int32)[:, None] + kk * 0
        if HAS_U:
            uu = tl.load(u + i[:, None] * K + k[None, :], mask=m, other=0.0)
        o = t.to(tl.int64) * L + k[None, :] * P + p[:, None]
        tl.store(C + o, ctx_of(kk, cl, uu, NC, NB, USE_CH, USE_CLS, HAS_U).to(tl.int16), mask=m)
        if WY:
            tl.store(Y + o, tl.load(q + i[:, None] * K + k[None, :], mask=m, other=0), mask=m)

    @jit
    def k_cls(q, cls, n, K, BITS: tl.constexpr, KP: tl.constexpr, BT: tl.constexpr):
        i = tl.program_id(0) * BT + tl.arange(0, BT)
        k = tl.arange(0, KP)
        m = (i[:, None] < n) & (k[None, :] < K)
        v = tl.load(q + i[:, None] * K + k[None, :], mask=m, other=0).to(tl.int32)
        s = tl.sum(tl.where(m, tl.abs(v - (1 << (BITS - 1))), 0), 1) + 1
        c = tl.zeros((BT,), tl.int32)
        for jj in tl.static_range(1, BITS - 1):
            c += (s >= (1 << jj)).to(tl.int32)
        tl.store(cls + i, c.to(tl.uint8), mask=i < n)

    @jit
    def k_hist(q, u, cls, cnt, hsh, n, K, Sc, NC, A, NB: tl.constexpr, USE_CH: tl.constexpr, USE_CLS: tl.constexpr,
               HAS_U: tl.constexpr, CLS: tl.constexpr, HASH_ONLY: tl.constexpr, BLOCK: tl.constexpr):
        """Histogram per (context, symbol) of a block (sort + one atomic per run); main stream: also the block's part of
        the code hash (wrapping 32-bit sum of mix(e, q), see _ans_hash) added to hsh[0]."""
        e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        if CLS:             # class-id stream: token e, context = the previous token of its lane
            m = e < n
            s = tl.load(cls + e, mask=m, other=0).to(tl.int32)
            idx = tl.load(cls + e - 1, mask=m & (e % Sc != 0), other=0).to(tl.int32) * A + s
        else:
            m = e < n * K
            i = e // K
            k = e - i * K
            s = tl.load(q + e, mask=m, other=0).to(tl.int32)
            u32 = tl.uint32
            x = e.to(u32) * tl.full((BLOCK,), 2654435761, u32) + s.to(u32) * tl.full((BLOCK,), 2246822519, u32) \
                + tl.full((BLOCK,), 374761393, u32)
            x = x ^ (x >> 15)
            x = x * tl.full((BLOCK,), 2246822519, u32)
            x = x ^ (x >> 13)
            x = x * tl.full((BLOCK,), 3266489917, u32)
            x = tl.where(m, x ^ (x >> 16), tl.zeros((BLOCK,), u32))
            tl.atomic_add(hsh + e * 0, tl.sum(x.to(tl.int32, bitcast=True), 0) + e * 0,
                          mask=e == tl.program_id(0) * BLOCK, sem="relaxed")
            cl = k * 0
            uu = tl.zeros((BLOCK,), tl.float32)
            if USE_CLS:
                cl = tl.load(cls + i, mask=m, other=0).to(tl.int32)
            if HAS_U:
                uu = tl.load(u + e, mask=m, other=0.0)
            idx = ctx_of(k, cl, uu, NC, NB, USE_CH, USE_CLS, HAS_U) * A + s
        if not HASH_ONLY:
            srt = tl.sort(tl.where(m, idx, 2147483647))
            ar = tl.arange(0, BLOCK)
            first = (ar == 0) | (srt != tl.gather(srt, tl.maximum(ar - 1, 0), 0))
            last = (ar == BLOCK - 1) | (srt != tl.gather(srt, tl.minimum(ar + 1, BLOCK - 1), 0))
            start = tl.associative_scan(tl.where(first, ar, 0), 0, mx)
            tl.atomic_add(cnt + srt, ar - start + 1, mask=last & (srt != 2147483647), sem="relaxed")

    @jit
    def k_tables(cnt, tab, hdr, scr, nnc, R, A, AP: tl.constexpr):
        """Context pid: _ans_freqs + _ans_enc_table + its lo / hi / nibble count bytes of the table part, its nibbles
        (one byte each) to scr[pid, 0 : 4 A], their number to nnc[pid]."""
        c = tl.program_id(0)
        a = tl.arange(0, AP)
        ma = a < A
        v = tl.load(cnt + c * A + a, mask=ma, other=0).to(tl.int64)
        tot = tl.sum(v, 0)
        pres = v > 0
        f = tl.where(pres, v * (4096 - tl.sum(pres.to(tl.int64), 0)) // tl.maximum(tot, 1) + 1, 0)
        am = tl.argmax(f, 0, tie_break_left=True)
        f = tl.where(a == am, f + tl.where(tot > 0, 4096 - tl.sum(f, 0), 0), f)
        cum = tl.cumsum(f, 0) - f
        tl.store(tab + c * A + a, tl.where(f > 0, (f - 1) | (cum << 12), -1).to(tl.int32), mask=ma)
        live = tot > 0
        lo = tl.where(live, tl.min(tl.where(pres, a, AP), 0), 1)
        hi = tl.where(live, tl.max(tl.where(pres, a, -1), 0), 0)
        inr = (a >= lo) & (a < hi)
        val = tl.where(inr, f, 0).to(tl.int32)
        nn = tl.where(inr, 1 + (val >= 8).to(tl.int32) + (val >= 64).to(tl.int32) + (val >= 512).to(tl.int32), 0)
        pos = tl.cumsum(nn, 0) - nn
        for kk in tl.static_range(4):
            tl.store(scr + c * 4 * A + pos + kk, (((val >> (3 * kk)) & 7) | tl.where(nn > kk + 1, 8, 0)).to(tl.uint8),
                     mask=nn > kk)
        tn = tl.sum(nn, 0)
        hv = tl.where(a == 0, lo, tl.where(a == 1, hi, tl.where(a == 2, tn & 255, tn >> 8)))
        tl.store(hdr + tl.where(a == 0, c, tl.where(a == 1, R + c, 2 * R + 2 * c + a - 2)), hv.to(tl.uint8), mask=a < 4)
        tl.store(nnc + c + a, tn + a * 0, mask=a == 0)

    @jit
    def k_nibs(scr, nnc, nib, meta, R, A, MI, RP: tl.constexpr, CB: tl.constexpr):
        """Context pid's nibbles to their place in the table part's nibble sequence; the last program also writes the
        total count (meta[MI]) and the zero pad nibble of an odd count."""
        c = tl.program_id(0)
        g = tl.arange(0, RP)
        cn = tl.load(nnc + g, mask=g < R, other=0)
        off = tl.sum(tl.where(g < c, cn, 0), 0)
        n = tl.sum(tl.where(g == c, cn, 0), 0)
        w = tl.arange(0, CB)
        for s0 in range(0, 4 * A, CB):
            m = s0 + w < n
            tl.store(nib + off + s0 + w, tl.load(scr + c * 4 * A + s0 + w, mask=m, other=0), mask=m)
        tot = tl.sum(cn, 0)
        last = c == R - 1
        tl.store(nib + tot + w, tl.zeros((CB,), tl.uint8), mask=(w == 0) & last)
        tl.store(meta + MI + w, tot + w * 0, mask=(w == 0) & last)

    @jit
    def k_enc(Y, C, cls, tab, buf, escf, meta, states, S, L, Sc, CAP, A, WO, CLS: tl.constexpr, ESC: tl.constexpr,
              B: tl.constexpr):
        # reverse pass; the group's words are written backward from the end of its region [pid * CAP, (pid + 1) * CAP)
        # so that they lie in decoder order (step ascending, lanes ascending within a step) at its end
        pid = tl.program_id(0)
        j = pid * B + tl.arange(0, B)
        x = tl.full((B,), 65536, tl.uint32)
        gp = pid * 0 + CAP
        base = pid.to(tl.int64) * CAP
        bad = tl.zeros((B,), tl.int32)
        # software pipeline (inputs do not depend on the state): entry of step t, table index of step t - 1
        e = tl.load(tab + entry_idx(Y, C, cls, j, S - 1, L, Sc, A, CLS))
        ix = entry_idx(Y, C, cls, j, S - 2, L, Sc, A, CLS)
        for tt in range(S):
            t = S - 1 - tt
            en = tl.load(tab + ix)
            ix = entry_idx(Y, C, cls, j, t - 2, L, Sc, A, CLS)
            if ESC:
                tl.store(escf + t.to(tl.int64) * L + j, (e < 0).to(tl.int8))
                e = tl.where(e < 0, 4095 << 12, e)          # the escape: f = 1 in slot M - 1
            else:
                bad |= (e < 0).to(tl.int32)                 # a symbol without a frequency (never in a valid frame)
            f = ((e & 4095) + 1).to(tl.uint32)
            emit = (x >> 20) >= f
            rk, ne = warp_rank(emit.to(tl.int32))
            gp -= tl.max(ne, 0)
            tl.store(buf + base + gp + rk, (x & 65535).to(tl.uint16).to(tl.int16, bitcast=True), mask=emit)
            x = tl.where(emit, x >> 16, x)
            x = ((x // f) << 12) + (x % f) + ((e >> 12) & 4095).to(tl.uint32)
            e = en
        tl.store(states + j, x.to(tl.int32, bitcast=True))
        tl.store(meta + WO + pid + j * 0, CAP - gp + j * 0, mask=j == pid * B)
        tl.atomic_or(meta + 2 + j * 0, bad, mask=bad != 0)

    @jit
    def k_compact(buf, meta, out, CAP, WO, G, outoff, GP2: tl.constexpr, CB: tl.constexpr):
        """group pid's words (the last cnt of its region) to out[outoff + 2 * (words of the groups before) ...]."""
        pid = tl.program_id(0)
        g = tl.arange(0, GP2)
        wc = tl.load(meta + WO + g, mask=g < G, other=0)
        off = tl.sum(tl.where(g < pid, wc, 0), 0)
        cnt = tl.sum(tl.where(g == pid, wc, 0), 0)
        for s0 in range(0, cnt, CB):
            w = s0 + tl.arange(0, CB)
            m = w < cnt
            v = tl.load(buf + pid.to(tl.int64) * CAP + CAP - cnt + w, mask=m, other=0).to(tl.int32) & 65535
            o = outoff + 2 * (off + w).to(tl.int64)
            tl.store(out + o, (v & 255).to(tl.uint8), mask=m)
            tl.store(out + o + 1, (v >> 8).to(tl.uint8), mask=m)

    @jit
    def k_hdr(by, ho, hn, f, meta, R, A, WIN: tl.constexpr, RP: tl.constexpr):
        """Context pid of a mode-0 table part by[ho : ho + hn] -> its row of f [R, A] (zeroed before); any malformed
        field sets meta[0]."""
        c = tl.program_id(0)
        w = tl.arange(0, WIN)
        g = tl.arange(0, RP)
        cn = (tl.load(by + ho + 2 * R + 2 * g, mask=g < R, other=0).to(tl.int32) |
              (tl.load(by + ho + 2 * R + 2 * g + 1, mask=g < R, other=0).to(tl.int32) << 8))
        off = tl.sum(tl.where(g < c, cn, 0), 0)
        nc = tl.sum(tl.where(g == c, cn, 0), 0)
        tot = tl.sum(cn, 0)
        nnib = 2 * (hn - 4 * R)
        lo = tl.load(by + ho + c).to(tl.int32)
        hi = tl.load(by + ho + R + c).to(tl.int32)
        live = lo <= hi
        bad = ((~live & ~((lo == 1) & (hi == 0))) | (live & (hi >= A)) | (nc > WIN) | (tot > nnib)).to(tl.int32)
        span = tl.where(live & (hi < A), hi - lo, 0)
        pos = off + w
        inb = (w < nc) & (pos < nnib)
        nib = (tl.load(by + ho + 4 * R + (pos >> 1), mask=inb, other=0).to(tl.int32) >> (4 * (pos & 1))) & 15
        term = ((nib & 8) == 0) & inb
        ti = term.to(tl.int32)
        vid = tl.cumsum(ti, 0) - ti
        lastt = tl.associative_scan(tl.where(term, w, -1), 0, mx)
        r = w - tl.where(w == 0, -1, tl.gather(lastt, tl.maximum(w - 1, 0), 0)) - 1   # rank within its value
        use = term & (vid < span)
        n1 = tl.gather(nib, tl.maximum(w - 1, 0), 0) & 7
        n2 = tl.gather(nib, tl.maximum(w - 2, 0), 0) & 7
        n3 = tl.gather(nib, tl.maximum(w - 3, 0), 0) & 7
        rr = tl.minimum(r, 3)
        val = ((nib & 7) << (3 * rr)) + tl.where(rr >= 1, n1 << tl.maximum(3 * rr - 3, 0), 0) + \
            tl.where(rr >= 2, n2 << tl.maximum(3 * rr - 6, 0), 0) + tl.where(rr >= 3, n3, 0)
        bad |= tl.max((use & (r > 3)).to(tl.int32), 0)
        tl.store(f + c * A + lo + vid, val, mask=use)
        rest = 4096 - tl.sum(tl.where(use, val, 0), 0)
        used = tl.where(span > 0, tl.max(tl.where(use, w, -1), 0) + 1, 0)
        ok = (tl.sum(use.to(tl.int32), 0) == span) & (used == nc) & (~live | ((hi < A) & (rest >= 1)))
        bad |= (~ok).to(tl.int32)
        tl.store(f + c * A + hi + w * 0, rest + w * 0, mask=(w == 0) & ok & live)
        lastn = (tl.load(by + ho + 4 * R + ((nnib - 1) >> 1) + w * 0, mask=(w == 0) & (nnib > 0), other=0).to(tl.int32)
                 >> 4) & 15
        bad |= tl.max(((w == 0) & (c == 0) & ~((tot == nnib) | ((tot == nnib - 1) & (lastn == 0)))).to(tl.int32), 0)
        tl.atomic_or(meta + w * 0, bad + w * 0, mask=(w == 0) & (bad != 0))

    @jit
    def k_lut(f, FS, A, lut8, dtab, cbuf, AP: tl.constexpr, LG: tl.constexpr, MS: tl.constexpr):
        """Context pid of frequencies f [R, FS] -> lut8[pid, slot] = the symbol owning the slot (clamped to A - 1),
        dtab[pid, s] = (f - 1) | cum << 12 (-1 where f = 0)."""
        c = tl.program_id(0)
        a = tl.arange(0, AP)
        fv = tl.load(f + c * FS + a, mask=a < FS, other=0)
        inc = tl.cumsum(fv, 0)
        tl.store(dtab + c * A + a, tl.where(fv > 0, (fv - 1) | ((inc - fv) << 12), -1), mask=a < A)
        tl.store(cbuf + c * AP + a, tl.where(a < FS, inc, 1 << 30))
        tl.debug_barrier()
        for s0 in range(0, 4096, MS):
            slot = s0 + tl.arange(0, MS)
            lo = tl.zeros((MS,), tl.int32)
            hi = tl.full((MS,), AP, tl.int32)
            for _ in tl.static_range(LG):                   # first index with inclusive cum > slot
                mid = (lo + hi) // 2
                go = tl.load(cbuf + c * AP + tl.minimum(mid, AP - 1)) <= slot
                act = lo < hi
                lo = tl.where(act & go, mid + 1, lo)
                hi = tl.where(act & ~go, mid, hi)
            tl.store(lut8 + c * 4096 + slot, tl.minimum(lo, A - 1).to(tl.uint8))

    @triton.jit
    def le32(by, o, mask):
        b0 = tl.load(by + o, mask=mask, other=0).to(tl.uint32)
        b1 = tl.load(by + o + 1, mask=mask, other=0).to(tl.uint32)
        b2 = tl.load(by + o + 2, mask=mask, other=0).to(tl.uint32)
        b3 = tl.load(by + o + 3, mask=mask, other=0).to(tl.uint32)
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)

    @triton.jit
    def dec_ctx(C, j, t, S, L, CLS: tl.constexpr):
        """Main stream: the context of lane j at step t (lane layout; 0 past the last step)."""
        c = j * 0
        if not CLS:
            tt = j * 0 + t
            c = tl.load(C + tt.to(tl.int64) * L + j, mask=tt < S, other=0).to(tl.int32)
        return c

    @jit
    def k_dec(by, wo, so, dofs, nw, G, lut8, dtab, C, cls, out, escf, meta, K, P, Sc, S, L, A, R, CLS: tl.constexpr,
              ESC: tl.constexpr, B: tl.constexpr, GP2: tl.constexpr):
        """Stream at by: word counts (u32 x G) at wo, states (u32 x L) at so, words (u16 x nw) at dofs."""
        pid = tl.program_id(0)
        j = pid * B + tl.arange(0, B)
        k = j // P
        p = j - k * P
        g = tl.arange(0, GP2)
        wc = le32(by, wo + 4 * g, g < G).to(tl.int32)
        gp = tl.sum(tl.where(g < pid, wc, 0), 0)
        ge = gp + tl.sum(tl.where(g == pid, wc, 0), 0)
        bad = ((tl.sum(wc, 0) != nw) | (tl.max(((g < G) & (wc < 0)).to(tl.int32), 0) != 0) | (ge > nw)).to(tl.int32) + j * 0
        gp = tl.minimum(tl.maximum(gp, 0), nw)
        ge = tl.minimum(tl.maximum(ge, gp), nw)
        x = le32(by, so + 4 * j, j >= 0)
        bad |= (x < 65536).to(tl.int32)
        prev = j * 0
        cn = dec_ctx(C, j, 0, S, L, CLS)
        for t in range(S):
            if CLS:
                i = j * Sc + t
                c = prev
            else:
                i = t * P + p
                c = cn
                cn = dec_ctx(C, j, t + 1, S, L, CLS)   # prefetch
            bad |= ((c < 0) | (c >= R)).to(tl.int32)
            c = tl.minimum(tl.maximum(c, 0), R - 1)
            slot = x & 4095
            sym = tl.load(lut8 + c * 4096 + slot.to(tl.int32)).to(tl.int32)
            e = tl.load(dtab + c * A + sym)
            f = ((e & 4095) + 1).to(tl.uint32)
            cum = ((e >> 12) & 4095).to(tl.uint32)
            if ESC:
                isesc = slot == 4095
                tl.store(escf + t.to(tl.int64) * L + j, isesc.to(tl.int8))
                f = tl.where(isesc, 1, f)
                cum = tl.where(isesc, 4095, cum)
            x = f * (x >> 12) + slot - cum
            need = x < 65536
            rk, ni = warp_rank(need.to(tl.int32))
            pos = gp + rk
            rd = need & (pos < ge)
            o = dofs + 2 * pos.to(tl.int64)
            w = tl.load(by + o, mask=rd, other=0).to(tl.uint32) | (tl.load(by + o + 1, mask=rd, other=0).to(tl.uint32) << 8)
            x = tl.where(need, (x << 16) | w, x)
            gp += tl.max(ni, 0)
            if CLS:
                tl.store(cls + i, sym.to(tl.uint8))
            else:
                tl.store(out + i * K + k, sym.to(tl.uint8))
            prev = sym
        bad |= ((x != 65536) | (gp != ge)).to(tl.int32)
        tl.atomic_or(meta + j * 0, bad, mask=bad != 0)

    return dict(cls=k_cls, hist=k_hist, prep=k_prep, tables=k_tables, nibs=k_nibs, enc=k_enc, compact=k_compact,
                hdr=k_hdr, lut=k_lut, dec=k_dec)


def _ans_ref_enc(Y: Tensor, C: Tensor, tab: Tensor, A: int, esc: bool):
    """Torch reference coder (any device, int64; the oracle of the Triton path): -> (word counts [G] int32, final
    states [L] int32, words int16 in stream order, escape flags [S, L] (esc) or None, error flag). Sequential over the
    S steps, vectorised over lanes."""
    S, L = Y.shape
    G = L // _ANS_GROUP
    e_all = tab.long()[C.long() * A + Y.long()]
    escf = (e_all < 0) if esc else None
    if esc:
        e_all = torch.where(e_all < 0, 4095 << 12, e_all)
    bad = (e_all < 0).any()
    x = torch.full((L,), 65536, dtype=torch.int64, device=Y.device)
    words = torch.zeros(S, L, dtype=torch.int64, device=Y.device)
    emits = torch.zeros(S, L, dtype=torch.bool, device=Y.device)
    for t in range(S - 1, -1, -1):
        f, cs = (e_all[t] & 4095) + 1, (e_all[t] >> 12) & 4095
        emit = (x >> 20) >= f
        words[t], emits[t] = x & 65535, emit
        x = torch.where(emit, x >> 16, x)
        x = ((x // f) << 12) + x % f + cs
    wg = words.view(S, G, _ANS_GROUP).permute(1, 0, 2).reshape(G, -1)
    eg = emits.view(S, G, _ANS_GROUP).permute(1, 0, 2).reshape(G, -1)
    st = wg[eg]
    return (eg.sum(1).int(), torch.where(x >= 2 ** 31, x - 2 ** 32, x).int(),
            torch.where(st >= 2 ** 15, st - 2 ** 16, st).to(torch.int16), escf, bad)


def _ans_ref_dec(words: Tensor, goff: Tensor, states: Tensor, C, lut: Tensor, S: int, L: int, nctx: int, esc: bool):
    """Torch reference decoder -> (Y [S, L] uint8, escape flags [S, L] bool or None, error flag)."""
    dev = states.device
    G = L // _ANS_GROUP
    x = states.long() & 0xFFFFFFFF
    gp, ge = goff[:-1].long().clone(), goff[1:].long()
    W = words.numel()
    wl = words.long() & 0xFFFF
    lt = lut.long() & 0xFFFFFFFF
    out = torch.zeros(S, L, dtype=torch.uint8, device=dev)
    fl = torch.zeros(S, L, dtype=torch.bool, device=dev) if esc else None
    prev = torch.zeros(L, dtype=torch.int64, device=dev)
    bad = (x < 65536).any()
    for t in range(S):
        c = prev if C is None else C[t].long()
        bad = bad | ((c < 0) | (c >= nctx)).any()
        slot = x & 4095
        e = lt[c.clamp(0, nctx - 1) * 4096 + slot]
        sym = e & 255
        x = (((e >> 8) & 4095) + 1) * (x >> 12) + ((e >> 20) & 4095)
        need = (x < 65536).view(G, _ANS_GROUP)
        ni = need.long()
        pos = gp.unsqueeze(1) + ni.cumsum(1) - ni
        w = torch.where(need & (pos < ge.unsqueeze(1)), wl[pos.clamp(0, max(W - 1, 0))] if W else 0, 0)
        x = torch.where(need.view(-1), (x << 16) | w.view(-1), x)
        gp += ni.sum(1)
        out[t] = sym.to(torch.uint8)
        if esc:
            fl[t] = slot == 4095
        prev = sym
    bad = bad | (x != 65536).any() | (gp != ge).any()
    return out, fl, bad


def _ans_kernels(dev, n: int = None):
    """Compiled kernels if the Triton path may run on `dev` (after its start-up self-test; for frames of n tokens:
    unless an error switched them off for that size, _ans_switch_off), else None. The self-test's verdict is per
    device (its battery does not depend on the message size)."""
    if dev.type != "cuda":
        return None
    key = torch.cuda.current_device() if dev.index is None else dev.index
    if key != torch.cuda.current_device() or (key, n) in _ANS_OFF:
        return None
    Kn = _ANS_K.get(key)
    if Kn is None:
        try:
            t0 = time.perf_counter()
            Kn = _ans_build()
            ncase = _ans_selftest(dev, Kn)
            _huff_fast_note(f"CODEC_ANS: Triton rANS kernels active on {dev} (self-test of {ncase} frames passed: "
                            f"bytes equal to the torch reference, round trips exact; {time.perf_counter() - t0:.2f} s)")
        except Exception as e:
            _huff_fast_note(f"CODEC_ANS: Triton rANS kernels unavailable on {dev} ({type(e).__name__}: {str(e)[:300]}); "
                            f"frames take the Huffman coder (counted as fallbacks)")
            Kn = False
        _ANS_K[key] = Kn
    return Kn or None


def _ans_switch_off(dev, n: int, e: Exception, where: str):
    """An error of the rANS path after the self-test (a frame's encoder, the pre-warm): rANS off for frames of n
    tokens on this device (they take the Huffman coder; incoming flag-3 frames of that size the torch reference
    decoder), counted (switched_off) and printed at once; other frame sizes keep their state."""
    key = torch.cuda.current_device() if dev.index is None else dev.index
    _ANS_OFF.add((key, n))
    _ANS_STATS["switched_off"] += 1
    _huff_fast_note(f"CODEC_ANS rank {_CODEC_STAGE[0]}: {where} error ({type(e).__name__}: {str(e)[:300]}); rANS "
                    f"switched OFF on {dev} for {n}-token frames, they take the Huffman coder")


def _ans_variants(Kn) -> int:
    """Compiled binaries of the rANS kernels in this process (every specialisation on every device; -1 if this
    Triton keeps them elsewhere)."""
    try:
        return sum(len(c[0]) for f in Kn.values() for c in f.device_caches.values())
    except Exception:
        return -1


def _ans_geom(n: int, K: int, bits: int, cfg: tuple, P: int):
    """(A, NC, S, L, G, R, Lc, Sc, Gc) of a frame: alphabet, classes, main stream steps / lanes / groups / contexts,
    class stream lanes / steps / groups (0 without the class context)."""
    use_ch, use_cls, nb = cfg
    A, NC = 2 ** bits, (bits - 1) if use_cls else 1
    S, L = n // P, K * P
    Lc = _ans_cls_lanes(n) if use_cls else 0
    return A, NC, S, L, L // _ANS_GROUP, (K if use_ch else 1) * NC * nb, Lc, (n // Lc if Lc else 0), Lc // _ANS_GROUP


def _ans_head(mode: int, cfg: tuple, P: int, Lc: int, dirw: list, dev) -> Tensor:
    use_ch, use_cls, nb = cfg
    head = [mode, int(use_ch) | int(use_cls) << 1 | (nb.bit_length() - 1) << 2, P.bit_length() - 1,
            (Lc.bit_length() - 1) if use_cls else 255]
    return torch.cat([torch.tensor(head, dtype=torch.uint8),
                      torch.tensor(dirw, dtype=torch.int64).to(torch.int32).view(torch.uint8)]).to(dev)


def _ans_ref_body_enc(q: Tensor, u, bits: int, cfg: tuple, prev, tags, P: int):
    """The torch reference encoder of a body (CPU or GPU, slow): same bytes as _ans_fast_body_enc."""
    n, K = q.shape
    use_ch, use_cls, nb = cfg
    A, NC, S, L, G, R, Lc, Sc, Gc = _ans_geom(n, K, bits, cfg, P)
    dev = q.device
    Y = q.view(S, P, K).permute(0, 2, 1).reshape(S, L).contiguous()
    cls = _huff_class_ids(q, bits) if use_cls else None
    streams = []
    if use_cls:
        Yc = cls.to(torch.uint8).view(Lc, Sc).T.contiguous()
        Cc = torch.cat([torch.zeros(1, Lc, dtype=torch.uint8, device=dev), Yc[:-1]]).to(torch.int16)
        streams.append((Yc, Cc, NC, NC, prev[0] if prev is not None else None, True))
    streams.append((Y, _ans_ctx(cls, u, n, K, P, cfg, NC, dev), R, A, prev[-1] if prev is not None else None, False))
    pieces, lens, cnts = [], [], []
    for Ys, Cs, Rs, As, pv, full in streams:
        cnt = _ans_counts(Ys, Cs, Rs, As)
        cnts.append(cnt)
        if pv is None:
            f = _ans_freqs(cnt)
            hdr, hnb = _ans_hdr_write(f)
            tabp = hdr[:int(hnb)]
        else:
            f = _ans_prev_freqs(pv, full)
        tab = _ans_enc_table(f, As)
        wc, states, words, escf, bad = _ans_ref_enc(Ys, Cs, tab, As, pv is not None)
        if bool(bad):
            raise RuntimeError("rANS encoder: a symbol without a frequency in its context table")
        if pv is not None:
            ev = Ys[escf]
            tabp = torch.cat([_i32(ev.numel(), dev), ev.to(torch.uint8)])
        ps = [tabp, wc.view(torch.uint8), states.view(torch.uint8), words.view(torch.uint8)]
        pieces += ps
        lens.append((sum(x.numel() for x in ps), tabp.numel()))
    if not use_cls:
        lens = [(0, 0)] + lens
    mode = 1 if prev is not None else 0 if tags is None else 2
    h = _ans_hash(q)
    dirw = [lens[0][0], lens[0][1], lens[1][0], lens[1][1], h - (1 << 32) if h >= 1 << 31 else h] + \
        (list(tags) if tags is not None else [])
    return torch.cat([_ans_head(mode, cfg, P, Lc, dirw, dev)] + pieces), cnts


def _ans_fast_body_enc(q: Tensor, u, bits: int, cfg: tuple, Kn, prev, tags, P: int):
    """The body through the fused kernels: one host sync (table-part lengths, word counts, error flag)."""
    n, K = q.shape
    use_ch, use_cls, nb = cfg
    A, NC, S, L, G, R, Lc, Sc, Gc = _ans_geom(n, K, bits, cfg, P)
    dev = q.device
    has_u = u is not None and nb > 1
    q = q.contiguous()
    uu = u.contiguous() if has_u else torch.zeros(1, dtype=torch.float32, device=dev)
    cls = torch.empty(n, dtype=torch.uint8, device=dev) if use_cls else q
    if use_cls:
        Kn["cls"][(triton_cdiv(n, 64),)](q, cls, n, K, BITS=bits, KP=triton_next_pow2(K), BT=64, num_warps=4)
    meta = torch.zeros(4 + Gc + G, dtype=torch.int32, device=dev)      # [NN cls, NN main, error, hash, word counts]
    cnt = torch.zeros(R * A + NC * NC, dtype=torch.int32, device=dev)
    flags = dict(NB=nb, USE_CH=use_ch, USE_CLS=use_cls, HAS_U=has_u)
    Kn["hist"][(triton_cdiv(n * K, 1024),)](q, uu, cls, cnt, meta[3:], n, K, max(Sc, 1), NC, A, CLS=False,
                                             HASH_ONLY=False, BLOCK=1024, num_warps=4, **flags)
    if use_cls:
        Kn["hist"][(triton_cdiv(n, 1024),)](q, uu, cls, cnt[R * A:], meta[3:], n, K, Sc, NC, NC, NB=1, USE_CH=False,
                                             USE_CLS=True, HAS_U=False, CLS=True, HASH_ONLY=False, BLOCK=1024,
                                             num_warps=4)
    PB = min(triton_next_pow2(P), 128)
    Yl = torch.empty(S * L, dtype=torch.uint8, device=dev)        # symbols and contexts in lane layout [S, L]
    Cl = torch.empty(S * L, dtype=torch.int16, device=dev)
    Kn["prep"][(S, triton_cdiv(P, PB))](q, uu, cls, Yl, Cl, K, P, L, NC, WY=True, PB=PB, KP=triton_next_pow2(K),
                                        num_warps=4, **flags)
    # streams in body order: (class stream), main stream
    sp = ([dict(R=NC, A=NC, co=R * A, S=Sc, L=Lc, G=Gc, P=1, CLS=True, mi=0, wo=4, pv=prev[0] if prev else None,
                full=True)] if use_cls else []) + \
        [dict(R=R, A=A, co=0, S=S, L=L, G=G, P=P, CLS=False, mi=1, wo=4 + Gc, pv=prev[-1] if prev else None,
              full=False)]
    for s in sp:
        s["cnt"] = cnt[s["co"]:s["co"] + s["R"] * s["A"]]
        if s["pv"] is None:
            s["tab"] = torch.empty(s["R"] * s["A"], dtype=torch.int32, device=dev)
            s["hdr"] = torch.empty(4 * s["R"], dtype=torch.uint8, device=dev)
            s["nib"] = torch.empty(4 * s["R"] * s["A"] + 2, dtype=torch.uint8, device=dev)
            scr = torch.empty(4 * s["R"] * s["A"], dtype=torch.uint8, device=dev)
            nnc = torch.empty(s["R"], dtype=torch.int32, device=dev)
            Kn["tables"][(s["R"],)](s["cnt"], s["tab"], s["hdr"], scr, nnc, s["R"], s["A"],
                                    AP=max(16, triton_next_pow2(s["A"])), num_warps=4)
            Kn["nibs"][(s["R"],)](scr, nnc, s["nib"], meta, s["R"], s["A"], s["mi"],
                                  RP=max(16, triton_next_pow2(s["R"])), CB=256, num_warps=4)
        else:
            s["tab"] = _ans_enc_table(_ans_prev_freqs(s["pv"], s["full"]), s["A"])
        s["buf"] = torch.empty(s["S"] * s["L"], dtype=torch.int16, device=dev)
        s["st"] = torch.empty(s["L"], dtype=torch.int32, device=dev)
        s["escf"] = torch.empty(s["S"] * s["L"], dtype=torch.int8, device=dev) if s["pv"] is not None else meta
        Kn["enc"][(s["G"],)](Yl, Cl, cls, s["tab"], s["buf"], s["escf"], meta, s["st"], s["S"], s["L"], max(Sc, 1),
                             s["S"] * _ANS_GROUP, s["A"], s["wo"], CLS=s["CLS"], ESC=s["pv"] is not None, B=_ANS_GROUP,
                             num_warps=1)
    m = meta.tolist()                         # the one host sync
    if m[2]:
        raise RuntimeError("rANS encoder: a symbol without a frequency in its context table")
    lens = []
    for s in sp:
        s["wc"] = m[s["wo"]:s["wo"] + s["G"]]
        if s["pv"] is None:
            nn = m[s["mi"]]
            s["tp"] = [s["hdr"], s["nib"][0:nn + nn % 2:2] | (s["nib"][1:nn + nn % 2:2] << 4)]
        else:                                 # escaped symbols in stream order (mode 1 only: one more sync)
            pos = s["escf"].view(-1).nonzero().view(-1)
            t, j = pos // s["L"], pos % s["L"]
            ev = cls[j * Sc + t] if s["CLS"] else q[t * P + j % P, j // P]
            s["tp"] = [_i32(ev.numel(), dev), ev.to(torch.uint8)]
        hn = sum(x.numel() for x in s["tp"])
        s["hn"], s["tot"] = hn, hn + 4 * s["G"] + 4 * s["L"] + 2 * sum(s["wc"])
        lens.append((s["tot"], hn))
    if not use_cls:
        lens = [(0, 0)] + lens
    mode = 1 if prev is not None else 0 if tags is None else 2
    dirw = [lens[0][0], lens[0][1], lens[1][0], lens[1][1], m[3]] + (list(tags) if tags is not None else [])
    head = _ans_head(mode, cfg, P, Lc, dirw, dev)
    body = torch.empty(head.numel() + sum(s["tot"] for s in sp), dtype=torch.uint8, device=dev)
    body[:head.numel()] = head
    o = head.numel()
    for s in sp:
        for x in s["tp"] + [meta[s["wo"]:s["wo"] + s["G"]].view(torch.uint8), s["st"].view(torch.uint8)]:
            body[o:o + x.numel()] = x
            o += x.numel()
        Kn["compact"][(s["G"],)](s["buf"], meta, body, s["S"] * _ANS_GROUP, s["wo"], s["G"], o,
                                 GP2=triton_next_pow2(s["G"]), CB=1024, num_warps=4)
        o += 2 * sum(s["wc"])
    return body, [s["cnt"].view(s["R"], s["A"]) for s in sp]


def triton_cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _ans_src_check(src, cfg: tuple, shapes: list, who: str) -> list:
    """A mode-1 source = (context set, [counts per stream]) of an earlier frame. It must come from a frame of this
    frame's context set and hold one count table of exactly this frame's (contexts, alphabet) shape per stream: the
    table kernels take their grid and strides from the frame, so this is checked before any table is built."""
    scfg, cnts = src
    if tuple(scfg) != tuple(cfg) or len(cnts) != len(shapes) or \
            any(c.dim() != 2 or tuple(c.shape) != tuple(s) for c, s in zip(cnts, shapes)):
        raise RuntimeError(f"rANS {who}: source tables {tuple(scfg)} {[tuple(c.shape) for c in cnts]} do not fit this "
                           f"frame ({tuple(cfg)}, {[tuple(s) for s in shapes]})")
    return list(cnts)


def _ans_body_enc(q: Tensor, u, bits: int, cfg: tuple, Kn, prev=None, tags=None, steps: int = 0):
    """Codes q [n, K] uint8 (< 2^bits) with dither u [n, K] (or None) -> (body bytes after the flag byte, counts per
    stream). prev: the source frame's (cfg, counts per stream) (mode 1, _ans_src_check) or None (self-contained);
    tags: (this frame's, the source's) for modes 1 / 2, None for mode 0. Kn: the Triton kernels (one host sync), or
    None for the torch reference (identical bytes)."""
    P = _ans_lanes(q.shape[0], q.shape[1], steps)
    if prev is not None:
        A, NC, _, _, _, R, _, _, _ = _ans_geom(q.shape[0], q.shape[1], bits, cfg, P)
        prev = _ans_src_check(prev, cfg, ([(NC, NC)] if cfg[1] else []) + [(R, A)], "encoder")
    if Kn is None:
        return _ans_ref_body_enc(q, u, bits, cfg, prev, tags, P)
    return _ans_fast_body_enc(q, u, bits, cfg, Kn, prev, tags, P)


def _m32(x: Tensor, c: int) -> Tensor:
    """x * c mod 2^32 for int64 x in [0, 2^32) without int64 overflow (products below 2^48)."""
    return (x * (c & 0xFFFF) + (((x * (c >> 16)) & 0xFFFF) << 16)) & 0xFFFFFFFF


def _ans_hash(q: Tensor) -> int:
    """The body's code hash of q [n, K] (torch, any device; integer arithmetic mod 2^32): sum over the row-major
    index e of mix(e, q_e), the format comment's bijective uint32 mixer (k_hist computes the same)."""
    e = torch.arange(q.numel(), dtype=torch.int64, device=q.device)
    x = (e * 2654435761 + q.reshape(-1).long() * 2246822519 + 374761393) & 0xFFFFFFFF
    x = x ^ (x >> 15)
    x = _m32(x, 2246822519)
    x = x ^ (x >> 13)
    x = _m32(x, 3266489917)
    x = x ^ (x >> 16)
    return int(x.sum().item() & 0xFFFFFFFF)


def _ans_counts(Y: Tensor, C: Tensor, R: int, A: int) -> Tensor:
    idx = (C.long() * A + Y.long()).view(-1)
    cnt = torch.zeros(R * A, dtype=torch.int32, device=Y.device)
    cnt.index_add_(0, idx, torch.ones(1, dtype=torch.int32, device=Y.device).expand(idx.numel()))
    return cnt.view(R, A)


class _AnsDecodeError(RuntimeError):
    """Invalid entropy body or disagreement with the decoder's contexts."""


def _ans_ref_stream_dec(by: Tensor, total: int, hnb: int, S: int, L: int, R: int, A: int, C, prev, full: bool):
    """Torch reference: one stream from its bytes `by` (exactly `total` bytes) -> (Y [S, L] uint8, error flag)."""
    dev = by.device
    G = L // _ANS_GROUP
    W = (total - hnb - 4 * G - 4 * L) // 2
    if prev is None:
        f, bad = _ans_hdr_read(by[:hnb], R, A)
        esc = None
    else:
        esc = by[4:hnb]
        f, bad = _ans_prev_freqs(prev, full), torch.zeros((), dtype=torch.bool, device=dev)
    lut = _ans_lut(f)
    wc = by[hnb:hnb + 4 * G].clone().view(torch.int32).long()
    states = by[hnb + 4 * G:hnb + 4 * G + 4 * L].clone().view(torch.int32)
    words = by[hnb + 4 * G + 4 * L:total].clone().view(torch.int16)
    goff = torch.cat([wc.new_zeros(1), wc.cumsum(0)])
    bad = bad | (goff[-1] != W) | (wc < 0).any()
    out, fl, b2 = _ans_ref_dec(words, goff.clamp(0, W), states, C, lut, S, L, R, esc is not None)
    if esc is not None:
        pos = fl.view(-1).nonzero().view(-1)
        if pos.numel() != esc.numel():
            raise _AnsDecodeError(f"rANS decoder: {pos.numel()} escapes decoded, {esc.numel()} sent")
        out.view(-1)[pos] = esc
    return out, bad | b2


def _ans_body_dec(by: Tensor, n: int, K: int, bits: int, u, Kn, prev_of=None, want_counts=False, hash_check=True):
    """Inverse of _ans_body_enc on a buffer that starts with the body (trailing bytes are ignored; the caller compares
    the returned body length with what it holds) -> (q [n, K] uint8, source (cfg, counts per stream; the counts for
    modes 1 / 2 or want_counts, else []), (mode, own tag, source tag), body length). prev_of(tag) -> the source frame's
    (cfg, counts per stream) (mode 1; checked by _ans_src_check). Kn: Triton kernels or None (torch reference, same
    result). Raises on any inconsistency (never returns an unverified tensor). Two host syncs (the head, the error
    flag)."""
    if by.numel() < 24:
        raise _AnsDecodeError(f"rANS decoder: body of {by.numel()} bytes")
    hd = by[:32].tolist()
    mode, cfgb, lp, llc = hd[:4]
    tagged = mode in (1, 2)
    if mode not in (0, 1, 2) or cfgb >> 5 or (cfgb >> 2) > 5 or lp > 20 or (llc != 255 and llc > 20) or len(hd) < (32 if tagged else 24):
        raise _AnsDecodeError(f"rANS decoder: bad body head {hd[:4]}")
    d = torch.tensor(hd[4:32 if tagged else 24], dtype=torch.uint8).view(torch.int32).tolist()
    use_ch, use_cls, nb = bool(cfgb & 1), bool(cfgb & 2), 1 << (cfgb >> 2)
    if use_cls != (llc != 255):
        raise _AnsDecodeError("rANS decoder: class stream and class context disagree")
    P = 1 << lp
    if n % P or (K * P) % _ANS_GROUP:
        raise _AnsDecodeError(f"rANS decoder: {P} lanes per channel do not fit {n} tokens x {K}")
    cfg = (use_ch, use_cls, nb)
    A, NC, S, L, G, R, Lc, Sc, Gc = _ans_geom(n, K, bits, cfg, P)
    if use_cls and Lc != 1 << llc:
        raise _AnsDecodeError(f"rANS decoder: {1 << llc} class lanes, expected {Lc} for {n} tokens")
    o0 = 32 if tagged else 24
    tags = (mode, d[5], d[6]) if tagged else (0, 0, 0)
    prev = None
    if mode == 1:
        prev = prev_of(tags[2]) if prev_of is not None else None
        if prev is None:
            raise _AnsDecodeError(f"rANS decoder: no tables of source frame {tags[2]:#x} on this leg (the receiver did not "
                               f"decode it); a CODEC_ANS_TABLES=prev frame cannot be decoded without them")
        prev = _ans_src_check(prev, cfg, ([(NC, NC)] if use_cls else []) + [(R, A)], "decoder")
    if min(d[:4]) < 0 or o0 + d[0] + d[2] > by.numel() or (not use_cls and (d[0] or d[1])):
        raise _AnsDecodeError(f"rANS decoder: body directory past the end ({d[:4]}, {by.numel()} bytes)")
    sp = ([dict(R=NC, A=NC, S=Sc, L=Lc, G=Gc, P=1, CLS=True, tot=d[0], hn=d[1], o=o0,
                pv=prev[0] if prev else None, full=True)] if use_cls else []) + \
        [dict(R=R, A=A, S=S, L=L, G=G, P=P, CLS=False, tot=d[2], hn=d[3], o=o0 + d[0],
              pv=prev[-1] if prev else None, full=False)]
    for s in sp:
        W2 = s["tot"] - s["hn"] - 4 * s["G"] - 4 * s["L"]
        if W2 < 0 or W2 % 2 or (s["pv"] is None and s["hn"] < 4 * s["R"]) or (s["pv"] is not None and s["hn"] < 4):
            raise _AnsDecodeError(f"rANS decoder: stream sizes inconsistent ({s['tot']} bytes, table part {s['hn']}, "
                               f"{s['L']} lanes)")
        s["W"] = W2 // 2
        if s["pv"] is not None:
            ne = int(by[s["o"]:s["o"] + 4].clone().view(torch.int32).item())
            if ne != s["hn"] - 4:
                raise _AnsDecodeError(f"rANS decoder: escape list of {ne} symbols in a table part of {s['hn']} bytes")
    counts = want_counts or tagged
    dev = by.device
    if Kn is None:                            # torch reference
        cls, bads, cnts = None, [], []
        for s in sp:
            sb = by[s["o"]:s["o"] + s["tot"]]
            if s["CLS"]:
                Yc, b = _ans_ref_stream_dec(sb, s["tot"], s["hn"], Sc, Lc, NC, NC, None, s["pv"], True)
                cls = Yc.T.reshape(n)
                if counts:
                    cnts.append(_ans_counts(Yc, torch.cat([torch.zeros(1, Lc, dtype=torch.uint8, device=dev), Yc[:-1]]),
                                            NC, NC))
            else:
                C = _ans_ctx(cls, u, n, K, P, cfg, NC, dev)
                Y, b = _ans_ref_stream_dec(sb, s["tot"], s["hn"], S, L, R, A, C, s["pv"], False)
                if counts:
                    cnts.append(_ans_counts(Y, C, R, A))
            bads.append(b)
        qo = Y.view(S, K, P).permute(0, 2, 1).reshape(n, K)
        if bool(torch.stack(bads).any()) or (hash_check and _ans_hash(qo) != d[4] & 0xFFFFFFFF):
            raise _AnsDecodeError("rANS decoder: a lane did not end on the encoder's start state, a group's word count "
                               "disagrees, a table part is malformed or the code hash differs (corrupt or "
                               "mis-addressed frame)")
        return qo, (cfg, cnts), tags, o0 + d[0] + d[2]
    # Triton path
    has_u = u is not None and nb > 1
    uu = u.contiguous() if has_u else torch.zeros(1, dtype=torch.float32, device=dev)
    meta = torch.zeros(2, dtype=torch.int32, device=dev)            # [error flag, hash of the decoded codes]
    cls = torch.empty(n, dtype=torch.uint8, device=dev) if use_cls else meta
    q = torch.empty(n, K, dtype=torch.uint8, device=dev)
    flags = dict(NB=nb, USE_CH=use_ch, USE_CLS=use_cls, HAS_U=has_u)
    for s in sp:
        R_, A_ = s["R"], s["A"]
        if s["pv"] is None:
            f = torch.zeros(R_ * A_, dtype=torch.int32, device=dev)
            Kn["hdr"][(R_,)](by, s["o"], s["hn"], f, meta, R_, A_, WIN=1024, RP=max(16, triton_next_pow2(R_)),
                             num_warps=4)
            FS = A_
        else:
            f = _ans_prev_freqs(s["pv"], s["full"]).int().contiguous()
            FS = A_ + 1
        AP = max(16, triton_next_pow2(FS))
        lut8 = torch.empty(R_ * 4096, dtype=torch.uint8, device=dev)
        dtab = torch.empty(R_ * A_, dtype=torch.int32, device=dev)
        cbuf = torch.empty(R_ * AP, dtype=torch.int32, device=dev)
        Kn["lut"][(R_,)](f, FS, A_, lut8, dtab, cbuf, AP=AP, LG=AP.bit_length(), MS=1024, num_warps=4)
        escf = torch.empty(s["S"] * s["L"], dtype=torch.int8, device=dev) if s["pv"] is not None else meta
        Cl = meta
        if not s["CLS"]:                      # contexts of the main stream (the class ids are decoded by now)
            PB = min(triton_next_pow2(P), 128)
            Cl = torch.empty(S * L, dtype=torch.int16, device=dev)
            Kn["prep"][(S, triton_cdiv(P, PB))](q, uu, cls, q, Cl, K, P, L, NC, WY=False, PB=PB,
                                                KP=triton_next_pow2(K), num_warps=4, **flags)
        wo = s["o"] + s["hn"]
        Kn["dec"][(s["G"],)](by, wo, wo + 4 * s["G"], wo + 4 * s["G"] + 4 * s["L"], s["W"], s["G"], lut8, dtab, Cl,
                             cls, q, escf, meta, K, s["P"], max(Sc, 1), s["S"], s["L"], A_, R_, CLS=s["CLS"],
                             ESC=s["pv"] is not None, B=_ANS_GROUP, GP2=triton_next_pow2(s["G"]), num_warps=1)
        if s["pv"] is not None:               # escaped symbols in stream order (mode 1 only: one more sync)
            pos = escf.view(-1).nonzero().view(-1)
            esc = by[s["o"] + 4:s["o"] + s["hn"]]
            if pos.numel() != esc.numel():
                raise _AnsDecodeError(f"rANS decoder: {pos.numel()} escapes decoded, {esc.numel()} sent")
            t, j = pos // s["L"], pos % s["L"]
            if s["CLS"]:
                cls[j * Sc + t] = esc
            else:
                q[t * P + j % P, j // P] = esc
    Kn["hist"][(triton_cdiv(n * K, 1024),)](q, uu, cls, meta, meta[1:], n, K, max(Sc, 1), NC, A, CLS=False,
                                             HASH_ONLY=True, BLOCK=1024, num_warps=4, **flags)
    hash_sent = by[20:24].view(torch.int32) if by.data_ptr() % 4 == 0 else by[20:24].clone().view(torch.int32)
    if int((meta[0] != 0) | ((meta[1] != hash_sent[0]) & hash_check)):   # the one check: never hand on an unverified tensor
        raise _AnsDecodeError("rANS decoder: a lane did not end on the encoder's start state, a group's word count "
                           "disagrees, a table part is malformed or the code hash differs (corrupt or mis-addressed "
                           "frame)")
    cnts = []
    if counts:
        cnt = torch.zeros(R * A + NC * NC, dtype=torch.int32, device=dev)
        junk = torch.zeros(1, dtype=torch.int32, device=dev)
        Kn["hist"][(triton_cdiv(n * K, 1024),)](q, uu, cls, cnt, junk, n, K, max(Sc, 1), NC, A, CLS=False,
                                                 HASH_ONLY=False, BLOCK=1024, num_warps=4, **flags)
        if use_cls:
            Kn["hist"][(triton_cdiv(n, 1024),)](q, uu, cls, cnt[R * A:], junk, n, K, Sc, NC, NC, NB=1, USE_CH=False,
                                                 USE_CLS=True, HAS_U=False, CLS=True, HASH_ONLY=False, BLOCK=1024,
                                                 num_warps=4)
            cnts.append(cnt[R * A:].view(NC, NC))
        cnts.append(cnt[:R * A].view(R, A))
    return q, (cfg, cnts), tags, o0 + d[0] + d[2]


def _ans_note(kind: str, why: str):
    """First event of each kind on this rank: one line, at once (the counters are in codec_ans_line)."""
    if kind not in _ANS_FIRST:
        _ANS_FIRST.add(kind)
        print(f"CODEC_ANS rank {_CODEC_STAGE[0]}: first {kind}: {why}", flush=True)


def _ans_frame_enc(q: Tensor, u, bits: int, backward: bool, plain: int, cfg: tuple = None):
    """The rANS body of one frame (after the flag byte), or None: the frame takes the Huffman coder (loud: counted in
    enc_fallback, the first reason printed at once). cfg: the context set (default: the leg's, _ans_cfg)."""
    n = q.shape[0]
    Kn = _ans_kernels(q.device, n)
    if Kn is None and q.device.type == "cuda":
        _ANS_STATS["enc_fallback"] += 1
        _ans_note("encoder fallback to Huffman", f"the rANS kernels are not active on this device for {n}-token frames")
        return None
    key = (backward, "enc")
    tags, src = None, None
    if CODEC["ANS_TABLES"] == "prev":        # this frame's tag; tables from the last frame sent on this leg (if any)
        if not _ANS_PREV_TESTONLY[0]:
            raise RuntimeError("CODEC_ANS_TABLES=prev is refused in training (see codec_check_ans_knobs)")
        _ANS_TAG[0] += 1
        tag = (_ANS_TAG[0] * 2654435761 + int(os.environ.get("RANK", "0")) * 40503 + int(backward) * 7919 + 1) \
            & 0x7FFFFFFF
        src = _ANS_PREV.get(key)
        tags = (tag, src[0] if src is not None else 0)
    cfg = cfg or _ans_cfg(backward)
    try:
        body, cnts = _ans_body_enc(q, u, bits, cfg, Kn, src[1] if src is not None else None, tags)
    except Exception as e:
        if Kn is not None:                   # a kernel or a guard failed after the self-test: off for this frame size
            _ans_switch_off(q.device, n, e, "encoder")
        else:
            _huff_fast_note(f"CODEC_ANS rank {_CODEC_STAGE[0]}: reference encoder error ({type(e).__name__}: "
                            f"{str(e)[:300]}); the frame takes the Huffman coder")
        _ANS_STATS["enc_fallback"] += 1
        return None
    if body.numel() >= plain:                # never larger than the plain body (codec_layout's capacity)
        _ANS_STATS["enc_fallback"] += 1
        _ans_note("encoder fallback to Huffman", f"rANS body of {body.numel()} B not shorter than the plain body "
                                                  f"({plain} B)")
        return None
    if tags is not None:                     # (a replayed re-pack never gets here: _encode_frame gives it the plain body)
        _ANS_PREV[key] = (tags[0], (cfg, cnts))
    _ANS_STATS["enc_prev" if src is not None else "enc"] += 1
    return body


def _ans_frame_dec(by: Tensor, n: int, K: int, bits: int, u, backward: bool):
    """(q [n, K], bytes consumed) of a flag-3 body: `by` is exactly the body (the frame without its length, header,
    flag and ids), and the body must account for all of it. Any frame that cannot be verified raises (before its
    tables are kept)."""
    Kn = _ans_kernels(by.device, n)
    if Kn is None and by.device.type == "cuda":
        _ans_note("decoder on the torch reference", "the rANS kernels are not active on this device (slow, same result)")
    store = _ANS_PREV.setdefault((backward, "dec"), {})
    q, src, (mode, tag, _src), blen = _ans_body_dec(by, n, K, bits, u, Kn, store.get)
    if blen != by.numel():
        raise _AnsDecodeError(f"rANS decoder: the body holds {blen} bytes, the frame {by.numel()} (wrong frame length or "
                           f"body flag)")
    _ANS_STATS["dec_prev" if mode == 1 else "dec"] += 1
    if mode:                                 # tagged frames are sources for the next ones (receiver state)
        store.pop(tag, None)
        store[tag] = src
        while len(store) > _ANS_PREV_KEEP:
            store.pop(next(iter(store)))
    return q, blen


def _ans_warm_rebase() -> None:
    """feat/comp-lift: the rANS baseline after EVERY pre-warm (the lifting frames' rANS context set compiles its own
    kernel variants inside the table pre-warm, after codec_ans_prewarm took the first baseline)."""
    for key in list(_ANS_WARM):
        Kn = _ANS_K.get(key)
        if Kn:
            _ANS_WARM[key] = _ans_variants(Kn)


def _ans_late_compiles() -> int:
    """Kernel binaries compiled on this rank since the end of codec_ans_prewarm (target 0; -1: not known)."""
    if not _ANS_WARM:
        return 0
    late = 0
    for key, warm in _ANS_WARM.items():
        Kn = _ANS_K.get(key)
        now = _ans_variants(Kn) if Kn else warm
        if now < 0 or warm < 0:
            return -1
        late += now - warm
    return late


# ---- assembly (feat/comp-asm-probe): E8 legs through the rANS body: body type 3 with the E8 marker (flag byte 0x83,
# feat/comp-e8's _E8_MARK = bit 7: every frame says itself whether it is E8). The E8 codes ride in the 8-bit container
# as on a Huffman leg; the rANS contexts of the leg's context set (_ans_cfg) get, instead of the scalar dither bins,
# bins of the E8 cell dither ud = v - Q_E8(v) (v = 2 r, r the frame's draw; ud in [-1, 1]; bin = floor((ud + 1/2) nb)
# clamped to [0, nb - 1]) and, with CODEC_ANS_E8=cos, the coset bit of the coordinate's group as a context (sent first,
# one raw bit per group: it is incompressible, and coordinate 7's code then costs no bit for it); with channels pooled
# (no `ch`), coordinate 7 of every group (which carries 2 floor(n_7/2) + coset) also gets its own contexts. The extra
# contexts reach the unchanged rANS kernels through the dither input: bin' = extra * nb + bin, u' = (bin' + 1/2) / nb'
# - 1/2 (exact dyadic floats), nb' = nb * (1 | 2 | 4). Coordinates past the last whole group of 8 (k mod 8) take bins
# of the draw r and no coset. E8 rANS body (after the flag byte):
#   [u8 mode: bit 0 = coset bits present, bit 1 = coordinate-7 contexts][u8 nb]
#   [coset bits (bit 0 set): ceil(n (K // 8) / 8) bytes, LSB first, token-major][rANS body, as for type 3 (nb')]
# Everything the receiver needs is in the frame (marker, head, rANS head); no live knob selects the decode path.
# CODEC_HUFF_CHECK decodes every rANS frame through _ans_rx (the receiver's path: the dither / draw regenerated from the
# frame's seed), so a sender whose contexts differ from the receiver's is caught.
_ANS_E8_K = {}          # CUDA device index -> (k_u, k_pack) | False (Triton unavailable / self-test failed)
_ANS_E8_OK = {}         # CUDA device index -> the E8 rANS start-up self-test passed (False: E8 legs take Huffman, loud)
_ANS_E8_HEAD = {}       # (mode, nb, device) -> the 2-byte E8 rANS head on the device (no host-to-device copy per frame)
_PREWARM_E8 = [False]   # codec_prewarm_phases saw a phase with an E8 leg (the seed budget then refuses, not warns)


def _ans_e8_u_torch(r: Tensor, nb: int, mode: int, cos):
    """Reference (and CPU) path of _ans_e8_u: r [n, K] the frame's draw, cos [n, K // 8] uint8 coset bits (mode bit 0)
    -> (u' [n, K] float32, nb')."""
    n, K = r.shape
    ke = K // 8 * 8
    b = torch.empty(n, K, dtype=torch.int32, device=r.device)
    if ke:
        v = (r[:, :ke] * 2.0).reshape(n, ke // 8, 8)
        ud = (v - _e8_closest(v)).reshape(n, ke)
        b[:, :ke] = torch.floor((ud + 0.5) * nb).to(torch.int32).clamp_(0, nb - 1)
    if ke < K:
        b[:, ke:] = torch.floor(r[:, ke:] * nb).to(torch.int32).clamp_(0, nb - 1)
    mult = 1
    if mode & 1 and ke:
        ex = torch.zeros(n, K, dtype=torch.int32, device=r.device)
        ex[:, :ke] = cos.to(torch.int32).repeat_interleave(8, 1)
        mult = 2
        if mode & 2:
            ex[:, 7:ke:8] += 2
            mult = 4
        b += ex * nb
    nbp = nb * mult
    return (b.float() + 0.5) * (1.0 / nbp) - 0.5, nbp


def _ans_e8_build():
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    # (written differently from _e8_build's helpers on purpose: check_codec_e8's kernel-fault probes edit those by
    # exact text and require each anchor once in the file)
    @triton.jit
    def ccol(t, cols, j: tl.constexpr):             # t[:, j] (one nonzero term: exact)
        return tl.sum(tl.where(cols[None, :] == j, t, 0.0), 1)

    @triton.jit
    def sum8(s, cols):                              # _e8_sum8's order: ((0+4)+(2+6))+((1+5)+(3+7))
        c0, c1, c2, c3 = ccol(s, cols, 0), ccol(s, cols, 1), ccol(s, cols, 2), ccol(s, cols, 3)
        c4, c5, c6, c7 = ccol(s, cols, 4), ccol(s, cols, 5), ccol(s, cols, 6), ccol(s, cols, 7)
        return ((c0 + c4) + (c2 + c6)) + ((c1 + c5) + (c3 + c7))

    @triton.jit
    def d8(x, cols):                                # _d8_closest
        f = libdevice.rint(x)
        err = x - f
        i = tl.argmax(tl.abs(err), 1, tie_break_left=True)
        sel = cols[None, :] == i[:, None]
        ei = tl.sum(tl.where(sel, err, 0.0), axis=1)
        odd = (tl.sum(f, axis=1).to(tl.int32) & 1) != 0
        fix = tl.where(ei >= 0, 1.0, -1.0)
        return tl.where(sel & odd[:, None], f + fix[:, None], f)

    def jit(fn):        # no value / divisibility / alignment specialisation of runtime arguments (cb is a frame slice)
        names = ["r", "q", "cb", "out", "NG", "NBYTES", "NBITS"]
        names = [a for a in names if a in fn.__code__.co_varnames[:fn.__code__.co_argcount]]
        return triton.jit(do_not_specialize=names, do_not_specialize_on_alignment=names)(fn)

    @jit
    def k_u(r, q, cb, out, NG, K: tl.constexpr, G: tl.constexpr, NB: tl.constexpr, MODE: tl.constexpr,
            COS_Q: tl.constexpr, BLOCK: tl.constexpr):
        # one row = one group of 8 (token t = gi // G, group g = gi % G); u' of _ans_e8_u_torch for its 8 coordinates
        gi = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        cols = tl.arange(0, 8)
        m = gi < NG
        t = gi // G
        g = gi % G
        off = (t * K + g * 8)[:, None] + cols[None, :]
        v = tl.load(r + off, mask=m[:, None], other=0.0) * 2.0
        a = d8(v, cols)
        bpt = d8(v - 0.5, cols) + 0.5
        da = v - a
        db = v - bpt
        p = tl.where((sum8(da * da, cols) <= sum8(db * db, cols))[:, None], a, bpt)
        ud = v - p
        b = tl.minimum(tl.maximum(tl.floor((ud + 0.5) * NB).to(tl.int32), 0), NB - 1)
        mult: tl.constexpr = 1 if (MODE & 1) == 0 else (2 if (MODE & 2) == 0 else 4)
        if MODE & 1:
            if COS_Q:
                c = tl.load(q + t * K + g * 8 + 7, mask=m, other=0).to(tl.int32) & 1
            else:
                bi = t * G + g
                c = (tl.load(cb + bi // 8, mask=m, other=0).to(tl.int32) >> (bi % 8).to(tl.int32)) & 1
            ex = c[:, None] + tl.zeros([BLOCK, 8], dtype=tl.int32)
            if MODE & 2:
                ex += tl.where(cols[None, :] == 7, 2, 0)
            b += ex * NB
        u = (b.to(tl.float32) + 0.5) * (1.0 / (NB * mult)) - 0.5
        tl.store(out + off, u, mask=m[:, None])

    @jit
    def k_pack(q, out, NBYTES, NBITS, K: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr):
        # coset bits (q[t, 8 g + 7] & 1 at bit index t G + g), LSB first, as _bitpack(., 1)
        j = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros([BLOCK], dtype=tl.int32)
        for s in tl.static_range(8):
            bi = j * 8 + s
            mm = (j < NBYTES) & (bi < NBITS)
            v = tl.load(q + (bi // G) * K + (bi % G) * 8 + 7, mask=mm, other=0).to(tl.int32) & 1
            acc |= v << s
        tl.store(out + j, acc.to(tl.uint8), mask=j < NBYTES)

    return k_u, k_pack


def _ans_e8_dev(dev) -> int:
    return torch.cuda.current_device() if dev.index is None else dev.index


def _ans_e8_kernels(dev):
    """(k_u, k_pack) on `dev` after a self-test against the torch path, else None (torch path, same result)."""
    if dev.type != "cuda":
        return None
    key = _ans_e8_dev(dev)
    kk = _ANS_E8_K.get(key)
    if kk is None:
        try:
            kk = _ans_e8_build()
            _ANS_E8_K[key] = kk
            gen = torch.Generator().manual_seed(3)
            for n, K in ((4099, 32), (1000, 28), (64, 5), (257, 16), (20480, 32)):
                r = torch.rand(n, K, generator=gen)
                r[0, :min(8, K)] = torch.tensor([0.0, 0.25, 0.5, 0.75, 0.125, 0.375, 0.625, 0.875])[:K]   # ties
                r[1, :min(8, K)] = 0.25                                   # D8 / D8 + 1/2 equidistant
                r[2, :min(8, K)] = torch.tensor([0.25] * 7 + [0.2500000298])[:K]
                r, q = r.to(dev), torch.randint(0, 256, (n, K), generator=gen, dtype=torch.uint8).to(dev)
                ke = K // 8 * 8
                pk = _ans_e8_cospack(q, ke) if ke else None
                if ke and not torch.equal(pk, _bitpack((q[:, 7:ke:8] & 1).contiguous().view(-1), 1)):
                    raise RuntimeError("coset bit packing differs from _bitpack")
                for nb in (1, 2, 4, 8):
                    for mode in (0, 1, 3):
                        b = _ans_e8_u_torch(r, nb, mode, (q[:, 7:ke:8] & 1).contiguous() if ke else None)
                        for kw in (dict(q=q), dict(cbytes=pk)):
                            a = _ans_e8_u(r, nb, mode, **kw)
                            if not (a[1] == b[1] and torch.equal(a[0], b[0])):
                                raise RuntimeError(f"u' differs from the torch path (n {n}, K {K}, nb {nb}, mode "
                                                   f"{mode}, {'codes' if 'q' in kw else 'packed bits'})")
        except Exception as e:
            print(f"CODEC_ANS: E8 context kernels unavailable on {dev} ({type(e).__name__}: {str(e)[:200]}); torch path",
                  flush=True)
            kk = False
        _ANS_E8_K[key] = kk
    return kk or None


def _ans_e8_cospack(q: Tensor, ke: int) -> Tensor:
    """Coset bits of q [n, K] uint8 (bit 0 of coordinate 8 g + 7, g < ke / 8), packed LSB first, token-major."""
    n, K = q.shape
    kk = _ANS_E8_K.get(_ans_e8_dev(q.device)) if q.is_cuda else None
    if not kk:
        return _bitpack((q[:, 7:ke:8] & 1).contiguous().view(-1), 1)
    nbits = n * (ke // 8)
    out = torch.empty((nbits + 7) // 8, dtype=torch.uint8, device=q.device)
    kk[1][(triton_cdiv(out.numel(), 1024),)](q, out, out.numel(), nbits, K=K, G=ke // 8, BLOCK=1024)
    return out


def _ans_e8_u(r: Tensor, nb: int, mode: int, q: Tensor = None, cbytes: Tensor = None):
    """r [n, K] the frame's draw; the coset bits (mode bit 0) from q [n, K] uint8 (sender) or cbytes (receiver: packed,
    as _ans_e8_cospack) -> (u' [n, K] float32, nb'). One Triton kernel (self-tested at first use) or the torch path:
    the same bits."""
    n, K = r.shape
    ke = K // 8 * 8
    if not ke:
        mode = 0
    kk = None
    if r.is_cuda:
        kk = _ANS_E8_K.get(_ans_e8_dev(r.device))
        if kk is None:
            kk = _ans_e8_kernels(r.device)
    if not kk:
        cos = None
        if mode & 1:
            cos = (q[:, 7:ke:8] & 1).contiguous() if q is not None else \
                _bitunpack(cbytes, n * (ke // 8), 1).view(n, ke // 8)
        return _ans_e8_u_torch(r, nb, mode, cos)
    r = r.contiguous()
    out = torch.empty(n, K, dtype=torch.float32, device=r.device)
    dummy = r.new_zeros(1, dtype=torch.uint8) if q is None or cbytes is None else None
    ng = n * (ke // 8)
    kk[0][(triton_cdiv(ng, 64),)](r, q if q is not None else dummy, cbytes if cbytes is not None else dummy, out, ng,
                                  K=K, G=ke // 8, NB=nb, MODE=mode, COS_Q=q is not None, BLOCK=64,
                                  enable_fp_fusion=False)
    mult = 1 if not mode & 1 else (2 if not mode & 2 else 4)
    if ke < K:              # past the last whole group: bins of the draw, no coset (as _ans_e8_u_torch)
        out[:, ke:] = (torch.floor(r[:, ke:] * nb).to(torch.int32).clamp_(0, nb - 1).float() + 0.5) * \
            (1.0 / (nb * mult)) - 0.5
    return out, nb * mult


def _ans_e8_mode(backward: bool, K: int) -> int:
    """The E8 rANS body's mode bits of a leg from its knobs: bit 0 coset contexts (CODEC_ANS_E8=cos), bit 1 coordinate-7
    contexts (a context set without `ch`)."""
    if CODEC["ANS_E8"] != "cos" or K < 8:
        return 0
    return 1 | (0 if _ans_cfg(backward)[0] else 2)


def _ans_e8_frame_enc(q: Tensor, r: Tensor, bits: int, backward: bool, plain: int):
    """The E8 rANS body of an E8 frame (q [n, K] uint8 container codes, r [n, K] the frame's draw) as a list of byte
    tensors (the frame concatenates them once), or None: the frame takes the Huffman coder (counted in enc_fallback)."""
    n, K = q.shape
    if q.is_cuda and not _ans_e8_ready(q.device):
        _ANS_STATS["enc_fallback"] += 1
        _ans_note("encoder fallback to Huffman", "the E8 rANS start-up self-test failed on this device")
        return None
    use_ch, use_cls, nb = _ans_cfg(backward)
    mode = _ans_e8_mode(backward, K)
    u, nbp = _ans_e8_u(r, nb, mode, q=q)
    hk = (mode, nb, q.device)
    if hk not in _ANS_E8_HEAD:
        _ANS_E8_HEAD[hk] = torch.tensor([mode, nb], dtype=torch.uint8, device=q.device)
    side = [_ANS_E8_HEAD[hk]]
    if mode & 1:
        side.append(_ans_e8_cospack(q, K // 8 * 8))
    ns = 2 + (n * (K // 8) + 7) // 8 * (mode & 1)
    body = _ans_frame_enc(q, u, bits, backward, plain - ns, (use_ch, use_cls, nbp))
    return None if body is None else side + [body]


def _ans_e8_frame_dec(by: Tensor, n: int, K: int, bits: int, r: Tensor, backward: bool, kns=None):
    """(q [n, K], bytes consumed) of an E8 rANS body (body type 3 with the E8 marker): `by` is exactly the body; r
    [n, K] the frame's draw. One host sync of its own (the 2-byte head) besides the rANS decoder's. kns: decode with
    each of these kernel sets via _ans_body_dec (CODEC_HUFF_CHECK: the receiver's statistics and table state are not
    touched; both must agree). Raises on any inconsistency: a context set that differs from the sender's fails the
    rANS lane / hash checks; a body that does not account for all of `by` raises."""
    if by.numel() < 2:
        raise RuntimeError(f"rANS decoder: E8 body of {by.numel()} bytes")
    mode, nb = by[:2].tolist()
    if mode not in (0, 1, 3) or nb not in (1, 2, 4, 8):
        raise RuntimeError(f"rANS decoder: bad E8 body head ({mode}, {nb})")
    ke = K // 8 * 8
    if mode and not ke:
        raise RuntimeError(f"rANS decoder: E8 body with cosets for {K} coordinates")
    o, cb = 2, None
    if mode & 1:
        nc = (n * (ke // 8) + 7) // 8
        if o + nc > by.numel():
            raise RuntimeError(f"rANS decoder: E8 coset bits past the end of a {by.numel()}-byte body")
        cb = by[o:o + nc]
        o += nc
    u, _ = _ans_e8_u(r, nb, mode, cbytes=cb)
    if kns is None:
        q, used = _ans_frame_dec(by[o:], n, K, bits, u, backward)
        return q, o + used
    out = None
    for kn in kns:
        q, _, _, blen = _ans_body_dec(by[o:], n, K, bits, u, kn)
        if (out is not None and not torch.equal(q, out)) or o + blen != by.numel():
            raise RuntimeError("rANS decoder: E8 body check failed (decoders disagree or the body length differs)")
        out = q
    return out, by.numel()


def _ans_rx_u(seed, shape, backward: bool, device):
    """The receiver's rANS context input of a scalar body: the frame's scalar dither (None without a seed)."""
    return _dither(seed, shape, device).view(-1, shape[-1]) if seed is not None else None


def _ans_rx(by: Tensor, e8: bool, n: int, K: int, bits: int, seed, shape, backward: bool, r: Tensor = None,
            check: bool = False, u: Tensor = None):
    """The receiver's codes of a rANS body (body type 3; `by` is exactly the body): the one dispatch used by
    _decode_frame and by CODEC_HUFF_CHECK's re-decode. e8: the frame's own E8 marker (never this rank's knob): the E8
    rANS body, contexts from the frame's E8 draw; else the scalar body, contexts from the frame's dither. -> (q,
    bytes consumed); check: q only, decoded by the Triton decoder and, every 8th checked rANS frame of the leg, also by
    the torch reference (CODEC_ANS_TABLES=prev state in its own store, receiver statistics untouched)."""
    if e8 and seed is None:
        raise RuntimeError("rANS decoder: an E8 rANS body without a dither seed")
    kns = None
    if check:
        kn0 = _ans_kernels(by.device, n)
        kns = (kn0,) if kn0 is not None else ()
        ref = not kns or _ANS_CHECKED[int(backward)] % 8 == 0
        kns = kns + ((None,) if ref else ())
        _ANS_STATS["check_ref"] += int(ref)
        _ANS_CHECKED[int(backward)] += 1
    if e8:
        if r is None:
            r = _e8_draw(seed, shape, by.device).view(n, K)
        out = _ans_e8_frame_dec(by, n, K, bits, r, backward, kns)
        return out[0] if check else out
    u = _ans_rx_u(seed, shape, backward, by.device) if u is None else u   # (the caller's draw of the same seed)
    if not check:
        return _ans_frame_dec(by, n, K, bits, u, backward)
    st = _ANS_PREV.setdefault((backward, "check"), {})
    out = None
    for kn in kns:
        q, cn, tg, blen = _ans_body_dec(by, n, K, bits, u, kn, st.get)
        if (out is not None and not torch.equal(q, out)) or blen != by.numel():
            raise RuntimeError("rANS decoder: check failed (decoders disagree or the body length differs)")
        out = q
    if tg[0]:
        st[tg[1]] = cn
        while len(st) > _ANS_PREV_KEEP:
            st.pop(next(iter(st)))
    return out


def _ans_e8_ready(dev) -> bool:
    """The E8 rANS start-up self-test on `dev` (once; codec_ans_prewarm runs it before the clock). A failure keeps the
    sender's E8 legs on the Huffman coder (counted, printed); receivers still decode E8 rANS bodies (reference paths)."""
    key = _ans_e8_dev(dev)
    if key not in _ANS_E8_OK:
        Kn = _ans_kernels(dev, None)
        try:
            t0 = time.perf_counter()
            if Kn is None:
                raise RuntimeError("the rANS kernels are not active")
            ncase = _ans_e8_selftest(dev, Kn)
            _ANS_E8_OK[key] = True
            _huff_fast_note(f"CODEC_ANS: E8 rANS self-test passed on {dev} ({ncase} frames: bytes equal to the "
                            f"reference, round trips exact from the receiver's context input; E8 context kernels "
                            f"{'ON' if _ans_e8_kernels(dev) else 'OFF (torch path)'}; {time.perf_counter() - t0:.2f} s)")
        except Exception as e:
            _ANS_E8_OK[key] = False
            _huff_fast_note(f"CODEC_ANS: E8 rANS self-test FAILED on {dev} ({type(e).__name__}: {str(e)[:300]}); "
                            f"E8 legs take the Huffman coder (counted as fallbacks)")
    return _ANS_E8_OK[key]


def _ans_e8_selftest(dev, Kn) -> int:
    """E8 rANS start-up self-test (called from codec_ans_prewarm): crafted E8 frames (both legs' context sets, every
    mode, nb 1..8, a scalar tail) -> the Triton body's bytes equal the torch reference coder's, both decoders give the
    codes back from the receiver's u' (from the packed coset bits), a flipped coset bit is refused."""
    gen = torch.Generator().manual_seed(17)
    cases = 0
    for n, K in ((2048, 32), (512, 28)):
        r = torch.rand(n, K, generator=gen).to(dev)
        y = (torch.randn(n, K, generator=gen) * 3).to(dev)
        cnt = torch.zeros(6, dtype=torch.int64, device=dev)
        ke = K // 8 * 8
        q = torch.floor(y + r - 0.5)
        q[:, :ke] = _e8_enc(y[:, :ke].contiguous(), r[:, :ke].contiguous(), 128, cnt, _e8_fast(dev))
        q = (q.clamp_(-128, 127) + 128).to(torch.uint8)
        for cfg in ((True, False, 4), (False, True, 4), (True, True, 2), (False, False, 8), (True, False, 1)):
            for mode in (0, 1, 3):
                if mode == 3 and cfg[0]:
                    continue
                cb = _ans_e8_cospack(q, ke) if mode & 1 else None
                u, nbp = _ans_e8_u(r, cfg[2], mode, q=q)
                ur, _ = _ans_e8_u(r, cfg[2], mode, cbytes=cb)
                if not torch.equal(u, ur):
                    raise RuntimeError(f"E8 rANS self-test: receiver context input differs (cfg {cfg}, mode {mode})")
                cf = (cfg[0], cfg[1], nbp)
                body, _ = _ans_body_enc(q, u, 8, cf, Kn, steps=64)
                ref, _ = _ans_body_enc(q, u, 8, cf, None, steps=64)
                if not torch.equal(body, ref):
                    raise RuntimeError(f"E8 rANS self-test: Triton bytes differ from the reference (cfg {cfg}, mode {mode})")
                full = torch.cat(([torch.tensor([mode, cfg[2]], dtype=torch.uint8, device=dev)]) +
                                 ([cb] if cb is not None else []) + [body])
                for kn in (Kn, None):
                    if not torch.equal(_ans_e8_frame_dec(full, n, K, 8, r, False, (kn,))[0], q):
                        raise RuntimeError(f"E8 rANS self-test: round trip failed (cfg {cfg}, mode {mode}, "
                                           f"{'Triton' if kn else 'reference'})")
                if cb is not None:
                    bad = full.clone()
                    bad[2] ^= 1
                    try:
                        _ans_e8_frame_dec(bad, n, K, 8, r, False, (Kn,))
                    except RuntimeError:
                        pass
                    else:
                        raise RuntimeError("E8 rANS self-test: a flipped coset bit was accepted")
                cases += 1
    return cases


_LAYOUT_SIG = [None]    # codec_layout_signature() of the run (set by the first codec_prewarm_phases / codec_apply_phase)
_PHASE_PLAN = []        # the pre-warmed phases: [{rows, frame_rows, fwd, bwd (legs drawing dither seeds), e8}] (the seed
                        # budget reads the same plan: codec_seed_budget_phases)


def _codec_layout_tuple() -> tuple:
    """Everything a receiver reads from its OWN knobs rather than from the frame (the frame layout): per leg the
    container width (an integer *_BITS entry's ceiling, 8 on a KLT leg whatever the fractional setting), the Huffman
    framing and lane size, the KLT, TSCALE, ESCAPE, *_LEVELS, the coordinate count and the ids on the wire. Phase knobs
    (CODEC_ANS*, CODEC_*_LATTICE, CODEC_FWD_PRED*, the fractional *_BITS entries of a KLT leg, CODEC_*_CLIP, the
    message size) are not in it: frames carry what they change (markers, heads, the step / rotation in the header)."""
    legs = []
    for bw in (False, True):
        # (the container width is not here: since F3 the frame carries it and a receiver with another width raises,
        # and a drained switch changes it on both ends at once (MBSW FWD_BITS with KLT off))
        legs.append((_huff(bw), _huff_g(bw) if _huff(bw) else 0, _klt(bw), _tscale(bw), _levels(bw),
                     CODEC["BWD_ROUND" if bw else "FWD_ROUND"]))
    return (CODEC_ON, CODEC["K"], CODEC_IDS_ON_WIRE, CODEC["ESCAPE"], CODEC["SCALE"], tuple(legs))


def _codec_layout_check(where: str):
    sig = _codec_layout_tuple()
    if _LAYOUT_SIG[0] is None:
        _LAYOUT_SIG[0] = sig
    elif sig != _LAYOUT_SIG[0]:
        raise ValueError(f"CODEC {where}: this phase changes the frame layout ({_LAYOUT_SIG[0]} -> {sig}: container width "
                         f"(an integer or non-KLT *_BITS), CODEC_HUFF / lane size, KLT, TSCALE, ESCAPE, *_LEVELS, K, ids "
                         f"on the wire or rounding); receivers read the layout from their own knobs, so it cannot change "
                         f"between messages. Phase knobs: CODEC_ANS*, CODEC_*_LATTICE, CODEC_FWD_PRED*, CODEC_ANS_E8, the "
                         f"fractional CODEC_FWD_BITS of a KLT leg, CODEC_*_CLIP, the message size")


def _codec_sig_now() -> bytes:
    import hashlib
    rows = CODEC["MSG_ROWS"]
    lift = CODEC_ON and CODEC["FWD_PRED"] in ("r1tl", "tabl", "r1tk", "tabk")    # feat/comp-lift: the lifting knobs
    # are signed only in a phase that reads them (an unused value must not make two ranks' signatures differ)
    txt = repr(sorted((k, repr(v)) for k, v in CODEC.items() if lift or not k.startswith("FWD_LIFT_"))) + \
        repr(_codec_layout_tuple()) + \
        repr((rows, _frame_rows(rows) if rows else 0, CODEC_R1_PLUMB)) + \
        repr(("table fp fusion", _TAB_FP_FUSION))   # (feat/comp-tables: the table kernels' pinned contraction)
    return hashlib.sha256(txt.encode()).digest()[:16]


def codec_layout_signature(phase_knobs: dict = None, rows: int = None) -> bytes:
    """Second review F4 / pipeline owner's decision 3: 16 bytes of sha256 over everything a receiver reads from its own
    knobs for this phase: every CODEC knob (layout and phase knobs), the frame geometry at `rows` (frame rows) and the
    derived layout tuple. With no arguments: the installed configuration; with (phase_knobs, rows): that phase
    (codec keys of phase_knobs, e.g. an MBSW phase dict) installed temporarily through codec_apply_phase, then
    everything put back. The trainer all-gathers the signatures of EVERY scheduled phase before the clock
    (codec_layout_gather) and refuses on a mismatch; never at a switch (no unmetered transfer between stages)."""
    if phase_knobs is None and rows is None:
        return _codec_sig_now()
    saved, base, lay = dict(CODEC), _CODEC_BASE[0], _LAYOUT_SIG[0]
    try:
        codec_apply_phase({k: v for k, v in (phase_knobs or {}).items() if k in CODEC}, rows, "layout signature")
        return _codec_sig_now()
    finally:
        CODEC.clear()
        CODEC.update(saved)
        _CODEC_BASE[0], _LAYOUT_SIG[0] = base, lay
        codec_refresh()


def codec_layout_gather(sigs: list, where: str) -> None:
    """All-gather this rank's phase signatures (start-up only) and refuse when any rank differs."""
    if not (dist.is_available() and dist.is_initialized()):   # (every rank takes part, codec on or off)
        return
    sigs = [s.hex() if isinstance(s, bytes) else s for s in sigs]
    allr = [None] * dist.get_world_size()
    dist.all_gather_object(allr, sigs)
    bad = [r for r, a in enumerate(allr) if a != allr[0]]
    if bad:
        raise RuntimeError(f"CODEC layout signature ({where}): ranks {bad} differ from rank 0 in the codec knobs of "
                           f"some phase ({allr[0]} vs {allr[bad[0]]}); every rank must run the same codec settings")
    print(f"CODEC_LAYOUT rank {dist.get_rank()} ({where}): {len(sigs)} phase signatures equal on all "
          f"{len(allr)} ranks", flush=True)


def codec_validate_phase_values(where: str = "phase") -> None:
    """The per-phase codec knobs' values (assembly, integration review round 2): a misspelt value must not silently
    disable a feature (FWD_PRED=rI, BWD_LATTICE=e9) or fail on the first real pack (BWD_CLIP=ninety)."""
    bad = []
    if CODEC["FWD_PRED"] not in ("none", "r1", "r1t", "tab", "r1u", "r1tl", "tabl", "r1tk", "tabk"):
        bad.append(f"FWD_PRED={CODEC['FWD_PRED']!r} (none | r1 | r1t | tab | r1u | r1tl | tabl | r1tk | tabk)")
    if CODEC["FWD_PRED"] in ("r1tl", "tabl", "r1tk", "tabk") and \
            CODEC.get("FWD_LIFT_S2ROWS", "all") not in ("all", "quarter"):
        bad.append(f"FWD_LIFT_S2ROWS={CODEC['FWD_LIFT_S2ROWS']!r} (all | quarter)")     # feat/comp-lift
    for k in ("FWD_LATTICE", "BWD_LATTICE"):
        if CODEC[k] not in ("none", "e8"):
            bad.append(f"{k}={CODEC[k]!r} (none | e8)")
    if str(CODEC["ANS"]) not in ("0", "", "fwd", "bwd", "both"):
        bad.append(f"ANS={CODEC['ANS']!r} (0 | fwd | bwd | both)")
    for k in ("FWD_CLIP", "BWD_CLIP"):
        v = str(CODEC[k])
        if v not in ("absmax", "auto"):
            try:
                ok = math.isfinite(float(v)) and float(v) > 0     # (confirmation review item 4: inf / nan refused)
            except ValueError:
                ok = False
            if not ok:
                bad.append(f"{k}={v!r} (absmax | auto | a positive number)")
    for k in ("ENC_FOLD", "DEC_FUSE", "REPLAY_ENC", "HDR_ONEREAD"):
        if not isinstance(CODEC[k], bool):
            bad.append(f"{k}={CODEC[k]!r} (0 | 1)")
    if bad:
        raise ValueError(f"CODEC {where}: invalid phase knob values: " + "; ".join(bad))


def codec_startup_agreement() -> None:
    """Integration review round 2, item 2: before the first shape-dependent transfer, every rank (codec on or off)
    all-gathers, for every scheduled phase, (switch tick, physical message rows, frame rows, that phase's per-phase
    codec knobs) plus the start-up codec signature (every CODEC knob incl. CODEC on / off, K, layout) and refuses on
    any difference. The MBSW plan loop later gathers the installed phases' signatures again."""
    if MBSW_ON:
        plan = [(t, ph["rows"], ph) for t, ph in mbsw_parse(PIPE_MBSW_SCHEDULE)]
    else:
        plan = [(0, message_geometry()[0], {})]    # (confirmation review item 2: the physical message rows)
    ent = [_codec_sig_now().hex(), repr(("MBSW", bool(MBSW_ON), PIPE_MBSW_SCHEDULE))]
    for t, rows, ph in plan:
        ent.append(repr((t, rows, CODEC["FRAME_ROWS"] or rows,
                         sorted((k, repr(ph.get(k, CODEC.get(k)))) for k in _MBSW_CODEC_KNOBS))))
    codec_layout_gather(ent, "start-up, every phase before the first transfer")


def codec_phase_refresh(where: str = "phase switch") -> None:
    """Every derived flag and per-configuration refusal of the installed codec knobs (one call after all of a
    phase's setters: knobs set one at a time can pass through a combination that is refused)."""
    codec_validate_phase_values(where)
    codec_refresh()
    codec_check_pipe_knobs()
    codec_check_ans_knobs()
    replay_skip_check()
    _codec_layout_check(where)


def codec_apply_phase(overrides: dict, rows: int = None, where: str = "phase switch"):
    """THE phase switch of the codec (the trainer calls it on every rank at a drained, synchronised switch, like the
    message-size switch; codec_prewarm_phases goes through it too, so pre-warm and run cannot diverge): CODEC
    overrides (keys without the CODEC_ prefix) and the new physical message size `rows` (rows per message; the frame
    size is CODEC_FRAME_ROWS or the message), then every derived flag (codec_refresh) and every per-configuration
    refusal (pipe knobs incl. R1's, rANS, replay skipping, the layout check). The trainer must in addition drain
    old-shape work (incl. parked recompute replays: a validation cut alone is not a drain, it can retain in-flight
    training work) and rebuild its static wire metadata, receive buffers and schedule geometry for the new size.
    Every phase must have been pre-warmed by codec_prewarm_phases with the same (overrides, rows).
    The overrides are relative to the run's start-up knobs (captured by codec_prewarm_phases, else at the first
    call), not to the previous phase:
    a phase is the start-up CODEC + its overrides whatever ran before it, so the pre-warm (which visits the phases in
    its own order) and the run reach the same configuration. Without `rows` the message size stays as it is."""
    if _CODEC_BASE[0] is None:
        _CODEC_BASE[0] = dict(CODEC)
    cur = CODEC["MSG_ROWS"]
    CODEC.clear()
    CODEC.update(_CODEC_BASE[0])
    for k, v in overrides.items():   # the MBSW setters where the knob is a per-phase knob (one install path)
        (_MBSW_SETTERS[k] if k in _MBSW_SETTERS and k in _MBSW_CODEC_KNOBS else (lambda v, k=k: CODEC.__setitem__(k, v)))(v)
    CODEC["MSG_ROWS"] = cur if rows is None else (CODEC["FRAME_ROWS"] or rows)
    codec_phase_refresh(where)


_CODEC_BASE = [None]    # the run's start-up CODEC (codec_apply_phase's overrides are relative to it)
_PREWARM_PK = [0]       # running peak across codec_gpufuse_prewarm's counter reset
_PREWARM_MEM = {}       # the last codec_prewarm_phases: peak / net / persistent bytes (check_codec_asm `memory`)


def codec_persistent_bytes(by_name: bool = False):
    """Device bytes the codec keeps between messages in its module-level caches (tensors in dicts / lists of the
    codec's state: R1's reused buffers and fingerprint terms, rANS / E8 heads, E8 statistics, the fused class coder's
    layouts, ...): the total, or {cache name: MiB} with by_name."""
    seen, tot, per = set(), 0, {}

    def walk(v, name, depth=0):
        nonlocal tot
        if torch.is_tensor(v):
            if v.is_cuda and v.untyped_storage().data_ptr() not in seen:
                seen.add(v.untyped_storage().data_ptr())
                nb = v.untyped_storage().nbytes()
                tot += nb
                per[name] = per.get(name, 0) + nb
        elif depth < 4 and isinstance(v, dict):
            for x in v.values():
                walk(x, name, depth + 1)
        elif depth < 4 and isinstance(v, (list, tuple)):
            for x in v:
                walk(x, name, depth + 1)
    for name, v in list(globals().items()):
        if name.startswith("_") and name[1:2].isupper() and isinstance(v, (dict, list)):
            walk(v, name)
    if by_name:
        return {k: round(b / 2 ** 20, 2) for k, b in sorted(per.items(), key=lambda kv: -kv[1]) if b >= 2 ** 16}
    return tot


def codec_seed_budget_plan(ticks: int, val_rows: int) -> dict:
    """codec_check_seed_budget's phases= / e8= / val_rows= for the pre-warmed phase plan: the worst phase (smallest
    frames, every leg that draws seeds in any phase) for all ticks plus 16 (pipeline fill and cross-tick work), and per
    validation cut the physical validation rows of the largest phase message (every message of `rows` rows, the stream
    validation's context overlap and padding included), so the budget counts what the run can draw."""
    plan = _PHASE_PLAN or [dict(rows=CODEC["MSG_ROWS"], frame_rows=CODEC["MSG_ROWS"], fwd=_draws_seeds(False),
                                bwd=_draws_seeds(True), e8=_lattice(False) or _lattice(True))]
    def phys(rows):
        ctx = min(val_ctx_rows(), rows // 2) if STREAM else 0
        return -(-val_rows // (rows - ctx)) * rows
    fr = min(p["frame_rows"] for p in plan)
    return dict(phases=[(ticks + 16, fr, any(p["fwd"] for p in plan), any(p["bwd"] for p in plan))],
                e8=any(p["e8"] for p in plan), val_rows=max(phys(p["rows"]) for p in plan))


def codec_startup_phases(rows: int = None) -> list:
    """The default phase list of a run: the current knobs at the PHYSICAL message size `rows` (the trainer's mbs; a
    message of rows is rows / FRAME_ROWS frames: round-2 item 4a) and at every CODEC_PREWARM_ROWS size."""
    return [({}, r) for r in dict.fromkeys([rows or CODEC["MSG_ROWS"]] + codec_prewarm_rows())]


def codec_assembly_active() -> bool:
    """Any assembly feature in this run: a byte saver on at start-up or in a scheduled MBSW phase, or an explicit
    CODEC_PREWARM_ROWS. False: the run starts exactly as the base (no assembly pre-warm work, memory or lines)."""
    if _ASM_ACTIVE[0] is not None:    # (confirmation review item 1: decided ONCE at start-up, from the start-up knobs
        return _ASM_ACTIVE[0]         # and every scheduled phase; never re-parsed against an installed phase)
    _ASM_ACTIVE[0] = _codec_assembly_active_now()
    return _ASM_ACTIVE[0]


_ASM_ACTIVE = [None]


def _codec_assembly_active_now() -> bool:
    if not CODEC_ON:
        return False
    on = lambda c: (str(c.get("ANS", "0")) not in ("0", "") or c.get("FWD_LATTICE") == "e8" or
                    c.get("BWD_LATTICE") == "e8" or c.get("FWD_PRED") in ("r1", "r1t", "tab", "r1u", "r1tl", "tabl", "r1tk", "tabk"))
    if on(CODEC) or codec_prewarm_rows():
        return True
    if MBSW_ON:
        return any(on({**CODEC, **ph}) for _, ph in mbsw_parse(PIPE_MBSW_SCHEDULE))
    return False


def codec_prewarm_rows() -> list:
    """CODEC_PREWARM_ROWS as a list of ints (empty: none)."""
    return [int(v) for v in str(CODEC["PREWARM_ROWS"]).split(",") if v.strip()]


def _codec_unscored_save():
    """Every codec counter / timer an unscored pass (the diagnostic validation, the paired raw readout) must leave as
    it found it (confirmation review item 6): seq, HUFF_CHECK count, CODEC_TIME, codec statistics, E8 / R1 / rANS /
    class-coder / gpufuse counters."""
    return (_CODEC_SEQ[0], _HUFF_CHECKED[0], CODEC_TIME[0],
            {k: (v.clone() if torch.is_tensor(v) else v) for k, v in _CODEC_STATS.items()}, _e8_stats_save(),
            dict(_R1_STATS), dict(_ANS_STATS), list(_ANS_CHECKED), dict(_HCF_STATS), collections.Counter(_GF_STATS),
            dict(_TAB_STATS), collections.Counter(_TAB_BYTES))     # (feat/comp-tables: validation-frame counters)


def _codec_unscored_load(st) -> None:
    seq, chk, ctime, cs, e8, r1s, ans, achk, hcf, gfs, tabs, tabb = st
    _CODEC_SEQ[0], _HUFF_CHECKED[0], CODEC_TIME[0] = seq, chk, ctime
    _CODEC_STATS.clear()
    _CODEC_STATS.update(cs)
    _e8_stats_load(e8)
    sw = max(_ANS_STATS.get("switched_off", 0), ans.get("switched_off", 0))   # a real switch-off during the pass stays
    for d, v in ((_R1_STATS, r1s), (_ANS_STATS, ans), (_HCF_STATS, hcf), (_GF_STATS, gfs), (_TAB_STATS, tabs),
                 (_TAB_BYTES, tabb)):
        d.clear()
        d.update(v)
    _ANS_STATS["switched_off"] = sw
    _ANS_CHECKED[:] = achk


def _codec_state_save():
    """Everything a pre-warm pack / unpack moves: the seed sequence, the stage holder, counters, receiver tables.
    feat/comp-tables: also enters SCRATCH mode for every registered piece of predictor state (the stored tables, and
    whatever later branches register): until _codec_state_load, every access goes to scratch state, so a pre-warm or
    the MBSW rehearsal (a drained training tick on validation tokens) cannot leave a trace in the run's state."""
    import copy
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
    st = (dict(CODEC), _CODEC_SEQ[0], _CODEC_STAGE[0], dict(_ANS_STATS), dict(_HCF_STATS), _HUFF_CHECKED[0],
          _e8_stats_save(), copy.deepcopy(_ANS_PREV), {k: v.clone() for k, v in _CODEC_STATS.items()}, rng,
          list(_ANS_CHECKED), CODEC_TIME[0], dict(_R1_STATS), collections.Counter(_GF_STATS))
    _pred_state_scratch_enter()     # (last: a failing snapshot leaves no level entered; fix round 2, item 2)
    return st


def _codec_state_load(st):
    c, seq, stage, ans, hcf, chk, e8, prev, cs, rng, achk, ctime, r1s, gfs = st
    try:
        _pred_state_scratch_exit()          # feat/comp-tables: scratch predictor state dropped, the run's untouched
    finally:                                # (the rest is restored even if a leave hook raised; item 2)
        _codec_state_load_rest(c, seq, stage, ans, hcf, chk, e8, prev, cs, rng, achk, ctime, r1s, gfs)


def _codec_state_load_rest(c, seq, stage, ans, hcf, chk, e8, prev, cs, rng, achk, ctime, r1s, gfs):
    _GF_STATS.clear()                       # (round-2 item 6: the synthetic header reads are not the run's)
    _GF_STATS.update(gfs)
    CODEC_TIME[0] = ctime                   # (TIMING_DETAIL: the pre-warm is not codec time of the run)
    _R1_STATS.clear()
    _R1_STATS.update(r1s)
    ans["switched_off"] = max(ans.get("switched_off", 0), _ANS_STATS.get("switched_off", 0))   # real disable events
    # survive (the rehearsal's frame counts do not; _ANS_OFF, the per-(device, size) switch-off, is never reset)
    torch.set_rng_state(rng[0])             # an sr leg's pack draws from the global generators
    if rng[1] is not None:
        torch.cuda.set_rng_state(rng[1])
    _ANS_CHECKED[:] = achk
    CODEC.clear()
    CODEC.update(c)
    codec_refresh()
    _CODEC_SEQ[0], _CODEC_STAGE[0], _HUFF_CHECKED[0] = seq, stage, chk
    _ANS_STATS.clear()
    _ANS_STATS.update(ans)
    _HCF_STATS.clear()
    _HCF_STATS.update(hcf)
    _e8_stats_load(e8)
    _ANS_PREV.clear()
    _ANS_PREV.update(prev)
    _CODEC_STATS.clear()
    _CODEC_STATS.update(cs)


def _codec_prewarm_body(device, rows: int, fr_rows: int) -> int:
    """One phase of the codec pre-warm at the INSTALLED knobs (codec_prewarm_phases after codec_apply_phase, or
    mbsw_prewarm after mbsw_install): the parents' pre-warms at the frame size, then a real pack + unpack of a
    synthetic `rows`-row message on both legs, the forward replay's plain body and a Huffman flag-0 body. Moves the
    seed sequence, stage holder and counters: the caller restores them. Returns the number of messages coded."""
    global CODEC_R1_PLUMB
    nfr = 0
    z = x = pl = r1ids = q = blob = gen = None
    if True:
        _CODEC_STAGE[0] = 3                # a middle stage: both legs have a boundary on both sides
        _PREWARM_E8[0] |= _lattice(False) or _lattice(True)
        if CODEC_FWD_PRED_ON:              # (a phase with R1: the id hand-off stays on for the whole run)
            CODEC_R1_PLUMB = True
        codec_ans_prewarm(device, [fr_rows])   # the parents' pre-warms at this phase's knobs and frame size
        codec_fused_prewarm(device)            # (reads CODEC["MSG_ROWS"])
        codec_e8_prewarm(device, rows=[fr_rows])
        codec_r1_prewarm(device, rows=[fr_rows])   # feat/comp-r1
        _PREWARM_PK[0] = max(_PREWARM_PK[0], torch.cuda.max_memory_allocated(device))   # (gpufuse's pre-warm
        # resets the peak counter: codec_prewarm_phases keeps the running maximum)
        codec_gpufuse_prewarm(device, rows=[fr_rows])   # feat/comp-gpufuse (its kernels are size-agnostic)
        codec_summary_prewarm(device)          # (the validating Huffman header kernel, both variants)
        K = CODEC["K"]
        gen = torch.Generator(device=device).manual_seed(rows)
        for backward in (False, True):
            # (pre-warm memory: the fp32 draw is freed before the pack, so the pre-warm's peak is the codec's own)
            z = torch.randn(rows, CODEC_T, K, generator=gen, device=device)
            z.mul_(torch.exp2(torch.randn(1, 1, K, generator=gen, device=device)) * (1e-3 if backward else 1.0))
            x = torch.zeros(rows, CODEC_T, K + 1, dtype=torch.bfloat16, device=device)
            x[..., :K].copy_(z)
            z = None
            r1ids = None
            if not backward and (CODEC_R1_PLUMB or CODEC_FWD_PRED_ON):   # R1's id hand-off (repeated ids: means)
                r1ids = torch.randint(0, 2048, (rows, CODEC_T), generator=gen, device=device, dtype=torch.int32)
                _r1_ids("tx", r1ids)
            pl, _ = pack(x, backward)
            if r1ids is not None:
                _r1_ids("rx", r1ids)
            unpack(pl, (x.shape, x.dtype), backward)
            nfr += 1
            if not backward and _ans(False):
                tok = _ans_replay.set(True)
                try:
                    if r1ids is not None:
                        _r1_ids("tx", r1ids)
                    pl, _ = pack(x, backward)
                    if r1ids is not None:
                        _r1_ids("rx", r1ids)
                    unpack(pl, (x.shape, x.dtype), backward)
                finally:
                    _ans_replay.reset(tok)
            pl = None
            bits = _leg(backward)[0]
            if _huff(backward) and bits is not None:       # the per-channel Huffman body (flag 0) of real codes
                n = rows * CODEC_T
                q = (torch.randn(n, K, generator=gen, device=device) * 8 + 2 ** (bits - 1)).round().clamp(
                    0, 2 ** bits - 1).to(torch.uint8)
                blob = _huff_enc(q, [2 ** bits] * K, _huff_g(backward))
                _huff_dec(F.pad(blob, (0, 8)), n, [2 ** bits] * K, _huff_g(backward))
    return nfr


def codec_prewarm_installed(device, rows: int = None) -> int:
    """mbsw_prewarm's codec sub-step: _codec_prewarm_body at the installed phase (rows: the message rows; default the
    installed message size) on a middle-stage holder; the caller (mbsw_prewarm) restores the codec state."""
    if not (CODEC_ON and device.type == "cuda"):
        return 0
    if not codec_assembly_active():
        codec_fused_prewarm(device)          # (the base's codec sub-step: class coder at this frame size)
        return 0
    rows = rows or globals().get("mbs") or CODEC["MSG_ROWS"]
    st = _CODEC_STAGE[0]
    try:
        n = _codec_prewarm_body(device, rows, CODEC["MSG_ROWS"])
    finally:
        _CODEC_STAGE[0] = st
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    _ans_warm_rebase()                      # feat/comp-lift
    return n


def codec_prewarm_phases(device, phases) -> int:
    """Assembly: pre-warm every codec configuration a run will switch between (knobs overridden per phase, between
    messages, without a restart): phases = [(CODEC overrides without the CODEC_ prefix, frame rows), ...]. Per phase:
    the knob refusals (a phase configuration that cannot run is refused here, before the clock), the parents'
    pre-warms at that frame size, and a real pack + unpack of a synthetic message on both legs (plus the forward
    replay's plain body and a Huffman flag-0 body of the same codes), so that no kernel compiles after the clock starts
    (check_codec_asm.py `phases` counts Triton compiles to 0 after this). Restores CODEC, the seed sequence, the
    stage holder, counters and receiver state. Returns the number of frames coded."""
    if not (CODEC_ON and device.type == "cuda" and phases):
        return 0
    t0 = time.perf_counter()
    _codec_layout_check("start-up")        # the run's own layout (the first call records it)
    torch.cuda.synchronize(device)
    mem0, pers0 = torch.cuda.memory_allocated(device), codec_persistent_bytes()
    torch.cuda.reset_peak_memory_stats(device)   # (the pre-warm's own peak; it runs before the trainer measures)
    saved = _codec_state_save()
    try:                                   # (everything after the save restores it: review of c464d3c, item 6)
        _CODEC_BASE[0] = dict(CODEC)       # the run's start-up knobs: every phase is these + its overrides
        nfr, lines = 0, []
        _PREWARM_PK[0] = 0
        _PHASE_PLAN.clear()                # (the plan of this call; MBSW's plan loop appends its phases)
        for over, rows in phases:
            codec_apply_phase(over, rows, f"pre-warm phase {over} at {rows} rows")
            fr_rows = CODEC["MSG_ROWS"]        # rows per frame (a message of `rows` rows is rows // fr_rows frames)
            _PHASE_PLAN.append(dict(rows=rows, frame_rows=fr_rows, fwd=_draws_seeds(False), bwd=_draws_seeds(True),
                                    e8=_lattice(False) or _lattice(True)))
            nfr += _codec_prewarm_body(device, rows, fr_rows)
            lines.append(f"{rows} rows {over or 'base knobs'}")
        torch.cuda.synchronize(device)
    finally:
        _codec_state_load(saved)
        _r1_bufs_prune()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()           # every temporary of the pre-warm back to the device
        _ans_warm_rebase()                 # feat/comp-lift
    peak = max(_PREWARM_PK[0], torch.cuda.max_memory_allocated(device)) - mem0
    pers = codec_persistent_bytes()
    net = torch.cuda.memory_allocated(device) - mem0
    _PREWARM_MEM.update(peak=peak, net=net, persistent=pers - pers0, persistent_total=pers)
    print(f"CODEC_PREWARM rank {_CODEC_STAGE[0]}: memory: peak +{peak / 2 ** 20:.1f} MiB above the model, net "
          f"+{net / 2 ** 20:.1f} MiB after return, of which codec caches +{(pers - pers0) / 2 ** 20:.1f} MiB "
          f"(total {pers / 2 ** 20:.1f} MiB: {codec_persistent_bytes(True)})", flush=True)
    print(f"CODEC_PREWARM rank {_CODEC_STAGE[0]}: {len(phases)} phase configurations pre-warmed ({nfr} messages) in "
          f"{time.perf_counter() - t0:.2f} s: " + "; ".join(lines), flush=True)
    return nfr


def codec_ans_line(where: str) -> str:
    """One line of this rank's cumulative rANS frame counts (CODEC_ANS) and of the kernels compiled after the
    pre-warm (on the clock; 0 when the pre-warm covered every specialisation)."""
    late = _ans_late_compiles()
    if late:
        _ans_note("kernel compile after the pre-warm", f"{late} rANS kernel binaries compiled after codec_ans_prewarm "
                                                       f"(on the clock)")
    return f"CODEC_ANS rank {_CODEC_STAGE[0]} {where}: frames " + ", ".join(f"{k} {v}" for k, v in _ANS_STATS.items()) \
        + f"; kernels compiled after the pre-warm {late}"


def codec_check_ans_knobs():
    """Start-up refusal of a CODEC_ANS setting that a leg cannot carry (it would otherwise be ignored), and of
    CODEC_ANS_TABLES=prev (a frame decoded out of order at a validation cut finds no source tables: the H100 canary
    musica-inn 255352 stopped there; reachable for tests and the offline bench through CODEC_ANS_PREV_TESTONLY=1)."""
    assert CODEC["ANS"] in ("0", "", "fwd", "bwd", "both"), f"CODEC_ANS={CODEC['ANS']!r} (0 | fwd | bwd | both)"
    if CODEC["ANS"] in ("0", ""):           # assembly: the rANS options are validated only when rANS is on (recipes that
        return                              # do not use it keep starting whatever they inherit)
    assert CODEC["ANS_TABLES"] in ("msg", "prev"), f"CODEC_ANS_TABLES={CODEC['ANS_TABLES']!r} (msg | prev)"
    assert CODEC["ANS_TABLES"] == "msg" or _ANS_PREV_TESTONLY[0], \
        ("CODEC_ANS_TABLES=prev is refused: tables from the previous frame need every frame of a leg decoded in send "
         "order, which the pipeline does not guarantee (validation cuts); use CODEC_ANS_TABLES=msg")
    for backward in (False, True):
        if CODEC_ON and CODEC["ANS"] in ("both", "bwd" if backward else "fwd"):
            leg = "gradient" if backward else "forward"
            assert _huff(backward), (f"CODEC_ANS={CODEC['ANS']!r}: the {leg} leg needs CODEC_HUFF > 0 and the *_BITS "
                                     f"quantiser (the rANS body is a body of the Huffman frame, its fallback)")
            assert not _tscale(backward), f"CODEC_ANS: the {leg} leg must not use CODEC_TSCALE (no scale-byte column)"
            use_ch, use_cls, nb = _ans_cfg(backward)
            assert not use_cls or _leg(backward)[0] >= 2, "CODEC_ANS: a class context needs codes of >= 2 bits"
    assert CODEC["ANS_STEPS"] >= 32, f"CODEC_ANS_STEPS={CODEC['ANS_STEPS']}: at least 32 symbols per lane"
    assert CODEC["ANS_E8"] in ("cos", "ud"), f"CODEC_ANS_E8={CODEC['ANS_E8']!r} (cos | ud)"
    for backward in (False, True):          # feat/comp-asm-probe: E8 legs through rANS: self-contained tables only
        if CODEC_ON and CODEC["ANS"] in ("both", "bwd" if backward else "fwd") and _lattice(backward):
            assert CODEC["ANS_TABLES"] == "msg", "CODEC_ANS on an E8 leg (CODEC_*_LATTICE=e8) needs CODEC_ANS_TABLES=msg"
codec_check_ans_knobs()


def _ans_battery(K: int):
    """Frames of the start-up self-test: [(q [n, K] uint8, u [n, K] or None, bits, cfg)] on the CPU, the same in every
    process: random, skewed, degenerate (one symbol), every symbol of the alphabet in one context, one token in the top
    class, every context set, rtn (no dither), bits 3 / 4 / 6 / 8; lanes of 64 steps (several groups per channel, and
    a short reference loop)."""
    gen = torch.Generator().manual_seed(7)
    out = []
    for bits, n, kind, cfg in ((8, 1024, "gauss", (True, False, 4)), (8, 1024, "gauss", (False, True, 4)),
                               (8, 2048, "wide", (True, True, 2)), (8, 1024, "one", (True, False, 4)),
                               (8, 1024, "all", (False, False, 1)), (6, 1024, "spike", (False, True, 4)),
                               (4, 1024, "uniform", (True, True, 8)), (3, 2048, "gauss", (False, True, 1)),
                               (8, 4096, "gauss", (True, True, 4)), (8, 1024, "rtn", (True, True, 4))):
        h = 2 ** (bits - 1)
        if kind in ("gauss", "rtn"):
            q = (torch.randn(n, K, generator=gen) * (h / 16) * torch.rand(n, 1, generator=gen) * 4 + h).round()
        elif kind == "wide":
            q = torch.randn(n, K, generator=gen) * h / 2 + h
        elif kind == "one":
            q = torch.full((n, K), float(h))
        elif kind == "all":
            q = torch.arange(n * K).view(n, K) % 256 * 1.0
        elif kind == "spike":
            q = torch.full((n, K), float(h))
            q[n // 3] = 2 * h - 1
        else:
            q = torch.randint(0, 2 * h, (n, K), generator=gen).float()
        q = q.clamp(0, 2 * h - 1).to(torch.uint8)
        u = None if kind == "rtn" else torch.rand(n, K, generator=gen) - 0.5
        out.append((q, u, bits, cfg))
    return out


def _ans_selftest(dev, Kn) -> int:
    """Every battery frame: the Triton encoder's body equals the torch reference's byte for byte; the Triton decoder
    (from an exact buffer and from inside a larger one) and the reference decoder give q back; a corrupted word makes
    the Triton decoder refuse. Raises on any difference (checks run under python -O too)."""
    cases = _ans_battery(CODEC["K"])
    for q, u, bits, cfg in cases:
        qd, ud = q.to(dev), (u.to(dev) if u is not None else None)
        body, _ = _ans_body_enc(qd, ud, bits, cfg, Kn, steps=64)
        ref, _ = _ans_body_enc(qd, ud, bits, cfg, None, steps=64)
        if not torch.equal(body, ref):
            raise RuntimeError(f"rANS self-test: Triton encoder bytes differ from the reference (bits {bits}, cfg {cfg})")
        for by in (body, F.pad(body, (3, 9), value=255)[3:]):
            for k in (Kn, None):
                back = _ans_body_dec(by, q.shape[0], q.shape[1], bits, ud, k)[0]
                if not torch.equal(back, qd):
                    raise RuntimeError(f"rANS self-test: decoder {'Triton' if k else 'reference'} round trip failed "
                                       f"(bits {bits}, cfg {cfg})")
        bad = body.clone()
        bad[-3] ^= 0x5A                      # a flipped word of the last group must be refused
        try:
            _ans_body_dec(bad, q.shape[0], q.shape[1], bits, ud, Kn)
        except RuntimeError:
            pass
        else:
            raise RuntimeError(f"rANS self-test: the decoder accepted a corrupted frame (bits {bits}, cfg {cfg})")
    # CODEC_ANS_TABLES=prev: a tagged self-contained frame (mode 2), then a frame coded with its tables (mode 1) that
    # has symbols outside them (escapes)
    (qa, ua, bits, cfg), (qb, ub, _, _) = cases[8], cases[0]
    qa, ua = qa.to(dev), ua.to(dev)
    qb = torch.cat([qb, qb, qb, qb]).to(dev)
    qb[5] = 255
    qb[77, 3] = 0
    ub = torch.cat([ub, ub.flip(0), ub, ub.flip(1)]).to(dev)
    src = None
    for qx, ux, tags in ((qa, ua, (11, 0)), (qb, ub, (12, 11))):
        out = [_ans_body_enc(qx, ux, bits, cfg, k, src, tags, steps=64) for k in (Kn, None)]
        if not torch.equal(out[0][0], out[1][0]) or not all(torch.equal(a, b) for a, b in zip(out[0][1], out[1][1])):
            raise RuntimeError(f"rANS self-test: Triton encoder differs from the reference in table mode {tags}")
        for k in (Kn, None):
            back, cn, tg, _ = _ans_body_dec(out[0][0], qx.shape[0], qx.shape[1], bits, ux, k,
                                            {11: src}.get if src is not None else None)
            if not torch.equal(back, qx) or tg != ((1, 12, 11) if src is not None else (2, 11, 0)) or \
                    tuple(cn[0]) != tuple(cfg) or not all(torch.equal(a, b) for a, b in zip(cn[1], out[0][1])):
                raise RuntimeError(f"rANS self-test: table mode {tags} round trip failed "
                                   f"({'Triton' if k else 'reference'} decoder)")
        src = (cfg, out[0][1])
    return len(cases) + 2


def codec_ans_prewarm(device, rows_list=None) -> None:
    """CODEC_ANS: compile + self-test the kernels, then code and decode one frame of every frame size in rows_list
    (rows per frame; default [CODEC_MSG_ROWS]; a run that changes its message size mid-run passes every size) on each
    rANS leg, with the leg's own rounding, before the clock starts. The kernels specialise only on the frame size and
    the context set (_ans_build's jit), so this compiles every binary that training and validation use;
    codec_ans_line reports any compiled later. An error switches rANS off for that frame size (_ans_switch_off:
    counted and printed; the run starts with those frames on the Huffman coder). One line per rank."""
    if not (CODEC_ON and CODEC["ANS"] not in ("0", "") and device.type == "cuda"):
        return
    t0 = time.perf_counter()
    K = CODEC["K"]
    sizes = list(dict.fromkeys(rows_list or [CODEC["MSG_ROWS"]]))
    Kn = _ans_kernels(device)
    done = []
    if Kn is not None and any(_ans(bw) and _e8_capable(bw) for bw in (False, True)):
        _ans_e8_ready(device)                # assembly: the E8 rANS body's start-up self-test, before the clock
    for rows in sizes:
        n = rows * CODEC_T
        for backward in (False, True):
            if not _ans(backward) or Kn is None:
                continue
            bits, rnd, _ = _leg(backward)
            cfg = _ans_cfg(backward)
            leg = f"{'bwd' if backward else 'fwd'} {rows} rows"
            try:
                gen = torch.Generator().manual_seed(1)
                h = 2 ** (bits - 1)
                q = (torch.randn(n, K, generator=gen) * (h / 8) + h).round().clamp(0, 2 * h - 1).to(torch.uint8)
                q = q.to(device)
                u = (torch.rand(n, K, generator=gen) - 0.5).to(device) if rnd not in ("rtn", "sr") else None
                body, cnts = _ans_body_enc(q, u, bits, cfg, Kn)
                if not torch.equal(_ans_body_dec(body, n, K, bits, u, Kn)[0], q):
                    raise RuntimeError("CODEC_ANS pre-warm: round trip of a full-size frame failed")
                if _e8_capable(backward) and rnd == "dither":   # assembly: the E8 rANS body's expanded bins too
                    ce = (cfg[0], cfg[1], _ans_e8_u(torch.rand(n, K, device=device), cfg[2],
                                                     _ans_e8_mode(backward, K), q=q)[1])
                    body, _ = _ans_body_enc(q, u, bits, ce, Kn)
                    if not torch.equal(_ans_body_dec(body, n, K, bits, u, Kn)[0], q):
                        raise RuntimeError("CODEC_ANS pre-warm: round trip of a full-size E8 frame failed")
                if CODEC["ANS_TABLES"] == "prev":    # the mode-1 (escape) kernel variants too (test-only mode)
                    body, _ = _ans_body_enc(q, u, bits, cfg, Kn, (cfg, cnts), (2, 1))
                    if not torch.equal(_ans_body_dec(body, n, K, bits, u, Kn, {1: (cfg, cnts)}.get)[0], q):
                        raise RuntimeError("CODEC_ANS pre-warm: round trip of a full-size mode-1 frame failed")
            except Exception as e:
                _ans_switch_off(device, n, e, f"pre-warm ({leg})")
                done.append(f"{leg} FAILED (rANS off for this size)")
                continue
            done.append(f"{leg} {bits}-bit ctx {CODEC['ANS_CTX_BWD' if backward else 'ANS_CTX_FWD']} "
                        f"{K * _ans_lanes(n, K)} lanes")
    torch.cuda.synchronize(device)
    if Kn:
        _ANS_WARM[torch.cuda.current_device() if device.index is None else device.index] = _ans_variants(Kn)
    print(f"CODEC_ANS rank {_CODEC_STAGE[0]}: pre-warmed {'; '.join(done) or 'nothing'} ({CODEC_T} tokens per row) in "
          f"{time.perf_counter() - t0:.2f} s; tables {CODEC['ANS_TABLES']}; rANS kernels {'ON' if Kn else 'OFF'}"
          f"{f'; {_ans_variants(Kn)} kernel binaries' if Kn else ''}", flush=True)

# Sub-frame entropy coding. Each z program handles one independent frame/table. The
# inner kernels, CPU tie order for equal counts, class padding and header format
# are the same ones used for a single frame on the wire.
_SUBFRAME_HUFF_KERNELS = {}

def _subframe_entropy_kernels(dev):
    original = _huff_fast(dev)
    if original is None:
        return None
    if dev in _SUBFRAME_HUFF_KERNELS:
        return _SUBFRAME_HUFF_KERNELS[dev]
    import triton
    import triton.language as tl

    hist, lengths, codes, lanelen, write = (original[k] for k in ("hist", "len", "codes", "lanelen", "write"))
    dtab, lut, lanes, decode_bits = (original[k] for k in ("dtab", "lut", "lanes", "dec"))
    def jit(fn):
        args = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        runtime = [a for a in args if a not in ("S", "A", "g")]
        return triton.jit(do_not_specialize=runtime, do_not_specialize_on_alignment=runtime)(fn)

    @jit
    def batch_hist(x, counts, ns, nmax, S: tl.constexpr, A: tl.constexpr):
        f = tl.program_id(2)
        hist(x + f*nmax*S, counts + f*S*A, tl.load(ns + f), S, A, BLOCK=256, CG=8)

    @jit
    def batch_lengths(ws, tmp, scr, ns, S: tl.constexpr, A: tl.constexpr):
        f = tl.program_id(2)
        lengths(ws + f*S*2*A, tmp + f*S*16*A, scr + f*S*16*3*A, tl.load(ns+f), S, A, BLOCK=64)

    @jit
    def batch_codes(ws, scr, tabs, hdr, meta, hw, S: tl.constexpr, A: tl.constexpr):
        f = tl.program_id(2)
        codes(ws + f*S*2*A, scr + f*S*16*3*A, tabs + f*S*A, hdr + f*(hw+4), meta, A, hw, BLOCK=256)

    @jit
    def batch_lanelen(x, tabs, lane, hdr, ns, nmax, hw, S: tl.constexpr, A: tl.constexpr, g: tl.constexpr):
        f = tl.program_id(2)
        lanelen(x + f*nmax*S, tabs + f*S*A, lane + f*(nmax//g), hdr + f*(hw+4) + hw + 1,
                tl.load(ns+f)//g, g*S, S, A, BLOCK=64)

    @jit
    def batch_write(x, tabs, end, lane, buf, widths, bases, ns, nmax, stride, hn,
                    S: tl.constexpr, A: tl.constexpr, g: tl.constexpr):
        f = tl.program_id(2)
        write(x + f*nmax*S, tabs + f*S*A, end + f*(nmax//g), lane + f*(nmax//g), buf + f*stride,
              tl.load(ns+f)//g, g*S, S, A, (g*S+1)//2, 8*hn, tl.load(widths+f), tl.load(bases+f), BLOCK=64)

    @jit
    def batch_dtab(by, offsets, tables, meta, S: tl.constexpr, A: tl.constexpr):
        f=tl.program_id(2)
        dtab(by + tl.load(offsets+f), tables + f*S*(32+A), meta, A, BLOCK=256)

    @jit
    def batch_lut(tables, luts, S: tl.constexpr, A: tl.constexpr):
        f=tl.program_id(2)
        lut(tables + f*S*(32+A), luts + f*2*S*4096, S, A, BLOCK=1024)

    @jit
    def batch_lanes(by, offsets, lane, ns, widths, bases, hn, nlmax, g: tl.constexpr):
        f=tl.program_id(2)
        n=tl.load(ns+f)//g
        w=tl.load(widths+f)
        lanes(by + tl.load(offsets+f) + hn+5, lane + f*nlmax, n, w, (1<<w)-1, tl.load(bases+f),
              (n*w+7)//8, BLOCK=256)

    @jit
    def batch_dec(by, offsets, luts, endlane, lane, out, ns, widths, hn, nlmax,
                  S: tl.constexpr, g: tl.constexpr):
        f=tl.program_id(2)
        n=tl.load(ns+f)//g
        s=tl.load(offsets+f) + hn+5 + (n*tl.load(widths+f)+7)//8
        size=(tl.load(endlane + f*nlmax + n-1)+7)//8
        decode_bits(by+s,luts+f*2*S*4096,endlane+f*nlmax,lane+f*nlmax,
                    out+f*nlmax*((g*S+3)//4),n,g*S,S,(g*S+1)//2,size,BLOCK=64)

    ks = dict(hist=batch_hist, lengths=batch_lengths, codes=batch_codes, lanelen=batch_lanelen, write=batch_write,
              dtab=batch_dtab, lut=batch_lut, lanes=batch_lanes, dec=batch_dec)
    _SUBFRAME_HUFF_KERNELS[dev] = ks
    return ks

def _subframe_blobs(x, counts, a, g):
    """Huffman-code a batch of ragged token sequences. x has shape [frames,max(counts),S]."""
    nf, nmax, s = x.shape
    dev, alph = x.device, [a]*s
    ks = _subframe_entropy_kernels(dev)
    if ks is None or not _huff_fast_fits(nmax,alph,g):
        return [_huff_enc(row[:n],alph,g) for row,n in zip(x,counts)]
    ns = torch.tensor(counts,device=dev,dtype=torch.int32)
    hist = torch.zeros(nf,s,a,device=dev,dtype=torch.int32)
    x = x.contiguous()
    ks["hist"][((s+7)//8,(nmax+255)//256,nf)](x,hist,ns,nmax,s,a,num_warps=4)
    # CPU sort defines the transmitted lengths for equal-frequency symbols.
    sorted_counts, perm = hist.cpu().long().sort(dim=-1)
    meta, ar = _huff_const(alph,dev)
    rank = torch.empty_like(perm).scatter_(2,perm,ar.expand_as(perm))
    ws = torch.cat([sorted_counts,rank],2).int().to(dev)
    scratch = torch.empty(nf*s*16*3*a,device=dev,dtype=torch.int32)
    nodes = torch.empty(nf*s*16*a,device=dev,dtype=torch.int64)
    ks["lengths"][((s*16+63)//64,1,nf)](ws,nodes,scratch,ns,s,a,num_warps=2)
    hn = (a*s+1)//2
    hw = (hn+3)//4
    hdr = torch.zeros(nf,hw+4,device=dev,dtype=torch.int32)
    tab = torch.empty_like(hist)
    ks["codes"][(s,1,nf)](ws,scratch,tab,hdr,meta,hw,s,a,num_warps=1)
    nlmax = nmax//g
    lane = torch.zeros(nf,nlmax,device=dev,dtype=torch.int32)
    grid = ((nlmax+63)//64,1,nf)
    ks["lanelen"][grid](x,tab,lane,hdr,ns,nmax,hw,s,a,g,num_warps=2)
    end = lane.cumsum(1,dtype=torch.int32)
    summary=hdr[:,hw:].tolist()
    # A pathological distribution can exceed the 16 length-limiting rounds in Triton.
    if any(bad for bad,_,_,_ in summary):
        return [_huff_enc(row[:n],alph,g) for row,n in zip(x,counts)]
    bases=[12*g*s-base for _,_,base,_ in summary]
    widths=[max(1,(top-b).bit_length()) for (_,_,_,top),b in zip(summary,bases)]
    sizes=[hn+5+(n//g*w+7)//8+(nb+7)//8 for n,w,(_,nb,_,_) in zip(counts,widths,summary)]
    stride=(max(sizes)+3)//4+2
    buf=torch.zeros(nf,stride,device=dev,dtype=torch.int32)
    buf[:,:hw]=hdr[:,:hw]
    widths_dev,bases_dev=torch.tensor([widths,bases],device=dev,dtype=torch.int32)
    ks["write"][grid](x,tab,end,lane,buf,widths_dev,bases_dev,ns,nmax,stride,hn,s,a,g,num_warps=2)
    return [row[:n] for row,n in zip(buf.view(torch.uint8),sizes)]

def _subframe_read_blobs(by, offsets, counts, s, a, g):
    """Decode a group of same-alphabet streams, with independent byte offsets and row counts."""
    nf, nmax, dev = len(counts), max(counts), by.device
    ks=_subframe_entropy_kernels(dev)
    if ks is None or not _huff_fast_fits(nmax,[a]*s,g):
        return torch.stack([F.pad(_huff_dec(by[o:],n,[a]*s,g)[0].to(torch.uint8),(0,0,0,nmax-n))
                            for o,n in zip(offsets,counts)])
    os_dev,ns=torch.tensor([offsets,counts],device=dev,dtype=torch.int32)
    hn=(a*s+1)//2
    hdr=by[os_dev.long()[:,None]+hn+torch.arange(5,device=dev)]
    widths=hdr[:,4].contiguous().int()
    bases=hdr[:,:4].reshape(-1).contiguous().view(torch.int32)
    meta,_=_huff_const([a]*s,dev)
    tables=torch.empty(nf*s*(32+a),device=dev,dtype=torch.int32)
    ks["dtab"][(s,1,nf)](by,os_dev,tables,meta,s,a,num_warps=1)
    lut=torch.empty(nf*2*s*4096,device=dev,dtype=torch.int16)
    ks["lut"][(s,8,nf)](tables,lut,s,a)
    nlmax=nmax//g
    lane=torch.zeros(nf,nlmax,device=dev,dtype=torch.int32)
    ks["lanes"][((nlmax+255)//256,1,nf)](by,os_dev,lane,ns,widths,bases,hn,nlmax,g)
    end=lane.cumsum(1,dtype=torch.int32)
    gw=(s*g+3)//4
    out=torch.empty(nf,nlmax,gw,device=dev,dtype=torch.int32)
    ks["dec"][((nlmax+63)//64,1,nf)](by,os_dev,lut,end,lane,out,ns,widths,hn,nlmax,s,g,num_warps=2)
    return out.view(torch.uint8)[:,:,:s*g].reshape(nf,nmax,s)

def _subframe_classes(cls):
    counts=torch.zeros(cls.shape[0],7,device=cls.device,dtype=torch.int32)
    counts.scatter_add_(1,cls,torch.ones_like(cls,dtype=torch.int32))
    return counts.tolist(), torch.argsort(cls,dim=1,stable=True)

def _subframe_huff_encode(q, backward):
    """Return one flag plus body per frame using exactly the scalar encoder's shortest-body rule."""
    nf,n,k=q.shape
    dev,g=q.device,_huff_g(backward)
    ordinary=_subframe_blobs(q,[n]*nf,256,g)
    class_bodies=[[] for _ in range(nf)]
    if _huff_class(backward):
        cls=_huff_class_ids(q.reshape(-1,k),8).reshape(nf,n)
        counts,order=_subframe_classes(cls)
        ids=_subframe_blobs(cls[:,:,None].to(torch.uint8),[n]*nf,7,g)
        for parts,blob in zip(class_bodies,ids):
            parts.extend([_i32(blob.numel(),dev),blob])
        for c in range(1,7):
            frames=[f for f in range(nf) if counts[f][c]]
            if not frames:
                continue
            a,off=_huff_class_alph(c,8)
            ns=[counts[f][c] for f in frames]
            padded=[v+(-v)%g for v in ns]
            positions=torch.arange(max(padded),device=dev)
            sel,starts,sizes=torch.tensor([frames,[sum(counts[f][:c]) for f in frames],ns],device=dev)
            src=order[sel[:,None],(starts[:,None]+positions).clamp_max(n-1)]
            sym=torch.where((positions[None,:]<sizes[:,None])[:,:,None],
                            q[sel[:,None],src].to(torch.int16)+(off-128),off).to(torch.uint8)
            blobs=_subframe_blobs(sym,padded,a,g)
            for f,blob in zip(frames,blobs):
                class_bodies[f].extend([_i32(blob.numel(),dev),blob])
    flags=torch.arange(3,device=dev,dtype=torch.uint8)
    outs=[]
    for f,blob in enumerate(ordinary):
        parts=class_bodies[f]
        if parts and sum(x.numel() for x in parts)<min(n*k,blob.numel()):
            outs.append(torch.cat([flags[2:3],*parts]))
        elif blob.numel()<n*k:
            outs.append(torch.cat([flags[:1],blob]))
        else:
            outs.append(torch.cat([flags[1:2],q[f].reshape(-1)]))
    return outs

def _subframe_huff_decode(by, offsets, n, k, backward, flags=None):
    """Read flag 0/1/2 frames in any mixture. Variable-sized bodies retain their original wire order."""
    nf,dev,g=len(offsets),by.device,_huff_g(backward)
    flags=by[torch.tensor(offsets,device=dev)].tolist() if flags is None else flags
    if any(flag & (_E8_MARK | _R1_MARK | (7 << _WMARK_SHIFT)) or flag == 3 for flag in flags):   # E8, R1, rANS or
        # non-8-bit-container frames (the
        raise _E8FramesInBatch()                     # sender's knobs): unpack decodes the message frame by frame
    if any(flag not in (0,1,2) for flag in flags):   # (second review: flag 2 needs no knob here)
        raise ValueError("invalid sub-frame Huffman body flag")
    q=torch.full((nf,n,k),128,device=dev,dtype=torch.uint8)
    ordinary=[f for f,flag in enumerate(flags) if flag==0]
    if ordinary:
        s=_subframe_read_blobs(by,[offsets[f]+1 for f in ordinary],[n]*len(ordinary),k,256,g)
        q[ordinary]=s
    for f,flag in enumerate(flags):
        if flag==1:
            q[f]=by[offsets[f]+1:offsets[f]+1+n*k].view(n,k)
    frames=[f for f,flag in enumerate(flags) if flag==2]
    if not frames:
        return q
    def part_lengths(starts):
        loc=torch.tensor(starts,device=dev)[:,None]+torch.arange(4,device=dev)
        return by[loc].contiguous().view(torch.int32).view(-1).tolist()
    head=[offsets[f]+1 for f in frames]
    headsizes=part_lengths(head)
    cls=_subframe_read_blobs(by,[o+4 for o in head],[n]*len(frames),1,7,g).view(-1,n).long()
    counts,order=_subframe_classes(cls)
    nextpart=[o+4+l for o,l in zip(head,headsizes)]
    for c in range(1,7):
        active=[i for i,count in enumerate(counts) if count[c]]
        if not active:
            continue
        a,off=_huff_class_alph(c,8)
        starts=[nextpart[i] for i in active]
        sizes=part_lengths(starts)
        ns=[counts[i][c] for i in active]
        padded=[v+(-v)%g for v in ns]
        decoded=_subframe_read_blobs(by,[o+4 for o in starts],padded,k,a,g)
        for j,i in enumerate(active):
            start=sum(counts[i][:c])
            q[frames[i],order[i,start:start+ns[j]]]=decoded[j,:ns[j]] + (128-off)
            nextpart[i]+=4+sizes[j]
    return q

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

_E8_STAT_MAX = 1e15      # feat/comp-e8: bound of the inputs the step statistics of an E8 leg see (no fp32 overflow)

def _e8_stat(zf: Tensor, cnt: Tensor, k=None) -> Tensor:
    """feat/comp-e8: the input the step statistics of an E8 leg see: zf (float32) with NaN / +-inf as 0, clamped to
    +-_E8_STAT_MAX; adds the finite inputs at or past the bound to cnt[5]. k: the Triton kernels (one pass,
    bit-identical), else torch."""
    if k:
        zf = zf.contiguous()
        zs, n = torch.empty_like(zf), zf.numel()
        k[2][(-(-n // 2048),)](zf, zs, cnt, n, _E8_STAT_MAX, BLOCK=2048)
        return zs
    zs = torch.nan_to_num(zf, 0.0, 0.0, 0.0).clamp_(-_E8_STAT_MAX, _E8_STAT_MAX)
    cnt[5] += (zs.abs() >= _E8_STAT_MAX).sum()
    return zs

def _e8_stat_input(zf: Tensor, backward: bool) -> Tensor:
    """_e8_stat of a frame zf [fr, T, K], counted in its leg's _E8_STATS entry (any count makes the report raise)."""
    return _e8_stat(zf, _e8_entry(backward, zf.device, zf.shape[0])[2], _e8_fast(zf.device))

# ---- feat/comp-r1: lossless prediction of the forward codes (CODEC_FWD_PRED=r1) ----------------------------------------
# A transform between the forward quantiser's codes and its entropy coder. The quantiser (step, KLT, dither, clamp) and
# the reconstruction are untouched, so the decoded activations are bit-identical to CODEC_FWD_PRED=none; only the
# symbols the coder sees change, and with them `used`.
#   sender   _r1_frame_encode(q, y, u, ids, bits, g) -> (R1 block bytes, sym): q the frame's container codes (uint8,
#            code + half), y its clean coordinates in step units, u its dither, ids its token ids [fr, T];
#            sym = (q - q~ + half) mod 2^bits replaces q at the entropy coder's input (same shape and alphabet).
#   receiver _r1_parse(by, o, ...) -> state, then _r1_restore_qh(sym, u, state, bits) -> qh = (q - half + 1/2) - u from
#            the sender's codes q exactly (the reference implementation's _r1_restore returns q itself).
# Any lossless coder of [n, K] symbols in [0, 2^bits) can sit underneath: the Huffman layer today (flags 0 / 1 / 2); a
# rANS body must be fed sym the same way (refused until wired: _r1_check_knobs). Nothing survives a frame: the id set,
# the means, the predictor and the checks are rebuilt from each frame.
#
# The prediction (normative; integers only, so that sender, receiver, Triton, torch, CPU and every GPU agree):
#   half = 2^(bits-1); c = q - half in [-half, half-1] (centred code); Ud = floor(2^15 u), exact for any normal
#   float32 u, |Ud| <= 2^14 (|u| < 2^-30 counts as 0 on every path: subnormals, flushed by Triton; the dither's
#   smallest nonzero |u| is 2^-25, so real dither never hits it); k = the frame's rounded id mean (codes, clamped to [-half, half-1]) of the token's id, 0 if the id
#   occurs fewer than `min` times in the frame or the means are off;
#     S_t  = 32 (c_t - k_t) + 16 - (Ud_t >> 10)     Q5 of the decoded residual c + 1/2 - u - k; S = 0 before the row
#     P_t  = sum_i sum_j A_i[c, j] S_{t-1-i}[j]      A_i: int16 in Q10, clamped to [-2048, 2047]
#     q~_t = k_t + ((P_t + Ud_t) >> 15)              (>>: arithmetic shift = floor division by a power of two)
#     sym_t = (c_t - q~_t + half) & (2^bits - 1);    inverse  c_t = ((sym_t + q~_t) & (2^bits - 1)) - half
#   q~ approximates floor(k + p + u), the code the quantiser would give the predicted value k + p (p = A s in steps).
#   Bounds: |c - k| <= 2^bits - 1 <= 255 -> |S| <= 2^13; |A| <= 2^11; TAPS x K <= 64 terms -> |P| <= 2^30 and
#   |P + Ud| < 2^31: exact in int32 (the receiver's sequential scan) and in float64 (the sender's batched products:
#   every partial sum is an integer below 2^53, so the summation order of the GEMM cannot change it).
# Frame (forward, CODEC_HUFF): [len i32][seed i32][step][R (KLT)] [R1 block] [body flag u8][body: codes of sym][ids]
#   R1 block = mode u8: 0 -> the body codes q itself (R1 does not pay for this frame, _r1_pays; its side info would
#        overflow the capacity; or a recompute replay's pack, which is never sent);
#   1 -> taps u8 | flags u8 (1 id means, 2 q checksum, 4 means stored plain) | min count u8 | nS i32 | means bytes i32 |
#        id checksum i64 | q checksum i64 (0 unless CODEC_FWD_PRED_CHECK) | A int16 [taps, K, K] (A_i[c, j]) |
#        means: the nS x K symbols k + half in ascending id order, as a Huffman blob (per-channel tables, lanes of g,
#        rows padded with `half` to a multiple of g) or bit-packed (flag 4) when that is smaller.
#   The receiver rebuilds the id set from its own ids (count >= min), and raises if the count or the checksum differs.
_R1_IDS = {"tx": None, "rx": None}  # this microbatch's token ids, set by GPTStage.forward right before the frozen wire
                                    # call (wire_pack / wire_unpack pass no ids); pack / unpack consume them
_R1_HDR = 28                        # bytes of the mode-1 header before A
_R1_STATS = dict(frames=0, fallback=0, replay=0, side=0, decoded=0, checked=0, mismatch=0, mode0_rx=0, mode0_choice=0)
_R1_KERNELS = {}                    # CUDA device index -> (receiver scan, sender kernel)
_R1_ROWS, _R1_WARPS = 1, 4          # scan launch: rows per program, warps (H100: pipeline/bench_codec_r1.py)
_R1_PRED_BT = 32                    # sender's kernel: positions per program
_R1_FIT_STRIDE = 4                  # the predictor is fitted on every 4th row of the frame (+0.007 B/token vs all rows)
# A recompute replay's outbound pack is never sent (replay_scope, _REPLAY: the FAST_REPLAY_SKIP_PACK block), so R1
# does not run there: the frame is coded in mode 0 (or not at all, with FAST_REPLAY_SKIP_PACK).

# Assumption (not checked at run time): every rank runs the same GPU model with the same SM count and the same torch
# build, as in the official one-node 8 x H100 run. torch's CUDA uniform kernel sizes its launch grid from the SM count,
# so the dither for a seed (and with it the dequantiser, and R1's closed-loop decode) depends on the GPU geometry.

def _r1_on(backward: bool) -> bool:
    return CODEC_FWD_PRED_ON and not backward

@torch.compiler.disable
def _r1_ids(side: str, ids) -> None:
    """GPTStage.forward: hand this microbatch's token ids [rows, T] to the next pack (side "tx") or unpack ("rx")."""
    _R1_IDS[side] = ids

def _r1_take(side: str):
    ids, _R1_IDS[side] = _R1_IDS[side], None
    return ids

_R1_P = 2 ** 31 - 1                 # the fingerprint's prime
_R1_UTINY = 2.0 ** -30              # |u| below this counts as 0 in Ud (only subnormals and 0: the dither's smallest
                                    # nonzero |u| is 2^-25; Triton flushes subnormals to zero, torch does not)

def _r1_ud(u: Tensor, dtype=torch.int32) -> Tensor:
    """Ud = floor(2^15 u), with |u| < 2^-30 taken as 0 (identical on torch and Triton paths)."""
    return torch.floor(torch.where(u.abs() < _R1_UTINY, torch.zeros_like(u), u) * 32768.0).to(dtype)

_R1_SUM_K = {}

def _r1_sum_cuda(v: Tensor) -> Tensor:
    """_r1_sum on CUDA in one kernel (partial int64 sums per block, then one sum): the same integer in any order."""
    key = v.device.index if v.device.index is not None else torch.cuda.current_device()
    if key not in _R1_SUM_K:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["v"])
        def r1_fp(v, part, N, BLOCK: tl.constexpr):
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = i < N
            x = ((i.to(tl.int64) * 65599 + 12345) % 2147483647 + tl.load(v + i, mask=m, other=0).to(tl.int64)
                 * 2654435761) % 2147483647
            x2 = x * x % 2147483647
            h = x2 * x2 % 2147483647 * x % 2147483647
            tl.store(part + tl.program_id(0), tl.sum(tl.where(m, h, 0), 0))
        _R1_SUM_K[key] = r1_fp
    v = v.reshape(-1).contiguous()
    n = v.numel()
    part = torch.empty(-(-n // 4096), dtype=torch.int64, device=v.device)
    _R1_SUM_K[key][(part.numel(),)](v, part, n, BLOCK=4096, num_warps=8)
    return part.sum().view(1)

def _r1_sum(v: Tensor) -> Tensor:
    """Order-free fingerprint of a non-negative integer tensor (values < 2^16, < 2^23 elements): int64 [1] =
    sum_i h(i, v_i) with h = x^5 mod p, x = (65599 i + 12345 + 2654435761 v) mod p, p = 2^31 - 1. Every product stays
    below 2^62 and the sum below 2^54, so any reduction order gives the same integer. h is nonlinear in (i, v): a
    permutation of values over positions (ids swapped between places, codes changed in a +1 -1 -1 +1 pattern) changes
    it except with probability ~2^-31 (the positional weights it replaces cancelled on such patterns)."""
    if v.is_cuda and v.dtype in (torch.uint8, torch.int16, torch.int32, torch.int64) and v.numel():
        return _r1_sum_cuda(v)
    v = v.reshape(-1).to(torch.int64)
    key = (v.numel(), v.device)
    if key not in _R1_W:
        _R1_W[key] = (torch.arange(v.numel(), device=v.device, dtype=torch.int64) * 65599 + 12345) % _R1_P
    x = (_R1_W[key] + v * 2654435761) % _R1_P
    x2 = x * x % _R1_P
    return (x2 * x2 % _R1_P * x % _R1_P).sum().view(1)

_R1_W = {}                          # (n, device) -> the fingerprint's positional terms

def _r1_yfix(y: Tensor) -> Tensor:
    """y (step units) as int64 multiples of 2^-20 step: round(2^20 y), y with NaN -> 0 and clamped to +-2^20 first, so
    a sum over < 2^18 tokens stays below 2^58."""
    return torch.round(torch.nan_to_num(y.float()).clamp(-2.0 ** 20, 2.0 ** 20) * 1048576.0).to(torch.int64)

def _r1_mean_codes(sums: Tensor, cnt: Tensor, half: int) -> Tensor:
    """Fixed-point id sums [n, K] int64 and counts [n] -> the rounded means (container codes - half), float64."""
    return torch.nan_to_num(sums.double() / (cnt.unsqueeze(1).double() * 1048576.0)).round().clamp(-half, half - 1)

def _r1_lag(x: Tensor, d: int) -> Tensor:
    """x [fr, T, K] delayed by d positions along the row, zeros before the row start."""
    return torch.cat([torch.zeros_like(x[:, :d]), x[:, :x.shape[1] - d]], 1)

def _r1_id_index(ids: Tensor, cmin: int):
    """Both ends: ids [fr, T] -> (flat ids, counts [V], sel [V] (count >= cmin), kidx [fr T] (the token's row in the
    ascending id set, nS outside it), nS int64 [1], id checksum int64 [1])."""
    f = ids.reshape(-1).to(torch.int64).clamp(0, CODEC_VOCAB - 1)
    cnt = torch.bincount(f, minlength=CODEC_VOCAB)
    sel = cnt >= cmin
    ns = sel.sum().view(1)
    kidx = torch.where(sel[f], (torch.cumsum(sel, 0) - 1)[f], ns)
    return f, cnt, sel, kidx, ns, _r1_sum(f)

def _r1_fit(e: Tensor, s: Tensor, taps: int) -> Tensor:
    """Sender: least squares e_t ~ sum_i A_i s_{t-1-i} over the frame (rows independent, s = 0 before the row start).
    e: clean residuals, s: the decoded residuals the receiver predicts from, float64 [fr, T, K] -> int32 A [taps, K, K]
    in Q10 (what the frame ships; prediction quality only, any A decodes exactly)."""
    K = e.shape[-1]
    X = torch.cat([_r1_lag(s, i + 1) for i in range(taps)], -1).view(-1, taps * K)
    G = torch.nan_to_num(X.T @ X)
    b = torch.nan_to_num(X.T @ e.reshape(-1, K))
    lam = 1e-6 * G.diagonal().mean() + 1e-9
    eye = torch.eye(taps * K, dtype=G.dtype, device=G.device)
    W = torch.linalg.solve_ex(G + lam * eye, b, check_errors=False)[0]    # on the device, no host sync; e ~ X W
    A = torch.nan_to_num(W).T.reshape(K, taps, K).permute(1, 0, 2)       # A_i[c, j] = W[i K + j, c]
    return (A * 1024).round().clamp(-2048, 2047).to(torch.int32).contiguous()

def _r1_predict(c: Tensor, k: Tensor, ud: Tensor, A: Tensor) -> Tensor:
    """Sender: q~ of every token at once from the true codes c (= what the receiver has decoded before token t).
    c, k, ud: int32 [fr, T, K]; A int32 [taps, K, K] -> q~ int32. Float64 GEMMs on integers below 2^31: exact."""
    fr, T, K = c.shape
    p = torch.zeros(fr * T, K, dtype=torch.float64, device=c.device)
    if A.shape[0]:
        s = (32 * (c - k) + 16 - (ud >> 10)).double()
        for i in range(A.shape[0]):
            p += _r1_lag(s, i + 1).view(-1, K) @ A[i].double().T
    return k + ((p.view(fr, T, K).to(torch.int32) + ud) >> 15)

def _r1_symbols(q: Tensor, u: Tensor, k: Tensor, A: Tensor, bits: int) -> Tensor:
    """Sender: the residual symbols of every token at once (each token's history is the true codes, which is what the
    receiver will have decoded). Triton on CUDA (int32, one fused kernel), else the float64 GEMM path."""
    half, mask = 2 ** (bits - 1), 2 ** bits - 1
    if _r1_triton_ok(q, max(1, A.shape[0])):
        fr, T, K = q.shape
        sym = torch.empty(fr, T, K, dtype=torch.uint8, device=q.device)     # contiguous: the kernel writes row-major
        _r1_kernels(q.device)[1][(fr, -(-T // _R1_PRED_BT))](
            q.contiguous(), u.float().contiguous(), k.to(torch.int8).contiguous(), A.to(torch.int32).contiguous(), sym,
            T, K=K, TAPS=A.shape[0], HALF=half, BT=_R1_PRED_BT, num_warps=4)
        return sym
    c = q.to(torch.int32) - half
    qt = _r1_predict(c, k.to(torch.int32), _r1_ud(u), A)
    return ((c - qt + half) & mask).to(torch.uint8)

def _r1_ent_bytes(sym: Tensor, bits: int) -> Tensor:
    """Estimated per-channel Huffman size of sym [..., K] in bytes (float64): n max(H, 1 bit) per channel, H the
    empirical entropy (a per-symbol code never gets below 1 bit: e.g. a constant or two-valued channel)."""
    K, A = sym.shape[-1], 2 ** bits
    idx = sym.reshape(-1, K).long() + A * torch.arange(K, device=sym.device)
    return _r1_hist_bytes(torch.bincount(idx.reshape(-1), minlength=K * A).view(K, A))

def _r1_hist_bytes(h: Tensor) -> Tensor:
    """_r1_ent_bytes from per-channel histograms h [K, A] (any device)."""
    h = h.double()
    n = h.sum(1)
    p = h / n.clamp_min(1).unsqueeze(1)
    H = -(torch.where(h > 0, p * p.log2(), torch.zeros_like(p))).sum(1)
    return (n * H.clamp_min(1.0)).sum() / 8

def _r1_hist_bytes_np(h) -> float:
    """_r1_hist_bytes in NumPy (the fused sender's host side; an empty bin adds 0 * log2(1e-300) = -0)."""
    h = h.astype(np.float64)
    n = h.sum(1)
    p = h / np.maximum(n, 1)[:, None]
    H = -(p * np.log2(np.maximum(p, 1e-300))).sum(1)
    return float((n * np.maximum(H, 1.0)).sum() / 8)

def _np_finite(a):
    """np.nan_to_num(a), skipping the copy when a is finite (the usual case)."""
    return a if np.isfinite(a).all() else np.nan_to_num(a)

def _r1_pays(q: Tensor, sym: Tensor, bits: int, side: int) -> bool:
    """Sender: send mode 1 only if the residual symbols' estimated saving (_r1_ent_bytes of q minus that of sym, whose
    Huffman overheads are alike) exceeds the R1 block it costs; otherwise the frame goes out in mode 0. On the
    production shape the saving is ~5x the block; tiny or constant frames, or a saturated A, lose and take mode 0."""
    return _r1_pays_bytes(float(_r1_ent_bytes(q, bits)), float(_r1_ent_bytes(sym, bits)), side)

def _r1_pays_bytes(q_bytes: float, sym_bytes: float, side: int) -> bool:
    if q_bytes - sym_bytes > side:
        return True
    _R1_STATS["mode0_choice"] += 1
    return False

def _r1_frame_encode_ref(q: Tensor, y: Tensor, u: Tensor, ids, bits: int, g: int):
    """Sender, one frame: q uint8 [fr, T, K] (container codes, code + half), y float [fr, T, K] (clean coordinates in
    step units), u float32 [fr, T, K] (the frame's dither), ids [fr, T] (None when the means are off), g the leg's
    Huffman lane size -> (R1 block, uint8; sym uint8 [fr, T, K]), or (None, q) when R1 does not pay for this frame
    (_r1_pays: it goes out in mode 0). Format and arithmetic at the top of this section."""
    fr, T, K = q.shape
    dev = q.device
    half, mask = 2 ** (bits - 1), 2 ** bits - 1
    taps, means, cmin, check = (CODEC["FWD_PRED_TAPS"], CODEC["FWD_PRED_MEANS"], CODEC["FWD_PRED_MIN"],
                                CODEC["FWD_PRED_CHECK"])
    zero = torch.zeros(1, dtype=torch.int64, device=dev)
    k, nS, idsum, mblock, mplain = torch.zeros(fr, T, K, dtype=torch.int8, device=dev), 0, zero, None, False
    if means:
        if not (ids is not None and tuple(ids.shape) == (fr, T)):
            raise AssertionError(f"CODEC_FWD_PRED=r1 id means need this frame's token ids [{fr}, {T}], got {None if ids is None else ids.shape}")
        f, cnt, sel, kidx, ns, idsum = _r1_id_index(ids.to(dev), cmin)
        sid = sel.nonzero().squeeze(1)                                             # the id set, ascending (one sync)
        nS = sid.numel()
        if nS:      # exact fixed-point sums (y in units of 2^-20 step, int64): any order of the atomic adds gives the
                    # same sums, so the rounded means, A and the bytes are reproducible (float sums flipped a mean now
                    # and then: the same frame repacked gave frames 1 byte apart)
            sums = torch.zeros(CODEC_VOCAB, K, dtype=torch.int64, device=dev).index_add_(0, f, _r1_yfix(y.reshape(-1, K)))
            mv = _r1_mean_codes(sums[sid], cnt[sid], half)
            ksym = (mv + half).to(torch.uint8)                                     # [nS, K], ascending id
            blob = _huff_enc(F.pad(ksym, (0, 0, 0, -(-nS // g) * g - nS), value=half), [2 ** bits] * K, g)
            packed = _bitpack(ksym.view(-1), bits)
            mplain = packed.numel() <= blob.numel()
            mblock = packed if mplain else blob
            if CODEC["HUFF_CHECK"]:     # the means block as the receiver will read it (both Huffman decoders)
                npad = -(-nS // g) * g
                if mplain:
                    if not torch.equal(_bitunpack(mblock, nS * K, bits).view(nS, K), ksym):
                        raise AssertionError("R1 means: plain round trip")
                for dec in ((_huff_dec, _huff_decode) if not mplain else ()):
                    back, used = (dec(F.pad(blob, (0, 8)), npad, [2 ** bits] * K, g, True) if dec is _huff_dec else
                                  dec(F.pad(blob, (0, 8)), npad, [2 ** bits] * K, g))
                    if not (used == blob.numel() and torch.equal(back[:nS].to(torch.uint8), ksym)):
                        raise AssertionError(f"CODEC_HUFF_CHECK: R1 means blob round trip ({dec.__name__})")
                _HUFF_CHECKED[0] += 1
            k = torch.cat([mv.to(torch.int8), torch.zeros(1, K, dtype=torch.int8, device=dev)])[kidx].view(fr, T, K)
    if taps:        # fit on every _R1_FIT_STRIDE-th row (whole rows, so the lags stay inside them)
        c = q[::_R1_FIT_STRIDE].to(torch.int32) - half
        kf = k[::_R1_FIT_STRIDE].to(torch.int32)
        s = (32 * (c - kf) + 16 - (_r1_ud(u[::_R1_FIT_STRIDE]) >> 10)).double() / 32
        A = _r1_fit(y[::_R1_FIT_STRIDE].double() - kf.double(), s, taps)
        del c, kf, s
    else:
        A = torch.zeros(0, K, K, dtype=torch.int32, device=dev)
    sym = _r1_symbols(q, u, k, A, bits)
    flags = int(means) | 2 * int(check) | 4 * int(mplain)
    fixed = bytes([1, taps, flags, cmin]) + nS.to_bytes(4, "little") + \
        (0 if mblock is None else mblock.numel()).to_bytes(4, "little")
    head = torch.cat([torch.frombuffer(bytearray(fixed), dtype=torch.uint8).to(dev, non_blocking=True),
                      torch.cat([idsum, _r1_sum(q) if check else zero]).view(torch.uint8)])
    block = torch.cat([head, A.to(torch.int16).contiguous().view(torch.uint8).view(-1)] +
                      ([mblock] if mblock is not None else []))
    if not _r1_pays(q, sym, bits, block.numel()):
        return None, q
    if check:       # the receiver's whole path (parse, means decode, Triton scan) on the sender's device
        st, end = _r1_parse_ref(F.pad(block, (0, 8)), 0, fr, T, K, bits, g, ids)
        if not (end == block.numel() and torch.equal(_r1_restore(sym, u, st, bits), q)):
            raise AssertionError("CODEC_FWD_PRED_CHECK: R1 round trip on the sender")
    return block, sym

def _r1_header_check(head: list, fr: int, T: int, K: int, bits: int, o: int, end: int):
    """Receiver: validate a mode-1 header (the 28 bytes as ints) against the frame -> (taps, flags, cmin, nS, mbytes,
    idsum, qsum). Every field must be canonical and every section must lie inside the frame; anything else raises."""
    if len(head) < _R1_HDR:
        raise ValueError(f"R1 block: truncated header ({len(head)} of {_R1_HDR} bytes)")
    taps, flags, cmin = head[1:4]
    nS, mbytes = (int.from_bytes(bytes(head[4 + 4 * i:8 + 4 * i]), "little", signed=True) for i in range(2))
    idsum, qsum = (int.from_bytes(bytes(head[12 + 8 * i:20 + 8 * i]), "little", signed=True) for i in range(2))
    means = bool(flags & 1)
    if taps not in (0, 1, 2) or flags & ~7 or cmin < 1:
        raise ValueError(f"R1 block: invalid header (taps {taps}, flags {flags:#x}, min count {cmin})")
    if not means and (nS or mbytes or idsum or flags & 4):
        raise ValueError(f"R1 block: id-mean fields set without the means flag (nS {nS}, bytes {mbytes}, flags {flags:#x})")
    if mbytes < 0:
        raise ValueError(f"R1 block: negative means length {mbytes}")
    if means and not 0 <= nS <= fr * T // cmin:
        raise ValueError(f"R1 block: id-set size {nS} outside [0, {fr * T // cmin}]")
    if (nS == 0) != (mbytes == 0) or (flags & 4 and mbytes != (nS * K * bits + 7) // 8):
        raise ValueError(f"R1 block: means length {mbytes} does not fit {nS} ids (plain: {bool(flags & 4)})")
    if not flags & 2 and qsum:
        raise ValueError("R1 block: a q checksum without the checksum flag")
    if o + _R1_HDR + 2 * taps * K * K + mbytes + 1 > end:     # + the body flag
        raise ValueError(f"R1 block: {_R1_HDR + 2 * taps * K * K + mbytes} bytes at offset {o} overrun the frame ({end})")
    return taps, flags, cmin, nS, mbytes, idsum, qsum

_R1_NIB_KRAFT = np.array([0] + [1 << (12 - L) for L in range(1, 13)] + [0, 0, 0], dtype=np.int32)   # 2^(12 - L)
_R1_BYTE_KRAFT = _R1_NIB_KRAFT[np.arange(256) & 15] + _R1_NIB_KRAFT[np.arange(256) >> 4]   # a byte: two lengths
_R1_BYTE_BAD = ((np.arange(256) & 15) > 12) | ((np.arange(256) >> 4) > 12)

def _r1_means_blob_check(hb, mbytes: int, n: int, K: int, A: int, g: int):
    """Receiver, before any decode launch: the means blob's Huffman header (hb: its first hn + 5 bytes, NumPy uint8;
    hn = the code-length table) must be one this encoder can write: code lengths <= 12 with a Kraft sum <= 1 per
    channel; lane base in [0, 12 g K] (a lane holds g K symbols of at most 12 bits); lane field width in
    [1, bit_length(12 g K)]; the lane fields, and every lane's minimum length, inside the declared extent. Anything
    else raises ValueError: a crafted or misplaced blob (e.g. a header whose taps disagree with the A that follows)
    would otherwise reach the lane decoder, which trusts these fields (illegal memory access, device assert)."""
    tot, gs, nl = K * A, g * K, n // g
    hn = (tot + 1) // 2
    if mbytes < hn + 5 or len(hb) < hn + 5:
        raise ValueError(f"R1 means: a {mbytes}-byte Huffman blob is shorter than its {hn + 5}-byte header")
    b = hb[:hn]                                         # two code lengths per byte; A even: A / 2 bytes per channel
    if _R1_BYTE_BAD[b].any():
        raise ValueError("R1 means: a Huffman code length above 12")
    kr_ = _R1_BYTE_KRAFT[b].reshape(K, A // 2).sum(1)
    if (kr_ > 4096).any() or (kr_ == 0).any():   # (round-2 item 8: an all-zero channel is never written either)
        raise ValueError("R1 means: Huffman code lengths that no prefix code has (Kraft sum above 1, or no code)")
    base = int.from_bytes(bytes(np.asarray(hb[hn:hn + 4], dtype=np.uint8)), "little", signed=True)
    w = int(hb[hn + 4])
    if not (0 <= base <= 12 * gs and 1 <= w <= (12 * gs).bit_length()):
        raise ValueError(f"R1 means: lane base {base} / field width {w} outside [0, {12 * gs}] / [1, "
                         f"{(12 * gs).bit_length()}]")
    nb = (nl * w + 7) // 8
    if hn + 5 + nb > mbytes or nl * base > 8 * (mbytes - hn - 5 - nb):
        raise ValueError(f"R1 means: {nl} lanes of at least {base} bits and {w}-bit lane fields do not fit the "
                         f"{mbytes}-byte blob")

def _r1_parse_ref(by: Tensor, o: int, fr: int, T: int, K: int, bits: int, g: int, ids, end: int = None):
    """Receiver: the R1 block at by[o:] -> (state, or None for a mode-0 frame; offset past the block). by[:end] is the
    frame before its in-band ids (end = by.numel() by default). Each section is bounded by its declared extent: the
    header is validated, the means blob must be consumed exactly. The id set is rebuilt from the local ids [fr, T]; a
    count or checksum that differs from the sender's raises (a decode with other ids would silently corrupt)."""
    dev = by.device
    end = by.numel() if end is None else end
    head = by[o:min(o + _R1_HDR, end)].tolist()
    if not head:
        raise ValueError("R1 block: missing")
    if head[0] == 0:
        return None, o + 1
    if head[0] != 1:
        raise ValueError(f"R1 block: unknown mode {head[0]}")
    taps, flags, cmin, nS, mbytes, idsum, qsum = _r1_header_check(head, fr, T, K, bits, o, end)
    o += _R1_HDR
    A = by[o:o + 2 * taps * K * K].clone().view(torch.int16).view(taps, K, K).to(torch.int32)
    o += 2 * taps * K * K
    k = None
    if flags & 1:
        if ids is None or tuple(ids.shape) != (fr, T):
            raise RuntimeError(f"R1 frame with id means: the receiver needs this frame's token ids [{fr}, {T}], got "
                               f"{None if ids is None else tuple(ids.shape)} (pass them with _r1_ids before wire_unpack)")
        f, cnt, sel, kidx, ns, ids_rx = _r1_id_index(ids.to(dev), cmin)
        got = torch.cat([ns, ids_rx])           # read after the means decode, whose own host sync covers it
        ksym = None
        if nS:
            if flags & 4:
                ksym = _bitunpack(by[o:o + mbytes], nS * K, bits).view(nS, K)
            else:               # decoded from exactly its declared bytes, all of which it must consume
                hn = (2 ** bits * K + 1) // 2
                _r1_means_blob_check(by[o:o + min(mbytes, hn + 5)].cpu().numpy(), mbytes, -(-nS // g) * g, K,
                                     2 ** bits, g)
                ksym, used = _huff_dec(by[o:o + mbytes].contiguous(), -(-nS // g) * g, [2 ** bits] * K, g, True)
                if used != mbytes:
                    raise ValueError(f"R1 means: the Huffman blob consumed {used} of its {mbytes} declared bytes")
                ksym = ksym[:nS]
        got = got.tolist()
        if got != [nS, idsum]:
            raise RuntimeError(f"R1: the receiver's token ids differ from the sender's (id-set size {got[0]} vs {nS}, "
                               f"checksum {got[1]} vs {idsum}): refusing to decode")
        if nS:
            half = 2 ** (bits - 1)
            k = torch.cat([(ksym.to(torch.int16) - half).to(torch.int8), torch.zeros(1, K, dtype=torch.int8, device=dev)])
            k = k[kidx].view(fr, T, K)          # int8: the means are container codes, bits <= 8
        o += mbytes
    return dict(A=A, k=k, qsum=qsum if flags & 2 else None), o

def _r1_scan_ref(sym: Tensor, u: Tensor, k: Tensor, A: Tensor, bits: int) -> Tensor:
    """Torch reference of the receiver's scan (any device; one step per token position, rows in parallel):
    sym [fr, T, K] residual symbols, u float32 dither, k int id means [fr, T, K], A int [taps, K, K] -> q uint8."""
    half, mask = 2 ** (bits - 1), 2 ** bits - 1
    fr, T, K = sym.shape
    ud = _r1_ud(u, torch.int64)
    s, k, A = sym.to(torch.int64), k.to(torch.int64), A.to(torch.int64)
    hist = [torch.zeros(fr, K, dtype=torch.int64, device=sym.device) for _ in range(A.shape[0])]
    out = torch.empty(fr, T, K, dtype=torch.uint8, device=sym.device)
    for t in range(T):
        p = torch.zeros(fr, K, dtype=torch.int64, device=sym.device)
        for i in range(A.shape[0]):
            p = p + (A[i].unsqueeze(0) * hist[i].unsqueeze(1)).sum(-1)     # p[r, c] = sum_j A_i[c, j] S_{t-1-i}[r, j]
        c = ((s[:, t] + k[:, t] + ((p + ud[:, t]) >> 15)) & mask) - half
        out[:, t] = (c + half).to(torch.uint8)
        if hist:
            hist = [32 * (c - k[:, t]) + 16 - (ud[:, t] >> 10)] + hist[:-1]
    return out

def _r1_kernels(dev):
    """The Triton scan for `dev` (compiled on first use; the self-test is _r1_selftest)."""
    key = torch.cuda.current_device() if dev.index is None else dev.index
    if key not in _R1_KERNELS:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize_on_alignment=["sym", "u", "kt", "a"])
        def r1_scan(sym, u, kt, a, out, n_rows, T, R: tl.constexpr, K: tl.constexpr, TAPS: tl.constexpr,
                    HALF: tl.constexpr, MASK: tl.constexpr):
            # R rows per program, sequential along the row; int32 arithmetic exactly as _r1_scan_ref (bounds in the
            # section header). The next position's inputs are loaded one step ahead (they do not depend on the scan).
            rows = tl.program_id(0) * R + tl.arange(0, R)
            ch = tl.arange(0, K)
            live = (rows < n_rows)[:, None]
            base = rows[:, None].to(tl.int64) * T * K + ch[None, :]
            a1 = tl.load(a + ch[:, None] * K + ch[None, :])
            s1 = tl.zeros([R, K], dtype=tl.int32)
            if TAPS == 2:
                a2 = tl.load(a + K * K + ch[:, None] * K + ch[None, :])
                s2 = tl.zeros([R, K], dtype=tl.int32)
            sy = tl.load(sym + base, mask=live, other=0).to(tl.int32)
            uu = tl.load(u + base, mask=live, other=0.0)
            kk = tl.load(kt + base, mask=live, other=0).to(tl.int32)
            for t in range(T):
                nxt = base + (t + 1) * K
                more = live & (t + 1 < T)
                sy_n = tl.load(sym + nxt, mask=more, other=0).to(tl.int32)
                uu_n = tl.load(u + nxt, mask=more, other=0.0)
                kk_n = tl.load(kt + nxt, mask=more, other=0).to(tl.int32)
                ud = tl.floor(tl.where(tl.abs(uu) < 9.313225746154785e-10, 0.0, uu) * 32768.0).to(tl.int32)
                p = tl.sum(a1[None, :, :] * s1[:, None, :], axis=2)
                if TAPS == 2:
                    p += tl.sum(a2[None, :, :] * s2[:, None, :], axis=2)
                c = ((sy + kk + ((p + ud) >> 15)) & MASK) - HALF
                tl.store(out + base + t * K, (c + HALF).to(tl.uint8), mask=live)
                if TAPS == 2:
                    s2 = s1
                s1 = 32 * (c - kk) + 16 - (ud >> 10)
                sy, uu, kk = sy_n, uu_n, kk_n

        @triton.jit(do_not_specialize_on_alignment=["q8", "u", "kt"])
        def r1_pred(q8, u, kt, a, sym, T, K: tl.constexpr, TAPS: tl.constexpr, HALF: tl.constexpr, BT: tl.constexpr):
            # Sender: BT positions of one row per program, all in parallel; the history S of positions t-1, t-2 is
            # rebuilt from the true codes (the same int32 formula as the scan)
            row = tl.program_id(0)
            tt = tl.program_id(1) * BT + tl.arange(0, BT)
            ch = tl.arange(0, K)
            base = row.to(tl.int64) * T * K
            live = tt < T
            p = tl.zeros([BT, K], dtype=tl.int32)
            for i in tl.static_range(TAPS):
                src = tt - 1 - i
                ok = (live & (src >= 0))[:, None]
                off = base + src[:, None] * K + ch[None, :]
                cj = tl.load(q8 + off, mask=ok, other=HALF).to(tl.int32) - HALF
                kj = tl.load(kt + off, mask=ok, other=0).to(tl.int32)
                uj = tl.load(u + off, mask=ok, other=0.0)
                udj = tl.floor(tl.where(tl.abs(uj) < 9.313225746154785e-10, 0.0, uj) * 32768.0).to(tl.int32)
                sj = tl.where(ok, 32 * (cj - kj) + 16 - (udj >> 10), 0)                  # [BT, K (j)]
                ai = tl.load(a + i * K * K + ch[:, None] * K + ch[None, :])               # A_i [K (c), K (j)]
                p += tl.sum(sj[:, None, :] * ai[None, :, :], axis=2)
            off2 = base + tt[:, None] * K + ch[None, :]
            m2 = live[:, None]
            c = tl.load(q8 + off2, mask=m2, other=HALF).to(tl.int32) - HALF
            kk = tl.load(kt + off2, mask=m2, other=0).to(tl.int32)
            u2 = tl.load(u + off2, mask=m2, other=0.0)
            ud = tl.floor(tl.where(tl.abs(u2) < 9.313225746154785e-10, 0.0, u2) * 32768.0).to(tl.int32)
            tl.store(sym + off2, ((c - kk - ((p + ud) >> 15) + HALF) & (2 * HALF - 1)).to(tl.uint8), mask=m2)

        _R1_KERNELS[key] = (r1_scan, r1_pred)
    return _R1_KERNELS[key]

def _r1_scan(sym: Tensor, u: Tensor, k: Tensor, A: Tensor, bits: int, rows: int = None, warps: int = None) -> Tensor:
    """The receiver's scan on CUDA (Triton), same arguments and result as _r1_scan_ref."""
    fr, T, K = sym.shape
    R, nw = rows or _R1_ROWS, warps or _R1_WARPS
    out = torch.empty(fr, T, K, dtype=torch.uint8, device=sym.device)
    _r1_kernels(sym.device)[0][(-(-fr // R),)](
        sym.to(torch.uint8).contiguous(), u.float().contiguous(), k.to(torch.int8).contiguous(),
        A.to(torch.int32).contiguous(), out, fr, T, R=R, K=K, TAPS=A.shape[0], HALF=2 ** (bits - 1),
        MASK=2 ** bits - 1, num_warps=nw)
    return out

# ---- feat/comp-r1, fused implementation (CODEC_FWD_PRED_IMPL=fused, CUDA). Same frame format and the same arithmetic as
# the reference functions above (_r1_frame_encode_ref / _r1_parse_ref / _r1_restore); check_codec_r1 asserts equal
# bytes and equal decodes. What changes is the launch structure:
#   sender:   r1_idhist + r1_idrank (id set, rank of every id, its count, nS, the id fingerprint) -> r1_msum (exact
#             int64 fixed-point atomic sums of y per id rank, _r1_yfix) -> r1_mfin (rounded means as container codes, rows past nS padded with
#             `half` up to the worst case) -> the Huffman histogram of the means over the worst-case row count ->
#             r1_fitprep (the fit's X, e in float64, every _R1_FIT_STRIDE-th row) -> two cuBLAS GEMMs (G = X^T X,
#             b = X^T e) -> ONE host read of (nS, fingerprint, nS padded, histogram, G, b) -> the 64 x 64 solve on the
#             host -> A (int16) to the device (pinned, no stream sync) -> r1_pred2 (every symbol; the means gathered per token) -> the rest of
#             the Huffman means coder (its own second sync: the blob's size) -> the block.
#   receiver: r1_idhist + r1_idrank (with the receiver's own min count, speculatively) -> ONE host read of (the 28-byte
#             header, the 5 lane bytes of the means blob, nS and the fingerprint) -> the means blob through the Huffman
#             fast-path kernels (no further sync; its consumed length is checked on the device and read together with
#             the body flag) -> r1_scan2 (the sequential decode, the means gathered per token, writes qh = (c + 1/2) - u
#             directly). A frame whose taps / min count differ from the receiver's knobs takes a slower path (more
#             syncs), same result.
# Persistent per-device buffers (_r1_bufs) are reused frame after frame in stream order; outputs are fresh tensors.
_R1_BUFS = {}

def _r1_bufs_prune() -> None:
    """Assembly (pre-warm memory): after the pre-warm (which codes both roles as a middle stage) drop the R1 buffer sets
    this rank never uses: the self-test's, the receiver's on the first stage (no forward inbound), the sender's on the
    last stage (no forward outbound)."""
    st, last = _CODEC_STAGE[0], globals().get("world_size", 0) - 1
    drop = {"selftest"} | ({"rx"} if st == 0 else set()) | ({"tx"} if isinstance(st, int) and st == last > 0 else set())
    for k in [k for k in _R1_BUFS if k[2] in drop]:
        del _R1_BUFS[k]
    _R1_SYM_HIST[0] = None

def _r1_fused_ok(dev, K: int) -> bool:
    return (CODEC["FWD_PRED_IMPL"] == "fused" and dev.type == "cuda" and K & (K - 1) == 0 and 2 <= K <= 64
            and (dev.index is None or dev.index == torch.cuda.current_device()) and _huff_fast(dev) is not None)

def _r1_bufs(dev, role: str, N: int, cmin: int, K: int, g: int):
    """Per (device, stream, role, min count, K, lane size): the reused buffers. cnt and csum start at 0 and
    r1_idrank resets them after reading. Assembly: not keyed by the frame size: one set per role at the largest
    capacity asked for so far (a larger frame replaces it, a smaller one reuses it; every reader takes the capacity
    from the set, and the means histogram is corrected for the padded rows), so a 160 + 256-row run keeps one set."""
    key = (dev.index, torch.cuda.current_stream(dev).stream_id, role, cmin, K, g)
    b = _R1_BUFS.get(key)
    need = min(N // cmin, CODEC_VOCAB) + 1
    if b is None or b["nmax"] < need:
        nmax = need                                 # (assembly: at most one mean per vocabulary id)
        nmaxp = -(-nmax // g) * g
        taps = 2
        oq = 32 + 4 * K * 256                                  # [info | means histogram | q histogram | G | b]
        o1 = oq + 4 * K * 256
        o2 = o1 + 8 * (taps * K) ** 2
        x = torch.zeros(o2 + 8 * taps * K * K, dtype=torch.uint8, device=dev)
        b = dict(cnt=torch.zeros(CODEC_VOCAB, dtype=torch.int32, device=dev),
                 csum=torch.zeros(1, dtype=torch.int64, device=dev),
                 rank=torch.empty(CODEC_VOCAB, dtype=torch.int32, device=dev),
                 cntS=torch.empty(nmax, dtype=torch.int32, device=dev),
                 sums=torch.empty(nmax, K, dtype=torch.int64, device=dev),
                 ksym=torch.empty(nmaxp, K, dtype=torch.uint8, device=dev), nmax=nmax, nmaxp=nmaxp, xfer=x,
                 info=x[:32].view(torch.int64), hist=x[32:oq].view(torch.int32), histq=x[oq:o1].view(torch.int32),
                 gb=(o1, o2), oq=oq)
        _R1_BUFS[key] = b
    return b

def _r1_fused_kernels(dev):
    key = ("fused", torch.cuda.current_device() if dev.index is None else dev.index)
    if key not in _R1_KERNELS:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice

        @triton.jit(do_not_specialize_on_alignment=["ids"])
        def r1_idhist(ids, cnt, csum, N, V, BLOCK: tl.constexpr):
            # counts per id (int32 atomics) and the id fingerprint sum_i h(i, id_i) (_r1_sum's formula, int64 atomics)
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = i < N
            v = tl.minimum(tl.maximum(tl.load(ids + i, mask=m, other=0).to(tl.int64), 0), V - 1)
            tl.atomic_add(cnt + v, 1, mask=m)
            x = ((i.to(tl.int64) * 65599 + 12345) % 2147483647 + v * 2654435761) % 2147483647
            x2 = x * x % 2147483647
            h = x2 * x2 % 2147483647 * x % 2147483647
            tl.atomic_add(csum, tl.sum(tl.where(m, h, 0), 0))

        @triton.jit
        def r1_idrank(cnt, rank, cntS, info, csum, V, cmin, G, BLOCK: tl.constexpr):
            # one program: rank[v] = position of id v among the ids with count >= cmin (ascending), else -1; their
            # counts; info = (nS, fingerprint, nS rounded up to lanes of G); cnt and csum reset to 0 for the next frame
            carry = 0
            for v0 in range(0, V, BLOCK):
                v = v0 + tl.arange(0, BLOCK)
                m = v < V
                c = tl.load(cnt + v, mask=m, other=0)
                sel = m & (c >= cmin)
                inc = tl.cumsum(sel.to(tl.int32), 0)
                r = carry + inc - 1
                tl.store(rank + v, tl.where(sel, r, -1), mask=m)
                tl.store(cntS + r, c, mask=sel)
                tl.store(cnt + v, tl.zeros([BLOCK], tl.int32), mask=m)
                carry += tl.sum(sel.to(tl.int32), 0)
            tl.store(info, carry.to(tl.int64))
            tl.store(info + 1, tl.load(csum))
            tl.store(info + 2, ((carry + G - 1) // G * G).to(tl.int64))
            tl.store(csum, tl.zeros([], tl.int64))

        @triton.jit
        def kgather(ids, rank, ksym, pos, ok, V, K: tl.constexpr, HALF: tl.constexpr):
            # the id mean (a container code minus half; 0 outside the id set) of the tokens at flat positions pos
            v = tl.minimum(tl.maximum(tl.load(ids + pos, mask=ok, other=0), 0), V - 1)
            r = tl.load(rank + v, mask=ok, other=-1)
            ch = tl.arange(0, K)
            # (a masked uint8 load with other=128 returned wrong values here in Triton 3.8: other=0, then a select)
            mk = (ok & (r >= 0))[:, None]
            k = tl.load(ksym + r[:, None].to(tl.int64) * K + ch[None, :], mask=mk, other=0)
            return tl.where(mk, k.to(tl.int32) - HALF, 0)

        @triton.jit(do_not_specialize_on_alignment=["ids", "y"])
        def r1_msum(ids, rank, y, sums, N, V, K: tl.constexpr, BT: tl.constexpr):
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            v = tl.minimum(tl.maximum(tl.load(ids + t, mask=m, other=0), 0), V - 1)
            r = tl.load(rank + v, mask=m, other=-1)
            sel = (m & (r >= 0))[:, None]
            ch = tl.arange(0, K)
            yv = tl.load(y + t[:, None].to(tl.int64) * K + ch[None, :], mask=sel, other=0.0)
            yv = tl.minimum(tl.maximum(tl.where(yv != yv, 0.0, yv), -1048576.0), 1048576.0)     # _r1_yfix: exact
            tl.atomic_add(sums + r[:, None].to(tl.int64) * K + ch[None, :], libdevice.rint(yv * 1048576.0).to(tl.int64),
                          mask=sel)

        @triton.jit
        def r1_mfin(sums, cntS, info, ksym, NMAXP, K: tl.constexpr, HALF: tl.constexpr, BR: tl.constexpr):
            # rows < nS: round(nan_to_num(sum / count)) clamped, + half; rows >= nS: half (the lane padding, and
            # worst-case rows the histogram later discounts)
            r = tl.program_id(0) * BR + tl.arange(0, BR)
            ns = tl.load(info).to(tl.int32)
            ch = tl.arange(0, K)
            mm = (r < ns)[:, None]
            sv = tl.load(sums + r[:, None].to(tl.int64) * K + ch[None, :], mask=mm, other=0).to(tl.float64)
            cv = tl.load(cntS + r, mask=r < ns, other=1).to(tl.float64)
            mv = sv / (cv[:, None] * 1048576.0)                                   # _r1_mean_codes
            mv = tl.where(mv != mv, 0.0, mv)
            mv = tl.minimum(tl.maximum(libdevice.rint(mv), -HALF), HALF - 1)
            out = tl.where(mm, mv.to(tl.int32) + HALF, HALF)
            tl.store(ksym + r[:, None].to(tl.int64) * K + ch[None, :], out.to(tl.uint8), mask=(r < NMAXP)[:, None])

        @triton.jit(do_not_specialize_on_alignment=["q8", "u", "ids", "y"])
        def r1_fitprep(q8, u, ids, rank, ksym, y, X, E, fr, T, V, STRIDE, K: tl.constexpr, TAPS: tl.constexpr,
                       HALF: tl.constexpr, MEANS: tl.constexpr, BT: tl.constexpr):
            # rows 0, STRIDE, 2 STRIDE, ...: X[n, i K + j] = S_{t-1-i}[j] / 32 and E[n, c] = y - k, float64, n = the
            # fit row's index * T + t (the reference's lags and layout)
            fi = tl.program_id(0)
            row = fi * STRIDE
            tt = tl.program_id(1) * BT + tl.arange(0, BT)
            live = tt < T
            ch = tl.arange(0, K)
            base = row.to(tl.int64) * T
            n = (fi.to(tl.int64) * T + tt)[:, None]
            for i in tl.static_range(TAPS):
                src = tt - 1 - i
                ok = live & (src >= 0)
                off = (base + src)[:, None] * K + ch[None, :]
                c = tl.load(q8 + off, mask=ok[:, None], other=0).to(tl.int32) - HALF
                if MEANS:
                    kk = kgather(ids, rank, ksym, base + src, ok, V, K, HALF)
                else:
                    kk = tl.zeros([BT, K], tl.int32)
                uv = tl.load(u + off, mask=ok[:, None], other=0.0)
                ud = tl.floor(tl.where(tl.abs(uv) < 9.313225746154785e-10, 0.0, uv) * 32768.0).to(tl.int32)
                sv = tl.where(ok[:, None], 32 * (c - kk) + 16 - (ud >> 10), 0)
                tl.store(X + n * (TAPS * K) + i * K + ch[None, :], sv.to(tl.float64) / 32.0, mask=live[:, None])
            off0 = (base + tt)[:, None] * K + ch[None, :]
            if MEANS:
                k0 = kgather(ids, rank, ksym, base + tt, live, V, K, HALF)
            else:
                k0 = tl.zeros([BT, K], tl.int32)
            yv = tl.load(y + off0, mask=live[:, None], other=0.0).to(tl.float64)
            tl.store(E + n * K + ch[None, :], yv - k0.to(tl.float64), mask=live[:, None])

        @triton.jit(do_not_specialize_on_alignment=["q8", "u", "ids"])
        def r1_pred2(q8, u, ids, rank, ksym, a, sym, T, V, K: tl.constexpr, TAPS: tl.constexpr, HALF: tl.constexpr,
                     MEANS: tl.constexpr, BT: tl.constexpr):
            # sender: every residual symbol (r1_pred's formula; the means gathered per token, A read as int16 bytes)
            row = tl.program_id(0)
            tt = tl.program_id(1) * BT + tl.arange(0, BT)
            ch = tl.arange(0, K)
            base = row.to(tl.int64) * T
            live = tt < T
            p = tl.zeros([BT, K], dtype=tl.int32)
            for i in tl.static_range(TAPS):
                src = tt - 1 - i
                ok = live & (src >= 0)
                off = (base + src)[:, None] * K + ch[None, :]
                cj = tl.load(q8 + off, mask=ok[:, None], other=0).to(tl.int32) - HALF
                if MEANS:
                    kj = kgather(ids, rank, ksym, base + src, ok, V, K, HALF)
                else:
                    kj = tl.zeros([BT, K], tl.int32)
                uj = tl.load(u + off, mask=ok[:, None], other=0.0)
                udj = tl.floor(tl.where(tl.abs(uj) < 9.313225746154785e-10, 0.0, uj) * 32768.0).to(tl.int32)
                sj = tl.where(ok[:, None], 32 * (cj - kj) + 16 - (udj >> 10), 0)              # [BT, K (j)]
                ab = a + 2 * (i * K * K + ch[None, :] * K + ch[:, None])                     # [K (j), K (c)]
                aw = tl.load(ab).to(tl.int32) | (tl.load(ab + 1).to(tl.int32) << 8)
                aw = tl.where(aw >= 32768, aw - 65536, aw)                                   # A_i [c, j] (int16)
                # P = sum_j S_j A_i[c, j] on int8 tensor cores, exactly: S = 128 sh + sl (sh in [-64, 64], sl in
                # [0, 127]), A = 64 ah + al (ah in [-32, 31], al in [0, 63]); each int8 x int8 -> int32 product sum
                # is exact, and so is the combination (|P| <= 2^30 < 2^31)
                sh, sl = (sj >> 7).to(tl.int8), (sj & 127).to(tl.int8)
                ah, al = (aw >> 6).to(tl.int8), (aw & 63).to(tl.int8)
                p += (8192 * tl.dot(sh, ah, out_dtype=tl.int32) + 128 * tl.dot(sh, al, out_dtype=tl.int32)
                      + 64 * tl.dot(sl, ah, out_dtype=tl.int32) + tl.dot(sl, al, out_dtype=tl.int32))
            off2 = (base + tt)[:, None] * K + ch[None, :]
            m2 = live[:, None]
            c = tl.load(q8 + off2, mask=m2, other=0).to(tl.int32) - HALF
            if MEANS:
                kk = kgather(ids, rank, ksym, base + tt, live, V, K, HALF)
            else:
                kk = tl.zeros([BT, K], tl.int32)
            u2 = tl.load(u + off2, mask=m2, other=0.0)
            ud = tl.floor(tl.where(tl.abs(u2) < 9.313225746154785e-10, 0.0, u2) * 32768.0).to(tl.int32)
            tl.store(sym + off2, ((c - kk - ((p + ud) >> 15) + HALF) & (2 * HALF - 1)).to(tl.uint8), mask=m2)

        @triton.jit(do_not_specialize_on_alignment=["sym", "u", "ids", "ksym", "a"])
        def r1_scan2(sym, u, ids, rank, ksym, a, qh, q8, n_rows, T, V, R: tl.constexpr, K: tl.constexpr,
                     TAPS: tl.constexpr, HALF: tl.constexpr, MASK: tl.constexpr, MEANS: tl.constexpr,
                     STOREQ: tl.constexpr):
            # receiver: r1_scan's recurrence; the token's mean is gathered in a 3-stage pipeline (id two positions
            # ahead -> its rank one ahead -> the mean row), and qh = (c + 1/2) - u is written instead of the code
            rows = tl.program_id(0) * R + tl.arange(0, R)
            ch = tl.arange(0, K)
            lv = rows < n_rows
            live = lv[:, None]
            rb = rows.to(tl.int64) * T
            base = rb[:, None] * K + ch[None, :]
            if TAPS >= 1:
                ab = a + 2 * (ch[:, None] * K + ch[None, :])
                a1 = tl.load(ab).to(tl.int32) | (tl.load(ab + 1).to(tl.int32) << 8)
                a1 = tl.where(a1 >= 32768, a1 - 65536, a1)
            if TAPS == 2:
                ab2 = a + 2 * (K * K + ch[:, None] * K + ch[None, :])
                a2 = tl.load(ab2).to(tl.int32) | (tl.load(ab2 + 1).to(tl.int32) << 8)
                a2 = tl.where(a2 >= 32768, a2 - 65536, a2)
                s2 = tl.zeros([R, K], dtype=tl.int32)
            s1 = tl.zeros([R, K], dtype=tl.int32)
            sy = tl.load(sym + base, mask=live, other=0).to(tl.int32)
            uu = tl.load(u + base, mask=live, other=0.0)
            if MEANS:
                v0 = tl.minimum(tl.maximum(tl.load(ids + rb, mask=lv, other=0), 0), V - 1)
                r0 = tl.load(rank + v0, mask=lv, other=-1)
                m0 = live & (r0 >= 0)[:, None]
                kk = tl.where(m0, tl.load(ksym + r0[:, None].to(tl.int64) * K + ch[None, :], mask=m0,
                                          other=0).to(tl.int32) - HALF, 0)
                v1 = tl.minimum(tl.maximum(tl.load(ids + rb + 1, mask=lv & (1 < T), other=0), 0), V - 1)
                r1 = tl.load(rank + v1, mask=lv & (1 < T), other=-1)
                v2 = tl.minimum(tl.maximum(tl.load(ids + rb + 2, mask=lv & (2 < T), other=0), 0), V - 1)
            else:
                kk = tl.zeros([R, K], dtype=tl.int32)
            for t in range(T):
                nxt = base + (t + 1) * K
                more = live & (t + 1 < T)
                sy_n = tl.load(sym + nxt, mask=more, other=0).to(tl.int32)
                uu_n = tl.load(u + nxt, mask=more, other=0.0)
                if MEANS:
                    mn = more & (r1 >= 0)[:, None]
                    kk_n = tl.where(mn, tl.load(ksym + r1[:, None].to(tl.int64) * K + ch[None, :], mask=mn,
                                                other=0).to(tl.int32) - HALF, 0)
                    r1n = tl.load(rank + v2, mask=lv & (t + 2 < T), other=-1)
                    v2n = tl.minimum(tl.maximum(tl.load(ids + rb + t + 3, mask=lv & (t + 3 < T), other=0), 0), V - 1)
                ud = tl.floor(tl.where(tl.abs(uu) < 9.313225746154785e-10, 0.0, uu) * 32768.0).to(tl.int32)
                if TAPS >= 1:
                    pp = tl.sum(a1[None, :, :] * s1[:, None, :], axis=2)
                    if TAPS == 2:
                        pp += tl.sum(a2[None, :, :] * s2[:, None, :], axis=2)
                else:
                    pp = tl.zeros([R, K], dtype=tl.int32)
                c = ((sy + kk + ((pp + ud) >> 15)) & MASK) - HALF
                tl.store(qh + base + t * K, (c.to(tl.float32) + 0.5) - uu, mask=live)
                if STOREQ:
                    tl.store(q8 + base + t * K, (c + HALF).to(tl.uint8), mask=live)
                if TAPS == 2:
                    s2 = s1
                s1 = 32 * (c - kk) + 16 - (ud >> 10)
                sy, uu = sy_n, uu_n
                if MEANS:
                    kk, r1, v2 = kk_n, r1n, v2n

        _R1_KERNELS[key] = dict(idhist=r1_idhist, idrank=r1_idrank, msum=r1_msum, mfin=r1_mfin, fitprep=r1_fitprep,
                                pred2=r1_pred2, scan2=r1_scan2)
    return _R1_KERNELS[key]

_R1_SYM_HIST = [None]      # (sym, its per-channel histogram on the host): the fused sender hands it to the body coder

def _r1_body_hist(sym: Tensor):
    """The fused sender's histogram of exactly this residual-symbol tensor (identity), else None; used once."""
    h, _R1_SYM_HIST[0] = _R1_SYM_HIST[0], None
    return h[1] if h is not None and h[0] is sym else None

def _r1_ids_i32(ids: Tensor, dev) -> Tensor:
    """Token ids -> flat int32 on dev for the fused kernels, clamped to [0, CODEC_VOCAB) before a narrowing cast (as
    the reference clamps in int64); int32 ids go as they are (the kernels clamp)."""
    f = ids.reshape(-1).to(dev)
    if f.dtype != torch.int32:
        f = f.clamp(0, CODEC_VOCAB - 1).to(torch.int32)
    return f.contiguous()

def _r1_idset_launch(Kf, bf, idf, N: int, cmin: int, g: int):
    """r1_idhist + r1_idrank into bf (rank, cntS, info = [nS, fingerprint, nS padded to lanes])."""
    Kf["idhist"][(-(-N // 1024),)](idf, bf["cnt"], bf["csum"], N, CODEC_VOCAB, BLOCK=1024, num_warps=4)
    Kf["idrank"][(1,)](bf["cnt"], bf["rank"], bf["cntS"], bf["info"], bf["csum"], CODEC_VOCAB, cmin, g, BLOCK=4096,
                       num_warps=8)

def _r1_h2d(t: Tensor, dev) -> Tensor:
    """A small host tensor to `dev` without a stream sync (a blocking .to(dev) is one; a non-blocking copy from
    pageable memory measured not to wait either, torch 2.14): through a pinned block of torch's caching host
    allocator, which it keeps until the copy has run."""
    return t.pin_memory().to(dev, non_blocking=True)

def _r1_lane_block(nl: int) -> int:
    """Lanes per program of the lane kernels for the means blob: a few thousand lanes need small programs to fill the
    GPU (the result does not depend on it). One value for every frame: a block size chosen from the data would be a
    second compiled variant that a pre-warm need not have seen."""
    return 16

def _r1_huff_enc_hist(Kh, sym: Tensor, n: int, alph: list, g: int, hist: Tensor, extra: Tensor):
    """_huff_encode_fast, byte for byte, from a histogram counted beforehand (hist [S, A] int64 on the host): the
    same CPU sort, the same kernels, its one remaining host sync (the blob's size), which also brings `extra` (an int32
    device tensor) to the host -> (blob, extra on the host); blob None: the reference must code it."""
    S, dev, A, tot = len(alph), sym.device, max(alph), sum(alph)
    nl, gs = n // g, g * S
    meta, ar = _huff_const(alph, dev)
    srt, perm = hist.view(S, A).sort(dim=1)
    ws = _r1_h2d(torch.cat([srt, torch.empty_like(perm).scatter_(1, perm, ar)], 1).to(torch.int32), dev)
    scr = torch.empty(S * 16 * 3 * A, dtype=torch.int32, device=dev)
    Kh["len"][((S * 16 + 63) // 64,)](ws, torch.empty(S * 16 * A, dtype=torch.int64, device=dev), scr, n, S, A,
                                      BLOCK=64, num_warps=2)
    hn = (tot + 1) // 2
    hw = (hn + 3) // 4
    hdr = torch.zeros(hw + 4, dtype=torch.int32, device=dev)
    tab = torch.empty(S * A, dtype=torch.int32, device=dev)
    Kh["codes"][(S,)](ws, scr, tab, hdr, meta, A, hw, BLOCK=256, num_warps=1)
    lane = torch.empty(nl, dtype=torch.int32, device=dev)
    lb = _r1_lane_block(nl)
    Kh["lanelen"][(-(-nl // lb),)](sym, tab, lane, hdr[hw + 1:], nl, gs, S, A, BLOCK=lb, num_warps=2)
    end = torch.cumsum(lane, 0, dtype=torch.int32)
    got = torch.cat([hdr[hw:], extra]).cpu()
    bad, bits, base, top = got[:4].tolist()
    if bad:
        return None, got[4:]
    base = 12 * gs - base
    w = max(1, (top - base).bit_length())
    total = hn + 5 + (nl * w + 7) // 8 + (bits + 7) // 8
    buf = torch.zeros((total + 3) // 4 + 2, dtype=torch.int32, device=dev)
    buf[:hw] = hdr[:hw]
    Kh["write"][(-(-nl // lb),)](sym, tab, end, lane, buf, nl, gs, S, A, (gs + 1) // 2, 8 * hn, w, base,
                                 BLOCK=lb, num_warps=2)
    return buf.view(torch.uint8)[:total], got[4:]

def _r1_huff_dec_lanes(Kh, by: Tensor, n: int, alph: list, g: int, base: int, w: int, expect: int):
    """_huff_decode_fast with the lane base / width already read by the caller (no host sync): (sym [n, S] uint8, a
    uint8 [1] device flag: the blob's consumed length == expect)."""
    S, dev = len(alph), by.device
    A, hn = max(alph), (sum(alph) + 1) // 2
    dt = torch.empty(S * (32 + A), dtype=torch.int32, device=dev)
    Kh["dtab"][(S,)](by, dt, _huff_const(alph, dev)[0], A, BLOCK=256, num_warps=1)
    lut = torch.empty(2 * S * 4096, dtype=torch.int16, device=dev)
    Kh["lut"][(S, 8)](dt, lut, S, A, BLOCK=1024)
    nl, gs = n // g, g * S
    o = hn + 5
    nb = (nl * w + 7) // 8
    lane = torch.empty(nl, dtype=torch.int32, device=dev)
    Kh["lanes"][((nl + 255) // 256,)](by[o:], lane, nl, w, (1 << w) - 1, base, nb, BLOCK=256)
    end = torch.cumsum(lane, 0, dtype=torch.int32)
    o += nb
    gw = (gs + 3) // 4
    out = torch.empty(nl * gw, dtype=torch.int32, device=dev)
    lb = _r1_lane_block(nl)
    Kh["dec"][(-(-nl // lb),)](by[o:], lut, end, lane, out, nl, gs, S, (gs + 1) // 2, by.numel() - o,
                               BLOCK=lb, num_warps=2)
    ok = ((end[-1:] + 7) // 8 == expect - o).to(torch.uint8)
    return out.view(torch.uint8).view(nl, 4 * gw)[:, :gs].reshape(n, S), ok

def _r1_frame_encode_fused(q: Tensor, y: Tensor, u: Tensor, ids, bits: int, g: int):
    """_r1_frame_encode_ref's result (block, sym) through the fused launches (section comment above)."""
    fr, T, K = q.shape
    dev, N = q.device, fr * T
    half = 2 ** (bits - 1)
    taps, means, cmin, check = (CODEC["FWD_PRED_TAPS"], CODEC["FWD_PRED_MEANS"], CODEC["FWD_PRED_MIN"],
                                CODEC["FWD_PRED_CHECK"])
    Kf, Kh = _r1_fused_kernels(dev), _huff_fast(dev)
    bf = _r1_bufs(dev, "tx", N, cmin, K, g)
    q, u, y = q.contiguous(), u.float().contiguous(), y.float().contiguous()
    alph = [2 ** bits] * K
    bf["xfer"][32:bf["gb"][0]].zero_()                           # the means and q histograms (one memset)
    if means:
        if not (ids is not None and tuple(ids.shape) == (fr, T)):
            raise AssertionError(f"CODEC_FWD_PRED=r1 id means need this frame's token ids [{fr}, {T}], got {None if ids is None else ids.shape}")
        idf = _r1_ids_i32(ids, dev)
        _r1_idset_launch(Kf, bf, idf, N, cmin, g)
        bf["sums"].zero_()
        Kf["msum"][(-(-N // 64),)](idf, bf["rank"], y, bf["sums"], N, CODEC_VOCAB, K=K, BT=64, num_warps=4)
        Kf["mfin"][(-(-bf["nmaxp"] // 64),)](bf["sums"], bf["cntS"], bf["info"], bf["ksym"], bf["nmaxp"], K=K,
                                             HALF=half, BR=64, num_warps=4)
        hist = bf["hist"][:K * 2 ** bits]
        Kh["hist"][((K + 7) // 8, (bf["nmaxp"] + 255) // 256)](bf["ksym"], hist, bf["nmaxp"], K, 2 ** bits,
                                                                BLOCK=256, CG=8, num_warps=4)
    else:
        idf = torch.zeros(1, dtype=torch.int32, device=dev)
        bf["info"].zero_()
    histq = bf["histq"][:K * 2 ** bits]                          # for the mode choice (_r1_pays)
    Kh["hist"][((K + 7) // 8, (N + 255) // 256)](q, histq, N, K, 2 ** bits, BLOCK=256, CG=8, num_warps=4)
    o1, o2 = bf["gb"]
    n2 = taps * K
    if taps:
        nfit = -(-fr // _R1_FIT_STRIDE)
        X = torch.empty(nfit * T, n2, dtype=torch.float64, device=dev)
        E = torch.empty(nfit * T, K, dtype=torch.float64, device=dev)
        Kf["fitprep"][(nfit, -(-T // 64))](q, u, idf, bf["rank"], bf["ksym"], y, X, E, fr, T, CODEC_VOCAB,
                                          _R1_FIT_STRIDE, K=K, TAPS=taps, HALF=half, MEANS=bool(means), BT=64,
                                          num_warps=4)
        G = bf["xfer"][o1:o1 + 8 * n2 * n2].view(torch.float64).view(n2, n2)
        b = bf["xfer"][o2:o2 + 8 * n2 * K].view(torch.float64).view(n2, K)
        torch.mm(X.T, X, out=G)
        torch.mm(X.T, E, out=b)
    host = bf["xfer"][:o2 + 8 * n2 * K].cpu().numpy()                           # the one host read before the means coder
    nS, idsum, nsp = (int(v) for v in host[:24].view(np.int64))
    if not nS < bf["nmax"]:     # by construction nS <= N / cmin < nmax; a smaller buffer would have been overrun
        raise RuntimeError(f"CODEC_FWD_PRED=r1: {nS} ids in the set do not fit the sender's buffers ({bf['nmax']} rows)")
    if taps:                # the 64 x 64 solve on the host, in NumPy (torch's CPU dispatch costs more than the maths)
        Gh = _np_finite(host[o1:o1 + 8 * n2 * n2].view(np.float64).reshape(n2, n2))
        bh = _np_finite(host[o2:o2 + 8 * n2 * K].view(np.float64).reshape(n2, K))
        lam = 1e-6 * np.diag(Gh).mean() + 1e-9
        W = _np_finite(np.linalg.solve(Gh + lam * np.eye(n2), bh))
        A16 = np.clip(np.rint(W.T.reshape(K, taps, K).transpose(1, 0, 2) * 1024), -2048, 2047).astype(np.int16)
        a_dev = _r1_h2d(torch.from_numpy(np.ascontiguousarray(A16).view(np.uint8).reshape(-1)), dev)
    else:
        a_dev = torch.zeros(2, dtype=torch.uint8, device=dev)
    sym = torch.empty(fr, T, K, dtype=torch.uint8, device=dev)
    Kf["pred2"][(fr, -(-T // _R1_PRED_BT))](q, u, idf, bf["rank"], bf["ksym"], a_dev, sym, T, CODEC_VOCAB, K=K,
                                             TAPS=taps, HALF=half, MEANS=bool(means), BT=_R1_PRED_BT, num_warps=4)
    hists = torch.zeros(K * 2 ** bits, dtype=torch.int32, device=dev)
    Kh["hist"][((K + 7) // 8, (N + 255) // 256)](sym, hists, N, K, 2 ** bits, BLOCK=256, CG=8, num_warps=4)
    mblock, mplain, hs = None, False, None
    if means and nS:
        hist = torch.from_numpy(host[32:32 + 4 * K * 2 ** bits].view(np.int32).astype(np.int64).reshape(K, 2 ** bits))
        hist[:, half] -= bf["nmaxp"] - nsp                       # the worst-case rows past nS padded hold `half`
        ks = bf["ksym"][:nsp]
        blob = None
        if _huff_fast_fits(nsp, alph, g):
            blob, hs = _r1_huff_enc_hist(Kh, ks, nsp, alph, g, hist, hists)
        if blob is None:
            blob = _huff_encode(ks.long(), alph, g)
        packed = _bitpack(bf["ksym"][:nS].reshape(-1), bits)
        mplain = packed.numel() <= blob.numel()
        mblock = (packed if mplain else blob).clone()             # the buffers are reused by the next frame
        if CODEC["HUFF_CHECK"]:
            ksym = bf["ksym"][:nS]
            if mplain:
                if not torch.equal(_bitunpack(mblock, nS * K, bits).view(nS, K), ksym):
                    raise AssertionError("R1 means: plain round trip")
            for dec in ((_huff_dec, _huff_decode) if not mplain else ()):
                back, used = (dec(F.pad(blob, (0, 8)), nsp, alph, g, True) if dec is _huff_dec else
                              dec(F.pad(blob, (0, 8)), nsp, alph, g))
                if not (used == blob.numel() and torch.equal(back[:nS].to(torch.uint8), ksym)):
                    raise AssertionError(f"CODEC_HUFF_CHECK: R1 means blob round trip ({dec.__name__})")
            _HUFF_CHECKED[0] += 1
    flags = int(means) | 2 * int(check) | 4 * int(mplain)
    fixed = bytes([1, taps, flags, cmin]) + nS.to_bytes(4, "little") + \
        (0 if mblock is None else mblock.numel()).to_bytes(4, "little") + int(idsum if means else 0).to_bytes(8, "little")
    head = _r1_h2d(torch.frombuffer(bytearray(fixed), dtype=torch.uint8), dev)
    qs = _r1_sum(q).view(torch.uint8) if check else torch.zeros(8, dtype=torch.uint8, device=dev)
    block = torch.cat([head, qs, a_dev if taps else a_dev[:0]] + ([mblock] if mblock is not None else []))
    hq = host[bf["oq"]:bf["oq"] + 4 * K * 2 ** bits].view(np.int32).reshape(K, 2 ** bits)
    hs = (hists.cpu() if hs is None else hs).numpy().reshape(K, 2 ** bits)
    if not _r1_pays_bytes(_r1_hist_bytes_np(hq), _r1_hist_bytes_np(hs), block.numel()):     # (_r1_pays)
        return None, q
    _R1_SYM_HIST[0] = (sym, torch.from_numpy(hs.astype(np.int64).reshape(-1)))     # for the body coder
    if check:       # the receiver's whole path on the sender's device
        st, end = _r1_parse(F.pad(block, (0, 8)), 0, fr, T, K, bits, g, ids)
        q2 = _r1_restore_qh(sym, u, st, bits, want_q=True)[1]
        if not (end == block.numel() and torch.equal(q2, q) and (st["ok"] is None or int(st["ok"].item()) == 1)):
            raise AssertionError("CODEC_FWD_PRED_CHECK: R1 round trip on the sender")
    return block, sym

def _r1_parse_fused(by: Tensor, o: int, fr: int, T: int, K: int, bits: int, g: int, ids, end: int):
    """_r1_parse_ref's checks and result through one host read (section comment above). The state carries device
    tensors for r1_scan2 and `ok` (the means blob's exact consumption), which the caller reads with the body flag."""
    dev, N = by.device, fr * T
    taps_k, means_k, cmin_k = CODEC["FWD_PRED_TAPS"], CODEC["FWD_PRED_MEANS"], CODEC["FWD_PRED_MIN"]
    Kf, Kh = _r1_fused_kernels(dev), _huff_fast(dev)
    hn = (2 ** bits * K + 1) // 2
    alph = [2 ** bits] * K
    idf = None
    if ids is not None and tuple(ids.shape) == (fr, T):
        idf = _r1_ids_i32(ids, dev)
    bf = _r1_bufs(dev, "rx", N, cmin_k, K, g)
    spec = means_k and idf is not None
    if spec:                                                   # speculatively, with this receiver's min count
        _r1_idset_launch(Kf, bf, idf, N, cmin_k, g)
    mo = o + _R1_HDR + 2 * taps_k * K * K                      # the means blob, if taps == the knob: its Huffman
    p0, p1 = by[o:min(o + _R1_HDR, end)], by[min(mo, end):min(mo + hn + 5, end)]     # header (code lengths, lanes)
    host = torch.cat([p0, p1] + ([bf["info"][:2].view(torch.uint8)] if spec else [])).cpu().numpy()
    head, blobh = host[:p0.numel()].tolist(), host[p0.numel():p0.numel() + p1.numel()]
    if not head:
        raise ValueError("R1 block: missing")
    if head[0] == 0:
        return None, o + 1
    if head[0] != 1:
        raise ValueError(f"R1 block: unknown mode {head[0]}")
    taps, flags, cmin, nS, mbytes, idsum, qsum = _r1_header_check(head, fr, T, K, bits, o, end)
    oa = o + _R1_HDR
    om = oa + 2 * taps * K * K
    st = dict(fused=True, taps=taps, A=by[oa:om].contiguous(), means=bool(flags & 1), ids=idf, ksym=None, ok=None,
              qsum=qsum if flags & 2 else None)
    if flags & 1:
        if idf is None:
            raise RuntimeError(f"R1 frame with id means: the receiver needs this frame's token ids [{fr}, {T}], got "
                               f"{None if ids is None else tuple(ids.shape)} (pass them with _r1_ids before wire_unpack)")
        if spec and cmin == cmin_k:
            got = np.frombuffer(host[p0.numel() + p1.numel():].tobytes(), dtype=np.int64).tolist()
        else:                                                  # slow path: the frame's min count differs from the knob
            bf = _r1_bufs(dev, "rx", N, cmin, K, g)
            _r1_idset_launch(Kf, bf, idf, N, cmin, g)
            got = bf["info"][:2].tolist()
        if got != [nS, idsum]:
            raise RuntimeError(f"R1: the receiver's token ids differ from the sender's (id-set size {got[0]} vs {nS}, "
                               f"checksum {got[1]} vs {idsum}): refusing to decode")
        if not nS < bf["nmax"]:     # (as on the sender: by construction; a smaller buffer would have been overrun)
            raise RuntimeError(f"CODEC_FWD_PRED=r1: {nS} ids in the set do not fit the receiver's buffers ({bf['nmax']} rows)")
        st["rank"] = bf["rank"]
        if nS:
            if flags & 4:
                st["ksym"] = _bitunpack(by[om:om + mbytes], nS * K, bits).view(nS, K).contiguous()
            else:
                if taps != taps_k:                             # slow path: the blob's header is elsewhere
                    blobh = by[om:min(om + hn + 5, end)].cpu().numpy()
                npad = -(-nS // g) * g
                _r1_means_blob_check(blobh, mbytes, npad, K, 2 ** bits, g)      # before any decode launch
                lb = int.from_bytes(bytes(blobh[hn:hn + 4]), "little", signed=True)
                w = int(blobh[hn + 4])
                blob = by[om:om + mbytes].contiguous()
                if 1 <= w <= 31 and _huff_fast_fits(npad, alph, g) and blob.numel() >= hn + 5:
                    st["ksym"], st["ok"] = _r1_huff_dec_lanes(Kh, blob, npad, alph, g, lb, w, mbytes)
                else:
                    ks, used = _huff_dec(blob, npad, alph, g, True)
                    if used != mbytes:
                        raise ValueError(f"R1 means: the Huffman blob consumed {used} of its {mbytes} declared bytes")
                    st["ksym"] = ks.to(torch.uint8).contiguous()
    return st, om + mbytes

def _r1_restore_qh(codes: Tensor, u: Tensor, st: dict, bits: int, want_q: bool = False):
    """Receiver: the body's symbols + the frame's dither + the parsed R1 state -> (qh = (q - half + 1/2) - u float32
    [fr, T, K], exactly what the knob-off decode computes from the same q; and q uint8 when want_q or checking)."""
    half = 2 ** (bits - 1)
    if not st.get("fused"):
        q = _r1_restore(codes, u, st, bits)
        return (q.float() - half + 0.5) - u, q
    fr, T, K = codes.shape
    dev = codes.device
    _R1_STATS["decoded"] += 1
    if CODEC["FWD_PRED_CHECK"] and st["qsum"] is None:
        raise RuntimeError("CODEC_FWD_PRED_CHECK is on at the receiver but this R1 frame carries no q checksum")
    keep = want_q or st["qsum"] is not None
    qh, q8 = _r1_scan2_call(codes, u, st, bits, keep)
    if st["qsum"] is not None:
        _R1_STATS["checked"] += 1
        got = int(_r1_sum(q8).item())
        if got != st["qsum"]:
            _R1_STATS["mismatch"] += 1
            msg = (f"CODEC_FWD_PRED_CHECK MISMATCH rank {_CODEC_STAGE[0]}: decoded q fingerprint {got} != sender's "
                   f"{st['qsum']} (frame {_R1_STATS['decoded']})")
            print(msg, flush=True)
            raise RuntimeError(msg + ": refusing to hand wrong activations to training")
    return qh, (q8 if keep else None)

def _r1_scan2_call(codes: Tensor, u: Tensor, st: dict, bits: int, keep: bool, rows: int = None, warps: int = None):
    """r1_scan2 on a fused state -> (qh float32 [fr, T, K], q uint8 or None)."""
    fr, T, K = codes.shape
    dev = codes.device
    qh = torch.empty(fr, T, K, dtype=torch.float32, device=dev)
    q8 = torch.empty(fr, T, K, dtype=torch.uint8, device=dev) if keep else qh
    means = st["means"] and st["ksym"] is not None
    R = rows or _R1_ROWS
    _r1_fused_kernels(dev)["scan2"][(-(-fr // R),)](
        codes.to(torch.uint8).contiguous(), u.float().contiguous(),
        st["ids"] if means else codes, st["rank"] if means else codes, st["ksym"] if means else codes, st["A"],
        qh, q8, fr, T, CODEC_VOCAB, R=R, K=K, TAPS=st["taps"], HALF=2 ** (bits - 1), MASK=2 ** bits - 1,
        MEANS=means, STOREQ=keep, num_warps=warps or _R1_WARPS)
    return qh, (q8 if keep else None)

def _r1_selftest_fused(dev) -> int:
    """The fused kernels against the reference on extreme inputs: the id set (r1_idhist + r1_idrank vs
    _r1_id_index) and the receiver's r1_scan2 (means gathered, A from int16 bytes, qh) vs _r1_scan_ref. Raises on
    any difference; returns the number of cases."""
    if not _r1_fused_ok(dev, 32):
        return 0
    gen = torch.Generator().manual_seed(4243)
    n, K, V = 0, 32, CODEC_VOCAB
    Kf = _r1_fused_kernels(dev)
    for bits, taps, fr, T, R, nw in ((8, 2, 5, 300, _R1_ROWS, _R1_WARPS), (8, 1, 3, 257, _R1_ROWS, _R1_WARPS),
                                     (6, 2, 3, 64, _R1_ROWS, _R1_WARPS), (8, 0, 2, 50, _R1_ROWS, _R1_WARPS),
                                     (8, 2, 7, 100, 2, 2)):
        half = 2 ** (bits - 1)
        ids = torch.randint(0, 40, (fr, T), generator=gen, dtype=torch.int32)
        ids.view(-1)[::17] = torch.randint(1000, 50303, (ids.view(-1)[::17].numel(),), generator=gen, dtype=torch.int32)
        ids.view(-1)[3] = 70000                                              # clamped, as the reference does
        sym = torch.randint(0, 2 * half, (fr, T, K), generator=gen)
        u = torch.rand(fr, T, K, generator=gen) - 0.5
        u.view(-1)[::7] = -0.5
        u.view(-1)[1::11] = 0.0
        u.view(-1)[2::13] = -1e-45
        A = torch.randint(-2048, 2048, (taps, K, K), generator=gen)
        A.view(-1)[::3] = -2048
        A.view(-1)[1::3] = 2047
        ids, sym, u, A = ids.to(dev), sym.to(dev), u.to(dev), A.to(dev)
        bf = _r1_bufs(dev, "selftest", fr * T, 2, K, 4)
        idf = ids.reshape(-1).contiguous()
        _r1_idset_launch(Kf, bf, idf, fr * T, 2, 4)
        f, cnt, sel, kidx, ns, csum = _r1_id_index(ids, 2)
        nS = int(ns)
        if not (torch.equal(bf["rank"], torch.where(sel, torch.cumsum(sel, 0) - 1, -1).int()) and
                bf["info"][:2].tolist() == [nS, int(csum)]):
            raise RuntimeError("CODEC_FWD_PRED=r1: the fused id-set kernels differ from the reference")
        ksym = torch.randint(0, 2 * half, (nS + 1, K), generator=gen).to(torch.uint8).to(dev)
        ksym[0] = 0
        ksym[-1] = 2 * half - 1
        k = torch.cat([ksym.int() - half, torch.zeros(1, K, dtype=torch.int32, device=dev)])[
            torch.where(kidx < nS, kidx, nS + 1)].view(fr, T, K)
        st = dict(fused=True, taps=taps, A=A.to(torch.int16).contiguous().view(torch.uint8).view(-1), means=True,
                  ids=idf, rank=bf["rank"], ksym=ksym)
        qh, q8 = _r1_scan2_call(sym, u, st, bits, True, R, nw)
        ref = _r1_scan_ref(sym, u, k, A, bits)
        if not (torch.equal(q8, ref) and torch.equal(qh, (ref.float() - half + 0.5) - u)):
            raise RuntimeError(f"CODEC_FWD_PRED=r1: r1_scan2 differs from the reference (bits {bits}, taps {taps}, "
                               f"rows/program {R}): {(q8 != ref).sum().item()} codes")
        n += 1
    return n

# ---- feat/comp-tables: R1 with STORED per-id mean tables (CODEC_FWD_PRED=r1t | tab) ----------------------------------
# State. Each end of each forward boundary keeps its own table: int64 [V, K+1] = decayed sums of the decoded K
# coordinates (Q12) and the decayed count (2^16 per token). The sender's ("tx") is its outbound boundary's, the
# receiver's ("rx") its inbound one's; they are equal because both ends apply the same integer updates in the same
# order, never because they share memory.
# Which frames touch a table: ONLY TRAINING FRAMES. The sender codes a table frame when the pack runs inside
# codec_table_scope (ContinuousSchedule._fwd sets it around a training forward), outside a replay, and not as a
# capacity fallback; every other frame (validation and the unscored passes, replays, the pre-warm's synthetic packs,
# fallbacks) is coded without the table (mode 0, the unmarked frame) and updates nothing. The receiver needs no
# scope: the frame says it is a table frame (R1 marker + block mode 2 / 3), and it updates its table iff it decoded
# one. Training frames of a boundary are encoded and decoded in the same order (FIFO by microbatch; cut advance,
# cut prefetch and held sends move WHEN a frame is coded or decoded, never the order of training frames), and the
# frames between them (validation) never update, so both ends see the same update sequence.
# Validation frames with CODEC_FWD_TABLE_VAL=frozen (every pass inside codec_table_val_scope): table frames that
# PREDICT from the state after the second-to-last training message sent before them (tag (epoch, n) in the block,
# flags 1 | 4) and update nothing; both ends hold that state (sender: lead = held frames + 1 message; receiver: its
# live table, or one message back unless it parked the last message, CutForwardReceive). Sender without the tagged
# state: mode 0, counted. Receiver without it, or any agreement check failing: FWD_TABLE_VAL_ONFAIL. r1u: R1's own
# blob frames (stateless). notes/dir6_tables.md section 14.
# Update per table frame, after the frame is final (sender) / decoded (receiver): T <- T - floor(T a / 2^16) (exact
# int64 split, below), then += round(2^12 z) per token and coordinate, count += 2^16, by integer atomics (order-free).
# a = round(2^16 (frame rows / 512) / H(t)), H(t) = clamp(HFRAC t, HMIN, HMAX) ticks, t the training message's tick:
# computed by the sender and written in the frame (u16), so the receiver needs no tick. z = the decoded coordinate
# in the projection basis, ((q - half + 1/2 - u) D) R^T (R^T = identity without the KLT), computed by t1_upd from the
# codes q, the dither u, the frame's step D and rotation R in fp32, the rotation by one IEEE (not TF32) fp32
# tl.dot (the same Triton kernel and instruction sequence on both ends: no cuBLAS, so no shape-dependent routing).
# Prediction (both ends, per frame, all V ids, t1_kq): kq[v] = clamp(rint(32 (mu_v R) / D)), mu_v = (T[v, :K] / 2^12)
# / (T[v, K] / 2^16 + C0), fp32 (rotation by an IEEE fp32 tl.dot): the id's mean in the frame's code domain, Q5.
# R1's integer recurrence with the fractional mean (kq = 32 k reproduces R1 exactly):
#   S = 32 c - kq + 16 - (Ud >> 10)        |S| <= 2^13 (kq in [-32 half, 32 (half - 1)]): the MMA split holds
#   q~ = (kq 2^10 + P + Ud) >> 15          |kq 2^10 + P + Ud| <= 2^22 + 2^30 + 2^14 < 2^31
#   sym = (c - q~ + half) mod 2^bits; receiver c = ((sym + q~) mod 2^bits) - half
# r1t: P from R1's lag-TAPS predictor A (fitted per frame on every 4th row, shipped); tab: P = 0 (no fit, no scan).
# Block (after the R1-marked flag byte): mode u8 (2 = r1t, 3 = tab) | features u8 (0; reserved for later transforms
# of the symbols, e.g. per-id lifting: a receiver refuses bits it does not know) | taps u8 | flags u8 (1 = table
# fingerprint) | a u16 | n u32 (this boundary's table-frame counter) | id fingerprint i64 (_r1_sum of the frame's ids)
# | table fingerprint i64 (flag 1: the sender's table before this frame's update, every CODEC_FWD_TABLE_CHECK-th
# frame) | A int16 [taps, K, K]. The receiver checks n, the ids and the table fingerprint (CODEC_FWD_TABLE_ONFAIL).
# Floating point that must be bit-identical across the two GPUs: t1_kq's and t1_upd's fp32 arithmetic (one compiled
# kernel each, the same instructions in the same order on both ends; same GPU model and Triton build assumed, as for
# the dither). The sender's fit (cuBLAS GEMMs + NumPy solve) reaches the receiver only through A, which is shipped.
# Nothing else is floating point on the table path; the table itself is integer.
_TAB = {}                # (side "tx" | "rx", scratch, device index) -> dict(T=int64 [V, K+1], n=frames, fp=cached fp)
_TAB_STATS = dict(tx=0, rx=0, checks=0, fail_fp=0, fail_n=0, fail_id=0, warned=None, resync_req=0, resets_tx=0,
                  resets_rx=0, unsynced=0, val_tx=0, val_rx=0, val_checks=0, val_fallback=0, val_warned=None,
                  adopted=0, resync_stale=0, fail_val=0, val_r1_mode0=0, sched_train=0, sched_val=0, train_plain=0,
                  sched_rx=0, rx_plain=0, sched_val_rx=0, val_plain_rx=0, val_dropped=0)
# (sched_*: frames of the messages the SCHEDULE sent / decoded in a table phase, counted on the main thread from the
# schedule's own calls, independent of any scope; train_plain / rx_plain / val_plain_rx: frames of those messages that
# went out / came in unmarked. codec_table_accounting checks one against the other at the end of the run.)
_TAB_BYTES = collections.Counter()      # (MBSW phase, "train" | "val", "b" bytes | "t" tokens) of the forward frames
# this rank sent in a table mode (frame bytes, without the meter's 8 per message; the end-of-run line)
_TAB_VAL = ContextVar("codec_table_val_scope", default=False)  # inside ContinuousSchedule._validation_forward
_TAB_RESYNC = dict(request=False, requested=False, reset_pending=False, probation=False)
# ONFAIL=resync, this rank's receiver side (request: a failed check wants a reset; requested: the request went out on a
# gradient frame; probation: reset done, no fingerprint check of a non-empty table has passed since: a failure now
# raises) and sender side (reset_pending: a gradient frame asked for one; the next training table frame is coded from
# an empty CANDIDATE state and marked; the reset is committed only once such a frame is final, so a capacity fallback
# or r1u's mode 0 changes nothing and leaves the request armed). Saved and cleared per scratch level.
_TAB_SCOPE = ContextVar("codec_table_scope", default=None)    # (tick, scratch) inside a training forward
_TAB_MODE_BYTE = {"r1t": 2, "tab": 3, "r1u": 4, "r1tl": 2, "tabl": 3, "r1tk": 2, "tabk": 3}   # feat/comp-lift: r1tl / tabl /
# r1tk / tabk = 2 / 3 + the features byte (1 fixed basis, 2 frame basis);
# the features byte's bit 0   # r1u: an R1-blob frame (R1's own block follows the table head)
                                                   # that updates the tables (a warm table for a later r1t phase)
_TAB_HEAD = 18           # mode, features, taps, flags, a u16, n u32, id fingerprint i64
_TAB_P = 2 ** 31 - 1


def _tab_mode():
    """'r1t' | 'tab' when this rank's forward predictor uses the stored tables, else None."""
    return CODEC["FWD_PRED"] if CODEC_ON and CODEC["FWD_PRED"] in _TAB_MODE_BYTE else None


@contextmanager
def codec_table_scope(tick: int, scratch: bool = False):
    """A training forward (ContinuousSchedule._fwd): the packs inside code table frames and update the tx table.
    scratch: the pre-warm's synthetic frames, on scratch tables (the run's tables are never touched)."""
    token = _TAB_SCOPE.set((int(tick), bool(scratch)))
    try:
        yield
    finally:
        _TAB_SCOPE.reset(token)


@contextmanager
def codec_table_val_scope():
    """ContinuousSchedule._validation_forward (every validation pass: scored, paired raw, alternate precision): with
    CODEC_FWD_TABLE_VAL=frozen its packs code validation frames (_tab_val_encode)."""
    token = _TAB_VAL.set(True)
    try:
        yield
    finally:
        _TAB_VAL.reset(token)


def codec_tables_reset(side: str = None) -> None:
    """Start of a trial (and tests; side None): empty tables and counters on this rank. side "tx" | "rx": a
    resynchronisation empties that end's table at the current level (the run's at level 0; its counters are kept)."""
    if side is None:
        _TAB.clear()
        _TAB_STATS.update(tx=0, rx=0, checks=0, fail_fp=0, fail_n=0, fail_id=0, warned=None, resync_req=0,
                          resets_tx=0, resets_rx=0, unsynced=0, val_tx=0, val_rx=0, val_checks=0, val_fallback=0,
                          val_warned=None, adopted=0, resync_stale=0, fail_val=0, val_r1_mode0=0, sched_train=0,
                          sched_val=0, train_plain=0, sched_rx=0, rx_plain=0, sched_val_rx=0, val_plain_rx=0,
                          val_dropped=0)
        _TAB_STATS.pop("val_drop_warned", None)
        _TAB_BYTES.clear()
        _TAB_RESYNC.update(request=False, requested=False, reset_pending=False, probation=False)
        return
    for key, st in _TAB.items():
        if key[0] == side and key[1] == _TAB_SCRATCH[0]:     # (this level's: never the run's from a scratch level)
            st["T"].zero_()
            st.update(n=0, fp=None, ring=[], fresh=False, vfp={})   # (pend / sent: messages already coded keep
            # their old-epoch tags, so a validation frame tagged with one falls back: codec_pred_state_at)


# Predictor state owners (feat/comp-tables; later per-id state, e.g. the lifting branch's second moments, registers
# here too): one hook each for entering / leaving scratch mode (_codec_state_save / _load: pre-warms and the MBSW
# rehearsal), for a reset (trial start; a resynchronisation) and for validation frames, at(side, n): this end's state
# as it was after n training table frames of the current epoch (read-only), or None when no longer held
# (notes/dir6_tables.md section 14). The epoch (resets of each end) is kept here, once for every state.
_PRED_STATE = []
_PRED_EPOCH = dict(tx=0, rx=0)
_PRED_DEPTH = [0]           # scratch levels entered through the registry (fix round 2, item 1): level k's state is
# its own (empty on entry, dropped on exit); level 0 is the run's
_PRED_EPOCH_STACK = []      # the epochs of the levels below (a scratch level counts its own from 0)
_TAB_SCRATCH = [0]          # scratch-mode depth: > 0 sends every table access to scratch tables
_TAB_SCRATCH_STATS = []     # _TAB_STATS saved at each scratch entry


def codec_pred_state_register(name: str, enter, leave, reset, at) -> None:
    """enter / leave: open / drop one scratch level of this owner's state; enter must be all or nothing (if it
    raises, the owner is as before: the registry cannot know how far it got). reset(side): side None = everything
    (trial start), "tx" / "rx" = that end at the current level. at(side, n): notes/dir6_tables.md section 14."""
    _PRED_STATE.append(dict(name=name, enter=enter, leave=leave, reset=reset, at=at))


def codec_pred_state_at(side: str, epoch: int, n: int):
    """Validation frames: {name: handle} of every registered state of this end after n training table frames of
    `epoch`, or None when the epoch is not the current one or any state no longer holds that version."""
    if epoch != _PRED_EPOCH[side]:
        return None
    out = {}
    for h in _PRED_STATE:
        v = h["at"](side, n)
        if v is None:
            return None
        out[h["name"]] = v
    return out


def _pred_state_scratch_enter() -> None:
    """Every registered state enters a NEW scratch level, empty on entry (fix round 2, item 1: a local tx -> rx
    loopback pairs this rank's tx and rx, two different physical boundaries, so it must never meet scratch state that
    another step left). A raising enter hook unwinds the owners already entered (item 2)."""
    done = []
    try:
        for h in _PRED_STATE:
            h["enter"]()
            done.append(h)
    except BaseException:
        for h in reversed(done):
            try:
                h["leave"]()
            except Exception:
                pass
        raise
    _PRED_EPOCH_STACK.append(dict(_PRED_EPOCH))
    _PRED_EPOCH.update(tx=0, rx=0)
    _PRED_DEPTH[0] += 1


def _pred_state_scratch_exit() -> None:
    """Every registered state drops its innermost scratch level (all hooks run even if one raises; the first error is
    raised after)."""
    if _PRED_DEPTH[0] <= 0:
        return
    _PRED_DEPTH[0] -= 1
    err = None
    for h in reversed(_PRED_STATE):
        try:
            h["leave"]()
        except BaseException as e:
            err = err or e
    _PRED_EPOCH.update(_PRED_EPOCH_STACK.pop())
    if err is not None:
        raise err


def codec_pred_state_unwind(depth: int = 0) -> None:
    """Exception paths (item 2): leave scratch levels until `depth` remain. Every level is left even if a leave hook
    raises (review of c464d3c, item 6); the first error is raised after."""
    err = None
    while _PRED_DEPTH[0] > depth:
        try:
            _pred_state_scratch_exit()
        except BaseException as e:
            err = err or e
    if err is not None:
        raise err


def codec_pred_state_check_live(where: str) -> None:
    """Item 2: a stranded scratch level (a pre-warm or rehearsal that raised and was caught without its unwind) would
    send the run's real frames to scratch state: a hard error at the trial start and before the first training tick."""
    if _PRED_DEPTH[0] or _TAB_SCRATCH[0]:
        raise RuntimeError(f"CODEC predictor state: {where} with scratch level {_PRED_DEPTH[0]} (tables "
                           f"{_TAB_SCRATCH[0]}) still entered: an earlier pre-warm or rehearsal did not restore it")


def codec_pred_state_reset(side: str = None) -> None:
    """Every registered predictor state back to empty: all of it (trial start), or one end of this rank's boundaries
    (side "tx": the outbound boundary, "rx": the inbound one; a resynchronisation)."""
    if side is None:
        codec_pred_state_check_live("the trial-start reset")
    for h in _PRED_STATE:
        h["reset"](side)
    if side is None:
        _PRED_EPOCH.update(tx=0, rx=0)
    else:
        _PRED_EPOCH[side] += 1


def _tab_scratch_enter() -> None:
    """All or nothing (the registry's contract for an enter hook; review of c464d3c, item 6): everything that can
    fail runs before the depth moves."""
    snap = (dict(_TAB_STATS), collections.Counter(_TAB_BYTES), dict(_TAB_RESYNC))   # (the resync state is per level
    level = _TAB_SCRATCH[0] + 1                                                       # too: resync review 5)
    stale = [k for k in _TAB if k[1] == level]
    for k in stale:             # a new level starts empty
        del _TAB[k]
    _TAB_SCRATCH_STATS.append(snap)
    _TAB_SCRATCH[0] = level
    _TAB_RESYNC.update(request=False, requested=False, reset_pending=False, probation=False)


def _tab_scratch_leave() -> None:
    if _TAB_SCRATCH[0] <= 0:
        return
    for k in [k for k in _TAB if k[1] == _TAB_SCRATCH[0]]:     # and leaves nothing behind
        del _TAB[k]
    _TAB_SCRATCH[0] -= 1
    stats, nbytes, resync = _TAB_SCRATCH_STATS.pop()
    _TAB_STATS.clear()
    _TAB_STATS.update(stats)
    _TAB_BYTES.clear()
    _TAB_BYTES.update(nbytes)
    _TAB_RESYNC.clear()
    _TAB_RESYNC.update(resync)


def _tab_find(side: str, scratch: bool = False):
    """This end's table state at the current level (the run's at level 0), or None before its first frame."""
    level = _TAB_SCRATCH[0]
    if scratch and level == 0:
        return None
    for key, st in _TAB.items():
        if key[0] == side and key[1] == level:
            return st
    return None


def _tab_at(side: str, n: int):
    """The registry's at() hook: a read-only view of this end's table after n frames (compared mod 2^32: the frame
    carries 32 bits), from the live table or the ring, else None."""
    st = _tab_find(side)
    if st is None:
        return None
    n32 = n & 0xFFFFFFFF
    if (st["n"] & 0xFFFFFFFF) == n32:
        return dict(T=st["T"], n=st["n"], st=st)
    for nr, Tr in st["ring"]:
        if (nr & 0xFFFFFFFF) == n32:
            return dict(T=Tr, n=nr, st=st)
    return None


def _tab_view_fp(view: dict) -> Tensor:
    """Fingerprint of a view (_tab_at), cached per frame count while the state holds it."""
    st, n = view["st"], view["n"]
    c = st.setdefault("vfp", {})
    if n not in c:
        fp = _tab_fp(st) if view["T"] is st["T"] else _tab_fp(dict(T=view["T"], fp=None))
        held = {st["n"]} | {nr for nr, _ in st["ring"]}
        for k in [k for k in c if k not in held]:
            del c[k]
        c[n] = fp
    return c[n]


def _tab_note_packed(scratch: bool, nframes: int) -> None:
    """pack, after a TRAINING forward message's frames: its end counter, epoch and frame count, queued until the
    schedule sends the message (codec_table_sent)."""
    st = _tab_find("tx", scratch)
    if st is not None:
        st["pend"].append((_PRED_EPOCH["tx"], st["n"], nframes))


def _sched_frames() -> int:
    """Frames per message of the installed message size (the accounting's unit)."""
    rows = int(globals().get("mbs") or CODEC["MSG_ROWS"] or 1)
    return max(1, rows // max(1, CODEC["MSG_ROWS"] or rows))


def codec_table_sent() -> None:
    """ContinuousSchedule._send of a TRAINING forward message (the order of the transport's sends): its end counter
    becomes the last sent. Validation frames are tagged with the one before it, the second-to-last sent: the
    receiver decodes the last one possibly only after validation (CutForwardReceive parks it), never an earlier one."""
    if _tab_mode() is not None:
        _TAB_STATS["sched_train"] += _sched_frames()
    st = _tab_find("tx")
    if st is not None and st["pend"]:
        st["sent"] = [st["sent"][-1], st["pend"].popleft()]


def codec_table_val_sent() -> None:
    """ContinuousSchedule._send of a VALIDATION forward message (accounting only)."""
    if _tab_mode() is not None:
        _TAB_STATS["sched_val"] += _sched_frames()


def codec_table_received(val: bool = False) -> None:
    """ContinuousSchedule: a forward message this stage DECODED (training forward, or validation; accounting only)."""
    if _tab_mode() is not None:
        _TAB_STATS["sched_val_rx" if val else "sched_rx"] += _sched_frames()


def codec_table_accounting():
    """End of run (fix-round-3 addendum: "ran but did nothing" must be impossible to miss). (ok, line) for this rank:
    sender: table frames + unmarked training frames == frames of the training messages the schedule sent + frames
    coded but not yet sent; with CODEC_FWD_TABLE_VAL=frozen: predicted + mode-0 validation frames == frames of the
    validation messages the schedule sent; receiver: table frames decoded + unmarked training frames decoded == frames
    of the training messages the schedule decoded (and the same for validation). The schedule's counts come from its
    own calls on the main thread, so a scope the codec could not see (no table frames at all) shows as a mismatch."""
    s, bad, parts = _TAB_STATS, [], []
    # (r1u whose R1 has no predictor sends every frame in its mode 0: no table frame is possible, by configuration)
    none_possible = CODEC["FWD_PRED"] == "r1u" and not CODEC["FWD_PRED_MEANS"] and not CODEC["FWD_PRED_TAPS"]
    st = _tab_find("tx")
    pending = sum(e[2] for e in st["pend"]) if st is not None else 0
    if s["sched_train"] or s["tx"] or s["train_plain"]:
        lhs, rhs = s["tx"] + s["train_plain"], s["sched_train"] + pending
        parts.append(f"sent training frames: {s['tx']} table + {s['train_plain']} unmarked = {lhs} vs {s['sched_train']} "
                     f"sent + {pending} coded, not yet sent = {rhs}")
        if lhs != rhs or (s["sched_train"] and not s["tx"] and not none_possible):
            bad.append("training (sender)")
    if CODEC["FWD_TABLE_VAL"] == "frozen" and (s["sched_val"] or s["val_tx"]):
        lhs = s["val_tx"] + s["val_fallback"] + s["val_r1_mode0"]
        parts.append(f"sent validation frames: {s['val_tx']} predicted + {s['val_fallback'] + s['val_r1_mode0']} mode 0 = "
                     f"{lhs} vs {s['sched_val']} sent")
        if lhs != s["sched_val"] or (s["sched_val"] and not s["val_tx"]):
            bad.append("validation (sender)")
    dropped = _LIFT_STATS["dropped"]
    if s["sched_rx"] or s["rx"] or s["rx_plain"] or dropped:
        lhs = s["rx"] + s["rx_plain"] + dropped
        parts.append(f"training frames: {s['rx']} table + {s['rx_plain']} unmarked + {dropped} dropped = {lhs} "
                     f"vs {s['sched_rx']} received")
        if lhs != s["sched_rx"] or (s["sched_rx"] and not (s["rx"] or dropped) and not none_possible):
            bad.append("training (receiver)")
    if CODEC["FWD_TABLE_VAL"] == "frozen" and (s["sched_val_rx"] or s["val_rx"] or s["val_dropped"]):
        lhs = s["val_rx"] + s["val_plain_rx"] + s["val_dropped"]
        counts = f"{s['val_rx']} predicted + {s['val_plain_rx']} mode 0"
        if s["val_dropped"]:
            parts.append(f"validation frames: {counts} + {s['val_dropped']} replaced by zeros = {lhs} vs "
                         f"{s['sched_val_rx']} received")
        else:
            parts.append(f"decoded validation frames: {counts} = {lhs} vs {s['sched_val_rx']} decoded")
        if lhs != s["sched_val_rx"] or (s["sched_val_rx"] and not (s["val_rx"] or s["val_dropped"])):
            bad.append("validation (receiver)")
    verdict = "OK" if not bad else "MISMATCH in " + ", ".join(bad)
    return not bad, f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]} accounting {verdict}: " + "; ".join(parts or ["no "
                                                                                                         "table phase"])


def _tab_bytes(kind: str, nbytes: int, ntok: int) -> None:
    if _TAB_SCRATCH[0] == 0:
        phase = MBSW_STATE.get("phase") if "MBSW_STATE" in globals() else None
        _TAB_BYTES[(phase, kind, "b")] += nbytes
        _TAB_BYTES[(phase, kind, "t")] += ntok


codec_pred_state_register("stored tables", _tab_scratch_enter, _tab_scratch_leave, codec_tables_reset, _tab_at)


def _tab_state(side: str, dev, scratch: bool = False) -> dict:
    """This end's table at the current scratch level (key (side, level, device); level 0 = the run's). Inside
    _codec_state_save / _load, codec_table_prewarm or a rehearsal step every access goes to that step's own level;
    `scratch` (a scratch-scoped pack) must be inside one."""
    level = _TAB_SCRATCH[0]
    if scratch and level == 0:
        raise AssertionError("CODEC_FWD_PRED tables: a scratch-scoped table frame outside a scratch level")
    scratch = level > 0
    key = (side, level, dev.index if dev.index is not None else torch.cuda.current_device())
    if key not in _TAB:
        _TAB[key] = dict(T=torch.zeros(CODEC_VOCAB, CODEC["K"] + 1, dtype=torch.int64, device=dev), n=0, fp=None,
                         ring=[],   # [(n, table)]: the last RING - 1 states before T (end-of-run check,
                         # validation frames)
                         side=side, scratch=scratch, fresh=True,
                         vfp={},    # {n: fingerprint} of views (_tab_view_fp)
                         pend=collections.deque(),   # tx: (epoch, end counter) of coded training messages not sent
                         sent=[(_PRED_EPOCH[side], 0, 0)] * 2)    # tx: the last two sent (codec_table_sent)
    return _TAB[key]


def _tab_first_frame(st: dict) -> None:
    """The first table frame of a run's table (not scratch) must start from an EMPTY table: nothing outside training
    frames (a pre-warm, the MBSW rehearsal on validation tokens, a test harness) may have left a trace. Raises
    otherwise, whatever CODEC_FWD_TABLE_ONFAIL says. One count_nonzero + host read per attempt until this end's first
    frame COMMITS (_tab_update clears `fresh`; fix round 2 item 6: a refused or retried first frame is checked again)."""
    if st["scratch"] or not st["fresh"]:
        return
    nz = int(torch.count_nonzero(st["T"]).item())
    if st["n"] != 0 or nz:
        raise RuntimeError(f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]} ({st['side']}): the first table frame found "
                           f"a non-empty table ({nz} nonzero entries, {st['n']} frames): state from outside training")
    if not st.get("said"):
        st["said"] = True
        print(f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]} ({st['side']}): first table frame from an empty table",
              flush=True)


def _tab_fp(st: dict) -> Tensor:
    """Fingerprint of a table (int64 [1] on its device; a uint64 bit pattern): sum over flat entries i of
    fmix(fmix(T_i * G) XOR fmix((i + 1) * H)) mod 2^64, G = 0x9E3779B97F4A7C15, H = 0xD1B54A32D192ED03, fmix =
    splitmix64's finaliser, all uint64 wrapping. Order-free (a sum mod 2^64); value and position each pass a
    non-linear step before they meet and one after, so no affine relation between entries survives: neither a pattern
    like [1, 0, 0, 1] vs [0, 1, 1, 0], nor one entry off by a multiple of a modulus (the affine-weight form of round 0),
    nor two entries whose values differ by d with G d = k H mod 2^64 at index distance k (fmix(T_i G + (i + 1) H) of
    round 1, confirmation review item 3) cancels. Two Triton launches on CUDA; the CPU path computes the same integer
    with Python's arbitrary precision (tests)."""
    if st["fp"] is None:
        T = st["T"].reshape(-1)
        if T.is_cuda:
            Kt = _tab_kernels(T.device)
            n = T.numel()
            part = torch.empty(-(-n // 4096), dtype=torch.int64, device=T.device)
            Kt["fp"][(part.numel(),)](T, part, n, BLOCK=4096, num_warps=8)
            out = torch.empty(1, dtype=torch.int64, device=T.device)
            Kt["fpsum"][(1,)](part, out, part.numel(), BLOCK=1024, num_warps=4)
            st["fp"] = out
        else:
            st["fp"] = torch.tensor([_tab_fp_py(T.tolist())], dtype=torch.int64)
    return st["fp"]


def _tab_fp_py(vals) -> int:
    """The fingerprint's formula in Python integers (reference for tests and the CPU path), as a signed int64."""
    M = (1 << 64) - 1

    def fmix(x):
        x ^= x >> 30
        x = (x * 0xBF58476D1CE4E5B9) & M
        x ^= x >> 27
        x = (x * 0x94D049BB133111EB) & M
        return x ^ (x >> 31)
    acc = 0
    for i, v in enumerate(vals):
        acc = (acc + fmix(fmix(((v & M) * 0x9E3779B97F4A7C15) & M) ^ fmix(((i + 1) * 0xD1B54A32D192ED03) & M))) & M
    return acc - (1 << 64) if acc >= 1 << 63 else acc


def _tab_a(rows: int, tick: int) -> int:
    """The decay numerator of one frame of `rows` rows at training tick `tick` (u16), saturating at 65535 (also for
    horizons so small that the quotient overflows to infinity)."""
    H = min(max(CODEC["FWD_TABLE_HFRAC"] * tick, CODEC["FWD_TABLE_HMIN"]), CODEC["FWD_TABLE_HMAX"])
    x = 65536.0 * (rows / 512.0) / H
    return 65535 if not x < 65535.0 else int(max(round(x), 0))


def _tab_due(n: int) -> bool:
    """A table frame with counter n carries the table fingerprint (both ends decide on the transmitted 32 bits)."""
    return CODEC["FWD_TABLE_CHECK"] > 0 and (n & 0xFFFFFFFF) % CODEC["FWD_TABLE_CHECK"] == 0


def _tab_ring() -> int:
    """Table states kept per end (the current one + RING - 1 before it): CODEC_FWD_TABLE_RING."""
    return CODEC["FWD_TABLE_RING"]


def codec_table_ring_need(pipe_k: int, frames_per_message: int) -> int:
    """The states per end a validation frame's tag needs (review of c464d3c, item 8). At a validation cut the sender
    is ahead of the tag by the last message sent plus the messages it holds; the held forwards of stage r are
    f_t - send_f = lag[r] - lag[r - 1] <= ceil(PIPE_K / 2) messages (lag[r] = ceil(PIPE_K r / 2); one fewer with the
    cut prefetch). So the sender needs frames_per_message * (1 + ceil(PIPE_K / 2)) frames of history plus the tagged
    state itself; the receiver (at most one message past the tag) needs fewer. Measured on the real schedule: 2
    messages ahead at PIPE_K = 2 and 4 at PIPE_K = 8 with prefetch (bound: 2 and 5)."""
    return frames_per_message * (1 + -(-int(pipe_k) // 2)) + 1


def codec_table_ring_check(pipe_k: int, rows_list) -> None:
    """Start-up, CODEC_FWD_TABLE_VAL=frozen in a run with a table mode: refuse when CODEC_FWD_TABLE_RING is smaller
    than the plan needs (every message size of the plan), instead of sending longer validation frames."""
    if CODEC["FWD_TABLE_VAL"] != "frozen" or not CODEC_ON:
        return
    fr = CODEC["FRAME_ROWS"]
    need = max(codec_table_ring_need(pipe_k, max(1, int(r) // fr) if fr else 1) for r in rows_list)
    if CODEC["FWD_TABLE_RING"] < need:
        raise ValueError(f"CODEC_FWD_TABLE_VAL=frozen with PIPE_K={pipe_k} and frame rows {fr or 'message'} for "
                         f"messages of {sorted(set(int(r) for r in rows_list))} rows needs CODEC_FWD_TABLE_RING >= {need} "
                         f"(validation tags up to {need - 1} frames behind the sender's table); got "
                         f"{CODEC['FWD_TABLE_RING']}")


def _tab_decay_into(T: Tensor, out: Tensor, a: int) -> None:
    """out <- T - floor(T a / 2^16), exact for |T| < 2^62: T = 2^16 h + l, floor(T a / 2^16) = h a + (l a >> 16)."""
    if T.is_cuda:
        _tab_kernels(T.device)["decay"][(-(-T.numel() // 4096),)](T, out, T.numel(), a, BLOCK=4096, num_warps=8)
    else:
        torch.sub(T, (T >> 16) * a + (((T & 0xFFFF) * a) >> 16), out=out)


def _tab_decay(st: dict, a: int) -> None:
    """The decay alone (tests): into a new buffer, which becomes T; the old T joins the ring with its count."""
    T, ring = st["T"], st.setdefault("ring", [])
    buf = torch.empty_like(T)
    _tab_decay_into(T, buf, a)
    if len(ring) >= _tab_ring() - 1:
        ring.pop(0)
    ring.append((st["n"], T))
    st["T"] = buf


def _tab_kernels(dev):
    key = ("tab", torch.cuda.current_device() if dev.index is None else dev.index)
    if key not in _R1_KERNELS:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice

        @triton.jit(do_not_specialize=["V"], do_not_specialize_on_alignment=["R", "step"])
        def t1_kq(T, R, step, kq, V, C0, K: tl.constexpr, HALF: tl.constexpr, KLT: tl.constexpr,
                  BV: tl.constexpr):
            # kq[v, i] = clamp(rint(32 (mu R)[v, i] / D_i)), mu = (T[v, :K] / 2^12) / (T[v, K] / 2^16 + C0); fp32, the
            # product by one fp32 (IEEE, not TF32) tl.dot: a fixed instruction sequence, so identical on both ends
            v = tl.program_id(0) * BV + tl.arange(0, BV)
            mv = v < V
            ch = tl.arange(0, K)
            rowp = T + v.to(tl.int64) * (K + 1)
            cnt = tl.load(rowp + K, mask=mv, other=0).to(tl.float32) / 65536.0 + C0
            mu = tl.load(rowp[:, None] + ch[None, :], mask=mv[:, None], other=0).to(tl.float32) / 4096.0 / cnt[:, None]
            if KLT:
                acc = tl.dot(mu, tl.load(R + ch[:, None] * K + ch[None, :]), input_precision="ieee")
            else:
                acc = mu
            d = tl.load(step + ch)
            k = libdevice.rint(acc * 32.0 / d[None, :])
            k = tl.where(k != k, 0.0, k)
            k = tl.minimum(tl.maximum(k, -32.0 * HALF), 32.0 * (HALF - 1))
            tl.store(kq + v.to(tl.int64)[:, None] * K + ch[None, :], k.to(tl.int32), mask=mv[:, None])

        @triton.jit(do_not_specialize=["n", "a"])     # (a varies with the horizon: never a new specialisation)
        def t1_decay(T, O, n, a, BLOCK: tl.constexpr):
            # O <- T - floor(T a / 2^16), exactly: T = 2^16 h + l, floor(T a / 2^16) = h a + (l a >> 16)
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = i < n
            t = tl.load(T + i, mask=m, other=0)
            tl.store(O + i, t - ((t >> 16) * a + (((t & 0xFFFF) * a) >> 16)), mask=m)

        @triton.jit(do_not_specialize=["N", "V"], do_not_specialize_on_alignment=["q8", "u", "ids", "R", "step"])
        def t1_upd(q8, u, ids, R, step, T, N, V, K: tl.constexpr, HALF: tl.constexpr, KLT: tl.constexpr,
                   BT: tl.constexpr):
            # T[id_t, i] += clamp(rint(2^12 z_ti)), z = ((q - half + 1/2 - u) D) R^T (fp32; R^T by one IEEE fp32
            # tl.dot, a fixed instruction sequence); count += 2^16; integer atomics (order-free)
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            ch = tl.arange(0, K)
            v = tl.minimum(tl.maximum(tl.load(ids + t, mask=m, other=0), 0), V - 1).to(tl.int64)
            off = t.to(tl.int64)[:, None] * K + ch[None, :]
            c = tl.load(q8 + off, mask=m[:, None], other=0).to(tl.int32) - HALF
            uu = tl.load(u + off, mask=m[:, None], other=0.0)
            x = ((c.to(tl.float32) + 0.5) - uu) * tl.load(step + ch)[None, :]
            if KLT:
                z = tl.dot(x, tl.load(R + ch[None, :] * K + ch[:, None]), input_precision="ieee")   # [j, i] = R[i, j]
            else:
                z = x
            val = libdevice.rint(z * 4096.0)
            val = tl.where(val != val, 0.0, val)
            val = tl.minimum(tl.maximum(val, -2147483648.0), 2147483648.0).to(tl.int64)
            tl.atomic_add(T + v[:, None] * (K + 1) + ch[None, :], val, mask=m[:, None])
            tl.atomic_add(T + v * (K + 1) + K, tl.full([BT], 65536, tl.int64), mask=m)

        @triton.jit
        def kq_at(ids, kq, pos, ok, V, K: tl.constexpr):
            v = tl.minimum(tl.maximum(tl.load(ids + pos, mask=ok, other=0), 0), V - 1).to(tl.int64)
            ch = tl.arange(0, K)
            return tl.load(kq + v[:, None] * K + ch[None, :], mask=ok[:, None], other=0)

        @triton.jit(do_not_specialize=["fr", "T", "V", "STRIDE"], do_not_specialize_on_alignment=["q8", "u", "ids", "y"])
        def t1_fitprep(q8, u, ids, kq, y, X, E, fr, T, V, STRIDE, K: tl.constexpr, TAPS: tl.constexpr,
                       HALF: tl.constexpr, BT: tl.constexpr):
            # r1_fitprep with the fractional mean: X[n, i K + j] = S_{t-1-i}[j] / 32, E[n, c] = y - kq / 32
            fi = tl.program_id(0)
            row = fi * STRIDE
            tt = tl.program_id(1) * BT + tl.arange(0, BT)
            live = tt < T
            ch = tl.arange(0, K)
            base = row.to(tl.int64) * T
            n = (fi.to(tl.int64) * T + tt)[:, None]
            for i in tl.static_range(TAPS):
                src = tt - 1 - i
                ok = live & (src >= 0)
                off = (base + src)[:, None] * K + ch[None, :]
                c = tl.load(q8 + off, mask=ok[:, None], other=0).to(tl.int32) - HALF
                kk = kq_at(ids, kq, base + src, ok, V, K)
                uv = tl.load(u + off, mask=ok[:, None], other=0.0)
                ud = tl.floor(tl.where(tl.abs(uv) < 9.313225746154785e-10, 0.0, uv) * 32768.0).to(tl.int32)
                sv = tl.where(ok[:, None], 32 * c - kk + 16 - (ud >> 10), 0)
                tl.store(X + n * (TAPS * K) + i * K + ch[None, :], sv.to(tl.float64) / 32.0, mask=live[:, None])
            off0 = (base + tt)[:, None] * K + ch[None, :]
            k0 = kq_at(ids, kq, base + tt, live, V, K)
            yv = tl.load(y + off0, mask=live[:, None], other=0.0).to(tl.float64)
            tl.store(E + n * K + ch[None, :], yv - k0.to(tl.float64) / 32.0, mask=live[:, None])

        @triton.jit(do_not_specialize=["T", "V"], do_not_specialize_on_alignment=["q8", "u", "ids"])
        def t1_pred2(q8, u, ids, kq, a, sym, T, V, K: tl.constexpr, TAPS: tl.constexpr, HALF: tl.constexpr,
                     BT: tl.constexpr):
            # sender: every residual symbol (r1_pred2 with the fractional mean; same exact int8 MMA split)
            row = tl.program_id(0)
            tt = tl.program_id(1) * BT + tl.arange(0, BT)
            ch = tl.arange(0, K)
            base = row.to(tl.int64) * T
            live = tt < T
            p = tl.zeros([BT, K], dtype=tl.int32)
            for i in tl.static_range(TAPS):
                src = tt - 1 - i
                ok = live & (src >= 0)
                off = (base + src)[:, None] * K + ch[None, :]
                cj = tl.load(q8 + off, mask=ok[:, None], other=0).to(tl.int32) - HALF
                kj = kq_at(ids, kq, base + src, ok, V, K)
                uj = tl.load(u + off, mask=ok[:, None], other=0.0)
                udj = tl.floor(tl.where(tl.abs(uj) < 9.313225746154785e-10, 0.0, uj) * 32768.0).to(tl.int32)
                sj = tl.where(ok[:, None], 32 * cj - kj + 16 - (udj >> 10), 0)
                ab = a + 2 * (i * K * K + ch[None, :] * K + ch[:, None])
                aw = tl.load(ab).to(tl.int32) | (tl.load(ab + 1).to(tl.int32) << 8)
                aw = tl.where(aw >= 32768, aw - 65536, aw)
                sh, sl = (sj >> 7).to(tl.int8), (sj & 127).to(tl.int8)
                ah, al = (aw >> 6).to(tl.int8), (aw & 63).to(tl.int8)
                p += (8192 * tl.dot(sh, ah, out_dtype=tl.int32) + 128 * tl.dot(sh, al, out_dtype=tl.int32)
                      + 64 * tl.dot(sl, ah, out_dtype=tl.int32) + tl.dot(sl, al, out_dtype=tl.int32))
            off2 = (base + tt)[:, None] * K + ch[None, :]
            m2 = live[:, None]
            c = tl.load(q8 + off2, mask=m2, other=0).to(tl.int32) - HALF
            kk = kq_at(ids, kq, base + tt, live, V, K)
            u2 = tl.load(u + off2, mask=m2, other=0.0)
            ud = tl.floor(tl.where(tl.abs(u2) < 9.313225746154785e-10, 0.0, u2) * 32768.0).to(tl.int32)
            tl.store(sym + off2, ((c - ((kk * 1024 + p + ud) >> 15) + HALF) & (2 * HALF - 1)).to(tl.uint8), mask=m2)

        @triton.jit(do_not_specialize=["n_rows", "T", "V"], do_not_specialize_on_alignment=["sym", "u", "ids", "a"])
        def t1_scan2(sym, u, ids, kq, a, qh, q8, n_rows, T, V, R: tl.constexpr, K: tl.constexpr,
                     TAPS: tl.constexpr, HALF: tl.constexpr, MASK: tl.constexpr):
            # receiver: r1_scan2's recurrence with the fractional mean gathered by id (one position ahead); writes
            # qh = (c + 1/2) - u and the codes
            rows = tl.program_id(0) * R + tl.arange(0, R)
            ch = tl.arange(0, K)
            lv = rows < n_rows
            live = lv[:, None]
            rb = rows.to(tl.int64) * T
            base = rb[:, None] * K + ch[None, :]
            if TAPS >= 1:
                ab = a + 2 * (ch[:, None] * K + ch[None, :])
                a1 = tl.load(ab).to(tl.int32) | (tl.load(ab + 1).to(tl.int32) << 8)
                a1 = tl.where(a1 >= 32768, a1 - 65536, a1)
            if TAPS == 2:
                ab2 = a + 2 * (K * K + ch[:, None] * K + ch[None, :])
                a2 = tl.load(ab2).to(tl.int32) | (tl.load(ab2 + 1).to(tl.int32) << 8)
                a2 = tl.where(a2 >= 32768, a2 - 65536, a2)
                s2 = tl.zeros([R, K], dtype=tl.int32)
            s1 = tl.zeros([R, K], dtype=tl.int32)
            sy = tl.load(sym + base, mask=live, other=0).to(tl.int32)
            uu = tl.load(u + base, mask=live, other=0.0)
            v0 = tl.minimum(tl.maximum(tl.load(ids + rb, mask=lv, other=0), 0), V - 1).to(tl.int64)
            kk = tl.load(kq + v0[:, None] * K + ch[None, :], mask=live, other=0)
            v1 = tl.minimum(tl.maximum(tl.load(ids + rb + 1, mask=lv & (1 < T), other=0), 0), V - 1).to(tl.int64)
            for t in range(T):
                nxt = base + (t + 1) * K
                more = live & (t + 1 < T)
                sy_n = tl.load(sym + nxt, mask=more, other=0).to(tl.int32)
                uu_n = tl.load(u + nxt, mask=more, other=0.0)
                kk_n = tl.load(kq + v1[:, None] * K + ch[None, :], mask=more, other=0)
                v1n = tl.minimum(tl.maximum(tl.load(ids + rb + t + 2, mask=lv & (t + 2 < T), other=0), 0),
                                 V - 1).to(tl.int64)
                ud = tl.floor(tl.where(tl.abs(uu) < 9.313225746154785e-10, 0.0, uu) * 32768.0).to(tl.int32)
                if TAPS >= 1:
                    pp = tl.sum(a1[None, :, :] * s1[:, None, :], axis=2)
                    if TAPS == 2:
                        pp += tl.sum(a2[None, :, :] * s2[:, None, :], axis=2)
                else:
                    pp = tl.zeros([R, K], dtype=tl.int32)
                c = ((sy + ((kk * 1024 + pp + ud) >> 15)) & MASK) - HALF
                tl.store(qh + base + t * K, (c.to(tl.float32) + 0.5) - uu, mask=live)
                tl.store(q8 + base + t * K, (c + HALF).to(tl.uint8), mask=live)
                if TAPS == 2:
                    s2 = s1
                s1 = 32 * c - kk + 16 - (ud >> 10)
                sy, uu, kk, v1 = sy_n, uu_n, kk_n, v1n

        @triton.jit(do_not_specialize=["N", "V"], do_not_specialize_on_alignment=["q8", "u", "ids"])
        def t1_sym0(q8, u, ids, kq, sym, N, V, K: tl.constexpr, HALF: tl.constexpr, BT: tl.constexpr):
            # tab (no lag): sym = (c - ((kq 2^10 + Ud) >> 15) + half) mod 2^bits
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            ch = tl.arange(0, K)
            off = t.to(tl.int64)[:, None] * K + ch[None, :]
            c = tl.load(q8 + off, mask=m[:, None], other=0).to(tl.int32) - HALF
            kk = kq_at(ids, kq, t, m, V, K)
            uv = tl.load(u + off, mask=m[:, None], other=0.0)
            ud = tl.floor(tl.where(tl.abs(uv) < 9.313225746154785e-10, 0.0, uv) * 32768.0).to(tl.int32)
            tl.store(sym + off, ((c - ((kk * 1024 + ud) >> 15) + HALF) & (2 * HALF - 1)).to(tl.uint8),
                     mask=m[:, None])

        @triton.jit(do_not_specialize=["N", "V"], do_not_specialize_on_alignment=["sym", "u", "ids"])
        def t1_rest0(sym, u, ids, kq, qh, q8, N, V, K: tl.constexpr, HALF: tl.constexpr, MASK: tl.constexpr,
                     BT: tl.constexpr):
            # tab receiver: c = ((sym + ((kq 2^10 + Ud) >> 15)) mod 2^bits) - half; qh = (c + 1/2) - u and the codes
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            ch = tl.arange(0, K)
            off = t.to(tl.int64)[:, None] * K + ch[None, :]
            sy = tl.load(sym + off, mask=m[:, None], other=0).to(tl.int32)
            kk = kq_at(ids, kq, t, m, V, K)
            uv = tl.load(u + off, mask=m[:, None], other=0.0)
            ud = tl.floor(tl.where(tl.abs(uv) < 9.313225746154785e-10, 0.0, uv) * 32768.0).to(tl.int32)
            c = ((sy + ((kk * 1024 + ud) >> 15)) & MASK) - HALF
            tl.store(qh + off, (c.to(tl.float32) + 0.5) - uv, mask=m[:, None])
            tl.store(q8 + off, (c + HALF).to(tl.uint8), mask=m[:, None])

        @triton.jit(do_not_specialize=["n"], do_not_specialize_on_alignment=["T"])
        def t1_fp(T, part, n, BLOCK: tl.constexpr):
            # per block: sum of fmix(fmix(T_i G) ^ fmix((i + 1) H)) mod 2^64, fmix = splitmix64's finaliser (uint64
            # wrapping): value and position each pass a non-linear step of their own before they meet (fix round 2,
            # item 3: in fmix(T_i G + (i + 1) H) the pair G d = k H mod 2^64 swapped arguments between two entries)
            i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            m = i < n
            a = tl.load(T + i, mask=m, other=0).to(tl.uint64, bitcast=True) * 0x9E3779B97F4A7C15
            a = a ^ (a >> 30)
            a = a * 0xBF58476D1CE4E5B9
            a = a ^ (a >> 27)
            a = a * 0x94D049BB133111EB
            a = a ^ (a >> 31)
            b = (i + 1).to(tl.uint64, bitcast=True) * 0xD1B54A32D192ED03
            b = b ^ (b >> 30)
            b = b * 0xBF58476D1CE4E5B9
            b = b ^ (b >> 27)
            b = b * 0x94D049BB133111EB
            b = b ^ (b >> 31)
            x = a ^ b
            x = x ^ (x >> 30)
            x = x * 0xBF58476D1CE4E5B9
            x = x ^ (x >> 27)
            x = x * 0x94D049BB133111EB
            x = x ^ (x >> 31)
            x = tl.where(m, x, tl.zeros_like(x))
            tl.store(part + tl.program_id(0), tl.sum(x, 0).to(tl.int64, bitcast=True))

        @triton.jit(do_not_specialize=["n"])
        def t1_fpsum(part, out, n, BLOCK: tl.constexpr):
            # the partial sums, added mod 2^64 (one program)
            acc = tl.zeros([BLOCK], dtype=tl.uint64)
            for j0 in range(0, n, BLOCK):
                j = j0 + tl.arange(0, BLOCK)
                acc += tl.load(part + j, mask=j < n, other=0).to(tl.uint64, bitcast=True)
            tl.store(out, tl.sum(acc, 0).to(tl.int64, bitcast=True))

        _R1_KERNELS[key] = {k: _TabLaunch(f) for k, f in dict(
            kq=t1_kq, decay=t1_decay, upd=t1_upd, fitprep=t1_fitprep, pred2=t1_pred2, scan2=t1_scan2, sym0=t1_sym0,
            rest0=t1_rest0, fp=t1_fp, fpsum=t1_fpsum).items()}
    return _R1_KERNELS[key]


_TAB_FP_FUSION = True   # floating-point contraction (fused multiply-add) of every table kernel, pinned at each launch:
# Triton's default comes from the per-process TRITON_DEFAULT_FP_FUSION, outside the start-up agreement, and t1_kq /
# t1_upd turn fp32 products into integer table state and decisions (lifting review). True = Triton's default, so
# results equal the earlier unpinned runs. Part of the layout signature (_codec_sig_now).


class _TabLaunch:
    """A table kernel whose every launch passes enable_fp_fusion=_TAB_FP_FUSION (kernel[grid](...))."""
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        launch = self.fn[grid]
        return lambda *a, **k: launch(*a, enable_fp_fusion=_TAB_FP_FUSION, **k)


def _tab_stepv(step: Tensor, K: int) -> Tensor:
    """The frame's step as fp32 [K] (KLT: one common step for every coordinate; else per channel)."""
    s = step.float().reshape(-1)
    return (s.expand(K) if s.numel() == 1 else s).contiguous()


def _tab_kq(st: dict, R, stepv: Tensor, half: int) -> Tensor:
    """kq int32 [V, K]: every id's table mean in this frame's code domain, Q5 (t1_kq)."""
    T = st["T"]
    K = T.shape[1] - 1
    kq = torch.empty(CODEC_VOCAB, K, dtype=torch.int32, device=T.device)
    _tab_kernels(T.device)["kq"][(-(-CODEC_VOCAB // 64),)](
        T, R if R is not None else stepv, stepv, kq, CODEC_VOCAB, float(CODEC["FWD_TABLE_C0"]), K=K, HALF=half,
        KLT=R is not None, BV=64, num_warps=4)
    return kq


def _tab_update(st: dict, q8: Tensor, u: Tensor, idf: Tensor, R, stepv: Tensor, a: int, half: int,
                n_frame: int = None) -> None:
    """One table frame's update (both ends), committed at once (fix round 2 item 7): the cached fingerprints are
    invalidated first; the decayed table plus the frame's decoded coordinates and counts go into a NEW buffer (the
    caching allocator reuses the freed ring slot: no extra memory traffic); only then, in plain Python, does the old
    table join the ring under its own count, the new one become T, the counter advance and the first-frame flag
    clear. If a launch raises, nothing but the fingerprint caches has changed. Receiver: n_frame = the frame's counter;
    a counted mismatch under ONFAIL=count adopts it here, after a successful decode, and is counted (`adopted`: the
    end-of-run comparison does not conclude for that boundary)."""
    st["fp"] = None
    st["vfp"] = {}
    T, ring = st["T"], st["ring"]
    buf = torch.empty_like(T)
    _tab_decay_into(T, buf, a)
    K = T.shape[1] - 1
    N = idf.numel()
    _tab_kernels(T.device)["upd"][(-(-N // 64),)](
        q8.contiguous(), u.float().contiguous(), idf, R if R is not None else stepv, stepv, buf, N, CODEC_VOCAB,
        K=K, HALF=half, KLT=R is not None, BT=64, num_warps=4)
    n_old = st["n"]
    adopt = n_frame is not None and (n_old & 0xFFFFFFFF) != n_frame    # (a counted mismatch: adopt the frame's)
    if len(ring) >= _tab_ring() - 1:
        ring.pop(0)
    ring.append((n_old, T))
    st["T"] = buf
    st["n"] = (n_frame if adopt else n_old) + 1
    st["fresh"] = False
    if adopt:
        _TAB_STATS["adopted"] += 1


_TAB_EMPTY_FP = {}          # (device index, V, K) -> the empty table's fingerprint, int64 [1] on the device


def _tab_empty_fp(dev) -> Tensor:
    key = (dev.index if dev.index is not None else torch.cuda.current_device(), CODEC_VOCAB, CODEC["K"])
    if key not in _TAB_EMPTY_FP:
        z = torch.zeros(CODEC_VOCAB, CODEC["K"] + 1, dtype=torch.int64, device=dev)
        _TAB_EMPTY_FP[key] = _tab_fp(dict(T=z, fp=None))
    return _TAB_EMPTY_FP[key]


def _tab_candidate(side: str, dev) -> dict:
    """ONFAIL=resync: the empty state a reset-marked frame is coded (sender) or checked and decoded (receiver) from.
    It replaces this end's state only when that frame is final / decoded (_tab_commit_reset); until then nothing of
    this end changes (resync review items 1 and 6)."""
    return dict(T=torch.zeros(CODEC_VOCAB, CODEC["K"] + 1, dtype=torch.int64, device=dev), n=0, fp=_tab_empty_fp(dev),
                ring=[], side=side, scratch=_TAB_SCRATCH[0] > 0, fresh=False, vfp={}, cand=True)


def _tab_commit_reset(side: str, cand: dict) -> None:
    """The reset-marked frame is final (sender) / decoded (receiver): every registered owner resets this end ONCE
    (codec_pred_state_reset: one callback per owner per episode, the epoch advances), then the candidate, already
    updated by this frame, becomes this end's table."""
    codec_pred_state_reset(side)
    st = _tab_state(side, cand["T"].device)
    st.update(T=cand["T"], n=cand["n"], ring=cand["ring"], fp=None, vfp={}, fresh=False)


class _DroppedLiftFrame(Exception):
    """Signal a frame replacement to the message unpacker."""


def _lift_soft_resync():
    return CODEC["FWD_TABLE_ONFAIL"] == "resync" and _liftk() and not _TAB_SCRATCH[0] and not _TAB_VAL.get()


def _lift_drop(n, reset, reason):
    _LIFT_STATS["dropped"] += 1
    rank = _CODEC_STAGE[0]
    if n is None:  # An unmarked fallback carries no table counter.
        st = _tab_find("rx")
        n = st["n"] if st is not None else 0
    msg = f"lifting rank {rank}, boundary {rank - 1}, table frame {n}: {reason}"
    if reset:
        # TX has already advanced. A repeat request with RX's old epoch would be ignored.
        raise RuntimeError(f"{msg}: rejected reset-marked frame; sender already advanced its epoch, cannot resync")
    if not (_TAB_RESYNC["request"] or _TAB_RESYNC["requested"]):
        _TAB_RESYNC["request"] = True
        print(f"{msg}; dropped, requesting reset (episode {_TAB_STATS['resync_req'] + 1})", flush=True)
    raise _DroppedLiftFrame


def _tab_fail(kind: str, msg: str, n: int, reset: bool) -> None:
    """A failed agreement check on the receiver: raise (CODEC_FWD_TABLE_ONFAIL=raise) or count and keep going on the
    receiver's own table (one warning line per phase)."""
    _TAB_STATS["fail_" + kind] += 1
    if _lift_soft_resync():
        _lift_drop(n, reset, msg)
    full = f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]}: {msg}"
    if reset:
        raise RuntimeError(full + ": rejected reset-marked frame; sender already advanced its epoch, cannot resync")
    if CODEC["FWD_TABLE_ONFAIL"] == "raise":
        print(full, flush=True)
        raise RuntimeError(full + " (CODEC_FWD_TABLE_ONFAIL=raise)")
    if CODEC["FWD_TABLE_ONFAIL"] == "resync" and _TAB_SCRATCH[0] == 0:
        if _TAB_RESYNC["probation"]:        # both ends restarted from empty state and disagree again: not transient
            print(full + " -- right after a resynchronisation", flush=True)
            raise RuntimeError(full + " (CODEC_FWD_TABLE_ONFAIL=resync: the disagreement repeats after a reset, before "
                               "the first passing fingerprint check of a non-empty table)")
        if not (_TAB_RESYNC["request"] or _TAB_RESYNC["requested"]):
            _TAB_RESYNC["request"] = True    # the next gradient frame on this boundary carries the request
            print(f"{full} -- CODEC_FWD_TABLE_ONFAIL=resync: RESYNC requested on the next gradient frame (episode "
                  f"{_TAB_STATS['resync_req'] + 1}); frames until the reset decode on this receiver's table and are "
                  f"counted", flush=True)
            return
    phase = MBSW_STATE.get("phase") if "MBSW_STATE" in globals() else None
    if _TAB_STATS["warned"] != ("p", phase):
        _TAB_STATS["warned"] = ("p", phase)
        print(full + f" -- CODEC_FWD_TABLE_ONFAIL={CODEC['FWD_TABLE_ONFAIL']}: continuing on this receiver's table "
              f"(further failures in this phase are only counted)", flush=True)


def _tab_resync_take():
    """Gradient pack (the forward receiver's backward, same boundary): (bit 6 of the flag byte, the byte that follows
    it = this receiver's epoch mod 256), once per request; (0, None) otherwise, so gradient frames without a pending
    request are byte-identical. The epoch makes the request idempotent: the sender acts on it only while it is still in
    that epoch (resync review 7)."""
    if not _TAB_RESYNC["request"] or _TAB_SCRATCH[0] > 0:
        return 0, None
    _TAB_RESYNC.update(request=False, requested=True)
    _TAB_STATS["resync_req"] += 1
    return _R1_MARK, _PRED_EPOCH["rx"] & 0xFF


def _tab_resync_note(ep: int) -> None:
    """A gradient frame carrying a request DECODED (the forward sender's backward): arm the reset if the request is for
    this sender's current epoch; a request for an epoch it already left (a late or duplicated one) is ignored and
    counted (`resync_stale`). The next training table frame is coded from an empty candidate and marked."""
    if _TAB_SCRATCH[0] > 0:
        return
    if ep == (_PRED_EPOCH["tx"] & 0xFF):
        _TAB_RESYNC["reset_pending"] = True
    else:
        _TAB_STATS["resync_stale"] += 1


def _tab_frame_encode(q: Tensor, y: Tensor, u: Tensor, ids, bits: int, step: Tensor, R, scope, g: int = None):
    """Sender: (block, sym, update) of a table frame. q uint8 [fr, T, K] codes, y their clean values in step units,
    u the dither, ids [fr, T], step / R the frame's header values (R None without the KLT); scope = (tick, scratch).
    The update is applied by the caller once the frame is final (_tab_update). r1u: R1's own frame (its blob means
    and lag; (None, q, None) when R1 takes mode 0) behind the table head, and the table update (g: the lane size)."""
    fr, T, K = q.shape
    dev, N, half = q.device, fr * T, 2 ** (bits - 1)
    mode = _tab_mode()
    taps = CODEC["FWD_PRED_TAPS"] if mode in ("r1t", "r1tl", "r1tk") else 0
    tick, scratch = scope
    if not (ids is not None and tuple(ids.shape) == (fr, T)):
        raise AssertionError(f"CODEC_FWD_PRED={mode} needs this frame's token ids [{fr}, {T}], got "
                             f"{None if ids is None else tuple(ids.shape)}")
    reset = bool(_TAB_RESYNC["reset_pending"]) and not scratch and _TAB_SCRATCH[0] == 0
    if reset:                   # ONFAIL=resync: the receiver asked for it; this frame is coded from an empty candidate
        st = _tab_candidate("tx", dev)   # and marked; the reset commits when the frame is final (_encode_frame)
    else:
        st = _tab_state("tx", dev, scratch)
        _tab_first_frame(st)
    ep = ((_PRED_EPOCH["tx"] + 1) & 0xFFFF).to_bytes(2, "little") if reset else b""   # the marked frame's new epoch
    Kt = _tab_kernels(dev)
    q, u = q.contiguous(), u.float().contiguous()
    idf = _r1_ids_i32(ids, dev)
    stepv = _tab_stepv(step, K)
    Rc = R.float().contiguous() if R is not None else None
    check = _tab_due(st["n"])
    a = _tab_a(fr, tick)
    if mode == "r1u":           # R1's frame; the table only learns from it
        blk1, sym = _r1_frame_encode(q, y, u, ids if CODEC["FWD_PRED_MEANS"] else None, bits, g)
        if blk1 is None:        # R1's mode 0 (it does not pay): an unmarked frame, no table update on either end
            return None, q, None
        tfp = _tab_fp(st) if check else None
        head = bytes([_TAB_MODE_BYTE[mode], 0, 0, int(check) | 2 * int(reset)]) + a.to_bytes(2, "little") + \
            (st["n"] & 0xFFFFFFFF).to_bytes(4, "little")
        parts = [_r1_h2d(torch.frombuffer(bytearray(head), dtype=torch.uint8), dev), _r1_sum(idf).view(torch.uint8)]
        if reset:
            parts.append(_r1_h2d(torch.frombuffer(bytearray(ep), dtype=torch.uint8), dev))
        block = torch.cat(parts + ([tfp.view(torch.uint8)] if check else []) + [blk1])
        return block, sym, (st, q, u, idf, Rc, stepv, a, half)
    tfp = _tab_fp(st) if check else None
    _LIFT_PENDING[0] = None     # feat/comp-lift
    lift, lcheck, lfp, chk = _lift_mode(), False, None, None
    if lift:                    # feat/comp-lift: features 1 / 2; flags bit 3 = the lifting state's fingerprint
        ls = _lift_state("tx", dev, scratch)
        _lift_first_use(ls, "tx")
        ver = _lift_view_ver(ls, taps > 0, reset)   # (a lag change / a reset mark: the empty version; the state
        empty_lag = (taps > 0) if ver is not ls["cur"] else None    # changes only when the frame is final)
        lcheck = check or (bool(ls["post_refresh"]) and not reset)  # (and on the first frame after every refresh)
        lfp = _lift_state_fp(ls, empty_lag) if lcheck else None
        if _lift_chk_due(st["n"]) and not reset:
            chk = _lift_code_hash(q)            # CODEC_FWD_LIFT_CHECK: the codes knob-off would send
        flags = int(check) | 2 * int(reset) | _LIFT_FP_FLAG * int(lcheck) | _LIFT_CHK_FLAG * int(chk is not None)
    else:
        flags = int(check) | 2 * int(reset)
    head = bytes([_TAB_MODE_BYTE[mode], _lift_feat(), taps, flags]) + a.to_bytes(2, "little") + \
        (st["n"] & 0xFFFFFFFF).to_bytes(4, "little")
    block, sym = _tab_code(q, y, u, idf, bits, stepv, Rc, st, taps, head, tfp, mode, ep,
                           [x for x in (lfp, chk) if x is not None])
    if lift:                    # feat/comp-lift: the body codes the lifted symbols; the state learns when final
        lv = _lift_coding_view(ls, ver, Rc, idf)
        sym2, uc = _lift_encode(sym, idf, u, lv, half)
        _LIFT_PENDING[0] = dict(ls=ls, lag=taps > 0, st=st, sym=sym, sym2=sym2, uc=uc, idf=idf, a=a, half=half,
                                hist=check, lcheck=lcheck, val=False, R=Rc)
        return block, sym2, (st, q, u, idf, Rc, stepv, a, half)
    return block, sym, (st, q, u, idf, Rc, stepv, a, half)


def _tab_code(q: Tensor, y: Tensor, u: Tensor, idf: Tensor, bits: int, stepv: Tensor, Rc, src: dict, taps: int,
              head: bytes, tfp, mode: str, extra: bytes = b"", lift_parts=()):
    """The table path's prediction and block, for a training frame (src = this end's table) and a validation frame
    (src = a view, _tab_at): kq from src's table, R1's fit + lag symbols (taps > 0) or the elementwise symbols, and
    the block head | id fingerprint | [table fingerprint] | [A]."""
    fr, T, K = q.shape
    dev, N, half = q.device, fr * T, 2 ** (bits - 1)
    Kt = _tab_kernels(dev)
    kq = _tab_kq(src, Rc, stepv, half)
    sym = torch.empty(fr, T, K, dtype=torch.uint8, device=dev)
    if taps:
        n2 = taps * K
        nfit = -(-fr // _R1_FIT_STRIDE)
        X = torch.empty(nfit * T, n2, dtype=torch.float64, device=dev)
        E = torch.empty(nfit * T, K, dtype=torch.float64, device=dev)
        Kt["fitprep"][(nfit, -(-T // 64))](q, u, idf, kq, y.float().contiguous(), X, E, fr, T, CODEC_VOCAB,
                                           _R1_FIT_STRIDE, K=K, TAPS=taps, HALF=half, BT=64, num_warps=4)
        gb = torch.cat([(X.T @ X).reshape(-1), (X.T @ E).reshape(-1)])
        host = gb.cpu().numpy()                                    # the sender's one host read
        Gh = _np_finite(host[:n2 * n2].reshape(n2, n2))
        bh = _np_finite(host[n2 * n2:].reshape(n2, K))
        lam = 1e-6 * np.diag(Gh).mean() + 1e-9
        W = _np_finite(np.linalg.solve(Gh + lam * np.eye(n2), bh))
        A16 = np.clip(np.rint(W.T.reshape(K, taps, K).transpose(1, 0, 2) * 1024), -2048, 2047).astype(np.int16)
        a_dev = _r1_h2d(torch.from_numpy(np.ascontiguousarray(A16).view(np.uint8).reshape(-1)), dev)
        Kt["pred2"][(fr, -(-T // _R1_PRED_BT))](q, u, idf, kq, a_dev, sym, T, CODEC_VOCAB, K=K, TAPS=taps, HALF=half,
                                                BT=_R1_PRED_BT, num_warps=4)
    else:
        a_dev = None
        Kt["sym0"][(-(-N // 64),)](q, u, idf, kq, sym, N, CODEC_VOCAB, K=K, HALF=half, BT=64, num_warps=4)
    parts = [_r1_h2d(torch.frombuffer(bytearray(head), dtype=torch.uint8), dev), _r1_sum(idf).view(torch.uint8)]
    if extra:                   # a reset mark's new epoch (u16)
        parts.append(_r1_h2d(torch.frombuffer(bytearray(extra), dtype=torch.uint8), dev))
    if tfp is not None:
        parts.append(tfp.view(torch.uint8))
    for x in lift_parts:        # feat/comp-lift: flags bit 3 the lifting fingerprint, bit 4 the code hash
        parts.append(x.view(torch.uint8))
    if taps:
        parts.append(a_dev)
    block = torch.cat(parts)
    if CODEC["FWD_PRED_CHECK"]:     # debug: the receiver's restore on the sender's device
        q2 = _tab_restore_q(sym, u, idf, kq, a_dev, taps, bits)[1]
        if not torch.equal(q2, q):
            raise AssertionError(f"CODEC_FWD_PRED_CHECK: {mode} round trip on the sender")
    return block, sym


def _tab_val_fallback(msg: str) -> None:
    """A validation frame the sender codes in mode 0 (no prediction): counted, and loud once per tag. In the recipe
    any such frame makes validation frames longer than training frames."""
    _TAB_STATS["val_fallback"] += 1
    if _TAB_STATS["val_warned"] != msg:
        _TAB_STATS["val_warned"] = msg
        print(f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]}: VALIDATION FRAME IN MODE 0 (no prediction): {msg}; "
              f"counted (end-of-run line: validation frames ... in mode 0); validation frames are then longer than "
              f"training frames", flush=True)


def _tab_val_drop(reason, n=None, epoch=None):
    """Replace this frozen validation message and flag the first replacement of the pass on this boundary."""
    _TAB_STATS["val_dropped"] += 1
    if CODEC["FWD_TABLE_ONFAIL"] == "resync" and not _TAB_SCRATCH[0] and not (
            _TAB_RESYNC["request"] or _TAB_RESYNC["requested"]):
        _TAB_RESYNC["request"] = True  # carried by the next training gradient
    if not _TAB_STATS.get("val_drop_warned"):
        _TAB_STATS["val_drop_warned"] = True
        rank = _CODEC_STAGE[0]
        tag = f"tagged table frame {n} of epoch {epoch}" if n is not None else "untagged validation frame"
        print(f"CODEC_FWD_PRED tables rank {rank}, boundary {rank - 1}: VALIDATION FRAME REPLACED BY ZEROS: "
              f"{tag}: {reason}", flush=True)
    raise _DroppedLiftFrame


def _tab_val_fail(msg: str, n: int, epoch: int) -> None:
    """A frozen validation frame failed a receiver agreement check."""
    _TAB_STATS["fail_val"] += 1
    if CODEC["FWD_TABLE_VAL_ONFAIL"] == "zero":
        _tab_val_drop(msg, n, epoch)
    full = (f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]}: validation frame: {msg}; this pass's validation loss would "
            f"come from a wrong decode: raising under every CODEC_FWD_TABLE_ONFAIL")
    print(full, flush=True)
    raise RuntimeError(full)


def _tab_val_encode(q: Tensor, y: Tensor, u: Tensor, ids, bits: int, step: Tensor, R):
    """Sender, CODEC_FWD_TABLE_VAL=frozen: (block, sym) of a validation frame, or (None, q) = mode 0 (counted, loud).
    It predicts from every registered state of this end as it was after the SECOND-TO-LAST training message sent
    (codec_table_sent; tag (epoch, n): epoch in the block's a field (16 bits), n in its n field), which the receiver
    holds when it decodes this frame (its live state, or one message back when it parked the last one), and updates
    nothing. Flags 1 | 4: the tagged state's fingerprint on every validation frame."""
    fr, T, K = q.shape
    dev = q.device
    mode = _tab_mode()
    taps = CODEC["FWD_PRED_TAPS"] if mode in ("r1t", "r1tl", "r1tk") else 0
    if not (ids is not None and tuple(ids.shape) == (fr, T)):
        raise AssertionError(f"CODEC_FWD_PRED={mode} needs this frame's token ids [{fr}, {T}], got "
                             f"{None if ids is None else tuple(ids.shape)}")
    st = _tab_state("tx", dev)
    epoch, n = st["sent"][0][:2]
    ls = _lift_state("tx", dev) if _lift_mode() else None
    if ls is not None:
        _lift_first_use(ls, "tx")       # (a validation frame may be this end's first lifted frame)
    hs = codec_pred_state_at("tx", epoch, n)
    if hs is None:
        held = sorted([st["n"]] + [nr for nr, _ in st["ring"]])
        _tab_val_fallback(f"tagged table frame {n} of epoch {epoch} (the second-to-last training message sent); this "
                          f"sender holds frames {held[0]}..{held[-1]} of epoch {_PRED_EPOCH['tx']}")
        return None, q
    view = hs["stored tables"]
    q, u = q.contiguous(), u.float().contiguous()
    idf = _r1_ids_i32(ids, dev)
    stepv = _tab_stepv(step, K)
    Rc = R.float().contiguous() if R is not None else None
    _LIFT_PENDING[0] = None
    lift = ls is not None       # feat/comp-lift: the version of the tag, its fingerprint (flags bit 3)
    lfp, lv = None, None
    if lift:
        ver = hs["lifting second moments"]["ver"]
        lfp = _lift_ver_fp(ver, dev)
        lv = _lift_coding_view(ls, ver, Rc, idf)
    head = bytes([_TAB_MODE_BYTE[mode], _lift_feat(), taps, 1 | 4 | _LIFT_FP_FLAG * int(lift)]) + \
        (epoch & 0xFFFF).to_bytes(2, "little") + (n & 0xFFFFFFFF).to_bytes(4, "little")
    block, sym = _tab_code(q, y, u, idf, bits, stepv, Rc, view, taps, head, _tab_view_fp(view), mode, b"",
                           [lfp] if lfp is not None else [])
    if lift:
        sym2, uc = _lift_encode(sym, idf, u, lv, 2 ** (bits - 1))
        _LIFT_PENDING[0] = dict(sym2=sym2, uc=uc, val=True)    # (the rANS contexts; nothing is committed)
        return block, sym2
    return block, sym


def _tab_restore_q(codes: Tensor, u: Tensor, idf: Tensor, kq: Tensor, a_dev, taps: int, bits: int):
    """Receiver arithmetic: residual symbols -> (qh float32 [fr, T, K], q uint8)."""
    fr, T, K = codes.shape
    dev = codes.device
    qh = torch.empty(fr, T, K, dtype=torch.float32, device=dev)
    q8 = torch.empty(fr, T, K, dtype=torch.uint8, device=dev)
    Kt = _tab_kernels(dev)
    sy, uf = codes.to(torch.uint8).contiguous(), u.float().contiguous()
    if taps:
        Kt["scan2"][(-(-fr // _R1_ROWS),)](sy, uf, idf, kq, a_dev, qh, q8, fr, T, CODEC_VOCAB, R=_R1_ROWS, K=K,
                                           TAPS=taps, HALF=2 ** (bits - 1), MASK=2 ** bits - 1, num_warps=_R1_WARPS)
    else:
        N = fr * T
        Kt["rest0"][(-(-N // 64),)](sy, uf, idf, kq, qh, q8, N, CODEC_VOCAB, K=K, HALF=2 ** (bits - 1),
                                    MASK=2 ** bits - 1, BT=64, num_warps=4)
    return qh, q8


def _tab_parse(by: Tensor, o: int, fr: int, T: int, K: int, bits: int, ids, end: int, step: Tensor, R, g: int = None,
               val_tag=None):
    """Receiver: a table block at by[o:] -> (state, offset after the block). One host read: the block header with
    this receiver's own id and (when one is due) table fingerprints."""
    mode = _tab_mode()
    if mode is None:
        raise ValueError(f"CODEC: a table frame (CODEC_FWD_PRED=r1t / tab) at a receiver with CODEC_FWD_PRED="
                         f"{CODEC['FWD_PRED']} (both ends switch phases together)")
    if _REPLAY.get() or _CODEC_REPLAY.get():
        raise RuntimeError("CODEC_FWD_PRED tables: a recompute replay decodes a table frame again (needs "
                           "FAST_REPLAY_INPUT=1: the table has moved on since the first decode)")
    if ids is None or tuple(ids.shape) != (fr, T):
        raise AssertionError(f"CODEC_FWD_PRED={mode} needs this frame's token ids [{fr}, {T}] at the receiver")
    dev, half = by.device, 2 ** (bits - 1)
    sc = _TAB_SCOPE.get()
    st = _tab_state("rx", dev, bool(sc and sc[1]))
    idf = _r1_ids_i32(ids, dev)
    stepv = _tab_stepv(step, K)
    Rc = R.float().contiguous() if R is not None else None
    due = _tab_due(st["n"])
    zero = torch.zeros(1, dtype=torch.int64, device=dev)
    lift = _lift_mode()         # feat/comp-lift: this receiver lifts. Freshness FIRST (review of d6160ee, item 3):
    drop_pending = (_TAB_VAL.get() and CODEC["FWD_TABLE_VAL_ONFAIL"] == "zero" and
                    (_TAB_RESYNC["request"] or _TAB_RESYNC["requested"]))
    ls = None                   # before any fingerprint of the state is computed or cached; validation frames too
    if lift and not drop_pending:
        ls = _lift_state("rx", dev, bool(sc and sc[1]))
        _lift_first_use(ls, "rx")
    tagged = None
    if drop_pending:
        own = [zero, zero]      # inspect the wire header only, even when its tag still names a held state
    elif lift and val_tag is not None:
        # The tag came with the body flag. Only hash the tagged table and version, including for older ring entries.
        ep, n_tag = val_tag
        if ep == (_PRED_EPOCH["rx"] & 0xffff):
            tagged = codec_pred_state_at("rx", _PRED_EPOCH["rx"], n_tag)
        own = [_r1_sum(idf), _tab_view_fp(tagged["stored tables"]) if tagged else zero,
               _lift_ver_fp(tagged["lifting second moments"]["ver"], dev) if tagged else zero]
    elif _TAB_VAL.get():        # a validation pass: the two states a tag can name here (the live one, one message
        # back) go into the same host copy, so a validation frame costs no extra host read (review of c464d3c, 1)
        own = [_r1_sum(idf), _tab_view_fp(dict(T=st["T"], n=st["n"], st=st)),
               _tab_view_fp(dict(T=st["ring"][-1][1], n=st["ring"][-1][0], st=st)) if st["ring"] else zero]
    else:
        own = [_r1_sum(idf), _tab_fp(st) if due else zero]
        if lift:                # (the live lifting state's fingerprint when one is expected: in the same host read)
            own.append(_lift_fp(ls) if (due or ls["post_refresh"]) else zero)
    W = _TAB_HEAD + 10 + 16 * int(lift)     # the fixed head, a reset mark's epoch (u16), the table fingerprint
    # (feat/comp-lift: + the lifting fingerprint and the CODEC_FWD_LIFT_CHECK code hash)
    hb = by[o:min(o + W, end)]
    hb = F.pad(hb, (0, W - hb.numel()))
    h = torch.cat([hb] + [v.view(torch.uint8) for v in own]).cpu().numpy()
    mbyte, feat, taps, flags = (int(v) for v in h[:4])
    a = int(h[4]) | int(h[5]) << 8
    n = int.from_bytes(h[6:10].tobytes(), "little")
    idfp = int(h[10:18].view(np.int64)[0])
    ov = [int(v) for v in h[W:].view(np.int64)]
    own_id, own_fp = ov[0], ov[1]
    if mbyte == 1:              # R1's own block: only an r1u receiver's validation frame (CODEC_FWD_TABLE_VAL=frozen)
        if mode != "r1u" or CODEC["FWD_TABLE_VAL"] != "frozen" or not _TAB_VAL.get():
            raise ValueError(f"R1 block: unknown mode {mbyte} at a CODEC_FWD_PRED={mode} receiver with "
                             f"CODEC_FWD_TABLE_VAL={CODEC['FWD_TABLE_VAL']} (not written by this build)")
        if drop_pending:
            taps, flags, _, ns, mbytes, _, _ = _r1_header_check(
                h[:min(end - o, _R1_HDR)].tolist(), fr, T, K, bits, o, end)
            if ns and not flags & 4:  # the R1 means blob has its own Huffman header
                mo = o + _R1_HDR + 2 * taps * K * K
                hn = (2 ** bits * K + 1) // 2
                hb = by[mo:mo + min(mbytes, hn + 5)].cpu().numpy()
                _r1_means_blob_check(hb, mbytes, -(-ns // g) * g, K, 2 ** bits, g)
            _tab_val_drop("r1u frame while awaiting reset mark")
        r1st, o2 = _r1_parse(by, o, fr, T, K, bits, g, ids, end)
        if r1st is None:
            raise ValueError("R1 frame: an R1-marked frame whose block is mode 0 (not written by this build)")
        if r1st.get("ok") is not None and not int(r1st["ok"].item()):
            raise ValueError("R1 means: the Huffman blob's consumed length differs from its declared length")
        r1st["val_count"] = True    # (val_rx counted once _decode_frame has restored it)
        return r1st, o2
    frozen, reset = bool(flags & 4), bool(flags & 2)
    lfl = (_LIFT_FP_FLAG | _LIFT_CHK_FLAG) if lift else 0     # feat/comp-lift: the flag bits a lifting frame may set
    in_val = bool(_TAB_VAL.get())   # the receiver's own scope (review of c464d3c, item 4): a frame flagged for the
    if frozen != in_val:            # other kind is refused, so an altered flag cannot make validation update RX
        raise ValueError(f"table block: a {'validation' if frozen else 'training'} frame (flags {flags}) decoded "
                         f"inside a {'validation' if in_val else 'training'} pass (not written by this build)")
    # 1. structural checks (a frame this build does not write: ValueError in every ONFAIL mode, nothing counted)
    if mbyte not in (2, 3, 4) or feat != _lift_feat() or flags & ~(7 | lfl) or taps > 2 or (mbyte != 2 and taps) or \
            (lift and mbyte == 4) or (flags & 2 and CODEC["FWD_TABLE_ONFAIL"] != "resync") or \
            (frozen and (mbyte == 4 or flags != (5 | _LIFT_FP_FLAG * int(lift)) or
                         CODEC["FWD_TABLE_VAL"] != "frozen")):
        raise ValueError(f"table block: mode {mbyte}, features {feat}, taps {taps}, flags {flags} (not written by "
                         f"this build, or a lifting mismatch: CODEC_FWD_PRED={mode} here; both ends switch phases "
                         f"together)")
    if frozen:                  # a validation frame: predicts from the tagged state, updates nothing
        if CODEC["FWD_TABLE_VAL_ONFAIL"] == "zero":
            # A malformed header must still raise, even with a missing tag or an outstanding request.
            _tab_val_extent(o, end, taps, K, lift)
            if drop_pending:
                _tab_val_drop("awaiting reset mark", n, a)
        return _tab_parse_val(by, o, end, h, st, mbyte, taps, a, n, idfp, own_id, idf, stepv, Rc, half, K, ov[1:],
                              ls, tagged)
    off_fp = _TAB_HEAD + 2 * reset
    off_lfp = off_fp + 8 * (flags & 1)
    off_chk = off_lfp + 8 * bool(flags & _LIFT_FP_FLAG)
    hl = off_chk + 8 * bool(flags & _LIFT_CHK_FLAG) + 2 * taps * K * K
    if o + hl > end:
        raise ValueError(f"table block of {hl} bytes overruns the body (offset {o}, end {end})")
    if bool(flags & 1) != _tab_due(n):
        raise ValueError(f"table block: fingerprint flag {flags & 1} at table frame {n} (CODEC_FWD_TABLE_CHECK must be "
                         f"equal on both ends)")
    if reset:                   # ONFAIL=resync: the sender coded this frame from an empty state, epoch + 1
        if _TAB_SCRATCH[0] > 0:     # (review of c464d3c, item 6: scratch senders never mark; refused here too)
            raise ValueError("table block: a reset mark decoded inside a scratch level (not written by this build)")
        ep_new = int(h[_TAB_HEAD]) | int(h[_TAB_HEAD + 1]) << 8
        asked = _TAB_RESYNC["request"] or _TAB_RESYNC["requested"]
        if ep_new != ((_PRED_EPOCH["rx"] + 1) & 0xFFFF) or n != 0 or not asked:
            raise ValueError(f"table block: a reset mark for epoch {ep_new} at counter {n}, at a receiver in epoch "
                             f"{_PRED_EPOCH['rx']} that {'asked' if asked else 'did not ask'} for one (not written by "
                             f"this build)")
    if mbyte == 4 and idfp != own_id and CODEC["FWD_PRED_MEANS"]:
        # r1u with id means (resync review 3): R1's means blob is read through the exact id set, so the inner block
        # cannot be decoded with other ids; an id disagreement raises under every ONFAIL (no count, no resync)
        _TAB_STATS["fail_id"] += 1
        msg = (f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]}: r1u frame: the token-id fingerprint {idfp} != this "
               f"receiver's ids {own_id}; R1's id means need the exact id set: raising under every "
               f"CODEC_FWD_TABLE_ONFAIL")
        print(msg, flush=True)
        raise RuntimeError(msg)
    r1st = o2 = None
    if mbyte == 4:              # r1u: R1's own block follows (its means and lag); the table learns from the decode
        r1st, o2 = _r1_parse(by, o + hl, fr, T, K, bits, g, ids, end)
        if r1st is None:
            raise ValueError("table block mode 4: the R1 block behind it is mode 0 (not written by this build)")
        if r1st.get("ok") is not None and not int(r1st["ok"].item()):
            raise ValueError("R1 means: the Huffman blob's consumed length differs from its declared length")
    if not reset:
        if (_TAB_RESYNC["request"] or _TAB_RESYNC["requested"]) and _lift_soft_resync():
            _lift_drop(n, False, "awaiting reset mark")
        _tab_first_frame(st)
    # 2. agreement checks (counted; ONFAIL). A reset-marked frame is checked against an empty CANDIDATE, which
    # replaces this end's state only once the frame has decoded (_decode_frame -> _tab_commit_reset): nothing of this
    # end changes here (resync review 6)
    if reset:
        st = _tab_candidate("rx", dev)
        own_fp, due = int(st["fp"].item()), True
    if n != (st["n"] & 0xFFFFFFFF):     # (with ONFAIL=count the frame's counter is adopted only once the frame has
        # decoded: _tab_update(n_frame=...); a frame rejected later in parsing leaves the receiver as it was)
        _tab_fail("n", f"table frame counter {n} != this receiver's {st['n']} (a frame was skipped or repeated)", n, reset)
    if idfp != own_id:
        _tab_fail("id", f"the frame's token-id fingerprint {idfp} != this receiver's ids {own_id}", n, reset)
    if flags & 1:
        _TAB_STATS["checks"] += 1
        tfp = int(h[off_fp:off_fp + 8].view(np.int64)[0])
        if not due:             # (only after a counter failure: this receiver did not expect a check here)
            own_fp = int(_tab_fp(st).item())
        if tfp != own_fp:
            _tab_fail("fp", f"table fingerprint {tfp} (sender) != {own_fp} (receiver) at table frame {n}", n, reset)
        elif n > 0 and not _lift_soft_resync():  # frame-basis resync waits for the body and both checks
            _TAB_RESYNC["probation"] = False
    lv, chk = None, None
    if lift:                    # feat/comp-lift: the version this frame was coded with (a lag change or a reset mark:
        ver = _lift_view_ver(ls, taps > 0, reset)   # the empty one; the state changes once the frame has decoded)
        empty_lag = (taps > 0) if ver is not ls["cur"] else None
        lexp = _tab_due(n) or (bool(ls["post_refresh"]) and not reset)
        if bool(flags & _LIFT_FP_FLAG) != lexp:
            _lift_fail(f"lifting fingerprint flag {bool(flags & _LIFT_FP_FLAG)} at table frame {n}, this receiver "
                       f"expects {lexp} (a refresh on one end only, or CHECK differs)", n, reset)
        if bool(flags & _LIFT_CHK_FLAG) != (_lift_chk_due(n) and not reset):
            raise ValueError(f"table block: code-hash flag {bool(flags & _LIFT_CHK_FLAG)} at table frame {n} "
                             f"(CODEC_FWD_LIFT_CHECK must be equal on both ends)")
        if flags & _LIFT_FP_FLAG:
            _LIFT_STATS["checks"] += 1
            lfp = int(h[off_lfp:off_lfp + 8].view(np.int64)[0])
            mine_ = ov[2] if (empty_lag is None and len(ov) > 2 and (due or ls["post_refresh"])) else \
                int(_lift_state_fp(ls, empty_lag).item())
            if lfp != mine_:
                _lift_fail(f"lifting-state fingerprint {lfp} (sender) != {mine_} (receiver) at table frame {n}", n, reset)
        if flags & _LIFT_CHK_FLAG:
            chk = int(h[off_chk:off_chk + 8].view(np.int64)[0])
        lv = _lift_coding_view(ls, ver, Rc, idf)
    # 3. the prediction
    if mbyte == 4:
        return dict(table=True, st=st, cand=reset, r1st=r1st, ids=idf, a=a, R=Rc, stepv=stepv, half=half, n=n), o2
    A = by[o + hl - 2 * taps * K * K:o + hl] if taps else None
    kq = _tab_kq(st, Rc, stepv, half)
    return dict(table=True, st=st, cand=reset, taps=taps, kq=kq, ids=idf, A=A, a=a, R=Rc, stepv=stepv, half=half,
                n=n, lift=lift, ls=ls, lv=lv, lhist=bool(flags & 1), lcheck=bool(lift and flags & _LIFT_FP_FLAG),
                chk=chk), o + hl


def _tab_val_extent(o, end, taps, K, lift):
    hl = _TAB_HEAD + 8 + 8 * int(lift) + 2 * taps * K * K
    if o + hl > end:
        raise ValueError(f"table block of {hl} bytes overruns the body (offset {o}, end {end})")
    return hl


def _tab_parse_val(by, o, end, h, st, mbyte, taps, a, n, idfp, own_id, idf, stepv, Rc, half, K, cands=(), ls=None,
                   tagged=None):
    """Receiver, a validation frame (flags 1 | 4): the state its tag names (epoch = a mod 2^16, n mod 2^32) must be
    this end's current epoch and live table or a ring entry (one message back when the last training message was not
    parked); its ids and its fingerprint must agree (_tab_val_fail). A lifted frame's
    body-flag read supplies its tag, so both fingerprints travel in the parser's host read."""
    ep = _PRED_EPOCH["rx"] if (_PRED_EPOCH["rx"] & 0xFFFF) == a else -1
    hs = tagged if tagged is not None else codec_pred_state_at("rx", ep, n)
    if hs is None:
        held = sorted([st["n"]] + [nr for nr, _ in st["ring"]])
        _tab_val_fail(f"tagged table frame {n} of epoch {a} (mod 2^16); this receiver holds frames "
                      f"{held[0]}..{held[-1]} of epoch {_PRED_EPOCH['rx']}", n, a)
    if idfp != own_id:
        _tab_val_fail(f"the frame's token-id fingerprint {idfp} != this receiver's ids {own_id}", n, a)
    view = hs["stored tables"]
    lift = ls is not None       # feat/comp-lift: + the tagged lifting version's fingerprint
    hl = _tab_val_extent(o, end, taps, K, lift)
    tfp = int(h[_TAB_HEAD:_TAB_HEAD + 8].view(np.int64)[0])
    if len(cands) == 2 and view["T"] is st["T"]:      # (read with the header: no extra host read)
        own_fp = cands[0]
    elif tagged is not None:
        own_fp = cands[0]
    elif len(cands) == 2 and st["ring"] and view["T"] is st["ring"][-1][1]:
        own_fp = cands[1]
    else:                       # (a tag further back: one more host read)
        own_fp = int(_tab_view_fp(view).item())
    _TAB_STATS["val_checks"] += 1
    if tfp != own_fp:
        _tab_val_fail(f"table fingerprint {tfp} (sender) != {own_fp} (receiver) at tagged table frame {n}", n, a)
    lv = None
    if lift:                    # feat/comp-lift: the tag's version (state after n training frames) and its fingerprint
        ver = hs["lifting second moments"]["ver"]
        lfp = int(h[_TAB_HEAD + 8:_TAB_HEAD + 16].view(np.int64)[0])
        mine_ = cands[1] if tagged is not None else int(_lift_ver_fp(ver, by.device).item())
        _LIFT_STATS["val_checks"] += 1
        if lfp != mine_:
            _tab_val_fail(f"lifting version fingerprint {lfp} (sender) != {mine_} (receiver) at tagged table "
                          f"frame {n}", n, a)
        lv = _lift_coding_view(ls, ver, Rc, idf)
    A = by[o + hl - 2 * taps * K * K:o + hl] if taps else None
    kq = _tab_kq(view, Rc, stepv, half)
    return dict(table=True, frozen=True, st=st, taps=taps, kq=kq, ids=idf, A=A, a=0, R=Rc, stepv=stepv, half=half,
                n=n, epoch=a, lift=lift, lv=lv), o + hl


def _tab_restore_rx(codes: Tensor, u: Tensor, ts: dict, bits: int):
    """Receiver: (qh, q uint8) of a parsed table frame (the table is updated after the decode, _decode_frame); counted
    once the restore (r1u: with R1's decoded-code checksum) has succeeded (fix round 2 item 8)."""
    if "r1st" in ts:            # r1u: R1's restore, with the codes for the table update
        out = _r1_restore_qh(codes, u, ts["r1st"], bits, want_q=True)
    else:
        if ts.get("lift"):      # feat/comp-lift: undo the lifting first; its symbols feed the state update
            codes = _lift_inverse(codes, ts["ids"], ts["lv"], ts["half"])
            ts["lift_sym"] = codes
        out = _tab_restore_q(codes, u, ts["ids"], ts["kq"], ts["A"], ts["taps"], bits)
    # The caller counts the frame after verifying the optional code hash and bf16 output.
    return out


def codec_table_report() -> str:
    """One line per rank with table frames (end of run)."""
    s = _TAB_STATS
    if not any(s[k] for k in ("tx", "rx", "val_tx", "val_rx", "val_fallback", "val_r1_mode0", "fail_val")) \
            and not any(_TAB_BYTES.values()) and not (CODEC_ON and CODEC["FWD_TABLE_VAL"] == "frozen"
                                                     and _tab_mode() is not None):
        return ""
    val = ""
    if CODEC["FWD_TABLE_VAL"] == "frozen" or s["val_tx"] or s["val_rx"] or s["val_fallback"] or s["val_r1_mode0"]:
        val = (f"; validation frames: {s['val_tx']} sent, {s['val_rx']} decoded ({s['val_checks']} fingerprint "
               f"checks), {s['val_fallback']} sent in mode 0 (no prediction; must be 0 in the recipe), "
               f"{s['val_r1_mode0']} r1u frames R1 sent in its mode 0, {s['fail_val']} failed checks")
        if s["val_dropped"]:
            val += f", {s['val_dropped']} replaced by zeros (their passes report a degraded loss: see the VALIDATION FRAME REPLACED lines)"
    for ph in sorted({k[0] for k in _TAB_BYTES}, key=str):
        tt, tv = _TAB_BYTES[(ph, "train", "t")], _TAB_BYTES[(ph, "val", "t")]
        val += (f"; phase {ph} sent: training {(_TAB_BYTES[(ph, 'train', 'b')] / tt) if tt else float('nan'):.3f} "
                f"B/token ({tt} tokens), validation {(_TAB_BYTES[(ph, 'val', 'b')] / tv) if tv else float('nan'):.3f} "
                f"B/token ({tv} tokens; scored passes)")
    return (f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]}: {s['tx']} table frames sent, {s['rx']} decoded, "
            f"{s['checks']} fingerprint checks, failures: fingerprint {s['fail_fp']}, counter {s['fail_n']}, "
            f"ids {s['fail_id']}" + (f", counter adoptions {s['adopted']}" if s["adopted"] else "")
            + (f"; resync: {s['resync_req']} requests sent, {s['resets_tx']} resets as sender, {s['resets_rx']} as "
               f"receiver, {s['unsynced']} frames decoded before a reset, {s['resync_stale']} stale requests ignored"
               if CODEC["FWD_TABLE_ONFAIL"] == "resync" else "") + val)


def codec_table_prewarm(device, rows=None) -> None:
    """CODEC_FWD_PRED=r1t / tab before the clock: per frame size, two synthetic frames through pack + unpack on
    SCRATCH tables (the run's tables are never touched), each decode checked against the same frame coded without the
    table (mode 0, same seed); compiles every table kernel (kq, fit, symbols, restore, update, fingerprints). Restores
    the seed sequence and the table counters; drops the scratch tables. One line per rank."""
    t0 = time.perf_counter()
    sizes = sorted({CODEC["FRAME_ROWS"] or int(r) for r in (rows or [CODEC["MSG_ROWS"]]) if int(r) > 0})
    seq, K = _CODEC_SEQ[0], CODEC["K"]
    _pred_state_scratch_enter()     # fix round 2, item 1: this loopback on its own empty level (every registered state)
    try:
        for fr in sizes:
            gen = torch.Generator(device=device).manual_seed(20261130 + fr)
            ids = torch.randint(0, 512, (fr, CODEC_T), generator=gen, device=device, dtype=torch.int32)
            mu = torch.randn(512, K, generator=gen, device=device)
            vconst = torch.randn(K, generator=gen, device=device)
            ids_c = torch.full((fr, CODEC_T), 7, device=device, dtype=torch.int32)
            mode = _tab_mode()
            # r1u whose R1 has no predictor (no id means, no lag taps) sends every frame in its mode 0: the table never
            # updates, in pre-warm or training, so there is nothing to compile (review of ad600a5, item 5: warn)
            never = mode == "r1u" and not CODEC["FWD_PRED_MEANS"] and not CODEC["FWD_PRED_TAPS"]
            for i in range(2):          # two frames: the second predicts from the first one's update
                ran = False
                for cand in range(2):   # 0: id means AND lag structure (vectors repeated over runs of 32 positions):
                    # R1 pays with means and with lag alone (lag-only r1u; fix round 2 item 4); 1: one constant vector
                    # for every token of one id, the most compressible frame, so a small frame (one row, scalar
                    # Huffman) fits its capacity as a marked frame (review of ad600a5, item 5)
                    x = torch.zeros(fr, CODEC_T, K + 1, dtype=torch.bfloat16, device=device)
                    if cand == 0:
                        runs = torch.randn(fr, -(-CODEC_T // 32), K, generator=gen, device=device)
                        runs = runs.repeat_interleave(32, dim=1)[:, :CODEC_T]
                        x[..., :K] = mu[ids.long()] + runs + 0.05 * torch.randn(fr, CODEC_T, K, generator=gen,
                                                                               device=device)
                        idc = ids
                    else:
                        x[..., :K] = vconst
                        idc = ids_c
                    outs, frames = [], []
                    for scoped in (True, False):
                        _CODEC_SEQ[0] = seq + 1000 + 10 * i + cand
                        with codec_table_scope(0, scratch=True) if scoped else nullcontext():
                            tx0 = _tab_find("tx", True)
                            n0 = tx0["n"] if tx0 is not None else 0
                            l0 = (_LIFT_STATS["tx"], _LIFT_STATS["rx"])
                            _r1_ids("tx", idc)
                            pl, n = pack(x, False)
                            by = pl.contiguous().view(torch.uint8).view(-1).clone()
                            by[n:] = 0
                            _r1_ids("rx", idc)
                            outs.append(unpack(by.view(torch.bfloat16).view(pl.shape), (x.shape, x.dtype), False))
                            frames.append(by)
                            if scoped:      # did the frame go through the table path, coded AND decoded? (item 4)
                                tx1, rx1 = _tab_find("tx", True), _tab_find("rx", True)
                                ran = tx1 is not None and rx1 is not None and tx1["n"] == n0 + 1 and \
                                    rx1["n"] == n0 + 1
                                if _lift_mode():    # feat/comp-lift: and through the lifting path, both ends
                                    ran = ran and _LIFT_STATS["tx"] == l0[0] + 1 and _LIFT_STATS["rx"] == l0[1] + 1
                    ref = _tab_prewarm_ref(frames[0], x, fr) if _tab_mode() in _LIFT_FIXED else None
                    if ref is not None:     # feat/comp-lift, fixed basis (R = I): the frame decodes to its own codes
                        if not torch.equal(outs[0], ref):
                            raise RuntimeError(f"CODEC_FWD_PRED={mode}: the pre-warm lifted frame of {fr} rows did not "
                                               f"decode to its own codes (same basis, step and dither)")
                    elif not torch.equal(outs[0], outs[1]):
                        raise RuntimeError(f"CODEC_FWD_PRED={mode}: the pre-warm table frame of {fr} rows did not "
                                           f"decode exactly")
                    if ran:
                        break
                if not ran and never:
                    print(f"CODEC_FWD_PRED=r1u rank {_CODEC_STAGE[0]}: CODEC_FWD_PRED_MEANS=0 and CODEC_FWD_PRED_TAPS=0 "
                          f"leave R1 no predictor: every frame goes out in its mode 0 and the table never updates "
                          f"(nothing to pre-warm at {fr} rows)", flush=True)
                    break
                if not ran:
                    raise RuntimeError(
                        f"CODEC_FWD_PRED={mode}: no pre-warm frame {i} of {fr} rows went through the table path (both "
                        f"synthetic frames declined or fell back): its kernels would first compile in a training tick")
            if _lift_mode():            # feat/comp-lift: the refresh / publish, fingerprint and decay kernels on the
                for key, ls_ in list(_LIFT.items()):    # only this loopback level owns these buffers
                    if key[1] == _LIFT_SCRATCH[0]:
                        _lift_refresh(ls_, None)
                        if ls_["kind"] == "k":
                            # The two loopback frames precede the first scheduled publish. Compile the
                            # learned view as well, including a populated own-id and the pooled slot.
                            _liftk_derive(ls_, ls_["cur"], torch.eye(K, device=device), ids.reshape(-1))
                        _lift_fp(ls_).item()
                        _lift_ver_fp(ls_["cur"], ls_["S2"].device).item()
                        _lift_state_fp(ls_, True)
                        _lift_state_fp(ls_, False)
                        ls_["cur"]["fp"] = None
                        S2_ = ls_["S2"]
                        _lift_kernels(S2_.device)["decay"][(-(-S2_.numel() // 4096),)](S2_, S2_.numel(), 655,
                                                                                       BLOCK=4096, num_warps=8)
    finally:
        _CODEC_SEQ[0] = seq
        _pred_state_scratch_exit()  # (drops the level and restores the table statistics)
    print(f"CODEC_FWD_PRED={_tab_mode()} rank {_CODEC_STAGE[0]}: pre-warmed table frames of {sizes} rows in "
          f"{time.perf_counter() - t0:.2f} s; taps {CODEC['FWD_PRED_TAPS'] if _tab_mode() in ('r1t', 'r1tl', 'r1tk') else 0}, horizon "
          f"clamp({CODEC['FWD_TABLE_HFRAC']} t, {CODEC['FWD_TABLE_HMIN']}, {CODEC['FWD_TABLE_HMAX']}) ticks, C0 "
          f"{CODEC['FWD_TABLE_C0']}, fingerprint every {CODEC['FWD_TABLE_CHECK']} frames, on failure "
          f"{CODEC['FWD_TABLE_ONFAIL']}", flush=True)


def _tab_prewarm_ref(by: Tensor, x: Tensor, fr: int):
    """feat/comp-lift: the decode a table frame must produce, rebuilt from its own header (seed, step D, basis R) and
    the input: q = clamp(floor(z R / D + u)), z_hat = ((q + 1/2 - u) D) R^T, in the encoder's / decoder's float
    order. Lossless table / lifting paths must reproduce it bit for bit, whatever the basis or clipping. None for
    layouts it does not cover (token scales, escapes, no KLT)."""
    K, T = CODEC["K"], x.shape[1]
    L = codec_layout(fr, False, T)
    if "klt" not in L or L.get("tscale") or CODEC["ESCAPE"] or not _huff(False):
        return None
    bits = _leg(False)[0]
    half = 2 ** (bits - 1)
    b = by[4:]
    seed = int(b[0:4].clone().view(torch.int32).item())
    o = L["seed"]
    step = b[o:o + L["scales"]].clone().view(torch.bfloat16).float().view(1, 1, 1)
    o += L["scales"]
    R = b[o:o + L["klt"]].clone().view(torch.float32).view(K, K)
    zf = x[..., :K].float()
    y = (zf.reshape(-1, K).double() @ R.double()).float().view(fr, T, K) / step
    u = _dither(seed, y.shape, y.device)
    q = torch.floor(y + u).clamp_(-half, half - 1)
    zh = (q + 0.5 - u) * step
    zh = (zh.reshape(-1, K).double() @ R.double().T).float().view(fr, T, K)
    out = torch.zeros_like(x)
    out[..., :K] = zh.to(torch.bfloat16)
    if x.shape[-1] > K:
        out[..., K:] = x[..., K:]
    return out


def codec_pred_ids_missing(preds, means: bool, have_ids: bool) -> list:
    """The forward predictors among `preds` that need the token ids at both ends while this run has no id source
    (start-up and every scheduled phase are checked): every table mode always, R1 with its id means."""
    need = [p for p in preds if p in _TAB_MODE_BYTE or (p == "r1" and means)]
    return [] if have_ids else need


def codec_tables_in_run() -> bool:
    """Table mode at start-up or in any scheduled phase (from the launch environment: equal on every rank)."""
    modes = tuple(_TAB_MODE_BYTE)
    if not CODEC_ON:
        return False
    if _env("CODEC_FWD_PRED", "none") in modes:
        return True
    return bool(globals().get("MBSW_ON")) and any(ph.get("FWD_PRED") in modes for _, ph in MBSW_PHASES)


def codec_table_agreement_line(per_rank: list) -> str:
    """End of run: the rx state of stage s + 1 against the tx state of stage s at the receiver's (epoch, frame count),
    both ends' CURRENT states named explicitly (the first entry of each side). Entries: codec_table_fingerprints. A
    sender may have coded frames its receiver never decoded before the stop (held / in flight / parked): if the
    receiver's (epoch, count) is not among the sender's states, the boundary is "compared by in-run checks only" (a
    state too large for a ring can always say that), never DIFFER. A cut inside a resync episode (different epochs, a
    request outstanding, a reset armed) or after a counted counter adoption is "not concluded", never equal."""
    parts, bad, open_, undecided = [], 0, 0, 0
    for s in range(len(per_rank) - 1):
        txs = [e for e in per_rank[s] if e[0] == "tx"]
        rxs = [e for e in per_rank[s + 1] if e[0] == "rx"]
        if not txs or not rxs:
            continue
        txm = {e[2]: e[3] for e in per_rank[s] if e[0] == "mark" and e[1] == "tx"}
        rxm = {e[2]: e[3] for e in per_rank[s + 1] if e[0] == "mark" and e[1] == "rx"}
        (_, ep_tx, n_tx, _), (_, ep_rx, n_rx, fp_rx) = txs[0], rxs[0]
        tx = {(e[1], e[2]): e[3] for e in txs}
        if rxm.get("adopted"):
            undecided += 1
            parts.append(f"b{s} not concluded: the receiver adopted a frame counter {rxm['adopted']} time(s) "
                         f"(ONFAIL=count)")
        elif rxm.get("pending") or txm.get("pending") or ep_tx != ep_rx:
            undecided += 1
            parts.append(f"b{s} not concluded: reset pending at the cut (tx epoch {ep_tx}, rx epoch {ep_rx}"
                         + (", receiver request outstanding" if rxm.get("pending") else "")
                         + (", sender reset armed" if txm.get("pending") else "") + ")")
        elif (ep_rx, n_rx) in tx:
            same = tx[(ep_rx, n_rx)] == fp_rx
            bad += not same
            parts.append(f"b{s} {'equal' if same else 'DIFFER'} at frame {n_rx}" +
                         (f" ({n_tx - n_rx} sent after it, not decoded before the stop)" if n_tx != n_rx else ""))
        elif n_tx > n_rx:
            open_ += 1
            parts.append(f"b{s} lead {n_tx - n_rx} frames: compared by in-run checks only")
        else:
            bad += 1
            parts.append(f"b{s} DIFFER (receiver at frame {n_rx}, ahead of its sender's {n_tx})")
    if bad:
        verdict = f"{bad} DIFFER"
    elif open_ or undecided:
        verdict = "equal where comparable" + (f", {open_} by in-run checks only" if open_ else "") + \
            (f", {undecided} not concluded" if undecided else "")
    else:
        verdict = "ALL EQUAL"
    return f"CODEC_FWD_PRED tables at the end of the run: {verdict}; " + ", ".join(parts)


def codec_table_fingerprints() -> list:
    """End of run, this rank's run tables: (side, epoch, n, fingerprint) of every state an end holds, its CURRENT
    state first, then the ring (same epoch); an end without a table holds the empty table at count 0. Plus
    ("mark", side, what, value) entries that make the boundary's comparison "not concluded": "adopted" (counted
    counter adoptions under ONFAIL=count) and "pending" (a resync request outstanding at the receiver, or a reset armed
    at the sender: the cut fell inside an episode). Resync review 2, confirmation review 4."""
    out, have = [], set()
    for (side, level, _), st in sorted(_TAB.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if level == 0:
            have.add(side)
            ep = _PRED_EPOCH[side]
            out.append((side, ep, int(st["n"]), int(_tab_fp(st).item())))
            for n, T in st.get("ring", []):
                out.append((side, ep, int(n), int(_tab_fp(dict(T=T, fp=None)).item())))
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    for side in ("tx", "rx"):          # an end that never coded a table frame holds the empty table
        if side not in have:
            z = torch.zeros(CODEC_VOCAB, CODEC["K"] + 1, dtype=torch.int64, device=dev)
            out.append((side, _PRED_EPOCH[side], 0, int(_tab_fp(dict(T=z, fp=None)).item())))
    if _TAB_STATS["adopted"]:
        out.append(("mark", "rx", "adopted", int(_TAB_STATS["adopted"])))
    if _TAB_RESYNC["request"] or _TAB_RESYNC["requested"]:
        out.append(("mark", "rx", "pending", 1))
    if _TAB_RESYNC["reset_pending"]:
        out.append(("mark", "tx", "pending", 1))
    return out


# ---- feat/comp-lift: per-id integer lifting of the table symbols (CODEC_FWD_PRED=r1tl | tabl | r1tk | tabk;
# notes/dir6_lift.md) ----------------------------------------------------------------------------------------------------
# Lifting modes are r1t / tab (same block, mode byte 2 / 3, same restore) plus one lossless step on the residual
# symbols: s = sym - half (sym the table frame's residual symbol, [0, 2^bits)); for coordinate j of a token with id v:
#   p_j = (sum_{k<j} W[v, j, k] s_k + 2^11) >> 12  (W int16 Q12, strictly lower triangular; int32 exact: |s| <= 2^7,
#   |W| < 2^15, 31 terms < 2^27, so order-free); sym'_j = (sym_j - p_j) mod 2^bits. The receiver restores j = 0..31 in
#   order (sym_j = (sym'_j + p_j) mod 2^bits, p_j from the already restored s_<j); a bijection per j, so lossless.
# rANS context of sym'_j: cls[v, j] (8 scale classes from the LDL diagonal) x 4 dither bins, delivered to the unchanged
# rANS kernels as a dyadic context carrier u' = (cls * 4 + ubin + 1/2) / 32 - 1/2 with cfg (no ch, no cls, nb = 32);
# both ends know cls before the body is decoded.
# Two bases (the block's features byte says which: 1 fixed, 2 frame):
#  * r1tl / tabl (FIXED basis): the table frame is coded with R = I (the KLT path's basis-free common step D, the R slot
#    carries the identity); S2 = decayed sums of s_i s_j 2^8 of the symbols themselves; W / classes for every id from S2
#    after every CODEC_FWD_LIFT_REFRESH-th lifted frame (_lift_refresh), kept as the current and previous version.
#  * r1tk / tabk (FRAME basis): the frame keeps today's frame KLT R and step D, so the codes q, and every decoded value,
#    are bit-identical to r1t / tab. The statistic lives in the projection basis: each token's frame-basis symbols are
#    rotated back with the integer R_q = rint(2^14 R) (R the header's fp32 matrix; the product by 2^14 is exact, so both
#    ends form the same int16 matrix) and rounded to Q4: s_z = (R_q s + 2^9) >> 10 (int32 exact, |R_q s| < 2^24);
#    S2 = decayed sums of s_z,i s_z,j (Q8, the fixed mode's scale). Every REFRESH-th lifted frame publishes the shrunk
#    per-id moments A = trunc((S2_v + PS Mp) / (n_v + PS)) (int32 Q8, clamped), the pooled Mp and own_v = [n_v >= NMIN]
#    (current + previous version, for validation tags). EVERY frame then derives W / classes in its own basis for the
#    ids it carries (both ends, before entropy coding / decoding: the classes are rANS contexts): C = rint(R_q^T rint(A
#    R_q / 2^14) / 2^14) by signed-byte integer dots. |A| <= 2^31 and column L1 of R_q < 2^16.6, so both products
#    equal the original exact fp64 sums. Symmetrise from the lower triangle, then run the bounded LDL. Ids with
#    own = 0 use slot V: the pooled matrix rotated once per frame.
# The LDL (_l_ldl; both bases): Q16, right-looking, truncating division, pivot floor RIDGE / 2 (exact pivots of a PSD
# matrix + ridge are >= RIDGE), the multiplier clamped to +-2^24, the trailing matrix clamped to +-2^36 after every Schur
# update (and on input): |col 2^16| <= 2^52, |col l| <= 2^60, |X update| <= 2^58: int64 for every input.
# State per end (side, scratch level, device): S2 int64 [V, 528] (bound for a whole run, no decay, every token on one
# id: per sample <= 2^29 (frame basis, stride 4) / 2^24 (fixed), N = 2^30.2 tokens: < 2^59.3), its own count C2 (Q16),
# the lag kind, the lifted-frame count m, the decay accumulator. The statistic depends on the lag: a frame whose lag
# (taps > 0) differs from the state's is coded from an empty view and resets the state when final / decoded (e.g. at
# the r1tk (160) -> tabk (256) switch); the version learned before stays available to validation tags before the
# switch. A resynchronisation (ONFAIL=resync) codes its marked frame from an empty view; the registry's reset hook
# empties the state when the tables commit the reset. Frame-basis resync drops disagreeing training frames
# and unmarked frames in flight until the marked frame restores agreement.
_LIFT = {}               # (side, scratch level, device index) -> dict(S2, C2, lag, m (lifted frames), versions, ...)
_LIFT_STATS = dict(tx=0, rx=0, refresh=0, resets=0, dropped=0, checks=0, fail_lfp=0, val_checks=0, chk=0)
_LIFT_FRAME_COUNTS = {}  # debug-only schedule vs codec accounting by phase for the operator canary
_LIFT_PENDING = [None]   # the sender's lifted frame in flight inside _encode_frame (applied when the frame is final)
_LIFT_NCLS, _LIFT_NB = 8, 4
_LIFT_CFG = (False, False, _LIFT_NCLS * _LIFT_NB)       # the rANS context set of a lifted frame
_LIFT_NP = 528
_LIFT_RIDGE = 5461       # Q16 ridge: 2^16 / 12 (the predictors carry their own quantisation noise)
_LIFT_FP_FLAG = 8        # table block flags bit 3: the lifting fingerprint follows (bits 0..2 are comp-tables': table
                         # fingerprint, reset mark, frozen validation frame)
_LIFT_CHK_FLAG = 16      # flags bit 4 (CODEC_FWD_LIFT_CHECK, debug): the sender's code hash follows
_LIFT_FIXED, _LIFT_FRAME = ("r1tl", "tabl"), ("r1tk", "tabk")
_LIFT_MODES = _LIFT_FIXED + _LIFT_FRAME
_LIFT_I32 = 2 ** 31 - 1


def _lift_mode() -> bool:
    return _tab_mode() in _LIFT_MODES


def _liftk() -> bool:
    """The frame-basis lifting modes (r1tk / tabk)."""
    return _tab_mode() in _LIFT_FRAME


def _lift_feat() -> int:
    """The table block's features byte for this receiver / sender: 0 no lifting, 1 fixed basis, 2 frame basis."""
    return 2 if _liftk() else 1 if _lift_mode() else 0


def _lift_chk_due(n: int) -> bool:
    """CODEC_FWD_LIFT_CHECK=N (debug): every N-th training table frame (by its 32-bit counter) of a frame-basis mode
    carries the sender's code hash; the receiver compares its decoded codes and its decode with today's mode-0
    dequantisation of them."""
    N = CODEC.get("FWD_LIFT_CHECK", 0)
    return _liftk() and isinstance(N, int) and N > 0 and (n & 0xFFFFFFFF) % N == 0


def _lift_state(side: str, dev, scratch: bool = False) -> dict:
    """This end's lifting state at the current scratch level (as comp-tables' _tab_state: level 0 = the run's)."""
    level = _LIFT_SCRATCH[0]
    if scratch and level == 0:
        raise AssertionError("CODEC_FWD_PRED lifting: a scratch-scoped frame outside a scratch level")
    scratch = level > 0
    key = (side, level, dev.index if dev.index is not None else torch.cuda.current_device())
    kind = "k" if _liftk() else "l"
    if key not in _LIFT:
        K, V = CODEC["K"], CODEC_VOCAB
        ls = dict(kind=kind, S2=torch.zeros(V, _LIFT_NP, dtype=torch.int64, device=dev),
                  C2=torch.zeros(V, dtype=torch.int64, device=dev),     # S2's own count (Q16)
                  lag=None, m=0, acc_a=0, fp=None, hist={}, fresh=not scratch, post_refresh=False,
                  cur=_lift_ver_empty(), prev=None)     # versions: dict(n_from, ...); see _lift_select
        if kind == "k":     # per-frame W / classes scratch (slot V: the pooled matrix), the frame's id flags
            ls.update(W=torch.zeros(V + 1, K, K, dtype=torch.int16, device=dev),
                      cls=torch.zeros(V + 1, K, dtype=torch.uint8, device=dev),
                      act=torch.zeros(V, dtype=torch.uint8, device=dev))
        _LIFT[key] = ls
    ls = _LIFT[key]
    if ls["kind"] != kind:
        raise RuntimeError(f"CODEC_FWD_PRED={_tab_mode()}: this end's lifting state is of the other basis (a run mixes "
                           f"fixed-basis r1tl / tabl and frame-basis r1tk / tabk phases; refused at start-up)")
    return ls


def _lift_ver_empty(n_from=None) -> dict:
    """The empty version (W = 0: pass-through, class 0) from table-frame count n_from on."""
    return dict(empty=True, n_from=n_from, fp=None)


def _lift_first_use(ls: dict, side: str) -> None:
    """The first use of a run's lifting state (either end, before it codes / decodes anything, before any fingerprint
    is computed or cached, and for validation frames too) must find EVERYTHING the lifting path depends on empty: S2,
    its count, the versions, the lifted-frame count, the decay accumulator, the lag kind. Raises otherwise (state from
    outside training), whatever ONFAIL says; nothing is cached, so a corrected retry is checked afresh."""
    if not ls.get("fresh"):
        return
    if _TAB_VAL.get() and ls.get("fresh_val"):   # (validation frames commit nothing: one scan covers them all until
        return                                   # the first training frame; that frame scans afresh)
    nz = sum(int(torch.count_nonzero(ls[k]).item()) for k in ("S2", "C2"))
    cur = ls["cur"]
    vers = not cur.get("empty") or cur["n_from"] is not None or cur["fp"] is not None or ls["prev"] is not None
    if nz or vers or ls["m"] or ls["acc_a"] or ls["lag"] is not None or ls["fp"] is not None:
        raise RuntimeError(f"CODEC_FWD_PRED lifting rank {_CODEC_STAGE[0]} ({side}): the first lifted frame found a "
                           f"non-empty state ({nz} nonzero entries, versions {vers}, m {ls['m']}, accumulator "
                           f"{ls['acc_a']}, lag {ls['lag']}, cached fingerprint {ls['fp'] is not None}): state from "
                           f"outside training")
    # The guard is disarmed by _lift_commit, when a training frame is final (sender) / decoded (receiver): a first
    # training frame that falls back to plain bytes, or a first validation frame, leaves it armed on BOTH ends
    # (review of 3341c35, finding A: disarming here left the sender disarmed and the receiver armed after a fallback).
    if _TAB_VAL.get():
        ls["fresh_val"] = True
    print(f"CODEC_FWD_PRED lifting rank {_CODEC_STAGE[0]} ({side}): first lifted frame from an empty state"
          + (" (validation)" if _TAB_VAL.get() else ""), flush=True)


def _lift_hist(ls: dict, side: str, n: int, fp) -> None:
    """Keep the fingerprints of the last 4 checked frames, keyed (epoch, n) (end-of-run agreement at a frame count
    both ends reached in the same epoch)."""
    ls["hist"][(_PRED_EPOCH[side], int(n))] = fp
    while len(ls["hist"]) > 4:
        ls["hist"].pop(min(ls["hist"]))


def codec_lift_in_run() -> bool:
    if not CODEC_ON:
        return False
    if _env("CODEC_FWD_PRED", "none") in _LIFT_MODES:
        return True
    return bool(globals().get("MBSW_ON")) and any(ph.get("FWD_PRED") in _LIFT_MODES for _, ph in MBSW_PHASES)


def codec_lift_fingerprints() -> list:
    """(side, (epoch, n), fingerprint): this rank's run lifting states at their checked frames and now (n = the
    table's frame count)."""
    out = []
    for key, ls in sorted(_LIFT.items(), key=lambda kv: kv[0][:2]):
        if key[1]:
            continue
        st = _TAB.get(key)          # (comp-tables keys its tables by the same (side, level, device))
        for k, fp in ls["hist"].items():
            out.append((key[0], k, int(fp.item()) if torch.is_tensor(fp) else int(fp)))
        if st is not None:
            out.append((key[0], (_PRED_EPOCH[key[0]], int(st["n"])), int(_lift_fp(ls).item())))
    return out


def codec_lift_agreement_line(per_rank: list) -> str:
    """End of run: the lifting state of the rx end of stage s + 1 against the tx end of stage s at the largest
    (epoch, frame count) recorded on both (the epochs are each end's reset counts: equal on a healthy boundary)."""
    parts, bad, open_ = [], 0, 0
    for s in range(len(per_rank) - 1):
        tx = {tuple(k): fp for side, k, fp in per_rank[s] if side == "tx"}
        rx = {tuple(k): fp for side, k, fp in per_rank[s + 1] if side == "rx"}
        if not tx and not rx:
            continue
        common = set(tx) & set(rx)
        if common and max(tx)[0] == max(rx)[0] == max(common)[0]:
            k = max(common)
            same = tx[k] == rx[k]
            bad += not same
            parts.append(f"b{s} {'equal' if same else 'DIFFER'} at epoch {k[0]} frame {k[1]}" +
                         (f" (tx at {max(tx)}, rx at {max(rx)})" if max(tx) != k or max(rx) != k else ""))
        else:
            open_ += 1
            parts.append(f"b{s} not comparable (tx {sorted(tx)}, rx {sorted(rx)})")
    if not parts:
        return "CODEC_FWD_PRED lifting states at the end of the run: none on any rank"
    verdict = "ALL EQUAL" if not bad and not open_ else f"{bad} DIFFER, {open_} not comparable"
    return f"CODEC_FWD_PRED lifting states at the end of the run: {verdict}; " + ", ".join(parts)


_LIFT_SCRATCH = [0]          # scratch-mode depth (comp-tables' predictor-state registry: pre-warms, MBSW rehearsal)
_LIFT_SCRATCH_STATS = []


def _lift_scratch_enter() -> None:
    """comp-tables' registry: a NEW scratch level, empty on entry."""
    _LIFT_SCRATCH_STATS.append(dict(_LIFT_STATS))
    _LIFT_SCRATCH[0] += 1
    for k in [k for k in _LIFT if k[1] == _LIFT_SCRATCH[0]]:
        del _LIFT[k]


def _lift_scratch_leave() -> None:
    """Drop the innermost scratch level (it leaves nothing behind) and restore the statistics."""
    if _LIFT_SCRATCH[0] <= 0:
        return
    for k in [k for k in _LIFT if k[1] == _LIFT_SCRATCH[0]]:
        del _LIFT[k]
    _LIFT_SCRATCH[0] -= 1
    _LIFT_STATS.clear()
    _LIFT_STATS.update(_LIFT_SCRATCH_STATS.pop())
    _LIFT_PENDING[0] = None


def _lift_state_reset_all(side: str = None) -> None:
    """Trial start (side None): no lifting state, every counter zero; one end ("tx" | "rx": a resynchronisation,
    called when the tables commit the reset): that end's state at the current level back to empty (versions too: the
    epoch moves on, older tags fall back), its counters kept."""
    if side is not None:
        for key, ls in _LIFT.items():
            if key[0] == side and key[1] == _LIFT_SCRATCH[0]:
                _lift_reset(ls)
                ls["cur"], ls["prev"], ls["lag"] = _lift_ver_empty(), None, None
        return
    _LIFT.clear()
    _LIFT_FRAME_COUNTS.clear()
    _LIFT_STATS.clear()
    _LIFT_STATS.update(tx=0, rx=0, refresh=0, resets=0, dropped=0, checks=0, fail_lfp=0, val_checks=0, chk=0, warned=None)
    _LIFT_PENDING[0] = None


def _lift_find(side: str):
    level = _LIFT_SCRATCH[0]
    for key, ls in _LIFT.items():
        if key[0] == side and key[1] == level:
            return ls
    return None


def _lift_at(side: str, n: int):
    """The registry's at() hook (validation frames): the version this end's state held after n training table frames
    of the current epoch (n compared mod 2^32), or None when no longer kept. An end without lifting state: the empty
    version."""
    ls = _lift_find(side)
    if ls is None:
        return dict(ver=_lift_ver_empty(), ls=None)
    # Recover the full commit count from the exact table entry matching the 32-bit wire tag.
    # Versions can straddle a wrap, so their relative order must use the full counts.
    view = _tab_at(side, n)
    return _lift_select(ls, view["n"]) if view is not None else None


codec_pred_state_register("lifting second moments", _lift_scratch_enter, _lift_scratch_leave, _lift_state_reset_all,
                          _lift_at)


def _lift_reset(ls: dict) -> None:
    """S2, its count, the lifted-frame count and the accumulator back to empty (both ends at the same table frame:
    a lag change, a resynchronisation). The versions are handled by the caller."""
    ls["S2"].zero_()
    ls["C2"].zero_()
    ls["m"], ls["fp"], ls["acc_a"], ls["post_refresh"] = 0, None, 0, False
    _LIFT_STATS["resets"] += 1


def _lift_select(ls: dict, n_tag: int):
    """The version a validation frame tagged with n_tag (the state after n_tag committed training table frames) codes
    with: the current one if it took effect at or before n_tag, else the previous one if that did, else None (older
    than what is kept: the validation frame then goes out as today's unmarked frame). Read-only."""
    for v in (ls["cur"], ls["prev"]):
        if v is None:
            continue
        nf = v["n_from"]
        if nf is None or n_tag >= nf:
            return dict(ver=v, ls=ls)
    return None


def _lift_kind(ls: dict, lag: bool, n_next: int) -> None:
    """A committed frame whose lag differs from the state's: the state back to empty; the learned version stays the
    previous one (tags up to the switch frame), the empty one is current from n_next (= the switch frame's counter + 1:
    the state after it has been committed)."""
    if ls["lag"] is not None and ls["lag"] != lag:
        _lift_reset(ls)
        ls["prev"], ls["cur"] = ls["cur"], _lift_ver_empty(int(n_next))
    ls["lag"] = lag


def _lift_view_ver(ls: dict, lag: bool, reset: bool = False) -> dict:
    """The version a training frame with this lag is coded with: the current one, or (a lag change, or a frame marked
    for a resynchronisation) the empty one; the state itself changes only when the frame is final / decoded."""
    if reset or (ls["lag"] is not None and ls["lag"] != lag):
        return _lift_ver_empty()
    return ls["cur"]


def _lift_coding_view(ls: dict, ver: dict, Rc, idf: Tensor) -> dict:
    """W / classes (and, frame basis, the slot map) a frame is coded with. Fixed basis: the version's W / cls (empty:
    zeros, cached per device). Frame basis: derived now in this frame's basis for its ids (_liftk_derive)."""
    if ls["kind"] == "k":
        return _liftk_derive(ls, ver, Rc, idf)
    if ver.get("empty"):
        z = _lift_zero_wc(ls["S2"].device)
        return dict(W=z[0], cls=z[1], own=None)
    return dict(W=ver["W"], cls=ver["cls"], own=None)


_LIFT_ZERO = {}


def _lift_zero_wc(dev):
    """Fixed basis: the empty version's W / classes (zeros), allocated once per device."""
    key = str(dev)
    if key not in _LIFT_ZERO:
        K = CODEC["K"]
        _LIFT_ZERO[key] = (torch.zeros(CODEC_VOCAB, K, K, dtype=torch.int16, device=dev),
                           torch.zeros(CODEC_VOCAB, K, dtype=torch.uint8, device=dev))
    return _LIFT_ZERO[key]


def _lift_state_fp(ls: dict, empty_lag=None) -> Tensor:
    """The fingerprint carried on check / post-refresh frames: of the live state, or (empty_lag given: a lag change or
    a reset-marked frame) of the empty state with that lag, computed without allocating it."""
    if empty_lag is None:
        return _lift_fp(ls)
    dev = ls["S2"].device
    key = ("state", str(dev), ls["kind"], bool(empty_lag))
    if key not in _LIFT_EMPTY_FP:
        K, V = CODEC["K"], CODEC_VOCAB
        ctr = torch.tensor([0, 0, int(empty_lag)], dtype=torch.int64).to(dev)
        lens = [V * _LIFT_NP] + ([V * K * K, V * K] if ls["kind"] == "l" else []) + [V]
        _LIFT_EMPTY_FP[key] = _lift_fp_parts(lens + [ctr], dev).clone()
    return _LIFT_EMPTY_FP[key]


_LIFT_EMPTY_FP = {}


def _lift_ver_fp(ver: dict, dev) -> Tensor:
    """Fingerprint of one version (validation frames): fixed basis W | cls, frame basis A | own | Mp; cached in the
    version; the empty version from zero lengths (no allocation)."""
    if ver.get("fp") is not None:
        return ver["fp"]
    K, V = CODEC["K"], CODEC_VOCAB
    if ver.get("empty"):
        key = ("ver", str(dev), _liftk())
        if key not in _LIFT_EMPTY_FP:
            lens = [V * _LIFT_NP, V, _LIFT_NP] if _liftk() else [V * K * K, V * K]
            _LIFT_EMPTY_FP[key] = _lift_fp_parts(lens, dev).clone()
        return _LIFT_EMPTY_FP[key]
    xs = [ver["A"].view(-1), ver["own"].view(-1), ver["Mp"].view(-1)] if "A" in ver else \
        [ver["W"].view(-1), ver["cls"].view(-1)]
    ver["fp"] = _lift_fp_parts(xs, dev).clone()
    return ver["fp"]


def _lift_kernels(dev):
    key = ("lift", torch.cuda.current_device() if dev.index is None else dev.index)
    if key not in _R1_KERNELS:
        import triton
        import triton.language as tl

        @triton.jit
        def _slot(v, own, V, SLOT: tl.constexpr):
            # frame basis: ids without their own statistics read slot V (the pooled matrix of this frame)
            if SLOT:
                o = tl.load(own + v)
                v = tl.where(o != 0, v, V)
            return v

        @triton.jit
        def _l_dither_bin(u, NB: tl.constexpr):
            # The four bins of floor(fl32(u + 1/2) * 4) from the binary32 bits alone.
            # Round-to-nearest-even reaches 1/4 exactly at -1/4, 1/2 at -2^-26,
            # and 3/4 at 1/4 - 2^-25 (two binary32 steps below 1/4).
            tl.static_assert(NB == 4)
            bits = u.to(tl.int32, bitcast=True)
            mag = bits & 0x7fffffff
            negative = tl.where(mag > 0x3e800000, 0, tl.where(mag > 0x32800000, 1, 2))
            return tl.where(bits < 0, negative, tl.where(mag >= 0x3e7ffffe, 3, 2))

        @triton.jit(do_not_specialize=["N", "V"],
                    do_not_specialize_on_alignment=["sym", "ids", "W", "cls", "own", "u", "uc", "sym2"])
        def l_fwd(sym, ids, W, cls, own, u, sym2, uc, N, V, K: tl.constexpr, HALF: tl.constexpr, NB: tl.constexpr,
                  NBT: tl.constexpr, BT: tl.constexpr, SLOT: tl.constexpr):
            # sym2 = (sym - p) mod 2^bits, p = (W s + 2^11) >> 12 (int32, exact); context carrier uc
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            kk = tl.arange(0, K)
            v = tl.minimum(tl.maximum(tl.load(ids + t, mask=m, other=0), 0), V - 1).to(tl.int64)
            v = _slot(v, own, V, SLOT)
            off = t.to(tl.int64)[:, None] * K + kk[None, :]
            s = tl.load(sym + off, mask=m[:, None], other=HALF).to(tl.int32) - HALF
            w = tl.load(W + v[:, None, None] * (K * K) + kk[None, :, None] * K + kk[None, None, :],
                        mask=m[:, None, None], other=0).to(tl.int32)
            p = (tl.sum(w * s[:, None, :], axis=2) + 2048) >> 12
            tl.store(sym2 + off, ((s + HALF - p) & (2 * HALF - 1)).to(tl.uint8), mask=m[:, None])
            c = tl.load(cls + v[:, None] * K + kk[None, :], mask=m[:, None], other=0).to(tl.int32)
            uu = tl.load(u + off, mask=m[:, None], other=0.0)
            b = _l_dither_bin(uu, NB)
            tl.store(uc + off, ((c * NB + b).to(tl.float32) + 0.5) / NBT - 0.5, mask=m[:, None])

        @triton.jit(do_not_specialize=["N", "V"], do_not_specialize_on_alignment=["ids", "cls", "own", "u", "uc"])
        def l_ctx(ids, cls, own, u, uc, N, V, K: tl.constexpr, NB: tl.constexpr, NBT: tl.constexpr, BT: tl.constexpr,
                  SLOT: tl.constexpr):
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            kk = tl.arange(0, K)
            v = tl.minimum(tl.maximum(tl.load(ids + t, mask=m, other=0), 0), V - 1).to(tl.int64)
            v = _slot(v, own, V, SLOT)
            off = t.to(tl.int64)[:, None] * K + kk[None, :]
            c = tl.load(cls + v[:, None] * K + kk[None, :], mask=m[:, None], other=0).to(tl.int32)
            uu = tl.load(u + off, mask=m[:, None], other=0.0)
            b = _l_dither_bin(uu, NB)
            tl.store(uc + off, ((c * NB + b).to(tl.float32) + 0.5) / NBT - 0.5, mask=m[:, None])

        @triton.jit(do_not_specialize=["N", "V"], do_not_specialize_on_alignment=["sym2", "ids", "W", "own", "sym"])
        def l_inv(sym2, ids, W, own, sym, N, V, K: tl.constexpr, HALF: tl.constexpr, BT: tl.constexpr,
                  SLOT: tl.constexpr):
            # receiver: j = 0..K-1 in order; p_j from the restored s_<j (W strictly lower: zeros elsewhere)
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            kk = tl.arange(0, K)
            v = tl.minimum(tl.maximum(tl.load(ids + t, mask=m, other=0), 0), V - 1).to(tl.int64)
            v = _slot(v, own, V, SLOT)
            wrow = W + v[:, None] * (K * K) + kk[None, :]
            s = tl.zeros([BT, K], dtype=tl.int32)
            for j in tl.static_range(K):
                wj = tl.load(wrow + j * K, mask=m[:, None], other=0).to(tl.int32)
                pj = (tl.sum(wj * s, axis=1) + 2048) >> 12
                yj = tl.load(sym2 + t.to(tl.int64) * K + j, mask=m, other=0).to(tl.int32)
                sj = ((yj + pj) & (2 * HALF - 1)) - HALF
                s = tl.where(kk[None, :] == j, sj[:, None], s)
            off = t.to(tl.int64)[:, None] * K + kk[None, :]
            tl.store(sym + off, (s + HALF).to(tl.uint8), mask=m[:, None])

        @triton.jit(do_not_specialize=["N"], do_not_specialize_on_alignment=["sym", "Rq", "sz"])
        def l_rotq(sym, Rq, sz, N, K: tl.constexpr, HALF: tl.constexpr, BT: tl.constexpr):
            # frame basis: s_z = (R_q s + 2^9) >> 10 per token (int32 exact: |R_q| <= 2^14, |s| <= 2^7, 32 terms)
            t = tl.program_id(0) * BT + tl.arange(0, BT)
            m = t < N
            kk = tl.arange(0, K)
            off = t.to(tl.int64)[:, None] * K + kk[None, :]
            s = tl.load(sym + off, mask=m[:, None], other=HALF).to(tl.int32) - HALF
            r = tl.load(Rq + kk[:, None] * K + kk[None, :])             # int32 [i, k]
            z = (tl.sum(r[None, :, :] * s[:, None, :], axis=2) + 512) >> 10
            tl.store(sz + off, z, mask=m[:, None])

        @triton.jit(do_not_specialize=["N", "V", "off", "Tl", "mult", "cm", "STRIDE"],
                    do_not_specialize_on_alignment=["sym", "ids", "pi", "pj", "S2", "C2"])
        def l_s2(sym, ids, pi, pj, S2, C2, N, V, off, Tl, mult, cm, STRIDE, K: tl.constexpr, NP: tl.constexpr,
                 HALF: tl.constexpr, BT: tl.constexpr, PT: tl.constexpr, CENT: tl.constexpr):
            # S2[v, pair] += s_i s_j * mult (int64 atomics: order-free); C2[v] += cm per sampled token. Fixed basis:
            # s = sym - HALF, mult = 2^8 STRIDE, cm = 2^16 STRIDE; frame basis (CENT): s = the int32 s_z (Q4),
            # mult = STRIDE, cm = 2^16 STRIDE. With STRIDE > 1 only rows off, off + STRIDE, ... (Tl tokens each)
            j = tl.program_id(0) * BT + tl.arange(0, BT)
            m = j < N
            t = ((j // Tl) * STRIDE + off) * Tl + j % Tl
            pp = tl.program_id(1) * PT + tl.arange(0, PT)
            pm = pp < NP
            v = tl.minimum(tl.maximum(tl.load(ids + t, mask=m, other=0), 0), V - 1).to(tl.int64)
            a = tl.load(pi + pp, mask=pm, other=0)
            b = tl.load(pj + pp, mask=pm, other=0)
            m2 = m[:, None] & pm[None, :]
            if CENT:
                si = tl.load(sym + t.to(tl.int64)[:, None] * K + a[None, :], mask=m2, other=0).to(tl.int64)
                sj = tl.load(sym + t.to(tl.int64)[:, None] * K + b[None, :], mask=m2, other=0).to(tl.int64)
            else:
                si = tl.load(sym + t.to(tl.int64)[:, None] * K + a[None, :], mask=m2, other=HALF).to(tl.int64) - HALF
                sj = tl.load(sym + t.to(tl.int64)[:, None] * K + b[None, :], mask=m2, other=HALF).to(tl.int64) - HALF
            tl.atomic_add(S2 + v[:, None] * NP + pp[None, :], si * sj * mult, mask=m2, sem="relaxed")
            if tl.program_id(1) == 0:
                tl.atomic_add(C2 + v, tl.full([BT], 0, tl.int64) + cm, mask=m, sem="relaxed")

        @triton.jit
        def _l_substitute(X, lcol, ii, k):
            xk = tl.sum(tl.where(ii[:, None] == k, X, 0), axis=0)
            X = X - ((lcol[:, None] * xk[None, :]) >> 16)
            return tl.minimum(tl.maximum(X, -17179869184), 17179869184)

        @triton.jit
        def _l_ldl(A, RIDGE, FLOOR, K: tl.constexpr, NCLS: tl.constexpr, INTERLEAVE: tl.constexpr = False):
            # the bounded integer LDL of a Q16 matrix A (int64 [K, K]): (W int16 Q12 strictly lower, classes); see the
            # section comment for the bound. '//' is Triton's truncating signed division, '>>' arithmetic.
            ii = tl.arange(0, K)
            eye = ii[:, None] == ii[None, :]
            TM = 68719476736            # 2^36
            A = tl.minimum(tl.maximum(A + tl.where(eye, RIDGE, 0).to(tl.int64), -TM), TM)
            X = tl.where(eye, 65536, 0).to(tl.int64)
            L = tl.zeros([K, K], dtype=tl.int64)
            dv = tl.zeros([K], dtype=tl.int64)
            # Keep the frame loop compact and reuse its multiplier immediately in the solve.
            for j in (tl.range if INTERLEAVE else tl.static_range)(K):
                col = tl.sum(tl.where(ii[None, :] == j, A, 0), axis=1)                     # A[:, j]
                ajj = tl.sum(tl.where(ii == j, col, 0), axis=0)
                d = tl.maximum(ajj, FLOOR)
                if INTERLEAVE:
                    # One reciprocal per pivot. Capping |col| at 256*d implements the multiplier clamp.
                    # mag <= 256*d bounds the reciprocal product by 2^60. Since mag <= 2^36, flooring 2^52/d
                    # changes the scaled quotient by < 1. Test the next integer before restoring the sign.
                    mag = tl.minimum(tl.abs(col), d << 8)
                    q = (mag * ((1 << 52) // d)) >> 36
                    q += ((q + 1) * d <= (mag << 16)).to(tl.int64)
                    lj = tl.where(ii > j, tl.where(col < 0, -q, q), 0).to(tl.int32)
                    X = _l_substitute(X, lj, ii, j)
                else:
                    lj = tl.where(ii > j, tl.minimum(tl.maximum((col * 65536) // d, -16777216), 16777216), 0)
                    L = tl.where(ii[None, :] == j, lj[:, None], L)
                dv = tl.where(ii == j, d, dv)
                trail = (ii[:, None] > j) & (ii[None, :] > j)
                A = A - tl.where(trail, (col[:, None] * lj[None, :]) >> 16, 0)
                A = tl.minimum(tl.maximum(A, -TM), TM)
            if not INTERLEAVE:
                for k in tl.static_range(K):
                    lcol = tl.where(ii > k, tl.sum(tl.where(ii[None, :] == k, L, 0), axis=1), 0)
                    X = _l_substitute(X, lcol, ii, k)
            wq = tl.where(ii[:, None] > ii[None, :], tl.minimum(tl.maximum((8 - X) >> 4, -32767), 32767), 0)
            c = tl.zeros([K], dtype=tl.int32)
            for cc in tl.static_range(NCLS - 1):
                c += (dv >= (262144 << cc)).to(tl.int32)
            return wq.to(tl.int16), c.to(tl.uint8)

        @triton.jit(do_not_specialize=["PS", "RIDGE", "FLOOR"],
                    do_not_specialize_on_alignment=["S2", "C2", "Mp", "PIX", "Wq", "clso"])
        def l_refresh(S2, C2, Mp, PIX, Wq, clso, PS, RIDGE, FLOOR, K: tl.constexpr, NP: tl.constexpr,
                      NCLS: tl.constexpr):
            # fixed basis, one id per program, integer only: n = C2[v] >> 16, A = (S2[v] + PS Mp) 2^8 // (n + PS)
            # (Q16, the per-id second moment shrunk to the pooled one; numerator < 1.4e18), then _l_ldl
            v = tl.program_id(0).to(tl.int64)
            ii = tl.arange(0, K)
            pix = tl.load(PIX + ii[:, None] * K + ii[None, :]).to(tl.int64)
            s2 = tl.load(S2 + v * NP + pix)
            n = tl.load(C2 + v) >> 16
            A = ((s2 + PS * tl.load(Mp + pix)) * 256) // (n + PS)
            wq, c = _l_ldl(A, RIDGE, FLOOR, K, NCLS)
            tl.store(Wq + v * (K * K) + ii[:, None] * K + ii[None, :], wq)
            tl.store(clso + v * K + ii, c)

        @triton.jit(do_not_specialize=["PS", "NMIN"], do_not_specialize_on_alignment=["S2", "C2", "Mp", "A", "own"])
        def l_pub(S2, C2, Mp, A, own, PS, NMIN, NP: tl.constexpr, PB: tl.constexpr):
            # frame basis, publish: A[v] = clamp(trunc((S2[v] + PS Mp) / (n + PS)), +-(2^31 - 1)) int32 Q8;
            # own[v] = n >= NMIN (n = C2[v] >> 16)
            v = tl.program_id(0).to(tl.int64)
            pp = tl.arange(0, PB)
            pm = pp < NP
            n = tl.load(C2 + v) >> 16
            x = (tl.load(S2 + v * NP + pp, mask=pm, other=0) + PS * tl.load(Mp + pp, mask=pm, other=0)) // (n + PS)
            x = tl.minimum(tl.maximum(x, -2147483647), 2147483647)
            tl.store(A + v * NP + pp, x.to(tl.int32), mask=pm)
            tl.store(own + v, (n >= NMIN).to(tl.uint8))

        @triton.jit
        def _l_q14_dot(x, rlo, rhi):
            # x = digit + 256 * ((x + 128) >> 8), digit the signed low byte.
            # |A| <= 2^31 and |B| < 2^34 by the column-L1 bound above, so five digits suffice for either.
            # Rq = rlo + 256*rhi, |Rq| <= 16384. Each digit @ Rq fits int32 (32*128*16384 <= 2^26);
            # even its shift by 32 and the sum of all five shifted terms fit int64.
            x = x.to(tl.int64)
            acc = tl.full(x.shape, 0, tl.int64)
            for j in tl.static_range(5):
                digit = x.to(tl.int8)
                lo = tl.dot(digit, rlo, out_dtype=tl.int32)
                hi = tl.dot(digit, rhi, out_dtype=tl.int32)
                acc += (lo + (hi << 8)).to(tl.int64) << (8 * j)
                x = (x + 128) >> 8
            return (acc + 8192) >> 14

        @triton.jit
        def _l_rotate(a, r, ii):
            rq = r.to(tl.int32)
            rlo, rhi = rq.to(tl.int8), ((rq + 128) >> 8).to(tl.int8)
            b = _l_q14_dot(a, rlo, rhi)
            c = tl.trans(_l_q14_dot(tl.trans(b), rlo, rhi))
            c = tl.where(ii[:, None] >= ii[None, :], c, tl.trans(c))
            return c

        @triton.jit(do_not_specialize=["RIDGE", "FLOOR", "V"],
                    do_not_specialize_on_alignment=["A", "Mp", "own", "act", "Rq", "PIX", "Wq", "clso"])
        def l_derive(A, Mp, own, act, Rq, PIX, Wq, clso, RIDGE, FLOOR, V, K: tl.constexpr, NP: tl.constexpr,
                     NCLS: tl.constexpr):
            # frame basis, per frame: program v < V: an id of this frame with its own statistics; program V: the
            # pooled matrix (slot V). C = (R_q^T ((A R_q + 2^13) >> 14) + 2^13) >> 14 (halves round up) by integer
            # dots, exact for |R_q| < 32640 (the two-byte split of _l_rotate; an orthonormal basis has |R_q| <= 16384;
            # both ends run this kernel on the same header, so they agree for any header), symmetrised from its lower
            # triangle, Q8 -> Q16, then _l_ldl.
            v = tl.program_id(0).to(tl.int64)
            if v < V:
                go = (tl.load(act + v) != 0) & (tl.load(own + v) != 0)
            else:
                go = v == V
            if go:
                ii = tl.arange(0, K)
                pix = tl.load(PIX + ii[:, None] * K + ii[None, :]).to(tl.int64)
                if v < V:
                    a = tl.load(A + v * NP + pix).to(tl.int64)
                else:
                    a = tl.load(Mp + pix).to(tl.int64)
                r = tl.load(Rq + ii[:, None] * K + ii[None, :])                         # fp64 integers
                ci = _l_rotate(a, r, ii) * 256
                # X only needs the current multiplier column, and never feeds back into the LDL.
                wq, cl = _l_ldl(ci, RIDGE, FLOOR, K, NCLS, INTERLEAVE=True)
                tl.store(Wq + v * (K * K) + ii[:, None] * K + ii[None, :], wq)
                tl.store(clso + v * K + ii, cl)

        @triton.jit(do_not_specialize=["n", "a"], do_not_specialize_on_alignment=["X"])
        def l_decay(X, n, a, BLOCK: tl.constexpr):
            # X <- X - floor(X a / 2^16) in place, exact (the table's split); a is data, not a specialisation
            i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
            msk = i < n
            t = tl.load(X + i, mask=msk, other=0)
            tl.store(X + i, t - ((t >> 16) * a + (((t & 0xFFFF) * a) >> 16)), mask=msk)

        @triton.jit(do_not_specialize=["n", "off"], do_not_specialize_on_alignment=["x", "part"])
        def l_fp(x, part, n, off, BLOCK: tl.constexpr, ZERO: tl.constexpr):
            # comp-tables' fingerprint (t1_fp, final formula): per block sum of fmix(fmix(x_i G) ^ fmix((off + i + 1) H))
            # mod 2^64, the value sign-extended to int64 first; off = the entry's position in the concatenation;
            # ZERO: n zero values (an empty array's fingerprint without allocating it)
            i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            msk = i < n
            if ZERO:
                a = tl.zeros([BLOCK], dtype=tl.uint64)
            else:
                a = tl.load(x + i, mask=msk, other=0).to(tl.int64).to(tl.uint64, bitcast=True)
            a = a * 0x9E3779B97F4A7C15
            a = a ^ (a >> 30)
            a = a * 0xBF58476D1CE4E5B9
            a = a ^ (a >> 27)
            a = a * 0x94D049BB133111EB
            a = a ^ (a >> 31)
            b = (i + off + 1).to(tl.uint64, bitcast=True) * 0xD1B54A32D192ED03
            b = b ^ (b >> 30)
            b = b * 0xBF58476D1CE4E5B9
            b = b ^ (b >> 27)
            b = b * 0x94D049BB133111EB
            b = b ^ (b >> 31)
            y = a ^ b
            y = y ^ (y >> 30)
            y = y * 0xBF58476D1CE4E5B9
            y = y ^ (y >> 27)
            y = y * 0x94D049BB133111EB
            y = y ^ (y >> 31)
            y = tl.where(msk, y, tl.zeros_like(y))
            tl.store(part + tl.program_id(0), tl.sum(y, 0).to(tl.int64, bitcast=True))

        K = CODEC["K"]
        iu = torch.triu_indices(K, K)
        pix = torch.zeros(K, K, dtype=torch.int32)
        pix[iu[0], iu[1]] = torch.arange(iu.shape[1], dtype=torch.int32)
        pix[iu[1], iu[0]] = torch.arange(iu.shape[1], dtype=torch.int32)
        _R1_KERNELS[key] = dict(fwd=_TabLaunch(l_fwd), ctx=_TabLaunch(l_ctx), inv=_TabLaunch(l_inv),
                                rotq=_TabLaunch(l_rotq), s2=_TabLaunch(l_s2), fp=_TabLaunch(l_fp),
                                decay=_TabLaunch(l_decay), refresh=_TabLaunch(l_refresh), pub=_TabLaunch(l_pub),
                                derive=_TabLaunch(l_derive), rotate=_l_rotate, pix=pix.contiguous().to(dev),
                                pi=iu[0].to(torch.int32).to(dev), pj=iu[1].to(torch.int32).to(dev))
    return _R1_KERNELS[key]


def _lift_fp_parts(xs: list, dev) -> Tensor:
    """int64 [1]: comp-tables' fingerprint formula over the concatenation of xs (tensors, entries widened to int64;
    an int = that many zeros, not allocated)."""
    Kl = _lift_kernels(dev)
    nb = [-(-(x if isinstance(x, int) else x.numel()) // 4096) for x in xs]
    part = torch.empty(sum(nb), dtype=torch.int64, device=dev)
    o, po = 0, 0
    for x, b in zip(xs, nb):
        n = x if isinstance(x, int) else x.numel()
        Kl["fp"][(b,)](part if isinstance(x, int) else x, part[po:], n, o, BLOCK=4096, ZERO=isinstance(x, int),
                       num_warps=8)
        o += n
        po += b
    out = torch.empty(1, dtype=torch.int64, device=dev)
    _tab_kernels(dev)["fpsum"][(1,)](part, out, part.numel(), BLOCK=1024, num_warps=4)
    return out


def _lift_fp(ls: dict) -> Tensor:
    """int64 [1]: the state's fingerprint: S2 | W | cls | C2 | (m, decay accumulator, lag) for the fixed basis (its
    current W / classes are state), S2 | C2 | (m, accumulator, lag) for the frame basis (W / classes are derived per
    frame from the published version, itself a function of S2 at the publish). Cached until the state changes."""
    if ls["fp"] is None:
        dev = ls["S2"].device
        lagc = -1 if ls["lag"] is None else int(ls["lag"])
        ctr = torch.tensor([ls["m"], ls["acc_a"], lagc], dtype=torch.int64).to(dev)
        if ls["kind"] == "k":
            xs = [ls["S2"].view(-1), ls["C2"].view(-1), ctr]
        else:
            ver = ls["cur"]
            W, c = (ver["W"], ver["cls"]) if not ver.get("empty") else _lift_zero_wc(dev)[:2]
            xs = [ls["S2"].view(-1), W.view(-1), c.view(-1), ls["C2"].view(-1), ctr]
        fp = _lift_fp_parts(xs, dev)
        if ls.get("fresh"):     # (armed first-use guard: nothing is cached before a training frame commits)
            return fp
        ls["fp"] = fp
    return ls["fp"]


def _lift_encode(sym: Tensor, idf: Tensor, u: Tensor, lv: dict, half: int):
    """Sender: (sym' uint8 [fr, T, K], context carrier u' fp32) of a table frame's residual symbols."""
    fr, T, K = sym.shape
    N = fr * T
    Kl = _lift_kernels(sym.device)
    sym2 = torch.empty_like(sym)
    uc = torch.empty(fr, T, K, dtype=torch.float32, device=sym.device)
    own = lv["own"]
    Kl["fwd"][(-(-N // 16),)](sym.contiguous(), idf, lv["W"], lv["cls"], own if own is not None else idf,
                              u.float().contiguous(), sym2, uc, N, CODEC_VOCAB, K=K, HALF=half, NB=_LIFT_NB,
                              NBT=_LIFT_CFG[2], BT=16, SLOT=own is not None, num_warps=4)
    return sym2, uc


def _lift_ctx_u(idf: Tensor, u: Tensor, lv: dict) -> Tensor:
    """Receiver: the context carrier u' [N, K] of a lifted frame from its ids and dither (before the rANS decode)."""
    uf = u.float().reshape(-1, CODEC["K"]).contiguous()
    N, K = uf.shape
    uc = torch.empty_like(uf)
    own = lv["own"]
    _lift_kernels(uf.device)["ctx"][(-(-N // 64),)](idf, lv["cls"], own if own is not None else idf, uf, uc, N,
                                                     CODEC_VOCAB, K=K, NB=_LIFT_NB, NBT=_LIFT_CFG[2], BT=64,
                                                     SLOT=own is not None, num_warps=4)
    return uc


def _lift_inverse(sym2: Tensor, idf: Tensor, lv: dict, half: int) -> Tensor:
    shape = sym2.shape
    y = sym2.to(torch.uint8).reshape(-1, shape[-1]).contiguous()
    N, K = y.shape
    out = torch.empty_like(y)
    own = lv["own"]
    _lift_kernels(y.device)["inv"][(-(-N // 16),)](y, idf, lv["W"], own if own is not None else idf, out, N,
                                                   CODEC_VOCAB, K=K, HALF=half, BT=16, SLOT=own is not None,
                                                   num_warps=4)
    return out.view(shape)


def _liftk_rq(Rc: Tensor) -> Tensor:
    """R_q = rint(2^14 R) of the header's fp32 R, as fp64 integers [K, K] (contiguous): the product by 2^14 is exact
    in fp32, then one rounding; no other arithmetic on R before it (both ends form the same matrix)."""
    return torch.round(Rc.contiguous() * 16384.0).double().contiguous()


def _liftk_derive(ls: dict, ver: dict, Rc, idf: Tensor) -> dict:
    """Frame basis: W / classes in this frame's basis for the ids of this frame with their own statistics (into the
    state's scratch, slot v) and for the pooled matrix (slot V); the empty version: slot V zero and every id on it."""
    dev, V = ls["S2"].device, CODEC_VOCAB
    if ver.get("empty"):
        ls["W"][V].zero_()
        ls["cls"][V].zero_()
        return dict(W=ls["W"], cls=ls["cls"], own=ls["act"].zero_())
    Kl = _lift_kernels(dev)
    act = ls["act"]
    flat = idf.reshape(-1).long().clamp(0, V - 1)
    own = ver["own"]
    fmin = int(CODEC["FWD_LIFT_FMIN"])
    if fmin > 1:        # own weights only for ids with >= FMIN tokens in this frame (integer counts of the frame's
        own = ls.get("ownf")    # ids: the same mask on both ends); every other id codes on the pooled slot V
        if own is None:
            own = ls["ownf"] = torch.empty(V, dtype=torch.uint8, device=dev)
        own.copy_((torch.bincount(flat, minlength=V)[:V] >= fmin) & (ver["own"] != 0))
        act.copy_(own)
    else:
        act.zero_()
        act.index_fill_(0, flat, 1)
    Rq = _liftk_rq(Rc if Rc is not None else torch.eye(CODEC["K"], device=dev))
    Kl["derive"][(V + 1,)](ver["A"], ver["Mp"], own, act, Rq, Kl["pix"], ls["W"], ls["cls"], _LIFT_RIDGE,
                           _LIFT_RIDGE // 2, V, K=CODEC["K"], NP=_LIFT_NP, NCLS=_LIFT_NCLS, num_warps=2)
    return dict(W=ls["W"], cls=ls["cls"], own=own)


def _lift_update(ls: dict, T: Tensor, sym: Tensor, idf: Tensor, a: int, half: int, n_next: int = None,
                 Rc=None) -> None:
    """One lifted frame's state update (both ends, after the table's own update): decay S2 by the frame's a, add the
    frame's pre-lifting symbols' products (frame basis: rotated back to the projection basis, Q4); every
    CODEC_FWD_LIFT_REFRESH-th frame a new version (from the next frame on: n_next)."""
    dev = sym.device
    Kl = _lift_kernels(dev)
    E = CODEC["FWD_LIFT_DECAY_EVERY"]   # the decay of E frames at once: a_eff = min(65535, sum of their a)
    ls["acc_a"] = ls.get("acc_a", 0) + a
    if (ls["m"] + 1) % E == 0 and ls["acc_a"]:
        a_eff = min(65535, ls["acc_a"] // CODEC["FWD_LIFT_HMULT"])   # (S2's horizon is HMULT x the table's)
        if a_eff:           # S2 and its own count decay together
            for X in (ls["S2"], ls["C2"]):
                Kl["decay"][(-(-X.numel() // 4096),)](X, X.numel(), a_eff, BLOCK=4096, num_warps=8)
        ls["acc_a"] = 0
    Tl = sym.shape[-2]                  # the frame's real row length (rows of the quarter rule)
    y = sym.to(torch.uint8).reshape(-1, CODEC["K"]).contiguous()
    N, K = y.shape
    stride = 4 if CODEC["FWD_LIFT_S2ROWS"] == "quarter" else 1      # rows r = m mod 4 (both ends know m)
    off = ls["m"] % stride
    rows = N // Tl
    ns = max(0, -(-(rows - off) // stride)) * Tl
    if ls["kind"] == "k":
        if Rc is None:
            Rc = torch.eye(K, device=dev)  # without a KLT header the frame uses the projection basis
        src = torch.empty(N, K, dtype=torch.int32, device=dev)
        Kl["rotq"][(-(-N // 16),)](y, _liftk_rq(Rc).to(torch.int32), src, N, K=K, HALF=half, BT=16, num_warps=4)
        mult, cent = stride, True
    else:
        src, mult, cent = y, 256 * stride, False
    if ns:
        Kl["s2"][(-(-ns // 32), -(-_LIFT_NP // 64))](src, idf, Kl["pi"], Kl["pj"], ls["S2"], ls["C2"], ns,
                                                      CODEC_VOCAB, off, Tl, mult, 65536 * stride, stride, K=K,
                                                      NP=_LIFT_NP, HALF=half, BT=32, PT=64, CENT=cent, num_warps=4)
    ls["m"] += 1
    ls["fp"] = None
    if ls["m"] % CODEC["FWD_LIFT_REFRESH"] == 0:      # (refresh key: m, the lifted frames since the last reset)
        _lift_refresh(ls, n_next)


def _lift_pooled(ls: dict) -> Tensor:
    tot = ls["S2"].sum(0)                                       # int64, exact, order-free
    nt = ls["C2"].sum() >> 16                                   # samples in S2 (its own population)
    return torch.where(nt > 0, torch.div(tot, nt.clamp_min(1), rounding_mode="trunc"), torch.zeros_like(tot)).contiguous()


def _lift_refresh(ls: dict, n_next: int = None) -> None:
    """A new version from the integer state, current from table-frame count n_next on; the version before it becomes
    the previous one (validation tags). Fixed basis: W / cls for every id (pooled moments, then one fused Triton
    program per id: shrink, bounded LDL, Q12 weights, classes). Frame basis: the published A / own / Mp (_lift_kernels
    l_pub); W / cls follow per frame."""
    dev, K, V = ls["S2"].device, CODEC["K"], CODEC_VOCAB
    Kl = _lift_kernels(dev)
    Mp = _lift_pooled(ls)
    old = ls["prev"]            # (its buffers are reused for the new version: two versions in memory)
    if ls["kind"] == "k":
        if old is not None and not old.get("empty"):
            A, own = old["A"], old["own"]
        else:
            A = torch.empty(V, _LIFT_NP, dtype=torch.int32, device=dev)
            own = torch.empty(V, dtype=torch.uint8, device=dev)
        Kl["pub"][(V,)](ls["S2"], ls["C2"], Mp, A, own, int(CODEC["FWD_LIFT_PS"]), int(CODEC["FWD_LIFT_NMIN"]),
                        NP=_LIFT_NP, PB=1024, num_warps=4)
        ver = dict(A=A, own=own, Mp=Mp.clamp(-_LIFT_I32, _LIFT_I32).to(torch.int32).contiguous())
    else:
        if old is not None and not old.get("empty"):
            W, c = old["W"], old["cls"]
        else:
            W = torch.empty(V, K, K, dtype=torch.int16, device=dev)
            c = torch.empty(V, K, dtype=torch.uint8, device=dev)
        Kl["refresh"][(V,)](ls["S2"], ls["C2"], Mp, Kl["pix"], W, c, int(CODEC["FWD_LIFT_PS"]), _LIFT_RIDGE,
                            _LIFT_RIDGE // 2, K=K, NP=_LIFT_NP, NCLS=_LIFT_NCLS, num_warps=1)
        ver = dict(W=W, cls=c)
    ver.update(n_from=None if n_next is None else int(n_next), fp=None)
    ls["prev"], ls["cur"] = ls["cur"], ver
    ls["fp"] = None
    ls["post_refresh"] = True           # the next lifted frame carries / expects the new state's fingerprint
    _LIFT_STATS["refresh"] += 1


def _lift_frame_now(backward: bool, r1_seed) -> bool:
    """This pack codes a FIXED-basis lifted table frame (R = I; the same conditions as a training table frame or a
    frozen validation frame in _encode_frame), or the tests' R = I reference of a table frame
    (CODEC_FWD_LIFT_TEST_RI). The frame-basis modes keep the frame KLT: never here."""
    if backward or r1_seed is not None or not _tab_mode() or _tab_mode() in ("r1u",) + _LIFT_FRAME:
        return False
    if not (_lift_mode() or CODEC["FWD_LIFT_TEST_RI"]):
        return False
    if not (_r1_on(backward) and _huff(backward) and not _REPLAY.get() and not _CODEC_REPLAY.get()):
        return False
    return _TAB_SCOPE.get() is not None or (CODEC["FWD_TABLE_VAL"] == "frozen" and _TAB_VAL.get())


def _lift_commit(ls: dict, side: str, hist: bool, lcheck: bool, lag: bool, n_next: int, sym: Tensor, idf: Tensor, a: int,
                 half: int, Rc) -> None:
    """Both ends, a lifted training frame is final (sender) / decoded (receiver), after the table's own update and
    (a reset mark) the tables' commit of the reset, which emptied this state through the registry: the history entry,
    the post-refresh flag, a lag change (the reset and the version switch), then the frame's update. n_next: the
    table's count after this frame."""
    if hist:
        # At a lag change the wire authenticates the empty coding view; the state a peer
        # still holds at n_next - 1 is the committed pre-switch state.
        _lift_hist(ls, side, n_next - 1, _lift_fp(ls))
    ls["fresh"] = False         # (the first-use guard: disarmed only here, by a committed training frame)
    if lcheck:
        ls["post_refresh"] = False
    _lift_kind(ls, lag, n_next)
    _lift_update(ls, None, sym, idf, a, half, n_next, Rc)
    _LIFT_STATS[side] += 1


def _install_lift_test_divergence(spec):
    """Install receiver-only canary instrumentation on the selected process, outside scratch and validation."""
    global _lift_commit, _lift_coding_view
    try:
        kind, rank, n = spec.split(":")
        rank, n = int(rank), int(n)
        if kind not in ("s2", "cls") or rank < 1 or n < 1:
            raise ValueError
    except ValueError:
        raise ValueError("CODEC_FWD_LIFT_TEST_DIVERGE expects s2|cls:<receiver rank>:<positive frame count>") from None
    if rank != int(os.environ.get("RANK", "0")):
        return
    commit, coding_view = _lift_commit, _lift_coding_view

    def commit_and_diverge(ls, side, hist, lcheck, lag, n_next, sym, idf, a, half, Rc):
        commit(ls, side, hist, lcheck, lag, n_next, sym, idf, a, half, Rc)
        if side == "rx" and _lift_soft_resync() and _TAB_STATS["rx"] == n:
            token = int(torch.bincount(idf.reshape(-1).long()).argmax())
            if kind == "s2":
                ls["S2"][token, 0] += 1
                ls["fp"] = None
            else:
                # Frame-basis classes are derived anew for each frame. Tag this published version
                # so its coding view uses a different class for the selected token.
                ls["cur"]["diverge_class_id"] = token

    def divergent_view(ls, ver, Rc, idf):
        lv = coding_view(ls, ver, Rc, idf)
        token = ver.get("diverge_class_id")
        if token is not None:
            slot = token if bool(lv["own"][token]) else CODEC_VOCAB
            if slot != token:
                lv["W"][token].copy_(lv["W"][slot])
            lv["cls"][token] = lv["cls"][slot] ^ (_LIFT_NCLS - 1)
            lv["own"] = lv["own"].clone()
            lv["own"][token] = 1
        return lv

    _lift_commit = commit_and_diverge
    if kind == "cls":
        _lift_coding_view = divergent_view


if os.environ.get("CODEC_FWD_LIFT_TEST_DIVERGE"):
    _install_lift_test_divergence(os.environ["CODEC_FWD_LIFT_TEST_DIVERGE"])


def _lift_fail(msg: str, n: int, reset: bool) -> None:
    """Count a lifting disagreement and apply the table receiver's policy."""
    _LIFT_STATS["fail_lfp"] += 1
    _tab_fail("fp", f"lifting: {msg}", n, reset)


def _lift_code_hash(q: Tensor) -> Tensor:
    """CODEC_FWD_LIFT_CHECK: int64 [1], comp-tables' fingerprint formula over a frame's codes."""
    return _lift_fp_parts([q.reshape(-1)], q.device)


def _lift_check_decode(r1st: dict, codes_q: Tensor, zh_out: Tensor, dz, step: Tensor, R: Tensor, bits: int) -> None:
    """CODEC_FWD_LIFT_CHECK (receiver, a checked frame-basis lifted frame): the restored codes must hash to the
    sender's codes, and the decode must equal today's mode-0 dequantisation of those codes bit for bit (the knob-off
    decode of the same frame: q -> (q - half + 1/2 - u) D, rotated back, bf16). One host read; raises on a mismatch."""
    K = CODEC["K"]
    fr, T = codes_q.shape[0], codes_q.shape[1]
    qh0 = codes_q.float() - 2 ** (bits - 1) + 0.5
    if dz is not None:
        qh0 = qh0 - dz
    z0 = qh0 * step
    if R is not None:
        z0 = (z0.reshape(-1, K).double() @ R.double().T).float().view(fr, T, K)
    bits_equal = (z0.to(torch.bfloat16).view(torch.int16) == zh_out.view(torch.int16)).all()
    same, hq = torch.cat((bits_equal.view(1).long(), _lift_code_hash(codes_q))).tolist()
    if hq != r1st["chk"] or not same:
        msg = (f"CODEC_FWD_LIFT_CHECK rank {_CODEC_STAGE[0]}: table frame {r1st['n']}: codes hash {hq} vs the "
               f"sender's {r1st['chk']}, decode == mode-0 dequantisation: {same}")
        print(msg, flush=True)
        raise RuntimeError(msg)
    _LIFT_STATS["chk"] += 1
    phase_key = ("checked", MBSW_STATE.get("phase", 0) if "MBSW_STATE" in globals() else 0)
    _LIFT_STATS[phase_key] = _LIFT_STATS.get(phase_key, 0) + 1


def _lift_count_forward(rank, stages):
    # _fwd executes once per physical training forward, including the one prepared before a cut.
    # A held send may leave at a later tick. The codec commits it when packed.
    phase = MBSW_STATE.get("phase", 0)
    counts = _LIFT_FRAME_COUNTS.setdefault(phase, [0, 0])
    counts[0] += int(rank + 1 < stages)
    counts[1] += int(rank > 0)


def codec_lift_report() -> str:
    s = _LIFT_STATS
    if not s["tx"] and not s["rx"] and not s["dropped"]:
        return ""
    return (f"CODEC_FWD_PRED lifting rank {_CODEC_STAGE[0]}: {s['tx']} lifted frames sent, {s['rx']} decoded, "
            f"{s['refresh']} refreshes, {s['resets']} resets, {s['checks']} fingerprint checks, "
            f"{s.get('val_checks', 0)} validation checks, {s.get('chk', 0)} decode checks (CODEC_FWD_LIFT_CHECK), "
            f"failures {s['fail_lfp']}, dropped {s['dropped']}, resync resets tx {_TAB_STATS['resets_tx']} "
            f"rx {_TAB_STATS['resets_rx']}")


def _r1_frame_encode(q: Tensor, y: Tensor, u: Tensor, ids, bits: int, g: int):
    """Sender entry point (format and arithmetic at the top of this section): fused on CUDA, else the reference."""
    if _r1_fused_ok(q.device, q.shape[-1]):
        return _r1_frame_encode_fused(q, y, u, ids, bits, g)
    return _r1_frame_encode_ref(q, y, u, ids, bits, g)

def _r1_parse(by: Tensor, o: int, fr: int, T: int, K: int, bits: int, g: int, ids, end: int = None):
    """Receiver entry point: fused on CUDA, else the reference."""
    end = by.numel() if end is None else end
    if _r1_fused_ok(by.device, K):
        return _r1_parse_fused(by, o, fr, T, K, bits, g, ids, end)
    return _r1_parse_ref(by, o, fr, T, K, bits, g, ids, end)

def _r1_triton_ok(sym: Tensor, taps: int) -> bool:
    K = sym.shape[-1]
    return sym.is_cuda and taps in (1, 2) and K & (K - 1) == 0 and 2 <= K <= 64 and (
        sym.device.index is None or sym.device.index == torch.cuda.current_device())

def _r1_restore(sym: Tensor, u: Tensor, st: dict, bits: int) -> Tensor:
    """Receiver: residual symbols sym [fr, T, K] (integer dtype) + the frame's dither + the parsed R1 state -> the
    container codes q uint8 [fr, T, K]."""
    fr, T, K = sym.shape
    half, mask = 2 ** (bits - 1), 2 ** bits - 1
    k = st["k"] if st["k"] is not None else torch.zeros(fr, T, K, dtype=torch.int32, device=sym.device)
    A = st["A"]
    if A.shape[0] == 0:         # id means only: no sequential dependency
        qt = k + (_r1_ud(u) >> 15)
        q = (((sym.to(torch.int32) + qt) & mask) - half + half).to(torch.uint8)
    elif _r1_triton_ok(sym, A.shape[0]):
        q = _r1_scan(sym, u, k, A, bits)
    else:
        q = _r1_scan_ref(sym, u, k, A, bits)
    _R1_STATS["decoded"] += 1
    if CODEC["FWD_PRED_CHECK"] and st["qsum"] is None:     # the receiver's own setting decides, not the frame's flag
        raise RuntimeError("CODEC_FWD_PRED_CHECK is on at the receiver but this R1 frame carries no q checksum")
    if st["qsum"] is not None:  # the sender's fingerprint of q
        _R1_STATS["checked"] += 1
        got = int(_r1_sum(q).item())
        if got != st["qsum"]:
            _R1_STATS["mismatch"] += 1
            msg = (f"CODEC_FWD_PRED_CHECK MISMATCH rank {_CODEC_STAGE[0]}: decoded q fingerprint {got} != sender's "
                   f"{st['qsum']} (frame {_R1_STATS['decoded']})")
            print(msg, flush=True)
            raise RuntimeError(msg + ": refusing to hand wrong activations to training")
    return q

def _r1_selftest(dev) -> int:
    """The Triton scan against _r1_scan_ref on extreme inputs (A at its clamps, codes and means at the container
    ends, dither at -1/2 and around 0, a row count that is not a multiple of the rows per program): number of cases;
    raises on any difference (the reference is ~1000x slower, so a broken kernel stops the run)."""
    gen = torch.Generator().manual_seed(4242)
    n = 0
    for bits, taps, fr, T, R, nw in ((8, 2, 5, 300, _R1_ROWS, _R1_WARPS), (8, 1, 3, 257, _R1_ROWS, _R1_WARPS),
                                     (6, 2, 3, 64, _R1_ROWS, _R1_WARPS), (8, 2, 7, 100, 2, 2), (8, 2, 9, 50, 4, 4)):
        K = CODEC["K"] if CODEC["K"] & (CODEC["K"] - 1) == 0 and CODEC["K"] <= 64 // taps else 32 // taps
        half = 2 ** (bits - 1)
        sym = torch.randint(0, 2 * half, (fr, T, K), generator=gen)
        u = torch.rand(fr, T, K, generator=gen) - 0.5
        u.view(-1)[::7] = -0.5
        u.view(-1)[1::11] = 0.0
        u.view(-1)[2::13] = -2.0 ** -30
        k = torch.randint(-half, half, (fr, T, K), generator=gen)
        k.view(-1)[::5] = -half
        k.view(-1)[1::5] = half - 1
        A = torch.randint(-2048, 2048, (taps, K, K), generator=gen)
        A.view(-1)[::3] = -2048
        A.view(-1)[1::3] = 2047
        args = [x.to(dev) for x in (sym, u, k, A)]
        ref = _r1_scan_ref(*args, bits)
        got = _r1_scan(*args, bits, rows=R, warps=nw)
        if not torch.equal(ref, got):
            raise RuntimeError(f"CODEC_FWD_PRED=r1: the Triton scan differs from the reference (bits {bits}, taps {taps},"
                               f" rows/program {R}): {(ref != got).sum().item()} codes")
        n += 1
    return n

def codec_r1_prewarm(device, rows=None) -> None:
    """CODEC_FWD_PRED=r1, before the clock starts: the Triton self-tests (fixed shapes), then a sender + receiver pass
    per message size in `rows` (a list; default [CODEC["MSG_ROWS"]]) and per kind of id-mean set the frame can carry
    (_r1_prewarm_frame: Huffman-coded, bit-packed, empty; none when the means are off), on synthetic frames of
    CODEC["FRAME_ROWS"] or that many rows. Every frame-size-dependent piece of R1 is keyed by the frame's size (the
    reused buffers _r1_bufs by its token count, the fingerprint terms by element count) or is a launch argument; the
    kernels do not specialise on the alignment of pointers into a received frame; the remaining compiled variants
    (means present or not, check mode) are the ones these frames take. So a run that switches message size mid-run
    pre-warms all its sizes here and compiles nothing later. One line per rank."""
    if not (CODEC_FWD_PRED_ON and device.type == "cuda"):
        return
    if _tab_mode() in ("r1t", "tab", "r1tl", "tabl", "r1tk", "tabk"):   # feat/comp-tables: the table path's kernels instead
        return codec_table_prewarm(device, rows)
    t0 = time.perf_counter()
    n = _r1_selftest(device) + _r1_selftest_fused(device)
    sizes = sorted({CODEC["FRAME_ROWS"] or int(r) for r in (rows or [CODEC["MSG_ROWS"]]) if int(r) > 0})
    kinds = ("huffman", "plain", "empty") if CODEC["FWD_PRED_MEANS"] else ("none",)
    done = {f"{fr}/{k}": _r1_prewarm_frame(device, fr, k) for fr in sizes for k in kinds}
    print(f"CODEC_FWD_PRED=r1 rank {_CODEC_STAGE[0]}: Triton scan self-test passed ({n} cases); pre-warmed frames "
          f"(rows/means: mode) {done} in {time.perf_counter() - t0:.2f} s; taps {CODEC['FWD_PRED_TAPS']}, id means "
          f"{'on (min count ' + str(CODEC['FWD_PRED_MIN']) + ')' if CODEC['FWD_PRED_MEANS'] else 'off'}, check "
          f"{'ON' if CODEC['FWD_PRED_CHECK'] else 'off'}, implementation {CODEC['FWD_PRED_IMPL']}", flush=True)
    if _tab_mode() == "r1u":            # feat/comp-tables: R1's frames above, the table head and update here
        codec_table_prewarm(device, rows)

def _r1_prewarm_ids(fr: int, kind: str, gen):
    """Token ids [fr, T] whose id set (count >= the min count) is Huffman-coded (a few thousand ids, ~64 tokens
    each), bit-packed (one id everywhere), or empty (every id fewer than min times; None when fr x T tokens cannot
    avoid min repeats of some id among CODEC_VOCAB ids: 147 rows or more at min count 4)."""
    N = fr * CODEC_T
    if kind in ("huffman", "none"):
        return torch.randint(0, max(1, N // 64), (fr, CODEC_T), generator=gen, dtype=torch.int32)
    if kind == "plain":
        return torch.full((fr, CODEC_T), 314, dtype=torch.int32)
    if N > (CODEC["FWD_PRED_MIN"] - 1) * CODEC_VOCAB:
        return None
    return (torch.randperm(N, generator=gen) % CODEC_VOCAB).to(torch.int32).view(fr, CODEC_T)

def _r1_prewarm_frame(dev, fr: int, kind: str = "huffman"):
    """One synthetic forward frame of fr rows (id-dependent means when the means are on, + an AR(2) part; R1 pays and
    takes mode 1) with an id set of the given kind, through the sender, the parse and the restore of this run's
    implementation, at this run's container width and lane size; the decode must equal the knob-off one (raises
    otherwise). The R1 / HUFF_CHECK counters are restored, the dither sequence is not touched (a local seed).
    Returns the frame's mode (None: this kind cannot occur at this size)."""
    T, K = CODEC_T, CODEC["K"]
    bits, g = _leg(False)[0], _huff_g(False)
    half = 2 ** (bits - 1)
    gen = torch.Generator().manual_seed(20261129 + fr)
    ids = _r1_prewarm_ids(fr, kind, gen)
    if ids is None:
        return None
    nid = int(ids.max()) + 1
    tab = torch.randn(nid, K, generator=gen) * (half / 4 if kind in ("huffman", "plain") else 0.0)
    e = torch.randn(fr, T, K, generator=gen)
    z = e.clone()
    for t in range(2, T):
        z[:, t] += 0.9 * z[:, t - 1] - 0.2 * z[:, t - 2]
    y = (tab[ids.long()] + (half / 6) * z).to(dev)
    ids = ids.to(dev)
    u = _dither(20261129 + fr, (fr, T, K), dev)
    q = (torch.floor(y + u) + half).clamp(0, 2 * half - 1).to(torch.uint8)
    saved, checked = dict(_R1_STATS), _HUFF_CHECKED[0]
    try:
        block, sym = _r1_frame_encode(q, y, u, ids, bits, g)
        if block is None:
            return 0
        st, end = _r1_parse(F.pad(block, (0, 8)), 0, fr, T, K, bits, g, ids)
        qh = _r1_restore_qh(sym, u, st, bits)[0]
        ok = end == block.numel() and (st.get("ok") is None or int(st["ok"].item()) == 1)
        if not (ok and torch.equal(qh, (q.float() - half + 0.5) - u)):
            raise RuntimeError(f"CODEC_FWD_PRED=r1: the pre-warm frame of {fr} rows ({kind} means) did not decode exactly")
        return 1
    finally:
        _R1_STATS.clear()
        _R1_STATS.update(saved)
        _HUFF_CHECKED[0] = checked

def codec_r1_line() -> str:
    s = _R1_STATS
    return (f"CODEC_FWD_PRED r1 rank {_CODEC_STAGE[0]}: sent {s['frames']} frames ({s['mode0_choice']} in mode 0 by choice, "
            f"{s['fallback']} mode-0 fallbacks; "
            f"{s['replay']} replay packs coded in mode 0), side info {s['side'] / max(1, s['frames'] - s['fallback'] - s['mode0_choice']):.0f} "
            f"B per mode-1 frame; decoded {s['decoded']} mode-1 frames (+{s['mode0_rx']} mode-0, nothing to restore), "
            f"checked {s['checked']}, mismatches {s['mismatch']}")

def _encode_frame(seg: Tensor, backward: bool, bnd: int = None, ids: Tensor = None, _r1_seed: int = None,
                  *, zero_gradient=False) -> Tensor:
    """[fr, T, C] bf16 -> frame bytes (uint8, length codec_layout(fr, backward)['total']). bnd: boundary index,
    needed only by a per-boundary bit setting."""
    K = CODEC["K"]
    if _levels(backward):
        return _encode_frame_tokmax(seg, backward, _levels(backward))
    bits, rnd, clip = _leg(backward)
    fr, T = seg.shape[0], seg.shape[1]
    z = seg[..., :K]
    parts = []
    r1blk = None        # feat/comp-r1: this frame's mode-1 R1 block (None: R1 off or mode 0)
    if bits is None:
        parts.append(z.contiguous().view(torch.uint8).view(-1))
    else:
        zf = z.float()
        # feat/comp-e8: on an E8 leg the step statistics (channel RMS / absmax, the KLT's common step, the TSCALE token
        # RMS) see the input with NaN / inf as 0 and clamped to +-_E8_STAT_MAX: always finite, and the same values as
        # today's on any frame without such an input. The quantiser still gets zf (nonfinite / huge values reach the
        # container's edge); nonfinite inputs and finite ones at or past the bound are counted in _E8_STATS and make
        # the report raise. The scalar legs keep today's statistics.
        zs = _e8_stat_input(zf, backward) if _lattice(backward) else zf
        keep, esc_parts = None, []
        if CODEC["ESCAPE"] > 0:      # the largest-norm tokens of every row travel raw and leave the statistics
            idx = zf.square().sum(-1).topk(CODEC["ESCAPE"], dim=1).indices                 # [fr, e]
            keep = torch.ones(fr, T, dtype=torch.bool, device=seg.device)
            keep.scatter_(1, idx, False)
            vals = torch.gather(z, 1, idx.unsqueeze(-1).expand(-1, -1, K)).contiguous()   # [fr, e, K] bf16
            esc_parts = [idx.to(torch.int16).contiguous().view(torch.uint8).view(-1), vals.view(torch.uint8).view(-1)]
        ts_bytes = None
        if _tscale(backward):        # per-token log2 scale, then per-channel steps on the normalised tokens
            rms = zs.square().mean(-1).sqrt()
            e = torch.where(rms > 0, (4 * torch.log2(rms.clamp_min(1e-38))).round() + 128,
                            torch.zeros_like(rms)).clamp(0, 255)
            e = torch.where((rms > 0) & (e == 0), torch.ones_like(e), e).to(torch.uint8)
            ts = _tscale_decode(e).unsqueeze(-1)
            same_stats = zs is zf       # (assembly: test before zf is rebound: a scalar leg divides once, as c215569)
            zf = zf / torch.where(ts > 0, ts, torch.ones_like(ts))
            zs = zf if same_stats else zs / torch.where(ts > 0, ts, torch.ones_like(ts))
            ts_bytes = e.view(-1)
        if CODEC["DIAG"] and not (_REPLAY.get() or _CODEC_REPLAY.get()):   # assembly: exactly-zero channels / frames
            _codec_zero_count(zf, backward, bnd)        # (the base's _step gives them step 1: dither noise on decode)
        R = None
        fixed_basis = _klt(backward) and _lift_frame_now(backward, _r1_seed)
        if fixed_basis:                                                # feat/comp-lift: a lifted table frame: the
            W0 = math.ceil(max(_bits_entries(False)))                     # same common step, no rotation (R = I)
            step_c = _step(zs, W0, clip, None, _bits_mult(False, bnd) / 2.0 ** (bits - W0))
            step = step_c.float().square().mean().sqrt().to(torch.bfloat16).view(1, 1, 1)
            R = torch.eye(K, dtype=torch.float32, device=seg.device)
            Y = zf.float().reshape(fr, T, K)
            y = Y / step.float()
        elif _klt(backward):   # principal axes of this frame, one common step with today's total noise power
            W0 = math.ceil(max(_bits_entries(False)))
            step_c = _step(zs, W0, clip, None, _bits_mult(False, bnd) / 2.0 ** (bits - W0))   # today's steps
            step = step_c.float().square().mean().sqrt().to(torch.bfloat16).view(1, 1, 1)
            Zd = zf.reshape(-1, K).double()
            lam, V = torch.linalg.eigh(torch.nan_to_num(Zd.T @ Zd / Zd.shape[0]))
            V = V.flip(-1)                                                    # decreasing eigenvalue: channel 0 = PC 1
            V = V * torch.where(Zd.mean(0) @ V < 0, -1.0, 1.0)                # sign: projected frame mean >= 0
            ok = torch.isfinite(V).all() & (lam[-1] > 0)
            R = torch.where(ok, V, torch.eye(K, dtype=V.dtype, device=V.device)).float()   # the shipped fp32 R
            Y = (Zd @ R.double()).float().view(fr, T, K)
            y = Y / step.float()
        else:
            step = _step(zs, bits, clip, keep, _bits_mult(backward, bnd))
            y = zf / step.float()
        half = 2 ** (bits - 1)
        u = e8clip = r_e8 = None
        if rnd == "rtn":
            q = torch.floor(y)
        elif rnd == "sr":
            q = torch.floor(y - 0.5 + torch.rand_like(y))
        else:
            seed = _next_seed(backward) if _r1_seed is None else _r1_seed   # (an R1 fallback re-codes the same frame)
            if _lattice(backward):   # feat/comp-e8: E8 codes, already in the container's range (clamps counted); on
                q, e8clip = _e8_quantise(y, seed, half, backward, CODEC["DIAG"], step, True)   # this path as bytes
            else:
                u = _dither(seed, y.shape, y.device)
                q = torch.floor(y + u)
            # feat/comp-e8: a frame without a body-flag byte (CODEC_HUFF=0) marks E8 in bit 31 of its seed word
            mark = 2 ** 31 if _lattice(backward) and not _huff(backward) else 0
            parts.append(torch.tensor([seed - mark], dtype=torch.int32, device=seg.device).view(torch.uint8))
        clipped = ((q < -half) | (q > half - 1)) if CODEC["DIAG"] else None
        if e8clip is not None:      # E8 codes arrive clamped: the mask of what their clamps changed
            clipped = e8clip
        if q.dtype != torch.uint8:  # feat/comp-e8: E8 codes may arrive as the container bytes already
            q = (q.clamp_(-half, half - 1) + half).to(torch.uint8)
        if CODEC["ENTROPY"] and not (_REPLAY.get() or _CODEC_REPLAY.get()):     # sent frames only (a replay pack is never sent)
            key = ("bwd" if backward else "fwd", bits)
            if key not in _CODEC_STATS:
                _CODEC_STATS[key] = torch.zeros(K * 2 ** bits, dtype=torch.float64, device=seg.device)
            idx_e = q.view(-1, K).long() + (2 ** bits) * torch.arange(K, device=seg.device)
            _CODEC_STATS[key] += torch.bincount(idx_e.view(-1), minlength=K * 2 ** bits).double()
        if CODEC["DIAG"]:
            if _lattice(backward):   # exactly what the decoder rebuilds (E8 clamps are counted in _E8_STATS)
                r = _e8_recon(q.float() - half, seed)
            else:
                r = q.float() - half + 0.5 - (u if u is not None else 0)
            zh = r * step.float()
            clip_err = None
            if R is not None:   # clipped values' error in the rotated basis (energy is basis-free); back-rotate
                ce = (zh - Y).square() * clipped
                if ts_bytes is not None:
                    ce = ce * _tscale_decode(ts_bytes.view(fr, T)).unsqueeze(-1).square()
                clip_err = ce.sum()
                zh = (zh.reshape(-1, K).double() @ R.double().T).float().view(fr, T, K)
            if ts_bytes is not None:
                zh = zh * _tscale_decode(ts_bytes.view(fr, T)).unsqueeze(-1)
            if keep is not None:
                zh = torch.where(keep.unsqueeze(-1), zh, z.float())
            if keep is not None:
                clipped = clipped & keep.unsqueeze(-1)
            _diag("bwd" if backward else "fwd", z.float(), zh, q, bits, clipped, clip_err)
        # Quantization uses a positive divisor. A dropped message transmits a zero reconstruction
        # scale so even subtractive dither / E8 reconstructs the exact zero gradient.
        wire_step = torch.zeros_like(step) if zero_gradient else step
        parts.append(wire_step.contiguous().view(torch.uint8).view(-1))
        if R is not None:
            parts.append(R.contiguous().view(torch.uint8).view(-1))
        if _huff(backward):     # lossless: the same scale bytes and codes, entropy-coded
            hg = _huff_g(backward)      # this leg's lane size (CODEC_HUFF / CODEC_HUFF_FWD / CODEC_HUFF_BWD)
            mark = _E8_MARK if _lattice(backward) else 0     # feat/comp-e8: E8 frames set bit 7 of the body flag
            r1blk = tabupd = None
            valfr = False
            if _r1_on(backward) and _r1_seed is None and not _REPLAY.get():   # feat/comp-r1: the R1 block; from
                if _lattice(backward):  # (assembly: R1 on E8 codes is not implemented; refused at the knob checks too)
                    raise ValueError("CODEC_FWD_PRED=r1 with CODEC_FWD_LATTICE=e8 is not implemented")
                if _tab_mode():         # feat/comp-tables: a table frame only inside a training forward, never a
                    sc = _TAB_SCOPE.get()   # replay; everything else is a mode-0 frame that touches no table
                    if sc is not None and not _CODEC_REPLAY.get():
                        r1blk, q, tabupd = _tab_frame_encode(q, y, u, _tab_frame_ids(seg, ids), bits, step, R, sc,
                                                             hg)
                    elif CODEC["FWD_TABLE_VAL"] == "frozen" and _TAB_VAL.get() and not _CODEC_REPLAY.get():
                        valfr = True    # a validation frame: predicts from a state both ends hold, updates nothing
                        if _tab_mode() == "r1u":    # r1u (the table only learns): R1's own stateless blob frame
                            r1blk, q = _r1_frame_encode(q, y, u, _r1_frame_ids(seg, ids), bits, hg)
                            if r1blk is None:       # R1 declined (its mode 0, as a training frame would): counted
                                _TAB_STATS["val_r1_mode0"] += 1
                        else:
                            r1blk, q = _tab_val_encode(q, y, u, _tab_frame_ids(seg, ids), bits, step, R)
                    if fixed_basis and r1blk is None:
                        # A declined fixed-basis candidate has already quantized with R = I. Recompute its
                        # unmarked frame with the original seed and the ordinary KLT, as for a capacity fallback.
                        _LIFT_PENDING[0] = None
                        return _encode_frame(seg, backward, bnd, ids, _r1_seed=seed)
                else:
                    r1blk, q = _r1_frame_encode(q, y, u, _r1_frame_ids(seg, ids), bits, hg)   # here on the coder's input
            # assembly: a mode-1 R1 frame says so itself: _R1_MARK in the flag byte, its R1 block right after the flag
            # byte (before the body); R1's mode 0 (R1 does not pay, does not fit, or a replay pack) is an unmarked frame,
            # byte-identical to the knob-off frame, so the layout and the capacity do not depend on the knob
            mark |= _R1_MARK if r1blk is not None else 0
            if mark:                    # assembly (F3): 8 - the container width in bits 3..5 (0 on 8-bit legs), only on
                mark |= _wmark(bits)    # frames that use an assembly feature (E8 / R1 marker, rANS body below); a
                # plain knob-off frame stays byte-identical to the base format (round-2 review item 1)
            r1p = [r1blk] if r1blk is not None else []
            # feat/comp-tables ONFAIL=resync: bit 6 of a GRADIENT frame's flag byte asks the forward sender of this
            # boundary to reset (set only while a request is pending: other gradient frames are byte-identical)
            mark_rs, rs_ep = _tab_resync_take() if backward and CODEC["FWD_TABLE_ONFAIL"] == "resync" else (0, None)
            rsb = [torch.full((1,), rs_ep, dtype=torch.uint8, device=seg.device)] if mark_rs else []   # its epoch byte
            cols = ([ts_bytes.view(-1, 1)] if ts_bytes is not None else []) + [q.view(-1, K)]
            alph = ([256] if ts_bytes is not None else []) + [2 ** bits] * K
            plain = (fr * T if ts_bytes is not None else 0) + (fr * T * K * bits + 7) // 8
            # feat/comp-rans: CODEC_ANS legs take the rANS body (flag 3); None = the Huffman coder below (loud fallback).
            # A replayed re-pack (_recompute_forward; its bytes are never sent) takes the plain body without coding.
            # assembly: on an E8 leg the rANS body is the E8 rANS body (body type 3 with the E8 marker, 0x83)
            replay = _ans(backward) and _ans_replay.get()
            lp = None                   # feat/comp-lift: set below for a lifted frame's rANS body
            if _ans(backward) and not replay and _lattice(backward):   # assembly: E8 leg -> the E8 rANS body
                # the frame's draw again (_e8_quantise drew it too; its signature is left as the E8 branch has it, whose
                # tests wrap it: ~0.02 ms per frame)
                r_e8 = _e8_draw(seed, q.shape, q.device)
                abody = _ans_e8_frame_enc(q.view(-1, K), r_e8.view(-1, K), bits, backward, plain)
            else:
                lp = _LIFT_PENDING[0]   # feat/comp-lift: a lifted frame's contexts ride in the dither input
                lp = lp if lp is not None and lp["sym2"] is q else None
                abody = _ans_frame_enc(q.view(-1, K), lp["uc"].view(-1, K) if lp is not None else
                                       u.view(-1, K) if u is not None else None, bits, backward, plain,
                                       _LIFT_CFG if lp is not None else None) \
                    if _ans(backward) and not replay else None
            if replay:
                choice = 1
                _ANS_STATS["replay_plain"] += 1
            elif abody is not None:
                choice = 3
            else:
                fz = _huff_class_frame_fused(q.view(-1, K), ts_bytes, bits, hg, torch.cat(cols, 1), plain) \
                    if CODEC["HUFF_CLASS_FUSED"] and _huff_class(backward) else None
                if CODEC["HUFF_CLASS_FUSED"] and _huff_class(backward):
                    _hcf_count("enc", fz is not None)
                if fz is None:
                    blob = _huff_enc(torch.cat(cols, 1), alph, hg, _r1_body_hist(q) if ts_bytes is None else None)
                    cbody = _huff_class_enc(q.view(-1, K), ts_bytes, bits, hg) if _huff_class(backward) else None
                    choice = 2 if cbody is not None and cbody.numel() < min(plain, blob.numel()) else 0 if blob.numel() < plain else 1
                else:               # CODEC_HUFF_CLASS_FUSED: the same choice and bytes, only the winner materialised
                    choice, blob = fz
                    cbody = blob
            _R1_SYM_HIST[0] = None  # assembly: the fused R1 sender's hand-off is for this frame's Huffman body only
            # (_r1_body_hist pops it there); a rANS / plain body leaves it, and it held the frame's symbols until the next
            # R1 pack (5 MiB at 160 rows, 8 MiB at 256)
            if choice == 3:     # flag byte 3 (| the E8 marker): interleaved rANS (CODEC_ANS); an E8 body is a list of parts
                parts += [torch.full((1,), 3 | mark | _wmark(bits) | mark_rs, dtype=torch.uint8, device=seg.device)] + rsb + r1p + \
                    (abody if isinstance(abody, list) else [abody])
                if CODEC["HUFF_CHECK"] and not _CODEC_REPLAY.get():     # sent frames only; the receiver's path (_ans_rx:
                    # the dither / draw regenerated from the frame's seed, not the sender's variables); its decoder on
                    # every frame, the reference every 8th
                    qb = _ans_rx(torch.cat(abody) if isinstance(abody, list) else abody, bool(mark & _E8_MARK), fr * T, K,
                                 bits,
                                 seed if rnd == "dither" else None, q.shape, backward, check=True,
                                 u=lp["uc"].view(-1, K) if lp is not None else None)
                    assert torch.equal(qb, q.view(-1, K)), "CODEC_ANS round trip (receiver path)"
                    _HUFF_CHECKED[0] += 1
            elif choice == 2:   # flag byte 2: class-conditional
                parts += [torch.full((1,), 2 | mark | mark_rs, dtype=torch.uint8, device=seg.device)] + rsb + r1p + [cbody]
                if CODEC["HUFF_CHECK"] and not _CODEC_REPLAY.get():     # sent frames only
                    for ref in ((False, True) if _huff_fast(cbody.device) is not None else (False,)):
                        qb, tb, nused = _huff_class_dec(F.pad(cbody, (0, 8)), fr * T, K, bits, ts_bytes is not None,
                                                        hg, ref)
                        assert nused == cbody.numel() and torch.equal(qb, q.view(-1, K).long()) and (
                            ts_bytes is None or torch.equal(tb, ts_bytes)), f"CODEC_HUFF_CLASS round trip (ref={ref})"
                    _HUFF_CHECKED[0] += 1
            elif choice == 0:               # flag byte 0: entropy-coded
                parts += [torch.full((1,), mark | mark_rs, dtype=torch.uint8, device=seg.device)] + rsb + r1p + [blob]
                if CODEC["HUFF_CHECK"] and not _CODEC_REPLAY.get():     # sent frames only
                    back, nused = _huff_dec(F.pad(blob, (0, 8)), fr * T, alph, hg, True)
                    assert nused == blob.numel() and torch.equal(back.to(torch.uint8), torch.cat(cols, 1)), "CODEC_HUFF round trip"
                    if _huff_fast(blob.device) is not None:     # and the reference decoder reads the fast encoder's bytes
                        back, nused = _huff_decode(F.pad(blob, (0, 8)), fr * T, alph, hg)
                        assert nused == blob.numel() and torch.equal(back.to(torch.uint8), torch.cat(cols, 1)), "CODEC_HUFF reference decode"
                    _HUFF_CHECKED[0] += 1
            else:                           # flag byte 1: the plain fixed-width body (never larger than without HUFF + 5 B)
                parts.append(torch.full((1,), 1 | mark | mark_rs, dtype=torch.uint8, device=seg.device))
                parts += rsb + r1p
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
        frame = torch.cat([torch.tensor([body.numel() + 4], dtype=torch.int32, device=seg.device).view(torch.uint8), body])
        if _r1_on(backward):    # feat/comp-r1: a mode-1 frame must fit the capacity, else the same frame again in mode 0
            if r1blk is not None and frame.numel() > codec_layout(fr, backward, T)["total"]:
                _R1_STATS["fallback"] += 1
                if valfr:       # feat/comp-tables
                    _tab_val_fallback("the predicted validation frame exceeds the capacity")
                _LIFT_PENDING[0] = None     # feat/comp-lift: the lifted frame is not sent
                return _encode_frame(seg, backward, bnd, ids, _r1_seed=seed)
            _R1_STATS["replay" if _REPLAY.get() else "frames"] += 1
            _R1_STATS["side"] += 0 if r1blk is None else r1blk.numel()
            if tabupd is not None:  # feat/comp-tables: the frame is final (no fallback): this end's table update
                _tab_update(*tabupd)
                _TAB_STATS["tx"] += 1
                if tabupd[0].get("cand"):       # ONFAIL=resync: the reset-marked frame is final: commit the reset
                    _tab_commit_reset("tx", tabupd[0])
                    _TAB_RESYNC["reset_pending"] = False
                    _TAB_STATS["resets_tx"] += 1
                    print(f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]}: RESYNC: the sender reset its predictor state "
                          f"(reset {_TAB_STATS['resets_tx']}); this frame tells the receiver", flush=True)
                lp, _LIFT_PENDING[0] = _LIFT_PENDING[0], None
                if lp is not None and not lp["val"]:    # feat/comp-lift: then the lifting state (after a committed
                    _lift_commit(lp["ls"], "tx", lp["hist"], lp["lcheck"], lp["lag"], _tab_find("tx")["n"],
                                 lp["sym"], lp["idf"], lp["a"], lp["half"], lp["R"])
            if valfr and r1blk is not None:
                _TAB_STATS["val_tx"] += 1
                _LIFT_PENDING[0] = None
            if not backward and _tab_mode() and not _REPLAY.get() and not _CODEC_REPLAY.get():
                kind = "train" if _TAB_SCOPE.get() is not None else "val" if _TAB_VAL.get() else None
                if kind is not None:    # feat/comp-tables: forward frame bytes per kind (end-of-run line)
                    _tab_bytes(kind, frame.numel(), fr * T)
                if kind == "train" and r1blk is None and _TAB_SCRATCH[0] == 0:
                    _TAB_STATS["train_plain"] += 1      # (accounting: a training frame that went out unmarked)
        return frame
    return torch.cat(parts)

def _tab_frame_ids(seg: Tensor, ids):
    """feat/comp-tables, sender: the frame's token ids (the ones pack received, else the in-band id slot)."""
    if ids is None and CODEC_IDS_ON_WIRE:
        ids = seg[..., CODEC["K"]].contiguous().view(torch.uint16).to(torch.int32)
    return ids

def _r1_frame_ids(seg: Tensor, ids):
    """feat/comp-r1, sender: the frame's token ids for the id means: the ones pack received (local ids), else the
    in-band id slot (CODEC_IDS=wire); None when the means are off."""
    if not CODEC["FWD_PRED_MEANS"]:
        return None
    if ids is None and CODEC_IDS_ON_WIRE:
        ids = seg[..., CODEC["K"]].contiguous().view(torch.uint16).to(torch.int32)
    return ids

def _count_plain_rx():
    _R1_STATS["mode0_rx"] += 1
    if _tab_mode() is not None and _TAB_SCRATCH[0] == 0 and not (_REPLAY.get() or _CODEC_REPLAY.get()):
        if _TAB_VAL.get():          # feat/comp-tables accounting: an unmarked frame decoded in a table
            _TAB_STATS["val_plain_rx"] += 1     # phase (forward leg, main thread)
        elif _TAB_SCOPE.get() is not None:
            _TAB_STATS["rx_plain"] += 1


def _decode_frame(by: Tensor, fr: int, T: int, C: int, backward: bool, bnd: int = None, ids: Tensor = None,
                  hdr: dict = None) -> Tensor:
    """Inverse of _encode_frame: frame bytes -> [fr, T, C] bf16 (id slot carries the ids forward, 0 backward).
    The (widened) step travels in the header, so bnd does not change the arithmetic here. ids: the frame's local
    token ids [fr, T] (feat/comp-r1 id means; the in-band ids are used when they travel)."""
    K = CODEC["K"]
    if _levels(backward):
        return _decode_frame_tokmax(by, fr, T, C, backward, _levels(backward))
    bits, rnd, _ = _leg(backward, bnd)
    L = codec_layout(fr, backward, T)
    out = torch.zeros(fr, T, C, dtype=torch.bfloat16, device=by.device)
    if bits is None:
        out[..., :K] = by[:L["codes"]].clone().view(torch.bfloat16).view(fr, T, K)
    else:
        hf = _huff(backward)
        if hf:                  # [frame length 4] leads; ids are the frame's last bytes
            flen = int(by[0:4].clone().view(torch.int32).item()) if hdr is None else hdr["flen"]
            if not 5 <= flen <= by.numel():      # assembly (base hardening): also for direct callers of _decode_frame
                raise ValueError(f"frame length {flen} outside [5, {by.numel()}]")
            by = by[4:flen]
        if hdr is not None:     # feat/comp-gpufuse CODEC_HDR_ONEREAD: the caller read the header in one host read
            seed = hdr["seed"] if L["seed"] else None
        else:
            seed = int(by[0:4].clone().view(torch.int32).item()) if L["seed"] else None
        mark31 = seed is not None and seed < 0      # feat/comp-e8: bit 31 of the seed word: an E8 frame (CODEC_HUFF=0)
        if mark31:
            seed += 2 ** 31
        o = L["seed"]
        groups = 1 if CODEC["SCALE"] == "channel" else fr
        klt = "klt" in L
        step = by[o:o + L["scales"]].clone().view(torch.bfloat16).float().view(*((1, 1, 1) if klt else (groups, 1, K)))
        o += L["scales"]
        if klt:   # common step D, rotation R (fp32, K x K): zh = ((q + 1/2 - u) D) R^T
            R = by[o:o + L["klt"]].clone().view(torch.float32).view(K, K)
            o += L["klt"]
        if hf:
            hg = _huff_g(backward)      # this leg's lane size, as the sender used it
            val_tag = None
            if hdr is None and not backward and _TAB_VAL.get() and _lift_mode():
                # The mandatory body-flag read can also fetch epoch/count from the adjacent table block.
                # A plain fallback ignores them. The table parser still validates the frame's fields and length.
                head = by[o:o + 11].cpu().numpy()
                flag = int(head[0])
                if len(head) == 11 and flag & _R1_MARK:
                    val_tag = (int.from_bytes(head[5:7], "little"), int.from_bytes(head[7:11], "little"))
            else:
                flag = int(by[o].item()) if hdr is None else hdr["flag"]
            o += 1
            if mark31:          # feat/comp-e8: Huffman frames mark E8 in the body flag only
                raise ValueError("CODEC: bit 31 of the seed word is set in a Huffman frame (not written by this build)")
            # the frame's own markers, never this rank's knobs (assembly): E8 (bit 7, feat/comp-e8) and R1 (bit 6: an R1
            # block follows the flag byte); the body type in bits 0..5
            rs_ep = None
            if backward and flag & _R1_MARK and CODEC["FWD_TABLE_ONFAIL"] == "resync" and _tab_mode() is not None:
                flag &= ~_R1_MARK       # feat/comp-tables: the forward receiver asks this rank (its forward sender) to
                rs_ep = int(by[o].item())   # reset; its epoch byte follows the flag byte; acted on once the whole
                o += 1                  # frame has decoded (_tab_resync_note below; resync review 6). Without a table
                # mode in this phase the bit stays and _r1_marked refuses it (resync review 8)
            e8 = _e8_marked(flag & _E8_MARK, backward)
            r1m = _r1_marked(flag & _R1_MARK, backward)
            if e8 and r1m:
                raise ValueError("CODEC: a frame marked both E8 and R1 (not written by this build)")
            wf, flag = flag & (7 << _WMARK_SHIFT), flag & 0x07
            # feat/comp-rans: every body decoder consumes exactly by[o:end] (the ids follow); an unknown flag raises
            end = by.numel() - L["ids"]
            if flag not in (0, 1, 2, 3):
                raise ValueError(f"body flag {flag}")
            if e8 or r1m or flag == 3:  # assembly (F3): frames with an assembly feature carry the container width
                if wf != _wmark(bits):
                    raise ValueError(f"CODEC: frame container width {8 - (wf >> _WMARK_SHIFT)} bits, this receiver's "
                                     f"{bits} (a layout knob: *_BITS / KLT must be equal on both ends)")
            elif wf:                    # a plain frame never sets it (base format)
                raise ValueError(f"body flag {flag | wf} (container-width field on a plain frame)")
            zero_val = (not backward and _TAB_VAL.get() and CODEC["FWD_TABLE_VAL"] == "frozen"
                        and CODEC["FWD_TABLE_VAL_ONFAIL"] == "zero" and _tab_mode() is not None)
            soft_plain = False
            r1st = None
            if r1m:                     # feat/comp-r1: the R1 block (a marked frame is always mode 1)
                if ids is None and L["ids"]:
                    ids = by[by.numel() - L["ids"]:].clone().view(torch.uint16).view(fr, T).int()
                if _tab_mode():         # feat/comp-tables: this receiver keeps tables; the block is a table block
                    r1st, o = _tab_parse(by, o, fr, T, K, bits, ids, end, step, R if klt else None, hg, val_tag)
                else:
                    r1st, o = _r1_parse(by, o, fr, T, K, bits, hg, ids, end)
                    if r1st is None:
                        raise ValueError("R1 frame: an R1-marked frame whose block is mode 0 (not written by this build)")
                    if r1st.get("ok") is not None and not int(r1st["ok"].item()):   # the fused parse's means extent
                        raise ValueError("R1 means: the Huffman blob's consumed length differs from its declared length")
            elif _r1_on(backward):
                if (_TAB_RESYNC["request"] or _TAB_RESYNC["requested"]) and _lift_soft_resync():
                    _lift_drop(None, False, "plain frame while awaiting reset mark")
                # A plain training fallback can also have an invalid entropy body. Count it when decoded.
                soft_plain = zero_val or (_lift_soft_resync() and _TAB_SCOPE.get() is not None and not _REPLAY.get())
                if not soft_plain:
                    _count_plain_rx()
            r_e8 = _e8_draw(seed, (fr, T, K), by.device) if e8 and seed is not None else None   # assembly: one draw
            dz = None           # the scalar dither, drawn once per frame (rANS contexts, R1's restore, the dequantiser)
            try:
                if flag == 3:       # interleaved rANS (CODEC_ANS); E8-marked: the E8 rANS body (assembly); _ans_rx
                    if not e8 and seed is not None:
                        dz = _dither(seed, (fr, T, K), by.device)
                    lifted = r1st is not None and r1st.get("lift") and dz is not None   # feat/comp-lift: its contexts
                    qc, used = _ans_rx(by[o:end], e8, fr * T, K, bits, seed, (fr, T, K), backward,
                                       r_e8.view(-1, K) if r_e8 is not None else None,
                                       u=_lift_ctx_u(r1st["ids"], dz, r1st["lv"]) if lifted else
                                       dz.view(-1, K) if dz is not None else None)
                    if o + used != end:
                        raise _AnsDecodeError(f"rANS body consumed {used} bytes, frame declares {end - o}")
                    ts = None
                    codes = qc.view(fr, T, K)
                elif flag == 2:     # class-conditional body (CODEC_HUFF_CLASS)
                    r = _huff_class_dec_fused(by[o:end], fr * T, K, bits, bool(L["tscale"]), hg, True) \
                        if CODEC["HUFF_CLASS_FUSED"] else None
                    if CODEC["HUFF_CLASS_FUSED"]:
                        _hcf_count("dec", r is not None)
                    if r is None:
                        qc, tsc, _cu = _huff_class_dec(by[o:], fr * T, K, bits, bool(L["tscale"]), hg)
                        if o + _cu != end:
                            raise ValueError(f"class body consumed {_cu} bytes, frame declares {end - o}")
                    else:
                        qc, tsc = r
                    ts = _tscale_decode(tsc.view(fr, T)).unsqueeze(-1) if L["tscale"] else None
                    codes = qc.view(fr, T, K)
                elif flag == 1:
                    ts = _tscale_decode(by[o:o + L["tscale"]].view(fr, T)).unsqueeze(-1) if L["tscale"] else None
                    o += L["tscale"]
                    if o + L["codes"] != end:
                        raise ValueError("plain body: frame length disagrees with the body")
                    codes = _bitunpack(by[o:o + L["codes"]], fr * T * K, bits).view(fr, T, K)
                else:
                    alph = ([256] if L["tscale"] else []) + [2 ** bits] * K
                    symh, _used = _huff_dec(by[o:], fr * T, alph, hg, True, hb=None if hdr is None else hdr["hb"])
                    if o + _used != end:
                        raise ValueError(f"Huffman body consumed {_used} bytes, frame declares {end - o}")
                    ts = _tscale_decode(symh[:, 0].to(torch.uint8).view(fr, T)).unsqueeze(-1) if L["tscale"] else None
                    codes = symh[:, -K:].reshape(fr, T, K)
            except _AnsDecodeError as exc:      # only the rANS decoder's own verdict on the wire body (its lane /
                # count / hash checks, its declared length): a local fault (a ValueError from the dither, the context
                # construction, a Huffman body) stays a hard error and is never turned into a dropped message
                if zero_val:
                    state = r1st or {}  # r1u and a mode-0 fallback carry no table tag
                    _tab_val_drop(str(exc), state.get("n"), state.get("epoch"))
                if flag != 1 and soft_plain:
                    _lift_drop(None, False, str(exc))
                if flag != 1 and r1st is not None and r1st.get("lift") and _lift_soft_resync():
                    _lift_drop(r1st["n"], r1st.get("cand"), str(exc))
                raise
            if dz is None and seed is not None and not e8:
                dz = _dither(seed, (fr, T, K), by.device)
            tabq = None
            if r1st is not None and r1st.get("table"):     # feat/comp-tables: the table's restore (qh and the codes)
                qh, tabq = _tab_restore_rx(codes, dz, r1st, bits)
            elif r1st is not None:      # feat/comp-r1: the body carried R1's residual symbols: qh from the restored q
                qh = _r1_restore_qh(codes, dz, r1st, bits)[0]
                if r1st.get("val_count"):   # feat/comp-tables: an r1u validation frame (R1's own blob)
                    _TAB_STATS["val_rx"] += 1
            else:
                qh = codes.float() - 2 ** (bits - 1) + 0.5
                if e8:                  # feat/comp-e8: codes (q - h, exact) -> E8 points minus the lattice dither
                    qh = _e8_recon(qh - 0.5, seed, r_e8)
                elif dz is not None:
                    qh = qh - dz
            zh = qh * step
            if klt:
                zh = (zh.reshape(-1, K).double() @ R.double().T).float().view(fr, T, K)
            if ts is not None:
                zh = zh * ts
            out[..., :K] = zh.to(torch.bfloat16)
            if L["ids"]:
                out[..., K] = by[by.numel() - L["ids"]:].clone().view(torch.bfloat16).view(fr, T)
            if soft_plain:
                _count_plain_rx()
            if rs_ep is not None:       # feat/comp-tables: the request-marked gradient frame decoded
                _tab_resync_note(rs_ep)
            if tabq is not None:
                if r1st.get("chk") is not None:
                    _lift_check_decode(r1st, tabq, out[..., :K], dz, step, r1st["R"], bits)
                _TAB_STATS["val_rx" if r1st.get("frozen") else "rx"] += 1
            if tabq is not None and not r1st.get("frozen"):     # feat/comp-tables: decoded: this end's table update
                _tab_update(r1st["st"], tabq, dz, r1st["ids"], r1st["R"], r1st["stepv"], r1st["a"], r1st["half"],
                            n_frame=r1st["n"])
                if r1st.get("lhist") and r1st["n"] > 0 and _lift_soft_resync():
                    _TAB_RESYNC["probation"] = False
                if r1st.get("cand"):    # ONFAIL=resync: the reset-marked frame decoded: commit the reset here
                    _tab_commit_reset("rx", r1st["st"])
                    _TAB_RESYNC.update(request=False, requested=False, probation=True)
                    _TAB_STATS["resets_rx"] += 1
                    status = (f"{_LIFT_STATS['dropped']} training frames dropped in this run" if _lift_soft_resync()
                              else f"{_TAB_STATS['unsynced']} frames decoded on its own table since the requests; "
                                   "a failure before the next passing fingerprint check of a non-empty table raises")
                    print(f"CODEC_FWD_PRED tables rank {_CODEC_STAGE[0]}: RESYNC: the receiver reset its predictor "
                          f"state (reset {_TAB_STATS['resets_rx']}, epoch {_PRED_EPOCH['rx']}, {status})", flush=True)
                elif _TAB_RESYNC["request"] or _TAB_RESYNC["requested"]:
                    _TAB_STATS["unsynced"] += 1     # decoded on this receiver's own (diverged) table
                if r1st.get("lift"):    # feat/comp-lift: then the lifting state (same order as the sender)
                    _lift_commit(r1st["ls"], "rx", r1st["lhist"], r1st["lcheck"], r1st["taps"] > 0,
                                 _tab_find("rx")["n"], r1st["lift_sym"],
                                 r1st["ids"], r1st["a"], r1st["half"], r1st["R"])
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
        if _e8_marked(mark31, backward):  # feat/comp-e8, as in the Huffman branch above (marker: the seed word's bit 31)
            q = _e8_recon(q - 0.5, seed)
        elif seed is not None:
            q = q - _dither(seed, q.shape, q.device)
        zh = q * step
        if klt:
            zh = (zh.reshape(-1, K).double() @ R.double().T).float().view(fr, T, K)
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

# Subframe package-D fast path. The outer wire message and the variable-length
# per-frame format are unchanged. Validation also goes through pack/unpack.
_SUBFRAME_KERNELS = None

def _subframe_kernels():
    global _SUBFRAME_KERNELS
    if _SUBFRAME_KERNELS is None:
        import triton
        import triton.language as tl
        from triton.language.random import philox

        @triton.jit
        def dither_kernel(seeds, out, n: tl.constexpr, stride: tl.constexpr, BLOCK: tl.constexpr):
            frame = tl.program_id(1)
            i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            # ATen distribution_elementwise_grid_stride_kernel: each thread owns
            # one Philox subsequence, returning four uniforms per counter.
            lane = i // stride % 4
            a, b, c, d = philox(tl.load(seeds + frame), i // (4 * stride), 0, i % stride, 0)
            word = tl.where(lane < 2, tl.where(lane == 0, a, b), tl.where(lane == 2, c, d))
            u = tl.fma(word.to(tl.float32), 2.3283064365386963e-10, 1.1641532182693481e-10)
            u = tl.where(u == 1.0, 0.0, u) - 0.5
            tl.store(out + frame * n + i, u, mask=i < n)

        @triton.jit
        def index_kernel(by, offsets, capacity, minimum, f: tl.constexpr):
            # Read the potentially unaligned little-endian length at each frame
            # on device. One small copy later supplies offsets for all views.
            off = 0
            for j in range(f):
                fits = off <= capacity - 4
                a = tl.load(by + off, mask=fits, other=0).to(tl.int32)
                b = tl.load(by + off + 1, mask=fits, other=0).to(tl.int32)
                c = tl.load(by + off + 2, mask=fits, other=0).to(tl.int32)
                d = tl.load(by + off + 3, mask=fits, other=0).to(tl.int32)
                length = a | (b << 8) | (c << 16) | (d << 24)
                valid = (length >= minimum) & (length <= capacity - off)
                tl.store(offsets + j, tl.where(valid, off, -1))
                off = tl.where(valid, off + length, capacity)
            tl.store(offsets + f, off)

        _SUBFRAME_KERNELS = dither_kernel, index_kernel
    return _SUBFRAME_KERNELS

def _subframe_dither(seeds, n, k, dev):
    """Independent torch.rand(generator=manual_seed(seed)) - 0.5 for each frame."""
    if dev.type != "cuda":
        return torch.stack([_dither(int(seed), (n, k), dev) for seed in seeds])
    size = n * k
    p = torch.cuda.get_device_properties(dev)
    stride = min((size + 255) // 256, p.multi_processor_count * (p.max_threads_per_multi_processor // 256)) * 256
    out = torch.empty((len(seeds), n, k), dtype=torch.float32, device=dev)
    _subframe_kernels()[0][((size + 255) // 256, len(seeds))](seeds, out, size, stride, BLOCK=256)
    return out

def _subframe_offsets(by, count, minimum):
    if by.device.type == "cuda":
        offsets = torch.empty(count + 1, dtype=torch.int32, device=by.device)
        _subframe_kernels()[1][(1,)](by, offsets, by.numel(), minimum, count)
        ends = offsets.tolist()
        if -1 in ends:
            raise ValueError("invalid subframe length in wire payload")
        return ends
    ends = [0]
    for _ in range(count):
        off = ends[-1]
        if off + minimum > by.numel():
            raise ValueError("truncated subframe header")
        length = int(by[off:off + 4].clone().view(torch.int32).item())
        if not minimum <= length <= by.numel() - off:
            raise ValueError("invalid subframe length in wire payload")
        ends.append(off + length)
    return ends

def _use_subframe_batch(rows, fr, backward, device, send=True):
    if send and _ans(backward):     # feat/comp-rans: rANS legs code frame by frame (_encode_frame); a receiver
        return False                # dispatches on the flags it receives (_decode_subframes), whatever its knob
    if not CODEC["FRAME_ROWS"] or not CODEC["BATCH_FRAMES"] or fr == rows:
        return False
    if device.type == "cuda" and device.index is not None and device.index != torch.cuda.current_device():
        return False
    bits, rnd, _ = _leg(backward)
    return (bits == 8 and rnd == "dither" and CODEC["SCALE"] == "channel" and CODEC["ESCAPE"] == 0
            and not _tscale(backward) and not _levels(backward) and not CODEC["ENTROPY"]
            and not CODEC["DIAG"] and not CODEC["HUFF_CHECK"] and torch.get_default_dtype() == torch.float32
            and _huff(backward) and not _lattice(backward) and not _r1_on(backward))   # E8 / R1 frames: looped path

def _subframe_step(z, bits, clip, mult):
    if clip == "absmax":
        half = z.abs().amax(1, keepdim=True)
    else:
        c = _GAUSS_CLIP[bits] if clip == "auto" else float(clip)
        # ATen changes its reduction grid when the frame index becomes an
        # output dimension. At a BF16 midpoint that changes the wire scale.
        squares = z.square()
        sums = torch.stack([frame.sum(0) for frame in squares.unbind()]).unsqueeze(1)
        count = z.new_full((z.shape[0], 1, 1), z.shape[1])
        half = c * (sums / count).sqrt()
    step = 2.0 * half / 2 ** bits
    if mult != 1.0:
        step = step * mult
    step = step.to(torch.bfloat16)
    return torch.where(step > 0, step, torch.ones_like(step))

def _subframe_rotate(z):
    """Each frame ships its own signed FP32 eigenvectors; no shared fit."""
    f, n, k = z.shape
    x = z.double()
    # A strided batched Gram GEMM can sum K tiles differently from torch.mm;
    # a changed low bit can rotate an exactly repeated eigenspace. Keep the
    # single-GEMM reduction for each independent Gram, then solve in one batch.
    gram = torch.stack([frame.T @ frame for frame in x.unbind()]) / n
    lam, v = torch.linalg.eigh(torch.nan_to_num(gram))
    v = v.flip(-1)
    # torch.mv and a strided bmm can choose opposite signs near exact zero.
    means = [frame.mean(0) for frame in x.unbind()]
    signs = torch.stack([mean @ axes for mean, axes in zip(means, v.unbind())])
    v = v * torch.where(signs[:, None, :] < 0, -1.0, 1.0)
    ok = torch.isfinite(v).all(dim=(1, 2)) & (lam[:, -1] > 0)
    r = torch.where(ok[:, None, None], v, torch.eye(k, device=z.device, dtype=x.dtype)).float()
    return torch.stack([frame @ basis for frame, basis in zip(x.unbind(), r.double().unbind())]).float(), r

def _encode_subframes(t, fr, backward, bnd):
    f, n, k = t.shape[0] // fr, fr * t.shape[1], CODEC["K"]
    _, _, clip = _leg(backward)
    z = t[..., :k].reshape(f, n, k).float()
    mult = _bits_mult(backward, bnd)
    r = None
    if _klt(backward):
        w = math.ceil(max(_bits_entries(False)))
        per_channel = _subframe_step(z, w, clip, mult / 2.0 ** (8 - w))
        powers = per_channel.float().square()
        step = torch.stack([power.mean() for power in powers.unbind()]).sqrt().to(torch.bfloat16).view(f, 1, 1)
        z, r = _subframe_rotate(z)
    else:
        step = _subframe_step(z, 8, clip, mult)
    seeds = torch.tensor([_next_seed(backward) for _ in range(f)], device=t.device, dtype=torch.int32)
    u = _subframe_dither(seeds, n, k, t.device)
    q = torch.floor(z / step.float() + u).clamp_(-128, 127).add_(128).to(torch.uint8)
    bodies = _subframe_huff_encode(q, backward)
    metrics = [seeds.view(torch.uint8).reshape(f, 4), step.contiguous().view(torch.uint8).reshape(f, -1)]
    if r is not None:
        metrics.append(r.contiguous().view(torch.uint8).reshape(f, -1))
    ids = t[..., k].contiguous().view(torch.uint8).reshape(f, -1) if CODEC_IDS_ON_WIRE and not backward else None
    hdrsize = 4 + sum(x.shape[1] for x in metrics)
    lengths = [hdrsize + body.numel() + (ids.shape[1] if ids is not None else 0) for body in bodies]
    word = torch.tensor(lengths, dtype=torch.int32, device=t.device).view(torch.uint8).reshape(f, 4)
    header = torch.cat([word] + metrics, dim=1)
    pieces = []
    for j, body in enumerate(bodies):
        pieces.extend((header[j], body))
        if ids is not None:
            pieces.append(ids[j])
    return torch.cat(pieces)

def _decode_subframes(by, shape, fr, backward, bnd=None):
    rows, t, c = shape
    f, n, k = rows // fr, fr * t, CODEC["K"]
    klt = _klt(backward)
    step_bytes = 2 if klt else 2 * k
    rpos = 8 + step_bytes
    hdrsize = rpos + (4 * k * k if klt else 0)
    boundaries = _subframe_offsets(by, f, hdrsize + 1 + (2 * n if CODEC_IDS_ON_WIRE and not backward else 0))
    offsets = boundaries[:-1]
    # feat/comp-rans: rANS bodies (flag 3, CODEC_ANS on the sender's leg) take the frame decoder, frame by frame
    flags = by[torch.tensor([o + hdrsize for o in offsets], device=by.device)].tolist()
    if 3 in flags:
        return torch.cat([_decode_frame(by[a:b], fr, t, c, backward, bnd) for a, b in zip(offsets, boundaries[1:])])
    headers = torch.stack([by[o:o+hdrsize] for o in offsets])
    seeds = headers[:, 4:8].contiguous().view(torch.int32).flatten()
    step = headers[:, 8:rpos].contiguous().view(torch.bfloat16).float().reshape(f, 1, -1)
    q = _subframe_huff_decode(by, [o + hdrsize for o in offsets], n, k, backward, flags)
    u = _subframe_dither(seeds, n, k, by.device)
    z = (q.float() - 128 + 0.5 - u) * step
    if klt:
        r = headers[:, rpos:].contiguous().view(torch.float32).reshape(f, k, k)
        z = torch.stack([frame @ basis.T for frame, basis in zip(z.double().unbind(), r.double().unbind())]).float()
    z = z.to(torch.bfloat16).view(rows, t, k)
    if c == k:
        return z
    out = torch.zeros(shape, dtype=torch.bfloat16, device=by.device)
    out[..., :k] = z
    if CODEC_IDS_ON_WIRE and not backward:
        out[..., k] = torch.stack([by[end - 2*n:end] for end in boundaries[1:]]).view(torch.bfloat16).reshape(rows, t)
    return out

def _codec_zero_count(zf: Tensor, backward: bool, bnd) -> None:
    """CODEC_DIAG (pipeline owner's item 4): per leg and boundary, channels whose absmax over the frame is exactly 0,
    whole frames exactly 0, frames, channels seen. On device; read (all-reduced) by codec_diag_report."""
    leg = "bwd" if backward else "fwd"
    key = ("zero", leg)
    if key not in _CODEC_STATS:
        _CODEC_STATS[key] = torch.zeros(8, 4, dtype=torch.float64, device=zf.device)
    za = zf.reshape(-1, zf.shape[-1]).abs().amax(0)
    if bnd is None:         # (round-2 item 6: the physical sender boundary, also on legs with one bit setting)
        st = _CODEC_STAGE[0]
        bnd = (st - 1 if backward else st) if isinstance(st, int) else 7
    b = min(max(int(bnd), 0), 7)
    _CODEC_STATS[key][b] += torch.stack([(za == 0).sum(), (za.amax() == 0).to(za.dtype), torch.ones((), device=za.device),
                                         torch.full((), za.numel(), device=za.device)]).double()


def codec_zero_lines() -> list[str]:
    """The zero-channel / zero-frame counts (CODEC_DIAG), all-reduced: a collective with the same tensors on every
    rank (call it on all ranks at the same point, e.g. the val cut)."""
    if not (CODEC_ON and CODEC["DIAG"]):
        return []
    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    lines = []
    for leg in ("fwd", "bwd"):
        v = _CODEC_STATS.get(("zero", leg))
        v = torch.zeros(8, 4, dtype=torch.float64, device=dev) if v is None else v.clone()
        if dist.is_initialized():
            dist.all_reduce(v)
        lines.append(f"CODEC_DIAG zero {leg} (cumulative, all ranks, sender side): " + ("; ".join(
            f"b{b} channels {int(v[b, 0])}/{int(v[b, 3])}, frames {int(v[b, 1])}/{int(v[b, 2])}"
            for b in range(8) if v[b, 2] > 0) or "no frames"))
    return lines


def codec_diag_report() -> list[str]:
    lines = [f"CODEC_HUFF_CHECK frames verified on this rank: {_HUFF_CHECKED[0]}"] if _HUFF_CHECKED[0] else []
    lines += _HUFF_FAST_NOTES       # fast-path state changes since the last report (this rank)
    if any(_HCF_STATS.values()):     # CODEC_HUFF_CLASS_FUSED: cumulative frames per path (this rank)
        lines.append(codec_fused_line("so far"))
    if any(_ANS_STATS.values()):     # CODEC_ANS: the same for the rANS body
        lines.append(codec_ans_line("so far"))
    if CODEC_FWD_PRED_ON and (_R1_STATS["frames"] or _R1_STATS["decoded"]):   # feat/comp-r1: cumulative (this rank)
        lines.append(codec_r1_line())
    _HUFF_FAST_NOTES.clear()
    lines += codec_zero_lines()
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
    if FAST_REPLAY_SKIP_PACK and not backward and _REPLAY.get():
        # The recompute replay's outbound payload is never sent (replay_scope) and never read: the backward of
        # _WirePack uses ctx.meta and the received gradient only. Skip the encode; advance the dither sequence by
        # the seeds an encode would draw, so every later frame gets the seed it gets without the knob.
        replay_skip_check()
        _CODEC_SEQ[0] += _pack_seed_draws(rows, backward)
        _REPLAY_SKIPPED[0] += 1
        if (CODEC_R1_PLUMB or CODEC_FWD_PRED_ON) and not backward:     # feat/comp-r1: the replay's ids are consumed as an encode would
            _r1_take("tx")
        return torch.zeros(codec_payload_shape(rows), dtype=torch.bfloat16, device=t.device), 0
    fr = _frame_rows(rows)
    bnd = _codec_bnd(backward, send=True)
    ids = _r1_take("tx") if (CODEC_R1_PLUMB or CODEC_FWD_PRED_ON) and not backward else None   # feat/comp-r1: this microbatch's ids
    if backward and getattr(t, "_lift_dropped", False):
        # The unpacked activation's autograd hook supplied this exact-zero gradient.
        frames = [_encode_frame(t[i:i + fr].detach(), True, bnd, zero_gradient=True) for i in range(0, rows, fr)]
        flat = torch.cat(frames)
    elif _use_subframe_batch(rows, fr, backward, t.device):
        flat = _encode_subframes(t.detach(), fr, backward, bnd)
    elif ids is not None:
        frames = [_encode_frame(t[i:i + fr].detach(), backward, bnd, ids[i:i + fr]) for i in range(0, rows, fr)]
        flat = torch.cat(frames)
    else:
        frames = [_encode_frame(t[i:i + fr].detach(), backward, bnd) for i in range(0, rows, fr)]
        flat = torch.cat(frames)
    if not backward:            # feat/comp-tables: scopes are read on the forward leg only (the main thread; a
        sc = _TAB_SCOPE.get()   # gradient pack runs in autograd's backward, possibly on its device thread)
        if sc is not None and not _REPLAY.get() and not _CODEC_REPLAY.get():   # a training message: its end counter
            _tab_note_packed(sc[1], max(1, rows // fr))     # and frame count, until the schedule sends it
    shape = codec_payload_shape(rows)
    payload = torch.zeros(shape[0] * shape[1] * 2, dtype=torch.uint8, device=t.device)
    assert flat.numel() <= payload.numel(), (flat.numel(), payload.numel())
    payload[:flat.numel()] = flat
    return payload.view(torch.bfloat16).view(shape), flat.numel()

# Only the two synchronous stage calls for a given training message share this frame.
FAST_REPLAY_INPUT = _env("FAST_REPLAY_INPUT", False, bool)
_replay_input = ContextVar("replay_input", default=None)

# FAST_REPLAY_SKIP_PACK (default off): recompute ranks run each microbatch's stage forward twice; the replay's
# outbound pack is never sent (the first forward's payload left before this microbatch's gradient existed, and
# _send drops the forward's fwd_cache entry when it sends), and the backward never reads its values (_WirePack's
# backward uses ctx.meta and the received gradient). With the knob that pack returns a zero payload of the container
# shape and n = 0, and advances the dither sequence by the seeds an encode would draw: training is bit-identical.
# Read at every pack, so a per-phase override takes effect at the next message. Refused where skipping is not exact:
# CODEC_FWD_ROUND=sr (stochastic rounding draws from the global CUDA generator, which a skipped encode would not
# advance). Statistics (CODEC_ENTROPY / CODEC_DIAG) never count replay packs, knob on or off; the per-frame checks
# and coder counters (CODEC_HUFF_CHECK, the fused class coder's frame counts) count encoded frames, so with the knob
# they exclude the replays (replay_skip_report says so at start-up).
FAST_REPLAY_SKIP_PACK = _env("FAST_REPLAY_SKIP_PACK", False, bool)
_REPLAY = ContextVar("replay", default=False)    # True inside ContinuousSchedule._recompute_forward
_REPLAY_SKIPPED = [0]                            # replay packs skipped on this rank (this trial)

@contextmanager
def replay_scope():
    """ContinuousSchedule._recompute_forward: mark the replayed forward (its outbound pack is never sent)."""
    token = _REPLAY.set(True)
    try:
        yield
    finally:
        _REPLAY.reset(token)

def _pack_seed_draws(rows: int, backward: bool) -> int:
    """The _next_seed calls pack makes for a [rows, ...] message: one per frame where the encoder draws one, with
    _encode_frame's branch structure: *_LEVELS always; else a quantised leg (bits not None) whose rounding is not rtn
    or sr (the encoder's dither branch is its `else`, so any other value dithers); bf16 frames none."""
    bits, rounding, _ = _leg(backward)
    dither = CODEC_ON and (_levels(backward) or (bits is not None and rounding not in ("rtn", "sr")))
    return rows // _frame_rows(rows) if dither else 0

def replay_skip_check():
    """FAST_REPLAY_SKIP_PACK: refuse a configuration in which skipping the replay's pack is not exact or not known to
    be (start-up, and again at every skipped pack, so a per-phase override cannot slip past)."""
    if FAST_REPLAY_SKIP_PACK and CODEC_ON and CODEC["FWD_ROUND"] == "sr":
        raise RuntimeError("FAST_REPLAY_SKIP_PACK needs CODEC_FWD_ROUND != sr: a skipped stochastic-rounding encode "
                           "would not advance the global CUDA generator (training would change)")
    if FAST_REPLAY_SKIP_PACK and CODEC_ON and CODEC["FWD_ROUND"] not in ("rtn", "sr", "dither"):
        raise RuntimeError(f"FAST_REPLAY_SKIP_PACK: unknown CODEC_FWD_ROUND={CODEC['FWD_ROUND']!r} (rtn | sr | "
                           f"dither); a skipped pack cannot know the seeds its encode would draw")

def replay_skip_report():
    """Start-up line of a rank with FAST_REPLAY_SKIP_PACK on (nothing when off)."""
    if not FAST_REPLAY_SKIP_PACK:
        return
    note = ""
    if CODEC_ON and (CODEC["HUFF_CHECK"] or CODEC["HUFF_CLASS_FUSED"]):
        note = ("; CODEC_HUFF_CHECK and the fused class coder's frame counts cover encoded frames only, so on "
                "recompute ranks they exclude the replay packs (with the knob off they include them)")
    print(f"FAST_REPLAY_SKIP_PACK on (rank {int(os.environ.get('RANK', '0'))}): recompute replays skip their outbound "
          f"pack (never sent; training bit-identical){note}", flush=True)

replay_skip_check()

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

_GF_HDR_IDX = {}
# Frame layouts that put a block between the KLT header and the body flag (feat/comp-r1's R1 block, a mode byte that
# reads like a body flag) cannot always be told apart from the plain v3x frame by its own bytes. A branch that adds
# such a block registers a predicate here (backward -> True when this leg's frames carry it); the one-read header
# then declines and unpack reads the frame the ordinary way. R1 on merge: _GF_HDR_LAYOUT_HOOKS.append(_r1_on).
_GF_HDR_LAYOUT_HOOKS = []


def _gf_assembly_leg(backward: bool) -> bool:
    """This leg's knobs send frames the one-read header does not read (a rANS body, an E8 or an R1 marker)."""
    return bool(_ans(backward) or _lattice(backward) or (not backward and CODEC_FWD_PRED_ON))


_GF_SUMMARY = {}

def _gf_summary_kernel():
    """assembly (confirmation review item 3, the reviewer's prototype): one launch that gathers a flag-0 frame's
    leading fields AND checks every code-length column (max length 12, Kraft sum in (0, 4096]) AND sums the lane
    fields, so the one-read header path validates the header and knows the consumed length from its single host read.
    Layout: 32 columns of 256 symbols (128 header bytes each), lane fields of at most 16 bits."""
    if "k" not in _GF_SUMMARY:
        import triton
        import triton.language as tl

        @triton.jit(do_not_specialize=["by", "nbytes", "lanes"], do_not_specialize_on_alignment=["by"])   # (frame offsets / sizes vary: one binary per
        def k_hdr_summary(by, out, nbytes, flagpos: tl.constexpr, lanes, cols: tl.constexpr,    # flag position)
                          B: tl.constexpr):
            p = tl.program_id(0)
            lead = flagpos + 1
            hp = lead + cols * 128
            if p == 0:
                if flagpos >= 0:   # (flagpos -1: `by` starts at the Huffman blob, no frame fields)
                    pos = tl.arange(0, 8)
                    tl.store(out + pos, tl.load(by + pos, pos < nbytes, other=0).to(tl.int64))
                    tl.store(out + 8, tl.load(by + flagpos, flagpos < nbytes, other=0).to(tl.int64))
                idx = tl.arange(0, 8)
                tl.store(out + 9 + idx, tl.load(by + hp + idx, (idx < 5) & (hp + idx < nbytes), other=0).to(tl.int64),
                         idx < 5)
            if p < cols:
                cpos = lead + p * 128 + tl.arange(0, 128)   # (every header load masked by nbytes: a short buffer reads 0,
                x = tl.load(by + cpos, cpos < nbytes, other=0).to(tl.int32)   # i.e. an invalid column)
                a = x & 15
                b = x >> 4
                sums = tl.sum(tl.where(a == 0, 0, 1 << (12 - tl.minimum(a, 12))) +
                              tl.where(b == 0, 0, 1 << (12 - tl.minimum(b, 12))), 0)
                bad = (sums == 0) | (sums > 4096) | (tl.max(tl.maximum(a, b), 0) > 12)
                tl.store(out + 14 + p, bad.to(tl.int64))
            if p < tl.cdiv(lanes, B):
                w = tl.load(by + hp + 4, hp + 4 < nbytes, other=0).to(tl.int32)
                idx = p * B + tl.arange(0, B)
                width = tl.minimum(w, 16)
                bit = idx * width
                pos = hp + 5 + bit // 8
                valid = idx < lanes
                v = tl.load(by + pos, valid & (pos < nbytes), other=0).to(tl.uint32)
                v |= tl.load(by + pos + 1, valid & (pos + 1 < nbytes), other=0).to(tl.uint32) << 8
                v |= tl.load(by + pos + 2, valid & (pos + 2 < nbytes), other=0).to(tl.uint32) << 16
                fields = tl.where(valid, (v >> (bit % 8)) & ((1 << width) - 1), 0)
                tl.store(out + 14 + cols + p, tl.sum(fields.to(tl.int64), 0))
        _GF_SUMMARY["k"] = k_hdr_summary
    return _GF_SUMMARY["k"]


def codec_summary_prewarm(device) -> None:
    """Compile the header summary kernel's two variants (blob start; frame start at this run's forward flag position)
    before the clock, also in a run with no assembly knob (its first use would otherwise compile in tick 0)."""
    if not (CODEC_ON and device.type == "cuda" and _huff_fast(device)) or CODEC["K"] != 32:
        return
    L = codec_layout(CODEC["MSG_ROWS"] or 1, False)
    of = 4 + L["seed"] + L["scales"] + L.get("klt", 0)
    buf = torch.zeros(of + 1 + 32 * 128 + 5 + 64, dtype=torch.uint8, device=device)
    a = torch.empty(14 + 32 + 1, device=device, dtype=torch.int64)
    for fp in (-1, of):
        _gf_summary_kernel()[(32,)](buf, a, buf.numel(), fp, 16, 32, 256)
    torch.cuda.synchronize(device)


def _gf_header_summary(by: Tensor, o: int, fr: int, T: int, backward: bool, L: dict, of: int):
    """The one-read header of a flag-0 frame of the summary kernel's layout: dict as _gf_header's, with hb = the
    5-byte lane header + the consumed body length (validated); None: decline (the ordinary reader validates)."""
    import triton
    cols, lanes = 32, fr * T // 16
    hn, count = cols * 128, triton.cdiv(fr * T // 16, 256)
    seg = by[o:]
    if seg.numel() < of + 1 + hn + 5:
        return None
    a = torch.empty(14 + cols + count, device=by.device, dtype=torch.int64)
    _gf_summary_kernel()[(max(cols, count),)](seg, a, seg.numel(), of, lanes, cols, 256)
    h = a.cpu().numpy()
    i32 = lambda v: int.from_bytes(bytes(v.astype(np.uint8)), "little", signed=True)
    flen, seed, flag = i32(h[:4]), i32(h[4:8]), int(h[8])
    hb = [int(v) for v in h[9:14]]
    base, w = i32(h[9:13]), hb[4]
    if flag != 0 or not 1 <= w <= 16 or not (of + 1 <= flen <= L["total"] and o + flen <= by.numel()) \
            or h[14:14 + cols].any():
        return None
    used = hn + 5 + (lanes * w + 7) // 8 + (base * lanes + int(h[14 + cols:].sum()) + 7) // 8
    return dict(flen=flen, seed=seed, flag=flag, hb=hb + [used])


def _gf_header(by: Tensor, o: int, fr: int, T: int, backward: bool):
    """feat/comp-gpufuse CODEC_HDR_ONEREAD: the bytes _decode_frame and the Huffman decoder read one by one (frame
    length, dither seed, body flag, the 5-byte lane header of a flag-0 blob, the first part length of a flag-2
    body), gathered on the device and read in ONE host transfer. Engages only for the plain v3x frame layout, judged
    from the frame's own leading fields: the flag must be 0 / 1 / 2 and the frame length must fit it (flag 1: exactly
    the plain body; flag 0: the lane header and lane fields inside the frame, lane width 1..31; flag 2: the first
    class part inside the frame). Otherwise None: unpack falls back to the ordinary reader (the same decode)."""
    if any(h(backward) for h in _GF_HDR_LAYOUT_HOOKS):
        return None
    L = codec_layout(fr, backward, T)
    K, bits = CODEC["K"], _leg(backward)[0]
    alph_sum = (256 if L["tscale"] else 0) + K * 2 ** bits
    of = 4 + L["seed"] + L["scales"] + L.get("klt", 0)                 # body flag, from the frame start
    hn = (alph_sum + 1) // 2
    hb0 = of + 1 + hn
    if (not backward and K == 32 and bits == 8 and not L["tscale"] and _huff_g(backward) == 16 and _huff_fast(by.device)
            and not CODEC.get("HDR_SUMMARY_OFF")):
        r = _gf_header_summary(by, o, fr, T, backward, L, of)    # (assembly, confirmation review item 3)
        if r is not None:
            _GF_STATS["hdr_oneread"] += 1
            return r
    # (assembly, confirmation review item 3: one contiguous host copy of the leading fields, the code-length header,
    # the lane header and the largest lane-field block, so a flag-0 header is validated and its consumed length known
    # from this same read; layouts of the summary kernel took the branch above)
    nl_ = fr * T // _huff_g(backward)
    hv = by[o:min(by.numel(), o + hb0 + 5 + (nl_ * 31 + 7) // 8)].cpu().numpy()
    if hv.size < max(hb0 + 5, of + 5):
        return None
    v = hv[:8].tolist() + [int(hv[of])] + hv[hb0:hb0 + 5].tolist() + hv[of + 1:of + 5].tolist()
    i32 = lambda b: int.from_bytes(bytes(b), "little", signed=True)
    flen, flag, hb = i32(v[0:4]), v[8], v[9:14]
    body = flen - of - 1 - L["ids"]                                      # bytes after the flag, ids excluded
    if not (of + 1 <= flen <= L["total"] and o + flen <= by.numel()):
        return None
    bt = flag & ~(7 << _WMARK_SHIFT)     # assembly (F3): the container-width field is checked by the decoder
    if bt == 1:
        ok = body == L["tscale"] + L["codes"]
    elif bt == 0:   # (assembly, confirmation review item 3: validated here on the host, as the fast decoder's own read)
        w = hb[4]
        nb_ = (nl_ * w + 7) // 8
        ok = 1 <= w <= 31 and hn + 5 + nb_ <= body and hb0 + 5 + nb_ <= hv.size
        if ok:
            alph = ([256] if L["tscale"] else []) + [2 ** bits] * K
            hd = hv[of + 1:of + 1 + hn]
            nib = np.stack([hd & 15, hd >> 4], 1).reshape(-1)[:sum(alph)].astype(np.int64)
            kr = np.where(nib > 0, 1 << (_HUFF_MAXLEN - np.clip(nib, 1, _HUFF_MAXLEN)), 0)
            kc = np.add.reduceat(kr, np.cumsum([0] + alph[:-1]))
            ok = not (nib.max(initial=0) > _HUFF_MAXLEN or kc.max() > (1 << _HUFF_MAXLEN) or kc.min() == 0)
        if ok:
            seg = hv[hb0 + 5:hb0 + 5 + nb_].copy()
            if nb_ * 8 > nl_ * w:
                seg[-1] &= (1 << (8 - (nb_ * 8 - nl_ * w))) - 1
            tab, idx_ = _lane_sum_tables(w, nb_)
            base = i32(hb[:4])
            hb = hb + [hn + 5 + nb_ + (base * nl_ + int(tab[idx_, seg].sum()) + 7) // 8]
    elif bt == 2:
        l0 = i32(v[14:18])
        ok = _huff_class(backward) and 0 < l0 and 4 + l0 <= body
    else:
        ok = False
    if not ok:
        _GF_STATS["hdr_declined"] += 1
        return None
    _GF_STATS["hdr_oneread"] += 1
    return dict(flen=flen, seed=i32(v[4:8]), flag=flag, hb=hb)


def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    if not CODEC_ON:
        return payload.view(dtype).view(shape)
    ids = _r1_take("rx") if (CODEC_R1_PLUMB or CODEC_FWD_PRED_ON) and not backward else None   # feat/comp-r1: consumed even on a replay
    frame = _replay_input.get() if FAST_REPLAY_INPUT and not backward else None
    if frame:
        return frame.pop()
    rows, T, C = shape
    fr = _frame_rows(rows)
    bnd = _codec_bnd(backward, send=False)
    by = payload.contiguous().view(torch.uint8).view(-1)
    F_ = codec_layout(fr, backward, T)["total"]
    out = None
    dropped = False
    if _use_subframe_batch(rows, fr, backward, by.device, send=False):
        try:
            out = _decode_subframes(by, shape, fr, backward, bnd).to(dtype)
        except _E8FramesInBatch:    # feat/comp-e8: the sender's frames are E8 (its knob): the looped decoder below
            pass
    if out is not None:
        pass
    elif _huff(backward):       # variable-length frames back to back, each led by its own length
        outs, o = [], 0
        for j in range(rows // fr):
            # (assembly, round-2 item 11: the one-read header reads plain / Huffman / class bodies only; a leg whose own
            # knobs send rANS, E8 or R1 frames skips the attempt, so hdr_declined counts real declines only)
            hdr = _gf_header(by, o, fr, T, backward) if CODEC["HDR_ONEREAD"] and not _gf_assembly_leg(backward) else None
            flen = int(by[o:o + 4].clone().view(torch.int32).item()) if hdr is None else hdr["flen"]
            if not 5 <= flen <= by.numel() - o:
                raise ValueError(f"frame length {flen} at offset {o} outside [5, {by.numel() - o}]")
            try:
                outs.append(_decode_frame(by[o:o + flen], fr, T, C, backward, bnd,
                                          None if ids is None else ids[j * fr:(j + 1) * fr], hdr))
            except _DroppedLiftFrame:
                dropped = True
            o += flen
        out = torch.zeros(shape, device=by.device, dtype=dtype) if dropped else torch.cat(outs).to(dtype)
    else:
        out = torch.cat([_decode_frame(by[j * F_:(j + 1) * F_], fr, T, C, backward, bnd)
                         for j in range(rows // fr)]).to(dtype)
    if dropped:
        out._lift_dropped = True
    if frame is not None:
        saved = out.detach()
        if dropped:
            saved._lift_dropped = True
        frame.append(saved)
    return out

def codec_entropy_report() -> list[str]:
    """Ideal (empirical, per-channel static) entropy of the quantised symbols vs the fixed-width bits."""
    lines = []
    for (leg, bits), h in sorted((k, v) for k, v in _CODEC_STATS.items() if k[0] not in ("diag", "zero")):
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


def _lift_zero_gradient(g):
    """Gradient hook on one dropped activation. Its encoder emits a zero reconstruction scale."""
    zero = torch.zeros_like(g)
    zero._lift_dropped = True
    return zero


def _lift_drop_hook(x: Tensor) -> Tensor:
    """Called by _decode (our in-graph decode, outside the compiled graph) on the tensor the FROZEN wire recv line
    returned: a message that unpack dropped gets the zero-gradient hook, on a recompute replay too. The frozen wire
    functions and their names are untouched."""
    if getattr(x, "_lift_dropped", False) and x.requires_grad:
        x.register_hook(_lift_zero_gradient)
    return x


########################################
#           Pipeline stages            #
########################################

FAST_CACHE_DOWN_BLOCKS = [int(n) for n in os.environ.get("FAST_CACHE_DOWN_BLOCKS", "-1").split(",")]
FAST_CACHE_DOWN_RANKS = {int(s) for s in os.environ.get("FAST_CACHE_DOWN_RANKS", "").split(",") if s}
FAST_RETAIN_RANKS = {int(s) for s in os.environ.get("FAST_RETAIN_RANKS", "").split(",") if s}
FAST_RETAIN_TAIL = [int(n) for n in os.environ.get("FAST_RETAIN_TAIL", "1").split(",")]
FAST_RETAIN_OPS = os.environ.get("FAST_RETAIN_OPS", "none").split(",")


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
        self.allow_attn_layouts = _use_attn_layouts(stage_index)
        for layer in self.block.layers:
            layer.attn.allow_attn_layouts = self.allow_attn_layouts
        if (FAST_FP8_QKV or FAST_FP8_ATTN_O) and torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9):
            for layer in self.block.layers:
                a = layer.attn
                a.fp8_qkv = FAST_FP8_QKV and a.q.in_features % 16 == (2*a.q.out_features + a.v.out_features) % 16 == 0
                a.proj.fp8_body = FAST_FP8_ATTN_O and a.proj.in_features % 16 == a.proj.out_features % 16 == 0
                # V lives in the residual stream. Use a wider range than normalized QKV input.
                a.proj.fp8_activation_multiplier = 0.5
        if stage_index in FAST_CACHE_DOWN_RANKS:
            if len(FAST_CACHE_DOWN_BLOCKS) not in (1, num_stages):
                raise ValueError("FAST_CACHE_DOWN_BLOCKS expects one value or one per stage")
            kept = FAST_CACHE_DOWN_BLOCKS[0] if len(FAST_CACHE_DOWN_BLOCKS) == 1 else FAST_CACHE_DOWN_BLOCKS[stage_index]
            nblocks = self.block.loops * len(self.block.layers)
            if not -1 <= kept <= nblocks:
                raise ValueError("FAST_CACHE_DOWN_BLOCKS must be -1 or in [0, number of block applications]")
            self.block.cache_down_start = 0 if kept == -1 else nblocks - kept
        if stage_index in FAST_CACHE_DOWN_RANKS and (self.is_last or not PIPE_RECOMPUTE or stage_index in FAST_RETAIN_RANKS):
            raise ValueError("FAST_CACHE_DOWN_RANKS requires a stage with ordinary whole-stage replay")
        if stage_index in FAST_RETAIN_RANKS:
            if self.is_last or not PIPE_RECOMPUTE:
                raise ValueError("FAST_RETAIN_RANKS selects a recomputed non-head stage")
            if len(FAST_RETAIN_TAIL) not in (1, num_stages):
                raise ValueError("FAST_RETAIN_TAIL expects one value or one value per stage")
            tail = FAST_RETAIN_TAIL[0] if len(FAST_RETAIN_TAIL) == 1 else FAST_RETAIN_TAIL[stage_index]
            if not 0 <= tail <= self.block.loops * len(self.block.layers):
                raise ValueError("FAST_RETAIN_TAIL must be between zero and the number of block applications")
            if len(FAST_RETAIN_OPS) not in (1, num_stages):
                raise ValueError("FAST_RETAIN_OPS expects one value or one value per stage")
            ops = FAST_RETAIN_OPS[0] if len(FAST_RETAIN_OPS) == 1 else FAST_RETAIN_OPS[stage_index]
            if ops not in ("none", "mm", "attn", "both", "attn_down"):
                raise ValueError("FAST_RETAIN_OPS must be none, mm, attn, both or attn_down")
            self.block.retain_context = None if ops == "none" else partial(_retention_contexts, ops)
            self.block.retain_tail = tail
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
                win: Tensor = None, shard_start: Tensor = None, down_cache=None, window_limit=None, cut_latent=False, prepared=None):
        # win: int32 scalar tensor, the attention window of this microbatch (stream attention; a graph input, so the
        #   window warmup recompiles nothing, and every microbatch keeps its own tensor until its backward)
        # ids: this microbatch's token ids read from the loader -- only with PIPE_LOCAL_IDS (stream attention
        # without ids on the wire); otherwise stage 0 has them and later stages decode them from the wire
        if prepared is not None:
            if CODEC_R1_PLUMB or CODEC_FWD_PRED_ON:   # feat/comp-r1: stage 0's cut prefetch, x holds the ids
                _r1_ids("tx", ids if ids is not None else x)
            return self._send_wire(prepared)
        tokens = None
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.embed(x)
            if mcfg["EMBED_RANK"]:
                x = self.tok_up(x)
            x = self.norm1(x)
            x = codec_inject(x, tokens, self.codec)
        else:                            # x is the wire payload and used is its declared byte count
            if CODEC_R1_PLUMB or CODEC_FWD_PRED_ON:   # feat/comp-r1: wire_unpack passes no ids; unpack takes these
                _r1_ids("rx", ids)
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x, tokens = decode(x, self.codec, ids if CODEC_LOCAL_IDS else None)
        if ids is not None:
            tokens = ids
        actx = (stream_attn_ctx(tokens, win, x.size(0) * 1024, shard_start, window_limit, self.allow_attn_layouts)
                if STREAM else None)
        ve = None
        if mcfg["SIDE"] != "none":
            if isinstance(self.side_resid, SideInput):
                x = x + self.side_resid(tokens)            # (twin) + side_s(ids) at the stage entry
            if isinstance(self.side_value, SideInput):
                ve = self.side_value(tokens)               # (twin) added to V of every block of the stage

        x = self.block(x, actx, ve, down_cache)
        if self.is_last:                 # returns the per-microbatch loss scalar
            if FAST_SOFTCAP:
                hn = self.norm2(x)
                if FAST_TRAIN_HEAD_ROWS and torch.is_grad_enabled():
                    if A5["PTR"]:
                        return ptr_loss(self.ptr, hn, None, targets, tokens, x.size(0) if STREAM else 0, None,
                                        shard_start, raw_logits=True, head=(self.proj, FAST_TRAIN_HEAD_ROWS))
                    return training_head_rows(self.proj, hn, targets, rows=FAST_TRAIN_HEAD_ROWS)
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
        if cut_latent:
            return x
        if CODEC_R1_PLUMB or CODEC_FWD_PRED_ON:       # feat/comp-r1: the frozen wire_pack passes no ids; pack takes these
            _r1_ids("tx", tokens)
        return self._send_wire(x)

    def _send_wire(self, x):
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


# TurboSOAP (e602642), applied to the existing SOAP-Muon state. Basis storage remains fp32.
FAST_SOAP_WARM_RESET = _env("FAST_SOAP_WARM_RESET", 0, int)
FAST_SOAP_CHOLQR = _env("FAST_SOAP_CHOLQR", False, bool)
FAST_SOAP_STAGGER = _env("FAST_SOAP_STAGGER", False, bool)
FAST_NS_BATCH = _env("FAST_NS_BATCH", False, bool)
FAST_SOAP_ONE_SIDE = _env("FAST_SOAP_ONE_SIDE", False, bool)
FAST_SOAP_WIDE_EVERY = _env("FAST_SOAP_WIDE_EVERY", 1, int)
assert FAST_SOAP_WARM_RESET == 0 or FAST_SOAP_WARM_RESET >= 2
assert FAST_SOAP_WIDE_EVERY >= 1
_SOAP_VARIANTS = (FAST_SOAP_WARM_RESET or FAST_SOAP_CHOLQR or FAST_SOAP_STAGGER
                  or FAST_SOAP_ONE_SIDE or FAST_SOAP_WIDE_EVERY > 1)


def _soap_mm_bf(a, b):
    a, b = a.bfloat16(), b.bfloat16()
    return torch.mm(a, b, out_dtype=torch.float32) if a.is_cuda else a.float() @ b.float()


def _soap_warm_basis(cov, q):
    # A damped Jacobi step in the current basis followed by two polar NS corrections.
    qb = q.bfloat16()
    b = _soap_mm_bf(qb.T @ cov.bfloat16(), qb)
    b = (b + b.T) * 0.5
    d = b.diagonal()
    scale = d.abs().amax().clamp_min(1e-30)
    diff = (d[:, None] - d[None, :]) / scale
    skew = -0.5 * (b / scale) * diff / (diff.square() + 0.01 ** 2)
    skew = skew * ((0.5 * 2 ** 0.5) / skew.norm().clamp_min(1e-30)).clamp(max=1)
    y = q + _soap_mm_bf(qb, skew)
    for _ in range(2):
        gram = y.T @ y
        gram.diagonal().sub_(1)
        y = y - 0.5 * _soap_mm_bf(y, gram)
    return y


def _soap_cholqr3(z):
    """Shifted then twice unshifted Cholesky QR. Return per-factor validity for Householder fallback."""
    if z.is_cuda:
        precision = torch.backends.cuda.matmul.fp32_precision
        if precision == "none":
            precision = torch.backends.fp32_precision
        if precision == "tf32":
            return z, torch.zeros(z.size(0), dtype=torch.bool, device=z.device)
    eye = torch.eye(z.size(-1), device=z.device, dtype=z.dtype)
    gram = z.mT @ z
    v = torch.ones_like(z[:, :, :1]) / z.size(-1) ** 0.5
    for _ in range(8):
        v = gram @ v
        v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    shift = (v.mT @ (gram @ v)).clamp_min(0) * 1e-6
    gram = gram + shift * eye
    x = z
    valid = torch.ones(z.size(0), dtype=torch.bool, device=z.device)
    for i in range(3):
        if i:
            gram = x.mT @ x
        r, info = torch.linalg.cholesky_ex(gram, upper=True)
        valid = valid & (info == 0)
        r = torch.where(valid[:, None, None], r, eye)
        x = torch.linalg.solve_triangular(r, x, upper=True, left=False)
    # Orthonormality alone misses rotations of ill-conditioned column subspaces.
    # Test orthogonality AND the lower part of QᵀZ, columnwise, before using this basis.
    orth = (x.mT @ x - eye).square().sum(dim=(-1, -2)) / z.size(-1)
    rz = x.mT @ z
    below = rz.tril(-1).norm(dim=-2) / z.norm(dim=-2).clamp_min(1e-30)
    return x, valid & (orth < 1e-8) & (below.amax(-1) < 1e-3)


def _soap_finish_chol(pending):
    if pending:
        z = torch.stack([item[2] for item in pending])
        q, valid = _soap_cholqr3(z)
        for i, ((st, key, original), ok) in enumerate(zip(pending, valid.tolist())):
            st[key] = q[i].contiguous() if ok else torch.linalg.qr(original)[0].contiguous()
            st["chol_calls"] = st.get("chol_calls", 0) + 1
            st["chol_fallbacks"] = st.get("chol_fallbacks", 0) + int(not ok)


def _soap_refresh_due(st, period):
    period = max(1, math.ceil(period))
    first = "basis_events" not in st
    phase = st.get("soap_phase", 0) % period if FAST_SOAP_STAGGER and first else 0
    return st.get("cnt", 0) >= period - phase


def _soap_variant_refresh(st, period, beta, pending):
    if not _soap_refresh_due(st, period):
        return
    cnt = st["cnt"]
    sides = [side for side in ("L", "R") if "S" + side in st]
    for side in sides:
        avg = st["S" + side] / cnt
        if side in st:
            st[side].lerp_(avg, 1 - beta)
        else:
            st[side] = avg
        st["S" + side].zero_()
    st["cnt"] = 0
    st["basis_events"] = st.get("basis_events", 0) + 1
    if "V" not in st:
        if st[sides[0]].trace().item() <= 0:
            return
        for side in sides:
            try:
                q = torch.linalg.eigh(st[side])[1]
            except torch.linalg.LinAlgError:
                q = torch.linalg.eigh(st[side].double())[1]
            st["Q" + side] = q.flip(-1).float().contiguous()
        shape = st["soap_shape"] if "soap_shape" in st else (st["L"].size(0), st["R"].size(0))
        st["V"] = st[sides[0]].new_zeros(shape)
        st["basis_events"] = 1  # a zero-gradient cold start may have delayed initialization
        return
    for side in sides:
        key = "Q" + side
        cov, q = st[side], st[key]
        if cov.size(0) == 3456 and (st["basis_events"] - 1) % FAST_SOAP_WIDE_EVERY:
            continue
        count_key = "basis_count_" + side
        count = st.get(count_key, 0) + 1
        st[count_key] = count
        if FAST_SOAP_WARM_RESET and count % FAST_SOAP_WARM_RESET:
            st[key] = _soap_warm_basis(cov, q)
            continue
        z = _soap_mm_bf(cov, q) if FAST_SOAP_BF16 else cov @ q
        order = (q * z).sum(0).argsort(descending=True)
        z = z.index_select(1, order)
        st["V"] = st["V"].index_select(0 if side == "L" else 1, order)
        if FAST_SOAP_CHOLQR and cov.size(0) == 768:
            pending.append((st, key, z))
        else:
            st[key] = torch.linalg.qr(z)[0].contiguous()


def _soap_flush_variants(items):
    items = [item for item in items if _soap_refresh_due(item[0], item[1])]
    if not items:
        return
    st = items[0][0]
    stat = st["SL"] if "SL" in st else st["SR"]
    if FAST_SOAP_STREAMS <= 1 or len(items) == 1 or not stat.is_cuda:
        pending = []
        for state, period, beta in items:
            _soap_variant_refresh(state, period, beta, pending)
        _soap_finish_chol(pending)
        return
    device = stat.device
    current = torch.cuda.current_stream(device)
    if device not in _SOAP_STREAMS:
        _SOAP_STREAMS[device] = [torch.cuda.Stream(device=device) for _ in range(FAST_SOAP_STREAMS)]
    workers = _SOAP_STREAMS[device][:len(items)]
    pending = [[] for _ in workers]
    for worker in workers:
        worker.wait_stream(current)
    for i, (state, period, beta) in enumerate(items):
        j = i % len(workers)
        worker = workers[j]
        with torch.cuda.stream(worker):
            for key in ("QL", "QR", "V"):
                if key in state:
                    state[key].record_stream(worker)
            _soap_variant_refresh(state, period, beta, pending[j])
    for worker, batch in zip(workers, pending):
        with torch.cuda.stream(worker):
            _soap_finish_chol(batch)
        current.wait_stream(worker)


def soap_accumulate(st, g: Tensor):
    """Kronecker statistics of the raw gradient, summed until the next eigenbasis refresh."""
    g = g.float()
    if FAST_SOAP_ONE_SIDE and tuple(g.shape) in ((3456, 768), (768, 3456)):
        side = "L" if g.size(0) == 768 else "R"
        key = "S" + side
        if key not in st:
            st["soap_shape"] = tuple(g.shape)
            st["one_side"] = side
            st[key] = g.new_zeros(768, 768)
            st["cnt"] = 0
        a = g if side == "L" else g.T
        st[key].addmm_(a, a.T)
        st["cnt"] += 1
        return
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
    if FAST_SOAP_ONE_SIDE and "one_side" in st:
        side = st["one_side"]
        key = "Q" + side
        if key not in st:
            return U
        q, uf = st[key], U.float()
        mm = _soap_mm_bf if FAST_SOAP_BF16_PRECOND else torch.mm
        proj = mm(q.T, uf) if side == "L" else mm(uf, q)
        st["V"].mul_(beta2).addcmul_(proj, proj, value=1 - beta2)
        white = proj / st["V"].clamp_min(1e-16).sqrt()
        out = mm(q, white) if side == "L" else mm(white, q.T)
        return out * (uf.norm() / out.norm().clamp_min(1e-30))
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
    if _SOAP_VARIANTS:
        pending = []
        _soap_variant_refresh(st, period, beta_s, pending)
        _soap_finish_chol(pending)
        return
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
    if _SOAP_VARIANTS:
        batch = SOAP_DEFERRED[:k]
        del SOAP_DEFERRED[:k]
        _soap_flush_variants(batch)
        return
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

def _ns_by_shape(updates):
    # Each matrix keeps its own Frobenius normalization in the batched iteration.
    groups = {}
    for index, update in enumerate(updates):
        groups.setdefault((update.device, update.dtype, update.shape), []).append(index)
    results = [None] * len(updates)
    for indices in groups.values():
        if len(indices) == 1:
            index = indices[0]
            results[index] = _ns(updates[index])
        else:
            values = _ns(torch.stack([updates[index] for index in indices])).unbind()
            for index, value in zip(indices, values):
                results[index] = value
    return results


@torch.no_grad()
def muon_plus_step(opt: "Muon"):
    """(twin muon_plus_step without sharding / batching / NorMuon / norm controls) Muon with optional SOAP
    preconditioning; mu read per group every step (eager momentum, compiled NS)."""
    P = opt.plus
    if P["soap"]:   # the previous update's refreshes must be done before this update accumulates; a non-SOAP
        soap_flush_deferred()   # plus step (the codec's Muon, stepped right after) must not drain the queue
    items = [(p, g) for g in opt.param_groups for p in g["params"] if p.grad is not None]
    if FAST_SOAP_STAGGER and P["soap"] and not getattr(opt, "_soap_phased", False):
        for index, param in enumerate(p for g in opt.param_groups for p in g["params"]):
            opt.state[param]["soap_phase"] = index
        opt._soap_phased = True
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
    Os = _ns_by_shape(Us) if FAST_NS_BATCH else [_ns(U) for U in Us]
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
FAST_CUT_ADVANCE = _env("FAST_CUT_ADVANCE", False, bool)
FAST_CUT_R0_LOOKAHEAD = _env("FAST_CUT_R0_LOOKAHEAD", False, bool)
FAST_CUT_FWD_PREFETCH = _env("FAST_CUT_FWD_PREFETCH", False, bool)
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
# feat/comp-r1: the id means need the microbatch's token ids at both ends of every forward boundary; feat/comp-tables:
# a table predictor always does (the start-up predictor here, every scheduled phase after the MBSW plan is parsed)
_ids_missing = codec_pred_ids_missing([CODEC["FWD_PRED"]] if CODEC_ON else [], CODEC["FWD_PRED_MEANS"],
                                      CODEC_IDS_ON_WIRE or PIPE_LOCAL_IDS)
if PIPE_NGRAM_HEAD:
    unknown = sorted(k for k in os.environ if k.startswith("PIPE_NGRAM_") and k != "PIPE_NGRAM_HEAD")
    if unknown:
        raise ValueError(f"PIPE_NGRAM_HEAD implements the fixed decoupled trigram recipe; unknown options: {unknown}")
    if not A5["PTR"] or not PIPE_LOCAL_IDS:
        raise ValueError("PIPE_NGRAM_HEAD requires PTR=1 and locally loaded ids on the last rank")
    if FAST_TRAIN_HEAD_ROWS and not FAST_TRAIN_HEAD_DIRECT:
        raise ValueError("PIPE_NGRAM_HEAD with a chunked training head requires FAST_TRAIN_HEAD_DIRECT=1")
    if FAST_VAL_PTR_BAND_STEPS:
        raise ValueError("PIPE_NGRAM_HEAD does not implement alternate-band mixture diagnostics")
    if (int(PIPE_W.split(",")[-1]) if PIPE_W else 1 + PIPE_EXTRA) != 1 or PIPE_K > 2:
        raise ValueError("PIPE_NGRAM_HEAD needs last-stage depth 1 and PIPE_K <= 2 for one F/B per update")
if _ids_missing:
    raise ValueError(f"CODEC_FWD_PRED={_ids_missing[0]} needs token ids on every stage: CODEC_IDS=local "
                     f"(PIPE_LOCAL_IDS) or ids on the wire")
PIPE_TIMING_DETAIL = os.environ.get("TIMING_DETAIL", "0") == "1"   # synchronize around timed regions
PIPE_ACCUM_MB = int(os.environ.get("PIPE_ACCUM_MB", "0"))           # >0: optimizer window of A microbatches
assert PIPE_ACCUM_MB >= 0 and not (PIPE_ACCUM_MB and PIPE_UPDATE == "mb"), "PIPE_ACCUM_MB needs PIPE_UPDATE=tick"
PIPE_PIPETEMPO = _env("PIPE_PIPETEMPO", 0, int)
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

# ---- feat/pipe-mbswitch: a schedule of message geometries within one run (twin MBSW_SCHEDULE, feat/twin-mbswitch
#      @106f043, same syntax and semantics; notes/pipe_mbswitch.md). Off unless PIPE_MBSW_SCHEDULE is set.
#   PIPE_MBSW_SCHEDULE = "r0@0,r1@t1:tok:tok,..."   r0 = PIPE_MB_ROWS; tokens capN (windows min(N, max(1, lag_s))),
#     ptN (PipeTempo floor N), lr=X (Muon base LR), mu=P (Muon mu -> mu**P). Phase i > 0 defaults: rows == r0 ->
#     phase 0's recipe; rows in MBSW_PRESETS -> that preset; else phase 0's recipe with only the rows changed.
#   PIPE_MBSW_<KNOB>_<i> (KNOB in MBSW_PHASE_KNOBS, twin names) override phase i >= 1; COMP_STAGES=none = no EF.
#   PIPE_MBSW_PARTIAL apply | drop: open optimizer windows at the drained switch (one short step, LR x sqrt(k/A)).
#   PIPE_MBSW_NONVAL 1: a switch tick need not be a val tick (drained there without a val).
#   PIPE_MBSW_TRACE <dir>: one JSON line per optimizer step per rank (applied hparams; diagnostic).
#   Every switch is a drained cut at a phase message boundary; the new phase's clock starts at 0 on that tick.
PIPE_MBSW_SCHEDULE = os.environ.get("PIPE_MBSW_SCHEDULE", "")
MBSW_ON = bool(PIPE_MBSW_SCHEDULE)
if PIPE_NGRAM_HEAD and not MBSW_ON:
    raise ValueError("PIPE_NGRAM_HEAD needs PIPE_MBSW_SCHEDULE for pre-clock stage and optimizer rehearsal "
                     "(one geometry: <PIPE_MB_ROWS>@0)")
MBSW_PARTIAL = os.environ.get("PIPE_MBSW_PARTIAL", "apply")
MBSW_NONVAL = _env("PIPE_MBSW_NONVAL", False, bool)
MBSW_TRACE = os.environ.get("PIPE_MBSW_TRACE", "")
MBSW_ROWCHECK = _env("PIPE_MBSW_ROWCHECK", False, bool)   # row checksums at every val (debug; costs ~0.3 ms/tick)
# Per-phase knob whitelist: name -> parser of its PIPE_MBSW_<KNOB>_<i> value. Each knob is installed by
# mbsw_install (_MBSW_SETTERS). To make another knob per-phase (e.g. a codec option that only pays off in the
# wire-bound phase), add it here and a setter there that assigns what the from-start code reads; anything
# compiled must then also be covered by the pre-warm (it re-installs each phase before compiling it).
MBSW_PHASE_KNOBS = dict(ACCUM_MB=int, ACCUM_MB_STAGES=lambda v: [int(x) for x in v.split(",")], PIPETEMPO=int,
                        LR_MUON=float, COMP_STAGES=str, MU_POWER=float, FWD_BITS=str)
def _mbsw_bool(v: str) -> bool:
    """PIPE_MBSW_<bool knob>_<i>: exactly 0 or 1 (confirmation review item 4: 2 / -1 no longer become True)."""
    if str(v).strip() not in ("0", "1"):
        raise ValueError(f"PIPE_MBSW boolean knob value {v!r}: 0 or 1")
    return str(v).strip() == "1"


# assembly: the byte savers and gpufuse's knobs are per-phase codec knobs (PIPE_MBSW_ANS_1=both, ...); frames say how to
# decode them, so they may differ between phases (the layout knobs may not: codec_phase_refresh refuses)
_MBSW_CODEC_KNOBS = dict(FWD_BITS=str, ANS=str, FWD_LATTICE=str, BWD_LATTICE=str, FWD_PRED=str, BWD_CLIP=str,
                         FWD_LIFT_S2ROWS=str,       # feat/comp-lift (run-time kernel arguments: no compile)
                         FWD_LIFT_NMIN=lambda v: int(v),
                         FWD_LIFT_FMIN=lambda v: int(v),
                         ENC_FOLD=lambda v: _mbsw_bool(v), DEC_FUSE=lambda v: _mbsw_bool(v),
                         REPLAY_ENC=lambda v: _mbsw_bool(v), HDR_ONEREAD=lambda v: _mbsw_bool(v))
MBSW_PHASE_KNOBS.update(_MBSW_CODEC_KNOBS)
# A phase that differs from all earlier ones in these is pre-warmed. Any future per-phase knob that changes compiled
# code, Triton specialisations or lazily built tables (e.g. a codec layout / frame option) MUST be added here.
MBSW_COMPILE_KNOBS = ("rows", "FWD_BITS", "ANS", "FWD_LATTICE", "BWD_LATTICE", "FWD_PRED", "ENC_FOLD", "DEC_FUSE",
                      "REPLAY_ENC", "HDR_ONEREAD")   # (assembly: its codec knobs build kernels / tables per phase)
MBSW_PRESETS = {256: "cap6:lr=0.0125"}   # the 256-row recipe timed on H100 (windows 6,6,6,6,6,4,2,1), as the twin
MBSW_STATE = dict(mu_pow=1.0, phase=0)   # read by set_hparams / the trace; set at each switch
assert MBSW_PARTIAL in ("apply", "drop"), MBSW_PARTIAL
_mbsw_rows = [int(e.split(":")[0].split("@")[0]) for e in PIPE_MBSW_SCHEDULE.split(",")] if MBSW_ON else []
MBSW_CROSS = any(ROWS_PER_TICK % r for r in _mbsw_rows)   # some phase runs the cross-tick path
MBSW_ADVANCE = MBSW_ON and FAST_CUT_ADVANCE                # some phase may run the timed cut advance
if MBSW_ON:
    # a multi-phase run is timed to the end (FULL): the template's editable stop line must be deleted (WAN_RUN_TO_END=1)
    assert WAN_MODE != "on" or "            if steady_found: break" not in code.split("\n"), \
        "PIPE_MBSW_SCHEDULE with WAN_MODE=on: run the file without `if steady_found: break` (run_pipe.sh WAN_RUN_TO_END=1)"
    assert PIPE_UPDATE == "tick" and PIPE_VAL == "cut" and not PIPE_FLUSH and ocfg["WP_C"] == 0, \
        "PIPE_MBSW_SCHEDULE needs PIPE_UPDATE=tick, PIPE_VAL=cut, PIPE_FLUSH=0 and WP_C=0"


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


class TailEMA:
    """Average the current optimizer masters once per tick. The input lookup stays at its current value."""
    def __init__(self, masters, input_lookup, start, horizon, mix):
        if start < 1 or horizon < 1 or not 0 <= mix <= 1:
            raise ValueError("TAIL_EMA requires start >= 1, horizon >= 1 and mix in [0, 1]")
        self.masters = masters
        self.input_lookup = input_lookup
        self.start = start
        self.alpha = 1 / horizon
        self.mix = mix
        self.averages = None

    @torch.no_grad()
    def update(self, tick):
        if tick < self.start:
            return
        if self.averages is None:
            self.averages = {p: p.detach().to(torch.promote_types(p.dtype, torch.float32), copy=True)
                             for p in self.masters if p is not self.input_lookup}
        else:
            for p, avg in self.averages.items():
                avg.lerp_(p.to(avg.dtype), self.alpha)

    @torch.no_grad()
    def readout(self, raw):
        # Optimizers and pending training microbatches keep their own parameter objects.
        return [v if p is self.input_lookup else
                nn.Parameter(p.to(self.averages[p].dtype).lerp(self.averages[p], self.mix).to(p.dtype),
                             requires_grad=p.requires_grad)
                for p, v in zip(self.masters, raw)]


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
        self.alphas = alphas                              # feat/pipe-mbswitch: every stage's (plan / applied lines)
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


def make_optimizer_update(optimizers, masters, train_steps: int, M: float, rank=0, clock=None, t0=0):
    """The per-stage LR / mu schedule and the update called at (tick, apply clock c).
    Clock-indexed updates use the start of the applied window; progress past the end is clamped to one.
    feat/pipe-mbswitch: t0 = tick at which this message geometry started (its clock c restarts at 0 there; the
    schedule keeps running on the global tick: progress += t0 / train_steps, twin mb_t0)."""
    clock = clock or OptimizerClock(M, NUM_STAGES)
    A = clock.windows[rank]
    lr_mult = clock.lr_mult[rank]

    def set_hparams(step, cooldown_frac=0.7, progress=None, mu_progress=None, mult_scale=1.0):
        if progress is None:
            progress = step / train_steps
            assert 0 <= progress < 1
        else:             # (twin apply_schedule) indexed by the window's apply clock
            assert progress >= 0
            progress = min(progress, 1.0)
            step = progress * train_steps
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        mu = muon_mu_at(step if mu_progress is None else min(mu_progress, 1.0) * train_steps)
        if MBSW_STATE["mu_pow"] != 1.0:   # feat/pipe-mbswitch: phase token mu=P (twin MBSW_STATE mu_pow)
            mu = mu ** MBSW_STATE["mu_pow"]
        mult = lr_mult if mult_scale == 1.0 else lr_mult * mult_scale   # (twin) one factor: STAGE_LR_MULT * sqrt(k/A)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta * PIPE_LR_SCALE
                if mult != 1.0:
                    group["lr"] *= mult
                if MUON_PLUS and "mu" in group:   # (twin apply_schedule) mu read per group by the plus step
                    group["mu"] = mu
        if MBSW_TRACE:
            optimizer_update.applied = dict(pt=step, mpt=step if mu_progress is None else min(mu_progress, 1.0) *
                                            train_steps, mu=mu, mult=mult, eta=eta, lrs=[
                [g["lr"] for g in opt.param_groups] for opt in optimizers], ilr=[
                [g["initial_lr"] for g in opt.param_groups] for opt in optimizers], rf=[
                opt.plus["soap_refresh"] for opt in optimizers if getattr(opt, "plus", None) is not None])

    def optimizer_update(tick, c, mu_k=None, mult_scale=1.0):
        """mu_k / mult_scale (feat/pipe-mbswitch drained switch only): the window of the stage the twin's drain
        lists first (shared mu) and the partial-window LR factor sqrt(k/A)."""
        if not getattr(optimizer_update, "checked", False):
            for p in masters:
                assert p.grad is not None, "a stage parameter received no gradient"
            optimizer_update.checked = True
        if PIPE_CLOCK_HPARAMS:   # twin do_update: progress = (c + 1 - K) / (M * train_steps)
            mu_progress = None
            if PIPE_STAGE_WINDOWS and MUON_PLUS:
                mu_progress = (c + 1 - (mu_k or clock.first_due_window(c))) / (M * train_steps)
            if t0 and mu_progress is not None:   # feat/pipe-mbswitch: (twin) + mb_t0
                mu_progress += t0 / train_steps
            set_hparams(None, progress=(c + 1 - A) / (M * train_steps) + (t0 / train_steps if t0 else 0.0),
                        mu_progress=mu_progress, mult_scale=mult_scale)
        else:
            set_hparams(tick)
        for opt in optimizers:
            opt.step()
        for p in masters:
            p.grad = None

    optimizer_update.A, optimizer_update.lr_mult, optimizer_update.t0 = A, lr_mult, t0
    return set_hparams, optimizer_update


def codec_retract_params(optimizers) -> list:
    """The codec encoders that CodecMuon retracts; StageComp re-retracts them after EF (twin)."""
    return [p for opt in optimizers for p in getattr(opt, "retract", ())]


# ---------------------------------------------------------------- feat/pipe-mbswitch: phases
# A phase is a dict of the knobs a switch may change (twin MBSW_PHASE_KNOBS in this file's names): rows
# (PIPE_MB_ROWS), ACCUM_MB, ACCUM_MB_STAGES, PIPETEMPO, LR_MUON (PIPE_LR_MUON), COMP_STAGES, MU_POWER. A phase is
# installed by assigning the module globals that the from-start code reads (mbsw_install), so every per-phase
# object is then built by the same constructors as at startup (OptimizerClock, StageComp, make_optimizer_update,
# muon_plus_options, message_geometry). Depths / lags (PIPE_K, PIPE_EXTRA, PIPE_W) are the same in every phase.
_MBSW_WIN = ("ACCUM_MB", "ACCUM_MB_STAGES", "PIPETEMPO")


def mbsw_phase_now() -> dict:
    """The installed phase knobs (at startup: the run's own recipe = phase 0)."""
    return dict(rows=PIPE_MB_ROWS, ACCUM_MB=PIPE_ACCUM_MB, ACCUM_MB_STAGES=list(PIPE_ACCUM_MB_STAGES),
                PIPETEMPO=PIPE_PIPETEMPO, LR_MUON=PIPE_LR_MUON, COMP_STAGES=MBSW_STATE.get("comp", ocfg["COMP_STAGES"]),
                MU_POWER=MBSW_STATE["mu_pow"], **{k: CODEC[k] for k in _MBSW_CODEC_KNOBS})


def mbsw_parse(spec: str) -> list:
    """[(start tick, phase dict), ...], phase 0 = the run's recipe (twin mbsw_parse + mbsw_phase_cfg)."""
    assert set(_MBSW_SETTERS) == set(MBSW_PHASE_KNOBS), "every per-phase knob needs a setter"
    p0 = mbsw_phase_now()
    lags = OptimizerClock(1, NUM_STAGES).lags
    phases = []
    for i, ent in enumerate(spec.split(",")):
        head, *toks = ent.strip().split(":")
        r, t = (int(v) for v in head.split("@"))
        if i == 0:
            assert t == 0 and not toks and r == p0["rows"] > 0, \
                "PIPE_MBSW_SCHEDULE: the first entry is the base recipe '<PIPE_MB_ROWS>@0' (PIPE_MB_ROWS must be set)"
            phases.append((0, p0))
            continue
        if not toks and r in MBSW_PRESETS and r != p0["rows"]:
            toks = MBSW_PRESETS[r].split(":")
        elif (toks and r in MBSW_PRESETS and r != p0["rows"]
              and not any(tk.startswith(("cap", "pt")) for tk in toks)):   # twin syntax: tokens replace the preset
            print(f"MBSW WARNING: phase {i} ({ent!r}) has tokens but no capN / ptN: the {r}-row preset "
                  f"{MBSW_PRESETS[r]!r} is NOT applied, phase 0's windows are kept", flush=True)
        ov = {}
        for tk in toks:
            if tk.startswith("cap"):
                ov.update(_cap=int(tk[3:]), ACCUM_MB=0, PIPETEMPO=0)
            elif tk.startswith("pt"):
                ov.update(PIPETEMPO=int(tk[2:]), ACCUM_MB=0, ACCUM_MB_STAGES=[])
            elif tk.startswith("lr="):
                ov["LR_MUON"] = float(tk[3:])
            elif tk.startswith("mu="):
                ov["MU_POWER"] = float(tk[3:])
            else:
                raise AssertionError(f"PIPE_MBSW_SCHEDULE: unknown token {tk!r} in {ent!r}")
        env = {k: os.environ.get(f"PIPE_MBSW_{k}_{i}") for k in MBSW_PHASE_KNOBS}
        env = {k: MBSW_PHASE_KNOBS[k](v) for k, v in env.items() if v not in (None, "")}
        if any(k in env for k in _MBSW_WIN):   # an explicit window knob replaces the window spec as a unit
            ov.pop("_cap", None)
            ov.update(ACCUM_MB=0, ACCUM_MB_STAGES=[], PIPETEMPO=0)
        ov.update(env)
        ph = dict(p0, rows=r, MU_POWER=1.0)
        ph.update(ov)
        if "_cap" in ph:   # capN: per-stage windows min(N, max(1, lag_s))
            cap = ph.pop("_cap")
            ph["ACCUM_MB_STAGES"] = [min(cap, max(1, lag)) for lag in lags]
        phases.append((t, ph))
    assert all(a[0] < b[0] for a, b in zip(phases, phases[1:])), "PIPE_MBSW_SCHEDULE: ticks must increase"
    stray = [k for k in os.environ if k.startswith("PIPE_MBSW_") and k.rsplit("_", 1)[-1].isdigit()
             and (k.rsplit("_", 1)[0][len("PIPE_MBSW_"):] not in MBSW_PHASE_KNOBS
                  or not 1 <= int(k.rsplit("_", 1)[1]) < len(phases))]
    assert not stray, (f"PIPE_MBSW_<KNOB>_<i> names no phase / knob (phases 1..{len(phases) - 1}, knobs "
                       f"{list(MBSW_PHASE_KNOBS)}): {stray}")
    assert all(ph["MU_POWER"] > 0 for _, ph in phases), "PIPE_MBSW_SCHEDULE: mu=P needs P > 0"
    return phases


def _mbsw_set(**kw):
    globals().update(kw)


def _mbsw_set_comp(v):
    MBSW_STATE["comp"] = v
    ocfg["COMP_STAGES"] = "-1" if v == "none" else v   # -1: no stage


def _mbsw_set_fwd_bits(v):   # CODEC_FWD_BITS (read lazily by _bits_entries). Assignment only (assembly): the
    CODEC["FWD_BITS"] = v    # refusals run once against the whole installed phase (mbsw_install -> codec_phase_refresh)


_MBSW_SETTERS = dict(   # knob of MBSW_PHASE_KNOBS -> install (the global / dict entry the from-start code reads)
    ACCUM_MB=lambda v: _mbsw_set(PIPE_ACCUM_MB=v), ACCUM_MB_STAGES=lambda v: _mbsw_set(PIPE_ACCUM_MB_STAGES=list(v)),
    PIPETEMPO=lambda v: _mbsw_set(PIPE_PIPETEMPO=v), LR_MUON=lambda v: _mbsw_set(PIPE_LR_MUON=v),
    COMP_STAGES=_mbsw_set_comp, MU_POWER=lambda v: MBSW_STATE.__setitem__("mu_pow", v),
    FWD_BITS=_mbsw_set_fwd_bits,
    **{k: (lambda v, k=k: CODEC.__setitem__(k, v)) for k in _MBSW_CODEC_KNOBS if k != "FWD_BITS"})


def mbsw_install(ph: dict):
    """Assign the module globals of a phase (the from-start code paths then build that phase's objects)."""
    global PIPE_MB_ROWS, CROSS_TICK, PIPE_STAGE_WINDOWS, mbs, n_microbatches
    PIPE_MB_ROWS = ph["rows"]
    CROSS_TICK = bool(PIPE_MB_ROWS and ROWS_PER_TICK % PIPE_MB_ROWS)
    for k in MBSW_PHASE_KNOBS:
        _MBSW_SETTERS[k](ph[k])
    PIPE_STAGE_WINDOWS = bool(PIPE_PIPETEMPO or PIPE_ACCUM_MB_STAGES)   # derived, as at startup
    mbs, n_microbatches = message_geometry()
    # as at startup (Setup: CODEC["MSG_ROWS"] = CODEC["FRAME_ROWS"] or mbs): the codec frame follows the message.
    # Left at the old size, a 256-row message would be cut into gcd(256, 160) = 32-row frames (more bytes, other
    # KLT / step statistics, no error); mbsw_check_phase asserts the frame of every phase.
    CODEC["MSG_ROWS"] = CODEC["FRAME_ROWS"] or mbs
    codec_phase_refresh("MBSW phase install")   # assembly: once, after every setter of the phase


def mbsw_codec_line() -> str:
    """Codec frame geometry of the installed phase (frame rows, frames per message, message capacities)."""
    fr = _frame_rows(mbs)
    cap = f", capacity fwd {codec_message_bytes(mbs, False)} B bwd {codec_message_bytes(mbs, True)} B" if CODEC_ON else ""
    return (f"rows/message {mbs}, codec MSG_ROWS {CODEC['MSG_ROWS']}, frame rows {fr}, frames/message {mbs // fr}, "
            f"FWD_BITS {CODEC['FWD_BITS']}{cap}")


def mbsw_check_phase(ph: dict):
    """The startup asserts of the window / message knobs, for an installed phase."""
    r = PIPE_MB_ROWS
    assert 16 <= r <= ROWS_PER_TICK and r % 16 == 0, f"MBSW: rows per message {r}"
    assert PIPE_PIPETEMPO >= 0 and not (PIPE_PIPETEMPO and PIPE_ACCUM_MB_STAGES), ph
    assert not PIPE_ACCUM_MB_STAGES or (len(PIPE_ACCUM_MB_STAGES) == NUM_STAGES and min(PIPE_ACCUM_MB_STAGES) > 0), ph
    assert PIPE_STAGE_WINDOWS or PIPE_ACCUM_MB > 0, "MBSW: every phase needs a window spec (ACCUM_MB / windows / pt)"
    assert not CODEC["FRAME_ROWS"] or r % CODEC["FRAME_ROWS"] == 0, (r, CODEC["FRAME_ROWS"])
    assert CODEC["MSG_ROWS"] == (CODEC["FRAME_ROWS"] or r) and (CODEC["FRAME_ROWS"] or _frame_rows(r) == r), \
        ("MBSW: the codec frame must follow the message", r, CODEC["MSG_ROWS"], CODEC["FRAME_ROWS"])
    assert ph["COMP_STAGES"] == "none" or not ph["COMP_STAGES"] or all(
        0 <= int(x) < NUM_STAGES for x in ph["COMP_STAGES"].split(",")), ph["COMP_STAGES"]


def mbsw_geometry() -> dict:
    """Twin `MBSW plan` content of the installed phase, from the objects the from-start code builds."""
    clock = OptimizerClock(n_microbatches, NUM_STAGES)
    alphas = StageComp([], 0, clock.delays).alphas
    return dict(mb_rows=mbs, windows_mb=list(clock.windows), lags_mb=list(clock.lags), stage_lr_mult=list(clock.lr_mult),
                delays=[int(d) if d == int(d) else round(d, 4) for d in clock.delays], ef_alpha=list(alphas),
                LR_MUON=PIPE_LR_MUON, mu_power=MBSW_STATE["mu_pow"],
                soap_refresh=muon_plus_options(clock.updates_per_tick)["soap_refresh"] if MUON_PLUS else None,
                **mbsw_cut_flags())


def mbsw_cut_flags() -> dict:
    """Per rank, the cut lookahead / timed cut advance the installed phase enables: the schedule's own predicates
    (ContinuousSchedule._cut_lookahead_ok / _cut_advance_ok) on each rank's attributes."""
    out = dict(cut_lookahead=[], cut_advance=[])
    for r in range(NUM_STAGES):
        ns = types.SimpleNamespace(r=r, P=NUM_STAGES, M=n_microbatches, recompute=(
            PIPE_RECOMPUTE and r < NUM_STAGES - 1 and r not in FAST_RETAIN_RANKS))
        out["cut_lookahead"].append(bool(ContinuousSchedule._cut_lookahead_ok(ns)))
        out["cut_advance"].append(bool(ContinuousSchedule._cut_advance_ok(ns)))
    return out


MBSW_TWIN_KEYS = ("mb_rows", "windows_mb", "lags_mb", "stage_lr_mult", "delays", "ef_alpha", "LR_MUON", "mu_power")


def mbsw_plan_text(geo: dict) -> str:
    """The twin's `MBSW plan` content (same keys), then the pipeline-only keys."""
    return json.dumps({k: geo[k] for k in MBSW_TWIN_KEYS}) + "".join(
        f" {k}={v}" for k, v in geo.items() if k not in MBSW_TWIN_KEYS)


def mbsw_boundary_ok(t0: int, t1: int, rows: int) -> bool:
    """(twin) a phase of `rows`-row messages started at tick t0 can be drained at tick t1 iff t1 is one of its
    message boundaries."""
    return (t1 - t0) * ROWS_PER_TICK % rows == 0


def mbsw_drain_counts(n: int, clock) -> list:
    """Per stage, the optimizer steps a drained cut after n phase messages still has to run: closed windows whose
    apply clock (g+1)A-1+L lies at or past the cut, plus the open window (PIPE_MBSW_PARTIAL=apply). The twin's
    drain applies them in rounds, all stages with something pending together; round j reads the shared mu at the
    window of the first stage still pending (twin due[0])."""
    out = []
    for A, L in zip(clock.windows, clock.lags):
        closed = n // A - (max(0, n - L) // A)
        out.append(closed + int(bool(n % A) and MBSW_PARTIAL == "apply"))
    return out


def mbsw_apply_phase(ph, t0, schedule, optimizers, optimizer2, masters, train_steps, stage_args, transport,
                     wire_shape, on_update=None):
    """Install phase `ph` on a drained schedule at tick t0: globals, clock, SOAP refresh period, Muon base LR
    (optimizer2's groups), the update closure (or `on_update`), the schedule / stage shapes (stage_args() -> the
    (input, output) example tensors), the link communicators for the new payload (wire_shape() -> its shape)."""
    if on_update is None:
        schedule.mbsw_assert_drained()   # under the old geometry
    mbsw_install(ph)
    mbsw_check_phase(ph)
    clock = OptimizerClock(n_microbatches, schedule.P)
    if MUON_PLUS:      # (twin mbsw_reconfigure) the plus step's SOAP refresh period follows updates per tick
        for opt in optimizers:
            if isinstance(opt, Muon) and getattr(opt, "plus", None) is not None:
                opt.plus["soap_refresh"] = muon_plus_options(clock.updates_per_tick)["soap_refresh"]
    for group in optimizer2.param_groups:   # the model's Muon: this phase's base LR (Adam / codec LRs unchanged)
        group["initial_lr"] = PIPE_LR_MUON
    set_h, update = make_optimizer_update(optimizers, masters, train_steps, n_microbatches, schedule.r, clock, t0=t0)
    schedule.mbsw_reconfigure(clock, on_update or update, t0, *stage_args())
    if transport is not None and MBSW_STATE.get("prewarm"):
        # before the clock only (pre-warm): connects every link at the new payload. At a switch nothing may cross a
        # link except metered training messages, and the communicators are already connected at this size.
        transport.warmup(schedule.r, schedule.P, wire_shape(), schedule.stage.device)
    return clock, set_h, update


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


def val_message_stride():
    return mbs - min(val_ctx_rows(), mbs // 2) if STREAM else mbs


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
    S = val_message_stride()
    ctx = mbs - S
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


class CutForwardReceive:
    """Move the one real retrieval earlier; forward_one_chunk consumes the same sanitized tensors.

    The model and optimizer never run on this message until its normal forward. Validation has a
    separate slot and still calls the unmodified retrieval for every validation message.
    """
    def __init__(self, stage):
        self.retrieve = stage._retrieve_recv_activations
        self.message = self.slot = self.tensors = None
        stage._retrieve_recv_activations = self.consume

    def park(self, message, slot):
        assert self.message is None
        self.tensors = self.retrieve(slot)   # normal frozen bill, tail zeroing and arrival wait
        self.message, self.slot = message, slot

    def consume(self, slot):
        if slot != self.slot:
            return self.retrieve(slot)
        tensors = self.tensors
        self.message = self.slot = self.tensors = None
        return tensors


class RowCheck:
    """feat/pipe-mbswitch: position-weighted checksums (int64, wrapping) of the loader rows delivered to this rank
    and of the rows its training forwards consumed, after the per-rank slicing, per stream (x inputs / ids, y
    targets). At any val: delivered == trained + buffered (buffered rows at the next positions, in order), so a
    skipped, repeated or reordered row, or a stale slice after a switch, makes them differ."""
    def __init__(self, r, P):
        self.n, self.t, self.ck_n, self.ck_t, self.w = {"x": 0, "y": 0}, {"x": 0, "y": 0}, {}, {}, None

    def _sum(self, rows, pos0):
        if self.w is None or self.w.device != rows.device:
            gen = torch.Generator().manual_seed(20261129)
            self.w = torch.randint(1, 2**31, (rows.size(-1),), generator=gen, dtype=torch.int64).to(rows.device)
        h = (rows.to(torch.int64) * self.w).sum(-1)
        pos = torch.arange(pos0 + 1, pos0 + 1 + rows.size(0), device=rows.device, dtype=torch.int64)
        return (h * pos).sum()

    def delivered(self, key, rows):
        v = self._sum(rows, self.n[key])
        self.ck_n[key] = v if key not in self.ck_n else self.ck_n[key] + v
        self.n[key] += rows.size(0)

    def trained(self, key, rows):
        v = self._sum(rows, self.t[key])
        self.ck_t[key] = v if key not in self.ck_t else self.ck_t[key] + v
        self.t[key] += rows.size(0)

    def report(self, key, buffered):
        ck, pos = self.ck_t.get(key, 0), self.t[key]
        for rows in buffered:
            ck = ck + self._sum(rows, pos)
            pos += rows.size(0)
        ok = pos == self.n[key] and bool(ck == self.ck_n[key])
        return self.n[key], self.t[key], pos - self.t[key], ok


class ContinuousSchedule:
    def __init__(self, stage, transport, n_microbatches, on_update, clock=None):
        from torch.distributed.pipelining._utils import InferenceMode
        self.stage, self.tr, self.M, self.on_update = stage, transport, n_microbatches, on_update
        self.mbsw_update = on_update        # feat/pipe-mbswitch: the update closure itself (on_update may be wrapped)
        self.r, self.P = stage.stage_index, stage.num_stages
        self.allow_attn_layouts = _use_attn_layouts(self.r)
        r, P, K = self.r, self.P, PIPE_K
        clock = clock or OptimizerClock(self.M, P)
        self.W = clock.depths
        self.t0 = 0                         # feat/pipe-mbswitch: tick at which this message geometry started
        self.lag = self._stage_lags()
        self.input_tail = self.target_tail = None
        self.shard_starts = {}              # message -> token offset, only for a switch inside a message
        if (CROSS_TICK or MBSW_CROSS) and STREAM:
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
        self.clock = clock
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
        self.retain = r in FAST_RETAIN_RANKS
        self.retain_sr = self.retain and CODEC_ON and CODEC["FWD_ROUND"] == "sr"
        self.recompute = PIPE_RECOMPUTE and r < P - 1 and not self.retain
        self.cut_lookahead = self._cut_lookahead_ok()
        self.cut_prepared = None
        self.cut_next_inputs = None
        self.cut_advance = self._cut_advance_ok()
        self.validation_pair_pending = False
        self.cut_val_messages = 0  # positive on all ranks only when a next training tick is known
        self.cut_advanced = None
        self.cut_fwd = CutForwardReceive(stage) if (FAST_CUT_FWD_PREFETCH or self.cut_advance or MBSW_ADVANCE) and r > 0 \
            else None
        self.defer_quota = 1
        self.just_updated = False
        self.mbsw_cut = None                # feat/pipe-mbswitch: phase messages at a drained switch cut (else None)
        self.rows = RowCheck(self.r, self.P) if MBSW_ON and MBSW_ROWCHECK else None
        self._timing_reset()

    # ---------------------------------------------------------------- feat/pipe-mbswitch: phase-relative indices
    def phase_tick(self, t):
        """Tick t relative to the start of the current message geometry (= t without a switch): the phase's
        message index g restarts at 0 there."""
        return t - self.t0

    def tick_of_message(self, g):
        """Global tick of phase message g (attention-window warm-up and the LR schedule run on the global tick)."""
        return (g * PIPE_MB_ROWS // ROWS_PER_TICK if CROSS_TICK else g // self.M) + self.t0

    # ---------------------------------------------------------------- geometry-dependent flags (feat/pipe-mbswitch:
    # recomputed at a message-size switch; the expressions are the ones __init__ always had)
    def _stage_lags(self):
        if CROSS_TICK:
            return [(self.W[0] - w + 1) // 2 for w in self.W]
        return [(PIPE_K * i + 1) // 2 for i in range(self.P)]

    def _cut_lookahead_ok(self):
        return (FAST_CUT_R0_LOOKAHEAD and self.r == 0 and self.recompute and self.P > 1 and
                not CROSS_TICK and self.M == 2 and PIPE_K == 2 and PIPE_VAL == "cut" and not PIPE_FLUSH)

    def _cut_advance_ok(self):
        return (FAST_CUT_ADVANCE and self.M == 2 and not CROSS_TICK and self.P == 8 and PIPE_K == 2 and
                PIPE_RECOMPUTE and 0 not in FAST_RETAIN_RANKS and not PIPE_W and not PIPE_EXTRA and
                PIPE_VAL == "cut" and not PIPE_FLUSH and (not CODEC_ON or
                (CODEC["FWD_ROUND"] != "sr" and not CODEC["ENTROPY"] and not CODEC["DIAG"])))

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
        t = self.phase_tick(t)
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
        if kind == "f" and slot == self.vslot:
            codec_table_val_sent()  # feat/comp-tables: accounting
        if kind == "f" and slot != self.vslot:
            codec_table_sent()      # feat/comp-tables: a training forward message left (validation-frame tags; after
            # its posts: a post that raises does not advance the tag queue, review of c464d3c item 7)
        if kind == "f" and self.recompute and slot != self.vslot:
            st.fwd_cache.pop(slot, None)     # sent; the backward recomputes it
        # gloo reports a send complete only once waited on; NCCL sends normally complete long
        # before the bound (waiting on the oldest is deadlock-free: its receiver needs nothing more
        # from this stage before posting the matching receive)
        self._poll_sends(max_pending=3 * (self.W[self.r] + 4))

    def _post_recv(self, kind, g):
        key = (kind, g)
        if key in self.recv_posted or (kind == "f" and self.cut_fwd and self.cut_fwd.message == g):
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

    def _prefetch_cut_first(self, g, x):
        # The first subsequent operation on R0 is F. No update intervenes between this snapshot and
        # that F. Freeze the deterministic latent only: dither, actual wire packing and send stay in order.
        assert self.cut_lookahead and self.cut_prepared is None and g == self.mb_end(self.tick)
        assert self.nf == g and self.nf - self.nb < self.W[0]
        t0 = self._tic()
        version = self.stash.latest(self.comp.wp_arg(g // self.A - self.nupd))
        self.stash.install(version)
        kwargs = {}
        if STREAM:
            kwargs["win"] = window_tensor(self.tick_of_message(g))
            if FAST_BANDED_MASK and self.allow_attn_layouts:
                kwargs["window_limit"] = max(mcfg["ATTN_WINDOW"], mcfg["ATTN_WINDOW_START"])
        if self.r in FAST_CACHE_DOWN_RANKS:
            kwargs["down_cache"] = []
        flags = codec_path_flags()   # feat/comp-gpufuse: the path this latent is encoded on, kept for the slot's replay
        with torch.no_grad():
            latent = self.stage.submod(x, cut_latent=True, **kwargs)
        self.cut_prepared = (g, version, x.data_ptr(), latent, kwargs.get("down_cache"), flags)
        if x.is_cuda:
            torch.cuda.current_stream(x.device).synchronize()  # finish all training work before the frozen val clock stop
        self._toc(t0)

    def _advance_cut_first(self, b_t):
        # Only trailing backwards with no update may remain. R0 packs once on forward, once on
        # replay, never in the gradient leg. Its ordinary validation also packs each frame once.
        # Dither is stateless given its frame seed. Reserve the future seeds and leave the live
        # sequence untouched for outstanding replays and the complete validation readout.
        g = self.nf
        assert self.cut_advance and self.cut_advanced is None and g == self.mb_end(self.tick)
        assert self.nb // self.A == b_t // self.A and g - self.nb < self.nslot
        x = self.cut_next_inputs.chunk(self.M)[0]
        bits, rounding, _ = _leg(False)
        dither = CODEC_ON and (_levels(False) or (bits is not None and rounding == "dither"))
        draws = x.size(0) // _frame_rows(x.size(0)) if dither else 0
        prior = _CODEC_SEQ[0]
        expected = prior + (b_t - self.nb + self.cut_val_messages) * draws
        _CODEC_SEQ[0] = expected
        try:
            self.inputs[g] = x
            self._fwd(False, g + 1, advance=True)
            assert _CODEC_SEQ[0] == expected + draws
        finally:
            _CODEC_SEQ[0] = prior
        # Maintain the same logical forward count and staleness frontier at validation. The
        # existing slot owns this forward's recompute args and down caches through its backward.
        self.nf -= 1
        self.cut_advanced = (g, x.data_ptr(), expected, draws)
        self.cut_next_inputs = None

    def _fwd(self, hold, f_t, advance=False):
        st, r, g = self.stage, self.r, self.nf
        slot = g % self.nslot
        if not advance:
            self._deferred_opt_work("f")
        if self.cut_advanced is not None:
            saved_g, address, expected, draws = self.cut_advanced
            x = self.inputs.pop(g)
            assert g == saved_g and x.data_ptr() == address and _CODEC_SEQ[0] == expected
            assert self.ver[slot] is self.stash.latest(self.comp.wp_arg(g // self.A - self.nupd))
            self.stash.install(self.ver[slot])
            _CODEC_SEQ[0] += draws  # this forward was physically packed and sent inside the previous training cut
            if self.rows is not None:   # the advanced forward consumed exactly these rows (same tensor)
                self.rows.trained("x", x)
            self.nf += 1
            self.cut_advanced = None
            return
        needs_recv = r > 0 and not (self.cut_fwd and self.cut_fwd.message == g)
        if needs_recv:
            self._wait_recv("f", g)
        version = self.stash.latest(self.comp.wp_arg(g // self.A - self.nupd))
        self.stash.install(version)
        self.ver[slot] = version
        self.fver[slot] = self.nupd
        x = self.inputs.pop(g, None)
        args = (x,) if r == 0 else ()
        kwargs = {"targets": self.targets.pop(g)} if r == self.P - 1 else {}
        if self.rows is not None:   # feat/pipe-mbswitch: rows this forward trains on (after the per-rank slicing)
            if x is not None and not advance:
                self.rows.trained("x", x)
            if "targets" in kwargs:
                self.rows.trained("y", kwargs["targets"])
        if PIPE_LOCAL_IDS and r > 0:
            kwargs["ids"] = x
        if STREAM:
            kwargs["win"] = window_tensor(self.tick_of_message(g))
            if FAST_BANDED_MASK and self.allow_attn_layouts:
                kwargs["window_limit"] = max(mcfg["ATTN_WINDOW"], mcfg["ATTN_WINDOW_START"])
            if CROSS_TICK:
                kwargs["shard_start"] = self.shard_starts.pop(g, self.no_shard_start)
        t0 = self._tic()
        if self.recompute:
            if r in FAST_CACHE_DOWN_RANKS:
                kwargs["down_cache"] = []
            frame = [] if FAST_REPLAY_INPUT and CODEC_ON and r > 0 else None
            flags = codec_path_flags()   # feat/comp-gpufuse: taken where the encode runs (below, or at the cut prefetch)
            # feat/comp-tables: a training forward: its pack codes a table frame (codec_table_scope)
            with torch.no_grad(), replay_input_scope(frame), codec_table_scope(self.tick_of_message(g)):
                if self.cut_prepared is None:
                    st.forward_one_chunk(slot, args, kwargs, save_forward_output=False)
                else:
                    previous_g, previous_version, address, latent, down_cache, flags = self.cut_prepared
                    assert (previous_g, address) == (g, x.data_ptr()) and previous_version is version
                    if down_cache is not None:
                        kwargs["down_cache"] = down_cache
                    st.forward_one_chunk(slot, args, {"prepared": latent}, save_forward_output=False)
                    self.cut_prepared = None
            self.rc[slot] = (args, kwargs, frame, flags)   # path flags: feat/comp-gpufuse
            self._toc(t0, retrieved=needs_recv)
        else:
            if self.retain:
                seed_start = _CODEC_SEQ[0]
                if self.retain_sr:
                    rng_start = torch.cuda._get_rng_state_offset()
            with codec_table_scope(self.tick_of_message(g)):     # feat/comp-tables: a training forward
                out = st.forward_one_chunk(slot, args, kwargs, save_forward_output=False)
            if self.retain:
                # Preserve the dither sequence otherwise advanced by the replay's discarded wire pack.
                rng_skip = torch.cuda._get_rng_state_offset() - rng_start if self.retain_sr else 0
                self.rc[slot] = (_CODEC_SEQ[0] - seed_start, rng_skip)
            self._toc(t0, retrieved=needs_recv)
            if r == self.P - 1:
                if PIPE_NGRAM_HEAD:
                    self.ngram_pending = (g, x, kwargs["targets"])
                self.losses[slot] = out
                d = out.detach().float()
                self.train_loss = d if self.train_loss is None else self.train_loss + d
        if CODEC_ON and _liftk() and CODEC["FWD_LIFT_CHECK"] and not _LIFT_SCRATCH[0]:
            _lift_count_forward(r, self.P)
        self.nf += 1
        if r > 0:
            codec_table_received()          # feat/comp-tables: accounting (a training forward decoded here)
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
        rc = self.rc.pop(slot)
        if CODEC_ON and len(rc) != 4:    # feat/comp-gpufuse: a 3-tuple would replay this slot on the live flags
            raise RuntimeError(f"replay of slot {slot}: the slot record has no projection-path flags ({len(rc)} fields)")
        args, kwargs, frame = rc[:3]
        flags = rc[3] if len(rc) > 3 else None   # feat/comp-gpufuse: the projection path of this slot's first forward
        if self.r > 0:   # the chunk's recv buffers still hold the received payload + count
            args = tuple(info.buffer.requires_grad_(True) for info in st.args_recv_info[slot])
        # replay_scope: FAST_REPLAY_SKIP_PACK; codec_replay_scope / codec_path_scope: feat/comp-gpufuse (439ea5f's
        # line); _ans_replay: a rANS leg's re-pack takes the plain body (never sent)
        with torch.enable_grad(), replay_input_scope(frame), replay_scope(), codec_replay_scope(), codec_path_scope(flags):
            token = _ans_replay.set(True)    # feat/comp-rans: this re-pack's bytes are never sent (table state)
            try:
                out = st.submod(*args, **kwargs)
            finally:
                _ans_replay.reset(token)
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
        if self.retain:
            seed_skip, rng_skip = self.rc.pop(slot)
            _CODEC_SEQ[0] += seed_skip
            if rng_skip:
                torch.cuda._set_rng_state_offset(torch.cuda._get_rng_state_offset() + rng_skip)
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
        if PIPE_NGRAM_HEAD and r == self.P - 1:
            message, ids, targets = self.ngram_pending
            assert message == j, ("ngram backward out of order", message, j)
            st.submod.ptr.ng_counts.update(ids, targets, self.t0 * ROWS_PER_TICK + j * ids.size(0))
            self.ngram_pending = None
        self.stash.harvest(version)
        self.stale.append(self.nupd - self.fver.pop(slot))
        self.nb += 1
        if self.nb % self.A == 0:           # window g = nb/A - 1 complete on this stage: apply it now
            c = self.nb - 1 + self.L[r]     # its apply clock on the twin's microbatch clock
            t0 = self._tic()
            self.comp.pre_step()
            if self.mbsw_cut is not None and c >= self.mbsw_cut:   # feat/pipe-mbswitch: drained past the cut
                self._mbsw_drained_update(t, 1.0)
            else:
                self.on_update(t, c)
                self._mbsw_trace(t, c, False)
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
    def step(self, t, inputs=None, targets=None, val_next=False, drain=False, shard_switch=False, switch=False):
        """Run this stage's ops of tick t. val_next: the next loop iteration is a val tick (cut).
        drain: complete every forward and backward of ticks <= t (flush).
        switch (feat/pipe-mbswitch, with drain): a message-size switch follows; the steps the drain runs past the
        cut read the schedule at the cut (twin mbsw_drain); call mbsw_finish_drain(t) afterwards."""
        r, M, W = self.r, self.M, self.W[self.r]
        if switch:
            assert drain and self.mbsw_cut is None and self.cut_next_inputs is None
            self.mbsw_cut = self.mb_end(t)
            self.mbsw_counts, self.mbsw_round = mbsw_drain_counts(self.mbsw_cut, self.clock), 0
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
        park_fwd = False
        advance_cut = bool(self.cut_val_messages) and self.cut_advance and val_next and not drain
        cut_prefetch = FAST_CUT_FWD_PREFETCH or advance_cut
        if cut_prefetch and val_next and not drain and PIPE_VAL == "cut":
            # Both ranks agree on the destination's next unconsumed message using public targets.
            # The wait below bills it inside this training window. A sender can only advance an
            # already-produced forward. At depth K>2 all later held messages keep the ordinary cut.
            def fcut(rank):
                lag_rank = rank if CROSS_TICK else max(0, rank - 1)
                return max(0, self.mb_end(t) - self.lag[lag_rank])
            park_fwd = (r == 1 and advance_cut) or (r > 0 and fcut(r - 1) > fcut(r))
            if CROSS_TICK and r < self.P - 1 and fcut(r) > fcut(r + 1):
                send_f = fcut(r + 1) + 1
        self._release_held(send_f, send_b)   # stamped now: billed inside this timed window
        if val_next and not CROSS_TICK:
            send_f, send_b = f_own, b_own
            if cut_prefetch and not drain and PIPE_VAL == "cut" and r < self.P - 1 and f_t > f_own:
                send_f = max(0, f_own) + 1
        if self.rows is not None:   # feat/pipe-mbswitch: rows the loader delivered to this rank
            if inputs is not None:
                self.rows.delivered("x", inputs)
            if targets is not None:
                self.rows.delivered("y", targets)
        if CROSS_TICK:
            g, offset = divmod(self.phase_tick(t) * ROWS_PER_TICK, PIPE_MB_ROWS)
            if shard_switch and offset:
                self.shard_starts[g] = torch.tensor(offset * SEQ_LEN, device=self.stage.device, dtype=torch.int32)
            if inputs is not None:
                self.input_tail = buffer_messages(inputs, self.input_tail, self.inputs, g)
            if targets is not None:
                self.target_tail = buffer_messages(targets, self.target_tail, self.targets, g)
        else:
            if inputs is not None:
                for i, x in enumerate(inputs.chunk(M)):
                    self.inputs[self.phase_tick(t) * M + i] = x
            if targets is not None:
                for i, y in enumerate(targets.chunk(M)):
                    self.targets[self.phase_tick(t) * M + i] = y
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
                    self._fwd(self.nf >= send_f, f_t + int(park_fwd))
                else:
                    if advance_cut and self.cut_next_inputs is not None and self.nf == f_t and self.nb // self.A == b_t // self.A:
                        self._advance_cut_first(b_t)
                    self._bwd(self.nb >= send_b, b_t, t)
        if advance_cut and self.cut_next_inputs is not None:
            self._advance_cut_first(b_t)
        if park_fwd:
            # Normal training buffers are distinct from vslot. The ring has W+K+3 slots and a
            # cut can retain at most W+K inputs before this one. No future receive is posted
            # for its slot until this training forward and its matching backward have finished.
            assert self.nf == f_t and self.nf - self.nb < self.nslot
            self._wait_recv("f", self.nf)
            t0 = self._tic()
            # PipelineStage sets the returned buffers' requires_grad during retrieval. Match
            # the future no-grad forward on replay ranks, including the first post-cut frame.
            with torch.no_grad() if PIPE_NGRAM_HEAD and self.recompute else nullcontext():
                self.cut_fwd.park(self.nf, self.nf % self.nslot)
            self._toc(t0, retrieved=True)
        if val_next:
            self._poll_sends(wait=True)      # every pre-cut message has been consumed by now
            assert not self.recv_posted, self.recv_posted.keys()
        if self.cut_next_inputs is not None:
            assert val_next and not drain
            self._prefetch_cut_first(self.nf, self.cut_next_inputs.chunk(M)[0])
            self.cut_next_inputs = None
        if PIPE_LOG_MEM:
            print(f"[stage {r}] tick {t} in flight {self.nf - self.nb} (F {self.nf}, B {self.nb})"
                  f" mem alloc {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
                  f" peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        if PIPE_LOG_TRAIN and r == self.P - 1 and self.train_loss is not None:
            n = (self.nf - nf0) * (PIPE_MB_ROWS * targets.size(1) if CROSS_TICK else targets.numel() // M)
            print(f"[last stage] tick {t} train_loss {self.train_loss.item() / n:.4f}"
                  f" (forwards {nf0}..{self.nf - 1})", flush=True)

    # ---------------------------------------------------------------- feat/pipe-mbswitch: drained switch
    def _mbsw_drained_update(self, t, mult_scale, k=None):
        """An optimizer step the drained switch runs past the cut. The twin applies it at the cut (clock n - 1, so
        progress (n - A) / (M T)) in drain round j, whose shared Muon mu reads the window of the first stage that
        still has a step pending in that round (twin mbsw_drain: due[0])."""
        j = self.mbsw_round
        due0 = next(s for s, cnt in enumerate(self.mbsw_counts) if cnt > j)
        self.mbsw_round += 1
        self.on_update(t, self.mbsw_cut - 1, mu_k=self.clock.windows[due0], mult_scale=mult_scale)
        self._mbsw_trace(t, self.mbsw_cut - 1, True, k, dict(round=j, counts=self.mbsw_counts,
                                                             windows=self.clock.windows))

    def mbsw_finish_drain(self, t):
        """After step(t, drain=True, switch=True): the open window (k = nb mod A microbatches summed in .grad) is
        applied as one short step with the LR multiplier times sqrt(k/A) under per-stage windows (twin
        MBSW_PARTIAL=apply) or dropped; deferred SOAP refreshes run now; then nothing may be left in flight."""
        k = self.nb % self.A
        t0 = self._tic()
        if k and MBSW_PARTIAL == "apply":
            self.comp.pre_step()
            self._mbsw_drained_update(t, (k / self.A) ** 0.5 if PIPE_STAGE_WINDOWS else 1.0, k)
            self.comp.post_step()
            self.stash.dirty = True
            self.nupd += 1
        elif k:
            for p in self.stash.masters:
                p.grad = None
        assert self.mbsw_round == self.mbsw_counts[self.r], (self.r, self.mbsw_round, self.mbsw_counts)
        soap_flush_deferred()
        self._toc(t0, key="opt")
        self.just_updated, self.defer_quota = False, 1
        self.mbsw_cut = None
        self.mbsw_assert_drained()
        return k

    def mbsw_assert_drained(self):
        """Nothing held, posted, parked, buffered or versioned; no gradient anywhere."""
        st, n = self.stage, self.mb_end(self.tick)
        assert self.nf == self.nb == n, ("MBSW drain", self.r, self.nf, self.nb, n)
        assert not self.held and not self.recv_posted and not self.sends, (self.held, self.recv_posted.keys())
        assert not (self.ver or self.fver or self.rc or self.losses or self.inputs or self.targets or self.shard_starts)
        assert self.input_tail is None and self.target_tail is None
        assert self.cut_prepared is None and self.cut_advanced is None and self.cut_next_inputs is None
        assert not self.cut_fwd or self.cut_fwd.message is None
        assert not [k for k in st.fwd_cache if k != self.vslot] and (self.r == 0 or not st.bwd_cache)
        assert all(p.grad is None for p in self.stash.masters) and not SOAP_DEFERRED

    def mbsw_reconfigure(self, clock, on_update, t0, stage_in, stage_out):
        """Install the next phase on this drained schedule: phase-local message clock from tick t0, the phase's
        windows / lags / EF alpha (EF keeps u_{t-1} and its step count where it stays on, as the twin), the update
        closure, the geometry flags, and the torch stage infrastructure for the new message shape.

        torch internals (torch 2.14, distributed/pipelining/stage.py, PipelineStage in STATIC inference mode, as
        __init__ already uses them): `_user_meta` is replaced by a `_StageMeta` of the new example tensors built
        exactly as PipelineStage.__init__ does (`validate_and_normalize_to_tuple` + `extract_tensor_metas`);
        `_prepare_forward_infra` / `_prepare_backward_infra` then rebuild `_stage_meta`, `args_recv_info`,
        `act_send_info` and `grad_recv_info` (new recv buffers) for every chunk slot; `grad_send_info` (a mirror of
        the recv sources, made lazily) is reset; the module's inbound `wire_meta` is reset to the new rows."""
        r = self.r
        assert clock.depths == self.W and clock.lags == self.L
        self.M, self.on_update, self.t0, self.clock = n_microbatches, on_update, t0, clock
        self.mbsw_update = on_update
        self.lag = self._stage_lags()
        self.A = clock.windows[self.r]
        self.nf = self.nb = 0
        new = StageComp(self.stash.masters, r, clock.delays)
        assert not new.wp and not self.comp.wp, "MBSW: WP_C is not supported across a switch"
        old = self.comp.alpha
        self.comp.alpha, self.comp.on, self.comp.alphas, self.comp.moves_weights = new.alpha, new.on, new.alphas, \
            new.moves_weights
        if new.alpha > 0 and old == 0:      # gains EF: its first step of the phase only records u (twin)
            self.comp.n_upd = 0
        if new.alpha == 0 and old > 0:      # loses EF: free its buffers
            self.comp.prev_u.clear()
            self.comp.before.clear()
        self.cut_lookahead = self._cut_lookahead_ok()
        self.cut_advance = self._cut_advance_ok()
        assert not self.cut_advance or self.cut_fwd or r == 0, "MBSW: cut advance needs the forward receiver"
        self.cut_val_messages = 0
        self.mbsw_prepare_stage(stage_in, stage_out)

    def mbsw_prepare_stage(self, stage_in, stage_out):
        """Re-declare the stage's message shapes (see mbsw_reconfigure) on the object the frozen line built."""
        from torch.distributed.pipelining._utils import _StageMeta, extract_tensor_metas, validate_and_normalize_to_tuple
        st = self.stage
        if self.r > 0:
            st.submod.wire_meta = ((mbs,) + tuple(st.submod.wire_meta[0][1:]), st.submod.wire_meta[1])
        st._user_meta = _StageMeta(inputs=extract_tensor_metas(validate_and_normalize_to_tuple(stage_in)),
                                   outputs=extract_tensor_metas(validate_and_normalize_to_tuple(stage_out)))
        st.grad_send_info = None
        st._prepare_forward_infra(self.nslot + 1, None, None, has_backward=True)
        st._prepare_backward_infra(self.nslot + 1)
        for slot in range(2, self.nslot + 1):
            st.grad_recv_info[slot] = st.grad_recv_info[slot % 2]

    def _mbsw_trace(self, t, c, drained, k=None, extra=None):
        """PIPE_MBSW_TRACE: one JSON line per optimizer step with the hparams the optimizers were just given."""
        if not MBSW_TRACE or MBSW_STATE.get("prewarm"):
            return
        a = getattr(self.mbsw_update, "applied", None)
        rec = dict(ph=MBSW_STATE["phase"], r=self.r, t=t, c=c, dr=int(drained), k=k, A=self.A, L=self.L[self.r],
                   t0=self.t0, n_upd=self.comp.n_upd, efa=self.comp.alpha, rows=PIPE_MB_ROWS, **(a or {}), **(extra or {}))
        if not hasattr(self, "_trace_f"):
            os.makedirs(MBSW_TRACE, exist_ok=True)
            self._trace_f = open(os.path.join(MBSW_TRACE, f"rank{self.r}.jsonl"), "a")
        self._trace_f.write(json.dumps(rec) + "\n")
        self._trace_f.flush()

    def mbsw_rows_report(self):
        """(delivered rows, trained rows, buffered rows, checksums equal) per stream this rank receives."""
        out = {}
        if self.rows is None:
            return out
        for key, msgs, tail in (("x", self.inputs, self.input_tail), ("y", self.targets, self.target_tail)):
            if self.rows.n[key]:
                out[key] = self.rows.report(key, [msgs[g] for g in sorted(msgs)] + ([tail] if tail is not None else []))
        return out

    # ---------------------------------------------------------------- val
    def eval_val(self, val_inputs, val_targets, tail=None):
        """Evaluate the current or averaged weights over the ordinary validation wire path."""
        st, r, P = self.stage, self.r, self.P
        assert not self.recv_posted, "a receive is pending across the val barrier"
        self.timing_report("window")
        self._timing_reset()
        # Only the scored readout emits a pair; optional raw/EMA diagnostics can share the core.
        self.validation_pair_pending = True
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
        raw = self.stash.latest()
        if tail is None or tail.averages is None:
            return self.eval_readout(val_inputs, val_targets, raw)
        try:
            return self.eval_readout(val_inputs, val_targets, tail.readout(raw))
        finally:
            self.stash.install(raw)

    def paired_raw_sum(self, val_inputs, val_targets):
        # Replay the scored pass's draws. SR uses torch's generator; dither uses _CODEC_SEQ.
        side = _codec_unscored_save()   # (assembly: seq, counters, statistics and CODEC_TIME, as the diagnostic pass)
        try:
            with torch.random.fork_rng(devices=[self.stage.device], enabled=CODEC["FWD_ROUND"] == "sr"):
                return self.eval_readout(val_inputs, val_targets, self.stash.latest())
        finally:
            _codec_unscored_load(side)

    def eval_readout(self, val_inputs, val_targets, weights):
        st, r, P = self.stage, self.r, self.P
        self.stash.install(weights)
        loss = torch.zeros((), device=st.device)
        if FAST_VAL_BOTH or FAST_VAL_EXACT:
            return self._precision_readout(val_inputs, val_targets, loss)
        return self._validation_forward(val_inputs, val_targets, loss)

    def _validation_forward(self, val_inputs, val_targets, loss):
        st, r, P = self.stage, self.r, self.P
        _TAB_STATS.pop("val_drop_warned", None)  # one warning per pass on this rank's incoming boundary
        for i, (xs, ys) in enumerate(val_messages(val_inputs, val_targets)):
            if r > 0:
                self._wait_recv("f", -1 - i)
            args = (xs,) if r == 0 else ()
            kwargs = {"targets": ys} if r == P - 1 else {}
            if PIPE_LOCAL_IDS and r > 0:
                kwargs["ids"] = xs
            if STREAM:   # (twin) val uses the window of the last trained tick
                kwargs["win"] = window_tensor(self.tick)
                if FAST_BANDED_MASK and self.allow_attn_layouts:
                    kwargs["window_limit"] = max(mcfg["ATTN_WINDOW"], mcfg["ATTN_WINDOW_START"])
            with codec_table_val_scope():   # feat/comp-tables: CODEC_FWD_TABLE_VAL=frozen codes validation frames
                out = st.forward_one_chunk(self.vslot, args, kwargs, save_forward_output=False)
            if r > 0:
                codec_table_received(val=True)      # feat/comp-tables: accounting
            if r == P - 1:
                loss += out.float()
            else:
                self._send("f", self.vslot)
                self._poll_sends(max_pending=6)   # at most ~2 val messages outstanding per link
        st.fwd_cache.pop(self.vslot, None)
        self._poll_sends(wait=True)
        return loss

    @contextmanager
    def _bf16_validation(self):
        # Dynamo guards these existing per-module flags. The no-grad BF16 graph
        # uses the live, installed weights, including a validation-only EMA readout.
        flags = []
        try:
            for layer in self.stage.submod.block.layers:
                for module, name in ((layer.mlp.fc, "fp8_body"), (layer.mlp.proj, "fp8_body"),
                                     (layer.attn, "fp8_qkv"), (layer.attn.proj, "fp8_body")):
                    if getattr(module, name):
                        flags.append((module, name))
                        setattr(module, name, False)
            yield
        finally:
            for module, name in flags:
                setattr(module, name, True)

    @contextmanager
    def _diagnostic_validation(self):
        # The scored pass runs second and owns all state advances. Isolate the
        # optional first pass's SR draws, dither frame seeds and codec diagnostics.
        side = _codec_unscored_save()    # (assembly: the one save / restore of both unscored paths)
        _CODEC_STATS.clear()
        ptr = getattr(self.stage.submod, "ptr", None)
        diag = ptr.diag.clone() if ptr is not None else None
        ng_diag = ptr.ng_diag.clone() if PIPE_NGRAM_HEAD and ptr is not None else None
        # A paired BF16/FP8 probe is separate from its ordinary-precision readout.
        band_sum = getattr(ptr, "band_sum", None)
        if band_sum is not None:
            ptr.band_sum = None
        dev = self.stage.device
        try:
            with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
                yield
        finally:
            _codec_unscored_load(side)
            if diag is not None:
                ptr.diag.copy_(diag)
            if ng_diag is not None:
                ptr.ng_diag.copy_(ng_diag)
            if band_sum is not None:
                ptr.band_sum = band_sum

    def _precision_readout(self, val_inputs, val_targets, loss):
        both = FAST_VAL_BOTH and self.validation_pair_pending
        self.validation_pair_pending = False
        if both:
            with self._diagnostic_validation():
                alternate = self._validation_sum(val_inputs, val_targets, torch.zeros_like(loss), exact=not FAST_VAL_EXACT)
        scored = self._validation_sum(val_inputs, val_targets, loss, exact=FAST_VAL_EXACT)
        if both:
            pair = torch.stack((alternate, scored) if FAST_VAL_EXACT else (scored, alternate))
            dist.broadcast(pair, src=self.P - 1)
            if self.r == 0:
                approx, exact = (pair / val_targets.numel()).tolist()
                step = self.tick + 1 if self.nf else 0
                print0(f"FAST_VAL step:{step} approx_val_loss:{approx:.8f} exact_val_loss:{exact:.8f} "
                       f"scored:{'exact' if FAST_VAL_EXACT else 'approx'}", console=True)
        return scored

    def _validation_sum(self, val_inputs, val_targets, loss, exact):
        if exact:
            with self._bf16_validation():
                return self._validation_forward(val_inputs, val_targets, loss)
        return self._validation_forward(val_inputs, val_targets, loss)

    def finish(self):
        """Report staleness; reinstall the master parameters."""
        if PIPE_NGRAM_HEAD and self.r == self.P - 1:
            counts = self.stage.submod.ptr.ng_counts
            previous = sum((end - start) * ROWS_PER_TICK // ph["rows"]
                           for (start, ph), (end, _) in zip(MBSW_PHASES, MBSW_PHASES[1:]) if end <= self.t0)
            messages = previous + self.nb
            rows = self.t0 * ROWS_PER_TICK + self.nb * mbs
            if (counts.updates != messages or counts.rows != rows or not messages
                    or counts.tables["N1"].item() != rows * SEQ_LEN):
                raise RuntimeError(f"ngram accounting: {counts.updates}/{messages} messages, {counts.rows}/{rows} rows")
            print(f"ngram_head updates:{counts.updates} completed_training_messages:{messages} rows:{rows}", flush=True)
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
_CODEC_STAGE[0] = rank                        # one stage per rank (GPTStage(model, rank, ...) below)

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
assert CODEC["FRAME_ROWS"] >= 0 and (not CODEC["FRAME_ROWS"] or mbs % CODEC["FRAME_ROWS"] == 0), (mbs, CODEC["FRAME_ROWS"])
CODEC["MSG_ROWS"] = CODEC["FRAME_ROWS"] or mbs
codec_setup(device)                           # seed-derived codec constants (identical on every rank)
codec_table_ring_check(PIPE_K, [mbs])         # feat/comp-tables: VAL=frozen needs the ring the schedule needs
# assembly: the codec's whole start-up pre-warm in one call (codec_startup_phases: the rANS, fused class coder and E8
# pre-warms and self-tests at every frame size, plus a real pack / unpack per phase); the trainer's phase switch passes
# its own phase list instead (see codec_prewarm_phases). The seed budget follows below, once the trials are known.
if codec_assembly_active():
    codec_prewarm_phases(device, codec_startup_phases(mbs))
else:               # round-2 review: a run with no assembly knob does the base's start-up and nothing more
    codec_fused_prewarm(device)               # CODEC_HUFF_CLASS_FUSED: compile + self-test before the clock starts
    codec_summary_prewarm(device)             # (the validating Huffman header kernel: 2 binaries, no other work)
replay_skip_report()                          # FAST_REPLAY_SKIP_PACK: one line per rank when on
if not codec_assembly_active():
    codec_gpufuse_prewarm(device)             # feat/comp-gpufuse (with assembly knobs: inside codec_prewarm_phases)
codec_gpufuse_report(device)                  # feat/comp-gpufuse: knobs, E / A E hashes (one line per rank)
assert not (PIPE_DEBUG_DIMS and CODEC_ON), "PIPE_DEBUG_DIMS is a test stand-in for the identity codec only"
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

init_seed = _env("PIPE_INIT_SEED", None, int)
if init_seed is not None:
    torch.manual_seed(init_seed)
    print0(f"PIPE_INIT_SEED={init_seed} SEED={_env('SEED', 0, int)}", console=True)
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
if PIPE_NGRAM_HEAD:
    print0(f"PIPE_NGRAM_HEAD=1 rank 7: order 3, 27-bit joint/context tables, decoupled gate, beta_init=0.02; "
           f"{(8 * 2**27 * 4 + _NG_V * 16 + 8):,} table bytes", console=True)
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
def _stage_args():   # (feat/pipe-mbswitch: a function, so a message-size switch can re-declare the shapes)
    return ((torch.empty(mbs, 1024, dtype=torch.int32, device="meta") if rank == 0 else _wire_example()),
            (torch.empty((), dtype=torch.float32, device="meta", requires_grad=True)
             if rank == world_size - 1 else _wire_example()))
stage_in, stage_out = _stage_args()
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
codec_startup_agreement()   # assembly: every phase's codec / schedule agreed on every rank before any transfer
transport.warmup(rank, world_size, _wire_example()[0].shape, device)


# ---------------------------------------------------------------- feat/pipe-mbswitch: phase plan, switch, pre-warm
def _mbsw_is_val(t, T):   # the frozen val cadence of this WAN mode
    return t == T or t % (10 if WAN_MODE == "on" else (125 if t / T < 0.9 else 25)) == 0


_MBSW_JIT = []   # Triton JIT specialisations compiled in this process since the hook was installed (repr strings)


def _mbsw_install_jit_hook():
    """Count every Triton JIT compile (jit_cache_hook runs before each new specialisation is compiled, e.g. one per
    pointer-alignment class of a codec kernel's arguments); chains any hook already installed."""
    try:
        from triton import knobs
    except ImportError:
        return
    prev = knobs.runtime.jit_cache_hook

    def hook(*a, **k):
        _MBSW_JIT.append(str(k.get("repr", ""))[:160])
        return prev(*a, **k) if prev else False
    knobs.runtime.jit_cache_hook = hook


def _mbsw_compiles():
    """torch.compile activity: dynamo unique graphs + dynamo frame compilations (also those that end in a
    recompile-limit fallback to eager) + inductor-generated kernels (also a first-time AOT backward compile)."""
    from torch._dynamo.utils import counters
    from torch._inductor import metrics
    return (int(counters["stats"]["unique_graphs"]) + int(counters["frames"]["total"])
            + int(metrics.generated_kernel_count))


def ngram_val_report(step):
    diag = stage_mod.ptr.ng_diag.clone() if stage_mod.is_last else torch.empty(4, device=device)
    dist.broadcast(diag, src=world_size - 1)
    n, mix, base, beta = diag.tolist()
    if n != val_tokens:
        raise RuntimeError(f"ngram validation scored {n:g} tokens, expected {val_tokens}")
    print0(f"step:{step} ngram_head val_mix:{mix/n:.5f} val_beta0:{base/n:.5f} mean_beta:{beta/n:.4f}",
           console=True)


def ngram_check_compiles(start, label):
    delta = (_mbsw_compiles() - start[0], len(_MBSW_JIT) - start[1])
    activity = [None] * world_size
    dist.all_gather_object(activity, delta)
    print0(f"ngram_head {label} post-clock (compile events, Triton JIT) by rank: {activity}", console=True)
    if any(graphs or jit for graphs, jit in activity):
        raise RuntimeError(f"PIPE_NGRAM_HEAD compiled after clock start: {activity}")


@torch.no_grad()
def ngram_warm_optimizer(optimizers):
    # The rehearsal discards gradients. Exercise the optimizer's compiled matrix shapes
    # directly on temporary tensors, leaving weights, moments and SOAP state untouched.
    for opt in optimizers:
        if not isinstance(opt, Muon):
            continue
        for group in opt.param_groups:
            if opt.plus is not None and FAST_NS_BATCH:
                _ns_by_shape([torch.zeros_like(p) for p in group["params"]])
                continue
            warmed = set()
            for p in group["params"]:
                key = (p.shape, p.stride(), p.dtype)
                if key in warmed:
                    continue
                warmed.add(key)
                update = torch.zeros_like(p)
                if opt.plus is None:
                    muon_update(update, torch.zeros_like(p), mu=group["mu"])
                else:
                    _ns(update)


def _mbsw_mem():
    st = torch.cuda.memory_stats(device)
    return st.get("allocated_bytes.all.peak", 0) / 2**30, st.get("num_alloc_retries", 0)


MBSW_PHASES, MBSW_PLAN, MBSW_TICKS = [], [], []
if MBSW_ON:
    _mbsw_install_jit_hook()
    MBSW_PHASES = mbsw_parse(PIPE_MBSW_SCHEDULE)
    MBSW_TICKS = [t for t, _ in MBSW_PHASES[1:]]
    codec_table_ring_check(PIPE_K, [_ph["rows"] for _, _ph in MBSW_PHASES])   # feat/comp-tables: every size
    _ids_missing = codec_pred_ids_missing([_ph["FWD_PRED"] for _, _ph in MBSW_PHASES] if CODEC_ON else [],
                                          CODEC["FWD_PRED_MEANS"], CODEC_IDS_ON_WIRE or PIPE_LOCAL_IDS)
    if _ids_missing:     # feat/comp-tables: a later phase with a table (or R1-means) predictor needs ids too
        raise ValueError(f"PIPE_MBSW_SCHEDULE: a phase with CODEC_FWD_PRED={_ids_missing[0]} needs token ids on "
                         f"every stage: CODEC_IDS=local (PIPE_LOCAL_IDS) or ids on the wire")
    _T = PIPE_TRAIN_STEPS
    _bad = []
    for _i in range(1, len(MBSW_PHASES)):
        (_t0, _pa), (_t1, _pb) = MBSW_PHASES[_i - 1], MBSW_PHASES[_i]
        if 0 < _t1 < _T and mbsw_boundary_ok(_t0, _t1, _pa["rows"]) and (_mbsw_is_val(_t1, _T) or MBSW_NONVAL):
            continue
        _ok = [t for t in range(_t0 + 1, _T) if mbsw_boundary_ok(_t0, t, _pa["rows"])]
        _bad.append(f"switch {_pa['rows']}->{_pb['rows']} at tick {_t1} (phase of {_pa['rows']} rows started at {_t0}): "
                    f"{'not a message boundary' if not mbsw_boundary_ok(_t0, _t1, _pa['rows']) else 'not a val tick'}"
                    f"; nearest valid val ticks {sorted(sorted((t for t in _ok if _mbsw_is_val(t, _T)), key=lambda t: abs(t - _t1))[:4])}"
                    f", nearest boundary ticks (PIPE_MBSW_NONVAL=1) {sorted(sorted(_ok, key=lambda t: abs(t - _t1))[:4])}")
    assert not _bad, "PIPE_MBSW_SCHEDULE invalid:\n  " + "\n  ".join(_bad)
    if CODEC_ON and any(_ph["FWD_PRED"] in ("r1", "r1t", "tab", "r1u", "r1tl", "tabl", "r1tk", "tabk") for _, _ph in MBSW_PHASES):
        CODEC_R1_PLUMB = True    # assembly: R1's id hand-off is a run constant (on if any phase has R1)
    _lk = {("k" if _ph["FWD_PRED"] in ("r1tk", "tabk") else "l") for _, _ph in MBSW_PHASES
           if _ph["FWD_PRED"] in ("r1tl", "tabl", "r1tk", "tabk")}
    assert not CODEC_ON or len(_lk) <= 1, ("feat/comp-lift: the schedule mixes fixed-basis (r1tl / tabl) and frame-basis "
                                           "(r1tk / tabk) lifting phases; their states are not interchangeable")
    _MBSW_SIGS = []
    for _t1, _ph in MBSW_PHASES:   # each phase's plan from the objects its from-start run would build
        mbsw_install(_ph)
        mbsw_check_phase(_ph)
        MBSW_PLAN.append(mbsw_geometry())
        _MBSW_SIGS.append(codec_layout_signature())   # assembly: this phase's codec layout signature
        if CODEC_ON:                                   # and its seed draws for codec_check_seed_budget
            _PHASE_PLAN.append(dict(rows=mbs, frame_rows=CODEC["MSG_ROWS"], fwd=_draws_seeds(False),
                                    bwd=_draws_seeds(True), e8=_lattice(False) or _lattice(True)))
        print0(f"MBSW plan phase {len(MBSW_PLAN) - 1} from tick {_t1}: " + mbsw_plan_text(MBSW_PLAN[-1]), console=True)
        print0(f"MBSW codec phase {len(MBSW_PLAN) - 1}: " + mbsw_codec_line(), console=True)
    mbsw_install(MBSW_PHASES[0][1])
    codec_layout_gather(_MBSW_SIGS, "MBSW plan, every phase")   # assembly: refuse a rank whose phase differs
    print0("MBSW " + " ".join(f"{k}={v}" for k, v in (("PIPE_MBSW_SCHEDULE", PIPE_MBSW_SCHEDULE),
           ("PIPE_MBSW_PARTIAL", MBSW_PARTIAL), ("PIPE_MBSW_NONVAL", int(MBSW_NONVAL)))), console=True)


def mbsw_applied(schedule, optimizers, optimizer2) -> dict:
    """The twin `MBSW plan` content read back from every rank's installed objects (collective)."""
    mine = [schedule.A, schedule.L[rank], schedule.mbsw_update.lr_mult, schedule.clock.delays[rank], schedule.comp.alpha,
            [g["initial_lr"] for g in optimizer2.param_groups], PIPE_MB_ROWS, MBSW_STATE["mu_pow"],
            (schedule.M, CODEC["MSG_ROWS"], _frame_rows(mbs)),
            [o.plus["soap_refresh"] for o in optimizers if isinstance(o, Muon) and getattr(o, "plus", None)],
            (bool(schedule.cut_lookahead), bool(schedule.cut_advance))]
    allr = [None] * world_size
    dist.all_gather_object(allr, mine)
    lrs = {x for a in allr for x in a[5]}
    assert len(lrs) == 1 and len({a[6] for a in allr}) == 1 and len({a[7] for a in allr}) == 1, allr
    assert all(a[8][2] == a[6] == mbs for a in allr) or CODEC["FRAME_ROWS"], ("MBSW: codec frame != message", allr)
    return dict(mb_rows=allr[0][6], windows_mb=[a[0] for a in allr], lags_mb=[a[1] for a in allr],
                stage_lr_mult=[a[2] for a in allr], delays=[int(a[3]) if a[3] == int(a[3]) else round(a[3], 4) for a in allr],
                ef_alpha=[a[4] for a in allr], LR_MUON=lrs.pop(), mu_power=allr[0][7],
                soap_refresh=_mbsw_one({x for a in allr for x in a[9]}) if MUON_PLUS else None,
                cut_lookahead=[a[10][0] for a in allr], cut_advance=[a[10][1] for a in allr]), allr


def _mbsw_one(values: set):
    assert len(values) == 1, ("MBSW: ranks / optimizers disagree", values)
    return values.pop()


def mbsw_val_report(step, schedule, optimizers, optimizer2, reports, phase):
    """At every val (clock stopped, collective): per-rank row accounting (abort on a mismatch) and compiled-graph
    counts; for every switch whose first tick has run since the previous val (`reports`, oldest first; two
    switches can share one val window), the switch line, the old phase's memory and no graph compiled since that
    switch (asserted); then the applied current phase (asserted equal to its plan)."""
    mine = dict(rows=schedule.mbsw_rows_report(), graphs=_mbsw_compiles(), jit=len(_MBSW_JIT), mem_now=_mbsw_memline(),
                hcf={k: _HCF_STATS[k] for k in ("enc_fallback", "dec_fallback", "declined")},
                jit_new=[_MBSW_JIT[x["jit0"]:] for x in reports], switch=reports)
    allr = [None] * world_size
    dist.all_gather_object(allr, mine)
    ok = all(v[3] for a in allr for v in a["rows"].values())
    print0(f"step:{step} MBSW rows: {'OK' if ok else 'MISMATCH'} (rank+stream trained+buffered/delivered) " +
           " ".join(f"r{i}{k} {v[1]}+{v[2]}/{v[0]}{'' if v[3] else ' MISMATCH'}" for i, a in enumerate(allr)
                    for k, v in sorted(a["rows"].items())) + f"; torch.compile events {[a['graphs'] for a in allr]}, Triton JIT compiles {[a['jit'] for a in allr]}",
           console=True)
    assert ok, "MBSW: row accounting mismatch"
    if not reports:
        return
    for j in range(len(reports)):
        _mbsw_switch_report([dict(a, switch=a["switch"][j], jit_new=a["jit_new"][j]) for a in allr])
    applied, _ = mbsw_applied(schedule, optimizers, optimizer2)
    print0(f"MBSW applied phase {phase} at val {step}: " + mbsw_plan_text(applied), console=True)
    print0(f"MBSW codec phase {phase} applied: " + mbsw_codec_line(), console=True)
    assert applied == MBSW_PLAN[phase], ("MBSW: applied phase differs from its plan", applied, MBSW_PLAN[phase])


def _mbsw_switch_report(allr):
    sw = [a["switch"] for a in allr]
    phase, T = sw[0]["phase"], sw[0]["tick"]
    print0(f"MBSW switch {phase} at tick {T}: rows/message {MBSW_PLAN[phase - 1]['mb_rows']} -> {MBSW_PLAN[phase]['mb_rows']}; "
           f"wall s (max over ranks): drained last tick {max(x['drain'] for x in sw):.3f}, reconfigure "
           f"{max(x['reconfigure'] for x in sw):.3f}, first tick of the phase {max(x['first'] for x in sw):.3f}; "
           f"steps run past the cut per stage {[x['drained'] for x in sw]}, open windows k/A "
           f"{[str(x['partial']) + '/' + str(x['A']) for x in sw]} ({MBSW_PARTIAL}); "
           f"graphs compiled since the switch {[a['graphs'] - x['graphs'] for a, x in zip(allr, sw)]}, Triton JIT "
           f"compiles since the switch {[len(a['jit_new']) for a in allr]}", console=True)
    for i, (a, x) in enumerate(zip(allr, sw)):   # fused class coder: a silent fallback since the switch is reported
        rose = {k: a["hcf"][k] - v for k, v in x["hcf0"].items() if a["hcf"][k] > v}
        if rose:
            print0(f"MBSW WARNING rank {i}: fused class coder fell back / declined since switch {phase}: {rose} "
                   f"(bytes unchanged, slower)", console=True)
    for i, a in enumerate(allr):   # a Triton specialisation (e.g. a new pointer-alignment class) is reported, not fatal
        if a["jit_new"]:
            print0(f"MBSW WARNING rank {i}: Triton JIT compiled after the switch: {a['jit_new'][:4]}", console=True)
    print0(f"MBSW memory phase {phase - 1}: peak allocated GiB per rank {[round(x['mem_before'][0], 2) for x in sw]}, "
           f"alloc retries {[x['mem_before'][1] for x in sw]}", console=True)
    for i, (a, x) in enumerate(zip(allr, sw)):   # per rank: after the drain, after the reconfigure, now (incl. peak)
        print0(f"MBSW switch {phase} memory rank {i}: " + "; ".join(x["mem_log"]) + f"; first window: {a['mem_now']}",
               console=True)
    assert all(a["graphs"] == x["graphs"] for a, x in zip(allr, sw)), \
        "MBSW: torch.compile graphs compiled after the switch (a geometry was not pre-warmed)"


@torch.no_grad()
def _mbsw_param_digest(params):   # host copies: the pre-warm must not hold a second set of parameters on the GPU
    return [p.detach().to("cpu", copy=True) for p in params]


def _mbsw_memline() -> str:
    st = torch.cuda.memory_stats(device)
    return (f"alloc {st.get('allocated_bytes.all.current', 0) / 2**30:.2f} reserved "
            f"{st.get('reserved_bytes.all.current', 0) / 2**30:.2f} peak {st.get('allocated_bytes.all.peak', 0) / 2**30:.2f}"
            f" GiB retries {st.get('num_alloc_retries', 0)}")


@contextmanager
def _mbsw_substep(where: str, log: list):
    """A labelled pre-warm / switch sub-step: an OOM names it; afterwards the allocator is released and its memory
    (allocated, reserved, peak, retries on this rank) is recorded."""
    try:
        yield
    except torch.OutOfMemoryError:
        print(f"MBSW OOM rank {rank} in sub-step '{where}': {_mbsw_memline()}", flush=True)
        raise
    gc.collect()
    torch.cuda.empty_cache()
    log.append(f"{where}: {_mbsw_memline()}")


def mbsw_prewarm_batch():
    """The pre-warm's training tick: the first training tick's rows (inputs, targets), the rows tick 0 trains on.
    Read with the frozen distributed_data_generator over the frozen loader's files and batch size by a private
    generator that is closed at once, so every rank holds the same full batch as the real loader gives it at tick 0
    (each rank then slices by role: first stage / PIPE_LOCAL_IDS the inputs, last stage the targets). The run's own
    train_loader is created later by the frozen "data + clock" block, from the files, so the training order, the
    loader position and the shard starts are those of a run without PIPE_MBSW_SCHEDULE. No RNG is drawn."""
    loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    try:
        x, y = next(loader)
    finally:
        loader.close()
    assert x.shape == y.shape == (ROWS_PER_TICK, SEQ_LEN), (x.shape, y.shape)
    return x, y


def mbsw_prewarm(schedule, optimizers, optimizer2, masters, train_steps):
    """_mbsw_prewarm_body, exception-safe (feat/comp-tables fix round 2, item 2): if it raises, the predictor-state
    scratch levels it entered, the rehearsal flag and the simulation flag are put back before the exception
    propagates, so a caller that catches it cannot send real frames to scratch state. Resuming training after a
    failed rehearsal is NOT supported: the rehearsed phase's knobs, the schedule state, codec counters and RNG are
    restored only on success (review of c464d3c, item 7); the trainer propagates the exception and stops."""
    global simulating
    depth0, sim0 = _PRED_DEPTH[0], simulating
    try:
        return _mbsw_prewarm_body(schedule, optimizers, optimizer2, masters, train_steps)
    except BaseException:
        try:
            codec_pred_state_unwind(depth0)
        finally:
            MBSW_STATE["prewarm"] = False
            simulating = sim0
        raise


def _mbsw_prewarm_body(schedule, optimizers, optimizer2, masters, train_steps):
    """Before the clock: compile every later phase's message shape (stage graphs for training forward, replay,
    backward, loss head and val readout; codec and fused class coder at that frame size; NCCL channels), by
    running one drained tick of real pipeline ops on training tokens (mbsw_prewarm_batch: tick 0's rows) with the
    optimizer step replaced by discarding the gradients, then one short val readout. Everything it touches is put
    back (parameters checked equal, schedule state, codec seed / statistics / counters, RNG, meter), and the
    phase-0 shapes are re-declared."""
    global simulating
    # The n-gram run rehearses the first geometry too: both sizes must be ready at clock start.
    phases = MBSW_PHASES if PIPE_NGRAM_HEAD else MBSW_PHASES[1:]
    todo, seen = [], [] if PIPE_NGRAM_HEAD else [tuple(MBSW_PHASES[0][1][k] for k in MBSW_COMPILE_KNOBS)]
    for t1, ph in phases:
        key = tuple(ph[k] for k in MBSW_COMPILE_KNOBS)
        if key not in seen:
            seen.append(key)
            todo.append(ph)
    if not todo:
        return
    todo.sort(key=lambda ph: -ph["rows"])   # largest geometry first
    st = schedule.stage
    assert schedule.nf == schedule.nb == 0 and not schedule.inputs and schedule.tm_t0 is None
    saved_dict = {k: (type(v)(v) if isinstance(v, (dict, list)) else v) for k, v in schedule.__dict__.items()}
    saved_comp = schedule.comp
    saved_stash = (schedule.stash.current, schedule.stash.dirty, schedule.stash.versions_made, schedule.stash.pred)
    saved_codec = (_CODEC_SEQ[0], _HUFF_CHECKED[0], CODEC_TIME[0],
                   {k: (v.clone() if torch.is_tensor(v) else v) for k, v in _CODEC_STATS.items()}, dict(_HCF_STATS))
    saved_counters = (_REPLAY_SKIPPED[0], collections.Counter(_GF_STATS))   # end-of-run lines exclude the pre-warm
    saved_meter = (st.wire_bits, st.arrives_at, dict(st.sent_at), simulating)
    saved_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(device))
    saved_asm = _codec_state_save()   # assembly: rANS / E8 / R1 counters, tables, switch-off records, CODEC_TIME
    ptr = getattr(stage_mod, "ptr", None)
    saved_ptr = (ptr.diag.clone(), getattr(ptr, "band_sum", None)) if ptr is not None else None
    before = _mbsw_param_digest(masters)
    simulating = False
    MBSW_STATE["prewarm"] = True

    def discard(t, c, **kw):   # grads of the pre-warm tick never reach the optimizer
        for p in masters:
            p.grad = None

    x, y = mbsw_prewarm_batch()   # training rows: no validation token goes through a gradient-enabled pass
    for ph in todo:
        torch.cuda.synchronize(device)
        dist.barrier()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        g0, j0, t_start = _mbsw_compiles(), len(_MBSW_JIT), time.perf_counter()
        mem = [f"start: {_mbsw_memline()}"]
        _pred_state_scratch_enter()      # feat/comp-tables fix round 2, item 1: this phase's rehearsal on its own empty
        # scratch level (its loopback pre-warm enters one more); never the state an earlier phase's rehearsal left
        with _mbsw_substep("install", mem):
            schedule.comp = StageComp([], rank, OptimizerClock(1, world_size).delays)   # no EF / WP state touched
            mbsw_apply_phase(ph, 0, schedule, optimizers, optimizer2, masters, train_steps, _stage_args, transport,
                             lambda: _wire_example()[0].shape, on_update=discard)
        with _mbsw_substep("codec pre-warm", mem):
            codec_prewarm_installed(device)    # assembly: every codec pre-warm (rANS, class coder, E8, R1, gpufuse) and
            # a synthetic pack / unpack of both legs at the installed phase's knobs and frame size
        with ngram_rehearsal(ptr) if PIPE_NGRAM_HEAD and ptr is not None else nullcontext():
            with _mbsw_substep("training tick", mem):        # forwards, replays, backwards (as a training tick: grad on)
                schedule.step(0, x if (stage_mod.is_first or PIPE_LOCAL_IDS) else None,
                              y if stage_mod.is_last else None, val_next=True, drain=True)
                discard(0, 0)
                assert schedule.nf == schedule.nb == schedule.mb_end(0) and not schedule.held and not schedule.recv_posted
                schedule.inputs.clear(); schedule.targets.clear(); schedule.shard_starts.clear()
                schedule.input_tail = schedule.target_tail = None
            with _mbsw_substep("val readout", mem):
                # validation rows on purpose: a no-grad forward-only readout, the same kind of validation forward tick 0's
                # frozen val section runs anyway (no gradient, no weight or state change)
                n_val = min(val_inputs.size(0), 2 * mbs + 8)
                with torch.no_grad():                         # as the frozen val section: no autograd graph
                    if PIPE_NGRAM_HEAD:
                        schedule.validation_pair_pending = True  # also warm the optional second precision
                    schedule.eval_readout(val_inputs[:n_val], val_targets[:n_val], schedule.stash.latest())
                torch.cuda.synchronize(device)
                schedule.stash.restore()
                schedule.stash.current, schedule.stash.dirty, schedule.stash.pred = None, True, {}   # free the version
        _pred_state_scratch_exit()       # (the phase's scratch level dropped; on an exception: mbsw_prewarm unwinds)
        dist.barrier()
        peak, retries = _mbsw_mem()
        print(f"MBSW prewarm rank {rank} rows {mbs}: {time.perf_counter() - t_start:.2f} s, +{_mbsw_compiles() - g0} "
              f"torch.compile events (graphs + frames + inductor kernels), +{len(_MBSW_JIT) - j0} Triton JIT compiles, peak allocated {peak:.2f} GiB, "
              f"alloc retries {retries}; memory per sub-step: " + "; ".join(mem), flush=True)
    # phase 0 shapes and the startup schedule state
    mbsw_install(MBSW_PHASES[0][1])
    schedule.__dict__.clear()
    schedule.__dict__.update({k: (type(v)(v) if isinstance(v, (dict, list)) else v) for k, v in saved_dict.items()})
    schedule.comp = saved_comp
    schedule.stale = []                 # staleness / timing windows start clean (the pre-warm appended to them)
    schedule._timing_reset()
    if schedule.rows is not None:
        schedule.rows = RowCheck(rank, world_size)
    schedule.stash.current, schedule.stash.dirty, schedule.stash.versions_made, schedule.stash.pred = saved_stash
    schedule.stash.restore()
    schedule.mbsw_prepare_stage(*_stage_args())
    for opt in optimizers:   # (all phases share the Muon objects) phase 0's refresh period and base LR
        if MUON_PLUS and isinstance(opt, Muon) and getattr(opt, "plus", None) is not None:
            opt.plus["soap_refresh"] = muon_plus_options(schedule.clock.updates_per_tick)["soap_refresh"]
    for group in optimizer2.param_groups:
        group["initial_lr"] = PIPE_LR_MUON
    transport.warmup(rank, world_size, _wire_example()[0].shape, device)
    _CODEC_SEQ[0], _HUFF_CHECKED[0], CODEC_TIME[0] = saved_codec[:3]
    _CODEC_STATS.clear(); _CODEC_STATS.update(saved_codec[3])
    _HCF_STATS.clear(); _HCF_STATS.update(saved_codec[4])
    _REPLAY_SKIPPED[0] = saved_counters[0]
    _GF_STATS.clear(); _GF_STATS.update(saved_counters[1])
    _codec_state_load(saved_asm)   # assembly (after phase 0's install: CODEC equals the saved knobs)
    _r1_bufs_prune()
    st.wire_bits, st.arrives_at = saved_meter[:2]
    st.sent_at.clear(); st.sent_at.update(saved_meter[2])
    simulating = saved_meter[3]
    torch.set_rng_state(saved_rng[0]); torch.cuda.set_rng_state(saved_rng[1], device)
    if saved_ptr is not None:
        ptr.diag.copy_(saved_ptr[0]); ptr.band_sum = saved_ptr[1]
    assert all(torch.equal(a, p.detach().cpu()) for a, p in zip(before, masters)) and all(p.grad is None for p in masters)
    del before
    MBSW_STATE["prewarm"] = False
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"MBSW prewarm rank {rank} done, back at phase 0: {_mbsw_memline()}", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    dist.barrier()


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1
if CODEC_ON:                                  # feat/comp-e8: no dither seed shared by two (rank, leg) streams
    # assembly: the same phase plan the pre-warm ran (_PHASE_PLAN), its worst phase for all ticks (+ the pipeline's
    # fill / cross-tick margin), with the physical validation messages (stream context overlap and padding included)
    codec_check_seed_budget(PIPE_TRAIN_STEPS, [CODEC["MSG_ROWS"]], trials=num_trials,
                            **codec_seed_budget_plan(PIPE_TRAIN_STEPS, val_tokens // SEQ_LEN))

for _ in range(num_trials):
    _REPLAY_SKIPPED[0] = 0          # FAST_REPLAY_SKIP_PACK: the end-of-run count is per trial
    codec_pred_state_reset()        # feat/comp-tables: every trial starts with empty predictor state on every rank


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = PIPE_TRAIN_STEPS

    # Stage-local initialization uses disjoint streams, reproducible across matched real runs.
    if init_seed is not None:
        torch.manual_seed(init_seed + (rank + _ * world_size) * 1_000_003)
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
    tail_start = _env("TAIL_EMA_START", 0, int)
    tail = None
    paired_raw = _env("TAIL_EMA_RAW", False, bool)
    if tail_start:
        tail = TailEMA(schedule.stash.masters, stage_mod.embed.weight if stage_mod.is_first else None, tail_start,
                       _env("TAIL_EMA_HORIZON", 150., float), _env("TAIL_EMA_MIX", 0.6, float))
        print0(f"TAIL_EMA start={tail_start} horizon={1/tail.alpha:g} mix={tail.mix:g} paired_raw={paired_raw}",
               console=True)
    elif paired_raw:
        raise ValueError("TAIL_EMA_RAW requires TAIL_EMA_START")
    raw_first = scored_first = None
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
    # feat/pipe-mbswitch: compile the later geometries before the clock; read back phase 0 as applied
    mbsw_phase, mbsw_pending, mbsw_ready = 0, None, []   # current switch record; records waiting for their val
    if PIPE_NGRAM_HEAD and stage_mod.is_last:
        stage_mod.ptr.ng_counts = NgramCounts()
        stage_mod.ptr.ng_diag.zero_()
    if MBSW_ON:
        assert num_trials == 1, "PIPE_MBSW_SCHEDULE runs one trial"
        mbsw_prewarm(schedule, optimizers, optimizer2, masters, train_steps)
        _applied, _ = mbsw_applied(schedule, optimizers, optimizer2)
        print0(f"MBSW applied phase 0 at tick 0: " + mbsw_plan_text(_applied), console=True)
        assert _applied == MBSW_PLAN[0], ("MBSW: applied phase 0 differs from its plan", _applied, MBSW_PLAN[0])
        print0(f"MBSW compiled graphs before the clock: {_mbsw_compiles()} (rank 0)", console=True)
    if PIPE_NGRAM_HEAD:
        if stage_mod.is_last:
            # First validation reads an already allocated, empty live table.
            stage_mod.ptr.ng_counts.allocate(device)
        if MBSW_ON:
            ngram_warm_optimizer(optimizers)
            ngram_compile_start = (_mbsw_compiles(), len(_MBSW_JIT))
    codec_pred_state_check_live("the first training tick")   # feat/comp-tables fix round 2, item 2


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
    next_batch = None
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
                raw_sum = None
                if paired_raw and tail.averages is not None:
                    raw_sum = ptr_band_readout(schedule, schedule.paired_raw_sum, step, "raw", val_inputs, val_targets)
                if A5["PTR"] and stage_mod.is_last:
                    stage_mod.ptr.diag.zero_()
                    if PIPE_NGRAM_HEAD:
                        stage_mod.ptr.ng_diag.zero_()
                weights_label = "tail" if tail is not None and tail.averages is not None else "raw"
                val_loss += ptr_band_readout(schedule, schedule.eval_val, step, weights_label, val_inputs, val_targets, tail)
                if paired_raw:
                    pair = torch.stack([val_loss if raw_sum is None else raw_sum, val_loss]) / val_tokens
                    dist.broadcast(pair, src=world_size - 1)
                    raw_value, score = pair.tolist()
                    if raw_first is None and raw_value <= TARGET_LOSS:
                        raw_first = step
                    if scored_first is None and score <= TARGET_LOSS:
                        scored_first = step
                    print0(f"TAIL_EMA step:{step} raw_val_loss:{raw_value:.8f} scored_val_loss:{score:.8f} "
                           f"raw_N:{raw_first} scored_N:{scored_first}", console=True)
            if PIPE_NGRAM_HEAD:
                ngram_val_report(step)
            if A5["PTR"] and stage_mod.is_last:   # the last rank's own stdout (print0 logs on rank 0 only)
                print(f"[stage {rank}] " + ptr_diag_line(stage_mod.ptr, step), flush=True)
            if CODEC_ON and CODEC["ANS"] not in ("0", ""):   # feat/comp-rans: every rank's own stdout, clock stopped
                print(codec_ans_line(f"val cut step:{step}"), flush=True)
            if CODEC_ON and CODEC["DIAG"]:   # assembly: exactly-zero channels / frames (one collective, every rank)
                for _l in codec_zero_lines():
                    print0(_l, console=True)
            if CODEC_ON and CODEC["HUFF_CLASS_FUSED"]:   # every rank's own stdout, clock stopped
                print(codec_fused_line(f"val cut step:{step}"), flush=True)
            if _E8_STATS or (CODEC_ON and (_lattice(False) or _lattice(True))):   # E8 codes and clamps (also after the
                                                                                 # knobs turned off); raises on an alarm
                print(codec_e8_line(f"val cut step:{step}"), flush=True)
            if CODEC_FWD_PRED_ON:                        # feat/comp-r1: likewise (cumulative, this rank)
                print(codec_r1_line() + f" (val cut step:{step})", flush=True)
            if CODEC_ON and any(_GF_STATS.values()):     # feat/comp-gpufuse, every rank, clock stopped
                print(codec_gpufuse_line(f"val cut step:{step}"), flush=True)
            if PIPE_NGRAM_HEAD and MBSW_ON:
                ngram_check_compiles(ngram_compile_start, f"step {step}")
            if MBSW_ON:   # feat/pipe-mbswitch: row accounting, compiles, and the report of a switch (clock stopped)
                if mbsw_pending is not None and "first" in mbsw_pending:
                    mbsw_ready.append(mbsw_pending)
                    mbsw_pending = None
                mbsw_val_report(step, schedule, optimizers, optimizer2, mbsw_ready, mbsw_phase)
                mbsw_ready = []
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
            # ===== FROZEN: clock restart — do not edit between these markers =====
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
        if MBSW_ON and step in MBSW_TICKS:   # feat/pipe-mbswitch: install the next phase, on the clock
            t_sw = time.perf_counter()
            mbsw_pending["mem_before"] = _mbsw_mem()
            mbsw_mem_log = [f"drained: {_mbsw_memline()}"]
            torch.cuda.reset_peak_memory_stats(device)
            mbsw_phase += 1
            MBSW_STATE["phase"] = mbsw_phase
            with _mbsw_substep("reconfigure", mbsw_mem_log):   # old stage / transport buffers dropped, cache released
                clock, set_hparams, optimizer_update = mbsw_apply_phase(
                    MBSW_PHASES[mbsw_phase][1], step, schedule, optimizers, optimizer2, masters, train_steps,
                    _stage_args, transport, lambda: _wire_example()[0].shape)
            mbsw_pending["mem_log"] = mbsw_mem_log
            updates_per_tick = clock.updates_per_tick
            mbsw_pending.update(hcf0={k: _HCF_STATS[k] for k in ("enc_fallback", "dec_fallback", "declined")},
                                reconfigure=time.perf_counter() - t_sw, t_end=time.perf_counter(),
                                graphs=_mbsw_compiles(), jit0=len(_MBSW_JIT), phase=mbsw_phase)

        # --------------- TRAINING SECTION -----------------
        if next_batch is None:
            inputs, targets, shard_switch = next_train_tick(train_loader, batch_size)
        else:
            inputs, targets, shard_switch = next_batch
            next_batch = None
        # the next loop iteration runs val iff (same cadence as the frozen val block)
        nxt = step + 1
        nxt_freq = 10 if WAN_MODE == "on" else (125 if nxt / train_steps < 0.9 else 25)
        val_next = nxt == train_steps or nxt % nxt_freq == 0
        # optimizer updates happen inside step(), at this rank's update points
        stop = PIPE_STOP_AFTER > 0 and step + 1 == PIPE_STOP_AFTER
        switch_next = MBSW_ON and nxt in MBSW_TICKS and not stop   # feat/pipe-mbswitch: drained cut before a switch
        future_cut = val_next and not stop and not switch_next and nxt < train_steps
        if schedule.cut_advance:
            schedule.cut_val_messages = math.ceil(val_inputs.size(0) / val_message_stride()) if future_cut else 0
        if future_cut and (schedule.cut_lookahead or (schedule.cut_val_messages and stage_mod.is_first)):
            next_batch = next_train_tick(train_loader, batch_size)
            schedule.cut_next_inputs = next_batch[0]
        t_tick = time.perf_counter()
        schedule.step(step, inputs if (stage_mod.is_first or PIPE_LOCAL_IDS) else None,
                      targets if stage_mod.is_last else None, val_next=val_next, drain=stop or switch_next,
                      shard_switch=shard_switch, switch=switch_next)
        if switch_next:
            if mbsw_pending is not None and "first" in mbsw_pending:   # the previous switch's val is still to come
                mbsw_ready.append(mbsw_pending)
            mbsw_pending = dict(tick=nxt, partial=schedule.mbsw_finish_drain(step), A=schedule.A,
                                drained=schedule.mbsw_counts[rank], drain=time.perf_counter() - t_tick)
        elif MBSW_ON and mbsw_pending is not None and mbsw_pending.get("t_end") and "first" not in mbsw_pending:
            mbsw_pending["first"] = time.perf_counter() - mbsw_pending["t_end"]   # refill: the phase's first tick
        if tail is not None:
            tail.update(step + 1)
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
                        if PIPE_NGRAM_HEAD:
                            stage_mod.ptr.ng_diag.zero_()
                    stop_val = schedule.eval_val(val_inputs, val_targets, tail if PIPE_NGRAM_HEAD else None) / val_tokens
                if A5["PTR"] and stage_mod.is_last:
                    print(f"[stage {rank}] " + ptr_diag_line(stage_mod.ptr, step + 1), flush=True)
                if PIPE_NGRAM_HEAD:
                    ngram_val_report(step + 1)
                dist.broadcast(stop_val, src=world_size - 1)
                print0(f"STOP val_loss at step:{step + 1} {stop_val.item():.5f}", console=True)
            break
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

    if PIPE_NGRAM_HEAD and MBSW_ON:
        ngram_check_compiles(ngram_compile_start, "end of run")
    schedule.finish()   # put the master parameters back into the module (next trial re-inits them)
    if MBSW_ON:   # feat/pipe-mbswitch: the last phase's memory
        _mem = [None] * world_size
        dist.all_gather_object(_mem, _mbsw_mem())
        print0(f"MBSW memory phase {mbsw_phase}: peak allocated GiB per rank {[round(m[0], 2) for m in _mem]}, "
               f"alloc retries {[m[1] for m in _mem]}", console=True)
    if CODEC_ON and CODEC["ANS"] not in ("0", ""):
        print(codec_ans_line("end of run"), flush=True)
    if CODEC_ON and CODEC["HUFF_CLASS_FUSED"]:
        print(codec_fused_line("end of run"), flush=True)
    if _E8_STATS or (CODEC_ON and (_lattice(False) or _lattice(True))):   # feat/comp-e8: as at the val cut
        print(codec_e8_line("end of run"), flush=True)
    if CODEC_FWD_PRED_ON:
        print(codec_r1_line() + " (end of run)", flush=True)
    if FAST_REPLAY_SKIP_PACK or _REPLAY_SKIPPED[0]:
        print(f"FAST_REPLAY_SKIP_PACK rank {rank}: {_REPLAY_SKIPPED[0]} replay packs skipped (end of run)", flush=True)
    if codec_tables_in_run():   # feat/comp-tables (a run constant: every rank or none takes the collective)
        print(codec_table_report() + " (end of run)", flush=True)
        _tf = [None] * world_size
        dist.all_gather_object(_tf, codec_table_fingerprints())
        print0(codec_table_agreement_line(_tf), console=True)
        _ta = [None] * world_size           # accounting: every rank learns every verdict, so all raise together
        dist.all_gather_object(_ta, codec_table_accounting())
        for _ok, _line in _ta:
            print0(_line, console=True)
        if not all(_ok for _ok, _ in _ta) and CODEC["FWD_TABLE_ACCOUNT"] == "strict":
            raise RuntimeError("CODEC_FWD_PRED tables: the end-of-run accounting does not add up (see the accounting "
                               "lines): some frames did not take the table path (CODEC_FWD_TABLE_ACCOUNT=strict)")
        for _phase, (_tx, _rx) in sorted(_LIFT_FRAME_COUNTS.items()):
            print(f"LIFT_CHECK schedule rank {rank} phase {_phase}: {_tx} outbound, {_rx} inbound training messages, "
                  f"{_LIFT_STATS.get(('checked', _phase), 0)} verified decodes", flush=True)
        if codec_lift_report():         # feat/comp-lift
            print(codec_lift_report() + " (end of run)", flush=True)
        if any(k for k in _LIFT if not k[1]) or codec_lift_in_run():    # (a run constant)
            _lf = [None] * world_size
            dist.all_gather_object(_lf, codec_lift_fingerprints())
            print0(codec_lift_agreement_line(_lf), console=True)
    if CODEC_ON and any(_GF_STATS.values()):
        print(codec_gpufuse_line("end of run"), flush=True)

dist.destroy_process_group()
