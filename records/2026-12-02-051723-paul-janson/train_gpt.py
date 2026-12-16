"""
train_gpt_ff5rm_t2550.py  --  train_gpt_ff5rm_t2425.py with stop step 2425 -> 2550, schedule horizon 2800 -> 2800 (make_stop.py)

train_gpt_ff5rm_t2425.py  --  train_gpt_ff4m_t2425.py + SOAP eigenbasis QR forced onto the GPU path on every machine (SOAP_CPU_QR = [False]); restart order fffffb and loss caps [16,14,12,10,8,6,3,2] kept, so the loss run reproduces the timed staleness (rank 6 tau 2)

train_gpt_ff4m_t2425.py  --  train_gpt_ff2m_t2425.py + last-rank critical path: SOAP refresh QRs on a side CUDA stream (last rank: launched next to the next parts), no unused weight snapshots, multi-tensor LAG prediction (make_r7.py)

train_gpt_ff2m_t2425.py  --  train_gpt_ff2_t2425.py + memory fix for 48 GB GPUs (make_memfix.py ROWS=64 OFFLOAD_MB=256 HEADROOM=18)

train_gpt_ff2_t2425.py  --  train_gpt_fze_t2425.py + fused head (make_head7.py) + dither-aware backward coder, links 1-6 -0.35 B/token (make_wire1.py 0.35) + branch gains folded into the output products, norm gains folded into the input products, fused q/k/v product, one-gather attention mask_mod, 64-blocks attention mask (bwd tiles 32/64/64/32/3/4), last-stage MLP bias in the product (make_blk1.py)

train_gpt_tmp_f2b.py  --  train_gpt_tmp_f2a.py + dither-aware backward coder (make_wire1.py: code rows conditioned on 8 dither bins, lossless), backward budgets of links 1-6 -0.35 B/token

train_gpt_tmp_f2a.py  --  train_gpt_fze_t2425.py + fused head logits pass, no logits in HBM (make_head7.py FUSED=2)

train_gpt_fze_t2425.py  --  train_gpt_fzd1_t2425.py + last-rank optimizer update launched inside LastLazy.backward (make_early_upd.py)

train_gpt_fzl28_t2425.py  --  train_gpt_t5_fzl28_t2425.py + head kernel writes the sampled rows itself (make_head5.py)

train_gpt_t5_fzl28_t2425.py  --  train_gpt_t4_fzl28_t2425.py + banded block-mask builder (make_bandmask.py)

train_gpt_t4_fzl28_t2425.py  --  train_gpt_t3_fzl28_t2425.py + one microbatch per step, last rank in 2 parts (make_m1split.py), caps [16, 14, 12, 10, 8, 6, 4, 2], AHEAD 20

train_gpt_t3_fzl28_t2425.py  --  train_gpt_t2_fzl28_t2425.py + step-time variant: WARMCAPS=8,7,6,5,4,3,2,1 AHEAD=9 EXTRA=12

train_gpt_t2_fzl28_t2425.py  --  train_gpt_t1_fzl28_t2425.py with stop step 1750 -> 2425, schedule horizon 2000 -> 2800 (make_stop.py)

train_gpt_t1_fzl28_t2425.py  --  train_gpt_l1m1w.py with wire budgets x 0.65, boundary rank 26 (make_lite.py)

train_gpt_l1m1w.py  --  train_gpt_l1.py with 1 microbatches per step and a chunked head (make_m2.py CHUNK=16384)

train_gpt_l1.py  --  train_gpt_n30hmdw20_t1750.py + per-stage loop counts [1, 1, 1, 1, 1, 1, 1, 1] (make_loops.py)

train_gpt_n30hmdw20_t1750.py  --  train_gpt_n30hmd20_t1750.py with pointer n-gram ids that do not wrap around at the start of a microbatch

train_gpt_n30hmd20_t1750.py  --  train_gpt_n30hmd_t2300.py with stop step 2300 -> 1750, schedule horizon 2600 -> 2000 (make_stop.py)

train_gpt_n30hmd_t2300.py  --  train_gpt_n30hd_t2300.py + exact n-gram match bonuses in the copy pointer (make_cpbonus.py SCALE=4.0 EST=256 INIT=(0.0, 0.0, 0.0, 0.0))

train_gpt_n30hd_t2300.py  --  train_gpt_rq27fb7mufa3xr_t2300.py + copy pointer on the last stage (make_cplm.py KEYCODE=4 GATE=ext EVALBAND=16384 BANDTEST=())

train_gpt_rq27fb7mufa3xr_t2300.py  --  train_gpt_rq27fb7mufa3x_t2300.py + SOAP eigenbasis QR on CPU threads between two optimizer steps (make_cpuqr.py THREADS=8 ROBUST=1)

train_gpt_rq27fb7mufa3x_t2300.py  --  train_gpt_rq27fb7mufa3_t2300.py + loss runs: a middle rank below its cap waits for its next forward (exact timed depths on any hardware)

train_gpt_rq27fb7mufa3_t2300.py  --  train_gpt_rq27fb7mu_t2300.py + attention kernel: forward tile 64x64 (3 stages, 4 warps), nothing else

train_gpt_rq27fb7mu_t2300.py  --  train_gpt_rq27fb7m_t2300.py on the frozen blocks of the organizers' script as of 2026-11-28 (per-stage parameter budget block, steady-state block; docs/scripts/port_frozen.py)

train_gpt_rq27fb7m_t2300.py  --  train_gpt_rq27fb7_t2300.py + in-flight caps [16, 14, 12, 10, 8, 6, 4, 2], restart order fffffb, loss-run caps [16, 14, 12, 10, 8, 6, 3, 2], loss runs: middle ranks forward-first (cap-bound depth)

train_gpt_rq27fb7_t2300.py  --  train_gpt_rq27fcas2600_t2300.py + MLP input-layer bias outside the GEMM on the last stage

train_gpt_rq27fcas2600_t2300.py  --  split [1,1,1,1,2,6,6,6], fwd3 + dcsg + dcb, gen-3 backward P=27f, one NCCL channel, alternating pick with fixed restart order, schedule horizon 2600, stop at 2300 (validations every 25 steps from step 2075 on)

rq27f_a.py  --  rq27f_f.py + alternating pick, early-posted forward receive (make_alt.py)

rq27f_f.py  --  rq27f_4.py + fixed order of the held messages after a restart (make_first.py ORDER=fffffb)

rq27f_3.py  --  rq27f_2.py + one NCCL point-to-point channel (make_nch.py)

rq27f_2.py  --  rq27f_1.py + receiver-side boundary bias (make_dcb.py LR=scalar)

rq27f_1.py  --  generation-2 build (docs/scripts/build_g2.sh, optimizer variant: none)

rq27f_1_9dcsg.py  --  rq27f_1_6compute.py + no gradient for the common vector of a boundary message (make_dcsg.py DCG=0.0)

rq27f_1_9rot.py  --  rq27f_1_6compute.py + rotary cos/sin tables built once (make_rot.py CAP7=2)

rq27f_1_7mask.py  --  rq27f_1_6compute.py + direct block-mask construction (make_mask.py)

rq27f_1_6compute.py  --  rq27f_1_5klt.py + compute speedups (make_compute.py NOCK=7:all STAGGER=1 TF32=1 BATCH=1)

rq27f_1_5fwd3.py  --  rq27f_1_5klt.py + forward codec generation 3: robust absolute step (make_fwd3.py KAPPA=5.0)

rq27f_1_5bwd3.py  --  rq27f_1_5klt.py + backward codec generation 3: absolute step, class-conditional fixed tables (make_bwd3.py)

rq27f_1_5klt.py  --  rq27f_1_4budget.py + per-message KLT of the wire coordinates and log-grid scales (make_klt.py RC=1 FMULT=1.0 BMULT=1.0)

rq27f_1_4budget.py  --  rq27f_1_3lanes.py + per-link budgets and rate control (make_budget.py FWD=17.8,17.7,17.4,16.7,16.4,17.0,22.35 BWD=15.65,9.2,9.3,9.6,10.3,10.6,10.0 MARGIN=0.998)

rq27f_1_3lanes.py  --  rq27f_1_2dither.py + rANS lanes of 64 tokens (make_lanes.py LANES=64 FWD=22.35 BWD=15.65)

rq27f_1_2dither.py  --  rq27f_1_1resume.py + dithered backward quantizer (make_dither.py LAM=4.95 BUDGET=15.9 DIAG=0)

rq27f_1_1resume.py  --  train_gpt_lr_hc030_t2500.py + cheap restart after a validation (make_resume.py)

train_gpt_lr_hc030_t2500.py  --  train_gpt_lr_hc030_h2950.py stopped at step 2500 (schedules still on horizon 2950)

train_gpt_lr_hc030_h2950.py  --  train_gpt_xf36b_loophc_hc015_h2950.py + lr variant: hc_lr=0.03

train_gpt_xf36b_loophc_lr010_h2950.py  --  train_gpt_xs36b_loophc_lr010_h2950.py + no-drain validation (pipeline frozen across validations, make_freeze.py)

train_gpt_ar_loophc.py  --  train_gpt_xs_bl5ns_h2750.py + in-stage per-loop hyper-connections (per-loop RMSNorm gains, per-loop attn/mlp branch scales, loop-2 input g*x + b*x0)

train_gpt_xc_bl3.py  --  train_gpt_xc_bl2.py + depth 1,1,1,2,3,4,6,6

train_gpt_xc_bl2.py  --  train_gpt_xc_a.py + back-loaded depth 1,1,2,3,3,4,5,5

train_gpt_xd_mt2.py  --  train_gpt_x64_fast.py + delay correction (SP=0.0 SPB=0.0 LRS=0 LRP=1.0 MU=0.0 DC=0.0 LAG=1 MUS=0 AB=0 MT=2 MTCAP=1.0 G3=8.0 KAPPA=0.85)

train_gpt_x64_fast_ck.py  --  train_gpt_x64_fast.py + full-block activation recompute

train_gpt_x64_fast.py  --  c3.py + weight stashing (consistent stale gradients)

c3.py  --  c2.py + overlapped out-of-order pipeline (extra in-flight 8, max 4 step ahead)

c2.py  --  c1.py + lean wire codec (no host syncs on send, one on receive)

c1.py  --  train_gpt_fin_h2750.py + local token ids, 4 padded microbatches, fwd budget 40.0

train_gpt_fin_h2750.py  --  cmp_h2750.py + lossless rANS entropy coding of every wire message (per-column frequency tables from each message, 16-token lanes, Triton enc/dec).

train_gpt_cmp_lcng_lr0012_h2500.py  --  cmp_lr0012_h2500.py + ngram(mlp), longctx window 4096

cmp_t3.py  --  train_gpt_se_ve_docgate.py + track-3 recipe: powercool 1.2, mu_cool 200, cautious wd, tail-EMA 150 from 0.69

train_gpt_se_ve_docgate.py  --  Loop B + speedrun techniques: DOC_MASK, VALUE_EMB, ATTN_GATE

train_gpt_e9w512_loopB_3x2_dense_lr0085_h6000.py  --  loop transformer: 3 unique dense blocks per stage applied twice (48 effective layers), MLP hidden 4360, rank-64 wire 5b/4b, Muon 0.0085, 6000 steps

train_gpt_e9w512_L40_dense_lr0085_h6000.py  --  512 x 40 layers, rank 64, DENSE MLP (no factorization), hidden 2304, Muon 0.0085, 6000 steps

train_gpt_e9w512_L40_lr0085_h6000.py

train_gpt_e9w512_L40_r64.py  --  512 x 40 layers (5 per stage), rank 64, 5-bit fwd + 4-bit bwd (80 B) (MLP hidden 4104)

train_gpt_e9_w512.py  --  entry 9 (rank 160, 5-bit fwd + 4-bit bwd, async, h6500) at width 512; MLP widened to keep the parameter count (MLP hidden 28632)

train_gpt_kd_f5b4_a64r_h6500.py  --  6500-step horizon; otherwise as train_gpt_kb_f5b4_a64r.py  --  cross-step 1F1B, 8 microbatches (mbs 64, MLP recompute); 5-bit g32 forward (112 B) + 4-bit backward (82 B) = 194 B/token; entry-7 recipe, 6000 steps.

train_gpt_c_f5g32_b4.py  --  entry-7 recipe (6000 steps), 5-bit g32 forward (112 B), 4-bit stochastic backward.

train_gpt_spectron_r256_f6g32.py  --  6-bit forward wire: forward coordinates as packed signed 6-bit codes (round to nearest) with one
bf16 scale per 32 coordinates + exact uint16 token ids (132 B/token); backward unchanged (4-bit stochastic, 82 B).
Otherwise as train_gpt_spectron_r256_h6000.py (entry 7, 6000 steps).

train_gpt_spectron_r256_h6000.py  --  6000-step horizon; otherwise as train_gpt_spectron_r256.py  --  MLP factor rank 256 (paper ratio 0.25 x 1024), hidden width 18120; otherwise as
train_gpt_spectron_si_m2.py.

train_gpt_spectron_si_m2.py  --  as train_gpt_spectron_ffn_m2.py but with Spectron spectral init of the MLP factors (truncated SVD of the
baseline dense init, sqrt(S) absorbed into both factors; proj output factor zeroed).

train_gpt_spectron_ffn_m2.py  --  entry 6 with Spectron-style MLPs: each MLP matrix factorized at rank 160 (fc = w1 @ u1, proj = proj @ u2),
hidden width 29576 to use the parameter cap; factor updates are SOAP-Muon orthogonalized and spectrally renormalized
(lr * 2.0 / (sigma_A + sigma_B + 1), arXiv 2602.12429). 6500 steps.

(entry 6 header follows)
train_gpt_soap_f10_h6500.py  --  entry 5 + SOAP-Muon on all block matrices, basis refreshed every 10 steps, 6500-step horizon.

(entry 5 header follows)
train_gpt_gqa2_i8b4.py  --  entry 4 with a 4-bit gradient leg: forward coordinates stay int8 (164 B/token);
backward coordinates travel as packed 4-bit codes with stochastic rounding and a per-token bf16 scale, and no token ids
(82 B/token). Everything else is entry 4 unchanged.

(entry 4 header follows)
train_gpt_gqa2_int8.py  --  entry 3 (int8 wire) + grouped-query attention with 2 KV heads; freed params widen the MLP.

(parent header follows)
train_gpt_int8.py  --  entry 2 + int8 wire codec: the 160 boundary coordinates travel as int8 with a per-token bf16
scale (forward: round-to-nearest; gradient leg: stochastic rounding, unbiased); token ids stay exact. 164 B/token/leg
instead of 322. Everything else is entry 2 unchanged.

(entry 2 header follows)
train_gpt_submit2.py  --  Protocol NanoGPT entry 2: MAPL with rank-128 factorized anchors and hyper-connection scalars.

Every boundary sends the R_PROJ=160 coordinates of the stream (minus the sender's rank-128 token anchor) in a learned
orthonormal basis A_i (Stiefel manifold, SPEL) plus the token ids; the receiver reconstructs, adds its own anchor and
scales by alpha_m. Stage 0's anchor table is the token embedding (no full-rank embedding). Microbatch 16, 7500 steps,
square-root cooldown, Adam beta2 0.99, head lr 0.006, hyper-connection lr 0.005.

(development header follows)
train_gpt_proj_anchor128_fe_hc.py  --  rank-128 factorized-embedding rung + hyper-connection scalars.
At each boundary the sender transmits alpha_r*h_in + beta*block(h_eff) (minus its anchor) and the receiver feeds
alpha_m*(reconstruction + its anchor) to its block; 3 learnable scalars per boundary, all initialised to 1.

(previous rung's header follows)
train_gpt_proj_anchor128_fe.py  --  rank-128 anchor ladder rung + factorized embedding: stage 0's rank-128 anchor
table E_0 @ P_0^T IS the token embedding (no full-rank embedding); the freed 51.5M params widen the MLP.

(previous rung's header follows)
train_gpt_proj_anchor4.py  --  baseline + learned boundary projectors + rank-4 per-stage anchors.

Step 2 of the one-factor-at-a-time ladder (step 1: train_gpt_proj.py, projectors only). Every stage i owns a
rank-4 anchor table E_i (with a frozen orthonormal P_i): stage i subtracts E_i[tok] P_i^T before projecting,
stage i+1 adds E_{i+1}[tok] P_{i+1}^T after reconstructing; token ids ride in one extra bf16 slot. The token
embedding stays full-rank as in the baseline. FFN trimmed 4096 -> 3920 to pay for projectors + anchors.

(step 1 header follows)
train_gpt_proj.py  --  baseline + learned boundary projectors only (no anchors, no token ids on the wire).

Each boundary i sends the R_PROJ coordinates of the stage output in a learned orthonormal basis A_i (Stiefel
manifold, SPEL); the receiver reconstructs coords @ A_i^T. A_i is owned by the sending rank; its bf16 copy and the
receiver's partial gradient ride inside the metered payload on the first microbatches of each leg (header-tagged).
Everything else is the baseline: model, optimizers, lrs, schedule, mbs 8, 3000 steps. FFN trimmed 4096 -> 4024 to
pay for the 7 projectors.

Original header:
train_gpt.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
This version replaces data parallelism with real pipeline parallelism — one stage per rank
via torch.distributed.pipelining plus simulated slow links via receiver-side delays.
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
import triton
import triton.language as tl
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention, create_block_mask, _create_sparse_block_from_block_mask, AuxRequest
from torch.nn.attention.flex_attention import BlockMask
import torch.utils.checkpoint
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe
from torch.distributed.pipelining.schedules import _batch_p2p, _wait_batch_p2p
from torch.autograd import _unsafe_preserve_version_counter
import contextlib
import atexit
import threading
import copy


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
#          Projector configuration      #
########################################

MODEL_DIM = 512
VOCAB_SIZE = 50304
R_PROJ = 26            # boundary projector rank: wire carries 2*(R_PROJ+1) bytes/token each way (coords + token id)
R_ANCHOR = 128            # factorized anchor rank, 8 tables; E_0 @ P_0^T is also the token embedding
ANCHOR_LR = 0.3         # AdamW lr for the anchor tables (best in the 2000-step sweep, plateau 0.2-0.4)
KV_HEADS = 2            # key/value heads (8 query heads)
STAGE_LAYERS = [1, 1, 1, 1, 2, 6, 6, 6]     # transformer blocks per pipeline stage (back-loaded: stale early stages are thin)
LAYERS_PER_STAGE = 3
STAGE_LOOPS = 2          # each stage applies its block stack twice (shared weights)
STAGE_LOOPS_AT = [1, 1, 1, 1, 1, 1, 1, 1]   # ... per stage: the lightly loaded early ranks apply theirs more often
R_FFN = 256              # Spectron rank of each MLP matrix (fc = w1 @ u1, proj = proj @ u2)
FFN_HIDDEN = 3424       # MLP hidden of the blocks in multi-block stages
FFN_HIDDEN_THIN = 4712  # MLP hidden of the block of a one-block stage: keeps every stage >= 5% of the body parameters
                        # even if the hashed n-gram tables are not counted as body (Rule 2)
DOC_MASK = True
VALUE_EMB = True
X0_MIX = False
AR_VRES = False
AR_XLV = False
AR_LOOPHC = True
AR_DWA = False
ATTN_GATE = True
VE_SEP = 0
VE_DIM = VE_SEP or R_ANCHOR
NG_ROWS, NG_DIM = 16384, 64   # per-stage hashed n-gram table: rows per channel, dims
LONGCTX = 4096   # sliding window (tokens) of the microbatch-wide document-masked attention
EOT_ID = 50256          # <|endoftext|>: documents start here
SPEL_LR_SCALE = 0.1     # SPEL lr = SPEL_LR_SCALE * Muon lr

# Optimizer settings (tuned by a full-length 7000-step sweep; see the records README). Plain constants: this file
# reads no configuration from the environment.
HP = dict(
    muon_lr=0.010, spectron_mult=2.0, muon_wd=0.05, muon_mu=0.95, muon_mu_warmup=0,
    head_lr=0.006,            # baseline 0.004
    scalar_lr=0.015,          # RMSNorm gains and biases (baseline)
    hc_lr=0.03,              # hyper-connection scalars alpha_r / beta / alpha_m
    embed_lr=ANCHOR_LR, anchor_lr=ANCHOR_LR, spel_scale=SPEL_LR_SCALE,
    cooldown_frac=0.7, train_steps=2550, sched_steps=2800,
    adam_wd=0.001, schedule="power", cool_pow=1.2,   # cooldown shape: lr multiplier 1 - sqrt(t) over the last 70% of training
    adam_b1=0.8, adam_b2=0.99, adam_eps=1e-10, adam_mult=1.0,
    warmup=0, lr_floor=0.0, ns="baseline",
)
NS_COEFFS, NS_STEPS = ((3.4445, -4.7750, 2.0315), 5) if HP['ns'] == "quintic5" else ((2, -1.5, 0.5), 12)
HEADER = 8              # bf16 slots: 4 magic int16 + step (lo, hi) + leg kind + pad
EXTRA = HEADER + MODEL_DIM * R_PROJ
MAGIC = (0x4D41, 0x504C, 0x2D41, 0x5359)
KIND_A, KIND_G = 1, 2
# Cross-rank bookkeeping for the projector sync (see pack/unpack). The piggyback is tagged (magic, step, kind)
# because torch.distributed.pipelining re-runs shape inference on a torch.empty buffer after every eval<->train switch.
class WeightStash:
    """Per-stage weight versions for consistent backward passes of in-flight microbatches (see make_stash.py)."""

    def __init__(self):
        self.params = None              # set once the stage exists
        self.ver = 0
        self.snap = {}                  # version -> list of tensors (only versions still used in flight)
        self.users = {}                 # version -> in-flight chunks forwarded on it
        self.chunk_ver = {}             # chunk id -> version of its forward
        self.swaps = 0
        self.opt_ver = 0                # optimizer steps of this stage
        self.chunk_opt = {}
        self.gap_sum, self.gap_n = 0.0, 0
        self.dc, self.dc_ms = 0.0, None

    def take_tau(self) -> float:
        tau = self.gap_sum / max(self.gap_n, 1)
        self.gap_sum, self.gap_n = 0.0, 0
        return tau

    @torch.no_grad()
    def bump(self):
        """call right BEFORE the live parameters change"""
        if self.params is None:
            return
        if False and self.users.get(self.ver, 0) > 0:     # snapshots feed only the stale-backward swap (disabled below)
            self.snap[self.ver] = [p.detach().clone() for p in self.params]
        self.ver += 1

    def fwd(self, stg, c, *args, **kwargs):
        with torch.autograd.graph.saved_tensors_hooks(_off_pack, _off_unpack) if OFFLOAD[0] else contextlib.nullcontext():
            out = stg.forward_one_chunk(c, *args, **kwargs)
        if self.params is not None:
            self.chunk_ver[c] = self.ver
            self.chunk_opt[c] = self.opt_ver
            self.users[self.ver] = self.users.get(self.ver, 0) + 1
        return out

    def _load(self, src):
        with contextlib.ExitStack() as keep, torch.no_grad():
            for p in self.params:
                keep.enter_context(_unsafe_preserve_version_counter(p))
            for p, t in zip(self.params, src):
                p.copy_(t)

    def bwd(self, stg, c, **kwargs):
        if self.params is None or c not in self.chunk_ver:
            return stg.backward_one_chunk(c, **kwargs)
        v = self.chunk_ver.pop(c)
        self.gap_sum += self.opt_ver - self.chunk_opt.pop(c, self.opt_ver)
        self.gap_n += 1
        if False and v != self.ver:
            live = [p.detach().clone() for p in self.params]
            g0 = [None if p.grad is None else p.grad.detach().clone() for p in self.params] if self.dc else None
            self._load(self.snap[v])
            try:
                out = stg.backward_one_chunk(c, **kwargs)
            finally:
                self._load(live)
            if self.dc:                 # DC-ASGD-a: first-order correction of this microbatch's stale gradient
                with torch.no_grad():
                    if self.dc_ms is None:
                        self.dc_ms = [None] * len(self.params)
                    for i, (p, w1, w0, gb) in enumerate(zip(self.params, live, self.snap[v], g0)):
                        if p.grad is None:
                            continue
                        g = (p.grad if gb is None else p.grad - gb).float()
                        gg = g.square()
                        self.dc_ms[i] = gg.clone() if self.dc_ms[i] is None else self.dc_ms[i].lerp_(gg, 0.05)
                        p.grad.add_((self.dc * gg * (w1.float() - w0.float()) / (self.dc_ms[i].sqrt() + 1e-12)).to(p.grad.dtype))
            self.swaps += 1
        else:
            out = stg.backward_one_chunk(c, **kwargs)
        self.users[v] -= 1
        if self.users[v] == 0:
            del self.users[v]
            self.snap.pop(v, None)
        return out

STASH = WeightStash()

OFFLOAD = [0, 0]         # [min bytes, allocated bytes]: saved activations at least that large go to pinned host memory
                         # while the GPU has more than that allocated ([0, 0]: off; make_memfix.py)

def _off_pack(t):
    if (OFFLOAD[0] and t.is_cuda and t.numel() * t.element_size() >= OFFLOAD[0] and not isinstance(t, nn.Parameter)
            and torch.cuda.memory_allocated(t.device) > OFFLOAD[1]):
        c = torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device="cpu", pin_memory=True)
        c.copy_(t, non_blocking=True)            # same stream as every later use of t's memory: ordered
        return (t.device, c)
    return t

def _off_unpack(p):
    if isinstance(p, tuple):
        dev, c = p
        return c.to(dev, non_blocking=True)
    return p

SYNC = dict(A_out=None, A_in=None, a_ver=0, a_left=0, a_seen=0,
            grad_outbox=None, g_ver=0, g_left=0, g_seen=0, grad_inbox=None)
# Versioned, event-driven projector sync, independent of how microbatches of consecutive optimizer steps interleave.
# The owner tags A with its update count and attaches it to its next TWO forward messages after every update; the
# mirror adopts any newer version on arrival, before decoding that same message, so encoder and decoder always use
# the same basis for every microbatch. The mirror attaches each exported partial dL/dA (tagged with its export count)
# to its next two backward messages. Two copies, because the pipelining library's metadata inference may run (and
# drop) one forward/backward on a scratch buffer.

def sync_header(kind: int, ver: int, device) -> Tensor:
    vals = list(MAGIC) + [ver & 0x7FFF, (ver >> 15) & 0x7FFF, kind, 0]
    return torch.tensor(vals, dtype=torch.int16, device=device).view(torch.bfloat16)

def sync_header_ver(hdr: Tensor, kind: int):
    h = hdr.view(torch.int16).tolist()
    if tuple(h[:4]) != MAGIC or h[6] != kind:
        return None
    return h[4] + (h[5] << 15)

def orthonormal_columns(rows: int, cols: int, seed: int) -> Tensor:
    """(rows, cols) with orthonormal columns, seed-derived on CPU so every rank agrees."""
    gen = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(rows, cols, generator=gen))[0][:, :cols].contiguous()


def anchor_lookup(tokens: Tensor, E: Tensor, P: Tensor, dtype: torch.dtype) -> Tensor:
    """anchor[tok] = E[tok] @ P^T  -> [mbs, 1024, d]. On stage 0 this is also the token embedding."""
    return F.embedding(tokens, E.to(dtype)) @ P.to(dtype).T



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
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), None if self.bias is None else self.bias.type_as(x))

ROT_TABLES = {}     # (B, T, n_freq, device) -> (cos, sin): one pair per stage, shared by its Rotary modules

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    cos_t = sin_t = None      # [B, T, 1, dim/2] float32 tables for the training microbatch shape (plain tensors, set once)

    def set_tables(self, B: int, T: int):
        key = (B, T, self.angular_freq.numel(), self.angular_freq.device)
        if key not in ROT_TABLES:
            pos = torch.arange(B * T, dtype=torch.float32, device=self.angular_freq.device).view(B, T)   # contiguous across rows
            theta = (pos[..., None] * self.angular_freq)[:, :, None, :]
            ROT_TABLES[key] = (theta.cos(), theta.sin())
        self.cos_t, self.sin_t = ROT_TABLES[key]

    def forward(self, x_BTHD: Tensor):
        B, T = x_BTHD.size(0), x_BTHD.size(1)
        if self.cos_t is not None and self.cos_t.size(0) == B and self.cos_t.size(1) == T:
            cos, sin = self.cos_t, self.sin_t
        else:
            pos = torch.arange(B * T, dtype=torch.float32, device=x_BTHD.device).view(B, T)   # contiguous across rows
            theta = (pos[..., None] * self.angular_freq)[:, :, None, :]
            cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

# FlexAttention kernel options (same math, different tiling of the forward kernel)
FLEX_KERNEL = dict(fwd_BLOCK_M=64, fwd_BLOCK_N=64, fwd_num_stages=3, fwd_num_warps=4,     # backward tiles fit the 64-blocks (make_blk1.py)
                   bwd_BLOCK_M1=32, bwd_BLOCK_N1=64, bwd_BLOCK_M2=64, bwd_BLOCK_N2=32, bwd_num_stages=3, bwd_num_warps=4)

def _lin(m: nn.Linear, x: Tensor, gi: Tensor = None, go: Tensor = None):
    """go * m(x * gi) as one product: the preceding norm's gains gi folded into the weight's input columns and the branch
    gain go into its output rows, in float32, rounded once to x's dtype (same math as before; see make_blk1.py)"""
    w, b = m.weight, m.bias
    if gi is not None:
        w = w * gi
    if go is not None:
        w, b = go * w, (None if b is None else go * b)
    return F.linear(x, w.type_as(x), None if b is None else b.type_as(x))

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.num_kv_heads = KV_HEADS                       # grouped-query attention: k/v shared across head groups
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, self.num_kv_heads * head_dim)
        self.v = Linear(dim, self.num_kv_heads * head_dim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)
        if VALUE_EMB:   # value embedding: token code from the stage's anchor table -> kv width (zero-init: starts as baseline)
            self.ve_proj = Linear(VE_DIM, self.num_kv_heads * head_dim, bias=False)
        if ATTN_GATE:   # per-head output gate 2*sigmoid(W x) (zero-init: starts as identity)
            self.gate_proj = Linear(dim, self.num_heads, bias=False)
        if AR_VRES:     # v <- v + vres[loop] * v_first (zero-init: starts as baseline)
            self.vres_bias = nn.Parameter(torch.zeros(STAGE_LOOPS))
        if AR_XLV:      # loop 2: v <- v + xlv * v_loop1 of the same block (zero-init)
            self.xlv_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor, ve: Tensor = None, mask: Tensor = None, li: int = 0, v1: Tensor = None, vp: Tensor = None,
                gain: Tensor = None, in_gain: Tensor = None):
        B, T = x.size(0), x.size(1)
        w = torch.cat([self.q.weight, self.k.weight, self.v.weight])   # q, k, v as one product (make_blk1.py QKV)
        if in_gain is not None:
            w = w * in_gain
        q, k, v = F.linear(x, w.type_as(x), torch.cat([self.q.bias, self.k.bias, self.v.bias]).type_as(x)).split(
            [self.q.out_features, self.k.out_features, self.v.out_features], dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_kv_heads, self.head_dim)
        if VALUE_EMB:
            v = v + self.ve_proj(ve)
        v_raw = v
        if v1 is not None:
            v = v + self.vres_bias[li].type_as(v) * v1
        if vp is not None:
            v = v + self.xlv_bias.type_as(v) * vp
        v = v.view(B, T, self.num_kv_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        if mask is not None and not isinstance(mask, Tensor):   # BlockMask: microbatch-wide document-masked attention
            y = flex_attention(q.reshape(1, B * T, self.num_heads, self.head_dim).transpose(1, 2),
                               k.reshape(1, B * T, self.num_kv_heads, self.head_dim).transpose(1, 2),
                               v.reshape(1, B * T, self.num_kv_heads, self.head_dim).transpose(1, 2),
                               block_mask=mask, scale=0.12, enable_gqa=True, kernel_options=FLEX_KERNEL).transpose(1, 2).reshape(B, T, self.num_heads, self.head_dim)
        elif mask is None:
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), scale=0.12, is_causal=True, enable_gqa=True).transpose(1, 2)
        else:           # document mask (causal AND same document); k/v expanded to the query heads
            g = self.num_heads // self.num_kv_heads
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.repeat_interleave(g, dim=2).transpose(1, 2),
                                               v.repeat_interleave(g, dim=2).transpose(1, 2), attn_mask=mask,
                                               scale=0.12).transpose(1, 2)
        if ATTN_GATE:
            y = y * (2 * torch.sigmoid(_lin(self.gate_proj, x, in_gain))).unsqueeze(-1)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = _lin(self.proj, y, None, gain)
        return y, v_raw

MLP_CHUNK_ROWS = [0]      # rows of a microbatch per MLP pass (0: all at once); set when the stage is built on a < 70 GB GPU

@torch.library.custom_op("pnano::mlp_rows_fwd", mutates_args=())
def _mlp_rows_fwd(x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor, rows: int) -> Tensor:
    """relu(x W1^T + b1)^2 W2^T + b2 (bf16 weights as in MLP.forward), `rows` rows of x at a time"""
    out = x.new_empty(*x.shape[:-1], w2.size(0))
    for i in range(0, x.size(0), rows):
        xc = x[i:i + rows]
        h = torch.addmm(b1, xc.reshape(-1, xc.size(-1)), w1.t()).relu_().square_()
        out[i:i + rows] = torch.addmm(b2, h, w2.t()).view(*xc.shape[:-1], w2.size(0))
        del h
    return out

@_mlp_rows_fwd.register_fake
def _(x, w1, b1, w2, b2, rows):
    return x.new_empty(*x.shape[:-1], w2.size(0))

@torch.library.custom_op("pnano::mlp_rows_bwd", mutates_args=())
def _mlp_rows_bwd(gy: Tensor, x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor, rows: int) -> list[Tensor]:
    """gradients of _mlp_rows_fwd: each chunk's hidden activations are recomputed from x; weight / bias gradients
    are summed over the chunks in float32 and rounded to bf16 once"""
    gx = torch.empty_like(x)
    gw1 = torch.zeros(w1.shape, dtype=torch.float32, device=x.device)
    gw2 = torch.zeros(w2.shape, dtype=torch.float32, device=x.device)
    gb1 = torch.zeros(b1.shape, dtype=torch.float32, device=x.device)
    gb2 = torch.zeros(b2.shape, dtype=torch.float32, device=x.device)
    for i in range(0, x.size(0), rows):
        xf = x[i:i + rows].reshape(-1, x.size(-1))
        gf = gy[i:i + rows].reshape(-1, gy.size(-1))
        r = torch.addmm(b1, xf, w1.t()).relu_()
        gw2 += torch.mm(gf.t(), r.square(), out_dtype=torch.float32)
        gb2 += gf.float().sum(0)
        ga = ((gf @ w2).float() * (2.0 * r.float())).to(x.dtype)        # d relu(a)^2 / da = 2 relu(a)
        del r
        gw1 += torch.mm(ga.t(), xf, out_dtype=torch.float32)
        gb1 += ga.float().sum(0)
        gx[i:i + rows] = (ga @ w1).view(*gx[i:i + rows].shape)
        del ga
    return [gx, gw1.to(w1.dtype), gb1.to(b1.dtype), gw2.to(w2.dtype), gb2.to(b2.dtype)]

@_mlp_rows_bwd.register_fake
def _(gy, x, w1, b1, w2, b2, rows):
    return [torch.empty_like(x), torch.empty_like(w1), torch.empty_like(b1), torch.empty_like(w2), torch.empty_like(b2)]

def _mlp_rows_setup(ctx, inputs, output):
    x, w1, b1, w2, b2, rows = inputs
    ctx.save_for_backward(x, w1, b1, w2, b2)
    ctx.rows = rows

def _mlp_rows_grad(ctx, gy):
    gx, gw1, gb1, gw2, gb2 = _mlp_rows_bwd(gy.contiguous(), *ctx.saved_tensors, ctx.rows)
    return gx, gw1, gb1, gw2, gb2, None

_mlp_rows_fwd.register_autograd(_mlp_rows_grad, setup_context=_mlp_rows_setup)

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int):
        super().__init__()
        self.fc = Linear(dim, hdim)                     # dense MLP (no low-rank factorization)
        self.proj = Linear(hdim, dim)                   # zero-init as in the baseline

    bias_out = False     # last stage: plain GEMM, the bias joins the fused relu^2 kernel (same math up to one bf16 rounding)

    def forward(self, x: Tensor, gain: Tensor = None, in_gain: Tensor = None):
        if MLP_CHUNK_ROWS[0] and not self.bias_out and x.dim() == 3 and x.size(0) > MLP_CHUNK_ROWS[0]:
            w1 = self.fc.weight if in_gain is None else self.fc.weight * in_gain       # the weights _lin would form
            w2, b2 = self.proj.weight, self.proj.bias
            if gain is not None:
                w2, b2 = gain * w2, gain * b2
            return _mlp_rows_fwd(x.contiguous(), w1.type_as(x), self.fc.bias.type_as(x), w2.type_as(x), b2.type_as(x),
                                 MLP_CHUNK_ROWS[0])
        if self.bias_out:
            w = self.fc.weight if in_gain is None else self.fc.weight * in_gain
            x = F.linear(x, w.type_as(x)) + self.fc.bias.type_as(x)
        else:
            x = _lin(self.fc, x, in_gain)
        x = x.relu().square()
        return _lin(self.proj, x, None, gain)

class Block(nn.Module):
    def __init__(self, dim: int, hdim: int, loops: int = STAGE_LOOPS):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim, hdim)
        if AR_LOOPHC:   # per-loop norm gains and branch scales (all init 1: starts as baseline)
            self.norm1 = nn.ModuleList([RMSNorm(dim) for _ in range(loops)])
            self.norm2 = nn.ModuleList([RMSNorm(dim) for _ in range(loops)])
            self.hc_attn_gains = nn.Parameter(torch.ones(loops))
            self.hc_mlp_gains = nn.Parameter(torch.ones(loops))
        else:
            self.norm1 = RMSNorm(dim)
            self.norm2 = RMSNorm(dim)
        if X0_MIX:      # x <- a*x + b*x0 before each block (a init 1, b init 0)
            self.lam_x_gains = nn.Parameter(torch.ones(1))
            self.lam_x0_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor, x0: Tensor = None, ve: Tensor = None, mask: Tensor = None, li: int = 0,
                v1: Tensor = None, vp: Tensor = None):
        if X0_MIX:
            x = self.lam_x_gains.type_as(x) * x + self.lam_x0_bias.type_as(x) * x0
        if AR_LOOPHC:
            # make_blk1.py: branch gains folded into the output products (GAIN), norm gains into the input products (NORM)
            a, v = self.attn(F.rms_norm(x, (x.size(-1),)), ve, mask, li, v1, vp, gain=self.hc_attn_gains[li], in_gain=self.norm1[li].gains)
            x = x + a
            x = x + self.mlp(F.rms_norm(x, (x.size(-1),)), self.hc_mlp_gains[li], self.norm2[li].gains)
        else:
            a, v = self.attn(self.norm1(x), ve, mask, li, v1, vp)
            x = x + a
            x = x + self.mlp(self.norm2(x))             # (the whole block is recomputed in backward, see StageBlocks)
        return (x, v) if (AR_VRES or AR_XLV) else x

class StageBlocks(nn.Module):
    """The transformer blocks of one pipeline stage, applied in order."""
    def __init__(self, blocks):
        super().__init__()
        self.layers = nn.ModuleList(blocks)
        self.nock = ()                  # loop indices whose block applications keep their autograd graph (no recompute)
        n = len(blocks)
        assert AR_LOOPHC and not AR_DWA
        self.loops = len(blocks[0].norm1)
        if AR_LOOPHC and self.loops > 1:   # input of every later loop: g*x + b*x0 (init 1, 0); a one-loop stage has none
            self.hc_loop_gains = nn.Parameter(torch.ones(self.loops - 1))
            self.hc_loop_bias = nn.Parameter(torch.zeros(self.loops - 1))
        if AR_DWA:      # weights over [x0, block outputs so far]; init: one-hot on the last (starts as baseline)
            self.hc_dwa_mid = nn.Parameter(torch.zeros(n + 1))
            self.hc_dwa_out = nn.Parameter(torch.zeros(2 * n + 1))

    @staticmethod
    def wsum(w: Tensor, xs):
        w = w.type_as(xs[0])
        acc = w[0] * xs[0]
        for i in range(1, len(xs)):
            acc = acc + w[i] * xs[i]
        return acc

    def forward(self, x: Tensor, ve: Tensor = None, mask: Tensor = None):
        x0 = x
        n = len(self.layers)
        v1, vps, outs = None, [None] * n, [x0]
        for li in range(self.loops):                    # loop transformer: the same blocks applied STAGE_LOOPS times
            if li > 0:
                if AR_DWA:
                    x = self.wsum(self.hc_dwa_mid, outs)
                if AR_LOOPHC:
                    x = self.hc_loop_gains[li - 1].type_as(x) * x + self.hc_loop_bias[li - 1].type_as(x) * x0
            for j, blk in enumerate(self.layers):
                if li in self.nock:
                    out = blk(x, x0, ve, mask, li, v1, vps[j])
                else:
                    out = torch.utils.checkpoint.checkpoint(blk, x, x0, ve, mask, li, v1, vps[j], use_reentrant=False)   # full-block recompute
                if AR_VRES or AR_XLV:
                    x, v = out
                    if AR_VRES and v1 is None:
                        v1 = v
                    if AR_XLV and li == 0:
                        vps[j] = v
                else:
                    x = out
                if AR_DWA:
                    outs.append(x)
        if AR_DWA:
            x = self.wsum(self.hc_dwa_out, outs)
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        # no nn.Embedding: the token embedding is anchor_E[0] @ P_0^T (rank R_ANCHOR)
        self.blocks = nn.ModuleList([Block(model_dim, FFN_HIDDEN_THIN if n == 1 else FFN_HIDDEN, STAGE_LOOPS_AT[s])
                                     for s, n in enumerate(STAGE_LAYERS) for _ in range(n)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)
        # learned boundary projectors, held here so the parameter cap counts them
        self.bridge_A = nn.ParameterList([nn.Parameter(torch.empty(model_dim, R_PROJ)) for _ in range(num_layers - 1)])
        self.ngram_E = nn.ParameterList([nn.Parameter(torch.empty(2 * NG_ROWS, NG_DIM)) for _ in range(num_layers)])
        self.ngram_g_bias = nn.ParameterList([nn.Parameter(torch.empty(1)) for _ in range(num_layers)])
        self.anchor_E = nn.ParameterList([nn.Parameter(torch.empty(vocab_size, R_ANCHOR)) for _ in range(num_layers)])
        n_bound = num_layers - 1   # hyper-connection scalars, one triple per boundary
        self.alpha_r = nn.ParameterList([nn.Parameter(torch.empty(1)) for _ in range(n_bound)])
        self.beta = nn.ParameterList([nn.Parameter(torch.empty(1)) for _ in range(n_bound)])
        self.alpha_m = nn.ParameterList([nn.Parameter(torch.empty(1)) for _ in range(n_bound)])
        self.dc_bias = nn.ParameterList([nn.Parameter(torch.empty(model_dim)) for _ in range(n_bound)])   # receiver-side common vector per boundary
        # copy pointer of the last stage (held here so the parameter cap counts it)
        self.cp_q = Linear(model_dim, CP_DIM, bias=False)
        self.cp_kproj = Linear(model_dim, CP_DIM, bias=False)        # zero-init: keys start as the token codes alone
        self.cp_sink_bias = nn.Parameter(torch.zeros(CP_DIM))        # sink key (zero-init: sink score 0)
        self.cp_q_gains = nn.Parameter(torch.ones(1))                # query gain (temperature of the pointer)
        self.cp_e_gains = nn.Parameter(torch.ones(1))                # weight of the token code in a key
        self.cp_match_bias = nn.Parameter(torch.zeros(CP_NGRAM))      # n-gram match bonuses / CP_BONUS_SCALE (zero-init by the "bias" rule)
        self.cp_gproj = Linear(model_dim, 1)                         # external copy gate (zero-init: starts at sigmoid(CP_GATE0))
        self.cp_head_bias = nn.Parameter(torch.zeros(1))             # weight of the head-row code in a key (zero-init by the "bias" rule)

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
def encode(x: Tensor, tokens: Tensor, A: Tensor) -> Tensor:
    """-> [mbs, 1024, R_PROJ + 1] bf16: coordinates of x in the column space of A, and the token
    ids bitcast into the last slot. The coordinates carry the gradient (to x and to A)."""
    coords = (x @ A.type_as(x)).to(torch.bfloat16)
    if DC_GRAD < 1.0:                # same value (the added term is exactly zero); the common vector's gradient is dropped / damped
        m = coords.float().mean(dim=(0, 1), keepdim=True)
        coords = coords + ((1.0 - DC_GRAD) * (m.detach() - m)).to(coords.dtype)
    id_slot = torch.zeros_like(tokens, dtype=torch.uint16).view(torch.bfloat16).unsqueeze(-1)   # ids are local now
    return torch.cat([coords, id_slot], dim=-1)

@torch.compiler.disable
def decode(x: Tensor, A: Tensor):
    """[mbs, 1024, R_PROJ + 1] off the wire -> (reconstruction coords @ A^T, token ids)."""
    # clamp: torch's shape inference runs the stage once on an uninitialized recv buffer
    tokens = x[..., R_PROJ].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
    coords = x[..., :R_PROJ].contiguous()
    return coords @ A.type_as(coords).T, tokens

DC_GRAD = 0.0                  # share of the gradient of a message's microbatch-common vector that is passed upstream
WIRE_COLS = R_PROJ                # coordinate columns per token (the extra column is the token-id slot)
FWD_GROUP = 36                    # forward 5-bit codes share one bf16 scale per FWD_GROUP coordinates
FWD_SCALES = WIRE_COLS // FWD_GROUP
WIRE_BYTES_PER_TOKEN = WIRE_COLS * 5 // 8 + 2 * FWD_SCALES + 2   # 5-bit codes + bf16 group scales + uint16 token id

def wire_encode(t: Tensor, backward: bool) -> Tensor:
    """Forward leg: [..., R_PROJ+1] bf16 -> packed signed 5-bit codes (round to nearest, per-group max-abs scale; eight
    codes per five bytes) | bf16 group scales | token-id bits (bitcast). Fills the whole fixed region."""
    x = t.detach().reshape(-1, WIRE_COLS + 1)
    n = x.size(0)
    coords = x[:, :WIRE_COLS].float().view(n, FWD_SCALES, FWD_GROUP)
    scale = (coords.abs().amax(dim=2, keepdim=True) / 15.0).clamp_min(1e-30)
    q = torch.round(coords / scale).clamp_(-15, 15)
    v = (q + 16).to(torch.int64).view(n, WIRE_COLS // 8, 8)                  # 1..31 per code
    w = v[..., 0]
    for j in range(1, 8):
        w = w | (v[..., j] << (5 * j))
    packed = torch.stack([(w >> (8 * i)) & 255 for i in range(5)], dim=-1).to(torch.uint8)
    ids = x[:, WIRE_COLS:].contiguous()
    code = torch.cat([packed.reshape(-1),
                      scale.to(torch.bfloat16).reshape(-1).view(torch.uint8),
                      ids.reshape(-1).view(torch.uint8)])
    return code.view(torch.bfloat16)

def wire_decode(code: Tensor, shape, backward: bool) -> Tensor:
    n = math.prod(shape[:-1])
    b = code.reshape(-1).view(torch.uint8)
    o = n * WIRE_COLS * 5 // 8
    p = b[:o].view(n, WIRE_COLS // 8, 5).to(torch.int64)
    w = p[..., 0]
    for i in range(1, 5):
        w = w | (p[..., i] << (8 * i))
    v = torch.stack([(w >> (5 * j)) & 31 for j in range(8)], dim=-1)
    q = (v - 16).float().view(n, FWD_SCALES, FWD_GROUP)
    scale = b[o:o + n * 2 * FWD_SCALES].view(torch.bfloat16).view(n, FWD_SCALES, 1)
    ids = b[o + n * 2 * FWD_SCALES:n * WIRE_BYTES_PER_TOKEN].view(torch.bfloat16).view(n, 1)
    coords = (q * scale.float()).view(n, WIRE_COLS).to(torch.bfloat16)
    return torch.cat([coords, ids], dim=1).view(shape)

GRAD_BYTES_PER_TOKEN = WIRE_COLS // 2 + 2        # 4-bit codes, two per byte, + bf16 scale = 82

def wire_encode4(t: Tensor) -> Tensor:
    """Gradient leg: [..., R_PROJ+1] -> packed signed 4-bit codes (stochastic rounding, unbiased) | bf16 scale.
    The token-id slot carries no gradient, so it is not sent."""
    x = t.detach().reshape(-1, WIRE_COLS + 1)
    n = x.size(0)
    coords = x[:, :WIRE_COLS].float()
    scale = (coords.abs().amax(dim=1, keepdim=True) / 7.0).clamp_min(1e-30)
    y = coords / scale
    q = torch.floor(y + torch.rand_like(y)).clamp_(-7, 7)
    u = (q + 8).to(torch.uint8).view(n, WIRE_COLS // 2, 2)                  # 1..15 per nibble
    packed = u[..., 0] | (u[..., 1] << 4)
    code = torch.cat([packed.reshape(-1), scale.to(torch.bfloat16).reshape(-1).view(torch.uint8)])
    return code.view(torch.bfloat16)                                         # n * 82 bytes = n * 41 bf16 slots

def wire_decode4(code: Tensor, shape) -> Tensor:
    n = math.prod(shape[:-1])
    b = code.reshape(-1).view(torch.uint8)
    nib = b[:n * WIRE_COLS // 2].view(n, WIRE_COLS // 2)
    q = torch.stack([(nib & 15).to(torch.int8) - 8, (nib >> 4).to(torch.int8) - 8], dim=-1).view(n, WIRE_COLS)
    scale = b[n * WIRE_COLS // 2:n * GRAD_BYTES_PER_TOKEN].view(torch.bfloat16).view(n, 1)
    coords = (q.float() * scale.float()).to(torch.bfloat16)
    return torch.cat([coords, torch.zeros(n, 1, dtype=torch.bfloat16, device=code.device)], dim=1).view(shape)

########################################
#      Lossless entropy coding (rANS)   #
########################################
# The quantizers below are byte-for-byte the fixed-rate ones above (same rounding, same RNG draws); instead of packing
# 5-/4-bit fields, their symbols go through a per-column rANS coder whose frequency tables come from the message
# itself (sent in its header). Decoded symbols are identical, so training is unchanged; only billed bytes shrink.
PROB_BITS = 12
PROB_SCALE = 1 << PROB_BITS
RANS_L = 1 << 23                      # state lives in [2^23, 2^31); byte-wise renormalization


@triton.jit
def _rans_enc_kernel(sym_ptr, col_ptr, freq_ptr, cum_ptr, out_ptr, ptr_out_ptr, n_lanes, NSYM, MAXB,
                     AMAX: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = lane < n_lanes
    lane64 = lane.to(tl.int64)
    x = tl.full([BLOCK], 1 << 23, tl.int64)
    p = tl.full([BLOCK], MAXB, tl.int64)          # write pointer, moves down
    base_out = lane64 * MAXB
    base_sym = lane64 * NSYM
    for j in range(NSYM):
        i = NSYM - 1 - j
        k = tl.load(col_ptr + i)                   # table index of position i (same for all lanes)
        s = tl.load(sym_ptr + base_sym + i, mask=ok, other=0).to(tl.int64)
        f = tl.load(freq_ptr + k * AMAX + s, mask=ok, other=1).to(tl.int64)
        c = tl.load(cum_ptr + k * AMAX + s, mask=ok, other=0).to(tl.int64)
        x_max = ((1 << 23) >> 12 << 8) * f
        e = ok & (x >= x_max)
        p = tl.where(e, p - 1, p)
        tl.store(out_ptr + base_out + p, (x & 255).to(tl.uint8), mask=e)
        x = tl.where(e, x >> 8, x)
        e = ok & (x >= x_max)
        p = tl.where(e, p - 1, p)
        tl.store(out_ptr + base_out + p, (x & 255).to(tl.uint8), mask=e)
        x = tl.where(e, x >> 8, x)
        x = ((x // f) << 12) + (x % f) + c
    for b in range(4):                             # final state, high byte lands first in memory
        p = p - 1
        tl.store(out_ptr + base_out + p, ((x >> (8 * b)) & 255).to(tl.uint8), mask=ok)
    tl.store(ptr_out_ptr + lane64, p, mask=ok)


@triton.jit
def _rans_dec_kernel(buf_ptr, start_ptr, col_ptr, freq_ptr, cum_ptr, lut_ptr, out_ptr, n_lanes, NSYM, LIM,
                     AMAX: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = lane < n_lanes
    lane64 = lane.to(tl.int64)
    p = tl.load(start_ptr + lane64, mask=ok, other=0)
    x = tl.zeros([BLOCK], tl.int64)
    for b in range(4):
        x = (x << 8) | tl.load(buf_ptr + p, mask=ok & (p < LIM), other=0).to(tl.int64)
        p = p + 1
    base_sym = lane64 * NSYM
    for i in range(NSYM):
        k = tl.load(col_ptr + i)
        slot = x & 4095
        s = tl.load(lut_ptr + k * 4096 + slot, mask=ok, other=0).to(tl.int64)
        f = tl.load(freq_ptr + k * AMAX + s, mask=ok, other=1).to(tl.int64)
        c = tl.load(cum_ptr + k * AMAX + s, mask=ok, other=0).to(tl.int64)
        x = f * (x >> 12) + slot - c
        tl.store(out_ptr + base_sym + i, s.to(tl.uint8), mask=ok)
        e = ok & (x < (1 << 23))
        x = tl.where(e, (x << 8) | tl.load(buf_ptr + p, mask=e & (p < LIM), other=0).to(tl.int64), x)
        p = tl.where(e, p + 1, p)
        e = ok & (x < (1 << 23))
        x = tl.where(e, (x << 8) | tl.load(buf_ptr + p, mask=e & (p < LIM), other=0).to(tl.int64), x)
        p = tl.where(e, p + 1, p)


def quantize_freqs(hist: Tensor) -> Tensor:
    """hist [K, A] counts -> int32 frequencies summing to PROB_SCALE per row, >= 1 wherever the count is > 0."""
    h = hist.to(torch.int64)
    tot = h.sum(1, keepdim=True).clamp_min(1)
    f = torch.maximum(h * PROB_SCALE // tot, (h > 0).to(torch.int64))
    f[:, 0] += (h.sum(1) == 0).to(torch.int64) * PROB_SCALE     # empty column: all mass on symbol 0
    deficit = PROB_SCALE - f.sum(1)
    top = f.argmax(1)
    f[torch.arange(f.size(0), device=f.device), top] += deficit
    return f.to(torch.int32)


def tables(freq: Tensor):
    """freq [K, A] -> cum [K, A], lut [K, 4096] (slot -> symbol); sync-free (searchsorted, no repeat_interleave)."""
    cdf = torch.cumsum(freq.to(torch.int64), 1)
    cum = (cdf - freq).to(torch.int32).contiguous()
    K, A = freq.shape
    slots = torch.arange(PROB_SCALE, device=freq.device, dtype=torch.int64).expand(K, PROB_SCALE).contiguous()
    lut = torch.searchsorted(cdf, slots, right=True).clamp_(max=A - 1).to(torch.uint8).contiguous()
    return cum, lut


LANE_FLUSH = 3.6       # bytes a lane costs beyond its entropy (final state), measured; the 2-byte length comes on top

class RansCoder:
    """Codes [n, K] uint8 symbol matrices whose column j uses alphabet size alph[j] (<= 256)."""

    def __init__(self, alph: list[int], lane_tokens: int = 16, block: int = 64):
        self.alph = list(alph)
        self.K = len(alph)
        self.AMAX = max(alph)
        self.G = lane_tokens
        self.BLOCK = block
        self.n_freq = sum(alph)
        self._dev = {}

    def _consts(self, dev):
        if dev not in self._dev:
            K, G = self.K, self.G
            col = torch.arange(G * K, device=dev, dtype=torch.int32) % K
            mask = torch.zeros(K, self.AMAX, dtype=torch.bool, device=dev)
            for j, a in enumerate(self.alph):
                mask[j, :a] = True
            self._dev[dev] = (col, mask)
        return self._dev[dev]

    def header_bytes(self, n: int) -> int:
        return 2 * (n // self.G) + 2 * self.n_freq

    def encode(self, sym: Tensor, cap: int, hist: Tensor = None):
        """sym [n, K] uint8 -> (message of exactly `cap` bytes, coded length as a device int64). Sync-free; bytes past
        `cap` are dropped (counted as a budget overrun by the caller)."""
        n, K = sym.shape
        assert K == self.K and n % self.G == 0
        dev = sym.device
        col, mask = self._consts(dev)
        if hist is None:
            hist = self.histogram(sym)
        freq = quantize_freqs(hist)
        cum = (torch.cumsum(freq, 1) - freq).to(torch.int32).contiguous()
        n_lanes = n // self.G
        NSYM = self.G * K
        MAXB = NSYM * 2 + 8
        buf = torch.empty(n_lanes, MAXB, dtype=torch.uint8, device=dev)
        ptr = torch.empty(n_lanes, dtype=torch.int64, device=dev)
        grid = (triton.cdiv(n_lanes, self.BLOCK),)
        _rans_enc_kernel[grid](sym.contiguous(), col, freq.contiguous(), cum, buf, ptr, n_lanes, NSYM, MAXB,
                               AMAX=self.AMAX, BLOCK=self.BLOCK)
        lens = MAXB - ptr
        ends = torch.cumsum(lens, 0)
        starts = ends - lens
        head = torch.cat([lens.to(torch.int16).view(torch.uint8), freq[mask].to(torch.int16).view(torch.uint8)])
        body_cap = cap - head.numel()
        j = torch.arange(body_cap, device=dev)
        lane_of = torch.searchsorted(ends, j, right=True).clamp_(max=n_lanes - 1)
        src = (lane_of * MAXB + ptr[lane_of] + (j - starts[lane_of])).clamp_(0, buf.numel() - 1)
        body = torch.where(j < ends[-1], buf.view(-1)[src], torch.zeros((), dtype=torch.uint8, device=dev))
        return torch.cat([head, body]), ends[-1] + head.numel()

    def histogram(self, sym: Tensor) -> Tensor:
        n, K = sym.shape
        idx = sym.to(torch.int64) + torch.arange(K, device=sym.device).unsqueeze(0) * self.AMAX
        return torch.bincount(idx.reshape(-1), minlength=K * self.AMAX).view(K, self.AMAX)

    def estimate(self, sym: Tensor, hist: Tensor) -> Tensor:
        """coded size in bytes (device scalar) that encode() will produce: table entropy + per-lane and header overhead
        (within +0.02% of the real size on Gaussian / anisotropic / heavy-tailed test data, scratchpad/rate_test.py)"""
        freq = quantize_freqs(hist).to(torch.float64)
        bits = (hist.to(torch.float64) * (PROB_BITS - torch.log2(freq.clamp_min(1.0)))).sum()
        return bits / 8 + (sym.size(0) // self.G) * (2 + LANE_FLUSH) + 2 * self.n_freq

    def valid(self, msg: Tensor, n: int) -> bool:
        """Cheap structural check (lane lengths add up, every table sums to 2^PROB_BITS), so a garbage buffer is
        never handed to the decoder kernel."""
        n_lanes = n // self.G
        hb = self.header_bytes(n)
        if msg.numel() < hb:
            return False
        _, mask = self._consts(msg.device)
        lens = msg[:2 * n_lanes].view(torch.int16).to(torch.int64) & 0xFFFF
        f = msg[2 * n_lanes:hb].view(torch.int16).to(torch.int64) & 0xFFFF
        freq = torch.zeros(self.K, self.AMAX, dtype=torch.int64, device=msg.device)
        freq[mask] = f
        ok = ((lens.sum() + hb == msg.numel()) & (lens >= 4).all() & (lens <= 2 * self.G * self.K + 8).all()
              & (freq.sum(1) == PROB_SCALE).all())
        return bool(ok)

    def decode(self, msg: Tensor, n: int) -> Tensor:
        """uint8 message region -> [n, K] uint8 symbols (sync-free; loads bounded by the region length)."""
        dev = msg.device
        col, mask = self._consts(dev)
        n_lanes = n // self.G
        lens = msg[:2 * n_lanes].view(torch.int16).to(torch.int64) & 0xFFFF
        o = 2 * n_lanes
        freq = torch.zeros(self.K, self.AMAX, dtype=torch.int32, device=dev)
        freq[mask] = (msg[o:o + 2 * self.n_freq].view(torch.int16).to(torch.int32) & 0xFFFF)
        o += 2 * self.n_freq
        cum, lut = tables(freq)
        starts = o + torch.cumsum(lens, 0) - lens
        out = torch.empty(n, self.K, dtype=torch.uint8, device=dev)
        grid = (triton.cdiv(n_lanes, self.BLOCK),)
        _rans_dec_kernel[grid](msg, starts, col, freq, cum, lut, out, n_lanes, self.G * self.K, msg.numel(),
                               AMAX=self.AMAX, BLOCK=self.BLOCK)
        return out

# ---------------- backward coder, generation 3 ----------------
BW3_PB = 16                     # probability bits
BW3_NCLS, BW3_OFF = 32, 10      # token classes: half-octaves of e = max|coord| / message step; class c holds 2^((c-10)/2) <= e < 2^((c-9)/2)
BW3_EMAX = 20.0                 # max|coord| / the token's own step stays below this, so a rotated code is at most 6 * 20 + 0.5 < 127
BW3_KS = [max(0, math.ceil(math.log2(2.0 ** ((c - BW3_OFF + 1) / 2) / BW3_EMAX) - 1e-9)) for c in range(BW3_NCLS)]   # step doublings of class c
BW3_NFAM = 46                   # table scales 2^((k - 20) / 4), k = 0..45 (0.03 .. 76 steps), for Normal and for Laplace
BW3_FLUSH = 3.55                # bytes a lane costs beyond its entropy (final state), measured; the 2-byte length comes on top
BW4_NB = 8                      # dither bins the backward code tables are conditioned on (make_wire1.py)

def _bw4_family() -> Tensor:
    """[2 * BW3_NFAM, BW4_NB, 256] int32 frequencies (each row sums to 2^16, every entry >= 1): the distribution of
    q = round(x + u) given that the dither u lies in bin b of BW4_NB equal bins of [-1/2, 1/2) (32 midpoints per bin),
    for x ~ Normal(0, s) (rows 0..45) and x ~ Laplace with standard deviation s (rows 46..91), s = 2^((k - 20) / 4);
    symbol = q + 128. Float64 on the CPU + integer rounding (checked equal on all ranks at start-up)."""
    q = torch.arange(-128, 128, dtype=torch.float64)[None, :]
    G = 32
    out = torch.empty(2, BW3_NFAM, BW4_NB, 256, dtype=torch.int64)
    for fam in range(2):
        for k in range(BW3_NFAM):
            sd = 2.0 ** ((k - 20) / 4)
            for b in range(BW4_NB):
                u = (-0.5 + (b + (torch.arange(G, dtype=torch.float64) + 0.5) / G) / BW4_NB)[:, None]
                hi, lo = q + 0.5 - u, q - 0.5 - u
                if fam == 0:
                    p = 0.5 * (torch.erfc(-hi / (sd * 2 ** 0.5)) - torch.erfc(-lo / (sd * 2 ** 0.5)))
                else:
                    bl = sd / 2 ** 0.5
                    F = lambda z: torch.where(z < 0, 0.5 * torch.exp(z.clamp(max=0.0) / bl), 1 - 0.5 * torch.exp(-z.clamp(min=0.0) / bl))
                    p = F(hi) - F(lo)
                p = p.clamp_min(0.0).mean(0)
                p = p / p.sum()
                f = torch.floor(p * (65536 - 256)).to(torch.int64) + 1
                f[f.argmax()] += 65536 - f.sum()
                out[fam, k, b] = f
    return out.view(2 * BW3_NFAM, BW4_NB, 256).to(torch.int32)

@triton.jit
def _bw4_enc_kernel(sym_ptr, ub_ptr, tab_ptr, freq_ptr, cum_ptr, out_ptr, ptr_out_ptr, n_lanes, NSYM, MAXB, CLS_TAB,
                    K: tl.constexpr, PB: tl.constexpr, NCLS: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = lane < n_lanes
    lane64 = lane.to(tl.int64)
    x = tl.full([BLOCK], 1 << 23, tl.int64)
    p = tl.full([BLOCK], MAXB, tl.int64)          # write pointer, moves down
    base_out = lane64 * MAXB
    base_sym = lane64 * NSYM
    for j in range(NSYM):
        i = NSYM - 1 - j
        col = i % K                                # 0: the token's class symbol, 1..K-1: its codes
        s = tl.load(sym_ptr + base_sym + i, mask=ok, other=0).to(tl.int64)
        c = tl.minimum(tl.load(sym_ptr + base_sym + (i - col), mask=ok, other=0).to(tl.int64), NCLS - 1)
        kt = tl.load(tab_ptr + c * (K - 1) + tl.maximum(col - 1, 0), mask=ok, other=0).to(tl.int64)
        b = tl.load(ub_ptr + base_sym + i, mask=ok, other=0).to(tl.int64)     # dither bin of this code
        k = tl.where(col == 0, CLS_TAB, kt * NB + b)
        f = tl.load(freq_ptr + k * 256 + s, mask=ok, other=1).to(tl.int64)
        cm = tl.load(cum_ptr + k * 256 + s, mask=ok, other=0).to(tl.int64)
        x_max = ((1 << 23) >> PB << 8) * f
        e = ok & (x >= x_max)
        p = tl.where(e, p - 1, p)
        tl.store(out_ptr + base_out + p, (x & 255).to(tl.uint8), mask=e)
        x = tl.where(e, x >> 8, x)
        e = ok & (x >= x_max)
        p = tl.where(e, p - 1, p)
        tl.store(out_ptr + base_out + p, (x & 255).to(tl.uint8), mask=e)
        x = tl.where(e, x >> 8, x)
        x = ((x // f) << PB) + (x % f) + cm
    for b in range(4):                             # final state, high byte lands first in memory
        p = p - 1
        tl.store(out_ptr + base_out + p, ((x >> (8 * b)) & 255).to(tl.uint8), mask=ok)
    tl.store(ptr_out_ptr + lane64, p, mask=ok)

@triton.jit
def _bw4_dec_kernel(buf_ptr, start_ptr, ub_ptr, tab_ptr, freq_ptr, cum_ptr, lut_ptr, out_ptr, n_lanes, NSYM, LIM, CLS_TAB,
                    K: tl.constexpr, PB: tl.constexpr, NCLS: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = lane < n_lanes
    lane64 = lane.to(tl.int64)
    p = tl.load(start_ptr + lane64, mask=ok, other=0)
    x = tl.zeros([BLOCK], tl.int64)
    for b in range(4):
        x = (x << 8) | tl.load(buf_ptr + p, mask=ok & (p < LIM), other=0).to(tl.int64)
        p = p + 1
    base_sym = lane64 * NSYM
    cur = tl.zeros([BLOCK], tl.int64)              # class of the token being decoded
    for i in range(NSYM):
        col = i % K
        kt = tl.load(tab_ptr + cur * (K - 1) + tl.maximum(col - 1, 0), mask=ok, other=0).to(tl.int64)
        ub = tl.load(ub_ptr + base_sym + i, mask=ok, other=0).to(tl.int64)    # dither bin of this code (regenerated here)
        k = tl.where(col == 0, CLS_TAB, kt * NB + ub)
        slot = x & ((1 << PB) - 1)
        s = tl.load(lut_ptr + k * (1 << PB) + slot, mask=ok, other=0).to(tl.int64)
        f = tl.load(freq_ptr + k * 256 + s, mask=ok, other=1).to(tl.int64)
        cm = tl.load(cum_ptr + k * 256 + s, mask=ok, other=0).to(tl.int64)
        x = f * (x >> PB) + slot - cm
        tl.store(out_ptr + base_sym + i, s.to(tl.uint8), mask=ok)
        cur = tl.where(col == 0, tl.minimum(s, NCLS - 1), cur)
        e = ok & (x < (1 << 23))
        x = tl.where(e, (x << 8) | tl.load(buf_ptr + p, mask=e & (p < LIM), other=0).to(tl.int64), x)
        p = tl.where(e, p + 1, p)
        e = ok & (x < (1 << 23))
        x = tl.where(e, (x << 8) | tl.load(buf_ptr + p, mask=e & (p < LIM), other=0).to(tl.int64), x)
        p = tl.where(e, p + 1, p)

class ClassCoder:
    """Backward symbols [n, 1 + WIRE_COLS] uint8: column 0 = the token's class, columns 1.. = its codes + 128. The class is coded
    with the message's own table; a code of (class c, column j) with dither bin b uses row (r, b) of the fixed family, r picked by
    the sender for (c, j). The dither bins ub [n, 1 + WIRE_COLS] (column 0 unused) come from _ubins on both ends.
    Message: lane lengths (int16) | row numbers [classes x columns] (uint8) | class frequencies (int32) | lane bodies."""

    def __init__(self, lane_tokens: int = 64, block: int = 64):
        self.K = WIRE_COLS + 1
        self.G = lane_tokens
        self.BLOCK = block
        self.fam = _bw4_family()                   # [NT, NB, 256]
        self.NT = self.fam.size(0)
        self.NR = self.NT * BW4_NB                 # table rows; row NR = the message's class table
        self.head_extra = BW3_NCLS * WIRE_COLS + 4 * BW3_NCLS
        self._dev = {}

    def _consts(self, dev):
        if dev not in self._dev:
            NR, M = self.NR, 1 << BW3_PB
            fam = self.fam.reshape(NR, 256).to(dev)
            freq = torch.zeros(NR + 1, 256, dtype=torch.int32, device=dev)
            freq[:NR] = fam
            cdf = torch.cumsum(fam.to(torch.int64), 1).contiguous()
            cum = torch.zeros(NR + 1, 256, dtype=torch.int32, device=dev)
            cum[:NR] = (cdf - fam).to(torch.int32)
            slots = torch.arange(M, device=dev, dtype=torch.int64)
            lut = torch.zeros(NR + 1, M, dtype=torch.uint8, device=dev)
            for r0 in range(0, NR, 64):            # (row chunks: no multi-GB temporaries)
                r1 = min(NR, r0 + 64)
                lut[r0:r1] = torch.searchsorted(cdf[r0:r1], slots.expand(r1 - r0, M).contiguous(), right=True).clamp_(max=255).to(torch.uint8)
            cost = (BW3_PB - torch.log2(self.fam.to(dev).to(torch.float64)))            # [NT, NB, 256] bits per symbol
            cost = cost.permute(1, 2, 0).reshape(BW4_NB * 256, self.NT).contiguous()   # [(bin, symbol), NT]
            colk = torch.arange(self.K - 1, device=dev, dtype=torch.int64)
            self._dev[dev] = (freq, cum, lut, cost, colk, slots)
        return self._dev[dev]

    @staticmethod
    def _class_freq(hc: Tensor) -> Tensor:
        """class counts [NCLS] -> int32 frequencies summing to 2^BW3_PB, >= 1 wherever the count is > 0"""
        h = hc.to(torch.int64)
        tot = h.sum().clamp_min(1)
        f = torch.maximum(h * (1 << BW3_PB) // tot, (h > 0).to(torch.int64))
        f[0] += (h.sum() == 0).to(torch.int64) * (1 << BW3_PB)
        f.scatter_add_(0, f.argmax().view(1), ((1 << BW3_PB) - f.sum()).view(1))     # (no host sync)
        return f.to(torch.int32)

    def histogram(self, sym: Tensor, ub: Tensor):
        """-> (cheapest family row per (class, column), the code bits + class bits, class frequencies)"""
        freq, cum, lut, cost, colk, slots = self._consts(sym.device)
        cls = sym[:, 0].to(torch.int64).clamp_(max=BW3_NCLS - 1)
        idx = ((cls[:, None] * (self.K - 1) + colk[None, :]) * BW4_NB + ub[:, 1:].to(torch.int64)) * 256 + sym[:, 1:].to(torch.int64)
        counts = torch.bincount(idx.reshape(-1), minlength=BW3_NCLS * (self.K - 1) * BW4_NB * 256).view(BW3_NCLS * (self.K - 1), BW4_NB * 256)
        bits, tab = (counts.to(torch.float64) @ cost).min(1)
        hc = torch.bincount(cls, minlength=BW3_NCLS)
        fc = self._class_freq(hc)
        cbits = (hc.to(torch.float64) * (BW3_PB - torch.log2(fc.to(torch.float64).clamp_min(1.0)))).sum()
        return tab, bits.sum() + cbits, fc

    def estimate(self, sym: Tensor, st) -> Tensor:
        """coded size in bytes (device scalar) that encode() will produce"""
        tab, bits, fc = st
        return bits / 8 + (sym.size(0) // self.G) * (2 + BW3_FLUSH) + self.head_extra

    def encode(self, sym: Tensor, cap: int, st, ub: Tensor):
        """sym [n, K] uint8 -> (message of exactly `cap` bytes, coded length as a device int64). Sync-free."""
        n, K = sym.shape
        assert K == self.K and n % self.G == 0 and ub.shape == sym.shape
        dev = sym.device
        freq, cum, lut, cost, colk, slots = self._consts(dev)
        tab, bits, fc = st
        freq[self.NR, :BW3_NCLS] = fc
        cum[self.NR, :BW3_NCLS] = (torch.cumsum(fc, 0) - fc).to(torch.int32)
        n_lanes = n // self.G
        NSYM = self.G * K
        MAXB = NSYM * 2 + 8
        buf = torch.empty(n_lanes, MAXB, dtype=torch.uint8, device=dev)
        ptr = torch.empty(n_lanes, dtype=torch.int64, device=dev)
        grid = (triton.cdiv(n_lanes, self.BLOCK),)
        _bw4_enc_kernel[grid](sym.contiguous(), ub.contiguous(), tab.to(torch.int32).contiguous(), freq, cum, buf, ptr, n_lanes, NSYM, MAXB,
                              self.NR, K=K, PB=BW3_PB, NCLS=BW3_NCLS, NB=BW4_NB, BLOCK=self.BLOCK)
        lens = MAXB - ptr
        ends = torch.cumsum(lens, 0)
        starts = ends - lens
        head = torch.cat([lens.to(torch.int16).view(torch.uint8), tab.to(torch.uint8), fc.view(torch.uint8)])
        body_cap = cap - head.numel()
        j = torch.arange(body_cap, device=dev)
        lane_of = torch.searchsorted(ends, j, right=True).clamp_(max=n_lanes - 1)
        src = (lane_of * MAXB + ptr[lane_of] + (j - starts[lane_of])).clamp_(0, buf.numel() - 1)
        body = torch.where(j < ends[-1], buf.view(-1)[src], torch.zeros((), dtype=torch.uint8, device=dev))
        return torch.cat([head, body]), ends[-1] + head.numel()

    def decode(self, msg: Tensor, n: int, ub: Tensor) -> Tensor:
        """uint8 message region -> [n, K] uint8 symbols (sync-free; loads bounded by the region length)."""
        dev = msg.device
        freq, cum, lut, cost, colk, slots = self._consts(dev)
        K = self.K
        assert ub.shape == (n, K)
        n_lanes = n // self.G
        lens = msg[:2 * n_lanes].view(torch.int16).to(torch.int64) & 0xFFFF
        o = 2 * n_lanes
        tab = msg[o:o + BW3_NCLS * (K - 1)].to(torch.int32).clamp_(max=self.NT - 1).contiguous()
        o += BW3_NCLS * (K - 1)
        fc = msg[o:o + 4 * BW3_NCLS].clone().view(torch.int32).clamp_(0, 1 << BW3_PB)
        o += 4 * BW3_NCLS
        cdf = torch.cumsum(fc.to(torch.int64), 0)
        freq[self.NR, :BW3_NCLS] = fc
        cum[self.NR, :BW3_NCLS] = (cdf - fc).to(torch.int32)
        lut[self.NR] = torch.searchsorted(cdf, slots, right=True).clamp_(max=BW3_NCLS - 1).to(torch.uint8)
        starts = o + torch.cumsum(lens, 0) - lens
        out = torch.empty(n, K, dtype=torch.uint8, device=dev)
        grid = (triton.cdiv(n_lanes, self.BLOCK),)
        _bw4_dec_kernel[grid](msg, starts, ub.contiguous(), tab, freq, cum, lut, out, n_lanes, self.G * K, msg.numel(), self.NR,
                              K=K, PB=BW3_PB, NCLS=BW3_NCLS, NB=BW4_NB, BLOCK=self.BLOCK)
        return out

LOG_GRID = 16                                                 # step grid: sixteenths of an octave below the message's largest step
KLT_BYTES = WIRE_COLS * WIRE_COLS * 4                         # the message's rotation (float32), right after the header
KLT_MIN_GAIN = 0.8                                            # rotate only if the high-resolution gain exceeds this (B/token); ~60% of it is realised
FWD_QA = [256] * WIRE_COLS                                    # rotated forward codes: |code| <= ||y|| <= 15.4 * sqrt(36) = 92 < 127, never clipped
BWD_QA = [64] * WIRE_COLS                                     # rotated dithered backward codes: |code| <= 5.06 * 6 + 0.5 = 30.9, never clipped
FWD_ALPH = FWD_QA + [256]                                     # rotated codes | step index
BWD_ALPH = BWD_QA + [256]
_QLIM = {}

def _qlim(alph, dev):
    """per column: largest code magnitude and the offset that makes the symbol non-negative"""
    key = (len(alph), alph[0], dev)
    if key not in _QLIM:
        a = torch.tensor(alph, dtype=torch.float32, device=dev)
        _QLIM[key] = (a / 2 - 1, a / 2)
    return _QLIM[key]

def _step_index(scale: Tensor):
    """scale [n, 1] > 0 -> (largest step, uint8 index [n, 1], gridded step [n, 1] = largest * 2^(-index / LOG_GRID))"""
    s_max = scale.max()
    idx = torch.round(LOG_GRID * torch.log2(s_max / scale)).clamp_(0, 255)
    return s_max, idx.to(torch.uint8), s_max * torch.exp2(-idx / LOG_GRID)

def _klt(y: Tensor) -> Tensor:
    """y [n, K] (coordinates in step units) -> rotation [K, K] float32, columns = eigenvectors of y^T y, largest first.
    36x36 eigh on the host: one sync, and the stage's own compute is finished when a message is packed."""
    C = (y.T @ y).double().cpu()
    ev, Q = torch.linalg.eigh(C)
    gain = 0.5 * (torch.log2(C.diagonal().clamp_min(1e-300)).sum() - torch.log2(ev.clamp_min(1e-300)).sum()) / 8   # B/token, high-resolution
    if not bool(gain > KLT_MIN_GAIN):          # nearly white already: rotating only destroys the max-abs bound (~0.3 B/token)
        return torch.eye(y.size(1), dtype=torch.float32, device=y.device)
    return Q.flip(1).to(torch.float32).contiguous().to(y.device)
FWD_CODER, BWD_CODER = RansCoder(FWD_ALPH, lane_tokens=64), ClassCoder(lane_tokens=64)
SYM_COLS = max(len(FWD_ALPH), len(BWD_ALPH))                  # raw-fallback bytes per token
LEN_BYTES = 16                                                # int32 coded length | magic | sync kind | sync version | uint32 dither seed | float32 largest step
FWD_LINK = [11.57, 11.51, 11.31, 10.86, 10.66, 11.05, 14.53]   # billed B/token of the forward message on link l (rank l -> l+1)
BWD_LINK = [10.17, 5.63, 5.7, 5.89, 6.35, 6.54, 6.15]   # billed B/token of the backward message on link l (rank l+1 -> l)
FWD_BUDGET, BWD_BUDGET = max(FWD_LINK), max(BWD_LINK)      # (report only)
RATE_MARGIN = 0.998            # a message is coded when its estimated size is below RATE_MARGIN * cap
RATE = {"f": [0, 0, 1.0, 1.0, 0.0, None], "b": [0, 0, 1.0, 1.0, 0.0, None]}   # per leg: messages, coarsened messages, largest step multiplier, controller state, sum of log2(multiplier), sum of coded B/token (device)
FWD_MULT0, BWD_MULT0 = 1.0, 1.0      # floor of the step multiplier per leg (1.0 = the generation-1 quantizer step)
RC_SLACK = 0.03                # bits per coordinate the controller keeps free under the budget (0.135 B/token at rank 36)
BUDGET_GPU = None     # [fwd_n, fwd_over, bwd_n, bwd_over, fwd_max, bwd_max] (B/token), accumulated on the GPU
WIRE_MAGIC = 0xA5

def rate_report(step):
    """per rank: how often rate control had to coarsen a message, and by how much at most"""
    f, b = RATE["f"], RATE["b"]
    print(f"RATE step:{step} rank {rank} fwd {FWD_LINK[rank] if rank < len(FWD_LINK) else 0} B/tok: {f[1]} of {f[0]} coarsened, max step x{f[2]:.2f}, mean x{2 ** (f[4] / max(f[0], 1)):.3f}, coded mean {(float(f[5]) / max(f[0], 1)) if f[5] is not None else 0.0:.3f}"
          f" | bwd {BWD_LINK[rank - 1] if rank > 0 else 0} B/tok: {b[1]} of {b[0]} coarsened, max step x{b[2]:.2f}, mean x{2 ** (b[4] / max(b[0], 1)):.3f}, coded mean {(float(b[5]) / max(b[0], 1)) if b[5] is not None else 0.0:.3f}", flush=True)

def budget_report(step):
    """all ranks: messages coded above the billing budget (must stay 0) and the largest coded size seen"""
    v = BUDGET_GPU.clone() if BUDGET_GPU is not None else torch.zeros(6, dtype=torch.float64, device=device)
    dist.all_reduce(v[:4]); mx = v[4:].clone(); dist.all_reduce(mx, op=dist.ReduceOp.MAX)
    v = v.tolist(); mx = mx.tolist()
    print0(f"BUDGET step:{step} fwd {FWD_BUDGET} B/tok: {v[1]:.0f} of {v[0]:.0f} over, max {mx[0]:.3f}"
           f" | bwd {BWD_BUDGET} B/tok: {v[3]:.0f} of {v[2]:.0f} over, max {mx[1]:.3f}", console=True)

FWD_KAPPA = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]   # per link: forward step = median principal sd of the message / FWD_KAPPA
FWD_EMAX = 20.0               # a principal direction whose rms exceeds FWD_EMAX steps gets a coarser step of its own
FWD_QLIM = 120.0              # a token whose largest transformed coordinate exceeds FWD_QLIM steps gets a coarser step

def _fwd_basis(coords: Tensor, mult: float):
    """coords [n, K] -> (M [K, K] float32 with orthogonal columns, the message step at mult 1).
    M = Q diag(1/d): Q = principal axes (largest first), d_j = max(1, rms_j / (FWD_EMAX steps)). 36x36 eigh on the host:
    one sync, and the stage's own compute is finished when a message is packed."""
    K = coords.size(1)
    C = ((coords.T @ coords) / coords.size(0)).double().cpu()
    if not bool(torch.isfinite(C).all()):                          # (torch's shape inference can run a stage on an uninitialized buffer)
        return torch.eye(K, dtype=torch.float32, device=coords.device), 1.0
    ev, Q = torch.linalg.eigh(C)                                   # ascending
    ev = ev.clamp_min(0)
    bulk = float(ev[K // 2 - 1:K // 2 + 1].mean().sqrt())          # median principal sd: does not move when a few directions grow
    d0 = max(bulk / FWD_KAPPA[min(rank, len(FWD_KAPPA) - 1)], 1e-4 * float(ev[-1].sqrt()), 1e-30)
    d = (ev.sqrt() / (FWD_EMAX * d0 * mult)).clamp_min(1.0)
    return (Q / d).flip(1).to(torch.float32).contiguous().to(coords.device), d0

def fwd_symbols(t: Tensor, mult: float = 1.0, Q: Tensor = None):
    x = t.detach().reshape(-1, WIRE_COLS + 1)
    coords = x[:, :WIRE_COLS].float()
    if Q is None:
        Q, d0 = _fwd_basis(coords, mult)
        Q._d0 = d0                                                 # (rate control calls again with this Q and a larger mult)
    delta = Q._d0 * mult
    z = (coords @ Q) / delta
    k = torch.ceil(LOG_GRID * torch.log2((z.abs().amax(dim=1, keepdim=True) / FWD_QLIM).clamp_min(1.0))).clamp_(0, 255)   # 0 except outlier tokens
    kmax = k.max()
    lim, off = _qlim(FWD_QA, x.device)
    q = torch.maximum(torch.minimum(torch.round(z * torch.exp2(-k / LOG_GRID)), lim), -lim)
    return torch.cat([(q + off).to(torch.uint8), (kmax - k).to(torch.uint8)], 1).contiguous(), (torch.exp2(kmax / LOG_GRID) * delta).float(), Q

def fwd_from_symbols(s: Tensor, shape, s_max: Tensor, Q: Tensor) -> Tensor:
    n = s.size(0)
    lim, off = _qlim(FWD_QA, s.device)
    q = s[:, :WIRE_COLS].float() - off
    step = s_max * torch.exp2(-s[:, WIRE_COLS:].float() / LOG_GRID)
    Minv = (Q / Q.square().sum(0, keepdim=True).clamp_min(1e-30)).T       # inverse of a matrix with orthogonal columns
    coords = ((q * step) @ Minv).to(torch.bfloat16)
    return torch.cat([coords, torch.zeros(n, 1, dtype=torch.bfloat16, device=s.device)], dim=1).view(shape)

BWD_LAM, BWD_QMAX = 4.95, 5   # dithered backward: step = max|g| / BWD_LAM, codes in [-BWD_QMAX, BWD_QMAX]
DITHER_SEQ = [0]                 # this rank's count of backward messages: the dither seed, sent in the header
_DITHER_GEN = {}

def _dither(n: int, seed: int, dev) -> Tensor:
    """[n, WIRE_COLS] uniform [-0.5, 0.5) noise from a generator re-seeded with the header's seed: the same Philox
    stream on both ends of a link (bit-identical across GPUs, independent of the global RNG)"""
    g = _DITHER_GEN.get(dev)
    if g is None:
        g = _DITHER_GEN[dev] = torch.Generator(device=dev)
    g.manual_seed(seed)
    return torch.rand((n, WIRE_COLS), generator=g, device=dev, dtype=torch.float32) - 0.5

def _ubins(n: int, seed: int, dev) -> Tensor:
    """[n, 1 + WIRE_COLS] uint8: the dither bin (BW4_NB equal bins of [-1/2, 1/2)) of every backward code, column 0 (the class)
    unused. Computed from the very dither values bwd_symbols / bwd_from_symbols use: the same on both ends of a link."""
    u = _dither(n, seed, dev)
    b = ((u + 0.5) * BW4_NB).to(torch.uint8).clamp_(max=BW4_NB - 1)
    return torch.cat([torch.zeros(n, 1, dtype=torch.uint8, device=dev), b], 1).contiguous()

_BW3_KT = {}

def _bw3_kt(dev) -> Tensor:
    if dev not in _BW3_KT:
        _BW3_KT[dev] = torch.tensor(BW3_KS, dtype=torch.float32, device=dev)
    return _BW3_KT[dev]

def bwd_symbols(t: Tensor, seed: int, mult: float = 1.0, Q: Tensor = None):
    """-> ([n, 1 + WIRE_COLS] uint8: class | codes + 128, the message step (float32 scalar), the rotation)"""
    x = t.detach().reshape(-1, WIRE_COLS + 1)
    n = x.size(0)
    coords = x[:, :WIRE_COLS].float()
    a = coords.abs().amax(dim=1, keepdim=True)
    delta = (a.square().mean().sqrt() * (mult / BWD_LAM)).clamp_min(1e-30)      # one step for the whole message
    cls = (torch.floor(2 * torch.log2((a / delta).clamp_min(1e-30))) + BW3_OFF).clamp_(0, BW3_NCLS - 1)
    step = delta * torch.exp2(_bw3_kt(x.device)[cls.long()])                    # tokens above BW3_EMAX steps: delta * 2^k
    if Q is None:
        Q = _klt(coords / delta)
    q = torch.round((coords / step) @ Q + _dither(n, seed, x.device)).clamp_(-127, 127)
    return torch.cat([cls.to(torch.uint8), (q + 128).to(torch.uint8)], 1).contiguous(), delta, Q

def bwd_from_symbols(s: Tensor, shape, seed: int, delta: Tensor, Q: Tensor) -> Tensor:
    n = s.size(0)
    q = s[:, 1:].float() - 128
    step = delta * torch.exp2(_bw3_kt(s.device)[s[:, :1].long().clamp_(max=BW3_NCLS - 1)])
    coords = (((q - _dither(n, seed, s.device)) @ Q.T) * step).to(torch.bfloat16)
    return torch.cat([coords, torch.zeros(n, 1, dtype=torch.bfloat16, device=s.device)], dim=1).view(shape)

def _floor_bytes(n_tok: int, backward: bool, link: int) -> int:
    f = LEN_BYTES + math.ceil((BWD_LINK if backward else FWD_LINK)[link] * n_tok)
    return f + (f & 1)

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Fixed layout, no host syncs: [8-byte header] [rANS message, budget region] [sync block at offset `floor`].
    Header: int32 coded length | magic | sync kind | sync version (uint16). Billed: `floor` (+ the sync block)."""
    global BUDGET_GPU
    n_tok = t.numel() // (WIRE_COLS + 1)
    coder = BWD_CODER if backward else FWD_CODER
    seed = 0
    if backward:
        DITHER_SEQ[0] = (DITHER_SEQ[0] + 1) & 0x7FFFFFFF
        seed = DITHER_SEQ[0]
    link = rank - 1 if backward else rank       # the link this message travels on
    cap = _floor_bytes(n_tok, backward, link) - LEN_BYTES
    rs = RATE["b" if backward else "f"]
    m0 = BWD_MULT0 if backward else FWD_MULT0
    mult = max(m0, rs[3])                        # closed loop: start from the multiplier the previous message asked for
    target = RATE_MARGIN * cap - KLT_BYTES
    per = n_tok * WIRE_COLS / 8                  # bytes per (bit per coordinate)
    Q = None
    ub = _ubins(n_tok, seed, t.device) if backward else None    # backward: dither bins (known to both ends) select the code rows
    for _ in range(24):                          # rate control: coarsen this message's step until it fits its budget
        sym, s_max, Q = bwd_symbols(t, seed, mult, Q) if backward else fwd_symbols(t, mult, Q)
        hist = coder.histogram(sym, ub) if backward else coder.histogram(sym)
        est = float(coder.estimate(sym, hist))   # host sync; the stage's own compute is finished here
        if est <= target:
            break
        mult *= 2 ** min(max((1.3 if backward else 1.05) * (est - target) / per, 0.03), 1.0)      # a factor m coarser = ~log2(m) bits per coordinate less (backward: ~0.8)
    slack = (target - est) / per                 # bits per coordinate left under the budget
    rs[3] = max(m0, mult * 2 ** (-0.7 * (slack - RC_SLACK)))               # relax when there is slack, tighten when it is thin
    rs[0] += 1
    rs[1] += mult > m0
    rs[2] = max(rs[2], mult)
    rs[4] += math.log2(mult)
    floor = _floor_bytes(n_tok, backward, link)
    payload = torch.zeros(max(_floor_bytes(n_tok, False, link), _floor_bytes(n_tok, True, link)) // 2 + EXTRA,
                          dtype=torch.bfloat16, device=t.device)          # same shape on both legs of a link
    pb = payload.view(torch.uint8)
    cap = floor - LEN_BYTES
    msg, L = coder.encode(sym, cap - KLT_BYTES, hist, ub) if backward else coder.encode(sym, cap - KLT_BYTES, hist)
    L = L + KLT_BYTES                            # the rotation is part of the message
    rs[5] = L / n_tok if rs[5] is None else rs[5] + L / n_tok       # (device scalar: read only by rate_report at a validation)
    pb[LEN_BYTES:LEN_BYTES + KLT_BYTES] = Q.reshape(-1).view(torch.uint8)
    pb[LEN_BYTES + KLT_BYTES:LEN_BYTES + cap] = msg
    pb[:4] = L.to(torch.int32).view(1).view(torch.uint8)
    pb[12:16] = s_max.reshape(1).view(torch.uint8)
    if BUDGET_GPU is None:
        BUDGET_GPU = torch.zeros(6, dtype=torch.float64, device=t.device)
    o = 2 if backward else 0
    BUDGET_GPU[o] += 1
    BUDGET_GPU[o + 1] += (L > cap).to(torch.float64)
    BUDGET_GPU[4 + o // 2] = torch.maximum(BUDGET_GPU[4 + o // 2], L.to(torch.float64) / n_tok)
    pb[4].fill_(WIRE_MAGIC)
    if backward:
        for i in range(4):
            pb[8 + i].fill_((seed >> (8 * i)) & 255)
    used = floor
    body = None
    if backward and SYNC["g_left"] > 0 and SYNC["grad_outbox"] is not None:
        SYNC["g_left"] -= 1
        body, kind, ver = SYNC["grad_outbox"], KIND_G, SYNC["g_ver"]
    elif not backward and SYNC["a_left"] > 0 and SYNC["A_out"] is not None:
        SYNC["a_left"] -= 1
        body, kind, ver = SYNC["A_out"].detach().to(torch.bfloat16), KIND_A, SYNC["a_ver"]
    if body is not None:
        pb[5].fill_(kind); pb[6].fill_(ver & 255); pb[7].fill_((ver >> 8) & 255)
        so = floor // 2
        payload[so:so + HEADER] = sync_header(kind, ver, t.device)
        payload[so + HEADER:so + EXTRA] = body.reshape(-1)
        used += 2 * EXTRA
    return payload, used

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    n_tok = math.prod(shape[:-1])
    coder = BWD_CODER if backward else FWD_CODER
    pb = payload.view(torch.uint8)
    floor = _floor_bytes(n_tok, backward, rank if backward else rank - 1)
    cap = floor - LEN_BYTES
    h = pb[:LEN_BYTES].tolist()                                  # the one host sync per message
    L = h[0] | (h[1] << 8) | (h[2] << 16) | (h[3] << 24)
    if h[4] != WIRE_MAGIC or not (KLT_BYTES < L <= cap):
        # torch's shape inference ran the stage on an uninitialized buffer -> zeros, no sync block
        return torch.zeros(shape, dtype=torch.bfloat16, device=payload.device)
    Q = pb[LEN_BYTES:LEN_BYTES + KLT_BYTES].clone().view(torch.float32).view(WIRE_COLS, WIRE_COLS)
    s_max = pb[12:16].clone().view(torch.float32)[0]
    region = pb[LEN_BYTES + KLT_BYTES:LEN_BYTES + cap]
    if backward:
        sym = coder.decode(region, n_tok, _ubins(n_tok, h[8] | (h[9] << 8) | (h[10] << 16) | (h[11] << 24), payload.device))
    else:
        sym = coder.decode(region, n_tok)
    kind, ver = h[5], h[6] | (h[7] << 8)
    if kind == (KIND_G if backward else KIND_A):
        so = floor // 2
        body = payload[so + HEADER:so + EXTRA].view(MODEL_DIM, R_PROJ)
        if backward:
            if ver > SYNC["g_seen"]:
                SYNC["g_seen"] = ver
                SYNC["grad_inbox"] = body.clone()
        elif SYNC["A_in"] is not None and ver > SYNC["a_seen"]:
            SYNC["a_seen"] = ver
            STASH.bump(); SYNC["A_in"].data.copy_(body)
    if backward:
        return bwd_from_symbols(sym, shape, h[8] | (h[9] << 8) | (h[10] << 16) | (h[11] << 24), s_max, Q)
    return fwd_from_symbols(sym, shape, s_max, Q)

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

MASK_BLOCK = 64      # sparse block size of the attention BlockMask (make_blk1.py: 64 skips ~half the masked work of 128 blocks)

@torch.compiler.disable
def longctx_block_mask(tokens: Tensor, band: int = LONGCTX):
    """Causal + same-document + sliding-window mask over the whole microbatch flattened to one sequence.
    The block-level tables are computed directly instead of evaluating the mask on all n^2 token pairs: document ids
    are non-decreasing, so for a key block below a query block the closest token pair decides "any pair attends" and
    the farthest pair "every pair attends". Identical BlockMask (tested), ~13 ms less per microbatch on an H100."""
    doc = (tokens.reshape(-1) == EOT_ID).cumsum(0)
    idx = torch.arange(tokens.numel(), device=tokens.device)
    start = torch.where(tokens.reshape(-1) == EOT_ID, idx, torch.zeros_like(idx)).cummax(0).values   # first token of each one's document
    lo = torch.maximum(start, idx - (band - 1)).to(torch.int32)
    def mask_mod(b, h, q, kv):   # = (q >= kv) & (q - kv < band) & (doc[q] == doc[kv]): document ids never decrease (make_blk1.py)
        return (kv <= q) & (kv >= lo[q])
    n = tokens.numel()
    assert n % MASK_BLOCK == 0
    first, last = doc[0::MASK_BLOCK], doc[MASK_BLOCK - 1::MASK_BLOCK]        # document id of each block's first / last token
    nb, dev = n // MASK_BLOCK, tokens.device
    W = min(nb, (band + MASK_BLOCK - 2) // MASK_BLOCK + 1)        # block distances 0 .. W-1 can hold an attending pair
    blk = torch.arange(nb, device=dev)[:, None]
    def tables(d, q_side):
        """[blocks, W] grid: row block r against the block d away (kv side: key block r - d; q side: query block r + d)"""
        o = blk + d if q_side else blk - d
        ok = (o < nb) if q_side else (o >= 0)
        oc = o.clamp(0, nb - 1)
        qf, ql, kf, kl = (first[oc], last[oc], first[:, None], last[:, None]) if q_side else (first[:, None], last[:, None], first[oc], last[oc])
        gap = d * MASK_BLOCK
        below = ok & (d > 0)
        some = below & (gap - (MASK_BLOCK - 1) < band) & (qf == kl)      # first query token, last key token
        full = below & (gap + (MASK_BLOCK - 1) < band) & (ql == kf)      # last query token, first key token
        out = []
        for m in ((some & ~full) | (d == 0), full):
            order = torch.argsort(m.to(torch.int32), dim=-1, descending=True, stable=True)   # active blocks first, ascending index
            out += [m.sum(-1).to(torch.int32)[None, None].contiguous(), oc.gather(-1, order).to(torch.int32)[None, None].contiguous()]
        return out
    kn, ki, fkn, fki = tables(torch.arange(W - 1, -1, -1, device=dev)[None, :], False)   # key blocks in ascending order
    qn, qi, fqn, fqi = tables(torch.arange(W, device=dev)[None, :], True)                # query blocks in ascending order
    return BlockMask(seq_lengths=(n, n), kv_num_blocks=kn, kv_indices=ki, full_kv_num_blocks=fkn, full_kv_indices=fki,
                     q_num_blocks=qn, q_indices=qi, full_q_num_blocks=fqn, full_q_indices=fqi,
                     BLOCK_SIZE=(MASK_BLOCK, MASK_BLOCK), mask_mod=mask_mod)

########################################
#     Copy pointer (output mixture)    #
########################################
# The next-token distribution of the last stage is a mixture of the softmax and a pointer over the document so far
# (pointer-sentinel mixture / neural cache; modded-nanogpt PR #379 "CPLM"):
#     p(y) = p_lm(y) * (1 - a * (1 - a_sink)) + a * p_copy(y)
# p_lm   = the usual soft-capped softmax over the head's rows.
# a      = copy gate, sigmoid of its own linear read-out of the final hidden state (starts at 0.05).
# p_copy = one attention head (width CP_DIM) from the final hidden state over the earlier positions j of the same
#          document inside the attention window; position j stands for the token that FOLLOWED it (x[j+1], known by then), so
#          p_copy(y) = attention mass on the positions whose next token is y. A learned sink takes the rest (a_sink),
#          and that share goes back to the softmax. The mixture sums to one: it is a normalized next-token model.
# FlexAttention returns the log-sum-exp of the scores of each row, so two heads with the same queries and keys give
# everything: head 0 sees all sources, head 1 only the sources whose next token equals this position's target.
# The position itself is in both heads with its score forced to 0 (it is not a source: its next token is the target);
# it keeps every row non-empty, and the constant 1 it adds is removed in closed form. The call reuses the stage's
# attention BlockMask (same document, causal, sliding window), so the pointer costs one small attention call.
CP_DIM = 128                 # pointer width (= R_ANCHOR: the code of a source's next token joins its key)
                             # sources: the earlier positions of the same document inside the attention window (LONGCTX)
CP_SCALE = CP_DIM ** -0.5
CP_VDIM = 16                 # width of the (unused) value stream of the pointer's attention call

CP_NGRAM = 4                 # match levels: the source's last 1..4 tokens equal the querying position's last 1..4 tokens
CP_BONUS_SCALE = 4.0         # bonus = CP_BONUS_SCALE x parameter (the parameter moves at the scalar learning rate)
CP_EST = 256                 # positions (the last ones of the microbatch) of the dense copy that trains the bonuses

def cplm_grams(tok: Tensor):
    """32-bit ids of the 1..4-grams ENDING at each position of the flattened microbatch (tok: [N]). Levels 1 and 2 are
    exact (50304^2 < 2^32), levels 3 and 4 are 32-bit hashes (a false match once in ~4 x 10^9 pairs). Near the start of a
    document an n-gram reaches into the previous one; such a context matches nothing inside the document. At the start
    of the microbatch there is no previous token: those contexts match nothing either (no wrap-around)."""
    t = tok.long()
    m32 = 0xFFFFFFFF
    def mix(a, b):
        return ((a * 0x9E3779B1) ^ (b + 0x7F4A7C15 + (a << 6) + (a >> 2))) & m32
    first = torch.arange(t.numel(), device=t.device) == 0     # position 0 has no left context inside the microbatch:
    none = torch.full_like(t, m32)                            # its n-gram ids get a value that matches nothing
    g2 = torch.where(first, none, (torch.roll(t, 1) * 50304 + t) & m32)
    g3 = torch.where(first, none, mix(torch.roll(g2, 1), t))
    g4 = torch.where(first, none, mix(torch.roll(g3, 1), t))
    return tuple(torch.where(g >= 2**31, g - 2**32, g).int() for g in (t, g2, g3, g4))

def cplm_bonus_est(q: Tensor, k: Tensor, sink: Tensor, tgt: Tensor, nxt: Tensor, grams, doc: Tensor, bonus: Tensor,
                   lp_y: Tensor, zg: Tensor, w: Tensor):
    """Gradient path of the match bonuses: the mixture NLL of the last CP_EST positions, with the pointer computed
    densely over their window (same scores as the attention call). Everything except `bonus` comes in detached."""
    n = q.size(0)
    a = n - CP_EST
    b0 = a - LONGCTX + 1
    s = (q[a:].float() @ k[b0:].float().T) * CP_SCALE
    d = torch.arange(a, n, device=q.device)[:, None] - torch.arange(b0, n, device=q.device)[None, :]
    src = (d > 0) & (d < LONGCTX) & (doc[a:, None] == doc[None, b0:])
    for l in range(CP_NGRAM):
        s = s + (grams[l][a:, None] == grams[l][None, b0:]) * bonus[l]
    neg = torch.full_like(s, -1e4)                     # finite: a row without sources keeps a finite gradient (masked below)
    tsrc = src & (nxt[None, b0:] == tgt[a:, None])
    ninf = torch.full_like(sink[a:], -float("inf"))
    lw0 = torch.where(src.any(1), torch.logsumexp(torch.where(src, s, neg), 1), ninf)
    lw1 = torch.where(tsrc.any(1), torch.logsumexp(torch.where(tsrc, s, neg), 1), ninf)
    log_den = torch.logaddexp(sink[a:], lw0)
    return cplm_nll_ext(lp_y[a:], zg[a:], lw1 - log_den, sink[a:] - log_den, w[a:])[0]

def cplm_pointer(q: Tensor, k: Tensor, mask, sink: Tensor, tgt: Tensor, nxt: Tensor, grams, bonus: Tensor):
    """q, k: [N, CP_DIM]; mask: the stage's attention BlockMask over the flattened microbatch (same document, causal,
    sliding window: exactly the pointer's sources plus the position itself); sink: [N] float32 sink scores; tgt: [N]
    targets; nxt: [N] the input token after each position. Returns (log p_copy(target) [N], -inf where no source
    carries the target; log a_sink [N]), float32.
    Two heads share the queries and keys. The score modifier forces the position's own score to 0 in both heads (it is
    not a source: it keeps every row non-empty and its constant 1 is removed below), and in head 1 it drops the sources
    whose next token is not the target. The targets enter only there, as in a cross-entropy: to read off the
    probability the model gave to the right token."""
    n = q.size(0)
    g1, g2, g3, g4 = grams                 # n-gram ids of every position; bonus: [4] float32, a constant here (no gradient)
    def score_mod(score, b, h, q_idx, kv_idx):
        s = score + ((g1[q_idx] == g1[kv_idx]) * bonus[0] + (g2[q_idx] == g2[kv_idx]) * bonus[1]
                     + (g3[q_idx] == g3[kv_idx]) * bonus[2] + (g4[q_idx] == g4[kv_idx]) * bonus[3]).to(score.dtype)
        keep = (h == 0) | (tgt[q_idx] == nxt[kv_idx])
        return torch.where(q_idx == kv_idx, torch.zeros_like(score), torch.where(keep, s, torch.full_like(score, -float("inf"))))
    qq = q.view(1, 1, n, CP_DIM).expand(1, 2, n, CP_DIM)
    kk = k.view(1, 1, n, CP_DIM)
    out, aux = flex_attention(qq, kk, kk[..., :CP_VDIM], score_mod=score_mod, block_mask=mask, scale=CP_SCALE, enable_gqa=True,
                              return_aux=AuxRequest(lse=True), kernel_options=FLEX_KERNEL)
    # log(1 + summed source weights): all sources | sources holding the target. (The attention output itself is not
    # used; the zero-weight term only gives its gradient slot a tensor, which the backward kernel expects.)
    lse = aux.lse.float().view(2, n) + 0.0 * out.float().sum()
    has = lse > 0
    safe = torch.where(has, lse, torch.ones_like(lse))
    logw = torch.where(has, safe + torch.log(-torch.expm1(-safe)), torch.full_like(lse, -float("inf")))   # log of the summed weights
    log_den = torch.logaddexp(sink, logw[0])         # sink + all sources
    return logw[1] - log_den, sink - log_den

HEAD_CHUNK = 16384          # tokens per chunk of the head: the logits of one chunk exist at a time
HEAD_SH, HEAD_SH_OFF = 4, 0      # 1: exact head gradient; n: the dense part from one row in n (rows at this offset)
HEAD_MODE = 7                 # 7: HeadLP7 (make_head7.py); 2: the backward quantities are formed in the forward pass (no recompute); 3: with a hand-written kernel

def _lp_fwd(hb: Tensor, wb: Tensor, tg: Tensor):
    x = (hb @ wb.T).float()
    return -F.cross_entropy(15 * x * (x.square() + 15**2).rsqrt(), tg, reduction="none")

def _lp_bwd(hb: Tensor, wb: Tensor, tg: Tensor, g: Tensor):
    x = (hb @ wb.T).float()
    r = (x.square() + 15**2).rsqrt()
    G = torch.softmax(15 * x * r, 1).neg()                       # d log p(target) / d capped logits = onehot - softmax
    G = G.scatter_add(1, tg[:, None], torch.ones_like(g)[:, None])
    G = (G * (g[:, None] * 3375.0) * r * r * r).to(hb.dtype)     # x incoming gradient x derivative of the cap (15 * 225 * r^3)
    if HEAD_SH == 1:
        return G @ wb, (G.T @ hb).float()
    # sampled head gradient (modded-nanogpt PR #371): the entry at the target has the opposite sign of all others; it is
    # accumulated exactly for every row, the dense rest comes from one row in HEAD_SH (x HEAD_SH)
    gt = G.gather(1, tg[:, None]).float()
    coef = torch.where(torch.arange(hb.size(0), device=hb.device) % HEAD_SH == HEAD_SH_OFF, 1.0 - HEAD_SH, 1.0)
    gw = (G[HEAD_SH_OFF::HEAD_SH].T @ hb[HEAD_SH_OFF::HEAD_SH]).float() * HEAD_SH
    return G @ wb, gw.index_add(0, tg, (coef[:, None] * gt) * hb.float())

_lp_fwd_c = torch.compile(_lp_fwd, dynamic=False)
_lp_bwd_c = torch.compile(_lp_bwd, dynamic=False)

class HeadLP(torch.autograd.Function):
    """log p_lm(target) of every token, HEAD_CHUNK tokens at a time. The backward recomputes each chunk (one more head
    product per microbatch) and returns the exact gradients; nothing of the size of the logits is kept."""
    @staticmethod
    def forward(ctx, hb, wb, tg):
        ctx.save_for_backward(hb, wb, tg)
        w = wb.type_as(hb)
        return torch.cat([_lp_fwd_c(hb[i:i + HEAD_CHUNK], w, tg[i:i + HEAD_CHUNK]) for i in range(0, hb.size(0), HEAD_CHUNK)])

    @staticmethod
    def backward(ctx, g):
        hb, wb, tg = ctx.saved_tensors
        w = wb.type_as(hb)
        gh = torch.empty_like(hb)
        gw = torch.zeros(wb.shape, device=wb.device, dtype=torch.float32)
        for i in range(0, hb.size(0), HEAD_CHUNK):
            a, b = _lp_bwd_c(hb[i:i + HEAD_CHUNK], w, tg[i:i + HEAD_CHUNK], g[i:i + HEAD_CHUNK].float())
            gh[i:i + HEAD_CHUNK] = a
            gw += b
        return gh, gw, None

def _lp_fwd2(hb: Tensor, wb: Tensor, tg: Tensor, coef: Tensor):
    """one chunk: log p(target); U = d log p / d logits @ W (the gradient for the hidden state per unit of incoming
    gradient); the sampled rows of d log p / d logits; the head's exact target part per unit of incoming gradient"""
    x = (hb @ wb.T).float()
    r = (x.square() + 15**2).rsqrt()
    z = 15 * x * r
    lse = torch.logsumexp(z, 1, keepdim=True)
    G = (z - lse).exp().neg()                                    # -softmax
    lp = (z - lse).gather(1, tg[:, None]).squeeze(1)
    G = G.scatter_add(1, tg[:, None], torch.ones_like(lp)[:, None])
    G = (G * (3375.0 * r * r * r)).to(hb.dtype)                  # x derivative of the cap; per unit of incoming gradient
    gt = G.gather(1, tg[:, None]).float()
    return lp, G @ wb, G[HEAD_SH_OFF::HEAD_SH], (coef[:, None] * gt) * hb.float()

_lp_fwd2_c = torch.compile(_lp_fwd2, dynamic=False)

class HeadLP2(torch.autograd.Function):
    """As HeadLP, but everything the backward needs is formed in the forward pass per unit of incoming gradient (the
    loss is linear in each row's log p): no second pass over the logits. The dense part of the head gradient comes from
    one row in HEAD_SH (their rows of d log p / d logits are kept, 1 / HEAD_SH of the logits' size); the target part of
    every row and the gradient for the hidden state are exact."""
    @staticmethod
    def forward(ctx, hb, wb, tg):
        w = wb.type_as(hb)
        n = hb.size(0)
        coef = torch.where(torch.arange(HEAD_CHUNK, device=hb.device) % HEAD_SH == HEAD_SH_OFF, 1.0 - HEAD_SH, 1.0)
        lp = torch.empty(n, device=hb.device, dtype=torch.float32)          # results are written in place: no copies of
        U = torch.empty_like(hb)                                            # the big sampled block
        Gs = torch.empty(n // HEAD_SH, w.size(0), device=hb.device, dtype=hb.dtype)
        T = torch.empty(n, hb.size(1), device=hb.device, dtype=torch.float32)
        cs = HEAD_CHUNK // HEAD_SH
        for i in range(0, n, HEAD_CHUNK):
            lp[i:i + HEAD_CHUNK], U[i:i + HEAD_CHUNK], Gs[i // HEAD_SH:i // HEAD_SH + cs], T[i:i + HEAD_CHUNK] =                 _lp_fwd2_c(hb[i:i + HEAD_CHUNK], w, tg[i:i + HEAD_CHUNK], coef)
        ctx.save_for_backward(U, Gs, T, hb, tg)
        return lp

    @staticmethod
    def backward(ctx, g):
        U, Gs, T, hb, tg = ctx.saved_tensors
        g = g.float()
        gs = g[HEAD_SH_OFF::HEAD_SH]
        hs = (hb[HEAD_SH_OFF::HEAD_SH].float() * gs[:, None]).to(hb.dtype).contiguous()   # the incoming gradient scales the small factor
        gw = (Gs.T @ hs).float() * HEAD_SH
        gw = gw.index_add(0, tg, g[:, None] * T)
        return (U.float() * g[:, None]).to(hb.dtype), gw, None

import triton
import triton.language as tl

@triton.jit
def _head_e_kernel(x_ptr, e_ptr, s_ptr, V: tl.constexpr, BLOCK: tl.constexpr):
    # one row of raw logits x -> E = exp(cap(x)) * cap'(x) (written in the dtype of e_ptr) and S = sum exp(cap(x)).
    # cap(x) = 15 x / sqrt(x^2 + 225) lies in (-15, 15), so the exponentials need no shift. One read, one write.
    row = tl.program_id(0)
    xrow = x_ptr + row * V
    erow = e_ptr + row * V
    s = tl.sum(tl.zeros([BLOCK], dtype=tl.float32), axis=0)
    for c0 in range(0, V, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        m = cols < V
        x = tl.load(xrow + cols, mask=m, other=0.0).to(tl.float32)
        r = tl.rsqrt(x * x + 225.0)
        e = tl.where(m, tl.exp(15.0 * x * r), 0.0)
        tl.store(erow + cols, (e * (3375.0 * r * r * r)).to(e_ptr.dtype.element_ty), mask=m)
        s += tl.sum(e, axis=0)
    tl.store(s_ptr + row, s)

def _lp_fwd3(hb: Tensor, w: Tensor, tg: Tensor, coef: Tensor, xb: Tensor, eb: Tensor):
    """one chunk, eager: raw logits into xb, the kernel writes E and the row sums S; everything else is small. With
    G = d log p / d logits = -E / S + onehot(target) cap'(x_target):  U = G @ W,  gt = G[target]."""
    torch.mm(hb, w.T, out=xb)
    S = torch.empty(hb.size(0), device=hb.device, dtype=torch.float32)
    _head_e_kernel[(hb.size(0),)](xb, eb, S, V=xb.size(1), BLOCK=1024)
    xt = xb.gather(1, tg[:, None]).float().squeeze(1)
    rt = (xt.square() + 225.0).rsqrt()
    dt = 3375.0 * rt * rt * rt
    inv = 1.0 / S
    U = dt[:, None] * w[tg].float() - (eb @ w).float() * inv[:, None]
    gt = dt - eb.gather(1, tg[:, None]).float().squeeze(1) * inv
    return 15.0 * xt * rt - S.log(), U.to(hb.dtype), inv, dt, (coef * gt)[:, None] * hb.float()

class HeadLP3(torch.autograd.Function):
    """HeadLP2 with one hand-written kernel for the pass over the logits (one read, one write, one exponential per
    entry; no float32 copy of the logits). The sampled rows keep E (unnormalised); 1 / S and cap'(x_target) of those
    rows ride along. Same gradients as HeadLP2 up to rounding."""
    @staticmethod
    def forward(ctx, hb, wb, tg):
        w = wb.type_as(hb)
        n, V, C = hb.size(0), w.size(0), HEAD_CHUNK
        coef = torch.where(torch.arange(C, device=hb.device) % HEAD_SH == HEAD_SH_OFF, 1.0 - HEAD_SH, 1.0)
        lp = torch.empty(n, device=hb.device, dtype=torch.float32)
        inv = torch.empty(n, device=hb.device, dtype=torch.float32)
        dt = torch.empty(n, device=hb.device, dtype=torch.float32)
        U = torch.empty_like(hb)
        T = torch.empty(n, hb.size(1), device=hb.device, dtype=torch.float32)
        Es = torch.empty(n // HEAD_SH, V, device=hb.device, dtype=hb.dtype)
        xb = torch.empty(C, V, device=hb.device, dtype=hb.dtype)
        eb = torch.empty(C, V, device=hb.device, dtype=hb.dtype)
        for i in range(0, n, C):
            lp[i:i + C], U[i:i + C], inv[i:i + C], dt[i:i + C], T[i:i + C] = _lp_fwd3(hb[i:i + C], w, tg[i:i + C], coef, xb, eb)
            Es[i // HEAD_SH:(i + C) // HEAD_SH] = eb[HEAD_SH_OFF::HEAD_SH]
        ctx.save_for_backward(U, Es, T, hb, tg, inv[HEAD_SH_OFF::HEAD_SH].contiguous(), dt[HEAD_SH_OFF::HEAD_SH].contiguous())
        return lp

    @staticmethod
    def backward(ctx, g):
        U, Es, T, hb, tg, inv_s, dt_s = ctx.saved_tensors
        g = g.float()
        gs = g[HEAD_SH_OFF::HEAD_SH]
        hbs = hb[HEAD_SH_OFF::HEAD_SH].float()
        hs = (hbs * (gs * inv_s)[:, None]).to(hb.dtype).contiguous()
        gw = (Es.T @ hs).float() * (-float(HEAD_SH))
        gw.index_add_(0, tg[HEAD_SH_OFF::HEAD_SH], (HEAD_SH * gs * dt_s)[:, None] * hbs)
        gw.index_add_(0, tg, g[:, None] * T)
        return (U.float() * g[:, None]).to(hb.dtype), gw, None

@triton.jit
def _head_eb_kernel(x_ptr, b_ptr, e_ptr, s_ptr, es_ptr, V: tl.constexpr, BLOCK: tl.constexpr, SH: tl.constexpr, OFF: tl.constexpr):
    # as _head_e_kernel, with the head bias added to the logits here (the products then have even widths); one row in SH
    # is also written to the buffer of sampled rows
    row = tl.program_id(0)
    xrow = x_ptr + row * V
    erow = e_ptr + row * V
    samp = (row % SH) == OFF
    esrow = es_ptr + (row // SH) * V
    s = tl.sum(tl.zeros([BLOCK], dtype=tl.float32), axis=0)
    for c0 in range(0, V, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        m = cols < V
        x = tl.load(xrow + cols, mask=m, other=0.0).to(tl.float32) + tl.load(b_ptr + cols, mask=m, other=0.0)
        r = tl.rsqrt(x * x + 225.0)
        e = tl.where(m, tl.exp(15.0 * x * r), 0.0)
        val = (e * (3375.0 * r * r * r)).to(e_ptr.dtype.element_ty)
        tl.store(erow + cols, val, mask=m)
        tl.store(esrow + cols, val, mask=m & samp)
        s += tl.sum(e, axis=0)
    tl.store(s_ptr + row, s)

class HeadLP4(torch.autograd.Function):
    """HeadLP3 with the bias column kept out of the big products (a width of 513 gets a slow library kernel: 6.9 ms
    against 1.3 ms per 16k-row chunk on an H100): logits = h @ W^T, the kernel adds the bias; the bias gradient is its
    own small product. Same mathematics."""
    @staticmethod
    def forward(ctx, hb, wb, tg):
        D = hb.size(1) - 1
        h = hb[:, :D].contiguous()
        w = wb[:, :D].to(hb.dtype).contiguous()
        bias = wb[:, D].float().contiguous()
        n, V, C = hb.size(0), w.size(0), HEAD_CHUNK
        assert C % HEAD_SH == 0 and n % C == 0
        coef = torch.where(torch.arange(n, device=hb.device) % HEAD_SH == HEAD_SH_OFF, 1.0 - HEAD_SH, 1.0)
        S = torch.empty(n, device=hb.device, dtype=torch.float32)
        U = torch.zeros_like(hb)                                  # the column of ones gets no gradient
        ge = torch.empty(n, device=hb.device, dtype=torch.float32)
        Es = torch.empty(n // HEAD_SH, V, device=hb.device, dtype=hb.dtype)
        xb = torch.empty(C, V, device=hb.device, dtype=hb.dtype)
        eb = torch.empty(C, V, device=hb.device, dtype=hb.dtype)
        xt = torch.empty(n, device=hb.device, dtype=torch.float32)
        for i in range(0, n, C):
            torch.mm(h[i:i + C], w.T, out=xb)
            _head_eb_kernel[(C,)](xb, bias, eb, S[i:i + C], Es[i // HEAD_SH:(i + C) // HEAD_SH], V=V, BLOCK=1024, SH=HEAD_SH, OFF=HEAD_SH_OFF)
            t = tg[i:i + C, None]
            xt[i:i + C] = xb.gather(1, t).float().squeeze(1)
            ge[i:i + C] = eb.gather(1, t).float().squeeze(1)
            U[i:i + C, :D] = eb @ w
        xt = xt + bias[tg]
        rt = (xt.square() + 225.0).rsqrt()
        dt = 3375.0 * rt * rt * rt
        inv = 1.0 / S
        U[:, :D] = (dt[:, None] * w[tg].float() - U[:, :D].float() * inv[:, None]).to(hb.dtype)   # G @ W, G = -E / S + onehot dt
        T = (coef * (dt - ge * inv))[:, None] * hb.float()        # target entry of G, weight 1 per row in the end
        ctx.save_for_backward(U, Es, T, hb, tg, inv[HEAD_SH_OFF::HEAD_SH].contiguous(), dt[HEAD_SH_OFF::HEAD_SH].contiguous())
        return 15.0 * xt * rt - S.log()

    @staticmethod
    def backward(ctx, g):
        U, Es, T, hb, tg, inv_s, dt_s = ctx.saved_tensors
        D = hb.size(1) - 1
        g = g.float()
        gs = g[HEAD_SH_OFF::HEAD_SH]
        hbs = hb[HEAD_SH_OFF::HEAD_SH].float()
        sc = gs * inv_s
        hs = (hbs[:, :D] * sc[:, None]).to(hb.dtype).contiguous()
        ones = torch.zeros(sc.numel(), 8, device=hb.device, dtype=hb.dtype)   # the bias column as its own (8-wide) product
        ones[:, 0] = sc.to(hb.dtype)
        gw = torch.cat([(Es.T @ hs).float(), (Es.T @ ones).float()[:, :1]], 1) * (-float(HEAD_SH))
        gw.index_add_(0, tg[HEAD_SH_OFF::HEAD_SH], (HEAD_SH * gs * dt_s)[:, None] * hbs)
        gw.index_add_(0, tg, g[:, None] * T)
        return (U.float() * g[:, None]).to(hb.dtype), gw, None

# ---- HeadLP7: fused logits pass (make_head7.py) ----
HEAD_FUSED = 2   # 2: fused logits pass (_head_mme) on Hopper, cuBLAS + row kernel elsewhere; 1: fused everywhere; 0: never
HEAD_MM = dict(BM=128, BN=256, BK=64, GROUP_M=8, num_warps=8, num_stages=3)                  # fused kernel, pointer path
HEAD_MM_TMA = dict(BM=128, BN=128, BK=64, GROUP_M=8, num_warps=4, num_stages=3, FLAT=True, WS=False, OCC=2)   # Hopper: TMA, persistent, OCC programs per SM
HEAD_CHUNK_FUSED = 32768      # tokens per chunk of the fused path (H100: 2.6 ms less per 262k tokens than 16384, +1.2 GiB)
HEAD_HS_W = 8                 # extra columns of the sampled small factor: the bias column + zeros (an even product width)
try:
    from triton.tools.tensor_descriptor import TensorDescriptor as _TensorDescriptor
except Exception:
    _TensorDescriptor = None

@triton.jit
def _hm_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_M: tl.constexpr):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n

@triton.jit
def _hm_epi(acc, rows, cols, bias_ptr, ps_ptr, N, PSW, pid_n, MASK: tl.constexpr):
    # logits tile (fp32 accumulators) + bias -> the tile's row sums of exp(cap(x)) (stored) and E = exp(cap(x)) cap'(x)
    # (bf16, returned); cap(x) = 15 x / sqrt(x^2 + 225) lies in (-15, 15): no shift needed
    if MASK:
        cm = cols < N
        x = acc + tl.load(bias_ptr + cols, mask=cm, other=0.0)[None, :]
    else:
        x = acc + tl.load(bias_ptr + cols)[None, :]
    r = tl.rsqrt(x * x + 225.0)
    e = tl.exp2(x * r * 21.640425613334451)          # exp(15 x r) = 2^(x r 15 / ln 2)
    if MASK:
        e = tl.where(cm[None, :], e, 0.0)
    tl.store(ps_ptr + rows * PSW + pid_n, tl.sum(e, axis=1))
    return (e * (r * r * (r * 3375.0))).to(tl.bfloat16)

@triton.jit
def _head_mme_tma(a_desc, b_desc, e_desc, bias_ptr, ps_ptr, M, N, PSW, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr, GROUP_M: tl.constexpr, NUM_SMS: tl.constexpr, FLAT: tl.constexpr, WS: tl.constexpr,
                  MASK: tl.constexpr):
    # persistent: each program takes every NUM_SMS-th tile; the epilogue works on two column halves of the tile.
    # MASK = False when N is a multiple of BN (no column past the vocabulary). No branches here: a runtime `if` in this
    # loop breaks Triton 3.8's loop flattening (TritonGPUFuseNestedLoops)
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    tile_id_c = start_pid - NUM_SMS
    HB: tl.constexpr = BN // 2
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=FLAT, warp_specialize=WS):
        pid_m, pid_n = _hm_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_M)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(K // BK):
            a = a_desc.load([pid_m * BM, ki * BK])
            b = b_desc.load([pid_n * BN, ki * BK])
            acc = tl.dot(a, b.T, acc)
        tile_id_c += NUM_SMS
        pid_m, pid_n = _hm_pid(tile_id_c, num_pid_in_group, num_pid_m, GROUP_M)
        om = pid_m * BM
        on = pid_n * BN
        rows = om + tl.arange(0, BM)
        acc0, acc1 = tl.split(tl.permute(tl.reshape(acc, (BM, 2, HB)), (0, 2, 1)))
        val0 = _hm_epi(acc0, rows, on + tl.arange(0, HB), bias_ptr, ps_ptr, N, PSW, 2 * pid_n, MASK)
        e_desc.store([om, on], val0)
        val1 = _hm_epi(acc1, rows, on + HB + tl.arange(0, HB), bias_ptr, ps_ptr, N, PSW, 2 * pid_n + 1, MASK)
        e_desc.store([om, on + HB], val1)               # (a box past the vocabulary is clipped by the TMA unit)

@triton.jit
def _head_mme_ptr(h_ptr, w_ptr, bias_ptr, e_ptr, ps_ptr, M, N, PSW, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr, GROUP_M: tl.constexpr):
    # the same without TMA (GPUs before Hopper)
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BM)
    num_pid_n = tl.cdiv(N, BN)
    pid_m, pid_n = _hm_pid(pid, GROUP_M * num_pid_n, num_pid_m, GROUP_M)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    colc = tl.where(cols < N, cols, 0)
    ks = tl.arange(0, BK)
    a_ptrs = h_ptr + rows[:, None] * K + ks[None, :]
    b_ptrs = w_ptr + colc[:, None] * K + ks[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs).T, acc)
        a_ptrs += BK
        b_ptrs += BK
    val = _hm_epi(acc, rows, cols, bias_ptr, ps_ptr, N, PSW, pid_n, True)
    tl.store(e_ptr + rows[:, None] * N + cols[None, :], val, mask=(cols < N)[None, :])

@triton.jit
def _head_eb2_kernel(x_ptr, b_ptr, e_ptr, es_ptr, s_ptr, V: tl.constexpr, BLOCK: tl.constexpr, MS):
    # (no fused pass) one row of raw logits (+ bias) -> E into the sampled-row buffer (the first MS rows of the
    # permuted chunk) or the chunk buffer, and S. One read, one write, one exponential per entry.
    row = tl.program_id(0)
    xrow = x_ptr + row * V
    if row < MS:
        erow = es_ptr + row * V
    else:
        erow = e_ptr + (row - MS) * V
    s = tl.sum(tl.zeros([BLOCK], dtype=tl.float32), axis=0)
    for c0 in range(0, V, BLOCK):
        cols = c0 + tl.arange(0, BLOCK)
        m = cols < V
        x = tl.load(xrow + cols, mask=m, other=0.0).to(tl.float32) + tl.load(b_ptr + cols, mask=m, other=0.0)
        r = tl.rsqrt(x * x + 225.0)
        e = tl.where(m, tl.exp(15.0 * x * r), 0.0)
        tl.store(erow + cols, (e * (3375.0 * r * r * r)).to(e_ptr.dtype.element_ty), mask=m)
        s += tl.sum(e, axis=0)
    tl.store(s_ptr + row, s)

_HM_SMS = {}

def _head_mme(hp: Tensor, w: Tensor, bias: Tensor, eb: Tensor, es: Tensor, ps: Tensor) -> int:
    """hp: one chunk's rows, its MS = es.size(0) sampled rows first. E of those rows -> es, of the others -> eb; the
    partial row sums of exp(cap(x)) -> ps[:, :NT] (same row order as hp). Returns NT."""
    M, K = hp.shape
    N = w.shape[0]
    MS = es.shape[0]
    assert M * N < 2**31 and eb.shape[0] == M - MS > 0 and all(t.is_contiguous() for t in (hp, w, bias, eb, es, ps))
    dev = hp.device
    tma = _TensorDescriptor is not None and torch.cuda.get_device_capability(dev)[0] == 9 and N % 8 == 0 and K % 8 == 0
    cfg = dict(HEAD_MM_TMA if tma else HEAD_MM)
    occ = cfg.pop("OCC", 1)
    BM, BN = cfg["BM"], cfg["BN"]
    cfg["BK"] = min(cfg["BK"], K)
    assert MS % BM == 0 and M % BM == 0 and K % cfg["BK"] == 0
    NT = 2 * triton.cdiv(N, BN) if tma else triton.cdiv(N, BN)
    assert ps.shape[1] >= (2 * triton.cdiv(N, BN) if tma else NT)
    for a, e, p in ((hp[:MS], es, ps[:MS]), (hp[MS:], eb, ps[MS:])):        # sampled rows, then the others
        m = a.shape[0]
        if tma:
            if dev.index not in _HM_SMS:
                _HM_SMS[dev.index] = torch.cuda.get_device_properties(dev).multi_processor_count
            nsm = min(_HM_SMS[dev.index] * occ, (m // BM) * triton.cdiv(N, BN))
            a_desc = _TensorDescriptor(a, [m, K], [K, 1], [BM, cfg["BK"]])
            b_desc = _TensorDescriptor(w, [N, K], [K, 1], [BN, cfg["BK"]])
            e_desc = _TensorDescriptor(e, [m, N], [N, 1], [BM, BN // 2])
            _head_mme_tma[(nsm,)](a_desc, b_desc, e_desc, bias, p, m, N, ps.shape[1], K=K, NUM_SMS=nsm, MASK=N % BN != 0,
                                  **cfg)
        else:
            _head_mme_ptr[((m // BM) * triton.cdiv(N, BN),)](a, w, bias, e, p, m, N, ps.shape[1], K=K, **cfg)
    return NT

@triton.jit
def _hm_prow(r, C: tl.constexpr, SH: tl.constexpr, OFF: tl.constexpr):
    # position of row r in the permuted order of its chunk: the sampled rows first, then the other offsets in turn
    q = r % C
    c = q % SH
    pos = tl.where(c == OFF, 0, tl.where(c < OFF, c + 1, c))
    return r - q + pos * (C // SH) + q // SH

@triton.jit
def _head_fin_kernel(hb_ptr, w_ptr, bias_ptr, tg_ptr, s_ptr, u_ptr, lp_ptr, tsc_ptr, inv_ptr, D: tl.constexpr,
                     BD: tl.constexpr, C: tl.constexpr, SH: tl.constexpr, OFF: tl.constexpr):
    # one row: target logit (fp32 dot), log p(target), U = dt W[target] - (E @ W) / S in place, and the scalar of the
    # exact target part of the head gradient: G[target] = dt - E[target] / S, weight 1 - SH on a sampled row (whose
    # dense part already holds SH x (-E[target] / S)) plus SH x dt there
    r = tl.program_id(0)
    p = _hm_prow(r, C, SH, OFF)
    t = tl.load(tg_ptr + r)
    cols = tl.arange(0, BD)
    m = cols < D
    wv = tl.load(w_ptr + t * D + cols, mask=m, other=0.0).to(tl.float32)
    xt = tl.sum(tl.load(hb_ptr + r * (D + 1) + cols, mask=m, other=0.0).to(tl.float32) * wv, axis=0) + tl.load(bias_ptr + t)
    rt = tl.rsqrt(xt * xt + 225.0)
    dt = 3375.0 * rt * rt * rt
    s = tl.load(s_ptr + p)
    inv = 1.0 / s
    gt = dt - tl.exp(15.0 * xt * rt) * dt * inv
    tl.store(lp_ptr + r, 15.0 * xt * rt - tl.log(s))
    u = tl.load(u_ptr + p * D + cols, mask=m, other=0.0).to(tl.float32)
    tl.store(u_ptr + p * D + cols, (dt * wv - u * inv).to(u_ptr.dtype.element_ty), mask=m)
    tl.store(tsc_ptr + r, tl.where((r % SH) == OFF, (1.0 - SH) * gt + SH * dt, gt))
    tl.store(inv_ptr + r, inv)

@triton.jit
def _head_bwd_kernel(hb_ptr, u_ptr, g_ptr, tsc_ptr, inv_ptr, tg_ptr, gh_ptr, hs_ptr, gw_ptr, D: tl.constexpr,
                     HW: tl.constexpr, BD: tl.constexpr, C: tl.constexpr, SH: tl.constexpr, OFF: tl.constexpr):
    # one row: d hidden = g U; the exact target part g x scalar x [h, 1] added to the head-gradient row of the target;
    # a sampled row also writes its small factor -SH g / S x [h, 1, 0, ..] for the product with the sampled rows of E
    r = tl.program_id(0)
    p = _hm_prow(r, C, SH, OFF)
    cols = tl.arange(0, BD)
    g = tl.load(g_ptr + r)
    hv = tl.load(hb_ptr + r * (D + 1) + cols, mask=cols <= D, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + p * D + cols, mask=cols < D, other=0.0).to(tl.float32)
    tl.store(gh_ptr + r * (D + 1) + cols, (u * g).to(gh_ptr.dtype.element_ty), mask=cols <= D)
    t = tl.load(tg_ptr + r)
    tl.atomic_add(gw_ptr + t * HW + cols, (g * tl.load(tsc_ptr + r)) * hv, mask=cols <= D, sem="relaxed")
    if (r % SH) == OFF:
        sc = g * tl.load(inv_ptr + r) * (-SH)
        tl.store(hs_ptr + (r // SH) * HW + cols, (hv * sc).to(hs_ptr.dtype.element_ty), mask=cols < HW)

class HeadLP7(torch.autograd.Function):
    """HeadLP4 with the fused logits pass (_head_mme: no logits in HBM) and fewer passes around it. Same mathematics:
    value, U and the target part are exact; the dense part of the head gradient comes from one row in HEAD_SH. Inside a
    chunk the rows are taken in a permuted order (the sampled rows first: their E tiles go straight to Es); U and S
    stay in that order and the row kernels map each row to its place."""
    @staticmethod
    def forward(ctx, hb, wb, tg):
        D = hb.size(1) - 1
        w = wb[:, :D].to(hb.dtype).contiguous()
        bias = wb[:, D].float().contiguous()
        n, V, SH, OFF = hb.size(0), w.size(0), HEAD_SH, HEAD_SH_OFF
        fused = HEAD_FUSED == 1 or (HEAD_FUSED == 2 and torch.cuda.get_device_capability(hb.device)[0] == 9)
        C = HEAD_CHUNK_FUSED if fused and n % HEAD_CHUNK_FUSED == 0 else HEAD_CHUNK
        MS = C // SH
        assert SH > 1 and C % SH == 0 and n % C == 0 and hb.is_contiguous() and tg.is_contiguous()
        order = [OFF] + [c for c in range(SH) if c != OFF]
        idx = torch.cat([torch.arange(MS, device=hb.device) * SH + c for c in order])
        S = torch.empty(n, device=hb.device, dtype=torch.float32)
        U = torch.empty(n, D, device=hb.device, dtype=hb.dtype)
        Es = torch.empty(n // SH, V, device=hb.device, dtype=hb.dtype)
        hp = torch.empty(C, D, device=hb.device, dtype=hb.dtype)
        eb = torch.empty(C - MS, V, device=hb.device, dtype=hb.dtype)
        if fused:
            ps = torch.empty(C, triton.cdiv(V, 64), device=hb.device, dtype=torch.float32)
        else:
            xb = torch.empty(C, V, device=hb.device, dtype=hb.dtype)
        for i in range(0, n, C):
            torch.index_select(hb[i:i + C, :D], 0, idx, out=hp)
            es = Es[i // SH:(i + C) // SH]
            if fused:
                nt = _head_mme(hp, w, bias, eb, es, ps)
                torch.sum(ps[:, :nt], 1, out=S[i:i + C])
            else:
                torch.mm(hp, w.T, out=xb)
                _head_eb2_kernel[(C,)](xb, bias, eb, es, S[i:i + C], V=V, BLOCK=1024, MS=MS)
            torch.mm(es, w, out=U[i:i + MS])
            torch.mm(eb, w, out=U[i + MS:i + C])
        lp = torch.empty(n, device=hb.device, dtype=torch.float32)
        tsc = torch.empty(n, device=hb.device, dtype=torch.float32)
        inv = torch.empty(n, device=hb.device, dtype=torch.float32)
        _head_fin_kernel[(n,)](hb, w, bias, tg, S, U, lp, tsc, inv, D=D, BD=triton.next_power_of_2(D), C=C, SH=SH, OFF=OFF,
                               num_warps=4)
        ctx.save_for_backward(U, Es, hb, tg, tsc, inv)
        ctx.cso = (C, SH, OFF)
        return lp

    @staticmethod
    def backward(ctx, g):
        U, Es, hb, tg, tsc, inv = ctx.saved_tensors
        C, SH, OFF = ctx.cso
        n, D1 = hb.shape
        HW = D1 - 1 + HEAD_HS_W
        g = g.float().contiguous()
        gh = torch.empty_like(hb)
        hs = torch.empty(n // SH, HW, device=hb.device, dtype=hb.dtype)
        gw = torch.zeros(Es.size(1), HW, device=hb.device, dtype=torch.float32)
        _head_bwd_kernel[(n,)](hb, U, g, tsc, inv, tg, gh, hs, gw, D=D1 - 1, HW=HW, BD=triton.next_power_of_2(HW), C=C, SH=SH,
                               OFF=OFF, num_warps=4)
        gw = torch.addmm(gw, Es.T, hs, out_dtype=torch.float32)
        return gh, gw[:, :D1].contiguous(), None

@torch.compiler.disable
def head_lp(hb, wb, tg):
    if torch.is_grad_enabled():
        return (HeadLP7 if HEAD_MODE == 7 else HeadLP4 if HEAD_MODE == 4 else HeadLP3 if HEAD_MODE == 3 else HeadLP2 if HEAD_MODE == 2 else HeadLP).apply(hb, wb, tg)
    w = wb.type_as(hb)
    return torch.cat([_lp_fwd_c(hb[i:i + HEAD_CHUNK], w, tg[i:i + HEAD_CHUNK]) for i in range(0, hb.size(0), HEAD_CHUNK)])

# MEMORY (measured on the compiled last stage, scratchpad/mem_stage.py). With a per-token loss the gradient of the
# logits is a longer expression than in the plain summed cross-entropy; if it has two consumers (the cast for the two
# matrix products and the column sum that is the head bias gradient) the compiler writes it out as a float32 buffer of
# the size of the logits: 24.6 GiB per microbatch in the backward pass, which does not fit next to the kept graphs on an
# 80 GB card. The caller therefore lets the head bias ride inside the matrix product (a column of ones), so that the
# gradient has a single consumer and only the bf16 head output is kept, as in the plain loss.
def cplm_mix(lm: Tensor, cp: Tensor, alpha: Tensor, logas: Tensor, hit: Tensor, w: Tensor):
    """Summed NLL of the two-part mixture (log of the softmax part, log of the copy part) and, for the log only,
    sums over the positions of [copy gate, copy part's share of p(target), sink share, 1, target has a source]."""
    logp = torch.logaddexp(lm, cp)
    nll = -logp if w is None else -logp * w
    with torch.no_grad():
        st = torch.stack([alpha.sum(), (cp - logp).exp().sum(), logas.exp().sum(), torch.ones_like(alpha).sum(), hit.float().sum()])
    return nll.sum(), st

CP_GATE0 = -2.944            # external gate: logit of the copy share at init (sigmoid = 0.05)

def cplm_nll_ext(lp_y: Tensor, zg: Tensor, logpc: Tensor, logas: Tensor, w: Tensor = None):
    """Mixture with an external gate a = sigmoid(zg) instead of the <copy> row: p(y) = softmax(y) (1 - a (1 - a_sink))
    + a p_copy(y), softmax over all rows as in the plain loss (lp_y = its log-probability of the target)."""
    alpha = torch.sigmoid(zg)
    keep = (1 - alpha * (1 - logas.exp())).clamp_min(1e-30)
    lm = lp_y + keep.log()
    hit = torch.isfinite(logpc)
    cp = torch.where(hit, F.logsigmoid(zg) + torch.where(hit, logpc, torch.zeros_like(logpc)), torch.full_like(lp_y, -float("inf")))
    return cplm_mix(lm, cp, alpha, logas, hit, w)

CP_EVAL_BAND = [16384]     # validation only: how far back the pointer looks (0: the attention window)
CP_BAND_TEST = ()     # log only: bands scored once more at the last validation

LAST_SPLIT = 2          # the last rank works through its 512-row microbatch in this many parts
EARLY_UPDATE = True     # last rank: the optimizer update is launched from LastLazy.backward (hides its host time)
_PART = {}

class LastLazy(torch.autograd.Function):
    """The last rank's training pass over one microbatch, done when its backward is called (as a checkpointed block
    recomputes in backward): forward and backward of one part at a time, because the saved activations of all 512 rows
    do not fit one GPU. The forward call only takes the unpacked wire tensor in, so a microbatch received before a
    validation is worked on right after it, while the next message is on the wire. Returns the gradients of the summed
    loss of the parts; the loss value itself is not used in training (0 here)."""
    @staticmethod
    def forward(ctx, xu, targets, tokens, *ps):
        ctx.save_for_backward(xu, targets, tokens)
        return torch.zeros((), device=xu.device)

    @staticmethod
    def backward(ctx, g):
        xu, targets, tokens = ctx.saved_tensors
        ps, n = _PART["p"], xu.size(0) // LAST_SPLIT
        gx, gp = [], [None] * len(ps)
        with torch.enable_grad():
            for i in range(LAST_SPLIT):
                sl = slice(i * n, (i + 1) * n)
                xi = xu.detach()[sl].clone().requires_grad_(True)
                li = _PART["f"](xi, targets[sl], tokens[sl])
                gr = torch.autograd.grad(li, [xi] + ps, allow_unused=True)
                gx.append(gr[0])
                for j, t in enumerate(gr[1:]):
                    if t is not None:
                        gp[j] = t if gp[j] is None else gp[j] + t
                del li, gr
                if i == 0 and _SOAP_SIDE_TODO:       # make_r7.py: the previous update's eigenbasis QRs, next to the parts
                    soap_side_launch()
        gps = [None if t is None else t * g.to(t.dtype) for t in gp]
        hook = _PART.pop("early", None)
        if hook is not None:                 # this step's optimizer update, launched while the GPU still runs the last part
            for p, t in zip(ps, gps):
                if t is not None:
                    p.grad = t if p.grad is None else p.grad + t
            hook()
            _PART["ran"] = True
            gps = [None] * len(gps)
        return (torch.cat(gx) * g.to(gx[0].dtype), None, None, *gps)

@torch.compiler.disable
def split_loss(stg, xu: Tensor, targets: Tensor, tokens: Tensor):
    if "f" not in _PART:
        _PART["f"] = torch.compile(stg.part, dynamic=False)
        _PART["p"] = [p for p in stg.parameters() if p.requires_grad]
        n = xu.size(0) // LAST_SPLIT           # first call: compile the part's forward and backward here, on the main thread
        with torch.enable_grad():
            xi = xu.detach()[:n].clone().requires_grad_(True)
            torch.autograd.grad(_PART["f"](xi, targets[:n], tokens[:n]), [xi] + _PART["p"], allow_unused=True)
        del xi
    return LastLazy.apply(xu, targets, tokens, *_PART["p"])

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        if self.is_first:
            self.norm1 = gpt.norm1
        self.block = StageBlocks([gpt.blocks[sum(STAGE_LAYERS[:stage_index]) + j] for j in range(STAGE_LAYERS[stage_index])])
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
            self.cp_q, self.cp_kproj, self.cp_sink_bias = gpt.cp_q, gpt.cp_kproj, gpt.cp_sink_bias
            self.cp_q_gains, self.cp_e_gains = gpt.cp_q_gains, gpt.cp_e_gains
            self.cp_match_bias = gpt.cp_match_bias
            self.register_buffer("cp_stat", torch.zeros(5), persistent=False)
            self.cp_gproj = gpt.cp_gproj
            self.cp_head_bias = gpt.cp_head_bias
        if not self.is_last:    # outbound boundary: this rank OWNS A_i and learns it with SPEL
            self.A_out = gpt.bridge_A[stage_index]
            self.alpha_r = gpt.alpha_r[stage_index]
            self.beta = gpt.beta[stage_index]
            SYNC["A_out"] = self.A_out
        if not self.is_first:   # inbound boundary: this rank MIRRORS A_{i-1} (overwritten from the wire)
            self.A_in = gpt.bridge_A[stage_index - 1]
            self.alpha_m = gpt.alpha_m[stage_index - 1]
            self.dc_bias = gpt.dc_bias[stage_index - 1]
            SYNC["A_in"] = self.A_in
            self.wire_meta = ((mbs, 1024, R_PROJ + 1), torch.bfloat16)
        # this stage's rank-4 anchor table + frozen seed-derived P
        self.anchor = gpt.anchor_E[stage_index]
        self.ngram = gpt.ngram_E[stage_index]
        self.ngram_g_bias = gpt.ngram_g_bias[stage_index]
        self.register_buffer("ngram_P", orthonormal_columns(MODEL_DIM, NG_DIM, seed=3000 + stage_index))
        gen = torch.Generator().manual_seed(4000 + stage_index)
        self.register_buffer("ngram_sign", torch.randn(8192, NG_DIM, generator=gen).sign())
        self.register_buffer("P", orthonormal_columns(MODEL_DIM, R_ANCHOR, seed=2000 + stage_index))

    def ngram_vec(self, tokens: Tensor, dtype) -> Tensor:
        """Hashed bigram + trigram code (sign trick), per 1024-row (positions before the row start use reserved rows)."""
        t0 = tokens.long()
        t1 = torch.cat([torch.full_like(t0[:, :1], -1), t0[:, :-1]], dim=1)
        t2 = torch.cat([torch.full_like(t0[:, :2], -1), t0[:, :-2]], dim=1)
        m = NG_ROWS - 1
        bi = torch.where(t1 >= 0, ((36313 * t0) ^ (27191 * t1)) % m, torch.full_like(t0, m))
        tri = torch.where(t2 >= 0, ((17351 * t0) ^ (60961 * t1) ^ (45259 * t2)) % m, torch.full_like(t0, m)) + NG_ROWS
        bs = torch.where(t1 >= 0, ((30011 * t1) ^ (48271 * t0)) & 8191, torch.zeros_like(t0))
        ts = torch.where(t2 >= 0, ((26801 * t2) ^ (39779 * t1) ^ (58699 * t0)) & 8191, torch.zeros_like(t0))
        E = self.ngram.to(dtype)
        S = self.ngram_sign.to(dtype)
        v = F.embedding(bi, E) * F.embedding(bs, S) + F.embedding(tri, E) * F.embedding(ts, S)
        return (v @ self.ngram_P.to(dtype).T) * self.ngram_g_bias.type_as(v)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, tokens_local: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.norm1(anchor_lookup(tokens, self.anchor, self.P, torch.bfloat16))   # E_0 P_0^T is the embedding
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            if LAST_SPLIT > 1 and self.is_last and torch.is_grad_enabled():   # training: the last rank takes the microbatch in parts
                return split_loss(self, x, targets, tokens_local)
            tokens = tokens_local                     # token ids from this rank's own (frozen) data loader
            x = self.recv(x, tokens)
        return self.body(x, tokens, targets)

    def recv(self, x: Tensor, tokens: Tensor):
        x, _ = decode(x, self.A_in)
        x = x + self.dc_bias.type_as(x)           # the common vector is learned here, without delay (upstream gets no gradient for it)
        return x + anchor_lookup(tokens, self.anchor, self.P, x.dtype)   # destination anchor

    def part(self, x: Tensor, targets: Tensor, tokens: Tensor):
        return self.body(self.recv(x, tokens), tokens, targets)

    def body(self, x: Tensor, tokens: Tensor, targets: Tensor = None):
        x = x + self.ngram_vec(tokens, x.dtype)       # hashed n-gram features (token ids are local: no wire cost)
        h = x                            # incoming residual stream
        if not self.is_first:
            x = self.alpha_m.type_as(x) * x

        ve = None
        if VALUE_EMB:
            table = self.ve_embed.weight if VE_SEP else self.anchor
            ve = F.rms_norm(F.embedding(tokens, table.to(torch.bfloat16)), (VE_DIM,))
        mask = None
        if LONGCTX:
            mask = longctx_block_mask(tokens)
        elif DOC_MASK:
            doc = (tokens == EOT_ID).cumsum(1)
            T = tokens.size(1)
            causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril()
            mask = ((doc[:, :, None] == doc[:, None, :]) & causal).unsqueeze(1)
        x = self.block(x, ve, mask)
        if self.is_last:                 # returns the per-microbatch loss scalar (mixture of the softmax and the copy pointer)
            hn = self.norm2(x)
            tg = targets.view(-1).clamp_min(0)
            h2 = hn.view(tg.numel(), -1)
            wb = torch.cat([self.proj.weight, self.proj.bias[:, None]], dim=1)                 # head bias as an extra column
            lp_y = head_lp(torch.cat([h2, torch.ones_like(h2[:, :1])], dim=1), wb, tg)         # chunked head, soft cap, log p(target)
            zg = self.cp_gproj(hn).float().view(-1) + CP_GATE0
            q = F.rms_norm(self.cp_q(hn), (CP_DIM,)) * self.cp_q_gains.type_as(hn)
            nxt = torch.roll(tokens.reshape(-1), -1)                     # the input token after each position (never used for the last one)
            ke = F.rms_norm(F.embedding(nxt, self.anchor.detach().to(hn.dtype)), (CP_DIM,))
            kh = F.rms_norm(self.cp_kproj(F.embedding(nxt, self.proj.weight.detach().to(hn.dtype))), (CP_DIM,))   # key read-out of the head's row of that token
            k = F.rms_norm(self.cp_kproj(hn) + self.cp_e_gains.type_as(hn) * ke.view_as(q) + self.cp_head_bias.type_as(hn) * kh.view_as(q), (CP_DIM,))
            sink = (q.float().view(-1, CP_DIM) @ self.cp_sink_bias.float()) * CP_SCALE
            grams = cplm_grams(tokens.reshape(-1))      # before the validation-only mask call below: that call splits the
            bonus = CP_BONUS_SCALE * self.cp_match_bias.float()   # compiled graph, and the kernel wants these as ready tensors
            wts = (targets.view(-1) >= 0).float()
            pmask = mask
            if CP_EVAL_BAND[0] and not torch.is_grad_enabled():      # validation only: a longer look-back than the attention window
                pmask = longctx_block_mask(tokens, CP_EVAL_BAND[0])
            logpc, logas = cplm_pointer(q.view(-1, CP_DIM), k.view(-1, CP_DIM), pmask, sink, targets.view(-1), nxt.long(), grams, bonus.detach())
            loss, st = cplm_nll_ext(lp_y, zg, logpc, logas, wts)
            if torch.is_grad_enabled():      # gradient path of the match bonuses (adds 0 to the loss value)
                est = cplm_bonus_est(q.view(-1, CP_DIM).detach(), k.view(-1, CP_DIM).detach(), sink.detach(), targets.view(-1), nxt.long(),
                                     grams, (tokens.reshape(-1) == EOT_ID).cumsum(0), bonus, lp_y.detach(), zg.detach(), wts)
                loss = loss + (est - est.detach())
            if not torch.is_grad_enabled():  # validation (log only): the pointer's statistics
                self.cp_stat.add_(st)
            return loss
        x = self.alpha_r.type_as(x) * h + self.beta.type_as(x) * x      # hyper-connection update
        x = x - anchor_lookup(tokens, self.anchor, self.P, x.dtype)   # source anchor
        x = encode(x, tokens, self.A_out)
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
    a, b, c = NS_COEFFS
    for _ in range(NS_STEPS):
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

SOAP_BETA2 = 0.90                 # covariance + second-moment decay (modded-nanogpt track 3, record #44)
SOAP_FREQUENCY = 10                # eigenbasis refresh period (QR power step)
SOAP_MAX_DIM = 4096                # sides larger than this (the wide FFN side of a factor) stay unrotated (one-sided SOAP)

SOAP_NEXT_PHASE = [0]

def soap_eigenbasis(mat: Tensor) -> Tensor:
    try:
        _, q = torch.linalg.eigh(mat)
    except RuntimeError:
        _, q = torch.linalg.eigh(mat.double())
        q = q.float()
    return torch.flip(q, [1])

_SOAP_QR_LOCK = threading.Lock()      # one LAPACK QR at a time (each uses the process's intra-op threads)
SOAP_CPU_THREADS = 8                  # LAPACK threads of a QR worker
SOAP_CPU_MIN_CORES = 10               # CPU cores per GPU of this node needed for the CPU path (4 heavy ranks x 8 threads + the main threads)
SOAP_CPU_CORES = (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)) // max(1, torch.cuda.device_count())
SOAP_CPU_QR = [False]   # ff5r: eigenbasis QR always on the GPU (side stream, make_r7.py) on every machine; was [SOAP_CPU_CORES >= SOAP_CPU_MIN_CORES]. False: refresh on the GPU (too few cores, or the CPU missed its deadline SOAP_CPU_MISSES times)
SOAP_CPU_MISSES = 3
SOAP_CPU_GRACE = 30                   # misses in the first optimizer steps do not count (compilation stalls, bursts of start-up steps)
_SOAP_SAID = []
_SOAP_LIVE = []                       # worker threads that may still be running
atexit.register(lambda: [t.join(10) for t in list(_SOAP_LIVE)])    # never tear the interpreter down under a running QR
_SOAP_HAS_WIDE = [False]              # this rank owns wide rotated sides: only such (compute-bound) ranks use CPU threads
if SOAP_CPU_QR[0]:
    torch.set_num_threads(SOAP_CPU_THREADS)
SOAP_CPU_WIDE = 1024                  # sides at least this wide: at most ONE per optimizer step goes to the CPU (0.4-0.5 s of QR)
_SOAP_TICK = [0, -1, 0]               # optimizer step counter, step of the last wide CPU refresh, deadline misses so far

SOAP_LATE_OK = True                   # see make_early_upd.py
_SOAP_LATE = set()
_SOAP_PIN = {}                        # matrix shape -> (page-locked host buffer in, page-locked host buffer out), made by the main thread
SOAP_GPU_SIDE = True                 # make_r7.py: GPU-path refresh QRs run on a side CUDA stream (same QR, same result)
_SOAP_SIDE = {}                       # device -> side stream
_SOAP_SIDE_TODO = []                  # (m, event after m, holder): QRs not launched yet (last rank: launched in the next LastLazy.backward)

def soap_side_launch():
    """launch every pending side-stream QR; each holder gets [q, done event]"""
    todo = list(_SOAP_SIDE_TODO)
    _SOAP_SIDE_TODO.clear()
    for m, ev_m, holder in todo:
        sd = _SOAP_SIDE.get(m.device)
        if sd is None:
            sd = _SOAP_SIDE[m.device] = torch.cuda.Stream(device=m.device)
        sd.wait_event(ev_m)                  # m is computed (its matrix lives in the pending entry until adoption)
        with torch.cuda.stream(sd):
            q = torch.linalg.qr(m)[0]
            ev = torch.cuda.Event()
            ev.record(sd)
        holder.extend([q, ev])

def _soap_pinned(m: Tensor):
    key = tuple(m.shape)
    if key not in _SOAP_PIN:
        _SOAP_PIN[key] = (torch.empty(key, dtype=m.dtype).pin_memory(), torch.empty(key, dtype=m.dtype).pin_memory())
    return _SOAP_PIN[key]

def _soap_qr_cpu(m: Tensor, bufs, holder: list, stop: list):
    """worker thread: orthonormal factor of m by Householder QR on the CPU, result back on m's device.
    Plain blocking copies on the main stream, through page-locked buffers (a pageable copy of 47 MB keeps the main
    thread's kernel launches waiting for the length of the copy; a page-locked one is a short DMA transfer)."""
    try:
        with _SOAP_QR_LOCK:                  # one refresh at a time: the buffers of a shape are shared, the QR uses all CPU threads
            if stop:                         # the main thread has already done this refresh itself
                return
            if m.is_cuda:
                with torch.cuda.device(m.device):
                    src, dst = bufs
                    src.copy_(m)                              # waits until the product has been computed
                    dst.copy_(torch.linalg.qr(src)[0])
                    out = torch.empty_like(m)
                    out.copy_(dst)
            else:
                out = torch.linalg.qr(m)[0]
        holder.append(out)
    except BaseException as e:           # surfaces when the result is installed
        holder.append(e)

def soap_adopt_b(st):
    """install the eigenbases whose QR was started in the previous optimizer step (before this step's preconditioning).
    A worker that is not done by now is not waited for: that QR is redone on the GPU (the old synchronous path), and after
    SOAP_CPU_MISSES such misses the CPU path is switched off for the rest of the run, so a slow or busy CPU can never set
    the pace of the pipeline."""
    keep = []
    for ent in st.pop("pending", ()):
        side, dim, i, order, m, th, holder, stop = ent
        if SOAP_LATE_OK and rank == world_size - 1 and th is not None and th.is_alive() and not holder and id(stop) not in _SOAP_LATE:
            _SOAP_LATE.add(id(stop))         # one more step for this worker (its input is ready only after the last part)
            keep.append(ent)
            continue
        _SOAP_LATE.discard(id(stop))
        if th is not None and not th.is_alive() and holder and isinstance(holder[0], BaseException):
            SOAP_CPU_QR[0] = False           # the worker failed (page-locked memory, LAPACK, ...): stay on the GPU from here on
            print(f"SOAP: CPU QR failed on rank {rank} ({type(holder[0]).__name__}): eigenbasis refresh back on the GPU for good", flush=True)
            th = None
        if th is not None and (th.is_alive() or not holder):
            stop.append(1)
            if _SOAP_TICK[0] <= SOAP_CPU_GRACE:
                pass                         # start-up: this refresh on the GPU, not counted
            elif _SOAP_TICK[2] + 1 >= SOAP_CPU_MISSES and SOAP_CPU_QR[0]:
                _SOAP_TICK[2] += 1
                SOAP_CPU_QR[0] = False
                print(f"SOAP: CPU QR late {_SOAP_TICK[2]} times on rank {rank}: eigenbasis refresh back on the GPU for good", flush=True)
            else:
                _SOAP_TICK[2] += 1
                print(f"SOAP: CPU QR not ready after one step on rank {rank} (miss {_SOAP_TICK[2]}): this refresh on the GPU", flush=True)
            th = None
        if th is None and len(holder) == 2 and isinstance(holder[1], torch.cuda.Event):   # side-stream QR (make_r7.py)
            cur = torch.cuda.current_stream(m.device)
            cur.wait_event(holder[1])
            q = holder[0]
            q.record_stream(cur)
        else:
            if th is None and _SOAP_SIDE_TODO:
                _SOAP_SIDE_TODO[:] = [x for x in _SOAP_SIDE_TODO if x[2] is not holder]
            q = torch.linalg.qr(m)[0] if th is None else holder[0]
        st["q_" + side][i] = q
        st["exp_avg_sq"][i] = st["exp_avg_sq"][i].index_select(dim, order)
    if keep:
        st["pending"] = keep

def soap_refresh_side(gg: Tensor, q: Tensor, exp_avg_sq: Tensor, dim: int):
    order = torch.argsort(torch.diag(q.T @ gg @ q), descending=True)
    q, exp_avg_sq = q[:, order], exp_avg_sq.index_select(dim, order)
    q, _ = torch.linalg.qr(gg @ q)
    return q, exp_avg_sq

def soap_init_state(p: Tensor, state):
    state["exp_avg_sq"] = torch.zeros(p.shape, dtype=torch.float32, device=p.device)
    state["row_gg"] = torch.zeros(p.size(0), p.size(0), dtype=torch.float32, device=p.device) if p.size(0) <= SOAP_MAX_DIM else None
    state["col_gg"] = torch.zeros(p.size(1), p.size(1), dtype=torch.float32, device=p.device) if p.size(1) <= SOAP_MAX_DIM else None
    state["q_row"] = state["q_col"] = None
    state["soap_step"] = 0
    state["soap_phase"] = SOAP_NEXT_PHASE[0] % SOAP_FREQUENCY      # refresh steps are spread over the period
    SOAP_NEXT_PHASE[0] += 1

def soap_precondition(update: Tensor, state) -> Tensor:
    """SOAP-Muon: Adam-style diagonal scaling in the gradient-covariance eigenbasis (each side optional), norm preserved."""
    if state["soap_step"] == 0:
        return update
    u = update.float()
    q_row, q_col = state["q_row"], state["q_col"]
    projected = u
    if q_row is not None:
        projected = q_row.T @ projected
    if q_col is not None:
        projected = projected @ q_col
    state["exp_avg_sq"].mul_(SOAP_BETA2).add_(projected.square(), alpha=1 - SOAP_BETA2)
    pre = projected / state["exp_avg_sq"].clamp_min(1e-16).sqrt()
    if q_row is not None:
        pre = q_row @ pre
    if q_col is not None:
        pre = pre @ q_col.T
    pre.mul_(u.norm() / pre.norm().clamp_min(1e-12))
    return pre.to(update.dtype)

def soap_update_stats(grad: Tensor, state):
    g = grad.float()
    first = state["soap_step"] == 0
    refresh = (state["soap_step"] + state["soap_phase"]) % SOAP_FREQUENCY == 0
    if state["row_gg"] is not None:
        state["row_gg"].lerp_(g @ g.T, 1 - SOAP_BETA2)
        if first:
            state["q_row"] = soap_eigenbasis(state["row_gg"])
        elif refresh:
            state["q_row"], state["exp_avg_sq"] = soap_refresh_side(state["row_gg"], state["q_row"], state["exp_avg_sq"], 0)
    if state["col_gg"] is not None:
        state["col_gg"].lerp_(g.T @ g, 1 - SOAP_BETA2)
        if first:
            state["q_col"] = soap_eigenbasis(state["col_gg"])
        elif refresh:
            state["q_col"], state["exp_avg_sq"] = soap_refresh_side(state["col_gg"], state["q_col"], state["exp_avg_sq"], 1)
    state["soap_step"] += 1

def soap_init_state_b(g: Tensor, st):
    """batched twin of soap_init_state for a stack [B, m, n] of same-shape matrices"""
    B, m, n = g.shape
    st["exp_avg_sq"] = torch.zeros(g.shape, dtype=torch.float32, device=g.device)
    st["row_gg"] = torch.zeros(B, m, m, dtype=torch.float32, device=g.device) if m <= SOAP_MAX_DIM else None
    st["col_gg"] = torch.zeros(B, n, n, dtype=torch.float32, device=g.device) if n <= SOAP_MAX_DIM else None
    if any(SOAP_CPU_WIDE <= d <= SOAP_MAX_DIM for d in (m, n)):
        _SOAP_HAS_WIDE[0] = True
    st["q_row"] = st["q_col"] = None
    st["soap_step"] = 0
    st["soap_phase"] = [(SOAP_NEXT_PHASE[0] + i) % SOAP_FREQUENCY for i in range(B)]   # refresh steps spread over the period
    SOAP_NEXT_PHASE[0] += B

def soap_precondition_b(update: Tensor, st) -> Tensor:
    """batched twin of soap_precondition (per-matrix norms preserved)"""
    if st["soap_step"] == 0:
        return update
    u = update.float()
    q_row, q_col = st["q_row"], st["q_col"]
    projected = u
    if q_row is not None:
        projected = q_row.mT @ projected
    if q_col is not None:
        projected = projected @ q_col
    st["exp_avg_sq"].mul_(SOAP_BETA2).add_(projected.square(), alpha=1 - SOAP_BETA2)
    pre = projected / st["exp_avg_sq"].clamp_min(1e-16).sqrt()
    if q_row is not None:
        pre = q_row @ pre
    if q_col is not None:
        pre = pre @ q_col.mT
    pre.mul_(u.norm(dim=(-2, -1), keepdim=True) / pre.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-12))
    return pre.to(update.dtype)

def soap_update_stats_b(grad: Tensor, st):
    """batched twin of soap_update_stats; the eigenbasis refresh stays per matrix (member i on steps = -phase_i mod period)"""
    g = grad.float()
    first = st["soap_step"] == 0
    due = [i for i, ph in enumerate(st["soap_phase"]) if (st["soap_step"] + ph) % SOAP_FREQUENCY == 0]
    for side, dim in (("row", 0), ("col", 1)):
        gg = st[side + "_gg"]
        if gg is None:
            continue
        gg.lerp_(g @ g.mT if dim == 0 else g.mT @ g, 1 - SOAP_BETA2)
        if first:
            st["q_" + side] = torch.stack([soap_eigenbasis(gg[i]) for i in range(gg.size(0))])
        else:
            for i in due:                     # start the refresh; soap_adopt_b installs it in the next optimizer step
                q = st["q_" + side][i]
                order = torch.argsort(torch.diag(q.T @ gg[i] @ q), descending=True)
                m, holder, th, stop = gg[i] @ q[:, order], [], None, []
                wide = m.size(0) >= SOAP_CPU_WIDE
                if _SOAP_HAS_WIDE[0] and not _SOAP_SAID:
                    _SOAP_SAID.append(1)
                    print(f"SOAP: rank {rank}, {SOAP_CPU_CORES} CPU cores per GPU: eigenbasis QR on " + (f"{SOAP_CPU_THREADS} CPU threads" if SOAP_CPU_QR[0] else "the GPU"), flush=True)
                if SOAP_CPU_QR[0] and _SOAP_HAS_WIDE[0] and not (wide and _SOAP_TICK[1] == _SOAP_TICK[0]):
                    try:
                        th = threading.Thread(target=_soap_qr_cpu, args=(m, _soap_pinned(m) if m.is_cuda else None, holder, stop), daemon=True)
                        th.start()
                        _SOAP_LIVE[:] = [t for t in _SOAP_LIVE if t.is_alive()] + [th]
                        if wide:
                            _SOAP_TICK[1] = _SOAP_TICK[0]
                    except Exception as e:       # no page-locked memory / no thread: the synchronous GPU path still works
                        SOAP_CPU_QR[0], th = False, None
                        print(f"SOAP: CPU QR unavailable on rank {rank} ({type(e).__name__}): eigenbasis refresh on the GPU", flush=True)
                if th is None and SOAP_GPU_SIDE and m.is_cuda:
                    ev_m = torch.cuda.Event()
                    ev_m.record()
                    _SOAP_SIDE_TODO.append((m, ev_m, holder))
                st.setdefault("pending", []).append((side, dim, i, order, m, th, holder, stop))
    st["soap_step"] += 1
    if _SOAP_SIDE_TODO and not (rank == world_size - 1 and EARLY_UPDATE and LAST_SPLIT > 1):
        soap_side_launch()                    # ranks 0-6: the update runs after the meter's sync, the queue is short

@torch.compile
def muon_orthogonalize(update):
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, update.size(-2) / update.size(-1))**0.5
    return update

@torch.no_grad()
def spectral_norm_estimate(w: Tensor, state) -> Tensor:
    """One power-iteration step with a persistent left vector (Spectron Algorithm 3)."""
    W = w.float()
    if "u_power" not in state:
        state["u_power"] = F.normalize(torch.randn(W.size(0), device=W.device, generator=torch.Generator(W.device).manual_seed(7)), dim=0)
    v = F.normalize(W.T @ state["u_power"], dim=0)
    u = F.normalize(W @ v, dim=0)
    state["u_power"] = u
    return u @ W @ v

class Muon(torch.optim.Optimizer):
    """SOAP-Muon. For factor pairs (A, B) with W = A B (the rank-R_FFN MLP factors) the step is Spectron's spectral
    renormalization: each factor moves by lr / (sigma_A + sigma_B + 1) * orthogonalized update, which bounds ||dW||_2."""
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95, pairs=(), spectron_mult=1.0):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.partner = {}
        for a, b in pairs:
            self.partner[a], self.partner[b] = b, a
        self.spectron_mult = spectron_mult
        self.shape_groups = None

    @torch.no_grad()
    def step(self):
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = True     # the float32 matmuls of the SOAP rotation run on the tensor cores
        try:
            self._step()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def _step(self):
        assert not self.partner and len(self.param_groups) == 1
        group = self.param_groups[0]
        if self.shape_groups is None:            # same-shape matrices are processed as one batch
            by = {}
            for p in group["params"]:
                by.setdefault(tuple(p.shape), []).append(p)
            self.shape_groups = [(ps, {}) for ps in by.values()]
        lr, wd = group["lr"], group["weight_decay"]
        _SOAP_TICK[0] += 1
        for ps, st in self.shape_groups:
            grad = torch.stack([p.grad for p in ps])             # [B, m, n]
            if "momentum" not in st:
                st["momentum"] = torch.zeros_like(grad)
                soap_init_state_b(grad, st)
            soap_adopt_b(st)
            st["momentum"].lerp_(grad, 1 - group.get("mu_mem", group["mu"]))
            update = muon_orthogonalize(soap_precondition_b(grad.lerp(st["momentum"], group["mu"]), st))
            for i, p in enumerate(ps):
                u = update[i]
                cautious = (u * p) > 0                           # the step already shrinks these coordinates
                p.sub_(p * cautious.to(p.dtype), alpha=lr * wd)
                p.add_(u, alpha=-lr)
            soap_update_stats_b(grad, st)

def polar_retract(X: Tensor, steps: int = 7) -> Tensor:
    """Cubic polar Newton-Schulz X <- 0.5 X (3I - X^T X): projects X back onto St(d, r)."""
    Xf = X.float()
    # spectral norm via power iteration so the iteration starts inside its basin
    v = torch.ones(Xf.size(1), 1, device=Xf.device) / Xf.size(1) ** 0.5   # deterministic start
    for _ in range(5):
        v = Xf.T @ (Xf @ v)
        v = v / (v.norm() + 1e-12)
    sigma = (Xf @ v).norm()
    Xf = Xf / (sigma * 1.01 + 1e-7)
    eye = torch.eye(Xf.size(1), device=Xf.device)
    for _ in range(steps):
        Xf = 0.5 * Xf @ (3 * eye - Xf.T @ Xf)
    return Xf.to(X.dtype)

class SPEL(torch.optim.Optimizer):
    """Stiefel-manifold steepest descent (MCSD with spectral-norm LMO) for the boundary projectors.

    role="owner"  : the sending rank. Combines its own partial dL/dA with the mirror's partial
                    (arrived on the wire during this step, one step stale), takes a Riemannian
                    Muon step and retracts. Its A is shipped to the mirror in the next step.
    role="mirror" : the receiving rank. Never updates A itself; exports its partial dL/dA so
                    the next backward leg carries it to the owner."""

    def __init__(self, params, lr, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=0.0))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            A = group["params"][0]
            partial = None if A.grad is None else A.grad.detach().clone()
            A.grad = None
            if group["role"] == "mirror":
                if partial is not None:
                    SYNC["grad_outbox"] = partial.to(torch.bfloat16)
                    SYNC["g_ver"] += 1
                    SYNC["g_left"] = 2
                continue
            state = self.state[A]
            inbox = SYNC["grad_inbox"]
            SYNC["grad_inbox"] = None
            if "stash" in state and inbox is not None:
                g = state["stash"] + inbox.float()                # full gradient of the previous step
                buf = state.setdefault("momentum", torch.zeros_like(A))
                XtG = A.T @ g
                g_R = g - A @ (0.5 * (XtG + XtG.T))               # tangent projection at A
                buf.lerp_(g_R, 1 - group["momentum"])
                update = g_R.lerp_(buf, group["momentum"])          # nesterov, Muon convention
                update = zeropower_via_newtonschulz5(update).float()
                update *= max(1, A.size(-2) / A.size(-1)) ** 0.5
                A.sub_(group["lr"] * update)
                A.copy_(polar_retract(A))
                SYNC["a_ver"] += 1
                SYNC["a_left"] = 2
            state["stash"] = partial

def ortho_residual(A: Tensor) -> float:
    return float(torch.linalg.norm(A.float().T @ A.float() - torch.eye(A.size(1), device=A.device)))


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
import datetime
os.environ.setdefault("NCCL_MAX_P2P_NCHANNELS", "1")   # a waiting receive kernel spins on one block, not on several
os.environ.setdefault("NCCL_MIN_P2P_NCHANNELS", "1")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")   # direct GPU P2P transport deadlocks a rank that sits in two 2-rank edge groups
dist.init_process_group(backend="nccl", device_id=device, timeout=datetime.timedelta(minutes=15))   # slow shared filesystem: first-use compiles can take > 10 min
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
mbs = 512                   # sequences per microbatch
n_microbatches = 1
PAD_ROWS = n_microbatches * mbs - batch_size // 1024

def pad_rows(inputs, targets):
    """pad a 512-row batch to n_microbatches*mbs rows: <|endoftext|> inputs (isolated documents), ignored targets"""
    if PAD_ROWS == 0:
        return inputs, targets
    pi = torch.full((PAD_ROWS, inputs.size(1)), 50256, dtype=inputs.dtype, device=inputs.device)
    pt = torch.full((PAD_ROWS, targets.size(1)), -100, dtype=targets.dtype, device=targets.device)
    return torch.cat([inputs, pi]), torch.cat([targets, pt])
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
assert len(model.blocks) == sum(STAGE_LAYERS) and len(STAGE_LAYERS) == world_size, "LAYERS_PER_STAGE blocks per stage, one stage per rank"
print0(f"HPARAMS: {HP}", console=True)
print0(f"PROJ: R_PROJ={R_PROJ} R_ANCHOR={R_ANCHOR} FFN_HIDDEN={FFN_HIDDEN} | projector A {sum(p.numel() for p in model.bridge_A):,}"
       + f" | anchors {sum(p.numel() for p in model.anchor_E):,} | wire {2 * (R_PROJ + 1)} B/token/leg (+~{EXTRA * 2 * 4} B/step/boundary for the A sync)", console=True)
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
# (make_blk1.py: the last stage's MLP fc bias stays in the product -- bias_out False -- on an H100 the bias epilogue and a
#  bias gradient reduced from d h are faster than the bias in the relu^2 kernel)
del model
GPU_GB = torch.cuda.get_device_properties(device).total_memory / 2**30
MLP_CHUNK_ROWS[0] = 64 if GPU_GB < 70.0 and not stage_mod.is_last else 0   # 48 GB GPUs: the MLP in row chunks (make_memfix.py)
OFFLOAD[:] = [256 * 2**20, int((GPU_GB - 18.0) * 2**30)] if GPU_GB < 70.0 and not stage_mod.is_last else [0, 0]   # 48 GB GPUs: saved activations to the host when memory is high
stage_mod.block.nock = {7: (0, 1)}.get(rank, ()) if GPU_GB >= 70.0 else ()   # no checkpoint recompute where the memory allows it
print(f"NOCK rank {rank} loops {stage_mod.block.nock} (GPU {GPU_GB:.0f} GiB)", flush=True)
for _m in stage_mod.modules():        # rotary tables for the (fixed) microbatch shape, before the stage is compiled
    if isinstance(_m, Rotary):
        _m.set_tables(mbs // LAST_SPLIT if stage_mod.is_last else mbs, 1024)
stage_mod.compile(dynamic=False)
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
schedule = (Schedule1F1B if n_microbatches >= world_size else ScheduleGPipe)(stage, n_microbatches=n_microbatches,
                        loss_fn=lambda out, tgt: out,
                        scale_grads=False)



PIPE_ASYNC = True         # True: 1F1B runs straight through every optimizer step of a val window (no flush)

def next_val_step(t: int, train_steps: int) -> int:
    """First step >= t at which the (frozen) validation block runs; the pipeline must be drained before it."""
    while t < train_steps:
        freq = 10 if WAN_MODE == "on" else (125 if t / train_steps < 0.9 else 25)
        if t % freq == 0:
            return t
        t += 1
    return train_steps

class CrossStepPipe:
    """1F1B over the concatenated microbatches of consecutive optimizer steps, through the frozen SimPipelineStage.

    Within a window (the steps between two validations) the pipeline never drains: while the later stages finish
    step s, the earlier stages already run step s+1's forwards. Each stage applies its optimizer update for step s
    right after its own last backward of step s; microbatches of step s+1 that it had already forwarded keep the
    weights they were forwarded with (bf16 casts saved by autograd), so the update is applied under preserved
    version counters. With PIPE_ASYNC=False every window is one step, which is plain 1F1B with a flush per step."""

    def __init__(self, schedule, stage, n_mb: int, n_chunks: int):
        self.sched, self.stage, self.M, self.C = schedule, stage, n_mb, n_chunks
        self.gen = None

    def train_step(self, step: int, train_steps: int, inputs, targets, update):
        if self.gen is None:
            s_end = next_val_step(step + 1, train_steps) if PIPE_ASYNC else step + 1
            self.gen = self._window(step, s_end, update)
            assert next(self.gen) == step
        try:
            want = self.gen.send((inputs, targets))
            assert want == step + 1, (want, step)
        except StopIteration:
            self.gen = None

    def _split(self, inputs, targets):
        inputs, targets = pad_rows(inputs, targets)
        st = self.stage
        args = (inputs,) if st.is_first else ()
        kwargs = {"targets": targets} if st.is_last else {}
        if not st.is_first:
            kwargs["tokens_local"] = inputs
        return self.sched._split_inputs(args, kwargs)

    def _window(self, s0: int, s1: int, update):
        st, M, C = self.stage, self.M, self.C
        N = (s1 - s0) * M
        warm = min(N, st.num_stages - st.stage_index)
        data, losses = {}, {}

        def step_of(j):
            return s0 + j // M

        def need(j):                                        # ask the training loop for the next step's batch
            s = step_of(j)
            if s not in data:
                inputs, targets = yield s
                data[s] = self._split(inputs, targets)

        def forward(j):
            a, k = data[step_of(j)]
            out = STASH.fwd(st, j % C, a[j % M], k[j % M], save_forward_output=False)
            if st.is_last:
                losses[j] = out                             # GPTStage returns the microbatch loss (sum)
            if j % M == M - 1:
                data.pop(step_of(j) - 1, None)

        yield from need(0)
        st.has_backward = True
        st.clear_runtime_states()
        a0, k0 = data[s0]
        self.sched._initialize_stage(a0[0], k0[0], k0[0].get("targets") if st.is_last else None, None)
        if C > M and st.chunks != C:                        # extra chunk ids so in-flight microbatches never share buffers
            st._setup_forward_recv_info(C, True)
            st._setup_backward_recv_info(C)

        fwd_j = bwd_j = 0
        send_work, early, fwd_sends = [], [], []
        for _ in range(warm):                               # warmup: forwards only
            yield from need(fwd_j)
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(fwd_j % C), desc="fwd_recv"))
            forward(fwd_j)
            _wait_batch_p2p(send_work)
            fwd_sends = st.get_fwd_send_ops(fwd_j % C)
            if fwd_j != warm - 1:
                send_work, fwd_sends = _batch_p2p(fwd_sends, desc="fwd_send"), []
            fwd_j += 1
        while True:                                         # steady state: one backward, one forward
            _wait_batch_p2p(_batch_p2p(fwd_sends + st.get_bwd_recv_ops(bwd_j % C), desc="fwd_send_bwd_recv"))
            fwd_sends = []
            _wait_batch_p2p(early)
            early = []
            STASH.bwd(st, bwd_j % C, loss=losses.pop(bwd_j, None), last_backward=False)
            bwd_sends = st.get_bwd_send_ops(bwd_j % C)
            done = bwd_j % M == M - 1
            bwd_j += 1
            if done or fwd_j == N or step_of(fwd_j) not in data:
                early, bwd_sends = _batch_p2p(bwd_sends, desc="bwd_send"), []   # do not hold the upstream stage
            if done:
                update(step_of(bwd_j - 1))
            if fwd_j == N:
                break
            yield from need(fwd_j)
            _wait_batch_p2p(_batch_p2p(bwd_sends + st.get_fwd_recv_ops(fwd_j % C), desc="bwd_send_fwd_recv"))
            forward(fwd_j)
            fwd_sends = st.get_fwd_send_ops(fwd_j % C)
            fwd_j += 1
        send_work = early
        while bwd_j < N:                                    # cooldown: backwards only
            _wait_batch_p2p(_batch_p2p(st.get_bwd_recv_ops(bwd_j % C), desc="bwd_recv"))
            STASH.bwd(st, bwd_j % C, loss=losses.pop(bwd_j, None), last_backward=False)
            _wait_batch_p2p(send_work)
            send_work = _batch_p2p(st.get_bwd_send_ops(bwd_j % C), desc="bwd_send")
            if bwd_j % M == M - 1:
                update(step_of(bwd_j))
            bwd_j += 1
        _wait_batch_p2p(send_work)

OOO_EXTRA, OOO_AHEAD = 12, 20
OOO_DEBUG = False
# one 2-rank NCCL group per link and direction (every rank creates all of them, in the same order)
EDGE_FWD = [dist.new_group([a, a + 1]) for a in range(world_size - 1)]     # activations a -> a+1
EDGE_BWD = [dist.new_group([a, a + 1]) for a in range(world_size - 1)]     # gradients a+1 -> a
# eager NCCL init of every edge communicator in ONE global order (lazy init is a blocking 2-rank handshake; neighbours
# touching their links in different orders would deadlock)
for _g in EDGE_FWD + EDGE_BWD:
    if dist.get_rank(_g) >= 0:
        dist.all_reduce(torch.zeros(1, device=device), group=_g)
# ...and the separate lazily-created point-to-point communicators: one tiny send/recv per link and direction, in one
# global order (edge 0 fwd, edge 0 bwd, edge 1 fwd, ...)
_t = torch.zeros(1, device=device)
for _a in range(world_size - 1):
    for _g, _src, _dst in ((EDGE_FWD[_a], _a, _a + 1), (EDGE_BWD[_a], _a + 1, _a)):
        if rank == _src:
            dist.send(_t, dst=_dst, group=_g)
        elif rank == _dst:
            dist.recv(_t, src=_src, group=_g)
# ...and the default group's own lazily-created P2P communicators (used by validation and the A sync), same global order
for _a in range(world_size - 1):
    for _src, _dst in ((_a, _a + 1), (_a + 1, _a)):
        if rank == _src:
            dist.send(_t, dst=_dst)
        elif rank == _dst:
            dist.recv(_t, src=_src)
torch.cuda.synchronize()
dist.barrier()

def _on_group(ops, group):
    """the frozen stage's P2P ops (data + sent_at stamp), re-issued on a dedicated communicator"""
    return [dist.P2POp(op.op, op.tensor, peer=op.group_peer, group=group) for op in ops]

def _post(ops, group):
    return dist.batch_isend_irecv(_on_group(ops, group)) if ops else []

def _done(works):
    return all(w.is_completed() for w in works)

FRZ_CAP = [16, 14, 12, 10, 8, 6, 4, 2] if simulating else [16, 14, 12, 10, 8, 6, 3, 2]  # in-flight microbatches (= steps) per rank; loss runs: the depth the timed pipeline holds
#               # tapered in-flight caps (late stages wait less)
FRZ_CAP0 = [8, 7, 6, 5, 4, 3, 2, 1]   # warm-up caps of the first window
FRZ_PHI = list(range(world_size))                     # forwards a rank leaves undone when the pipeline freezes
FRZ_BETA = [FRZ_PHI[i] + FRZ_CAP[i] - 1 for i in range(world_size)]   # backwards it leaves undone

FRZ_FIRST = "fffffb"                                 # ranks 1..P-2: which held message a rank takes first after a restart
_METER_STATE = ("wire_bits", "arrives_at", "sent_at")   # the frozen meter's own state is never set aside or put back

def _aside(v):
    """one-level copy of a container of the stage (validation clears / refills them in place)"""
    if isinstance(v, dict):
        return dict(v)
    if isinstance(v, list):
        return list(v)
    if type(v).__name__ == "_StageMeta":
        return copy.copy(v)
    return v

class OverlapPipe(CrossStepPipe):
    """Out-of-order cross-step pipeline that is frozen, not drained, at a validation (see make_freeze.py)."""

    def __init__(self, schedule, stage, n_mb: int, n_chunks: int):
        super().__init__(schedule, stage, n_mb, n_chunks)
        self.f = self.b = 0                  # microbatches forwarded / backwarded by this rank since step 0
        self.data, self.losses = {}, {}
        self.pf = self.pb = None             # posted receive works for forward f / backward b
        self.sends = {}                      # chunk id -> outstanding send works (wait before reusing the chunk)
        self.held = []                       # outputs computed before a freeze, sent when the clock runs again
        self.saved = None                    # the stage's caches of the in-flight microbatches, across a validation
        self.fresh = True                    # the next train_step is the first one after a validation
        self.infra = None                    # the stage's training infrastructure, set aside across a validation
        self.live = False                    # the training infrastructure has been built
        self.first = None                    # timing runs: forward-first (True) / backward-first (False) for the first pick of a window
        self.last_f = False                  # the last operation of this rank was a forward
        self.s_end = 0
        self.nwin = 0

    def suspend(self):
        """before a validation: set the in-flight microbatches aside (validation reuses the stage's chunk ids)"""
        st = self.stage
        assert self.pf is None and self.pb is None, "a receive is posted across a validation"
        self.saved = (dict(st.fwd_cache), dict(st.bwd_cache))
        if self.live:                        # validation rebuilds the stage for eval: keep every piece of the training side
            self.infra = {k: _aside(v) for k, v in vars(st).items() if k not in _METER_STATE}
        self.fresh = True

    def train_step(self, step: int, train_steps: int, inputs, targets, update):
        st, M, C = self.stage, self.M, self.C
        r, P = st.stage_index, st.num_stages
        self.data[step] = self._split(inputs, targets)
        if self.fresh:                       # re-create the training infrastructure, then put the in-flight state back
            self.fresh = False
            self.nwin += 1
            self.first = (FRZ_FIRST[r - 1] == "f") if (simulating and 0 < r < P - 1) else None
            self.s_end = next_val_step(step + 1, train_steps)
            if self.infra is None:           # first window: build it (torch infers the shapes with a forward + backward)
                st.has_backward = True
                st.clear_runtime_states()
                a0, k0 = self.data[step]
                self.sched._initialize_stage(a0[0], k0[0], k0[0].get("targets") if st.is_last else None, None)
                if C > M and st.chunks != C: # extra chunk ids so in-flight microbatches never share buffers
                    st._setup_forward_recv_info(C, True)
                    st._setup_backward_recv_info(C)
                self.live = True
            else:                            # later windows: nothing changed shape, put back what suspend() set aside
                vars(st).update(self.infra)
                self.infra = None
                self.sched._stage_forward_initialized = self.sched._stage_backward_initialized = True
            if self.saved is not None:
                st.fwd_cache.clear(); st.fwd_cache.update(self.saved[0])
                st.bwd_cache.clear(); st.bwd_cache.update(self.saved[1])
                self.saved = None
            for kind, c in self.held:        # sent (and stamped) now that the clock runs
                if kind == "f":
                    self.sends.setdefault(c, []).extend(_post(st.get_fwd_send_ops(c), EDGE_FWD[r]))
                else:
                    self.sends.setdefault(("b", c), []).extend(_post(st.get_bwd_send_ops(c), EDGE_BWD[r - 1]))
            self.held = []
        s_end = self.s_end
        last_step = step == s_end - 1
        drain = s_end >= train_steps         # the last window drains completely
        Nw = s_end * M
        f_lim = Nw - (0 if drain else FRZ_PHI[r])
        CAPW = FRZ_CAP0 if self.nwin <= (2 if simulating else 1) else FRZ_CAP   # timing runs: two short windows of warm-up
        BETA = [FRZ_PHI[i] + CAPW[i] - 1 for i in range(P)]
        b_lim = Nw - (0 if drain else BETA[r])
        f_send = Nw - (0 if drain or st.is_last else FRZ_PHI[r + 1])       # forwards the next rank consumes before the freeze
        b_send = Nw - (0 if drain or st.is_first else BETA[r - 1])     # backwards the previous rank consumes
        cap = CAPW[r]
        data, losses, sends = self.data, self.losses, self.sends
        while True:
            f, b = self.f, self.b
            if f == f_lim and b == b_lim:                     # frozen (or drained): nothing left in this window
                break
            if f < f_lim and f // M not in data:              # the next forward needs the next step's batch
                assert not last_step
                break
            can_f = f < f_lim and (f - b < cap or b >= b_lim) and f // M <= b // M + OOO_AHEAD
            can_b = b < min(f, b_lim)
            if (can_f or (simulating and f < f_lim)) and not st.is_first and self.pf is None:    # timing runs: also while the cap blocks the forward
                self.pf = _post(st.get_fwd_recv_ops(f % C), EDGE_FWD[r - 1])
            if can_b and not st.is_last and self.pb is None:
                self.pb = _post(st.get_bwd_recv_ops(b % C), EDGE_BWD[r])
            rf = can_f and (st.is_first or _done(self.pf))
            rb = can_b and (st.is_last or _done(self.pb))
            pick = None
            if self.first is not None:       # first pick after a restart: both held messages were stamped at the restart
                if can_f and can_b:
                    if not (rf and rb):
                        continue             # both are on their way: wait for both, then take them in the fixed order
                    pick = self.first
                self.first = None
            if pick is not None:
                do_f = pick
            elif rf and rb:                  # both ready: take the one sent first (rank 0 / last rank: backward first)
                if st.is_first or st.is_last:
                    do_f = False
                elif not simulating:             # loss runs: forward first -> the in-flight depth sits at the cap, as in the timed pipeline
                    do_f = True
                else:
                    do_f = not self.last_f   # alternate
            elif rf or rb:
                if rb and can_f and not simulating and not st.is_first and not st.is_last:
                    continue                 # loss runs: a middle rank below its cap waits for its next forward, so every backward runs at the cap depth (the timed pipeline's)
                do_f = rf
            else:
                continue                     # spin until a receive completes
            self.last_f = do_f
            if do_f:
                for w in sends.pop(f % C, []):
                    w.wait()
                a, k = data[f // M]
                out = STASH.fwd(st, f % C, a[f % M], k[f % M], save_forward_output=False)
                if st.is_last:
                    losses[f] = out
                else:
                    if f < f_send:
                        sends.setdefault(f % C, []).extend(_post(st.get_fwd_send_ops(f % C), EDGE_FWD[r]))
                    else:
                        self.held.append(("f", f % C))
                self.f += 1
                self.pf = None
            else:
                for w in sends.pop(("b", b % C), []):
                    w.wait()
                if EARLY_UPDATE and st.is_last and LAST_SPLIT > 1 and b % M == M - 1 and b // M > 0:
                    _PART["early"] = (lambda s_=b // M: update(s_))
                STASH.bwd(st, b % C, loss=losses.pop(b, None), last_backward=False)
                _PART.pop("early", None)
                ran = _PART.pop("ran", False)
                if not st.is_first:
                    if b < b_send:
                        sends.setdefault(("b", b % C), []).extend(_post(st.get_bwd_send_ops(b % C), EDGE_BWD[r - 1]))
                    else:
                        self.held.append(("b", b % C))
                if b % M == M - 1:
                    if not ran:
                        update(b // M)
                    data.pop(b // M - 1, None)
                self.b += 1
                self.pb = None
        if last_step:                        # every message sent in this window is received (and billed) in it
            assert self.f == f_lim and self.b == b_lim, (self.f, self.b, f_lim, b_lim)
            for ws in sends.values():
                for w in ws:
                    w.wait()
            sends.clear()

_fam = BWD_CODER.fam.to(torch.float64)
_chk = torch.stack([(_fam * torch.arange(1, _fam.numel() + 1, dtype=torch.float64).view_as(_fam)).sum() % 1e9, _fam.square().sum()]).to(device)
_lo, _hi = _chk.clone(), _chk.clone()
dist.all_reduce(_lo, op=dist.ReduceOp.MIN); dist.all_reduce(_hi, op=dist.ReduceOp.MAX)
assert bool((_lo == _hi).all()), "the fixed backward code tables differ between ranks"
del _fam, _chk, _lo, _hi
# Load every kernel the codec uses (and JIT the rANS kernels) before any NCCL operation is pending: a first-time CUDA module
# load waits for the context's pending NCCL kernels and can deadlock two neighbouring ranks.
_w = torch.randn(64 * 1024, WIRE_COLS + 1, device=device).to(torch.bfloat16)
for _b in (False, True):
    _c = BWD_CODER if _b else FWD_CODER
    _sym, _sm, _q = bwd_symbols(_w, 1, 1.0, None) if _b else fwd_symbols(_w, 1.0, None)
    _u = _ubins(_w.size(0), 1, device) if _b else None
    _h = _c.histogram(_sym, _u) if _b else _c.histogram(_sym)
    float(_c.estimate(_sym, _h))
    _msg, _L = _c.encode(_sym, 40 * _w.size(0), _h, _u) if _b else _c.encode(_sym, 40 * _w.size(0), _h)
    _d = _c.decode(_msg, _w.size(0), _u) if _b else _c.decode(_msg, _w.size(0))
    assert bool((_d == _sym).all()), "wire codec round trip failed at start-up"
    _o = bwd_from_symbols(_d, (64, 1024, WIRE_COLS + 1), 1, _sm, _q) if _b else fwd_from_symbols(_d, (64, 1024, WIRE_COLS + 1), _sm, _q)
del _w, _c, _sym, _sm, _q, _h, _msg, _L, _d, _o, _u
torch.cuda.synchronize()
pipe = OverlapPipe(schedule, stage, n_microbatches, n_microbatches + world_size + OOO_EXTRA + 1)

num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = HP['train_steps']
    sched_steps = HP['sched_steps']    # horizon of the lr / EMA / momentum schedules (run stops earlier)

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name in ("A_out", "A_in"):     # same seed on both sides of a boundary -> identical init
            boundary = rank if name == "A_out" else rank - 1
            w.copy_(orthonormal_columns(MODEL_DIM, R_PROJ, seed=1000 + boundary))
        elif name in ("alpha_r", "beta", "alpha_m"):
            w.fill_(1.0)
        elif name.endswith(("hc_dwa_mid", "hc_dwa_out")):
            w.zero_()
            w[-1] = 1.0
        elif name == "ngram":
            w.zero_()
        elif name == "ngram_g_bias":
            w.fill_(0.05)
        elif name == "anchor":            # stage 0: embedding-style init (norm1 follows); others: anchor output std 0.02
            w.normal_(std=1.0 if stage_mod.is_first else 0.02 * (MODEL_DIM / R_ANCHOR) ** 0.5)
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

    # Spectron spectral init of the MLP factors: draw the dense matrix with the baseline init, take its rank-R_FFN
    # truncated SVD U S V^T, and split sqrt(S) into both factors (A = U sqrt(S), B = sqrt(S) V^T). The output factor of
    # proj is then zeroed so the block starts as identity, matching the baseline's zero-init proj.
    with torch.no_grad():
        for outer, inner, zero_outer in []:   # dense MLP: no factor pairs to spectrally initialize
            fan_in = inner.weight.size(1)
            dense = torch.randn(outer.weight.size(0), fan_in, device=outer.weight.device) * (0.33**0.5 / fan_in**0.5)
            U, S, Vh = torch.linalg.svd(dense, full_matrices=False)
            root = S[:R_FFN].sqrt()
            outer.weight.copy_(U[:, :R_FFN] * root)
            inner.weight.copy_(root[:, None] * Vh[:R_FFN])
            if zero_outer:
                outer.weight.zero_()

    # create the optimizer(s): stage-conditional groups
    adamw_groups = []
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight, stage_mod.cp_gproj.weight], lr=HP['head_lr']))
    is_hc = lambda n: n in ("alpha_r", "beta", "alpha_m") or n.rsplit(".", 1)[-1].startswith("hc_")
    hc_params = [p for n, p in stage_mod.named_parameters() if is_hc(n)]
    adamw_groups.append(dict(params=[p for n, p in stage_mod.named_parameters()
                                     if p.ndim < 2 and not is_hc(n)], lr=HP['scalar_lr']))
    adamw_groups.append(dict(params=hc_params, lr=HP['hc_lr']))
    adamw_groups.append(dict(params=[stage_mod.anchor], lr=HP['embed_lr'] if stage_mod.is_first else HP['anchor_lr']))
    adamw_groups.append(dict(params=[stage_mod.ngram], lr=HP['anchor_lr']))
    for g in adamw_groups:
        g["lr"] = g["lr"] * HP['adam_mult']
    optimizer1 = AdamW(adamw_groups, betas=(HP['adam_b1'], HP['adam_b2']), eps=HP['adam_eps'], weight_decay=HP['adam_wd'], fused=True)
    optimizer2 = Muon([p for p in stage_mod.block.parameters() if p.ndim >= 2]
                      + ([stage_mod.cp_q.weight, stage_mod.cp_kproj.weight] if stage_mod.is_last else []),
                      lr=HP['muon_lr'], weight_decay=HP['muon_wd'], mu=HP['muon_mu'],
                      pairs=[], spectron_mult=HP['spectron_mult'])
    spel_groups = []
    if not stage_mod.is_last:
        spel_groups.append(dict(params=[stage_mod.A_out], role="owner"))
    if not stage_mod.is_first:
        spel_groups.append(dict(params=[stage_mod.A_in], role="mirror"))
    optimizer3 = SPEL(spel_groups, lr=HP['spel_scale'] * HP['muon_lr'])
    optimizers = [optimizer1, optimizer2, optimizer3]
    SYNC.update(grad_outbox=None, grad_inbox=None, a_ver=0, a_left=0, a_seen=0, g_ver=0, g_left=0, g_seen=0)
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    params = list(stage_mod.parameters())
    STASH.params = params

    EMA_BETA, EMA_FROM = 1 - 1 / 150, int(0.69 * sched_steps)
    ema_params = [p for n, p in stage_mod.named_parameters() if n not in ("A_out", "A_in")]
    EMA = {}
    DELAY = dict(tau=0.0, n=0, SP=0.0, SPB=0.0, LRS=-1, LRP=0.5, MU=0.0, LAG=1, MUS=0, AB=0, MT=2, MTCAP=1.0, G3=8.0, KAPPA=0.85,
                 gamma=0.9 + 0.09 * (world_size - rank) / world_size)
    PRED_V, PRED_RAW = {}, {}        # EMA of the per-step update; true weights while the predicted ones are loaded

    def pred_restore():
        if not PRED_RAW:
            return
        with contextlib.ExitStack() as keep, torch.no_grad():
            for p in PRED_RAW:
                keep.enter_context(_unsafe_preserve_version_counter(p))
            torch._foreach_copy_(list(PRED_RAW.keys()), list(PRED_RAW.values()))   # make_r7.py: one multi-tensor copy
        PRED_RAW.clear()

    def pred_apply():
        if not PRED_V or not (DELAY["LAG"] or (DELAY["SP"] and DELAY["tau"] > 0)):
            return
        alpha = DELAY["gamma"] if DELAY["LAG"] else DELAY["SP"] * DELAY["tau"]
        with contextlib.ExitStack() as keep, torch.no_grad():
            for p in ema_params:
                keep.enter_context(_unsafe_preserve_version_counter(p))
            raw = [torch.empty_like(p) for p in ema_params]
            torch._foreach_copy_(raw, ema_params)                 # make_r7.py: multi-tensor ops (same element operations)
            PRED_RAW.update(zip(ema_params, raw))
            torch._foreach_add_(ema_params, [PRED_V[p].to(p.dtype) for p in ema_params], alpha=alpha)

    def ema_update(s: int):
        if s < EMA_FROM:
            return
        with torch.no_grad():
            if not EMA:
                for p in ema_params:
                    EMA[p] = p.detach().clone()
            else:
                for p in ema_params:
                    EMA[p].lerp_(p.detach(), 1 - EMA_BETA)

    def ema_swap(into: bool):
        """into=True: weights <- 0.4 w + 0.6 EMA for validation (raw weights kept aside); False: restore."""
        if not EMA:
            return
        with contextlib.ExitStack() as keep, torch.no_grad():
            for p in ema_params:
                keep.enter_context(_unsafe_preserve_version_counter(p))   # microbatches are in flight during validation
                if into:
                    EMA[("raw", p)] = p.detach().clone()
                    p.copy_(0.4 * p + 0.6 * EMA[p])
                else:
                    p.copy_(EMA.pop(("raw", p)))

    def update(s: int):
        """This stage's optimizer step for step s, right after its last backward of step s."""
        if s == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        tau = STASH.take_tau()                 # mean step gap of the gradients entering this update
        DELAY["tau"] = tau if DELAY["n"] == 0 else 0.9 * DELAY["tau"] + 0.1 * tau
        DELAY["n"] += 1
        set_hparams(s)
        STASH.bump()                           # in-flight microbatches keep a snapshot of the weights they were forwarded on
        STASH.opt_ver += 1
        pred_restore()                         # the optimizer steps the true weights
        with contextlib.ExitStack() as keep:
            for p in params:
                keep.enter_context(_unsafe_preserve_version_counter(p))
            before = None
            if DELAY["SP"] or DELAY["LAG"]:                  # make_r7.py: one multi-tensor copy
                before = [torch.empty_like(p) for p in ema_params]
                torch._foreach_copy_(before, [p.detach() for p in ema_params])
            for opt in optimizers:
                opt.step()
            ema_update(s)
            if before is not None:
                with torch.no_grad():
                    if all(p.dtype == torch.float32 for p in ema_params):   # make_r7.py: multi-tensor a - b and lerp
                        ds = torch._foreach_sub([p.detach() for p in ema_params], before)
                        if PRED_V:
                            torch._foreach_lerp_([PRED_V[p] for p in ema_params], ds, 1 - DELAY["SPB"])
                        else:
                            PRED_V.update(zip(ema_params, ds))
                    else:
                        for p, w0 in zip(ema_params, before):
                            d = p.detach().float() - w0.float()
                            if p in PRED_V:
                                PRED_V[p].lerp_(d, 1 - DELAY["SPB"])
                            else:
                                PRED_V[p] = d
        pred_apply()                           # next forwards run at w + tau * V
        stage_mod.zero_grad(set_to_none=True)

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=HP['cooldown_frac']):
        progress = step / sched_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            t = 1 - (1 - progress) / cooldown_frac           # 0 -> 1 across the cooldown window
            if HP['schedule'] == "cosine":
                eta = 0.5 * (1 + math.cos(math.pi * t))
            elif HP['schedule'] == "power":
                eta = (1 - t) ** HP['cool_pow']
            elif HP['schedule'] == "sqrt":
                eta = 1 - math.sqrt(t)
            else:
                eta = 1 - t                                   # linear (baseline)
        eta = HP['lr_floor'] + (1 - HP['lr_floor']) * eta
        if HP['warmup'] > 0:
            eta *= min(1.0, (step + 1) / HP['warmup'])
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
        if DELAY["LRS"] and DELAY["tau"] > 1:    # PipeMare T1: step size / tau^p, p annealed 1 -> 0
            pk = 1.0 if DELAY["LRS"] < 0 else max(0.0, 1 - step / DELAY["LRS"])
            sc = DELAY["tau"] ** (-DELAY["LRP"] * pk)
            for opt in optimizers:
                for group in opt.param_groups:
                    group["lr"] *= sc
        if DELAY["MU"] or DELAY["MUS"]:
            for group in optimizer2.param_groups:
                group["mu"] = DELAY["gamma"] if DELAY["MUS"] else DELAY["MU"]
        if DELAY["AB"]:
            for group in optimizer1.param_groups:
                group["betas"] = (DELAY["gamma"], group["betas"][1])
        if DELAY["MT"]:                          # ADana: log-time momentum memory (+ time-growing momentum weight)
            for group in optimizer2.param_groups:
                if step > sched_steps - 200:     # cool-down: memory = blend weight again
                    group.pop("mu_mem", None)
                    continue
                cap = min(DELAY["MTCAP"], DELAY["gamma"]) if DELAY["MT"] == 3 else DELAY["MTCAP"]
                group["mu_mem"] = min(1 - 8 / (8 + step), cap)
                if DELAY["MT"] == 2:
                    a = DELAY["G3"] * ((step + 1) ** (1 - DELAY["KAPPA"]) + 1)
                    group["mu"] = a / (1 + a)
        if step > sched_steps - 200:          # momentum cool-down over the final steps
            for group in optimizer2.param_groups:
                group["mu"] = HP['muon_mu'] - (HP['muon_mu'] - 0.85) * (step - (sched_steps - 200)) / 200
        if HP['muon_mu_warmup'] > 0:
            for group in optimizer2.param_groups:
                group["mu"] = 0.85 + (HP['muon_mu'] - 0.85) * min(step / HP['muon_mu_warmup'], 1.0)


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
            pipe.suspend()                     # the pipeline is frozen, not drained: keep the in-flight microbatches
            budget_report(step)
            rate_report(step)
            print(f"DELAY step:{step} rank {rank} tau {DELAY['tau']:.2f} muon lr {optimizer2.param_groups[0]['lr']:.5f}", flush=True)
            if stage_mod.is_last:              # log only: the pointer's scalars and this rank's peak memory
                print(f"CPLM step:{step} query gain {stage_mod.cp_q_gains.item():.3f} code gain {stage_mod.cp_e_gains.item():.3f}"
                      f" head-code weight {stage_mod.cp_head_bias.item():.3f}"
                      f" |sink key| {stage_mod.cp_sink_bias.norm().item():.3f} |Wq| {stage_mod.cp_q.weight.norm().item():.3f}"
                      f" |Wk| {stage_mod.cp_kproj.weight.norm().item():.3f} | peak mem r{rank} {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
                print(f"CPLM step:{step} match bonuses (1..4-gram) " + " ".join(f"{CP_BONUS_SCALE * v:.3f}" for v in stage_mod.cp_match_bias.tolist()), flush=True)
            print0(f"STASH step:{step} version {STASH.ver} stale backwards {STASH.swaps} in-flight versions {len(STASH.users)} peak mem r{rank} {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", console=True)
            pred_restore()                     # validation on the true weights
            ema_swap(True)
            if not stage_mod.is_last:   # log only: A stays on the manifold
                print0(f"step:{step} boundary_{rank} ortho_residual:{ortho_residual(stage_mod.A_out):.2e}")
            with torch.no_grad():
                assert val_tokens % batch_size == 0
                for i in range(val_tokens // batch_size):
                    sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                    vin, vtg = pad_rows(val_inputs[sl], val_targets[sl])
                    if stage_mod.is_first:
                        schedule.eval(vin)
                    elif stage_mod.is_last:
                        losses = []  # filled with the per-microbatch losses
                        schedule.eval(target=vtg, losses=losses,
                                      targets=vtg, tokens_local=vin, return_outputs=False)
                        val_loss += sum(l.float() for l in losses)
                    else:
                        schedule.eval(tokens_local=vin)
                if CP_BAND_TEST and step == train_steps:      # log only: the same weights scored with other pointer bands
                    _keep = stage_mod.cp_stat.clone() if stage_mod.is_last else None
                    for _band in CP_BAND_TEST:
                        CP_EVAL_BAND[0] = _band
                        _vl = torch.zeros((), device=device)
                        for i in range(val_tokens // batch_size):
                            sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                            vin, vtg = pad_rows(val_inputs[sl], val_targets[sl])
                            if stage_mod.is_first:
                                schedule.eval(vin)
                            elif stage_mod.is_last:
                                losses = []
                                schedule.eval(target=vtg, losses=losses,
                                              targets=vtg, tokens_local=vin, return_outputs=False)
                                _vl += sum(l.float() for l in losses)
                            else:
                                schedule.eval(tokens_local=vin)
                        if stage_mod.is_last:
                            print(f"CPLM band test step:{step} pointer band {_band}: val_loss {(_vl / val_tokens).item():.5f}", flush=True)
                    CP_EVAL_BAND[0] = 16384
                    if stage_mod.is_last:
                        stage_mod.cp_stat.copy_(_keep)
            ema_swap(False)
            pred_apply()
            if stage_mod.is_last:              # log only: the pointer over this validation
                _s = stage_mod.cp_stat.tolist(); _n = max(_s[3], 1.0); stage_mod.cp_stat.zero_()
                print(f"CPLM step:{step} validation: mean copy gate {_s[0] / _n:.4f} copy share of p(target) {_s[1] / _n:.4f}"
                      f" mean sink {_s[2] / _n:.4f} targets with a source {_s[4] / _n:.4f}", flush=True)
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
        pipe.train_step(step, train_steps, inputs, targets, update)   # updates run inside, per stage, as each step completes
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
