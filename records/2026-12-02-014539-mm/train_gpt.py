"""
train_gpt.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
This version replaces data parallelism with real pipeline parallelism — one stage per rank
via torch.distributed.pipelining plus simulated slow links via receiver-side delays.

Our entry: a ResBM link (64 numbers per token, 4 bits each way) with a fixed ID card and a learned anchor
rebuilt from the local token ids on every receiver, and n-gram hints built only from batches already trained on.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
import collections
import contextlib
from torch.distributed.pipelining.schedules import _batch_p2p, _wait_batch_p2p, PipelineScheduleSingle
from torch.utils.checkpoint import checkpoint

########################################
#        Our design: the settings      #
########################################
# Defaults are the submitted design. Every GPU reads the same batch from the frozen loader, so every GPU
# has the token ids locally: the ID card, the anchors and the n-gram hints cost 0 link bytes.
# MLP_ACT=swiglu: SwiGLU MLP (silu(a) * b) instead of ReLU^2, same parameter count: 3 matrices of hidden
# MLP_SWIGLU_HIDDEN (default 1655, so 3 x 1655 = 4965 ~ 2 x 2482). REZERO=1: ReZero, x + a * f(x) per branch with
# a learned scalar a starting at 0 (AdamW lr 0.015); the branch output layers then start random, not at zero.
MLP_ACT = os.environ.get("MLP_ACT", "relu2")
MLP_SWIGLU_HIDDEN = int(os.environ.get("MLP_SWIGLU_HIDDEN", "1655"))
REZERO = os.environ.get("REZERO", "0") == "1"
assert MLP_ACT in ("relu2", "swiglu"), "MLP_ACT must be relu2 or swiglu"
MLP_HIDDEN = int(os.environ.get("MLP_HIDDEN", "2482"))   # pays for the link + anchors under the parameter cap
RESBM = int(os.environ.get("RESBM", "32"))               # numbers per token on each link
RESBM_HID = int(os.environ.get("RESBM_HID", "256"))
# RESBM_WIDTHS="8,8,16,8,8,8,8": a different width for each of the 7 links (link i = GPU i -> GPU i+1).
# Empty = every link uses RESBM. Each width must be a multiple of 8 (the bit packer works in groups of 8 numbers).
RESBM_WIDTHS = [int(v) for v in os.environ.get("RESBM_WIDTHS", "").split(",") if v.strip()]
assert all(w % 8 == 0 and w > 0 for w in RESBM_WIDTHS), "RESBM_WIDTHS: each width must be a positive multiple of 8"

def link_width(i):   # numbers per token on link i (GPU i -> GPU i+1)
    return RESBM_WIDTHS[i] if RESBM_WIDTHS else RESBM

def frozen_squeeze_basis(dim, base_width, widths):
    """Preserve the control's columns and extend the same frame for wider links."""
    max_width = max([base_width, *widths])
    if not 1 <= base_width <= max_width <= dim:
        raise ValueError("MAPL widths must be between 1 and the model dimension")
    generator = torch.Generator().manual_seed(9000)
    base = torch.linalg.qr(torch.randn(dim, base_width, generator=generator))[0].contiguous()
    if max_width == base_width:
        return base
    # QR on a matrix of a different shape would also change the original columns.
    extra = torch.randn(dim, max_width - base_width, generator=generator, dtype=torch.float64)
    q = base.double()
    extra = extra - q @ (q.T @ extra)
    extension = torch.linalg.qr(extra)[0].to(base.dtype)
    return torch.cat((base, extension), dim=1)

RESBM_TOKCAP = float(os.environ.get("RESBM_TOKCAP", "20"))
RESBM_LANCHOR = int(os.environ.get("RESBM_LANCHOR", "64"))
FWD_BITS = int(os.environ.get("FWD_BITS", "4"))
BWD_BITS = int(os.environ.get("BWD_BITS", "4"))
HINTS = os.environ.get("HINTS", "1") == "1"
# HEAD_ANCHOR=1: before its layer, GPU 7 adds gain * (its own head's row for the current token), scaled to typical
# size 1, and takes it off again before the head. 0 bytes, 1 parameter. Twin: 4.804 -> 4.614 at step 125.
HEAD_ANCHOR = os.environ.get("HEAD_ANCHOR", "1") == "1"
# BLOCK_LOOP=2: every GPU runs its own layer twice in a row (same weights): more work between two squeezes,
# 0 bytes, 0 parameters. The GPUs wait on the link most of each step, so the extra compute is mostly hidden.
# Twin: 3.863 -> 3.804 at step 750.
BLOCK_LOOP = int(os.environ.get("BLOCK_LOOP", "2"))
# LOOPS: per-GPU loop count, comma list of 8 numbers, e.g. "2,2,2,2,2,2,3,3" (last two layers 3x).
# Empty = BLOCK_LOOP on every GPU. 0 bytes, 0 parameters.
LOOPS = [int(v) for v in os.environ.get("LOOPS", "").split(",") if v.strip()]
# LINK_SUB: a receiving GPU takes the identity it added on arrival (ID card + anchor) off again before it squeezes
# for the next GPU, so the 32 sent numbers carry only context. 2 = GPU 0 also takes off its input embedding.
# 0 bytes, 0 parameters (the same idea as HEAD_ANCHOR, applied to every link).
LINK_SUB = int(os.environ.get("LINK_SUB", "0"))
# MAPL=1: MAPL-style link instead of the ResBM encoder/decoder. One frozen random orthonormal squeeze U (1024 x 32,
# seed 9000) SHARED by all links (so context that arrives passes on to the next link for free). Each GPU s has a
# learned anchor table A_s (50304 x 64, zero at init) times a fixed orthonormal 64 x 1024 basis, plus the fixed ID
# card (GPUs 1-7). Sender: z = (x - anchor_s(token)) (U + D_s); receiver: x = z U^T + anchor_s+1(token).
# GPU 0 subtracts only its own (learned) anchor, never a card it did not add. 0 extra bytes, no syncing.
# MAPL_SEND_LEARN=1: D_s (1024 x 32, zero at init, AdamW lr MAPL_SEND_LR) lets each SENDER learn what to send.
MAPL = os.environ.get("MAPL", "1") == "1"   # frozen MAPL link is the default (best so far)
MAPL_RANK = int(os.environ.get("MAPL_RANK", "64"))
MAPL_A_LR = float(os.environ.get("MAPL_A_LR", "0.3"))
MAPL_SEND_LEARN = os.environ.get("MAPL_SEND_LEARN", "0") == "1"
MAPL_SEND_LR = float(os.environ.get("MAPL_SEND_LR", "0.001"))
# MAPL_SEND_LINKS: with MAPL_SEND_LEARN=1, only these sender GPUs learn D (e.g. "6" = only the 6->7 link). Empty = all.
MAPL_SEND_LINKS = [int(v) for v in os.environ.get("MAPL_SEND_LINKS", "").split(",") if v.strip()]
# MAPL_RECV_LEARN=1: the RECEIVER learns how to unpack: x = z (U + E_s)^T + anchor, E_s (1024 x 32, zero at init,
# AdamW lr MAPL_RECV_LR) lives only on the receiving GPU, so nothing is synced. The sender keeps the fixed U.
MAPL_RECV_LEARN = os.environ.get("MAPL_RECV_LEARN", "0") == "1"
MAPL_RECV_LR = float(os.environ.get("MAPL_RECV_LR", "0.001"))
STOP_AT = int(os.environ.get("STOP_AT", "0"))            # test runs: stop after the validation at this step
STOP_ON_TARGET = os.environ.get("STOP_ON_TARGET", "0") == "1"
SEC_PER_STEP = float(os.environ.get("SEC_PER_STEP", "1.9"))   # for the SCORE lines (use the timing run's value)
HINT_NS = [int(v) for v in os.environ.get("HINT_NS", "4,6,10,20").split(",")]
HINT_SLOTS_LOG2 = int(os.environ.get("HINT_SLOTS_LOG2", "29"))   # 2^29 slots x 8 B = 4 GB per n on GPU 0 and GPU 7
HINT_LR = float(os.environ.get("HINT_LR", "0.05"))
_HINT_NB = 6                                                      # vote-count buckets: 1, 2, 3-4, 5-8, 9-32, 33+
# HINT_GROUPED=1: the table update counts every occurrence in a batch (one majority vote per slot per batch,
# merged with the stored entry, each slot written once) instead of letting duplicate writes overwrite each other,
# which gave a frequent n-gram at most one vote per batch. Votes then grow much faster, so the trust buckets use
# log-spaced edges 1, 2-4, 5-16, 17-128, 129-1024, 1025+ (still 6 buckets, same parameters). 0 = as before.
HINT_GROUPED = os.environ.get("HINT_GROUPED", "0") == "1"
OVERLAP = os.environ.get("OVERLAP", "1") == "1"
# OVERLAP_CAP: most microbatches a stage keeps in flight (0 = num_stages - 1 - stage). Bigger microbatches
# (MBS=128: 4 per step) mean half as many messages, and every message pays the 50 ms link latency.
OVERLAP_CAP = int(os.environ.get("OVERLAP_CAP", "0"))
WINDOW_MULT = float(os.environ.get("WINDOW_MULT", "1.0"))  # stage s keeps round(m*(S-1-s)) in flight
# NOFLUSH=1 (with OVERLAP): never drain the pipe before a validation, only at the very end. The microbatches in flight
# stay in flight across the validation pass (the clock is stopped there by the frozen code); validation runs its
# forwards on chunk ids of its own (SLOTS .. SLOTS+M-1, so no in-flight state is touched) with every GPU's weights as
# they are at that moment, i.e. the weights its next training forward would use (GPU 0 lags up to 2 updates, GPU 7
# none). No training work and no validation data enter training. 0 = drain before every validation (as before).
NOFLUSH = os.environ.get("NOFLUSH", "0") == "1"
# HEAD_CHUNKS: GPU 7 computes the head + loss in this many slices (recomputed in backward), so a 128-sequence
# microbatch needs no more head memory than a 64-sequence one. Same loss, exactly.
HEAD_CHUNKS = int(os.environ.get("HEAD_CHUNKS", "1"))
# BLOCK_CKPT=k: GPUs 0..k-1 recompute their layer in the backward instead of keeping its activations
# (torch.utils.checkpoint). With MBS=128 the first GPUs hold up to 7 x 128 sequences in flight, which does not fit
# in 80 GB otherwise. Same maths, more compute (the GPUs mostly wait for the link anyway).
BLOCK_CKPT = int(os.environ.get("BLOCK_CKPT", "0"))
# MAPL_SUB_EMB: what GPU 0 takes off before it squeezes for GPU 1 (0 bytes, 0 parameters). Like the paper's first
# link, so the 32 numbers carry context rather than the token itself (GPU 1 has its own card + anchor).
#   0 = only its learned anchor (as before)
#   1 = + the normalised token embedding computed BEFORE the hint is added (hint information still travels) [default]
#   2 = + the whole normalised input, hint included
MAPL_SUB_EMB = int(os.environ.get("MAPL_SUB_EMB", "1"))
WEIGHT_AVG = float(os.environ.get("WEIGHT_AVG", "0"))
WEIGHT_AVG_BLEND = float(os.environ.get("WEIGHT_AVG_BLEND", "0.65"))
# DOC_MASK=1: document-segmented attention (off by default). doc id = cumulative count of end-of-text tokens (50256)
# along each sequence, modded-nanogpt convention, so the EOS token opens the document that FOLLOWS it (the data
# puts one EOS in front of every document: it acts as that document's BOS). A query sees a key only if both have the
# same doc id (plus causal). Every GPU builds the mask from its own token ids (0 link bytes), once per microbatch,
# and its layer loop reuses it. CUDA: FlexAttention with a BlockMask built from tensor ops inside the compiled
# forward; CPU (or no FlexAttention): an explicit boolean mask with scaled_dot_product_attention.
# DOC_WINDOW=n (needs DOC_MASK=1): also a sliding window, a query sees only the n most recent keys (itself included).
DOC_MASK = os.environ.get("DOC_MASK", "0") == "1"
DOC_WINDOW = int(os.environ.get("DOC_WINDOW", "0"))
assert DOC_WINDOW == 0 or DOC_MASK, "DOC_WINDOW needs DOC_MASK=1"
# PREV_ROW=1 (needs DOC_MASK=1): every row also attends to the PREVIOUS row of its microbatch where that row holds the
# same document (the frozen loader cuts one contiguous token stream into consecutive rows, so row b-1 is exactly the
# 1024 tokens before row b). Keys = [row b-1, row b] (2T), rotary positions -T..-1 for the previous row, so the
# distance is the true distance in the stream. 0 link bytes, 0 params. The first row of a microbatch has no previous row.
PREV_ROW = os.environ.get("PREV_ROW", "0") == "1"
# PROFILE=1: torch.profiler on ONE GPU (PROF_RANK, default 7) for PROF_STEPS training steps starting at step PROF_FROM
# (defaults 22 and 4: between the step-20 and step-30 validations of a timing run). Writes prof_gpu<r>_summary.txt
# (GPU busy time, vocab-projection matmuls and how often they run, copy cache, top kernels, schedule labels),
# prof_gpu<r>_ops.txt and prof_gpu<r>_trace.json. Profiling slows that window, so the run's own T is not a real
# timing. With PROFILE=0 (default) nothing changes: the labels below are empty contexts.
# FUSED_HEAD=1 (GPU 7, training only): the head's chunked loss computes each chunk's gradients right in the forward
# (logits -> loss -> d logits -> d input / d head weight / d bias / d hint bonus) and frees the logits, instead of
# checkpointing the chunk and running the 50304-wide projection and softmax a second time in backward. Same loss and
# gradients (up to rounding); validation keeps the plain path. Default 0 = the old path, unchanged.
FUSED_HEAD = os.environ.get("FUSED_HEAD", "0") == "1"
# HEAD_RANK=r (0 = off): GPU 7's vocabulary head goes through an r-wide bottleneck, 1024 -> r -> 50304: a new map
# head_in (r x 1024, random init, AdamW lr HEAD_IN_LR) and proj becomes 50304 x r (zero init, as before). Every token
# is still scored; the copy cache keeps the 1024-wide state. HEAD_ANCHOR and GPU 7's hint vector use the head's
# effective rows B_t A, built only for the tokens they need (summed in r-space first, then one map up to 1024).
# 0 link bytes; fewer parameters than the full head.
HEAD_RANK = int(os.environ.get("HEAD_RANK", "0"))
HEAD_IN_LR = float(os.environ.get("HEAD_IN_LR", "0.004"))
# FUSED_CHECK=k (GPU 7, once, at the end of training step k): one identical batch (32 rows of that step, a fixed
# random input to GPU 7's layers) through GPU 7's layer loop + head, the checkpointed head vs the fused head.
# Prints a FUSEDCHECK line: the loss, the gradient at the input of GPU 7's layers (it then goes through the unchanged
# wire decode to GPU 6) and the worst parameter gradient. Training itself is not changed.
FUSED_CHECK = int(os.environ.get("FUSED_CHECK", "0"))
PROFILE = os.environ.get("PROFILE", "0") == "1"
PROF_RANK = int(os.environ.get("PROF_RANK", "7"))
PROF_FROM = int(os.environ.get("PROF_FROM", "22"))
PROF_STEPS = int(os.environ.get("PROF_STEPS", "4"))


def _rf(name):   # profiler label (eager code only; inside torch.compile dynamo ignores record_function anyway)
    return torch.profiler.record_function(name) if PROFILE else contextlib.nullcontext()
assert not PREV_ROW or DOC_MASK, "PREV_ROW needs DOC_MASK=1"
# VALUE_EMB=1: per-stage value embeddings (modded-nanogpt style), 0 link bytes. Every attention pass adds
# (anchor[token] @ W_ve) to its values, where anchor = this GPU's existing MAPL anchor table (vocab x MAPL_RANK, already
# learned) and W_ve is a new MAPL_RANK x 1024 map, zero at init (no effect at step 0). Only 8 x MAPL_RANK x 1024 new
# params (524,288 at rank 64), which fits under the baseline parameter count. AdamW lr VE_LR.
VALUE_EMB = os.environ.get("VALUE_EMB", "0") == "1"
VE_LR = float(os.environ.get("VE_LR", "0.01"))
assert not VALUE_EMB or os.environ.get("MAPL", "1") == "1", "VALUE_EMB reuses the MAPL anchor tables: keep MAPL=1"
# COPY=1: sliding copy on GPU 7 (continuous cache / pointer, Grave et al. 2017), off by default. For position t the
# cache is every earlier position i < t of the same row (same document if COPY_DOC=1, at most COPY_WINDOW back) whose
# NEXT token tokens[i+1] = targets[i] is already known; i is weighted by softmax_i(theta * cos(q_t, k_i)) with
# q = h Wq, k = h Wk (h = the head's normalised input, Wq/Wk: model_dim x COPY_DIM). The cache distribution
# c_t(w) = sum of the weights of the i with targets[i] == w is mixed in PROBABILITY space with the model (hints
# included): p = (1 - lam) p_model + lam c_t, lam = sigmoid(h.g + b + m * max_i cos(q_t, k_i)), b starts at
# COPY_GATE_INIT (lam ~ 0.007), lam = 0 where the cache is empty. Loss -log p(target) needs no extra vocab-sized
# tensor: p_model(target) is the gather we already do, c_t(target) a masked sum over the [T, T] weights.
# 0 bytes, 2 x model_dim x COPY_DIM + model_dim + 3 params, all on GPU 7 (AdamW).
COPY = os.environ.get("COPY", "0") == "1"
COPY_DIM = int(os.environ.get("COPY_DIM", "64"))
COPY_WINDOW = int(os.environ.get("COPY_WINDOW", "1024"))       # keys at most this many positions back (1024 = row)
COPY_DOC = os.environ.get("COPY_DOC", "1") == "1"              # only keys of the same document (doc_ids below)
COPY_LR = float(os.environ.get("COPY_LR", "0.003"))            # AdamW lr: Wq, Wk, gate vector
COPY_SCALAR_LR = float(os.environ.get("COPY_SCALAR_LR", "0.015"))   # AdamW lr: gate bias, max-cos weight, log theta
COPY_GATE_INIT = float(os.environ.get("COPY_GATE_INIT", "-5"))
COPY_THETA = float(os.environ.get("COPY_THETA", "10"))          # initial sharpness of the cosine softmax
# COPY_DETACH=1: q, k and the gate read a DETACHED h, so the cache trains only its own parameters and never pushes
# on the network's hidden states (the network still sees the mixture through d(-log p)/d(logits)). 0 = joint training:
# on CPU the copy gradient (through random Wq/Wk, while the zero-init head gives the layers almost none) dominated
# the first steps and cost 0.19 nats at step 12.
COPY_DETACH = os.environ.get("COPY_DETACH", "1") == "1"
# COPY_SENT=1: sentinel gate (Merity et al. 2016, arXiv 1609.07843). The gate logit also gets gate_s * logsumexp_i(s_i)
# over the cache scores s_i = theta * cos(q_t, k_i), so the copy-or-vocab decision sees the evidence of ALL cached
# positions, not only the best one. gate_s = 1 is exactly the paper's sentinel softmax (the existing gate terms play
# the sentinel's score); it starts at 0, so step 0 is identical to COPY_SENT=0. One scalar on GPU 7, 0 bytes.
COPY_SENT = os.environ.get("COPY_SENT", "0") == "1"

# FWD_ONLY=F (0 = off): forward-only links. Stages 0 .. F-1 learn ONLY from a local next-token loss on their own
# output (a rank-MAPL_RANK head tied to their MAPL anchor table: x -> rms_norm -> P^T -> table^T, 0 new params) and
# never wait for a gradient. Stages 1 .. F send no gradient back to their sender (links 0 .. F-1 carry activations
# only), so those wires carry M messages per step instead of 2M. Stage F (< 7) still receives the true gradient
# from stage F+1. F = 7: every link is forward-only; GPU 7 trains its layer and head from the real loss.
# The schedule keeps local stages at window 0 (backward right after forward) and caps how many sends a stage may
# have queued (FWD_SEND_AHEAD), since no backward message holds it back any more.
FWD_ONLY = int(os.environ.get("FWD_ONLY", "0"))
# FRESCO=1 (with OVERLAP): FRESCO (Lee & Lee, arXiv 2611.11238) on the GPUs in FRESCO_GPUS (default "3,4", the
# most stale ones under FWD_ONLY=3). After each optimizer step, every update D of the six Linear weights of that
# GPU's layer (q, k, v, attn.proj, mlp.fc, mlp.proj) is projected so it leaves the layer's output on the inputs of
# the microbatches still in flight unchanged: D <- D (I - Q Q^T), Q = the top-k input directions of those
# microbatches (k = FRESCO_ALPHA x min(d_out, d_in), paper 0.25). Inputs are collected only during each training
# forward (every FRESCO_STRIDE-th token, bf16 X^T X), never in the checkpoint recompute or validation. Q is kept
# from step to step and refreshed by FRESCO_ITERS subspace iterations (a full eigh at the first step).
# Those GPUs run their layer loop outside torch.compile (the hooks need eager mode). 0 bytes, 0 parameters.
FRESCO = os.environ.get("FRESCO", "0") == "1"
FRESCO_GPUS = [int(v) for v in os.environ.get("FRESCO_GPUS", "3,4").split(",") if v.strip()]
FRESCO_ALPHA = float(os.environ.get("FRESCO_ALPHA", "0.25"))
FRESCO_STRIDE = int(os.environ.get("FRESCO_STRIDE", "8"))
FRESCO_ITERS = int(os.environ.get("FRESCO_ITERS", "2"))
# FRESCO_ADAM=1: on the FRESCO GPUs, train the block's matrices with AdamW (lr FRESCO_ADAM_LR) instead of Muon,
# as in the FRESCO paper (Adam). The projection after the step is the same. Other GPUs keep Muon.
FRESCO_ADAM = os.environ.get("FRESCO_ADAM", "0") == "1"
FRESCO_ADAM_LR = float(os.environ.get("FRESCO_ADAM_LR", "0.002"))
# FO_WINDOW=w (FWD_ONLY > 0): microbatches GPU F (the last GPU that still gets a gradient) keeps in flight before it
# runs a backward. The default 1 makes it wait for GPU 7's gradient of the previous microbatch every time (a full
# round trip plus GPU 7's forward, head and backward, all on the critical path). w = M (microbatches per step) = one
# step late: it never waits, its update lands one step later (the same kind of staleness OVERLAP already gives the
# first GPUs of the end-to-end design). Costs w-1 more microbatches of activations on GPU F.
FO_WINDOW = int(os.environ.get("FO_WINDOW", "1"))
FWD_SEND_AHEAD = int(os.environ.get("FWD_SEND_AHEAD", "4"))     # queued forward sends per stage before it waits
LOCAL_CHUNK = int(os.environ.get("LOCAL_CHUNK", "8192"))        # tokens per local-loss chunk (fp32 logits 1.5 GiB)
LOCAL_SOFTCAP = float(os.environ.get("LOCAL_SOFTCAP", "15"))
# LOCAL_HEAD: what the local head reads. x = the layer output (rank-r view through the anchor basis P);
# z = the 32 numbers actually sent (before quantization), through a learned 32 x r map (FWD_ONLY x 32 x r params),
# so the sender is paid for putting predictive information into the message; xz = both losses added.
LOCAL_HEAD = os.environ.get("LOCAL_HEAD", "x")
LOCAL_W_LR = float(os.environ.get("LOCAL_W_LR", "0.01"))
# LOCAL_STRIDE=k: the local loss uses every k-th position only (a random offset each microbatch), cutting the cost of
# the 50,304-word softmax on GPUs 0-6 by k. 1 = every position.
LOCAL_STRIDE = int(os.environ.get("LOCAL_STRIDE", "8"))   # AdamW lr of the 32 x r maps (LOCAL_HEAD z / xz)
assert LOCAL_HEAD in ("x", "z", "xz"), "LOCAL_HEAD is x, z or xz"
assert not FWD_ONLY or os.environ.get("OVERLAP", "1") == "1", "FWD_ONLY lives in the OVERLAP schedule: keep OVERLAP=1"
assert 0 <= FWD_ONLY <= 7, "FWD_ONLY is the number of forward-only links, 0 .. 7"
assert not FWD_ONLY or os.environ.get("MAPL", "1") == "1", "FWD_ONLY's local heads use the MAPL anchor tables"
assert not FWD_ONLY or int(os.environ.get("MAPL_RANK", "64")) > 0, "FWD_ONLY needs MAPL_RANK > 0 (the local heads)"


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

    def forward(self, x_BTHD: Tensor, offset: int = 0):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device) + offset
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

DOC_IMPL = os.environ.get("DOC_IMPL", "auto")   # DOC_MASK backend: auto (flex on CUDA, sdpa on CPU) | flex | sdpa
EOT_ID = 50256
try:
    from torch.nn.attention.flex_attention import flex_attention as _flex_attention, BlockMask
    _flex_compiled = torch.compile(_flex_attention, dynamic=False)   # inlined when called from the compiled stage
    HAVE_FLEX = True
except Exception:                                   # old PyTorch: the SDPA fallback below
    HAVE_FLEX = False

def doc_ids(tokens: Tensor) -> Tensor:
    """[B, T] token ids -> [B, T] doc ids: the number of EOS tokens up to and INCLUDING this position, so an EOS
    belongs to the document it opens (the one after it), as in modded-nanogpt."""
    return (tokens == EOT_ID).cumsum(1, dtype=torch.int32)

def dense_doc_mask(docs: Tensor, window: int = 0, dtype=None) -> Tensor:
    """Boolean [B, 1, T, T] mask, True = may attend: causal, same document, (optional) within `window` keys.
    With dtype: the same as an additive mask (0 / -inf) in that dtype, built once and shared by every pass of the
    layer loop (SDPA would otherwise convert a boolean mask to a new float copy on each call, kept for backward)."""
    T = docs.size(1)
    i = torch.arange(T, device=docs.device)
    d = i[:, None] - i[None, :]                     # query - key
    m = (d >= 0) & (docs[:, :, None] == docs[:, None, :])
    if window:
        m = m & (d < window)
    m = m[:, None]
    if dtype is not None:                            # the diagonal is always allowed: no all -inf row
        m = torch.zeros(m.shape, dtype=dtype, device=m.device).masked_fill_(~m, float("-inf"))
    return m

def flex_doc_mask(docs: Tensor, window: int = 0, BS: int = 128) -> "BlockMask":
    """The same mask as a FlexAttention BlockMask, built with plain tensor ops (no vmap, no create_block_mask), so it
    traces inside the compiled stage with static shapes: no recompiles, no dense T x T tensor. Doc ids are
    non-decreasing along the sequence, so a block's ids are [first, last] of the block."""
    B, T = docs.shape
    assert T % BS == 0, f"sequence length {T} must be a multiple of the flex block size {BS}"
    nb = T // BS
    blk = docs.view(B, nb, BS)
    lo, hi = blk[..., 0], blk[..., -1]                                   # [B, nb]
    qb = torch.arange(nb, device=docs.device)[:, None]
    kb = torch.arange(nb, device=docs.device)[None, :]
    lo_q, hi_q, lo_k, hi_k = lo[:, :, None], hi[:, :, None], lo[:, None, :], hi[:, None, :]
    some = (kb <= qb) & (lo_q <= hi_k) & (lo_k <= hi_q)                   # causal block whose doc ranges overlap
    full = (kb < qb) & (lo_q == hi_q) & (lo_k == hi_k) & (lo_q == lo_k)   # all of it: one doc, strictly earlier
    if window:
        some = some & ((qb - kb) * BS - (BS - 1) < window)               # the closest (q, k) pair is in the window
        full = full & ((qb - kb) * BS + (BS - 1) < window)               # the farthest pair is in the window
    part = some & ~full

    def kv(m):                                       # dense [B, nq, nk] block mask -> (count, indices) per q block
        m = m[:, None].to(torch.int32)               # [B, 1, nq, nk] (heads broadcast)
        return m.sum(-1, dtype=torch.int32), torch.argsort(m, dim=-1, descending=True, stable=True).to(torch.int32)

    def mask_mod(b, h, q_idx, kv_idx):
        ok = (q_idx >= kv_idx) & (docs[b, q_idx] == docs[b, kv_idx])
        if window:
            ok = ok & (q_idx - kv_idx < window)
        return ok

    pn, pi = kv(part)
    fn, fi = kv(full)
    return BlockMask.from_kv_blocks(pn, pi, fn, fi, BLOCK_SIZE=BS, mask_mod=mask_mod)

def prev_doc_ids(tokens: Tensor) -> Tensor:
    """PREV_ROW: [B, T] -> [B, 2T] doc ids of [row b-1, row b] counted over the joined 2T tokens (row 0: the previous
    half matches nothing). Non-decreasing along each row, like doc_ids."""
    B, T = tokens.shape
    prev = torch.cat([tokens[:1], tokens[:-1]], 0)
    e = (torch.cat([prev, tokens], 1) == EOT_ID).to(torch.int32)
    # row 0 has no previous row: a jump of 2^20 at its own first token puts its own ids out of reach of the
    # previous half. The cumsum is the LAST op on purpose: the compiled FlexAttention mask reads a realized scan
    # buffer (an inlined pointwise producer here broke Inductor's mask_mod lowering).
    bump = torch.zeros(B, 2 * T, dtype=torch.int32, device=tokens.device)
    bump[0, T] = 1 << 20
    return (e + bump).cumsum(1, dtype=torch.int32)

def dense_prev_mask(docs2: Tensor, window: int = 0, dtype=None) -> Tensor:
    """PREV_ROW: [B, 1, T, 2T] mask, query t (joined position T + t) sees joined key j <= T + t of the same doc."""
    T = docs2.size(1) // 2
    qi = torch.arange(T, device=docs2.device)[:, None] + T
    kj = torch.arange(2 * T, device=docs2.device)[None, :]
    d = qi - kj
    m = (d >= 0) & (docs2[:, T:, None] == docs2[:, None, :])
    if window:
        m = m & (d < window)
    m = m[:, None]
    if dtype is not None:
        m = torch.zeros(m.shape, dtype=dtype, device=m.device).masked_fill_(~m, float("-inf"))
    return m

def flex_prev_mask(docs2: Tensor, window: int = 0, BS: int = 128) -> "BlockMask":
    """PREV_ROW as a BlockMask: q length T, kv length 2T, same tensor-op construction as flex_doc_mask."""
    B, T2 = docs2.shape
    T = T2 // 2
    assert T % BS == 0, f"sequence length {T} must be a multiple of the flex block size {BS}"
    nq, nk = T // BS, T2 // BS
    blk = docs2.view(B, nk, BS)
    lo, hi = blk[..., 0], blk[..., -1]                                   # [B, nk]
    qb = torch.arange(nq, device=docs2.device)[:, None] + nq             # query blocks in joined coordinates
    kb = torch.arange(nk, device=docs2.device)[None, :]
    lo_q, hi_q = lo[:, nq:, None], hi[:, nq:, None]
    lo_k, hi_k = lo[:, None, :], hi[:, None, :]
    some = (kb <= qb) & (lo_q <= hi_k) & (lo_k <= hi_q)
    full = (kb < qb) & (lo_q == hi_q) & (lo_k == hi_k) & (lo_q == lo_k)
    if window:
        some = some & ((qb - kb) * BS - (BS - 1) < window)
        full = full & ((qb - kb) * BS + (BS - 1) < window)
    part = some & ~full

    def kv(m):
        m = m[:, None].to(torch.int32)
        return m.sum(-1, dtype=torch.int32), torch.argsort(m, dim=-1, descending=True, stable=True).to(torch.int32)

    def mask_mod(b, h, q_idx, kv_idx):
        qj = q_idx + T
        ok = (qj >= kv_idx) & (docs2[b, qj] == docs2[b, kv_idx])
        if window:
            ok = ok & (qj - kv_idx < window)
        return ok

    pn, pi = kv(part)
    fn, fi = kv(full)
    return BlockMask.from_kv_blocks(pn, pi, fn, fi, BLOCK_SIZE=BS, mask_mod=mask_mod, seq_lengths=(T, T2))

def doc_attn_mask(tokens: Tensor, window: int = DOC_WINDOW, impl: str = None, dtype=None):
    """One mask per microbatch (built by GPTStage, reused by every pass of its layer loop)."""
    impl = impl or DOC_IMPL
    use_flex = impl == "flex" or (impl == "auto" and HAVE_FLEX and tokens.device.type == "cuda")
    if PREV_ROW:
        docs2 = prev_doc_ids(tokens)
        return flex_prev_mask(docs2, window) if use_flex else dense_prev_mask(docs2, window, dtype)
    docs = doc_ids(tokens)
    return flex_doc_mask(docs, window) if use_flex else dense_doc_mask(docs, window, dtype)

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

    def forward(self, x: Tensor, attn_mask=None, ve=None):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        if ve is not None:                       # VALUE_EMB: token-id value embedding, added before any shift
            v = v + ve.view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if PREV_ROW and attn_mask is not None:   # keys/values of row b-1 first (row 0 gets row 0's, fully masked)
            kp = torch.cat([k[:1], k[:-1]], 0)
            v = torch.cat([torch.cat([v[:1], v[:-1]], 0), v], 1)
            k = torch.cat([self.rotary(kp, -T), self.rotary(k)], 1)
            q = self.rotary(q)
        else:
            q, k = self.rotary(q), self.rotary(k)
        if attn_mask is None:            # default: plain causal
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        elif isinstance(attn_mask, Tensor):   # DOC_MASK fallback: explicit boolean mask (CPU / no FlexAttention)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                               v.transpose(1, 2), attn_mask=attn_mask, scale=0.12).transpose(1, 2)
        else:                            # DOC_MASK: FlexAttention BlockMask
            y = _flex_compiled(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                               block_mask=attn_mask, scale=0.12).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = MLP_SWIGLU_HIDDEN if MLP_ACT == "swiglu" else MLP_HIDDEN
        self.fc = Linear(dim, 2 * hdim if MLP_ACT == "swiglu" else hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        if MLP_ACT == "swiglu":
            a, b = x.chunk(2, dim=-1)
            x = F.silu(a) * b
        else:
            x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        if REZERO:
            self.rz_attn = nn.Parameter(torch.zeros(1))
            self.rz_mlp = nn.Parameter(torch.zeros(1))

    def forward(self, x: Tensor, attn_mask=None, ve=None):
        if REZERO:
            x = x + self.rz_attn.type_as(x) * self.attn(self.norm1(x), attn_mask, ve)
            x = x + self.rz_mlp.type_as(x) * self.mlp(self.norm2(x))
            return x
        x = x + self.attn(self.norm1(x), attn_mask, ve)
        x = x + self.mlp(self.norm2(x))
        return x

class LinkSender(nn.Module):
    """Sender half of a ResBM link (lives on stage s): b = x[:, :, :h] + enc2(gelu(enc1(rms_norm(x)))), capped at
    TOKCAP x the median token size. enc2 starts at zero, so at init the first h channels pass unchanged."""
    def __init__(self, d, h, hid):
        super().__init__()
        self.h = h
        self.enc1, self.enc2 = Linear(d, hid), Linear(hid, h)

    def forward(self, x):
        out = x[..., :self.h] + self.enc2(F.gelu(self.enc1(F.rms_norm(x, (x.size(-1),)))))
        if RESBM_TOKCAP > 0:
            r = out.float().pow(2).mean(-1, keepdim=True).add(1e-20).sqrt()   # +1e-20: finite gradient for an all-zero token
            lim = RESBM_TOKCAP * r.median().detach().clamp_min(1e-6)
            out = out * (lim / r.clamp_min(lim)).type_as(out)
        return out


class LinkReceiver(nn.Module):
    """Receiver half (lives on stage s+1): x = pad(b) + dec_proj(gelu(dec1(b))) + card, where the card sits only
    on the d-h channels that are NOT sent: a fixed random ID card per token (seed 1337, the same on every GPU)
    plus a learned anchor (vocab x r table, zero at init, times a fixed orthonormal basis)."""
    def __init__(self, d, h, hid, receiver_index):
        super().__init__()
        self.h, self.d = h, d
        self.dec1, self.dec_proj = Linear(h, hid), Linear(hid, d)        # "proj" => starts at zero
        if RESBM_LANCHOR:
            assert RESBM_LANCHOR <= d - h, "anchor rank exceeds the unsent width"
            self.anchor_table = nn.Parameter(torch.zeros(50304, RESBM_LANCHOR))
            g = torch.Generator().manual_seed(18000 + receiver_index)
            basis, _ = torch.linalg.qr(torch.randn(d - h, RESBM_LANCHOR, generator=g))
            self.register_buffer("anchor_basis", basis.T.contiguous(), persistent=False)

    def forward(self, b, tokens, card_table):
        x = F.pad(b, (0, self.d - self.h)) + self.dec_proj(F.gelu(self.dec1(b)))
        card = F.embedding(tokens, card_table).type_as(x)[..., self.h:]
        if RESBM_LANCHOR:
            card = card + F.embedding(tokens, self.anchor_table).type_as(x) @ self.anchor_basis.type_as(x)
        self.last_id = F.pad(card, (self.h, 0))   # LINK_SUB: taken off again before this GPU sends
        return x + self.last_id


class HintTables:
    """n-gram hints from batches the model has ALREADY trained on (each batch is added after its step; never
    validation tokens). One hashed table per n; slot (int64): 24-bit check | 16-bit token | 16-bit votes.
    The slot keeps the majority next token (Boyer-Moore vote). Built separately on each GPU that uses it."""
    def __init__(self, ns, log2, dev):
        self.ns, self.mask = ns, (1 << log2) - 1
        self.t = {n: torch.zeros(1 << log2, dtype=torch.int64, device=dev) for n in ns}
        self.R = (torch.randint(1, 2**62, (max(ns),), generator=torch.Generator().manual_seed(11)) | 1).to(dev)
        self.edges = torch.tensor([1.5, 4.5, 16.5, 128.5, 1024.5] if HINT_GROUPED else [1.5, 2.5, 4.5, 8.5, 32.5],
                                  device=dev)

    def _keys(self, inp, n):
        x = inp.long()
        h = torch.zeros_like(x)
        for k in range(n):
            h = h + torch.roll(x, k, dims=1) * self.R[k]
        h = h ^ (h >> 29); h = h * 0x5DEECE66D1; h = h ^ (h >> 32)
        valid = (torch.arange(x.size(1), device=x.device) >= n - 1).expand_as(x)
        return h, valid

    @torch.no_grad()
    def lookup(self, inp):
        out = []
        for n in self.ns:
            h, valid = self._keys(inp, n)
            e = self.t[n][h & self.mask]
            ok = valid & (e != 0) & (((e >> 32) & 0xFFFFFF) == ((h >> 40) & 0xFFFFFF))
            tok = torch.where(ok, (e >> 16) & 0xFFFF, 0)
            b = torch.bucketize((e & 0xFFFF).float(), self.edges)
            out.append((tok, b, ok))
        return out

    @torch.no_grad()
    def insert(self, inp, tgt):
        if HINT_GROUPED:
            for n in self.ns:
                h, valid = self._keys(inp, n)
                self._grouped_merge(self.t[n], (h & self.mask)[valid], ((h >> 40) & 0xFFFFFF)[valid],
                                    tgt.long()[valid])
            return
        for n in self.ns:
            h, valid = self._keys(inp, n)
            slot = (h & self.mask)[valid]; chk = ((h >> 40) & 0xFFFFFF)[valid]; nxt = tgt.long()[valid]
            e = self.t[n][slot]
            cnt = e & 0xFFFF
            same = (e != 0) & (((e >> 32) & 0xFFFFFF) == chk) & (((e >> 16) & 0xFFFF) == nxt)
            down = cnt - 1
            keep = (~same) & (e != 0) & (down > 0)
            fresh = (chk << 32) | (nxt << 16) | 1
            new = torch.where(same, (e & ~0xFFFF) | (cnt + 1).clamp_max(65535),
                              torch.where(keep, (e & ~0xFFFF) | down, fresh))
            self.t[n].index_put_((slot,), new)

    @staticmethod
    def _grouped_merge(t, slot, chk, nxt):
        """One majority vote per slot per batch: the batch's most frequent (check, token) with c of the slot's T
        occurrences holds max(2c - T, 0) votes, merged Boyer-Moore style with the stored entry; every slot is
        written once (deterministic). A next token that is most of a context's occurrences ends up stored."""
        if slot.numel() == 0:
            return
        sc = (slot << 24) | chk
        u1, inv1 = torch.unique(sc, return_inverse=True)
        u2, c = torch.unique(inv1 * 65536 + nxt, return_counts=True)
        ctx, tok = u2 // 65536, u2 % 65536
        s_t, chk_t = u1[ctx] >> 24, u1[ctx] & 0xFFFFFF
        us, inv_s = torch.unique(s_t, return_inverse=True)
        T = torch.zeros(us.numel(), dtype=torch.int64, device=t.device).scatter_add_(0, inv_s, c)
        cmax = torch.zeros_like(T).scatter_reduce_(0, inv_s, c, reduce="amax", include_self=False)
        idx = torch.arange(c.numel(), device=t.device)
        big = torch.full_like(idx, c.numel())
        first = big[:us.numel()].clone().scatter_reduce_(0, inv_s, torch.where(c == cmax[inv_s], idx, big),
                                                         reduce="amin", include_self=False)
        w_chk, w_tok = chk_t[first], tok[first]
        b = (2 * cmax - T).clamp_min(0)
        e = t[us]
        valid = e != 0
        s_chk, s_tok, s_v = (e >> 32) & 0xFFFFFF, (e >> 16) & 0xFFFF, e & 0xFFFF
        same = valid & (s_chk == w_chk) & (s_tok == w_tok)
        keep = valid & ~same & (s_v > b)
        t[us] = torch.where(same, (e & ~0xFFFF) | (s_v + b).clamp_max(65535),
                            torch.where(keep, (e & ~0xFFFF) | (s_v - b),
                                        (w_chk << 32) | (w_tok << 16) | (b - s_v).clamp_min(1)))


@torch.compiler.disable
def _hint_lookup(tables, tokens):
    with _rf("S:hint_lookup"):
        return tables.lookup(tokens)


def _hint_vec(H, amt, table_w, like, post=None):   # sum over n of amount[n, bucket] * table_w[hinted token]
    add = 0          # post (HEAD_RANK): the rows live in r-space; sum there, then one map up: (sum a_j B_tj) A
    for j, (tok, b, ok) in enumerate(H):
        a = amt[j * _HINT_NB + b] * ok
        add = add + a.unsqueeze(-1).type_as(like) * F.embedding(tok, table_w).type_as(like)
    return add if post is None else add @ post.type_as(like)


def copy_cache(h, tokens, wq, wk, gate_w, gate_b, gate_m, log_theta, window=None, doc=None, gate_s=None):
    """COPY: the cache of every position. Returns a [B, T, T] (weight of key i for query t, rows sum to 1),
    ok [B, T, T] (key i is in the cache of t: i < t, t - i <= window, same document), has [B, T], g [B, T] (gate
    logit, lam = sigmoid(g); -inf where the cache is empty). No targets here at all: row t of a, ok, has, g depends
    on h (causal) and on the doc ids, i.e. tokens[: t + 1], only."""
    window = COPY_WINDOW if window is None else window
    doc = COPY_DOC if doc is None else doc
    B, T, _ = h.shape
    q = F.normalize((h @ wq.type_as(h)).float(), dim=-1)
    k = F.normalize((h @ wk.type_as(h)).float(), dim=-1)
    cos = q @ k.transpose(1, 2)                                   # [B, T(query t), T(key i)]
    ar = torch.arange(T, device=h.device)
    dist_ = ar[:, None] - ar[None, :]                             # t - i
    ok = (dist_ > 0) & (dist_ <= window) if window < T else dist_ > 0
    ok = ok[None].expand(B, T, T)
    if doc:
        dd = doc_ids(tokens)
        ok = ok & (dd[:, :, None] == dd[:, None, :])
    has = ok.any(-1)                                              # [B, T]: the cache of t is not empty
    s = (log_theta.exp() * cos).masked_fill(~ok, float("-inf"))
    a = torch.softmax(s.masked_fill(~has[..., None], 0.0), -1)    # empty rows: uniform (masked out by the caller)
    mx = cos.masked_fill(~ok, -1.0).amax(-1)                      # best match, -1 for an empty cache
    g = (h.float() @ gate_w.float()) + gate_b.float() + gate_m.float() * mx
    if gate_s is not None:   # COPY_SENT: all cached positions together (logsumexp of their scores)
        g = g + gate_s.float() * torch.logsumexp(s.masked_fill(~has[..., None], 0.0), -1)
    g = g.masked_fill(~has, float("-inf"))                         # empty cache: lam = 0 exactly
    return a, ok, has, g


def copy_mix_logp(lp, h, targets, tokens, wq, wk, gate_w, gate_b, gate_m, log_theta,
                  window=None, doc=None, stats=None, gate_s=None):
    """COPY: log p_mix(target) per token. lp [B*T]: log p_model(target) (the hinted distribution if hints are on),
    h [B, T, d]: the head's normalised input, targets/tokens [B, T]. Never reads targets[t] for anything at t except
    to pick which word's probability to return: the keys/values of t are positions i < t (value targets[i], i+1 <= t),
    lam_t uses h_t and the past keys only. stats: a float tensor [5] to add (positions, sum lam, positions with a
    cache, cache top-1 == target, target in cache) to (eval only)."""
    B, T, _ = h.shape
    a, ok, has, g = copy_cache(h, tokens, wq, wk, gate_w, gate_b, gate_m, log_theta, window, doc, gate_s=gate_s)
    match = ok & (targets[:, None, :] == targets[:, :, None])     # [b, t, i]: value of i (targets[i]) == target of t
    c = (a * match).sum(-1)                                       # c_t(target_t), 0 where the cache is empty
    out = torch.logaddexp(lp.view(B, T) + F.logsigmoid(-g), F.logsigmoid(g) + torch.log(c.clamp_min(1e-30)))
    if stats is not None:
        with torch.no_grad():
            # cache mass of each key's word: cw[b, t, i] = c_t(targets[i]) = sum_j a[t, j] [targets[j] == targets[i]]
            same = (targets[:, :, None] == targets[:, None, :]).float()   # [b, j, i]
            cw = torch.bmm(a * ok, same).masked_fill(~ok, -1.0)
            best = torch.gather(targets, 1, cw.argmax(-1))                 # the cache's top-1 word at t
            lam = torch.sigmoid(g)
            # copy's value in nats, overall and in the first 64 positions of rows that continue a document from
            # the previous row (no earlier context there: attention and the cache are row-local)
            nb, nm = -lp.view(B, T).float(), -out.float()
            early = (torch.arange(T, device=h.device) < 64)[None, :] & (tokens[:, :1] != EOT_ID)
            inc = c > 0   # the target appeared earlier in this document/window: decided by the tokens alone, so the
                          # split is the same for every model on the same validation tokens
            stats.add_(torch.stack([torch.tensor(float(B * T), device=h.device), lam.sum(), has.float().sum(),
                                    ((best == targets) & has).float().sum(), (c > 0).float().sum(),
                                    nb.sum(), nm.sum(), early.float().sum(), (nb * early).sum(), (nm * early).sum(),
                                    inc.float().sum(), (nb * inc).sum(), (nm * inc).sum()]))
    return out.reshape(-1)


class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(HEAD_RANK or model_dim, vocab_size)
        if HEAD_RANK:   # GPU 7: 1024 -> HEAD_RANK before the vocabulary projection
            self.head_in = nn.Linear(model_dim, HEAD_RANK, bias=False)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)
        # link i joins stage i (encoder) and stage i+1 (decoder + anchor)
        if MAPL:
            self.mapl_tables = nn.ParameterList([nn.Parameter(torch.zeros(vocab_size, MAPL_RANK)) for _ in range(num_layers)])
            if FWD_ONLY and "z" in LOCAL_HEAD:   # local head on the sent message: one 32 x r map per local GPU
                self.local_W = nn.ParameterList([nn.Parameter(torch.empty(link_width(i), MAPL_RANK)) for i in range(FWD_ONLY)])
            if VALUE_EMB:
                self.ve_W = nn.ParameterList([nn.Parameter(torch.zeros(MAPL_RANK, model_dim)) for _ in range(num_layers)])
            if MAPL_SEND_LEARN:
                self.mapl_D = nn.ParameterList([nn.Parameter(torch.zeros(model_dim, link_width(i))) for i in range(num_layers - 1)])
            if MAPL_RECV_LEARN:
                self.mapl_E = nn.ParameterList([nn.Parameter(torch.zeros(model_dim, link_width(i))) for i in range(num_layers - 1)])
        else:
            self.links_send = nn.ModuleList([LinkSender(model_dim, link_width(i), RESBM_HID) for i in range(num_layers - 1)])
            self.links_recv = nn.ModuleList([LinkReceiver(model_dim, link_width(i), RESBM_HID, i + 1) for i in range(num_layers - 1)])
        if HEAD_ANCHOR:
            self.head_anchor_gain = nn.Parameter(torch.ones(1))   # GPU 7, AdamW lr 0.015 (the scalar group)
        if HINTS:   # learned trust per (n, vote bucket); all start at zero = no effect
            nh = len(HINT_NS) * _HINT_NB
            self.hint_amt_in = nn.Parameter(torch.zeros(nh))      # GPU 0: input embedding of the hinted token
            self.hint_amt_last = nn.Parameter(torch.zeros(nh))    # GPU 7, before its layer (head row of the hint)
            self.hint_amt_head = nn.Parameter(torch.zeros(nh))    # GPU 7: bonus on the hinted token's logit
        if COPY:    # GPU 7: sliding copy (all set in the init loop)
            self.copy_wq = nn.Parameter(torch.zeros(model_dim, COPY_DIM))
            self.copy_wk = nn.Parameter(torch.zeros(model_dim, COPY_DIM))
            self.copy_gate_w = nn.Parameter(torch.zeros(model_dim))
            self.copy_gate_b = nn.Parameter(torch.zeros(1))
            self.copy_gate_m = nn.Parameter(torch.zeros(1))
            self.copy_log_theta = nn.Parameter(torch.zeros(1))
            if COPY_SENT:
                self.copy_gate_s = nn.Parameter(torch.zeros(1))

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

def encode(x: Tensor, link, tokens: Tensor = None, sub: Tensor = None) -> Tensor:
    """Sender side of the link: 1024 -> RESBM numbers per token."""
    return link.mapl_send(x, tokens, sub) if MAPL else link(x)

def decode(x: Tensor, link: "LinkReceiver", tokens: Tensor, card_table: Tensor) -> Tensor:
    """Receiver side: RESBM numbers -> 1024, plus ID card and learned anchor from the local token ids."""
    return link.mapl_recv(x, tokens) if MAPL else link(x, tokens, card_table)

# LINK_DIAG=1: print-only check of how different the tokens' messages are (does a token-dependent bit count make
# sense?). Measured on one training step out of every 125 (the step before each val), printed as LINKDIAG lines.
LINK_DIAG = os.environ.get("LINK_DIAG", "0") == "1"
LINK_DIAG_EVERY = int(os.environ.get("LINK_DIAG_EVERY", "125"))
# DIAG_LEARN=1: print-only. Every 125 steps, per GPU: gradient size, gradient agreement with the previous step
# (cosine; near 0 = the GPU's gradient is mostly noise), and how far the weights moved. Printed at the next val.
DIAG_LEARN = os.environ.get("DIAG_LEARN", "0") == "1"
# DIAG_SWAP=N: print-only, every N steps (at val, clock stopped). For each link k -> k+1 two extra val passes on
# DIAG_SWAP_BATCHES val batches: "swap" gives every position the message of ANOTHER position with the same token
# id (same microbatch); "zero" removes the message (receiver keeps only its token id). Loss going up by a lot =
# that link carries information the later GPUs use. swap ~ 0 = the message says nothing beyond the token itself.
DIAG_SWAP = int(os.environ.get("DIAG_SWAP", "0"))
DIAG_SWAP_BATCHES = int(os.environ.get("DIAG_SWAP_BATCHES", "3"))
# Two more DIAG_SWAP passes (same model, same val batches, clock stopped):
#   window<DIAG_WINDOW>: every attention layer sees only the last DIAG_WINDOW keys (the copy cache keeps its own window).
#   upper-off on each link wider than RESBM: the numbers past the first RESBM are zeroed (the base RESBM kept).
DIAG_WINDOW = int(os.environ.get("DIAG_WINDOW", "256"))
_SWAP = {"at": -1, "mode": "", "frac": None, "window": 0}
# DIAG_SWAP also runs one pass per GPU k with GPU k's learned anchor table set to zero ("noanchor"): the loss change
# says how much the output relies on that GPU's anchor.

# RANK_DIAG=1: print-only. On the training step before each val (same cadence as LINK_DIAG_EVERY), the sending GPU
# keeps RANK_DIAG_TOKENS random tokens of the 1024-number vector it is about to squeeze (anchor + card already
# taken off), and the receiving GPU keeps the 1024-number gradient arriving at its decoded input (what would have
# to travel back). At the val it prints, per link and leg: directions needed for 90% / 99% of the energy, effective
# rank, the share the best k directions would keep (k = 8..256, i.e. the best any linear squeeze of that width can
# do), the share the frozen squeeze in use keeps now, and the share that is the same for every token (the mean).
RANK_DIAG = os.environ.get("RANK_DIAG", "0") == "1"
RANK_DIAG_TOKENS = int(os.environ.get("RANK_DIAG_TOKENS", "4096"))
_RANK = {"on": False, "x": None, "xW": None, "g": None, "gW": None}
_RANK_KS = (8, 16, 32, 64, 128, 256)

def _rank_gen(dev):
    """RANK_DIAG's own random generator: sampling never touches the training random numbers."""
    if _RANK.get("gen") is None:
        _RANK["gen"] = torch.Generator(device=dev)
        _RANK["gen"].manual_seed(4321)
    return _RANK["gen"]

@torch.compiler.disable
def _rank_capture_fwd(r, W):
    """Sender: sample the vector before the squeeze. Outside torch.compile (Python state)."""
    if _RANK["on"] and _RANK["x"] is None and torch.is_grad_enabled():
        flat = r.detach().reshape(-1, r.shape[-1])
        idx = torch.randperm(flat.shape[0], device=flat.device, generator=_rank_gen(flat.device))[:RANK_DIAG_TOKENS]
        _RANK["x"] = flat[idx].float()
        _RANK["xW"] = W.detach().float()
    return r

@torch.compiler.disable
def _rank_capture_bwd(out, Q):
    """Receiver: sample the gradient that arrives at the decoded input (registered once per measured step)."""
    if _RANK["on"] and _RANK["g"] is None and _RANK.get("hooked") is not True and out.requires_grad:
        _RANK["hooked"] = True
        _RANK["gW"] = Q.detach().float()
        def hook(g):
            if _RANK["g"] is None:
                flat = g.detach().reshape(-1, g.shape[-1])
                idx = torch.randperm(flat.shape[0], device=flat.device,
                                     generator=_rank_gen(flat.device))[:RANK_DIAG_TOKENS]
                _RANK["g"] = flat[idx].float()
            return g
        out.register_hook(hook)
    return out

def _feature_passes():
    """DIAG_SWAP "off_*" passes: one val pass per feature (and per place it acts) with it switched off."""
    f = []
    if COPY:
        f.append("copy")
    if HEAD_ANCHOR:
        f.append("head_anchor")
    if HINTS:
        f += ["hints_all", "hint_in", "hint_last", "hint_head"] + [f"hint_n{n}" for n in HINT_NS]
    return [(-1, "off_" + x) for x in f]

def _feature_off(stage, mode):
    """Switch one feature off on this GPU (only the GPUs that own its parameters act). Returns [(param, saved)]."""
    acts = []
    def put(name, val, sl=None):
        p = getattr(stage, name, None)
        if p is None:
            return
        acts.append((p, p.detach().clone()))
        with torch.no_grad():
            (p.data if sl is None else p.data[sl]).fill_(val)
    m = mode[4:]
    if m == "copy":
        put("copy_gate_b", -1e4)                     # gate logit -> -inf: lam = 0, the model's own prediction only
    elif m == "head_anchor":
        put("head_anchor_gain", 0.0)
    elif m == "hints_all":
        for nm in ("hint_amt_in", "hint_amt_last", "hint_amt_head"):
            put(nm, 0.0)
    elif m in ("hint_in", "hint_last", "hint_head"):
        put("hint_amt_" + m[5:], 0.0)
    elif m.startswith("hint_n"):
        j = HINT_NS.index(int(m[6:]))
        for nm in ("hint_amt_in", "hint_amt_last", "hint_amt_head"):
            put(nm, 0.0, slice(j * _HINT_NB, (j + 1) * _HINT_NB))
    return acts

def _rank_stats(m, B):
    """m [n, d] samples, B [d, w] squeeze in use -> 11 numbers (see RANK_DIAG)."""
    if m is None:   # GPU 0 has no inbound link, GPU 7 no outbound one: nothing measured on that side
        return torch.full((11,), float("nan"), device=device)
    out = torch.full((11,), float("nan"), device=m.device)
    tot = m.pow(2).sum().clamp_min(1e-30)
    s2 = torch.linalg.svdvals(m).pow(2)
    cum = s2.cumsum(0) / s2.sum().clamp_min(1e-30)
    out[0] = (cum < 0.90).sum() + 1
    out[1] = (cum < 0.99).sum() + 1
    p = s2 / s2.sum().clamp_min(1e-30)
    out[2] = torch.exp(-(p * p.clamp_min(1e-30).log()).sum())
    for j, k in enumerate(_RANK_KS):
        out[3 + j] = 100 * cum[min(k, cum.numel()) - 1]
    if B is not None:
        out[9] = 100 * (m @ B).pow(2).sum() / tot
    out[10] = 100 * m.shape[0] * m.mean(0).pow(2).sum() / tot
    return out

def _swap_same_token(x, tokens):
    """x [B, T, h] received message, tokens [B, T]: each position gets the message of a random other position
    with the same token id (positions whose token appears once keep their own)."""
    B, T = tokens.shape
    t = tokens.reshape(-1).long()
    N = t.numel()
    r = torch.randperm(N, device=t.device)
    order = r[torch.argsort(t[r], stable=True)]      # grouped by token, random order inside each group
    ts = t[order]
    i = torch.arange(N, device=t.device)
    start = torch.ones(N, dtype=torch.bool, device=t.device)
    start[1:] = ts[1:] != ts[:-1]
    gstart = torch.cummax(torch.where(start, i, torch.zeros_like(i)), 0).values
    nxt = torch.where(torch.cat([ts[1:] == ts[:-1], torch.zeros(1, dtype=torch.bool, device=t.device)]), i + 1, gstart)
    src = torch.empty_like(order)
    src[order] = order[nxt]
    xf = x.reshape(N, -1)
    if _SWAP["frac"] is not None:
        _SWAP["frac"] += torch.stack([(src != i).float().sum(), torch.tensor(float(N), device=t.device)])
    return xf[src].reshape(x.shape)   # measure the step before each multiple
@torch.compiler.disable
def _diag_recv(x, tokens, stage_index):
    """DIAG_SWAP on the receiving GPU. Kept out of torch.compile: the compiler would otherwise specialise the stage's
    forward on every (link, mode) value of _SWAP and run out of recompiles (then fall back to slower eager code)."""
    if _SWAP["at"] != stage_index or _SWAP["mode"] == "noanchor":
        return x
    if _SWAP["mode"] == "zero":
        return torch.zeros_like(x)
    if _SWAP["mode"] == "upper_off":   # keep the first RESBM numbers, zero the extra ones
        return torch.cat([x[..., :RESBM], torch.zeros_like(x[..., RESBM:])], -1)
    return _swap_same_token(x, tokens)

_LINKSTAT = {"on": False, False: None, True: None}   # key = gradient leg; running sums of the per-message numbers

def _q_err(x, bits):                                   # per-token squared error of absmax rounding at `bits`
    L = 2 ** (bits - 1) - 1
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / L
    return (x - (x / s).round().clamp(-L, L) * s).pow(2).sum(-1)

def _link_stat(x, backward):
    with torch.no_grad():
        x = x.float()
        e = x.pow(2).sum(-1)                           # each token's message size (energy)
        N = e.numel()
        tot = e.sum().clamp_min(1e-30)
        top20 = e.topk(max(1, N // 5)).values.sum() / tot
        r = e.sqrt()
        q = torch.quantile(r, torch.tensor([0.1, 0.9], device=r.device))
        spread = q[1] / q[0].clamp_min(1e-30)
        kurt = (x.pow(4).mean(-1) / x.pow(2).mean(-1).pow(2).clamp_min(1e-30)).mean()
        L = 2 ** ((BWD_BITS if backward else FWD_BITS) - 1) - 1
        s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / L
        zero = ((x / s).round() == 0).float().mean() * 100
        e4, e3, e2 = _q_err(x, 4), _q_err(x, 3), _q_err(x, 2)
        low = torch.zeros_like(e, dtype=torch.bool)
        low[e.argsort()[: N // 2]] = True              # the smaller half of the tokens
        v = torch.stack([torch.ones((), device=x.device), top20, spread, kurt, zero, e4.sum() / tot * 100,
                         torch.where(low, e3, e4).sum() / tot * 100, torch.where(low, e2, e4).sum() / tot * 100])
    a = _LINKSTAT[backward]
    _LINKSTAT[backward] = v if a is None else a + v

# ---- codec v2 (all switches default OFF: QUANT=absmax, SCALE_BITS=0 is the original codec, byte for byte) ----
# QUANT=gauss (QUANT_BWD for the gradient leg, defaults to QUANT): Gaussian-shaped levels instead of uniform -L..L.
#   activation leg: each token divided by its RMS, then round-to-nearest to Lloyd-Max levels (2/3/4 bits),
#     computed for the marginal of an RMS-normalised 32-dim Gaussian (MSE 0.0088 at 4 bits, 0.032 at 3 bits).
#   gradient leg: stochastic rounding between neighbouring levels, exactly unbiased: the token's scale is
#     max(rms, absmax / top level) so no value is ever clipped, and the level set is optimised for the expected
#     stochastic-rounding variance (not for round-to-nearest; its top level is low, so the scale is usually
#     absmax / top level: relMSE 0.0141 vs 0.0186 for uniform absmax at 4 bits, 0.065 vs 0.108 at 3 bits).
# SCALE_BITS=b (1..8): the per-token scale as a b-bit log2 code instead of bf16. One int16 reference per message
#   (the largest token's scale, in steps of SCALE_OCT / 2^b octaves); each token sends how many steps below it
#   its scale is. Tokens more than SCALE_OCT octaves below the largest get the smallest scale code (a larger scale,
#   never a clip). Codes are made with the quantised scale, so the receiver's scale is exactly the sender's.
# Byte count: ceil(32*bits/8) code bytes + ceil(b/8) scale bytes per token + 2 bytes per message, declared exactly.
QUANT = os.environ.get("QUANT", "absmax")
QUANT_BWD = os.environ.get("QUANT_BWD", QUANT)
SCALE_BITS = int(os.environ.get("SCALE_BITS", "0"))
SCALE_OCT = float(os.environ.get("SCALE_OCT", "16"))
assert QUANT in ("absmax", "gauss") and QUANT_BWD in ("absmax", "gauss") and 0 <= SCALE_BITS <= 8
_V2 = QUANT != "absmax" or QUANT_BWD != "absmax" or SCALE_BITS != 0
assert BWD_BITS <= FWD_BITS and (BWD_BITS == FWD_BITS or not _V2), "BWD_BITS below FWD_BITS works only with QUANT=absmax and SCALE_BITS=0; BWD_BITS above FWD_BITS is not supported"
_GAUSS_RTN = {4: [0.1263, 0.3815, 0.6444, 0.9217, 1.2233, 1.5652, 1.9803, 2.5671],   # Lloyd-Max, positive half
              3: [0.2424, 0.7454, 1.3152, 2.0720],
              2: [0.4516, 1.4901]}
_GAUSS_SR = {4: [0.0773, 0.2340, 0.3962, 0.5685, 0.7573, 0.9720, 1.2307, 1.5670],    # SR-optimised, positive half
             3: [0.1659, 0.5161, 0.9356, 1.5529],
             2: [0.4006, 1.5379]}

def _leg(backward):
    return (BWD_BITS, QUANT_BWD) if backward else (FWD_BITS, QUANT)

def _levels(bits, backward, device):
    pos = torch.tensor((_GAUSS_SR if backward else _GAUSS_RTN)[bits], dtype=torch.float32, device=device)
    return torch.cat([-pos.flip(0), pos])

def _v2_bytes(rows, d, backward):
    bits, _ = _leg(backward)
    nq = -(-rows * d * bits // 8)
    ns = 2 * rows if SCALE_BITS == 0 else -(-rows * SCALE_BITS // 8) + 2
    return nq, ns

def _bits_pack(q, b):              # int64 codes < 2^b -> uint8, 8 codes per b bytes (same layout as pack)
    n = q.numel()
    if n % 8:
        q = torch.cat([q, q.new_zeros(8 - n % 8)])
    g = q.view(-1, 8)
    word = torch.zeros(g.shape[0], dtype=torch.int64, device=g.device)
    for i in range(8):
        word |= g[:, i] << (b * i)
    out = torch.stack([(word >> (8 * j)) & 255 for j in range(b)], dim=-1).to(torch.uint8).reshape(-1)
    return out[: -(-n * b // 8)]

def _bits_unpack(by, n, b):
    m = -(-n // 8) * 8
    by = torch.cat([by[: -(-n * b // 8)], by.new_zeros(m * b // 8 - (-(-n * b // 8)))]).view(-1, b).to(torch.int64)
    word = torch.zeros(by.shape[0], dtype=torch.int64, device=by.device)
    for j in range(b):
        word |= by[:, j] << (8 * j)
    mask = (1 << b) - 1
    return torch.stack([(word >> (b * i)) & mask for i in range(8)], dim=-1).reshape(-1)[:n]

def _scale_encode(s, up):
    """s: [rows,1] fp32 wanted scales -> (s_hat [rows,1] fp32 as the receiver will see it, scale bytes).
    up=True: s_hat >= s (no clipping); else nearest."""
    if SCALE_BITS == 0:
        sb = (s * (1 + 2 ** -7) if up else s).to(torch.bfloat16)
        return sb.float(), sb.view(torch.uint8).reshape(-1)
    step = SCALE_OCT / 2 ** SCALE_BITS
    l = torch.log2(s.clamp_min(1e-30)) / step
    ref = l.max().ceil().clamp(-32768, 32767)
    c = (ref - l).floor() if up else (ref - l).round()
    c = c.clamp(0, 2 ** SCALE_BITS - 1)
    s_hat = torch.exp2((ref - c) * step)
    refb = ref.to(torch.int16).reshape(1).view(torch.uint8)
    return s_hat, torch.cat([_bits_pack(c.to(torch.int64).reshape(-1), SCALE_BITS), refb])

def _scale_decode(b, rows):
    if SCALE_BITS == 0:
        return b[: 2 * rows].clone().view(torch.bfloat16).float().view(rows, 1)
    step = SCALE_OCT / 2 ** SCALE_BITS
    nsb = -(-rows * SCALE_BITS // 8)
    ref = b[nsb: nsb + 2].clone().view(torch.int16).float()
    c = _bits_unpack(b, rows, SCALE_BITS).float().view(rows, 1)
    return torch.exp2((ref - c) * step)

def _pack_v2(t, backward):
    bits, mode = _leg(backward)
    d = t.shape[-1]
    x = t.detach().float().reshape(-1, d)
    rows = x.shape[0]
    if mode == "absmax":
        L = 2 ** (bits - 1) - 1
        s, sbytes = _scale_encode(x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / L, up=True)
        y = x / s
        if backward:
            y = y + torch.rand_like(y) - 0.5
        q = (y.round().clamp(-L, L) + L).to(torch.int64)
    else:
        lv = _levels(bits, backward, x.device)
        rms = x.pow(2).mean(-1, keepdim=True).sqrt()
        if backward:   # unbiased stochastic rounding: never clip, round to a neighbour with the right odds
            s, sbytes = _scale_encode(torch.maximum(rms, x.abs().amax(-1, keepdim=True) / lv[-1]).clamp_min(1e-30),
                                      up=True)
            y = (x / s).clamp(lv[0], lv[-1])
            k = torch.bucketize(y, lv[1:-1])             # lv[k] <= y <= lv[k+1]
            a, b = lv[k], lv[k + 1]
            q = k + (torch.rand_like(y) * (b - a) < (y - a)).to(torch.int64)
        else:          # round to the nearest Lloyd-Max level
            s, sbytes = _scale_encode(rms.clamp_min(1e-30), up=False)
            q = torch.bucketize(x / s, (lv[1:] + lv[:-1]) / 2)
    payload = torch.cat([_bits_pack(q.reshape(-1), bits), sbytes])
    n = payload.numel()
    assert (n,) == (sum(_v2_bytes(rows, d, backward)),)
    size = max(sum(_v2_bytes(rows, d, False)), sum(_v2_bytes(rows, d, True)))   # both legs: one buffer shape
    size += size % 2
    payload = torch.cat([payload, payload.new_zeros(size - n)])
    return payload.view(torch.bfloat16).clone(), n

def _unpack_v2(payload, meta, backward):
    shape, dtype = meta
    bits, mode = _leg(backward)
    d = shape[-1]
    rows = 1
    for n in shape[:-1]:
        rows *= n
    b = payload.reshape(-1).view(torch.uint8)
    nq, ns = _v2_bytes(rows, d, backward)
    q = _bits_unpack(b, rows * d, bits).view(rows, d)
    s = _scale_decode(b[nq: nq + ns], rows)
    if mode == "absmax":
        v = q.float() - (2 ** (bits - 1) - 1)
    else:
        v = _levels(bits, backward, b.device)[q]
    return (v * s).to(dtype).view(shape)

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Per-token absmax quantization to FWD_BITS / BWD_BITS bits (stochastic rounding on the gradient leg),
    codes packed 8 per (8*bits)-bit word, then one bf16 scale per token."""
    if _LINKSTAT["on"]:
        _link_stat(t.detach().reshape(-1, t.shape[-1]), backward)
    if _V2:
        return _pack_v2(t, backward)
    bits = BWD_BITS if backward else FWD_BITS
    d = t.shape[-1]
    x = t.detach().float().reshape(-1, d)
    L = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / L
    y = x / scale
    if backward:
        y = y + torch.rand_like(y) - 0.5
    q = (y.round().clamp(-L, L) + L).to(torch.int64)
    g = q.view(-1, 8)
    word = torch.zeros(g.shape[0], dtype=torch.int64, device=g.device)
    for i in range(8):
        word |= g[:, i] << (bits * i)
    packed = torch.stack([(word >> (8 * j)) & 255 for j in range(bits)], dim=-1).to(torch.uint8)
    payload = torch.cat([packed.reshape(-1), scale.to(torch.bfloat16).view(torch.uint8).reshape(-1)])
    if payload.numel() % 2:
        payload = torch.cat([payload, payload.new_zeros(1)])
    used = payload.numel()
    if backward and BWD_BITS < FWD_BITS:
        # The frozen wire frame returns the gradient payload in the forward payload's buffer, so it
        # must have the same size. Pad with zeros; only `used` bytes are declared (and billed).
        rows = x.shape[0]
        fwd_n = rows * d * FWD_BITS // 8 + 2 * rows
        fwd_n += fwd_n % 2
        payload = torch.cat([payload, payload.new_zeros(fwd_n - used)])
    return payload.view(torch.bfloat16).clone(), used

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack."""
    if _V2:
        return _unpack_v2(payload, meta, backward)
    shape, dtype = meta
    bits = BWD_BITS if backward else FWD_BITS
    d = shape[-1]
    rows = 1
    for n in shape[:-1]:
        rows *= n
    L = 2 ** (bits - 1) - 1
    b = payload.reshape(-1).view(torch.uint8)
    nb = rows * d * bits // 8
    by = b[:nb].view(-1, bits).to(torch.int64)
    word = torch.zeros(by.shape[0], dtype=torch.int64, device=by.device)
    for j in range(bits):
        word |= by[:, j] << (8 * j)
    mask = (1 << bits) - 1
    q = torch.stack([(word >> (bits * i)) & mask for i in range(8)], dim=-1).reshape(rows, d)
    scale = b[nb: nb + 2 * rows].view(torch.bfloat16).float().view(rows, 1)
    return ((q.float() - L) * scale).to(dtype).view(shape)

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

def _fh_stats(u, y, toks, bon):
    """FUSED_HEAD forward statistics of one chunk. u [N, V]: the projection (bf16), y [N] targets, toks/bon [N, K]:
    hinted tokens and their bonus (0 where no hint). Returns lse [N] of the hinted distribution, nll [N], the
    hinted tokens' logits zt [N, K] and summed bonus btot [N, K] (same formulas as head_loss)."""
    zf = u.float()
    zf = 15 * zf * torch.rsqrt(zf.square() + 15 ** 2)
    same = (toks[:, :, None] == toks[:, None, :]).float()
    btot = (same * bon[:, None, :]).sum(-1)
    lse0 = torch.logsumexp(zf, -1)
    zt = zf.gather(1, toks)
    p_h = torch.exp(zt - lse0[:, None])
    lse = lse0 + torch.log1p((p_h * torch.expm1(btot) / same.sum(-1)).sum(-1))
    nll = lse - zf.gather(1, y[:, None]).squeeze(1) - (bon * (toks == y[:, None]).float()).sum(-1)
    return lse, nll, zt, btot


def _fh_dz(u, lse, y, w, toks, bon):
    """FUSED_HEAD: d(sum_t w_t nll_t) / du for one chunk, as bf16 [N, V]. The hinted distribution is
    q_v = exp(z_v + B_v - lse) with B_v = sum_j bon_j [toks_j == v]; d nll / d z_v = q_v - [v == y];
    z = 15 u / sqrt(u^2 + 225), so dz/du = 15 * 225 / (u^2 + 225)^1.5."""
    zf = u.float()
    r = torch.rsqrt(zf.square() + 15 ** 2)
    z = 15 * zf * r
    v = torch.arange(u.shape[1], device=u.device)[None, :]
    B = (bon[:, :, None] * (toks[:, :, None] == v[:, None, :]).float()).sum(1)
    g = torch.exp(z + B - lse[:, None]) - (v == y[:, None]).float()
    return (w[:, None] * g * (15 * 15 ** 2) * r * r * r).to(u.dtype)


def _fh_copy(lp, h, targets, tokens, wq, wk, gate_w, gate_b, gate_m, log_theta, gate_s=None):
    """FUSED_HEAD + COPY: the copy mixture of one chunk (same math as copy_mix_logp) and, with no autograd call,
    w_t = d(-log p_mix_t) / d nll_t = the mixture's posterior weight on the model: (1 - lam) p_t / p_mix_t."""
    B, T, _ = h.shape
    a, ok, has, g = copy_cache(h, tokens, wq, wk, gate_w, gate_b, gate_m, log_theta, gate_s=gate_s)
    match = ok & (targets[:, None, :] == targets[:, :, None])
    c = (a * match).sum(-1)
    t1 = lp.view(B, T) + F.logsigmoid(-g)
    out = torch.logaddexp(t1, F.logsigmoid(g) + torch.log(c.clamp_min(1e-30)))
    return -out.sum(), torch.exp(t1 - out).detach().reshape(-1)


_fh_stats_c, _fh_dz_c, _fh_copy_c = _fh_stats, _fh_dz, _fh_copy
if torch.cuda.is_available():
    _fh_stats_c = torch.compile(_fh_stats, dynamic=False)
    _fh_dz_c = torch.compile(_fh_dz, dynamic=False)
    _fh_copy_c = torch.compile(_fh_copy, dynamic=False)


class _HeadInject(torch.autograd.Function):
    """FUSED_HEAD: value 0; its backward hands the gradients computed in the forward (times the incoming grad) to
    the head weight, bias, hint bonuses and each chunk's normalised input."""
    @staticmethod
    def forward(ctx, store, W, b, A, *hns):
        ctx.store = store
        ctx.dt = (W.dtype, b.dtype, None if A is None else A.dtype, [h.dtype for h in hns])
        return torch.zeros((), device=W.device, dtype=torch.float32)

    @staticmethod
    def backward(ctx, g):
        gW, gb, gA, ghns = ctx.store
        dW, db, dA, dh = ctx.dt
        ctx.store = None
        return (None, (g * gW).to(dW), (g * gb).to(db), None if gA is None else (g * gA).to(dA),
                *[(g * gh).to(t) for gh, t in zip(ghns, dh)])


class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.n_loop = LOOPS[stage_index] if LOOPS else BLOCK_LOOP
        self.stage_index = stage_index
        if self.is_first:
            self.embed, self.norm1 = gpt.embed, gpt.norm1
        self.block = gpt.blocks[stage_index]              # 1 layer per stage
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        self.head_in = gpt.head_in if (HEAD_RANK and self.is_last) else None
        if MAPL:
            d0 = gpt.blocks[stage_index].attn.q.in_features
            self.mapl_table = gpt.mapl_tables[stage_index]     # this GPU's anchor: added on arrival, taken off to send
            g = torch.Generator().manual_seed(8000 + stage_index)
            self.register_buffer("mapl_P", torch.linalg.qr(torch.randn(d0, MAPL_RANK, generator=g))[0].T.contiguous(),
                                 persistent=False)                 # r x d, orthonormal rows
            basis = frozen_squeeze_basis(d0, RESBM, RESBM_WIDTHS)
            def _squeeze(w):
                return basis[:, :w].contiguous()
            # mapl_U: outbound link (width of link stage_index); mapl_Ur: inbound link (width of link stage_index - 1)
            self.register_buffer("mapl_U", _squeeze(link_width(stage_index if not self.is_last else stage_index - 1)),
                                 persistent=False)
            self.register_buffer("mapl_Ur", _squeeze(link_width(stage_index - 1)) if not self.is_first else self.mapl_U,
                                 persistent=False)
            self.mapl_D = gpt.mapl_D[stage_index] if (MAPL_SEND_LEARN and not self.is_last and (not MAPL_SEND_LINKS or stage_index in MAPL_SEND_LINKS)) else None
            self.mapl_E = gpt.mapl_E[stage_index - 1] if (MAPL_RECV_LEARN and not self.is_first) else None
            self.ve_W = gpt.ve_W[stage_index] if VALUE_EMB else None
            assert not LINK_SUB, "LINK_SUB is for the ResBM link only"
        else:
            if not self.is_last:
                self.link_out = gpt.links_send[stage_index]   # this stage sends through its encoder
            if not self.is_first:
                self.link_in = gpt.links_recv[stage_index - 1]   # ... and receives through its decoder
        self.register_buffer("loss_acc", torch.zeros((), dtype=torch.float32), persistent=False)   # TRAIN lines
        self.local = stage_index < FWD_ONLY              # FWD_ONLY: learns from its own local loss only
        self._local_q = []                               # FWD_ONLY: local losses waiting for the schedule's backward
        self.local_W = gpt.local_W[stage_index] if (self.local and "z" in LOCAL_HEAD) else None
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, link_width(stage_index - 1)), torch.bfloat16)
            d = gpt.blocks[stage_index].attn.q.in_features
            g = torch.Generator().manual_seed(1337)       # the same fixed ID card on every GPU: 0 bytes, 0 params
            self.register_buffer("card", torch.randn(50304, d, generator=g).to(torch.bfloat16), persistent=False)
        self.hints = None                                 # HintTables, set on GPU 0 and GPU 7 when HINTS=1
        if HINTS and self.is_first:
            self.hint_amt_in = gpt.hint_amt_in
        if HINTS and self.is_last:
            self.hint_amt_last, self.hint_amt_head = gpt.hint_amt_last, gpt.hint_amt_head
        if HEAD_ANCHOR and self.is_last:
            self.head_anchor_gain = gpt.head_anchor_gain
        if COPY and self.is_last:
            for nm in ("copy_wq", "copy_wk", "copy_gate_w", "copy_gate_b", "copy_gate_m", "copy_log_theta") \
                    + (("copy_gate_s",) if COPY_SENT else ()):
                setattr(self, nm, getattr(gpt, nm))
            self.register_buffer("copy_stats", torch.zeros(13), persistent=False)   # DIAG (validation only)

    def mapl_anchor(self, tokens, like):
        a = F.embedding(tokens, self.mapl_table).type_as(like) @ self.mapl_P.type_as(like)
        if not self.is_first:            # the ID card this GPU added on arrival (GPU 0 never adds one)
            a = a + F.embedding(tokens, self.card).type_as(like)
        return a

    def mapl_send(self, x, tokens, sub=None):
        W = self.mapl_U if self.mapl_D is None else self.mapl_U + self.mapl_D
        a = self.mapl_anchor(tokens, x)
        if sub is not None:              # MAPL_SUB_EMB: GPU 0 also takes its own input off (it knows it exactly)
            a = a + sub.type_as(x)
        r = x - a
        if RANK_DIAG:
            r = _rank_capture_fwd(r, W)
        z = r @ W.type_as(x)
        if RESBM_TOKCAP > 0:
            r = z.float().pow(2).mean(-1, keepdim=True).add(1e-20).sqrt()
            lim = RESBM_TOKCAP * r.median().detach().clamp_min(1e-6)
            z = z * (lim / r.clamp_min(lim)).type_as(z)
        return z

    def mapl_recv(self, z, tokens):
        Q = self.mapl_Ur if self.mapl_E is None else self.mapl_Ur + self.mapl_E
        out = z @ Q.T.type_as(z) + self.mapl_anchor(tokens, z)
        if RANK_DIAG:
            out = _rank_capture_bwd(out, Q)
        return out

    def _layer_loop(self, x, tokens=None, ve_tokens=None):   # this GPU's layer, n_loop times (same weights)
        # DOC_MASK: tokens given -> build the document mask ONCE here, every pass of the loop reuses it
        mask = (doc_attn_mask(tokens, window=_SWAP["window"] or DOC_WINDOW, dtype=x.dtype)
                if tokens is not None else None)   # _SWAP["window"]: DIAG_SWAP window pass only (val)
        ve = None
        if ve_tokens is not None:   # VALUE_EMB: computed once, reused by every pass of the loop
            ve = F.embedding(ve_tokens, self.mapl_table).type_as(x) @ self.ve_W.type_as(x)
        x = self.block(x, mask, ve)
        for _ in range(self.n_loop - 1):  # the same layer again
            x = self.block(x, mask, ve)
        return x

    def _copy(self, nll, hn, targets, tokens):   # COPY: per-token -log p_model -> -log p_mix (see copy_mix_logp)
        st = self.copy_stats if not torch.is_grad_enabled() else None
        return -copy_mix_logp(-nll, hn.detach() if COPY_DETACH else hn, targets, tokens, self.copy_wq, self.copy_wk,
                              self.copy_gate_w, self.copy_gate_b, self.copy_gate_m, self.copy_log_theta, stats=st,
                              gate_s=self.copy_gate_s if COPY_SENT else None)

    def _head_x(self, hn):   # HEAD_RANK: the r-wide input of the vocabulary projection (else hn itself)
        return hn if self.head_in is None else F.linear(hn, self.head_in.weight.type_as(hn))

    def _head_scale(self):   # typical entry size of the (effective) 50304 x 1024 head matrix, detached
        W = self.proj.weight.detach()
        if self.head_in is None:
            return (torch.linalg.vector_norm(W) / W.numel() ** 0.5).clamp_min(1e-3)
        A = self.head_in.weight.detach().bfloat16()       # ||B A||_F^2 = sum((B^T B) * (A A^T)), no 50304 x 1024 matrix
        fro2 = ((W.bfloat16().T @ W.bfloat16()).float() * (A @ A.T).float()).sum()
        return (fro2.clamp_min(0).sqrt() / (W.shape[0] * A.shape[1]) ** 0.5).clamp_min(1e-3)

    def head_loss(self, x, targets, H, tokens=None):   # GPU 7: head + loss (sum over tokens) for a slice of the microbatch
        hn = self.norm2(x)
        logits = self.proj(self._head_x(hn)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        if H is None:
            if COPY:     # the same cross-entropy per token, then the mixture with the copy cache
                nll = F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="none")
                return self._copy(nll, hn, targets, tokens).sum()
            L = F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
            return L
        # learned bonus (nats) on each hinted token's logit, without a second vocab-sized tensor:
        # logsumexp(z + bonus) = lse(z) + log(1 + sum_v p_v (e^B_v - 1))
        zf, yf = logits.view(targets.numel(), -1), targets.view(-1)
        toks = torch.stack([tok.reshape(-1) for tok, _, _ in H], 1)
        bon = torch.stack([(self.hint_amt_head[j * _HINT_NB + b] * ok).reshape(-1).float()
                           for j, (tok, b, ok) in enumerate(H)], 1)
        same = (toks[:, :, None] == toks[:, None, :]).float()
        btot = (same * bon[:, None, :]).sum(-1)
        lse0 = torch.logsumexp(zf, -1)
        p_h = torch.exp(zf.gather(1, toks) - lse0[:, None])
        lse = lse0 + torch.log1p((p_h * torch.expm1(btot) / same.sum(-1)).sum(-1))
        if COPY:         # COPY on top of the HINTED distribution: p = (1 - lam) p_hint + lam c (both sum to 1)
            nll = lse - zf.gather(1, yf[:, None]).squeeze(1) - (bon * (toks == yf[:, None]).float()).sum(-1)
            return self._copy(nll, hn, targets, tokens).sum()
        L = (lse - zf.gather(1, yf[:, None]).squeeze(1) - (bon * (toks == yf[:, None]).float()).sum(-1)).sum()
        return L

    @torch.compiler.disable
    def fused_head_loss(self, x, targets, H, tokens=None):   # FUSED_HEAD: training path of the chunked head loss
        Bsz = x.shape[0]
        n = HEAD_CHUNKS if HEAD_CHUNKS > 1 and Bsz % HEAD_CHUNKS == 0 else 1
        W, b = self.proj.weight, self.proj.bias
        A = self.hint_amt_head if H is not None else None
        gW = torch.zeros(W.shape, device=W.device, dtype=torch.float32)
        gb = torch.zeros(b.shape, device=b.device, dtype=torch.float32)
        gA = torch.zeros(A.shape, device=A.device, dtype=torch.float32) if A is not None else None
        hns, ghns, Ls = [], [], []
        for c in range(n):
            sl = slice(c * Bsz // n, (c + 1) * Bsz // n)
            hn = self.norm2(x[sl])
            hz = self._head_x(hn)                      # HEAD_RANK: r-wide head input (else hn)
            hd = hz.detach().reshape(-1, hz.shape[-1])
            y = targets[sl].reshape(-1).long()
            N = y.numel()
            with torch.no_grad():
                u = F.linear(hd, W.type_as(hd), b.type_as(hd))                        # [N, V]
                if H is not None:
                    toks = torch.stack([t[sl].reshape(-1) for t, _, _ in H], 1).long()
                    idx = torch.stack([j * _HINT_NB + bk[sl].reshape(-1) for j, (_, bk, _) in enumerate(H)], 1)
                    okf = torch.stack([ok[sl].reshape(-1) for _, _, ok in H], 1).float()
                    bon = A.detach()[idx].float() * okf
                else:
                    toks = torch.zeros(N, 1, device=u.device, dtype=torch.long)
                    bon = torch.zeros(N, 1, device=u.device, dtype=torch.float32)
                lse, nll, zt, btot = _fh_stats_c(u, y, toks, bon)
            if COPY:     # the copy mixture keeps its own graph (copy params, hn); w_t = d loss / d nll_t
                Lc, w = _fh_copy_c(-nll.detach(), hn.detach() if COPY_DETACH else hn, targets[sl], tokens[sl],
                                   self.copy_wq, self.copy_wk, self.copy_gate_w, self.copy_gate_b, self.copy_gate_m,
                                   self.copy_log_theta, self.copy_gate_s if COPY_SENT else None)
                w = w.float()
            else:
                Lc = nll.sum()
                w = torch.ones_like(nll)
            Ls.append(Lc)
            with torch.no_grad():
                dz = _fh_dz_c(u, lse, y, w, toks, bon)                                 # [N, V] bf16
                del u
                ghns.append((dz @ W.type_as(dz)).view_as(hz))
                gW += (dz.t() @ hd.type_as(dz)).float()
                gb += (torch.ones(1, N, device=dz.device, dtype=dz.dtype) @ dz).float().view(-1)
                if A is not None:
                    q = torch.exp(zt + btot - lse[:, None])
                    gbon = w[:, None] * (q - (toks == y[:, None]).float()) * okf
                    gA.index_add_(0, idx.reshape(-1), gbon.reshape(-1))
                del dz
            hns.append(hz)
        return sum(Ls) + _HeadInject.apply((gW, gb, gA, ghns), W, b, A, *hns)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, tokens: Tensor = None):
        if self.is_first:
            tokens = x                   # GPU 0's input is the token ids themselves
        H = _hint_lookup(self.hints, x if self.is_first else tokens) if self.hints is not None else None
        if self.is_first:                # x: int32 token ids [64, 1024]
            e = self.embed(x)
            x_tok = _norm0(self.norm1, e) if MAPL_SUB_EMB == 1 else None   # token-only input, before any hint
            if H is not None:            # GPU 0: the hinted token's own embedding
                e = e + _hint_vec(H, self.hint_amt_in, self.embed.weight, e)
            x = _norm0(self.norm1, e)
            x_in = x
            sub = x_tok if MAPL_SUB_EMB == 1 else (x_in if MAPL_SUB_EMB == 2 else None)
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            if self.local:               # FWD_ONLY: nothing goes back on this link, so keep autograd off the wire
                x = x.detach()
            if DIAG_SWAP:                # DIAG_SWAP (acts in its val passes only), outside torch.compile
                x = _diag_recv(x, tokens, self.stage_index)
            x = decode(x, self if MAPL else self.link_in, tokens, self.card)
            if H is not None:            # GPU 7, before its layer: the head's row of the hinted token
                x = x + _hint_vec(H, self.hint_amt_last, self.proj.weight, x,
                                  None if self.head_in is None else self.head_in.weight)

        ha = None
        if HEAD_ANCHOR and self.is_last:  # GPU 7: head row of the CURRENT token, typical size 1 (0 bytes)
            W = self.proj.weight
            s = self._head_scale()
            if self.head_in is None:
                ha = self.head_anchor_gain.type_as(x) * (F.embedding(tokens, W) / s).type_as(x)
            else:                         # HEAD_RANK: the effective row B_t A, for these tokens only
                row = F.embedding(tokens, W).type_as(x) @ self.head_in.weight.type_as(x)
                ha = self.head_anchor_gain.type_as(x) * (row / s.type_as(x))
            x = x + ha
        lt = (tokens if DOC_MASK else None, tokens if VALUE_EMB else None)   # mask / value-embedding token ids
        if self.stage_index < BLOCK_CKPT and torch.is_grad_enabled():
            x = _ckpt_eager(self._layer_loop, x, *lt)   # activations recomputed in backward
        elif FRESCO and self.stage_index in FRESCO_GPUS:   # FRESCO: eager, so the input hooks run
            x = _loop_eager(self._layer_loop, x, *lt)
        else:
            x = self._layer_loop(x, *lt)
        if ha is not None:               # layer input only: taken off again before the head
            x = x - ha
        if LINK_SUB and not self.is_last:   # identity added on arrival: not sent again
            if not self.is_first:
                x = x - self.link_in.last_id
            elif LINK_SUB == 2:
                x = x - x_in
        if self.is_last:                 # returns the per-microbatch loss scalar
            n = HEAD_CHUNKS if x.shape[0] % max(HEAD_CHUNKS, 1) == 0 else 1
            ct = (tokens,) if COPY else ()   # COPY: the head also needs the token ids (document ids)
            if FUSED_HEAD and torch.is_grad_enabled():
                L = self.fused_head_loss(x, targets, H, *ct)
            elif n <= 1:
                L = self.head_loss(x, targets, H, *ct)
            else:
                B = x.shape[0]
                cut = lambda t: t.chunk(n, 0) if torch.is_tensor(t) and t.ndim > 0 and t.shape[0] == B else [t] * n
                Hs = [list(zip(*[cut(t) for t in h])) for h in H] if H is not None else None
                cts = [c_.chunk(n, 0) for c_ in ct]
                L = 0
                for c, (xc, tc) in enumerate(zip(x.chunk(n, 0), targets.chunk(n, 0))):
                    Hc = [h[c] for h in Hs] if Hs is not None else None
                    kc = tuple(c_[c] for c_ in cts)
                    L = L + (checkpoint(self.head_loss, xc, tc, Hc, *kc, use_reentrant=False)
                             if torch.is_grad_enabled() else self.head_loss(xc, tc, Hc, *kc))
            if torch.is_grad_enabled():   # training loss of this step, printed as a TRAIN line (not used for scoring)
                self.loss_acc.add_(L.detach().float())
            return L
        x_out = x
        x = encode(x, self if MAPL else self.link_out, tokens, sub if (MAPL and self.is_first) else None)
        if self.local:                   # FWD_ONLY: this stage's own training signal; nothing comes back on the wire
            if torch.is_grad_enabled():
                _local_push(self, x_out, x, tokens)
            x = x.detach()
        # ===== FROZEN: the wire send — do not edit this line =====
        return wire_pack(x)
        # ===== END FROZEN =====


def _local_ce_chunk(xc, P, table, tc):   # FWD_ONLY: summed next-token loss of one chunk, rank-r head tied to the table
    h = F.rms_norm(xc, (xc.size(-1),)) @ P.T.type_as(xc)                 # d -> r (the anchor's own subspace)
    z = (h @ table.T.type_as(h)).float()                                 # r -> vocab, through the anchor table
    z = LOCAL_SOFTCAP * z * (z.square() + LOCAL_SOFTCAP ** 2).rsqrt()
    return F.cross_entropy(z, tc, ignore_index=-1, reduction="sum")

_local_ce_chunk_c = torch.compile(_local_ce_chunk, dynamic=False)

@torch.compiler.disable
def _local_push(mod, x, z, tokens):
    """FWD_ONLY: this stage's local loss on its layer output x [B, T, d]. Targets are the next token of the same row
    (the row's last position has none and is skipped). Queued on the module for the schedule's local backward."""
    tgt = torch.full_like(tokens, -1, dtype=torch.long)
    tgt[:, :-1] = tokens[:, 1:]
    off = int(torch.randint(LOCAL_STRIDE, ()).item()) if LOCAL_STRIDE > 1 else 0
    pick = lambda t: t.reshape(-1, *t.shape[2:])[off::LOCAL_STRIDE]   # every LOCAL_STRIDE-th position
    tf = pick(tgt)
    fn = _local_ce_chunk_c if x.is_cuda else _local_ce_chunk
    heads = []
    if "x" in LOCAL_HEAD:    # the layer output, through the anchor basis (own copy: the buffer can be rewritten in place)
        heads.append((pick(x), mod.mapl_P.clone()))
    if "z" in LOCAL_HEAD:    # the message itself (before quantization), through the learned 32 x r map
        heads.append((pick(z), mod.local_W.T))
    L = 0
    for vf, P in heads:
        for vc, tc in zip(vf.split(LOCAL_CHUNK), tf.split(LOCAL_CHUNK)):
            L = L + checkpoint(fn, vc, P, mod.mapl_table, tc, use_reentrant=False)
    mod.loss_acc.add_(L.detach().float() * LOCAL_STRIDE / len(heads))   # LOCAL lines: per-token mean, all positions
    mod._local_q.append(L)

@torch.compiler.disable
def _norm0_eager(norm, e):
    return norm(e)

def _norm0(norm, e):
    """GPU 0's input norm. With BLOCK_CKPT the compiler keeps the fp32 gains themselves for the backward, and with few
    microbatches (MBS=256) GPU 0 runs a microbatch's backward after a weight update: autograd then refuses the changed
    gains. Run eagerly in that case: eager autograd keeps the bf16 copy it made, so updates in between are harmless."""
    return _norm0_eager(norm, e) if BLOCK_CKPT > 0 else norm(e)

@torch.compiler.disable
def _loop_eager(fn, x, *args):   # FRESCO GPUs: the layer loop outside torch.compile
    return fn(x, *args)


_FR = {"cid": None, "cov": {}, "mods": {}, "Q": {}}   # FRESCO state: current chunk, per-chunk X^T X, Linears, bases

def _fresco_hook(key):
    def hook(mod, args, out):
        cid = _FR["cid"]
        if cid is None or not torch.is_grad_enabled():   # only the training forward (not recompute / validation)
            return
        with torch.no_grad():
            x = args[0].detach().reshape(-1, args[0].size(-1))[::FRESCO_STRIDE].bfloat16()
            c = (x.t() @ x).float()
            d = _FR["cov"].setdefault(cid, {})
            d[key] = d[key] + c if key in d else c        # the layer loop runs the same Linear several times
    return hook

def fresco_setup(block):
    _FR["mods"] = {"q": (block.attn.q, "attn_in"), "k": (block.attn.k, "attn_in"), "v": (block.attn.v, "attn_in"),
                   "attn_proj": (block.attn.proj, "attn_proj_in"), "fc": (block.mlp.fc, "mlp_in"),
                   "mlp_proj": (block.mlp.proj, "mlp_proj_in")}
    for name, (m, key) in _FR["mods"].items():
        if name in ("k", "v"):   # same input as q: one hook
            continue
        m.register_forward_hook(_fresco_hook(key))

@torch.no_grad()
def fresco_snapshot():
    return {n: m.weight.detach().float().clone() for n, (m, _k) in _FR["mods"].items()}

@torch.no_grad()
def fresco_project(old, inflight_cids):
    """Project this step's update of every protected weight away from the in-flight inputs' top directions."""
    covs = {}
    for cid in inflight_cids:
        for key, c in _FR["cov"].get(cid, {}).items():
            covs[key] = covs[key] + c if key in covs else c.clone()
    if not covs:
        return 0
    bases = {}
    for name, (m, key) in _FR["mods"].items():
        if key not in covs:
            continue
        if key not in bases:
            C = covs[key] / covs[key].diagonal().mean().clamp_min(1e-30)
            k = max(1, int(round(FRESCO_ALPHA * min(m.weight.shape))))
            Q = _FR["Q"].get(key)
            if Q is None or Q.shape[1] != k:
                Q = torch.linalg.eigh(C.double())[1][:, -k:].float()   # first time: exact top-k
            else:
                for _ in range(FRESCO_ITERS):                         # then: warm-started subspace iteration
                    Q = torch.linalg.qr(C @ Q).Q
            _FR["Q"][key] = Q
            bases[key] = Q
        Q = bases[key]
        w0 = old[name]
        d = m.weight.detach().float() - w0
        d -= (d @ Q) @ Q.t()
        m.weight.copy_((w0 + d).to(m.weight.dtype))
    return len(bases)


@torch.compiler.disable
def _ckpt_eager(fn, x, *args):
    """BLOCK_CKPT: checkpoint the layer loop OUTSIDE torch.compile. A compiled checkpoint keeps the fp32 weights
    for its recompute, so a weight update between this microbatch's forward and backward (OVERLAP: the first GPUs
    run microbatches across an update) fails autograd's in-place check. Eager checkpoint keeps only the input;
    the recompute then uses the weights as they are at backward time (at most 2 updates newer)."""
    return checkpoint(fn, x, *args, use_reentrant=False)


class ScheduleOverlapped(Schedule1F1B):
    """1F1B over a continuous stream of microbatches: step k+1's forwards start while step k's backwards
    are still travelling back, so the pipe does not fill and drain every step (only at flush(): before
    validation and at the end). Stage s keeps W = num_stages - 1 - s forwards in flight; right after its
    last backward of step k it calls on_step_end(k), which updates that stage's weights. Safe: every
    Linear/RMSNorm casts its weight to bf16 in forward and the backward uses that saved copy.

    M microbatches per step (MBS=64: 8, MBS=128: 4). Every message on a stage's inbound wire costs 50 ms of
    latency, so 4 bigger microbatches halve that cost. With M < W + 1 the microbatches in flight span more than
    one step, so PyTorch's per-chunk state (keyed by chunk id) would collide if ids were 0..M-1 every step:
    each microbatch instead gets a SLOT id = (running microbatch count) mod SLOTS, SLOTS >= num_stages, so the
    W <= 7 microbatches in flight never share an id. The stage's buffers are set up for SLOTS chunks.
    With M = 4 the first GPUs run some microbatches on weights up to 2 updates old (Muon copes well)."""

    def __init__(self, stage, n_microbatches, **kwargs):
        self._M = n_microbatches                              # microbatches per step
        self._slots = max(n_microbatches, stage.num_stages, int(WINDOW_MULT * (stage.num_stages - 1) + 0.5) + 1)
        # NOFLUSH: M more chunk ids (SLOTS .. SLOTS+M-1) with their own buffers, used only by validation
        n_chunks = self._slots + (n_microbatches if NOFLUSH else 0)
        # skip Schedule1F1B's "microbatches >= stages" check: this schedule streams across steps
        PipelineScheduleSingle.__init__(self, stage, n_microbatches=n_chunks, **kwargs)
        self._inflight = collections.deque()                 # (step id, index in its step, slot id)
        self._losses = {}
        self._send_work = []
        self._keep = []                                      # FWD_ONLY: chunk states of recent local backwards
        self._started = False
        self._g = 0                                          # running microbatch counter (slot = g mod SLOTS)

    def _window(self):
        if self._stage.submod.local:    # FWD_ONLY: the local loss is ready at once, backward right after forward
            return 0
        w = int(WINDOW_MULT * (self._num_stages - 1 - self._stage.stage_index) + 0.5)
        if FWD_ONLY and self._stage.stage_index == FWD_ONLY and FWD_ONLY < self._num_stages - 1:
            w = max(w, FO_WINDOW)        # FO_WINDOW: GPU F does not wait for GPU 7's gradient of its last microbatch
        if OVERLAP_CAP > 0:
            w = min(w, OVERLAP_CAP)
        return min(w, self._slots - 1)

    def _split(self, args, kwargs, target):   # M equal pieces along the batch (sequence) dimension
        M = self._M
        a = [tuple(t.tensor_split(M, dim=0)[m] for t in args) for m in range(M)]
        k = [{n: (v.tensor_split(M, dim=0)[m] if torch.is_tensor(v) else v) for n, v in kwargs.items()}
             for m in range(M)]
        t = [target.tensor_split(M, dim=0)[m] for m in range(M)] if target is not None else [None] * M
        return a, k, t

    def _reap_sends(self):
        self._send_work = [w for w in self._send_work if not w.is_completed()]

    def _fwd(self, cid, args, kwargs):
        st = self._stage
        if FWD_ONLY and not st.is_last:   # no backward message paces this stage now: cap its queued sends
            self._reap_sends()
            while len(self._send_work) > FWD_SEND_AHEAD:
                self._send_work.pop(0).wait()
        with _rf("W:fwd_recv_wait"):
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(cid), desc="fwd_recv"))
        st.submod._local_q.clear()      # FWD_ONLY: drop any loss from a set-up forward (shape inference)
        fr = FRESCO and st.submod.stage_index in FRESCO_GPUS and torch.is_grad_enabled()
        if fr:                           # FRESCO: this training chunk's Linear inputs, fresh
            _FR["cid"] = cid
            _FR["cov"][cid] = {}
        with _rf("S:forward_chunk (incl. simulated WAN delay)"):
            out = st.forward_one_chunk(cid, args, kwargs, save_forward_output=False)
        if fr:
            _FR["cid"] = None
        if st.is_last:
            self._losses[cid] = out
        elif st.submod.local and st.submod._local_q:   # (validation forwards make none)
            self._losses[cid] = st.submod._local_q.pop()   # this microbatch's own local loss
        self._reap_sends()
        self._send_work += _batch_p2p(st.get_fwd_send_ops(cid), desc="fwd_send")
        return out

    def _bwd(self, step_id, m, cid, on_step_end):
        st = self._stage
        last = m == self._M - 1
        if st.submod.local:              # FWD_ONLY: local loss, no gradient in or out
            store = getattr(st, "_forward_chunk_states", None)   # newer PyTorch
            if store is None:
                store = st.fwd_cache                              # older PyTorch: cid -> (outputs, inputs)
            entry = store.pop(cid, None)
            if entry is not None:        # the sent tensors (no graph) stay referenced while their sends may run
                outs = entry.live_outputs if hasattr(entry, "live_outputs") else entry[0]
                outs = outs if isinstance(outs, (tuple, list)) else (outs,)
                self._keep.append([o.detach() if torch.is_tensor(o) else o for o in outs])
            del self._keep[:-2 * self._slots]
            self._losses.pop(cid).backward()
        else:
            with _rf("W:bwd_recv_wait"):
                _wait_batch_p2p(_batch_p2p(st.get_bwd_recv_ops(cid), desc="bwd_recv"))
            loss = self._losses.pop(cid) if st.is_last else None
            with _rf("S:backward_chunk (incl. simulated WAN delay)"):
                st.backward_one_chunk(cid, loss=loss, last_backward=last)
        self._reap_sends()
        if st.stage_index > FWD_ONLY:    # FWD_ONLY: stages 1 .. F send nothing back
            self._send_work += _batch_p2p(st.get_bwd_send_ops(cid), desc="bwd_send")
        for a in st.args_recv_info.get(cid, ()):
            if not a.is_root_arg and a.buffer is not None:
                a.buffer.grad = None
        if last and on_step_end is not None:
            on_step_end(step_id)

    def step(self, *args, target=None, losses=None, return_outputs=True,
             step_id=0, on_step_end=None, flush=False, **kwargs):
        st = self._stage
        args_split, kwargs_split, targets_split = self._split(args, kwargs, target)
        st.has_backward = True
        if not self._started:
            st.clear_runtime_states()
            self._started = True
        self._initialize_stage(args_split[0], kwargs_split[0], targets_split[0], None)
        for m in range(self._M):
            cid = self._g % self._slots
            self._g += 1
            self._fwd(cid, args_split[m], kwargs_split[m])
            self._inflight.append((step_id, m, cid))
            if len(self._inflight) > self._window():
                k, mm, c = self._inflight.popleft()
                self._bwd(k, mm, c, on_step_end)
        if flush:
            self.flush(on_step_end)

    def eval(self, *args, target=None, losses=None, return_outputs=False, **kwargs):
        """Forward only (validation): the same M microbatches per step, slots 0 .. M-1. Our own loop, so it does
        not depend on the PyTorch version's eval/step internals."""
        if NOFLUSH and self._started:
            return self._eval_inflight(args, target, losses, kwargs)
        assert not self._inflight, "flush() the pipeline before eval()"
        for k in ("arg_mbs", "kwarg_mbs", "target_mbs", "loss_kwargs", "finalize_gradients"):
            kwargs.pop(k, None)
        st = self._stage
        args_split, kwargs_split, targets_split = self._split(args, kwargs, target)
        has_bwd, self._has_backward, st.has_backward = self._has_backward, False, False
        self._initialize_stage(args_split[0], kwargs_split[0], targets_split[0], None)
        for m in range(self._M):
            out = self._fwd(m, args_split[m], kwargs_split[m])
            if st.is_last:
                self._losses.pop(m, None)
                if losses is not None:
                    losses.append(out[0] if isinstance(out, (tuple, list)) else out)
        _wait_batch_p2p(self._send_work)
        self._send_work = []
        st.clear_runtime_states()
        self._has_backward = has_bwd
        return None

    def _eval_inflight(self, args, target, losses, kwargs):
        """NOFLUSH validation while training microbatches are still in flight. Nothing of the training state is
        touched: no mode switch (which would re-run the stage set-up and its shape messages), no clear of the
        per-chunk state, no wait on the training sends still unmatched (each link has one backward message that
        its receiver takes after validation). Runs under the caller's torch.no_grad(), so no graph is kept."""
        for k in ("arg_mbs", "kwarg_mbs", "target_mbs", "loss_kwargs", "finalize_gradients"):
            kwargs.pop(k, None)
        st = self._stage
        args_split, kwargs_split, _ = self._split(args, kwargs, target)
        sends, keep = [], []
        for m in range(self._M):
            cid = self._slots + m                        # validation-only chunk id
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(cid), desc="fwd_recv"))
            out = st.forward_one_chunk(cid, args_split[m], kwargs_split[m], save_forward_output=False)
            if st.is_last:
                if losses is not None:
                    losses.append(out[0] if isinstance(out, (tuple, list)) else out)
            else:
                sends += _batch_p2p(st.get_fwd_send_ops(cid), desc="fwd_send")
            keep.append(st.fwd_cache.pop(cid))           # keep the sent tensors alive until the sends finish
        _wait_batch_p2p(sends)
        return None

    def flush(self, on_step_end=None):
        while self._inflight:
            k, mm, c = self._inflight.popleft()
            self._bwd(k, mm, c, on_step_end)
        _wait_batch_p2p(self._send_work)
        self._send_work = []
        self._stage.clear_runtime_states()
        self._started = False
        self._g = 0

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

# NORMUON=1: NorMuon (arXiv 2510.05491, record #41 of the original speedrun): after the orthogonalisation, each
# output row is divided by a running RMS of its own updates (beta2 NORMUON_B2), then the whole update is scaled back
# to the norm it had, so the learning rate means the same. 0 bytes, 0 parameters (one small vector per matrix).
NORMUON = os.environ.get("NORMUON", "0") == "1"
NORMUON_B2 = float(os.environ.get("NORMUON_B2", "0.95"))
# MUON_MU: Muon momentum (baseline 0.95). The async-pipeline paper (arXiv 2606.30634) finds that higher momentum
# consistently shrinks the harm of stale updates.
MUON_MU = float(os.environ.get("MUON_MU", "0.95"))
# EF_CORR=1 (with OVERLAP): the paper's Error Feedback fix for delayed updates, x <- x - 2 u_t + u_{t-1}
# (recovered ~71% of the async gap for Muon at 360M). Here: after every optimizer step a stale GPU moves on by
# beta * (this step's move - last step's move), beta = its average staleness in updates (M=4: GPU 0 1.75 ...
# GPU 6 0.25, GPU 7 0 = off), times EF_SCALE. Local, 0 bytes, 0 parameters, two weight-sized buffers per GPU.
EF_CORR = os.environ.get("EF_CORR", "0") == "1"
EF_SCALE = float(os.environ.get("EF_SCALE", "1"))
# EF_MODE (with EF_CORR=1): "stale" (default, as before) = lambda per GPU = its average staleness x EF_SCALE, the
# correction from the very first step. "paper" = exactly Zmushko et al. Alg. 1: one lambda = EF_SCALE on every GPU
# that runs any stale microbatch (GPU 7 stays off), and the first update is the plain one (warm start, t <= 1).
EF_MODE = os.environ.get("EF_MODE", "stale")
assert EF_MODE in ("stale", "paper"), f"EF_MODE must be 'stale' or 'paper', got {EF_MODE!r}"
# EF_GROUPS: which weights get the correction: all (default, as before), muon (block matrices only), adamw (the rest)
EF_GROUPS = os.environ.get("EF_GROUPS", "all")
assert EF_GROUPS in ("all", "muon", "adamw"), f"EF_GROUPS must be all, muon or adamw, got {EF_GROUPS!r}"
# MUON_MU_STALE=m (off when empty): per-GPU Muon momentum, rising in a straight line with the GPU's window from
# MUON_MU on GPU 7 (never stale) to m on GPU 0 (most stale). Ajanthan et al. (arXiv 2505.01099, 'Ours-No-WS') use
# 0.9 -> 0.99 by stage; Zmushko et al. find higher momentum shrinks the delay penalty.
MUON_MU_STALE = os.environ.get("MUON_MU_STALE", "")
# MUON_MU_WARM=n: Muon momentum rises in a straight line from MUON_MU_WARM_FROM (0.85) to its target over the first
# n steps (the original modded-nanogpt momentum warmup; makes a high target like 0.99 usable early). 0 = off.
MUON_MU_WARM = int(os.environ.get("MUON_MU_WARM", "0"))
MUON_MU_WARM_FROM = float(os.environ.get("MUON_MU_WARM_FROM", "0.85"))
# ADAM_B1: AdamW beta1 (baseline 0.8). The async paper's AdamW runs use 0.9; higher momentum damps staleness noise.
ADAM_B1 = float(os.environ.get("ADAM_B1", "0.8"))

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

# ANVIL=1: ANVIL (modded-nanogpt record #360, track_1_short/optim/anvil.py) instead of Muon on the SAME weight
# matrices, same lr schedule and lr. Per matrix: twin-rail momentum (fast rail beta = the scheduled rail beta until
# ANVIL_ENGAGE, then 0.85; slow rail 0.98; after ANVIL_ENGAGE the update reads 0.4385 fast + 0.5615 slow), Nesterov
# lookahead with the scheduled rail beta (0.85 -> 0.93 over 240 steps, back to 0.85 over the last 50), the six
# re-derived quintic whitening maps (input / (1.05 ||X||_F)), the NorMuon-style lane equalizer (EMA 0.9), the
# Muon shape factor, and weight decay applied only where the weight and the slow rail agree in sign (cautious).
# Plain PyTorch here (the record uses Triton kernels and CUDA graphs for speed; the math is the same).
ANVIL = os.environ.get("ANVIL", "0") == "1"
ANVIL_ENGAGE = int(os.environ.get("ANVIL_ENGAGE", "514"))
ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
]
ANVIL_FAST_BETA, ANVIL_SLOW_BETA, ANVIL_FAST_WEIGHT = 0.85, 0.98, 0.4385

def anvil_rail_beta(step, total, warm=240, cd=50, lo=0.85, hi=0.93):
    if step < warm:
        return lo + step / warm * (hi - lo)
    if step > total - cd:
        return hi - (step - (total - cd)) / cd * (hi - lo)
    return hi

def anvil_whiten(G):
    """The ANVIL cascade: drive every singular value of G to ~1 (Gram on the smaller side, bf16)."""
    X = G.bfloat16()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    A = X @ X.mT
    d = A.float().diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].sqrt() * 1.05 + 1e-6
    X = (X.float() / d).bfloat16()
    A = (A.float() / d.square()).bfloat16()
    for k, (a, b, c) in enumerate(ANVIL_MAPS):
        if k > 0:
            A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if tall else X

def anvil_update(p, state, step, total):
    """One ANVIL step for one matrix: returns (update, slow rail for the cautious decay gate)."""
    g = p.grad.float()
    if "vel" not in state:
        state["vel"] = torch.zeros(2, *g.shape, device=g.device, dtype=torch.float32)
        red = -1 if g.size(-2) >= g.size(-1) else -2
        state["red"] = red
        state["lane"] = torch.zeros_like(g.mean(dim=red, keepdim=True))
    rb = anvil_rail_beta(step, total)
    fast_beta, w = (ANVIL_FAST_BETA, ANVIL_FAST_WEIGHT) if step >= ANVIL_ENGAGE else (rb, 1.0)
    v = state["vel"]
    v[0].lerp_(g, 1 - fast_beta)
    v[1].lerp_(g, 1 - ANVIL_SLOW_BETA)
    g = g.lerp_(w * v[0] + (1 - w) * v[1], rb)                    # Nesterov lookahead on the blend
    u = anvil_whiten(g).float()
    red = state["red"]                                             # lane equalizer (NorMuon-style)
    lane_power = u.square().mean(dim=red, keepdim=True)
    lane_len = u.size(red)
    pre_norm = (lane_power.sum() * lane_len).sqrt()
    state["lane"].lerp_(lane_power, 1 - 0.9)
    gain = state["lane"].clamp_min(1e-10).rsqrt()
    post_norm = ((lane_power * lane_len) * gain.square()).sum().sqrt()
    u = u * (gain * (pre_norm / post_norm.clamp_min(1e-10)))
    u *= max(1, p.size(-2) / p.size(-1)) ** 0.5                    # same shape factor as Muon
    return u, v[1]

# KLSHAMPOO=1: KL-Shampoo (Lin et al., arXiv 2509.03378) instead of Muon on the SAME weight matrices, same lr
# schedule, weight decay and momentum. Two-sided KL covariance estimate: S_a <- b2 S_a + (1-b2) G P_b G^T / d_b and
# S_b <- b2 S_b + (1-b2) G^T P_a G / d_a, with P_k = Q_k diag(1/lambda_k) Q_k^T; eigenvalues lambda_k tracked every
# step in the basis Q_k, basis refreshed by one QR step Q_k <- qr(S_k Q_k) every KL_T steps. Update = S^(-1/2)
# applied to the (Nesterov) momentum, then rescaled so its largest direction (spectral norm) equals a Muon update's,
# so Muon's learning rate carries over safely.
KLSHAMPOO = os.environ.get("KLSHAMPOO", "0") == "1"
KL_B2 = float(os.environ.get("KL_B2", "0.95"))      # EMA weight of the covariance estimates
KL_T = int(os.environ.get("KL_T", "10"))            # QR refresh of the eigenbasis every KL_T steps
KL_DAMP = float(os.environ.get("KL_DAMP", "1e-4"))  # damping, relative to the mean eigenvalue
assert not (KLSHAMPOO and NORMUON), "KLSHAMPOO replaces Muon/NorMuon: set NORMUON=0"
assert not (ANVIL and (KLSHAMPOO or NORMUON)), "ANVIL replaces Muon/NorMuon/KL-Shampoo: set NORMUON=0 KLSHAMPOO=0"

def kl_shampoo_update(p, state, mu):
    G = p.grad.float()
    da, db = G.shape
    if "Qa" not in state:
        g2 = G.square()
        g2m = g2.mean()
        if g2m.item() == 0:   # a layer behind a zero-initialised output gets an all-zero first gradient:
            return torch.zeros_like(p)   # no step, and wait for a real gradient before estimating anything
        state["Qa"] = torch.eye(da, device=G.device)
        state["Qb"] = torch.eye(db, device=G.device)
        state["la"] = g2.mean(1) + 1e-6 * g2m
        state["lb"] = g2.mean(0) / g2m + 1e-6
        state["Sa"] = torch.diag(state["la"])
        state["Sb"] = torch.diag(state["lb"])
        state["M"] = torch.zeros_like(G)
        state["t"] = 0
    Qa, Qb, la, lb, Sa, Sb = (state[k] for k in ("Qa", "Qb", "la", "lb", "Sa", "Sb"))
    lam_a = la + KL_DAMP * la.mean()
    lam_b = lb + KL_DAMP * lb.mean()
    GQb = G @ Qb                                    # d_a x d_b
    QaG = Qa.T @ G                                  # d_a x d_b
    Gh = Qa.T @ GQb                                 # the gradient in the current eigenbasis
    Sa.mul_(KL_B2).add_((GQb / lam_b) @ GQb.T, alpha=(1 - KL_B2) / db)
    Sb.mul_(KL_B2).add_((QaG.T / lam_a) @ QaG, alpha=(1 - KL_B2) / da)
    g2 = Gh.square()
    la.mul_(KL_B2).add_((g2 / lam_b).sum(1), alpha=(1 - KL_B2) / db)
    lb.mul_(KL_B2).add_((g2 / lam_a[:, None]).sum(0), alpha=(1 - KL_B2) / da)
    state["t"] += 1
    if state["t"] % KL_T == 0:                      # refresh the eigenbasis, re-read the eigenvalues in it
        Qa = torch.linalg.qr(Sa @ Qa).Q
        Qb = torch.linalg.qr(Sb @ Qb).Q
        state["Qa"], state["Qb"] = Qa, Qb
        la.copy_(((Qa.T @ Sa) * Qa.T).sum(1).clamp_min(1e-30))
        lb.copy_(((Qb.T @ Sb) * Qb.T).sum(1).clamp_min(1e-30))
    M = state["M"]
    M.lerp_(G, 1 - mu)
    U = G.lerp(M, mu)                               # Nesterov momentum, as in muon_update
    ra = (la + KL_DAMP * la.mean()).rsqrt()
    rb = (lb + KL_DAMP * lb.mean()).rsqrt()
    U = Qa @ ((Qa.T @ U @ Qb) * ra[:, None] * rb[None, :]) @ Qb.T
    # Step size: match Muon's LARGEST direction (spectral norm max(1, d_a/d_b)^0.5), not its average size. KL's
    # update can pile its size into a few directions: at the same RMS its top direction was ~11x Muon's (1024 x 2482).
    v = state.get("v")
    if v is None:
        v = torch.randn(db, device=G.device)
    for _ in range(3):                              # power iteration, warm-started from last step's direction
        v = U.T @ (U @ v)
        v = v / v.norm().clamp_min(1e-30)
    state["v"] = v
    sigma = (U @ v).norm().clamp_min(1e-30)
    U = U * (max(1, da / db) ** 0.5 / sigma)
    return U.type_as(p)

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        self._anvil_step = getattr(self, "_anvil_step", -1) + 1
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if ANVIL and p.ndim == 2:
                    update, slow = anvil_update(p, state, self._anvil_step, globals().get("train_steps", 10000))
                    aligned = (slow * p.float()) >= 0                       # cautious decay: only where signs agree
                    p.sub_((p.float() * aligned * (group["lr"] * group["weight_decay"])).to(p.dtype))
                    p.add_(update.to(p.dtype), alpha=-group["lr"])
                    continue
                if KLSHAMPOO and p.ndim == 2:
                    update = kl_shampoo_update(p, state, group["mu"])
                else:
                    if "momentum" not in state:
                        state["momentum"] = torch.zeros_like(p)
                    mu = group["mu"]
                    if MUON_MU_WARM > 0:   # changing momentum: a 0-d tensor, so torch.compile does not recompile
                        mu = torch.tensor(mu, device=p.device, dtype=p.dtype)
                    update = muon_update(p.grad, state["momentum"], mu=mu)
                if NORMUON and update.ndim == 2:   # per-output-row 2nd moment, then keep the update's norm
                    if "v" not in state:
                        state["v"] = torch.zeros(update.size(0), 1, device=update.device, dtype=torch.float32)
                    u = update.float()
                    state["v"].lerp_(u.square().mean(dim=1, keepdim=True), 1 - NORMUON_B2)
                    un = u / (state["v"].sqrt() + 1e-8)
                    update = (un * (u.norm() / un.norm().clamp_min(1e-12))).type_as(update)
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
print0("="*100)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====
mbs = 64                   # sequences per microbatch: 8 microbatches per step (our design)
mbs = int(os.environ.get("MBS", mbs))
n_microbatches = batch_size // 1024 // mbs
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = GPT(vocab_size=50304, num_layers=8, model_dim=1024)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(model.blocks) == world_size, "one stage (= one layer) per rank"
# keep only this rank's stage on the device. Every rank owns disjoint params
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
if FRESCO:
    assert OVERLAP, "FRESCO needs OVERLAP=1"
    if rank in FRESCO_GPUS:
        fresco_setup(stage_mod.block)
if HINTS and (stage_mod.is_first or stage_mod.is_last):
    stage_mod.hints = HintTables(HINT_NS, HINT_SLOTS_LOG2, device)
import re as _re   # HPARAMS: every setting this script reads, with the value used in this run (or its default)
_names = sorted(set(_re.findall(r'os\.environ\.get\("([A-Z0-9_]+)"', open(__file__).read())))
print0("HPARAMS " + " ".join(f"{k}={globals()[k] if k in globals() else os.environ.get(k, '(default)')}"
                             for k in _names) + f" | mbs={mbs}", console=True)
assert not RESBM_WIDTHS or len(RESBM_WIDTHS) == world_size - 1, f"RESBM_WIDTHS needs {world_size - 1} widths"
print0(f"design: ResBM width {RESBM_WIDTHS if RESBM_WIDTHS else RESBM} (hid {RESBM_HID}, cap {RESBM_TOKCAP:g}x, anchor rank {RESBM_LANCHOR}), "
       f"{FWD_BITS}/{BWD_BITS}-bit link, MLP {MLP_HIDDEN}, hints {HINT_NS if HINTS else 'off'} "
       f"(2^{HINT_SLOTS_LOG2} slots{', grouped update' if HINT_GROUPED else ''}), overlap {int(OVERLAP)}, "
       f"MLP {'SwiGLU ' + str(MLP_SWIGLU_HIDDEN) if MLP_ACT == 'swiglu' else 'ReLU^2'}{', ReZero' if REZERO else ''}, optimizer {('KL-Shampoo (b2 ' + format(KL_B2, 'g') + f', QR every {KL_T}, damp {KL_DAMP:g}, Muon spectral-norm step)') if KLSHAMPOO else ('NorMuon (b2 ' + format(NORMUON_B2, 'g') + ')' if NORMUON else 'Muon')}, weight avg {WEIGHT_AVG:g}, "
       f"head anchor {int(HEAD_ANCHOR)}{f', head rank {HEAD_RANK}' if HEAD_RANK else ''}, layer loop {','.join(map(str, LOOPS)) if LOOPS else BLOCK_LOOP}, link sub {LINK_SUB}"
       + (f" | MAPL link: shared frozen U, anchor rank {MAPL_RANK} (lr {MAPL_A_LR:g}) + ID card"
          + (f", sender learns D (lr {MAPL_SEND_LR:g}, links {MAPL_SEND_LINKS or 'all'})" if MAPL_SEND_LEARN else "")
          + (f", receiver learns E (lr {MAPL_RECV_LR:g})" if MAPL_RECV_LEARN else "")
          + ({1: ", link 0 also subtracts the token-only embedding", 2: ", link 0 also subtracts GPU 0's whole input"}
             .get(MAPL_SUB_EMB, "")) if MAPL else " | ResBM link")
       + (f" | STOP_AT {STOP_AT}" if STOP_AT else "")
       + (f" | FRESCO alpha {FRESCO_ALPHA:g} on GPUs {FRESCO_GPUS} (stride {FRESCO_STRIDE}, {FRESCO_ITERS} iters)"
          + (f", block matrices on AdamW lr {FRESCO_ADAM_LR:g}" if FRESCO_ADAM else "") if FRESCO else "")
       + (f" | ANVIL instead of Muon (engage {ANVIL_ENGAGE})" if ANVIL else "")
       + (f" | FWD_ONLY {FWD_ONLY}: links 0-{FWD_ONLY - 1} forward-only, GPUs 0-{FWD_ONLY - 1} local loss"
          f" (head on {LOCAL_HEAD}, rank-{MAPL_RANK}, tied to the anchor table), send-ahead {FWD_SEND_AHEAD}" if FWD_ONLY else "")
       + (f" | DOC_MASK ({'flex' if DOC_IMPL == 'flex' or (DOC_IMPL == 'auto' and HAVE_FLEX and device.type == 'cuda') else 'sdpa'})"
          + (f" window {DOC_WINDOW}" if DOC_WINDOW else "") + (" + previous row" if PREV_ROW else "") if DOC_MASK else ""), console=True)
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
schedule = (ScheduleOverlapped if OVERLAP else Schedule1F1B)(stage, n_microbatches=n_microbatches,
                        loss_fn=lambda out, tgt: out,
                        scale_grads=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 3000
    train_steps = int(os.environ.get("TRAIN_STEPS", train_steps))

    # SEED: every run starts from the same weights (each GPU its own stream), so runs differ only by their setting
    SEED = int(os.environ.get("SEED", "1234"))
    torch.manual_seed(SEED + 1000 * rank)
    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name and not (REZERO and name.startswith("block.") and name.endswith(("attn.proj.weight", "mlp.proj.weight"))):
                w.zero_()
            elif "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        elif name.endswith(("anchor_table", "hint_amt_in", "hint_amt_last", "hint_amt_head")) or "mapl_" in name \
                or name.startswith("ve_W"):
            w.zero_()
        elif name.endswith("local_W"):                   # FWD_ONLY z head: random 32 -> r map (the table starts at 0)
            w.normal_(std=w.size(0) ** -0.5)
        elif name.endswith("head_anchor_gain"):
            w.fill_(1.0)
        elif name.endswith(("rz_attn", "rz_mlp")):
            w.zero_()                                    # REZERO: every branch starts switched off
        elif name in ("copy_wq", "copy_wk"):             # COPY: one random projection, shared by q and k (below)
            if name == "copy_wq":                        # own generator: the global stream (other inits) is unchanged
                w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(SEED + 4242)) * w.size(0) ** -0.5)
            else:
                w.zero_()
        elif name in ("copy_gate_w", "copy_gate_m", "copy_gate_s"):
            w.zero_()
        elif name == "copy_gate_b":
            w.fill_(COPY_GATE_INIT)
        elif name == "copy_log_theta":
            w.fill_(float(torch.tensor(COPY_THETA).log()))
        else:
            raise Exception(f"Uninitialized parameter: {name}")
    if COPY and stage_mod.is_last:           # q and k start as the same projection: score = cosine of projected states
        stage_mod.copy_wk.data.copy_(stage_mod.copy_wq.data)
    if not stage_mod.is_last and not MAPL:   # identity shortcut: at init the first RESBM channels pass unchanged
        stage_mod.link_out.enc2.weight.data.zero_()
        stage_mod.link_out.enc2.bias.data.zero_()

    # create the optimizer(s): stage-conditional groups
    adamw_groups = []
    if stage_mod.is_first:
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.7))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.004))
        if stage_mod.head_in is not None:   # HEAD_RANK
            adamw_groups.append(dict(params=[stage_mod.head_in.weight], lr=HEAD_IN_LR))
    _hint_params = [p for n, p in stage_mod.named_parameters() if n.startswith("hint_amt")]
    _copy_params = [p for n, p in stage_mod.named_parameters() if n.startswith("copy_")]
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters()
                                     if p.ndim < 2 and not any(p is q for q in _hint_params + _copy_params)], lr=0.015))
    if _copy_params:   # COPY (GPU 7): Wq, Wk, gate vector at COPY_LR; gate bias, max-cos weight, log theta at COPY_SCALAR_LR
        adamw_groups.append(dict(params=[stage_mod.copy_wq, stage_mod.copy_wk, stage_mod.copy_gate_w], lr=COPY_LR))
        adamw_groups.append(dict(params=[stage_mod.copy_gate_b, stage_mod.copy_gate_m, stage_mod.copy_log_theta]
                                 + ([stage_mod.copy_gate_s] if COPY_SENT else []), lr=COPY_SCALAR_LR))
    if _hint_params:
        adamw_groups.append(dict(params=_hint_params, lr=HINT_LR))
    if not stage_mod.is_first and RESBM_LANCHOR and not MAPL:
        adamw_groups.append(dict(params=[stage_mod.link_in.anchor_table], lr=0.3))
    if MAPL:
        adamw_groups.append(dict(params=[stage_mod.mapl_table], lr=MAPL_A_LR))
        if stage_mod.local_W is not None:
            adamw_groups.append(dict(params=[stage_mod.local_W], lr=LOCAL_W_LR))
        if stage_mod.mapl_D is not None:
            adamw_groups.append(dict(params=[stage_mod.mapl_D], lr=MAPL_SEND_LR))
        if stage_mod.mapl_E is not None:
            adamw_groups.append(dict(params=[stage_mod.mapl_E], lr=MAPL_RECV_LR))
        if stage_mod.ve_W is not None:
            adamw_groups.append(dict(params=[stage_mod.ve_W], lr=VE_LR))
    _fr_adam = FRESCO and FRESCO_ADAM and rank in FRESCO_GPUS
    _block_mats = [p for p in stage_mod.block.parameters() if p.ndim >= 2]
    if _fr_adam:   # FRESCO_ADAM: block matrices on AdamW here
        adamw_groups.append(dict(params=_block_mats, lr=FRESCO_ADAM_LR))
        _block_mats = []
    optimizer1 = AdamW(adamw_groups, betas=(ADAM_B1, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    _link_mats = [] if MAPL else (
        ([p for p in stage_mod.link_out.parameters() if p.ndim >= 2] if not stage_mod.is_last else [])
        + ([p for n, p in stage_mod.link_in.named_parameters() if p.ndim >= 2 and n != "anchor_table"]
           if not stage_mod.is_first else []))
    _S = world_size
    # MUON_MU_STALE: this GPU's momentum, by its window W = S-1-s (GPU 0: MUON_MU_STALE ... GPU 7: MUON_MU)
    _mu_w = (_S - 1 - rank) / (_S - 1) if OVERLAP else 0.0
    _mu_gpu = MUON_MU + (float(MUON_MU_STALE) - MUON_MU) * _mu_w if MUON_MU_STALE else MUON_MU
    optimizer2 = (Muon(_block_mats + _link_mats, lr=0.025, weight_decay=0.05, mu=_mu_gpu)
                  if (_block_mats + _link_mats) else None)
    optimizers = [o for o in (optimizer1, optimizer2) if o is not None]
    for group in (optimizer2.param_groups if optimizer2 is not None else []):
        group["target_mu"] = group["mu"]
    # EF_CORR: this GPU's average staleness (same rule as ScheduleOverlapped: stage s keeps S-1-s microbatches
    # in flight, so microbatch j runs before the latest (S-s-2-j)//M + 1 updates have been applied, if >= 0)
    _stale = (sum(((_S - rank - 2 - j) // n_microbatches + 1) if (_S - rank - 2 - j) >= 0 else 0
                  for j in range(n_microbatches)) / n_microbatches) if OVERLAP else 0.0
    if EF_MODE == "paper":   # one lambda everywhere a stale gradient exists (PipeDream-2BW: every stage delay 1)
        _ef_beta = EF_SCALE if (EF_CORR and _stale > 0) else 0.0
    else:
        _ef_beta = EF_SCALE * _stale if EF_CORR else 0.0
    _ef_groups = {"all": optimizers, "muon": [o for o in (optimizer2,) if o is not None], "adamw": [optimizer1]}[EF_GROUPS]
    _ef_params = [p for o in _ef_groups for g in o.param_groups for p in g["params"]] if _ef_beta > 0 else []
    _ef_prev = [torch.zeros_like(p, dtype=torch.float32) for p in _ef_params]
    _ef_steps = [0]          # optimizer steps done (EF_MODE=paper: the first one is plain)
    _ef_all = torch.tensor([_ef_beta, _mu_gpu], device=device)
    _ef_list = [torch.zeros_like(_ef_all) for _ in range(world_size)]
    dist.all_gather(_ef_list, _ef_all)
    print0(f"EF_CORR: {'on' if EF_CORR and OVERLAP else 'off'} (mode {EF_MODE}, groups {EF_GROUPS}) | beta per GPU "
           + " ".join(f"{t[0].item():.2f}" for t in _ef_list) + " | Muon momentum per GPU "
           + " ".join(f"{t[1].item():.3f}" for t in _ef_list)
           + (f" (warmup from {MUON_MU_WARM_FROM:g} over {MUON_MU_WARM} steps)" if MUON_MU_WARM else "")
           + f" | AdamW beta1 {ADAM_B1:g}", console=True)
    _lr_desc = "; ".join(f"{type(o).__name__} lr {g['lr']:g} ({sum(p.numel() for p in g['params']):,} params)"
                         for o in optimizers for g in o.param_groups)
    if stage_mod.is_first or stage_mod.is_last:   # learning rates per group, GPU 0 and GPU 7 (the others match GPU 1-6)
        print(f"OPTIM rank {rank}: {_lr_desc}", flush=True)
        if stage_mod.is_first:
            print0(f"OPTIM rank 0: {_lr_desc}")
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    _pending = {}     # step -> (inputs, targets), added to the hint tables when that step's update is done
    _wavg = [p.detach().float().clone() for p in stage_mod.parameters()] if WEIGHT_AVG else None

    def _fused_check(batch):
        inp, tgt = batch
        R = 32
        tok, y = inp[:R], tgt[:R]
        H = stage_mod.hints.lookup(tok) if stage_mod.hints is not None else None
        ct = (tok,) if COPY else ()
        lt = (tok if DOC_MASK else None, tok if VALUE_EMB else None)
        g0 = torch.Generator(device=device).manual_seed(1234)
        x0 = torch.randn(R, tok.shape[1], stage_mod.norm2.gains.numel(), device=device, generator=g0).bfloat16()
        named = [(n, p) for n, p in stage_mod.named_parameters() if p.requires_grad]

        def run(fused):
            x = x0.clone().requires_grad_()
            h = stage_mod._layer_loop(x, *lt)
            if fused:
                L = stage_mod.fused_head_loss(h, y, H, *ct)
            else:
                n = HEAD_CHUNKS if HEAD_CHUNKS > 1 and R % HEAD_CHUNKS == 0 else 1
                cut = lambda t: t.chunk(n, 0) if torch.is_tensor(t) and t.ndim > 0 and t.shape[0] == R else [t] * n
                Hs = [list(zip(*[cut(t) for t in hh])) for hh in H] if H is not None else None
                L = 0
                for c, (xc, tc) in enumerate(zip(h.chunk(n, 0), y.chunk(n, 0))):
                    Hc = [hh[c] for hh in Hs] if Hs is not None else None
                    kc = tuple(c_.chunk(n, 0)[c] for c_ in ct)
                    L = L + checkpoint(stage_mod.head_loss, xc, tc, Hc, *kc, use_reentrant=False)
            gs = torch.autograd.grad(L, [x] + [p for _, p in named], allow_unused=True)
            return L.detach().float(), gs

        with torch.enable_grad():
            La, ga = run(False)
            Lb, gb = run(True)
        rel = lambda a, b: ((a.float() - b.float()).norm() / a.float().norm().clamp_min(1e-30)).item()
        worst = (0.0, "-")
        rows = []
        for (n_, _), a, b in zip(named, ga[1:], gb[1:]):
            if a is None and b is None:
                continue
            a = torch.zeros_like(b) if a is None else a
            b = torch.zeros_like(a) if b is None else b
            r = rel(a, b)
            worst = max(worst, (r, n_))
            if any(k_ in n_ for k_ in ("proj.weight", "proj.bias", "hint_amt_head", "copy_gate_w", "norm2")):
                rows.append(f"{n_.split('.')[-2] + '.' + n_.split('.')[-1] if '.' in n_ else n_} {r:.1e}")
        print(f"FUSEDCHECK step:{FUSED_CHECK} rows:{R} | loss old {La.item():.4f} new {Lb.item():.4f} "
              f"(rel {abs(La - Lb).item() / abs(La).item():.1e}) | grad into GPU 7 layers (-> GPU 6) rel {rel(ga[0], gb[0]):.1e} "
              f"| worst param {worst[1]} {worst[0]:.1e} | " + ", ".join(rows), flush=True)

    _learn = {}

    def on_step_end(k):
        if k == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        if stage_mod.is_last and WAN_MODE == "off":   # training loss of this step (all 512 sequences)
            print(f"TRAIN step:{k + 1} loss:{stage_mod.loss_acc.item() / batch_size:.4f} lr_factor:{_lr_factor(k):.3f}",
                  flush=True)
        if stage_mod.local and WAN_MODE == "off" and ((k + 1) % 25 == 0 or k < 5):   # FWD_ONLY: each local head
            print(f"LOCAL step:{k + 1} gpu:{rank} loss:{stage_mod.loss_acc.item() / (batch_size - batch_size // 1024):.4f}",
                  flush=True)
        stage_mod.loss_acc.zero_()
        set_hparams(k)
        if MUON_MU_WARM > 0:   # momentum warmup (Muon only)
            fw = min(1.0, k / MUON_MU_WARM)
            for group in (optimizer2.param_groups if optimizer2 is not None else []):
                group["mu"] = MUON_MU_WARM_FROM + (group["target_mu"] - MUON_MU_WARM_FROM) * fw
        _ef_before = [p.detach().float().clone() for p in _ef_params]
        # measured at steps 99 -> 100 of every 125, so even the GPUs whose backward lags behind (NOFLUSH) are done
        # before the next validation prints it. Two groups: the layer's matrices (Muon/ANVIL) and the rest
        # (anchor tables and other AdamW matrices under 2^25 entries; the embedding and head are skipped).
        _dl = DIAG_LEARN and (k + 1) % 125 in (99, 100)
        if _dl:
            _blk = [p for p in stage_mod.block.parameters() if p.ndim >= 2 and p.grad is not None]
            _ids = {id(p) for p in _blk}
            _oth = [p for p in stage_mod.parameters() if p.ndim >= 2 and p.grad is not None and p.numel() < 2**25
                    and id(p) not in _ids]
            _mats = _blk + _oth
            _gs = [torch.cat([p.grad.detach().float().reshape(-1) for p in grp]) if grp else None
                   for grp in (_blk, _oth)]
            if (k + 1) % 125 == 99:
                _learn["prev"] = _gs
            else:
                _w0 = [p.detach().float().clone() for p in _mats]
        with _rf("S:optimizer_step"):
            _fr_old = fresco_snapshot() if (FRESCO and rank in FRESCO_GPUS) else None
            for opt in optimizers:
                opt.step()
            if _fr_old is not None:      # FRESCO: keep the in-flight microbatches' layer (almost) unchanged
                _n = fresco_project(_fr_old, [c for (_s, _m, c) in schedule._inflight])
                if k < 3 or (k + 1) % 500 == 0:
                    print(f"FRESCO step:{k + 1} gpu:{rank} in-flight {len(schedule._inflight)} bases {_n}", flush=True)
        if _dl and (k + 1) % 125 == 100 and "prev" in _learn:
            with torch.no_grad():
                gp = _learn.pop("prev")
                v = []
                for j, grp in enumerate((_blk, _oth)):
                    if not grp:
                        v += [torch.zeros((), device=device)] * 3
                        continue
                    w0 = _w0[:len(_blk)] if j == 0 else _w0[len(_blk):]
                    dw = sum(((p.detach().float() - w) ** 2).sum() for p, w in zip(grp, w0)).sqrt()
                    wn = sum((w ** 2).sum() for w in w0).sqrt()
                    v += [_gs[j].norm(), F.cosine_similarity(_gs[j], gp[j], dim=0), dw / wn.clamp_min(1e-12)]
                _learn["v"] = torch.stack(v + [torch.ones((), device=device)])
            del _w0
        if _ef_params:   # EF_CORR: x <- x_new + beta * (move_t - move_{t-1})
            _ef_on = not (EF_MODE == "paper" and _ef_steps[0] == 0)   # paper: the first update is the plain one
            with torch.no_grad():
                for p, b, prev in zip(_ef_params, _ef_before, _ef_prev):
                    d = p.detach().float() - b
                    if _ef_on:
                        p.copy_((p.detach().float() + _ef_beta * (d - prev)).to(p.dtype))
                    prev.copy_(d)
            _ef_steps[0] += 1
        stage_mod.zero_grad(set_to_none=True)
        if _wavg is not None:
            with torch.no_grad():
                for a, p in zip(_wavg, stage_mod.parameters()):
                    a.lerp_(p.detach().float(), 1 - WEIGHT_AVG)
        batch = _pending.pop(k, None)
        if FUSED_CHECK and k + 1 == FUSED_CHECK and stage_mod.is_last and batch is not None:
            _fused_check(batch)
        if stage_mod.hints is not None and batch is not None:   # only now does this batch join the tables
            with _rf("S:hint_insert"):
                stage_mod.hints.insert(*batch)

    def swap_in_average():   # validation reads (1 - blend) * weights + blend * average
        if _wavg is None:
            return None
        with torch.no_grad():
            saved = [p.detach().clone() for p in stage_mod.parameters()]
            for a, p in zip(_wavg, stage_mod.parameters()):
                p.copy_(((1 - WEIGHT_AVG_BLEND) * p.float() + WEIGHT_AVG_BLEND * a).to(p.dtype))
        return saved

    def swap_back(saved):
        if saved is not None:
            with torch.no_grad():
                for b, p in zip(saved, stage_mod.parameters()):
                    p.copy_(b)

    def _diagnostics(step):
        """One DIAG line per validation (clock is stopped here): peak GPU memory of every stage, and on GPU 7
        how many validation positions get a hint (per n), how often the hint is right, and the learned trust."""
        nn_ = len(HINT_NS)
        d = torch.zeros(2 + 3 * nn_, device=device)
        d[0] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        if stage_mod.hints is not None:
            d[1] = sum((t != 0).float().mean() for t in stage_mod.hints.t.values()) / nn_ * 100
        if stage_mod.is_last and stage_mod.hints is not None:
            with torch.no_grad():
                H = stage_mod.hints.lookup(val_inputs[:mbs])
                y = val_targets[:mbs]
                for j, (tok, b, ok) in enumerate(H):
                    d[2 + j] = ok.float().mean() * 100
                    d[2 + nn_ + j] = ((tok == y) & ok).float().sum() / ok.float().sum().clamp_min(1) * 100
                    d[2 + 2 * nn_ + j] = stage_mod.hint_amt_head[j * _HINT_NB:(j + 1) * _HINT_NB].mean()
        if COPY:   # COPY: what the validation pass just accumulated on GPU 7 (zeros elsewhere)
            cs = torch.zeros(17, device=device)
            if stage_mod.is_last:
                cs[:5] = stage_mod.copy_stats[:5]
                cs[8:16] = stage_mod.copy_stats[5:]
                cs[5:8] = torch.cat([stage_mod.copy_log_theta.detach().exp(), stage_mod.copy_gate_b.detach(),
                                    stage_mod.copy_gate_m.detach()]).float()
                if COPY_SENT:
                    cs[16] = stage_mod.copy_gate_s.detach().float().reshape(())
                stage_mod.copy_stats.zero_()
            d = torch.cat([d, cs.to(d.device)])
        if RANK_DIAG and step > 0:
            with torch.no_grad():
                rs = torch.cat([_rank_stats(_RANK["x"], _RANK["xW"]), _rank_stats(_RANK["g"], _RANK["gW"])])
            _RANK.update(on=False, x=None, xW=None, g=None, gW=None, hooked=False)
            all_r = [torch.zeros_like(rs) for _ in range(world_size)]
            dist.all_gather(all_r, rs)
            ks = "/".join(str(k) for k in _RANK_KS)
            for leg, off, lab in (("fwd activation", 0, lambda r: f"{r}>{r + 1}"),
                                  ("bwd gradient", 11, lambda r: f"{r - 1}<{r}")):
                for r_ in range(world_size):
                    v = all_r[r_][off:off + 11]
                    if v[0].item() != v[0].item():   # nan: this GPU has no such link side
                        continue
                    print0(f"RANK step:{step} {leg} link {lab(r_)} | dirs for 90% {int(v[0].item())} 99% "
                           f"{int(v[1].item())} | eff rank {v[2].item():.0f} | best k={ks} keep "
                           + "/".join(f"{v[3 + j].item():.1f}" for j in range(len(_RANK_KS)))
                           + f" % | squeeze in use keeps {v[9].item():.1f}% | same-for-all-tokens part "
                           f"{v[10].item():.1f}%", console=True)
        if DIAG_LEARN:
            lv = _learn.pop("v", torch.zeros(7, device=device)).to(device)
            all_l = [torch.zeros_like(lv) for _ in range(world_size)]
            dist.all_gather(all_l, lv)
            for j, nm in enumerate(("layer matrices", "anchor/other matrices")):
                print0(f"LEARN step:{step} {nm} | per GPU 0..{world_size - 1} (steps 99->100 of this window"
                       + (", '-' = not measured" if any(v[6] == 0 for v in all_l) else "") + ") | grad cos "
                       + " ".join(f"{v[3 * j + 1].item():+.3f}" if v[6] > 0 else "-" for v in all_l)
                       + " | grad norm " + " ".join(f"{v[3 * j].item():.3g}" if v[6] > 0 else "-" for v in all_l)
                       + " | weight move % " + " ".join(f"{100 * v[3 * j + 2].item():.3f}" if v[6] > 0 else "-"
                                                        for v in all_l), console=True)
        allv = [torch.zeros_like(d) for _ in range(world_size)]
        dist.all_gather(allv, d)
        last = allv[-1]
        print0(f"DIAG step:{step} | peak GPU memory GB per stage " + " ".join(f"{v[0].item():.1f}" for v in allv)
               + f" | hint table fill % GPU0 {allv[0][1].item():.0f} GPU7 {last[1].item():.0f}"
               + f" | val positions with a hint % (n={HINT_NS}) " + " ".join(f"{last[2 + j].item():.1f}" for j in range(nn_))
               + " | hint right % " + " ".join(f"{last[2 + nn_ + j].item():.0f}" for j in range(nn_))
               + " | mean logit bonus " + " ".join(f"{last[2 + 2 * nn_ + j].item():+.2f}" for j in range(nn_)),
               console=True)
        if COPY:
            n_, lam_, has_, top_, inc_, th_, gb_, gm_ = (last[2 + 3 * nn_ + j].item() for j in range(8))
            print0(f"DIAG step:{step} | copy: mean lambda {lam_ / max(n_, 1):.4f} | val positions with a cache % "
                   f"{100 * has_ / max(n_, 1):.1f} | cache top-1 right % {100 * top_ / max(has_, 1):.1f}"
                   f" | target in cache % {100 * inc_ / max(has_, 1):.1f}"
                   + f" | theta {th_:.2f} gate bias {gb_:+.2f} max-cos weight {gm_:+.2f}"
                   + (f" sentinel weight {last[2 + 3 * nn_ + 16].item():+.3f}" if COPY_SENT else ""),
                   console=True)
            nb_, nm_, ne_, nbe_, nme_ = (last[2 + 3 * nn_ + 8 + j].item() for j in range(5))
            print0(f"DIAG step:{step} | copy value: val nll before copy {nb_ / max(n_, 1):.4f} after {nm_ / max(n_, 1):.4f}"
                   f" (copy saves {(nb_ - nm_) / max(n_, 1):.4f} nats/token) | first 64 positions of rows continuing a"
                   f" document: {100 * ne_ / max(n_, 1):.1f}% of tokens, nll {nme_ / max(ne_, 1):.4f} vs"
                   f" {(nm_ - nme_) / max(n_ - ne_, 1):.4f} elsewhere, {100 * nme_ / max(nm_, 1e-9):.1f}% of total loss,"
                   f" excess {(nme_ - ne_ * (nm_ - nme_) / max(n_ - ne_, 1)) / max(n_, 1):.4f} nats/token",
                   console=True)
            ni_, nbi_, nmi_ = (last[2 + 3 * nn_ + 13 + j].item() for j in range(3))
            print0(f"DIAG step:{step} | loss split: target seen earlier in the document {100 * ni_ / max(n_, 1):.1f}% of"
                   f" tokens, nll {nmi_ / max(ni_, 1):.4f} (before copy {nbi_ / max(ni_, 1):.4f}) | target not seen"
                   f" {100 * (n_ - ni_) / max(n_, 1):.1f}%, nll {(nm_ - nmi_) / max(n_ - ni_, 1):.4f}"
                   f" (before copy {(nb_ - nbi_) / max(n_ - ni_, 1):.4f})", console=True)
        if LINK_DIAG:
            ls = torch.full((14,), float("nan"), device=device)
            for j, b in enumerate((False, True)):
                a = _LINKSTAT[b]
                if a is not None and a[0] > 0:
                    ls[7 * j:7 * j + 7] = (a[1:] / a[0]).to(device)
                _LINKSTAT[b] = None
            alls = [torch.zeros_like(ls) for _ in range(world_size)]
            dist.all_gather(alls, ls)
            names = ["biggest 20% of tokens carry this share of the signal",
                     "token size p90/p10", "kurtosis (bell curve = 3)", "% of codes that round to 0",
                     "error % now (all 4-bit)", "error % if smaller half at 3-bit",
                     "error % if smaller half at 2-bit"]
            for j, leg in enumerate(("fwd", "bwd")):
                for i, nm in enumerate(names):
                    vals = [f"{(f'{r}>{r + 1}' if leg == 'fwd' else f'{r - 1}<{r}')} {alls[r][7 * j + i].item():.3g}"
                            for r in range(world_size) if alls[r][7 * j + i].item() == alls[r][7 * j + i].item()]
                    if vals:
                        print0(f"LINKDIAG step:{step} {leg} {nm} | " + "  ".join(vals), console=True)

    # learning rate schedule: stable then decay. COOLDOWN_FRAC = share of training spent decaying (default 0.5)
    COOLDOWN_FRAC = float(os.environ.get("COOLDOWN_FRAC", "0.5"))
    # WARMUP_STEPS=n: every learning rate (AdamW and Muon) rises in a straight line from 1/n to full over the first
    # n steps, then the stable-then-decay schedule as usual. 0 = no warmup (as the baseline).
    WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", "0"))
    print0(f"COOLDOWN_FRAC: {COOLDOWN_FRAC:g} (lr constant until step {round((1 - COOLDOWN_FRAC) * train_steps)})"
           + (f" | WARMUP_STEPS: {WARMUP_STEPS} (lr rises from 1/{WARMUP_STEPS} to full)" if WARMUP_STEPS else ""), console=True)
    def _lr_factor(step):    # the schedule's learning-rate multiplier at this step (for the TRAIN lines)
        progress = step / train_steps
        f = 1.0 if progress < 1 - COOLDOWN_FRAC else (1 - progress) / COOLDOWN_FRAC
        return f * min(1.0, (step + 1) / WARMUP_STEPS) if WARMUP_STEPS > 0 else f

    def set_hparams(step, cooldown_frac=COOLDOWN_FRAC):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        if WARMUP_STEPS > 0:
            eta *= min(1.0, (step + 1) / WARMUP_STEPS)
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
    _PROF = {}

    def _prof_start():
        torch.cuda.synchronize()
        p = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA], record_shapes=True)
        p.__enter__()
        _PROF.update(p=p, t=time.perf_counter())

    def _prof_stop():
        torch.cuda.synchronize()
        wall = time.perf_counter() - _PROF["t"]
        p = _PROF.pop("p")
        p.__exit__(None, None, None)
        _prof_report(p, wall)

    def _prof_report(p, wall):
        dev = lambda e, own: next((v for v in ((getattr(e, n, None) for n in
                                   (("self_device_time_total", "self_cuda_time_total") if own else
                                    ("device_time_total", "cuda_time_total")))) if v is not None), 0.0)
        S = PROF_STEPS
        V = 50304
        chunks = (512 // mbs) * max(HEAD_CHUNKS, 1)     # head_loss calls per step (forward)
        # 1) GPU busy time from the raw kernel events (NCCL kernels sit waiting on the wire: counted apart)
        busy = nccl = 0.0
        for e in p.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                d = e.time_range.elapsed_us()
                if e.name.startswith("##"):     # compiled-graph ranges on the GPU timeline: not kernels
                    continue
                if "nccl" in e.name.lower():
                    nccl += d
                else:
                    busy += d
        # 2) matmuls by input shape (leaf aten ops only, so nothing is counted twice)
        cat = collections.OrderedDict([("vocab projection: mm/addmm with a 50304 dim", [0.0, 0]),
                                       ("copy cache + other bmm", [0.0, 0]),
                                       ("other mm/addmm (layers, link, local heads)", [0.0, 0])])
        for e in p.key_averages(group_by_input_shape=True):
            if e.key not in ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm"):
                continue
            dims = [d for sh in (e.input_shapes or []) for d in (sh or [])]
            k = (0 if V in dims else (1 if "bmm" in e.key else 2))
            c = list(cat.values())[k]
            c[0] += dev(e, False); c[1] += e.count
        L = []
        w = L.append
        w(f"PROFILE gpu {rank}: {S} training steps from step {PROF_FROM}, WAN_MODE={WAN_MODE}, MBS={mbs}, "
          f"HEAD_CHUNKS={HEAD_CHUNKS}, HINTS={HINTS}, COPY={COPY}, BLOCK_LOOP={BLOCK_LOOP}, LOOPS={LOOPS}")
        w(f"wall time per step (profiler on, a bit slower than real): {wall / S * 1000:8.1f} ms")
        w(f"GPU kernel time per step (no NCCL):                    {busy / S / 1000:8.1f} ms"
          f"   -> GPU busy {100 * busy / 1e6 / wall:5.1f}% of wall time")
        w(f"NCCL kernel time per step (mostly waiting on the wire): {nccl / S / 1000:8.1f} ms")
        w("")
        w("matmuls (GPU time per step, calls per step):")
        for name, (t, n) in cat.items():
            w(f"  {name:48s} {t / S / 1000:8.1f} ms  {n / S:7.1f} calls  ({100 * t / max(busy, 1):4.1f}% of kernel time)")
        nv = list(cat.values())[0][1] / S
        w(f"  head_loss chunks per step: {chunks}. Vocab matmul calls per chunk: {nv / max(chunks, 1):.2f}"
          f"  (3 = forward + 2 backward, no recompute; 4 = the forward projection runs again in backward)")
        w("")
        w("schedule labels (CPU wall time per step; forward/backward include the simulated WAN sleep):")
        for e in sorted((e for e in p.key_averages() if e.key[:2] in ("S:", "W:")), key=lambda e: -e.cpu_time_total):
            w(f"  {e.key:52s} {e.cpu_time_total / S / 1000:8.1f} ms  {e.count / S:6.1f} calls")
        w("")
        w("top 30 GPU kernels by own GPU time per step:")
        kern = sorted((e for e in p.key_averages() if dev(e, True) > 0 and e.self_cpu_time_total == 0
                       and not e.key.startswith(("aten::", "S:", "W:", "##"))),
                      key=lambda e: -dev(e, True))[:30]
        for e in kern:
            w(f"  {dev(e, True) / S / 1000:8.2f} ms  {e.count / S:7.1f}x  {100 * dev(e, True) / max(busy, 1):4.1f}%  {e.key[:110]}")
        txt = "\n".join(L) + "\n"
        open(f"prof_gpu{rank}_summary.txt", "w").write(txt)
        try:
            tab = p.key_averages(group_by_input_shape=True).table(sort_by="self_device_time_total", row_limit=80)
        except Exception:
            tab = p.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=80)
        open(f"prof_gpu{rank}_ops.txt", "w").write(tab)
        p.export_chrome_trace(f"prof_gpu{rank}_trace.json")
        print(txt, flush=True)

    for step in range(train_steps + 1):

        # --------------- VALIDATION SECTION -----------------
        # ===== FROZEN: val cadence + clock stop — do not edit between these markers =====
        val_step_freq = 10 if WAN_MODE == "on" else (25 if step / train_steps < 0.9 else 25)
        if step == train_steps or step % val_step_freq == 0:
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            simulating = False  # clock is stopped: run val at full link speed
            # ===== END FROZEN =====
            _LINKSTAT["on"] = False                    # LINK_DIAG: never measure the val passes
            val_loss = torch.zeros((), device=device)
            _saved = swap_in_average()
            with torch.no_grad():
                assert val_tokens % batch_size == 0
                for i in range(val_tokens // batch_size):
                    sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                    if stage_mod.is_first:
                        schedule.eval(val_inputs[sl])
                    elif stage_mod.is_last:
                        losses = []  # filled with the per-microbatch losses
                        schedule.eval(target=val_targets[sl], losses=losses,
                                      targets=val_targets[sl], tokens=val_inputs[sl], return_outputs=False)
                        val_loss += sum(l.float() for l in losses)
                    else:
                        schedule.eval(tokens=val_inputs[sl])
            if DIAG_SWAP and step > 0 and (step % DIAG_SWAP == 0 or step == train_steps):
                _cs_keep = stage_mod.copy_stats.clone() if COPY and stage_mod.is_last else None
                nb_ = min(DIAG_SWAP_BATCHES, val_tokens // batch_size)
                res = []
                # Keep diagnostic randomness local to this evaluation on this rank.
                with torch.no_grad(), torch.random.fork_rng(devices=[device.index]):
                    _wide = [a for a in range(1, world_size) if link_width(a - 1) > RESBM]
                    _passes = ([(-1, "base")] + [(a, m) for a in range(1, world_size) for m in ("swap", "zero")]
                               + [(a, "upper_off") for a in _wide] + ([(-1, "window")] if DOC_MASK else [])
                               + ([(a, "noanchor") for a in range(world_size)] if MAPL else [])
                               + _feature_passes())
                    for at, mode in _passes:
                        _SWAP.update(at=at, mode=mode, frac=torch.zeros(2, device=device) if mode == "swap" else None,
                                     window=DIAG_WINDOW if mode == "window" else 0)
                        _anc_keep = None
                        if mode == "noanchor" and at == rank and getattr(stage_mod, "mapl_table", None) is not None:
                            _anc_keep = stage_mod.mapl_table.detach().clone()
                            stage_mod.mapl_table.data.zero_()
                        _feat_keep = _feature_off(stage_mod, mode) if mode.startswith("off_") else []
                        torch.random.default_generator.manual_seed(1234)
                        torch.cuda.manual_seed(1234)
                        _cs0 = stage_mod.copy_stats.clone() if COPY and stage_mod.is_last else None
                        l_ = torch.zeros((), device=device)
                        for i in range(nb_):
                            sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                            if stage_mod.is_first:
                                schedule.eval(val_inputs[sl])
                            elif stage_mod.is_last:
                                losses = []
                                schedule.eval(target=val_targets[sl], losses=losses,
                                              targets=val_targets[sl], tokens=val_inputs[sl], return_outputs=False)
                                l_ += sum(l.float() for l in losses)
                            else:
                                schedule.eval(tokens=val_inputs[sl])
                        l_ = l_ / (nb_ * batch_size)
                        dist.broadcast(l_, src=world_size - 1)
                        f_ = _SWAP["frac"] if _SWAP["frac"] is not None else torch.zeros(2, device=device)
                        dist.all_reduce(f_)
                        # loss split for this pass: targets seen earlier in the document vs not seen (GPU 7 counts)
                        sp_ = torch.full((2,), float("nan"), device=device)
                        if _cs0 is not None:
                            dc_ = stage_mod.copy_stats - _cs0
                            n_all, n_seen = dc_[0], dc_[10]
                            sp_[0] = dc_[12] / n_seen.clamp_min(1)
                            sp_[1] = (dc_[6] - dc_[12]) / (n_all - n_seen).clamp_min(1)
                        dist.broadcast(sp_, src=world_size - 1)
                        res.append((at, mode, l_.item(), (f_[0] / f_[1].clamp_min(1)).item(),
                                    sp_[0].item(), sp_[1].item()))
                        if _anc_keep is not None:
                            stage_mod.mapl_table.data.copy_(_anc_keep)
                        with torch.no_grad():
                            for p_, keep_ in _feat_keep:
                                p_.data.copy_(keep_)
                _SWAP.update(at=-1, mode="", frac=None, window=0)   # window back to normal before training resumes
                if _cs_keep is not None:
                    stage_mod.copy_stats.copy_(_cs_keep)
                base = res[0][2]
                def _sp(r):   # change on seen-earlier / not-seen targets vs the base pass
                    b_ = res[0]
                    if r[4] != r[4]:
                        return ""
                    return f" [seen {r[4] - b_[4]:+.4f} | not seen {r[5] - b_[5]:+.4f}]"
                print0(f"SWAP step:{step} | val loss on {nb_} batches {base:.4f} | link k->k+1: loss change if the "
                       f"message is swapped with another same-token one (% positions swapped) / removed"
                       + (f" | base nll seen-earlier targets {res[0][4]:.4f}, not-seen {res[0][5]:.4f}; [ ] = change"
                          f" on each group" if res[0][4] == res[0][4] else ""), console=True)
                for r in res:
                    if r[1] == "window":
                        print0(f"SWAP step:{step} | attention window {DIAG_WINDOW} (copy cache unchanged): "
                               f"{r[2] - base:+.4f}" + _sp(r), console=True)
                    if r[1] == "upper_off":
                        print0(f"SWAP step:{step} | link GPU {r[0] - 1}->{r[0]}: only the first {RESBM} of "
                               f"{link_width(r[0] - 1)} numbers kept: {r[2] - base:+.4f}" + _sp(r), console=True)
                    if r[1] == "noanchor":
                        print0(f"SWAP step:{step} | GPU {r[0]} anchor table set to zero: loss {r[2] - base:+.4f}" + _sp(r),
                               console=True)
                    if r[1].startswith("off_"):
                        where = {"copy": "copy (GPU 7)", "head_anchor": "head anchor (GPU 7)",
                                 "hints_all": "all hints (GPU 0 + GPU 7)", "hint_in": "hints at input (GPU 0)",
                                 "hint_last": "hints before last layer (GPU 7)",
                                 "hint_head": "hint bonus on output scores (GPU 7)"}.get(r[1][4:], r[1][4:])
                        if r[1].startswith("off_hint_n"):
                            where = f"hint n={r[1][10:]} only, all places"
                        print0(f"SWAP step:{step} | FEATURE off: {where}: loss {r[2] - base:+.4f}" + _sp(r), console=True)
                for a in range(1, world_size):
                    sw = [r for r in res if r[0] == a and r[1] == "swap"][0]
                    ze = [r for r in res if r[0] == a and r[1] == "zero"][0]
                    print0(f"SWAP step:{step} | link GPU {a - 1}->{a}: swap {sw[2] - base:+.4f} ({100 * sw[3]:.0f}%) "
                           f"| zero {ze[2] - base:+.4f} | context share {(sw[2] - base) / max(ze[2] - base, 1e-6):.2f}"
                           + " | swap" + _sp(sw) + " zero" + _sp(ze),
                           console=True)
            swap_back(_saved)
            _diagnostics(step)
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
            if WAN_MODE == "off" and step > 0:   # SCORE: what this check would mean in the competition
                _vl = float(val_loss)
                _board = [(2729, "LOG-POSTECH v6"), (2935, "Fable 5.2 v0"), (3254, "Paul MAPL v2.0.2"), (3289, "test"),
                          (3329, "LOG-POSTECH v5"), (3463, "Paul v2.01"), (4987, "Paul v2 freeze")]
                _T = step * SEC_PER_STEP
                _beaten = [t for t, n in _board if _T < t]
                _better = [(t, n) for t, n in _board if t <= _T]
                print0(f"SCORE step:{step} val_loss:{_vl:.4f} gap to {TARGET_LOSS}: {_vl - TARGET_LOSS:+.4f} | checks every "
                       f"{val_step_freq} steps now | if this were the first check <= {TARGET_LOSS}: T = {step} x "
                       f"{SEC_PER_STEP:g}s = {_T:,.0f}s, beats {len(_beaten)} of {len(_board)} board entries"
                       + (f" (closest still ahead: {_better[-1][1]} {_better[-1][0]:,}s)" if _better else " (first place)"),
                       console=True)
            if STOP_ON_TARGET and WAN_MODE == "off" and float(val_loss) <= TARGET_LOSS:
                print0(f"TARGET {TARGET_LOSS} REACHED at step {step} val_loss:{float(val_loss):.5f}", console=True)
                break
            if STOP_AT and step == STOP_AT:
                print0(f"STOPPED at step {step} (STOP_AT)", console=True)
                break

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        if PROFILE and rank == PROF_RANK and step in (PROF_FROM, PROF_FROM + PROF_STEPS):
            (_prof_start if step == PROF_FROM else _prof_stop)()
        inputs, targets = next(train_loader)
        _LINKSTAT["on"] = LINK_DIAG and (step + 1) % LINK_DIAG_EVERY == 0
        _RANK["on"] = RANK_DIAG and (step + 1) % LINK_DIAG_EVERY == 0
        if _RANK["on"]:
            _RANK.update(x=None, xW=None, g=None, gW=None, hooked=False)
        _pending[step] = (inputs, targets)
        if OVERLAP:
            # drain the pipe before the next validation and at the end (inside the timed region);
            # same cadence formula as the frozen validation section, for the next step
            next_freq = 10 if WAN_MODE == "on" else (25 if (step + 1) / train_steps < 0.9 else 25)
            sched_kw = dict(step_id=step, on_step_end=on_step_end,
                            flush=(step + 1) == train_steps or (not NOFLUSH and (step + 1) % next_freq == 0))
        else:
            sched_kw = {}
        if stage_mod.is_first:
            schedule.step(inputs, **sched_kw)
        elif stage_mod.is_last:
            # targets= and tokens= are microbatched by the schedule into GPTStage.forward
            schedule.step(target=targets, targets=targets, tokens=inputs, return_outputs=False, **sched_kw)
        else:
            schedule.step(tokens=inputs, **sched_kw)
        if not OVERLAP:
            on_step_end(step)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

    if OVERLAP and NOFLUSH and schedule._inflight:   # stopped early (steady state / STOP_AT): finish in-flight work
        schedule.flush(on_step_end)                     # (clock already stopped) so every rank exits cleanly

dist.destroy_process_group()