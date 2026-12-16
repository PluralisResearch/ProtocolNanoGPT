"""
train_gpt_ssn.py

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
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.utils.checkpoint
import torch.distributed as dist
from torch.distributed.pipelining import PipelineStage, Schedule1F1B
from torch.distributed.pipelining.schedules import PipelineScheduleSingle, _batch_p2p, _wait_batch_p2p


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
MODEL_DIM = 1024
def _env(name, default):
    return type(default)(os.environ.get(name, default))

# ---- knobs (all overridable from the environment; the values here are what a plain run uses) ----
SSN_K     = _env("SSN_K", 48)      # subspace rank = coordinates per token on the wire
FWD_BITS  = _env("FWD_BITS", 6)     # bits per forward coordinate (round-to-nearest)
BWD_BITS  = _env("BWD_BITS", 4)     # bits per backward coordinate (stochastic rounding, unbiased)
# FWD_HI=n: unequal precision on the forward leg. The first n of the K coordinates use FWD_HI_BITS bits
# (with their own bf16 per-token scale, +2 bytes/token); the other K-n use FWD_BITS. The basis is fixed,
# so the network can learn to put what matters most into the precise coordinates.
FWD_HI    = _env("FWD_HI", 0)
FWD_HI_BITS = _env("FWD_HI_BITS", 8)
BWD_K     = _env("BWD_K", 0)        # >0: the gradient message carries only this many coordinates (a sketch of the K)
BWD_ROTATE = _env("BWD_ROTATE", 1)  # 1: a fresh random BWD_K-subspace per message, rescaled so the gradient
                                    #    stays unbiased; 0: one fixed random subspace (biased, lower noise)
FWD_CLIP  = _env("FWD_CLIP", 0.0)   # forward scale = min(max|c|, FWD_CLIP * rms); 0 picks a default per bit width
ASYNC     = _env("ASYNC", 1)        # 1: continuous 1F1B across optimizer steps; 0: stock per-step 1F1B
COMPILE   = _env("COMPILE", 1)      # torch.compile the stage
LOOP      = _env("LOOP", 3)         # run each stage's block this many times (shared weights)
# LOOP_STAGES="3,3,4,4,5,5,5,4": a block repeat count per stage instead of LOOP. Repeats add compute, not
# parameters. Early stages store the most microbatches in flight (8 on stage 0, 1 on the last), so late
# stages have the memory for more repeats.
LOOP_STAGES = os.environ.get("LOOP_STAGES", "")
# RULES: the two switches below are NOT cleared with the organizers. Measurement only; do not submit.
# PREV_ROW=1: attention in each 1,024-token row also sees the previous row of its microbatch (consecutive in
# the data stream; within-document under DOC_MASK). Training and validation alike. No wire bytes.
PREV_ROW  = _env("PREV_ROW", 1)
# NGRAM_HINT=1: the last stage keeps hashed tables of the tokens that followed each bigram and trigram
# context in training data it has already trained on (never validation data), and adds learned per-slot
# biases to the logits of those tokens. Not parameters: buffers. No wire bytes.
NGRAM_HINT = _env("NGRAM_HINT", 0)
NGRAM_HINT_ROWS = _env("NGRAM_HINT_ROWS", 1 << 22)   # rows per context order
NGRAM_HINT_SLOTS = 4                                 # most recent followers kept per row
ATTN_FULL = _env("ATTN_FULL", 1)    # attention writes full-rank inside the stage (boundary still rank-K)
VE_DIM    = _env("VE_DIM", 64)       # per-stage learned token embedding width (0 = off); costs no wire bytes
DENSE_MLP = _env("DENSE_MLP", 1)    # 1: feed-forward also writes full-rank inside the stage (boundary still rank-K)
COOLDOWN_FRAC = _env("COOLDOWN_FRAC", 0.5)  # LR: flat, then linear decay over this final fraction (1.0 = decay from step 0)
PCA_STEP   = _env("PCA_STEP", 0)    # >0: at this step each boundary switches to a data-driven basis (top principal
                                    #     directions of what the sender transmits); 0 keeps the shared random basis
PCA_EVERY  = _env("PCA_EVERY", 0)   # >0: recompute the basis every this many steps after PCA_STEP; 0 = once
PCA_WINDOW = _env("PCA_WINDOW", 5)  # steps of activation statistics gathered before each switch
assert PCA_WINDOW >= 1 and (PCA_STEP == 0 or PCA_STEP > PCA_WINDOW)
# optimizer for the block matrices (and ResBM matrices)
ROTADAM    = _env("ROTADAM", 0)     # 1: Adam in a rotated (power-iteration eigen)basis, LOG-POSTECH arXiv 2602.03515
ROTADAM_LR = _env("ROTADAM_LR", 1e-3)
NORMUON    = _env("NORMUON", 0)     # 1: NorMuon, neuron-wise normalized Muon (arXiv 2510.05491)
# OPT_TRACK=1: the track-3 optimizer record recipe (3,290 -> 2,726 steps), structural parts only. It sets
# the defaults of the six knobs below; each can still be set on its own (e.g. OPT_TRACK=1 EVAL_EMA=0).
OPT_TRACK  = _env("OPT_TRACK", 1)
NS_ITERS   = _env("NS_ITERS", 18 if OPT_TRACK else 12)   # Newton-Schulz iterations (cubic 2, -1.5, 0.5)
ASPECT_BOTH = _env("ASPECT_BOTH", OPT_TRACK)  # 1: update scale sqrt(max(r/c, c/r)); 0: sqrt(max(1, r/c))
ROWNORM_PRE = _env("ROWNORM_PRE", OPT_TRACK)  # 1: divide the momentum blend by a bias-corrected row-RMS EMA
                                              #    before Newton-Schulz; beta2 0.84+0.10p (attn), 0.86+0.10p (MLP)
WD_DECAY   = _env("WD_DECAY", OPT_TRACK)      # 1: Muon weight decay amp*(1-p)^exp: attn 0.08^2.25; MLP 2.5 with amp
                                              #    0.16 / 0.22 / 0.28 for the first / middle / last third of stages
EVAL_EMA   = _env("EVAL_EMA", 0.9935 if OPT_TRACK else 0.0)  # >0: EMA of all weights; validation uses it
ORTHO_INIT = _env("ORTHO_INIT", OPT_TRACK)    # 1: orthogonal init of hidden matrices, scaled to the default init's norm
MU_WARMUP  = _env("MU_WARMUP", 350 if OPT_TRACK else 500)  # Muon momentum warmup steps (0.85 -> MUON_MU)
MUON_MU    = _env("MUON_MU", 0.96 if OPT_TRACK else 0.97)  # Muon momentum at the end of its warmup
MUON_LR    = _env("MUON_LR", 0.02)  # Muon learning rate (block matrices)
# ANVIL=1: modded-nanogpt record #92's optimizer in place of Muon (optim/anvil.py there): twin-rail momentum
# (fast rail beta 0.85->0.93 schedule, slow rail 0.98, blended 0.4385/0.5615 from 43% of the run), six
# re-derived quintic whitening maps after a 1.05x Frobenius normalization, a per-lane energy equalizer
# (beta2 0.9), 2x lr on the MLP output matrix, and weight decay gated on the slow rail's sign. Its step
# fractions are the record's (240, 514 and 50 of its 1,194 steps) applied to TRAIN_STEPS.
ANVIL      = _env("ANVIL", 0)
# MAX_INFLIGHT>0: at most this many microbatches in flight per stage (continuous 1F1B keeps S - stage by
# default: 8 on stage 0). With MBS=128 (4 microbatches per step, half the 50 ms latencies), a cap of 4
# keeps stage 0's stored activations at today's MBS=64 level (4 x 128 = 8 x 64 sequences).
MAX_INFLIGHT = _env("MAX_INFLIGHT", 0)
# MLP_RECOMPUTE=1: the dense MLP keeps only its input for backward and recomputes the 4x-wide hidden
# activations there (one extra matmul). The hidden layer is most of a stage's stored activations, so
# this roughly halves them: room for MBS=128 with the full 8 microbatches in flight on stage 0.
MLP_RECOMPUTE = _env("MLP_RECOMPUTE", 1)
MEM_REPORT = _env("MEM_REPORT", 0)   # >0: every rank prints its peak GPU memory after this many steps
# COORD_STATS=n: at its n-th forward message each sending rank prints how predictable each token's boundary
# coordinates are from the previous token's (lag-1 correlation per coordinate). Diagnostic only.
COORD_STATS = _env("COORD_STATS", 0)
_coord_calls = [0]
# ACT_MEM_BUDGET<1: torch.compile's activation memory budget. The compiled stage then recomputes cheap
# intermediate results in backward (norms, rotary, XSA's products, ...) instead of storing them, keeping
# stored activations near this fraction of what it would otherwise keep. 1.0 = PyTorch's default.
ACT_MEM_BUDGET = _env("ACT_MEM_BUDGET", 1.0)
if ACT_MEM_BUDGET < 1.0:
    import torch._functorch.config as _functorch_config
    assert hasattr(_functorch_config, "activation_memory_budget"), "this PyTorch has no activation_memory_budget"
    _functorch_config.activation_memory_budget = ACT_MEM_BUDGET
ANVIL_WD   = _env("ANVIL_WD", 2.25)   # decay per step = ANVIL_WD * lr * (the matrix's effective lr)
ADAM_LR_SCALE = _env("ADAM_LR_SCALE", 1.0)  # multiplies every AdamW learning rate (embeddings, head, gains)
WARMUP_STEPS  = _env("WARMUP_STEPS", 0)     # linear learning-rate warmup over this many steps (0 = none)
LR_FLOOR      = _env("LR_FLOOR", 0.0)       # learning-rate fraction left at the end of the cooldown
EF         = _env("EF", 0)          # 1: error-feedback delay correction x <- x - 2u_t + u_{t-1} (arXiv 2606.30634)
# model features (no wire bytes)
BIGRAM_DIM  = _env("BIGRAM_DIM", 0)            # per-stage bigram-hash embedding width (0 = off), added to the anchor
BIGRAM_ROWS = _env("BIGRAM_ROWS", VOCAB_SIZE)  # hash table rows per stage
XSA         = _env("XSA", 1)                   # 1: gated exclusive self-attention, per-head tanh(alpha), alpha = 0 at init
MUON_HEAD   = _env("MUON_HEAD", 0)             # 1: output head on Muon (lr MUON_LR*HEAD_MUON_SCALE) instead of AdamW
HEAD_MUON_SCALE = _env("HEAD_MUON_SCALE", 1 / 7)  # Muon scales a 50304x1024 update by 7; this cancels it
DOC_MASK    = _env("DOC_MASK", 1)              # 1: attention stays inside each document (EOT token 50256 starts one)
LOGIT_ASYM  = _env("LOGIT_ASYM", 1)            # 1: output cap 30*sigmoid((x + LOGIT_SHIFT)/7.5) instead of 15x/sqrt(x^2+15^2)
LOGIT_SHIFT = _env("LOGIT_SHIFT", 5)         # shift of the asymmetric cap (0 is the symmetric tanh shape)
NGRAM_ROWS  = _env("NGRAM_ROWS", 0)            # >0: stage-0 hashed bigram+trigram table with this many rows (one shared table)
NGRAM_DIM   = _env("NGRAM_DIM", 128)
LEARN_BASIS = _env("LEARN_BASIS", 0)          # 1: each sending stage learns its boundary basis (MAPL's SPEL update);
                                               #    every forward message carries the basis that encoded it
LEARN_BASIS_LR = _env("LEARN_BASIS_LR", 0.1)   # basis step = this x the Muon learning rate (schedule applies)
LEARN_BASIS_MU = _env("LEARN_BASIS_MU", 0.95)  # momentum of the basis update
assert not (LEARN_BASIS and PCA_STEP), "LEARN_BASIS and PCA_STEP both change the boundary basis; use one"
VALUE_EMBED = _env("VALUE_EMBED", 0)          # 1: the stage's token vector (its anchor; stage 0: input embedding)
                                               #    is added to attention values, per-head gate starting at 0
SMEAR       = _env("SMEAR", 1)                 # n>0: each position gets gated copies of the previous n positions' token vectors
MTP         = _env("MTP", 0.0)                 # >0: last stage also predicts the token after next; loss weight MTP,
                                               #    fading to 0 at 2/3 of training (validation uses next-token loss only)
SUB_LOCAL   = _env("SUB_LOCAL", 0)            # 1: before sending, subtract everything this stage added that the next
                                               #    stage can rebuild from token ids (stage-0 embedding, anchor, smear),
                                               #    as MAPL does: the K numbers carry only what cannot be recomputed
CKPT        = _env("CKPT", 0)                  # 1: recompute each stage's block (and the last stage's head, in chunks)
                                               #    during backward instead of storing activations; lets MBS=128 fit           # its width, projected to the model width by a fixed random matrix
assert not (MTP and CKPT), "MTP is not wired into the CKPT head path"
# boundary
RESBM_DIM = _env("RESBM_DIM", 0)    # ResBM-style learned nonlinear encoder (sender) and decoder (receiver) of this width
HADAMARD  = _env("HADAMARD", 0)     # 1: fixed random orthogonal rotation of the K coordinates before quantization
assert not (ROTADAM and (NORMUON or EF)), "ROTADAM replaces Muon; NORMUON and EF apply to Muon"
assert not (ROWNORM_PRE and NORMUON), "ROWNORM_PRE and NORMUON both row-normalize; pick one"
assert not (ANVIL and (NORMUON or ROWNORM_PRE or EF or ROTADAM)), "ANVIL replaces Muon's update (and has its own equalizer)"
assert NS_ITERS >= 1 and MU_WARMUP >= 1 and 0.0 <= EVAL_EMA < 1.0
assert 0 < SSN_K < MODEL_DIM and SSN_K % 8 == 0
assert 2 <= FWD_BITS <= 8 and 2 <= BWD_BITS <= 8 and LOOP >= 1
assert BWD_K == 0 or (0 < BWD_K < SSN_K and BWD_K % 8 == 0)
assert FWD_HI == 0 or (0 < FWD_HI < SSN_K and FWD_HI % 8 == 0 and 2 <= FWD_HI_BITS <= 8)
assert not (FWD_HI and HADAMARD), "HADAMARD mixes the coordinates, so FWD_HI's precise ones would not stay put"
assert not (BWD_K and HADAMARD), "BWD_K and HADAMARD both rotate the gradient leg; use one"
if FWD_CLIP == 0.0:
    FWD_CLIP = {8: 0.0, 7: 0.0, 6: 4.0, 5: 3.5, 4: 3.0, 3: 2.5, 2: 1.5}[FWD_BITS]

PARAM_CAP = 203_828_352   # same number as the frozen BASELINE_PARAMS check below

def _fit_ffn_hidden() -> int:
    """Largest FFN width that keeps the whole model at or under the parameter cap."""
    d, V, K, L = MODEL_DIM, VOCAB_SIZE, SSN_K, NUM_LAYERS
    attn_sub, attn_full = K * d + K, d * d + d
    const = V * K                                    # subspace token embedding
    const += L * (3 * (d * d + d) + 2 * d)           # q, k, v and the two norms of every block
    const += (L - 1) * (attn_full if ATTN_FULL else attn_sub) + attn_full   # attention write
    const += (L - 1) * (d if DENSE_MLP else K) + d   # mlp.proj biases
    const += d * V + V + d                           # head + final norm
    const += (L - 1) * V * VE_DIM                    # per-stage token embeddings
    const += (L - 1) * BIGRAM_ROWS * BIGRAM_DIM      # per-stage bigram-hash embeddings
    const += L * (d // 128) if XSA else 0            # one XSA gate per head per block
    const += NGRAM_ROWS * NGRAM_DIM                  # stage-0 n-gram table
    const += (L - 1) * d * K if LEARN_BASIS else 0   # learned boundary bases (stages 0..6)
    const += L * (d // 128) if VALUE_EMBED else 0    # value-embedding gates, one per head per block
    const += L * d * SMEAR                           # smear gates, one per dimension per look-back per stage
    const += d * d + d if MTP else 0                 # the last stage's next-next-token layer
    const += 2 * NGRAM_HINT_SLOTS if NGRAM_HINT else 0   # n-gram hint logit gains
    if RESBM_DIM:                                    # encoders on stages 0..6, decoders on stages 1..7
        h = RESBM_DIM
        const += (L - 1) * (d * h + h + h * K + K) + (L - 1) * (K * h + h + h * d + d)
    per_h = L * (d + 1) + (L - 1) * (d if DENSE_MLP else K) + d   # mlp.fc (weight + bias) and mlp.proj weight
    return (PARAM_CAP - const) // per_h

FFN_HIDDEN = _env("FFN_HIDDEN", _fit_ffn_hidden())   # 11292 at K=160 with the reference settings

ssn = dict(U=None, fixed=None, P=None,
           B_out=None,     # [d, K] basis this stage encodes its outbound message with
           B_in=None,      # [d, K] basis this stage decodes its inbound message with
           pending=None,   # new outbound basis, switched to at the next encode
           attach=None,    # basis to ship (once) inside the next outbound forward payload
           collect=False,  # gather outbound activation statistics
           cov=None)       # [d, d] float32 sum of r^T r over gathered tokens

def ssn_setup():
    """Seed-derived on every rank, so no comm is owed."""
    gen = torch.Generator().manual_seed(1337)  # CPU: identical on every rank
    U = torch.linalg.qr(torch.randn(MODEL_DIM, SSN_K, generator=gen))[0]
    fixed = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=gen)
    ssn["U"] = U.cuda()
    ssn["fixed"] = fixed.to(torch.bfloat16).cuda()
    ssn["B_out"] = ssn["B_in"] = ssn["U"]   # every boundary starts on the shared random basis
    if VE_DIM:   # drawn after U and fixed, so those stay identical to the reference
        P = torch.randn(NUM_LAYERS, VE_DIM, MODEL_DIM, generator=gen) / MODEL_DIM**0.5
        ssn["P"] = P.to(torch.bfloat16).cuda()
    gen2 = torch.Generator().manual_seed(2718)   # separate stream: the draws above stay as they were
    if BIGRAM_DIM:
        PB = torch.randn(NUM_LAYERS, BIGRAM_DIM, MODEL_DIM, generator=gen2) / MODEL_DIM**0.5
        ssn["PB"] = PB.to(torch.bfloat16).cuda()
    if NGRAM_ROWS:
        gen3 = torch.Generator().manual_seed(3141)
        ssn["PN"] = (torch.randn(NGRAM_DIM, MODEL_DIM, generator=gen3) / MODEL_DIM**0.5).to(torch.bfloat16).cuda()
    if HADAMARD:
        ssn["H"] = torch.linalg.qr(torch.randn(SSN_K, SSN_K, generator=gen2, dtype=torch.float64))[0].float().cuda()

class SubspaceLinear(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(SSN_K, in_features))
        self.bias = nn.Parameter(torch.empty(SSN_K))

    def forward(self, x):
        z = F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        return F.linear(z, ssn["U"].type_as(x))

class SubspaceEmbedding(nn.Module):
    def __init__(self, num_embeddings):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, SSN_K, dtype=torch.bfloat16))

    def forward(self, tokens):
        return F.embedding(tokens, self.weight) @ ssn["U"].T.type_as(self.weight)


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

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128, subspace=False):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if subspace else Linear(hdim, dim)
        self.rotary = Rotary(head_dim)
        if XSA:
            self.xsa_gate = nn.Parameter(torch.zeros(self.num_heads))
        if VALUE_EMBED:
            self.ve_gate = nn.Parameter(torch.zeros(self.num_heads))

    def forward(self, x: Tensor, mask: Tensor = None, tv: Tensor = None):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        if VALUE_EMBED and tv is not None:   # token identity straight into the values (modded-nanogpt value embeddings)
            v = v + self.ve_gate.type_as(v)[None, None, :, None] * tv.view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if PREV_ROW:   # keys and values of the previous row (row b-1 of this microbatch), at positions -T..-1
            kp, vp = k.roll(1, dims=0), v.roll(1, dims=0)
            q, k, kp = self.rotary(q), self.rotary(k), self.rotary(kp, offset=-T)
            y = F.scaled_dot_product_attention(q.transpose(1, 2), torch.cat([kp, k], 1).transpose(1, 2),
                                               torch.cat([vp, v], 1).transpose(1, 2),
                                               attn_mask=mask, scale=0.12).transpose(1, 2)
        else:
            q, k = self.rotary(q), self.rotary(k)
            if mask is None:
                y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                   v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
            else:   # mask already holds causality and the document boundaries
                y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                                   v.transpose(1, 2), attn_mask=mask, scale=0.12).transpose(1, 2)
        if XSA:   # remove (a learned share of) each head's output along the token's own value vector
            coef = (y * v).sum(-1, keepdim=True) / ((v * v).sum(-1, keepdim=True) + 1e-6)
            y = y - torch.tanh(self.xsa_gate).type_as(y)[None, None, :, None] * coef * v
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class _ReluSqMLP(torch.autograd.Function):
    """y = relu(x W1^T + b1)^2 W2^T + b2, saving x and the (forward-time, bf16) weights only."""
    @staticmethod
    def forward(ctx, x, w1, b1, w2, b2):
        h = F.linear(x, w1, b1).relu()
        ctx.save_for_backward(x, w1, b1, w2)
        return F.linear(h.square(), w2, b2)

    @staticmethod
    def backward(ctx, gy):
        x, w1, b1, w2 = ctx.saved_tensors
        h = F.linear(x, w1, b1).relu()           # recompute
        gy2 = gy.reshape(-1, gy.size(-1))
        a2 = h.square().reshape(-1, h.size(-1))
        gw2, gb2 = gy2.mT @ a2, gy2.sum(0)
        gpre = (gy @ w2) * (2 * h)                # d(h^2)/dpre = 2h where pre > 0, else 0 (h = 0 there)
        gp2 = gpre.reshape(-1, gpre.size(-1))
        gw1, gb1 = gp2.mT @ x.reshape(-1, x.size(-1)), gp2.sum(0)
        return gpre @ w1, gw1, gb1, gw2, gb2

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int, subspace=False):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if subspace else Linear(hdim, dim)

    def forward(self, x: Tensor):
        if MLP_RECOMPUTE and isinstance(self.proj, Linear):
            return _ReluSqMLP.apply(x, self.fc.weight.type_as(x), self.fc.bias.type_as(x),
                                    self.proj.weight.type_as(x), self.proj.bias.type_as(x))
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class ResBMEncoder(nn.Module):
    """Sender side: a learned nonlinear correction added to the K boundary coordinates."""
    def __init__(self, dim: int, hdim: int):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, SSN_K)   # zero-init: starts as the plain projection

    def forward(self, x: Tensor):
        return self.proj(self.fc(F.rms_norm(x, (x.size(-1),))).relu().square())

class ResBMDecoder(nn.Module):
    """Receiver side: a learned nonlinear reconstruction added to the linear decode."""
    def __init__(self, dim: int, hdim: int):
        super().__init__()
        self.fc = Linear(SSN_K, hdim)
        self.proj = Linear(hdim, dim)     # zero-init

    def forward(self, c: Tensor):
        # normalize like the encoder: the raw coordinates are large, and squaring them blew up to NaN
        return self.proj(self.fc(F.rms_norm(c, (c.size(-1),))).relu().square())

class Block(nn.Module):
    def __init__(self, dim: int, hdim: int, subspace=False):
        super().__init__()
        self.attn = CausalSelfAttention(dim, subspace=subspace and not ATTN_FULL)
        self.mlp = MLP(dim, hdim, subspace=subspace and not DENSE_MLP)
        self.loop = LOOP   # LOOP_STAGES sets it per stage once the stage is built
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor, mask: Tensor = None, tv: Tensor = None):
        for _ in range(self.loop):   # shared weights; the stage interior is full-rank, only the boundary is rank-K
            x = x + self.attn(self.norm1(x), mask, tv)
            x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = SubspaceEmbedding(vocab_size)
        self.blocks = nn.ModuleList([Block(model_dim, FFN_HIDDEN,  # last block is full-rank
                                           subspace=i < num_layers - 1)
                                     for i in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)  # stock full V x d head
        self.norm2 = RMSNorm(model_dim)
        # per-stage token embeddings for stages 1..7 (zero-init, so the model starts as the reference)
        self.ve_proj = nn.ModuleList([nn.Embedding(vocab_size, VE_DIM) for _ in range(num_layers - 1)]
                                     if VE_DIM else [])
        # per-stage bigram-hash embeddings for stages 1..7 (zero-init: "proj" in the name)
        self.bigram_proj = nn.ModuleList([nn.Embedding(BIGRAM_ROWS, BIGRAM_DIM) for _ in range(num_layers - 1)]
                                         if BIGRAM_DIM else [])
        self.smear_gates = nn.ParameterList([nn.Parameter(torch.zeros(SMEAR, model_dim))
                                             for _ in range(num_layers)]) if SMEAR else None
        self.mtp_proj = Linear(model_dim, model_dim) if MTP else None   # zero-init ("proj" in the name)
        self.ngram_hint_gain = nn.Parameter(torch.zeros(2 * NGRAM_HINT_SLOTS)) if NGRAM_HINT else None
        # learned boundary bases, one per sending stage (LEARN_BASIS); initialized from the shared U
        self.bases = nn.ParameterList([nn.Parameter(torch.empty(model_dim, SSN_K))
                                       for _ in range(num_layers - 1)]) if LEARN_BASIS else None
        # stage-0 hashed bigram + trigram table (zero-init: "proj" in the name)
        self.ngram_proj = nn.Embedding(NGRAM_ROWS, NGRAM_DIM) if NGRAM_ROWS else None
        self.resbm_enc = nn.ModuleList([ResBMEncoder(model_dim, RESBM_DIM) for _ in range(num_layers - 1)]
                                       if RESBM_DIM else [])
        self.resbm_dec = nn.ModuleList([ResBMDecoder(model_dim, RESBM_DIM) for _ in range(num_layers - 1)]
                                       if RESBM_DIM else [])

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
def encode(x: Tensor, tokens: Tensor, extra: Tensor = None, basis: Tensor = None) -> Tensor:
    """-> [mbs, 1024, SSN_K + 1] bf16: the k coordinates of x around the fixed embedding,
    and the token ids bitcast into the last slot. The coordinates carry the gradient."""
    fixed = F.embedding(tokens, ssn["fixed"]).type_as(x)
    r = x - fixed
    if ssn["collect"]:   # statistics for the data-driven basis (no gradient)
        rd = r.detach().reshape(-1, r.shape[-1])[::8].float()   # every 8th token is plenty for a d x d covariance
        c = rd.T @ rd
        ssn["cov"] = c if ssn["cov"] is None else ssn["cov"] + c
    if ssn["pending"] is not None:   # switch now; this message carries the basis to the receiver
        ssn["B_out"], ssn["attach"], ssn["pending"] = ssn["pending"], ssn["pending"], None
    # B_out is replaced, never edited in place, so in-flight backward passes keep the basis
    # their forward used
    if basis is not None:   # LEARN_BASIS: the bf16 copy is what backward uses, so the optimizer may
        Bb = basis.type_as(x)   # update the parameter in place while this microbatch is in flight
        ssn["B_send"] = Bb.detach()          # pack ships this exact basis with the message
        coords = r @ Bb
    else:
        coords = r @ ssn["B_out"].type_as(x)
    if extra is not None:   # ResBM encoder correction
        coords = coords + extra.type_as(coords)
    coords = coords.to(torch.bfloat16)
    id_slot = tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1)
    return torch.cat([coords, id_slot], dim=-1)

@torch.compiler.disable
def decode(x: Tensor):
    """[mbs, 1024, SSN_K + 1] off the wire -> (activations, token ids)."""
    # clamp: torch's shape inference runs the stage once on an uninitialized recv buffer
    tokens = x[..., SSN_K].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
    # contiguous: a strided GEMM input picks a different cuBLAS path (different bf16 bits)
    coords = x[..., :SSN_K].contiguous()
    B = ssn["B_in"].type_as(coords)
    return coords @ B.T + F.embedding(tokens, ssn["fixed"]).type_as(coords), tokens

# Quantized transport codec (the STE is implicit: _WirePack.backward hands the decoded
# gradient straight to the pre-quantization activations).
#   forward leg : FWD_BITS round-to-nearest coordinates + bf16 per-token scale + uint16 token id
#                 -> SSN_K*FWD_BITS/8 + 4 bytes/token
#   backward leg: BWD_BITS stochastic-rounding coordinates (unbiased) + bf16 per-token scale
#                 -> SSN_K*BWD_BITS/8 + 2 bytes/token; the id slot has no gradient
# Byte layout (headers first so every dtype view starts on an even offset):
#   forward : [scales 2M][token ids 2M][packed codes]
#   backward: [scales 2M][packed codes][zero padding up to the container size]
# Both legs use the same fixed container (autograd needs grad shape == payload shape);
# the meter bills only the declared leading bytes.
FWD_LEVELS = 2 ** (FWD_BITS - 1) - 1   # codes in [-L, L], stored as 0..2L
BWD_LEVELS = 2 ** (BWD_BITS - 1) - 1
_SCALE_PAD = 1 + 2**-7   # > bf16 rounding error, so the stored scale is never below the true bound

def _code_bytes(M: int, bits: int, k: int = 0) -> int:
    return M * (k or SSN_K) * bits // 8

FWD_HI_LEVELS = 2 ** (FWD_HI_BITS - 1) - 1
FWD_HI_CLIP = {8: 0.0, 7: 0.0, 6: 4.0, 5: 3.5, 4: 3.0, 3: 2.5, 2: 1.5}[FWD_HI_BITS]

def _fwd_bytes(M: int) -> int:
    """Billed forward bytes before any basis: [scales 2M][ids 2M] + codes (+ [hi scales 2M] + hi codes)."""
    if FWD_HI:
        return 6 * M + M * FWD_HI * FWD_HI_BITS // 8 + M * (SSN_K - FWD_HI) * FWD_BITS // 8
    return 4 * M + _code_bytes(M, FWD_BITS)

def _quantize_rtn(c: Tensor, levels: int, clip: float) -> tuple[Tensor, Tensor]:
    """Round-to-nearest with a bf16 per-token scale -> (codes in [-levels, levels], scale)."""
    bound = c.abs().amax(dim=1)
    if clip > 0:
        bound = torch.minimum(bound, clip * c.square().mean(dim=1).sqrt())
    scale = (bound * _SCALE_PAD).clamp_(min=1e-30, max=3e38).to(torch.bfloat16)
    q = torch.round(c / scale.float().unsqueeze(1) * levels).clamp_(-levels, levels)
    return q, scale

# BWD_K: the gradient leg sends c @ R (BWD_K numbers per token) instead of the K coordinates c,
# then a 4-byte index into a bank of random bases R (K x BWD_K, orthonormal columns) that
# every rank builds identically at startup. The receiver looks R up on the GPU (no host sync).
# With BWD_ROTATE=1 consecutive messages cycle through 1,024 bases and the receiver rescales
# by K/BWD_K: averaged over the bank E[R R^T] = (BWD_K/K) I, so the gradient is unbiased.
_bwd_ctr = [0]
_bwd_bank = {}

def _bwd_basis_bank(device) -> Tensor:
    if "bank" not in _bwd_bank:
        nb = 1024 if BWD_ROTATE else 1
        g = torch.Generator(device=device).manual_seed(12345)
        A = torch.randn(nb, SSN_K, BWD_K, generator=g, device=device)
        _bwd_bank["bank"] = torch.linalg.qr(A)[0]          # [nb, K, BWD_K]
    return _bwd_bank["bank"]

# A new basis travels once, right after the forward codes: [8-byte marker][K*d bf16 basis].
# It is billed like any other byte. The meter zeroes everything past the billed count,
# so a receiver finds the marker only in the message that really carries a basis.
_BASIS_MARK = b"PCABASIS"
_BASIS_BYTES = 8 + SSN_K * MODEL_DIM * 2

_LB_BYTES = SSN_K * MODEL_DIM * 2   # LEARN_BASIS: the [d, K] bf16 basis after the forward codes

def _container_bytes(M: int) -> int:
    n = max(_fwd_bytes(M) + (_BASIS_BYTES if PCA_STEP else 0)
            + (_LB_BYTES if LEARN_BASIS else 0),
            2 * M + _code_bytes(M, BWD_BITS))
    return n + (n & 1)

def _pack_bits(codes: Tensor, bits: int) -> Tensor:
    """uint8 codes (< 2**bits), any shape with numel*bits % 8 == 0 -> flat uint8 bytes, LSB first."""
    if bits == 8:
        return codes.reshape(-1)
    shifts = torch.arange(bits, device=codes.device, dtype=torch.uint8)
    w8 = 2 ** torch.arange(8, device=codes.device, dtype=torch.int32)
    bitplane = (codes.reshape(-1, 1) >> shifts) & 1                      # [n, bits]
    return (bitplane.reshape(-1, 8).to(torch.int32) * w8).sum(dim=1).to(torch.uint8)

def _unpack_bits(raw: Tensor, bits: int) -> Tensor:
    """Inverse of _pack_bits: flat uint8 bytes -> flat uint8 codes."""
    if bits == 8:
        return raw
    shifts = torch.arange(8, device=raw.device, dtype=torch.uint8)
    wb = 2 ** torch.arange(bits, device=raw.device, dtype=torch.int32)
    bitplane = (raw.reshape(-1, 1) >> shifts) & 1                        # [nbytes, 8]
    return (bitplane.reshape(-1, bits).to(torch.int32) * wb).sum(dim=1).to(torch.uint8)

def _coord_stats(c: Tensor):
    """c [mbs, T, K]: lag-1 predictability of the coordinates along the sequence, inside documents only
    roughly (row boundaries excluded; document starts are rare enough to ignore here)."""
    cur, prev = c[:, 1:], c[:, :-1]
    rho = (cur * prev).sum(dim=(0, 1)) / ((cur.square().sum(dim=(0, 1)) * prev.square().sum(dim=(0, 1))).sqrt() + 1e-12)
    var = cur.square().mean(dim=(0, 1))
    keep_ar1 = (var * (1 - rho.clamp(-1, 1).square())).sum() / var.sum()      # residual energy, per-coord AR(1)
    keep_diff = (cur - prev).square().sum() / cur.square().sum()             # residual energy, plain difference
    bits = 0.5 * torch.log2(1 / keep_ar1.clamp_min(1e-6))
    print(f"COORD rank {rank} call {_coord_calls[0]}: lag-1 corr mean {rho.mean().item():.3f}"
          f" (min {rho.min().item():.3f}, max {rho.max().item():.3f}); residual energy AR(1) {keep_ar1.item():.3f},"
          f" difference {keep_diff.item():.3f}; ~{bits.item():.2f} bits/coord saved", flush=True)

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    M = t.shape[0] * t.shape[1]
    c = t.detach()[..., :SSN_K].float().reshape(M, SSN_K)
    if COORD_STATS and not backward:
        _coord_calls[0] += 1
        if _coord_calls[0] in (COORD_STATS, 4 * COORD_STATS):
            _coord_stats(c.view(t.shape[0], t.shape[1], SSN_K))
    if HADAMARD:   # spread each token's values evenly over the K coordinates before quantizing
        c = c @ ssn["H"]
    if backward and BWD_K:   # sketch the gradient down to BWD_K numbers per token
        bank = _bwd_basis_bank(c.device)
        seed = _bwd_ctr[0] % bank.shape[0]
        _bwd_ctr[0] += 1
        c = c @ bank[seed]
    bound = c.abs().amax(dim=1)
    if not backward and FWD_CLIP > 0:      # clip forward outliers so the few levels cover the bulk
        bound = torch.minimum(bound, FWD_CLIP * c.square().mean(dim=1).sqrt())
    scale = (bound * _SCALE_PAD).clamp_(min=1e-30, max=3e38).to(torch.bfloat16)
    x = c / scale.float().unsqueeze(1)
    buf = torch.zeros(_container_bytes(M), dtype=torch.uint8, device=t.device)
    buf[:2 * M] = scale.view(torch.uint8)
    if not backward:
        n = _fwd_bytes(M)
        buf[2 * M:4 * M] = t.detach()[..., SSN_K].contiguous().view(torch.uint8).reshape(-1)
        if FWD_HI:   # [lo scales][ids][hi scales][hi codes][lo codes]
            qh, sh = _quantize_rtn(c[:, :FWD_HI], FWD_HI_LEVELS, FWD_HI_CLIP)
            ql, sl = _quantize_rtn(c[:, FWD_HI:], FWD_LEVELS, FWD_CLIP)
            buf[:2 * M] = sl.view(torch.uint8)
            buf[4 * M:6 * M] = sh.view(torch.uint8)
            nh = 6 * M + M * FWD_HI * FWD_HI_BITS // 8
            buf[6 * M:nh] = _pack_bits((qh + FWD_HI_LEVELS).to(torch.uint8), FWD_HI_BITS)
            buf[nh:n] = _pack_bits((ql + FWD_LEVELS).to(torch.uint8), FWD_BITS)
        else:
            q = torch.round(x * FWD_LEVELS).clamp_(-FWD_LEVELS, FWD_LEVELS)
            buf[4 * M:n] = _pack_bits((q + FWD_LEVELS).to(torch.uint8), FWD_BITS)
        if LEARN_BASIS and ssn.get("B_send") is not None:
            buf[n:n + _LB_BYTES] = ssn["B_send"].to(torch.bfloat16).contiguous().view(torch.uint8).reshape(-1)
            n += _LB_BYTES
        if ssn["attach"] is not None:
            B = ssn["attach"].to(torch.bfloat16).contiguous()
            buf[n:n + 8] = torch.frombuffer(bytearray(_BASIS_MARK), dtype=torch.uint8).to(t.device)
            buf[n + 8:n + _BASIS_BYTES] = B.view(torch.uint8).reshape(-1)
            n += _BASIS_BYTES
            ssn["attach"] = None
    else:
        # stochastic rounding: E[q] = x * BWD_LEVELS, so the decoded gradient is unbiased
        q = torch.floor(x * BWD_LEVELS + torch.rand_like(x)).clamp_(-BWD_LEVELS, BWD_LEVELS)
        n = 2 * M + _code_bytes(M, BWD_BITS, BWD_K)
        buf[2 * M:n] = _pack_bits((q + BWD_LEVELS).to(torch.uint8), BWD_BITS)
        if BWD_K:
            buf[n:n + 4] = torch.full((1,), seed, dtype=torch.int32, device=t.device).view(torch.uint8)
            n += 4
    return buf.view(torch.bfloat16), n

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    M = shape[0] * shape[1]
    raw = payload.detach().contiguous().view(torch.uint8).view(-1)
    scale = raw[:2 * M].view(torch.bfloat16).float().unsqueeze(1)        # [M, 1]
    if not backward:
        n0 = _fwd_bytes(M)
        if PCA_STEP and raw.numel() >= n0 + _BASIS_BYTES:
            mark = torch.frombuffer(bytearray(_BASIS_MARK), dtype=torch.uint8).to(raw.device)
            if torch.equal(raw[n0:n0 + 8], mark):   # this message carries a new basis: decode it with that basis
                B = raw[n0 + 8:n0 + _BASIS_BYTES].clone().view(torch.bfloat16).view(MODEL_DIM, SSN_K)
                ssn["B_in"] = B
        if LEARN_BASIS:   # the basis that encoded this message follows its codes
            ssn["B_in"] = raw[n0:n0 + _LB_BYTES].clone().view(torch.bfloat16).view(MODEL_DIM, SSN_K)
        out = torch.empty(shape, dtype=dtype, device=payload.device)
        if FWD_HI:
            sh = raw[4 * M:6 * M].view(torch.bfloat16).float().unsqueeze(1)
            nh = 6 * M + M * FWD_HI * FWD_HI_BITS // 8
            qh = _unpack_bits(raw[6 * M:nh], FWD_HI_BITS).view(M, FWD_HI).float() - FWD_HI_LEVELS
            ql = _unpack_bits(raw[nh:n0], FWD_BITS).view(M, SSN_K - FWD_HI).float() - FWD_LEVELS
            c = torch.cat([qh * (sh / FWD_HI_LEVELS), ql * (scale / FWD_LEVELS)], dim=1)
        else:
            codes = _unpack_bits(raw[4 * M:n0], FWD_BITS)
            q = codes.view(M, SSN_K).float() - FWD_LEVELS
            c = q * (scale / FWD_LEVELS)
        if HADAMARD:
            c = c @ ssn["H"].T
        out[..., :SSN_K] = c.view(shape[0], shape[1], SSN_K).to(dtype)
        out[..., SSN_K] = raw[2 * M:4 * M].view(torch.bfloat16).view(shape[0], shape[1])
    else:
        kb = BWD_K or SSN_K
        nb = 2 * M + _code_bytes(M, BWD_BITS, BWD_K)
        codes = _unpack_bits(raw[2 * M:nb], BWD_BITS)
        q = codes.view(M, kb).float() - BWD_LEVELS
        out = torch.zeros(shape, dtype=dtype, device=payload.device)
        c = q * (scale / BWD_LEVELS)
        if BWD_K:   # undo the sketch with the sender's basis (its index follows the codes)
            bank = _bwd_basis_bank(c.device)
            # stays on the GPU; wrapped into range because torch's shape inference feeds this an
            # uninitialized buffer before the first real message (real indices are already in range)
            idx = raw[nb:nb + 4].view(torch.int32).long().remainder(bank.shape[0])
            c = c @ bank[idx][0].T
            if BWD_ROTATE:
                c = c * (SSN_K / BWD_K)
        if HADAMARD:
            c = c @ ssn["H"].T
        out[..., :SSN_K] = c.view(shape[0], shape[1], SSN_K).to(dtype)
    return out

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
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.basis = gpt.bases[stage_index] if (LEARN_BASIS and not self.is_last) else None
        self.smear_gate = gpt.smear_gates[stage_index] if SMEAR else None
        self.mtp_proj = gpt.mtp_proj if (MTP and self.is_last) else None
        if self.is_first:
            self.embed = gpt.embed
            self.ngram_proj = gpt.ngram_proj
        self.block = gpt.blocks[stage_index]              # 1 layer per stage
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        self.hint_gain = gpt.ngram_hint_gain if (NGRAM_HINT and self.is_last) else None
        if self.hint_gain is not None:   # [order, row, slot] followers (-1 empty) and per-row write counts
            self.register_buffer("hint_tab", torch.full((2, NGRAM_HINT_ROWS, NGRAM_HINT_SLOTS), -1,
                                                        dtype=torch.int32), persistent=False)
            self.register_buffer("hint_cnt", torch.zeros((2, NGRAM_HINT_ROWS), dtype=torch.int32),
                                 persistent=False)
        self.ve_index = stage_index
        self.ve_proj = gpt.ve_proj[stage_index - 1] if (VE_DIM and not self.is_first) else None
        self.bigram_proj = gpt.bigram_proj[stage_index - 1] if (BIGRAM_DIM and not self.is_first) else None
        self.resbm_enc = gpt.resbm_enc[stage_index] if (RESBM_DIM and not self.is_last) else None
        self.resbm_dec = gpt.resbm_dec[stage_index - 1] if (RESBM_DIM and not self.is_first) else None
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, SSN_K + 1), torch.bfloat16)
        if CKPT:   # the block as a function of its weights, compiled on its own (see _block_ckpt)
            block = self.block
            fn = lambda w, x, m, tv=None: torch.func.functional_call(block, w, (x, m, tv))
            self._block_fn = torch.compile(fn, dynamic=False) if COMPILE else fn

    @torch.compiler.disable
    def _block_ckpt(self, x: Tensor, mask: Tensor, tv: Tensor = None) -> Tensor:
        """CKPT=1: keep only the block input and recompute the block during backward. In the
        continuous schedule the optimizer may step between a microbatch's forward and its backward,
        so the recomputation must see this forward's weights: it gets a copy taken now. Runs
        outside torch.compile (the compiler would drop the copy); only the block itself is compiled."""
        w = {n: p.clone() for n, p in self.block.named_parameters()}
        return torch.utils.checkpoint.checkpoint(self._block_fn, w, x, mask, tv, use_reentrant=False)

    def _hint_keys(self, tokens: Tensor):
        """Row keys of the bigram (t-1, t) and trigram (t-2, t-1, t) contexts; -1 where the row has no context."""
        t = tokens.long()
        p1 = torch.cat([torch.full_like(t[:, :1], -1), t[:, :-1]], dim=1)
        p2 = torch.cat([torch.full_like(t[:, :1], -1), p1[:, :-1]], dim=1)
        R = NGRAM_HINT_ROWS
        k2 = ((p1 * 1000003) ^ (t * 27191)) % R
        k3 = ((p2 * 7919) ^ (p1 * 1000003) ^ (t * 27191) ^ 0x5bd1e995) % R
        return torch.where(p1 < 0, -1, k2), torch.where(p2 < 0, -1, k3)

    def _hint_lookup(self, keys) -> Tensor:
        """-> [B, T, 2*SLOTS] follower token ids (-1: none)."""
        out = [torch.where((k >= 0)[..., None], self.hint_tab[o][k.clamp_min(0)], -1) for o, k in enumerate(keys)]
        return torch.cat(out, dim=-1)

    @torch.compiler.disable
    @torch.no_grad()
    def _hint_update(self, keys, targets: Tensor):
        """After this microbatch's loss: record which token followed each context (training data only)."""
        for o, k in enumerate(keys):
            m = k >= 0
            kk, tt = k[m], targets[m].int()
            slot = (self.hint_cnt[o][kk] % NGRAM_HINT_SLOTS).long()
            self.hint_tab[o][kk, slot] = tt
            self.hint_cnt[o].index_add_(0, kk, torch.ones_like(kk, dtype=torch.int32))

    def head_loss(self, x: Tensor, targets: Tensor, wp: dict = None, hints: Tensor = None) -> Tensor:
        if wp is None:
            logits = self.proj(self.norm2(x)).float()
        else:   # weights copied at forward time (see CKPT in forward)
            h = torch.func.functional_call(self.norm2, wp["norm2"], (x,))
            logits = torch.func.functional_call(self.proj, wp["proj"], (h,)).float()
        if hints is not None:   # NGRAM_HINT: a learned bias per (order, slot) on each remembered follower
            w = self.hint_gain.float() * (hints >= 0).float()
            logits = logits.scatter_add(-1, hints.clamp_min(0).long(), w)
        if LOGIT_ASYM:
            logits = 30 * torch.sigmoid((logits + LOGIT_SHIFT) / 7.5)
        else:
            logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        # reshape, not view: MTP passes a shifted (non-contiguous) slice of the targets
        return F.cross_entropy(logits.reshape(targets.numel(), -1), targets.reshape(-1), reduction="sum")

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            local = self.embed(tokens)   # SUB_LOCAL: the token embedding, rebuildable from ids
            x = local + F.embedding(tokens, ssn["fixed"])
            if self.ngram_proj is not None:   # bigram and trigram hashed into one shared table
                t = tokens.long()
                p1 = torch.cat([torch.full_like(t[:, :1], -1), t[:, :-1]], dim=1)
                p2 = torch.cat([torch.full_like(t[:, :1], -1), p1[:, :-1]], dim=1)
                R = NGRAM_ROWS - 1   # last row: "no context yet"
                h2 = ((p1 * 36313) ^ (t * 27191)) % R
                h3 = ((p2 * 1000003) ^ (p1 * 108929) ^ (t * 27191) ^ 0x5bd1e995) % R
                h2 = torch.where(p1 < 0, torch.full_like(h2, R), h2)
                h3 = torch.where(p2 < 0, torch.full_like(h3, R), h3)
                ng = F.embedding(h2, self.ngram_proj.weight) + F.embedding(h3, self.ngram_proj.weight)
                x = x + ng.type_as(x) @ ssn["PN"].type_as(x)
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            coords_in = x[..., :SSN_K]
            x, tokens = decode(x)
            local = None
            if self.resbm_dec is not None:   # learned nonlinear reconstruction on top of the linear decode
                x = x + self.resbm_dec(coords_in.type_as(x))
        anchor = None
        if self.ve_proj is not None:     # this stage's own token anchor (MAPL-style): no wire bytes
            ve = F.embedding(tokens, self.ve_proj.weight).type_as(x)
            anchor = ve @ ssn["P"][self.ve_index].type_as(x)
        if self.bigram_proj is not None: # hash of (previous token, token), part of the anchor
            prev = torch.cat([torch.full_like(tokens[:, :1], -1), tokens[:, :-1]], dim=1)
            h = ((prev * 36313) ^ (tokens * 27191)) % (BIGRAM_ROWS - 1)
            h = torch.where(prev < 0, torch.full_like(h, BIGRAM_ROWS - 1), h)
            bg = F.embedding(h, self.bigram_proj.weight).type_as(x) @ ssn["PB"][self.ve_index].type_as(x)
            anchor = bg if anchor is None else anchor + bg
        if anchor is not None:
            x = x + anchor
            local = anchor if local is None else local + anchor
        tv = None
        if VALUE_EMBED or SMEAR:   # this stage's token vector: its anchor, or on stage 0 the input embedding
            tv = F.rms_norm(anchor if anchor is not None else x, (x.size(-1),))
        if SMEAR:   # look-back: the previous SMEAR positions' token vectors, each gated per dimension
            g = self.smear_gate.type_as(x)
            for lag in range(1, SMEAR + 1):
                prev_tv = torch.cat([torch.zeros_like(tv[:, :lag]), tv[:, :-lag]], dim=1)
                x = x + g[lag - 1] * prev_tv
                local = local + g[lag - 1] * prev_tv if local is not None else g[lag - 1] * prev_tv
        if not VALUE_EMBED:
            tv = None

        mask = None
        if PREV_ROW:   # keys: [previous row | this row]; row 0 of the microbatch has no previous row here
            T = tokens.size(1)
            both = torch.cat([tokens.roll(1, dims=0), tokens], dim=1)                       # [B, 2T]
            causal = torch.ones(T, 2 * T, dtype=torch.bool, device=tokens.device).tril(diagonal=T)
            ok = causal[None].expand(tokens.size(0), T, 2 * T).clone()
            ok[0, :, :T] = False
            if DOC_MASK:
                doc = (both == 50256).int().cumsum(dim=1)
                ok &= doc[:, T:, None] == doc[:, None, :]
            mask = ok[:, None]
        elif DOC_MASK:   # causal and within-document: a token sees earlier tokens of its own document only
            doc = (tokens == 50256).int().cumsum(dim=1)
            T = tokens.size(1)
            causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril()
            mask = ((doc[:, :, None] == doc[:, None, :]) & causal)[:, None]
        ckpt = CKPT and torch.is_grad_enabled()
        if ckpt:
            x = self._block_ckpt(x, mask, tv)
        elif CKPT:   # evaluation with CKPT: same compiled block, live weights
            x = self._block_fn(dict(self.block.named_parameters()), x, mask, tv)
        else:
            x = self.block(x, mask, tv)
        if self.is_last:                 # returns the per-microbatch loss scalar
            if ckpt:   # the float logits of a microbatch are the biggest tensor: build them 32 sequences at a time
                wp = {m: {n: p.clone() for n, p in getattr(self, m).named_parameters()} for m in ("norm2", "proj")}
                return sum(torch.utils.checkpoint.checkpoint(
                               lambda wp, xc, tc: self.head_loss(xc, tc, wp), wp, xc, tc, use_reentrant=False)
                           for xc, tc in zip(x.split(32), targets.split(32)))
            if CKPT:   # evaluation: the stage is not compiled as a whole, so build the logits in chunks too
                return sum(self.head_loss(xc, tc) for xc, tc in zip(x.split(32), targets.split(32)))
            hints = keys = None
            if self.hint_gain is not None:
                keys = self._hint_keys(tokens)
                hints = self._hint_lookup(keys)
            loss = self.head_loss(x, targets, hints=hints)
            if keys is not None and torch.is_grad_enabled():
                self._hint_update(keys, targets)
            if self.mtp_proj is not None and torch.is_grad_enabled():
                # ssn["mtp_w"] is a device scalar updated in place each step, so torch.compile sees one graph
                x2 = x + self.mtp_proj(F.rms_norm(x, (x.size(-1),)))   # position t predicts token t+2
                loss = loss + ssn["mtp_w"] * self.head_loss(x2[:, :-1], targets[:, 1:])
            return loss
        if SUB_LOCAL and local is not None:   # drop everything the next stage can rebuild from token ids
            x = x - local
        elif anchor is not None:         # drop this stage's anchor before sending; the next stage adds its own
            x = x - anchor
        extra = self.resbm_enc(x) if self.resbm_enc is not None else None
        x = encode(x, tokens, extra, self.basis)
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
#        Continuous 1F1B schedule      #
########################################

class ScheduleContinuous1F1B(PipelineScheduleSingle):
    """Schedule1F1B's exact communication pattern, but run over a whole segment of optimizer
    steps as one microbatch stream: the pipeline is filled once at the start of the segment and
    drained once at its end (before validation), instead of once per step. Stage s keeps up to
    num_stages - s microbatches in flight, so its forwards run on weights that are at most that
    many microbatches old. Each microbatch's backward uses the weights of its own forward: the
    graph holds the bf16 casts made in that forward, not the float32 parameters the optimizer
    updates in place (weight stashing for free).

    The stage is built with n_microbatches = ring size; chunk ids are stream positions modulo
    the ring, which must exceed the number of microbatches in flight."""

    def _step_microbatches(self, arg_mbs=None, kwarg_mbs=None, target_mbs=None, losses=None,
                           return_outputs=True, loss_kwargs=None):
        # forward-only pass over every ring slot: this is what schedule.eval() runs
        assert not self._has_backward, "training goes through segment(), not step()"
        st = self._stage
        arg_mbs, kwarg_mbs = self._check_inputs(arg_mbs, kwarg_mbs, target_mbs, losses)
        self._initialize_stage(arg_mbs[0], kwarg_mbs[0],
                               target_mbs[0] if target_mbs is not None else None, loss_kwargs)
        sends, outs = [], []
        for i in range(self._n_microbatches):
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(i)))
            out = st.forward_one_chunk(i, arg_mbs[i], kwarg_mbs[i], save_forward_output=False)
            sends.append(_batch_p2p(st.get_fwd_send_ops(i)))
            if st.is_last:
                outs.append(out)
        for w in sends:
            _wait_batch_p2p(w)
        if st.is_last and losses is not None:
            losses.clear()
            losses.extend(outs)

    def segment(self, n_steps: int, mb_per_step: int, get_mb):
        """Generator. get_mb(g) -> (args, kwargs, target) for stream position g. Yields once per
        optimizer step, right after that step's last backward; after the final yield the
        pipeline is fully drained."""
        st, R, S = self._stage, self._n_microbatches, self._num_stages
        total = n_steps * mb_per_step
        assert total >= S and R > S, "segment shorter than the pipeline, or ring too small"
        st.has_backward = True
        st.clear_runtime_states()
        a0, k0, t0 = get_mb(0)
        self._initialize_stage(a0, k0, t0, None)
        losses = {}

        def fwd(g):
            a, k, _ = get_mb(g)
            out = st.forward_one_chunk(g % R, a, k, save_forward_output=False)
            if st.is_last:
                losses[g % R] = out   # loss_fn is the identity: the stage returns the loss

        def bwd(g):
            st.backward_one_chunk(g % R, loss=losses.pop(g % R, None), last_backward=False)

        # warmup: fill the pipe (once per segment)
        warm = min(total, S - st.stage_index)
        if MAX_INFLIGHT:   # non-increasing along the pipe, so the 1F1B hand-offs still line up
            warm = min(warm, MAX_INFLIGHT)
        f = b = 0
        send_work, fwd_sends = [], []
        for _ in range(warm):
            _wait_batch_p2p(_batch_p2p(st.get_fwd_recv_ops(f % R)))
            fwd(f)
            _wait_batch_p2p(send_work)
            fwd_sends = st.get_fwd_send_ops(f % R)
            if f != warm - 1:
                send_work = _batch_p2p(fwd_sends)   # the last one is fused with the first backward recv
            f += 1
        # steady state: 1B1F, with sends fused into the next recv exactly as Schedule1F1B does
        while True:
            _wait_batch_p2p(_batch_p2p(fwd_sends + st.get_bwd_recv_ops(b % R)))
            bwd(b)
            bwd_sends = st.get_bwd_send_ops(b % R)
            b += 1
            if f == total:
                break
            if b % mb_per_step == 0:
                yield   # optimizer step; bwd_sends is already stamped, so the link is billed from here
            _wait_batch_p2p(_batch_p2p(bwd_sends + st.get_fwd_recv_ops(f % R)))
            fwd(f)
            fwd_sends = st.get_fwd_send_ops(f % R)
            f += 1
        # cooldown: drain the pipe (once per segment)
        send_work = _batch_p2p(bwd_sends)
        while b < total:
            if b % mb_per_step == 0:
                yield
            _wait_batch_p2p(_batch_p2p(st.get_bwd_recv_ops(b % R)))
            bwd(b)
            _wait_batch_p2p(send_work)
            send_work = _batch_p2p(st.get_bwd_send_ops(b % R))
            b += 1
        _wait_batch_p2p(send_work)
        yield


########################################
#              Optimizer               #
########################################

def _polar(M: Tensor) -> Tensor:
    """Nearest matrix with orthonormal columns (exact, via SVD, float32)."""
    U, _, Vh = torch.linalg.svd(M.float(), full_matrices=False)
    return U @ Vh

class SPEL(torch.optim.Optimizer):
    """MAPL's update for a [d, K] basis with orthonormal columns (arXiv 2606.05484, Eqs. 4-7):
    tangent projection of the gradient, momentum, an orthogonalized step, then retraction."""
    def __init__(self, params, lr: float, mu: float = 0.95):
        super().__init__(params, dict(lr=lr, mu=mu))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for A in group["params"]:
                if A.grad is None:
                    continue
                g = A.grad.float()
                g = g - A @ ((A.T @ g + g.T @ A) / 2)            # tangent space of the Stiefel manifold
                st = self.state[A]
                if "m" not in st:
                    st["m"] = torch.zeros_like(g)
                st["m"].mul_(group["mu"]).add_(g, alpha=1 - group["mu"])
                A.copy_(_polar(A - group["lr"] * _polar(st["m"])))

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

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

def _aspect(grad):
    r, c = grad.size(-2), grad.size(-1)
    return (max(r / c, c / r) if ASPECT_BOTH else max(1, r / c))**0.5

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= _aspect(grad)
    return update

@torch.compile
def muon_update_rownorm(grad, momentum, v, mu, beta2, bias_corr, nesterov=True):
    """ROWNORM_PRE: the Nesterov blend divided by its bias-corrected row RMS (an EMA over steps)."""
    momentum.lerp_(grad, 1 - mu)
    blend = grad.lerp_(momentum, mu) if nesterov else momentum
    v.lerp_(blend.float().square().mean(dim=-1), 1 - beta2)
    blend = blend / ((v / bias_corr).sqrt()[:, None] + 1e-8).type_as(blend)
    update = zeropower_via_newtonschulz5(blend)
    update *= _aspect(grad)
    return update

# record #92's whitening maps (a, b, c): X <- a X + (b A + c A^2) X with A = X X^T
ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
]

@torch.compile
def anvil_update(grad, velocity, lane_energy, mu, fast_beta, fast_weight):
    """ANVIL: twin-rail Nesterov momentum, the whitening cascade, then the per-lane equalizer.
    velocity [2, r, c] fp32 (fast, slow rail); lane_energy [r, 1] or [1, c] fp32 (lanes along the
    shorter side). Returns the update before the learning rate."""
    g = grad.float()
    velocity[0].lerp_(g, 1 - fast_beta)
    velocity[1].lerp_(g, 1 - 0.98)
    blend = fast_weight * velocity[0] + (1 - fast_weight) * velocity[1]
    g = g.lerp(blend, mu)
    tall = g.size(-2) > g.size(-1)
    if tall:
        g = g.mT
    X = (g / (g.norm() * 1.05 + 1e-6)).bfloat16()
    for a, b, c in ANVIL_MAPS:
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if tall:
        X = X.mT
    v = X.float()
    red = -1 if v.size(-2) >= v.size(-1) else -2
    lane_power = v.square().mean(dim=red, keepdim=True)
    lane_len = v.size(red)
    pre_norm = (lane_power.sum() * lane_len).sqrt()
    lane_energy.lerp_(lane_power, 1 - 0.9)
    gain = lane_energy.clamp_min(1e-10).rsqrt()
    post_norm = ((lane_power * lane_len) * gain.square()).sum().sqrt()
    return v * gain * (pre_norm / post_norm.clamp_min(1e-10))

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95, normuon=False, ef=False, kinds=None):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.normuon, self.ef = normuon, ef
        self.kinds = kinds or {}     # param -> "attn" / "mlp" (ROWNORM_PRE beta2, WD_DECAY amplitude)
        self.progress = 0.0          # set by set_hparams each step
        self.anvil_mu, self.anvil_fast_beta, self.anvil_fast_weight = 0.85, 0.85, 1.0   # ANVIL rails

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0 and not ANVIL:
                    state["momentum"] = torch.zeros_like(p)
                kind = self.kinds.get(p, "mlp")
                if ANVIL:
                    if "velocity" not in state:
                        r, c = p.shape[-2], p.shape[-1]
                        state["velocity"] = torch.zeros((2, r, c), dtype=torch.float32, device=p.device)
                        state["lane_energy"] = torch.zeros((r, 1) if r >= c else (1, c),
                                                           dtype=torch.float32, device=p.device)
                    update = anvil_update(p.grad, state["velocity"], state["lane_energy"],
                                          p.new_tensor(self.anvil_mu, dtype=torch.float32),
                                          p.new_tensor(self.anvil_fast_beta, dtype=torch.float32),
                                          p.new_tensor(self.anvil_fast_weight, dtype=torch.float32))
                    lr = group["lr"]
                    lr_eff = lr * max(1, p.size(-2) / p.size(-1))**0.5 * (2.0 if kind == "mlp_out" else 1.0)
                    if group["weight_decay"] > 0:   # cautious: only where the slow rail agrees in sign
                        aligned = (state["velocity"][1] * p.float()) >= 0
                        p.sub_((p.float() * aligned * (ANVIL_WD * lr * lr_eff)).type_as(p))
                    p.sub_((update * lr_eff).type_as(p))
                    continue
                # mu as a tensor: the momentum warmup must not retrigger compilation
                if ROWNORM_PRE:
                    if "v" not in state:
                        state["v"], state["b2prod"] = torch.zeros(p.size(-2), device=p.device), 1.0
                    beta2 = (0.84 if kind == "attn" else 0.86) + 0.10 * self.progress
                    state["b2prod"] *= beta2
                    update = muon_update_rownorm(p.grad, state["momentum"], state["v"],
                                                 p.new_tensor(group["mu"]), p.new_tensor(beta2),
                                                 p.new_tensor(1.0 - state["b2prod"]))
                else:
                    update = muon_update(p.grad, state["momentum"], mu=p.new_tensor(group["mu"]))
                if self.normuon:   # neuron-wise (row) second moment, then rescale to Muon's update norm
                    o = update.float()
                    if "v" not in state:
                        state["v"] = torch.zeros(o.size(0), device=o.device)
                    state["v"].lerp_(o.square().mean(dim=1), 1 - 0.95)
                    on = o / (state["v"].sqrt()[:, None] + 1e-8)
                    update = (on * (o.norm() / on.norm().clamp_min(1e-12))).type_as(update)
                wd = group["weight_decay"]
                if WD_DECAY and wd > 0:   # wd > 0: groups built with no decay keep none
                    if kind == "attn":
                        wd = 0.08 * (1 - self.progress)**2.25
                    else:
                        third = min(2, 3 * rank // world_size)
                        wd = (0.16, 0.22, 0.28)[third] * (1 - self.progress)**2.5
                p.mul_(1 - group["lr"] * wd)
                if self.ef:        # x <- x - 2 u_t + u_{t-1}
                    u = update.float() * group["lr"]
                    p.add_(u, alpha=-2.0)
                    if "u_prev" in state:
                        p.add_(state["u_prev"])
                    state["u_prev"] = u
                else:
                    p.add_(update, alpha=-group["lr"])

class RotatedAdam(torch.optim.Optimizer):
    """Adam computed in a rotated basis (Jung, Shin & Lee, arXiv 2602.03515): EMAs of G G^T and
    G^T G, one warm-started power-iteration + QR step every `freq` steps, momentum kept in the
    original space, second moment in the rotated space. Sides longer than max_side are not
    rotated (the paper's unilateral variant for rectangular matrices)."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01, freq=10, max_side=2048):
        assert isinstance(params, list) and len(params) >= 1
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)
        self.freq, self.max_side = freq, max_side

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                g = p.grad.float()
                st = self.state[p]
                if len(st) == 0:
                    st["t"] = 0
                    st["m"] = torch.zeros_like(g)
                    st["v"] = torch.zeros_like(g)
                    m, n = g.shape
                    st["U"] = torch.eye(m, device=g.device) if m <= self.max_side else None
                    st["V"] = torch.eye(n, device=g.device) if n <= self.max_side else None
                    st["L"] = torch.zeros(m, m, device=g.device) if st["U"] is not None else None
                    st["R"] = torch.zeros(n, n, device=g.device) if st["V"] is not None else None
                st["t"] += 1
                t, U, V = st["t"], st["U"], st["V"]
                st["m"].lerp_(g, 1 - b1)
                if U is not None:
                    st["L"].lerp_(g @ g.T, 1 - b2)
                if V is not None:
                    st["R"].lerp_(g.T @ g, 1 - b2)
                if t == 1 or t % self.freq == 0:
                    if U is not None:
                        st["U"] = U = torch.linalg.qr(st["L"] @ U)[0]
                    if V is not None:
                        st["V"] = V = torch.linalg.qr(st["R"] @ V)[0]
                def rot(a):      # into the rotated basis
                    a = U.T @ a if U is not None else a
                    return a @ V if V is not None else a
                def unrot(a):    # back to the original basis
                    a = U @ a if U is not None else a
                    return a @ V.T if V is not None else a
                st["v"].lerp_(rot(g).square(), 1 - b2)
                upd = (rot(st["m"]) / (1 - b1 ** t)) / ((st["v"] / (1 - b2 ** t)).sqrt() + group["eps"])
                upd = unrot(upd)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(upd.type_as(p), alpha=-group["lr"])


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
# rule 4's mechanism: the logfile must contain everything needed to reproduce the run,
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
mbs = int(os.environ.get("MBS", 64))   # sequences per microbatch (env override for quick sweeps)
n_microbatches = batch_size // 1024 // mbs
assert n_microbatches * mbs * 1024 == batch_size, "MBS must divide the 512-sequence batch"
# ring of chunk slots for the continuous schedule; validation fills the whole ring per call
ring = max(2 * n_microbatches, 16) if ASYNC else n_microbatches
val_group = ring // n_microbatches          # batches per schedule.eval call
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
stage_mod = GPTStage(model, rank, world_size).cuda()
del model
if LOOP_STAGES:
    _loops = [int(v) for v in LOOP_STAGES.split(",")]
    assert len(_loops) == world_size and min(_loops) >= 1, "LOOP_STAGES needs one count >= 1 per stage"
    stage_mod.block.loop = _loops[rank]
# Rule 2 (per-stage parameter budget): every stage holds 5-25% of the body parameters, where the body
# excludes anything with a vocabulary-sized dimension (embeddings, anchor tables, LM heads).
_body = torch.tensor([float(sum(p.numel() for p in stage_mod.parameters() if VOCAB_SIZE not in p.shape))],
                     device=device)
_bodies = [torch.zeros_like(_body) for _ in range(world_size)]
dist.all_gather(_bodies, _body)
_shares = [float(b) / float(sum(_bodies)) for b in _bodies]
print0("body parameter share per stage: " + " ".join(f"{100 * x:.1f}%" for x in _shares), console=True)
assert all(0.05 <= x <= 0.25 for x in _shares), f"rule 2: a stage is outside 5-25% of body params: {_shares}"
ssn["mtp_w"] = torch.zeros((), dtype=torch.float32, device=device)   # MTP loss weight, set each step
if COMPILE and not CKPT:   # with CKPT only the block is compiled (GPTStage._block_fn)
    stage_mod.compile(dynamic=False)
print0(f"config: SSN_K={SSN_K} FWD_BITS={FWD_BITS} BWD_BITS={BWD_BITS} FWD_CLIP={FWD_CLIP} mbs={mbs}"
       f" microbatches={n_microbatches} ASYNC={ASYNC} ring={ring} COMPILE={COMPILE} LOOP={LOOP} LOOP_STAGES={LOOP_STAGES or '-'}"
       f" ATTN_FULL={ATTN_FULL} VE_DIM={VE_DIM} DENSE_MLP={DENSE_MLP} COOLDOWN_FRAC={COOLDOWN_FRAC}"
       f" TRAIN_STEPS={_env('TRAIN_STEPS', 9500)} PCA_STEP={PCA_STEP} PCA_EVERY={PCA_EVERY}"
       f" PCA_WINDOW={PCA_WINDOW} ROTADAM={ROTADAM} ROTADAM_LR={ROTADAM_LR} NORMUON={NORMUON} MUON_MU={MUON_MU}"
       f" EF={EF} MUON_LR={MUON_LR} ADAM_LR_SCALE={ADAM_LR_SCALE} WARMUP_STEPS={WARMUP_STEPS} LR_FLOOR={LR_FLOOR}"
       f" BIGRAM_DIM={BIGRAM_DIM} BIGRAM_ROWS={BIGRAM_ROWS} XSA={XSA} RESBM_DIM={RESBM_DIM}"
       f" MUON_HEAD={MUON_HEAD} DOC_MASK={DOC_MASK} LOGIT_ASYM={LOGIT_ASYM} LOGIT_SHIFT={LOGIT_SHIFT}"
       f" NGRAM_ROWS={NGRAM_ROWS} NGRAM_DIM={NGRAM_DIM} CKPT={CKPT} HADAMARD={HADAMARD} FFN_HIDDEN={FFN_HIDDEN}"
       f" VALUE_EMBED={VALUE_EMBED} SMEAR={SMEAR} MTP={MTP} SUB_LOCAL={SUB_LOCAL}"
       f" OPT_TRACK={OPT_TRACK} NS_ITERS={NS_ITERS} ASPECT_BOTH={ASPECT_BOTH} ROWNORM_PRE={ROWNORM_PRE}"
       f" WD_DECAY={WD_DECAY} EVAL_EMA={EVAL_EMA} ORTHO_INIT={ORTHO_INIT} MU_WARMUP={MU_WARMUP}"
       f" ANVIL={ANVIL} ANVIL_WD={ANVIL_WD} MAX_INFLIGHT={MAX_INFLIGHT} MLP_RECOMPUTE={MLP_RECOMPUTE}"
       f" ACT_MEM_BUDGET={ACT_MEM_BUDGET} PREV_ROW={PREV_ROW} NGRAM_HINT={NGRAM_HINT}"
       f" BWD_K={BWD_K} BWD_ROTATE={BWD_ROTATE} LEARN_BASIS={LEARN_BASIS} LEARN_BASIS_LR={LEARN_BASIS_LR}"
       f" wire_bytes_per_token={_fwd_bytes(8) / 8 + 2 + (BWD_K or SSN_K) * BWD_BITS / 8:.1f}"
       f" FWD_HI={FWD_HI} FWD_HI_BITS={FWD_HI_BITS}", console=True)
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
stage_in, stage_out = None, None
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
if ASYNC:
    assert (val_tokens // batch_size) % val_group == 0, "validation batches must fill whole rings"
    schedule = ScheduleContinuous1F1B(stage, n_microbatches=ring,
                                      loss_fn=lambda out, tgt: out,
                                      scale_grads=False)
else:
    schedule = Schedule1F1B(stage, n_microbatches=n_microbatches,
                            loss_fn=lambda out, tgt: out,
                            scale_grads=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = _env("TRAIN_STEPS", 3000)

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
                if ORTHO_INIT and w.ndim == 2:   # same norm as the default init, orthogonal rows/columns
                    target = w.norm()
                    torch.nn.init.orthogonal_(w)
                    w.mul_(target / w.norm())
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        elif name.endswith("xsa_gate"):
            w.zero_()    # gate starts closed: the model starts as plain attention
        elif name.endswith("ve_gate") or name.endswith("smear_gate") or name.endswith("hint_gain"):
            w.zero_()    # gates start closed: the model starts as before
        elif name == "basis":
            w.copy_(ssn["U"].float())   # start on the shared random basis
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    if stage_mod.hint_gain is not None:   # NGRAM_HINT: every trial starts with empty tables
        stage_mod.hint_tab.fill_(-1)
        stage_mod.hint_cnt.zero_()
    # create the optimizer(s): stage-conditional groups
    adamw_groups = []
    if stage_mod.is_first:
        adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.525))
    if stage_mod.is_last and not MUON_HEAD:
        adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.003))
    if stage_mod.is_first and stage_mod.ngram_proj is not None:
        adamw_groups.append(dict(params=[stage_mod.ngram_proj.weight], lr=0.1))
    if stage_mod.ve_proj is not None:
        adamw_groups.append(dict(params=[stage_mod.ve_proj.weight], lr=0.1))
    if stage_mod.bigram_proj is not None:
        adamw_groups.append(dict(params=[stage_mod.bigram_proj.weight], lr=0.1))
    xsa_params = [p for n, p in stage_mod.named_parameters() if n.endswith("xsa_gate")]
    if xsa_params:
        adamw_groups.append(dict(params=xsa_params, lr=0.01, weight_decay=0.0))
    if stage_mod.smear_gate is not None:   # [SMEAR, d]: same treatment as the other gates
        adamw_groups.append(dict(params=[stage_mod.smear_gate], lr=0.01125))
    adamw_groups.append(dict(params=[p for p in stage_mod.parameters()
                                     if p.ndim < 2 and not any(p is q for q in xsa_params)], lr=0.01125))
    for g in adamw_groups:
        g["lr"] *= ADAM_LR_SCALE
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    matrices = [p for p in stage_mod.block.parameters() if p.ndim >= 2]
    if stage_mod.mtp_proj is not None:
        matrices.append(stage_mod.mtp_proj.weight)
    for mod in (stage_mod.resbm_enc, stage_mod.resbm_dec):
        if mod is not None:
            matrices += [p for p in mod.parameters() if p.ndim >= 2]
    if ROTADAM:
        optimizer2 = RotatedAdam(matrices, lr=ROTADAM_LR)
    else:
        attn_ids = {id(p) for p in stage_mod.block.attn.parameters()}
        mlp_out_id = id(stage_mod.block.mlp.proj.weight)
        kinds = {p: ("attn" if id(p) in attn_ids else "mlp_out" if id(p) == mlp_out_id else "mlp")
                 for p in matrices}
        optimizer2 = Muon(matrices, lr=MUON_LR, weight_decay=0.05, normuon=bool(NORMUON), ef=bool(EF),
                          kinds=kinds)
    optimizers = [optimizer1, optimizer2]
    if stage_mod.basis is not None:
        optimizers.append(SPEL([stage_mod.basis], lr=LEARN_BASIS_LR * MUON_LR, mu=LEARN_BASIS_MU))
    if stage_mod.is_last and MUON_HEAD:
        optimizers.append(Muon([stage_mod.proj.weight], lr=MUON_LR * HEAD_MUON_SCALE, weight_decay=0.0))
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(stage_mod.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # learning rate schedule: decay from the start
    def set_hparams(step, cooldown_frac=1.0):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        eta = LR_FLOOR + (1 - LR_FLOOR) * eta
        if WARMUP_STEPS:
            eta *= min(1.0, (step + 1) / WARMUP_STEPS)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta
        for group in optimizer2.param_groups:  # Muon momentum warmup
            group["mu"] = 0.85 + (MUON_MU - 0.85) * min(step / MU_WARMUP, 1.0)
        if ANVIL:   # record #92's rail schedule, its step counts as fractions of its 1,194-step run
            warm, cd, engage = 240 / 1194 * train_steps, 50 / 1194 * train_steps, 514 / 1194 * train_steps
            if step < warm:
                rail = 0.85 + (step / warm) * 0.08
            elif step > train_steps - cd:
                rail = 0.93 - ((step - (train_steps - cd)) / cd) * 0.08
            else:
                rail = 0.93
            fast_beta, fast_weight = (0.85, 0.4385) if step >= engage else (rail, 1.0)
        for opt in optimizers:
            if isinstance(opt, Muon):
                opt.progress = progress
                if ANVIL:
                    opt.anvil_mu, opt.anvil_fast_beta, opt.anvil_fast_weight = rail, fast_beta, fast_weight


    ########################################
    #        Training and Validation       #
    ########################################

    # ---- data-driven basis (used when PCA_STEP > 0) ----
    def pca_switch_steps():
        s = PCA_STEP
        while s < train_steps:
            yield s
            if not PCA_EVERY:
                return
            s += PCA_EVERY

    def pca_tick(step):
        """Gather outbound statistics for PCA_WINDOW steps before each switch step; at the
        switch step, the top-K principal directions become this stage's outbound basis."""
        sw = list(pca_switch_steps())
        ssn["collect"] = any(x - PCA_WINDOW <= step < x for x in sw)
        if step in sw and ssn["cov"] is not None:
            cov = ssn["cov"].double()
            cov = (cov + cov.T) / 2
            evals, evecs = torch.linalg.eigh(cov)                 # ascending
            B = evecs[:, -SSN_K:].flip(-1).float()                # [d, K], orthonormal columns
            kept = (evals[-SSN_K:].sum() / evals.clamp(min=0).sum()).item()
            # Rotate within the subspace by a fixed random rotation: the same information gets
            # through, but it is spread evenly over the K coordinates instead of piling into the
            # first few, which the per-token scale and forward clipping of the codec assume.
            gen = torch.Generator().manual_seed(4242 + step)
            R = torch.linalg.qr(torch.randn(SSN_K, SSN_K, generator=gen, dtype=torch.float64))[0]
            B = (B.double() @ R.to(B.device)).float()
            ssn["pending"] = B.to(torch.bfloat16)
            ssn["cov"] = None
            print(f"stage {stage_mod.ve_index}: data-driven basis at step {step}, keeps {100 * kept:.1f}% "
                  f"of outbound energy (shared random basis keeps about {100 * SSN_K / MODEL_DIM:.0f}%)",
                  flush=True)

    # ---- continuous-schedule helpers (used when ASYNC=1) ----
    def next_val_step(s):
        """First step after s at which the frozen cadence validates (the segment must drain there)."""
        s += 1
        while not (s == train_steps or
                   s % (10 if WAN_MODE == "on" else (125 if s / train_steps < 0.9 else 25)) == 0):
            s += 1
        return s

    seg, seg_start, seg_end = None, 0, 0
    loaded = {}          # step -> (inputs, targets), fetched in order as the stream reaches them
    loaded_upto = [-1]

    def get_mb(g):
        """(args, kwargs, target) of stream position g in the current segment. Only the first
        rank (inputs) and the last rank (targets) read data; both walk the loader in step order."""
        if not (stage_mod.is_first or stage_mod.is_last):
            return (), {}, None
        st, i = seg_start + g // n_microbatches, g % n_microbatches
        while loaded_upto[0] < st:
            loaded_upto[0] += 1
            loaded[loaded_upto[0]] = next(train_loader)
            loaded.pop(loaded_upto[0] - 3, None)
        rows = slice(i * mbs, (i + 1) * mbs)
        if stage_mod.is_first:
            return (loaded[st][0][rows],), {}, None
        tgt = loaded[st][1][rows]
        return (), {"targets": tgt}, tgt

    # EVAL_EMA: fp32 shadow of every stage parameter; validation swaps it in
    ema_params = [p for p in stage_mod.parameters()]
    ema = [p.detach().float().clone() for p in ema_params] if EVAL_EMA > 0 else None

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
            if ema is not None and step > 0:   # validate the EMA weights (pipeline is drained here)
                raw_backup = [p.detach().clone() for p in ema_params]
                for p, e in zip(ema_params, ema):
                    p.data.copy_(e)
            with torch.no_grad():
                assert val_tokens % batch_size == 0
                for i in range(0, val_tokens // batch_size, val_group):
                    sl = slice(i * batch_size // 1024, (i + val_group) * batch_size // 1024)
                    if stage_mod.is_first:
                        schedule.eval(val_inputs[sl])
                    elif stage_mod.is_last:
                        losses = []  # filled with the per-microbatch losses
                        schedule.eval(target=val_targets[sl], losses=losses,
                                      targets=val_targets[sl], return_outputs=False)
                        val_loss += sum(l.float() for l in losses)
                    else:
                        schedule.eval()
            if ema is not None and step > 0:   # back to the training weights
                for p, r in zip(ema_params, raw_backup):
                    p.data.copy_(r)
                del raw_backup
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
        if WAN_MODE == "off" and step >= int(os.environ.get("STOP_AT", train_steps)):
            break   # short convergence probe: same LR schedule as the full run, stopped early

        # --------------- TRAINING SECTION -----------------
        if MTP:   # next-next-token loss weight: MTP at the start, 0 from 2/3 of training on
            ssn["mtp_w"].fill_(MTP * max(0.0, 1.0 - step / (2 * train_steps / 3)))
        if PCA_STEP and not stage_mod.is_last:
            pca_tick(step)
        if ASYNC:
            if seg is None:   # first step after a validation: open a segment that runs to the next one
                seg_start, seg_end = step, next_val_step(step)
                seg = schedule.segment(seg_end - seg_start, n_microbatches, get_mb)
            next(seg)         # runs until this step's last backward is done
            if step + 1 == seg_end:
                seg = None    # the generator has drained the pipeline
        else:
            inputs, targets = next(train_loader)
            if stage_mod.is_first:
                schedule.step(inputs)
            elif stage_mod.is_last:
                # targets= is microbatched by the schedule into GPTStage.forward
                schedule.step(target=targets, targets=targets, return_outputs=False)
            else:
                schedule.step()
        if step == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(step, COOLDOWN_FRAC)
        for opt in optimizers:
            opt.step()
        if ema is not None:   # warmed-up decay: the EMA tracks closely at the start
            d = min(EVAL_EMA, (1 + step) / (10 + step))
            torch._foreach_lerp_(ema, [p.detach().float() for p in ema_params], 1 - d)
        stage_mod.zero_grad(set_to_none=True)
        if MEM_REPORT and step + 1 == MEM_REPORT:
            print(f"MEM rank {rank}: peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB,"
                  f" reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB (MBS={mbs},"
                  f" MLP_RECOMPUTE={MLP_RECOMPUTE}, MAX_INFLIGHT={MAX_INFLIGHT})", flush=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
