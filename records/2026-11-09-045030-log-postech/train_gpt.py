"""
train_gpt_ECF3B2_nmb8_coverpipe.py -- train_gpt_ECF3B2_nmb8.py with reparam tokentopk (CoverPipe) in place of
ReparamSSN and a narrower model: blocks 0..6 on a 512-wide residual, the vector the wire carries, the embedding
factored at rank 256, the FFN widened to the cap; ~56 B/token received per rank (train_gpt_ECF3B2_nmb8.py: ~104).
3500 steps, COMP_LEN 78 (per token 70 general columns + 5 top-K values).

    WAN_MODE=off uv run torchrun --standalone --nproc_per_node=8 train_gpt_ECF3B2_nmb8_coverpipe.py    # loss run
    WAN_MODE=on  uv run torchrun --standalone --nproc_per_node=8 train_gpt_ECF3B2_nmb8_coverpipe.py    # timing run
    PARALLEL=ddp WAN_MODE=off uv run torchrun --standalone --nproc_per_node=1 train_gpt_ECF3B2_nmb8_coverpipe.py
                                                         # the loss run on one GPU (DDP twin, async emulated)

Every setting is fixed in this file (RUN_CONFIG below, the model and tokentopk constants and the wire codec section);
nothing else is read from the environment but WAN_MODE (and PARALLEL / TWIN_CHUNK for the twin). One file, no package
beyond the uv environment's torch / triton.

On top of train_gpt.py:
  * model (reparam, narrow residual): train_gpt.py's dense model with its embedding factored (V x 256 and a learned
    256 -> 512 lift), blocks 0..6 reading and writing a 512-wide residual (attention 1024 wide inside: q / k / v 512 ->
    1024, out 1024 -> 512), the last stage widening 512 -> 1024 by a learned Linear for its full-width block and the
    head, and the freed parameters in the FFN (FFN_HIDDEN, the most the cap allows)
  * architecture (modded-nanogpt family): gated XSA, sparse attention gate, mimetic V/O init, partial key offset,
    paired head attention, smear; each stage runs its block 6 times with the same weights (LOOP=6); stage-local
    token re-embedding of rank 32 on stages 1..7 (a stage adds E_i[t], in a fixed 32-dim subspace of the residual, to
    its input and subtracts it again before it sends, so it never crosses the wire)
  * optimizers: SOAP-Muon for the block matrices (norm control: cautious weight decay, radial brake, per-row u/w
    floor, radius pin; the basis refresh deferred behind the next pass), NAdam for the rest
  * validation scores the raw weights (Tail-EMA off: RUN_CONFIG's TAIL_EMA_TAUS is empty)
  * pipeline: asynchronous weight-stashed 1F1B that never drains (warmup gap 2), 8 microbatches of 64 sequences,
    activation recomputation (PP_RECOMPUTE=1) of the whole 64-sequence microbatch, no nanobatches; the last stage
    keeps its activations. The cut before each validation is planned from measured costs (PLAN_COSTS) and re-placed
    at run time from each rank's measured wait at the validation barrier (AsyncPP._adapt_cuts); the Python cyclic
    collector is frozen after the compile steps (its full collections scanned ~500k objects, 200 ms each)
  * wire: tokentopk of the boundary activation minus its token-id prediction (dense id tables at both ends): per token
    the general columns (alpha 0.9 of COMP_LEN), the largest entries of the rest with their indices CNS-coded, and the
    token id. Forward split PCA-EC at 35 B/token (the general block on column-aligned PCA axes, one shared table per
    message for the top-K values, the CNS words and token ids raw, the general ids once per message; the rate control
    corrects half the bits error per message, at most x2 on the step), backward entropy-coded dither quantization at
    21 B/token, both rANS-coded (a Triton coder in this file), WIRE_SLACK (the end ranks' single legs get the inner
    ranks' 56 B)

Every frozen region is byte-identical to train_gpt.py. Descends from the NanoGPT speedrun
(https://github.com/KellerJordan/modded-nanogpt, records/track_3_optimization/train_gpt_simple.py); this version
replaces data parallelism with real pipeline parallelism -- one stage per rank via torch.distributed.pipelining
plus simulated slow links via receiver-side delays.
"""

import os
import sys
import threading
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
import shutil
from pathlib import Path

# ===== RUN_CONFIG: this run's settings =====
# The code below reads its knobs from the environment (it is shared with experiments). The submission runs with
# WAN_MODE alone, so every other knob is fixed here, overriding whatever the environment holds. The wire codecs'
# settings are constants in their section (wire_setup).
RUN_CONFIG = {
    "SEED": "0",
    "TRAIN_STEPS": "3500",
    "STOP_STEP": "0",
    "COMPUTE_DTYPE": "bf16",
    # architecture
    "ARCH_XSA": "1", "ARCH_ATTN_GATE": "1", "ARCH_VO_INIT": "1", "ARCH_PKO": "1", "ARCH_PAIRED": "1",
    "ARCH_SMEAR": "1", "LOOP": "6",
    "ARCH_REEMB": "1", "REEMB_RANK": "32", "REEMB_LOCAL": "1",
    # optimizers and schedule
    "OPTIM": "soap_muon",
    "OPT_KW": "lr=0.0148,weight_decay=0.05,cautious='update',radial_outward=0.5,uw_floor=0.3825,rowfloor=True,"
              "radius_pin=True",
    "ADAM_KIND": "nadam",
    "LR_COOLDOWN_FRAC": "0.823", "LR_COOLDOWN_FRAC_ADAM": "0.487", "LR_POWER": "1.2",
    # Tail-EMA off (empty tau list): validation scores the raw weights (TailEMA.scored)
    "TAIL_EMA_TAUS": "", "TAIL_EMA_LAMBDAS": "0.8", "TAIL_EMA_SWEEP_FRAC": "0.5",
    # pipeline: async 1F1B with warmup gap 2, 8 microbatches of 64 sequences, recomputation (=1: the wire decode
    # is kept; =2 is not supported here, see GPTStage) of the whole microbatch, no nanobatches (ReparamSSN: stages 0-6
    # peak 57-61 GB on H200). PP_RECOMPUTE_LAST=0: the last stage keeps its activations (its backward follows its
    # forward with no optimizer step between; ReparamSSN: 59 GB, H200 measurement, same on H100).
    "PP_SCHEDULE": "async-gap2", "PP_MBS": "64", "PP_RECOMPUTE": "1", "PP_CHUNK": "0", "PP_RECOMPUTE_LAST": "0",
}
for _key, _value in RUN_CONFIG.items():
    os.environ[_key] = _value
# PLAN_COSTS: the async schedule plans its validation cuts (where each rank pauses so nobody idles at the
# frozen barrier) from a simulation with these per-stage costs, seconds per 64-sequence microbatch:
# F, B (recompute + backward), activation message into each rank, gradient message into each rank.
# F and B: ReparamSSN's medians over steps 2..21 on 8x H200 (this file's own F and B were not measured on a Hopper
# GPU). Messages: this file's meter times (bits / 200 Mb/s + 50 ms at 35 / 21 B/token, 56 B end legs), from its
# "measured costs" line on 8x RTX PRO 6000.
PLAN_COSTS = ([0.05293, 0.05559, 0.05723, 0.05583, 0.0576, 0.05636, 0.05639, 0.07207],
              [0.13067, 0.13112, 0.13575, 0.13108, 0.13713, 0.13247, 0.13599, 0.14488],
              [0.0, 0.14166, 0.14244, 0.14241, 0.14236, 0.14239, 0.14237, 0.19678],
              [0.19669, 0.10482, 0.10479, 0.10474, 0.10499, 0.10484, 0.10489, 0.0])
# ===== END RUN_CONFIG =====

# DETERMINISTIC=1: bitwise-reproducible runs for one SEED, for A/B-ing small changes. Set before
# torch loads: cuBLAS reads its workspace config at init, inductor its deterministic mode at import.
DETERMINISTIC = os.environ.get("DETERMINISTIC", "0") == "1"
if DETERMINISTIC:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TORCHINDUCTOR_DETERMINISTIC", "1")

import torch
if DETERMINISTIC:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.utils.checkpoint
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
#      Dense model (reparam tokentopk) #
########################################

VOCAB_SIZE = 50304
NUM_LAYERS = 8
MODEL_DIM = 1024
# COMPUTE_DTYPE=fp16: compute in fp16 instead of bf16, for GPUs without bf16 tensor cores (Turing, e.g. RTX 2080 Ti).
# The boundary tensors stay bf16 (the same wire and codecs); the trainable embeddings keep fp32 master weights and
# are cast per use, the Newton-Schulz iterations run in fp16 (optimizers/common.py too).
# No loss scaling: the loss is a sum over tokens, which keeps the gradients well above fp16's underflow.
COMPUTE_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16}[os.environ.get("COMPUTE_DTYPE", "bf16")]

# Reparam, as ReparamSSN spends its V x 160 embedding: train_gpt.py's dense model with the V x 1024 embedding factored
# as V x EMBED_RANK and a learned EMBED_RANK -> RESID_DIM lift, and FFN_HIDDEN taking what that frees. RESID_DIM < 1024
# narrows the residual of blocks 0..6, which is what crosses the wire (attention stays 1024 wide inside them), and the
# last stage widens RESID_DIM -> 1024 by a learned Linear before its full-width block and the head. The internal search
# (ffn_search, 3000-step proxy) found EMBED_RANK 256 / RESID_DIM 512 / FFN 12976 at the cap; with this file's ARCH_*
# parameters and its rank-32 re-embedding (11.3M) the largest hidden size under the cap is 11767 (203,822,957).
EMBED_RANK = 256
RESID_DIM = 512
FFN_HIDDEN = 11767
assert 0 < RESID_DIM <= MODEL_DIM

# Architecture variants (modded-nanogpt track 1 ports), all off by default: off is the optim SOTA
# bit for bit. ARCH_<NAME>=1 turns one on; <NAME>_LAYERS="0,3" picks the layers (= stages) of the
# per-layer ones. Every variant is stage-local: the wire (B/token) never changes. See ARCH_NOTES.md.
def _flag(name):
    return os.environ.get(name, "0") == "1"

def _layers(name, default):
    s = os.environ.get(name, default)
    return frozenset(int(i) for i in s.split(",") if i.strip())

# rule 1's cap, restated so build_gpt can fit FFN_HIDDEN under it before the frozen check runs
PARAM_CAP = 203_828_352
ALL_LAYERS = ",".join(map(str, range(NUM_LAYERS)))

# 1. Partial Key Offset (#169): after rotary, keys' stationary dims take the previous token's.
ARCH_PKO = _flag("ARCH_PKO")
PKO_LAYERS = _layers("PKO_LAYERS", ALL_LAYERS)
# 2. Multi-token prediction (#178): CE on targets t+1..t+3, weights [1,.5,.25->0] -> [1,.5->0] -> [1],
# phases ending at MTP_PHASE1 / MTP_PHASE2 of train_steps. Training loss only; val is next-token CE.
ARCH_MTP = _flag("ARCH_MTP")
MTP_PHASE1 = float(os.environ.get("MTP_PHASE1", 1 / 3))
MTP_PHASE2 = float(os.environ.get("MTP_PHASE2", 2 / 3))
# 3. Logit rescale (#181): A * sigmoid((z + B) / S) in place of the soft-cap, train and val alike.
ARCH_LOGIT_RESCALE = _flag("ARCH_LOGIT_RESCALE")
LOGIT_A = float(os.environ.get("LOGIT_A", 23.0))
LOGIT_B = float(os.environ.get("LOGIT_B", 5.0))
LOGIT_S = float(os.environ.get("LOGIT_S", 7.5))
# 4. Gated exclusive self-attention (#264): y <- y - tanh(alpha_h) <y, v^> v^, alpha zero-init.
ARCH_XSA = _flag("ARCH_XSA")
XSA_LAYERS = _layers("XSA_LAYERS", ALL_LAYERS)
# 5. Paired head attention (#191): heads h and h + H/2 attend as one 2T sequence.
ARCH_PAIRED = _flag("ARCH_PAIRED")
PAIRED_LAYERS = _layers("PAIRED_LAYERS", "0,2,4")
# 6. Sparse attention gate (#117): per-head sigmoid(W x[:12]) on the attention output, W zero-init.
ARCH_ATTN_GATE = _flag("ARCH_ATTN_GATE")
ATTN_GATE_LAYERS = _layers("ATTN_GATE_LAYERS", ALL_LAYERS)
# 7. Lightweight DC-MHA (#315): post-softmax, query-dependent rank-1 head mixing, w2 zero-init.
ARCH_DC = _flag("ARCH_DC")
DC_LAYERS = _layers("DC_LAYERS", str(NUM_LAYERS - 1))
# 8. Mimetic V/O init (#214): W_V = sqrt(beta) I, W_O = -sqrt(beta) I (+ noise); every block is full rank here.
ARCH_VO_INIT = _flag("ARCH_VO_INIT")
VO_INIT_LAYERS = _layers("VO_INIT_LAYERS", ALL_LAYERS)
VO_INIT_BETA = float(os.environ.get("VO_INIT_BETA", 0.05))
VO_INIT_NOISE = float(os.environ.get("VO_INIT_NOISE", 0.01))
# 9. Smear (#130), stage 0: x_t += lambda * sigmoid(W x_t[:12]) * e_{t-1} on the lifted embedding, before its
# norm (as upstream).
ARCH_SMEAR = _flag("ARCH_SMEAR")
# 10. Looped blocks: every stage runs its block LOOP times on shared weights (embed, lm head once;
# the wire is untouched). ARCH_LOOP_INJECT=1 re-injects the stage input before every pass after the
# first, x <- x + lambda * x0. One learnable lambda per stage, init LOOP_LAMBDA_INIT.
# LOOP_CKPT=1 checkpoints each pass (recompute in backward: activations ~1/LOOP).
LOOP = int(os.environ.get("LOOP", 1))
assert LOOP >= 1
ARCH_LOOP_INJECT = _flag("ARCH_LOOP_INJECT") and LOOP > 1   # LOOP=1 has no second pass to inject into
LOOP_LAMBDA_INIT = float(os.environ.get("LOOP_LAMBDA_INIT", 0.0))
LOOP_CKPT = _flag("LOOP_CKPT")
# 11. Re-embedding (track 1's embedding skip to every block, made stage-local): every stage in REEMB_LAYERS
# (default 1..7; stage 0 has the input embedding) owns a trainable embedding E_i [vocab, REEMB_RANK] and adds
# E_i[t] @ Q^T to its input right after the wire decode, from the token ids the wire already carries; Q [1024,
# REEMB_RANK] is a fixed seed-derived orthonormal basis of the dense residual (ReparamSSN's span(U)[:, :REEMB_RANK]
# moved to the 1024-dim basis), identical on every rank.
# Zero-initialised (the model starts as with ARCH_REEMB off), AdamW at REEMB_LR (stage 0's embedding lr),
# outside the tail EMA like stage 0's embedding. Untied: a shared table would owe its gradient over the wire.
# 7 x vocab x REEMB_RANK parameters (11.3M at 32); build_gpt cuts FFN_HIDDEN to stay under the cap.
# REEMB_LOCAL=1: the stage subtracts its embedding again before it sends, so the block reads x + E_i[t] but
# the boundary carries only x + the block's update: E_i never crosses the wire (the receiver could not
# predict it, so the codec would spend bits on it) and the stages' tables do not pile up in the residual.
ARCH_REEMB = _flag("ARCH_REEMB")
REEMB_LAYERS = _layers("REEMB_LAYERS", ",".join(map(str, range(1, NUM_LAYERS))))
assert 0 not in REEMB_LAYERS, "stage 0 already embeds its input"
REEMB_LR = float(os.environ.get("REEMB_LR", 0.525))
REEMB_LOCAL = _flag("REEMB_LOCAL")
REEMB_RANK = int(os.environ.get("REEMB_RANK", 32))
assert 0 < REEMB_RANK <= MODEL_DIM, f"REEMB_RANK must be in 1..MODEL_DIM ({MODEL_DIM}), got {REEMB_RANK}"
# Loop-muP (arXiv 2606.18524): each branch output x 1/LOOP, so the LOOP passes add one block's worth
# (shared weights make the passes' increments correlated: unscaled, the residual grows ~LOOP).
LOOP_MUP = _flag("LOOP_MUP") and LOOP > 1
if ARCH_PAIRED:   # upstream applies none of these on paired layers (q, k, v live on the 2T sequence there)
    PKO_LAYERS, XSA_LAYERS, DC_LAYERS = (s - PAIRED_LAYERS for s in (PKO_LAYERS, XSA_LAYERS, DC_LAYERS))
ARCH_GATE_DIMS = 12   # #117 / #130: 12 input dims was best (96 and full width were worse)

# New parameters train on AdamW with upstream's per-parameter settings: lr = 0.008 (its Adam base)
# x lr_mul, scaled by ARCH_LR_SCALE = our lm head lr / upstream's (0.003 / 0.008: track 3's 0.004
# x SSN's global 0.75, vs track 1's 0.008), so their ratios to our other AdamW groups match upstream's.
ARCH_LR_SCALE = float(os.environ.get("ARCH_LR_SCALE", 0.003 / 0.008))

def _arch_param(t, init, lr_mul=1.0, betas=(0.9, 0.99), wd=0.0):
    """A new parameter with its init(w, gen) (init_params calls it with a private generator) and its
    AdamW settings (upstream's lr_mul / betas / weight decay; see ARCH_LR_SCALE)."""
    p = nn.Parameter(t)
    p._arch_init = init
    p._arch_opt = dict(lr=0.008 * lr_mul * ARCH_LR_SCALE, betas=betas, weight_decay=wd)
    return p

# bf16 storage for the trainable embeddings; fp16 compute keeps fp32 master weights (an fp16 table loses Adam's
# small steps)
EMBED_DTYPE = torch.bfloat16 if COMPUTE_DTYPE == torch.bfloat16 else torch.float32

def reemb_basis(rank: int, dim: int) -> Tensor:
    """ARCH_REEMB's fixed basis Q [dim, rank] of a dim-wide residual, seed-derived (CPU), so every rank holds the
    same and no comm is owed."""
    gen = torch.Generator().manual_seed(1337)
    return torch.linalg.qr(torch.randn(dim, rank, generator=gen, device="cpu"))[0]

class ReEmbedding(nn.Module):
    """[vocab, r] table into the fixed r directions Q of the stage's dim-wide residual (ARCH_REEMB)."""
    def __init__(self, num_embeddings, rank, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, rank, dtype=EMBED_DTYPE))
        self.register_buffer("basis", reemb_basis(rank, dim), persistent=False)

    def forward(self, tokens):
        return F.embedding(tokens, self.weight).to(COMPUTE_DTYPE) @ self.basis.T.to(COMPUTE_DTYPE)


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

def _zeros(w, gen):
    w.zero_()

def _dc_init(w, gen):
    """#315 v1: rows 0:H (-> w1) tiny normal, rows H:2H (-> w2) zero, so DC is an exact no-op."""
    hidden, H = w.size(-1), w.size(0) // 2
    w.zero_()
    w[:H].normal_(std=(1 / hidden) ** 0.5 * 2 / (H + 2) * 0.01, generator=gen)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128, layer=0):
        super().__init__()
        self.num_heads = MODEL_DIM // head_dim   # MODEL_DIM wide even on a RESID_DIM residual
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)
        H = self.num_heads
        self.pko = ARCH_PKO and layer in PKO_LAYERS
        if self.pko:   # stationary dims of the chunk(2) half-truncated RoPE: 32:64 and 96:128
            stat = (self.rotary.angular_freq == 0).repeat(2)
            self.register_buffer("pko_mask", stat, persistent=False)
        self.paired = ARCH_PAIRED and layer in PAIRED_LAYERS
        assert not self.paired or H % 2 == 0
        self.xsa = ARCH_XSA and layer in XSA_LAYERS
        if self.xsa:
            self.xsa_alpha = _arch_param(torch.zeros(H), _zeros, betas=(0.9, 0.95))
        self.attn_gate = ARCH_ATTN_GATE and layer in ATTN_GATE_LAYERS
        if self.attn_gate:
            self.attn_gate_w = _arch_param(torch.zeros(H, ARCH_GATE_DIMS), _zeros, wd=0.005)
        self.dc = ARCH_DC and layer in DC_LAYERS
        if self.dc:   # #315 v1 weight generator: gelu(x W1^T) W2^T -> (w1, w2) per head
            dc_hidden = 2 * H
            self.dc_w1 = _arch_param(torch.empty(2 * H, dim),
                                     lambda w, gen: w.normal_(std=(2 / (dim + dc_hidden)) ** 0.5, generator=gen),
                                     lr_mul=0.25)
            self.dc_w2 = _arch_param(torch.empty(2 * H, dc_hidden), _dc_init, lr_mul=0.25)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if self.paired:
            # #191: heads h and h + H/2 interleave into one 2T sequence [h_1, h'_1, h_2, h'_2, ...]
            # (a pure view of the head-major layout). Rotary on the 2T positions staggers the pair
            # (2t, 2t+1); causal over 2T lets h at t see h' up to t-1, and h' at t see h up to t.
            q, k, v = (t.view(B, 2 * T, self.num_heads // 2, self.head_dim) for t in (q, k, v))
        q, k = self.rotary(q), self.rotary(k)
        if self.pko:   # #169: the stationary dims of key t carry key t-1's (key 0 keeps its own)
            k = torch.where(self.pko_mask, torch.cat([k[:, :1], k[:, :-1]], dim=1), k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        if self.dc:
            y = y + self._dc_correction(x, q, k, v)
        if self.paired:
            y = y.reshape(B, T, self.num_heads, self.head_dim)
        if self.xsa:   # #264: drop the component along the token's own (normalized) value
            vn = F.normalize(v, dim=-1, eps=1e-4)
            y = y - torch.tanh(self.xsa_alpha).type_as(y).view(1, 1, -1, 1) * (y * vn).sum(-1, keepdim=True) * vn
        if self.attn_gate:   # #117: per-head sigmoid gate from the first 12 dims of the normed input
            y = y * torch.sigmoid(F.linear(x[..., :ARCH_GATE_DIMS], self.attn_gate_w.type_as(x)))[..., None]
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

    def _dc_correction(self, x, q, k, v):
        """#315 post-only DC: out_g += w2_g(t) * sum_s (sum_h w1_h(t) P_h[t, s]) v_g[s], with the
        softmax probabilities P made explicit (upstream recomputes them in a Triton kernel)."""
        B, T, H = x.size(0), x.size(1), self.num_heads
        hidden = F.gelu(F.linear(x, self.dc_w1.type_as(x)), approximate="tanh")
        w1, w2 = F.linear(hidden, self.dc_w2.type_as(hidden)).view(B, T, 2, H).unbind(dim=2)
        w1 = F.rms_norm(w1.float(), (H,), eps=1e-6)
        qh, kh = q.transpose(1, 2).float(), k.transpose(1, 2).float()
        scores = (qh @ kh.transpose(-1, -2)) * 0.12
        causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        probs = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)   # [B, H, T, T]
        mix = torch.einsum("bth,bhts->bts", w1, probs)                         # [B, T, T]
        corr = torch.einsum("bts,bshd->bthd", mix.type_as(v), v)                # [B, T, H, D]
        return corr * w2.type_as(corr)[..., None]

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
    def __init__(self, dim: int, hdim: int, layer=0):
        super().__init__()
        self.attn = CausalSelfAttention(dim, layer=layer)
        self.mlp = MLP(dim, hdim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        if ARCH_LOOP_INJECT:   # upstream's `scalars` settings, like smear's lambda
            self.loop_lam = _arch_param(torch.empty(1), lambda w, gen: w.fill_(LOOP_LAMBDA_INIT), lr_mul=5.0)

    def forward(self, x: Tensor):
        if LOOP_MUP:
            x = x + self.attn(self.norm1(x)) * (1 / LOOP)
            x = x + self.mlp(self.norm2(x)) * (1 / LOOP)
            return x
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class Smear(nn.Module):
    """#130 on stage 0: x_t += lambda * sigmoid(W x_t[:12]) * e_{t-1}; W and lambda zero-init. Here x = e, the
    lifted embedding, before its norm (as upstream)."""
    def __init__(self):
        super().__init__()
        self.gate_w = _arch_param(torch.zeros(1, ARCH_GATE_DIMS), _zeros, lr_mul=0.01)
        self.lam = _arch_param(torch.zeros(1), _zeros, lr_mul=5.0)   # upstream's `scalars` group

    def forward(self, x, e):
        gate = self.lam.type_as(x) * torch.sigmoid(F.linear(x[:, 1:, :ARCH_GATE_DIMS], self.gate_w.type_as(x)))
        return torch.cat([x[:, :1], x[:, 1:] + gate * e[:, :-1]], dim=1)

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int, ffn_hidden: int = FFN_HIDDEN):
        super().__init__()
        # train_gpt.py's dense model, its V x model_dim embedding factored: V x EMBED_RANK and the lift; blocks
        # 0..num_layers-2 on the RESID_DIM residual, the last one (and the head) model_dim wide
        width = lambda i: RESID_DIM if i < num_layers - 1 else model_dim
        self.embed = nn.Embedding(vocab_size, EMBED_RANK).to(EMBED_DTYPE)
        self.lift = Linear(EMBED_RANK, RESID_DIM)
        self.norm1 = RMSNorm(RESID_DIM)
        self.blocks = nn.ModuleList([Block(width(i), ffn_hidden, layer=i) for i in range(num_layers)])
        if RESID_DIM < model_dim:
            self.widen = Linear(RESID_DIM, model_dim)   # the last stage's RESID_DIM -> model_dim
        self.proj = Linear(model_dim, vocab_size)  # stock full V x d head
        self.norm2 = RMSNorm(model_dim)
        if ARCH_SMEAR:
            self.smear = Smear()
        if ARCH_REEMB:
            self.reembed = nn.ModuleDict({str(i): ReEmbedding(vocab_size, REEMB_RANK, width(i))
                                          for i in sorted(REEMB_LAYERS)})
            for e in self.reembed.values():
                e.weight._arch_init = lambda w, gen: w.zero_()
                e.weight._arch_opt = dict(lr=REEMB_LR)

def build_gpt():
    """The GPT, with FFN_HIDDEN cut by the fewest units that bring ARCH_* parameters under the cap."""
    def count(hidden):
        with torch.device("meta"):
            return sum(p.numel() for p in GPT(VOCAB_SIZE, NUM_LAYERS, MODEL_DIM, hidden).parameters())
    on = [k for k, v in globals().items() if k.startswith("ARCH_") and v is True]
    if on:   # ARCH_X with its X_LAYERS, if it has one
        layers = {k: sorted(globals()[k[5:] + "_LAYERS"]) for k in on if k[5:] + "_LAYERS" in globals()}
        print0("ARCH on: " + ", ".join(f"{k}{layers.get(k, '')}" for k in on), console=True)
    if LOOP > 1:
        print0(f"LOOP {LOOP} passes per block, inject {ARCH_LOOP_INJECT}"
               + (f" (lambda init {LOOP_LAMBDA_INIT:g})" if ARCH_LOOP_INJECT else "")
               + f", Loop-muP {LOOP_MUP}, ckpt {LOOP_CKPT}",
               console=True)
    hidden, n = FFN_HIDDEN, count(FFN_HIDDEN)
    if n > PARAM_CAP:
        per_unit = n - count(FFN_HIDDEN - 1)
        hidden -= -(-(n - PARAM_CAP) // per_unit)
        print0(f"ARCH: {n:,} params > cap {PARAM_CAP:,}: FFN_HIDDEN {FFN_HIDDEN} -> {hidden} "
               f"(-{FFN_HIDDEN - hidden} x {per_unit:,} params)", console=True)
    return GPT(VOCAB_SIZE, NUM_LAYERS, MODEL_DIM, hidden)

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

# tokentopk (after prj-pp-communication's tokentopk, as train_gpt_internal.py's COMPRESSION=tokentopk), on the
# boundary activation minus its token-id prediction: r = x - m[id], m the EMA by token id of the decoded boundary
# vectors that both ends keep (the wire codecs' id tables, dense: ReparamSSN's id prediction moved to the residual's
# basis). Per token the wire carries GENERAL_R general columns of r (the GENERAL_R columns of largest L1 norm over the
# microbatch, the same for all its tokens), the TOPK largest-|r| entries of the other columns, those TOPK indices
# CNS-coded into CNS_WORDS 16-bit words, and the token id. The values are rescaled so the sparse reconstruction keeps
# the token's |r| (norm_keep, prj-pp's default). COMP_LEN is the payload's size in bf16 slots per token, which only
# shapes it here (GENERAL_R = GENERAL_ALPHA of it, TOPK the most that fit the rest with their CNS words); the forward
# codec sets the bytes. COMP_LEN 78 (70 general + 5 top-K values, 3 CNS words) leaves ~2.9 bits per value at
# 35 B/token (~2.2 at the gradient's 21 B). On the 1-GPU twin at 3500 steps it crossed 3.276 at step 3250 (3.2747).
# More coordinates beat more bits per value only down to ~3 bits: at 104 B/token COMP_LEN 135 (~3.3 bits) beat 92,
# but at 64 B/token COMP_LEN 92 (~2.9 bits) led 115 (~2.2 bits) by ~0.01 over steps 875-1250.
import math

COMP_LEN = 78
GENERAL_ALPHA = 0.9
NORM_KEEP = True

def _cns_words(h: int, k: int) -> int:
    return 0 if k == 0 else ((math.comb(h, k) - 1).bit_length() + 15) // 16

GENERAL_R = int(COMP_LEN * GENERAL_ALPHA)
TOPK = max(k for k in range(COMP_LEN - GENERAL_R + 1)
           if k + _cns_words(RESID_DIM - GENERAL_R, k) <= COMP_LEN - GENERAL_R)
CNS_H = RESID_DIM - GENERAL_R   # the per-token top-K's index space: the non-general columns
CNS_WORDS = _cns_words(CNS_H, TOPK)
N_VALUES = GENERAL_R + TOPK
# slots per token: [values (the GENERAL_R general columns, then the TOPK top-K entries; each in ascending column order) |
# CNS words | token id | general ids (the GENERAL_R ids in the first GENERAL_R tokens of every sequence, zero elsewhere)]
TOPK_WIDTH = N_VALUES + CNS_WORDS + 2

# CNS (combinatorial number system) index coder, after prj-pp-communication's cns_cuda.py, in torch + Triton (the
# environment has no nvcc / ninja for a CUDA extension). A token's K sorted indices c_1 < ... < c_K in [0, CNS_H) map
# to N = sum_j C(c_j, j) < C(CNS_H, K), carried as CNS_WORDS little-endian 16-bit limbs (one bf16 slot each).
# Bit-exact against Python big ints.
import triton
import triton.language as tl

_CNS_TABLE = {}
def cns_table(device) -> Tensor:
    """[H + 1, TOPK + 1, CNS_WORDS] int32: C(c, j) as 16-bit limbs (row H may overflow; never read)."""
    if device not in _CNS_TABLE:
        H = CNS_H
        rows = [[[(math.comb(c, j) >> (16 * l)) & 0xFFFF for l in range(CNS_WORDS)] for j in range(TOPK + 1)]
                for c in range(H + 1)]
        _CNS_TABLE[device] = torch.tensor(rows, dtype=torch.int32, device=device)
    return _CNS_TABLE[device]

def cns_encode(idx: Tensor) -> Tensor:
    """[..., K] ascending indices in [0, H) -> [..., CNS_WORDS] int16 words."""
    T = cns_table(idx.device)
    s = T[idx, torch.arange(1, TOPK + 1, device=idx.device)].sum(-2)   # [..., words], < K * 2^16
    for l in range(CNS_WORDS - 1):
        s[..., l + 1] += s[..., l] >> 16
        s[..., l] &= 0xFFFF
    return (s - ((s >> 15) & 1) * 65536).to(torch.int16)

@triton.jit
def _cns_decode_kernel(N_ptr, T_ptr, out_ptr, rows, H: tl.constexpr, K: tl.constexpr, NL: tl.constexpr,
                       LOGH: tl.constexpr, BLOCK: tl.constexpr):
    """Greedy combinadic per row: for j = K..1, the largest c with C(c, j) <= N (a fixed-length
    binary search), then N -= C(c, j). N_ptr is a [rows, NL] int32 working copy, consumed."""
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = r < rows
    for jj in range(K):
        j = K - jj
        lo = tl.full([BLOCK], 0, tl.int32) + (j - 1)   # C(j - 1, j) = 0 <= N
        hi = tl.full([BLOCK], H - 1, tl.int32)
        for _ in range(LOGH):
            mid = (lo + hi + 1) // 2
            tb = (mid * (K + 1) + j) * NL
            lt = tl.zeros([BLOCK], tl.int1)
            gt = tl.zeros([BLOCK], tl.int1)
            for i in tl.static_range(NL):   # compare C(mid, j) with N, most significant limb first
                a = tl.load(T_ptr + tb + NL - 1 - i, mask=m, other=0)
                b = tl.load(N_ptr + r * NL + NL - 1 - i, mask=m, other=0)
                und = ~(lt | gt)
                lt = lt | (und & (a < b))
                gt = gt | (und & (a > b))
            lo = tl.where(gt, lo, mid)
            hi = tl.where(gt, mid - 1, hi)
        tl.store(out_ptr + r * K + (j - 1), lo.to(tl.int64), mask=m)
        tb = (lo * (K + 1) + j) * NL
        borrow = tl.zeros([BLOCK], tl.int32)
        for l in tl.static_range(NL):
            d = tl.load(N_ptr + r * NL + l, mask=m, other=0) - tl.load(T_ptr + tb + l, mask=m, other=0) - borrow
            borrow = (d < 0).to(tl.int32)
            tl.store(N_ptr + r * NL + l, d + borrow * 65536, mask=m)
        tl.debug_barrier()

def cns_decode(words: Tensor) -> Tensor:
    """[..., CNS_WORDS] int16 words -> [..., K] int64 ascending indices in [0, H). Any input
    decodes to indices in range (the shape-inference pass feeds an uninitialized buffer)."""
    H, rows = CNS_H, words.numel() // CNS_WORDS
    N = (words.reshape(rows, CNS_WORDS).to(torch.int32) & 0xFFFF).contiguous()
    out = torch.empty(rows, TOPK, dtype=torch.int64, device=words.device)
    BLOCK = 128
    _cns_decode_kernel[(triton.cdiv(rows, BLOCK),)](N, cns_table(words.device), out, rows, H, TOPK, CNS_WORDS,
                                                    max(1, math.ceil(math.log2(H))), BLOCK)
    return out.view(*words.shape[:-1], TOPK)

# eager: Inductor cannot lower the uint16 <-> bf16 id bitcasts
@torch.compiler.disable
def encode(x: Tensor, tokens: Tensor) -> Tensor:
    """-> [mbs, 1024, TOPK_WIDTH] bf16: tokentopk of r = x - m[id] (TOPK_WIDTH's slots). Only the values carry the
    gradient (m is a constant table); the wire pack codes this send with the same table block (idp_predict)."""
    xf = x.float()
    m = idp_predict(xf.detach(), tokens)
    r = xf if m is None else xf - m
    ra = r.detach().abs()
    WS["id_e1"] += (r.detach() - r.detach().mean((0, 1))).square().sum().item()   # what the id prediction left
    gen_cols = ra.sum(dim=(0, 1)).topk(GENERAL_R).indices.sort().values                               # [R]
    idx = ra.index_fill(-1, gen_cols, float("-inf")).topk(TOPK, dim=-1).indices.sort(-1).values      # [mbs, 1024, K]
    vals = torch.cat([r[..., gen_cols], r.gather(-1, idx)], dim=-1)
    if NORM_KEEP:   # differentiable, as prj-pp's default
        rho = (vals.square().sum(-1, keepdim=True)
               / r.square().sum(-1, keepdim=True).clamp_min(1e-30)).clamp(1e-4, 1.0)
        vals = vals * rho.rsqrt()
    idx = idx - torch.searchsorted(gen_cols, idx)   # into the non-general index space: c - (general columns below c)
    assert x.shape[1] >= GENERAL_R, "the general ids need GENERAL_R tokens per sequence"
    gid = torch.zeros(*x.shape[:-1], dtype=torch.uint16, device=x.device)
    gid[:, :GENERAL_R] = gen_cols.to(torch.uint16)
    return torch.cat([vals.to(torch.bfloat16), cns_encode(idx).view(torch.bfloat16),
                      tokens.to(torch.uint16).view(torch.bfloat16).unsqueeze(-1),
                      gid.view(torch.bfloat16).unsqueeze(-1)], dim=-1)

def topk_dense(x: Tensor) -> Tensor:
    """[..., TOPK_WIDTH] payload -> its sparse reconstruction [..., RESID_DIM] fp32, differentiable in the values
    (decode; the sender's forward pack reproduces the receiver's decode with it)."""
    R = GENERAL_R
    ints = x[..., N_VALUES:].detach().contiguous().view(torch.int16)
    idx = cns_decode(ints[..., :CNS_WORDS])
    # clamp: torch's shape inference runs the stage once on an uninitialized recv buffer
    gen_cols = (ints[..., -1].reshape(-1)[:R].long() & 0xFFFF).clamp_(max=RESID_DIM - 1)
    # back to column ids: the CNS_H non-general columns in ascending order (stable sort, no sync)
    general = torch.zeros(RESID_DIM, dtype=torch.uint8, device=x.device).index_fill_(0, gen_cols, 1)
    idx = torch.argsort(general, stable=True)[:CNS_H][idx]
    v = x[..., :N_VALUES].float()
    out = torch.zeros(*x.shape[:-1], RESID_DIM, device=x.device)
    out = out.scatter(-1, gen_cols.expand(*x.shape[:-1], R), v[..., :R])
    return out.scatter(-1, idx, v[..., R:])

@torch.compiler.disable
def wire_tokens(x: Tensor) -> Tensor:
    """The token ids alone from a wire payload (PP_RECOMPUTE=2 needs them outside decode)."""
    # clamp: torch's shape inference runs the stage once on an uninitialized recv buffer
    return x[..., N_VALUES + CNS_WORDS].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)

@torch.compiler.disable
def decode(x: Tensor):
    """[mbs, 1024, TOPK_WIDTH] off the wire -> (m[id] + the sparse reconstruction [mbs, 1024, RESID_DIM], token ids),
    m the receiver's id table at the block the wire unpack read from this message's header (idp_receive)."""
    tokens = wire_tokens(x)
    xh = topk_dense(x)
    cur = idp_rx.pop("cur", None)   # None: shape inference's uninitialized buffer
    if cur is not None:
        xh = idp_receive(xh, tokens, *cur)
    return xh.to(COMPUTE_DTYPE), tokens

########################################
#        rANS entropy coder           #
########################################
# rANS entropy coding for the EC codecs (EC_CODER=rans), in place of their Huffman codes: each symbol costs
# -log2 p bits instead of a whole number of bits (a Huffman code spends >= 1 bit on a symbol, which at ~2 bits per
# value, with most symbols zero, is ~0.15 bit per value above the entropy), and the stream needs no per-token code
# length for parallel decoding (2 B per token in the Huffman layout).
#
# The coder is our own, in Triton (the torch_ans package's rans32_16 family, re-implemented so the script needs no
# package beyond torch): uint32 states in [2^16, 2^32), uint16 stream words, frequencies in RANS_PRECISION = 15 bits,
# symbols outside a table's range coded as the table's tail symbol followed by a 16-bit bypass word. One stream per
# sequence of the microbatch, each with LANES = 32 interleaved states (symbol i of the stream goes to state i % 32),
# one Triton program per stream walking its symbols 32 at a time, so a [16, 1024, 160] message is 16 x 32 states
# coded in parallel; the final states cost 4 B per lane (0.125 B per token at 32 lanes and 1024 tokens).
#
# Stream layout: [32 x uint32 final states][uint16 words in the encoder's emission order]. The encoder walks the
# symbols backwards and appends words forward; the decoder walks forwards and reads the words from the end. Per step
# of 32 symbols the encoder first emits the bypass words, then the renormalization words, each in descending lane
# order; so the decoder reads renormalization words, then bypass words, each in ascending lane order.
#
# Tables: the frequencies are quantized here (each symbol and the bypass tail >= 1, summing to 2^15) and sent as
# int16 over each table's used range (table_slots), so both ends build the same cdf. The table of symbol i of a
# stream is i % period (forward: period k, one table per value position of a token; gradient: period 1).

PRECISION = 15
LANES = 32
_inverse = []   # (cdfs, version, inverse table) of the last few cdfs decoded with, the tensors held so ids stay unique


def rans_quantize(hist: Tensor) -> Tensor:
    """counts [tables, S] (S values, then the bypass tail) -> frequencies [tables, S] int32, each >= 1, rows summing
    to 2^PRECISION (the remainder of the rounding goes to each row's most frequent symbol)."""
    n, S = hist.shape
    total = 1 << PRECISION
    p = hist.double() / hist.double().sum(1, keepdim=True)
    f = 1 + torch.floor(p * (total - S)).long()
    f[torch.arange(n), f.argmax(1)] += total - f.sum(1)
    return f.int()


def rans_table_slots(freqs: Tensor) -> Tensor:
    """frequencies [tables, S] -> int16 side information: each table's first and last symbol above the minimum
    frequency 1, then those ranges' frequencies (most of +-EC_M is never used: ~20 KB instead of 136 KB at F2)"""
    big = freqs > 1
    idx = torch.arange(freqs.shape[1], device=freqs.device)
    lo, hi = big.int().argmax(1), freqs.shape[1] - 1 - big.flip(1).int().argmax(1)
    keep = (idx[None] >= lo[:, None]) & (idx[None] <= hi[:, None])
    out = torch.cat([torch.stack([lo, hi], 1).flatten(), freqs[keep]]).to(torch.int16)
    return torch.cat([out, out.new_zeros(out.numel() % 2)])   # even: the fields after it stay int32-aligned


def rans_table_from_slots(slots: Tensor, tables: int, S: int) -> tuple[Tensor, int]:
    """inverse of table_slots: int16 slots (more may follow) -> (frequencies [tables, S] int32, slots used, even)"""
    lo, hi = slots[:2 * tables].long().view(tables, 2).unbind(1)
    n = 2 * tables + int((hi - lo + 1).sum())
    idx = torch.arange(S, device=slots.device)
    keep = (idx[None] >= lo[:, None]) & (idx[None] <= hi[:, None])
    freqs = torch.ones(tables, S, dtype=torch.int32, device=slots.device)
    freqs[keep] = slots[2 * tables:n].int()
    return freqs, n + n % 2


def rans_cdf(freqs: Tensor) -> Tensor:
    """frequencies [tables, S] -> cdf rows [tables, S + 1] int32 (0 .. 2^PRECISION)"""
    return torch.cat([freqs.new_zeros(len(freqs), 1), freqs.cumsum(1)], 1).int()


def rans_lengths(freqs: Tensor) -> Tensor:
    """frequencies -> ideal code lengths in bits (float), for the rate controls' estimates"""
    return PRECISION - torch.log2(freqs.double()).float()


@triton.jit
def _encode_kernel(q_ptr, cdf_ptr, words_ptr, states_ptr, nwords_ptr, n, period, S, lo, W,
                   LANES: tl.constexpr, PREC: tl.constexpr):
    stream = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, LANES)
    x = tl.full((LANES,), 1 << 16, tl.int64)
    ptr = tl.sum(tl.zeros((LANES,), tl.int64), 0)                # words emitted so far
    base = words_ptr + stream * W
    T = tl.cdiv(n, LANES)
    for i in range(0, T):
        idx = (T - 1 - i) * LANES + lane                         # backwards: the decoder walks forwards
        mask = idx < n
        v = tl.load(q_ptr + stream * n + idx, mask=mask, other=0).to(tl.int64)
        s = v - lo
        outside = (s < 0) | (s > S - 2)
        sym = tl.where(outside, S - 1, s)                         # outside the table: the tail, then 16 bits
        row = cdf_ptr + (idx % period).to(tl.int64) * (S + 1) + sym
        c = tl.load(row, mask=mask, other=0).to(tl.int64)
        f = tl.load(row + 1, mask=mask, other=1).to(tl.int64) - c
        f = tl.where(mask, f, 1)
        # the bypass word (its inverse runs last in the decoder): emit the state's low 16 bits, put v there
        byp = mask & outside
        e = byp.to(tl.int32)
        off = tl.sum(e, 0) - tl.cumsum(e, 0)                      # descending lane order
        tl.store(base + ptr + off, (x & 0xFFFF).to(tl.int16), mask=byp)
        ptr += tl.sum(e, 0)
        x = tl.where(byp, ((x >> 16) << 16) | (v & 0xFFFF), x)
        # the symbol: renormalize (at most one word: x < 2^32), then x -> (x / f) << 15 + x % f + c
        emit = mask & (x >= (f << (32 - PREC)))
        e = emit.to(tl.int32)
        off = tl.sum(e, 0) - tl.cumsum(e, 0)
        tl.store(base + ptr + off, (x & 0xFFFF).to(tl.int16), mask=emit)
        ptr += tl.sum(e, 0)
        x = tl.where(emit, x >> 16, x)
        x = tl.where(mask, ((x // f) << PREC) + (x % f) + c, x)
    tl.store(states_ptr + stream * LANES + lane, x.to(tl.int32))  # the uint32 bits
    tl.store(nwords_ptr + stream, ptr.to(tl.int32))


@triton.jit
def _decode_kernel(out_ptr, cdf_ptr, inv_ptr, words_ptr, states_ptr, nwords_ptr, n, period, S, lo, W,
                   LANES: tl.constexpr, PREC: tl.constexpr):
    stream = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, LANES)
    x = tl.load(states_ptr + stream * LANES + lane).to(tl.uint32).to(tl.int64)   # the uint32 bits
    ptr = tl.load(nwords_ptr + stream).to(tl.int64)               # read from the end, backwards
    base = words_ptr + stream * W
    T = tl.cdiv(n, LANES)
    for t in range(0, T):
        idx = t * LANES + lane
        mask = idx < n
        table = (idx % period).to(tl.int64)
        slot = x & ((1 << PREC) - 1)
        sym = tl.load(inv_ptr + table * (1 << PREC) + slot, mask=mask, other=0).to(tl.int64)
        row = cdf_ptr + table * (S + 1) + sym
        c = tl.load(row, mask=mask, other=0).to(tl.int64)
        f = tl.load(row + 1, mask=mask, other=1).to(tl.int64) - c
        x = tl.where(mask, f * (x >> PREC) + slot - c, x)
        # renormalize: ascending lane order
        need = mask & (x < (1 << 16))
        e = need.to(tl.int32)
        pos = ptr - 1 - (tl.cumsum(e, 0) - e)
        w = tl.load(base + pos, mask=need, other=0).to(tl.int64) & 0xFFFF
        ptr -= tl.sum(e, 0)
        x = tl.where(need, (x << 16) | w, x)
        # the tail symbol: its 16 bypass bits are the state's low half, then a word refills it
        byp = mask & (sym == S - 1)
        v = x & 0xFFFF
        e = byp.to(tl.int32)
        pos = ptr - 1 - (tl.cumsum(e, 0) - e)
        w = tl.load(base + pos, mask=byp, other=0).to(tl.int64) & 0xFFFF
        ptr -= tl.sum(e, 0)
        x = tl.where(byp, ((x >> 16) << 16) | w, x)
        val = tl.where(byp, v - ((v >> 15) << 16), sym + lo)      # the 16 bits, signed
        tl.store(out_ptr + stream * n + idx, val.to(tl.int32), mask=mask)


def _inverse_table(cdfs: Tensor) -> Tensor:
    """cdf rows [tables, S + 1] -> the symbol of each slot 0 .. 2^PRECISION - 1, [tables, 2^PRECISION] int16"""
    for c, version, inv in _inverse:
        if c is cdfs and version == cdfs._version:
            return inv
    slots = torch.arange(1 << PRECISION, device=cdfs.device, dtype=torch.int32)
    inv = (torch.searchsorted(cdfs.contiguous(), slots.expand(len(cdfs), -1).contiguous(), right=True) - 1)
    inv = inv.to(torch.int16).contiguous()
    _inverse.append((cdfs, cdfs._version, inv))
    del _inverse[:-8]
    return inv


def rans_encode(q: Tensor, period: int, cdfs: Tensor, lo: int) -> tuple[Tensor, Tensor]:
    """q [streams, n] integer levels, symbol i of a stream coded with table i % period of cdfs [tables, S + 1]
    (from rans_cdf()); the tables cover lo .. lo + S - 2, anything else goes by bypass -> (bytes uint8 [total], bytes per
    stream int32)"""
    streams, n = q.shape
    S = cdfs.shape[1] - 1
    W = 2 * n + 2                                                  # words: at most a renormalization + a bypass each
    words = torch.empty(streams, W, dtype=torch.int16, device=q.device)
    states = torch.empty(streams, LANES, dtype=torch.int32, device=q.device)
    nwords = torch.empty(streams, dtype=torch.int32, device=q.device)
    _encode_kernel[(streams,)](q.to(torch.int32).contiguous(), cdfs.contiguous(), words, states, nwords, n, period,
                               S, lo, W, LANES=LANES, PREC=PRECISION, num_warps=1)
    nbytes = 4 * LANES + 2 * nwords
    body = torch.cat([states.view(torch.uint8), words.view(torch.uint8)], 1)
    keep = torch.arange(body.shape[1], device=q.device)[None, :] < nbytes[:, None]
    return body[keep], nbytes


def rans_decode(data: Tensor, nbytes: Tensor, n: int, period: int, cdfs: Tensor, lo: int) -> Tensor:
    """inverse of encode: bytes, bytes per stream, symbols per stream n (the stream does not carry it), period,
    cdfs -> q [streams, n] int64"""
    streams = len(nbytes)
    nbytes = nbytes.to(torch.int64)
    width = -(-int(nbytes.max()) // 4) * 4
    body = torch.zeros(streams, width, dtype=torch.uint8, device=data.device)
    keep = torch.arange(width, device=data.device)[None, :] < nbytes[:, None]
    body[keep] = data[:int(nbytes.sum())]
    states = body[:, :4 * LANES].contiguous().view(torch.int32)
    words = body[:, 4 * LANES:].contiguous().view(torch.int16)
    nwords = ((nbytes - 4 * LANES) // 2).to(torch.int32)
    out = torch.empty(streams, n, dtype=torch.int32, device=data.device)
    S = cdfs.shape[1] - 1
    _decode_kernel[(streams,)](out, cdfs.contiguous(), _inverse_table(cdfs), words, states, nwords, n, period, S,
                               lo, words.shape[1], LANES=LANES, PREC=PRECISION, num_warps=1)
    return out.long()


########################################
#             Wire codecs              #
########################################
# The stage boundaries' codecs (the compression/ package of the internal repo, cut down to this run's settings).
#
# Token-id prediction (dense): the receiver knows each token's id, so the part of a boundary vector the id predicts
#   need not be sent. Both ends keep an EMA, by token id, of the decoded boundary vectors (RESID_DIM wide; the sender
#   reproduces the receiver's decode) and encode takes its tokentopk of x - m[id]; decode adds m[id] back. The table
#   moves in blocks of ID_BLOCK training sends, and a send of block b predicts with the table folded through block
#   b - ID_LAG, so both ends use the same table although the receiver sees the sends out of order (async validation).
# Forward, split PCA-EC of the tokentopk values [general (R) | top-K (K)] (compression/topk_ec.py of the internal
# repo, on rANS): one level spacing per message, delta = step x the rms of the message's values (both blocks),
# symbols round(y / delta), symbols past +-EC_M as the tail symbol + 16 raw bits.
#   * general block: classic transform coding (mean removal + PCA rotation, which the signal-processing literature
#     calls the KLT, + entropy-coded uniform scalar quantization; Goyal, Zhuang and Vetterli 2000), each axis with its
#     own probability table, on column-ALIGNED axes: the codec keeps a reference set of R column ids (the general
#     columns of the message it was built from); a message's general columns in the set take their reference axis and
#     new ones take the departed ones' axes (in id order), so a change in the set moves only those columns. y = (a -
#     mu) @ Rot, Rot the eigenvectors of the aligned values' second moment (largest first), mu their mean, rebuilt
#     with the reference set from the message being sent every EC_REFRESH training sends (and the first two) and
#     carried in that message and the next EC_SIDE_WINDOW - 1 (billed). The receiver keeps the last EC_KEEP versions.
#   * top-K block: no fixed axes (each token's K largest entries sit at its own columns): no mean, no rotation, one
#     probability table shared by the K slots, built from each message at its step and sent with it.
#   * the CNS words and the token ids cross raw (2 B each per token), the general ids once per message.
#   * rate control to EC_BYTES per token: the code lengths at the previous message's step (the top-K table rebuilt
#     from this message) give its bits per value b, and the step goes x 2^((b - target) / 2), at most x 2 either way:
#     half the error per message, one bit per halving of the step where few symbols escape (a full correction
#     overshoots where many do: Jihun's pca_ec on WIRE_SLACK's boundary bounced between the step floor and 2.0). A
#     rebuild fits the step with lengths built at that step (up to 3 rounds); between rebuilds a step more than
#     2^EC_DRIFT off the one the lengths were built for triggers a rebuild (training sends, at most once per
#     EC_SIDE_WINDOW sends). Val sends never rebuild (a val pass could move the version past the receiver's window).
# Backward EC: the same message-step coder on the gradient without mean removal or rotation (its channel mean is ~0
#   and its coordinates nearly uncorrelated), one table for all axes rebuilt from each message and sent with it,
#   subtractive dither (q = round(g / delta + u), g_hat = (q - u) delta, u a counter hash of a per-message seed
#   both ends compute bit-exactly): unbiased, error uniform with variance delta^2 / 12.
# Both legs are rANS-coded (rans_* below): one stream per sequence, 32 interleaved states.
# WIRE_SLACK: rank r receives boundary r-1's forward and boundary r's gradient, but rank 7 only the forward of
#   boundary 6 and rank 0 only the gradient of boundary 0; those two legs get the busiest inner rank's bytes per
#   token, so every rank receives the same and the step time (set by the busiest inbound wire) does not change.
import contextlib
import types

WC = types.SimpleNamespace()   # the wire codecs' configuration; wire_setup() fills it


def wire_setup(n_values: int, general: int, rank: int = None):
    """This run's codec settings for tokentopk boundary tensors of n_values values, the first `general` of them the
    general columns (+ the CNS words, the token id and the general ids), every state reset.
    rank: the pipeline stage of this process (default: the process group's)."""
    WC.N_VALUES = n_values
    WC.GENERAL = general
    WC.RANK = rank
    # budgets per boundary (boundary i = stage i | i+1), bytes per token, then WIRE_SLACK
    WC.EC_BYTES_B = [35.0] * 7                         # forward: ~2.9 bits per value (ReparamSSN's F3: 64 B)
    WC.BWD_EC_BYTES_B = [21.0] * 7                     # gradient: ~2.2 bits per value (ReparamSSN's B2: 40 B)
    load = max(WC.EC_BYTES_B[r - 1] + WC.BWD_EC_BYTES_B[r] for r in range(1, 7))
    WC.EC_BYTES_B[6], WC.BWD_EC_BYTES_B[0] = load, load

    # forward split PCA-EC
    WC.EC_STEP = 0.42                                  # the first message's level spacing, in rms units
    WC.EC_STEP_FLOOR = 0.005
    WC.EC_M = math.ceil(n_values ** 0.5 / 0.06) + 1    # table range +-EC_M (the step's floor with a budget, 0.06)
    WC.EC_S = 2 * WC.EC_M + 2                          # symbols per axis: -EC_M .. EC_M, then the tail
    WC.EC_ESC = 2 * WC.EC_M + 1                        # the tail symbol (16 raw bits follow)
    WC.EC_REFRESH = 800                                # training sends between rebuilds (100 steps of 8)
    WC.EC_SIDE_WINDOW = 32                             # sends that carry a new version's side information
    WC.EC_DRIFT = 0.25                                 # log2 step drift that rebuilds the code (~19%)
    WC.EC_KEEP = 4                                     # codec versions the receiver holds
    WC.EC_MAGIC = 0x5EC2
    WC.EC_HEAD = 12                                    # slots: int32 [magic, flags, stream bytes, version, delta, block]
    WC.GEN_SLOTS = general + general % 2               # general ids, int16, padded even (the int32 fields stay aligned)
    # the reference ids, Rot fp32, mu fp32, then the general axes' frequency tables as int16 over each axis' used
    # range (rans_table_slots); the top-K table as int16 over its used range, in every message
    WC.EC_SIDE = WC.GEN_SLOTS + 2 * general * general + 2 * general + general * (WC.EC_S + 2) + 1
    WC.TK_TABLE = WC.EC_S + 3

    # token-id prediction
    WC.ID_BLOCK = 8                                    # accumulated sends per table block (one step of 8)
    WC.ID_LAG = 2                                      # blocks between the table a send uses and its own
    WC.ID_HL = 80.0                                    # EMA half-life, sends (10 steps)
    WC.ID_KAPPA = 4.0                                  # shrinkage of rare ids to the table's mean, in tokens
    WC.ID_DECAY = 0.5 ** (WC.ID_BLOCK / WC.ID_HL)

    # backward EC
    WC.BWD_EC_STEP = 0.42
    WC.BWD_EC_M = 255                                  # escapes rare up to ~6 bits per value
    WC.BWD_EC_ESC = 2 * WC.BWD_EC_M + 1
    WC.BWD_EC_S = 2 * WC.BWD_EC_M + 2                  # symbols: -BWD_EC_M .. BWD_EC_M, the tail
    WC.BWD_EC_MAGIC = 0x5EC1
    WC.BWD_EC_HEAD = 8                                 # slots: int32 [magic, stream bytes, dither seed, delta]

    WC.LOG_EVERY = 800                                 # a WIRE line every 800 forward sends
    WC.ACTIVE = True
    WC.training = True
    for state in (tk_tx, tk_rx, bwd_tx, idp_tx, idp_rx):
        state.clear()
    wire_stats_reset()
    return WC


def wire_rank() -> int:
    """This process's pipeline stage."""
    return WC.RANK if WC.RANK is not None else torch.distributed.get_rank()


def wire_set_training(flag: bool):
    """Whether the next forward send is a training microbatch (True) or a validation one (False): val sends
    never rebuild the forward codec nor go into the id tables."""
    WC.training = flag


def wire_payload_numel(t: Tensor) -> int:
    """Elements of the forward leg's payload for a raw boundary tensor like t (the gradient leg returns the
    gradient of that payload, so it pads its own to this size): the most tk_pack lays out, the values sent as they
    are (the codes never take more)."""
    rows, width = t.numel() // t.shape[-1], t.shape[-1]
    k = WC.N_VALUES
    return (WC.EC_HEAD + WC.EC_SIDE + WC.TK_TABLE + WC.GEN_SLOTS + rows * (width - k - 1) + 2 * t.shape[0]
            + rows * k)


def wire_describe() -> str:
    return (f"wire codecs: entropy coder rANS (32 lanes), tokentopk {WC.GENERAL} general + {WC.N_VALUES - WC.GENERAL}"
            f" top-K values ({CNS_WORDS} CNS words) per token of x - m[id] (dense id prediction: block {WC.ID_BLOCK},"
            f" lag {WC.ID_LAG}, half-life {WC.ID_HL:g} sends, kappa {WC.ID_KAPPA:g}), fwd split PCA-EC bytes"
            f" {WC.EC_BYTES_B} step per message (general on column-aligned axes, center 1 rotate 1; one top-K table"
            f" per message; half the bits error per message, x2 at most), bwd EC bytes {WC.BWD_EC_BYTES_B} dither,"
            f" WIRE_SLACK")


# ---- wire statistics: a WIRE line every LOG_EVERY forward sends (bytes per token on each leg; bits per value,
# relative error and level spacing per leg; the energy left after the id prediction, E1/E0) ----
WS = {}


def wire_stats_fresh() -> dict:
    return dict(calls=0, fwd_bytes=0, fwd_rows=0, bwd_bytes=0, bwd_rows=0, err=0.0, err_n=0, bits=0, values=0,
                step=0.0, bwd_err=0.0, bwd_err_n=0, bwd_bits=0, bwd_values=0, bwd_step=0.0, id_e0=0.0, id_e1=0.0)


def wire_stats_reset():
    WS.clear()
    WS.update(wire_stats_fresh())


def wire_stats_log(rows: int, nbytes: int, backward: bool):
    WS["bwd_bytes" if backward else "fwd_bytes"] += nbytes
    WS["bwd_rows" if backward else "fwd_rows"] += rows
    if not backward:
        WS["calls"] += 1
        if WS["calls"] % WC.LOG_EVERY == 0 and WS["fwd_rows"]:
            line = (f"WIRE stage {wire_rank()} sends:{WS['calls']} fwd B/token:{WS['fwd_bytes'] / WS['fwd_rows']:.2f}"
                    + (f" bwd B/token:{WS['bwd_bytes'] / WS['bwd_rows']:.2f}" if WS["bwd_rows"] else ""))
            if WS["values"]:
                line += (f" ec bits/value:{WS['bits'] / WS['values']:.3f} rel_err:{WS['err'] / WS['err_n']:.5f}"
                         f" step:{WS['step']:.4f}")
            if WS["id_e0"]:
                line += f" id E1/E0:{WS['id_e1'] / WS['id_e0']:.4f}"
            if WS["bwd_values"]:
                line += (f" bwd ec bits/value:{WS['bwd_bits'] / WS['bwd_values']:.3f}"
                         f" rel_err:{WS['bwd_err'] / WS['bwd_err_n']:.5f} step:{WS['bwd_step']:.4f}")
            print(line, flush=True)
            for key in WS:
                WS[key] = 0 if key != "calls" else WS[key]


# ---- token-id prediction tables (dense: m [V, RESID_DIM]) ----
# m = (S + ID_KAPPA mean) / (n + ID_KAPPA), S <- g S + (the block's sum of decoded vectors by id), n likewise,
# g = 2^(-ID_BLOCK / ID_HL). A message that arrives after its block was folded is added with its decay. The two
# ends' tables agree to float rounding (index_add_ on CUDA), ~1e-7 of |m|, far below the bf16 output.
IDP_V = 50304   # the padded vocabulary


class IdTable:
    """One end's EMA of decoded vectors by token id, in blocks (ID_BLOCK accumulated sends each)."""

    def __init__(self):
        self.S = self.n = None      # folded through block self.base
        self.base = -1
        self.part = {}              # block -> (S, n) not folded yet
        self.snap = {}              # version -> m [V, k]
        self.late = 0               # messages that arrived after their block was folded
        self.stale = 0              # messages whose table version was no longer kept

    def add(self, b: int, x: Tensor, ids: Tensor):
        ones = torch.ones(len(ids), device=x.device)
        if b <= self.base:          # its block is folded: add it with the decay since
            g = WC.ID_DECAY ** (self.base - b)
            self.S.index_add_(0, ids, x, alpha=g)
            self.n.index_add_(0, ids, ones, alpha=g)
            self.late += 1
            return
        if b not in self.part:
            self.part[b] = (torch.zeros(IDP_V, x.shape[1], device=x.device), torch.zeros(IDP_V, device=x.device))
        S, n = self.part[b]
        S.index_add_(0, ids, x)
        n.index_add_(0, ids, ones)

    def table(self, u: int, k: int, device) -> Tensor:
        """the prediction table folded through block u (None before block 0 is done)"""
        if u < 0:
            return None
        if u not in self.snap and u <= self.base:
            # older than every snapshot kept (a reordering past ID_LAG blocks, never expected): the oldest kept,
            # which shifts this message's decode by the tables' difference; counted, not fatal
            self.stale += 1
            return self.snap[min(self.snap)]
        if u not in self.snap:
            if self.S is None:
                self.S, self.n = torch.zeros(IDP_V, k, device=device), torch.zeros(IDP_V, device=device)
            for b in range(self.base + 1, u + 1):
                self.S.mul_(WC.ID_DECAY)
                self.n.mul_(WC.ID_DECAY)
                if b in self.part:
                    S, n = self.part.pop(b)
                    self.S += S
                    self.n += n
                self.base = b
            mean = self.S.sum(0) / self.n.sum().clamp_min(1e-30)
            self.snap[u] = (self.S + WC.ID_KAPPA * mean) / (self.n + WC.ID_KAPPA)[:, None]
            for old in sorted(self.snap)[:-3]:
                del self.snap[old]
        return self.snap[u]


idp_tx = {}   # sender: table, accumulated sends, cur (encode's prediction of the send the pack codes next)
idp_rx = {}   # receiver: table, cur (the block and accumulate flag of the message decode reconstructs next)


def idp_predict(x: Tensor, tokens: Tensor):
    """The sender's token-id prediction of this send (encode): -> m[id] [..., RESID_DIM] fp32 for x [..., RESID_DIM]
    (None before the first block is folded). The send's block, ids, m[id] and whether it is accumulated go to the
    forward pack (idp_tx["cur"]), which puts the receiver's decode, reproduced, into this end's table."""
    rows = x.numel() // RESID_DIM
    xf = x.reshape(rows, RESID_DIM)
    e0 = (xf - xf.mean(0)).square().sum().item()
    WS["id_e0"] += e0
    tid, table = tokens.reshape(-1).long().clamp(max=IDP_V - 1), idp_tx.setdefault("table", IdTable())
    block = idp_tx.get("sends", 0) // WC.ID_BLOCK
    m = table.table(block - WC.ID_LAG, RESID_DIM, x.device)
    m = None if m is None else m[tid].view(x.shape)
    # training sends go into the id tables (not torch's shape inference: every token alike)
    idp_tx["cur"] = dict(block=block, tid=tid, m=m, accumulate=WC.training and e0 > 1e-6 * rows)
    return m


def idp_receive(xh: Tensor, tokens: Tensor, block: int, accumulate: bool) -> Tensor:
    """The receiver's side (decode): xh [..., RESID_DIM] + m[id] of the message's block, and the result into this
    end's table when the sender accumulated the send."""
    tid, table = tokens.reshape(-1).long().clamp(max=IDP_V - 1), idp_rx.setdefault("table", IdTable())
    m = table.table(block - WC.ID_LAG, RESID_DIM, xh.device)
    if m is not None:
        xh = xh + m[tid].view(xh.shape)
    if accumulate:
        table.add(block, xh.detach().reshape(-1, RESID_DIM), tid)
    return xh


# ---- forward split PCA-EC (tokentopk values) ----
tk_tx = {}   # sender: calls, version, ref, R, mu, freqs, cdf, lens, step, built_step, built_call
tk_rx = {}   # receiver: version -> ref, R, mu, cdf


def _pca_delta(y: Tensor, step: float) -> Tensor:
    """the message's level spacing [1, 1] (fp32, sent in the header)"""
    return (step * y.square().mean().sqrt()).float().clamp_min(1e-30).view(1, 1)


def _pca_symbols(y: Tensor, d: Tensor):
    """-> (q, the integer levels; idx, the table index 0 .. EC_S - 1; esc, the values past +-EC_M)."""
    q = (y / d).round().clamp(-32767, 32767).long()
    esc = q.abs() > WC.EC_M
    return q, torch.where(esc, WC.EC_ESC, q + WC.EC_M), esc


def align(gen: Tensor, ref: Tensor) -> Tensor:
    """-> the reference axis of each of the message's general columns (gen, ref: [R] ascending ids). Columns in both
    keep their axis; new columns take the departed columns' axes, both in id order."""
    common = torch.isin(gen, ref)
    axis = torch.empty_like(gen)
    axis[common] = torch.searchsorted(ref, gen[common])
    axis[~common] = torch.nonzero(~torch.isin(ref, gen)).flatten()
    return axis


def _tk_table(sym: Tensor):
    """The top-K values' table from this message's symbols -> (frequencies [1, EC_S] of the values and the tail,
    lengths [EC_S], cdf [1, EC_S + 1])."""
    hist = torch.bincount(sym.flatten(), minlength=WC.EC_S).double() + 0.5   # every symbol gets a code
    freqs = rans_quantize(hist[None])
    return freqs, rans_lengths(freqs)[0].to(sym.device), rans_cdf(freqs)


def _tk_build(v: Tensor, gen: Tensor, step: float):
    """Rebuild the general block's codec from this message's values v [rows, k]: the reference set = its general
    columns, the rotation and mean of its general values, the per-axis tables at its level spacing at this step (both
    blocks set the spacing)."""
    R = WC.GENERAL
    mu = v[:, :R].mean(0)
    c = v[:, :R] - mu
    cov = (c.T.double() @ c.double()).cpu() / c.shape[0]
    _, V = torch.linalg.eigh(cov)
    Rot = V.flip(1).float().to(v.device)                   # largest first
    yg = c @ Rot
    _, sym, _ = _pca_symbols(yg, _pca_delta(torch.cat([yg, v[:, R:]], dim=-1), step))
    hist = torch.bincount((sym + torch.arange(R, device=v.device) * WC.EC_S).flatten(), minlength=R * WC.EC_S)
    freqs = rans_quantize(hist.view(R, WC.EC_S).double() + 0.5)   # every symbol gets a code; the escapes: the tail
    tk_tx.update(ref=gen.clone(), R=Rot, mu=mu, freqs=freqs, cdf=rans_cdf(freqs), lens=rans_lengths(freqs),
                 version=tk_tx.get("version", 0) + 1)


def _tk_values(q: Tensor, d: float, cur: dict, gen: Tensor) -> Tensor:
    """The receiver's values from the levels q [rows, k] (the sender reproduces them with it): the general axes
    rotated back and moved to the message's columns, the top-K values as they are."""
    R = WC.GENERAL
    y = q.float() * d
    a = y[:, :R] @ cur["R"].T + cur["mu"]
    return torch.cat([a[:, align(gen, cur["ref"])], y[:, R:]], dim=-1)


def tk_pack(t: Tensor) -> tuple[Tensor, int]:
    rows, width = t.numel() // t.shape[-1], t.shape[-1]
    k, R = WC.N_VALUES, WC.GENERAL
    K = k - R
    v = torch.nan_to_num(t[..., :k].float()).reshape(rows, k)
    raw_ids = t[..., k:width - 1].reshape(rows, width - k - 1)        # the CNS words and token ids: raw, per token
    gen = t[0, :R, -1].contiguous().view(torch.int16).long() & 0xFFFF  # the general ids: once per message
    cur = idp_tx.pop("cur")                                            # encode's id prediction of this send
    calls = tk_tx.get("calls", 0)
    tk_tx["calls"] = calls + 1
    training = WC.training                 # val sends never rebuild; a refresh due in val waits for training
    rebuild = calls < 2 or (training and calls - tk_tx.get("built_call", 0) >= WC.EC_REFRESH)
    step = tk_tx.get("step", WC.EC_STEP)
    budget = WC.EC_BYTES_B[wire_rank()]                    # this stage sends boundary rank | rank + 1
    # code bits per value for the budget: per token the raw slots and ~0.15 B of final states, stream lengths and the
    # per-message fields (the top-K table, the general ids)
    target = (budget - 2 * raw_ids.shape[1] - 0.15) * 8 / k
    # half the bits-per-value error per message, at most one bit (x 2 on the step): see the section comment
    update = lambda s, b: min(max(s * 2 ** max(-1.0, min(1.0, (b - target) / 2)), WC.EC_STEP_FLOOR), 2.0)
    flat = torch.arange(R, device=t.device) * WC.EC_S

    def code_at(step):   # -> y (general rotated on aligned axes | top-K), d, q, esc, top-K table, bits per value
        a = torch.empty_like(v[:, :R])
        a[:, align(gen, tk_tx["ref"])] = v[:, :R]
        y = torch.cat([(a - tk_tx["mu"]) @ tk_tx["R"], v[:, R:]], dim=-1)
        d = _pca_delta(y, step)
        q, sym, esc = _pca_symbols(y, d)
        table = _tk_table(sym[:, R:])
        bits = (tk_tx["lens"].flatten()[sym[:, :R] + flat].sum() + table[1][sym[:, R:]].sum()
                + 16 * esc.sum()).item() / (rows * k)
        return y, d, q, esc, table, bits

    def build(step):
        _tk_build(v, gen, step)
        tk_tx.update(built_step=step, built_call=calls)

    if rebuild:
        build(step)
        for _ in range(3):   # fit the step with general code lengths built at that step
            b = code_at(step)[-1]
            if abs(b - target) < 0.02:
                break
            step = update(step, b)
            build(step)
    else:   # rate control: half the error per message (one bit per value per halving of the step)
        step = update(step, code_at(step)[-1])
        if (training and abs(math.log2(step / tk_tx["built_step"])) > WC.EC_DRIFT
                and calls - tk_tx["built_call"] >= WC.EC_SIDE_WINDOW):
            build(step)   # the general code lengths were built for a step this far off: rebuild them
            step = update(step, code_at(step)[-1])
    tk_tx["step"] = step
    side = calls - tk_tx["built_call"] < WC.EC_SIDE_WINDOW
    y, d, q, esc, table, _ = code_at(step)
    # one stream per sequence: its tokens' values in order, each general axis its own table, the K top-K slots one
    seqs = t.shape[0]
    stream, nb = rans_encode(q.view(seqs, -1), k, torch.cat([tk_tx["cdf"], table[2].expand(K, -1)]), -WC.EC_M)
    stream = torch.cat([stream, stream.new_zeros(stream.numel() % 2)])
    nbits = int(nb.sum()) * 8
    raw = stream.numel() // 2 > rows * k                   # the codes would not beat the values as they are
    d = float(d.flatten()[0])                              # the header's fp32, as the receiver reads it
    flags = int(side) | (2 if raw else 0)
    if cur["accumulate"]:   # the receiver's decode, reproduced, into this end's table
        vh = t[..., :k].reshape(rows, k) if raw else _tk_values(q, d, tk_tx, gen).to(torch.bfloat16)
        xh = topk_dense(torch.cat([vh, t[..., k:].reshape(rows, width - k)], dim=-1))
        if cur["m"] is not None:
            xh = xh + cur["m"].reshape(rows, RESID_DIM)
        idp_tx["table"].add(cur["block"], xh, cur["tid"])
        idp_tx["sends"] = idp_tx.get("sends", 0) + 1
        flags |= 4
    dbits = torch.tensor([d], dtype=torch.float32).view(torch.int32).item()
    head = torch.tensor([WC.EC_MAGIC, flags, stream.numel(), tk_tx["version"], dbits, cur["block"]],
                        dtype=torch.int32, device=t.device).view(torch.bfloat16)
    pad = lambda ids: torch.cat([ids, ids.new_zeros(R % 2)]).to(torch.int16).view(torch.bfloat16)   # GEN_SLOTS
    parts = [head]
    if side:
        parts += [pad(tk_tx["ref"]), tk_tx["R"].flatten().view(torch.bfloat16), tk_tx["mu"].float().view(torch.bfloat16),
                  rans_table_slots(tk_tx["freqs"]).view(torch.bfloat16)]   # each frequency < 2^15
    parts += [rans_table_slots(table[0]).view(torch.bfloat16), pad(gen), raw_ids.flatten(),
              nb.view(torch.int16).view(torch.bfloat16)]   # the streams' byte counts, as int32
    parts.append(t[..., :k].reshape(-1) if raw else stream.view(torch.bfloat16))
    body = torch.cat([p.flatten() for p in parts])
    payload = torch.cat([body, body.new_zeros(wire_payload_numel(t) - body.numel())])
    WS["err"] += ((q.float() * d - y).square().sum() / v.square().sum().clamp_min(1e-30)).item()   # vs |v|^2
    WS["err_n"] += 1
    WS["bits"] += nbits
    WS["values"] += rows * k
    WS["step"] = step
    return payload, body.numel() * 2


def tk_unpack(payload: Tensor, shape) -> Tensor:
    rows, width = shape[0] * shape[1], shape[-1]
    k, R = WC.N_VALUES, WC.GENERAL
    K = k - R
    p = payload.flatten()
    magic, flags, nbytes, version, dbits, block = p[:WC.EC_HEAD].contiguous().view(torch.int32).tolist()
    if magic != WC.EC_MAGIC:   # torch's shape inference runs a stage on an uninitialized recv buffer
        idp_rx["cur"] = None
        return payload.new_zeros(shape)
    i = WC.EC_HEAD
    if flags & 1:
        j = i + WC.GEN_SLOTS + 2 * R * R + 2 * R
        # the frequency tables' length is in their own head
        freqs, used = rans_table_from_slots(p[j:j + R * (WC.EC_S + 2) + 1].contiguous().view(torch.int16), R,
                                            WC.EC_S)
        if version not in tk_rx:
            ref = p[i:i + R].contiguous().view(torch.int16).long() & 0xFFFF
            i += WC.GEN_SLOTS
            Rot = p[i:i + 2 * R * R].clone().view(torch.float32).view(R, R)
            mu = p[i + 2 * R * R:j].clone().view(torch.float32)
            tk_rx[version] = dict(ref=ref, R=Rot, mu=mu, cdf=rans_cdf(freqs))
            for old in sorted(tk_rx)[:-WC.EC_KEEP]:
                del tk_rx[old]
        i = j + used
    kfreqs, used = rans_table_from_slots(p[i:i + WC.TK_TABLE].contiguous().view(torch.int16), 1, WC.EC_S)
    i += used
    gen_slots = p[i:i + R]
    gen = gen_slots.contiguous().view(torch.int16).long() & 0xFFFF
    i += WC.GEN_SLOTS
    raw_ids = p[i:i + rows * (width - k - 1)].view(rows, width - k - 1)
    i += rows * (width - k - 1)
    seqs = shape[0]
    nb = p[i:i + 2 * seqs].contiguous().view(torch.int32)
    i += 2 * seqs
    if flags & 2:
        v = p[i:i + rows * k].view(rows, k)
    else:
        assert version in tk_rx, f"EC split codec version {version} arrived, receiver holds {sorted(tk_rx)}"
        d = torch.tensor([dbits], dtype=torch.int32).view(torch.float32).item()
        cdf = torch.cat([tk_rx[version]["cdf"], rans_cdf(kfreqs).expand(K, -1)])
        q = rans_decode(p[i:i + nbytes // 2].contiguous().view(torch.uint8), nb, rows // seqs * k, k, cdf, -WC.EC_M)
        v = _tk_values(q.view(rows, k), d, tk_rx[version], gen).to(torch.bfloat16)
    col = p.new_zeros(seqs, shape[1])   # the general ids in the first R tokens of every sequence, as encode wrote them
    col[:, :R] = gen_slots
    idp_rx["cur"] = (block, bool(flags & 4))   # for decode: the table block to add back, and whether to accumulate
    return torch.cat([v, raw_ids, col.view(rows, 1)], dim=-1).view(shape)


# ---- backward EC ----
bwd_tx = {}   # gradient sender: calls, step


def bwd_dither(n: int, seed: int, device) -> Tensor:
    """u ~ U(-1/2, 1/2) [n]: a counter hash of (seed, index) in integer arithmetic, so both ends of the
    wire get the same bits on any device (torch's generators may differ across launch configs)."""
    h = (torch.arange(n, dtype=torch.int64, device=device) + seed * 0x9E3779B1) & 0xFFFFFFFF
    for _ in range(2):
        h = (((h >> 16) ^ h) * 0x45D9F3B) & 0xFFFFFFFF
    h = (h >> 16) ^ h
    return ((h.double() + 0.5) * 2.0 ** -32 - 0.5).float()


def _bwd_symbols(g: Tensor, d: float, u: Tensor):
    """-> (q, the integer levels; idx, the table index 0 .. BWD_EC_S - 1; esc, the values past +-BWD_EC_M)."""
    q = torch.round(g / d + u).clamp(-32767, 32767).long()
    esc = q.abs() > WC.BWD_EC_M
    return q, torch.where(esc, WC.BWD_EC_ESC, q + WC.BWD_EC_M), esc


def _bwd_code(idx: Tensor):
    """This message's table -> (frequencies [1, S] of the values and the tail, lengths [S], cdf)."""
    hist = torch.bincount(idx.flatten(), minlength=WC.BWD_EC_S).double() + 0.5   # every symbol gets a code
    freqs = rans_quantize(hist[None])                   # the escape symbol's share becomes the tail
    return freqs, rans_lengths(freqs)[0].to(idx.device), rans_cdf(freqs)


def bwd_pack(t: Tensor) -> tuple[Tensor, int]:
    rows = t.numel() // t.shape[-1]
    k = WC.N_VALUES
    g = torch.nan_to_num(t[..., :k].float()).reshape(rows, k)
    calls = bwd_tx.get("calls", 0)
    bwd_tx["calls"] = calls + 1
    seed = (calls * 0x2545F491 + wire_rank() * 0x6C8E9CF5) & 0x7FFFFFFF
    u = bwd_dither(rows * k, seed, t.device).view(rows, k)
    rms = g.square().mean().sqrt().item()
    budget = WC.BWD_EC_BYTES_B[wire_rank() - 1]         # this stage sends boundary rank - 1 | rank's gradient
    target = (budget - 0.2) * 8 / k                     # ~0.2 B per token of final states, lengths and table

    def code_at(step):
        d = max(step * rms, 1e-30)
        q, idx, esc = _bwd_symbols(g, d, u)
        table = _bwd_code(idx)
        ln = table[1][idx] + 16 * esc
        return d, q, table, ln

    step = bwd_tx.get("step", WC.BWD_EC_STEP)
    d, q, table, ln = code_at(step)
    for _ in range(2):                                  # rate control: one bit per value per halving of the step
        b = ln.sum().item() / (rows * k)
        if abs(b - target) < 0.02:
            break
        step = min(max(step * 2 ** (b - target), 0.02), 64.0)
        d, q, table, ln = code_at(step)
    bwd_tx["step"] = step
    seqs = t.shape[0]                                   # one stream per sequence, one table for every value
    stream, nb = rans_encode(q.view(seqs, -1), 1, table[2], -WC.BWD_EC_M)
    stream = torch.cat([stream, stream.new_zeros(stream.numel() % 2)])
    nbits = int(nb.sum()) * 8
    dbits = torch.tensor([float(d)], dtype=torch.float32).view(torch.int32).item()
    head = torch.tensor([WC.BWD_EC_MAGIC, stream.numel(), seed, dbits], dtype=torch.int32, device=t.device)
    body = torch.cat([head.view(torch.bfloat16), rans_table_slots(table[0].to(t.device)).view(torch.bfloat16),
                      nb.view(torch.int16).view(torch.bfloat16), stream.view(torch.bfloat16)])
    room = wire_payload_numel(t)
    if body.numel() > room:
        raise RuntimeError(f"BWD_EC: {body.numel() * 2 / rows:.1f} B/token does not fit the payload "
                           f"({room * 2 / rows:.1f} B/token)")
    payload = torch.cat([body, body.new_zeros(room - body.numel())])
    gh = (q.float() - u) * d
    WS["bwd_err"] += ((gh - g).square().sum() / g.square().sum().clamp_min(1e-30)).item()
    WS["bwd_err_n"] += 1
    WS["bwd_bits"] += nbits
    WS["bwd_values"] += rows * k
    WS["bwd_step"] = step
    return payload, body.numel() * 2


def bwd_unpack(p: Tensor, rows: int, seqs: int) -> Tensor:
    """flat bf16 payload -> [rows, N_VALUES] fp32 (seqs: the microbatch's sequences, the rANS streams)"""
    k = WC.N_VALUES
    magic, nbytes, seed, dbits = p[:WC.BWD_EC_HEAD].contiguous().view(torch.int32).tolist()
    if magic != WC.BWD_EC_MAGIC:
        return torch.zeros(rows, k, device=p.device)
    d = torch.tensor([dbits], dtype=torch.int32).view(torch.float32).item()
    i = WC.BWD_EC_HEAD
    freqs, used = rans_table_from_slots(p[i:i + WC.BWD_EC_S + 3].contiguous().view(torch.int16), 1, WC.BWD_EC_S)
    i += used
    nb = p[i:i + 2 * seqs].contiguous().view(torch.int32)
    i += 2 * seqs
    q = rans_decode(p[i:i + nbytes // 2].contiguous().view(torch.uint8), nb, rows // seqs * k, 1, rans_cdf(freqs),
                    -WC.BWD_EC_M).view(rows, k)
    return (q.float() - bwd_dither(rows * k, seed, p.device).view(rows, k)) * d


# ---- the DDP twin: one process runs every stage ----
_twin_stages = {}   # stage -> its codec state (the dicts above) and WIRE statistics


@contextlib.contextmanager
def wire_stage(i: int):
    """Run the codecs as pipeline stage i (budgets, dither seeds, WIRE lines) on stage i's own state: its outbound
    boundary's forward sender, its inbound boundary's receiver and gradient sender, their id tables (the internal
    repo's compression.as_stage)."""
    g = globals()
    state = _twin_stages.setdefault(i, dict(tk_tx={}, tk_rx={}, bwd_tx={}, idp_tx={}, idp_rx={}, WS=wire_stats_fresh()))
    saved = WC.RANK, {k: g[k] for k in state}
    WC.RANK = i
    g.update(state)
    try:
        yield
    finally:
        WC.RANK = saved[0]
        g.update(saved[1])


# ---- the wire frame's pack / unpack ----
def wire_pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Forward payloads are laid out so the sent bytes are a prefix: [header | side information | top-K table |
    general ids | CNS words and token ids | stream lengths | codes]; the gradient leg sends no integer slot (its
    gradient is zero)."""
    t = t.detach()
    rows = t.numel() // t.shape[-1]
    out = bwd_pack(t) if backward else tk_pack(t)
    wire_stats_log(rows, out[1], backward)
    return out


def wire_unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of wire_pack. meta is the (shape, dtype) of the raw tensor; the coded length comes from the codecs'
    own headers (the meter consumed `used`)."""
    shape, dtype = meta
    if not backward:
        return tk_unpack(payload, shape)
    k = WC.N_VALUES
    rows, width = shape[0] * shape[1], shape[-1]
    v = bwd_unpack(payload.view(dtype).flatten(), rows, shape[0]).to(dtype)
    return torch.cat([v, v.new_zeros(rows, width - k)], dim=-1).view(shape)


compression = types.SimpleNamespace(setup=wire_setup, pack=wire_pack, unpack=wire_unpack,
                                    set_training=wire_set_training, describe=wire_describe, C=WC)


compression.setup(n_values=N_VALUES, general=GENERAL_R)

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    return compression.pack(t, backward)

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    return compression.unpack(payload, meta, backward)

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

def mtp_loss(logits, targets, w):
    """#178: sum_k w_k CE(logits_t, target_{t+k}), summed like the base loss. Offsets past the end
    of a sequence are dropped; each sequence is its own row, so nothing crosses rows."""
    lse = torch.logsumexp(logits, dim=-1)                              # [mbs, T]
    loss = (lse - logits.gather(-1, targets[..., None]).squeeze(-1)).sum() * w[0]
    for k in range(1, w.numel()):
        z = logits[:, :-k].gather(-1, targets[:, k:, None]).squeeze(-1)
        loss = loss + (lse[:, :-k] - z).sum() * w[k]
    return loss

def set_arch_hparams(stage_mods, step, train_steps):
    """Before the forward of `step`: the MTP weight schedule, [1,.5,.25->0] -> [1,.5->0] -> [1]."""
    if not ARCH_MTP:
        return
    x = step / train_steps
    if x < MTP_PHASE1:
        w = [1.0, 0.5, 0.25 * (1 - x / MTP_PHASE1)]
    elif x < MTP_PHASE2:
        w = [1.0, 0.5 * (1 - (x - MTP_PHASE1) / (MTP_PHASE2 - MTP_PHASE1)), 0.0]
    else:
        w = [1.0, 0.0, 0.0]
    for s in stage_mods:
        if s.is_last:
            s.mtp_w.copy_(torch.tensor(w))

@torch.no_grad()
def arch_stats(stage_mods):
    """One log line of what the ARCH_* parameters learned (did a variant switch on at all?):
    mean tanh(alpha) for XSA, |W| for the gates, |W2's w2 rows| for DC, lambda for smear."""
    out = []
    for i, s in enumerate(stage_mods):
        a = s.block.attn
        if a.xsa:
            out.append(f"xsa{i}:{torch.tanh(a.xsa_alpha).mean().item():+.3f}")
        if a.attn_gate:
            out.append(f"gate{i}:{a.attn_gate_w.norm().item():.3f}")
        if a.dc:
            out.append(f"dc{i}:{a.dc_w2[a.num_heads:].norm().item():.3f}")
        if ARCH_LOOP_INJECT:
            out.append(f"loop_lam{i}:{s.block.loop_lam.item():+.4f}")
        if getattr(s, "smear", None) is not None:
            out.append(f"smear_lam:{s.smear.lam.item():+.4f} smear_gate:{s.smear.gate_w.norm().item():.3f}")
    return "ARCH_STATS " + " ".join(out) if out else None

# ===== PP_RECOMPUTE: activation recomputation and nanobatches =====
# PP_RECOMPUTE=1 keeps only the input of each nanobatch and recomputes it in backward
# (torch.utils.checkpoint, non-reentrant). PP_CHUNK = sequences per nanobatch (0: the whole
# microbatch); the backward runs one nanobatch at a time, so its peak activation memory goes
# PP_CHUNK sequences at a time. The wire still carries PP_MBS-sequence messages. The LM head's
# fp32 logits are the big term (eager: 27.5 GB per 32 sequences), so the last stage sets PP_CHUNK.
# PP_RECOMPUTE=2 (recompute the embedding / wire decode too) is not supported here: decode adds back the id
# prediction of the message the wire unpack just read (idp_rx), once.
PP_RECOMPUTE = int(os.environ.get("PP_RECOMPUTE", 0))
assert PP_RECOMPUTE in (0, 1), f"PP_RECOMPUTE must be 0 or 1 here (decode runs once per message), got {PP_RECOMPUTE}"
PP_CHUNK = int(os.environ.get("PP_CHUNK", 0))
assert PP_CHUNK >= 0 and (PP_RECOMPUTE or PP_CHUNK == 0), "PP_CHUNK (nanobatches) needs PP_RECOMPUTE"
# PP_RECOMPUTE_LAST=0: the last stage keeps its activations instead (no recompute, no nanobatches). On every
# schedule here its backward follows its forward with no optimizer step between (async warmup 1: nothing to
# stash), so the saved graph is exact, and the stage that also runs the LM head skips one forward per
# microbatch (H200, 64-sequence microbatches: its F + B went 305 ms against a 327 ms wire slot). It holds the
# whole microbatch's loss path until the backward: the block's activations plus the fp32 logits.
PP_RECOMPUTE_LAST = int(os.environ.get("PP_RECOMPUTE_LAST", 1))
assert PP_RECOMPUTE_LAST in (0, 1), f"PP_RECOMPUTE_LAST must be 0 or 1, got {PP_RECOMPUTE_LAST}"
from torch.utils.checkpoint import checkpoint
# ===== END PP_RECOMPUTE =====

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        if self.is_first:
            self.embed, self.lift, self.norm1 = gpt.embed, gpt.lift, gpt.norm1
            if ARCH_SMEAR:
                self.smear = gpt.smear
        self.block = gpt.blocks[stage_index]              # 1 layer per stage
        self.reembed = gpt.reembed[str(stage_index)] if ARCH_REEMB and stage_index in REEMB_LAYERS else None
        # the last stage widens the narrow residual it receives into its full-width block (RESID_DIM < MODEL_DIM)
        self.widen = gpt.widen if self.is_last and RESID_DIM < MODEL_DIM else None
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
            if ARCH_MTP:   # per-offset CE weights, set each step by set_arch_hparams (a buffer: no recompile)
                self.register_buffer("mtp_w", torch.tensor([1.0, 0.5, 0.25]), persistent=False)
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, TOPK_WIDTH), torch.bfloat16)
        self.body_fn = None     # PP_RECOMPUTE: the compiled nanobatch body (the nanobatch loop stays eager)
        # this stage's recompute mode: PP_RECOMPUTE, or 0 on the last stage with PP_RECOMPUTE_LAST=0
        self.recompute = 0 if (self.is_last and not PP_RECOMPUTE_LAST) else PP_RECOMPUTE

    def _embed(self, tokens: Tensor):
        """Stage 0's input: the factored embedding, lifted (ARCH_SMEAR: previous-token smear of it), then its norm
        (train_gpt.py's norm(embed(x)))."""
        e = self.lift(self.embed(tokens).to(COMPUTE_DTYPE))
        return self.norm1(self.smear(e, e) if ARCH_SMEAR else e)

    def _body(self, x: Tensor, tokens: Tensor, targets: Tensor = None):
        """The block (LOOP passes), plus the head on the last stage: activations out, or the summed loss."""
        e = None
        if self.widen is not None:
            x = self.widen(x)
        if self.reembed is not None:   # ARCH_REEMB: this stage's own embedding of the ids, in span(Q)
            e = self.reembed(tokens).type_as(x)
            x = x + e
        x = self.looped_block(x, tokens) if LOOP > 1 else self.block(x)
        if self.is_last:
            logits = self.proj(self.norm2(x)).float()
            if ARCH_LOGIT_RESCALE:
                logits = LOGIT_A * torch.sigmoid((logits + LOGIT_B) / LOGIT_S)
            else:
                logits = 15 * logits * (logits.square() + 15**2).rsqrt()
            if ARCH_MTP and torch.is_grad_enabled():   # training only: val stays next-token CE
                return mtp_loss(logits, targets, self.mtp_w)
            return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        if e is not None and REEMB_LOCAL:   # stage-local: only the block's update crosses the boundary
            x = x - e
        return x

    def _enter_body(self, x: Tensor, tokens: Tensor, targets: Tensor = None):
        """PP_RECOMPUTE=2's nanobatch: embed the ids or decode the payload, then _body."""
        x = self._embed(x) if self.is_first else decode(x)[0]
        return self._body(x, tokens, targets)

    def looped_block(self, x: Tensor, tokens: Tensor):
        """LOOP passes of the one block; with ARCH_LOOP_INJECT, x += lambda * x0 before passes 2..LOOP.
        LOOP_CKPT inside PP_RECOMPUTE nests: the recomputed nanobatch checkpoints each pass again (same
        numbers, one more block forward per pass, a smaller backward peak)."""
        if ARCH_LOOP_INJECT:
            u0 = x
        for i in range(LOOP):
            if i and ARCH_LOOP_INJECT:
                x = x + self.block.loop_lam.type_as(x) * u0
            if LOOP_CKPT and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(self.block, x, use_reentrant=False)
            else:
                x = self.block(x)
        return x

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            if self.recompute != 2:      # =2 embeds inside the recomputed nanobatch
                x = self._embed(tokens)
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            if self.recompute == 2:      # =2 decodes inside the recomputed nanobatch
                tokens = wire_tokens(x)
            else:
                x, tokens = decode(x)

        if not self.recompute:
            x = self._body(x, tokens, targets)
        else:
            body = self.body_fn or (self._enter_body if self.recompute == 2 else self._body)
            n = x.size(0)
            c = PP_CHUNK or n
            assert n % c == 0, f"PP_CHUNK {c} must divide the microbatch ({n} sequences)"
            outs = [checkpoint(body, x[i:i + c], tokens[i:i + c],
                               None if targets is None else targets[i:i + c], use_reentrant=False)
                    for i in range(0, n, c)]
            x = torch.stack(outs).sum() if self.is_last else torch.cat(outs)
        if self.is_last:                 # returns the per-microbatch loss scalar
            return x
        compression.set_training(torch.is_grad_enabled())   # val (no grad) sends never rebuild PCA-EC
        x = encode(x, tokens)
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
    X = G.to(COMPUTE_DTYPE)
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

########################################
#           wandb (internal)           #
########################################
# Rank 0 parses what print0 writes and mirrors it to wandb. Parsing the log lines rather
# than calling wandb at each site keeps the frozen scoring blocks untouched, and means
# wandb shows exactly the numbers the log file (= the submission record) shows.
import re
_wandb = None
if rank == 0 and os.environ.get("WANDB_PROJECT"):
    import wandb as _wandb
    _wandb.init(config=dict(
        wan_mode=WAN_MODE, world_size=world_size, logfile=logfile,
        gpu=torch.cuda.get_device_name(device), host=os.uname().nodename,
        commit=os.environ.get("INTERNAL_COMMIT"), block=os.environ.get("INTERNAL_BLOCK"),
        slurm_job_id=os.environ.get("SLURM_JOB_ID")))

_RE_VAL = re.compile(r"^step:(\d+)/(\d+) val_loss:([\d.]+) train_time:([\d.]+)s step_avg:(\S+)ms")
_RE_TRAIN = re.compile(r"^step:(\d+)/(\d+) train_time:([\d.]+)s step_avg:(\S+)ms")
_RE_STEADY = re.compile(r"^STEADY at step:(\d+) step_avg:([\d.]+)ms bytes_per_token:([\d.]+)")
_RE_T = re.compile(r"^T = (\d+) steps x ([\d.]+)s = ([\d.]+)s")
_RE_TARGET = re.compile(r"^TARGET ([\d.]+) (REACHED|MISSED) final val_loss:([\d.]+)")
_RE_TAIL = re.compile(r"^tailavg step:(\d+)/(\d+) tau:([\d.]+) lambda:([\d.]+) val_loss:([\d.]+)")
_RE_GATE = re.compile(r"^EARLY_STOP (STOPPED|PASSED) step:(\d+) val_loss:([\d.]+) bar:([\d.]+)")
_tail_best = {}   # step -> best tailavg loss so far at that step

def _wandb_observe(s):
    if not isinstance(s, str):
        return
    if m := _RE_VAL.match(s):
        step, steps = int(m[1]), int(m[2])
        loss = float(m[3])
        _wandb.log({"val/loss": loss, "val/train_time_s": float(m[4]),
                    "val/window_step_avg_ms": float(m[5])}, step=step)
        # Rule 5: the scored step is the earliest val whose loss reaches the target. Any
        # logged val counts: the frozen cadence (125 steps, 25 in the last 10%) is the grid.
        if loss <= TARGET_LOSS and "target_step" not in _wandb.run.summary.keys():
            _wandb.run.summary["target_step"] = step
            _wandb.run.summary["target_step_val_loss"] = loss
    elif m := _RE_TRAIN.match(s):
        _wandb.log({"train/time_s": float(m[3]), "train/step_avg_ms": float(m[4])},
                   step=int(m[1]))
    elif m := _RE_STEADY.match(s):
        _wandb.run.summary.update({"steady/step": int(m[1]), "steady/step_avg_ms": float(m[2]),
                                   "steady/bytes_per_token": float(m[3])})
    elif m := _RE_T.match(s):
        _wandb.run.summary.update({"T_s": float(m[3]), "T_train_steps": int(m[1])})
    elif m := _RE_TARGET.match(s):
        _wandb.run.summary.update({"target_reached": m[2] == "REACHED",
                                   "final_val_loss": float(m[3])})
    elif m := _RE_TAIL.match(s):
        step, steps, loss, combo = int(m[1]), int(m[2]), float(m[5]), f"tau{m[3]}_lam{m[4]}"
        _tail_best[step] = min(loss, _tail_best.get(step, float("inf")))
        # one row per val step: every (tau, lambda), and the best of them so far at this step
        _wandb.log({f"tailavg/{combo}": loss, "tailavg/best": _tail_best[step]}, step=step)
        # what the scored step would be had this average been applied (eval only): per
        # combo, and over all combos (the earliest step, at its best combo)
        if loss <= TARGET_LOSS:
            keys = _wandb.run.summary.keys()
            if f"tailavg_target_step/{combo}" not in keys:
                _wandb.run.summary[f"tailavg_target_step/{combo}"] = step
            if "tailavg_target_step" not in keys or (_wandb.run.summary["tailavg_target_step"] == step
                                                     and loss < _wandb.run.summary["tailavg_target_val_loss"]):
                _wandb.run.summary.update({"tailavg_target_step": step, "tailavg_target_val_loss": loss,
                                           "tailavg_target_tau": float(m[3]),
                                           "tailavg_target_lambda": float(m[4])})
    elif m := _RE_GATE.match(s):
        _wandb.run.summary.update({"early_stopped": m[1] == "STOPPED", "gate_step": int(m[2]),
                                   "gate_val_loss": float(m[3]), "gate_bar": float(m[4])})

_print0_frozen = print0
def print0(s, console=False, log=True):
    _print0_frozen(s, console=console, log=log)
    if _wandb is not None:
        _wandb_observe(s)

print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {world_size} schedule wan_mode {WAN_MODE}"
       + f" link {LINK_BANDWIDTH:.4g}bits/s")
print0("="*100)


########################################
#   Init & optim, shared by pp and ddp #
########################################
# One definition for both modes, so an experiment that edits hyperparameters here moves
# the pipeline run and its DDP twin together.

# Fewer steps reduce T as long as the run still reaches 3.276
TRAIN_STEPS = int(os.environ.get("TRAIN_STEPS", 9500))
# Early termination gate (loss runs only): at the first val step >= STOP_STEP, a run whose
# val loss exceeds STOP_BASELINE + STOP_MARGIN stops there; otherwise it trains to the end.
# Baseline: ssn_baseline PP loss run (wandb 0chp8f6m, ced2bd7) at step 2000 -- 3.61922; it
# reached 3.276 at step 9075. The gate only drops clearly broken runs (divergence, a wildly
# wrong lr), not ranks them: at step 2000 the lr is still 79% of peak, and slow starters can
# win in the anneal (track 3 KL-SOAP-H: beta1=0.95 trailed 0.90 by 0.026 at 64% of training,
# finished 0.005 ahead). Hence a wide margin, 0.1. STOP_STEP=0: off.
STOP_STEP = int(os.environ.get("STOP_STEP", 2000))
STOP_BASELINE = float(os.environ.get("STOP_BASELINE", 3.61922))
STOP_MARGIN = float(os.environ.get("STOP_MARGIN", 0.1))
_gate = dict(done=False)

def early_stop(step, val_loss):
    """True once, at the first val step >= STOP_STEP, if the run is behind the baseline."""
    if WAN_MODE == "on" or STOP_STEP <= 0 or _gate["done"] or step < STOP_STEP:
        return False
    _gate["done"] = True
    loss, bar = float(val_loss), STOP_BASELINE + STOP_MARGIN
    verdict = "STOPPED" if loss > bar else "PASSED"
    print0(f"EARLY_STOP {verdict} step:{step} val_loss:{loss:.5f} bar:{bar:.5f}"
           f" (baseline {STOP_BASELINE} + margin {STOP_MARGIN})", console=True)
    return loss > bar
# sequences per pipeline microbatch (larger = fewer messages, less latency, more bubble)
PP_MBS = int(os.environ.get("PP_MBS", 16))

# Tail EMA weight averaging, after track 3's Tail-EMA record (#45, 20260611_tailema_2720):
# from TAIL_EMA_START_STEP every non-embedding param keeps an EMA buf <- lerp(buf, p, 1/tau).
# Sweep (loss runs, eval only): on val steps in [SWEEP_MIN, SWEEP_MAX] each (tau, lambda) is
# scored on p <- lerp(p, buf, lambda), logged as a `tailavg` line, and p restored -- training
# never sees it. Apply: at TAIL_EMA_APPLY_STEP (0 = off) p <- lerp(p, buf, lambda) for real,
# before that step's val. #45 ran start 2000 / tau 150 / lambda 0.6 over 2900 steps. Here a
# grid (3 taus x 3 lambdas = 9 extra vals per sweep), so it runs every TAIL_EMA_SWEEP_EVERY
# steps from TAIL_EMA_SWEEP_FRAC of the run. Empty TAIL_EMA_TAUS turns it all off.
# The buf starts as a copy of p, which still weighs exp(-(t - start)/tau) at step t, so the
# default start is 3 x the largest tau before the sweep (that copy <= 5% at its first val).
def _floats(s):
    return [float(x) for x in s.split(",") if x.strip()]
TAIL_EMA_TAUS = _floats(os.environ.get("TAIL_EMA_TAUS", "250,500,1000"))
TAIL_EMA_LAMBDAS = _floats(os.environ.get("TAIL_EMA_LAMBDAS", "0.4,0.6,0.8"))
TAIL_EMA_SWEEP_FRAC = float(os.environ.get("TAIL_EMA_SWEEP_FRAC", 0.6))
TAIL_EMA_SWEEP_MIN_STEP = int(os.environ.get("TAIL_EMA_SWEEP_MIN_STEP", round(TAIL_EMA_SWEEP_FRAC * TRAIN_STEPS)))
TAIL_EMA_START_STEP = int(os.environ.get("TAIL_EMA_START_STEP",
                                         max(0, TAIL_EMA_SWEEP_MIN_STEP - round(3 * max(TAIL_EMA_TAUS, default=0)))))
TAIL_EMA_SWEEP_MAX_STEP = int(os.environ.get("TAIL_EMA_SWEEP_MAX_STEP", TRAIN_STEPS))
# on val steps that are multiples of this (the final step always).
# 125 keeps every sweep on a step the frozen cadence scores, before the last 10% too.
TAIL_EMA_SWEEP_EVERY = int(os.environ.get("TAIL_EMA_SWEEP_EVERY", 125))
TAIL_EMA_APPLY_STEP = int(os.environ.get("TAIL_EMA_APPLY_STEP", 0))
TAIL_EMA_APPLY_TAU = float(os.environ.get("TAIL_EMA_APPLY_TAU", TAIL_EMA_TAUS[0] if TAIL_EMA_TAUS else 0))
TAIL_EMA_APPLY_LAMBDA = float(os.environ.get("TAIL_EMA_APPLY_LAMBDA", 0.6))

class TailEMA:
    """EMA buffers for this process's params: a pipeline rank its own stage, the twin all eight.
    Every rank swaps in and restores at the same step, since val runs through every stage."""
    def __init__(self, stage_mods):
        self.params = [(f"{i}.{n}", p) for i, m in enumerate(stage_mods) for n, p in m.named_parameters()
                       if not n.endswith("embed.weight")]   # #45's "nonembed" scope (ARCH_REEMB's too)
        # SSN's fixed embedding and basis U live in the module-level `ssn` dict, not in any
        # module's parameters, so they are never averaged (nor swapped by sweep / apply)
        self.bufs = None

    @torch.no_grad()
    def update(self, step):
        """Call after the optimizer step with step = updates done so far (#45's step+1 keying)."""
        if not TAIL_EMA_TAUS or step < TAIL_EMA_START_STEP:
            return
        if self.bufs is None:
            self.bufs = {tau: [p.detach().clone() for _, p in self.params] for tau in TAIL_EMA_TAUS}
            print0(f"tail_ema initialized step:{step} taus:{TAIL_EMA_TAUS}", console=True)
            return
        for tau, bufs in self.bufs.items():
            torch._foreach_lerp_(bufs, [p.detach() for _, p in self.params], 1.0 / tau)

    def snapshot(self):
        """The buffers now (async pipelines take one at each val step's optimizer step)."""
        return None if self.bufs is None else {tau: [b.clone() for b in bufs] for tau, bufs in self.bufs.items()}

    def restore(self, state):
        """Back to a snapshot(), which it takes over (each is restored at most once)."""
        self.bufs = state

    @torch.no_grad()
    def scored(self, step, val_fn):
        """The validation the frozen block scores, on one model: from TAIL_EMA_SWEEP_MIN_STEP the averaged weights
        p <- lerp(p, buf, lambda) (the first tau and lambda), before that the raw weights; p is restored after, so
        training never sees it. val_fn() -> the summed val loss the frozen block scales and broadcasts."""
        if self.bufs is None or step < TAIL_EMA_SWEEP_MIN_STEP:
            return val_fn()
        lam, bufs = TAIL_EMA_LAMBDAS[0], self.bufs[TAIL_EMA_TAUS[0]]
        pristine = [p.detach().clone() for _, p in self.params]
        for (_, p), p0, b in zip(self.params, pristine, bufs):
            p.data.copy_(p0.lerp(b, lam))
        loss = val_fn()
        for (_, p), p0 in zip(self.params, pristine):   # .data, as in sweep
            p.data.copy_(p0)
        return loss

    @torch.no_grad()
    def maybe_apply(self, step):
        if TAIL_EMA_APPLY_STEP <= 0 or step != TAIL_EMA_APPLY_STEP or TAIL_EMA_APPLY_LAMBDA == 0.0:
            return
        assert self.bufs is not None and TAIL_EMA_APPLY_TAU in self.bufs, \
            f"apply at {step}: tau {TAIL_EMA_APPLY_TAU} not maintained (start {TAIL_EMA_START_STEP})"
        for (_, p), b in zip(self.params, self.bufs[TAIL_EMA_APPLY_TAU]):
            p.lerp_(b, TAIL_EMA_APPLY_LAMBDA)
        print0(f"tail_ema applied step:{step} tau:{TAIL_EMA_APPLY_TAU:g} lambda:{TAIL_EMA_APPLY_LAMBDA:g}"
               f" start_step:{TAIL_EMA_START_STEP}", console=True)
        return True

    @torch.no_grad()
    def sweep(self, step, train_steps, val_fn):
        """val_fn() -> the mean val loss on every rank. Loss runs only (the clock is stopped)."""
        if (WAN_MODE == "on" or self.bufs is None or not TAIL_EMA_LAMBDAS
                or not TAIL_EMA_SWEEP_MIN_STEP <= step <= TAIL_EMA_SWEEP_MAX_STEP
                or (step % TAIL_EMA_SWEEP_EVERY != 0 and step != train_steps)):
            return
        t0 = time.perf_counter()
        pristine = [p.detach().clone() for _, p in self.params]
        for tau, bufs in self.bufs.items():
            for lam in TAIL_EMA_LAMBDAS:
                for (_, p), p0, b in zip(self.params, pristine, bufs):
                    p.data.copy_(p0.lerp(b, lam))
                loss = float(val_fn())
                print0(f"tailavg step:{step}/{train_steps} tau:{tau:g} lambda:{lam:g} val_loss:{loss:.5f}",
                       console=True)
        # .data: an async pipeline's in-flight backwards may hold these params; the swap and the
        # restore leave the values as they were, so they must not bump the autograd version
        for (_, p), p0 in zip(self.params, pristine):
            p.data.copy_(p0)
        print0(f"tailavg sweep step:{step} vals:{len(self.bufs) * len(TAIL_EMA_LAMBDAS)}"
               f" took:{time.perf_counter() - t0:.1f}s", console=True)

def resolve_seed():
    """SEED from env, else a random one drawn on rank 0; every rank gets rank 0's."""
    seed = int(os.environ["SEED"]) if "SEED" in os.environ else int.from_bytes(os.urandom(4), "little") >> 1
    t = torch.tensor([seed], dtype=torch.int64, device=device)
    dist.broadcast(t, src=0)
    return int(t)

def init_params(stage_mod, seed, stage_index):
    # seeded per stage, not per process: a pipeline rank and the twin's i-th stage draw alike
    torch.manual_seed(seed * 1000 + stage_index)
    arch = []
    for name, p in stage_mod.named_parameters():
        w = p.data
        if hasattr(p, "_arch_init"):   # after the base params, so they draw what they draw with ARCH_* off
            arch.append(p)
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
    # ARCH_* draws come from their own generator, so the global RNG is consumed alike with any flags
    gen = torch.Generator(device=next(stage_mod.parameters()).device).manual_seed(10**9 + seed * 1000 + stage_index)
    for p in arch:
        p._arch_init(p.data, gen)
    if ARCH_VO_INIT and stage_index in VO_INIT_LAYERS:
        mimetic_vo_init(stage_mod.block.attn, gen)

@torch.no_grad()
def mimetic_vo_init(attn, gen):
    """#214: W_V = sqrt(beta) I and W_O = -sqrt(beta) I (block-diagonal per head), + noise, so
    W_O W_V = -beta I. On a narrow residual (RESID_DIM < the attention's MODEL_DIM) both are the rectangular
    identity: W_O W_V = -beta I on the residual."""
    s = VO_INIT_BETA ** 0.5
    eye = lambda w: torch.eye(*w.shape, device=w.device)
    noise = lambda w: VO_INIT_NOISE * torch.randn(w.shape, generator=gen, device=w.device)
    attn.v.weight.copy_(s * eye(attn.v.weight) + noise(attn.v.weight))
    attn.proj.weight.copy_(-s * eye(attn.proj.weight) + noise(attn.proj.weight))

# Optimizer for the block matrices (everything else stays on AdamW). OPT_KW overrides its
# keyword arguments, e.g. OPT_KW="lr=3e-3, betas=(0.9, 0.95), precondition_frequency=10".
OPTIM = os.environ.get("OPTIM", "muon")
assert OPTIM in ("muon", "soap_muon", "kl_shampoo", "anvil"), f"unknown OPTIM {OPTIM!r}"

def parse_opt_kw(s):
    import ast
    call = ast.parse(f"f({s})", mode="eval").body
    assert not call.args, f"OPT_KW takes keyword arguments only: {s!r}"
    return {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}

OPT_KW = parse_opt_kw(os.environ.get("OPT_KW", ""))
# ADAM_KIND: the optimizer of everything the matrix optimizer does not take (embedding, LM head,
# 1D params). adamw (default, fused, as before) or nadam (torch.optim.NAdam, same betas / eps /
# decoupled weight decay, momentum_decay 0.004 = Dozat's schedule).
ADAM_KIND = os.environ.get("ADAM_KIND", "adamw")
assert ADAM_KIND in ("adamw", "nadam"), f"ADAM_KIND must be adamw or nadam, got {ADAM_KIND!r}"

########################################
#      SOAP-Muon (block matrices)      #
########################################
# SOAP-Muon: Muon whose Nesterov momentum is first whitened in SOAP's eigenbasis (core of modded-nanogpt track 3's
# SOAP-Muon, PR #278), with the norm-control / cautious weight-decay step rule (UpdateRule). From the internal
# repo's optimizers/ package: update_rules.py, common.py, soap_muon.py.
class UpdateRule:
    def __init__(self, radial_outward=1.0, radial_inward=1.0, uw_floor=0.0, rowfloor=False, radius_pin=False,
                 hyperball=False, cautious=None, wd_sched="lr"):
        assert cautious in (None, "update", "slow_rail"), cautious
        assert wd_sched in ("lr", "lr2"), wd_sched
        assert not (hyperball and (radius_pin or uw_floor > 0 or radial_outward != 1.0 or radial_inward != 1.0)), \
            "hyperball fixes ||W|| itself; it does not combine with radial / uw_floor / radius_pin"
        assert not rowfloor or uw_floor > 0, "rowfloor needs uw_floor > 0"
        self.radial = (radial_outward, radial_inward) if (radial_outward, radial_inward) != (1.0, 1.0) else None
        self.uw_floor, self.rowfloor, self.radius_pin, self.hyperball = uw_floor, rowfloor, radius_pin, hyperball
        self.cautious, self.wd_sched = cautious, wd_sched

    @staticmethod
    def keys():
        return ("radial_outward", "radial_inward", "uw_floor", "rowfloor", "radius_pin", "hyperball",
                "cautious", "wd_sched")

    @torch.no_grad()
    def apply(self, p: Tensor, u: Tensor, lr: float, wd: float, gate_src: Tensor | None = None):
        decay = lr * wd if self.wd_sched == "lr" else lr * lr * wd
        if self.hyperball:
            p_norm = p.float().norm()
            if p_norm > 0:
                new = p.float() - (lr * p_norm / u.float().norm().clamp_min(1e-10)) * u.float()
                p.copy_(new * (p_norm / new.norm().clamp_min(1e-10)))
                return
        if self.radial is not None:
            u = scale_radial_update(u, p, *self.radial)
        if self.uw_floor > 0:
            u = lift_to_uw_floor(u, p, self.uw_floor, self.rowfloor)
        mask = None
        if self.cautious is not None and decay != 0:
            src = u if self.cautious == "update" else gate_src
            assert src is not None, "cautious='slow_rail' needs the optimizer's slow rail"
            mask = (src.float() * p.float() > 0) if self.cautious == "update" else (src.float() * p.float() >= 0)
        target = radius_after_update(p, u, lr) if self.radius_pin else None
        if mask is None and decay != 0:
            p.mul_(1 - decay)                      # the baseline's decoupled decay
        elif mask is not None and target is None:
            p.mul_(1 - decay * mask.to(p.dtype))   # cautious, with the step
        p.add_(u.to(p.dtype), alpha=-lr)
        if target is not None:
            p.mul_((target / p.float().norm().clamp_min(1e-8)).to(p.dtype))
            if mask is not None:
                p.mul_(1 - decay * mask.to(p.dtype))   # cautious, after the pin (#46 POST)


def scale_radial_update(u: Tensor, p: Tensor, outward: float, inward: float) -> Tensor:
    """#29/#46 scale_radial_update. The step is -lr u, so it moves outward when u . p < 0."""
    uf, pf = u.float(), p.float()
    coeff = (uf * pf).sum() / (pf * pf).sum().clamp_min(1e-12)
    radial = coeff * pf
    scale = torch.where(coeff < 0, uf.new_tensor(outward), uf.new_tensor(inward))
    return (uf - radial + scale * radial).to(u.dtype)


def lift_to_uw_floor(u: Tensor, p: Tensor, target: float, rowfloor: bool) -> Tensor:
    """#46: the scalar u/w floor, or RowFloor (RHO = 1) per output row."""
    if rowfloor:
        r = p.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        s = u.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        return (u.float() * torch.clamp(target * r / s, min=1.0)).to(u.dtype)
    p_fro = p.float().norm().clamp_min(1e-8)
    u_fro = u.float().norm().clamp_min(1e-8)
    scale = torch.where(u_fro / p_fro < target, target * p_fro / u_fro, torch.ones_like(p_fro))
    return u * scale.to(u.dtype)


def radius_after_update(p: Tensor, u: Tensor, lr: float) -> Tensor:
    """#46 target_radius_after_update: ||W|| plus the step's first-order radial change."""
    pf = p.float()
    before = pf.norm().clamp_min(1e-8)
    return (before - lr * (u.float() * pf).sum() / before).clamp_min(1e-8)


def gram_frobenius_norm_estimate(G: Tensor, keepdim: bool = False, eps: float = 1e-10) -> Tensor:
    """sqrt(||G^T G||_F) = Schatten-4 norm of G, an upper bound on the spectral norm."""
    X = G.float()
    gram = X.mT @ X if X.size(-2) > X.size(-1) else X @ X.mT
    return gram.norm(dim=(-2, -1), keepdim=keepdim).sqrt().clamp_min(eps)


# COMPUTE_DTYPE=fp16 (train_gpt_internal.py): Turing has no bf16 tensor cores, so the iterations run in fp16 there
NS_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[os.environ.get("COMPUTE_DTYPE", "bf16")]


@torch.compile(dynamic=False)
def soap_zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    """The NS iteration of train_gpt_internal.py's Muon (Frobenius normalization, 12 cubic steps)."""
    X = G.to(NS_DTYPE)
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def sharded_step(params, update_fn, shard: bool):
    """Run update_fn(p) for every p, splitting the work round-robin over ranks when `shard`.

    For the DDP twin, where every rank holds every param and the same summed gradient: rank
    i % world updates params[i] (its optimizer state lives only there) and broadcasts it.
    The pipeline passes shard=False: each rank already owns disjoint params.
    """
    if not shard or not dist.is_initialized() or dist.get_world_size() == 1:
        for p in params:
            update_fn(p)
        return
    world, rank = dist.get_world_size(), dist.get_rank()
    works = []
    for i, p in enumerate(params):
        if i % world == rank:
            update_fn(p)
        works.append(dist.broadcast(p.data, src=i % world, async_op=True))
    for w in works:
        w.wait()


def _eigenbasis(mat: Tensor) -> Tensor:
    eye = torch.eye(mat.size(0), device=mat.device)
    try:
        _, q = torch.linalg.eigh(mat + 1e-30 * eye)
    except RuntimeError:
        _, q = torch.linalg.eigh(mat.double() + 1e-30 * eye.double())
        q = q.float()
    return torch.flip(q, [1])   # descending eigenvalues


def _refresh_basis(gg: Tensor, q: Tensor, exp_avg_sq: Tensor, dim: int):
    """One power iteration + QR, keeping the columns sorted by estimated eigenvalue."""
    gq = gg @ q
    order = torch.argsort((q * gq).sum(0), descending=True)   # = diag(q^T gg q), one n^3 matmul fewer
    exp_avg_sq = exp_avg_sq.index_select(dim, order)
    q, _ = torch.linalg.qr(gq[:, order])                       # = gg @ q[:, order]
    return q, exp_avg_sq


class SoapMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0.0, mu=0.95, beta2=0.90, precondition_frequency=1,
                 denom_power=0.5, eps=1e-8, shard=False, defer_refresh=False, **rule_kw):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        assert all(p.ndim == 2 for p in params)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu, beta2=beta2,
                        precondition_frequency=precondition_frequency, denom_power=denom_power, eps=eps)
        super().__init__(params, defaults)
        self.rule = UpdateRule(**rule_kw)   # norm control / cautious wd, see update_rules.py
        self.shard = shard
        # defer_refresh: the L/R update + basis refresh after step s is first read at step s+1, so
        # run it on a side stream, overlapped with the next pipeline pass. Same math, same bits.
        self.defer_refresh = defer_refresh
        self._side = None   # side CUDA stream, created on first use
        self._pending = None   # thread enqueueing the deferred refreshes
        self._error = None
        # optional gate (a threading.Event, or anything with wait(timeout) / clear()): the refresh is
        # enqueued only once it opens -- in the pipeline, once the next pass's first backward has run --
        # so it never queues ahead of the pipeline fill
        self.refresh_gate = None

    def _init_state(self, p, state):
        state["momentum"] = torch.zeros_like(p)
        rows, cols = p.shape
        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
        state["row_gg"] = p.new_zeros(rows, rows, dtype=torch.float32)
        state["col_gg"] = p.new_zeros(cols, cols, dtype=torch.float32)
        state["q_row"] = state["q_col"] = None
        state["soap_step"] = 0

    @staticmethod
    def _precondition(u: Tensor, state, beta2, denom_power, eps) -> Tensor:
        if state["soap_step"] == 0:   # no basis yet: the first step is plain Muon
            return u
        q_row, q_col = state["q_row"], state["q_col"]
        uf = u.float()
        proj = q_row.T @ uf @ q_col
        state["exp_avg_sq"].mul_(beta2).add_(proj.square(), alpha=1 - beta2)
        precond = q_row @ (proj / state["exp_avg_sq"].clamp_min(eps * eps).pow(denom_power)) @ q_col.T
        precond.mul_(gram_frobenius_norm_estimate(uf, eps=eps) / gram_frobenius_norm_estimate(precond, eps=eps))
        return precond.to(u.dtype)

    @staticmethod
    def _update_preconditioner(g: Tensor, state, beta2, freq):
        gf = g.float()
        first = state["soap_step"] == 0
        refresh = not first and state["soap_step"] % freq == 0
        for side, gg_key, q_key, dim in (("row", "row_gg", "q_row", 0), ("col", "col_gg", "q_col", 1)):
            gg = state[gg_key]
            gg.lerp_(gf @ gf.T if side == "row" else gf.T @ gf, 1 - beta2)
            if first:
                state[q_key] = _eigenbasis(gg)
            elif refresh:
                state[q_key], state["exp_avg_sq"] = _refresh_basis(gg, state[q_key], state["exp_avg_sq"], dim)
        state["soap_step"] += 1

    @torch.no_grad()
    def step(self):
        if self._pending is not None:   # last step's refreshes must land before this step reads Q / exp_avg_sq
            self._pending.join()
            if self._error is not None:
                raise self._error
            self.refresh_ready = self._side.query()   # True: the refresh finished before it was needed
            torch.cuda.current_stream().wait_stream(self._side)
            self._pending = None
        deferred = []
        for group in self.param_groups:
            lr, wd, mu = group["lr"], group["weight_decay"], group["mu"]

            def update(p):
                state = self.state[p]
                if len(state) == 0:
                    self._init_state(p, state)
                g = p.grad
                state["momentum"].lerp_(g, 1 - mu)
                u = g.lerp(state["momentum"], mu)
                u = self._precondition(u, state, group["beta2"], group["denom_power"], group["eps"])
                u = soap_zeropower_via_newtonschulz5(u)
                u *= max(1, p.size(-2) / p.size(-1)) ** 0.5
                self.rule.apply(p, u, lr, wd)
                args = (g, state, group["beta2"], group["precondition_frequency"])
                if self.defer_refresh:
                    deferred.append(args)
                else:
                    self._update_preconditioner(*args)

            sharded_step(group["params"], update, self.shard)
        if deferred:
            if self._side is None:
                self._side = torch.cuda.Stream()
            self._side.wait_stream(torch.cuda.current_stream())
            for g, state, *_ in deferred:
                # tensors freed while the side stream may still read them: the grad (zero_grad)
                # and the exp_avg_sq / Q the refresh replaces
                for t in (g, state["exp_avg_sq"], state["q_row"], state["q_col"]):
                    if t is not None:
                        t.record_stream(self._side)
            # enqueue from a thread: each QR's ~2600 kernel launches fill the launch queue and would
            # block this one for the refresh's whole runtime
            if self.refresh_gate is not None:
                self.refresh_gate.clear()
            self._pending = threading.Thread(target=self._refresh, args=(deferred, torch.cuda.current_device()))
            self._pending.start()

    @torch.no_grad()
    def _refresh(self, deferred, device):
        self._error = None
        try:
            if self.refresh_gate is not None:
                self.refresh_gate.wait(timeout=60)   # timeout: never hang if no backward follows
            with torch.cuda.device(device), torch.cuda.stream(self._side):
                for args in deferred:
                    self._update_preconditioner(*args)
        except BaseException as e:   # re-raised on the training thread at the next step
            self._error = e


def build_matrix_optimizer(params):
    shard = PARALLEL == "ddp"   # every twin rank holds every param: split the work
    assert OPTIM == "soap_muon", "this file carries SOAP-Muon only"
    # defer_refresh (same bits, see SoapMuon): on in the pipeline, where it hides the basis refresh behind the
    # next pass; the DDP twin is a loss run and has no pass to hide it in
    kw = dict(lr=0.02, weight_decay=0.05, mu=0.95, beta2=0.90, precondition_frequency=1,
              defer_refresh=PARALLEL == "pp")
    kw.update(OPT_KW)
    print0(f"matrix optimizer: {OPTIM} {kw} shard={shard}", console=True)
    return SoapMuon(params, shard=shard, **kw)


def build_optimizers(stage_mods):
    """Stage-conditional groups; the DDP twin passes all eight stages, a pipeline rank its own."""
    adamw_groups, muon_params = [], []
    for stage_mod in stage_mods:
        if stage_mod.is_first:
            adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=0.525))
        if stage_mod.is_last:
            adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=0.003))
        adamw_groups.append(dict(params=[p for p in stage_mod.parameters()
                                         if p.ndim < 2 and not hasattr(p, "_arch_opt")], lr=0.01125))
        muon_params += [p for p in stage_mod.block.parameters() if p.ndim >= 2 and not hasattr(p, "_arch_opt")]
        if stage_mod.is_first:   # the EMBED_RANK -> RESID_DIM lift is a matrix like the blocks'
            muon_params.append(stage_mod.lift.weight)
        if stage_mod.widen is not None:   # so is the last stage's RESID_DIM -> MODEL_DIM widen
            muon_params.append(stage_mod.widen.weight)
        # ARCH_* gates and mixing matrices: AdamW, one group each with its own settings
        adamw_groups += [dict(params=[p], **p._arch_opt) for p in stage_mod.parameters() if hasattr(p, "_arch_opt")]
    if ADAM_KIND == "nadam":
        optimizer1 = torch.optim.NAdam(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001,
                                       decoupled_weight_decay=True)
    else:
        optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = build_matrix_optimizer(muon_params)
    optimizers = [optimizer1, optimizer2]
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == {p for stage_mod in stage_mods for p in stage_mod.parameters()}
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    return optimizer1, optimizer2

# LR schedule: flat, then decay over the last cooldown_frac of the run, shaped
#   eta = floor + (1 - floor) * ((1 - progress) / cooldown_frac) ** power
# LR_COOLDOWN_FRAC is the matrix optimizer's, LR_COOLDOWN_FRAC_ADAM AdamW's (default: the same).
# Defaults (1.0 / 1.0 / 0.0) are linear decay from step 0 to zero, the baseline's.
# PowerCool (track 3 #20/#46: lr = min(peak, c (t_end - step)^1.2)) is power 1.2 with the flat
# point as the cooldown start: #46 is Muon cf ~0.82 (flat to 514 of 2900), Adam ~0.49 (to 1487).
# #25 adds nonzero floors (LR_FLOOR, a fraction of the peak).
LR_COOLDOWN_FRAC = float(os.environ.get("LR_COOLDOWN_FRAC", 1.0))
LR_COOLDOWN_FRAC_ADAM = float(os.environ.get("LR_COOLDOWN_FRAC_ADAM", LR_COOLDOWN_FRAC))
LR_POWER = float(os.environ.get("LR_POWER", 1.0))
LR_FLOOR = float(os.environ.get("LR_FLOOR", 0.0))
assert 0 < LR_COOLDOWN_FRAC <= 1 and 0 < LR_COOLDOWN_FRAC_ADAM <= 1 and LR_POWER > 0 and 0 <= LR_FLOOR < 1

def lr_eta(progress, cooldown_frac):
    if progress < 1 - cooldown_frac:
        return 1.0
    shape = (1 - progress) / cooldown_frac
    if LR_POWER != 1.0:
        shape = shape ** LR_POWER
    return shape if LR_FLOOR == 0.0 else LR_FLOOR + (1 - LR_FLOOR) * shape

def set_hparams(step, optimizer1, optimizer2, train_steps):
    progress = step / train_steps
    assert 0 <= progress < 1
    for opt, cooldown_frac in ((optimizer1, LR_COOLDOWN_FRAC_ADAM), (optimizer2, LR_COOLDOWN_FRAC)):
        eta = lr_eta(progress, cooldown_frac)
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * eta
    if hasattr(optimizer2, "set_step"):   # optimizers with their own momentum schedule (anvil)
        optimizer2.set_step(step, train_steps)
    for group in optimizer2.param_groups:  # Muon momentum warmup
        if "mu" in group:
            group["mu"] = 0.85 + 0.12 * min(step / 500, 1.0)

# EMA-Nesterov (track 3 #39/#40, arXiv 2605.25395; ported from #44's EMA_Nesterov): every param
# keeps m <- lerp(m, p_t - p_{t-1}, 1 - NESTEROV_EMA), and before each forward in
# [NESTEROV_START, NESTEROV_END) moves p <- p + NESTEROV_BETA * (AdamW lr / peak) * m, so the
# gradient is taken at the lookahead point and the step is applied from there (it is not undone).
# #44: beta .3, ema .99, active steps 300..1950 of 2900; the defaults scale that window to
# train_steps. NESTEROV_BETA=0: off. Each rank wraps its own params (the twin: all eight stages),
# and the lr ratio is the schedule's, so every rank looks ahead alike.
NESTEROV_BETA = float(os.environ.get("NESTEROV_BETA", 0.0))
NESTEROV_EMA = float(os.environ.get("NESTEROV_EMA", 0.99))
NESTEROV_START = int(os.environ.get("NESTEROV_START", round(300 / 2900 * TRAIN_STEPS)))
NESTEROV_END = int(os.environ.get("NESTEROV_END", TRAIN_STEPS - round(950 / 2900 * TRAIN_STEPS)))

class EmaNesterov:
    def __init__(self, params):
        self.on = NESTEROV_BETA > 0
        self.start, self.end = NESTEROV_START, NESTEROV_END
        if not self.on:
            return
        self.params = list(params)
        self.prev = [p.detach().clone() for p in self.params]
        self.bufs = [torch.zeros_like(p) for p in self.params]
        print0(f"ema_nesterov beta:{NESTEROV_BETA} ema:{NESTEROV_EMA} active:[{self.start},{self.end})",
               console=True)

    @torch.no_grad()
    def lookahead(self, step, train_steps):
        """Before the forward of `step` (#44's `it + 1 > prefill and it < rest`)."""
        if self.on and self.start < step + 1 and step < self.end:
            scale = NESTEROV_BETA * lr_eta(step / train_steps, LR_COOLDOWN_FRAC_ADAM)
            torch._foreach_add_(self.params, self.bufs, alpha=scale)

    @torch.no_grad()
    def accumulate(self):
        """After the optimizer step: m <- lerp(m, p - prev, 1 - ema); prev <- p."""
        if not self.on:
            return
        looks = torch._foreach_sub([p.detach() for p in self.params], self.prev)
        torch._foreach_lerp_(self.bufs, looks, 1 - NESTEROV_EMA)
        torch._foreach_copy_(self.prev, [p.detach() for p in self.params])

    @torch.no_grad()
    def resync(self):
        """After an outside edit of the params (Tail-EMA apply): not a step, so not a direction."""
        if self.on:
            torch._foreach_copy_(self.prev, [p.detach() for p in self.params])


########################################
#        DDP twin (loss run only)      #
########################################
# PARALLEL=ddp trains the SAME model in one process on one GPU, for loss runs only: no pipeline
# means no wire to time. The process runs all eight GPTStages cut at the wire, as the pipeline's
# ranks are, with the wire codecs on, each stage on its own codec state (wire_stage), every
# message coded in the pipeline's order and size (one PP_MBS-sequence microbatch per forward);
# with the async PP_SCHEDULE every stage runs each microbatch on the weights the pipeline's
# stage holds then (see ddp_twin). The pipeline sums the loss over the batch (reduction="sum",
# scale_grads=False), so gradients are accumulated over the microbatches and SUMMED: the same
# gradient as the pipeline's. Must branch before the frozen problem-size block, which asserts
# world_size == 8.
PARALLEL = os.environ.get("PARALLEL", "pp")
assert PARALLEL in ("pp", "ddp"), f"PARALLEL must be 'pp' or 'ddp', got {PARALLEL!r}"

# Checkpoints (DDP twin only): with CKPT_DIR set, the full training state is saved every CKPT_EVERY
# steps to CKPT_DIR/step<N> (only the latest is kept) and a run started with the same CKPT_DIR
# resumes from it. Resuming is bitwise-exact under DETERMINISTIC=1 (and, without it, as close
# as any two runs). Saved: params, AdamW and the matrix optimizer (sharded: one file per rank),
# Tail-EMA and EMA-Nesterov buffers, the early-stop gate; the loader is fast-forwarded.
# A run that finishes (last step or early stop) deletes CKPT_DIR. CKPT_RESUME_FROM (a CKPT_DIR, or
# one of its step<N>) starts a run with an empty CKPT_DIR from another run's checkpoint, e.g. on a
# different GPU count: the sharded optimizer state is regrouped to the new ranks on load (no longer
# bitwise then: the all-reduce order changes). CKPT_EXIT_AFTER=N (tests) stops right after saving N.
CKPT_DIR = os.environ.get("CKPT_DIR", "")
CKPT_RESUME_FROM = os.environ.get("CKPT_RESUME_FROM", "")
CKPT_EVERY = int(os.environ.get("CKPT_EVERY", 500))
CKPT_EXIT_AFTER = int(os.environ.get("CKPT_EXIT_AFTER", 0))

def ckpt_save(step, params, optimizer1, optimizer2, tail_ema, nesterov, training_time):
    """State after `step` updates, i.e. what the loop needs to run step `step` next."""
    root = Path(CKPT_DIR)
    tmp = root / f"step{step}.tmp"
    if rank == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
    dist.barrier()
    torch.save(optimizer2.state_dict(), tmp / f"opt2_rank{rank}.pt")   # sharded: each rank its own
    if rank == 0:   # everything else is identical on every rank
        torch.save(dict(step=step, world_size=world_size, training_time=training_time, gate=dict(_gate),
                        params=[p.detach() for p in params], opt1=optimizer1.state_dict(),
                        tail_ema=tail_ema.bufs,
                        nesterov=(nesterov.prev, nesterov.bufs) if nesterov.on else None),
                   tmp / "common.pt")
    dist.barrier()
    if rank == 0:
        final = root / f"step{step}"
        shutil.rmtree(final, ignore_errors=True)
        os.replace(tmp, final)
        (root / "latest.tmp").write_text(final.name + "\n")
        os.replace(root / "latest.tmp", root / "latest")
        for old in root.glob("step*"):
            if old != final:
                shutil.rmtree(old, ignore_errors=True)
    dist.barrier()
    print0(f"CKPT saved step:{step} -> {root / f'step{step}'}", console=True)

def _ckpt_path(root):
    """A checkpoint dir: root itself if it is a step<N>, else the one root/latest names; None if none."""
    root = Path(root)
    if (root / "common.pt").exists():
        return root
    latest = root / "latest"
    return root / latest.read_text().strip() if latest.exists() else None

def _owned(opt):
    """state_dict indices of the params this rank steps: sharded_step's round-robin within each group."""
    shard = getattr(opt, "shard", False) and world_size > 1
    out, base = set(), 0
    for g in opt.param_groups:
        out |= {base + i for i in range(len(g["params"])) if not shard or i % world_size == rank}
        base += len(g["params"])
    return out

def ckpt_load(params, optimizer1, optimizer2, tail_ema, nesterov):
    """-> (step, training_time) of the latest checkpoint (CKPT_DIR, else CKPT_RESUME_FROM), or None."""
    path = _ckpt_path(CKPT_DIR) if Path(CKPT_DIR).exists() else None
    if path is None and CKPT_RESUME_FROM:
        path = _ckpt_path(CKPT_RESUME_FROM)
        assert path is not None, f"CKPT_RESUME_FROM={CKPT_RESUME_FROM} holds no checkpoint"
    if path is None:
        return None
    common = torch.load(path / "common.pt", map_location=device, weights_only=False)
    with torch.no_grad():
        for p, saved in zip(params, common["params"], strict=True):
            p.copy_(saved)
    optimizer1.load_state_dict(common["opt1"])
    # the matrix optimizer's state is spread over the saving ranks' files: take this rank's share
    # (on any rank count) from whichever file holds it. mmap: only the share is read off disk
    shards = [torch.load(f, map_location="cpu", mmap=True, weights_only=False)
              for f in sorted(path.glob("opt2_rank*.pt"), key=lambda f: int(f.stem[9:]))]
    assert len(shards) == common["world_size"], f"{path}: {len(shards)} optimizer files, saved by {common['world_size']} ranks"
    state = {}
    for i in _owned(optimizer2):
        state.update({i: sd["state"][i] for sd in shards if i in sd["state"]})
    optimizer2.load_state_dict({"state": state, "param_groups": shards[0]["param_groups"]})
    tail_ema.bufs = common["tail_ema"]
    if nesterov.on:
        nesterov.prev, nesterov.bufs = common["nesterov"]
    _gate.update(common["gate"])
    print0(f"CKPT resumed from {path} at step:{common['step']} (saved by {common['world_size']} ranks, "
           f"resumed on {world_size})", console=True)
    return common["step"], common["training_time"]

def twin_warmup(kind: str, P: int):
    """Per-stage warmups of an async PP_SCHEDULE ('async' | 'async-gap<N>'), as the schedule's parse_warmup gives
    them (it is defined after the twin runs); None for '1f1b'."""
    if kind == "1f1b":
        return None
    policy = kind[len("async-"):] if kind.startswith("async-") else "default"
    if policy == "default":
        return [P - s for s in range(P)]
    assert policy.startswith("gap") and policy[3:].isdigit(), f"the twin emulates async and async-gap<N>, not {kind!r}"
    return [1 + int(policy[3:]) * (P - 1 - s) for s in range(P)]

def twin_version(warmup, s: int, f: int, n: int) -> int:
    """The optimizer steps stage s has taken when the async pipeline runs global microbatch f (n per step) on it, the
    weights of its forward and of its stashed backward (schedules/async1f1b.py's async_version)."""
    return (f - warmup[s] + 1) // n if f >= warmup[s] else 0

def ddp_twin():
    global mbs, PP_CHUNK
    assert WAN_MODE == "off", "the DDP twin is a loss run only (WAN_MODE=off): it has no wire to time"
    # Jihun's train_gpt_internal.py twin, for one process. Every stage keeps its own codec state (wire_stage around
    # each stage's forward and backward) and one process codes every message of every boundary in the pipeline's
    # order and size, so the codecs' per-message statistics and their state from message to message (PCA, rate
    # control, the id tables) are the pipeline's. More processes would have to pass each boundary's codec state, the
    # dense id tables included, from rank to rank (his twin does it for the rest, without ID_PRED).
    # Async PP_SCHEDULE: microbatch f meets on stage i the weights stage i had at f's forward, and its backward
    # recomputes on those (stashed) weights, as on the pipeline; so each microbatch runs stage by stage, cut at the
    # wire, each stage on its version from a history of the last few steps' weights.
    # Memory: every stage, the last one too, recomputes its forward in TWIN_CHUNK-sequence nanobatches (the numbers
    # of the pipeline's whole-microbatch recompute and of its last stage's kept activations).
    assert world_size == 1, "the twin with the wire codecs is one process: the id tables do not travel between ranks"
    kind = os.environ.get("PP_SCHEDULE", "1f1b")
    warmup = twin_warmup(kind, NUM_LAYERS)
    if warmup is not None:
        assert PP_RECOMPUTE, "async PP_SCHEDULE on the twin needs PP_RECOMPUTE (as the pipeline run sets it)"
        assert TAIL_EMA_APPLY_STEP <= 0 and NESTEROV_BETA == 0 and not ARCH_MTP and not LOOP_CKPT, \
            "async PP_SCHEDULE supports neither TAIL_EMA_APPLY_STEP, NESTEROV_BETA, ARCH_MTP nor LOOP_CKPT"
    assert not CKPT_DIR, "the twin's checkpoints would miss the codec states and the async weight history"
    val_tokens, batch_size = 20 * 524288, 8 * 64 * 1024   # = the frozen problem size below
    # DDP_SHRINK=n (tests only, e.g. memory checks): batch and val n times smaller, same
    # microbatch, so peak memory is unchanged and steps / vals are n times cheaper
    shrink = int(os.environ.get("DDP_SHRINK", 1))
    if shrink > 1:
        val_tokens, batch_size = val_tokens // shrink, batch_size // shrink
        print0(f"WARNING: DDP_SHRINK={shrink}: batch {batch_size} tokens, val {val_tokens} -- NOT a real run",
               console=True)
    mbs = PP_MBS   # one pipeline microbatch per forward (GPTStage.wire_meta reads the global)
    n = batch_size // 1024 // mbs
    PP_CHUNK = int(os.environ.get("TWIN_CHUNK", 16))
    assert mbs % PP_CHUNK == 0 and (val_tokens // 1024) % mbs == 0
    val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

    model = build_gpt()
    print0(f"total params: {sum(p.numel() for p in model.parameters()):,}", console=True)
    lag = max(math.ceil((w - 1) / n) for w in warmup) if warmup is not None else 0
    print0(f"DDP twin: 1 process, {n} microbatches x {mbs} seqs per step, nanobatch {PP_CHUNK}, schedule {kind}"
           + (f" warmup:{warmup} staleness:{[math.ceil((w - 1) / n) for w in warmup]}" if warmup else ""),
           console=True)
    print0(compression.describe(), console=True)
    stages = [GPTStage(model, i, NUM_LAYERS).cuda() for i in range(NUM_LAYERS)]
    del model
    seed = resolve_seed()
    print0(f"seed: {seed}", console=True)
    for i, s in enumerate(stages):
        init_params(s, seed, i)
    params = [p for s in stages for p in s.parameters()]
    # eight stages' bodies (train and val graphs) in one process: more than dynamo's default 8 per code object
    cfg = torch._dynamo.config
    limit = "recompile_limit" if hasattr(cfg, "recompile_limit") else "cache_size_limit"
    setattr(cfg, limit, max(64, getattr(cfg, limit)))
    for s in stages:   # as the pipeline's recomputing stages: the checkpointed nanobatch body compiled, the rest eager
        s.recompute = 1
        s.body_fn = torch.compile(s._body, dynamic=False)

    def loss_sum(tokens, targets):
        with wire_stage(0):
            x = stages[0](tokens)              # (payload, used), as sent to stage 1
        for i in range(1, NUM_LAYERS - 1):
            with wire_stage(i):
                x = stages[i](*x)
        with wire_stage(NUM_LAYERS - 1):
            return stages[-1](*x, targets=targets)

    stage_params = [list(s.parameters()) for s in stages]
    history = {}   # async: version v -> every stage's params after v optimizer steps (the last `lag`)

    @contextlib.contextmanager
    def weights_of(i, v, cur):
        """Stage i on its version-v weights for the block (the params hold version cur)."""
        if v == cur:
            yield
            return
        ps = stage_params[i]
        with torch.no_grad():
            now = [p.detach().clone() for p in ps]
            torch._foreach_copy_([p.data for p in ps], history[v][i])
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_([p.data for p in ps], now)

    def chunk(tokens, targets, versions, cur):
        """One microbatch as the pipeline computes it: stage i's forward and (recomputing) backward on version
        versions[i]. The stages are cut at the wire like ranks: stage i + 1 gets the payload as a leaf, its gradient
        (coded by the gradient leg in stage i + 1's backward) goes back to stage i."""
        ins, outs, x = [], [], (tokens,)
        for i, s in enumerate(stages):
            if i:
                x = (x[0].detach().requires_grad_(), x[1].detach())
            ins.append(x)
            with weights_of(i, versions[i], cur), wire_stage(i):
                x = s(*x, targets=targets) if s.is_last else s(*x)
            outs.append(x)
        g = None
        for i in reversed(range(len(stages))):
            with weights_of(i, versions[i], cur), wire_stage(i):
                if stages[i].is_last:
                    outs[i].backward()
                else:
                    outs[i][0].backward(g)
            g = ins[i][0].grad if i else None

    @torch.no_grad()
    def twin_val_loss():
        val_loss = torch.zeros((), device=device)
        for i in range(val_tokens // 1024 // mbs):
            sl = slice(i * mbs, (i + 1) * mbs)
            val_loss += loss_sum(val_inputs[sl], val_targets[sl]).float()
        return val_loss / val_tokens

    train_steps = TRAIN_STEPS
    optimizer1, optimizer2 = build_optimizers(stages)
    tail_ema = TailEMA(stages)
    nesterov = EmaNesterov(params)
    if _wandb is not None:
        _wandb.config.update(dict(parallel="ddp", seed=seed, dp_world=world_size, mbs=mbs, twin_chunk=PP_CHUNK,
                                  pp_schedule=kind, train_steps=train_steps,
                                  adamw_lrs=[g["lr"] for g in optimizer1.param_groups],
                                  muon_lr=optimizer2.param_groups[0]["lr"], comp_len=COMP_LEN, general_alpha=GENERAL_ALPHA, embed_rank=EMBED_RANK, resid_dim=RESID_DIM, ffn_hidden=FFN_HIDDEN, optim=OPTIM, opt_kw=OPT_KW, stop_step=STOP_STEP,
                                  stop_baseline=STOP_BASELINE, stop_margin=STOP_MARGIN,
                                  tail_ema_taus=TAIL_EMA_TAUS, tail_ema_start=TAIL_EMA_START_STEP,
                                  tail_ema_lambdas=TAIL_EMA_LAMBDAS, tail_ema_apply_step=TAIL_EMA_APPLY_STEP,
                                  tail_ema_sweep=(TAIL_EMA_SWEEP_MIN_STEP, TAIL_EMA_SWEEP_EVERY),
                                  lr_cooldown_frac=LR_COOLDOWN_FRAC, lr_cooldown_frac_adam=LR_COOLDOWN_FRAC_ADAM,
                                  lr_power=LR_POWER, lr_floor=LR_FLOOR, nesterov_beta=NESTEROV_BETA,
                                  nesterov_ema=NESTEROV_EMA, nesterov_window=(NESTEROV_START, NESTEROV_END)),
                             allow_val_change=True)

    # same loader as the pipeline: the whole batch, PP_MBS sequences per microbatch in order
    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size)
    training_time, last_val_step = 0, 0
    t0 = time.perf_counter()
    for step in range(train_steps + 1):
        if tail_ema.maybe_apply(step):
            nesterov.resync()
        # same cadence and line format as the pipeline's loss run
        val_step_freq = 125 if step / train_steps < 0.9 else 25
        if step == train_steps or step % val_step_freq == 0:
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > last_val_step else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            val_loss = tail_ema.scored(step, twin_val_loss)   # one model: see TailEMA.scored
            print0(f"step:{step}/{train_steps} val_loss:{val_loss.item():.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            if (stats := arch_stats(stages)) is not None:
                print0(f"{stats} step:{step}", console=True)
            tail_ema.sweep(step, train_steps, twin_val_loss)
            if step == train_steps:
                reached = "REACHED" if float(val_loss) <= TARGET_LOSS else "MISSED"
                print0(f"TARGET {TARGET_LOSS} {reached} final val_loss:{float(val_loss):.5f}",
                       console=True)
                if DETERMINISTIC:   # equal hashes across two runs = bitwise-identical training
                    import hashlib
                    h = hashlib.sha256()
                    for p in params:
                        h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
                    print0(f"PARAM_HASH {h.hexdigest()[:16]}", console=True)
                break
            if early_stop(step, val_loss):
                break
            t0 = time.perf_counter()

        inputs, targets = next(train_loader)
        nesterov.lookahead(step, train_steps)
        set_arch_hparams(stages, step, train_steps)
        for k in range(n):   # global microbatch step * n + k
            sl = slice(k * mbs, (k + 1) * mbs)
            versions = ([step] * NUM_LAYERS if warmup is None else
                        [twin_version(warmup, i, step * n + k, n) for i in range(NUM_LAYERS)])
            chunk(inputs[sl], targets[sl], versions, step)
        if step == 0:
            for p in params:
                assert p.grad is not None
        if lag:   # the step-`step` weights, for the next steps' forwards that the pipeline runs on them
            with torch.no_grad():
                history[step] = [[p.detach().clone() for p in ps] for ps in stage_params]
            for v in [v for v in history if v <= step - lag]:
                del history[v]
        set_hparams(step, optimizer1, optimizer2, train_steps)
        optimizer1.step()
        optimizer2.step()
        nesterov.accumulate()
        for p in params:
            p.grad = None
        tail_ema.update(step + 1)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

if PARALLEL == "ddp":
    ddp_twin()
    if _wandb is not None:
        _wandb.finish()
    dist.destroy_process_group()
    sys.exit(0)

# ===== FROZEN: problem size — do not edit between these markers =====
val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024 # tokens per step (512 sequences)
assert world_size == 8, "the model is cut across eight nodes; fewer ranks means fewer metered boundaries"
# ===== END FROZEN =====
mbs = PP_MBS               # sequences per microbatch
n_microbatches = batch_size // 1024 // mbs
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

model = build_gpt()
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
# test knob PP_DETERMINISTIC=1: bitwise-reproducible kernels (deterministic algorithms, math SDPA;
# set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch), so two runs compare bit for bit. Slower.
if int(os.environ.get("PP_DETERMINISTIC", 0)):
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    print0("PP_DETERMINISTIC: deterministic algorithms (warn only), math SDPA", console=True)
print0(compression.describe(), console=True)
if stage_mod.recompute:   # compile the checkpointed nanobatch body; the nanobatch loop and the wire stay eager
    stage_mod.body_fn = torch.compile(stage_mod._enter_body if stage_mod.recompute == 2 else stage_mod._body,
                                      dynamic=False)
    print0(f"activation recompute {stage_mod.recompute}: nanobatch {PP_CHUNK or mbs} of {mbs} sequences per "
           f"microbatch", console=True)
else:
    stage_mod.compile(dynamic=False)
    if PP_RECOMPUTE:
        print0(f"activation recompute {PP_RECOMPUTE} on the other stages; this last stage keeps its "
               f"activations (PP_RECOMPUTE_LAST=0)", console=True)
# Declared wire shapes. None means shape inference, fine for the identity codec.
# A real codec should declare (payload_example, used_example) with requires_grad.
stage_in, stage_out = None, None
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
# ===== PP_SCHEDULE: 1f1b | async | async-<warmup policy> (schedules/async_pp.py) =====
# The schedule owns the training step: schedule.train_step(step, loader) pulls the step's data,
# runs the pipeline and calls optimizer_step (set per trial below) -- after the pipeline step on
# 1f1b, on async on each rank right after its last backward of the step. With PP_RECOMPUTE the
# async backward recomputes the forward, which must see the forward's weights, not the ones a
# later optimizer step left: stash them. (Async rejects LOOP_CKPT, see the trial set-up.)
# async measures its F / B / message costs (steps 2..21) and plans with them: PP_COSTS=<file> keeps
# them for the next run (schedules/async_pp.py, COSTS); comm_time is the meter's message time.
PP_SCHEDULE = os.environ.get("PP_SCHEDULE", "1f1b")
ASYNC = PP_SCHEDULE != "1f1b"
########################################
#   Async pipeline schedule (PP_SCHEDULE)   #
########################################
# Asynchronous (PipeDream-style, weight-stashed) 1F1B that never drains, not even for validation: before each val
# step S the pipe pauses at a cut (every rank has taken its optimizer step S - 1), validates the step-S model on
# dedicated chunk slots and resumes; stage s trains on weights up to ceil((w_s - 1) / n) steps old. The plan comes
# from a simulation of the schedule with costs measured at steps 2..21. From the internal repo's schedules/
# package: async_pp.py and the helpers it takes from __init__.py, async1f1b.py and diagram.py.
import bisect
import gc
import collections
import heapq
import json
import statistics
from collections import defaultdict
from torch.distributed.pipelining.microbatch import split_args_kwargs_into_chunks
from torch.distributed.pipelining.schedules import PipelineScheduleSingle


def one_f_one_b_async(n_stages: int, n_micro: int, steps: int, extra_warmup: int = 0):
    """PipeDream-style 1F1B with no flush between steps: each stage runs ONE continuous 1F1B over
    steps * n_micro microbatches and takes its optimizer step ("O") right after the last backward
    of a step, while forwards of the next step are already in flight. Those ran on the previous
    weights (PipeDream-2BW's one-step delay: on stage s, n_stages - s of the next step's
    microbatches). Entries are (kind, step, mb), "O" with mb -1; the pipe drains only at the end.
    extra_warmup: each stage keeps that many more microbatches in flight (n_stages - stage + extra
    warmup forwards before its first backward); an int for every stage, or one value per stage."""
    total = steps * n_micro
    extra = list(extra_warmup) if isinstance(extra_warmup, (list, tuple)) else [extra_warmup] * n_stages
    orders = []
    for stage in range(n_stages):
        order, f = [], 0
        for _ in range(min(total, n_stages - stage + extra[stage])):   # warmup, once
            order.append(("F", *divmod(f, n_micro))); f += 1
        for b in range(total):
            s, m = divmod(b, n_micro)
            order += [("B", s, m), ("W", s, m)]
            if m == n_micro - 1:
                order.append(("O", s, -1))
            if f < total:
                order.append(("F", *divmod(f, n_micro))); f += 1
        orders.append(order)
    return orders


def validate_steps(orders, n_micro: int, steps: int):
    """Multi-step (kind, step, mb) orders: per stage F, B, W once per microbatch in that order, and
    one "O" per step after all of that step's B / W and before any B / W of the next step (the
    gradient buffer holds one step at a time). Forwards may run ahead of "O" (the async part)."""
    for stage, order in enumerate(orders):
        seen = {"F": set(), "B": set(), "W": set()}
        opt_done = -1
        for kind, s, m in order:
            if kind == "O":
                assert s == opt_done + 1, f"stage {stage}: O{s} out of order"
                assert all((s, j) in seen["B"] and (s, j) in seen["W"] for j in range(n_micro)), \
                    f"stage {stage}: O{s} before its backwards"
                opt_done = s
                continue
            if kind in "BW":
                assert s == opt_done + 1, f"stage {stage}: {kind}{s}.{m} on the wrong side of an O"
            if kind == "B":
                assert (s, m) in seen["F"], f"stage {stage}: B{s}.{m} before F"
            if kind == "W":
                assert (s, m) in seen["B"], f"stage {stage}: W{s}.{m} before B"
            assert (s, m) not in seen[kind], f"stage {stage}: {kind}{s}.{m} twice"
            seen[kind].add((s, m))
        assert opt_done == steps - 1 and all(len(v) == steps * n_micro for v in seen.values()), \
            f"stage {stage}: incomplete"
    return orders


def _per(c, P):
    return [float(x) for x in c] if isinstance(c, (list, tuple)) else [float(c)] * P


def simulate(orders, cost_f, cost_b, cost_w, comm_f, comm_b=None, cost_opt=0.0, steps=1,
             channel="link"):
    """Discrete-event run of `orders` (one F/B/W list per stage, as schedules.make returns).

    Returns (bars, msgs, end):
      bars  [(stage, kind, step, mb, start, end)]               kind in F B W O
      msgs  [(boundary, dir, step, mb, ready, start, end)]      boundary i joins stage i, i+1;
                                                                dir "F" is i -> i+1, "B" i+1 -> i
    """
    assert channel in ("link", "meter")
    P = len(orders)
    cf, cb, cw = _per(cost_f, P), _per(cost_b, P), _per(cost_w, P)
    comm_b = comm_f if comm_b is None else comm_b
    # message time: scalar, or one value per RECEIVING stage (e.g. a cheaper codec into one rank)
    occ = {"F": _per(comm_f, P), "B": _per(comm_b, P)}
    cost = {"F": cf, "B": cb, "W": cw, "O": [float(cost_opt)] * P}
    # per-stage action lists over all steps: (kind, step, mb). Orders already given that way
    # (one_f_one_b_async) are used as is; one-step orders repeat `steps` times, each closed by "O"
    if orders and orders[0] and len(orders[0][0]) == 3:
        acts = [list(o) for o in orders]
    else:
        acts = [[(k, s, m) for s in range(steps) for k, m in orders[r] + [("O", -1)]] for r in range(P)]

    # a message is keyed (dir, receiving stage, step, mb); its channel is chan(dir, receiver)
    def chan(d, recv):
        if channel == "meter":
            return recv                                   # the receiver's inbound wire
        return recv - 1 if d == "F" else recv             # the boundary's half-duplex link

    # meter: each wire serves its messages in the order its receiver consumes them
    wire_order = defaultdict(list)
    if channel == "meter":
        for r in range(P):
            for k, s, m in acts[r]:
                if (k == "F" and r > 0) or (k == "B" and r < P - 1):
                    wire_order[r].append((k, r, s, m))
    wire_pos = defaultdict(int)

    events, seq = [], 0
    def push(t, *ev):
        nonlocal seq
        heapq.heappush(events, (t, seq, ev)); seq += 1

    ptr, busy = [0] * P, [False] * P
    arrived = set()
    queue = defaultdict(list)      # channel -> heap of (ready, seq, msg) (link) / {msg: ready} (meter)
    ready_at = {}
    chan_busy = defaultdict(bool)
    bars, msgs = [], []

    def needs(r, k, s, m):
        if k == "F" and r > 0:
            return ("F", r, s, m)
        if k == "B" and r < P - 1:
            return ("B", r, s, m)
        return None

    def try_rank(r, now):
        if busy[r] or ptr[r] >= len(acts[r]):
            return
        k, s, m = acts[r][ptr[r]]
        need = needs(r, k, s, m)
        if need is not None and need not in arrived:
            return
        busy[r] = True
        push(now + cost[k][r], "done", r, k, s, m, now)

    def try_chan(c, now):
        if chan_busy[c]:
            return
        if channel == "link":
            if not queue[c]:
                return
            _, _, msg = heapq.heappop(queue[c])
        else:
            order = wire_order[c]
            if wire_pos[c] >= len(order) or order[wire_pos[c]] not in ready_at:
                return
            msg = order[wire_pos[c]]; wire_pos[c] += 1
        chan_busy[c] = True
        dur = occ[msg[0]][msg[1]]
        push(now + dur, "arrive", c, msg, now)

    def send(msg, now):
        nonlocal seq
        ready_at[msg] = now
        c = chan(msg[0], msg[1])
        if channel == "link":
            heapq.heappush(queue[c], (now, seq, msg)); seq += 1
        try_chan(c, now)

    for r in range(P):
        try_rank(r, 0.0)
    while events:
        now, _, ev = heapq.heappop(events)
        if ev[0] == "done":
            _, r, k, s, m, start = ev
            bars.append((r, k, s, m, start, now))
            busy[r] = False; ptr[r] += 1
            if k == "F" and r < P - 1:
                send(("F", r + 1, s, m), now)
            elif k == "B" and r > 0:
                send(("B", r - 1, s, m), now)
            try_rank(r, now)
        else:
            _, c, msg, start = ev
            d, recv, s, m = msg
            msgs.append((recv - 1 if d == "F" else recv, d, s, m, ready_at[msg], start, now))
            arrived.add(msg)
            chan_busy[c] = False
            try_chan(c, now)
            try_rank(recv, now)
    stuck = [r for r in range(P) if ptr[r] < len(acts[r])]
    assert not stuck, f"deadlock: stages {stuck} stuck at {[acts[r][ptr[r]] for r in stuck]}"
    end = max(b[5] for b in bars)
    return bars, msgs, end


POLICIES = ("default", "wstar", "gap2")


def warmups(policy, n_stages: int) -> list[int]:
    """Forwards each stage runs before its first backward: a policy name, 'a,b,...' or a list."""
    P = n_stages
    if isinstance(policy, str) and policy in POLICIES:
        if policy == "default":
            return [P - s for s in range(P)]
        gaps = [2] * (P - 1)
        if policy == "wstar" and P > 2:
            gaps[0] = gaps[-1] = 1
        w = [1]
        for g in reversed(gaps):
            w.insert(0, w[0] + g)
        return w
    w = [int(x) for x in policy.split(",")] if isinstance(policy, str) else [int(x) for x in policy]
    assert len(w) == P, f"warmup needs {P} values, got {w}"
    assert w[-1] >= 1 and all(a > b for a, b in zip(w, w[1:])), \
        f"warmup must decrease strictly along the pipe and end at >= 1, got {w}"
    return w


def staleness(warmup, n_micro: int) -> list[int]:
    """Per stage, the most optimizer steps a forward (and its stashed backward) is behind."""
    return [math.ceil((w - 1) / n_micro) for w in warmup]


def _window(prog, r, P):
    """Widest span of microbatches this rank holds at once: recv buffer posted (or forward run,
    on stage 0) until its backward ran. Opens and closes are both in microbatch order, so chunk
    id f % ring never collides while the span fits."""
    lo, hi, widest = 0, -1, 0
    for kind, f in prog:
        if kind in ("recv_F", "recv_B") or kind == "F" and r == 0:
            hi = max(hi, f)
        elif kind == "B":
            lo = f + 1
        widest = max(widest, hi - lo + 1)
    return widest


def _split(args, kwargs, target, n):
    """Schedule1F1B's microbatching: every tensor split along dim 0 into n chunks."""
    if args or kwargs:
        args_mbs, kwargs_mbs = split_args_kwargs_into_chunks(args, kwargs, n)
    else:
        args_mbs, kwargs_mbs = [()] * n, [{}] * n
    targets = list(torch.tensor_split(target, n)) if target is not None else [None] * n
    return args_mbs, kwargs_mbs, targets


def _post(ops):
    return dist.batch_isend_irecv(ops) if ops else []


########################################
#        Policies and cadence          #
########################################

def parse_warmup(policy: str, P: int) -> list[int]:
    """'default' | 'gap2b1' / 'wstar' | 'gap2' | 'gap<N>' | 'a,b,...' -> per-stage warmups."""
    if policy in ("default", "wstar", "gap2"):
        return warmups(policy, P)
    if policy == "gap2b1":
        return warmups("wstar", P)
    if policy.startswith("gap") and policy[3:].isdigit():
        g = int(policy[3:])
        return [1 + g * (P - 1 - s) for s in range(P)]
    return warmups(policy, P)   # explicit list, validated there


def frozen_val_steps(train_steps: int, wan_on: bool) -> list[int]:
    """The frozen loop's validation steps strictly inside the run (step 0 and the last are not cuts):
    every 10 with the wire on; 125, then 25 in the last 10%, with it off."""
    out = []
    for s in range(1, train_steps):
        freq = 10 if wan_on else (125 if s / train_steps < 0.9 else 25)
        if s % freq == 0:
            out.append(s)
    return out


def default_batch_fn(stage, inputs, targets):
    """(args, kwargs, target) one step's data gives this stage, as train_gpt*.py calls Schedule1F1B:
    the first stage takes the inputs, the last the targets (loss target and forward kwarg)."""
    if stage.is_first:
        return (inputs,), {}, None
    if stage.is_last:
        return (), {"targets": targets}, targets
    return (), {}, None


def make_schedule(kind: str, stage, n_microbatches: int, loss_fn, *, stash_weights: bool = False,
                  batch_fn=default_batch_fn, snapshot_fns=None, log=print, comm_time=None):
    """See the module docstring. snapshot_fns = (save, load): extra per-rank state (e.g. weight-
    averaging buffers) the async schedule snapshots with the weights at each validation step.
    comm_time(bits) -> seconds a message of that size holds the wire (the meter's), for the measured
    costs (module docstring, COSTS); None: messages are not timed."""
    if kind == "1f1b":
        return SyncPP(stage, n_microbatches, loss_fn, batch_fn=batch_fn, log=log)
    assert kind == "async" or kind.startswith("async-"), f"unknown schedule {kind!r}"
    policy = kind[len("async-"):] if kind.startswith("async-") else "default"
    return AsyncPP(stage, n_microbatches, parse_warmup(policy, stage.num_stages), loss_fn,
                   stash_weights=stash_weights, batch_fn=batch_fn, snapshot_fns=snapshot_fns, log=log,
                   name=kind, comm_time=comm_time)


########################################
#        Planning (no torch)           #
########################################

class RunPlan:
    """Every rank's program for one never-drained run, and the cut before each validation step."""

    def __init__(self, P, n, steps, warmup, cut_steps, costs=(1.0, 2.0, 1.0), skew=None):
        """costs: (F, B, message) or (F, B, activation message, gradient message), each a scalar or
        one value per stage (messages: per receiving stage). skew: per-rank seconds added to the
        simulated cut time (reskew)."""
        self.skew = list(skew) if skew is not None else [0.0] * P
        self.P, self.n, self.steps, self.warmup = P, n, steps, list(warmup)
        extra = [warmup[s] - (P - s) for s in range(P)]
        orders = validate_steps(one_f_one_b_async(P, n, steps, extra), n, steps)
        cf, cb, *comm = costs
        bars, msgs, _ = simulate(orders, cf, cb, 0.0, comm[0], comm[1] if len(comm) > 1 else None,
                                 steps=steps, channel="meter")
        # a causal global message order (messages by send time; ties are causally independent)
        order = sorted(msgs, key=lambda x: (x[4], x[0] + (x[1] == "B"), x[1], x[2], x[3]))
        self.comp = [[(k, s * n + m if k != "O" else s) for k, s, m in orders[r] if k != "W"]
                     for r in range(P)]
        self.programs = []
        for r in range(P):   # computes as late as possible, each send right after its producer
            comp, prog, ptr = self.comp[r], [], 0
            for bd, d, s, m, *_ in order:
                f = s * n + m
                sender, receiver = (bd, bd + 1) if d == "F" else (bd + 1, bd)
                if sender == r:
                    while True:
                        prog.append(comp[ptr]); ptr += 1
                        if prog[-1] == (d, f):
                            break
                    prog.append(("send_" + d, f))
                elif receiver == r:
                    prog.append(("recv_" + d, f))
            prog += comp[ptr:]
            self.programs.append(prog)
        self.idx = [{op: i for i, op in enumerate(self.comp[r])} for r in range(P)]
        self.pos = [{op: i for i, op in enumerate(self.programs[r]) if op[0] in ("F", "B", "O")}
                    for r in range(P)]
        self.ring = max(_window(prog, r, P) for r, prog in enumerate(self.programs))
        # simulated start time of every compute (balances the cuts)
        start = {}
        for r, kind, s, m, t0, t1 in bars:
            if kind != "W":
                start[(r, kind, s * n + m if kind != "O" else s)] = (t0, t1)
        self.t0 = [[start[(r, k, f)][0] for k, f in self.comp[r]] for r in range(P)]
        # the simulated wavefront time of each cut: the end of rank 0's optimizer step S-1
        self.tstar = {S: start[(0, "O", S - 1)][1] for S in cut_steps}
        self.cuts = {}
        prev = [0] * P
        for S in sorted(cut_steps):
            assert 1 <= S < steps
            c = self._cut(S)
            assert all(a >= b for a, b in zip(c, prev)), f"cut {S} behind the previous one"
            self.cuts[S] = c
            prev = c
        self._check_phases()

    def _cut(self, S):
        """Executed-compute prefix lengths per rank before validation step S (module docstring)."""
        P, idx, comp = self.P, self.idx, self.comp
        k = S - 1
        omin = [idx[r][("O", k)] + 1 for r in range(P)]
        tstar = self.tstar[S]
        c = [max(omin[r], bisect.bisect_left(self.t0[r], tstar + self.skew[r])) for r in range(P)]
        changed = True
        while changed:   # shrink to the largest dataflow-closed prefixes (never below omin)
            changed = False
            for r in range(P):
                for i in range(omin[r], c[r]):
                    kind, f = comp[r][i]
                    if kind == "F" and r > 0 and idx[r - 1][("F", f)] >= c[r - 1] or \
                            kind == "B" and r < P - 1 and idx[r + 1][("B", f)] >= c[r + 1]:
                        c[r] = i
                        changed = True
                        break
        for r in range(P):   # the prefixes up to each rank's optimizer step are closed by construction
            assert c[r] >= omin[r], f"cut {S}: rank {r} cannot reach its optimizer step"
        return c

    def reskew(self, skew, after):
        """Re-place every cut after step `after` with new per-rank skew (seconds); the programs (send /
        recv order) stay. Returns the steps whose cut moved. Every rank must call this with the same skew."""
        self.skew = list(skew)
        moved, prev = [], None
        for S in sorted(self.cuts):
            if S <= after:
                prev = self.cuts[S]
                continue
            c = self._cut(S)
            if prev is not None:
                c = [max(a, b) for a, b in zip(c, prev)]
            if c != self.cuts[S]:
                moved.append(S)
            self.cuts[S] = c
            prev = c
        if moved:
            self._check_phases()
        return moved

    def in_cut(self, r, op, c):
        """Whether program op `op` of rank r runs before a pause at executed-compute prefixes c."""
        kind, f = op
        if kind in ("F", "B", "O"):
            return self.idx[r][op] < c[r]
        d = kind[-1]
        consumer = r + 1 if kind == "send_F" else r - 1 if kind == "send_B" else r
        return self.idx[consumer][(d, f)] < c[consumer]

    def phase_end(self, r, c):
        """One past the last program index of rank r inside the cut (a send follows its producer)."""
        if c[r] == 0:
            return 0
        return self.pos[r][self.comp[r][c[r] - 1]] + 2

    def _check_phases(self):
        """Run every phase (start -> cut, cut -> cut, last cut -> drain) on the NCCL model: one FIFO
        of P2P ops per rank, the head op completing when its mate heads the peer's FIFO, a compute
        blocking until its receive completed; at each pause every FIFO must be empty."""
        P, progs = self.P, self.programs
        done = [bytearray(len(p)) for p in progs]
        recvd = set()
        mate = {"send_F": "recv_F", "recv_F": "send_F", "send_B": "recv_B", "recv_B": "send_B"}
        peer = lambda r, kind: r + 1 if kind in ("send_F", "recv_B") else r - 1
        start = [0] * P
        for c in list(self.cuts.values()) + [None]:
            seqs = []
            for r in range(P):
                end = len(progs[r]) if c is None else self.phase_end(r, c)
                seqs.append([i for i in range(start[r], end)
                             if not done[r][i] and (c is None or self.in_cut(r, progs[r][i], c))])
            pc, fifo = [0] * P, [collections.deque() for _ in range(P)]
            while True:
                moved = False
                for r in range(P):
                    while pc[r] < len(seqs[r]):
                        i = seqs[r][pc[r]]
                        kind, f = progs[r][i]
                        if kind in mate:
                            fifo[r].append((kind, f))
                        elif kind in ("F", "B") and (kind == "F" and r > 0 or kind == "B" and r < P - 1) \
                                and (r, kind, f) not in recvd:
                            break
                        done[r][i] = 1; pc[r] += 1; moved = True
                for r in range(P):
                    if fifo[r]:
                        kind, f = fifo[r][0]
                        q = peer(r, kind)
                        if fifo[q] and fifo[q][0] == (mate[kind], f):
                            fifo[r].popleft(); fifo[q].popleft(); moved = True
                            recvd.add((r if kind.startswith("recv_") else q, kind[-1], f))
                if not moved:
                    break
            stuck = [r for r in range(P) if pc[r] < len(seqs[r]) or fifo[r]]
            assert not stuck, f"phase deadlock on ranks {stuck}"
            for r in range(P):
                while start[r] < len(progs[r]) and done[r][start[r]]:
                    start[r] += 1
        assert all(all(d) for d in done), "ops left after the drain"

    def lookahead(self, r):
        """Steps of data past the current one rank r's first / last stage may need before a pause."""
        need = math.ceil(self.warmup[0] / self.n) + 1
        comp = self.comp[r]
        for S, c in self.cuts.items():
            i = c[r] - 1
            while i >= 0 and comp[i][0] != "F":
                i -= 1
            if i >= 0:
                need = max(need, comp[i][1] // self.n - (S - 1))
        return need


########################################
#          Runtime (torch)             #
########################################

class SyncPP:
    """torch's Schedule1F1B behind the same train_step / eval interface."""
    owns_optimizer = True

    def __init__(self, stage, n_microbatches, loss_fn, batch_fn=default_batch_fn, log=print):
        self.stage, self.batch_fn, self.log = stage, batch_fn, log
        self.inner = Schedule1F1B(stage, n_microbatches=n_microbatches, loss_fn=loss_fn, scale_grads=False)
        self.optimizer_step = None

    def prepare(self, train_steps, optimizer_step, wan_on=False, val_steps=None, costs=None):
        self.optimizer_step = optimizer_step
        self.log(f"pipeline schedule: 1f1b n_microbatches:{self.inner._n_microbatches}")

    def train_step(self, step, loader):
        inputs, targets = next(loader)
        args, kwargs, target = self.batch_fn(self.stage, inputs, targets)
        self.inner.step(*args, target=target, return_outputs=False, **kwargs)
        self.optimizer_step(step)

    def eval(self, *args, **kwargs):
        return self.inner.eval(*args, **kwargs)


def _hashable(costs):
    return tuple(tuple(c) if isinstance(c, (list, tuple)) else c for c in costs)


COSTS_ENV = "PP_COSTS"   # module docstring, COSTS
# Cut adaptation: at each validation every rank measures how long it waited between its pause and the start
# of validation (its own clock); the waits are gathered and, when their spread exceeds ADAPT_TOL, the later
# cuts are re-placed (RunPlan.reskew) with skew += ADAPT_GAIN * (wait - min wait). Inside the validation
# window (clock stopped), identically on every rank.
ADAPT_TOL, ADAPT_GAIN = 0.1, 0.3


class AsyncPP(PipelineScheduleSingle):
    """Async 1F1B over the whole run, paused (never drained) for validation. See the module docstring."""
    owns_optimizer = True

    def __init__(self, stage, n_microbatches, warmup, loss_fn, *, stash_weights=False,
                 batch_fn=default_batch_fn, snapshot_fns=None, log=print, name="async", comm_time=None,
                 measure_steps=(2, 22)):
        self.n, self.warmup, self.name = n_microbatches, list(warmup), name
        self.staleness = staleness(self.warmup, n_microbatches)
        self.stash_weights, self.batch_fn, self.snapshot_fns, self.log = stash_weights, batch_fn, snapshot_fns, log
        self.comm_time, self.measure_steps = comm_time, measure_steps
        self._stage_ref, self._loss_fn_ref = stage, loss_fn
        self.plan = None
        self.measured = None   # (F, B, activation message, gradient message) seconds, per stage

    def _resolve_costs(self, costs, P):
        """-> (costs, where they came from); precedence in the module docstring (COSTS)."""
        if costs is not None:
            return costs, "given"
        path = os.environ.get(COSTS_ENV)
        if path and os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            if (d.get("P"), d.get("n")) == (P, self.n):
                return (d["F"], d["B"], d["msg_F"], d["msg_B"]), f"measured ({path})"
            self.log(f"{path} was measured for P={d.get('P')} n={d.get('n')}, not P={P} n={self.n}: ignored")
        if self.measured is not None:
            return self.measured, "measured (previous trial)"
        return (1.0, 2.0, 1.0), "default 1:2:1"

    # ---- set-up (per trial, before the clock) ----
    def prepare(self, train_steps, optimizer_step, wan_on=False, val_steps=None, costs=None):
        """Plan the run (every rank plans every program, identically) and reset the runtime.
        val_steps: the loop's validation steps (default: the frozen cadence); costs: (F, B, message)
        seconds (module docstring, COSTS) the plan is simulated with; None: measured or default."""
        stage = self._stage_ref
        P = stage.num_stages
        cuts = sorted(set(val_steps if val_steps is not None else frozen_val_steps(train_steps, wan_on))
                      - {0, train_steps})
        costs, source = self._resolve_costs(costs, P)
        key = (train_steps, tuple(cuts), _hashable(costs))
        if self.plan is None or self.plan_key != key:
            t = time.perf_counter()
            plan = RunPlan(P, self.n, train_steps, self.warmup, cuts, costs)
            if getattr(self, "_initialized_super", False) and plan.ring > self.ring:
                # the chunk slots are fixed by the first plan: keep its costs
                self.log(f"plan with {source} costs needs {plan.ring} chunk slots, the first plan "
                         f"allotted {self.ring}: planning with the first plan's costs")
                costs, source = self.plan_key[2], "the first plan's"
                key = (train_steps, tuple(cuts), costs)
                plan = RunPlan(P, self.n, train_steps, self.warmup, cuts, costs)
                assert plan.ring <= self.ring, "a later plan needs more chunk slots than the first"
            self.plan, self.plan_key = plan, key
            self.log(f"pipeline schedule: {self.name} n_microbatches:{self.n} warmup:{self.warmup} "
                     f"staleness:{self.staleness} steps:{train_steps} validation pauses:{len(cuts)} "
                     f"chunk slots:{self.plan.ring}+{self.n} stash:{self.stash_weights} "
                     f"costs:{source} planned in {time.perf_counter() - t:.1f}s")
        if not getattr(self, "_initialized_super", False):
            self.ring = self.plan.ring
            # training cycles through `ring` chunk slots, validation uses the next n
            super().__init__(stage, n_microbatches=self.ring + self.n, loss_fn=self._loss_fn_ref,
                             scale_grads=False)
            self._initialized_super = True
        self.optimizer_step = optimizer_step
        self.train_steps = train_steps
        r = stage.stage_index
        self.prog = self.plan.programs[r]
        self.done = bytearray(len(self.prog))
        self.pc = 0
        self.ahead = self.plan.lookahead(r)
        self.fed = 0
        self._data, self._recv, self._losses, self._version, self._stash = {}, {}, {}, {}, {}
        self._send_works, self._snap, self._paused, self._steps_done = [], {}, None, 0
        self._first = True
        self._needs_data = None   # set at the first feed: does batch_fn give this stage any data?
        self._probe, self._pending, self._reported = None, [], False
        self._samples = collections.defaultdict(list)
        self._gc_frozen = getattr(self, "_gc_frozen", False)
        self._adapt_due, self._pause_t, self._pause_S = False, None, None
        self._hook_recv(stage)
        stage.clear_runtime_states()

    # ---- cost measurement (module docstring, COSTS) ----
    def _hook_recv(self, stage):
        """Wrap the stage's receive retrieval (the meter's, when it is a SimPipelineStage): a measured
        compute starts when its input was delivered, and the message size is taken there."""
        if getattr(stage, "_async_pp_hooked", False):
            return
        for name in ("_retrieve_recv_activations", "_retrieve_recv_grads"):
            def hook(chunk_id, _orig=getattr(stage, name)):
                out = _orig(chunk_id)
                if self._probe is not None:
                    vals = list(out) if isinstance(out, (list, tuple)) else [out]
                    nbytes = stage._billable(vals) if hasattr(stage, "_billable") else \
                        sum(t.element_size() * t.numel() for t in vals if isinstance(t, torch.Tensor))
                    ready = torch.cuda.Event(enable_timing=True)
                    ready.record()
                    self._probe = (ready, 8 * nbytes)
                return out
            setattr(stage, name, hook)
        stage._async_pp_hooked = True

    def _measuring(self, f):
        a, b = self.measure_steps
        return not self._reported and a <= f // self.n < b and torch.cuda.is_available()

    def _timed(self, kind, f, run):
        """run() a compute; inside the measurement window time it from its input's delivery."""
        if not self._measuring(f):
            return run()
        start = torch.cuda.Event(enable_timing=True)
        start.record()
        self._probe = ()
        try:
            return run()
        finally:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            ready, bits = self._probe if self._probe else (start, None)
            self._pending.append((kind, ready, end, bits))
            self._probe = None

    def _collect(self, S=None):
        """At a pause before step S (None: the end of the run) on every rank: resolve the timings and,
        once the window is complete, report (a collective, so every rank gets here at the same S)."""
        if self._pending:
            torch.cuda.synchronize()
            for kind, a, b, bits in self._pending:
                self._samples[kind].append(a.elapsed_time(b) / 1e3)
                if bits is not None:
                    self._samples["bits_" + kind].append(bits)
            self._pending = []
        if self._reported or not dist.is_initialized() or (S is not None and S < self.measure_steps[1]):
            return
        self._reported = True
        P = self._stage.num_stages
        mine = {k: statistics.median(v) for k, v in self._samples.items() if v}
        every = [None] * P
        dist.all_gather_object(every, mine)
        F = [d.get("F", 0.0) for d in every]
        B = [d.get("B", 0.0) for d in every]
        secs = (lambda bits: self.comm_time(bits) if bits else 0.0) if self.comm_time else (lambda bits: 0.0)
        msg_F = [secs(d.get("bits_F")) for d in every]   # into rank r (rank 0 receives none)
        msg_B = [secs(d.get("bits_B")) for d in every]   # into rank r (the last rank receives none)
        self.measured = (F, B, msg_F, msg_B)
        a, b = self.measure_steps
        ms = lambda v: [round(x * 1e3, 2) for x in v]
        self.log(f"measured costs (medians over steps {a}..{min(b, self.train_steps) - 1}): F ms {ms(F)}, "
                 f"B ms {ms(B)}, activation message ms into each rank {ms(msg_F)}, gradient message ms "
                 f"{ms(msg_B)}" + ("" if self.comm_time else " (no comm_time: messages not timed)"))
        path = os.environ.get(COSTS_ENV)
        if path and self._stage.stage_index == 0:
            tmp = f"{path}.tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(dict(P=P, n=self.n, F=F, B=B, msg_F=msg_F, msg_B=msg_B, steps=[a, b],
                               bits_F=[d.get("bits_F") for d in every],
                               bits_B=[d.get("bits_B") for d in every]), f, indent=1)
            os.replace(tmp, path)
            self.log(f"measured costs written to {path}: a later run with {COSTS_ENV}={path} plans with them")

    def _step_microbatches(self, *args, **kwargs):
        raise NotImplementedError("AsyncPP runs through train_step()")

    # ---- training ----
    def train_step(self, step, loader):
        stage, T = self._stage, self.train_steps
        if step == 0 and not self._first:   # a new trial: start the run over
            self._reset()
        self._resume()
        if step == 2 and not self._gc_frozen:   # after the compile steps: the heap alive now is never scanned again
            self._gc_frozen = True
            n = gc.collect(); gc.freeze()
            self.log(f"gc: collected {n}, froze {gc.get_freeze_count()} objects at step {step}")
        while self.fed < min(step + 1 + self.ahead, T):   # data a few steps ahead (loader order kept)
            inputs, targets = next(loader)
            args, kwargs, target = self.batch_fn(stage, inputs, targets)
            args_mbs, kwargs_mbs, targets_mbs = _split(args, kwargs, target, self.n)
            if self._needs_data is None:
                self._needs_data = bool(args or kwargs or target is not None)
            # a stage without data (the middle ones under default_batch_fn) runs its forwards as soon
            # as their activations arrive, possibly before the loader reaches that step: keep nothing
            # for it, or entries fed after their forward would never be popped
            for m in range(self.n if self._needs_data else 0):
                self._data[self.fed * self.n + m] = (args_mbs[m], kwargs_mbs[m], targets_mbs[m])
            if self._first:
                stage.has_backward = True
                self._initialize_stage(args_mbs[0], kwargs_mbs[0], targets_mbs[0])
                self._first = False
            self.fed += 1
        nxt = [S for S in self.plan.cuts if S > step]
        if step == T - 1:
            self._run(None, must=True)
            self._finish()
        elif nxt and nxt[0] == step + 1:
            self._run(self.plan.cuts[step + 1], must=True)
            self._pause(step + 1)
        else:
            self._run(self.plan.cuts[nxt[0]] if nxt else None, must=False)

    def _reset(self):   # the costs: as prepare() resolves them (this trial's measurement, if any)
        self.prepare(self.train_steps, self.optimizer_step, val_steps=list(self.plan.cuts))

    def _run(self, c, must):
        """Execute this rank's not-yet-done ops that lie inside cut c (None: everything), in program
        order; with must=False stop at a forward whose data has not been fed yet."""
        stage, n, plan, prog = self._stage, self.n, self.plan, self.prog
        r = stage.stage_index
        end = len(prog) if c is None else plan.phase_end(r, c)
        i = self.pc
        while i < end:
            if self.done[i] or (c is not None and not plan.in_cut(r, prog[i], c)):
                i += 1
                continue
            kind, f = prog[i]
            if kind == "F" and f not in self._data and self._needs_data:
                assert not must, f"rank {r}: F{f} needs data not fed (lookahead {self.ahead})"
                break
            self._exec(kind, f)
            self.done[i] = 1
            i += 1
        while self.pc < len(prog) and self.done[self.pc]:
            self.pc += 1

    def _exec(self, kind, f):
        stage = self._stage
        c = f % self.ring if kind != "O" else None
        if kind == "recv_F":
            self._recv[("F", f)] = _post(stage.get_fwd_recv_ops(c))
        elif kind == "recv_B":
            self._recv[("B", f)] = _post(stage.get_bwd_recv_ops(c))
        elif kind == "send_F":
            self._send_works += _post(stage.get_fwd_send_ops(c))
        elif kind == "send_B":
            self._send_works += _post(stage.get_bwd_send_ops(c))
        elif kind == "F":
            self._forward(f, c)
        elif kind == "B":
            self._backward(f, c)
        elif kind == "O":
            self._steps_done += 1
            if self.optimizer_step is not None:
                self.optimizer_step(f)
            if f + 1 in self.plan.cuts:   # the step-(f + 1) model this rank validates with
                self._snap[f + 1] = ([p.detach().clone() for p in stage.submod.parameters()],
                                     self.snapshot_fns[0]() if self.snapshot_fns else None)
        if len(self._send_works) > 4 * self.ring:
            self._send_works = [w for w in self._send_works if not w.is_completed()]

    def _forward(self, f, c):
        stage = self._stage
        assert c not in stage.fwd_cache, f"chunk slot {c} still holds a microbatch (ring {self.ring})"
        for w in self._recv.pop(("F", f), []):
            w.wait()
        args, kwargs, target = self._data.pop(f) if f in self._data else ((), {}, None)
        if self.stash_weights:
            v = self._steps_done
            if v not in self._stash:
                for u in [u for u in self._stash if u not in self._version.values()]:
                    del self._stash[u]
                self._stash[v] = [p.detach().clone() for p in stage.submod.parameters()]
            self._version[f] = v
        out = self._timed("F", f, lambda: stage.forward_one_chunk(c, args if stage.is_first else (), kwargs,
                                                                  save_forward_output=False))
        if stage.is_last:
            self._losses[f] = self._loss_fn(out, target) if self._loss_fn is not None else out

    def _backward(self, f, c):
        stage = self._stage
        for w in self._recv.pop(("B", f), []):
            w.wait()
        loss = self._losses.pop(f) if stage.is_last else None
        swap = self.stash_weights and self._version[f] != self._steps_done
        if swap:
            params = list(stage.submod.parameters())
            with torch.no_grad():
                current = [p.detach().clone() for p in params]
                torch._foreach_copy_([p.data for p in params], self._stash[self._version[f]])
        try:
            self._timed("B", f, lambda: stage.backward_one_chunk(c, loss=loss, full_backward=True,
                                                                 last_backward=False))
        finally:
            if swap:
                with torch.no_grad():
                    torch._foreach_copy_([p.data for p in params], current)
        if self.stash_weights:
            v = self._version.pop(f)
            if v != self._steps_done and v not in self._version.values():
                del self._stash[v]

    # ---- pauses ----
    def _quiesce(self):
        for w in self._send_works:
            w.wait()
        self._send_works = []
        assert not self._recv, f"rank {self._stage.stage_index}: receives posted across a pause"

    @torch.no_grad()
    def _pause(self, S):
        """At the cut before validation step S: nothing in flight on the wire; the step-S model in."""
        self._quiesce()
        self._collect(S)
        params, extra = self._snap.pop(S)
        cur = None
        if self._steps_done != S:
            ps = list(self._stage.submod.parameters())
            cur = ([p.detach().clone() for p in ps], self.snapshot_fns[0]() if self.snapshot_fns else None)
            torch._foreach_copy_([p.data for p in ps], params)
            if self.snapshot_fns:
                self.snapshot_fns[1](extra)
        self._paused = (S, cur)
        self._adapt_due, self._pause_t, self._pause_S = True, time.perf_counter(), S
        for k in [k for k in self._snap if k <= S]:
            del self._snap[k]

    @torch.no_grad()
    def _resume(self):
        if self._paused is None:
            return
        _, cur = self._paused
        if cur is not None:
            torch._foreach_copy_([p.data for p in self._stage.submod.parameters()], cur[0])
            if self.snapshot_fns:
                self.snapshot_fns[1](cur[1])
        self._paused = None

    def _adapt_cuts(self, wait):
        """Gather every rank's wait between its pause and the validation, move the later cuts (ADAPT_TOL)."""
        P, S = self._stage.num_stages, self._pause_S
        waits = [None] * P
        dist.all_gather_object(waits, float(wait))
        w0 = min(waits)
        rel = [w - w0 for w in waits]
        if max(rel) <= ADAPT_TOL:
            return
        skew = [a + ADAPT_GAIN * b for a, b in zip(self.plan.skew, rel)]
        m = min(skew)
        skew = [round(a - m, 4) for a in skew]
        t = time.perf_counter()
        moved = self.plan.reskew(skew, S)
        self.ahead = self.plan.lookahead(self._stage.stage_index)
        self.log(f"cut {S}: waits at the barrier ms {[round(w * 1e3) for w in waits]} -> skew s {skew}: "
                 f"{len(moved)} later cuts re-placed in {time.perf_counter() - t:.1f}s")

    def _finish(self):
        self._quiesce()
        self._collect()
        stage = self._stage
        assert self.pc == len(self.prog), "the run ended with work left"
        assert not stage.fwd_cache and not self._losses and not self._data, "drained with microbatches in flight"
        self._stash.clear(); self._version.clear(); self._snap.clear()

    # ---- validation ----
    @torch.no_grad()
    def eval(self, *args, target=None, losses=None, return_outputs=False, **kwargs):
        """Forward only, on dedicated chunk slots: before training, at a pause (step-S model), or
        after the run. Schedule1F1B.eval's interface; losses (last stage) gets one per microbatch."""
        assert self.plan is not None, "prepare() first"
        stage = self._stage
        if self._adapt_due and dist.is_initialized():   # clock stopped: re-place the later cuts
            self._adapt_due = False
            self._adapt_cuts(time.perf_counter() - self._pause_t)
        args_mbs, kwargs_mbs, targets = _split(args, kwargs, target, self.n)
        if not self._stage_forward_initialized:
            has_backward = self._has_backward
            self._has_backward = False
            try:
                self._initialize_stage(args_mbs[0], kwargs_mbs[0], None)
            finally:
                self._has_backward = has_backward
        sends = []
        for m in range(self.n):
            slot = self.ring + m
            if not stage.is_first:
                for w in _post(stage.get_fwd_recv_ops(slot)):
                    w.wait()
            out = stage.forward_one_chunk(slot, args_mbs[m], kwargs_mbs[m], save_forward_output=False)
            if stage.is_last:
                if losses is not None and self._loss_fn is not None:
                    losses.append(self._loss_fn(out, targets[m]))
            else:
                sends += _post(stage.get_fwd_send_ops(slot))
            stage.fwd_cache.pop(slot, None)
        for w in sends:
            w.wait()

schedule = make_schedule(PP_SCHEDULE, stage, n_microbatches, loss_fn=lambda out, tgt: out,
                         stash_weights=ASYNC and bool(stage_mod.recompute), log=lambda s: print0(s, console=True),
                         comm_time=lambda bits: bits / LINK_BANDWIDTH + LINK_LATENCY)
# ===== END PP_SCHEDULE =====


@torch.no_grad()
def pp_val_loss_sum():
    """Summed val loss, on the last rank (zero elsewhere); the frozen block scales and broadcasts it."""
    val_loss = torch.zeros((), device=device)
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
    return val_loss

def pp_val_loss_mean():
    val_loss = pp_val_loss_sum() / val_tokens
    dist.broadcast(val_loss, src=world_size - 1)
    return val_loss

num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

class FirstBackwardGate:
    """SoapMuon.refresh_gate that opens once this rank's first backward of the pass has run on the GPU.
    The grad hook fires where autograd accumulates the grads, when the backward is only enqueued, so
    it records a CUDA event there and wait() also waits for that event (in the refresh thread)."""
    def __init__(self):
        self._opened = threading.Event()
        self._done = None

    def hook(self, _):   # post-accumulate-grad hook, on the stream that ran the backward
        if not self._opened.is_set():
            self._done = torch.cuda.Event()
            self._done.record()
            self._opened.set()

    def clear(self):
        self._done = None
        self._opened.clear()

    def set(self):   # nothing left to wait for (end of training)
        self._opened.set()

    def wait(self, timeout=None):
        if self._opened.wait(timeout) and self._done is not None:
            self._done.synchronize()

for trial in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # init, optimizers and the LR schedule live in the shared section above
    train_steps = TRAIN_STEPS
    seed = resolve_seed() + trial   # SEED, SEED+1, ... per trial
    print0(f"seed: {seed}", console=True)
    init_params(stage_mod, seed, rank)
    optimizer1, optimizer2 = build_optimizers([stage_mod])
    optimizers = [optimizer1, optimizer2]
    tail_ema = TailEMA([stage_mod])
    nesterov = EmaNesterov(stage_mod.parameters())
    # A deferred refresh (SOAP-Muon's defer_refresh) waits until this rank's first backward of the next
    # pass has finished on the GPU, since the pipeline fill up to there is the critical path, and the
    # pass runs on a high-priority stream so the refresh (default priority) only takes SMs the pass
    # leaves idle. 2-stage probe, s/step over Muon: inline +0.78 / +1.17 (L40S / A100), deferred with
    # this gate and priority +0.04 / +0.05 -- what is left is the part that needs this step's grads.
    # Async: the schedule calls optimizer_step inside train_step, which runs on pp_stream; the gate
    # then opens at the rank's next backward (async has no fill) and the refresh still lands before
    # the next optimizer step. At a validation pause no backward runs: the refresh waits at most
    # the gate's timeout, then overlaps the validation (it reads optimizer state only).
    pp_stream = None
    if getattr(optimizer2, "defer_refresh", False):
        gate = FirstBackwardGate()
        optimizer2.refresh_gate = gate
        for p in stage_mod.parameters():
            p.register_post_accumulate_grad_hook(gate.hook)
        pp_stream = torch.cuda.Stream(priority=-1)
    if ASYNC:
        # no global step boundary: Tail-EMA's apply and the Nesterov lookahead would hit the stages
        # at different points of the step; the val sweep is fine (the buffers pause with the weights).
        # ARCH_MTP's set_arch_hparams rewrites the mtp_w buffer in place every step while backwards of
        # earlier forwards that saved it are still pending: the same in-place hazard as a param edit
        assert TAIL_EMA_APPLY_STEP <= 0 and NESTEROV_BETA == 0 and not ARCH_MTP, \
            "async PP_SCHEDULE supports neither TAIL_EMA_APPLY_STEP, NESTEROV_BETA nor ARCH_MTP"
        # LOOP_CKPT checkpoints inside the compiled body: AOTAutograd saves the fp32 params it
        # recomputes from and checks their version, which the optimizer step between an async
        # forward and its backward bumps (smoke S4: "modified by an inplace operation"). PP_RECOMPUTE
        # checkpoints outside the compiled body and stashes the forward's weights: use it for memory
        assert not LOOP_CKPT, "async PP_SCHEDULE: save memory with PP_RECOMPUTE, not LOOP_CKPT"
        schedule.snapshot_fns = (tail_ema.snapshot, tail_ema.restore)

    def optimizer_step(k):
        """This rank's optimizer step k (the schedule calls it; see PP_SCHEDULE)."""
        if k == 0:
            for name, p in stage_mod.named_parameters():
                assert p.grad is not None, name
        # set optimization hyperparameters and take a step
        set_hparams(k, optimizer1, optimizer2, train_steps)
        for opt in optimizers:
            opt.step()
        nesterov.accumulate()
        stage_mod.zero_grad(set_to_none=True)
        tail_ema.update(k + 1)

    schedule.prepare(train_steps, optimizer_step, wan_on=WAN_MODE == "on", costs=PLAN_COSTS)   # async: plans the run
    if _wandb is not None:   # rank 0's groups only (embed + scalars); Muon lr is the same on every rank
        _wandb.config.update(dict(parallel="pp", seed=seed, train_steps=train_steps, mbs=mbs, n_microbatches=n_microbatches,
                                  pp_schedule=PP_SCHEDULE, pp_recompute=PP_RECOMPUTE, pp_chunk=PP_CHUNK,
                                  adamw_lrs=[g["lr"] for g in optimizer1.param_groups],
                                  muon_lr=optimizer2.param_groups[0]["lr"], comp_len=COMP_LEN, general_alpha=GENERAL_ALPHA, embed_rank=EMBED_RANK, resid_dim=RESID_DIM, ffn_hidden=FFN_HIDDEN, optim=OPTIM, opt_kw=OPT_KW, stop_step=STOP_STEP,
                                  stop_baseline=STOP_BASELINE, stop_margin=STOP_MARGIN,
                                  tail_ema_taus=TAIL_EMA_TAUS, tail_ema_start=TAIL_EMA_START_STEP,
                                  tail_ema_lambdas=TAIL_EMA_LAMBDAS, tail_ema_apply_step=TAIL_EMA_APPLY_STEP,
                                  tail_ema_sweep=(TAIL_EMA_SWEEP_MIN_STEP, TAIL_EMA_SWEEP_EVERY),
                                  lr_cooldown_frac=LR_COOLDOWN_FRAC, lr_cooldown_frac_adam=LR_COOLDOWN_FRAC_ADAM,
                                  lr_power=LR_POWER, lr_floor=LR_FLOOR, nesterov_beta=NESTEROV_BETA,
                                  nesterov_ema=NESTEROV_EMA, nesterov_window=(NESTEROV_START, NESTEROV_END)), allow_val_change=True)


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
        if tail_ema.maybe_apply(step):
            nesterov.resync()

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
            val_loss = tail_ema.scored(step, pp_val_loss_sum)   # one model: see TailEMA.scored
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
        if step == last_val_step and early_stop(step, val_loss):
            break

        # --------------- TRAINING SECTION -----------------
        nesterov.lookahead(step, train_steps)   # 1f1b only (async asserts it off)
        set_arch_hparams([stage_mod], step, train_steps)
        # the step's data, the pipeline and the optimizer step(s): see PP_SCHEDULE. On pp_stream (high
        # priority) when SOAP-Muon defers its refresh, the optimizer step included
        if pp_stream is not None:
            pp_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(pp_stream):   # None: the current stream
            schedule.train_step(step, train_loader)
        if pp_stream is not None:
            torch.cuda.current_stream().wait_stream(pp_stream)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)
    if pp_stream is not None:
        optimizer2.refresh_gate.set()   # no backward follows the last step: let its refresh run now

if _wandb is not None:
    _wandb.finish()
dist.destroy_process_group()
