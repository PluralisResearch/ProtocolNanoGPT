"""
train_gpt.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt)
(records/track_3_optimization/train_gpt_simple.py).
This version replaces data parallelism with real pipeline parallelism — one stage per rank
via torch.distributed.pipelining plus simulated slow links via receiver-side delays.
Stage boundaries use MAPL (learned Stiefel projectors + factorised anchors, arXiv 2606.05484) and the pipeline
runs a continuous (cross-step) 1F1B schedule. The last stage mixes a copy-sink pointer LM (CPLM) into its head and
validation reads out an EMA of the weights (late phase).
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
#   sender   (eq. 1):  Z  = (X - anchor_p[ids]) . A_p                 -> [rows, K] on the wire (+ exact token ids)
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
LOOPS = 2
NUM_LAYERS = NUM_STAGES * BLOCKS_PER_STAGE
K = 48
ANCHOR_RANK = 64 # r_a of the factorised anchors E_small [V, r_a] . P [r_a, d]
assert 0 < K <= MODEL_DIM and K % 8 == 0 and 1 <= ANCHOR_RANK <= MODEL_DIM and BLOCKS_PER_STAGE >= 1 and LOOPS >= 1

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

def mapl_param_count(ffn: int) -> int:
    """Exact parameter count of the model for FFN width `ffn` (verified against the real model below)."""
    d = MODEL_DIM
    block = 4 * (d * d + d) + (d * ffn + ffn) + (ffn * d + d) + 2 * d     # q,k,v,proj | fc,proj | 2 RMSNorm gains
    return (NUM_LAYERS * block                      # full-rank blocks
            + NUM_STAGES * VOCAB_SIZE * ANCHOR_RANK  # one E_small per stage (stage 0's is the input embedding)
            + (NUM_STAGES - 1) * d * K               # A_p, one per boundary (counts towards the cap)
            + VOCAB_SIZE * d + VOCAB_SIZE + d        # head (weight + bias) + final RMSNorm gain
            + cplm_param_count())                    # CPLM pointer (last stage)

def _largest_ffn() -> int:
    ffn = 16
    while mapl_param_count(ffn + 16) <= PARAM_CAP:
        ffn += 16
    return ffn

FFN_HIDDEN = _largest_ffn()   # largest multiple of 16 under the cap (== proxy_train.py --auto-ffn)
assert FFN_HIDDEN % 16 == 0 and mapl_param_count(FFN_HIDDEN) <= PARAM_CAP < mapl_param_count(FFN_HIDDEN + 16)

ANCHOR_P_SEED = 9100    # frozen anchor projector P_s of stage s: seed 9100 + s
A_INIT_SEED = 9200      # A_p of boundary p: common initial orthonormal basis, seed 1337; independently trained

def anchor_projector(dim: int, rank: int, idx: int) -> Tensor:
    """Frozen P_s in R^{r_a x d} with orthonormal rows (seed-derived, fp32, CPU)."""
    gen = torch.Generator().manual_seed(ANCHOR_P_SEED + idx)
    return torch.linalg.qr(torch.randn(dim, rank, generator=gen))[0].T.contiguous()

def random_stiefel(dim: int, rank: int, boundary: int) -> Tensor:
    """Random orthonormal A_p in R^{d x r} (fp32, CPU)."""
    gen = torch.Generator().manual_seed(1337)  # shared initial basis, independently trained per boundary
    return torch.linalg.qr(torch.randn(dim, rank, generator=gen))[0].contiguous()

class FactorAnchor(nn.Module):
    """anchor[ids] = E_small[ids] . P. E_small: trainable [V, r_a] (bf16, like c4's embedding); P: frozen buffer.
    Output dtype = E_small's (bf16): the residual stream dtype."""
    def __init__(self, vocab: int, rank: int, dim: int, idx: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, rank, dtype=torch.bfloat16))
        self.register_buffer("P", anchor_projector(dim, rank, idx), persistent=False)

    def forward(self, tokens):
        return F.embedding(tokens, self.weight) @ self.P.type_as(self.weight)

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
# wire for the anchors) and `targets` are the stage's own targets -> zero extra wire bytes. Validation uses the same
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

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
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

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.anchors = nn.ModuleList([FactorAnchor(vocab_size, ANCHOR_RANK, model_dim, s) for s in range(NUM_STAGES)])
        self.A = nn.ParameterList([nn.Parameter(torch.empty(model_dim, K)) for _ in range(NUM_STAGES - 1)])
        self.blocks = nn.ModuleList([Block(model_dim, FFN_HIDDEN) for _ in range(num_layers)])  # all full-rank
        self.proj = Linear(model_dim, vocab_size)  # stock full V x d head
        self.norm2 = RMSNorm(model_dim)
        if CPLM:   # registered last: counted by the frozen cap check; owned by the last stage
            self.cplm = CopyPointer(model_dim, CPLM_DIM)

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
WIRE_BITS = 6 # forward bits per coordinate: 4 | 6 | 8 (round-to-nearest) | 16 (bf16 verbatim)
BACKWARD_BITS = 4 # backward bits per coordinate: 4 | 6 | 8 (stochastic rounding) | 16
assert WIRE_BITS in (3, 4, 5, 6, 8, 16) and BACKWARD_BITS in (3, 4, 5, 6, 8, 16)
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

@torch.compile
def quantize_coords(values: Tensor, backward: bool):
    values = values.float()
    bits = BACKWARD_BITS if backward else WIRE_BITS
    qmax = (1 << (bits - 1)) - 1
    scales = (values.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-30)
    scales = scales.to(SCALE_DTYPE).float()
    scaled = (values / scales).clamp(-qmax, qmax)
    rounded = torch.floor(scaled + torch.rand_like(scaled)) if backward else scaled.round()
    codes = (rounded + qmax).to(torch.uint8).flatten()
    return _pack_codes(codes, bits), scales.to(SCALE_DTYPE).flatten()

@torch.compile
def dequantize_coords(codes: Tensor, scales: Tensor, backward: bool):
    bits = BACKWARD_BITS if backward else WIRE_BITS
    codes = _unpack_codes(codes, bits)
    qmax = (1 << (bits - 1)) - 1
    return (codes.float().reshape(-1, K) - qmax) * scales[:, None]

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
#   rows * 2K bf16 coordinates      | (bits == 16, no scales)
#   rows * ec_row_bytes(leg)        | CODEC == 'entropy' (step + dense codes + escape slots, row-major, see above)
#   rows * 2  uint16 token ids (forward only; backward reconstructs exact zeros)
#   2*d*K     optional blob: bf16 A_p (forward) / bf16 dL/dA_p (backward); only counted in `used` when attached
# Scales are rounded to their transmitted bf16 value BEFORE quantizing coordinates.
# Token IDs are detached integers, so their backward gradient is identically zero.
# Forward IDs and both projector blobs remain explicit, metered payloads.
SCALE_DTYPE = torch.bfloat16
SCALE_BYTES = 2
HDR_BYTES = 4
BLOB_BYTES = MODEL_DIM * K * 2

def _coord_row_bytes(bits: int) -> int:
    return 2 * K if bits >= 16 else SCALE_BYTES + K * bits // 8

def coord_row_bytes(backward: bool) -> int:
    """Coordinate bytes per row of one leg; constant per row (and so per message) for both codecs."""
    if CODEC == 'entropy':
        return ec_row_bytes(backward)
    return _coord_row_bytes(BACKWARD_BITS if backward else WIRE_BITS)

def wire_capacity(rows: int) -> int:
    """Fixed container size in bytes: header + rows x (the larger leg + 2 B id) + one blob."""
    if CODEC == 'entropy':   # the larger leg: forward (coordinates + 2 B id) or backward (coordinates)
        return HDR_BYTES + rows * max(ec_row_bytes(False) + 2, ec_row_bytes(True)) + BLOB_BYTES
    return HDR_BYTES + rows * (max(_coord_row_bytes(WIRE_BITS), _coord_row_bytes(BACKWARD_BITS)) + 2) + BLOB_BYTES

def wire_bytes_per_token(rows: int, tokens_per_step: int) -> float:
    """What the frozen meter reports as bytes_per_token (WAN mode): per boundary and token, both legs. Every
    message bills its used bytes + the 8 B float64 count; per step and boundary one A_p and one dL/dA_p blob:
    coord_row_bytes(fwd) + 2 (id) + coord_row_bytes(bwd) + 2 * (HDR_BYTES + 8) / rows + 2 * BLOB_BYTES / tokens."""
    return (coord_row_bytes(False) + 2 + coord_row_bytes(True) + 2 * (HDR_BYTES + 8) / rows
            + 2 * BLOB_BYTES / tokens_per_step)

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
    def install(self, hdr: int, blob):
        ver, has = hdr >> 1, hdr & 1
        assert 0 <= ver < (1 << 30), f"corrupt wire header {hdr}"
        if has:
            assert ver >= self.rx_ver, f"A version went backwards: {ver} < installed {self.rx_ver}"
            self.rx_A = blob.view(torch.bfloat16).view(MODEL_DIM, K).clone()   # clone: recv buffers are reused
            self.rx_ver = ver
        else:
            assert self.rx_A is not None and ver == self.rx_ver, (
                f"sender encoded with A version {ver}, receiver holds {self.rx_ver} and no blob arrived")

    # backward leg, sender: header (+ blob) of an arriving gradient message
    def recv_grad_blob(self, hdr: int, blob):
        if hdr == 0:
            return
        assert hdr == self.step + 1, f"dL/dA blob of step {hdr - 1} arrived during step {self.step}"
        assert self.grad_in is None, "two dL/dA blobs within one step"
        self.grad_in = blob.view(torch.bfloat16).view(MODEL_DIM, K).float()    # .float(): a copy

    def take_grad_in(self) -> Tensor:
        g, self.grad_in = self.grad_in, None
        assert g is not None, "the receiver's dL/dA blob did not arrive before the optimizer step"
        return g

    # receiver: decode-path gradient (called from _MaplDecode.backward, i.e. strictly before the same
    # microbatch's backward message is packed)
    def add_gacc(self, gA: Tensor):
        if self.rx_gacc is None:
            self.rx_gacc = torch.zeros(MODEL_DIM, K, dtype=torch.float32, device=gA.device)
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
        codes, scales = quantize_coords(coords, backward)
        lean = dequantize_coords(codes, scales, backward)
        hist = torch.bincount(_unpack_codes(codes, bits).long(), minlength=1 << bits).double()
    else:   # bf16 verbatim
        lean, hist = coords.float(), torch.ones(1, dtype=torch.float64, device=coords.device)
    ec = ec_encode(coords, backward)
    ent = ec_decode(ec, rows, backward)
    esc = (_ec_unpack_bits(ec.view(rows, -1)[:, 2:2 + K * m // 8], m) == (1 << m) - 1).sum()
    new = torch.stack([x.square().sum().double(), (lean - x).square().sum().double(),
                       (ent - x).square().sum().double(), esc.double(), torch.tensor(float(rows), device=x.device,
                       dtype=torch.float64)])
    leg = "bwd" if backward else "fwd"
    if leg in _codec_stats:
        _codec_stats[leg][0].add_(new)
        _codec_stats[leg][1].add_(hist)
    else:
        _codec_stats[leg] = [new, hist]

def codec_stats_report(step: int):
    for leg, (acc, hist) in sorted(_codec_stats.items()):
        x2, el, ee, esc, rows = acc.tolist()
        p = hist[hist > 0] / hist.sum()
        H = float(-(p * p.log2()).sum())
        m, n_esc = _ec_cfg(leg == "bwd")
        bits = BACKWARD_BITS if leg == "bwd" else WIRE_BITS
        print(f"[codec-stats rank {rank} step {step}] {leg} {int(rows)} rows: NMSE lean {bits}b "
              f"({coord_row_bytes_lean(leg == 'bwd')} B/row) {el / x2:.3e} | entropy m{m}+{n_esc}e "
              f"({ec_row_bytes(leg == 'bwd')} B/row) {ee / x2:.3e} | ratio {ee / max(el, 1e-300):.2f} | "
              f"lean-code entropy {H:.2f} b/coord | escapes used {esc / rows:.2f}/{n_esc} per row", flush=True)
    _codec_stats.clear()

def coord_row_bytes_lean(backward: bool) -> int:
    return _coord_row_bytes(BACKWARD_BITS if backward else WIRE_BITS)

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    t = t.detach().reshape(-1, K + 1)
    rows = t.shape[0]
    bits = BACKWARD_BITS if backward else WIRE_BITS
    payload = torch.zeros(wire_capacity(rows), device=t.device, dtype=torch.uint8)

    def put(off: int, b: Tensor) -> int:
        payload[off:off + b.numel()].copy_(b)
        return off + b.numel()

    off = HDR_BYTES
    coords = t[:, :K].contiguous()
    if CODEC_STATS:
        codec_stats_add(coords, backward)
    if CODEC == 'entropy':
        off = put(off, ec_encode(coords, backward))
    elif bits >= 16:
        off = put(off, coords.view(torch.uint8).flatten())
    else:
        codes, scales = quantize_coords(coords, backward)
        off = put(off, scales.contiguous().view(torch.uint8))
        off = put(off, codes)
    # The ID field is opaque bf16 bits in forward, and an exact zero gradient in backward.
    if not backward:
        off = put(off, t[:, K].contiguous().view(torch.uint8))
    if backward:
        mapl.n_bwd += 1
        blob = None
        if mapl.n_bwd == n_microbatches:     # this rank's last backward message of the step carries dL/dA
            mapl.n_bwd = 0
            hdr, blob = mapl.step + 1, mapl.pop_gacc()
        else:
            hdr = 0
    else:
        assert mapl.tx_A is not None and mapl.tx_ver >= mapl.tx_shipped, "pack without a preceding mapl_encode"
        send = mapl.tx_ver != mapl.tx_shipped          # first message of a new version (or re-ship after validation)
        hdr, blob = (mapl.tx_ver << 1) | int(send), (mapl.tx_A if send else None)
        if send:
            mapl.tx_shipped = mapl.tx_ver
    if blob is not None:
        off = put(off, blob.contiguous().view(torch.uint8).flatten())
    payload[:HDR_BYTES].copy_(torch.full((1,), hdr, dtype=torch.int32, device=t.device).view(torch.uint8))
    assert off <= payload.numel()
    # the container holds the larger leg + one blob; pack reports the honest used bytes
    return payload.view(torch.bfloat16), off

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    shape, dtype = meta
    rows = shape[0] * shape[1]
    raw = payload.contiguous().view(torch.uint8).flatten()
    bits = BACKWARD_BITS if backward else WIRE_BITS
    hdr = int(raw[:HDR_BYTES].view(torch.int32).item())
    off = HDR_BYTES
    if CODEC == 'entropy':
        n = rows * ec_row_bytes(backward)
        coords = ec_decode(raw[off:off + n], rows, backward).to(dtype)
        off += n
    elif bits >= 16:
        coords = raw[off:off + rows * 2 * K].view(dtype).view(rows, K)
        off += rows * 2 * K
    else:
        scales = raw[off:off + rows * SCALE_BYTES].view(SCALE_DTYPE).float()
        off += rows * SCALE_BYTES
        code_end = off + rows * K * bits // 8
        coords = dequantize_coords(raw[off:code_end], scales, backward).to(dtype)
        off = code_end
    if backward:
        ids = torch.zeros(rows, 1, dtype=dtype, device=raw.device)
    else:
        ids = raw[off:off + rows * 2].view(dtype).view(-1, 1)
        off += rows * 2
    if backward:
        mapl.recv_grad_blob(hdr, raw[off:off + BLOB_BYTES] if hdr else None)
    else:
        mapl.install(hdr, raw[off:off + BLOB_BYTES] if hdr & 1 else None)
    return torch.cat((coords, ids), dim=-1).reshape(shape)

# ---- in-graph boundary maps (eager: custom autograd / byte-level ops stay out of torch.compile) ----

class _MaplDecode(torch.autograd.Function):
    """eq. (2): X^ = Z A^T + anchor, with A the receiver's bf16 copy of the version this microbatch was encoded
    with. Written as a Function so that dL/dA = (dX^)^T Z is accumulated into the rank's fp32 accumulator inside
    the backward: by data dependence it is complete (for this microbatch) before dL/dZ leaves this stage, i.e.
    before the microbatch's backward message is packed. Same ops/dtypes as autograd's `z @ A.T + anchor`."""
    @staticmethod
    def forward(ctx, z: Tensor, anchor: Tensor, A: Tensor):
        ctx.save_for_backward(z, A)
        return z @ A.T + anchor.type_as(z)

    @staticmethod
    def backward(ctx, g: Tensor):
        z, A = ctx.saved_tensors
        mapl.add_gacc((z.reshape(-1, K).T @ g.reshape(-1, MODEL_DIM)).T)
        return g @ A, g, None

@torch.compiler.disable
def mapl_split(x: Tensor):
    """[mbs, 1024, K + 1] off the wire -> (coordinates, token ids)."""
    # clamp: a stage may run once on an uninitialized recv buffer
    tokens = x[..., K].detach().contiguous().view(torch.uint16).int().clamp_(max=VOCAB_SIZE - 1)
    # contiguous: a strided GEMM input picks a different cuBLAS path (different bf16 bits)
    return x[..., :K].contiguous(), tokens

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
    mapl.tx_A, mapl.tx_ver = A.type_as(h).detach(), mapl.step
    coords = mapl_project(h, anchor, A).to(torch.bfloat16)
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
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        self.anchor = gpt.anchors[stage_index]   # every stage owns one anchor; stage 0's is its input embedding
        if not self.is_last:
            self.A = gpt.A[stage_index]          # the sender owns the Stiefel projector of its outgoing boundary
        self.blocks = nn.ModuleList(gpt.blocks[stage_index * BLOCKS_PER_STAGE:(stage_index + 1) * BLOCKS_PER_STAGE])
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
            if CPLM:   # registered LAST: its init draws come after every other parameter's (the rest init as before)
                self.cplm = gpt.cplm
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, K + 1), torch.bfloat16)

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            anchor = self.anchor(tokens)
            x = anchor                   # the anchor is the input embedding
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            coords, tokens = mapl_split(x)
            anchor = self.anchor(tokens)
            x = mapl_decode(coords, anchor)  # Z A_{p-1}^T + anchor_p[ids]

        for _ in range(LOOPS):
            for blk in self.blocks:
                x = blk(x)
        if self.is_last:                 # returns the per-microbatch loss scalar
            return self.head_loss(x, tokens, targets)
        x = mapl_encode(x, anchor, self.A, tokens)   # (X - anchor_p[ids]) A_p, token ids in the last slot
        # ===== FROZEN: the wire send — do not edit this line =====
        return wire_pack(x)
        # ===== END FROZEN =====

    def head_loss(self, x: Tensor, tokens: Tensor, targets: Tensor) -> Tensor:
        """last stage: summed NLL of the microbatch -- the CPLM mixture, or the stock softcapped cross-entropy"""
        xn = self.norm2(x)
        logits = self.proj(xn).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        if CPLM:
            log_pc, log_as = self.cplm(xn, tokens, targets)
            return cplm_nll(logits.view(targets.numel(), -1), targets.reshape(-1),
                            log_pc.reshape(-1), log_as.reshape(-1)).sum()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")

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
# computes with WORKING COPIES, two sets used alternately: after an update the idle set (its last
# readers all finished their backward) is refreshed from the masters and bound into the modules.
# Gradients of every microbatch land on its working copy and are folded into the master's .grad
# right after its backward.

CONTINUOUS = bool(int(os.environ.get("CONTINUOUS", "1")))             # False: stock Schedule1F1B
DRAIN_EVERY_STEP = bool(int(os.environ.get("DRAIN_EVERY_STEP", "0"))) # debug: continuous code path, but drain each step
EARLY_BWD_SEND = True # fire the boundary backward send before the optimizer step
CONT_DEBUG = bool(int(os.environ.get("CONT_DEBUG", "0")))
MAPL_CHECK_DIR = os.environ.get("MAPL_CHECK_DIR")   # debug only (unset in real runs): per-rank A_p / version dumps + logs
MAPL_CHECK_EVERY = int(os.environ.get("MAPL_CHECK_EVERY", "10"))

class WeightBuffers:
    def __init__(self, stage_mod):
        self.slots = [(m, k) for m in stage_mod.modules() for k, p in m._parameters.items() if p is not None]
        self.master = [m._parameters[k] for m, k in self.slots]
        self.sets = [[nn.Parameter(p.detach().clone(), requires_grad=p.requires_grad) for p in self.master]
                     for _ in range(2)]
        self.active = 0
        self.version = 0          # number of optimizer updates reflected in the active working set
        self.inflight = [0, 0]    # microbatches forwarded with a set whose backward is still pending
        self._bind(0)

    def _bind(self, i):
        for (m, k), q in zip(self.slots, self.sets[i]):
            m._parameters[k] = q
        self.active = i

    @torch.no_grad()
    def refresh(self):
        """after the masters were updated: copy them into the idle working set and activate it"""
        j = 1 - self.active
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
    weights = None   # WeightBuffers or None
    debug = False    # CONT_DEBUG: staleness statistics + weight-set sanity checks
    stale = total = 0

    def segment(self, n_steps, get_batch):
        """Yields after this rank's last backward of each step (the caller then runs the optimizer
        step); after the final yield, resuming completes the drain (last send) and ends.
        get_batch(i) -> (inputs, targets) of the i-th step of the segment, called in order."""
        stage, n, S = self._stage, self._n_microbatches, self._num_stages
        M = n_steps * n
        W = min(M, S - stage.stage_index)
        stage.has_backward = self._has_backward
        stage.clear_runtime_states()
        cache, losses, set_log = {}, {}, {}
        v0 = self.weights.version if self.weights is not None else 0

        def mb(m):
            k, j = divmod(m, n)
            if k not in cache:
                inputs, targets = get_batch(k)
                if stage.is_first:
                    a, kw, t = (inputs,), {}, None
                elif stage.is_last:
                    a, kw, t = (), {"targets": targets}, targets
                else:
                    a, kw, t = (), {}, None
                cache[k] = self._get_microbatch_inputs(a, kw, t, None, None, None)
            a, kw, t = cache[k]
            return a[j], kw[j], (t[j] if t is not None else None)

        a0, kw0, t0 = mb(0)
        self._initialize_stage(a0, kw0, t0)

        # chunk ids m % n: a slot is reused n microbatches later, and by then its backward is long
        # done (at most S <= n microbatches are in flight per stage), see the assert in fwd().
        def fwd(m):
            a, kw, t = mb(m)
            c = m % n
            assert c not in stage.fwd_cache, f"chunk slot {c} still in flight at microbatch {m}"
            out = stage.forward_one_chunk(c, a, kw, save_forward_output=False)
            if stage.is_last:
                losses[m] = self._compute_loss(out, t)
            if self.weights is not None:
                set_log[m] = self.weights.active
                self.weights.inflight[set_log[m]] += 1
            if self.debug:   # staleness: weights older than the version step m//n is supposed to see
                self.total += 1
                self.stale += self.weights.version < v0 + m // n
            for k in [k for k in cache if k < m // n]:
                del cache[k]

        def bwd(m):
            stage.backward_one_chunk(m % n, loss=losses.pop(m) if stage.is_last else None, last_backward=False)
            if self.weights is not None:
                used = set_log.pop(m)
                self.weights.inflight[used] -= 1
                if self.debug:   # the backward must have hit the working set its own forward used
                    for i, qs in enumerate(self.weights.sets):
                        assert any(q.grad is not None for q in qs) == (i == used), f"microbatch {m}: grads on the wrong weight set"
                self.weights.flush_grads()

        send_work, fwd_sends, bwd_sends = [], [], []
        fwd_i = bwd_i = 0
        # ---- warmup (as torch)
        for _ in range(W):
            _wait_batch_p2p(_batch_p2p(stage.get_fwd_recv_ops(fwd_i % n), desc="fwd_recv"))
            fwd(fwd_i)
            _wait_batch_p2p(send_work)
            fwd_sends = stage.get_fwd_send_ops(fwd_i % n)
            if fwd_i != W - 1:
                send_work = _batch_p2p(fwd_sends, desc="fwd_send")
            fwd_i += 1
        # ---- 1B1F steady state, continuing across step boundaries
        last_sent = False
        while True:
            bwd_recvs = stage.get_bwd_recv_ops(bwd_i % n)
            _wait_batch_p2p(_batch_p2p(fwd_sends + bwd_recvs, desc="fwd_send_bwd_recv"))
            bwd(bwd_i)
            bwd_sends = stage.get_bwd_send_ops(bwd_i % n)
            bwd_i += 1
            early = []
            if bwd_i % n == 0:
                if bwd_i == M:            # segment's last backward: send first, the update is off the critical path
                    send_work = _batch_p2p(bwd_sends, desc="bwd_send")
                    last_sent = True
                elif EARLY_BWD_SEND:
                    early = _batch_p2p(bwd_sends, desc="bwd_send")
                    bwd_sends = []
                yield
            if fwd_i == M:
                break
            fwd_recvs = stage.get_fwd_recv_ops(fwd_i % n)
            _wait_batch_p2p(_batch_p2p(bwd_sends + fwd_recvs, desc="bwd_send_fwd_recv"))
            if early:
                _wait_batch_p2p(early)
            fwd(fwd_i)
            fwd_sends = stage.get_fwd_send_ops(fwd_i % n)
            fwd_i += 1
        if not last_sent:
            send_work = _batch_p2p(bwd_sends, desc="bwd_send")
        # ---- cooldown
        while bwd_i < M:
            _wait_batch_p2p(_batch_p2p(stage.get_bwd_recv_ops(bwd_i % n), desc="bwd_recv"))
            bwd(bwd_i)
            _wait_batch_p2p(send_work)
            send_work = _batch_p2p(stage.get_bwd_send_ops(bwd_i % n), desc="bwd_send")
            bwd_i += 1
            if bwd_i % n == 0:
                yield
        _wait_batch_p2p(send_work)


########################################
#     Horizon + EMA weight readout     #
########################################
TRAIN_STEPS = 5200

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
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95, normuon_beta2=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        self.beta2 = normuon_beta2

    @torch.no_grad()
    def step(self):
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
SPEL_LR_MULT = 0.1 # alpha = SPEL_LR_MULT x Muon lr, same schedule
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
MBS = 64  # fixed for reproducible loss and WAN runs   # sequences per microbatch: THE knob; n_microbatches follows (8 stages need n >= 8)
mbs = MBS
n_microbatches = batch_size // 1024 // mbs
assert n_microbatches * mbs * 1024 == batch_size and n_microbatches >= 8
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
assert len(model.blocks) == BLOCKS_PER_STAGE * world_size, "BLOCKS_PER_STAGE layers per rank"
assert world_size == NUM_STAGES and PARAM_CAP == BASELINE_PARAMS
assert num_params == mapl_param_count(FFN_HIDDEN), (num_params, mapl_param_count(FFN_HIDDEN))
print0(f"MAPL boundary: K={K} anchor_rank={ANCHOR_RANK} blocks/stage={BLOCKS_PER_STAGE} loops={LOOPS} ffn={FFN_HIDDEN}"
       f" wire fwd {WIRE_BITS}b / bwd {BACKWARD_BITS}b; A_p blob {BLOB_BYTES} B per direction per step", console=True)
print0(f"CPLM: {CPLM} dim={CPLM_DIM} params={cplm_param_count():,} copy_id={CPLM_COPY_ID} eot_id={CPLM_EOT_ID}"
       f" lr={CPLM_LR} | EMA readout: {EMA} beta={EMA_BETA:.6f} start_frac={EMA_START_FRAC} blend={EMA_BLEND}"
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
schedule = (ContinuousSchedule1F1B if CONTINUOUS else Schedule1F1B)(
    stage, n_microbatches=n_microbatches, loss_fn=lambda out, tgt: out, scale_grads=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = TRAIN_STEPS

    mapl.reset()   # fresh A_p versions / accumulators for this trial

    # initialize model parameters
    for name, p in stage_mod.named_parameters():
        w = p.data
        if name == "A":
            w.copy_(random_stiefel(MODEL_DIM, K, rank))   # common initial subspace; each boundary owns and trains its own A_p
        elif name == "anchor.weight":
            w.normal_()  # E_small ~ N(0,1) like c4's embedding
        elif name == "cplm.qk":       # PR #379: uniform(+-sqrt(3) d^-1/2), i.e. std d^-1/2
            bound = 3 ** 0.5 * MODEL_DIM ** -0.5
            w.uniform_(-bound, bound)
        elif name == "cplm.k_sink":   # PR #379: randn * cdim^-1/2
            w.normal_(std=CPLM_DIM ** -0.5)
        elif name == "cplm.q_gain":
            w.fill_(1.0)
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
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([p for blk in stage_mod.blocks for p in blk.parameters() if p.ndim >= 2],
                      lr=0.02, weight_decay=0.05)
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
    # EMA readout: captures the MASTER params (all but A_p) before WeightBuffers binds the working copies
    ema = WeightEMA(stage_mod, EMA_BETA, EMA_BLEND) if EMA else None
    ema_start = int(EMA_START_FRAC * train_steps)
    if CONTINUOUS:   # from here on the stage computes with working copies of the (master) parameters
        wbuf = schedule.weights = WeightBuffers(stage_mod)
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
        for group in optimizer2.param_groups:  # Muon momentum warmup
            group["mu"] = 0.85 + 0.12 * min(step / 500, 1.0)

    # mirror of the validation cadence in the frozen loop below: a continuous segment must end
    # (pipeline fully drained) right before every validation step
    def is_val_step(s):
        return s == train_steps or s % (10 if WAN_MODE == "on" else (125 if s / train_steps < 0.9 else 25)) == 0

    def segment_end(step):
        if DRAIN_EVERY_STEP:
            return step + 1
        s = step + 1
        while not is_val_step(s):
            s += 1
        return s

    def mapl_add_receiver_grad():
        """add the receiver's decode-path dL/dA (it arrived with its last backward message of this step, i.e.
        before this rank's own last backward) to this rank's encode-path gradient of the master A_p"""
        if a_master is None:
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
                    total += sum(l.float() for l in losses)
                else:
                    schedule.eval()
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
                assert seg_gen is None and (not CONTINUOUS or wbuf.inflight == [0, 0]), "EMA swap needs a drained pipe"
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
            next(seg_gen)         # runs this rank's ops up to and including its last backward of this step
            if step == 0:
                for name, p in zip((n_ for m_, n_ in wbuf.slots), wbuf.master):
                    assert p.grad is not None, name
            # set optimization hyperparameters and take a step (masters), then refresh the working weights;
            # forwards already issued for the next step keep the old working set
            mapl_add_receiver_grad()
            set_hparams(step)
            for opt in optimizers:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if ema is not None and step >= ema_start:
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
