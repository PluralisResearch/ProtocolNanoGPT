"""
Protocol NanoGPT candidate (built by candidates/build_combined.py from train_gpt_ssn.py).

ReparamSSN wire with two transformer layers per pipeline stage, stream attention with an attention sink:

- Model: the ReparamSSN embedding (fixed seed-derived table F plus a trainable K-dimensional part), eight pipeline
  stages of two transformer layers each, the stock LM head. Inside stages 0-6 every write to the residual stream is
  full rank except the second MLP's output, which lies in the K-dimensional subspace U; at a boundary the sender
  transmits the K coordinates (x - F[token]) U and the receiver rebuilds x = coordinates U^T + F[token]. Stage 7 is
  full rank. The MLP width is the largest that keeps the model within the parameter cap.
- Attention: causal FlexAttention along the token stream: the rows of a microbatch are consecutive pieces of the
  data stream, so each group of ATTENTION_ROWS rows is one sequence in which a query sees the previous 1,023 tokens
  of its own document (a document starts at each end-of-text token). Rotary angles in float64 at stream positions.
  Every head has a learned attention-sink logit b_h: the output is y * sigmoid(lse - b_h). Optional (KEY_OFFSET,
  QKV_CONV, CANON, XSA, ATTN_GATE): a key offset, causal q/k/v convs and Canon convs along each stream, XSA and an
  attention gate; ATTENTION_WINDOW is the look-back.
- Every stage reads the token ids from its own copy of the batch; they do not cross the wire.
- Wire codec: see the Pipeline wire section. Validation may bypass the codec (bf16 on the wire).
- Schedule: see PipelineRunner.
- Optional (TAIL_EMA): the scored validations from the tail-EMA's start on evaluate the tail-EMA readout
  (1 - lambda) theta + lambda EMA(theta) of every stage (see TailAverage); the training is unchanged.
- Optional (VAL_CONTEXT = "carry"): validation, and only validation, sees the validation set as one
  attention stream in row order: each stage carries from one validation microbatch to the next what its first
  positions need (see val_stream); the training is unchanged.
- Optional (MUON_VARIANT = "normuon"): NorMuon, see normuon_rebalance.
- Optional (EMA_NESTEROV): EMA-Nesterov's lookahead (modded-nanogpt track 3 result #39) on every stage's own
  weights, see EmaNesterov.
- Optional (ACTION_ORDER = "fifo<n>"): each rank runs its passes in the dynamic FIFO order with n
  more microbatches in flight (fifo_programs) instead of 1F1B's; the same values.
- Optional (DEFER_TAPS): with DX_FIRST the stream convs' tap gradients are computed after the
  send as well (tapped_conv, flush_deferred_dw); the same values.
- Optional (CANON_MASK = "val"): validation drops from the softmax the tokens the GPT-2 tokenizer
  never emits after each position's input token (see CANON_CODE); training unchanged.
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
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint
import copy
import hashlib
import json
import math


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
NUM_LAYERS = 8           # pipeline stages (one per rank); each holds LAYERS_PER_STAGE transformer layers
LAYERS_PER_STAGE = 2
MODEL_DIM = 1024
SSN_K = 96             # subspace rank: coordinates per token on the wire
assert 0 < SSN_K < MODEL_DIM and SSN_K % 8 == 0
END_OF_TEXT = 50256      # a document starts at each end-of-text token
ATTENTION_WINDOW = 2048  # a query sees itself and the previous WINDOW - 1 tokens of its stream and document
ATTENTION_ROWS = 16       # consecutive rows of a microbatch that form one attention stream

# build settings (candidates/build_combined.py)
SCHEDULE = "overlapped"           # "overlapped", "sync" (torch's Schedule1F1B) or "sync-runner"
FRESH_WEIGHTS = True   # overlapped: a forward pass that starts after the update uses the updated weights
EVAL_MODE = "clean"         # scored validation through the codecs ("codec") or bypassing them ("clean", "both")
INIT = "reference"   # "reference": the reference implementation's initial weights; "stage": the baseline's draws
CPU_INIT_SEED = 0   # INIT "reference": None draws on the device generator, a seed draws on the CPU
RECOMPUTE_STAGES = {0}   # stages that recompute their layers in the backward pass (activation memory)
CODEC = "ecsq"                 # wire codec: "bf16", "uniform" (fixed rate) or "ecsq" (stateful, entropy coded)
COOLDOWN_FRAC = 0.6             # fraction of the steps over which the learning rate decays linearly to 0
DX_FIRST = True   # send the gradient before computing the weight gradients (output-gradient taps), see GPTStage
# DX_FIRST: also compute the stream convs' tap gradients (q/k/v conv, Canon) after the send (tapped_conv);
# the same values
DEFER_TAPS = True
ACTION_SYNC = torch.version.hip is not None   # wait for the GPU after every pipeline action (a ROCm workaround; not needed on CUDA)
# "val" scores every validation readout with the softmax restricted, at each position, to the tokens
# the GPT-2 tokenizer can emit after its input token (see CANON_CODE); the plain softmax's loss is printed beside it
# (unmasked_loss); training unchanged. "" off
CANON_MASK = "val"
# overlapped: the order of each rank's passes. "1f1b": Schedule1F1B's (num_stages - rank in flight); "fifo<n>":
# the dynamic FIFO order with n more microbatches in flight (fifo_programs; same values)
ACTION_ORDER = "fifo2"
# zero-byte model options, along each attention stream of ATTENTION_ROWS rows (the reference implementation's
# forward microbatch of 16 rows): KEY_OFFSET, the non-rotating dims of each key head take the
# previous stream position's values; QKV_CONV, a causal depthwise conv of width 3 on q, k and v
KEY_OFFSET = True
QKV_CONV = True
# Canon layers: causal depthwise convs of width 3 along each attention stream on the attention
# input (A), the MLP input (C) and the MLP hidden layer (D), identity at init; "" off
CANON = "ACD"
# XSA (per head, a tanh(alpha)-scaled removal of the output along the head's own value) and
# ATTN_GATE (y *= 2 sigmoid(gate_proj x) per head, gate_proj zero at init)
XSA = False
ATTN_GATE = False
# the tail-EMA readout (modded-nanogpt track 3 result #45; see TailAverage): None, or the step after whose
# update the EMA starts, its time constant in steps and the readout weight lambda
TAIL_EMA = dict(start=2407, tau=151.0, lam=0.6)
# "carry" makes validation, and only validation, see the validation set as one attention stream in
# row order instead of streams of ATTENTION_ROWS rows: every stage carries, from one validation microbatch to the next,
# what the next one's first positions need (per layer the last ATTENTION_WINDOW keys and values with their token ids,
# the previous key of the key offset, the last two inputs of every width-3 conv), so that every validation target is
# predicted once, causally, from the look-back one continuous stream gives it (document masking unchanged); "" off
VAL_CONTEXT = "carry"
# NorMuon: "normuon"
# divides each Muon update (after Newton-Schulz and its aspect-ratio factor) by the root of an EMA of its mean square
# along the long side and rescales it to the plain update's Frobenius norm (normuon_rebalance); "muon" the plain Muon
MUON_VARIANT = "normuon"
NORMUON_BETA2 = 0.95
# EMA-Nesterov's lookahead (modded-nanogpt track 3 result #39): strength beta, applied over window (fractions of the
# steps), ema the EMA weight of the per-step change; see EmaNesterov
EMA_NESTEROV = dict(beta=0.6, ema=0.99, window=(0.1, 0.9))

def normuon_rebalance(update: Tensor, state: dict) -> Tensor:
    """MUON_VARIANT == "normuon": the reference implementation's rebalance(), operation for operation. The update (bf16, after
    zeropower_via_newtonschulz5 and the max(1, rows / columns)^0.5 factor) in float32, divided by the root of an EMA
    (weight 1 - NORMUON_BETA2, from zeros) of its mean square along the long side: per row if rows >= columns, else
    per column (the hidden neurons of both MLP matrices), then rescaled to the plain update's Frobenius norm (a pure
    redistribution), back to the update's dtype. The EMA is optimizer state of the matrix (state["second_moment"])."""
    u = update.float()
    dim = 1 if u.size(0) >= u.size(1) else 0
    stat = u.square().mean(dim, keepdim=True)
    if "second_moment" not in state:
        state["second_moment"] = torch.zeros_like(stat)
    state["second_moment"].lerp_(stat, 1 - NORMUON_BETA2)
    v = u / (state["second_moment"].sqrt() + 1e-12)
    return (v * (u.norm() / v.norm().clamp_min(1e-12))).type_as(update)

# test hooks, inactive unless the variables are set; none changes what is computed
TEST = dict(
    stop_step=int(os.environ.get("CANDIDATE_STOP_STEP", "-1")),              # stop after the step's validations
    extra_eval_steps=sorted(int(v) for v in os.environ.get("CANDIDATE_EXTRA_EVAL_STEPS", "").split(",") if v),
    memory_gb=float(os.environ.get("CANDIDATE_MEMORY_GB", "0")),             # cap of this process's GPU memory
    action_times=os.environ.get("CANDIDATE_ACTION_TIMES", ""),               # directory for per-action wall times
    train_loss=os.environ.get("CANDIDATE_TRAIN_LOSS", "0") == "1",           # print each step's training loss
    # every N-th step each end of every link records digests of its shared codec state and of the last message's
    # decoded tensor in <codec_hash_dir>/rank<r>.jsonl (compare with tests/codec_hash_check.py)
    codec_hash_every=int(os.environ.get("CANDIDATE_CODEC_HASH_EVERY", "0")),
    codec_hash_dir=os.environ.get("CANDIDATE_CODEC_HASH_DIR", "codec_hash"),
    codec_checksum=os.environ.get("CANDIDATE_CODEC_CHECKSUM", "0") == "1",   # ecsq: verify the state per message
    # TAIL_EMA: also evaluate and print the plain weights' loss before each readout (doubles those validations)
    plain_val=os.environ.get("CANDIDATE_PLAIN_VAL", "0") == "1",
    # TAIL_EMA: check that each readout leaves the weights of every copy and the optimizer states bit for bit as before
    tail_check=os.environ.get("CANDIDATE_TAIL_CHECK", "0") == "1",
    # session fallbacks (same values, other code paths): the codecs' graph replay / Triton kernels off ("0"), and the
    # recomputing stages ("0,1,2,3", or "none")
    codec_graphs=os.environ.get("CANDIDATE_CODEC_GRAPHS", "1") == "1",
    codec_triton=os.environ.get("CANDIDATE_CODEC_TRITON", "1") == "1",
    # session fallback: the stream convs' tap gradients by torch ops instead of the Triton kernel ("0"; other
    # roundings of the tap sums, so a different run: printed in the settings line)
    tap_triton=os.environ.get("CANDIDATE_TAP_TRITON", "1") == "1",
    recompute_stages=os.environ.get("CANDIDATE_RECOMPUTE_STAGES", ""),
    # directory for per-tensor digests of this rank's initial weights (rank<r>.jsonl; each rank also prints one line)
    init_digests=os.environ.get("CANDIDATE_INIT_DIGESTS", ""),
    # directory for this rank's parameter gradients (rank<r>.pt, float32 on the CPU, as the optimizers get them) at
    # the update of step grad_dump_step
    grad_dump=os.environ.get("CANDIDATE_GRAD_DUMP", ""),
    grad_dump_step=int(os.environ.get("CANDIDATE_GRAD_DUMP_STEP", "0")),
    # VAL_CONTEXT: also print every scored readout (same weights) in streams of ATTENTION_ROWS rows, as without the
    # option (rows<ATTENTION_ROWS>_val_loss; doubles the validations)
    val_context_compare=os.environ.get("CANDIDATE_VAL_CONTEXT_COMPARE", "0") == "1",
    # session fallback / test: the overlapped runner's action order ("1f1b" or "fifo<n>"; the same values)
    action_order=os.environ.get("CANDIDATE_ACTION_ORDER", ""),
    # test: the cost model of the fifo<n> programs ("cuda" or "rocm"; default: the device's own)
    order_costs=os.environ.get("CANDIDATE_ORDER_COSTS", ""),
    # test / session fallback: DEFER_TAPS on ("1") or off ("0"); the same values
    defer_taps=os.environ.get("CANDIDATE_DEFER_TAPS", ""),
    # test: CANON_MASK off ("0") in a build with it
    canon_mask=os.environ.get("CANDIDATE_CANON_MASK", ""),
)
if TEST["action_order"]:
    ACTION_ORDER = TEST["action_order"]
if TEST["defer_taps"]:
    DEFER_TAPS = TEST["defer_taps"] == "1"
if TEST["canon_mask"] == "0":
    CANON_MASK = ""
assert ACTION_ORDER == "1f1b" or (ACTION_ORDER.startswith("fifo") and ACTION_ORDER[4:].isdigit()), ACTION_ORDER
if TEST["recompute_stages"]:
    RECOMPUTE_STAGES = (set() if TEST["recompute_stages"] == "none"
                        else {int(v) for v in TEST["recompute_stages"].split(",") if v.strip()})

ssn = dict(U=None, fixed=None)

def ssn_setup():
    """Seed-derived on every rank, so no comm is owed."""
    gen = torch.Generator().manual_seed(1337)  # CPU: identical on every rank
    U = torch.linalg.qr(torch.randn(MODEL_DIM, SSN_K, generator=gen))[0]
    fixed = torch.randn(VOCAB_SIZE, MODEL_DIM, generator=gen)
    ssn["U"] = U.cuda()
    ssn["fixed"] = fixed.to(torch.bfloat16).cuda()

def tapped_linear(module: nn.Module, x: Tensor, taps: list, saved: list) -> Tensor:
    """DX_FIRST: the linear map with the detached weight and bias plus the next zero-valued tap, so the backward pass
    leaves the output gradient dY in the tap's .grad and computes no weight gradient; the input is kept for
    dW = dY^T x (flush_deferred_dw). Adding the zero tap leaves the forward values unchanged."""
    tap = taps[len(saved)]
    saved.append(x.detach())
    return F.linear(x, module.weight.detach().type_as(x), module.bias.detach().type_as(x)) + tap

class ConvTaps:
    """DEFER_TAPS: a stream conv (StreamConv3) whose tap gradients the runner computes after the send: its three tap
    parameters, the slice of them it uses (the q/k/v convs use thirds of one parameter; None: all) and its width."""

    def __init__(self, params: tuple, channels, width: int):
        self.params, self.channels, self.width = params, channels, width

def tapped_conv(x: Tensor, tap0: Tensor, tap1: Tensor, tap2: Tensor, taps: list, saved: list) -> Tensor:
    """DEFER_TAPS: StreamConv3 on x [streams, positions, channels] with detached tap parameters
    plus the next zero-valued tap on its output, so the backward pass computes dx only and leaves the output gradient
    in the tap's .grad; the input is kept for the tap gradients after the send (flush_deferred_dw). Adding the zero
    tap leaves the forward values unchanged."""
    tap = taps[len(saved)]
    saved.append(x.detach())
    return StreamConv3.apply(x, tap0.detach(), tap1.detach(), tap2.detach()) + tap

class SubspaceLinear(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(SSN_K, in_features))
        self.bias = nn.Parameter(torch.empty(SSN_K))

    def forward(self, x, taps=None, saved=None):
        if taps is None:
            z = F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        else:
            z = tapped_linear(self, x, taps, saved)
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
# The modules of the reference implementation (two layers per stage, stream attention with FlexAttention,
# attention sink), created in the same order, so that the parameters come in the same order.

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x, taps=None, saved=None):
        if taps is None:
            return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        return tapped_linear(self, x, taps, saved)

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

# block mask of the microbatch the stage is running, set by run_layers before its layers run
stream = dict(block_mask=None)

# VAL_CONTEXT == "carry": the carry of the validation pass that is running (PipelineRunner.evaluate turns it on for the
# pass and clears it): the last ATTENTION_WINDOW token ids of the previous validation microbatch (None at the first
# microbatch of the pass) and, per (module, name), the carried tensors of val_carry_swap. "off": the comparison
# readout of CANDIDATE_VAL_CONTEXT_COMPARE (streams of ATTENTION_ROWS rows).
val_stream = dict(active=False, off=False, tokens=None, carry={})

@torch.compiler.disable
def val_carry_swap(owner: nn.Module, name: str, current: Tensor, length: int) -> Tensor:
    """VAL_CONTEXT carry: what `owner` stored under `name` for the previous validation microbatch of this pass (zeros
    shaped as `current` with `length` positions on dim 1 at the first one), and store the last `length` positions of
    `current` (dim 1) for the next one."""
    key = (id(owner), name)
    previous = val_stream["carry"].get(key)
    if previous is None:
        shape = list(current.shape)
        shape[1] = length
        previous = current.new_zeros(shape)
    val_stream["carry"][key] = current[:, current.size(1) - length:].clone()
    return previous

def carried_conv(owner: nn.Module, name: str, x: Tensor, tap0: Tensor, tap1: Tensor, tap2: Tensor) -> Tensor:
    """VAL_CONTEXT carry: StreamConv3 along one stream x [1, positions, channels] that continues the previous
    validation microbatch's stream (its last two inputs carried; zeros at the first microbatch of the pass)."""
    joined = torch.cat([val_carry_swap(owner, name, x, 2), x], 1)
    return StreamConv3.apply(joined, tap0.type_as(x), tap1.type_as(x), tap2.type_as(x))[:, 2:]

@torch.compiler.disable
def stream_block_mask_carry(tokens: Tensor) -> BlockMask:
    """VAL_CONTEXT carry: the block mask of one stream made of the previous validation microbatch's last
    ATTENTION_WINDOW positions (carried: keys and values only, their outputs are discarded) followed by this
    microbatch's rows in order. A query of this microbatch may see what stream_block_mask allows along this stream,
    carried keys included unless this is the pass's first microbatch; a carried query sees only itself then (no empty
    row). Stores this microbatch's last ATTENTION_WINDOW token ids for the next one."""
    carried_length = ATTENTION_WINDOW
    flat = tokens.reshape(1, -1)
    carried = val_stream["tokens"]
    valid = carried is not None
    if not valid:
        carried = torch.zeros_like(flat[:, :carried_length])
    joined = torch.cat([carried, flat], 1)
    val_stream["tokens"] = flat[:, flat.size(1) - carried_length:].clone()
    size = joined.size(1)
    documents = (joined == END_OF_TEXT).cumsum(1)

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (q_idx - kv_idx < ATTENTION_WINDOW) & (documents[b, q_idx] == documents[b, kv_idx])

    def mask_mod_first(b, h, q_idx, kv_idx):
        return ((q_idx >= kv_idx) & (q_idx - kv_idx < ATTENTION_WINDOW) & (documents[b, q_idx] == documents[b, kv_idx])
                & (kv_idx >= carried_length)) | (q_idx == kv_idx)

    block = 128
    first = documents[:, 0::block]
    last = documents[:, block - 1::block]
    index = torch.arange(size // block, device=tokens.device)
    gap = (index[:, None] - index[None, :])[None]
    full = ((gap >= 1) & (gap * block + block - 1 < ATTENTION_WINDOW)
            & (first[:, None, :] == last[:, :, None]))
    some = (gap == 0) | ((gap >= 1) & (gap * block - (block - 1) < ATTENTION_WINDOW)
                         & (last[:, None, :] == first[:, :, None]))
    if not valid:                     # no carried key: only the diagonal blocks of the carried queries stay
        carried_blocks = (index < carried_length // block)[None, None, :]
        full = full & ~carried_blocks
        some = (some & ~carried_blocks) | (gap == 0)

    def ordered(dense: Tensor) -> tuple[Tensor, Tensor]:
        dense = dense[:, None].to(torch.int32)
        counts = dense.sum(dim=-1).to(torch.int32)
        indices = torch.argsort(dense, dim=-1, descending=True, stable=True).to(torch.int32)
        return counts.contiguous(), indices.contiguous()

    kv_num_blocks, kv_indices = ordered(some & ~full)
    full_kv_num_blocks, full_kv_indices = ordered(full)
    return BlockMask.from_kv_blocks(kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices,
                                    BLOCK_SIZE=(block, block), mask_mod=mask_mod if valid else mask_mod_first,
                                    seq_lengths=(size, size))

@torch.compiler.disable
def stream_block_mask(tokens: Tensor) -> BlockMask:
    """Block mask of stream attention over a microbatch cut into streams of ATTENTION_ROWS rows.

    In stream b, query i may see key j when 0 <= i - j < ATTENTION_WINDOW and both lie in the same document, where
    document() counts the end-of-text tokens of the stream up to and including the token (the rule of the reference implementation's
    stream_block_mask). The 128 x 128 blocks are classified from the documents of their first and last positions
    (documents never decrease along a stream), which gives the block mask that create_block_mask builds from the
    dense mask, without the dense mask.

    Args:
        tokens (`torch.Tensor` of shape `(rows, 1024)`):
            Token ids of the microbatch.

    Returns:
        `BlockMask` for flex_attention over rows / ATTENTION_ROWS streams of ATTENTION_ROWS * 1024 positions.
    """
    rows, length = tokens.shape
    streams, size = rows // ATTENTION_ROWS, ATTENTION_ROWS * length
    documents = (tokens.reshape(streams, size) == END_OF_TEXT).cumsum(1)

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (q_idx - kv_idx < ATTENTION_WINDOW) & (documents[b, q_idx] == documents[b, kv_idx])

    block = 128
    first = documents[:, 0::block]               # document of the first position of each block
    last = documents[:, block - 1::block]        # and of its last position
    index = torch.arange(size // block, device=tokens.device)
    gap = (index[:, None] - index[None, :])[None]                # query block minus key block
    # every pair allowed: all keys before all queries, within the window, one document from the first key to the last query
    full = ((gap >= 1) & (gap * block + block - 1 < ATTENTION_WINDOW)
            & (first[:, None, :] == last[:, :, None]))
    # some pair allowed: the diagonal block, or the last key and the first query are in one document within the window
    some = (gap == 0) | ((gap >= 1) & (gap * block - (block - 1) < ATTENTION_WINDOW)
                         & (last[:, None, :] == first[:, :, None]))

    def ordered(dense: Tensor) -> tuple[Tensor, Tensor]:
        # as torch's _dense_to_ordered: count per query block, key blocks in ascending order first
        dense = dense[:, None].to(torch.int32)
        counts = dense.sum(dim=-1).to(torch.int32)
        indices = torch.argsort(dense, dim=-1, descending=True, stable=True).to(torch.int32)
        return counts.contiguous(), indices.contiguous()

    kv_num_blocks, kv_indices = ordered(some & ~full)
    full_kv_num_blocks, full_kv_indices = ordered(full)
    return BlockMask.from_kv_blocks(kv_num_blocks, kv_indices, full_kv_num_blocks, full_kv_indices,
                                    BLOCK_SIZE=(block, block), mask_mod=mask_mod, seq_lengths=(size, size))

_compiled_flex_attention = None
_compiled_rotate_qkv = None
_compiled_sink_output = None
_rotary_tables = {}   # (size, device, buffer) -> (cos, sin): the angles depend only on the fixed rotary buffer

def _stream_rotary(size: int, angular_freq: Tensor) -> tuple[Tensor, Tensor]:
    """cos and sin [1, size, 1, head_dim / 2] at the stream positions (float64 angles), built once per rotary buffer."""
    key = (size, angular_freq.device, angular_freq.data_ptr())
    if key not in _rotary_tables:
        with torch.no_grad():
            theta = torch.outer(torch.arange(size, device=angular_freq.device, dtype=torch.float64),
                                angular_freq.double())[None, :, None, :]
            _rotary_tables[key] = (theta.cos().float(), theta.sin().float())
    return _rotary_tables[key]

def _rotate_qkv(q: Tensor, k: Tensor, v: Tensor, cos: Tensor, sin: Tensor, streams: int, size: int):
    """FlexAttention's inputs: rotary on q and k (float32 arithmetic, bf16 out), all three as [streams, heads, size,
    head_dim] views. Compiled (one fused kernel each way): the eager version moved 48 bytes per element of q and k."""
    heads, dim = q.shape[-2], q.shape[-1]

    def rotate(x: Tensor) -> Tensor:
        x1, x2 = x.reshape(streams, size, heads, dim).float().chunk(2, dim=-1)
        return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), 3).type_as(x)

    return rotate(q).transpose(1, 2), rotate(k).transpose(1, 2), v.reshape(streams, size, heads, dim).transpose(1, 2)

def _sink_output(y: Tensor, lse: Tensor, sink_bias: Tensor, batch: int, length: int) -> Tensor:
    """softmax with one extra logit b_h and a zero value: the output scaled by sigmoid(lse - b_h), back to
    [rows, 1024, heads, head_dim] (compiled: one pass over y)."""
    heads, dim = y.shape[1], y.shape[-1]
    y = y * torch.sigmoid(lse - sink_bias.float()[None, :, None])[..., None].type_as(y)
    return y.transpose(1, 2).reshape(batch, length, heads, dim)

@torch.compiler.disable
def stream_attention(q: Tensor, k: Tensor, v: Tensor, angular_freq: Tensor, sink_bias: Tensor) -> Tensor:
    """Stream attention with an attention sink (the reference implementation's stream_attention_flex), on the block mask in `stream`.

    The rotary angles are computed in float64 at the positions along each stream (up to 16,383 for 16 rows), so the
    relative angles between a query and its keys are as precise as within one row.

    Args:
        q (`torch.Tensor` of shape `(rows, 1024, num_heads, head_dim)`):
            Normalized queries, before the rotary embedding.
        k (`torch.Tensor` of shape `(rows, 1024, num_heads, head_dim)`):
            Normalized keys, before the rotary embedding.
        v (`torch.Tensor` of shape `(rows, 1024, num_heads, head_dim)`):
            Values.
        angular_freq (`torch.Tensor` of shape `(head_dim // 2,)`):
            Frequencies of Rotary.
        sink_bias (`torch.Tensor` of shape `(num_heads,)`):
            Score of the attention sink of each head.

    Returns:
        `torch.Tensor` of shape `(rows, 1024, num_heads, head_dim)` with the attention output.
    """
    global _compiled_flex_attention, _compiled_rotate_qkv, _compiled_sink_output
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention, dynamic=False)
        _compiled_rotate_qkv = torch.compile(_rotate_qkv, dynamic=False)
        _compiled_sink_output = torch.compile(_sink_output, dynamic=False)
    batch, length, heads, dim = q.shape
    streams, size = batch // ATTENTION_ROWS, ATTENTION_ROWS * length
    cos, sin = _stream_rotary(size, angular_freq)
    arguments = _compiled_rotate_qkv(q, k, v, cos, sin, streams, size)
    y, aux = _compiled_flex_attention(*arguments, block_mask=stream["block_mask"], scale=0.12,
                                      return_aux=AuxRequest(lse=True))
    return _compiled_sink_output(y, aux.lse, sink_bias, batch, length)

@torch.compiler.disable
def stream_attention_carry(q: Tensor, k: Tensor, v: Tensor, angular_freq: Tensor, sink_bias: Tensor) -> Tensor:
    """VAL_CONTEXT carry: stream_attention over one stream [1, positions, heads, head_dim] (the carried positions
    first) on the block mask of stream_block_mask_carry; -> [1, positions, heads, head_dim]."""
    global _compiled_flex_attention, _compiled_rotate_qkv, _compiled_sink_output
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention, dynamic=False)
        _compiled_rotate_qkv = torch.compile(_rotate_qkv, dynamic=False)
        _compiled_sink_output = torch.compile(_sink_output, dynamic=False)
    size = q.size(1)
    cos, sin = _stream_rotary(size, angular_freq)
    arguments = _compiled_rotate_qkv(q, k, v, cos, sin, 1, size)
    y, aux = _compiled_flex_attention(*arguments, block_mask=stream["block_mask"], scale=0.12,
                                      return_aux=AuxRequest(lse=True))
    return _compiled_sink_output(y, aux.lse, sink_bias, 1, size)

def stream_shift(x: Tensor, n: int) -> Tensor:
    """x [streams, positions, channels] moved n positions along each stream; a stream's first n positions get zeros."""
    return torch.cat([torch.zeros_like(x[:, :n]), x[:, :-n]], 1)

try:                                   # StreamConv3's tap gradients in one pass over g and x (one GPU kernel)
    import triton as _sc_triton
    import triton.language as _sc_tl

    @_sc_triton.jit
    def _stream_tap_grads_kernel(g_ptr, x_ptr, out_ptr, n, length, channels, rows_per_program,
                                 BLOCK_P: _sc_tl.constexpr, BLOCK_C: _sc_tl.constexpr):
        """out[program, i, c] = the float32 sum over the program's positions p of g[p, c] x[p - i, c] (zero where
        p - i is before the start of p's stream of `length` positions), for i = 0, 1, 2 and one block of channels."""
        c = _sc_tl.program_id(1) * BLOCK_C + _sc_tl.arange(0, BLOCK_C)
        c_ok = c < channels
        acc0 = _sc_tl.zeros([BLOCK_P, BLOCK_C], dtype=_sc_tl.float32)
        acc1 = _sc_tl.zeros([BLOCK_P, BLOCK_C], dtype=_sc_tl.float32)
        acc2 = _sc_tl.zeros([BLOCK_P, BLOCK_C], dtype=_sc_tl.float32)
        start = _sc_tl.program_id(0) * rows_per_program
        for offset in range(0, rows_per_program, BLOCK_P):
            p = start + offset + _sc_tl.arange(0, BLOCK_P)
            t = p % length
            at = p[:, None].to(_sc_tl.int64) * channels + c[None, :]
            ok = (p < n)[:, None] & c_ok[None, :]
            g = _sc_tl.load(g_ptr + at, mask=ok, other=0.0).to(_sc_tl.float32)
            acc0 += g * _sc_tl.load(x_ptr + at, mask=ok, other=0.0).to(_sc_tl.float32)
            acc1 += g * _sc_tl.load(x_ptr + at - channels, mask=ok & (t >= 1)[:, None], other=0.0).to(_sc_tl.float32)
            acc2 += g * _sc_tl.load(x_ptr + at - 2 * channels, mask=ok & (t >= 2)[:, None],
                                    other=0.0).to(_sc_tl.float32)
        out = out_ptr + _sc_tl.program_id(0).to(_sc_tl.int64) * 3 * channels + c
        _sc_tl.store(out, _sc_tl.sum(acc0, axis=0), mask=c_ok)
        _sc_tl.store(out + channels, _sc_tl.sum(acc1, axis=0), mask=c_ok)
        _sc_tl.store(out + 2 * channels, _sc_tl.sum(acc2, axis=0), mask=c_ok)
except ImportError:
    _sc_triton = None
if not TEST["tap_triton"]:   # session fallback (a Triton compile error): the torch ops below (printed in the settings)
    _sc_triton = None

@torch.library.custom_op("pngpt::stream_tap_grads", mutates_args=())
def stream_tap_grads(g: Tensor, x: Tensor) -> Tensor:
    """StreamConv3's three tap gradients [3, channels]: sum over positions of g shift_i(x). A custom op, so Inductor
    runs it as its own kernel instead of fusing the three column reductions into the backward graph (that fusion
    cost ~27 ms per middle stage-microbatch with the Canon convs on the development GPU). On a GPU one Triton kernel reads g and
    x once (float32 products and sums over blocks of positions, then a sum over the blocks: deterministic): on an
    the development GPU 0.32 / 1.28 ms for 1,024 / 3,028 channels of a 64-row microbatch, against 2.45 / 7.17 ms for the torch ops
    (16 passes over the [positions, channels] tensors), which remain the CPU path."""
    if _sc_triton is None or not g.is_cuda:
        return torch.stack([(g * x).sum((0, 1)), (g * stream_shift(x, 1)).sum((0, 1)),
                            (g * stream_shift(x, 2)).sum((0, 1))])
    streams, length, channels = g.shape
    g, x = g.contiguous(), x.contiguous()
    n = streams * length
    rows_per_program = 32 * _sc_triton.cdiv(_sc_triton.cdiv(n, 64), 32)
    programs = _sc_triton.cdiv(n, rows_per_program)
    partial = torch.empty((programs, 3, channels), dtype=torch.float32, device=g.device)
    # 256 threads: 4 wavefronts of 64 (ROCm) or 8 warps of 32 (CUDA; 4 warps would need 255 registers per thread)
    _stream_tap_grads_kernel[(programs, _sc_triton.cdiv(channels, 128))](g, x, partial, n, length, channels,
                                                                         rows_per_program, BLOCK_P=32, BLOCK_C=128,
                                                                         num_warps=4 if torch.version.hip else 8)
    return partial.sum(0).to(g.dtype)

@stream_tap_grads.register_fake
def _stream_tap_grads_fake(g, x):
    return g.new_empty((3, g.shape[-1]))

class StreamConv3(torch.autograd.Function):
    """QKV_CONV on one projection: y = a0 x + a1 shift1(x) + a2 shift2(x) along each stream, the reference implementation's arithmetic
    for every channel (forward bit for bit as the reference implementation's conv on the concatenated q, k, v). The backward keeps only x
    and the taps and recomputes the shifts (autograd kept the concatenation and both shifted copies, 1.2 GB per layer
    and 64-row microbatch): dx = a0 g + a1 g[t + 1] + a2 g[t + 2], da_i = sum over positions of g shift_i(x)."""

    @staticmethod
    def forward(ctx, x, a0, a1, a2):
        ctx.save_for_backward(x, a0, a1, a2)
        return a0 * x + a1 * stream_shift(x, 1) + a2 * stream_shift(x, 2)

    @staticmethod
    def backward(ctx, g):
        x, a0, a1, a2 = ctx.saved_tensors
        back1 = torch.cat([g[:, 1:], torch.zeros_like(g[:, :1])], 1)
        back2 = torch.cat([g[:, 2:], torch.zeros_like(g[:, :2])], 1)
        if not any(ctx.needs_input_grad[1:]):      # DEFER_TAPS (tapped_conv): the tap gradients come after the send
            return a0 * g + a1 * back1 + a2 * back2, None, None, None
        taps = stream_tap_grads(g, x)
        return a0 * g + a1 * back1 + a2 * back2, taps[0], taps[1], taps[2]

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
        self.sink_bias = nn.Parameter(torch.zeros(self.num_heads))
        if XSA:
            self.xsa_alpha = nn.Parameter(torch.zeros(self.num_heads))
        if ATTN_GATE:
            # "proj" in the name: zero at init (initialize_stage), so the gate 2 sigmoid(0) starts at 1; a matrix of
            # the stage, so Muon updates it, as in the reference implementation
            self.gate_proj = nn.Linear(dim, self.num_heads, bias=False)
        if QKV_CONV:
            # causal depthwise conv taps for the [q, k, v] channels: identity at init (initialize_stage)
            self.conv_tap0 = nn.Parameter(torch.ones(3 * hdim))
            self.conv_tap1 = nn.Parameter(torch.zeros(3 * hdim))
            self.conv_tap2 = nn.Parameter(torch.zeros(3 * hdim))

    def forward(self, x: Tensor, taps=None, saved=None):
        if VAL_CONTEXT and val_stream["active"]:
            return self.forward_carry(x)
        B, T = x.size(0), x.size(1)
        streams = B // ATTENTION_ROWS
        if QKV_CONV:
            # Primer's MDHA along each stream (16-row streams), its first positions see zeros;
            # per projection, with the same arithmetic per channel (StreamConv3)
            hdim = self.num_heads * self.head_dim
            projected = []
            for index, linear in enumerate((self.q, self.k, self.v)):
                channels = slice(index * hdim, (index + 1) * hdim)
                y = linear(x, taps, saved).reshape(streams, ATTENTION_ROWS * T, hdim)
                a = (self.conv_tap0[channels].type_as(x), self.conv_tap1[channels].type_as(x),
                     self.conv_tap2[channels].type_as(x))
                y = tapped_conv(y, *a, taps, saved) if taps is not None and DEFER_TAPS else StreamConv3.apply(y, *a)
                projected.append(y.reshape(B, T, self.num_heads, self.head_dim))
            q, k, v = projected
        else:
            q = self.q(x, taps, saved).view(B, T, self.num_heads, self.head_dim)
            k = self.k(x, taps, saved).view(B, T, self.num_heads, self.head_dim)
            v = self.v(x, taps, saved).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        if KEY_OFFSET:
            # the reference implementation's key offset: the non-rotating dims of each key head (d4:2 d4 and 3 d4:, rotary frequency 0)
            # take the previous position's values along each stream; a stream's first position takes zeros
            d4 = self.head_dim // 4
            flat = k.reshape(streams, ATTENTION_ROWS * T, self.num_heads, self.head_dim)
            shifted = torch.cat([torch.zeros_like(flat[:, :1]), flat[:, :-1]], 1)
            stationary = torch.zeros(self.head_dim, dtype=torch.bool, device=k.device)
            stationary[d4:2 * d4] = True
            stationary[3 * d4:] = True
            k = torch.where(stationary, shifted, flat).reshape(B, T, self.num_heads, self.head_dim)
        y = stream_attention(q, k, v, self.rotary.angular_freq, self.sink_bias)
        if XSA:
            # the reference implementation's XSA: remove the part of each head's output along the query's own value
            dot = (y * v).sum(-1, keepdim=True)
            denominator = v.square().sum(-1, keepdim=True).clamp_min(1e-8)
            y = y - torch.tanh(self.xsa_alpha).type_as(y)[None, None, :, None] * (dot / denominator).type_as(y) * v
        if ATTN_GATE:
            y = y * (2 * torch.sigmoid(F.linear(x, self.gate_proj.weight.type_as(x))))[..., None].type_as(y)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y, taps, saved)
        return y

    def forward_carry(self, x: Tensor) -> Tensor:
        """VAL_CONTEXT carry (validation): forward() with the microbatch's rows as one stream that continues the
        previous validation microbatch's: the q/k/v convs continue from its last two inputs, the keys (before the
        key offset) and values of its last ATTENTION_WINDOW positions go in front (dummy queries there, outputs
        dropped), so the key offset and the attention reach back across the microbatch boundary."""
        B, T = x.size(0), x.size(1)
        S, H, D, W = B * T, self.num_heads, self.head_dim, ATTENTION_WINDOW
        hdim = H * D
        if QKV_CONV:     # (no loop: a graph break inside a loop would make Dynamo run the frame eagerly)
            taps0, taps1, taps2 = self.conv_tap0, self.conv_tap1, self.conv_tap2
            q = carried_conv(self, "conv_q", self.q(x).reshape(1, S, hdim), taps0[:hdim], taps1[:hdim], taps2[:hdim])
            k = carried_conv(self, "conv_k", self.k(x).reshape(1, S, hdim), taps0[hdim:2 * hdim], taps1[hdim:2 * hdim],
                             taps2[hdim:2 * hdim])
            v = carried_conv(self, "conv_v", self.v(x).reshape(1, S, hdim), taps0[2 * hdim:], taps1[2 * hdim:],
                             taps2[2 * hdim:])
            q, k, v = q.reshape(1, S, H, D), k.reshape(1, S, H, D), v.reshape(1, S, H, D)
        else:
            q, k, v = (linear(x).reshape(1, S, H, D) for linear in (self.q, self.k, self.v))
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        k = torch.cat([val_carry_swap(self, "keys", k, W), k], 1)
        values = torch.cat([val_carry_swap(self, "values", v, W), v], 1)
        if KEY_OFFSET:
            d4 = self.head_dim // 4
            shifted = torch.cat([torch.zeros_like(k[:, :1]), k[:, :-1]], 1)
            stationary = torch.zeros(self.head_dim, dtype=torch.bool, device=k.device)
            stationary[d4:2 * d4] = True
            stationary[3 * d4:] = True
            k = torch.where(stationary, shifted, k)
        q = torch.cat([torch.zeros_like(k[:, :W]), q], 1)
        y = stream_attention_carry(q, k, values, self.rotary.angular_freq, self.sink_bias)[:, W:].reshape(B, T, H, D)
        v = v.reshape(B, T, H, D)
        if XSA:
            dot = (y * v).sum(-1, keepdim=True)
            denominator = v.square().sum(-1, keepdim=True).clamp_min(1e-8)
            y = y - torch.tanh(self.xsa_alpha).type_as(y)[None, None, :, None] * (dot / denominator).type_as(y) * v
        if ATTN_GATE:
            y = y * (2 * torch.sigmoid(F.linear(x, self.gate_proj.weight.type_as(x))))[..., None].type_as(y)
        y = y.contiguous().view(B, T, hdim)
        return self.proj(y)

def stream_conv(x: Tensor, tap0: Tensor, tap1: Tensor, tap2: Tensor, owner: nn.Module = None, name: str = "",
                taps=None, saved=None) -> Tensor:
    """CANON: the reference implementation's stream_conv along each attention stream (the reference implementation's forward microbatch of ATTENTION_ROWS
    rows): per channel tap0 x_t + tap1 x_{t-1} + tap2 x_{t-2}, zeros before a stream's start (StreamConv3). In a
    VAL_CONTEXT carry validation: along the microbatch as one stream continuing the previous one (carried_conv). With
    taps (DX_FIRST) and DEFER_TAPS: tapped_conv."""
    batch, length, channels = x.shape
    if owner is not None and VAL_CONTEXT and val_stream["active"]:
        return carried_conv(owner, name, x.reshape(1, batch * length, channels), tap0, tap1,
                            tap2).reshape(batch, length, channels)
    xs = x.reshape(batch // ATTENTION_ROWS, ATTENTION_ROWS * length, channels)
    a = (tap0.type_as(x), tap1.type_as(x), tap2.type_as(x))
    y = tapped_conv(xs, *a, taps, saved) if taps is not None and DEFER_TAPS else StreamConv3.apply(xs, *a)
    return y.reshape(batch, length, channels)

class MLP(nn.Module):
    def __init__(self, dim: int, hdim: int, subspace=False):
        super().__init__()
        self.fc = Linear(dim, hdim)
        self.proj = SubspaceLinear(hdim) if subspace else Linear(hdim, dim)
        if "D" in CANON:
            # Canon-D: conv taps on the MLP hidden layer (names end in conv_tap*: initialize_stage sets 1, 0, 0)
            self.canon_d_conv_tap0 = nn.Parameter(torch.ones(hdim))
            self.canon_d_conv_tap1 = nn.Parameter(torch.zeros(hdim))
            self.canon_d_conv_tap2 = nn.Parameter(torch.zeros(hdim))

    def forward(self, x: Tensor, taps=None, saved=None):
        x = self.fc(x, taps, saved)
        if "D" in CANON:
            x = stream_conv(x, self.canon_d_conv_tap0, self.canon_d_conv_tap1, self.canon_d_conv_tap2, self, "canon_d",
                            taps, saved)
        x = x.relu().square()
        x = self.proj(x, taps, saved)
        return x

class Block(nn.Module):
    """Attention then MLP. attn_subspace (default: subspace) sets the attention output, subspace the MLP output."""

    def __init__(self, dim: int, hdim: int, subspace=False, attn_subspace=None):
        super().__init__()
        self.attn = CausalSelfAttention(dim, subspace=subspace if attn_subspace is None else attn_subspace)
        self.mlp = MLP(dim, hdim, subspace=subspace)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)
        if "A" in CANON:
            # Canon-A: conv taps on the normalized attention input (after the norms, as the reference implementation's order)
            self.canon_a_conv_tap0 = nn.Parameter(torch.ones(dim))
            self.canon_a_conv_tap1 = nn.Parameter(torch.zeros(dim))
            self.canon_a_conv_tap2 = nn.Parameter(torch.zeros(dim))
        if "C" in CANON:
            # Canon-C: conv taps on the normalized MLP input
            self.canon_c_conv_tap0 = nn.Parameter(torch.ones(dim))
            self.canon_c_conv_tap1 = nn.Parameter(torch.zeros(dim))
            self.canon_c_conv_tap2 = nn.Parameter(torch.zeros(dim))

    def attention_input(self, x: Tensor, taps=None, saved=None) -> Tensor:
        h = self.norm1(x)
        if "A" in CANON:
            h = stream_conv(h, self.canon_a_conv_tap0, self.canon_a_conv_tap1, self.canon_a_conv_tap2, self, "canon_a",
                            taps, saved)
        return h

    def mlp_input(self, x: Tensor, taps=None, saved=None) -> Tensor:
        h = self.norm2(x)
        if "C" in CANON:
            h = stream_conv(h, self.canon_c_conv_tap0, self.canon_c_conv_tap1, self.canon_c_conv_tap2, self, "canon_c",
                            taps, saved)
        return h

    def linears(self) -> list:
        """The layer's linear maps in the order its forward pass runs them (the order of its taps)."""
        return [self.attn.q, self.attn.k, self.attn.v, self.attn.proj, self.mlp.fc, self.mlp.proj]

    def deferred_ops(self) -> list:
        """DX_FIRST: the ops whose parameter gradients the runner computes after the send, in the order the forward
        pass runs them (the order of the taps): the linear maps and, with DEFER_TAPS, the stream convs (ConvTaps)."""
        if not DEFER_TAPS:
            return self.linears()
        ops = []
        if "A" in CANON:
            ops.append(ConvTaps((self.canon_a_conv_tap0, self.canon_a_conv_tap1, self.canon_a_conv_tap2), None,
                                self.canon_a_conv_tap0.numel()))
        attn = self.attn
        hdim = attn.num_heads * attn.head_dim
        for index, linear in enumerate((attn.q, attn.k, attn.v)):
            ops.append(linear)
            if QKV_CONV:
                ops.append(ConvTaps((attn.conv_tap0, attn.conv_tap1, attn.conv_tap2),
                                    slice(index * hdim, (index + 1) * hdim), hdim))
        ops.append(attn.proj)
        if "C" in CANON:
            ops.append(ConvTaps((self.canon_c_conv_tap0, self.canon_c_conv_tap1, self.canon_c_conv_tap2), None,
                                self.canon_c_conv_tap0.numel()))
        ops.append(self.mlp.fc)
        if "D" in CANON:
            mlp = self.mlp
            ops.append(ConvTaps((mlp.canon_d_conv_tap0, mlp.canon_d_conv_tap1, mlp.canon_d_conv_tap2), None,
                                mlp.canon_d_conv_tap0.numel()))
        ops.append(self.mlp.proj)
        return ops

    def forward(self, x: Tensor, taps=None):
        if taps is None:
            x = x + self.attn(self.attention_input(x))
            x = x + self.mlp(self.mlp_input(x))
            return x
        saved = []
        x = x + self.attn(self.attention_input(x, taps, saved), taps, saved)
        x = x + self.mlp(self.mlp_input(x, taps, saved), taps, saved)
        return x, saved

class StageLayers(nn.Module):
    """The layers of one pipeline stage, applied in order."""

    def __init__(self, layers: list[nn.Module]):
        super().__init__()
        self.layers = nn.ModuleList(layers)

def stage_layers(index: int, hdim: int) -> StageLayers:
    """Layers of pipeline stage `index` (the reference implementation's deep2): a full-rank layer, then a layer whose attention output is
    full rank and whose MLP output lies in the subspace (stages 0-6) or is full rank (stage 7). Only the last write
    of stages 0-6 must lie in the subspace, because the boundary keeps nothing else."""
    return StageLayers([Block(MODEL_DIM, hdim, subspace=False),
                        Block(MODEL_DIM, hdim, subspace=index < NUM_LAYERS - 1, attn_subspace=False)])

def mlp_width() -> int:
    """Largest MLP width (a multiple of 4, the same in every layer) whose model stays within the cap (the reference implementation's
    layout_mlp_width): 2,964 at K = 128."""
    cap = 203_828_352
    outside = VOCAB_SIZE * SSN_K + MODEL_DIM * VOCAB_SIZE + VOCAB_SIZE + MODEL_DIM  # embedding, head, final norm

    def blocks_params(hdim: int) -> int:
        with torch.device("meta"):
            stages = nn.ModuleList([stage_layers(i, hdim) for i in range(NUM_LAYERS)])
        return sum(p.numel() for p in stages.parameters())

    low, high = 4, 64 * MODEL_DIM
    while high - low > 4:
        middle = (low + high) // 8 * 4
        if outside + blocks_params(middle) <= cap:
            low = middle
        else:
            high = middle
    return low

FFN_HIDDEN = mlp_width()

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        # the reference implementation's order: embedding, stages, final norm, head
        self.embed = SubspaceEmbedding(vocab_size)
        self.blocks = nn.ModuleList([stage_layers(i, FFN_HIDDEN) for i in range(num_layers)])
        self.norm2 = RMSNorm(model_dim)
        self.proj = Linear(model_dim, vocab_size)  # stock full V x d head



########################################
#   Canonical-pair mask (CANON_MASK)   #
########################################
# (modded-nanogpt track 1 record #91, PR #350): the GPT-2 tokenizer never emits certain (previous
# token p, next token x) pairs (the bytes of p and x would have merged differently), so the validation softmax after
# input token p may drop every such x, and the 47 padding ids >= 50257, which are not tokens: the result is still a
# normalized distribution over the token sequences the tokenizer can produce and the loss can only go down (none of
# the 10,485,760 validation pairs is dropped). The mask is a fixed function of the tokenizer's merge ranks, built at
# startup (before the clock) on the last stage from the 50,256 token byte strings embedded below (lzma + base85;
# tiktoken is not in the official environment): canon_mask_from_blob (build_canonical_mask verbatim from
# modded-nanogpt's canonical_mask.py; the GPT-2 merge ranks from the embedded token bytes instead of tiktoken).
import base64 as canon_base64
import lzma as canon_lzma
import unicodedata as canon_unicodedata

import numpy as canon_np

CANON_VOCAB_BLOB = "{Wp48S^xk9=GL@E0stWa8~^|S5YJf5;nJh;{#^h7i3R*p*zqW^)p@}KpNE&|r^k-bCFPrXVZ5(F#PZD%g*4DwztPKWz3n;dCJwO{K6NmbZOnh0rd6E677&(dpUcZqMvsE`t8n723Xx3~^tOjtCjO<WoJw;6?F+c`))YS_p9gz-!<X^?wS+d3#^u<g#bgyg3!|MUS?`bRH%^~w+{!JEuqE;)uvn9mAR?y-N_tWwQV)ZhE5XX_r~9q^BD#N6kis%obH-p`zLpk<hqPQdWCZ{SPHfojvQCAWr=(D69LGI++br+G!PlSWj<`K-Sc_v@)OkMmZ2~4M1u8|*_`|u*7CgMmoxaJ{>%nZhc>jE%m~l<s^z<Xf;0~qubt7&?5*DNexATI&kA(H;-t>jLV9nyFk@|DC$WUl+H@oJGDbh>`*LKRpWg^;IEC%ATA`rP%Y$#|b&Ba7s4UU<irnpg4T(oilH-owI9WjxRlIpWEKsWVHgW(5X6CEtu#pHVknl>&yLYmAsaQ%o?o4FsdL7QGM)uQ`sPA7FRO+zXgW9rdM^|iUteWOc9Re2ieVKv3_078Q?srv(R%fJY4x2VZ~U989jnD68eXA@>o;T%LS-a*#E0S=Z7v_o2HttojUgOLxKa9W_qt#sr|S=8)v{@l)KHi+C<IA{S@)xUaf&ELT7HH(E7XIWAG>rXZSkK~daa6nC#Z}Onq>51U;Xx!NxCB8==ZpsYJm-X1FG09Z{_9z=v$j9=tg~++)W5_Z+b2U+1xZ%OW^S*K!WbUrKM)wH1UBE+DODpe_w;b0Bmat1?sffWc_m?#EYrZtvN$IH|i{Yx)X{hFXnSlLmU(c?{&Rf<#@pAcYc`DgX-X*4+k^Fw_LA$M_tUX&3)L2p-QT3*}2sY{{t9l|x&O^%(G~9T<y0M6<zFa)+H0P#Xm{;5O%t|qid#l(>@9L%lkY4&apyuV;uOB<k^+0%SQ`bRrP511^3<w$NoB^yL%@|JH(xG`puc$!%U@BxEFc2AwJ<8d4E=$eO(8w?4Ie7(I$X!g_XB;#4(tANA_L<cldoBXRgx-I1ORe|LTwT862b=pdz$CM>p;_DR>&32a9<|FdLjzp7C1_J5!Fm5nAm20jl>pH5{i07hi>fxupWssb(g<=$ky%STdFf|xzTNrQ)$dec{Ce)tF86ep8;rU0LlJx6y=e7|;$bF{RG6b;cHR6eu2$9GvY)z`!mdozK`Uo^ezQ(}aA?aro5U)l(KulAGUpP@tK@@F%3{H+Mzl*Sj~;9ll>;a_xwSQ$hya-nhv&hRcY_S+DZp}Fa06G|*OI*~Sy1+`Sw?6TrVgJSh_!^DqjU<QP1g$)aAVexuCK4OyDb2Q#CBjM*tCSFguu`8Wn=lc+jzB_Q%47wd!oTD-%D-tt_lT=0s$OyFx&PrDJzXhz6Cmyk-`_xs{fPTOHETs@#L~=bbCR@aV~@c4uA`6k{WV_#cUh=?qkfWoEmJ=s>EdDF+_XV7>^Gkd94JW3QrwtTh(jJlS=SoyoqiG41lXyKMN){82mxr{g2V0nr)WIu~WY}{w~IS`8QiB>cl34eH`r}+akG2%Ul4FqWM;~xjs(=$GGFlX6;Da^_s*4&1|1ZGd;*|qyO#pzDDiciPV;K$S$(BOkHjxqePbq`P*x8ta;U-lc$g4EyN}EWL=-glyO-+=Gqs<KUzNszPS8T{<6_^L{v}iR(6x=S-rT(<$zqL3`v-x$hx7-L69$w((!vvPql;~%qHPh9bbf{c=#Rp0BVNGjUF?7oO^>i*caI8nYQ;E+LcBMCh3&HlUc$$O}XWNF2Y6F=N3+mQ%+OjTw0(LJMp#-!|jxO@~F=EswM)@{abCj{7f^qNeEX!JnmO(GX!J?mG}iPEM+PncDWI!1%k8~5Qu*Zn*&MsVMnd60MJqw<M%Cz!%v4oD<1k1X%djfxsJe}t`yhXoTyrd4NKUnX^-Z4A`a9%RtVo^(G{c>v@7*~b-L8X--z^`J6)a+U1FKC(@7!|UJ6lnzu%~z{8GFX08oe_CtR`Ur82I3uY|t=pvoV2f|4JEhFp@*x>=Y3l<r~9_^FmKSO+9qwWBToc{_PZ;$cAG6hZ*izoQ}<cajD5&T<rPNcQ>VYuw`AB!vemuJTiOe>TK+09MX&kF^{jiT^A1*g5y|;MNV-_9`pp;9-mBV&5+$4GkWk9AH*^H=iH4qCqRMrdBLK>~qAr(#Y-N*%iCKn^)wf4zcX@r4v3%zhMWJpFhSLCY{V?R&FvyQbR75;H#8ht3N-A;INi&dAt_Wd9Q^Bqk0}#3TRKh?YAha(FTnOfU|TZ)J>9qtrkcwDW+)sH3Rf)KKXS1-}my!V;9q+Y4&>mOxIM-g$Fc;pP48>43vZLQ&Flyu~Ch-GWkj^DS_4(sg2|qAj9jnZ5-4;rtuaBviDrVmX#G@PXpGMec1zy6@gsTItB3f57XIo?3|%oS7)(}mjp&FYF+=PI0JD@ET?F&rOG!#$Ilw_XK+XbHH4!p(WV;lP`+a2A}leD3?RzF8Urj~i3{Ig!Y)}M`8)c?pBkHG&^_m(JbYH|`z6IW7zBv47nKy6$tK_QI90&`;|EWTDNP@xK<(f`N<=8Di)wheJLqv%SHge>Em37X()YefJC$s=-t#vFmYecTXx^3~g$Iy-M>y8r-^2^Dx<4-qOx*oB1paicnFF=3)sO~h$U(*(h+^_~WEo6N=oE9w^XSGm$D6?b*_FKq=_(6U;AtO_q;hqERLzKq{!lD*SqEWZV9I|0)tT9u3K}{c;>;y^F;^<*&T0HS#A3vCVnQZu;tUr=b`#vyho{{U1*j3K&NBuSAfj1qg1N5RfEm8<%YmN-2U9D`<g)qQo~ZdQ?7{{;F)6+v0z+N`7(e5FZ(NJixRQTE0_xI_cU%#FXxormDEotC3Lq}R#RT&f{j&T&BgKO$T|2l>wyp+$B~&vldXJW<DWu^3jV<Fc1dp|m5@jgf$!fu5gv?B%#=3(P+WqZjyjm<>BuYXj8KJ9rZ29GwM~b8dP3bSMt<8lanl#y@S1gsQ@P{+cR+#Gd(CD$sVoDM@@+R_jb@4elqcLj_1W?o)bfoOeu|R1oXfN%r>6cu$Y!&B3mONgLH*b&36FJ32+c!9b`&Rjl>T{83kiNMSlB;xtUy)Huf6#0_hU84E#yn%2*Q)~zw7sW0n2S@Y{TUQ9L)dFfq{1igRkf%XnD^N%gYu-D$}z5laqm5y|8))>`Ykytsv+oYkJCCi!m^+DT_9t@p)<Hq;@n^`CPB*?FHH>SLtc59DPXIEp=M$$O_n!F4yiU`B-H@?OP`WSs<Vt;ZREF!ieHRAOvC$9cEYo8DQtuc2>|oJ-uSEJRrD*<Nnm1MCwKwZ;G|{zxgww<JTU<h6glRDUVLDv0G@z9AX`dD%|g#}jdUq+n|h^EP}Y<XC`O<UVh)jNDm7QkVjEjlki!#g?Dl0*<AK|<0!VN^=0K4Qi#av`wG;<3t%fa@GTiA~VUBex)JmC6&_S0n`fDTvdIL?zl96&CQ#!-KWlf#-xg}}EHHAp~%uG0HCr>h@g&<$>;1lSD%h&s1(?_$u!;ZE+xVNx%Hl>1q*hM@d97N_7Ll`^vV?6S{tg?&`#xV83bl+M?0&jWAej0RSkZd12PuF{4LZ(5@eX~q}xE%Pa6SnNuxK4bmV|?P?ItD{z7tR#gSy+$=Yr!X_N3e|1Z198~9w&C-y$jo{GA37e907ZK`q_g-*GC*Kh%WjtuihEKkqq_$;ksl7hlkE?#MI>IQc2%)2tbiNSDcQgbdKJcI27LQ3T;^_?5?YqEu+DNyTq=iebt1g0?KWOn0mEc!q8>|=gNwV650SA5c)Y)xxSkc>nevP{<;1@0X;juAq7@OXgWcsy&&+*Q&Pbu(_@Q~E4O*x`MqS~oVIuZwG@e88Z&tU`AS8H4F4%tno3=ldx?rZGu<8$(uZVO-*&y8PPX(^Z$#H`^B9VF`!8m^!dSJ0jMTA-zX|1?@HiVobts+M=1rN8D~&Bu${?tn_F(+WA*H%NHE{$!fe3D##qSqGob%HrBD4Hfx*=1)n7v>PH;Y#)Sz>jH=7{9wOc0JOh?RaOS7%^Ie$qF?p*VigbnGd~fi62?O@G%rnJa{5&ob%O=4db}cd(;A!sXcPv;M?$MY)H-b&>sc=?)xTQZe$hj#CHCJ4h>Vh9%xnil?t{aLQ{RSHYm(BLjh%(+y2uXyotTG~1bboB`YIjX&Wr)iHc+T*?M(ZCQ;~CEQ)Ba<9UOrbcX1ng`Irg2LxJB=jM)r3QFrPvLjq70pN&M^qpKhtgF7QB$+ZMWXXskeA8R*5NRA@qXp$>M}vh0bt`aJ`IZiHNBy)=XtuPv(z|<OPloSk?enr7tKnr%#GLFU*QZ+%3k1%?0JJW`7ss+%k%b#$fta!W7M_2G1RuG7fjH2&_|nJJCFaCGF{8|DO<Y~!@JKnAsup$5D1$&i&iTy?c|UWQfAqHn+aU7@z8*xvTMV?{sSo!SthmJ3%+CFa#M8+TtZqO^2WK54gQ1R^p1t`xnJo;snnRw-S)eXw~<Tn7u_nH!Q@)J{!cUFjpK`Qm9e1JV;%P&+O^P%hVDOx&%$#CQpUxPbGZ@maC#=!x!UhNAHW77N2-~3#^#(!V=P%XiA9di*PcV!ScerGn1UJF*IzaRx(a9>UeIKp^`j)_cnEhGh2UHZ;C(vfpHfoQrcxFaX><-T#=0%fhKy5|Y2#<Ila<6Ebw&K=)9UlVAmv+lpE?|cIzw_Cv!kP?W<gd&Q*>}$tDz&o+d_+#=}7ad&A0=Q%&D;Yn>j~7SHFi&FG&Dg-D1Q0l(TESv9^%JH>eLQdlh=luM&GDFj33A^^#!P+!mxqu+#}<V|^;~)y4+K85F};E+>lMo=wPlOgRCh*9CdEC3yPnVlQI8D#4uTn$Hjl@8w?6$PznZQ6;59e)AQg`rK8f$nHANU}MR%*X<+55?zqpxE(N>-8U~@-^C%H+0ldRl-><j3#@UkQAhy$+02hS?#y6lle3Tsa#eE}eNJu3g>^!}-79-IjgWAn`2=SIwnBZ(=x3AXv)`JD{nw?0LaBe2|HX5xIqwaIUbBEjXY2~_&)G5UQ*lf+X(aE6QA-^Ap|?yD_bZrwRE!?eB5KI~L;Skn?em$J*R<nC@Z^f+f;*U9g6#3;f|>lVenNT5^o*qGp!;I8NDzzx-2C*!VbX!uZB<UHi)=FWdx*O)Ij#Cg^r}q!RO>UuwuzdC`qB4xnM{Ze50JQ!Sj4qXL8724-1aWpxJ^ugZ~}h3p^zYG`C?h^|B*bZf`>$9zktrrF^QZfT(r~*5E=`6mx2FRHD85CY*q}%I7R!3MFq!+02Xt<T11RWSUOQG7o-}Y3XErzZxuQusJwdF9XLW-d?9aK3)3__INed{Bswbr7SKHjbP@#qF|Y^?5md<2Qf6xM0oh_~C0^iz6@3Bs@$J?yozZFTsz(=(Ph_zt;?dt#8Bn0WW_NK(p?*Yeg_dj^s@*twdFuCis(_`+2wfVF2c?t#$NI)dAdpW1-G8pXo%Mh#ml5=W(A;S-A{5M}iS*tPuonvTMHJQz>4G7x`7pa)$@h=7){E;%qQnRc+oxB?q$&z;&XV%#oiA~io)I6qpgTGK*z4jtWBXV2>GD`ZN-lAzNZ3;2R(x8`;zsJgBHk{248xXF5c@(Am2mPU8M6>q3j4n&9{1P6MQ`j)XQd93)ABffCJE?VLx=&z2@?B%Yt3R2-q589uIAiA5MBIN5XA%1t!!HztK&-Hh5%7%@<@`qeJ;Ci?Or>eq;D~5{SnsMNqAlZuPSd>FX~0qpcs1Jh!gv(CS<!4E+{=H?0zi!)NxgKPwA^)QX=Gz_e}707o5zv@tFSW5ERt9bOj+FW`>J`)JI%C@T1?Rtp>ASlo{Bp*#PBtBI`yFy9K`Lu_YCfkQ?^mwOF9{4X%FJMQwA);lPmtMO&1bXz797_aLF<8wyc{Sp5V_rCg%@=D7K6J-ARwRoF{0pFaeQ4K-KGMT3g8CSxcRqGt2R#aJe~6jv&te-4xuoO`=5olR`sGM(7tit(thKD-sizrO7BzUxbT3>q_?MulvTKuppU0o#rZgYUya3+wG;KXm(uUdthrhN(ooERzbLEcn`owkK9#VVk0R@mx<dewKV%hL6jYM$*$l>>UtAV>Ka+uvb-VXmDv*mf2~Jf~S7k$BYi+BYzU&*nL{g(j`7S$dETw`_P203DJxy1fJtz>;F}Qop?mdQjp?oA)Hsto=<)On(lPr%ofRC5F}?PTyghqmn%2CgI*2#n*~PhEj@N?!5+Tdi;tiZs^2IQJ+~&wlHm8K?}v`4Zke^L@_n!XQJUK{_;R=ad3aFt02COb4`XNv=z}W*F9@UMIbBRU!7j`bxbzsNF;<&)*<h;hPK+CN<{zMe4GF@3f#fG6g?79|aB}UxSM5{Imk|E5Qb)CN%VEi)Le`i~MvfCkYDyP@g5P?qmy;BxehJK3@D#?36<Cf$WmtavJib^maZ?+?!`H7wCEeLt)jlR4Z=n-!vSe@6{RdXj&`-?)I!pRsWM$}xl+9QnO@wC7m{MTdg2wasOvs0sQt$1aokv%@9+ZTDZTy!P2fu)rDoIGSi#1vssj~TnY6_~aGz7KrhF$hRoJ=M;*C7`8AjjmHJb*xPXr_k8c=4;2>>HX#c7P$e_v<)_t;9ud8Z?q#D~X|3Gf6!pMCR|t*7oK)bq}wSXUNQqMj3-l;tld3TIM1k>Z>=4(><fKy&QgZtRuLpoIK~_Sm6+{S$UME-#gWW=h>_8$PH=G<-uoz^1z*nDTka(B&T>S+%@8O=X+_Tc^Cn3C%ZpF3?c}*73ArG7b$Lc3M<Kf?5JRKhThs6e(V)`;T8n-WU;!D)T2(*f92Bzf%B0;!;th%8g1z~0AMroJ97O6dM2OMBp#?pLCxa_gD)x@|Lc=Dk+IuiW(9qtba0`FsO)fPSWL!G-*~1&4{s<}U0N3xBq+Vp{D6qmtj-mkOK6hRbM8mPykP&RrA%Kkzi1|!^Vy5!R`K2HqlV&<zI1H9@UKs#N9nr1N><n!tC>9l+-m}r|E88<9u6OP{7fCabk%w2e!;0a$Xq4gu=~*;W1ap97PsJ)TGUZil}1c4?#k=3P!ayeUi38>0FUn}n{B6J`WK24afWVYl;`mcm|~+5L`g0|hBBP0M_KJ#_=xcuz2*jq;l{vSkVNx;WmccU9h4pWThZpmP8)|cO}-!j9v2N(vhu-$%3>uXfE+EwQEKj8++o@`4yOAgJpGDKzuZ@+>BM6MI)CgT8b@4Wvp!pt`;YKsk1~+bEPT}9>d5Y_dUvO~uH;21U&wx@DP?E{&YF@*8TVz59s77-IumkSY&5J7@k_69c6`t$^|{cjeO=W8itu==kSJUn8GddmQ|?+#!jFMJn;9B~wacWyYsWUaANs%ahY9eeN8*O({d9NgRHE<%#i&}yT!rw3FE$5e2de^B<Qv}b79$B#E9^#s9HQC9jHbS49Z^pajv7fGV(3d8s-a(;2=Z|V!=*f?Jr=B=F3~Ag3Rtx+W5ES!s~Z;VFg`nG?~9L_+%^NJe#pPIpZ+Vcm|S{r4+wXE;fyffQ7>rYZA%L@_Eu879DdDd$;8?h6-O;s1*Wx0e@T9_J-Wd7{feNc)H4<%LIRxwSGm-*DJ7Qs@-7Oj0WG-VCTzfBml{J2+|xqSd(u$O8kQ}1Pua`G=&p*W&VOQp?botys1xtr&DEMj8n^6$N*`R$kl^Zm<7C+0%t<6jcCG<(@?tQLavO>xkZjY)yrquLGkh_g(w%5liH8ph1AxT`ZHz$>FvIdPc2RX0lQqSfcUU-WLP~~-JN5~R+Jj>riNNYWHTsdYMBaHiui5P0#eQ5c*y-h%x%YSh?nuzP_X1Jkkqt~Gtj+orCy<$BcVTC0j@I5T8A)#GY_r8#tD%wGB}`9UbR$cW1(+)qU#Zystu#a>g~q@AYm~-6`+p`&q*%5G57HbW3ot)4T|CYG+g6`&T;hthzuV%2pqGPf;FcRj4^oGE6T`|tEIgPIeEzzExu0^>H0<>j_=`|=NXAgHdoKEKpOwVTRpHL#=20g4sZr`QFveeVf(m$NkE)$0;9m02Ew;Tq0*$q*M{G`%_kbd?DiRn0Ro{rCA;_X6{Jd{px_jW9<0<^qr9@;>iW~aL8?*5W`k90*>$@P&Tz--qhISJv@!bn`zH=Oav5i>u5RMT~Tan88WWJl>04^>ki+LhOV2d-umT)r6b<6V{KI#~EmDQ4@`v$xKu!3}%>axA$fA3k*vXOQ=@W*~zvAK5Np*kKd$@!&53kj$}m3k7y2l21b7fJd9Ys-Pp1Q6h2!SP?cBX1~R0~)Qa1S=H87BwbjZzsEe2CXazX0UYYfWV)m^_E*vVz2+mp`z83V&0a|_|n_PzgzJ(T4qKBRgSMCV?8=(;J8&$Ph?gh%yTKh&Zqq1+vDGLFO8zHEnI&6`Kv|<NtHdGUXV0D50*+0A)KmY?vFDrqj0?7PZl+8+xC?qdYvOEvwN##`1LYQ<~c-1X)iVXE(^J55Whc}APC=<kSU6Le8UFH#`c8~n!1qfhxctBHRc-$Xd0pAJc2qf{<{#O@Drh6guH)g-meAlN6a~?U<}j&9xFr+B-6}V^h)_;lKD?*wWrgPI>uc(0sX9;ZjK2LDSX5$GVB*VP8Cwr^q<(~ieVarn+H%Yx3$siKKVYFI-nsHUGJ%X?f~JJomh0}(P+e!K-Or*f+LX&EQoDyTg$U;bh={xk2^HhO=5UKmtZ(CRD<Vj#GQByIR88n;s7T8ihmD7IlmH&-)aeyoB~=QZ2#UmX^h}$EvL(xfs=Nhp@+dHh5wK@qN4ZdJJ&CX#awgYI>p+p8>ME7<_L_+)y~@%3vafKQ^XDVzv-I<25E@1kU<x_c?pZ=*}nbe+;aT4Y`X+Eet@P7nb)-*2h@EvZN^^fqr7IDRPdT_5eq;oT<7V6`}@yvZXdwq8aB+npOu@y02V$TA$<{?k1lO#OtWplRe#u`n!KL>Y!)SZ#`2V3mvh=v&P6$a^_Y&}k*9z}KQQK)!H?_Op;}-v&ABQHOK=w@=)Cse2`)0N`_y|x$g=m;z}E>Hs|hzt!OlMAQ!dXH`Z${QA3PR3)%^Ih^B^XVZsDZrKygncJeX=zHDKV665kLe8vPLb1|{6cHka`@BjPzH^?z2v+6@W~xMbodqKnCUiO_5|H2*c7f%IWA%%+TfyrRUuaNd<TKoTdB0@}=7KH$W*`{l!fiROiWKjv*6Wty7r5u83Cm<i*<HQ}RZnK0JPLMpz`EkEE3*gWh`AABcA`Zs&rl`=k6l@v{CtE9|GKR44T1MU)(zI#F4o14o=sEfA$KR_-i^yTJ6EL3mv1CteED)*@9e}Pg)aY}D(v0fS5MYsu$S=1APu-k&s<o4YKm3*2v`+{Fuwz~&BCvLtUEwJ+Jy8Jul!f*`34H8*=F&RQ_<eTQ|qMQ8T#6A<4nBJJ8IWdpVjXXj)KNh4Jyy5!(?dAkSz3-tpstwVjSQoIoN?rIz{f4YbFnSJ$dIhqjtw>v4J%%Fp^9Y<JmS+)v1=gbnR={|?C|jzQ8Z|Jlf1dl^s}c|M+(yRl2?6wv$N8)B9>MOWPxOd3!s6I?x?)8?%i+CJq>7^eEivI8mfFS1wWh`vN!K~`AiQAcJUmTs%I}#W6B@S$IqQ9z+lBhC_dh?vP6DFMGiO!k*iFWXiU=tFjy!z6>tUFxr5m{=J0R}<@wC-?JG_g<>g3k~ixdmdO_w4jywM<3fK2!lssk^_+}bh}XI?BO;WZY$bv)zNx*G^5@EFMU^nO^}wC%e-iefd~49Qw=V)qO$pNq!37FzJS;=?2y7bz5Rp=6plqYlVA*MKa@;U|G=5oE}2eAc4f*;^qR=B(T#!|UVO5ESso)gQ+bdK@#AKDiv;8D+&EW>nSooVeUsiqnsw#K5f;Voyp^aRnyco-VU08SjOFD|AE1Ez^DH$FDG&(@WS5aN;VSm;0EmhII2xIExw|=U_~D10fmgtW?g-X2EyTery3ynivKIr|en3o}#<kY~RQ*XCMr^UzwPF7P8x%k2S`c)b?<aV=l;(YsNGKH$i#=Y^i5RI2SRREGb9s`xw*9&+sd45BV!MY1-9IiyY{;0fdLlP`-1T%_0StLikKMo_J_n{lrvid{$*xCb6kxjP}ln+;Wk5VHCWQ2O%@9<c9s;nBx(7hhmuZ;q*JP)0qz(Y=ZhdUt`6#c_q$fh0#hKab!sD+MBHH-}pZZI6mc2-CrFlx~5xDiOlS~2OIbl4hC_cnR`mTyD6R@OAX`=gO&_d$$D$HK69u-3F{lUC`QJT>PINS^FH;}ie*7@VgR}kDVRHRsTY|+q5I02`bZLsortFp2%{Pz>ooM<IO0WL^~#2>B9KoD54*qdS3{#f-KUK6%k*{N8FxEKciU|VYNE&L@6;Lv&WhK^Fl@Z+LL1hgJNtA<WVaV{PVNl+(gK!Gpv$*QdIX{`7Hia(BC_NKfRnmeSTh(`5{MyfI$q&fOlP&rlCe)AD!D4Ioy9%2&j|t_Vu!Tn%zdmCGA)orp1Mi7Np&uzR6TmHPi#-~j)smzf&501R!^Fc3}}e9F^^RO5@8uzw6WgS<k*5E)ChyP>WIWuRX~d;klfm!>RytsD)sMd$|4vsJ$$@$k4NLv*kJrYepdF6e4-0je1{2XZQ<|Vor4!N@K$>P9b>do5E~|vLdP*c@-u=Ce*-hf<|B?}!k!3KzC44L)r3R@2n^$Wl+TJCKj@jgEiOeYEb)yX+R-&8n2HcDvJV{Av+FZvjXi3Zp!1J=bpzU<71n4Vpom^E<M|rYq#kAlK0HQJq0K?+jK|o&fYTNg$>q!MQY!K-F_;Ulg0hdrqZ{3R2bCZ;(2BRRKO46(d9sIrX0Tl-@FTUl{psG-jnwe=j;~WYNS4ftzVsEkS1@NX>#9L$=8xZsOA(Ose`P4!&U?I4^WjJB=qlE`N`JD2aVh|FoB94nb6LzEOwkKzD^E{u7h&vuAFc|nbbsj3)+m_-|DC=eUVF-|C9zRi)CJe=x1eD3^Sr6x33rkw(hvLVP*qcgv;O~;T$8C>>2sb6j&<QJ4opzWMWR%aijFY7P}HSKjBa!oOfcksxnvj1As!^4KH_<W<3?rvF;%#dNMimM{o90ES^u|7c6)AR)PqcY2x8$`YqGcPhm{5BMUQ}SN~qjK{i;=Oa&h+Jek&X>SPL3^X3}0y#<?`QKW1f5!Wilby~{6psY08We|T-^6R)Ji_d*YC2F#~Lj5{7%Ioon+b0l&}98Iz2sFnNoo(3yW>I{ML1_t*RyJ_=$CD$Zc_h@(~*&<%Fsv{Mz499Jw%;Tn;>e37gsIu1Zx)l!$#BLc5<>Y32XvBsGE5d_Y=yJ$1|AqT{X_l|y0?@x4#9yGC);0e`nXQ*H6S8IU?#Wrm!}jn_5+F_LQv}-;FHw@2xRkQ94FS>O5OXA^8+apz>^OobGZL@eiy;sJ<R@U5a8w9ouM=$E%$dv2RjD~%q-cx51Xnm*fB$UwZY|BeLBosQ0&OQKbr>N+nce85BcA}l36RUWN@x@sX{_5Vi=n+_87l$H-C0}rZal#O*B1?ajuO@HkDb29*idV0Gf^EwBZTXlOs@$AVUwshg&B`=qc@WB-dIpjmIy!vey%fv0b8+8PjrkG*7LI`UEAfsf+`gN`+zLyU*<}I8JaTv5i+Z7TXHvUazw;kf`Dptz{7xT;uT+c1qz?DH<z<7{<vt0Zy43$)eFE$pgo*(J-)YuW+ep#vQJpDfzsFHNdtI+`=jH~9U)48lBqu9Huo!KsKhp!8&P#Vi=vN6db2ma<p0%UAagPKe*9xO;Ae<Wbom#U0~Nd@q;~5a?N|;W88Mr4)ijzBB|OXyk5(%?hDtq=>jp3Aw?u|NFS-MBL%eX96shMKZ8&lbXEH271vjgge4kW9csEOo%|IgMN@N`C39vNajC(x3;gqsyCbo0omxP^JXT3o<+4mm(Ay?tg(&Wt~>Wl0T(ifo*1a3$XrTFnaxgAZdhpI!}=IMf!chIoOi;D*j^`i~YJ}v$z7vCQg0j8;svuia+k4eq+Q8uVq*_A|7$=wRr{M{aX2&I`&oV2_$SVXc6Ou=|TjfisSwX@egR&}5(8^dxq<lxyoiTCG3CfrpdCN}Nm9(DUnDGTwxSed5{YT*eD4vid$fijE@Gi9Z-eONOv`*Zu5#1X`S?iZAgQW3p|Hbe?5#bhSIYc#V^(Kvzx*~fMz@Q%-0_wRV|C!w$-`u6EKEnahL`Z(tkR(O9ff1Ra`{zi78BxdgGy51V_hsOdC6#x<hh)39%L?b(mbV-pGQv4r1mrBw#<)lEWh!0q?1!9BnRmkWHYns#sG>e_dQ8ZTHl#j(i&seQIwZ!AxEvZu^^vIZuG(7_mz~?4><tubE1B@ua?c%w<HMWv&b<U;q>*yKhKk#!fj-4)p0jG5Brb#9;DmchyBs&}NqOb!8ebT+M&ehqckTz5(*2`AMNvS>MEct7VOZ=o0VmkC*sz#Pdmfpkt<Vn4;zD*sltEHjA5FXzETK=V;_1L*nEb*oTq`eo=rbEnD#^Rqn%mIZIyA1)=|J=e+h<BqNC5x8$I4Hp}a>k9^z?l}>mvCh6!I!P2ZCga*)*NFO*{OJcz6Zxsiy_%$g(`ZZ?}NU8B;AMtFTNa*LJRTSp5{J^W`z$vdrD#@v0DGi9y@lk3Z*ThNwrT^9hg@hB39<!E#-NL`2bT?*!M2%;H1L?=PKTKmL8;`7^x|#bGC{!Q<qc`g!Y4Wbk@$r$UU3tM=E0sV@^TjvqD@1-3BCN{tQO8Sy8p6syTk{FOk^kQY*g|>bhs(u_>5V_dwP0NW<*j%t6x;kiQk}&nWn&s)cQ5le3cOKqJqbG(U)lHq{|+z53-}o7Iro^zcn$dRsCiiGsNF@SOw7Gy=+bBoITGH~y$9ij)%hiMK3zDVyuKFlUClLneHM9c<Ri3*WQefnViqA5+zb>ZYJdfM#tIwnu5@`hy?Jba$DCi>J?!8es?Fnw~;6{dugbQ{-wg%Ev*hNH}c1(|hdL=rA4EGiwsBv7gX&1Bg(j76%k3kJk4=*ecn*)K|hQ1gs))sWi0l+~YNs*WvH9*V2$Un;B2R3W8dE9jwNI(3-VN$jlbpfB%hld+tC@m7U>}Lhg655ZVn7DcHoW*(4=<x=!2QEfD?{*#M?_-S21NVpZYQq3x-?5jWHmnb}{anOq}Fbv?JPZ6!9aWy@u(#Y|Ug_uvtyIl`p-fWTsJiYANCeok9rTIYh45eaP5+P)dN;OV-bdJ@fJMUtL9rmt={(VlJd+<Qzq=59tmQ=hg0p%T<(OQFw)*ONwCXAidN{P6I&ks&*Xc_ZgnjXjqcrAcbsbbF~rSDdI}H@`E<gz@#dbu*_h1N{_W&Z}LtRrd%<t+`NABYzM6pr|C%4aGC<u0dow<NnjS%p@>>EzQSud>-!>YVxtvNFwR?As~`y1;#qR8nbG<Ip4RfgnfJ0{WL%US%2AI#zlq6A(MOe1M21D-qIceFph{=dLs%UNpcJW`m3I#cnM_KE3TAheD)<y(z#*#v#@=;HTPm9FSwi7U2PYXfIA9?ZB_q`(TEg=h>T5M{)G9wQR6t;0`fGp1}9F<U3$;stZ)irtK{hVNDN~0${uvBF9;a#x+BjaY*aK2r`Wms5YatM@|2P}G=#cMmIqu6uaa>7ml$k8iN(@7;|h0Pmd9o>|H|5xU0#C755=LF?V=a0chg;<NP=_?07I<ZIR>1)oFz^i=yOn>2k<cm@K7ne$AW8egRBx&7DT0_HjFqse-fM{;(~~$fgbZ63h^Svi?>4%P)m~;*!W*%Hm*o_xBpq~K`e3<r}3;NijxsWl?VlRvz0&}x06Jqp#?BJ9`Np}ool2j%adHo-tICnhvuMbS8p??i_t4Hs*OCr7FmJT-YhL5#a3p{Gs>nid3{qlCbX|vmWUC1^dyN^Z7?6$rCFj$Bi<&e>tc`}e>H9}Et-7_6Si3oe(SEp<;CP_T<^<!yb$8)UPv@#HZv_#(1_^4o!Q`o*-ShlW6j-v0I-(U>__?*Mlb02MoX4Sb+DrHN|rvejwK^h>k0i0bX22nG{h`Juu7Uy6Bi_kZzeLQZ1NJ{8`!ZeSX#OpN_hb)@vbc$cpieG<_`Ogf2B3A--)ZnfQWw``;(rt2)gMx4vgZ{20a3_6F&3w%Iu*xefTokqC<QL2Ct(dhJcwAaJ|FXW<<RN{VMRZqb<pR?wjtz6P*%?r2%}xg!t|!`;dk;)~}ra_(4`!$=?^3Tq*5=-CK1UQ?8{`vg#DBr?`K~OB@E764NX;={q~1LZ?5drTGSYHuj2uF&Krz?)<bDc)`z=uU|<AKG+d31(*T7{La4g@RCm-YNRVP*3>o27%|A>oF&=>ZWN#K@=l$!VPRo_OR-3~Nw&MYPdu76S)X5uM<%68c%Iy&owK!KdE)+F#a^xq^>vz%nKJZIe*7!a+QG}(ZUj{5Yf8Sg8lA|N>39HbR1a~t@d5wumbBiKv+1(s26O$atLQ#Mm)Vt5-nBh@Y^a;;`o8T$g~4_loqg<|Mjarq?KnMTw}o;2mLEJ-=uM?eQ^w&Yb7>Z9m$sXYAHVizsIk10=IYxrKCvZ4U_K5(4j+$hgv5O#iO#xMz+m@c_dy)u89Wz_Ho@29-|V)T$3|&v(GKM8<{cJgEI+ZR65O>!{)<v{&T#Uil>b`@1vv~Z>)q!qmyWlNtb{qWo2}Ca)k}zx`!(_bA<37Q(1Us+UH+jg$4lV(F_H2Qk5U7W>ty5B<;3=%fRd6AZ<LrKNMb<XR&P5pefg!=E#6oZWF~vC*B?u0S|Pap4Ir#x6RnQpQGg9lnpOtRC)fJg6^uxvvfnILBE(ZcZajfnYao@%9|b6nFe5i|QwBa>hWooP@9T}7bWp}63pUZnTYoBkcDwvBb89xz;U@+r?1qo(ngnomn|lL0K6s|V-10-@hxgia+)Ym%?XdQ`M3S^8!FX$k<K$erTlta;LW))%I4@vQLdXoD<9C!Wn`J08G0rn*`#A#UK0P97h>{CzBj&kR9N^W)y3gpwwV8CE*858knf1JIZGFZu`u)y~O?YVQ<cG2ZWXBEz70u1T0MNP{N`esm$c?u_K!jtZo7J0;g1lHC@UK(Z_Y|k!W!4Fx$d=Y(lTSqJ-DxUeR}nM!p?+f)K!Em9fEalm$|QH&nxeW#2Ol|R-_E!YVa{WBz)?UU$zd;CC%+R2RZ*v!`hTXFSoZkC2yd>)TY`d3di6x@PjF{}57430q9R?~!tIqaVvur5=73bv^STR`OGQMSz$Ul+GquL^f`=HawQAmcDx5X;NRn&6_N5CjAT9_jOca73s4!{ZVEdB9-CO*moXXd|XSuF9@RR--?m-L$MV~{qv9rVK2=6}@_JFWLJqcK=b|5ydd5|YY75JxKxZQJ|c**CQYw~n!G!#c5PWAjBBc!Jz+IR{XvrT^-CC3M8z{4?n|2^^tD0jqp2A$4syV+XeN<|JCQZ%oguwo`2>Nl80kz4R_IBjp1M`o#Wg_OD^_Lp~c^5Vg?IvWex4YKFh1!=@jx5q-6%AnLme!)1QXs6;rml%W)47qSn&&BH}R8-@4uafND@C_-it~8#jtK|6(3!jTdKnMaC1Y{9=Q+d38x3R(8yXSA5x~C9yEJlJW<sBp>Ldc0H;469s201o@+mj|YTJ;`kG#~PduA0;egQ-SoHzsO|Vs6yJfBPzNs?}+OJ1%Lf@TW@gQzGcgorz`G&KNETzq-&guwlT-ac4(&Q=$>B%i8vZZnqSENUjRFQUico`#hu)-SgO7Z*EVdn%FgDs9xpMKM&jkQ3L9d-SFfD%yH$6es;*q3In{8JHST}QL#|Mm7;;5?6G#MGq!CuRb)%4ULe+6lv@S@>XqnLL(fqr@e^qMt1<!K{$C9U@wkV$6GPql(X`sEEI0%hX>QS)1#+N}QzC>q21u8r_6tc@at@H(8qz(Sohy;a5TJh>$5MgNrC#YyU?Pli@+&E!?5ocIwrc2p#=EK&S<1ZfP4a}ke53)s?l?vRey+<&q7aG(j#)!UCpi*>gNQi+DDeB}=@RhdoOi>&SxaAsLHFX?v5(ewl`0Wot83|}P^4*10kTPZpVba=>zqcnI-QJ;a6Ptj6mGT&G3WbP6<#vi`f+zmsvv|R{4fqY+fF~P2Jv{ffKX8C>qURClb>Ym{K$|rexOz%qg10`F0F-TOPz+)4I%@9T3)WtE%Nt9rXaL_rm>}G2BDR~)_V?6gByP)jY}^UzdfE<$-Lx0MWt3wFyie~0o2WU$udb#cmdYmoo;(Hk?~2aBcHkc(VE+JyYC{uT=7aTsO-7YKj0o~!{vbv!u5Y^ex=X4+PVf~mB{NaiyzSni>JYrW#X2|w{iV~p5&IU8*}b>%VivT&ptR+wg@Q|A?f&RV}j8C?VuC<N*b}D*Bp+ERNi;N!Hsuaon*-_hj|@QA8^%|v<erFUMD?*$KZh1va}Ai`U8^(N~L&0Rx_|{VHaLLLpm*IBhdKjC+B@jQBGRNYLyv#&f;HBHAEr^WbtAhKKdT9+&Hm}zWh+CzZV_9I*?`7tWuLJmVc&n`KOYv6gIrR^#AtkV#q1JGRnOWsnrPp1lcgh|0n-*)wN{L4|(-375P;4S3-^Xf^n(m`s&tLwkjm&buzruak}5y{@peN^Bn#%Cd+6uU=xz;v$_tDtdAVL&l+i}LC}@bC@xpK?u&wPQRUTIG0vkS@J?KRM-O#EIO}v!T>wLkohp6JS+sL4k!JVI+n=>3fGb-E9Nx>x<X}n<=X^`Cr8z5pGli)DmJ@Nkv*@lfVo;B2yP{kU<(f|$fM<|)QRdSD!PT<}es3*M<W&zWM;aZg+#?(z<u8sNOk~J)Q<x4**%ztozzJYG{wvg|I0=a5Ux=xH455q5uq`wIbM(Z@VCwg;&<C@c|7#yuu}odo+9W^YTL+;U+;DcC=pD*;G<pEw3DpjLw#+@g;*Mw-C4OTc9p+bt*qT5(_^dY2r%vsWKHXv%IHF-O%{7K-S+gn{mO<xKEtuBpLE1swtq8vx5$O7}bb>sb;SFA9u=H+tspvkB1HKr6bI^;rZsP?!9s$Ip`DGUwTI;nc+L`n?%&I7XK&y|x=OY$+gOwGC!rYwI2yL%7;es#X-alJ2(*UPOXDd_{Ih?C7YL?pjf33qhZCr?dV&ZVM>Sg-mmexv}&azL_6YIzazTg08*~oyJECo^<e^=tnKeVmY>oJ(9uC+4gz`cXaaWF0~rh5BiZ8f}tg7I0=jd92y6}Y^D_s>#fN9NbeLjsC&h3__PnxqBW&<e4IK&g%g*JVC9xy2Je=Q}ayjv1*Y^<UVVuNF%;xjlKRvT)08xFX;OQe7PaI>;Ao%cvu7sU#Qj$eqC3Id`QGOo3k4#5`9Li<5{)e=B;h*;2qCP+OGJ>nqDN`LJqODL(_2tYn;kX0CqE-`a!X%?bhU?(2LQ!n&<bu=V71H?JOjY@qCXQ}-<2`aikWGyvVWTX!P?GZmSei>C$waKwrvKC6~^6$$>m_Zf!_o@Xor;t&<i-t-f73}_+f?xgGv{~ukb%+Zv*)H*bs>8v{<uI~mNsa>4>7tWm_IZAh(p38t4GL7b{sVFQv^{A6R(Zahe1&D7lg~TKPJ^#vfA}q+#50q2XT$3i`?RxoG$T)$7UD!Wv?td4UBj|N_YNp?FjLA_;i4hrU<$p)>??H`hlWJs1ZP!!+jQ?cS904i_qe*X~6JLTP=M3Y&y4%ZDnW1r}8dke=NHnsXC%>!v9P1%OzLe%1;i^Rx>FsF}rACOBx3Y-7Pm;WDx}!if#%DY{<npsXK}kuLSh3Eai$Ze1Cv&EJeh&vWy3hRyFwzii%g^^J78YIE1HOH|GP^cEvHe^omJJ`54K^!_bR@d-l4bRC@`*=dLGh3f%L!antE&fjWsI;|!2U9?Qa5ZK-dHR!41Q;O_3|w$CTiBn!n5%L6H^l_Nr34jsQlx^F2jv6ZER{{e~lUJ;X?gHA?y4s=Ibr@L8|@ZIhg54q5x+|NB$e*dC@N=ttM;U+D913pcswa&InNPxtjYR$~0ll4$aArk@h0mt>fxD=Vu8@ns8~6b|oeg(qmhky4S-9ic;w$T1~|+!|XJ!=N}5q@9r|-Yjkdy2ME^DGqqu!w#$}6DwVjlQ@9NK<I|?ecq6rwUSp?(qMdg#Q|ouPE+CIig$W0910#n^Hn1&cJBJ!ArtZckTbp9tM4m!xzF?h`N8l{HE_BB0Gc5k!8N0a&A%dK-y4%_{L*o?6d?)z-K_*jF1_0Vz5;fJ4P(K;B1@T=<<E?AhTg|oQ=P=l@%az!RATZ|NmrHt8VPkO&9h24YA3s5gk8abf386riRA%?UsIJ@4C!6#HopMW@_}21wvJe_}wTM04cyzgcSVO{e(lb5>Q|RTAQuHPSz}D9#h;zc~(k4mlg0T4zsc`PkJUg_PhyfV?EecfeD_w9!@DkKaBf_Yz^rKS=8W#)cbJ@MJMN3&<G$$O788Z<n1hw-}K=)auRrtYu;O5kK(hHZkAAP9h$X*NY{+6jDy<|x9g#)iUAL#n`3mbV-eUo>kj<PL5;3SxY&~ll<be1=ppe0}kbChu|3}APXvND&Sp~V?Z=WUGgs1%bJztJh58FLk8Lrfu$3qFNZJ+2$~qKBdeHBFPr7Uov(?QP6%>j|M}+NvUouvusa%<gS+zF<|RkaDdSxooaUy=+|219m6=b_1)XV~Z&FYz5e{guf<t+1wL3|BsYV&_#FZIU2OlaQec7a=eGN%K0W~&n%{6g<6fB0gG6-3y%!)PDVCti@s8$Q#Bc<oWb8m?<feOt>&OMpEDH9O{G_lK#oagCB+CIM<40m*28n~WF3WRQ1JNWUIL*4e7`UtF{*pAB>wByAaIK*6G~stlZ>s%V}`XjAm4J?-sc`+hM*F;7B{#iC_4RwVHx|<t>%>TjvB>ff(it>)HJV5F<QrDQ1NX1+FnlA1|kAVn3X3Hc;FzjN)Fd)>&-WUKF63oXYU6YO}|6cdVcY%X2I-&vv^~0u9vb2?$u>J%473zcXQCFK|Bij(I%>`!n?ffg2mD;?iRcykEU<Jc%RdadM&8R>>~`fb)$@dYFNw`-)$B0+fEh<!rZ2SW?U;)0<=Et%P|ZgJdKP^P-y$V>{jA_gsu<qVS|%qY6k&b{|EL{%1pEnD#&{N3&9OBYp6Vlf01Yh7WV!P^dz)=HN8y7!1`VX`9{SMrk$q6ON-u;GDlQ%fK4ItjL!VV<%=yhmXhw|s|>Bl4zp%RbR6Hb$yc^fUWXs*vI4hrU5VRX)~)pi=8#WOGwT~kaPyZEgJbJg%k5m--1Wsn0L{6j6Jg~tG)`(t=K~k~dAx25f=J@ak^(^KS1R+Ofbiq|ZXte2kXZUKRw&fM>;(Zt)B<h*QlB4wFGz6psD*wv;%-HkD(d10qR$3}8Bx+&Q<zlr6MmvqvIRTk%r-AnW{jPTU$0v4k~<$E^D!xTXX>Cb{Uc=7MoHFP@Ywfy$fuq)BToVPYLSJ#^X5@k>Hd>Mh(Swb>eLgBIIBa~4iSWxacH&kCnQ9M0xiFez}d`ss!%b!U#W-ixX+R-y`S4=D94^GP`u1kdKhIB^M@^DOnBDyX$8J$+Rdr6iC&}|Tlbj$cll#44zZ;|WtnN>dau0z4W=&w8K_#hgjC#2oqIyVeoEl{jjLqHhtjW-kIBEQf$&Z_G<R51Z)O=I@c4iVw^(`S+WTBZ;NB1pqi1uQw?+n*5#F8j-!xkrv)T4oeA3917O*5uAcf?InJuN53&P%oN7w^zhZ&%cj{tnZrL&uED<6jap-}tA^AjGFBysURInzH=pcZe&8aTxJx4e*JGq$kD#yh)|09ogM6fdofl12u0TbO1;$t0+{hI1|&*Dg^u9i1IrC`t`R=A8$Q9P0s9)v8YK)A5+@-aNGxC=w|R=tHKI`EA7jGs=P*cQFeSeVOL|r4A>0UdOBZ8R;Bd?a&r7${)|2Zy_S+#ju}LecS=QYFgrV;PlEpYoL5}s!vWwA$;@%ox#SEkpK{FDWp(Ww@1QIlT%-mub*>BcDc<#05$vP#BjI6Xh$h7xHZZ?nQQ-&mZA<KdKzopunQlt<y_ryW37bjJf4+o+R&UP*%XO;<D{L)xX;AnA4%+3t7@PHWEr&NeaYimjUj{xx5B}b0QBoZqD|b^=xR%yKUr>8lXGj7{5Vuc>cTQv4DE%B@}6jzrmW*%2Y2C|TDqiU6wzXqnQ)!fnX4B1al`)z?)$KA5+!}SVt>iZHiK_2B310TRl{h>eMieNlRrrd63^a&)W0<4ErLbDVt}fs<Zs`pzY>G~mVCeGNpL^25sSY@OrZj_M@vyy=)UPK{iflSe2Tp>!w%Um>3PmBMRgeQ{Bh&Ovt`1Jd*aos7FdYQ97llcZc!|&Rt7mhY9uOYys7uGeqc-r_O|;*SaD;F<r*j&j@hZz2W9l^00~@itT(}{ei(G2cz;bS7O#t7>)j85rZLd8HD=iZY|z3Dh9X-G#*B2AFR*Q3JQeOS$0RoYcpPLnmTAS2Shj^t=0^Tmfvf=mh~RJTw>+M#Ia%jPMpzu`OW}HqI57$SnbanrCw0i!G@3=5!Va}7^qc*YP+S9xh9|rs@*Bf@iZA1Ja0%lrUKG6=Q)|^*xd8%>*2Yp}YmTccdcD{U62B^B)ys>`onlf1XQ45vXlvJ$g*WJm8ZSPraWNojb<~U#KPXL?u0;)$8;y$MY!yQ$$Sm8W1Az4ru_snv#P;N4YE8W$X<XD@%d7uCVG=R|$)S+J^LqI0N}bAWd`%_DyuSTU)06anue!mjgy`KqQa&m`lJC{a(GzM;<mfEHy6@RfRTTI(4U5btH9iabD=KnOLqGz4e>lPweZ%o%{=?ww;H*ihUItyfv~?BrRFEVZdUz(Ogo`SG%xsmvs+~N<crSxlN!SPTqmv;0Vhifr6~uM|K@+vF0hU)`{L?F#Dv*;RMjY$CdHhG(l6)AN;U9qWrUzAWatjKfo>7CnJ~~Ei-nd>oVXE)NH=OMSi^>Jy4AzR7pJn2@Po+Wte-^r|?+lE;2H9kpyFCxp)nDa)TtL>$ME7o+ChLQ$CyfNQ?ir8wQ_#BO6vkT5TZjm=-zvO0+#hXUzh?gCnu4d05ucV#H{Kodf3q(-BO)eeRnxB47_fD$xzc5<`jHqq8q;r$4j7%gGbRLhNXK1W3oQXIyKtBwNDZS(Wr~9E$I9)JaM)qS>I7hrvSqWa8!)tqkhAKCCNSlU^UN5ws{sAKq|+b|h#sol?ct-&xXjh8cDi|$b-#R+fYNpHBttog9@Dv(zmtm`e51z#ljjd#pMW@i$t2?T{ArVMYbse@?)R<X5vKyzO`0`5Mm!^uvr|IKP^^<WE-*`}lRrV4_w1YX$oGz|1-0NL%eeZty4LWrXj*2?6ua2~@^Ev8cJLLFvmzweTW@o!C$WAHv#zK92USiBH&xrf4}7h<3&IJ9C1&ut+#M;`nAenI5Np#(AY6`wuzx`1T;)<k9yAD#t!gJb8}v%(+-*gTAZWkmEz9(<R7ZU!R~01UiY4!HIi0rnP(Js>IDL=k4I?SXjKUwnwfkiRex;{x7~v^cv=ilboDto=AqOdJ=7#rFbW45k77eGo6Jbi+`Y*<>D`aqzX~@;dxRApOFp(M^nyIRU?g+(cXjhKAAM;P4<N(w>qJOeln2u!o5XW9Ir2s_hcKzR!iVD5<z_Zv;QGB^ovoUGU?{?Eo+CFfJUO}#qGw#S)<v_#6V3)yJPiu0mtmIzg<B#bty;<Wag`cfaPVl_?BUALh94jX_j0{XP0%xZ+si^XgWtNaDrJOf#nxB-$z6$!Q-B&@>gHJ(pL7?w&pIfNt(!O1U6xH@5`~EBCVQ_t(alWs6;o7-_cQ_y0K=X)*O<$9gfxVXZFEv?VDwqot$8z^P3~!v1qI#30+5N_L3N_N(0paVJccJCNv!6ff(gCWU0R&%OI%bBgjBiFN?V3fsb(>`0N_z!Bs<EJhG!L0tG4e^7tCGWaep-HVC^$9KyAlVpVtgO<^`BV@(nJ;FG_|qJ4Whfh%&d}MA__nO)KSj_cNIpWqx}^^PvPUc<iFl!rNH+eY?ZHZPoMXJq&Er0CI~U1oeXXb{0)$=t$fxNRjfiUVn@{!sQZUH#nqct8g7!o(@9eA5G3EiVRs-C$%bb+K$VmddAc$9<N0pC-2t2x#hQ7SPXl#TvEqM2mb@Dnq+mO`O5f$7;fnvXS85I{)^`^-M8F~&*3ZLrtH6>@Mz_>rcV!0&H!m6^+dp-rjlpvJePF=7Dc7=z8jfyn5Uqq_2^yHt;C|`5PH<+CM!af6#1w2CVY?l30v^1i{;2jF3Bh57QF_!6==g9^A`C{f0$;U8eUt3DE90rtYRZq8#<eDCuK9~Dr`yr(|M}9;OabvGr3k;<3$$ymkS5Es(tM9{Kgx6`mu`e;f7e3jI57Y%IFhX*>kP~4zTor&cxkg*O=O?NVgM_gZ>s?w|2lj6IjWO;P>7&92wGe~j9mb`=GU0>kc=44K^aej0F#7kC|Tf;)o6!r*mi^#8i~}J?N6Z6e>NDsE;_I6K^8eE_0;}lQGW=)uG-J*@h!jsj`1;qlIL7|kkRm>1tkdlpS#)$fhJT%QAmU3wM78g4H%jh8CU_xyM~`MIiru2h7)ukdTzwqb;b3=)<%5sZmHksvVo8}hne7We2#BD%LcDaX#jMV+O{24%<WD4vQmk%jvKVBqIk^U_P7sPsGS<HxQ~Em!&q@5Q9GaS{}P~Z7Ci3u&H9x%1Gjm+JE#`Lf`==bg8-0x@2TfU)FTX#jZ1%n8sMuIhuF>yLC2UHu|$ro$(pu=RwKu`VF4dpgAp*&(T}0!8nV$Ne=N>``*&W)S0v~~(_X+x=nP>Naw}&G<M0n4s{#y=<v1iGQ_a0POU325$~Bmw0JP=o5~3yx1Jg(q?o<r}$L#r&!*YYQU`IZ_pcQMM8B=gs%qK*%(X4<Zpn!=N!Zvchfg_cp+4AUfeiEe*KhAt`=xv#tMqApP`d?K6lxCsB2lCBDGxQ#e1S>n>WyWF`Mr<4X9NXk95_23r27inla@;>zzee=v4bXMb*ANdDiDq|5*9iWydt)N&^N9RhTG-^`BXhe1Sxqu}d*FGG`eH|4rLwi3qkXCC>W{I$A&$I)46Uy=20~Bl`Vg<{#5zST7>sPg|NGK(#H-bb(8(ci-XQmhfX}jD;HoT6&rq~-S;I~WJ9W`T#nnz(7*2oFwjcNB7Ng08`m;`XCk(9QpSz<uk#omN%989Z>4ylM$*0y7|Lxr4VITqYX}3JSG@}pG*3t1_9OEEch)c9)6R!EcU_Z)Wp`dN_H0ye8Nf1qt3I?xmZ9MHBlcdMxY+45b;8z&1qH=fzF~rGKnBqLE(Tp&PA{Hnp#A<eZD*+=NhIakNGOsB_dXPc(BPjZJ(GH$AtjVyIQl`Fuu%2BA&g(|EIg_Ukhzt4K0IJ$^*P=j0c{bHpazf7u3Q9ffc`p+cG9CSC6nMGIP%}dMx(yPe$R^Tu&=0K6K*pXX+L(A-VEGg`pV&0qv~f6aMEKG77yj33n8w<R+}HkH=@R*wXdXLkr6*5VRznOy{=yY(uZg=`Loc2^ZVT*np*{B419z8WU?@um^}njXktZ*+7l%dv4RQl8o>l1l@zp!a+#QPkzG|I3Jq4GB7b4H%CoqHGRAr{z;Xq$ln%Z^4dk0O@&I*}A#}N%C5^KfzL6M6dr&3V}f8_q%#TC1aCA0)dVMAO+{GLo&&Pb6ahG&EW^f`Td3FBdZQ9B~>Yi~;t;U5}N=6W6$|Lo+`T*T2#spQ$$3JttA`e}LiWT;3W4w{{Cll`qDzDtzKbrYzF6bb=S<^vb+>%ntPD3IwJs`9)<L5e1vXkfzJt0ZYyn-JbOMQDI!n{)5TaV0@W*xnewb7eQL#-SsW-pnmtIm#9Y6k=(uHJJBgdft;4?Sh7XP^aPBVHhep<~G<a4AN7Kb0CK?w58kU5O+{;MIddh_QyLeZn`?Gl}>JDij*N2)$Yxt6)BNyhC6KfQsbfnfcpAPv*armq%v|H`<sbR+MmxwCjq_-v}Qd_0e8@c__e0SCG9LNw1i}hG_PoH_tY(pF8(4+JS|<(fMhP<2x)q=_6Db!tc;p6#AxV3?nEmHB%4-=Y+YwaeR+F7H3Ks^D!NTOAoV0s|6NKTT`p%b?SAD`slF&VK}w>C{G)G4W|ee4blElU=MGNuO>ghxG)PWjh)N`-9;CZKIiU)Iir&t^$CWlNH>dcaDo)v=!V6y^U@)B@S0bRyzV)s_-Gop9KP(?T<&I-BoCuc%3fsfpA5*UX{P54tl<|2bqFSoKg5mZ;Tqi36JM*H>`)mh8P}PM_raJ2IX=D!YBjsvoU+}1URk8{GX!lR^r5w4xNgge0V1yXG{ml!Vp@^ZU0AcvG{Z_6L;_?2fl-Q)%fv*1D%pN>$;&@Ohn_d~cFOvc#jcEA3^*0k8%^VRe$_mX|Q#-66{{z)c(z{v^3T3Rzk%lKVA}NEk6KeI9jFZu{`smqnc+1rX5j~DYpqQ};H2{)#@N~O$fG=}@hSIz7s>^!n=ZL-=0{-0i2g<X;1LoP0J?{{jW83#EU!N#5<wrk9+QE!weDGSmGiRP&B9HS5be}Y3$$hYb62FGEUNj)E{mR72|2avaKzcG>KQA`?bzw;}aPTKy+<-(NTd;fSCl!<qGWwu+2egbj{<TBi5P*cxmDpM13a7x(>Kz}nQWVK=f!O{eZRBrr`TwVt!5v(A9w3m#YiD(Ae@+~{cpH_$>N5aPMVr~50ulX~IC{#YH-;JZ2Se`{r>ps06YPchZPeFXx>5gh3pV~v8Rq33_1Yq^Y=0E0XVe18s{=yhzkq*PAZ|^eO=!fKQ)MTk{{&L{Sy;t7sdf>Bb~X-l_h)MzXp^|C<TNdL&^1qQbb)XpnAu*=%M#JjnOKu6ZB`T-X@$uK=-<NbD(Ft&@b+!Q7NLOk;SgnH71I-AtpE@*X3VA@n$a44wWJJE^8xEK-t?ZOHs3aVj|WOz6#ul7UQ{jH9XP))>eR*O<HS?#+_<j{as3wf1uT8<t*KvE6HTTMc(vXEX<o&|M9$08Mt&Mfdj?VrB2?YWd4p90OS>oNR4zb!$d?+ZtA}_zoJ4llg0863?gvYaA#6aa$$fTjYbb23ij=`g??Mv3xW<}Utx+hs1Bvq3YM#aKkx9LiVIxr0f049&FN(*uG9Z-8vS!h7xf=6&`ScC*Q)EEvQIJStVr+)!xUvjx^~54iQ*Q@R*n$zWdguO5N<LLVB*688)1pXLd!W2>f1Er|*frtsLeWwxw@BM)k@fzL+zG5sP^J-&_OOS3hesO8#l3c)L-u4)mn4vrl;jwZcS_F*-cn~t8v>E)XEC%IGhGH6dw$chn$B$B=8v2Ckgc4|v1t(;LEpQ~ah&?tl607!@p^qyjGqFc@aYvF&kjd@U1^*9Wu>fU+XDV!0P5}&vCZ$jV?w|u*vhGMxvm07N5>U_tx~sbXCu-#f6k#>l9lkwL|up<(2Ew^!DuO^ZuGOEk)t-yEIFCxU?F_Fb=T;pwN3(v^MTZiVsR;|#{O`{-(61qSx|?)MKYTV;qaz_P>-|nDog7(Ql8o81vqRjq;Iu}y7*Xg17rtsn*gc4G#rl{Z4kB#DX+x{_&OfcQ?iwpD;0Y-;K<<Fh<`UTOmei4xohHIwb+mU5j2=BN6F$Gl0aM}nm>qOinr0U0L?K7^6DeC%}kkKv>Qc(>zVjBGyQ@<Ydcndxs{m6U4v_~aXEY#s-n#XXPVCg3A~#YF`t`6W$D`WZsYF3aZ!ldo=3@q9P9Ik!|P}l!D#tp8_4=336^&Ddf-{{jU(KSiX(I^TD=iVA>n6A2B4-AKj$zD`Z_5Xqk%U`y}N&b?PzYEF~mQ+vPHjjs~XdE5%jMr@|zE5&20EjuHdOaHVzg#Q_Zh-#ZN7!JBqUTvsFOJGH{3${D}FaUjN!#mU{^}0;}7fJ766+21Au{j-N-2mMG6e&8qC4Cc*WrZP#53DQk2jOd?4nMiTusDpIkrChj%}4>tWtW@cisF)x5*;?wc)-_eqI&jSdvYy5fPvY`O(9-0tDob5m>>Aug*@yGy;lVK1H8#als+Uhvi`{P~YVvMM6fs132<9T|r{ilx0=|685Z65Peu#o<sQe}_9sGAe5i?iA#!wfZ12RTqSkW-px&GaNfzN6D&@v&IRu?c9kYdzFIBq>XRH$i9k-|ed`lCOi{ezFGK6j}pzE#(_u@Bn@mQCAJw%Q)?B?)Vrl>Im=VY%X0ki}bXGKJHD%!pvWeGym%{7=T$}8p<Vh2<(%1i(Yl(907D&a80_ePNGelW{FSi9INKzFC!7QFdV5FkW8@VC#VtH<OyI6JPK?~$}x{bk;R8)qU>|UhW&ebpDlEfpw?H-WV{&JOuhsh%f7rG8z-+d<oW8$jw#g=l_nP3Fp*gR8^or>Y<maS;1o}&uytCcG$h^p=r2X9B(@39c9o==aqk+|`+rDTqUw}9pr!&B_9Ub6)1`v6)P-pQSOO|aHMU@waESSH)4#Sck&1AW|GFPWZC?g#t)vgF{W@ImOjTdAVvOvf0^B$(07gLf1lXTpXnE378ehxL9XBttt4>`f;|yoB?)$!#{B51mq^RRD1Y1{Wnhq<T{Yc+@D0^n^Wpd2zPA-a8WCiDwY~9oyId*Oe+Ak1r(HmO8<|?P1IQsc-2!WYv1H>=$#+l@Hy`c`2kY&4v@XG{JH|!p8h-R1gmq|BN#oO-A3S}ZY0$;1{4kO2Sa;&Iwv%pQ2xdF)s;w-=|fpgvrPZ6ncWQ8|rlJ!)7Nzm&PLBmg%@SWRvkmxhNQio-Rq}VzAT^=fp7~jT|d>eH>-mkM~b*)lc;u%Nq^i*Yl=0^6i&Mm7#F9VE|@q0zoIT224Ghi5PAJ?$*I9It0_<OWT1&U1Pk`6^?CH6e{JOvIM*2If@v0<HxR!Bm82?hiO`h^&C3O|lU7Xi=!uCSXOm&C4$G`da=8RXBCh>A*#Tm-Jg2eo&(HF_S=IhvK{@gB0>Wj>rKnizv6Kd@|_B!J*Hn}iso9kY!H3wF4pY99l-PHZfEH&y*V?~Whp`!|st#ILpf_*_far=|2cn;gS8!%3YoHF)9o``-ldDaf@3z{2Pu;$g!b8W42)%o{xme4`+OVCj38-g~jW31dVkKCJd#w1mrS%l5PARQQ!!e=@hf*CK^+uyIpVt@T<saDm2lcal^OkZhH;LxHgG2+SiOhly-jn#@s&_J$T26tb@@{>XVHCEvXMyilf9WoGNGDQO*l^u3;+loWr?ylZY98hSwa0B@7>nM!jx?8=O$SPLVoSX6gbk?+<V-hR^q?ZUaE^X2m==Xu4ELr&!V^>_K`uC*4Y125<B)6W#M$pr__gGF6ZPhc{@=U(;sQ*fU~L3#-C#H=r;sH)}DP|QP8WXNj|X$Eu~^9!V)kT<ivjBUc0$9NjE{44Jot4(^vsEn0ct~cZL?peK&xYYZBv0s)*&x;8dc=8}GStHGvaw5Z*H*A1%0WIPdkxj}p7<0MNyF8SweqJu={V*~XiY_71r3V3DA_cPmw<D<ct42P-R-iJK)hNJ9hmiKM@$)<=xmT5F49L>PZ(vZn3DzT&DLXS6HU?i&uXd_@V^)=Ef_uWA)$zTIrx3l7?TP4MTRAJvduOm0jH^k$FG>S)XjzbUE<EQr*qd=m3AGwV`T(czOz?1nBx05dp8S$sL1P%)Tt-XqDbY0IIAwxXsT-IO*+e9k>|a2h(F4bO&X!gL98aDqVu!-vA4CQiM47;q^Otn&VY0y<<4d^$(rz09^uDi&ZGSw{BdS9bx`api5#XsTepre3o=@EMZbpoa<z+-o>qiG;E9Xdz0ZBAaRt*wZPZR9x%;e4EbkQt`*~hI9gjmL=gSS3M#rsPzmYvWm2@a{7Q&iG3>K0M!M3=+JlKO0oE5Zke7wY+J@O=dis)pNS<0quggU&T{sC0JENlBzURgxK^8q)F12~iWIjN+Wv{dH{m8TnM}cNH*Xp%Ea|-~pE<B!H?_QC)FAJ-jHEiX5X!;#qKqFtxhvDlvO&t2@$*e+VwX9|!@hly_Q1(K*h-v#R~3Y!{~9;7^wtfrqU-0?n%rmJwoAONzrUTuy7h9oH(`+wz=GiZ3@9#m-xO)!;MDUxR*al5ZKg4mYyLQ{f5!3WN|WSXN&|hG>fM3<O)#Ck-Xh6^K%GMNV`G$&6q>@l#*|Q&-Er21YUEJOhsPc0yabZ(-UQKlERj;7$h#Tqa`1@JtWkNWl%#o}xwf@T%^?fj<i)e?eH9%X;GIcJFswIKIwFwP9Ud$5e@Gjq0=C{R<_guN|8kAdTRI)&ORo&oxqzSLarLV6$E~zZvTaIpF$@(23vUR3t}f6|K>j7yTA5#@<9N!Jb?5+%bNBEdkS<6LB3;DYD|<@)I}uS9cT)%#FPfL4KC>x$sx?$EnI=wtpTN|AmeT$JvSP1-kb4Bxd897!8y=vXg4;c2D|A)zN7laj4;yl#Nfe8fEm>_9EkcYDnm~x!qX>N@9899aavXXB>-3fZ%YOT+j?kw-D~>_ERm^ye)BfxQdgIzmoGpjr<dCUfJUoRF8nfw$ec=*nMlSt$NqsVUMH>O{X7)D9g-tf=XC_hr6Bf!Vfbf#xy>Oh4z4jEwaJ=H2Q#<f4N0JUmhVL{H<``LBFopk{(}R2h3OF-<2dIv7g@_0h|ux^>xWbbMbFI+_dv#NcHjJuOu}Dlx$O3?-Sgty8{fhO^uJD%$;55!f5<3&=G~}>Ka_r6z!SKuQc}Cu0KSaCzICmlU^jG)s$DkqFzIh8*fB!rB(#e^A5uFEMU$s6vXrM$AiwTWwWThW}aOiusvCcxxE6nwtCP2rvy}7LEaWR>SXO8B+FSAa*;4LOW8s+YEgG#qYcPTrc+Wjd(WcH;S9PQ8!o9$hQ9u)NnYj#0HD5~vc0DHVH#Ot)U9_$J9xGj4<OCRw|OFtw#N|^bU4u*WJdve4M4ze0j5_)am&E>R4N8(uV<10!o$|<1;jn(I<+W|d8il8cVt}X_E^m2?yr94P;xym=B@+L2d-I_#g%6jOVx`$H?blkmLk$K6L>VxLr-(7b-|QvPP<y>_u~?e9OK@wdQX(%-vb>i`d7$MN}Vs>dw;VScThSdK3X>&B%B@wHgpVme#3M$V_l?5g85{GtT4NIn}acAiTGQKoc#jKS2BItICL5<Ni;N<Z3Sl@Eex(hhi6y)^Y`7SH5Wl7l`Xw0{oi=6uq@NQd;3cuCT60^=xR}gbE|hLg41g&z|*a4im-96c~44E8I^Vbi%1J&U0hne0rWfi^jors8sVY)wNLjH4GS98pfE0Hc0m}aA$8j^;UY5n?F{hET!DaIgqL<a3YBk;;^EhO<9)bRkB%Bt6IXfY>SoEkApn`{qcXUeR^ufxVome7ZLolxj3sTH-<PyyTlDrOgNwJXs}euJwAd&y--L}Ebbe`qfNG!Ok4Q#9gmxGo9+`?eGNBz!E}dq<qQNV^5;{MSQlb+dQ#kljQB*fe(aj)(xWEXHOH#nWx>H|jM=Nm{B9S+wg;^0P$}Ca~)MEuF$A98TC%D}$AydV|MdfHvsPNiB3lFQaRP#L6?GHeSB8WTMcZQPSIPb;KRLV4Sz?2e_20~5YiFv~-<G+X#Q6n<VU<ZcKP|!x#M<5@SU3HQ2?x_#Le#Xf*=DmqBS1LWTtN+2*<dqrUt!WC21jVqFaZJUqKd$9rd1%j@qz;n^x`YDb!4gug-&Oynq}Qf@Rg%TvIti4w8`8+&YMAvzTEXZ)N8DPEW8HN<odb}~w_(S*pH2W@%qMBx5j41AVQVb0n%!GOe7rn1;7QXfqnEqGGltSTqX*r_6i?&Cs~@8pV0eXXQHw;kG7Bo`HDGwIGcXl5E&f(suPrJBSDN`A?Cor3#XjIn>C)Q=zbg&|xPcs~WN`2~(^3pB5Vxl!fJ`y)mtH(DOrrNQ))&7X^OKc=CVq`AxgscOZ7n>dV^&=XLuuhrrbynqjCsA!x?7W__t9X^)r0ZWFfpDk5P)Ys**5QNfAkpmf7~a5*>>~;{{@vuP6GWkww+)VgpPzrq@eo@$KDS2YTf!l_-Y?P`!7)5oNh0Q<~e5pOjNx%b`guCkV?|Xw+%fg)L~G^$*f4YbNQnYZ>-|6q#s?_j_p<;UWt(;B0S4P{v{H>g11y#S*0edQU#g4py8s<j?JUnUxEMxy)fHFk0r?PY4?Dt6p6eeu1!N51ye9BscDEJ7t1ug=^ggmmLM7x*^Vout|NKy)24AJXyAZio|%<<5wEI<JsQXh5;ai{Q!^MgGD9>e)bPkvLE(_>#8O5>7!#JAJ1UeQVEA_VwSZF=hWJ#;5bO?9l&yWrZuh7)_(SsZ^;`UK_B=cXc{`IUW2+YKK0*KA67s>7zw*i~i~N58knvAg#M6N<Pg!jvA48+3`3DWfLOfhWAsQRaK>wg&aqoOTu7hUEg@E>?lPHh8JjADU0fgLJvsI5_LKK!Jb-ejN726z!P>0(XGb_>%?GFOaopBO2%z^;B$wB>9s#hYUAJF6aZtKNQ7LBN60QWr6h=HZ_5?@OEfzGxZm))sjYVWyM;&;5$pyex=aY_=bQZ^)Z#J89i^hN@bd}XQrb3`_qy&64d$TvLl{h3qra0lPY&Bh{VbIs(oka=Do&;>uBz-uf`+IQXlaTJZvmX`RYiVV*jjq5+N<T?$WK_3Kx?9R0&DUq%IB`T(8%I%h->JetW!;(ETq{CKs;trGa6911-m^#kO1arevnu)BbvQ1M<=u!p49Pl)I+|-{T^nR0!vaq5BM=O9s5aI|UpgjBYxQuaDHh5hTBY=G8=2|~fz(_`5iaSs5Nxw`Q1#&gZC|8bu*?HfUDjO0^+}3A}hOv2Q4GfiA#R3WY&{>DR;zHGtSs3UaZtW)ag(1&+yM20t!gW07Tnuedv<&=f<dJze7g^=aUvTmmfenFjk&N6u*0=|rT27EH8__h4?YnZTGR1rxWv71=-AK4hfZc||Bwlya5;MR6;wp~CA%JAp^MS(jl1)?bL?v*m=D|#j9&Jh5r`~R1j)-(B$S7sO3tbxgh?R4peww9FKg21BGOPgkIf4-C5tth?3|Tp<Xtb;J1L$N8+9Ba#pH9>L&`k$79x@pX<YEGalfC>NgoO{~u01$^i!rrnpeVm#Ck6nK*J3Cz?!@REY<Fk2`fQvY{n5i&2`|<FHWwfU1KF0n+?Tl*LYAJc$2I$<4#JhlXrsc209M=p@pfPb+p?3)42tlAIq5~Jl1|L(pXS(JwBC4^sl6%snQk5~g%dCP+YwctY03>10QMQ?U}we&Qn`&;X-FJ44bXE{42@G|++4N{i{+tZES9`yEC#7JyUaGS;ft?Zpk4V+IYc3J!m-oy)_4|~EnBiY^aPU8BgsDc*M8NHW`L4U;W_t}=;KU0{X$E$Qz(iQtLJm#u(f-%V?j0A9R`X#&VU*RO86QngxSi@uGl?x_-lVHxjKpN|KNiVAjj6a+s1me0)9YHAY<eZJjIm!D|BvBJSR(v1*^%K>%&%%y5jJ2=3kU!Y}Ykd9xNz%C_(4w;JeG1ybnI&>3nxLlMR7ypx9QBWF;M9!Ly!VTw#%A(E0>yDIkDjD;EW=hbN5Xep82{UXh-dI{1}8?6(wsSPsmQVeR?shp3Yp+)YjwAd05wIi<otk<7d0BYYDcM0R}&jY+UGG#YDzcW8U!<hm4HZ)N%nBv8;AO6dem;Z+Lw58BzW8vkQOIi^GTlf%QK2WK7IF+b4s`*Qi^^b0VNDuyd!V=ZkoyXh~)utlpx-BrBFm-1a|Aj%us+-{Va=2i0`ET7ct)_*_$c~<s2sRT_$*-;1!mE<sZGu2%|T#@h};97Ew(9p8**^?fy3m-ea40y>O&riRZz2yB)?n}iTgl3KH@yDgzt!0GNVq&Kqk5jY$pF>lj5gA$`)=+mrV={CHIS$%G*S6eCRxM)?r>ACt^lMd&b8<Rk1gv?0Ne#VKDO8tiN`|@p3;!-AN&1<&B_JgGquNy4$W~<oF}Rgxg%D+qKUB^K;?d^hCjDL8@@xle-h;~!XlLRQnZ7;l_=vPxgIjjp>{NwfW37^9a8)*PaFL#)qM@%nx(H02Msy^y2BTCai4L;Q(1q>9)s$-(TdKO7;%<GbR9X$v%TnvhVXijoDw^H*&@|A64Cuh1dlE$tdu=&Az1dzbqU->@dRsBxd0bPG@xhl3UKek5tUG+9^IXZ$-*J^_HYwE&m)wgd;4$n<OOa(m>#;G)2#`I(O(sRT;_@*-Zn}w#$U9ne?1-{97u~G5AQ&_D8*F!@yfjrBCDA?51;zGS7l?<|$drpV<_!QvxTAa`jRE@uecBQ7(HCR`(%ki%qX4>;UWg#^%BZB=0yR^wduq9CytDQd`xtqT<EY9}m_^+5*n)!*ZEX|jf!lCV5!&prm16vPhSD6QH5X^7L-GeN10`{~6wO-^R*|zE_@U8f-jsOI)UD{uLNE-3UWE+ALQ3R?VB<)spOMZd8wZ$sL%XDsMk#X=;jx_%fM-rDhGwadNyIXrC49e<Pla+%pPHZ7*ZM?H(v&Cp>|gzFqzYI>Rt$utrTixzz(Zm}pdH)}^Jnp1U+{7P#tA6Cu?d=@w4wc*p~s<LRg#2}bs3lKQXdaa!O!l#XW^&}zK&k>n}HYz<V+RELb-|ika|sDtm;bekq!|D`MT7i81z0tM{?TGz4Jn$f`F;>KF}lr%UT-&iK9zP!H?0pj&o@m?5$`xI?Gnc2z}Q3NbvAV6DHsQa!6-bo)STGKdX=GWSHxU;JtJfv+(_)Qd;nXw&vmcEWwyU@3th8wt3+Qi(F5ScR)+K{|~(h|8_D-|BK6!x8mP5EtI!s<gpiM?+(Ru+i<MqZ(@4*$fJsImVHH}uGJQb7@12;rmwsa)L3yf&Z;D2VT+w7I$b$cWyeM~%(Gzd$j}BVqf6{oHLbyjji9G=>PBaQKiRk<(Yy@iQ<ZN~7zCBiAVdb)=uxePW<pHXPf$?ZJ|t!)J!3N+1^KH0Bn8l>i++V@SsdBXfVEaPl+549H{E{DswjIw4TwuuY-AO9dsT|ID0wp#TW!8CAQ<=Py)aypTf5DudkV)8?lRK)`Ma#M;siQVz0)>PIwwqTCF5i5>jwc}d$R+wm<7o8cS0~$Waf>wFMUF`F%-8Y_MkB(OQpnssA5C721r?wd?T`T&Qq^?+1u=)yLXJQCcQbnk_OCERn9=qdsW>e49wM@VEe=tM(_!Rg7md|Hb5?Nc}=}%ZR^cmh~3PkbKHReby7&b0{!xbcdV>kRCk9d?0bFoEtDLQIOTrHg{02$P%rTUoyF|l^#FZ|@<3a<{X*av&I+sAx|wgad;BZay|yJpaoT|#KvGnrEgqn-du96M5zXJgy(A3eLUV?Z*Ct3d^j2usJbc0mS5a9BK6UtW5R=HvKsg%dH%G6J(Rm8O0T3WQB;6~OBfo(+(Ftal^qjmmPo(nW)$Hf4$Md?U6MugBrPsqz-(_<|waQ!L2UlMOz^Dm6hl3l!I{Yn}(Vk2Hb4koiL<(%SNA7Hl84ZCVRigyx!+A1U>%xKOGI2ECVbaKT@2&q1z2mgh<j2LAUw|$|Se8n)%WA2)Xxwsn;_px?CdR1x&7#HE4e#^?3oFO{6|9}I&}-+6=rj`=7s8L^=NIc}FL`;Z8Z$E+M2gp+kBYq>rY|sA4Omm__%yAdq#m~Sk2yQFeO0)U=1R)Us+AeeQ2-}9haU+*_ALBLv*eAYT~OR3PjUye@u0ksMe%oIZw=5a8vD7APx3luyX&<mkiv2fss-&MAOHJRx(eQHJmeZ7-+24y$|<px3wjJ|iRIMZ0%ANs-89st^4BU&h_xnoKr?TbB5%tz`@a(w+$gtr%TT>?L`J<mZ5d~~J+`XJL;GW}08vax(tVdf^mCT9_20Qy2?Yi>I)lCxPmhcX#Y9Ki!HKEn*U=v_NAM8GZ$aLE0nX(Ljw<1TxnGirXV;lPIEBZszqGpG8)>w8NG<fMXy<CEluz!O-*uc8qZ7^n)pJN_oghS^$JY-v`*ZL!Q=Ofr4`IZV?>Qvc`6&tRonG~RoZN!3(Mo-d4z5Bm91&*AuK3G=a#E1I2SZj>f`J1E(pHb0{NTX0mViJ1Xr`(G39f6^$18y7C{6Q{_;xkp6sqa#)($P(NUj%5cL=0`TR@yo{-l6qOUkycC8)l9V7xcr(xD{O`gH1vG5Is!GgQD9EJm2SCmBSpl+_3(M$G^z09H9<h}l!V7I08l`VOJvGxjvVm_a$$nIIH|(4&tM;Cqk&w*{AMUlNn)wk>9WO3*R5NX8vg&EY!`l_f4UQ)y6C8HEsaZuY76pVyM+)Yzz&P5$Jk@JCci_53-7F0fextSaO3P%UrEoM%!GwVmSvP<@6In*+mHT{PDILZ&<BszF#`hD{TrgV6TLUGY;_)s`*9av!<xTUZGJBku;AY3q#>c7;qEYj#N1+%IiQO~TLO($TN76FrgVwlDtn?*Cj0><lrx#q_ScUCdpO=Ha#vO+<5|>VxyT1xl+Zr|N3^VEC?>eUESSO=_9IZ{Aq!7OE7&h%ZZkW23TXkEYC$aJ3cfxYGvYHIL9xL_K;#2~~iXWs7jVJbz790G!-o0399W@X#l{`R!GR3UrRu!{hR~8Ht9+&VZM9W4J^qMR&V|?moG;?B|4ST8ob8ewxpiC9N8^W+>YPo96;+`Zy@Iu}AsUjBP*f(-6=S0n#e2Gg_9b)iOv|L4<sWvXaei3P63xB|;fI@DCc}&#l2f+mP$G7-J6>tM;TCXUD~Ne44s!|4|ZmB&|y}v>}gTBD(W~l?k{lz0YKV!>}<cR(`@09s2g`r@7{#?j{31P4^NlbI&SmdfS>f3YB{;f;5CY!UGL43eJQSP$YbRZquW&FI@)$I~(D}B{8(mhw~mM1B_WTvgwxBMBu<`m|AC{8;Wto{O0ZWxm1A~6C9d<|8PtcSU^8A6v$zw_-a617%5#TQx_Wc?}?2b1t<I*6{9fyf6bZ>U~k}c7IudO^Jq?2z@ZvwZo5Q^4%FfLxJlDkYd-ICAZ0_NevCMb3mFJUZQf|K#VOt_Nzeg_v<qLs&uc~4M3c;V2XeaZ>NiQsCW7lDH`f2aN@^KSi)G!$Mbdf>s2}LG%$HOP+#Dq*yf8)Y8-Cycr;#?tYw|rgKODA04EIcCj$;U_y^wh-K)9H)k+7EZm9tM<f3{GpHG#C}ZqKPznv>8d`M*c#m1)H%vG{W}xiNcBN!{zD7qb9k6YJM~z#$?w2{25%z=}+&_B%Jwr2^9`&Y9jFG-TV)f+EUFT?cxGN#;GCY9@)X!PP>DnXNwS-HKqJ`TcGs*t!#B4vs6F1{rq3Z<+lF@9|AK_X*5FX>Wktq4{!sBJHLQ_{+1ws?Vt>z19uBDN2h1!)ADLCAG>LK4r-zJFrO~%z>UG1BB7kI_XWEEqrABHl@s%Nj8e>zU__$P4sfGO(rMy?V4A73^LC|aB%ykgd#V>|9vNy!SnhRe#K*1PWfulFrM+VpUB3Bw9JN{o*HhE=~Mt5<+4XJ)rCh|%Hr5EQqZ9l7Bb!l+==3an|)P7q{3Mj!Zk3^+c1YAE77Mpz~}**!hReleCBHNS6fbn&qQY+*VrPqI2}vaB7q}BeNR@_p{I482X_zpu9G_f>Q4X(#-m3fQ;W@({E0P&IKN}JozgK9qYTy<5zE?*#H@ml7846DJ9W3u@LQblQ)~?1ugwscbi1gIbQ!%8L`+{wzCll#lSvg5U9VXn_@U3M2gy6@<8j<bhscZ9zeLL@%!)&!qfe>{c`b1qUmS`e)aaU_KMnGzq3pPm4{X)^JHh=^@_;`gi~mc=V7Y|8GQ~kLVv>y<#ZdKGdNKHK^e-%GrGiP+jNG!Sze6M05_|7^N5)U+Coeduu?2$S>#x;U4Dd<7N1=(?tjpqSRNeFN??`Rsd_$}Eoo&*P^S~sf&ebng8gzN&rc|3|=A>*i$?<3vZ=c^lgy+YARBWK?B=s7TRoLCYahJZ-M(CVfRNm=$&bVvY7{n9++=o@~AB&K_V(A$)$phunU=0wW6mc@s>wKr(`d&-i<^sA>m9&uVk+XBD)U8!q={++30-JH=Ys))}G+=^p15!Lcqv+YNh;I`*3L6!Xihekx8a=(e>9eRY{+o_mKL7jgLYLL!n+iul^?|`fr$1~h;KXrF*}ljMIf!)xqX_N;Ufb!_v)VD~0g8o`I105cIOJlKU)EaH&hqRbWsHGyc?wXpsH=B6)^OatT0}lXCuZ8%|HVdWHh0UgbO7sA|JWcB*mIT>|2d+`0X^}Vo-%=g%;an&!nX|_?F^B}uR5XSl-a}+ZH^*brtW}2#tV)9RZtP+=WT&}uwlV)P~;r;n1^?K#P+LV`K6|CTZ}tfkpuS4*x;+i2TL>7CMu8>c*51t&kuevO?{}^W)Jefxab;DFq6!(Apo+HFKfqEdedA}h<ymcjqhUnx8fxeCl;qOv=4nCkT~iV&CBPoox`S#Wd@6|?exi;w+jEk-1$I7B83dp_5PGm0CUCrFh|CHZqHvWf0!*){O!ac&P!vW<>W#3?0j8oA>)?sMEG+4Y7dZ$w}Rb)DdOD77wz!<`pTRa!b7do8dQd)V9SI{^FSzQ%f1#+HyJnB@lngJJyHv?;QMe4GJvw@ex%ksfX0qQS$vPH<4NkGGVg-4*SPQYWW4H?7#*(@VLpK}ytuIT0YA^vFN_^Qzx94A*a<Y0V}u{*)K<?nmf8GW(1`!X(tl3U?!`rT&aomfVc+7O$dfeli)bXcHh-Oh%H?_?Fp{ek!3Fu#Eg@GjV9-Fz#+=unH>W@Z^xP%NSi{+Qeks)8Z2<VlD?<-bXdedq^XikyR$sR-*-0CGNfD818<8dWjQpq;Pj4IRbn&-WO30trDqmY;H?ZIHT8J9ePeIutCpsfp;B*etw2FnLnbAx?ack9P8If(h<Ts7^68_DLwc8@Sv}Bz4NVwrc!Km%}L>2X`gfE>d<*ca=v7$fR2wc=l&r7}+c@?6CFMYaSf}jgc9)zaq2`nYOg77#5UW_^HIJ@N!%ky8i*_RMa?=)(^7y6j-k+6_Z$4M8MNBY7M_8=d$C)Xtk6GO*UhLQWS_alibJDmV;lDlqVm8WJbpNv&>9m+Jue@Z$zW3v+DLhpg)*DoM<POuMSX!?EUyW@WK?zanp9-8%M?6<!$tZuw(7s$^|>3G%XrP!Kfr|(T7qK#pr8ij@(hU;(*R5ah49<yJ*tnoWg5WOpQ9c-RKG*a#{gxcI}OKB1C_R?^QKJ;wuO&Z0^P<(Qto|^>@H>JzK10}w^CF61pH<^s}AN3VMKbY~(J7{w_A4A8Wag5($Y5|2mQGa$Kd{UTvEPkrD(<K&cdPbqJ`^c1@i#)XD06S>^Q`gfPrSl$0eN)@mmZSZqPU2vEZWF5{+FEXF_iFwWxQ<Z?74*`9Z?5_lkfd(1U4!`5OLN~6Y!v9#=%*;CFK&DJvC1DT_ej~Qui6(_p%|3dj2xsU)~9fp@LQ*pE%*ye+V*2@N4&Hju$z`}Jc|o10vySEN=P}EJPEyVIdu9K`blllu*Uw4Qz4hzc1-<YAyWKq3JRLGHhwMEMO?L+V?Q_nSx)i>uG9x00vDDpY0vR(YtC0;1kcJG+}J?faFa&lPaXh2Uj()4NkRG$0C0V~1!e(lXOuEgk<_$dDA}7`=iVCt*D5dk<@o5sDqiDS5S>o(s$zDeGw(!Hdd#ID<0V?waD7o`sy!J@vckI1;1WRai^B|*G#gSwQ~ova2XxlLcYvZX@+?;c154-ZeW3ggb%Tr#BJAV{hOF|Tf?m}Fn~focv_6<95%nkRQYuhh&J{8`Mg(pDK3?KS?oT?~@UCkOAH2O=?r)i(u|P<Ds=k^Ky6?8qTEeX&$Az-`6Z<GJ21;hPb%;yz-ZQWo#iLuQ6eJCR=6yW=?tZ758{hyw3M00$3%Gf(#ctr0qUte6`6*B1f<)!ren7sN2YzA0=0v&#3)6N7#)GnBeeF+Wr{e<2OLQJBwV`GfoHhW8Pv+UZtF|(sKvR9#gUX43AlCy}IxQRXuFU-DUaeI|Qvubty^PI&5ogO34<fHdGJtB2b~64W8@iLt$E5Yd8U=cXdt#TLb;}L&TBA1$qXw@+Ow%OUEa=e#D)5+yNAV1srv;%L5f$C3lxza^tA`m^S|nP`(U|XfeH&8@pdUXst#El-Pw(z59q|kDFB$MaL^|)BO~H3GfWix@UV;&UHDraJ*%|bHYihnjUhd=aws$;{ffW!=mK&>2eEz#%QYMJuNo)a+^!rH(0|ZK86(++Vi}fh)-rhUuRbF9I4yzM|<*Ho?I>^MCyylHl8}J&@Q-u$jAL!@a*Zn37+S$iQrwTAxvpQrz(33ZRDkfXq{tUGfP079F*y`K++&w0Wj1#lWl$==&A_)>hk(*nsIE$ZSqOKdPYVCj?Ey&Z%{n2&+_LMHnF=v*StF4h-edB;30COd&(7GXEu{mu`oPtn@F-z&(5o^|L8!AZP%O?qUi?%y1iGM(G;&4e*Yp?XT4A-o6{Ii)y6TuxS<e&4NR7Ig-65su!SCAgu0P9G6K=b4pyIW1e5M55`^SLPsC>b59F(^g_Jk>*C>EOLI`1{GEJ=6?;u28XpT^s{cFuyq6219hh!A;0uX5GHd+$S?;)34^2G;+Hk#`M8wOAr+mb5&#`ST>{gcn_t$)_CilQmayjj_cvReKs7#bFD>1X~(_tG^#uHfVqI(JxcMFb5`-rYR8nUA7=-UuioVY_IK@SlnNyBUZjM{TvGa3Tra!4Og~ts{Y3rIU}lE=)Nb;8#8js_^5(w_*}(*Jsq*)Y+Nz*25ZO5RbNTc!)C^&e_{9$LZm`aN<+`$G%2FKeE>;{teUx2LMCNQPm`tE>?a_2>iZ7xRUg649;V^dny?VE8drSHD7483!7pt}hfLi%m1U6U`YTut^-#CFutpv>R<2-)NaX|B}r3(3K!Kk31qTd2L#vgbd(L$YJmhizMAx%J*JSxIQIn38U-Nkui?)<l*PHdje`HF6eMxqQghJe>#neI?KbJuj>J@QlB96e)#7gKQ(N*8r_kDi*0Dv9zcmQc$Dk0)0{)}y8xCxNfTkuhi`ff5c_Bk@hQGzxL5j8*`V=|>E$NZqD@h9BAT30<qc$3&V42>mCB(ZK4`W#Tw}!BQ^k!}69?P|6wol@i_EbwqKnf)u>MXmhZDBys;!IDWN^-EFtmRK;wX^R;_w7pf}KkZC+#?|4tp!^M04i$gwfX#_nPtJW*)-b>J8VNT{P4KYPP)6D=WfU2BsR4e-$h#qh!JYq7C!j<!%P3{p9ZfA_(!Bwp)AL8|G@0E2TeoR*U36=JgTO8Z`MMp2wnwDOn3}L(9k4WVIOja6hL+SVP6fVV{qA(}fp}|tBL4!#pJ6YL0w)@q(gAV?>qe<LScC|d?YMiDe(8p~c@}tTgIgIDM1jj+9Oia5BfJ|(%H{<ig(u%$e(B2$#AH$taAKm&IHm{!C1mZ-C!?5@c36!H&t{>_rS7pY7AQAAleZV!FFm-rb|Bhd*pZEc;)0mmuat?!vE}}<4GpBz(;FrO^ge||0Mgj{U#J=k74M%auXd5#|M;V4=PfGVi^DTA9vuj;{G1#GS`c0|!cRS9WIK*)<+AnXHw>CE&p1c-!Z*WmNoNc%5&Bz8?_|)hX?vq4u^)`gTf9M8l6p6jOeQ=97p=~QUMQIz&3BKn;;Y~^33*)n25AQw9x!9?^qtb<;NNfv`3rK~l`~IRA%Y!eSJ$_^pKC|uj+&4|NdTL15&Q}$+Rt{*wPS|J+O4w~{?x$DE+Z}|OKokHj8`*L>RC-X!B=v8(od<F%v#3tg)<>+%+yEQlfmS?JgI2;LIy~8#KEc5o3a`)c1Qc>KdExad%Uy`W{^4D`r`Oq<aq@SA9odHJ553c%BAAFsDOJ}JOXxWV1OGOi5fXJZKSKDVLoK#dS9h^A&1K;-3Dz(<{f}6R2UT%egP0TZ63s~&rV)VK5Uq&h8pMI_c9SC|ucr%RDVjZw<aNv0fOI29UthYc#mD$EaM`pkGP14%!p9v3?{htH{O1efNG%Tf81nW|+A)(F>qrz2qstwovc{X7RyQ=A_HHhptj*$ts1JV}7&NaT-A}zb>k27Fog5ph-r<1I#K;v-nXmkQ7&#Wc&{QK~k;8I5Nifb@wD>M1;Sm!JgC2}svT=2gSn&krP!1bNR3ZD#IogkN;o7i)@r*E>!{DajqJc3G$Fv!o#M_$vePuwL#Ny2Ac~vIY7mD0+bEPq6LU_fkGI3;SgTv`NVn^b_xfIS!h*p~~>W2<i0gxKcqt4`PzgpQ>_N5Wb?N4|G6%7$`Tq)y_mVXs9*A2wYi_AI`X5Sjujd0ahNR@V}du<6l056YZM<;qvP@7qewbaRwx`NE@$YQk^DJyYtivkI?G^aB0Tcp)h&zIz0ph4e057WH9Q#hN~Irbhp8eUlw(2KlCrgi$Uhdfpt>a&5^O|z)MTr#5HUt)PJ`R2BUVh+#-JkT;BHsO+Cap#+Z3U*OKASG*gHbPpVbl;r-5Ht4)ieJ&3V>quiSbOC(&Nx|tRIre?ZnPyM@sqSV4uX4Of9Mz1^%+G71=ZnKNV~=Ip*iFMaA>Roh-SMgn`*l<qb+t$99jw6x6OXNwyMPoOrKDPJGsw@CQvN#!dV-8mP*~8;}iT7u%XgtdEg7t59$QNxkTABihJCJ$6YP69!u$!u=x|jIJz9RwDO^CbR#*2JyU*)p;i_=Ol|c*V1kgTb=~R=$!P5&!W>f;tGS?X!>1Tcg8}FC;i}`aSv2FzLYRH$4bO{yaR~}$v*HQpA@e08$}#zqLyKsoL)uE&<e86~pII!NQ&;jH747EyOO+t!zsE0AwNLoTU+P0+us2l-OEnAPaSr<3K&AGS1@c$-pni}vL7Y>qKRUVMdPxA2Dr{wPSHXU^4eYa(&8$*4D9!Bp2SEBlZ$mxyIuYtP1K@AZzqqf^IVhuw$`RSl-V{<pw&b(WcH}Br{uY)CG1$a%Zhd!prY(3nAh!#l8_norn+wWH?r;|K!C)t-oWdmpaJlFxsfz2#)Wmj~!aD=}{?LbP5^Hs(bVn}AZ+tWF=n5-wV97*jsR-=B8&0aQCgw(=8w@JS#js)Btz(?dX!9TGbXYc)&i|DnGA7Cxr#-HR*dhH!za%18aPpSC08FQ$<4goUV)CEDAz}EBa>LHVY~b9mm8l({Y(0wZ-p&XR>VqB2%CIb?(6kSet;Hslcjc7wy_{;2No%uYRg_+*k2xrEv3!z(g%VgS&WW^hN`y+E)C3_!syFqN00}|Nt_6(K{Lj(`_;Z<-iHExqULYgenb~Y>G6KcPOr-e>;RAL`3#&*mKjHkh9$slE2GhU7UgEjh^lzW#!E_=QI@d8zh1w9p3RBl{CUCQMIh{DKdr#}1OzY3RS!`|SPrrU;m!_S`kz@1}VSgLyi@P+~>S&GI50|-6cE6^%Za=MsiaJO?+$r3Fl+}i@LX`G4*->xTZ?UZ$o~uOpzmJv`vO(-|*~B3cEn&mv<OJ88>kpOVwSPade4^tH+_KE)|L!W3i8U=4&bEXi0uB26CW=6vWo}B^e8B&wxMoqbQnTU!OivjG8Gf97`nqz^5#hAu%Y4u5zJSv!o2BeSXy9E2eZ<G+w57JkhtdtM8OQW*kyYZd&2(P8OF|n0wSqm@%-zv0sb(?LMoqdL6E~RwzQ=oaZ|jha<qmKXdgj;3HT}4_vN){5%pqOZ6>^-K)fC&GN{5e!qQG)Y;{%zoTCRr(`^)ldZC7!Y=d@-ovjvQ)<0S%zIzRgfQqC@3r9;LUl^>yqA5HnXD(#X$i<WihWmC6cVK*%QMwJWWOMv*0>hFDwH-CN~U;kClXAHv^4u$)lGSchpF%L$iqY7@-oq0gHt3=73^C%-t>DM8n9G20R`xaL7ZR<fR_5kImQjuf$$Wl`w?VjnrxY~IDHqM=cWVj3Dzo&3}xT~_r6;8f!;A_^vBXhnLPkA*PhID@tuo}F}{GuC$rN5kkT<fVFWJ=Cv;TDt+9BHkI28*}!V=<n-FcMf2G#qxd!Z}H=?;vr*{CLPa{)4Zn#{iRM&8Zg6)Q>(IJ$=dcCZ|47MdyE9^Zsldl^CLflCLu&U+3Ijc_K)6Cl$(4=<BOZeU7~cIYP6~fXo0zmoxS$=aLipfid5|QQK1H4v?VO`|y>+CCKtdH4aAfVyfwI=bp(csFxWq%9n!gP0-G&J04L*FgVO(w>$QuWg56VDOGh;pZ7-otl8H#>x#DbEMy+0F@HA=^K|)Xq3}4&ULZ=#OFIA}R<;#bR_xM_oZ4pM1RdC;fhjA3<sq8e98MN-`x%uoCf4ec)j=buYfCzGMoU`J%1VLnPUkk`S;javiYz|A-a6r${zEq1PHO$IX*5d`Cz4P=0)JNULy`>_gC7=Eu)1Fas^Bg=!-P8;h!YFKX!W!+6~(j*XF#jf_-qQiP*2OV=D`@y?Qq`<P_dRb3^yNj<jyra<3wk8!$A1+P&-|T(7gH8)F+nhV~`~fZUMuNISCD}w``}O(^G+`e1nJ_5{r5bFgYR!zxz4L&w8goJGpJ+8-d_AbZtI#;>4C%Ebz8uL;);srT^TCUvc#z{O=*AIPH%a#R+U*jZO1JLf>l9D2<9<;=hE&ZglsM@pCe`nv1-Tr-)LO7iU#7_A&W~e3S-A<mWMqLySSG{;gv-=X1OHvPSOzbi$Y;zt#5+G68MOMkbZ{qOWFhM{wcPOE@rQ`v|s+3v$>`5(&4UTPZF8R7xD-FA!MEIJD}+->>?*0)V`69&DBlT+m8vITX7Ot$F+f9&D@!z6Vka<0641?<40Ckcd(>h%+Z5W0RFLF1Z9Cq+}0Lp#RdorTHtNrfu3_!1)_Lze<qywrEdHL25k|amD-Z-4f7X;X@2VSu<Gxu949gB&(0%MR>B=X%Iv_K;{5d?Sy}pMQO=aco#1s<Fw~YwW()66E2O-+VjNiyKH=<voV<3&?0dUu|_f#tXguc5`Q%EmWa%WI;a^__Pj{e8s$5=oY4`p93Q<Bg|dN-ypT^*bd!2?<2}n9)fb=aS^F*m;E2jh)Va1F&D}ajb=|Zkh#_)K*qOsUqoUEAb82YV7Svr06(B<Z;fXNEPX$n|2gcI^&k1GDXacfvMuS(1xM_R{VgMV6Ers$BuW2dLGxT+_H8u2o3lZ&sKRBoOSFIU&$s%rywz{fb5;=uJvX)sIBAau9Gb)B^NUL|{x`0FRML_jx9|1Zm^)degzJR%L%m@;h;sx*tEyMn~JI4D)yc^fwwW>#EBlG83;4l)VHJPu}XXUd|;8yx_06{N*RcMl#^rw;(PfPP7)k_bdgFp}r5`^{MUfhc#Wr&@wHjm|x%Zet`YgeYYxJ^w>Z=2{3766g)VGsQzb&%P}-D34H*Kv}BQ)o6K?X`;3{($tJ$QOIAo8u}@HFrfVecNrV8jo)~(jQ*a%4^|WY+kMP<^GrB2z+MjlR(Bx>br(us|GQz8r|vzSA-e{GlMp$yd6zp%vXk+xZ|;&s9GL*7dmljGLsG>EKH=Ct~L@J!G<G^5b%`sc6^-BIx`|0>^}CGXb13AM6>zjbmp}VLseth*tQARtfO#lkAKfxrazEPDv!{f2c``)mW79916mIHx252RH5p2v58nFDdMnR>3$leVBv3g$i36#%pr|!rf0_e@$~w}KxN->=v{SypC`Db8{>!NoxZ9h`W$!Pd>K)~0J{~Zpv4XNGrXp+-nXU|Z{byCKln{wQuITx@^2S=**d$n{=~xeOn?YAJ3sAhEQpm}O63Kpdqi?d%$y7fumbS40R}CW@;YnHPXK9KH>_Y8fc7f@jHu^3ePB|=l_}%`D1c$Sp=C;)3%1O#`50ZVR&Q1-0!V1|rec4@}Bt;HIQIL`t0~ie^+I@I96yFYrA}x`Dx{gv(_f?2G3(u8f_89?-aWb!HYq<3DglMQ}K=!8gR4pkP=sMxb$YO`#03f1$&JHl$9A$hzzi~A2V7vX8!N0g;cs+*82>K2e4{jGWO_Qrl+R1C^J-ua=NKAH1kEcM6<61vcXYW7G!TU&XzZ7q{pDzHzvH@&2R)2IKy<<$GYtP402(7vu))?Fn;!%L5*lvTIi~vGV5>~pnBrBP(FLDR$DE;GwNcd6VM5iBOkHu6>OkDu?h9!K)E&9E;NF6XZ-8VA~wZ`Pu5df3>*m0~82&^b>tgDhP+clJtJ{iupucMag#u5=E^hSr%7)=B%XDz6xod{MKmSL%Qu4C-Vb;pQrR~fRTZp-DzPxD<p;@mUclJk||eUb8b{*iD1WcET@eQ+rlhQ#*`!87;#MV4Bp;`+;RUn*5lNK<0;Ol6R^PxBWgy6?q&0SbmuP=xW@t(?in(KG&9tD^PutiWYDKVd0{5q1{4>e0<?sF9{e*_N^-Z?3LBm$xo`=@kf<B*0GF1g8+J6?l5az_}S_XMnH=r?5I<WGH<cAw0qp6BM-2wry27nuXvKJC|}-EXAh}Bx&~LWmvkLnTcw+Nh&@|^l5u1(c9dVVq7jNQeP%)M0@aTZ@9`u!+0j`Of4kBdFh{e=}K)#r%LeMy4s6O5~&?udBuRbAHS^Ai@=92*rH7oApS<ek4Lv+HOOE5-&y>t2kD{~zP#Hv(d8$RVh2cts42%n4!bv~Fct*(Jkm-1!uBvSu`rkT)5?4RAbM9%&Uw^3uCG`T%gxWUG4HMMHaQc+Mw{Og=EhNmuQRpigL@LOncBN|0*C3a0iUNoL}={Ot_}T%(-0is7V2&I1AvIYW6^v)8FW@Su_YL+lfKp9<4yGOnj(mxQ|w$EcD;Hv7}oe1Z*X>S69oixpAS8~$>$>w1cS*!OMMYv)gyu^5c&!1cBe-&fqD|nqWyuhgqC-{+b3ig!0VL~^`cSl_Rsu+Adb7~mp|h%rr%<$0?B@(7G(Ore*V;O+^Fle#eLz5kyeV*K3&d#@05Sz(Kj$Ca@W20e%ZA!t^Ul)dMeKcFM`~acJr-=TOc=EW+@ag4iqLVBR^{09YS?#X&9j4PL4`IbcAvFT34Dxr$$$m3zTt~jzNLsCwGvcqaQen)hp*=b0_ytF3dTZaLwk%LKRf3G))oIO%BJB!Es$w6CQNOy)FiiVHaWpN|Sq%_uz;K#V{{!cpsiI%67JJdc5x5gffrV*#|!?`R`6N_pq-Y0#pXBxdL85{dfRsLa*r-yas{UI6;|RB!WwqoH^e4*~q+YL&b`j%#)|g^q|m-5sukGX$-%ivW5!^NDi&~VDp)+d7!u@<I0SfCbl@4+0mu6_Ggnn$-CTVU-jGn(=gWalFsRS#|!jLpCvvrndIiMaG_IdHci_Cg8DX&dXV|$KPN`%SarMkRBj#z=!C~Z+r>*98$pCF5^XGAy%CpFvOU7-6_=L+A*{|H`U?3Z;kE?Vt0S(yTnC}~LeGMZGCbHmlk1B$sJ@R<n1)s;>mGsz27$b=h0$l8nvA1z51$7>Ei#%FvWoA@sJ`sU?|I-FsE(ue@IK#squN6F{){0CLf5z;uSw9G{wLW8#XLchA8y{imyM3EPgWqryy(UW1fhPMW#o@Hs|RYuT7nt8XwPB$A(ZOqZ7J=Bd4=|NAN~(kyhnA2Ii`1DXkwF74AVmIM)MmN?{}CLB@*~d<~zuPI5a}$3v_+BCb){Y<zDN|GGj)2<<H}+<GpGUEhv|gt7fOR!D9~+ne^SwV#)>>d+C<F@lssF`Vla@7LOkoG#^JEf{@-#;XqA05oc?$mbPvM;5hjHuhp!uXi!Rs@^{yk6rrw6t?n~;Yb55PGm_;E5YHMl{C5Y*_rUunUfy~z2^l93f^cKIbbV`cDtzLP@G#sdkiSBh6Y1bWw^ey&^6}Gx&i!7d0j(S^$Mg2r?L|56T#7o<2Ir!=d0~^+A1i8miTvs;gE5z&@oUKq(K}s=l_s}MA+M{2hp~_M`#~dl^NlaeFo<!}*5d<n1CRFt&)%1uo6p?^{mM84P*z9E9}Mzi*xs$8Wrp~Hg6f)OhQo4D`dE|4Qbd~3GlI!OsA(LmX4!fx*;1X*$PuNkpI)Cgl<M%Wub_qlJ-2Y4W=jhpok#p7*RLSe8^V3VatZB-4kTIaUoM%Z90cC=1}RzpXm_vWHAu!--Wia14ugFUCjtoUms5Q7YfS65L8=XSD5^3S&3Az+m%CIG<O^1Mbyug!vGDQczdMb+6=k>a$6@t<f(nGvq7`b{dat6}uwCt$>mSqEF<LZ8sVsp<3ua#5@9tt-?{f5+!-!K6uWE_30GvJN?aB7oB?Zzj+_JTXh1UuCMUZzJBor^SpzABXXf2oq<%`p|k^Jy(ca$oMW7}Zx&uDF`97iDI<$5m%QFf*}m7P2lIb?6KI?!`n%cnnQFrXLb=Qq6jwX_j-n`rinz?n5Ca#C!V$&Z*W4qHuWp4tM-{y~!&pzqF!vZOG>U;^;6=#Bd+2G~hO+~>kp?Z?`2f&BEk+u6G}$FX{?Z5I_W%19(p937?1VxZ_osm$16Z<~0}O-Zwk)!D4wcyR@(u)gD-TpXA9(hjpOlzrr4DvJW9rpMjQZrN6pj(*L>_Z~O;PI0A>;;^|nZj-HYepciV_w%u!Vmo_-hm$bIqO#d3n6iBI@Af4AAW9+BZ2hEc+yfw&;I}TdlBg&fG$on8jVpo%R=21I^vhwFpLcV>OI5>K{%ulfFc$wl<;XZS<FRDomdjEiJNd$^&YB>j>Vdp-ADukjSq*_4?78<Sf6-`%9V(VUb;~MJxYqig!Za?)648zM$U8mF9teBe?rmIZ6iw2K<+QY|v+cE+)T#}qp%2^x9Kl9^(L7*2#A&6z<ns_@mx9!#E243lidqm;wTsGD_miT_aw@R>eL(AS4rv3R9*<ZNH62O?KHTH`)5!;3S2Fh3Iu?HwC5xquE24VwBlxWE*WR}3Bw<=8EB%)d`-)7MmL<@-JA2d51siC}Z44(`aQIU{i313Z&vW0le_|RojFTG4(14#+Lrd0l$X`%noUAxdWed&j!hfW13A2XJ*jFx1ZmO`%?WenNLQ25!YrOEmn_a;&{bWWnx5BZi@{nSE-0&eLh)o4xa0p)fcEKcc5;o$n->=LUxgImaB-w1Rtb(8Ly)E)nf;QL18#jqe+*mLV)%W8LMSkORJjllL)Rd!=c}DiasDkvS$aw=ym4zeub2-EyUq}nY<RgxvB;rV}L{DP(m1{;p-#YaEEKSQo!u=jtrt+Cw?N``X2DsAmr`e*kpghtn7Rl)QGHCIa{wAt!;sa%$#98&eBFc_ZU}vQ@h3z^Hyqv;`=E|g?J$v+(^L&zdCl4R%qODn3i4L=d>5%1X<OebwLfDpI@BT&4(4~G_p=`yMhXw1q7QoI^i&A|i;zy2Da`77!BkR71Zu?1WZ~n6vy>9=RiD+gM>R30ziJrE5!r#{KMT(dq`TY?&9gLp`R!!sTU5f(0g;qRuWZ6J7ZOME3=<EqRJz#UFxq}H}{SDF*72-}AcB}OoG_$~(CwTX-NLnU*7+FMbCE#?Xhl?<h2&WaENzTWNO(RR3@tDe0)R0XGuxi3h@d+sY_{Q;;w&=A8BqgGFW@4=QO>1?3QI#l)8C^|RckNjjD4^c5F1`yRFZ!xzfN0TUk{)aist)SrcrfC>Q<-<}>gl%%>;~Cbg9?vo$%~=a>fHEtsc3OSd;FM(UoOE+Q)!Z?0iQ6`Pp83Tt3;|-e2a`axAB0pcp;Cmaoymt4LAsCTVrzGm$HEXI6=I2VmAQnuCqYrKNAO~oamZ`?xr7T?0$B>OF8HYJpB?&N=KE*17H>!8o1_38?1x<iGr*0Oeg_*Bm7SFk@BHG%rMnhqG3n&;a!g)RK>H`t%YQVvhCmm*Jrk@PB6^CPwUCnS5WvqvRjnEI(B)ibu;3fx(W)D@B}CgArhl0tY97_Qu8|ADXwEZD74cI{FaTJsdwoH!Xb+NO;vXz17wVTZJUKeTUNW}@P$I5CT8r%FO)Om7A42<GKujgQFM13Ps!z!V(X%-KN7TCsW2k1$?8o_D(?8ie1kH$p<vM(C<IB`j&*2#Q5M8z$cy42g(<&wfWBKRU+5ciw#!O7a?3y6>Gi@eqU{qKK|bHZA@2g*AC1Bu>$T$bU3})tiP*%-Z9!S#Kvxq{H7W2sZci7WgQ})W_0}#lI|cAZ+rS7HodvxCWY}pNaXSP($<6W7aYv26=JxCUN5#u_S%<n4yZ{l>canUIwD1pS7GAkVr+F-VE1++_Y)nT^rY6!iQfN97$7ClDg0FxSadq0CTQAJg$Xiq?;|er_01GF^DVmHh?`h$X+RYdX;M;FQ2R7AxLWreRk>s@pq8t--KWI+e-nScxLB)D}IC8hbe*7*T_x&FMsq!^oyp<WUIps{U2Bfa#CP!aTKULKsp1TJ@Vqrp`cUUrC(qq3@`*NYnHK21nN0vXJ`GYQ1tpBv)#J&;0Xj5Y0vG=74=R`=o&8rc~c9q@yKI&AM3u~9`P?0=iq8*Jvpk10P?L8>E=o?+FSxWRy4;!!b*Tr=5vSR73epyjI+{?q_^q~ZcUQT%1@t9KH-#TLl4ew{!Xffbj&Z_ziDb&-K?^g`3lscPjhF&OVAO*{UU{3>Ev*2Q<kUXYe^iFYq5*SbQR(Zwiu7qF8oX(aZPUVYrixzm-l8aOLBGeqyEKP5=orOyZ5Nj1~*dScKQSrHPNDe76Nbp!(YT#!UOEl%##2C=T+OnitSZu?OuT5-&S;shW=fbdbEK*@Kvjl=%vasChEr(xqiCYBg7{)JOkRxSYkvve9;*hfxhwo$b?^Cnz2|KCTVecKAI&?l8^8}Yp%drHlygF8c3XYiW(_+oV0~WO`gBcys3;1<*HcH9)KBMA1;sJHL>dhsrrdZe0+f9CU3x(M@I#B?kzQFe<^BD!;eEnfrbPhuo#mjx?wp2o+BK*C+ZW#yMp-uVvnTSv10h}<Xh5((XR3#=OTyE;c;B}#zu9!j|(E5>SAg}%eck48lkW@jQcKy=kZ86svy|$%ePra@l0-bG4EAAO7$qfYCULn-UwyH^xE|l?vWD!=m%Cr5}3`?_{D4nGJNsrMSDTNUWM6;-}eh?o!tOAp^7|GS0CY-K$A)(zN9+Vq2ovID}&4DSx*LPFFb_rB2PA#o%xw?rC#IS>IxVs4Q8LWJfljtDNl;Jek;>aqTvZ|qySU;!|zqy6TWF;Y<NDeJ&n^>A<=3O4RQGFu$&f$?7H%~E^hzFiA<mMlRtoP>Glp25<rTgynrhyrsy>YWH;L1(oFg5P`iT8{=M-YSLd@AJgBZ%j82kk)+RzEkucto@*Ahyw-tH7qmf9PhMY^A`e5_=JE(OVBs2M)7{V%8mJh?b?jugTVPA1TVS{<tTRMflv|2(4V~^$)&wn1gr6F#|Iot35H{={_Gwm+h5kG=2Vd(t}(|#ALo_;6arb7cn<n%9B~!cIM@1+iKhd$P+Qh|1ZX+Z3%rsRu({6KHxJAmJeWC30s8%;_`<JJe9fZswHGreCt3Xo(Vpfb!h&mU~Zeq=CBP{x<QCt$~AI1;NEm_cFtY%ou3V!YZCaYy#jJ{)j=c_Xkx88ub|vFL*}U#jag7<;{Pz^tLME~yVq+jDgSKT2nBzE4Goirw!0saY-~t+8cVVaQ^M2oA?TE79DiG#x|MQEz#p$F-lS7XT`<!`jv%0!{Y;J&+8SE_R!SX9eE-I(H(S}|+xiV}>toGk&~J#-M{D`tqDP~b&Jk%%DRX<Pk~%FvVT^*BUHC1g!jXS!!{SUIct(ZDHA}5u=qpmcPTNiR$Kl-7QBJ22j#Fk8Hr^ylDA#dXgcmV1c9akmBZjb?|BuHi4TynHj(SDk71~pe{=Ik(#rm`%qZK;dFwD1}ZL;YyH9BWwH2$G^hTOPht@rO*6R@Zeo=8hEGPw`!p%Q({<!m#tMf7s#*WLFkcJiDo4nG!uI)aIak%2bl;C<so{*v(@IA~d|P1&sgE3F}kAVrnJT^dvK<jLxCmlW?}St9m-NbM}GXNTGe&T0|NhW8a>cHPlMjUGh9jWHN>ui{Z*U`SA-QXm8m0kp>)^P0zv2BK>Hal-mTASW9JYC!atqKq5Nw%4;A6-%TTL1#y4=FOx})e)(D5mN4|!$k5Q_Uul1@^Q;f9>(+mJ6Rs=Vqc=6$$R#W0ID6n;EF*wGsgRX6Ho1mEy&D$HHNl5Z>u~bllLWb=Nl6rM?mc`z(gYgyjfNh3%H$!d%fa#fn<HW(#{DT{Y$#^|65j-T)r@X9A%OFgv$+|p#tA5&E=jn12)+{I=AOV4EFl>qqutnHdbV<up3+=*O7$NmRA77>9R(NU)tJ#PZ<4}nAfn4%qg1_p+v|_ve`ipU*vLHZJ<!CPhJ>VF$*2|!sC-2l@K*<uqVkZKg>TiNqFZrMTlbw-z&?k$odu~%YJSTbazyGO(r4LVLQM0r(V8hUyg9}{M?mES+w=3xOt=txf6{}12C3rQ-sv>wp@i0Z4I~tq+VSR$IQG&dhS}fQKH$^JN<l_k^$9r*?ajn_xv#msm1V)$!1-alTZ(--kTadlJnX&MKssL8MGU=n%s6PCwo@0F!Zp4`fN$Rc{B&_T+O#`-<&BArJJuSs<;@|k%LCP&#kveF8vlLhJ0C0DiB3jD>y_#{4!=8-Eo~A01uH|Q7iyJGttp2m(@KaybLuQ?SNEzCW$6vduYj?S}c98w$}nmaR?BBG;Bs_wZkq+A(y`6A4=TrBj5YBY=PwzS6@6aC?8!x%JCDy|1dLxA`Fx>y$d$$_p6i|>c-eVf5uB33pL$7^DV@4w$x4-q(tO*#0)Xo*+9@8lO)SZ6R%}XY&-IVa~yJgZY?0I<a>PAzBkyf3Ez0Yr&W0`oTz!=XI4igS_$w~FiAhT$6$ynk^99M92bCjX)M~qSa$S<haU0qi$2*;-Mk5lPZ{?|+_%8ea(G%P^t^*bcbsv!Ugf%Wmy=P5Xj3s*ux})^+V5EgM|AN@Bbf<I3U04*`j0WMXHcWQqH31&rvT};D3pp=irFq+cidiYZ@Ek>|3srFpkYU8SUMf*xQ7zLKYV!tUb7t~Z4+F{y5{|OOOTNw#NoztJ+yjTR`2p~)1nK2d-<MS?%*_q*<==cS!x1+V3sc6B?*PK0qE|>mWKCc=(iUjBkA%Cy_zRGS+tnz)s?<5626>ce-P@u(KMwbH?}!2v)STcd8!_SJ))lgjB@EHJ%YH4r&=7pD2_v2mmor7!T<kPX7K**p|Fyt3XME2w+%Fh<`CHtYY)Ij-&>5>@}rgsZJVIA>*$V^j*ZrRHP1o#VfmlOptc1*r(E-q@aXys-QImE3^^BE7f`*TPrvB<qt%>iM(kJ+z)bt>GOntTxVuC-zefe0xxQ=Ox8EbtKIG7oA@{8x@|4n}nbF;3?D|<9Ce8>T&ao)Xi;FYV*1Ik7?VhMU6wpZbVn)e8dB$Yo#OrG#a3v$M{-Fy$-YK;#2!yRuD8rpY*drF3V&XB!Hpy3&AM|0x4?}v)aFseMdn@8*7LNQV_8{rB1?=Tc98{}Q-mI^#^U*GgVQLl*t&(#A(2|;I<!*lunZVfjoHNoBgxABk?beGP1A}t|M8BJ4+D!O*eF|rYIBIL1$)oLOJBS@td-5L?tpq++mR`&8haZn-aWSu%4#Q}y>pQ93wena-2G@+Sy>`#&qrZ;jQR8+6a%gsp<68vrJ%8ww;C3tB^C8{4Nn4d3$zib6&GE$x$d%;|+6g1|H)-+YR{06C?$$9c1)mufBZTl?ps#hqf|u`pw^v`}b<jd3b~kcTQlsVV4KN>x(Y-F17+R!&sXNTZm0HnJbXlkt-S=OQzoqG{JoUrf6Fx+kMU4k#)`;du4z)u9WR{wD*LacC|Iga-Z6Z9>bBfX40i9`EM!BUb;!<osU1;;kxUMCDtEE5>#Ovv9BS-4uAs6u*PQa?GVdvc`IQ*PbVnK%pk=U3s5z9S?t$(kY9lYhlC_+IgfK907Kb=YzB~(|NyTpR$ncFmv?yF0HUxf-GRSwt{$g4*ysTe5hqiMB76TSv|=gEFyAQ66uioTzu8FEwN1GDezq4lsI?-<h{%-bWb4n#`jtBA%%1@10;X@~rgtHN#6N6&bVw2*R(>(2D(sP<O)@9~kToM)*Q+<8~+mj`p6n*5#xLE@_JKN3j_VYEz|=gI*v>7LCtMzM6SLxkdEr8BoCL&Mla;qWF-g(Wc+bCDDf;234~bMX0-5Z@wvu`4zu8y2=t22M>b>f#8(YDXDC4<F&0kLd>Q*Qmy~Xj2;JPK+6_Cpey|qs=jXVzV7PL~94!TMO6RkanxfQuZ7g3=t-To|9ut#!%`4UXe~?y6pd1clco+NsocM)!Byzh18P)az`E~0pxkcS`2o^OytFZyc=O2__CRIt}s8%xsn-rORjLbV;K_8ZpHfW3u1Al?8{ZxEg`Gn#uc^pg7Y{{D{^qTZi!H&{5j6erYA_*6~x;AZTyQx4hJJ*@&sPjL$p1R7i`n*mq$!u6rBH4=<f&TX6Mk7&$Y`$r?5QlPco`%yA^4g6^k?)E~X`RP<9C4_H_N(q2)K9K5}@rprRtzv?_3g*&xu-WAOG{nv|W}Pm5>sWD59+!q$N}?QY@!f$KpUBr;DYUDh|8jz5B@nC;TKc7Dhg-@moANA)rgtnu=-vnOGQ#*2iZJKC4mKJ2%u(|DPta0EpR8nnQkpXbs}UASisr45*dPDd3VJYq=Rfq*Y_K3p}euoXW|E&QQ`R8*nBDI*?qp&NEBl9F3Mjg+W{^S@UYo<mWc;KY~+gPl2)w!6gFMRbIR@Dj9;8m@tCwkBh8D>m=KEY6vushE0lw9<^G`)q*Bw4@4J4**Zt_LaFsCU5SiS+${Ut`l)njhPiKd|<%gQsD<DjFD(4tTM3wUB%m#?P<}c!TH!Po5W85_>R;;vkNmB3(<(Twe0n5!cqeyN2kSD9PVK{zDW6&y}3<eA+l#VF~g$xNJxgo20b(kf0Sd6VG&<)f+9o&1KlaFf$mDiG0_MI#>Ga!xSVn+XL2QA&Z48{TXa!^n6K()%rXWWs>vtGkmz(L+XvUQuPb6>?T#y8F^7YO2EC)18mqfZp>^+1uzv{d47oRnNBRhWp+-r_N`91=Ij<pf?a{@znw$W;-hicp=0zrX=gdh1``IgOlFo^~R0nI3q{pTuG@L5<jJF0ro0yxiZk9>~vPXT^s{`XRI@TYszI0nS6?q?6U$i(jOF!)Vo2CQ`SvsKakP3jjuT&&|P%j}%%pbK#>j@K4ab|flvRT0ar^AGcZgOCaNTHF?rATSs8f_ar|2iGuG~72}C(<p|OR;hJkI@=8At4&x4SdT^yzTEUs(6&Pj2Veioo{{b+-_q^P4ruS>gEws0NMIrVA@FZtMBTAS`jumWjg%`uJd|L6?%dqesz%?P9LbM00d`-HNWTpLAyG-BpY;8bj^yr4<n_=Vl{T&Ia$|4BrwL3&>bz&qe%U%LuC)E4+Cxxv!*~_2}S<7_LD%{F}|4y*hnfZ9)G8#_I7zcRWbSQ0#zZXz<iuz_L>Mvr5jg)mq+jj*PQrqO*-;{z@q$f3@Fmfr4cII9qh3}ivzz1^rPWVg28N(2wLrPzgWAVfQU1u7f4QYyG@eqy~Jo@KRz~uGFou+!`sx=dYPyI=QRuXd^X0%+j}y1(Q+V2H5_mw>^r4TGGE{<Z}lxAV8gaqIf52JjK}XQQGZ=A02R12KPm;YKyC+3&9$p8HctEBa(4fYJBriuwQLpf1m#E5XT%4O5R(IU*h^S!YI7~=1$@w?KO3)Zg^PD&y@HkL)TnkfW6NE?_#@ut_iHhsiDW^m5l9z?mn34hPKzD_4#KWGWu(xLD7I$zYO*LAS_)9Q*Z%0zgSDT$G6cR+g)o(oCm9M1`1bDo!mIm6h1VNpD0U8eTA(2s1akYy+#>kVvkh0ImYHAAW+Va01>TRo6M|AkXG&s7C7<r|#%?P(aKn47xU;$q+D{%RQ$NYjT8#$!D840lxJ9&<ikj<M5=f0%Bisx9jiVyeHFvsURf2EYAsn4%h&|&~8Q~oZt6oi31ZJ+-hlV6$WB+NVp9RS^gr}TwS+4oGS$kTBQ+R7#KD0~@+_96JdsxAmc4VCKz;z57YncPk>M`%J#>XJI$e+>kVCv0(@d-)2zSwq#Lq#m6P0C!s1YyD?Qn8CZm!y?{-sugxQ0C#tNcf%O8jkdCkEWFjhk72&zxJqe+8T4*W~&V`|DYjGKii0=*h>viB+E3`wJ)=r2QBW<gkB7r_9};T&F<r_5o-`GR{_ZO1@q;%L+fZKIC&aHS57&^p@3~#Or7L5KaT-cZyx`}<R>?RMt;920AV6~!U4SryNQSaeYwL^|Kn-n5t2CEF4pO3>oVF*k|D?d0_Jts39t<NHj+aWgu3zKd7#<IgW+U(9Obn_&(KL6ezhg?P4!~n_6^yq?z6cz+tU?#E;xxts9FtuvruUEG*G^y?*&>v@QP~OR(BF9Bmpo7w1iwsvQbMK$uZnoY^|zf_s$u`xRqRf#5do4``9~YL<&&`8RlOki3f5cX_l#RBkHD1HcJY&6nK`O=gB5Lp?Axcr#-dD(-fu4Rk9$wsYyfJgNk)o5J999n0=H#Vz7HAYBse61VNqCwkjX9gxQdPI#-1A$p?W%ZZwZh%c^OriE&rq6`Z!X6h5@9j>zKdn@L*J`WG+Q>Zd-j7iSA|lc0oNf%b+yvMQNpO|0R*KS|ag`*hsHi()i)hMEdp&Vku4nbWOLI0nD{1C)tgZ)PW33iDg3o5P^p77H7;p{tD=wDnHhBdW9MhKd!S^dwIZV(5Xzl5cj;j7v^mbu!rww6ZX`d^q2dE385Wu?Y-kWnob4iVk7KydQ_m{=@!fxxS8OVpFjp3-fg3qS}C2Sv@48KI3Bo)pbsTnJ`6?-C<0~wB}bwG<4)_5cuI-X+{}CNOcM)!8#+m1AnXZOxAL)k);5W#`V+@)2?+$RA_jf1FIyKUw-|p>F%w^kK6PD4s_Qjols1DNJ4(;>6y;W@n?5J8vdYEdK&LSkOBEbdmABCW<j%%n`X%Ti*JCB(OD5as>pruTuOC>2U@hN(x9=47LNNqks^Bp_|Pf0mio78DSm-rp(EW+&x}s*td;`n)%b0c;48vEto-9<5j!}}!Uq8i>I%h+hojD+;1y*ya*@o-`v_=N`GMzuz_Pv;H#{&Yd&dmp<&+igDj_W)v@*KQpUKprty^)o+*I-Ul$<LLeUZ=DoW`zJ>{H#`;(2gC6d_&l)scBQ;W|iHcW&7<CI!ihz<n~FdPs`@*2Jl4qC{Kf;i|%^r6*nn`g6C?nPj#6q;L+kC$Mv-40Bkz0;v%Ut%G}i(1>d{<6ppzF-ZdS4u^l8i5O_Fw@McTS5hnVz2j^Orqlwm&&4nu(r?-EcidY6gRzZQNPxG!Q7Tv>GoE>tqUc8H>IN{HS6!WE6e`a`#9JBW{EnyQg9Kk<dTzF(>E|~rPb~07>={clYuw^JFHa3(_oJjJ%f_=5OzFZQUBzQ9DUu?1Nzgh-U9rMEw$L*K)^k}1v3FO14cJLL|4{O5^5?dU^1fz04HdxkW=|s2k|ciM2P|*wry^EW;_qP7(S1?rEAeXo3ccUfs_gO7^GPRTB~afoW(1ap8f04RHD9gntJZl-v?0Z+Ta8=wq2?b-E6(9*>Mfu*i1ut^cJ{}70L&B(AWR!~t~~RE3h%K_z2asKiW9_}m=Csn5fodr)3}l45xrJiDf8DE&F3^@mggJx6C2*kbh8wWHCCn%<32)pT9NdJX^9vFWV+*rCa6aNP+33U;XcbVqfSU4Tbd608Q37uyHE3MU;}`E1i=0{8$E`3RYMdgi<K~6xz_&C9M4+X>!%T844xB+G{EwI?~G8(xFOS*lVL{__}Ce#<c|Z%$@I<sC^!!`SshPDDMa#hsQ@FA_>?83`;f*VL^i_|Pzf@=nvkc#jqW8Kc17p)^zmuKOX4Yb1E1saKdL0fH!dE&$zcMXEgU9x*1bK+VGH{?#z>OvU}`2Hgmjgf_}tn>5%bZ5I<An@PsRs5w`e#(uL0z;6U|@!z^aXol}}0ATO=bgZ)2*yilGpnc?-C=oJ%R^zCE_fJ^O7)M3QKD?t9DI%>`;H0alu@t00V3ds)2v4ZxcDFK=bZOh1tD9`b6``j&LlXULwn8%Jvf2h*52);y%T#IJEz9Z}aDU3%cO0JDb~IA{Y-e%gmY-trWz;3S^|_`!a#@~44>{opVC(sJ&E&t+CH{t`m+51LH=WCvKE_80H236Fn@YdQWP7WF+y>LMT*aD7d(x@4;5<BSnGqE?yy+Yk9t4^M}MP^C!IM4MK5$@-2#*Ufw>7jNoAB+&}lBBcm{t7tbsuZ>uSrQEKIg~b+7qkmW`CA)6*-^d$+?7j7SxZD2n72G`x!=C@{Z<3hi(RRc#2VFTOJ_gFP4!fqMDw3G1Ie~*eO+=|ML<_sKy@|B(L8<jtS>Q?Dgk>>C1<sPjW#AXr`WPN@Ay2s}ZN3|C_z*@Uodla9ICgo8BA(v&{*4Y?=_z{3b8x*SuyC?GqZ;Q3H+sp{%%R?jY)W$937<30OG`kk?CGMACYpYQ6Vs|h->t!-1NwRM`)Zy#(zc5x%Qj-~Pyk)&=W;AV3@q4pkghp&8`1o>!AGa<b}+;LkvP)Y#wF5?ajEe1T|b~)(X$X}crlB_<$}ao%K~H($VBxf)nbF*bV&vu-!sRhA1t2|aY%Ghqw^|m6va=8wS=2({-hTnO854p@oF|<aZS?{E1bWqXt{Mn44<GU{;Hn<5zxJc5Pw*#S_6U$yLAB{Afn(G5O}ti-P$g|LAxGvHG3Sn{1<Y9O$|cScfOX+#xMP$V2C&zmWqGX>nbK;AQ|SRZ%_(z3WuD%8o&UX&%7q*vi&?hkv<@X_cwmzAPI*nn_M{{-hPMsul(ej%SGZtJ$0awPH5{VxoX}us*SP*o;j3vUlZ-T$7h0ICQ4(R`zZw3h~EPINAjnR@d$Pc#IBW=Ddg@V0_5zkUcwyxpi`B4d~+I!KZY0!iRVWbe**bqAYs>e-TpPE{?7XSF3&zW23#teN^;JR=`tWBna*n!-f$`~vynyH4Oi!%sfFN2QFs*i8Pt8b7hveL><#}iI!o}m4z%MWiN@&Z>^=g1yL+d{dMKR0^G2Z&tBf|<-Oxwc*`Z_g0J6ToiSq+am@jLEb<9OmBVs-ikqz$QAS`}d55D#&Zexj11TtcY)T>+W<ah!%JhFW;_V0|Wck~kNQ5xC&+T}I64)4(80tSCGtmD{9aVXvXs#!=NOSdU(R=1?&6c6utuvj;l-W;h=Dq2gac5Q8$#es_sJ*th-MR@Ea!?7rx-0pF;W#)Qg4k(VTKR<O)RZ?IG1p6aJzXaN{j(8E<dUS)`-3M3!v_fS>ul7%(9F+vUGpz+L3!iW@S{QlCCsNDnj1u~saV#l3fKN$N)J%`qx0|xlKTG=lfFSv}j}7x<QqOEk5fEQH_-k*qspkI*CYq$&i0GIj9eR-LJ-HgGhFkwmM$ti9601H%&KIw|X6ao_hi{R#st+8rn~$>opZrtU`oe(+bu5D2cwdzI9Oq9?<I?G5fSkJz1B!vDHsiB@UnGoJae;YNNQ2bdDDtJCgzQSEkw#Igf$7RPYlsp29i2q5@+2kksQPtZ9&>wIaaT&G%}jxxXrMPO@nuH$TwTPz)}Te-G0jMlX)fv<Bw`jIRQdL7y#j8<SkX6!stOHYagc+>e{OPQl5QZMg&=t(_ymmeSedkj+tQRgDZc>&V85m_ZFo`aPv^6X(a7&i8$W?KRl7h1>V_=IuG$V$l|$f<hA|HjNSC_mq-S31E;Zb;R`6U}X|Pb1I%9y}+(ysj5<A$0$U2VZ5JCYicCfiX{8Z+?pAWH2d8*<<0iJ;yG($laMAY78Kb5qB)z!Pc&v+_kk|jPb^m`v%bDm26;K#_9uF;nfTHdVI<D={B@yh*P!d5_4NzhG7)K29<Z=NP!?OmF8{rTscDi61~0}!5ZF$1gDbZyp7urs4&zr)r%18M2#g6$CfM8@kmTF{s^#A4w_pTFlbtYw6>e<S$KzbVt=V=^yI44s<XBp*&kZXvKhT+C4c>Z$WwvT#zA%@J&6B$C(*Lu%;BbIiOMgB_N?JoKa=PWSh-r=`2(kNef8mFy6Oa@4%mI9;K=b(@@Vh=Fn~lEo%7_oOdoXV>Vcp#sJc{3-7oFCwzC@V^dMD;8{d31TM~-Ffm9_-q)j=SVk(KsnLW{G)qopJX{{DzixoiY;n_#%KbQj#q)eA<ClX1lF^1F&W-a`#EDrwh0qVy>Lwc*HcS;YAbr^U)~Oh*_{zmR9CT-Jr+(T6SA_IV@Bm@^1zRq?xVXI#9Bj|HFTEwaKd_aYj*I3UxL3$b6k1cn6P-{HpmUY*_085NiMK<xtY)Jvdl9EIxTC}m0x(IdAR_4<K3Q2lBO`&N=|+#|FtC0K)KFgb~w-Y#*aRK*XD7U8*;to9RO8w?|W>8UapE?RP7YiHPz)S?2+SrQPrggbZn8g3Evgi0($>Xl3<u|375Uyd&PBYT~}aPC3+udt7{R<w`W;GdODO@5UI1tp*wvLY1$C<SDGS*s|n;){d`aA{gnd8uQ!QtcOi`Jkg4NCjD+7)y84g_8s0Lw)9vg)f?DiB0lrnm5QcPJ((E^<!M_~BjwPw?8M_9Vk+!_^W`6!(Ox8juKb5L#n+NA^^(!9v?s?tPMeafZR8*iRST|CYYjz;oJ`H*I*xg7eWFUFx2)wK%s>CE|Cbv90c8MOnoY7fvr+)kV`C2T8P<$~XSB0EsOA>HA)Ohi|25W2OP4-ji%e&J^E1>&%?!%}m!P|SH^xpj)4glZk7TAdBhZ4i;jV|V`irk{khidc}8xvQNyt)TiD^*~4GR&bEy<kt__^E(N@0vPAZ0+x8{%uee4X&0**J$7m6E_JAhYUZ17GUpAR9e9A?7%rt`%eaTg)TCSbi>C9CX~mUhc?>t{&ctsG+T^R2@lxhCU*~RUyIau^%#T7v|WAtQ4d!u>5<{23#4SO7el5xjR_kV&VhRUw(*C8XVA*>xaAaNz7AcFGerB@O_lT>Ii-I)KFTDBVKocHvJrXItk^XVx}oZ9cq32L*$t-j5GTMJ53fc&CrAQ>8z;pe^Zk3`UOh~Qs)dax8%wBB=(#&%lABVwFTakTv3>%lM{WhkM=3$ID;cLeX4eZjn0*O8r~ozzOa>jQeD>uIxGxCrUKobkV+M7hSJ0?(94h*Bccc{QK}P0Ui}Fz0zSu7FU6xNNP~rV6Bl&27OYx@i%i^@REc5?GjHhKKHtoau-1V#S<+Tbz!IlLVHcsBB+F~N*Lhr<HTC3y?7%$tUCRbj<2bPxOw`TZmd^}~uU5<md;VV&F)@NzGwo}Ri-hIf={~#OdouC|NuANx0?KryYQ)L%*4tr)a5C8igFnH3eaI&&Po5|M3Er|`oS%W@a&4GYII^P-9cSEw@0v)$=JGv(F^#77baQ#L^%aZc%7$DTWF#CUWho(t1zJ7{CWW)7M%^i@0_!U){kaBd>QErF|c_6GW29~Fvo983LA@y-&)DjkTNBD;7%MU{Ldzp455-*2cWfcF5HM0RHwcw;E*v*Q3j~=~xJ)H)LJygMdA_t=X>?jclvCurB5z}N6HYRyzna*rUft}P~JXY_6X=yRzp{@luyc6r&Rkp>H9%ac1EC%$;2&$Bj0%Rg3l&JofILR1r`KB&IaFeIA=W&(rhslzz=D!0qqzpwPHk4vyPy%QZRSwnZSK2Kgr7;lJm&Wed-bkHu8pEC^{RTbV{gCrGUNwAFsH^V&>D@DSZlO%uQ@F9vbitx$oS>`v1jT*VKUO!8brKt8mX!yGYepLX#`RFPwrc4lI)bP@v`<#a3`kH3iNlL)vuimyny%;05STW@g84-rZScRH`i~6UzW;`NvR6C{1QrEFtw0`I<J(*!4lxF7+<TLVRH^7zl-pgtFqO3dAR-ht3>>4d-8AWCITtP-Ip&13Dyfa6l&&_2jC=oM9H>%`U<!Cc-~_K)y_gJlIx-_0JPO)X%9xlU-#xSXdN6sJu8<g++czJ9F~EKec+3=u%8wqRH+(4}<``N|w4!GsPEYLShP@hLsNO3kCORNfrP;^0e;dveu_VwQgEXvuN>PHyC9eV5SzY)*dX+CPvabkUJ|Xw<r%H;eyoTco`#vzw0Ulsm8oapuGRFc_ROkDPLn(X%W|&vT>evD)kJEuino`rjwYk1);^LB04Vx{@)_mitZ}}$aeP(B2kWEY=)A?mA(0>O2)>H9pAf`K991QEsLb0}z?W}tuP9sZb0>kGGJN7c#KgRSM&oCpPS-IN?&R9$F`%M>Os>K0x^9fY}u<wwSqKX}-)dOLxW<fu!2i%R=S<*5noRvUA3H+OSl7r%hB@J}=$8O_dJlOgOB|SWWlQEK#RJ2ee=<+p-!%g1%u>9c`_{xqJedV;L!<d5(d<^MNa<o^#I`8sQdNi^!ES+8~5$8Gs2c=w0FNcg3I4p$eUJu#6mjPg{HJ2qhLgL?FPvyTGe<|Ur1{9l{=yVjTb+}sL(r4a(AhZ5N=bQ+^0Z~@d^gr+u@ZBBdS!<~MPTmwTIh<sY<TzAmdGnV^RW>#7OFY*>=Tas~fm?j`gY+o!om;`%90&-xzOQ`Zlb!IV6hn)QdBpo#aS#?QqtC}<+mf(C!KBfwL?xH{rPI78209Qq|K+}}U~>m90kC4vf4)HkMmRixknTz8f<BuP-V=I*=+5JBbEMo`CwQ06IM;~6G&1@Fp0}qjikt_gUk&Qe7-kr|$B4>nc7s^OtdbT!jA@!~$?%yc**r?(){$|Yt;UzWzu?U<KJrp4cH4k$Gu^wb{N98mX!(Wq>OxI->u(GrIuI#T2gdd4aNpM0gYXUYb~L>$f|H-hc<2V7@l0~k=Qh=FD<=roURN$+QxSd_+@IT05(2^SjEw2Q{b<h_{-`$PIe+UVUlDr&u7h~!VR$}V@Eimqn@cD0B`?hlS278=nMWb$98==uHLq4YUY6y@L(IRUZTp+OLng?;ELmU4%8P=;eVG^sC;@DpgjU}Mj_6?L08M!4AT_^qVyvbQUxc1qbx+M#iQM5fU1|ao(%aBh#)L)jvP?|xzv8&loSzDR2khm=dM-p_T05G^uG%N&oE8o@6#9v==|@t1OD~ECz@b^u1S#~``5&5V;hx$?n;le`UGPEwT2+>meEB&5U8-8LWlgsQ$pH$M<Y6g>ThY7BPxhwBW@AT*@BEEVD78xjKT0}dJKC1{?n067xnStueg38^bCp%v%$j=Jk5XmJDN)4^+|;#4Icns{caSssPsts`a#LOT4MuH~3@2$tsPM^CIkw^0N$r46HTn=lDIAGNNc-N-K$s@~g7@JP$dw<y^E0fKP26>vUBJJO1zw?8rH85z@@~}|?3}V;Xlbg)3{#guP5i*emoe9$90Dxntg&RjwQQ$)Gt(3k>XUV_61I>x^8_qq=N)f#5)fw#?$9lS_@%WaAZTI@#;<nUzTIt=%~HEv|A;q#2**8^u%KwGfV`5q{wjyzNCn_*lGL5YU{#9DJW){?K=jgTs!YqX1)>KsLI!*=Px~8%4Uf+cG$qQ_0;UhzDqEsZwPiR5EPg0)EbuFQ)Z+#KZ_+x}!Sl0{QG!Q))K7Z28~4}>C)aCn=Lb_4av|hRI8y56!Lc7Cuj#-yRv`ipo5!XB=NC0%Hh$kPxMo&4-t^e1u}hMLBKd>4H@)116bz_AStf_2x@0-3rN7xO`ZFgNO6!w!Iy@aL5lVQ{v$CNIgcWI^gDLk%s8<9|DL*M{<&8C8r4^*24BgLiiotMy{whp8K~~H`=t`(W+@2wuzqBi0zjwPwyGwdNK2K_1_dz`!%XW3jI{8wmUI1P^zh8&LK)q0RKjIVMhra8Q;vFV^)7<S%rjP{ojR)+9Ab${+TuGgay<}^TPTZ7?^WW+v$<aOf9h}$bfz`TVAXm75H_}3PR~Hn>V<3J02!!ro;r90XBW*7JQ`QP7419_fn5qn}2a~)nq)8FGO-!ba*HC^1M_8_<tM@pSR!YL6$Ay(DL`NAob$;B5vloUoD3>Zx_iIgoy!K;&Vx}olc*WxbLG<8Yo1Y|KmPCb>)PF<w`uM5H?DkxmlF7%467ae+m$QPqAb;O~d{QRm$N_9Z(a=%lcGIrjJ*1t}$ylwFy4&aE&*HU0+b)WccarJyYv%)ZbBu#osRyWFDXUM!lF-it3-em@uxEITa_=Xu(M&>jj2%@=_e57=fLkoq6_JC4-m>~3ufnB)g=ocx0`Z+T0;vNM?S@4J`PGDz6gvv1AbrF@t0S|&4fsxi)imz#s{qAmEDMTbd8i|4?L-!_`L8;0wzxg3@yTy<DLN;ILP+0kz9GtK+ycE%tM`KC7yn=JvREZNgz;)ihaJqm`FBu$YFR9V1=9qxhXJLIT!D5nm;Dc_UnxiASCg}e!X|J~rq6NPkmOq8SgXg80UpA%R78-P-vBA+7d4h2d*w3ZO`Sm(sVSf`QvNLjRH|et%2YG^T<(e*SW!_=BXAC_Aya^&Y+L+s!QGqE2Gz=9B!o|6V7>L+_TVcKfbP7#n~h0vb)O{?!!?P97!<xxZzk~2Vj%+Ns8Lw0#$QeFG4i%cZy~PwA2UR*c&Bed`W={G5T|tWF4pzJ49czG;Z0!2<?A|`iioI8oG1h@HRTqK*0dBHJq1CSG7MR?=o#@gTas!&0O*7VdNc>Sz(q;9?eq21L*$!riA&v4B4yU-BT<03^E?Y9smpOd#-v+0UH(H=E%;egpr%7y+!Ukuplut?UI_6mP=Ug?TF;D`jqOZ*Rl_6#4t8tZZt5>8(hlh!sycfNb=rTP>Y#rUsyIqKX+-68dgRvD-m;AwM>_uY%B>fG-*yUp9UbOLdghE0WlpzUQl%+P*r!sQx8`|FLW{6%p448Rv2U@EhB(flB~?q%;t+CLC_dRl;65JDM>}jQTv$`%L1OepImD`R(2(a`NN+q_1qdtPU%cEehV#lHRpQn%fdE@@OvTU%CWlE}K<&wP<_HyP9zMRN;}S!fPdE<Mg(+P~Utd<$v$Z!g>1Wq*Pz9al<e)?YO{_`>Xp2#v-={B#Wu+fd!60H-C|?hp06&JB5ho0Brlv@90bD>Rp&sEA(lk%114RJNw{Be@8S_$!r%r`-q>+IPb8=`~xv&ACcLtH;T=?!)lV~?G2w3Dz&ArIn)jo-;JsE!^3DWvvMuvaj*SZoWa}}4zPl*$;gNNOKAI@{(vX+Z$F{5?x-VN4)yp7?UUUcC+<mr{>h+Wr7O!{HJvIJlfHt-`~WAVZBL_TS86+PR=7O_kXN?x*}c%)#RCza$aI#(GPU-B<=ZBX)PQzAuU`+e&DP}B{xvDj0>mP|A-9fZp9namXpASkkDoc5&Zc{?pDas39!cdeD$5poQl5KZeANlmTxdvu;ODq_W>B_c~6ZPlyQ^z1;kfG*cuO<`RJYh+#0sPELFmEKyY!_w>Vq?jHdpsQ9jA=tw1Ok7uGKqk1Gdv;!LUJd>wl`&hx666IDG_(Gipy)*mdDWrflww{FF{woyhJD%ZF5uuj2XjY_2{v^OemKWs{H$^S-iy#x0jmU)ArR_7&#J_xyBMw{b&n<3@{v(hy}b>YMDpT?FX#O0DAfcPU<Lkz=tJid)^8;Mc2V;lXmyy|i8YX7rv+}V+SZ@_2v^l@&`*tLZkq;n^>jD)G-i120l)z+%OFrbWHo!Ikd5NqY%CMsq{#>FDC2K+Z%F(cr$SYDmD~X+T_~?<{liNiNn(`J86dIo*xmus$naSW)M8>p28CU-6CPE0aW+M;3WeI1#%{rvscISqSzmvM=T5DW)60~$Qo-Ml{=7l37XjMpX#|CJlzXaFcp4HLD1Oj4Dh8fw$vEeTlEi7)Gk(N(rK};xkVp0<Hn*{-LE+ZY+DL|tgL=nuF^^jSJ`E+x#%?yd?cVRImeh%ZUBorrS5=^3+hfPy_@D{IV(;kgKLd_WA8051E{H0o-YJg9V>oMs!)DaH?A+BEi)v1+ze-QwYgsA91~A!zx^4P6xqD~LEk&cV@Sw0bx-)gR3HFlv^2{)m9;Y94E93kIf1>rd@_mO}o5Lf8vu=T7@-fqELE0_n37Pc9GFZ9oJXo^i=5AL@77JnqFIFQ7#wleivq&AwFUMrL_gdcwd>1&|$#chwu<W1O(XJU+buDlLW;eg0$q`*~a?3!my_6Tq>-uE#7#lxXvjr<^oZGeU!}H&)1Y9DhvgTJ$(l0)@+^>zSEQKw$3E4vxe<4JGWB{;}+2vAQH_uOiWUzJtMr+SZ8IBby<mgP4jZg|lCMqa7+cp0AR-6nj1e_YnK&_u4Yg{e6DU0^|cB7W>sB)_y*VrVK%*a&1@hXj|QY!vf`l^Oh_@J-HK-6XVPMsfMuL6$3oyxYBcW;g}0j`kei!<eAn2S#x<pIRUH)~w#nNZ7u<gu-7K6(jXUoSuHT3NVlU(-g*%{zKM)b-}}mLR5H&qQ!kc!)31|ImzpGzIt?BI22MWynqn3AErO3^$(k2^vJXx_*o1bB2qtWn&u_y-y#%ihotAvYXQ^XcE-qP+MpM4zt)7oC9N^zQx)Qd#5>VyHkq_1Od2mGArWl|Mn){BTQW+XR$(CCqshiy_!ly@}+qp&zH$Ii5Q*F1(9prOgsP=5ATA~Ncb6^%58lZhOMftE~=(CiW9c!W1PlM{|@4i`st3%emZMdWYmy48v$THix-u0Rx%03rU$uO@rLKVNol^Z2au;;*l4dO!@~uyP@j-ap^8FvGU8GdjZ#;x|2^=D=ldF(*c>q*XDaVZb3rB;TfWofFdYea@b-Ckc=+!d$>}N+|AXg81aAsz<EBc2>qwu_I;t{7=XTiPa8!i6=fZd#WsSP##wC6luC&1$b_YDn|2%38+y+L$esT5`mhbw3D_Ap@O>oj6TP&GtKfh}TrEo4m)EXH@Z<Kb1SA7xkUs=V?N<ACI9~ndUQ@1doLqVnoh)A3hEcMLy45}sijhNDz49eTGvK*Xj3c{1qN$IlA0x|BP);*UZ1#V?maVwfH(rry$5#!cWpuR1dvz2~$7c^AhNI3=WNlSgs;Y<t_8>ajgrL+3`Q#7pAk^+HDXhkVk=N`IF<y;|0kdye}v~Gl}7N1@gt$@q5`#LT+wl|tW{d^8ds7^o}Vz71GlNl{`c17K&8+8f^inBH;d&=RTcI4u<MV=Z%6YSjfyrAom!RUa8!eW)RW`8XlFq{sP<PqG#z`Zu&&cxD?D3H(pq8o>qE7bMW>5J2VPCI4hlZ=daD))1<>(tz&pGkzjudt({eo+U@aq1#?!Kv3Yg!My4s2b&!dF$Su?r#;kJRcHwPfN|sh_O|aG6{GL%KqQTuWbodrQDp&q7&P@n~`Vfi)Z~)w^fsV?wUB;wk>YqJakj+(7wDL(CRQmGocj~=-S)yhZPt&%{pLB73GBq!o)TD=1kwy#a3I|E1Z?xoEqU06WHXtFLl$E$f3Z?Q$%869^K$TXOp0(ydS1?F=UID#Nf#lKW9-@%nGt7ctFg@)PMXvY%~c4fo|hVj=IT>VR;tT+N;YmI&q4}FaI~`g-_O1vJCc6P;{6uN{wl^eam2ND*dfGlV9s4vj2ZTxbJPKUI0|&+6G`lw)g)0fIn*B+33s8Ihi%$&9fhK@(jT%H0%uohdQQGww6l?q-D`&0EEa$<L?!sUks)AC}ZIHH(lff1p3ala}AZPgvKeF94`I!bb(L%CcJqSjo&M_Ss5t-n$J{>_|+iu)bO`F*6KjE0IEy_a={o(F=+yTXAspt?UtM2zTmq_#<&PZfpG4nqHldcfe9{Qx-Ml46wgkp7Hno2IA*s>A*r@$#(z~2&05aeoCZ3jU?OWR>Fn8H735W~UJflbSR=}OaAXz>_%N)Bs4KpR!QC9}ncD4CJgafL?KNOu)TzR)no~3J!#Uyc0;~$hMx%6}(Si6XgXcvp%FpnB>(Jr+Ed${x`pn;dXjgS#TBX}Ag{}qeI4<JD9pxXuO!C%iNe(y(bYWdX%D;;l7T6kvLT6o#`v2uelgxI7;A;9@rM$?zt-q-Wg!c>+WbfECmcvFQ@L3<>_9OE9+#essCafby)6|(Xm^M)>*Szu5G$bPt?CcI)o%zwbHAKEtE*TLY*>T4#AG#TGI<~p_phm3gE`<5=a*Mgb<$!z_@K036GH3wZG#8@6s$Yy+pna-Dl}|LI&E3$o_|?uF+=b{T9Sla8>LKEb3mHIj7I;lvdTN=(3Uv}ylp86YJnaqP8sO%f@EiTyDhvN*99*rHPRyo-9c-4Bo<-D}*)^!TN+Flx?}|s~?Pp!!@!nM_RfdA{Jd}S)#EYhf^bT+L`SGP!cAV5ke4c`VbTzX#H;EZ#cpUKVteM@NvSH^GKDoUe^RR?lk3EGeDLJ3yqy)pYTrh1aAbW#TqOigXqFY(e=unSP8|L25)Yym-vw{L~pi^rn;kC{Fy5|8ygS?LbnS!5kEOCpy;XA46ACN-+`<pWUZb0t5I_{P2_??A6@Up#8d4^udjp38yAMy%g3iPqR(9Ey?PDrX=qa+A#wE`oPaYzQ0m8agpb!=Hxe1O(zsJb<gr5SzLLygdDF&z^ty#5=_XaX2@Gj|~2T^Lym0vS=dtIpv_)&E7HTg`Ba4&O7TKxTgO!{Mo?q^fG4Q${yn894-|G0*vAIAOC>N$B2G@+Z}j!~|Cy^b`0Bu{Hfdd`2;i{c|G93>F=3j^+J(W9Bou&#v*ZD(uVMhs`#KVYXP)7`g!34W(t`c(zD@>1PrKxSE1Sol7R-dPPm6+t%dh_8R!?-Bg6-CYz|1A9xCC7_%7M2NrDkkzX=!1}PCDqDFC=8b0;v=~be}X=^-{+RFo9Gr`bY0~4Tui^y(Rhl1vaFU80%2?52oRIE9Ec=R6vS12Zu7wP-nhHlcP+OVB?6==@KA5q`3?+qPP2j~TTd(x`5*GS>e;?)xSIZ4IDBZuYPR0wW7QxHhJDdB>C+(%@}7!3A<Ih7i(?{TN<v79ntuvCn!TX`v+Dl)+E#*!+P!+G|!Zuz(OCJwGs71{WR(?I0l*|R>%h2L+m(u<2x-HXGZc&E^Kd2_Ge<ayRX`U*;wegU5CVA&S+`ly(j-vB6W%<69A#_zFeTEI*7ycgdLK3wh62Wlko?Me@N4R?mK$N5#@riwu-%luUfzgD_1u6IwR)jai_Wsof^LP%R;3{_=X4|Pd^YmN*wbQSzw#so11<2W$^3EhBMu7{UAoJxrK2hR?~Z?BHS^V$J%(v++)s8EphTKh8>s_^1C_Q>iPnh2pTNvFiz;_NTZ@RYA%I0vEfnH`c*PpTf2iJw$iqTuwgNWPa^A~bY&B+nkb9S?wxr}J|nd#!FRx7#wf&Tefir}?<uycoR*1#I}zyo|>@$;QyNO`Q-mDVgQHX$*&ZvziG*R~ooSi2{O6b;?0DYeU$e#2r+zK6`+!O-Zk4m<|>Yj;OgV2@F}ARBwbih@nj59hXs6Wx53*rZAOD-%2yVnhw|3;E%i5m$Mo7B4hq$iq+zS4^e9<F;6y$X*24LX_~xWj6P>%J6xMQQjE#>Dm{bpV()<fInuJvgXanviC;)18F#<_yw5si_i(eaE5gcW3mvekaPAp;oT7Hem&L-hDzdon%P|9IRp%C?8&HbpmP9Q7@E|edoE$gO)bPyB?r|yVlwe@ZZ8OgG;4OfE->V3r*(<tALR8xTDs^EA_^E}Xzk36Fp%t)O1G`Ku7rI=+F)jrRMN;>LgZQh#Uy}P>%U~UZ&UVR1Bg(zN6;-|OVW;cC!1mnqD&7{N-Af>=<tjdw1kX>oA;Ji3+PlF~81BaFNe{YbWjt5_?vsl@1arK;G9RP_$e`Ul)+Ars6!l|z(8kDqHW|cV-U&xu_YRa6lV%Y^kD(VOx0?Prcvd)J+`3R`r!gJg6ivqt(z7N-9^B%D0fjXr6|)$YbsArWUB%fvNNR^rmEKy1^#4XbDxveR_g|bm$p@>vTfSM6O#S6cP`ER>4v&MMx5TnAOo$*TY`MH%i}5MH0J}p6Qfe}yF<Q9iRpN(@3%L=D5=YMm$}{>2tury$z3gaH)cajb@)XkAbebt=3*Og(HQE**oZA8|0{KlI4+JW2;2Iydy2Oq_JIYIahe7YrYL!N`DU_@==DfUwhT8Y-a|l5hUSNgUXe7iCNw4r2Sk-MzI^NpWEdl@M532Ff133}IwcUIybmJS5cCJz-TJ+%}O-9+`PfqwjW1Fii*iZZi(X)H=MoT@HL+F5b`a_{)-DZqM6Kro;WL0<dP6u6p8sTTW)@c5=PZe&Tk7lVi85@L7`?~iG5AlGQY6Mr<z^Q*5xKA3~z!E@=5#zPoWG0-pO#A3n`68uyG1Bq?GHLshwnpp<O~p>3McSZgu&u$TQ1+2jsgf4f^F5O1Iv9aIWv+ST1m6Y={k~diSxIat^-KKVC0mN&V705{sLxjGV$yi%YUFui+{Mn1$gB$8AvM5#ei0pdYX`LyKdKM^M1<afs|g`IO?ffffV-}Tsn4k^Y>N^&BmI2-CPaI5dG=;p-zYzi@zW2*7buseat<ENj3%`tA^Gy<Zc2YSVSyMZ@7;Tm5n}u#{`r&7Osq8>g2iW@gENVfh{$FsE1{~=LQ^MJWW&Gw!oLMXmj?v3rkW6^Xjhr@dhovE{5u@OK?gz1ySmecS%q*0@NG9i)G2(PH^K2G91k!Ax}$P)K1VXz@WC64aG%97u2|wYg-#~QPp<vA6FZJVAW#?E?NI_^s`sA;#Lk$_1#4N4-g=nMisYF4g3c?F88IJtQCntHJ{LhO<HGKvwt~JHh%s=OkF2%aF~P8-d=$f-YmJoURTTGwfxze_ZTR+`pL&DaBLY-fYO+Ev!VdLJ+z6f$tlWSAxfofB42B1?ht{cO5L1Fjj~?h8Wxr*p6d9^U4$0c~-asA1T<JCAMaDkz(#k-?Lz{ME=^aE%i|Fuk-TkEX4qYb=eH8P4u7WqW2q6oi=`96|%(w(eM_7Z<FKh@&kvqm3KV%1EF-|-!@CumIyEtw;;k#GBIP;uv{&LHdrt5E4yzk&1C*-ZnP7tdlb2QXD8&-@vRf~%9*EOq<Unc1&d>`#PiAeE)S1V)p<l4fGrfcK%vShzM`Mu46E!+m_-6Ez7xHuQYV>*6T_I5(Xy}$=(<Z6jP&b*aE{&)6YJk8w>o{2qCl}{8vJzKDySCaevP6${=yt;%keelriP5I;uMW#5MVxG6+ElNE(X2p4mZU0XHhQ9yv#lV10$L`;LCi&3Oe|s^y$8Sd6KtNbs2$hG08PZ<?>+2m5U++;~O>VGF@CwQ^EsA`WIEjl5?gVSdIiW%{3!rVgAM_XmIBk<A^><7Qn^m1^4L2?}HxoO77Sau?-8=L%hR)C8MZPG(#vg6@>vVgPned)T2&d>q;{i>*m$Lw!-z5CC?T83~lW!zV%K1+)l@z(&oRP;813bQhtCCZDoZftPCEhMxbixq;gX0|KLi={03Ygg3h?Bskvgx#s&bGn*xpIP3%>F!zu>HhJ{8Ui2?^Iq7pagA;f;GIdnf)S9-kpBH-zL2FIMX1K2OxrJmb~i&Fk*a0&n1+8F>hNkmxEMoulVmT@$WtIm^Q{MRBfylz2c_WI+tV#ntY;4R?HWG@f?ba6*_@iVh-5~&?Dvw%k>EmY0J{ZWR-uf#z~oGz0Lp?4^P_*L&jb0&%M=h^4Ib%lk+X2w8+eTnTTLz`<Z9j$YFG1)CRZ>!p<~X_|Eih3OnyduOY{=#gfpRLCd$!_G}r&idik1vWFPa!FO4f;<%>OmNE^UN_Cz-_wC{X3&j}`R3Fj6G2IS}HiX5AhZf5#f*GYC;d(-S;EQX9X&Lt3%9N580@Sh1C`bbkh-C_<2wA#*rTBJfmoIgwNB2q!N|$(~7>*X4X5=>`VYZa-U3@Lf#MIkm#bT35FN-fwr{eRirDd_+b?h`?NPsO7-uWp*%Iz|qO4j<2c}rn<OQ|6j-I|%pk8N7Th@lEwWm5tS{ERAzo#T+!=?;$=rl0Iu(H#{LHl6N9$eD=ywU<6GO{)!#PuLS6=HF)&^tj|HiOwAEm?tozpvlU2(1b!e;iKtS;?Q)dD9aQ+)F;<HYsCWZ8GS&I-1pk(we0LfAD<jQ$#&4La}~K^t1(Jj%0HdocZBH;NS&CW2-Lq}GiI=Tdzqx_l`OLKqj|dBa=Ev*f4${wyVF+$B|0l7s{;>|VS3OyGj>f=;d%Ru4c>Gpt-}?9%O3@Q(HM3SPG<<>3*EpUmR23{LFMnPe#rcJ;{bg|-{16YQfs|HWrlRU2R)+WsaPKov~k-bOX}^oCf^u@L{g$~Bzr8XCqh$u>e1e_Ef^!NX@mJ8L46Pl{7VC8R*Q`iYOLXe4rG@o40P{uG~p_{r9Z#uGF=nfU8-EhKytefGdmtxigM)78^8R3`|~P^Ur}rm*J5*Kivl-8bG?suVRPs?@Q+83*CI4j&(Y#B0y=;yq$I__E8oqEkrTEm%bF7JM-6usd~<>uQ!+AloEHpK^(u_vh}UK9ylzHw>30k|Y=3&mE)l_^c#5Eti-c&CL`}1&WFg&lgcnw$t`|0GU>0iWYLiwWiM&Yo01d)mWozdU=fV-Qa`J+y245T@1o(=MT$0xKKaI%BwYEpYk5{~n#J$d<mrw&nmh?*Qz~YfYk-*yEw*6>8Y-z|UN6^M1RO&R^kNYo0e)rjV9%6)|ZC)kd%is0Uy_V3dWJ}C*d}fD5UCwGgX2wSTyFnzKW}c=zDk~x#1<`PoD3E*OIXh9*9$>XX*G%IrpNMiEC1wHXz$SvS_J=cs!(R*U-(bmd&}+uQXM{X@Q0ny)5H;iPC-f9r_OfgU3_J|2q0RltjNv`tcteW*l6d36+?6_(z6W}lVC_;fU^x!bU_Hlwgjh>s>jEHx3EVOxbTBG!o53xME$(#ZnXIT37I?oZwW>-i7cx7i2%}5R&|w-@ICG-K(R+(wZ$P^fQi+xZAK)(}wpwobjv{;$Y|!nZxcovBApW=V<_+g}(Xsa)0J#j;_3URuzR+$g`}RnDoLZLDrH0E`9VfxnRQ6^m_cQ(oPgR(G`3<%b6kTA_#8OTCky+Z4_1=mJT$cv+4PJ@us6IIfr!KpSF?O?^?}wsQ$njQXSTpCOinenjr(1GCIZ+IMi%K25qep^^{aW9pTj6(+hKYIItL&Wv;JrpNud8=8fh5G3R4Gk(5`>8Ja+ov=qVkCQ_xPimwzXFtzC<Xv{+r=3hoNDJ-;s&sT2f9EJ9SYljcY2YFEFR$WZBLHc7`1<ugo%pWcAKVsb@vqs-68+RpzhY@5u=G%b>!JSzz#-tIz6gD$#o^Xh%>Z6q9y~76QuV-6~LmG8O91yC(+Snu(MB08eIj3akn8uA`itQAL!!jHG`NR?X4bM={P|v3`Sk9+aU|kb)+O0YxAv3?88T`K{f-!V20Q);zqVt|x9wL}pgOT`qp1eb3$rH=6eeQ7$3~IYbQjUA5QU<UMwpwbtJx_JAL?I)nPa_mx5}Tg?eEBITdX!UvKu(m1lcxVu9{*DvXQpurYyoYPk19^#Ri&eHLRJ;zwH==INTC`dZS7Zt2FBA<_I_8Hzf_Ol(Vu#=nhZ8B6KkTsB9=x=P|o_1si;XWwsdfCJ(b*pp5h~KkW+?S-@2AGHajTB&9MYhDX4FY87n|A}v!3K51x*dKT_(=Hd#>mc8+cw)Z3Z3UP>D93jtnm-5X8s=S*M-z0)^Ve>HIG%k=qKa9FsK4EmR@rqnh-#iywKj&<{MIEzw7me`6N9kwBzt4jM`8%c~M;O4%n#WYR_1V8>QKSz;T7*p`C{q2(Gnea0)98Aw%^toI(t{rO*6g4||dAI^Fd5wMiNHj>Q%@yl;E{(lsSL8Cne{@(4?H$-j!twNGA|PFV7PDC7hC?qcY9ur~8rb5RgEKF8;DY2Gwr6Oaret-U)vu;y2;YZKU?W@o3qO}}-B<X*oz10yz!n)6g8%T6XBECR`a3R{CS-wxobfdexKAR1N!uIrqt1=q#h8VYXb5EqSJ<bNWM-|XjaOM=W{F1Dw_9!#l-^m7czycGb77jP6zFa+Y~h;?!rbL=rZ>6g<t0gt%pcKr4wh8;fFZp(NdjZ{~M+^<#qD`y)uQy^7)Ww$XJzcM_>vw1Di3B=V69|-ikHS{Mo_=-BM7eW%BytC7opNNNW!(be_qcyka*^fBHe&$f2Lm#deJ9qHm4k))3a2+f%;B7txZ=AJJC;1wn*@wmu4E#Q`{t$;yU0>n%7h|dj%PcLWM+?bY+~p;WbX?ZuC&qeVIh<{8!Bq3D5=0@psp%F*g3kF5WjF0oYbfuOt36k5Q&vlO?;xZ*Dabg4<hG|Paz;zNU}5GJQZ6h~Y3jU?_1L4n|CjpZT$HW?Bso5CAnTu9U0he8^I-+Td{M2dW&f7yM}{72q=ZZS#Hev~>`D=Z@s1QWDx;=hT}3%8=|SI^>S?RVXg}W@$jrpf=Pf)_jJ<CBH^{@Y^)K`4ZuewlIq<0ukV4q<)Q<XeLTHorzQm3|zJ0Ts)Q1>-c=O95sQ|2$8;5c)v2sVcX{Ot`0O?{sx~cB%-m%i{9M0aMj}!h9hu0yD=+=#)8Xlw76SmKAD|kDfUiblJ^w*#$1Kp|n`;{!^Zz7eAyM)aPzFhdd+30$07+o=op`9Q!xi&tpUne0@w$rBkk8jnE`9DgHA$s}rFG0vx<!ly!0b5@Te96CtnS$1UYd(<q_(gf*j|MO0h7!^#BGF9LVINHY+5MyPvYf~`0o%0xdeohkK((LmgYPCLF0J+5M1dUS96Hes-9I;`=p1g2PGYGR3oX+9-iqU?Om9H%h3#sbf5KI`a%EDeO(IMQ!SKb}Ihg?~Ppc)>@NtV_%s<&X?*5Wuoe}tPk>&fcGOviWJLzN&iGd{8boQ#=G_)+K?`jCJuGs`A6H4Fxv^?Lh599(1X|(`1Mdvw`ojG%!w9X%#dR%6w(~w4x8lM57Ng70_kaqtRuch>Cp=>(nzZ~6J;gBG52C%P}O@$e`&$6zqPvF=-4-bm!OYYfrtS*s?(ip3`R>z+S3Ava)+MSH{(&@8v#P0)-fkoaT^)a62UsH!>yic=;>F*3pgWOyLVy)(Mkj9Po_0AT85J{Z-#n2&OLkxJeXVML+bgWA4xLoBm@IW2xz26A*N?7iRvPb>u13(Y<lckNiwBin4WVZnaj`A7aHO<}K0vR38N@l5J1i*yv$(gMVd!42OX9}r&<a%}a$Z*PmYKLYaTfBq%+Zg<o8a+p$$Yir;5CYr{p-Wiui20gGl;THk6#M1^VDjYI2Co>~@+RYDq5Z%WgivRxPgCwl0ORdzQ^(W+!7!tSb{d9xEf)I+sujTjt1A!mXQ5gGv4_E{ILOaxq)j|jSF3da-)Q_TBXhDa<FOBRZn(k|vu^8jo3hFvnB3*m$Ku<HMlS<4KyuLgjtqb$_tJb=L3T=iS$nvfo3#IbUp4oE9{gbNozH`AJ8^_$c}ufoexSJU5#+a&colP0^~M$L0(QGI-bqdrz-0{$<l<;4FtbQJPS`c(ISh$wCc7S*elZNg)R85#N<hi?m^H(66}QD6C`U`TJ>+sO?WG4wqt_S5NW>lTP>XbD^$0MQY($8nE-0+iBTx8@yj0`gW1xy&w<VIJXLcrhk84C~yw8aH8HVTMbY>VIBGs+YHBE80ni2-m)Lstjx_9kf-mXva^JJ7No=q@DZz~JyLx^Vf3taD0=Y<Lyh+OG-Al+|xlQD3xApP=YbAlJqa_t+{8ORe9^Z%K*zuX2tG@S9;(^uEbbBcK)x(IRKTEsesN9zJ^Gj8$rgd;A)<*PqeC+?l2JCdnSKLn6BC+xA9@YiX>?<P;;929krVs}J`9@4n+(2S06d>%rz3g79IlpYm}yp|X~kA6S1Pmi4L%PetQGbjF|vpRUx7KpgWda#rl7ifsGtJznE!!6>9Q4UW<r(-Ye>fkH|$}QuXDB@$>4d4AZ41R=JwsN~0$R(vhAJFFrd7t3r#!uQhOc5v^%M$HJ!xfF4;2`S~O4@!`Q0Pum1@*dgVPuYW)ghkuE=C_#>NW3T5l+PoO)bdHWa8|3&1NE1SvD}a&}doNrnuh#tpT+qFr6lXLT3kcGb`q>BiShLNxHIE0NfySmRE(Xv=uZ{Y%Ya@Gx@{d5^dx!+$ik?PX*o>YQb^<xO=KkBi@b>^fnux*aaHumUmqoJ{CPQ^~l{MOxpZ}A09YjN_C{F8vRtkw~I-ier!<Cn*Q!B<?v8vtG-iFT2@T;^;v0-vAfByBu^DMEhx<~|6s>?xUc{4nn<$m9WlC{VyQ}v0qw}76`Z;9jh-YYlTd=43+B!{&<tFfDlM=Sg2rWkEEA`MxGRu5*J8;=xGR*jsQ6%DbLsLu^wa7+HWJ6d!HMT;Q7oG=gKY(`?|@e&HrR(C<xRj@B+HJ*-aqMA0&>?--fUvwl~gjj?WhXdVgGwrF!FST(?^6Ai{ZyQI2DRxIU<yOihzfeo>eGiibrWd=@ay8uTudqsYs(&h1J;Eq0qZvrh=UxED1@f$!NR!SS8cvABgVaKgwxzCI-b-+64Ehz&M9?Kx}B}wV;R*`t}RrVH?vyMI401Nb<Nv{_3?xRzu{qU@~8>nX>FYT;~1ph^-9Jt~ezm_A){C04MMC^=&x^){>HWYB3TCt*x}iDJ;=+EgC?|pdg%!JQ>Cw0P$Oi%7!)lW&>r%gNgK#{??1c1Nd46{v@J+gKBFVkLb9AHI+-(f&dL0bJGW1lFF$)LcU*@q5N{e-0vYqGl2|qEnRkyPGJAPN<%k=bsq#j!z+=7FCx)oJ3k{|@oIM=XCn8}AL?J~rGE0<Vb&_pr_}H%vgYJdE%KGV)y=z|OxKV1Z-5)TtS~Y3+Cg(Vvj9{}EYIugZvedO%GWx@ZL?8;BO*q^06eMD5?K28Dtpt;k;$ugQ~YE?WOGaoNWpMD5Trs&s@ZqNZ{}ti#&#pA#wC_J-<I|ML-2d9>^`F;{|8qAu87>v0KEx~$W0Oqqe)cp!2?xD-S0M=uLM`<W>hDc0E3o!02t>BE8>I`DzniQoh^{G81YlheDX{k1Srn<B!7$|%!xDBQN4mc4E)yixk9sHP{a>6SYsMXYEQ)R+ms$oyL0?76VEyrc(Nmlb|fawU}M6bvxoO%AwSAPrpm@UDZU=Kuxoe=Gsx=$YaXM;sCK>96+ElD4;vvK|4>{nTb01O;eg89KUh4>Bh`%Tx0kQ+Otv*@qL|N$miMitos=>XhF1t6C@*^+f%))zUGDm5zfUUDB^1-~JLq3#SZJ2lOq3z}V`Z)@E8(023ohp2KhcLS>>mQaA&!60c}L=9Kg777DHVnsEZ#7v-g*@&6h`7>t1&8&Je7*b!Uiwz#IVPNM&zcG05t)4cn6GZJqV5$X0eA)HJ?{}j!{gBRfvV?)Z@>iG-+fxoEkFrhvv1wLIu4H1gqZEBlRmh<^+qYRpN){m0Z+0T23z7&6vK#lSy94+5s@8*=~?=>EhA=%1xKzmIxplDALHEgv0K>ID@J(QHga5DqIHY!BaSjJAfmCq^BoKUo*8FE}7V`2f!_$Je^?v;A!jXl5ju5V$s*44b<L_)~~T<D)%1d^hhbe$qXhnHdq@P2*n32aY!RkNXDUyn_8D{5fwH*ISMbhhf&@iO|`?p7vpwT_BU>y6jbrXiH#{lr$He8jfq)cU8NJu6{P3pNGA5{tNJ3Rs>5hKh5f7Vo?4-F5i3}V?vi2&q!?OrCsoSyZ}K;es!>14eJsQZA7MRu;#M$3L}V&43BT1SanJbV(pbH&&`~2a5Kp`{$MDlI<+-du{?zi-)ZuOJZY@i)0^gc^4n*|rcV1_yHQ4d~4ztM=VDx$4blU1NE<#Umo!JNf3-~&>B3B0k7SQuu!duJmfJDHYuRqM=HLWG24d`G5k<#xu^#}5)l{M!>_>T&&bdpbxH=?4sC5@OwPOyc!q3*tuutRUT2`m*}hAk-FI`jEe@I2uF$NJgCCUM5tEE-}qss#gbLPfAmN4TpO!R2GOz1GjKCVJa%XpYBfR~*5}t5#2+R`wnNZAYs^CPu4nQ)?blmlFfq?}CgiMZdc-j8v?ei%@+WCTxH|Z2od$2d4y<Vy-@#KVad4?p3Md$LyJRy(&p(;UiwcB9g(6uPR?IW5AEr@iD#F-3Kgdr5@Z*Z&gb;9kr5oHdf6(;L$T+g{EEZr(Qo18GC)#960G_u#_AE)dl&9O)J!2jDCC9DYNJYft;ik@hkkVrjGUMG5si{Q6Dk1>Un~97q}4nON;g^-t=GncNWIwdp#x~Y2US++s*0g%?5|byWem0Y0(Ml_~!?G*1Jr;c;#O0{MHX{L~kjf$JdiS8^BLRv{2gz@bvV%z^`|0J6f+{sgVr9dY)*27_tQ6mdwCmw$QrJsM!kvD^%1joI))?yoxojOnXXf1*jZe-UG>}Y82SIoL5G_=VV(^%D*jN7(TLgO#R;&M92vJ-p|S6V%&9;%X{N=z7|pxvT%;9`wdWJCB^x5_zuX^mO40=i$A1-98y+s?%J~^$u!82Na&5gP5~yauB(+Ur5&sQ$3r<1_<vI>C__A-w4@~(RzU+dtYW_ROaD89Ve`|pn=z>E<xCkQjV*(l<HRFmZ{q|ojiIs8zPz1!I5wjU1#TA`ulst~qF5h}iZ7z?_$^nmkY?02nr;`0qwq?u`^Ns4R>tDH2=*C?Z1S74KGFs@v12a(mR5nV6?{;1PY5?e$5!HW1;4BLpQ_W!{;veLL?@Zf9^@y_dH0WT0bEdI^2qfs%Op}y5$t;R<9P0Pz)4$qVKdteE1F28{oC;R1|{@a?8RRqxL0WgD!yiR5wh4a<Dp6L)@6`u-Cb7hNPyJqc8bH;(?q9=-<7@J$v}*Ik6E)Du&`HippJ5ZB~*#OrO8)uNUK@53cdfbbbMhHIB?~C3%WN$*`ge%^DgD($qoBH`&`%Y!-z=1co)$YpyK$R7Yj`QCDbf-Mj>9vUT&qi4H*=c%I@-KP1Uh+6!(;Vd=9^+tt*Bq#cyF))+C*`q(D$~Yxz##FXUpT72keYjARr8!(v$V68;3jBKTGHU2>>RXiGpTS6yJW?o73=aq%SbRAW{~Ian~hPS0B-^))!eKK*UJ8Rok}MiQ98U$)rxzLRkiaZDUq14TY$AS^QJSAKg@oNQBNuLUZXHshPNF_S}6vP9uvj8c)?!grn<VsWO!3i2wyakLWb{ZTt}2K;>Z`RG<WZgcpe@v;u8F#d@Sk;=2QqFjExk==G!_F(Qx6+@I05J?}$MU$YoakGz@LQaE4D!l0e48-g5ULOK?6)?6#f>9;Ly2*S%j$1zduv4|5=hp8pezO+3MoVuG&{=hq^@;r>PHl^6y46!Ji+EZ+*G<@z$k2=!b?(&A?i7I4ggL`UPhzUt@jf@016jcz>7?Q@F}uT%R*T0_xFG@;LN@ul;KOntpFXfSXrwlV26DJM3T0WI=)&!+m-isuuT6}135Nb+U+3}r!EuyV@qac&;;?p&F73GsE-X9LWMJWz-UvQpg|kSsR<miiE4&4RBK|4z@g&H7i@_70n~xQ`X^)I~DqXs`fLYuHU$iBgrH@VrCf&k%gf(Ln(OL~EI6D7^1GPt6mOU-E+{k#!ek-O}iFlj87pqLewqKIkE7~fA%zJV?B(=3MXKJ|a1Ra{%0OuS7LoA$q9b&*VwV#YeS~sdM{eO#w@q2ups@HxoX1PoeYRpWmHUl(*Pm)3Ys<!Gqt(|K*PaDG=7~yM4g_4uYa{0h&BtCP8J_vwKA#q(%$Hg(0a`{eWz;7%2QV6k)1|77uB3AQEkCr?LcgX)S73fm}g;p0RTyRKg>o42ludVMrX<7N_sP9FI%)q?*vprR=0dzM1H6z>qQ#qx-rB1Wb_IlDb`$Q#RC9z@qyv46icO+o`Hdft-M`&KH1^UJtRWgTQ-zTap@<;nHV*q9kylr^j;qQ)9gm?190A4d&;RKpf=^|LL_oJ+h=a2P72I>V9x;+>hXBW21=PjJE>l>L~F_QIIw3u;_WGGoG;7EKvXl4L!C<#F|gs0(Lj~n&KdP3@9$kTYlx1}ki*`&CgFAGHcy*M=RQ3%2ffCJ7JHfY<4F>b;;&5Pn<iG!1C1m#s9t^1PF5LNMh1uI<I72^0U58l50cHv?PJ|w&J$-wyeGwX`8DV}>ijFabZl1>6jA~qKhS_s32B*k6@CN9MkwIvfXPAhk6b0;IdFk4|8Wv#&#Wn2T)#EUkYE5y&(U0NxG`%D3Z0THXXtaIe%)HVAIg*N-lT~T{iAf~k{`az&MjhscAB1gox#8Mn3Gaou%;rWxnk+_=a%r?T;jR4?6@g&p4{!aX4s&5C<p`I`+l=@{6P5y-Qg*Qi_1`gomR_+Py-RkD%lV@s?K~zlQ;<<j|t6Bdy*?%&EIY~~mj<~!P(rGXB4=Oe8A(oDk(Tb4t5Tvc3Lz6iU#3S25@w0a4%CKP+xv|J60)xSOaCaAS^}8q*L(%1gI-Ew8q4|7R=-pOzn81}XT*MMmRh2rA;)sFv|CYZB0{fO=1%|1`kur;{Y9A3@xqto{{16cy2rJ=Vv{XfrYFO_QhLrQ~Hn;G275Ohp#x2!{3~mxG8p#Aa0hDFHn$(Fak1Esc2!F^=3>oY@Ow9l>w6$DEk7<Bj3+x|qZ_TdL8Me;jx3Ak@QQl7luX-9wDmMMULRktavA{QuSqE9yd(|++bRB6b^nu-N@BaYvPXvlK7}hFDpFrRQjEArRTP<htWn)9)xJ(s67A`l?EiUs7xX$+*Kz%D%PMK|HoM2)`!rM!R-!E+*!$3rIn;xY^)Hq@-wp4fid0&YGR1({G(I100Em%6LX%(7!wLA9am6SaOMS?~c(<R2pklI59guQ9q#_v~{LTJqq%zK>~z<`JG{~^cQZ#S%E@Qt?Fbta}Cz1j);4&}$uT*-~9qD=b2GP_#`>~Gen*fd6i5=zHI;ht(#jIKTyqdF2!%L%<bcEsBoPzFWY+|2x~nornQom2TCWYET0Fe>#3*c{mM7bSSO+mfQWTPgbmBA%?&qzHZhK&!~^V!g|iEWe4h@SrK0fR$h2T#Z%9_C4gpUB2j;gl?S3|C)e>cz#*3qa}B`&SHiMa_3o2IQ66eIx={jJ0MN5gAx!e9!6vaxu!AOCCQMMBMulwgsGoca6f%J`O);<6YwU?sf_6@>f*CE`Hb<!%la@1tS$t$^9_x1dW^#C&FMuUwH-E#%ltD48h?`3zKH;usL6PtD@VAv^bi<$lDpnO48stX9BEun553~Lzb~eDOXt<<t8`AmNe<T0s*>6LnIcky_6Qfj$)6YoES1R=v5k_mJesaZ7?Ts#`*|941ZP+_wX4R5Ihkc}FTv2)z_&t}3^)ASHC~bvX<u{1(K^qfF~TAh^Nw=g<EjmR80$JzkuwpSmLy=y&L9QYk&l_cVTtEXS`eG=J@%r)n~V1cHs&s=4KWH8LlRNigw1(o+n8hoX~v!h#DtQEuQ);s;A&B|1}m*EcF~WPZs^J5uK5)n(dypTj)_a8j-rnQ@-6lVVOiEnyQqmd=GM3O)CsB9_t{E0QI*Npo48XBjeo?N{J#z~Zn1rTL^6?gj;DC?+w!xb*jbTpqqmUS6L$O^BrS8;Zk<-Z-mQfG$FyIZ^SRX2i4vwvaCM}%d|9W}oOV&OGg9bG*KD^{XeiY8Tn?+E+cz0dZ5}<xbszRdsK}sxb;b5t|7C41-;MYVm{uxOJVFdf7WuOVl~I+_w>Zd^*z(Yv`C=pVO}}LLTiF&1yhzqb3#jY}u!<j7e{ZdkSGIRLO<<dRO^ezcZAoggbxQ08$7^QP4{6Mn3We#P!o6Ul_@hn7OhFKSv6$P6@f>HP`~dHR!v*0ze7s(2`oa^cpgxb}PQlmIsEeFeW{Ol|As{zCWEE6ukLT;6DEd(F=g;2j-Xj7!{(Ke62qL5nLzT11?s`GU`si^9Ub6>1`molku!0i5_hHZ2HuQ48$*=3<mt)Pnq9#*Q(TTQ9NT*<#BhUXNW8|xWUJ8s+SJ>0YSqQMnl{!zinvo51$>Km^NTv6mFej^axX4F#w|!rOAeJqb5ovRAkA6$kC9+7dzPGPZs3VA;{!m?ripo39mdM8ZpegwoH)5GrcHiDG-fM$_5R3!3$m6c3zbYf<2JRYXn=Bva#)ynE+GW~fbsq%b=Pr~Gva;NNfU=*rr;B-JCDOV*sjkhacY~J<O4w^WNGBo}J=9N4yju&9>G?mO76hsi0jbAg-IX6g>#%Gq;+KAuWpTLQqRD`h6uJEwcNC{h$pK=M^NXA~4Skr_{^gknraf%B<pj*VpB#A0Z$u`~Isp_eNjU4FOZS(ZL`F@QrwRaHLJQ*wK&t$~8Ptg$Z_X~!B9E30-2$iKvEiO}LSm}(Sp3o}zqhu+V;Ak0JeDO6SL}uFx-+)3{GYaUmGPu}0hoWI7I>*c?zj8&trFlHDgcT_#2To=7sp7!NTu_P^BEqjz+!k}#Sqf;>uhAixbfNzd@z&&&-@8-r&<QQAL!-h8?Lc|N9>*J=UVe)`~kZxaHelBH@{yJ3N3tT=Y?9G!^_INNg5f=E_cMv{}uvz7l3j}1%HF+|2sNU=Gy@(bbp4;gvb;1N?Jp~B_)06OgzFA&jgj0?62?{_<AUB&6Y&t{cYfJxKU5{$J+j>gxBzwB256l73>tu0mBOlKfS6x4J)NDmwu`0pbK;1^rh~<VLon|&L=QZ2@4wKg%JRwwRmi4?Og#I<XiuH-K^w94PBY3=i6n_$0B#?FEa78ODKm%7^zuu=bZ$*;WV2o(kMQ|g5Puv@wN$(t<i=rCfodR6AjayI$7c3ay+3@#ef-dx6$0`T?4Awu{nhLZ(w&&8ob9b$k_I1C-`+MShesmbC?g4a~1>*X_Hk1n#YEA0-vIj<y{od@yQkmKi+c;UL%N*giS`wXL@ZoD7EZUxq=;4IvMnwmW9Vv``T8Dbp=_NkVuxF_l~X1x6>tS#D|zrLZ9$nlocr@hCPCPSpB&v-`Y|4FUq4(KxV7Nh1w{&TFZeZ0+(tku^No;QW54d{(BlKfZml)ggyzDQF7li&0r*X<|XT?RI*aTzx~R<wLUka<RQ3M>>R0|ni3R3>AXo*IMu;MF^~rcQX0$1Ei?!DUw^>FR`4iQbJBAu^+~op(A7`8{$*lkvS5M)6>9fO-_`Kxpm*K~WZ)qA$rNUZ8~)r2lVZvB+sb$2OsY)l3uEs&=&uj_I&QgH@8YvEyLjy0Vc(0GIlyVVY*HB*CL>0iPb0fgemj|7KEqoIhZooIK^3$38TH;%dAu0OLoAyizhS;EW96e?`YDje<7)`$mdx!zKCC=b{5~wi`f3ytiWC7YM7IaJp&5jdsi+;(^cR&^n?E>i=|pk<P3fr}d>{i?W*_J|r{@^Yk*0mju1F4$VzrERSk$;RE_eh<n)Tsji^@U^gMSGxXmjrU7@fY^#6GP5q9Bo>R;XdSYT$tJa<Z((#Y;AE5(HauUfU>s#*FmU@W*ZwL;2QVAP_2c%G=MMDAxFT77|9=poqT@O_7&65l!JD*T#GwV{C)t9{vD?kSN;&2i=4dNb0TAbZsUQ-J+$8Fb{18{bp|WM*W8rpwIm#q0|?m#m9ca)&L^zf@<6JCCU-~)0a|J3G|_2Zs})kEz7pWGrw^L*6Hc3-l5lHEpgqP!5p@#>~Po{x`r1KmZ@Zb%o_=nBg`av^53A3BS6cIElptW>^%gTAF%AW&2KSsqH4U<f)#oA<LZAcmZQ6s9VYP)zz)_%J_aGO$A8a;RH8tq1VOXDn>f<QKzu;`96k)6Y~2}5x-HJ8>Wb52BjV60UbvtUPt&{(OP0>FG26@XUuUTQC63f79ShuF@SgEmQY1MTZcfE~kI+}D*f>gX@L}7RL>13Lqk`rkvj7_S4&4;>?A{js4qD)*?{jaRVg0DuuGf%VH|1Ed!<%2u+~`8fX~hZog>ET5r6Zrqpq%MJd&~w<q`=lcj9WbAVaFM99FodvD?0I}Ynn1xOyLapdIBSt9QQBiupDBs<JNe84);GFqnuy$JmAL{J9H@O7Yi*;{0b+yE>2cdf8`neI~>|op0Rw4S4S!T3W;M~P#c&x5h&1tph@`0lxL6B!h&`Ae#g%(mkHEwn)D^w6E84}r9jrO7rODn7Fk)!wL|5o*n+E~gBBRebD0t&Lbw<}qAv>-8^47YAWV6IW^f{Hh{jfDE&pyl^l{z11aQmgCv+}wVC00x?rjB^&Ft6x19mk=wyglNzvt!*D2~vjw2vLmS?N4agaTF;25-nb>x#A!%c)$V%;Y;bl+)=T$9U7*ce~`%(-Q5A=vHAr4$E)h=;~<;Q^-|>XrPk7e!e+L#_(pz7Z`$iVt%Bouxo$9dYw<(_9LgP8<c8WBAIQSb-4yiE@Wwc{}WS_lz7VYyb|Vf@V}e!{84*G%-7B+njZ*^_W4NZw-X<1WyKd87tf|LuJsk?e0+eYfdoojq`6&5E>F%O7w2^EHEa|d^#fvMXw#CX%i6bzd_fhakH~xRhWFac5u13}?0j_8*_kZFGW2jb;mT%|bdey)zC#^o=~PywMN6*pj^K4R&w%F>#$Gme8zJyRe|ZWg#)qnz^DzFZ6lkUQVb;#4X^lQHBYr2_6B7{j1%UqVs>vV9Yyn=&3}cGy(x~=9&sjyKM2va@<yut1VO0|~*q|`VhAU*Tr&lW$90sZ*1O9q@_5}j|2ff`ruN0AYki_;0PCh##iLR@QG`#5nWGkk>wK5dvO;-*>VDQrtWSGb6BNmGLG9{2(r%0i0KA46eYD8tA?PFOWvS*lC+YRdrjWE?lgLz`se_U4yT;<>S#T&X*fct~Y_LuJn(mR!ja)GaGNx}hM&hs6v77KesRdvup&x*LX->AX_Q8h%4XDwgB2PgG_GKO2o+)z{Izp|pT)`2Y&FMGcdOl*!I`FcQ=>uwNc$dZ80aJQ?ZBn3){Y4o#<a%S3+<ES{1GBA<aYQio~MSSC7&^R=gw&)rgkx=d3n%O2Ru)`!NsG*PU7-@jH*o&)TF@igi+Q0%Ef4i@*<l6?RJ;WpT-wmR{ysl;E8r9bUDf^w{2$f6RLGq^4WFhs>REC=4RmJ+uJ2hwjuRzf(&0tf0M7hMva!^^gp%L1Oh->uAFy%3Ft}6}tIrw@$98j2l84S_<&eaZN1sAuciYL<ESRfOdZP^JdhhEX~(pRln7UI{&i=?#ECEfMrz*A9EJ0`3CGr#D{LO5zZ&un4QyXaV8yiE7lQ_ITBT-2$u$m@8vl#~3q0E4L8YAh|Bx#o{0d>ojHCcOj0{{Gf2o2Ttw9t)jodSt_Q%<jgiUxI>+j`SPw;<*LJnjcu9!ku_lUu;E7y#Qq$^@Z`3QiFsB`qNBzU%J{NCd`j4ANB04hdQ!%i`_kfqk%k9(cdW%2yTu|8Ee?^xu7|fd^0+09`;C4$`WOt(ln2>OY?9eP<A9e*vgBx|7oG<+*x$+_9O;U+e&apcgwfGW%aklFVXcF9`Wz3O*6kMzI3>(E^Y^^Q+MN1W$EA1`P8!BmCd+f#`X`>En!)sgWze7Hl;Rx?eJ{Q@bSRDxaDJg^enK1c(PQYR_r=rxY8T)0Sa4v8&H$}Gh3V;R1e<pdSKGWmr~lRyoY}|K*gcUu$*ON>M7H-KTOCUTy6fSa_rqC=`1HC_=y6H;)ZtP8(e<N7hT2bwydkI%}iN{7X2wV#`CAUlf=4AQPAlMrb?qv&I0%OHcIES9xf6aHtkM!!-4m<?u2{2CSGc0j-de@YnwKzI6r<UaF3<Fq|^e6{1Ul`)yrWj=|#ns$O`j=2OfQ4`OZ;&99+hcy-_jz&8rF}%)!1?E8>*JGO6rlxKf7f)WO3)j>W{q$@)_PxtH^1&fBLH2dXudC}+;p$F3sPX#&z@$rRP>i+{x`E0`yqAc2_Ia70=s)0C|DTDF_2A;P7j!@xsttNp&tI!+&~e#j;Zb&y5vMA{Ppb0R~xN%WkAOxoiSikMi{-qel6etGYjzA5I8SBK16HGhqyTksNOkE{A;VoDP(eYOc#HLD9e@;Em@2mOPniZzzJ4dw=jrUjtYCghxhc8~D0P#efyB25MZVe7tb1e*QtCUtG!ZH>-?IE~iF><e|-Mmp8bG;(c)kGlA3YBE+C%!Y1XsJHAGhV7AE{Rg-25`V4T3=$B5H&W8qJra+S++<)E-J&aOZy>1P{TpHotHach3u!<Lu3syH&>(LZCU2e5!cQcsER?JmY1g%pYPfvG9h2G^Zk<i@uL)hj@30t~>;)pe<zFhU_*<!&qE}OKCen#~If9PgvA+?qkM`4A5m(NfU~{$hEFA&{X)2<_rB_i-cg{*~?Z6RoMlNuf#raBfAnP*Df5D9S#CYl#-6)4vZ~3gA%1oxmig{XpHfUrymAzQ%3({&(3w74GzGe~QWhq0DF|qQ`gKg%uvquwxX~;3xJd~2(J(Xa4J#poXhBmwQwxoWLGn)?!(ZH$($F6MH{;qk1iRSy#5iOvy^1Vh|h5W@6B!qa*oeO5dsatEM$_5bOQgB7*8YP&g+iG8fx>puT7F2{`)wZ!s++xI%S1CJTjZ~77&sXGoP&{H-VHtkKS|b#phiX-5rjNeeD_1ABr5)s7+Y9jNgfHjj$qchsewq<zd8+ymEX6|!_19rj;X7Vf)4Q!VAPEnhX`~eIS_f3@a!}avF1(0$Om%=BK+<Uhi5(TRh2bdgd^P0fRYmAh$A5q3rJWik>-Wb6z2KgkZX)RKc6v*+SN~Ua@dKl8gv4jnJZhri9w5CGqjmD+g6awH8^(9o1p?ENbUJL{S8Xoj%k^zt+5D<Pp-k5ml0t|OyYE!_!RQxq_5A=VocFfyNcZ#QDRNngmdYb_I`to-ebAYxBg0;8xdYeg(@f%@5G{~4-d+?EYQ1zmh~a8-vFCvfz?>dbCm;tY*jAECrB9t0BaZyv;pCT<QwPgtiBJ1qi>y!ZbO@x1*sPdqC-x*oVQ#%qsdvmO**>}D9YyX?=))#~xli&05mO0EgO=}owz<keWlCURKEmWDr<nKES0^Ls9BO96&qSJGm)9TuHF&-7HtG0GGOqCU$u?24)Zc?~5j-D7#U!I@9u>;_ewtKwkOERvV-A}nQx{MlV9^Rk$<e0)A9s_9XLKiG)`-USC(Xj6-msJnC`3%fPd#x2194X|^P1B)xaf{CRZ&PBZ@p;?P4P6;kN<)z2<CI~>o<dI@2UUC#53nuHEwT{VeuG|N=V>!glZEX#N{Ah4#gec=1-kcKT14gO>t~wTuCgof5@7aUfWh{OuUYKl6`Qj;q{W^n<al2x#>bp_8CzMcE;-1QKpf<FexVW?2FdrMkno)gC$RKwS{k5Jm-+Qd|Ok1+IsQx?ruk2i^wI&)Vb$lDF*oLy3=&_AK`fDvpb4+vtOsy2C<GvV%jwKm~dk-DotS^OOWLgm9xH6_C0@fLX7SV`P*e<SG}`~6~;6+Qn1DNt;46RguH|mTrTqyTk0E4TL~_4cr(cm^h9Jc4Z?~+&|KXmrym=RYiIVI60QQohX6M6^y!SA!n1S&9G@?BO{YFhsoAzMa0tHzY*-oPDbObfIHD&!d+dkNTQ{t*c}_jqv?Y+UYPB$Qfj$lXdo&$F)E~#Hx6WufF^=x;u5g*-EcD-tN&Ews!R8&-XGDU0NJ)DlPKM@tfvIZkgJjS*3~9N}1NgTsI@NRzJdl(VUEJv&yg@5roZIIjYP78r0D{s@C{Hq8W?=<^%_C92xPQ33??7xJ1T)MIEkL+*?afYiG~ko?$}pwM3L3v+H_&E&j-18XUX@FFjl#A2WWjz_S3hl+dt-fn-jY!X3O<Pg_`|RaTK#265~SSXjV>ZM<)u5D7<Q+Pz?V!%WsCmi6c;BX(lyJ9$G+-ZMZ}x1^uhhiW6-vf(Pa4BZ2bwjh{NKnGp7><ebRndkx9=7YSkV&LFg9Z<o95`6%s5dee_@8(2DXP-HCN$PcY`W-M$@x%qPIvOX0gIqRyTrM+Zdvn3W^)rzK7cM`JL{j_cUEzc=i7S$!v{5skjFe@FREva-{-#f@8$qNb&+jLI8*`8pPgPwOFCqQwB52sV)cIAdwd=jmco#rR_8iS#73pSi**b7}<THw;N~@XjiQ64?Mz5u`KIE#jzyP8t{W>HGl`qALmR8o-k53(`d&zNOsGm0w;|86I^O(8-|}Z2p%kO^0T06@7=eo6ao_+cyU)aRLfIA9}!V?K;qRr)UM>DySuM&#V~f^t|Qeq35WVdAs*dW<!r<VXRWh)7WQR+GYi1ME^3asrRB_`P+R@PjG_7-=6fp9!|b)YP}jY>j&DE08WY6Tk9=fiz!N7BeCqF`w&mzAX#eC$X=xK*Ej)W6JJ_v2K$_Q;KP6Y)>@$l9xLVsRrk&MOBW%98*Ee|ZhNcRbyO;OE5gRv;!joxD1u?C6<TzS?oIg>9<YU^K&KD+AhMp-;RqcDOcux!ca>a9CG3XA7?*(j5x!|qKVyordKL*qCzBrohv1Vo2lTBKR9jkv#ATucNfC<rj~bgA-WEszYsA;axldvB)J*cfgh3Pq7kaHaJ*-e)mGY+XA&qKI_a&06;DUz?43!RY?0G?!(4=~!PowjNBzK;X<)eR-SQF>${{~tjR^956zj(<WMK75cNExsp+2=DcDu$!HD4%Q5uc)ThoxR4|qCo_JKXgoWzPG7_!|bZ}X1|mSWy8gsT)y0_Cb7h_40Kw8AKW*_$iRgAW+6|Ml!$|LYhA5@i2`kk7;jzk5$|}T5<-VgA)x*mx!BHlz}))qv1{ru9Z&R4hYuHk`bi$UJuzQ4fz;Ma^K1ymF8UWu3tX=qHKv5}_N@oIm)%lxzkoQDbrn}%`z)P;UYdhifl7JsDR9x`Hw0XtbOFlcr3AxBPZ&6blOY(jEd3kK6OV_X4WFc=KuL_`<MT6@qMyuNI^HstYclvtzBeTE6UBnfEuoOa9n}Su#7!*GnC1?O;B#~^1yTvsLqq4!aeNrCJi<j6%>_It6{C-?vZX-N-XT;l{DF-G2?bB*eT(?(sw<->oD8XDXB0Qi%l}JnITM7YGwzXs|0#&(z{KF0cK>+@3F>i2SQ-30=w}sY+oL=`-fMWGMHZy~YQb0bVm=_Km+)+cW;2;SJqV@e++wZHb%mFBbKoTX8)n)<d8vW+wf)s0C*&41Nc8%|$^c<q$6(A==wGA5{)7tQUj0<U6WCUJzVurhBp5FGm=r`8YRi;OKEa^QjE9T%>zJ{)cA3dcg{mP<u@y}LTd6X-qd~1#+Lis$X$QVdl`)bJ)rAkHxgMB;Dpi0&#kz`ia+6`i0aAeN%At#rlh&)H4@JOzGxhZACn5hmxKGRhq|L50)1VQkH4yiJ8tu51;L+oq!qXzYOa;~++L@{uFhdV+plZD?AW@AATz9$E{O;~`W$4qj(ln8$)2sTc=GCeKUL&1EDIf}9V(#}FJ7>{oZ?dFUg>>*L5socs&m&}$-0wac!$39cs5MtgABLBqxaBwTQ!tp{!Qmr~N)`AHMil*ee@0j|FOe)iukL+1=%9+gW`~eY480b6NVzL~vmD`&yEyG3y3|VgHgw+(_H50eRVt{E-y;O36}n>I2D$Mg+A-XdgiRt^dZlwfl6>;<jIXOJ^av)5mdzLEC0&t}Rf*^I3k;%VmynOpel<&>tv4HWu)H1k^5-b`p6=aJ`fXNM{4@~wxNTTb;WB=>{c0sYgp=8*9<0>FOZ)yVbRbz}Y(5=!!XJK3GZfZAzw31xPMWh9lNFjCDCf=84Y%A$&#_GGM?xaPL`74RsmCc-g!^(HzRiCYi8xuS-@neChoNF}T3!*HZ&?D{WvpT5u;>8<p@}vqg-fv7;is})Za0KSa^+(+(esRnrIrs0{f!39d)%fuFU*wbRB47&wtmiaW|ESmC)R2s6zR!&PRh9LnMp(iMDj$royyJ&qXiMvZ+$<DLO%}@$6HZ$u(w=qw=s)+U>3XPaO0aa;G@bMj)a=Ux@6$9+<%5PPs1#6^@$z#?998Di9L!qDWS4PJO|R1cVzYX@iVK87KotZ83*L?;W>#1F1;RONhh^J?uV{+ekQP)@e~PjkEo))?hMP9q(zK{-)jig=jNteWuqXmg9y}n{OEVF4(C~DJklU82ykg-US$h7C+aHodk{hM^b$n*&s*7S9?*(Z?p_kcHxQxOse($Ab0&aNM+e+R`yKA(P%&F|r35V_4b6eul=RYSu+KA_MdS-Ydb>$TVTRtPWwh@-glLYfs^(N?1*cyu$*LLi7HqsTZ{Np+f^^QEj?brq75f>|E-1zKNVhj<j_X(MwduX&IzZn+4-0fZYm@0-{=b_3;)mgaTY8T#2q2aFnfh8S*H|1jFjT2R7DM|L7u!k<L~S3Dd2OnKMt@IK$}}zwa#jW4*41vFGSz`%5tM<9O{qqU;Hok+(uV}R)9XX^GjTV})ucJMU)|U7X8Q$}L;+>BDIzDMUW#hCc)g?9J1d>zOvry7fl<!xQNNDWQi^h+8ir<0b6JUV=o~Q<PCKs=c2@f@^OQpWK=hDQDy*4BBT2StV?@e{(^!9|1u=NfLIk}O`gQ&iKeS>^a(H&NCjRuWNQ8jf7yF~Xj6RK{ThuBKo?0tI!{0MQ9RCxE<yuQrOmK~y_T0(B5-!`J7e3&X+?G~%=872r>9V@Kt6D}!8bz7@gA6P4f1r9DecPejKovhy6P~%PB2a3U3M6^8Ag-;P+O;4Ak&-@2HQGzG7XE|fgM@ed!Qu^R?WZ_nnhwVg0lyL2VUx`<0XqL{hN3IKPR@7u&|fzCR9MMjcf4n?Lxib_MUBG~#-i6qO;v$Xp|WT+^lVAaCdL{F3d=Ko3=Vwy;_@OkduL$aF&zzDfd5+8wE#zO@Q|*Op|W&KctWV3MLM4%<Q3%~=9mV>>yVPT9QYuDC*~S5dWa+u4O#-0H<=7S1bqSJ;@%0=CrPPoSr4485BnztH^v&4yng0iAea)UibqE*JH4@5(L4Iu)|bF?`WM(P-CPesGQTiNswxk@P#_vO4wYNN*&mOr*9?Jv{BLH6OKy~<zA|R};F%sqSyweY!#d=IP7s8?`?kPoHm06yJ@L>c8?6~G?J!}M36XF!Vwk?&oeYi7)&lKlP$@i-y1c@P42|~4=h4NeSXU{lNDRbFKU2yIz<&JC5JOS0`W&xDwNE!y36sw}L`P4-TEuW`77^U;)HGf)F_}U>ll;daB``fwxS*p3Jvl|V5citDx!82iI{!*@`+0RSZDHyK9PcUNkC4^joG=VTr-i*MPX#6%b#UEB*i;XoN9#izxamOyL6@^%R^Y3rT}DF#+G9YCX{1+#<Hs!T!fA#7vEowHhwC;dWNEB~_6B{W=JT`t>QPux4Z5A(CGPS>Fby=Ml(H73Cg|af!WWRF?*pHa&Qfafg%|3rp%|?OrZ3(`iR#|wv^3}T6I;iFV9)+sLnl=<X8m7SlW9uhw*idw#(|2`*-k)DW0-UGdVg(V3vKtE#D}FEyW+t{3xZW;7^<UHssC2<=*>|E8@|}_TkhQqHAm=gH<`Z{7^2D=kM9besF`u6pc&q1V-9Nsg1Tn28NCyJVFXQ#5u7tDe9K0d2s3;USpum;Y(>-PXphF3erLCr)O881W=r&`dJ$Zv@vdiGm~3itSkgeaHttP22<*t5eTl+>WvvG;7c`2v@+zxiYI0A$3)!$oV*Ufcg}NFkv$uky)2Vzn<6>0pUOSF|`l1tN*}?sfMdN@LyxQkEL{8uyJd={IeROAeF%Oub%}o$|UUvp&i)$SbxgKhz@n??qzUNo0;U+LKbp|*qBTxpvqq{`XJ1hql>+t2n{}7<6*;*MGf#Y`H66A2w@42J_h_!)Q!D4)Q0*GlQ4Xp!_vPLSuU7sst?&aUjs^31yReNH6MYIbJT#+;miU~Sv;L^?uk~V?8PM)YT20-u2y4aTc8vaNvt)KmYz5jIZ>-+XxicJ<eWgaI6<Dn_P%UZ|#beZVLppMvt1~2w%*a`CcUU$2pmcdAKup#qCoZ!eG(0v4J<8Z;^fwBN-sdPPW&(v_h7i<w$CcUw88LyRL6GAXqM1G**w+-K}n7-((TPvwrfH4^#_!&I5g~nWCz0eFOcK~lz+~hQBT9&6H`861r@EJN3lP{v!_X=7BB;20L&OGR@)Z0t^s*(T~07)J2nCwR)j4<>vQ$}sF7)_%46;-(siL*={vFQbNOMhswyG-lLP7e^#o4keMUja)plSW)$d!XvK2RZbi<6-O(EdS_?0aBkqsh^jWN52hSIv5A`pIsyTJ6WN9Ful;Wd0Rsc$cUSuPf;;3F9W{$oHzIXBZv?oqfYPqi#8O3TU)3K6y6Vwd3fe8O&cG~0*_M~q0X9+X>1h@z4ZB!I2U3-=-?w)6tVH+VOeB>UujPp)r*1|^Z>f`OaC)OJ8RIy3{vSr8=;^OrOD$0l3&$85b*Vgc(0l(_*k33xJX%)McK+|yWi>$LKzYZ0s}}>>jtGY_p+V2LStw|IIkNZWWr<%x$~*?$hUtBXWc((E&dJCp<85X@543RfMQ#@zmM!P8qtHtzSRp=V_r~Xo6o6IlPP@0<<SK{F7@A}mdOT<y6!+<GT5gS@jS*k+_258vkQ<#U?4J)ylltD7R*quXR<P-IG{?A)Kiz)BUeUpVlcDY=l$#F`L`P;_Ma|cVk*Rs)4y^O&!IOxe)_5T7dPNGo^ZAt=|X$Tfs7^qtxJR&wg225tgu#9J7|gm@Wj9ownD$F#*7|6;c+5i(hL<RVeoYGT$|24K_8R!m|WU)HR=>yK+HghUUisOZe{HCIRQFGu9iT@MF<+~U5z-}Al{bD#~pZ5lX5Uuhu|dKUZy50x^G%Ey73%EzwGwM$C^)a2PS|MljacwHgpgVMQLZBfS2e&qu^ICK+2%CEw5uQd#LA=30SrTp|N8VZ+u7#(0s&Wn6x>Pm)h*dF@yejFtd_H!jn)re&%W4#BYL8{PPf~tV2>|eHtG<>A9!t_Blcv2I*o_i7fb7d-QH;6DfoFB+^M>YP#<4aE*TJm}g15w7SniBE6k>)&1+~6}d-VA7@nZ=6DfhO{>?q-aSC!2Uhl>Ew{1*8+j@2quD-9-X2b{JA{4AasLIq_>O?(s){WynUS6~?B=j*MzIhb=|hz;H*d$zRoar5HE>-Wq#ehgYI$5oChF-sIfYf4^Bw0L<Kn?SUZiUJ-*{Jiyl9GCigKT-Y);h=5kHIS_l{3QnKj&@3Cl>V8KZA-Wc8a;R7#&}!5{v{1;U3in`lOncAgp3_^@FUVc(-A=sKX1kl&$-O4Y}|x%Ehh54|HTy$xlghj%D+L(sz6#q_P6i4OXYnMHbiE&85>oJ#0*99y)-v;u_Jy-~CFsTE6!+#X6r-+79d@BFf)P8Obyt^LLRUM}*Uc9jre`r!qBx7Lxt$V9zESOI|Er4G^mF>7GUZjc#6BlPwSD-!Yek@APRKxO)pN6kz8kYMAmIu`eLU0+9_x2BV&^g1f!RO-a8mx|P~FbJ4hI>|rs56iR>hHaCNA}5hgE@0kA=}4VUI91orK1{zI;mPbh*(@>Tf96T{uj}~3fZ!2lO-%O?>)Z{r8DP+V3mu%(D$INOAipS!ZW!^_MUiW?=g++J5FHiFtP`TC-yufU8wus}#_^$`+OPDojm^ydok5ph&OoM?BBy~b990qZ%0E5y34s`0?Hmuv63b*!g`tL9DJ(C0)yH~x?My`4$A{P=n^Vr+U1j`ig39zet;yn#ps{SSGgexGx2eLMg7pa*s<I44HSJt>Kk1G)q-1}rw<?^qikpsQ@>i?a3_{5|7L)qc=~sJ<fvI0ynL7(YcYh2F*KIabqIhYv6MeO?9rT9eP?9UM(WHjYjjrVdBslKxmeR;m$w}}c5{{QC7tw@2qpY>Wig(c!(MS3UQRVzo;mjiV-jVDP@{0XMHJs9nXrs;oZps;@cd($}Xnl`4dc4GKQ<m}+l1^Q_wm!s`U#{b116Z+Tr&(BlouyCndR=&+W;=6aO_f@DFQeb_(w=svM3GLg&%4$V(Qd9l-*3G3m<}OK<C!Zv1Gv@LLeoyTRRDMQDR^4^1-u88pwo@=h5Si&dJ>D{ux0Ck9tw6<Mtqm~nPp>m-+7Oy6@-rC+PCdP)an&c--&omYHELI*g{4jLt8N9q^<M;+^B!O2ErCQ$(O(G0GZ`2cV6i=;gju(ncf$=dp;3f-G3mFuFS7K&jDKRF?fb*;?ZyX9&dLVXFL3eY}q6ics~EVvXJaW=u2R&fvvuGf%hi6<_RC^WF+EQ*2V=^qwpj`Fd;l&xg3GPnKh63dt966g`d(8#uCmiZsjV1ZG(X4!u;Y~wFP17P9``EuuU9`*nSW=Onsj2v4$t)A+~&gQ_PX^e!LH~3Qh8Ne{7ZUTn%dSA8?T$*SS?7%3ki<jLuB6Zcyq&lczySN%xPwn01~BZ@_f<jJXZ*5?yuHY<QzBy>_v7ta`4qUhfS@@{x^F=hAn)h<C^)BX2-S79wKne<T$bneKkmm?xQ;2WIU97LEek(<luj=J+J9Zcczao=acrCUEWB4*@hd`&J_U7JZuJXs5TEM^uZ<-k!@KLZqW|t#J|}1;4aTzZ27Il@8^rY%@TX2o)<03NCS%f~gp@p1rD>zn+wJJ=?Z!S45B@Xb=T#lg91J(Vh>ckwLOeSVE);0EFbs4c>=|_lW?HX9nqQ`(Hk;H+NqK<?E-k&{0Z>w}Es)EpeVmopsW9ZKN363Mrjp;W6hOz>v5+?P3EDr>FYq^&r!oM6=|Af`1&kDsdcC5x5IxV6kakf<OK3<?+3bHjQ(CWnIc!fWOff@XLZ;abR^Ko~cC1aOo3M!y6B(5mtz2Y)*V#6=Wh_*7lWX%7UW5Y@>8bH<6^<OmcAcKEFJiTY5)<N@oP`fJ>7$Ep13UDV~$$mn98wkR{LoYIyiI_nB7;t<=dSfT-SCkRIYM&nLTWanvqAQ15A`he8B#`D<+BkK0XQ#EkCn{AkzZhsZF)^1G!e3f*pv6xf0;5QXIJm$VH&t__8ZB?Pi1;Gr35)~jBuZbDUpXElwW>XyV@zWD*WbD}pT&{M&Bss;MO9CN(5hRf<gq;98XA~IxV09Qj<y0rCd+Ai{*2fM1F_Ji{gF)iK>scNFh!Fxc5rKqhbS0GwKWLy;<f0{8SAZBNF*N(`^g*MSOIM2KmpFby}Z9VV}9+Zf-nKe{a#)?mrJ89b8mA`(cEEXjpoRG}E&5B$RGX;UUVpTgNGN>9*^R5*BTFZ+03!YGR^Et8mPA7v=u3%*H1js0~xiZZBLzu+1(Gfyi1_X5opsa>#r|gKhs>;7s5s2c${Jf&>LUUHMV7G7&N}t095WqMumL^tn45!coD<%5VKm9giWhb12XW74KN#dF|?Bh~-LfeKa)t~y4b%5`ZQuIY9BiDB;g})7(NZ|a)D!!;miX}kR!0L3YDWj)3Z7F*I(`rhA#^ujHVY)K_&5ur?6EW=w!<%UJ-8ZPiA=wSA>^CC;qx;yq<ufI&B?`sz=S@smC~8W0YSwLy*M+-Ty)yW)^(GnoY<6Flu0pasL9cDBG=#!#NFTrGpznK7>eCIg04CORF%<uQ1SCb-%8}*`hsFr#0R+6o4Z18!*YyWmD*5K+@*VN_v^3bIe0@Jt`KlCPf*YQ=)_T!WR>w_u+(O3uL@6Bou_=5M>uyKG)n5y51LW(9aAQ4iF$f6YCKV>&a(3HcWCzYXa9r6C)5MJ!JunZcIO5y-6v^UB$Fz`p*HJD$R{CZY?Y7xlqRAR<X7SGSgPX?8^kvs^su44P{9wP~vnEMBxPw~<x|EdSg;p-=XL%dwhQfluLHc~9Xh?#tLEKe(So^m;ep1xY`N5;uOc(G|bet=WxP7fmkgW>7(ofeifZK&l5XUAjgxpf$ky;o|t<s3T?0zIn`VTv=Z!K1C1r>1~Yxv@zfG9gd2{K12siS!i|B;)GPe3uHv+D;9P~-0YV-{ROnv(!S3NgkQ?AJGVF{*4hy4t)q_$#dK!J_dzxDQdcJCa1XdLURa6cFAL1eZS*PSALNhv<d<h`Sr<u3X+87gi-iCgw;w78@Jho%m!HrX2+>vi*Zl2o>bPmr*uosu`iio7B$a?A9&ZG^2p8{owfkOWKf#Pz*7+9HYjE`!H})xojDk@_|c*@v*nAtmHs{FM*4(6KupNep-%EJ|Rbz2v<C7MASsQTjfxA<xGRkDkb+iSk#{b<O0ryi?zxaS~<Y_|I=N`e4t9eqrE=b$JVeX<Qz}A#>ktO707}mKh(ywoZq4fQ<9Bv+Z9JfjzF$Cld7qX>}$K_=gbV<#iK9YPKwmGra1b+?1uoYX<g%wcaz(BfF*F2rgG1D#D)*Xh#v1dMIlaXdGZTtjdnjeG~MjR`|V7wXSsI_%39fFrIw?4@MCFzvJc0Xd#bTvQd%-EV6m|Um@xf$z%?U|BfRDEkb*v%v2uU7>WGjkV)EwAv_$1VY9{KzEnUhGyXBJ=Zb<LilQ8%RtQ*~)KWq{8;=zr(lWOu2F(xZo&tKnAmmD!5j=+Gy*Q2$&%K24uYiWyP+<#gMifL^8^$;mxt`=^F*mPf^2z&(urrq;_jc?A9=-s^c2mG>!>ix@w#`Cd_?=N5DR$(U@uYD$HOxWnh9}Hr+p|3JdSax}6sK9-4d5x2J@HINLX`H0BE(RWG>jJl;y2(Y9h5!5r{c(6G<3|LORB7l9D9TdPT{%`~)1tind}Bwr3b>A3OcOJ((<aArn}KN%E`&yOwAO$b+No8UnDldqJX!M)+}#w0c=*wc=tr-D%v2i8*%s-J$zzwjXd({^!*?+;x4Pk(U?3RJ1;ebY$)ra0ZP#6is!`jY9}RZwiO3Q6t<{K>D|!yvn|OwP1z=0&+^rbNbQv;lE$S8wbByI&-XUhqGzRBT;+G%Fg~el3vXF?2z8*&Rc;XUxtbc1^Byr9k-{+_Ov4mlqx=qI>tl)jrxhk)5i5Gdx`B+N3iU9_x<>`TX9^Me0zdwFRm;VFsM(n~`%k*u!mrN}$s>z*uAeJZ1%tM*QMJ{@>)@})#th=Fzgx|sY12|d#L*5J`kXd9=1stI?zaNkq9#2Y*mFJ=8%90n~&g-})9-zR^n%WT*7dkRoNX&%oYGBbwIihWsyKP`vlKon~+|JZ%VARuHOo0Jj{%zfix>*L<l330V-^x!b+56*_1uSLW`oBoFdI?`Zis)QVyr6%;UT+=;$uSCnPe)~gKttVa7kx4^6lhf<UcMtd`zjx_N<#s~0NP#@X9ACxK?7teIMz2)UEiAZ5dT5yJEv^A+a#hth_go}f5GbpfklL2qxCM36GfFeI>=cV?ESLENnKfe6n&riV5;ZiB>Qqk`(`;qxJ)bF7o7|vZ=#^1kn^Wyl%vB)@H$;Jg{l6z0jLs;QZ6I^v<G*di8Jx6?3JfuV?a*J=+jrc5|X=~qL<d7@F~laNu?d_e$YIB2)?Jmn5%58lk_5Y!^D2Zu%(41Qy<^rTRJe$u;810-W~Q>`zDL{S$9!Dbs;BYyX$>dmuO8%wd7f>LW%p?x=iGpJXr&ylJkDT_r|BVZySmQ$Xs(JAj=gh0h@q9oIXyb|K`HoeQ+vllPNP1S-C-oYF<dl#}rn_^#WnSpCVJ<4aZnI#MFo(1=7yqGfBSXND*><y>WT#sWkQ}#vTF{E2d<wA%fuO-tK>D+7ve|F8+t~5$u#SR!kix&}(gXY(YnyiUodt<xJP(R#szy9>|_FD>n8`Cl`hg!=`C#5x2Ih(G!Rz=Q_N~g6=Ji+`RqIbI%;jr%z8UPsyvwtf#Dg6{e-WCE8hC+Q(3dYvx#Tg_JFv-sZhjTaq8$EplPB$`U=<NRelk&))Z=f23T)22E1$6^<vto7md1cA{>$g}2H2gMqUSakL&!*`{C1mHri|oDIIes}{}c0K!AF>h@c&0IhNvs6HsRK<CULt5ZEL-r)iCyDdEhvz&{?D`<rkiGXy@q}?TgHZw2uQ1MMNMu2<?Msy$wJdMr25{DtY%WknZb@r#OMobS_M&;g(sm(V}^T}D5motuO|L9Wefm+G^^$FE~E{*@_q)cA!-<Pd7paD5i8<;;S)`vv=@c~6vhIm5p9O`I$easA#gfej>$UT>&D!2t3NlF^3en69CrO&X;KetlgG!FHY+0E6gUF(GD4vhc~Db#cSH~aK<h#db}>r@bs!kP8GGfd9smnNc@5YQrg5)-{MltWR(i|>V<_9m#`%txqVX86H-PeaOQas}LMc_Cf%<${gV3F}cW3Tz6QRh!WFpNEni(827Gx1GK*LNm#rVK{F@^oI_zeVh3!tj3t~JAqhz+Orc23p;r>QJnU=J&b$5yg~1sBkZN*l9R+g?*a*iHiD>U>Ht27Bkt&ddVBxUr(rCi#;8*vu_&zGv`i^#X534h=SQWEotH50`T%Hi?v;_|e2(>Ff@jk^-yX91mQ=8jn2~d@BZ<M{*KBz{Q_yoDk$$)#0Pk0?w7j_7{4*jquQAArUFPl4U~^Pn#6Y&OH|eICJ|wBszFRd|6!nib51e-Hv&ifKuEKt!YwPOE7T!enDzmDDmCuiGw6XMfP%HIA6|n<u!^>58n*cTF@RVS=?|xT5e!vMBd!DwhBYB!Ew5T^P7x8<&$q^N{x908l0zVlG?|b_~^cT@lVa`|US^C<~2?HBOS8_VD28ebAQ`zS=CUW)BM;q09@PN%;a=RRU{Xkb|7hvv_h~EJ7GOux~&3H*BK37(f8lMtt$2owQKIwlJfZU$o_?5myi@d$`0+TGKM8Bx(q1pt|8Kcv>@$vX(h4(bQB^d7uvrR8O#qlVNXv;U~$t3m)%-cwPg3bTMu?Xp>6@S5UFb3-_kTiG0calYQ#~2;(pr5TB)4O{Jc`cx~lj4Cp>}R%ccpVN+>=1!;Kt8dIe)v>+Sk;3|%->VG+9IU|yW|L}!^@wr)zeG)!}xHoZBb+(v<ZqGu4qD3V#RQB-mX3M+-2`v{0{{glmTA0?K<&G$dZkg!>e-NmCK*ZWKhU+i&5dH?tx*XR#I8WG;6tkgZYeNG1`UX(UW?5*S#*fYqGHJrZ6hmq&R)6gE;eZiDe(MFsobj@-gJ|Vtq~IK0zaANhGwo)jXHE<sF~4;|pcvoiN=iayI~k3=0&qA}Ix@Z2y>vV8$<-UXiF-C0L2C;XJ`5jvwHb#j2%vC4za>`M@jhk$oMFCEh)^#gq{zBYllx{+2A-bptbCzVa%s@D&CRu%fscZvVHjBY=Qu<AxzS&H^q~$m`z*H$oJMSxe{%O|uY|*m6^Ef@5mb6DvSYRbtCJAlauHB|xeh0G*XCgxVl-fD^0J26z=qO@TJ<g0r;O#5qxMzvk;X<m1%s0Hh6Gp@K6lRNZ%U4(kV_tL35b8Z*T1wK*w@I+#(SaQDYqRuq%|u_u_2-Kp}JtX`NNYK?E$Pm~s2x{cNG=D|I<Gyvy1-XG2F(Ng*W*B!5RXv;&-RsyusIhZwzXo?m_<|3f4_ZyU&J`qybs~s!zU+!T<mLzE`d%HJ1{^P!;Eg6jw-I(RSLhjEQd??rUoQ1($xOLu-g*S>3P$q+&d2|@72eFaudO(rf@M{7L#;a02ai*Hp_2QrPt(_}3S0^<0-q?<|ZqEp&zA5;vLK>ugKmA@5HZYTn{bbF_?qUzQ-?QO=X-N2P4Hp{s!OACC4L>B&eYw8okVC;XGV@_t>c4Me(;F%^;j}twrcF<}WKCwzN(b>zOc0%{iwHaGu=JwseMKm*9KKS|aJVz~Ep&m*RL7ja7cPa$Xn6Fvr9g?>$H&xmHeWg3J@`BS@wufZAM5@!{sa;Mp_^ci5r(?*+j0B%rg>1aHQ0AkF(#W<hN2<d+&m7^Sd-RbHWBoOFg7m{d4~Jt$ZaCfHZcj^+8-;%a-imfSCS{uD=s-nNG4rC#!DbPzMSv!`byfAX*UIrtna@GV3G2-p~JL0ww2d^+mOE##`_9C$&3{o#Jf)qYcs{qx-j&1*67<1z;5{qBaMbWq0pw2CrE>1bbO#7Kt+?HbqUxik+-qpmcD$6=F;l2bPi6;FnB{{b+55MzH5`%`OF%_+ShX@q3lOgaTG@^x2~jz1MGS|y!3f68~SKnWfFwHoD#~vTq!|xTh)C}<j^^|6^#dbmG`jnlPHQ`jlYK<@WEa(vyse%xGXCCv}ih~K*p^qjgOV9%oUWY!}yUa03E)g`?1J+8!18sF1t4q?T=8FNj8Ky1jZAZxnUuxl1)~5yJUl_e~$H!@KxQ}HeT>rN|)707eH8lxDQeu)pW1>Ljee}g>-a0Jwn&Y-O8EL>46&jwGe(ncrS`8w3L9u@&h70N@>)Z5E)_PqC%5Y6UzsTntSrE#Rvd;Jeyka6l{PUYa)RSKK_KsM<&mh&%-2z<%*w}fS5b-vJ7lyFQXXn6TZs8%CM5=WIESs>E4B=FT4c$lbKm%7-5Pk)tx(Y=d`cB!dkqh{ASa6X<p2V>RH42_CO;eptrygIXLp#{=h1okym5sBnf#z%6gd&BLY^P%hBA>0P~M!*U6$uo>`B*fEjTrKJK%=I#`E|6o+n>_(;NnE?SwA6Sj%cIt+aM#7xw1r#>0A?-l3em%4O;5?xd7#9be?ulnTBM~N2F7|#BI-bOUqsW^1Mq=EIzkhdDR)=xy1mOlB6EZ)(t6mi>c@nJ`QOIoA=6|FU2ZEjk@fOIHOF>iHwu=M9yNj$#Ia+26bE*(VBzpo^awSe7Y4@Z1XT71~CL_3CRr?b;DtLrU_Zvfc)9oO<yj~ww$d(Ho$jCqVIMbtG~h6AVcP-gdZb(&WLUlh~uIj$Cr=3%gPQ$l<aWy3jl0IKf%9<99G^B3DOaeS+3k_DSHoWpQaWH#M+zR+ej2Q@>xsgJ7hFij+__L-Y}ZrM*DqjzurvO*YVJs}T7+5982^&;8>UtXo3DYZm7!-mkrK6|ytT2-7nWw<9mv)%|CYI}1~KohAjEH~`e%z^;!c1btSNHo3uz*y&XL*9|?9T*BP!B0wV9fRsxd#JKQ|A!q;)@$E@0)9X+j1&~%e`SKc3S)U=f6||GyPwz*p&01BJL???O>?$`crDBK>T+-?ei26k&JcFdTt&;oLF0DP&}w#vdoZxeOTu91UhEI&j)@B47I^CX^&xu~wlXF9>btYAcQ6B&!sl|7cEtTU4@1%T+9kt2Xs=q=%dewnjzrp2$u7<AQOyl@HH=9`6)m4Zfs@g)$zg(J2hFe^9D&OnL@@ErZ2)Risie<|k0g=mZv{cBS;7I&y55;J|EWruv#!H<N`6JxzO5v^WEx0E7W5-O^w?v+IRI?&bJmC?ld@36OHvpEH3f6z<2IfQZ|yizKn|YP8bde9i1gm6H2etV_qMZLUBB?9_D&@z5&c-;Lcu7!>x4m<12Iz?!nW2)M48mkfAzq6@e}{>1s4(JWh6KyQjz5*L|z)qZQ6MD6pN?yBct-tgVYt+oHK~q$mnh_@>*CbiDBUs%<Z(AcvGMM?%u=L<a@T3ix++K;8JoL$eq`1Ia=@kB}L)Z_P(F!97XV4+LU5QOm*u|VM-0FPbcTGcQ@HN$m>-;(OCoH`@enq2|+C}VdJxGubYdlTD-lcQFg8X#AjRA9hiR*V)H^b-j}=AJP-c>RyyJ<Ba*MM9eGN=@>1tD_v|{0#E!~Pb@fLa5RZ@Ulxw|nYjIpgv&GP@tI>2Zte@2Aa#bxg7m&_?3**a(m<r|8u)RCbzxG&7Ipap%wcbkRnPwrxqZWGTfqn|~g#U71)4lq>bj35;$C`o)6fiup3YsD-Lg*7aR6xQ;{i%;^$X#B7sLsuKIp$bN<8g6aFsYrk<WA^_tt*`-BrMQL)TN+I2AY8ZAGq4BmuTjNi(FHDD8?^Oyg>Nvxo`doPLN|#UXwAj1YG5e`IizuYckZB_NYe8j%+V+<Qt2PFu(tyCg4@4mlf$a@@U|T+((Jo(I3c}AD_7WCgqK5r)|nUNi@+|*7xY&Kq%6OTysFN2S&Lr0GinK^saXVVDcZv54%0V)lT9m-~cUNtXaS2lSHZg9Q{g@aY6YyuQ&K=+$XcuS@?B`7_em3tG!PpnF)gA=hau3|N3?E7d}dd1_RA*xjRq3Z9y|9=A-oY37az4TqF(j=8Y*+_Tj&OiI?F!NWo2=a{gtbmKkZUX2^pxDl*kW2Pz6O_~*xVMtSTMZ_drStf_FQF{0REnS&=xtuzkcv1cEEWWWDqyF?1;)imX8Bm|m5_^r$fKqd}F{(U11n3zN3_5|mja@@n3IFR{|RA{cMGGvmV+yE_yoa^`Do0j~~M=>SQHfGFNMtTX}!~;G$Ck=dsw2QG{9SWNnAbsyN`^^y?7s&3mh(}Qzg}y({Q`%R)CfXH?#(DjHnI`sBs&#5vGwRc$Qo)K{ElhSBeSYJRa&(I=2b)@0=!!?Z@(}LCAoJAder<C2wnA77(8g=kpVN-Y_J~{g&yUvfNCM0Nput-E8?4Iaj9iFv?n#wLp!YJHo$WkPnB9f;*2|+MC_aqyC^pir_UbJZiFoy~ny*y+X=T3t4Wy5;`yhU-HF(+11+z$M+mRp;DhXxa0)=>k`60H+b;^pYv%^1Cs5v+GBA``2ssKs`kV&OOgqQ4^#&QOJqqmma+oPaxdzsbI-SEt0JDVkXQ*&SRi(SO_AXi~Md1gjx!ff(R^t;Rfj8liv%#?)1*b*u(muGe^nk8lYA$Hh4=}Ff)g-w22oXd3tlMUhEFlp0jA^}P*eJMNbJ}Dw}wcnGdyGhW4rY+KcvikAz)KxOr=XwpxGWM1l$HQ*v<$FhYcLC~T+e4AU<)_cDFF5pq878=bEQp|{|2SVGj-nBsNu|XbyYc20^Rn-@{Q1Qco38con52FbQ2uPHd!P=Dkp`jKwY&9JgBCYtwsf6YcK+j*Ym&d#0emLUXT|$>Xo?Y}MlwXa(~RBVR8Zr^=SZf>9_@ztnlzt*B6YubF_mCRW37oe6h!P1dhIgt)lq<Rv`@2(dlNP!?$NH@w2T!lfy6vT_bJfCKej!yne=_;1|JwEHv2F)aM&2-bA>%T#uz?P=yBL?VABSnx3LVG<&A~m^G2$JP=ou-Ajp?g73WAgUuK3TBtSlJs6^{}!2b1BU+^k!3sUvEn>awYU?keAwN_IyX9n1s{B$(wF&BG~t+#w$fHX&~;!=$slM)u7hjCl<Pg0?OPaa<#AIuuC<s*xgDlW%XzQX19LyR{6c8Dc*vQ!Ow*Nb?&vAFGhw!Kf@g9p69ljpZ*0#={FMj(>mluEJvv+MZ$GL-gq%L8u$N^_c`_I1Hr;ZOJMNzcbCUZnp4**}g+-nQJxs)U5z^;6~YFiV%{mdL2N`<?*awpWZ<n!ogRPzSLh=0GMAnI&Q1{2F?9p21ECnuR~-RUV<}|7qTKw+fKv1;%iiIbd%+-n41Q<^F6SA-@wtOC{rd2}S%%zsgB(LR&p@T$}1I^8eK#YC0qVw#B8Pmm&e64?C&3Bm6GdT~QiQ2>t0YRseB&b_KhiM%kJ0gb;xvCj&sz<jpj*Xq~_t7eCb$KpL2lSR1;PIcykhYT-22!1v569i1u??4_!d6CmDU>xr<<AW(K_IulVN=}8^zjS=H5A)f9$NB^{}pW=-!K9>aagb45-96O5A11c6=^(@nX(E?O$rMf{sEd(0vY_>!>u)Iq(AbA}M3Jnn`zB>*+ln?UEk=zCQ)qH(?{bc8={X2G2g)tY=X0?ja!|1|gvxlOSaP7c{1aROKRGb<SR|=r-Bh{b06yLLc(ols-Qtwx?!q$cZCQTHhJ{X^mmCdw{xR^-mI0m7l_fGrC9_1Eh((QVNDXd@1z{T+O%Qa?}CBso{?Ap#WWz2C4h?Lkq`k40J7wW3iZfwR6p8AE96I9OWK5259?P`kSP!P6CDGL?fiu7a^<7r)kQ)n6C#1h}8{5gYpojjm!mGJAMh*_<$;=Xu(eBAjIq|Pw>r0{`N3}{P4gAs~~1gtqnK+68mv0qV^a{1otNU4hx5=pycKauRgn^e>KX5S^zP)Xc3_<bdmf~Z8eqf8=O?%Ll|;wV)uVi1GsVXNmmBEHuuK}f*+V^6RY^|*xG@2A|4tA<=nF+Y3g?4TP07#vPer8hszo0Z+)@eZUn;54e7;f>z-50ANj{$0-IcF+~0C4Ap@xa#A6^p5^x8Bf}8>ZB3JHNp~&uZ$62ceb4E*~OcM-?U@IqCJwOG<3D!lQ$0nABeb?8M07Wq+Lwk7Z*&J{C3o|!5q$T8?wY-aQjj>BR+meZ}eJ~k(?tvud~;|*BX{+%SeXnG7I@i#s!>>W+`CPLLYG4FGoxO4HquJ2{QjxQ_SD%<Uq>C6;-j;nE!}t0cM;=kNo=)rsrY+Nkb>Jaj>XGE^C!7q{1`n)A1h!=PoEx5w1j~pT$=0zXuGUrM+n_F@{57UvW42)8Z-?-^UDT9`4BY=Zvoe_Mipyp${wargbSe07Zr0s0M$VkFT&>BQ{KyXDAKg^TrZ1Se3;AB21l4Vx&Bj+xn6PL9T~T!*?HM1uT0z0dsc3i)uS!+Z6|5BT(ITW!R?>p2|At9E#AI*i0wIkOm0*4FX;8XrW#w=RZV-yM7R$0*f)_0xdajeq@p@vOQ3^#zX(9mG<`NX%3)lIU41=#P%IH-tra~=KJ@RjHG2K8LLGUF}2|oZ|tnQ)FON8iC?{sIDS;+R8q9XYBVgBWFtFg^mx?FGlWM{B=meCukB34V`~*8$C4)UBav<pRXD>CWHIjfB!qOzp%IBJrtcrBy9XdXjn~4K<>b*zBaSQ}Atrz_1U!y9^yo80Sg%tp?`Hd%7`tibX6uBqs1F%~{UIbdyIjD;LD6mS_~x=pKz%GwV}7`iA*caex`|lGnvCl}p1jSfughfhFyiU-qD!gR8mxY7HR%;6!z&Fo@W8i8s(-!h;(X~NOqUyCk#vfT|E#~0e$giGqar$zX#hcGAvsj|*VY;oxb)qQAy3m8<Lo)w-fkc@PZc?Uv(`s0M56aZKx~t36(Y3~77{nLB=d#Lu>l=(o)LjEcLjhK>y%^qt7fLDYX&UcF{B!U*!{A2$Q?kZnbKGWBe7M7Qt<R#5o9Qc1|!e7Eg-{auIOfsB(>?yhtzb_$0??%$XI?#!>gA=G+ls#fj>z()DKPs*_<^;kl&8#(>~}KAQhQG|8cG9o(LH_DET*;BnK&N%4mWUNO3)40tGS#?J+neytKd3|3<AyxAi;_dkR%^i{=p~l)pKd72xfZHs7bzvTk?}Phh8~m+YvwU!}KnpIvL@P?}T%k*@kD+k8gq28j7U{y#zjC=?@s7Chtdf0Zme7~@S)60v;;W-JQx2B~>pcv>2VNJ`Y3!Qez;NK7Laf$EctB@?zL<ubnsAdqlqg|4!?HQik!9S?@6xx3xqEw$my7c@gW4B4dIid*dp3-H`9hFZ6q2ZyFM<3wTphR?}p+{R?{Aj?(u^9u$5#AvNpqaK3UI}M3!5u#`$2H)&v`OOqnm*dIHa_YET-DR<I^C0^(mFQh2GVcd;^v6|__WW2Ba#461b4|Z`rXoEUs)$ncPbGdJVuaFu*IEY*BD3BF*k{+htIyV-Wbfz6-<&%EpYKG#7!iuG7KshN(X3$*KuN+2^k?+?Qwh5DDI0V*=$Dfr3&)75sAX*LPD&@vw6MUmRTFFsx4fvh;-XiQNZC#J5b-bxOvKwz_sG_V)~vgMhD#ge4_@)OS}sIRiAU+#`0hj*^A{xY5u=_zQXKB_E1+C(Nc#K~f?KVI30vd~+q7B#l5$To%OP)o=LkT$sDeu(GYJ>0uFPC{X7&XHXRiUM12W_gLR2YZzqY=r3)FtNvbZ38Olleb#&$s4^`x1eA7wMuvX4OyN{tQ}Yn448wZ}pKoGbM~H>?f)1Go1}dg<09ND>EK#{$ZPxw^OcKSMNn!W$L&R$ONt`^VZw+9BSlkL=FYF#JzZ0b_=uq$nk(?x;|Zov<PIuE>@ZySNxc*Fn#KGML+l!i$Ns_waS@T*!=TcPz=n@cPAP+q>7zM&`8uYBUapmsu>FPD-cM*fq~)ckAYVaYU(M6~GI@815QTYav?M6AHYeQKDb!WBQX|0gP5ybI|=c20tHdW8u8T=_`<mPF7b%Azzq+Si(YIPV!?(@*aE9?=N@8D%<U@m4bly5P=rTyX;G%1ORxJVdVEX&^cHkMpysxkT8|EEUaYpj?^uFv)~33snUD|!Vkr*lxM$!)7l;^n5-=*H^4m#!W;*)dn7GZQsp7FtI!9S;25oN{rDC3xfcjM=xRYwTI!DCYmD0_Y=~R2u15@k^UiKYJiUngjAUFYm0Kws;yVDc9Qx(%52AZfdmSH;G!Jvc2HYAwY+;?FetPEzeI{<9^_A(Hqd@<=E$q`|#*qh&NnOn^EMa`>WA^hs9xXU#yy@L#xqsDJP#8?#OB=T1jZk9Haewf*p#$EFx-8neQNz4j-+e<7lFH9H^L%!>g@I2;bbqPVKR0Wj!y9uO4>eZ0Vy1NJrONKOyS8Lo6kXFSK!~V@EIU;iQ-k;b7DaEFrS*H>SbsCP1nWgkPMOY`Cj<R^me}4&te%&zg7JBXUxelLD&|_0W(?3fHD9Ak{Ov{Kk0Q4J$DNyIf%`Ic$28s0s=%kx+a4IjUslH*nn<qpv?Y8IV=OYybHcW>ly5Y0(rPxPld-Y~Pwk4Mp7u;)_{(&<Fha8NZ~*5x1F5(Y8+_*(Nnn#1UvAo(Dw?XMrc2BON{_m*)uOJ-4&B(1#jtZQ&fY|Jy*}u~!iO@K)gyb;kZjH@4Enf`Vx==Wgc35%SiYtO9LFyx=){SL82<B0*iTliVaiqNkSl1!_D8@;hWOfI<2pqyzm$C|=^`Eje^#ysh<!HTgThoQh4PW%@En5KIOeL7q(J~ou9MY{aGiWw7m}oM)p0;oDlgXsuR#Uw0`n9Fk36v9gUSY6!%ZD#Woq8nTUGi+=h;|#1;;M73y@g^r|l3N*u+Ru#^k34rPU<nTd%)B3~ukGMP`@7^dU~W>fKGDmMP<Jh>nqK<F*swpeEu#$#>}w<yMh|tQW^{W4L1EQY+>0X|{nYQ6HGrUAOGWxkgLsi%uR-w&)TA-Kc`x)zJE4&mtI*+?dW6b(L^+R4kSNf;^pam~M8K#*6h`PPLy_3u6@Bw_(tYzD-1CBP_G8&>aFY8y6#zeb}+bYH4YF(#aAzkLBSah3?P0qx^dvhI{?7o4_068Im(ySXNA_EQdOz+F-yVw-9B<7l@qqUO$&%g&jX&T*jdBm*7j=4tI+YsU8b235N9~_lIz3`k8sWi*mgqs@&sickoL+_ZW3_>{Rb1z>2NUQ6%)=?Oxx(=5!++>A|{UrqbyLTr`0k(8w3|%jutYh<3bbg2qlxGs>>^FI{+Q?kjE9wRp}yJtjv`Rt7(QOnkp>C!pFB{yE@PA3G%7+XIe4@(UuU^ZE@o*>>w+g&KKQbj>TMK}1B%Y`cCa42EcF=Mpb&ih1HfNFm}d{zbOVevRzxs4iQi-|v6ALwSaG$zKRpeE2?Y-1=hIbKJ?_eb%Gd+jV@@n}tzv`>b?i1uOu~oHKy$0xDUnJ65RbYzr_wjk#YM@w)^{ll1%ScZu1D92k=F6{M5P$y~TWcLZrKq^Sj&=|)Jq_%)|8(jiwQ5rqfp_6-=b1%;8&_ML#fc-m|D;p5~;L0LIDDfCg#&wysO5L4I8BBm3HR+-%wT-K~S8;kEE(b=P~F`}YeEqKsy(Y1ifS1QKT<wbq$r&(J@{BsoflK~Q6yxgYgd`ddJ^e}NYy4oyS!qwqvw+-RfAt7+grJLvxZT>6ET~oL+H|KPNF(+jSI2<?lnIS&^_e**F`lwVb{r5G;$8p-W(?*B{bwHy}5~(ZM+YV$=;e(N%NO*p>WdVxLo;PJJ-1j$5=5#p;Q%VH(Nh#zO?TBgTi(kiBbP$*Eh6s?xuCsjoa)HLHlq{3<;_`01coq(3W@H&+nXan&tCM!o<#jl<avn7QAml;%nexF_%3~uh86-ui<>U@tf{c)Mg3>{4t0!SkXA{<oV+^gJ*{BYhTa)2?I`TPMWT_D}Ov9!gg0564fty?^m<E#D*qJo51^8Ll?+`ZhQ<ZIOZcPoXB3(fsZfb5>@<>d=IsodOOKy+tV#J1ijOio;eRe%+FBUyL&<cLYwSlS`XfdF##+LrwX%8e)r^FYo>_F3GKdU#T(b%}iyJxmtp7%1`SP9b&R#&)qBFI!M=ZpRIj#ODr{8`H&YKoy)qz2AK$7X&S@jU7ehF{$AOH|?RcB*<MyC5>@_`g^N_e9V)DJZ1XX{b=d$;ZM#zP_`hOe?giIGR<%P}jGBbZ+;NmDlTwpch@_UDIprk<dK>y*eeErbcOL4&Kf0SeA8Xv?le%C;4!s=p?$AmXqpwY|W+sn1)`3jp0(3vCA;DG4xdLB?yfw7F^UnFToj_EJ^YzZX{p?RB8!z)uG$fS;pQ3#_5u%T``)i604N|B~bIN&<JWb)7)P2AyjM&LThWh(IMss(lEXt{o9i_M8$|?6E{aZ)V_nkj|tVf`*>zS1G+UlLb@d$=K<Qv7mBVK<3S!ql%qNB>g{51ZJWHY7$cVNt_OAWH^`_>WbQw{iMg}xMEUa^O8~s3KZRvvcbY6rdrwGt3e+WB{crcF+vIKiC^a3q*fEdEGK29mEMX0!nKHpOAfW#}8}l_oRg$m%z{_8c`&LOl2Gu~n)V7rd*2saBZ7m@`XuS2`k6pF<$o`~^xD<W-J#!zGfz47bioV1<a=C<0b$$tL0(SfHZWo>Vg^=7H3^9>1JLHO84%eVXkP%nIn=yDQ0>awfk7N2AIGK$_LC3>>N^s0e4`f^KCnqm}phI=yhDnT=`*({)x|~7hQQi7Ge8VJh)IFR;Mn>WUWD-5Ytz_Z4xWgHEX#H(MU394}ZkTDe58D=DA)5V|ixQU`Lej=W^6uUQRaMS&q5fCLoCw;u+u0~p4hF$2Gp!9_?;xvl^HzYbcF5!;7Rz8F>S;tGFWIQYY8;FV6PQFrc_Inml^lzb{S9;l^p&ONEFOdUT;6$LP|n9k=3W(<O<awxj5hvmaF)7!q|c>ey;flT?&*>|H@U%)rYtcp`}9SaE~HRH(LIIs@k!I<Zo_gQUlPVm{Ah39<`*A+!7eh+SMTwF8XU{_7&_0-NqHn{E&D~w=pe3ebSJ0TiRo?WU$$4asnI|g7pY1=oaU#1z?a%ArQv-=YA)9@((_!+?$23yh9W>j*m->I&$6N(*@T)PQ_-8j9o=OPWV9bt7Mssd|2j)(X(Nwu6<9FZlo0RI;Sjj1P!35^k0<Sz4A|1?4fUb{mL;E)GNitrVn?DDP>#P~KxeumqxRP`$ehcLYTbG%KEaN?Dd>MJQ&~K-WUm(xQhQL#lV~AH&IH5ZLtO8#^1m2`K+)+Y_sGXeZE(*K>Jz>bl??WCx2@@Rbws9H+m9?KGj$nFL+A9l2<1DomLY81r$x6zVO!f!2ms1V2}AAjN!o(N<{0opS~(pgK9T9VT9JdXNINgD&R}W(ChY`=8+sd*kHr{k*^_#)A{LQ<hEdy4g(5=p(KmN>$#TmMeaf#zIOfE8Cwo}9C`fYuDtvsAg0CX3r0R~z?g*l~=Z~RXW4PKDCtQUo-N}Zm3p>{b=Vo^IDeL;cF{xlFT`1Z?W}4iz-?1^}?|w!kTXJ8Gm!xrKk<-7W+%Ml&2i9v)uN@a(3D+GjvhA*%0WO=yr;K&xEp!(3K|jRg-^410qWmY!gl~ldW3Ggq1v4@kn&zT?jtF-@upyNhod=-sr8*h$W=i^`{A+P<!*;d+3cj=_eMd2f89>L=O-Md0dFgcfqX+CJR5#CGeEiJ(3@cPNT$n$o%@65OG3>!aZ;VJSy*=mV+Zz9x7SN}PSva+n;&ZBch@Vz7bIFmBxRbKq;%uB2AX<kc<9Ksj<x^GLgLl6u<14W4U&R(X@a<I*thgn5XgI&K%w4<q&bj7EJx?+^k$|7o>q7qva7I_A1t@5s{Zb4%KATrLSh=7gSYAtF08J;V$xMG|ORw~6-Ze^)mhdlQF<ibVU|<&;53Qu)wNdrOwepBo2>k>L;5Wm|Q-L_8U#izF31M(2DS3GCQb+i|hvaCkWUl|6!)#{lXH+ezsDzq^=omRW5*Zr88!j5VM#choK8!TkNePtPI@-4o&I{&sne&@13M4JjE%ptWgOJwM-=%aA)KdVt*yYn%U~4hE22>=U<SfUB>_ujvJB|q($x;Mcp&bb{sRxlRC>o$Qpsljv*~my3C}O{&L7Iqih)q+ZMfX=sJ^KIhw-x{+j(xb>WZS>v6j8BZb+*{S@Ni08_`jb)*hbh9R0mdAAwskTs|w^F9V8h7)Brf#Zmfhry)Fg={fQ^I_PX)AjdvEgv7#WWjkpnV#!oXTM-}zZv<6ap^P2C5a&>*_TCf4%4U{A*`x!6lsNsSepJz}y$8=z77Mk>j4H0tI>JHo77sl(Ug_2ztuNYRiW|JawND!05Wl#;+LKJ)nXcxKk2ye4+K5I1`E7(SELSh;A-dGpgWfC{uj&;}5LE-Y9vwy5{Q!#FZ3!Yld98{3u>##-gHT5i&NeGPJv#2~cYDWnM-a#kwQk}A@{~G}v{Dk1_?oHoi@pcF=yoY!)*JO;?krR&k18oCUp8Zlj2R4v>ID+e+E+LPv$WE^my{5YRtGmT3v3i@z9$v=km&yAm1xHtyO(;yUWr{hdKPIFn<GfenGdO<*U~3IcMdI^;Op3;hrK-tp-;KV=%xPoKE9@Sr9q}wvDEVeSEEtLvGZQ>0C|gC%nfv7yTz6tKk-yD{mL3cWB33=zUT$3goMK&;5T{!JXeVDC8gftZS;cQMo)rM9|B?!sC75+-=6EYmnepHeRvUB!E<?|tV}1PQQCa1Z;QaH-uZlry=8x>PrB!@d0?nGA4;4PscDBKjFrp_%Lyw-aw#noa%6bMTF_bpLiaEt{G%wKtVg@cRXEWrt^KnYQ<f&em#pR_owqh;dtaZS^&z!p-xP`|N;b>A%i(V6X|C<gQ)9TO}2Wr1wp!1Ai3_^88K#&;09f7763n7C{PzeHhRED^dr8rC_IlygQLx6_naIPPk6EV_5NLxS=fO0)J?@#=b%l7;%Tf#kK@w$nxvo*z&afR*(0HW%%&yhL<%*dO}T<i8EbJ(IB3tJ83pauEa*e#8|>T0_DJX{s?kF6Ji#oV^Oibvgy!Z9H$e}K2YcdAe$2e8qBw<9ck<8*aci@Uj!MWactma3TtSLJo)Z>1Sud-2SI25MWze@hGwjdK2_z-B~(K9T~@wyE4M7&F41MX9Y(-Irjam5F0#gY~s6LLY*EPu+MMm^g#D_2rN4VDUcQhkP$kRkX+PSfF&QD1pi=>mSfjkjlle^c`qSQCrW;OxWZG`<OaNR8C^OUb6W7y}U|PzLeH@+*pWo0ISzRT@j7G7+C)O`rfRq-#Yj>!2+Q4&#l|5lZ1-bX%XAi$35P*d3<KQ$Y!I}83WG6P00Y$(-%6x@LTrjm`nm;y-cVo@@n)NN=5|{*&mwlUhDl36Ubo6MMpkqp`OTqQJS_scg)+*W;iQzvr3jdi{;8PXFAUQ-Pdd)FGlJqV}@&?oH^ZM2h~1zijMR&8HuA2biT-a|D%GV-b`DuxxrcZ3U0q&`d2wJl$hP>PXxk-(LDkgp+ddT5d{*}6^wN(p#y-r&TRYJlo5MGM$7RFe&#UhG<Bqgu8LFp)cLX|v7t%kd3_UtrUHkcH%2~P+R!8-;cT*};dCGZ>`!jgkkfXSbfU;O3EyYOtHkR+aH%T*=$g^kb7bjVxp2+ksX*l4T&@w>qI2h|T;My1$}Ei9qAC01#O@TxYeL#1*#Do85<>=GZ6sV~wJ#AX9Nj^Z2DS{CRa4L_9KFId;XF2}e^*=$%0?ZG6IE!c(_-7zMzb!1I}>#FwTZlL$C(NOYurtn8T$a;1fp%7UK}%_6SJ`y_6_bkfsPeyTs_kdOi&>WMs;lXP)Go}%)nr+{1v-%mRnav8_P<uOCqMa8;CH_nXF9Z6COa#Lrn#nRVcZbRvD6b`)OMLee9{}d^#X*DZecg(VCbbR3<(q0(oZY`SWRpD&!)CIV?+#>(;|TIocKL;LhJTqV_O23{+xqKIlHj5H7v$eWDzAb5NEhtSb~!$VFuD<K!~uo8Z+%x{Jm2%h>wJcs;bL-7~osGrqYw4Kh!#i%5nsZX4OMDa3;f%>`Ac*plB5=>b)$LmTkSy`t1E`N|SvV=+AppE5SggmLQ#(djKxr{*2rp{S?)s8E42z~yJX21_vPrSfHOlah=+fEeH#pg>hU0tEq^Ac|wdec3TuDn8=36itKONH@aqfE}+OA1SV_mMVYnKML7U-O+V-^;Yz^t<NQz0TXFy<RFk?lRj6o^Gq@sf5$v4$ve%O)h%}RjPV}D*)&**xq7BFroN4T5$aH8AUFf6{$slYqjF^>lm3vWXB|}LyunIr55cwo*>%ZzTBZcl3ps<^H;OvGn3X-~WyDyD2xHqli$1h)9TfdqsvS=a=vuwJfT&?0nS9b`g;K!0zdpUruO~eD24dLd*_=Td_4oIO>5Y8AGe86MZmNw*?DkZ}qJWtzAV{ugOQ*d+a^?-QTM*+*AkvAmywBT~l8az9%<{~%`6Qi}1q(5`i63KB?Z+m4oOtgzq!OI{L_SF(Cm&LG*%B};HEsga3e?C-sWExVHJ&d<<Qnyhc*D>x`Ff9SN<Ph{1k;MX%Ixdi^4;62b9%IjgwX;JOfz0HtG_mxqwa(Hs#n_@PGaNMD6SSwqxXRm63taE&$JWs#=oxqryaMey+V&!vg}_jn)amF&?TxPwP$Yf$T-C;LWzJTrhSkSPvskj@@8*5#B3Xj!W{gJ`KQBe7e_d`JH!<^C<ku?;Hc1;){KmcB3VAyaE?gQw0)g1u1;BUemQ#|LYU2!U1^~o@t8mWxw`8h70%k93B9H&r|Ba2s;mL&{kl)%1(Jy+nyM-6L+`?b*&vD>V3V#6WaOA<rIy3zxdK9RazOrXSiR)fwT}`F`GbDoEigLzZ+7K=R)T0)nV_`TGTue#HbehzLO0;`+C9fGw7%zsl5#Eyod9Q`55$Oqym>x2u`TA2qbNv1r`_4Ep_nV>4961k>33okcjLXS=X5R3XsMd@n?2i|()X^yJ-$@|<vCn`q{=Y-o}@l^OqM}zp%&aPvPOQzQx_4yARQBJcY&%EVe#e}!Ho&r;WYugkoy8Yugg}DC*1$b#`V3yO6r{+poiIP^)0-vstq}Fp<Z-uYaT!@<qIS)-G13&1tnOPG5Z`G4{O*rvdU7?m-Z-;$+lVD??K~P*umhd@WVe05Z+B{I4j!AxqU2mu!%(<Fnc&BA~3v5=Abe{=ma8~9_yYB`}tu(vptsfNTOEnQhC!=$wxaEmUK@-MHUC4456Rl$6{F}J0|gfi9daQa4X8ZpY^uPl1S2Suq(12c9=>g-HaO<!t>+SY_J9MV?GcWn)kOYWsxGu_GUJZwh+n=G7u$SSo@=#1>ds*=y-6KjacGnLh*S@8H(oQc4b*AyY~Zz0xeQhP+*)*m|W*liEr7+x$lDw>T<1YymP}zGaTO{v%wQzCz9RIr?dg=jD3^MDrZHuQ}KsS1_NjkVZpNM9InDVBi;Z}0Ah;M=XFYXRUhQNeWM@g@>YwqBpuKJ_T~_;|CbN`0r#D_Z*jS&7T3)I?{A5*sKW~~^j2e_$xIAV)0*LgcH`Jitu0OhYjvO_>6mwCj&Eh+X)z8#wrMkiS$gGZ2re&6S_UU~kIWCt?jaBA?4790?IQRv2r4{D@kKL?t)y0lpprK$NuDU>=ultvXsKy>tK-pe#b*&wY2E!-1K5{7_yuI%<i@mKyybQSAu{0?T(vEKE9Nd?v_3?%|3{J-?R-ql5}HdN%rqxOe8jjIiH&#PmVaPrvttmu+B`xgpp%>*q$h~enmkC-pK{(6px*vsZHQ*}G^)l@{_6))#`iY`O#C-O-r%!Q=d#?A;rMfH*8WV#%(lVj6Qq0uYY7Ql!>0LdOOa!DTrOQFZFj|EwX=JYxBdSHH|q#W9MY$Bj8lzZim<E>QLUyAP<9)H@`|m{ZpeE_^u%C(P~ePbpvYUSQlRQ&WWfJkgzT_JJURrQ$RLl=%Et@LiJxJF8Ak01T6lG9-bYVEOMOND2QrTkKFZFCnK}xXenAW>{=r=mO@Am*#Gde94;=AhHi5+NKIQ<K-$VIXU&|s;%kO!0dqWD9{TKu5XKLVxnc;lR?dYbCuruhVt8S{7P*9yH)opg+y=IPDq5j~Xt4>L%e~L*$efuq4w_`$i2rvZ!(yunEIwqS&q9PvoZ*FY8F>20>(xyN<m2h@5-n7fal=wZw6x~KI#}X1eNWk{AbB*A@Ktve>TiH%j#~oe*f<ANF7o+sEjHt}`(aPHSwKSoh0Ki@IigcS6MNgBVGXI}%T<I|Vc}t{27#6oM<+p8J;A5Fq(p(~y^GkqSLMXAU4I1SVxci41>jsC8R)Z5Pzx66eDZVceax8@7C~Ev{^OB!w-K3UeKn7(h5q9YK{&wfHQ6Gb<nOdzSN+_kg28nM0wonr0s4zS*TgvJ<q0kVCjuODZwgoIW-9?dhl<V|X&?_n139L5lNEAm3aLurL6hw0`3{D*7*?UiKer40M&NT8#B0A`WD;P;2|H?nI>3Td5K4^VH3->~hB*_pqeEyz#`N0r|#M_0e$iZnJXCVUyJ>*eoqJ#}8uB3@AJ@t09Ar5*DZdYsSXlB+>f%ZTf$w5K-b}#1RPt|LPEZ$AhF*N24Fr60VXa=-Wq;LlBTevNiOj;SMP3ABE_l`)N#1dEq1Eu2q(Ks#o^a2MN9ouSK`VZ2bhg3FOVhP*&KF3b5Z8SP$-L@tjeY0X)pI8<!9%}zw#zsHpOC0?dh%S3+ZKo((-Q(-n7kHjQwU&*n&f)K!c!VMNV;dkR9j7ia6C*F_Lq){iZ?I~O7b4^KvogAQ&=4&Mo3$kT2s9m-K^@d4BnTC;Xm|+btynnwJVcF}^f;1x-V<YD&c7Xdp};(hF~`MkT?b&8)pba78acGSXMjU4jsYl520c;xDBHe7mNN^@z?eXdd)d7I!-1gwi}!*0!WaB9eSZDJS4V0u&l^{o?p;VA;}|HzTIU<~%iPJ$pH!v1RGBJR<1<zywIrE!ggfN11CNEjA-$Z>$}5mIvP}fI)!10tnfbfjX*<pViTEo5`VDQKhu;~i5WVKnnXO-{fY1L={y4VtXMswDQ)g3LPT?l!X}5Py8$W)Sh`x|s=^VK}L<FE)i6nZMD#nHfP0B|-Wh9e)#r*n()n?Rg_~575Mj%S<<TSg+0no!qjyykFzc;NeZwgC<WM!^tWyBtCte@l3%pdEtnfP3_SDc$L(6S4Z>33Q6-FI?<=9+MY5IH@it=Z<%ljd0a5srjT(f3cGF<gD(Z}rm;6eU^(DZ>R|8UMA{)-Xcb&w>aaNC`xBu~8q9`5M5>c|M*Orh=%%m_&Y%zS!hgzp=7fU+INQ^8`FIym@~o&J`4n{~-M8>9M|1H<g{H?RE)v=LlttpHyJ~b%->GM7hrABmiNLxL&uBmD#GXBNPhm9i+iQtrVmgPIlI3&s`objOulZK6uaCopH}B^X_6866M=;8nCtUL5syO<xjCUlN^V_b>@FQb&@k>lT*eojuH71jm+Icc&Yj5;rhM&v|t!U8LCU4Q~5O$^2q1NJ^?uY+#Tc01SjDTA(0y-9kon+iQxRJCin2CnzNY@%;C?QfE#2FkBB+{(1CW~#L4-Ea=o2b2a?1ddg9iZ4&y%K{O-6`+e39Nhw{;C3BISYYbB2$b#QuyM$50B1IMW;GK`|O2#CidM%b2Rsz97lwi369N-*SXPI)wiK*%O3ATdA|Uw43NGJ#bog^V9lVH<AVRGrs!5eettVYQM4ht>i{g>QI{3s5d0L<MZU`+sgn*m<h}wav@TJeR>l$zV65<V(_+dxnsezkL`xbtqQB-ZmBl)hIsiw75Q}X!<w2#Km@$J}cCipf1ox2EU0u5cIbF?I(~VC-h`I#4Mv4CVCTZcxCZ<T?DqGl1KX~lc1-+j&Z~(t5qx%V>YfhYEHf2@^OguVz=LtJyU<xNGN(ZIhuM!JD(>vxQ|LnRqnML>f=hBQmr_MxW1zHmQl_qvE+f_$2X_@2@{2ro*v6#eC_Zo7kG18olGjHl<Av6uW}-M{8c;HRo1{lrL3~~g_Ix}FD|iuDi3{y5j8ekgTo6)FXv5`wB@B2S^PfYrRmw9BRZLG5Xw@JbdUn&ZO8Um+g*3dUk86mUeRy}mnGPZ<zq$TeYryyu4i^`F4B9n`w4A8e8Ht8-`C<vPwY6?63t**JZH@oRjxGX9hYK-N%Ns%JbQQwv0EU3*Mq7)>7Z%9Pb^qsIVp8NBuYoP+~s_>wvghnjs4*I%5Zu}(jtqfN6U!VryfWY_=<N3GQ;*auyPx|*5_fzlz+q<H90z(!PNhE;7grmluLB&tv=DDakUtpf(=m?$}C_UJ`&j>%XD&e`f0$A78Ty80Mwc8{RJfSw9dl{M2@At6-=j7-JD2_z)RW@`Y71MK98s9FUf7E{}0PJUD<}~UYu!55URnd!z$NxsB$s@`xl9K;BpOw(eOW5IR%~3eR+TaqJT1yFrsmQO$l`*;H0iL0JQ8Fx|!9JyJQv-DYs|4@&alVy`2%Q#|EPbO8KLD7qxrWlMXGy+t~e^o|l<@{~(8?Q#DI}kDZ);=7--(CkSerV%DP=S6g0PrRECmXXq#)cg<LmS_mWQOAl4BswA9-GBBYZ(Vt~=$b?)A{$Ed@X7|}uGvtbzFQWyX;dWNJ3=~ZBdbsT%hINZsZ<6#vi@~^^Kmeu^Glc`2nUx<^BAjypV&tuB#DHQ+Z6W#2IE8n(=4gKOgbk;QI&QcOhSu;~Ki%--f%DTpEKS$<ZBlc&3z8NwWgIxkn%GLuMXhX8S)(bAa@TRhLt6XOmK7xIU?8p-^AL!{OzP$87tM=%Kypz9k7LC1!_?r}f{~U=2Fwj?u|gq*xZwcqpNPx*B*|&|G<rc2RR3(IrR^SfF|UalS&X|HfAk{^yj^`wG0?sS?EG{lvJkw-;7id(Z5yQ3UP<6?Y=z`)xe~3<tbHQS)tm<JZ5MR&<j-)oMGBnH0I-S4ku@G}gBtbwCN=;+SFJC#E-pISkN11#Z3>MTIJGwz=Vz&~vdo81w@yBFBaVw?`F~iPMz}yy+R^?<=&Rlwy4qeI7noF{EG~Ab0L$TKt*kzQR5?>}L!h;A`9I*FemVen(MoSd(dB2K?wIWmtBj>-a(<0tm~ZdXJ97GhhdnQ7g}5(?E!zTkQpkHD4ON^?!8TG0O&vqW4lc6twElj&K42d=QQW;(?g8x^2m)YNeg~?Uq@jZ$U0AhitFgsPteF?okmAA$-;I&77|dHJ=udtxjiM4`+)fX_rCwyI$?cXh*M+BJ9zJ-1qs_ZMZ2$QKC&1OWazs3Xuc1x_cgX%QW7rW%s7gC80D4=cQHj=eLQb_r`F!}xH%(ML4Q6r>fU-z$z_5AvC``6eh5&A{k>?X9BfLrm0*DdBUAKiZtEw@}F`dA&hVJg3mJ`9?jx?%i*s@|#xGnZRg&Bj|4whwU@n=%z?_Gy<A?0)33h^xS^_?5WIBy0sse)EXDSOA<iB}ieyk0OUy;g*Uoul4Z1NHEZFhco^6-&ONZV8pi>~9UoeI2kr(rlqt0Lw%XN?LL~svzvefT`bZu+4thOb$aC4AJ54IPKr+5P66e?n3J|#|z=N#a$2(KTz9YZUrcUQxdq&z6u%o!8mPIV9k*jKV-+b##g^Hq16V?GO{gv{@}|p`k!kS0+NacL)6p#MTYJ+!6iXYPWp@yL%UB7!`R^jM`9O(Z{SZKjR+k>tQg6FwZ@vOGj>C)J_Q<HkurdRQx`@|74(bf2N8YCULlSR!WBbRmf?o%u^6m%B&Se1$eEC&tQd2m*OSp)4{YA~Sm;pjGdl<IL1vMoGnpek4y2+g$xHKOG_lXy_dI|z@Dt0~sTmZ15q9<;G@m5Ad=lq`zU@})sJuZt9A9)7?YX7Y0WMBvuIV(jKGKIG*fXJ;WyZ<_rnL?%`Einz3uo_S6Cn<>2+Qu}uzsf$StIc_OKrxN_2-lk=*XsRGpwDZVbT%IlV80*auf5}w3dNC25m9V<SbejkqsNE#G$U9WHVC^gwgYqN#j51QCm$&?_Tw`V#^1l`zHdu@Jilx4jgGq6{l&`|IE{*PC-Edt$Pe%Ooi3ZtSB*$VS26rJ`Z|WaJ$T8XVPJc8YUC|wMl62I5Yz*w$5|Reos+)+92&rL;zY3oCs2Ak4O@HL)XP^$$}9R^uE#7@*CxH_wEYuPCC1&N^3zJnI2_6`k?-OcPw%`U8&t=)sV!d0vsD%NP_<@(;@H69eZyQ;G~Uk*|y6ew>8o>F(utj(bYW!WdLTrQb*ME!t$;I(Rc8g&$5tG(ELolTW&4vIjgPG>5NA7r_<5(2X*VDHM)FnCntNd1(~Q_tpl_z)!1~Ug%x44Ww*Ip#?hPOpz_<JI;AMCVhdx;B=?^?kFXwWbg(-vDcLU)mwW{dxO>?$EC5xyzd`mMaXXJsmYXxiI$W^SOysgDDn3Zgo>`Icpa!a_UQN*Ul`0HtER~DQ^KUz_MNTEpZkyNIlHI$|*1v#Ek`B<DL^j@>Lr<$Iw0=DueMmS@3i78fiMNfBeL-sH^xD>X%Bb&A8BT~=cSfI-DZ@fze)nWW?wE7-YV*}pYxUjXaJB{1a`GN=4NOIss&tslJ64HjB)D(Lrx%Cc>EDpDJ~?6lRfuNCwxA@icezzCdRUh5TqP$Qu()}MPo~Z0fUUYBKu)`rr-l9!x{SMQuVK-R#M`u{7lPiq7b1tkGvbv*oCX^(^{<UW6@!{9t*+?wI=eixRe&N#?{!*+<brGh{a7V`nl~3R4&&`P3G>GL2J<(5QL8d+Ab@=(BvI|{Il%K60R5o18uvj;8{h=0mg306(}uZUAwFD&?SFzvZkBOmsYiYHR+QwA9RJA(irh4$mD_Hpa7d(AFF0|5yhut4nrIQ;cpdx_iw8R8fvjEjC(~p5sR-n0TIns6VPi~?{DbZM_R}I51Q>Pn^KWzOG(P=FY<+OaKEpAd^!4q#Aw3$#0FNRxvR3$$)YgqO44={VCA+zm&e+~1?fI(;R76!BURG^bXz+0Ao0Pjuja%-+&#Ms{%=a+d`xtj+-a(j_olgvouej~(=tKUi1=ltd=ET#_AdW{{mNNv{C0G;y+zUD=;7*`2Wm>SZ%voJNnni@rAY;R)6#R#L@6J4O3whI>yuyjjmW{9NM^0EYQc%-pX8kQWOH@U(*sjWdKRa1eUMI)w#%UH9{<<`n$V!3{-8y$3x}h;giM^YVNofXK8hcm>`p>L)*|TEFS9!403F$tLVpks#dQY<e!72GO)QpIzx3i7erpAPDgP+hgCRY8qT|2eyiK+PeyV-Cd-?nRX7OW;nAFXxiyV#2%_N^TWw{$vzlU$DZ2^^UQVAvBhyLhqI<N_d)Z?MTSuzu#=AIle>O(_7)@hu*xbX|*r-xY&eT-da$ynsmc#9a*INTa)X>}s?+$nD8Z5{$Rv88_s<UC)iDv<c{6wQJ>yFOwd6ZlC^NrjQ=jm@7MDNvuYB*WchWMPi8GGfU7FU+hce*xRk}UpMQ^+YWmA04^K$46WA)OBIa<n3XI!RFAOM9P^(odKIuoFy_<JD`Pm;3k1(<rsd~W0&dhzop<XTHTBxKV#3=_`&#wu@}MB>uT;G!>Rf-M(mvL*I#Q6Zy=Fwh=zzya=vxa*r89gNjGv7Qe%7Lv%pHQvxXaJanM<Ix3iH09S$-x0@~-T@g=YY-zxpf<R3lJ<nz|AQg=GMhyLKYidl{d0?L?$H)vSf^EJz&(TbCF-q$}r2z*v{EVi_F%HtlV(b+*)^zUM>5O$<Po_t+zZAUSUypsuhjk|UBFd_!6E$ciNPfp(PfpynKhzRcC(z`|$ug0lKo6@_Pe7`3*9xd(&<5wc+<%ux9SNh>u;nK4rljJq6`YBLzd9VTLTCA(Z3j4W3~-Tb&z4OZV~jXdO6kI(`c+xLP>jGB|*jS(>1Nylr0(Z)%;^02NcLt=!)I}vs9vXk4-6C!DW=>qBaGbO!CMVikPx>Lp=@U_IYb3c8CZH)-KnDs~};ff4#pxIwm8!HuacSaSheWA=vXvXgAK33<eQ0))v1x^io0eMxcej<M(e;aXYtZ$+FLDpSVCs@t!xz$RK?q-Tg3WrewkV>r}muAOSLd3@bS#7^w#B1j3Ug7*If*~)D1p?+pD2ak-Gb|96gM#6{-mNHN!BbGE(`-yytRy?Yx@Klghq$Qz=Vv>*E@3O*a4!XEel}*M9*|wnCO4!abRIC=&wpV%kIb^fWoB2L&quO2hoc>H|5C1c+q$ov&mqd<J#U*Vo~n6y0#=J1aP`|nSny3Q*lOdJdN+MFlO>8WMf1tNc<qSE;!{^(?}ihgc9g|GlZEJ%?=R#&tYc0cm{quYMVs?2{pWx%5qhuvSkUg|ob6g9Ow58L=?_z$bdj~L-d-@0)taiUlMn!jk9{0~Gtgj#=C!9H0eO33Tdw;oK8RUR`LNlmv}G)9c+6M81@N`^1^Z4LZ5>?TLzQkDNB|5%8mC<F@IqfzU1d6C&VYlmm^61|Hz{75l0CVK5Ygkk?=fJ{`!xp{Aw<>FXk76WrCUEoG{8pZh|XZ+HrF`rPzRVn<**hCi)QPDa)Z8bRoeoKYJT;`?P9j)hU=zybr(_vqg=fPeBgQbk#10cEs=h(TH<8-D$9mgU=amC>T%zgaWE|`T4QzIm#&i{#e<WSMb4;Lz{o`h71hV?Xd?0rb&iY;dw4NMeFveHb44=aZjIzb-BPu1tbDR6El+UVdsH%*y@-+2d0artLitD$QQiMHsnMkThB7!(Vs&&8np~yq!rEr7em@f0wgDw;XHzWUJ)5NS?%FF>j>?-{_`aW3=>S14AiQ#caoHoF#{d$1p9oThDvU&YZsF$&_*f(-t>Jh}oIB8>7<{;h%j>+NqwJ4HHdUWV!Qo~<OiOaPx17W3%wN^!;wbRN6#UDRCibnwBSyu-&0<P=0b|RTH{Pa;I4w7iw>bjhV{UM7pY}n|??Z|)C+2@I3Q@kw1f5rms@>iYs5|8WI(+A{ojnt(M5v1{Yyrg19g)8}*rDBUv>}T#aomoa&@33aiti85&L;X(aB0wF5A*Efp#pogN;sLvSr4_>#4)Flqz}?tu5g~DR`@HNglV{Ffp~UG-UBcMM@!)OTriXG8sUMsPA$(R37Txh4s`1mw`*G1(|WX_@&LwTpc&FO#<LU}(crD4mitJURWhImABtUD5#nGPscb|M?0@e{6wS_aVivv-KkpE_RDu<Ece(Zw?H(t4JNvgkkVS3;7=wEC<MC*1wcps!)o52q`%2n9tBF)akKb2wYeeq(MENQw9UTVd6|`nO#v1sW<M7#e)M3;%0O4eW5jHz_(z810zCR;+_s2Ia)PPW00+*OjJo^iW#=@72gsWVN9n7qS8WEoa5D0|OE*CBI9lN^@$P*NglO51k12*DYc9(aJ<vuw-Wu4GXloGzy%*DDCKC0VXKzhzwqU6QsLhTi@rCC7Dwa_N@=hsbZIGMefm!a;tlLwj^xxzjt*zB4c(CAV%u2RS}tqzG|1j30NA5F0jT<$l%850&y>S1_z%O1v!UXjRtM~~tzX{V*wgjq*waX{%lUmZvr&mpeAy3e`{NGR`BPW$fUlVuXnrn@||iPZ$3cy-urMzkCxmB;Rp?;c$c1C$;)b_Ez{;Rej~x3z_&+q1N=qbYyQsg>CV|APnk%Y$}kZKT!4x_pBv2fxwZcq)mGu>j+H>*$!Zzhh*$c9rj1xAD*$2>9-k?orgug_%gfcN-nR)00;ItcWm^=7r>q=-N6<JD6Nc9ijbD4FNZG9k{1+fA7+_30IVpk>^P;qFV6BwLvay$kG)-#dvIga>$+>J@)n$Z{zfvkGjv|9`l#3vuy0==^#Y;zP}fF1gv7RFq>+A4r3@zf_+%z7+lG>-48Vau|0np`oR|9{vg;9E+gn-gU|S!59FFPCJcjU+uVjisdfVaD4_+P>H;}|QVB%x41@2Q62CuZ&ukDzYfrwE7;fsjr9nCmdwZs*jI2wMnTy+_rD<-+CVXZ=%Vv39aoDtdqr6jSTFw@8<yFwvtH5;nB05!JJwHS{xM*?jwJfH6u|F4d)5+4G(T!6rjxDe{wD!1_p-Cj>Blw3EnwM$!XG+Wks^@|3s-LI4KG(m+?X8{?tlvI<E$pyvQc>x-ozbA5VtH7#=X`Q0bM91d_DDUKVFI{(;vr$83a<qHW6Mv7pC>x7ty7P?BXiWRkldJGK)HNJJkMLNfBd-qNLcc(c7Eodcz*hChoP3-06K0%%@3)_Ga^^~P7&MrxM!1fjdRiyaM+fM<p0yBW6Fa$Pw6hCCgIo9b1@~TEoY`{%*<&x*7{25WK1QFUWNqVB~o^0=Lx3841pOkL-N<K8X^}>*B4cTMv+@9X=xbm$S~wB%jw>;8V~K!nC?6;g;WP;<GbZJgZ?Eye|WxZI$anZBH`ehZ<hL)b)XqL(ePMgTTld<q%|#rU=|I>UkM7*X&91p3OS4MWPoO=S?G%*ObuY3?cR)M<#w1$P`VlN`!LIfhso%(ip&skQgG`jXwM@(73RW)Im1^4g_$~6YW1Gc3{O$U8GBns3n87Y$SF65|GkTmM54v)$pWxDA&J3@Q(@!X4&w-;V-=ETnO|lZBcsfmlv==FdoZqdY^^D-KReUwHc1UWn!8!`i_I!VJ+OY29MbBH>i<>MdaV5mWQ8OD%&`8p!(VhS%W27+{E6Jo(;r)(2l;Rn|9W^L3p>k&IIl^a$%loCM~Qg#xUiyv(!!)DU;Su;OOXSCZw<9|<tdHe^Xaj}s4J^-MmoxdbZ7J3QObI5Dak@bcZw*uiI?13T!J}~H(|x7ob-0C37QD%;sBD1#J8&4X#BEh*ZSZ>=ZIJxb&eBjqfuep0!kp5pkqMfZM>IqikY@3o1}<E?TDocF)cho+N+)aagHo(pZL#z+;>){H^|<Ct!?3zQXcF9;4`_ef^Kz`<A+DSg&l}BM-`3iSC8k+Ny`1C<&SITfCj$A1&<&Ahd5A`8#P-`KiJ({KQtv>C%Z|^wCfPhq+Dg|7?_3PGU;fwoIp?Z>W*amLJHafvuXI=GP)i3c%*%~qGvr~IW>nKpEIGO<8~X<+d|i#^GNlDCvK!3zBUKZR1wWnA8zIMJ+GIJ8cPJh&ULV(%*T?(o3G*+-I(tMF<4o6SaJSZ#JF5$KtS%=25p}aWdQvRdB=hdR-*%rx+Q7Fs5LlZLsS}o51)jbh6zyB>FPcXw7+QAEA2f0{6f5C9NW$3#*J#Kf9j;_^K7Fr8_#2)b%)e#38m?N+d`Jkf-)=1oG6bGU5=XwU#QG7%vEx$ay6H@OCb-u5}K&hrC^|_RBwZjIUc+N758p`c$#NatMguP9wS_6f1UagDZ-7o{IA~om+|42)GOX$!L^$g>ZT6#J<GQz0a<U&dzf-2CwgWhO3R=1qqahOOFB)gI90GOjv1QU`xatS6r0Nc?H9QGUUNNPhl?&I!d$lE>=_?<l1368x|v2#Ow|@LSp4^Us(ZjHOoRdIBVy@i?npkxVY*i?rCkk<!sA1k<UWhy6vYKU$LDsXUID-t;j%9&QfHW>b|+eroHM6=pcrtD$F%mpdQV1{gf$7&Pp~#<^{$?`cE(n6bm8(|n|vC`HJnpU?rPTwh7~C_-Q%v##la;*ZK?iK<488+SsBgd7gP2%8W}3$Mwaw}$0DIrHq?djd}#~V#zS3xSt4cUzqBvZw;Bd(Z1nYTY0TYo*J4W@0~`l}tT>b@rEi`VYPyxhMH@&4v;0bqZxUxH@5k5vU%5B*a}2Nx{<u;W2|lY>+YN4<d4I3b;PsQ{M{|<?LKDEkCO>Es4WE;QkrR;ZKuh+In`5it0xt*5nbd{A=&Yi=Z*63FytjEQZM<lMIgn1|<t5dGlwqpfoj@b&yNjCPpK}$3v-K@i=9W!$NNioZ2fl)f=E3obXC6zRbnFK;WulJy6g|dn%W0krqem~cOF3>6mDpJyM~&@g8-=3EkmCk8Ff=x6y9SK)<!^V+Umn#W25=XrQ{)xr81?AN5*F_s=~uJ`W&sRrd-^&3>cNIvy`27)l#*{fie&Ytxi4w^I~(#@ETaLE1fS5ick}A2z{hGXtS*iaJlurQm5hWg=+$F`u;HP4cw#HaV&-m~F>jrdG;p#etYXpdO&FDf@>*bmux>m#5)E(P!#}|}g{6jhh5V(OeMORR&WW2lx12OHA7P6#$q@OR*chAepx)OL&=Q-7;tFA8@Gh85@f=>AC`?MEkYsBNU~+TI5Po6awl%U?3^>mfwz9pVg|k+P;=o@AH%w#O?rg7N`UFa@)gB3O>_g41pXQPWE)Ue1;KcpDz@S1h<o-7)fo-&zwVKmL?grXcsnixyaw~-}V~MLsY)!Gvj3Jm=FVQs2e#tV=D3Uar$qd<z9WAvZ>H34~=~_@5lkYnVu<E>%u5*h~{Nzm#FvJx-Xcp!Ru@`nRUP`z)_Sksg1+_%6<DoF1Z=1d|?$%g2g(1o<yH+%RzQU;x5pU-PH`akx$;EnnSg^tf^UI9Psp$`JJ6*6PJpStO9-Y1K!&{j&)ZG(H1+KvAt&|~0X$U$MmDoGgoT>Xj**VOngA5ytD+#fs2!=uX(q6QX&psKK;fh1LY<?SKIDE@TjVVi$=U8qZ6qZ4)JS;y}GgRRO)dF+E3wl0_S;hFLOxf=)_Pstsq=e!c;^z-r7_<jTG+Wv)kS0%xsm1=|Yz6o>ZHsaLZcADz?SN5JpxNAmPhI*~te0wA!RQ7YhSyzSmd@Bmpeo$Pv23_O7<ESZ@Xzl}m_AsVi3Jxtbt62x%E3fSzQ=F$UmrT5Na^vMJBmy%zEFgwMQNCU#<;l+xOzTqTi3iV1(dD*(OA#g`}rc#)WevABO;jBI6`NX5yQ1{{jy$mF@#cs_AqcL(Gm_KR_~v$1b0tT9Q-HP^lY`cU1}mG^}xplb=gW$P{N2fkv$%7L;4b$dr3(%*Hrr-#f+(YU95Hitdv^!*Q`V8OlF<ZmPy&Q<Cn<1FJGaOuMyiJ<q=TKYjxl{80F<w07j9m8$o-Br?w?!t6EG7M}AzO)P$~&09sq+Zf`*~6uI{FeGb@x3Q~u#AyeSmwwN1yq^(RM+&t%QA0(+gXG%K5rBnqKCtp8IG0p&<mB@efdd_D4gu|i23IDIq+3YES0>s8rh|*j_J`Dz`nXt)gQ0VJWVEEs>EsL2PqN%Fv#2w@;I)UgKqu|^Em@KU+_xSZ&nCT+0h54;l=-axs38N;XjQiEckUc@u3RE}N2DS$8^O-tA0L%jt1N8b5U1qhiP6P##iTUff@3pyLe>Lv7eo<Ehl+U>=&NzF%E2;Z!oqPr!-4c3`VD~wrTOf&krRlnsfL4_b^;a`A>l=py%G6>22buqIlWLjKI!m=Y!*CEa?k40J$FGEvVRyJyA>;cb*z7fW6+z0f8riPfO=@GqZL1@)tPN!f)4U8zJ-&X3uEKe|!^%^{<afqQUkj4`Jp!<Z<yUcvlnYy`#?e%WVsw2jp=`-u+~xVn!P51<$HkMfA1%6H10!4u&G=}vUATu<S4t<UoSKcBii?*ui`qqzc7btA8q5IhU0xIi7A4k`7UvivX$oYSE5Dl>DJ?7ZXIs_wD#Blwhp7YdmcR9;jI{Llwoz};2iv(bZ1WW1q;;zibfc{m=o@FEyji5;E2;i`*0*>w5lAfr6zXu=rd=kE*IMA_4{G@Ji4YG=2?44zNj8+2rcd21<A}%nVTL~r_#^W0ruS^dlGb}SDRe)sZN_~V-{mQ2C6Sb1exXg&3v|}z#%OK9z7`W(WBkIw?~h^Oc}5iwf?GGTHQov!-kCTWlv>I5^-s;qB5m)TTby1kcD<@&wf^xyS814wp@%Unrt-^?EVcux#{#p+)LdZeDkoANsls{)<61*WY8~Q*CkO_PJu3>}T!tb%Z;ntg=IC?;s1#_2tr=~JDwn4mM9qdq&2wf2XOO*Zfvu6?*cT}MVA*U#7H9tdykFfiei>Tha`AU{MoV1Q6D9Ta3&mKp?=(Z|0qi|-ObfT=vpVa+*1j}_E$%m4U0m1W<<N$-Q@xf6#Qup<yfZl3zuOnSQQ`$m@^itoIF1vIzpBO3eMNz)+Ymv)AHvGYP+f$}pj)O9P^Zs=AqQ@_a+b?s*}EkJ-$N#i_Uu*>A5g(<{6Qi4g`7Pk@A34@5)9^i-LA&wlkI)Glc7dfQ{3M15!&@N&`dvLgJofQNXaiyo?WBIdZOLkc==pMASv@aWuQ%tJ8vl%NnZIQ0cQQ7pJ*Y-Po#t1LT7k&9aG62Vc>i6ZpG;PGiTbJ7eT4I1!ZT@&KsM+H=c_$llkgw{MGBbox}?tHk$hwU7`;83q$%4XU?;8AX1gXYMqWB)k*<bAZ*Hr*S6Tz1&5y&kk6-xB4tlbLGX9Q2-b8sGkUHd>q4{h+4>&R=)G5Ms<mq-2%L-u464k`&H>>V;?A@9PS#eC|4L>`-+X4D!H!#uUt;9>eNW+cqAgT5<JMOEa+HKY<Tz~}hTt*bakZyK_lyrWs`6jJGcZcfQGaC7bFr%d=X?pr<S=#TJ*(%834m)_OqAB(+8sGokOAQN+y%EQ+xhahNdRy*VLSviGKIeb?xL@-FWLC@XN3^IQiMy|A0TF#K3E%fmtLMZmVWhjN36js($O$tdk7ea9OGtwp}4_@TJ@lPyUf!~p%EJB2@MSduavT_chTmFa`yG+L%W9u6wohFT~*S@jkR!JzYYD<N=QAu1OYc;jZGwrLYhWiud4aQ0733DIM#Z!tW9ze`i*uQd^WmS5rlp+#GYCs2|GPMZ*24BpURem*ylp}7SIpVdc)QDL`q_ix2ye{WS(lJqJ+>gTbp-^f@}i*_G|RA@8*2)JA16E8hl&@vXv-W<kc%rH=($(4P%j(`vXWv4c?DT(i44E8ePR8T9o$@MXT~zcMsHfjLozI3ClB#i2)lpT^;Lna=z)Z%zQWy6Sp+Wx0~=v*}Stz7j&xwbo5$^dnF#<D!D>m>3ynIM+#(7aX~)7Y^;YgZR;OLBhp7>@trAdVHl&yb-;;8B1%fMaNn?swH>7*n^EKN$2fXyMpW;Lc#!-Ht?u*YM$*;{C)*zrOJ^1OG3lF>ZqW_bYL>Pp2$1<{@W<$KTI;~i!G$_tpX)tl{}sPc32SB^arfcm{xo2Ih7G!xIIT-t)C6;CogPmI10Al4W8_oV*WNZhRL(V{w=^ew@qhn>J+<UatZF@_1Muq!9y^+;gb&T#4S9(B+bXnX+A35Su53Q!gZX^oIhKM0`IX9c=I?FVT?sTT>+xY0>}Wxa@8nvb4JK&CqWoO)cC9nJLlXJ8WA+#^81=-{yfuo&Nb?EW6gLf^he-gTVA0#cNEEhz3B16D2sKV;G`e5$JdTW*P8jfju17$2%|G!?-;`S87&N9;G~)~QGZ@KOIV2J1F9eWdgafl^Bs4~vO~JY^O7Kc%y?OI<cx9f^fWkV;Cs~XarlTP&&0Du>O~|?vueIC6`UMaxY7gmB0DI%^Aazj@rV7W0_FHKFY#c-W7PgJpR3{azgE(O?M4ZNRomOGXm}HW~ZtU1xQ5g(;QF%PFI|2sf;;tIhzjOCF9!TF<AxQy<6{RTo5fngg{&#ut1?x4vD)(^6iDyg%SlaLF%4uT*H|`%_EVS_JKUT%&n=xE`53LeFGiphnMjAUJgeb+UaXP^TFbMg25)A}q!OOa&b=bI&lzoL;^+iaj#`1;LdnJuYTEYO}bC7X*HM@G>{y@mC^mz&C`a@@RzyDA0boswlfBNU@7AZ!AE$}QRe#QQV?mS=ACl3=nha6X{a2O4yfdH#m*$6aP*8i+jzW!Ow7;B+g?~lR2ZChM2^c?U;l4gClXa~D&8>+SZSf;Sx2$Ovel(7%7<5+g-s`hz;si?LtbF&jx-bDhmAFXG4*TpCs(4ao6e$=%7FaYG$xJbaqTg6f0+Ev7F%yt%imrlRuIPhmJ_IroFEM(!+?C5cTbuV}1>@*+30%P9ZR8Z#Pr0wZq$3AoKP>hpvZ`VFg?wym{rx@3JR!UJ9Ygg!$)!q3(AoWP$oR2M<xinaWVeKbwr=X38NYzym;UcD_W_m@fkPGAM$8D4v*M^?YUr}Y<4Jc6t1OSMe3^*YLqPjUe)7T+-kME3Z-cS&zEmmMw)?C0v{k*KJ0cdSYMcxpMcV$MjFtIQfgMn!d{}|H5GE<w?l{=Dn!Ool$vXoX9o_7dNzX~7|i8*L#_7UzY$sxUpfidQ64+LtHENSpIm^AA}cO=~y2@e+qD**;8ia>H)MuKZ!9m)BL&Qhr?Pg~rXE^FccecgsEHC8>0!N6kBNP_}r1rL#wAuYP%dS<;J*n5Ye$n&IQZ5exzHr8xQGI5p??z<*F?w7U%@CCo#$1RXpfWC=1imXc=phX=cXsNVKOb9&?Q~4@VL3V|E`%RaVhC(#rCLftRGA3TBGQAVU^tNW5zou)*Ep%?{eXEU44AnOv!S^v1Fj^&cWA1TP2yFn0g~7c1$yd_ZvU}e}I+lVGGeY~5BPNdL=<!~>fY|H8EUgF$B9Gd2a4rTa_#K73$-rjRv$gT{7%lCB2aZw!!2G4T&c!L^b=aWJ#Q$H|Fd;{Oy$m`X5rqn6IO<4}@7MC;J3kQdn|1xwI{~=KlKJK(KyfCSP3TBjw#eGW_<_45a(dmjx??Yvqu$<1c5_V|A5ki1z5$SZa}lDt%HYHP>x_H;FI66}9`47L{H2ZZ{=mH!)LfXN5Hh40k8LCrAee026ltcoMcZT79#<hiq~Arl&I(JH6X3FO%D&LR(lv0xdZA4yNR<z^4oOx{gnf<tD_>d^Rn<7-fNqtShW)<T4=ais1~_TQI^v=|!3SL`O~)CTt8`wQi!xM&#~q#^1CAG@H9XIx?JWrSi|jqYbJL3WKP6AG4TaZWv?SZ>FU9cAWRhNwQ%|;}+PQ>?XgW2V$ICOBxVbc-E%ELw<XofZCN^7L-5`;z^oupB_{xuN0lA_w^_K-hujZ6-j?ptKH0cxqy17#if<!<p@K#mYheJ}=t=16mCVD^AZH5nGEebTFhNsvJhrDQx-RKI=!ZNp<{g`~=Xly^IMdo$IG_)YClfg5b@GVDZHcmF&_lNYFX9UGrU%O6}b*ECrzP|F%4#WQ$_ND=5!|=^e@q9Q^GQ8ODvKO}&2Z{08BL1BY{5|aZ`nqIC=7}eBHw?F^i?}`yiV=+FqQrG--oEK_Hjy_*d7{HFu#mhg_c}eCD_<V!^R+Fb_UGbwIr{vg_bI;8pn0H66-BVo#TZ=ir6IvlO5>CvbP=1Nd}bbX-q;~<-7YGul+k4(J*033TR%1`B?6UB{>!ohbAFB%0x>cNoc|G4+sZrh$GQn>a8W<T_qHrH^;~?L?MkG-uMA94$O^+>$69Y+FLt_iRV{S@CJ(;A#~Jm93@BDf2*HPfKNsKw<-^{Q;X=u3f<R7E=vEZHUj*Q8Ie13@`ec6$<}jsZEMU{-h^;RsN(CH(y90=+koa==(JyK-oHzBY4G;ci%eg@#=QFk88kM|D*kNTeJmBy+;o!(cC41|CwJTxDxUNsWLSq*te?8urzf<(1I%W8N8)qJQ_tNd^5NJn^Pu*|ykcdt!0WRw{qrW_t0y=dw!*c^)$#YxGH!ZlXWgX_+trFyKR{Y0ko4!PxU<6;PxKT0T$vFx_(Kb9j>H+Th*?a69i0!)pnHS^_QTzjm&tLPh+C!;|Ii7X3;aI$i)rdsjd=hjQm>$Vjf>7oNZm@ge{0n+LlI3MkZoyg?Unp?*{F2XrBxPF$rP=|1pTlstsAEQ_^1V@AAfLWkMSPJl;;yt+!;Ng%(Q~WTy|eVqwYC;AKb@5Wx}*0paIEps!^X1wjyqURuCBl-{f8Pj>&t%o(P$itCI-JS11pjd>M7R2Sl{&u{!e%z6pE@%7DZdgc^i-SNU0Wbq%&zgo0nE7oV{V9OaM`DBtex1qCK5I>oJ^ez7}y?ChuuKC!Dkc-fY%7t1(SU-v%-UO4cD6`$vh<z>IpK7=Vv^D_{#;-Uroe*%F#U#iIb{v-~QdG%CIMD|CWY0ukg7f-c5Hf`izpo|pGa7wTYlZbnNfH-{H^y3UVm_=P}%!7a5Ryk`LM<(s`MN3?PV@)DS*i~o+Tf0)iMZ$J&!L}|oz0lg!Ix_2HM6>N~p-M!cgT??NPd%xLYpUVbz)NMzg1w=!huJCA}sU0E*fLL?GJX1^aSMP`r+Skyg|EnQ&0`GR6;Yst?S_ADJAAQ|Fm7}v%ljGIdy-oM!RO3yT?_Wc2;~6xOlXM?chad&j3}tRwc*G9~XFJ_kaxETgv(swt7iw@G>?@tW#pRELtus2Oo<W}|O07*P3A>I2DMLMi8phR=dn^h6-3mM>E7h++@jC6gQNdoTIWMRD$ptbf&tCtTI&uRm7bGl}r_YbQNuftQO?Nei0bQ1YY?G`&lk(!=h_pQxTB-Lp2;tqwVLNhN-7e~cC$<LmN~->I`zd{4nFDldsiRjf(q3GRK@s+9k-~t}O6@9szW1LEtH#WAB@-~Q45nOqsC8ZdFRfI_6r-_}K_AY&>pVGkl&a-&kOvJ3u!IDQ)T!`~jyY7ty%G2uynL0tf$23FGjMIoHa3RtQ;9+Tc=K-2WhJ?L!x4`n|G$aOD`#sVV|VehE}mHNq{uH37H&(=tG@GwEA4>b^(vW*W9sZ<+scUw+E|WqtOrU@^}9|A84zTR&T`7qWOuQ#p9O7Xy&cq9$Dd<ZhCTj7o7Ux+IxiSn+T|GLzr+w6*En^d<ULhE!Mb*|y(k6lp+}h<c|SWO&36Cgvn|eqOoT4gM3|ygtEUcR5L;QWn`gyJgZZJBI63GQ!ipD2F>zDK$U#qE04zycF|6yt#e$lPk>M~w<MS~HP;`Lv#aTpBTc$*+85rUvM^u5oJEI2n5&gBTsP3-x|E&>}=-8a=jNO7CmthwZld2-}_w6K_`vE-J7d1UvgUlxx@Xb3U$ZaMT6amYVH`7|KQxg}FC?2Q>C5KO?NN0yiR9Mgu+J}UHM|{*^H!XKQn~c-oN};_af(lJMK&_mNe^Yj<2sD%kmFhkq2Aa(MZw!2@e5{?_05Q1-{~0PXqR(BT;HtygXx143!@xS6a!OGpL5%DLiekrk7_1bSc@wq6*cCt=<lL*#Xbf0QZ6Yr@B=@A(yI!@4IY$v+DIM|BT$zP-&##u>MLZ+$q0ySqm|?yr+jYu?ldCoM?i5?@H^k%I?%8Ksc@rwAkm@EmsIjkFe*B)t%Fn;Z4-Psugm@T&-TBa~8=FH98G^N%jw`Rcf~N|(De@Mz8s8D3D)5=&CUFzD5%|9TXU04|{Lb_et!9xHXjU--|DqqTDNBD9-3(>=*$ar&(RGG#lEs=x*@FyP@K3_4csjz1EKFqjOrfZNZ$zE$nra5h&zSW}Tb}2&+AZqZy0hSKoqh_i^Hp8i6G+z+8e(LKj`AnT^|5mS1XaqHKhxpfGko-;=Uf=ok_&<`Y*$}kp=JuHaL|eIhbR@-7*7LNMV|VYsJL=>I?zenKeHlh=1(SKwkiHX?^G5EGbh392OeFS<exklCrQ*IebAc<Y~zc3wn^zWk_elUU#x{KQza)Y)>^C<7hU9&&8A>6^%0nrfB_JKf`vl`+3=5w%AccC1TJ!HS2!KE#>Jb{4{5^;eFj-_^8iVgb|J*^<&Kt~sHg6*ZLMu!n~$A*>ii7P*Y*=RrFt}%MAob?&<7;xMOHHGE+T_M2@CP{0VsBt50e<PKTvRVL5|^KRke=5%1hPzUk`;nh-*||-ZH_I+So;uM;<C%KGQW5QcT7=vQ$egCq-t(5IFb(K)RO~$_t_JBA_S%>r1&)B>9+`)g<lzFAU4_WbJ|QYh-(y;7XY5!grTmV-7<2-Y>mF3$v04cdC~jUJL9FUJTOcS*jXA(*=@tEf)j1lIL!4^PSO<(8q%xc(wr1xe<JxJ^CH$MoP8O1Qjs}R(y~+eRhlsyJW27szl#o1D-a`?gj#Hz?k?E9n_kaXI9*Hj&1bD!P|J;DU>Z3b$G%dr82Dmi)*98Pk@ml4(5qP5|1_FKXEE8JT#u(KBb}(svEb|4Ray6n;Bf?yK~(N&3?tyJ=NZwE>>NDxM+Po-LMqa?}Nqn(v4S*Ykh)g$?PE_u7fic@XqX`hAIzA3WYv(8cF$U$^V8pj0ieA$XvuWRW!$Gt4DwLdT~073PvCmZ<)#27d%m4LB$YRpv)9p7!z?6Vl6#Cj?M*2tW2V*3Jyazl&bsHJ514-a`80JhcInOHplzI4IKP*aoYnf=>F5!=?-(`L*d2F)@`%;S+xZ&+NTu6crbr)4@R}6aU6HR$o<A(I86*ar$D?<(X^|LfVb(FBT_wU>H0zq1IyZ;?Ll9KRxGw~I>+<Q8{!A1XY(JEA0Ea^x?JN*5|%m*KW^Ti5UPe^hmCmKI~R=8zFRwGVSj0<V5TOXzLxXWOYHm89LcG^GSw?fjDb)Cf_X!v7F00cp=1vjMycN@d111eADV?ch-;c`xwjU*40Q2Gn5rS2r!t$DPh1$dZQ?;itr$m1cB0z47;vE9Yy{FbV0F2!gE%M_<Dv{|y>1E-Z*-5_WfJi}zBj=~ano;VlHO{X<oIaN^6k3`+|Rxq`deEOJf>yyZrJrrO+oI^cK>fB_a-xHjQo)LWG}Tnn^BVQ<ey$9y?tZ)Q@_9tS3zTMNF&)YBCp#}LrUIij~&%HpTCT^5KW3kk#X;>X|qgn=bGP77D0rI&_-udh>6>QY6l5nfR<$&X+>Hk!23aZhw|kO8AkfWZiC#s^01Hr8VWC{&Es#lRW<^<*Pte)Q>QJqm{zO>$-l4!=AQh^B9*Kha+r5=iRB{dhX#IT0m&|@DDw(UFXXJR&z|M{<?@@>g3c7;kd|_&a_F)x#$b3k<gp#AaGP=9f~aY_yi-BM&@UuZN)k;NYZ!~qa--a_phMO*5r~(<amE{g98hUZFL(Y-==5S{h$wyGhA${~V}48x#_}&|?~h+aF9a_z_yev#`-AC+A8X^go$rT+4c0Dtw(EHgs3FvJozb0D!T$#UZCmHKbYJge&v+{R{NRGIj6UW^%pAb`5W$HfJg}7=l{~a)S3{MwNyF!;QrZ0VR`KCfC0??Y1pcf>(4}|)GWX9Pl=i4yTyNpQh1N!2aPu0BFej|S_pQ=)%r7OAwadE1svt4+6|Q9_>WG@gsxH;j4o!F|tYWtt&b@FDFo7j5k8Ba6?(7MT<PBV<6wT$s(6EE28SFNB=oW;B(A5)YJvdGCGFX7bZzTx}8q|Lj98`}iW{)B0IWox(IY_9OwsbfIw0MHc4m&<KrB7%!69C@D#5gV^M^g#&_{u{xL@tE+BZF+(jr2TqzGK!L>zVLFC)7zkor!1z2qE@-osO#tKpS5;<k$L~`^9dYmS9Mt1*ifUuK<i{bmZsC-us`o0;%>2h8LeO*7_<`$Tn$tQ{CD5jIwnk!3Lw~QA+($6t<4gV8++7Al-XN+j^mYeW(#uCGrnTqn#(8a;zIdi!CXWs`P=OSjUt;(MW&ZR9KQE>0J`iAou5?5Ae6^Spe8eq&hg%@9|1K1w`L@kSILQY09`!shM4;L^s(heXRZ8w1#tq*msbo9E0YtmZwyl&GM3%s|!Jc7{`n);#;uC2;DOB%?eE*t!wr8Aqi}&bzr6()?tvHyEWOX_Ln>Kl`}A~X7KI-7H<5R$d>-j<Bw<1(}&b?xPB!B??^GdvmzXK3!j4M_=R*qc>!Nu^~Zn>i+2iaFs-hvZChy9cntE1yH+sc?RUtS7X3$GY{@K3j!-2D=WBV=8JnB9%LJ7J2h}K%U$Ue{o^2&(lH-;|L9JfLNGVfugDAf?6($|D;XD51zFbD_bF^HznzFzCGF_qKq&i~DRJ=Q$x}zJ6!5mfqy_;{7$)WM8mb4Z8DKfn_J!|yCa5{Lxo*BGs0k`(YkKGVplSI+4Hgw}9TI8$VL;t{q-&x&w1OR4v7lOLwwN`{@19E{%QPt^;Z#?|vrg`ZV5oqzy#&bR)j3kUKnr2b%sACDgd*1E`z79|M2|VwC9dw;{t;t{Csm~$;e02e|DY9EAKBIm6zV!fQ4)2pXqeuc2Z7!CjIE~eqWW?N-COKq|uTDL9P0m(HZaf?t)-`RYn-Kj|IE32EC(SuMv2sNQk1`EC_Q;-9hx6Z#dYb4x$`f>9tkKjO#<RRUeDmXISqhcp2l|DTmQ)LrG-8EjxT=^gxR{u0BKVD6JjoI!2;3`#w{`h*Trnv>!t3!xw!U-Els9T|^0RICxoL{ENw0M1OJ<?aE^#~Z=2=p@5Yx-<$qLXxR;yyxN7s}^A_q6#NxwWyB`&iZ*5;kj8J`^t#0qT7a;bp`Og7eT#l_~gP~_Qgtf1&~K*izjGQmFzbUVKAE66}7Jz~O9DJ;)e=Ac|;f+*?OLor@!=~D~H9goVg!}t-9Y$MC$dL<~rRn$DFrQUaI)I2p!d_NqItLqs&r9HW^;1LY3<}~Z(2-;q5psT#ti(XjeIOj=CSDBxH%5P1lA&RRnW_v}nvDGX2-)q@Am%aH&pRK^RJ}SLDw1A$15O4Hc9QB=&-l{(kZX(GosjE)sG5lLNG$c{1D|`^3sdbWlpJk-xK0Hs6?@b<DCX{%r5LVV&M~Vh$TV)S|jWrysXa$tNQ$|z&P|CRk&;?uz(Pgl}4WJ+I1CSk(=xO`^U<X9@m*@m~qoj3XJbMuSTBs^kSkz^xp>BXsj=!kX^H$D4n3xOlvok9{aPo<yOtZ@}9z4H*d%XZM@l`nEpH{dqA@$Lcjq<U2?pK@SiN28D9JPj&IK2<B5qnF>I@)~)k)b%~o>cZ5awRaSK@e4YWtwA#UokOp8k3&>-bB-&X&qyv@wX(>X_$c+HV`g*xE!7HvIQxEYmh#P?2ZxS14u!io!f(TgF>;rkyXVk1p#S3jOu;$bS+(9j8z%9-Fq59?zk!lG2gT*kb|>GNbugO&L2D2UKP>PX=w??A<t*vWhqW-RY87yh}E9FKDguzJ~mxCaIA&&Yb?e*oYri{p8qFu<`>);%R50eQmS?@E}Mwndz;&GQKY-DR%;N28`(r`?c8IGG&G0eVV|+&E3*?}O`n?p&LH9VOj>m}TcqsK%0GmBxl~UBx#t>rJi_w&{a?QKdHHk)f=a+@3tY7^NajTN>erV@Qr$G#MNL0JvHfG&gQp9QY5GUr^lW=suI0bQLhAp*fz(#YTPVqlm`0*gAGvc4Je?v<55`m(FRX(m{qMpp@)lrZeSZ1aw(LysBh@`Gwdb6rTMnttfmbi9IoH_LEQl*W<i9(Wg74ZRk(pYaCRDgU18Nh=wZ0JW>+mr$ViCjAgLE2<d-uw`GGwI2%9_NIHHwC=x<LMR-f6klR*f#6wj~<Jw5U{eORuk*)4rzVY`34wI__PEaAiiJq(`x3NdFzG>_GG7A_$R06T?9>Mlo<}*IzIGtk#yB{=E4<r-xzp&U-IFq^93X18Q!AJn8$lv7XdMK7rQZ)fhGZy6=_9g1S*IwNp|R4~G;f&ZBDVwvJhC$QyJml%sEuC4mv(UmSi3-_cIDW_%O6ZuG&XxI{KSJ<TX`p4qq+Qe|ecxF8w|@05P}kPAUHgHv({G?94{7X6>6gd+Q_R;~G*dHQrhrrAx44;$A1I{*i27tApgJ!F{2lLd$L2@1aE?=()c$Ei#NhrmSo%Rv}p7Mzh-vBcjK@_BKw6|nlV1?G~pG!@?nwPlmO0THq<d=hIjlZ3Iw@rEOfKJs>?8HANxZpXdjJ(cL974SC6CSi6QLflMh35a0tyYR(*7KU{c&2*6n33eb;eK;7WeyS%g`6>%Vm)X4Em$ow>*5X_)Z2jFK<n?ZYL%IZZofLtXp`hV<0=h~E?*li-F|-~<L{UIglZzb0(s9pNVjf%Ti1BHkB&F1djFkhOrPNpf$-n?`rA($WR*n`t&^!7hJtNcD83sUl<$!lK?^dO_49GKUz4;WMG47#ZYGzV$ru^h^lIWOlO$hq(NVs}Kure7dy!5aD_E@M1K8h1|VHZ31o3OQ_v-~?5fxoSGXr1rj4C32cEdP+0Fgdvn96!uL_bpA=>=!J|9VCcEo5i{lmr!m%qI{g-nY3%9u&+eq(TKwz0SAqhMQr7u{+K4n_a4>ps<9nRXPMz2a^bT5)2hAF96Fn0G{Z+AN#Sjvpm46=r6u?-Z^$`Hj#vc%?VrZuKn5(q{I`daWWqVM;CZXO3Y|haL+%t;Pw^(G_We6uSYIRb^`n3>H+FX53m<k%e5izFW>5ud50kb~B>V%HaCD0yd^5{QLON*capSia1dVz&F?P+m#lQQi-R5ax#BpMeUH`Uhvv}~>@(DTtD}MR%Z>y5L^c2T!3NW_(e&N8ez+m0=i*vcskO95}*s<&=8)#-ONz5GEi$zn)qW77QHaGh9@iD=vaKL=6CWtvOCEKRzhv3$#E?F5Z9MJ5mJzas2a+Kb9C4Y?FO2TUoRr)u3^c^(x={o-`E}G~Sa2<5uipwYDZW49KiM^YlAd2#vR6JO&pQ~H3%)xLzk^3|VdLPp|4gu3VP+yBxW`paW$n9RASMKu^l^}N`vQY^QJrq1!GEtPr0c~4ySQb`o=K?{TF|XDxo6jo_Uing_!v>e<%T8XZ4o$G*?dSvL5m}Hp%zi|i-La?(EQ+?W0b-3Gelerho~`KWfOT{0x^n>(g?+}M@&xCbLSQvP1S+s8jssydv^zH|Q(->H;dHyo*rnwV2v5c9;xS*Zcr)?<J`N;S9@1G{r5w$ES4y#PP5`ba2%L*^yn+XBs-Z9oU`;1?y1L!r_3MGvvzP3VusYxa8@^L$r3=~!s}Uv>r*ck-6N`XtUc%Z}#%PNXZ<p)gmC=b)(tXp|h_ZKk4lT-PV;D!$a6kd_)w&ZC<q(b1Ryh1VFJ*sFffVyTw3~EO0StCM`Q3tg<U{B(i6uR&NHy3Cs2u20?D)li=I%f%UzW@RD>vOL-Bik;2QXT?$d^xd6Iu}W;#TaKFETs6sxNrM?KnP_$m$;g33U(7c;^G39V+QhDGFrGw4ExPAItZRn%^d?69DT{+w1i`1rL#+IOgn~_=RFJ^cu|z_~ZtZp-uCtN&G`^>`?K_R%$kABb);!$EuxzGBNI-Oey?}l`#%dlS27D3&eoj6iB|iDNMzKq!L%m99<ceTML~&4=AiQ$&0R6R{dI@Hl6Kzp7W#9OTLhnu|_!M6`kHy5}kmBhk6<ZzLs8~nStMqrahmTvt<)>Q;sUB<wGYd19(-yfMsSnuZ868i(=IWW-HrD1(;(ojYS$wdWAaSMZ6`RLXnO;*`7<5qQYg|wVh!b*G1&&ePgc}U_)=wH^L2a8kQh{dxz^@cWK$namjg@Ra}n*CCF#8A#27SPQoN$)zdVa*)|o;c4>F2JiL@vs87Tn9j(ax9O8(D%{ftztSoZscsDNtIS@3#ms7@1hQsg{G!(FYcAsc4wFxlA)NAl(;oZ)bV2)}lfLBk{gf}H3nd$y~SZhh8;4qW$7qSS|c-GWG_FW50C_x{|deR9M1S(Q+Pxl{pK#!j|AiKaCpOOAn82tn@bnQMgIz?TLDprYc9+OIBeNXICf|^9oIxC3N2bi!oA_P!Lb3M>q;~sa-c>z%HU%UZ|G<lEr;+Hs9MMsh&PTxGHpDD^_B14qamBF*AQv<!h?hL#@vxB#xT{FP)vAy0nbKT)ox}>Z-eUVT_06P>u#IJDk`WyCpdA6%GEWl@)lMlrqIB6u=?noQM4aHu>Lf|1=zzJ-`9F#0UcjHw2?^tUH#o1)nR?+Ga!qZ^cqQ~-?pj<9@fhv&^{Zes8B2?Bxsv}GI<6tn3>P_$R2;I>>rJ3WQPWu_5;YLqOC^OZD`d`Tb@JWWKygzMKe-8KRc9mkU`_eBF?{sWhIgAB$lq)81Wx_U2xqssril2HkJR_K;mWU?&&ub5*%%i-<WL|!OEY8YW%}?Sxr50!LupIb6j5LH$|2Ia7;=GhkMU(@l;lLI2&5@nnaI`(srT_v&BpHopJrRbplaKu+GoE<M&c3F#PnpTG*hua`gynkn^0{|+$&&!kgxDQ43D6>;qMWrWbkppRhd6wccwUPw!dw2w;0;f;a}SF_Ft_dVsFLt5mO`+5=39<$MIoP=w*vR^zI{5<+b@5yn%em@I9!0DWX{PNF1p!=T}a`9yc&I8Bx*?QY{ypEV)KCtEBvs0z9*FyQB<*h^iK&`GXrpIhan$yOEV`5%+)_73C_ia=~@b?qfh#VQr{J!*diEO6cTX8@#B_U3R>m0cYlCf5xF<rFiH<^ZJ<h-&AipPlmsI)&@fk_$ZIgwxE20o3o+bTb8x&>({`tx2B+nE`?d5CkODqiOML`Daqk!z7ZN01RMp>xlTqK52gCMIKt55=l92DW((&^qU23@VU}kCgJ=pWaX(^5o(#~DII=cw1(?pn2+eM92mqQYLW@5948!#!!Y3-br*eEaqgc8pah(^srllE3E42#82W-D4}U?)oM<_?pHE0JbR1Wb!^^dmRoM1=Pz7*P1GUowe{W>#5;EPc0;R%dRMkBZP?JkohGDa+0<F$UgR$bw?92Dm6K==whWv_E^{jU~eSuHxIleY)Qmm}v7~{z8e@-gF!jYawqqA`TaT%I2cc1_H;(^PKq|JEO;wSha~&RAMuHcxpC~jo_9VJx3b(0q;H#>+M4NN*^`9#z4@=G%Z3NqBC3y%4N>LMmHiby>LUrNe1RyQiBI*a;AaUa+OUlbIG&9sRMFgBp40khQE#|t&01n-^aqvG-0!pWie`;_b&wb*VGWM{S)#)s{)!_9?uKr<pRQ!kxbc%M4nUxrr>%GW~E7!x}N0nU*4Y?+@{Nnj{PehG9mKwJeJH`JITlwFWnFFgY3B}Zp9{<@@aBG&KU3|+WF}mSp8@C+Naz`h57ut&-@!)Z?VZvbkA|r#Ne2BerS!K>eHzxy7>>YJ+=#Vcw(vL9N*^dT1n)YsEM9OLHDUAH+nk}kBtmsgV|l_s0mo$@D}oW_Vx9o7*dc@K!6!zI2p;-mtmg<bG2DDJEBUdWNX^CIrQW3eS^98)ti@l9Em7@19<gm%a?UJ__4q!g;eBR3Sz8w%9gUxe2P-%<V56h%4A{tJus?#AFsySQ5e&VyUoX4K3fKntI9R1*)hpU#vCxzzy~4sgV?3VCec1Y5A12XZCds|^hYGVyXOXLgZFIXC~=s@58Y&0B_ph`pFlW$Vm_!!V6cCCz7Ba5e-#ld5-@&S7qBFs;*ym2)ODTf;<z@({@AJe+4X&rfL<{KB`leZX4t>+$tC*~u9|!r?jF5%j&UJ>#`(F`_}tyuu`P+ykZLx5VAP`=9$dAl^BHz*w)19J13VjnA!Xjg{+4dCe8})~J9YCuN=4CY#WOsH25`jl2eOhqcu-o3YU3uqgwFaYSp9SdPP<bxDrfgId)#YRbSCy=QR96)8gML#@ci-j*r1-?<zsbymOU*ic0AkT;-NopczLD(k||T-1C{aQ?b?OMcbS|)>_V`N?Zz84O#&t2c6E4O7J?Ru4G|I`?D?$>bY={H)S0m@hC9qgJZ@&Y9meu&M!WTe$ACP<8i4=9)6`1c9l0fjbM>^x0eL`<ugDBCRkwvaY4wOuT{g+Y9}=&=zV)X}J9+wF;#<<dreUiH4~Wa?igM@k5+J!so>uRvE(2FqyB12OPP$c*yS*%^1ayn8B!7I38!41WfK+O<nu2eTQ3qqd+%$9WM61RnwojhJif##*=5;e>VHJ%<L+<{L-%qcs)Jpv(ugvIxnM#2fQgg%!g}+jrj6%S|wV-1fy&T~+N3eJr^;E*f5GY)BdX>jH<!H?p;@a#In)8Hfw=BK(4B&<~Zdz8yoYR$cPrwiwej)~ddLd9cCM5&S-#|%StSY$1i}nH~ds&yjC<o`sgLF$D4)eSYZL?0(zz^-)JC?3X*W)ja^c}`I^&F7k)eoyc<n7?U@Mfoo@1wznj@+;d@f%`8=1PI<rTh7kU6P~14Nb~?0{-|R0<c3@K(z!K!x5e|jy3)YdV;|w=tg`j8D<38g1K<|gH<evs38BPPg=gfoU@vD{hNbEGTg+M_W5}6K2X2@6dO2~OA3#4P}B;czh%~5ky~`_Q37l~jvT&MB)@W$2KX+ujPB%#%EQlEH{yBJv^4Z^B)3d{GeJmMPzv0%^$hn&L@-N%NX~Bev$CtJ&C;L0?|!jW&~#&WJP$u$k|E(ud2~O7qgU(+IHx}PmQ?Q-8fQy^A8|1Tsr{{V_O=b4x$?RL`8=t<t=QDQbh`sAeaT80m>_hO=85w(rFRJlI@fYw5S&tlmS<yQ0rw4W-J?bbhOyJIBtaqYt~byFWN`Ys@RkVYJ~D8tg4xUD>oPl&$}C;fpOcgZ7X6~l1Np_v3Ls7q_)lfMig;VKToH)^8a%$FrRduu^trc7`2lrQC4vDp)}bplh`5P1txOCbk??}7U*(t$6LK^L__yXi_~g!nOiO}-6DSNR9&k~?2=`~t0C9FQ->&R7<f$9RK}@i;?TL1&YVGIiv{$DUl|J|HA^L%SYyrR1aPC623ev987DA>~vk5M(8IdN@PY3b$JC^3)aUreIA;mJu&DTHGw*(C%<ziA7tjJBNV3@2Wu-P`gr$wVbv$xDxc3j#gm#>rPf)$?}F=Q54QdVuvWD8DcpPw-YHAuEVdM+w{zM)i=O~*G(v^N4wh^_h=rv)eTeTw)bpYV3IpEfm38jATh&oHI{e)gl5ZLd*WqL&zSWW<dE72!4!`ej=Nj1Rr58pmea3&+QK6_V#Xb7=o<KnY8EW9{;~+a0nl>DVhzF(aHh#gJD!$OOWbN!zYP%XE<~H6yGz^Ey0cJMpAeV`#IraNr3GxD(AiOE)<s5Z$h0=`Al1MGf^*xJa6ve3|HSdbg32CaHuCI@}}Ttb*A7Ep1bbzA@b7y~F8dB|r@?#nUaUySgN(oq=h}8xTn8Vmqe_M)S$<s|_W=$wAzD{#jrxXRZQ)$c*Ny3+7nwqPu+Ye5JEc0#9KsmkeRass!z7${FLv-XGbTU2U_dtrwRr(rn3~1knYq)r&rpu~Fo5b`jC0oss#05StCJ(yb?zrH7+`Qj<1#FL@7}FjVH{3sDaPX14fzd}$T4D(I&r^$2t1P+H=@hqA-4)rldl%4V!eFH<Wue3VlI_XQZ=EqjE0ct<TLna=){*E93BVqtALZ#rY(I0)OIb60{v`45f_J;><b5fxs=Ge4ZoaL!f%rJlI9Igxgkp1;lrc@plFkT?#wtOxrwIV}I;n?_Ui5)=DVM}qpViotm)kGEeeyK$U%Y4lE#8!NK+9N;5m`<&;+iGY>Kwc|mAI(_h4{|W$DJ6M<T^s;iH?{&Z~v4`+R{BpEjE7t`?uL&YFxh%jQNYAHFD8wWkIB&>Qk&qLIbqbZ5eK^AeV_?|Iez5+smP`pn0OSc>5S(B;uM5;cW0xbDpA((*;TYB&=>Df8+g(>W|3xMQZCmY9F_@3?d&l3I(qQ}UxS3_NXf4}e`#`s+Ed9-l|Cc-$Uuj)oRP@6w7uqrGYMQJlyW9w5>$Gc^F1=PNsP)<MJR_DD`)>CeWdgyRotcnYjI@LBGC@;_VaP({d8+$}60U5T=WA~M9|B(qT948^&ne`OAIPjgf99_7R5oQ#P=d{T!q`1ZV)k;0R0C_^stVS~gZw{>gVLz}k2V4aa-6HN%`VJGKJf%f^k-ycpr>o7Tv8`sij|n`GogyU!SfIuu1y3>w<hJ8@bhr(Mg4-vc3ygDoJ@lM#LJ5V*S$2(>ICWFz2db(YUIgzvfYLz2jdPu54X*R!*-&Km^9LeH|9Ejd|xS>5+mFkk<IIM;ncO;gB6Rif<^($_TH@N2l2yUom%jaZFO`{G=L07=S&S>%uxzn(Rz|(B<<9Ivm1gzcwnrm8GZfs$q}Tn2b=h>leplVPHk+|$3LxS?X_=xZS+bwv)9XF82?L-Yb!6RfuySJKDC?4&QfLJWC04X>~DINnt9C2a|j7xf8+%*S5O;Nj2Z<bFVygcI1p;GKknVi;73Ws51KaGMg#m^sZ2O$@$*)RG5|pT;I-7;88^={X$~}Jg?bT7B1fz1BD=qq3?b2DE1|kxr;M1X_PiWe@ZL?$Ze=!sgCe9Fb(l6DkdLE8s)?Gh+YDOcU!dcm>%jJ?!G)$-BhB!m{xyA&gLd*xsU&wsnRoOMa8^|}&C@xz<+nD>K*!Y<hr+08ouFpFVX3~=Az`8b(gr_#Yr}y71o)Q-Ii36k+O(w)hy3)@#EVHk9FNyvCcFE|l{|!%@sBdwA9;NQCCu1Mc)+;jvA3x!fa>YmW}5HbXcj>L@zOr+1LF#mzTZxcM`x`ONs=zo?O3f>&7Q`WRX-uH?{mmAPw-<mjQ~Tcd_4m_o%%naIa<$k_~TkA>0QLcVR0@kLRj49^GUNkpHY;jS`h!gJq0;{F*EJES%Sss9vZ4DH%~>&$F-i?8|G>Dd={r2f)L>hSSLJ=uUy4TBorRfnHV@niQb$l*KOzD`VDrFO|Gm#k6P(DJhv-9Mc}ZWEnYs0<+H(e!`;DL`9fj)c($_<uj6t>Ki5^ja8mYB1T?b$fM%R<O^q^#8-8r_x}n0F401yOFJbOEYXH;Ye2#h=-rQXK@#u_KsXR+)<3tu)1Lox#A@i<5!rY(O4o(%GqWl#j<$X)p@1_IIzag=^MlyDhix7=+c83QO;Y7ezCpOlKrEWbE)!V3KR-(Yj!&kpIv{eru*;_$3o3geV9Gwec?m1nRiYu`^_limEYQJr*>PV>y+H{ohC-}P#<n`(@=DRSFK&KKz=H8sN9XK{r-GvF+x>X*+&qD!n!M^-odS*aTi`n>zxf-*Fr_C=<A07Fc(Le@+>~v;ZbCQC_iKi(Qqd#kCH}Vp0JK2TT&Bj-!0n+OZxZa2g@}ic|J`2xVUt&oUMju=?(L*a~he0xkMN#W5_NLtAQJ<(em$Eu_P%Onj`b!&l8)o}4DOZy~F%c-Fr^2k~IT<(bj>8SD;C9@?<LIZYW3+aQR;SbG1?1VRIO+bI5aJ3AHy_uRmfxT4wgH*_nP$erHWLr^E07|_F3ak)n=Mu6$gC2g$!vnUq;)UH$f9?D+H)(rqja@s0wOK-1{Ao|WN%{2%#{x_IqSz2$NDMPiCr|6BiS|H0xQ$&p}#9?l3KVn42TL<_x8A)0PFDTGRsNTksr?2%&#Jq*K+E0V_v5cL&S{~A-KCOk3fwzc1j`F#}Rh7{E}{{U4}v5V=Ke-XKdjrY{!VZ#V{k3kK!~>|3!&+62>7hA>#xNW;zE)8l1tkN-OY~ZTpbp#2d4Yx8lkCsoZ@Mc=yU35)MNiHIg`d+rJJYJ%uo&g)O8#WS{P4{ejjewl1~Zj*0kCuLzhYPv2bZh5YGgC3E5t9u#38<$hv;*hpoHKEIX2qe^^WCe6Y4)$Ci|v^DteFk65(<*|(K($qG0s8{g)$savnKML_P!b$Lv`oi$ZI*#)0CCR1Grbbvj2k3UA)Otg<4xz-Y@S`kms#xBC>`H|Z+?ySy{lSM4#!no+way>IWQIE-ceD_#WxI28ixlP=t+C0))-#2Q_bSe3IgheHUPOH)-SB;rcFl(#zXHUudCUF&I-;yjxxlzJP%17o^mEMy<&GCD$m+M+Wlo9o%6-~OE0?#<mwq4EV=HgIX?{wf@msO45>|qbghcLw`IiD=z2h!g+pc7G9$g|K=``2&FMUsDsJpbKTm(s!m{6y$hdd%*gszLCI_E-igk+{0D`tiDq+QV#|Jx2~#SZjyuB@)>Q2d<MFO<nwVmX8)czY+uW>1b{v)L9IMP8{eMih+DcRo!6pnRa$Gn6gbItJK^QX{S_ef-_BBTGXO$@{&zSo{j8pI~E~jZr$;9q<th*3wh1;*B?sYG%aAe00i5O-9R!DFtr7l<7M=)=XX5X}P$OQkF)i{S$f5J(!r=!5Fe!#W4cRU%5f|jUxnkrP`8YJ0dWNA+Vx;-~wa@%9Zgl)|<TJMGP|*QMAH*e!XE1o)t5@wIQ<?k0#hMi#NhWa8VZ0=TRr3*OIfDLMYAzibo^WR~TDYa>Q<U9oX3Wf!Kr%%$3uc;L)2BKg!hLRMH+j{7LK-Sa_$#e^kKlKKf>I)V1>p;z?80oBZ-o)$E{(+>#?hK|VN2?$yH9c;b-wp*2pyI6zlVvwr~{fmGNFE0OvqLnv}H-&SW#dn&sRvc`QiR)vexp^|OTKR0#2puFYy4MY>}w>p}L)%76@gzsk+tp+)(mk&kk_&U<3w_&P{nJ3XWFM(a`?&Lv#=6;{C(kgp?ZWE;o1#i)pQ#Hd_D*GD-C<irH-;la+USjZ6^JVwLnVs@Yt1Ry&FRQe_V@itZBbq5OPY=<d?kAYJPj4IXZ!Rr_W0JC+umel|oZJR4#k4puS3-2lbVu+#uHAW#ywS>8<Y8HZ{7?ddRULL5HZbKBrh}AV0lQol*@oIh=vnDo&j7tI4F(wOdeEl!oYi`fqi2?pcuP7`RoihnNUKb0ulm#p2@a8U)&PzGqnP~eqx(3pO6xKFhabawND5EQTfK<ddkKaz*`JZ(`2lqdh>~abZJ(9`C8g$oE!l^KR~zu)Uf=QX2y40gR7<_tq3S$pY;nj^a>Sbomi-1D+WE)%qg6T=qENsJV%~s)6uE!$r~=CR3yWER>(APq>DcGY1Kd&7ih&SWklXANmjr1mwGmsn7wL^f%-uvN0aDK^Wy7mBltsohI9FKJOrfPZoVBt`UDs1<|4X5;wiq8-SiS;!rc)*$ChC|}Tqdj`gTL_ldcG6US{V|1ieVa7%*@inX(3)k0>tSm`wI=tM-H5FqbfF9D>!nQffE?eP^twQ`70ibUea1Me@(vJoS%WxE)o-}ooMeAM49SHgzK(*#aa9j%()S6FzLj-2ByS(4%k{}IzjK-fb@3`R@K+Gfj#BXH5ge_(i-saBr~2IMOBVl>w~YDI*|$0xm<6jDDMq>s)>8qJ6~z_i!DRm1-EThihwjx#%&}ulOfS7K+mEU2y2xG-B)u9(bhzzm*GwuqR6keQN6{A&0PaRbX8Qn60n%RnhzwNYBUdxLWfR~TPp--i9N-7nCDLJn?i?xQJ6dCRl59PfEm@{0S@bQ`!E43&&g+X{A?k(BNF-?YlAi^+1}@a%)wb|a-iS4HIYT&nDw`ve62j(y23Z?7EwJSa2oG|v+;@K5$2+^wyB+Iu^K279KH9GlWl@`Mlc=sHEV8sJ#)Y`e<r$$XReuoAV<3H-CgaO=x-(w(@J=0ha~BYmb(Jp6w7WZgLa+QvsCN&oi;xVo=4oHL)xYToE#8KKZ=aD^ax6zo5JvaMFw#8h7dO1t;K5_ejJ7xOxhV&lCMN)cvnMcl_bw#-pvG$w$8pWT-E6eWk)Ibg@p;QT7ivl(7Q2Qu@TI`oPX<I?m`-b8(vg0+vQJgs^p(9z~;ae_((-I*~?5(Fb{z52UFi({LgE+2Kw%dU~~u?Nuw3m_t}qTzK1k{h?SfwK|Eg{%Rc;rbhr16oBaxt%-gG=-6*Z13x3J!zM;|IMrlS(sR!}xB39DC`AEcsdRxQ(V_P{C6s@3y|LBqEzAI`r#tL0%RA2lQvZz3g|Jddl2A0&;-AW+n^shk_KA%^m(0!f-G+eS-;+^D$sxR-iV;1S&`?#iPkINC`%?($FAZ5FJK*a3|06{2eR(VQo34}i<vd4pdDa5cqksALamV9BnHQay1gLw;IYacio1x+>A#OIv8=f&Dtq~yrshTniD?AXQzvXkf|Nrlr0YKr-Wuj1lp{J^0pbm(ck3A{bSiTRKx>k{RnT8Osi7s$7fxmjbD@PYnluT}tQnwyx|H!gpQQVMqvn)9%3i>IpkDC=?EJiWmz$R-`4=dDXDif2COwZ=G6$~~6x>8ZKveFmwZd=Hf@Gnqk=2)KtvP1otVpbYPb*Z69+RGOPE|7%L1VDXm9D0br3NtOF|5Z8`Ou5%^58e%C*r}$l0>5`@-{cmSlO)d3>2Mkcs&YEIAUc&a(G>BdLX!Pghqf)Wb8ydI-bQT<$XGYjaaR({#D6m|oucC|K>w6d}0TQVT@u(ml8Xd>_MSu{*0m3%UDl&CQqOFXrTyFs>rxa5NOZ+nEejMx}`9!tLi#v)}$W(;R0mPe2eqziDEpgw8Z{6D++=6>jz_K`;P(e=@SahxWawvi^L55&<H~_K)a<9HfU@Jt)yV7RC{r@MK<u>tw!O*QTedcrj*2gJ6dT*PKvKc;Nfiw^<<^V(45oLdAT{<toP;ronYmy6NIZxd5@_J6F3vsDCL`xxYZFhwhPU+;-aTBYBs``x#ixa8Q67dusv}M-FuR{>95kVDNV3!%5zP#?_B48VPQ6#HE;w9cDiOO?5GJ#K0%n8(4zc>eL0f;US^j9I4m`_1Zd*n?e{o4~~9i+kp))S{NaB*`(fFf4gI}&JX+Wd*C2rEdU;qr(BjcNj^8qhN1A@zx5nR=r4CS%lh;MG*?6LGL55nJ{;w+8`+#!j92|CS34oL~ydF_jx|zKK|Q1+%l8SXaR^(_LJq@~o!fDKXaWuw`*J%c4m5oy6Q<`Pu?JPTT{4A*7lPu3wG+ACqcs^<mRXfs#k=NKdDYtaU{WYT4tEK?)A--xbH?H=DRr6a9bX_s%WS-aGRmBDka|+*UeaZkfc^2`{I#8!{zWB0frGUh*~{NXAhJ=AISr;KYB*<_-K^xZZGk?X}-+S&2;AS}FINXA)S`5+<@xzku`W4&xQ-$_1mX=BWX0UNpp@Ko=7;=~X9g9pejv+P*BaoFf)nZ2_AaE1)GthEd?D%ZkUv74A!?XWCrFSsrZ=k4aEUZYhe1@1Ecs1!6nVslwZE09n$}%h(S_-@GB|t=?u^>m&uRyg#KiPq3FV;2i4zurk-`KB%|7Ox~kG3a(ej2{h4MsjYNzjZ+S`C2h5P%C?2CBqX>1!?>`wERR001VTfxf5F%s40c8BfVrAu#k&hNNMA@{h=rH_nbAP2Vh<s+Zcfw#3=iBOFScslSm(I3@k^l1>u#f-g<RxH^@>Y(8>zx3wD|a7%<uIXSORQ+4CoDfl|tL0VpR|sJfKVCOG#un?Lu`jh$i)Wf$g08G{hZDZR5v6Z&VzLJ~JO62_;N42V9yWI<8su`fJDA#Tb~<!nVYB`0~J6l}mNGw$e>P8*wB|&=vt17SORqa$snlms#Mg#9(kDR{u18g6euoWJnF$g6#u0O_P*@RaosxLtyJ)d`)f<rIADjEr9IAfEU4qijuStWTO<pa_LU}&E&q9eXrkqgiJlrcwqIWP~($Nka!bg*ZSnLeJL(vl82nmGr_)NKkws$fnYv*9mF;__zE)zg2pCTYORbVfQE)`2D*1=WNQe>FJJ~|hPN-v!_CXU|L>ILQHjQ~Ff-sIMIPfbM^GvBn*?Lr14biTUioG=Y)w#T3f@?*E;H^5^+E7ec2V&;RF)oj_mN49J^pyH6|tJBDe(hHF9W2JemCg?eVliorS!TyVqzB9R(f)lcPcbi(+3V`c**+QD!BMHRi6%2;@S@IegwhDLOKXM9gdp^ouf(E7Q0i<y1N)W_`hd3k`)>>Ue|g`)?&&mMtipj=6P>nD`mKZ74#k3>~-NbXDShF>HM;!($$IRIci7v7N<l;6j01~5Tw8@{(20oTWLXV(?L?I&|Lzx#Tc#-!wvybd}b%SMvJoid%oeX8uz_D2Zs7vWokzMG7&-t0Z-c?HQ{eKrMu4CmT}Y25}%Febo<9-?r&6fWqc|INC;_rZ9Yq@Abx_SL0Y-yAE(TK3A^X%;?Ffb0%zofhnp1*x9=PK`tjx~{!$G2!TS--AbaWu#XO#F6#2oKzYScx=5oD4Z`r`&Pj6;s#kog_?@Ha!im$gZ=o&%>S2!K!h|}t`eB&anm#ZqO2=H#x=#w%frXEz0Oy{5)5BWmD1YIdjFneE<)=XI){))B2sJ+~Brs*(m1#6^Q#4_&3#05xPUzRA?YkxIU(9BjNmWp&9Gf!)0FmV|3^A0)5Jl=XCSua7$MF5G_<Z#=92UL|nsega}5v}Brp-tFOI8L&O&`>+Yq0t|dHc{vV@kyB2MTO}RP+afG@;;o7z~gb3%}SMO%lg8|!=g|O;rFb`cP6m}-7`E#K*s~|SVM>g{+c1oNGJzaP7jLyShp->!pGFXRgriHv9)oVmo5iQRDm{AJpYACIw#~dZWcWhQDfH&HT*F{<dN(5F|dvo^zL5}+Pb6@+7FvAy0_r_0x+!Q?mIpxzOtO7=f&N8gD^j&t=NhL#dhdNvquKE{3~O(&1L^+bob?!o)gOC0lUG#p`-SVq{Ype!gvHDC{Pknj?RRqF`${E>uyBh4Ub@Owk51<kP4GXugFqlY6ilqTo7=u2caeXdD)>!*JJsTL_k$%SS$L`>?ExqTZSB9Ce``Pm8sG>zeGEsWw%E>=Jf4c)(9%(|Eb6i6$G))0)P8%#kpQqt@zgFoj1Tarq%yn(a1dSvc+rUkw^1uWWjEs)`-obzOb(TCrc>;X;s%!g8rxURS@vIjmITK>@GQy`1VXRai?OLxJ2vrSzzgDZxdmR=PD+rP?i=ov{3X<T4NH0QuS79GTIe1OgTFJuO1Y<g00A3#^$+jDiz;dJk%&Lr-7ZIoSV5K`@|V`Ck5s?PEA%NLT5(Sh<&t>2zx;Ep!t?ZVgs`p*XNq~Ypt$=KWk~@1Ie~`Nu~k>aVotDDXRO-X_-WgNJ7VIDCo00k_K*->v)~qiV%c(T?deOM3D|op-MOboJ;RmE->m-cDn7LrKqD0(SkgG8$g1`+9H|W3fvpdMjU$(IWJtf$MuQR@ma`-;lVBxWAZJ{$aA<T0thw0+^}-C;A%p-rfe<Ok(4SUUa`Q+9#S>qVYx0mHw3?5{8$^#y)Qo!!2)*@sZR!yL>>`BJVQmFGvXyQd{{D&@&-AiSoCw5Rc4}37(A{&MxaOm#5y%tXCt8I)V^R&dO<2gJ}=1Yd#oRmS(!p$&WSC_7EJ|=UYr7a25HTHg~S%b|1t{L$Zr%!TOQd?X%GBi93@{$4R#sDR@KC6H>gn|hmJ|0;sl`5Og%u9f96UfFk0xHZ$<;l^7KqDT#0{kdRuY_^+81K#-?tEBuAR)yoDwZhpR{Ka!;rDg^j#tenvuoMCnSe>|Z|WUVf`JuaFOJ?$F$|`<PbEUWhzfKhh80PWBEYCey~Q@aHi0YfRtLqRLA|eRmNuN~hy9KrJc!Poxv-7DlCy3HrCZ3W;$o`4;LOl$lO?WG$K^`d+7P1fYd;J4uiVFVoCM$EW6&YecLP+T$>t2q{2$oDe-Z$}7~@%qq;pI2ShuNnY^)Z9V8HPXK!bcDg}y%v>6^hR^97z`<$v;BH%Yx)TQWVd<vNTugwhRLyq*KZ<1(YH*_Xuj(?(+`Pj>lFl=i+F!NMBei{Uwx8uDXdb*+&#5YYld18pfP9E1q0bAH@(E}HFxx>9EHlR0n5+4%31&;7S*`hIr@CH*gN|x3o;qW+ST(`o*6(u&1;0f5>7U>RVs6D`=(dW!w{*v<bn{(2FUO8b?b7z)`4K`PkahcyaNfV#@F+yh=c{j+EjZx|OUf_N%fVAn7ngRiPqBtHFI(&d6Fha1*;|hKS(uH+!H<mlp-Lq6JDwj|AN&3uTffHu8>9Ysx#AOeM@Mbw?qCgeCx5?GAMN^sp?C0+m;4i=N8i?!HWXb~NGi4k@LcR1Yf_{i1z2IO6)wxH^Wp`19pw7JtJ&JYZXq(nyxU_WNu9oPPbTl1qRS1CPDsp!3C>H=^pD~j?GidO@>~U+jcSb1huU={yzeHPI3Po&1y}-_0o91ziZ1^rip&~~ChOpocy~NVKXgs;HgSfm{_Mx-y_`l<Y3UI315<ak&dQHO0b6yK*^{YE8)L;uRm3|zSS@d$?&FkdK<@k^$-g|`%qy(hh%=>Zco|-*ZyHhnZ|{r4KL_a@^d-aKQkIQAI;iX_h(6Ln9QHlWJ!9@1{(g8=Fxp~EVxB_k+J;s3<cg`x1G)rI+kD$~T%9bnCo-k4Xa?-KjfhSH-=`}(cEEA*m(^Cln8I;pECXLd#1k@K%Wp!paV<{*Th0c5OVbU$8J<+}c^)cc@@z)N(Vp`^-7exjy3okEwfOJfFY#&`ID-(26JtiJKQ2#^<V9|XDCxH51VrPtlLmWd>lFXc&pHZ-l`^Yn-|Ffw+(HrIF1;LGH^zbZAW!?pK-ydzk)vk6CIQ3?r06dod5!!LnCFJoK4y8`;*41xVo7#U-@G0-gnU<NTHoFbFp24J%ZOoX2I4aw$Opk`{$iFm2H?V%8NhR}wIU1?j=r3p_(($l?GCq()aXlK!>`4QBhwa>+LjJH;PwL9dXKXxSMpoGv24`*eV5tOm*~j!c(!HW8oDur@G2Fwd>uB%Wyfr0)%>Y(UL~mhK34501RQmcS?a8N*7Cffa|c5y0D!nZk^6j5VHifmxMV0Oci_Qcy0#Q$PD3^&)!zhF?B2NKa@h{96J^sdXJ6xa-;K7n6}wbWM!;IMmN6;0K~lT{k4YSK$tUBJilC~bqExE%801FxS$h5g*8a=>aD&q1;4Ll0JmAlFFPAMrw>L=zTaRDwcTF48zh9)HC;u`$n~aif@F6XF)|+(h2Q|4DDSNpkR_b+XzAApcw)#*_OMA3oxY@gE@|Sf9E$9ad2r@XF6J@uzD_e`s8yd3c;1ksHRc$2ke+xOhZwi*;a33gcd+DL<OlqJvRCU^&AY5`@OqqO;uPaqhb9RAK{i)gkc+WjIPUn2<sLVh~lkIM?uOU(%0qqZuGlS5iCwu`??BibblN<Bm_9#<Oi7X7)!7tMa_x!_+M(U_)_4LfwS?`WM2PDm{=O5K&;h?eN1t-?Fl#pUmQ~|fjMX2DN9eDL|>R8NW7-rN6bY>(NRJl9$-Xl1^qyD!`*ljOSV*zL^oQIOP;TMI`=kZM~$M1Ha>+&o2$e6T@+bR}B%7K3TiOOn*OG>FE>a5)&5@tyC*~|zqA1zH_DPp^GTa~(K2d8-?i^c}C2Yq=;4e04_brmFzeXOJKfN-@~6MZ5HGC8$5P$i}doc3mds*T{@M%2TkR)baevkxNMK-i5ez9)aMwxx?O?r8a$oR`uQ7#7Jw9WE_4IlhcGpBKEhs|hPKsE?<)+6s%0$DLNrlIoV<_iwF|vtIAzN|F!=F!lF^`k4)c#%&(=jWtDN0@9`up~QioQuxa1O;`fm*6yBaa!E$n&(NECSS^ZZhVH}G<SK(?V3ezZ7=ddqgYI36NlHF}i8fs?E14q9b0X9g=B7t9Vo>%Z%4gNaHTr8*_y-ssJ%Am8uK+bjU58?VH^nR~DUe^2!WkGW9|6l;Sac{7IS-2pSzC18nyALBaYH3?peGMQqB=UTb4PoK=l#K>m4e0ZAp<Iy;KkapVOR|7UyTa#cDW(EE=|vod-ckM3FE#NM3FqZ=%|HY?LK`<cwi5={j#F)T~@wLT`Ke?Dx(2t5H(R#!MfZ*4oL5X+r4%In;Lx<m(!+Y>e7RX%WO5PSuq|*ZzYN?S;gno0(9EVzppb4m@o}qhHzQg9UZUqN0;YscCSp`BU`-t%IW*A+YVuak|45k#~0`Nq)RRH<pbL@4KD+N1!*;H=XSfKy5FWv&x{Ft_@7hj&Cm)2rAr(?zheZm`Z0H&W0dquLiUW#H>wtk(mp?F1=Kuf4a8{N{H2E^4mKofJW}AYmn_1~^nvhRquR=Jr6HHSzKY2nA(>AWO{PJb!+n%R1-)|+SByeam6<t6OI<~O9blzkE$E*B4?l^>MZz1aAB#fb6h&}j8@yiE3(DD2Ik@x4b?yiVmls*i*={U$R!w9FE*-0W_tta_vL%{3<npY)xp4NVQNDKK-ev4K1ES9AR=juf@iZ)^T7wSi>h;{XS09=_=gQ@R+D2NDeg76+k)d!CZo{n10%g;`a8@UYa(@f;7Y)~R)4LP^JHF(@mbhxB>gT|R6O9|iVX9f8;>VZNBOUH#eksSQ3Qz7!I(8*CGK~UW6)4IhdGCBg`dEqxMpzeIs4s#f@-7l9>+0KPD5LY^az@p6vqo0n5XQfC0jsx!ST~DIRWUcakaOBXHa5?I(RY$ZbsIr~8$SpXJpD2+=k;l!g_MPXbtvSMl%W0QjVeR>lYLMPmAY^N`ipYWCBS+mUpq_cEysF;)eajTqut_v(=$$2A~Y>!q$1GE9O{z?8blHMibGMGv71r8Wy(lpVkz|Q__&G6csoQKO$<8&#A9836Bpnczut_^1rd>sD#dcd6mK)Cw^42122VUA1esI7t=OM%e}KrpA?14j5NytY7xMG?-RF1n<nTuloHTDKs7SP&0Wn}@;sYP<UCEyU?R*XEYQJ<Rv+Xe0B}Yyad1=baHpEcCz!<nzqA~KLvR3k>xQzAqAgzsVh1Ail0PqxsQ;D9*S!N0DkC^moj$zka!UN(Bs>~i94OXFz2M2H!NMI}{c(&wzPS1M9OUA!BAAbu-qo(CX7h2c1q6V~}eQw3)fDN)OnOOYB+wX6%u0J$%-Sym*WGkuHtB4FU9}FGKrrcDhN`KAX=zDI!Kp8b-A^(;|W7{m?LnS`G&FRlcE@a+bDP`>zgvI3#h&w$D8%W)oT<}Op3e(16xOK3SG621x(o>uCDZE94(DIRc`I4HXjtJI;(|AmrP5sGhRX;LAMc4U%_lYWHmoN*Q2)ZWN$;-oV+oLJb^iJ)fd&e!B+vds?D1->~eW~1uHLJJs_*1nJp^5#DlbvGN26<6Bg8&o`g%X-mGlw-!2cq3vd~0Z@nO`|B-GYVce`>qWmM2uX<$3Z(RYRgnW!zRXGj0X8*w-a$q<7qpp`I=)zm-7d)73i=e9>zHGJjP4pD~<?@4tk;8IU;fdbxinyf}P{98Ek<sqQragBe4@-d3-jn7(9P43^d7Us2W5Cmu~xh`JmV=*q0e=V9o@xL!s3DmQD9QV?5d{U0d|Re^LWDUw3|Juotz!Y7lH<{_%i!wrD9;D{}59`JIPM`EN?h_lxfIlseQs!niU0HV7d+~Tm=D{YQ7v!AEj*flIzsoFQ-B+5}KV|84Zk2e`0EE+3|>{;e#!~CExclES~hh4if)n-zxWJ-T<1Nl!GK}|$HMU}+}-IP((>S_yH2OSss=F#ID7kc_lz|f@$^Q+%OO2Y9`GUFKB5_qnw+AZi`B`)+~b2t%$BwOPW$RdO)u^W^God$6-jB7rK>a<Wwawq6_T9ibRS%;~+hT12XHU%XtKaD`T01q5sXEN$h<0W4XYLO0|OV?-ay0;JAa3@6Xr5#A@boJ_1>ecRu^W`$fBlmSZ(oPfmC)_~=j`|8l3M*BP2tV8I9+4Oz^S7(TX7AX7cv45e=l;I_<(uu?KmkkFHUf0hJ3k<ZSkDt*QD-C?Nbw<;MDUH37mp4C-g)st*BbmQRcJ=0fx?2gKwpuW&%6edyw;0EWXzqRQ|!+Uyj<jx=Sb`d`U`?LwDU{nhI3p5bJ79X2Or7>mSVGIIlUX&j419+gxNO&sTZ%>d&+Vk1JSP53JEpd3%XALZR^;U?E5Jj`QVe4?U383)_p=7p4J73zI9dEv`2s4a|(GR754y^>lAHO_Xn5<LL;`*sC}zh56eS?`Z&o%+YrtpeCfBRg`W713T`-1uE_y{$oK5^uIX?rXD9xXrGfh%A(*>sHsfSpJBX|>xiTcDnx{rS1;bsK(y&keyR`@U9RN~1sKplCBI;Fg?-C)!NLsz`Kr_&>KPQ8}Yd=P>t9Q*Q?sO$`(nd@?<aO3yjp@x&d|fvgnRGj_E%G3#1^YW8z((QTc!tn_*Hk(;!HxeNlmp0>IR<j%N}|o?anF@ltQE-P7QM8F$`=3H>mzh|Mo!WFiL|I(!C}7gV4~lb`>TxRZ_gc(zTp%&bkpG%w{il`SAQyD1(^*aNf2MbrnWne{`0alRSxG>1{H}oRm#;U59{%Mh}dj?b7<is-WVzRuTU}8NT4sI<<Psmd^@&gO6IU+$h=QtBip*{5(du10hV<u7|r)!i0}l`vG37fI5Iz#u?s6NJhbq!b!)mjG5qmW0|hI{j*afq;_9C2GR)&HdkXRnGK8vEu4Wz)+eF=vgw>n59m8O>X}=XQfgXY}eomgB*rII_&cRuzPJXd0F}0$CbL$Ago#G4vi_PduxS5)&g*WGB*a3G*)V|9d-Lc5~wSk}Y4mwdL{QZ5wj8M{7R)MLWlD@F159TN4y9>Bw?xa{`@*^rY@-2g)!By$_x53e&Us{?5GABNhvV>=j-0osg@C_91WSr$#qw_U?@ayL)eLR6$IAK36Q(US-VFzF=<l7plfejEQ*0|3G@Ek{6xet$w#Tf6sPw2%0=kI#I+0uo-KiJ>*a|B%+zTqEJqgG6OiM`;ZbtO=?TOd>ko?H=$MgPK4%En5)n=vIMq3Jj}9{qLwXBy^#<oj#>X(6ttc`5rf0Zpi|tn95}iN%)=D8PQP-MMED4nCUf8UGa|Sy(cX7^a_mxxnx!c$vZ!@HotnISQFdN-6-}3oVRbAgxPp>_4~i_&oqri8yD&0gz0VkTTXoay?w7)su4ATS?cnp>bVQ<ztO5l2AeL_;i|nydxLdpBAzBJw%T6A}htA5cK6Q^l~OZK2Ozz9;I^S8sdHaM`#J%LdAO#F<dZokao1w`%GqfaW1nvZH|ftF0D(R3t?Mabu4z^s?L=V2vjemr>$g_iSoy#htphUeQ)=)5a8fDnKCdP0!^;Ilv~;-MCs5aHwqp#Wi(+t>$}v8h8kF2HKoboIDZLUttd+SN7;*Fr&A<j<0hNfKH*W!kXTV~S&hGcrGZh%aIJHY!qQyS#Rz4F!q>(MYz-PV!m*ok>P&VBF3(<)h^?32>Nxq`q>f$pIxx+ey!D~rOcN-%o&IP$RD_DaoyJbq2MPqX#L(tSuG9Z8-@xc&2dS*$xi5~9eJz{TUCsTyC(x(w7W%V2ct(jI5<$2qfZ&+;0`$FoRdlT|vf*D%=AJ8VL$6>zxhZ2p`{FS9(<|9q>elt3LxFy(z|6Y(?=0B2=(Hy(ideNSGDC}b9yz@kJj*-4@?10%0q~9SrL#t=KmI5<DFKPKP0--#JgiVUOYCfGQ*&5|JV`xUctkAfL?XR*Nl5eV+nTz4<Rf+AaI$hRC&`^?z*8W^^kzSu^g=1JvXHp!YzfK|EvL$MKrBxBBNe+sZVyjQ_=U3uN5yKf1ALWQ5tO#OCl0$siL6Y$-^$PtCe+}0pKq=HWToN*3b+AN9?;><y%bzM`nmS1;JmO>wrczYjDX_bj)WjbkxQ0vz`!*842%}t*C9i*cqq(ZC6WX}<hMO<$Rgs9x3=MI(z|ds83KOVG*klcQbrn4elZW4tC!6ECOjO_2rMQ$t|Ts9k^xMGnXs&$ND|2!C;geSQld=_-(n#HF|eq)-AEwGTm|>0iw+yK01|CH%{fe#ICdL9S`pZt_Kr;7d10=QC<~kystx92ZA&w1XK9Mhkn4rtHnWg}llE-0nr-p2cX_%EAPf2#pa;qCGp_ciY>77Y<OxfBDH<&J$~CZHD`2IOXBmyB$!BmR{swWlpvfR_(~Kgn`usxID_td+B{?p_*a%#PD1nN<u-hmw6~Q?IlDcUenQ8R(%|%@75`80<t%-Kk`GvOnGlb_Cf(Z*oh^HLkA=l6h5gIi@JpbqKPCCeMZ@JLZ#zOEfibo!FuVp;s=Kc)Ug5zFz=yYnfp?b|B*SS@8AuAMD-2IC*t-PF>wP6fNwg-ofv+uFIZ6%Qrl!F$HOh-nr3Oi712W}>)bBW)eJ7etKRU~Va*z0!b%s=<8gA?J{A4^tnCG~q_(`UUx)N*CZK_S<OuR<|Q-6-B3TC2Y6A=(@6frdeoi>o@lC9n~;fMen@A@D`jUgd&@Ow`P!iB&?SrK~osNA_oEvh=ws`753n9mRo<_H3H=ep2X^o00nD#f{*2ys(2@rcrY2zT2F2)=OU3K_EbqLTl?#sRRH9;pQXZltrfH<4H`n1AQRKUS9})L0ak~D>Q<ocL;RZJy{?cW6Jh7>qrW@_uLb2fhvsES(5||N76$NS|o|N+{k)FBrjO$q?T8sk>?z6v#+(jET>L(#DCVW7-b&S$k&aPxAAWiT@#}^(gbe3B_f+7QLwW-EpZA36B<-hDh#Ngf4Tmc3>Goj>e~-z>H7Rc<x9obCo*rz%UOt1V2LHl(A^<YSy9fBF8;4zr)qLAysBfyq5KcdhHw>@m+e%>opnJ+8t$vStGwuFaM5ho_LhtUdA2P~n|6PF47k-tY5Dnu(~VLvGye`D(ZJsaU12AbazTNwFLiEi#`C0zXo+Y>*D~$(!2ri;j8=xmDiVu;$OIx(VNBTGI=(+ICY_EDJ(?K!Ui5T+_Sq@YFZxPO-5o%E&pilW2lNY*Nfl6$;E0Um?S-1t%WfOT<OxU<0A_BQHcZJqcnmq%&@l1^A(gPFmEtrTJPj=79aNVEgb}5{1s6&DyPCaRm-H@x%K8{P>V*mG{HJ*{=|hUKJx<y|4p&8|vIpruNyR4OsBRpf^iTTq+PKdJ&lVtD?>i?^ukU;?-MHo9^wt+}?)FoB6oJ#&aPBXv=m*Sp7STcA<liQDSZp1JocIRC+tShN|65`<<|FT^oz#D8+GIiSXX*N8FXem?GtSj<snf)_{EFl*YC)rI&(wfZf{{$*j#(`bi!&nYV#OYYR66<z?%>K9==K8t!Z4gO6_$<mfcS7bLA0$Vl(v7R1TMJ}S%GfZPIq<B_XEjVn8FgNAXL_FGWT4Vn1y2`s<C%RvL7HRS4l9G))G{j1icO0f(~oLnBKWy>;k7o>thYC$&ad#P0!TwVJEt!u&KX31$hIA+es9MQK>u$8b2_Yt?JvdOJ>lo0V_O|Jw^ox>NPkvM+MBWk1RI$96k}B`zB|p`a;CK#li$@LmoqhTs39<Z0?EBy7QOO?3fSi=7;5lnR+M3cxnsG*~}S&t^$uu>o@TMtl0t<=jmOlu!nG4usffGExKC*vw3Osz%$u&_Us5}5Mfg@sm?}ajb~7S<%0b4jxk~H1&T-YoGUfb7!xX(@_>?mE_-4-eiaLZp6B8~>VWu5Fw|}8<6FzdNvNA*Z{>bdSi{6z<RH)Y+s2~wp_7Xi&EB4gQ&Yr>P2noi32jHl2>Y@4&DU}jes2lNByrtq+%OD&v{3Csn1o>IjlbsqL7v%e;K6{I@)xii^9a*wXqL0iStNl|8eSM}o?}D2?^xxZwrybZ{q1&gWHXsbj9vJBtIpSE=qdtqI#TkD9-ZakoW2nq2Zy~pF~UlF3;y4t-<c8kTsgn-44kF+hAijjfQ#${99j^F>E>OqeUe0(*(H0SABy75b65K2OG|#DEj7bAy#eF|S!0ks9BQCW8{u-;fsg;GvG=gd?CoN-u$<!=`m0hl`xVp=WqUi6P1#ZvEba$WyvVsMaAtcv8l95{?mCG%nO`&C3h^LYsp7QIma%U(yEgb@3nOgU3qhR5mn7O?AnUWha<kxUf>R@I7nRPGKYb07;2}Zk04fXx3Bm?gs-&5R<qalMUCdwnB5`JQ6O0rdzW4lZWkw}4Zn~LvnH(dX1}JnmMbinQir307kLO0WU9j=9Qq$3<2(jc8!uJ*&)12Y}aTg^ojSX<b$9D$lk>6-ed*^A$g;^jI#On!CoFdO2hwyE9Yj`!PVD_aa2;md3iAH`M@0qgreOlyhRh@MCJt$#<CGhrNKTVPh`}aF;*>s^S_EVeuvD)<S{Ftto$T!ipwmW&`mFMxV-Kzt!m5{$BPi__wok!23`1B^<i@ra4P(&X#at>eK`%09@Hq-Hj5z!uGXMT&vKNnuX5`rElhlE3yr;R~p+xm7=sTPdbq6mE{8>hw1FoR#g-s6?E){eqczv8xMWYd0x%-o|4+0um2b_8g;Y{eL`4Q;*SkWTRVxY!wF<jVXtJG7ue(c2ADnn9Q<{Z1jj_1_aJ&Q(z&PJ6}QdM&;{%91mml#EWEn+o(yx{r*`4$C9lnfkJtRW=m0H9o5^p+mpV8&t)mrXFuRvbk~SbXfdO7u*E>|1XMM!d4yC-_B9UDJ6`bD<w}PDg*NSeRmyT;*QN&rK%2pi;*#+P&R5TR({lyhm;JRDBX+k8C~;Pg?u3np(Uzx$&pUzxE^k?aBv;S59IR=C{r%HEn=1L4HSZrt9@i+m0ib(PD;kGIbzv5jZ1^fAu&LDF=Ju<(W`^%+1cF3?9@^3y_oQFz=)3^x2$QPOh2Va>r&I!$dZ_qk^#qbYZdEt22hHq;lv%uHG7AfzQSYq(|N8F7Rz1k;aNX?FZa=`Ym<W=`gZi)ti`$8=FQrO3~54GzS?crb)Sk{D(L%bg+uI5^=5Pr{BJ6BxWR6@<`Q;!3&M3QgYJ`Wit=l>RSPXDl|qRoaltyhzqZ`wEo}`k0}5d1+)M}4kIqB#4O9?z1zb!2tgM(!bnyvb2HqX{ZbKGE-Ryp-`PbVKA-`0sWC|iBZ<!LYfMpKE6Fs6C;dtjF5sc%BPDJ3WJ`o=$9rW|?*fTC{9{s$yccJau-w0Cv`i`~hXnI6mu@lMd3uV`70^MDW9iaf3NAqdi-BayzH)kzBKJKNX9fCib|K$N>n!VZHKKwdEv?tJlYYFOx$D793{qH@Xc$`O(g}3Szt*n`h=1Blu5gLoo8DsVjy9?;=3_<D3H?e%}q--z*_YK8qS1U8r*I`>jgS1B;UMRf$m@NQ1eHZ&NvZJfcI)vP9Qa0Eywra{Fu?5|b5QyYnLFwN!M;(M_{*rTT1IU}A8BhslTsmOLgC>WuN+5mBy0n!W!>INVt@D;<>gq!Vc_t@6K;x3G$coC?Oh{d-@MOoXZ@=q}qjX}&%%J*O(>57(gz<<Z4;=DCL4~#J#}JNv^|?Amtn(1?(;Co@7K=%VlIGpum)siajsTw$%oX;(t2gCIeed91u}vDPa+{mD2felzg%dOAnw4^UG4kXH2c$~_&V}<w3Sl^;Aq;xVw*yuUgsb7<dao8_U+f-w$@9X+9&RBI#83h$i<2aFk*WERO9=^z!xHFojO_nn&z<oLDU2sh9=DYQiQ8#%?yGQcoVBTZFLf3KXi+X*63)83D?LB*X!s2l<~@kHIdj+`;GBTK4ZYB!dg9yeHVLPtGt*{Cd5<~0iJ1gj-npRHj7PFT4#DeKtr5Z|`?hU29Ew1DiYM&Rks_|v1g5|-zEN{PbvuZJc}PBGKngFy4nm~#_pfX@qh`Bw0}laP=em_{=_8p)SF{agnKMA%W(3W4jw&_-6=})Fe%s;J%#o~SSTfUU2<GpfZm6M4BzmEp`p(zK>>ifR`NhR9)OcLMg7r|cnx*pEcv3c=AFPJ_$R-UlTXYpFW~QGk?K2|+zvaB7;xOhOjTeFC6G&1hUf>0ZqW2Aouzm_XclY=#YRFO4>1Z^UfaO!4A>kk-AlM;ruOxXE0%A!^>|y@?86N9;`$HPtg#q7szMsJf(qJBuCbx$gOjmb;D}ZRF?|E2qtYQMmpat927+h{Qve<NR4zq>;tq&v62gIZLls?7%6^()13Ge>^G~$78CB!P7iy75DZoefKn#GNB;S1myMcwHJ%ZoxG=<tFK-y)!P<y+h*ZO0X7y8iPq;|#CaKSS((I36z3&V3%Fnnb;Gb6dO6G!eL3YkBbYYXax#2l%G^WW<;Kuz51$?lMnXT#`Y|h*b87f*D@69T(g+10fGN8LW$SybIs=S!1gQNuBw8pBYt!;n4uXK-&4_OBUImLx<%jen2)j!Ci4(OZX%yBHggtbMLm4{4%UDCjiL=hJ3AJo<(u6y~LUlG%n!qRYJ_l!lmp*cT>4KhhCvJwKM1ALW$)jwaxi?{`Co+B0t+0@#Ri9#^GwQe?TMy;sycrGcXhsx#1#;L-~v2-Iy%r{7F{QAH2;nI*M{YzG03b8F@mQrKf0jxErmR@7xGkI;XnJIk1L-VM}exC2hHuTE4_ba+zZO-uxAm4E3$PIHMkf6HVDw?_yeMCZ*S23Gip*S?qpvxFmo<N>h=4;DB||UQiI9@3@o%KRSUc&-1gI-_5e&Se}GHMTUi%*0cd_6A_HZrFUnlEI;_z7JODv5XZU}i}g}UXb0Ne@N9l4%B!~9u0|4I?V5-t^5}{;VmY#=p{KRVFWNU3ev1BOtsNp-00I>(SL^^^E7p5RqE%XMU<_PVD=?RepvYqmx~&8RWL`4IEWU2Ko^%aR>+U!FpQ8IH{n@on#Acn-6EB~2yu0tX4Xbr&H2_gLi0;Tx*r`~0&EWOwl~lj_`t)zYosNw&T6a2lZ8Fje@8sw@&QL`4waPOHZ(p&+Do|{YWIdhD(bd|8gaz`{9q#Jef`glKiC8L#&m(tW5>CHcEmv{3gZZvv!b^{gLPuA32P6WLu9!-y{thJUW}KT+WH<VCZzk?gjAe64%UUxnfDy`wj7R!mlagtSN5V&e^4yQ>(9~-pgk+p<)}|I#6)a`xLz4eh6GSL@4`<$>z&;{zWSUkj=I{cZ)jJp9(n!khxb{W0(LFVcG?rY@22h9^x3XMrVN!_WBkOsHd`%jM$-up6>!R8n#*x0@7ku3L2ZFFcyqa7qJniy*w#UGGZ$I?ixi?(<hl8?ii)3>+^La(=-PKF1b^|FIP})L$%zq(-$lIHOB^D1j<R;8Pqn1!M9&MfSR@ua+lcS$iALYaJ!p&UCN$}DP`<d_&gdt+pGH!<sN!N7Rh{X_FOzR?QGsX@X*iFBpRX3?ko(hx7s<4$rSVUJSIdR31lh6~O;h@sd8{a2k+Um*BHNy3kNFGTe0=LrTS}T5C8i;MHM{Fi$ihc)(XyDGv*q3+bj%65cryyUoA(`Qu+unx1avkHW=viHD&?rsM@Ss->al&O4@=22-nGLclE57kW4M-~ymLF1=J{i~Il9x6)VRx}MA-O(weDdsKS8`zyMu8l}g3GnDi$|cg8Qw+(%oT;N^grvb7eC;Y)%z8BJ(0orlV<&tG`+`{=R_X!w{$y%0o$gVSrfsr$X_fM{BUXt@lMqyC~3@gihZ1w>cvfpTOy%UUQ1_rw02reaS}CcP!m-sV4tN<>T3R^3as_>#*Kl$OMSd-bKmJO(`faMvU~S$K%BBN0bAEH(1VK&lH2W=q6*|d`tyjrvAp?A!HgQz+p3@yELR)8WVr}}+iy2)RcY9Ya?kPKYtBt?=-BG_BPaz;?o^o5`;%wO%LW~Z7M?U#-A`A-hHn{v{23>;Qk$Xf4RaPQ-ZewF{$ENCu<G|P@2<XGGi*jW?&s70x<r4wzw9K(#G0AM`MPpf<#zI^A7~b5_m7*O<a-;VosvWz*>KP=)GE*+xjdd22*|1?(WkUx2}+Dd!hLOZ<LT}J-(WEKR>A+QCeh~&v&TM%?OyMGCS4Z_i?RlKdtj`aEcDUCO|_-6nah>cj{P8=APPQjqM~6QaD)R|<k|>~_w8W4<+4F@q3e@bqe!UNUf3Y4UcmcNeyA1h#GE{mSKY!^W;oz7nTYm<36*QiLwTT2Z})xhZwiOVY1=UB*G4oDdf)jENz-Z6Ijzc|VCE`Z6bh|@sMz=l>x$+L@tkRYC3h|kLP2lG@C_c_s?ge5wuWZ>hr@|<4U~e&705v$ow3itCL`&hl(vAUjILRl0<x_-vV88!-t9`B6RiHaq&}_Sisy(Ad9OU@ADz;_M<lzpIqy=7V)@6aevL;fMi;2bxdHX|Qqb?KmLN{39Q6y0i@hW}oBkVJn?K74v%DRnIx<hBl6z>G#Lh!R%Loctfsk|P{_%WGbXm7^GJlpubvH7ZCw~9}PzmpUSnUSE)`&T4&F?>GDlF|Q7q9x<ZGGBGSjkM0F^nXEVKD;fN^&?pD(R1x16R|wc}y@H4q}fWz}r;AG$0j~I+vw<95yhx#6EYh6ptU@O@hvcK7)krYq*F(hp}=0q|0sAr=GlW^+M;NshT3&5c`SP4dG8lQ-(>9m}bka%rHX!sR7iwqQE$d=0nihG*8|8F1^?N>8U_sncI-|^+xNbiWX4SvEH8T7kh5Zte-qg-RH-Rd|5MksF>dBRIu5~kCe3cFA?#i&<j=K1+92AdMsF|Mvq1yWmX{SYD;}u1hS$91~J9MYxtiEvovN(3-Gd$Alj&(&m_>RL!u194Ko=$n(n@gBlhS<?Cr_v;#1TJ-PWC7TBjpQ-V@ha04|o$5VC%}1}=5O-jOjn%MZ$hb|XG1(7nPk%(~c1i=^{JJxdWx%^vkQjroe|(~h<Tf)gB~RL^K|Z|V5|5{CE?Z?AnWHc@{&M6Mdez=J9K<GHdwR)pJtKTh}(E^voyEm1UaPes?|<FmAQhS^5ZRR`jJgn7Z`qwpwe6llhWl?eCV0t~oZndkB4Ku6T<Qo}s$Q2ht0+EKxk23-!9XnEELTHFzg<G~QnC2~VJNRJg1?-G9JA#zX1=9+_^_Y}sq8loJi1yq-wcB3(-^QuzIl`EENj?9zIV4eqheL-h^4ak2jFlYif6ocfWffBonoJh7!;~@9rmlh^cGXKc^(0R*EN#=gCF#8L<l3MWyG(hO}<?2V>hoGgk1<;FI4Yk{%=Xf3{Ao_<kAu)V*Ysy%<9=jwEtA=t@_8wHX^HX-je-n*|rjE<}q#1dr|A}Wqhb5?Y=BV!^bKWnnyc9yKfnN0Wms3T|F{UMo%Rhm*ELg@GvOyN6A!u$2|K*62X--+Gw|co>JoLA==#yeO)fg`F0QPDa<Dqx$gMN^#ez#NN3Ql(1#RR)-l@Ad1M_{Y~`*G)Mq*qoN8E(!V?K8UxFwI*Vl=y-^ciI@RfbVNdz+DLNm0(t&jvh2Qsju=@DZ)MZz~;BW?=W`jx;Hnb`N6>J&Lbc=5$|6)<cJdKVR+UV*RpF-^Wsj@H>Mn>X8Z~EJ6WWBFBwYy52mh3cx&%rBlF^!yLdlzI3JaeYlIS+>u>6{mQGObr+=JV;UuyXrdq*R#<|K4gyo9zXoU3v2MEbJ8p?kv%e61R89<+s^?={Gt70yb9GDibyy<vEGja&KrVLazdaOR-p;1KvMTf+vyxr`NTUcPMwbY)&NBf0X`VsY>xZ|-4>6N&2-;!W{u?*V@2Z%0r7Hab`ePC)P+I+8WY)2lYpqK@&I_))!FbXr;E919(x*<cijrR+yoGU;Xw0=t@3xLP|7$m2&(2Za-ZYs=08?9|UB~yQ_8-d-(${t2=8Jw4+W>dsf)5M5h++<?U_(>@`CeJi&d~QS?IC$zX-z|u?G)HAzVu_h6xCFZ*c=TQGz+D82m0heEy&<Y{A(*QMx^{q|SudJg;*8ReS|DsLK9J^gr}qfm<<^uz)ohIFDc&e2gX(d?3+cE-E$l+E0fU`J+5d2xL%`%p=$Cabot2TsA3)ZPYQpk>`NJKN;sh>=-njRmr825bN*G=KiHa!o5Fss#Kf9892o#}Qo9$fD<D(nLxV(K4cuCkx>=Na(YH@#7S^f1v_Td1Gl3CU2jBG1CfK;EN>RSbNgtWa5ZuT`W#~xC-4^?X;Re=ee+hfm`-}Uh3G`nU>u#eN~dez2vG#&Zt@<X`38<p@b-JP!S%NNF~37h*-F8SrTSOtIrMxw&v`$ZcD*_s_SHZW~#EsT_sn3ToeFBD>qbB>^FJ4s?$&9$FQw1FL5ig5h~<up;4w)PZp)PDdp&>+evNw=_jRZZ5G340V%2ekApAj>4XJNS!!(;_#^-Md`tD>RA+MHg6o1(r@<xOf3kzcgRIUK;7=Tmg5XFL(6_d7#-CNQ@v>S#F$+z^r+KN!Zrh&|u>ce!49aCb#||q36HJB_v4vUp-07zF*}np}&_pwl!G+kP}PxTOSZ~*XvO36k*C7BPTPDi4>Me!{21HZwNQVUodZ-D>wPIj@_jj-sL_(-cZl1<N`)*p;>P4X>za@Z1D@1Ab{@2_`q&AB_VlpX%@j17ws_7deI)r<=YxIP3N!;sXa@$6z7g)C0<}Au(sL}W<cY5?M7EHy*MD%4T$Te8Yu&>q&dzw>WnogRP6EE(aO<eQCCHZ(QFGcdXior3T)E_@Q?04F*Vxn@h+C1M~>#p0r6M0Z0}JTtU<StpFr{Gm;~<1P9JjZUAIl-Q4|QZ-XN|2Nk0ww+GV~ZMhe*C)p@Nzjts3Vtq(y)=)KX`6szw7+=BG0%ji;o!dz*X4mshL5y^gHG@m3%uH*5;$EhF+R`VQ(LzKI%CVf^As4eL@#?cMJCp6X-n#_|CuZ1^JPS{nv*s%4h#XS*sUMrc*RQ$}Am0n8<l}cJs-u9sq$<n8;bmUU-Kv~wVY;L^B&a}@qCfsF70mby8Eswb9tdY%)IzzaE6JIgu^a&QjW9<b5^g53&%|`r4!v;~eAP<}S+n6lA%UwfKb1<l?VwtlrlNi-B?rlE)3m&!}fjX2^O=@kB96X~s;rO1$09WCGb}SrTR4;3{WGiv-YaC<}(^CN!-saOcb(!h)D$}<g9?sMiDt_y;@sP1s>u3Z$viAg&47ESyzmmSZA$jLk5nx;$7^`+{&$%-FTBH#QDfa%*@RRW?DFsd|QVLdPE|=NIxYHJB+{`6+aQNl~tGBhi)DJkdK~o(cd#)YwG{ZkLv8F7mp%cm7TfkPPH1SPps3GI<i?N%3Z!t7^fUI*u9ZRPyRsLXIEb*-%wZ}b%+Y^*{uIiuM)j)NpTi#3?6Ubir9s@2Mhl~L}uYQMi=uJh>A~5=QPL?%aZgfDjJ+l2@P(e3@m!8Wsu>Yh4B5@-LVk#obtuQhhMX7{RO%4?$KV|O<-sTWPY=l(#al8SR15OWNo*dZFv73bbhq|gvjOxHSfggr$>;?GJIZ!k|-DMFbIZ`ImUU8)y$WVMe8M;(gQ<9!sbal-Hy0H}foQ+s6x$Ma;PrFyI-Es>pnvcBh#(xsv=$eUpw^=Qabgr`LQZNM~XGOmO81*RP2YQ}G6k66^zH)zqdAU|DD{1=ls_M*#@Bb#<3%X78Ip{Z?97gZmD*F4DNYIoe(G(f~(3ln-*9ig~$CKS`MPW<RIf{*ye~K9SGN%|BOHV>g>1<u|fhl5D^F;Z|(d0o+8^=e!#l6Unz$qIlxnkJUX~(fNGEy!KZOl5<<<W9Bw};mhvgX6Pe(XBkY9jXWuYnFyIc1I1l3TqW4o{k$*|#rM`6EPa5ZRK3JEs|uEnA5GJm@i3H^PxXKR5`Lx0Nz_+_}$=*x75lZWt9;e|rRj56X-3_P}$?v&|n@VD7-%igH|-(>s}0=-O&n>I)?%@wG8MXF}i%d`gKp^AuWx)ix(24^)%o&=aIXfEl<M7nM72+;fxcexmb<vx^h!kKj}?C3(VjS!3DFY5u)pU!0{;e6QsUx{+|o{D5tnFL}B5l(B*K!<XcK`5EI#kD~EX0gnfL8?N>sD2rLXWyv}%zh+A-Ge$oaVH-hK50>GtiibOt$>@%v^xWbNw@i_9SO9tml#fQXo);<3O=8cbII4MdE@)tAgf0?yAf%K~Wz0>lcT#>?wx%$zx-zcdn#&xV*W8g$z$rf<b~rDdlLG$Q?VSc(NusrsY8})G!yaEsQ}`a@4Vw~98a^pxpsw&OaLwkdOTT~+jEuhpz4DyMB94(i2tlrDr@D%f5R&(eVlZm==BWuP5Qprwr?T^mw{u@>wSWG|+IPU5W@MJ8q7Q#WX3iK+sL!IoPvt{SPw_>UusphpZArJaV;<-m^Ij+0<*}sPa92@SD11A2C$2m~)CPft2O^M8Ffi?=$~bpW?J*ON(`MJZ_@JyYYArFmk{zNc74qrN%Zr3~{;ijm#re)W3c=2dM-qsRPN3PTV!QPcQfIH|3;dT&$Ve0t<**pBmKnYXvVXLv=B2fJTJ+zt#EoS0M=Zg^xTTyE&fQ(?_KQ#?e(g;Oh62?M65i=8U{e7E9AH1@^rD`&`&9aP=KEHgv07d&qn4k6+UJU@9TB(3?zLxR!09(CIQ1f~GW;mO+H_PKo4Qw8S<E{9X6pcdTJexT6T{RC{`EJdlzo=hFwnP**KegEE6=QKjeZ@SME`BCT`~*tb6ild^g9RGUGZyKSEBjNn{s6<<^ZZgj)DvH`9kQu{Z)Bw0PFw2WH}ogf}podtH*OT0c2$OU>8~?({NN{%_#UNFi8oyRtsW5U6oJ<H}0$vX!KfnZK>yhu;|T*uhwQPQZkTQI?jSap6RkLw1x2QAvIKnx0q71nKY3B-isJ8AuD(rDF%OVNcLeQKhNq1RGCsXvjRyqCO2f!OcmiUyCBh`f2PGW;<;k1#h;U8+&=xpn6193y+3aa?PSu>Bb%Gf%`B>_%AWwA?LIMMQwo_aLDa<+_7uD1!fqyy5t;vWbR9i)l-dF!f9{WS?HT*aRmc|j{A_xyh$meU;JO>v56yT*z8DT48>C70nZi(RB{;s_+|d8nSZ_{XhOb>LWSlecL(t0WUhuku1z-+HI(oX9%$;<x=Jv;I0vqB6sQVzCiBREZl;4PW%4JsJj~@aaoUi9RVNtG_aF*1-4XtyfP+~d5fA*^;tv>qFml$&q*AI4G`m41JpgII3JfX5u%wk#jCiGg&#WiDevoXb$j^B-EeQfR%!Y(|h#5p4<HOgR|E?ylUW2xGGMs`~OWo#Ud9Cw{yzB>`5RYl1?D<UCy_N>OwUZPKWShOgssY5sblv^L74?h)Y@Gs{9S$gFx&ocfSvrja%Km^!Cm{6G>xbKVaqozRB`;A>SPs?vAy-#<O`iC#g_w^NY*A0bIU$ii(ou7V;bZq<wJ<0=65@Z#LqyBSDqYtw^9)d&7*frL(rbEkx)hJ`?tFN@S0PTe7GaI=$s}d$hE)Lif2did^M~(t<%9KD%OMt#y;i)DaE=r7QiV0cDVBn{qLXXT!;#EOHr(I+(7eXmGBZtdd6QjJYTFbI)KSX=Tzlo=y-Kft^6UWbY8JVlb7v2uxX#~;nMhDlTRLW_o1H!?^!_i*~L^y$|V_+p4H1|;1dWsTf7~EIPcS@BjLjw;({bMZN@H2eRb<wJt)RppXApjkydu7=p#E(}vgsW(Cpp!i-M&cy!T0UL6HAUSf0ky<at&q$}MJDzbxdi2TTfy8(m?+xUs(vTx=)x7ne|ua~!>NSwSiBPc0inuivJt+HLH{DkTblN9Rx+DJIV>Alfj}T@FPvJv8otIh4`a1^Coj-!!4OC~Hpi7g>-1^iqlg1zZc!v8-p7s3RK1;1m_ukF3ayfIwdR=c?d}u}SE_&E@5pxosG5MG4eueUii~bf88^U7<z-pb9B3nRv^ArLlqHar>u(dK%XC15@E!{wpe<OMP%TZQs9dBK#ZC!y2LB5Q8@Y@y=7cGuJXq!UFTe5(Wxxvmh|i05$b?o?V8f@h|F$VuEHKhZ=pV8?ZUh;Vc!A;L`vLn+i6KQ=f@51Lk^$%@QDvI%<sA*xs!!z^x}dMYWxuh+x&X+=3Nt3vf(!rLz`UY?nqOmszAb2G2~2_e{5N2XZo$nSNq|O0!|-VVqFM;2zsr03f@W;^(ivpbA|whAwf}UrBjC>)XL`s&xd0Ve!@IqP?V)}2HTdhw3<?$FJUQ#|gaS7yOu9}bIgFaC8QXWcL|EPQ*v2h5#5KY`62M5;)?B%c#{a3DDG%YaKr7+(+G?@?Qi*Cq2A{HEi8JXfnwsbbtDWtcN6ySDt5%%#v~$b6JY=6&Uqs=s>noV#!rqe)4;msD(?x>u3u$YQME$a|P`^Zhq#6<tRYKHC2>@H#y0h0C@!|t`Ljp_|tT_=XE?)bhqXQwp%2aM>lFSB*hIRUzpx6K!I0b2zlr@gxJdx4}k_)ed&aP?0m~Qw&=-T@8l1DY}P`8&LxuRo&(nIp3b5TyL7EwW|HI){^kvDZN5TTC3=G5!H{?F0+t@DPjFe#W4o$1`ct^+x3N$I4ka~QPz<TrstF2@Vm0&V`tWy%1Gvk0I)AQ(?a7p%XdR1$!@Y_5W^Nr4jm+vrrU0#rwnKU`p}P%<iX7%^acRw%7<##J4HQ~yhGp)~2S`5Q*XNlYpeJ5;aFS>j8Lv7WJ0iy1a_iWtmrkO0Yse}}S{pii%E2ohs*HB@vcY|(nZd8p0cPr$p8ao?((6AG?gIlJ-xJ{CXHQb%3i8z(qQFRL_&;6#!j*cf)_UlyWHkyR1S*?T=T@i#7`F#Xrt{W(ryF+(RZhV|*Alx-u=MobE|nTJI8snRZ2j^toUr@j9}>aF&phbsARI4#<RjnT7WBccGKTRc<fUvyGmfqR53{0w#dvR-L_7_}E`=bc^b`e05W^w!;9-pmvX@A(mMho06(;ay|X|C{soniftV@`O-%1(sLD)e$_lOV3XjPqT2dGe9Pd*r`t|Mlx-10%!tG?211$jj=tT)sU7{4E4hK`8k`>KlR5(w?2p=fa|*!m7MFtWXtSCt-KC-eOcK--$FbB>qM(sGVs?PbDrKxHB0T{M)jV=Q)tqlDBm5C`%JMh=J)~QK!<GX^#*wj7*m|SDw(lG52XAZ!TM!QIrqm;J=hI8QuuS@21#fwzL5n+=fCk1x;050nrUD0RqS>#f7$MI&?94f-X(JKe-IP{OMRu8HxOvF;~b^iF2c3>uhMN&h#O)gI?YE)Yxa$KU;I8X6bzvIQ8#v%C2o*SRPT+znOuruz1wGeIYb%*i7aHcJ;G_urXEzNkvS>QHXz8M1n(3oVUCf;?enp1WHl{}o$68(KQNtD&gN$43)mW6dpXzS|MaT)A&ihR^knOp3+Y=KRzFFp3guxz62L+e`p7l5!wFhW!!R=b*@G%yD|@@$)x`|Ky?!O3E^KoYQ1YJB??>^0rvk8COMhQyXHyGoOn)}TOPUtpVQyW>4lY=hONanyRsgpkymTI3pmzriE#7e04s6VAs<vAkDq08Xho49zX~dj4z{@7TZAf78y%rZM3ljabDb-EjUlTXu2IcYr%(8)=`ANK9AjF2&^1;(^hKVa$%hO-xw1;rul6k^<ph)M+lB}D(FQ5HdHmvqH=`a!Wj3$>#lvl9E7c%q!;1SlCTfEEnt3X9S0^Q#9Lx@y-@NWudLO5L@ek4X{wow5i$j=2~YhVyJX~rp&Pn!=}qXf5Zd+zY;p(<C5oz%-!T;Ybv%Ue1VEhFhMXB5!SS@y`OL`e%}QwOgP-h{)-h(eiLCg+3iZKdwmt25~f5b1p*E{9nCU=(Gve>IrjRzHTs$F=FSLBWo7R0lg(bmHXO=T5YZc3|M;v4h@nH@ni29=m`34Yve+q^1d>=(BTmCy<=4qr6V4pMFLvk%8Oi0KsyXv<|9fCW{Aw?cAsbKb4<}>oKqI9dA}#(yCyu^yH(Arc$Zvj%mkJhyFglgCBVU>;vvrLis=DhhfLJvu$Er6EcseEVH=+Jsk8p3M|j%?iLjk>=wYAy&9GJEg$Jn9yI)!zBn^7ozpEUZiWiQ$^V~ub5!(XvL0rA7Am4<;Mu(>ct&v0i1UHp?RrWr-s>?#`(_oOvje!kIW;wS7@-GmzkAg}PR~`Dgpwbh?WBL2L7lK@QTL`}pYAO=p>rlR4+15WCvQSt*FJwT8jPjw4YNi_>X*@jm3KCJ&0y2Y)#V^te?t*<x!_tTyj}umkT;G7BT#q{H@b+!vn|LkL)4A>4^6ESjB2PL4n$};TAJDFWx@iW2ak4dIiIFy@>EXBDSA(B`k*_3Q@Rpin16V&QIGn2LSDMfA(rwXN=qpFbMaG=Ld=Q}BW0$Rv%eMdR5xau3I^w5rLkl@JqG(<3*?p}X2-<VjLXxe%*J9}+V;CL216tig}kZJ(>-awqfu;3`}6X9j-wY#U#kN1C(b9YQ_zog+WZXv(*OL$QMLTQJCe$^?TccB&Y$?M&wD4C8wiv7_E;ev%zzR%llygtBqrLMv=Q#`>~SAcmkJ^)ZFM(Ibt$@G?F7zqVg*@bUcb`Dw&OuMV#7dM$1teg6sPEQI5|?bTMRJNNAP$TRpj`Tu)U!6!P60=!0oA*-MXl@)^djXl{&9yz{M|KZ7sBfUPGt3k)2+KBq_E`X*GMIdB0lA`6%~o3L~fEzn#qJPz>3KVk1frde&(%iRTIf5`icLB1>2;{q8ap495Qtgwv1TsslBqWSb=?F#4|6yk3r>aos6baxm?tO7y4H9SH&8VQ1z#EpqMgOND95C!s{Ez0McZ?6&Y3g4tPpSM8CvW>8FSWB33`?K>!Vq}f&O28uJ~a*MAY&)|qat72BdM|+7>ffRz9DKHqFW5h+=D08aWdVWmPR>{fGN3sZiYKo|hXQ+V8J6pk;<=-5;0t%=#rj3}?O%KpR=hrgrIw0L5Iv3h8x3Msa9<7-mW`kyk*=Pmg89F+J$c5Xz0O_Bu({$AmurJqJtS7!(@qZq`Ub)y52Zb!HU@g302m(b`6$V)4O=ErFSztvOQ;%k9n8<urFvoKPW3SaPG<98S!^SXiBpg6WcBJ89nt1siBBd-c+-Sh$1*J?^ai?E)rVFdF8w<k4cm-a`?zVQ66(0loE$fT*lw1?nQa$XN-Wk{_je2ObZKcmF`G~fVTn%bVXe>MKwAf}WbJZO2h66F3K+wi9MAgT1&)}KxlOC`)Us}gTyn~_))3{k|QB8<P4UtMGM2~=E8%(X&2O)PG0;NlbO5ip$GCKB9Nm;|NDPjmb(A&xpMDZ1*$~+s=s88{SlrH}X3ZcDHPzD0uIGhbW+XHiRVdh|$hSaWyK(KA$eSMilrFLJBlu-0eHi~_d51m7LEX<mw3MoSE9tyig(1<aLl%S8zvFA2w;-NVIqWWi*mGNSioRE4orZsikkvSZvzuK&pNVFeN5gcbLmUEb>@#=tE^@E8?N(?G`TY||JreN=bQ{wjTPW__nkgNtl_LZWK^LCXlX4uT+aRe6^t^dmFemYDGX$UC$vVH~Ds!y?=GF&RV2)+0Q`hkPKX}uW{?hi0Z*B>G$K$R88fPt|R4tbt->|6QzG%U}Di2;6hr%ydCV^F<YzeZ_wrppER+aYj08lELJ#APTmip=4N<2m=B=~BIC1@@PgF)k=RhzLy33*^CRd5)R-y;QxxcjL&AsY~@0+p8O1luU0AnowF=0y-zvTfH4^1{>ZoYL)SrO@9t+UbSVk;<L*&117Lc(~wH&uclz-9Et*9Gu~m;Tm0DBO;LM8yR0Vq2)oq5po^>&<KdWWaN;92&sfn>`6E|8?^}=;_-6CGeUaL06OaLY;q$24S)JQ001xKXsTIX9krSy8bpL2y0c`gd<uK8LC|gKI|BB;F4XWu!`AjK*>hZm`(Z>QaWMq&W1f<;_vuz%Lc0p9>M;a`ZWWz3iVpGVEr}ejw9fn>Et)G#~_V=2jUUHNK(wuD@>-m*5Ud${3OFu$`Xy#}KxssAs37Z;ur{oxO)^Qxa8U7#JTzxbu-in{X?%9{GGHn)*bfcOK#$oG;E6z&)1`Wkq@v<yw=NdB3^@JfoI%f+8`5tF;-0|30+2MAba>e2#!uysoCu+Gddl%*mVQ@M&JZ8ZE8%$FqvL}D2Dx4h(cYNk-0na5<^#S0$Q@%(^CD$c0v%RZpV|kNX2*dnLx=gRq@4`Gy!>Xxrawt)A=o1Q@<WJa;iIIp;4ied!Ob_J5`*yJr1(i8gU-m78O}7oEj}CYZZr>r*?1vyiJL;dLMS0~az%j(dCg{jOsGJNurY9Jc!;K+8k8>UG*CnzDFcgLBsXAL<mtBx#8%U-9bw=JMJ^DLgJT8Ll^cChl?P;@j^{_%9Zd|RR6h|!(8UZrI^QOh6_g}B%xl)a>yL#8j1}jSDu<9yKL16DrdhVpbBgdK`Pvs+GV8s(fV#Hn;5~5X^Wk7<M9x_5t>npsw&hr0?6`M_ut`bRNOD37#2+U=g#6VUZnJwi^q8cU$)&S(6!VgV^{=weI^ZE1h&iRXkTV-!UmibOs7m|;pQcpAGP;83=f^b=odk4Y2IjfFke83t)OI=dnAWzP4jjHE)up#F~+0U&}JLu6P1l#-WgSvAQ4DM0I1v?S<W%h!+)(d>sc3|)1j1@8k4-Hv2y)%jO{z=VT@51ngx$$Ce<tc@4gSjZt&!4@H;eOW}GK!Bbo1y=nwq*%9PY8&K#?(*m#8LGCNu395rrd_G`EvU6Cp1y~@O(j@q8PNI#VN}ED@RV?#Zs)Ae%H0tD(8RECY?{4X<a-e=z5DG@pMm3a(HDdF(>{NI`is%z2P4Ay6##R%&vGc%LzV3Y0B8#HDUTH{fq0%O(0IeHE$(mC|I|WiwjuMr^cHW%FL0Gk;pxUcU=frzcqY8^N{$SlKFlq6Lx$FJl`Gc{e_}1Qmu{S#qyt+SANA+Th;sH+%%2}o8INKBzT{g>zYJt$*)KB1022#Vx~qgIJfT`3NpQ~;Gl`d@3G1^L|_s=IZG%{1FXM{F!@i8!&!+FQyOmejii#{dg|@$bsW3a<hth3(v6{qRN$$m*j?h^B7kokehlg^bM8J#1~fO-D=GVOg|ZF)zXb-IDSRTdS?{`VS$rx7FLtb3JtUL6VAKQ<K0X6q-Ua|cj)<2^?Ge)~DFL!x9e+uGW>&{dw-M=2J+Na2ds5gIdyxO7qwG?e1l~XZa^%+lfA+7PHpEg7cwoU2E;@ng#pZ{Dz7Sos037zNq)|bT*l<%?zi5KHvyM9Xx@)9zU)m;~j+M)&+Gsk;#_g(RZHEU#6|n6I9TvC6_o8ZOpu5SCGYfwj;`NK+Kk^J6AJBm14vwU_M+Is$eSMf=2d@Gp|4lQR*pI-t-Y4M;@a!X`hO-+{_#|i9KM!~2SmRJdUJy=Knq`IZCBO?o7tUHA>eOykA(UDUVX(-g6NkcP;@W_H-!zJF#b8?l!9UwcFnv#ch-Ez;vFp!hs$FJe#NgP~0mPJ5cS4xY5)p(=>9x!535s1kP29t$U|0P&9a$!c$}gQ4@}$gIpnyI%<|kSj^#&>-rf!xIT?nEZW~o3Lt2)eVRE!Faw%ApS-Z(xcP2M<4gzjTN=_=6lsZFkGts`sTTjSWKO&$@n_<`u_LKxwdzxO*--`p|gT&=aM$DOfASTgD9dXQkaz-V!y9=W5~=H8gG3>z)bp2i4#PZ~Mj8n=i*5XxKnYiko-^H3-4Fx-|iE?<V|t(jm)@x(t7m1Ssr0K0fybhCB<7LO&i-#nC{&l~73K^8P_?sw<@PcuCD!(j~~2ycQea+x^a7M(H;AlbJEnpxXcXK*`8qvfh0>Uml}-MVeZm>Ld{+oXv12$f6>);S)A95i`k2>?*Xd#fFB<8quI!gIlwR~;f;U|x&_H19kM%}9-~)gojE@g`dSAd>b2;EI`pDsjScX$ueFsTDU4*srIKq~U|7gI(2Q_)P8nFxcyVK^u*JRiSeJZJoL?#pAupN($rbMiVAqocrpiSfoEF2vMOh;!v`n>W`j5c3kg8CZqHfOZo!#ZwWuC)GHe_D~_;x(}qR(e^%D57Sj?<cb<1PYs8~W_b$kvgb2*GMsppJZ7Py*>BDgEq?MB}kY!_#vPsR1>W{|1=I{WqwwJ=#coE}rum!hCqO8SIW|z;rw~g{R-i1^LrDZNycn(kB6@N+Cgd?}$_Q;9LS(MEw08P(>=pb`vpEb{rcuLx(eW!_fRJ#J9)dA7tm}!X%kK#|#&(*eu`}`HBrd-s%j;dfJ&kx9@-ju45p>}eaP=m>@H*)-RY><nw9TFc%-b!S&5o6m2eO@^JN6!mRb0tE?9tjjq(`f1Lb-8acf{e6I&`=}6S7$s6qSf00^{c_<J+FtWXtSPC5-jw05rjn6n0KWvts)YEuML27+el}aa*g;9Pw~V;<NQqfk<;wUY3yeuEt;6!0fe-c1eBW&9Fok38m@s?Q}L+6ml|!?rBLXmCyIGdaG<JtmbW!>`iog`Td9uCiRj%Ff02qyejzbt3#l_XqaadvmXRD~=S!cTrxV0EVaO}rE3pR#U!LjWrx0px$jMXFB^a(IHq29$^Ws>7PSxxpjX*RzwR0cY*oR7C{PG0Dqzi`sb32t&>Fs~~a1iMu56Yd;angzIv0;!Z{gPuN!OcI<Ziz?;(8%x7{zATv21?H6gvT=2gW6H|JC8~B&a?Z&&5x=0{kf+GNEi#W;U*UGIV_@&PM63z18>uU2BcjEEG9$_Vlf(gN;W>p-ka>TtKi<P)2|Pjdm(ck4%~9SFkZoiwg0QcO47Hrdr=X$lY$R5TyPUiVV5gr|DBN2=Wz>Ypbsr)n=M#Lo<4tg5R>RW>NceUP|v1$;HxQ^G2v8ORGP4sw$1rv)*}dj4e&*Aol%CJoTIi}97CQA!3UsYA{LYWUj_7ZDAx-S6|sODv=Z+E2Sq#i-ae*MyZ#srY?FaY&ztVhwPe@IB^l}tOT`k*_v`u`YB)X$yC~U%#q7e!^Vh9mORBt1$1TNs)1{_iBu*tjHGYNdj#rBTuJo2O&vys?05}2NAg6Ur_{Ya*?T}+t3%^3Vj-Eg&satjaX;9=jV0=yDTLw6E2d)W>JjNnHR=AxnnUUNK2k12n+E>EdlaB2^>B9v$t}&`$tTy$wN@ql(T*x`^TSJ!K2)Bg%C-I3AvrQQ^iqTdo<j$J7s^xTRry3Rb3i3>~{Ej?b1^hTf&11so^e8!Ra_`N?5-5J|Z>fG`lIBsLB<YDAsmkk^fWn>4*+YRH$IbC1?OT1tw#154=N^V?1EqG-nesAmHYTX&Q`zjlkX(kmX)OCoo+rtTTd9GFP)sm43LPKs(;asMDUr&b?;{VaHhRVBPyq64<u@|*sz%4I8H)zP^05m<kiYxr$dYcAn)TQr)&fw8lV>~gmiVx(uAFw|;W8)nB$;N;8sYL+mV&u{igT4}fvHj{A%TW<K&Hw)O-q2q@47w=RptPc$?sGgDKWZ{vbE!vI5T{SivMajrwGD(=gR?b^ogHZbcr@7N-7RV=pO1vug4AFo38!~a;ey;Ru`B1kum!}|5p2-`n2de0Q@GaTIAwx6cb$jMQn+UT}?vN`Tmv>4tb0_#_O-1Y95YRn8AM^(gC2$q%VZ6q&-XJB|}ruk<8Oqy@$-NBnRf*AhqJdvll>*&jg?84_z3|Ut~Pl-1VU@XuisH<?0cTm59j*zRuXvJA|A14$4o$O+Kts6low$iUe&ynt2tnm6%#)Z07Jd)em_*oaGoI?=)ub9HlTuKMdPzZIZRCAC@#LO;sRm^RE|!@{8&p(M`P~FV9|F3b&}IkJzDah4K{9ZM(sr`~q}=fza{oi*}x!v-jgxoV<<US>r52U7Z0-GsUgBQcV>MFobpC{A)a&6>%7oBq8jKP?P(%tV$NEr?^as+rEFz>d9+f<5*Dgk7d}^#0+0|!ltFjI5!TjO|lUSlC~D6d;v;QKs_R-{NH5o=Yu#=>on3z5>jUvyKFj6q{*54Wc-5Pg+sI1G!HnO*x&;Eq}bPY@aJZMmr*eCclnt7!_xEZDt{VB4{|?qt&N#J(5fYomxUpX>oTb&8|>(lPvG{d%Km?LRl9L=0TD&W7GZt_u*->V#30V&KkDeU3uI8uL`;_a7PK@aKmpDilMnvN>w4g3P1z8``(W<;9-8*$yt<c7ten2d@#8V+gT^inY74)Fn%ZJM=p<i~e)*zUBYpb@MT_cGdwPoU<2C92oegD(Z2}d^u8BL8H^akn1~hm{X6mCf@Q27%)-xl=c45+UsKNBbUYjHIB5Q4%rj3-h6rD}ACY4T==RJ(@tZQ)_CoIkqZllZj=2`#rhQvMhx_Y96c9OUu=upwbe}G(fY9bH6Gz*2q(2rJrA>(K|oYsW_)?F0SJ(A=Ah29Pz(y|ZK-uuj3i-E4p*POT2y*^S-gA2u>3XG$NDPKJqxUJ-0?HOTZ>@5!0!=;zps$UEwFDg&-<h71zWJye^IWbZimoi?CHd3KUb~{WrreG#RL)`X?jH?^ZqiW*$5}C4olcyWv?UC~R+us+YGA5`Cl0yJhU90>V-!0MhAOGWU8o{1G)ZMSOphHf`M^8E}t~(l{5y_N*<W}Co-NlO&e$1!xMkAmTyGws<o!8F?Ap~6FKD_Vl`G9xAb}4qp_=nU|9KP@n<6y+hjDjxpNt%uJdX*T^%0h#|Zm1Kn1_vWpE&|?H_?s7h4+tf?M&gX#Lv9!!5Pvw27m2<Iu(y0p@LG~K<YggWm{yxU3=dNABEW;e8#u380TBo1H|lh}2mIL)y&{4>7aoBG1cc}cA=>EaNh+>1M(YJyU%mJxPmnBvT`|=JztA{`-s@1Ilh{$`QT4sURH@dUE*fj11;{A`iJ>+r2gR@8E+Rs0k8&yYyD#y<O)9IAE)j-+BUHU<^u}73tC2S+uY?{PRl#ydt8df=I;IX*zffCO8wWHW>^$K``qj`PP(`<PNhl6jGb*4nvPlUD_^FfGCUaBEYhh%l6!hr<>ghb70JiY_i158lq-;x*NIZj$?Qw{TK23;(G@1*$C+~b`*jMPVL3iO#(_(Fnx#6m(;krgf8^Xm=6R)2DJES>NguHc{QS))tjmfb_Ap6Iq?jW|S23Ywo$gXG!z9f;GlJk~F%ZX?nfI7vSwvXI`CnteHbywCaq8dDoZN;KNsDiUv?x(+WxtHZ5T|_VpTl1{wg|+BNB3kFt;~Gz7=@g?Kw6?mdg{8HU{iT*b`mMM6$&e5pRFM>bL~6K-V&eB2^vM;w?)+1Umqlz3(q1S3iWiSeYB+2<nV07jdXIJ6nW+T$hgdxZJrf}a18=yPm*SG5b4Vo>XD-RcDLTEz#tPlxTm%@9u^_3ylAGu(`x|e-SYDp%`q+c_2C2&y0+M6eN9qQPpu=r7&oQ*JnCx|uFa}Wx1J&(*4PEnAc|2q0qGO*R!8?cOYHx61@`0I)>$bMcDtdrIyRL-sMF8x4oK@~mGoS&TM5Fc22MXIrJsYd#0vqM=e>N!<CyG~xvmSpGM<7^9FP<7;^0RZM5{UaKh!^td3H<bbP~J)MK``dW+U5!Hrr1q&o*!~h;bkL|^Kg`FD^H%wNrna#&1>uCZL7=-5jk9oxc9$cF8jdoi&-QT28k|uN={mYS9aH7WZQPhi$d++0*2lV@-o`C0TJEa@o2cMyy2hL_y!(fhsgiBZ40a$y5rsxH1&RmlG+N2l?di?5Z*E(Kl9f)_Rc$Bixq<H7_oV?DI2173PW$S`Iq&QIqyz_?A5o4zA63nIq7@OVzUo5YnC{Ufhi%d;Nt~hgWC%uq0O8b2S}fTitB70+tnlywVQ>fBoy}i1)3PG@sJwD_85^*uTy~W-1>_GXsdM+BAF8<sCluMImM@;_=%<x0W+!Y9-N}WY?>rWzBKV*<o|?=Q8O9UdO0>Ox^^Ab@MSzlw`qdRBx!RRi1k8s(zu}!;!~c}`hcR4Fi>2iJfPiQM%pr+ZCnDw$to|=y+^ZkJfRtd-dYZ@{f!8^vPnEln=IAFZ%t4LQ7-4b)>Xg%V(i<`QkoNTh8j!3qOb4vfCR$+3xf5c?g8?Y49-t1^|vG$f0m816_98ns7cwpAhMGY>B_m#DIB&=(yyy=IO4qIp;tuOZf7O0{g|#H><HRht(V-XhJPU;wUMzA@2?_I0Y!v~TN48U0E@U_WuuIVFm$KfC!fXDg5)LlUXE?)lq}<B!+^9zf8`0nA>H30*;Q>Uv<-04x1Rmc8bBt*b31k97Ha?R+q6LkC6H2FA)Tv&aL@BJ&`9zIo;C3Wnwa+EV@~v021;Ff9RULR=vH{WSyV26h25r<c>f*+xlM}vuU?=8boS2(=$c>J5xFblfRcVYb(IoKvGcpReFqJS1NFtqMV6|hx<N4VWcqml!xH}eaz&v^=-4#6`2MHeCmZlU9AAN9RgZD2`9gGXIYMyFyq*$ApaklInx5(9#AxX_wJ_01{^T9_D+D}%;i=!F;s%Ee4o<4cWv64zaej7x{)i6hn+iK*%AhmP))?!cphoJD$<|c%{Kd*{_kvN$)Nyl<#3z3$Ln1EB5`guTA{8)#*p~vBfXtcJ27FuT*v>OT26Up`z(i_I!S%k9D<5vQ?R+YX*gZyV=LQs~#45_k>EVn$GFt7DGC<*F%Hcif2vwShmF|!<__4<Z>%_c;bM9Ic^90+KHFPavg@RU$t|31H_7><uUW^W9u^O~|E^be~%uVP{%~s2_<v1u4>l2(+gZzIOeV$KK>)NZ2ZPW%pZBd3<X0833vvH`>ix5%q&W{v?*YIK2;-&*D6|vllK&5FPDm!}7ho<)V(S*p2X6@|J;Kf}=rvMPUUmWD-WnLa#6T61~g)Xo{&yt9rZ9iSld~A{T8wtbgO3Eu%$0j!a2?F5U2c^)kdIT+}@f0aVK4hViuQba^3|RUD1*h<<<{`!OKit|n1@BgvqZ*K2?Tl@3NHFkDh<_~7KXm-Sg)Oz3dYxHAQ~7EpEf)(p23a!?n5tZCo_Rf*MGn|kzpUoSqvdN?yu_K|?zXuJ>-8>A!mNBgZQx?}_<|DyOat!9Yj~uls-x&v7Z8o|%J@=+E~6}RqN!QaCp5x~O%0rA{xCQ%&$7t-vII!F7eosv$A&xjITaSS5ec=Bu$(`z*w~Az=~K_&+!a+v3eqD0t6WgSEu*Cs9`8v5#ydyD<zrMRFkp~mp7V50){0*z*~-c+Rq8Qw0WI+<L9!GgjemaA3H#VgNjWsx7zRriO-!B7LHraLl|dQbcUGxZVW7w2DF^Ms^$KNj9#k6d?xVVdV37^`>?2V=#8@nB+keGtp&dl<toLYkr^aTdtnwxE+@PWI*EQn|wywQGErq7eyPB{zr%~Tu*@gfg_6*4>SCUCkB^1)1Ddl7m7q<vKLDNg*fS`>qTtptdA#2=fu7oT>#>m+}&M%B;i<MiIHTg83uFC?%^?HmEoF(xQbipu0f*AVV^j(@2wI8G#JUa25hn;n=sJ(-}ytJdEbb8e7O|viG$b08XsSh(uKXv70qvpEvXoIuO)xFB3%>3%Mg`(Asu>Jbkz!&I<(FYm56&jcs=+!);XCqMDH)CFj+P!C{J&CPGG-#Vk`c66HeiM6eZ9Kx&Vgx`heD%<BTlWQNf;W3lzd(OFxjI(K%k}U0-)C3J#~+%Dk$0>5@EuNZ0?Gx4EKU(~cvN`!2WzY<_E${IGwrA2D=Y$~%c-ibUPN~K|Ib!YEOip2LufK6@L%?RwI9hNo+7?MswOU^r7X#?9|}T6Q#on|9ok|Wz;6B_fmY_}TIi?2kB%ZX%Ut8blT@K0&;KoPl6v4x)@>mx35&*iZHN;ua;dmuR`0sv??c(NpBqV_T?u_uUNT@vpSK|gGTk?oPlwu{$d}Le+~X6uMgk~pQoHdeAnX1zbyuXqS~A;T6BCpCk1O9V{J&Cf@i^uap*su6b@F^zErOC$fRA-+)?zZ~cq27&8h$EC&Bx~=AnLS3R~le3W_dk~DYPO8zKh*n+dJj8uA_iOJtJu@?^}Y}@|eDo-en5bIA+{9CeqzfJQQVR_K>8;&fT*h;G;mudg5Ib=2?zjLqfhypLwxb?urR0)-lI3R>2j%m}Vjkls7C&0{C%bg9|kteLzk-Gbi;7XG8`6d7aRLu-x8$H3zvD^HW-Jj4{{Rs#2a7$Q0)h!dyF#D&>8+>RFmGrc}wNm*}YmC>BUSNXYpj`v|s&!A{=Vbo1*?<>@@q?O<~oH{}~|2}jYd5hl4`pqq;@8M+QdKAD@-%1Fj-U0}27_0Rh6K0D-%Vbu5_g)E6Du*Q=zCp#qHZo_AvRFgj}lz1<^QE05>3lbFH4&FZAtG_ma0y$%EXy+#6MJk<z<a5$!n~FvM?B-)&Q^S<pNf&_ls}C&bTwe8w7CNWW!gyssHvPLY5~De6rvJ0<IP-An8OIY;Wk)D0GLcG@*M*_dI`l3dhy5Eizj8<X5ik3L=M*|)eN%GF`v*(g8mO3dlM(CuulSC~Y-9&8&i2eFp`8%xRWajxn)D+7qclV^YEUx-_%tf2etjR3b1^-*OiPfZQ|{|3{moTKP@n(;#Gn2N!kp^C*vc}V3;eapx-(&Uw&Z-{iE~w;cL>3ESlPbdi{;-WY@ey`3F0PqW?z^y9(Z<;y;t-?s3Hsy2PUpc?LOAawQDY!5HMZs%2UAWrS$x0w6F^y64qH!lOD(8NeNRYi;!gohmoVzlOu2Rq&^h?FcZy93c`Yt%8gll=(5562VOk3&s(!I;K3HGwWy_>Ry*w$t9bSv1VmB;`AZQntIDi|TOibv)lbJ}DUMgW*{V0+2WpFlLBEJVsBb5K^C1X_KkVv+Ns<iBNT;j*T|C&rR&k+_E4CVZjSJ-Uj5wp2n+hj6HRGH52q_z*?MHpAgxkaQv%+cDvka1sCMD4|*0H5=9~c=gY4*j3SWU_+I=?c5Y?$N(J1NA0Ms&bJ0oR_P8_{syNe2^CS^gIJn|*(F<Y22F5GEv*@Z5d@;i6ylAU&jJHsA^$%dgQWnn3?6x)j1udPb?9a)(N$M3!6V5>cR?Xik$NH4;!wyLHiGd4=`JI5I0w$^J>@`kkj41$eU8^AA;Wyh@=x$PX_^_8||}SwL!uONO}^ZJ5db0GeA1=;j6~rr^eY#u@*RJ;u;yQWv(Q{VKnor?D8L0?UERO6q|>d0zV<ZDr_P&)5=^i}7rZAbVhVGsZTJG>qisvUW-u$mq}uf+fO;(mL9c<IfEi^I7wuX_hpvOt3a`_DgB@YQet{9~fs?o4)Tv0*2jk+S1Q50@ul5!oWVWa|^1*aRR|YzpJSofn+A`&fBHukN3cRmEzz9gad5M!ie%s_kNOeTMX1aTL+~-S+d(`H+X-xxvH-7Q_%)GFU#xD0%R0f#9uBSX%gwkGfD{5Q^#Hidf3rXzL1xrxe_1g%0S(_QBL|hcmH)Nq#@<ayRj1;2Dg4@G4v0Yc8GA~0~TGn+8NGrru8Cn3u^{bLs*y<?%jZRANd;Lw^ONeu-h0*0K<6u(B03QG{N)4nhBuKpbtmBeMNkVMgo<?yJj}@SU>JVLgP<L`ju9Rg***T=Zi$E0Y|g$F`j!R8nsd-njp421Z`@GGUpv*&~G0jw38>jRu7>?b7@YMaylm<@1I4)34JqfbM%KJIu8B)z2Fh$U2{dXUZQmw6;EddDc54w5HS%ojA}ObGU?Rvy(9k``YpbL#G@XwJCA79qoT|U5jgCeAm(BQ#j1*#L~s+v$r``1apNp~#&H?Fnr$m)W)W!#i=DTYIpHm8BfV<}lgZDMrnzl2`)m)uZ*iI#)rfaVCpdxf#xOY%;W4ATsdo*yfEc135nN%g{q-ijfn>=~w7HRNTO$h<eJt-Y`-{U^FW<E*(wt<B8B*?&ec)jXRG8NJ6_Yf^g`&{EFbj1?_fUX3zY2I1ZazpQN3-{cX`=$eK$6evrV{0A&sD~m!eShuprq=duWEwXw9yR832UQ*aG-uEddyDAff$*uk+ie<ye^zM5LHern5vJ#|Dw-StqImGgXObN*Nj5&tdiW_VWkw3gIpn*{}xw`3`)_{$Mp<L%HMRKUVN5jO;)-Yeih-s@8Gp-1KIUQDvm2Sl|PKYKHYrfmHYp4MR_K{fJ9#iQ3wH^J?W?2j7z>oCKzI$JRG5i60VecxqUI3_&PJeTM<O>?;N)l5Fy2|SR;-0)&F>~7Qws6V|&d-FUN)-3phSg?NDL2vs@2lG5N$SpzVIN#TD;MuvoajmJS^2=D%eEIc3ush$S;jw;$QoiVW$STf|nOV~aQNt!{+1fH6Hl5zRhje5}d-j{JH)(F`R_cX0zPe_|iWLkqqp(4Foey`P)P7BU@yTE}23uWPfC9dM;tiZ7p$$_XN!@Il%D0CO`TkoKw-i-4AjkHm5D$lA6%4pF_NqLWr)b?pobMW;_TZE6k#>9y*$2qq93^B+(0HSC0TJ&zbg0`KvHiwVOOAR4He0h}gA0eD`HmTGFj$8u(LKw=|<KKNL4ik=QYyY3w9A4+$d?Lr_bQ8%qsHBZ)^+vME71fhLS?zC3)#fLA-72B-Ny=LIosX)08TAy=NfU-VDvs0G3uInR%J4m{lLbPC?Y9zvN1a2AibfK%p?kJ@kqvyu`z=v3MLJN42z@P_e@j5xo5sE>v*=5P3s6lW};QGPqRp*d@tOQYf!6}aG323*s0~6*V7FSt5$-SIowN;<MMra}G&gevy6C+Y}Iyi}Fe#mEq;$l821CE__y282Km8_^+2TG8(<mm5qTk4E9KYO*qN9suuhITE=2T#jZ=*p`X>x=Z17J;nd3AYZKUjH8x)<)`r>!LQcjKwOfY{|NV>#@{skBOWcpaLB@Gc{y#S;Acu+j?>b8OWvqM{*8@?$hpRHj7Vu^ibhwbAnJmH@!4~<D}0nDJB}_Ld)L^<J-kw8XoO#d}Z*)4Vr#Ov>Gwys1BPce3b#9wwBRKH%Ga$FP!$vB@~<lsGz?-uH$q(o!g(cQlz;bhk10KE<LSBda}nme|$N-fYn0oy}z7rOfckF{#PKPmjz-uX}*;VB5F~8pSw#T8vbNh_&m{_5oczFf=pjyuf^t?S6AB*Yl+UcncMI`180zoX&c`CA)*s~J0-R%D>lUEI@FX_N-&DRiqkC6hAqJW<85^>U3wu;oj$w|@`dNp<NozBh^q(Q?XxrveJHc?f}I%i>K2?B$35&Gn8fw9*j8u6;OLa#^z@n)d<1a96A6i`ufSV&#-BajG@h?n1ndd8zz>#GC@$(5qGciKns<JEiCEdyh_fN^U}5!t9DFu@<{`R}MtacTu&ciQYqGX)R*Y_M8r37ZvSb$*;7yRuK2#!$hugj9VVL5@)TrkBr;$)Ay$o7r@N>0`ypXb%lI^Ai#7Qn~Ry})GjS%sdH2bqCFRG@5@V%*}fn~fJ9Z64O83}M{R|0zo*bM8>Ukm5jVA|+cDvQOWKHO&-^maC5GDAlbX~N?>wl$UY=HiCvv{*1@p5AL}Oae{4^oW<xq&5J0vWZPv$=-t|hhP0Q3g60v2*;HCV@PjZUZIXoJd=cVD(bQkCgDV~*?&m})p8FnU>B-w*<;h38Y37k#zaNNM?0iP$?4tTcM#fqBeUC-*w_pdqbD8}X(8q+k_`VQwQ-f1$YxA%<SMXQpjwI~Qi1Y8D51HZi$dmAd9-y$RCT+(C=OLF<0&A|!(;{+MYBs`BxeGrf(?N1+>{>HEx-xr;I{X+ws9qF8HSWmC>cax2--pjOdPG}xN99{GT8gG^RHs1rlrCg`+!Ygsq+r5Q}j&Q|K|ZGqVq?6X5sB2bz#br5DgkPd;_<C|9NSJ@orf?45c!!;TL@ABydXZhZQrq!NZ3?WKV!5>EG~KV0&=pDluv;e_*p<wLn;>m&Uc`Uq%Ga3D{+VH%Lc<3f4QiH~e^8Hf6;fYb=|11%XTR+ZaiH79Q2YzZ<`7aibmu<;lNQMI$0NI!Ep{L9H*%Bdgn*QXG(mi8FNO0VML=n4Fd!9T6^y_C}Q>BjQfA2>TE!bWDV^Z*dJ96s<|Y*%{2J1tc#3B`q_@z`)D08ql=9nylj=mp7!7;Fw?ujqjTVRBiy*W+0SfL_@G87RCqJ%A!hQK9e!mSe6h1o`)7okE#|s@drRd$sffxMo9S^QDvuRc7u0^L`X>-w_Q0Tx`}0_>GR{deGUIIbARWC3>5o-wx{aPX1divAZ72kL)1f08Qo*{#y)1@j+mer#968z)>gQfS$kNUsfM&8V<Zdg@J}N_C{CKV7&0d_CK7EbIb3YrkE$F%C?rQYh}QDPTwbz|v!?c@!cax5TddBsN{KtJUZ{~`Vy#=h1FGn<it4XQ`g^60aWDL0F9Gqyk5CfDEDQ&=)9k^kxVW#}c=*7fxRs^i+LAsZ^&BU^XSM6)t_qRo4*P3Fgy^H{GQLLBx@S*1ZY{7Quxlx0$w}JC<^}3I$0WyK%(NMxd>_pF*Z!L2Ut1&%bv)r8DIJw_u3=-vQ1dljg+^f)6Zwn+016$L_X%BLm}CHiP3!$StLSgkjVE}BK~vcyBgaZ@T@~c`d@kVau>5}2na<d;xheAGD0h|}Cdfco_N>aAqZVX3Dfe3*I%gFOl>^<Cfrn!0`$TsLKt{C@XUSDtP9xaePoQJw-qwmU@*JAn#rSULD+X21C-=;mg5ox^Cr>6*El#R}!`xmHiR<8W3Glu)xNS4+_-Q83+fHHkQ50@g@_(s2XiA&TWGyb7bb^@%Q?Q**-nn%Q`%NV?o;P>>dz_Uvw^ioXA$;@&H9g0Vs}~l~zHoddB&H=5X<9Q<fIuW;#^?H_$*zJjWw~H_K+eoYmgB#{g8w;f%Za1z1#RPdKuR-hQ585k8<Zl@pJQ9dvVm*!I`t*hst{}6p*jcD8-uG$!V9wZ0nAVQ-(kq@0HGim2$<_dC!qUv>fNOsXt@FKJU{Sk%1rRe0<GVQzMM3);&=f;ef_;o6cfBX!CeuG1S(<Iw$Y;f>TSjp$LJMXbGi|1&Hn2h7V94BkmG>eyPkQYQh!2mng^4d2Clm`Zc9xg5MQ$uo=l#?!$BUM8&^zkDWi~fa%L}g|39>Vy8=SIj{x|j7T^M9b%d~?<p4v)@m8Dsx;qlydD?`Kww|>DBdyyj%tFP+u@hpk@yfvKDvQ3mPkun@Ua4yfyfOo^VD9$$6^PIAv25yU=dGwg)g`{oF13^9%mzmi`@%R|!gAf;ggd18)zs**nV%iW7xj0Pn7-h2o@fm}pkWG|z(7ik{LVO8v7ngG4N9RD=yY2+x`k>&p#)w&<New?1hrGJ1m)4|R-F-~c=mp0msBb>bwgEk$cfr7pzu(w3bI=GM)-Hg??c@NGsEMc>caDa=JrCik-_N1Z!k7kzf$!CsI;Sorx<@^I}Tjwtw(o0$G)yit&w=^pZzalX{9V-mTJ<yIeTL_64K(PT-r99<E3@gtGP<LbABSuAhJ&U2@pas8y;c0rWxo=is%UIo0AbsBmHkdV4KNGpkfANUx`ceZWjl&JL<`?4kH05`{k+5=?D6|<A;Q(g9=OrjD1Rznqxv~DP+gZ0r47aiy>}i)8mwGi4O)6$vYu8iQbe$eW(|eV8i%OfVz^R=tFKv>f}l^&U);2c&xiGUcFMm5E?1@cxH)v<%f@Y$2Y^ascxvPkcky4Daso+_Kti(a8~;sjDu)mqFII1EwR#iZw6+?Ohx`0=~1i<pEyt_AZ{A~89{>EH8`#zK(?{BgK#HM!Z;z=cEJ?gVt(rHx=kDL{Ge(#xMmI2^_VaN>x1h9?`JmQ2Eh5^YAoUL782rhhZz?~SXgiCt5C#1nHaWC&?%e~Z4oU;B2=}}MCn<BDPC@jvi7=Dgwg@Lq0ysZ=sMt8N08^?NDEOTgkI*=;b<VC1HAxauQsV!%mzmWN?yUpNAUh6xku>RSe>R@EqfP&MylpUoGZE>9^XAe87lsu(e*>ls+$y7{<w|Mu9CZ%8~nEDy@IcfTyMmQaLk3;hqrC+h$6QQ@XqxMW7zIXrre}A<V?9H{3Mif5M+dx`vT-BbDROFX)YHTRAZHkQ;Tl;L&y!$>zRy-#A4OESH=b^3Oz!IgGFl?$ddmLklWi0et50gj0*{*_g;eMQ92m&$^LG$;+0R%C?qIA^itu<;A~7sHRGdi0q<7`br3!~?qy@91TSzD%r_TBbC|ipZzx+1QkwY`=&3@w$ZUvxYZq~r?j@Ujt|mWo@Aw~p^v3L4xkB##&D(dBVE||X=1ng(G)8)%2PAPMV%#OMk#mS&cil-;slK{>V#s3S$X?;So(b0!cjeZ|F4zDG8;zU1{ak?f|N4#`?=U>P3**!eDilni$mU4GtXgrQbraEeCm&!z_heb-)`AaQ@$6ygo)CR+vB2$-;oWS6yim}r^9?}P5V=D><ALb$_)djsB|iFq+Vjm7Yef3nV^kzhRPa125$GSeh^BL5>w<BbF*SL1zsLHp@I9&-1)$lha`(XmEF&s!=mV9jRo1j>!e|@(5`VD92_`I;W}C&d3llG5t{mcpVi%7fZ91^x9KoxD8$IS7s-22h5uQuD8l2KJ!wVx1D6w%}TUxfy#^A5E!nqnfp<%Iq{W4((=Q3_o7&m#Bs8?RYV>Uk8<z4RGn6i&`&>~9>GExGGY#f!k)p2xam=O9{UH>LxTy$Oq>jg!3aq2UVP^%KB3}QWXZLYF@)>p!BRZn@15lX?@@f>0!QecqQ)`3-V(QkDRaHl@lviJkY?aBU$EiH+>YRG%JGJVDl;1Nsl<V9a}LJ4!_yB0?ZOw!8km81M!vPg~0gyvJluaBmsvK($AL;FD_WXzA;zsn38M$Y&2#x;l!zx*!{#om)!U|vPzh}w^qHS`xSvgb`-nPtq=!U88vdbD_Ya6Q=os7LnoBff^UcQSt0ImgoDiw_A84DV2bTNae)eB4!BI$i;2w8M;(4CwP|PK2OE%jxvKNY)<c-GZ?q*5%K!a<SeC^i}Fla(!%h5F4ajt=o#rt&0`RU<Uewz>Jp{AEMoxe-8t7H7h+{rkNY3;VW?yN_yE5Ybi?=Hk8}!z<kOhZdumF)VzKtz?1`bE+J?N&&OM`whCIJ+?+2`K0w|sj2?09<!r4jdcV!A%6bUZ%ozi-cKr2;slVY$ab;N_e&0?1HL;0S%#ey8lU8R}PbkEjNHm=K-1QyP5JU&rp>4upkeRX5ux_lD)vETAlF%{h*50(7TO6g95fN>=i!U$N@M3e1`$HoYwy-pO@I?VJ9Iw$~7)XXC$TdV&{1;~0z$0B<&~mtrzNOAPe%3j<rLM?$KtlSRUpCO6U*S)g57aQXXwv2JYD$#^?6(unS*mPaZ70fU$}9Y{v}A6`*NhX2G{{i5*){57asF(Q#@fV5eqC9rb}U<a3r0QoA`viu#*s87HKO@#*}BL~K5JF40+o%4Od#fJxnVxG_+6S=b;y%r{8BN@snu&612=?$tN!z*bbC{dl){OMSzG<TO1DD*lA-n;aL(8pBpbQe+A80fs;~R3IyjeX-W4YZ#QEFjNvXqw#=HdaVKej=ea4tmg4<Ks=YPiVqa-K3;iPNe{NZjt!35CCzoKhICBbj5Td*v6OI48MS$8JNX=7=5)j5rsHQeM^KEy^9%z<o(z1rKYupxR;P-kC55OvBW==fHR8;>O=s#R^Zwq@x0&(JHzo7(2zD~@EzE53KCfvd(ust*DKlQiSD{biK2<*=vmUTS+B7p5+jHZ${6bX!A2|6ygB0VaS3LMwQ4%|Gpb%QI_fE1=i1|LtgWy!<-1c;uX+skrufnV3E!$nPDaHDqu%=crhn0cml!t}<0w?#hU4JiD>IR${jFY<xUa@;C4)QBh}=j2GVbD(WGlq$$$(|M8yk%`J?zG~_1$WM7bx_DgQv%=(2Gu(o0h-aZ%^rM{ZJkYW!W58})dsL3O;#T%i$ToH=NM!D9efgE)@{4ov}9+7af)<uhC2Cc^E#2Sc*v0sGmXw1qNp!#W~q#3_t-uajwVHW()6G-dY9SRv}J}z~RP+uxa7#&9)myhdr<$Mog$b08bc3#S?H@_44#4$5rI+~UP@wB6oQD{W|QSL;+`>D<(P4Y^Qh=y3DD51)$iY|L5$;exflG;lon@O00aUQe8p`2sb(PK<HQafMK3yz$BZQTe6{#FanN9=<Ue5q%|N2HM!xfO``si@oEXm)b0m8BJ#Kdk&2sv!WOsIy`<=PfrpyBREn(->;A&Gc7{GMkBK0eEk?dH~^iy>Z_F@+*=YvDlpeo6QOA#T>pfr~Y3E<|>+5_agexx5DhRO8{VD1o8zcj9}e+Zg&6oO<>f?q3r;me3cV}Vo2Xes7#(6-Kj+O)F^(R-uB32+pk>+7nA<it<uptyvrt-`f;V*x8Q^bzaDWv{Os|4p{LAL1&Qnk5h_CZg*ph*dvFEzMYIY0NPeqY*|uC9;Vh3+6*<i$LLMsSS@h3}a2iVDMn)7X^nnE3SnYoe{wD?m6Fc<UINZbx_zdqt45*s;Tnv35l()w|If}B2h7`1Sb#c$Yk~fE8$p6)y>#4bnLqZNBfsEVPN+Z(Xst!?rg5N65XQKP<ej#!^Btj;qXCt5!Mk#rWFgPo0AundP%E2&WDHOg&-XS8hwb&Xw7~KAsjA-oA-Im4)Z9cY?JFM&R=yeCoNERd~`f!2oss9xC67(4$7j^-2=B2wkTQu(8(t@?gST4<Pc|YZ<dKui~(b@c7@C;hT3XB`pR=rDV`BpNVn(dWVgsS#^rG^pKN+cJT5Luv6B~yx!H{snwet(y`K+)%WNQ(;~oN{bU-=T;VVQ3W~dqoR;Z;fnbvHr}($<|VPl^2+0%K3uA`N8#iQ@6B4uNGo|Tkr()0nWqK5;-KN!e5vEk6K~Q7|2#)#^aefprW9R9pl0UA9G3rqcs6Iv(T0+r0~1?)p4XkKW4$AoITikw;&^sU7iQQvwTgsbn>5`3>gv{-Uzf?#IP+F)n<!!;F-a&)D#M1Uz1+&$rIb)BOm6_Bef>tCURFq^aVMcH9ehy^kvw|#j?Vnr*g*cQZg_K>=>@#9oeSst#y!bmWThJ8l#ep6jm$IWYn~GoEA<SuP}II3;fXL{!p_POXkvE(qZ#bGt5f@IExGm@+VfGVd;#p_4Vp;^7wFLRF>!9EJ|C5K0t;T9LIVBj<UEz&8tF4qdM3PR)#P6{O$z)4AN0Bm-Mo0&AXt;D)qlwDE3+09;n6eYQCdsgE>I~mzzT-Ou`VkADva7qy%$O?p^8{#9T8;l@DSq49edkj)lP1bWfj>!1qEl<ztx5!DS(YI)7^?FNEAqAam1xo~i&4KiFFufb@=IuC)e%eumu=qaOV13@uw;JYA2jh2gPEcw%pFc4t+PXg755gxkAEaX%HleD9o2oT+75uLzP&;m))nawJ<$2UHsn+m#|ri}!nOIy)kQ6YZFb>kf|z>3uNny<wTSkZI0<n9OR7IOdp=AW%?^tZ)%kLbR;7sw^1<((AlUThgs@Ibnuw#|@!=KPEe5-PDRRFYAX0w##H&F7OB$C^a*`vfcMN<$R36Ua2nXQ~!Ktc-}7<r$U7o{^ix=J~&pwE4nHGZ%S&;&`oYYzjxP2f6?(}pGT3+QlgPwj{gmsqbl2MJ})Ob6tmVpab~&dtZjW8wYY#Vv}Kip%Ct_l7)7e^54Nf^U%2AaFou&8P5z~jQor^`%M(Sj=AR;fmJE^BUb(#LM(Z9=J<?d9jW`Hn9fC^SWNM%F+L%b)kg!`*5e*F>V`~b9Q0}7>bj$#2jt1Q;F&&ZxCKk~t;^ceatZN~8;_#^<O{8jx{(=V%KzzXrj?VryZ%xq(5&itVUuH|28+&6rk1@e?GU^2v{#fEj=#)?#^_jkAgDdo7@Z@24@vfi|of6iK_Fx?3__d5jAGLyhBh%qoZxN}_k&D419B69!o!%`~7tR@!>7Ea_ikVQMC3@nw{{;9GKDPTC3akW>^yyl7qG6snp_!YGR=S#g{P>CQQB!d0`z_f33FsU8f4DAvGF|hIiLOZV1|3u4D4ozvZYbOwtrp^nez}U_iLH5R`!N3w24pv>q}5L1Taxr=9ru%5A;F>A(s_nNJT-ZGn%fA(mJv@h0$3g%p~+zDUx)^X>*e9237hNui7mosB=hT1*Y8$NVTN80G23F)+!2%YXbu=SaAD6C%wClVPMUrg&2`5?UsOrf)Q|p{)JlwB2wujd&-lpAbg{cXf^V_9t&!boi{wehD}2R6uxlImt-2K8j>hP%hqHOi6=)oJ*^)2QX+Y6}a;dhlf|>9|%!k<TOh_5)i9R6-t1;~^c@!tF5y6a{QLuH#MRcTDKk~=yCZuNTR;Ku1abtE$+To5`Qdw_LZus_VUksI*RubjoK_y}FCojtMQItVOin`H0^|sFa+KY+ZfQ*cjmR62o{PT}Sz%S&X`SDBSt!rq;6`Lf182R{Fw6B%;##>auz8&87As%XA4t05M&qvC(sUMSck+x+JVqm-h&hql7`wSUA(ib9w?;l9VaoqswEP*O=lb<7GOl|dgTq~FcB~x!yl2=EP^8A${1!4|dD4eDd>FMhPUxt0Jr>LN^r)fa+oB%H7J)I<?eX<S-RgXf^L#}^IIBXWcCTVUZ#7qtW=NmT9l96bFJC}WpNiG0%2sWQYTey_r2Lz`q_#97wHju<jZjp0rdp$4Jitf8c##f?w7LbL;UFH62tNl73_yEYSkgDya)RI7<x@4`BPn{c|t`rIvk;G*Gnk57~!oV5K`ulD{zp{we;%wW^*npHMd(N5DyiU~IQeonZ;pEC!%}@;US}1_?WZLaIh_bEe{2fD%d)679=Ovn`BEv|3zAox2c8e@7zAUHo5zmWz2kWcge(r4<Q1!XC+XXMwK-|Pn{dczI!Y)@Jl53Dm-6Wspw-Uz)|D(jH>LU5ur}4mT=SK1?s|YikXVUW?H1Pa`ZY{GNU7A{@c?y*FmdwI`f+#dbbVhVPDPVYKVx8wEmPc$HFhmd1Dxku-=-xS+oo@ef^RD+5bNZ8<d{_028u7y1|A;8!AkQxG$oH&%VW=2V<fh$O1vL!a$2*3NAk|H%Ec<^>`h^7kIl~Ww-3Blq{L_RI_(Wdp%46;D-mVE3945}s1ZyAh8f7pViQ*|waE)sH#LYY<n3;KJvj8W%xT3nkV1yn0u+x9|DKZXFSNSA-fc%YTOOm5buv!XIrxXS@J4quz$=x5`tig~N{7M+Cr`fRY2)su@K+WCFSz7ljwL#2fuyD(P7~2^ngCx%{;<^JJE_%uf0R)Q!FP)sxT`os35~UcGeU_Bn$aNgBFbZ*$7Gf=mvU80yPsqf(TB)e44661Z+w=3!XelaoT84_-VlZc_pRrH)r}EZ~RCYn*Ml%HlL{VU5d4c@qPSf!{Bp2=b4p!`J#0G5oaVb-)nkd>p+_?E%`Wifms_wc*c4D(Gaqr!X4A{Y#F^gv3SS0TzArC{64=))7`Qxk0-Y0@>i4QRB;R|*>JCHe?>2<)q)=PIzo$=Jb8?dag9n$C->Oy;0?IpV$!_fhM^>}FynsjFzT?{OjJecBS)|eteH}PXU#q0Ul4v(0^da=as7mR!lmL29_3J1@ZRlT?FGl=N^@<NWX9m<i{#6SRLb;6~7@+=r^(?y<yM$~ns(y6QB<9)=ng$Ma<MPPAtEKes&P}k|)0;H&3?EoEiA7C-|S|Mb55&OT-Np%*(ApE6VTI5DD1D=azqD<uh6P|TSiyoQM4!fql<8n8k+<JJ~<7ImvHPE8&LQ6ku{Y3mDICQd_j?`&xDpbR{0JC5EO@O9IuSk@7{A{q7vG%7>U+x^2(cSHI++c+Dxau9?GABg_-%?zdya&pW3a^qM&)ye>#XfeR(unO=%wEVhF$Y?jS9)cSMpVjhmYY@8X{_iD_3VwRKu({vH_A5r;wZyArUQt0YzS7G#v5|oGu6L83YmBP^NJr`(M*F?9p4|7VP#5v$XERL5@imGnrHJKH*mN<lD(_E%b_ch+wg9;&_w!?`iZl$P(V@hiPMb5PHhVK`UX^UfW>p6nm?g57FLv*TC&`GU$yXnu9ttmAReF2W7-4C^3ef^LRp!gv8DH&y1!0)(t3LjAwVCJ#tj&-Ko}s)7W^KtNWIAYtoZemsW-mfF|SS?Od*xFlh=QlW%y`4^GT>mA`A#8^o&a(2fV9|tp(4kYST%AO2XGRUX}2w?ZNL^bue8!Q8R>)%^qAEV|{CmM{@2vC0;r;lt;(*o{EHfvTub8tIx(T%J{GimfiOZ*gXP6<OgJK!&bbF%7yzZdP+eHgho-4w7OHMIXYXCm4{D<Y(>P`88nKgW*21ulk6m5Y5XZf9B&2T26R#9PuWh&z?#?q&wLA{TmDyDe1q-$3&-MN&H{&~9mKPj*}c1D?%hGu`Ef;w0Cf4hllL0&eWU>*WO0N8g-B{hYafAJ<{zjSK2?j)31?=L5}|jorlGzMYYGv|sclU}3%G+g0<ARpAh>A)h#Puu$%{78tl(uJ!*HNF{_(s<*|m~$L7BAvXk5CA>5vBd2b@sKiL*=}Edzwaog9UocqIeq5$3HsjKruX0STyx13#tVP9d(yMU|1hHXq=*pv~5$BdseT%leMpR@2D;ZuqpMm}w(J&gaEU!8-Ik(N&t%eCEm3{i@6P&nArxY|{i`y|l|HiK@702{`HPx?#gCHAQ%hHm`o|h41ELcxl9#Ah%0v5C0xW(y+>Oh$8cX??z4;PfF_{J!BWym^UsZZ=u}tkJ2#`FqFG`5FyWV$e>uLMi1@a`P0mFNQCN+wFYX4E;w3}^FFbr3@X@k^0?nEDtd^q)}}7&Rg>H1bLE>Wgzp8je3JwrzX%6fOX-%i8r2v-y#t%A0q<<L>oWh##^bjDamIiT`oP*@9UFF7R)Ktq`z=L3q6#Kgs=@ZHBv?%lY>b)ggV<nSX$eS%9WXpSY0Q-b`@@tp!Yp`4`PW!xtqw@vLN$3wYiittd9;EErnH*_3*t^G{U#@`4ZJ6dsqJ5rjAL8S0=6P~Q&qzIEJesB@r!33$jD(Gjn*x~kgxO20yldk*B#cqy#B4u4@`PZFz_$QGrE92#oo3^rf3qW?-mVo*5`^h$vovzll&g;|87L_RJq&R^e8iVf8*~N{>8Md;!^i{LQO4lR8iS0cU<EAM9QoTY6+6H>@6;P!bgxKZ?WXOxM?8o^joPq<-bzM7$AOqpsOFTg9;Sd8(ABF>ds^#=O{Pq#}D=fDRJZhRTcEI&SeEA#rH@jKFHY;_QQ$H$3K$Z-NBV#0X*MsCog9we<Eq;QY+xsr@zjkGVHTW;|)ucJEZ#b3=dIwlqduCZKY`dPE{;Ygv!$;rT2p7HYrsr#9a~!+2&E3LSt2*D}65(jaVHAnu7|Sy>G6k2b*^+K}c!fo$ef5ffhz)`v**m4`5<dx6jdIq;bDCf8x6F6c#6<2Arz}3X8>1&ASsr{J2D*@4RSz+GgiIkRp|ZcB7&R52aV%_fLv}sa-P1^|eI3q6Y8}=v+Xob9O!&9XgKMwUASWv<+oBa;rRg^E#{qaL(?tl8Q3|7F$RT7GEbqF^B$PfW!?iM+E%K)NhghQ8v46Ki|YPNB_Y%wYO`60;%YuVM3bvBv=%ppx5m`Y{L%IxB)Z27x>r^#?mh482<~3CJ@}scA9C>A#^5NnZ@bshvk@n7+ImFahynCXBkipPg!fRh30P`6dkS@6}w$~Xj;?<y=m-Q-@c|=Ji@Ni#BHR9il1w~YZC7c6KdBx`oRW~8n!IG9mLkl?i>|oeGpFGkl<zipEUso?YErdM>nDMGO5uv0Je$mFi$Xt=7SQ%jtZ++kMLL+BK+%qk|b;h1iA`D=&LDx#2bZ-@@8H`nsB^`A0kv!SvbWOVJsdmvlHX~<of;aUW<Ao?!XQ)<LD`o-LuAXU=L7(36|C7k>o-{*~sf$;UZPF+=WnPp+1l64i1c@n#8bsdS}p9C8~S)xXb+dP-<tbfjhQsz)`sB^we5&RR=Z3>uTGmxEOqdG3}j6*lqrxGmwy^b5z?TX4A|@9R`7qLZx0}qAs@x(F;-4!p1L_1igyU!Am5OpHj*(EF)Q^y?De+bNzmk2ToXyb$pSsk^WaHKIM-#PnNiZLa&d}*cBa2j831`@|Lr@$JXgHE(oB>-o!3!Xw5j#8a7guFRenP8DfNE<4Ue;;^MHe9WlU1>`d<80cTa<rCYKTH;B2<HN8&l(?U)i$nS5f68hp&8xU2TiHA88cZF#~CFK*l{v1eoVTV+LmXzn)%_h4clrY<gv%kkRZVz#Xz&=A{fIPau^+<dn&VMV+`~8O9c65~^hE;j1Si$~H0@fA)X36BX=P|+QCM3HEH+A3hueVIsS=jooV05dBvY}gYzo<Pf2)r@G=2Yh{W`10C!9&dQjGw!S7XV1<M>1NZ0QuNxhq9jciq$@!tN}#4e}q|E4LQMZ@}zQ4Gp%_#K3h?~PG6qXa4tA?LD!%wNVeF6?4qG-dVXRQgw+GROy2ZTwAJvTrzv+h7(>+k=7AAU58|~-j-%O`v>aBTfTLHLG7&v8{u<+(pGJX8$?;bvKk0DC6MgQCFB2INmh;iB@h&A&q7m|<B>t3fKXm|=6ZIxs?cv1M(y=AdJ7~a!_w)1uCm(U&;$TF-pS51VzQ&pS`&E<#>b8C4Ui-Bk_SKzW6Fm5u{0g8?lCA=n$<P0T4U_-CPoi$4mVsa+PqR-Y{8EF!-m~fIFzrDfyKxy&%nu6Z&_Pgw(}B--73+S`HTi{^A~{&LS3k%xWztu&A#ElWXIjCztS`$#!>rJHR6n9{>|X=nv*a;c#QNO%*|lT|fM<fn$D|^D$bmRrZp*@tp_HYw60B+c)8QNl9#F1uR>PltIl7(y8Vu5HAUJx6g)sSRlJTi6N-ThYvNta?Z17lG!yRBqD=wdTB;M$?)sx*`yu$z=H8|j?0jETbqIfrVisK~-3L`-H9L|iG(s+M3&}H$b&~BVMW&_*nPqF`daD0AEjN=Z1nsQ5ZI3XORQAy$vhvBo<dBOC_Y@DwRSN^HA+Wi{Q5d;jOzI>eYBs<iUz>)12ThtfYYM<T(n}muND(2F3Gs1<|DPotVV7ceHB`JKi3!$_g*zX(c6^^M29iwH<j(=fG95M4z72Nx^uQ$TCng?*{6;a1mrBQ)84J@bUMBJI+kCC`pekyX=q(d$%D+8THt&U2AZ)IZloRpM!^()$U&J6}<^Cqt5g^F9$m3CCLC??)ra%*gA@LK3>4FdCTsS_GL1~cQAKt6_idRXoy5u|DIy29}<ueRr60uZfaKMy)HX2YGyEoB+nul91_tN2n(Fun9N%xP7r=113vCC|7mGU{I$>^YDV-Qz3JS@pz2TUETS!?g%A^6T6b9v_I)YRVf>R%Sa$F{~5oqB5@U;3E>V?O~Mr<W-w-W*Ar}54)F(jA%@~jb!iBXu@_J(g&U|zI-#(nI|05CP1oYmrdag5cfnvIlfHQe!riWC;&Cp0WP|Yj;0`u9AY3ki|$H<+0`+tH+$m8LDCkdbNA+y-ftVW?U{VGX(31Q=>vcy{8Kw$Xdwx9B$Mpe44`WPP2cTg=Iu6M0l8rG0Eid4$Z}&^e$^T&Z@j(NB+NLNJPM^^9JU!Z8Ybt_uC<ba`Ox2ac4oOPDCBXZD-+WulTeK7kuyS?-T%nA<I2!SwDEg`UGIurdTT1f2em`<xk?iL`&LYIGfdR7Y@)dd#DoDX9Y@*9&f7Xp=?sk4Ig6-ns@_}om`B}ieMq#&)eAcP(>WsL3#KJK4-ohC!@Mg#RQhbWfXuUcz4$RB_kmt>Nh5B_4rf~hoT6qyE_9$eIECuCfM)f~8arvLB00reNcYxQ^DXTT2w&6X_!bZB_Y&N%hAmTjhBJWQCaH2*>$oAiOR4xk6#o`RMBtuEFq)zFB5&Qj`6Fsehs<y#DXB$JR>kWTPw%FirJh*o_zslWDcp!W&7YW29Nt24vWIg1MKE(;pljzxe~S^JJA2}*J!6))&LJ%k@>$a^$sVPQ*FLy|Hep>D0vV%jJ*D4)x@1ek!v-UcA6`*X;6lrR?T}blEQmviy4hRrxQ#|>Obi5-1xzRZla07sj2-azC*au?tN7_mANnh+qEE2drH3FLSn5OSB#7$K%Dm+B(7Qsa5ERMt`agHS8NN(bcM9Mi^1;eT#7IR_lA`wxabV|@*6B4sYuWI$a3bSgm)^({wIsX#Q$^wmPUB1@hTxnshLiQZ1^sfCEQIN*L@VlI=F4w*zQgQOjR05fAGA(r;1qIcEe8fKxqO0#O-)FMzlp6iXmGsvLX%6z#GNSwri;42KmxqPmq6>wWs9r-=+%^jx;rw<>{Xw_uJ5njqJBBoJV6#|Dj1tU_SF92a|?fOI6!k~+if+?1HH~|ZaGY^fOIhISi)oF`D%c>zCx3gv(dXgrBDULt%Csw+y05XIDeU$gmkmDrOG#xdL?>`T}wTegrGET@4c=#YshACJu7STaE%YNr-c5~{nM#0;+B28rFDEg64@u;YjAV_!&by_kwUrL7J>81oXgbY*?j%jYlKC7pqVkanY^*LP`9ds=uJ}`Ts_xB8L@;+QS4el>~r*zMR@`;G_A+ggZ+<UnGswWki9ki&S`$czPRXZbpTy#oce}`BS*6sY0){^FmP;MYMR`z?zX`=kxSiin&ze>pk%Y0D(P8vPhtEKHS7r{^NRvIH5vdqL6UWs7j-t#keW(Z_dUtcN6O<%5g)S=3vAy}YVq7k!=e`l@J&+afE*@}bQx}6Zrds;X@^IX36m&DuO0NAw)+z%jA#nMAJMGE(N*#I>DU;+Cqok&(c5&w9lM5SD$5koIAU~`e~!2@S-r|1`T3yafv1Wka@;)Sic+lzX8r9X>SoB#Xns80OGu58_sp<Hu?<fNtH7NNS`Lq+W2=xr$YKPormCD^9-vQYccK{V7h1jX(lVo3?h3cLe?N28e>-TlD@b6G(=`lE5}$YZ%=#FfLy0<uV9Z5k5LqRo)+-3Rtuz+Zt*IE_a>sL(7b`Hr?()Q&G7g0)0hu9A8u8!@DtZkf>07CD4AnsYvF`MQTCv@#zwMGCA#){A_DtBb6}D1=N92CiF9PT!Vc@_?jG9PloFPgo-jRKPBo2rL259_@NYuY%vO74-z+vE_5`$PpnDizg(l?S~t5wiyM#*%*hK=li{7OEZ0RVmnz##%mC-EnNFPA0*a<=-r=n$Gy+8aqtrM#_GuB!QkBzxZrFh->9Bcp+=Im-_^+-q-$0E}aBzkI5fINw)XXdwU`C*nWICxYTH^_<=*zHJgyTiZP!{hGE1pua*^JMN@{3Y7Ru28{`0I~$Or+L;Lx%8rES5;CMFUbQNL!4vm1l-glQ>?dY~JZ*WlpgfyVOV58a-{L(fGM%RujaIn>RZM+_rCTgD*2+j!>VWT;ZBu*=0>`ebUPjU(r3m>a27x%4h=BTgP6#wgs8_h)wn7FSe9$f4b*@|YBnY4!Y%g*05J`{gSToqzAO@PpR|fEDY9pJQA4Q=jFq(9Y0;2PVTu{Z@GvY97_g@w~At8`X-FhS~U+u0E$~J3rLiw`c-{RZRO47S>v+r1l8d*|zPnoLox`W-GC&K5pv=?oS32-+yudY6)XXwdRRV7OJWOzdWL87HtRi1u`&Md&yEfC<Zf!lWt*X`Hu`#7alsDnPW{uu13Y~sTP$>ULmneMmN!^5&MJ{UoxlcCeZzxi1{rw2JTBvthoizsEnvHp@5)MJsW^r`bi1gLODsb^iNRYB{0T->y4ig^r^n-OAfy~CKHM)tTJUYj~YwcCP)g2iVQ_ssGhb+ekF^$FHW16Jgzjj#qjl7zHZlL|Qu5cSU6PK6}s4ei~5p^*F0JA6vJPWImqf);VDO7_wkpGVSkr?YtKF`7C<w#1MuD`SeRPYj6Zh4vhyD-uIN3;zEFr4Z0asB~p<hQ-gphJhT4g=3z$O9_9q6PQZ{uueIbcny|7&`6=(Vw1!f6y=PK9&$G{lEsmdA(nJfL}tk%4DZ)r%BDbK$~I{+mH_YU9O~1H|BAiJy9|!LgRqneeN9||N**GW9-y3MY_r^)3ekCm5D9(yy#^LOr-(anO~Zeq*;940Pc+BiG`93n1QI(xJ-&5JsXKxUlk_H)4VmW^yhJCsI?rz<JXqSnxtT?K%(3MGvxp0GYxalF{qbpUQ9AATkB)Qw5+guLYfj&-sH)u{cc%?k<Gy@F5<Bu_TuUcZ@>oj#LXxy)tHen>*P|U3eKdCYiNPdHMC^s6Yw_qR)jB95+}HFK{#a+V`kv?Ke+5K41E2~jQJg;}oa^XVA?+}V?XB|<u=<1A<|aGH<Z|0!0G57fAU(ST4=}49d>Y79&O3$<t1ypxNoVZ_$n&Svne9v$zZR>@eru~?DD<7}@ef=fv<D!*=D=@@%hBsiFDVSm=&->uivX!PZU^+)OKdTE0E$j+f^yTl>K~tDXXwOQ-jxt?Y}}7j?+PO}%UT0b2Lxw)5OWA^R#aZZlK$d>ez@p^Z~-HG8dK5O38jTPS8OqKG3DShcJ<cj6Kh_Hl^HizV{&+JcK7d18x4RL6Wj)&bXx0t-@fV;dBWbOJUv6QFX?b2B}8IA0dz6*-Y_L-;(5-`52o`*sy4#bh8a|`gIhX?kyn!V6}nzdRsuqJ$Dz!!X370PFTQ@X-G|?B%4|^hGsf8JQDDA)@k=l(6@Tr=zuS&u?Wi{65{l$<P6Tc`;JK~3&w%BY*?$F)D=}gmbCBh}s63y5bY#I$c2%N`_Nv%ypb(NKgRAy<x>8giV>?6dH3u{Fhg-N4B3}a8-F6(u`Hd6JHWIV&Y1}Y;7OT&#ch7TD*=FD!DlPoY3m`tvMoMWDQ9-O8;5%8?{`r!wf2$zH&7p2^<*GbKKN<CcHQ}s6^nTFMH$`J;zc}e~53}<?b(=;@KTlu|ER+qkc{(XWm(2R|Nf^;N=eo?zpQa6|VIgzSwS^iv{9!H!K${ZO6al8dyE7MLC&n_^#(Ywo{p!s&H>9ploJX2qMt6SO#;8ayKx?)6PdMIS+X}FAJzp5dx~ciJPWNZ?#NR5Y^udD&Is!a#<&d<TDl-M?Mf+Aq8=d`JzJPEY(hL}-9F!Oa_+(-$it}}S@<=b924KzrR0@F?Q*B?Dn3m|RfSc*}M1kBAx2pG8#B{%G=n>xb(a~HCC`@?=ZQRd3VPm4G1Cj!pIdh8)b*em<e7sblxY|be6AR|CQ3IM;QPm-Twhh&kyY9e^LL{&TY4E>w{laav&|aDdNyxA3<hwg9Fdl7mMqL9y5Dlhg7-$@|n@p#!Op^l%>I(crVd!Z8hz8?>6v-qnj|!l|$`nXmo78yV!i??Z7=nFYEi|nC3Y%CI|HYg!T_2O60BoO_`4Veb79Y8>K<d)6Hs`FuC?73{Pc67(&k>ejf)z%T=kh_pxb1aI4BO4sJ~2zS6&Hp8<E{&p8E_VJ0_>U?T>ud6gXHd3@5b<=)A6AxQ{*iv8hxFRZid#jA>wyE_#{i{g_k+D(vn)hVX~~D7`9(nR{RqanIM+O;_S&@PI)E}2mrI@F8`_edN`)*7>#AK3<y2DU^#hNv(=Q(BMf=ue__^Z=EEIc*Vv3!d9yXS^RH~zrG!9#(wmj1?7hf-)evXWl00nT?;t*txFsmN@bi_g&Zl=u9GPEHzL8tpScKG{^m|z*oLK>@+*xe7De`b+!n?6~_qx-7H#g<=<U=IgaMf<#A~xyFPMYH(3(UxE7!|H8uO4z=V5@Z*T%Z{jybt~yUBkamAHhqJKROCtcwF33j#d+tp{3rt0JB@KnzM9*IYJTz9k}-36g5;WrWSMzF12dFvOsS;5Z8Jk`+&@HeB0RBu{xHjqJ7NqeE-E{!BUDRb1&mje?`wo(h6^?Dg3|&C8;M&yR4>^QH&CNHgY@@Iu;%Qhp<djdcQ*mFh9S36my$8If-ZVkewdlYHuDCeA`2`6RN8A9I78~tsmUdKH?4gv%d^cLy%g)WrSgET(PC`s%8p8gLw&qKe~Kvk@NAQ2=+&$6oiPjD7GI$l$-Nd7Gk}p5dwDr0GxM5mlIb(?v{*^&<oCLip?<wqhUmtMy8SZdY+!>7q_oac>H=i=-lZ#1*74q;qwmH&anL85t8WgsUu0$ahVtf4S)_;xl03?4ld#&1=9NqThjvzT=9i}<bv}|T{M;bRivr@=sU0?G6JO0mvdEDEr@(XZh9koPWl=gps_(a`Dh-i)4s_yKTSPsQmf^4iLuQEfb9t!ui0z0Qg2dl6wlecDbB3~MniRwK(<WRo_JZXGe|Iw6zXY$k2g1#S2ESR7_Q^NYpurk4C^OPRAvYa>!CYs4T-k7B{CyT&+L_g%m6)z{Ua(6guHumGj|CGn}14(RZ6kh7Un)%Z?MCl^YmEBV->L=a-FHxz;xC)a#sKEbb0+s2pBt?p%*B86<u`N_hU|vIb2KThjWH&t3dsB8>tIme}8@`*~kWms1e!FbVN!`h+L1bDJm2un5W`W)U3e9?jdT7b1|K~L7)aNfn_$JNz2z$6!et&PKVv8G=kB^`Uv1N*%2Q+iULHgrps#6c`T|g-Aj7L4%2OcL`YMS{<JNvr1t8;^XPxWWm9Tu8cu>gkjrqn2s)nKOoBTEj(7avT_9Xe(h)_<zOj@4Vb`_WMxaiSwAsRXhPSL>Vn!th3M*?kz@8zu>Ql=L;UTI%Kmate0+N7DOl~znZc{^xNYa3>F3oc#OJ5g@Lmyeu@%2QSRV7OVigFNaW~*9K84{8&yb3)L1~Lqy%(`A^mWeN@f!D)=1u8XHqM6^(KzHkoJMU)k-*Ou0F4q>IVT}I2Dv5qb^8`U%4$2hgXi@R!@AJim72yNG8q`qAo5oaFq7#6&G@0f}go<K0PDPM3njU8W6Jw}G1~K<@7?8c>WJ~*b-YJ#|aCb9`YhR4%+aU`ASr-q9r&V|OHcshXZO|imq+fWfSlR@yPwX<K=43j!Uz8>;I<Uwt4J5s1s<{U|EC+!}5;0&?hxBBdJhhjG$=29lAdmxslCSEy&{HUSu}IaC=4L-1Tr^%~Lpc7+4;E_<aHr;T15dg?Jp5xKnb7@DoN>0k1}L2DlWnoZ-j|KF_PFc-cT2fnl7CQoj)!{6KK(RFyV1~VK%+IZ;lS*fqtE}1XYX35i|^ZU-<=jzjtEPdvna#GUa*8jJVY|Y&JOWBr;bmUtf**oNc8vGYJ}a*DVIIIFE_14VYBvW1JM92^c0ZgXNb9JGBeb{^1aB&n9ybY@xj2+@b|byq_6@1u=BHcTH&K1(lEOZ6YID9yR^x}(m1x?hpyYk;I?9uG*Gdg6-W(rf_a6K+Y@Sl6c=U4n!3NS_SqEJ#e{F9XLQIE_SngS6DQfErWaSs<<`1nUZ2cPPmNv90b(&FLqBzkgOJW-tUq_tnLxEXzN#F}yFT?oAMF+QTiIq=?X-WR@sMpd<^n(Y0sWT>qXM(Onb1f1lXa$^H}uINg-KhH?;>&QZ_ZCwzp3j|*fW+gmPDHUA|~gZ3%N(?i~9v{D)c?z(G}%>N&g5-PyF`2qL!=vO%tB)S|^5NL!-X0vwmw<nHr)`@G){)VjeeB9(iz|qg;0w(1K^JhHut61li#Fx0X}Az#78@$RFJ*AC<~=?H<CJB4>#L_Zar`vUs4QM&p)7Y$&0`%h-&b5YYAwU@=GrAnGgZkjvqqDhkTYB#Juen!(*xJ-qF|gHiH@kyBe^NIoLzt~$!<J#i<psml}@Gh|Jhg@gv5^u@5>CPqsyF>v*ZrET&Td0$ELFs<}a5a7FBfX!mQglBj@44s+5pc7v75_Bu?&=uJ={v8}#yWM1;og5U#W(`~A)MBr!=5adC2Re9{(a6k7WQNyNo2%0vi;iV2BI%t9?$KU`Rhr3+fC+GmOTYNN$|ibA^ks~{AjKq;HbH50o;4bcYWF^-E358zV`pwqF&UiItXqk$L0OT5l}j)CkgdLqx#zR3yi)%uG@Tr1k5XHDa;<a^Y0mOr<_cNU0F9X|sE8Xn1&8`EN_Nq6(Iz;bF$?E!9R8US*#K)FG?F?b+FiABa@R6oN_{Z0ZyRrX=B_l#5gyK?g^=Y+dkb6{;8bM2Qt3%BIL}t^@u0SpMQY5t>{}Me?!941@bQ+AX>IL?**7erM?p2VKZ`jtQCZ%=b*WBe^ps7MTq$6)@RBE)*P-v)c#H_7;(#Db_S?Q<q28n4jQ#lCS(NHK;fFkkHA9+H$^{|u^-QoJcX7UXiz|0YnNN^6<g0_@r_L#Zk}i{q_&7$Gmb2X364*#uQSVfo_1}e4OuzH?&N5wczj}5#Xuk9{r@OVaP|&#}E`@qgfhHMa_b5#mY?sdx>ueIhb&f;5NWQmsDK1<kM%fIJvV@MgcPf;7dYg9@NhGAO2FS3{EmSb77EWZ4kRt;C`f=8}<x2cfIro5_i2Uw5q>@Vrf7p@X89@O-@}Yn|RH+qbS6<l(PV)g<J96Bch4WGnmu1Zm761VDt;t16UDfcfPZ@lX64;3Dl^W%O9Slf0Ij(#xci+%<qQpXWG$9Ebv!sjRM}e?Zlz%*7uh8PPN{9wvQrCz@rO3+`i#BFaR243nJbN9z4FNs^J>gf1y3qz^@8|57-f;%?RlEg-g-|A*i@mcH`{ko_F#Si|i<B5l2>ejrq`#l|Q!Qy?WeTl@jd~JMdxHmVj$fo=v_2)d$Ppo9c|7K5r(F$wz%`}M;p!N_BEH_>%G#O*VLK&-!5Cji`a5~;wqQ4p`t@ekeY<zFmDL_2<|@toW?K!7w2{AN3yW=9)I~AwH5Ar;rlT8z!}Dx|Lsv?J{cX5b=4;PfwU1!k*kK+)k;U)bmO=P;hVSz11M&xb4k)ixne7H_gV(&@4Sj4o#JqZ!{+=m6GxnmXUtDh!j)M%Q-QdScldi3*Qplpj{%9v`MJBU$ldMoQ5{#boj>*7jwJ~xzVuiX%y31g6HS0l0fb)`zqAKyq*Miq;vlWD*JZ`i4R~Kmkxk0BJ#?@`PQD3V1-v~Pr*+5fhHkZU=c?No1y^A>wzh$9fXsK8$>RNn>KK5=Y#<afhj(?baRHmK+UEg{Th!j}sZ^f!MQafohoh5IDaQvDuPcU$D2bcU>3kgLSJUVbq&lPSzERaGFD^@s@G=u!u(ff-DE@uLCdUuzTKNFfd%~w?{zS1TWTbF8m`Ms6zSE}A|w;hFW&C)#U`x*qkrSr2lo>@R6EhwJSdV?S!qE{I%qIPWTb-4GLd#WRL27Z_zV7r5wte^{dgGULqgIoDuvNXV6N<ugRT;?cUGA67CQoNEmZaq7!Q}QABvSBsmH1Jkdq#}BpBVCP-;4kRKl{eU%CRD)EXYjEc${6|9d|HbVZBG{Bu%gtgKMz<ZJGmF@fJ#FoIarrj2<~7!lr#y4O<j7zmmA?Vb+6PC-IKASR%--f9{1CqYnA<%-8D!6ThU<fa>6uB1iV5EkYOLf8I^p`E07|e9E3K7O~w{^n1Bg&JPNg}mvi}5_s^F%<?=?M8`+Zy{R8+b^J)8=&<FK@l@3w60@u}&EUOTLSTN25_T#rWO1a!lmBAwR;+60H)$3#=Ajsg~3JD>2m55StSsv4=Wp8UMf?!2tFmmm#ZJrF52f+j$r6J9&$X>G)6iJEB>B&;C8wOQv;HLNdJP-xx_*FB1NgjyF1kl6!Pc-H0@022LxVpB6Kr{AO;h0oZ<5O-}>K;UFh|elwTzf!?j2g%3n^^+_$cG%qf^bp9q89eLw8ntRXDy^>1Z<$`p_!X#4TP_WewgDqa}4CpSUBei95!cNfw2LdSXgAk0~trh(8+~Eog}KHI9iXr=IV&Oqo2_}wwp=xqZr{sZmNZNOUeP>gb>f1K39OM#;ax*TdK@d&+Wrb?Fp?#BR9)k<N2@!pMH~`JOGJE@r>+Q^+00m;tQ1M8N}kXLJ!BM`~{M9Y}5Dnp=f_sb2fVi=I?RJQfKAjts=x2q>QX;a7#YbL9gAR@8UMyhAHPiX7E%pFTV$_^K(6bugd-OEpzv>$dM3lBll9UX=K_%8K_^HnA3$<FjcjUn0un4a8UW_q<nkF%Y~e&IF3WZ#|t9Pee$ugs1LDNXXU&-OxyV4zHd9+<?M*nZ{OWuGLAnhJo@FnY}<0Wc~f{9UZv*``)J$!uWh}F%Sce-K~&hXm#au(zgJS6&AeNsX#k?ygAM@r@KD+uXbiD@=WPKpVfDU<A6>QV|K6ldo|}=XFL>WDJ0f#=&RTq977aBh=srnBZ>y>7H)$j2dO|2BV~$mpwsKK&mf*f?5Bk2M_mF9^H=IS~SjKd(sjiT2ldS^4ohS&T&!&a0TJjlV5eLd)EsQ6Q>+cX9JUQ|M5Np#IXysX0YqX?vC+Uk^r=Z;lBZv`~{NxuQ@Xi}*=ieynovmP}$7?CC)jAVAMg&OGOIS%S<BiQ3uit*`=sFCge_~scm4BiS-r;$|1v-Qo)~xZMuL>szK%>aOkMy+BZ3v96Y6D6!NJ5h}a4}?-p%|Dp2{PK7hpzU6?`Lm@s(8U!_@*!@z2FWxa8;jc5+g4S@VLQ3dKiq_U;R>tL<)+1Jvj;olMI<5tY~h<P#23MuUdY*JzbaYu$sjWKNMz%zQAgXsw1a}OH_Hi*AEn(z8ITh$e$(6pD@pU#JUCRpYIJYtVHeElJ3(lJ_2o-q~o*!jC|2&^oC_b<kC=UDjK`oX|}HB`+j8yonEppKoUY9x!akcw4VTA-eKEBGqN8|JRLjTsRqX+z%M{9^mTrUs|SLJ-8ZkiqxxMSqP$n{&!gIcdq$2O-nu9OJj@Bo0by~J#C-Yq$Pfc8o*6(&&rFR*KN%<e?^WsZP*d*}GainW{KuXss%Mnez;szSEXyg0?u)rh^;K~10@8&2o)d!VUH#`$1b_yvGKl1vWC7{RF}$w^Voe_%_3@-P7zQY!LBSIV0;BoQU{8=he)gEV0bU~~D3V#aEaOnay#ZU?pdL}|1K}VWZaa5&$!W(Ub$eKUMp@JpC6>vEmvd_n>RpIHhfh{<Db-gk?0|#G>X=HfoiBP;@#KJ(F4iBMzoAI^8>e4j`EAMx?@6w7&bnVq=Ri~wiS(K-WK2s;GaoEWrI-F{-WwY|Dd?r-_rWFj|3x42yY^*00#7*%{~3IXE8g<jheBv^O8aj)d+Ed^O!>M?<AuRt{Jm#4$9Exl!chPAu`OA_el*i*gngU;6f>ZI|6|Qy^t(YN1;5|W^!yqRID(($xr_J$t5UXy2t<%eK7h8j*a<5D)Z(wau9D1^`;MnT%&k1g`5FF&IN8t;1aweSG2Y$=e`z(ORr7oVCxsdS_cUace)TX1_ux%gF?4nc^8GYE$C5N~MfQEJ=%?*`h)$+?={3L-<3r~-vyR;zxfDq7>^4>Gl2o<~vr1GzhL&}<r+0Ldi&g+$>3(>8vM)YkV>l5BpJ@ltFfLz0xdQXk4X}CIN6D~PWt!@7UcMfO_b(YxK+pfoo64zW30-6YDAJz}$^+_BRnoE5aT$fLawIs*?q;1{T^@|s6^8~pXVO)04ug8sQnPM?d&bg5YH1KugER`Y9>TjE%2~xcB!Zo;l0S{uJ5Elq_!_I7%fOX7dJSQdf?TXp;O}MaS|y5dXcU04RW_124&PR9n3#(m@pBCkED<?s<ORatqx=^z13p&{jUCIxlDim%lZ?@F!5@}PROs?8c_m4LoO{UKvw`_X-Ks_sAm4K)K253tj`!MI$s((C(YV!Wxx^uKTm_@bu*K<}Vk=Wvje6qJ*?+d;>;Hyic5P2<Ug6`RXPGjVD;2YtI`g4zmj&4Y=E&2BgK<{b&Rz+wv7HFAbonM5m*Jl_IHQOUaNTjYdEg;CNsuHjD0V?w&!f)zHcxd~4aSBMfX3ST0y%l|_+}R5)CCGBUzZsGzKm21MV#x?J~-xWCMc0xO>Ie;FiGX+fUUw<K>x}K|7h!H7l?cz`|c@=cIw|VvXCj~D~v(k<h%zD4LZ%A*eI=h<D`EZd>y<|2{F5Myb|<sA9nLTolF3t@}w8wu6~t<^2gBst2PC`rBWJelwJ*I;yT@7soIxe93=&%n-5f&#0gmeK|l`FcqzF55arnv+7Ie|-*wN^3M-$={DrQVy4Q51^f`z?o-4;4E4R5{4Ne<t@kRVR$2mTAR^#Wfc_~J#4ZHfd`+gU_(L>@NG<>dP@lk1X^%ePm97FXfnfC)!CY-8caqzcUe!vOQ-t(vLPu;05CeUrAc={FQPP0*?g(xcxZbV8+yuu6ZlX_xw&m%!xcc(%Z$B7my$0$KTwgb>&3S%;rT!@fTX3>@(n0ta~p>*o)PPZEVV6{k<D{h57wTY)RlhKk7lQ;jcY*QQRFC+rPp}l>`g=f+`1p1quS#p0nKUI@R$@{B*FdbqRNra8!R<3<HrcA^`cTPXE@U>+Wl4FFBH)IgR#)`;fhV`wi$*|J)U0<+->`aSq#HLa|Nwk^VGpj*!YvJJ>B{yQn0zG0u0LX<X5pgdBNfB~i;`WHbqr#G>fY$lo91ZLqdI(wvG>VBB&nK(Y!8^BbbMBPkr23-Lvu`(C$&Z2oh=8rDod8rR@XoQad`qtvXqK{!*7WQ+>H5I)Ei&yyj!7-cQuh2fKe|%{Gw`T4-aQ(KU4uToCbX1Ofr>8OwLNZ>$CJl}Wf*h(WbT&*z#%+4Z72tSJhhP?gaL1(l5K06eKm_l7jXg_Q6~c0guRX%w*a*5+v+x->H&-=P7R>#ib8<q<Fwcm{0Db=!#5W@$?gtzQhjqt>&9LZ*@0fIvK>zdp&ElbAtD=XJ&3RA%yHyng5tHP4&##MNM;s&`eR8F*`7=Z^@Q$ZB&{u?+;AY*lohV#%E(juzrK>dRmGk49&95UXBGp?LsmB&f5~<Tent3tIj>keJ19+E5xWqnu(J07|1U}N)&CeU?=ufuL{LxvT<Ev85w6HzUVfEScPq^dlh_3nD^YiUzck!I?xQW1kl2@PuC^poe@7PhCvA>Rq!|F?#0$a3IyfeV2_^ux^@`+t-f4sjRWJ?WhJTQ!HJ04@B3r}0&*@gWBsvoEb6g}|vl3-W<nI|eON=tjF#GjWB1#4-(pvPR*5W)xa<h*$F&`BvTTK+J57D+Kn33`n6~-T`#hN`22)NfD-#+|eglK*a30#4G+r+8CJfr8iKPJF}pFBpmeK@L?eFiUMstO-3Diz3veLgw#8bRtp<~bm5#+O_quME>Hsvo66hFnlz`9$dCUU(ym@<VQ<0$cIjuWV+*<OChR;&^UN1^tc^H+Hsjb8p!uM|Y=MZ9rs3P>U6QNaI*np)zb3L2$dX3iE!(p+40fqmzm&nsr_c5H*UZ3j<SgSX|DqQFBct0Ra5N2mlaPI$TsGV{Cnah#xLPU8cf-Buc~CC44Yf|D^x~b^odtl@M!|0On@}^8Lmh@a@5bMITgDNUYncFGz2F!()1M+zpJZ5!GBL*wgK>o6|{_UsvPf)gIJy4W!7{X{CubF!0A>?z(n5G;tDcD}2oeic|{!1Zojj3|eDT%w3-nVk+74sVxOf^_i(ByAFC8?5r|v-nRELj<SvDz58l_idF6bj-m|xnjap7LF@}ed6|Pl;bhY3@r+Vjk>CiRPncX}dy9)oBf5L~o)^WPQ##`N+wG|aw9%DQHBmns$z*FlbQ&@wkKA%^Vu3b4V!!OO<yC-QW&Nd@$u4^X%^x%r+Qcervknj4!{sX+IVj3w*<rG{9}6qKUxBXb2y{jb<59uOr6q{ZRO}Pzfodsf7bg+c14mYn^f-CMO<+(_Uq&B>BEVxzW}uRmAYfJ+PZb3YV^TXYMS313lL0oOgH}6T{a~?24gni_0HCy~paK2e|B6_QC!paI{vA852!c@D-Q@^ZU=|juZEFWpi}&h*G?(-dG)~U4#;(hG6gItTY<|>+tg#1iDu&?hU$^lIejMxKwm@Q9hu30k?&O=Z3lT0~BZuunzJ;*;LOlh&12j*(IMoQ0Q*T=q^#^Q^9A5RfBlQE`jJYyO#B4;6wKLsr;kM~1jW!5EG__LispGkY*Af5TCr%9BwFvb+pPumUpaiN+ryS*$*#EUG$?{&0WcO*D$>He@1Q?c#>Br1C{T=0*TdLcs?TPb?D6YJKkF&o*aBn_%fmc=wpvpu5vQ1(mH(&91<o_{D*rqy$AfKMECQxt$LG<Q~L`7j1@apm0Srh`R(L4!C%pv7(<vg)2O)ZO5BDC2Fyq!p6;7xgG3OEh*#MB_=-IvZ51e~YP5@PJvYk$6`*odi0`X4aAJ2YYzEl=e^IE`%*C|C@ZOi|++2e<WiQGsVz=t+<fPgpC=t69c8k%+#?Es<YE`%CQU!=SR00i{6=TC{Ub4wDS)Le*>^q91V!(OL{;v!(dCuyX&xwKfsNG9|q*eH^`o><?_QDi=zFYDjvWS8gGsdAff8b%he{LYHAd{PbvcPanPZWc1Yi2Q9ict0uK<STgjF?eh$-kjI`w8!Cq4^EY1N<DHZ_1-5&SEy4T*6BOO_*{(Uj?=QO-1hC2|<|IOj9_0~osh>3>q*Z@^_4_BNQx89gKgpV!Nc-!#uJb2kIY!=tMJIAdEBA_z8E}aKvsDtknJ2rHQ_vvb2;lim^?9abXhT$N#Uc4pWwYsVWxnX*By1s;5D~^qzf_r&{8UX4abzch2AGj%RITuiXm*rSY;f~=jqD5(di2LLA^P{TDK4)tJ5TXkhxg?d&9XhQW&J#1Iu&#X?)e<-C38L#|1zUbFV>(!JA9X_@z?UPbLuM=*0!8(Uy<+!(MgSQD8Np*0dj^5AMlMFDr&$Nr?_2nW%F!|w8_JKmIaou$;jfUAkp*mN<4)_-O^lm%EO1lM$X1$hr>X#uoJr>wlwt|4($;f-9f=@G!V4RqGNJ<lz;96V+x<eLrVhUpdWLm6*aTnj?O7u34SVtEbw3a{TFd6I#CqAm;Z_zzqv$mX!R5m7(-pcIg$R#o#8re%CwNIqTdfv=BC8%4v)R|`K3;0%voevUw#m8|2b)NuO^UAcR?khmx&g%svh9}-D%bUO)$E5(rxt8scHZvdz(n8YAcE%f<w+-CM+leQ<r&KvUQB1b_@TDeqr(z7?pS;0zJoMT|AxwwPQUG9&N1Dt;?31&96}&l1|UB{AkRwNXbyeIXAe%IHitSx{hTVB~t2G>K$)-;+t`pbq$2m!?E!xM6?3&us;_b`HA#==d`CP(JIFU8ysFAmr)_f?kX+X?i&jr3jJk>BD6A?i2anTehxN+rQ{Z&_WdH6wjf^mD`#O(w{)*ZDB~g6G&&!YSAc(c>KSdiuxFIIw&j4TW73ixfK+CBt&;Oxvb$VJ!jEaUTie%kL~R=nCzE@G-Ez^xy;Z#4h0&x03!U6gk~S15=t*!ZY#Jsanx`;vo^RPjER(b`lo`(R=f~R}*AI%KUB0&6Uo*nAnE(*3pviKIgZ)NBx37=-=VxM+!Qg^2m8hv;(nC^=N4s%k%)2p@DBMh3_ga~%Y;<=)wbWr2;O)|SQHYialsM<qP2iy~0`tkCKkJ~99#*c%sRT0C@8PHNg4qOs6!v!8P-{;G*$}9s<uI2SOCu8g(IT#@VsZraA-XScjDK#x$T<Z-i>^l3O~nH-FnAJ{NPl0P3-5WaC;D$+f-`CIYRNZ+2>C8KnM2YJQRx6sT7p3gpA;QWSSqycY(FPE!&Xh2p_3^GKpH3JJ3U(9C0Uhvd@;uTl0AUbcWPv#Es8=N-R-+p6N#G%$Yh7}5ZriLve#sUhVVkLjC}t~PaiQD!VR<oQI0W|>E*vzoKuUfW-cIi;5PB318Ub>+kvkcj$;%`+8P@{4>uP_84110g~f%8jO9mwixU>hVIE6c01K975k%<v*CKCtm+Xgam-bFfsi%T1Z+m`&$aFSV9Fh`3o<@xfYOjdx*%Lt6Wy2w1zDl?FJovanJQBVzZ{d(*l1+zX)HN`=*+7V=2B%UZY7R(X`1Tc#JK=wfi>{&Xx70!&wS;OH7Hn`DnOhDLD`96F00&Y*{-!rVVH%6hUg}mJ5Dh-YOKM7I)Bcce2DaYszvdQ7Ys={TVyw2!^SI7Ro0~*Pjyy~kqjE0z#1oZ1bZW=<M(ihB2;blIsFN{NzFY$c0Ta?9dE@XW6|F2!HNv2b;u**nzSH`Ge{5NmOVflV16J```r<d}&4;Md{GC+ud3RxqnAtW&>^F~pQmX|p7nBw-{+0p!)GaM7HGlq1^*mo4%UNFHb6kzEsHCd>{K?xI#a<O{I}6Bhfbu~PMQQ5b!dmDZor>`z=R@n}I=W_8wQi`Yb)+>6%Df%E;bfPFh^w_4cfnFSoSm^w#V!LiQ3zLgq(UN}T!ON+l-ys&9Z#CV`u&5I;1kcPJ(O_o7`p7Z-j=KQNZ7F`5zIj3dhK=~>?6Fyfv?)^F<NuVN34tpS{z$AOt~Zoa{Eo?bj*=}ZJDz;;;lDK{)RL2x|PJy*BBs3#wGPe7^jmiI5V0gW<xOQw?5PqrQB3BwXZHij^fYbu9Ijy)#DmW^jMoFKh1yq7I%)uD$hLYRZ${ej2d7%XN>{4F{SoP_CJ&51W3HE=Q2Nk&CPPN43~zAk@9}X8hQ2Zv7I}8K|+rf*IkbE6lfWIjJgyDKiP#X`)Yj#Qi<j+(8MewV(08D+ZYia;N0KDE&B8vGsX~?1dCr9v1P9RuSzn=O56GyIU#15ZHt)P6+``xT@U0qemE`ONz7Ka;|m;$g8ZcOKIe0TZ+P2~h7AK+gP%EJe`D_ge)PT1oF_4>yZa*+x?!T~P~Px%3lJ~hZWeo=uiTj(ZyzPsmn>}$ntrYooh7xWXb*(>zgj#R;g<1wh2aRebE6QIK{QpYH?hzeNhUT)wvpKb#cv0nNSW>Zaw6m-EXpSA44pMmQa`{WRm4}&XP%XWJ9=@r!KN{GTWhCwsY{*N-W4f{qN{3L_4A$Lu)*SjI7YSRii9Pt^@6AM)HHGaljvO41pz}TorGAhm85dQl1(AkGU+tZlqZzg>xXn6$?b<(tG}8R6LJMYfRJOX{drw3NXgHMksD_56d7@@h<0doQmr_{p+5Hw4H}dnNos7|87*XTn3-6ACOX2+&f5D@grXMWAxa)_ICrWUedvsne}mU97hQhf{YQB4TFkDT<TXFKjzo)Zp4%fR^3cHJB2#i_1&y&TbjxXW-QDfVA<?#p#ChE=YqJR43a3jFh2l!RQgsitE$cu}>p;>AVI^J!zAPl6ZFz%z+7pk0C1W`B>0}En|5w*L$L59DCrv~%`YFJr-EmiOzDy_tFYVTGlz#^~hx}wblP@~x(BwBMQDSS$6=9_u!p+r(#(pg^JB1_xA=^eIoVX$}hWn)E@xr=It-c<tq1&D^M{fB=UMxwzTammLLLK;HiP1iBnmraGK9oURkcDSJo`;Uo2OTs2hG%t_<VlUBaK#{DiF9*$md}#4JNO&w+b5avdyvSV_HJplevw6-xEW9I`7_X*V)B%;jb6SJ0gba8Me-A=n=9YnL;%OthmTWJ>2-l#E+}xh>VLGs_Oz;#8!bP+WnWiT_VJLib%fge-*rfg35~b_urw$=mYzm&oJ#z7e{gXT_^8k6?cBb2H#h;%)PgFb5XAJ(p^!NUo?sD1001J_lK-$fQDA4L%*iV@t#eYN>$pd!Msky8*Uo~uv0ZUW!Sa)6o?8A5E(sOC$tcdkfiYtP{)*8>(^|P7z*GKpHv_4RE&ach(6+O7WjWX0l{t3F=hYyBXB0(E5Y_H_Vc<iBvfuXp9#$?5sZde6>>X|UicwH72%rZqUHVwEl*gy&+hlxcFzrKkbBOBfEldab-=BAfBsoj{e!&5EK7{=;?6vaI%Zt}2KWdt+4jdqq<59q1<3l+eE#nU8iY`YN2#f~?YN~b#g1NM(p8d{aqwtXQ7GQO)!=zhs)=UY{oY{5@%awntz|kguEoJxTcU_{aNn(>*%(ENuW?l789GGG@*cQa3@Q*Yhk6a?z!$Kt>Rv0_hm%Xa-w$&bylA|K}$D7uPbN+U<dqg5gI3IR3!?6_1<#M1fdLquhSYLqR``?vXZ|lH>N#M3q?HQHIoR1fJET5CaWlkGA@yB%w=|`kT=gtl3o^10-8Do(G9h1T<CJuzeFXF|4V5|hR53h@8J%fSBlz&~|&qDEZQMK1wtMHb_|F*G_l*N8tJ*D1up%A9-|8b|#=P=%ME%D&B<J-y&0^TA?K<2BAa3L%F6)cFnvs3MZ<w^YlKUmV>9=4AOWPVAWH5|Q?6kU$!Go1K(z~@70LfBxqK4&vedc!=E@P6aV6JtCuuuDYzNfB!rBK;eL$qT$rG7K`NA6PZ{{1|)+BB>k9I;B|EZhhjB_Asx*L;dyoDxbPnfs%r1^2pb<I6f3L8#hN52ib4hiWKY-HKVQ?$_>?^2TDZYRP?Uj+j_@jHv)Fm(W<!F^B;3hTVCEHNdh09x{g?)MbEZrv8G1|*W@UySNi?X0idrKkbGV95|=+36vO4BA!<LM$XOtu7(c2&l20ZvNL1*k9cwwbjD0o&(f^1|gzup`g}QCx9DlIU25Een0?PB|gs~TUtFwenBI)WnV@=Pg+A^q(rYGn%sAMr(OG_Jw+Axv2ka1TUYv=LUp#cP8ItLzWRaryj0*|U#1j~~j2-oJk;M%m>X%k`DqJjxv7lAVI#_7x2C2sXeV6`+ubIxnn-}uYTse2pXyu#4CcRl0D2n9wy91aN{lK*KF%DH|W0$xk#*EdZzUCRe2Uv5FtPH$^otBGb$<<?5`C#itrOeTpEH~uIxqFtC^^XRg=?UY9Ij%TXByveEblJWonQ;A@;CGsY3DvG%-!5zi}0yDCo<%DEKg)`=E%L2)zrQidTA49!X3Dnl_mY#O?b3sU+EprIS^25I3bFinwlU>-ffugTB&)os!Fm1g4Q!Iwf=UkbpoC;a{w*bAjHc0%MqVgtHA7d1Rm<}IA-{^q3&Am_E*nw*)1irc<lqsSY&NDrmhkzpm&<zI*tY30hjh6Fjt74z+Ef;NjMB&yc8UKgA-VsdIpXO(7ej)xMO$K015@N4*pUIW1mJGs&1(77gvo?5i1HA7cXm#L4$n9e@1h%~sm<NAPTm7iaTi`)ERB3GzyRYU}Ehsk6C^?6DCu|T%L5rHImN>Y#GBs<?mZ>r4BIdOm`ydP2q7WWraa$!|dks?+v+3ythR(ZEj;Cr8_9&ckR-cgz>a6?x407T*YuoD`Vb>|v-KYf`6x)gzG1YSsl@Ydy#*{Qu7@)9UWxYmtbtPif@Ccu{Auv$h%Whu#OWBGnSHEGkceEUI*@`&m9EIL60Lie{boo8tT(tV_X8M`(01Yc0f$u@wWq~O){Gf}v&fqHY$#}qg!>r&>w}ezNWv_qoR=HlIz%wNYFAcViL_XczbU9&KxmF%1q0jwbIO;75!Uw<WfmZt29Bhmpj>>A@fV61t#vfL3D^b$k0ooqf;w^?5M#TPFXHCV`bnjvZ>zQ^5FoV}+*-^rgMT9!Leo)wj?DhDcHjqS1Z)h6)VCdR49ie`$8LgcB0sL@Y{wV^3ufML&QDvGe=Jb?X0egJHh4wlJEN$3s{L-@+K%9>j5j)_r`~DB^+h8|YX7i-4Ic3mss!7Fx^u;w+F)fAsAm|AVDeYlbjj=n^M)*Rimc~Jp;SbNIL!js2kGtgxlYGg-m1U$B7HKnEjg3&Kcy4+5;&ga}Txw%RX~`2XWZOLtg3AN}oEivq?&KW*M`0U&aVau!kMg1cn=Y=|fm$W(m|GC5*exdFY_Zf@71pEFts>q;%1+<BY~y>^L?f|BZ7d2YtA2=~d__-pK_W5ScRg;@?7`9CJo+nJLLtuY5z7L>Q=?yxh^7-HoWKccM>wX^XMB8P#Kkn^t>OF}hAO6+%M*0X2Tw1sC<>r=;MA&vogA&1!qg8IJ?Q+ASTfys%ZM%YS3*MPi^}24XKoQjyQibBg!WUaf;Ox`o-6x=?^fc1YZ%(4`0n^D*6BfUTYT4ve7=QbPE}JgCT^p^CAWy&*>50tmdnAXZ_^FSvVg0MNdBb~rB^LT+eRU3x63KAYSBLA=67dm#KC&r=~$8M&KHJk#ibF55`x^TodXWMOOZH~I`g+#z|*^W`|m}f#x(;!>IF34jwye$UXJi26iJ)D&h_-`Ux=pp+vLAtLJKNedQ&K%suUZntYHn0chMPfwDH;MpX8@M>fVJQ^MfJQgOd;Gt$O<ZmAt`UC9b_|9MWiXgXT-6x&!vQTv~y}5psj$@ir8@&p~F;KB#<Yp1F81P6Su0iLo%qLqgO4Q^%u63Ur_Tv(>&PAlN-$fhA(d*7h3{B57Wh7jCj4wO~uwTOd)nRTJVu&P{LSrI{v6Ds8c@!77uAyij8e;D41HBDQx%|3geyqV1nun$_hX|0^G1|48Tl^Y3nVj#|v#uc-(calAgF&mjMy@9bfDKWbc-Bb8;D$=j$-8q}j2TmwB<N&imto?Bn>V=@abh-i331cal!uXpVEGX=(IqcU>t6D&C?Y+Vz@(R`~_4u9v^tc+qo6y=RnEm9{-L9@NF>s`??blcePZ|fFz$zGL)72<mz$FT5t8dyD>RH}ng&g56bQKuXhnD=<%7I;j!POFveU0na)Hd!#>9H$wA1FE(<aw-p%OX;dO<WG7Z+se_OV8ppbG(b(iJkP7XQVbWG@3#s=M@ddEsrOlMAet&Gh=G)S%cU-4baErc!xBWCjI%tCsc-MynsX^6;Qd_gmVG_HDpP5CGh<y&+2{8Z7;*CmAAT$tjDo@i+LW4*bkJjrqZL~FCrx=~yx`E#Y3@G2zRg3QcA)&dk+VehE*&{4c?-XKbN+pfJQ*4LAk==}7Rq@QE7%H+&A$!Dia*1yHgkrALPGrTZCZs@3kr0`Z6Fl4J{TQj8P%q8mY^+JloBSG+mTU1A3TEmL4XNI7_%=@DWUuKS<rX^s9gI%7!)zsKx#cxt>0(M^87Q%#>m$n&7XWZxi9ZPsZK~a&a~P*{ELj9jQx%pm$pOwo;syI1A#w3{m9pZhM#S^@hrF0B$eaJtW=~aESZ7GZEAJG8D}!oW1?!~b80q~Lui-qy-<_K)3+R6=qjh}a8s&dt;_eAFi^*Nq^2d@VPV7r+7OX%D)$t;YjvlH<L;fcL%%|&mU4p>r`t*szJsfM!nBR6rmh<x-`&z7t~VZlpZiXY7rB4mS+$<Go4cIGgfolE52h<qS=>-$GY1t(b@?cC5VvElGX8V*tcC!voN&PXHhW_`BT0(Tm+Uv9_$m;=O*<anO3>(>)#zV!YAQfa$QJ7`Rp&=%B4eyXUlPuMV|xgSKh2{be#@|50A{Jb#i!}Zo5Ty^5KrfOQKMR~sy&hq;Z7y;36o3@ET4(N?7c&_6b=I0*`e=NINEsn_PP(|#&Ed$9=^5`fzseeo%~p?l=m*f7YS0C3-Q_r{v85ZI0PP`ekC+SS_5EB?m4?EE0|WgK)2f5Qz%%AZF0wKWoxv3Keh|~$62s!M`goFUT*1gutRh>t2*46<&?*5o*wZC)4NovTlo$TZa5nW0Ed6CzdD&r;1lE)dcfh0GfBHn1G*k6j8Cu|zaphA!&*<WGe0-5pvzTu%LYnYbCDV;(Y9)VqDM{Bx5>Xarwa1_;c4M-P{(#er0t*NXC`XW5Gcd4LFdRt4)rT@yeQp$Uo4EW=hrS;slBO0lw?NmcC^uJA#-etILvhvsfEKIq#c3(B+WbPd>}Wc|1oY?KPSHEDJ|nms#;bAieo(AiqE0%zjfM{MVgs;MyiUl8E-s~vC}psnc0jLLWs@^Ol0>$VeP_IOm`Ln+@@O9ExRo4sM{e1lI&Drv|@qpIGNtYK)*GrP$QDP4fN{DkFcOJ3CYx<9$`a;Z%C6vhq6_RuJZEkrsG@#p313Z3xPwlU?8CtZYOtc%~9}Xof!--p&f{5ay>kjS-F*<O&U>?fVS))zVJIwtp`DXclLQSq;x<)(Q?{SSo{SK&rgH}gTUqf@>Nvjx$vtVVr^gFfVpznY`rbQ1h&B+G}C-8b0Tf|(Jcq45QV?IJk2nl?O=u4YBD<DHv|iinV*h-hzo7!N5$NNvrlJ<gXdBq+fgU&F$ysT5&6_gMnnT(h^u+s)h0SZ6gX?+p&z>TK9>LTUV9RvRt;uHIivN*bYXl*GelezGclJDZW(}qYp01Vp(SxTwgz?0wZ?WBI%>l{D#bg~(uC#j^PO9jN+DI`p=>{PqgUD_2iS;Du%W^uaUSfqFc3_sIZ5=(8OOBkHnn<o+y@~#Fp{m>lJqiu`F6cr2|KW>HTNu60HN8dGsaUd#*<XMp&-CCq_9LwX)n%?pCrGI5^W(9!wVOPJ2qG0!w7AY?QAra^0r~Zk5rtgM-S}pw4>)%UD@vddKe#RblL_!K%k6gVXsa6xZ#esI;z5DMGqu$>~|!`$%NumPYA*pJ;ZAipljB61|T$huDeu0Er?9z)3pi1hJi;D^6^_1M`v*pca=^Fe0x0R2`8eLs_tb^;qGlfkcdq9JCoNYO2w8^t3>usf{f7w6v4XMbr+H`4U(am0h4}Grw$&;HcgAdT^dKN3Br0SCN;XYr@^k#dy2o^+*{eak^gL)YlTwDoszfrxOV)Z`6Gj7diZWbJQbfZ6I&+I&(^{;6NNFd^z>WH5z;HcmLsAC0f>9I1M|nrG2Lq2DbvJ85y7-RCgnfoUAlOL2&v?*O$lWunHl`e@ZTW!n2s>QK4}qF1<QWL4S*K~m@aHwP5<6Wz~7a8Hkfuje>$Gf1r1HPIR9@1zJ!$Nz_CP#)5zwjC)I@Z|0k~{qbvs`V!nv(s@4<=IyFTt4p5EzNP&<&u?SUaTi61<*E7yAr?|xQ@@5602GIqk=Vo(!Tr-zxR7&yrR5;@nz|3SrNq%$MHJnR;I$H<LM=UhqBjN-i16eZ^Eh%M)x@jd!VG{fk3Mt!E$mi`)9O{fY?X#A}+Mq(`2U?1oaUYu2Q(SqZ8NhGl)`1;eG{SB<*)8$t)GHVT4^Qv|>SE8CJ){Y-;Kse9KI!|_jxV1C&_gxl-lKz)`ak9Bb>PQf=58BqOb)(zWH<2%IvM*M;~t=ZiEQl4Hg1|#lr+5%^6E(@-*;-srW{Z3wND3Z_fd`o!+D*9I%6Q=aBfGZ)gb<nnpvWQ(@WOKLhaCfEM82hy8(hq)yf8sI*sQUsHB6{m!EFj(uexY4A5H5Si*0M#S6aQ0%qgV7V-re3Cx_8Dn+>-rx_AAe?n+U)P4)gJu{?|3~bu4MVA%;F8EXOcOnN{Q0#-825j9Oij(eJ-Q!tC{g6&az)4aSGWJ#Q0xLX{Z?RYJxN=&)O0xA0qx?;=&wt{V2u7Wxc3)PB;EXsp+&P5`INMw}M3LURIHcIwC1t8oorI!!BhTw~7;}i?ZAv}C9}$!i5_Mzmp-pJ*ti<X7Afmie1-m_SiUqA%`7W3_fx<K|zJ7zF@q`0s05aGqXyhm#ru(*Qx1<j7UWDs%ryc+tnw((ds+!DzuTT~J74IZt-V}NGe~+Re<s;V@NOSwOi}2vEP1NxI!LvT0_y}H>O6lj;!2dfjpjQPYSX*JLp~wrsO?CVqH~>bTDj@bnh$-l5MvSlr1}WTtY})ip)bJdqUvc8p7umL^+!3HN066WEdBC}&S~X5GfCsw<OGvhdHa0!~DUT=NR6UyaLR0#Dx=Oq+-p0RxMpxP09eM3qRb!v$WdA@n>`NX#=0K<55kCydT7YqKG^1oEvHD2k^ohy}_%`$d)xk}u8K8Rot<9JWbtUIxteA87^1SEb1)E70e6d0C%nlTXnTFOhIgjH(_6?%Wzd=K;RSVF>wJSxpv+J}B)iagJ^#_1~&~h0j>5Rw~ZOQt`wGT--si3!f2W)YOe9$Vxqzgjo_-}g|_C3;UVNHjn+w$d$=AcqM<bo*m+@gSOO{XB;A^1!L{_Us{zoz=b0tQ-euk&PbjRT=2j?fUi%lR0)MxH_$Q6+>ZY%KW3#hVo_!X=Xw^w0Hboo$}UrjhB^*epZdV1(_Q7z6d*qg}68#I_oCYG^of{aKq;gA*-|mBBUrGYSa`jr15|{S7u^=@^^{`pZE@qH2(57A?QH&y(R?SI}oi;LdtZ2MMAW|85#BcxVkQEs@6Yx+B(bcOe!+eb3Q4g&Hld^S5RylP9q`cFDB@z=dRsY2|MxbL_EhH_|(hn?ulkv&<w?Z4E8O+^7P<o8|qa0lc4G(zmYQyjMdz5)5v8?8;QyOa5*$%v^Tc9hV#j7ZJWw;I95=)_a|-S4hWJ@M>%K{?+yP-Wpg8Ewy*L2w{TbFr`Pfe8I^=J6h=wD|BKeIZ8uJs7#K>9il>IiwsMDS4uSzz)egcO4tPKuOC76_~)R8MjB0?t?1=k%pA3)xLKSd0OuYP$~!h9`XrsshkDraqm~H5k?nS<V$sx>tx)XcOW!W<M7A-o1OBKFQ0RlAk$oUc>{kO-D;kH@P}NHxd-P%bSFdpD0^D;=&o*it{{Bmu@k5t6EkN(tWfa2h64>n3lN3n^xq#*D%yOO+9|2@lWZX%Xe@ac=Mx77)PzwKOfpF<{(u~taR`X}(Vps&oq(yV6InGs$5Nxowwh|3TyJ}IFARMlX4h{hoedr85fKk%rN5_e6`(qq5`YVEjlN>qtnT#3{wmDJ$yN4k3Ej&N37F~L6BXD#6{{HG$`_j{E1~P%3YfinAGxnr~Vt?4U9SmaP#V;=zf|ZGT;u#nR%WOjT;{10SQVi}b6`Mqv%5EB!gB=3H*;pV<CCg-XTuR=>#j_TY)J}8;CtPswm}bC1mZAJOt@$S3-$7jo&)Z20);r0MG}_Pt^fQ#@ge8<&FbMS9mdDFqd60MNNecpJu0uDaatnj*pG`<tDWxa^QMNAxIg>f!W24ED*-nBkH2wT_{6dnyta&1fg5^O}tBblGJB^(Unn!7om(uvMJmrE-fa{CvyO`%vfhrBIbXa+xakBz6u0<QUw+M4xEh2<Jd9Bem5Ei(n#-3se8}*i&jueUzeLUK2aJ|6C3eixw#LwkrKhaAUkJTqJReeS9bWYsMC`n)_r-LSVNPsUen?3!y-=#`s;xxn)YZ*9LAlRCUBFGJzZa3?+ffDGxc>^8T<&{w?+aC`WjMoi?j5A4ezJs)JpKRqr1Nz;>7DZzbEk()xDLd6fE&UsQYvhjC2fMV_m_)CV<N|D<c({=_(XNNtKi!d70`2uQ1>qLZkK|aUdSd65&j|2+SN1q`UQj?}Ez7db5f=R0X6)|bTG_z|5+Amfv{P=X0T+AYbD4=tPA(jKu@2t-bWQoRz?GR&ZQhMkwDayeD~h&}V1<d)3K*ti^-L^nx2fvQ&;;@@y7fxwsK8&v{6DQmgM4(eIFq2hbLM&v4-{ABD5_LjksI*eawgRW-WpFq267iV2RVXsnVuUcf!UbDS=@(!V(ySkSOQYV=!z>|i>KWhOUT}xWas1-c1N^<3q$IJ1N1>TplTF`@J}joA1m+E_N)gLZja~bfZPDP2JBw|#!aoO{o!&Xd}r(dM^*K#iMPf5+<@nLXNYmAs_YNyU59E!w+x7;<M*?$8{`{09bZrrBaLU6_UrVlJ?1Jx{)35OipEcrjaFn*ZzWlQY2nEMQ(D*+dIZ}}#;=ka+;f`#U5P{P@5G!3*h)k`b}^t|l(x#T%`t;U;6YD<mglUg^BYe_!!<a6^U7704C0V}yvYtrj)0f{Ow`aQdK&(Zm__uqb=y<J(Q-RTG8AF4c`UtwX3efBX+%*m(XHL2%Y~d=I6GGMO&@H)8@g}tDS#%R(m&`a7rN$11gp<=`s`x3V7#IG1>^$H`OfkpvuttbU-vQ?my-wMojIlP67%W=8jw+kI!9-dSYCvb3^8}yW*-7Pif0NO)5#MQKc}SPunRd=xKP4XS`vz6Aw@4E<^S!rd>N*nPXu_t%nri!D%ZYQUKmyrQ`p4531zgfuz>Eh^)i_`RLLrvZt$?BWv*a8MiA|i>IY}bBaA6luse^JUpxu-xjvm;5$0h+zBEDR1DUdM7Rf}Yp`e1U%OtXIk>3Wg+ly2(5dm4IbLrl)N|G>Nr`~8tPU16m!j}C34Oww&aFQ5C51#Rm_Yf;no`#g9NbZ?Hb`wV;&hSG$Ui8zb1i<h%b|JL#WF+_0C9e3K$OhGp2fog$lj835XkF5h-ncU@kN<f7wZ8Cy4k)sXXbuwLlIZR|1hW!(^HZwOd_R4eT`f^ka=aXa%=t}smb>+kO<JO~we=j%HxEaeekaMj<Oorcj4X99Te=-3KQRKCw0dp_@jM^|T{`e1WwwPEdVZ9lNqjxeH2GdT0U7Y0oFPbyfmj+UiuH{G$`aI0a?^qx0MF9hojPVy4zfoZPHbOmb#TJu!V=$Sux{{Dr;{uX+#3=hi&){_`O)#TIJW2QQyX1Fe@v8QyeIK;vp$EY{)Dmg0sII}LQe^<<2&?GHw5tLe$7l-(WzEE-dn0Txvt(xEoge%&(CiEuBTk^G}|1IeMdm71SO1acaIj)5lVb;jl^({lDe~UMg;dpj%e?RvFJ%oAX%rE9hvprcN+La2)G{o(BYfp(E{m5{d(yG^QaNF<5{{3*5k&Yl@TE7;Ss>X?99~wzRjIUmuS7a0S~OV>R1%@mXOckE0?}N8Pf2LHSsgyXNILmla!v4oKAGV5Wds;^W9K&3VUUbf^3kJ3ZQrs%RKa|1D5a0{Ygwi3l!9)Aju_il`KnV(@P^0HA!-I-C5e4)&Monq+mjCP=jEwzJ1BfrEuAC&SnYsr5O>ELN1;voHX1##d5f14SV;Fj1jAE5O+L=)1OsH0fdWUr>6(trhZZsBJ14E9Gj*|6xl@RWosYKvcxl+5I$D4E+<Sq<o@^wsa;YC#c5%Pd!%Z<UbccH3C3P4lgZluN(IZ$lbTTYlNQOx)gQ&ENg+DR5gdcul12&xD6M`{F4OBnKjEI;@vJ@l?9OEYN#6*EgoR3FS2SWc39D59nfDsh7B5&X!vM`L-qIV;{hHzw;B5{Tw=yMQf!4rw?(8;S%u$1y5A482qw*n(^h>4GFsS)(TRYO}aO?TAU`l#PrT|kKR47My)@=$yv1Z`c(~=lumcv{<6})rgL2z+<&t5Cftb9~^=$XGq<3f~%<$^G|EGTP3>d3ZJcuRo3J}5R;%->)QvUY6wIk@ikC3Vx9zO>5~;#0YKBJ<`@JI!JJ(5$n=so6$&LL55=OCH^(3x`Nfj+6gN_B&p}c1e|`N{-F=2RA<FN2#=Yjid`B5PTt-HgQ&&&&$8CDYaPGrXsA|6)@q!ydEKbc&ktv#&Y1omUuDiX#}Zj{AeggjGw`$Pj`!1W;MhCxtPYTG%42*BZ0?7qHUlDJnOB+qPe??fPXVq(<EkGQgc(QxDS%Ni)i-deX2K=(#nGbrs?ZETFfI&Du)JOF7W%5K+d0E3WrgRo-{Hr@Ti$3e)eYl|B=j|7)U(oJ@5L+?gR<k5HrTcHnQqoiYretXJacccb9@m`(<*fT&ek9uzFwy_}|aYC;0F`WK4?sqxk$hQ~jdnlx@I;HH`pqeNh_STx$Fs$ql;!tGl7mOhPF|s70u-YEy!|T?4Q*vnYg4R+iO+w9QopA6dl=n0A7cYD2sN4tZTpO7rd;twS^(?qksM$&|3%jF(CTr|hdVp-N~pDX~PufEQT9^J%Ol*1}C`u8_x&#2X#)rB+`Y3qb$}(LHP333(S2_Y4$1=sN=y=dl(Mrn!2833hx2Qp~KdkG#Ay)3}Czc3p|_zOBkA?(?C<dF8kk)SbJ+v&gPH*{h~C`bv;cG9KJEjTcL!iY`4G;IM_pQWlO9A=PA&vgfryfbVCT4}CILHB6E1*_l>8Gjz2Zhv~%^p0lM@9tfcxssfzK88l7ghCuQS)`<+zA9{ov9ijoc8cQ*v4jTwb3boW%b0VC|W{yim>z<U^AwUqn3{D;MVzvtu=h^_UU+2aQQ*T9U5dCe%qbK4!YG5Zy4FQSHDys5}e!rAUb}xY;Y5@L}lzVV@48{r4V5Lw3sPDO4YO7qVo~{zjPrsMKP!h|8G@_?9Xwt=`3;5r7H4KYJLIaox1h|z0s{FqJh6(UxpGc-e|BoqfAKGZ~!)U5Ga7$$LVPxs+RyR3!;>Q1c^;(7sqsezVl4x2jU^&3p$I;aPs!sF`n*`jHUyJBWF~=h{f|^eAhX`hTa=6RsT;bfNzN4h0y_V4d=LEuoHFk_sie*JN8HAHYya~@l^AJLFs+tcvbqt)=WVF57?)iG0ffnXF3qWB8Tq;-W&JE{H3Hje)nZ<13nH~Pxdr+l%up2+}FoKIF#=aG~NcH4$t3AzIrMr5`aEW=s92@|<$7z?}^kUd1C}G(IIHVmYyZVysqf-h&$I*P_3S;vV3&v06+j)SLGjpWE3#ApbOgH*B?u_7A3)T6Wg)%kq0E%sO(}>u2&^+lz1DBXlaPxB1p1AkDTGaexAxdnzBF1&3jjMY73@$=Cx|RwW4xi<4?o{*CTxvuO{g$Wl1I^xV8ZBFh>ui6BJfk)<Ao$Wpr#bfQv0SxiHo=_}<kc}{!VGYdRT*@ox4V;+qqz27o$nQ5{<$6=SpUr0;)do3i>!+z=E}T?aN47=|A_aU?^5P(!2&d-ncQ{&-0tv$Tg_BLv}ZlZdp~ba5q2`ZEpvj=)D$cSXYa!zEX8kMGp~&;FekJKP))xeye6bat@h!Y2d^HKhgADBp<toUIlH{h?f+HBWDvaR9w<CU2kyT1r&{Wfd2J-URDCxwTcP)#T>Lg8K!_YI#Nse7@zF4p*wzi87Ael~G?0>%^H>LEfo`Z=H6TbjRXrRl%phcylyiv_lYwL8$`+=+$vpk&Zgc8H@pFmiG+iE^veu_$T)Jh^95^4}lou9oU1~z%t}Z$yf^BX`hRgYosc9y$L=!&x;zBAv2>fC9gq9+wUcrDb{D-ifnp_%M$asN`!rq#GG6&NT3k-4sq3FMG3rO<yUo`jV-!-OCbAO#pD_iL8L=@EXPk;^K-gm8m;YpO+=Gii2a6+EKO7aCgdByMxiA8fnf!pwz&^??$n)&c=EYo3m59n&OcP%)I)fa!?P7&lb%ezVg{^U^^&$&xhE@$h#w=mELG~C{x;!x6umaeR|jzXtB+v??x$UGnTbXDv?HFY=Mvwc{|HZ+kE<Lu<+gW$1rkU5JbWUFzJ$P7}BT-72OVOb*_<*RdP@*tjUo291V-0{DxK1_{}6wWz#Stu<(r2?S813rXz2w9xpjgp)wZ~t^C1cbC)Y%$C9*WMDjWscL^!CoWsI+7X3Pp41|L7|%~oC+<ctm$`nh8S#xz&Djvkp<zxjYjfNWtiaoz7NcP!arLwKRr*WTKe-_v;u4^!@o0}%JIbs`h;o?>Pc+g_z2CTa7SKc(z^4CH}ALv4=`QqYL&kmmDnbvws`Ti^3-dfFo3)-obAiH_;eTc@+!IXnBYQS+df|Y#)cyvlViMTjTrh7APhC=)19;Q-^NRu?35hu2UE@+^i_&q>Wy@Zj8O{Jx^_$^F|_Q1S=-w#*n?^Xx+Yu~pqSa5-^z^$G_OSrQ><5B_hch~w^swU^yK<MMM_)NR=T`9=29z@hR=r1l<S(NDKkWrTPCV|#K{V(pt~qPD-%$v`SThKz(M9h8@TfM)5SJ*;(C&``x$gW5hv*c0(P5I5vxN%nGEXDaAEM&Q#rZQNjAUI$QU2W-%psAa3%V<uXA3oe}B59$rUz;PR}Ax(2zts<r+>6dN&=ch~Ow<{1&jltpCMU!2u^yP)EU%t_<i<o8lt0U#u1=aN~}45E{N8kIruuDMDLV;aRXg;JlyiD9@aR);gNIR!2ZbS9c$Ux9|O&aunqCbB7Np+hF_6n+8XWWJmrnInvh=&T$&k=KM!%QE6ZLcJG<2W<FRfS1*W)Z#V0BD<yrjh&Ap{mB9v=&LJJq9)ZuV7M$LJ*|lXzGcyryPyoD4NlXZf&&r5O${C>>R+|TezZM6J4UEwxki#`{3_3+-g8$Gt4q+;$ji|sbx}JZrv+#O84Cn|x31RBV%1tg4gk;5MrDqgi+Dgv1R?0Ls-8s_DV<l6?7fd|-3_E~#Tu_*SITD2-Fnq$#pt)h14OUG?>1jc3{Paj6Q*t8@ERBu+<3(|FsOHJXK!JxLlg=5Y{@9NQ>;KJF&Zq=&7N7oaQnUO#*{FcD7UBy9V(JgmsX4)ovT2n6z}yx(1U_#@3#`U>bK#~b(=U{&v+`!vV%G|cNz3_n)W|Q_z^=n)V5v68Fh^y)2BfU+2iZou?3Yq+|0VHyD7z-zds`xryPEaR%u;AuvuaY+NxUD#0wH!^{rr)z>kGWz#9N6lCe3&pY^P99D86nLD1Jx|%^xX;k^;KlF)NP!DHj2Q2M9;TKgS+j*QzCjM@<q0b0@jV1E!~ao*kQjmCX>D5O=x|fp@Xvzt>~oBMlvS*)LbK-e5{RFO#N0LODKUcO-NMAey?Olr2PH$&!dnyM6CqY1g}-0yb3+&y<b%AdNuY;A6dRyMMudY7mVB<-6=4)#^{BU9pinW41{@3*eH?`4|%%py%!YI0Zd7>=1&eEKt~~;v%y?JDi$)1iY>Bqh~G~LVTnl-riF()pL@WMSyls-&OYrX0_FR_><0T3ZV4UnR4P8y_;{;qF~2QU`NS#-%0cni@Y|*ANw>QQtBtONa%yO@DcLGmjX7^PpgzEbu{t+NgCRYjeCho!Y+7PBB7{3k?5>M+;u29e}ZN7RmP2o!JW;}_${~#E0g&_YdqmB=t>}Rkky<Ol(IPjL&wM-q}Jt~Je)CSU3luN+x#v};~0At0*&r~v?4<_kwEllGQGDuiZVfL5jX<N^0>sP^?0ctwqH%6(XCd(>UJ*Ld_SKZSU<m&v57CmK{U2&I-msy0Th+6)*-Ymx%}4I!E_7N)62HI*CFEimKPZ4k>7o|q?eIaf$(L!Zgy`gjHBQ`Vt#~vawm(yB$}fuN(1*Iz9&vS=vHM;#{7N-Q-q?pKxuM|$&QZ){7srP%$`ru4Z>2Zn;dqIH2nNOHIezS3tJr9#Txfsu2}hMwwWqR0?O^S^L}gha)NaBpudT{XgAZY^hPu5(-U$N8fH=hxAHg+GJm9Tp-<~r)NwZ_(5sJGkbShQ75W;w!H8k+E0sa=o6MX6BhQ3-DSN<<;uX`?H&93M9~R9`hV0)Ow3DFV&1aTz*?1w0M`4<HlDwza<r87D1C5p?0fW#~8ppc~9$}o5&Knpo!V|i++6}RcU_))I0SI5I?NPEG>dLJ&dXF;KjdH%hRbNOKX^E5H%t5eEleh!nPAG*xF%xE)$k=pAM`0rT095O^zi*iq2}PTxk@pNb?p^-kZgS+j)oiI*S&*lL8pEqmdHHG_IZkCP26FzVIdYIJbS4<(p*Agd0BD0Z`V`FfC>iym&}wx;#Q^?Aw*rp)U@8_9baxY`y#Cr#L0asV9b<<Jns_9@4-B%GNqu8h$R)oLCpD!wQ$z$zQmI|eCAXKaxpQ|=^*t>HEDr_SFq1@6qt!n))kP7JOHkEU>N68?6EsxyoePYqENK@}q9=mA%2Yl$GY8`d0<5H!nsANR5qJ)%Jn-Gksd6b%|C*7ef<M8$j_1xN37N@0qs|E_;Oox$3LbXQ6}b9|P`A=Pd=?B?aP9Xj1b;q={3bARO}h{Z2&8=;vxONDpi6MH+f#YLB*R!~I3YNdXT3X|8X<3=`+#dbge`qnc(I>SHF(WqeXSVJ=hOz!_8-U6b1R9KZDukZ;`G?m{*U<T42e#{=p0aI4s8)Og(RFXu3~}gCfXf(ZbFb_28663TxMp5;g|?F7QCj14CHyvkjYcA7Dd0+o!O~qF_;CfCw6qbX_P8Hv%2Gqz7XuU&hMu<N}1nz+f=3SwSK`6-p##5Vj3kCU_iRfIs~!!#@`@L!y-2lJDJsgvf@UQT@c77WyRs{ZDfNBzc>eG_As@yDmsVl%m&RV_-VDio3QeDrbiSH8hc3wi$`FB#<PT2{yXghg;K$caCNBih6CM`fHELfn(FwKa?x@r;LhqRs>@^M0pgHKo90XNIk(4s+0qG;ag%D*Or=Za*K9;GWf!a;u(1UsFgw5i+U3z2Z?+2y@66=2Zu;>FX;OYlvO9$A_RjY#6$C*=q^>b7(qKqxiXb<`o_AA5`zBx*418`Wv>)pIDCXCU=-sVZT>{Ofs}8qMGjqBU!NEsOP~;7qPY(4ZOsuH}iNIRGCj$*{3`n4R!+DCOUku}){Ukg@zu+O#Yp6-2qwNI5&6OLRA1H1RZFOM`fw<3o<s<dqHy~_ob6GNb|CKU%>C7PQ7#HoA+Uyp5U5Awry+ION7r@tJoXH-y+yY_r9kV?kDN)5R6Q}wMm(qy9CQI4$P@Zj@D4vgSnPng-Uyh*+u&9JEd2aBT5FT6Iae6YhtS7JkJ7UW1?1ph|!hxA6M;%r*Ilu;m;A3J%l$hyYfQH9*bo@ozo1ia!SEPcp8@)9cEdYqFHDJv&g2t89r!Egu<MgYX4eV?v*UXp0{>XM#BZL=6QpPsV6w7CAQRtcw4|PVjL0Tj8`=O@^yc>?FzN5(e(2;sg?Ghp+-Sa>{N7b{uV>E~d6Dp-Qgn%aDsYeHey(Y?IS7lr{?*~K-dczwOd0nRDO}s}8K?cZ89BDh+kvqa0OE-T-e&(TgnbzD*8CVsO8ax=QYtYuAx9$lS|8g05N;Pt>vhbC9!Mk7w&Bh#AK_$|5{DG6#&^8W~p!Qu$3=h<M+%Dj1KMB#iam*~4PhhfDiq}0f^BO>s!bKIH%Igh_S@=N6eO><6p4?Y&J<mHlzim2nz7ZiQ4$e2QN=-7I)Q5Jc_7ayHce9}?w4*<sjs8wEjYV=SR|K}Y=|%a?za~hTqbK$fWC<<`)i*$NK7(Gzm4J`$APsS&^Udh+_rtw*i9HAe<j@!C>3R31E~Y$bD?3A{LunY>i%t<CdnwL+(E@q6P4C001TV4^4{UGcy$#&=3X>gsqbfV$#O;cHYY&1?z?27O&k`10l#Q)s9wvf81tr`Pb97a7@c8e$7=IDldh;vKI9O+Q#u)D4`C$nx1hWlMo13e{=%1@LO<HK;edz4``>yNs9>_4HNG?R0VzWsxFj4mdwb1(8SyC&H7rLn{gSc603>Az|?OJ@Nc*?(`n;5p{{1gkv7G*UYw{zEs9+=yql`f+f9ww)e9r|+h+LSHX7GtCdVl`p;TXLnXUyR3Tk6kHomsMw0s1J_`8*5ZJ##Nq(bi;m$S6<|AL!(Gl5!8U#RU6Y@^VVA{S8t3`d3K$$%Zv5csr<Nz+o(nqmP?)()+a>j9uX}UbT%k{Doa<Sg8<`?t2#(P7Z78bu}>a(@K3>j?dd%GGQ=Yr+BxE<_Ps)HCi<^ElR0H&*fBV;{2yjh`DacctmU<jc-?GXe>^G)^0%G#-?WDR4Nb?Eb;)hKoHsmP{8?_^Z2{yX9sV#J=GAocn@|TttDC6utGl0rD{GeaJHSJKU4sP}>JBV?#NtfB1DoBw0_Ij@b)Xh&wD2G_YDS&IdZFkE<5Mkz{pBmJ3baWICLtU!<yn(@Z-Fl1s{QIzX~xG${g|^J!Fj6i+M(^<*}nkm_ZCzp#O5!5t;}SBMQAAvv5L6Kk725q5^-Vcgt#TCVdp>FSm7LfcX=Ed02oEkZKqz{J(4=hYW8`OA?1muwH{9)#v9<Ekb^X(#*Yo}ljmT=9*C~@_iHv-$25AZy!*dV6G%N&%5F^w&e96s)d3PaS-4;Az++->R`&zE$yYH#2X&#pfuEl;bm4I0=#Dg4;?L3QLw6Z5>~yN%O3XKtdkZ<)S4l5wUy{hTJGQVUWBriLEG~v6BJ=X@e0_E?q*G_Q!fz%C=Zh=a#``svL<?z=_(|Epa8#`OxT2@vBNXUygFp~pc!Q3m6?J$xECiQxS-CQ)iirTxF%mQoI@peO=S0Grx{EXS8$7(@VM*WZ@_SbbB|&xboN{!(aML}Hul?qXMSwmz>GL{%e}!ajqU3^{q%pksiU0zKT2pV~AH}PLp+Td;Ta*VBPC#aTF+%YxNAqjS1gy?qY5{05=XP`lb>H@QG!`CfLtBV;K)-DJhoeydn#F}`nIlbwPb})RppcBc#%qLQ9r^HbbO~QFp@`y?zH?fyPY*RmWxN1J6~TTKILGMZly>q9`@Ary2zI<_$+gnJf6X%@V+*8~TBxWz2QB_6{oiqv(1keAdHf^>?D%kLF8YH5vzC~a#udf`R4k`^2~ar#%zmPsIwBWWb*&M)bKqy08(3MXXd}kp(b;nEytJN0yEjy=dP!aNxBSwkg58DS#~8y!4>jDfp9pt|1gDEnxwe&jz=L1ph*#aZfHhqtm!lorJLud`DZSEbs^rzis|M`l9h)n7p~XwXE!$NVzP(@+0Q;fLRD}F}VUHF#eSEix)8P%~n4;X(yM+ZCXdF+NxC%K8?%d3=+g$QMeYDFT&SY*jSMZGl6&D?@cg?{N{(e;_63;zE_YhjEla~QZ!}ZZAIcfQ;;+vWB)>1Bz7VZg%Tk4t+iZwCt^VcHu%;T}gV4k<M!IifVCSTED;nC2)4_}6m5%#!QLu;2=R{I&+Vx9FG_>LFNi{9@E=}@(xC$y?8xAnr-;I3mU98woT5dQ75Y>HmVBns7sah+=+@Z2=970Y4RxJop8+vcII5z_cKP8n#C*a}T?4t4gvN*zv>DXPwpujvV7Gts21iF~zX)^1>kUCT(aC7iRCcFi%!G|Eo&16J9yB@n3icyusTq5T>5KIlLfeujr{aAbE}-IBbhow44?;pGZWDxShNRF<{4-(F4c$6p_{G9oHNw1+gcs~F}q%N4`GBt|3l_tL;o`x3Y^X7Lyi&65CNW!ViIRN3IaLG_rx-5NQcc7lx)i8~X{l0Jvf@kK>tv4|1>0+G3~Je1R?slrxqV|-T&Vkb@{OU&1Juu-m8?kvYmc<;~{o+Nj1j}&)kH3K|no)8P`4uy<Lb~G;-tkzknc>=pL;Oa0N6bCJyjT;7nFA?{&^#yl(RR5uKXUBoGEzgD>B{qj&+TUNSw04Rb8bY)-9DL|+Kb!SeJ#Gl=ohpL+L{K}2dU1^hkEnQ^#t!(V!@&-~?&V_7;!jlE06p{=X(|KA%q&N{jk~~Zhsf`sC@y(DBp@s=#Ug?zqlWxQdr>7Wx}a`%+S}(#4Y-o?UDD!4NUnX+UwhW!(Hr+bX_%oHpd;A?j~>h)YiT`DVyh~M>UbDK`2on_aGZ>`msI8q)O~1XRAc8%qs?No&eEO_p5=p|S?|Vj7w6mPfe8H|IRyYGoqdnKVjKLh={2|8TU;yve+S3xl=q2aVR6#`-1fWum|~C`q8|cpSi}sph~1a10OM*!{=Cp8<v2k;nIvXT`sRskln>mPz6Vj}pHCd+f*Tizw>`<zxahDp?2T-up9mNZ9?UcJ_xh*MqHURT3qlI(@Ayh98u5uHUVQKe(dNuxJJW@F>e-NIe=<EpiAWlr5+#z~b!uu?BRdN}GhDDSeTiQ3_Q<B~0&c=W9>d=FGisi3;G<3<7u*6dX0Zsw(`e*<uO@0ZVvaI12XNFFE?HRfhFYQ&=W$QTJ>^L8Ty``wOa~o7+&O`|9EBGT8hXtq00@8wWZhIiRD&OM&DX5#+=We%^ZLi_lw8-@snPacO2v@b-iBTp?GYi<uH3LheRi%NGBtLVq)@Xp%{F%6cYZN?z9UL+dKcwfe4H|%Bw;G<D=+A_MFOv`>!IDhW?xYZ$nbMk)uNfTlSMxiOWo67L2x0^1!BS8iq0Fjhg2-}_{c|`Lp+K?rXc1!vqloq-g-YWS>h0tVD_|7q3oja28=Z;nb9k_#3Z!Jx?d{x^8WhO;$zke>*pv03chSjVB~o%W%nh8x06U=`9*rMtrG!GzSqrNzmQNOG97{;PgZm<ZUDD=8!8RG$^4+xQu|X>>BnqPN59|5T-5dB+&<_G&-;`F4=ohj9}#kV@?L8}7CHjyAIy=@8l9@cqHmBO^zEeI^)C!~H0CRKKjcQ#f`u0(`Gva2`j&K!(AD`xHo5Yx=4+sxsu~UG&D0(2^N?BVULvHVq{zle+&BzCtQw7?v6$i^5gUF6L6>Ku`BA`N059Qh-^$8y236V;GpRi%Drd-BBPA^(RA`JZgFBn~I|q089-lY6ar!~Rmr2YT;$5TWf<=1Ox&sLvM_*UX#zLG%Q^7qb(gN#Vy!QhxY7Rm!^mfDtdpZ`rPFMZNq%;ppZLQk9{QyLnlmYD$M9Tc>e+oNLU6%(GE6YN9VbJ^(Czkv#{3&mG#p<MDC1}V6^cLe9z(+5o<3q~9;09<&av`PD=?XjTcB9$B%-JSSphw_Pb8h+gPs5)wEEgCT7BFeA`cx{Yqwz*QD^Qw>dG{u%YtLsH*YP78r?@q<1~Z%?Dz>bCuRHSK7GJw54P{j+r&RehjN!m*hKR{>1OV?YR^sn;<C>KxL`vXZ(HC0chv^5#%#6ou(Ez{Wl|`TGqunfYC@a;Z)F@w)Q#CmYAQWkQ=EnfH#E&1A8K2%qh<Ke|jT_AnPn*uezn=xaBG|YhC_>D<rALh_X+K0@y?rKK>0=a>k#bwvkmw0LIzx09yFUU$aB#CzU7iV#vmRELh~}258G-{>JtmGczZeCxVLLqIbZZFrNijufAP`D7)rV727aaqv)XABlhFz|HOPY>11M4M&v5ytbLuiF)Mpm(g^&{N!HCf6UH|PKkSiXI1C{h_U;E`@n!<k1cxJ47UY0{mO`H7GgvU+7#*w67e14J2O`aXH&f@XGBiLEnDirZMqg*0mOa2%{~t>a3*oDdYy_`l~$d4-1}L!HSnA!4GWJ%8=g46gL7b%)n78zj_!i~+JYj_9s!H4KpqUj-nO@N{~iA!&+U^1UE)yK?VwP+g;WkozRzrSLPA1`%xcpp(bK@?d$6Z|XV3I?%z60-*{tv5`g_O!^r6hB?S_s&e1Z?wdb`7r3*iR!<dV9dWKOc^bS6p=MQxN0RRU6v=p##FGzRWfe0+POiC!r$bXr#eVAu7*5S6IKE*9YTk@eVFRF4>a}Vy8T^(t^T##N=LBa-NkJ~GC~pQd2Zr4kEwTir4gGhv;GrfhhisE#?DGRBpm`cRehCq(;sYZSK2`8J#{tm-pG6EFT+?|jOa$?QI=8d9BER;DLDv&)1%FSYexP_3u%@+so50KRr*_%XxbPcTCB!bkI%Vccj9}334zgmIG<ZtyHTUC|&sO`jUiW3a7tRA~{n8CoovJ}$0FzUdG`RN9o2s@QSP=k=<9NLUj1orFI;QR>?$5gThl|AR&n9MD-}Cq&4(!}F1v`0MLER9W2<$UkWrbeCHka02Jd+H5W})uwv31}=iB7OzK3tU9`SEdjcc6&&J+^YVc5hj0gG&hhz(TYP=wl!?1CD-0(bsdNXD^$s-My5a_zi-Ri0_9?VC>Wrvz-!Zy3K+Ky}F1~s0#yGzJv=-AbGq_<FH3EWh^(0%whQ?laZWcs7(HtdU5u8(BPA^)S#ID0$=)^zRT*5wIaekDV0NtB5QhZYghkboo>yt>rcb?hbK<@m`d+m3KM_r!D`aMi=csO<DN*tQGRBSlX>50aT#oK_S^8W>Y)fo{#6?*Gu-~&$v}*Er7<%#P^8ihIA4yo?0mp28XJnZ=D2dTaGW*RC{yA|!c?i|T_>^XS{~xcozbz7eR&Czyp!N`#3z!otH^D&_V0MPA$rg7E1|l4W?#e*>Y3}1%^Ioxx3$?p-oVp(!(RO7-)3n>jjRGR^mnv6%H5|h0OYumo*(Xyho{`}s5R{Csw9|gqn9uDoULEK%vS<(#%wme8+bG6a9vkeDuVfeP?Xq-kxh%IR-+u>u%JTvjIkVZ9$jf;$4Pa8kF>zCYdw<GS85@Cu1QO$SJixG%W`SpU_@&`N?{_L(NI6CF9(^H*vgKb%NXFV(uGfcEHosy3HVPHkk+roRR7NF6=zCj{4YjUJrFb0Kf(^nvlKvi78Q05%mk9J2gthek4tIK@g|XY@+3j8(b$S5?LSilW1^TMiT^jnB7VtHv`=*i3_f&_p$=HgrZz;9n|vDYu-5(1bOgq{mXF}ENB%il85<X>Mn62ER2W|-F(e5B{3PFu05S@^Dv5L*)Tum)NWZGD0@0O1wtBv1XWbM4C306^+4r%N8F&I(!&GgA((KKQ?=!eh5t%Ha8)`q7?>X-QY;xf%<_@&m3eVbcd;17-W|anSe<LAQk@Kla)MamscGu2MPc1Ubs&Yr0y^4|@DTfp-FSz_(Q`ihKl7VRBn*FN<wE?!aTo{P11U9+0%$IOJ323qWqF(99cl1?STYvR1u0lLEd<ln4-ov{8p&(H$RNwl)Xtt3^XV@~EV=HVRPwPGVmJbv+eqEx^gIdmcg2<<v+t4fF<yD2R)Hm|Zz;VyrmuWizp90qHGS~}fckAmzh@Q$M9N);t-a?1r#ouy2Z=CuVS7#e9BG8@Lt=76M$%2T>`za&Qp@j<+F~#s=DS^Y#%N&969&dvZ-WCZ+z%(9WP6I{1B9_iIUYlUEwyt>~{q1&Gc{)@=yNR|~c`Dr%ULhUyoR)J+HeVwg^=5y*FuH2+47id%kpanXJAV;daFV=X<Lwk{u{vdo;*_ocd2;A^U69QRG~1|t%>qtm0=#qQ?xEikZ|}ZFUqjk&3e(s+X1`oj`#@Z%%M)820WlO1A<M}3@!)ge(p^^x(f&bTaj#asr8F-0{dT~p61O@IV#*XN+f~HmY8fiflgh%KaT^l$Sq;<mNfKUP!=qUUu)L18^xn*2w!<}A6f}zR!F!sGSul=QcSH=6&OqQ}o`XG~m%2`mZGoKw3Mc^tvw4(d&c!bPmp63NjNP*>DB=9|VGp#<3puN&iNZwC%2F{Szi-l5NAEBIF0@^l0R=xmXLH+hC<Em&F5I`$8qYPhAtDn%<+BJA`E>~JG9?;jUwb2XQgx+LYEzFeO146+35DmEZAg9*Xn>ZF=s+j+eh~J3&)p>(Gdf|4_@Th_6ksV^ZhMxW%1&;oBp4GJXt4|#PFQl9)x@ba5X?2`!*h8fTt<pQRv<g{0gUKh@{_#9CCnnlTgIt1aj_RITW>TvI#TKumQZpPz7R<wYn~KWa?a$A&;?tVI$rdA4uRbUBWdnfyJ8BN4bmq{Jjfylez@paHOQ({3sEQrb4U3{gaJho@LE8Y-&_m|ow2r8u?-nKO8^Gp-9RijGm;~w41=_HkwyL~e<!{|CLVNvw0Yp1b+`GW&6J_kfNohb${oW>XvZ(KnqQAMy!#_Hrmt1Ew>b*n<a>u0q{q7?(g<i+*K4Xr+xC~Hc?g{pLdQ&;jZefl2Tzg}hGj3+_53NVn$5nZjS~uyG->CyeGwNSByf0qwQ1?GP1sW`bpv8YF2Zr*g~pr$NNd@ZcJ-J8_@EqPf-P%cU-%P8O(-fqrlnjYzFs9QWX#*i>a&Mh{d5X)K>-e=wfo_4-0~ExL;VVBu{i5_k+lV>(_!Uyl-+#uE@>+@dBM{1V~#59h;6-!5T49MeOX6V{ylZ5)#&N_lQR=HDv#`>c>;hRm=Fm*kM0Q`qt932f2qIR)ps1#u@T(h!=0DDE8gktdKbHYD@U`I)GA#8^g|vCTmu@;s<h)a@RkaKAih^U#ytVm0t71K)FFzQdf8#8FyWdWiNiJsix4BwIi_<vx&st4hc#xO2NFQC`McnFM~KKxew`qQpOFF&&M(nH7Ce-$H#Xaod<g5xAfM7~SZe*?cIFXk<=BJ921(bsuP!2No66`H28#%mxeB+<Q&O49z%WizJvHF(hSi;+=oM4;@dqPhL>(B`?Tnm|SsVLcIO3{0_1+5{hFp|<*4l&$870O$0F@7TW00=%B85|Q>WY6z(6>KjceE0a=UUS=bqo0X8~cOk1?iwg1BFa4<6YBze>xwS8vTc#*=WT1IrZ9h;1tHJ9zm?1GGAEwr}^a29m%RKxV^2nU$@#($o0zJ@m36C-?_(0z^Z=S32U?LsvLlFvfK^FKrV5bITRc*S!PQJ^uP>byN6lvj`dZQ7WIDVPx10AN*m)`zh`&Rm}&WhOAKs?I1ZDr3i0mJEO#2Zx_{>;5=f=0e|{}Jp=rEO<^5(Ix+cgT3M~HHR@=T3v+NaHUs}$V3bA;owbnakDM&$I-D+mn_22n2(e6QI&imYH{-%YxnzyRius?-^&i06H{~8<<p{$=31G6n>BKB?6v7w5I2t41JWFB3{k#DU#rl@Da-DHKsJBqMk)5WpdV5Lsx*@P~HL-ks3kmX7se}vt=WnAcT*k8X!Ex$m=F6?XarCq2E5qY;zmKWb3k&d+Uu-j-pXjLe+c;)bWzr$u$2wnoND#x;OdFTL~wwM(=(i;5%mAM*(>VnT7^Z0F-NZHPLSsDk;UOqmYkSZ~UI+UQH%g!a}Ial)9l*XZch_c(TVddh--QN0G!c}+E(mMMXTTLLf(JUG$rc|(1xpZWc$Z)AqQuqtNf9^v-{%~#E;N6p~xJk9=fRI?=!R+ialX+ex$ycD2NE|4M-P7a*c@1%124X8wXD^u%@}H)O+B%CG2S;vDWnLI10KUUl7mA_;=^RHxr*eIq1u4Z8r4UY2{BL#r%MrkA09<2X*6>x56~|CUdZ1Msx#qoj?4{Pv0Q-XMItV_xcu~Gk2};smMLGGBv~6!ztH>({^5MOPznq`Bd`Fd#Mp0ZVm$AL-^ZVS=eKrp^GURijkP$uRhF&R#A;~<`lg%DZm1K6eKm3MVev|vL#NA4#943aQR*$nW_m{D8=d^NxBjbp(p(UfLLR{RU%)Ht^1KL-qDK2Rxw*X@Z9^V!cwtC#qIPgPt`lnNU=TM>ma|xr3#7wZj<s1(E=djP$PJQTZQRuR#b;=HXfpmU#ax|C@1$!%R&qaXbRcQo`;bol?42vT-?2v|Ui{`ou6D&Gscc=0NB35IkQT#<dLVSYwq>}IRz*%7~3HBB$chZGcTXVCPxUK{Gj8pII@v7nzPi=z{PI8Dubk=9;By^>vnsU06p@EI7#6EIaKR1Pz!pupn&3_4^Unla}C<91IQv_N#b}A9G%XIbUXov(L*zECljB!T$(HqJ&yGMU~48B0ezzv`q`XJeI^6T!Wt?Yqv$eHd`OD(I~WztBHV^d0LZklOpng7ABb>}DfwUc;bEVXL5(!3T{aR!<zT7%>QCDHA{Z@4?2>W?(#@}}47SIV%KIRPZMb;sjT2rbg`AP?CwcuHv|$x3gm&E$0m2#5qo^TnuXMyrv(A<mduHk>43hb?48XrC_1Bujw>rET9EVbWYME~QNn%GPjMN$b3F!jzLz<44h584XTlZi$~_BrDBm952f07-=suO;SJ-5nXO4qX=T{9lAfcqk0tr03f-NC@x(bo<_ai*5{nvurg{RlC|naYjAg@J(#a5S?^A9&7a=mZy#|6Ioq%QtQsr78ig0pb5J6+oeB&TG3y1GQhGBq(wkQ&prUG+-0ink4L-rE26|^~Np-VtIbfsS8$J&Lwuv4adF2cjSx@+O$$IyVv^4IA#`#w+Ydw01vX}*G4idg^tDAQ#1pn(lj|oLU2rpxuPpEr%?gSU(Vi;lL4pORHZ0%+WzjyTW_VUPKHt1?Fh*2qX6owOeUBr*IQ5@-6L>lnw7!vRxz?iofGt0Cx1U}Ic+>Tpd7%(-fo+H)aCsWDKMac}}HpixlrKqrMlYomIRfA^oZJz&{h<y2>=TWRLS<KAhbR`A12D*P}e4+N3wIg~K!Me+UxtWQ2s01yt7MQm5`&!C_ZSgNP#vJ(PgyH1>NUbuvNdZqpl*EM|ZD@3)2~Wmo3|Q%ISGsV5(D&EI1&Pm5wWa8U%;3^-C&0i2G5sLrh`0)98Q)uK*#ZNVSFBV@GPSF2C<2dZ4l|KF_C2AE&<dp70B?&=h?Y_8Hpte(xXI6rMQMEM8wo@GVr#G_YU65aq3|Tas@F-}@c2Q^Wnn-hHo^K#YKb~q;m;{<&H-4(i+FxC2e$VjKyV9&Jnm`~kb!)qaXX#23{$f1B=gm5$3hIQ?O@Os2`yLoZbe8-V|t?p=$;P7{)owV=BmRP?bj3nRXuZ@LM<r7&$CdGigKm!e4ys5-Sqq~NazZ5&P41fA19r}_CJ67v{d7%Ak=1)<{BB({x+EdIXZO-tTvP<6MZZuN`R4X&feyx^CguM9zl1fqEK@O@do&G|2RI;{P3cvz~B}Y8XNr}H|J9(G@e!628ejekXxpUG)OoW{)>v@#qSl!al%EeQg}yme4?&s-`)~WfK~TU1Mro@9Y-1^vY^bUYkT2Nj3a-sv+Gpv-;!Sk)RJ(4lB)|&r3IV{H)z*Nq@Ao(_wG+nBqV@zo}|LHL)~K7*gpu=F4K3ispPs&Jm7i`8uJy{e3vM14*?ZLDP(OnmLo=HR=gzxCD@#tpMRKAH#xWUVdNbypao5lWN#=!T<Gn}B+@73L@Da%z_Iqx<W54k{G3n3)t7?%+?`TRg*5EdU!%)3i`Pa#s-X>zdi=>i4K_duc`B1YvA<~#Y8ip)9<9_dsSaBt!(>HwYb=m(g{RNJgI1-qiYOp@EsYWUomIv!*;XhH%LZ+%(OfU;Anc?KZ)x!Kajj%Zsd-aAca4rn%|6U~nKl&GZA<BD6i3*0B{Zc^?hBU}K{-~HT2O)Y_CGj0l*jWpCU<fePTy*SHTeL##11PtXF2^U?F%cpU=A8Q5RnKPxI2r_&9*eGfnP&+&T$Rm(1j##RIO@3_^iq}cF(4zldglC8IkE6hD8^@AAt-EXL4JhzLanpG@UbhXf;jqcK8ehm1Nn6yS5!fk%y{LdK9M`;(sEu-LQw_jN=$UBWkw_Z~TGL#mpS(wN?gtMo1`ZlC~>hazg4gL?{PUY^1sZ>g!9;q-@3X%CDa|V0_&Pk5aXN7=yh{khksQGLUCe?*fcUWmjVuPeUK_|HSVpT-7Tj;)UYIPhWhNmXCH?eRV9g4I4PLt4P9m9g|D{i=R*t!`rA%D+9LRjTn0vx{5C5d+fr-O#dj`z-9S=;s`szU+(a)W$plh_hW+gC<~qj-KqGj5BG;<vBd<#B}!JPI9(D*8%hQsmOgyQ&cg!~Wo@&SQX?R;hBjpTr3<kA;;DJ>JJ}vsJGvB?rlUzdc>+(^d4MDnJU*I=eeLD=KgoLQ|HXA4K=kBW3m#u%fm0E=mQ%_3z*I4L_xsP-<5W(nc0v~0ZjHrU@0q!OLPghjXjs8;Tz37k5H~V&bwp>f#t{|hBPbQP4w-!Y;%m$sQ9K427M$zf&}aE6dGAWnn)Kn}PD-6`hrh(D1OwqLq$=eOytiTdiyEatz9fDiUur%X0QFYkxdvBnSkXk^=Jv2$L<>DPyJzM46=ad?((+g@O;XvH<sYeXTy)|1aWbwQ77?!Tfx`f9ys&;Qej}02ls9_#ni|P>F^Y-FOB6rtnmhyR>Vh|?=FuWt`@R4ERbb2osh*#`<a|z9><?>3IjCC_Jb^aw$h;jL^%~2#qe{Z-MQg;<mcrMbF9-|PMEz*nqWCE|ulgw+O9-acrnZg?Y-)YnF{qR$BxDm4O_>1cE)&N80j5eo4?g)Xz>$kj`vRNB_<WpltDn-#xHXVUGW#%63RQoCanIZj9alX(J09WXB!<nx1TDI}>jmtqa~^BZ_%c55#|*`0w$sc01r%H^?0M-18OP0=bYmK>e6WrB$abO*2i%7-987Hus?gp8bOFlkN0?&0HRPVS`U)HfDap%)j<A{=e}a)X#NVx0x{7}QWm5q!{XY-dpJXjti@Bno0;)#(ps=}Seequ4AHqHuqInECYYj=6^C9tx`rX5xID`L><(8?~R3{y?CMFdQ*z6U1gy0@#Dq@6Jnelm)DgELQ(xPPR=84g?l#seM5*ip0m-?P2AA^yWelAsW1O>4gVV&Z*@dI8hWEr98h0;XGrm(RYFHGS3R18>wxIOzKLsqF3y*}$izT>KhG~@Csk3&?r?3%w@eQwFxkzEmVv5EW9<7IDmkpbh*DAk>A-g81hxS_+xXPb#kz5nX$UUCs>(S-q4dA_u?46>C~3;Jrg+x`j?;>S68UReA^3op~8)K=;V3Kn5OX+gBxQUJbQBHF!wj$IS9JWgcHKo>Nwk>GLWP^l_5GH5wA4uL%G9sV`o0g*o_$n;#H`2Ex{&GJ8L3?KVmc->C{*~2t1^!`=fBx6NM;md^hM8)S%CkjprE(5&Na7d2K1l61t?;(!xpV1$cE-k?zxpgDlt?afDifjG59w@|ee=#)cPp}Nwch7l8!dH~u3ro8%(4hDyePf=A{^~(Z!8n@h^}m<B?7E(gd#^Kzccz>p^sfiHCm$B?Se>DaOZ|cQhO5tQ3QfI}T}>1;yj$N90s_)(4l?DmA3EaswUa9tJ~xo!g7mHxU>c&7-2Myod5jsCbBb{SS=Ltk<YcI1wdNBVB08rp7#UXk8M@}TdHb&mqGlZXG}KU^;6C5ykT2);ZrBO?o?)%{fPRWcCkfq1OFas#?f6n4>T=iGwQKne0If+3ntV#gUGiD*`b%hT)2_u8fw*l9k=hk>ac<f&V(OHLa>E(VKBhQJJHzyKc6>8_e`{o^9$V0x4q_#&)3eF98n;XukoZdD@Veu$cJEn{>(AOg6D4XGA39H3SqDbzpjq{KH1$O?u9Cafy8o7&FeOy4oi&NSNFLU*T2qM+k8v?qGn#scy_Tz#59=`yzMIS`$(-9^JMI3mhaF^@<*7)knJaMuCi{z>INe${Zg>?36sd+2GbYnEQk{IZ5zwM3*pGCpkPoe!-j$GKLTVIb53B;hk8R$ACE5#CcILifo>K+(Vo1NHbh?V>%(U(h%0+5knLL)kvBJLd-w55^pp83Av#TB*1*sVu0Nc-7d;CRcRGzPv)%PbrI-pC|=ePk3T*wA^IBe~C`x`mn3JcUSlrpZ-f&$BSo_x+Iy@jI#Xh%th^S{F6eFV%4T5h=ns&0Z9Ef|<1YuDM*C+fK+Z9t84Ajb#YH0&*DHyBay-q#^HSmXqtWnO1Znfx)gICvxmwuxf65*xIj01P7<KfB~zQ=|dI#iX%T3s603*loH&07faI-3ah*ry0xO7`l}Y8#Cn>9gVNYQ*?Z>G_1LOx&gu)=LBx*XcRta&|vD?&U1Y*?vqD_u@7bWg+BpsOMys&5kE1!`ywmv6@-_8%F7N{AMniZtVCL-eq|I4B`NelT_dbHIpa<rKqDWSdJ=g)^7(L}*=%ZH-!vSU%t0ZQZD#X+t!+GT{3R1xNpR$pMRN`7zItxS+yiUoydgLvr#>3#E?_sJe1B(~qGZj140y;=#K1`oj`^@@v^#C|M54WtYGdA6{xZimz7B?Q+->C5L1D^2^FYs_?;s_-QjhIuuNEz%ye|1l;b)4<Ow}e;6cU$!9bpdK0El*W*=Lvv_+;~djH9n319f~)|IqjhZsb*KmeH2+4xgL_6e9HA{U<C8CW~{AhGH)(dZ0y2EoK?vi3v-J>Tdz{!N!b=BRxL+Gp2PFWy>_>FH1dz6cWP4y8>Spql?y@I;x`iX|$@9sZD7#(btTYy)T(a&kCb`!r;wa6Kk%v{#1uGW>*=h1u`+6Q9+n=xes5P19YmpDYQo@xAkLdRZtf4FB`-?^;>|vCamC%`FC+`N}RXaE<yXNx|jM%^_&~P{fD%ygXAQY#`IimSr9kvTh3><yJAfgp6oR)gy5l~ZC$)_#lD*YcMN1gZB9aCz1BlwfH<7=HMxb3EUnOvlqLP7Ite62VIZXA?2o;2m_w`Xl{w+>Ko+Asahq^6I%y#FsA!UYiea(O(#9)1Uj8aqIqU0H9b0Cc^I;0Wdl8xMC)3}EJcv%CgK1sW8WkzXMO3`RSg~&j(;17wJ7OULu`TArDT`3nX-v6y1Mk<DsO49v?P@_+R2A)@vhRKAvm|-~#3R`2+^oA2G1v;TsA(?>ZqYjeax>%q7O*{0<waSTaA9kJ4_E>Jc*rCyvQjZmy6IwhLHijr$>aRGo;5({d2(ByW69NURhZjwP{QlT@~LhXOzkcM#^&C>I^=FkO+rmCjkF^50O;`X1s}`I3mhqs<Y<6|HgOT;+FZ8Xp;c2s_y8m$#o8WWBjVi@i3t_q;^YZhzJ5jTW*fuZIUl3Gy$mG&fL$_=IWV<e=2AU@1vS-IJT78por!!lbc|-qNceY~=n!FQR*`*<_>Yttzt+2-;&!yF8H@5Rm|WYZ1aIb5HOFa_9j@WIBcH8c*iMMn?jtx;tWGyHBu9ZdOV$g3_2oQ-Z;p(=eg#q6`JG}!=G7wwgC19ySnP~>RP>>5`tlrL7p65FQvIQr@V;g8?#UiEL)tfe^;{eSU0eMo=L$XsIoL9M0kB$^EY4}p=Cy6fI6Ry(q$Gk~>S3+!9naV=_bQWJiAKv&GvlXmC;7t_XkzclCz>Q^K)A2<MwyeM{mHbpQvqpqo+aB$D*?^AW%%=8%Q~TKw0qOv(ib#Dr8SAY7lzsKF<cPn4R65DKs|5MM>FzYi6(Xqp+m0SDCF;+*2ssds-w(HC~#u&iu7<)mM{TWo`iZf^ZS><1aY2_A8#@EeFUEv-yRxcdnXcCtAA<2VhjMfZKOb$8;<tz3cS<=Em{p5seo}9<zujEKMiY_cz$}Uniu!d#@jw$U>|;>{FSRwmEjGtxh$_<WF{TXwgS0?R08U@DgpA-!MNoD%2}|IjvmClnVIvPcJYP&&U?TRR`OD+xI=LELQVdpp=u?9YTF7;;n1*lWcpHrH@2){p|G?>CVKU5ID6Be_y=Bz`0!=Uogn>A#XiU^&jBoVkDM!m_l5^Bq53*3trAI^)lbKL332GaIqQ6?NqFXhbbM4s;~sv(U?GdP*aq*w0P<-MxG8$5=5#u`S;+Z{^(vu<qmW?Q_#2)yKX~_3%dET?9V<FbAcxuNNX#|s+TsJ4Yi0gzoeX?kmZt~^)?jD@#x5_OAufWJ6j5$~I*CpVI$3qo)p|~&r*f}6d~&cape?7*0^&ZWRI=ZDPxXB-*>cE#=~Pk>u_|X=D@G$v{x?%i<24f=3oygl;!!rxcuc->$<m2h6l7K6_&VbPP@b-mUii|$7vMC6@pJfBdWZ#WI>$^7>dxWLQsm|p4g2SCo1TEBfbbq)Bo=bjZJ`cwivLDC3RI68OQNY!Frp8g5%V6o2mN`CIr?BVx3l-~ij2Z(f{UW%i%OwaP<yd=1aKf=9%pGWu%;R@1*U)}VO^ma{Eo5+-o~iM8MJbe*3Fua5FYu7p&2!L;2ym-Yf%2`LL_noTzA%tISIFg(S{;Z^2Jw;=soci6M-V7vNlxv=vSDY%Vs~Oa749IH}t)jcf9OR;vBckT&%yvM2ffDXC08qQn3Kx2zzJSe}Kp$e6i0ZqZ5=S9FCNRmZ~)1dl$$UyT2b=qC85V)tVVfcY>>R7jP2pPM0LrQ!gTRo<^<;XhWF5`uIM`ksU=Y@u+@1h|MeI&;kD}0IsN+t?hRz(Ae|Bzca^-n+qK{CZ<F*khhcPTxS_3*qL%_ogPDyRiw|Vq?S$xN?d!U4c5<+KcoD3-eAO>Xy6~7Q^$xDH5<ef-;)2uweSTrEDnOjl*!F2!C$k1sFhQX{S(Uw7(2(-smR5c_ATCL3%FyIn}i%644Y$8qZ<{~3j946V_y;CvdikwIra6x0SmuPIjo2f$1xalS$d``l$W7E6Mod{h7sNAV&#a*{9$oRvzJKJ3z_Qo;|XaPdZ_Nozi@rO{hR)m6F8yFZWk(nxYVnaV(wwp)YU!S%=h^WR#43L+Q%2T6unPA?E0DZ#oDp2!0jh%OaD94@QuyPXGIZm20?ih$7ceW<!6H4K*ktw#t@RB7mGnN6`bUc?JutWb+_VBWDUL6vbVyl+0PgP1y&13gY>|}L$T6-^s<9rT0m0AsDzOO&U3extx>D8U{A)`kLSZ0TvLn$F*P*-f0`r<YJ$iq1-m{caZytKD^+ND{nO80oDH1%2?8vp)4JcySo!;>D4yg?Y!m{!|Dv-!S3A9Q9XMtL%%#`R*?9^K*<d6ubLXoeeM0RT-$1Ovh{}MetX^}`3nQ6OQd|eRqJBt181swPdF~}Vbf)jOJ8fnDP|42#Lfc5-TxJt+vtbw4Y-LY_9gky6cLU%0?F7eO!NoEQv+B>G-*vg#6aMlqb{;9ju1dfUo>|x7eYu1+{F$5J(X(bfR7R7pJ|U;B4Vs=zU>eu43vrGxtQYlj(l+mula01kKq;Bcvys0rfP=55jW^U0jJUlf4~cF&L*(Q<3dlbeI8-G5v8=ToygWJ1jHnkHJP-+_Zfi<=fEyg?4_#mr@*l{9{ELz;!f}X3NffGQte0GGCjq2YkhjsSPe^AX1G;j6Gocep{yOQ*G;C`J&^X=9YB>YL^2|WNjq@01hM=Ns7uk-~FaVVMEv3G8KDKML2dUAoK#+znpZYBINE)PfOC@DGm1MZx;()OCob)P$!D`Nkiw~f%x2^3F#}-noPTpP-5DSr{0*EJ#6z5hgjGi=ZRW%A|!fFUQ0;U*y(S!)LPsZs;%lY@|o|DL+=ni&ym_c!SLa$$dz}6o$-reHw)0_km8H1WU;TT5{tS0_7(`n90WSye1VfX^^`R>89(s|*e42V7In+t_~yMfulee$!T7^?|FsZOJ0-VEJ&dZ=-XD479+7C%w3TvX4b;?Mlzf8;*$h#`_ZZUm;PNM+W^I4kQTjowKdTbHmgQ5K-?W5YXHW*!;N*3aFCPfPU4B19!l2NS(#T10HVXgv!iF})WApd6#q@gF$mPNx>qiwP?i4x9;`eSDVOx3;=OtX8mO>CB+e&9z>I!zxy0=g^ekmAW3tD#PzYS()OZ<Az$7k?0$%Iqp`UUsg++<ZZBps`_mG&72mF{M+rj(h;VDLaF$ar8p^WY3l1^Y6e*Q%v2d_KlX|NoeITQ#1*IO2r4}WI*IphqNRU7>6)w7npuj5!_rKRf1V94;ofW~I<zNB*^lOFgkp+Sfmm*TZ5)s-h{G0_D@I0HGzbkTHjebCy!BKHuyq*XyQbsK<%!4I=xy#d2{3e#_vHR4EE|-E*PPE$!Zedq-VhvUAa!xWl8{#8c0hAb2tuwz03{0iJy?e1=;DM0gG^>XfiXGY0=A*;(eR>EEEuToHmvNWXAttm5|6hegk1-UZiV|URk=e^yy;xyc(Mmrrg^l$wt4Hw!83GV{UBjWxM~UM;ZB_$;1eJ#u4K4YYTGQ@N5lt|nMPx3@Q6}zn+RzU(QMAVVK?-}vpv!%uys8$!qkN0dLXsXo;JzAMr>KTa(=pW3Ra#+@VUZ*r{iXvQWsg>Bwq<9bKvN)tm(0<f1ZfD{P5_Gl=AhV8gG3q;+i?cg4K1J=Nm5jdWmH@R5$=OXsv`UR@dXw2azTcP3l!#(hjl=lPS&LxIJd5bS4Vdt5M{z*_2)4xFzxOw=}2wKBgE5Z*q|Buyq!sh;J@dP;`XrN%7e;o)K6O{>Sk>`$?XblJ4x;{(&8xlouHxH4a<<3eyZ@L@E2mYY7lNse1Nrf@!Jri9dYJ%E~lwOr3jK6O0d)nJTo@otcndb9&ch**5s9yCoZhj72U1yK7EonZ+BeeTYQ%kBTv3VVEsEPHxcZ2JC<`;{<jwlmh@#<ig12P-tt_x5(n@qp<^Pq1_io<72%N;@IU?%Pu9m;6~|sp=?UigHSp1_>GXO$a<O=L3T!p=kOKVX+xu_+LlJtri5}|8xnr`g^>|)`vWdfQK0z5Sl<yY&ixbKtI!rDA&MLDWZ2Bk&ZC1E{~OV(FVJ#u|5>0f@Q-QvRb%1Q38nuoNb;cc``v}1Ax;JDkW=|TZ9qXtt{)5ab-Ed!du4YL@+%tRUI6&qcz(>jy(z`^RI`<#hqnKm#G%NJbo~(TZZ9yKkC%NtG<K)*wN1y*50VmKhb&N~0;kPpDZ0@CkILE1)1vnp;tD}B^R1(eYB@uIa2b2cYr2z%r;DWP5<{h8?j`b=*@LHYdkXAa+0Rbg7(d5nxS-S<J@(PeQ~0HzI8Xo=IH?x7f(nP1Nyv!bi`O->XstX^K73sB1jj2Y`;eN&adO38S^H0dD~BzoY_8V;@^sy;VHXmEuLUsx03gw?fl?5Y5?19)tI@dEW6zj0<S378G7XQ^r@WPTVKBm7Mc8muTnzBrSdk=bdV9M$!#4v}hMn<H??revB=Dy;H>BV;AFahn4`>k&v^^-s3qqw}nQKPsXvnb<*+d~!B+nT`_uzD#rw=Vy9tYghse<LTJj-&n<c}@|5jzJJD40g+PrLx=JGRW6FV_I}TJz^UGJwA4M;4p<7!`U$pCKh800000_Bm+1wiTPy00D-+3;xm;dS1$lvBYQl0ssI200dcD"
CANON_FILL = -60.0      # a dropped token's soft-capped logit (the others lie in (-15, 15)): weight below e^-45
CANON_CHUNK = 16384     # tokens per masked cross-entropy (float32 logits of a chunk: 3.3 GB)

def canon_ranks_from_blob(blob: str) -> dict:
    """bytes -> token id of the 50,256 BPE tokens (tiktoken's gpt2 mergeable ranks; ids are merge ranks)."""
    raw = canon_lzma.decompress(canon_base64.b85decode(blob))
    ranks, i, tid = {}, 0, 0
    while i < len(raw):
        n = raw[i]
        ranks[raw[i + 1:i + 1 + n]] = tid
        i += 1 + n
        tid += 1
    assert tid == 50256
    return ranks

CANON_CLS = "SNLO?"  # whitespace, number, letter, other, inside a character
CANON_SEAM_OK = canon_np.ones((len(CANON_CLS), len(CANON_CLS)), dtype=bool)
CANON_SEAM_OK[:, CANON_CLS.index("?")] = False  # cur's pretoken keeps going past cur's end
CANON_SEAM_OK[CANON_CLS.index("S"), CANON_CLS.index("S")] = False  # a whitespace run is one pretoken
CANON_SEAM_OK[CANON_CLS.index("O"), CANON_CLS.index("L")] = False  # contractions, see canon_build_mask
CANON_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")

def canon_char_cls(ch: str) -> str:
    if ch.isspace() and not "\x1c" <= ch <= "\x1f":
        return "S"
    cat = canon_unicodedata.category(ch)[0]
    return cat if cat in "LN" else "O"

def canon_edge_cls(b: bytes, first: bool) -> int:
    for n in range(1, 5):
        try:
            s = (b[:n] if first else b[-n:]).decode()
        except UnicodeDecodeError:
            continue
        return CANON_CLS.index(canon_char_cls(s[0] if first else s[-1]))
    return CANON_CLS.index("?")

def canon_ends_contraction(text: str) -> bool:
    for c in CANON_CONTRACTIONS:
        if text.endswith(c):
            before = text[:-len(c)]
            return not before or canon_char_cls(before[-1]) in "LN"
    return False

def canon_build_mask(vocab_size: int, ranks: dict):
    """modded-nanogpt's build_canonical_mask (track_1_short/canonical_mask.py), verbatim: bit x of row p (bit-packed,
    little bit order: [vocab_size, vocab_size / 8] uint8) is set when the tokenizer never emits x right after p."""
    tok = {v: k for k, v in ranks.items()}
    never = 1 << 30
    firsts, lasts, rules = {}, {}, {}
    for tid, b in tok.items():
        pieces = [bytes([c]) for c in b]
        first_traj, last_traj = [(0, pieces[0])], [(0, pieces[-1])]
        while len(pieces) > 1:
            best = best_i = None
            for i in range(len(pieces) - 1):
                r = ranks.get(pieces[i] + pieces[i + 1])
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            rules[tid] = (pieces[best_i], pieces[best_i + 1])
            pieces[best_i:best_i + 2] = [pieces[best_i] + pieces[best_i + 1]]
            if best_i == 0:
                first_traj.append((best + 1, pieces[0]))
            if best_i == len(pieces) - 1:
                last_traj.append((best, pieces[-1]))
        firsts[tid], lasts[tid] = first_traj, last_traj

    def by_piece(trajs):
        idx = {}
        for tid, traj in trajs.items():
            for i, (start, piece) in enumerate(traj):
                end = traj[i + 1][0] if i + 1 < len(traj) else never
                if start < end:
                    idx.setdefault(piece, []).append((start, end, tid))
        return idx

    by_last, by_first = by_piece(lasts), by_piece(firsts)
    end_cls = canon_np.full(vocab_size, CANON_CLS.index("?"), dtype=canon_np.intp)
    start_cls = canon_np.full(vocab_size, CANON_CLS.index("?"), dtype=canon_np.intp)
    closed = canon_np.zeros(vocab_size, dtype=bool)
    for tid, b in tok.items():
        end_cls[tid], start_cls[tid] = canon_edge_cls(b, first=False), canon_edge_cls(b, first=True)
        try:
            closed[tid] = canon_ends_contraction(b.decode())
        except UnicodeDecodeError:
            pass
    mask = canon_np.zeros((vocab_size, vocab_size), dtype=bool)
    for rank, (a, b) in rules.items():
        ps = canon_np.array([p for s, e, p in by_last.get(a, ()) if s <= rank < e], dtype=canon_np.intp)
        ps = ps[~closed[ps]]
        xs = canon_np.array([x for s, e, x in by_first.get(b, ()) if s <= rank < e], dtype=canon_np.intp)
        if len(ps) and len(xs):
            mask[canon_np.ix_(ps, xs)] |= CANON_SEAM_OK[canon_np.ix_(end_cls[ps], start_cls[xs])]
    return canon_np.packbits(mask, axis=1, bitorder="little")

def canon_mask_from_blob(vocab_size: int):
    """The bit-packed mask [vocab_size, vocab_size / 8] uint8, with the padding ids >= 50257 dropped after every
    token."""
    packed = canon_build_mask(vocab_size, canon_ranks_from_blob(CANON_VOCAB_BLOB))
    for column in range(50257, vocab_size):
        packed[:, column // 8] |= canon_np.uint8(1 << (column % 8))
    return packed

# the last stage's mask on the device (set before the clock starts) and the bit shifts that unpack a row
canon = dict(packed=None, shifts=None)

########################################
#             Pipeline wire            #
########################################
# Everything that crosses a pipeline stage boundary leaves through wire_pack and arrives through wire_unpack.

#   encode / decode  --  in-graph: the K subspace coordinates of the residual stream around the fixed embedding
#       F[token], and back. Every stage reads the token ids from its own copy of the batch.

#   pack / unpack    --  the transport codec, outside autograd. Each runs one codec object of the boundary and
#       direction it serves: the forward leg of boundary b is packed on stage b and unpacked on stage b + 1, the
#       gradient leg is packed on stage b + 1 and unpacked on stage b. Both ends of a link build the same codec
#       (make_codec), so a codec can keep state (a token table, an eigenbasis, a rate controller) if both ends update
#       it from what both of them see: the decoded values, the token ids and the message order, which the schedule
#       fixes (per link and direction the messages arrive in the order they are sent). Update the state only for
#       training messages (wire_message["training"]) and only from the leg's own messages; the runner sets
#       wire_message before every forward and backward action. Every message rides in a fixed-size bf16 container
#       large enough for the bf16 values, so validation can bypass the codecs (wire_message["bypass"]); the frame
#       declares only the bytes used, and the meter bills only those.

#   A codec has payload_bytes(shape) (an upper bound of its message size, which sizes the container),
#   encode(t, flat, message) -> bytes used (writes into flat, the uint8 view of the container) and
#   decode(flat, shape, message) -> the decoded tensor. A codec with message-order state sets stateful = True (torch's
#   Schedule1F1B, --schedule sync, cannot tell it which message it codes). The stage's shape inference runs encode
#   and decode once with training False, decode on an uninitialized buffer, so neither may fail on garbage.

# eager: Inductor cannot lower the byte-level views of the codecs
@torch.compiler.disable
def encode(x: Tensor, tokens: Tensor) -> Tensor:
    """-> [mbs, 1024, SSN_K] bf16: the k coordinates of x around the fixed embedding."""
    fixed = F.embedding(tokens, ssn["fixed"]).type_as(x)
    return ((x - fixed) @ ssn["U"].type_as(x)).to(torch.bfloat16)

@torch.compiler.disable
def decode(x: Tensor, tokens: Tensor) -> Tensor:
    """[mbs, 1024, SSN_K] coordinates -> activations, using this stage's own token ids."""
    U = ssn["U"].type_as(x)
    # contiguous: a strided GEMM input picks a different BLAS path (different bf16 bits)
    return x.contiguous() @ U.T + F.embedding(tokens, ssn["fixed"]).type_as(x)

# what the codecs know about the message they code (step, microbatch, its token ids, whether it is a training
# message, whether the codecs are bypassed); set by the runner before every action
wire_message = dict(step=-1, microbatch=-1, tokens=None, training=False, bypass=False)

FORWARD_BITS = 16             # bits per forward coordinate; 16 sends bf16
BACKWARD_BITS = 16            # bits per gradient coordinate; 16 sends bf16
GRADIENT_ROUNDING = "dither"   # "stochastic" or "dither" (subtractive, seed sent per message)
HADAMARD = False                 # rotate each token's coordinates with a Hadamard matrix before rounding

class BF16Codec:
    """The coordinates as they are, 2 bytes each."""

    stateful = False

    def payload_bytes(self, shape) -> int:
        return math.prod(shape) * 2

    def encode(self, t: Tensor, flat: Tensor, message: dict) -> int:
        count = t.numel() * 2
        flat[:count] = t.to(torch.bfloat16).reshape(-1).view(torch.uint8)
        return count

    def decode(self, flat: Tensor, shape, message: dict) -> Tensor:
        return flat[:math.prod(shape) * 2].view(torch.bfloat16).view(shape).clone()

_hadamard = {}

def hadamard_rotate(values: Tensor) -> Tensor:
    """Multiply each token's vector by a block-diagonal normalized Hadamard matrix (its own inverse)."""
    width = values.size(-1)
    block = 1
    while block < 128 and width % (2 * block) == 0:
        block *= 2
    if block not in _hadamard:
        matrix = torch.ones(1, 1)
        while matrix.size(0) < block:
            matrix = torch.cat([torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)], 0)
        _hadamard[block] = (matrix / block ** 0.5).to(values.device)
    shape = values.shape
    return (values.float().reshape(-1, width // block, block) @ _hadamard[block]).reshape(shape)

# outermost level of the mean-squared-error-optimal uniform quantizer of a unit Gaussian, per bit count
CLIP_MULTIPLE = {1: 0.798, 2: 1.494, 3: 2.051, 4: 2.513}
SEED_BYTES = 8

def dither_noise(shape, seed: int, device) -> Tensor:
    """Uniform noise in [-1/2, 1/2) that the sender and the receiver of a gradient message both draw from seed."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.rand(shape, generator=generator, device=device) - 0.5

class UniformCodec:
    """Each token's K coordinates rounded to 2^bits evenly spaced levels in [-s, s], one fp16 scale s per token.

    The codec of build_ssn_lowbit.py. Forward values with one to four bits: s is the token's RMS times the outermost
    level of the best uniform quantizer of a Gaussian, values beyond are clipped, rounding to nearest. Otherwise s is
    the token's largest absolute value. Gradients are rounded without bias, stochastically or with subtractive
    dither: the sender adds uniform noise of one level spacing before rounding to nearest and writes the noise seed
    after the codes; the receiver draws the same noise and subtracts it. Optionally each token's vector is rotated
    with a block-diagonal Hadamard matrix first. Layout: fp16 scales, codes packed 8 / bits per byte, [seed].
    """

    stateful = False

    def __init__(self, bits: int, rounding: str, hadamard: bool):
        assert bits in (1, 2, 4, 8) and rounding in ("nearest", "stochastic", "dither")
        self.bits, self.rounding, self.hadamard = bits, rounding, hadamard
        self.clip = rounding == "nearest" and bits in CLIP_MULTIPLE
        self.messages = 0

    def payload_bytes(self, shape) -> int:
        tokens = shape[0] * shape[1]
        return 2 * tokens + tokens * shape[2] * self.bits // 8 + (SEED_BYTES if self.rounding == "dither" else 0)

    def encode(self, t: Tensor, flat: Tensor, message: dict) -> int:
        bits, top = self.bits, 2 ** self.bits - 1
        values = hadamard_rotate(t) if self.hadamard else t.float()
        if self.clip:
            rms = values.square().mean(dim=-1, keepdim=True).sqrt()
            scales = (CLIP_MULTIPLE[bits] * rms).to(torch.float16)
        else:
            scales = values.abs().amax(dim=-1, keepdim=True).to(torch.float16)
        safe = scales.float().clamp_min(1e-30)
        position = (values.clamp(-safe, safe) / safe + 1) * (top / 2)
        seed = None
        if self.rounding == "dither":
            # a seed no other message of this run uses: the sender's rank in the high bits, a counter below
            seed = rank * 2 ** 40 + self.messages
            self.messages += 1
            codes = torch.round(position + dither_noise(position.shape, seed, t.device))
        elif self.rounding == "stochastic":
            codes = torch.floor(position + torch.rand_like(position))
        else:
            codes = torch.round(position)
        codes = codes.clamp_(0, top).to(torch.uint8).reshape(-1, 8 // bits)
        packed = torch.zeros(codes.size(0), dtype=torch.uint8, device=t.device)
        for slot in range(8 // bits):
            packed |= codes[:, slot] << (slot * bits)
        tokens = scales.numel()
        flat[:2 * tokens] = scales.reshape(-1).view(torch.uint8)
        end = 2 * tokens + packed.numel()
        flat[2 * tokens:end] = packed
        if seed is None:
            return end
        flat[end:end + SEED_BYTES] = torch.tensor([seed], dtype=torch.int64).view(torch.uint8).to(t.device)
        return end + SEED_BYTES

    def decode(self, flat: Tensor, shape, message: dict) -> Tensor:
        bits, top = self.bits, 2 ** self.bits - 1
        tokens = shape[0] * shape[1]
        scales = flat[:2 * tokens].view(torch.float16).float().reshape(shape[0], shape[1], 1)
        end = 2 * tokens + tokens * shape[2] * bits // 8
        packed = flat[2 * tokens:end]
        codes = torch.stack([(packed >> (slot * bits)) & top for slot in range(8 // bits)], dim=-1)
        positions = codes.reshape(shape).float()
        if self.rounding == "dither":
            seed = int(flat[end:end + SEED_BYTES].cpu().view(torch.int64)[0])
            positions = positions - dither_noise(shape, seed, flat.device)
        values = (positions * (2 / top) - 1) * scales
        if self.hadamard:
            values = hadamard_rotate(values)
        return values


########################################
#   GPU rANS entropy coder             #
########################################
# the GPU rANS entropy coder; encode / decode renamed rans_encode / rans_decode

"""Interleaved rANS coder for small-alphabet integer symbols on the GPU (torch + Triton only).

Format "RANS2" (little-endian; one message = n symbols in [0, A), 2 <= A <= 256):

  Lanes.  The flattened symbols (row-major [n_rows, K]: symbol i = row * K + col) are dealt to L lanes:
  lane l owns the symbols i = t * L + l, t = 0 .. n_l - 1 ("step" t).  With L a multiple of K every
  lane sees a single column, so a per-column class is constant per lane.  Lanes are grouped into
  S = L / G streams of G consecutive lanes; the lanes of a stream share one stream of 16-bit words.

  State.  32 bits held in int32, normal interval [2^15, 2^31), 16-bit renormalization, so a symbol
  emits at most one word (P <= 15).  Encoding of a symbol (freq f, cumulative c, precision P):
      if x >= f << (31 - P): emit x & 0xFFFF; x >>= 16
      x = (x // f) << P  +  x % f  +  c
  The encoder takes each lane's symbols in reverse step order.  Within a step the words of the lanes
  of a stream are appended to that stream in lane order.  The decoder walks the steps forward and
  reads each stream backwards: at a step, the lanes of a stream whose state fell below 2^15 take the
  last unread words of the stream, in lane order.

  Raw tail.  The last m = max{m : A^m <= 2^15} symbols of each lane (m = 2 for A = 64, 3 for A = 32)
  are not rANS coded: they are the low digits of the initial state, x0 = 2^15 + sum_j s[n_l-1-j] A^j,
  which the decoder recovers from its final state.  The initial state must be >= 2^15 anyway, so
  these bits are free (saves m * H bits per lane of flush overhead).

  Payload (bytes):
      [0, 16)          u32 x4: (0x52 | VERSION << 8 | P << 16 | log2(G) << 24 | flags << 28), L, n, W
      [16, 16 + 4S)    u32 word count of each stream (W = their sum)
      [.., + 4L)       u32 final encoder state of each lane (= the decoder's initial state)
      [D, D + 2W)      u16 words: stream 0 in emission order, then stream 1, ...
      used_bytes = D + 2W,  D = 16 + 4S + 4L.
  Only the first used_bytes are read by the decoder; bytes past them may be anything.
  Options (both ends must agree; flags bit 0 / bit 1): order="col" deals the symbols column by
  column; stream_lanes="strided" makes stream s = lanes s, s + S, s + 2S, ...

Tables: int32 frequencies [C, A], every entry >= 1, each row summing to 2^P (8 <= P <= 15); the
class of a symbol selects its row.  P = 14 is the best trade-off with this state size (the coding loss
of the state discretization grows as 2^(P - 15); measured 0.04 % at P = 12, 0.08 % at P = 14, 0.2 %
at P = 15 for 2-bit symbols, on top of the table quantization loss).

API: encode / decode (Triton), encode_reference / decode_reference (pure torch on the CPU, same
bytes), RansTables, table builders (quantize_weights, discretized_pmf, model_tables,
histogram_tables), make_layout / max_payload_bytes / default_lanes, ideal_bits.
    tab = RansTables(model_tables(bank_scales, 64, 14, 31).cuda())        # once, both ends
    payload, used = encode(q, ("col", scale_idx[K]), tab)                  # q int [rows, K] in [0, A)
    q = decode(payload, (rows, K), ("col", scale_idx[K]), tab)             # no host sync
  classes: None | ("col", c[K]) | ("row", c[rows]) | (row[rows], col[K]) -> row[i] + col[j] |
  ("full", c[rows, K]).

Host synchronizations: encode does exactly one (.item() of the word total, for used_bytes; none with
sync=False); decode none (check=True adds one); RansTables(validate=True) and the table builders sync,
so build tables at start-up.

Performance notes (the development GPU shared with a training job at ~100 %, min over interleaved repetitions,
8.39M symbols, 2 bits/symbol, L = 4096): encode kernel 0.73-0.77 ms + 0.02 ms compaction; decode
kernel 0.83 ms (one table or P = 12 'packed'), 0.96 ms (16 per-row tables), 1.30 ms (128 per-column
P = 14 'wide' tables: 10 MB, more than the development GPU's 8 MB L2; fits H100's 50 MB); about 0.1 ms of Python
launch overhead per call.  Time ~ steps per lane n / L; net flush overhead ~ 21 bits * L, i.e.
+0.55 % (H = 2), +1.17 % (H = 1), +0.24 % (H = 4) over -sum log2 q at L = 4096.  Kernel design:
ballot = OR-reduction + popcount for the in-stream word ranks, symbols/table entries prefetched
two/one steps ahead in the encoder, exact reciprocal division (umulhi, valid because x < 2^31),
a prefetched 32-word window per stream in the decoder (tl.gather), deferred symbol stores, and main
loops unrolled 4x.
"""

import math
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor
import triton
import triton.language as tl

VERSION = 2
LOW = 1 << 15             # normal state interval [LOW, 2^31)
PEEL = 16                 # last steps handled by the peeled loops (> tail length)
HEADER_BYTES = 16
_IS_HIP = torch.version.hip is not None
_WARP = 64 if _IS_HIP else 32
_HAS_GATHER = hasattr(tl, "gather")    # Triton >= 3.2; without it the decoder loads words directly
_UNROLL_ENC = 4                         # main-loop unroll factors (tl.range loop_unroll_factor; 4 measured best)
_UNROLL_DEC = 4


def tail_length(A: int) -> int:
    """Number of raw tail symbols per lane: the largest m with A^m <= 2^15."""
    m = 0
    while A ** (m + 1) <= LOW:
        m += 1
    return m


# ---------------------------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------------------------

class Layout(NamedTuple):
    n: int          # symbols
    L: int          # lanes
    G: int          # lanes per stream
    S: int          # streams
    T: int          # steps = ceil(n / L)
    counts_off: int     # u32 index of the stream word counts
    states_off: int     # u32 index of the lane states
    data_off: int       # byte offset of the word data (multiple of 4)
    capacity: int       # bytes of a payload that always fits (one word per symbol)


def default_lanes(n: int, symbols_per_lane: int = 2048, max_lanes: int = 4096) -> int:
    """Lane count used when `lanes` is not given: about `symbols_per_lane` symbols per lane (the flush
    costs about 20 bits per lane), a multiple of 128 (a per-column class is then constant per lane
    whenever K divides 128), between 128 and max_lanes.  8.39M symbols -> 4096 lanes, 2.1M -> 1024."""
    unit = 128
    L = (max(n, 1) // symbols_per_lane) // unit * unit
    return int(min(max(L, unit), max_lanes))


def make_layout(n: int, lanes: Optional[int] = None, G: int = 32) -> Layout:
    L = default_lanes(n) if lanes is None else int(lanes)
    G = min(G, L)
    assert G in (1, 2, 4, 8, 16, 32, 64), "G must be a power of two in [1, 64]"
    assert L >= 1 and L % G == 0, f"lanes ({L}) must be a multiple of G ({G})"
    S = L // G
    T = max(1, -(-n // L))
    counts_off = HEADER_BYTES // 4
    states_off = counts_off + S
    data_off = 4 * (states_off + L)
    capacity = -(-(data_off + 2 * L * T) // 16) * 16
    return Layout(n, L, G, S, T, counts_off, states_off, data_off, capacity)


def max_payload_bytes(n: int, lanes: Optional[int] = None, G: int = 32) -> int:
    """Payload size that holds any message of n symbols (worst case: one 16-bit word per symbol)."""
    return make_layout(n, lanes, G).capacity


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------

class RansTables:
    """Device tables derived from int32 frequencies [C, A] (rows sum to 2^P, entries >= 1).

    enc64  int64 [C*A]: rcp | bias << 32 | freq << 48 for the division-free encoder
           (q = umulhi(x, rcp) >> shift is exact for x < 2^31; Alverson's reciprocal, as in ryg_rans)
    enc    int32 [C*A]: freq | cum << 16                (decoder in 'split' mode)
    dec    int32 [C*M]: 'packed' (P <= 12): sym | freq << 8 | (slot - cum) << 20
                        'wide':  freq | (slot - cum) << 16, plus sym uint8 [C*M]
    sym    uint8 [C*M]: 'wide' and 'split'
    dec_mode defaults to 'packed' for P <= 12 and 'wide' otherwise; 'split' (1 byte per slot plus a
    dependent lookup in the small [C, A] table) keeps the slot table small (C * 2^P bytes), which
    matters when C * 2^P * 5 bytes does not fit in L2 (8 MB or 50 MB on the GPUs it was tuned on).
    Building is a few torch ops on the tables' device; the validation (validate=True) syncs once.
    """

    def __init__(self, freq: Tensor, device=None, dec_mode: Optional[str] = None, validate: bool = True):
        device = torch.device(device) if device is not None else freq.device
        freq = freq.to(device=device, dtype=torch.int64)
        assert freq.ndim == 2, "freq must be [C, A]"
        C, A = freq.shape
        assert 2 <= A <= 256, "alphabet size must be in [2, 256]"
        if validate:
            sums = freq.sum(1).unique().tolist()
            assert len(sums) == 1, f"rows must share one total 2^P, got {sums[:4]}"
            M = int(sums[0])
            assert int(freq.min()) >= 1, "every frequency must be >= 1"
        else:
            M = int(freq[0].sum())
        P = M.bit_length() - 1
        assert M == 1 << P and 8 <= P <= 15, f"row total must be 2^P with 8 <= P <= 15, got {M}"
        self.C, self.A, self.P, self.M = C, A, P, M
        self.tail = tail_length(A)
        self.device = device
        self.freq = freq.to(torch.int32)
        cum = torch.cumsum(freq, 1) - freq
        self.cum = cum.to(torch.int32)
        self.enc = (freq | (cum << 16)).to(torch.int32).reshape(-1).contiguous()
        nbits = torch.zeros_like(freq)                 # ceil(log2 f) = bit length of f - 1
        for k in range(16):
            nbits += ((freq - 1) >> k) > 0
        rcp = ((1 << (31 + nbits)) + freq - 1) // freq
        one = freq == 1
        rcp = torch.where(one, torch.full_like(rcp, 2**32 - 1), rcp)
        bias = torch.where(one, cum + M - 1, cum)
        self.enc64 = (rcp | (bias << 32) | (freq << 48)).reshape(-1).contiguous()
        if dec_mode is None:
            dec_mode = "packed" if P <= 12 else "wide"
        assert dec_mode in ("packed", "wide", "split")
        assert dec_mode != "packed" or P <= 12, "packed decode table needs P <= 12"
        self.dec_mode = dec_mode
        slots = torch.arange(M, device=device, dtype=torch.int64)
        incl = torch.cumsum(freq, 1)
        sym = torch.searchsorted(incl, slots.expand(C, M).contiguous(), right=True)   # [C, M]
        f_s = torch.gather(freq, 1, sym)
        b_s = slots[None, :] - torch.gather(cum, 1, sym)
        if dec_mode == "packed":
            v = sym | (f_s << 8) | (b_s << 20)
            v = torch.where(v >= 2**31, v - 2**32, v)
            self.dec = v.to(torch.int32).reshape(-1).contiguous()
            self.sym = self.dec                      # unused placeholder
        elif dec_mode == "wide":
            self.dec = (f_s | (b_s << 16)).to(torch.int32).reshape(-1).contiguous()
            self.sym = sym.to(torch.uint8).reshape(-1).contiguous()
        else:
            self.dec = self.enc                      # unused placeholder
            self.sym = sym.to(torch.uint8).reshape(-1).contiguous()

    def bits(self) -> Tensor:
        """float64 [C, A]: code length -log2(freq / 2^P) of each symbol under the quantized table."""
        return self.P - torch.log2(self.freq.double())


def _to_weights(w: Tensor) -> Tensor:
    if w.is_floating_point():
        w = w.double().clamp(min=0)
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-300)
        return torch.round(w * 2.0**40).to(torch.int64)
    return w.to(torch.int64).clamp(min=0)


def quantize_weights(w: Tensor, P: int) -> Tensor:
    """Deterministic integer quantization of nonnegative weights [C, A] to frequencies summing to 2^P,
    every entry >= 1.  Float weights are first rounded to int64 multiples of 2^-40 of their row sum;
    everything after that is integer arithmetic, so any device gives the same table for the same
    weights.  Entries whose share is below one slot get 1; the others get floor(w * budget / total)
    and the leftover slots go to the largest remainders (ties to the lower index)."""
    assert 8 <= P <= 15
    w = _to_weights(w)
    if w.ndim == 1:
        w = w[None]
    C, A = w.shape
    M = 1 << P
    assert 2 <= A <= M
    tot = w.sum(1, keepdim=True)
    w = torch.where(tot == 0, torch.ones_like(w), w)
    big = int(w.sum(1).max())
    if big > 2**46:                                   # keep w * M inside int64
        shift = big.bit_length() - 46
        w = (w >> shift) + (w > 0).to(torch.int64)
    tot = w.sum(1, keepdim=True)
    pinned = w * M < tot
    while True:
        Z = pinned.sum(1, keepdim=True)
        wb = torch.where(pinned, torch.zeros_like(w), w)
        tb = wb.sum(1, keepdim=True).clamp(min=1)
        budget = M - Z
        new = pinned | (wb * budget < tb)
        if torch.equal(new, pinned):
            break
        pinned = new
    num = wb * budget
    f = torch.where(pinned, torch.ones_like(w), num // tb)
    rem = torch.where(pinned, torch.full_like(w, -1), num % tb)
    R = M - f.sum(1, keepdim=True)                    # 0 <= R < number of unpinned entries
    idx = torch.arange(A, device=w.device, dtype=torch.int64)
    key = rem * 512 + (511 - idx)                     # distinct keys: remainder desc, index asc
    order = torch.argsort(key, dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, idx.expand(C, A).contiguous())
    f = f + ((rank < R) & ~pinned).to(torch.int64)
    assert bool((f.sum(1) == M).all()) and int(f.min()) >= 1
    return f.to(torch.int32)


def _upper_tail(z: Tensor, kind: str) -> Tensor:
    """P(Z > z) for the standard Gaussian or Laplace, accurate in the tails (float64)."""
    if kind == "gauss":
        return 0.5 * torch.special.erfc(z / math.sqrt(2.0))
    if kind == "laplace":
        return torch.where(z >= 0, 0.5 * torch.exp(-z), 1.0 - 0.5 * torch.exp(z))
    raise ValueError(kind)


def discretized_pmf(scales, A: int, center: Optional[float] = None, kind: str = "gauss",
                    floor: float = 0.0) -> Tensor:
    """float64 [C, A] on the CPU: probability that a value with density kind(0, scale) falls in the unit
    bin of each symbol (symbol a <-> value a - center); the two edge symbols absorb the tails (the
    caller clamps).  `floor` mixes in a uniform share (heavy-tail insurance)."""
    scales = torch.as_tensor(scales, dtype=torch.float64).reshape(-1, 1).cpu()
    center = (A - 1) / 2.0 if center is None else float(center)
    a = torch.arange(A, dtype=torch.float64)[None, :]
    lo = (a - center - 0.5) / scales
    hi = (a - center + 0.5) / scales
    up_lo, up_hi = _upper_tail(lo, kind), _upper_tail(hi, kind)       # P(Z > lo), P(Z > hi)
    dn_lo, dn_hi = _upper_tail(-lo, kind), _upper_tail(-hi, kind)     # P(Z < lo), P(Z < hi)
    # P(lo < Z <= hi) from the nearer tail
    p = torch.where(lo >= 0, up_lo - up_hi, torch.where(hi <= 0, dn_hi - dn_lo, 1.0 - dn_lo - up_hi))
    p[:, 0] = torch.where(hi[:, 0] <= 0, dn_hi[:, 0], 1.0 - up_hi[:, 0])
    p[:, -1] = torch.where(lo[:, -1] >= 0, up_lo[:, -1], 1.0 - dn_lo[:, -1])
    p = p.clamp(min=0)
    p = p / p.sum(1, keepdim=True)
    if floor > 0:
        p = (1.0 - floor) * p + floor / A
    return p


def model_tables(scales, A: int, P: int, center: Optional[float] = None, kind: str = "gauss",
                 floor: float = 0.0) -> Tensor:
    """int32 [C, A] (CPU) for discretized Gaussian/Laplace models with one scale per class: float64 math
    on the CPU, then integer quantization.  Build banks once at start-up (e.g. 256 log-spaced scales)
    and index them by a transmitted scale index: both ends then hold identical integers."""
    return quantize_weights(discretized_pmf(scales, A, center, kind, floor), P)


def histogram_tables(counts: Tensor, P: int, prior: int = 0) -> Tensor:
    """int32 [C, A] from integer histograms [C, A] (integer arithmetic only: every device gives the same
    table).  `prior` adds a pseudo-count to every bin."""
    return quantize_weights(counts.to(torch.int64) + int(prior), P)


def ideal_bits(symbols: Tensor, classes, tables: RansTables, p: Optional[Tensor] = None) -> float:
    """-sum log2 q(symbol) under the quantized table (or under float probabilities p [C, A] if given)."""
    sym, cls = _flat_symbols_classes(symbols, classes, tables, device=tables.device)
    lb = tables.bits().to(tables.device) if p is None else -torch.log2(p.to(tables.device).double())
    return float(lb[cls.long(), sym.long()].sum())


# ---------------------------------------------------------------------------------------------
# Class maps
# ---------------------------------------------------------------------------------------------

def _shape2(shape) -> Tuple[int, int]:
    if isinstance(shape, int):
        return shape, 1
    shape = tuple(shape)
    if len(shape) == 0:
        return 1, 1
    if len(shape) == 1:
        return shape[0], 1
    rows = 1
    for s in shape[:-1]:
        rows *= s
    return rows, shape[-1]


def _parse_classes(classes, n_rows: int, K: int, device):
    """-> (row, col, full) int32 tensors or None; class(i, j) = row[i] + col[j], or full[i, j].
    classes: None (class 0) | ("col", t[K]) | ("row", t[n_rows]) | ("full", t[n_rows, K]) |
    (row_or_None, col_or_None) | a Tensor: 1-D of length K -> per column, of length n_rows -> per row
    (error if K == n_rows), with n_rows * K elements -> per symbol."""
    row = col = full = None
    if classes is None:
        pass
    elif isinstance(classes, tuple) and len(classes) == 2 and isinstance(classes[0], str):
        kind, t = classes
        t = t.to(device=device, dtype=torch.int32).reshape(-1).contiguous()
        if kind == "col":
            assert t.numel() == K, "per-column classes need K entries"
            col = t
        elif kind == "row":
            assert t.numel() == n_rows, "per-row classes need n_rows entries"
            row = t
        elif kind == "full":
            assert t.numel() == n_rows * K
            full = t
        else:
            raise ValueError(kind)
    elif isinstance(classes, tuple):
        r, c = classes
        if r is not None:
            row = r.to(device=device, dtype=torch.int32).reshape(-1).contiguous()
            assert row.numel() == n_rows
        if c is not None:
            col = c.to(device=device, dtype=torch.int32).reshape(-1).contiguous()
            assert col.numel() == K
    else:
        t = classes.to(device=device, dtype=torch.int32)
        if t.numel() == n_rows * K and (t.ndim == 2 or (n_rows != 1 and K != 1)):
            full = t.reshape(-1).contiguous()
        elif t.numel() == K and t.numel() != n_rows:
            col = t.reshape(-1).contiguous()
        elif t.numel() == n_rows and t.numel() != K:
            row = t.reshape(-1).contiguous()
        else:
            raise ValueError("ambiguous classes tensor; pass ('col', t) or ('row', t)")
    return row, col, full


def _flat_symbols_classes(symbols: Tensor, classes, tables: RansTables, device):
    n_rows, K = _shape2(symbols.shape)
    sym = symbols.reshape(-1).to(device=device, dtype=torch.int64).clamp(0, tables.A - 1)
    row, col, full = _parse_classes(classes, n_rows, K, device)
    n = sym.numel()
    if full is not None:
        cls = full.long()
    else:
        i = torch.arange(n, device=device, dtype=torch.int64)
        cls = torch.zeros(n, device=device, dtype=torch.int64)
        if row is not None:
            cls = cls + row.long()[i // K]
        if col is not None:
            cls = cls + col.long()[i % K]
    return sym, cls


# ---------------------------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------------------------

@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _popc(v):
    """Population count of int32 values (SWAR on uint32; plain Triton, LLVM folds it to v_bcnt/popc)."""
    u = v.to(tl.uint32, bitcast=True)
    u = u - ((u >> 1) & 0x55555555)
    u = (u & 0x33333333) + ((u >> 2) & 0x33333333)
    u = (u + (u >> 4)) & 0x0F0F0F0F
    u = (u * 0x01010101) >> 24
    return u.to(tl.int32, bitcast=True)


@triton.jit
def _ballot(flag, g, G: tl.constexpr):
    """flag [R, G] -> (rank [R, G] = number of set flags before the lane in its row, count [R])."""
    if G <= 32:
        bits = tl.reduce(flag.to(tl.int32) << g[None, :], 1, _or)
        rank = _popc(bits[:, None] & ((1 << g[None, :]) - 1))
        cnt = _popc(bits)
    else:
        g64 = g.to(tl.int64)
        bits = tl.reduce(flag.to(tl.int64) << g64[None, :], 1, _or)
        below = bits[:, None] & ((tl.full([1, G], 1, tl.int64) << g64[None, :]) - 1)
        rank = _popc((below & 0xFFFFFFFF).to(tl.int32)) + _popc((below >> 32).to(tl.int32))
        cnt = _popc((bits & 0xFFFFFFFF).to(tl.int32)) + _popc((bits >> 32).to(tl.int32))
    return rank, cnt


@triton.jit
def _locate(t, lane, L, K: tl.constexpr, NR: tl.constexpr, ORDER: tl.constexpr):
    """Step t of a lane -> (position in the coding order, memory index of the symbol, row, column).
    ORDER 0: row-major coding order (position = memory index); ORDER 1: column-major (NR rows)."""
    i = t * L + lane
    if ORDER == 0:
        return i, i, i // K, i % K
    else:
        r = i % NR
        j = i // NR
        return i, r * K + j, r, j


@triton.jit
def _class_part(t, lane, n, L, row_ptr, col_ptr, full_ptr, K: tl.constexpr, NR: tl.constexpr,
                ORDER: tl.constexpr, HAS_ROW: tl.constexpr, HAS_COL: tl.constexpr, HAS_FULL: tl.constexpr,
                COL_FIXED: tl.constexpr):
    """Class of the symbols of step t, without the lane-constant column part (COL_FIXED)."""
    i, a, r, j = _locate(t, lane, L, K, NR, ORDER)
    valid = (i < n) & (t >= 0)
    c = tl.zeros_like(i)
    if HAS_FULL:
        c = tl.load(full_ptr + a, mask=valid, other=0)
    else:
        if HAS_ROW:
            c += tl.load(row_ptr + r, mask=valid, other=0)
        if HAS_COL:
            if COL_FIXED:
                pass
            else:
                c += tl.load(col_ptr + j, mask=valid, other=0)
    return c


@triton.jit
def _enc_fetch(t, lane, n, L, sym_ptr, row_ptr, col_ptr, full_ptr, A: tl.constexpr, K: tl.constexpr,
               NR: tl.constexpr, ORDER: tl.constexpr, HAS_ROW: tl.constexpr, HAS_COL: tl.constexpr,
               HAS_FULL: tl.constexpr, COL_FIXED: tl.constexpr):
    i, a, r, j = _locate(t, lane, L, K, NR, ORDER)
    valid = (i < n) & (t >= 0)
    s = tl.load(sym_ptr + a, mask=valid, other=0).to(tl.int32)
    s = tl.minimum(tl.maximum(s, 0), A - 1)
    c = _class_part(t, lane, n, L, row_ptr, col_ptr, full_ptr, K, NR, ORDER, HAS_ROW, HAS_COL, HAS_FULL,
                    COL_FIXED)
    return s, c


@triton.jit
def _enc_gather(s, c, colfix, t, lane, n, L, enc_ptr, A: tl.constexpr):
    i = t * L + lane
    valid = (i < n) & (t >= 0)
    # masked lanes get the entry of f = 1 (rcp = 2^32 - 1, bias = 0): harmless, never used
    return tl.load(enc_ptr + (c + colfix) * A + s, mask=valid, other=281479271677951)


@triton.jit
def _enc_step(x, base, e, t, tcut, lane, g, n, L, scratch_ptr, sbase,
              P: tl.constexpr, G: tl.constexpr, TAILCHK: tl.constexpr):
    if TAILCHK:
        valid = (t * L + lane < n) & (t < tcut)
    else:                                       # main loop: t <= T - 2, every lane holds a symbol
        valid = tl.full(lane.shape, 1, tl.int1)
    rcp = e.to(tl.uint32)                       # low word: reciprocal of f
    hi = (e >> 32).to(tl.int32)                 # high word: bias | f << 16
    bias = hi & 0xFFFF
    f = hi >> 16
    emit = valid & (x >= (f << (31 - P)))
    rank, cnt = _ballot(emit, g, G)
    tl.store(scratch_ptr + (sbase + base)[:, None] + rank, (x & 0xFFFF).to(tl.uint16), mask=emit)
    base = base + cnt
    x = tl.where(emit, x >> 16, x)
    # q = x // f by the exact reciprocal (x < 2^31); shift = floor(log2(f - 1)) for f >= 2, else 0
    fm1 = (f - 1).to(tl.float32).to(tl.int32, bitcast=True)
    sh = tl.maximum((fm1 >> 23) - 127, 0)
    q = (tl.umulhi(x.to(tl.uint32, bitcast=True), rcp) >> sh.to(tl.uint32)).to(tl.int32, bitcast=True)
    xn = x + bias + q * ((1 << P) - f)
    x = tl.where(valid, xn, x)
    return x, base


@triton.jit
def _rans_encode_kernel(sym_ptr, row_ptr, col_ptr, full_ptr, enc_ptr, scratch_ptr, pay32_ptr,
                        n, L, T, cap, counts_off, states_off, hdr0,
                        P: tl.constexpr, A: tl.constexpr, K: tl.constexpr, NR: tl.constexpr,
                        ORDER: tl.constexpr, G: tl.constexpr, R: tl.constexpr, TAIL: tl.constexpr,
                        HAS_ROW: tl.constexpr, HAS_COL: tl.constexpr, HAS_FULL: tl.constexpr,
                        COL_FIXED: tl.constexpr, STRIDED: tl.constexpr, PEEL_: tl.constexpr,
                        UNROLL: tl.constexpr):
    pid = tl.program_id(0)
    srow = pid * R + tl.arange(0, R)                          # stream ids [R]
    g = tl.arange(0, G)
    if STRIDED:
        lane = srow[:, None] + (L // G) * g[None, :]          # stream s = lanes s, s + S, s + 2S, ...
    else:
        lane = srow[:, None] * G + g[None, :]                 # stream s = lanes sG .. sG + G - 1
    sbase = srow * cap
    colfix = tl.zeros_like(lane)
    if COL_FIXED:
        colfix = tl.load(col_ptr + lane % K)
    # raw tail: the last TAIL symbols of the lane are the low digits of the initial state
    nl = tl.where(lane < n, (n - 1 - lane) // L + 1, 0)
    tcut = nl - TAIL
    v = tl.zeros_like(lane)
    pw = 1
    for jt in tl.static_range(TAIL):
        tj = nl - 1 - jt
        _ij, aj, _rj, _cj = _locate(tj, lane, L, K, NR, ORDER)
        s = tl.load(sym_ptr + aj, mask=tj >= 0, other=0).to(tl.int32)
        v += tl.minimum(tl.maximum(s, 0), A - 1) * pw
        pw = pw * A
    x = v + 32768
    base = tl.zeros([R], tl.int32)
    # software pipeline: table entries one step ahead, symbols (and class parts) two steps ahead
    s1, c1 = _enc_fetch(T - 1, lane, n, L, sym_ptr, row_ptr, col_ptr, full_ptr, A, K, NR, ORDER, HAS_ROW,
                        HAS_COL, HAS_FULL, COL_FIXED)
    e = _enc_gather(s1, c1, colfix, T - 1, lane, n, L, enc_ptr, A)
    s1, c1 = _enc_fetch(T - 2, lane, n, L, sym_ptr, row_ptr, col_ptr, full_ptr, A, K, NR, ORDER, HAS_ROW,
                        HAS_COL, HAS_FULL, COL_FIXED)
    t_lo = tl.maximum(T - PEEL_, 0)
    for tt in range(0, T - t_lo):            # the last steps, where lanes skip their raw tail
        t = T - 1 - tt
        e_next = _enc_gather(s1, c1, colfix, t - 1, lane, n, L, enc_ptr, A)
        s1, c1 = _enc_fetch(t - 2, lane, n, L, sym_ptr, row_ptr, col_ptr, full_ptr, A, K, NR, ORDER, HAS_ROW,
                            HAS_COL, HAS_FULL, COL_FIXED)
        x, base = _enc_step(x, base, e, t, tcut, lane, g, n, L, scratch_ptr, sbase, P, G, True)
        e = e_next
    for tt in tl.range(0, t_lo, loop_unroll_factor=UNROLL):
        t = t_lo - 1 - tt
        e_next = _enc_gather(s1, c1, colfix, t - 1, lane, n, L, enc_ptr, A)
        s1, c1 = _enc_fetch(t - 2, lane, n, L, sym_ptr, row_ptr, col_ptr, full_ptr, A, K, NR, ORDER, HAS_ROW,
                            HAS_COL, HAS_FULL, COL_FIXED)
        x, base = _enc_step(x, base, e, t, tcut, lane, g, n, L, scratch_ptr, sbase, P, G, False)
        e = e_next
    tl.store(pay32_ptr + states_off + lane, x)
    tl.store(pay32_ptr + counts_off + srow, base)
    if pid == 0:
        tl.store(pay32_ptr + 0, hdr0)
        tl.store(pay32_ptr + 1, L)
        tl.store(pay32_ptr + 2, n)


@triton.jit
def _rans_compact_kernel(scratch_ptr, pay16_ptr, pay32_ptr, S, cap, counts_off, data_off16, limit16,
                         S_P2: tl.constexpr, CH: tl.constexpr, NSPLIT: tl.constexpr):
    s = tl.program_id(0)
    split = tl.program_id(1)
    j = tl.arange(0, S_P2)
    cnts = tl.load(pay32_ptr + counts_off + j, mask=j < S, other=0)
    start = tl.sum(tl.where(j < s, cnts, 0), axis=0)
    cnt = tl.sum(tl.where(j == s, cnts, 0), axis=0)
    if s == 0:
        if split == 0:
            tl.store(pay32_ptr + 3, tl.sum(cnts, axis=0))
    nch = (cnt + CH - 1) // CH
    for c in range(split, nch, NSPLIT):
        o = c * CH + tl.arange(0, CH)
        dst = data_off16 + start + o
        m = (o < cnt) & (dst < limit16)
        v = tl.load(scratch_ptr + s * cap + o, mask=m)
        tl.store(pay16_ptr + dst, v, mask=m)


@triton.jit
def _dec_step(x, ptr, win, cls, sym_prev, t, tcut, lane, g, n, L, pay16_ptr, dec_ptr, symt_ptr,
              enc_ptr, out_ptr, row_ptr, col_ptr, full_ptr, colfix,
              P: tl.constexpr, A: tl.constexpr, K: tl.constexpr, NR: tl.constexpr, ORDER: tl.constexpr,
              G: tl.constexpr, HAS_ROW: tl.constexpr, HAS_COL: tl.constexpr, HAS_FULL: tl.constexpr,
              COL_FIXED: tl.constexpr, MODE: tl.constexpr, WINDOW: tl.constexpr, TAILCHK: tl.constexpr):
    i = t * L + lane
    if TAILCHK:
        valid = (i < n) & (t < tcut)
    else:                                       # main loop: t <= T - 2, every lane holds a symbol
        valid = tl.full(lane.shape, 1, tl.int1)
    slot = x & ((1 << P) - 1)
    idx = ((cls + colfix) << P) + slot
    if MODE == 0:      # packed: sym | f << 8 | bias << 20
        e = tl.load(dec_ptr + idx, mask=valid, other=0)
    elif MODE == 1:    # wide: f | bias << 16, sym separate
        e = tl.load(dec_ptr + idx, mask=valid, other=0)
        sym = tl.load(symt_ptr + idx, mask=valid, other=0).to(tl.int32)
    else:              # split: sym from the slot table, then f | cum << 16 from the [C, A] table
        sym = tl.load(symt_ptr + idx, mask=valid, other=0).to(tl.int32)
    # next step's class and the previous step's symbol store, issued behind this step's table load
    cls_next = _class_part(t + 1, lane, n, L, row_ptr, col_ptr, full_ptr, K, NR, ORDER, HAS_ROW, HAS_COL,
                           HAS_FULL, COL_FIXED)
    ip, ap, _rp, _cp = _locate(t - 1, lane, L, K, NR, ORDER)
    vprev = (ip >= 0) & (ip < n)
    if TAILCHK:
        vprev = vprev & (t - 1 < tcut)
    tl.store(out_ptr + ap, sym_prev.to(out_ptr.dtype.element_ty), mask=vprev)
    if MODE == 0:
        sym = e & 0xFF
        f = (e >> 8) & 0xFFF
        b = (e >> 20) & 0xFFF
    elif MODE == 1:
        f = e & 0xFFFF
        b = e >> 16
    else:
        e = tl.load(enc_ptr + (cls + colfix) * A + sym, mask=valid, other=0)
        f = e & 0xFFFF
        b = slot - (e >> 16)
    xn = f * (x >> P) + b
    x = tl.where(valid, xn, x)
    need = valid & (x < 32768)
    rank, cnt = _ballot(need, g, G)
    if WINDOW:
        # the G words below the stream pointer were prefetched last step; this step takes the last cnt
        w = tl.gather(win, tl.minimum(G - cnt[:, None] + rank, G - 1), 1)
        ptr = ptr - cnt
        win = tl.load(pay16_ptr + (ptr[:, None] - G + g[None, :])).to(tl.int32)
    else:
        ptr = ptr - cnt
        w = tl.load(pay16_ptr + ptr[:, None] + rank, mask=need, other=0).to(tl.int32)
    x = tl.where(need, (x << 16) | w, x)
    return x, ptr, win, cls_next, sym


@triton.jit
def _rans_decode_kernel(pay16_ptr, pay32_ptr, dec_ptr, symt_ptr, enc_ptr, out_ptr,
                        row_ptr, col_ptr, full_ptr, ok_ptr,
                        n, L, T, S, counts_off, states_off, data_off16,
                        P: tl.constexpr, A: tl.constexpr, K: tl.constexpr, NR: tl.constexpr,
                        ORDER: tl.constexpr, G: tl.constexpr, R: tl.constexpr, S_P2: tl.constexpr,
                        TAIL: tl.constexpr, HAS_ROW: tl.constexpr, HAS_COL: tl.constexpr,
                        HAS_FULL: tl.constexpr, COL_FIXED: tl.constexpr, MODE: tl.constexpr,
                        WINDOW: tl.constexpr, CHECK: tl.constexpr, STRIDED: tl.constexpr,
                        PEEL_: tl.constexpr, UNROLL: tl.constexpr):
    pid = tl.program_id(0)
    srow = pid * R + tl.arange(0, R)
    g = tl.arange(0, G)
    if STRIDED:
        lane = srow[:, None] + (L // G) * g[None, :]
    else:
        lane = srow[:, None] * G + g[None, :]
    # stream start = data offset + exclusive prefix of the word counts (S <= S_P2 counts, one load)
    j = tl.arange(0, S_P2)
    cnts = tl.load(pay32_ptr + counts_off + j, mask=j < S, other=0)
    before = tl.sum(tl.where(j[None, :] < srow[:, None], cnts[None, :], 0), axis=1)     # [R]
    mine = tl.sum(tl.where(j[None, :] == srow[:, None], cnts[None, :], 0), axis=1)
    lo = data_off16 + before
    ptr = lo + mine                                       # one past the last word of each stream
    # (the window may reach below the stream start: those words are never selected; data_off16 >= G)
    win = tl.load(pay16_ptr + (ptr[:, None] - G + g[None, :])).to(tl.int32)
    x = tl.load(pay32_ptr + states_off + lane)
    nl = tl.where(lane < n, (n - 1 - lane) // L + 1, 0)
    tcut = nl - TAIL
    colfix = tl.zeros_like(lane)
    if COL_FIXED:
        colfix = tl.load(col_ptr + lane % K)
    cls = _class_part(0, lane, n, L, row_ptr, col_ptr, full_ptr, K, NR, ORDER, HAS_ROW, HAS_COL, HAS_FULL,
                      COL_FIXED)
    sym = tl.zeros_like(lane)
    t_lo = tl.maximum(T - PEEL_, 0)
    for t in tl.range(0, t_lo, loop_unroll_factor=UNROLL):
        x, ptr, win, cls, sym = _dec_step(x, ptr, win, cls, sym, t, tcut, lane, g, n, L, pay16_ptr,
                                          dec_ptr, symt_ptr, enc_ptr, out_ptr, row_ptr, col_ptr, full_ptr,
                                          colfix, P, A, K, NR, ORDER, G, HAS_ROW, HAS_COL, HAS_FULL, COL_FIXED, MODE, WINDOW,
                                          False)
    for t in range(t_lo, T):
        x, ptr, win, cls, sym = _dec_step(x, ptr, win, cls, sym, t, tcut, lane, g, n, L, pay16_ptr,
                                          dec_ptr, symt_ptr, enc_ptr, out_ptr, row_ptr, col_ptr, full_ptr,
                                          colfix, P, A, K, NR, ORDER, G, HAS_ROW, HAS_COL, HAS_FULL, COL_FIXED, MODE, WINDOW,
                                          True)
    il, al, _rl, _cl = _locate(T - 1, lane, L, K, NR, ORDER)
    tl.store(out_ptr + al, sym.to(out_ptr.dtype.element_ty), mask=(il < n) & (T - 1 < tcut))
    # raw tail from the final state
    v = x - 32768
    for jj in tl.static_range(TAIL):
        tj = nl - 1 - jj
        _ij, aj, _rj, _cj = _locate(tj, lane, L, K, NR, ORDER)
        tl.store(out_ptr + aj, (v % A).to(out_ptr.dtype.element_ty), mask=tj >= 0)
        v = v // A
    if CHECK:
        # integrity: final state in [2^15, 2^15 + A^TAIL), every stream fully consumed
        bad = tl.sum(tl.sum(((x < 32768) | (v != 0)).to(tl.int32), axis=1) + (ptr != lo).to(tl.int32), axis=0)
        tl.atomic_add(ok_ptr, bad)


# ---------------------------------------------------------------------------------------------
# Host wrappers
# ---------------------------------------------------------------------------------------------

_DUMMY = {}


def _hdr0(P: int, G: int, flags: int) -> int:
    """flags: bit 0 = column coding order, bit 1 = strided stream lanes."""
    v = 0x52 | (VERSION << 8) | (P << 16) | ((G.bit_length() - 1) << 24) | (flags << 28)
    return v - 2**32 if v >= 2**31 else v


def _coding_perm(n_rows: int, K: int, order: str) -> Optional[Tensor]:
    """Memory index of each coding position (None for the row order: identity)."""
    if order == "row":
        return None
    i = torch.arange(n_rows * K, dtype=torch.int64)
    return (i % n_rows) * K + i // n_rows


def _dummy(device):
    key = str(device)
    if key not in _DUMMY:
        _DUMMY[key] = torch.zeros(1, dtype=torch.int32, device=device)
    return _DUMMY[key]


def _launch_cfg(layout: Layout, R: int):
    R = max(1, min(R, layout.S))
    while layout.S % R:
        R //= 2
    num_warps = max(1, (R * layout.G) // _WARP)
    return R, num_warps


def rans_encode(symbols: Tensor, classes, tables: RansTables, lanes: Optional[int] = None, G: int = 32,
           R: int = 1, payload: Optional[Tensor] = None, scratch: Optional[Tensor] = None,
           sync: bool = True, order: str = "row", stream_lanes: str = "consecutive", _events=None):
    """Encode integer symbols in [0, A) on the GPU (any int dtype; the last dim is K, the others are
    rows; values outside [0, A) are clamped).  classes: None | ("col", c[K]) | ("row", c[rows]) |
    (row_or_None, col_or_None) for class = row[i] + col[j] | ("full", c[rows, K]).
    payload: optional preallocated uint8 buffer; its size is the capacity (default and minimum safe:
    max_payload_bytes(n, lanes)).  A smaller buffer is allowed: if the message does not fit, the bytes
    past the buffer are dropped and used_bytes > payload.numel() tells the caller to fall back.
    order: "row" codes the symbols in memory order (best for per-row classes); "col" codes them
    column by column (with L dividing n_rows all lanes of a step share one column, so a per-column
    table is read by the whole GPU at once: much better cache locality for per-column classes).
    decode must be given the same order.
    stream_lanes: "consecutive" (stream s = lanes sG .. sG+G-1, coalesced memory access) or "strided"
    (stream s = lanes s, s+S, s+2S, ...: with per-column classes and S a multiple of K every lane of a
    stream, hence of a program, uses one table, which then fits in an H100 SM's L1; memory access is
    strided).  decode must be given the same value.
    Returns (payload, used_bytes).  sync=True: used_bytes is a Python int (one device->host copy of 4
    bytes, the only host synchronization).  sync=False: a 0-d int64 device tensor, no sync."""
    device = symbols.device
    assert device.type == "cuda", "encode runs on the GPU; use encode_reference on the CPU"
    n_rows, K = _shape2(symbols.shape)
    n = n_rows * K
    assert 1 <= n < 2**31 - 2**20
    lay = make_layout(n, lanes, G)
    R, num_warps = _launch_cfg(lay, R)
    sym = symbols.reshape(-1)
    if not sym.is_contiguous():
        sym = sym.contiguous()
    row, col, full = _parse_classes(classes, n_rows, K, device)
    assert order in ("row", "col") and stream_lanes in ("consecutive", "strided")
    ORDER = 0 if order == "row" else 1
    STRIDED = stream_lanes == "strided"
    col_fixed = ORDER == 0 and col is not None and full is None and lay.L % K == 0
    if payload is None:
        payload = torch.empty(lay.capacity, dtype=torch.uint8, device=device)
    assert payload.dtype == torch.uint8 and payload.is_contiguous()
    assert payload.numel() >= lay.data_off + 16 and payload.numel() % 4 == 0
    cap = lay.G * lay.T
    if scratch is None or scratch.numel() < lay.S * cap:
        scratch = torch.empty(lay.S * cap, dtype=torch.uint16, device=device)
    pay32 = payload.view(torch.int32)
    pay16 = payload.view(torch.uint16)
    d = _dummy(device)
    hdr0 = _hdr0(tables.P, lay.G, ORDER | (int(STRIDED) << 1))
    if _events is not None:
        _events[0].record()
    _rans_encode_kernel[(lay.S // R,)](
        sym, row if row is not None else d, col if col is not None else d, full if full is not None else d,
        tables.enc64, scratch, pay32,
        n, lay.L, lay.T, cap, lay.counts_off, lay.states_off, hdr0,
        P=tables.P, A=tables.A, K=K, NR=n_rows if ORDER else 1, ORDER=ORDER, G=lay.G, R=R, TAIL=tables.tail,
        HAS_ROW=row is not None, HAS_COL=col is not None, HAS_FULL=full is not None, COL_FIXED=col_fixed,
        STRIDED=STRIDED, PEEL_=PEEL, UNROLL=_UNROLL_ENC, num_warps=num_warps)
    if _events is not None:
        _events[1].record()
    _rans_compact_kernel[(lay.S, 4)](scratch, pay16, pay32, lay.S, cap, lay.counts_off, lay.data_off // 2,
                                     payload.numel() // 2, S_P2=triton.next_power_of_2(lay.S), CH=1024,
                                     NSPLIT=4, num_warps=4)
    if _events is not None:
        _events[2].record()
    if sync:
        used = 2 * int(pay32[3].item()) + lay.data_off       # the one host synchronization
    else:
        used = pay32[3].to(torch.int64) * 2 + lay.data_off
    return payload, used


def rans_decode(payload: Tensor, shape, classes, tables: RansTables, lanes: Optional[int] = None, G: int = 32,
           R: int = 1, out: Optional[Tensor] = None, dtype=torch.uint8, check: bool = False,
           order: str = "row", stream_lanes: str = "consecutive", window: Optional[bool] = None,
           _events=None) -> Tensor:
    """Inverse of encode: payload (any dtype, viewed as bytes; only the first used_bytes are read) ->
    symbols of `shape` (uint8 by default).  lanes/G must match the encoder's (same default rule from n).
    No host synchronization unless check=True, which raises if a lane did not end in the tail range or
    a stream was not consumed exactly (a cheap integrity check of payload, tables and classes)."""
    device = payload.device
    n_rows, K = _shape2(shape)
    n = n_rows * K
    lay = make_layout(n, lanes, G)
    R, num_warps = _launch_cfg(lay, R)
    row, col, full = _parse_classes(classes, n_rows, K, device)
    assert order in ("row", "col") and stream_lanes in ("consecutive", "strided")
    ORDER = 0 if order == "row" else 1
    STRIDED = stream_lanes == "strided"
    col_fixed = ORDER == 0 and col is not None and full is None and lay.L % K == 0
    if out is None:
        out = torch.empty(n, dtype=dtype, device=device)
    assert out.numel() == n and out.is_contiguous()
    pay8 = payload.reshape(-1)
    if pay8.dtype != torch.uint8:
        pay8 = pay8.view(torch.uint8)
    pay32 = pay8[: pay8.numel() // 4 * 4].view(torch.int32)
    pay16 = pay8[: pay8.numel() // 2 * 2].view(torch.uint16)
    d = _dummy(device)
    ok = torch.zeros(1, dtype=torch.int32, device=device) if check else d
    mode = {"packed": 0, "wide": 1, "split": 2}[tables.dec_mode]
    window = _HAS_GATHER if window is None else bool(window)
    if _events is not None:
        _events[0].record()
    _rans_decode_kernel[(lay.S // R,)](
        pay16, pay32, tables.dec, tables.sym, tables.enc, out,
        row if row is not None else d, col if col is not None else d, full if full is not None else d, ok,
        n, lay.L, lay.T, lay.S, lay.counts_off, lay.states_off, lay.data_off // 2,
        P=tables.P, A=tables.A, K=K, NR=n_rows if ORDER else 1, ORDER=ORDER, G=lay.G, R=R,
        S_P2=triton.next_power_of_2(lay.S), TAIL=tables.tail, HAS_ROW=row is not None, HAS_COL=col is not None,
        HAS_FULL=full is not None, COL_FIXED=col_fixed, MODE=mode, WINDOW=window, CHECK=bool(check),
        STRIDED=STRIDED, PEEL_=PEEL, UNROLL=_UNROLL_DEC, num_warps=num_warps)
    if _events is not None:
        _events[1].record()
    if check:
        bad = int(ok.item())
        if bad:
            raise RuntimeError(f"rANS decode integrity check failed ({bad} lanes/streams)")
    if isinstance(shape, int):
        return out
    return out.view(tuple(shape))


# ---------------------------------------------------------------------------------------------
# Pure-torch reference (CPU, int64, vectorized over lanes): the same bytes, slowly
# ---------------------------------------------------------------------------------------------

def _stream_of_lane(L: int, G: int, stream_lanes: str) -> Tuple[Tensor, Tensor]:
    """(stream id, position within the stream) of every lane."""
    lane = torch.arange(L, dtype=torch.int64)
    S = L // G
    if stream_lanes == "strided":
        return lane % S, lane // S
    return lane // G, lane % G


def encode_reference(symbols: Tensor, classes, tables: RansTables, lanes: Optional[int] = None,
                     G: int = 32, order: str = "row", stream_lanes: str = "consecutive") -> Tuple[Tensor, int]:
    cpu = torch.device("cpu")
    sym, cls = _flat_symbols_classes(symbols.cpu(), classes, tables, cpu)
    n_rows, K = _shape2(symbols.shape)
    perm = _coding_perm(n_rows, K, order)
    if perm is not None:
        sym, cls = sym[perm], cls[perm]
    n = sym.numel()
    lay = make_layout(n, lanes, G)
    P, A, M, m = tables.P, tables.A, tables.M, tables.tail
    freq = tables.freq.long().cpu()
    cum = tables.cum.long().cpu()
    L, T, S, G = lay.L, lay.T, lay.S, lay.G
    lane = torch.arange(L, dtype=torch.int64)
    nl = torch.where(lane < n, (n - 1 - lane) // L + 1, torch.zeros_like(lane))
    tcut = nl - m
    v = torch.zeros(L, dtype=torch.int64)
    for j in range(m):
        tj = nl - 1 - j
        ok = tj >= 0
        v = v + torch.where(ok, sym[(tj * L + lane).clamp(0, n - 1)], torch.zeros_like(v)) * A ** j
    x = v + LOW
    sid_of, gpos = _stream_of_lane(L, G, stream_lanes)
    out_sid, out_w = [], []
    for t in reversed(range(T)):
        i = t * L + lane
        valid = (i < n) & (t < tcut)
        ic = i.clamp(max=n - 1)
        s = sym[ic]
        c_ = cls[ic]
        f = torch.where(valid, freq[c_, s], torch.ones_like(s))
        cm = torch.where(valid, cum[c_, s], torch.zeros_like(s))
        emit = valid & (x >= (f << (31 - P)))
        # within a step, a stream's words go in the order of the lanes' positions in the stream
        key = (sid_of * G + gpos)[emit]
        o = torch.argsort(key)
        out_sid.append(sid_of[emit][o])
        out_w.append((x[emit] & 0xFFFF)[o])
        x = torch.where(emit, x >> 16, x)
        x = torch.where(valid, (x // f) * M + x % f + cm, x)
    sid = torch.cat(out_sid)
    words = torch.cat(out_w)
    words = words[torch.sort(sid, stable=True).indices]
    counts = torch.bincount(sid, minlength=S)
    W = int(words.numel())
    used = lay.data_off + 2 * W
    payload = torch.zeros(lay.capacity, dtype=torch.uint8)
    p32 = payload.view(torch.int32)
    p32[0] = _hdr0(P, G, (0 if order == "row" else 1) | ((stream_lanes == "strided") << 1))
    p32[1], p32[2], p32[3] = L, n, W
    p32[lay.counts_off: lay.counts_off + S] = counts.to(torch.int32)
    p32[lay.states_off: lay.states_off + L] = x.to(torch.int32)
    w16 = torch.where(words >= 2**15, words - 2**16, words).to(torch.int16)
    payload[lay.data_off: lay.data_off + 2 * W] = w16.view(torch.uint8)
    return payload, used


def decode_reference(payload: Tensor, shape, classes, tables: RansTables, lanes: Optional[int] = None,
                     G: int = 32, check: bool = True, order: str = "row",
                     stream_lanes: str = "consecutive") -> Tensor:
    payload = payload.cpu().reshape(-1)
    if payload.dtype != torch.uint8:
        payload = payload.view(torch.uint8)
    n_rows, K = _shape2(shape)
    n = n_rows * K
    lay = make_layout(n, lanes, G)
    _, cls = _flat_symbols_classes(torch.zeros(n_rows, K, dtype=torch.int64), classes, tables,
                                   torch.device("cpu"))
    perm = _coding_perm(n_rows, K, order)
    if perm is not None:
        cls = cls[perm]
    P, A, M, m = tables.P, tables.A, tables.M, tables.tail
    freq = tables.freq.long().cpu()
    cum = tables.cum.long().cpu()
    incl = torch.cumsum(freq, 1)
    L, T, S, G = lay.L, lay.T, lay.S, lay.G
    p32 = payload[: payload.numel() // 4 * 4].view(torch.int32)
    counts = p32[lay.counts_off: lay.counts_off + S].long()
    x = p32[lay.states_off: lay.states_off + L].long() & 0xFFFFFFFF
    W = int(counts.sum())
    words = payload[lay.data_off: lay.data_off + 2 * W].view(torch.int16).long() & 0xFFFF
    lane = torch.arange(L, dtype=torch.int64)
    nl = torch.where(lane < n, (n - 1 - lane) // L + 1, torch.zeros_like(lane))
    tcut = nl - m
    start = torch.cumsum(counts, 0) - counts
    ptr = start + counts
    sid_of, gpos = _stream_of_lane(L, G, stream_lanes)
    out = torch.zeros(n, dtype=torch.int64)
    for t in range(T):
        i = t * L + lane
        valid = (i < n) & (t < tcut)
        c_ = cls[i.clamp(max=n - 1)]
        slot = x & (M - 1)
        s = torch.searchsorted(incl[c_], slot[:, None], right=True).squeeze(1).clamp(max=A - 1)
        x = torch.where(valid, freq[c_, s] * (x >> P) + slot - cum[c_, s], x)
        need = valid & (x < LOW)
        nm = torch.zeros(S, G, dtype=torch.int64)
        nm[sid_of, gpos] = need.long()
        rank = (torch.cumsum(nm, 1) - nm)[sid_of, gpos]
        ptr = ptr - nm.sum(1)
        pos = ptr[sid_of] + rank
        if bool(need.any()):
            x[need] = (x[need] << 16) | words[pos[need]]
        out[i[valid]] = s[valid]
    v = x - LOW
    for j in range(m):
        tj = nl - 1 - j
        ok = tj >= 0
        out[(tj * L + lane)[ok]] = (v % A)[ok]
        v = v // A
    if check:
        assert bool((x >= LOW).all()) and bool((v == 0).all()), "reference decode: bad final states"
        assert bool((ptr == start).all()), "reference decode: streams not fully consumed"
    if perm is not None:
        out2 = torch.empty_like(out)
        out2[perm] = out
        out = out2
    if isinstance(shape, int):
        return out
    return out.view(tuple(shape))

########################################
#   Boundary codecs (ECSQ)             #
########################################
# the boundary codecs

"""Boundary codecs of the pipeline: the forward leg (entropy-coded quantization in a learned eigenbasis) and the
gradient leg, two-ended.

Paste this file into the one-file training script (it needs torch; on a GPU it runs Triton kernels and CUDA/HIP
graphs, see "GPU fast path" below). It codes, per boundary b (between stages b and b + 1, K coordinates per
token, one message per pipeline microbatch), the forward leg (token table, eigenbasis, exact tokens 50256 and
outliers above 4 x the median RMS) and the gradient leg (eigenbasis refreshed every 50 steps), with the rates as parameters (ECSQ_SETTINGS["forward_bits"], ["gradient_bits"]: one value per boundary, 2 to 4).

Forward leg (packed on stage b, unpacked on stage b + 1). Tokens whose id is in exact_tokens, or whose coordinate RMS
exceeds exact_outliers times the median token RMS of the message, cross exactly in bf16 (the sender lists the
outliers that are not exact-token ids; the receiver reads the ids itself). Every other token sends the difference
to its entry of the boundary's token table (running mean of the decoded values per token id, decayed by table_decay
once per step), rotated into the eigenbasis of the running covariance of the decoded residuals, rounded with ONE
step for the message. Gradient leg (packed on stage b + 1, unpacked on stage b): the gradients rotated into the
eigenbasis of the running covariance of the decoded gradients (refreshed every klt_every steps), rounded with one
step, RMS x 2^offset, and subtractive dither drawn from the message's identity; the exact tokens cross in bf16.

Two settings presets. The default is built for the pipeline's critical path: one quantization pass per message with
the step from a controller fed by the previous messages' realized rate (the rate tracks the target to a few %, the
bytes are billed as they are), the exact tokens left out of the covariances, and the eigendecompositions deferred (run
on the CPU while a sender's synchronization waits for the GPU) and used one step later on both ends; an encode
synchronizes with the host once (the frame length), a decode once (the header). The reference-fidelity preset
(basis_delay=0, exact_in_covariance=True and the bisection rate control) is the reference procedure step for step
(a bisection for the forward step, a multi-attempt controller for the gradient, exact tokens in the covariances,
bases updated at once), with host synchronizations; it serves the tests against the reference.
The wire format, the state arithmetic and the determinism guarantees are the same in both.

Defaults that differ from the reference (the reference-fidelity preset sets the first three back):
  rate_control="controller"   forward: one pass with the step RMS(residual over the other rows) x 2^offset, the offset
                              moved by 0.5 x (realized - target) bits per coordinate after each training message;
                              the reference implementation bisects the step until the codes' entropy meets the target. Gradient: the same
                              controller on RMS(message) (the fast path takes the RMS before the rotation: the same up
                              to float rounding); the reference implementation re-codes up to 4 times per message.
  basis_delay=1               the eigenbases computed from the statistics up to step s are used from step s + 2; the
                              reference implementation uses them from step s + 1 (forward basis every step, gradient every klt_every).
  exact_in_covariance=False   the exact tokens (ids, outliers) stay out of both covariances; the reference implementation codes them like
                              the others for its statistics (their values still cross in bf16).
  Not settings but the pipeline's shape: a boundary here codes the whole batch, 8 messages of 65,536 tokens per step,
  where a reference implementation rank codes 4 of 16,384 (an eighth): the token table and the forward covariance gather 8x the tokens
  per step, the per-message gradient covariance EMA (gradient_keep 0.98) spans half as many steps, and the step and
  the rate control see 4x longer messages. forward_ste="identity" is the reference implementation's default too.

Scale-aware backward (forward_ste="scale"). The forward sender keeps, for
every coded training message until its gradient arrives, the residual r it coded and the decoded residual (bf16, both
[tokens, K]: 32 MiB per message at 65,536 x 128, with the exact-token mask it keeps anyway), and in its gradient
decode of that message (whatever the gradient frame: coded, raw or zero) returns g' = g + r <n, g> / |r|^2 instead of
the decoded gradient g (n = decoded residual - r; float32 sums over the message's other rows; exact tokens left out
of both sums and keeping g; bf16 out). It is the exact Jacobian of decoded = r + s(r) nu with the step s proportional
to RMS(r) and nu held fixed, costs two passes over the message and no bytes, and changes only the sender's own
gradient: the shared state of both ends is that of "identity". Raw forward frames (decoded = x) store nothing, nor
do validation, bypass and setup messages; entries are freed when used (or dropped two steps late). With the
overlapped 1F1B schedule stage s has at most 8 - s forward messages awaiting their gradient (256 MiB at stage 0 for
M = 8), plus 32 MiB of program buffers. The builder's codec-hash records then differ on the gradient leg by design
(the receive record is the corrected gradient); link.last_gradient keeps the uncorrected decode.

Gradient TCQ (gradient_quantizer="tcq", gradient_model="token"; the default stays "ecsq",
"histogram").
The coordinates y (in the gradient eigenbasis) of every token are quantized by the reference implementation's 8-state trellis (Ungerboeck
amplitude trellis, Viterbi from state 0 on w = y / step + u, float32 path costs, ties to the first branch and the
lowest final state) with subtractive dither u = k 2^-22 uniform on [0, 4) (k: the 24-bit hash), and decoded as
(p - u - m) step, m the trellis's mean error per position (the reference implementation's calibrate: 16 x 2^14 rows, seed 4242 + K, run on
the CPU with one thread, the same at every end; the reference implementation draws it on its device), step = RMS x 2^offset. Entropy model
(the reference implementation's): per token a scale level round(2 log2(scale / RMS)) (half-bit steps, scale^2 = mean of y^2 / profile,
profile = the eigenvalues / their mean, >= 1e-6, refreshed with the basis at both ends), sent as side information
(a 64-symbol frequency table and its own rANS stream, 512 lanes); each coordinate's code c = (p - parity) / 2 (the
receiver knows the parity from the trellis state) under a discrete Gaussian centred at (u + m - parity) / 2 with std
sqrt(rms^2 2^level profile / step^2 + cell) / 2. Coding: s = c - floor(centre + 1/2), rANS with one class per
coordinate from static 2^12-slot tables (25 quarter-octave std bins x 8 bins of the centre's offset, + the exact
tokens' class; a class has slots for |s - offset| <= 8 std_upper + 2 only; any other s, and |s| > 30, is an escape:
symbol 62/63 carrying c's parity, the value in the escape list); the reference implementation's code length is the model's ideal one.
Rate control: the controller on the realized frame bits (stream + level table and stream + escapes), as for "ecsq";
the reference-fidelity preset: the reference implementation's up-to-4 attempts on its modelled code length. Coding order: column order of [tokens, K]
(rans_gpu, lanes = tokens / tcq_rows_per_lane, a multiple of 32); the decoder follows the trellis of each of its
lane's rows to know each point's parity, hence its class, a step ahead (rans_gpu's decoder cannot: its classes are
fixed before decoding). Covariance EMA from the exact Gram of w = clamp(p, +-2047) 2^22 - k - round(m 2^22) (two
18-bit limbs, exact tokens left out), scale (step / rms)^2 2^-44 / tokens. Tokens per message: 32 lanes x R tokens
with R in 2..21 (any multiple of 64; else raw frames). On a GPU (fast path, default settings): the sender's program is a float32-dot projection
written as y^T [K, tokens], levels and RMS, sigma bins (float64, the reference's operations), the Viterbi kernel (one
token per lane, choice bytes, traceback), symbols / classes / limbs, the two rANS streams, sections and escape list
from device counts, limb Grams; the receiver's: the level stream, sigma bins, per-element model values of both
parities, the trellis-aware rANS decoder (one table lookup per symbol: 'packed' entries), escapes, rebuilt values and
limbs, Grams, decode GEMM. 65,536 tokens, K = 128, busy the development GPU (min): encode 2.04 ms, decode 1.74 ms with 8 tokens per
lane (Viterbi 0.25 ms; coordinate stream: rANS encode 0.50, decode 0.60 ms); 2.47 / 2.18 ms with 16 (stream encode
0.93, decode 1.05 ms). Rate on the K = 128 dump at 2 bits: the billed frame is 1.6 % (8 tokens per lane) / 1.1 % (16)
above the reference implementation's modelled code length at the same step: each lane's flush costs ~24 bits (0.023 / 0.012 bits per
coordinate), the static tables ~0.5 %. TCQ frames: header (coder word: A = 64 | P = 12 << 16 | quantizer 1 << 24;
word 13 the lowest level, word 14 the level stream's bytes), the coordinate stream at byte 64, then from the next
16-byte boundary the level table (64 x u16), the level stream, the exact tokens' bf16 values, the escapes (i32 index
r K + j, then i32 c).

Forward TCQ (forward_quantizer="tcq"; the default stays "scalar"). The
forward leg as above (token table, eigenbasis, exact tokens and outliers, one step per message, scale-aware backward)
with the scalar rounding of the coordinates z (in the eigenbasis) replaced by the gradient leg's 8-state trellis
without dither: the points p = Viterbi(z / step) of every token along its K coordinates (Viterbi from state 0, float32
path costs, ties to the first branch and the lowest final state: the reference implementation's TCQTrellis.quantize), decoded as p * step.
The coder carries c = floor(p / 2) = (p - parity) / 2 per direction with the scalar leg's per-direction windows,
tables, stream and escapes (the reference implementation charges the empirical entropy of these c); the receiver walks the trellis from
state 0 over each token's c (p = 2 c + the state's parity; the next state on the input bit c mod 2) and rebuilds the
points, which enter the synthesis and the covariance as the scalar leg's codes do (|p| < 2^18). Rate control: the
controller as for the scalar leg (offset start 1 - bits: the points lie 2 steps apart, the step of a rate is about half
the scalar one); the reference-fidelity preset: a secant search on log2(step) from the
previous training message's step until the rate is within 0.01 bit, at most 6 trellis passes), on every row as the
reference implementation. Header word 8 carries quantizer 1. On a GPU: the projection written as z^T [K, tokens] (float32 dot, IEEE
products), the gradient leg's Viterbi kernel without dither, a kernel for c, the points (float64) and the window
accumulators, then the scalar leg's kernels; the receiver: c^T (int32 [K, tokens]), the escapes, the trellis walk in
place (one token per lane, coalesced), the points as float64. 65,536 tokens, K = 96, the development GPU: Viterbi 0.18 ms, walk
0.07 ms; forward encode / decode 2.58 / 2.02 ms against 2.30 / 1.79 ms for the scalar leg . At
2.5 bits the billed rate is as the scalar leg's (2.53 bits per coordinate) with 0.74 dB less error (K = 96 dump).

GPU fast path (default settings on a GPU with Triton; the reference path below serves the CPU, triton=False and
the reference-fidelity preset, and decodes the same frames into the same states). Each of the four operations is one device program
on static buffers, run eagerly for its first message (Triton compiles) and captured in a graph at its second, then
replayed: about 25 kernels, a few of them fused passes (rows / outliers / prediction / power; rotation inside the
quantizer as a float32 dot; windows + symbols + histograms; table quantization + rANS encoder table in one kernel;
sections + escape list written into the frame from device counts; the decoder's slot tables scattered per symbol;
the synthesis GEMM fused into the decode epilogue as a float64 dot of integers, exact as any GEMM of them). The
program changes no state, except the sender's own token-table update, which it applies as it decodes its own message
and which is undone exactly (integer atomics) if the frame turns out uncodable; the covariance updates follow with
host scalars at both ends. Host side per message: the input copies into the static buffers, one replay, the one
synchronization (sender: the info vector; receiver: the header), the frame copy into the container (sender) and 2-3
small launches. Static buffers, graph pools, tables and bases take about 0.75 GB per stage (its four programs, at
65,536 tokens and K = 128). One-time costs: Triton compilation (the builder's warm_up_codecs does it before the clock
starts) and, per program, an eager first message and the capture at the second (milliseconds; the capture skips
torch.cuda.graph's device synchronization, garbage collection and cache release). No kernel specializes on a
per-message integer or pointer alignment (no recompilation mid-training). streams=2 runs the work that does not feed
the entropy coder beside it on a second stream (parallel graph branches; same values); off by default, because on
GPUs shared with other processes the second stream's work waited up to seconds for a hardware queue.

Wire format (little-endian; one frame per message in the fixed-size container; the frame length is declared to the
meter): a 64-byte header (mode, step, microbatch, sequence number, quantizer step, RMS, section counts, checksum),
the entropy-coded stream of all tokens' symbols at byte 64 (the exact tokens carry a fixed in-window symbol, nearly
free), then the per-direction tables (window start i16, window size - 1 u8, the P-bit frequencies u16 of the
window), the outlier positions (u16), the exact tokens' bf16 values and the escapes (i32 index, i32 value: codes
outside a direction's window of A symbols, in increasing index order). Raw frames (non-finite or uncodable messages):
header, bf16 values, outlier positions. Zero frames (all-zero gradients): the header. Bypass and setup frames: bf16
values only (the builder's BF16Codec layout).

Shared state, kept by both ends of a link and updated only from what both have (decoded values, token ids, the
message's step and microbatch index), always in the same message order, so the two copies stay bit-identical:

  token table            int64 fixed point 2^-20; integer index_add_ (exact, order-free); decay round(x * 0.99)
  table prediction       float64 sums / max(counts, 2^20) -> float32 -> bf16 (elementwise)
  forward decode         codes @ round(B 2^22)^T as a float64 GEMM of integers (partial sums < 2^53: exact for any
                         kernel), * step 2^-22 -> f32 -> bf16, + prediction (bf16 add)
  forward covariance     per message step^2 codes^T codes (exact Gram, row chunks as a batched GEMM, summed); per
                         step B bracket B^T (fixed-order pairwise product), eigh on the CPU in float64, one thread
  gradient covariance    per message the exact Gram of (symbols - dither) 2^24 (two 18-bit limbs), elementwise EMA in
                         the eigenbasis; refresh every klt_every steps: pairwise rotation, eigh on the CPU (TCQ: of
                         (points - dither - mean error) 2^22, and the eigenvalue profile with the basis)
  dither                 lowbias32 integer hash of (boundary, step, microbatch, element index)
Everything only the sender needs (exact-token mask, step, controller, the GEMMs giving the codes, table quantization)
is ordinary floating point and reaches the receiver through the frame. The receiver's decoded gradient is a float32
GEMM (as in the reference implementation), not state. The Triton kernels that compute state run without FMA contraction
(enable_fp_fusion=False: every multiply and add rounds as the torch expression does) and take float64 scalars as bit
patterns (Triton passes Python floats as float32); `tensor / python scalar` is avoided (a reciprocal multiply on ROCm).

API for the stage (see the integration notes below):

    codec = make_ecsq_codec(direction, boundary)   # direction "forward" or "gradient"; both ends call it alike
    codec.stateful, codec.payload_bytes(shape)      # True; container bytes for a message of shape (mbs, 1024, K)
    used = codec.encode(t, flat, message)           # t: the raw tensor, flat: the uint8 container (zeroed)
    x = codec.decode(flat, shape, message)          # flat: the received container (zeroed past `used`)

`message` = dict(step=int, microbatch=int, tokens=int tensor [mbs, 1024] of the microbatch, training=bool,
bypass=bool), set by the stage before every forward and backward action. step < 0 (the stage's setup) or
bypass=True selects the bf16 layout (no header, no state change); training=False with bypass=False is a validation
message through the codec (coded with the state, which it does not update).

Entropy coder: ENTROPY_CODER = RansCoder(RansTables, rans_encode, rans_decode) selects rans_gpu.py (its encode and
decode renamed when pasted: they clash with the script's in-graph SSN encode/decode). The coder tables are built in
this module without a host synchronization (on the fast path by Triton kernels, the values of RansTables) and encode
runs with sync=False. The receiver's slot-table layout is local (decoder_tables, not on the wire): "split" by default
at P = 14 (2 MB for K = 128, inside the development GPU's L2; about 0.2 ms faster per decode than "wide"); P = 12 ("packed")
decodes about 0.3 ms faster still but costs +0.34 % (forward) / +0.61 % (gradient) frame bytes. The default
ReferenceCoder carries the symbols as plain bytes (exact for loss runs; timing runs bill the plain container).

Integration (the script's wire section): make_codec(direction, boundary) returns
make_ecsq_codec(direction, boundary); codecs, container_elements, pack and unpack stay as they are. Set
ECSQ_SETTINGS["forward_bits"] / ["gradient_bits"] (7 values each) before the first make_ecsq_codec call. The runner
must give both ends of a link the same messages in the same order with the same labels (it does: wire_message before
every action), steps never decreasing on a leg, every training forward message followed by the gradient message of
the same (step, microbatch); torch's Schedule1F1B cannot. Print ecsq_report() at validation.
"""

import contextlib
import ctypes
import math
import struct
import types
import weakref

import torch
from torch import Tensor


########################################
#        settings                      #
########################################

ECSQ_SETTINGS = dict(
    forward_bits=[3.0] * 7,      # entropy target of the forward codes, per boundary 0..6
    gradient_bits=[2.0] * 7,     # entropy target of the gradient symbols, per boundary
    exact_tokens=(50256,),       # token ids whose values cross in bf16 (both directions)
    exact_outliers=4.0,          # RMS above this multiple of the median token RMS -> bf16; 0 off
    table=True,                  # code the difference to the per-token running mean
    table_decay=0.99,            # per-step decay of the table and the forward covariance
    klt_every=50,                # gradient eigenbasis refresh period in steps
    gradient_quantizer="ecsq",   # gradient leg: "ecsq" (entropy-coded scalar, one step per message) or "tcq"
                                 # (8-state trellis-coded quantization)
    gradient_model="histogram",  # its entropy model: "histogram" (ecsq: the message's per-direction histograms) or
                                 # "token" (tcq: per-token scale levels)
    forward_quantizer="scalar",  # forward leg: "scalar" (rounding) or "tcq" (trellis-coded:
                                 # the gradient leg's 8-state trellis without dither, see "Forward TCQ")
    tcq_rows_per_lane=8,         # tcq: tokens per rANS lane of the coordinate stream (lanes = tokens / 8). Each lane
                                 # decodes its 8 K symbols in sequence and its flush costs ~24 bits: 16 saves ~0.012
                                 # bits / coordinate (0.6% at 2 bits) and costs ~0.4 ms per encode and per decode
    gradient_keep=0.98,          # gradient covariance EMA: cov <- keep * cov + add * message covariance
    gradient_add=0.02,
    rate_control="controller",   # "controller": one pass, offset log2(step / rms) moved after each training message
                                 # by controller_gain x (realized - target) bits; "twin": the reference implementation's bisection
                                 # (forward) and multi-attempt controller (gradient), with host synchronizations
    controller_gain=0.5,
    basis_delay=1,               # 1: the eigendecompositions of the statistics up to step s are deferred (run while a
                                 # sender waits for the GPU) and the bases are used from step s + 2; 0: the reference implementation's
                                 # (from step s + 1, computed at once)
    exact_in_covariance=False,   # True: the exact tokens enter the covariances (their codes recomputed by both ends)
    forward_ste="identity",      # the forward sender's gradient for its output. "identity": the
                                 # decoded gradient; "scale": g + r <n, g> / |r|^2 over the message
                                 # (r: the residual it coded, n: its coding error), see "Scale-aware backward"
    precision=14,                # P: coder frequency tables sum to 2^P (rans_gpu: 8 <= P <= 15; P <= 12 decodes faster)
    decoder_tables="auto",       # receiver's rANS slot-table layout (local, not on the wire): "auto" ("packed" for
                                 # P <= 12, else "split": 2 MB at P = 14 and K = 128, inside an 8 MB L2, where
                                 # "wide" takes 10 MB and decodes about 0.2 ms slower), "wide", "split"
    forward_alphabet=64,         # A: symbols per direction (power of two); codes outside a direction's window: escapes
    gradient_alphabet=64,
    max_exact_rows=1024,         # more exact tokens in a message: the message crosses raw (bf16)
    max_escapes=4096,            # more escapes: the message crosses raw
    vocab=50304,                 # rows of the token table
    value_limit=2.0 ** 18,       # larger |coordinate| (or a non-finite one): the message crosses raw
    check_sequence=True,         # receiver verifies step, microbatch and sequence number of every message
    checksum=False,              # debug: the sender writes a checksum of the leg's shared state, the receiver compares
    keep_last=False,             # tests: keep each end's last decoded message (last_forward, last_gradient)
    triton=True,                 # on a GPU, the fused Triton kernels (False: the torch code paths, the same values)
    graphs=True,                 # on a GPU, each operation's device program replayed from a graph (after 1 message)
    streams=1,                   # on a GPU, 2: the work that does not feed the entropy coder runs beside it on a
                                 # second stream (parallel graph branches); 1 by default: on GPUs shared by several
                                 # processes the second stream waited up to seconds for a hardware queue
)

# the reference procedure step for step; same wire format and state arithmetic
TWIN_FIDELITY = dict(rate_control="twin", basis_delay=0, exact_in_covariance=True)

_HEADER_BYTES = 64
_TRASH_BYTES = 64                # the container's last bytes: target of masked writes, never part of a frame
_MAGIC = 0xEC5B
_MODE_RAW, _MODE_CODED, _MODE_ZERO = 0, 1, 2
_TABLE_FRAC = 20                 # fixed-point bits of the token table
_BASIS_FRAC = 22                 # fixed-point bits of the forward synthesis basis
_EXACT = 2.0 ** 53               # integers below this are exact in float64
_CODE_LIMIT = 1 << 18            # |code| bound of a coded frame (exact single-GEMM Gram for 65,536 rows)
_SYMBOL_LIMIT = (1 << 11) - 1    # |gradient symbol| used in the covariance (two 18-bit limbs of (s - n) 2^24)


########################################
#        entropy coders                #
########################################

def _tail_length(alphabet: int) -> int:
    """rans_gpu.tail_length: the largest m with A^m <= 2^15."""
    m = 0
    while alphabet ** (m + 1) <= (1 << 15):
        m += 1
    return m


def _coder_tables(freq: Tensor, precision: int, decoder: bool) -> types.SimpleNamespace:
    """The fields of rans_gpu.RansTables for int32 frequencies [C, A] whose rows sum to 2^precision, built with torch
    ops and no host synchronization (the precision is known): the encoder's enc64 (and enc), or the decoder's tables
    ('packed' for P <= 12, 'wide' above). Same values as RansTables(freq) (test_two_ends.py checks)."""
    C, A = freq.shape
    M = 1 << precision
    f = freq.to(torch.int64)
    cum = torch.cumsum(f, 1) - f
    tab = types.SimpleNamespace(C=C, A=A, P=precision, M=M, tail=_tail_length(A), device=freq.device,
                                freq=freq.to(torch.int32), cum=cum.to(torch.int32))
    tab.enc = (f | (cum << 16)).to(torch.int32).reshape(-1).contiguous()
    tab.dec_mode = "packed" if precision <= 12 else "wide"
    if not decoder:
        nbits = torch.ceil(torch.log2(f.to(torch.float64))).to(torch.int64)    # bit length of f - 1, exact
        rcp = (torch.ones_like(f) << (31 + nbits)) + f - 1
        rcp = torch.div(rcp, f, rounding_mode="floor")
        one = f == 1
        rcp = torch.where(one, torch.full_like(rcp, 2 ** 32 - 1), rcp)
        bias = torch.where(one, cum + M - 1, cum)
        tab.enc64 = (rcp | (bias << 32) | (f << 48)).reshape(-1).contiguous()
        tab.dec = tab.sym = None
        return tab
    slots = torch.arange(M, device=freq.device, dtype=torch.int64)
    incl = torch.cumsum(f, 1)
    sym = torch.searchsorted(incl, slots.expand(C, M).contiguous(), right=True)
    f_s = torch.gather(f, 1, sym)
    b_s = slots[None, :] - torch.gather(cum, 1, sym)
    if tab.dec_mode == "packed":
        v = sym | (f_s << 8) | (b_s << 20)
        v = torch.where(v >= 2 ** 31, v - 2 ** 32, v)
        tab.dec = v.to(torch.int32).reshape(-1).contiguous()
        tab.sym = tab.dec
    else:
        tab.dec = (f_s | (b_s << 16)).to(torch.int32).reshape(-1).contiguous()
        tab.sym = sym.to(torch.uint8).reshape(-1).contiguous()
    tab.enc64 = None
    return tab


class ReferenceCoder:
    """Symbol transport with rans_gpu's call signatures, until (or instead of) the rANS coder: the symbols (in
    [0, A), A <= 256) ride as plain bytes. encode returns (payload, used) with `used` the plain container's length
    (what the frame must carry: the meter zeroes every byte past the declared count); the ideal entropy-coded size is
    reported by the codec's statistics. Exact for loss runs; a timing run bills the plain container."""

    name = "reference"

    def tables(self, freq: Tensor, precision: int = None, decoder: bool = None):
        return types.SimpleNamespace(C=freq.size(0), A=freq.size(1), P=precision, freq=freq)

    def encode(self, q: Tensor, classes, tab, payload: Tensor = None):
        n = q.numel()
        if payload is None:
            payload = torch.empty(n, dtype=torch.uint8, device=q.device)
        if payload.numel() >= n:
            payload[:n] = q.reshape(-1).to(torch.uint8)
        return payload, torch.full((), n, dtype=torch.int64, device=q.device)

    def decode(self, payload: Tensor, shape, classes, tab) -> Tensor:
        n = math.prod(shape)
        return payload.reshape(-1).view(torch.uint8)[:n].view(tuple(shape))


class RansCoder:
    """The GPU rANS coder (runs/pngpt/entropy_coder/rans_gpu.py): pass its RansTables, encode and decode. The tables
    are built here (_coder_tables, no host synchronization) and encode runs with sync=False; `options` (lanes, G,
    order, stream_lanes) must be the same on both ends."""

    name = "rans"

    def __init__(self, tables_class, encode_function, decode_function, **options):
        self.tables_class, self.encode_function, self.decode_function = tables_class, encode_function, decode_function
        self.options = options
        self.scratch = {}

    def tables(self, freq: Tensor, precision: int = None, decoder: bool = None):
        """The coder tables of int32 frequencies [C, A] (rows summing to 2^precision): the encoder's (decoder=False)
        or the decoder's (True), without a host synchronization; tables(freq) alone: RansTables(freq), both."""
        if precision is None:
            return self.tables_class(freq)
        return _coder_tables(freq, precision, decoder)

    def encode(self, q: Tensor, classes, tab, payload: Tensor = None):
        key = (str(q.device), q.numel())
        if key not in self.scratch:
            self.scratch[key] = torch.empty(q.numel() + (1 << 16), dtype=torch.uint16, device=q.device)
        return self.encode_function(q, classes, tab, payload=payload, scratch=self.scratch[key], sync=False,
                                    **self.options)

    def decode(self, payload: Tensor, shape, classes, tab) -> Tensor:
        return self.decode_function(payload, shape, classes, tab, **self.options)

    def decode_with(self, payload: Tensor, shape, classes, tab, **options) -> Tensor:
        """decode with coder options of this call (the TCQ leg's level stream: lanes)."""
        return self.decode_function(payload, shape, classes, tab, **dict(self.options, **options))

    def encode_with(self, q: Tensor, classes, tab, payload: Tensor, **options):
        """encode with coder options of this call (the TCQ leg: lanes, order="col")."""
        key = (str(q.device), q.numel())
        if key not in self.scratch:
            self.scratch[key] = torch.empty(q.numel() + (1 << 16), dtype=torch.uint16, device=q.device)
        return self.encode_function(q, classes, tab, payload=payload, scratch=self.scratch[key], sync=False,
                                    **dict(self.options, **options))


ENTROPY_CODER = ReferenceCoder()


########################################
#        deterministic arithmetic      #
########################################

_M32 = 0xFFFFFFFF


def _mul_low32(x: Tensor, constant: int) -> Tensor:
    """Low 32 bits of x * constant for int64 x in [0, 2^32), without int64 overflow (16-bit halves)."""
    low, high = constant & 0xFFFF, constant >> 16
    return (x * low + ((x * high) & 0xFFFF) * 65536) & _M32


def _lowbias32(x: Tensor) -> Tensor:
    """Chris Wellons' lowbias32 integer hash on int64 tensors holding 32-bit values (a bijection of [0, 2^32))."""
    x = x ^ (x >> 16)
    x = _mul_low32(x, 0x7FEB352D)
    x = x ^ (x >> 15)
    x = _mul_low32(x, 0x846CA68B)
    return x ^ (x >> 16)


def _lowbias32_int(x: int) -> int:
    x &= _M32
    x ^= x >> 16
    x = (x * 0x7FEB352D) & _M32
    x ^= x >> 15
    x = (x * 0x846CA68B) & _M32
    return x ^ (x >> 16)


def dither_keys(boundary: int, step: int, microbatch: int) -> tuple[int, int]:
    """Two 32-bit keys of a gradient message, from what both ends of the link know."""
    h = _lowbias32_int(0x6A09E667 ^ (boundary & _M32))
    h = _lowbias32_int(h ^ (step & _M32))
    h = _lowbias32_int(h ^ ((microbatch * 0x9E3779B9) & _M32))
    return h, _lowbias32_int(h ^ 0xBB67AE85)


def dither_integers(rows: int, width: int, keys: tuple[int, int], device) -> Tensor:
    """int64 [rows, width] in [0, 2^24): the dither of a message is (k - 2^23) / 2^24, uniform on a 2^-24 grid in
    [-1/2, 1/2) like torch.rand - 1/2. Integer arithmetic only (one Triton kernel on a GPU, torch ops otherwise, the
    same integers), so every device draws the same values."""
    n = rows * width
    if _triton is not None and torch.device(device).type == "cuda":
        out = torch.empty(n, dtype=torch.int64, device=device)
        _bc_dither_kernel[(_triton.cdiv(n, 1024),)](out, n, keys[0], keys[1], BLOCK=1024)
        return out.view(rows, width)
    index = torch.arange(n, dtype=torch.int64, device=device)
    x = _lowbias32(index ^ keys[0])
    x = _lowbias32(x ^ keys[1])
    return (x >> 8).view(rows, width)


try:                                   # the dither as one GPU kernel; the torch ops above give the same integers
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _bc_mul_low32(x, low: _tl.constexpr, high: _tl.constexpr):
        return (x * low + ((x * high) & 0xFFFF) * 65536) & 0xFFFFFFFF

    @_triton.jit
    def _bc_lowbias32(x):
        x = x ^ (x >> 16)
        x = _bc_mul_low32(x, 0x352D, 0x7FEB)
        x = x ^ (x >> 15)
        x = _bc_mul_low32(x, 0xA68B, 0x846C)
        return x ^ (x >> 16)

    @_triton.jit(do_not_specialize=["key0", "key1"])
    def _bc_dither_kernel(out_ptr, n, key0, key1, BLOCK: _tl.constexpr):
        offsets = _tl.program_id(0).to(_tl.int64) * BLOCK + _tl.arange(0, BLOCK).to(_tl.int64)
        x = _bc_lowbias32(offsets ^ key0)
        x = _bc_lowbias32(x ^ key1)
        _tl.store(out_ptr + offsets, x >> 8, mask=offsets < n)

    @_triton.jit
    def _bc_column_counts_kernel(sorted_ptr, factors_ptr, low_ptr, out_ptr, rows, width, bins,
                                 BLOCK: _tl.constexpr, STEPS: _tl.constexpr):
        """For candidate c and column k (one program each): for every code q = low + b, b < bins, the number of sorted
        values v of the column with round(v * factor) <= q, where v * factor is the float32 product a CUDA/ROCm kernel
        forms for v / step. round (half to even) <= q  <=>  x < q + 1/2  or  (x == q + 1/2 and q even): exact."""
        pid = _tl.program_id(0)
        candidate = pid // width
        column = pid % width
        factor = _tl.load(factors_ptr + candidate)
        low = _tl.load(low_ptr + pid)
        base = sorted_ptr + column.to(_tl.int64) * rows
        for start in range(0, bins, BLOCK):
            b = start + _tl.arange(0, BLOCK)
            code = low + b
            half = code.to(_tl.float32) + 0.5
            odd = (code & 1) == 1
            lo = _tl.zeros([BLOCK], dtype=_tl.int32)
            hi = _tl.zeros([BLOCK], dtype=_tl.int32) + rows
            for _ in range(STEPS):
                middle = (lo + hi) >> 1
                x = _tl.load(base + _tl.minimum(middle, rows - 1)) * factor
                above = (x > half) | ((x == half) & odd)
                active = lo < hi
                hi = _tl.where(active & above, middle, hi)
                lo = _tl.where(active & (above == 0), middle + 1, lo)
            _tl.store(out_ptr + pid.to(_tl.int64) * bins + b, lo, mask=b < bins)
    # ----- fused per-element passes of the codecs (GPU); the torch code paths compute the same values -----

    @_triton.jit
    def _bc_bf16_bits(x):
        """float32 -> the bf16 bit pattern (int32 in [0, 65536)) rounded to nearest even, as torch converts (finite)."""
        u = x.to(_tl.int32, bitcast=True)
        return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF

    @_triton.jit
    def _bc_bf16_value(bits):
        return (bits << 16).to(_tl.float32, bitcast=True)

    @_triton.jit
    def _bc_tile(rows, width, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        r = _tl.program_id(0) * BLOCK_R + _tl.arange(0, BLOCK_R)
        k = _tl.arange(0, BLOCK_K)
        row_ok = r < rows
        mask = row_ok[:, None] & (k[None, :] < width)
        offsets = r[:, None].to(_tl.int64) * width + k[None, :]
        return r, k, row_ok, mask, offsets

    @_triton.jit
    def _bc_prediction_kernel(coords_ptr, tokens_ptr, sums_ptr, counts_ptr, exact_ptr, pred_ptr, residual_ptr,
                              power_ptr, rows, width, RESIDUAL: _tl.constexpr, BLOCK_R: _tl.constexpr,
                              BLOCK_K: _tl.constexpr):
        """Table prediction float64 sums / max(counts, 2^20) -> f32 -> bf16 (0 on exact rows); with RESIDUAL also the
        bf16 residual coords - prediction (as float32) and the sum of its squares over the other rows."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        token = _tl.load(tokens_ptr + r, mask=row_ok, other=0).to(_tl.int64)
        s = _tl.load(sums_ptr + token[:, None] * width + k[None, :], mask=mask, other=0)
        c = _tl.maximum(_tl.load(counts_ptr + token, mask=row_ok, other=1), 1 << 20)
        p = _bc_bf16_bits((s.to(_tl.float64) / c.to(_tl.float64)[:, None]).to(_tl.float32))
        p = _tl.where(exact[:, None], 0, p)
        _tl.store(pred_ptr + offsets, p.to(_tl.int16), mask=mask)
        if RESIDUAL:
            x = _bc_bf16_value(_tl.load(coords_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF)
            d = _bc_bf16_value(_bc_bf16_bits(x - _bc_bf16_value(p)))
            _tl.store(residual_ptr + offsets, d, mask=mask)
            keep = mask & (exact[:, None] == 0)
            _tl.atomic_add(power_ptr, _tl.sum(_tl.sum(_tl.where(keep, d * d, 0.0), axis=1), axis=0))

    @_triton.jit
    def _bc_quantize_kernel(z_ptr, step_ptr, exact_ptr, c_ptr, low_ptr, high_ptr, total_ptr, flags_ptr, rows, width,
                            keys_ptr, DITHER: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Sender: codes round(z / step (+ dither)) as int32 (0 on exact rows), per-column min / max / sum, flags
        (non-finite, |code| >= 2^18). Any rounding serves here: the codes travel in the frame."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        z = _tl.load(z_ptr + offsets, mask=mask, other=0.0)
        v = z / _tl.load(step_ptr)
        if DITHER:
            x = _bc_lowbias32(offsets ^ _tl.load(keys_ptr))
            x = _bc_lowbias32(x ^ _tl.load(keys_ptr + 1))
            v = v + ((x >> 8) - (1 << 23)).to(_tl.float32) * (2.0 ** -24)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        keep = mask & (exact[:, None] == 0)
        bad = keep & ((v != v) | (_tl.abs(v) > 1.0e30))
        code = _tl.where(keep & (bad == 0), _tl.minimum(_tl.maximum(_tl.floor(v + 0.5), -524288.0), 524288.0), 0.0)
        c = code.to(_tl.int32)
        _tl.store(c_ptr + offsets, c, mask=mask)
        _tl.atomic_max(flags_ptr, _tl.max(_tl.max(bad.to(_tl.int32), axis=1), axis=0))
        _tl.atomic_max(flags_ptr + 1, _tl.max(_tl.max((_tl.abs(c) >= (1 << 18)).to(_tl.int32), axis=1), axis=0))
        column = k < width
        _tl.atomic_min(low_ptr + k, _tl.min(_tl.where(mask, c, 1 << 30), axis=0), mask=column)
        _tl.atomic_max(high_ptr + k, _tl.max(_tl.where(mask, c, -(1 << 30)), axis=0), mask=column)
        _tl.atomic_add(total_ptr + k, _tl.sum(_tl.where(mask, c, 0).to(_tl.int64), axis=0), mask=column)

    @_triton.jit
    def _bc_symbols_kernel(c_ptr, lo_ptr, exact_ptr, q_ptr, counts_ptr, escapes_ptr, codes_ptr, rows, width,
                           ALPHABET: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Sender: coder symbols clamp(c - lo, 0, A - 1), their per-column histogram (integer atomics), the number of
        escapes (codes outside the window, other rows) and the codes as float64 (for the synthesis GEMM and Gram)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        c = _tl.load(c_ptr + offsets, mask=mask, other=0)
        lo = _tl.load(lo_ptr + k, mask=k < width, other=0)
        shifted = c - lo[None, :]
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        outside = mask & (exact[:, None] == 0) & ((shifted < 0) | (shifted >= ALPHABET))
        q = _tl.minimum(_tl.maximum(shifted, 0), ALPHABET - 1)
        _tl.store(q_ptr + offsets, q.to(_tl.uint8), mask=mask)
        _tl.atomic_add(counts_ptr + k[None, :] * ALPHABET + q, 1, mask=mask)
        _tl.atomic_add(escapes_ptr, _tl.sum(_tl.sum(outside.to(_tl.int32), axis=1), axis=0))
        _tl.store(codes_ptr + offsets, c.to(_tl.float64), mask=mask)

    @_triton.jit
    def _bc_codes_kernel(q_ptr, lo_ptr, exact_ptr, codes_ptr, rows, width, BLOCK_R: _tl.constexpr,
                         BLOCK_K: _tl.constexpr):
        """Receiver, forward: codes q + lo as float64, 0 on exact rows (escapes are patched afterwards)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        q = _tl.load(q_ptr + offsets, mask=mask, other=0).to(_tl.int32)
        lo = _tl.load(lo_ptr + k, mask=k < width, other=0)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        c = _tl.where(exact[:, None], 0, q + lo[None, :])
        _tl.store(codes_ptr + offsets, c.to(_tl.float64), mask=mask)

    @_triton.jit
    def _bc_forward_epilogue_kernel(g_ptr, step32, pred_ptr, rowmap_ptr, exact_ptr, tokens_ptr, sums_ptr, counts_ptr,
                                    out_ptr, rows, width, HAS_PRED: _tl.constexpr, OBSERVE: _tl.constexpr,
                                    STORE: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Both ends, forward: decoded = bf16(bf16(f32(g * step * 2^-22)) + prediction), exact rows from their bf16
        values; with OBSERVE the table update sums[token] += round(decoded * 2^20), counts[token] += 2^20 (integer
        atomics). The arithmetic of _forward_finish's torch path, operation for operation."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        g = _tl.load(g_ptr + offsets, mask=mask, other=0.0)
        d = _bc_bf16_bits(((g * step32.to(_tl.float64)) * (2.0 ** -22)).to(_tl.float32))
        if HAS_PRED:
            p = _tl.load(pred_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF
            d = _bc_bf16_bits(_bc_bf16_value(d) + _bc_bf16_value(p))
        m = _tl.load(rowmap_ptr + r, mask=row_ok, other=-1)
        is_exact = m >= 0
        e = _tl.load(exact_ptr + m.to(_tl.int64)[:, None] * width + k[None, :], mask=mask & is_exact[:, None], other=0)
        d = _tl.where(is_exact[:, None], e.to(_tl.int32) & 0xFFFF, d)
        if STORE:
            _tl.store(out_ptr + offsets, d.to(_tl.int16), mask=mask)
        if OBSERVE:
            token = _tl.load(tokens_ptr + r, mask=row_ok, other=0).to(_tl.int64)
            x = _bc_bf16_value(d).to(_tl.float64) * 1048576.0
            x = (x + 6755399441055744.0) - 6755399441055744.0          # round half to even, |x| < 2^51
            _tl.atomic_add(sums_ptr + token[:, None] * width + k[None, :], x.to(_tl.int64), mask=mask)
            _tl.atomic_add(counts_ptr + token, _tl.full([BLOCK_R], 1 << 20, _tl.int64), mask=row_ok)

    @_triton.jit
    def _bc_synthesis(codes_ptr, fixed_t_ptr, step32, pred_ptr, r, k, row_ok, mask, offsets, width,
                      HAS_PRED: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr, KC: _tl.constexpr):
        """The bf16 bits of bf16(bf16(f32((codes @ round(B 2^22)^T) * step 2^-22)) + prediction) for a row tile: the
        GEMM as a float64 dot of integers (every partial sum an integer below 2^47: exact in any order, a BLAS GEMM's
        values bit for bit), the rest as _bc_forward_epilogue_kernel."""
        g = _tl.zeros([BLOCK_R, BLOCK_K], dtype=_tl.float64)
        for kc in _tl.static_range(0, BLOCK_K, KC):
            kk = kc + _tl.arange(0, KC)
            a = _tl.load(codes_ptr + r[:, None].to(_tl.int64) * width + kk[None, :],
                         mask=row_ok[:, None] & (kk[None, :] < width), other=0.0)
            b = _tl.load(fixed_t_ptr + kk[:, None] * width + k[None, :], mask=(kk[:, None] < width) & (k[None, :] < width),
                         other=0.0)
            g += _tl.dot(a, b)
        d = _bc_bf16_bits(((g * step32.to(_tl.float64)) * (2.0 ** -22)).to(_tl.float32))
        if HAS_PRED:
            p = _tl.load(pred_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF
            d = _bc_bf16_bits(_bc_bf16_value(d) + _bc_bf16_value(p))
        return d

    @_triton.jit
    def _bc_synthesis_parts(codes_ptr, fixed_t_ptr, step32, pred_ptr, r, k, row_ok, mask, offsets, width,
                            HAS_PRED: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr, KC: _tl.constexpr):
        """_bc_synthesis's decoded residual bf16(f32(codes @ round(B 2^22)^T * step 2^-22)), the prediction bits and the
        decoded value bits (the same operations)."""
        g = _tl.zeros([BLOCK_R, BLOCK_K], dtype=_tl.float64)
        for kc in _tl.static_range(0, BLOCK_K, KC):
            kk = kc + _tl.arange(0, KC)
            a = _tl.load(codes_ptr + r[:, None].to(_tl.int64) * width + kk[None, :],
                         mask=row_ok[:, None] & (kk[None, :] < width), other=0.0)
            b = _tl.load(fixed_t_ptr + kk[:, None] * width + k[None, :], mask=(kk[:, None] < width) & (k[None, :] < width),
                         other=0.0)
            g += _tl.dot(a, b)
        dr = _bc_bf16_bits(((g * step32.to(_tl.float64)) * (2.0 ** -22)).to(_tl.float32))
        p = _tl.zeros([BLOCK_R, BLOCK_K], dtype=_tl.int32)
        d = dr
        if HAS_PRED:
            p = _tl.load(pred_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF
            d = _bc_bf16_bits(_bc_bf16_value(dr) + _bc_bf16_value(p))
        return dr, p, d

    @_triton.jit
    def _bc_observe(d, tokens_ptr, sums_ptr, counts_ptr, r, k, row_ok, mask, width, SIGN: _tl.constexpr,
                    BLOCK_R: _tl.constexpr):
        """Token table update by the decoded bf16 bits d of a row tile: sums[token] += round(decoded 2^20),
        counts[token] += 2^20 (SIGN -1: the exact inverse); integer atomics."""
        token = _tl.load(tokens_ptr + r, mask=row_ok, other=0).to(_tl.int64)
        x = _bc_bf16_value(d).to(_tl.float64) * 1048576.0
        x = (x + 6755399441055744.0) - 6755399441055744.0              # round half to even, |x| < 2^51
        _tl.atomic_add(sums_ptr + token[:, None] * width + k[None, :], x.to(_tl.int64) * SIGN, mask=mask)
        _tl.atomic_add(counts_ptr + token, _tl.full([BLOCK_R], (1 << 20) * SIGN, _tl.int64), mask=row_ok)

    @_triton.jit(do_not_specialize=["exact_off"])
    def _bc_epilogue_dot_kernel(codes_ptr, fixed_t_ptr, step32, pred_ptr, rowmap_ptr, exact_ptr, exact_off, tokens_ptr,
                                sums_ptr, counts_ptr, out_ptr, rows, width, HAS_PRED: _tl.constexpr,
                                OBSERVE: _tl.constexpr, STORE: _tl.constexpr, BLOCK_R: _tl.constexpr,
                                BLOCK_K: _tl.constexpr, KC: _tl.constexpr):
        """Fast receiver, forward: _bc_forward_epilogue_kernel with the synthesis GEMM inside (_bc_synthesis); exact
        rows from the frame's values (at element exact_off of exact_ptr) through rowmap."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        d = _bc_synthesis(codes_ptr, fixed_t_ptr, step32, pred_ptr, r, k, row_ok, mask, offsets, width, HAS_PRED,
                          BLOCK_R, BLOCK_K, KC)
        m = _tl.load(rowmap_ptr + r, mask=row_ok, other=-1)
        is_exact = m >= 0
        e = _tl.load(exact_ptr + exact_off + m.to(_tl.int64)[:, None] * width + k[None, :], mask=mask & is_exact[:, None],
                     other=0)
        d = _tl.where(is_exact[:, None], e.to(_tl.int32) & 0xFFFF, d)
        if STORE:
            _tl.store(out_ptr + offsets, d.to(_tl.int16), mask=mask)
        if OBSERVE:
            _bc_observe(d, tokens_ptr, sums_ptr, counts_ptr, r, k, row_ok, mask, width, 1, BLOCK_R)

    @_triton.jit
    def _bc_self_decode_kernel(codes_ptr, fixed_t_ptr, step_ptr, pred_ptr, exact_ptr, source_ptr, tokens_ptr, sums_ptr,
                               counts_ptr, out_ptr, flag_ptr, ste_r_ptr, ste_dr_ptr, rows, width,
                               HAS_PRED: _tl.constexpr, TABLE: _tl.constexpr, STE: _tl.constexpr,
                               BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr, KC: _tl.constexpr):
        """Fast sender, forward, inside its program: the decoded message (exact rows from the message itself) and,
        if the device flag says training, the table update; undone (_bc_unobserve_kernel) if the frame turns out
        uncodable. The values of _bc_epilogue_dot_kernel. STE (forward_ste="scale"): also the codec input
        r = bf16(x - prediction) (the residual the quantizer coded) and the decoded residual, as bf16 bits."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        dr, p, d = _bc_synthesis_parts(codes_ptr, fixed_t_ptr, _tl.load(step_ptr), pred_ptr, r, k, row_ok, mask,
                                       offsets, width, HAS_PRED, BLOCK_R, BLOCK_K, KC)
        is_exact = _tl.load(exact_ptr + r, mask=row_ok, other=0) != 0
        if STE:
            e = _tl.load(source_ptr + offsets, mask=mask, other=0)
            x = e.to(_tl.int32) & 0xFFFF
            if HAS_PRED:
                x = _bc_bf16_bits(_bc_bf16_value(x) - _bc_bf16_value(p))
            _tl.store(ste_r_ptr + offsets, x.to(_tl.int16), mask=mask)
            _tl.store(ste_dr_ptr + offsets, dr.to(_tl.int16), mask=mask)
        else:
            e = _tl.load(source_ptr + offsets, mask=mask & is_exact[:, None], other=0)
        d = _tl.where(is_exact[:, None], e.to(_tl.int32) & 0xFFFF, d)
        _tl.store(out_ptr + offsets, d.to(_tl.int16), mask=mask)
        if TABLE:
            if _tl.load(flag_ptr) != 0:
                _bc_observe(d, tokens_ptr, sums_ptr, counts_ptr, r, k, row_ok, mask, width, 1, BLOCK_R)

    @_triton.jit
    def _bc_ste_sums_kernel(g_ptr, r_ptr, dr_ptr, exact_ptr, parts_ptr, rows, width, BLOCK_R: _tl.constexpr,
                            BLOCK_K: _tl.constexpr):
        """forward_ste="scale", the forward sender's gradient: per program the sums of <n, g> (n = decoded residual
        - r) and |r|^2 over the other (non-exact) rows, in float32 (summed in a fixed order afterwards)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        keep = mask & (_tl.load(exact_ptr + r, mask=row_ok, other=1) == 0)[:, None]
        g = _bc_bf16_value(_tl.load(g_ptr + offsets, mask=keep, other=0).to(_tl.int32) & 0xFFFF)
        x = _bc_bf16_value(_tl.load(r_ptr + offsets, mask=keep, other=0).to(_tl.int32) & 0xFFFF)
        n = _bc_bf16_value(_tl.load(dr_ptr + offsets, mask=keep, other=0).to(_tl.int32) & 0xFFFF) - x
        pid = _tl.program_id(0)
        _tl.store(parts_ptr + 2 * pid, _tl.sum(_tl.sum(_tl.where(keep, n * g, 0.0), axis=1), axis=0))
        _tl.store(parts_ptr + 2 * pid + 1, _tl.sum(_tl.sum(_tl.where(keep, x * x, 0.0), axis=1), axis=0))

    @_triton.jit
    def _bc_ste_apply_kernel(g_ptr, r_ptr, exact_ptr, c_ptr, out_ptr, rows, width, BLOCK_R: _tl.constexpr,
                             BLOCK_K: _tl.constexpr):
        """forward_ste="scale": g' = bf16(g + r c) on the other rows, g on the exact rows (c = sum <n, g> / sum |r|^2;
        launched without FMA contraction: the multiply and the add round as in the reference implementation's torch expression)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        is_exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        gb = _tl.load(g_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF
        x = _bc_bf16_value(_tl.load(r_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF)
        corrected = _bc_bf16_bits(_bc_bf16_value(gb) + x * _tl.load(c_ptr))
        _tl.store(out_ptr + offsets, _tl.where(is_exact[:, None], gb, corrected).to(_tl.int16), mask=mask)

    @_triton.jit
    def _bc_unobserve_kernel(decoded_ptr, tokens_ptr, sums_ptr, counts_ptr, rows, width, BLOCK_R: _tl.constexpr,
                             BLOCK_K: _tl.constexpr):
        """The exact inverse of a table update by decoded bf16 values (integer atomics)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        d = _tl.load(decoded_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF
        _bc_observe(d, tokens_ptr, sums_ptr, counts_ptr, r, k, row_ok, mask, width, -1, BLOCK_R)

    @_triton.jit(do_not_specialize=["key0", "key1"])
    def _bc_gradient_kernel(src_ptr, lo_ptr, exact_ptr, rebuilt_ptr, high_ptr, low_ptr, rows, width, key0, key1,
                            step32, FROM_SYMBOLS: _tl.constexpr, REBUILD: _tl.constexpr, BLOCK_R: _tl.constexpr,
                            BLOCK_K: _tl.constexpr):
        """Both ends, gradient: the symbols s (int32 codes, or coder symbols q + lo), the dither from its hash, with
        REBUILD the reference implementation's (s - dither) * step (float32), and the two 18-bit limbs (float64) of the covariance input
        w = clamp(s, +-2047) 2^24 - (k - 2^23), 0 on exact rows (escapes are patched afterwards)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        if FROM_SYMBOLS:
            s = _tl.load(src_ptr + offsets, mask=mask, other=0).to(_tl.int32) + _tl.load(lo_ptr + k, mask=k < width,
                                                                                         other=0)[None, :]
        else:
            s = _tl.load(src_ptr + offsets, mask=mask, other=0)
        x = _bc_lowbias32(offsets ^ key0)
        x = _bc_lowbias32(x ^ key1)
        m = (x >> 8) - (1 << 23)
        if REBUILD:
            noise = m.to(_tl.float32) * (2.0 ** -24)
            _tl.store(rebuilt_ptr + offsets, (s.to(_tl.float32) - noise) * step32, mask=mask)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        w = _tl.minimum(_tl.maximum(s, -2047), 2047).to(_tl.int64) * (1 << 24) - m
        w = _tl.where(exact[:, None], 0, w)
        _tl.store(high_ptr + offsets, (w >> 18).to(_tl.float64), mask=mask)
        _tl.store(low_ptr + offsets, (w & ((1 << 18) - 1)).to(_tl.float64), mask=mask)

    # ----- the fast path's kernels (GPU, controller rate control): the sender's and receiver's device programs,
    # captured in graphs; fixed shapes, every count read from device memory -----

    @_triton.jit
    def _bc_align(x, a: _tl.constexpr):
        return (x + (a - 1)) // a * a

    @_triton.jit
    def _bc_f64(bits):
        """A float64 passed as its int64 bit pattern (Triton types Python float arguments as float32)."""
        return bits.to(_tl.int64).to(_tl.float64, bitcast=True)

    @_triton.jit
    def _bc_rint64(x):
        """Round half to even of a float64, exact for |x| < 2^51."""
        return (x + 6755399441055744.0) - 6755399441055744.0

    @_triton.jit
    def _bc_rows_kernel(coords_ptr, tokens_ptr, tokx_ptr, rms_ptr, bad_ptr, rows, width, limit, tok0, tok1, tok2,
                        tok3, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast sender, forward: per row the exact-token flag and the RMS of the coordinates (outlier test); per
        program a flag for a non-finite coordinate or one above the value limit."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        x = _bc_bf16_value(_tl.load(coords_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF)
        _tl.store(rms_ptr + r, _tl.sqrt(_tl.sum(x * x, axis=1) / width), mask=row_ok)
        token = _tl.load(tokens_ptr + r, mask=row_ok, other=-1)
        flag = (token == tok0) | (token == tok1) | (token == tok2) | (token == tok3)
        _tl.store(tokx_ptr + r, flag.to(_tl.uint8), mask=row_ok)
        bad = mask & ((x != x) | (_tl.abs(x) > limit))
        _tl.store(bad_ptr + _tl.program_id(0), _tl.max(_tl.max(bad.to(_tl.int32), axis=1), axis=0))

    @_triton.jit
    def _bc_predict_fast_kernel(coords_ptr, tokens_ptr, sums_ptr, counts_ptr, tokx_ptr, rms_ptr, median_ptr, exact_ptr,
                                extra_ptr, pred_ptr, residual_ptr, power_ptr, count_ptr, factor, rows, width,
                                SENDER: _tl.constexpr, OUTLIERS: _tl.constexpr, TABLE: _tl.constexpr,
                                RESIDUAL: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast path, forward. The table prediction float64 sums / max(counts, 2^20) -> float32 -> bf16 (0 on exact
        rows; the arithmetic of _bc_prediction_kernel). Sender: also the exact rows (exact-token flag, or an RMS above
        factor x the median: an outlier, listed in the frame), the bf16 residual coords - prediction as float32 and,
        per program, its sum of squares and the count of the other rows."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        if SENDER:
            tokx = _tl.load(tokx_ptr + r, mask=row_ok, other=0) != 0
            if OUTLIERS:
                outlier = _tl.load(rms_ptr + r, mask=row_ok, other=0.0) > _tl.load(median_ptr) * factor
            else:
                outlier = tokx & (tokx == 0)
            exact = tokx | outlier
            _tl.store(exact_ptr + r, exact.to(_tl.uint8), mask=row_ok)
            _tl.store(extra_ptr + r, (outlier & (tokx == 0)).to(_tl.uint8), mask=row_ok)
        else:
            exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        p = _tl.zeros([BLOCK_R, BLOCK_K], dtype=_tl.int32)
        if TABLE:
            token = _tl.load(tokens_ptr + r, mask=row_ok, other=0).to(_tl.int64)
            s = _tl.load(sums_ptr + token[:, None] * width + k[None, :], mask=mask, other=0)
            c = _tl.maximum(_tl.load(counts_ptr + token, mask=row_ok, other=1), 1 << 20)
            p = _bc_bf16_bits((s.to(_tl.float64) / c.to(_tl.float64)[:, None]).to(_tl.float32))
            p = _tl.where(exact[:, None], 0, p)
            _tl.store(pred_ptr + offsets, p.to(_tl.int16), mask=mask)
        if SENDER:
            x = _bc_bf16_value(_tl.load(coords_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF)
            if TABLE:
                d = _bc_bf16_value(_bc_bf16_bits(x - _bc_bf16_value(p)))
            else:
                d = x
            if RESIDUAL:
                _tl.store(residual_ptr + offsets, d, mask=mask)
            keep = mask & (exact[:, None] == 0)
            pid = _tl.program_id(0)
            _tl.store(power_ptr + pid, _tl.sum(_tl.sum(_tl.where(keep, d * d, 0.0), axis=1), axis=0))
            _tl.store(count_ptr + pid, _tl.sum((row_ok & (exact == 0)).to(_tl.int32), axis=0))

    @_triton.jit
    def _bc_convert_kernel(src_ptr, out_ptr, power_ptr, bad_ptr, rows, width, STORE: _tl.constexpr,
                           BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast sender, gradient: per program the sum of squares of the bf16 message and a non-finite flag (STORE:
        and the message as float32)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        x = _bc_bf16_value(_tl.load(src_ptr + offsets, mask=mask, other=0).to(_tl.int32) & 0xFFFF)
        if STORE:
            _tl.store(out_ptr + offsets, x, mask=mask)
        pid = _tl.program_id(0)
        _tl.store(power_ptr + pid, _tl.sum(_tl.sum(x * x, axis=1), axis=0))
        bad = mask & ((x != x) | (_tl.abs(x) == float("inf")))
        _tl.store(bad_ptr + pid, _tl.max(_tl.max(bad.to(_tl.int32), axis=1), axis=0))

    @_triton.jit
    def _bc_finalize_kernel(power_ptr, count_ptr, parts, bad_ptr, offset_ptr, step_ptr, rms_ptr, ok_ptr, low_ptr,
                            high_ptr, total_ptr, flags_ptr, hist_ptr, escapes_ptr, n_hist, width, numel,
                            GRADIENT: _tl.constexpr, BLOCK: _tl.constexpr):
        """Fast sender (one program): the message's quantizer step RMS x 2^offset from the partial sums (in a fixed
        order) and the rate controller's offset (forward: the RMS of the residual over the other rows; gradient: the
        RMS of the message, which travels too), the validity flag, and the initial values of the accumulators."""
        i0 = _tl.arange(0, BLOCK)
        acc = _tl.zeros([BLOCK], dtype=_tl.float64)
        cnt = _tl.zeros([BLOCK], dtype=_tl.int64)
        bad = _tl.zeros([BLOCK], dtype=_tl.int32)
        for start in range(0, parts, BLOCK):
            i = start + i0
            m = i < parts
            acc += _tl.load(power_ptr + i, mask=m, other=0.0).to(_tl.float64)
            bad = _tl.maximum(bad, _tl.load(bad_ptr + i, mask=m, other=0))
            if not GRADIENT:
                cnt += _tl.load(count_ptr + i, mask=m, other=0).to(_tl.int64)
        total = _tl.sum(acc, axis=0)
        ok = _tl.max(bad, axis=0) == 0
        if GRADIENT:
            rms32 = _tl.sqrt(total / numel).to(_tl.float32)
            ok = ok & (rms32 > 0.0) & (rms32 < float("inf"))
            _tl.store(rms_ptr, rms32)
            base = rms32.to(_tl.float64)
        else:
            denominator = _tl.maximum(_tl.sum(cnt, axis=0) * width, 1).to(_tl.float64)
            base = _tl.maximum(_tl.sqrt(total / denominator), 1e-30)
            _tl.store(rms_ptr, 0.0)
        _tl.store(step_ptr, (base * _tl.exp2(_tl.load(offset_ptr))).to(_tl.float32))
        _tl.store(ok_ptr, ok.to(_tl.int32))
        for start in range(0, width, BLOCK):
            i = start + i0
            m = i < width
            _tl.store(low_ptr + i, _tl.full([BLOCK], 1 << 30, _tl.int32), mask=m)
            _tl.store(high_ptr + i, _tl.full([BLOCK], -(1 << 30), _tl.int32), mask=m)
            _tl.store(total_ptr + i, _tl.zeros([BLOCK], dtype=_tl.int64), mask=m)
        for start in range(0, n_hist, BLOCK):
            i = start + i0
            _tl.store(hist_ptr + i, _tl.zeros([BLOCK], dtype=_tl.int32), mask=i < n_hist)
        _tl.store(flags_ptr + i0, _tl.zeros([BLOCK], dtype=_tl.int32), mask=i0 < 2)
        _tl.store(escapes_ptr, 0)

    @_triton.jit
    def _bc_quantize_dot_kernel(src_ptr, pred_ptr, basis_ptr, step_ptr, exact_ptr, c_ptr, low_ptr, high_ptr, total_ptr,
                                flags_ptr, keys_ptr, rows, width, HAS_PRED: _tl.constexpr, DITHER: _tl.constexpr,
                                BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr, KC: _tl.constexpr):
        """Fast sender: _bc_quantize_kernel with the rotation inside, z = x @ B as a float32 dot (x: the bf16 message,
        or with HAS_PRED its bf16 residual message - prediction); any rounding serves (the codes travel)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        z = _tl.zeros([BLOCK_R, BLOCK_K], dtype=_tl.float32)
        for kc in _tl.static_range(0, BLOCK_K, KC):
            kk = kc + _tl.arange(0, KC)
            xm = row_ok[:, None] & (kk[None, :] < width)
            xo = r[:, None].to(_tl.int64) * width + kk[None, :]
            x = _bc_bf16_value(_tl.load(src_ptr + xo, mask=xm, other=0).to(_tl.int32) & 0xFFFF)
            if HAS_PRED:
                x = _bc_bf16_value(_bc_bf16_bits(x - _bc_bf16_value(_tl.load(pred_ptr + xo, mask=xm, other=0)
                                                                    .to(_tl.int32) & 0xFFFF)))
            b = _tl.load(basis_ptr + kk[:, None] * width + k[None, :], mask=(kk[:, None] < width) & (k[None, :] < width),
                         other=0.0)
            z += _tl.dot(x, b)
        v = z / _tl.load(step_ptr)
        if DITHER:
            h = _bc_lowbias32(offsets ^ _tl.load(keys_ptr))
            h = _bc_lowbias32(h ^ _tl.load(keys_ptr + 1))
            v = v + ((h >> 8) - (1 << 23)).to(_tl.float32) * (2.0 ** -24)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        keep = mask & (exact[:, None] == 0)
        bad = keep & ((v != v) | (_tl.abs(v) > 1.0e30))
        code = _tl.where(keep & (bad == 0), _tl.minimum(_tl.maximum(_tl.floor(v + 0.5), -524288.0), 524288.0), 0.0)
        c = code.to(_tl.int32)
        _tl.store(c_ptr + offsets, c, mask=mask)
        _tl.atomic_max(flags_ptr, _tl.max(_tl.max(bad.to(_tl.int32), axis=1), axis=0))
        _tl.atomic_max(flags_ptr + 1, _tl.max(_tl.max((_tl.abs(c) >= (1 << 18)).to(_tl.int32), axis=1), axis=0))
        column = k < width
        _tl.atomic_min(low_ptr + k, _tl.min(_tl.where(mask, c, 1 << 30), axis=0), mask=column)
        _tl.atomic_max(high_ptr + k, _tl.max(_tl.where(mask, c, -(1 << 30)), axis=0), mask=column)
        _tl.atomic_add(total_ptr + k, _tl.sum(_tl.where(mask, c, 0).to(_tl.int64), axis=0), mask=column)

    @_triton.jit
    def _bc_symbols_fast_kernel(c_ptr, low_ptr, high_ptr, total_ptr, exact_ptr, lo_ptr, slots_ptr, q_ptr, hist_ptr,
                                escapes_ptr, counts_ptr, codes_ptr, rows, width, ALPHABET: _tl.constexpr,
                                CODES: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast sender: each direction's window start lo (the window of A codes: [min, max] when it fits, else
        centred on the mean) and size, written by program 0; the coder symbols clamp(c - lo, 0, A - 1), their
        histogram per direction, the escape count and (CODES) the codes as float64. As _symbols + _bc_symbols_kernel."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        km = k < width
        cmin = _tl.load(low_ptr + k, mask=km, other=0)
        cmax = _tl.load(high_ptr + k, mask=km, other=0)
        csum = _tl.load(total_ptr + k, mask=km, other=0)
        span = cmax - cmin + 1
        centre = _bc_rint64(csum.to(_tl.float64) / rows).to(_tl.int32)
        centred = _tl.minimum(_tl.maximum(centre - ALPHABET // 2, cmin), cmax - (ALPHABET - 1))
        lo = _tl.where(span <= ALPHABET, cmin, centred)
        if _tl.program_id(0) == 0:
            _tl.store(lo_ptr + k, lo, mask=km)
            _tl.store(slots_ptr + k, _tl.minimum(_tl.maximum(span, 1), ALPHABET), mask=km)
        c = _tl.load(c_ptr + offsets, mask=mask, other=0)
        shifted = c - lo[None, :]
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        outside = mask & (exact[:, None] == 0) & ((shifted < 0) | (shifted >= ALPHABET))
        q = _tl.minimum(_tl.maximum(shifted, 0), ALPHABET - 1)
        _tl.store(q_ptr + offsets, q.to(_tl.uint8), mask=mask)
        _tl.atomic_add(hist_ptr + k[None, :] * ALPHABET + q, 1, mask=mask)
        n_outside = _tl.sum(_tl.sum(outside.to(_tl.int32), axis=1), axis=0)
        _tl.store(counts_ptr + _tl.program_id(0), n_outside)
        _tl.atomic_add(escapes_ptr, n_outside)
        if CODES:
            _tl.store(codes_ptr + offsets, c.to(_tl.float64), mask=mask)

    @_triton.jit
    def _bc_tables_kernel(hist_ptr, freq_ptr, enc64_ptr, bits_ptr, rows, PRECISION: _tl.constexpr,
                          ALPHABET: _tl.constexpr, ENC: _tl.constexpr):
        """Fast sender, one program per direction: the P-bit coder frequencies of the symbol histogram (the rule of
        _quantize_counts_fast, integer), the rANS encoder table (RansTables.enc64) and the histogram's entropy."""
        k = _tl.program_id(0)
        a = _tl.arange(0, ALPHABET)
        c = _tl.load(hist_ptr + k * ALPHABET + a).to(_tl.int64)
        M: _tl.constexpr = 1 << PRECISION
        total = _tl.maximum(_tl.sum(c, axis=0), 1)
        share = c * (M - ALPHABET)
        freq = _tl.where(c > 0, share // total + 1, 1)
        left = M - _tl.sum(freq, axis=0)
        rem = _tl.where(c > 0, share % total, -1)
        before = (rem[None, :] > rem[:, None]) | ((rem[None, :] == rem[:, None]) & (a[None, :] < a[:, None]))
        rank = _tl.sum(before.to(_tl.int32), axis=1)
        freq = freq + ((rank < left) & (c > 0)).to(_tl.int64)
        _tl.store(freq_ptr + k * ALPHABET + a, freq.to(_tl.int32))
        if ENC:
            cum = _tl.cumsum(freq, axis=0) - freq
            nbits = _tl.zeros([ALPHABET], dtype=_tl.int64)
            for b in _tl.static_range(16):
                nbits += (((freq - 1) >> b) > 0).to(_tl.int64)
            rcp = ((_tl.full([ALPHABET], 1, _tl.int64) << (31 + nbits)) + freq - 1) // freq
            one = freq == 1
            rcp = _tl.where(one, 4294967295, rcp)
            bias = _tl.where(one, cum + M - 1, cum)
            _tl.store(enc64_ptr + k * ALPHABET + a, rcp | (bias << 32) | (freq << 48))
        cf = c.to(_tl.float64)
        _tl.store(bits_ptr + k, -_tl.sum(_tl.where(c > 0, cf * _tl.log2(cf / rows), 0.0), axis=0))

    @_triton.jit
    def _bc_compact_kernel(exact_ptr, extra_ptr, rows_exact_ptr, rows_extra_ptr, rowmap_ptr, totals_ptr, rows, cap,
                           HAS_EXTRA: _tl.constexpr, BLOCK: _tl.constexpr):
        """Both ends: the positions of the exact rows in increasing order (the first cap), each row's index in that
        list (rowmap, -1 elsewhere), the same list of the outlier rows, and the totals. Each program counts the rows
        before its block itself (integer, no atomics)."""
        pid = _tl.program_id(0)
        i0 = _tl.arange(0, BLOCK)
        base_e = 0
        base_x = 0
        for b in range(0, pid):
            base_e += _tl.sum(_tl.load(exact_ptr + b * BLOCK + i0).to(_tl.int32), axis=0)
            if HAS_EXTRA:
                base_x += _tl.sum(_tl.load(extra_ptr + b * BLOCK + i0).to(_tl.int32), axis=0)
        i = pid * BLOCK + i0
        m = i < rows
        e = _tl.load(exact_ptr + i, mask=m, other=0).to(_tl.int32)
        rank = base_e + _tl.cumsum(e, axis=0) - 1
        keep = m & (e != 0) & (rank < cap)
        _tl.store(rows_exact_ptr + rank, i, mask=keep)
        _tl.store(rowmap_ptr + i, _tl.where(keep, rank, -1), mask=m)
        last = pid == _tl.num_programs(0) - 1
        if last:
            _tl.store(totals_ptr, base_e + _tl.sum(e, axis=0))
        if HAS_EXTRA:
            x = _tl.load(extra_ptr + i, mask=m, other=0).to(_tl.int32)
            rank_x = base_x + _tl.cumsum(x, axis=0) - 1
            _tl.store(rows_extra_ptr + rank_x, i, mask=m & (x != 0) & (rank_x < cap))
            if last:
                _tl.store(totals_ptr + 1, base_x + _tl.sum(x, axis=0))
        else:
            if last:
                _tl.store(totals_ptr + 1, 0)

    @_triton.jit
    def _bc_sections_kernel(frame_ptr, frame16_ptr, frame32_ptr, lo_ptr, slots_ptr, freq_ptr, totals_ptr, escapes_ptr,
                            rows_extra_ptr, rows_exact_ptr, source_ptr, ok_ptr, flags_ptr, stream_ptr, step_ptr,
                            rms_ptr, bits_ptr, offset_ptr, info_ptr, finfo_ptr, rows, width, room, capacity, cap,
                            max_escapes, gain_bits, target_bits, coordinates_bits, HAS_EXTRA: _tl.constexpr,
                            WIDE_POS: _tl.constexpr,
                            ALPHABET: _tl.constexpr, BLOCK_K: _tl.constexpr, RB: _tl.constexpr, PB: _tl.constexpr):
        """Fast sender: the frame's sections after the stream at offsets from the device counts (program 0: the
        window starts and sizes, the frequencies of the windows, the outlier positions, zeroed alignment padding,
        the info vector for the one host synchronization and the controller's next offset; the other programs: the
        exact tokens' bf16 values). The layout of _sections / _encode_body."""
        pid = _tl.program_id(0)
        kk = _tl.arange(0, BLOCK_K)
        km = kk < width
        stream = _tl.load(stream_ptr).to(_tl.int64)
        slots = _tl.load(slots_ptr + kk, mask=km, other=0)
        n_table = _tl.sum(slots, axis=0).to(_tl.int64)
        n_exact = _tl.load(totals_ptr).to(_tl.int64)
        n_extra = _tl.load(totals_ptr + 1).to(_tl.int64)
        t0 = _bc_align(64 + stream, 16)
        f0 = _bc_align(t0 + 3 * width, 4)
        o0 = _bc_align(f0 + 2 * n_table, 4)
        if WIDE_POS:
            o_end = o0 + 4 * n_extra
        else:
            o_end = o0 + 2 * n_extra
        x0 = _bc_align(o_end, 4)
        e0 = _bc_align(x0 + 2 * n_exact * width, 4)
        if pid == 0:
            lo = _tl.load(lo_ptr + kk, mask=km, other=0)
            _tl.store(frame16_ptr + t0 // 2 + kk, lo.to(_tl.int16), mask=km)
            _tl.store(frame_ptr + t0 + 2 * width + kk, (slots - 1).to(_tl.uint8), mask=km)
            prefix = _tl.cumsum(slots, axis=0) - slots
            aa = _tl.arange(0, ALPHABET)
            inside = km[:, None] & (aa[None, :] < slots[:, None])
            f = _tl.load(freq_ptr + kk[:, None] * ALPHABET + aa[None, :], mask=inside, other=0)
            _tl.store(frame16_ptr + f0 // 2 + prefix[:, None] + aa[None, :], f.to(_tl.int16), mask=inside)
            pad = _tl.arange(0, 16)
            zero = _tl.zeros([16], dtype=_tl.uint8)
            _tl.store(frame_ptr + 64 + stream + pad, zero, mask=64 + stream + pad < t0)
            _tl.store(frame_ptr + t0 + 3 * width + pad, zero, mask=t0 + 3 * width + pad < f0)
            _tl.store(frame_ptr + f0 + 2 * n_table + pad, zero, mask=f0 + 2 * n_table + pad < o0)
            _tl.store(frame_ptr + o_end + pad, zero, mask=o_end + pad < x0)
            _tl.store(frame_ptr + x0 + 2 * n_exact * width + pad, zero, mask=x0 + 2 * n_exact * width + pad < e0)
            if HAS_EXTRA:
                for start in range(0, n_extra, PB):
                    j = start + _tl.arange(0, PB)
                    jm = (j < n_extra) & (j < cap)
                    position = _tl.load(rows_extra_ptr + j, mask=jm, other=0)
                    if WIDE_POS:
                        _tl.store(frame32_ptr + o0 // 4 + j, position, mask=jm)
                    else:
                        _tl.store(frame16_ptr + o0 // 2 + j, position.to(_tl.int16), mask=jm)
            n_escapes = _tl.load(escapes_ptr).to(_tl.int64)
            flags = _tl.maximum(_tl.load(flags_ptr), _tl.load(flags_ptr + 1))
            valid = ((_tl.load(ok_ptr) != 0) & (flags == 0) & (stream <= room) & (n_exact <= cap)
                     & (n_exact < rows) & (n_escapes <= max_escapes) & (e0 + 8 * n_escapes <= capacity))
            bits = _tl.sum(_tl.load(bits_ptr + kk, mask=km, other=0.0), axis=0)
            offset = _tl.load(offset_ptr) + _bc_f64(gain_bits) * (bits - _bc_f64(target_bits)) / _bc_f64(coordinates_bits)
            _tl.store(finfo_ptr, bits)
            _tl.store(finfo_ptr + 1, _tl.minimum(_tl.maximum(offset, -8.0), 8.0))
            _tl.store(info_ptr, e0)
            _tl.store(info_ptr + 1, valid.to(_tl.int64))
            _tl.store(info_ptr + 2, n_escapes)
            _tl.store(info_ptr + 3, n_exact)
            _tl.store(info_ptr + 4, n_extra)
            _tl.store(info_ptr + 5, stream)
            _tl.store(info_ptr + 6, n_table)
            _tl.store(info_ptr + 7, _tl.load(step_ptr).to(_tl.int32, bitcast=True).to(_tl.int64))
            _tl.store(info_ptr + 8, _tl.load(rms_ptr).to(_tl.int32, bitcast=True).to(_tl.int64))
        else:
            i = (pid - 1) * RB + _tl.arange(0, RB)
            im = (i < n_exact) & (i < cap)
            row = _tl.load(rows_exact_ptr + i, mask=im, other=0).to(_tl.int64)
            vm = im[:, None] & km[None, :]
            v = _tl.load(source_ptr + row[:, None] * width + kk[None, :], mask=vm, other=0)
            _tl.store(frame16_ptr + x0 // 2 + i[:, None].to(_tl.int64) * width + kk[None, :], v, mask=vm)

    @_triton.jit
    def _bc_escape_list_kernel(c_ptr, lo_ptr, exact_ptr, counts_ptr, info_ptr, frame32_ptr, rows, width, max_escapes,
                               ALPHABET: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast sender: the escapes (flat index, code) of the codes outside their direction's window, other rows, in
        increasing index order (torch.nonzero's), at the frame's escape section; only for a coded frame. Programs as
        _bc_symbols_fast_kernel's, each placed after the escapes of the programs before it."""
        pid = _tl.program_id(0)
        mine = _tl.load(counts_ptr + pid)
        if mine > 0:
            if _tl.load(info_ptr + 1) != 0:
                i0 = _tl.arange(0, 1024)
                before = _tl.zeros([1024], dtype=_tl.int32)
                for start in range(0, pid, 1024):
                    j = start + i0
                    before += _tl.load(counts_ptr + j, mask=j < pid, other=0)
                base = _tl.sum(before, axis=0)
                r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
                c = _tl.load(c_ptr + offsets, mask=mask, other=0)
                lo = _tl.load(lo_ptr + k, mask=k < width, other=0)
                shifted = c - lo[None, :]
                exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
                outside = mask & (exact[:, None] == 0) & ((shifted < 0) | (shifted >= ALPHABET))
                flat_out = _tl.reshape(outside.to(_tl.int32), [BLOCK_R * BLOCK_K])
                slot = base + _tl.cumsum(flat_out, axis=0) - 1
                keep = (flat_out != 0) & (slot < max_escapes)
                n = _tl.load(info_ptr + 2)
                e4 = _tl.load(info_ptr) // 4
                _tl.store(frame32_ptr + e4 + slot, _tl.reshape(offsets, [BLOCK_R * BLOCK_K]).to(_tl.int32), mask=keep)
                _tl.store(frame32_ptr + e4 + n + slot, _tl.reshape(c, [BLOCK_R * BLOCK_K]), mask=keep)

    @_triton.jit
    def _bc_frame_offsets(frame32_ptr, width, WIDE_POS: _tl.constexpr):
        """Receiver: the section offsets of a coded frame from its header words (as _sections)."""
        n_exact = _tl.load(frame32_ptr + 6).to(_tl.int64)
        n_extra = _tl.load(frame32_ptr + 7).to(_tl.int64)
        n_table = _tl.load(frame32_ptr + 9).to(_tl.int64)
        stream = _tl.load(frame32_ptr + 11).to(_tl.int64)
        t0 = _bc_align(64 + stream, 16)
        f0 = _bc_align(t0 + 3 * width, 4)
        o0 = _bc_align(f0 + 2 * n_table, 4)
        if WIDE_POS:
            x0 = _bc_align(o0 + 4 * n_extra, 4)
        else:
            x0 = _bc_align(o0 + 2 * n_extra, 4)
        e0 = _bc_align(x0 + 2 * n_exact * width, 4)
        return t0, f0, o0, x0, e0, n_extra, n_exact

    @_triton.jit
    def _bc_decoder_tables_kernel(frame_ptr, frame16_ptr, frame32_ptr, lo_ptr, enc_ptr, dec_ptr, sym_ptr, width,
                                  PRECISION: _tl.constexpr, ALPHABET: _tl.constexpr, MODE: _tl.constexpr,
                                  TABLES: _tl.constexpr, BLOCK_K: _tl.constexpr, BLOCK_S: _tl.constexpr):
        """Fast receiver, program (direction k, symbol a): the direction's window start, its frequencies (the frame's
        values inside the window, 1 outside), enc, and the rANS decoder slot tables of RansTables over the slots of
        symbol a (MODE 0 'packed': dec; 1 'wide': dec and sym; 2 'split': sym); _coder_tables(decoder=True)'s values."""
        k = _tl.program_id(0)
        a = _tl.program_id(1)
        t0, f0, o0, x0, e0, n_extra, n_exact = _bc_frame_offsets(frame32_ptr, width, False)
        if a == 0:
            _tl.store(lo_ptr + k, _tl.load(frame16_ptr + t0 // 2 + k).to(_tl.int32))
        if TABLES:
            kk = _tl.arange(0, BLOCK_K)
            km = kk < width
            slots_all = _tl.where(km, _tl.load(frame_ptr + t0 + 2 * width + kk, mask=km, other=0).to(_tl.int32) + 1, 0)
            prefix_all = _tl.cumsum(slots_all, axis=0) - slots_all
            slots = _tl.sum(_tl.where(kk == k, slots_all, 0), axis=0)
            prefix = _tl.sum(_tl.where(kk == k, prefix_all, 0), axis=0)
            aa = _tl.arange(0, ALPHABET)
            inside = aa < slots
            freq = _tl.load(frame16_ptr + f0 // 2 + prefix + aa, mask=inside, other=1).to(_tl.int32) & 0xFFFF
            freq = _tl.where(inside, freq, 1)
            cum = _tl.cumsum(freq, axis=0) - freq
            if a == 0:
                _tl.store(enc_ptr + k * ALPHABET + aa, freq | (cum << 16))
            f = _tl.sum(_tl.where(aa == a, freq, 0), axis=0)
            c = _tl.sum(_tl.where(aa == a, cum, 0), axis=0)
            M: _tl.constexpr = 1 << PRECISION
            for start in range(0, f, BLOCK_S):
                j = start + _tl.arange(0, BLOCK_S)
                jm = j < f
                if MODE == 0:
                    _tl.store(dec_ptr + k * M + c + j, a | (f << 8) | (j << 20), mask=jm)
                else:
                    if MODE == 1:
                        _tl.store(dec_ptr + k * M + c + j, f | (j << 16), mask=jm)
                    _tl.store(sym_ptr + k * M + c + j, _tl.full([BLOCK_S], 0, _tl.int32).to(_tl.uint8) + a.to(_tl.uint8),
                              mask=jm)

    @_triton.jit
    def _bc_receiver_mask_kernel(tokens_ptr, frame16_ptr, frame32_ptr, exact_ptr, rows, width, cap, tok0, tok1, tok2,
                                 tok3, WIDE_POS: _tl.constexpr, BLOCK: _tl.constexpr, PB: _tl.constexpr):
        """Fast receiver, forward: the exact rows, from the token ids and the frame's outlier positions."""
        i = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        m = i < rows
        token = _tl.load(tokens_ptr + i, mask=m, other=-1)
        flag = (token == tok0) | (token == tok1) | (token == tok2) | (token == tok3)
        t0, f0, o0, x0, e0, n_extra, n_exact = _bc_frame_offsets(frame32_ptr, width, WIDE_POS)
        n_extra = _tl.minimum(n_extra, cap)
        for start in range(0, n_extra, PB):
            j = start + _tl.arange(0, PB)
            jm = j < n_extra
            if WIDE_POS:
                position = _tl.load(frame32_ptr + o0 // 4 + j, mask=jm, other=-1)
            else:
                position = _tl.load(frame16_ptr + o0 // 2 + j, mask=jm, other=-1).to(_tl.int32) & 0xFFFF
            hit = _tl.sum(((position[None, :] == i[:, None]) & jm[None, :]).to(_tl.int32), axis=1)
            flag = flag | (hit > 0)
        _tl.store(exact_ptr + i, flag.to(_tl.uint8), mask=m)

    @_triton.jit
    def _bc_escape_codes_kernel(frame32_ptr, codes_ptr, width, WIDE_POS: _tl.constexpr, BLOCK: _tl.constexpr):
        """Fast receiver, forward (one program): the escaped codes from the frame's list into the float64 codes."""
        t0, f0, o0, x0, e0, n_extra, n_exact = _bc_frame_offsets(frame32_ptr, width, WIDE_POS)
        n = _tl.load(frame32_ptr + 10)
        for start in range(0, n, BLOCK):
            j = start + _tl.arange(0, BLOCK)
            jm = j < n
            index = _tl.load(frame32_ptr + e0 // 4 + j, mask=jm, other=0).to(_tl.int64)
            value = _tl.load(frame32_ptr + e0 // 4 + n + j, mask=jm, other=0)
            _tl.store(codes_ptr + index, value.to(_tl.float64), mask=jm)

    @_triton.jit
    def _bc_limbs_kernel(src_ptr, lo_ptr, exact_ptr, rebuilt_ptr, high_ptr, low_ptr, keys_ptr, step_ptr, rows, width,
                         FROM_SYMBOLS: _tl.constexpr, REBUILD: _tl.constexpr, BLOCK_R: _tl.constexpr,
                         BLOCK_K: _tl.constexpr):
        """_bc_gradient_kernel with the dither keys and the step read from device memory (for captured graphs)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        if FROM_SYMBOLS:
            s = _tl.load(src_ptr + offsets, mask=mask, other=0).to(_tl.int32) + _tl.load(lo_ptr + k, mask=k < width,
                                                                                         other=0)[None, :]
        else:
            s = _tl.load(src_ptr + offsets, mask=mask, other=0)
        x = _bc_lowbias32(offsets ^ _tl.load(keys_ptr))
        x = _bc_lowbias32(x ^ _tl.load(keys_ptr + 1))
        m = (x >> 8) - (1 << 23)
        if REBUILD:
            noise = m.to(_tl.float32) * (2.0 ** -24)
            _tl.store(rebuilt_ptr + offsets, (s.to(_tl.float32) - noise) * _tl.load(step_ptr), mask=mask)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        w = _tl.minimum(_tl.maximum(s, -2047), 2047).to(_tl.int64) * (1 << 24) - m
        w = _tl.where(exact[:, None], 0, w)
        _tl.store(high_ptr + offsets, (w >> 18).to(_tl.float64), mask=mask)
        _tl.store(low_ptr + offsets, (w & ((1 << 18) - 1)).to(_tl.float64), mask=mask)

    @_triton.jit
    def _bc_escape_gradient_kernel(frame32_ptr, rebuilt_ptr, high_ptr, low_ptr, keys_ptr, step_ptr, width,
                                   BLOCK: _tl.constexpr):
        """Fast receiver, gradient (one program): the escaped symbols from the frame's list into the rebuilt values
        and the covariance limbs (the arithmetic of gradient_decode and _gradient_state)."""
        t0, f0, o0, x0, e0, n_extra, n_exact = _bc_frame_offsets(frame32_ptr, width, False)
        n = _tl.load(frame32_ptr + 10)
        key0 = _tl.load(keys_ptr)
        key1 = _tl.load(keys_ptr + 1)
        step = _tl.load(step_ptr)
        for start in range(0, n, BLOCK):
            j = start + _tl.arange(0, BLOCK)
            jm = j < n
            index = _tl.load(frame32_ptr + e0 // 4 + j, mask=jm, other=0).to(_tl.int64)
            value = _tl.load(frame32_ptr + e0 // 4 + n + j, mask=jm, other=0)
            x = _bc_lowbias32(_bc_lowbias32(index ^ key0) ^ key1)
            m = (x >> 8) - (1 << 23)
            _tl.store(rebuilt_ptr + index, (value.to(_tl.float32) - m.to(_tl.float32) * (2.0 ** -24)) * step, mask=jm)
            w = _tl.minimum(_tl.maximum(value, -2047), 2047).to(_tl.int64) * (1 << 24) - m
            _tl.store(high_ptr + index, (w >> 18).to(_tl.float64), mask=jm)
            _tl.store(low_ptr + index, (w & ((1 << 18) - 1)).to(_tl.float64), mask=jm)

    @_triton.jit(do_not_specialize=["exact_off"])
    def _bc_gradient_out_kernel(d_ptr, rowmap_ptr, exact_ptr, exact_off, out_ptr, rows, width, BLOCK_R: _tl.constexpr,
                                BLOCK_K: _tl.constexpr):
        """Fast receiver, gradient: the float32 decode to bf16 (round to nearest even), exact rows from the frame's
        values (at element exact_off of exact_ptr)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        d = _bc_bf16_bits(_tl.load(d_ptr + offsets, mask=mask, other=0.0))
        m = _tl.load(rowmap_ptr + r, mask=row_ok, other=-1)
        is_exact = m >= 0
        e = _tl.load(exact_ptr + exact_off + m.to(_tl.int64)[:, None] * width + k[None, :],
                     mask=mask & is_exact[:, None], other=0)
        _tl.store(out_ptr + offsets, _tl.where(is_exact[:, None], e.to(_tl.int32) & 0xFFFF, d).to(_tl.int16), mask=mask)

    @_triton.jit(do_not_specialize=["scale_bits"])
    def _bc_bracket_kernel(parts_ptr, bracket_ptr, scale_bits, chunks, size, CHUNKS: _tl.constexpr,
                           BLOCK: _tl.constexpr):
        """Both ends, forward state: bracket += (sum of the exact partial Grams) * step^2 (rounded as the torch
        expression bracket.add_(gram * scale); launched without FMA contraction)."""
        i = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        m = i < size
        c = _tl.arange(0, CHUNKS)
        cm = (c[:, None] < chunks) & m[None, :]
        g = _tl.sum(_tl.load(parts_ptr + c[:, None] * size + i[None, :], mask=cm, other=0.0), axis=0)   # exact
        b = _tl.load(bracket_ptr + i, mask=m, other=0.0)
        _tl.store(bracket_ptr + i, b + g * _bc_f64(scale_bits), mask=m)

    @_triton.jit(do_not_specialize=["scale_bits", "keep_bits", "add_bits"])
    def _bc_cov_kernel(hh_ptr, hl_ptr, ll_ptr, cov_ptr, chunks, width, scale_bits, keep_bits, add_bits,
                       CHUNKS: _tl.constexpr, BLOCK: _tl.constexpr):
        """Both ends, gradient state: cov = cov * keep + ((hh 2^36 + (hl + hl^T) 2^18 + ll) * scale) * add from the
        exact partial limb Grams, operation for operation as _gradient_state (launched without FMA contraction)."""
        size = width * width
        i = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        m = i < size
        t = (i % width) * width + i // width
        c = _tl.arange(0, CHUNKS)
        cm = (c[:, None] < chunks) & m[None, :]
        base = c[:, None] * size
        hh = _tl.sum(_tl.load(hh_ptr + base + i[None, :], mask=cm, other=0.0), axis=0)          # exact sums
        hl = _tl.sum(_tl.load(hl_ptr + base + i[None, :], mask=cm, other=0.0), axis=0)
        lh = _tl.sum(_tl.load(hl_ptr + base + t[None, :], mask=cm, other=0.0), axis=0)
        ll = _tl.sum(_tl.load(ll_ptr + base + i[None, :], mask=cm, other=0.0), axis=0)
        update = ((hh * 68719476736.0 + (hl + lh) * 262144.0) + ll) * _bc_f64(scale_bits)
        cov = _tl.load(cov_ptr + i, mask=m, other=0.0) * _bc_f64(keep_bits)
        _tl.store(cov_ptr + i, cov + update * _bc_f64(add_bits), mask=m)

    @_triton.jit
    def _bc_det_matmul_kernel(a_ptr, b_ptr, out_ptr, n, k, m, KP: _tl.constexpr, LEVELS: _tl.constexpr,
                              BI: _tl.constexpr, BJ: _tl.constexpr):
        """_det_matmul's out = a @ b in float64 with its fixed pairwise summation tree over k (padded with zeros to the
        power of two KP): products, then pairs (0, 1), (2, 3), ..., then pairs of pairs; launched without FMA
        contraction, so every operation is the torch version's."""
        i = _tl.program_id(0) * BI + _tl.arange(0, BI)
        j = _tl.program_id(1) * BJ + _tl.arange(0, BJ)
        kk = _tl.arange(0, KP)
        a = _tl.load(a_ptr + i[:, None] * k + kk[None, :], mask=(i[:, None] < n) & (kk[None, :] < k), other=0.0)
        b = _tl.load(b_ptr + kk[:, None] * m + j[None, :], mask=(kk[:, None] < k) & (j[None, :] < m), other=0.0)
        p = a[:, :, None] * b[None, :, :]                                   # [BI, KP, BJ]
        for level in _tl.static_range(1, LEVELS + 1):
            p = _tl.sum(_tl.reshape(p, [BI, KP >> level, 2, BJ]), axis=2)
        out = _tl.reshape(p, [BI, BJ])
        _tl.store(out_ptr + i[:, None] * m + j[None, :], out, mask=(i[:, None] < n) & (j[None, :] < m))

    @_triton.jit(do_not_specialize=["factor_bits"])
    def _bc_decay_kernel(x_ptr, n, factor_bits, BLOCK: _tl.constexpr):
        """Token table decay in place: round(x * factor) for int64 x (|x| < 2^53), round half to even, as torch's
        round(x.to(float64) * factor).to(int64) (launched without FMA contraction)."""
        i = _tl.program_id(0).to(_tl.int64) * BLOCK + _tl.arange(0, BLOCK)
        m = i < n
        v = _tl.load(x_ptr + i, mask=m, other=0).to(_tl.float64) * _bc_f64(factor_bits)
        r = _tl.floor(v + 0.5)
        r = _tl.where((r - v == 0.5) & ((r.to(_tl.int64) & 1) != 0), r - 1.0, r)
        r = _tl.where(_tl.abs(v) >= 4503599627370496.0, v, r)
        _tl.store(x_ptr + i, r.to(_tl.int64), mask=m)
    # ----- TCQ (8-state Ungerboeck trellis; previous / label / successor tables packed: _TCQ_PREVIOUS etc.) -----

    @_triton.jit
    def _bc_tcq_rint(x):
        """Round half to even of a float32, exact for |x| < 2^22 (torch.round)."""
        return (x + 12582912.0) - 12582912.0

    @_triton.jit
    def _bc_tcq_dist(w, j: _tl.constexpr):
        """(w - the nearest point of 4Z + j)^2, float32, the reference implementation's expression."""
        d = w - (4.0 * _bc_tcq_rint((w - j) * 0.25) + j)
        return d * d

    @_triton.jit
    def _bc_hash32(x):
        """lowbias32 of uint32 values (native 32-bit products: the same integers as _bc_lowbias32)."""
        x = x ^ (x >> 16)
        x = x * 0x7FEB352D
        x = x ^ (x >> 15)
        x = x * 0x846CA68B
        return x ^ (x >> 16)

    @_triton.jit
    def _bc_tcq_u(flat, key0, key1):
        """The dither u = k 2^-22 (uniform on [0, 4)) of the elements of row-major index `flat` (int32, < 2^31); k the
        24-bit hash (keys as uint32)."""
        h = _bc_hash32(_bc_hash32(flat.to(_tl.uint32) ^ key0) ^ key1)
        return (h >> 8).to(_tl.float32) * (2.0 ** -22)

    @_triton.jit
    def _bc_tcq_w(y_ptr, flat, offsets, mask, step, key0, key1, DITHER: _tl.constexpr):
        """The quantizer input y / step + u at memory offsets of y (u: _bc_tcq_u of the row-major index `flat`);
        without DITHER (the forward leg) y / step."""
        y = _tl.load(y_ptr + offsets, mask=mask, other=0.0)
        if DITHER:
            return y / step + _bc_tcq_u(flat, key0, key1)
        return y / step

    @_triton.jit
    def _bc_tcq_viterbi_kernel(y_ptr, step_ptr, keys_ptr, choices_ptr, points_ptr, rows, width,
                               LABELS: _tl.constexpr, PREVIOUS: _tl.constexpr, BLOCK_R: _tl.constexpr,
                               UNROLL: _tl.constexpr, DITHER: _tl.constexpr):
        """The reference implementation's TCQTrellis.quantize, one row (token) per lane, on the transposed layout [K, rows] (coalesced
        column loads): the 8 path costs (float32, from state 0), per coordinate the two branches into each state
        (first wins ties), one choice byte per (coordinate, row), then the traceback from the lowest final state
        (first on ties) rebuilding the points (int32, [K, rows]). Launched without FMA contraction: every operation
        rounds as the reference implementation's torch code. DITHER: the gradient leg's subtractive dither (the forward leg has none)."""
        r = _tl.program_id(0) * BLOCK_R + _tl.arange(0, BLOCK_R)
        ok = r < rows
        flat_row = r * width
        step = _tl.load(step_ptr)
        key0 = _tl.load(keys_ptr).to(_tl.uint32)
        key1 = _tl.load(keys_ptr + 1).to(_tl.uint32)
        inf = float("inf")
        c0 = _tl.zeros([BLOCK_R], dtype=_tl.float32)
        c1 = c0 + inf
        c2 = c0 + inf
        c3 = c0 + inf
        c4 = c0 + inf
        c5 = c0 + inf
        c6 = c0 + inf
        c7 = c0 + inf
        for t in _tl.range(0, width, loop_unroll_factor=UNROLL):
            column = t * rows + r
            w = _bc_tcq_w(y_ptr, flat_row + t, column, ok, step, key0, key1, DITHER)
            d0 = _bc_tcq_dist(w, 0)
            d1 = _bc_tcq_dist(w, 1)
            d2 = _bc_tcq_dist(w, 2)
            d3 = _bc_tcq_dist(w, 3)
            f0, s0 = c0 + d0, c4 + d2
            f1, s1 = c2 + d0, c6 + d2
            f2, s2 = c0 + d2, c4 + d0
            f3, s3 = c2 + d2, c6 + d0
            f4, s4 = c3 + d1, c7 + d3
            f5, s5 = c1 + d1, c5 + d3
            f6, s6 = c3 + d3, c7 + d1
            f7, s7 = c1 + d3, c5 + d1
            byte = ((s0 < f0).to(_tl.int32) | ((s1 < f1).to(_tl.int32) << 1) | ((s2 < f2).to(_tl.int32) << 2)
                    | ((s3 < f3).to(_tl.int32) << 3) | ((s4 < f4).to(_tl.int32) << 4) | ((s5 < f5).to(_tl.int32) << 5)
                    | ((s6 < f6).to(_tl.int32) << 6) | ((s7 < f7).to(_tl.int32) << 7))
            _tl.store(choices_ptr + column, byte.to(_tl.uint8), mask=ok)
            c0 = _tl.minimum(f0, s0)
            c1 = _tl.minimum(f1, s1)
            c2 = _tl.minimum(f2, s2)
            c3 = _tl.minimum(f3, s3)
            c4 = _tl.minimum(f4, s4)
            c5 = _tl.minimum(f5, s5)
            c6 = _tl.minimum(f6, s6)
            c7 = _tl.minimum(f7, s7)
        best = c0                                          # lowest final cost, the first state on ties
        state = _tl.zeros([BLOCK_R], dtype=_tl.int32)
        better = c1 < best
        state = _tl.where(better, 1, state)
        best = _tl.minimum(best, c1)
        better = c2 < best
        state = _tl.where(better, 2, state)
        best = _tl.minimum(best, c2)
        better = c3 < best
        state = _tl.where(better, 3, state)
        best = _tl.minimum(best, c3)
        better = c4 < best
        state = _tl.where(better, 4, state)
        best = _tl.minimum(best, c4)
        better = c5 < best
        state = _tl.where(better, 5, state)
        best = _tl.minimum(best, c5)
        better = c6 < best
        state = _tl.where(better, 6, state)
        best = _tl.minimum(best, c6)
        better = c7 < best
        state = _tl.where(better, 7, state)
        labels = _tl.full([BLOCK_R], LABELS, _tl.int64)
        previous = _tl.full([BLOCK_R], PREVIOUS, _tl.int64)
        for tt in _tl.range(0, width, loop_unroll_factor=UNROLL):
            t = width - 1 - tt
            column = t * rows + r
            byte = _tl.load(choices_ptr + column, mask=ok, other=0).to(_tl.int32)
            index = 2 * state + ((byte >> state) & 1)
            subset = ((labels >> (2 * index).to(_tl.int64)) & 3).to(_tl.float32)
            w = _bc_tcq_w(y_ptr, flat_row + t, column, ok, step, key0, key1, DITHER)
            point = 4.0 * _bc_tcq_rint((w - subset) * 0.25) + subset
            _tl.store(points_ptr + column, point.to(_tl.int32), mask=ok)
            state = ((previous >> (3 * index).to(_tl.int64)) & 7).to(_tl.int32)

    # ----- TCQ stream decoder: rans_gpu's 'RANS2' decode loop (streams of G lanes sharing a word stream, the
    # window of the next G words, ballot ranks), each lane following the trellis of its rows -----

    @_triton.jit
    def _bc_or(a, b):
        return a | b

    @_triton.jit
    def _bc_popc(v):
        """Population count of int32 values (rans_gpu._popc)."""
        u = v.to(_tl.uint32, bitcast=True)
        u = u - ((u >> 1) & 0x55555555)
        u = (u & 0x33333333) + ((u >> 2) & 0x33333333)
        u = (u + (u >> 4)) & 0x0F0F0F0F
        u = (u * 0x01010101) >> 24
        return u.to(_tl.int32, bitcast=True)

    @_triton.jit
    def _bc_ballot(flag, g, G: _tl.constexpr):
        """flag [R, G] -> (rank = set flags before the lane in its stream, count [R]) (rans_gpu._ballot, G <= 32)."""
        bits = _tl.reduce(flag.to(_tl.int32) << g[None, :], 1, _bc_or)
        rank = _bc_popc(bits[:, None] & ((1 << g[None, :]) - 1))
        return rank, _bc_popc(bits)

    @_triton.jit
    def _bc_tcq_model_kernel(index_ptr, exact_ptr, sbin_ptr, mean_ptr, keys_ptr, out_ptr, rows, width,
                             NDELTA: _tl.constexpr, EXACT: _tl.constexpr, BLOCK: _tl.constexpr):
        """Receiver, before the stream: the model of every element (j, r) of the transposed layout [K, rows] for both
        parities b0 of its point, as _tcq_classes computes it (centre (u + m - b0) / 2 in float32, base = floor(centre +
        1/2), the delta bin; the sigma bin of the row's level; exact rows: the exact class):
        v = cls_0 | (base_0 + 1) << 8 | cls_1 << 10 | (base_1 + 1) << 18 (base in [-1, 2]). Launched without FMA."""
        j = _tl.program_id(1)
        r = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        ok = r < rows
        level = _tl.load(index_ptr + r, mask=ok, other=0).to(_tl.int32)
        exact = _tl.load(exact_ptr + r, mask=ok, other=0) != 0
        sigma = _tl.load(sbin_ptr + level * width + j, mask=ok, other=0)
        mean = _tl.load(mean_ptr + j)
        u = _bc_tcq_u(r * width + j, _tl.load(keys_ptr).to(_tl.uint32), _tl.load(keys_ptr + 1).to(_tl.uint32))
        v = _tl.zeros([BLOCK], dtype=_tl.int32)
        for b0 in _tl.static_range(2):
            centre = ((u + mean) - b0) * 0.5
            base = _tl.floor(centre + 0.5)
            delta = _tl.minimum(_tl.maximum(_tl.floor(((centre - base) + 0.5) * NDELTA), 0.0), NDELTA - 1.0)
            cls = _tl.where(exact, EXACT, sigma * NDELTA + delta.to(_tl.int32))
            v = v | ((cls | ((base.to(_tl.int32) + 1) << 8)) << (10 * b0))
        _tl.store(out_ptr + j * rows + r, v, mask=ok)

    @_triton.jit
    def _bc_tcq_point(sym, base, b0, packed, t, SUCCESSORS: _tl.constexpr, RPL: _tl.constexpr, A: _tl.constexpr,
                      LOW: _tl.constexpr):
        """The point of a decoded symbol (an escape keeps c's parity only) and the lane's packed trellis states after
        it (3 bits per row slot)."""
        c = _tl.where(sym < A - 2, sym + LOW + base, sym - (A - 2))
        slot = (t % RPL).to(_tl.int64)
        state = (packed >> (3 * slot)) & 7
        successors = _tl.full(state.shape, SUCCESSORS, _tl.int64)
        nxt = (successors >> (3 * (2 * state + (c & 1).to(_tl.int64)))) & 7
        packed = (packed & ~(7 << (3 * slot))) | (nxt << (3 * slot))
        return 2 * c + b0, packed

    @_triton.jit
    def _bc_tcq_select(v, packed, t, RPL: _tl.constexpr):
        """Class, base and parity of step t from its model value and the trellis state of its row slot."""
        b0 = ((packed >> (3 * (t % RPL))) & 1).to(_tl.int32)
        sel = v >> (10 * b0)
        return sel & 0xFF, ((sel >> 8) & 3) - 1, b0

    @_triton.jit
    def _bc_tcq_decode_kernel(pay16_ptr, pay32_ptr, dec_ptr, model_ptr, out_ptr, L, T, S, counts_off, states_off,
                              data_off16, P: _tl.constexpr, A: _tl.constexpr, LOW: _tl.constexpr, G: _tl.constexpr,
                              R: _tl.constexpr, S_P2: _tl.constexpr, TAIL: _tl.constexpr, RPL: _tl.constexpr,
                              SUCCESSORS: _tl.constexpr, UNROLL: _tl.constexpr):
        """The TCQ coordinate stream of a frame (rans_gpu 'RANS2', row coding order of the transposed [K, rows]
        symbols = column order of [rows, K]; L = rows / RPL lanes of T = RPL K steps, the last TAIL raw in the final
        state; 'packed' P = 12 tables: one lookup per symbol): each step's class from the element's model value (both
        parities, prefetched three steps ahead) and the parity of its row's trellis state, which the lane follows;
        the points int32 [K, rows] (escaped points carry their parity only)."""
        pid = _tl.program_id(0)
        srow = pid * R + _tl.arange(0, R)
        g = _tl.arange(0, G)
        lane = srow[:, None] * G + g[None, :]
        j = _tl.arange(0, S_P2)
        cnts = _tl.load(pay32_ptr + counts_off + j, mask=j < S, other=0)
        before = _tl.sum(_tl.where(j[None, :] < srow[:, None], cnts[None, :], 0), axis=1)
        mine = _tl.sum(_tl.where(j[None, :] == srow[:, None], cnts[None, :], 0), axis=1)
        ptr = data_off16 + before + mine
        win = _tl.load(pay16_ptr + (ptr[:, None] - G + g[None, :])).to(_tl.int32)
        x = _tl.load(pay32_ptr + states_off + lane)
        packed = _tl.zeros(lane.shape, dtype=_tl.int64)
        v1 = _tl.load(model_ptr + L + lane)
        v2 = _tl.load(model_ptr + 2 * L + lane)
        cls, base, b0 = _bc_tcq_select(_tl.load(model_ptr + lane), packed, 0, RPL)
        M: _tl.constexpr = 1 << P
        for t in _tl.range(0, T - TAIL, loop_unroll_factor=UNROLL):
            e = _tl.load(dec_ptr + (cls << P) + (x & (M - 1)))
            v3 = _tl.load(model_ptr + (t + 3) * L + lane, mask=t + 3 < T, other=0)
            x = ((e >> 8) & 0xFFF) * (x >> P) + ((e >> 20) & 0xFFF)
            need = x < 32768
            rank, cnt = _bc_ballot(need, g, G)
            w = _tl.gather(win, _tl.minimum(G - cnt[:, None] + rank, G - 1), 1)
            ptr = ptr - cnt
            win = _tl.load(pay16_ptr + (ptr[:, None] - G + g[None, :])).to(_tl.int32)
            x = _tl.where(need, (x << 16) | w, x)
            point, packed = _bc_tcq_point(e & 0xFF, base, b0, packed, t, SUCCESSORS, RPL, A, LOW)
            _tl.store(out_ptr + t * L + lane, point)
            cls, base, b0 = _bc_tcq_select(v1, packed, t + 1, RPL)
            v1 = v2
            v2 = v3
        # the raw tail: the last TAIL symbols of the lane are the base-A digits of the final state (last step lowest)
        v = x - 32768
        for jt in _tl.static_range(TAIL):
            t = T - TAIL + jt
            if jt > 0:
                cls, base, b0 = _bc_tcq_select(_tl.load(model_ptr + t * L + lane), packed, t, RPL)
            digit = v
            for _ in _tl.static_range(TAIL - 1 - jt):
                digit = digit // A
            point, packed = _bc_tcq_point(digit % A, base, b0, packed, t, SUCCESSORS, RPL, A, LOW)
            _tl.store(out_ptr + t * L + lane, point)

    # ----- TCQ fast path (gradient_quantizer="tcq" on a GPU): the sender's and receiver's per-message kernels -----

    @_triton.jit
    def _bc_tcq_offsets(stream, lstream, n_exact, width):
        """_tcq_sections: byte offsets of the level table, the level stream, the exact values and the escapes."""
        t0 = _bc_align(64 + stream, 16)
        v0 = t0 + 128
        x0 = _bc_align(v0 + lstream, 4)
        e0 = _bc_align(x0 + 2 * n_exact * width, 4)
        return t0, v0, x0, e0

    @_triton.jit
    def _bc_tcq_project_kernel(src_ptr, basis_ptr, profile_ptr, y_ptr, scale2_ptr, power_ptr, bad_ptr, rows, width,
                               BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr, KC: _tl.constexpr):
        """Fast sender: y = g B (float32 dot of the bf16 message, any rounding serves: y stays with the sender) stored
        transposed, y^T [K, rows] (the Viterbi kernel's coalesced layout); each token's mean of y^2 / profile (its
        scale^2), and per program the float64 sum of y^2 (the message RMS) and whether a value is not finite."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        z = _tl.zeros([BLOCK_R, BLOCK_K], dtype=_tl.float32)
        for kc in _tl.static_range(0, BLOCK_K, KC):
            kk = kc + _tl.arange(0, KC)
            xm = row_ok[:, None] & (kk[None, :] < width)
            x = _bc_bf16_value(_tl.load(src_ptr + r[:, None] * width + kk[None, :], mask=xm, other=0).to(_tl.int32)
                               & 0xFFFF)
            b = _tl.load(basis_ptr + kk[:, None] * width + k[None, :], mask=(kk[:, None] < width) & (k[None, :] < width),
                         other=0.0)
            z += _tl.dot(x, b)
        _tl.store(y_ptr + k[None, :] * rows + r[:, None], z, mask=mask)
        z2 = _tl.where(mask, z * z, 0.0)
        profile = _tl.load(profile_ptr + k, mask=k < width, other=1.0)
        _tl.store(scale2_ptr + r, _tl.sum(z2 / profile[None, :], axis=1) / width, mask=row_ok)
        _tl.store(power_ptr + _tl.program_id(0), _tl.sum(_tl.sum(z2, axis=1).to(_tl.float64), axis=0))
        bad = mask & ((z != z) | (_tl.abs(z) == float("inf")))
        _tl.store(bad_ptr + _tl.program_id(0), _tl.max(_tl.max(bad.to(_tl.int32), axis=1), axis=0))

    @_triton.jit
    def _bc_tcq_levels_kernel(scale2_ptr, rms_ptr, level_ptr, lo_ptr, hi_ptr, rows, BLOCK: _tl.constexpr):
        """Fast sender: the tokens' scale levels round(2 log2(max(scale, rms 2^-40) / rms)) (the reference implementation's), their
        minimum and maximum (integer atomics)."""
        r = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        ok = r < rows
        rms = _tl.load(rms_ptr)
        scale = _tl.sqrt(_tl.load(scale2_ptr + r, mask=ok, other=1.0))
        value = 2.0 * _tl.log2(_tl.maximum(scale, rms * 9.094947017729282e-13) / rms)
        level = _bc_tcq_rint(_tl.minimum(_tl.maximum(value, -4096.0), 4096.0)).to(_tl.int32)
        _tl.store(level_ptr + r, level, mask=ok)
        _tl.atomic_min(lo_ptr, _tl.min(_tl.where(ok, level, 1 << 30), axis=0))
        _tl.atomic_max(hi_ptr, _tl.max(_tl.where(ok, level, -(1 << 30)), axis=0))

    @_triton.jit
    def _bc_tcq_index_kernel(level_ptr, lo_ptr, hi_ptr, index_ptr, hist_ptr, lowest_ptr, rows, LEVELS: _tl.constexpr,
                             BLOCK: _tl.constexpr):
        """Fast sender: the message's lowest coded level max(min, max - 63), each token's level index (uint8) and
        their histogram (integer atomics)."""
        pid = _tl.program_id(0)
        r = pid * BLOCK + _tl.arange(0, BLOCK)
        ok = r < rows
        lowest = _tl.maximum(_tl.load(lo_ptr), _tl.load(hi_ptr) - (LEVELS - 1))
        level = _tl.load(level_ptr + r, mask=ok, other=0)
        index = _tl.maximum(level, lowest) - lowest
        _tl.store(index_ptr + r, index.to(_tl.uint8), mask=ok)
        hist = _tl.histogram(_tl.where(ok, index, LEVELS), 2 * LEVELS)          # rows past the end: bin LEVELS
        bins = _tl.arange(0, 2 * LEVELS)
        _tl.atomic_add(hist_ptr + bins, hist, mask=bins < LEVELS)
        if pid == 0:
            _tl.store(lowest_ptr, lowest)

    @_triton.jit
    def _bc_tcq_sigma_kernel(lowest_ptr, step_ptr, rms_ptr, profile_ptr, thresholds_ptr, out_ptr, width, cell_bits,
                             LEVELS: _tl.constexpr, KB: _tl.constexpr, NT: _tl.constexpr):
        """Both ends: the sigma bin of every (level, direction) of a message, _tcq_sigma_bins operation for operation
        in float64 (spread^2 = rms^2 2^level profile / step^2 + cell against the bin edges): the same bins on every
        device. lowest, step and rms from device memory (the receiver's: the frame header). LEVELS levels per
        program. No FMA."""
        lv = _tl.program_id(0) * LEVELS + _tl.arange(0, LEVELS)
        j = _tl.arange(0, KB)
        jm = j < width
        level = (_tl.load(lowest_ptr) + lv).to(_tl.int64)
        two = ((level + 1023) << 52).to(_tl.float64, bitcast=True)
        rms = _tl.load(rms_ptr).to(_tl.float64)
        step = _tl.load(step_ptr).to(_tl.float64)
        power = (rms * rms) * two
        profile = _tl.load(profile_ptr + j, mask=jm, other=1.0).to(_tl.float64)
        spread2 = (power[:, None] * profile[None, :]) / (step * step) + _bc_f64(cell_bits)
        bins = _tl.zeros([LEVELS, KB], dtype=_tl.int32)
        for b in _tl.static_range(NT):
            bins += (spread2 >= _tl.load(thresholds_ptr + b)).to(_tl.int32)
        _tl.store(out_ptr + lv[:, None] * width + j[None, :], bins, mask=jm[None, :])

    @_triton.jit
    def _bc_tcq_symbols_kernel(points_ptr, index_ptr, exact_ptr, sbin_ptr, mean_ptr, mean_fixed_ptr, keys_ptr,
                               allowed_ptr, sym_ptr, cls_ptr, high_ptr, low_ptr, counts_ptr, rows, width,
                               A: _tl.constexpr, LOW: _tl.constexpr, NDELTA: _tl.constexpr, EXACT: _tl.constexpr,
                               LIMIT: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast sender, a tile of BLOCK_R tokens x all K coordinates: the coder symbols and classes of the TCQ points
        (_tcq_classes; points, symbols and classes in the transposed layout [K, rows]), the covariance limbs of the
        points (_tcq_limbs, exact rows 0; [rows, K]) and the tile's escape count. No FMA."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        at = k[None, :] * rows + r[:, None]
        p = _tl.load(points_ptr + at, mask=mask, other=0)
        b0 = p & 1
        c = p >> 1
        h = _bc_hash32(_bc_hash32(offsets.to(_tl.uint32) ^ _tl.load(keys_ptr).to(_tl.uint32))
                       ^ _tl.load(keys_ptr + 1).to(_tl.uint32)) >> 8
        u = h.to(_tl.float32) * (2.0 ** -22)
        km = k < width
        centre = ((u + _tl.load(mean_ptr + k, mask=km, other=0.0)[None, :]) - b0.to(_tl.float32)) * 0.5
        base = _tl.floor(centre + 0.5)
        delta = _tl.minimum(_tl.maximum(_tl.floor(((centre - base) + 0.5) * NDELTA), 0.0), NDELTA - 1.0)
        level = _tl.load(index_ptr + r, mask=row_ok, other=0).to(_tl.int32)
        cls = (_tl.load(sbin_ptr + level[:, None] * width + k[None, :], mask=mask, other=0) * NDELTA
               + delta.to(_tl.int32))
        s = c - base.to(_tl.int32)
        inside = (s >= LOW) & (s <= LOW + A - 3)
        allowed = _tl.load(allowed_ptr + cls * A + _tl.minimum(_tl.maximum(s - LOW, 0), A - 3), mask=mask, other=0)
        regular = inside & (allowed != 0)
        sym = _tl.where(regular, s - LOW, A - 2 + (c & 1))
        exact = (_tl.load(exact_ptr + r, mask=row_ok, other=0) != 0)[:, None]
        sym = _tl.where(exact, -LOW, sym)
        cls = _tl.where(exact, EXACT, cls)
        _tl.store(sym_ptr + at, sym.to(_tl.uint8), mask=mask)
        _tl.store(cls_ptr + at, cls, mask=mask)
        escaped = mask & ~regular & ~exact
        _tl.store(counts_ptr + _tl.program_id(0), _tl.sum(_tl.sum(escaped.to(_tl.int32), axis=1), axis=0))
        w = (_tl.minimum(_tl.maximum(p, -LIMIT), LIMIT).to(_tl.int64) * 4194304 - h.to(_tl.int64)
             - _tl.load(mean_fixed_ptr + k, mask=km, other=0)[None, :])
        w = _tl.where(exact, 0, w)
        _tl.store(high_ptr + offsets, (w >> 18).to(_tl.float64), mask=mask)
        _tl.store(low_ptr + offsets, (w & 262143).to(_tl.float64), mask=mask)

    @_triton.jit
    def _bc_tcq_sections_kernel(frame_ptr, frame16_ptr, lfreq_ptr, lscratch16_ptr, lstream_ptr, stream_ptr,
                                counts_ptr, n_counts, totals_ptr, rows_exact_ptr, source_ptr, ok_ptr, step_ptr,
                                rms_ptr, lowest_ptr, offset_ptr, info_ptr, finfo_ptr, rows, width, room, capacity, cap,
                                max_escapes, gain_bits, target_bits, coordinates_bits, LEVELS: _tl.constexpr,
                                BLOCK_K: _tl.constexpr, CB: _tl.constexpr, RB: _tl.constexpr, CHUNK: _tl.constexpr,
                                COPIERS: _tl.constexpr):
        """Fast sender, TCQ frame: the sections after the coordinate stream at offsets from the device sizes
        (_tcq_sections). Program 0: the level table, zeroed alignment padding, the escape count, validity, the info
        vector for the one host synchronization and the controller's next offset (realized frame bits, as the
        reference); programs 1..COPIERS: the level stream from its scratch; the others: the exact tokens' values."""
        pid = _tl.program_id(0)
        stream = _tl.load(stream_ptr).to(_tl.int64)
        lstream = _tl.load(lstream_ptr).to(_tl.int64)
        n_exact = _tl.load(totals_ptr).to(_tl.int64)
        t0, v0, x0, e0 = _bc_tcq_offsets(stream, lstream, n_exact, width)
        fits = (stream <= room) & (v0 + lstream + 2 * n_exact * width + 8 <= capacity) & (n_exact <= cap)
        if pid == 0:
            a = _tl.arange(0, LEVELS)
            _tl.store(frame16_ptr + t0 // 2 + a, _tl.load(lfreq_ptr + a).to(_tl.int16), mask=fits)
            pad = _tl.arange(0, 16)
            zero = _tl.zeros([16], dtype=_tl.uint8)
            _tl.store(frame_ptr + 64 + stream + pad, zero, mask=fits & (64 + stream + pad < t0))
            _tl.store(frame_ptr + v0 + lstream + pad, zero, mask=fits & (v0 + lstream + pad < x0))
            n_escapes = _tl.zeros([CB], dtype=_tl.int64)
            for start in range(0, n_counts, CB):
                i = start + _tl.arange(0, CB)
                n_escapes += _tl.load(counts_ptr + i, mask=i < n_counts, other=0).to(_tl.int64)
            n_escapes = _tl.sum(n_escapes, axis=0)
            valid = ((_tl.load(ok_ptr) != 0) & fits & (n_exact < rows) & (n_escapes <= max_escapes)
                     & (e0 + 8 * n_escapes <= capacity))
            billed = 8.0 * (stream + 2 * LEVELS + lstream + 8 * n_escapes).to(_tl.float64) / _bc_f64(coordinates_bits)
            offset = _tl.load(offset_ptr) + _bc_f64(gain_bits) * (billed - _bc_f64(target_bits))
            _tl.store(finfo_ptr, 8.0 * stream.to(_tl.float64))
            _tl.store(finfo_ptr + 1, _tl.minimum(_tl.maximum(offset, -8.0), 8.0))
            _tl.store(info_ptr, e0)
            _tl.store(info_ptr + 1, valid.to(_tl.int64))
            _tl.store(info_ptr + 2, n_escapes)
            _tl.store(info_ptr + 3, n_exact)
            _tl.store(info_ptr + 4, lstream)
            _tl.store(info_ptr + 5, stream)
            _tl.store(info_ptr + 6, _tl.load(lowest_ptr).to(_tl.int64))
            _tl.store(info_ptr + 7, _tl.load(step_ptr).to(_tl.int32, bitcast=True).to(_tl.int64))
            _tl.store(info_ptr + 8, _tl.load(rms_ptr).to(_tl.int32, bitcast=True).to(_tl.int64))
        elif pid <= COPIERS:
            words = (lstream + 1) // 2
            for start in range((pid - 1) * CHUNK, words, COPIERS * CHUNK):
                i = start + _tl.arange(0, CHUNK)
                m = fits & (i < words)
                _tl.store(frame16_ptr + v0 // 2 + i, _tl.load(lscratch16_ptr + i, mask=m, other=0), mask=m)
        else:
            kk = _tl.arange(0, BLOCK_K)
            km = kk < width
            i = (pid - 1 - COPIERS) * RB + _tl.arange(0, RB)
            im = fits & (i < n_exact) & (i < cap)
            row = _tl.load(rows_exact_ptr + i, mask=im, other=0).to(_tl.int64)
            vm = im[:, None] & km[None, :]
            v = _tl.load(source_ptr + row[:, None] * width + kk[None, :], mask=vm, other=0)
            _tl.store(frame16_ptr + x0 // 2 + i[:, None].to(_tl.int64) * width + kk[None, :], v, mask=vm)

    @_triton.jit
    def _bc_tcq_escapes_kernel(points_ptr, sym_ptr, exact_ptr, counts_ptr, prefix_ptr, info_ptr, frame32_ptr, rows,
                               width, max_escapes, A: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast sender: the escape list at e0 (positions r K + j, then the codes c), tile after tile (the symbols
        kernel's tiles, each at the exclusive prefix of the tile counts), token-major within a tile (deterministic;
        valid frames only)."""
        if _tl.load(counts_ptr + _tl.program_id(0)) > 0:
            r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
            at = k[None, :] * rows + r[:, None]
            sym = _tl.load(sym_ptr + at, mask=mask, other=0).to(_tl.int32)
            exact = (_tl.load(exact_ptr + r, mask=row_ok, other=0) != 0)[:, None]
            escaped = (mask & (sym >= A - 2) & ~exact).to(_tl.int32)
            per_row = _tl.sum(escaped, axis=1)
            rank = (_tl.load(prefix_ptr + _tl.program_id(0)) + (_tl.cumsum(per_row, axis=0) - per_row)[:, None]
                    + _tl.cumsum(escaped, axis=1) - escaped)
            e0 = _tl.load(info_ptr)
            n = _tl.load(info_ptr + 2)
            keep = (escaped != 0) & (_tl.load(info_ptr + 1) != 0) & (rank < max_escapes)
            c = _tl.load(points_ptr + at, mask=mask, other=0) >> 1
            _tl.store(frame32_ptr + e0 // 4 + rank, offsets.to(_tl.int32), mask=keep)
            _tl.store(frame32_ptr + e0 // 4 + n + rank, c, mask=keep)

    @_triton.jit
    def _bc_tcq_patch_kernel(payload32_ptr, points_ptr, rows, width, BLOCK: _tl.constexpr):
        """Fast receiver: the escaped points from the frame's escape list (offsets and count from the header):
        p = 2 c + its parity (the decoder's)."""
        n = _tl.load(payload32_ptr + 10).to(_tl.int64)
        t0, v0, x0, e0 = _bc_tcq_offsets(_tl.load(payload32_ptr + 11).to(_tl.int64),
                                         _tl.load(payload32_ptr + 14).to(_tl.int64),
                                         _tl.load(payload32_ptr + 6).to(_tl.int64), width)
        i = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        m = i < n
        pos = _tl.load(payload32_ptr + e0 // 4 + i, mask=m, other=0)
        c = _tl.load(payload32_ptr + e0 // 4 + n + i, mask=m, other=0)
        at = (pos % width) * rows + pos // width
        old = _tl.load(points_ptr + at, mask=m, other=0)
        _tl.store(points_ptr + at, 2 * c + (old & 1), mask=m)

    @_triton.jit
    def _bc_tcq_rebuild_kernel(points_ptr, exact_ptr, mean_ptr, mean_fixed_ptr, keys_ptr, step_ptr, rebuilt_ptr,
                               high_ptr, low_ptr, rows, width, LIMBS: _tl.constexpr, LIMIT: _tl.constexpr,
                               BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Both ends (fast path), a tile of tokens: from the points [K, rows], the reference implementation's rebuilt values (p - u - m)
        step (float32, _tcq_rebuilt) and (LIMBS) the covariance limbs (_tcq_limbs, exact rows 0), both [rows, K].
        No FMA."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        p = _tl.load(points_ptr + k[None, :] * rows + r[:, None], mask=mask, other=0)
        h = _bc_hash32(_bc_hash32(offsets.to(_tl.uint32) ^ _tl.load(keys_ptr).to(_tl.uint32))
                       ^ _tl.load(keys_ptr + 1).to(_tl.uint32)) >> 8
        km = k < width
        value = (((p.to(_tl.float32) - h.to(_tl.float32) * (2.0 ** -22))
                  - _tl.load(mean_ptr + k, mask=km, other=0.0)[None, :]) * _tl.load(step_ptr))
        _tl.store(rebuilt_ptr + offsets, value, mask=mask)
        if LIMBS:
            exact = (_tl.load(exact_ptr + r, mask=row_ok, other=0) != 0)[:, None]
            w = (_tl.minimum(_tl.maximum(p, -LIMIT), LIMIT).to(_tl.int64) * 4194304 - h.to(_tl.int64)
                 - _tl.load(mean_fixed_ptr + k, mask=km, other=0)[None, :])
            w = _tl.where(exact, 0, w)
            _tl.store(high_ptr + offsets, (w >> 18).to(_tl.float64), mask=mask)
            _tl.store(low_ptr + offsets, (w & 262143).to(_tl.float64), mask=mask)

    # ----- forward TCQ (forward_quantizer="tcq"): projection, symbols, the receiver's trellis walk -----

    @_triton.jit
    def _bc_fwd_tcq_project_kernel(src_ptr, pred_ptr, basis_ptr, step_ptr, exact_ptr, y_ptr, flags_ptr, rows, width,
                                   HAS_PRED: _tl.constexpr, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr,
                                   KC: _tl.constexpr):
        """Fast sender, forward TCQ: z = x @ B as in _bc_quantize_dot_kernel (x: the bf16 message, or with HAS_PRED
        its bf16 residual message - prediction; a float32 dot with IEEE products also on CUDA), written transposed
        (y^T [K, rows], the Viterbi kernel's layout), 0 on exact rows; flags[0]: a non-finite or huge z / step on
        another row (the scalar quantizer's test). Any rounding serves (the symbols travel)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        z = _tl.zeros([BLOCK_R, BLOCK_K], dtype=_tl.float32)
        for kc in _tl.static_range(0, BLOCK_K, KC):
            kk = kc + _tl.arange(0, KC)
            xm = row_ok[:, None] & (kk[None, :] < width)
            xo = r[:, None].to(_tl.int64) * width + kk[None, :]
            x = _bc_bf16_value(_tl.load(src_ptr + xo, mask=xm, other=0).to(_tl.int32) & 0xFFFF)
            if HAS_PRED:
                x = _bc_bf16_value(_bc_bf16_bits(x - _bc_bf16_value(_tl.load(pred_ptr + xo, mask=xm, other=0)
                                                                    .to(_tl.int32) & 0xFFFF)))
            b = _tl.load(basis_ptr + kk[:, None] * width + k[None, :], mask=(kk[:, None] < width) & (k[None, :] < width),
                         other=0.0)
            z += _tl.dot(x, b, input_precision="ieee")
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        keep = mask & (exact[:, None] == 0)
        v = z / _tl.load(step_ptr)
        bad = keep & ((v != v) | (_tl.abs(v) > 1.0e30))
        z = _tl.where(keep & (bad == 0), z, 0.0)
        _tl.store(y_ptr + k[None, :].to(_tl.int64) * rows + r[:, None], z, mask=mask)
        _tl.atomic_max(flags_ptr, _tl.max(_tl.max(bad.to(_tl.int32), axis=1), axis=0))

    @_triton.jit
    def _bc_fwd_tcq_symbols_kernel(points_ptr, exact_ptr, c_ptr, codes_ptr, low_ptr, high_ptr, total_ptr, flags_ptr,
                                   rows, width, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast sender, forward TCQ, a tile of tokens: from the Viterbi points p ([K, rows]) the coder's codes
        c = floor(p / 2) = (p - parity) / 2 (int32 [rows, K]; the receiver knows each point's parity from the trellis
        state) and the points as float64 [rows, K] for the synthesis and the Gram, both 0 on exact rows; per column
        min / max / sum of c (the scalar quantizer's accumulators: the same windows downstream); flags[1]: |p| >= 2^18
        (the exact Gram's bound)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        p = _tl.load(points_ptr + k[None, :].to(_tl.int64) * rows + r[:, None], mask=mask, other=0)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        p = _tl.where(exact[:, None], 0, p)
        c = p >> 1                                         # arithmetic shift: floor(p / 2)
        _tl.store(c_ptr + offsets, c, mask=mask)
        _tl.store(codes_ptr + offsets, p.to(_tl.float64), mask=mask)
        _tl.atomic_max(flags_ptr + 1, _tl.max(_tl.max((_tl.abs(p) >= (1 << 18)).to(_tl.int32), axis=1), axis=0))
        column = k < width
        _tl.atomic_min(low_ptr + k, _tl.min(_tl.where(mask, c, 1 << 30), axis=0), mask=column)
        _tl.atomic_max(high_ptr + k, _tl.max(_tl.where(mask, c, -(1 << 30)), axis=0), mask=column)
        _tl.atomic_add(total_ptr + k, _tl.sum(_tl.where(mask, c, 0).to(_tl.int64), axis=0), mask=column)

    @_triton.jit
    def _bc_fwd_tcq_codes_t_kernel(q_ptr, lo_ptr, exact_ptr, ct_ptr, rows, width, BLOCK_R: _tl.constexpr,
                                   BLOCK_K: _tl.constexpr):
        """Fast receiver, forward TCQ: the decoded codes c = q + lo (0 on exact rows) as int32, transposed (c^T
        [K, rows]: the trellis walk reads each coordinate of 256 tokens in one coalesced load)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        q = _tl.load(q_ptr + offsets, mask=mask, other=0).to(_tl.int32)
        lo = _tl.load(lo_ptr + k, mask=k < width, other=0)
        exact = _tl.load(exact_ptr + r, mask=row_ok, other=1) != 0
        c = _tl.where(exact[:, None], 0, q + lo[None, :])
        _tl.store(ct_ptr + k[None, :].to(_tl.int64) * rows + r[:, None], c, mask=mask)

    @_triton.jit
    def _bc_fwd_tcq_escapes_t_kernel(frame32_ptr, ct_ptr, rows, width, WIDE_POS: _tl.constexpr, BLOCK: _tl.constexpr):
        """Fast receiver, forward TCQ (one program): the escaped codes from the frame's list (index r K + j, value)
        into c^T."""
        t0, f0, o0, x0, e0, n_extra, n_exact = _bc_frame_offsets(frame32_ptr, width, WIDE_POS)
        n = _tl.load(frame32_ptr + 10)
        for start in range(0, n, BLOCK):
            j = start + _tl.arange(0, BLOCK)
            jm = j < n
            index = _tl.load(frame32_ptr + e0 // 4 + j, mask=jm, other=0).to(_tl.int64)
            value = _tl.load(frame32_ptr + e0 // 4 + n + j, mask=jm, other=0)
            _tl.store(ct_ptr + (index % width) * rows + index // width, value, mask=jm)

    @_triton.jit
    def _bc_fwd_tcq_walk_kernel(ct_ptr, exact_ptr, rows, width, SUCCESSORS: _tl.constexpr, BLOCK: _tl.constexpr):
        """Fast receiver, forward TCQ, one token per lane on the transposed codes (in place, c^T -> p^T, int32): along
        the trellis from state 0, p = 2 c + the state's parity (its low bit), then the state's successor on the
        branch of p's subset p mod 4, whose input bit ((p mod 4) - parity) / 2 is c's low bit. Exact rows: 0.
        Integer only."""
        r = _tl.program_id(0) * BLOCK + _tl.arange(0, BLOCK)
        ok = r < rows
        live = ok & (_tl.load(exact_ptr + r, mask=ok, other=1) == 0)
        successors = _tl.full([BLOCK], SUCCESSORS, _tl.int64)
        state = _tl.zeros([BLOCK], dtype=_tl.int32)
        for t in range(0, width):
            at = t * rows + r
            c = _tl.load(ct_ptr + at, mask=live, other=0)
            parity = state & 1
            _tl.store(ct_ptr + at, 2 * c + parity, mask=live)
            state = ((successors >> (3 * (2 * state + (c & 1))).to(_tl.int64)) & 7).to(_tl.int32)

    @_triton.jit
    def _bc_fwd_tcq_points_kernel(pt_ptr, codes_ptr, rows, width, BLOCK_R: _tl.constexpr, BLOCK_K: _tl.constexpr):
        """Fast receiver, forward TCQ: the points p^T [K, rows] (int32) as float64 [rows, K] for the synthesis and the
        Gram (exact rows are 0 already)."""
        r, k, row_ok, mask, offsets = _bc_tile(rows, width, BLOCK_R, BLOCK_K)
        p = _tl.load(pt_ptr + k[None, :].to(_tl.int64) * rows + r[:, None], mask=mask, other=0)
        _tl.store(codes_ptr + offsets, p.to(_tl.float64), mask=mask)

except Exception:                      # no Triton (CPU-only environment)
    _triton = None


def dither_values(k: Tensor) -> Tensor:
    """float32 dither (k - 2^23) * 2^-24, exact."""
    return (k - (1 << 23)).to(torch.float32) * (2.0 ** -24)


def _gram_f64(a: Tensor, b: Tensor) -> Tensor:
    """a^T b of integer-valued float64 matrices [N, K] whose partial sums are all integers below 2^53, hence exact in
    any order. A K x K result is a single GEMM tile, so the rows are cut into chunks multiplied as one batch (split-K
    by hand) and the exact partial products summed."""
    rows, width = a.shape
    chunks = min(64, rows // 1024)
    if chunks < 2:
        return a.t() @ b
    pad = (-rows) % chunks
    if pad:
        a = torch.cat([a, a.new_zeros(pad, width)])
        b = torch.cat([b, b.new_zeros(pad, b.size(1))])
    return torch.bmm(a.view(chunks, -1, width).transpose(1, 2), b.view(chunks, -1, b.size(1))).sum(0)


def _exact_gram(w: Tensor) -> Tensor:
    """w^T w of an int64 matrix [N, K] as float64 [K, K], deterministic on any device.

    w is split into limbs of b bits (low limbs unsigned, top limb signed) with N * 2^(2b) < 2^53, so every limb-pair
    GEMM sums integers below 2^53 and is exact whatever order the BLAS adds in; the limb products are combined in a
    fixed order with elementwise float64 operations. One GEMM when max|w|^2 * N < 2^53.
    """
    rows = w.size(0)
    if rows == 0:
        return torch.zeros(w.size(1), w.size(1), dtype=torch.float64, device=w.device)
    largest = int(w.abs().max())
    if largest == 0:
        return torch.zeros(w.size(1), w.size(1), dtype=torch.float64, device=w.device)
    if float(largest) * float(largest) * rows < _EXACT:
        d = w.to(torch.float64)
        return _gram_f64(d, d)
    bits = (53 - rows.bit_length()) // 2
    count = (largest.bit_length() + 1 + bits - 1) // bits      # limbs; the top one keeps the sign
    limbs, rest = [], w
    for _ in range(count - 1):
        limbs.append((rest & ((1 << bits) - 1)).to(torch.float64))
        rest = rest >> bits
    limbs.append(rest.to(torch.float64))
    products = {}
    for i in range(count):
        for j in range(i, count):
            products[i, j] = _gram_f64(limbs[i], limbs[j])
    total = None
    for i in range(count):
        for j in range(count):
            part = (products[i, j] if i <= j else products[j, i].t()) * (2.0 ** (bits * (i + j)))
            total = part if total is None else total + part
    return total


def _det_matmul(a: Tensor, b: Tensor) -> Tensor:
    """a [n, k] @ b [k, m] in float64 with a fixed pairwise summation order, elementwise operations only, so the
    result is bitwise the same on every device (CPU or GPU)."""
    a = a.to(torch.float64)
    b = b.to(device=a.device, dtype=torch.float64)
    n, k = a.shape
    m = b.size(1)
    power = 1
    while power < k:
        power *= 2
    if _triton is not None and a.device.type == "cuda" and power <= 256:
        a, b = a.contiguous(), b.contiguous()
        out = torch.empty(n, m, dtype=torch.float64, device=a.device)
        block = 4 if power > 128 else 8
        _bc_det_matmul_kernel[(_triton.cdiv(n, block), _triton.cdiv(m, block))](
            a, b, out, n, k, m, KP=power, LEVELS=power.bit_length() - 1, BI=block, BJ=block, enable_fp_fusion=False)
        return out
    chunk = max(1, (1 << 23) // (power * m))      # rows per pass: at most 64 MB of products
    out = torch.empty(n, m, dtype=torch.float64, device=a.device)
    for start in range(0, n, chunk):
        product = a[start:start + chunk, :, None] * b[None, :, :]
        if power != k:
            product = torch.cat([product, product.new_zeros(product.size(0), power - k, m)], 1)
        while product.size(1) > 1:
            product = product[:, 0::2] + product[:, 1::2]
        out[start:start + chunk] = product[:, 0]
    return out


def _exact_row_codes(values: Tensor, basis: Tensor, step32: float, dither: Tensor = None) -> Tensor:
    """Codes of the exact tokens, which both ends recompute from the exact (bf16) values for the shared covariances:
    the fixed-order float64 product with the basis, times the float64 reciprocal of the step (computed on the host),
    plus the float64 dither, rounded. Elementwise float64 only (a float32 `tensor / step` rounds differently on the CPU
    and on a ROCm GPU), so every device gets the same integers."""
    x = _det_matmul(values, basis) * (1.0 / step32)
    if dither is not None:
        x = x + dither.to(torch.float64)
    return torch.round(x).to(torch.int64)


def _exact_row_points(values: Tensor, basis: Tensor, step32: float) -> Tensor:
    """Forward TCQ, exact_in_covariance: the trellis points of the exact tokens, which both ends recompute from their
    bf16 values (as _exact_row_codes: the fixed-order float64 product with the basis times the float64 reciprocal of
    the step, then float32, then the Viterbi, whose float32 operations round alike on every device)."""
    return _tcq_quantize((_det_matmul(values, basis) * (1.0 / step32)).to(torch.float32)).to(torch.int64)


def _eigh_cpu(matrix: Tensor) -> tuple[Tensor, Tensor]:
    """Eigendecomposition in float64 on the CPU with one thread (LAPACK is deterministic for identical input bits,
    the same library and the same thread count; all ranks run on one machine)."""
    m = matrix.detach().to("cpu", torch.float64).contiguous()
    threads = torch.get_num_threads()
    if threads != 1:
        torch.set_num_threads(1)
    try:
        values, vectors = torch.linalg.eigh(m)
    finally:
        if threads != 1:
            torch.set_num_threads(threads)
    return values, vectors.contiguous()


########################################
#   reference entropy measures         #
########################################

def twin_code_entropy_bits(codes: Tensor) -> float:
    """The reference implementation's code_entropy_bits: sum over columns of the empirical entropy of the integer codes, in bits."""
    rows, width = codes.shape
    offset = codes - codes.amin(dim=0, keepdim=True)
    bins = int(offset.max()) + 1
    index = offset + torch.arange(width, device=codes.device) * bins
    counts = torch.bincount(index.reshape(-1), minlength=width * bins).double()
    counts = counts[counts > 0]
    return float(-(counts * torch.log2(counts / rows)).sum())


_DIVISION_MODES: dict = {}


def _division_mode(device) -> str:
    """How torch computes `float32 tensor / python float` on this device, found once by a bitwise probe: "divide"
    (true division by the float32 divisor: the CPU), "reciprocal64" (multiply by the float32 rounding of the reciprocal
    taken in double: this ROCm build) or "reciprocal32" (multiply by the float32 reciprocal of the float32 divisor);
    None if none matches (the entropy is then evaluated the reference implementation's way)."""
    key = str(torch.device(device))
    if key not in _DIVISION_MODES:
        generator = torch.Generator().manual_seed(12345)
        z = (torch.randn(1 << 16, generator=generator) * torch.logspace(-3, 3, 1 << 16)).to(device)
        modes = {}
        for mode in ("divide", "reciprocal64", "reciprocal32"):
            modes[mode] = True
            for step in torch.logspace(-4, 4, 97, dtype=torch.float64).tolist() + [0.1, 1 / 3, 2.5e-3, 7.77]:
                if not torch.equal(z / step, _apply_division(z, [step], mode, (1,))):
                    modes[mode] = False
                    break
        _DIVISION_MODES[key] = next((m for m, ok in modes.items() if ok), None)
    return _DIVISION_MODES[key]


def _division_factors(steps, mode: str, device) -> Tensor:
    if mode == "divide":
        factors = torch.tensor(steps, dtype=torch.float32)
    elif mode == "reciprocal64":
        factors = torch.tensor([1.0 / s for s in steps], dtype=torch.float32)
    else:
        factors = torch.ones(len(steps)) / torch.tensor(steps, dtype=torch.float32)
    return factors.to(device)


def _apply_division(values: Tensor, steps, mode: str, shape) -> Tensor:
    factors = _division_factors(steps, mode, values.device).view(shape)
    return values / factors if mode == "divide" else values * factors


class _SortedEntropy:
    """The reference code-entropy measure of torch.round(z / step).long() for many steps at once, from z's columns sorted once.

    torch.round(z / step) is monotone in z, so the number of codes <= c in a column is the position of the first sorted
    value whose code exceeds c. It lies between the searchsorted positions of the threshold (c + 1/2) step -+ 2^-20
    relative, and inside that margin a binary search classifies values exactly as torch.round(value / step) does on
    this device (the float32 arithmetic of `tensor / python float` is probed once per device: _division_mode). The
    per-column counts are therefore the reference implementation's exactly; the entropy is the reference implementation's expression summed over the same
    terms in another order (equal to ~1e-15). A GPU uses one Triton kernel per batch of steps.
    """

    def __init__(self, z: Tensor, verify: bool = False):
        self.z = z
        self.rows, self.width = z.shape
        self.sorted = z.t().contiguous().sort(dim=1).values                  # [K, N]
        self.ends = torch.stack([self.sorted[:, 0], self.sorted[:, -1]])     # [2, K]
        self.cache = {}
        self.verify = verify
        self.fallbacks = 0
        self.passes = 0
        self.mode = _division_mode(z.device)
        self.torch_path = False             # tests: force the torch implementation on a GPU

    def _round(self, values: Tensor, factors: Tensor) -> Tensor:
        return torch.round(values / factors if self.mode == "divide" else values * factors)

    def __call__(self, step: float) -> float:
        return self.many([step])[0]

    def many(self, steps) -> list:
        todo = list(dict.fromkeys(s for s in steps if s not in self.cache))
        while todo:
            batch, todo = todo[:127], todo[127:]
            values = self._evaluate(batch)
            if self.verify:
                for s, v in zip(batch, values):
                    direct = twin_code_entropy_bits(torch.round(self.z / s).long())
                    assert abs(v - direct) <= 1e-12 * max(abs(direct), 1.0), (v, direct, s)
            self.cache.update(zip(batch, values))
        return [self.cache[s] for s in steps]

    def _evaluate(self, steps) -> list:
        self.passes += 1
        zs, width, rows = self.sorted, self.width, self.rows
        count = len(steps)
        if self.mode is None:
            self.fallbacks += 1
            return [twin_code_entropy_bits(torch.round(self.z / s).long()) for s in steps]
        factors = _division_factors(steps, self.mode, zs.device)          # [C]
        ends = self._round(self.ends[None], factors.view(count, 1, 1))     # [C, 2, K]
        low_code = ends[:, 0]
        bounds = torch.stack([(ends[:, 1] - low_code).max(), ends.abs().max()]).cpu()
        bins = int(bounds[0]) + 1
        if bins > (1 << 16) or float(bounds[1]) >= 2.0 ** 23:
            self.fallbacks += 1
            return [twin_code_entropy_bits(torch.round(self.z / s).long()) for s in steps]
        if bins == 1:
            return [0.0] * count
        if count > 1 and count * width * bins > (1 << 22):                 # bound the memory: split the batch
            half = count // 2
            return self._evaluate(steps[:half]) + self._evaluate(steps[half:])
        if self.mode != "divide" and zs.device.type == "cuda" and _triton is not None and not self.torch_path:
            below = torch.empty(count * width * bins, dtype=torch.int32, device=zs.device)
            _bc_column_counts_kernel[(count * width,)](
                zs, factors, low_code.to(torch.int32).contiguous(), below, rows, width, bins,
                BLOCK=64, STEPS=rows.bit_length() + 1)
            below = below.view(count, width, bins).to(torch.int64)          # positions F(low + b)
            counts = torch.diff(below, dim=2, prepend=torch.zeros_like(below[..., :1])).double()
            terms = torch.where(counts > 0, counts * torch.log2(counts / rows), torch.zeros_like(counts))
            return (-terms.sum(dim=(1, 2))).tolist()
        codes = low_code[:, :, None] + torch.arange(bins - 1, device=zs.device, dtype=zs.dtype)   # [C, K, B-1]
        threshold = (codes.double() + 0.5) * torch.tensor(steps, dtype=torch.float64, device=zs.device).view(-1, 1, 1)
        margin = threshold.abs() * 2.0 ** -20
        lower = (threshold - margin).to(zs.dtype).permute(1, 0, 2).reshape(width, -1)
        upper = (threshold + margin).to(zs.dtype).permute(1, 0, 2).reshape(width, -1)
        # every value before `low` has a code <= c and every value from `high` on a code > c
        low = torch.searchsorted(zs, lower)                                   # [K, C * (B-1)]
        high = torch.searchsorted(zs, upper, right=True)
        spread = int((high - low).max())
        if spread:
            target = codes.permute(1, 0, 2).reshape(width, -1)
            per_threshold = factors.repeat_interleave(bins - 1)[None, :]
            for _ in range(spread.bit_length()):
                middle = (low + high) >> 1
                value = zs.gather(1, middle.clamp(max=rows - 1))
                above = self._round(value, per_threshold) > target
                active = low < high
                high = torch.where(active & above, middle, high)
                low = torch.where(active & ~above, middle + 1, low)
        below = low.view(width, count, bins - 1).permute(1, 0, 2)            # [C, K, B-1]
        edges = torch.cat([torch.zeros_like(below[..., :1]), below, torch.full_like(below[..., :1], rows)], 2)
        counts = (edges[..., 1:] - edges[..., :-1]).double()                 # [C, K, B]
        terms = torch.where(counts > 0, counts * torch.log2(counts / rows), torch.zeros_like(counts))
        return (-terms.sum(dim=(1, 2))).tolist()


def twin_step_search(entropy, target: float, warm, rms: float, depth: int = 4) -> float:
    """The reference implementation's ecsq_klt bisection, step for step (the same comparisons on the same step values, hence the same
    result), with the entropies of every step the next `depth` bisection levels may visit computed in one call:

        low = high = warm (or rms); while H(low) < target and low > rms 1e-6: low /= 2
        while H(high) > target and high < rms 1e6: high *= 2
        14 times: middle = (low high)^(1/2); low = middle if H(middle) > target else high = middle; return high
    """
    many = getattr(entropy, "many", None) or (lambda steps: [entropy(s) for s in steps])
    start = warm if warm is not None else rms
    low_chain, high_chain = [start], [start]
    low = high = None
    length = 2                                   # chain values per call: 2, 4, 8 (a warm start rarely needs more)
    while low is None or high is None:
        while len(low_chain) < length and low is None:
            low_chain.append(low_chain[-1] / 2)
        while len(high_chain) < length and high is None:
            high_chain.append(high_chain[-1] * 2)
        length = min(2 * length, 8)
        candidates = (low_chain if low is None else []) + (high_chain if high is None else [])
        values = dict(zip(candidates, many(candidates)))
        if low is None:
            for value in low_chain:
                if not (values[value] < target and value > rms * 1e-6):
                    low = value
                    break
            else:
                low_chain = [low_chain[-1] / 2]
        if high is None:
            for value in high_chain:
                if not (values[value] > target and value < rms * 1e6):
                    high = value
                    break
            else:
                high_chain = [high_chain[-1] * 2]
    remaining = 14
    while remaining:
        levels = min(depth, remaining)
        middles = {}
        frontier = [((), low, high)]
        for _ in range(levels):
            following = []
            for path, a, b in frontier:
                middle = (a * b) ** 0.5
                middles[path] = middle
                following += [(path + (True,), middle, b), (path + (False,), a, middle)]
            frontier = following
        values = dict(zip(middles, many(list(middles.values()))))
        path = ()
        for _ in range(levels):
            middle = middles[path]
            if values[path] > target:
                low = middle
                path += (True,)
            else:
                high = middle
                path += (False,)
        remaining -= levels
    return high


def twin_tcq_step_search(z: Tensor, bits: float, warm, rms: float) -> tuple:
    """The reference forward TCQ step search, step for step: secant iterations on log2(step) from
    the previous training message's step (else log2(rms) + 1 - bits) until the rate, the reference implementation's code_entropy_bits of
    the codes c = floor(p / 2) of the Viterbi points p of z / step per coordinate, is within 0.01 bit of the target
    (at most 6 trellis passes; slope clamped to [0.3, 1.5], 1 for the first move). Returns (step as a Python float,
    the points (float32, every row), the message's bits at that step)."""
    numel = z.numel()

    def code(step: float):
        points = _tcq_quantize(z / step)
        return points, twin_code_entropy_bits(_tcq_symbols(points)) / numel

    log_step = math.log2(warm) if warm is not None else math.log2(rms) + 1.0 - bits
    points, rate = code(2.0 ** log_step)
    previous = None
    for _ in range(5):
        if abs(rate - bits) <= 0.01:
            break
        slope = 1.0
        if previous is not None and abs(log_step - previous[0]) > 1e-9:
            slope = min(1.5, max(0.3, -(rate - previous[1]) / (log_step - previous[0])))
        previous = (log_step, rate)
        log_step += (rate - bits) / slope
        points, rate = code(2.0 ** log_step)
    return 2.0 ** log_step, points, rate * numel


def twin_gradient_bits(symbols: Tensor) -> float:
    """The reference implementation's GradientECSQ histogram rate: bits per token of the symbols clamped to [-2048, 2047]."""
    width = symbols.size(-1)
    half = 4096 // 2
    codes = symbols.clamp(-half, half - 1).long() + half
    offsets = 4096 * torch.arange(width, device=symbols.device)
    histogram = torch.bincount((codes + offsets).reshape(-1), minlength=4096 * width)
    probability = histogram.view(width, 4096).float()
    probability = probability / probability.sum(dim=1, keepdim=True)
    return float(-(probability * torch.log2(probability.clamp_min(1e-30))).sum())


def _float32(value: float) -> float:
    """The float32 value nearest to a Python float (what torch kernels use for a float32 tensor op)."""
    return float(torch.tensor(value, dtype=torch.float32))



########################################
#        tables, Grams, deferred eigh   #
########################################

def _quantize_counts_fast(counts: Tensor, precision: int) -> Tensor:
    """int32 frequencies [C, A] summing to 2^P per row, every entry >= 1 and zero-count entries exactly 1, from integer
    histograms, with integer ops and no host synchronization: a nonzero entry gets 1 + floor(c (2^P - A) / total),
    the slots left over go to the largest remainders (ties to the lower index). Sender only (the receiver reads them)."""
    total_slots = 1 << precision
    rows, size = counts.shape
    c = counts.to(torch.int64)
    total = c.sum(1, keepdim=True).clamp_min(1)
    share = c * (total_slots - size)
    freq = torch.where(c > 0, share // total + 1, torch.ones_like(c))
    left = total_slots - freq.sum(1, keepdim=True)                  # in [0, number of nonzero entries)
    remainder = torch.where(c > 0, share % total, torch.full_like(c, -1))
    position = torch.arange(size, device=c.device, dtype=torch.int64)
    order = torch.argsort(remainder * 512 + (511 - position), dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, position.expand(rows, size).contiguous())
    return (freq + ((rank < left) & (c > 0)).to(torch.int64)).to(torch.int32)


def _quantize_counts(counts: Tensor, precision: int) -> Tensor:
    """The coder frequencies of integer histograms [C, A] (_quantize_counts_fast; the name of earlier versions)."""
    return _quantize_counts_fast(counts, precision)


def _gram_parts(a: Tensor, b: Tensor) -> Tensor:
    """The partial products of _gram_f64 (one per chunk of rows, each exact; their sum is a^T b), [chunks, K, K]."""
    rows, width = a.shape
    chunks = min(64, rows // 1024)
    if chunks < 2:
        return (a.t() @ b)[None]
    pad = (-rows) % chunks
    if pad:
        a = torch.cat([a, a.new_zeros(pad, width)])
        b = torch.cat([b, b.new_zeros(pad, b.size(1))])
    return torch.bmm(a.view(chunks, -1, width).transpose(1, 2), b.view(chunks, -1, b.size(1)))


def _f64_bits(value: float) -> int:
    return struct.unpack("<q", struct.pack("<d", float(value)))[0]


def _f32_from_bits(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<i", int(bits)))[0]


def _gram_limbs(w: Tensor) -> Tensor:
    """w^T w of an int64 matrix [N, K] with |w| < 2^35 and N <= 2^16 as float64 [K, K], exact (two 18-bit limbs: every
    limb-pair GEMM sums integers below 2^52), with no host synchronization; combined in a fixed order."""
    low = (w & ((1 << 18) - 1)).to(torch.float64)
    high = (w >> 18).to(torch.float64)
    hh, hl, ll = _gram_f64(high, high), _gram_f64(high, low), _gram_f64(low, low)
    return hh * 2.0 ** 36 + (hl + hl.t()) * 2.0 ** 18 + ll


_EIGH_PENDING: list = []         # decompositions whose input copy is queued, oldest first


class _EighJob:
    """eigh of a float64 matrix on the CPU (_eigh_cpu: float64, one thread, deterministic), without a host
    synchronization when the matrix is on a GPU: the matrix is copied to pinned memory behind a CUDA event and
    decomposed later on this thread, during a sender's host synchronization that would otherwise only wait for the
    GPU (_eigh_in_wait), or at result() at the latest. (A worker thread would contend for the GIL with the launches,
    and MKL in a new thread runs multithreaded unless told otherwise.) result() is the same either way."""

    def __init__(self, matrix: Tensor, host: Tensor = None, owner=None):
        self.value = None
        self.owner = weakref.ref(owner) if owner is not None else (lambda: True)
        if matrix.device.type == "cuda":
            # host: the owner's pinned buffer (one job per owner pending), else a new one
            self.host = host if host is not None else torch.empty(matrix.shape, dtype=torch.float64, pin_memory=True)
            self.host.copy_(matrix, non_blocking=True)
            self.event = torch.cuda.Event()
            self.event.record()
            _EIGH_PENDING.append(self)
        else:
            self.value = _eigh_cpu(matrix)

    def result(self):
        if self.value is None:
            self.event.synchronize()
            self.value = _eigh_cpu(self.host)
            _EIGH_PENDING.remove(self)
        return self.value


def _eigh_in_wait() -> None:
    """Run the oldest pending decomposition whose input has arrived (called just before a sender's synchronization);
    the jobs of discarded links (e.g. a warm-up's scratch links) are dropped."""
    while _EIGH_PENDING and _EIGH_PENDING[0].owner() is None:
        _EIGH_PENDING.pop(0)
    if _EIGH_PENDING and _EIGH_PENDING[0].event.query():
        _EIGH_PENDING[0].result()


def _pinned_like(owner) -> Tensor:
    """The owner's pinned float64 [K, K] staging buffer for deferred eigendecompositions (None off a GPU)."""
    if torch.device(owner.device).type != "cuda":
        return None
    if getattr(owner, "pinned", None) is None:
        width = owner.basis32.size(0)
        owner.pinned = torch.empty(width, width, dtype=torch.float64, pin_memory=True)
    return owner.pinned


def _to_device(cpu_tensor: Tensor, device) -> Tensor:
    """Host-to-device copy that does not wait for the GPU (pinned staging)."""
    if torch.device(device).type != "cuda":
        return cpu_tensor.to(device)
    return cpu_tensor.contiguous().pin_memory().to(device, non_blocking=True)


########################################
#        TCQ gradient quantizer        #
########################################
# the gradient leg's trellis-coded quantizer with the per-token scale model:
# 8-state trellis-coded quantization of every token's K eigen-coordinates with subtractive dither uniform on [0, 4)
# steps (the codebook is periodic with period 4: the error does not depend on the gradient; its constant mean per
# position, calibrated once, is subtracted), and a per-token entropy model: a discrete Gaussian on the coset of the
# point's parity (known from the trellis state), centred at the dither, with std from the token's scale level (half
# octaves around the message RMS, sent) and the direction's eigenvalue profile. The point p of a coordinate is coded
# as c = (p - parity) / 2 relative to base = round of its model centre: s = c - base, one rANS symbol per coordinate
# with a class per (sigma bin, delta bin) of the model (static tables); the decoder follows the trellis along the
# token to know each point's parity, hence its class.

_HW_WARP = 64 if torch.version.hip is not None else 32   # threads per warp (AMD wavefront: 64)
_TCQ_H = (0o13, 0o04)          # Ungerboeck's 8-state amplitude-modulation trellis (parity-check polynomials, octal)
_TCQ_ALPHABET = 64             # symbols 0..61: s = c - base in [-30, 31]; 62, 63: escape of an even / odd c
_TCQ_LOW = -30
_TCQ_PRECISION = 12            # 'packed' decoder entries (symbol, frequency, slot offset in one int32: one lookup)
_TCQ_RANGE = (8.0, 2.0)        # a class codes only |s - delta| <= 8 sigma_upper + 2 (the rest escapes): no slots wasted
_TCQ_SIGMA_EDGES = tuple(0.25 * 2.0 ** (i / 4) for i in range(25))   # sigma (code units) bin edges, 0.25 .. 16
_TCQ_SIGMA_BINS = len(_TCQ_SIGMA_EDGES)    # bin b: sigma >= edge b (bin 0: below edge 1; bin 24: from 16 on)
_TCQ_DELTA_BINS = 8                        # bins of delta = centre - base in [-1/2, 1/2)
_TCQ_EXACT_CLASS = _TCQ_SIGMA_BINS * _TCQ_DELTA_BINS
_TCQ_CLASSES = _TCQ_EXACT_CLASS + 1        # + the exact tokens' class (their fixed symbol s = 0, nearly free)
_TCQ_LEVEL_ALPHABET = 64                   # per-token scale levels, coded relative to the message's lowest
_TCQ_LEVEL_PRECISION = 12
_TCQ_SYMBOL_LIMIT = 2047                   # |point| used in the covariance (limbs of p 2^22 - k - round(m 2^22))


def _tcq_trellis_tables():
    """previous[s][b] / label[s][b]: the two predecessors of state s and the subset index j (D_j = 4Z + j) of their
    branch, in the reference implementation's order (TCQTrellis.__init__); next[w][b1] the successor of state w for input bit b1."""
    h0, h1 = _TCQ_H
    successor = [[((w >> 1) ^ ((w & 1) * (h0 >> 1)) ^ (b1 * (h1 >> 1))) & 7 for b1 in (0, 1)] for w in range(8)]
    predecessors = [[] for _ in range(8)]
    for w in range(8):
        for b1 in (0, 1):
            predecessors[successor[w][b1]].append((w, b1))
    previous = [[p[0][0], p[1][0]] for p in predecessors]
    label = [[2 * p[0][1] + (p[0][0] & 1), 2 * p[1][1] + (p[1][0] & 1)] for p in predecessors]
    return previous, label, successor


_TCQ_PREVIOUS, _TCQ_LABEL, _TCQ_SUCCESSOR = _tcq_trellis_tables()
# packed for the Triton kernels: entry 2 s + b of previous (3 bits), label (2 bits); successor[w][b1] (3 bits)
_TCQ_PREVIOUS_PACKED = sum(_TCQ_PREVIOUS[s][b] << (3 * (2 * s + b)) for s in range(8) for b in range(2))
_TCQ_LABEL_PACKED = sum(_TCQ_LABEL[s][b] << (2 * (2 * s + b)) for s in range(8) for b in range(2))
_TCQ_SUCCESSOR_PACKED = sum(_TCQ_SUCCESSOR[w][b] << (3 * (2 * w + b)) for w in range(8) for b in range(2))
assert (_TCQ_PREVIOUS, _TCQ_LABEL) == ([[0, 4], [2, 6], [0, 4], [2, 6], [3, 7], [1, 5], [3, 7], [1, 5]],
                                       [[0, 2], [0, 2], [2, 0], [2, 0], [1, 3], [1, 3], [3, 1], [3, 1]]), \
    "the Viterbi kernel's hard-wired branches are those of this trellis"


def _tcq_model_gpu(level_index: Tensor, exact: Tensor, sigma_bin: Tensor, keys: Tensor, mean_error: Tensor,
                   width: int, out: Tensor = None) -> Tensor:
    """The receiver's per-element model values of a message (_bc_tcq_model_kernel), int32 [K, rows]."""
    rows = level_index.numel()
    if out is None:
        out = torch.empty(width, rows, dtype=torch.int32, device=level_index.device)
    block = 256
    _bc_tcq_model_kernel[(_triton.cdiv(rows, block), width)](
        level_index, exact, sigma_bin, mean_error, keys, out, rows, width, NDELTA=_TCQ_DELTA_BINS,
        EXACT=_TCQ_EXACT_CLASS, BLOCK=block, num_warps=4, enable_fp_fusion=False)
    return out


def _tcq_decode_stream_gpu(payload: Tensor, model: Tensor, rows: int, width: int, tables, out: Tensor = None,
                           per_lane: int = None, streams_per_program: int = None, unroll: int = 2,
                           G: int = 32) -> Tensor:
    """The TCQ coordinate stream of a frame (payload: its RANS2 bytes) by the Triton decoder: points int32 [K, rows]
    (the transposed layout; escaped points carry their parity only)."""
    lanes, per_lane = _tcq_lanes(rows, per_lane)
    lay = _rans_layout(rows * width, lanes, G)
    assert lay.T == per_lane * width and lay.G == G and tables.P == 12
    if streams_per_program is None:
        streams_per_program = max(1, 64 // G)                 # one wavefront of lanes per program
    pay = payload.reshape(-1)
    pay = pay[: pay.numel() // 4 * 4]
    if out is None:
        out = torch.empty(width, rows, dtype=torch.int32, device=payload.device)
    R = streams_per_program
    while lay.S % R:
        R //= 2
    _bc_tcq_decode_kernel[(lay.S // R,)](
        pay.view(torch.uint16), pay.view(torch.int32), tables.dec, model, out, lanes, lay.T, lay.S, lay.counts_off,
        lay.states_off, lay.data_off // 2, P=tables.P, A=tables.A, LOW=_TCQ_LOW, G=lay.G, R=R,
        S_P2=_triton.next_power_of_2(lay.S), TAIL=tables.tail, RPL=per_lane, SUCCESSORS=_TCQ_SUCCESSOR_PACKED,
        UNROLL=unroll, num_warps=max(1, (R * lay.G) // _HW_WARP))
    return out


def _tcq_decode_gpu(payload: Tensor, rows: int, width: int, exact: Tensor, level_index: Tensor, sigma_bin: Tensor,
                    keys: Tensor, mean_error: Tensor, tables, **options) -> Tensor:
    """_tcq_decode_reference on the GPU (model kernel, then the stream decoder): points int32 [K, rows]."""
    model = _tcq_model_gpu(level_index.to(torch.int32), exact.to(torch.uint8), sigma_bin.to(torch.int32).contiguous(),
                           keys, mean_error, width)
    return _tcq_decode_stream_gpu(payload, model, rows, width, tables, **options)


def _tcq_quantize_gpu(y_t: Tensor, step32: Tensor, keys: Tensor, block: int = 256, unroll: int = 4,
                      dither: bool = True) -> Tensor:
    """_tcq_quantize(y / step + u) of the tokens (columns of y_t [K, rows], the transposed layout) by the Triton
    kernel, u from the dither keys (dither=False, the forward leg: _tcq_quantize(y / step)): int32 points [K, rows]."""
    width, rows = y_t.shape
    choices = torch.empty(width, rows, dtype=torch.uint8, device=y_t.device)
    points = torch.empty(width, rows, dtype=torch.int32, device=y_t.device)
    _bc_tcq_viterbi_kernel[(_triton.cdiv(rows, block),)](
        y_t, step32, keys, choices, points, rows, width, LABELS=_TCQ_LABEL_PACKED, PREVIOUS=_TCQ_PREVIOUS_PACKED,
        BLOCK_R=block, UNROLL=unroll, DITHER=dither, num_warps=max(1, block // _HW_WARP), enable_fp_fusion=False)
    return points


def _tcq_quantize(w: Tensor) -> Tensor:
    """The reference implementation's TCQTrellis.quantize (8 states), operation for operation: the nearest point sequence of every row
    (Viterbi from state 0; float32 path costs; ties to the first branch and to the lowest final state)."""
    rows, length = w.shape
    previous = torch.tensor(_TCQ_PREVIOUS, device=w.device)
    label = torch.tensor(_TCQ_LABEL, device=w.device)
    cost = torch.full((rows, 8), float("inf"), device=w.device, dtype=w.dtype)
    cost[:, 0] = 0
    subsets = torch.arange(4, device=w.device, dtype=w.dtype)
    choices = torch.empty((length, rows, 8), dtype=torch.bool, device=w.device)
    for t in range(length):
        column = w[:, t:t + 1]
        distance = (column - (4 * torch.round((column - subsets) / 4) + subsets)).square()
        first = cost[:, previous[:, 0]] + distance[:, label[:, 0]]
        second = cost[:, previous[:, 1]] + distance[:, label[:, 1]]
        choices[t] = second < first
        cost = torch.minimum(first, second)
    state = cost.argmin(dim=1)
    points = torch.empty_like(w)
    index = torch.arange(rows, device=w.device)
    for t in range(length - 1, -1, -1):
        branch = choices[t, index, state].long()
        subset = label[state, branch].to(w.dtype)
        points[:, t] = 4 * torch.round((w[:, t] - subset) / 4) + subset
        state = previous[state, branch]
    return points


def _tcq_symbols(points: Tensor) -> Tensor:
    """The forward TCQ symbols: the coded value of a trellis point, c = (p - parity) / 2 = floor(p / 2) (int64;
    the receiver knows p's parity from the trellis state before it reads c)."""
    return torch.div(points.to(torch.int64), 2, rounding_mode="floor")


def _tcq_walk(codes: Tensor, exact: Tensor) -> Tensor:
    """Forward TCQ receiver (torch path; _bc_fwd_tcq_walk_kernel on a GPU): the points of every row from its codes
    c (integer-valued [rows, K], exact rows 0), following the trellis from state 0: p = 2 c + the state's parity, then
    the successor of the state on the branch of p's subset p mod 4. Integer arithmetic; float64 out, exact rows 0."""
    c = codes.to(torch.int64)
    rows, width = c.shape
    successor = torch.tensor(_TCQ_SUCCESSOR, dtype=torch.int64, device=c.device)
    state = torch.zeros(rows, dtype=torch.int64, device=c.device)
    points = torch.empty_like(c)
    for t in range(width):
        parity = state & 1
        p = 2 * c[:, t] + parity
        points[:, t] = p
        state = successor[state, torch.div(torch.remainder(p, 4) - parity, 2, rounding_mode="floor")]
    return torch.where(exact[:, None], torch.zeros_like(points), points).to(torch.float64)


_TCQ_CALIBRATION: dict = {}


def _tcq_calibration(length: int) -> tuple:
    """The reference implementation's TCQTrellis.calibrate, on the CPU with one thread (every end computes the same values): the mean
    error per position (float32 [length]) and the mean error variance, for a dither uniform on [0, 4) (fixed seed,
    2^18 rows). (The reference implementation draws them on its own device: other samples of the same estimate.)"""
    if length not in _TCQ_CALIBRATION:
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            generator = torch.Generator(device="cpu").manual_seed(4242 + length)
            mean, square = 0.0, 0.0
            for _ in range(16):
                w = torch.rand(1 << 14, length, generator=generator) * 4
                error = (_tcq_quantize(w) - w).double()
                mean = mean + error.mean(0) / 16
                square = square + error.square().mean(0) / 16
            _TCQ_CALIBRATION[length] = (mean.float(), float((square - mean.square()).mean()))
        finally:
            torch.set_num_threads(threads)
    return _TCQ_CALIBRATION[length]


def _quantize_probabilities(p: Tensor, total: int, allowed: Tensor = None) -> Tensor:
    """Integer frequencies summing to `total` from probabilities (float64): 1 + floor(p (total - n)) for the n allowed
    entries (all by default), 0 for the others, the rest to the largest remainders, ties to the lower index
    (deterministic)."""
    size = p.numel()
    if allowed is None:
        allowed = torch.ones(size, dtype=torch.bool)
    n = int(allowed.sum())
    share = p * (total - n)
    freq = torch.where(allowed, torch.floor(share).to(torch.int64) + 1, torch.zeros(size, dtype=torch.int64))
    left = total - int(freq.sum())
    remainder = torch.where(allowed, share - torch.floor(share), torch.full_like(share, -1.0))
    order = sorted(range(size), key=lambda i: (-float(remainder[i]), i))
    for i in order[:left]:
        freq[i] += 1
    return freq


_TCQ_TABLES: dict = {}


def _tcq_entropy_tables(device) -> types.SimpleNamespace:
    """The static rANS tables of the TCQ codes (built on the CPU in float64, the same on every end): for each class
    (sigma bin b, delta bin d) the discrete Gaussian of s = c - base with mean and std at the bin centres on the
    regular symbols with |s - delta| <= 8 sigma_upper + 2 (sigma_upper the bin's upper edge; the others get no slot),
    the rest of its mass split between the two escape symbols, as 2^12-slot frequencies; the exact tokens' class puts
    all but 63 slots on s = 0. The encoder's enc64 (RansTables layout; unused zero-frequency entries as frequency 1),
    the decoder's 'packed' slot table dec [C, 2^12] (sym | f << 8 | (slot - cum) << 20, int32)."""
    key = str(torch.device(device))
    if key not in _TCQ_TABLES:
        if "cpu" not in _TCQ_TABLES:
            M, A = 1 << _TCQ_PRECISION, _TCQ_ALPHABET
            freq = torch.ones(_TCQ_CLASSES, A, dtype=torch.int64)
            edges = _TCQ_SIGMA_EDGES
            values = torch.arange(_TCQ_LOW, _TCQ_LOW + A - 2, dtype=torch.float64)
            for b in range(_TCQ_SIGMA_BINS):
                sigma = math.sqrt(edges[b] * edges[b + 1]) if b + 1 < len(edges) else edges[b] * 2.0 ** 0.125
                upper = edges[b + 1] if b + 1 < len(edges) else edges[b] * 2.0 ** 0.25
                for d in range(_TCQ_DELTA_BINS):
                    delta = (d + 0.5) / _TCQ_DELTA_BINS - 0.5
                    span = int(-_TCQ_LOW + 40 + 16 * sigma)
                    k = torch.arange(-span, span + 1, dtype=torch.float64)
                    density = torch.exp(-(k - delta) ** 2 / (2 * sigma * sigma))
                    density = density / density.sum()
                    inside = (values - delta).abs() <= _TCQ_RANGE[0] * upper + _TCQ_RANGE[1]
                    regular = density[(k >= _TCQ_LOW) & (k <= _TCQ_LOW + A - 3)] * inside
                    outside = max(1.0 - float(regular.sum()), 0.0)
                    p = torch.cat([regular, torch.tensor([outside / 2, outside / 2], dtype=torch.float64)])
                    allowed = torch.cat([inside, torch.tensor([True, True])])
                    freq[b * _TCQ_DELTA_BINS + d] = _quantize_probabilities(p, M, allowed)
            freq[_TCQ_EXACT_CLASS] = 1
            freq[_TCQ_EXACT_CLASS, -_TCQ_LOW] = M - (A - 1)
            cum = torch.cumsum(freq, 1) - freq
            used = freq.clamp_min(1)                         # zero-frequency symbols are never encoded
            nbits = torch.zeros_like(used)
            for bit in range(16):
                nbits += ((used - 1) >> bit) > 0
            rcp = ((1 << (31 + nbits)) + used - 1) // used
            one = used == 1
            rcp = torch.where(one, torch.full_like(rcp, 2 ** 32 - 1), rcp)
            bias = torch.where(one, cum + M - 1, cum)
            enc64 = (rcp | (bias << 32) | (used << 48)).reshape(-1).contiguous()
            slots = torch.arange(M, dtype=torch.int64)
            sym = torch.searchsorted(torch.cumsum(freq, 1), slots.expand(_TCQ_CLASSES, M).contiguous(), right=True)
            packed = sym | (torch.gather(freq, 1, sym) << 8) | ((slots[None, :] - torch.gather(cum, 1, sym)) << 20)
            packed = torch.where(packed >= 2 ** 31, packed - 2 ** 32, packed)
            _TCQ_TABLES["cpu"] = types.SimpleNamespace(
                C=_TCQ_CLASSES, A=A, P=_TCQ_PRECISION, M=M, tail=_tail_length(A), freq=freq.to(torch.int32),
                cum=cum.to(torch.int32), enc64=enc64, dec=packed.to(torch.int32).reshape(-1).contiguous(),
                allowed=(freq > 0).reshape(-1).contiguous(), dec_mode="packed", device=torch.device("cpu"))
        cpu = _TCQ_TABLES["cpu"]
        _TCQ_TABLES[key] = types.SimpleNamespace(**{k: (v.to(device) if isinstance(v, Tensor) else v)
                                                    for k, v in vars(cpu).items()}) if key != "cpu" else cpu
        _TCQ_TABLES[key].device = torch.device(device)
    return _TCQ_TABLES[key]


def _tcq_sigma_thresholds(device) -> Tensor:
    """(2 edge)^2 of the sigma bins 1..24: sigma >= edge b  <=>  spread^2 >= (2 edge b)^2 (float64)."""
    return torch.tensor([(2 * e) ** 2 for e in _TCQ_SIGMA_EDGES[1:]], dtype=torch.float64, device=device)


def _tcq_sigma_bins(lowest: int, levels: int, profile: Tensor, step32: float, rms32: float, cell: float) -> Tensor:
    """The sigma bin of every (level, direction) of a message: spread^2 = rms^2 2^level profile / step^2 + cell (the
    reference std^2 / step^2 + cell, sigma = spread / 2) against the bin edges, float64 IEEE operations only (no
    transcendental function, no `tensor / python scalar`), so every device gets the same bins: int32 [levels, K]."""
    dev = profile.device
    level = torch.arange(lowest, lowest + levels, device=dev, dtype=torch.int64)
    power = torch.full((levels,), rms32 * rms32, dtype=torch.float64, device=dev) * ((level + 1023) << 52).view(
        torch.float64)                                                    # 2^level built exactly
    spread2 = (power[:, None] * profile.to(torch.float64)[None, :]) / torch.full(
        (), step32 * step32, dtype=torch.float64, device=dev) + cell
    return (spread2[:, :, None] >= _tcq_sigma_thresholds(dev)).sum(-1).to(torch.int32)


def _tcq_levels(y: Tensor, profile: Tensor, rms: float) -> Tensor:
    """The reference implementation's per-token scale levels: round(2 log2(max(scale_t, rms 2^-40) / rms)), scale_t the RMS of the
    token's coordinates divided by the eigenvalue profile (sender only: the levels travel)."""
    scale = ((y.square() / profile).mean(dim=1)).sqrt()
    return torch.round(2 * torch.log2(scale.clamp_min(rms * 2.0 ** -40) / rms))


def _tcq_classes(points: Tensor, u: Tensor, mean_error: Tensor, sigma_bin: Tensor, exact: Tensor, tables):
    """Coder symbols, classes and escapes of a message's TCQ points (torch): parity b0 = p mod 2 (the trellis
    state's), c = (p - b0) / 2, the model centre (u + m - b0) / 2 (float32, the reference implementation's), base = floor(centre + 1/2),
    delta = centre - base -> delta bin; s = c - base -> symbol s + 30 for s in [-30, 31] with a slot in the class,
    else the escape symbol of c's parity (the true c in the escape list); exact rows: the exact class and s = 0.
    sigma_bin [rows, K]."""
    p = points.to(torch.int64)
    b0 = p & 1
    c = p >> 1
    centre = ((u + mean_error[None, :]) - b0.to(torch.float32)) / 2
    base = torch.floor(centre + 0.5)
    delta_bin = torch.floor(((centre - base) + 0.5) * _TCQ_DELTA_BINS).clamp(0, _TCQ_DELTA_BINS - 1).to(torch.int64)
    s = c - base.to(torch.int64)
    cls = sigma_bin.to(torch.int64) * _TCQ_DELTA_BINS + delta_bin
    regular = (s >= _TCQ_LOW) & (s <= _TCQ_LOW + _TCQ_ALPHABET - 3)
    allowed = tables.allowed.to(points.device)[cls * _TCQ_ALPHABET + (s - _TCQ_LOW).clamp(0, _TCQ_ALPHABET - 3)]
    regular = regular & allowed
    sym = torch.where(regular, s - _TCQ_LOW, _TCQ_ALPHABET - 2 + (c & 1))
    sym = torch.where(exact[:, None], torch.full_like(sym, -_TCQ_LOW), sym)
    cls = torch.where(exact[:, None], torch.full_like(cls, _TCQ_EXACT_CLASS), cls)
    escaped = ~regular & ~exact[:, None]
    return sym.to(torch.uint8), cls.to(torch.int32), escaped, c


def _rans_layout(n: int, lanes: int, G: int = 32) -> types.SimpleNamespace:
    """rans_gpu.make_layout (the 'RANS2' payload): u32 offsets of the stream counts and lane states, data byte offset."""
    G = min(G, lanes)
    S = lanes // G
    T = max(1, -(-n // lanes))
    counts_off = 4
    states_off = counts_off + S
    return types.SimpleNamespace(n=n, L=lanes, G=G, S=S, T=T, counts_off=counts_off, states_off=states_off,
                                 data_off=4 * (states_off + lanes))


def _tcq_lanes(rows: int, per_lane: int = None) -> tuple:
    """(lanes, rows per lane) of a TCQ message in rans_gpu's column order: lanes = rows / R with R in [2, 21] (the
    trellis states of a lane's R rows pack into 63 bits) and a multiple of 32; R = per_lane when it fits, else the
    first that fits of 16, 8, 12, ... (both ends compute the same)."""
    order = (16, 8, 12, 4, 20, 10, 6, 2, 18, 14, 9, 3, 21, 15, 5, 7, 11, 13, 17, 19)
    for per_lane in ((per_lane,) if per_lane else ()) + order:
        if rows % per_lane == 0 and (rows // per_lane) % 32 == 0:
            return rows // per_lane, per_lane
    return None                         # no such R (rows not a multiple of 64): the message crosses raw


def _tcq_level_lanes(rows: int) -> int:
    """rANS lanes of a TCQ message's level stream: about 128 levels per lane, a multiple of 32 in [32, 512]."""
    return max(32, min(512, rows // 128 // 32 * 32))


def _tcq_decode_reference(payload: Tensor, rows: int, width: int, exact: Tensor, level_index: Tensor,
                          sigma_bin: Tensor, k: Tensor, mean_error: Tensor, tables, lanes: int) -> Tensor:
    """The TCQ stream's decoder (torch; rans_gpu.decode_reference with the classes found on the fly): the lanes walk
    their symbols in rans_gpu's column order, each following the trellis of its rows (state 0 at a token's first
    coordinate) to know each point's parity, hence the model centre, base and class of the next coordinate of the
    row. Returns the points (int64 [rows, K]; an escaped point carries its parity only: patched by the caller)."""
    dev = payload.device
    pay = payload.reshape(-1)
    n = rows * width
    lay = _rans_layout(n, lanes)
    P, A, M, m = tables.P, tables.A, tables.M, tables.tail
    freq = tables.freq.to(dev).long()
    cum = tables.cum.to(dev).long()
    incl = torch.cumsum(freq, 1)
    L, T, S, G = lay.L, lay.T, lay.S, lay.G
    p32 = pay[: pay.numel() // 4 * 4].view(torch.int32)
    counts = p32[lay.counts_off: lay.counts_off + S].long()
    x = p32[lay.states_off: lay.states_off + L].long() & 0xFFFFFFFF
    W = int(counts.sum())
    words = pay[lay.data_off: lay.data_off + 2 * W].view(torch.int16).long() & 0xFFFF
    lane = torch.arange(L, dtype=torch.int64, device=dev)
    nl = torch.where(lane < n, (n - 1 - lane) // L + 1, torch.zeros_like(lane))
    tcut = nl - m
    ptr = torch.cumsum(counts, 0)
    sid, gpos = lane // G, lane % G
    successor = torch.tensor(_TCQ_SUCCESSOR, device=dev)
    state = torch.zeros(rows, dtype=torch.int64, device=dev)
    points = torch.zeros(rows, width, dtype=torch.int64, device=dev)
    u = k.to(torch.float32) * 2.0 ** -22

    def element(t):
        i = t * L + lane
        return i, i % rows, i // rows

    def model(r, j):
        b0 = state[r] & 1
        centre = ((u[r, j] + mean_error[j]) - b0.to(torch.float32)) / 2
        base = torch.floor(centre + 0.5)
        delta_bin = torch.floor(((centre - base) + 0.5) * _TCQ_DELTA_BINS).clamp(0, _TCQ_DELTA_BINS - 1).long()
        cls = sigma_bin[level_index[r], j].long() * _TCQ_DELTA_BINS + delta_bin
        cls = torch.where(exact[r], torch.full_like(cls, _TCQ_EXACT_CLASS), cls)
        return b0, base.long(), cls

    def advance(r, j, sym, b0, base, ok):
        regular = sym < A - 2
        c = torch.where(regular, sym + _TCQ_LOW + base, sym - (A - 2))            # escapes: c's parity only
        points[r[ok], j[ok]] = (2 * c + b0)[ok]
        state[r[ok]] = successor[state[r[ok]], (c & 1)[ok]]

    for t in range(T):
        i, r, j = element(t)
        valid = (i < n) & (t < tcut)
        rc, jc = r.clamp(max=rows - 1), torch.where(i < n, j, torch.zeros_like(j))
        b0, base, cls = model(rc, jc)
        slot = x & (M - 1)
        sym = torch.searchsorted(incl[cls], slot[:, None], right=True).squeeze(1).clamp(max=A - 1)
        x = torch.where(valid, freq[cls, sym] * (x >> P) + slot - cum[cls, sym], x)
        need = valid & (x < (1 << 15))
        mask = torch.zeros(S, G, dtype=torch.int64, device=dev)
        mask[sid, gpos] = need.long()
        rank = (torch.cumsum(mask, 1) - mask)[sid, gpos]
        ptr = ptr - mask.sum(1)
        if bool(need.any()):
            x[need] = (x[need] << 16) | words[(ptr[sid] + rank)[need]]
        advance(rc, jc, sym, b0, base, valid)
    v = x - (1 << 15)
    tail = []
    for jj in range(m):
        tail.append(v % A)
        v = v // A
    for jj in reversed(range(m)):                       # the raw tail, in step order (the last steps of each lane)
        tj = nl - 1 - jj
        ok = tj >= 0
        i = tj.clamp(min=0) * L + lane
        r, j = i % rows, i // rows
        b0, base, _ = model(r, j)
        advance(r, j, tail[jj], b0, base, ok)
    return points


def _discrete_gaussian_bits(points: Tensor, centre: Tensor, std: Tensor) -> float:
    """The reference implementation's discrete_gaussian_bits: code length in bits of integer points under independent discrete Gaussians
    on Z (centre, std per element); the normaliser summed over the 7 nearest integers for std < 0.6, from Poisson
    summation above (the rate measure of the reference-fidelity preset)."""
    bits = 0.0
    p, c, s = points.reshape(-1), centre.reshape(-1), std.reshape(-1)
    for start in range(0, p.numel(), 1 << 20):
        pi, ci, si = p[start:start + (1 << 20)], c[start:start + (1 << 20)], s[start:start + (1 << 20)]
        quad = (pi - ci).square() / (2 * si.square())
        small = si < 0.6
        nearest = torch.round(ci)
        offsets = torch.arange(-3, 4, device=pi.device, dtype=pi.dtype)
        direct = torch.exp(-(nearest[:, None] + offsets - ci[:, None]).square() / (2 * si[:, None].square())).sum(1)
        poisson = math.sqrt(2 * math.pi) * si * (1 + 2 * torch.exp(-2 * math.pi ** 2 * si.square())
                                                 * torch.cos(2 * math.pi * ci))
        normaliser = torch.where(small, direct, poisson)
        bits += float((quad + torch.log(normaliser)).sum()) / math.log(2.0)
    return bits


def _tcq_sections(stream: int, level_stream: int, n_exact: int, width: int) -> tuple:
    """Byte offsets of a TCQ frame's sections after the coordinate stream (at byte 64): the level table (64 x u16),
    the level stream, the exact tokens' bf16 values, the escapes (i32 index, i32 c)."""
    t0 = _align(_HEADER_BYTES + stream, 16)
    v0 = t0 + 2 * _TCQ_LEVEL_ALPHABET
    x0 = _align(v0 + level_stream, 4)
    e0 = _align(x0 + 2 * n_exact * width, 4)
    return t0, v0, x0, e0


def _tcq_limbs(points: Tensor, k: Tensor, mean_fixed: Tensor, exact: Tensor):
    """The covariance input of TCQ points: w = clamp(p, +-2047) 2^22 - k - round(m 2^22) (the dither u = k 2^-22, m
    the mean error, so w ~ (p - u - m) 2^22; 0 on exact rows), as two 18-bit float64 limbs (exact Grams)."""
    w = points.clamp(-_TCQ_SYMBOL_LIMIT, _TCQ_SYMBOL_LIMIT).to(torch.int64) * (1 << 22) - k - mean_fixed[None, :]
    w = torch.where(exact[:, None], torch.zeros_like(w), w)
    return (w >> 18).to(torch.float64), (w & ((1 << 18) - 1)).to(torch.float64)


########################################
#        shared state                  #
########################################

class _TokenTable:
    """Per-token running mean of the decoded forward values at one boundary (the reference implementation's ForwardTable), in int64
    fixed point with 20 fractional bits: sums[t] and counts[t] (counts scaled alike), prediction sums / max(counts, 1)."""

    def __init__(self, vocab: int, width: int, device):
        self.sums = torch.zeros(vocab, width, dtype=torch.int64, device=device)
        self.counts = torch.zeros(vocab, dtype=torch.int64, device=device)
        self.triton = False                    # set by the link: decay as one in-place kernel on a GPU

    def predict(self, tokens: Tensor) -> Tensor:
        flat = tokens.reshape(-1).long()
        numerator = self.sums.index_select(0, flat).to(torch.float64)
        denominator = self.counts.index_select(0, flat).clamp_min(1 << _TABLE_FRAC).to(torch.float64)
        return (numerator / denominator[:, None]).to(torch.float32).to(torch.bfloat16)

    def observe(self, tokens: Tensor, decoded: Tensor) -> None:
        flat = tokens.reshape(-1).long()
        values = torch.round(decoded.to(torch.float64) * float(1 << _TABLE_FRAC)).to(torch.int64)
        self.sums.index_add_(0, flat, values)
        self.counts.index_add_(0, flat, torch.full_like(flat, 1 << _TABLE_FRAC))

    def decay(self, factor: float) -> None:
        if self.triton:
            for x in (self.sums, self.counts):
                _bc_decay_kernel[(_triton.cdiv(x.numel(), 1024),)](x, x.numel(), _f64_bits(factor), BLOCK=1024,
                                                                  enable_fp_fusion=False)
            return
        self.sums.copy_(torch.round(self.sums.to(torch.float64) * factor).to(torch.int64))
        self.counts.copy_(torch.round(self.counts.to(torch.float64) * factor).to(torch.int64))


class _ForwardBasis:
    """The reference implementation's KLTState: running covariance of the decoded forward residuals at one boundary and its eigenbasis.

    The codes of a step are all taken in that step's basis B, so the step's contribution to the covariance is
    B (sum over messages of step^2 codes^T codes) B^T: the bracket is accumulated exactly per message and rotated once
    at the end of the step. B is kept as round(eigenvectors x 2^22) / 2^22 (exact in float32), the encoder's analysis
    and the decoder's synthesis basis. With delay 1 the eigendecomposition of the sums at the end of step s is
    deferred (_EighJob) and its basis is installed at the end of step s + 1.
    """

    def __init__(self, width: int, device):
        self.device = device
        self.sums = torch.zeros(width, width, dtype=torch.float64, device=device)   # original coordinates
        self.count = 0.0
        self.bracket = torch.zeros(width, width, dtype=torch.float64, device=device)  # this step, in its basis
        self.bracket_rows = 0
        self.warm = None            # sender only, reference implementation rate control: step of the last training message
        self.job = None
        self.set_basis(torch.eye(width, dtype=torch.float64))

    def set_basis(self, vectors: Tensor) -> None:
        """In place after the first call (captured graphs read these tensors by address)."""
        fixed = _to_device(torch.round(vectors.to(torch.float64) * 2.0 ** _BASIS_FRAC), self.device)  # |.| <= 2^22
        if not hasattr(self, "fixed"):
            self.fixed = fixed
            self.basis = self.fixed * 2.0 ** -_BASIS_FRAC                      # float64, exact in float32
            self.basis32 = self.basis.to(torch.float32)
            self.fixed_t = self.fixed.t().contiguous()                         # the fused synthesis kernel's operand
        else:
            self.fixed.copy_(fixed)
            torch.mul(self.fixed, 2.0 ** -_BASIS_FRAC, out=self.basis)
            self.basis32.copy_(self.basis)
            self.fixed_t.copy_(self.fixed.t())

    def observe(self, codes: Tensor, step32: float) -> None:
        """codes: integer-valued float64 [N, K], |codes| < 2^18; step32: the frame's float32 step (a host float)."""
        self.bracket.add_(_gram_f64(codes, codes) * (step32 * step32))
        self.bracket_rows += codes.size(0)

    def end_step(self, decay: float, delay: int) -> None:
        if self.bracket_rows:
            self.sums.add_(_det_matmul(_det_matmul(self.basis, self.bracket), self.basis.t()))
            self.count += self.bracket_rows
            self.bracket.zero_()
            self.bracket_rows = 0
        # the reference implementation takes eigh(sums / count); eigenvectors do not depend on the scale, and `tensor / float` rounds
        # differently on the CPU and on a GPU, so the unscaled sums go in
        if delay == 0:
            if self.count > 0:
                self.set_basis(_eigh_cpu(self.sums)[1].flip(1))               # descending variance, as the reference implementation
        else:
            if self.job is not None:
                self.set_basis(self.job.result()[1].flip(1))
                self.job = None
            if self.count > 0:
                self.job = _EighJob(self.sums, _pinned_like(self), self)   # before the decay below: this step's sums
        self.sums.mul_(decay)
        self.count *= decay


class _GradientBasis:
    """The reference implementation's GradientECSQ state at one boundary: covariance EMA of the decoded gradients (normalized by the message
    RMS), kept in the current eigenbasis, and the basis (eigenvectors ascending, as the reference implementation) refreshed every klt_every
    steps (with delay 1: decomposed later (_EighJob), installed one step later; the covariance accumulated meanwhile
    is rotated into the new basis); plus the sender's rate-control offset log2(step / RMS)."""

    def __init__(self, width: int, device, target_bits: float):
        self.device = device
        self.cov = torch.zeros(width, width, dtype=torch.float64, device=device)
        self.updates = 0
        self.basis32 = torch.eye(width, dtype=torch.float32, device=device)
        self.profile = torch.ones(width, dtype=torch.float32, device=device)    # eigenvalues / their mean (token model)
        self.target = target_bits
        self.offset = 2.05 - target_bits                       # sender only, reference implementation rate control (host)
        self.job = None
        self.job_step = None

    def observe(self, w: Tensor, step32: float, rms32: float, keep: float, add: float) -> None:
        """w: int64 [N, K], (symbols - dither) x 2^24 with |w| < 2^35; step32, rms32: the frame's float32 values (host
        floats: the scale is host arithmetic, the same on both ends)."""
        scale = (step32 / rms32) ** 2 / w.size(0) * 2.0 ** -48
        update = _gram_limbs(w) * scale
        self.cov.mul_(keep)
        update.mul_(add)
        self.cov.add_(update)
        self.updates += 1

    def _install(self, values: Tensor, vectors: Tensor) -> None:
        old = self.basis32.to(torch.float64)
        new32 = _to_device(vectors.to(torch.float32), self.device)
        new = new32.to(torch.float64)
        original = _det_matmul(_det_matmul(old, self.cov), old.t())
        self.cov.copy_(_det_matmul(_det_matmul(new.t(), original), new))
        self.basis32.copy_(new32)                                              # in place: captured graphs read it
        # the reference implementation's refresh_basis: profile = eigenvalues / their mean, at least 1e-6 (CPU arithmetic, every end)
        values = values.to(torch.float64).cpu()
        self.profile.copy_(_to_device((values / values.mean()).clamp_min(1e-6).float(), self.device))

    def end_step(self, step: int, every: int, delay: int) -> None:
        if self.job is not None and self.job_step == step:
            self._install(*self.job.result())
            self.job = None
        if (step + 1) % every == 0 and self.updates > 0:
            basis = self.basis32.to(torch.float64)
            original = _det_matmul(_det_matmul(basis, self.cov), basis.t())
            if delay == 0:
                self._install(*_eigh_cpu(original))
            else:
                self.job = _EighJob(original, _pinned_like(self), self)
                self.job_step = step + delay


########################################
#        frame helpers                 #
########################################

def _align(n: int, a: int = 4) -> int:
    return (n + a - 1) // a * a


def _align_t(n: Tensor, a: int) -> Tensor:
    return torch.div(n + (a - 1), a, rounding_mode="floor") * a


def _put_bytes(flat: Tensor, offset: int, t: Tensor) -> int:
    b = t.contiguous().reshape(-1).view(torch.uint8)
    flat[offset:offset + b.numel()] = b
    return offset + b.numel()


def _as_int16(values: Tensor) -> Tensor:
    """The u16 bit pattern of integers in [0, 65536) as int16."""
    v = values.to(torch.int64)
    return torch.where(v >= 32768, v - 65536, v).to(torch.int16)


def _from_u16(values: Tensor) -> Tensor:
    return values.to(torch.int64) & 0xFFFF


def _parse_header(flat: Tensor) -> dict:
    raw = bytes(flat[:_HEADER_BYTES].cpu().tolist())                   # the receiver's one host synchronization
    words, floats = struct.unpack("<16i", raw), struct.unpack("<16f", raw)
    w0 = words[0] & _M32
    return dict(magic=w0 & 0xFFFF, mode=(w0 >> 16) & 0xFF, flags=(w0 >> 24) & 0xFF, step=words[1],
                microbatch=words[2], seq=words[3], qstep=floats[4], rms=floats[5], n_exact=words[6], n_extra=words[7],
                alphabet=words[8] & 0xFFFF, precision=(words[8] >> 16) & 0xFF, quantizer=(words[8] >> 24) & 0xFF,
                n_table=words[9], n_escapes=words[10], stream=words[11], checksum=words[12] & _M32,
                lowest=words[13], level_stream=words[14])


def _realized_bits(counts: Tensor, rows: int) -> Tensor:
    """Empirical entropy (bits, float64 0-d tensor) of per-direction symbol histograms [K, A] of `rows` symbols each."""
    c = counts.to(torch.float64)
    terms = torch.where(c > 0, c * torch.log2(c / rows), torch.zeros_like(c))
    return -terms.sum()


########################################
#        one boundary, both legs       #
########################################

class EcsqLink:
    """Codec state of one boundary, as both ends of the link keep it, and the four coding operations.

    forward_encode runs on stage b (it also decodes its own message to update its state), forward_decode on stage
    b + 1; gradient_encode runs on stage b + 1, gradient_decode on stage b. Shared state: the token table, the forward
    covariance and basis, the gradient covariance and basis, the sequence numbers, and the exact-token masks of the
    microbatches in flight (each forward training message leaves its mask for its gradient message). Sender-only:
    the rate control (offset or bisection warm start), whose output (the step) travels in the frame. On a GPU the
    per-element passes run as fused Triton kernels (_bc_*_kernel); the torch code next to each launch computes the
    same values and is used on the CPU (and with settings triton=False).
    """

    BLOCK_R = 16

    def __init__(self, boundary: int, settings: dict = None):
        self.boundary = boundary
        self.cfg = dict(ECSQ_SETTINGS, **(settings or {}))
        pick = lambda v: float(v[boundary] if isinstance(v, (list, tuple)) else v)
        self.forward_bits = pick(self.cfg["forward_bits"])
        self.gradient_bits = pick(self.cfg["gradient_bits"])
        assert self.cfg["rate_control"] in ("controller", "twin") and self.cfg["basis_delay"] in (0, 1)
        self.twin_rate = self.cfg["rate_control"] == "twin"
        self.delay = int(self.cfg["basis_delay"])
        self.exact_cov = bool(self.cfg["exact_in_covariance"])
        pair = (self.cfg["gradient_quantizer"], self.cfg["gradient_model"])
        assert pair in (("ecsq", "histogram"), ("tcq", "token")), "gradient_quantizer, gradient_model: ecsq, histogram or tcq, token"
        self.tcq = pair[0] == "tcq"
        assert self.cfg["forward_quantizer"] in ("scalar", "tcq"), "forward_quantizer: scalar or tcq"
        self.forward_tcq = self.cfg["forward_quantizer"] == "tcq"
        self.ste = self.cfg["forward_ste"]
        assert self.ste in ("identity", "scale"), "forward_ste: identity or scale"
        self.ste_store = {}           # forward sender, forward_ste="scale": (step, microbatch) -> (r, decoded residual,
                                      # exact mask) of the training messages whose gradient has not arrived
        self.alphabet = dict(forward=int(self.cfg["forward_alphabet"]), gradient=int(self.cfg["gradient_alphabet"]))
        for a in self.alphabet.values():
            assert 2 <= a <= 256 and a & (a - 1) == 0, "the alphabet is a power of two in [2, 256]"
        self.width = None
        self.pending = {}             # (step, microbatch) -> exact-token mask of the message
        self.forward_step = None      # step of the latest message of each leg (lazy end-of-step updates)
        self.gradient_step = None
        self.forward_seq = 0          # training messages coded so far on each leg
        self.gradient_seq = 0
        self.stats = {}
        self.last_forward = self.last_gradient = None

    # ----- setup and step boundaries -----

    def _ensure(self, width: int, device) -> None:
        if self.width is None:
            self.width, self.device = width, torch.device(device)
            self.table = _TokenTable(self.cfg["vocab"], width, device) if self.cfg["table"] else None
            self.forward_basis = _ForwardBasis(width, device)
            self.gradient_basis = _GradientBasis(width, device, self.gradient_bits)
            self.columns = torch.arange(width, device=device, dtype=torch.int32)
            self.gpu = _triton is not None and self.device.type == "cuda" and self.cfg.get("triton", True)
            self.no_keys = torch.zeros(2, dtype=torch.int64, device=device)        # placeholder: no dither
            tokens = [int(v) for v in self.cfg["exact_tokens"]]
            self.fast = self.gpu and not self.twin_rate and not self.exact_cov and len(tokens) <= 4
            self.token_args = tuple(tokens[:4] + [-2] * (4 - len(tokens[:4])))  # -2: no token id
            self.workspaces = {}
            self.side_stream = torch.cuda.Stream(self.device) if self.fast and self.cfg["streams"] > 1 else None
            if self.table is not None:
                self.table.triton = self.gpu
            self.block_k = 1 << max(0, (width - 1).bit_length())
            # sender-only rate controllers, on the device: log2(step / rms)
            start = (0.75 if self.tcq else 2.05) - self.gradient_bits        # TCQ: step / RMS ~ 0.42 at 2 bits
            # forward TCQ: its codes index points 2 steps apart, so the step of a rate is about half the scalar one
            # (the reference implementation's first guess log2(rms) + 1 - bits)
            forward_start = (1.0 if self.forward_tcq else 2.05) - self.forward_bits
            self.offset = dict(forward=torch.tensor(forward_start, dtype=torch.float64, device=device),
                               gradient=torch.tensor(start, dtype=torch.float64, device=device))
            self.entropy_bits = dict(forward=torch.zeros((), dtype=torch.float64, device=device),
                                     gradient=torch.zeros((), dtype=torch.float64, device=device))
            pinned = self.device.type == "cuda"
            self.header_staging = dict(forward=torch.zeros(16, dtype=torch.int32, pin_memory=pinned),
                                       gradient=torch.zeros(16, dtype=torch.int32, pin_memory=pinned))
        assert width == self.width and torch.device(device) == self.device

    def _launch(self, kernel, rows: int, *args, **meta) -> None:
        kernel[(_triton.cdiv(rows, self.BLOCK_R),)](*args, BLOCK_R=self.BLOCK_R, BLOCK_K=self.block_k, **meta)

    def _advance_forward(self, step: int) -> None:
        """Apply the end-of-step updates of every step before `step` (once, at the leg's first message of a later
        step: both ends see the same message sequence, so they apply them at the same point)."""
        if self.forward_step is None:
            self.forward_step = step
        assert step >= self.forward_step, f"boundary {self.boundary}: forward message of step {step} after {self.forward_step}"
        while self.forward_step < step:
            if self.table is not None:
                self.table.decay(self.cfg["table_decay"])
            self.forward_basis.end_step(self.cfg["table_decay"], self.delay)
            self.forward_step += 1

    def _advance_gradient(self, step: int) -> None:
        if self.gradient_step is None:
            self.gradient_step = step
        assert step >= self.gradient_step, f"boundary {self.boundary}: gradient message of step {step} after {self.gradient_step}"
        while self.gradient_step < step:
            self.gradient_basis.end_step(self.gradient_step, self.cfg["klt_every"], self.delay)
            self.gradient_step += 1
        for key in [k for k in self.pending if k[0] < step - 2]:
            del self.pending[key]       # never consumed (cannot happen in training; bounds memory)
        for key in [k for k in self.ste_store if k[0] < step - 2]:
            del self.ste_store[key]

    def _stat(self, leg: str, **values) -> None:
        bucket = self.stats.setdefault(leg, {})
        for name, value in values.items():
            bucket[name] = bucket.get(name, 0.0) + value

    def take_stats(self) -> dict:
        stats, self.stats = self.stats, {}
        if self.width is not None:
            for leg in stats:
                stats[leg]["entropy_bits"] = float(self.entropy_bits[leg])
                self.entropy_bits[leg].zero_()
        return stats

    # ----- shared state helpers -----

    def state_tensors(self, leg: str = None) -> dict:
        """The shared state of one leg (or both): identical on both ends after the same messages of that leg."""
        if self.width is None:
            return {}
        state = {}
        if leg in (None, "forward"):
            state.update(forward_sums=self.forward_basis.sums, forward_bracket=self.forward_basis.bracket,
                         forward_fixed=self.forward_basis.fixed)
            if self.table is not None:
                state.update(table_sums=self.table.sums, table_counts=self.table.counts)
        if leg in (None, "gradient"):
            state.update(gradient_cov=self.gradient_basis.cov, gradient_basis=self.gradient_basis.basis32,
                         gradient_profile=self.gradient_basis.profile)
        return state

    def _checksum_tensor(self, leg: str) -> Tensor:
        """Digest of one leg's shared state as an int32 device scalar (integer sums of the bit patterns)."""
        total = torch.zeros((), dtype=torch.int64, device=self.device)
        for tensor in self.state_tensors(leg).values():
            t = tensor.contiguous()
            t = t.view(torch.int32).to(torch.int64) if t.dtype == torch.float32 else t.view(torch.int64) if t.dtype == torch.float64 else t
            total = (total * 1000003 + ((t & _M32) + (t >> 32)).sum()) & _M32
        return torch.where(total >= 2 ** 31, total - 2 ** 32, total).to(torch.int32)

    def checksum(self, leg: str) -> int:
        return int(self._checksum_tensor(leg)) & _M32

    def _token_mask(self, tokens: Tensor) -> Tensor:
        mask = torch.zeros(tokens.numel(), dtype=torch.bool, device=tokens.device)
        for token in self.cfg["exact_tokens"]:
            mask |= tokens.reshape(-1) == token
        return mask

    def _exact_masks(self, coords: Tensor, tokens: Tensor):
        exact = self._token_mask(tokens)
        if self.cfg["exact_outliers"] > 0:
            rms = coords.float().square().mean(dim=-1).sqrt()
            outliers = rms > self.cfg["exact_outliers"] * rms.median()
            extra = outliers & ~exact
            exact = exact | outliers
        else:
            extra = torch.zeros_like(exact)
        return exact, extra

    @staticmethod
    def _order(mask: Tensor) -> Tensor:
        """Positions with mask set first, each group in increasing order (the same on both ends)."""
        return torch.argsort(mask.to(torch.uint8), descending=True, stable=True)

    def _check(self, header: dict, message: dict, leg: str, training: bool) -> None:
        assert header["magic"] == _MAGIC, f"boundary {self.boundary} {leg}: not a codec frame"
        if self.cfg["check_sequence"]:
            seq = self.forward_seq if leg == "forward" else self.gradient_seq
            assert (header["step"], header["microbatch"]) == (int(message["step"]), int(message["microbatch"])), (
                f"boundary {self.boundary} {leg}: frame of step {header['step']} microbatch {header['microbatch']}, "
                f"expected {message['step']} {message['microbatch']}")
            assert not training or header["seq"] == seq, (
                f"boundary {self.boundary} {leg}: frame sequence {header['seq']}, this end at {seq}")
        if self.cfg["checksum"] and header["flags"] & 2:
            assert header["checksum"] == self.checksum(leg), f"boundary {self.boundary} {leg}: shared state diverged"

    def _sections(self, stream, n_table, n_extra, n_exact, rows, xp=None):
        """Byte offsets of the frame sections (the same formulas for host ints and device tensors)."""
        width = self.width
        align = _align_t if xp is not None else _align
        t0 = align(_HEADER_BYTES + stream, 16)
        f0 = align(t0 + 3 * width, 4)
        o0 = align(f0 + 2 * n_table, 4)
        x0 = align(o0 + (2 if rows <= 65536 else 4) * n_extra, 4)
        e0 = align(x0 + 2 * n_exact * width, 4)
        return t0, f0, o0, x0, e0

    # ----- per-element stages (Triton on a GPU, torch otherwise: the same values) -----

    def _predict(self, tokens: Tensor, exact: Tensor, coords: Tensor = None):
        """Table prediction (bf16, 0 on exact rows) or None; with coords also the bf16 residual coords - prediction as
        float32 and its sum of squares over the other rows (0-d float32)."""
        rows = tokens.numel()
        if self.table is None:
            if coords is None:
                return None, None, None
            residual = coords.float()
            return None, residual, torch.where(exact[:, None], 0.0, residual).square().sum()
        if self.gpu:
            prediction = torch.empty(rows, self.width, dtype=torch.bfloat16, device=self.device)
            residual = torch.empty(rows, self.width, dtype=torch.float32, device=self.device) if coords is not None else prediction
            power = torch.zeros((), dtype=torch.float32, device=self.device)
            self._launch(_bc_prediction_kernel, rows, coords.view(torch.int16) if coords is not None else prediction,
                         tokens.to(torch.int32), self.table.sums, self.table.counts, exact.to(torch.uint8),
                         prediction.view(torch.int16), residual, power, rows, self.width, RESIDUAL=coords is not None)
            return prediction, (residual if coords is not None else None), power
        prediction = self.table.predict(tokens)
        prediction = torch.where(exact[:, None], torch.zeros_like(prediction), prediction)
        if coords is None:
            return prediction, None, None
        residual = (coords - prediction).float()
        return prediction, residual, torch.where(exact[:, None], 0.0, residual).square().sum()

    def _quantize(self, exact: Tensor, codes: Tensor = None, z: Tensor = None, step32: Tensor = None, keys=None,
                  keys_t: Tensor = None) -> dict:
        """Integer codes c (int32, 0 on exact rows), per-column min / max / sum and a validity flag: from float codes
        (torch; the reference implementation's rounding) or, on a GPU, from z and the device step (+ dither: keys, or keys_t, the same
        two keys as an int64 device tensor), fused."""
        rows, width = (codes if codes is not None else z).shape
        if codes is None and self.gpu:
            c = torch.empty(rows, width, dtype=torch.int32, device=self.device)
            low = torch.full((width,), 1 << 30, dtype=torch.int32, device=self.device)
            high = torch.full((width,), -(1 << 30), dtype=torch.int32, device=self.device)
            total = torch.zeros(width, dtype=torch.int64, device=self.device)
            flags = torch.zeros(2, dtype=torch.int32, device=self.device)
            dither = keys is not None or keys_t is not None
            if keys_t is None:
                keys_t = torch.tensor(keys, dtype=torch.int64).to(self.device) if keys is not None else self.no_keys
            self._launch(_bc_quantize_kernel, rows, z, step32, exact.to(torch.uint8), c, low, high, total, flags,
                         rows, width, keys_t, DITHER=dither)
            return dict(c=c, cmin=low, cmax=high, csum=total, ok=flags.max() == 0)
        if codes is None:
            v = z / step32
            if keys is not None:
                v = v + dither_values(dither_integers(rows, width, keys, z.device))
            codes = torch.floor(v + 0.5)
        finite = torch.isfinite(codes)
        c = torch.where(finite, codes, 0).clamp(-2 * _CODE_LIMIT, 2 * _CODE_LIMIT).to(torch.int32)
        c = torch.where(exact[:, None], torch.zeros_like(c), c)
        ok = (finite | exact[:, None]).all() & (c.abs().amax() < _CODE_LIMIT)
        return dict(c=c, cmin=c.amin(0), cmax=c.amax(0), csum=c.sum(0, dtype=torch.int64), ok=ok)

    def _forward_tcq_quantize(self, exact: Tensor, w: Tensor):
        """Forward TCQ, torch path: the reference implementation's Viterbi points of w = z / step (float32; exact rows quantized from 0, as
        the fast path) and _forward_tcq_codes of them."""
        ok = torch.isfinite(w) & ~exact[:, None]
        points = _tcq_quantize(torch.where(ok, w, torch.zeros_like(w)).to(torch.float32))
        return self._forward_tcq_codes(exact, points, (ok | exact[:, None]).all())

    def _forward_tcq_codes(self, exact: Tensor, points: Tensor, finite) -> tuple:
        """The quantizer dict (as _quantize) of the coder's codes c = floor(p / 2) of trellis points p, exact rows 0,
        valid if `finite` and every |p| of the other rows is below 2^18 (the exact Gram's bound); and the points as
        float64, exact rows 0 (the synthesis and the covariance take the points)."""
        points = torch.where(exact[:, None], 0, points.to(torch.int64))
        quant = self._quantize(exact, codes=_tcq_symbols(points).to(torch.float64))
        quant["ok"] = quant["ok"] & finite & (points.abs().amax() < _CODE_LIMIT)
        return quant, points.to(torch.float64)

    def _forward_coder_word(self) -> int:
        """Header word 8 of a coded forward frame: A | P << 16 | quantizer << 24 (forward TCQ: 1)."""
        return self.alphabet["forward"] | (self.cfg["precision"] << 16) | (int(self.forward_tcq) << 24)

    def _symbols(self, quant: dict, exact: Tensor, alphabet: int):
        """Window start per direction and coder symbols, their per-direction histogram, the escape count and the codes
        as float64 (exact rows 0)."""
        c = quant["c"]
        rows, width = c.shape
        span = quant["cmax"] - quant["cmin"] + 1
        centre = torch.round(quant["csum"].to(torch.float64) / rows).to(torch.int32)
        centred = torch.minimum(torch.maximum(centre - alphabet // 2, quant["cmin"]), quant["cmax"] - (alphabet - 1))
        lo = torch.where(span <= alphabet, quant["cmin"], centred).to(torch.int32)
        slots = span.clamp(min=1, max=alphabet)
        if self.gpu:
            q = torch.empty(rows, width, dtype=torch.uint8, device=self.device)
            counts = torch.zeros(width * alphabet, dtype=torch.int32, device=self.device)
            escapes = torch.zeros((), dtype=torch.int32, device=self.device)
            codes = torch.empty(rows, width, dtype=torch.float64, device=self.device)
            self._launch(_bc_symbols_kernel, rows, c, lo, exact.to(torch.uint8), q, counts, escapes, codes, rows, width,
                         ALPHABET=alphabet)
            return lo, slots, q, counts.view(width, alphabet), escapes.to(torch.int64), codes
        shifted = c - lo
        escape = ((shifted < 0) | (shifted >= alphabet)) & (~exact)[:, None]
        q = shifted.clamp(0, alphabet - 1).to(torch.uint8)
        index = (q.to(torch.int64) + torch.arange(width, device=c.device, dtype=torch.int64) * alphabet).view(-1)
        counts = torch.zeros(width * alphabet, dtype=torch.int32, device=c.device)
        counts.scatter_add_(0, index, torch.ones(1, dtype=torch.int32, device=c.device).expand(index.numel()))
        return lo, slots, q, counts.view(width, alphabet), escape.sum(), c.to(torch.float64)

    def _forward_tcq_walk_t(self, ct: Tensor, exact: Tensor) -> None:
        """The Triton trellis walk on transposed int32 codes c^T [K, rows], in place (c^T -> p^T)."""
        width, rows = ct.shape
        _bc_fwd_tcq_walk_kernel[(_triton.cdiv(rows, 256),)](ct, exact, rows, width, SUCCESSORS=_TCQ_SUCCESSOR_PACKED,
                                                             BLOCK=256, num_warps=max(1, 256 // _HW_WARP))

    def _forward_tcq_walk(self, codes: Tensor, exact: Tensor) -> Tensor:
        """Forward TCQ receiver: the points from the decoded codes (float64 [rows, K], exact rows 0): on a GPU with
        the Triton walk on the transposed codes, else _tcq_walk (the same integers); float64, exact rows 0."""
        if self.gpu:
            ct = codes.t().to(torch.int32).contiguous()
            self._forward_tcq_walk_t(ct, exact.to(torch.uint8))
            return ct.t().to(torch.float64).contiguous()
        return _tcq_walk(codes, exact)

    def _codes_from_symbols(self, q: Tensor, lo: Tensor, exact: Tensor) -> Tensor:
        """Receiver, forward: codes q + lo as float64, 0 on exact rows (escapes are patched by the caller)."""
        rows, width = q.shape
        if self.gpu:
            codes = torch.empty(rows, width, dtype=torch.float64, device=self.device)
            self._launch(_bc_codes_kernel, rows, q, lo, exact.to(torch.uint8), codes, rows, width)
            return codes
        c = q.to(torch.int32) + lo[None, :]
        return torch.where(exact[:, None], torch.zeros_like(c), c).to(torch.float64)

    def _forward_epilogue(self, codes: Tensor, step32: float, prediction, exact_rows: Tensor, exact_values: Tensor,
                          tokens: Tensor, observe: bool) -> Tensor:
        """decoded = bf16(bf16(f32((codes @ round(B 2^22)^T) * step 2^-22)) + prediction), exact rows from their bf16
        values; with observe the table update. codes: float64 integer codes, exact rows 0."""
        rows, width = codes.shape
        integer = codes @ self.forward_basis.fixed.t()                            # exact integers
        if self.gpu:
            decoded = torch.empty(rows, width, dtype=torch.bfloat16, device=self.device)
            rowmap = torch.full((rows,), -1, dtype=torch.int32, device=self.device)
            rowmap[exact_rows] = torch.arange(exact_rows.numel(), dtype=torch.int32, device=self.device)
            table = self.table if observe and self.table is not None else None
            dummy = rowmap
            self._launch(_bc_forward_epilogue_kernel, rows, integer, step32,
                         prediction.view(torch.int16) if prediction is not None else dummy, rowmap,
                         exact_values.contiguous().view(torch.int16) if exact_values.numel() else decoded.view(torch.int16),
                         tokens.to(torch.int32), table.sums if table else integer, table.counts if table else integer,
                         decoded.view(torch.int16), rows, width, HAS_PRED=prediction is not None,
                         OBSERVE=table is not None, STORE=True)
            return decoded
        residual = (integer * (step32 * 2.0 ** -_BASIS_FRAC)).to(torch.float32).to(torch.bfloat16)
        decoded = residual if prediction is None else residual + prediction
        decoded[exact_rows] = exact_values
        if observe and self.table is not None:
            self.table.observe(tokens, decoded)
        return decoded

    def _gradient_limbs(self, source: Tensor, lo, exact: Tensor, keys, step32: float, rebuild: bool):
        """The covariance input w = clamp(s, +-2047) 2^24 - (k - 2^23) (0 on exact rows) as two 18-bit float64 limbs and,
        with rebuild, the reference implementation's (s - dither) * step (float32); s = source (int32 codes) or source + lo (coder symbols)."""
        rows, width = source.shape
        if self.gpu:
            rebuilt = torch.empty(rows, width, dtype=torch.float32, device=self.device) if rebuild else None
            high = torch.empty(rows, width, dtype=torch.float64, device=self.device)
            low = torch.empty(rows, width, dtype=torch.float64, device=self.device)
            self._launch(_bc_gradient_kernel, rows, source, lo if lo is not None else source, exact.to(torch.uint8),
                         rebuilt if rebuild else high, high, low, rows, width, keys[0], keys[1], step32,
                         FROM_SYMBOLS=lo is not None, REBUILD=rebuild)
            return rebuilt, high, low
        s = source.to(torch.int32) + (lo[None, :] if lo is not None else 0)
        k = dither_integers(rows, width, keys, source.device)
        rebuilt = (s.to(torch.float32) - dither_values(k)) * step32 if rebuild else None
        w = s.clamp(-_SYMBOL_LIMIT, _SYMBOL_LIMIT).to(torch.int64) * (1 << 24) - (k - (1 << 23))
        w = torch.where(exact[:, None], torch.zeros_like(w), w)
        return rebuilt, (w >> 18).to(torch.float64), (w & ((1 << 18) - 1)).to(torch.float64)

    # ----- the sender's device work of the fast path, captured in a graph on a GPU -----

    def _device_forward(self, frame: Tensor, coords: Tensor, tokens: Tensor) -> dict:
        width = self.width
        exact, extra = self._exact_masks(coords, tokens)
        prediction, residual, power = self._predict(tokens, exact, coords)
        z = residual @ self.forward_basis.basis32
        # the step from the residual's RMS over the other rows (the basis is orthogonal) and the controller
        rms = (power / ((~exact).sum() * width).clamp_min(1)).sqrt().clamp_min(1e-30)
        step32 = (rms.to(torch.float64) * torch.exp(self.offset["forward"] * math.log(2.0))).to(torch.float32)
        if self.forward_tcq:
            quant, points = self._forward_tcq_quantize(exact, z / step32)
        else:
            quant = self._quantize(exact, z=z, step32=step32)
        ok = coords.float().abs().amax() <= self.cfg["value_limit"]
        body = self._encode_body(frame, quant, exact, extra, coords, ok, "forward", step32, torch.zeros_like(step32))
        if self.forward_tcq:
            body["codes"] = points               # the synthesis and the covariance take the points, the coder c
        return dict(exact=exact, extra=extra, prediction=prediction, residual=residual, body=body)

    def _device_gradient(self, frame: Tensor, gradient: Tensor, exact: Tensor, keys: Tensor) -> dict:
        y = gradient.float() @ self.gradient_basis.basis32
        rms32 = torch.linalg.vector_norm(y) / math.sqrt(y.numel())
        step32 = (rms32.to(torch.float64) * torch.exp(self.offset["gradient"] * math.log(2.0))).to(torch.float32)
        quant = self._quantize(exact, z=y, step32=step32, keys_t=keys) if self.gpu else \
            self._quantize(exact, z=y, step32=step32, keys=tuple(int(k) for k in keys))
        ok = torch.isfinite(rms32) & (rms32 > 0)
        body = self._encode_body(frame, quant, exact, None, gradient, ok, "gradient", step32, rms32)
        return dict(body=body, rms32=rms32)

    def _run_device(self, leg: str, flat: Tensor, **inputs) -> dict:
        """The sender's device work of the reference path (eager)."""
        function = self._device_forward if leg == "forward" else self._device_gradient
        return function(flat, **{k: (v.to(self.device) if k == "keys" and self.gpu else v) for k, v in inputs.items()})

    # ----- coded body (both legs, sender) -----

    def _encode_body(self, flat: Tensor, quant: dict, exact: Tensor, extra, source: Tensor, ok: Tensor, leg: str,
                     step32: Tensor, rms32: Tensor) -> dict:
        """Symbols, tables, stream and the sections of a coded frame, all on the device (no host value: capturable
        in a graph); `info` holds what the one host synchronization reads (_encode_host)."""
        c = quant["c"]
        rows, width = c.shape
        alphabet, precision = self.alphabet[leg], self.cfg["precision"]
        capacity = flat.numel() - _TRASH_BYTES
        cap = self.cfg["max_exact_rows"]
        lo, slots, q, counts, n_escapes, codes = self._symbols(quant, exact, alphabet)
        freq = _quantize_counts_fast(counts, precision)
        coder = ENTROPY_CODER
        tab = coder.tables(freq, precision, False)
        room = (capacity - _HEADER_BYTES) // 4 * 4
        _, stream = coder.encode(q, ("col", self.columns), tab, flat[_HEADER_BYTES:_HEADER_BYTES + room])
        stream = stream.to(torch.int64)
        n_table = slots.to(torch.int64).sum()
        n_extra = extra.sum() if extra is not None else torch.zeros((), dtype=torch.int64, device=c.device)
        n_exact = exact.sum()
        t0, f0, o0, x0, e0 = self._sections(stream, n_table, n_extra, n_exact, rows, xp=torch)
        flat16 = flat.view(torch.int16)
        trash16 = (flat.numel() - _TRASH_BYTES) // 2
        arange_k = torch.arange(width, device=c.device)
        flat16.index_put_((torch.div(t0, 2, rounding_mode="floor") + arange_k,), lo.to(torch.int16))
        flat.index_put_((t0 + 2 * width + arange_k,), (slots - 1).to(torch.uint8))
        inside = torch.arange(alphabet, device=c.device)[None, :] < slots[:, None]
        rank = torch.cumsum(inside.view(-1), 0) - 1
        destination = torch.where(inside.view(-1), torch.div(f0, 2, rounding_mode="floor") + rank,
                                  torch.full_like(rank, trash16))
        flat16.index_put_((destination,), _as_int16(freq.view(-1)))
        arange_cap = torch.arange(cap, device=c.device)
        if extra is not None:
            positions = self._order(extra)[:cap]
            valid = arange_cap[:positions.numel()] < n_extra
            if rows <= 65536:
                destination = torch.where(valid, torch.div(o0, 2, rounding_mode="floor") + arange_cap[:positions.numel()],
                                          torch.full_like(positions, trash16))
                flat16.index_put_((destination,), _as_int16(positions))
            else:
                destination = torch.where(valid, torch.div(o0, 4, rounding_mode="floor") + arange_cap[:positions.numel()],
                                          torch.full_like(positions, (flat.numel() - _TRASH_BYTES) // 4))
                flat.view(torch.int32).index_put_((destination,), positions.to(torch.int32))
        order = self._order(exact)
        exact_rows = order[:cap]
        valid = (arange_cap[:exact_rows.numel()] < n_exact)[:, None]
        element = torch.div(x0, 2, rounding_mode="floor") + arange_cap[:exact_rows.numel(), None] * width + arange_k[None, :]
        destination = torch.where(valid, element, torch.full_like(element, trash16))
        flat.view(torch.bfloat16).index_put_((destination.view(-1),), source[exact_rows].reshape(-1))
        valid = (ok & quant["ok"] & (stream <= room) & (n_exact <= cap) & (n_exact < rows)
                 & (n_escapes <= self.cfg["max_escapes"]) & (e0 + 8 * n_escapes <= capacity))
        floats = torch.stack([step32.to(torch.float32), rms32.to(torch.float32)]).view(torch.int32).to(torch.int64)
        info = torch.cat([torch.stack([e0, valid.to(torch.int64), n_escapes, n_exact, n_extra, stream, n_table]), floats])
        return dict(c=c, codes=codes, lo=lo, counts=counts, order=order, info=info)

    @staticmethod
    def _encode_host(body: dict) -> dict:
        """The one host synchronization of an encode: frame length, validity, counts, step and RMS (host floats)."""
        _eigh_in_wait()
        info = body["info"].cpu()
        e0, valid, n_escapes, n_exact, n_extra, stream, n_table = (int(v) for v in info[:7])
        step_host, rms_host = info[7:].to(torch.int32).view(torch.float32).tolist()
        return dict(body, e0=e0, valid=bool(valid), n_escapes=n_escapes, n_exact=n_exact, n_extra=n_extra, stream=stream,
                    n_table=n_table, step32=step_host, rms32=rms_host)

    @staticmethod
    def _copy_frame(flat: Tensor, body: dict) -> None:
        """A replayed graph builds the frame in its static buffer: copy the stream and the sections into the
        container (the header and escapes are written into the container directly)."""
        if body.get("frame") is not None:
            flat[_HEADER_BYTES:body["e0"]].copy_(body["frame"][_HEADER_BYTES:body["e0"]])

    def _escape_list(self, body: dict, exact: Tensor, alphabet: int):
        """Flat positions and values of the escaped codes (only when there are some: a host synchronization)."""
        shifted = body["c"] - body["lo"]
        escape = ((shifted < 0) | (shifted >= alphabet)) & (~exact)[:, None]
        index = torch.nonzero(escape.reshape(-1)).squeeze(1)
        return index, body["c"].reshape(-1)[index]

    def _write_header(self, flat: Tensor, leg: str, mode: int, flags: int, step: int, microbatch: int, seq: int,
                      n_exact: int, n_extra: int, n_table: int, n_escapes: int, stream: int, step32: float = 0.0,
                      rms32: float = 0.0, checksum: Tensor = None, coder_word: int = None, word13: int = 0,
                      word14: int = 0) -> None:
        """The 64-byte header from host values through a pinned staging buffer (reused safely: every encode
        synchronizes before it writes the next header). coder_word: A | P << 16 | quantizer << 24 (TCQ: 1)."""
        words = self.header_staging[leg]
        if coder_word is None:
            coder_word = self.alphabet[leg] | (self.cfg["precision"] << 16)
        packed = struct.pack("<4i2f10i", _MAGIC | (mode << 16) | (flags << 24), step, microbatch, seq, step32, rms32,
                             n_exact, n_extra, coder_word, n_table, n_escapes, stream, 0, word13, word14, 0)
        ctypes.memmove(words.data_ptr(), packed, _HEADER_BYTES)
        flat32 = flat.view(torch.int32)
        flat32[:16].copy_(words, non_blocking=flat.device.type == "cuda")
        if checksum is not None:
            flat32[12] = checksum

    def _write_escapes(self, flat: Tensor, body: dict, exact: Tensor, alphabet: int):
        e0, n = body["e0"], body["n_escapes"]
        if not n:
            return e0, None
        index, values = self._escape_list(body, exact, alphabet)
        _put_bytes(flat, e0, index.to(torch.int32))
        _put_bytes(flat, e0 + 4 * n, values.to(torch.int32))
        return e0 + 8 * n, (index, values)

    # ----- coded body (both legs, receiver) -----

    def _decode_body(self, flat: Tensor, header: dict, rows: int, leg: str):
        width = self.width
        alphabet, precision = header["alphabet"], header["precision"]
        assert (alphabet, precision) == (self.alphabet[leg], self.cfg["precision"]), "coder settings differ"
        t0, f0, o0, x0, e0 = self._sections(header["stream"], header["n_table"], header["n_extra"], header["n_exact"], rows)
        lo = flat[t0:t0 + 2 * width].view(torch.int16).to(torch.int32)
        slots = flat[t0 + 2 * width:t0 + 3 * width].to(torch.int32) + 1
        inside = torch.arange(alphabet, device=flat.device)[None, :] < slots[:, None]
        values = _from_u16(flat[f0:f0 + 2 * header["n_table"]].view(torch.int16)).to(torch.int32)
        rank = (torch.cumsum(inside.view(-1), 0) - 1).clamp(0, max(header["n_table"] - 1, 0))
        freq = torch.where(inside.view(-1), values[rank], torch.ones_like(rank, dtype=torch.int32)).view(width, alphabet)
        coder = ENTROPY_CODER
        tab = coder.tables(freq, precision, True)
        q = coder.decode(flat[_HEADER_BYTES:], (rows, width), ("col", self.columns), tab)
        n = header["n_escapes"]
        escapes = None
        if n:
            escapes = (flat[e0:e0 + 4 * n].view(torch.int32).to(torch.int64),
                       flat[e0 + 4 * n:e0 + 8 * n].view(torch.int32))
        n_exact = header["n_exact"]
        exact_values = flat[x0:x0 + 2 * n_exact * width].view(torch.bfloat16).view(n_exact, width)
        return q, lo, escapes, exact_values, o0

    # ----- forward leg -----

    def _forward_finish(self, codes: Tensor, step32: float, prediction, exact_rows: Tensor, exact_values: Tensor,
                        tokens: Tensor, training: bool, key, exact: Tensor) -> Tensor:
        """Decoded coordinates of a coded forward message and, for a training message, the state update; both ends
        call this with bit-identical inputs (codes: float64 integer codes, exact rows 0; step32: the frame's step)."""
        if training and self.exact_cov and exact_rows.numel():
            codes = codes.clone()
            row_codes = (_exact_row_points if self.forward_tcq else _exact_row_codes)(
                exact_values, self.forward_basis.basis, step32)
            codes[exact_rows] = row_codes.clamp(-_CODE_LIMIT + 1, _CODE_LIMIT - 1).to(torch.float64)
        decoded = self._forward_epilogue(codes, step32, prediction, exact_rows, exact_values, tokens,
                                         observe=training)
        if training:
            self.forward_basis.observe(codes, step32)
            self.pending[key] = exact
            self.forward_seq += 1
        return decoded

    def forward_encode(self, t: Tensor, flat: Tensor, message: dict) -> int:
        step, microbatch = int(message["step"]), int(message["microbatch"])
        if message.get("bypass") or step < 0 or t.device.type == "meta":
            return _put_bytes(flat, 0, t.detach().to(torch.bfloat16))
        training = bool(message.get("training"))
        width = t.shape[-1]
        coords = t.detach().reshape(-1, width).to(torch.bfloat16).contiguous()
        rows = coords.size(0)
        tokens = message["tokens"].reshape(-1).to(coords.device)
        assert tokens.numel() == rows, "the message's token ids do not match its rows"
        self._ensure(width, coords.device)
        self._advance_forward(step)
        if self.fast:
            return self._fast_forward_encode(t, coords, tokens, flat, step, microbatch, training)
        key, seq = (step, microbatch), self.forward_seq
        flags = int(training) | (2 if self.cfg["checksum"] else 0)
        checksum = self._checksum_tensor("forward") if self.cfg["checksum"] else None
        twin_bits = None
        if not self.twin_rate:
            device = self._run_device("forward", flat, coords=coords, tokens=tokens)
            exact, extra, prediction, residual = device["exact"], device["extra"], device["prediction"], device["residual"]
            body = self._encode_host(device["body"])
        else:
            exact, extra = self._exact_masks(coords, tokens)
            prediction, residual, power = self._predict(tokens, exact, coords)
            z = residual @ self.forward_basis.basis32
            rms = float(z.square().mean().sqrt().clamp_min(1e-30))
            if self.forward_tcq:
                # the secant search on every row (the reference codes the exact tokens too, for its statistics)
                qstep, points, twin_bits = twin_tcq_step_search(z, self.forward_bits, self.forward_basis.warm, rms)
                quant, points = self._forward_tcq_codes(exact, points, torch.isfinite(z).all())
            else:
                target = self.forward_bits * z.numel()
                entropy = (lambda s: 0.0) if float(z.abs().max()) == 0.0 else _SortedEntropy(z)
                qstep = twin_step_search(entropy, target, self.forward_basis.warm, rms)
                twin_bits = entropy(qstep)
                quant = self._quantize(exact, codes=torch.round(z / qstep))
            if training:
                self.forward_basis.warm = qstep
            step32 = torch.tensor(_float32(qstep), dtype=torch.float32, device=z.device)
            ok = coords.float().abs().amax() <= self.cfg["value_limit"]
            body = self._encode_host(self._encode_body(flat, quant, exact, extra, coords, ok, "forward", step32,
                                                       torch.zeros_like(step32)))
            if self.forward_tcq:
                body["codes"] = points
        if not body["valid"]:
            # raw bf16, then the outlier positions; neither end updates its state from it
            end = _put_bytes(flat, _HEADER_BYTES, coords)
            positions = self._order(extra)[:body["n_extra"]]
            end = _put_bytes(flat, end, _as_int16(positions) if rows <= 65536 else positions.to(torch.int32))
            self._write_header(flat, "forward", _MODE_RAW, flags, step, microbatch, seq, body["n_exact"],
                               body["n_extra"], 0, 0, 0, checksum=checksum)
            if training:
                self.pending[key] = exact
                self.forward_seq += 1
            if self.cfg["keep_last"]:
                self.last_forward = coords.view(t.shape)
            self._stat("forward", messages=1, raw=1, bytes=end)
            return end
        self._copy_frame(flat, body)
        end, escapes = self._write_escapes(flat, body, exact, self.alphabet["forward"])
        self._write_header(flat, "forward", _MODE_CODED, flags, step, microbatch, seq, body["n_exact"], body["n_extra"],
                           body["n_table"], body["n_escapes"], body["stream"], step32=body["step32"], checksum=checksum,
                           coder_word=self._forward_coder_word())
        if training or self.cfg["keep_last"]:
            exact_rows = body["order"][:body["n_exact"]]
            decoded = self._forward_finish(body["codes"], body["step32"], prediction, exact_rows, coords[exact_rows],
                                           tokens, training, key, exact.clone())
            if self.cfg["keep_last"]:
                self.last_forward = decoded.view(t.shape)
            if training and self.ste == "scale":
                # the decoded residual of _forward_epilogue (the same expression, the same bits)
                integer = body["codes"] @ self.forward_basis.fixed.t()
                decoded_residual = (integer * (body["step32"] * 2.0 ** -_BASIS_FRAC)).to(torch.float32).to(torch.bfloat16)
                self.ste_store[key] = (residual.to(torch.bfloat16), decoded_residual, self.pending[key])
        bits = _realized_bits(body["counts"], rows)
        if training:
            self.entropy_bits["forward"] += bits
            if not self.twin_rate:
                target = self.forward_bits * rows * width
                offset = self.offset["forward"] + self.cfg["controller_gain"] * (bits - target) / (rows * width)
                self.offset["forward"].copy_(offset.clamp(-8.0, 8.0))
        self._stat("forward", messages=1, coded=1, coordinates=float(rows * width), bytes=end,
                   stream_bytes=body["stream"], header_bytes=_HEADER_BYTES, exact_bytes=2 * body["n_exact"] * width,
                   table_bytes=3 * width + 2 * body["n_table"], outlier_bytes=2 * body["n_extra"],
                   escape_bytes=8 * body["n_escapes"], exact_tokens=body["n_exact"], escapes=body["n_escapes"],
                   twin_bits=twin_bits or 0.0)
        return end

    def forward_decode(self, flat: Tensor, shape, message: dict) -> Tensor:
        step, microbatch = int(message["step"]), int(message["microbatch"])
        width = shape[-1]
        rows = math.prod(shape[:-1])
        if message.get("bypass") or step < 0 or flat.device.type == "meta":
            return flat[:2 * rows * width].view(torch.bfloat16).view(tuple(shape)).clone()
        training = bool(message.get("training"))
        tokens = message["tokens"].reshape(-1).to(flat.device)
        self._ensure(width, flat.device)
        self._advance_forward(step)
        header = _parse_header(flat)                                  # the one host synchronization
        self._check(header, message, "forward", training)
        key = (step, microbatch)
        if header["mode"] == _MODE_CODED:
            assert header["quantizer"] == int(self.forward_tcq), "forward quantizer settings differ (scalar / tcq)"
        if self.fast and header["mode"] == _MODE_CODED:
            assert (header["alphabet"], header["precision"]) == (self.alphabet["forward"], self.cfg["precision"]), \
                "coder settings differ"
            return self._fast_forward_decode(flat, shape, header, tokens, training, key)
        n_extra = header["n_extra"]
        if header["mode"] == _MODE_RAW:
            o0 = _HEADER_BYTES + 2 * rows * width
            values = flat[_HEADER_BYTES:o0].view(torch.bfloat16).view(tuple(shape)).clone()
        else:
            q, lo, escapes, exact_values, o0 = self._decode_body(flat, header, rows, "forward")
        if rows <= 65536:
            extra_rows = _from_u16(flat[o0:o0 + 2 * n_extra].view(torch.int16))
        else:
            extra_rows = flat[o0:o0 + 4 * n_extra].view(torch.int32).to(torch.int64)
        exact = self._token_mask(tokens)
        exact.index_fill_(0, extra_rows, True)
        if header["mode"] == _MODE_RAW:
            if training:
                self.pending[key] = exact
                self.forward_seq += 1
            return values
        codes = self._codes_from_symbols(q, lo, exact)
        if escapes is not None:
            codes.view(-1)[escapes[0]] = escapes[1].to(torch.float64)
        if self.forward_tcq:
            codes = self._forward_tcq_walk(codes, exact)
        exact_rows = self._order(exact)[:header["n_exact"]]
        prediction = self._predict(tokens, exact)[0]
        decoded = self._forward_finish(codes, header["qstep"], prediction, exact_rows, exact_values, tokens, training,
                                       key, exact)
        if self.cfg["keep_last"]:
            self.last_forward = decoded.view(tuple(shape))
        return decoded.view(tuple(shape))

    # ----- gradient leg -----

    def _exact_mask_for_gradient(self, message: dict, rows: int, training: bool, device) -> Tensor:
        key = (int(message["step"]), int(message["microbatch"]))
        if training:
            assert key in self.pending, f"boundary {self.boundary}: gradient of step {key[0]} microbatch {key[1]} without its forward message"
            return self.pending.pop(key)
        # gradient messages only exist in training; this keeps an untrained call (tests) well defined
        return self._token_mask(message["tokens"].reshape(-1).to(device))

    def _gradient_state(self, high: Tensor, low: Tensor, step32: float, rms32: float, exact_rows: Tensor,
                        exact_values: Tensor, keys, escapes) -> None:
        """State update of a coded gradient message from the covariance limbs; both ends call this with bit-identical
        inputs (escaped symbols and, with exact_in_covariance, the exact rows' recomputed symbols patched in)."""
        rows, width = high.shape
        patches = []
        if escapes is not None:
            patches.append((escapes[0], escapes[1].to(torch.int64)))
        if self.exact_cov and exact_rows.numel():
            k_rows = dither_integers(rows, width, keys, high.device)[exact_rows]
            symbols = _exact_row_codes(exact_values, self.gradient_basis.basis32, step32, dither_values(k_rows))
            index = (exact_rows[:, None] * width + torch.arange(width, device=high.device)[None, :]).reshape(-1)
            patches.append((index, symbols.reshape(-1)))
        for index, symbols in patches:
            k = _lowbias32(_lowbias32(index ^ keys[0]) ^ keys[1]) >> 8
            w = symbols.clamp(-_SYMBOL_LIMIT, _SYMBOL_LIMIT) * (1 << 24) - (k - (1 << 23))
            high.view(-1)[index] = (w >> 18).to(torch.float64)
            low.view(-1)[index] = (w & ((1 << 18) - 1)).to(torch.float64)
        scale = (step32 / rms32) ** 2 / rows * 2.0 ** -48
        hh, hl, ll = _gram_f64(high, high), _gram_f64(high, low), _gram_f64(low, low)
        update = (hh * 2.0 ** 36 + (hl + hl.t()) * 2.0 ** 18 + ll) * scale
        basis = self.gradient_basis
        basis.cov.mul_(self.cfg["gradient_keep"])
        update.mul_(self.cfg["gradient_add"])
        basis.cov.add_(update)
        basis.updates += 1
        self.gradient_seq += 1

    def gradient_encode(self, g: Tensor, flat: Tensor, message: dict) -> int:
        step, microbatch = int(message["step"]), int(message["microbatch"])
        if message.get("bypass") or step < 0 or g.device.type == "meta":
            return _put_bytes(flat, 0, g.detach().to(torch.bfloat16))
        training = bool(message.get("training"))
        width = g.shape[-1]
        gradient = g.detach().reshape(-1, width).to(torch.bfloat16).contiguous()
        rows = gradient.size(0)
        self._ensure(width, gradient.device)
        self._advance_gradient(step)
        exact = self._exact_mask_for_gradient(message, rows, training, gradient.device)
        if self.tcq:
            fast = self.fast and _tcq_lanes(rows, self.cfg["tcq_rows_per_lane"]) is not None
            encode = self._tcq_fast_encode if fast else self._tcq_gradient_encode
            return encode(g, gradient, flat, step, microbatch, training, exact)
        if self.fast:
            return self._fast_gradient_encode(g, gradient, flat, step, microbatch, training, exact)
        seq = self.gradient_seq
        flags = int(training) | (2 if self.cfg["checksum"] else 0)
        checksum = self._checksum_tensor("gradient") if self.cfg["checksum"] else None
        basis = self.gradient_basis
        keys = dither_keys(self.boundary, step, microbatch)
        twin_bits = None
        if self.twin_rate:
            y = gradient.float() @ basis.basis32
            rms32 = y.square().mean().sqrt()
            rms = float(rms32)
            noise = dither_values(dither_integers(rows, width, keys, gradient.device))
            qstep = rms
            if rms > 0.0 and math.isfinite(rms):
                for attempt in range(4):              # the reference implementation's GradientECSQ.code (histogram model)
                    qstep = rms * 2.0 ** basis.offset
                    symbols = torch.round(y / qstep + noise)
                    if not training:
                        break
                    twin_bits = twin_gradient_bits(symbols)
                    error = twin_bits / width - basis.target
                    # one bit per value too many: the step should double; correct fully while far off, else halfway
                    if abs(error) <= 0.1 or attempt == 3:
                        basis.offset = min(8.0, max(-8.0, basis.offset + 0.5 * error))
                        break
                    basis.offset = min(8.0, max(-8.0, basis.offset + error))
            else:
                symbols = torch.full_like(y, float("nan"))
            step32 = torch.tensor(_float32(qstep), dtype=torch.float32, device=y.device)
            quant = self._quantize(exact, codes=symbols)
            ok = torch.isfinite(rms32) & (rms32 > 0)
            body = self._encode_host(self._encode_body(flat, quant, exact, None, gradient, ok, "gradient", step32,
                                                       rms32))
        else:
            device = self._run_device("gradient", flat, gradient=gradient, exact=exact,
                                      keys=torch.tensor(keys, dtype=torch.int64))
            body = self._encode_host(device["body"])
            rms32 = device["rms32"]
        if not body["valid"]:
            # all-zero gradients (step 0, zero LM head) as a flag, anything else uncodable as raw bf16
            zero = bool(float(rms32) == 0.0 and float(gradient.abs().max()) == 0.0)
            mode = _MODE_ZERO if zero else _MODE_RAW
            end = _HEADER_BYTES if zero else _put_bytes(flat, _HEADER_BYTES, gradient)
            self._write_header(flat, "gradient", mode, flags, step, microbatch, seq, body["n_exact"], 0, 0, 0, 0,
                               checksum=checksum)
            if training:
                self.gradient_seq += 1
            if self.cfg["keep_last"]:
                self.last_gradient = (torch.zeros_like(gradient) if zero else gradient).view(g.shape)
            self._stat("gradient", messages=1, raw=float(not zero), zero=float(zero), bytes=end)
            return end
        self._copy_frame(flat, body)
        end, escapes = self._write_escapes(flat, body, exact, self.alphabet["gradient"])
        self._write_header(flat, "gradient", _MODE_CODED, flags, step, microbatch, seq, body["n_exact"], 0,
                           body["n_table"], body["n_escapes"], body["stream"], step32=body["step32"],
                           rms32=body["rms32"], checksum=checksum)
        exact_rows = body["order"][:body["n_exact"]]
        if training:
            _, high, low = self._gradient_limbs(body["c"], None, exact, keys, body["step32"], rebuild=False)
            self._gradient_state(high, low, body["step32"], body["rms32"], exact_rows, gradient[exact_rows], keys,
                                 escapes)
        if self.cfg["keep_last"]:
            rebuilt, _, _ = self._gradient_limbs(body["c"], None, exact, keys, body["step32"], rebuild=True)
            if escapes is not None:                       # (no escaped symbol is clamped in c, nothing to patch)
                pass
            decoded = (rebuilt @ basis.basis32.t()).to(torch.bfloat16)
            decoded[exact_rows] = gradient[exact_rows]
            self.last_gradient = decoded.view(g.shape)
        bits = _realized_bits(body["counts"], rows)
        if training:
            self.entropy_bits["gradient"] += bits
            if not self.twin_rate:
                target = self.gradient_bits * rows * width
                offset = self.offset["gradient"] + self.cfg["controller_gain"] * (bits - target) / (rows * width)
                self.offset["gradient"].copy_(offset.clamp(-8.0, 8.0))
        self._stat("gradient", messages=1, coded=1, coordinates=float(rows * width), bytes=end,
                   stream_bytes=body["stream"], header_bytes=_HEADER_BYTES, exact_bytes=2 * body["n_exact"] * width,
                   table_bytes=3 * width + 2 * body["n_table"], escape_bytes=8 * body["n_escapes"],
                   exact_tokens=body["n_exact"], escapes=body["n_escapes"], twin_bits=twin_bits or 0.0)
        return end

    def gradient_decode(self, flat: Tensor, shape, message: dict) -> Tensor:
        step, microbatch = int(message["step"]), int(message["microbatch"])
        width = shape[-1]
        rows = math.prod(shape[:-1])
        if message.get("bypass") or step < 0 or flat.device.type == "meta":
            return flat[:2 * rows * width].view(torch.bfloat16).view(tuple(shape)).clone()
        decoded = self._gradient_decode(flat, shape, message, step, microbatch, width, rows)
        entry = self.ste_store.pop((step, microbatch), None) if message.get("training") else None
        if entry is not None:                     # forward_ste="scale": this end sent the forward message
            decoded = self._scale_ste(decoded, *entry)
        return decoded

    def _scale_ste(self, g: Tensor, r: Tensor, dr: Tensor, exact: Tensor) -> Tensor:
        """The scale-aware gradient for the forward sender's output (forward_ste="scale"): with the
        message's quantizer step s proportional to the RMS of its codec input r, the decoded value r + s(r) nu has the
        Jacobian I + n (ds/dr)^T / s with n = decoded residual - r and ds/dr = s r / |r|^2, so the decoded gradient g
        becomes g + r <n, g> / |r|^2 (sums over the message's other rows; exact rows keep g). float32 sums, bf16 out."""
        rows, width = r.shape
        g2 = g.reshape(rows, width)
        if self.gpu and g2.is_cuda:
            exact8 = exact.to(torch.uint8)
            parts = torch.empty(_triton.cdiv(rows, self.BLOCK_R), 2, dtype=torch.float32, device=g2.device)
            self._launch(_bc_ste_sums_kernel, rows, g2.view(torch.int16), r.view(torch.int16), dr.view(torch.int16),
                         exact8, parts, rows, width)
            sums = parts.sum(0)
            c = (sums[0] / sums[1].clamp_min(1e-30)).reshape(1)
            out = torch.empty_like(g2)
            self._launch(_bc_ste_apply_kernel, rows, g2.view(torch.int16), r.view(torch.int16), exact8, c,
                         out.view(torch.int16), rows, width, enable_fp_fusion=False)
            return out.view(g.shape)
        keep = (~exact.bool())[:, None]
        g32 = g2.float()
        x = torch.where(keep, r.float(), 0.0)
        n = torch.where(keep, dr.float() - r.float(), 0.0)
        corrected = g32 + x * ((n * g32).sum() / x.square().sum().clamp_min(1e-30))
        return torch.where(keep, corrected, g32).to(g.dtype).view(g.shape)

    def _gradient_decode(self, flat: Tensor, shape, message: dict, step: int, microbatch: int, width: int,
                         rows: int) -> Tensor:
        """The decoded gradient (both paths, every frame mode) and this end's state update."""
        training = bool(message.get("training"))
        self._ensure(width, flat.device)
        self._advance_gradient(step)
        header = _parse_header(flat)                                  # the one host synchronization
        self._check(header, message, "gradient", training)
        exact = self._exact_mask_for_gradient(message, rows, training, flat.device)
        if header["mode"] != _MODE_CODED:
            if training:
                self.gradient_seq += 1
            if header["mode"] == _MODE_ZERO:
                return torch.zeros(tuple(shape), dtype=torch.bfloat16, device=flat.device)
            return flat[_HEADER_BYTES:_HEADER_BYTES + 2 * rows * width].view(torch.bfloat16).view(tuple(shape)).clone()
        if self.tcq:
            decode = self._tcq_fast_decode if self.fast else self._tcq_gradient_decode
            return decode(flat, shape, header, exact, training, step, microbatch)
        if self.fast:
            assert (header["alphabet"], header["precision"]) == (self.alphabet["gradient"], self.cfg["precision"]), \
                "coder settings differ"
            return self._fast_gradient_decode(flat, shape, header, exact, training, step, microbatch)
        q, lo, escapes, exact_values, _ = self._decode_body(flat, header, rows, "gradient")
        exact_rows = self._order(exact)[:header["n_exact"]]
        step32, rms32 = header["qstep"], header["rms"]
        keys = dither_keys(self.boundary, step, microbatch)
        rebuilt, high, low = self._gradient_limbs(q, lo, exact, keys, step32, rebuild=True)
        if escapes is not None:
            index, values = escapes
            k = _lowbias32(_lowbias32(index ^ keys[0]) ^ keys[1]) >> 8
            rebuilt.view(-1)[index] = (values.to(torch.float32) - dither_values(k)) * step32
        # the reference implementation's decode: (symbols - dither) * step in the basis, back to the coordinates; exact tokens in bf16
        decoded = (rebuilt @ self.gradient_basis.basis32.t()).to(torch.bfloat16)
        decoded[exact_rows] = exact_values
        if training:
            self._gradient_state(high, low, step32, rms32, exact_rows, exact_values, keys, escapes)
        if self.cfg["keep_last"]:
            self.last_gradient = decoded.view(tuple(shape))
        return decoded.view(tuple(shape))


    # ----- fast path (GPU with Triton, controller rate control, exact tokens out of the covariances) -----
    # Each operation is one device program on static buffers (captured in a graph after the first message and
    # replayed) plus a few launches on the host side. The rANS kernels occupy a small part of the GPU, so the work
    # that does not feed them runs beside them on a second stream (a parallel branch of the graph). The programs
    # leave the shared state alone, except the sender's table update, which is undone (exactly: integers) if its
    # frame turns out uncodable; everything else is updated afterwards by small kernels with host scalars, the same
    # at both ends. The arithmetic of every shared-state value is that of the reference path above.

    def _workspace(self, name: str, rows: int, container: int) -> dict:
        key = (name, rows, container)
        ws = self.workspaces.get(key)
        if ws is None:
            dev, width = self.device, self.width
            ws = dict(name=name, rows=rows)
            if name.startswith("send"):
                ws["frame"] = torch.zeros(container, dtype=torch.uint8, device=dev)
                ws["source"] = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
            else:
                ws["payload"] = torch.zeros(container, dtype=torch.uint8, device=dev)
            if name.endswith("forward"):
                ws["tokens"] = torch.empty(rows, dtype=torch.int32, device=dev)
            else:
                ws["exact"] = torch.empty(rows, dtype=torch.uint8, device=dev)
            ws["small"] = torch.zeros(4, dtype=torch.int64, device=dev)       # dither keys, training flag
            ws["small_host"] = torch.zeros(4, dtype=torch.int64, pin_memory=True)
            if name.endswith("tcq"):                 # the level stream (sender: encoded, receiver: to decode)
                lay = _rans_layout(rows, _tcq_level_lanes(rows))
                size = _align(lay.data_off + 2 * lay.L * lay.T + 16, 16) + 2 * _TCQ_LEVEL_ALPHABET
                ws["levels"] = torch.zeros(size, dtype=torch.uint8, device=dev)
            self.workspaces[key] = ws
        return ws

    @staticmethod
    def _set_small(ws: dict, key0: int, key1: int, training: bool) -> None:
        """The message's dither keys and training flag into the program's device buffer through pinned memory (no
        synchronization; the previous copy is done: every operation synchronizes before its next one writes it)."""
        ctypes.memmove(ws["small_host"].data_ptr(), struct.pack("<qqqq", key0, key1, int(training), 0), 32)
        ws["small"].copy_(ws["small_host"], non_blocking=True)

    def _run_program(self, ws: dict, program) -> dict:
        """Run a device program on its static buffers: eagerly for the first message (compilations), then from a
        graph captured at the second message (after a warm-up run on a side stream, which leaves the table alone)
        and replayed."""
        if not self.cfg["graphs"]:
            return program(ws, warmup=False)
        graph = ws.get("graph")
        if graph is None:
            ws["runs"] = ws.get("runs", 0) + 1
            if ws["runs"] < 2:
                return program(ws, warmup=False)
            # warm-up on a side stream, then capture on it (CUDAGraph's own calls: torch.cuda.graph would also
            # synchronize the device, collect garbage and empty the allocator's cache, mid-training)
            stream = torch.cuda.current_stream(self.device)
            side = torch.cuda.Stream(self.device)
            side.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                program(ws, warmup=True)
                graph.capture_begin(capture_error_mode="thread_local")              # records, runs nothing
                try:
                    ws["outputs"] = program(ws, warmup=False)
                finally:
                    graph.capture_end()
            stream.wait_stream(side)
            ws["graph"] = graph
        graph.replay()
        return ws["outputs"]

    def _fork(self):
        """Enter the second stream after everything queued so far (a parallel branch inside a captured graph)."""
        if self.side_stream is None:
            return contextlib.nullcontext()
        self.side_stream.wait_stream(torch.cuda.current_stream(self.device))
        return torch.cuda.stream(self.side_stream)

    def _join(self) -> None:
        if self.side_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.side_stream)

    @staticmethod
    def _sync_info(info: Tensor) -> list:
        """The sender's one host synchronization: its program's info vector (frame length, validity, counts, step
        and RMS bits). While the GPU works, a pending eigendecomposition runs (_eigh_in_wait)."""
        _eigh_in_wait()
        return info.tolist()

    def _accumulators(self, width: int, alphabet: int) -> dict:
        dev = self.device
        return dict(step=torch.empty(1, dtype=torch.float32, device=dev), rms=torch.empty(1, dtype=torch.float32, device=dev),
                    ok=torch.empty(1, dtype=torch.int32, device=dev), low=torch.empty(width, dtype=torch.int32, device=dev),
                    high=torch.empty(width, dtype=torch.int32, device=dev),
                    total=torch.empty(width, dtype=torch.int64, device=dev),
                    flags=torch.empty(2, dtype=torch.int32, device=dev),
                    hist=torch.empty(width * alphabet, dtype=torch.int32, device=dev),
                    escapes=torch.empty(1, dtype=torch.int32, device=dev))

    def _compact(self, exact: Tensor, extra) -> dict:
        rows, dev, cap = exact.numel(), exact.device, self.cfg["max_exact_rows"]
        out = dict(rows_exact=torch.empty(cap, dtype=torch.int32, device=dev),
                   rows_extra=torch.empty(cap, dtype=torch.int32, device=dev) if extra is not None else None,
                   rowmap=torch.empty(rows, dtype=torch.int32, device=dev),
                   totals=torch.empty(2, dtype=torch.int32, device=dev))
        _bc_compact_kernel[(_triton.cdiv(rows, 1024),)](
            exact, extra if extra is not None else exact, out["rows_exact"],
            out["rows_extra"] if extra is not None else out["rows_exact"], out["rowmap"], out["totals"], rows, cap,
            HAS_EXTRA=extra is not None, BLOCK=1024)
        return out

    def _send_symbols(self, c: Tensor, exact: Tensor, acc: dict, leg: str, codes: bool) -> dict:
        """Sender, after the quantization: each direction's window, the coder symbols, their histograms, the escape
        counts and (codes) the codes as float64."""
        rows, width = c.shape
        dev = c.device
        out = dict(lo=torch.empty(width, dtype=torch.int32, device=dev),
                   slots=torch.empty(width, dtype=torch.int32, device=dev),
                   q=torch.empty(rows, width, dtype=torch.uint8, device=dev),
                   codes=torch.empty(rows, width, dtype=torch.float64, device=dev) if codes else None,
                   escape_counts=torch.empty(_triton.cdiv(rows, self.BLOCK_R), dtype=torch.int32, device=dev))
        self._launch(_bc_symbols_fast_kernel, rows, c, acc["low"], acc["high"], acc["total"], exact, out["lo"],
                     out["slots"], out["q"], acc["hist"], acc["escapes"], out["escape_counts"],
                     out["codes"] if codes else c, rows, width, ALPHABET=self.alphabet[leg], CODES=codes)
        return out

    def _send_stream(self, ws: dict, sym: dict, acc: dict, leg: str) -> dict:
        """Sender: the coder tables from the histograms and the entropy-coded stream into the static frame."""
        frame, q = ws["frame"], sym["q"]
        rows, width = q.shape
        dev = q.device
        alphabet, precision = self.alphabet[leg], self.cfg["precision"]
        room = (frame.numel() - _TRASH_BYTES - _HEADER_BYTES) // 4 * 4
        coder = ENTROPY_CODER
        rans = isinstance(coder, RansCoder)
        freq = torch.empty(width, alphabet, dtype=torch.int32, device=dev)
        bits = torch.empty(width, dtype=torch.float64, device=dev)
        enc64 = torch.empty(width * alphabet, dtype=torch.int64, device=dev) if rans else bits
        _bc_tables_kernel[(width,)](acc["hist"], freq, enc64, bits, rows, PRECISION=precision, ALPHABET=alphabet,
                                    ENC=rans)
        if rans:
            tab = types.SimpleNamespace(C=width, A=alphabet, P=precision, M=1 << precision,
                                        tail=_tail_length(alphabet), enc64=enc64, device=dev)
        else:
            tab = coder.tables(freq, precision, False)
        _, stream = coder.encode(q, ("col", self.columns), tab, frame[_HEADER_BYTES:_HEADER_BYTES + room])
        return dict(freq=freq, bits=bits, stream=stream)

    def _send_sections(self, ws: dict, c: Tensor, exact: Tensor, extra, acc: dict, sym: dict, coded: dict,
                       lists: dict, leg: str) -> dict:
        """Sender: the frame's sections after the stream, its escape list, the info vector and the next offset."""
        frame, source = ws["frame"], ws["source"]
        rows, width = c.shape
        dev = c.device
        cap = self.cfg["max_exact_rows"]
        capacity = frame.numel() - _TRASH_BYTES
        room = (capacity - _HEADER_BYTES) // 4 * 4
        alphabet = self.alphabet[leg]
        info = torch.empty(9, dtype=torch.int64, device=dev)
        finfo = torch.empty(2, dtype=torch.float64, device=dev)
        target = (self.forward_bits if leg == "forward" else self.gradient_bits) * rows * width
        _bc_sections_kernel[(1 + _triton.cdiv(cap, 16),)](
            frame, frame.view(torch.int16), frame.view(torch.int32), sym["lo"], sym["slots"], coded["freq"],
            lists["totals"], acc["escapes"], lists["rows_extra"] if extra is not None else lists["rows_exact"],
            lists["rows_exact"], source.view(torch.int16), acc["ok"], acc["flags"], coded["stream"], acc["step"],
            acc["rms"], coded["bits"], self.offset[leg], info, finfo, rows, width, room, capacity, cap,
            self.cfg["max_escapes"], _f64_bits(self.cfg["controller_gain"]), _f64_bits(target),
            _f64_bits(rows * width), HAS_EXTRA=extra is not None, WIDE_POS=rows > 65536, ALPHABET=alphabet,
            BLOCK_K=self.block_k, RB=16, PB=256)
        self._launch(_bc_escape_list_kernel, rows, c, sym["lo"], exact, sym["escape_counts"], info,
                     frame.view(torch.int32), rows, width, self.cfg["max_escapes"], ALPHABET=alphabet)
        return dict(lists, c=c, lo=sym["lo"], info=info, finfo=finfo, step=acc["step"])

    def _program_send_forward(self, ws: dict, warmup: bool) -> dict:
        coords, tokens, small = ws["source"], ws["tokens"], ws["small"]
        rows, width = coords.shape
        dev = coords.device
        grid = _triton.cdiv(rows, self.BLOCK_R)
        alphabet = self.alphabet["forward"]
        coords16 = coords.view(torch.int16)
        tokx = torch.empty(rows, dtype=torch.uint8, device=dev)
        rms = torch.empty(rows, dtype=torch.float32, device=dev)
        bad = torch.empty(grid, dtype=torch.int32, device=dev)
        self._launch(_bc_rows_kernel, rows, coords16, tokens, tokx, rms, bad, rows, width,
                     float(self.cfg["value_limit"]), *self.token_args)
        outliers = self.cfg["exact_outliers"] > 0
        median = rms.median() if outliers else rms
        exact = torch.empty(rows, dtype=torch.uint8, device=dev)
        extra = torch.empty(rows, dtype=torch.uint8, device=dev)
        table = self.table
        prediction = torch.empty(rows, width, dtype=torch.bfloat16, device=dev) if table is not None else None
        power = torch.empty(grid, dtype=torch.float32, device=dev)
        count = torch.empty(grid, dtype=torch.int32, device=dev)
        self._launch(_bc_predict_fast_kernel, rows, coords16, tokens,
                     table.sums if table is not None else power, table.counts if table is not None else power,
                     tokx, rms, median, exact, extra,
                     prediction.view(torch.int16) if prediction is not None else power, power, power, count,
                     float(self.cfg["exact_outliers"]), rows, width, SENDER=True, OUTLIERS=outliers,
                     TABLE=table is not None, RESIDUAL=False)
        acc = self._accumulators(width, alphabet)
        _bc_finalize_kernel[(1,)](power, count, grid, bad, self.offset["forward"], acc["step"], acc["rms"], acc["ok"],
                                  acc["low"], acc["high"], acc["total"], acc["flags"], acc["hist"], acc["escapes"],
                                  width * alphabet, width, rows * width, GRADIENT=False, BLOCK=1024)
        c = torch.empty(rows, width, dtype=torch.int32, device=dev)
        pred16 = prediction.view(torch.int16) if prediction is not None else coords16
        if self.forward_tcq:
            # the projection as y^T [K, rows], the Viterbi points (no dither), then the codes c = floor(p / 2) with the
            # scalar quantizer's accumulators (the same windows, symbols, tables and stream downstream) and the points
            y = torch.empty(width, rows, dtype=torch.float32, device=dev)
            _bc_fwd_tcq_project_kernel[(_triton.cdiv(rows, 64),)](
                coords16, pred16, self.forward_basis.basis32, acc["step"], exact, y, acc["flags"], rows, width,
                HAS_PRED=prediction is not None, BLOCK_R=64, BLOCK_K=self.block_k, KC=16)
            points_t = _tcq_quantize_gpu(y, acc["step"], self.no_keys, block=256, unroll=4, dither=False)
            points = torch.empty(rows, width, dtype=torch.float64, device=dev)
            _bc_fwd_tcq_symbols_kernel[(_triton.cdiv(rows, self.tcq_block_r),)](
                points_t, exact, c, points, acc["low"], acc["high"], acc["total"], acc["flags"], rows, width,
                BLOCK_R=self.tcq_block_r, BLOCK_K=self.block_k, num_warps=4)
            sym = self._send_symbols(c, exact, acc, "forward", codes=False)
            sym["codes"] = points
        else:
            _bc_quantize_dot_kernel[(_triton.cdiv(rows, 64),)](
                coords16, pred16, self.forward_basis.basis32, acc["step"], exact, c, acc["low"], acc["high"],
                acc["total"], acc["flags"], self.no_keys, rows, width, HAS_PRED=prediction is not None, DITHER=False,
                BLOCK_R=64, BLOCK_K=self.block_k, KC=16)
            sym = self._send_symbols(c, exact, acc, "forward", codes=True)
        decoded = torch.empty(rows, width, dtype=torch.bfloat16, device=dev)
        ste = self.ste == "scale"
        ste_r = torch.empty(rows, width, dtype=torch.bfloat16, device=dev) if ste else None
        ste_dr = torch.empty(rows, width, dtype=torch.bfloat16, device=dev) if ste else None
        with self._fork():               # beside the stream: the lists, the Gram, and the sender's own decode
            lists = self._compact(exact, extra)
            parts = _gram_parts(sym["codes"], sym["codes"])
            # the table update needs its flag; the warm-up and capture runs must not touch the table
            flag = small[3:4] if warmup else small[2:3]
            _bc_self_decode_kernel[(_triton.cdiv(rows, 64),)](
                sym["codes"], self.forward_basis.fixed_t, acc["step"],
                prediction.view(torch.int16) if prediction is not None else coords16, exact, coords16, tokens,
                table.sums if table is not None else c, table.counts if table is not None else c,
                decoded.view(torch.int16), flag, (ste_r if ste else decoded).view(torch.int16),
                (ste_dr if ste else decoded).view(torch.int16), rows, width, HAS_PRED=prediction is not None,
                TABLE=table is not None, STE=ste, BLOCK_R=64, BLOCK_K=self.block_k, KC=16, enable_fp_fusion=False)
        coded = self._send_stream(ws, sym, acc, "forward")
        self._join()
        body = self._send_sections(ws, c, exact, extra, acc, sym, coded, lists, "forward")
        return dict(body, exact=exact, extra=extra, parts=parts, decoded=decoded, ste_r=ste_r, ste_dr=ste_dr)

    def _program_send_gradient(self, ws: dict, warmup: bool) -> dict:
        gradient, exact, keys = ws["source"], ws["exact"], ws["small"][0:2]
        rows, width = gradient.shape
        dev = gradient.device
        grid = _triton.cdiv(rows, self.BLOCK_R)
        alphabet = self.alphabet["gradient"]
        power = torch.empty(grid, dtype=torch.float32, device=dev)
        bad = torch.empty(grid, dtype=torch.int32, device=dev)
        gradient16 = gradient.view(torch.int16)
        self._launch(_bc_convert_kernel, rows, gradient16, power, power, bad, rows, width, STORE=False)
        acc = self._accumulators(width, alphabet)
        _bc_finalize_kernel[(1,)](power, power, grid, bad, self.offset["gradient"], acc["step"], acc["rms"], acc["ok"],
                                  acc["low"], acc["high"], acc["total"], acc["flags"], acc["hist"], acc["escapes"],
                                  width * alphabet, width, rows * width, GRADIENT=True, BLOCK=1024)
        c = torch.empty(rows, width, dtype=torch.int32, device=dev)
        _bc_quantize_dot_kernel[(_triton.cdiv(rows, 64),)](
            gradient16, gradient16, self.gradient_basis.basis32, acc["step"], exact, c, acc["low"], acc["high"],
            acc["total"], acc["flags"], keys, rows, width, HAS_PRED=False, DITHER=True, BLOCK_R=64,
            BLOCK_K=self.block_k, KC=16)
        with self._fork():               # beside the symbols and the stream: the lists and the limb Grams
            lists = self._compact(exact, None)
            high = torch.empty(rows, width, dtype=torch.float64, device=dev)
            low = torch.empty(rows, width, dtype=torch.float64, device=dev)
            self._launch(_bc_limbs_kernel, rows, c, c, exact, high, high, low, keys, acc["step"], rows, width,
                         FROM_SYMBOLS=False, REBUILD=False)
            grams = dict(hh=_gram_parts(high, high), hl=_gram_parts(high, low), ll=_gram_parts(low, low))
        sym = self._send_symbols(c, exact, acc, "gradient", codes=False)
        coded = self._send_stream(ws, sym, acc, "gradient")
        self._join()
        body = self._send_sections(ws, c, exact, None, acc, sym, coded, lists, "gradient")
        return dict(body, **grams)

    def _decoder_tables(self, payload: Tensor, leg: str):
        """Receiver: the window starts and the coder's decoder tables from the frame in `payload` (device counts)."""
        dev, width = payload.device, self.width
        alphabet, precision = self.alphabet[leg], self.cfg["precision"]
        lo = torch.empty(width, dtype=torch.int32, device=dev)
        coder = ENTROPY_CODER
        rans = isinstance(coder, RansCoder)
        views = (payload, payload.view(torch.int16), payload.view(torch.int32))
        if not rans:
            _bc_decoder_tables_kernel[(width, 1)](*views, lo, lo, lo, lo, width, PRECISION=precision,
                                                  ALPHABET=alphabet, MODE=0, TABLES=False,
                                                  BLOCK_K=self.block_k, BLOCK_S=256)
            return lo, types.SimpleNamespace(C=width, A=alphabet, P=precision)
        M = 1 << precision
        mode = self.cfg["decoder_tables"]
        if mode == "auto":
            mode = "packed" if precision <= 12 else "split"
        assert mode in ("packed", "wide", "split") and (mode != "packed" or precision <= 12)
        enc = torch.empty(width * alphabet, dtype=torch.int32, device=dev)
        dec = enc if mode == "split" else torch.empty(width * M, dtype=torch.int32, device=dev)
        sym = dec if mode == "packed" else torch.empty(width * M, dtype=torch.uint8, device=dev)
        _bc_decoder_tables_kernel[(width, alphabet)](*views, lo, enc, dec, sym, width, PRECISION=precision,
                                                      ALPHABET=alphabet, MODE=("packed", "wide", "split").index(mode),
                                                      TABLES=True, BLOCK_K=self.block_k, BLOCK_S=256)
        tab = types.SimpleNamespace(C=width, A=alphabet, P=precision, M=M, tail=_tail_length(alphabet), device=dev,
                                    dec=dec, sym=sym, enc=enc, enc64=None, dec_mode=mode)
        return lo, tab

    def _program_recv_forward(self, ws: dict, warmup: bool) -> dict:
        payload, tokens = ws["payload"], ws["tokens"]
        rows, width, dev = ws["rows"], self.width, payload.device
        p16, p32 = payload.view(torch.int16), payload.view(torch.int32)
        exact = torch.empty(rows, dtype=torch.uint8, device=dev)
        prediction = torch.empty(rows, width, dtype=torch.bfloat16, device=dev) if self.table is not None else None
        with self._fork():               # beside the tables and the stream: the exact rows and the prediction
            _bc_receiver_mask_kernel[(_triton.cdiv(rows, 256),)](tokens, p16, p32, exact, rows, width,
                                                                  self.cfg["max_exact_rows"], *self.token_args,
                                                                  WIDE_POS=rows > 65536, BLOCK=256, PB=32)
            lists = self._compact(exact, None)
            if prediction is not None:
                self._launch(_bc_predict_fast_kernel, rows, prediction, tokens, self.table.sums, self.table.counts,
                             exact, prediction, prediction, exact, exact, prediction.view(torch.int16), prediction,
                             prediction, prediction, 0.0, rows, width, SENDER=False, OUTLIERS=False, TABLE=True,
                             RESIDUAL=False)
        lo, tab = self._decoder_tables(payload, "forward")
        q = ENTROPY_CODER.decode(payload[_HEADER_BYTES:], (rows, width), ("col", self.columns), tab)
        self._join()
        codes = torch.empty(rows, width, dtype=torch.float64, device=dev)
        if self.forward_tcq:
            # the codes c transposed (int32 [K, rows]), the escapes, the trellis walk c -> p in place, the points
            ct = torch.empty(width, rows, dtype=torch.int32, device=dev)
            self._launch(_bc_fwd_tcq_codes_t_kernel, rows, q, lo, exact, ct, rows, width)
            _bc_fwd_tcq_escapes_t_kernel[(1,)](p32, ct, rows, width, WIDE_POS=rows > 65536, BLOCK=1024)
            self._forward_tcq_walk_t(ct, exact)
            self._launch(_bc_fwd_tcq_points_kernel, rows, ct, codes, rows, width)
        else:
            self._launch(_bc_codes_kernel, rows, q, lo, exact, codes, rows, width)
            _bc_escape_codes_kernel[(1,)](p32, codes, width, WIDE_POS=rows > 65536, BLOCK=1024)
        return dict(exact=exact, rowmap=lists["rowmap"], prediction=prediction, codes=codes)

    def _program_recv_gradient(self, ws: dict, warmup: bool) -> dict:
        payload, exact, keys = ws["payload"], ws["exact"], ws["small"][0:2]
        rows, width, dev = ws["rows"], self.width, payload.device
        p32 = payload.view(torch.int32)
        step = payload.view(torch.float32)[4:5]                         # the header's quantizer step
        with self._fork():
            lists = self._compact(exact, None)
        lo, tab = self._decoder_tables(payload, "gradient")
        q = ENTROPY_CODER.decode(payload[_HEADER_BYTES:], (rows, width), ("col", self.columns), tab)
        self._join()
        rebuilt = torch.empty(rows, width, dtype=torch.float32, device=dev)
        high = torch.empty(rows, width, dtype=torch.float64, device=dev)
        low = torch.empty(rows, width, dtype=torch.float64, device=dev)
        self._launch(_bc_limbs_kernel, rows, q, lo, exact, rebuilt, high, low, keys, step, rows, width,
                     FROM_SYMBOLS=True, REBUILD=True)
        _bc_escape_gradient_kernel[(1,)](p32, rebuilt, high, low, keys, step, width, BLOCK=1024)
        with self._fork():               # beside the decoding GEMM: the limb Grams
            grams = dict(hh=_gram_parts(high, high), hl=_gram_parts(high, low), ll=_gram_parts(low, low))
        decoded32 = rebuilt @ self.gradient_basis.basis32.t()
        self._join()
        return dict(grams, rowmap=lists["rowmap"], decoded32=decoded32)

    # ----- fast path: state updates (both ends, the same launches with the same host scalars) -----

    def _fast_epilogue(self, codes: Tensor, step32: float, prediction, rowmap: Tensor, payload16: Tensor, x0: int,
                       tokens: Tensor, observe: bool, store: bool):
        """The decoded forward message (store) and, with observe, the table update: the synthesis GEMM fused in; the
        exact rows' values at byte x0 of the frame."""
        rows, width = codes.shape
        decoded = torch.empty(rows, width, dtype=torch.bfloat16, device=codes.device) if store else None
        table = self.table if observe else None
        block = 64
        _bc_epilogue_dot_kernel[(_triton.cdiv(rows, block),)](
            codes, self.forward_basis.fixed_t, step32, prediction.view(torch.int16) if prediction is not None else rowmap,
            rowmap, payload16, x0 // 2, tokens, table.sums if table is not None else codes,
            table.counts if table is not None else codes, decoded.view(torch.int16) if store else codes, rows, width,
            HAS_PRED=prediction is not None, OBSERVE=table is not None, STORE=store, BLOCK_R=block,
            BLOCK_K=self.block_k, KC=16, enable_fp_fusion=False)
        return decoded

    def _bracket_update(self, parts: Tensor, step32: float) -> None:
        """forward_basis.observe: bracket += exact Gram * step^2 (step^2 exact: a float32 squared in float64)."""
        size = self.width * self.width
        chunks = parts.size(0)
        _bc_bracket_kernel[(_triton.cdiv(size, 128),)](parts, self.forward_basis.bracket, _f64_bits(step32 * step32),
                                                       chunks, size, CHUNKS=_triton.next_power_of_2(chunks), BLOCK=128,
                                                       enable_fp_fusion=False)

    def _cov_update(self, hh: Tensor, hl: Tensor, ll: Tensor, step32: float, rms32: float, rows: int,
                    exponent: int = -48) -> None:
        """_gradient_state's covariance EMA from the exact partial limb Grams (TCQ: _tcq_state's, exponent -44);
        the scale is the host expression."""
        scale = (step32 / rms32) ** 2 / rows * 2.0 ** exponent
        size = self.width * self.width
        chunks = hh.size(0)
        _bc_cov_kernel[(_triton.cdiv(size, 64),)](hh, hl, ll, self.gradient_basis.cov, chunks, self.width,
                                                  _f64_bits(scale), _f64_bits(self.cfg["gradient_keep"]),
                                                  _f64_bits(self.cfg["gradient_add"]),
                                                  CHUNKS=_triton.next_power_of_2(chunks), BLOCK=64, enable_fp_fusion=False)
        self.gradient_basis.updates += 1

    # ----- fast path: the four operations -----

    def _fast_forward_encode(self, t: Tensor, coords: Tensor, tokens: Tensor, flat: Tensor, step: int, microbatch: int,
                             training: bool) -> int:
        rows, width = coords.shape
        key, seq = (step, microbatch), self.forward_seq
        flags = int(training) | (2 if self.cfg["checksum"] else 0)
        checksum = self._checksum_tensor("forward") if self.cfg["checksum"] else None
        ws = self._workspace("send_forward", rows, flat.numel())
        ws["source"].copy_(coords)
        ws["tokens"].copy_(tokens)
        self._set_small(ws, 0, 0, training and self.table is not None)
        out = self._run_program(ws, self._program_send_forward)
        e0, valid, n_escapes, n_exact, n_extra, stream, n_table, step_bits, _ = self._sync_info(out["info"])
        exact = out["exact"]
        if not valid:
            if training and self.table is not None:           # the program's table update, undone exactly
                self._launch(_bc_unobserve_kernel, rows, out["decoded"].view(torch.int16), ws["tokens"],
                             self.table.sums, self.table.counts, rows, width)
            end = _put_bytes(flat, _HEADER_BYTES, coords)
            if n_extra <= self.cfg["max_exact_rows"]:
                positions = out["rows_extra"][:n_extra]
            else:
                positions = self._order(out["extra"].bool())[:n_extra]
            end = _put_bytes(flat, end, _as_int16(positions) if rows <= 65536 else positions.to(torch.int32))
            self._write_header(flat, "forward", _MODE_RAW, flags, step, microbatch, seq, n_exact, n_extra, 0, 0, 0,
                               checksum=checksum)
            if training:
                self.pending[key] = exact.clone()
                self.forward_seq += 1
            if self.cfg["keep_last"]:
                self.last_forward = coords.view(t.shape)
            self._stat("forward", messages=1, raw=1, bytes=end)
            return end
        step32 = _f32_from_bits(step_bits)
        end = e0 + 8 * n_escapes                               # the escapes are in the frame (_bc_escape_list_kernel)
        flat[_HEADER_BYTES:end].copy_(ws["frame"][_HEADER_BYTES:end])
        self._write_header(flat, "forward", _MODE_CODED, flags, step, microbatch, seq, n_exact, n_extra, n_table,
                           n_escapes, stream, step32=step32, checksum=checksum, coder_word=self._forward_coder_word())
        if training:
            self._bracket_update(out["parts"], step32)
            self.forward_basis.bracket_rows += rows
            self.pending[key] = exact.clone()
            self.forward_seq += 1
            self.entropy_bits["forward"] += out["finfo"][0]
            self.offset["forward"].copy_(out["finfo"][1])
            if self.ste == "scale":
                self.ste_store[key] = (out["ste_r"].clone(), out["ste_dr"].clone(), self.pending[key])
        if self.cfg["keep_last"]:
            self.last_forward = out["decoded"].clone().view(t.shape)
        self._stat("forward", messages=1, coded=1, coordinates=float(rows * width), bytes=end, stream_bytes=stream,
                   header_bytes=_HEADER_BYTES, exact_bytes=2 * n_exact * width, table_bytes=3 * width + 2 * n_table,
                   outlier_bytes=2 * n_extra, escape_bytes=8 * n_escapes, exact_tokens=n_exact, escapes=n_escapes,
                   twin_bits=0.0)
        return end

    def _fast_gradient_encode(self, g: Tensor, gradient: Tensor, flat: Tensor, step: int, microbatch: int,
                              training: bool, exact: Tensor) -> int:
        rows, width = gradient.shape
        seq = self.gradient_seq
        flags = int(training) | (2 if self.cfg["checksum"] else 0)
        checksum = self._checksum_tensor("gradient") if self.cfg["checksum"] else None
        ws = self._workspace("send_gradient", rows, flat.numel())
        ws["source"].copy_(gradient)
        ws["exact"].copy_(exact)
        self._set_small(ws, *dither_keys(self.boundary, step, microbatch), training)
        out = self._run_program(ws, self._program_send_gradient)
        e0, valid, n_escapes, n_exact, _, stream, n_table, step_bits, rms_bits = self._sync_info(out["info"])
        step32, rms32 = _f32_from_bits(step_bits), _f32_from_bits(rms_bits)
        if not valid:
            zero = bool(rms32 == 0.0 and float(gradient.abs().max()) == 0.0)
            mode = _MODE_ZERO if zero else _MODE_RAW
            end = _HEADER_BYTES if zero else _put_bytes(flat, _HEADER_BYTES, gradient)
            self._write_header(flat, "gradient", mode, flags, step, microbatch, seq, n_exact, 0, 0, 0, 0,
                               checksum=checksum)
            if training:
                self.gradient_seq += 1
            if self.cfg["keep_last"]:
                self.last_gradient = (torch.zeros_like(gradient) if zero else gradient).view(g.shape)
            self._stat("gradient", messages=1, raw=float(not zero), zero=float(zero), bytes=end)
            return end
        end = e0 + 8 * n_escapes                               # the escapes are in the frame (_bc_escape_list_kernel)
        flat[_HEADER_BYTES:end].copy_(ws["frame"][_HEADER_BYTES:end])
        self._write_header(flat, "gradient", _MODE_CODED, flags, step, microbatch, seq, n_exact, 0, n_table, n_escapes,
                           stream, step32=step32, rms32=rms32, checksum=checksum)
        if training:
            self._cov_update(out["hh"], out["hl"], out["ll"], step32, rms32, rows)
            self.gradient_seq += 1
            self.entropy_bits["gradient"] += out["finfo"][0]
            self.offset["gradient"].copy_(out["finfo"][1])
        if self.cfg["keep_last"]:
            rebuilt = torch.empty(rows, width, dtype=torch.float32, device=gradient.device)
            spare = torch.empty(rows, width, dtype=torch.float64, device=gradient.device)
            self._launch(_bc_limbs_kernel, rows, out["c"], out["c"], ws["exact"], rebuilt, spare, spare,
                         ws["small"][0:2], out["step"], rows, width, FROM_SYMBOLS=False, REBUILD=True)
            decoded = (rebuilt @ self.gradient_basis.basis32.t()).to(torch.bfloat16)
            exact_rows = out["rows_exact"][:n_exact].long()
            decoded[exact_rows] = gradient[exact_rows]
            self.last_gradient = decoded.view(g.shape)
        self._stat("gradient", messages=1, coded=1, coordinates=float(rows * width), bytes=end, stream_bytes=stream,
                   header_bytes=_HEADER_BYTES, exact_bytes=2 * n_exact * width, table_bytes=3 * width + 2 * n_table,
                   escape_bytes=8 * n_escapes, exact_tokens=n_exact, escapes=n_escapes, twin_bits=0.0)
        return end

    def _fast_forward_decode(self, flat: Tensor, shape, header: dict, tokens: Tensor, training: bool, key) -> Tensor:
        rows, width = math.prod(shape[:-1]), shape[-1]
        x0, e0 = self._sections(header["stream"], header["n_table"], header["n_extra"], header["n_exact"], rows)[3:]
        end = e0 + 8 * header["n_escapes"]
        ws = self._workspace("recv_forward", rows, flat.numel())
        ws["payload"][:end].copy_(flat[:end])
        ws["tokens"].copy_(tokens)
        out = self._run_program(ws, self._program_recv_forward)
        if training:
            with self._fork():           # the Gram beside the decoding epilogue
                parts = _gram_parts(out["codes"], out["codes"])
        decoded = self._fast_epilogue(out["codes"], header["qstep"], out["prediction"], out["rowmap"],
                                      ws["payload"].view(torch.int16), x0, ws["tokens"], observe=training, store=True)
        if training:
            self._join()
            self._bracket_update(parts, header["qstep"])
            self.forward_basis.bracket_rows += rows
            self.pending[key] = out["exact"].clone()
            self.forward_seq += 1
        if self.cfg["keep_last"]:
            self.last_forward = decoded.view(tuple(shape))
        return decoded.view(tuple(shape))

    def _fast_gradient_decode(self, flat: Tensor, shape, header: dict, exact: Tensor, training: bool, step: int,
                              microbatch: int) -> Tensor:
        rows, width = math.prod(shape[:-1]), shape[-1]
        x0, e0 = self._sections(header["stream"], header["n_table"], header["n_extra"], header["n_exact"], rows)[3:]
        end = e0 + 8 * header["n_escapes"]
        ws = self._workspace("recv_gradient", rows, flat.numel())
        ws["payload"][:end].copy_(flat[:end])
        ws["exact"].copy_(exact)
        self._set_small(ws, *dither_keys(self.boundary, step, microbatch), training)
        out = self._run_program(ws, self._program_recv_gradient)
        decoded = torch.empty(rows, width, dtype=torch.bfloat16, device=flat.device)
        self._launch(_bc_gradient_out_kernel, rows, out["decoded32"], out["rowmap"], ws["payload"].view(torch.int16),
                     x0 // 2, decoded.view(torch.int16), rows, width)
        if training:
            self._cov_update(out["hh"], out["hl"], out["ll"], header["qstep"], header["rms"], rows)
            self.gradient_seq += 1
        if self.cfg["keep_last"]:
            self.last_gradient = decoded.view(tuple(shape))
        return decoded.view(tuple(shape))

    # ----- TCQ gradient leg (gradient_quantizer="tcq", gradient_model="token"; reference path) -----

    def _tcq_resources(self) -> types.SimpleNamespace:
        """The link's TCQ constants: the calibrated mean error per position (float32, and as round(m 2^22) for the
        covariance limbs), the cell variance, the static entropy tables on the device."""
        res = getattr(self, "tcq_res", None)
        if res is None:
            mean_error, cell = _tcq_calibration(self.width)
            res = self.tcq_res = types.SimpleNamespace(
                mean=mean_error.to(self.device), cell=cell, tables=_tcq_entropy_tables(self.device),
                mean_fixed=torch.round(mean_error.to(torch.float64) * 2.0 ** 22).to(torch.int64).to(self.device))
        return res

    def _tcq_exact_points(self, values: Tensor, k_rows: Tensor, step32: float) -> Tensor:
        """exact_in_covariance (reference-fidelity settings): the TCQ points of the exact rows, which both ends compute from the
        rows' bf16 values (fixed-order float64 product with the basis, then float32 w = y / step + u, Viterbi): the
        same points on every device."""
        y = _det_matmul(values, self.gradient_basis.basis32.to(torch.float64))
        u = k_rows.to(torch.float64) * 2.0 ** -22
        return _tcq_quantize((y * (1.0 / step32) + u).to(torch.float32))

    def _tcq_state(self, points: Tensor, k: Tensor, exact: Tensor, step32: float, rms32: float) -> None:
        """The gradient covariance EMA from a coded TCQ message (both ends, bit-identical inputs): the exact Gram of
        w = clamp(p) 2^22 - k - round(m 2^22) in two limbs, scaled (step / rms)^2 / N 2^-44, as _gradient_state."""
        rows = points.size(0)
        high, low = _tcq_limbs(points, k, self.tcq_res.mean_fixed, exact)
        scale = (step32 / rms32) ** 2 / rows * 2.0 ** -44
        hh, hl, ll = _gram_f64(high, high), _gram_f64(high, low), _gram_f64(low, low)
        update = (hh * 2.0 ** 36 + (hl + hl.t()) * 2.0 ** 18 + ll) * scale
        basis = self.gradient_basis
        basis.cov.mul_(self.cfg["gradient_keep"])
        update.mul_(self.cfg["gradient_add"])
        basis.cov.add_(update)
        basis.updates += 1
        self.gradient_seq += 1

    def _tcq_rebuilt(self, points: Tensor, k: Tensor, step32: float) -> Tensor:
        """The reference implementation's (points - noise - mean_error) * step, float32, in the basis."""
        return (points.to(torch.float32) - k.to(torch.float32) * 2.0 ** -22 - self.tcq_res.mean[None, :]) * step32

    def _tcq_gradient_encode(self, g: Tensor, gradient: Tensor, flat: Tensor, step: int, microbatch: int,
                             training: bool, exact: Tensor) -> int:
        rows, width = gradient.shape
        dev = gradient.device
        res = self._tcq_resources()
        basis = self.gradient_basis
        seq = self.gradient_seq
        flags = int(training) | (2 if self.cfg["checksum"] else 0)
        checksum = self._checksum_tensor("gradient") if self.cfg["checksum"] else None
        keys = dither_keys(self.boundary, step, microbatch)
        exact = exact.bool()
        y = gradient.float() @ basis.basis32
        rms = float(y.square().mean().sqrt())
        cap = self.cfg["max_exact_rows"]
        n_exact = int(exact.sum())

        def uncoded() -> int:
            zero = bool(rms == 0.0 and float(gradient.abs().max()) == 0.0)
            end = _HEADER_BYTES if zero else _put_bytes(flat, _HEADER_BYTES, gradient)
            self._write_header(flat, "gradient", _MODE_ZERO if zero else _MODE_RAW, flags, step, microbatch, seq,
                               n_exact, 0, 0, 0, 0, checksum=checksum)
            if training:
                self.gradient_seq += 1
            if self.cfg["keep_last"]:
                self.last_gradient = (torch.zeros_like(gradient) if zero else gradient).view(g.shape)
            self._stat("gradient", messages=1, raw=float(not zero), zero=float(zero), bytes=end)
            return end

        if (rms == 0.0 or not math.isfinite(rms) or n_exact > cap or n_exact >= rows
                or _tcq_lanes(rows, self.cfg["tcq_rows_per_lane"]) is None):
            return uncoded()
        k = dither_integers(rows, width, keys, dev)
        u = k.to(torch.float32) * 2.0 ** -22
        level = _tcq_levels(y, basis.profile, rms)
        lowest = max(int(level.min()), int(level.max()) - (_TCQ_LEVEL_ALPHABET - 1))
        index = (level.clamp_min(lowest) - lowest).to(torch.int64)
        twin_bits = 0.0
        if self.twin_rate:
            # the reference implementation's GradientECSQ.code_model (token model, TCQ): up to 4 attempts on its modelled code length
            std = (rms * torch.exp2(level / 2))[:, None] * basis.profile.sqrt()
            side_bits = twin_code_entropy_bits(level.long()[:, None]) + 96.0
            for attempt in range(4):
                qstep = rms * 2.0 ** basis.offset
                points = _tcq_quantize(y / qstep + u)
                if not training:
                    break
                spread = (std.square() / qstep ** 2 + res.cell).sqrt()
                parity = torch.remainder(points, 2.0)
                payload = _discrete_gaussian_bits((points - parity) / 2, (u + res.mean - parity) / 2, spread / 2)
                twin_bits = (payload + side_bits) / rows
                error = twin_bits / width - basis.target
                if abs(error) <= 0.1 or attempt == 3:
                    basis.offset = min(8.0, max(-8.0, basis.offset + 0.5 * error))
                    break
                basis.offset = min(8.0, max(-8.0, basis.offset + error))
            step32 = _float32(qstep)
        else:
            step32 = _float32(rms * 2.0 ** float(self.offset["gradient"]))
            points = _tcq_quantize(y / step32 + u)
        rms32 = _float32(rms)
        sigma_bins = _tcq_sigma_bins(lowest, _TCQ_LEVEL_ALPHABET, basis.profile, step32, rms32, res.cell)
        sym, cls, escaped, c = _tcq_classes(points, u, res.mean, sigma_bins[index], exact, res.tables)
        coder = ENTROPY_CODER
        assert isinstance(coder, RansCoder), "gradient_quantizer='tcq' entropy-codes with the rANS coder (RansCoder)"
        lanes, _ = _tcq_lanes(rows, self.cfg["tcq_rows_per_lane"])
        capacity = flat.numel() - _TRASH_BYTES
        room = (capacity - _HEADER_BYTES) // 4 * 4
        _, used = coder.encode_with(sym, ("full", cls), res.tables, flat[_HEADER_BYTES:_HEADER_BYTES + room],
                                    lanes=lanes, order="col")
        stream = int(used)
        n_escapes = int(escaped.sum())
        ok = stream <= room and n_escapes <= self.cfg["max_escapes"] and bool((c.abs() < (1 << 30)).all())
        t0, v0, _, _ = _tcq_sections(stream, 0, 0, width)
        lstream = 0
        if ok and v0 < capacity:
            hist = torch.bincount(index, minlength=_TCQ_LEVEL_ALPHABET)[None, :]
            lfreq = _quantize_counts_fast(hist, _TCQ_LEVEL_PRECISION)
            ltab = coder.tables(lfreq, _TCQ_LEVEL_PRECISION, False)
            _, lused = coder.encode_with(index.to(torch.uint8)[:, None], None, ltab,
                                         flat[v0:v0 + (capacity - v0) // 4 * 4], lanes=_tcq_level_lanes(rows))
            lstream = int(lused)
            t0, v0, x0, e0 = _tcq_sections(stream, lstream, n_exact, width)
            ok = e0 + 8 * n_escapes <= capacity and v0 + lstream <= capacity
        if not ok:
            return uncoded()
        flat[t0:v0].view(torch.int16).copy_(_as_int16(lfreq.reshape(-1)))
        exact_rows = self._order(exact)[:n_exact]
        _put_bytes(flat, x0, gradient[exact_rows])
        end = e0
        if n_escapes:
            where = torch.nonzero(escaped.reshape(-1)).squeeze(1)
            _put_bytes(flat, e0, where.to(torch.int32))
            end = _put_bytes(flat, e0 + 4 * n_escapes, c.reshape(-1)[where].to(torch.int32))
        self._write_header(flat, "gradient", _MODE_CODED, flags, step, microbatch, seq, n_exact, 0,
                           _TCQ_LEVEL_ALPHABET, n_escapes, stream, step32=step32, rms32=rms32, checksum=checksum,
                           coder_word=_TCQ_ALPHABET | (_TCQ_PRECISION << 16) | (1 << 24), word13=lowest,
                           word14=lstream)
        if training:
            state_points = points
            if self.exact_cov and n_exact:
                state_points = points.clone()
                state_points[exact_rows] = self._tcq_exact_points(gradient[exact_rows], k[exact_rows], step32)
            self._tcq_state(state_points, k, exact & ~torch.tensor(self.exact_cov, device=dev), step32, rms32)
            billed = 8.0 * (stream + 2 * _TCQ_LEVEL_ALPHABET + lstream + 8 * n_escapes) / (rows * width)
            if not self.twin_rate:
                offset = float(self.offset["gradient"]) + self.cfg["controller_gain"] * (billed - self.gradient_bits)
                self.offset["gradient"].fill_(min(8.0, max(-8.0, offset)))
            self.entropy_bits["gradient"] += 8.0 * stream
        if self.cfg["keep_last"]:
            decoded = (self._tcq_rebuilt(points, k, step32) @ basis.basis32.t()).to(torch.bfloat16)
            decoded[exact_rows] = gradient[exact_rows]
            self.last_gradient = decoded.view(g.shape)
        self._stat("gradient", messages=1, coded=1, coordinates=float(rows * width), bytes=end, stream_bytes=stream,
                   header_bytes=_HEADER_BYTES, exact_bytes=2 * n_exact * width,
                   table_bytes=2 * _TCQ_LEVEL_ALPHABET + lstream, escape_bytes=8 * n_escapes, exact_tokens=n_exact,
                   escapes=n_escapes, twin_bits=twin_bits)
        return end

    def _tcq_gradient_decode(self, flat: Tensor, shape, header: dict, exact: Tensor, training: bool, step: int,
                             microbatch: int) -> Tensor:
        rows, width = math.prod(shape[:-1]), shape[-1]
        dev = flat.device
        res = self._tcq_resources()
        basis = self.gradient_basis
        assert (header["quantizer"], header["alphabet"], header["precision"]) == (1, _TCQ_ALPHABET, _TCQ_PRECISION), \
            "not a TCQ frame of this codec's settings"
        exact = exact.bool()
        stream, lstream, n_exact, n_escapes = header["stream"], header["level_stream"], header["n_exact"], header["n_escapes"]
        t0, v0, x0, e0 = _tcq_sections(stream, lstream, n_exact, width)
        coder = ENTROPY_CODER
        lfreq = _from_u16(flat[t0:v0].view(torch.int16)).to(torch.int32)[None, :]
        ltab = coder.tables(lfreq, _TCQ_LEVEL_PRECISION, True)
        index = coder.decode_with(flat[v0:], (rows, 1), None, ltab, lanes=_tcq_level_lanes(rows)).reshape(rows).to(
            torch.int64)
        step32, rms32 = header["qstep"], header["rms"]
        sigma_bins = _tcq_sigma_bins(header["lowest"], _TCQ_LEVEL_ALPHABET, basis.profile, step32, rms32, res.cell)
        k = dither_integers(rows, width, dither_keys(self.boundary, step, microbatch), dev)
        lanes, _ = _tcq_lanes(rows, self.cfg["tcq_rows_per_lane"])
        points = _tcq_decode_reference(flat[_HEADER_BYTES:], rows, width, exact, index, sigma_bins, k, res.mean,
                                       res.tables, lanes)
        if n_escapes:
            where = flat[e0:e0 + 4 * n_escapes].view(torch.int32).to(torch.int64)
            value = flat[e0 + 4 * n_escapes:e0 + 8 * n_escapes].view(torch.int32).to(torch.int64)
            flat_points = points.view(-1)
            flat_points[where] = 2 * value + (flat_points[where] & 1)
        exact_rows = self._order(exact)[:n_exact]
        exact_values = flat[x0:x0 + 2 * n_exact * width].view(torch.bfloat16).view(n_exact, width)
        decoded = (self._tcq_rebuilt(points, k, step32) @ basis.basis32.t()).to(torch.bfloat16)
        decoded[exact_rows] = exact_values
        if training:
            if self.exact_cov and n_exact:
                points[exact_rows] = self._tcq_exact_points(exact_values, k[exact_rows], step32).to(torch.int64)
            self._tcq_state(points, k, exact & ~torch.tensor(self.exact_cov, device=dev), step32, rms32)
        if self.cfg["keep_last"]:
            self.last_gradient = decoded.view(tuple(shape))
        return decoded.view(tuple(shape))


    # ----- TCQ gradient leg, fast path (GPU with Triton, controller rate control; the frame of the reference path) -----
    # Sender: y = B^T g^T on the transposed layout [K, rows] (coalesced along the tokens), per-token levels and the
    # message RMS, the sigma bins, the Viterbi kernel, the symbols / classes / covariance limbs, the level stream and
    # the coordinate stream (rans_gpu), the sections, the escape list, the limb Grams: one device program, one host
    # synchronization (the info vector). Receiver (after the header): the level stream (rans_gpu), the sigma bins,
    # the model values, the trellis-aware stream decoder, the escapes, the rebuilt values and limbs, the Grams, the
    # decoding GEMM: one device program.

    def _tcq_fast_resources(self) -> types.SimpleNamespace:
        res = self._tcq_resources()
        if not hasattr(res, "allowed8"):
            res.allowed8 = res.tables.allowed.to(device=self.device, dtype=torch.uint8)
            res.thresholds = _tcq_sigma_thresholds(self.device)
            res.cell_bits = _f64_bits(res.cell)
            assert float(res.mean.abs().max()) < 0.5        # the model kernel's bases lie in [-1, 2]
        return res

    @property
    def tcq_block_r(self) -> int:
        """Tokens per tile of the TCQ symbols / escapes / rebuild kernels (the tile's transpose fits in 64 KB)."""
        return max(8, min(64, 8192 // self.block_k))

    def _tcq_rebuild(self, points: Tensor, exact: Tensor, keys: Tensor, step: Tensor, limbs: bool):
        """Fast path, both ends: from the points [K, rows], the rebuilt values [rows, K] (float32) and, with limbs,
        the covariance limbs [rows, K]."""
        width, rows = points.shape
        res = self.tcq_res
        rebuilt = torch.empty(rows, width, dtype=torch.float32, device=points.device)
        high = torch.empty(rows, width, dtype=torch.float64, device=points.device) if limbs else rebuilt
        low = torch.empty(rows, width, dtype=torch.float64, device=points.device) if limbs else rebuilt
        _bc_tcq_rebuild_kernel[(_triton.cdiv(rows, self.tcq_block_r),)](
            points, exact, res.mean, res.mean_fixed, keys, step, rebuilt, high, low, rows, width, LIMBS=limbs,
            LIMIT=_TCQ_SYMBOL_LIMIT, BLOCK_R=self.tcq_block_r, BLOCK_K=self.block_k, num_warps=4,
            enable_fp_fusion=False)
        return rebuilt, high, low

    def _program_send_tcq(self, ws: dict, warmup: bool) -> dict:
        gradient, exact, keys = ws["source"], ws["exact"], ws["small"][0:2]
        rows, width = gradient.shape
        dev = gradient.device
        res = self._tcq_fast_resources()
        basis = self.gradient_basis
        coder = ENTROPY_CODER
        assert isinstance(coder, RansCoder), "gradient_quantizer='tcq' entropy-codes with the rANS coder (RansCoder)"
        block = 256
        nb = _triton.cdiv(rows, block)
        npr = _triton.cdiv(rows, 64)
        y = torch.empty(width, rows, dtype=torch.float32, device=dev)                  # y^T: [K, rows]
        scale2 = torch.empty(rows, dtype=torch.float32, device=dev)
        power = torch.empty(npr, dtype=torch.float64, device=dev)
        bad = torch.empty(npr, dtype=torch.int32, device=dev)
        _bc_tcq_project_kernel[(npr,)](gradient.view(torch.int16), basis.basis32, basis.profile, y, scale2, power, bad,
                                       rows, width, BLOCK_R=64, BLOCK_K=self.block_k, KC=16, num_warps=4)
        f32, i32 = torch.float32, torch.int32
        acc = dict(step=torch.empty(1, dtype=f32, device=dev), rms=torch.empty(1, dtype=f32, device=dev),
                   ok=torch.empty(1, dtype=i32, device=dev), lo=torch.empty(1, dtype=i32, device=dev),
                   hi=torch.empty(1, dtype=i32, device=dev), total=torch.empty(1, dtype=torch.int64, device=dev),
                   flags=torch.empty(2, dtype=i32, device=dev),
                   hist=torch.empty(_TCQ_LEVEL_ALPHABET, dtype=i32, device=dev),
                   escapes=torch.empty(1, dtype=i32, device=dev))
        _bc_finalize_kernel[(1,)](power, power, npr, bad, self.offset["gradient"], acc["step"], acc["rms"], acc["ok"],
                                  acc["lo"], acc["hi"], acc["total"], acc["flags"], acc["hist"], acc["escapes"],
                                  _TCQ_LEVEL_ALPHABET, 1, rows * width, GRADIENT=True, BLOCK=1024)
        level = torch.empty(rows, dtype=i32, device=dev)
        _bc_tcq_levels_kernel[(nb,)](scale2, acc["rms"], level, acc["lo"], acc["hi"], rows, BLOCK=block, num_warps=4)
        index = torch.empty(rows, dtype=torch.uint8, device=dev)
        lowest = torch.empty(1, dtype=i32, device=dev)
        _bc_tcq_index_kernel[(nb,)](level, acc["lo"], acc["hi"], index, acc["hist"], lowest, rows,
                                    LEVELS=_TCQ_LEVEL_ALPHABET, BLOCK=block, num_warps=4)
        sbin = torch.empty(_TCQ_LEVEL_ALPHABET, width, dtype=i32, device=dev)
        _bc_tcq_sigma_kernel[(_TCQ_LEVEL_ALPHABET // 8,)](lowest, acc["step"], acc["rms"], basis.profile, res.thresholds,
                                                          sbin, width, res.cell_bits, LEVELS=8,
                                                          KB=_triton.next_power_of_2(width), NT=_TCQ_SIGMA_BINS - 1,
                                                          num_warps=4, enable_fp_fusion=False)
        points = _tcq_quantize_gpu(y, acc["step"], keys, block=256, unroll=4)
        sym = torch.empty(width, rows, dtype=torch.uint8, device=dev)
        cls = torch.empty(width, rows, dtype=i32, device=dev)
        high = torch.empty(rows, width, dtype=torch.float64, device=dev)
        low = torch.empty(rows, width, dtype=torch.float64, device=dev)
        tiles = _triton.cdiv(rows, self.tcq_block_r)
        counts = torch.empty(tiles, dtype=i32, device=dev)
        _bc_tcq_symbols_kernel[(tiles,)](
            points, index, exact, sbin, res.mean, res.mean_fixed, keys, res.allowed8, sym, cls, high, low, counts,
            rows, width, A=_TCQ_ALPHABET, LOW=_TCQ_LOW, NDELTA=_TCQ_DELTA_BINS, EXACT=_TCQ_EXACT_CLASS,
            LIMIT=_TCQ_SYMBOL_LIMIT, BLOCK_R=self.tcq_block_r, BLOCK_K=self.block_k, num_warps=4,
            enable_fp_fusion=False)
        prefix = torch.cumsum(counts, 0, dtype=i32) - counts
        lists = self._compact(exact, None)
        grams = dict(hh=_gram_parts(high, high), hl=_gram_parts(high, low), ll=_gram_parts(low, low))
        # the level table and stream (into the workspace's scratch), then the coordinate stream (into the frame)
        lfreq = torch.empty(1, _TCQ_LEVEL_ALPHABET, dtype=i32, device=dev)
        lenc64 = torch.empty(_TCQ_LEVEL_ALPHABET, dtype=torch.int64, device=dev)
        lbits = torch.empty(1, dtype=torch.float64, device=dev)
        _bc_tables_kernel[(1,)](acc["hist"], lfreq, lenc64, lbits, rows, PRECISION=_TCQ_LEVEL_PRECISION,
                                ALPHABET=_TCQ_LEVEL_ALPHABET, ENC=True)
        ltab = types.SimpleNamespace(C=1, A=_TCQ_LEVEL_ALPHABET, P=_TCQ_LEVEL_PRECISION, M=1 << _TCQ_LEVEL_PRECISION,
                                     tail=_tail_length(_TCQ_LEVEL_ALPHABET), enc64=lenc64, device=dev)
        scratch = ws["levels"]
        _, lstream = coder.encode_with(index.view(rows, 1), None, ltab, scratch[:scratch.numel() // 4 * 4],
                                       lanes=_tcq_level_lanes(rows))
        frame = ws["frame"]
        capacity = frame.numel() - _TRASH_BYTES
        room = (capacity - _HEADER_BYTES) // 4 * 4
        lanes, _ = _tcq_lanes(rows, self.cfg["tcq_rows_per_lane"])
        _, stream = coder.encode_with(sym, ("full", cls), res.tables, frame[_HEADER_BYTES:_HEADER_BYTES + room],
                                      lanes=lanes, order="row")
        info = torch.empty(9, dtype=torch.int64, device=dev)
        finfo = torch.empty(2, dtype=torch.float64, device=dev)
        cap = self.cfg["max_exact_rows"]
        copiers = 8
        _bc_tcq_sections_kernel[(1 + copiers + _triton.cdiv(cap, 16),)](
            frame, frame.view(torch.int16), lfreq, scratch.view(torch.int16), lstream, stream, counts, counts.numel(),
            lists["totals"], lists["rows_exact"], gradient.view(torch.int16), acc["ok"], acc["step"], acc["rms"],
            lowest, self.offset["gradient"], info, finfo, rows, width, room, capacity, cap, self.cfg["max_escapes"],
            _f64_bits(self.cfg["controller_gain"]), _f64_bits(self.gradient_bits), _f64_bits(rows * width),
            LEVELS=_TCQ_LEVEL_ALPHABET, BLOCK_K=self.block_k, CB=1024, RB=16, CHUNK=1024, COPIERS=copiers)
        _bc_tcq_escapes_kernel[(tiles,)](points, sym, exact, counts, prefix, info, frame.view(torch.int32), rows,
                                         width, self.cfg["max_escapes"], A=_TCQ_ALPHABET, BLOCK_R=self.tcq_block_r,
                                         BLOCK_K=self.block_k, num_warps=4)
        return dict(grams, info=info, finfo=finfo, points=points, step=acc["step"], rows_exact=lists["rows_exact"])

    def _program_recv_tcq(self, ws: dict, warmup: bool) -> dict:
        payload, exact, keys, levels = ws["payload"], ws["exact"], ws["small"][0:2], ws["levels"]
        rows, width, dev = ws["rows"], self.width, payload.device
        res = self._tcq_fast_resources()
        basis = self.gradient_basis
        p32, f32 = payload.view(torch.int32), payload.view(torch.float32)
        lfreq = _from_u16(levels[:2 * _TCQ_LEVEL_ALPHABET].view(torch.int16)).to(torch.int32)[None, :]
        ltab = _coder_tables(lfreq, _TCQ_LEVEL_PRECISION, True)
        index = ENTROPY_CODER.decode_with(levels[2 * _TCQ_LEVEL_ALPHABET:], (rows, 1), None, ltab,
                                          lanes=_tcq_level_lanes(rows)).reshape(rows)
        sbin = torch.empty(_TCQ_LEVEL_ALPHABET, width, dtype=torch.int32, device=dev)
        _bc_tcq_sigma_kernel[(_TCQ_LEVEL_ALPHABET // 8,)](p32[13:14], f32[4:5], f32[5:6], basis.profile,
                                                          res.thresholds, sbin, width, res.cell_bits, LEVELS=8,
                                                          KB=_triton.next_power_of_2(width), NT=_TCQ_SIGMA_BINS - 1,
                                                          num_warps=4, enable_fp_fusion=False)
        model = _tcq_model_gpu(index, exact, sbin, keys, res.mean, width)
        points = _tcq_decode_stream_gpu(payload[_HEADER_BYTES:], model, rows, width, res.tables,
                                        per_lane=self.cfg["tcq_rows_per_lane"])
        _bc_tcq_patch_kernel[(_triton.cdiv(self.cfg["max_escapes"], 256),)](p32, points, rows, width, BLOCK=256)
        lists = self._compact(exact, None)
        rebuilt, high, low = self._tcq_rebuild(points, exact, keys, f32[4:5], limbs=True)
        grams = dict(hh=_gram_parts(high, high), hl=_gram_parts(high, low), ll=_gram_parts(low, low))
        decoded32 = rebuilt @ basis.basis32.t()
        return dict(grams, rowmap=lists["rowmap"], decoded32=decoded32)

    def _tcq_fast_encode(self, g: Tensor, gradient: Tensor, flat: Tensor, step: int, microbatch: int,
                         training: bool, exact: Tensor) -> int:
        rows, width = gradient.shape
        seq = self.gradient_seq
        flags = int(training) | (2 if self.cfg["checksum"] else 0)
        checksum = self._checksum_tensor("gradient") if self.cfg["checksum"] else None
        ws = self._workspace("send_tcq", rows, flat.numel())
        ws["source"].copy_(gradient)
        ws["exact"].copy_(exact)
        self._set_small(ws, *dither_keys(self.boundary, step, microbatch), training)
        out = self._run_program(ws, self._program_send_tcq)
        e0, valid, n_escapes, n_exact, lstream, stream, lowest, step_bits, rms_bits = self._sync_info(out["info"])
        step32, rms32 = _f32_from_bits(step_bits), _f32_from_bits(rms_bits)
        if not valid:
            zero = bool(rms32 == 0.0 and float(gradient.abs().max()) == 0.0)
            end = _HEADER_BYTES if zero else _put_bytes(flat, _HEADER_BYTES, gradient)
            self._write_header(flat, "gradient", _MODE_ZERO if zero else _MODE_RAW, flags, step, microbatch, seq,
                               n_exact, 0, 0, 0, 0, checksum=checksum)
            if training:
                self.gradient_seq += 1
            if self.cfg["keep_last"]:
                self.last_gradient = (torch.zeros_like(gradient) if zero else gradient).view(g.shape)
            self._stat("gradient", messages=1, raw=float(not zero), zero=float(zero), bytes=end)
            return end
        end = e0 + 8 * n_escapes
        flat[_HEADER_BYTES:end].copy_(ws["frame"][_HEADER_BYTES:end])
        self._write_header(flat, "gradient", _MODE_CODED, flags, step, microbatch, seq, n_exact, 0,
                           _TCQ_LEVEL_ALPHABET, n_escapes, stream, step32=step32, rms32=rms32, checksum=checksum,
                           coder_word=_TCQ_ALPHABET | (_TCQ_PRECISION << 16) | (1 << 24), word13=lowest,
                           word14=lstream)
        if training:
            self._cov_update(out["hh"], out["hl"], out["ll"], step32, rms32, rows, exponent=-44)
            self.gradient_seq += 1
            self.entropy_bits["gradient"] += out["finfo"][0]
            self.offset["gradient"].copy_(out["finfo"][1])
        if self.cfg["keep_last"]:
            rebuilt, _, _ = self._tcq_rebuild(out["points"], ws["exact"], ws["small"][0:2], out["step"], limbs=False)
            decoded = (rebuilt @ self.gradient_basis.basis32.t()).to(torch.bfloat16)
            exact_rows = out["rows_exact"][:n_exact].long()
            decoded[exact_rows] = gradient[exact_rows]
            self.last_gradient = decoded.view(g.shape)
        self._stat("gradient", messages=1, coded=1, coordinates=float(rows * width), bytes=end, stream_bytes=stream,
                   header_bytes=_HEADER_BYTES, exact_bytes=2 * n_exact * width,
                   table_bytes=2 * _TCQ_LEVEL_ALPHABET + lstream, escape_bytes=8 * n_escapes, exact_tokens=n_exact,
                   escapes=n_escapes, twin_bits=0.0)
        return end

    def _tcq_fast_decode(self, flat: Tensor, shape, header: dict, exact: Tensor, training: bool, step: int,
                         microbatch: int) -> Tensor:
        rows, width = math.prod(shape[:-1]), shape[-1]
        assert (header["quantizer"], header["alphabet"], header["precision"]) == (1, _TCQ_ALPHABET, _TCQ_PRECISION), \
            "not a TCQ frame of this codec's settings"
        stream, lstream, n_exact, n_escapes = header["stream"], header["level_stream"], header["n_exact"], header["n_escapes"]
        t0, v0, x0, e0 = _tcq_sections(stream, lstream, n_exact, width)
        end = e0 + 8 * n_escapes
        ws = self._workspace("recv_tcq", rows, flat.numel())
        assert n_escapes <= self.cfg["max_escapes"] and 2 * _TCQ_LEVEL_ALPHABET + lstream <= ws["levels"].numel()
        ws["payload"][:end].copy_(flat[:end])
        ws["levels"][:v0 - t0 + lstream].copy_(flat[t0:v0 + lstream])
        ws["exact"].copy_(exact)
        self._set_small(ws, *dither_keys(self.boundary, step, microbatch), training)
        out = self._run_program(ws, self._program_recv_tcq)
        decoded = torch.empty(rows, width, dtype=torch.bfloat16, device=flat.device)
        self._launch(_bc_gradient_out_kernel, rows, out["decoded32"], out["rowmap"], ws["payload"].view(torch.int16),
                     x0 // 2, decoded.view(torch.int16), rows, width)
        if training:
            self._cov_update(out["hh"], out["hl"], out["ll"], header["qstep"], header["rms"], rows, exponent=-44)
            self.gradient_seq += 1
        if self.cfg["keep_last"]:
            self.last_gradient = decoded.view(tuple(shape))
        return decoded.view(tuple(shape))


########################################
#        the stage's codec objects     #
########################################

class EcsqLegCodec:
    """One direction of one boundary, with the interface of the pipeline script's codecs (stateful, payload_bytes,
    encode, decode). Both directions of a boundary share the EcsqLink of that boundary on this rank."""

    stateful = True

    def __init__(self, link: EcsqLink, direction: str):
        assert direction in ("forward", "gradient")
        self.link, self.direction = link, direction

    def payload_bytes(self, shape) -> int:
        """Room for a raw (bf16) message, the outlier positions and the trash bytes; a coded frame is smaller."""
        rows, width = math.prod(shape[:-1]), shape[-1]
        return _align(_HEADER_BYTES + 2 * rows * width + _align(4 * rows) + _TRASH_BYTES, 16)

    def encode(self, t: Tensor, flat: Tensor, message: dict) -> int:
        if self.direction == "forward":
            return self.link.forward_encode(t, flat, message)
        return self.link.gradient_encode(t, flat, message)

    def decode(self, flat: Tensor, shape, message: dict) -> Tensor:
        if self.direction == "forward":
            return self.link.forward_decode(flat, shape, message)
        return self.link.gradient_decode(flat, shape, message)


ECSQ_LINKS: dict = {}


def make_ecsq_codec(direction: str, boundary: int, settings: dict = None) -> EcsqLegCodec:
    """The codec of one direction of boundary `boundary`; the two directions of a boundary share one EcsqLink (the
    settings of the first call are kept)."""
    if boundary not in ECSQ_LINKS:
        ECSQ_LINKS[boundary] = EcsqLink(boundary, settings)
    return EcsqLegCodec(ECSQ_LINKS[boundary], direction)


def ecsq_report() -> str:
    """Rates since the last report, per boundary and leg this rank sends on: the realized entropy of the sent symbols,
    the frame size (as carried and with an ideal stream), the side bytes per message, raw and zero frames."""
    lines = []
    for boundary in sorted(ECSQ_LINKS):
        link = ECSQ_LINKS[boundary]
        for leg, s in sorted(link.take_stats().items()):
            n = s.get("coded", 0.0)
            if not n:
                lines.append(f"boundary {boundary} {leg}: {int(s.get('messages', 0))} messages, none coded "
                             f"({int(s.get('raw', 0))} raw, {int(s.get('zero', 0))} zero)")
                continue
            side = s["header_bytes"] + s["exact_bytes"] + s["table_bytes"] + s.get("outlier_bytes", 0) + s["escape_bytes"]
            ideal = side + s["entropy_bits"] / 8
            line = (f"boundary {boundary} {leg}: {int(n)} coded ({int(s.get('raw', 0))} raw, {int(s.get('zero', 0))} zero), "
                    f"symbol entropy {s['entropy_bits'] / s['coordinates']:.3f} bits/coord, frame "
                    f"{8 * s['bytes'] / s['coordinates']:.3f} bits/coord (ideal stream {8 * ideal / s['coordinates']:.3f}); "
                    f"side bytes/msg: exact {s['exact_bytes'] / n:.0f}, tables {s['table_bytes'] / n:.0f}, outliers "
                    f"{s.get('outlier_bytes', 0) / n:.0f}, escapes {s['escape_bytes'] / n:.0f}; exact tokens/msg "
                    f"{s['exact_tokens'] / n:.1f}")
            if s.get("twin_bits"):
                twin = s["twin_bits"] / s["coordinates"] if leg == "forward" else s["twin_bits"] / n / link.width
                line += f", twin measure {twin:.3f}"
            lines.append(line)
    return "\n".join(lines)

# build settings of the boundary codecs (candidates/build_combined.py): entropy targets in bits per
# coordinate, boundary 0 first; exact tokens, outliers, token table and the rest as in the module
ECSQ_SETTINGS["forward_bits"] = [2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5]
ECSQ_SETTINGS["gradient_bits"] = [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
ECSQ_SETTINGS["forward_ste"] = 'scale'   # the forward sender's gradient: identity or scale
ECSQ_SETTINGS["forward_alphabet"] = 128   # coder symbols of the forward leg (its code window)
ECSQ_SETTINGS["forward_quantizer"] = 'tcq'   # forward leg: scalar (rounding) or tcq (8-state trellis, no dither)
ECSQ_SETTINGS["gradient_quantizer"] = 'tcq'   # gradient leg: ecsq (scalar) or tcq (8-state trellis)
ECSQ_SETTINGS["gradient_model"] = 'token'   # its entropy model: histogram (ecsq) or token (tcq: per-token scale levels)
ENTROPY_CODER = RansCoder(RansTables, rans_encode, rans_decode)
# test hooks (inactive unless set): each end keeps its last decoded message for the hash records, the
# codecs check their shared state on every message
ECSQ_SETTINGS["keep_last"] = TEST["codec_hash_every"] > 0
ECSQ_SETTINGS["checksum"] = TEST["codec_checksum"]
ECSQ_SETTINGS["graphs"] = ECSQ_SETTINGS["graphs"] and TEST["codec_graphs"]
ECSQ_SETTINGS["triton"] = ECSQ_SETTINGS["triton"] and TEST["codec_triton"]


def make_codec(direction: str, boundary: int):
    """The codec of one direction ("forward" or "gradient") of one boundary (b: between stages b and b + 1).

    Both ends of the link call this with the same arguments, so they hold the same codec.
    """
    if CODEC == "ecsq":
        return make_ecsq_codec(direction, boundary)
    bits = FORWARD_BITS if direction == "forward" else BACKWARD_BITS
    if bits >= 16:
        return BF16Codec()
    return UniformCodec(bits, "nearest" if direction == "forward" else GRADIENT_ROUNDING, HADAMARD)

BF16_CODEC = BF16Codec()
codecs = {}    # (direction, boundary) -> codec, for the two boundaries of this rank (filled after setup)

def container_elements(shape, boundary: int) -> int:
    """bf16 elements of the container of every message on a boundary: room for either direction's codec output and
    for the bf16 values. Both ends compute it from the same codecs, so the two directions agree."""
    largest = max(BF16_CODEC.payload_bytes(shape), codecs[("forward", boundary)].payload_bytes(shape),
                  codecs[("gradient", boundary)].payload_bytes(shape))
    return (largest + 1) // 2

# test hook (TEST["codec_hash_every"] = N): after the last microbatch of every N-th step, each end of every link records
# digests of the leg's shared codec state and of the message as the receiver decodes it; the sender's and the receiver's
# records of a message must agree (tests/codec_hash_check.py)
codec_hash_records = []

def _digest(t: Tensor) -> str:
    flat = t.detach().contiguous().reshape(-1)
    data = flat.view(torch.uint8).cpu().numpy().tobytes() if flat.numel() else b""
    return hashlib.blake2b(f"{flat.dtype}:{flat.numel()}:".encode() + data, digest_size=16).hexdigest()

def _codec_hash_due() -> bool:
    every = TEST["codec_hash_every"]
    return (every > 0 and wire_message["training"] and not wire_message["bypass"] and wire_message["step"] >= 0
            and wire_message["step"] % every == 0 and wire_message["microbatch"] == n_microbatches - 1)

def _record_codec_hash(codec, leg: str, boundary: int, role: str, decoded: Tensor) -> None:
    entry = dict(rank=rank, boundary=boundary, leg=leg, role=role, step=int(wire_message["step"]),
                 microbatch=int(wire_message["microbatch"]), decoded=_digest(decoded.to(torch.bfloat16)))
    link = getattr(codec, "link", None)
    if link is not None:
        entry["state"] = {name: _digest(t) for name, t in sorted(link.state_tensors(leg).items())}
        entry["scalars"] = ([link.forward_step, link.forward_seq, link.forward_basis.count, link.forward_basis.bracket_rows]
                            if leg == "forward" else
                            [link.gradient_step, link.gradient_seq, link.gradient_basis.updates])
    codec_hash_records.append(entry)

def write_codec_hashes() -> None:
    if TEST["codec_hash_every"] > 0 and codec_hash_records:
        directory = Path(TEST["codec_hash_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / f"rank{rank}.jsonl", "a") as file:
            for entry in codec_hash_records:
                file.write(json.dumps(entry) + "\n")
        codec_hash_records.clear()

def pack(t: Tensor, backward: bool = False) -> tuple[Tensor, int]:
    """Runs on both legs (backward=True on the gradient leg). Returns a payload (fresh
    fixed-shape floating tensor, never a view of t) and n, the count of real leading bytes."""
    boundary = rank - 1 if backward else rank
    leg = "gradient" if backward else "forward"
    codec = BF16_CODEC if wire_message["bypass"] else codecs[(leg, boundary)]
    container = torch.zeros(container_elements(t.shape, boundary), dtype=torch.bfloat16, device=t.device)
    hashed = _codec_hash_due()
    link = getattr(codec, "link", None)
    if hashed and link is not None:
        setattr(link, "last_" + leg, None)
    used = codec.encode(t.detach(), container.view(torch.uint8), wire_message)
    if hashed:
        if link is not None:
            # the stateful codec keeps what the receiver will decode (keep_last); raw and zero frames carry t itself
            kept = getattr(link, "last_" + leg)
            decoded = t if kept is None else kept
        else:
            # a stateless codec: decode the own frame as the meter delivers it
            frame = container.view(torch.uint8).clone()
            frame[used:] = 0
            decoded = codec.decode(frame, t.shape, wire_message)
        _record_codec_hash(codec, leg, boundary, "send", decoded)
    return container, used

def unpack(payload: Tensor, meta, backward: bool = False) -> Tensor:
    """Inverse of pack. meta is the (shape, dtype) of the raw tensor. `used` never arrives
    (the meter consumed it), so recover the coded length from meta or your own header."""
    shape, dtype = meta
    boundary = rank if backward else rank - 1
    leg = "gradient" if backward else "forward"
    codec = BF16_CODEC if wire_message["bypass"] else codecs[(leg, boundary)]
    hashed = _codec_hash_due()
    link = getattr(codec, "link", None)
    if hashed and link is not None:
        setattr(link, "last_" + leg, None)
    decoded = codec.decode(payload.view(torch.uint8), shape, wire_message)
    if hashed:
        # the stateful codec keeps its decode of the frame (keep_last), taken before the forward sender's
        # gradient correction (forward_ste="scale"), which changes only that end's own gradient
        kept = getattr(link, "last_" + leg) if link is not None else None
        _record_codec_hash(codec, leg, boundary, "receive", decoded if kept is None else kept)
    return decoded.to(dtype)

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

def run_layers(layers: nn.ModuleList, x: Tensor, tokens: Tensor, taps=None):
    """The stage's layers on one microbatch. The block mask comes from the token ids, so a recomputation in the
    backward pass (RECOMPUTE_STAGES) rebuilds the same mask. With taps (one list per layer, DX_FIRST) every layer also
    returns the inputs of its linears: -> (x, [saved inputs per layer])."""
    stream["block_mask"] = (stream_block_mask_carry(tokens) if VAL_CONTEXT and val_stream["active"]
                            else stream_block_mask(tokens))
    if taps is None:
        for layer in layers:
            x = layer(x)
        return x
    saved = []
    for layer, layer_taps in zip(layers, taps):
        x, layer_saved = layer(x, layer_taps)
        saved.append(layer_saved)
    return x, saved

# DX_FIRST: the runner sets "record" around a training forward action; a stage that defers its weight gradients then
# appends ((step, microbatch), [(linears, saved inputs, taps) per layer]) of that microbatch here, and the runner
# computes their weight gradients right after that microbatch's backward pass has sent its gradient
# (flush_deferred_dw), in the same (1F1B) order: the saved inputs of the microbatches in flight (which the plain
# backward pass would keep as well) and the output gradients of one microbatch at a time
deferred_dw = dict(record=False, records=[])

def make_taps(ops: list, rows_shape, dtype, device) -> list:
    """Zero-valued taps of the ops' outputs (a linear's [rows, out features]; DEFER_TAPS: a stream conv's [streams,
    positions, channels]): stride-0 views of one element (no memory) that require grad."""
    shapes = [(rows_shape[0] // ATTENTION_ROWS, ATTENTION_ROWS * rows_shape[1], op.width) if isinstance(op, ConvTaps)
              else (*rows_shape, op.weight.shape[0]) for op in ops]
    return [torch.zeros(1, dtype=dtype, device=device).expand(*shape).requires_grad_() for shape in shapes]

@torch.no_grad()
def flush_deferred_dw(expected=None) -> None:
    """DX_FIRST: the weight gradients of the oldest recorded microbatch (which must be `expected`, its (step,
    microbatch), when given), dW = dY^T x and db = sum dY (the arithmetic of autograd's linear backward: a bf16 GEMM,
    then the cast to the parameter's dtype), accumulated into .grad. Each linear's saved input and output gradient are
    released as soon as its gradients are done."""
    key, layers = deferred_dw["records"].pop(0)
    assert expected is None or key == expected, f"deferred weight gradients of {key}, expected {expected}"
    for linears, saved, taps in layers:
        conv_sums = {}       # DEFER_TAPS: tap parameter -> (parameter, this microbatch's gradient)
        for j, linear in enumerate(linears):
            x, tap = saved[j], taps[j]
            saved[j] = taps[j] = None
            if isinstance(linear, ConvTaps):
                # the stream conv's tap gradients (StreamConv3's stream_tap_grads, the same kernel), cast to the
                # parameter's dtype; a conv on a slice of its parameters contributes the zero-padded gradient, summed
                # over the slices as autograd sums them, then the microbatch's sum accumulates into .grad
                sums = stream_tap_grads(tap.grad, x)
                tap.grad = None
                del x, tap
                for parameter, gradient in zip(linear.params, sums):
                    gradient = gradient.to(parameter.dtype)
                    if linear.channels is not None:
                        padded = conv_sums.get(id(parameter), (parameter, torch.zeros_like(parameter)))[1]
                        padded[linear.channels] += gradient
                        gradient = padded
                    else:
                        assert id(parameter) not in conv_sums
                    conv_sums[id(parameter)] = (parameter, gradient)
                continue
            dy = tap.grad.reshape(-1, tap.size(-1))
            tap.grad = None
            weight = (dy.t() @ x.reshape(-1, x.size(-1))).to(linear.weight.dtype)
            bias = dy.sum(0).to(linear.bias.dtype)
            del x, tap, dy
            for parameter, gradient in ((linear.weight, weight), (linear.bias, bias)):
                if parameter.grad is None:
                    parameter.grad = gradient
                else:
                    parameter.grad += gradient
        for parameter, gradient in conv_sums.values():
            if parameter.grad is None:
                parameter.grad = gradient
            else:
                parameter.grad += gradient

class GPTStage(nn.Module):
    def __init__(self, gpt: GPT, stage_index: int, num_stages: int):
        super().__init__()
        self.is_first = stage_index == 0
        self.is_last = stage_index == num_stages - 1
        if self.is_first:
            self.embed = gpt.embed
        self.block = gpt.blocks[stage_index]              # LAYERS_PER_STAGE layers per stage
        if self.is_last:
            self.norm2, self.proj = gpt.norm2, gpt.proj
        if not self.is_first:   # raw (shape, dtype) on this stage's inbound boundary
            self.wire_meta = ((mbs, 1024, SSN_K), torch.bfloat16)
        self.recompute = stage_index in RECOMPUTE_STAGES
        # DX_FIRST on the stages that keep their activations (a recomputation would rebuild the taps)
        self.defer_dw = DX_FIRST and not self.recompute

    def head_loss(self, x: Tensor, targets: Tensor, taps=None):
        """The per-microbatch loss scalar (compiled as one graph); with a tap (DX_FIRST): -> (loss, saved inputs)."""
        saved = None if taps is None else []
        logits = self.proj(self.norm2(x), taps, saved).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        loss = F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")
        return loss if taps is None else (loss, saved)

    @torch.no_grad()
    def canon_loss(self, x: Tensor, targets: Tensor, tokens: Tensor) -> Tensor:
        """CANON_MASK, validation on the last stage: the summed cross-entropy of the head's
        soft-capped logits (head_loss's arithmetic) with every token the GPT-2 tokenizer never emits right after the
        position's input token, and every padding id, set to CANON_FILL, in chunks of
        CANON_CHUNK tokens."""
        h = self.norm2(x).reshape(-1, x.size(-1))
        flat_targets, flat_tokens = targets.reshape(-1), tokens.reshape(-1)
        total = torch.zeros((), dtype=torch.float32, device=x.device)
        for start in range(0, h.size(0), CANON_CHUNK):
            rows = slice(start, start + CANON_CHUNK)
            logits = self.proj(h[rows]).float()
            logits = 15 * logits * (logits.square() + 15**2).rsqrt()
            drop = ((canon["packed"][flat_tokens[rows].long()][:, :, None] >> canon["shifts"]) & 1)
            drop = drop.view(logits.size(0), -1).bool()
            total += F.cross_entropy(logits.masked_fill(drop, CANON_FILL), flat_targets[rows].long(), reduction="sum")
            del logits, drop
        return total

    def forward(self, x: Tensor, used: Tensor = None, targets: Tensor = None, tokens: Tensor = None):
        if self.is_first:                # x: int32 token ids [mbs, 1024]
            tokens = x
            x = self.embed(tokens) + F.embedding(tokens, ssn["fixed"])
        else:                            # x is the wire payload and used is its declared byte count
            # ===== FROZEN: the wire recv — do not edit this line =====
            x = wire_unpack(x, used, self.wire_meta)
            # ===== END FROZEN =====
            x = decode(x, tokens)

        # DX_FIRST: the taps of a training microbatch, created here, outside the compiled layers
        deferred = self.defer_dw and deferred_dw["record"] and torch.is_grad_enabled()
        if self.recompute and torch.is_grad_enabled():
            x = checkpoint(run_layers, self.block.layers, x, tokens, use_reentrant=False, preserve_rng_state=False)
        elif deferred:
            ops = [layer.deferred_ops() for layer in self.block.layers]
            taps = [make_taps(layer_ops, x.shape[:-1], x.dtype, x.device) for layer_ops in ops]
            x, saved = run_layers(self.block.layers, x, tokens, taps)
            record = [(layer_ops, layer_saved, layer_taps)
                      for layer_ops, layer_saved, layer_taps in zip(ops, saved, taps)]
        else:
            x = run_layers(self.block.layers, x, tokens)
        if self.is_last:                 # returns the per-microbatch loss scalar
            if not deferred:
                if CANON_MASK and not torch.is_grad_enabled():
                    # CANON_MASK, validation: [plain, masked] summed losses (the plain one as without the option)
                    return torch.stack([self.head_loss(x, targets).float(), self.canon_loss(x, targets, tokens)])
                return self.head_loss(x, targets)
            head_taps = make_taps([self.proj], x.shape[:-1], x.dtype, x.device)
            loss, head_saved = self.head_loss(x, targets, head_taps)
            deferred_dw["records"].append(((wire_message["step"], wire_message["microbatch"]),
                                           record + [([self.proj], head_saved, head_taps)]))
            return loss
        if deferred:
            deferred_dw["records"].append(((wire_message["step"], wire_message["microbatch"]), record))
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


def order_costs(num_stages: int, rows: int, k: int, forward_rates, gradient_rates, recompute, dx_first: bool,
                device: str = "cuda", defer_taps: bool = False) -> dict:
    """The cost model of fifo_programs, per device, from measured action times of this configuration (ms per 64-row
    microbatch: stage 0 F and B with its recomputation, a middle stage's F with taps, B_dx and W, the last stage's
    F, B_dx and W; codec encode and decode per message; host / sync time per action, fitted to the measured step
    time; one optimizer step):
    "cuda" (8 x H100): stage 0 13.22 / 35.75, middle 14.5 / 18.1 / 7.44, last 29.34 / 32.43 / 20.02, codec
    2.05 / 1.17 ms, host 0.65 ms, optimizer 12.8 ms;
    "rocm" (the ROCm development GPUs): stage 0 45.85 / 145.38, middle 48.69 / 80.75 / 22.1, last 133.52 / 154.44 /
    93.86, codec 2.4 / 1.9 ms, host 7.8 ms, optimizer 30 ms. On ROCm the runner waits for the whole device after
    every pass (ACTION_SYNC), so a receive posted earlier than the real times would make it wait for its sender: the
    receive places must follow the device's own timing.
    A recomputing stage runs its forward pass again before its backward pass and defers no weight gradients (stage 0
    without recomputation: B - F with the middle's dX share). defer_taps (DEFER_TAPS): the stream convs' tap sums
    move from dX to W on the deferring stages, 2 ms (cuda) / 5.8 ms (rocm) per backward pass. The wire bytes: k
    coordinates per token at each boundary's rate plus 0.04 bits of side information. Orders computed under other
    cost models (compute x 1/3 to x 1/5, codec x 2, host 3 ms) run within 0.1 % of each other on all of them, so the
    model only has to be roughly right."""
    assert device in ("cuda", "rocm"), device
    model = dict(cuda=dict(first=(13.22, 35.75), middle=(14.5, 18.1, 7.44), last=(29.34, 32.43, 20.02),
                           encode=2.05e-3, decode=1.17e-3, host=0.65e-3, optimizer=12.8e-3, taps=2.0),
                 rocm=dict(first=(45.85, 145.38), middle=(48.69, 80.75, 22.1), last=(133.52, 154.44, 93.86),
                           encode=2.4e-3, decode=1.9e-3, host=7.8e-3, optimizer=30e-3, taps=5.8))[device]
    scale = rows / 64 / 1000            # ms per 64-row microbatch -> s per microbatch
    first_f, first_b = model["first"]
    middle = model["middle"]
    stages = [(first_f, first_b - first_f - middle[2], middle[2])] + [middle] * (num_stages - 2) + [model["last"]]
    forward, backward, dx_share = [], [], []
    for stage, (f, b_dx, w) in enumerate(stages):
        forward.append(f * scale)
        if stage in recompute or not dx_first:
            backward.append((b_dx + w + f * (stage in recompute)) * scale)
            dx_share.append(1.0)
        else:
            shift = model["taps"] if defer_taps else 0.0
            backward.append((b_dx + w) * scale)
            dx_share.append((b_dx - shift) / (b_dx + w))
    tokens = rows * 1024
    return dict(forward=forward, backward=backward, dx_share=dx_share, encode=model["encode"],
                decode=model["decode"], host=model["host"], optimizer=model["optimizer"],
                forward_bytes=[tokens * k * (float(v) + 0.04) / 8 for v in forward_rates],
                gradient_bytes=[tokens * k * (float(v) + 0.04) / 8 for v in gradient_rates])


def fifo_programs(num_steps: int, num_microbatches: int, extra: int, costs: dict) -> list:
    """ACTION_ORDER "fifo<extra>": every rank's order of the passes of a segment of num_steps
    steps, with the place of every send and receive in it.

    The order is a dynamic FIFO order with a last-stage rule,
    simulated with the cost model `costs` (order_costs) and the
    frozen meter's wire (one inbound wire per rank shared by both legs, billed in the order the rank consumes its
    messages; a message occupies it 8 bytes / 200e6 + 0.05 s from max(wire free, the sender's stamp)): a free rank
    runs, among the passes whose input has been stamped, the one stamped first (a backward pass on ties), with at most
    num_stages - rank + extra microbatches in flight (1F1B keeps num_stages - rank); the last stage runs each backward
    pass right after its forward pass. The runner's math binds it: forward passes in stream order, backward passes in
    stream order, a fresh forward pass of step k (microbatch >= num_stages - 1 - rank; all of them on the last stage)
    after the rank's update of step k - 1, a stale one after its update of step k - 2. So every forward pass runs on
    the same weight copy as in the 1F1B order, each leg of every link carries the same messages in the same order
    (both ends of each codec see the same message sequence) and the gradients accumulate in the same order: the
    computed values are those of the 1F1B order.

    Returns per rank a list of (what, kind, index): what is "recv" (post the receive of that message), "run" (the
    pass) or "send" (post the send of the message the pass produced); kind "F" or "B"; index = step in the segment *
    num_microbatches + microbatch. A message's receive sits at the simulated time its sender stamps it, its send
    right after the pass that produced it, and every rank's items are in simulated time order (ties: messages before
    passes, forward messages first, then by index). Both ends of a link thus post that link's operations in the same
    order (the same stamps, sorted the same way), which makes one-message-at-a-time p2p deadlock-free whatever the
    real times are: a rank stuck on its earliest unfinished operation on one link waits for the neighbour on that
    link, which can then only be stuck on an operation on its other link, and so on away from the first rank, which
    ends at the first or last stage.
    """
    num_stages = len(costs["forward"])
    M = num_microbatches
    total = num_steps * M
    cap = [num_stages - r + extra for r in range(num_stages)]
    host = [0.0] * num_stages            # when each rank is free
    wire = [0.0] * num_stages            # when each rank's inbound wire is free
    stamps = {}                          # (kind, index, receiving rank) -> stamp of a message not yet consumed
    done_f, done_b = [0] * num_stages, [0] * num_stages
    step_b = [[0] * num_steps for _ in range(num_stages)]
    updates = [0] * num_stages           # steps of the segment whose update this rank has done
    items = [[] for _ in range(num_stages)]

    def options(r):
        out = []
        f, b = done_f[r], done_b[r]
        if f < total and f - b < cap[r]:
            s, m = divmod(f, M)
            fresh = r == num_stages - 1 or m >= num_stages - 1 - r
            if updates[r] >= (s if fresh else s - 1):
                if r == 0:
                    out.append((host[r], 1, "F"))
                elif ("F", f, r) in stamps:
                    out.append((stamps[("F", f, r)], 1, "F"))
        if b < f and ("B", b, r) in stamps:
            out.append((stamps[("B", b, r)], 0, "B"))
        return out

    for _ in range(2 * total * num_stages):
        best = None
        for r in range(num_stages):
            available = options(r)
            if available:
                t = max(host[r], min(o[0] for o in available))
                if best is None or t < best[0] - 1e-15:
                    best = (t, r, available)
        assert best is not None, "the action order deadlocks"
        t, r, available = best
        last = r == num_stages - 1           # the last stage's backward pass first, then FIFO
        kind = min((o[1] if last else 0,) + o for o in available if o[0] <= t + 1e-12)[3]
        index = done_f[r] if kind == "F" else done_b[r]
        inbound = (kind == "F" and r > 0) or (kind == "B" and r < num_stages - 1)
        if inbound:
            stamp = stamps.pop((kind, index, r))
            nbytes = costs["forward_bytes"][r - 1] if kind == "F" else costs["gradient_bytes"][r]
            wire[r] = max(wire[r], stamp) + 8 * (nbytes + 8) / 200e6 + 0.05
            arrival = wire[r]
            items[r].append((stamp, 0, kind, index, "recv"))
        else:
            arrival = stamps.pop((kind, index, r), 0.0)     # the last stage's backward pass: its own loss
        begin = max(host[r], arrival)
        items[r].append((begin, 1, kind, index, "run"))
        work = costs["host"] + (costs["decode"] if inbound else 0.0)
        if kind == "F":
            end = begin + work + costs["forward"][r] + (costs["encode"] if r < num_stages - 1 else 0.0)
            host[r] = end
            done_f[r] += 1
            if r < num_stages - 1:
                stamps[("F", index, r + 1)] = end
                items[r].append((end, 0, "F", index, "send"))
            else:
                stamps[("B", index, r)] = end
        else:
            backward = costs["backward"][r]
            stamp = begin + work + backward * costs["dx_share"][r] + (costs["encode"] if r > 0 else 0.0)
            host[r] = stamp + backward * (1.0 - costs["dx_share"][r])
            done_b[r] += 1
            if r > 0:
                stamps[("B", index, r - 1)] = stamp
                items[r].append((stamp, 0, "B", index, "send"))
            s = index // M
            step_b[r][s] += 1
            if step_b[r][s] == M:
                host[r] += costs["optimizer"]
                updates[r] = s + 1
    assert done_f == done_b == [total] * num_stages and not stamps
    return [[(what, kind, index) for _, _, kind, index, what in sorted(rank_items)] for rank_items in items]


def check_programs(programs: list, num_steps: int, num_microbatches: int, extra: int) -> None:
    """What the runner relies on, for every rank: each pass once, the forward passes in stream order and the backward
    passes in stream order, at most num_stages - rank + extra microbatches in flight, a fresh forward pass after the
    rank's update of the previous step and a stale one after the update before it, every inbound message posted before
    its pass and every outbound one after its pass; and both ends of every link post its messages in the same order."""
    num_stages = len(programs)
    M = num_microbatches
    total = num_steps * M
    for r, program in enumerate(programs):
        runs = {"F": 0, "B": 0}
        posted, ran = set(), set()
        updates = 0
        for what, kind, index in program:
            if what == "recv":
                assert (kind == "F" and r > 0) or (kind == "B" and r < num_stages - 1)
                assert (kind, index) not in posted
                posted.add((kind, index))
            elif what == "send":
                assert (kind == "F" and r < num_stages - 1) or (kind == "B" and r > 0)
                assert (kind, index) in ran
            else:
                assert index == runs[kind], f"rank {r}: {kind} {index} out of stream order"
                runs[kind] += 1
                if (kind == "F" and r > 0) or (kind == "B" and r < num_stages - 1):
                    assert (kind, index) in posted, f"rank {r}: {kind} {index} before its message is posted"
                if kind == "F":
                    s, m = divmod(index, M)
                    fresh = r == num_stages - 1 or m >= num_stages - 1 - r
                    assert updates >= (s if fresh else s - 1), f"rank {r}: forward {index} on the wrong weights"
                    assert runs["F"] - runs["B"] <= num_stages - r + extra
                else:
                    assert index < runs["F"]
                    if index % M == M - 1:
                        updates = index // M + 1
                ran.add((kind, index))
        assert runs == {"F": total, "B": total}
    for r in range(num_stages - 1):
        left = [(kind, index) for what, kind, index in programs[r]
                if (what, kind) in (("send", "F"), ("recv", "B"))]
        right = [(kind, index) for what, kind, index in programs[r + 1]
                 if (what, kind) in (("recv", "F"), ("send", "B"))]
        assert left == right, f"link {r}-{r + 1}: the two ends post its messages in different orders"


def dump_gradients(step, names, parameters) -> None:
    """Test hook (CANDIDATE_GRAD_DUMP): the gradients the optimizers are about to apply at step grad_dump_step."""
    if TEST["grad_dump"] and step == TEST["grad_dump_step"]:
        os.makedirs(TEST["grad_dump"], exist_ok=True)
        torch.save({name: p.grad.detach().float().cpu() for name, p in zip(names, parameters) if p.grad is not None},
                   os.path.join(TEST["grad_dump"], f"rank{rank}.pt"))


class TailAverage:
    """The tail-EMA readout (modded-nanogpt track 3 result #45) on this stage.

    An EMA of the optimizer's weights of the stage except the token embedding (the reference implementation's rule: names starting with
    "embed"), float32 as the weights: it starts as a copy of the weights after the update of step `start`, then
    ema += (theta - ema) / tau after every later update (the reference implementation's update_tail_average, operation for operation).
    A validation then evaluates (1 - lam) theta + lam ema (theta.lerp_(ema, lam), as the reference implementation) in the copy of the
    weights it runs, and puts theta back bit for bit. Nothing else reads the EMA, and it touches neither the weights
    the optimizers update nor their states, so the training is the same with and without it.
    """

    def __init__(self, names, master, start: int, tau: float, lam: float):
        self.names = [name for name in names if not name.startswith("embed")]
        self.parameters = [p for name, p in zip(names, master) if not name.startswith("embed")]
        self.start, self.tau, self.lam = start, tau, lam
        self.average = None
        self.saved = None

    @torch.no_grad()
    def update(self, step: int) -> None:
        """After the optimizer step of `step`."""
        if step == self.start:
            self.average = [p.data.clone() for p in self.parameters]
        elif step > self.start:
            for average, p in zip(self.average, self.parameters):
                average.add_(p.data - average, alpha=1 / self.tau)

    @torch.no_grad()
    def apply(self, module: nn.Module) -> None:
        """Replace the weights of `module` (a copy of the stage holding theta) by the readout."""
        own = dict(module.named_parameters())
        targets = [own[name] for name in self.names]
        self.saved = [(p, p.data.clone()) for p in targets]
        for average, p in zip(self.average, targets):
            p.data.lerp_(average, self.lam)

    @torch.no_grad()
    def restore(self) -> None:
        for p, data in self.saved:
            p.data.copy_(data)
        self.saved = None


class EmaNesterov:
    """EMA-Nesterov (modded-nanogpt track 3 result #39) on the optimizers' copy of this stage's weights: every stage
    its own parameters, no communication.

    E (`buffers`, zeros at the start) is an EMA, weight 1 - ema, of each parameter's per-step change W_{k+1} - W_k,
    with W_k the weights after the update of step k - 1 (`previous` keeps them), so the change includes the
    lookahead. The lookahead of step k, for start <= k < end, moves the weights by beta_k E, beta_k = beta * lr /
    initial_lr of the stage's first AdamW group as it stands when the lookahead runs (the learning rate of step
    k - 1); it is not undone. All of it in the parameters' dtypes (the bf16 token embedding has bf16 buffers).

    The runner keeps the order of the single-process reference (PipelineRunner._update): the update of step k,
    accumulate(), the tail EMA of W_{k+1}, then the lookahead of step k + 1 before the weight copy that step k + 1's
    forward passes use. At the end of a segment the lookahead waits for the next segment's start (run_segment), so a
    validation at step k + 1, and its tail-EMA readout, sees W_{k+1} without it, as in the reference, which
    validates before the lookahead.
    """

    def __init__(self, master, beta: float, ema: float, window, train_steps: int):
        assert beta >= 0 and 0 < ema < 1 and 0 <= window[0] < window[1] <= 1
        self.parameters = list(master)
        self.beta, self.ema = beta, ema
        # the first step with a lookahead and the end of the window
        self.start, self.end = round(window[0] * train_steps), round(window[1] * train_steps)
        with torch.no_grad():
            self.previous = [p.clone() for p in self.parameters]
            self.buffers = [torch.zeros_like(p) for p in self.parameters]
        self.applied = {}   # step -> beta_k of every lookahead applied (tests)

    @torch.no_grad()
    def apply(self, step: int, lr_ratio: float) -> bool:
        """The lookahead of `step` (before its forward passes): W += beta * lr_ratio * E inside the window."""
        if not (step + 1 > self.start and step < self.end):
            return False
        beta = self.beta * lr_ratio
        for p, buffer in zip(self.parameters, self.buffers):
            p.add_(buffer, alpha=beta)
        self.applied[step] = beta
        return True

    @torch.no_grad()
    def accumulate(self) -> None:
        """After the optimizers' update: E <- E.lerp(W - previous, 1 - ema), previous <- W."""
        for p, previous, buffer in zip(self.parameters, self.previous, self.buffers):
            look = p.add(previous, alpha=-1)
            buffer.lerp_(look, 1 - self.ema)
            previous.copy_(p)


class VersionedStage(nn.Module):
    """Stage module holding one or two copies of the stage's weights; `active` selects the copy that runs."""

    def __init__(self, versions):
        super().__init__()
        self.versions = nn.ModuleList(versions)
        self.active = 0
        self.is_first = versions[0].is_first
        self.is_last = versions[0].is_last

    def forward(self, *args, **kwargs):
        return self.versions[self.active](*args, **kwargs)


class PipelineRunner:
    """Run the training steps and the validation passes of this rank's stage with its own 1F1B loop.

    overlapped=True (from build_overlap_ssn.py): the steps between two validations form one continuous 1F1B pipeline.
    This rank processes the microbatches of all steps of a segment in the order of Schedule1F1B: num_stages -
    stage_index forward passes, then one backward and one forward alternately, then the remaining backward passes,
    with Schedule1F1B's send and receive batching. Because the forward passes of step k start before the backward
    passes of step k - 1 have finished, stages 0..6 compute step k with the weights they had before the update of
    step k - 1 (two copies, alternating between even and odd steps) and apply each step's gradient to the newest
    weights (the optimizers' own copy). With fresh_weights, stage s applies the update of step k - 1 as soon as its
    last backward pass of step k - 1 is done and runs the forward passes of step k that start after that,
    microbatches 7 - s ... M - 1, on the updated copy; microbatches 0 ... 6 - s still use the older copy. Each
    backward pass uses the copy of its forward pass, and the update of step k sums the gradients of both copies.
    The last stage starts step k only after its own update of step k - 1, so it keeps one copy. Chunk ids 0..2M-1
    alternate between even and odd steps. A segment ends drained, so no message is in flight across a validation.

    ACTION_ORDER "fifo<n>" replaces the 1F1B order and its fused send/receive batches by this
    rank's program for the segment (fifo_programs, computed before the clock starts): the passes in the dynamic FIFO
    order with n more microbatches in flight, each message's receive posted where its sender stamps it (one message
    per p2p call; both ends of a link post its operations in the same order, which keeps the serialized p2p of the
    process group deadlock-free), each send posted right after its pass and only waited for at the segment's end.
    Every forward pass uses the same copy as in the 1F1B order (the staleness check below still runs), each leg
    carries the same messages in the same order and the gradients accumulate in the same order: the same values.

    overlapped=False: one copy of the weights and one step per segment, which is Schedule1F1B's synchronous step.

    Before every action the runner tells the codecs which message they code (wire_message), and after every action
    it waits for the GPU (ROCm: compiled code running far ahead of the GPU crashes the runtime). It checks for every
    forward pass that the copy it uses is as many updates old as the schedule says (0 or 1).
    """

    def __init__(self, stage, stage_module, versions, master, optimizers, set_hparams, num_microbatches,
                 sequences_per_microbatch, setup_schedule, overlapped, fresh_weights, tail=None):
        assert num_microbatches >= stage.num_stages, "two weight copies need at least one microbatch per stage"
        assert len(versions) == (2 if overlapped and not stage.is_last else 1)
        assert overlapped or not fresh_weights
        self.stage = stage
        self.stage_module = stage_module
        self.versions = versions
        self.master = master
        self.optimizers = optimizers
        self.set_hparams = set_hparams
        self.num_microbatches = num_microbatches
        self.sequences_per_microbatch = sequences_per_microbatch
        self.setup_schedule = setup_schedule
        self.overlapped = overlapped
        self.fresh_weights = fresh_weights
        self.tail = tail                    # TailAverage (TAIL_EMA) or None
        self.ema_nesterov = None            # EmaNesterov (EMA_NESTEROV), set after construction
        self.segment_end = 0                # EMA_NESTEROV: the step at which the running segment ends
        self.names = None                   # the master parameters' names (test hooks)
        self.initialized = False
        # number of updates contained in the weights of each copy
        self.copy_updates = [0] * len(versions)
        self.step_losses = {}
        self.records = []
        self.order = None                   # ACTION_ORDER fifo<n>: (extra microbatches in flight, cost model)
        self.programs = {}                  # ACTION_ORDER fifo<n>: segment length -> this rank's program

    def prepare_programs(self, train_steps):
        """ACTION_ORDER fifo<n>: this rank's program (fifo_programs) for every segment length of the run, computed
        before the clock starts (the same deterministic simulation on every rank) and checked (check_programs)."""
        if ACTION_ORDER == "1f1b" or not self.overlapped:
            return
        extra = int(ACTION_ORDER[len("fifo"):])
        if CODEC == "ecsq":
            rates = [ECSQ_SETTINGS["forward_bits"], ECSQ_SETTINGS["gradient_bits"]]
        else:
            rates = [FORWARD_BITS, BACKWARD_BITS]
        rates = [list(v) if isinstance(v, (list, tuple)) else [v] * (self.stage.num_stages - 1) for v in rates]
        device_model = TEST["order_costs"] or ("rocm" if torch.version.hip is not None else "cuda")
        self.order = (extra, order_costs(self.stage.num_stages, self.sequences_per_microbatch, SSN_K, rates[0],
                                         rates[1], RECOMPUTE_STAGES, DX_FIRST, device_model, DEFER_TAPS))
        step = 0
        while step < train_steps:
            end = next_segment_end(step, train_steps)
            self._program(end - step)
            step = end

    def _program(self, num_steps):
        if num_steps not in self.programs:
            extra, costs = self.order
            programs = fifo_programs(num_steps, self.num_microbatches, extra, costs)
            check_programs(programs, num_steps, self.num_microbatches, extra)
            self.programs[num_steps] = programs[self.stage.stage_index]
        return self.programs[num_steps]

    def _rows(self, microbatch):
        return slice(microbatch * self.sequences_per_microbatch, (microbatch + 1) * self.sequences_per_microbatch)

    def _microbatch_inputs(self, inputs, targets, microbatch):
        rows = self._rows(microbatch)
        args = (inputs[rows],) if self.stage.is_first else ()
        kwargs = {} if self.stage.is_first else {"tokens": inputs[rows]}
        if self.stage.is_last:
            kwargs["targets"] = targets[rows]
        return args, kwargs

    def _message(self, step, microbatch, inputs, training, bypass=False):
        wire_message.update(step=step, microbatch=microbatch, tokens=inputs[self._rows(microbatch)],
                            training=training, bypass=bypass)

    @staticmethod
    def _sync():
        """After an action: wait for the GPU (ROCm: compiled code running far ahead of the GPU crashes the runtime)."""
        if ACTION_SYNC:
            torch.cuda.synchronize()

    def _start(self):
        """Wall clock at the start of an action. With the timing hook, first wait for the action's messages, so that
        the record separates the wait (ready - begin) from the work (end - ready)."""
        begin = time.time()
        if TEST["action_times"]:
            torch.cuda.synchronize()
        return begin, time.time()

    def _record(self, kind, step, microbatch, start):
        if TEST["action_times"]:
            begin, ready = start
            self.records.append(dict(rank=rank, kind=kind, step=step, microbatch=microbatch, begin=begin,
                                     ready=ready, end=time.time(), simulating=simulating))

    def _setup(self, inputs, targets):
        self.stage.has_backward = True
        self.stage.clear_runtime_states()
        args, kwargs = self._microbatch_inputs(inputs, targets, 0)
        wire_message.update(step=-1, microbatch=-1, tokens=inputs[self._rows(0)], training=False, bypass=False)
        self.setup_schedule._initialize_stage(args, kwargs, targets[:self.sequences_per_microbatch])
        self.initialized = True

    def _update(self, global_step):
        start = self._start()
        self.set_hparams(global_step)
        if len(self.versions) == 2:
            # the step's first microbatches ran on its own copy, the later ones (fresh_weights) on the other copy
            version = self.versions[global_step % 2]
            other = self.versions[(global_step + 1) % 2]
            for master_param, param, other_param in zip(self.master, version.parameters(), other.parameters()):
                gradients = [g for g in (param.grad, other_param.grad) if g is not None]
                master_param.grad = gradients[0] if len(gradients) == 1 else gradients[0] + gradients[1]
                param.grad = None
                other_param.grad = None
        if self.names is not None:
            dump_gradients(global_step, self.names, self.master)
        for optimizer in self.optimizers:
            optimizer.step()
        for master_param in self.master:
            master_param.grad = None
        if self.ema_nesterov is not None:
            # EMA_NESTEROV in the reference order: accumulate() after the inner optimizers, the tail EMA follows,
            # and the next step's lookahead comes before its forward passes, which inside a segment is now, before
            # the copy below takes the weights
            self.ema_nesterov.accumulate()
            if self.tail is not None:
                self.tail.update(global_step)   # TAIL_EMA: the weights after the update, without the lookahead
            if global_step + 1 < self.segment_end:
                self._lookahead(global_step + 1, at_segment_start=False)
        if len(self.versions) == 2:
            # this copy is free now; it runs step global_step + 2 with the weights after this update
            with torch.no_grad():
                for master_param, param in zip(self.master, version.parameters()):
                    param.copy_(master_param)
            self.copy_updates[global_step % 2] = global_step + 1
        else:
            self.copy_updates[0] = global_step + 1
        if self.tail is not None and self.ema_nesterov is None:
            self.tail.update(global_step)   # TAIL_EMA: after the update, with the update's own work
        self._sync()
        self._record("U", global_step, -1, start)
        if self.stage.is_last and global_step in self.step_losses:
            loss = float(self.step_losses.pop(global_step)) / batch_size
            if TEST["train_loss"]:
                print(f"step:{global_step + 1} train_loss:{loss:.5f}", flush=True)

    def _lookahead(self, step, at_segment_start):
        """EMA_NESTEROV: the lookahead of `step` on the optimizers' weights, with lr / initial_lr of the stage's first
        AdamW group as it is now (the learning rate of the previous step). At a
        segment's start the last update has already filled the copies, so the copies holding the weights of `step`
        (copy_updates == step: the one that the forward passes of `step` after the previous update use, both at step
        0) take the moved weights too; with one copy the stage runs the optimizers' weights themselves."""
        group = self.optimizers[0].param_groups[0]
        applied = self.ema_nesterov.apply(step, group["lr"] / group["initial_lr"])
        if applied and at_segment_start and len(self.versions) == 2:
            with torch.no_grad():
                for index, version in enumerate(self.versions):
                    if self.copy_updates[index] == step:
                        for master_param, param in zip(self.master, version.parameters()):
                            param.copy_(master_param)

    def run_segment(self, first_step, num_steps, train_loader):
        assert self.overlapped or num_steps == 1, "the synchronous runner takes one step at a time"
        batches = [next(train_loader) for _ in range(num_steps)]
        if not self.initialized:
            self._setup(*batches[0])
        if self.ema_nesterov is not None:
            # EMA_NESTEROV: the lookahead of the first step, which the end of the last segment left for now
            self.segment_end = first_step + num_steps
            self._lookahead(first_step, at_segment_start=True)
        stage = self.stage
        stage.has_backward = True
        stage.clear_runtime_states()
        M = self.num_microbatches
        total = num_steps * M
        warmup = min(total, stage.num_stages - stage.stage_index)
        losses = {}
        defer = self.versions[0].defer_dw
        assert not deferred_dw["records"], "weight gradients left over from an earlier segment"

        def chunk(index):
            return ((first_step + index // M) % 2) * M + index % M

        def forward(index):
            step_in_segment, microbatch = divmod(index, M)
            step = first_step + step_in_segment
            # the update of the previous step is done before forward passes of microbatches 7 - s and later
            late = self.fresh_weights and microbatch >= stage.num_stages - 1 - stage.stage_index
            copy_index = (step + int(late)) % len(self.versions)
            expected = 0 if (step == 0 or stage.is_last or not self.overlapped or late) else 1
            assert step - self.copy_updates[copy_index] == expected, (
                f"stage {stage.stage_index} step {step} microbatch {microbatch}: copy {copy_index} holds "
                f"{self.copy_updates[copy_index]} updates, expected staleness {expected}")
            self.stage_module.active = copy_index
            inputs, targets = batches[step_in_segment]
            args, kwargs = self._microbatch_inputs(inputs, targets, microbatch)
            self._message(step, microbatch, inputs, training=True)
            start = self._start()
            deferred_dw["record"] = True
            output = stage.forward_one_chunk(chunk(index), args, kwargs, save_forward_output=False)
            deferred_dw["record"] = False
            self._sync()
            self._record("F", step, microbatch, start)
            if stage.is_last:
                losses[index] = output
                self.step_losses[step] = self.step_losses.get(step, 0.0) + output.detach().float()

        def backward(index):
            step_in_segment, microbatch = divmod(index, M)
            step = first_step + step_in_segment
            self._message(step, microbatch, batches[step_in_segment][0], training=True)
            start = self._start()
            stage.backward_one_chunk(chunk(index), loss=losses.pop(index, None), last_backward=False)
            self._sync()
            self._record("B", step, microbatch, start)

        def weight_gradients(index):
            # DX_FIRST: the gradient of this microbatch is on its way; now its weight gradients
            if defer:
                start = self._start()
                flush_deferred_dw((first_step + index // M, index % M))
                self._sync()
                self._record("W", first_step + index // M, index % M, start)

        def after_backward(index):
            weight_gradients(index)
            if index % M == M - 1:
                self._update(first_step + index // M)

        if self.order is not None:
            # ACTION_ORDER fifo<n>: this rank's program (fifo_programs): every message's receive posted in time, one
            # message per p2p call, the sends never waited for before the segment ends (only the receives a pass
            # needs are); dX first: the weight gradients and the update right after the gradient is sent
            recv_works = {}
            send_works = []
            for what, kind, index in self._program(num_steps):
                if what == "recv":
                    ops = (stage.get_fwd_recv_ops if kind == "F" else stage.get_bwd_recv_ops)(chunk(index))
                    recv_works[(kind, index)] = _batch_p2p(ops, desc=f"{kind}_recv")
                elif what == "send":
                    ops = (stage.get_fwd_send_ops if kind == "F" else stage.get_bwd_send_ops)(chunk(index))
                    send_works = [work for work in send_works if not work.is_completed()]
                    send_works += _batch_p2p(ops, desc=f"{kind}_send")
                    if kind == "B":
                        after_backward(index)
                elif kind == "F":
                    _wait_batch_p2p(recv_works.pop(("F", index), []))
                    forward(index)
                else:
                    _wait_batch_p2p(recv_works.pop(("B", index), []))
                    backward(index)
                    if stage.is_first:
                        after_backward(index)
            assert not recv_works, sorted(recv_works)
            _wait_batch_p2p(send_works)
            return

        # warmup: forward passes only, sends fired except the last one
        fwd_index = 0
        bwd_index = 0
        send_work = []
        fwd_sends = []
        for _ in range(warmup):
            _wait_batch_p2p(_batch_p2p(stage.get_fwd_recv_ops(chunk(fwd_index)), desc="fwd_recv"))
            forward(fwd_index)
            _wait_batch_p2p(send_work)
            fwd_sends = stage.get_fwd_send_ops(chunk(fwd_index))
            if fwd_index != warmup - 1:
                send_work = _batch_p2p(fwd_sends, desc="fwd_send")
            fwd_index += 1

        # steady state: one backward, then one forward, sends fused with the next receive; an update runs while the
        # gradient it follows is already on its way
        while True:
            bwd_recvs = stage.get_bwd_recv_ops(chunk(bwd_index))
            _wait_batch_p2p(_batch_p2p(fwd_sends + bwd_recvs, desc="fwd_send_bwd_recv"))
            backward(bwd_index)
            bwd_sends = stage.get_bwd_send_ops(chunk(bwd_index))
            if fwd_index == total:
                send_work = _batch_p2p(bwd_sends, desc="bwd_send")
                after_backward(bwd_index)
                bwd_index += 1
                break
            fwd_recvs = stage.get_fwd_recv_ops(chunk(fwd_index))
            works = _batch_p2p(bwd_sends + fwd_recvs, desc="bwd_send_fwd_recv")
            after_backward(bwd_index)
            bwd_index += 1
            _wait_batch_p2p(works)
            forward(fwd_index)
            fwd_sends = stage.get_fwd_send_ops(chunk(fwd_index))
            fwd_index += 1

        # cooldown: the remaining backward passes, then drain
        while bwd_index < total:
            _wait_batch_p2p(_batch_p2p(stage.get_bwd_recv_ops(chunk(bwd_index)), desc="bwd_recv"))
            backward(bwd_index)
            _wait_batch_p2p(send_work)
            bwd_sends = stage.get_bwd_send_ops(chunk(bwd_index))
            send_work = _batch_p2p(bwd_sends, desc="bwd_send")
            after_backward(bwd_index)
            bwd_index += 1
        _wait_batch_p2p(send_work)

    def evaluate(self, val_inputs, val_targets, step, bypass):
        """Summed validation loss (on the last stage; zero elsewhere) with the newest weights."""
        rows_per_batch = batch_size // 1024
        if not self.initialized:
            self._setup(val_inputs[:rows_per_batch], val_targets[:rows_per_batch])
        stage = self.stage
        stage.has_backward = False
        self.stage_module.active = max(range(len(self.versions)), key=lambda v: self.copy_updates[v])
        assert self.copy_updates[self.stage_module.active] == step
        total = torch.zeros((2,) if CANON_MASK else (), device=device)     # CANON_MASK: [plain, masked]
        # VAL_CONTEXT carry: the validation microbatches run in row order on every stage, each continuing the last
        val_stream.update(active=bool(VAL_CONTEXT) and not val_stream["off"], tokens=None)
        val_stream["carry"].clear()
        with torch.no_grad():
            for i in range(val_tokens // batch_size):
                inputs = val_inputs[i * rows_per_batch:(i + 1) * rows_per_batch]
                targets = val_targets[i * rows_per_batch:(i + 1) * rows_per_batch]
                send_work = []
                for microbatch in range(self.num_microbatches):
                    _wait_batch_p2p(_batch_p2p(stage.get_fwd_recv_ops(microbatch), desc="fwd_recv"))
                    args, kwargs = self._microbatch_inputs(inputs, targets, microbatch)
                    self._message(step, microbatch, inputs, training=False, bypass=bypass)
                    output = stage.forward_one_chunk(microbatch, args, kwargs, save_forward_output=False)
                    self._sync()
                    _wait_batch_p2p(send_work)
                    send_work = _batch_p2p(stage.get_fwd_send_ops(microbatch), desc="fwd_send")
                    if stage.is_last:
                        total += output.float()
                _wait_batch_p2p(send_work)
        val_stream.update(active=False, tokens=None)
        val_stream["carry"].clear()
        wire_message.update(training=False, bypass=False)
        stage.has_backward = True
        stage.clear_runtime_states()
        return total

    def write_records(self):
        if TEST["action_times"] and self.records:
            directory = Path(TEST["action_times"])
            directory.mkdir(parents=True, exist_ok=True)
            with open(directory / f"rank{rank}.jsonl", "w") as file:
                for record in self.records:
                    file.write(json.dumps(record) + "\n")


def is_validation_step(step, train_steps):
    """Whether the frozen loop validates at this step (the same rule as its val cadence)."""
    frequency = 10 if WAN_MODE == "on" else (125 if step / train_steps < 0.9 else 25)
    return step == train_steps or step % frequency == 0


def next_segment_end(step, train_steps):
    """First step after `step` at which the pipeline must be drained: a validation, an extra test validation or the
    test stop."""
    stops = [s for s in TEST["extra_eval_steps"] + [TEST["stop_step"]] if s > step]
    for candidate in range(step + 1, train_steps + 1):
        if is_validation_step(candidate, train_steps) or candidate in stops:
            return candidate
    raise ValueError(f"no validation after step {step}")


def stage_parameter_name(name, stage_index):
    """Name in GPTStage of stage `stage_index` of the full model's parameter `name`, None if another stage owns it."""
    if name.startswith("blocks."):
        _, index, rest = name.split(".", 2)
        return "block." + rest if int(index) == stage_index else None
    if name.startswith("embed."):
        return name if stage_index == 0 else None
    return name if stage_index == NUM_LAYERS - 1 else None


@torch.no_grad()
def initialize_stage(stage_module, stage_index):
    """Initialize the stage's parameters.

    INIT == "reference": exactly as the reference implementation, which initializes the whole model on one device,
    parameter by parameter in its order, from the default generator: every rank replays all of those calls, on
    scratch tensors for the other stages' parameters, and keeps its own. INIT == "stage": the baseline's loop over the
    stage alone. The rule per parameter is the baseline's: output projections zero, embedding N(0, 1), other weights
    N(0, 0.33 / fan_in), biases zero, gains one (drawn as N(1, 0), which advances the generator).
    CPU_INIT_SEED (INIT == "reference"): every draw is float32 on a CPU generator of its own, copied into the weight
    (init_normal), so the initial weights do not depend on the GPU type; the other stages' draws only advance that
    generator.
    """
    generator = None if CPU_INIT_SEED is None else torch.Generator().manual_seed(CPU_INIT_SEED)

    def init_normal(w, shape, mean=0.0, std=1.0):
        """The reference init_normal; w None: a draw for another stage's parameter (CPU_INIT_SEED)."""
        if generator is None:
            return w.normal_(mean=mean, std=std)
        draw = torch.empty(shape, dtype=torch.float32).normal_(mean=mean, std=std, generator=generator)
        return None if w is None else w.copy_(draw)

    own = dict(stage_module.named_parameters())
    if INIT == "reference":
        with torch.device("meta"):
            full = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM)
        parameters = [(name, stage_parameter_name(name, stage_index), p) for name, p in full.named_parameters()]
    else:
        parameters = [(name, name, p) for name, p in own.items()]
    done = set()
    for name, local, p in parameters:
        target = own[local].data if local is not None else None
        draws = name.endswith("gains") or (name.endswith("weight") and "proj" not in name)
        if target is None and not draws:
            continue
        if target is not None:
            w = target
        else:   # another stage's parameter: a scratch tensor to advance the device generator, or no tensor at all
            w = torch.empty(p.shape, dtype=p.dtype, device=device) if generator is None else None
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                init_normal(w, p.shape)  # default torch init
            else:
                init_normal(w, p.shape, std=0.33**0.5 / p.shape[-1]**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            init_normal(w, p.shape, mean=1, std=0)
        elif name.endswith("xsa_alpha"):                                  # XSA: zero at init, as the reference implementation
            w.zero_()
        elif name.endswith("conv_tap1") or name.endswith("conv_tap2"):   # QKV_CONV: identity at init, as the reference implementation
            w.zero_()
        elif name.endswith("conv_tap0"):
            w.fill_(1.0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")
        if local is not None:
            done.add(local)
    assert done == set(own), sorted(set(own) - done)


def report_memory(step):
    """Print every rank's peak GPU memory since the start, allocated by tensors and reserved by the caching allocator
    (allocated plus its cached free blocks; rank 0 prints)."""
    peak = torch.tensor([torch.cuda.max_memory_allocated(device) / 1e9, torch.cuda.max_memory_reserved(device) / 1e9],
                        device=device)
    peaks = [torch.zeros_like(peak) for _ in range(world_size)]
    dist.all_gather(peaks, peak)
    print0(f"step:{step} peak_memory_gb:" + ",".join(f"{float(p[0]):.1f}" for p in peaks), console=True)
    print0(f"step:{step} peak_reserved_gb:" + ",".join(f"{float(p[1]):.1f}" for p in peaks), console=True)


def report_codecs(step):
    """Print the realized rates of the stateful codecs since the last report (ecsq_report of every rank, which covers
    the legs that rank sends on; rank 0 prints)."""
    if CODEC != "ecsq":
        return
    texts = [None] * world_size
    dist.all_gather_object(texts, ecsq_report())
    for source, text in enumerate(texts):
        for line in text.splitlines():
            print0(f"step:{step} rank {source} {line}", console=True)


def report_wire(step):
    """Timing runs: the billed bytes per token so far, by the formula of the frozen steady-state line (which prints it
    only once the step time is steady)."""
    if WAN_MODE != "on":
        return
    wire = torch.tensor([float(stage.wire_bits)], dtype=torch.float64, device=device)
    dist.all_reduce(wire)   # each rank counts only its own inbound wire
    print0(f"step:{step} billed_bytes_per_token:{wire.item() / 8 / (world_size - 1) / (batch_size * step):.1f}",
           console=True)


def warm_up_codecs(shape):
    """Compile the codecs' GPU kernels before the clock starts (Triton compiles on the first call): two scratch ends of
    a link code synthetic messages of the pipeline's shape (both legs, two steps, so the end-of-step updates, the
    graph captures and replays and the entropy coder all run). The rank's real links, their state and their statistics
    are untouched; the random numbers come from a generator of their own."""
    generator = torch.Generator(device=device).manual_seed(20261016)
    low, high = EcsqLink(0), EcsqLink(0)
    sender, receiver = EcsqLegCodec(low, "forward"), EcsqLegCodec(high, "forward")
    flat = torch.zeros(sender.payload_bytes(shape), dtype=torch.uint8, device=device)
    for step in range(2):
        for microbatch in range(2):
            tokens = torch.randint(0, VOCAB_SIZE, shape[:2], generator=generator, device=device)
            tokens[:, ::97] = END_OF_TEXT
            x = torch.randn(shape, generator=generator, device=device).to(torch.bfloat16)
            g = (torch.randn(shape, generator=generator, device=device) * 1e-3).to(torch.bfloat16)
            message = dict(step=step, microbatch=microbatch, tokens=tokens, training=True, bypass=False)
            flat.zero_()
            used = low.forward_encode(x, flat, message)
            flat[used:] = 0
            high.forward_decode(flat, shape, message)
            flat.zero_()
            used = high.gradient_encode(g, flat, message)
            flat[used:] = 0
            low.gradient_decode(flat, shape, message)
    del low, high, sender, receiver, flat
    torch.cuda.synchronize()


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

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if len(state) == 0:
                    state["momentum"] = torch.zeros_like(p)
                # mu as a tensor: the momentum warmup must not retrigger compilation
                update = muon_update(p.grad, state["momentum"], mu=p.new_tensor(group["mu"]))
                if MUON_VARIANT == "normuon":   # NorMuon (normuon_rebalance)
                    update = normuon_rebalance(update, state)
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
# test hook: cap this process's share of the GPU (tests on GPUs shared with other jobs)
if TEST["memory_gb"] > 0:
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, TEST["memory_gb"] * 1e9 / torch.cuda.get_device_properties(device).total_memory), device)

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
mbs = 64                   # sequences per microbatch
n_microbatches = batch_size // 1024 // mbs
# ===== FROZEN: the data — do not edit this line =====
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))
# ===== END FROZEN =====

print0("candidate settings: " + json.dumps(dict(
    k=SSN_K, layers_per_stage=LAYERS_PER_STAGE, mlp_width=FFN_HIDDEN, attention_rows=ATTENTION_ROWS,
    window=ATTENTION_WINDOW, schedule=SCHEDULE, fresh_weights=FRESH_WEIGHTS, microbatches=n_microbatches, mbs=mbs,
    eval_mode=EVAL_MODE, init=INIT, cpu_init_seed=CPU_INIT_SEED, recompute_stages=sorted(RECOMPUTE_STAGES),
    cooldown_frac=COOLDOWN_FRAC,
    dx_first=DX_FIRST, defer_taps=DEFER_TAPS, action_sync=ACTION_SYNC, action_order=ACTION_ORDER, key_offset=KEY_OFFSET,
    qkv_conv=QKV_CONV, canon=CANON, xsa=XSA,
    attn_gate=ATTN_GATE, tail_ema=TAIL_EMA, val_context=VAL_CONTEXT, canon_mask=CANON_MASK,
    muon_variant=MUON_VARIANT,
    normuon_beta2=NORMUON_BETA2 if MUON_VARIANT == "normuon" else None,
    ema_nesterov=EMA_NESTEROV,
    codec=CODEC, forward_bits=FORWARD_BITS, backward_bits=BACKWARD_BITS, gradient_rounding=GRADIENT_ROUNDING,
    hadamard=HADAMARD, ecsq=(dict(ECSQ_SETTINGS, coder=ENTROPY_CODER.name) if CODEC == "ecsq" else None),
    test={key: value for key, value in TEST.items() if value not in (-1, 0, 0.0, "", [], False)
          and (key != "codec_hash_dir" or TEST["codec_hash_every"] > 0)
          and not (key in ("codec_graphs", "codec_triton", "tap_triton") and value is True)}), default=str),
    console=True)

model = GPT(vocab_size=VOCAB_SIZE, num_layers=NUM_LAYERS, model_dim=MODEL_DIM)
# ===== FROZEN: parameter cap — do not edit between these markers =====
BASELINE_PARAMS = 203_828_352
num_params = sum(p.numel() for p in model.parameters())
print0(f"total params: {num_params:,} (baseline {BASELINE_PARAMS:,})", console=True)
assert num_params <= BASELINE_PARAMS, f"rule 1: {num_params:,} params exceeds the baseline {BASELINE_PARAMS:,}"
# ===== END FROZEN =====
assert len(model.blocks) == world_size, "one stage (= LAYERS_PER_STAGE layers) per rank"
ssn_setup()  # seed-derived constants, identical on every rank and every trial
# the codecs of this rank's two boundaries (the other end of each link builds the same ones)
codecs.update({(direction, boundary): make_codec(direction, boundary)
               for direction in ("forward", "gradient") for boundary in (rank - 1, rank)
               if 0 <= boundary < world_size - 1})
assert SCHEDULE != "sync" or not any(codec.stateful for codec in codecs.values()), \
    "torch's Schedule1F1B does not tell the codecs which message they code"
# keep only this rank's stage on the device. Every rank owns disjoint params
first_version = GPTStage(model, rank, world_size).cuda()
del model
# overlapped: stages 0..6 compute step k with the weights of step k - 1, so they keep two copies of their weights
num_versions = 2 if SCHEDULE == "overlapped" and rank < world_size - 1 else 1
versions = [first_version] + [copy.deepcopy(first_version) for _ in range(num_versions - 1)]
for version in versions:
    # one graph per transformer layer and one for the head and loss, as in the reference implementation
    for layer in version.block.layers:
        layer.compile(dynamic=False)
    if version.is_last:
        version.head_loss = torch.compile(version.head_loss, dynamic=False)
stage_mod = VersionedStage(versions)
# Declared wire shapes. None means shape inference.
stage_in, stage_out = None, None
# ===== FROZEN: meter wrapper — do not edit between these markers =====
stage = SimPipelineStage(stage_mod, rank, world_size, device, input_args=stage_in, output_args=stage_out)
# ===== END FROZEN =====
if SCHEDULE == "sync":
    schedule = Schedule1F1B(stage, n_microbatches=n_microbatches,
                            loss_fn=lambda out, tgt: out,
                            scale_grads=False)
else:
    # Schedule1F1B only sets up the stage, for 2 * n_microbatches chunk ids (two steps in flight)
    setup_schedule = Schedule1F1B(stage, n_microbatches=2 * n_microbatches,
                                  loss_fn=lambda out, tgt: out,
                                  scale_grads=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1
codecs_warm = False

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # Fewer steps reduce T as long as the run still reaches 3.276
    train_steps = 2900

    # initialize model parameters
    initialize_stage(versions[0], rank)
    for version in versions[1:]:
        for source, target in zip(versions[0].parameters(), version.parameters()):
            target.data.copy_(source.data)
    if TEST["init_digests"]:
        # test hook: per-tensor digests of the initial weights (compare runs on different GPU types, CPU_INIT_SEED)
        digests = {name: _digest(p) for name, p in versions[0].named_parameters()}
        os.makedirs(TEST["init_digests"], exist_ok=True)
        with open(os.path.join(TEST["init_digests"], f"rank{rank}.jsonl"), "w") as file:
            for name, digest in digests.items():
                file.write(json.dumps(dict(rank=rank, name=name, digest=digest)) + "\n")
        combined = hashlib.blake2b("".join(digests.values()).encode(), digest_size=8).hexdigest()
        print(f"init digest rank {rank}: {combined} ({len(digests)} tensors)", flush=True)
    # the optimizers update their own copy; a weight copy receives it whenever it is free
    parameter_names = [name for name, _ in versions[0].named_parameters()]
    if num_versions == 1:
        master = list(versions[0].parameters())
    else:
        master = [nn.Parameter(p.detach().clone()) for p in versions[0].parameters()]
    master_by_name = dict(zip(parameter_names, master))

    # create the optimizer(s): stage-conditional groups
    adamw_groups = []
    if stage_mod.is_first:
        adamw_groups.append(dict(params=[master_by_name["embed.weight"]], lr=0.525))
    if stage_mod.is_last:
        adamw_groups.append(dict(params=[master_by_name["proj.weight"]], lr=0.003))
    adamw_groups.append(dict(params=[p for p in master if p.ndim < 2], lr=0.01125))
    optimizer1 = AdamW(adamw_groups, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([master_by_name[name] for name in parameter_names
                       if name.startswith("block.") and master_by_name[name].ndim >= 2],
                      lr=0.02, weight_decay=0.05)
    optimizers = [optimizer1, optimizer2]
    # every stage param in exactly one optimizer
    opt_params = [p for opt in optimizers for group in opt.param_groups for p in group["params"]]
    assert len(opt_params) == len(set(opt_params))
    assert set(opt_params) == set(master)
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    # TAIL_EMA: the tail-EMA readout of this stage's weights (each stage its own, no communication)
    tail = TailAverage(parameter_names, master, **TAIL_EMA) if TAIL_EMA else None
    # EMA_NESTEROV: the EMA-Nesterov lookahead of this stage's weights (each stage its own, no communication)
    ema_nesterov = EmaNesterov(master, train_steps=train_steps, **EMA_NESTEROV)

    # learning rate schedule: decay from the start
    def set_hparams(step, cooldown_frac=COOLDOWN_FRAC):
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

    if CODEC == "ecsq" and not codecs_warm:
        warm_up_codecs((mbs, 1024, SSN_K))
        codecs_warm = True
    if SCHEDULE != "sync":
        runner = PipelineRunner(stage, stage_mod, versions, master, optimizers, set_hparams, n_microbatches, mbs,
                                setup_schedule, overlapped=SCHEDULE == "overlapped", fresh_weights=FRESH_WEIGHTS,
                                tail=tail)
        runner.names = parameter_names
        runner.ema_nesterov = ema_nesterov
        runner.prepare_programs(train_steps)   # ACTION_ORDER fifo<n>: the programs, before the clock starts
    if CANON_MASK and rank == world_size - 1 and canon["packed"] is None:
        # the last stage's canonical-pair mask, built before the clock starts (the other ranks wait at its barrier)
        begin = time.perf_counter()
        canon["packed"] = torch.from_numpy(canon_mask_from_blob(VOCAB_SIZE)).to(device)
        canon["shifts"] = torch.arange(8, dtype=torch.uint8, device=device)
        print(f"canon mask: {tuple(canon['packed'].shape)} uint8 on the last stage, built in "
              f"{time.perf_counter() - begin:.1f} s", flush=True)

    def validate(step, bypass):
        """Summed validation loss (on the last rank, zero elsewhere), through the codecs or bypassing them. CANON_MASK:
        the masked softmax's loss; the plain softmax's printed first (unmasked_loss)."""
        if SCHEDULE != "sync":
            total = runner.evaluate(val_inputs, val_targets, step, bypass)
            if not CANON_MASK:
                return total
            dist.broadcast(total, src=world_size - 1)
            print0(f"step:{step}/{train_steps} unmasked_loss:{total[0].item() / val_tokens:.5f}", console=True)
            return total[1].clone()
        wire_message.update(training=False, bypass=bypass)
        total = torch.zeros((), device=device)
        with torch.no_grad():
            assert val_tokens % batch_size == 0
            for i in range(val_tokens // batch_size):
                sl = slice(i * batch_size // 1024, (i + 1) * batch_size // 1024)
                if stage_mod.is_first:
                    schedule.eval(val_inputs[sl])
                elif stage_mod.is_last:
                    losses = []  # filled with the per-microbatch losses
                    schedule.eval(target=val_targets[sl], losses=losses, targets=val_targets[sl],
                                  tokens=val_inputs[sl], return_outputs=False)
                    total += sum(l.float() for l in losses)
                else:
                    schedule.eval(tokens=val_inputs[sl])
        wire_message.update(bypass=False)
        return total

    def training_state():
        """TAIL_EMA test hook: digests of every weight copy and of the optimizer states."""
        tensors = list(master) + [p for version in versions for p in version.parameters()]
        tensors += [value for opt in optimizers for state in opt.state.values() for value in state.values()
                    if torch.is_tensor(value)]
        tensors += ema_nesterov.previous + ema_nesterov.buffers   # EMA_NESTEROV
        return [_digest(t) for t in tensors]

    def scored_validate(step, bypass):
        """validate(); with the VAL_CONTEXT test hook (CANDIDATE_VAL_CONTEXT_COMPARE=1) also the same readout, same
        weights, in streams of ATTENTION_ROWS rows (the validation without the option), printed with both times."""
        if not (VAL_CONTEXT and TEST["val_context_compare"]):
            return validate(step, bypass)
        begin = time.perf_counter()
        scored_val_loss = validate(step, bypass)
        middle = time.perf_counter()
        val_stream["off"] = True
        try:
            rows_val_loss = validate(step, bypass)
        finally:
            val_stream["off"] = False
        end = time.perf_counter()
        dist.broadcast(rows_val_loss, src=world_size - 1)
        print0(f"step:{step}/{train_steps} rows{ATTENTION_ROWS}_val_loss:{rows_val_loss.item() / val_tokens:.5f} "
               f"validation_seconds: carry {middle - begin:.1f}, rows{ATTENTION_ROWS} {end - middle:.1f}", console=True)
        return scored_val_loss

    def readout_validate(step, bypass):
        """The scored validation: with TAIL_EMA, once the EMA has started, of the readout (the plain weights' loss
        printed first with CANDIDATE_PLAIN_VAL=1); the weights the validation runs (the newest copy) get the readout
        and get theta back after it."""
        if tail is None or tail.average is None:
            return scored_validate(step, bypass)
        if TEST["plain_val"]:
            begin = time.perf_counter()
            plain_val_loss = validate(step, bypass)
            dist.broadcast(plain_val_loss, src=world_size - 1)
            seconds = time.perf_counter() - begin
            label = "plain_codec_val_loss" if EVAL_MODE == "both" and not bypass else "plain_val_loss"
            print0(f"step:{step}/{train_steps} {label}:{plain_val_loss.item() / val_tokens:.5f} "
                   f"validation_seconds:{seconds:.1f}", console=True)
        before = training_state() if TEST["tail_check"] else None
        newest = versions[0] if SCHEDULE == "sync" else versions[max(range(len(versions)),
                                                                       key=lambda v: runner.copy_updates[v])]
        if TEST["tail_check"]:
            # the copy the validation runs holds theta, the optimizers' weights, bit for bit
            assert all(torch.equal(p, m) for p, m in zip(newest.parameters(), master)), "newest copy is not theta"
        tail.apply(newest)
        try:
            readout_val_loss = scored_validate(step, bypass)
        finally:
            tail.restore()
        if before is not None:
            assert training_state() == before, "the tail-EMA readout changed the training state"
        return readout_val_loss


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
    segment_end = 0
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
            if EVAL_MODE == "both":
                codec_val_loss = readout_validate(step, bypass=False)
                dist.broadcast(codec_val_loss, src=world_size - 1)
                print0(f"step:{step}/{train_steps} codec_val_loss:{codec_val_loss.item() / val_tokens:.5f}",
                       console=True)
            val_loss = readout_validate(step, bypass=EVAL_MODE != "codec")
            if step > 0:
                # reports while the clock is stopped
                report_memory(step)
                report_codecs(step)
                report_wire(step)
                write_codec_hashes()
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
        if step in TEST["extra_eval_steps"] and not is_validation_step(step, train_steps):
            # (test hook: always the plain weights)
            for bypass in ([False, True] if EVAL_MODE == "both" else [EVAL_MODE != "codec"]):
                extra_val_loss = validate(step, bypass=bypass)
                dist.broadcast(extra_val_loss, src=world_size - 1)
                print0(f"step:{step}/{train_steps} extra_{'clean' if bypass else 'codec'}_val_loss:"
                       f"{extra_val_loss.item() / val_tokens:.5f}", console=True)
        if step > 0 and step == TEST["stop_step"] and not is_validation_step(step, train_steps):
            report_memory(step)
            report_codecs(step)
            write_codec_hashes()
        if step == TEST["stop_step"]:
            print0(f"stopped after step {step} (CANDIDATE_STOP_STEP)", console=True)
            break

        # --------------- TRAINING SECTION -----------------
        if SCHEDULE == "sync":
            inputs, targets = next(train_loader)
            wire_message.update(step=step, microbatch=-1, tokens=None, training=True, bypass=False)
            losses = []
            if stage_mod.is_first:
                schedule.step(inputs)
            elif stage_mod.is_last:
                # targets= and tokens= are microbatched by the schedule into GPTStage.forward
                schedule.step(target=targets, targets=targets, tokens=inputs, losses=losses, return_outputs=False)
            else:
                schedule.step(tokens=inputs)
            wire_message.update(training=False)
            if step == 0:
                for name, p in stage_mod.named_parameters():
                    assert p.grad is not None, name
            # set optimization hyperparameters and take a step
            set_hparams(step)
            dump_gradients(step, parameter_names, master)
            for opt in optimizers:
                opt.step()
            if tail is not None:
                tail.update(step)
            stage_mod.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if TEST["train_loss"] and stage_mod.is_last:
                print(f"step:{step + 1} train_loss:{float(sum(l.float() for l in losses)) / batch_size:.5f}", flush=True)
            approx_training_time = training_time + (time.perf_counter() - t0)
            print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
                   + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)
        elif step == segment_end:
            # the steps up to the next validation run as one segment: one continuous pipeline (overlapped) or one
            # synchronous step at a time
            segment_end = next_segment_end(step, train_steps) if SCHEDULE == "overlapped" else step + 1
            runner.run_segment(step, segment_end - step, train_loader)
            approx_training_time = training_time + (time.perf_counter() - t0)
            print0(f"step:{segment_end}/{train_steps} train_time:{approx_training_time:.3f}s"
                   + f" step_avg:{1000*approx_training_time/segment_end:.2f}ms", console=True, log=False)

    if SCHEDULE != "sync":
        runner.write_records()
    write_codec_hashes()

dist.destroy_process_group()
