"""
train_gpt_v4s7_h3000_t2800.py -- origin/main train_gpt_v4_stage7_6blocks.py with LR_HORIZON 3000 and
  TRAIN_STEPS 2800 (the lr schedule runs on a 3000-step horizon, training stops at 2800, so the 25-step val
  cadence starts at 2525) and the Tail-EMA sweep (EMA and raw val lines) from 2500. That file is train_gpt_coverpipe_g1b3_m020_f005_vf_ec110.py (records/20261115 v4) with
  (1) six distinct blocks on the last stage (LAST_BLOCKS 6, each LAST_FFN 6400 wide): its LOOP 6 passes run one block
      each instead of one block 6 times, paid for out of blocks 0..6's FFN (11767 -> 1234 under the cap);
  (2) the last stage's SOAP basis refreshed every 8 steps instead of 4 (SOAP_LAG 1,1,1,1,1,1,1,8);
  (3) matrix (SOAP-Muon) lr 0.0148 instead of 0.020.
train_gpt_coverpipe_g1b3_m020_f005.py -- train_gpt_coverpipe_g1b3_mlr020.py (records/20261113_coverpipe_g1b3_mlr020) with
  LR_FLOOR 0.05 (every lr ends at 0.05 x its peak instead of 0);
train_gpt_coverpipe_g1b3_mlr020.py -- train_gpt_coverpipe_g1b3_fix.py (records/20261112_coverpipe_g1b3_fix) with the
  matrix (SOAP-Muon) learning rate 0.020 instead of 0.0148 (OPT_KW lr; weight decay is applied as lr * wd, so it scales too).
train_gpt_coverpipe_g1b3_fix.py -- train_gpt_coverpipe_g1b3.py (records/20261111_coverpipe_g1b3) with
  (a) the wire fix: with stage_in / stage_out None torch infers the wire metadata by running every stage's forward
      and backward (stage 0 on a real microbatch, the others on empty buffers) at setup and again when training
      starts. Those sends never go on the wire, but they went through the codecs: stage 0's id table took a send its
      receiver never saw (the two ends' tables disagreed for ~100 steps), the inner stages rebuilt their PCA code from
      an all-zero message (first steps at the step cap, 45-100 B/token), the gradient codecs took an extra message.
      The pipeline trained its first ~200 steps at 2x the twin's wire error. Inside the inference the codecs now code
      nothing and change no state (WC.META_INF); the sent messages are as before;
  (b) the H100 max-autotune winners of its timing run inline (_AUTOTUNE_SEED_B64), written into inductor's cache
      before compiling: same kernels, no benchmarking (keys that do not match another GPU / torch are never read).
train_gpt_coverpipe_g1b3.py -- train_gpt_coverpipe.py (records/20261109_ecf3b2_nmb8_coverpipe, T = 7,587 s) with
  (1) the SOAP-Muon basis refresh made block-diagonal and lagged: axes longer than 3923 (the FFN's 11767) get a basis of
      3 diagonal blocks of 3923; each refresh runs on a side stream and lands one lag later, every step on stages 0-6
      and every 4 steps on stage 7 (SOAP_LAG 1,1,1,1,1,1,1,4, SOAP_BLOCK 3923), TF32 for its fp32 matmuls (SOAP_TF32);
  (2) the wire without the per-token top-K: per token the COMP_LEN 70 general columns and the token id only
      (GENERAL_ALPHA 1.0), at 27.21 B/token forward and 19.61 B/token backward (46.82 B received per rank; 56 B before);
  (3) validation from step 2875 on tail-averaged weights, p <- lerp(p, ema, 0.6) with an EMA of time constant 200
      steps kept from step 1 (TailEMA.scored: evaluation only, the weights are restored after, training never sees
      them); before step 2875 the raw weights. The EMA updates every step from the start, so every step does the same
      work and the timing run's steady state includes it; The same val steps also log the raw weights' loss (`tailavg ... lambda:0`
      lines, clock stopped);
  (4) pipeline warmup 16,13,11,9,7,5,3,1 (stage 0 one deeper than gap 2) and inductor max-autotune.
3500 steps, as before.

    WAN_MODE=off uv run torchrun --standalone --nproc_per_node=8 train_gpt_coverpipe_g1b3_m020_f005.py    # loss run
    WAN_MODE=on  uv run torchrun --standalone --nproc_per_node=8 train_gpt_coverpipe_g1b3_m020_f005.py    # timing run

The defaults (RUN_CONFIG below, the model and tokentopk settings and the wire budgets) are this submission; any of
them can be set from the environment instead. One file, no package beyond the uv environment's torch / triton.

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
    floor, radius pin; the block-diagonal lagged basis refresh of (1)), NAdam for the rest
  * validation: (3)
  * pipeline: asynchronous weight-stashed 1F1B that never drains (warmup (4)), 8 microbatches of 64 sequences,
    activation recomputation (PP_RECOMPUTE=1) of the whole 64-sequence microbatch, no nanobatches; the last stage
    keeps its activations. The cut before each validation is planned from measured costs (PLAN_COSTS) and re-placed
    at run time from each rank's measured wait at the validation barrier (AsyncPP._adapt_cuts); the Python cyclic
    collector is frozen after the compile steps (its full collections scanned ~500k objects, 200 ms each)
  * wire: tokentopk of the boundary activation minus its token-id prediction (dense id tables at both ends), in (2)'s
    form: per token the general columns and the token id. Forward split PCA-EC (the general block on column-aligned
    PCA axes, the token ids raw, the general ids once per message; the rate control corrects half the bits error per
    message, at most x2 on the step), backward entropy-coded dither quantization, both rANS-coded (a Triton coder in
    this file), WIRE_SLACK (the end ranks' single legs get the inner ranks' 46.82 B)

Every frozen region is byte-identical to train_gpt.py. Descends from the NanoGPT speedrun
(https://github.com/KellerJordan/modded-nanogpt, records/track_3_optimization/train_gpt_simple.py); this version
replaces data parallelism with real pipeline parallelism -- one stage per rank via torch.distributed.pipelining
plus simulated slow links via receiver-side delays.
"""

import collections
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
# The code below reads its knobs from the environment. These are the submission's values, used for every knob the
# environment does not set (e.g. TRAIN_STEPS=3000 overrides the 3500 below).
RUN_CONFIG = {
    "SEED": "0",
    "TRAIN_STEPS": "2800",
    # the lr schedule's horizon (steps): progress = step / LR_HORIZON; training stops at TRAIN_STEPS (< LR_HORIZON)
    "LR_HORIZON": "3000",
    "STOP_STEP": "0",
    "COMPUTE_DTYPE": "bf16",
    # architecture
    "ARCH_XSA": "1", "ARCH_ATTN_GATE": "1", "ARCH_VO_INIT": "1", "ARCH_PKO": "1", "ARCH_PAIRED": "1",
    "ARCH_SMEAR": "1", "LOOP": "6",
    "LAST_BLOCKS": "6", "LAST_FFN": "6400",
    "ARCH_REEMB": "1", "REEMB_RANK": "32", "REEMB_LOCAL": "1",
    # optimizers and schedule
    "OPTIM": "soap_muon",
    "OPT_KW": "lr=0.0148,weight_decay=0.05,cautious='update',radial_outward=0.5,uw_floor=0.3825,rowfloor=True,"
              "radius_pin=True",
    "ADAM_KIND": "nadam",
    "LR_COOLDOWN_FRAC": "0.823", "LR_COOLDOWN_FRAC_ADAM": "0.487", "LR_POWER": "1.2",
    "LR_FLOOR": "0.05",
    # SOAP-Muon basis refresh: block-diagonal (blocks of <= 3923 on longer axes), lagged on a side stream, every step on
    # stages 0-6 and every 8 steps on stage 7 (six blocks there), TF32 for its fp32 matmuls
    "SOAP_LAG": "1,1,1,1,1,1,1,8", "SOAP_BLOCK": "3923", "SOAP_TF32": "1",
    # Tail-EMA: an EMA of time constant 200 steps, updated every step from the start (one training phase: the timing
    # run's steady state includes the update); from step 2875 validation scores lerp(p, ema, 0.6)
    # (the first lambda; TailEMA.scored). The sweep (loss run only, clock stopped) adds lambda 0 = the raw weights'
    # loss on every val step from 2875 that is a multiple of 25 (= every val step there) and the last.
    "TAIL_EMA_TAUS": "200", "TAIL_EMA_LAMBDAS": "0.6,0", "TAIL_EMA_START_STEP": "0",
    "TAIL_EMA_SWEEP_MIN_STEP": "2500", "TAIL_EMA_SWEEP_EVERY": "25",
    # wire: COMP_LEN general columns only (GENERAL_ALPHA 1.0: no per-token top-K), forward / backward budgets in B/token
    "COMP_LEN": "70", "GENERAL_ALPHA": "1.0", "EC_BYTES": "29.93", "BWD_EC_BYTES": "21.57",
    # inductor: autotuned matmul / pointwise configs (read at torch import, so set here)
    "TORCHINDUCTOR_MAX_AUTOTUNE": "1",
    # pipeline: async 1F1B with warmups 16,13,11,9,7,5,3,1 (gap 2, stage 0 one deeper), 8 microbatches of 64 sequences, recomputation (=1: the wire decode
    # is kept; =2 is not supported here, see GPTStage) of the whole microbatch, no nanobatches (ReparamSSN: stages 0-6
    # peak 57-61 GB on H200). PP_RECOMPUTE_LAST=0: the last stage keeps its activations (its backward follows its
    # forward with no optimizer step between; ReparamSSN: 59 GB, H200 measurement, same on H100).
    "PP_SCHEDULE": "async-16,13,11,9,7,5,3,1", "PP_MBS": "64", "PP_RECOMPUTE": "1", "PP_CHUNK": "0", "PP_RECOMPUTE_LAST": "0",
}
for _key, _value in RUN_CONFIG.items():
    os.environ.setdefault(_key, _value)
# PLAN_COSTS: the async schedule plans its validation cuts (where each rank pauses so nobody idles at the
# frozen barrier) from a simulation with these per-stage costs, seconds per 64-sequence microbatch:
# F, B (recompute + backward), activation message into each rank, gradient message into each rank.
# F and B: ReparamSSN's medians over steps 2..21 on 8x H200 (this file's own F and B were not measured on a Hopper
# GPU). Messages: bits / 200 Mb/s + 50 ms at this file's budgets, 29.93 B/token forward, 21.57 backward, 51.50 on the
# end ranks' single legs (65536 tokens per microbatch).
PLAN_COSTS = ([0.05293, 0.05559, 0.05723, 0.05583, 0.0576, 0.05636, 0.05639, 0.07207],
              [0.13067, 0.13112, 0.13575, 0.13108, 0.13713, 0.13247, 0.13599, 0.14488],
              [0.0, 0.12846, 0.12846, 0.12846, 0.12846, 0.12846, 0.12846, 0.18503],
              [0.18503, 0.10654, 0.10654, 0.10654, 0.10654, 0.10654, 0.10654, 0.0])
# ===== END RUN_CONFIG =====

# DETERMINISTIC=1: bitwise-reproducible runs for one SEED, for A/B-ing small changes. Set before
# torch loads: cuBLAS reads its workspace config at init, inductor its deterministic mode at import.
DETERMINISTIC = os.environ.get("DETERMINISTIC", "0") == "1"
if DETERMINISTIC:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TORCHINDUCTOR_DETERMINISTIC", "1")

import torch


def autotune_seed(b64):
    """Write the inline max-autotune winners (a gzip tar of *.best_config and cache/<system hash>, paths relative to
    inductor's cache dir) into that dir, keeping files already there; each lands atomically (ranks share the dir).
    -> files written."""
    import base64, io, tarfile
    if not b64:
        return 0
    from torch._inductor.runtime.cache_dir_utils import cache_dir
    root, n = os.path.realpath(cache_dir()), 0
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz") as tar:
        for m in tar.getmembers():
            dst = os.path.realpath(os.path.join(root, m.name))
            if not m.isfile() or not dst.startswith(root + os.sep) or os.path.exists(dst):
                continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            tmp = f"{dst}.tmp{os.getpid()}"
            with open(tmp, "wb") as f:
                f.write(tar.extractfile(m).read())
            os.replace(tmp, dst)
            n += 1
    return n


# the H100 timing run's (records/20261111_coverpipe_g1b3, 8x H100 80GB HBM3, torch 2.14.0+cu130) inductor winners
_AUTOTUNE_SEED_B64 = "H4sIAAAAAAAAA9T9W68subYeiOnZv2LjvEgCzq7O5DVTcBtww7C7H7rbgA2/NBoNXiMYwbiQQQbJMPTfPZgzZ0lHUmvHOZIsu7D3qlprzTmZJMfl+8aNf/w3SqjR/DfGSow5YU+usTLwZ4zr95vwx/uhFOKYa2Ee5qWeGmv2ZkiqN+KMcik1oZyYf/Yf+ecB/zBCPv+Gf/7Bv58ME/ok/+xJEacPRtkDvg49+ZP/s788/mM/9D/XP/lIIv7lL/8sblv6j33d3/r7/z/95//9f/gL/PN3RzuSWf7uX/3l5/efP9PmdMr8gz/7/Pkqlv6nf/c//b/+h//L//B//st//3w8/vJ6/N/+u7/89//d/4j/7s+v/dd//29+1Gni4bb13/9ZKbr0+fO/w3+8/njQl0QUgyi8mLVP/SCEvZR5PrF9vl/swbAWDwl/SR4EvR6ECfRSL6MNUe8nYkL91XDJqaHwDfLFXowTq5HQirGHYvBjDRH6beBPH88neuiXQfIpNCIYo7d4gEj/Fb2sRUxywynSllCqyPNBni/NkdUPYRWVWFrxpkgJIhX8h3wqq6nAT/EwyP4VgX5gatj7oRl/SAsa9X6ZJ6Jv+DTw2dXDaCoFQkhIJmABC2tbxAWnL6uQ/qvB8qEIQW/47VM9yVtYaYl6vd/Myjci8KWGPA1h5C3fmMDHeNP3+wk/miL5ovQ//QcI/KYvLvTrJRkzgr+eT0YogT2APSCcKCSo0vyF7RuORL6emj34Cz1gi48H0XCIRL4fcD8YP56Gaqu0VAR+eXL5lhw/sWH0obTV5PGGGzcSPtf7JSx8RCINMX9VVGPywBI+AZWSw6W8hIKzoxTsBYgCfP4XwQ8Ll65eIApvpEBQJJFMCgEf+K+4/4tTS98gT1g/mHpi9X4rhKV+Pjl8r3warjhGsBnDiKL8qV9EP7o4KPz+z3ALr/dLvwWjxLxBIIWBj4clYtga9nw+kOVPhjAH+QLDhx/c6ucLP+AXOE9i5Ouvb8bE6/mg1mL64BxMqHw+MGJMYf3S6A2XwIR+vEEJ9ENr9oLTBgm3cAr6qenjr5zQFxb0YQwir+eLEoa0xuYtXoo9JGVKv8F2w871A4RewQd7aAzagZ/Pt3lz81dJ4DPwLp1P+9CSWfSwgii4QyQpeSD4VpD0J0HEWikeVEv9suT10KCRhr8ff6X6CT9fGmksKJAQ9CnhR8EeuaFWgO4YKYhATwyShSmVir0NeIrX44nhMC3/K8jPgxm4GPqED60EF0o8QGtBiczz9eKgPfSJlHooiTS4qNf7SZQi4KaEZlqpvwoNn9TA3T76DqUWimBuwXnxN3pz9rayy5vUDxBJzJ4KVJdbJGBHXNE3JX9FXMJB66d5afl4vKRQBi7w8Xxbht8IgftjIGNMm/dDyqfsNsbQNyeca2QxA2Viz4dWVKEnpa+3EBI0/UXMUz14/1nYPJmm2NjHwz5eGo4Ng4y9Qawos8Qg8Vc4I7BQGsPhSf6W+MFeAkwhAumFvSDx4Eq+lHpTkGUDx8U5qA4YPUSfVCBJ/vqAG1VavEECtX7DXykhnxgcrbFgTkGHpRGWPJ+gowi+QlsL5w2qBMKLLPzHX0G5GBgrirBSXCv9klrBeYGk2tcLTDRIEAcYAPaRACgA+/B+Pd8SzDN8AQer91cL5heOCoHBBVkAdXo/LZFd0t/w/eRJtIbVQUwx2Bm4AvF4E/u2cK6MCvoyf328hAQxfioDOvMQL44NCC1+Wg6fn4KZ5cpgODXYiwXptOglzFM8328EcgIf+q9PEB04zAfojsFg2FmXh+cLJFuAUL+0si9psVRgRB6ggqCn7y7iYDvAjbzQ+68PQEPqacFuaPAsUnMQSLBd9gEWyICPeRH4VLDdNwOzJOCaQJvgO8BAmBcDAfsrODH0ZnBntm8cFmRcPOWr2wHYJxgxA8ZWPxTnFuSbwGd6WPwEswSu5QWW8q/wsQRmoIjwebgGJeEgrfDxwRrZN3uCLoFKv8DsWVACECDwlF1lpQApx4Tov/v7f+h6VdaiO94n/uPxH/baozjG/hX/qdjw56d/f/LfffDmP0QaUhzmL8vyl+QW86/+8i/+RdqiGv/4f7jL/Iv/hVGK2d//BYw24//rv/z7v/yLz3/BH8B//3ydtH4T6cn6X/7b3/n9QjAQP9/3/SH/oe/7n7bV/P76f/yf9/8Z8Ar8nf6/CzWb9C+2/b/95yKZ9Q+h9bL883/5f/p3Fvo3K/zv/ex/CftlfwC+fT3pG6w4foO5o//WUf9X2PM/N1X5rM3/tgv9r/6fMZt//u/82f9V+KP/4X+pA0mw5t//o4Tg9+fCv+8cxs+X/ZtD/PyA//zX/2+v8B/b7/sPuHz+BDfPOXvduP//Utv9L3jzd8/iH3P3BHb1QP3X73EA+nq9Pru7cyyf74evfH2++QG/6b//TxAD+d34v/nyvqPHH4BVEDihN3j/J1huMOn/+xf8/7U9/Qfv9R972f/hHdv+jf/WFj8i8e9TvP/lX/zz7mr6sv/w08Gf/BtB//u//Ozi0Tf0N7+hi9nr8y/O7nzb9+s/6/wccf+W//Xf+7A/bs8N43/wb/7NLv8q/D6K//b5V2lS/5citWrsNpVJS+wiWUcf1ryIdvDAFrtajcMeR2LrcJxtDHq2sMQTZAZAHACXJ3AlIJrs7//Di/7Q5P8NFlalUSqGhW/El8mxGbhTU2E4FqEWPs7qmNGA0MXkaY9l2Id5Qh/bA8SEANR4MsBcHP/tdcIxqk05NtDT6KgvTBNb6DFOprhVSLLQM3h8rH5APrg1AkaAdSisAwTtzV/8id+v942F9I7mYdtRXASicfNkdAACxzBK6mZzWjM7RUMSY8rbLMe4kOnjTR8vgLAvYIAIPfjjxkKWMcRK4wcvdh+42LHCeSsyoT1v6WhOMD3aU6UxAk0jF8P1uxBgWoI6JQGEiv72Qq2UVWgn0Ow0PipNpbrjPNFspgEIGl7iEbEcTD05GWd0DNsGC5E/gPEijB7ASxAwqxsLFbEM64Fd00VwddkzXQOR62xbHF2e9WlRLOxaAR1zBCaGj/3o8B8cyMgDvzl+PDh63FhoLaiYMAFb25WTw0xy1st2xHyYpfILZPi4NoFzPoPMC0HxzLAQAmF4geIBjH5QAKzvG+Kt0Zq5WNZclPeT8HBQrW1hlQdwnR7DMaxu8qpNbxpHVOu+fFZ6kVcn4AgB7wQSdkfullDnpopa0blSatJ5Aa09Zz0eehjQpNIp0QiMY0pAWgp3mn1WYhwMPHnAKnBdhP/thWSdWSBhWu0MzlEEhcawjCVdWE72ugLQ+OKXsJ87K8KLbXTzZyEgwS+wDfj9CVg8bxzeOI/BGWN26ct2LEra6VBWsGlgar+EV3ZxVYKg7+ek5DKghf+sxJ4MBA+YKpA2/Lqxp+xnpR1RZb4iMc5HP84uznQOdD/ZCtJL2QByUQ7BT4Tz7vxnpS7hsKkniEVX2xtKG6vcl9M2malTe7WLMQvQn5QsfNUUKQ+Xz/NEx0xtAKmQ088tEQwS/iZPsERg9m6sxE0t9TqHfZnsWlPbysj2K/hpU9bLbeWHLsOm05LtNJVlUX74rIQ6gwXRA9L8egE9/dsrnTl4X0mwUvCZSoeoNtcwzrmCMUhul3lqyyRAKrPwa9XsE29Ff2DYCwXjip/8jdHzxkpgyXxZVEQobEyuK50mzWi+1kMujGcp7BizEGBf6d7Q6D2+flZ6MIx7XONB6fvx+tsLOVf5TkgIQDTnPDaz84p3v570aiAE5Wp+GmKT6CqLdt0cDR//Rx+821WgRZi9QLv/9krYj83tiphmWvVxl5dimcO3T35wEU4rhwWYvgKxqHgp21jFZyXwRmAjHpTdPbuz1bwZODqDxSl3K0drB1wWdzl1TXvT3CZbj3BdbU3jWsaKfhZ6vsnrBa4JoAph7Mbh7W032tpjPg+9JudXZrTPQ+BtCF6WYWliblwVuQ15oJ7ELD9m/Ik4GKHHi+DXE0glvWHzGNWyTtcp87YAOc/01EdCuu5TrdlEN67KIRUdCqDMPkabf2DKm/X/4dcL2At9k7+90kbduguelsBMxOuyyVClrGeeOOJCuX2TDNYyUTiAEyRGPP3AFPC03dXCyVGw4zd8IAm5hBnZvLqg20WkRc2S4bCmodTonLyJ51FGNe3gTRayjT84hXfn9EJPMA70eUMcfAl5ZjuWYTRNLH4dFwXWQfntLMO4azILu6YyebHbuh5nZZ913oDs3qCw4JsYpzekYZs5mRlZMjsmIi7vvWBjKWaIx+hWNo3FA5DRHU/wnV5ZnOgHpvToGeBh1iNNrxs7UmkKxCcHqn/B/V+DnpGZD28UCs7atF8XXM1yrduBVUAukvkDUzquA9DaQ7Po8byhsnQwuRWdgtnmiQ0qq9MQe6UViwOuD0xD8cqdnpc8U40iiMwPTHk+u7mjDAwrJzfEmw9ZK3Zce6UZH7OheK5YpJCSZG2Mbm07KnJAFLuVSrwNH6DfYQqGIwPbAEaPkPeNOzJgdiqNAm2x5Sv7QOWhR8DgzonVZe+5t36SAbHMZOMXqV+UQrujBecHABPxG+I9minZVWO+V38JusnRDxcAITFM1+pTPrNyeVj5CHj90Bh8/PJFKRwU7Y05e79ALm7YuywLO0HkJgTWoW2DOBdAXHCgZ1VXNWx1pV8TuKVwglLxY2y/MAVsEJgH9iagtneoxcRjBfNS4DNmRpqB27nMUFZ5TTnQxhrHbNSBRl/3I/FK4i9MAc78eGOGPuH7G9BraIEdg1WgKWlwGZ9gXBJc25nsFuxGm5oJDqGiaRRkLlvYfmDKE9bq+RzwgQQw8g3zsOC56brKArrLDKJDnAvKDJB5BCDJ8JrBsU8VraIe1NNw0c9KlL0xoEmCOSA8gLA3HGBlcamjXI+luSUvNozR6LGmZV74mY4aLXEK9nXGRR7yakl9ccpP9BHoHxjz1w04WRnKVItqeSqlbTtY7KA2fwLs3reBHKxOO52tHyZG0yJLMusPegCWhDvVBBFnzzuIqISDIioDAISZO4Ik8OoLZBHkUGrQVrsOY2hOetqWWZ5sa/qLiAhoExAZ8OwINnjD10rpNpftdrWjAlhe3HxM3Pk97vRkSzoEExMQeOxFgZ9YPP3xgJQ8O32mryewToDJd+y41fGKE574yLvS2mVCCM0Mb0HUcODkV1lLmeGqBMMZvu6zEkgBe/fcE0Zgxu84dcL41iY5rwIwWErTvGWua6TGjfiSC14wC/wa0rnGcRNt/Dp18saAUXre6HnT19JcRjF1lD8v/pqp2TXVbSEjiMViTSB62p0jttQYGhzrSPQPUAHFfXFwG68Hf6Ib9nXcNqssdYvwZl7qUSWWeMpE0BkshbU7qguLDMx8iHjcbZmuH5zyAiwOOKXHWMEU3bilNKBrCJclCpthwwfhhtd5ucysh/Hk52q1X0anDhakVElPYf/glFcXbWDp/P2h0n97oaGc4XIHuTbOSi2IXnvAJ92D2BN1EwpH02YIASCLkDXQLZtvPAVYBQEjC6IOtOmGPETbJhanAyjRuQle7HBydVSvjlEg3LYLzERjs1xEwZ5MCaz6N84BHJrBRYEBI68bZ6c5a5YJyo+Z0pVPGODqVQbnZHJHHjFy13Q5PJMk00jARdrvQvwNuBUhEDryvhN+iJMAMIodAC61O76lioGTNbAUKxPA3YWfi8ALWI0wgitxReWfgAq4WMBcFFwgXNedHbXZEJ5HvYgtnTPyF9z6xKzH+DCXPzc6VD/iVNxelrmceyRfpMK7Z3r14MPrztGZVVcFdOk4hc2EyX00KEd/tqnQsIqysmsQi22FsjazEVklfgDEExwfLIE7r33eAHlWrJdWy8gQMPYl0KQNGvNV0sBKIpcZrzTL6WyFxNTsuQ+L/SKVx6MHVNiLsnt+qbkio9guOQJ/CdQHrBvdwjHsVNJyYruOGUy3ONuhKy5Advcf8AWeAhgg7Ip+RO+OGWJqVWUD3qC0weXsob192UwGc1RQS2WbFxsFBnEUYDiOlH7wAwXjA3z2AR4XZP3GSj6UPYzr4fiI9tWBQ+uYWMV15hsi1AyzcT7zpUU6+3QaQMtfpMLhfwCRAfWD3fvbCy0HqAk2WKthKTVP9hIq+8tthNOBuISAsCuUV532gZ0VX2j4AhUEWOnxQr1CBN0RcbPs6x7KdWyqCrYdqU1+O0y/N+0NOwPbk0rYwO9TTBs3+/kDVMDzdQqISWdOd2IPfuGTmwd1bERTX8dN12mD+wB6afR87rNocF21HYBVT7OYWn5wCqZd+ICZgezxG5YVO122Mh2+C/s0kXVBRtW9lfnaV1KpmcfV5p3HUxgw4bluPyEiAgcGRB1ODb3AMd/wfyzXBL+5Lrk70FUzuGKPluOCL/CDZy7DifAWGZvE1ZH/tZOfs4NbhD1R2BBB5IY4VGD6dNmBIc/wQ7Rsym15Hk6wfEc9cV4uu1+tbbpHv2cDOtZ+UArtZgj80atX1NzR2uqYZ1adk7LLfiJ/DLlvgDFz5GUHlDntoxDlqOANbQULkdaflfijk0AK3hZo7ePGSvY8bA85EUA//jR5HLQdNtUGT9bapjCpVMF+bHxn9SLnxdGPTwfsAAy9Qwf6YuzGLRl9LldNgPzBsh0DFsht+16AaR5Ber57iRtIJiAMsQK6Nb7+0M0nQFCA4qhviRB6J6NwOBIGBrQJ12W7GMDGWC7CZkDAu9sPhjUD1LcyfHp8TpMf2G84BQOz7XV1+IHu2FYpsx93Zlc7L+w8B0n4hBJgx0jU0uQwHhfAFK1X7laMp+n4QSnvx8cB8tcbuPqNdXYDcH7kZHWHLj7h3OOcMi+hB1RiKJpXfdjZTU4Wu291CD9BDvCvQKxeb9TDKc8bViiQkTgGsjBtYwbWLFd0CrAtE9FpGfe4NFEaPfY6TrWFNDovvxgFgGoP69LuBG9o0jzXzfiDu0FmnKe2LQMF8IWDOlDDaKfbivCs4VCjuXAeMsmfhZ7d9jwBiaMeb73hKoR31eNhd4dtK7kssrIBqkSFn16Lwwly1QORM49xOeeo7Ia+0ZQ3BvsDkPUJAnhD6OqBd4/WFWAbkhewFTluaAPoFScmw7DC0bLBADkbmBLu8Dv9Jn0AroIegWoTMHg39OhEQ85t3QLSF582r3bvFs+aXhUnu94Arki4xkLoOAlpG8voG00BuwrODxwkmLw7DGZiLacEIi3c1pC3e6pjO3bSmJ4aoe2E1e3E0wWeAwkbV5e+IIWD9X7QZ6fP/IY0cL82U6RSQoKAp7b6cTu0p2INAFsJ0yjFPGxVS4D7RyCbKl+M0st3X2/cC1zveFkU/GHgUzeO3SHPSPdld5cV+6LMNbprn7cR4y1lOFU4QhG35RtMebEecgfsdScYPqghGXocZ7A+nKcWjDh0HBMN1a9ogj1t9jjVqDHmKwOgGX8jKeSJXg9GwbaiO5bulAG8Aed6R2uuy7qtqk0A8MWSBj8KztJ8tTwQJKLU0xCslV988kasuyPOQchvCN06CDuRKSK9jmKnRqmZ+kNMW8S59nQqm6zITF5tHYM1mZ3l62JfPcb6BuPNQcRvHN1S6zWQ2imLIajuBA18OYekqO3c2Ry+YgoCN8bsoxnEN9yFeiIT3FFPNaI7Hva4dLYT0n4r+DrLLJ10/BSnPtbIJK858EMB40SChR2ZYSE/URTy5G/U69Q/0Rp845KkbNUA459V007RQntNwp5GGkQCob5EHHZs6dC4tGTaB5HabxSlJxII6UFDwMY39mSlGqzvUVWcPPzktC8+gdHLKlRl3UzcObXc+DUsh3TTSdw33fPoadqOVQF34RvysGVm4EYamep4HQ4Fu8td6KL2iZGJGjpNV1nOs9gZRReS+5QhPOH0el0FuFjyBqJ0B68C5to82Bo6teDPszZyMrXx7TqKQwBeWbSJJdWsO8164XTRnxQWoc/ng8DpvXslNL0heoatMVUxGNswafFo5tx91Af4ORsv6/A0D7rmtHsutmOaxrR8Acrj/UTdAGEgzjdET9F54cPp2qqo9wYNJV3ahnrp0Ss3sniOZGsxX9ORN3kJXtA3jIL7lvoRgi7diTmkHPV8jANAg8jECEC7yu0SZOwBag8Ia2ILae3cHduoJFdM7DeM8uKgSYCDwFPcsHgzr8BIxrg2XycT/DaSYVwsoYkj8O0TKX7U67WWgvTiy+4x+QmjvBEoUc/RIkBeN3YEn974cLhlXWuUYpUA5NrW9sDWfF0BOBiQipNM4og0lsZG8S1LefSzQ6CzIH53ghvDth7FiFGPGk4GDNApwUUJv22nXm0hCeiLTpvBdAV/6A0t+AehwC2BFmGGHj1N+7cXIk3tbY2heTdfizzAhI8+sn1Ix3jiBhzjrATr3ayAAuOpHQ3fspTO0F9gj1gvj78Bi+3GKi/Zig1kOS50BCdxHROXa95I0t7zRZ2RxPGyq1+wJv4HoeAHSDZQTPpJNN6wQ/QMpyV+BhQg5tlMTeIzlu6aJnCtcu91VgStiowhumOTAf24JUAnPZDLXowAwLtxSfspBuajPECyVlbRHNbF4/Vcy6SHJTKi/TgDHQwxEEcxxsL9lqWwHuDAT8Le/I4DvAh2PO54uKxxJ9+Wyau8NzH6k5WmxjVH5RLosu5FGBpIxo8DBHLeo3ecdZkAp3vDXdhy1Yz33Y9I2UEwvBxJAiA+bb4i5Zlf46HdIhePUOU2HD+JhCcIBOCgXsYKnOzG4V2L84TO/kK1DuoSWFzxuuZ5AOsTTRZsMyuv+zpHusllAE36RSk9rfTowekn0NobK6G5CGNVDm4VzMzcSYPNgoI2ZwjsUpst0+zVoqPEnhg5ip/DgyOjYBbIo2dq2esOksRKFTxMI9dJgJNAFoWDyah5Aju4rTOl7EiYWDmeV+SijT81HJSTN+kahUGd7shDmCkHij7YwFc7AlOedwRQ2C5gLeAsR9CooB3ZjpnabVIxBvzFKQBPADqQV1/vRhhFFArIDkBR9NqwE8zBqAQ6KVLDCdwSbwUEAimgAysKi3Dp/FalAGnG6AlG6AmI8g44jmX1dqMnitYBD7pmVOqCN1tNTNMlzlJ3xdDFr9jEMCG+iZ9sD3nhd69BIL2q7H0HtopQ8HaZY+Pi4hrskLZzWgGt7qsrC5aJ+lrqwMEhD9KcJ7riN7qBPtHPvqXOAW/IOHxYjTDJJIW5kcgWY5msXo1HPc5L2BGuBzw92lNZi7Kayc9KHCQbtIkiMHjofQennGFvnID21FnBlchY03WOm034CLUBUjX7IdS+w6989qtKh/mJo3x29CY9dYpft7JylY9w89MwGryzxs8k9e4cBzSEKFvyEiomkV5R9IghNfXiPzgFfBKQGA5XBNp0QyBGphydY89fYZRFLJgsGJ/pIiD+B6UBRaCamxpdAqOD2UB+4ihP8Hu9vPCJ8avn5m5c06xmgD802DQk3QrjKS/0TFxPtJEyDCSq2Z05gFrVHQuy+G9ZSk/K9cjnG5DKDeN6JZMvsa8sLBVFtESNWhbm2HkGJxhxWUPAMRESkkT5Ag6tvzjl3av+nk/AybeMq+hxJjqCSm5iYWDEgcmMRKawAxq3XMJyeI1Xmc9jm2sYLia+dSkvOMnnuydjXndC1BnQ41YnrdZNlpNkzbeyM1cXdu7TUsbLT/u4bt02rBTYtR72b11KjwZwBv7iCejrBhCf9n1ZwR5lSlW68hExr9wIR/mAqNGVby0JvFG30WNcDvwpzOw4pYfCwQO+AX/dqQ44ZB5TPufU9hkT5kOJE8vYK/hN25CMGyAVWzfHEhPqMkNIPzjlA8MfmD55h+Q30EMANTXUuQKkyCMF7n0FyK3oT4hGe8pliWdE4PNBzcK0fctnQXt6vrkXH6NbZHMfeAnn5aZ5TYXy6UDcUrzMdFhWX3I6xaXlAiZhkSdjZbbn/sUp+AWSAPDuCX7jeafuyju18KoGXIgEiHBiYQTQ8xbEtY2+CsuDJlr4JV0DYiew5S9OQQRsENxTt7F36mfxkourJug2a3LpixSa9jpyWw7KZhuUoGHQG7ZiDqqFA0D/F6cg1AtT3ri3Lt6htes+zipkwFqW2Wu1YcXHmZ1cLV+zbyHP27n6sYJxUOjaC9/WL1D5rPR6IMAPd+L7pxnyvm0NsOkIXNnmpFecLKuGoPNA7TzXzdTRTZcFkyVGqvg3nIIBFz/4g766Mt1ggLiobdXTxo6ZJLxM2KLDTSWNzg7nGli22S0M2ZgQHa5t2I8fmIJ6gPoNpAm9MLuDHg5xyAOR1qt1Qrbb6VE8Sp3B1fM9wC7BmU+LLFaEbSVsdOYLU94dr/b+h3s76rEtNTNPduSqi5K6ozU/+5PsfqFGpDT6tmuym3EZNk4mi79FKfz5iQ+Bde15zRtbkv48LplqO905DzkGlozNgVXLwa1zOcgh5cP6tkmEcLjkz9lhBhwTvC16wI7uxG2UHZXaxmKDOCc9NrTzQwIIKhSD+zuudgzjgGPRW827Bwpi8TeaAmzp8aBgI178ViXeETx222k8nwyikQHBDNdc5lYXmYFiTvpMk2nmVM5cCMxFFl/sgMEGvXsd/6dG7kZAgCqLQxMWzUdCy541TqeWvqC6T/qaCSBjox1g9XnRa0bk02r6yWBhBi7piQEhI35jJUuFApgQ3An+La9tXq9jAb9ARb0Gq/bsqR5T8rSSpeLxSKv/FqXQJ9DaVw9P4uedPW3G8qTxiOQ5N1XxLulhWwmsnBw4TOCHy2hWVa3FJEArfp9+wimAWXhnTEBtwaffWIm5tE4gZnJoV9tTK8uSFrWIjK8E//dolqdzUnBu1KGHNPHlJ5zCQIsQfoIpfz7uZC3AByAETHLMax38VprAYwaY6opO2BJbsDZF0gtoxyp3gq9PY0evSumJJTCtXa3u1DhbAyR5KEwGf0jTS+iNSsAmgFbOSzg24HiU97K5y89nyk1N8w9M6SnGF3gKoJpgjW6gBwGGbqpxPaodpRPS5XkFTII0tRfzCuQgzAKXZSwsq3nG7ifh83j3fE+ngDdrA7Zm4zBsrZWUJjVUjEZ9ZDgtRu0wmZOIbVTbck3bIK/oxIjpF6YgAjL3BHaGX3fymUAhQ3ReTqhEu054L+4avQOgMqTCsRyGKoTTV9hX26JMYOm/XT6sJ06f/NX7O25YB0AM1+EHdqbI1CDAh9NeRM9DWRJxAJFSdnGSdURAd0KegvkpDeBd2nqzBXgKeqepw1Qj6oT5Er2ny45kjaSSVdO6eOOFXc1hhHfRsbYXv6ZG2helMMDhgPo/VP2OvYsqqjBNslHA4nIO6VyWYlasm64LWMJBGYQa3pNft5NuhvwAL8Z4D4CCm+2TKO5Iw8pp3olsaMl0FosQcWZJgFtfAUWCAfQ7HXCGszspmbYNhxy+CR/0YH3ETEcPN8IOcdt6MgQgfvJXzeYECV9wvtQx+rLJXQLa3wAAcnD0AC5Ycn8WpOBe6wcEGozejZUUEFmCSObAGIjbYb3CqZ+uYZJjTWeZecKkYdBrJ6YLkEVRX4jC0esB1offrP1sMrRenU/8cEyMzetaHW/tHAIbC/jgcVf0PPAZU9eAOjMUvgUpAMFRH6UCQA/fqfWLAus943qmZMZJrrvPtixhdXwol+JWrLWeZp6mvAH5IDSR87fD5414L7oiQDPvrHSitgPcYmjqvQdssLpT5IUt+LIt2TZv19jcObDZq5qoG+tP+o98ggGwL8bQ83Gnz4LhhTJOTGA8YH9MhxuA6Z2JXQqLspWQarYkHCvfT7iq9fruCXxfD6898OOFEL/j/Wa3hEscg3RDvSYrzlVOA7vOqlqrw1jVtg9qiteYcQqbXIc8fT36s08bgdUI5SB9N07vGqLUxl0SGBnSUoqe1h6CBjMI2mUWO/i57adayDa4YZza9K2c/TTE/KjUHRk/+yyjuOUNuPi+uniweZGmjGxFbBIRtYnG1eAtzJiaS+gymd/wUB919Hz3Q8R3IJ5Iax7juqm2cbpsOE2OrSSflmaTtVuPK+B42s20AnzK4LB/K2dp97JvBL+QW227Zt7qHDcN2rKfKVRT99PKZTQZfjvodXHHUjcOR9cDbYtcvpVDD/CzvSUUtgSwlb/+vYX+9T/4k3/9Dz/JnSbvn373f0yX97/Trv0f/ZafL/tpqf9tKP+v3+D9+OP55L0s9N0DSD3lfgPBHOKSMa56uQbiUNs2s+5GXmjd8OLtldgR6kJAl8sS6XYc1P0kIuH6evvws3MPTu7QASv5JmKzYMw1FoM9BladDW2Zg0kXwNfR87ISE9FSJr1Qci2fTZE+9of31tQ37gjjhn9MRYft4Pw44pYmxFOupdI4jeSQbJzQhJdzEoosos7BrguQ4M9SjPZ+6McDoa5p7xvWI4WLgoO/djUJgfFR+K6jcV5f13E5DxBCjdbPFGiMKHvC3K8/K/Ucbu/tRQ8K3utObS0+WI5kWnCgZ8ZBL3BN2yUcBSitABTqivygzvPQxIL1nIT/rEQJuMZeSQKI6UXudAGRad0LSMKwxeugiyF6U9EMAdCR5WxcIhPwt6tsraHj4MkI+bPST8y3U3g4v1uIye6L2GzMSRuN7clS2fM+j+ccCT7mmPmVRDSLZ6AYNF7pYp+VELjj3jHzABiP2J3mdSSX07rJreIy3k5NDfxAuDmXFoxqSCy1DZts3EbtVsAlIP5d6fFh8gT3cZHkjvU15znwJQU0WR/cKLeT+VXVHJtJHhGOh4k6Gxs1ObFhEAsbPkv1SYS9mPIF7OTxvtNg6WSZVKSrl8fCCNvlGldCr1lss6dEndNSIpAeyQ4sAHKkrMPPpsBMgN4+WE8MsRuyx1pRrUzetn3ijBQvkDnLVH0GIFobUhNw+wx6Da4lLohOHv8s9A3swHW9wCnfKaGzTSWstTHt9ENMFeDMLksZjt2cYgBXMm5uHuWozrpcAu/TXH5M3wuxPhCF4x4yv1MYsWlMhmABFukpiM1tw17b6McqjkMdRZAikS5aVDScMm5i4fpnUz8ZSaDXoMK3embYRD2VRRc8HiSrlTgMxltehQwWYE1d9zQPBvMUS46LvRpz3+P7ibk8ARP2VsE7IbglJVCqde/RgWNDW4uAXE4AAgTEwlc1VeqHQWErN2uCBmT6FYle6v/u7WEcP/AdM6HjlC6THWM5yOZF06sRO3L7YAXZ/XBuYGCPuYmDnAisFPU/co76UDkAg71A+fW4lZa8PFoTqUKbdGoq9W7HMlQiz8EOzuR1XRqbZ4vk6sh+jPZ0149QAMLoHd8YuMGD3mnqjLMPo6GF7fGKLctjtvJIgMWGSIkZjwwCSFFeJb40aIQ4sfhZCXbTR5GQPviT3GmIHZEdhVW4TFvL43LNKKO4A6BG53Ydvb5A8NHla02zwUOiO3FfQSc/E20x7TndW7WVHrm26VJoXvAa9xiZQwBsLcdTu2qYNuDIxzhRjsdFSlpX/72pnwLYV68ZfbzuWHTF6WgOcLbLxtElt9ROI9oaz3WTFCEB7MeVjQ7iaGySyKigv+f3ocCPbgLZrcLrPCJ6gAnYr1WhSaoEIsbPxcQV98ZOYOFiqnX0h8gX2/pwDf8DXBD6LPQE2Afm9oahcFxWfY12XqxoTpgrjZLvTV9rHd3OZ4BheR+StvIkaIyxnPELXHq5EXheCmd3L89RpWxTOnbv6S6D90pbseQ5zLLseCs07tkKLUY17NNO1tlu+xdOcIArHfd9wPuNEHq0wLFnAUjzyBO6Dl+j5AfXinBlfdqXdnKgdDKC05K4e5mfTTFwUyDogNp7q+od5cUuKKk4OsfJKAz2YvBcxvmYVZkyHG0eaMRXgC1RwMHg1L52lsKxdSffozzvOz2QdpjXcu3LIQ8gakLO7PD+wCnN81WPxA14MFmYl2jtUhmMOH4W+sSTwHUgTMD+3bAS6BLbYOqizJBqQmAWiFg2c+WJwMmZIHZyNATmSc2FCT0uof3ilj659QXOGgDmrckGs6B0HYoHqMD0gU4ea9jO7FRbJlPXgMTEx31mV4XV1pJ39HVSACTAyCKQQML4neNbMA4znOAIQiUt8PxaSBl4ppIP45mzi6QOE/c0Lhtb20oa/cEt5NFnJHfVJQw81h18vo4cH3EEUNRHQMTQs8jGpeMQqM2TNxsShjpANjMYyOuURXy91KdRuhOBR69tuXFVC4EfuscG/DOjEk64ZL4c46iJikqjsgV8xhaXsKBrnhAj9uvl0c9KDHQXwNgN3LdoiYAnfaoCN9EjCeBHQKPsstdx2EMlQJej3DNup5rmfM3rL3L5ZHhZZwPocSfszNsWtT78PudtlMMmuL6QO3LOBOxdcTTb2JlaOQeTxXT44/wadN4nAjzguhgHP3JrRJLgOE8mX6Utp3aXQToMF993gF47EHoyroB25272p5WsTa2/GPP1oaLgo0Ds75TEtrqU3Y0G8NEZU1pPRiKe+KBRlXtoYJL8VtdrmdssOMo0nb/Q5fPPq+eUH3eo1CmXXOY1LTvNCVwGjXQYhWl+VEcaplVkfNiNLdrE1KLz8Rf5gR/sks5BHnrfwZ3+eVkprlEdW5IrQnuriJweCCH4v0bB+ZIhe79dVolZk6jduPwTkYs/BUtxziDhqyTzmAvxjQnkQz2QWzPqE/RwRQdouIltdRf5et6fmAFjD+Cid+og18krvgtVt3Autm31IM6JvAhwj0NA4JZmdaFiqzyc2kumnP6JXD4Yk+HXA7/u1OqscC4t60PLuAKGiSS606V91YBi0i6KZtIz8FItZoOLSHyXv8jlQ+Sf4BaBX98xFGnIZ1nHEODj+wO84EJBXQktAdEN+A/QjlR7UvbSQLsoV375RS59Ag+QqWe37XfGN6AZsF1d1nCifQ50KYpf9ToVGpYyZ6miXsFY2JBzm6sA1uO+qT38Qn2EWlfhbt7vxFwsVj6Y0fIIkMvsDdHZWe113qY4hqFVMnK95SCiD9qXEH5jLn2U2vOJcW9+ujOGbs15Pul1VCzmQfVRgRbXEaVxSigwkYH8BLxfYiFyDHkZuP0ilx7cBKvXs+XvOxAzhyGtDFjhfEyzzWN2uiySVbBBovkMyhpUE676cz9MlkCI3Xcl1MtwwUJgjm6lWbyI50UkgBQnx8uQdVuyTnq9KFhdMyv1GRK2iDWpfVhgsW3+Dbng3k3ReQ5/3cF9MQyL4rJcZg+YB3lKjacUG52nYgpAGEvT7JCfkjNtHGBv4zfk0mdsvHtZMeb4TqmYdHYMO/gfxBx42x0thLo0H3sIVQTN9eFcADvr56xn2KTAv4GQdx/f193uC/53Q/ZMaW4X1ZG4j/tF7JUB88lq1lOElfrRaWD0yDcv09b4kgX7eg767H1WYIsAyaI7Qx0xoVHsw2lD3KcwWz3kOjY/n2zgpTIFtg6bdXQJrjOSeaL7z54w+3QZP3rZNLCBG/fkVz0MgmzOt7Aluq66oTCzsLG4sbpccmkKdgfcxDSuhC7rL73mn+lCb5AM2iPeN5xU26hMZ1ucPxY0+oIE4GQCF+aFSDXDssdGRxxIJaohoDrhF7j8bAr1ejF+pzZ7XnIkiV1iHa91yAcHEjODZci1pTNcWOnJ7pbtPSYj8dmO+GvQ+9w2AOjkRYAW3PC8pRqFcBvcllwC6Rh0EYs5i9K8LTiPwEL0EqP2wEKjEGT9WL6PPe+dauA7Hh8XfOOqUh3ciTwZ7KZcHeCGVY7T5NC1p1MM51ArK1MRLjfgCrZomX/hBO+ug1CKXrcC2zsFVH45p8bFHJFdqfpIsNp5bHidGHOuZcxyGC0GjOatX8n3ptDz+fyBLhR2d0OlDnzxegy81Ss6LLwfE3B7szgiT15FNYINNSewuAPDwBnjb8jl+QljAmx+9Yz2DZ3iZYpnmACQqGsEjuOtZFitzCGtZg6480KjacPAfRwXfK7zFb7Ahb/7IEkgop0n3slfTomXORxTmFIIXl+6orxch5xMGMhiah+Ohw+aBxnlIsB4heNP5NLDmIAmwNtTdOOqTHLjyDc4pcntSCqGbVqHJifCGh/EsXIJVl7PQ3OMcfBR9E9Jf/f4BO+FhLfC9VoZZoRyG56MAJjClmmz037YY7pGgJdp09bpY6WIZjCPKbnlN7r4cYjPN6H9WYYb4Xpa01adaEGAMYhBmir2CoelcpVBMTJhXdeNnAzcsORnqN9AUn8BqesU3Fgv6LohFIMRuKB5r06K7SxiU1eglA/UrUC09gGgO2ET3ieVs895EOv2jbk8+5Qh3pHSm95qF8FHMsyDIyhuiUiTMazy2quRlhM+LVhOepMSXShMYqgUpOMXuKDPXGwOFuON75Q/OSCgoK4aZGE4Mea1Xeu6NuIOSwkDihBYrKQA3gXyISoT1/FNFiEKhgI8FIC/150SYJeu5eDJX2w/We9LWPRWTTNl5edJroyEuKZJVTsu7HL7PGxfjIQ/bh6sBOvM4w7BtqpNwKHxOvfCXAUg1hbj9VjNvJCyXWKYJhxH67gBU3sdX9wHyKUHnBHYPQ5ieEejUBtPRPJKNz7JEaEEgJVdXp2b2YcSsp8n6xTZciuwSssL+Q26/EgfqBajd8pY/TWwdedbtOy0JQCfmmddisZJD5fypdY+WEa3aZhBsQBXNPcbdPngPtxb+fHrDmmbjmWa5REsBwEPx3nlFCQ/DOyCuqZ72zENbNjPkgLddp3ZPxG5XKfe08WR2Zk5U5JNyHP9jAzkrgHY457q61hZdtRMwOnBIv8gFxDx3jP56PN52J25JVxSr9wkI0thmHYUcOKXhSUuOWwjMeuUFrQPcpVMjlIhVH95fEflHffBtvCtwubMNoD786RVqMBvtCeZTmLJFwi162Oh9azc0kY3ZcIWioY4/SKX3u/86LmiT5nNneiESngHWwCwRZhBVXC+iR92LuOlGy5u1RoULi2uVKCRO9ntb8ylz2ftlRuguneimOLyV0tuJvPiV2d3Vrn0PfQsUlrjqDaid3UefJlO41E2w/GVvt4l0O05ASUGinhjqaUA7FGDi1g4GYszewUWd8aFLGVqq2jrJi96wdn6ARMj8TV/r+r1CST1sS/kfYfzUrgBMDNM7GjLIOPLCQjdzlIN+0VJY0XsbUxKTDnzbVhXO9JfjES65wX80iN+Ny6KeXyGZuawCFtnJSRQGqRGI8kJqGwUVkswSD5Rr+cAorEu4Re5vD+z0HtW+ZaLz37pCcPFH9E6IQFsgRSkiU6KraOSol7yFDiW0zWK4QR2S36By6cmE36FHd3quolbATw8r3qhsR0hZu/yeA0HLvKY+wSg3Uk9yWZYKYwAiZx+c0Xs0eUc90aVO3uqFwX+UslWy+g4u8Ig9oxk3POuhuCGtM8tyGvWsgjjAJnpPyMuvSH0/epV7yDpN5YaOV4GJgMc03zWPlrtxMOxLRvxfNPZj3Y7luE8lqXtZjwTOb6wGf9E4Qi4KPq6NQN7FRcF/ldGvkQqfHFyNuPu8TBZOzmiF6M8eJQ0lWmejQ9u/sV96CcBC9waP193rkqNIc+p1Wlaq1MbqBPYH1uBqM2q4jlzID52lB50bCWuDPs8/wKXjmZffcptnx59I+LiJn3VzVhnt+u4rhm8vVYNFthWFHwgBIyIA/iOJkoCimmwv8DlweAMnz0O/L7DRWvbCZ61PcZxCRZlLhqZpefRbmBly+QMnla8FUGpRSwO/JvV+7z2BRLxRG9ObnlesNsUpD1QvaJ1djzOHZ8kW442ZU7avsnozVEMN4esdE32/OIW0vOHryfq/7sztqkIZpPIuxEtkY3MswtUhlzaBljwIlLuYdwiIIDhmgDjXmaefnNFH416YjB+zzszBEw5tFfH6g4iaFiRaiboAixgVhfmjqVij+3YypGUWsS0r99Eb09K9T3xXkzzvlM80bzK01jxCuBFxxAtNis+JuniLBv34ziP6IihzhoAhr9c+e6p45b+Ot2TvHuTx52AVRrWykdptvlicrXzgGmf0nykiy4hqGM01fOm67YAG+ErEfx3qX+A+26kpZheDUkU19U4ncxqmj8UAbu6KXAjhNrMixJUF8dwuuIR8zdX9P7EQV4cwERvNrsB+xAnw5YP1ce8LHm6dh6E2jCYcULDrls0bi5kzXIE3MJCyd/kNSzEfidhg6W4U5IO+D7ySzMw6wBYBub52Ga5n+M1sbOgTDY8AJaVyfd4ERDE+Fun0WHfA67p+bx3U4snAH8iIDvw8GyYMT3t4M+i5UxHXbYIVin42MZhA/MuOJbbL3ChoEqA/egDbu2ORU++0LWdsQ3qtEwAvKBu0FYOc/T1WOw0JjZzdYTGlVLzOdLrl4m+PuUnwA5f5HEnB9FjN2pe5IHtnLGZJlJBmkOIZanLVKUHxnbWqSBcF7CM587sL3LBHSc9H31I7PMWoHAC4QhsvO0pt7iNClwiPdLBKN50n/pmr73ZMioyifHUsx1+ocsnZoXfGFzV806Z1aL3HGiup50GQH66LDmfS17tMl9VgrF1VV+OcQS/p6itlrffdNHzMz8M9bdpyJ107xVsZQ7R1ceqJ957lVkeBjaWgCVYjSiOhc5ABgzBnvZpHelP8NKX6rU7cGF3HqjZWwEZY9t8Enxu9NRsa3CSlntGdjeIko7oV1P5kkuMhhcrf9ELZ5+paEDb0L1YUppk9qaFycmh7gD0ZlmAYSC+zhQUOSoLjmRYU5nnGeXdfVUYpOJTlARgtk88vdUJhtrkgqbjeJJ9lzGU4WpmBy0Lzqh01fNaqNz9tBAb9pPw4fiFL58q6z53pL8ldGNXE1OrbhuysW4e6MYG+EE3fSZwy8wgLg5EI/BibBpydkzt+i11+WE5DBxVHzd/Y1dyzrKsYvS0GZwbd5FepQLPtuVKYQd72+gA1mjYhG5243od/0wYAaboM77Q41YbYtvxsMUsN+DPLC06qGVPTbHqp1Vit407znrFk03W+q2Gn/kwAF/gkvinxK+/fHGrefgaxc6x2fdla5fdd7IN6AwJr4HGtPOMidOnXoNCiwGOLQj/hl16XyAYP/roAaw785219MMcpmtWQU6FXOeEWWJuuBBjkqnc1Np082lw7prLCWD3t0YX9wr/HkR/3xpiF/NBFfCnUZyUGMXJjFTGGPS1Np7luYS9zPvmYt3HCQzWXusXvpBPPSvpUdpbXtGivaaNE3bOLqN2qGOaR8DigS/hADy4ABmRVHJw9PO4cozL+g27oA4ze88MorcqnG1xwk9xNsBzDA+mWFbQorINDju2cDTYZQGMptMQT8PYhb4pD/b4WL8+Lu99x/tO254TcOuhP0KxtGk4adUyH2d/hevwq9Jsv/Bp9eoCmcKo9G9mqi8DkKLPmmC3hlbvcH6EXhwkEPzOsY4C/CIWXNOjT9bdnIO/jKqMazRo9IGd9LdEF/fyu97uyG51Io5DFRRsz0XrGCRY7pLmbYabR0uNatA+gWccB7P6gxHAmXX8RS/sU2pA+gPJ/HWnKAQMNPGHw2oaDAqsLO1iznh2jW4DhQZrz6Q9pNAHEkFhefnjNw3RoWyfXoYQQXdebyCSiXj4TRpgTwpoYEaxmGuN08pQycBQxX4eIbuRIjkqOxT9a9DJxyC9PxOL7xSZVg83E2aXwhiBAUyJHUMc5RAqioMhYmO74g6NYDC0jiCUfxYAfIrH8IM/wFiQO7Mtqsd56o8IkcJH6w5pL8PmCRhbuDpptDv3fc4dG9LieTLj8U8MhhibLkB4y5LQYdsRT3ANcxNpPgE4RYHHurBg5QmKNtHJhzn/1gN/nqR4MNanUL7u1L07jE+FXM1RxRPnkE5SLY2YgRVc94v7QQ7IULuC8g6lRWK/kBbjT/3YoxeSMXSnIFNerfUOswkV2kec7Ktm65HtPLlhLWsZAFxsQy0jRgZsF5vKb8box/X2kpc3GMI7GSNEpkZaALSF7OKBJWaWcyglJsI2p5dxSaUdWi7zRLeNhoP9Zox+bEXH6+R5Z3ZsHScuyDSeqSzYjtgcfUq/quu1n3MxbhsmFNkeQc+TG5AM6y9Qp7gH41Av/exP7N2hHzKOOI86mn1ixxYbj2MsdeHRuYmM6+gtPnNQ86bPKefhW8HzTwDqiwrBBCMvEnDYAEHkwRFg7ynu/GybKK5ob9U1UOmmQ4DT+gV/D/6pP+b9DXV2p6CfzXTf6nokFCKCH8pHXGlFvpxZ+4XqoZV129waqUaAMmQ9+C92+ST3wDiRvtidTW1o5ZLLea40wA4AKI2s7Ss9Km0SeA0vbioAX8zQjqFe8/gndul52FcvBGV3cstbJtZsCyW27oIPZ6LxkhPQTA2wMzEmcBr96cEQjnEF/XZflMQ+1XeP/ooI+JDHDe/bcQ/ZhyIxmMFhrPbMadU02qaLHS+ZDrzwRE4yqQIczvFvFpt9SM67z2N+MXqnJpNUwK8plpMYPfBpmHcXFznt6piFZrR4OLw68mNrVJL5APT5W6bbJ1H2weavN4j5DYkgcR7DZOZ81k2uoqJ5C8N0LR6N2qrBAu0OjlDKT+lKXdv2GZndscunJO717s/tve/MCRkkQ5lnsidhnU5XY3FezwY0OK2qBUFAEEc6AUbC4+CdjpX+Frv8xA76jBX6vjPv0HYCLZU9QD2rr8GTEie8sLPt4Sj5nOI+6mwpPUcTUVsc/i0J/qTmX2+4JPS6QwYi9lWXIsBjAFfSjQC9BXzbSMxArwyzdBj26JA54E/JSCI/fut0f3BS7/m5NWW69hqxKeRJ73LrOeQykJHVOHjSX0Uc5XxKz/pssOniAGXst9KqR+D68dFnnwT+uON8xxyXi84xK7SLxIb+gFp/dmPQEYxTwW2QUl8MLFUK24Ec+7wz1F0i55+cB+b9waEb0hcMGtZD7i0pgaJmGpjptVx6HwY+o2lu2CozsFhlXldyaWTnf2KDkRUqaY1zlXTVU0sXmWVtCgOb5/5U13ykhcLVXZWKyYtsvjns3pbde0ne7AlehNyRvsgBCLnTa8sIm1E1hQJGmi6twSgNU1gwkTuz9XLoFDM44pX9Rq7454Wh/vzB83Enu8fjBhRxDLA3sk+hP08Q6HTWqNdtlQfwVCAFsT+Ido3DrsR0/jad/WPLdDcy7gM3PtAGyOEwvOxlIos+rR89GQumXku2ix7aBAYZlF1/scvn/F4Y5AIQ+61B0GegqYKPmA9rz+LhsEBQqtdu0PiIAZiN1lJN2YVloxL07xe7fJ5NBRNLMOF3giFxy73BQvBtA6MzC7qB/ZskoD8yU6JqngMQUTsWOwF+nwJp8Tfu8kafiv7+4tXjjpuaB+A3aw4e8De11Qx5LM76Y17cWBPdwBWa0DLTV1vKKEc2hV+YznqIgnYC97hDc/QmGwdA62IKEw3RTflkjqclim3IxnlTCRuui+eIw07QXs5f6PKP7KXbEFFq5WgSjLfDmulMA/UIr2Y5d7QZAxQ4jBfdK5Lezz5E/1um+xE/cCKgX+87b3Kq4N2qvXeUHloPV1O1v0kt6uQiQhuFmyR8weoSpwSPZRdcfpNG3fx1Mt+fe7whErMqJ9X7mZCIxY2njGLEUwY/OU9F7W1262mPGJe6S9Bolcw3Z/Tu4y8emJM+B/gOSHcYZTVKHofBX9cq646QBSS5LEjPZx0XULEkDt3yFsZKLNjE32KXDxvAFPwyvWP9joqmA9jhOhdAlWiamromkeNYtSYeheQPxeVODSLzTId5sb/pqY9IdCPInrdewxPHNrQWPV49YuksiR4CDLnki0ml6pSmJEOE1Txbl7INLJQvcvm8M/rsg/zYrXkHa2JtCLZn94OkfDzEcoYhzyhOEbxT48qCwZCzXyTeiabuS7EBYX5KUPpcvfe91PzGxr0uJ49qnAAE7Torhjw5ynyhUQhhNzFlOwKcGR3Qx6D1t36M/RTZP1+kD4W+w0aB3o2okTmLmDZwxOYYlnCduIlJKPAoCWuyji2PAxjzK0/T8Zs0en+ek2eMv9jzTnjbTgHN3g0mn+Lkm9x6aYHVvhg5Zx9daFNqtvhrbssup4Um+4274E9RYR9ayu7wm6xntOzzuV2Lq+sSxzGSqCcAsG3uc5nolMpc5VRbsULk5dz+7CX5DCrhmOPX432nj1MLtaMCHnbjiBrwSRLE+8DTsk/UREJyAVzI23gY7LxmcaP5z2qXT4TiySiA2Tt1SatwDO87AFa75/0goiy8pnJc+7QLELgJrZUcO3eoP5F9NNT23zKAn4ePO4J+3nHysR2AMFE65+lAdiVmdCYOnNANYB4GhSuoZaLPOkkyXcXE/Ru2IvTd+SF6E/66lS8fzKkzn8helFN2P5cohV3O1NDRwpQJbK8W3LFTKMs2+aL+bC3Hn+RKf/b4+brTi0NiFS3mUo6id7DrcGrb2UChi2zDRKVfyJToZ2wgVhjQr7K/IOlTk8n6U7TdId4ASQbpoVey8MU2dbYRjegSSwmDBqgryVbVhM+gtguQ5CgncuFf6PKxsz1s9cJ3nBQtJidHvO1FGYzbsHtvcJuEwdXbDTN/Vc7E3Ht7Zc5y4ewXuXT3BP7p8Yb7usOmDqFOhTjuY+LXdUSojzEAtMcmk0CtdlvHkVvh+HlgvR7broav6339eI8+v4bcepiDnrtRyh1zQ3gqa4bN6Mh83pazDWfG87WxWvZYxCLbOk4e49+oyye50qto741Q2KIFKOQXr3i+JkAmSXkqd7mPo8nyVHPar71t07UTd4Y5ot/W6Dfp5Yu8lxTe6/FQ2swr5/JcF7H7NAL4v1ag8e0cFBWfgV6LOPtjVSSv7OgzTb/H1wf59fgsfuPXk/x7C/0nD8v5GWDzj5iV8x198zsA529808/X/Y7W+U7m+f+JcTng9rtbfqL+aPGtzME4LZ5smylAgIpl577QsGUGfoTztZZlmtOwUdTCFiZNDWey/WLCZ88lvWl3LnfKki0ds1HgQsD5DXqaxA64FhPwzXMBHdutDG42u0uHpiM/nVt/x+X0h5BgTy/2et0qe5jCXAWa64Sv2Zdr2PF+TOrauaSjk5sdzDXbtPN2LYzTdV/qD/dmT9z9PxBw9n7cmtvKlSqVzUGEktY+ho/76nQwK193GaONhA/g+VkadLKJmlZ/1Jr297E6y+9J01shdsAvCm/gcGurOU10F5WvkS/yUru4gIzgbHnagVTOSAOpq+2n6AGowccCk2dvYL0Tiy6LZVScqoxsXAPlxm5pjZecx9xcDZiPTGHtJeAQtYRVE719MeGDvj8BYvb6jAy+IXxHwMMBm9mRPtR5ubNIgc/DrNc1i0u7k+KxzPhoMV27GH39ZsjIJ2MPBrErH7uTTEplMus58ckJJlg7bWf7iSG5gdJNYPJnHQ1lJ11GfZn1mNhvow559GQSgPieDr7BURkfRrGC69guPfMBGP20XuMUWIKD9RUfiiSMwxHmyXIscfs6ZfbTO/OkYOofd/rRhCG7Ko2hhNZzYEW0xWY9lUkWBjR8Wfa6LSO9zEkbCaoSVL6YkHyWejEOCA/fYSSFzoqzyes+wFI1Loht8QLe1fiKrB0oCD2TtVw5Ho5qzebfVFLPyfaLQoDjb6VCZrdkpb1pMpODqHXZ9baxYI1Y3F693geaAKFXVCnfCldA7H5sH/sJnKFeIHVDoTY84+qwX2bH22Q3ooak9IgKW4+ANDuaIFGldaCyLqv1wxx/PXKX8p4yYOh965XIfePlQq6c3Nlj4SfJPO+c1hHQbxQFEJPkc5x1ZccyydSrEX5zpuiTs+plh/iO8C1t0MUIYwAGqox2s5czLjofBXtgdD7vrE5xITld4VpZWn9H2IBtoJ/GQUyenN6ZE3aOPFxz3ErRrs2nOzXujTnAu3xGo0VUSg/GUI109G0YJzX/lo9/+ln6sBzK70woBhfYkQXZ8qKQV3A6DK2DREICTTXxMFknZnZF1mni2z438nWGnydj3h/uyMEx3rioYEG+0ik2Jxrn+64Z3bYZgPUB3JCRsbdrmaFdyII5OQ58Tt+oWa/l/qQn+tCNOy3ncWILtkTClTu+iRUEMXiMmN53v3MTncEnzWgOS0DTeh7afFcCsv3hI72TmaA7r4FPqwPkv5+J1qA5WB15IqXAVqBWuUpaVZp2Dcc7BbuKEpA3X4P0+tlUfxaco1sF5PWsKJDNWtKbZc+GFNo3MPJwntLN9rTXueUeSRWT1HwH8fnZFfokMPtEMt5rXu88EXhUOremY7PBzAVgrbXpwK2/YhToOgxkAv/rTnl5gxqznHwf5/oZjdJBBcD4Gyh3mhWwK1y2ZhiBswHfgbdFxwNFkhJ4+jSMyINLJPs2tTkQrr6wBRB7z4Ng3qeS3hlAZfjkeZuXQWGfcpk9B5er1TJzziNxeimCX2Ese6pNX6Ny/FtB9Hj192rfPTNByZ2gI7ERmOdZC6l4Ldx6WGj0Ma+hAFiqq4jjxHuyjNKDkM2rb5sOfX/erX2jJ+6PQN3JWE0k77Ue27iDw9qHc5+lOTx3K93rFdwyTBxPWQ34iKAM4TeNBGf2GZLIH++bweEK5A3g/Bb2vK2IUbiJ6aQDgDtxAEUti9N4D5ick4lMkBzaL24BQEo/Tb8Yg3LdKeFtFERZgUzg4dQhEK1UtcDs5rIFN1lV4kwWf8nMgHjxRvNXpQj7FHGQ/uDK485j3RyEzW9mJDPvfaKoLJi2BfPhDLbmCLCFZw4qRXixZaIn+10J9wfiYVOoB0ruuI6W+XHks52OJTcxPYFXKrD6eFJ3CgbIc7Ca+lJy8FWqeKLvDBHwUR2LcfLT+XZnfFyZ4CcX33AR1hHdvL8ykBrJ4Pq5YtNg9sSH2ZGDOzWs3KFf4ILZT6Vhn114pygUXDtwmg34k5+VWs5tHE4x6Dge5yjQtExhYHTSbBB0yzsdirl+gQv6pKw47bj2TmGPB2FbZ4tyC7wW8Ey6h9Kb8BXQ7VJxJ3OGOLtQlo9l3dX5i1v+wbDsO+MBZqzB+c1aKraE8WLsGpzsjeybUGnvU4yr9NMI9jWvw77p41tU+x0734uIGHC2G1cFdn/KE179cQQ/0IPzQWDf1IlkVm0mRV1RrODfy5n6g3tH2P6p5V5zjrwqYxK9Br/FtKC1TsVL5YfiCRNpWvdBn7IRPCAU2UX5n8nZXmsNqIJ3NHunS1FNni5EGpxdk1sRZE3rNOLC5wVub5bJiWnA42pPsI5xTOW7K0x/WsH7BNLnrQixmU7ewoT2JAjLs6p+1GN0Dec8j1OVMxY1jkFkoXjSNZ3fUYmAXj6vHsBNgRO5VYagHApwEl75Q3DYlR1JpqqcK/D5glNYpFXclpUM5NKrQkCrftHLdyxjf2X91gPUVdCRBI4BRAPIDLMRHvG5rWbZ0LqhLZwl2nQeNVVfYqVtG7/w5cdTvfqsU3qrNK/OfnDIjVSMdKnHdVKKxe4AaJzHxi8dGqp2iwRxc5x8P/Zp/9qldzfrvce4z5C7M5xnX9zazLWY64rsrHkiZnP8lGNBZ1DrRuJ0LnNZEmYrTtkPw/wLX35ma71Inxx8w9jGdCweL9tIOVMS3F+EfXDkmjXXtMV6qbb1punI+Fi5JpafX/RCHp8hxZ3R3+qbxmhTlSF7IAJM115IIDqWhe7oXFuJ1GwX3ddzi0c+zGhF+kUv/Umex7M7kVd/PeLGRV0zWirwNieJAFEnuwQrWAbAgthtDDB6Pak+tcvrScFZ7fjbdv4kn7Yg3u/pVv0zjw5uHKj6Enbgm1zEgCLfAGCKM/uaJTnhH0oaoGbRyCAc/aIXRvpFgZN60uedNLpMQYR9D8Cr2XiyQoUfAmPb5wkR3gjQjowr0OMjhrWsQzinX/TyGXrQIeAL3Ql7j2RdsQces138TGjHl15abEMZJAnwF6cFM5ETMWge0UgBhP64D9JfjyBwUegn7n1jU/u+1LBhwHRRT1ceFEFZk3z6QRy2GBeQ5EEP2tZjB5YwXt/xj+hnJuP7xRnvczTvPDckWFjo5kEAMXdayaEs1yzFEQ5CNUKOchQlIfM492eUTObiN+ryo1J9Sgr44TtPCFrqgb20VW8zd+6Qx8VzCCNYecAXflPGg88fB82vlkfdh3/8xl06TXy9+Of9kjulPXbc7VbpStwV6CF374atyXaaYzFZOInUBtaXDCZvceZq+p3A98SPjsn67OD+iuCNpXS2lqM0bxirxluygYaj1OU6dnXh0HYdycrI6oQmxahjGH7Tfp+b6kM64aJuGCSDhLOUj6PeSm1D2AZP6LWJ6haxIMHmdRBgGf26LqcdG17wn+jlM0eklzSyJ7qTIFNaodE5l4hS54n24JJOQ6Z2zGFrKhSWsLU72qzbSgNq+q2/f/ZnvDuk5f3dnHszN9ZzOiM6pipmPhe/JaP7M25XPi4bLWxrOKxwrepJFcBJYfkFL71z9U0/Ixmfd3IhZFKbmHjwdsLpylYgl2IY/VhEPRcxmRE5LzcM4gc00m/tZL9L4Q4p+puPgJfuENKNHccVDddzT5TN4xDLHGjTzNV8AsGBzQ5VA287N98A3Mr1i57xzztKcFUcNPmOSWduV2YHC5DwsSVb4D7WCagGxriM5yVZBWRN87GZQQ4sLnr9tmnzB/4Z9scfHN/qCNd4KlI54vPoC6YnkA0wDGLK7pIN7mheEexxS/JsadpRn7H0BS/8o1QY3FUX+jsPiF8uzThPKoS8ztss7bG0UeJjR3UGqHTiaQ8I7fIcOcHrdfrtF7x8RiKD9D3hEO8YJY7j1txUjn2uKIvkOdja5Ou4GZktIrGWwBPqzjkxnMC0f7Nx/BOm6A+1fpqQbqTSI5mDMTWwqQIbOOY4N+8aN9eBd21MnhAPKvoDXVM1EwWR/8Uun3EYrJcD8jup4OTx4MTQNhXFLo3GowDEafS4tHVBhjFlAMba61zRKi0c62cewQe79CfDaC/4R/cQBa5+yUuNOJJRJV4tNmWapjN5FKOQPVgf1RKACXklxnb46Tf00lnvCw67x3nu8OwL4HkB4ADquhrh2NJNeZwnAeA5zM5htiMgbVSZoQU1Xo2Zb+gF914J9MCUInRnpWMy0ygTiHMalJz5wPcJjMIAMHrEi9t5OcAgRb4WuwMmYGhQX/DyKRbm6Pa7sHVXO9MDy1v204k4TdKIpRwSMJlQmYERZlGWlYaizaVtlN/OffQZKd1f0AG+ze5sKrEyX1j4KZktAsFhLCZabV0oHsLSjNwrkPuhLRk2Xx3zXn9v6tUR2YuhXsh26zGH5TKcWgZmjRfjs5EBEPIYNLeHox65DIDmCgeqPlILnmWx42/s5TNBE3wwmApyh+Uc1xKALxXkUa2ozXV31gdbNQdUJlL0SBMyjOaKWWjeqh1+e3Wen5GWYHE5fd4KXl1wQigeapviQIMXYFeJvQBrJg407lqRwYHgcz3FojdP0Bx/e8Xop/2Xcf540dcdSuCSAfVc+XpatMlWr3NAWZq8XHXZ23jYg87kyIBmJMLjHvX46xVJf3ntjd+fyb53BhyVhrE8pBs3HWMCvaoKbAQoqgal7XVyZZLaG2bWehlY0f+O6PlHZ43Q7sahWBXRjtC6SKxB5GtCywVu6eiv4Io18KP6qsW0BL8o8otfPoPkXs/eRk3QnZ7wadrrUhcvlCVcSrOOGVXGC53iZMVuR0dFOHE+WpaJA0ar/9ToC237jKRh9FzCnBgz7WpgzteVntucgJv055bSnPJWd+PbJH6bnZ4ck97V8u7ljXdWmnRZFWgrP8Hg1CuxjIRnzbS6aZOdPj144XI66cGfUCCU/ndED2c9zoMx7y8u3OmfOYdPZV4UZXSITEAFojRqjnbIUpzAqOSlAiN4Nmkbt5oj2X+DL+/uFeHoXj3vdqfZBMlVE0VgT65X1qzArIVbVluCV+eFtPMHOBQy+wr0lRxq9r/Blz5RBMwgwu9bmaNaTr0J1cMtfAazk8+FWfj/Rs60kHHPus504Nc+Rh41vfh3qvQT/4S5e4z2+bhDqURrAfB3GxAdpjofZyh2kfuewPpxFSy3W7DDxaTvGbHjdNH8UzNH1J7x7D1MKy22l0EPdYDzmzTYenNxOSwue5AYIL/t9N7FY/lFL6QDpa7F/dmyGysBAeBq2Lzfd8vw6aYBft0iOfW871oDbEcsiCm2NaWlJfQdtvtEP08pkf4I9+NOFS+a93k3ZU1THzPkom6NBbrwAYMapXgcEmjdJM+NlNmqcyx5/EUvH5NOCSgWvvMQFTHaXecxCH/ECKAoe4e1kRdQgg0YjjdBaiHWMsZxvNgxbGb/Db2wT/slIHUw63coldyWxR6qDbmeCru0lOmqp9xPvsdlVQ637RwGnbkc1YgYttP30abnA3Xr90maozuvLCRwFrNa/dkISEY5pzi6dSuJRUOTD0QX5tftAC7awPsuzg/bt+Dlk/V9AUvsPviGRcd59SCoRZ2ZHdPi6xBgX0RfrlCe004B20yHzHWbzybK5L7T00lP6/WMEXsAtrgT5NHwn7iduckpFzfHCOQAkGe49LQuGz1nbdcWqFVH3gmL44Dqb7X6pwQKvMbNroy4Y4K3stsySg30qWlsXJ9s7q7iY/GZnyEHTyZNgYIMVxx/GyLZ55764+ywtTtt2nAZ02CCQY0obeIgqh79hJGdVyW83KPUBZ8kKj1SKmwYvq4Xvd8/E1wxf/FbI4TPvOoLvPielN6QBcC57X1GY1o2Z2lyyF+jneiiKDbH4Fn0v9AF5Ls7KdKLKO9YiZi0PgragEehwACtG1oU3ovNGwnDEggtwFdlrL2AOJe2oN86ij6FpYMk1Msb77Rvten0UwbXZG3tVRMc+ADYb7krpq5p10cDIS/MKZH3CVzv9luZ9I8GSRglVqmhIx4G2t/46E+GeX1No6dki2s0dhzJoXHMMudtYOM3HPJT6tfz5v3lujvJsFEkug+zOMxxHdu+Ej+R3emQCCsDBZFksYhLbn0uW6TDPuy/JS+foWtAqABXPG4VkS3ntCXguoMgPYkzHlvsbVxHpGjj/Lz0MI+pxCazC3Nv/d1/z+8fPZ1xGnzUbvL2MHOStWFORsy38ZzFth7rkgfU+HLu5SA+HmU/6J+hl55LfPQJAa9bD+/uIxNX5GJdzjXBua27GE+089xjN8uszNLIwkPw4Sibafv1Z+/5z1tKfdIzWKU7IL0PqlOqHdNkuNk3VlNqWufS82wCVGshcShLO2pHZ4AoCv+Vip+HmFmv64bjuyHqMbhEe58R9nJWanXnpdDB+6sVUYu2ngUukMlE4DKxodfwOxgZs95o8qBdjxm6I+tpxspP+3iRYTCFKIFAiyrxGZjUWs/EkdyQlFO/U57grtpvlzZiP+P4ejaH3Kk7AFu0iWsxu58Vs9xNU/I51BI3htwu5TmTyuUUt5Akrtci9W84mP+UkffXcW9ls+dND0IfzobVuW0GdOL2WRiW8AwfAI2GGrbmac1DXtyRx/I7yxCYfMez9Pm6FeGpS+Te0sAiaebQ8xmGeWep2aXUwLbqe4sBJfu4NYwARf2MUvrJGb3ZAz+fr95pfKfDXex5HeY2H8FKgcV1lOCcrOGc3ET5FuNqtl31DLSWVxz8d0QAeT077QATeLdLVmMwQnG9YK0UESHqqlHbHHuJad5S2fjBSGLzVugeLnOAA/2t1P0E7cEGonsvaGJLNycA541z4XsTsr98oHwT+4WuDBBtwIC2bMy0lZFGfy3XN+xCe2agjwAC7b0TnxUVLeO87hfd4mEdSN3psxXtPHw0Xp6Mp8xNwCoc87o5vMvlT+DSG5pRbyy9BcamlufkLBPzxq9lu5ZlZmBOlfbDxPzs1XpNWHoDKr0hn/twqO89kQ8ae3Yayp53hBw75Rc/n1gsiyPshP8GxqQBpLPhIJbWup38yn1M6bKBizYx/Vnxwj/1Vqw/r/q8IX1XmmbAQ7QqM8ShDXRVwzlgb/G0crue+mK71zWtwe37gescrl/o8jF9rxdsCz3upGHn8ZLFzq54WIaQaxAu7Iti/tznybjxWII6d63cjsy5Og6y+psz+vR/9CFUr8frTl8G2OgZr2Ks3BWUJ71u++76438UwN8wFVJIFBv4zQqmzu2lhN/p/QR94CzuN4XvpD12MHau9+WEpALa07lVQcQs7WiuICtwErfH89y5dtlgWbZv+XsPu/SCScASFD/Zncm+2RcgAczFPZwIWGJ/llS2GNGWQzAi6Kt7V2L9MvLruMB4pN+wC+39q8CpMECKO0vti5gC4mYcvF6iQtdur16eJrIyLBPtkg4lXoCeh015MYzfoXVPgH6fwGmv6EF3uHwayeaHxEoUbUfS9jyS0gMeVlC1ekhVjrDLgRqssb34XJb6J6DoFZOcIgIScmdTTqlNobLXNjDNBraAyxBRI7qKwla5HWwCcj3m6rTgMsgj/fkYFfnk50GRXz1VfwOm07Nd/VK2fWn4wPlqDGHTrwjQypKWubGUavOlpHrhME5/hl0+z0cA9gMVudUpKzBPnrg2X9litGKZS5qBBgi/U2uPffBZDYfslSO6dzpz9id4eaFP8z7H/cX4G9jFmrnxg06nAQ/SFkpC5QQDC6CutT5u4ygLKRPQRaEAg47s+BO7sM9DkJhzQu80GqO6lnm+ijB5wrZ3rPCQDsGrmhMd15DGFbgwMQsQe6Xb9dv+2x9R+vQq8s7o33cUWB0eANi21xTqltABjO3cptWpZVmopqMfHEbenjN3KK35FHH8LXn5WMAHQArASbe6chsvjBzVpsDcZITa0nzUS4hBiJ7lxgyzioYV+6M/D7ORb6f2E/jo4+dVjP7a1p2JBOM1D3UcPs0kxNUzn7RPPRqry6fO03AMo1n5JaleLBhff5Y/Ay9gKvoTZfBh7nAPqmgcVbtwOWe70ghkuhcTRsQXYIk92LdLl/fFeepGL+QayT8RvqxBkHgmsrKNn5OdR5SPQpwAhOtE3eq0Ip42yWZszkPKIaHxn5g12mhwoYQxUgouqZGC69Qnzl98a/KaN2mNXYbChksLUq6KffuFL72BGnT39QRSeuOegtMO2Lwkl94yZRVAhrvmWiSyAw4hBT0xq01/WtOAcgl6lW/W6KeOgvYiTXanCHmtKM1T6Y30Azm8nah1hbUEqpSAtB0zm8zl6rbYLU3bHuXv++kfItWH8T1f90qDFeeLHULbQczGRA55KZ+n5dCu2RRTIcu5AP4c7R7rcB2rv36nOfQUYufYIBD9idAbiJbuMY3Y2tKAdBwLdnIxG0hcBcdr0XmVRWGg2nXcQKfqeYb6mzNin6F1j96H+brTlGNJEwtjGe/XJWaBF1YrsgLNg5/4xoNBkRkvwPY5HaeGy/fFU9TrGj5vLTz7qIU7BZNq3I6QAZOseLpMMXUWi/LjHEU6MmmHXfZ1XTYcHNHeWezdb//PZ5IcSPqrh/7uJH3hwIMJckdgrmM1yxaVmfRIbPHyQIpT0dC6HqyJAwGWWofzd0YPfX/o6BMA7b2JsRNqDjdsw1UbpSkAGeQ6NhKu/gZVpnnXdl0BzCQwIIDk2XeeTQ8c9PKuzjxAwW5lfYeh7mKcxh1EacygvWtaGPUDUwk84H5c/S1FlrejksPAQcVvfc3r9anNBJoDxBfdOcDLZY1mJ2waL+oqR2zbc1Vbn3jJN6CjwE9RMnot20Grjtfy+wYC/3SxsGd/8pneCtuzo3eo1AltanR8Km1UMp+Vx2FRjpw7QdPKijtXnrAERTjqn0t9EgRAtt93GKkbfBFtJkq1CsBoQqhwdFZP530ez6vp6rcZLJ0FILBwDBjtt6u519V80lMALW49U9YQQoYJOZvkqFQixuyXtp0tVTCLl9JgJyqgZrKvy7qM/qK/lVDvT9UQCF8fEHqnEM80OwObX/RcCYr4qjqDmB0rBZZt456at+aQzeaDdSJC/Tr9kyMvNAtrQkMauG6g5Dx2JbRas2diinyy7RiyNb7teL7qyZf1z6zRp1H1wWgvP7iD/nZ5nmKbmULKh2Ej4C3Evsq0knMVhiBBpNmLdGao6LBCsxX/Zo0+vSVv1Fsj7tTBk8bcwsdlaszLkLfIyFDKKNhQ5F655COpzbgTNTZbdvidhN/Iyw96fnVaAFz731vpP7kD/QkS/vrH9aB/+sl/m8r/xrf8fNnPGvAvzr7f9F+9B/35B0WfWUv9mRjaQyo3SORG6M6CKPai1974WtAGGoymJCdwLzKT0Jw2Zjvgslux2/xp5fqUmf28Pv3ubxfcwfCa5GrnPeERFeovMp1kB9y5oZ3ssl1xXK6VEItGhMnIivpUWdA/3p1lPTq+Acm59Wr8TJldfXZyTmVLJeaIEJ4diKutYPi9w0YOuMVF7aoC6fIdRPE/UH/ME8ATMCBy632JLFPdr8yAHCTqAgYrkTMRxpN5GVayhHBMs9umraTgfJ30pzGXd2TTX2vpu3nemhPgudrDZlIZxy1snKPFTW03Fh15s2YsNm2l8GsZgQEVcpbN9Jgg+6O3cPHe/gbqTe/w1GbVZMyJN7BWqYhTRbdyM6cNN2VxHNa25eKWlDhISdot/+QyyWdI1SdDRvtt3diRXEehyDxufpzAUjhWDs+AgevRcqInYAhHpspJcjoX02XwJ+6N/nj9TFlC7/766p3Qozqta/3Fj2oHjiSPKwd4li/DxoGsQU1sGOwOmGPNbFhmWyf+WeiNMfiSJxjDnmK8cXR5E5MOM6VSNOujcbXOZK/Oo4CPzV6xnOcuXLbLWo4YrxLR5+ieoEG9XIS/Osu6cXSDE+duybaL40zDjlMwpsz7uWElFjccB8tun3XMp6kMSF8+1WdHz5/HXSl+gFNBd4Z4VqwvRy58rGFIlTE27MVKrfmIwM6rNhB3KWZIWa1aAADMefms1Kf1kF5o3Ut57zwqUaZYeZuxmkut43HuPKZMUiuTbG5ZBBpLoDOyiPnUH8RZrvhZ6PF+9qDZo8+9f9+a7pUOtx9kJiaz5ThUy3QyTUpF1uqQWKdzx7oNSdMwnUectrO2z0qc4H5FPWbR3+G9lZm4hsG4Tfg+sewAbgOUyg5j9RkRUgCm4XH2GRzypA9ApvwzXgn90UNKr9cTCAmlt2pScBF4zcXgghZ5TnIH61e5R9vZs9osAFDa13Pkec5b6aPRyPxZqL89w/qDMLDcnSEYcwpEeUTThUEC1zSjQavZCLUm5OdJgSTOGP6onArXpU41/azz7rOYe/SlTwy902EyDRsdR513OXvVrp22s+Clk2+5j4RbNIWlc20X2UgkwPosfqTh9exPOfWp7a8ehbnBFzcTrdMSC37MEQw5fHg7dFimil6r3aphUa/DTqII4ELoB60//3j1d0nRg/aB9I9bvRgZXdI3MazjOTS0NFBX2bzRfpuGs78plitGibfezkWtp5PEP9KA6GdaD0gd4ncSsqpNqvkexHYLSteRTJkSUJtocIp+O+eM0aAkyed4KFeWE/WF8B/o3WeDvnHvyLjnlJJDYcF4knW65kNn69bL0eCH5q6lsSQXego6q0udewCmg36Qwx8MdsNAEkCTbrZRJUAOUsIGpur4QLjOZDdMnxYfx1A2Tu2IVU0bbcWNkYXQBe/9x5s8+4MVvUbzQe88o6O3dVXeeGUqMjuS87Vlosy1DHD0kzg30lP4ah5WvTBZrdftB6H0aT89KtzjmeROB9o6HwO2uohxcE3a4YyD8donQ/Mlg+Rh4krbyx4XRaubzJB+gAP7DESjL/zqEZg7vuIQlG5gpcVoJs4vCQfpRzFPlRnNZk6EO7LDtliqm5ZSmy9C6R1ofQY9ft8qAY1+xnPRWuVjclOc5aV9DWeLVIyjj9t0HJq0reyj2Zgmw/ypS2d/vF6f4hpwfC/E79RViwi85cQqq8mLI4VNoiXV1sY5TJW6YwRexyZFthAwWpd6avtFKOjzKBD7GNY7k/iuQ8gBsD/AOnDuaRPOnOIUgoutzGwNlA4k4Ks3Vw2LtBv+AQ4vTPpQc/zob1U8bj0nl3Tw6znNFkvDAykkTwte9jEt4BS90O6SFs9DcsfJBYDI4bsSwDpQJASeF5E7WwqduG9XkocR9OwPJlEAe+Dlk0IMBMU6Vvc2gMOf+HrOTm3lB6LQz7DnJ3m88eOOXcWTGpVkNCQZ9XZdYEFLBnvO5vGoc3Bl5RTvZ54mq9FCfdu+EAWTXugHWgSe7075UyHwI4YKBKIXbMe6Lm7ZJdm21WN5zPvQbG9ZGecmtzTMUQzmsxAGl/Tq6O5J2a2nlLaF4nlvE2b7cS62ocvAx1YjpQotYAfJtEecgLpfx+bKsaTF/vgk/hkABZC1n+Gdgq6T5Ma0laLiSySb7XahgYcSlcsltroQfy0GEAMYkJEqwX8AyovgHsKk7EVevUHmhtj1MQquzGDx1AqUxE+lCQ96VDc8a6WZqnM0dsAjnXCd8fj15+jT8f18cHKTvQDaDplNkc5DsacLB1A+VBoeRoD6lOEWdnXldd/O9RhZL6X+8X0MPz8N36CztFea3rilfeE7Zou+gp1jWEyo0wwocpBrjhZt/urDYgeDFOZ9LH2l6Msqnr2XDjgmvTeXRIt5L4OVaLV5KGRTRtErpLBjfAbDcp7NgQrBs13leUUqT/0j4A/cG74ZaGyflX0DdfWZMBpfBXcBG8y0+L20EV9KLWsGUubRYqc0pG06t2t3V1p/Ck8A0vWO8v5m0/tW5IiLpO18FalE8vbQe3/VI4BZ09KHanY3ljkZd5LJ7duwTjb9YPD+dBLvnuLVa2nu2DsUm8YzSQzPft2drRkIpgGbEdrSwCVycA6xtjgdetM4qfbpygeI8sI9bw0n+Oodt3eQw+FlLcDCD+raPgK4z0jNMrgdXJ88pT21qPNWJ39OZbTA0n9ei2A/Kov7hGL0vhMKaAjs8yLBmTlgL5NxxgHszoHolE7LEyyxnduGwVEUAUQ3/fRl9eqqXrPI+4oU32kW5WubARo0Nniw3dmvYWnUzTgfhvOBNQGcaXYRA8A4uKlb/DSVA0hhveATbDjtlX03ZJylFcQqE5pbJLPLQ94Oe6F8Tsrv1wCAdivL5Prj0sK62WbVfkEKBbHrb/A9X3coehwKwGu6z0ucwxWOLQNgWOkOlnz0fgvzPua5qrqsZF6HbIRcPwvhPqa6l1/y3lt0pzjIrNh4CQaOomv1R4aztP2VMzPi8Spq99qOQNWGRa1bZIph+gEp3QLBCu8+CBSc+50Z3LvfJ+AOilYy5sUumdGUNVrj6rYUmTBo3uliuApzKL7Sxn5QCnn0kHmfe9fT8TfcBV+PPYbUEgDvNA9uFo5J0JvYNiwWqvCxZ1CrupntmC+gGT9a+/oZfEIxeXP8vOMu3Fwlwasmq/PbOGigMeBXkzV5H9ihxxbk0t91ADazBxTBsWw/K4H56ZgV3CzrL5nfIJooi9InFfiJz5RyF1JNZ3ZuKUcdMDJkilukehaqjVvydL1+YMqjd/P2xsPPG503iOaWHfxoodu+aw7A6iL9GdIxZnscIu/R4zgpIxZ1gTTAvr6xoSft5geo85uh160JvhFomJuKjWy1dptxCnk+JzTKIRkV80X5tPV+o3htHh0ruXb2g1PAm3dD9IaVwEbcWYnXyQLpKm2QwZxnI4MaPTl5oiq7fRkxP89hj2q+ZrSyK7PzZ09waHBNAMeBZ97JtVKgLVpeR7BRtTReuwjeYqUuL9K62nlbxDYiSWU5pPXEn0H+RFLYZ1I16s8u38pJjguHH3YARhYFfMOFIx6BXe4DMZdcw2YCpqUuIxzoOddrZvk3kPIpZn4/GZhwdOcNxg1wCaB8nmxqRx3LAqTWgF2qGnwiB8kvFQzIxkLahmklJHHyjaT0kRa9yITT1615RbNKXoew+6WBPbtoZRXMD1yevBTJ6xmI9IduNhoZMwMIU8cv5H90K94f4UFwhnd6ES4KBBxw8sgOpFpcrr0dC4qTXQE42JNe9eDOmMJtEkjmuflvMKW3Dz0I5f0AbwheHhvgfIw/8+PPbBg69nTOSBurvOjGo4woSPDHsGby2Uzq42s7EP+wzE/Zx51Ztj0dfYi6JPiRa2WX16o5M1GgrwPOekp242aYixsHKQtiKv5IXp+b1geqvJ8fUnsnx7WNWufBkGraGoVYTrbtJ9dupWGp4xAOuZ5F42lcxjaT83TDF6nw/ggZZZxwwOV3gikHuNdatBHNtXE9M2jrhQvsiaC4jXFGFBTL7ijzRS9bPtb8g1T4qzs/+vpJHt/wgQK7Ew17sAoHeeAjlWn3aGe9SAyfac6tjzsrdmfrvm9u/Qwk7MEU3GtZQMLZ607s+CBomK9tqaENQ02M4d2H8dqK4d4OnowD8I3uJ/I+X5cewoU+MOUFXon1HuteBX5DkxoxQNB1VCILvTh1HVUdQ1FWtIJGJCwbU9J73mQcPdMCNvkBD4C7OO0P3X5emrqDJUEErkGwo1xZ0HHJHtzTfoxDtNs2bDXrmAa9YJpVOQ/KhvGbVXp/arVIn1J56/WTMoI/wANLMY+XLiWlaOkqyamH89Tcab9jhFId1czZIhy3+AelPHu9x/Px6kP72J2oe9oabmsOQmw87bxPrgg0r8ci+zCmNPOLhToQnlaxu3DaoH9ACv7M7KMcEN6tUSCqnclcZSQ0TLkWNvbS5zOjRoEDhAPI4YDSAYh2nxjWgMw/kyx6KOXVk9L0hV49ZXZDGqxPQGQiltNUZgAB9WLKmnMpKURUp7T6a7jwukw7teDWGYq/oRT8ePHXD1d63KnJ3hBdN4Cu9gjHPO8MXXwGhL2mcaZ1XarN23BtYHyBLvHLcaCIPyClz2kBJ0v73Ko7E1hP0PmgZlZqvIbN8+Lzoh1a9Ra1cnyIbsQuDEUulnMrZ/LFXU9M+vhaRoHWvtmdek7WtnaxciUlLV/Bhs8bavukwcVfw2BXDcR67oG1YyPxGMmUv4mEF7DzV4/lgt7emsk753kJOi6psjjvxGzBSTEsS938dvGqSQIROCOhvq0uoKL38+uU+Gde2uP55r3S7YaMC7oDh/NsPNa423nXIZVU7VDjvAZ6nnVVoeSdlVKW2qQ98Dff85lyDR7pZp6xLHzIA9XVetB+H8l2WTNf+hTbgBpJgzVeAFK9nKf0PFray49TYq9O/oBBg5DfeVOZihZ2UoR3TWbqjl5INMR8MmqEZiXQSmfd6LDCoZF4xYv9RKL4g/Yn1AALvYHG3MmVXQ04pRgXc45OSFF5ZquZ2dUDoHpYj9qGPqOLDAujIz7OUZ5fZXr1mWKAhRgDM36D0u6NqLIuEniQAnqWqx80Mydxbo1cF5GSiVzRcaBXQA2xwX2Da5+wDYGFOtO8o0xzXKe1jcSTCa/ZG8lyHs96Dhenyi0DpxFlwMnncuBhYPnTiPL8o0t4H5UBv2B+K2mxqQAciHA1ouU87TUrHcmxrgxLC55qi2XbNiHNYJdzcpSrbfrKA6gTENo+OI/f6UMB/zofYK1bU9vc3AoEwkslWQyUrRJ+MKVOnK4KHfuz2EiH9k34fJr9WJ/zgPGdhRwg+jADjm+OWLrgdNkwAw+D+4rDWS1GEWOSKyV7ERUfyHyDKR8JR2/Um65uUYui0ny665yPAajFFIjmdTcRQIpgor9+t1S9AwZDlqR1Xi2lP8EURHF/6qkX7N17FmFbd4pCUVEgQ9HBs+hv19OKfXAo8bwWYvfVbycB9T5HZifxg1IYe4JE9F31aWw3Yl4i4+OwjSAwEwg5HpwyIzhGa1y+mm3ANAYLKr0v63TgbZ7YD3roNWC9GRNAyq1RTgCB1rMJG3M8mLVSubZniVdP+E7EyKrThNb+BOI81mQL5z+pJUy7Kr3AshKgTDe8xU5DikoTKcDiebWNJJgS9nZ2Tj2ka4hLZvlcjCWaKlwvc/zAlN78BKfWg17vO0/cyTilY9RHQz3GevrhhO0sxzBnvGxA95RByqaRKtpynuluPggPYArtQAU09/Emt2ZjFEtxtCsdJz6TVe4stEoinhvd4YdP+JwB5hW8DWsMvFIRF/mNHj96m9Wn6f2B71xSnmbGr6nAZz+LF5Mr4ZzH0OyykKAS0DRzpM3HkOS0xwqMNv2k0n+k4fWkHBjgHfbX+OaJHrfRoeKu8TimOBbsUzMxYtClgIhlwZg0WqC8dP8kYjpK+TwmATYC/OCtulclZsxzXZY5b8ofFR2CmJMrUyNNwWQVFndsU9Nyr7ls8srfUEqfe99L5B/PF77BX/BwsRbROm0RkI+Y88qyB+IUDgUm4lQ6nfuE5FABQzg/E6p/alLom3+GshCARfwOwHN8T5aHoQ17bsbQhJc9ZXG2OWU3sssClwYTnwYeBb9gl7F9a1Jon1MLV9RfwLwzpJvJs1AUs1tH1uvVqVvKyI+ZH/1N8jSodKE9IOAW+7XWcmw/3u/1aaF+AogE/nLHJY3iwKswfET7cJhx6jVRdRuKSctyyZYl+NozpxD2PpMts4n97Aj15v33Z87HrUek+hDB/h6bs1ZN7dzEIJpfyj5jAA1l63fF2jngGJUbT3+N4886cG4g3W9M3q9bZfGNjGK1aTptFCmHNkt3DeM5S14WLC9GhTwDm6YtIeDuffDSLzzpSUbcA+/POyWSn0wvAKAjkjQtg1inMlV/CaYmp61BdnQ+O5fJEFAQAO+N/IUnlMJCr+dNVz4mcZQJzMxep2aZunYtJIB6swKtldSMqwmEbQK80TwOYCJm8S1HAUFjfTot6ZbuxtkBD2brti7+xMtx7RYdsLOyg/3R9cipTxWs5jgGuMPrlPs8ifOb7Hn2wAbB+BNvuMEplF4EIe0486Hz4FawpAhQT9BtC3yeCh1YXf1EC3DzmEs7yA86Aez94O+eVuqw4QZmqIYNoDKuouytIJc+hFWeXx5E0OlhV9yurS7Tii98AJ6czy86Qb2Mlfa6e3rr4bI6u9QqFsOGDZ9KMH5WzRAAy9viAYHYeubRDKMV45qtkuozsaSnelDvpQIZJwwo+p0RXmgi9hyYTkXgFo+jBi+iTVzxwo5pPLKYtdBkLImpzPG2kB900uf+0FcfdP983CkplBPNG0d1JAUYQ3BkPdSVtxkomcs5hzNosBVZ7qcvi9w2OgxfdII/o3a7TKBbabK8IELdFCNo5zpqndxEAdQ1JH0vdvHriUcdFL4s8zqOf+aUKO3vy2CEAejfaW9CFSW/jtfBx8SmMl8qbyOKF/LaXVqO63l5nOWc6Yy3SI9U/bcehSPWy3hevb/pzrPMEUwDPza0J1+vPQc+RW34uRdwPo3po67HtF1STf4YV5bGdP3Wo6BHn0786untO0NRynb2KaC0THvJcsIeO6z365qsWPtoIEBdvQpT1rioA+fy6bbsQRTeJx08P41U7zsDjRI5mADgw2PZ4xEIUpwPPXQ8FTi5WKtZN71GJqcDmGisGf348l61CAL+JLQPeb7jkcwBbhUvCwW+BwBRt2U9i9pHTcdWZuEkOUZDtiNPyIazD7CYvvDk2SXh0eNDtwK5vXDnClNr115Oy/mmZqVcNot25jC+RsIA+TlM5pYEnzCd2TeI8ils7i/zvN53qKx2O9k2kGm/WrBJZaCC0XhsEXlAR/4oUmc/LFEydDGS9faN1mCG3z2W+6n5fN6ZhLcCpqpMmsMmXaZIgVYYp0F/9pGm5eiZ7XM9eJo0GD4PEj+bbwnCo78Z0Tvb2fOOn2WNDt5ismASznJtIlZJxKk9H9skFxFHoLFXaLDS3HJK7bx+Ag6UPHqip7/eg193HC2RVTB28ZPRRJpqjpNqSz0nacVZpnlsNenorJDLfsxhxJP85cyfiQAAT9idYrVaRQleh2Jc3Me8BHwuc7NWJ9z8EYXJSYEJRI3Hdm11yvPPjijphSJv8OesP+J15wUMLuyB0c6OkQGY18mKnQz8yFs8ElmHC+g6kBeF43aKfUXafwtSXp/xJICIgM3eeqM2cAxeuc40SsMK2HMV9GDqshu3U2OLFcAmRnZ4YXBAmcvr5+ye/dnCz+udz/6Y9Y092W09+WrDdnjs27Ce67xLX5F3dFqj2ekJRopcdidL1DrocwvfRA/r460IARD5IHfeEubD6FMYygEqxdWqZFsrutzuy5mOCY5NU9FGy5ejLmJheFY/WP/5/inPBS7Wp7ndSaMXPkyrHPMOrohLFJck1kIn4/toNZoNKngk0e71qqad0m7oG0TpxRS9w5JgeicRzIIKvc5SyWuRotDK92Wpq9R+UlkjJelaDir9VsQ04nUQKX3zPH1M9YOCw+0x0FuhjbbyicWKG/CGePLaNHYzqPN1pbJeozPLtvLDH7MfeSLT+FM1+2KfRPAbDDi5E/gEZuLnQ6znbEJlc1yAW3gZVn0yrpUb6rWZcxkzcMJ5WtQ8f6o36L8LWm9ktq+r2kY2wpg4+1vSgFDrhAOrBfWAyXgYLqY1AK/dNcHrpMm3rQd/irvo3YUaJpYkPNsdOCs3Dk02IrvZ0tbDrBE5G6+CRlk0eP/+QJql33oUintum/Wn/e70peo+W96k4MTkhWxNuagPCy5R++phX97QaerzW2majGVJY/QNoQBt7lLH3vdiNcrbq/K0Mb32YRNmOLBE2wX88sRXO9aYjm1zdj4tXsO1M/uB+70c5dlf9aMIY5CGO3lMyUg8sfUUTKtwE19C0UVHnjldKCOKyzIRklSsAChBw1ZdvjGUT1s54g9Y60nvFLoXLfbF1HFCgzrpOutznBd/UJvpDlYbAbWlm3bBtanUdCK/fOnfp8+xRwI+9VA3JDzKoKM1eh2zS9ea1EBo6a8L4OiWqS6zA2/PyZbO1aiLhr39oBT07t6ij1hhtwol8ywsLnshWs5kW87t4AdjC4g62mdaznncTzk4xuumrt6sUocfe/f/oe5PlCTHkW0B7F/0AdcqsWZ+DkiCBLGR2Al8vZwRFdGSnpkUWU/Lk81M93R1d7JIONzP8eU4oTdMufNCd7Hnk/4D0i+ICPO0xVFlOnrI2UujiSpTCCmo4WPxEQJ83BK6Rmn5bwTkdy7g6w9njP35xD0seMLnOcga1AZhYZ+M2fDMvI0z3NodzStZAQaxLUKk8nY/xavU831vbntuBvvgkKakRM05KHIdV0jM1DjnQ61TBnTe8lVxM/u+Q0iwM/x2IGg9syi3dPNDi+TnLip9ckrzFBPfL+8D28rQdqozh5+okrCWLVOd3IocgDC/xoPkrlkuf/tR2I2HwB5+GPpo18WEuyqx7FTWe+mD2gsVqyMX1/POIT6dFO+zY9l7HtwIx7Tav8Wru2noz9edJ/xo4sYWuEMKzjTK4a8Z3g9t7tibYHgRZkas4rklDwxb1w6eSv7Fkt8Psc+vrxs9oE/Cn6vlCiTtQ5mlXUqki9m20mgAOVwY3PexLzhv++hUz3KB+/W3G+Upakvu0/oEd0WMeMTOi04LcH62e3ZXlauJJ2BIFaMbLaUj1LU5ngKexLOdAojzz52yuRuu6Cf9d1u5ONrvLTclCVRO5POkO1nILSmLINTTPG1kN0u/a8JJLH9H5BB+aH3iez8D+2QZSQ8RdWHDzHgXOdW+qNktp+9D1K6cQmGdahrzjoQdcuzbX4SCv26lBMAOX18ftflxthRi5qRdNt2WMHC4nC+jzWtAZBGU22o96m7Plzh35uLzy/E/DEjfLYHz6Kj/+l8e9L8/1f1c9f3/4cXi73/6/6TN4j/Ppbd32g3Brf6E4hyAS8a++11lPSg2qXAr7bEso502rIh7qiGkH+2YhSNK/W1Qv+Xv2Pefb4j5fz5RAUhbviIfqcAd3jugJjL8xgfmkd7yFmlnFe0Kwn09pLD42o+nXtzP93NBGMf3wu9PyOEoFYgnDiZlPpm97keLZGLqPEi/xxO8uugybYA9p5ksaKeP7bpf/4Oe0jiM3z33n/TfACGkeairmGVbaQr80KLb0IWQsyhH2Ayxt8wU37It0U8i48eDvr4RhzDCHhnS70+SVKV0PF+GrSiEOlm1Lgcxu7syoJfiq10FdvemZzrJeu4UCOpTg+eZsrx3obBb7OwTOWwn/eWzS2TFO16Bho5SjN/3bZt5lmxZZGb63kW2QhwWWaqnqOQPegwnf3HymHP8xCCAMzEDPwfLvticrtIn6bpZ6UkXuXFzXAtpQIAxSSyd5SpvXaFbVuMuZ+B7EvGTpI7h7nJwOgSFCg6rSYosn8I5IdS7L9dyJdzuNGbD8ExEwl+pKf7YefYHPefOPnhSsYS6Gvw5bYaaaZnQto3UdL6HZ9zi1HTXpCM+cXM+jYXNT/1A+vXzULLHt6enn/Q+x+byafSRw2qv4NTmSoyYhr5yYAtuzHrEfSLowEXklrA+nzu7yJ8HXPqDAAWC7X1SVk3cdnuLsYo66zOhE9V5SfpAS8wN27o3LLe5xKH3zVybkK/dsA/AdKssA/f4JHNpUpM7VZXQS5Gg6VHAwkw6PTljX+28XWfQ6+ZZ3O/VyCORpybJ79eQuVKB2NILAxTsg+U5LwcdQDeA4J6Ldcn6DTBaW6TaNuCitT01Xe7o+P1Y2cC+4aQ+KENWes38ymecu97Zqe128HPlx7FaG9xxztc5nJ3HKR1Q/GHz8df2vvBjeup2Sh/1xkxFENNZvaYreoYKj1PNmB5KETbtLadWAonhuoxHKE+219cx3dtj/nzhL8LhQn3wSkPnNCnvEZACXLe+z7LWfQUPfVkUr5Tg2iLT5dwlW6dY12n8NT382KEKnBfo4ifbbtOynXFH3q91UwipLbmAwNK2oVbTBjomvteU2na5kCI6/fxXDfGH08eTvr8Y/kji8TpEWy+hDiuclHxzZm64tXzmHgC6G9nKaivOBJ9KtkPb9lc6iz13Bd8ao4ChP3kUMufosp173VILJz9bcBcwtI5HuoCbSkDVMuGwWAWfmp47/yuddXcO3JrH5JYK/mi4xOWBRuqTPa5ufD8pPGCxx4BAPyq38wosSzEdxTT6WJZt/ysSd7dLfT8m/h/bHj/A670WSus5i9y90OdZXE1WAPloR/O6GzZNEaiHzbGb3oMR/a9m/t+d7PdAxq0ejf4/AAd/L/LzT3jw/0Cdn7tc8P1Y236LKdGP1MKksUZ5o90WTZ/6gRPhy1rjygotqA91cLSyMZcV48kVJh6bm75+/oc/xb/xQ776EwUCHohHQWsIlsd5qe4ZvCxVeDqWdA7j5C75lY5LFbWTmAs3jxTnF7isr7s3g/9gQj+ajVx3UXa9irRIYPerjcbuh9hDMCvTyG8pIwU3XmPWOFyCa+737f7C9/IIcCB31eBuBPjAYyHwGauejgkwYV9msvFNm536owmZRJoO26gcYm/jkpfctX9IZd9P4jccvB0k+kxT6B6VZ8X7Q58z6jGUitcjAH5b+cQvoqZe/dJwJ2kGX+3mKNWzugwWTgn+JuwL//lokDCYOrsdnMZIHIOjpSvLk6Ir6nIla5puDZHVoQnZkg/KlX6IJfL/+fm6E8PPwvz3zwcPol2W4OZta/6qTZxyPlIRdptupRU/szWHaT1aYXE+7lb0mOojQ0wf0R+8758/95KKT6ZqDsGXy2R0AYQRp8IAAKZg0wDq0HO2adczbpuZkdbOH+uUHw+Cn373mT9lJj+B092v/tamM6VZb3Cmq+FcinaecrMZARTdLAAEu+7LhtQK9PzZ+wb44hYuAlQIYPCT/kRZmI2HhPgRE7hgtcwuOu4PLKc9bKweE8lA152c0ELpGnl8qh0AQXhI7/x8//lMBowufKy64FCl31NdnGT+lBSoIiqB9iLWCQkS1oopNcEwY8jjQd/sllW4h6Yp+kj6giMs5X5Lfm9k9kzMfkONhiWosBd3F0+nhfnR1TErvDBgDc/JSIJv0cJvcHofjq9O91pi6h0cDpwEA8w+wsoBcmA7DX9rMduF00pxX8lQu1rtU8rqG98LEp8DBx/5hotWRg9EDiAf3kxjCLTVrBbcRT/31RMp4bRKAspQqN/zWp7JdfhqP3/wvZKb//lszel6Zn5L88ta2laXcz3rEurCp2tXcAwHWIAgxWNZnJ7m7fRPY+CPrd/3pAsc0wdGN/aOMfxwv4y6ynkuhtE9T+yIYR8uzVKgmbI58RUDXG/ueChIU7Dux96zu2j52TU6t2OtDW4lZ6uiaJzLSVYpVdCbxzkbel66xky5q1NapaopPHNa7FEd5eTuNfhE+GKb14MH+JlbrWwX3OYrmTL0QWs62QTYydJk5yLvIZ/IbUpPUZw/9xTAN0DAPw992E+q8m0i13nQfV7xUdBFhwqKCbfwcyt7zhgo6dqWpRx6nlwamrTHk+g9PQ/4j6OfP38+6cbuI8+LXUNyGjyOikkZ+NnO1Hyy2T76VymXc6haEU13bXf1dEGPnQDwVhAjPspwZnWR7n0FluMqaddGzTqxrfCJTZsWgS3LGIX3awph0iffxXMq5Jb4gTcC9AdEhP8fkQ78X6Hc/3MA+Pef/39Ejf8H4D+4ZI+aJga3eC8W+SCrhVcS97MSb9LK6HqkIPzccc/NbEtGstLDbmNJWZLOe18fzc2A//6we/MzA8715zMVJeHPao8oNz3vtVxY7rtxsWkppMGTPHfNyrVt6HB70EF2XfwT//3cfSkQhX/Qg6J84OJJBX6s0KJ0CXqq4OhRsVMfp26+QnhJYt5udXi4IrZpuJYPpHkXzG7NOAKhEX99hCwSVkZ1GfhCETjZNQy8juui/lynI7DdmL7N2+H9Ni88xk1j8nwSRuiLQMz8sAIIHnHoNQGBa6lfOVGtV8ngRbm80gbX/fQSiPe+h2O/9MZXxB5F+9tF3fJ0jEAc+ARXkC32rrZbOWQFtl8b3vaxhvX2w3ZyZr8SKpnS2fhh1UL7sw8P31vxEGDmP3e/0idLrCXX9fT3hiPAlXXq29IQWMGmJHiMvHQA6DubmYNwb+NczXY9uwPugEXvVps/98bOD+x7niu+si3wJoT2HT3WtRZ0qo1dayqqR1fmeKKr8TZiulD72yuJbyiL7oT3n69PXHxF7oi85WjnWSUwZ34xe2Q3TVyLkYgeF/F5YyfhY+x3ykE+PC9Ct31/f7OH4tUnw4ypojHlcyZq9RcY+1jrem5uuXeh6XuFGNFo2Q/w/3Exdr7kEyrROxN97wO9dYO/P+l1rxNG4N+HaxbiHz4i83eziMv55JXIU8AZnpv1K7anBni4J/OEMD8QR9DXK8X5//pBukqpC1xEXcnW4dtEgRywGrC/OeyhrAA+r7rndO1x74Da9ycoo7+d5ZjidhItTgdQf6IzHAvVcPA89JMtRiwJ27mNE6ho7UfCx6SeKin4GwIxAqdwd25/UqPFkSNLzqGZaHy3WwawMe/e2ciOAHAgJwPntYRFk8vYfpz79HwjYIM3LANPBN71k8qcRDmvrgck0zZpj+sC0JMvYGgjiMXhxYl70Gxd2sKRGnN9LKYAQHub9Re81z3n9cn2rrRehgCAqH4ArE15X3RtcJPBBMsOmGI62AncmYwUkNHAQB5qnLfdPeqM3w8RvI8yjjM6w3laiiHoLsPdIouzAOjkxDUvdF4A4ZhjsZ6dUlaIleI9BgMQ/edeSoHRJxnoYOUi5bAmqLvTXZtwkLiEct07RdaVmwgfVKT7UbnGA/zH9Zrs4Y/VcZzcSPMD+HcF3a+REVzYnKTFkU6sCrxjm+/0X7UuSBfooG1bdvjH92cHB/9+SNkQeNLXZ73hO0G8n7SHWfp7jqOznXa1zypqSsxBGj+wQUtu3RatJ1ce/X43Bf1zb2ME/vn1xT5Z0xRHFIrcerzogGOYl+2Y97ln5/I1AYkjZTZ6Q65Nu13P4zyXv62z7IFogVP/PNrd/9+PAMEn/Pn/QkX472P+TyoJ/4BDfORGgGvRH/wJsgBPqxo7tuSlI/cu7LUcOFzwt6OlmuhMOOVjtfPSxHoMfqS7qe2H/Q+72+ER/X7o335gL/vSpzR6zQWiIu9tmkTtIVlzloiHTS2luOv5uMxyxS0i2h6xhP4P+0M4kHz0Wfsz8bR7u9k+X7YJkQDIzvzkbT+Zb0lvTIOzcmnrZj7bvkiaHlqd3/+D75mI759b756jT3LgAIjWgdV1r4Y3Zi24nXzB4HXJAXxuPkRJXPEDAQ3P8609oR9ZJX7T1Lu6jRn6bMnWrDumpfTd8QjeV5QSCvV1YwnjkAlCZl1yXw4ejyPlYPr88Lt31wq+RbceiZGPXqmZJGckzmxXBraFzginoaddSWsNcABgsKRewByNX/uG03PNDGF3HP7+ovc+YU4/Yamn03vNd8ZKa3b52fJS0g4BqlJ6r4Y3MSxHdLxslLEtDNIe8lT0f/7cTQF3HL5D5CcND/aqjXMhAKrsMhWK22x2vw2SuiDHHPuxHe3ig/StFXjr8JDfRhC17lkmwEv4zxdiH+G/QFpqlwdAOWG7FMNz39shLsNM4zEbAOUXwkqTySCa1no8NCbY/3x/ff8Q8nN7+j/ok0GMa3bI6kLS0NpGEmMPoWzpHMz0a1fzUQ8EFsdPH/ZbBcdx9ORs33cP0xf/A0QXs09G/WW2JCR57Kgvy6wLCwElhS67OHTAuflpgGUVaZepznbTCD3aRb7+h/N72+mNN8k9b/SBHzok70KfpTeeG4TICO+YZnrMWzEhU5Y2g3WdaoK3ORcsjscUOf8fih6aOoCev8knPa/bgqYxEZx9YMfBR8FUJ6zledJj942QOWVTaDxO4gHU8P20z4+Hvu+UxffPvfzlkzx6UdxM0WbnbSh7c1zhfT7h4gB2nry4ZDsUBwZ664jBJz138bDxP8ANfzh8OI4Acn7WpV7hJkXcCgPiORywuBzZfk4b/GlSaNOur2Y5pgtN6+k3y1F9Punu0ruT9vhW9f1oD8DcFY/uXFe0i2mlimdxgZklkQfLcUmuSiA/qeuqlkl2AKH3k9D/3PqWtxDNvfLl+xN9qnUdbW9Mj9VvSajKNpeSbsYcW6NJcdTIRpqPwfUuOLbgTu5joreQCuV3Y8CHaQl5HTZqBQgaL4LJ45yAywJb45cXlphpcQvx9by6HGOWgxoyPUs4cJfAIm656s8YQRIeQNeZ4yooP3PoY8N0R3gWkbiS4HVF7M3ftwrDK5XqH1WpmxKwWwnrnvO/xxY+sby12bDfbrXhkdxZ1+QGG2s+r6mNnsxwWIeuAwZWuu8+i7+e6Faz//5DbiXNj9Sc4MvtfS7nGXZKk0nIhITUohXugNUDMHvfV3TceuquLBMLS/1b0wNCgDhcWgZv9/P/zq7A/zso9y8tfv97/87/zzHgH4iRf55byMnduoz5JwUlM/zMc6hiPTMgv4JXo4/iObUVsTWr6nVXpNNA7Uy0vqJ4FvTvdPu9iPK+dRTY0CdJ90rXJc1F6BtOhsOsPK35koPjsZzy3vXA5L6IADGlwOWYzr+Puu/b3Yxz8+N7YPaTAYfGRvHlDPiQJZMoVnqBHfZu2XYNEswZ+F77BhQ89pMcclV/n/XQdbm7fe+5/U9ajG4WzFv04YKXMcc0l4EWr5d9aMCI2Gzt1A1ecd7buZGBTH496bGG/OdW57ohzSeDB6o00SY5dqymqQAamzdE7lzNyc5ArinIZSO1RcCCE4DcNc+vL/hoBvvzTR9LZj7pDxB1pVZey4nWuE1LnAEiWt3F1uRI61B20oe0Im60x4O3JaJnn9FdIrl7csDtsxvefMKSL6unSZd7YXK8bX0hWQll8nLOVAJRPkPfqVfX1NeZrOReyvL3vZ5dOT/owcn5J3lvm0TM6mrTpUKP87FPgal5YQRdPNXEptipoBvSdklCGC4n/vdy3VzksaH+MZn5CbYpW7P1qgKQrJuCy82d+BBw547Gd0mOa4klUElJGCvjpAY2Xs+6lzz8PFpiOf/+wDRI1ATt3uK8HlIylw7uZm346oRarrpJw8uaIkXONw9xtWX791GPaeCfny/gWuTro6HtUAgeQNlmdexC+AEHt9PBLjMRuHiyF+D/YsU9wjPvhezkbwvan1ui657LvCfk7lXrn7SGnfAVAd5UfPTVKviBhDaxOR1nMSwY6TnOJoFRbntwWjb+yEQ+PiG+/dO9bA7fdvLJWm1wP4c36HRIF2E1k6NViGo0CmyBiU0eeZdW3AYwYmCBur++4R/2ELG5J/G+MP0EYIdb83fd0ryqCwwBAQeZWGap9HOMOoQ4aVgsLY2d02Vyxellht9fj/ei7Fai/iRPmMxSpuOUzbOx2KwnPy3IgcGADSTmVMda8W1r3FZmEVmGJa/j4vda6B+GHxoFn7QNeFkxH9WjcJy07laB15sztnXjYb43RfM8J2bnkhDPVwZ8s/+9yc8lcHfLGwPM+MEX3E+xIuSvHN08auu11c7N0NOmi14vFNRgxQLOWviWjon17a+L/3ooSfzc1OtOV39ykfUsBPHj7k6tHIltWLvjMs0x91Nil5OhdoED3AE36k7kCOGfP+HV/dxaqamje+HWaS8yrxTRfZMcg6eirls7pjp4CHBUWdq/n/AL/dwLw38ezYMQ/j8RWpvhe+1infYLfjYNcFdPCS+Is0u+09wnvKgFuMWxzc7JuNu/Fg/m/vAaBEAABLKPhnfFrX+v7iJGauZcT7hbtWnPL1Z8jlbsy8Xytm/wXJsx22V+eah7BOfuJ0W3uvI3/X8jaHyu7vsV/vtvM+Cv1gO+fvrjr/4PgYvsAavg0tHbHX9whq04ztayex2OguIcpkPw+Zom15Amqc/zdHTRt1nutZVcp/FyJd8Ppgn/+/6hH3U6eS6uiq7WU+ZqA5Z31ng6N1ml7XExLZBYxHXvo3Pd31MlEb+c8d1af88J/nkoCX9wu/fc7EznYAEF7DStYZuB0dp6dJ3UKfMWpjOlKWm2D7+oGf3n9x8Ldb9uGS7+CW8qehIAL/YQMXA1E3maFTJE4FNHtwvww63eRT6qw9pl6Xpz70fd6p1/8E0K777IDxDcfK+Daevq5lKmYjfWBuqz12PbfOCJ0XbA8QWxzGfS3R3s/Vq3BNe9zx5oxDf6REfRmD2RknsMKtwrdKktysaK7WLttU0hbMkEeKmGguh4m875r4NED/Hvu+x1t2DiT1iuYa2PiV8ykJksx7GupxORTuCfE0kjd0OskXKWUwEMW/q8vxwkfUp+MX4j7j+fOGOOlzVhXeaw5paWtau2NZIxDYZeZpnGdiessvBOzoeIbdv+fkNA9fek9GNVMLk1Vz/IKxcLv9dwwWHUTh1e2hh0djsnm+Y3KNX8PDORYNNWFx6XvyMEdx7+EdC+71zircr1wbP0vC2R7AfNI0yjTUyucU+BnOD/rcP4aAj39VTbNWlTet3SK8h8oadtcHAe/BO4uGF0BjFNTcEzjNMUJwjcezer2I0VwWQIm+VA/Kg5CQM38QV1/pAH4n6Ux+lHqwJq9Mu9v8gmS3rVUs3jgKtUQuykpj37Mc15KpHe+uAerPGkr/Nif10hvason+y/c5IEbQFfxJDtvUm3Ei/mmS3FHVauE13WOHnlOl8wmZFB5fj7LKBhD7dxGwn5+fogUO9Gq7A2ZBnYBzuauq44xqophZip0nKYzcxmwywdcqKCNfby8V8/D2/IvtjP95+PxqjSSTe/LY2LdWnxKNt5YULOmPBoguRlQmgBnmYyPvJdM0ApvD3vzfz+oHt0H3+0NCAI8N7zfp1qcfCFRp5tOa5NI9+1AeNkk3R3y+Ee5+wYN/V6BxT6nIH8AwDkM5Hh08+sRBlC9te0bJEpoxbBibbTtKkNoBBgf0FzKecy70T4623zj9mFG8XdvvcTv4HLzvRR6EwsEBfBE1Eon2fZgZnXdR9HwCfQl+glSuigYd/VP1OJUo1osVRVxsHxRVmq6wY//5bt85cdnJcJnVWjuo58XQdr+Z/PCwmuTF3IUe+6dglujaQ2WZ2k1M7gmj2QpdmQ4uftWJHZ1St+EfwAjADlboD6iQgZ7+TS4pSMLrzugtClCgcwdSyujanD+axaXvAbucBT7XNDC3pRv4fr/YPorRxPP+nZ3ayWuQ45gENsgk0K80KdU66gpNa8mEFyPrpCu6UAqbxH+mWHT4CPIXgBb/mEZtJbb9zPJ99dtOdyZjqqElvUo9F0qUVuZqXw1iXf8oIX66+U2z9ggFDYfkwzGZRfHPWyHOWc99FI2Ce79s3mYdY4k6iG79coNby+4R/+GID7ugu98Hqf7BbEOdRrjJC2rqn2QQmu6+HzjtuhrNrGTl3i2rl+XHDzlX896+uhiP9zL1m6//dJj7XbB56CR3gTc6JZ5HsYU4Yy2U48dfTuK6/nspvpXMeI1/G+X0/6DCeFv/58klkZynTGIeqaIui5+8JsF/Su9GkKXD1i43d+2aDndoy2nUWNF7R5Zla+gZf9IPRRh9fRcNjkPtW1+CVHOvtrRmCcTGl/pilfhGyoT35jdcKkQWR+QZu7H/nGUeiuJX4ierWnZRM6zt0DL+PLksV5V0uNXFc7RSsTM54KNzA4/gBAKov8CpWP7X8/Pwg+4Ueqs21UUaZ6xMKJo/Jw2QQM/zdTblkpLNm4YivE2EKz1Op5TW9kc5eq/twtw/eO7A9ey21wIkvvmtgTbV0OVcexN4mOCBiRsMHBHlIEOCoMXZ13x8tDoWfml5LHsz7xvGxx6l56EOZpJ2q38J1qjOHaiS/zpIidSRYMTR3bllYXx6M782GFN6Z5Qjb+8wlHUQQfc9trZCme+72yZ78r89ILpYI+6JX27SBjVlYfVRsIlPV1Wt/0CQC+HlqJH1wun2aEw4Ulz004fexkIQQtLiu1nQvneaKxXwtVV4v7oHF6Xa5/ADazSIFFZYQ5+GV0qDs51T4JNOOL7AxIRKeAFRFhTgSy1vBQGnkcF3443nsd4N399YHPwNjtp6ttKXVS4JGMb9xtyJkwhOWshT58HUgnzCpbAaSqf8ahqu3S3BBdsRW8qgsTcXgO6UJTAoAGcSTPJjOg7Uod2zQv453ee/p4jr8ZuiXzP8homwO+2cqWFAAPamrvxem037u/O9tST+sxyKHbbEIRfLq297N+Hyena3hgXUIzsqmr3sIRxt0imqjpde+ulgH/LKCQc1HnJemiXunYr0fn3A+lHH8x/Mk0X9xSaCvWcWhwihdGsRZcql635smutCBXmYkCsxx0LEGul/tnXAPRabqKmLE91r0sEijRXJnYBu2HxggMr+Isc6dJ9HNDGljEC9fQZ9INICK4gk+mnfOE86XgwG6Xscz08BiJxfik7Z76hlW8AuCbeAo3zY1qMJ/XeT0edTc94K9bifKDgOLEErehN2R1LBbumLe5omjxZVo1VM0QIonb8iq0mldRzn+3Q2nnHs6zg7/QuR16HWzsS06Ti7EtZzz7GeEvtV/jhmTgrNb3eT30pAFx3COlnzRz2E1wQLpTni5wHKvA13Euug8nw3oh1gv86k7aCTx9zIlJU1/ndQuFPhwvAetnn0wlOa+Bk1+mrLrETZyrsz4F5TydF1KovqdN8xUvyamlgWqExz/jtZOF1U+G5m0HyngcmxBR5ytFD1d4mORVI1VtnlR5rhS3xb5Lv89U3r3Y7At9pL1kAslY76TYk8mIgBWXI1yKoqjTtKCBdox2+BtZrchjo9cXb0AQKh/nRdDduv5J5ZLkZNxUJ3JQhhhAQb2yuSLD+iCxJX6WSUSzTruCMKaGW+0LX7OH8jx8QwBRn5xWqvEqJwWGwoH+5KJdCerU0itPRgHEMy+UNX6w2R2VceaqfwXK51sxfNdlP9Iy8/rA1gjtWtmlKte6Sa0XBt9vXUa71U5sWGbH0Izmfixebq9sw/djtOWu7UF4/vlkDzBPWdTL2a3bDbDnkjn8neM6TaQREUE7kEqTpp2nA5gXwCtMX4Hyz2Nim911lY/02rld1x4U6X3FwE3GvIVtWDLSYVHzkoOfMp7YNIi9epVL168E259HfIQ/cHYXPj4wDG2uy6xj0itPGpmeU0mrODawl0TkcqByOWCYPhM6nTqbvr8TbPRRS0T3hf7inxTC3FqxpKMvSJyJxHPObQfyb2JUUc5XDhdd8gGk77KubHZzU38966kGAscGuOYjjUC37UM1H+w6gmS2or3ijulm8QKk1tI0NedKZPGcAGdwnMLLafw+wVbKSeCUYq8TnQ42rQsFSjTLNHupdDj2dSyC23CxtG2FCWfP93k9EAC6xxkR/cQ2agsM7lPV1wIsz04IyBYw8GmDkJJIZVPEyVwtoWUIQ9LEd/QOKI9cOfkhcHKfkCEgcpk5vU7s2plbzq0vk9TOX0bg5PLkhBn9ast0iDCbedmmV77mHk97aBTcBQ70CbyWYgrzShRTVIXeLfzgJeCNQYycsbbolGkZ54w3SamZJ4TdO3Y9gTzjf+4tBZ/oo/JpW33Go6xFE7bhMy89BlcHn3SQCiHPUCoNXFVZ13kHvPDP3T0L+KS+pQsDU0xWgfOYadAAuIG6xBQ6kYFhjY0y6jwSKuE4XrAGPQwe/zBwHD8fjZBtV0QurIkGCGCGn1V6usy9h+W6LjV6riHNqxZiHfE8D7Qs78aKR+S69bvvFbQfZa+RUCdiyREmwBTH5u90w5iP4m0jelNFH/B7WUPaR1nc9fqE388GBDB3dk+OfwBCy873dM2r4fM9hKKSryshzu1Hk7oQyVDI2PnVp5rD5vlDZezfQM04IYLkMB1PGQRg4xFwIMMtNRF4GrhlHlB3B3EE+DST2zv4/zpZoz1H8wY3NvCturUIfxi/jTStk0jjvMFT8MGsgLuVRnxcjfyzFV5MFDmnw8nog1iPKQ6+mHtRo7po6idcOi5mSZqaZrwO6/37G/42WRMqyfICwuMrDZtK1B9x0whA9bwucaLnfi2Hhd+CdBbACAYg8MI0z3aRR/stQp/kk5fUAIzhsU4k+VICO3LLEqg4xLJRNwtG70Ks+ThCSQFdjJR3sub7afAULtcni0Bcyn1GBB1wd9VoppqJtpgTE6GdTWYzcsE740dYkPOui3n+Z1CjZZah20hPVU7j0pJylGK/7kw/9x54UWySnoPtsnCPsdlemQb+LDXc6zPvfvNPIjKQBsyXI09cWidYYduQzth1D4oSIHQBnRCL93Cy2S8NQqh/R8mf2+9yuGW3OMwnYxvAt9vg4ByOrs2JXKQ7p3VbS7qOOa9RzJVsl2HMl1sYGXDjG1o/8v/f6N6H9fOJaYwZIYXOtOMGtpe8SDyanBQaRdX9TIoDqDr2mPYqc2y1nfpdhnoUohClDBjKJxRPwI+UYAvDBXYuwq4zvJeNZKcCySn0dSCIjpIlia5AE+p4+edsDZfDtS3vPYh7JyNY5eYy3cED1rwlMElyhAi+SZt9i80le86v80LPSvkPQESMPtEZ2Fvc9eWrXvQpmiBLtqRuoc3HeTZ9KX7dUkH7Uc3RFD0Zpumfz2uLUVPmQu4RCSwREKuWepe3rF4U8LRRUdV7mtmKpjEY5u+A8qT/t73fTQ4f5Ax9Bg48bJqmDYx7K4fFhx0KRYhZl1YTyxetXZ88mRmw24nfqObX2RoxdqFmM0IDqsjCSAxA9Kwt76HTVHKp1sbKBOvOmG0bcfP/HFBQkWwJyHoXCHzIC9HVpBqQaaF5cY4izRTcBoHFn+yc695fibw/z9YQgh4tUp/MCOyHLP2IKqF6GaXBH0qOlknTI7pgcZY9GA0I/lIyjMOLw7y4EPkiTy70qPJ+kjSsx5G17Uwed3laNUcOn/QiQj/0GY82LQRcvKi0usuTdp5vVPP1yE8C3wUM8BE/6cvW2swHb+FcUlxT1gvY4+Wva0JN7Q5RgnEoM1gMmkODV3tZ4SPPcPc6/ty7AT/whgRceVibJtlPC49aXCKjiVKIH2pyvWlm9kuWKzoymN0b1e6f43/p1u1bW3eA0/wWJzw06a2t8gTnR/NIsrfpiEDJuMDo2nZ8vPnJb/mkShmFtBj4OaYmxVjqxN4rjDDT83npSAjccUYAArADEGp85cm/vtCzG+qhhkI+aUSZFGFZrNZdbZKVyNXx6q3HFFirx9tKb5WwbQ9mmZra/HDl3aJEHpT8XskEeOOT5DV8oEv7uSHKp3FO4IyICMXxvt9SU6vVOALUhr8XAs5TzQueXsCGPzzULdNwE6JPloHFztSaJmwYOTdUGJUTn/2VGktiHPEoEeDoJeM1Z3yrUC+vxqEnkP/DHwPFnyw+ZHwFB0HmGYI/FSGuqEd4DCuNKz14rkUqribNx8FjO8wa4ytQ8mf9/574wZ9UNVZKBlUXW1kgJ16BLl/CLU6quDFXz9jlrM718H2yRExUlf16xcknI7+lNAB3fH9wWmlsweRiz66HXhatFskcmQPzOK5FVplWgHGFpgtcitnudbavOEmfjPye1Lt3iPy/ftYxyz62u1Jje/XTzKtdWNbRTDFUoz1lF6FWzCVARFbXsY0XDP1191okZ1iDreQe+4FfPW3DiSdODkcH92GAMYY2zUfrZJvILuf2Oq1bUP+eqiDsXnr+yVzgNh3HVffr5DNHW7iOVtw5xmQc35jYF4vc7su5FnbKXS6rC6/jek6L3AJuBH8yCXa0Vjs+Lw+2oEgiesZEsceWR26yLrJp1Dd7+CZ31/1FyvU+LfK8x3cB4CMkX8fV1xjIhJZrG+3++c2vF5FpIqjSR7X13NuhgrNthwD37vv+fWMIoLHLW8kPiSQTJ25Dhr1zcLLULlhYp+Q2wz/s19rAeezoeBVrHhqdd0vorfXzyWvR1JJru3NjGEXRdSCIVGeB2IUirsyh81qSJ1sMdvLrICK+ANRjX86ttIvB4L8/yQvp1lNTgym51nNmwy80z8qqHQW9i1vuD543HRvtbp06itd4pbu+8MNn3B/wz8+fT1T2vSP7JHjypixz1rfo3aQons61lhVLtW6B8+iqQEdj7lQ2/dfH89vcv71KdwAsuB79PIxlC3eDdKS0Bm91LFTBh4sQT1YRpmHcf7Uawh+36/sb3U7jk2UpqAYmaS0XbVnxlkVeyNbp6o9rKrwci1uUiSJnJT0ddC/pfJ/Xb8cqFrmvVHudiSFwifyJ9rO3kadFyDykak1o6fjRTFjkttE0zf9qhicOjVvBQ9vm4oiWGPxIFpsWetOtonW5kMOpZtMBZUzUsHca77cFeQdUmF0r/M50NzM++tb7RkfxFR3nAA6Oa1nKRY4pytO0YeeXxf/NrWEOj/qICa2LGd0ht81spmKOGjd5ZQ/BCqcLnBVfpD6Yu9YixrWhZa7HP8N4scyd6LrvxVG6UonQJU8k9IyusW/0lsmOaQJ2bDhDZcbzf5jmt4nQujYaubEeLXJNzViEdGB0ADdKdQS/oUFMigsy4mzuAoInX5Dm62HvQJLvvvVPqkJamvnq7Zz5UbeTLJYwnjUFwOZqoHi+l8MURARRZ2wCoLx+kX/2aIWG2/zDAHt9ku0qbmWZp4YU03CZdjllulq/4G4yWfg68cmni7WeJ5qBSUb0ztU8ABRGj6GvT0aLewTQjjYsJ62PvrQNAWA7vWrp3BdOLiH1avkJfzgXe7J2pPUVJPGzexIB6gW8+0k7nsxkQwyAzSBV+KsOvnm2GO8hCp9WmOvyfctuyTfazYCJX+7p1wUoMsu1wWebgQRdPjOuEPbJrZcJ54bXgwrA+FEMN49tmbmK6HVav+8yoBAHRd80Ei0c3MATQs5dgv+N0dP57nDdJnXIBVepLs98faVPft8xvAdxjDjNdanzFvq5IjqTjucxKm0lVK/bYvcuzLZPrEWkwrtj+Ofn+V5f957vT7QBphWbMQObnAEZFuYkYG2IwMAWMEDEZuMpQyEpKzzA4pVG+V0vfBTIby5+d/9/sg4Bo1mno5qABt7wSEwVlYAwnx7dZigmnQ/n2rykg7PZiqr1+7wewR+Re4/5nw88/N3YdMADbJMzB4NU0w5fyS5CTGcg+9o5atJcetrU2LxbpumFrH/f0OBOXvBuJYM4bMPUCPi8sc8skpVy1W0VF+oIUA8YCFEkl/pq77oD1v0JAdPc+kofHNd88JVvMTl12r7KY2BCj3uDxOVT4UCL1lmjk8cZqWO+aD7UC4P++X4W47/IncX7pB1v5ud8tbEmstV6T3wjxz1DhhyDz4fdS6XBTKpTi9bAmpfynRZ6bnq4JfDvzrxPMqGr4iyM0OK0IlTIgDDc/Nwbr2KviYUCDNoTF1mybNSi+7ux5s8zSf7nzvJ+kqpBe97pynBuWS+NMrXLM6ZrSlhuRdMw+wmH2RXN3Vlzdmdp7+P67WTv0iftCz/KgR2Ohpwp1gvnc722ZjiJCaXizEA7H+dcWffH61m/7xc202YWQDbbFm5dZKByPQJYYyd4kZ0tG+8OI7tv6ewFnQfg33fi+sEY4Cbfyahv8okZJt7O60wNbzrHJo9ge7bRbtyL0u+5qFUl+Jb1WJRnm4z4bYa/TtVcZ1tnl4tcZohOm0VkBRTY51TvLa8IbnGHyBauaT1XOkHsfg8E/h5bQ/yfeFLMSF76EnqSeT+UNicu8TAjzpsF0BiNngZ3zszWvUnyb6fJloZdofdwhAB02PQ1OcEWNMR08FjNeu6bHQHARHHR5mPBWf0zrHFzFZOfeYic5quiyVuVgTnQscE1UPCfeHEAqXovgECP1Nkb1vx5ePmvW2KYf0KSGd+0bXbW4GJlFjKs90yKjOgkBwu0zGshXQldqEhVmVrru6Tx7Fr7/v4r1/1B7Dp1lIUFQGMNxYjKedlJkFuWz+VhW0BobUmYpH2z6wbh9NXD8/sSVN1D7HljV5JV8QsHWSA83strdyzUXLd6gZ3jqpZlmEUUPcIb1jzHQm4pDPbzSZfhGjSRZ9+bykjlHCOwyuMwyojVhUljsmHS7IEW5BxxwV/vIf3fO/mosKYecW5pjXwfQ17BLc5hOZIFNpEuCJIizsKmQFkAU/xvEuphGrck9Bfjn+wtXXncXJiPu+Ek5Wu9ThljCuMUGOPkpqWv4DJKkkjt2aJr6a/Gmu+HVgQQFIChwIc+OC8FHtXQNe5dB38gCTDn2v0RBeJs6pxXTXMRQeBlSNqBL6v/SlBPd0iAuf6Qj5YvHZPz0c+Xy8ocWQO/OrpuBOmacR0TxtWvijB01TVbXdf4Jl6/TpIrzlMpExBTNvNJoDNmR3ViQ2C5IwjLoQ0TStjYGs+4S/5fCerXjTUr3Jmyo1ORifvs7Rkx2raj5XirK8k2lTwVe7kxnZebXVhfzhDT5zDZD/p5uPkPgjJlHgAExpmmHP04JpwSGZn6bSynNWcYcI/9KbRf56oPvZh/xhq7N8BzdHSXtcu5pHv6atXaRX2P7pITTRGHq2CZWrRKtbC9O2voA14zsCHy85HeBl/7Jc2+L9qJWyzK6JNJZsbill1YPWQfBnDuDqCX8yDsWV8AgDyrk+DkwQw/6rliySjeVSldlmtdw7ZzZCY3hd1cLvqpYTSVneZUPMvBVebIP59X0CiEvq8E66sgdqaLr/BW5wx2UpaGrrgk7QxwJb/13JCf/x3YLFsRTUgfsgnums9JX55kYwDXoBzSMRuI+/g8IvGzXb1YdPlnANBHmqwOJBbZo+osrer+c7a5HISXSLAo1YaeZU1XTJ6KF0X5fQ6F9UV3jNcud9WWNs9NKdzLcFulhy42bbcolr13pafpSPGYl39387ZfPEJIjrVvC/Z66ofcp2F3qbGP+jgkHBZqpTO5X0QsIv8rsDkOT5aehT/5Nc28JGVOZuDKpSqXaQZifMI9T7yohus6s2CvF7B54uvvW9H2o0popVeZeh5hHUCIAOFk8OZ4ric9TAlrlFKLtdgyCdu0qSi/2/HZs88A3oghgj/J1xxmuZMMs02TmA+80yVQkzCAxDgAYC2VLOewJ1vSPE8XtVy+e2u+H4k8BHCD3/qAH1i8q4l7fxwHXo9FwyU7Q951YKtXZZ4AWO0dzZs43embdH46XiDq+4nX4Cbfmn0f9f6ZIqprAxzNzHeD/DXZjVaJ1bjahi3NHL7wct3yPCQJNr8roYjxp2bJXe9Cn3jemDRAM4cKrSv4+aXQVRt1TMDvYjMNR/CNFC8VjTkoapre3573t1nDrBnCtKpZCrx6DRD3HKTswM6BW2aVBmJjqFjiRs0R4FLH98zVk1Dib3oPDH0kEx1l7zgbf9Stb2I/d6265G6dW5MAUqlKp1nyzvg9rAnA43oPQj1j1w84+a9boPKDxOs1nRBzwRsGUwiWAMjWSrSBUAnYep72nM5lThOe/JqVjRK9mv8eezL//E2zfX8ygTLcEqM6z5Tptaed59Vd9ax4XcklNQfCdftFABq2QSC7TrW+cc1vS4ZkGeLMnrsk3S5GUJgeiUDk1HInHkxUK9RMXIFZlKEFWadXGurXyf+RVonEklPFnPuLhZqNNj05A5HTAHgCE0l4gGNe+dJLhk/8rml8PWdCbv769UkaapqOswShMKPZLmKPwLqaim2yjckcIbgomV3HXKMlrgIx9QrJv58/IQcW5KAn7le0xz3VPc1y61bFo7O8RTPN1fKysDP2Mx8G6//aDH7bCHW6zCamShh1inSec1a5FVlZWggwol02uclrQRtihzx1PtRb2os9xgyBweI/9Jt/8F61nBpNeNXNZ6V8dJ3bS7eiPV+j79R0PhfwloiQvHa8HcfLyWP0SMrfc//8Dpr/y6P+/0cQ6P8sAcl/aHWokzZmOju/GN744c5w0BmQ/t1gOZiYfOKWw5UDM743oAqO/oKde/vAQ8iMM/ZFP9pSAg4+2PN03Rtk6NLVQZ2c+ln3Xi4JPHcaPCVp6lLqFfvW/wOMvwb4fgaudcUwAtw6NV2c5EDrKNqmu5V+agqxcAa51Vw8bz2d8f/yr9wvGDgs3+UF/mQmIYkFbxdQsNG3TVK+3btFaF7JVuiVzVbt9c66/Xoy1eALYv7sQ9+odwZ4nlmwAfrip4nxHUBcifXU2ySxiEtZHXkD4Yfr/3PPfN+tox/wsbvGdtwNSRolOcfN6BgmrkIUI0Zdy0KPedA12dzNhM7dvkSByBPFIYif3x9tjgBfaz1wE4AeGvySBvLKqySrCzPBeYjp9JHPbgxizEaPMKkXAKE/DytEHN0bID8Bp/YAhseCgJ90iVnP9tb2BC5Wu08JeNpm+QHHkgyABrw1M8vzBRhfnxDA4tdH6tg9k7WJDs6esYrWe2NFB/wmIk0xYOdo3pe0V8Ivj9ws9qZf/VHf6AlO0b3z7+eTjTnTrWVaJiA/E/ImzJX7iU/1DJWwDVx/jym0qqfDaXiQHF6/Z3t/3VeRjJj2w8tlDLiscTV+niPWki0z3Wa+7AQew+4F7mwAnfDAM98o7rfaVOtJldf7vCcEHOVaYyVAyEyZgTktY4vAz1Ugovm1nCgfx/5S4fyHzCUZ2EDI3Ly2fCq5rZ53+GgosX6Nts5ALXdPrPC7lAAUgvXsX7uWap8l7kZOeef0XNDIgRvV4gTX6xCGdNuPQvwpib/3ckzLuzP1iz2EDn44eSwZ+SRUX6JN3jU8LWu+MDg9JYRHlq1NXfrQ90IglEYLbgQ8pF42/L/hoDQg0wFMtRzCTRSORUSym9Pckh8AcAJBfQ67HPyikdBNv3gLf459MXav7f4EgVxy2Mugxs4OxLI6vIUqFjqX7HA/SCdDWmJYupxsWK2jrMs/U6QFT6G1aC5Jwr0iCFD7IeQMIepg6bhIROMklFxsW+NOPVHvDgSgKg/iwsE93Z0+HzxrDhOT9/LE02hCfZr1ovKCDJ/g5t4deouW5QI7RGOtvfXxTgr8eoqYGraaNIVB9RWsQ74vxx5191delnaKe/XqbAu6mhV9FRv2b4HWn2fHzS2NQj4Snl3cAozPcEEaGwcqx1XDPeEb3XUCPD1cKMfa4ZsGN5uFmT79O8IfKU59RClGa1yeW778uspuyWz5vVQdF6E6fNpLorg5qcT+xjVP8nf7QiCan5ghEf1YcNTbseOH0sUqjDppaVuQ69HYERJwwTZndJ3BnWJV/2waqy9xh8B0yF2NKtqY+Z0Xq3m4ULumZOIFA0fzSTC/7v0/sYgXf77dPLzbJ/2Hbffdj3qWVfvddZUdg4j42PiVNd+zPLvD8kD20GyfbvT4z+8FzxE4KawDyTN4Rbwu9eiHGAdxRcijjyk4l+msTzasK6m9xw9+3Vc5UPI0zABvFYBpSWKZNpEacKYdbrONXIxph3tlyr2Gkx6RsBeueXb3YggowJc+CV56LBGYeVLTsOlgt6gdAgCjNxcPN3Pd9UkbGQ5M/+qA17J/eV72tEN0Q17855M88y3DPdA1H6YRf+x2unau8YQ2+Gg7AigyN+t3weW2zg5Mk483sHncrnuJ1M8tufHB9UJE5q3VY+qUcyTd1qdSFa7qsAcmm2V4dV2uy4bQCKad5/ouGeGHGixw5/u8PhG0s5LotbamBonrttmJLcPueQ9LW6+GzwUch9gQbW4SB63NM/wGNs/eeXglAGyfYF7KMd1DuODPYZ1k4GTVEi8A5sV5RYVR84vDB+o0yW0R6eDmn21+bMbO496UxhU2bfEAYRC8XhTG7YjPZtLMox7PtvbLR6LJ+7yePbdf7PuH/3y0mjcOMIkhCsAOL+M1sDIQYHZdw0W2WWavdIx0XdZeI3cBIOLyz6B38+exBmMvvieyLzqufaz7pfPMsE0z0VQKhXZGbTlcb3QRr/6UeynbfV7f/J7T/4RSGqZNHuvl8dTgYx1YAg1h9/4cFAC+7QKdA3ApROP91Irwddv/+bw2tVD43ZaKB9vcgbOdzmMntPgg58Uge6tg0H5Nxxz91ahdX3Ow/DkVyDC9ndUnAHtPdOJCgMF3f+98a8BQ4bG4GvBeFazklDoLRZeW/VzTPN7iOb8XO/TKxIZOmuq5VCeuc9BlrsH5CA5/M1jiooifA6qdr4AO638CKb+egznvDa8OR2u5lys79qtfgKJkougW1VnA+Gi4EPwKqQ1e+JT/LiZ64eMKfbmVsRGu9Yini9Sya1ESHXewLknGMrSkAQOuU2h9xRTy57lE4u6uRB8KRt2aqzZWvzUPztBRfUeqDJahFucX1cwKx3at/WT3ZifP3s1Lv27IziQA159Xx4wF677EntIKp33kEXIVWvetEUBSOfm4HHFr7g1tyCN5SQj5AQ7xUVM7DqqX3dsDGX9Oe1QWm42XNVTccE5nJ/u537nnJqnpUot3R/av67+n195ZoEJwIhZdus8nHjWhBjAHfjlOW6lyosYMO21ZsSL6GwP8Mq1NRb66B5bQI8p1iMNzA25QnEldyAZ0qWqm2Gd89a3u2M8tvmHULzseMw7eXg3C8FpPtV6ys37yjObmd2sXrzDfrm2JG04dLFCHsP7z7RoLFqkazCUrGzaV6LPPuRs4MkKQuz8ubqfyTqUO/H2d6Eu+nz69PP/5vpWVP+knmssq2wIE2TEOESWeOEYzA65apBtwhiTadacANlyTAcPlfRkGe/bdAL7B90qYT5oQyB7DpQbGbt3cdOVt91KbYs1a4EENZb3J4JfQnCUHisurCeHPz7OADhHlse/9E50eO99beSlgthOCoCHgJGR0LAcs29jnEpazY7gKGXWAWR3hdwbg2VH8dU8SfZKhjPN2JbtVIXe4TBHXWSnerKNplcuukAz31qxdR1KHITjh6623+fMwQvwwkE+i5DpiYQUQWQKq0iLnUa97ugSpaTFnZCbO5dJ0X3amxWDBqXfi9dfpmp2oSk5WF8mmwjg6N6ZK0mTW67yNVK0qxyDiUtNUCTPiEG9FoL+KwDcGpeyT5PWKNyyvpRoCVEHqM0nvXd433QPAeI5R3I8mwjwN7OicRG7bPxf4SAYPDrR0ESvnU2Vm4bs28OMzb3W6MLVxn/JaCoTNrbHi6Iu8/r7RbByhIOendMJ/F+w0TQERbihd43w6Ecp2zvG4FQqXFiQb9R0lfy2dp+zd7NhWA0R/UkJ0A2ykLtOIobS+arYwDzE5t7vVw1/wgV8Vvu/nzA3BGLAG+2QGgY42ld0Fti112Ve/EXMvvtPySnu1ju/9OHaTDrCVJO828/9mEJ7DvQABfvjXn0/2iwg+2yaAz7lCLDmB4m+03MswruucamHwMUsPTK9I7gsRgb/lh36vqkSXcV6GrX5WodOtdJMarWBbt1b/XM1ZzQG4V538vOcERYniX+eWlhVzne0CYSOCPQKDVFZwrVCxvW7HQdQIJ7FOkwp+7ELUvx71+8al3R1a5ekA6kA6hPfrVkiNKC0n7wht++xCsmudmglSXNIk/t5/9GyF/YZQAp/wE8C7mSbOOqTMehkAOqZR0EJ9NGs8IABcTUH0PO62QZTHUhl+bQW4d+s9dkjBlWbo55POZWyvOQdAzijqjRq60EDqtTizIwpuQxQw+RXjxaSBJnmIRv5bGPHbxqUsrizA6NGEh5DgO6xDXNyolNMVlyCy8b4C3AHf4ubG59X887Ps8LeWx7QxKwHPHG1yu+/D372/bY0qBtlPYBJ9JFTg9dbe/x1qIFfwCIVih7y0ty6FVjiz4I+GgHQJA2RB2VmBSfbzjG37z0X9VljJkLZMZ8nJZRsusDe/16ng8zq4T4Cu52mV9QAwA1d7Wbdr569JM/LsrQDg+wPx/xPxfLVUdZnz6kgl5IskYZRox6X9KG2ds0qJlU7KBCZ0kVWiV6Rkz4IN+3NvNaWfRC9j91jmacZZrYfObGk6k7povW7UApCZJx3SKcaRcDHq3P30Lg79ttgAMZF5jm1jdA+HuC7gq2zhjcOndDnNU51jt3VKx8ALQTgs78ml5/DX3ZcNB/aR4+2Ezuyu+I9lM+VU/EjtEOLa6XGEuVEPZE9V5BJat2WdcXhPE/26DoVqkzo5uLwyTQszW1+rntpmug2SiLl2DKF438dZi8lxO9/jKb9XLdlIozENQVl1Z2eHUqfJaojIF3CM4IU8Anxj/Ag6I1q51v8NBv5WxGntYnMs7Nu62YjPLcRpllXKecuu6lwEKV4MLkdjakoyFVPfwOZh8fjuAv/6aPqrsnBvNY2tJ3HOOxUy7dJlbD0ES57GeobVO+b1uapCD7zSVy3v7ql8jEn9YYSxT1akGKb03kcv/JhDTyYLBm+yqHA5JpbUyuKkReYATpSvsuL57Xh/zf45ShsSMfQ2BXbsIwraV6KQOmljvMyNYX4ulZBxqdZrIe8pKf6UY0H4wZI/eK25XWMPs2aFjHJewlO5zhDmTTkIOULYq1xcilOFSwCGaMtr88s/9H6ReKorRXAJIdFTkTlviE2eCXSxS5drozGOCyDdhDhy0xbku/7/626iyIiPrS3gGYDw8EpxtoPsNYvamdF78s00wFCbo4daWeHz9c8+vpstsngdbvNU9N2voW/xKAgADZoa3GirvI/aTRpsyPS163c30a/rUOmYFosn4k+/lGZ6qtN8AB68HD7DJrpNMoOzFY7Hrcp9msUrMfR7BecSD7RrIrZ7ruY4K6WCHuAqzC3uDRhnIxTbGBeuOLvmqs1rGwu8zlPrCHD2z9f3J3s4F4C8B+6KNi23GZxTbPuE7vV2O2DD2lC8+7WZ5YSrMns1lrco4DOjTOA3A6/2iR3CDT49yid2ne2JejwZutJYgNMePFnPZD6QMbW5q14IIsHyso2vr6fw6zfwf/7RSr245OB7nX2qjY21cfhpoQ/uPF7cRRkCwk78WtXkq+lS1vPdM/rr5m8sxDaATW5lKRgY5BUCwzSAjz29E4B4cjnS1DtcvpOKDRP+Fjv89QQd2xRVPOUh6j2zFwncXU6XCUXpIh/skFY73ZE/ZkeAU9tcXrjmyZXx3QuA/3xUYKNEHq5r59atXPh0lW0RtUyMYHSO88GYRtWIvbckg8L4/Q1/X4ja0hJPzpaz10aGz2dfAMQYLnU++oh0tjOR69pzOedU2BHruyX711u3ivLgu/kFYLdq10WeLCrrrHdzZUL3WWgI1yOMVS8LWdIl2Lsl+yn+co/f0K9PXgtlMy9yUA2EgJ+XA368dLBN1pkXJzgLlFjd8qklNtTuSvh37ZU+al7gCPEfij+Z8fFx4j5Gl0doegp7qxNJs9i5CnukiAhFvMfrEg6vqM401Td7/XVdI6wdohI7D0/8vAKTqxeXcIerZWPng4uogcWZZWONzMOn8RqT+ocR+lFDU7SDNQMBAYJ5jlsv5cIWHH+6ZLUY4EA3UVKyy2UX4aWf809jiCcn1OWal4uzUgluWC1m2dcQMuEObDBA7NTmnEy/Kt7VG4g+cM3P9xe/tak/yXoB+KeCSDxWwhbPV0cOmvYMdNJ5s63wFQndhrZ4SbvD1xTdu4by6zw5mU5BtgYWbgG3lRHPvXK75ajTfo8EWCJzB2IuNNYOsHhir7aXX++ePQRKtsCPoQl+z3slhuaeKXiovus7WLeBid81EHe77m6jQf1zpJwtiyT2Ehjd8sxxLwA66nQiU4DGCjbVJDpHUke3dR1L3sU/e/ldTh7bkwMp2Ge/z/UcnPs16VyXCa9FsbtPlGBjZNF1hpDzLin/lTsm5KZenyxpVVopMQDJK1L33AP8vPs+Ayu/i0WNXX5sA+7Uiry6J4rFu4WePDtsv34YuzsbPqGvbgmL3hbvKZ40ACZ7kmDWC2PhzJrvOZi1rD7MmKWGpomat9zhcxgGUO+dlf+EowyUPV+85lk0q9CRe2OVbDuVe8G+GH5X95kb+jjOdbQm8vbuHH7mrzH6oV/0kwnVvUmpApLc6jAy3kiEQDxPd8OBS5vyaqH7QLsy5poN6Q6x8s9oQ4EPXCdUddFR3XhUMmYJcJFLArMseicz2P8gbIozYldb4juL8hyh+/kC22Bfn8w8lESUvLK7UFHBxsWW3dNrOSlcbKn6LfCMsx+GkmW7VsCi/r0X8Ld1KIpCA2zt0Ea3yeTjElRuvpOyLtyj3lliYobnOB5wy2D36T/u9dumMj8w0laTIdi8G9ckVZtRt2ZUIMvEZQkI+0XqmWt0CmC0rwZ2RJ+7qThESQiZ6JMJlR2jli5GZk03V+eoLg5X+MIusnOL58QmgnkHiznLVoB9Xa/KK332UTKAAPj75xOTvz+MQ+F0Ggd+1HqvZatU44wxeCoxHYzIRcrSibpsp+dyvHdu/d3V+/V1r3H8pGajw9FQutCxVbVGdKK43NtyZLD5ZG7lhy5UVXql0oRlaM8vyYN/SNkENoZTc8pU+KpxawPoOLA+B0hqFdwabXuZjEQlmRoXd7y7Df4hUi5TAMCECQokgzm0I+6mcoFtSq4e80TFLfRJtEQ7ibNL7W2Hv1UT3/e5iPXQceCs6lJYB/5aLp6vMzQOnEitw+SWXTKAFMi+H69a3u9LUfmawgHuXWtteDqIBl5SN8EKcBRDEeWzp5SBk6rlAtfJ83/JPPbnmed9CM1+cr1YHgPBFUMn41sJYgPDAJYQUlVXuObTLVuMgRzd+ckjFOn0mv/6/XKKvFasFyBV8POSPk684WAliXqi2xl2dh2VSHqjgCjKJhHwl3/OKZfqD6MloEwO5s6ZSbxWKoo1kcw2dYUPNMldFRKSi8X6twLMr9dT2+sIXilvyAzQViwyMTuG9+ZSHEEI0CUidgJ/oIx1YIL9vUzs95qRfHb9BIidT0uunc0jxCpI4QvRtKyUks0F20JmtEQmkmvvxUq/79n0U8R8LIfaZsE3NGTMTp37YkiV4zpz7rMahKAZAso60oHymzf8thLFdTHMmIN7Ldwlwxa3PVvNNEAqcZqY+XKEHZthDzImCtfjFbt+v3PL6cMf2EtTxLY7XelyHIo5te/Zt5IdF1u9ew4szkCOgH1eb8mDpyjbH/rnzmx8oslmZ1zXhiEIA0Vep+Auq3y7zFVOcmXgRpuPeLp17tQI+CivjTZAAZ46ad/fDNGPVJzBvMHASGdHqHvLVgkuzAphkh3FYCL7Le6Mmyj7KFoDTt3/U1b+bY3ywtFfnMuW8Oh5OnUwkuEer/2gvCrVVkNroWhynYpJnEAn/nVwqB92nnbvwrZtY63JmknG47yA7nmwRKc8lmgGW0xe66uUzfy3nOK3A/Q+gstVRsR1eJ2dXk4kqswysivCMfnz3DOEkxV3HxpE0+Lfz/p1PtRKaVYylXljipHpMNafw9hFr4Nw4lAfKe3gHIVcjoQcakd/16H+/I2T6Jt8khqKK0BAJvSDK49TrUs12phT+4NNky0uXPTI58BHXyV1p8kvgU/6/bjHHKIkALcPTkuupgyqqbcTWqfzyHeDGbCingupxDJH6dnXUiqK+prD4ekLaPw8JdK/8TejYP4fPOs4cj3BzkaErwfOauUs5bmF2ydh58mdNsJtSunQbJobi+3V8vp7ZSCRLxwCX+kRZQRwMdlwhQOODwVj64bmezX6vd1m6wpQgQebf7ld/re/lt/tf5/Ibph6sl6vzqruUYdZ6iutywlReKXLmJLGJ8Nk6NlaOrl91/Jd5X22Gn7DV/wi5JM5r4DBzPDOtFRmUz3G5m2E2Lw3kvsWFXJdxbJFPM5k+i3C+RLC/nkutOWIgJf/Yp9wVzw14rdldpzcKxawdXR3/gITMehgYQ4nvxtGR6Zaz2QS+C26/cSgjNG75fADv5slYGZUDnucRC+1M96rnH0Gr7hQNdoMYDetCuxFSVxPIt/Fht8fF3jdc6ksrXvv1I5jWgG9dWdEvRY97z0bsst212/20Ow5u/+O69f9NY6dwpZJUTDmJvfJtTlILz3WwOfUdhq0bVnLk1VzKnu5tLwGh76fpoFvIccv+gmOL/7WGJR9Wc+6zLvyPDd3AtTe3KKr6G6Zp9U3I22XYUSV3GuM8vf9NRCFpyj5ItzgWrp+F5QDkNTFYSZrCzpivyLVF8+bp0Ee8T1g+1vNiGPf8RApFEGabPCRpGvokHflN1Bc8iL2zfp1d9e1MKm5Jm9G/msFvaj2vNQG7F+sdY8bHE8zfFtv2SGqnShplRdyoc4egVn6Q7/wLnli0HsWGmLlJ1kNCthoCN2YmaIXbNlMGJ6AzQnc5zplx8IBv4tpx1n7cmigtO/+mt8up9j1rrrfVy33WbW0MCU6uNh5BoPkBsLadY0CSNhpI1ssTLwUD8HUHy2AnPz8kI9mXooMS3b0Oty8Wos2AeTYpewPF2cflm3x0zjvrphwbxI1fkr/rEHM5GRKwY45HVEDPFFo6UcDf6Q4UMukY03TJLjbRN85rr2Yf4bWAx0VPJ1Egy+zhxcqugCsvXKbWlkWt2p2rAXxGozCBYve939mQm6dOR2nPe8tANfVzAAgKoLYXTdzcFxSuN9Skn1V8N4HA3/8z+NQHSIXL/rY41H6Co7+bHuUyRjcDl84udK0NV64srNmpsr3zlLAu0+ogTm7Q/InU/mS2rPXYrFI8pR7WpaDJS0OE27gnQsXGg++HpObPfezem9+u2s0dw8lEGTy0RSKDHJCMlOF5KqEMSq1LUuNgLgunqpkTxSQcCfwkpRpCl2kN6z57TRUbGWEWcBv7LBudRsFlrWgRblFXHWVZ4FYDBgfgL1aaaVGjne7xm+LUBd4+GOVQCOjm7txzIP3AwcfI6+ybvi63LEgsvNqAAikexj3n7trCkrX6MTANc4FAfGZsz1pl4JLJV2halJKyn56egHm0cc4rn+lDAKYcKsLa0w3rZq81yutIgbjhqmox4Vsw3CF+dWRCM5I9K4LYf6cGbpNhH6CNI7Dbfup3K4kQHpjLM2zGQhIajp3I+625HU+D4P4dMyj7XZ7ZfF+L+OsFnUqBfeJCDNOcVK+7ixGY+iq3bkLvp68JykWMAnlajv+m4XiDzPkHN8zXp+koDaT0gKBY1DbeNCHGdRn8H6L8AfxQIiC5TmTdopY0JkhsPy7fp5fVeprUGTBG97RsLUcgrFTLy5v271YnhLll3bxxcVTbKG8QvLfvS+E3ywZfTK9vvpRNroVbM6BwPWFiYNvUl7gfSHRCCIzXxc4JctQRgCy3Xvh9p9HUYPQx0T5J+F/00sD7OTsZLTrlVIdN7/vQXdLWp+qXn3a+k58kp04bKft37eWtbksIzhrduMHlpxWmw86V/BMoyOmlyusSSN5BiR3+EPdln928iunFByqCgweqQAtScyDAdTnWJrX5cgmOwxEosDTzlbM8pan/PXKLRc9Wr24+LUQgXDbzebP1aZydRoH8EuFaZyZLxtzadv4nF4m//+4S+R/edT/pi7Qr0V+/nf/hf8/1QQCdqwLWHo852U74eKte3UtF/BkJpvOQj/Yhixg3wsOlKuo/oYz9HeT2ffPHwaU4hNUtQFBAobufV8mOktSr6kl6xRaurMuuaOZeQ7zCNZyfZ3AOeU/Nx8QYI/JoOpN9vsRfFOrzzNHqNgjyzUIJy9F63ZnGoeS8aD4nyGBNde+RxrS3d4zpgvjlgfae1n3OYZl7YVmd9Sx7VIivMspvDSQf93cC8QhZxHyPNx1AJkQK1PB652pEa8WwNWD82iAIpsJjUWR0KsFhvNHReXP7UfYD/2EOp9X7XyPBLF0ogq/64i0y/TqV9yALp12NptDsy6z85TWAoby1zbws1EPCDQCIvGRRAqpcQ6I7is/rrXqjusGdKGE5rAU8+BHRw53VN0q/XFc27vRgdJHR8AdoyGCftIsopFSeF9xL4Uw3ZnZQxQVkSlsEFMFtReNkzmSLqa6Q8/L8i63ff88+76+fr7pH/5JYwpFMRY5BHy8mugYFU3CZ7ZIMI01UbjPtYfLyFVSng/N+Rsu/nLGjAHsLPA/X+l2yNY1nqzdysWsWoWfh4w8IrrRWGy0i7/a/l9H4G8TzA3vLNQVTUvu9FQ8cxxCHhjOUGMaNnMv1lNsAwRk7v2Skb36HH4/ZAbewiNubb7kWc8EdnABGUml2FXghiakAU4mGrhqJ+si44j/GcJpHOWaz5Zp59sapBbUY4aE34xOJi/wzSRE8XgwNQ99LVN+dbP9vrKHGWANPgzWVzjrRsDr8rRUY69tckqCnUQhrQ168jKVrPVbBuPrOej4/X0vP0SfZARS6m7FkVu4P8CWglhHX+6S0Qy41xjhy5SiQLesL3xpkvj27nT8bakI6PiKqsFIFCDqrGIS0IIgwlR56tDBINhOAsdr5GjHF0rkheD4c40E/gPfkPx84HcDM7OZ05nAU7nRt1vt7eTTVBZ2kFvhNrkURg21H33oI67XW4fz1ymww9nDM3DwOGTMSdINIkmV0cyR0z14vhiXq0lFqINsFSz/32dg7DkKgQfZviM3Dl2alstGqSwmquY2UQ90mMja1E3BcZ2Wfy7sGQ/YTQDOJopuPK52cWvedckCuXJNEMT2gtx8idjWnlXc7QvbY/ps7Lk7ECj65HKVce58AZDoxMQ6kKBlam65e3xpvpcRe9rX69TTNm+ABmpu9ZUd/f2ImbniLI1sk0iG0eEZIF6yz3S98i4O+LYnPGpJbL/USi7h4hVfsIY9XDxBdzz5/iRMZgf45ZoV+HJ9LMCD5FU2uZY0rT1MlwYa27pfC/imNbolxPqe+v61zG3PZ1kz285z6PO44OgW2klg+TxXfdlFp3XzpQOeuZau5wDU5V+T9CHTRMHBs3JzJJPItZqymbwd03pG72omSrccowW8o9YQ0jtK/u3f/IHXAoTzQc337hxXRvPoIErhwcBN+CjCAQD4eswzjbHIwjAuiWZznnt8wxr0GBa5MRtcrk9KRV1sbXXLthR+tjSsvLLagQQCBJWHNCsAj90DBzwPBzwaS/VSVCDP9WJ3+9z3vfTzA8uoRjIhawHMx05xAWftOYGVOBNl0tMQc1M03xXUcmWrS3/1v9AngPqm9F4g/clCYqB8Pd8ttwlPRfh1LsGeOAw5LsKTxmPF3rJEznMmNNIJv3Zw/jwT5/wHDOOj7WIAlS/gxcjKanQ/xLLKzShnSU2xXTPGwJS8TZWqugIozeitB8SfUO1WR/kCePOJvSsAKwknsXCkadrvFTCodySaOwwG+qn2y/Dazmad2ZtY53e30qMN+44qjHx9YoMzybukqxxIT+Lu6T4kb3xdd2vKsje2NLSqW253LDpfJ9Iv/PQPWziA38fFpHUy4jiXLbaY9711wQ5TLPFIKGN5Zis++WF3xyJ5S/T8Wg7oTCzLY0X7ZNw8/JztQlvx7LgAyBR3KsdmMUeZed5rmBLBr02w389pAM6/wRDhT58woZm2fWa9q+KHvRRGA68qpyNI5QeiaF4kVcT3IZtmZcvH+7h+2zYf0yq5WWWn2iwnD/TyWxqZx2YAPh15ThdatZwy243Utf7f1EZ/Hs/C5J6O/mzVwlQnSb3caYtdiGavzL2pxGnaTrKwqRxLOplbaMyLTXva30KHvx0wg/ibr7p2ieydpSxaDdvV0Q8nTJ6shg9s3XZGEU+I22xn7wLY75fB9ZCqu3g5057HMRS9yj2ed8ajdxqPKvW5nvPU62mAWqzjUv8N2/yyerOrnkKR0XddvFkgbk0ByJatOYA/LIzUPOcToWDbtCNW8FD/fFpb3LLi6GD31HwDnioO4Q4gVwLiSTOF4sTSequdGza5IZr8b+f8U/SNYoYJ/iQDdhgIEC1YNPV0ujT73OFLbptVgxK8I8U937JzaNtZN0Aj/BtA/TphubO4OKrQ3ZdxCNtdQ3r2KyK2ncIiypkaEEKVD8L3el1pXd+g5hH9vwAXMiAqn/TnEZUr2TW3TAinsC37gq/5lHcqdu9HRFzujvPWABXGwNz8nuv5tQ7LMrs4gJ8OZLG9N3BuSwyToXmbpODpALeozgub8xYFooRM59s2fi1Y5i/GJzbVdqjjXhxZ5LpDgA09W67yqskSGS+Gn/A0JbNsbf9XAKUuBB6vLpGojTkikKR1CLwwDgw5w+0Nic+B7IyiMe71KmN652q+nonzn3sF9yfNG7zX5drotd4Dt4e/JwCBtooxtnqUq9sMeOdYnM+BMc1sKYt4pWq+HyCU3UM33x/tZw14QnJCw03qrgV0zaeMtJK298JFlAdDU07ZgMNlcAfFS+f462UYXw+17U/oSQqZ87Ou6V56mVuziifg/KJs41Eij2dzWK87Xaa4LVry+lbo4U/WBccGFPnnkznsaW9VrmHxe1VtUs5ZrZZ4cYwqoc4Gie29ndhlauwCL07+feFHa2QVegUWbr0kDfwtPhPaqw9lhZim+DGysasi8DyT0TKxd6not7MAFu2oXTisWSEVclR3o3Cf9BLPDoDeH8yUktdUSXJehZjeHan3QMXjtfjP9z3z/gHU4DrJmJBnc9M9+EuNM07dMrM6CcGTi9LSsvJYFxEQptcs//kin252wBCHCHyhuzhZJhxsv8xmhjNqFL5o5m1cdJqEF6HRJN8X+Rm8/tyNWPyTEn2mZB9x1KHtNI/E+36Uo4d13uftmIew1hNcvYMH5WiW4Ol/Mge/TdX4044LyMAl9HUAr9vnHdBFqidpXcu2qmCxBmcJ1zzmbXR/vFM1v90SFMcBcZ+EvghP2N0GiFNdSLvcRM1hUdjluexkywxX1K274nts/knwMH7Msn9g8L2dgHW5wrdOMy175+hUc0S7mbuziWe6xc59u5UVZuAtKb7VgPCDMwCAupdV0A8sHudL7ys1cVBv4SPuHoWCpNAZ3a0cvhSC1b0Tdi0WoBzz5s3Hf5s+WU8sdkK1n+H3nnbwsGrxg5AO6FYQybY5ka2ce5jnaZlnc63n+7B+21yGuKnbeZhDlWvWqzFNZ+PA/Kzr8+zkThx2AeKj9W0/FDzs3Rf9rJ4A5bof+ol2076VGffLBOpXe1Zktyk7oA8eYNExoarAu9MzRpMA/IbNl/c23V9nhQxbabqUktuu+9jNvevgzhwjl89zubrUeCEz8GBwWLp2crl3AerZ4viNfuA/6BPKsG04DjEVazeIFo3BvcJAjtw9cg7fD9Aao5OUcgKchWLJEL3+GdQM5LpMaz4GSXWdDr/5au3oON48RU4MudoGKgj5sGB7hWLf/um3qeQk5uxCofeS4NnuxpA0Tn+uepHLAAKxlG0GONDkji5lDnBk5B0mfyshEpN3HUhpPrOPIq3VJyyYwdYuQBfoLZmOzo7gAhibzpOe5xvV/DZVQyyO/t7kHmYDGEoC6uTm0MTN8MWOfMo52olztfJEN+JZQOaVqvnz3BJM0V0P/Wj6dR/bNWbFnZNHQZdEwOZWeU6rAHQP0Hcsc94NQopYtW37Zt+jZc+QTOitcvz1UUPFIVHlV8v7NiLWdpfSoRVw2tyljAabKGtnzKZMgnWm03P7Z1SDFTsmt5uxRpV1DIEa5izifjtLF6EfWHsv0xAzN7NNq3slQv8hWUPKfBFcJsy2XDmyquqRzk2fJzuMQ8udld1XoGFuEn0o+KUXF3ol5L/5vfyQfvBecz6sZCjok9DpAFejZUkkTzMP0yjRU8DAti6rjauc8FzbSxvtH7I1CSD73M1EtjE8artuCrk9VTRtWB0Ic3vOBWP4zvK4go1yecOaX6sBZTSuM+WR9v3yDoJXnvlMF02oZTFfSTUURNQjNm4WLDBjL+Wh32drVmDAs6jDs2g8WoMGdr7jQJZu4f/TvKQQBUUuhjXYjQoRX4NRX+TBXTGHQIm+PymsqWnSEClpDAqzSSvjjdDSXlpQPMpJyzat4JQr4Q7+BHHuLaj0a/q/1xXfBbVtDzU4lpW/cKdkbIgeyK1GsDhFxHwXx8KmY5evZ33x5+TmnXtlt4jeBxHlQHbIpsAMtFVww6bh+JxXFqMWXNM8RQZ8ZS/n6SYWmXf6jWt+m60hi3WYr0aSfUK9mlgOFQ7T8LlN8IwNnCPQrjBOWo9IXdfTf02pv1VU0u7Y5mXfS7mCWApB65bOnbF2ZSJXJDfkqJ4VPbRKqHiwljew+fWQA2dWT/lA4tC9ayGBeglgJUu9Nr7PDsFvZGj4JR2UR2UNnL8len4tB6TNfLC57pKC3W91nlrYV/DruEh49HSXR2cSJgf8by4KkGR872f985Ae5PfO1Luy8QHmjdrdO0vlHPadeOxWyi9ajpltCGjRaVWKWcKlXoZY8TSFV5EcoWcaimPM4B0/IeVUTNUkea3tOIYwNBfON3ucAtXoZmEiuYb3q6t1u8AVbpt628avWV7BF6ljzH42grAac6FXPMkSIT6zke1k654c0jW5DNBjESy9w9fPsy70sRIrmlZEdtv3yic0Kx1327a5KSs9+HkmcTbC3zNRa+7B7lTQ9yrzX8vLKAjs+BDZ6nDGgeFjBV1YWeYY5cXRKpfON847WyyTDejeuy/1rxbATbsoxMoP3uvkdiL76eSoyYOP4JwC6Rt97S7jTfBFm3MtxznfSk52jZ26F7R5XOU/d/PETWA/gQBV2OkIyXbrlQXSqLzy5NwPjPY1JZEWBMErIZvFrkTh2L9bazB6Lu+DCIY+qUJdfcB7NIkWj0hc/ILklIIqQad8bKplNeE+ovdqGXSjCmDH+7gehQ3Mfu5FR59obYR9E+poRzSAq+EVzyYqMVGj6DdGrwJfsMJ7p2XmeEmNp3cN5dZeeWhSgLvnH60e0CUjvVzq7O5eY3/JfWbTKbgUy1aZEPaa507TNAMqmFbAq2/u9fvWXnKUQZZmcOfu2r0t6ABexFXgM2/dRTWfB702MEq8U0dKke861Pfjgn1T8vP99UlqiIS9zBJrte0MebRvs3FUKb/BLwL6FbytCIOZ0OPebsNi3f+ZDlWAz7mOhWJNyARPGgXfg8l397AXcKkmd+KrnM2nSc5lTua9n/W3bfOU+aSLu1fYkE4xIDZZHN31No6tntdkhkCX9edkrmYlIZi9hTZ+K7ZNum6nT8VM4ah7NhbewOymWdb1Ve+W7yHEfjK1AX46+5SmtxTQs9X2h3zdNvjJahTNijSqTMSXre1lJePaGxPTJpzdzkUynUqmoeZYumJXG+Pfh8umBEZwlHmCt7LRImQL68vpylkrwqXuFdy/LEy4y+N7PPatmYOea3Pu+jj+/kjxPRhpzIST5YkXdujTS9SUL6tkai9ph3uckwlqOaZN5hr38W6N/u3kwSHtLVY6DPxR2v0YPW1hRqR3uRkUwOCNIsWkLW7JZ61QtP98XDLvouJoYj4bGF64RcKaoj75nV+CWEP31KfLrPw0DKwEaOWrCPXMQnHwiX++v8gnQ9gUt6WvS3FuGwJ4JXBzY7rRYPu2F7LdU5yrBtDLIXSLeS5vKaBfSzddY5caiCMdXecoTkX2tmQl1DQr+M/hZ38CvaQABmg4l6Dxe2b+6zG9gek3gnjyCQpdhEMTV0pg41sBlFYnsw+q3Rj7kCxzJjRRndakmJrj1iP/ZweV9dCbPNdrQylSdo0jS9qZxUQOQsRhPSvmlh2QV75LBJt95TV+3UCxcYi+9yr2yP3o42y13Wne/Ry6NDyde0jKRX4tyUsNXjmQN8fjf57qV8CXgXt9ohN5lvVaw94nBzj7ItM06rRZ6a5zz8tOyLygW0YRD8lFceZQ/xWhnn4X8bvi9YmLZzWHSSUX3LJguLLtOgyXdqFoB4ZssYGrvMylmGhCyLTil3TzM8ULdxj9kHvS7ANnqOFZ1vju1WTxqhHvADQv6wKgF+aVkVeE1yoDA4O10V+vTfBflDy8BvDJH4gnn6gOtR4Omlwbp3BTrWQr0Uq00Yleme7juJfex8tA3F81z+zs+t/xbmTWUXyYRMS65Kauo3qEnVsby8eojsQ2HTI1uxuwx21eXyLHf3XR7pTDjeM/EtoSEwMmaa4yK4Ac1DQ/LOkGK9R9FIOcLgVCh1rgoqFl6vM7XfN7oa3sjriWflprdLYGrA/AWzgv5U5NOjbr6c9K1RUcrnKaFH7n5H+rBDSv0+qyJBo+UI6xAJULArFhtpMtB88GQpryIkXvwBwNXtyrG/8fsjWsr3PDBP564nyedW6EaAHuiV3rYTSeMuA1jJAC40RsJv7VdQWf7kFPfujP950a/YAySIcByKJJ+cmn7FOinoIH2aOocH3xRle2yFMAMl3NyZfDvotQ5GmIQFw58IZPnPwK/CfLOqvRaMmbCaz7Anij8YvXeabYUXYi5DA85kRwsP++yAb8gPEJ4KAGx9hVXhzWI5wHn+UBJ6TtmJvQPmOLHVmpP1908qFDdT8LHBUQh080KRCXbr38MeXz2hUQyiE6AqRT2YZ9iFpOak/3CF3GEKyFauVVu/79FtG6SnfOC48RAnPcNs8EVpIM+HMh6fIdx7ITeQsSb4fnMzX/3HOti6FzSoakY+V0RhHgRqULnQQZs2V28VN37gLc6MfSnC/hPZ//+62U/ULK4Gmj26IBkvHY2tnAGZYZuebE2hryRUcWze4vIXp6ZdfwswmFY3YPpX7S7Sr8kitfBmKH2GTZ6XRvlx3mUjvn2hQ9lm7IRJepkaYtFe7dXPPUlmPkMVjzyeShnsUhqCC9+R0Am4yrBztogN9mbckEhh7irPc2bXrHVs/ZvOtQz2oo4wj93O/4Cdbgu3Ar3KVGimXKppDtEhTNgUrZDxlugqJqxEudzd7qK1H+D4NQFWuzrnxlgSWyzfne9JkXsgjs4F4r7WPfmeqr50vZJjlOuv8rrrGt22psEUd07ihTEYNBCLuW7YgY4IeYPVip2uS4vDqWSsdbQeS3c1D7TC5dzyYJqtexEGOnKYg9SdKOqy8NiMmVakiXASxipdf6tSias2cb7z27Cc/6wBnuV0szkxArVZLATKuAo+nWTutSL2f8JNNQGMtQTkQH6UCY37jmcZHvcSj29fWRBFv2x3zRc9XHciYC1tTxcqll39SSJue4V7nEdhKfVlfIldC7ueaZgwJbB+bw9YkzhJ+ngC8yq6O50AUBecnCrscGfj8fhwVsQfdNGNX2Lc4Iwst7UcSvB2suv/TF1+0IWm9Yr1Mu18izKfwqqyVF4jD5s6ALGWBmnk/tBUN/P9JYSxwqmKynMuTdzztNcZoXT5zw3lY+9dPv+zHt5bwTK27d3oHymcaDO3Y3rn/gNJwHlFboQefiozUjDIjGYj+uveQVAlcVoYa+AVLUZb6aitN7J8Wv56DGQtdxAnGEowB3Xhhtw909ZkaYTQu07Elvy+LXCnFlXg5zvovXX3/xNbpXbX4iSbXB/Qzggho7zzDPJ4Dqw7LauhRy3mgqatF9jCpizQZvwZtXde33xes2Ai0XWwfQEzlLNbc707YCoqkOFapWdEgAtAvGqSUceQuvceXf9wybeZrtOq9ksmrvFB10NNYRisBolwXReCxonhOXVZO05za7txjQr0soKKlak1yRohM5z0jXteo2emTN8pp4QcvYwrytTJ2HPM/BXk0UnDzyk/wHMUAan2zo26zZldKNngtbu1jzZdOZzqodFhvf7o3XVZxo9qkfe7mmg/s3rnnOoHAOUB590rsm1OZwLvfgt1aVbslxjDfjN8eR85cV/JALT4baUu+EBPtPKeLXY/Pb7jG7zKptnCo/gWucrs3ZX4A1WKGerWZhLNV8U9pzJtX9t8z+ESh/sx2dLnob22nmFeVRpU5StBTzNG1LXm7jQ9fGw8ZaAV7L5DS/cOjv9ZRTucQGV2lKSQTl7SXS1Pa5X0bLShgqxtzbUuk26EnB+Ub/XiH6azUgQCwAdzfAl+la4kmnfZdAnOfseiNmqHpW0i4lzz2E0+30PPUL2Pw8n/UFl5l+pMIOET9wuR6cp7wdWJ3Bz+CJ53XvYXJ0k7aNe/oviuaANMzxFZVvZbnb81Jyd7x+4nrpPaoh5AGMq+N7SO3KLiaaj1xc9mtfARkskq5zWQsmQIbsm3o95WUYvN83x+STcVeaPd5XrriBaGVi0LSC5Vl/jDGcZkNfGM1rDLFUtLdYXtvRfw9szpTlyIsvzmoU2HCsmXvDvNa+QDjbSxQ6mUrStqNEDHzW1/5Ljp7zwmCA9M9HLZSAl+OSpcJERI4zSWntQIqBKktX837EhtmWuAdjU1Or4MdewIY81xz+uZcdo08ylGepChi4i3YO22mv4zxbFLJIDhCGUXD6EW/44sxNIc37cPEVKOmzhZLfAy/oIyd/Oj8LbJS70gG0x1lcl3omH1FJ3mtRegUwWqk+mAZ8rR0b/xwovRVFMXk1IEP+3AcmBH6uZ3MYd5HNBR3gM8pg1+br0if52t3wDzh02ycrhfHwbU5i9LE5CMAKIGMCrLG5yhSAd2f3Cy5E9DMH8vfvCQB72vM83cD7dJxrvHfbD63VHjM+1o2LBXikxLMlq6CHuCdFX9/wyYYo4/f02icFgDQjphUuV7iyN2DVQ5fLpR0vOhN1QVzrBWkvlgEPw8xi/m6vebK8H0TvGsAHFs9QshItSS1WEL/aYLrzJ+ejM35LArRW7cqyvgJcMeCUQbwSynfH2rPVAN8Lej5ZxIovANeMsyRpdCSncKB4FbqPulyr6CPOffjKMh58k9gb9U6vPaUa0L3vhX3UJ3/cCnlzlyxUOH0BLqpSlw5sABm61Rd5BLnv21hWl1dyrvyttfn79pq6lZFDJtEZu01j6+FUax0ttku6dZnmsF/BGjdFOnu2I/Xe+caf28p/7hwR+iQnf3lzBX+iOPE046jWDXcZl+4Tvi4866QMD4yVSKW2rGEVX3UNhB5jVwTDoz5q8V7tPScXy0zZNlCdF2GmRve5MAYPrWe5iNhF3R3ug+9DdPvf7sZfLqR2QH8AwcRAl3AZc530BGzLzmyELTPRxTGxR+m4kutVorH8vfzi1701cANPxnynDbA7u8vKeSdla417MRaGtFMDJdxNDaKns8Gj/3kUKjm7bFvz7mZDZl3Vofl83Ld4mlKngA7xOZlx96fuEk3G0rdU+VODHf0BEAoYkf4vj/p3MSDAz7/T9nn8C//94cN/4fXDH3/xf4gY0K/7bdkJQaOVBqxhUcDx3Er0puZ4Lx3uEs3U9k0qs/taN330aflvzIHQpzAbvwPnJ5XzfZKFamxp2Ih1QoNRjHFJ1FdmT+OJFFWdfps13WXjaSzqNZX6+75U0ezYw8mAtEgzN7Z3Wes96sO3o+zZZhPd5hkE68ybBwzyTj7wvzwCiAeg4E/0XoraLwBra93UFOKFp3NgHchlybmroVQoK0W6dICjZgpTRWz+5/cq9gCUAfEliBVeYVkvKYlNfdXwdoYvfMbS7OCL70WISyPba6v4nzsvepvGH3z3EX/SK2qmw7tziorRVA+3XcVN6CxrpdXU6jIxZ+bLqSTPTWzOiPceXfwsxbIf9PPYlvZBBWe0Tfd0jLMndw22kyuCCcTL3n2dpa/b3cvJzynlxQU69fO/PQS/ZekbRnA6YBNMbDMHJ8z5shzaqiPlXAEmlmkjK956KQeQl2V6yzn+HsB1lbQ1ZMOzm20XDJjfoaTqyu8z5ufGnJEQRFO8UFtmZdaXij4wogfOubu/v78/MQ1dgjgvXXHsFwuAOIbk2+YEu9fQhz1sR2Rnd8mAHYZcJk7ejVh/ngPLd1KKok/qo0X0e6ENrviKvfF+5kWma9KkZppkO6NdRQJcYnY2jSmy0OkLVP16cA6vE552Z7gcVx2AZkSUiUdlgZMF6ruWeVrUSHsH9B8deMv39fq1qHid12E4EAQ5t41cK543NhlTXYj4gOhlnBudzsEthnnwjfhV6fjDn+7w3lH9fSdJP3BRTohrZkKt4J2oLlYt7OiENpLnzlNVQTrqOtBMDoQtGaffY6m/zsXGisbowJF5tghPYG1HVxigjRZa8HJkO66Q8SnRGi5/4cW8mfOvt830mcup04nuU8OGE2LvXq8t1DIjcO2lm3H5MYtlX4SfhOvihT8Qf9SY8b2IENPvD9rZfKa7IPuqqdZmmrKZ2XakqWxJ724kMk3Hgcnq+DR5T9C1v5Iqf8ACH4Cb0ltw9hN+tK8rPtG+nNU0supm+1z5KpajIxnDZlaqVoG8pcwEt9ksJv3P96t7Q/hxiO3gyrtwulADauU4Adax6IZRQC4ynTTfBty4GS/v/oNfTzqOaUbrqL6FWavATYUDZAbw/jGvJqkJwMAQ/LimQ2bwyF7t7965344EzPmsJQR+S4fHLIAxEzGuRhbH3GUZ3AaApfucywgHdyhi99Yr+3/YvfX/p3Dx/zDtyF/HGOAWYRl3lsDqSOwht4LTpIBqXmAcqbfZk75NXc/0VnaI13jlI+6Z0Ufj3h98K2R8UhZDg26+kkuxWUwcrtS1TVuwPmiPhVGWxBw519NeUVq3Rt9plj+PFMH3o7uNfJI+YidBplBb3VDj3JNKKSZHJfhCt8uEDiskNmrxQNtiX6V+bbsFt/+82rdM1Q/+CAYnoclgx5lK86rcS7kI1UZXey97tuRASaK7URD3RsM5w00x/wxNVdyi3tUkybzOcMvwnsZoauHSZtXAScNbmWZnGpyAaD6rl/7WH/YUCIRLDrGT//ngwO4CaQ58wmgBTz/ldZq4qttkrrit+7RGLyxpRvqz7RI8gQtv3knw3yoccMGPmlXjft16t/Zqx7aVbYD9hQMclHUYAyKmVRBvUFGoZrMUXPbjXYT7LXXfFOGyEVfliQrGhOmFOt4Wn2ubryu51tUiSNnhWuyzBbrxto1nGvP7TnATsJQPeoup7EHkum5WtTCJpcMvGUQbwF9GIfJQHRtg4c3neEjgAMO9j+vRuce/f9hdIftEPsKWWS6zy8uejnUurtElt4mQ7L3dZHO1Du5JbOu6CKW9ZO+82K+T6XONftpGh6DVqudzgUt7YTxPepPMuzopNYfT4DAyUD+3TfxdCv71hNudMzW87XE5HfdlXUOY/ZRVP0Sc1mSMFNpdEfkDq4o8AlTwzxAuWqfJse0SyDFAHt+ujMnhb+qXCg19E9KtZz3ifZN3Q8r4bx7ht617m8G5KzZMq/u1ZIFq28YcmHV2cM0uwa8k6oL5niyiZeHTG3LTZzvdPR9Dfj6ZEtBkpWW6ZEsB3mPs87GTRQF7oHb4mdpM13hsHmcPpO/YlvEe3ft9zpQb7Guu+rA0sPle9yQX66fEkgdGcxG1wMflCTBXUqL3o58v5Z6vn8dk7Dd77Az4pLc4DW0MmhzxWJ3Yskib4gB9xcyLmZrbB3w+S6cU5VLEnvF/E4m/XRg48onbBdDaIQwGkeUpJFBLueNdSoD6B7DoGWG98AzxeJVx4f98XC6MCS157bUcbBUbPTnJVA9clRrKnSFLg060Dd/LGS6hzHtv5a+3LtdzKlSYqWqEldXrac8ZXm0eBUyRku266K5JRmKntvlZJvLOZP5ahX5x0ufljNnuxByCZwSIW4TtpClLpGxjeUM2NHNIw/kKkPGVFPj6euoE3Cd213j+3w0Xf43+/nf/hf9D4OJj2R66t5zijyxzgguFjsGLsKzvftmJW6dFBrutG02JV9L8eq2j7er0Uo/phXW+MHuO8yMMt/z7k0JPO/1+Cy9TQ+cJ8elcu+6WnsDlq9mZ17WaaQOfXIxbkRHIsX8GjHal82IT3bd5a8tykZBdEd7Oc9IHs/M+9zQCMM5zcnEOraB3TuLJmW5Zrm9Awp+kxpYBHHm/tNuLqXhytqV1cuiqZ3H3uBab1ziZNcrdnNOBwtbeoOCp/303sH7/fCIdUAwTtjMaAHnTqZ671cBCO95JJt3akPOWiLb0kMDa6rVUnf+VSuzt2leGrUq6L5qqVhzmKm2CHfs40kpwH8s9L6nIIHyewkuV6+vODjxb7H+A636S1jmUksu107NdqjEOWC6m9ZrXI/Zr2c9Jlmm4eRFJChRyBwD2Fr379SqGWe/Tsqaw2Qm7dAQGbKElK9xFTuJPblSbsZdHosuoRAVU3NsMn5jgnuWj6PsT0RYf1nS4haSwn4u6J5taylXyG4RQp9b/K3vvomO5jmUH/kpjgAFswE7E4TPCgD9ggPmDnkaBFClRFEWJb4nG/PtsnciIvFWu7Dpxutweu+Iibz7jBEVxc+21yP1A+1HlURekrTxSYUh8ctP7UcvLda3EX9kjZOeKk/LAaeLiaKpG9aaH8wp68/DaFhKO2FeFLmcj+aSAtqrzacJI2JwXcRVnG0WAb+sRWulCauN8jd0Da9tpWfIYe5qvLG63fxbmQui9yA66Ao4euS9jKSqaCDtbscipzR1LgXHp4go6O+DgDtAVFJ8k8mJWwFzl04TRDAZluw2s8hLolnmJo8RimMLYZ9jcgxU9huFcs8vjRESx5ZMwvmMUqMzbVV//gXdIjjNe5Tg86/OIRrrRKk/swsmcltN2oAWgpacdAx3mQz2nzwox+H5BjK7qJleX9wcYiIjbYQKzMlXexyrLzr23fsKFcVAkdit5DTNwIrQCueuUfhYc/XKsZ/JO9CZBRzDC4wGKNmXilbgqwptz16oHq841tWzK4onz9bNF0nsS8FX4jlP6SDQ6b8QT7OjZVIe9toB0v6qKIdjlCVwmAr0mprn4o7aWlzay9fN88cuX7LomVQ+5tHXb4CUuMwKMKuYKN553I724riOE9dbsagYu1NNn4bufZYoZvSpzPlRWUmI/SVBj4kq1zHWq3M/nQjbdRUgjHinLM3DX6369H+d4fNrh1xljaD5Pu0rnsO89VI8TO1SztbhGxynW4pkYNoq2/XCTjGGJn9XovpypQJg0wEaR0fyctTvXFQuDBWCi1aiDna/r2XC0blEyd7Ftv/Kb3subUsrxjYGD+VuM8fNPf+CO/4e8tyb6b4+TSUaA372g6+frdBDE6Ovrw+eQ7OfH4BMv96+//vAkVZR3vk331InZF9KXlDFdRDjJMIPIi3hOUwmygtei834eaA4ph/mzw9SXqprL9yQFQxbS3KYs4AERIL/I4RdrulDTxm30ifq+IzwfTFcr8vxZEelL1x/3wZoasQ361GNkkqO1mUrGtce2q9HrXu0kWV5P29CAhjCQwH5Vy/pKPt99sPPE/Yx94HkZg5hN1d0v4+omEVu3kRukcQxej42N9sg4zJ+b60sXBffBYrkKOIXMawKmtHe5FlnkZNDBVBuCWVBrQBmlC7ED9XYlf0b0f6kO2H2wPiPXbZCza6AXjnVba9iR4KFtfBs3XcFgykL9dozzVTOj+s8wuy8Ve7wP5lKkXKQmE5sGGicvaFEVLy337tRwzHhgyMGicWCOMeehfB54fCll9t1AskBOLHOmpirrzwYTcZP2wzhf/TnOLBeAqbVwt3Axni79qqX+3oEco+t46vVv9US6DzZjv7QNvMlW2L6NBwPyBiIa+JQgu+PrbFESMN2tXd0gdjM7/bw1TnEkswgH2Y5FrSQvhM91Gg5ASdF8l/bwjLazTXYuc0qulM8cgi/lRsr38FI9geUhJsoYktwMWCLgLzD5qEfKTVM4t9KG/WoFsq0Mp+N5awREr0YHPIL+WfdhIqEsQKSKR9Zq3fgEeuUEJu5Vdoa5aPtnBNyXOlu/W+OOdDmcvi7VUVraHgfvssOHYsuGOJVIinnsts/bNC8dBf6rgdAX4oHfAcSSEgo8vNg3mz2zzpM19xYQ9WanWuPjWOAv9ZlbJD5rtT9vHwOmpTrLGoDH7Lo5mxFTm4YTPMEGf2dBPVK5sIEG2HvLsqtfnay+0hnpPphd+nyUQ7NpmWaFhNbzaGhJPJ/HrMZmW0nDKH1pqTicKInj8/aR09oY8uqYrD/KBhQDTSpoIbdw8tqBzV88uJySYPAAoYXPi5avLxkSed/OpTuz48U1Vc4Oa0Yjs2fBk9f2FNITHnZsVRbrhW3/BhjGq0x01d2dBXTS3qakuTy5vEolR4qrDDEeKqqMstrGcxg/XeeXUpDvgyVHEN1rretwhpjjOuK0rsCn8BGJkZm3ilY8il6OnNHpZfw3GOOR+xw4wJMPKe6lrybYMwa3sKpzP0JtBGRfAtuJdTvYNJ3x6SULGNsR3iFqpfiVAQAKDm80LWts87lqnIgFW63N8VItP/ORnn+LvuDZlNnT1QkX0XIIIL+NdznpHWy/lgEURCLGLJNmPHecfnW0+kpnlftgfD2rPTcQkAtL04FxHA9E84YifGsrEIsC73xmXF5l1/NYjva8M3N6V4itZzhz8UGFwIaCVE0CfHRdrBhFERq2nyEHA5aiuFyft/xp56vDIxm2csi1cnhzZlQ5oa3ty6FVLChxmSU+MTNT4+OxPg/5BiGTr5qSQLDSoicTZx21j8jZmfqMiBZpqmleJhILn2Bmn/WLvlSz891AzBS1pFNZ2zivnpaBlUVhn1Ae+IimtEtJzmkjUZPBbkkf9JNafSFn9z7WlQvZRIyLQq2SDR+ODcPkKN+unh1oKhgdGfiWsnM7zYH1Yp/f0jvbhzKHaSFjltGzYwPddwzMU4PdIDEuuK/p2PGIZAEfwDr7XLKvdGV8f4tTuwpOGbcUGgDf1VgPMD9cJ4JCLKt1aJA+EXedEi+ztNo/v6erc2bNNmKyJoINXZEC3u8RFxNdFrKIhsPg3Nz11EJerN3i8zOTh1k45adT2q1xCgSv4aCDnc+WpBpwYIHVY0TJbWBHaDum83lnBg5mr401KRqaJk+JJYwNqy9ys3xBZN9FsGYair5KQev9s9vPEwKmGwdsO441wV+JtM1J0uhdQ7B0ZzaT0paZVoGaH6iBuzn8/jxYkWncydzmRPeOhJt6rgPoQDcT4Dl03EvAqnpw5niYlOyjIk+1THpHYaKmKiO+irlQAMaRY6N1ylk12hARkfmslA4d+zDmNs/aPT+xCJt1B63EtkEfYg24MKvteh/a9DOEYxqA60wcN1mxbAW7p81jzxyMrJepCbahmerV89UrfIkKUIQyXU0vygRbkDOl2VkFeX5iQaagQ9SxjgLJLs61a7vxcKiBXTXEhhjOvvjdnFGWOoQ8TM/TUwwSWgAVnvSpmOlH1qud/B7TvI1klJ0WPSfSirWnXkqKTv/Cqq+kkb0Tq8lsKsskNiYW7bzYskJhCDrnTtGw8LStvEpHZk8aC3oK4mlbrHluXm6jSMLyYQ9qzij0qxtuWOuyTTvGOhoY6hhSOjiSyTw/sT7gUbvZOwARk4tdKi9TBDDubG92L7CYsiZf5XkMPI1pC+55rhPmcT4POqZ1pIaGRdeVzeso55APDgxR1XNF3p8U5FlvYpTjZ9Pfr8vbGgCBcKpdJj/O7gjOqzWrAwjWrHnd+l5HZ4TXarO4buXZvqTviG8nQXkcbB0Um3cTpmPvPk5DYEKgcqBguDjr2YuNIxdafUYrfC0G9H1Pj/NMDJnDfnUy2LEYESiKbYc1cqCmCwU5nXkpnVl2nY/Nv7L/3+uTgEXiq6T3I76s89PjesQulT2bNM46wnpDBpOEnLJ5Bb2GJ178dOLZ8TC552cGBriKcaEA9TudjOfWNJ6XrnU4VozJpqbFLFJty1oJjmkfwvMAks9lBdGM03GFd0+2og7GQUEwidHojWbthGJxFzMpBCaIP3JenyHDYbyYTuLjlqZzg80U1lzIGrdkG4GRsD5IkNt8KLLNZC/ys+rVE9YIU+E+hHU613JESs249XoevZUtKbO2iQp8VXcPKM/7yZdxXZ6fWWZEXL3xHGPEVxuDh3kVK7RVkkRfHDdA8Ku8TmM6q+tpzPPWuIXZzbIGL9V4gN8yXUgCP87zDHwn41r3zvsIQnihfNJzea6EzX2skax6m0ZXSS5diGXBQzZokWankqKs1Tz7AEsJP85wFXMYt6fHauex09lmrYkiQ0SH6SZy5evsNJkqX1cnxWqHWk5Gto576s/TU1TaHjlJE1UpTQIlPFsadzcxm1K1s8G8uX0/mrVlP0EBmPS8ViICRzbgWaWtsUh8iivrcuu0GoXifhrAey8PzWIsMxom0cfnZ8bPJE5OZ3WYvEQrSJaGFXwSJLo18BMRR5SrkmnfSeW+VvT8zGptgIiZA0BFdSasLBi/GVYT9aI3rmtcl3UlMfoZMd9l+wxefMLwgY2Oi47gMmf41mPOnsWWGbeSRz2AmCa6D/mQ0pbuSA/yF+Z/fUvLDJz3CCbzjOfNO65BwABO7qfKm/J520mwgcck6roTOQ+yfrKdL18dqAISV+FyhhwmAaxmAq+ybQyoTWNpEdQCwdjTUlZ+0ENNXP86RvqyDCxXkpxNxS8774udV7zRdfeIiv2qcKQkqDG32JFIlsMhhhrN89Y4sIMHn4eyCz/tiy0nzsBEhtArELpF7GcKTdlFjqGOQTf82Tfv6wCSp4bsPDMBJqBnaUD4gc6oVl9NG6ofSskyD0cCctBhGQ0b1PP+pUQaNXzTfdlU2Hy2OokwhzXcM78CHfKwUUfoJjekqeIRf/K4JzRnNcWBOpH6cAvDoXbY1XO6QvNx0sDimpQceB38IqnOpf1Kvfq65Xth9iUfWDvQTNQlp6+mCqReIcrUrUWM/EoYSvQgKqIZ85E+bx9zOOb5KGFbExK+LjaZpsLaCMl9mRg60uA6AnLewQfhQy74V4u0L/Q6fIdhpojLJ8xFHEuYr6Y5uyEH5QMQE7Kw2imIzenYjGMIF7oO6/NLpsgaiq+lTjjFsU2W111zDoCJ97xdFaqIUGYf67Co0nNLSD7PGZE49KRHfHZ8glnEYcfR1hWDie52YJ5XIvxGOcqRlbAf+DOc5QlpdhZ5JFmjALx3WYM/5vC20q7Sgse+zGJ1LMUdZDzFs6CJ/LrA/fpl4MhJV6v3xwa0WJ95n90qVhRX4yhd+0IMXfHimdvyPnTR6fA8CvuTrT0lREoUu81yEkNGC5nOMIxDwGhnVwUpuaPF5YQXoCrr855zObCwIlQtGxvW5Qxl3kr1W/OcXLPOB0XrxrSh08b71fjud9mUf8dY4T8P77i9kCu2+/Ov/pcK8Lib9RsnVzWq178VYvTuqoK6ygl0QPY68pPXxHZmY0TMWrk3ZczmjytQZy3+dKufi31+x1rKcT6V246oha6YbiwksjvsD537pnqUlpyAS9s2Fkpr+pWQ/HVfNSRmrEmET2uyRE9xG3qbxwycRoE+Go4D+C8Am7WigkBbFWLPb9lRLexcrhx8TTFr6yG2EYOUtYz6s1cyC7QuhcrhABAcsB2Uep4S4sjZPi2UdJBZxra8AyhMA20xkDJMBk8tz7kLY0PGAx/i52H9E2um8GwqHorr0dBozjapyQ/H1QzN1c0PMs7ThgY7gWUOaSfUjs+DEQUJ2fmytIIa3w+H1pNeAQ9qsp76paggKge+tgwVnQQX1f8Ndx6uk3kECbtZuYVwXY7unGF2ekWHEzhuYaZ6MZw1LTZvHTTKv8HlT6SN5NBi6KQdoCgpM6sjU7iUH9r6KZZjKsBoImu1rzrs+tP0v1S48f2cGeBpbyECiwnskIk3wp1BF2iRU+loYRS296nhmmsp2Ibnz5nDmHjcZxmsF8c6WOTWJoMblmUfmUSpn2YBINEnOSKAPQ9G/WZiTwXzfTmWj8L+/E//hNH7/38b3jH6+2QF399VtKenFiDX0oDdZo7jiow5/F5PQMKrDtSKziWIxMd9cbx/lOHD5F4C9fWNU8TZIwUaw9A4wETxcWHrgjOaE5gw8dlb7tqAgKxXAvhk9j4MFE0gId+HIj+9CCAjfXt5qJ7mflVLItFtQbCDThIfDXYM4xNb6DbxqmasFiqO8bpuNmn+6H8CjvbeW+gVE6CXf+sg+R55sIdKOhMLF+vVjEySPcjesjWNxiXEGFkF8D0ynuqI9Dx8VH4g6D2jlIO5cYweCFJdJOuolQVhjNJKrIONo6KwExj8KkSf0zlM4nD+WHM8kF/D9uxQYweO5Z13ejc90H1fbdKZu6wonrzc9LjMTs44xsW6LVmDfm4h/LMGH0a3N8wfaX3GnKK5Y4tBndF80a91lMGn1W1SJJsOYqx182nb4cdjuTLJPyzw7VoroBVXt+RHuv0sEU97nEk2S3HGr8esC/OpxLpUx5sQhx1HAoJrlOIsV82En7NCV3z0PSX39kbQyyOVM8yVLJX7WdGyU/AO5K6Iy+Wy8p5l4ClRLNc6+K4BClcTf1o7Zj/zOV4pffubAQf3eLYprJTH5diUi9Rr8AvxUKvpk5gcbW7ri41ES93MNNkwWP5Rm/HqM3Vpt5dXxOHHQ227r9wdcwWOXj3/Rj+0ia/blknUo9yWnhkb4N3ZA6C4+H3/UDj4PVcKLANAlqNHkh6GhTDQAvXAo15W2jcxwQLtHgyfp3MS1DSNDlb5EUBV8cF+hLOhN3LHcXLVQMeP5IWHw9rQ6ebtxLo9r7ulyQD9UsTGYUsi5z0tR0PwqrXqgA0fXXGemNbV4THowAMhQ3KJAEIhtjATzvUoHsjm1VKLVK00tsvByuLlpxW+05c3+IU+kucjgaEzcCPKLU6UKp1L87HvGwEV75u0mo8Zq1PD9ot8Qu0zmRS/vOdK8Stz7/WhrBGtzjkfztmDqO4V3mqY84L64JDXsfTJRoPPI1sgHmlM4/jTCDG+6j9eiTCvoOsfmRVyQxI9MZeliAkpMY70UIrxZNZyHPU4tVsyXolft1kdQpb6MdS9mMSNgx+5oYc8iT6U16cbTBUqrqhfo6G1jS22guW0F2BqaGplE3pWV4TDRxNI/N7e+savqqeUPrK3AkieVdIDOdWGjbRZSOml2IJEqohVqcVUCr9jw5I2ya/ufx9jsfuNE8UI7PDlkaaCwa+Tn4UaHZo61iOMu8fFIXFSExWbznnsGxiiTivuJF2s4OdY/OfF7g288esjzfew8DPGK+suB7vfE2/hfSzlxFH1ne0R4XOqlgBo4MxGTbL99PvvpeLgFVLySNmKKvox4siAu67JlTBJVhjZ5jFqQyIFWZVAKzA21Y3XTW1rNx9+/72SxA0M8Er8fcCXrBTlZQURV7qaPUp692zHFS+H9utuFrsiKzxlUg2eKoCp6cMZowucrmY1FJD+kexKQaUOAtH9jCduqpvBlVPZgIalYdn7PhMr0yJOwQB0dzXVnyTtI+Px7QUh8lAyLN2XOpOmGsZuGZmvJKQ9J1IOXZYTQIKuerV2IjiraQyNIP2s479QT9fBgpM0lSNDUgYAmtdxA9sAp1/HDV81/cjcc0QbXox/dqjOchoazA0rEzt2egJfIcPg6q6vkrj70eD1SZrRVVcKFHL65fjvJ46AHIhdV/4PeC3TPTPDzHPua2JqQFwuRAnv69WKiYO/5y13fzie3FEdXfCH42d3X4IpYZdUfSTtFl9VYtOCBicWeG1zosfSxn7aZQE6SNmpLZ/nzSlCjeZm3Pmn579nIOJ7VSTySPocIOG6qMjrWVzMizQT0LPFzxHtmEghJi6mhbXkOAP61HxZ27O+hIUD5nMuc4J32QoD6NC0EDFuKI7pAB9Whpzi7g3vtVluxEc33Lf37G9EEXuBaT3iIokeT6xVmUEYbrrkrrVmTJalylNk2sdp4wBJPXs6GK6LGD+m9V719PYKJO32EOjyilExREbLF3EUTbFNzm0lluvYOIFS4SHkfasRXzetiX8k+OCf1VyvIjfgUB6pmXmkyJVjfG1XbZudYucp9iUDVVN+2xrZgKUN47i2pvXUZP2gny/8Xl6dw+w4fUAApW1e6Th4kmeQi0ucyDwTHY3AYPp2jFaCxm5EdGTxwUwr9dMbv3dXfyGUXdUY//ZQbYpIgOQZrszyxU+kprCP03l27KdNDsMY6uZoIr5ups5mMh9i9b057f0A6O2hndVCKKfmfh2OgpojgaYD7EG3Sqezbp3pFU0r2yIKAvhO8h/Fur9OZxoiLptpVxVopQSrFiMourEioPIG1q1E8L5tNZhVGwJFIgwfAuhuFa+IEHSN90hdJ9wIMfwwpro8cJgimvS0qM0PPYIwqMs2L4AVQoxBNmZ7+KAz/D0ED3w+iJKHNrHhxm0NhAGj4xlrlRy72qWbtm2CQfWaLSdumZXJxzHNaagfbv+dYYAOerv61P7toVTY1lOmPISrn3oTMy5kwaIeEtg034eDj20/zgFs8gpbRs59nCzAZN4TENHb1TzukdYqpde+xItccAYkwp7Utiwd5WQphJbZuHkTlAJ8uWOnSK/iw++/3OPG+FWD/EYfcVsjnuN8NRGufm2iuLXhqQNlV3lfj3UajGt5wCTrtFuaRm8/qj8TjK5DM1gx/vr2tw5w73ARF62OQbdSqKSTHuEbDwfJ6AARDryMDuXcWope2tH4YvhmPnzxe3g8BVUMgPGA1NJaYgvrU5jqQu2r28+GRy4GIWolRxe2XYsIooH2lS67+ugXh9/bMQJtegU6TR6pAEqjadMRccjjmZO2wJrSmYHA46xl0XaqMzBQxcehO+Du7KM98hNu308hjrIjL4vcezOlgxKRZQ0giGYdmZy0UerqbMlEdrH44j71/r2kAuUIxPjrIyWdokS1KDC0ODsDHgX2mhHhbFKNUSplGuZmn7leCJctugFA+el5GbtbX8u2haxJyDksHegzZzYCm7fsTGQG4wQzB8qYuk16mp51+6sQSA0UL0DKZOe0SPi2JYakdG9j2VZJ1o0s8zKNuOvVOcmfnpYS9NzOIRUVM5PsZMouTfAJnKV388CmGS14nqnHfpx2c56VfkzrvWvhDV+lK/EjPaYGfdqQZ7N6OsrCYylnmEdO3XUVc9Q2zEM7qk553k4OuEw/3+CXzxYsLuFMDYfqXNiGFbNB99VN+dxSwjOaY2u2mWqOaVj4dJSP1Eb8s1AmAWu8XTVLHiC6KvETZAIlYI7ripbVujjqItliNt9oAYVVDFq1wd5PKNLywd/xe98HzoHx3h6RkNssq3UzGy02u1zp7LRMaV0ysX0/xm2Ye7QMNtrm0Upjih/VkDG+90e6uj/R14eGOty+0yOFAyQxMDO3XsG0+qTyyh/2xVKALS4n1JU1FDwNr/KTztwNA13ByOSh1WLAAQmTuzUj+FvSQCA3q4apwl4DXrWa+x0+zGcWczxY25aP1cL3KhE38nrXdY8QGtBsDFO9zSIddaaGgi5FdMI8gwoa6ZJPDjY50QgkfutBfpa3w/x+mHZ16AT2hB/hubMeeFA7fDPexOFnnY0GJoGC8fAECsbZGd88gc0+VbON44eI/Lril+jqH2CQI4r0UG3KcS30bJGac553M2a0pEKUHScZt2Z8mD9c/3vtC0zYK1DCR+pRODnNs4pAd7UeD9yWeHSklmkzPdtQp5IG0xrp40JlZMrl5WnFbxBWfp3Msp0bYMdYpqN2tti9zqMxAScylnKc1AwVNb/NyvGPse4VAm+Mg2k8pPgZxYeeU57mLO0cjisaHQ8+DUv3uI7tQFObxKqnTpWraUfswwgpfq83h+7l6B8pmdPXWqJocRxYy4auqbudcnumGaFjTXtDaD1Pua/gnGd5KhQ/Dgl/LtcrJYjiR8o5Tkj6ErVZ9JhZ2gdFD9X307gTBMjY1glH7LuPrYIgH6oje3v6UDxsR12XpEEktKk21QGnFiCdHtyIAtpbcwR5QnyCh9l3IvLngSS7U8JXzC9tx+lDamEdqe/kancOzHAHGS41CKDrNGXTa8X1AAPkG8xZMzXPeP3onH3vs3NV2rpf2D2g7Kw9a51SRS5qC3sYEbxQt3ogH8CppmMcmjLMU46HIbQs1i6f9sd6L6vEQDvtotTVgWCTi6vrFDPKM2h8tqPU2HGv/LnvPbkpfkr+9/thgAz2+hADnUGOqg1Ne2NhmGJlJaHJHFWldV5HoVqj6TyNPBGCpTzazD/n9d56DIGx36+dHnCSQvnGL76rwiLEPs7ELyGJQIwxoxrxhvJg53zV0YY3atRnq9ivv8MoTAE9cHVSUePJp5p98JkvlTpOV9APoXi37TVJ64bNpLp/Hi/8LCB2Q++nDH97rIyjtyWijZSwUrxOOXY6lVCyY00CVvJ1ZVg6dSxYtmmt4nxWH5NqTr7Ng132sucqNyy5O8W88OOMU3EjwZl2C/qf8rELiT76nIPzv5fzwC+vb7cH3l8Kga/yalmp+zgMelJomZgnfstor1E1MRxD6QzbLe++nsp8nIlfNajua0UQe2hOGTdG8yIHrBNZr57cwprgwglUcyj7NEZrVZk7cFBpEwVuPzzt+cFTjWEF9jdYqTcXk1jqsZ0q8E0DAgKr9tuSosPr6I6sRCcfd1v8ZxklAt74oZKDJm8i2TKK4o2jSc9HBxpDWllAM1BljnWddt3klSScvUyr/nT89/ZcrwxM8KFrd2CTbUtzC6ipgEMZQiRkVhwU/3KMfTy9B8Y52r3IRYwIn2r98PvsvcYLwCAQwkd6xFkC/thMoH+ws/mwaUnkOBfap9F6cI90MrLPO19JYTmd/PhU/K/385nb28VzHzljHVWjw2oJ29uZ2TIKuyCRWx2GXemFx8MNl4Js9SqjIA3G6JNivL1HY4C/envohr/RrdVj4blPtmkrBZtKHcSis27TFTDQS2NLS2Evimo0+JiedvvEDM4kjoDi9ghmeByTsaGnTiq5UjFVPrxubC6nzuOuFqE+Txfe+xK9UHTn1Y+c58ZpGssqTNu2ZmHzJKYdWw+5jKAW2jFntxDQXR6P6xDZen6EfjxxJF5qsSAOI9/MsubVlXUkCp2p8LW7wYQmFta9BdaYCa1F7kf88Pv3cyewv9vV+PmhU0IuhAQHSLXibOdLEh7mRgUSDcnr4tFKee5l80Dmh3ScYt0+HeTL+3+vb+Qq7fmAMyaiWzEg5csB28SeCzGK6LbvckumzIuXEW+gYc1kzW6O8olOXz8TL0YM2FRe1mERkaoJ6IQ9dEiESjG0sJjlNP1wBlyIPfK4LJ9nGe+dODi+boIeAcLrlIltC+qLTHY+qzdU8V76qJksnq3oINuMp0WDDBfnqtrwwT6/fPweae2jNFxRrOwOakSqZV0G4T0P6xZ9Gg9Rzbi7kykyj5JO6yfFuNf/e4Ud+Aaa/4GxTu63LWA5oh1IRerGTGUMFYt9wtZSdDVxO3MkYWni6vjsP5rR4p8tkDgF6oT5Ix3iva/TvASSrd2W84pdNdwAIVMW3DBbZNyDrio7F4xTwR17WJ9WxziSJuVhchVtoiguAiBd812qGEWnoYoizb46o9JQSQLy9IEa+J06wYJdVO2RcCe5aeRwdcUOiXW99+WgaqsYrMLMi+vE1pXwdvVDyltt6yk+Pf+9VO4rAgMBFH5guUwIJs8KL3gfC/Y7CCK6Z42URKiawpk6MZ3ium+7KweQmyF+uv6vRi/MFy+3QJWwXHEFeBqbOqc1p+PIk1tnPmSulvNqD96GRlr76L+I+Xv4KnoFVwDr9cByzXEG3BOKT071lBtZxGAM6hiWphRW9KaHKyUiHF2PfFKfJRJ+dg8E0MDACR+iNGkjSG/zurTZA6Z3qUBB5nUG6kdOuk+IH7ywcV8XJ0kCdOQfl+9fVv3H1mY3OOuOs8Aea3ELhtoTVwmsCG20lFOd+5zG6vdRuvTZEA6U+M+Wei9vL4/0wRiBvRxrw2UKxewx6WgdOcb5sMwtE6hkQevA1XVdDTJsRlF8nvZ/9Zb/ilcY9kJXbpdYRysEVmfrBswuXv1nmYKXGDuDF0lSYQf7pNTXNdM1ErA1AmD1gAAahgM8ZKbDCH91jmr36aTd2arjhOrR7JGA1S+MLYD7yGj8sbW+fMvfWPIJcK+d06Un02kbscEvh+5BHFMns+clxRytNpxXSbfP4/73A8lrV9FHWh/ZXq62s8LKjNWOK7dA1BwBnkFmu61pGlibTBsIeP6wbKv56NeO2b1E7g00CX19JMykn2cgTiDMZKtT5jQcO9u1CQfKuKO5p8oRCEe/uG3t22HR/uScfKiD0WxiRwhq7EH2uO1rr+fOU/HzWa7iXVVLYWYD5h+Y+QyBu90xkF1BSA8d9A/5tIfiIsYAk8FKF7l1pxw8QZ7zkMhsSgXJt3c/ecBD0X6dYdxNHXEwvzf8iMcatyuS2e7rmHlr3o4jImBp4BqXmZ3unOxenQBI5IblRRGj5bPTkuDwmB9o780Fzga+blUxJYk7qgUpFOdtnraQ8mqbtJGYzJ9cq5mca7+MechAdMXq1AZqCxwm2s6k6y5DW7hfF1/j7mlup/24bHo/XwWh9Yo4uPwHiOe0SH20TcC64GWalg70s5EhDJOM8zjs01bsdQQfDoycbySz+VPp34d6fbm9EfYIayrCXoUW5CnOkc0hyiQIKRHjHZXeDmrWmA6bN74Jceydaf1xFEnwXZSwqxkmfqgrCuuJRb4GL6l3eYggSnfr0LnoafcrY+A60NGGYQ1iFkk19eEZvxxKwMcN1M3VtdpnfBzjGTfmSuaD01dvHpDCXeOwUJ3ZUOZk474+y2NO2cMaEHILkhxsQnXm02ZWi8AYellnSVo4pPLg0w4DW13J3/j7v5X58JVktmfyG36muv1KePv3z3D42WP1BgzvlXH0CN/qaiOxzA4ZQMoEQuNUIELBeI82V4G9Htxc+8JB0fhVdfJ5TwXS8wI22JUU3R7piNeHgAfBR8zAhicGqCL9rJ3kXYjxKLvj2tYxmbQVtcw6kY9GEoBkFwS8XpEV9OURRQ3EfTl9QuDOTr64oZY9ndPR1EqJxmM0pgMvCoJvqwJoc23+qTz5+802JvfjHfIAroGbL8cxxHMZGZ00DZPK0iee1oEpNGaWEwNjXpsyczxQr+4nN+b4nv/E366W9S+PHGDCEhAKqkdIPSYxtYEPbR2EBaKn8HksM1Yl0iwCW8q4q3NIP+kqe3nvbHm7+B9+BK3TMAQt0cFTQ7T7bVxPvMZDWerECNuNZr4Pc1rRHhEa1jaan2yBvV8cvVD+QjFljxDjNVRq+JhIO/doOkdtGQeqVzIiDf9Aoxz6ZJTVs9DlOuD8iaAU3bsH3UAFUlitB5hJbZwJKc2Eu1EynrGmLFePsgETjxINyIlAMNvySK/rMjX9lGcMoyvui9/ebheGPuBYBTm2UfDYyb6ljV+ncGeUsi/RV37aqxElXQmOsGiLMIaQHX/O6tIWNwRrdcOP3HmoZXBTSQFMb2FTWxAjKZ1MGuA+eUGnLRQEDQ0m6UOkJNNHB6vrUuVCUMJf0HVm/8CsFm7AZ47NLbFr7bqG/YI0EnRMwIp2JBnfN2oUqN1xW7P4qOZ89Wm71ur1Bb/yh9rOXDfIyi15mJVBdiAcw1bLRCogr3TjQa5RrWxcNYl5GCk43PT5Au85NuT17ZU/cu02s2aknCto5+R2hmIcRpurzN6NRYFlh1WuVSFZfMQTGulHY3d4f3e+gBADc38k/gDITvf0aHVfxnryU08JoHoo58zCtA9LXMi6alY1O9teJjSU8OSkhhGdJCLPTaIzN7CdLsy1sz3p1YM0AR2bp2COWFWXUwhW//TglPL3TjoIgSu/PdK7iu1jl3QaxmOTexoOSuvWkDSYxQ7znXXZql4MI6fPHgtn5580nJJ7y5lXeHmUo0eaOXg5zxv3o+7FuYOPw5Z6TX5FeJCk49jzXIJFEzcmBmrJsvxkdvT95O1GXzl4xkcaFJZzSls6seJHiuewjHo6c6rKUG5qNEJ4zUgGnOjZYbmACmYfQ92zkW+3q73N3yy2dj+uN8NRI14P2ZrYh23km7rivmioTGAKey0lw3eYXBzwiOp6/PT37H1a9+4RlBH696dAX+gV+zN9/9+Wu/9voj9PdD2pa4vDtoR5unpo2E5CdyAVcZ5AYAFKn82R5USlAMmuqRN9flaOer+qw+ztavT6SJzOjGk93CwYl/tcKBjzqT1ndgOFfPQeNo2nfmplzaC54OQcPiumfbkLNoAKaH27gMg6wZh28Kp2IxUFfuwbCh5tXu26JnkMYic5B/VZgwjfLxWuBmj0Rh/xCsSHPA/LbDiTLPoNIbOwNbcu2cQFzE7MZ4xu9IfUpPEDvNTnvL5SBPG+VfKgL+Fo7LnxtrBKRktWz1Y9SHXq5Pi0pJ3sbDPOIbxZ9ase1leqO97BJp7zADw4zs4Fx7g1+5FB23epeI1LGzY0g4f3bLe1CTcG/5GU/bWk/ftBkDh09esQxLGgJQ5xOmGjRY2O8yhy2K/U9tiFO+U8LesxJqqfXi8twbkVN8wSXMnSh0ONouQ1D1dt3ebJqMp2DiyvWyMe2G3Vn8VKvpLYfs/N4fWsG56EjXTNMs3GYJrLNrUr30FHO4wTj5mwFfZrZjtZf9VP/WrzHT5mWimY8jmSK1bsbN6MPNVaRhFXNYGoOcdBTONVXiJ7X34Vkfzy9iroGEc7eqZlz0icHrUVzTnvOYjSwafW65Q8Hictx6j4hNRn1YMv1YV9P+kHXk9YyPaK4B6aVyi6zK+e8o4wPslxDklsfvNr3taLS89Pm2FpfGxUejNsw5lza2WTyAduWCfcX6VzCvdFzVvOmO2bS+Gztt2XKnDcGd52OFIM97mPSQJrHBaBFTWMBTqAc0GtaBzLdNZdBfCweVg+5/XVJvMVWP6QFi7ywjYcbOLz6kzrLMXVTdal/aAKoR75yft+UU/5rMnHUkVJdA19msAcsIJNdKyNjDLtNPgByNYMu0+EBZRTnJKtv1DjCwWVrqEcHqkHWVlxEXFbzDSTfSbpEGOuSseFgULcLdClHte824XE82ngRe5oB5h2XsbdmtrwKvdsj76cB13X2bYVr6WbAg5uL3YeSiVPW+GoRRNrhG07GnykwYs0LErv/qrRpiK32OddtUBa1MTjQZ+/AOorNe3uYS1zjRZAIRRCTqrYOhflWQV+d5ZWxMgcoL0axjyfV+19O4X92eUKkrrFIxadRkr4GPx+rDvs7X0YXRyU6wKIwbov2F9xrWWR6dmhmjyvACfWJzzpddh3jGYW1djyOW9TPMNg8BJYWr3d53FXk9uf3lt7KQdqCiQoqkPyQ9/aOYZMwcbnHeWenBy5sIqoOI8VtfaHCqZfxd3jqEGScix82PjAy7hQrPZ5M2yrjmqqi9h3BOJz5IuuR8Xos1z7e0jB1cYQXM0jx/AlbHHEVpbCt3wqtJhl9FwCIRzawtWO4B2WrTQqUjORnf6zZs/X57XsGbUjm2Isyv6oXgMTbGzklYo2IBz9LuI+rOHsOgLdkh+3nk/4k6s+2Nz3loecwtjVBv92jlvIQi3LtIbEa8iHZEAArN72QOzzqMECV7jGAJwWWabNpt0WTMTeTiAcFmKAiV5X+dOctaQKI/1cyer7+WL1V93LkyJQtFFbuyUGUs1uy7yh8bSLDcxxEMR6BHXcJzfVp+d19Dhd0VRGos7B55/lINLIugavcdllm9mJ8dLXw6kNr1sIn8X1v9Sc4x5UsPYYGkhs67sGpYCK2ZsTm8SIZZox6mlqyz02qg26++L502jIpm2eMahOv8J7ywLJaVeKaQeDgKretrmx5DrosJkKkemvzutfp9dh2FXaQzrJMM5YYo40mczujhyXgUdSSC8cOOEo4xV14NOvJqtfqpl3P2QkCcig41EsnBemFie46/zyJZKHCLth4ZZjkoYAQFKGZfjw/2/3bIwXcpGaKx75gUOypOY+zClOQa3iBAU5n+swF+J38Ft42h2XmIWRKEo9wjSYX7bxlYpYd9sw5zKrZR0QuOAtsr3B/1LKqsEFu5M7K/YA3OpkSJDdhJMNT8sGJj3XLc+W4dGiaFZXKks8MXFOCFiGKKGJCPyALzNhA0vD08SGwSLZgc8mgk/uHu3jOle+9W1U4M6UGNR8LpHlmFzb8ozE/qnyvqzKqy59AvGaLR3NFKQh8OqIOSNxrkujultW0ClioMYO05btZ+2+r7vK7ZCTFUZT0U9CehuO3dWrlh89YhmZoBMKvcp91KHte+Xoo57UE/OK3iTmaR2tJLFNh9VrJpzOQpoRk3GaQuPO8HD4Ol91SOyv+nZfdl+mOLyAyuG5AqC3PUdXT3Q2tCA5azv2dJg9142qNfVDec7U0/NaBcc0mTiVVeyOCpczq3XcTFgPpsY0kau56hUf1UBPHGgz9On1Ihm0iEPnMFVfvcqeOZAj4kjA27htQlGCV3r2vZaNg9OGVfyEjfebOPZ65Wawh1IJvbZr6zNZd7KfBIR5Unvkfg2UCt4OFjSezYzGQwQ8VnN80o0vFe+/2zwwoOXkFHtDhDx82xvIypKW0TaHgxFsXukQgnNAeVSbTPqUQ1+WebU7EteRK6baWDXdSnXIHLJ7HVDSDWA/REWipPNUSQOnmp6VXlPqC2Y4Vnmc1mdfQaADjcMtYSd9cAF7HQVQjXzEPXHm2vwsQl23ojITKYE+LanwpS9ebSewtrpU1N2IN0Y2xEtJRHYNLBE/7ZQxRsgjjVh3O8IjuMpRRbAKewxkXfd92YwCebxnL3dU4i61fdoyeB5Z3PY5enJoturNkaT0IsjGQfDxqKUaZpCxeQ0BqICef/Vj/Opqgcf1doEXNrJZWAM6zPHJ19Usyw5L2FZq2HmOxbRDkYMCjqWnASo60WvL67JcDU1VlesCqgXbcelMyyP1smR39CRRTWs4llUtT3MNP+l97VsveCaLjiwuYeh7YfrwQdDT6pEcmeEhBQuiohMzPX28toEFuplMIxqKbvOcds478fEswyDdOUeyo0PieAJeXOlVPtenrTDhmYM4Pu0hxsXIPVVc+TitM92zxZmAgU4GMTa3YSuraWF2T1PDfVlW3WRc1ICHhemeloFod92LnbPYrSHjMiqnjuQ0DQkP5LlGnXfftTADtogIUhOtFWF8UgLszTmt3R5QRTSPOGVQfLKGAQPdf/qIMkhJADXYaaXe/bKvufgyE1PDcQ6HOzYr1mm03fG1tG2eCM/PmobuYZwkPmEji9EMQ+Ylgln3pOjuwuS3AfR/AFnbfTfnSRf+XGPE+zlUdk0JfKpq1nHdsZhUl9rzIPIKVBCrY99qop0LIApsnlp/3gyr4nUbMc4b6lrOkroGtDRODBjp6PY82s1nbfs5TkxvxoU/HK991f17b/HVOzgfy1ZmYIDJtjCpKEpnsGDTmjZTLKkT/Nt45R/w55oXvye3zHVDRhC3jjsfRQL2RuKkp0y1m5Tkg0LSjwacNYBx6DF9tsj6sqLctijEInFQ42Y7p1KPCp85pPVqArMHQOPIczyIChNpnST0qxvGV9pNv88LqNmRFHGlCOJDjH2oW0FxUKZcvQGsS2fwbD4KF2OKGh9P22E5RpCTjRWxpxPvqnaJJjyFMu8CpHrWzp9DC4Tu8BQcTb19nnq9Z8PdEGWE0UeiLo5BLVN1/EiiNqEBl/o0zkEBKUyhAiWdrHe7HaeAej5wJ+OvjkRfPW3wdZkG+B4NhVW1o2MJs2o4bWfjZAYBMY2g0DHXcydDPMP06+Dwy/Ra+Gn0jYgyLpheV0/EprIewiurmj+jUMG0dB5el3UZB5j69CxEJXrSMZ1yULvYNilb4nuWnGDH7EkHJibmB2SPtDWCzaH02p/2KEaeNnpQqqllzFU6spDLYKg7D2G50Zu1RW+NsjRnYMN2JvRpAhDbcOqGxJiPdUNbVLH6QWsSYDDXx2UD1wkvszonQli79yZ/zuurBwAeVAPQzry5qhgtCrjLOPgm50nsHefTAXHiW0z7ClLTh5Pr/el56Sm5aQuSLhqs8ABEstJFfJrk7DDr7LYYpTioNKgToS0e9dMQxbPmjktGyAFbGk1iBVc1h0oHEA4SVLqaHEy4gksW9VCxzPhZM8zVVSPsCCpymIBP1GXF1VKrHeEaLTOyDfx/97P1R076DLn9Zlr/Y8IvHm2h8P+D+AuE7y/kCjIm6JE4w3UFDYA5ccd4lmVmJcRzn+ZaEDe0UCDqrYdu+baLPtfdyM+GMV8nelKUeUAyNubtlTPMtr7uC7EEhUVcuUzjvLZFjHPZR72D9v9lvl8/OLDLPC4BNsp6KK4LXp2J1ZVtbnZwwh2tm3iEZTh4iGsDWcefNV92NGrs3s0QD1t6jH7wwBXieB51HTptQPoLbF2xDmVomqrzeV6uIo9od4SB0nT0LLDxNrqttg7zZGEaM6lhOzxiJ7JadzZ+kpSvLxcGPa3ydJX/2eWiLT9JBJJ6hbSVIFYG4lBivk4n4FC1WZBCnkbR2obuW1WelLYcQK8CLfks8YwDIgVHZXjceDG7sQ7Iplv68LQz1wcKIszDSSqr4PCqd4jToss4K3tar6d54u1YUEHensPI5fH0ep3+kMskzoBmLL3rXivax5SXCZ9D1XrZ6RhXdrVUCNzno3rxrBlaIuWySV8FVVexr72dXuYz4zCfUtOrxYovafPUedrdOJa0Pz0tWay0p8JZ4Igcui7sRwCq4Wq6A+QSKRpWXMDTIqQGveUqx98s1/8AxP7LLIB/HbP/+NX/EzMHbm/3YgZvV5W/qwbFA9B9JD5hlWgzcYjcLZUK4cm2kX7allDDRx0cx9qpiIfxSr+6hNjtB3t7uwHzYOzK26CPLDf4XX2q+cShuasz4Bg6tikW2gaB6UAGRklPqz7yEHZgxJS9n3+9XUGl/A1+egULe+TKl6z83FeWBI2snqGMYiRhmayIZzNepRZZrl1FdCzYbGUbUrzP6SoszemV3f3GHgrlb1XL3atFE72LnY2EObFEoKfG0310gNjN9XDlzh9CtyGMJ3sfiNNXfruSLoDRk9cH4KY55BYxCUThYTfSppzZZiKKNqw6i9Nu2G9oipLNjLsueHvXKfyN3gsyUsZuL7dHfPnRC1JpOJgGROmsDkGYsJeRUnATBxrOYZuwaLLPK23FE4zfMyEYfpfLr8AYrlyoB04Omz6KBaV4Eg5aSIeNDgvBS5Z7Bv3Dfdmn6zoxz24ZE6H5Z8Q7oTd2o1fJCQAbdHukHmOoaEeGDWiaNgkCNtbIDQ6gW4aerSYlrZf8s2JDa5qaLu2dHBL2AlryKjnxBhD6Qh94f4iIFkHcWyRVG70sfhEtcxhgwWJfJVoS2sop2LYnucsB+NH7UBxfx6EXn3+liD9SUxWIydirsj3gBbZpLXZfxnBumcXcOd2ByMOGpWO1lupkl/CzaSS+anVhGApYEGjlR3LH15wHd2xzkNsgx6HuOtFg3YiZmdYtuv3oDVyGa9kjsy9t/NnU/Kreek2L4ivB+vUh3YUqZ9WPXuE65r2yPYGD4PuW+qSTkxP3aZ0JaAcj8oB2WK33oTC/FwjhN5D+L49Ub2VbKULE1PHu+j4jegzLrIazCxtGUP++8VHW65+HoLFU9Gc5Jgz8+MovAjS62MkjdS2GRMwuhdvxkPFWJ8HGeZrWhWPqVGXH6E1N04IavOHhAIn7c6VeMbvyxl9v8AO/PVTqOfZ8KjHNbU2zHMmOzXC4lYSsu15FbQmvB/D16NYx8RILSj+Heveq9/pSV5mkB/iWXExToxsGPuQc5okYOg/4jBpISjKV+rgPvI19uOisIWodfw7F7smgGLg4gNMjhc7GXXK5ZB+9zv44Vw3kH1wgGIt2WZoq7MC6Dobt26HmYUnkndoBoN/zcDDC7HKMD5CthS8rZdIW8FA2VnQKe8xD7+XkZMaTAzLLt3K0pa8mx+WI9WOke4zBK2GMP1QVZO8M6cN1ddSmkes2nuBdmQSvtF91QbFOCVM9neRK9TAsmPd7LgRIcW1fenulDNjWA/ZHqnHgoZbNrnlcNW5F8hEkx1DngRDBpXb+qsUX+WFNcaW2n6BEXyjA7O2GbhhW65HToGoS2eW0urn6alsJ54SHKzSDazLuZeeclc2C19c+Z7SY6Z1AAhLd64/cM8+ucoV/R05Hr4Ijv6jd51/8rWaGv6GC/8607vUHgBpwOaBHwIFgJR4ANuuoOJBAmS5XOXai6xLakRoILGz7ovE2aiFjwWEdfJz2ew129vbjyqu5yl/frrpRD6z22WW/WgnmZchCbJsZtBoPuvkJyP2wgNwKfrZOni3trPHozksg3xD78XLtfw6iBJTJIwfrETZgkhE823a22JEYjeqFnDjKsCAXnVmtNgm8hNVqUoe8V1eirz9gCPDg5PUqH/H6CFeYgRBUqxnK+7FjtgrcFMIyr2vHJ2MiYsGK1yhseqECl41dZ1bs9gMz2CmE8xdQxo9wOiAiwADOvJBpDKMG5zPY3RmslMmUjW7UZvKYp2mPQqRlC+mKnCLoBwGnc/VAw6+XVTxS0AZ35SpQt3nXu1XERdFG0WsY1UHxdXQq/cb57OFVctR4Xa67TPR6SS30ygm6snYfIT8DpTqg7YpsUCkb0/Lod4Qqg5Wbj3W/kqB4lMPaaYex8Miuwxl0+0HfKH0lr+x9To9YntZWVvBsp+BnVA1ctOFLkafR1dS+ik4JONqrSoU8JCG9X4gGhgd2cMM/LeKRs5IhlVEipKsYHTr4MZsjiBH2TnctVlCom1DWkn1MK79KN9fLcyMKm5ZdBQiAE7/CO3wg6sGZkZKYlzoOTHhFbEeD0stw6D6UnRhkjrii2mrYq17DMV1k5PYG3vSqEYVh49JLVzzA5Q4wXePnyW3zKPS0yjkdoVIHyETOufmC+77PmQqCrthsEy/Jh0BMXKLyKpVzg988Uu6S020VbGAmhaNpCZ7AM+8xzYZqDHqs7hvdDFsZO/LMdSuXgd9ef3DwNRwB577O7B65TZxEWTKQgNmsAJxhJOtFq1SHb3ko8GcEhKbNJYlhyXq56shfA/Efr/yqavh6b1JHH7rssCOs+kJaiOYYZs9jHE+w73Wx2p+Yeeo0Z9u2LqmP4PhoGd9XiYEDvd2A3FPAhkeS32MnRsWgOLzq1U5yZlkC0z/OIsHQhyLndVVeyzb7menKJ34BHr79uIrvM2A7YHuUPpT7XgdzBpQcqlj7EbzGBEYva8+qtDIUX7FYwx4mN5tOd2vvcfqwTOAfb69AEa6qKPgRaHVYWmeHcTXcnyMDGYaR9xOgkWVrU5xftd4o8pp7BMR/zOK6UrndfgB2Xx1WyMsbQfgRabQFmkHj2wPzAy/dLsAUwUIIcqDU/bbk/eoxuDHVFU3jeKB7/7Ebgbd3tbQCDfFK+SMXiPAOjmPA7dovadHKbxSrKfuOzDjN3XMm6nwisMBRoyxQ2evdA8KU2HVrThgF3fz6wOmm2YgxBbW9oVbAge8DqH0epFBagZy150Cc1b0vtCN6Ftbn+HOZGJgDKIhrUz20THIfHTBAtDoZJ7vpthYDWmtHTXdm9nWwOp4gnie1T9ME2lxdavntx1VS8IW/gQIDvvL292xL/c6+fhG49z//r8HfXn7cQPteyhTR16tO8O+sSulhW4HA6D8tsAx/Qn9Ku5vzf/7nP0z+X/7zP/9hVvCn26/fvU/wX/4zbKfd/If/+F/+H3991/9TxOnlT7d/+i//9M++rH8qScf0X2//8k//9Z92JwZtNqd0/OcMX6Xzf33/2n/59cnbFz55+/XJOuv2Vz43COf+NBY/5HnzH598X7ZtTz9E1v7H9dEfSo+iuPwv/wG+JMEH/8PPWfynf/o5zXtFF85e/wUsYGk/v+q//b//8ef4u45ryfrPHwE9+gg/P/1XnuJ6uOsZ7t3N0W8Gv77oL1/bw2P/fvq3+/Q/Jv5z2f/6EwybrzrmP2mnQSjnP+Vz/4t38fLA8+xxXtOPv/a9/soD/nxn/+mf3j9/34QYPf54f/nC/u4P+L4qDz2fXNcnjRc++UNdD/DX3sxXHiHB2H9t5z3yEPDZH2pe//R/+fx/z+mP7wAeD0zo5QtW8yf09Yf40rLcJ/rxSj6w+68+X9S5RP9Pf/0pf8Lse08g9kYYxr9XlX+Bs+QbZ3+Ls9dMGUiyfzic/Zj4N85+4+w3zv4lzr5XLL9uxvAr++1pzV/g7Os3zv4WZ4HPvd7efod0//vC7M95f6PsN8p+o+xfoOzPevyMX20n2W8D5/8CZW/sG2Z/C7M3eAPk5Y39w+Hsx8S/gfYbaL+B9s+B9gptuNfKpOjqEPYgzuLv49nf4+xVRxu9kH+849mPiX/j7DfOfuPsX+Asxfda6Tf2dqOvb/jBYwP2fT77e6Bl//oB5f++QMvIHy92v4H2G2i/gfYDaDFCV3u92w0zwNmXv2c58X9LHAb98yLk//5RGC/oZytvRAi9/Ta/50thGDCfP/M+7/P7x3A+30EY9+X/9j3fvufb93ycWt9+dmlG9Mb5y6On1v86x/9HBtnvCIxvkP0G2W+Q/TOQBSZ7EdnbC3u93ehvc62/FIDxjwyy//DhF98Q+w2x3xD7ZxDLyb2pHblRwl9uf5/oi39kjP2OvfhG2W+U/UbZPz8tIPhevvKGGSG/rWv6tdCLf2SQ/Q68+AbZb5D9Btk/A1l8L0j0Ql8ox/i3vT6+Fnbxjwyy30EX3yD7DbLfIPtnIMuv+qTXkezbK8Po9e8Yc/H6x4CL14erXvx5yfF//yri6Ge0BSdvb4SyB5OxP6n9638f6ffT47z+4wT5vX4HWbzeF/7b13z7mm9f89PXEIZu5CrfS24cod8Xdf5djMU3tL5D63doxTe0fkPrN7T+MUcF43urLUzp642+vj4Ira/f0Prn0PoPH1DxDazfwPoNrH+86eP3lj2vbwCsVzODr8ZTfCPrO7x8h1F8Y+s3tn5j6x+w9eVqW3mRVvzKyNtvu6n8NoriG1rfofU7eOIbWr+h9Rta/witVzOAe29gYB43hPiD11js+7D1L8D1O2jiG1y/wfUbXP8IrgjdruZ8LxxjdsNv7He9i/7yUAB9n7f+5akA+lcjX//3RdePiX+j6ze6fqPrn6HrjfGXqyM7xYghfvttR9K/jMCi32eufxmDRdn9p384dP2Y+De6fqPrN7r+Obq+3t6LBjOK3l4eLSYGTOUbXP8cXH+St3+8U9ePiX+D6ze4foPrX1BXejUYeqOUv/HbGyV/x3SKjwS29xbwP3+5/c20io8v/J/eDJ6/IPoeSsH52wOdcJFJjexXW111ctXyweUoxiMzOdq62Kldvb8jEiuurW4UVTNc49x+cEIxZ/SVvd3Ib8XDHwbKYcfVtsHgo+PoGy3HuPSSQxjXsxxD6Ghz21E7DhFlKfb1au5L+Q/yxl8pg0Fu+Pfl9//YktsqkdNSlMuj92dFkVbZvB103OWcTGZLCD2fPdQ6D3nC6PjZoJ3wF44YjHN7/W356T82e0Ze9R1mZGLNi5OxnZ1wz5BpG0LDNq9b60HrsXJ9mLRu92bPlP3gV6IlumGgzg8NNMOzTkMMEg2cjUshoRVUEXOHEmYqYU8o9p3NeZRDqAPGwV+d4MkP+kb4K+av6I2+vj3SznxjTPc4VcxdTbD12jjPOzcibiVM+yDnoY5C46DG5EvQ05jxe1dpTG5XX+RXShEiD0xplHu169oPTrD2VaFyLIyTXba1KVd88b7XdRCpTMlGEia6X03G8Y+3F/yKr/b2GD3WKHsuNqrhWCS2FJMlGM6EgnU7avRqmBGOPfB8HKvxKx1Fc21679D+wjBGnL++4Rf22/ykP7ZFTm1XzOjTObIPzYdjMywVGyQVNExlnqsyppYw6CBaoNGY94FurwRRegEapw91GUcjG+jiMCliK4oJ4vZtUdiPaEy2GzzXQnTsWmfEhWBDK+m9y/grA7sj+OV2I/yRVTIH7bVsaWLez6buEcDgdFlxnc9KAlDCrYm0S611IsPg2x2EwBxgfV5gw94opoz8lv3+cZVUtJVIio0hhlNj0yqmOCEKQzfTGM/zOjqstTy7qWEfuHjvXk045bfbK0L05Y3/ttfcH0aaZtm6Y4dnFpVJdJf5LMczKiUZq4J1SrAVZtlWTYTHaCTD+0jw0gjDry/sKqn2SJ9sPHuBxDHklU5eDsjZo+yxVDkFW1YAibFYZOLoG8nWHNiba04Y/wBreHkBYOWPzkkOdmNynQrgA9nXY3ZRD6c41DmSmHqkkeblJDUs1gTvmmUX5NGXH1f1IgSui+E39vuOqH8YqYuZ7tM2dZ82J23RJWWC3N6cJSKPzkkzEpb0ZCdsD4bsvfc3evmBLli9/iP0BVz2A53TA3OlsZZxk71K1Rtq6Yh+2AWZZUnMjyfqbq99Wrycj2zJe4t2cMT8ujDg+A3GfKDB/dTrJrj3dimboAvbz+hP3UfVzqGBN53ORsXY7T74nQyTi5G9j0QQfyUvCJCIvN1+27f7jz4wN9268MiM6+r4dKQ+azQc0xHjUnDn+yjMmna0Z4azGUS9t50HLHojN4JfASHfEOOP7FyxDGpdzbypCQlv19ozcBdf5kV0P5KxZ0Xizg5UUNlNWdMdjPiP2wWrry/0Bvvq9bd1rf7obrcRDC7BbqmaT9WGZYlJ7D0uOGct4zhG2aaRbrhMxZIDbeO9G/zV7AEzcE6Ev728/A+gcP8dF/tXCdzPr7u9pxTeOGf/cxgc+gEYc917sesEAbFHtooN68iMVCfjy2IBmS3Xbo9hUoOQlIbFHOnAk6SwiTgS58bzuz+ArX97ewO7om/st9drf0Q0HVVivRw4KRuyiqmquNChUb/2Nvv5OEIyg9ti5wS8+EHna6DbD8QxMPZXcnu7vb494g/UdNBTz9uwNd/KriUKkxlhXyYtptLW0eZipFgiQ3rZCCnp0gY3/AOjtxfQBa/snSD87ZGGBV6MZWjxiXS0Ti35HauN9iCz6syrZZ1jPSgKEWvgA2r/ORJ6Y7c3dLUruab0ANWOKUzLGdK4j3U0Xu1GzbNJuMEuoJVHIMdo3UfP5bFantlowzXSVW3uFTz3K36hQEQe4dp+HRtiKCQn3NLQ7pVLHK3RjDPfKXYzGrGgmUjlEFvyENIKI/EfQHbAYwMRQW+vVyzt3xxoiZ3pvWz8HAab0YrWBWlBitvp1ti2Ji4CS8c219WvbrJYqsvx/KDXO4O9zxi6AbY9YHmDrmc7uoplCKyUYH3olRg5zRQoxoA9IOhuTstrFHOJLLn3gdDl4W7sqtP38sgi7dM40KOLhQOV2uc8Xcvg5q4Y4XIbUqSc05zO4Cg9gS8fBt8HghdGXsGzkZe3G6jSB+wO7a5SLljmRq+qbYAXndXRzZsMqyUxAJ5i1EdUAEhlB1p+kfof8NZeb+wGlsj5Ay5nAAoTzVG4P7ep9X0x3sPOBTTq5y5F30mytQUMXBe1vK3ozhVBOgD3xfQVEQrOjT0w0CIXIpASGKj9KsMW/Fj4dBnEOFM9HYjMWzgOG40Ef6CIi+5jIAYiHnzoCwXAe4CC7GLeRbDKaRB4uQ7Hqcg56/+PvXfdsVzH0sRepf8YGAOexN687hhgHsCA32DcKEgiJZGUKN4p0fC7e3FHRNal6/SoctpuYzpRebIyz4kIbkqL3/q+xXUZ9KmSO4Df4e3KK1FLpFcqZB/beyGwN8D455NReHzPG6YgiI7DUddj9iK6AefZKqYTsZLSVImc3IU0wWlbhTSLWvTmP3cE8hEeHeyJgM++Q3592UBg+6aHhnLuHMBsNe+hzsEhhc/zwGI8CCiyLUyhIDR+LgSnBx4Z4hTcxA345k6BHnH4VEY1esbCWbUt09OcE3xW8M4+2P7kANThWBcjzHudj05vwEeDPn4BH7qBP0OSR5svvrAdFTgmi94tgNAVfHI7q/uQ1lFy0ZaUhMq28reM/PF4UtB3sFx3F3/YiugvIfUa2LZcZUZLZIuH46RwGkzxfr3cSnKVZDZR6UlwMjIEn2R/L/R895P74I8PDBu7c1pP4LeLXPyMQj2VGjUuyeoc0snOvA9FLnGaMjDvlWxUJnhZ74UoBRsAr0fRC1a6YXRLAgRd6dKmyBSawBss17p56U9xmk2ETlOnhSxruS6sMtlP+cafV5cKD9gPe70+2A2jw7pwms8JhOlFj6ikG7bGBG/7FOtUcLzwMPpqp1IbFgNfhrcuBkR995Z+gpR8IcbY/0/Gx/z/gbmBQCTgBDrL+dcmmP3l2w7MteiZY3TC24yin1aQ7usaRLUiHlwCtExO2bY4TXVLtJPnJ/9sjfgCeAH5xu/YlZnXbA6WUEjizIcdLjX7zCYg5G5cmGho9IIKUZpINqzMeP4ZnQAHwCgDtv7A9Env7Ekwq9GCecbB02v3czDpLJVEPBEQGpceOeDbvoyzi9NBHX1LefSDfHQR2qVO75ZzY6WLzucyMeqBrAEpmEGuw+cGycvNYrQYT6s8GiTfZMmORzNV90lHAVwe/OP1hKd3L+JCGmt1mc4Tlxkez84z+K/1ROuqsJpWkNbOcwRCCF3XOi2qneNb5PRQLLymB2M3t8QHPuhG+QLvvV1ArfMSHCdEocPyU261tlTQGEa+NXh405HKm7kRQvt1I3Det5a/cf4lw9Z5XeiypgMgYN95WmY7ZHCvo0tK8MUpfjU5ERWnthvx6d1AnAAVen2AcHihjxvEwOrQ3HgcggdMpTgckas/xjItJqSqw8iqSskwknYHiLQM+9HjsT8w6WExcKIIkRfQ0hvRS3jleOHeMMEkwbP3aTzWYZoZnjTYgatUSjWWdUOccDhSvryxE7wOsJ2PFzhrhh43tnRsJTAFwjocLMqKpzUzntK6XDrYoOA8xXwU4G2aSc5YbGz4dKQfH49+YMnrZmhimBUaQZksp9O7DArkXbsKHyc4Y249TkL96M/JrDJvbF/o4usXv4YtAQbxF+JPcoManBhwvwVyYi/kXqoKHM/GgoCUI5tVarsPQEUDOkc/uBkU5Sc14Axg9/EEsQqsh9I7dofqjOs2ChAGzCz1KNdGJ5PXxq9TneM0TznHc15KxZnQKCV6e9JevoTeCUvkAz/vBGRnPjUiXLoA8zbp0W5zK0fErW723PbZZTiUch7ChhJz3Iy2fL6lzg66mWPwPzdIyLTJw6ZILZzJwuqylIOg+fCzt2jFciT2CkEuCCVdbY5hEvpznQd/wS/Q+MDebjy5bZx5kUg3TQc9LkO8hvOc+T6FM9l0YO7daoZRbXiascuprJ+KATRjD4g9QD92XfzfX6hG1MYBT/wC/rtoovACFu4dcMXsZkmO6vKg5a52JP1FKraf1ID1owo8kRNKXvjGGxJo12GQoBisqpxRFZRmKZGdwIvDad81nrY1XzXoNAm5JK8/F4JtPIFfg+dD/dLmhqvA8ErCeGyItLpfESdSB0CDwE5bgAspEbe4wlEzOAo5Nf2mvujHC4G99T3Bb/hxJ/LGwMdRAnKVX8N1ch4DQms5DTGk+G00GrRKW3n1dF8yjXE8w/stIUb6Sk84TAjfgjsCnsLRk6IYZcJ0iFjue4+SupJXX4epnKKyMIQxKRWv2vI7xvcDtoG7T+KwCvl/J/T2L8nYvx58+/r6f+fbU3g0H92gAJ0JuOs70aNB08USRXjEOwc1EiuaNmH3uKxskd7NpxCX2sug+GbWbId9/Ay9Pfrt6QPI9PuC5AaB0+4soHmZYWsua5vYMK3c5t0XKw7l0tQwWDVlR4CHXqVdd/lJdj7g6QKYgcJ+AnjewLOxISclOP7VTm30V2DWbKeNWuMU5OkODQxrldNg+bChycAT+yJwj954CjQB7yz4xqkMNUYitjQtFBeBaTh24YBOCWoa11tWg7KhOjm6jR0Az6LNnyuBpELwz4v1LIA77+mUcnB4pPmSg98WXA+FwlDQtIJgI4lRUPLOcHQifZCVnAdhbwL3+GyO+3i9KIirG44UaJtb8hCB7ySD+bwBoGx+bxZvk8crBYewNo2jRXjj02Hc+66Ww44oe7InBoUNa914dk7NU8jN+qmw+VqtqUf1/FjTrKJepbqcmkCDi5xMbQtlYh4+A1UANLhfPsO+Pu68pLYEpKUfwBcHe3pJ5EUCYKTUM7z5SqpZ93HQJU2mpmObLFne/I08wB3gHh19gta+gWeVDHZvc5kLqJ71wFEhzknKxIFmyIu+9rzgnXCz1X1nYITqM/T2IOzZMfrFMDDTGwsZYJrBTPwo8Zo0Xhd3ka2KFsky73xZLwoyOJZ8cDyonGawx88IEnkBTj3xC94QuWMMl7myaWImp0oTnKBtbqn5GmQBBTGbi7lFHkD2/aiTJdMs+Pm5EH9i9kBgfD1F+4YjDdPsRjGgfOyZ73bGGZm6s5DN2Wn1QGZVFRZ1T9rprBc6y09qwPq1/QflTyC/+JZ5F73O6OTwnjehD4bReLlmrp2NYcbk3CuO+7gSNtVFDqHmb+ZLgMo/OyN9ge66cYG1AYE/ga3rElmJYFmLAi6ntwvg4WRW2TGkaOIGvvwcDmQC/4yJdWqAHt3ygGzfQfADKMiAWaYq1gygnIYyr4c4eR71bHc5cb5Ev09gDwSD1OT7J/P9QJTTFxCrVw8v37jQBH1KykhadsGL/aTzcVV4K6z2UOu8Y3xtMw8EHivqQWZFxFc4EVAOzupXwsgNVkVBYjMV7I4ANZ26cFUT0HgambuSXegetilhF8rhTnraS/Kv6BuQef7Ro/IvdCdAGm05PErjKCS/rub3KwOAlvU4Aq68+4/Ctnp5vpd5F03r+I4p/Pj4vGME2+a9ZccNDJrpOTS2uDDbydMI7iCxXa2KHHE4wyzFYsTkm0ggIlYHGjOyT/qGu5v46ILrA33csAaULqBPw0wv2XhYkT22fcsAFyedWmN24nNxabXE6XmTPHhd32AHSNWvtwjCD0zu7GjUrqB4WTSebZqvQ9iroauHGXf4t0DuVVgccAi7zHJOacub/Ywxdb4Ah4gTgAdK8L89efvsz/XfJ21f3Wae/07htscPQPx3C+FHr74GH3AnCnbIM8rFaykMGdoBiI9kKgM71iOMgzETKBhQnV6HrDVID7l/LcXeIfB34JOC7rhxDGc8RZ5QLtFfDM6d0omEQNAVozuWMU/WH8DZTWLciUkxcNJfa3Ew2XcGH+sx4zt3Ins2y+E2dAqj1/GYjESbXwCmsc/X3nDmMz4GozBoDDbOChjaz32RjpS8B40poMwNgePhKJij6TOEyVyuUiY3OAwge3TR4+qXYUdFbQeI6qFKk8fyvdangH8S9gF0it7xa/XUI/a8tP0cMrwW7w2pdag01am2MWc0WKP2XLkSQrcl5V9eK3uUNaGVTIAifF8GdwqklHEGB7QI4bcJ4CeGQwk4CpEJ/nNf+PN9gQvtAviGL3BtrmNeNkvXJpueiFc7Nm5wLo9DSkn2o5hnLRQwO1L2qX7bBjCCnt0JrPfj9SJ36Pwl2BavkDkzLnMJtBfcSMHwgpZjBNiJong2HXxddxOZ2rbhp22gR1+rpyt2SXonIhtRLAa8qEn8UElPgo0kDMrAipZQAdB4ymFZ6rbEU4rRvK9JPvf1PsrPj14xgcidCOYxr8uybSJE1YhnQZcLxU0ltgnwAEee2LEVf6GDn2U+jw2b5Zc3Vg0cLmC4+8IzCsU2cJoVA4aM6+B5yEAaqld+TNZwtpURyNevb0yewax1Wec6g1LIfFxmPFoG2DQNYyybJTaH7ZqWYW6B5WNp/ufG3tjBP4CefrzQDasfGrkyGxZZhNjnwqk1RbBwWoR6lORYxUgWci4jISyPOyFz+l7rK88Y6A/tObo3kOPckOBihtey+EOWMazjwC0eQtHVk4XtOU8z30Zgr1I6v1r7yy/M8tmmNB+C24Eup1imdWAXGeHszsoAbA1XPNRJIuhosB0m1/rLpzlkoFfNFe7nXdEw1GPcz0DkTpq7jhhFAFdD9gC6Em8skzOL77XewuWBnhw/78W4lb/m7DMGUmAdEtcxodWPI3ELXS8jdD0bWS2rM9oYkBVQZuZ7LfLB3lNhMbw5wm9wlJqdn8m2W+K52kyLzF+FnKnaUdS6+ZEVIwasBtIM0GeN6vdp7okD77XACvsl6w2Brvd8pZa3ZRU5UPD+pZYI1EtM19loUmOEwz62mpfVdia5/ETf57sYACARZO3jzjOsft39lGE95NN4tSk0I6ppFnC4sMvhs1rwblvbzTjL1qhw3/v6+HTNoDUpfb1ueGYuNYtZ+FSkqiY3hAkHqgw2rmY9nDOni4tiszih6TyDRvvw0w7fqThwvBi9l7CQYqUuaDc5tYyN1zmPTk74lCFcAkdQmm448jqYwWtuMAEs+WWv4ss+y3Rdi8NjyG04sA6bHKLjaJ1K8pi2XCdaerrOjiJ27if4ftEbAvvCL3JjX/Cwop8rP5s6maJ5CteoVizVTosDMT/uFCB4qQy4AVq1FcOfz/K7xvnRU9xAqd14X8QA8rEFZVG1TX6Zz4nWpceOx4mRg4VSVS0CK4d4ZqKOtv3Ew0/jeABGPdGdtN3NRMvieOQtzgtgXqosnWFMAPlHm5BcDZYWXEzJszvWWoAh/LT553stDmeZ8DtRHHV0QQsWAKTpQkX7ZHUaZJzstTR+DpyrlIYwKsfW7XIEDcsv4zyaUjA2aUzX0qbCRrWVgfpprOd0DgkccggrJurkshzXwnK8fhnnWSHgNIhNx8mIEecMXI2MMzy2ksS+ajRfuAzbwHQc3cQw0O6fePhG+hfte2OvOzbPlpxxoOYwhc3rVUwhVC11ioNl2W3SXJqPG7AEZ9ssN1TrT9ygXT30zPHnLcFLWVy9mk+dVmDTFEc0wkvLpIe/yKQ7WKVzcsdGHPbm8klMP7eF30Ll1cOjzzvbYjI1ugvNqkZs8KtZx7SNCRSupLsjsY2hSjVPZqliCzPxqP6yGaZMwAOzmYMNlGpP4awG7nbiE5CeOtUiPY12EVgATR5g0apffl1lFMsp80Qnskvl/CY3bY+FR+3UgbwiBl5ZBIxKQOnRjnzdf9lVGqdBlSSUZDzGi00eDckToIQUhMsQJi4WT+PUTmrVZcsys+OXj9dWZu6vBeFxM9QeZie+iZlpX5MHQAIBOKFBC7o3+Ikzr2Ref5na6MmQK23X4i87A9VNTeh9HdlxbPvJ8IRAe2m1LpSleUIzYGf8ZfdVSQRwWMASlhaTOOZ6HkUyVNOknMlByPmS4khrwVhvs0RH+3WOjSYLcCrIgdSYt5zFXImito0j8nQ5qp5Y8rMD++BeoEqCOX6ZY1etvB2MNgXe1S7FCXtjZSpnXV2L5zrYOolLCCzBma1ysXj+ubHn2xA57oZ/J8cvynq64cRcX/EMy6aT3MhK2ibPOPJFN7fS7dDeNHOuxzIDVv7yYd4yuBOeMojLcLJVAk9yKQu8yquOC+ECDxL+RZU0pHmZyCrbTzx8vU0RP8AQn3fubz3R4Lg4MfvuuTaDYly0dm1kroL5RlHpfzYIDxWA0yH26/QQNCOcYDql5dRmWeE4XeKwaXGKbQcXUY38NCaPWq/HmQIrI/7VbRlbcx6UptvpPZaDIKY1oNgjHCdit7WbhGfabHrfZpy2Bf05lvJ65+ExYDZPTG4wm0wuy0I1bsRb9tj72MLMeZwPSqlq41XUtOhL73Nzk04TX+kvsygzyFGRQU0ZH9aExcdyFHCbYmfLOuLCs515v6K0V83UbaT9lMv/cNwmZuTOeRvN2swos5C4qtRvpDSArCt0l/W6Ts8GELWg3VOd4y+bRqtiZQpda1YYl3w6oNaKzOLio4fHqocZjFTNtbI2q4JlS/WX3deVQXDJiJIYrotkf6w72/Ayw4PsOaZLmPCBBhfTmde47QeA/y+rylJyO+wukV2neswR/gzYUGc4CeeB52t32bcjyGuP2Iw+nTr8Mt2Q0aKlHBaVEsI+G61zs1hytRq3D5LrYw8HGnE4SBNrRlkfv6xSGK4B1TYUmaYFtHlej7ifWTIrkoAnS3nad0LYSRKltojKfjJRzN4+hb1LZOBo3zhgVxZ7MTPoRZnPJXhHMNjenpeEZkVIGtNk+Hhm5uq4Wr9z8evQS/eeGnWpEHzNvOl5W5wsKhmFevHVhNt2bJmBgqjKTyKf1y9zgHmYpb72izaShl4Zw4pzO9Bees2IjeexaJrwFSU/PF/PhY32lyURAz87MHTqGXzzXtcdaWcNLYEezMVg2HmhU8XD7ddeMry746dx/MOB7E1fRABVV5qZFPR2hbqrGuPijJhqm9seh5OPGqc0izzCefgZGGXvct0PBBSAU3onsVOji5kMWqSeLAOl1745Y65dCD/ZtVzkEts27qApdFMs4g3lX0Z6w2eCVk8PPAzAMM7NRTIKFeeWevYlaLJMB79bgw443jOmE/tlvmHmNSSCzwMUiyuHwWJXRSmhsaWHPBqp4DNC9LLukjWrQl5/GTlyKLplNpwbmbZpXeDsLln5EAeBFJLzdqBJlg0ByyeZ5FkNw68LFbIBFV2vdBzeE4Ekb1YbeIklObmSZZnSYM42Fir1oXzE4qe3fDuw/sLAOPAdfljWKVWdFzc53y871vkc5zwBIVbhVGGD/wLagvoU9gw++whx+uX3NS72HPQM2l+kGhqn12Wkaox5Q85N04w8vMR1WHgAjuMvR+Wvx6PcjNluqFjhvBp6oZnOdirOJyUqbeIqSe9lsOqQINC3GY7hr+plHOOxicbN4a3h7oyJ5nSqeZNwwnHIGHFa6z6qtiSeubly/XWgJ2kT5rBBNi/kwrMJoMd2zPRqvB/QNMwUOUyGq8qTNhUc2X+ZcVB1ZQdnynFKDGyDnTymZeOMjkpiBMIBKKmcJDtBxtQFuH76ZZ2yrJjzAduCdIPDZBUq/FhwpiIKoNsdJP2GiHYBVpkcRkb86vvKdVm9U2OrvMca8kbtKuasrqttFwXZf1FjCQce1bQYlyLkN/Glr084xOBdMP7DSTF/lbzP87YyoeA1BeJQRnhys0/Xiqk8kD7gIW6t4dNt4+h0utr4y+FevK2HMXpZyaAxcFlZ2I7MapcLjEHbcSosAOVe192B5cjgyU8N+w+HvnDORpwVFBbw7SvAm6oKRHEdRhT9FnPTZNXOr9Tvgm5NKvFTfr3e/guIaJ+483HHDoFBDHVucbZus5EumjhSkkKek0HudhETZ5suACA6MmHR3v4HbvZyPYFIYe7snK+CXEJymIad2NVNao0cZ42ClGpzYsvVWjywXzXEaUPjrsuuE2vLLFenTjT5tVgjM5xc5S6HKBuwSGqgQFAT8z+X+iux92+YiPGVDvuVj/HneqiblVD//lm0iPXMjF6hSh53qg92gbVC86BZc+E49nRlW0ycgzmJF0QfxVOzBXzs84LWg0bUa0fR40fvQATAyHop360yqO10R52RjZxrAprNSkNT2yn1l1VnCVcejiQFs0taV4zDhNBnxmnvBIN6fvar870bZIUHqse1nFS7vCp1HBvn1hoR69b2NZ+FSeDn4lrZwgFmfU3bVxbtuziJ9ajgg6M7dapX2cxFjpOZtqnDbjTgIs8p4lZWfFQ1XDnO1c8+DtEc2F3ma09wTD4o/3gyRD/uRDkpB1k2zCeI7Q1czoquxola9ImjYfpA28KHIWMVpaM2KvCR/em9flAOFIU9EaEc/PAdRmQn0BHYIImnawPSbI913t0J8l1vSTTNFltzxUuaAvZOA2q/s2g5elFCAD8RArd3A6+PKPY2FbUlxhPYtjQc6HcjtOB5HdwsN8t6GQTYoJy5vPBs3jmnrLdwIk9Y6AXr3diRQ6HAe9hRb5MgPOnXxHRecgylgMKCv2cp9/HSWZlL7Ryl73TdJ2X9Fb3gGd4JKalzj233Oqk8j3lmrvTmDJLHFSU3hAXNa6+zGmfV6jSIbORnzil9cAJODtHXu83AjQzNMvEpmrq6ayFtvrbxiGiuK9nwWpkE0Y2iZf5QuTowlH7H9VVeg+E1IczB+m5479FQm5Q8m16PUZphGJgcqEerIIqTwJWpDmxfKTjBI6KZleszh5bB+2EPxEEZPu6YQotFGpE0IdgM00kSVmQohNhZDmB4Z0BqCfYa2RTbtGDM3hSS/OC4Z2t+9EZE4OnupAts7oS/LSWdKwhmvAEJCofll9MAf0y0qjF4ngbHxwGTTEKLz/zMB+pJaIRQRJ/3/CgXaduBgHAmzqnufDBebk5HoEEMXLcAsoCd8CsHe0mW7G1/Gx36AHrKENj2i/7xAOm/jHAzIPZqqDaBOW05ZXCUV1Dx3MIZm6brXr2fCZ2DD5mxRNX5Pq+PXlYDYh20LbrVrq7sm7Inr2UU874Pp2/2WNx6rLs+gzkm8EEhnAyMxJCYgEiQzzo1SlCPDwA4MPBKNxZanRZHxhF4W2B5Nfbg8zZWv2+7Z8sWZQWFtA91HKU8tnzpffrMbe0dm/AHaEwGBOTGQo3sdhqzFLEMMrjJijHvc2Hw5sdIA8e+rXTbzcEPSw3lKl3vhSi4Pnh6YOZArfidtHdgpXQeVj6tw0lsAJ286oqap0dg9SrDpu15hIvsITZH0FU9ea/EQT7QniQOCulOx7WFXkZPqALMKAEooVuj9FipLLNvl6AFTMMctIqqkM7Z7vv+WTDw7lb3gn8Qg6N7I/bA/D7uqy7DcXI1X/yo7FRralG7sSeN67mGnK4LvmT3IDHsVw7tE/VEZ9yjic+P/zdyaH+l91Afs/UXRe//36fTgtp5K3yKH7CLW8kthmzNn4AllC3YrHmXNdY5HMNIKFCOIc4uz1hfsiwhi+00X8GEF/roQvgFZB0Q5nknT62n61rPWK1CNqRndvEQahRzxapnapdrmck8q7JJLbmv7Eub9v4l9B3vvNtukS16UVdFIxwMeuBT0VHUMExUVwlPdo6tpCWHQJU/7aSTm78eIH8Ph348yJMAcuI7V57nosoEMLYtSkyzE3k4Cyb7OC8l9pJzF+nlfD3FMIQ9hs9mdH0p8hmN4S/2opjf4KN4n23SBSUlcosL3aZ+TOMKrPSsxM9TZHR312XompFc9eXd9wN8R0ieT9yzkemd/kOZDHkY087VQoY4knXaN7msC1WpgFNtEbFSiJgQ3cZoZ4HbV7LJC5Ou7hGBY8mffzhO6y+D0+dJx33YIlnYOmFbqpqFookfDh/HdDrl5WqMkColHYfAz69tccDoPhWRP/ETP+7UJ4nCpoazZ7mNqBa1XtuWUD3nUeaRe8+MBQHMJi3sBLQEvPT+fbBI19uvvq3HHWNfG4hqk0CYgq8c7BGBY2qTFeq30cguWQIpvizh+yEckASez69NIfIOCPbuYa9b/YHKVUTyeoafBWQtTuSiQ/DxXNapZqqWcoxTnJYZbBQle1ipvzb1Wfn9wKSb+61qPyPYaLcR0JplZlI9h0mNZZ/ymMUYmFHLgIcwIHSWi2ROLz19W+Bn+LYXKfWGLTeeoLlilGjaluz1qVsRiC6LMmjXYOqrbY00L4a80DOaBZid4V93FuBWexzwAwFjQIzdqcueDqWC807RfQLOUJYljthHC8ArhiTHaV/qxtbLJBNmtu0H+woVs94coj9C+nzbxg3XilwK6B13LmNsZJy8H2g70ZZlictqRVkArAhwHz7tbLXHVzSQv439AWTuQT4+7lwiyEZTbCuqR2sNRPFpx2S1RBrIPqwTpLK5+HPFsz8WrQo+v4Ltrwcj76IMQHZ8qzKKaGLj0A/yLDYZ3Y7RQbKmavZ1jwfSJAPeouvKRKMSQly374P1WSvxIBhe1h0ZRuRBhq21SkGXI0BO7fgGJ2vLVZptJDuPXM/KccttmqldvxPv6eudpwM8lSEgx3cit3I5TDidXWctQ7bHuDATyCZNqMWRnWE88rCN1MIO8Sjgy396rHfADMMBYxzdaY9mZnoQPVh7ehr8ZOA/TYOOnkrKS+Bln0F+nsfGVbV1nNZFqp9r9QvBXtTYxxT8W0ax/geo0Lv3/WcD/H8XKvTsEvgd3HvCp0AfN05mtbisNeONzlc8piHj2Qp+UIOyVFULJWxbzCbYBmeGyeXM/L3Ui/JeCvfsPoLgOzeJVU/xdBPvJQmrXQiZDiHMSQ/pp4xq9eqUZhw3v1/Tfvli5s+IJWi5d+sm/kS4e9cbZqVXc27wu794s0B3BmqaOtyShFgRsxyWl3D0AokhsbSdgX9uqnceeU+/IL3A7w5jIGN2rKg04XOViK1oDVqDVBj4Js5DzDYrJ86d+bRNUZazok83BAL/Bc/u1WMkcDRvHMueBbXiMq3yZKodBxJA5RzsZRHDpZWbiEuFT4RdpFKeyoQ/OSuYA+rAxgHfQELeIQy9viDsSl7k8hEN7swzwRnLYK6VHohNpq2Hd7o6PtWCYN+fCADUDnXz4/jJMLtzI0V95OcIT8nKWBLCAx3GVVwODfooATTzeRnE4tnmIoLf17V8XnH0kaW9Upb2Wwf2vFPFeqgW5ZbGMy3OX3ssF10RjXEWi9bNxVBl9QswsUOxMTd34O+VHl8XAQw9b/VC2isedyYO2JES8Kiu2FuPI15R13RJbXxne10U8xeQvWWi/PPxgSt9vFnkB4Jzdatph1zHQ5uW9UTXgrdtpvHCzIXhbNepFcvcg9AU1qc6pEvh4/rMf+nV052HEwqC5l7HiFmNSg7BybY4auAArclEg8qaKKhUcBKItpTdMbZCBm398lVJBBShdxt+vBUau9X0YMr4QocaWmO+Rrb7k9ZpHlGjSBzpIgp8LPGjPtM0ZgxiILqvXZGPd33uk1CG0B3NLwMdEvVbreis2zJyFpnYMhAQoJQW51XsZN1V3iPbKi4Xsp9lKU/+eudS9C6qjL/QncpwtpdZmyCGTSHnyqaXDD+9TkmjKBBbxmXRFa2RVmqHuiD5SUz6fVB/V/gB6v91q2uMmQbl6BnMCVpzvIicGz6XDR2DW1sqWZATjsHZUMWnqzWlJX4t9e7z9MDAf+idIFBBShHBSogzkDudqz3oVqd4Gclhs9rzQc21rUK4MU6ayQN9naqPRz+/uN94ve4E0KjauZ1NA3owXcLkNSXWhqHN1dnBNoHgI/f2qYc5V7+zefrK1+gJeV2yk+ezs8g7DJKZiwzELwPXCovsAXryfuJtchEAgkbGQORmSipG7kzwtsbPO3kQZG9QIr146IPdqbVdrDfbQG2e89XkOs8kyGNGat4HcW0GZFTvVpz25QiOMVl3+mUT5MH6tSsAOgAFvxPzcGaad8dnCT/Yx9GZcdZsP0UzfvKtXraKft9sNp8dqnl09VNZANnE7wwl/AJFje9oW9tWXYNbFSbTias47DyvsCHn9Lrjw9F9EdcplnFyXk1sGO2np3/2yam9PxuBX/jjTnRgBrjbi/QMXU6Vpnr+KV/qvE+OGx2CKochnuqg5LFRPezkE2tfjLzeI7AJ+Krnneh3AZyb/IyktXYlSyQT2xU/jV/hWVHuJBAMs6RxCoGOdBms+lSBBBxv9/RAJ+jz1l2fW2o6ddUn99vhyLxOFiTReOa9xWaHmU6Vo2msvafIJKVC8tMpUt6b4j8QffS41o0tITBe36a8LIu/BjBFRpXkjq7S5qnNZoZzpHMup4sttcJEaV80qQ8ceTzJqycY3LkoVQPA2qzJuS52OKeqjKWukWvcRcJhRcc4+vMMqgnKHHhkN+xf5AW/4Cx9sA6Bd/r8R/AFqKCqEJ60UWBy4xns6YwYUapk2lYMhnBZAPN+KagHib6oC+pN+wCKnj1YfGeKyrVhO0+qX7dKxmPxzIxsAskkScbrRtplljhwycA/MefRqL6g769DHXfy8Pk0hlOZ81z4uZ3pRPPejGpuz24pgESl52zuPKB8ZoHZdfKvpdA7B4/AqaWPO4p2O3ScV3KZuGtaF22GYxEH8mf2KwrzdZQlgzCIGHzGJMuCpk/HAej7Pk7AAN/d8e8k7VBQ5OIq8uj5z4CkWymFb0Wx6K4IeCvQMhGgHV5whE9eD/nl5BnrJgEL0d7R5sabomMuedN5A9mqDa3rDu58pHocL4lBwotV4Li++4knMpwpfZEkWAVo7AMW7PeyN1aiZL9cWXAYrguUDAqTpGtCYBFwbNEsJce2rmOV4Oxr4FLS7WtP+O13yQd4kBe+cykCWqNe+ARAKrntcZOoXE7idLYipkxanpgg2mzr2Zic4f/O6WtTuLe0/8DAKkAtohtswusqUV4ZlRtmIWwY75zbER/gjTCapnFcMR9KwUwS7r3e3PHFJsi70cWz9/fsNZM3hNusgCrXlTKVOU0X0MxaJ7oZCtJzgte0r3sIayQJKOIyXJs9v5ZCX7mLrM+9uZX17JQ8uXCNXkBi3aBxm/CeiMdWIFDFjYEg3vJ+7GJbuW/5PL+pS29v8aCPD4A+OMI3rhtmPBK7mLCfcXK7S4cvDrhL8cPudsHWydGB7NN0puZyPfahfHn5T5Hdu2R/sDuxG7y6WH1w3KuWi7yAL13eXWk/R0tmXlqQprFI6J4sb4v4bLXYPe/7QPVkzM9eMDfS/Bmecj72WIkOCLUtuEQ2kL/qOPJaqOm3kGLZ51NKFA60fnle+PlvUGKgpxjBd+po98PsQJbVKjElapzkmDbbe37voy/VhgsI+3X6baQ7bhcVO11+UpfOJ/qsg5uNja3lesYqD1JHxMYBcbwZ2MY2TKDnJ1j6upbLL4tjC7/GiL7SnZ/os3bh0dtlg1u807cje0r3o0qX9lpjETsC4k/LuTK9VGKsvK6gt1ECD4zYSrt8cr/eOrmX+SGgLT1B8oZVOKY1xhdWc+rDlZiTkQ98dbwN23TkobFLaLx6P1jB+WIG/kVdPvDb/uijD9q4QzLZkQDYHMcT1SLxfM6nGNVJAJzGKsAn4iGo3mnCvVGZ7/6LuvRMEdgSaKmPWyJ7Wo5qGp/clC8gFzme+7WqISsrEpAVugZ31YDGgIrVw+j59LVS75LK4bHRD6AUdyIHKgng+uuFvM/DggeXwZ9jy3pO4Rom2miZxlktU2i8bYyDaXxxl8dHt77e3e1eruJYta6jRBrUDKomW7+SdcA9/mrOZZp2xog8jrjGvXmdQBB8x12e79Ar8GZwla87V9AWXnRWQFom0YCZnRN8/nVdWU7GO6yThj3HIQ61hK1Zgpb8jX6oD775eD17z1R05/R6KlwCuXaOB9nYqBMtgyjS+obOiRy4T+I5e0e7HGaOlSxfMQoQAz2h7IP0FAuK7iSJz2bapYTXn/I+tgaU9SBuAhBtK2rFHGlgPpJwxaI3+IngVfBP+vIO/vdsWYrvIO25XZcS+6T3idGrLqDaiKJAxwe5sDqQptYIEsrvA24ERbD9L/hj79FVHSg4eMU7nmrBct0zWSkZkK3bINwC24tir2xdkT6aR/S85qrRzM6LWG/Jl6vnrAMFcL9+L3QHk0Cm0YK9Gqx2Z8h6HX1Q5za2ckndxlMnpBEmiIZeT9Zwy/RrV893ejNIRXC/d0R2yKXF8WSXsuAvqDcTIWRd/dpc2S7Fp9P5c9/AQgswzSEP+Pra1POdvsqfYOqU3omcJtWYOxGdTGTrsucNJx2uiQ6nP8AH+u10U7GeX/AUwSrbKO0XqaDva5pue3DE7jgqNmaC12N1ABJnsyUMhMppp5YFI40E2bMHndeEF454XtVIvunLe6g9f6CPLrdvOI+Y0Bp6Z5ZhIWteUF0HV7LeZ0LQJMYxq5HxOg5sr+KcsT/nr0P1IqBGP/rlOKK3UpdI1XIlsflc69UkKyZlpEYH3EG1Ovi8DyoqEPWVSfjiYVX4m73QTp8p+WAf/HUnnEmp5lsgpFJwgOW60KRY4WpcdaPklK4uHKxeXn2YXnDaAlf7pi9vSYUxA4n9vDPGxpqKhu0krgwYZOFu3YjNCC8OnCL3dB7giV4hCH9oMs9wyIz+CvLwd/50n3B1z8+DRxfo8KdwykoKh/ng42obCxlXc5z5WMh8lMECwZjIOM07/w68PD7L+R/0SW5NwXRh4nIap2XkR5nqBcqUVQBDG2Zk0TTuY61cDsUB5KZweh8/AwfgpfoAgwfq4efetPFG9teh2dDQOle30YZsqghh04J2O+W7QVFRrRdkjrplVzW8ufU77tKv31H3v+hWQtusSd4UYJsLUgZ8iC5EPXLCqsvTgHBBjbMTSO8S5UgkeOAv8vK+ynm8UA8Ko1vPb52tiBxlvFOW8CVHGsfZxGQUbWobnJvaKY5Y03rW3S2Jxa94COm079lFDqZ34n5iWnTUI8t6xKgBDZ80EeO8h2OvugEmAgrumK0KFJBFB1m3rxBP70MKPhG9ejnJnToBu07XVWpvOGnkVmlQbqgbR4ZfAxCLBnxaXVM6hF9Azns5IP3FXrp5P55wtDB53sqfQ/4C9wPIMBfHCRZHdjP3uACgMbLbzbYwpGCQMottk/eypi/68tms+PUAZcpuRUQA0gTzRz1Fbmy67ACQLmu8ZCQqsqTTKu12jAEONw4e5bmY7+ALf2PSowftKb5TlHjqskyjAU8ut13U1kR0Z4FDzGblQF5ltNMRnRsbsKLbKur3UvidloZe/aqa3kHabeL6GNZuyctJQuFLJOSqtBd5rDwZTK5BFmNI1MyuoxTr+qv0xbRcFQFYD3tspMpCcWUlkuW4ggE7LLKc9pr0aGa1nSNF+/IdfeFdKFLWJzSwO7MgkCZaFBEEreIwm+HD4YQA+zPTEtC2rplpx7jDbW974c0q/X3F8ubP3c77bzc4WV38uU0BCNmeI7oGgoxgOA5jFgdF24HN6u0ZXMFn2EdF5q8rKvaZ1seAkfWhrDcen2SrPOHAVtA3dqZ8YaAHrs0RFm1L8O4nc4FeiIe14zLNQX/F7fvYq37vgR9P/HGHqCuCXTbcJZTzEFLm6FQIj5OpOvohR+xCKK7lFKVZQPJP6Zu8kPddds+x/UC3RsgNNtP58KZKcox+1Vvp4SXHy2YxTryRbMbEQISwgBaQ9HIYv5d614CxHkV4fdzRiXNaMj/ZyNi2ybMOiHlRAqDupABwR7tVosjSfAu5kmnaUhm+6cu7A+/z0ac/kjvTbN0eNxOwp9N0MDGFI25B9tHMFwux5C1wyx1jwgJWCELnzaFv+oI/5RuoEPq8QzTFgdM6okGMCwBCJGJXM0doH7zbgGrQLQXB9lylVUxJIyRhP6MvXRLQTi3wLVeP/bFivuGRizSEUy/jNZ++HYPc43glO48oO7BmAZ6KqTMV8mWAuAeSerI3IO6dIkQ6BLPO2AxRRLqSaXFi2qqdGI98nYBFjHZeJtCLZiBTXRwe2nfs5X1r1EdtoVujlDcdRWZswauaB3sJsgJyJ7LoJmlOy7Xyo2JsvRuVSdNQ1mv6Dr2gd38FzHur+zuSHslrlkAf3HmNZBIqim0W6xbaMC85R+k9mksbuVN12Wv2uxVfSS/dJwJJ7w3VH3fSa+wUdrWXctDrWOupWvJpzt0F9qQKkmyVgmgl9FhRgRMYNvTNXh7v+2VGGQEkvNMd8Dp9mSkAUwxqFAsblnVBEzsRjrNZyFj2eBUQXAtOA8+oGfsde8HvjANApY+PO4I07O2sabZx5Hqlm5hFLkj3G695HsROa9oPp3vevzw1ObalfMVeeipAzw/pxbDsjplvoSxhpNivrhDq7Na7BfO0L03PLXI77/Ycp+JZdGTJItezfrEX9C7S54/+yh536o+YHE/rFqTWcNqe9GvmEc5wD6AOwChAhS/n4sI6bHvSVTTp9u+bo7ei6jGlB6K3MuyWYTGjpHUZbei1etM40EgPUHUzUSlMTSwba0vkAxNBAj+K3+yFvv0UYETv4n6nk3+Nw1pWSbgZkSXDiU9h2kBOrAMXZxlnsYgZ4Y1teuJTb/P/vdS7RzVA4Av2dOeC1PvJCm3IJXiMNYCKRgQPo5WzaaBL+/V1WOcLhFzQfIxr+cb03kzxHVAnvRn5Hac497E340FoNNoTl5Vvsx4TKZgfIEwRbkaBxMHTdq51U3aR8Zu9PN7vivb8g49bMy6bc+9+VHtz2I7ALPdji24akFFeJKrG5TIzDszboAoVh/7yv8Bme0kv7A71BJg71+bzoAprF/jcNMKrtlFdMje8uXCKQavFAEXzgY2TI7O8rKbkF+nLBK97nFQZU4nMNDYaLFBTJyqg3pcZICvkhbYjBHRtQvfxRl/0Bb3nTxJMn/jF74wpCEj6YVNg3rNbGZv01a7gjpGU2VSsyXAEA+x2R8xdeblyYF9E86M7Qji6rz47/A7PVO7yNsVrRI1Rv5ocPNsmsoAn3pYkYipzMGPP41bXLowuDn8HX962DsKtj1+4I98Ouh6bBK5kCZfmrMr6peYj0yoHr0+wBcYPhGyZN9g72yhv38lkT9ZvFTsM3hKKtYIK3EVzh7k2erktsBlQDw1DXmk9xrYRH1Gdtkinebnw/p11RehnLhkAIHvRO0I7aTcoHu0MtlwXEnqvvGVA+BLTAQR+a/vssUKuBAwcp7jI5m/20hnmg7y6Drk1PscAS6UgQEKtU3I+GUdLjHB65lpPPU9Wx0NZmwc0qXPmfL9+kpf3mwLBiNGtC8UKukZcQFjg4cmBDRmoa+KIurCsvbN375TiFXH7gKMEXiDY+k1f6PtNga56dTd845YPqDOwvM71pOJag4JicfcbZ97IOiqNWnXh2prMfluJOPj+9fx68n53UqB/QRTcuZENcS6jBzoO6p6DsJmCqHKbJqE3jfEyj2S56lVS9pMC3nRN5/fV0Zs+wwtj/R7uhtDhwGI5MGWPN30ewzaMYbPs2s5MTKAnQ/DmAiVS7iEcooZiv7Ne+kylD/Ag/a7lFlFfTZpH7bc2rH3owFXDFoso52D14ESvyo321H6vh90Ek+dxfvGXXnoHCvGjZ5/eiYn4jTESJmDOrTdcCWNTS5yAMa8XRXRcSlBLjeQ63QE0c3aAGt93Rz3B6/XCBITInYHCx4Ec8zyVNjh2FX0OcLhAa9ty0om0mcbJZGHOYRXjzA9JvzKh3oWYz561xp6sVzLdEB+7LssR9oAGee7DFCgrgz/bYJcA7qJc1kmBNFrLIHArRnzBH/66PQI/1WX9Hf5nF0d35iyS44Iy2griYdXAAs9Fa1NRc/syDKMwTNPVlPGK4gv+6Fvn9NPbx47fCV/5ZRRW112WpS7rpY5mDO/zm846t4PPOqs6U2nFePJQJo6+49xfXWQAbymY/Z3uv6US6+goQKmJCQNHAma7p4lc6x6ddpscLjxXt6QtrmcKy06/+MtnNQeQpI+PJ+J3nCK8pN3wSNbSJPx7NhacxiMRhcY5hiTUZCa5uSk1YH+LU8d3ngh9X9PzB2gCcFZ3GgyJrBnVzjLErCeROj2BrqKAgUi5RBFhAPf8tCG7EcWjtf07+eW9KzhS8LXsTvhqSGjPY1bHmE4X2r4vleDLEyRRJdWV4xoFXn1c21ZBKHsQ/9/85d0OClggvtnVhZ3pPKwinU/ytho760TYtU/FHdgus57rwJY5kYutUxvPbXK/mv1isBkDBmVmL6D869wmjcaxKkqJ8KWsxz6pLoTKzlhrRq/z9osExkX4n6BhnSYzTmwcvBgGbxY/snMBTTrvizsHdRK9LQieswjfCcLoM5XxwTl73YnUGrpSyudpr9LOY04oXjg2RXbdpjWq5Po0RjhcAnm8x4Sa/T5V/3Duy04qvuTs+Sj97sGp7hHbE8SVzbHOXOIdRDFFIS7HpeNQD/qVTEs+I7Wsl3AzcscBCx2F8cc5061lk/eCD0GmtdGN8ZPUfRmTZwAQRYrJzOVsB/3O232zst56g7xuyarQjnTNs5wttba609kzTFmVaEeE7QDePsU0wcfAIyfEpey+UsoIfpdU8mcfF30rUotKBJvCwQBrvfxRqFrRcLaaJGeHNFfiQDF4gTcosANKAPb6xWBIz1DvLJ307LI7p0qH3l0SR0TFdi6nijuhBklJ6LXP6jr3qM12hU0dQEWv8TLsVxlMRXYNeiO22ZpBeMLxGiyngrGZMxTzZHY+bE2AeKjnkP0+pu+yo3dYCawP3esrgt0ICj6AgDt36sDvHrDgro619HyyYxjOlXlswtHExME9K/YdgXkH1Z/AlroF3snbxWG2KLQJzesxpKWgJoayw6+6gH0k4fQSKdmy1CdsuVz++g7AvKH2Bcs8P+5cf3CRjV0jsAm0TYt3sYeb27gQxvc5bWkPV+szsIsdt3VoY/hK86Kvd9kM6JxennMHaBEflcJH3aM07VA73w4t49kTzfRqZsnX0WHgLtvE5xF08PFVU94DMJ/XpLCz3nbyhn4Dkg42J1TaDuNGs/p1JtwI7waM5aXHCXC4XKyWQLEeTurW7wBMb4cAW2MMrOLWOC0hLrBqfvYasVNnbdeDDaL3FBlo1nOUlfHLTlemyHR8mr7xD3x9LzvkfaQdu0PLVn7J6/LTqI3jAE87O9AZNoKa3Mo6Fs8qXcG8Z6/mSQFEMfmd/YLeEZgXe6BOO28Ey+ZNAq3ddM9aM1xJnI+gTR/+g2eGkgF73La97uN4nsUlk76WwuTNyyh7Pm4BLT4CMsV5DH4+ChUEOeYC7iKrodWBHKCzQHHEg7Q9FJ0vs1zf9OXdRhB8DyDgx52GSntseJLZROOB+A+8eBJE0oKA9wWxkIZxABZQT7PXgjy45Qt9Xx69mz8/WdcF/E7DHs3A9UkVAeiixa6YA0CNB0bmmVJbx3AcFqeyScG3FPMAB/Bn7ktvnYlecHr5rTS51UVvrB5HTeihFQt1ns6ZhWOq276YpZyzXsJ10n2kWVS8kO07/vK+KaAffcb8rZHvw7CAhN5oaz0LL2UqAgVytJhNk6yYnwHLQX0g0KUr4Lut2/Qzeff5zuh+fDzuPD5c1mguoR1I+4YJKKm9qw8a0AS4ugh3WXaWKmpDpyPLTsr3QuhdyvLqeWWgSm8YOmu66dFk0it+bHK7tqliChRaN7nYXhUUQ0aDWk5Nhm3bpu1n+KUfXwAM1quh72T0+D2A90BxEHne8bFGy71xhbFgG7wtpddjQvbC+jg4y1v4aqcK9OX58c4dYvAAb3X0E5HNhHUWaFTSA+YKtO5EQKeFw9qs4MgCvRy0pRMlpoSlfTEl9HpXvdFe0weu/ob9lTauXuQUxumStbUtmgA2Pa4ar6Rem744XaQ409wGVBaxe/XFlF7vNNdeH88ft2pJ2c4uasa2HgID+MwIzZzUaRNqvMRuBp4ncrB2CSJOtaTK3ZdWBPPGbxf/5oF33hVZDrYUlviR0S6q2OYyn2SURF8LKOv1sg3n4ZpV9WiTahH6Z/rLO1cE99ajiN4psCuBn6LR4VjNMkzgc90UuHHWMLoDMsRRFGJ3O1ygFHYwzt237/QX2qe83jaK1O9cJ9ebR14Sg9aI2zReurRN5aloJbmMDPAWgImqaW5wCn5WHfVILesdvp53gnIVAVW/xnkdmIm8lARImC/JBxYXdnl/wSlYAwHiwo8t5vTtE+mri6mPF+a92uTOnNeGNpJxGyWjftunER5U1Nd1DkCIeu1yVjwGHJZV4vWo1AH5+Aq/vN5do8Ad9mj3DUySmicfyVisk/k8lpRR1dc+mLYUWselZpaBxrdoJHiV0cR5+mIvr16z+ux92EjvUnzjSsLqMvO5+bPYQfgtTTqQeGWSF5EHA9i6JkAM3sB7uAyUCX0RJUxYzwhABI7ureip7ORr85KdclKAYmSfAlnLfKAoxu2yaNXj2tO+RIuVFXe1b/JC3i1NyeMD9yy5O+KtbrEGR1Y2p7zPQXmDqtK2gCoeZjgB12AHMI7xKOIw5TqG7/LOz3oWcFfwym45erdTPxSUGyCSSwRFDBpOJlA2CRwgte1sQekh5pXCedNIBvJFXv5hRQDCJc3WRastP7ASYmrs3CiNG4nLkhw6tZfxCkdYcOSyoO+7c/Y5UKKnntIXuZNSkXZ/AP2quoCinwxBXk2XyWi2czQToRz0FCnOWOdWl8IEoP9NX95tO7qjf6BbuaezorMoTbMqC/a72cE3mXZm08uqUgSSWdO6VjPlsLBj8waf37VHve88PLrni3VpegMqrCghDMvhMKb7fDDmYGvnubM1H4T4cStH9LQxPQMTRXFL869GX3ZsGOCp0/RIR0+8mtdQzk4gev5Y97euOuR5IPIQUuiB5G/6Qnv6HwNy8eJ3WtRcRqm2jJbqndlwGA/k/JRXWx2yfsnaWY7COE8JnjKODrUgf5W/nEq3owU77Yg0vo1hYkMdUQAPuC2DcBI7XoAupcM0BWvm+lXPAn6jx0SAsH/0+Rh3mCbieksnGWa2myz9TkydKJC0CxTPMWKNihhgMxTUXFTmWgn/5i9vsKCv180uUwffPBMUD3orNK2l6Kh2Zedj5THLCu6h4TkRl7fZ5Cr3Vf6ZvnRO21k0mMUN+bGA9zXG+gwUuafBl1Ff0zFI+PZ4bSlERxWJBhavIIvXMpbvOM+LfxY5kR6muJP8twY37pPduNZt4U1dmzSD1ttIL8vrCba4Akm64rDFwPZQN/Sz8ugfvT4qpzmaWtp1pbSBVlx2P7Ldm4oz/Ce17BxInxhtEeassexbo9/Bl3fuOOwePDHB6F+s9D/W0Jn/ZSfnZ68puNvQ+d+3G87zR2/8D08GFMzNbBMfZ9hEH44EQnyZfY24DnNa+3A8fpgJUc0yHEk+egZSmq/vC3hMfzzQA9zP83E3fuOGS8SjWEVQwpOqKRELuwRWvsnecf2QDRwdGfW0rlIHEE8dq+nrB8BmH+f9YuxemjZbjjpWk9OwTHzWpACfhzOeFhVDQASny55LzEwdk0SJ7sfelRJGPxijT7DhByZPfsclCFwWNI54ii7VhdDpWvyEWh8Oxsw2mAiCZhhGvUUxlTyjRfWA/BP/AC/w4sBM+pXG407uhx8NAgm2z3I8N/Cbpw+h8XSkPIzXwQan5jUXr89xWYQQPYQJK/HH16j79xt63BHp0jZ++Fhzw6Mhazq3MtFVZi4HSlLBLc5KiZlOJ50Vz3pw7y29fhBGX7QPc3kicku4bOsY5zC4yndQ6e1qFfRJZNtM7DiGsUzLauYhp6ONzuynnOv7LT2BPPYOTD388EFvUR/eUB+oPWgZtghu2sT1OkIwWF2lLapkt+Ycw1WqHXaPRFY9mPzxg6DexK7fMrCeeXnDwkGsEL2ETa2z2Rx37ghiPpflcluvZXJJiROQPClcSYqo7PzzKCHOcG9YztDrVgMmCQ8N41o5+DRnVjnEK4njCgvFexGKMKkLN3Tc8jTrOMV5fzdGpz96dd6L9NbR/EnvVFFqeiEcMrymi20nT6aBpctk6LVYePuXFv5KfLwusBk8ifV8z396sh+f2Tn8o8fz7hD801wBoGERB3cAQ9yf5FBimFE4gIswNoLq02D843Cq2HhVqnwu9ED9ehCDf/u4t1KRC7gpd4wg91rJywRkOBDnhB29tx5soQ6XnGmgqbqejLt3xfwEKdad9rNj0PN1p1o9FLzECsAW8jgykOLH1LnVpfal3xMCZ11zWEchyNyvJuXm46eF9ysF9ups7tVbWN1IbRriuE7tOhVqQqUhhZEcUp+GRW3KHqRNZuFpMQPYnGOz0d3C8ePHu8q/NyvnL3TrZjXhLRxznQcPzCYyb3RbV1SHEq6oM6h05UBUp2Wh80y2eMjw7rT8+NFvmhCngOQ9YnMjrsGnward0zgWOa0JaHePYMSBzdKf6zrJhQ84IRZLHs1yxoF8LUT6JcYHUG1g3HconBxDkqtz6MoRYUFY6DVlOV2GygHgD8D0GHd+7rEP3KOo9h09OXjaHu3H/cKJszs4lPOo17nQk9rAOLz1sVEDchV8BhHTyjVVV2oDnil2lxe2vsNqsFJPX8F9TENv+3Xrqh0z1F9IJR4HPAoOBIbVZXPHwtWFUi8F7ElbIvtYkNftfVP80W/1GUijD/IA7LszN+GUWDtxkmXpF+ZE+2kAJ95wEpetI1+BQPRSV4S0dROgUkqd9jzRjwfDoGB7E+PHi95pmqicEm4xeqL12KRaWVPuiFeloLMCHF+B1bjOyz7zE4WaTmTTJ7bi3vT0AwEOgWu/42vzKKTVUfjtsGPdSVg5XidGz6P5gRZzmWLHaT5yQgdaHM9FfvIU9gDfB4+NAJSjWw2Z51TcrPe9598cucVeiinB6KilphAycGvBM5x8LzuLLbnri6e8BSXAw+Nej+QjDUB3zmWdrRTOWrSaUYv50mNBbGCXRD01xwvCFYp7tnMznzwFXARwvJ6Pgzm7o4eGM9ow49UDO216QnMhdMDXMOSRKThGYvVJK6AW+Kq2LtS+05nYx4/eFIY+yWeG750xdyupDcwONWPqXEcvRarykH4p69A2X+0xrbUKPWZ4UZx74T95Cu73mqBa6V2SF5w8F6XkBlR4V2sYZro0oph2YUT4sBf1DLsx7ZXItRAz5L4SBpIHi1AwiK5cb3U3qWHep+aWPKFkDZJUNhBhig/2COspF1ePC7dZnqb6E6gMe/dKg1PLeoz/1bn4TQuXAU+9SGzi2+6Wnr88cCp87/0Pz3Hxm50XvIlllz3D6qDv6pBO+WkvSn+9+pm9taXR7ymeWxtiOxmzwhkL/LVeUR3Gb1iwtgWDTM9wuhyOGvb/SVR6It2jZ9y+HrfmW4TtlFsGdZI35bmDn5jQAjQl6HEYWSPu8BnrHYGNBGRDTxv8pA/Pnt77hgbK7qQLJCquVUVV90n7U0nrzAgqQE3h0gv4qyPsOS7TCSLHaUnW+T2avVMvRp4f/SqVkOfrzllae5dsKvmBeGpZu9Yn26Vhn1ZZSq068Ikee95nw+hoawNm+8lTgN/1Duovxu/xFM6QTnzitKe8wKqKaFk8y8iZ8wQBcFwgXThHfF25EGCeUn+yBzi0oDIp6BiKbs2DWCkNYjRMzjautk1EzIygPO4xZJauqx1eEzMD6iI11GEN9HMhIF60B+x6MPcWEz9UGDXeRcTcRprWg3ltt4QPt9t9qA1fS+Qm+KtqNSkzgh7/Yg9g29+M/86zm46lz9fMZziQoU4IiY3xQCmouebDz6CnRsTSidEGzvZAx/nFhxjYAXn1LMR+u3QnKSG6zWa6gNOYGQ4jloTEHahDHfeBTxEdkjQ2zWJq23gMmSTzyR4w5qDMOvuCx3cDWq8zpFGUhOd9A6Y9StAqOVTh9wLur2hTex/4SEmdOBy7eIn1c6HHs49CIxQjcqtho6/wY6clIS6jVMS39bTrwKXTgm5cr8uw6su6ppZz83RXMrM33j27L+rtfkHH3KLHVwTwPPR5qBJQGdS2oZVtmCzDYPiuLYgmOu+KHXkXRYutvon48/njg7966/neOICTO3eMLB6i8uDbAmenyASOe3CU9y5BVzDpFEzMi+dYlwtI2TnP7SuYwhh+Pmgv8XuxO7MIesakL5UveT97Vt5sN3vxNSznZGQViQHuHXNe1z0OYytCHP2GkXaK93pyQjC4QHan49u8MkHK5IpuQ13RaYHvFDtnd6x2QmsastyO5Vx4QHjYHfzk45OkfIAgA0X77FPebhhDnCq86TFve9CH7N0qNiB6IaYq5LTXvXmkVYzXGPsEc3de70RU4CgcYQbYTRhwXnxrICRdNza1sjcR2V4wbtXGxPFgmlnAyMgK/skCgvC8be0U+j1Uk/f+2xSsAMNavUryzpVLUqdWRCW6DxvH4qCBibwexSe6xkiXUPGqNjVr33KGD3F9cpQnkCHUqxi60d1pjHGxwZNg1trWvbXdnGkrDPmcijjUJVu76GbbSZFcyngZm90XR/l4z3xjvXDieccnEYstNmVeksul2nJYdsbKPd16e+Re+6uHMtuB8yNdeB6BY36FUnqyKziJ3vPozkFyc97XVqOakd6P1TWL0lqBInHDjTX41LZuou3F20EsY4t+/aL7L97TX16kN1q4k4GvTxG9GBItyYjLLJMYM9MlDoG0jdkUZqdJDnpiBp7jcpRh+3LoqGcgoNezD/298/D0gcN2if0I5MSemC0Jj3N0IM6vnkc7xzFnBci9Aznz2p1vfgccBbxELyf9YO8r4Bt+Vg2zsWLc9KT7H2fFE8psqmIkTMa4AtWvRMdZ2I1mfND3FK5OhkDQfvUjwLcaLZAFvAN2FoGzWMNlkl3iALqYYYOXGcEZ00ZNQ7Xd8tjE+Gm+OAo42n4Jx8nNYIqAV5+VH/Y5KcarO5Wi2vULqqq83bYxXSD9znIC/oLhb/ldFNmDKYColD1e6EnxnduP2seX5RE+cWgSxBhNFStWmNj3PWrvFj2GedZZG9HH16rtPSanx1JQv7fEjx4MeN5p0bgZnliaQLSsx3YhoVjVaRqH8/IJlOCeWbBCLqfHdYr6Em3p4UL0/NFHi/VS9yftqukGPFgyz7sMs5qSMEBWSyanwFs9cxuukih4ER0Ws/lzkZQvV+OfJKVfGj3es2vuTaav6Oxpsr5PWpmHQjY3rciN2TBxxr1kDHqtxGMCfh5mMPRpw5/Ugb56Z61eyvw+tjfY0DQjPA4myXNcbZiWZslpiaBqv5pPwBzGXp+x+imNCrM18u0rltJnqX90p87xLU8r101E2bbjamRguIxkZ2JpO+HEpTTOBqSuRLRydY4XU3F6N7vvqqxfCGEwvFfP371hDs1Mgow6iXX25aDmXXyOL4dKO84w7exMfOVq4TjPZxSgY75iKfydyk1on8x9q73CqOel5IQVVSdYe6tZ1HYGd5XRgZJQROyBYR6KQOwCCvtuYI3JjxcQL8ZfPZH7Fju2xK0cPnvyxit1XtWXBNz0zHVAFY0VuVnR3ZOVwiM0h/4M6vZQyus9kwR0LcW3IuJxTHpfdku3Ew+HNQG8Xq3zGiK8pMLlxC3Jw+U9vmycl5VR8xVL6Y1pb2q/rfamT0fTDDSrmNZhritsZpFK+roC8rHSpx4gdND1XBM5r+/7ngfuJTkYnBO51Qx+K0Dlh1iBRXK2Hqf2IJFt777BbT4q2UBQx2NcYmWDtsoN0/EZR/nsb0Vuj38zhMdWTBV9OuOJSgAggOPJ1IRnbKsdF0qFHUFteHDBdr7e07F7HOXdEAoI/wPd87OyYTd1JjTNFZZda+L73I584PFSG5pQwWY/OQZyuTbFHDCLrzhK7yPDOOYP9riTUj2uE50xiAkQYOacZnctTrAEbPhAywFyY59MVFYNy+iVn65l/zywuLcH4z1/8aZLKtcEr5we1eZ5sPspV3tYcbC07ma24xZHhjdfORFlHrNgc+bfN6eUMvbVmv2GNQhFbfAq9+j0mA4y5WXzw7iSWOmwY2FMBXc4D2pBAu1rJpp8RVHI8/NG/snuXf+Zmek9trngfM10W8BcWc5rz9wC3025XVwFkI3lCqj6+Tg2+c0c3pGhB3w9vZMNMsUAFCQ0hFNkIzjxJBhPwdaQSms9mXYT2jCv7NSm4nV895d8h1HeSWof4CzQ804X7qUX3S9O+aSIleh0asNOwCGSQIVYDfuySHBXevPraXYyBpy/KArttUy9WyH9eNy5K/M+bipeaR8QfPw+JSiwtoNtlGswGXRA1bto8BajI2qJYINftzC9VJn8IyZOgAlmcBfXjOyqdU0q6ritFGti4DStZa6bXrZRHb7INdl9SJ8rfbaG/eSRjzth92Ou3F1nZn32yjmLOjAdp3yGix9ExsRmf7rJLjYysl4LWbj4og4gnB8Yvd4j7e8YuQ/XwncchtFamszqW5XhMGNRlg1nOxrIAdef4zVylfk6vHkX6lSS9TjKu5/HjSsL7y+gHUtIIcLv7rSJczSDO0NsQPwsSwY5huLJ4rAPzI9pU19xlPcMT7ByfLMNhTkrsyQtZj4n2qcUh6WuO/GXm3a3LKz3bLJ18oetPmou6TvhoQdSeC8IBPLA792VxVSSzmICzBsdveZQOU5FOsdwUwk7CvBevLy2i0t4QcbV+hlI+XgicOgI925Jd2LhzicurEICI6WJO8ORUxIqUHqG7TzGIKxjyeZwjaOVFQB2+gqkvIB78zcRf9A7Xa30xvm0ttWcIPbdhE4gsetu7WAI2hxoTThboDcqGdpm+oQ6c3zpvw4L+PHB3rU4N24sRJUnaJULiJ70VIq0S2lPeuRLLjPlJ1sq69V1IJrRBj6ETV9ZKbiXlcNaPXBzZ5RRBaMK1K5YYq8mO6zrvMh5L3rW9FB55yX6bZd4Iec4trVc9ouhvOuX3tBwa5Y5iPQZB+IVOAgvxuo30EUZl0htYqsYiqoKw1edgs7kLHnIP7NS+hDm3uXieetaaZ63rOzCXdDCCQDWNOdynnYYjilJd85hPvZ0TGWdoxoknIbyddnzerE+jvst/m4cJMz1pZZ529x21dTCQhrZ5NZEQnB0SgnT1WY5NIVoOsAsZFl/JqX0mbEftxMraFEzAXFUVtqiO4ET94CNFiJv89gM5aGyjAc4SmlKMW+ZXJ8khb96QeXj9jUCeNWOBSs5wqhrmFY88FXmc5Wi7KD/R7lhlLbLVlzOgC9chi+S0uel99Komz2z1sEHo42xa0aCriVmNTqFhyB09tdIt3UC6y7G6PWMLhfiti+S8uzpSeD73pfONx4dZssJANlmwuHDsXNaZ71JsvnmR0d8b9Pg2DAIu5ST8XKt4xdJYb2It7fKv3kVXNKpRtHrxHchAJN7Jp7cEXXTBA//OADjtsSVhOOl6zUqZtcvkkJ7fVRvWs5vDbYXy0DosQ5ivyYyixzkGPvAebyFRuuE3DUBAbqGjY/7ttMyVflFUt5TxnkfYUtv3Vegs1J/LG6O5+hBJx09LaGcYplwzpluga5ztql4HMwuznPV3yTl4z3HthfGv1533J+g5gIqVLW9uKkhAyDNcfeABR57z1Gly9i8MmGtVc/7gqv/pA7vl8Rhld7q/Va/mBRVK/u5LIiuG890mPSRznM+x8rnDR17BiK2kt2s2m9MWbp+rkQRgWWenH/end6orfAK84EWwduGJAIaMp0U5cTsZsYh6iHP+yTNIVHwR0l1e7e17ZcwHYnA9ZP33ciNQArw1DKAwAujE9yPKOE1JNF0o4s/2qB2exV7CVRciOMW6tvRwkK9q+13+9J7kAf+D01utnY6z4SH6dRrW9q8HCZu2qi4z9OVHWz0gH1PKx3ZJ3cg+NU38x5ojm7Yw7bPdl2PyQh5qHFmOzX7gesp6SBOXDFfZ9ybhEx5Xc6LN9jcF0mBt0TBxhFlGM7TDeJ1XRTgBi0Rjid2uDeF806vQozeFsWvuJx7wyZtlTMPgDjMn4GUxweYHSKPPhDnDkvZp95o8JByY9u+k5DZhE/WtIrbfKE9oOXKZ5IJmGSowDF8Yt8spZdd9SrD7jfuXCwtJFzbuZ4OzomakpsPG7cK0pnw5G1CLZcmctF49/B01fRuKNoDKb36qvd475X+dya2RS58yXP2ZWfD7jYXtS/8EuOZynbJGVh/lZvF61iKge9bzVcg5Un/HN+/QYeOBLx7AHoAp7OIxIfsnb+Qk8YBfcHKLXUiVwLzB7mUPJ7fmUOdpTx7CiP9eL3uZYooJ9cxqWkNIeTl3KZrPIrcjkOPUnl3bQeoPxn0knlMWhfHp++clD7HrwvoLmnvyHScDDsiU2afQ+n1JlZpanFiAXcI5BaNRXiLUOzXSn5/h1k7TXmCgnnhj+fzie/0UsFIDmshYj6GeBrex96tGG3ZK1esDHHNeD8HM7WQWPTN6FN+0ZRHv8L66MnHfbjUjZXC6nQfNXJdi8egzhauqVl4KG3JGbR7NTFlz7ko7jzHZZ7DVyzl+Z7K0Afk3ovgaQOMW8TZMB0ELXnEmZssr1UPVMTFGaSzURSbvTmCyB7fqgx4yrvsoMuKx70YddmByHkzXGXKStSZET0M4AL3ic8Z62Vqy6oS2Se3NruIRdnrk6c8O10FZL07MD6Lgky0DvB6DBTsl7oo2jqJoSqZtphZL7SYTkw0pfO4fbY87DzlH6VeTI8e3NrlN5NE7oV3VqwG0WZxyZHjSezotHECklLzJtaFxO9gSh8Zyd/AeuuStpIx+G3Elu/raM3idnaYKxXSLJM0V5A105mFl8PsV1GBVRxfRIW/pzGDjOkFkzfSbBrF2ioKTPKiqSp35jSgkcWDFLuNpieFjjgtk7sMq7s63qOLO0959Mz6XmFIyePOTHCx0TB7iloLrpmkdgF2uNcWxKoEKa1FDxR5bnBokzapWfHNU9CjJ1Y8cB8Edufh6U0t8erjJhzTQEnY1S6s9nk1q5TT6dazeY3sEl2zq5mIW78ufPqPZ/g9a/HeShMWpxxwRkWGy4atXDjbme9cWi/2BZ3I8cAkOCqZZ4x14fQrmIIAxDFIzRfmrxtOndfTLmzgwwKuZzHbYQ9kjpHSIcatLfIspRG6gtyxfmgrn9659Z0QgcREBChr7zl3J6o7RKrT4ZUql6/NCD/QfQ1iUoSO05WiYOiq6MgDrvxsfHZ+/c5K6bNECbAhIK93xpxswo/H6N/+qDLHQam3culLezMXENPAADekvJjABg9nbVrJF1F5vPqkrM8wxx0X2C9NJZGAn1e1g+e6AO+/BsyE4jiXA56iR/PhjpOZwmvZls9oytsxwbN768AbEa/MmppHaapQ4x4FzSRmEHpnY/yQBSQhjvDgggFhrbXCh57Id1oK7g2CeB8o+sAf/2KhX699ehcu/bny6f3Xe3VP/2Jy+L/DHPB3Q60H4o8XAR/3RwdSSCA37ojyTwZew5/Qn6LbVPrP/+3Pe//n//zf/mJX8LfPR9H/8Lm/f/7PSxjc+p/+1//yf9r+M/+XISyPPz3/6b/803+zef9TjuDt/+vzn//pv/6T24ZJrscmZPhvCb5Kpv/6+bX//OfvfP4D3/n883cWJevf+b5p2LY/gVickjrs93d+vrXDxR9DkvZH/9YfQs5D3tI//yf4kgjf+J++dvG//dPno4BfuBPUf4b3b+rXF/1f//f/+rW8k2HPSf71J0B3P8HXd/+dD9E/G3yEbkPwGf5g8f5Ff/vUbq/9x7t/vnf/vfGv1//3P8F0WEDx9Ce5yV3a9Kd0ub95Fo8bn8cFtccff+9n/Z0P+PXM/rd/+vz+9xHE6P7H+9sH9m/+AT/fyq3PN+77L9oufOcP0T/A33sy/8hHiLD23zt4dz4EfO8PofY//e82/R8q/uUzgI8HJvT4B6zmT+gf/xD/0Gt5b/T7kXwj99/9fEGmHOw//f1P+QWyr0efugGCqN9l/2Eo429AlvwG2b8Psn2jIJz/CGX+5wXZ743/BtnfIPsbZP8WZB+v9xC0F0NP9PxDdfQ3IPv6DbJ/H2SByXUJ+B8OY7/2/Rtif0Psb4j9W4iln5MSGWHPJ/nD5Oa/gdgn+42xfx9jn7D/fkX3Hw5kvzf+G2V/o+xvlP0blH3izy7BhBBOyB9OqfsblMW/Y7J/gLK4x2Uf5D9eTPZ7479R9jfK/kbZv0HZXpzeC6bQ8/lum38PZdnvoOwfoCz716OS//OiLCN/eZH7G2V/o+xvlP2Jsu8pvh8fvcNXrxN8/RumXbz+MunidTvl4t+z0+zjRx/F1nto92lfHz2F+o9Sc/8o4eL1L50O+nQ5r3/+ckr/0/ub1+88i9f7vf/2Nb99zW9f8+Vr3kNke54sxpQ8/ri8/o+yLH4j6xtZfydX/EbW38j6G1n/AlkRIriPSCa9nVavjfoHUyt+I+tnWsF/+IyK37j6G1d/4+pf3PSxz4E8PSpA/njK5B/mU/wG1je6/E6j+A2tv6H1N7T+BbQ+GO0DOR+9YpJ8/GHR9h/mUPxG1jey/k6d+I2sv5H1N7L+JbJi9h4i/uQfT4R7b4J/NHPiN7a+sfV3wsRvbP2Nrb+x9S+xFfXuPz05gH70KrabV1hP9DvU+jcRAfT6zMH7j4at3xv/ja2/sfU3tv4Vtj4Zx716jXOGPh6vP2ya+reZV/R3uPVvcq8oe//2Hw5cvzf+G1x/g+tvcP1rcP1sU/8gH+SDsj9sOPs32AqQ+Rtb/wpbv6jbf7yA6/fGf2Prb2z9ja1/ja2ckF4xQMnrg774v2UNxRfU0r+uivhX6yg+v+z5mYL+BDL971NK8fyBEerDkx6kjzF9PG80KVUkGaSS0sPVhppnuqaBJyqtSpcPbpl2RuNGl7yKTWZkhtO9m5TyvsLHixKCn887TUrPwc7HVBiPwlhpkT0v2Mohg/Xj6A9/kHCYZLFaglgbmNrVm5TSHwz1+T8f+IXe48huNPGXeGDOVDGZnMpFZRjGVFw8pGw0TWu0pOz+QDxzzN08GNcbQLMfHy/+4M+Pj9vt4ce4xjCa3XkuGlqpcnESwq5B7GpLedPRwsuhxtsWS9ZWj72JP//x/zD3Lki2o8if5l56AWURPCOWA+IhJPEQQgi0+nHOOZE9Pf/uHlWN2cxUmd2blZkVuhLg/v0cf3xzxMf0iN+f75/vJy2tHWkYb6ZJv6+o6Y50CDtCTsm7FEpgieANF9gnuZFzMgmr9Hqjb/L1w/Coqflm6EFb4bXcsN226pE+p1sueJd4N1UqsXuW7MxFzW2mSz5W5PtJTHlNVvvX7/fXz2g7TtDXmG/8oFOy4tagdPdq407Utom6ecK03xkJ14l2Ge5JXG4la78amuzymrPwr5/XDcvvF8OUPft083zN0oZovSETWhJDYcXHMdOOW/TxmBcxBjnYWO/dh2icM68ncfSq0eL8+3u0433wTpPegkXX2nd9zoZRhW3cWNP80N5XxFC5z1PXSFrG57xNi5Gvj8fGMPfvX9jh35Q/Gcp66XW6bnvPQXLZ9YSJNze/eMj36e5tNXMiDm3eYnbbxVLmy+uVvjH++vkZ78NHC4UHr7SypZ6xJtk8pqYaau5zVUZG5WCtK5v7CWfZ7HX2ksh4EkdeT8Lo+wfId8zkebUwfjABSLHOJD4JtnmzMWUB+0vtq9STnRn8fQKLdJarHJi2KTqxvGa+wJn9AdsL5uH75zWq8MmYCowwKdtdl0y5laXTpBwWQd1nKwLTipy5F1yw3a9pI7b71zvRL/hmYyrBL0Lf3w9aZy8oNrMK58uNU2G5KL8WLldHkGSWOpxmFGrIplkseWzwcu9l+iU/P6+Wbb+cfv0+mfmStNpTypbsy14K2+49NH6zjGRyV46wY6RctwP5QtlFsPbvZaLgLMYbfSNYJPTA4EW93zTQI+Gj9Jt4R/ym94tP+T4Q9a2eDd4NpTSVDPbDZy8/h2lMtvr9IeQXTOyTVbL3eiwTM0XPB9gCeIeV7j7aO8xsCRc6GbKid27qYrLXk+zltR/GmFQO5/YHwXN+/5fJg/9DF/8Iq29RhiMTwcHSM4yB02ilG1npvffUS0q3Z7e8Vg2/5vx60g/5hY03Zmsz8IMPDtOFqgADOnfF6TZvR0mrUuBpr6KvlSkqIi06scjIUVtVyZf3xoOd/cPI2H0/v+TJ5I196jrFcplMrHcO/CDYm9yUPa2dzBxwm1FilKxgLnrV29mnlyH6BoeO2ReHp2H4hg8O7e12lRGAKK5338aQuGVlbhOzua1fjIr4dspe2J4uL6Sc6jUdGvYd+HT0RceLgV9/YB4md9m0JWvKXYULJO4ShZsmz7fpuHdXWIpjsjbaZ+ATX0lYPpCCEP+zQk8G2mrSl3U57LYuvcqrqhM2XmfLOcvJ6vPaDm41qxN1/SB7hs1o35ACDxmjgOkXmFb2YJFkVrU3V9rERHIHurLcVu5Z48sqL9/nvp4Vxf0WSXh9oyt+IIUwNkYaUfT1TZ68kZikMZymrKiDL1dPi4IFE7E6rFGU17GLJS0zT2zSa4AlvOsbUr7YgKHXeX00ABZsnFfz4cp6A6nA6fSzxXMkplbkr34eyvUorLqLMTiLSqt6Q8rXaDnxhTn+IV9P5ihvpGLC0c2D02Q1ZhGo0emsxRIsYHsbRKOTiWO0+NThSd699jccn0EpaNRfE8IfPGnNxOg0X7ktQdK59UWaySrO6WlwMpmGZZM30knT64hTn3p827tBq/iXwl4AZ/PkSb5KvAo65cX1Elu7zNpv6qRo954VTvtyO9w0zpWvWxzs7T6WdZhVIFYKSPlopDteD03FOteMhD1TMA7IlHW/+rqfFtCu0Jn7rDjrBefd5te8a/wv+vv7zX6+4ECNBXvy8cJcUMRHdQQcxlm8CgXUcfQH3Va377Xz1MK9MosXjpQh9/22dwjBDgd/8QUb4omw6PAnLgr4+5JuB5hHAN0es+1wQdc978EFa++4NBMzCqxd4f3tXoNyfl/sCov0wM/CcrfNiwnvXa163jMmsm53uxrdjhXHhQPV6qVPIm5TyH6RyxtSfr9+yBirjQDBAGAfeHTwENoqdB75UGfejWmHS6cxjM+HUR7EGTry6rpqKNkdlddZAo/+HrL+GhL9bBCZ2w0CRLzh5y07IUKjtqEjiInQ5dIk3K1wTwH9Ni5K29zq3k+C13gNZn315Xpk8abWttvJUxi55wnXRUmsHTrXmjaC71miVRJ30qOcYNqnrab5DZNgGkDrg6iGJz0ZCDVr6VRK881K4OXmk6nbRJauF71l5uR1L8e5NrLB0S7kKCLu77OEv8A6fH0j8kXh8D6ZUr+D6Z6LDGlW/L6Cim3ag+xsZTksO905rBO7eQlIOS+8QuubUr75KMz9oaPvAXsyp+lSbS0Lx4mjMrdEE27TbeZuRbVVu5AooepcGDJx1uBD3lPJgVIAUQaegAz8RkAqD8w4Wvbt0gE23ZJdoNcl6VoVC5QL6bSenaF1kvCnaXcFkkxme28IRn7H3Fyw4XCmHsAkLH+jaqNweBsu5zkdrLEVT2Ku95z3tnvV1R6xpvd2KsNIih9MGXNZfxnhbAyVfmDxiCu88RbzqkI4psoB+hXwK2fGY6LWLkNeZCC4en3IoqR6Y8oXH8KMjiG64N2fvBK12nkped0PcsxMEYz56SxFRIvLnhJtDZwVWpA9boB/q9wfpoBHB0IGfwu/PoilEFEW0TAi2wIy0xq7CrbzS6jQE+6UnQiYFk7teczYzFvv9Y0pIJTArIInZBTjB7YVuA5nlZd8yyDJQfezo80B71d+2HIgcOS7NKcpq51Yx4nI8qKHLwyoP0b0Ukq+n7CkCHCIKikzEadISjMQk3nmJQOU8KNmj7Odl8taT6qr8aBWvh6Exuzcry9ALwYb44nBExgv/ej68Oe0pPtS3jvWab36MvG4iQRKsBIaMWqndtTP5xtTfn7QGAQMrok9indlm8FwyS22EHcs1oXtFzMmBH1P6FLMgqq+yLLoU6qtn9nZ9Amm8LER4DzRnycBPFrdmZWWEzrscqySy3lOhLQY54jpfOarbDNmYzAUFbq7fZL/xFLg031/jXjl9xOpBGbbMmNxQZflm7O+3SA0wmE4a/DMeTf33s7DIk5mU2iIQr8N6xjYBUcIlor+gKF6MJYcoA2HqpHGsDj0HP/ZQSNtzYtwHPc1h23qPcVm55wblvcb8UDAjMADfDjQf+jJWLo2b7TmKox3md5KBrGYxfv7aMKdKjWVA/X5jvE+qyLiOA/8oRQKDPrFfkAuwel9sO9op5bvi1J0mjxdmeD3MaGcsZ1VlMLBE7bVx1t0YrroeO6vB6F38hvnXxSw6Mmc+nXdvVaMqVlHBs72ClvXfe3gA53jJw52jTW19QaBY/vSzvoGry8ExDAmCP4S2OCPRl5LTKr1TINkVpvLOLuZS9O6xUyCIb2um2sntrS1aca94entaSkdPQWGcv56DTL9v39S6JfQ+QJ1AmiwzOd0di8ueS97Zz0SlediFw9URmbO9Hqzmt9fb2zvga6wJ8AkPbAPyrq5sm3NTs/buRStq1CrnK4EegzZJE+c9JXw5hlLTbPLn+93+gU/8T2mwAJ6PYnahBjWtXKSGckiEOua2eMau5uDmhSa7tYLGLx8+eJyyfux2vdpAunyO+KF3wyjJ+Nzkbk6EmDewgoOA5TyMNpzv7kMsESFTVu/wr5GcV+rRFRMEb0phbw8EhsGFmzfgyfNS7jutWa5sLy1Q8elarB+ynYvwRgulMiTT0juu6tLQXdwb0rh33iEdRkjryj/k3hhicfKYtJBVnkrvqOTLksmmi3LjJy7YzH6jO689vO6QCRy/j62XwjO0BdFv/xnTNh+YMapChsJqw9GBZCAGEkKDmKWi4+INg4ecto17fcO/1wXULz2jSmDwwFbMYfD9MA+gPHU81nUpg+HNioaXSZwVdMmjgksRHP37a8Yp4nzFtzsKSZvSgGFOYQz/+XfsMEfvBEHjBeoXGCribLLpEm96X1NOfZsPMgGhHq1dNphtZygDV31Qyn4F7MvguDTsSdWfDum/SaN7BQUnwTFFEG5q3l22OTlXjwj+sTj8m9ZT5xjdIh/bnzAocMvjDEQgQ/g4ThypHXvfUkt82mj2Z0zVoxmhunU6G182RyP1iuqpnaBNnwHUxgHoQQuCX+BRHvg0821bNcR5kip7x0b0HoTk/yUZPfR0yi9mpycI0KeLUJWENLvYArY018QF5yg30c41Ir383FXJVDWINXJuMyaJgk4XtAUThrWC8k7u6rprDSV9nPjA2/Cx/cDzOMP9sJ99VLLZAOIPda4v8+8XR3rwq7dp0Pc1k+C3FJXsvlLtFCPN6R8kWEWODgM+ijskJYz55o1RbgD+KxZ85VRvx+wIeRS8I4XSUnNxPnQzluL1yjlEUrheND+uPv7+n1ihMSOwELH+Qp55UgQkIDhnpFPM6hns20EmA9URmdpPa+jZX3mj12FUzTulr6Hy31y/xeVLtNql3lcbKKT3wGfANZmbcpt+6byvS4h2mQnULZbM12ufzc+oF5+x6uxR/OA0+Jo9W62jhzRyV36ix9OLybP0ipKsrdHoCR6wBh7pbrL+IGUEb0Dg8pAyLAH2y7Jlgmf0j6LWI9Fl4KWDH6wEFZEy4j22HsTVSC2rP5AZ1SfCx8yooU/eARb+RNdgebjPMnZ+HYxxCtfBZ4wbLOZnBpOlLqoRr7vBmBvmc5N2O1z3wObmw/jgNmzWcphlk4ZjnfDgb3rquTCuW9WJXTbHQlWQIPDUoJUKggFwUn43Pe8bpbQ1/f399eTIb37edAuY8hebZUnfiRawazhbZ4ZA2IJ9WLRssq0OGaRQX+FT3wfDXAAhw4W/Pd/Wd7wf3ZJ3TvD115PsU9Im5iMTdUhOEZH2B0ShaITy5OCeKpJePW570HkZyRL/MB++PqGw/vAsE5xWtu63Ku9yeGno7UoxGrmSVYHZgLNYiV7J8jdmTVPcn3f07IR7xo36RQo5QmGo0lMWwBRvqx7mOm4n6hWkhvPYOwMSPdNT6joYooDl3IY6vVfJIWObhHgKzCnTyKtm1gb2onlhcRQXfPdeWVhPwCPJdVauPgWS7Jqz9QjEB35fEdS6FB/sESjL/Lvk4m2oFFiOYgMXVUgA3aAmt5tUXw5dJsAX2tSYgptCfuZKryl/URSxu3Vzxf4WoLhOD34esHJTo1o7BaTjw7WA/T4OdM0pUoC0CtSaBXLFTAXkWQAfv8XShlNjF4N9cFjPIlwbIuYmWPWLFsVUqNd59DUPK0GIWbpDf7cRL1IwWohK+DMXywFbPgI88OTfn+erBOhq3K8y+I2RjXIh+LWdGVwwXsgS+RzbOCtZrJ12DEk7TnKv7wUsHmwK9jD4blMCjH3ZOQ1AQbPsIWFI7eY9ebXBdEFzKDZd7Yaakw17JZt/sRSfmB3c9h4FNz6gwfxm+hrFvo4YB+oOxy0XkTaNvFwnULSxbtjJ6VOduNxcgt105tS8CvZ6XdcND65H5lVVoc4ruM0btmliectS8tOTnlyPONlT+B3Zs8v6gy68u3cG1K+8cipGvoFsyc0JPo2V1/otq/3daBwtbVOHL5gu06CJTvQEY3fACdJV/Pda8pvSEHs1WWcfT98IVgAIPu092h6Y1hRpls5mQArWq4IPMlvzxuhwdX1MhaA8nPh86rKBasKpuGJUqJ927hKcs+7JAbt3uc+XwRN2Ivu5G22a8Lgu7bA9/lKXQf0DqWg71+A/C8CEp38PMmsaOnOG7lvwfI5Nb2fWK8Ojsw9T8YHFJE/4cWi3Rq42zXekr/DDvybY/BK8ELklzy6Og0iu90zddY6YsYL95Pf/XU3xDsRZjW7OioALL7dlhtv9rheH+/TpBhO6+/32OEPfHor8apgggI9l7zeGaWt4M0BKq+HVjPWc51mNO1Ld1TFOrP+oZQfQkYMj4zUqwdGqLA91sa2Uzc903bHtsOhYmdgAr7b3qJJx5QbMqzHUxgE/+vvJn2EqDl5Kc0n5q67OpdlWphx9hAl032+EdZXzhLb67pdZSqSk14yuZLxur3weNz4jOUBEidfIJyfpFZUcBOSLVicrOG+74dZpPM72LWtRvB3c0M4TuXckV3bPjeN108OxzhGX5yCmuXkwYPmwx9iBt3fe1pnWebawqHAVKzWYmNI3ktpkcRESqpCUaPeDwKXND7eF7wWobAHH2RWNNYz58B0jjXXJTlJaXCCWI5HS4UyaQCeTz0vQfTJ9lm/Iyn4F+HXafr+4UBfTz5eD0dzeER1O2BlNbqAC7IJpMt12b4GqY5L38cct8mh9fBZfDDle5ymHwIW4vdJzAZf22biPS6G44bmRa6VTnNhbruus8jM1aK5KEfCqYCgMdvfhQ/IP1AVhIHOZL9PbGvZ1nC6Pc84HR0kUY4NIPJmXuG7wWZZrCoZnecMlopXLfRu35gCtoiDSIc9MbK9HhxbaTwNZL2tADnOdbi8uB0rDcNJlR3TJFJiKS9Xpqc7prSR/LnwAbcHXh1TYP8neSmxC6x9aQwx5ZY0tdDSUdMajNGVAoCp0KzgShU340tfZDIfSnlpTVglOEmgZh4w3rSz6MmF4X2Sc/HQ7rDej7QhoKxoD3KWa3Z2FQnUTrtk/lDK98hm/aWgOEfY8MGGuFrnwIvpnLc9iGKZ0zwEL8/7JPe6N0xElaqXdJ1ua7O4b/YXSwFnAf4Wlor8PtgPt55NtVGAJZpOOC0kRrMI36cJxHqLx0Hv+S6bJYBkp+1gKvCbUv7dawuzUtGAfcphomgVTOoZN7dsRp7TWRxo9jO6CVQ112vfmyHX+qYU9A329YuhX8r5k3zJxa9zMnO9blrgC119sVhuardt5jvrYbv5pC/pt3AsN9JlZecnMYUM8fwD6hne6pERF7Vc3JEAij803OyVub2QRZI4ia7ZhFkx2pWb53VbTTnf0aGv35Fa8c3IK7fwwf5m08lTYQCnW4mrBr9gV65FWrYSCM/Eg3HosXBu72kPxS7xLy9lXAaDLYKP9ySn1dz0XHd+xXwCXN37DeqBkL6f3U03O9F6ikinSTO7lxr5lOMnwgGQMkZuU8Ye4r7YSbwa7C9BWhdgAY41bwh2YQCLRwOf2XWfK9M8WrEhWbf6yZ4dTfzwz7jKIt8g0B5gClvCPLEg0HaZXM3km0EUoK6QsyeGZDrItUV9yol4j1edrk8sZVyKgFZ/dbd+op5L8uVCIwgt+XL2OquDqKhukQV2iC1u4VmjKo5tpURe157z340PR7DtQKOPvKgHMn3d0oodVw1+ZwJ23Y233Qellk4k38GRdy7CRfemy53Vlt+3I4j+IgY7AmHQz4+yJUvRssdIjGMzOx3KqKKzb4dm5EhuRybobua4dAsszs7sl/eTvr5GHh64WODW3/91gdr/GPJCq1zWnHfBTwny8mgNjtQtcXdhna4dz2DhVTVJhmCKQp+AAPqhoPxg64FLfxKkZuHE3Ea/tikf3IGQPi3dPbpX2HZuOu4TCNyyozCN4rkurJGPeMbwkO8vBk/CT+6wFs+pZrfZQcbywE6+kH5N0+zXBJwS9wvXGVxeuKyZpNs1r9sn5AUGb+S7E0y/6JMcDrLOdm7Xpqg/Uj6Ua1xP6GKg94IG/FruawlNgKKhHQksPEcfSvkloGHY1xcoM/IgirdlvQqQ/W2NO+5TE8tdggXfqY++wnkqPuut7qfAPMwLr8vGPsGUgfqgLX4w519PwjZHuv2po73qPsyZ7YyYmzm1TpvbQQtcw00hKw+SWaCzlT5+ngQKFF4Jc/T7Qx9RCpm7u2xZZMxCqCZFFTHlewVm2SxO6copa3FYY0vFczD8+CR5/ZuRdy9bP2ko2I5oYD7O3Zg+XThtOM2Xnw3g5Ho1JhO9nNjzOt1vSkGjkn7kOX+TYWYf2Ifi18hLx2hFTGMukoBXOv3m8GZvNSltyUW6YI5NTNw5vaotRiyFjTwlYORfEGYPXolXF7A9bgA7lnNQ8MPuWU/mXL2NSauKd6Ahjcet/nUvddHiD1JgbWCpfge/PkkPd/VSYOvOttqQ0QUe9dzFbc0+8VInTffbRjzx66p1V6ov4ZM8Swftg7el9Ae+4IM03UssDqveCCyRlMbShXcRTr1iOD0g4GPxZGr70QTYb2fi4d9pKRyj0UYGlgh87YNXoqjBn3tLzB6IasnSXLDbjhanKPS0CC1vBxI97BcskEIbJfZz4cPGgYWXQQ8vy9B2b2TtoQZeXE9LD2Rr67pgw12aEhaMTSCpOPOe5sIaw+0dTBmXFWwY1V/8qCJGtwmUJHPOrNdBjl2w1E8eMl1mvG2uXOGgoJjMdNZZ+PmaXrmFryIf/AWAN5ImQQU+sHfMTm0Ff6PIfmo0FzP7uGyuyjQzesbMVvgHSpnNX3Gj63Ffn8QUMiKt8DqjEAI/8EpTOEqc64J1vrtu254ynI7D5XPG04bAMW1HcCvmRtqzYlbo+zaYsx/2irQi9j1uLh5YB0IAvXUuc86nBERuer4Wl8DRRZQbB410HrshZz0vcF3onQKK//WZb/SLAfgfZc82y1XlhqQ7ajMygTfD7RFx7pNZkFApmi15s4LGlHc/ts7Zh1K+Meg/zMGOgw98ItMziAar4QseEw+VguC81k7oYvR2YACKqvmJqqU32hlmKk8fHuIvGz6aio67iwcG7z7ZvBR9+K2KmuGjw97K25Fpl93C2syOYCJ1bh42pNg00dsHU8BTjJGE9CEPUb6hCYzoCo4pC3akfV9dhJ99CGBMLvx987rSevNbwt8o9OCfvBQ6EjMxeld/PfC0dFnvkG4jpq0nzlrf1X6BiwJXtMc7UaZDPeV5aZaWYy2Bok8wZaQufg8iAih/5NJlY2WEHu21t9U4lfcaVtVuGi8GDtAtR04dLwDNIWSy8vsvlsJGmtL3SGx9wl3kPtOc54snz4C695p70/jer3Luxd3uho8LxGB5n9Fh857mv3q5Vzb192uG15N8BxIrOIjV1roIMUK64e4Ujq1Qci0GtDlI2xDFLJdtuoLBpP1lpYDOxL+wQvQHNsOTDA4ic/Vg5XBa2oZINafOjPe1m8kkx5RUvNtZjxyFtuQ6n+EdSmEjzxTEGR5U9ITwJLeMwcIAQxik98g8DookQGN0Cw24IJS/atlgSxLwuDec6c/F3AiljJvTUbz75N5+v8/FOMzIuSJ4OXzXO5VKD7mBg20uUjyDQWIuqgmkjjb+2P4ohfN3qtK4gn5SeqMRrzNSzEzTMuV6NXwYzUcxEd9NM+XSZlOr2vEKaNEPY6dPkQ/Bw+YB431RQsh/edB/XqD936eMvsqsX//z4aC7/x+UaH/9fr8o+4eNi7AntMMvfPWiYHdM9upnJPYKseBOlXXgtJvnAPRnazk0jg83LfZ48dvI+P4akuEXpDh78CA73ZdC3ejZLFay6wLncFSxGOnFtonl9MkUXdgkkzr25usaXg8CwTDeCM7lmOT3wBMQWKC1IVMC7nkndtqKPKa58zqpw/upZy6HRjb9pheIPODfF+yQl1QFe8Z/+PfXkzwaFSg9j7RZfRGlBYjFy5zTpjbJD9kU9h4EZtrSfneyHn71xwtJf8nPEN+ApL9jHz/AN0UTtpuLsqpNJLblhQg+kj5JQbeXLC40kV3FnfEa5YTJiGYRkJGc/IzaEEoZmLYnwhhdE5ULSDcKXOOZNRRwcXE7rTgunqoyucMYlKjvC1jSmb8e9ANbHpwoWM+RN/HEQDNQHyAUDCechZ5ylbm4INicYnVWsdDyec1q0WahV190fofvR0ENmJYvhN4ZLg8k+MbLHnd9mmv3G4kU+Pc8z7KYtQIMm6uQedtn27eFmtR672+f80PR9wjH0C8AxSe5IF0dls53wOLoJ751O8K9EyBPB1ueCFq7XJyfyN6xDhfIIuk+9pl9kb90nUfFcDmdIBGskldgyEkcMzieRE8h962WlmYSSFJT3NtBrASFmd+oQ79fdnlcloPxfIC+YGm2k14AnTs+tjyFWiNhoI5s8JO/3FmoszHSFWArzLPxZ/2EL36GXmXs5/vnWYma2G3jveeDHfX0mkU1pz1YOa9HRQ1Uw15Ed4sFNgk5p4Zn+r4LA4swSmrGNd8TtTo3i3Hg5vBqpuBerBgxbl1klrnPe5jY7cxpdF1B0K4HX/38eg4Z96LsC7jgKSbu1xbCnP2qdBadU3cJW0+RvaIgx4OysPGVwjxuzsmp1uw+mAgLBH4aRBf9+iZPDOvq97zWC7ScrD7p2JUCpInrvfG6+QlJcwcOCB8m5GhAPNtPKJC/rnvJFzzv95m7XjMXJQg7nXBMaY+6oAPfuU4YzzKoY1Gg7PaEQ/e8kote6AUGXy8lBFiKh8x7cmNJ21YYBZDvfCFhEycSkQpv97XU7Wosa73h1e0n7hoF4H50vdbpmyHMfoDlv8FtoCdXEgtzaZnMCvhkb7ts2tqJYsxW1KJKrp/So/NoSu+9dD3524W/pJNv2OOjH/fX/6Zx7P/ZisfDRXZZ5peI5cxWd6gW9MkEM7noRlfkZZdAWI1MBoP0e8MOABy8zO8PhXVi/Ik4voU9j6yn3U3zyeQcNDqSMkztpAq1m7oAbke+o3ov3KIGX/S99wh/gdso9HtWxLrUJbSJE6EXnZImOKFd62BmWkm9bE03Ace/y7JRZUA2g1l/vxMgCpxbRL8pOA38wLy2NEWte1jGXVHJjVYAinkDQZlCCq2ZixdTuLtjn0GntOzNm1MIbISv79+xKR6l4S5B5cbwJKugXjdtEt4Q3ZNVdkrnIhxaOpbLOvE0XWY5iEevB4Fp+P79/YGXGUOGn5TlUlzvNQNUXZLQrcB3A5Uvj6WyGsh0jUBQvnOa24Z95p4H/uEUOq6OCEghyp84W3XuJ7qk27ZZmDvnW4O5q3OQ6t7xUsPCbksXD27f7+ZkpDL9vqMCjz6GJf3Cb+jJZVg7GoInuekeQeJ+HXexM2WT27e4WaqDdmUjSayynGTa1/yq9wROgTP0TX9/KWwI9iRDv3M5KS6AfK1JpmYA8ruymA073U1c1SGq8/a+XJssMz9QRm9OeRVpAz984d8v9sTX4qXVc93ojhyX2odZS7bYZVFrjFfp2PN7n5vQB+D6PB+XwemNDz+jg8M3bDz4ct8PFmm5t32K7Tg3fljb5WVEvGclNqqXM1yTXEm6VZHTquabiDl8Cmt+QAL9/AAWwfvwJ5mDk+HV136KdQN/jsR+dWyKjCvOlizyZP7CS2dboCpvEj4tf+czILBDrwA+YqN8+oEHXInhduRmuXYT2Wq3iVWJkZ+xFcessdTrZbdssL+EJtMHUwh5JYN8j6Y1z14pc7rei+VXB8vjmD+WwjbeUFhlEjVwLxNtZt/mMqElwp9Bv7uh4NdVzhd/tfNATxKevMNB85UAcJFsZr6lzHWTft7hfdiMmInTEeDE+pg5Ca6Jdw7zF4A+RV9ARWxo/gfcahJQt2AbSCR8I7CgTHRWjfWzPrzudvf6CFXkpHB2iBuU39kg5JWeMeabvVnlwTrx6Y7XDI+xPGegg232RuvF7tN2wh8Bj8vDROrZye3YFOL5Tq0CZ4Eo/fmFDcifKbNitSfLXQDn2WqmzPRCqtmt2Hdyatr00qIDaNJLVufsYV3nDyJ/UQ70BSCOgcufkMq49yJsBTGYtmpGWlBaDJqcIAtPAhAT57jzTWkpq3WibPpNKmAbRmeKnxHH/32SbGfSXfcp5GNkpDJcTARPJA92s01elp97xNilZs5RvqjlXMm7bv+b8lfeKrhAEJxPkqvULFd03su9dzK2GFaTM24xi+K7ppvlfmoA/T146Uw4/Hy8r3TIOwMO4VHK80seuEDKieLkpJ4Awu6TtwiZOrWNuUUkxd006byFc+uXWhuFZXX47dWB+UfM8ZXex56kuOyz4EbdzFQwDfukPFvLLd1+BTfTe672ENG39dSqE5LWq4TpQypfr3qKX3gf9gQo5XVacm1OnsifJ5nVitEqtros0V4NNoLHMgaOIgXLV/a2undNAPrBL7eOwQs+anN2Kkz3ZZ4JqOXWDzQVTfKxXRFtwClJdFl6RILD9szdcvgf7YUPcIZgR1D2+yqPfNKZgvYzhvlIiY49fVHcweeJ/S774g29CK0gcUfdOTCmuvi6qNeDyChYHHlV32Tww5O6jbnmXXJGEWr3Mqd78W6yvjrNZ0udN8Y7J7ZD3eQYXR1Y/nDKy9t+vZuHPIk+pAhfDjgYBG6Sy1ZyknczUftrS6MJVS3wQelmCBItcn9e5h1P+Rk3IKP1yi94pidVPLNeMZMmppbteqWeTkePfDeXwR/0C9NJBcWANNEy7dlfhX7iKeD7xjxekOqUPUnpk3VaXHdBRDmBeaUHPRGI6RWnHU2qrh6WyPQ5rdEeau7xleIy4ik/o+IFFDSww6PrML21CHh1ivsss2dS99xc2PZ5nS2ikmWqiDUstbkTrBrt1yeewugI2X6qZZ9UbWxqijFY0Ji79dYfMoHpobicVV1+ntXG0pIPBQZYU2I80u/ciR+Cx1Ui/QbGG/D1IGDIbct0p8tURBJojkghVNlKsqU2xvmKkzhvvtYJXdu0SX5dnxQXhkaPF3CDFD3qUxLAILgNzxzpW9MsRS6O2zmwqllcCd1VsVj31SqWXAh6mtPnSufnleLy/UPYo+Ka9XBucWEkNXARQ57zbiVdAjirROnWrQYUmrh2boOnnJKqd1AAc4xBBL5Sd570ZUJ5s+u9p8j2YxKqOXKDA0zTPIEb53uSTnGJjqKrWGoCP1nMO5wCJ2hUYbLH3SO5UhMNB5nWzZjRYuNeVbY33k8jiMR6B+tUleIXYUxNVZ/t/mDKyDH4+hq3VN8/T/qh0G0NhwwYNXcVWYxkfPXgYmkBnW65Wcvik/L5aESdEaUl3Z+oF5gheCcgiIfFVg1HXbfRgm6v7lhniq91L2G+0DwhTF339BJTYCDXZFvrquNbPg95Dp4P8A7/PsvSuJcjotP0qK+0FeSu3fh70bvIDXDYdephoTpzDpMIwhoYl34CKoB26AuYEmP8hIccM6ncIGinq13nek2C6TSPRBofE6Lnpcqs4sa2E2To0WR4leV+j3vYkdMA0AU7gj7Jn9+PFXd7nbCBNxrX6ziA8Dy7wq4ciBh1ElSlnbcjm8Pd62Ej/lDK18ilARMBQPkkO+jG5LhQOoOvRV5ITTcQmNzttdA9q9VncR9IF4AI1vCszaI/Dv09Wp39AA89amK7eNv0DAiyAuad7FLaZpdqYEWD4KSTiNS0dCPYIdoucaddfxjl38w0cCBVpaQr7AEhVLeKH0dorKd9OzvmMyyUOxDpM5Z0Ss3J6/1Ko4nRS2zC89gTy1oOufvCu+Cx+9K9cIsNmBHJQOoKvR6wz0UK6+5PnPPJ0yvHExjlB4++TAQQ/FloMoPKnyRgPjczMKrodxBabFc57jD14+4XCKTCmE35DIuPyp3vWAqCTcAQetwfblp2y9ChPIh0SpU5Ei3cpW2OyjqZZbeLYhFPV9c1FYC9Zv5iKaPC4YNDDz4dFXc1OiZfjksHDfaoWnXDuhC9u9CMCEgbfV1MVbAW+7T35XPn8zUKFj9hmwfo4PZY94UdxIH6CjnxjV0IMzTFcobN6D64kqWrhULPcko01Rc6kNGIlf8A2vGHi7Sm0WbDYkxjWRbwFzvd90pBLxmry7TFOnp6KMq3O7e5pX1dPpDy6i2LfjmIpic5+teZDuaZWPo+5VxmBlhp13XOXvi1qAvOlbDqfDWAihxrjt7XCeOnf488A/wFVuhJvpOvu2RMSjnNglKy+05UK+DVZ4WY3iLO4DgCOX10SYFzXzL9BFNGa70RJ/yGv3wS0w3tnpZJX94njtXsZymzuOq8+eqVEaDaowH+6+bEZzjTOi8fRiEjs3hMy+WEPmDjA7y5bFvIYoEPN4tkt3k5jZqXuwdat+rEsR3U3HeuHZn1r9Uwwa/uySBiMHnWZwpL0OMdNjE925xvjvMlu5s2c7PzYJPZcF1y65fUZ8JcXDeXn0uf75GWNqobnuYo3ptcpVs8O5ey9tl40TbdqrCyHGD0dOIUTCDhqdlt96DUPik7cFwpBeX3DST5qNQK+cPu/JacazmBT/D1XDiG8znfxIjlVAtXZVqRHM0Jwrmf6Z20OsqRfsHPMg7miD9YJiDtuSSXMzGoEiAHtq4rWHPJJs34dKLSAVaE1ZPE9HDWtU+lFexuQsaDnraPJMu2xBhVn/opaK1ub0Eha+KoKJt2dDtJtDpKiy4HJf1l3ocJ4R+GyKd4+knHn4tx2sD8CHIfZZaX2kiQFm33GiWOK9+KBaO3YL8cqIDWKZi/GYXxAfzo5xsDJD9YpG3vM4XvbxnnYPOmiuxdCg8Lcdd2CrLIGwMjsY61m0iyvbHPnQ9m/PeXcvwDOv0JtK5kqXdLx76DbmZsjky0vm5bNKe7cgjt9A1Yc46XqytC8azifedD2Mg7+f4ZXcHQk2IhvwnKdgrHZlnnoLajd3IgUdFCEyYnQvmgUz3bcWuEElppvT73I2z05R0X+HQ0I3igaetpLD9KwMslymk4JqPgc5vBCBG72m2TvdFw5U7vgI6Tpf6hlJ/RqBk2+ffX96OcPt2FDhZcNmCrmY7ZF+zOq6lpdj3uqRIt8+JuuU+mYbqF83XRPd6JvjpTDO/E6JM7n/M8KgDuuA6z0fudYpPUSU3OkhV2zxdWhVIrsiI86iKD7O87n9HgjNPX9nuSAxN701voxNfkTNU8rDn0fJr98K66ex/JdcEfoZIiKVhfx945MPxrpAi8syu+nny6fpFrvwI6V5NnHIEr6bkjBkaOOeA6Jku7kdKrQIIDDZnC3p1XRt0Y/f4dlgGxJ5l2EoNuWS2KC/zRFp2lntI6iSvmZL3hC/x8IR3XjSn4i9w1+mAK5uPGniMw408ihYTPq+8xO3B6kzNFqctg7M8tG40O2yrrh2GgBjJvJXVc1fS58Rl9235ezcfwE+UsNrq77aoI74zkE7ZEkvgWAyePcNu9aFTKrWYr4r5cV6lmfT3o99VpA6QsGT2ZnvSSsfEKOF0jLbCN9qUGuAiA2AaQMLEEGo0Lk57cce3DVeHt3WkDTtArGg5u6Rdc4YMTq1sBdAvbvgGWLPY++ZbWDgZCghis3c2aEefQHoJlkzRtOt4JIz/vpOzRSBtEzAOndAd6MAnWZw5OqrLdbtdRpInL083TOU3t2nLyGeRl2LNfprR9IIV/vdKHfvFocv1glTZ7aCXbXbZMjp2ebtT63pItxwpq+r54J/zYC7kbuIyg77y/pRJho2k3rBKH7fD7RP5hfE3aud58kOLgJGAZ97uzzSuhNoRr76AsCW/eXjwwutNPw9dvCkLzC+j4h37hJ5WEcl9137YblD9AsRJzp+d2z/zKfC2C9jU2hQ406oY4tTXYd3scWJ9X+je8EXvUS9vqPB8uia1cyilXFHMN+VHol9sC6Bq3asIG2IpUjMgzpvlbOL9yisE+IDLS5J5UaZ/Zl4uzPudpxREshZ+UMJwnM9Og4k10J70tMx2fFq1bfN8AglQanQi+yffTwBpm4EyFE8WuPh59Oaxbdt6L4AB3+74sOi6Wha0BnN9qK+lT4ofoqzEcR+DThyV/IJeUuS4Nqisksup1OsZF+ibCHJYLJKgVjYOWRWgJKF92XhgSb0r5RS9H+xqm9qjSKuQ17UpODOdKu1mm27D9oGXR3q4gyWVokgW2To7NZrqJWNc/TBmpSqNikT6rUrtvP+372mrBczHLRuF3fWoU8AyOau2wUOPOaQZvH5urtNBPJAUc7QCiL/7KyHuAx43RVq3cuFkjy7I6T0Whow05FnY7WGgrnimQET/gAAC0figFXN8PGcOTRxLHE3GR0kHXCVZ6m7r1JzaklxNofmUTcX5HdpFH9/Cs9XLHdJIY6ifS+griwVmCV8JPbjUNravXOqnkaxOTDwHA9FrBJW2u1U7qDt9yjkZdRIWRu7ebTzCFDQnIhoD++X5Stz+XeCxxEw62AeEGDJmNVpP9vhflm12mQxc1X7IJm2/rCTnf8wNGuwPYCeOKhPIn9LAvhrI79rzYBav1Cn2IWRrp1q40NaJuOEAyaDfv1se+Uv++WsKDTkAtMfZskWb4r5+3dOQrzTWrq+/3eYHwRMnN/ubLzSemSK1Tb3da8ZH4h1JeFz6jd/ezUnqOboLTfQgVBCMqRW1tJon2xaddX7s8/b7sMq9iEemaJ/CJL0r5GQXN7PvrlaP/xNVuY9wPnVIv03KM1oP2FPNV5j1ngbgPUwnOqlWJC/e5TCcV7o0pIGV/RxHwiD08CeEJe4+JSdIfaC5CFnyS48KgNOIedppSjt4W+H67D2dOUw8veiD/+qHA+8PzgRX//XqSpbSzmMrONDAp9XdMSxHbtXfvuwqzimrvN8/Ogy3CwemkL/vJS3nN4YDvB07wCeEpJKKVlfde5aozubOjSy/dhkL3HXT1WaSnesI9HO6iKq3hE0qhI+45POCIiT9h1u0GsbnN0lghGAcDGvDe7glXqVlHNW2LnbMB/VzFKdURVvoJu5Nxh4V/vzks1JOafeBIeqpLT3BKaspXEfaaK069chcub+3QYm4+9NrZosFEsE9iymhqDJTy9QOPelLQvHGCtm0/gCETq1tC1WZT6rWQDtbpRs0s6UxYqNlNaHQbfhMeJq/Mq2/w6N/fTzre9Y20E01Ab/zQ+b5nycms18rv24ju1otyS1fnJVdVk8O5z4O+QPyN5CEGmxw/SbxKt6LmKMribrzbd3Weu+PraFNlQgKoZKhfYrIXMEwtU4syfvJn+ajn+hl91L6eDDgqahhvvpoNC9ARRepsJpxqXY6s/FGiUofujdy+EQ5PKuLDKO+Obd8/7GlRUuAi7HJVshCOAIy6AYN2+vlsZeZwkJDw03J1xVi5xMV3ULofRhkhVsAH8svxo6ikyqVoQxd6HTkjMKP+yhFIiPKKJ9l3D8qmgtfFRa6RZ3BKn/RZPlzsL+DQz6i8e7DxSI4dOd45KTohn4XpZtVWaEKURnFDqkRaJ5Bt8OX8Sgj+JKWwNwfhH0RBCT7AY7zpmfPRle3I8+ZnJz3ov+CWZVMclVO0zZCdxuonbk44C59rGPoLChP/MtDOP2CHnvSawpZUVis6CZrNiOaBDgOj0SdE7l59mkAG5o21rs194mvT6nPhg0YBye+QGM/qn86QFt4mbfaym0UQWjxPuG8om62cIRwLdnXXBEdAwbwvuV1/6bOvBvhwluizS6xkl92DDIqbaXE0xbQlXMtJiDELFlHO0s77Ntt9dYUyY7xaPu/Ef0cuHhoFmY/ix1Ywoe9dFtjlvSyqoiXZtcWNjNY7QRzJuzj3QzcBX1hslQ3j+vOv31ctFx/jlJ41RHHZNMrncK7JAHLvS7UbcVedkpKX4TLmfYbdLYVaLh3PouU7LYV9v+ZWoLHXfx/dJhC8V2DjDUzKOW33eWC6gim6jj0tpwd4BdmMlHcnBcmGT77Uz5UPGk1rvkd/vd9nfUt1Mka2bdpAe7XlTIK4JW9niqMyVuwLKFxA1a5Fx3rJdZo+sZQfOELfQynxryfVN2hppqrj7IaTaQ4B32LegpoAT4bzW4H/bl5Aycc4Ouvqyb6zRYYABBzCeFSgPdngIM6XBUQxK0Uo1GTkM21c+S6J3BIHFO5m83etzDY8rUzhd57uz2uUxC/5hjd6lC65i5tE2AZbUn0nR8CnlwiMH5jAGXY0AcmbHV/MLg8S9nXZ3SctBWQZsORo5IDQExwqxzQLVmoeybkA4G0bjcm5KaMKfQ3ozFuHk0QcSCaDmNnYpxyc8CFgRgYjIY9aR+rCEhpjQ7Sv7oweDELc7K55n7Rbao65+I3vk1aVbjUwbd7wgN6NCX9HjHqMWHpgWk08T2fZ3PKxFYBll9TU+30C3V8r8evFR2bFet9dHyh2XN71v+NKCXbeD3h0NsZLPninWtyZ4Rw5cyK7b6aHHhl4Ra8XgUI1VoPzChrf2gkj0PrJHsLvgXhoFPrQ7yfi2d+LRPdeJC8xGdU86j5OsQaerjGgdcH7CutIzoQOBIJTsre7+P0ac2C/vkcAdODrA2cbY870Hv3MFrCjyR00+ASMddo4TXO+5bkoAwADZ4FxGspCPokpo7nsaJDDv9jXk8QUO9+5np70pNfJo1nW/Z75PueICxbOsXYjsfW4nVPCcHiN+LiL0Tf5Z4iY0VTmSa3KVPRxG3+B5LxHxDp7FxaFBcoIDqteudgQ75X4ha04G7p/pl6hfztRqeuh6u5U7X0ZO6aHHaBfxam6JimJjYv7uhE+JjHxMagPoPaNKl+vNu7wasPGPkGVdrV2uD4v27os82KAmQuqjGWrV5CWu4ps16nRia7IgEHiLX5QhY9K15FLNsDySVbrFbcADtD3Fr1h4SirO1lTKVUwpwFgGThkmi/BFgEAAV/7M1GQvfpPg5GlD9dJbVbp3XP4NimEHrA+p069ODcq7drxuqlK6HKQvYrLrG6K6ZM/+/ui5NFLcviMB1KdrBsLGeTXXJ3VQsnRv8HF6OSFHZza9WTE33mV8UzmbsF9MtdGLe242KQ/9FHLiFmfmINvu3Kx+972Cw5u3pEodcaOZfAZObeJHWw954grE0v+n5LKf3nQ/+NR2v+Tsuv/bbX259//v0zg/n+/UhuPfN9fRgB5GH/SqZZPE+DvVD3eGeVhYddEbhoEF7taqqwFBIQ8ut36xVefmA6vJfj61xjQ/DOk1xio/aQfIHP7aAmjChUS0QtOX5vy3cBUV37AK1p4M91taknRbTXofl3M03/9IFhsBoqV/NBH7ZF91CLd5UySryeHp1woXYRQReqiqVDdAxfIbtVqEa0eVW7/23v29KuwlP3AeeRPpgtpek3sYufSwGLmtK1MGmlu5w/WUnJzo7kZYY7Yp30YbMfC+0Ff45ygYaSfxdanfLiQb+pB5d8HuXlHLeytA+HgyU2TQEA+uwuoJH2M+ZK7fzMcKBTMRrHsSIt8cgGiTbq8vpqTUVbjJxLxsdk57IZbNKczeSs3ugi1+43hwwTy397NYv7d0Dq71+7X20+gFUMmHamdjkqbYqzMWq1uJYkcvSt3zmpSve6fQZXsdfR/4XFj1tmTPn2FLI7xmsOiRdyOLYAQmqcjYdXOZgBTi41tx3FNBa3hpuUv1vQ7WlyM2cbPcFGLqR1qwUziuM9ygg8Ha37umlkDOrYsKz63iRN2SJZ9p8G9C4bIz6hQ+6u1evJKSFCFN0xmW8qBV13KtERb73YhMXvelSS1EaRIPy+94aTsZ1AzSHE+Zk+/vduDJx2GyLxUF93Z7C1qPOTqD+djaYsLc1fWRy6OIivV1x2D/SQxA1PRgVZ49D15ssUXOKBDgwTWnF+i20GqTksDQ6DWQxeEJXAwBvEV7oaMm2/7njX8BS57VMx+Uf4z1MqDV6qgxafF6SWti/RLN2giIeKrLfqq3ajcI+mugHY9Mhen/6Rx4TFc4TWl5N2o6AHvmLNTFJfD94v4Q/fRqMUUS/TUhSdB1aWuLGa9q4Auu1DyaVyMxrxAYO1RG/eo66UtncYTjv5KVtJWmel8RnKQDI4iLKJ1W5HozS6dpcjKNH36SxMy0jR+R9UQQfxRwKQj3a6gjrXb9SzsBO4gqzT4XE6gRJTNKm8NojKNwYI4LPHNpYS/hxFQ2HePkg2Oq+gGyIM06mWLF5Iq9qGUWSPTsZxni6goPipgqEWHE/LdyJq8I2h8qBTYFg82BDqSBStub02sVd0GL1WQAS9TK+TiNtI+5zyvIyp+cpnyJ52Gvq5afvnIl2b4CVjVUwVeDfhsu6DmKk82hvlq82Q12HZEyqojjssdJzZN3In0ficMHw+N0YS/I6/0SWM7yu+Y772xqhWeXc99T8BaE1nibbo9KF+FnFak443nU+7sFY3G/xrB4WH4CB91uk9idXdCabqmS1ivAQQ3T44yGbb42Xpx73M9bBezm1osqyR7UOLNcCNZDAw5KCOCBq48uAaZNrYDxReQEZqdIPq2nSB3etAoJYll38HzF3aT+VpV6paZ5Y0qCOPvMQtj5M/jJ7H85baiYblzQQ2AETqYTIYZdfZiOS3O4gP2zEmrAmWpU8DijSr8Z3SMGH1xv0FHPFimy+wcN16vuK/gIA5L9nll4OuOvohT7yzjq2zJ6cu6chdKd/SHKvwXaAU00bNBiGs47nrmW3fwFzYXHtSFbDpVSdeaj0ulMcHZgiuZKvIUzZG9HjQKXn6+vn5Gh7tH+Sdj7hwW4nZ1XiUnd6ghA07qvo9ExQ0d3thTxXAcTV527/bkH1ThmIzOu/ThgwToYTKxUhauMNrSUe9lmwCKLrHVc7bulMR4f51agu3FchIfVMGvfYdGpsujGcrKyNMl7hqmyxUBx4GnQPDXuWoi8Kgho7flaOr3NXU0q5nuf6QyQIWPdKTvJ9M2MKNgErRg2zaJfvZZm9lfsrh9wljWO4gZ4ake5XSucFbX7ZO6g18Dp/CYU/Kky71eHLJGEbPdvJkql9GKQC52lUe4ZJhNo8XUC5nLaCcq80Z+ItGAD+CWRscX+kSFxzQJ6e4jLEAqZ1tUOm6wFza71TCUdxyS2fC9n5efqism/E09+CYjmxTBWz1ByTOESm9YnAmt8ST3PdJ2RsP+yNoMC7ZmWKqiuaYqt+1muX0m640bCfI1Zv48zKZxyewrChGkfMZIXzQFnlm+A0stEj6iWslYME6ZoDNklfkfpNCvLw5bgX8/C3HK2RKZ7C49uZJNbsHLfZ586hlxZye58lY0QBCQ+HmNSh/+aftD0SsBHHzFw6T2tgDLqd5bc2AH5suGUyN9j1H1zqbibT9YbMqayPJa8Hbf8ZPxy0b19A8ozlf94hNHYeWx74fYK0LOLHSbwUvhqvoVb0/TbetyHbLqdW3rhBM1n+Qq0EijtubnF38/HCc6A8WtGHab52qtQPan9uuS0bo7n5n1RJxwaAUCagEMzDq+uYsMBh/cRckvGLwnmSe2WlYVD/YkhCm2dAIQrEWwCLfZjqVjsplzT6aB6uDauE961eteYqTBkS/yRJn1M5NUTuWrr0Q4WuHR07ZbdG+ARZOfbCuH67JNprB4jkjX50mIjp6AaGSffD+pEWmjGQlwN8P7QSeBezKLaQB2U1qSkhqH45SgCgU8aJtz2fy7dw0BX/6aoQWn6tFt7EzoZHGRlwYaGnUTIbADzySCAD3aLuezcbAMBe3BXdbaK79nQKGx8b6+2O8XeZqKS93Wzn73cgbY6ID4RsX12MOdjuRcuHfPNN/itq90tVIL/H6lMbeNj6JzOLq/X08IL4WsvT7YYu6d8kOCQc/pBrNzsJ7SRlRo656WC2/ztvfaYa++GQVMHqADBxSCY/sk27w2s22lr9gtFLxdaMVqIG8GQgxpzcMe+3aWrETssdOrvIZCA6Jw+irrwgg2LHqwSshpsGjSoIusHd+8WtS4ZGAq7sk43uM8w2G2SGTsVJE9ifImh98xIPV3NAeAQ/vkyjyCmlBHvwrdt32ftvWwKvSlzrvaQstwjDa1MoKOGgxv6Y7bHwuNuhqKv8nvI/WMQQEeKibU+1LoueXN7hO/kEJkq/UE/laqWjnLy/vzZD1u7Y0ogPsjUxGNblpP7lrsSmJvPEQvlB/ZJ/CPJPPooCcWjhy9srwLXxz3SO1KaKc/0ZSff4TS16ORr9d2i1jk0adDNxLqZreJjdrfBZmdBe5KA810r3nUOR9LR+VdP83/7WvsLNvobl/HSJ9Z6gM8h1KpJh99w3dtHLUgLZPXJifwzMRh/hdN+X31YoZzBEL6gW2961oV7Il7Ou5G263uiNVM0lE2TfXKwrVZmo3vq5iINEv6RIjAoo7mTASxsfke8FDb/Hzl5hn4BLOaA7jFYHFi8Pbp7K6rQ8bFTk639ewMz0Dkb35Ar4/3PTz79xODd13aT4c4KFuCxNjcSwCO2r0NfJuymclR6wyfc2J1lB2aqj+Tu8lrBPBoOvVNnxTuZ3Ovs9ivzV+zMMCTDCcVMjHR3re2lZJJg06T5Qq6SnBN6voLpoxq2S8K+DUacD5IiLzium8SSd7uck872O1ZbxQfDdj+zhqMqZfHtuaWUK1G7/snC5wMcvj6Bdn8alv55K4g0ipAOR+eSTMtIs/k7mKVDhWJxGyQOaOLB92WVq/muP5cU6HXCC3Mfr7B2z7wf1OoeeeAdNhMcc9bLhITx8N2FIGvbrPZT3N7szYceZroot6F2qNB1/eYEMAoftZA/SoXOB5qZQMIWsMmOawZE1vTIaLomFuA7HaclVv8wVgl6g3i4CPGeD3y7qD1IAdgNnsX4lxvkQCE3YGLE6c6+clSyRnwJFJSDkPLsXWSTJHm06CQvFQFB+5/2Kxr4db6ngscFOtPZPS0TGFr98HRIszNrnaIvLMLz8sSsJqksh94+B0hDgrAz55JZ8EbOIU5KipIuTxe47yG3KTwNPpgDttwc1sS/YbTLRQK93sqJga9PKpe0EjJfaL/+CrMIsm6MmVaVGWt7q7bQuExA/2bXicC4uKCg51SK+rY5zemvBJkv/iYZcseTVsEDQauwCEupYP3E9vp0D1JcSB9pl25oiusDshdNeZjzGAA35eW4JLY27yOyOGTdJp6jjEoe9Fpr3VBKIZzpgCUFy8HP/eMq8VjeM0Cfze7nFb3Sqf5xa/t8A7yP/GADBzCtPmI77yecgVsqKsVtWs4RNsUb7as04w7AwWysEJuytUnkPIzBvmhn++H+fNtVy0EB7q8Y54IbMO4lIuMaXeXxO6aHGd608LtYJLsBeoj/sHD6HkAG+F7DFF+wF2GuoBDcanB+UTr1XaL2SYpLWsjHl3gjSryrU1dOr4lrj+XS2NG3ADwV0+UBw+6jTxj8IaDOXLUH0TKe526pj7CK8XzOLbIjnLex6HnlCl7zSIYgZSRWwU4BDodBNMD+Ux03uTlmJlIn+CgtHkOtczFUnerI+w5XZU5L1yN5rRRhXdjbg5maBwk+v00e/7A9u5ExjkZUXNTgMbJXeu5HnQVWaXQ2wanpU0TBxJfeFneJpzDRoBXGRvvYfex059uLutSpI3HSunu9qP0ZUz96VPe280cDt5HG4LxdwXT8el7N5Jxh1AHCQ1H6sHGq/cYnSWYE3Pu/PB9qjtxbF+1sPC25uSYy2uyMzNuOZi4+KePA37hMaj0MSznSWoa0DfQA8g8oXRWqKZ1jhE5oFk1H1LScC1kiQkvvYRREN/PT5jjG9ABBNMYIPLI4G1jJukm7EXrmjajl3N2/srUcUVzFv7ajB/ZUKULwhfgpOv+xFPY8Omgnl9jEB9c1CLwNz3NW+5WkWVeOdBN1vqyAK6XClZckyp37Hie4LfaPftgCh6D2ziYBv5I0iqmJn2e7ZpWF+9mlxQmanZRtkUtyghA/zK3WbupHNe1NTd/WsR9v9KdwC0RBkLwyUUMO/MtSDR0dvcoPvBlvmgZnL+1nKak9ms51novKB8Nc9bkJ5wyTOsPnCg6LrIe7IaWV25EcVlOm2axXCAwzUWmMePWhd3QNF9TWtcJpQtbZXj/u/H5Hezw+/PwSng34VhbPYsp+oreTn51JAp3l3Xbwd/uxFz6WsPZF1uTov0TLSQc5Dl4pREs/H7SqEuDIkrlig6tPlgexJIAf0B+uTvyywCAO7btx36kNQ5vcRXxiXD8gNT5HfkBo3X8Axra+bXVial5SWzNeNM7aOnbZXQI1x0GdvZ5EvRqVzvX1Wm2fGiIkTEi5yPMnqTshKvv4KtljQ38eDuF9ra3i7bRm3nKmF2Cb6jckhVP7hn1f2hoRN0JGklwjyb5pckncixJSo5E28phFwDHfoCabbrUm0w3CDQd5DF67atDr/lz3zNyVkfEC1jlyUQUMVLdNiBFLPG5OEtBrgAvTn4jfd7v+4psPju/Z2n3GI2L2/kJpfyQURL3jcBlPLp6vkYH+ths9HHVlix49ajr6xLlqkmjS/I0s+no+4X9QoJx4nPdAx7wVT/2C5/v68mGyEf2cy124UFjsta1dyXBEXKsp74suZ4zG0X1fLp5b05OpbwzU8AAgVEF6cwJfyLT29wnixBVdXadLIej++F96FZ0vFbwTLwzMO3eBXevgOGgP17wAHj3w9E3GCFYpSfK4tATBTzeUL2dJ1PJaEw46/l20xJn4P+aNyIiox0ccoknCdf7Qb9fv2MWK6eDVJ7cM0pYe0E9kochFE6pxaObN2pGo0Uf8errMoHcBULPVpOrfUqT4H1eI0rQaCHypBG+NL5Mqu2hrQdJ6UhxDJSVeuuKpchBgU7bzEuZkkShgzu8wieWQr9GETADHBqt757scOFF4GpWroWpMI/0vNe9gdBzYLbv9cwIqMJXm60PAHWs/UU4Rh+jsVB49EV5sErlKLO4bebI7dOq12uV9+UUEZgGoHFu5LjwzpZ3JdawwKM/lPIz7tK/8Cg2foR48+IOQXwmpwtGemb7VU/r1iOJWE31Fs2l+nWnpxCVuMu+/d+/XwWcDQ78mFCwihlgOcPjbVmuQHhr91ukOzNXTLLedXHuwk68L8u+h+nGv6N+GqT6k4r6cNh94XOa2O7I6Ad8dfgFC3BFCZz1uVqkLPzzlNasA1qQ/0DKq0f4uwfLo7uYdGiWjvWqB5ka32fVLtPmJuFYbWfPK7YHLNZdlbx7yItf1+WfYMov+vqF7TD6Oj5p5GfoOlpQB6bSedioo8ngfet1jzbR+7TXfk5cxevM8oBTcF+fJjnf3yPZZoSPfx+l4uncWAlKbHyZDfw8T0dl+yV2a9J5qnsXbQ2GxNttc7nW47L5E7UZ5/YXccTg9D5qobWJmdwTvBfC05popU4dR+Ow9PfJvSGLWXpDjLNr9wcLmb+TbciYVPk1UklHM54nG4L7LGfWRooSG+XUaMn4hvUi1ntRYlGRz9zy1R4irLVt7jJ/10tjaC4YcYbok1mVOJngscxirmZvk/PmnpRwdtuNYUxSkGQS9Sniw+TlZFsJnzufkefwajA09uCTuk/FTxplxYTvWOGKWGhASFOJoDowBZ/FcI90Xi74UyAMTvEzUXtcAbLXdFn2/ajvwaxNzcxFgYKY52oZEzrR5tYJ7GjfXTxksJMmbrOgFe+MyPtB9B3FG91kCOiZBx+vXxTvJ1+nyW2sksr2iaIcOdLrtuQkbkRuA2+0nPZAJ2wY4t6cgvCrw8IX7PRnwizRVGIXEwdrc2GBl+10WIAVv8DKwREO0UuwRjOY3XjewSQ1/+Wl4KGWYNONgpQH76QZMGQuo7sBlqamrGAf3nILZq8kHLB6JZDOnV8nVouI7dUkZ+SlkK8f8Oxjnz+bBrO1hs7dUjgmi52O0SxVrhK+2JRqFkfn8PPTMot8g6+MmB/Xp7QZv1qSA4eDTn9Sn5tuJho4QLKd+sYZFw+6Yh31+gB9RojDWBBKfJ6O88JpD8tRP+GUrzE09+eV2/OkaSAulyP2WnkvMrD5iHJiBwCxxvpEqYzepSubeAhrvils0DPR94Neg85Gq+ZRJvkEiRy50i4XH1TfmNzied1ml6QfGxNeO057r5humiiZDjuovP+TmAJI9PvzeJKOKSjac5/XXAvsroXyqFee1pFL5kY9l6Fs6RPg8nkB8U3zlD8BFZC08AF/Hw5cLK3S0rTtduIozevB3D1kJ539SOQlu5xOT5078M6aB71m3lmgfBDR1xci36M775N8KDIR49PICscibSGM8CpI9uJ2ZPkRWzzz2efWbnuYqsHn3uoDKuR7DKAe3cd+ntwu3UTeO58qmQMP9piXlegLKPl2J9jX1I6b8ArCYPJ3X00OTv5TJDmmVwzu/0FPcv5yjzFRhI+NXzkse7srnQLA3bSXPfETa1tk8vetUVtp1ZbXTzCFjjGII1vy4ZTUkPbJT2ibQe+rjTnT7VkPG2hP5576bac7bFNQDczeTUyjIvxFU/7Neaw+srEWqia0l36f946iatVNtZzEboeOcIKme+abvrinUV3/ZKcMysNgx7/gVD1JT8FOxdXAFreGnMU5HbpnsMM6RYu7zv3qacYinIXxW1NL0ocfQF/8AIWPjDLyJG2tLdG6qQRpb31qtd/GlARCA5BOuGmY2HWemdg3PW853hNL6RO4+R1JoN9jsvHPEwm4z17x7A40VbCnOsE6xWlab8XxNCMq1qUtKa5Hb/O0ZnSc4fjkbgMNjc7+nw3x4Iakmav0A4zAaUILlY/wMWgYTGS+gGLLqpZaT32EAlIUtXDmD4t/oVc+AqdPGwVkZMi8FS+IbeES/a78zDumpt4ybyEu3HAPOp2AuZiP4Pnn1ge/+hOOdsBf7FER1DzzNYBDF+QEEX2eVKCje6n4hINb4DWT5e1EM0g9hR3mcv70a36PoKY/40qGPYFx+PqlUbmU6IM0nLnF47Pc1Z0GXXVXNxwukUDwnmRRMepw108G7Ss+NEoYEX6UjqBNmtlttdmV7JFEfyfVpY56K2njc6irEXya1N6EjxpE4tLfpDKmuQ/+woB5T0BF3In5OY3OXBe9drbSdlK9VlgddxYw4MrmWCmKm9oagfNL372Nv0ZkaMzvHk4D3MZ/edD/4yKo/0s10/+2AOr9r4FT+efX/w8KoL7APoNbo0AG33ykhTxJ2aElaXWabHGprlyEp2PLXmN3zdKfc0n7wReEQrelmCr09BpM+vWv31fH55Fm94XxowkBEpb07DKEnK+jJ7aNLmxt7S1t0bVobhY06q4vdtb1JqKf6+tJ5GU1vwA+vt/dix94HTxtu5d+2bNyNnAKyB3NpL2iqBfrfKHrQTLO11Knhd5HTa9HsZEdy77Q+HQ/X0+2L73otE/dSdFJRcbcXjqvxb1pt/KKje3igH/FcXTgrSknX6374UnD2cAXHNewhD+pZFeaJFxABV/ahdnrTSzXtLLDgOaezzOl3hwaA6HTqXYdF6Hen4+id/rEmOz6zZ9kCF2XMXo0oOxjCK60617bctMswJEaqbag5C4Caeux2Spvayx7PQljPJo2wn8wwfiJg+PuXLaFClpEsxvZL1e92lbvSgBBVkKVNW+RcQX8i5ARCOvXk4bBHDIFrM3okPtg84Esbi3uzU+Z8eDjtpR728l+ugsEHpqvDQS6L0d28xJk0DqFz5Pwz6gRGW252PcTLt0zz+dC0UVzPZICvDYSdPmV7n5LsrZtJUFI1+tWKtdjykJ7fz30uqcCHHl1NXuSkLv5ez0mMyNJmmvuFNsasLtFnupVJxMkH0M/CqOGn2s4AOjeL/XNRwLF16vuioGkfBL4Xs7NRwWmq7Sj4qJp9CqMrJ0p8vu2IW1q3+aJbTYKJesW3m/1/fvuBgDCaPTveLBSdr9G/8FmLA4zmtei2SSbTygneqjI6K5BvPiV3acsZdJ3nz4vhX5HD9lBqL+IPJlxlYxhILBwCrczi5JCkEmymfqIj72bupxBZqSQWu94TPlqq3lvipHoMm4o+Bi48P1oMJ0jAAIHap7sx+Fns9BD3OZ0sxAzcJ0XKxcOCVBibrEb7ELz+X6vW8WxVD9oJKQ8+IBg5hKtd5xZTILu5+EzsagjoIVpSSc9V52LwUEBNOBtlq+SFHgrOLZjq/+SUSHw8+Q65BgtuU7kxrgFkmcEPBfDSr0teKPXmSe9cZyrLvelYo9+m+/PB/x5RbherZl/nuw/fCg3nYlvAAcXLqjmMZJV76pcKwtgeWekG2tgoY6+gUynF39/PzK6YI6oKghyRp+EGcREPF5s3ry4tb13hSQorSmps5PjWECu9HnyHCRZPuDbtRb2z6PGpcvXyMn9GQP+HjDquvDRHnvqyHdv7YSUiTKo2E6WR8vUuxYGSIdK8knhPcLSvh/FwNEP8CavEV5P9vpNXPZ0nVcHjrBoF8EHzryc00XXmDvYPGLwlU2rE8sLrOBrLMbXe0Td6F80FgvRJ1OUIj9FEfduHLrOqxbYimg2Ez3WMN2nvsvuUT38PqpjzNb6uryRYrQmGYmSlHyP6YVPiqoX3i+fLPBwnUixxJdrLkuy+MZor/cqKnJ0LQe7Vb7yztv8hhf2Kvz7/Rltz/GTudTd3m3eE+uuzbSHK1gv+d0c8IOZRiYFJyjDkRZSZT9nkoz/wAt7zcrE3/jr++fJrcjKDJU7/Dq3SqVQ/fA0cyIIUHLA3S4G1Ea/CY00hevmO/lDl5HZPIbG/XLyJL6qlTM3vqq6cHIYlBgvYtzN0tvf0d23060tk+tsqbhzfK24fdCFjeq1v6mPT/ZezAsoOsvmg4E+p103W2MP4ZXvNRNPwH+seMool3J1erU3jo023WOZ0ACy7ycRlLbXjY1xQjlOmLh9xg2laY2V3OK6mDzmrva6JrmWOleittt/0IWMDpU/v/T7F4z7k6kVS2DXMc9x7ZjrmfFRd77LbUixfhCr9nLwa4ZVUY3WU81kYx+iIK/e6ozQV4H1gyQbwgoC8upoUutK6hm1JXzNXrV4XAatVI3JiYw3UIKXO6Mzf096Dxv9HoIAPUng2OjgVGF3y9x6KO1wmyYwREJ41ksWO6OxW1g6RWvHrPo1fOAFf41xxKCav4ZGf2AkwsrBKJwn4kzZshhVZHYrMPKxHHRavMKgeTa6B4ung+Wj5z92GXlXv8PAfrGvJ6qZsorCDMSyjOTMIC7dJx0uZdR14gtrMEY4RVquo9y4LovA5/tRP7+v0pvXzf2zzsa2AveV3aG9FTvNs4jynha+19gU3SNJ+14K9uJMbF9RWinCn7f6Rm9B9Qvk/OhKGIGry1Gs9N5lGlVtsBvigXi8e48g2Ph0lrP3NTC79JUB6/CP7x09JEdCFBqZAuwBUZyxK6JldJZIsKeTiMpviyd+3bs+dd2FPK9kllOQlqXcwsr+4IUPThpX0GNmz6NOwLtZZpIWfvp57bCls5B8tqerm5d41Zr3ZjLZcw45OdGv8nkUf3H66KOM8e+T1J7NLXCmyN10LZxN++iuVyO4eMtCM8SLfnS1gvZNgLT96m6Lnw/4KsAZozPJD3ty0725MjGBCpPbjM4lLHPdmVjdPK+Cg6WN0XCpF4UNuU62azN9dgV5DVoGTQCekT/KfRc29Tjr28kai99l2256j6ofEjfEVtHimsimbpAmghxq3eXyBy+v6qW/xJsHtoKX6Tq4YXk927HX49gBklHenDPFifu4IgC7XZRQmDZiRrHyB17ej0IMjU6mT5L/qgUWOntGTC+FgyaYV71TdBtcuklHa4bNvaQ6lSWE5RZn3j/wMroHjjZDo8bjkSRdlxUk59UOWI2JWe/UkoRIRzkoHKVdihvTGvSyn3i6c1xXKT/w8uoH9TVKKUca4ANbcUq76bxPQBO1SABpkbBZ2E1xBT1/t1PUavd1jaDo8elrfz9p5NAO9htemDy6w5/5emtar1iidAqonEyLubdk6JpW2PRjbrBGqa9X2p10ILvfQEZeWXJjoBwHenkiCHJk+ZrSgTY2AFDzyl3nHV6HTKxKovARcqjAGRJfyRuzvU3tGAw7jN83bL1RRPBgnejUwIArahbO7H4bT6a9LeLQgl7zgUplVxvd1+Zcdo4SieuHk75foYNRWUS+njj6yNLemsqm+mIVXo/uiLsMkHk67r04sOPXvqhZpnvfr0pAEbzpBRwUGlkx7JuP5l0PTDrbys36ega6Sd8JCGFjQlh9d+iWhxfbtpubXGy6zEqa8q/WPYNevkfYChCJczBID5DCpXUicFzvg83osmQKZuRB542BDlY4VqWoMJPMlZ1T6FO65g9SsNdEOTyKCMAoPdgS+p79rjsXObcdBM1SedtO1s4LRbRqMhd2oLPNc729MzqtzH0exV994ziiX2OG65N93s9Z0BDqKfocBCIzmVvf/Cb4epZ0nQfv/TZi7a7P8wxa+BO4GpOwRpXoKLp+MoO078FXRyRNODsqupXglPicvdkWWxK6JlxWofM608P4ebMH+4OXr5fwYBjE6NcT4TGb0SZ+w9zpcMNWFwG4DLFdBbJqJXDEfYK/mJBz574gt+vpD15+fv65XH90c7u2rqe+UuLMlY45pMpk0kzt82G2pDyaWeF3Fe5ITilJN+v+Ii/vqXyj6z/9fXJZl8usKmNaEj0ROeOVsI3xW8KBTeLakS1nLHivys7h7Dua9v0v8vL12hSvlng/T7KsPUHGnzHjRHFoaVkwgMtOwt24hkXA43AJcgcyzywlZP8c4i8bJRG/o0sro0+SUCc/kd4IYcLmNBtxpbwIPtWmmWlEsrqvlmxl6cSzImJe+/GHLq+cC9BVYNTRE+l2kaQ9S9NpwVvwDnhSuaj3lnGVDFTHGvZbA8HfZxHgq6Js+C/u8hqRRn4xB+R8YtG1SNe1FJcOMKGMrMcB8jrc4GF3fh52lVPZ9uXQzu8g5Q9Sw/oBCj5KgEa/INjr6MFKubY1UDGNtfUio+AR6Ybu3DWxWCDV2jnx3fdlE4UuWKnJp8+T6Ojw9/vDR2nOoz63+nAH4Na5Dhp3l6X8VMpMOV3MJyU02jQ2NRClVY8rA9/8icax19S8L1AesDGeNIGgXRbPBF4vlbgcLbBZSGFTbap56qbG46ahLuSwHaQdQoYtH3Jh5DW683t0h33UB5RsF/jx+9rqvPGLYgkKFYPvAsjjQvljtxqe5GdxTvuRLg3L9iGXVx/xXz4SbH/4E5semfeLmOaClzXYfQk4pmorWCmJ7qncoELrNdswkQquyl5aoQ+68HHX/vMDu2NUhj2I8DR9iQ1g0oEy1PtyeUW2KSR0c+HKClt8RNNvHgGvJXbuUPwPXUbx+s8Iv4BefGL+TpWOHSV6FWMDGnM0zaoEoKy2FzH+Biq/F1I5PdeplVGboT9E8coaRt/oZ2T0PhmGO81axX5qp+kMZBTEAhtO5QN+YwuXKjQXZAZCvGcCh1jUfy6NfkfiDxnt836fdGgol5H0Rlc217rcuq42R310eZCuai1YyC796S8wiNRe60Wn83Np9D3aQcCvdOiBJ5EDK5NdTzQtEpm9yjWvzvvr2nTxamMI9mJa77bXCSHbjTXsv0de4Enf3wxYffQIeXCmMvyhx5FRS8bbSMFKWDR2wAfNOPjktJmpvTeB7HLDvsntD15e/dHhWDEGyv4JkYWCR6GwU6jQGV8TFXyj+ti8Ave0JOCNOWS9WdXRuat4u/Zm9NFY5QWZo8XF75ONbqZSwqkau044sP5SyzndnYLmzdPc+LWhgsCOaD7mAs5hop+Xwuh1A/6Nv7+AX/iTUX1qtemKwHo08boyhcgEOs1gHFJKc7rtTLEj4HeLC5Gtvc6fADd/NT0Zt3vo1erwQeTvXulitT/VvNFDEBPRfMSznWTNElENvDSrcyb2KhS127aP8gC4HE19fkfn8jHg7gn8zdr6yxr4hjtu6rJStjglWuqY+11vUVPfQDzarivgr78/4Uygl9E0FPwGAmGKniSUb2Gf93gtTHWJ4Sdz2oCSUL2OEttEiLdWTKPjT5FXvHdYuw/Sfr/fCv2MeWboCb5suvH9mKaEYD26p30+cCpzmZejsLp0VE05Z+TmGPIC9k918ocvL+1GH2dX7oIs1bHqVB3jKQtrHcAp2XtfvTnkpc6caJhY0sBNcsuNzH/48krV+sIjUfBJuz7Gz23rZ0dcx2BsCmIlsqi27Y6iNNk8ss13OHVcCHW0NNG/yBXn44KF4Fe3kCeOfiqjFFKrDaQox4zUEw4pB5MLp9nOeWumA9WOFnCLDdq6qcq/yMuowP3Fv19PxzAxIrfjdlJ5XwxYcnSIK15qFtkEv4pdRzAXe7CyXA11m1X87D/y/WIK/A0O8dmAeJt5k7ctdgGjOcs4BGGsfCmE3Fg2iVjqrWIVl11J4A+Pj/808jKRySSOdqfoMEcNWLya+cgThUeMQS664tHebqs0rZkR7OuHX+hL6cCZwvhRsdi6iDOpBMIqr3E5rnKndAoHm92seziXTO7RWEPvQOP0tpsJf3EX9qrvHBMBvp+1w5lu2GitjBtl7MbkFXVcbcUFr1ugQVd6qSyloHUdoyRB+r/hBdBoeKoRdWG/T1I2gsRBznWXuK87KFC6Vakz3Y8QCdVq7cpsxVukVkcNWu+0lg+80JFFBUDBQMM9aWrm2GrNtBqkFnm3c12uzJQ3bIuAGhILrdcG+CdcxKfd6qZ0+4u7jNkuoynA74jBPNjm1esVdtbSRXKWbvI2VJ6bvZukI+VgYQTsrOW8znqcCOLmDyX9vAZZjearX+xJcdVIq27mMBcHt75ng0DiaJHBDaYboEX6PgbwJOcJBvcxxUjUJ+6CyeudRsesR3IKL4yb2mKwk5Fs3QTZZ6cJsbthV4x4A2cx0bv2hlozuqR/2OXrdUMwgjzk64mRcB34mPO+ttWQJmwCbs7YbxeWa8Ws1xrRRMo+d5yO0iX/JPG84hIj6PfzC4jOnjyql2PN57qqlcx1TKzyqlPKzB1Fsa6cG1OnhwMMksQCzsDf/OTWjNvX0bmPjYqQR2NkSslx7nle2phDKJYGUH7vJk3XDrs8gtqQjeQIh0EsabnhN/1hl9eUKdiC+DUO7EGIogL9a05r3jQ9RsfdZTKip932hfe9n4KHdoFppUuPvaOlqo+T/0GvfvMAzxzO1ZP8ci5MOc5p7jvTYQ87BtcYD4E9nevSEne5tsrWNcQtYQa8aT/+8OudcfAZU/IEncV0HCB3Qxd7WeWYFE5n4Qzw2eSx3Ao1ZOHicOAg77Sk6S+N59Xu7muUoLBHzaApvfzBgYk5wN5+nmoRKyWRK35kl3A7NCuqZHrLYz/uTZr4sebfr4nno64BOJ0+OVNnQPHuHpxSkWxia1r8JunK4M8MJxk2t14qOlDCbuuzuPKF/+IuP0Px/jJKXmTxJNtvJmiG/ctCOylai7iDNTEEzPIq60FW1ICSnMR3CysHc0I+0ZARAx6zNsDvjtyrBzsdZKvtAH8BOFbIqzE5TTZ1hLxs26EdmAjZXWl9OyaEt7xNf+jyQ18DrumYBEWe1IZQU0lZbp/uGeQaPckpAt3QhkGjOQKOC0Xg9HaFEjMRzb778r7DISPwAtj8zfCTXjIpTisONavAT2GXsh1+j8GX7eZ0o23jIPcbkPSGJWa73OHj/pHLzzuNYqgB8gTSrwoSQIJLBcN0ITVRBPCvmJ53UtVSlzE+qaRVEkBpaZe+vUaQDXIZDeO/RpvrUUP25HqFdiUDreb2YfY06klOuc4x6nvTmznKntMeprCTJCMn13zl9e/OaCRSjGY8YwTLk5SNqNmtZiVd6ArY5GhXntMVjjQtx9I2O4MA9pmtJNoNvmUs9S/w8irjGfTy/UWedAmIzc43s7atl85Vzd0Z0InkNGB18061w/lOB+W+91hoImd7E8WoBRgjI+BYgTR9VJ3r/Dm3WzbX6Cy5BBCP6dYnqVNruJ1L0CfbRdEpozuk486fW48vPu6Xx3U27IknwiPpSQMXqYNf4jrwhlc9UalIMaNxblr0LiLae81CEWCXU5Hjn2RdNjKtyOjZ9cD6gWvwVdZJ61OsQGCeGoN7WHr122Ko6Vknzlyx22lRPmGblj90GTkvIz+TkJ8naRQsm7Qcbp2wEpcxTB7lzIQpBWIYRzOX0YABDsGCL+cjc2j/J1f3XXsAmuOHPRkzK1eLz3TmJd8OFcPwmBHW2EZaBytY9wDCx9pq8GZ8OFajTP8Lu3yPUrUxvoKwJzDLJQhoS0pM1rENiN/20Yle2HkjSaFpRcwiU09q/ZLofO5C/uXqjqALADP6gh34pBK4Ak+cc/JsL8BIR9Zl2jPswDwFJ9KKdo2q3O5D90WCssJ7+kutefXCADf/9ZpA/ISS1BJAnl2sCleqsAy3BZgp1i6ws7Bo5FzRhTNDWFR6qFOZf66Mxn9efZTHxnhwu4ftKqgm8USFIrGvelHz5sHXg0GCxSEkCuCzI2A0x7yA2jF/YRf87ujAR1rhEz9/2/0gNR+4E9qongrxjTcnGq+KSlvV5sBZLnJJvm8uZ7J9wi4/P6+41WiwhvjXkwhZGsUobdmuBSAC37CXl/OGb+XvK8uy30J0OftkIgkKvKbL5fwnXfftO+hIEHly5XtoMNWRtHzWPlLt1aiPK23HdswAAYBe2gEq6ihRSFLxdPBPYiv6foVdyDc43ic8i+w0hgkdOBdxHtYNBDsOcVe0kDtiHeXKE2wWaShJpM+wX/6CLi8gG4Z2dDh64OXLJW1QRzqUtvU8brLMsxLzjWx2C8bdXyTMp2utHZiYvU7B/T3qlcLIRgvL70dpUFLZpMrKLJVaXGp22W0I4DNNKJSF0dNMhu1GNXCbfEedp787t3fG1e+Yx8C/n+RwexAYYUFyT6EpOd1Vs8UvbNM8B7JQcV+rIoCfhy+z8tFNR/ljF8LfUSvwVN9PYnE48zkL36c2lXhu17ZpH8GMZ5l1pGreLyCMnNqacFhOYkjv/ym8JL/dWJ5HZMTVy7gRshVyBgIDSQNWsCKuZQ+lXjRYjxL/pDF+s5/XsCs6wrQ/6Mn96HkRe8PreFqUted+YgE6NOqEBYi1DieMcDOFe01c3kUdasN/YZefVyIjoeCBn5RvXwmBN/c9Ku1Q3s5V3tNGwtr1DgTtJO/TshN9Fp3Bgp1my/kv7oJHhIzC7htZ3A8u3Rbn+l79EkzfEttSnnvM8NnStc8iZztaHmPadbpKEiZ4e33iLuidBfUejf5Ez8NqlykxSeIBa3bUg7mgJDYtU5l5HO3jlrOsB+u31WW5CPm7NHpl4X1TNJL+njj6ZT0vbc25Bl5cJ3JmVwaMcBd4xFG9nYPLIuwH5uc2t+tE/i/uMsLa8F/8Kqx+QH4oyHRsdsJrCPGewb5NQc9YTske5chXBJHPZnCUoBGMmLKxf/DyHt6L4BDzRz2OuPRC3U23a+b1rActi2XR+EXPLOHV1ePwemtklVLJtrhoP3GX1/XKD+xB8PJP0grd4UFe9NUrf9Xl8mEXqfcjWhMOme561LT6oJtn9EgJTOX1F3ZBwx9+ozG/8PeJmVUkcT5v8WiF1JP0m+7OxrWf8tQcSPMgbG9hpnQUt5yhieb/4i4v3YHgCA/p9uDo3tGSSYZVnk7FzI5NWzujpE8Jz0Nt7kJkyQ5TJhC/qe5r3f7g5X2598rM5E8yDoCHZpDXMjiC0uQPyW74sadOeuvmBPkuj8OgohCXJc/SyfX8wMsr0f6HMzCy/FHZLlp6znGd6Ups5cjORwZo5pOminl1Su3mjpekdr5R3mhif17+374yGknUS07lLPDBhL97QkcP7ACRHfKlxei/LfC0URUpDhdh7u/G452B/P1Lv0ZD0CcZeDV5LEEuhZVpyxLfC9JlzFrmAu+iH8Zretqd7Mwyfo7By/8kvNDXNKQxwow9SSKbQFTcRuwzINgK7sNm204nL1eZvegB6DlFmSq6UzPkEglY6i/hBQ9F8IW/YUvgR7MzncWXXosKLqCjhUDFaAtzZlDTUWcw5AJrBYbE1eI0vuT8yRj6BfM6SH3U3tMnHZ03dOjDORrLxsMyc7ZqCWqR71StncVrvbXGXK5rY9TXtoKa+4OX143RaDD4+/2oh1PUVmRci1eLZHiaza23u9NKLos3pSazeGd9BHQ/uEho53H5C7yMy3lAMqAJ9KRb8Lb2+b7VGi07DV70pvjWfc7T3O+dK3NtONzymBuS2yQ90dvxV2n02n8jxwao7Mmd75JurE8lBFJOmiUIcPrChmbXnV2a1CJwqBMI4HQaq9eTru4vWfeVVw1yFI+2oE+asQs2G0dm0adRasGWWtqtBZ2Zw1NPmzqWBPZhmiYHpn7ZdDz/CbyMPfFD+S844CfX89o0lK5Q73UMwQmz3aaksEWV3DWYuSdfwxg+OoLBfuWKl/afXRnt076JIkC+TxIfk1wsL/nqJPCZSw5/32ptcaZTPpKZaboI/6szQi8HwmDJRrfO//Kk//drx/H7X3399f8HheNfeIQ2Bia8pj+iJy2nFJHe6n6KRSO2BM8F/BY3utxb56KNiTMMRJNdt+jsApLqc2P39R6OB6IPRDT6faIn5m627czHrPoyJwY0vxi8n8RfPO7WbL2tWZO5Nms8PQErsfi8Fvl9ja3D5Jv+wK9PRsKM3ORpv3i5TnEcZL8wIQa4wC/bkcG/dQ4Pt72e053KEU1aPq/1Si4ZN1ywu37wg9didvV8ORYxiR0w9TjaCp8+bU15up9gbNY0nQSrtGbe7br2g38e9Zo0+/U9elUwQh+Yak+OSJRyzi9UFknCFs0prHWrwgoIthzg2C8SQb7PGMcmtvlvY7yDD3gMKiNP7u18u0O7UwzgPf0Eh3EuNd582S+yeZNJNvI+pfdboR2FOWVF//bFq/zg63ukhgH1PxlJ1HeQe/LkKixqmdEY2+3tkVg8i9tlVbsQsbicpWpZFLR2+3nWiOiN+A36GTrpibUG7QA/Wp97zo50UHnYkIo13zvovSnOB50Fxjj5uKB9c0ez/e8Tvioov+A5r4rrBwx54AtwH1wMqX3ZKVq20nAHhKsEBB/WMYPvIPfmBUAMXQT7+4T4NR70F8FqUVi4J9lA+86AwM+7WUcT+ISlX8siK8W7jGWP7tZhU7bOQik7Srvbx2SQV4LiGKzzBU78SXFP5gtYIX6vFP7bxAJGols6+RPRnV4c0I9bdRi5HSMRpWt3yb8v+PXK8GS/+Hd0gnlArODmDrsxRgwD7QrQc4JlAFyZY1cgxVBodbOF6nle40wvqWz7MxmvtOnv1wSXR31N+76dMjmWrihDvUB85ua5rkkgkJcbh0c7j07cONvyJOsd/wwhfg02BH9EQHc+CfdeRdneegnbueVU7xln7NZLHwdeVUzk5Pt6jdtyf/Mzq52k/rdYY/TpmPg+SvWe3Ereq9vvUOY9Wn9OlIAZtwYRDwxeLOVrl95d/pJ1WSkV1B8dfx71CUFwMrb795PQAJWLsI5Xc+N7KYHhUUgOAE6MogdD+8k6M4eI0z4vel2Eo+6zWPSdv0AIAdH5pOQ65kNMOkydOWezabsp6NpWJcV1bWoKjGUiJ3mXOp2NJYGZ+nvUz4vvRudWALwHi2V3KSmauNy5ufZy6pLccU8kXWDzzGbRsoOpQCgxB1jrMw/471Gf/gyIjfuAJwnNHMfbYYnJqks4tWgEL7LQura6FDJ5z/vJ4F/PtDNKZJ3+eRShr4AvBcKjTwrJmZXRqo2kbXXeCuyOYzqM3k8DNm+mUypE+EADNgrM86zWTyeI0S3hNQ3wZ1y74ifWnS7XnD0julAHX0nq9ahpJpNVru3JmWYJWN51vRmQ8VGpT+bvrd61lD9fQJP00ZjkE85U6y54fNfrXCnY9vkKB+Z2xiw3UIXGtQ081yyIuqbjcP+44pd/HNXx6JHX51TeGwgkYK9MVN/LRFxzUaLrXmPAcW15mebR0l7sQonRoeQfwPh61ejBWoFpfxKyXMyGYb+jbkuYZsfzOjWGllRs4etxq6XYyVHK4Fw1gvwV9u2fgzWuxn/QF2Oj6duDg2U8HBau1913qjwepahyZNVRN8fq3YqLbf4ifj0z34I45J9p+nlFsn8Y+QaB8WTEOc6WSYkSqectTnJ212LzCVvisT9oi2IGWvIb2ZQMd9vqpv+8/lvMfIPG/X3UtGjUn3YSYSeiBqpppGfb6e4Kry6l5QiLhO9Xt7k0sSIj1Injn8t6X2/gr1FIgp50YeOZ0L4zOk353vVBw3njECIOi5+4BkGjdmTXMfZ3FeQefZr7P37kdWvzQ7/psE1PAsxe4TO39TzXU1IQUkHzyNUZEvh8kajX4lw3H2+G/EkXqf8hDEq/3j1+QBD+POodgzs6MxydYLPuYUUrAzUCB3errCCu5/uiqhZ6wg9zKpftQuvfJqT0VdgB/pEz+iRBI5Xc3UqjWhz4EzKhup/+NAtsCqRw1Xa+SIcDt+0TYetSVlX+nvUqV/lCY97do0BBN3tkyiXR7sYMZWXXScR4nPZOYW0b4WcTvtqp3iYGNjkS/0zG6+LhVdr286i0o5n5EtRZdshRJgdGPPdpa1K2PkcNlNPsPlWwSRbOlZUHm/42PH2FSoFmfhBB8JIPLKHCclsC8feqF0Jfcfmcykz7FdGCVAtagqHyGuC6g2Wwx99r0TEeZ0QK4APSJylWYP6oRrOwMbZpPWFVTlCOoBZDFUX2Gysk+bmy01pdXCN6Zn+H63+sF30gSug9exyorMjzlEGhhTzaV6lkkoLT1Ah1fbsm0qoHz7JMUf/ti3e16OisMaZuPOnF3MR+WSvQYYuHzXD5ltc6hkDxzazk2Gcee7etKnMn+JjWpr/XQi9VMmoUfn6fHK28rNs0LfosJy/U3ueVnYp8dw2Ltvlp3RWog9Gm22+wPai4/l6LvMJi3z9oZBQ+6ZqNWXCnX1RpvKtAtHeB3xvTAhTWmPQTmUS7PQ/L59Psqttu/vz+K83lBwj0d0xoevCoC5X1xGK+4oIrw/u8ToKri8Gpjbbf9+iUlMp1w0marnCr9g+783dXOj4alLAHbyX0ElPYO2hvoNxzQ07dJ+GzkCgEMIaZniziGS9MXLM/Z+3Uf8ruJa8KFMeiQPue+8SAeVdWNT6Wdap6dxJbE+8ox+7ho9xuyX/2YsxDfN1f/6JHRY8dqMX07bw86UvzGuG5B1SAkOoB31Gr1iUdk0zM3vebe6vaf3qwuoznNfrDaw/H6HD1ZJMExFRJNdgd83kEv+ZpXmAZTeVZHX+O5Ad/ngQ086gU9jw3TbBFZeMcr/K40eRJCmPOQnG3rJxdB9sR7HJ9b1c+Tah/bv91szIml/yO3JoH1TjctgnvLB0FMxNA+2dz9ZqlAHGqPL+XIEWpBLR4q5bYsP/x9KvdD5gLBob3UbPpA8ToJuK9GKyq5gM6DyIiiBGQQ7OvoE4kucIlxTTyyPg2/33A14C10ckYjvCDz3cUExe53p3C9wuZLm4HsmgGxL3F4DCXwCMufu/Tjg0vxYr1z7C/vt4veH5YqScXK6zgVOfqrLvWS5IQlFbbatTuhMSzqUZ2zQqTNljG9rrMcv5H+byaa5AxPOBREFiyQOgSZ3V3lxZgTTPf4Zr74RLfLAYN62iIqJeoFwnkRI/pH51P3h1rRqjkSUb11sCHnipMeBVrN/3eQSNGNzohCmV4dFsI4K86sawcGJzwJ6tmgPt7DjpA+/ejEXV0OigjVYhRmQciElhlb2BmzdaC9cqf8iB2uWsc88gA5lxlf5uCvwQx/h2DtR7N0p1IBvWDfbaOoLapq5JYtxrRnVFkS3Mk23Le7JgdLqV3iv7CF6/k7XGqxqy6J5GS8z4zuXkOivJrDjn6rm3pFd7C75MFd2YudvDGyBwxnPbjXv5jORJIIma6NFpTF9TEWKfKkXCNX1OsyOCevB0lGOCKu9vl8Y8i/jSdoqNc5olGWBE6mV33MTgkK7YewmB91B0wrY3pqg5kJWy9wjFp8P/x9/UPc/67IQWMSLkWpaYVFI+7jAOhRUjqEQD6ButuxRzIgi9DczJV3OVPO+JX/ufohPL9ix9FtVLHe9xAb0w5Nk1JiKSRaDaJjqvYZT88Sz7YSLQ80kbFtPwTxn310gKfxSh/1F8IpE2+i9VepxMUVkvnJQtNmxUZbSDs80G8NaN+PkUsqyLpn/DPywl/fdHR+/H3SW7XgfMRkT2BwS6c53PyMY8wrvCmtZyXZRrRNTIasMOqTUs1f04Evc/wNxjbryfbYp8cN6yovFMlzYw8bXm6XIrKgPxx2plpcl2VKiK2c+X7Of+Zi3eHEjaaqP4+mjS56n2rlxip2te13WabVnPz46J7I2GdYhpSi+qTZh/4dtPE7D+RVfZqfDaK9x5tQQEb7Z73zvt9MXsdd53JWRcar9B1OADU83nxJYgb9aPN6379xQU/uYXfIPgRftILjx+7ICxNDRRbBGt0b4fRdgd/vFe2UDzf9jagHFuM1l9q9I/7R+ePg/U9ys3R95P7ETsaG8jO/BT3mjhZEtvupg7gsS3teD5Wfmi6NFtTcVufwvExgvhThAFCC84wZk8i7lxVctz8rI03X9eSD8NRMGBem71cB1nV7kUhDcxpcQ9u+icAREYREIiDMTnqUSboTPGCXLvIfhlT/EZ8vzZKTpVAHs+z8ETgnObS6R32jdrwzyekb+GDfsaF4JMgbmbyLrsUXPO+gZa/8AVIiIoDLVW7Sosm7OwZvIlsGe1Z2H9O8b8b7tzjvtxcZNj2ZN32y52bzPZuE3VUgtaubp6Wye674Rd4zU66/08Dg/50cAq723jeOCOE7PutFg2qHtTwFOlSDgc/Hm/7Vi5SWhfHf6rysdAoRsy6xXzCupZJw753Rwnskt4lunp1qePE/eZJnIwe4m+tRqeS3x+wF/AJH3X9jjde6DwHfnkJm2DdTjhbZmbgDJd1l5vcMLwb6vex5CVc3J3/+PxRx/LNxzR4+iTD2qw73eoUzVo1Iev/wdyfKFmOI9ui2C9lYoz4HIAYCZIAAWIgv17OvWNHm90nk5glmZ7Ose6qysoOJgmH+1o+LO/Ci/2YF33cu783LhRxe25CTRjXtehl7Z+Yf3eAfr8kUV5SVw9ifpyGYHk7Y61amDWzuSxFu4tlz6cJJyvNNXWlaFjOxFbNfxNN5NUQABbx2tj4oEX43JOUmgUm+AR/+MoBNQ3SUeXdyhIWHw+CrFAa2JakhqXf1AW5x1X/sr93/uzJJMa6JISb4MVMpeRU8Cbu9hcNIHfsKF3LrFYvAK2ZdF7pJEeQ/9XYDRsL2goAVx97RbFc61BymJLZEUxVcto9H75ogm4FhnCU35L+10uT7LUs7fvRCs+dd6Ea0gkNHJAOnirOuWd2lJRXudS57O209fJl2pieTt3+c03/XCd9CR7UsbKVFtTWjd7r4YnN63Qhfx7GOzWIauwqE3Ux/bL8l2v6+9rM/fcJnctwdTIz6KTzisEZ2I2WgzOpsZuy5p7aos0BGDqf6TJMkYn/koR/bB9QIjJfEZAR05Yw17Gr/UVNNDk2Ogzdtv30NaitsgYnlubf3DR/53DvDmj0pKdnZXxC8HNOYcrl7Lys4tyujRQZXAZ8gdbZlMXKQ4WuN0Q39ymP8HdB+hvdY55P2k/nHnd6TSY2IAUrBKYj3tutLUtbSE2LM4WFVLRd2PdsFo3Qfy/pJ78f2Tk25K7gXi3wI+jWesBKBS9mgKFoP0cv5Gg4wu9uy/ivX9Acxz2HKE2YA9cQbG/l/jpGQEHVlS50w1vuFOtTLwuEZ2DHv5XbF0lgjH7/eaRV3GX0ZiZrKR3r2lKaGFkA31lsumt2T9wrwZZzhlCJ9sVI9Rvz36tDMXpp/D6pWaRuDzZ5X9Lk8zY7DEeFlkybxfss3a2p02WZJ0ZtXeES8/K/AtM/Vm4hth8i0G3HPNommT3TvhCrR+gObRvLbjHdHxbghWRCOirmX4fxj7nOXaSF7DEe5jxGkbuB/3OpTULsA6uLckAam7tbr+s+r1dYP/kLgl4D4fdaHPr9SG9yHTkqa2wnYQQ14qwDB3S5EMMBWdA5ibTXYdeUlZ+Fzhe7fg/r3YN6vxZ/BDDOjTqIsrPduJnH5DciHIZ4ZbQWLOKSp1rz0ngWfcVuAEX6Te2/tzGR+9X+Phnqy9yuchJR1Ar41rL9TA2iVd7N2VJHIrBtDWSZZ3se1Yk5/HLif2/1EGOSHp3TwMztfdkqYA26cKfxdkVzL7wWynNvWefVr4vXH4/xI9l5R5Pvv+SJy12Z2NqKAOU54FDb2LG4cMBUBdW0pkksbODLnGAypSjDJG//1dwd9dO2c12A5i9D7RPbrnqGvKs8tyFO04U7+3QOA1bvxu73T7vRTxvvXSwmf57MgDgEUTejWfHFNrLjOjo2Jk362IHNDa8I79eAQHb2Ei8/h/qb2n/3XGMIjZg+aQ5rMzHsXqCHphKOuKCWjWXCMJeiWBYpIlm2XJe0jIIxTxP9rcO8it9fmAAARU8GFlnsdnNj5hY8bFgu1dNAfIDfW1PbLnE3/3N52EJZMElxPI/fS/xKeN6izJQ/6kRlYIROt023gBdvfdlEIo5di2mMN1bnS8xuCXDn9KwlQLb+edTXW8f/liKl7FHMuiW1tDN6zGgeCKIu8gX8kN9UDIB0SM1qyLVtWzByFKB3+D/frB3eBsOFKkKu2WRNb+WuoBjqeQyq8FoWz+ZtjmQWUyiiTf8dD0qllJOYDU3gU4ZB4JJFhOGX+KxTrzeEG5vQlIl89B3Q++e42Htb6jdBd8r4SRIoWWtQd54Evqf9hHByrDmxxuuunJZJtCQbk/OhhiWWXqv4X1X/TX/AC+Iv/qTSPp/W9hQtUTm31e1MWae6yKsAwtzO1WfZZs6C5Zo2cm5cfRJOGL+Wq8Ez77TdE1H1FZmroOr1rnuCT0nbQbkE33FWem8cvqof6NSIMO1IvGdsPzCN0lfr5d1/gR8pcYhro2gC3DmQJlUv89BR7qO4/WDLXE6gsLmVWQWHAnF2P69fp/tKYnwhzr7J1xN9h6h3oCPbdrk6ai3HEMLo0627ZWdvpQRcxHmac8ucj7jpJaj/zBRIkErQ6Z4sHkfJ6mzzbOi9+ZjWcwv5xFevcANz81ogshP9QZ/oTcLBO33//XpUJ24sLzghRTn1O0Jhk4ZSswOXRJGR2bosaCSe1PWccmlDlY/bfa0+ewl1o3tB8JPkzGKzxFapjkv3F72uNR9wa3G5xzMhEnuv8CgTstkSCUz50//777kF3kNju9RHLBsj1G9bPE5HFdI1l3QaLTcsz4wAMDbF60Z6+S0+vp51bwq+B3YfMKBVkKgKAIDkaWgz3aPaTvjVU5LrkAfd1dzyFRauV4bZSbj4NcJ/bHtbN9tK60jypeTaD4VOwvZpunQj2K5in6unmFnX5tLTDvFw/3W7r06gv1/wdk+af/d9BpQJDKFaeInaZ93rIoLGIqidc8NsCJN1hF2DinqazdD/5zj3/4tjDT9L7f5yxl9zCu9//n8z2PD57f+3r8WDEIFvFgrf5E7SPjnuWdaw2tontfcx402hkfO0TvMFj7LT0WOmak0QnYzbbiX9n31D+BvoJ3hSDmfBv574bDvLJfYTrzahVeBD6fmWSl92cqRrnWgVSjFMz22Suu4hZPrWUoVjfrUF3C0j+Is9mdggjFm9Z38l2puHqJbY4SJ4NKmmka/o17bHEyu66dn4BX904NGf75fewa2l+pd9PwkPvpjr6gDJhVc2Dh4LuE63XhSfXbdumrpnjUsP+/DOR+AFPxsMv18L6m89Szgr+gQ4cPi5jAiv46Bc1xFdXpbM+C3tdynSgNdfhy/F3vu39MHW40dThjJ+FxXJX0YJ+vNEDQ845RQJXYAgwbdh+ch9FzPjHPxnxiJvx7rpezM5457AfWD7+2rir3dPNLmboumTNFLLbDvDTKmUdN5sFiuK8AuCl0LlmnY7g0NFS1EBVSOMTZ/lFOg12nTPz+NbLPvJ95PX6LLh4OphArBRKhW6SHH4xUC8HJlRd83JtmvdlJv2nzDEv8iLFd6ywYCGHrwVIfbk+JTKeROtKghsLFkzVD7OAkjpQjHbvZF8uDwRHTv6wXjwhV9MDYjGvV7hie730nQrCGBy2vsEhGMFxmQHXSDG5vWU0XSmVkzrHPDklu3cfiTa/36/csF/7kn9R3WPU7IRmsMRLuzGx7EgvKho8exqC0HnOQM7YGZubORdaynXHzD52gz9WmLIbvWzJ2qMp8FLdjHLIuqYgMyLi89F6HKsnPjVyHu3TD8WGV2XadFy/RwVerUOE3Yf2pOFdXaibugELNrOgYn9njRCazocLjxRLqQ25Z6+0iNAGKZsI8dvG+CrLeAPnBN9tDNHXxTCHJ3TdbR+BezjSqbqCF4Vope6xJrGLT/ATnpwP838R20D3QJegLjgFhPyaOJ8ELGh2RnFplLHMtVWAQk1tae47Whcy+bnUnBN3JIKoLX5nwLB13uCB/29W1P4kxUBckWJbYecr3WJ2FudCmYG+/UIYN8CAQ+18qxsnOcuEmCQH2EesIYX+0QcY2BPT5ISlrAW12kvNooW6Qq2PYsDFQyciggBZxadWQPAFjWlpV973T4f8NW7fm/Zwvz7iQFeVFqTmbHFYu3XQIE78Qj2XuNaj2kIkya8u+5b8MUf1MkfgsG/36UI8Elf7M+TYOWb40byGPZbvoidkt8rXGcT524pORD2+jymw1NZgSGowX5Wef1hf7/pu250h5Anw7FqNnvcrqaTqlMLfFGzRLQv5swnohkoAPd61HlthIXDZj/9jJxD4HjnP8j3axnfg7pRRglZF2tPbSe8KqNiHxvmiDthIfL6kzqD5TCqocUs+/Sj6vb3vSAKAN73Laz1/f99cPd/wrT/19juFxB+vf4CfOf/NnD37z3OEylz3MzdS408wyvfzn3Z554JK6JgARAer4Qd53bVYzuw2392tN6LP/lrtgn/ofxJqmEDxw+HC65n3mT1mdhjbm2YEWe11aNuDNVshRpE7qWu3ZX/vOcMiPbZznlQ7SSn/ZzWFfPB6iw0cAXAD+Vs14DnzXf7yyrm/G6FQ3/pqz+NwnvdLRNPduLM17WZEPFO1BFlm80xSgjenSieBXyRtmlbs0GXmlMg0yTRz6PI9x3z6M865wdxHAPqxvW0ZAqM4qtUunJn2nr6i+l9l+ZWowZsUg7mlrPv84+OJGCw+/vde1NvIcQn4qwkk9R68Wg+CkNWZ8NJCmIZ6xRVRmyjyV4+X8TKHaLR+TNMeuul3rU7Ru4s8pOXEoyqFE5CuD+EpoQZP3fBwpjmijn3Mp/1iPORyqSW6V6yin7i0Ncrh3eLs34h9qS3ihCRAfQucVVS4w3c2bRocyGNz6BpurU7DsXOLMPVuy2AUH6u1dff1/K7u68KTurJo1yf4U3M7PC6uQWgwbWCaaOzbNXWzFZyOJ4Z/HoKa4aIT34Ezv7cGw3uQI4JB4bxBJ0oDodCqQVn4DpZqdxplGHU1dR93eZt1VsSNKI1ctXKcpj9B53wvy/i/wf9uaXvngTyPufYHHwji7EnEEFD1xaQKxoHuOjZwFHuKxUBre4yOOl2/VS44Nq+mQwiNxF+0qFb2ZXbIWZuTdOOp80xvF99FQIwyVUMOYjuKt/t/flgEzp+Midv2TFA4l/3AsYnHbqkDKQOMeYKUa5UMLTlAJMrIrrK12XG82gLv4sZq+u1bxu2nw/40hPC8Fpf917TJ6BLCetrHIyPbOOtAZEwtZXvdsqLHzzH5WxLPXZc11k2S38skEN4fY3WQWj9xk+a0TdCybqgAsBui2tAYOp5xCjspdvkF2aymE5UBttE5F35if40A/NbWepOneDvvxBhH1EZlY5gdMaUnjZRoDOAjNQ045WJJa3TycW+xQqmzuc1g2P+oH7+Vg78+ro3MT6psdqKlZm8vvBM5lwXDsB8nku6drSf51IlX891siocYDR98kBCfiLjy9fexn4vv3skh1jl8HO0nu13Yvw0+7auVXBb6mJHJca6HKdlnehIVE52/jRWka93O/+9J+7vkyxhrbtGQI9SX1dAdL7oKIW+hpoA2imy4LMatRgRbv2VICj9jDRRRt/jJPe2rmfCbRAi7KIK3+a6XrwckyP7veuWRK1ZgghC+Dm4sIjGftJC0/Kzw+i9xOM+LGBqT9qC9Gp3QHgRF6WUXnOIFc5+CwG5BmS+9z7B/eoQPoGG1kub8Gnh+j80Mf7/A959fvcn3ff/e3D3988rc3dr530/W1Z6ipXnm9adGPAbCShpB5zU8rABPxZ7PxjLUqdTYckFTbR+ajuvdX337NBdIXsCuIAUEzqGIRXu6JJOSxVrq/FhArxyr9LbGkAGZg6x5bUvXLEfG/4PQpG90cGtbJGRftpCz2Wcl5RyHWSbF3o3kMgdbg1ayDSzTWb9UwRB5L2DFYLdvUzqSel5P6M0x5Y43Bc82XAPOJQ59aSs94pxyeA2zFPkUzeIzID+ts+zyKt3/l5URJ9M8hohigEv2sKutzmHzdJ9CW7LJ6nXhqfKo155n70AmAIx96Q/xcy//L3dDgH1Avr6ICGkt8jdzpCYL+FUuPYk59WhXFuNmaiIxc5zr+c94eDlDmD6t43upcD1F2AkfMuvR3Jpa7YQGBLCi+ZISFExGls2x76cUwDWUZBvi4WHYECtOzl/hJ1uj/Zu9oEYBI96EMi1sbwNQImBVy5Vm9AUW+tkrttqDdBI5kpYVbqWvexbg9/y04j497364Q++s+PfTxI1U8HBb11FBpQ8GA8g9O6Z3lZHxRoD9SQkk+ZAI7H3+r5x/DTg/EVvEalbQfTP97MusMu6qWI91kNRpDZtaI9ANeZsIM4x5C4Kdl4uALTmXKZDrj89TGB/71QNB8z6lz2p+U2t89LGvdY9NTLWsNdtMuWQlbrFsGsuuXt4xbqrozPZAFF+3uv7pc0GoRW+4veTYZvqdLYuqcPA5York+cs8QLvUWNd9pXFvA9xoC1O1xVDBSJ1fI7rJy15VxbQk2Tr0c5174NNDh0LRJ20z2gdk/NN1qEa+NuSsIE38hRv4Jav8dOU8Of9VvBXMPZbiedBXkjGptdxMFzbqpY1TIYat+FYWMM6x5Or1YoOr8zQLkMHvvbzWgy9WtoR4gw49RM8ee7gTC/Zg15RKvzCU5jVopVMm2jqFhMHuE/JhooKeSUX/dnQCz/8z8tnwPUCrsGfJAyzxTIfF9Zhxm3fipu6b9Mpr0sSplydciwQQZxxgtA9Z0N/jgvI2bv9m2D291bjf9D+vVpyEuwTy45Xesh5FjvNekHXKOD1N9nnSSvBAZkvvvnjR14WfOEbkxMG0AE/UjjuZcVyMwc+TbIAj6fVbPIi27E6H/nayAnklLIwxVPr2u8VHh+Tf0cTfJ8Wpk92zV5x81POQW6TrKKSQPZEJqCje3DsRBdQjm3Ess58Tfqq3n+aSP7+fT3qbvAA/v6oHVHP54XpflK9TBa1Ee05ab6vYwsMvHGcmLys1pQ6t5d7p8bPvrZb3P01+PqX3j0kjwY3yQJe/DR0vZRrLmo52mxbvze7bhzooZ6uTEmJm3O1exvdpx/x/2Lz/18Ee2/NuQ9u+5GTewD1/g/Buv/fAz2A2K+uNQphjwJkeVK4ggDnxU4Oe4CPMf48K8OCSLyvS2qK9Xtue45TPdoRDc/Tr8TTq+7y8gffT8QnLceLytJOPge6Ljo1XDEEpLzi6xbZqXaya1Van5fn+2WXGX1uy9eLQdy6AeAHnrwUQt7x7XCnF5sfcDPzlhdzTCSdR2MtdTYO8AHTtK6RLNSk6+Pd/rxn3xkHv42eJPEgZquzrMuY7KbxKlS5F0g4MqnzSDySaOoAr21KL0BkloVx+nnUj44K/3tvLeNP2uLHYGhFe2go7HZf5utYtqtOzi0saABhZQG8OfF9EZTNYr0I+9jFX/SCr7fOOfr7JBi1mcQ4xL5s9khijhEDT83eXLQV8J9gnfpYWuHUVoEvZUj+1boj716XuypM+ZN47t0uRhFMIUN5nvkmMl43Ghtd5zSdmbcqUvO0rlNZa5zNT537Xq35gkSYvKSgnyjtb3je9gBYMV5ugwCzlKbOqWpLhyyXmWmY/bHzlTQ5CNlXkf7zcTW7sYqYuSZziXXkVsgGL7Tv9FjwrAerF2Kc2Ckk8KJOuR8NTyCwr8a/V8bmXn754HZ5WdNRumZEK7sIhw1PJUaK6GWWMkSbuJMsNIDK0aVUi/vAr/cX/OYv6Rb+pKGx7jbE+9UWcm4puh0YIiMXkjFbxYKclLFSq6EqtylFoD0fxvb35Z3u5UT47zPNZNRQx6Tni4+5Dn14IpjcS7kO7/sleiamGEEPpyhE383zjxTN3z9f73IZhaD39ajKwO0V5nBNPWc7ibKi0mup9+KHo4Cp+8bL6KvhFXNnMeoHJp/r9eqB+OZ/vu7VME+YaPQ8XbmbGtW+Vq1idoQI6Twco7XHNC89wb+gG7plnmiJuX/Oi7wFC+5c+RN9GKGE42rCbtEznk0pQagMcIW4Lt2g6MB4n7cUjqY6zeugSf6e1jvLdk8x0EdMtDiVlD61maTfTzl3tb00oREqbGFCE8Wtx0GzrRxAcgzV5EPZ3hMu/F4A/IiyreuqBmEy02X1ambd2GMNzZmbDbiikdHz6P2gUmxFTROc5IfbvIe4AYLB4/CTTTTwB97RtsdLidj5wCsZZwzBiOM8ZDlOMp1tnxUpoyX4Y9DDfnz8mwKAMQJE+XrU8y86m0xrtFTgudjZdTm3ENdlHkDjt7Kju2FlWLjpQ44KtDX8Xq6/r9mnWwbk/s8DNk/czJsnJuli8lbnfhPsa16JagQCMYEnzA2JPXHqz5HBa4rf1MsLVH6RewSPPlpH4yaa3QnXafEbEvcAtKQXOQ4X2RwheujlFkARQ5GZ6aNPzfxnLjpbQIzLik29pplVVaNc/KFWguNcU4NPOtJyFLOe09XXCSjdZ4j2tX31RUYRUI8nJQAw57H5a0nOZXYUSrEiK/eShxLiOLtjYg0EgBoF90jR/vta+KXTDGZ4L0B8NGh1lsY3s64oDoM7O8w8h7AbCzg87ckujY8pznwZntfLp7Gu4dcXvmIyB2f/F2LKEzmGHZ3ez/ci5Z7UsNLEteytgqH3kMkt5pfmjfeKhcxWm/OnuHtLfv5903k4K0Qf7SNcKSenhujYGqJrqM6eNSC7uIGDAQKgHXEk89jN1DLY56fx/w9/eygMdIHwP0/SL3wWEkIx2o6LtEF3lrNWPvFgwUCA+vL5MiL4+/OGIFfryWd04t9H1OfpTPRMQZkWDZDPEqihM5/ZMC6Z1PWZxnxkIOCOdgAH9H+whr+nnm+BPf7E4v0BPkhi5UWdlmYvAnxNzPRc5dZKgf/IyAQaCMPfum3tbXe/gPc94PqX3P1T5AkVtV2SqK42lmNP3U+SQCwjc55EYt7raIDQ94smi8h1ud7Y73F9vzwUI1/fX1/oUaeH6rzlaSxkYvwYy3VKeQJcC5UwhyvF7hCrdGaZxaTqJCn5DZPv2IXvAi8mT/oSRx9ermSe03rJbog73fDXBmfWiDUQNhnxZU91aSSf2CuEP1f571tvB7G/tyrsI7GO+VThAopizplZekzASm6KC4iTGccKAui2Bu+vIt1kIsCc/3n5l2WwW7j+64n+Q+piCQTpfCJgJXrTLaFjctPEi/d2MLCLHWEKscD2apG/GvqgmvfGmL+3DBgc3hM2Xzla1oY2fBFwHJmkOi4a2OxFoNdVNghkQ0aS8KmW1aqd0N/jekFDMItbKvvJnLo4zMYx9S1Zmha6sPm02JdrndfhLgovTLbeNkRQzuZyg6mPyf99a9N8c/CGfx7tuIDYv0+0hsMsJsEDdaA7hEq6R+/b4kS++6pmUVvzmaxdwG/6rRu8gxegwnuK9//9o+iy8zksB7vH7PcjRaqvurt9R4Crxl7gqhXwKMUyRJcug1rOT5x8gw1EGbpf7slMSN0vUc7kNzOyINc+Ylg1SahWWQEb4t0CKDjmNreM/bKx6XO70HshDsJ3C8/XE20QStrpeANm5TQCCJB1DJc+TnD3sZz4Xu+dhuElH3lu56Qj/j2udwYLcCH+w9kT1eXT5tWFQ06aXEJsfZr8xM8qkWHYyHnNYgx1dWdVjBpu8oX23wTWK/7fyysB2/x5sjd1uDgDN73qcvc/AoSyA7O4TosofJEy7AA9/UquySNa8FbQx2u8J8nA8f65u9wfxP9iJwtHtLipXWOWuiiM3ELUumz3+mPXI1F1xz6rsQXn9rR8Znfx16tfA1w9WMeTykFvx4z5jGYrE/b8nroOZds0EJXqeupzWNF5RU8LIUOjiaTfKgV7C5sieKu/f56s3QYcqFvl6yRVv9ji+Lovpt9rmhKKVyY+hIAk9yHxFKNUmP763bfEzz3dTfDXk+YQh8SqCNpjJdsAjJ2Ca4eJlu8LsJR7SWwMul2X2DO75sgr+vjdV4HnVo0Bp8EftQHgfq5tFS6B55VqN3EmqKdjApa6eGeCjAs8iEx4D30DP0nI9HG879QmWMU33K0nqmqC9xnZeuDagu9qPTCaz30tA2KKvwe5y+FXytJedc96YPc/FYN/HKw58eHPLQInaVtz2vlwlajvklI0kehT6G1wIUSJwvcNMDbNH1Dz/fVWtPq6tXceDaufwkHojTvNUVLkdwYXW0TB7LQ6lvuiDNsiM/eCqeiFUOiT1PjzVjHAfynwridboLYrDAARNgDjwgKZjrS8Ncj2wG++cJS2nkZNLNLT15Hw+rO+906tvcUewbvfNYQnXc2XgytLbFnyAaSonhCtur/EFhteoqrunAXgxvWaKBMb29JnY8U/c/+xbZcIENW5SpaLa7r4gs41AfAswgo+WOuF4rkWu0oJeOB/xcZ3DZqSF7J+EvvnSqUZxPsRuVVH5j0ecz7ZOUmA0m0ds82jQshcC8e2kv5Rz7pX370yyfTWef5+0mQYlUzcZNwoG44M7lfs07b4AMZXgZLZBetK9hk76nyyMxXHpyqHXkzoXt319xt88AOXodJcJ1tSajMAeYua7LRJRU1SUhgzFAUcZ/06XQuSo2D7cU8Ev3sG7vnxb/pEMRNZBw7XI+UoFxAatZV7jFVOm50OC4jzvm3sshc+p662o7UP60IvBbJvdgcV/KgAOMWD3A0BI+A9qpIqdfqc1zNWfHDnuGcAnESM837OARFaxwfS/AzH0Jv7syedmoxouV2HXss5piRP7va8HLpGg7MpMnh2C4Sdy1RFHO3acfsk8eg7EYruJX/sUc1bH+LWdb4AyyNtSO589slrS3FJclX2qAoXCgHGRmsOOl3ltw79z7kaWft1ZEOR6GFduj4qPpkOG2AqxKKycJvtXtg4NmB7noOnX/5zUS7mrYQJiJxMESc1j6TLvOMTfOMJsC10s6QrgBPLgBHXiA/7wU/f7/zJN4Kwcq+Pe9AYagfEebZmsxTA8U7Nx5WDOtd4+SHSpSMyiLAz9UucjO/x/JzXW23q+27bJI+0IEKeM16Q1rupme7Gc+P2Y4Z7DRaym2kOdGZmHWXRIXdqV/6Reb67/V9BEmz+75PYHwB+hQsvqp/EnpgTK/22klXMVcs4D8UmQ2Shm7GMgyfe0sftvvYg3z2U+M4YPtq1NIXrYni4A7PJYWaTxmWnvKAJmYnXsF0ZLfMkggFEPGcSf1u1/jltfbFz3Y1R83p1w5uPBix834O87OEklqfZ9wm4HbgmJB1VkyL/mfsX1NQ8X4gdjFnwfWL4Ma5q0GGbaXC9XN/PzOJp7XRJmvH1IZM/EkZft4rWs/mCtGyaUbOJ2MWAazy5+ZopngBRR2Ivva7u3J0xKc3T2S+LzEeI7J/lg6uQaFSxHKs+CtKeeT2tet3r0EBPbv6F/Fnr6o6t7YvbnV1+Qc3rE94yMt/0CV8AROYKnJl2qyp9YO4NCbWOJepJMqOsL+6S8uKmF3sArGGfJo8/70ZUQgDTMPznQThJPWxZBHuvHzrOxhtjOAK03vo6rn32ZEaxHchkG7EnR3Bn+8+ZmuwXke1+aWO3I/GzFCE9vFwFh4VZ3xtA6yZmuvBa9BL0Gn/DJHs3lHyhe6Phk/JuPjUwETFPJh0RDHzep4VoMtLoot1j8s5brRh1QqTiJU02/9cwiXiYNAKnp9U9RD6NMU90I5c87D6tdhvMD8UjPju6OD990/+jrf+ajr/CVOF+qbRvCwsrdoSUW/xxaro0LR1b8Z3vBwZxkFon57cPqvn3+tO8MD9FOp3l7EuTRM38FMtw3Q83M7541g80+TkscVKIYit+64VvxedbUOP+jA8isqxinpeZMwgULcv5Gs4caUmo7CarHUdqO8S0udE+rFP406T8F73ZOP7+i+9FWU9SydROxhB4iynvbMJFp81v9/qSKm1B+wEsIZEVWF86kRDngn+bLukLAGCA87cG2oOITBKcfi7X4LLJ7fBo5EOypEXe02mYPua6r6NWtnV/lJDSR7T9v2RqetRipWimbpYNJVHyeuorIE7dkSeBo90KwqlHhndxUCQ/SOPfuwYJ3OC0FWzcsfg2wz3a0xqWw5RMHdV1Ex3fCyGbKjaiiq/x22r0mq67hXjwX8SeVPHELWzu8myAURqwg60u+6gYXIU+707LMzt5zVxuVGxyg9/wiSe32tRbWRV/UzD6J0vOBT+ZwVUfPlFikU/roUecBtDJXKY2tnO98Egx2HFcvUf5scOf/vU7KX8L1T0wwwW9Npj0ufbtUKocd5dxsVRVo1Z8rXbnJMYb79c1mQZ/gt9MzcsZwnl93w2RDyJyCps71FJzk5XH0VXW5Y7PkR3V2GoBA+NdzSpFMutQXPs0/+I34kUUfCKn+IGDGsdy7x0yEDJOjw0+jqjhhGYT4hKPTQxaOuv63KspXHRlyv+KQq+KBqeA4vkjFU2y2AkhG4PirU/U7HVK8C/31IGKrwtccGlpvASxWJJF4P+htb9vUUEEHoPTJ1J/rS2KCNM3f5g6RTdd95LDXUV073Nyer738+66nAqjaZ3Bv8y/iRr01txFtz7oE7maQ/PexE5WtnM/XYeAGEKO/QzcA0PaejAGBVGZ76dGS9vaZ0UW5u96Ibwcu3tsHrj406okUtSK0zDrGcsjI6/Ax6MpZypp882MW3gtnCsC8jXLX1DzHlq7R/7+PukIGZju135dcHFSO0nKkgpS8tKicyutOLIgNYqsGp6PcmIn6+9h/Xl3k4I5/n20qyDHOg6gUrEaek+e02xJlvnCm8GT682EqVxFRNZmvAQ8J7N/TuvtMoAsAK55QiVFmvRM5wuvLaW4lmvJaXBBZ7yVbZn9su46ps1NmEa/UoI+nRP/XnyacMcIYLrgK27YSLPxOgAOutFb4j3me7FUgLdKi850oCLFL6R5VWkwAcIAB/dkMabsuQ+9zf0EAOqX2ofMgDVkBsLCcfEzXyEwbt2SjdT1Viv+dfCvL4jvOvx9wR5QSb/x/YIYxOGE+HxOfZ3jdqbQb6F9k/0MVHLZdglgldeznukX03y/rJBSIJX40RoaM6iU23K3EjI8oSiUPfUi+ely4FXsfpFZSnuGiyzJB2CB039uCTmOdk7K3YeWOR6ma6ROoydT98u4c2xhrf4EdKVoTmFfsFX/FYLWaZQe+CVaHOzgSYhI8hb6qcYOLEtfaPdHr0EYjsyK6vpRtAaK/s6e0D8ILvMT3nrWdUAozj4LUwNcIe3OI1DK5mHymEK6plWdEPcz8KWu0qE/gxCUv8IJAQuBa/ykLrk0Us5p6TOE/OUeA3X3/oUwUa2WmUQ/2XVXGcCunjqKyPRPvvBdiL/N8Nb1f6L+vCwIn8B5suulHsoGupqWuoVovPNjEn5x1OgGpOJQZ1z3sf/6p9dQ7Tf74vgvedRhcNqKqIvYsDSvbutw8jwQeA5ZGzNCMKzuNquJoBIo2ctYPzNGf16i1ne++o7+T7LW0m5A+YE3cg6BPfcT3NS1TcH6Gee1wxWHE4LnjquvoTUBp/qBNH9f4wlg9nBgTyqgbDi8VplRDMe1gB1gDuFxPZtj/OAChRbAhc2N7KuvE5XTZ/DnNffzqhje+xafFJH3qXZGpkncDa4GXiCLXbSZSH3guR4L6fq6RMHBdXlSpN3nGiP+plyc3RIPT+4W3oDtTIoVJ3dhNmkYmqxbPat3xmR2u8e00uyiNnNw2HrM/jPW1cHaiy+dE62XlA+ATnE5tZL5tNPMBKP2TL7Ha5JLu1Q46f+qGS9XyO5W92/+JHRx8Bp13g3hmWySbn434j7CcsvsVIhqRIKvJS1lciYDlIv/dpCT9+1i9G6AfqSy1KkuSwzMG4EheiHT8L72tVA+wd8ngKYuDy0Azjkfth2A6SdP86/a9MQmkpSmMqmzlTLvDfAEt4yNZpTwm4E/wwBfIfGR+8KXwn7ALiC099bPu3XtFnd7YBqYnYJoUtWywXuVXaR6WS+tdTk1Icmu5J5iIRhPnpewyd8U3r/2kJfm58vyfXfzVDwQk7FHQq6Tz/uQQIxV51JthkI07RBUxIzEf64UdrhcSXQGpihksxvHKJ04hKrgwbM9THdaEFfmKWx6yRDnPq91W/q79wTfuskPPiHqLg7g9ZsRFC7sfK/PIIEkimuGe8DPfXPxNkBw7nXWcPE/mUn0ZuMQtO52kCfZwgO1SUJYumhxdgEIpdZrvZJ2YaE2KzHjme+LNxZMY3GTG2L55Sb/2rCWdb1bTsNuDfJS2A1+bh7gniZn4HvKZTgxgy2inbjVEg8e5lN+ess6sa87U04fqWi7vh/mqleGe3MsvYUpkNXVtLB1yntHCQDVOa+6tjYaG2Ktv+f1b8VCs+YLpa7WLfeWK1EDozNKn9q2HDSFC+epz/cS9TFczdu8/BYL37vN6NddBWWP8sgHcaEvJ6AIW3e4TMOHagCzXSWuyS0T2nfJ1pdwm03Shg8X/w95GhVtnMPVF6oDz4prHZluEgmVByDpdOtf8Cgmhlzr2mrXl/+Kacix6IWSa4ihxzofpx5puQIuYWfyaANtzZ3lGJ25fClHyUL/KyrsjZ+TZnjVuSlpS1nOBgdXGMdajW2JeV7pBXbDgTFJoMn+M8jw961szV+KaezJCm4gp8vC1SXvdDpfT3aaqOUGocVLEx1J6FWMn2i++Cnng334wluv6p5i/gZ7f3JY3WDTjbu39WYALMgMX1hFnIqTtj6XdQ8FQuWVtQgjgbWyj8tg78BFCP2+xaseXC2LRCu3SsOxGsrGuh8e3RsE+6rNfvIjAS7VBT7urviimY/td+/nO6cGMO37kY7evZM6H3beSI5trJtrMS97mqZqjtLASHw3s+5qQ9Mx1owY+p0UZK9gAjTy1jR4Ug6SW/VlV7HMksbOzYKci+EsulZ+6GyR2oglw+rbc00XOvp/LzAs1Rq1wIkRj51zFULWWFQrU5uENWlKNvl1ba5kEtGW6Bk+lnFP+r6kzPidOXmiP1E5PGGF6Ccmzd0+XXapcHZ6vUpXVwm38wZSu6+x910Z3kf4z1kabeS2Xycd0zoFoU65AInddFLT1SPjBcLK5OPSbdD3jlWj7O+6HfzaJ3B3d389yT154LwLvhajT3Zsp9rravxc5ExqE2esO8cOUUW0n5CIsQKq+SRp3llJyu4c6JOqSS1yHL5nFI6NzUtcbmJJLmTHwpIF9py24LdyjnPGZcKs2d8GjX/tpiF85JOIK62qqHvp2DR847QYh7dxAN/L63Leix9IXSIPbflwoP9wVqtgy53aVQ6xeRK7ZnD6qkYRLrT6QwaMtsPucj6P1U1JS/5x7+SnzfqW+byrkw9CSZCoiDWunRIz1UUJnROLybtTRSf1tCm+OxnjtF6HA9DTPsH430sZp00tbjuZxSa65mfiw/kd8w4US6Z0EM62uON14DYvEk/x/KTh/3z9fc9L/r0ntJ/k75bz0te4MxdHE+lkO/DySPF0wG3Ks8liTosKvtvYTNLHpvSnVe37z3tN4TfFf/mTpvi16T3PeJOtWkAZx5yBnKg2lZG41OGKON17EuYAYQTY/dz3j8sAx47eGX98V7yetAmRcKL9zMEK5ho4iiuxvlw7/PB4zK3Gy+VDzI46eYhErRgfRPPPsg5rVidbijTeWa72HMMOkZFLHjB4WoosRJV6S0kACknk1Gdg/3XyKeeJdhLsPMohqb3h9WWCLphSpoPIhUOkWeu86Ma3YI9l+qQK3/pMt9AxAq7wpHa3sC3xlatynBh8w0aI3mPCgH5lVCIF4q/MgZZKd4phekzm1+D/OS0pOdxQ7uFocoDP3uxVDw+XastUT+dUsci7Ath++a3n0viYP4Hr73uj3zd+ddI+Ccih1K5qmoOiJImTBHAcWwDfE33cZ2raEQk/FjRffRwieuk/+PPPe1/wH/LKqT2wDCa1o37d1xH1qHXPBcuMSHHzGLoAlbDTaZi6jq47pktzH7ne/6DqoAQ9AZZfOaPcz+4yeD+4TJfguOX9XCiaT6c6inY2QiZ2fhQk/n3wqezJmWLwPUI4zQt8SN7O0nce1ZrjXv0augQviPURg/Zo6r8J63/W+xBiIebCFcxNsi2YY2mDcjPPbZ8vRvdNFdrLKtu0YAgFQ4X+C2n+ldsBjcdLbZnsjNrhWdm4Tsc2TDJ+FxtxA2c378wypOW6HW1lv8/61xqXXFzDhxEiOwMPbOGcArC5ZSGOZnoqrtTOglt7vBCwpDl389t0+q/z3PFQdtJLUQecB77F9oCZtNlO3NLdyDlGAMH5dsJ7bv60A38SeOzV/fT33qz29++TywUg+gJPgHLTSmwVtYIEDnz1+yTaqCNExO4hIYCqfkYLM79ToH/ffers3jX+9fXkE2Ld90Xc4wnz5IGFBO6yK0SQYZzBdspJ+XYyasR6cNfrFP978/gYlyICWD23Mcdyy39yVDogTbwt4oonQ9mdAGeit1aeJXxQ4X9op6EjsZUvmPS77hku+GrnWeZtOHqwsO87CbPYJbgQoIFBzEz/0v7v91qLvxggFHvSqJ6s25lQFGuKVyJsIw5dDch15MzvfQmHKMDAsw8IIPAZ7PbbTvOuFPK7IEkftY9TyazniOIIr0CwlbsZzPS5sfWqUfeeFr+flU0nUmA+JyCA/5yJl4VZ52lVWwOEqCubtyI2De/HJtLk5PXRg0BxPvMELgyHLH/7aX6IK8K3F36SZJg0GLNdyBLdMY0pLWeEON+C5xOcEY286NM7Xti+Eb8SJT9lePJGa7c66D0m9IC3blmtQm6sH7KxI8uV72G5LqLiGEfZV50gWNuSTNx6CLOSof3noLyyeFzHuXA09x5R65QROWV7FXfVCwiYA57sdjkBEQKniI9PTe3fJ58COcS26maN18kxv7Ylymk+ieLgh9kJ5scTdmx4+N8MdF7bL655y5Fi8kozoCdi1V53wVu4puy2nIHu7FkQDxSTTNQvjkQd+K0w7lSJsyzx1238e64r15o7nRreAcpsSHBKhArTMtS5CvD9DJGOkDtS26vL2Zjlt0v4Z5jm69X9/GREGJW8UZLJZZ3swkz3ot02zJxW8Pa1h6ohhu1jqRUZdUX4/e6Da17E9W4zYMBVntTvEvBuwWxgyzbXuUEkFjjvzqUToMySkoonWcXlc+J721z47Oj8Pwef/i9P+v+OcM8/iTR+RHv+79No/OfuhOOqZjZduSsIHY56Rb9bVczeA3ZbmInIY3M2DCFO1+xm4qfOyN55HsTx972l7UGEGBBGxTYdSJnuiqMtaHfl0y7HXhF48rEuxYOxis0fnaycYf8x4df6LXgl/A3x/EnugKtFoYSqdBDWhiS9TIMWhs4qRolLMwKtwBAOpQCei57Cp0Pmv4C9rW3T5ot2FpEhqJSdOZNGMJUvNA7k1b3tYo+iXICtV5l/G5r+eRzM7KtFRbAVcyEXuuK+sflmv2pjKw3pRAGu/p1eyu2oLIiAP+jhn9Vg1lYGwykjySdP4I00m7BFh7aDd1LmRO/lyn5jiJaB+K1W9slsvrs7vyh8QfyEY5ch5SFrEeBc6FL6NaldiHACIVCOB7PHJiJCC+1VI7TiVn8lP1566X/uCvS9AvGRfGc/yLWTZVHErdfabGadE5OVoTtyOhv4U2s/A0TJcbN7E78ZrH8VQIUoLoQjhrMuCklpbKeJLeIYw7RdiLogOb9mXOUqY98nxf43vPfCKRRTjAAfPUgOo1LsyjzVB/frtjLld1VH3Euk9dCrCsWUXOnpMk5nAGryMfh/b1tpO9G0w60Rl7m4XZBa8Ci8dj3vJ5uAWh+BIWzODKBJiDVsv20r/5yIPnA4XMw1lCVvcb3UNEfg3CIyCBbjumqdZhoXF0UE1hEvcf0mh/9Zamm/gcKJ/FWTbSqGbeyK7wfTdo+3Epo6rzIF70YEhxFtKjr9VuT+vvsTANgw+qRN25yDTF5ajifK1+pk8JYt1Z7RbgAqKOsd8IKKNB552oEHKfmLU17AEgj2nWB/on7UB7VWp3o5RRTLehngQ8VkEtrxqlQ4jFoVBmZqAsDLy7hP9zl6I1jG2asu8qRndS2V3NoafJmZxJ1yPHaJ76X213lElpDGYd+2w6eprlua0GfG/b0X7Buz73tbyCOnwYRXE+8ih3tY4KhzbZ4FBr8DTRAaVekv8ZF52oVdTfH1k9v86YKED3kXhp/kX4STG737O8OKJykdKeXwtVQAYKsj2iIUdiMmO53BCHNEU34Z4r8mAcPS+jQLkzZdJoBbhVDJgVWwYOwi96XF2s5swNsmbmw4usO/5OYfdUnxAce9ONXNfMuXOLjLedW667izpLui3Pg8HetYduwAfVX0qZN9vzVTAAK8euue1Mnc0nJIqhKA4fCjygmcgwl5L5C2Itf1uABYin5kGs/JRST/p0v6ei325+4bpE/SFMCaHEk0rmq2rIGJs75spq3whAPu7uXGehy29q3qeVL2yuTT4fGjCA+kg/35elK7OvaZVgzB/nRXL6xNi1irbR54qcSOyouRZtwsOICB2Qosz19M8yobfH3doBw9kWfpGpnp6HspXFwVK3/wfR5joT7cMj106iuSXtSg1rzdQx/+E7j+uZkZMAXnhi5pcGrFkc6op1vhK1IV+YiDATNlCPha73MlAdf5/IU07zZ39HV7+Cfx2F307NthynZPpkSHdnFnI5pf9ZVQDlcCijOWs16l7krLaeX/OSFi5pkEsV3azHzl08J7RU1G34LKsk3WwH1OZd6o0TJ1Ewv95K8Ie3tdODWAN4+EYPBe5qC35jbJAOueVE19DLXfHxQsA7lsQpuuu2BgNgfw+ANp8Pdbv//G1Y/27qFR5GDbSj2l20b6tZ6XSw1tVMRj0ONmjQrLbcyrw4c5KP09LvznXSn7AnBNnozTt87bJnqcI1dajXkeO2+nVye71CWByx++YwFOTBQdhKAL/ZWP/OemsM1t4N+tWuRB0OKriu1w6u7DIRAv/I7HFIANG2HrEmLF1/SpeFP0QtZff9GdHn7i4dHSnNZZnNuFaRtoTs56d9gStjkTMzvNswSHfLbpqAlvln50sf59sJPYO4e0xSoXzYiLi0oILBJL4ZkXtm34VlOmHsgv7txci91/Qc1rsgPfuzPvisWTXJmleFIpbXtdpTAQVIygxh1+WDnQ1mfDt5nqCtyameUcy0eP8Gfjwp0x4wA2Htg8UHa+qQWuEllTVEHgydBDVwP48NLNFge81uMdrX3dr4lg7/4rqHFsG6txeCk7Cwiw1DoAYUve93CJ1pEVzfM1+FsxZd4Pa/tvuvH7PfJ7r/Di+JHeR6rLzhifnGD8Yny7WCvEhsbDYZPJc691GdhsPa1iUmTPn7Ice/dc3gv77gv2IPijQ05WTLi0KR3g7OoMnC/0e5992eK0zBGdtMVTnMJvYJbqU6Tgb02CP1+vttUH4WQxx3EdatRlc1faIWjuNKtxt/Evl0KOuW1kEt24zOqXaxdj/U0A/vOM+918PvdlAjAvhyb7AR8wj7XmBbnprHsAg9mBenW/h5yDSB+D//cZ93XNF8YbPo9R1qIBBTZCzwp3S0Qx8DEN64VP5XTR+XXt2v8KT79JF9xjhv/gJ3LEZjSPvVYtwZ/dqTMsZIUwNc5tnzg7wK33AoDALrHGtJ7ALz/duP884455dmpqjh8IQfC37eoW4FSQ8yEOtgpzNcHgI16S2oLIIZP5GOE/658THgTaPOcbPvIVXK/KVU/K8MOFzR77ocOtBpe2bqW18Jk/zdP/rs3a0Iw9jtfKt2lsRHHlGDPHPJZSwnyifsoBMRTZBQDwMbXtV7gHAskr13UXKx6tStud2cdoSBxT7NxF7xdy1DYnMrHF1nyZI58yBkBUfaXnOrtfQed/TgpdWu66E5SOeF4LgMAi2b3w1huZ7BIAwfV4LHiHfxngg7al/864v+vrcFBggo8WIJlL6Q18eYFvOVADUL2phu99l3MkKKRlriNefWN4A/hWTjv/IChM3+PF91JS/ihRI4DFzYeM+EJBqxlzpIUPlKfrsuuhREquBEzOPay+imub0EeN8F2GvjtXALA98RlbrUB7r0VeceejcIxvX44iFfqSeSS5bzqcej7SpUvVeflfL+4/M3966aGqHLXGCUhp4aTTClZyhk542/G+GW4t/A9mx9N8KrN+RJbfQyR/bp1q/v2kD1JcdKfVI9sPHHmlJ6A/1CaU96KqqpNxlznNVY4iKNBI5NCvjMk/N154uo7T3vrGEnhWArjkdhLOmfTD3O0QWAw2737DmEDk947g30QNeWt9AsL+++cJBB0RbejWQcNDgNsAVBvvxbSKpBnLfURWBtwwocSuE4SqGn6lPn863SkFl3H73ScNVC04QADLWGazkO1UBMVQquo6DVWGPvjdEdQSS8mWM5w4fyDNa5Hj9xd8Qwom+QTuQjTG8wo+N+B9spgLB/+ynlms4HbNfG/m3r0FBMfyuXu8oN+82lve9mbH35Q8gU98XiafNr/O5nA5im3lDIJ9UF6c65Q1LtNK3JGZ6wBPdeT7r+rMP+ulJartxo5IUxxINGuTBuLPMrmrWhe7Sj8aymzqfbGZ0Nn5+F8xTV8qHFG8qKlzX2Xn9c5ZrP5wzBvP8h6xO6jkPMx8XxG44t+R6fcms3vHEYb3eoJ2LV+zUdeWDb2wgKsc+G6Ul5pTQzpAmkMeOxKWJWI6IJL/9U7jt4zJNwTkR6n4+WTrhhd1hbjvlziJC9wPkcHN70RvejLbiU9K4WJVXN3Ufhd3/Hs5Yyat9smRAzytIDH1OHVf7JFmN/Am56ogMq6NL1vQ1DVyqt9Oo7dlcLB9evvFBxA0bMKbKZFgLzEsPLTMEnyhurLu8Df3su4dH9tZfE8RA5/4fEL2ThiC3/1m3+jJswQQoUUGOTF4UghTvty1L4onRPyy14nyui/9WlZwV1eerkA+6UKOXkVoBiSZ/32y+4QAhj/sPPOpojjTSrkL1Ap0bnkmrFcD3mqL7GTw5ovLZDO/Yqk/w2f4jl1wxx7A3XXY1VYGvzAB8L2QTIguGXxS2CY6pgV+VQALrEeqzpyuH7/Vp3/uujw2YIzgjsiKjGoEopRTKFvJREyHVIBw66Caggsjw2bDY/oNk/TV/gPuFy4Yf5LTWPUSgf/G2WaX0bxthIpNozoy/PyJ5kErhGt8edeq1XvZj4/jfUuLfH/dm22Bwj6Ik62x7UAObg+gm6ufl+sY4rAlVIe+e0+PDV1FLfoSeDCGeP2sjiBvJTjMwAjZk9qJvhvXOIUbtIq0lVpXtS9L2HwyZ9t42IuwMYQs4H5DlEPE2U+q5j3KTDD9Jl/4CdKoip96kgDda/BBmiuOfEl561ZfGeJjwkTRIa7JLdFZGdf/6Sz9c2ZNjn5i4tDwXOdNrxdQ1dEE5aNXsnRLBb1HPS+fteSmXdz+lpF/tG0xZY8WxxeqwtL05QcZ9ZKI93nNGqgYK/Fo2faU6iTnhGYuDwa803xSk/+uYiLTZnJd+nYCg+yxT1yW5oVYiS37GdPQ913jVRKexVTHkuNvOeNfJztPRAwneNc1nlHMZ0WrscxXHpJr83Rcu8nrKSa44ihJJ1ux/xmDGrOYqRjALmK0nvQCTLJwb3S6KO3HkKKjsSpVfbiGOH3Uv6jmvUQHs+9bivhJRiO57LpR9uRR4FiMQTvp9w5YsLekV+ai3oK6zMY8uEyP5l/ZY/pezPJNXsuZnqwXvfIoavb7hiSJZcijG7ybAI5pXBOiYgZTN5FUfCLwuauad/x7Xv+64MqIuBR2Lo7uDIIiNRJnfe59ZfAKQPIm2eyF2n7jYEb7su/nB9WQt0w1hJQbTT1ICtltyMW3yDRgv7vq7hWyYikm5qkezHa+NnSMC/DN0RJ8SvSLat49GvheN8OedGlMVp7gw6u1QJHBKe213nMJfOSpS3zXIu3cy2T7rQxfbdDxd+vRP6dqIiYrras9DXd6VloHVxH4K0BNWZHzuva2R5O8DTP8Jj3a7y6Cf69oCD2pmCB8+aulUxubxLYJudI0mNJjZK85wEEyE2DM6sKn+JT9/124B2iBQC5fCa0aXXHLQ26HQkqrdQgJDtKKduOeI5dQpLLr7yQue09d/AXbx48GmlxQ3K3KNAwc+TwuOtVELwE0oW4bmt2x5VXLaJZMi8VkBzT1i2pecO1etACu9wkh93TuUnbgOM3rXXJ2qxJRoN06a7YkG1tNNQ9+TQB00Maw/6C1v/y9kvhO0wChfLLVvrdr4COIqCZ+MQev4na+J8rNvVt8HPseTiCwDTDWum9+rv/TdPrXHjSqCJ5wR/Zk7d7XaXYw7WP4K5ETwjDHbgMQHGWLsxe8zuf/Shr/LASrhAmG0Hu3OJm9OVm0iK+VcL8zx9fNQFgRdun88GcgfsX7rxjMP3dQc7LIParVXuBdAfLG5aA6RydnNI51cTY5sBopBcPmAuTb9Wco7KdPA6O/9/zvk8LafvZ6yBNCx3pqNeAay7YMpWNiZ4vb1srMSBwa7yHHlFbxC2veTh5/37LOT3Kuzgg57XLPNN6LxDadNroXODCxGeG1NJhkiuiq8ywaLxp8yS8I/cepMJzWnmswu4LAReflUsBHAAVQcMccIQnuP1Kxar4RFha+7+Z3v9K76RKo/518fRD9ST3Fudx6lI6Kwjc++XLrECyRSkTIQkeePQlVODwtzSfpP23G9F2J//Pawo2fpHdn33yZAwrLkpHMefL20OySW7DzrQe3X5yInhufDVND+gN/WrX/fQXMhcmxlGy37nrAs/GSZnROjeJJJNrRtGRx9oWmHHUwucjpN+X6z8Od63Rv2VW5RgOMpLtXb4gLd6eclOhkhwrRIHTG1Xe0dHHy+kE1b2lWcIPfX5Q+md4f606Ewps77eJPW06cyyHBA9YjgsNVOz3PHGm+9DzNx8zM9Cnh/fOMtgBywJqT+CZExFe1qLlKZuYINGJX1E5FrzyPyHNdp+2onyooRP33joo/7E4lP2GTZZpzUhvnTJeOkbfKzuzEMzijnVHiyLpV62ZTSKXwq9c4PtOd7F0tvFdwcc6fyPbZXcolTJdzo+7gMchiJOvXqYue8kb9wpFp5qjTshHkkdn4p0vjn+tPu92Fz2dQE574mMV8jLWcfTr2QxEydaFR2NvlzoNt95DfHD+f8D+oEdaggHGfXDcZpxxUmsbpPYCnuulpQadvchqXp9gfABQA9v8KcP7zVhab0K3Dz89wnctlcd7b3ds8lcTX4ReyKEYBxLl9XfhZl+lw6T/Xn2an7WJyt4lMhuZwomJT21hOtu8pTYuGCIMU2izwLzwNAGy/9aeXM8R/X8DwyT4MdyzHYdCUMOdCHjUXQU9FtadutRyvqoyFHXjjckcnnOAsrl9U829NNeGyhWF6xXLnaIBMbqvZCY6TCdOk/D7rExzvSCTxlBGe1GfB+n8oP9WBvfHYhcZmkZNgMl+W7qtTYXLyOg/wPHrfC5uQlkez1vxOav2rQMshPb4TNO3sY106iUcGBNCwuGaLrKoQ8O02X9U7b406u77+N2X0ryqwqfPb/+FZzlFbBKRLFuTg+PbcUD6KylSxwKmekiYHDdNHJug/ZGoK0+l0XaCtT5WhxPbaW1zhfvM05j0d8Qh0jjGMW2MsOI2XX0jz/X7Wref8ZFBLb/uSa992AFDTvkwlL/OlrAcgWDDZ5izNsGu6h1puned4kvKBNG/0hG6x+e9H2fipTrou2nNRDWarASesuTs3HHpe7r05Aq7aSUNtI5RlgF/8Rbv/LEdoxbntdOmppukMHXM/bWvalLDzem0b7VpuSu1HmdKeZjU79t93suIR8GaZZ6et1+V4w4o0uLX6oMZptLV25c7YsXe7rPTypvxy/3/W0b/GRhbPqMx2YeulcCFjs9rv+rqsKX0acWp3xjCCV2b7voX/XtGAj5j1Fu9ETfcnRbLiy2+s9FKsXLnlqwyhHPBqK3CmcHal/vP1OjhwxRjLssMLCOZt3+wc9v3ew2UJOgKjk5rcKfclmLXsY/tFNf+8OiJyyfjW8XGuTclTXWgsWLtzFE/HJg9R7pHPMeGwYiV3ndsnB8XecjD4izDylz3pj+tzdb5idy6p7cgtLaVNn05dEvM2DrJhLWhys3JuRnB+uHwq5OhdqvlGf24c/yBVszEG7C1Uutea+USWa99WAGcHgACjSyyZMM/13k/eOtc2fFYe/2Txvv8ShL4ejZ8JlhHzWLB7E8pYlTxSUxbv+BbrFZcOAmgCWXDdUVfTiUv94MJ/L0BFfW3Ftv1M1nvw4nUIMrVU4zyH6CwOVk+8Vj8Uy0e/awC/Jdd/LUCRFRdUGAPikIJIgKjVQK5tewUrrLiIuVylj5DJmkj1ffO/O1n/uQA1NUfuq5VsuZBwCi8JnzH2qEolA7DfntBGAR8EJlTlyC4fSew/75b/e8PNnY9/EP0BzwIRz1m1tu9RDHaUNt8Xm+E5ijYgkgTBJsItRY4hNn2Y0D8nasR2LAvd3ZU9Bf/LFrPq4HXcj9NvOSfZDjXWaA1B592WLPH8my585Z/oF6DqW0XlwRfEMitn3UmjZetGlFjuGV/arEc4QrhiEgiRBdvPzQHcb7+aRH/pK0lOANz8oY8GNPb1MhecWS10O21KEJA3KYGO7GwGzFT5Uc7GU8/yKFrZe3r1v/bUOJHOOaoZ7GEn7Er8boDq9NiLUoeW1Pmj6Tms+1I3Lo5K8m+e5p/1CMOEF6Izx51pY2fCy74t0u34mJbDY3qM1vjW5CpIM205fy3jP4CaI3JVrKjInDJvZDS+aDLz2gyAELFZOUng55vEeDuxHJesHz3C9xzpvdCWcvpE3Vbmjr0b00a8n47FTSlYG08tZvBGUlSVCG7xQPugwPJwPI5Pw9q7efcPJt/gfp9Iihe5oXiQusjNIWrPaaErOytiV7frkYgok5b7RjFravPgU+yvrNM/Sy1xTQVKfB4r25RuW0fNgmNvtevjTHLbZ7nvaGqzQUBejq181Ob/eYhxX2I6ekud7ExDRLbM6Qz3mQ5vC7wh3Siq5STN0WWSt5TLL6J5p6zZ31e59Qm701rmbGzdGYMwGOS53gqm5zkL76/YBqFLOsE9XP3Qig838O/+l38WnJ2YySjtu1lCZJouB5lWtwC0LcmHvls82xSWwdLh2sVJBnz/33OgkUYTslNsu3aUhVt9Jy7Py4Qvw/bBEA6aamYAHES5XUH6356ad78akKC/5M8TFH/1oaSM/szabxGsv80SnYJcdrez5dctqdIakjwWwN7ztrFPN+h/qD7xbKZ1UzmuPcw0RrzKfXDT7QZ/c6IuGdNN9KlhfCta8P/tjfjnWbWLFWNDqP4C/nuahErvwdO9RQ6X1g25GSV9yAfRoyOxlfl3mPZdcL1FTb44f7J6Axez6E3jrHoktZdDb3NNPvPE94nkMQe/TcFkICdnwA31/js4zV9eg2IErvfvkzoya+eoYuomSaaIVLRubaFHmk/bu9suYfNSJh77gv1CgbHk3zn3NygEewcPj560GFT6GqC6Dq6W3XsZtD6iWNa+2HDSKXOFvRUym5VvWxwZ208D9L/LivOlxrr6kzWxp2S0LJXWBjhUC+Vb4C7CTRiKdrgPGwBHPH1GNP78mOHXa5v4I13MDq7PlIl26xxHm7xaVovbYpmY1tguSwByu88DebPxgYMj/xnFKx7Pa6SZIWd4bkW6ujHZOLnkcgJmb+4kuR5AwdpCzqno9NnKxt8s+YtjYJX0ic3PZC6NIuF5IvDHr7OfR59CE/cggZOqcYxXSxJmG2WrbnP81SX4ZymO1Y2r7YTeK+uELu5eau+OCxDabuCZYiNsQ6FcQasJHmdW8jts9c8yLTWtSYrCKrsVlVbNUgU3IvCwjqVZSC8wv7dTS32G3biq4voLof618o/csMo0GdcU4eDdZcayx2uCj0n0bIOIl1q2uFQeM5l2669fobt/7NPA6VjQfl1kXDnSDYLUhQleLtJdrmxoIa4UF14iTZqcLl6fJemY3uNW31+Y3JOF5AGA2nJIfRDCJ3iPFFZZpY+HCqIBJZmrxEuxO0A57Fc7ReYBIP821bznab6B3xH6BADkDbC6cGFOR6jMph6R1ATgTVmmzFCybqto8RPrlBwZBRnSL6z51wl8z7jUstuA7XxkapaS5RoJsK3KUOtgODrvVKWL6PXeeljGf59/Wua0T+sxL3yuWPV5tIULu7qqY93ianUfHs9XoI1eOAB9SB8j/Pf5J3X2DfiVHXxcOBMMD9xxXkW6IGYNdZhLXkPmVRKzRLcRbT59yf/epjFK3qq0rqOKRjsAJvbSosW9qQigSQIi3CCAlnYBIT+SweFXlfCf55/iqI2vechzvw7smlyUaFOGS2AAM1XgEctJAMkz1TLvZa+figaA0HcOCsAhOMMn10v7dFgATZ3FTpYU4A7sacwANJJoVycxtGVZRtLSItZiW+Jvs/C/zj/ZU9Nw2RVdo1TMjHfz4SwgCrTzOOODX7Oc13MO07avjtm1fPIM+N0DfTdc8S/+pE1jZsQPy6Y09wOD5e9ojEuQLd9+cJ3BZ1TTvYvRHgi+JQ5n/y1AvXwhu593C3M9YCiOnZiia0kA1/fpBZMUGCG9pSdOE0hVuoyFls2eXWWffv0u+35lQu/aOPiNJ63d/HRbGcC5tDuru1qZypbFash8kjHpBrwcXZr1XSrlpZHsF9a81x3f46ecfT+ZmuwWPM90SJ1lueTE1mzFhM7DIeR4D+ncd7ngwkpb2WFEjJ/E9V8I+a/F5X/v6ae/T1rxIQRv6wRUUYzruqYCtrdEQ7gNR1OZA1+p6HDwN2EnqZhK0698z3tI4wvI5Dd5BA29rEYD8aHeewuICaOlDuDeKJy7ACKewV11ahVgxmD9yXf+gWv/ZwHq//Ko/08FfP4C6X/J8bz+8f+dgM/7d79+60fG5/8OAR/0U8JCt9o13NEHN2bIaUc4mQDIOJxcS6QXv2R0tH5awOWaK55JV61tmpV07PjdHIa//rwcN5DFb0Bij/bHLdPpRt562k/tVIDPuABjHGoweyIL/g8BhdyXncTunJg+Svxf705jsGV8Q+ZHO0mmdV+brC7xWQDdmCDq6nU1iG5y9/eo0+XKaS/sQkjDrP4nGt1w8k6/fBG4l0+c27E70xNWLQBWncjQhoWVuRL3RTkGkS66tF7w81e6Golm/5Hh5+9cGXDSm2w/EdQBtwkkdFzzuVciF+Aoeh39SOiYyMYL4Q01slest8X5Ttfrs0/jru7QO/nC2Dd+1AqRKHAK1EmSvccjgd8uByAtmkmdK82RrWH4q1zASTYIvUsI8ccobvGqW67i1pH9fpIRSdJxZc4FFSzAn9aZuF07iqfoj7oJTmxKuK6C5YRzu6apv7Pr6C99g3KOwNDBRh6AciEmOtOtr3Y5SygGPOhygQO/CD0IpxFgkjPekHVnbmNVV/Gxildp/Zb7vyuAT85q5pvuEOHK4H4QIO0cRZn7KrdMt6T5Jik5F75aKzamC9I/5Qn8/R5ZRegvoo9o6C4TfK3V5wIsYtrBbRhP3T2luneC/ERWPyPRSCdCW5EmH9409C+A/5vKYzg0+IZPOpoSeHtwFtprflWepiXEi+Rxdh+Tl+PS6mw0XxmfayxWUC5+EsOAXe8whBAH/EWezLgvS1fEdORTcbhs58a9VMA7KrCMXMwmOw0ZHgachzEclGw/EY+/+/fx37s2wZ7ImOTt0seh0RLXacG953stiZo0NSKtZ6DYFUDOifFo2V4vkevPo+4teF/v/lj0ROtfeXDece59W8DNsvWaXUOxxus43L4Z7BPBSdRL94OG6u6k1uekXjky9HX3T/19pFZ7/1n14GaW6RweMUk9FckTMG5wt82jE+3K0FGBgB6c6s/Gjq/3tUKE8r+AF54s6l6tGsU6dHGKlGSH0tsAAsjmKObFsdkkmr1DlQCdvRSjxztdgO41Gn/vbZa3JT45qI0zoJedX2soR+IqWiC7ZQaDYEpfsSlncOyjZi2pomXYH3UgCIqvuRiM3pugHlh6W/BEhyjLpgQ4dQAo2d2T5c6CcyhMmqjprnVW0oaalqY++4Q4f4mR8+8bDP15AlnzENJlE4M8fbNcYWmyRN2fMdKwJJ7pspXLydt1WdaW/Fkyyf686fsXYLJ7Mc6DSzUVDL6u7QzDG23mRIh2vOG9z8CVvN5bj8P1MhdjtqVOn+oigOPXSlDC7h4c9qQhkXh92ONIuyq7b+xER9n2fWTAAPtl5DUPF/dSW/Cbz1qHNZifs7rTLTeVAWj3xegjHe3d3otagYJpeWRGss7b0Awcn8r3TmuDUk5D1+vguEBg+5H5wPz7lfMj9/f7ehKrCkMXgXea8YRsPMsW9sC2Flnux9ZWsk2b0eMQG7Z62eqcpPkgmHeWm2BEHnlaZxPfPEIKkRWI3hbP3D3YHouUFLKAQyyNHBhpt+FRpwAv/AtgbqcO5k7p3WP0AO+3Le3rBoH1/miWqAEugpulywkw0oaqwATxQgfvU74HtZefaX12y0TdiRYKQfHvk54YYNB3mG3AY/Ngm+b6nKd+WH0KA65xWaPasUoIkNu0yN2sH7BEwL++Borvkv0NPJ+0L4fWIQbOvgFnuqZ1yCBcEAuryRyScQpEXgYgMxofvRAwmx+r+HqxToRuc2dPChJ5kUKHCm41Yk+ZBid46XPs247SgXS/G43ZTlfEcYcgs5kj/UCYr1esguD42uH24K3udr0d0O12ixaf0l9dlJxcuuqaOydnpvPlVAJXWcANdhTcL7B97aNH9OvmTk94IPeqi069DKZaswZCKe5eYb07uGD3IiuyhJOwaVb51lv0c/xAmHcnwt0rBb7iyWoaTE/wcZfNC0/nVADGAGimRllCZumP4k6jdfUbWKYFuK1U+HEW7AXXEbpzLfxJzb7t5Vz1HXrPXbPL7g6Oi95ajWWOaEx9V8geFOBUbBdVEhjv5wqzny7Em8A/WRTH67EIOhtT8QR2eA2F7hWIamRBdGoF6CO97pWq1V9Xn+fOfuAmvNOdOgIE+Id8Pyph8kVNoULYOPM1lobqdTFkr8nRfdTQDpQG2MSJiQa0Ldu8fxSSyd/3jA/QRvqF8BPOPiDIUlZNN3TSDJlDyADWd//tHNJxltPlRcSUriJ3lsLB5M9hfb8aEe5sOvlLntxhujfOjsRQ4tK5kS4v+tIq2yQE+NKWy7Aa1p0LXQC1FYDyP8m3r/dCiy8gqeB4n2RYgOGWEGaI6K4dqgG49ILsVg5afFrmQo6dzTLPkx3AvtDNHN53GP996W2BowC4/uSszDg4kTtuAYC5OMS1bMtyHJR1bGnLeB081UEBO+UxjXsZ6BtE3/15rz1qGKyPPem6OaqaFwB6d1MRJcB34tj1chgKnDdcNl6D7MG2Toq8NF7Rdvzk0Dn8+NvOb7pD+ZPZnvPEE0fnfgbgbmMFWMunlS7LKB5L7trJjR0Ltlw4O6/nupy/IAa95fb/fMGt4k86A+gyPLyF1deKU3fmQO2yjE3hVt2oMrmjDSMrRYK2rlCafjQV7sm5+6j4bRbo0SQ2Tiw7RYLBBzOHWzcc2mpJ0HoiFGLVotYm5CJakdPs41nrxzG9pyruUjPnj9ZKLn6Hz0T7uTd9t4tO83GqyRp2tLJNDBgdz6Usk1AcXyyeSq8/8epVW4Gw/25rfxCuWBwLEGkZxrouMvFrPi/jOEAyXlXvZSwq7Kc6OjBgICbz1j8s7lW2hAd+UQgkjxbtmHT6RQnngCUgYFLHwHjge4m1M/leOLrfm5EBDk7eI0Ah+BOuyAvcEmDB4A0fHFVcTIvTSZZG5AG25vTafBsdUBgnfpK7nle1nly5qZl7NRffPomYe6vEDXA5xV9P2jfXVZchzjOo7RhD7sNCoEIoClmPYzBi53k64PNpI4q+3+8cHxjzboMh9/cj6MFZUauuSnTB/BY2TuU0Fyv7PcQ7LbHBS6WW+hFMP5IURzy5Lj9WwQDR3mtNKeb4iVtqA7VpA4JjAS1fo3oVU782brXn8bj7fKbdbaxP9dTbsSg+HZ88zLtyjuATYPxolhL+yD2ZVBU5peGSwjWqqTPm5fBwAzoRxYsxsyIVgN487/PHKl7FbAj68CjyxFe4gLO149o0wVstlhxZHZsqfnEWH2geR1IXPoTy97Vz/lLnB8S8skt3df7urHzgbfUGeJk7odWIJFEreyplAMMi5DTek0ttpG0n8CIzZh22YOOPr8AvbIEAogGIeTR+rSOTi3eZ1jYJDwYHbOGqdsIIor0FS1jma1v2g500FMeF/IRFfq+H4X8Z8B36RGHDbaMuoiualxnc3eTHlFfXFNqPhlYLcGJWG0DCyK9stM2Abj4Y5uuVCMQYuPcjVcOIUsBmBka6Snw0W/hoa2PIZyoXhkjNqqWDjNgGN+DEcPjcqp9ENEJflP950lcOLK7b6fRh0WtHo6KSFk0AEY6dmnvFShx+8nImy9F6p32h6IM3f4qwHAOVeyKuhcJ0isTTsCs+gWj2w9RScQdeMJsx3FHstitA6hIsMXSSwocyvqP93UR0y3g/McALwHEENxdWPSC+d4/R4d2eKIRl4CR6DueVU5vtfrbDIG+un0QMfeFNArYOePMJsvCO5shTnPuWEpJiAsa4I3KXi/h1zXY5KHAr22a/pulKGyD3TybmnfX+/qL36qUHxh6PYwYvWMUsA7BhIk3jOdRENpQAz25UbOd8EeHWcElSqV0+Cfa3TPOdBaT4Ud+rJ5oyO8qWGgGoPh+KQhypO7X7VBwQ1rF1QM7nyjOg0InNl/+AGPYeHHrVl5/4JWROhR2nNQe8X9vsZ5vq4RajSB963vdObLYbtQBCqY2HPONvJua+V4Bp8Z1MfdIPPYflCCxltOxp1LyiJZbDYSX6VfspJ+XUAGTGgGfNAlxK+kCY17pqjuDucf5kNKS5occRRCor8sCx7m6aMwHn3vXw6Qr9UJNE3q/Gj36JufzUyiFYvSLIN74nh/8+mUFdr3gB67xy4SvnZrF1EqaLbSB2zgP8+4WxudfT1nPpBTlJpg+Ne++dAF769Wh+whhzUQ2W5U+V+1FKt61FmWZcCbnIGlWAED0BDeJZTkcHNvRJj7wqlPdCrr/fj7R4BGMlkYbx6eXVD55ymqpm0kh9XNHOR51351xpCcgXsCJW1w+EeeURbkwBUfGJCkq/uL9r4ZZWr1WVMqIFkC1WLmdS5kGbHjyCaTh89wqoZfsQRvzmizcHvuPwA24KQXFIc3h6LOt+7licfdqB1ikMJpfbCshGl5zUEsq28b0s9scqwL7BAMkf+uf7UVOjOKOq13IngF1mZNiEHIZ32yBe7GGTwONo7IgNfoFfgmgl1x8I804j3LX/e9vSExWZZZ23oQAI5jnLrbPakD1XXJNwOIs2kS3hdszejeD3Yvdw/Vdg6y6xAnjZUVBLqrTt++XVEZlbFFbXDqD1okSee6G82pK2LfyWkl7Dp3BUlHIg+g98hV7IxE8012buaB+Mm0PfxKau6d5wP/lFFniUOwUf8H5Z/8ZFdk9p/gWuAz7jUdd6kWvnywaIiOJxLRaDR8xH6fS8FHV3UyPz4sSGceOyGMf4vcDvbZ/oXp36aHAyTKJP4lbbT6L67bQkzVLPVk1Cp7Ufm1QRAxisakcz/Bu2508p6b29nLO/QHkeAQvk4SvNLlnONRtTw5TSGIrOflImmLo40ZZxZlGqTotbPg1y5N0S8vXN7tarJ9G+1QtPNVIy14IA/a3HvibOfdfIZmylVa3seT1SnTrVbM7Z/ZwVf8FNfKv+3BukHrwVRetp+8bo5QhESSUF3KPk2orA31fmeZDMuWMC/IyDzcC8PngTvzLE6J5CecIM5i6aVeCJ2CQ1BfooAbhvd8RwSRzGbd4217ybUx/ryLJy/QNh+KuWCQjm6573f7JqAh3TiqUXlDVgOovB++JTR1PacGmez3jEOtPVUsIDFVf+kcO/X+bORX8B/AP7eJIfDhfmly4TUb1cmpwHkBvCjnPkCaCgZhMcHDhaQF7mnOOI4agfCMNfuSV8pzj/PNnz1Y3tZ5s4oKJeibnFLY4e/YVmLFvyi8YLqTNXk17svLngzl8IQ1+bI/Hf71us+0nO58jDjUSsGH5dzXSg0zBJzhyiRvfAUJCDOC5zxAkI0OJDXj4Y5s9dTWJ36eAbPaHBopXRwnSZlEYWF813Ag0lem2pE9nmc40TZVgUUu1RdbvGp/L3B9+zO/dCIQghT3LRSRY9zk3ZLW0junXxbKbIrpOqZUSzpHbvnNvijJArtpV8XR8Qc9sFsJ2XaueTEcaykxxcNIDwAGyieLICtBYeYEibK/XTls9cczPajbuP8TPh8kVeswU3rP3iT5pO3eEKeId4nlGzStZlb2WuZquHvsers985VsjGRo7BnLh6V59o9f02QHLfryclbuYaX0ebcJpN5+k8T70kTdZj5hRJObjeLbsqHvYSTZvZhA+Eebc9v/Lej4pJzRzc5G0yVhpRnXZT4P5uTrvcNFu91T4XTFCp9nRsv1detf9cTLKnx55uJTM3XJ2zu2hdJuaN0v6y63ykcwKy0LcjH+xAG3zuT3Lu5QEJvo39gU2czYZrJXVfz5BOYYOElwH2WzJwHpblXraOz91LiP2LBTyN8A+EIS+ZbsAUX4AAnzjAkyWxrVkAk5fHNYXZ0IHALqIMZhZAJVM5rgsfZZkPzu1EyQfY8lduBIDgXVV/sn04ix6KOorod2/rEDsDoiu6bpjv5zUGA5qqFzrhRQRg1iv7TPjf22FeYAni/ZNzikCBrcKHmrE6c1m7aazG4g049m4EbmAVQFrlkpPUBuHQzh8/Qd6NwXenOvt6UnU+kSom6zY5LQANChXNSdq5XntgfVoWX12B11ucPTiba1QfzeevVw/CnVm6vdKTWrpDl7eI+8kfIaAZAZUT+eLqOI82LKc9Kn+PUUI08ytdLCCpTxLmrdFF/t4r1Z5cqmgSIC22KnEsOriSw2Yd1QBiLjP3xSl7ZpkKxMPSlnT2bfnthXl5CnizLziqRz0qsbZ0T1BVlAZKhy/NuAk1Fmwys/RDzuvmr53mU/hcx6X3T3IdvypJGMziLtQ+ub+0NggMd1fKzpu/rrQdltJ9mFYsq1XLvMUT3EhwzVw8GH5+sjDv1Vz3LuX7cj3w6odycipoJS4w4CGRTmJGKqTjntLc9jErH80oYC7FVRYk6T8Q5i2bxfgXRvc8xoNQ1cNy8WgjAuY2O7uFsQdpS+7GM6WUX9jGNptHy3RYlwHOfyDgu3cOwDoBb/vA2iu3V5oZ90sgY9+bmOy2jJXGrV23wu5eSHC+kcleeQaMHTH5lJLeaOnW54L3e1JzwXnrIk34SoSCl6+bmAem9ejE3xITcg55W5cp74ig67iarR8I8/0GZpzcg35PJoICmc0ZegrYXmY0eJF5DucMzpXrBbx9YNvAB7dzFReeSz/pB8G8dw6Tt799MoxZr0zbaYeTDQD5QVueZfAqGHktR4CHHJvu4ONF2IkUkugPgvnp4AYuB///hNvnfC+0wfCnvkhfr3J0caizn4PEEHDysWe/skaigAiiaSnnJw1ziyHfhRB2Tx89cewTu8C3LWUjkymXxa6NS7iJJ4bkhccAKLp1QOuIXoXM8Vjzf+0HdIEntW0Xb+CFcJo2xgc9yqqPVFp0tXJpDjRTrI3zHecmP10q4M1fZWeC77D/4FFed1Qxbhr7mMvhZV0BAM5yOcVWzHTrGPRjJQtak5/T1Lozn4zP93uzMVBTSp6IWHmISQIDvbXmWiGqH3JdKltnht16oMVv+x5Lb6muW9Op5fzZUv7vlSR9unqLifirA+JMNjPpymZWfPk6xBTzhUnRgs3buaxTILv9QBj06nJ86RU8agj0yWfLp8io5we9PU8KFAHZcVjP0XivV5tUmEMF8DaMkk18KkmvKPyXw+s9Sc15EyIrfSI7hEh/2N79xFDMU9S7LkuIgKFETmrahZvVkuefToS7n/frxQowvze8P1kW2AXZNeG74qbaFn12yO2THi6vez0xeCEbfcERM4DZWWbvPxCGvbv0/nBEH9WR0nqpDgBd2fUuXZOqLACjzqdtUIsrDz5N835ida2LWmO9qPpgmHcW8B7r5xCCH9ScpbI7OggHSrhvfdpboNHMu7SV46OqRU6cOQZBWCZK3TJ9ZOi+IPS+TB3dAmqP9kj57k5jruqJG+umtGpWJHUYL9dLzzj0FadmGkHKLnB+5vwtJL3aidgXQ+CZHs02AcLb80S1Uy0fcWGLvw6rr+3qKCEtR0rXeW48geNVp2vr/tsM867a3zskgfU/cLWo00H0IkVB7lqZQTkOKWOXADa4F+qSFCz+Ip6TYBc0E4s/Hb1/b14KBJ+TJ0nAOtc1hmmafTEKPPwWOfV+jmpkYynCfj7cUtwJkWpAGKH+2j4A5tW2BOdECPt+MtEgcwpDEnfIbrK5JohZGJ6+47XXU0C08u1EvmSykrxOaZdn/vTzvvfOfIP7w08cxSyKXKb9TPIIJyCIcQCaqF4U24u3yzXTcE6dAfS1oxLNVzx98Au6L9UXuRPf+EkdE5/E8NwZRN1jyudU5RnQVVdNnJqlZUxvmK/74ZoK9Ribz+2DX14aPgyA9NezcTdvbu01a0k/ZW9yhx9beZRan2heIFzimbWNzWFd+1J4AI76adEDA3zNniBG7831D0yd1nAz7hLFJr1mA4h92FgOcDJmr2SevZhqLiYBXN8ZHNW6/wKYr1ebMtj830e+wqB6qGtaZojzwo29xeicAr+o94ob2OSR+eKunhbDt6OtfaafFAy5v+DXnX5BBD8p+VEsdcmYtvVVvBbrtNtBxzUlAVdOVDYB1dqGPelYi0byB61j/ur6+r7nOyHYsyc7nTJdT3BJqZrINQCnLVJghnM1x6QGoHSI9PUg63Khmc0sEHV80tCvdBnHgNfp15OpVTR0KQDIEI9XkQBkRZiuzLElZTuuUnyFyEy21CJV7uDnVT+w4l+TMPsVyzFk1OlKVTi+MHLCP1BxiLRpa4IRUjG4t8GE5BZbhf+vM0lcIVHoUk8LXrCCVc9VH53dUvDILVq4DozxGkrWprnoYDm/AOalPvOXA4Jhj+YS15NfDKD/dZYtlzyLeyelpB3BXUuWOkJ2JsagqRwL3gwBH/WZSXpr3H3zr7/gc59UdzSLy4l9uZa1tn3Ox7Qy5qeSjuO6AFueJzvcxU6g3RFueLboxwW+0iJ/7u1A4OGf9KdQXro3Q5aV1BX5E67tei5VUSUvSdpdbAFjjHHVk1h4vgT6r83X9xp51YSdeUa7i2UgCLMHBGVvC+V7XBs282rllVmc0JzLkj8Q5jVd/PWN0avP5wEvOJsGJ87kOsk+SXrWRr29PApcn4Efnq6HUelgK3UuOCLWT3vA95/3YsW7+fXvkwisthQHNVsvnQIe8/OEZ0QhVM4RkB/XK0GzwEfUQ/qUgJTP9nOB3/0VX4DKgJk+MMDlOIKjAGDAt50YSNsCDPgIx1L3/SwzhTsdcGl0w1XSlOa9LL91pFfVFODfF3lkFnArNTuYuACxAzqTSve7DRa8X75KXWcg3npFpthqsDNT053+t5Gk5YCbQq9MCsObp4q7JsyF0z4Q1oosXlF07onXUakMZ5Nx+zSjvrASv5XZ/tInXv1qF5gyeO4RnJen39YAjG7GZ6qYNEDNbWbgzE+gvyNNwJO3X7L4I2EC9AB/Pyk5L6cVFK8By1mbpVQxLyGotlHwRwD92rJtuJNjSaSMM1Jvdv/TzIte2QogVGDtjyQq5dY2IOtUJtu3ebqXJ6E8cGCmySoQxpcWd32xzWWewEjd8enmvfsqbrT+zf88yqJ6VcW2dLmxIjJQ7K7jEjwwD1NXM3N2dDf0FtEAgsyPGFaaPlWkd98wJYDKHu3Oo16FlrSOzMFVonvVQLQ3u6UwMX71bPEZGKoKmMJleGBb7x8I8z6qvwBqwcE/YDtjTagItiWNE/DEfcqtXZ6hNtTgRnuHpzYrIYTJJzgwxuXP9CKQxO8XWrrljvmT5DDSadrXfYvtlliQeFVTUWBvopDVl7Un5jLJzs+S76uIZXEfr3Qr29xeidxKDoT+X570/+Gs+f8xNv7/ctL8dzj96/UXeO//u2bN/37R77cy862Ji590PZ12s3s7Sx0Q9sKJMB33QNp+6m0WEPmMBNzdsgaD4s1jAhDixwV8vbrEgeHewPhJzbUByPJ61XlZZBTYp+G8WqIxG+UsbcCyi25pynIS9Oxzd5/VYPQjUv+a+UVPbqYGcqnYvkaRwzBdDrMDLNR2CL8dgwEkX8a1RllQ6LjnY8mfYS300o+5VSApvZvwHtSS82SHvWLtC9BxHETouvbjNMFyuh1MMzpdhJl0Dr6TcDTy4wUYee1yu5Ngdxfjg/tSw6IPqRZto6KAhxzWFeIaUoxSu7mm22CW23sEV0tgLOKzyoXd44gvTbe7RvTnSffx0ZDnmzLzMLhim0LLkkW7+n26FzVfo9zZvlJryFV6u5twfo7r5UbhJkBI+suetFlhgk+7E7fEeM2TWY+zeQlgaGJj3qeC/FUTkDJZLdLubKQcn8GmH+2Te14ViMyTIpED6gwUw3M97tQAWOQ62il60iVw3xm1Orl7s2XbXMF1az8dXeglg/+CDOwP409m9qOKBGg7sLJB4olYWsNIbLosAorJUgbXKpQ5shNrkRpu0mfLzy0o+Fob8/X3+y/g1ycWzye6Lwy3LV2OnbcgX973Nq+5zvcmV0cHlWcMYCH34gkl22fzzr+rM0Xuw+FUR3U6Ut5obecpeJhPZ0zyLbPeYjG4kKMc177II/0qQb0Fce9IQR8Nh4WEzblP93SRv+K6zYgXM+ZgZzS4ZY61tATaJS6bSLiFTj+v9VMmQrfqxqMqh8FwY8UZrhXvx3neq+MMEsb0g106jYZaWM9qPdj6DrT0wP2z5Odnr/qfuyPppgEPCgJz2QJQvzbGDAikLhM29kr7OlvSwSaxQYt2wliNV95iz+dnpQCnLzmR2xHeVakHzzo5b/UQVuCFDCLmDogBosuChrl2a2JPGYcCTvDwnfgIb/0RjyPvnbHwVsAHv5/kj4jc+9ThQ7IwX9HdSh/1DDPAIgiXrO50qh2vAM8OulO1wI3/wf6YvDoA7skw9veR5NS2LvmKvE5+5ukCT3VuLWh8AkCh0tau94tOsS7jsL26jpL57En6emN/Ru/GmkebLZRbyb5cEJFTFhCt5NHJWkNoc7j1unUwZJ6ujHAT9cAz2M/vWqt3WeruBGCP2g2Sx+ssDq1Gz+6E6AWgOWNxHrcrIgGJVKcRSi1n5zU6ZeLntPBbfo9/g89Ff5+kMIMZyJwB82M6iOBx8mxfmggyHdGGKZxuGrtalnQt5eL7xYP/r6dlwWVfh+sZD1dkD2wc8JbyhI8prho7xBEwm8H0CS54W/UiPsqM+K29f+8V+vv9ZKTeDYUs17HpacZJXNb1GhB4vbMASGc3DDAjkohEXPzG2qZ/vNMXfy35QfRW7KRPithkWTUJOJItysYD2hdrACHFSoHXU6kxD4JsQi3pWC/htLXrL6R5BZO7lfv2UA/KHW46yxbtgrjVXEmyTOfOj7WluUl8x0x/2Xwpv7kU975W9JnQ+fvKK34Bo/76AhrwRB5sz/gUaCBiyWFWsfPpOKvhcu6bdmVWd9M1oS4QFaf1wlH9HBZApz/vegfQGvqE7Q7fjui246iKrlUs7qLdqE2rEw3apvNQiqgN+NPCl2Aor4r9Z0SDKjG130vcaE0Hviht+1JJcgQC8TS5lLgcYOXzJHYbjmVbfwyDvmVPv27JMyCiTxqffd2us65+JLGixc9qnZ04pm3uR2tkZRDVnJvDvCHid946XT5bwdB7mSAc1Te6P+eDjB8606SvzPjCsbiyLUXmBU867FR6UyGkePhXnvfLYsWngX/VQV+Dsrfgx739+YkGjBPwA2SQFqMrXDJAFAmaGGZFP3u5F9eUezmyyMdmy+izJL8Zq9foBwMbxAw9KmVzLvUu98WLmjGKMpJp8lyFcp7T2gPSTelyLMBHDV08YftnRTL+egn9AtW/haCfOHjmlByrVOBcZ20R2TQXIY1K3FQuwUU/cuWqri1btkMEncvnE6Kvdy8AeX3CJ+JAioDLk7M8WaqurpQM5PJUlyARm9nEyjkFhzmJE5gQcYDVPojmfVg3WwBs8+BRY9iCLoTTXPlylL711FVBZZP46udOkZud9L7P1gRgMWZQ8UE0b3EMIEDsFj5/sup8t2MHFgTfENAGYHkEYWUFyNF6uTIt8SwnOSdW61BFibHjDybkrwm4b4gjDG7yE8u4UI+TRNhzQarwHiCAD3coU4yL6WAbSrObD215V/vGNrd/5At/mrr/3OMt6EmVmZMtbHcfGSPuFEB7rpWdB2ClDQwE2HE9p0xswHNegaecqtZPqz/5vvHnPVhPv+C/n3DxOCliGskJMQMIem/r6eueFg73Sc1ynBzAYthyvneHKcPEjxH+faeTgDTcO+O+n3zCFCZwdid8o4Wd1gZlKUT9IqaF3aCaLVEP7GNjKq9nXHczl/+KaHLyIkQ71mIa49YTBEDtcEsrRVln24zycpnW/AJYQ/kQPmom4HRfwtZfmLFb0+4JMymJRNM2LLeE5qvPQpCgzC6BLBwenL/fdirkKbsYjB81h59w8u/LGNd8HQctpkDIH0Opi+ZyLUMQjcERn77RWhqaGZ3PPTik66eD926xeQ08MQSwGmDok7ayAfZVy9hkEzNqOjI9lbJjgKAh30vA1nvOi09zpXQHF/KhJl8/xWZ+9xv+fdLVs2rt4gVhrsc0VbWZqY3IZ8CBKa9V6cRXv5SUyhVzi+o0n8X09GcQCf+5ieST7LNYhKxtlWMzNW7YH3qBKOkOXagcEGmIDm6Uo6Ftzfqy9VcREL30iG5YQ8m94e9J7mlLQ600G4tjvFdJ2mXklO3M9rIa0RX4J4nK2Qa9RkxZfYo6mL0lfm/5sicvFZXWu9vNhsXE7q3fHE+VkG0dh7kOO4I48QnWGY4ZuPF5fgR+4S7dmQzwgX8RetTWWP0+2upwtRr8UKqqAqBtwSSxwcXemkizHRFN0m9D7eKYSfyv4LNzWbaZq/UIJCq06hUgxU742vy5VGAGau14d8vsAQBfU3Kj/2c0Y8/Vq8OkaxJpR4IeU9sCKyLqKvNIu57AtR9jXgz8kRhadvPfEzSL2UzMjMH1kYwgvi9jQMwwHdBEDvAylA0IaJ7izNZ+YLvz3zbofxTUGefAm+i6zFNaz3XiB183txWK+7rf8m/HZeSc5rPE4eVkW68fL/jeFkPRvbLwkYQ7eKELbXpR8z6LCZx3SBTvJlJwSW6ByB/p5bJq12S0JhrgVP8lW6/VfvQbfRP+54n2TPF7RmEQp4DoRDPd8yAXknQ6vMdgmR0xd4LrmNd2rfIk8fjsEfrnBE2q5DqXbC40dHP+nFq4M69mJz4xu+psA4XIVS+M2bpXMtkPIPxGLzd4S2FC3HoC0qJLZEJ+Pq+tDbuoKyXqBVl3GVeWdmvlkhJDtQbJfCe9zb+Q+jXJAC8Ezv3vE2G7SuKW8UzAFVSW4I8+Ni3pwfW+XJudypjtKiHeX5aVNe0duPgvmnl5XCDjr4mGJ5YRBsBpc5UcpquYQ+tzF6TN05V86i4NodrKjHRa9sqN/dUp+Glb//v3Ft78++Qe74oZHwA7Z4kbRHXwibM05QAWVtFqTgMMgmMMDj+cG+tEbJ8t8e+ldLc0PbrXTD0IWnAtFDB9cBa6ECLLqY6lzHMQizJVWQVEtsDLmPNWqWCrl8cnu/D3vb0NmP+9O+PJmKS9m/4jRms8fChJjcAtGXNgYhWLFQRFKo+tVoKj9LVuCNn/fLlwaLYCA3YR7XIT+y3pHpeOgzqvvSagzPoI1GOPXMJrhOMSv+jzPjCAnvfe9ifjs9RLm8EaNmo8Wbi74jgo267YAW0sjc9aeaUYludMWTZK6A9Ku1eNv7Ywv9JpTzI0cz6SPQ/TaBZX3HZfOmBepWaedWYn961KdOB766pZy9bUpj8ZmpcvxBTAO+CNJ13y1tckIyAJcImj38u/5CXObdCNH0Guvud72ZTlo2tx1r0i9AmS/OXi/9waSI+W+5yt5q0BIBEusQuoOFC8Ewm4uvoU6F61Z/FK2+WOBWyHHvvkPnjmtVAViCr/Yre2yYPijAykenTOOyPrIhvbwOnudJLJbjXw1vjFbo+/91D388p46A+e+bqfhe7s59ejdg6dzETOuc4JnOoZr7sR32xTORGeJmtn74U7R7SocZzJBDS8/ZbS3mQLfwGofuKd2oFmuxu1LK6X05iBqjt1b0eTNl7r2hEaQm6q4w3NcdOl2E+C5p0k/L5VMdkTmCvMgrUKh20WvhJ4XPjZ51o9mce2EbOtL2s/6bUuLkQ/RZY+FSf67pK6CSSlT6Yy14qYjvOewXmj0sXhdJhPLnyvTWyn1lc+imbY+pWtk96V+F2M+M/bW6YEBzTJvBIimh5ILSeCY8Pt3Jdp7xXI1ZA9cVpnUeK8iU9XJX6J34PT5eQb30PPD7hxJTyr1aY9AXQWrekmz/XWaSlYwv1S5K7n70dhEL10M3V8Qj9+d2DfxWMwkSd5QpKnIlxh2mcih84Q5xvc13VVXVq6YikXZFbZT4gnvCqvF/YLn14lcSBd3+SbPxnuQut9u+S0TdeVBbInyi0BUtLZy2Gn4yYNQFr3FaKbM/t0uN9owt69Fl/km7E/TwQ6TjVNuF+c2YmjynV2/w/23mtZjuNqF9T1PIVCN/9/bojutN0TMxMB7w0BEG5iQpG2Mqsqy2X5ifPus7INROkIUgEEQGrIImF6o/euzspca33fskvfBaEsQtbFxcV1mp3ztB38WMko2msvC3S8tD9MrbY3df4ysWUDtmmCSh/nOs88hX8rnCoywAKhWaYy5Zfwco5y8tgM5voI+dmfdoBjsQdR3vAIh5CCZEXZqs577TTtckD0wvVj6v2Zu3xYgbus0huvstDGubviJ3LuBsIQBc6/RRWCbi1Na1hph6oFlVerZUJ5vsimiKv29UJbrxFqZzxrsNwLt/FqI9l5RAfIGCZbRj4FYfAABqpG9RyImYO2YCLl4PKsKA0RnoxAUcjE8OwmrjyLHyHNub6VpmGq+y2NlVERcZat2NcBKZCglVXwFNkkaDuB7soq0xWkIKYdVyRywso1/4ho+HkGM0PH3ZbUymHtK7aO07o0ineksak9iFahrkqTFU0cFlXVy7D0xA/Ox264VGgm0TqcmzEAduKbmnQshdWOZUu1ugroSYHyserz2q0eYTeTpq+aUQM2YEuhXRYKn5urf+YcpQa2T5MHdENwa2DGTH1rgZ6Ubna0Y11np2JuaCnaxvum4tE3AJ5W3OvJcMU/BsRPnJXAuYBjsYWZdP1Al1D7sBgrQFM0a6WdbEwzcldHltVZ6OcCD2NejHkmYIn+6p85Q909S6G0LR6urqn5wmzLvZzmGX5gRF2dWiA1PYqNIx6OeF1M1q9TBr87Z6/+mf0pugWoKc2+27Kq0HqxGiMrv4xNNqyg1pcCaDngtFGNmqgVxyXTo8dgxfhqqp85aE5MHKNUtrZFDXbD3IooCVoszVWd446DqqIjIqMoMZl050Rhp7a3hscp1hFdb3UOUafGD4lQbsgObFMxl6yLvKB1o6oZZ6PittM9mXtVABj1rBHLkhft2A/zjHrzcVGfHXAyfSOGoZ6dWQwmI2iGqKeyQV22gFwXsM5C53aaaKhGwNxC1l+6V3IopixkBTYlKdvVcTrCzmjRp5QIMSg0ueAXau0QO1CJKr/GgDA+lfkf9nAvOI0bSIk2suRTl1djPq+e2patNHcll0oMQaa2bUOZR9CBwGhXv3Ai/saNPzPcpMq17MjoOgAatpY0mdtiCbkAcmxjqEXW6eiVQlmoujavs2vqwuf7Z5ypAo+cDWXlXABduIh2LJcyTo1ZJlm6oZ5qPAKGz5eunq1jHwfR87M3Ms1DBC24pV3qihwg6qUX3To4ztTg6diAOlQ1QCqWZw1xImehx9XamtHRqv9iriVTtIkCe1vrdShtOVVj1ZSlluVsERiYMkSP4CMYM6pCxW7t0dWQHM5nMDnxKGzeBinOAPb1ZU6D6mub6wk0gnC0tqAEW9OEsNYFINyVaUlxVxiTXT0ZR3LC7yTNicVbZsMXBSrLeWnTDEm0+Mp4BrgsE4vy9diNJPdrNHKJzZQjjX1lr6zkS8JNsta4xWss2DT6gEVvUERmplh1pHILHqyxRg42mEz71uf2o4Pm3JoLTgagweOWkorCDLitRus4mEJRZ6Ks5mZsqPRNxlNkqAI+5itVzlOHvO2qa7cOYPz8XKp0OKaC/w0nHseeIumYBLTUV9PameBHZIYVTTJPfeiIWHA9e9inPAew3akvdtAInq1jdHZeTL1OZHZhXjzScpgoJxX1Y9lhWgx00jle68oR7K+n8LNnysBjAjiWBt9hOZpBopngcaoEGbLAFK+YqMZaOrNmXcOa6LLrFPUvkC6rw8rE2LXYITsNcXXI5GFqqwqpBvFqmirVDxVL8xQU6EWVl1+KZ8TIUA10rSwp9qIERdFOY+xISSmt4pqZIfpM1Kg17dx4J9Glt0+KN51ntnIKiHBLy6IOULso8zLjErXLAMyxtCMDpjwIQH8SdrLLSyf7uquzacpW464d2fmZRPJjKoHZ4jSR62B731VDk/qadIDQlhblXgg5sglg+zrqdp4dAO4eHkDQ9aA+Zpkezl0MMCJbwk2OGuK4gYcYhPOO8kE4YFYNaigWDqCiy7ouT26neUI88wpfy9X39LSoI+xZKhHY0vaOrGtPW07mluiWVs08h6EpUbATtlZT0bChXwLsjPZ5Pxt2dR+DrUqKMLX4PlCypeI6L3AqFUF4qvOox7pd7QwbmKOyWKlXxANOSx4nsubedQENY/GlIG0dCzIvqRGxWGhu+4KqzoUBiIJBCIR6XgDCLHKZsV0MNyNg4i91z5SxklUxI9k2TU7HYCoVMt6uojVdx7N5lKylNNWuhwbXyjaV/RhwOskVS2PJdlssiVHL3BV5u6DV53wyOPHkiUtiDUYVIFLRESw7CzgGbFe0vbxGFTg65xHuUpOGLUewpoXUbQhNVlVrP64VbU+NVMpRloiKXgGwKPNFADzIx1mgYQ1XOHPu2kYA1/D9Fh+GKWZO2GIKUURJgR/napyYK2yRrUvFBe8Be3rgDEUbQGkV4loZ9QVphAua1zaWZZX1ZZeaGPAcyHi+GsDV/dz0Ta6BRdW6B+GbAu5C8B8V7gk64VRxfdhtGSPXJ290l4pPIyDmSbmpVBMI2uR0xyOTypMMILADqlJanSZzu4+GZHdqZ4WOKHU423CvUo/S1KMsItEVgNsx1zMvFzQsso5q7oOrClTVAUzyXMfek+KL4cyQ9b1AYujM0k0TEmHgvQlFOSYHg5tBQZqiXgO2FXJEE0vi1Q30+b4ZVzayFWGONnaqKUqW5bOtNF+XntcgViuA6cYbeNJkqBe/fuz9hMg5AymZf4oPW5wz7dTX9Tzhwdisc1wE3coun/JON5yNvR07xOsFhRWDzemzJdfXxH5yHjSaJg6lPg1b2vXn2Batl0YsAuRpaqcqZsDhiBxQ3QtTuSw2ykbUgPUs54FdOeSen0YppaOfWkNssMWszkPF2QwAPYLWLVZf1wW3MYshiNDOQiHNSy7EUiyrAjEory6T/bkDbWqUtK33jna+quGEVyRgvvasXlkoiiEu3qxwPEhB6RjXuVITSPwAhFVcD/wXTF1eRY2rcR1JijnxuRinBVPStJX2HtcAQHLgDVXbU4Xgq0s7fRwmfVaFO0AYgD+3OKoXB+eiGSeVKzjiaI3LmpvBlS6b+iIYrNdYraDWp3WKZqQNDfZjxt0Jfe4xSNem2rke6YYZ2tF55CYngQc64GwZC9S1ks1odDF0NGjZtGZo5eJocYUz7BQc3KXW7GRLnolzHUhTTVwoartmJCx9OxEc6TpNeR9RFVo5DkMsBGl4XHXVfSyaOZ6j4RgkeZvljxpY1ZSLNPdv9MQoPdAyq8DA92vPTc8mXwuQwDgoBeQ1Z7T64oxg30916kQSG9Ry5EZcVWwBlCN0pocmm31bm7yUfBZhLKeVkhCvgObcLw70eyp23NLVoAT0EMZ+IX5aAu3yQavGkYgc6AQy527W4+CqpTc18qtZ6mssl12aCKLDPk1W2hLKbUvYfyd024qCktQSR1Z2HN3CkEe0pHOTRqMxTX3VqqZtLz3TAdDsz+M7QbjofsucstnnORFFFcCqq67Q3RyYlEqbbqGmD9MC6iovp9oWrlu8Dj29Zprgky3Z79iprdAG5aQysIzUx5noeYjlOJAilMuaTaZzYmg8cEdc5BPA3lnXtqlr9ZEanywknIiUwLXlCDKUpjQtK55cwxcZ62HlehhGkaHKlXJYWoDwJcBGYOM19kb+rY3g5zZCjq23GeM4NKCYgnNsrRqGO291HPtoKydmMvUj1yK1pWobguurHjx7nTDAtCPZNGdr8hUvwpDXzExMs1jnrex5HmzThGYcCa9mEq2LfunFlDewgx+LFT7bdVyAQWw8iUCnepNno5Mqj30uW2YwqTtBRtEqujRr67HvckHzj4OFP5sZT2M3DovACFDaqEVDaOl4t+qMlVnAs6GNmLAvZO7GolW4BezzscLpZEtABwJbQJvWlY0trvPCZLzGsspM5btlGJUMZErFXNK0fWC9a4ZoUFF3+DpHGp2rMNI4ILY7ki2gUGMyh5m3SBWlQLFv1r5ecUGasGZx7itD6lnnBc/KinduYGRoP1Y4nUvz8QHBsrZ4P5vK9/NsZlkDmVuZ0giwk1Jrm3e86zXG8MVO226wCrOmqCf0sWYGn/aLHXZHQBpbWiTmpG5H3GE6+MZHVAx2GjruRzTACR1R3dZkSI165plZyYvW1lcHzWl+zjE1p0t5QRv0k6BD6llOukDypdHNCgipiwiQbRgGSyrPlspPsQtjHouRCIA312N4HlfGMNgVvqUOOIpZAWOU/ZyVM8FN3jOkQY6tb3OB6m6yVrSNrOmMctJIMlfNF1OTmupsGjhahiKzRV7OjWSWz2WweRaFCHzVyT9vMoQlzjzB3TXe9NnutLJcWFm7rEVSk360k1l55MKsE5ryKfg4uSILRJbOUC1KL8z1EOJzlD/xcdBQGP8vt/pKg9N/Vpu+eXT6/uP3/RoF7Qd2jrmkegREtvhqAfvb1sRCg3j0cFrp6HNCEOv7iffKBERK3/VVq/24+kHO3p0PF1iW1AE7RUHoYVO9bdOp2BSolFgoXjUzwNZstSsuJ29YL1o7ZkNNqoxpjjLdu0ubmFR9eJqGDDCFHvGW3hmsaJayCxYXYnYrmYhyFA4SoqZZhKgU7YoRzeNIo0U8E/COs2xiuju5eBhNF9+Cyl0lOlaVFGNvy2kgjM5dLrNlRa3N65I24zplRK0FZkBGpgCH+nyrlLTMUmzswBhw+g0PMK+xKFFpQ4/sYGLKmA5ZrWWUzViXytXtbOt+QDMmk48UYPQZUqZ6w7SqVDbPyJagM14A6wcMrLeb1943plgATY6l5qDMZq/UzEoDyxnWZuiHgg/Z2RvH2Wk0Ser+daCbOtjjdpW1kznWFbE2y0Bpg4ph0hYCGWGNRg3pImlWogDQBMaqM8pLgzxT5wa8gyNx2GJeK8MEILq5zGdfZ9G0HecxtvOCYblI0oygDjmy0IKCMZ8BYlwmC2F6yr05UDgWhG1qHSTFHLolEzkda8qN0cSKaVKyK1mxGuXl6jowEp3VoG7rlS+XtvzH3akdBVDPQyoH3MDUWF6vKXtDdnH0KMukyRfqSVP4XsAx6To/lG2bOWSYXonrS3GmNIBKTnMhAPunHJ8NcBKosqo6ieVQo7WY57WcGiJy6aQEXuX1PE9rR2mA09kGPwrLzqkcFIjMniWahhg8xg13ylKrNNpVgBcqF7No6Qq8k+kl660bhkYb4eLCJrmyEqyhi5cRKBiniVYpvrJLB32De7EPorCEt6yJyOtsrF25StmovHJZ4FVe5E2cYnJZdHayPsj6bOzIeabBkfID4XRL15DRecqUk8WSBiMOLjPL7IE9o9qOdaE9UUMT1cwnqrpptsB1p8vTOyWzJz/VDgjhlg5PS2hWkXr8F51eJKAdVi06M6DLwX7nCCA6WfvCej9ZkOEhXgaM0+QaSDMl92nQFNpS/t+wfOWpZJOWC+8n6QoPEKu3BMiuWFY5FJTxbPQiy62fSm3P6VGMnietgPmgcAK3jBcHkjksJeFLgx0Got5ndMpRNQ8+AJYDcevJwNDsDPzyGGfT5U6cI3LigseUJ7rhTmsLFLcPK4o2l4y1vc7zBkcClHoAUlYxHBkXbupKP9asCLE5Zx7i4+EUCoOjnjKmt8R+jeuHqepm5fJEaxmWfFkBGdclS50A1rUq6pj3ACLhMeLSEHWZKXRgyQmc2skcMNsynV24phvzPPKiMDhoa8gCtr13OGvnwgQqvdAdGDC3zr5CAqj3+ZjjlIANd2IEs2SEtwS0RZtG3JLegjmXJV4jb6nBMcuwHGuvCi6BQ7W55BkKWtrxQjopSQ37jqfuinAAtyTnaVxPJUoqKF/GUKVG9lmzzHgwxUzxZBrauKJYlmEQax/FckGPaUwSBomifH9gW2IQAk7YGAc6Ge5FUH1OEyPURGdFTJPb1CxD69aqy0bagIitl1bK+8uo0UOKj5L9Fv85zabSCJz3bVORlg4O05nhxfRras+VD9nYWTy3qjcyJ1XFy2t7QHquGiLHPUV4S9fwZkxdaZqKLUs/dK0SDTDzBQD9Qp1tQ5WDYV7MXJF6kU0gakHkCltO4SJKWYr3bpmXXlZVP818bdnq6oIE3zaZGLJaKJN5UWqxBlPZKg2xCY1gVX1p8E5PbvNj8jBzvMUJIfqyI01tGoJLUpZC0jCbvMdrILRzJWeq5QMyS2PHKH2WVZxcUMsxVYYAcObouGkYTqhQFeDUYTBHIa88RbQEfO4Cb8ws+Jr3ah5JCLSXnNbKMp1fUMu5ly1NYwoBIm3pzlsjP3EhkclLEKAJzTGs3aSyyERpAUYsfgoocwNfXVtwFC9TsQG28JPnnBxOo4u2RG/MKLiX1tSAvxUvaV2sS4NEPraRz9wMppkUGSrWYp075eZrb7Hj7hR6OJ1yULlb+kNnxQS62oMSWNdJNe2Cq7bQdZfNA9WF7KaGhqLzQcd6tSwGvFxgCz0lDNPU5v24Zc6or+cGeL4TmFRxAlQy8alQxpKV2amO49gJ62u1eGNEX+gF9PsVtpy0LLCclPW6pVJIhFllbJVjoEhMDhjsRI2cHZvaoZN5zEJpq6qr23EYpBir8qJlzzMTgKJz4F1b6I3L1k4zR1oihkGPJC+xW3zDtOsEr1nOWM59j1EJdCFGN4r1Apr5ZUpr8qewTW7s0pY9W2szrSOSTMJLQ0Onh4F4KRXJUFsUtbdjl5ekw4DT23BFE6ll/R6sRipn2ID69AhqzxWiRhXXvg2lNrD/tl8G0jDXo3IQWAxL4IBYwIDNor8ipOOpoxWHkwGWd4u7V9lSCGwxaPBa+E6M7Yoa65eqIn1gGZ2XArDMjMcSd7p0OXcX3HJIeYyJ7+4OfNPcxaJrgs3HRmKCbK7aobHNhPkYsh71nq8Th71a1hWpuVqcUJfmPml+BmapdQaYXbZpHHHFuhibyUZA490S+3XJBe4aJhegnoFZz1C3AnssezAWdqgvg2cBtyTGu08nD/PdliraPgxjNVVVPfU5WefezBF1/Vo0BfOyzOISQsvKYnWSiUn0VTZfbgWsBozUfpcG7hC2RSMVuNasGfuajnYomryePK4wW6pQo7Ztp6nuVoC4oi5jbh1TNjZX4JJQM4AJginZQuNpWdqZrXpyeIAn17JYlLxc9GQyAWdlIJEOxVBksS617NAKcOaCW1KvE0ATqcLquAX2WSBQoVNVGuE8GovhrGk3VWvwgVpfWju2dK5xqwC8MCAFoOHPZyLVH5FTNwG2O27JaFAVGZwZmqyjvS28Y1lrSRp/GIoV4VUBBOSxK2WmCKA06dGlg+j+gE+N3Umaxs423Qps3GQRWmjedlVWtwgMft6sap7dWnhaL8AA9BJH+ARTEwbcKXR1uKTJoqBlUynhpiEGIOQAyGPXZoBgrI7Ur0bUzbgq0izF0rY5c6LpoyFC1jxzMb8Al7PuAy2RAMym9otUT75vbWlDGqPiI03d/eNomS85arJFqlWrcuK40ag0xZI1V+RyKmkFq8FT55YNqwq5ED7mQXTtSnrRugyeaFF2xoGCraYaiE4EOi9K3hRUk0YN6AJdzu3CAZVxtKmnJOrTaKBKcKDpy5pFH12uo844AyufkQ5wczqMC2ZGyRzwy2XCNwGyke4EKJ0AQN+AXMgUW8HDojKwEqGaytyzoXB6aIulLDrr+75chB1KVKzMlM3qLg2o4cydGksc8BGBsd/CRJEfi6L3YJvUiAQR/SzU1BZTqoTMhZ5B0ecIIG7F6MK6xoyXScRHdGpvQuC/FDXc4rQWfm7HZgHe0axDxXO9lJIwJcpGWQx8ni6yy12ztEUwsLr8kgPKUvkR3CqluBzolvgdXymvbcfp2MdV5JVqfWcXrAECCuOaZpp6Nk1Vb3vdjCJnI786XE4ZLgd+SGhsi5nS2MA++SWSrBqw6DxQXBSHFswVkA9d8IWZftHC5GORjRi1q7s6XE4RNbgJ3ZbVOmkt81V7VUvruQ9hHesRZ6MgOdFAAhoOthKYtWiAR6F6aId4dbiQ5DLgKCU+bUGYZCxCPxETfCyWuRC5xWvrOJuryfJypTasjVyF8rSyo5HBjOoLn16VV4YOjKX69uDUlK+p+Ic3WWvE6PvOMrlSJY0G87LEPPrmrNApv6SbcIBleEtPfKIKIwFhor6Ma0vLGGNliWc5EDTVsazHpjVqWBQjQeN+Vk5cTAfaAcQ8ILSnaZL9BsNLx0UgWcQFW6Qy4aJcWwBIUyYyw/pcuqFAOa0kqdtGw8rMGcumoTRwJ0A1B0L5llr+esA0B7jX5BNqnJBOipJNdSFx1saZBBtaPwkwJ4It2q56Lc8Ak6QWGSlfEaDSDqzIlnSnaJe8Cu0c1hk0+KRnDvglQ12jCzsMaBpN7s1SsaxzgioqLq24MByGxESBvO2OZAvpCICZqR7YPINlyqdq6h2VSgo9VN4uClUrdREpg7MVWNVUa+svuIUmL8gRlgPofNNOmaXzQKcy5Gmo9JLmIc2mLd24ApqVBgTA2kGjRdRrMZu+HC4VdjRNUkkWfs/BHm5paVINsfBrCICG5ilWqk7TqPtVxHlcYxXBevO858E3QamyIlnjLg4XYGyncN3x5PjbILtTKyapLQkTHL8ONwzZWaKMzFVfrmVlC9lHrTJLac0lkB90GRSzP5xLV8me4pRlsqUs3BAnx7UdnVoaOQ39FBiYWsBoBRN0jWyoLJtNaBer4dt0IBcwC5QjVTUndo3Ils4EfQZKAD7zoCpesmAJL1jI52jdUkkeiQxUdb0BRic6HasizsUFuJCEmIFJJW27xYtkIy8z1peyyIgHTVf0ls+hrqmjBSETsTVgGpQvZTmXM7ejM/01TnTi8akJHAeFvuH0pSaLqLMkY221tHOOx4wA11lyxJ03PpOSglUZazu1zTBNDizJBbeck0vTcOoD31I30ASpCXP5NDs+5LGb0gz21c6GayyVB9ge0Vxh7tp6js4UdXXFLYSmTGB8TL2x6BaXi226lhZmnKxaEAaE1wy5WKdWmyFmdikXmbXVvAyl0Vne0cJemCg6Z5ekrUr5TlvQbF3XvpC+TDUjbm5UyDBs0ZiHQmcNQIseMIYcDAKsWXDDSKnM1eVySgTGOBHE/RbegQnIaRrsvjiOLXA3kw8j6AnARoOjTaGQSO0jjRkrauNUhYpegAthoP0OwHFS/5ktmRH16mqPlrqKCy9cNjAv2nI0cB5KHJleQOuOvcMN1gYTYjp34VJsf0J+6EjAYm2phdDTTMq2Dpn1QNR4VSAXMlTOfexb32bKNKil60BqQzPfdCEW/AJc6Klq4HBMrbfoltQSWtVdbZY5yHWuANcTWio5D+1kZbviihctNRUe5aK1ccWcRtNdkMspHr9P7j4EBn+Dnar0msGh82sxUkGWQNpK56Oo6rjo1SDQUjXtVd0gmc/VMsNn6a4uqxQ+RCnjnW6Kk6+plNk5LXJSgqJltugA4eVlwwc+ZsAYWZ3nCw52Upb3WSeG7HInMPAprrKnNNWTbIAuZYP7bowVrYtcaZnJdSxxwJ0Das+7ZhliaESDpgq04YDcdJlRxCg9z3gCPQEqaQNsRjhK3i59v1beFcIvPigA0KTinAPF5ZMlNusWm9dFVySa3U0Xn0s6f7v0CAnAmC3Ab5xdTqIXXd6EeUQsRCmCqeti7SIidQmUelxQIyMx1E2ousy+TuG1c2hgx0CjbzC9bLFVyt4TjYusdMM0Fo7EFkmwyCVsInekVmSYoqh6qlk9X+ZWpVDRKfLPYEl0i5Xq4AivtXcrQIg6qiJHgWWYRI3WkGqaZDVkZejGSTSBdR3vm48eF3Ry7gCVgr9uicfXFc7hWGvYf5x8bAQWaVuEq7LyfJqK2FqgkHXZlGKJmXILuQCX84y29AhBnW+4k5CSsYYgMYZZO93Uol1FzW3Q8LWiWxFVKmgJJjGFipqiCRfNx88zMxADeL7f8vT8WDXZLHU2BOFm5IdComEClugaIGmsHRbmBlXmrF2QK7qladg1VHSivAiAMz5sMbzF4no4CLQvaOmtE906zoJQ0IGVJ3lw2jZTAcidR51PbT47h68Ol7SkNISQ7VJSwwbLa9YFZWChynE0XdmkxtaVqfrF8zijKdTTAAeBTpWb8nZd12q8Ahd8DqukLDSCttzKUTMCle9aIVC2cpMtuB1ccBmCVdU5BcwX2VhluV5zP6Gxv+hzQC6ngPKeJsfpBiWRa0B8WRiRwt2kco9DL6pODakFJYa7ksnQogg1nMq8thVeLg1mUp+85ALmaRLhpiOBGjIbQHO460pb+8HYNsvxErIIuFnPepoWBTaj6bvZ1SwWEzqnncDPP2U/7lNlG9typ6lng1eIMbAUPHdjpRUwHCFE3dPM9bDQAOZdZmjARrRwHAm/wpbTcDGUXJkJrG8whprmPFLPliB9S9qom44APTBRTix3rlynrkIyMLaCxfdDWVVfmuBS8Tr60lX9wFaJxqh4s2bUC1cJHI0zVQNnxsd56frJDL0Ul6AeQwljnqLkcPq2lIvmIlZdUqlN1Swd7oXPppato6tBE3a0QVU0SnhcTFY3Yp7t5fBRhk8jXxk9ph5HWyLKES+zLwqiUy7S1DR1Z1WGRlfNE2IDM9jNYZ54O2GvhqGxl+mKgPZSCtyB7/cAKDa1dx2lkIVS89xTNYPVQLSycz7jslzjUgBICtjXqtc8s1VH6wbOxRc6XGYapsw2slmlFjqDx6matqkBRaOuM6g0XRsm08ZlZL0DRicbd318CYsB8UidjbZ4q4LOOCksNUttmxlQRZqnorJB53yYWyU9Icsa2nHlIZjZYn0NFO1OGXdApE5lSxvMbgRQJ6xVPV1aQoOcJjh3PJSeCmoGTNqZR+6jrkIR4JVh1UfQApAZFC0loPu25ILYtgtcGmNcxdZmjllFpllGH4o1ir4igI1qMBplLlNfZZ9fMjQ+H7QAHGl0EV0AaJ6asAw2J8MCClDj3gY+raRlhSrnQWQhTcuiLvsYKDqVHu7Sad/iF0swWSqjFY2xHnnWFnTOOG8WHIc4geqd8oFNRa8LLAuGZ3bppY0BKKeEO57IANpkN3qCaLc6TVMvitFkJbKjb9yY4kV9AJAuXBERWgUOwFJrMciLNbwUsOP9KZlhw5Eo04SvagSIyWdQowjlfbLrca0KMU8KM0XLTLShGAnsYtOU2XjNbzm7fw+HBJ23JBHmnMxgyAdQ3U4KZ2pTTHPtShGnxSllHJwRV7UjCgWcnlSXc3G3kNRvmpMD3oHkbuk7SXk36bJoLQd8p5VdlFRTNbfhFNLtUgdFQP5S8cwVzgOMHa/uFnT2nh/5qQ3VBnXUOrfIZqqLppYjGhmbeKhG33GNihI+OmDm00DoAfGWiKlYydXdwk85T4QAZdtS4eCWrpUAJ+PIKjZ1SHe9mG1KrcqMIVPoywFuO9p6Wi1Dresus+qB4p4C16ltHZy+LYnNOcJCgZZdx3zlYP9MxqqOdLNgY24tLkGnyhaMI6CosbcFVpds2XTIU69knCoB0oTPDc+v83rssG6j51iuFvdNxsqpG+scWHRq9TsIUlV9gapGwBbq5ewF4Sm0m0j8Lq1ri43C0VV6jgAneTdyo+tAeoHmhU6gcxeN+mbsrCYjT2OqS7Kul+NHzgO8AUrQI+aHLaMEWsCTvceriQtqhQR1utZd5ftYtHzVQrVASwUorIHAPZlPHs8rcElbtQMScNynFkMbAPog6Dp0LGvnOJiZB0yFWvXMRsw7Vptcl0OTOzGpOlZ8Lu2l8Hp/PFccwDOkaQbhBoCeA5fGTZrtPk1tZdNU4aqcSdlz3ndFmKp+XvHQr01G8NSsA5LXDJezw4AcUoewDTvV8kX5WE+hbWSR93hAtK80cN0Qij4zsLKsdbrLVzxy0kU3l/U1ReNwTGiCApDddPq6sIYBTYXqSO0xzlHGl0WNiyizMDiSZWbKhVQinb2+x7hc2muGyynScaroQWhLMg0yize1BFmpxwyXXS8XWc+st32aQJKNJNai83mrB91kKzAPpq7uFqAAaWoGrIltycwd+EpzpfNeVj7lGa9krrNiKk0/tFE1dc9mZudqXgqm0KwtxuLqA0lgLLU0OGya/bsUPmSTQC3HphmQN6FfeIu5wYrpXua8zQYlmCNTl63ZKqeArgkuLCX3HfenINsGI2U9NTmRlvI6HwdLKcA6Icpc+YwsHNVVlSKWtgSr5QqbwZ/XFIPdqRcex6mr5aaGluukO9PWfmnrsbVGeJ8DDMsUAQbSuSZORRkWSbnQ67iQvFov0VAArwkzY0TxEW9pbMWdnso0czGjZJ5HREwV5xbIdd2W1jSOVIVf4hKtVzPucBSX4XopHzwx3j0hoGfJFm7N53YCo74sjEWis3UdTLSoGrRDuSGiad2gDcI9oHhpwJ5U+CNwOfUHOaa2YPDfBtNhRxGMnDxiixgYL8NMkcxpGTCYY12SEDjJYrPGzHR6MqD126u7JVV2pckwKSi1pZxWorYs2SDN3JSgnRSfVLHk6zQEkSs1aI08YbOOfDZmoX1jywtwwQnLAq0+HgjeIrq1KrgtUJ1btsydy+e80WMQQz9lvLGCRRVD1uc9MTVNsT9axmtibsrQSKlccJ8t6fsyazvR8SXTiy/LzOOlplPI22zt6rnWzjkRfd63lGU+rl02DNeKonNAihJYEt1SIayxRWCgKLGmn/roiratqTOib10LaoNnpSUDUHdf05iJjJr+mph7qXs+Ar7cbQnemNUzXbRFT6uurOC4LQ0YIuOw9E3p1OorGoXuPBpMcKlxJvqY33IKHSYysDvQLbl9eChEU65hTNNRBms8UKp8NAMwRFmXseuTbsxpPZLQjHRZZVivuOU0ZoTQ1I+EbbkVPP15FGQqrYZTmK/rRAon6o7Ak0oNv6OpxUREgew6G+LiEqqPcaIEkU5di7Z4Jpq6JLhjnW1r7DRwi5qFshiapdfBlEvTzwPwNxmW3AveipXjC99NtVFJ9QFG2m8b+1Ehi7QfurLWOXJLM5V9XFoTFjLZqnWEduM4IclLCZyLexvyL3W3yFlmQbHFtSzlNZtClHWgc8UrPkllOcBLF9uBVnPWWuZBzYcrauEJILEjYhTA0gYj1TbKmUmxuZgVgcPQFzHzTZRSx572adBITisThiErq7pO1aYfo0Rp3EcaA8053VIWPIixtsKAaDV9HWk2Zs5Peg29kH3ul9Aiz7XUvWm1BenN7GXgbEo8Z6coJT2kBi4bdspphoYUhTeiHMtlWcg6CSoNCXXLlsqVdVcAfhGtLoCAk/HSigFO3CHdiYCixakN0wYfXKVH3Skh8YJwCHlqTWQ0oKS+9OsgcInX1iJJeIGrYEF4p2tB0bn7Igciu0spXRvAmKNGiTlfFSK9avIl1KbESgyk7ZAC3r5grhYzij7EsqG0KK9RtuSoOqaUhjROYovy68JAqm5VHsB3l2UZBbCvK2xjbiaDagy3g6OAcFeDBoyT8PSS4LJP/GZ/3O3gOW6a2jPycRUDBntEFotW3QBiGDKEdD2rFeFhMj2vydq5ZWg5MqxuPwKX0yATsL1sExGo2riKbCnbfG5UrvKxaStAp5kpV1PRXq4Dp/McmS0UnQG0mosHk6VJ8akkZo9S99QNwlshXzYyawChqjFjoQNO46LxqAbU1PAWqJo/NcIV8NwGm9VivAKX5NrZ4RS92RIkkpyPaGGGEdBHWc1rYd3ARL5GMErTtGaBTxSEN+WUlsx1gYdrkOiUHZT6w6Tyry01w1b0Td4S5VS5ygWQUVnndKpz0XeKDYjQNuraTo0fFQq9HePwMS/3cOqbjinZZDhEO5C8jNKAlmhwZZfSc6pZYEUW84kwD6bLdG5C3QCY1lWsLC6whfCUQc35/pTK8L/c6MsrxBHo0Y+l3qcXW8adn954+u1XGnWesvROrRtAmaWcny0uPIdcD3Q/wC2WtQhyBvK80tJ5k7l5les0L7Dzq1jXZViBhbYf56sdT9W5KQ0Cpa45W2IKgyv4xEWvpWz7NMB+HJCr3bgWY8yytgYt52Lfw/FulmZErb70/N+ldMpTw5xTIvGWe01Dg02ZA7a3VlDBCpuaXAOlbUfl1toWsiujI2hop7nBfBbzeL3Xjp3bUYFNIGwLadYDWmuAIjNWBo6t1B4ZnWtTqkwPvRdjphpfV7PsrG78rHUlr/c6tfwHNAwmb0slf22AoML9BC2QM9k6WdxP3GHmRtNOzI+E+m4IWsiJdcCahuV6NNil7erhpNm2FMUB64c9mQAyelrk1bRUIxlWXRfBajvNxDfW9qGQMu+jVE05ketMl92ZJIH2ZAjvNk0UpHiOLpvbZkEOiCTW0o2tHi1ZSBsXgEJAZesZgzkUVTMJUly6Ue0vs85Taj4Qsk0DNZSnOYDt1IqR0q5cfQ+cSGUoHyLnHpfWk9h11LhKaeEla7MvPhmxQ9z1PtZSS1aoAckqFJUja5y1nyuddT6asXBOm6ZtW24vZTywX+f+pClPhqYMoA3rcgvqsLZtBmJse82yomtBYZh1yhgKQyY9EIqQekcODWrKGV+aGu93Z7c/S9AYoy1WHKy1qsZxaOqubYiIjs2za3NviylG29HWCN6ZAvjaQACDUdmr6zM8N+I/UoT3DG0h0FkXVwts1vUlq1c+dZmoJ9zUyqX+oVgASor1muc8a3s6ZIBQpuu9yEm8Dqlm6LBpxNXSuTmiQtqFgdEDaWWRq6brSSfEtPCqGiTKJ41Aa9ZIVBXj+qp6z+guHQy6P2yZBRW1XZE0ntqKDgEv3dI3wziiwmazmRc2y6lcxxU1M6iMKmsqz6/7deW2u3S7LYoXxwKwFnOhBdi/5rEC1Ud507CZ4rKYhS8rD2i5HBdXGVj+JTExbdcp4w0fGU56fosXAoMsT64uitQ5vFfcGF4xuxaGDXFqSNbM42IVh1djWWqW84syPEfBkxOMpap7ugU6BAJgm0RCbJfNq9V9P4yqBCPi3JyHuq5GjwtWAqvv+5rn9BJTg0d42a89YBS239RIwA6FmwXyMmRSzJmpXBAoLHwOusbBCjvweh6ylsxLu+a+UJdOiimh+JyyihhJbak2hBsCqdogpAf+yXCphMttWfpWZkXjcwL4qBHl0jZZ06TJZ9h/FK/j7jz09EgBAWyRZNWAWS7ptPhm9HKhSJRBtFkf+64UseuZaTJWm3UOQSHeRHUdRHr2eqQ8Ew4wD23RvAUAyB6OGGqbobGobPE6wxdx3sy4H3zRDiMSgA0yjQTLiwVk+novdjGUQEHhMB6+Cda7Ar7NWG9/efGrYD3GTn2fjogk//6mBEebDzlua4P04lsnWybq2HSkK9awVEItsRlTLF+SjoF27317KWMA5pUqdZLKAZZH8JZcAZtlS+UVng2ZG9n1hmo54qhmwHqdWRU2C7cqAJH1I0UK2/qjJj3vNT8kxEK3OD7bvtNY8KkJsW2dkSWZuSlo2dWB97oVFXcLw7VuTF0PRk+8/oj1LuOjgY/v+X5T0/aY00Krduw6AMidG/MhlRVyVHbYUhWAb3bWK1QCQNO0I+5SBgfr4uemYOTIKOzeBpWz6A7UqB26CYxRMwwGrC2dMgNIvAaAbkmxjjaFHgcG0glSqNvr4TiPuEX7U1fLLSEmS5AufQWSX9qiUWZGbXAlKeCsIOWz1sIWNZ0MvUK4XjidLhWzwAPO2XrJnwtqYAtQWXpvOjghbeo53g69yQFNmDagNlNzD6QdcUk4qIHZ90WPsktaIIC94ynwmHTAbpMHjyMwrSPtswmwOa7DIESHp6VcPCyVFG0yFl0qfg5r5eWK43VyAOwWPzcSBISZ7NEG9ZZPsRr5AicEianRva8CPEdYie3YgqsuqnFd05wT3rKaEyGGK1Bhx1MdP08jxijabYkIUgK0X2bMLAD4agkg088yWkf1NM+F4+NMmfEhzK2ElYzlcrWyO3Ruw4wOx1OH6Q3+6iZTq7ail7XNeCnqshcL2G9AFQAqXT4vopUAXxe2VFVZFm07X63ReezSIZEOtCnpsV0GIjOqjRWhqbG3WpJpycYoKtaztcUzwrND3tbzUtqsGHn9EZyfLnzy8G5J/akEKIs25GocFgK8KseD7yxxk0nVAJN3RaYDaxrOgnVrpQn317NxTkU8xTz5bgtv61I6U1s4U6xZGGpSZDXRS0s7ZkErTkVhyjioZuLwlEvUtQABr9t1Ths9oOS2Pm6Jds4GqZwsnbczqRvkp67NeR7C4LUWeVi7sWRTjoa57kwjWU+vw2cBqJxnWCAAD3RLTbAgZVNIscYcA8OmpQ5LW0hVLYIvqdNyzNmAUlOvMMFZG/rBXg0KPZ5wJeKAb/ab3ERLagrbAk7xqOOpIRG2ixe2LaqKmnryEoU8x3GsmzVDQikUrnPG9vwyp5Un/LVFkq1xTZem2taoijJn02wlhVUCHissCG5HsxZr4/JmtHlRxUnj6yk8nLYrocsD3W0ZJUlcFnUxx2YeWGRTzENV2YmENRSNHNPE2GUa69Fng3MLLTMe7Zdul5ljIdaerg1AmmkgBVuY8MQNeT4r1pDgzGS5AV28ltKGhuArXN4jfGpyTgB/IbYlmIuIApzM6mycQ8cBcjitM1Wn2pOgqqaXS18qS6nRfHCkNr0frvc6nhpMH1iaY4XJv4N6H1/9DPT9RYpo/hzCn3sfzP/+5//+7zOIe+VX89//N6hYzC4NHf+fBPWurSDh738P9tI//vw7r2/cIXL+xstP+Wff+KyuzPX3/+N58zzlVddCvxCqMP1/183/+V+iN9UPQusQ/ut//F//eKe/3eJTP/x/wOPaox8AufDjnvPd8VRo/7Nn8Gus+r/MrMpBm782Qv/vr7vB/Nc/fO2eKGP64jd7JD3c9DMPwscfDH/Z9EDO7/vbkzz/jG9wCn52i395DNi5MGgP4CF5R3+u4j5xDL7hmr/lGdj4QD7nEJDzSuB3dHkiJCV5fPzqv300p58ALPBw+vbduT0s+gWnQV6W/re3/4+PYOAMctAh9Rb9ecXAP27zd1zVP93bz93wf75mm77x86T5/HkPW5Z4+NvTQZ94/8Yd++SGofMwekxOqeL7f7Fh3+LT/1tJvHztc1f2GeIFn/K0tKvSOPz7g3fRUOe10W+1NQidB93S5Ib+edz/L99rAV9Fbn6x2Fys+9+t8ZPm/Z+tk37TnaI/7PencaantgkMfXqjvsNC/v2OfaFAfYGe+3Ig9603LNW7ppwQzBn+u1E0XxuRfuaG/ToK8PTh/u5Q0n9uRr/82fyy7UIE+Bw/pDr549/lWv3luy/km8nX55OCf3+2/teH8+13i4PdOhwRP6SUoSOln96tb76M7yRav+aqft0T+Hlr/BtU/6Xs49NYlp6HcXHQ6ymp+t8q9q+9gN8GYPqlgPBfELBfDGk/OTnyK4Paf7GG38Ym/WIwuMVB8ku2a7/7gROaClNZ6iuP6Kdx0ndZy29J8X0FF+U32rR9YiPocNif8hEZ+i7u1o2b9uvA2/On+/uz+Qm/4K8DcEHQUh92jHaE0R0A3U/v2XdZy29J0H6xE/hb7dke9owQALiEkJTrRr69P/vXh7rbMeHmRX4HUIhO+WZHwvEu9djdCAq/4gp+I4DjvKBfP5T0iZ0C1M5TMsYek1R9Tj/tif72K/kaAaKvY7c2fdxfA2mAaJHziNbDIQ2pO/6LkN53WMpvwvH5tQ7mNzJaqRbzNDxiRxBOozjxNxex37bN+pyP+63TLD6lFdHuNJqYpXpgtOOfNl/fZTG/BcV4zYT+JQ62T7qGf6FKPJL9ef4sYfy4w//GV/2tFvGb2aUtH/b7B4A+yxH1jdfxm7BbX+MwfjObtUtbRECmUu0X4odPu6G+8TJ+AwbrMz7tvzqO385cgSSx86zLPd0f2L9TgN92Kd9MDZ5k67Sw//m//c8//QdeP9yI4sbOHrXcCb3XlB4IPRp+YJKlvFYjUyMSaYU5cE3MHjEOpOwo6XF3NIc9JTui6OEHaWL/V1VX1mf/5B6n6fKE/OmcD7b7xz93ZIf+tIf7pInGux39UxqovsN/+vPuezyAIfai+/Of/9TVdf+v3vfv/v0/9Pp///Lu1pPntx/DWT6Vif2lGsJfJ9E1qecIubyGR5SZ9AWQsb+ctzn+1YmYqmr+spdIKaKlkTKlUmisDE4z0jFOifMSfjNwSpjaUWb3R6rEXimLCCOaSsz1/i/wM209VPqvcoEzVHfaRPXRbP35L0n7/bUXhan+emqEsk8f4pK8rYRy5uMneXUPPXr95h378cmjm++f3735hN1/cPftq+f3H71mL8gb+u4dZuz1w9e3Xz3nd97cZR/uvP/xL/+RUvv1rh9uWHlDgA6l/CDhoopIKnd7aZThOxB0I9hB6T2oBCsO+6M8pgRus9cHDfJv5NHu+P4Xyz++yj/BFCf55/v9H/L/Pa6fyf+ZNn6+AsBKUIUNJhrT3RFbrI5CogM6iiPYDSOFpobtFQHJx/BXzXYUay75Xhm201R8rgLgn1QAH+48ePPuzvPHDx9RCv+/efzo4QP2+u2Tu+9v0lvk7pOHt8izx6/voTf8p8f38INnz+7fuvk7VwAn+SecyN1xBxKNETUKa0Ep2YsDSD6XitiDBOVgkAEdbo8K7axgIPgHRiwRABHML5Z/8jf7jy7yT/6Q/+9x/QfK/56gTymAd+juT8+fvSGPyOP3HN9F995hegvdvv/u4WOGn7979CN6+Zphchvjh89fP3qCXj5kv3MF8MONvr2BMAA3rlNXa6S4sanedkfsURpiDSc7JuVeATQ/qt2RMAzwTQMEoHt2kKlr2+7r2X8Kkg/yjzhHf8j/97j+E+Wffkr87z9+dv8OffzhHb79/PHT+7fuv7v19Dknz5/CHz99uHfz1u3bH3588JC+enf7zk+P7798/vx3TwDA/uMb8pj60xklJcEKCaGxQTuqOFF7DrTtqHfiuJNIcK4IOxwMksYyyY+Wo6NhEv9i+d99xP8UsWT/yY7+If/f4/qZ/B/+QfjRFuGXeyKMQqfZBJZLQuRew/nZM2D2CKjjzlJLDwe1k4zaPUi9FBK+gUp5AJvC0OcKfyr1++fCz5+z54/vf3j97smTZy+ffrj58NEr/OHdu5fk7fP7N/nN53fe3n7x9sntW/zWs7f0zYv7TxD7vQv/ny7ynyZV4f3BiAMCBECpVpojKYg6SqZA1A3iaZg8tVoyfjgQTQ4HtjOAA3bmuOPi6/n/0mykJP8I/vkP+f8O18/tP/pHDfDb9P99UgN8eH+LPbv/6vGDu08e32Uv7r388OjdzZf3nzx7guFfntzjL2/fuv3i4Z1778nNp6/xG/bww+8c/V/kn9KdtUSLgzVmz6lUinJjKMEWmYPZCwpYjQKk28N2pq9QLfZSH5k2ih336PgV8f/F/8/QH/7/73L9J+L/T/r/7jy59ZTgly/uv3rN7n/gb+/gm3d+ZE8fvX///P1Tju4+fYkePr3z4/MfXzx78eLWw3vk3tPfOwT44Ua0N4gRsIUE8d0esL2kWlJr8A42je33yh7hl2QHIjVnh72lyAjgBGR/JEAZBFdfMf53xf9/+P+/0/X/J/v/9Pa754/vkPuEvH3w6gF7+PjBy/cPX74GKf9Abz9/+voBuXP79tu3r1/cpg9+unfr3otXL3/v4n+Wfw4ybgUGkM8QWHRQzVan/UKIW8pI6km2P8IO4r0SzDJK9wb+J8eDpQAEyC/G/+hv/J+T/Sn+j//g/9/l+gf+/3L31+tL9kVgQB1VCgkduQbrfpp5YBgoAKqA04HEK2QlFloIm3AjBXhA9+SwA1CAQCdQ9dnaAONPaYOXN28+/UBevMZP77x89QLfJfzdrQ+3H798+PDR25v3b919TNBdcvclevDq3vv3b98/oM9u/w7ZwA83kLwhFT9YIPZqbxnbiz3ZIy4lwAG5sxrAgd5LZc2B7XcHekhQQek9lZRRjvdMH9jXk38Kkp/kHwjAH/L/Pa6f2/+U/vP+09lAhy3yn2SbWYKkPaijOYoDEIKjtIzbvTyg1AYS7eAdYE52B+Cbe2bkgYKOoEQlL+Fn+wPJJ9HAgwdv3714hN/8+P45eURvk5/wu2evHlLQBy+fPXx+8/GDJw9+fPDu7YMHr989u0nYo6eY/i7l38sbFpT2kQEh22GrJOB8loYZkR0TViHB6UFqhehhr/fsACAuzZc9Kro/SgJaQxLyS+V/z/+W/7M72X/C+B/y/z2un8n/yeC//6T5/02KP/2k+P/442P06BV7CVaePX7+8MMd/uodoz/euffk7bv3L2++u/fo9p13j1/Rm2+f/PTk1osfbz+59XskAz/csMsNpimTgglxhJ3Ya8rN3pjjQVisAA2AIkjjmoU6KCpS1dgx5QSivRApDRhwgf2a/j92sv/0D/n/Ptd/ov/vk/H/N+T2w5e33z68hfDjF6/5rQcv37x9fuvV25d3nzx9dvsndu/+6xcvHr388e37l3cx+sDJvZu/R5n/+fXDDZbfUHuORaqCAh1ttCWa2D0Vysj9nu8tNVKm8ctaKKrgPfK404Tsd/yIQFqptPor8n/Cz/afsj/k/3tc/+n4//DJYMBt/vSnZ++ev3nw/vm7m88f3Xv04sHN1/ztzdv8/a03b+4//vD2wZP7b356R54/f/P25qNnT168+l3i/7W8IawGgH/UJnXDJPvDXhi+M8D2gQ4YhgDjC5rcg4LIg9ntiUFMEqRhD/eYg2b4ivn/HJ/8/3j3B///Ltd/oP2n/FMi/5w/uP3T05tvnt19/ePzlx+evSd3b959e//tj/jF7Vtvnt68/fAmu/fyLn/yjOBHL9mtW6+f/2H/Fb+R4HzK5jFE7C3TEgTSHAS8tFhYc1RKcWGQVBypHdX4AHu721GJ9xTAAACAr5j/d+H/HP+R//Ndrp/L/5cI/84ATtwhtD8ohWxCkZTtLNrtbQoD0KMW+qCPRkslkJQMhF9zAAQUoYPChLPP9vd/EvzTm3de3nv37Kd379+8pY/5+1dvX/x0+/a9D6/e3bn96MVPd249/PDwEf7p/a33j+nbZ4+e3Xz15ndo7//xOsm/ZoD2iaX0aLmVHKd6H8YJ1SkbQHKlsN6pI041gkKKg0YUYwv7riw7IqvU15P/a/4PoIo/5P97XP9p+b/HT+L9u28e/PT8yeO799/c/RGs/Y/40eObL97d+nDzA3l25+6dd0+fvHn49g29e+fx+wev6Pu3b+69+r0b/z8l+e+aGzol9XDMjWKUH9nBYia42SPDGAA5zCSlAOCOKT5gEKaYKUT0AQSWHw/A5X55/G//N/knSf4RY3/k/32X62fyT/4+/v+F6UDfPQHgk4Dg3tO3D+8+e07oPfru5r3n7Dl6/urxg4d33t169vLp+zfPn9Cf7rwir+Aj0rv3nt598OrB71Ah/HDDNjfU3hy41MxQCwSNc2J3EqcR0EAIDgds9H4npNwLahPP0+SYUoUJQzt2ZBz0wFfk/xf/H/0j/+/7XP+B/P/TCYCIP/qJvkGMP2Tk5k+v7rC3d5++xvfevnp2/9Xzn+69+PHmS37v1p3b7+6/evP4znP0gf70e6cAP9xophvA1ygxHAuy36sU6bdWHg0CMSd7eGEwPiLJ9kLtxdHAK8rYHtkdT90A5N7+Yvv/8/q//dn/j/6I/32X61/g/98m//+k8D/ht0Hk775gz1/yx7ffPXvw9s7D9/eesDuAO24/JYzfffziw11+5zZ+yl6+fPz+LX/9exf+P13kHx/3mB2UkUajo0LqwEGhIyO4EowdLZJkR/eY7+AdUu/1TiN9AJ0upDZGANX7ivn/bAfvS03+/j/2rrW5dSO55heJMz3vjwAIkiABEi8CBL5szTNbTqoSZzfZeH99BpRrr3xddPmaCr2y2JKKVSQ/aXC6T/d0n37W/x9if6T+/+f837fby+pvZIWxilzfOgAdfMzyI7mn3PCYpHl0FQJBzFEkrs7dUoIspQqiQ3cR1QHeFf8Ar/p/7Fn/f4jdr/8nrPVOiEBEJIhaM62FU4gQ0Ap5ZBVaxPxt8CEyfqesVU4pYWOuz0SID1J4v/YfSo+XfOympD/u0/44iaLY7w6Hw1jxhKVDW8+nQ0eHhsy856TrIf2MHf8/tZfVv/7HSmGGDbGSY8kRliQmb0HSwEXM2/QiDsSMD44zh8EQqh11gVMt4teWrbThfv2vN/n/6/wPevb/PcY+YP7Pb8p/pXuasuYk2o7VLIKd50NZkC1U5WF3Li8i2VzylHTZvOvOdGhF110+uwO44p/7mMdHH228pSpSucANMUZoj6NncJwjsNGbc6ejR9AyUj1sRDxa4pSMr3B//88X/V+Kr/yfoCf+H2Jv8H/V4f72jr9/nvLfOHTFVgxVcboc+u5Ax0Q0m/7QDnU5XcruOHbroctPsB62RQ9jVa4/ffvPov/nVijiLSAhDZYoRBoYQa5As5jJMZABEUwlwY4IHzRnitH4AZJc0eCQJsze3/9Dv8R//sr/4Tn/+xD7gPEfI3mzBrgFfmLZntGyBJ5PJ5FVp5Sed+1xLZpuS3M+Hbo2Z1U7j4zxvJ0+OQG44l9prhUEQi1mcunmMMrEVH9RBOaI84AMcpH1E4SYBhOcVUEasjgHuhzpe87/MoBX/b+n/u9D7Gf5//STcYBvZgMhUCOBUmQEUImVl5oSLA0LoJSkNBJJbiVTgSqmsJPcIiWlRgK8thT59+v/n8rklDJIqiRhpNi0NDk39aU7pGwiWbvZ1lmXdeW0zYngx+FYF8UnvP6P+P/zDyvFicECEaM8WzAfsANkNI2wR6BNiAZcKaGJ9xTFfzPmhmlliAWJQNw9//Mm/wd2zf+5ePb/PMQ+YPy/PfM7bbf1pSrzeprPfV1lMymypO0vbNrxdK5ox2dG0rGZarYdy3LYQ/4JIf8Te1n95btVYCienNaIS6pjuq98pPUEWaKRAu4wivk+YlgwK6QiQJnHkadjIaniwr5D/y981f8P7Mn/H2N/pPu/jUj2m+2xupxLsS2HM5T0wNi6KFl3oOJQs0vRz8PIx/VhgpQdk0Px2eH/iv/ojzV3MbFXlsWU3jHklcNKmOCDiphnnGgXwFlOeVBCkUgFFNLUC05QsHfrf/xc/489538fYx+v/ndbAbxPyHlg52kNF9pMKZtPebY9dvlmmOexyknfz5t9td2cKl6uy3QDw/mJ/9Vf/7JyyDoVAqdSgVWYxozMeiQ4FkEGunT6BKSD5y4g8JQLv+z/ohw7buLX4W79/zf9/3Dt/yeMP/t/H2Jfzf+96f//uTv4VXTABAiChWCRNyoSSmW4Z54Si5cmcs0FaM+k0vaaPy7XS6+3yPEVITDmmxsCb94GTsl2zPoD35Ak39GkLaddsR8PdVLCWtTNad+KtSjKqqzGHg6Hnu6Sz1cMvOLfS6OAEWkwBQHgnWegg9WR+yuujGNS+ujDGSHxUA21wTIjI/HXDvHoJuAd9X/Ya/8/f9b/HmMfMP+/3QC0G4/N+TKIIblcjjMt8/V+PLGurvt8Om6bdrhkZXtKz4ehyTmtIpv97OX/iP8fYEWEJMQwZhhlAYyDGPWJ5IYJb3UAacEwiMFfk3iY0ZsDaCUxFQww1djc3///tv/vVf/jqf//GHvm/7/3Cfy+dsV/TLqvk7daCs2MjaTNUU9jjGfcOR+WDyViOnIELxFGwhLltNBKWWZZ8OZd63/ouv8HnvH/IfYB8X8z/PeXvEu3m/jszO1QdruN6PY0H8ThQjb5pamKyzzm26m/DDvIqiOfsu0T/yv2nyuPjAbqvZdyUQCWUjiONZJUUoER5tYaLyLjN4HGI4scQVqDjBDaLMohcP/+7y/4F/yKf/rc//kY+0X8/6r6H2YUAqORCIJ2wWCihGWEBY05X5JEoeKvjlkltco6qZfZckGkwkFQ4b9dAeS2/NfQnvNanLb1lO/qBMqmm0R7rutxfRqbfuqKctyVFEpop4LV9fYS337iH/5tFTM4EEjxIDgNYdnxF52zcIClI0QxoUWkBMyj6BMi+CNiAQXuCWikVJD4/vz/C/6xeNX/gGf97yH2AeP/bf5fbJrm2AK9bCuxnpLLPGTbors0p/UJ4k81rFOyJe1mZklfzvuizp74X/DPlBLLIg9gaBEBRfFoJNdGKArCael0TA1iSHZk2QOkuOcSpFsKtnrZACLu3//1Rv/v2v8HjD/v/x9iH23+H26y/0NGqorP0DbdOPXn/tCk0B03pMr6os332Vgk8/lM1hWkGUA6zzP/7MW/f/kR/0JG3iaXyX8RMPFWMW6ALypfmLHlzkaSAIs2P3PSBxQduAkgpVea44DY3fin/Av/f+3/BXjy/4fY1/pfXV0W/Z+6Ys7/wQiO5+pPXZ9s8265bvtNI8LEGqyt0iSowGNUkZbi61vELstlnGBMSBMckj6mExS5yBrip1IuQyjWfquTELcvBZvTLrusyXqsGmgqStty3+ZzvZ+P631dVdmwOfL6cjrX2XnbpcfuPNA/tJe44l8GZriN5xDjvyQMYvLGlss9zHWQSsWovyz780BwhKb0NlDljVIGRKAU9P37f9/of9JX/D/j/2Psw+l/3tz3d6ovWTke67yk59P+sD/V62Q8rQ9wHvbH41huIqkkfJgaXrVlz4qab//QyP519rL6m1sxjEMkbs4RhYNSkdtjh7g03EvgGhmJSUzshKOaaxk9AyivPTUECcQ8+Pvn/77M/4J4nf/Bz/6/h9jH6/+DmxM/e9hmUPQJy4v6UrKi5Pt9xcVmk2yKY9awpj8km3lLs9N5IHDIBw6f3gO8rH74YYWRMVhRIbXkUgS51PikEpYaLqLXZjb+YS8iA2BLX2B0BIgwE7MAazVi7u75/zf7fyIDeJ3/e+r/PMTeef+fWiSiTYQ+uEgMnZaRKErsuUCaKqspRxwClULLQOIhK4WJlZ4v8x4acfsbZoFvMv19Sko+TtmwLkZyhm3SAN+Q6XjkjDf5rmDlsdxfJiY2h2rX854WzSf0Bi+r//rvlY8MznkcjwPoUt4PUoCzCDlLFAK01AYjAzCIeq+JEpgYQbAPygXnQL4D/ydf9//SZ/3/MfYR+/9uEoB1mVaUtPW26/l2FuOaJOtI9/fTdJoqAXnVQlGtm1NTH+s6LTZ0U332C4DI//+6ssQtcz6MGxxTbw0mEnuuwcYnIiJXai2NpSE6aOohRA4Qj5Eop6KD4JJAuF//54v+BxP0mv/TJ/9/iH1E/MPNG8AsZ8e5betu18I4zGXa7k6HaYSpuuR5kpEdb6e26SlhQ0+mGsbu8MkdwBX/HElHgsYWYRPPUSsfiRnHhDIkuCacgjFIGykhIOo8scuEDjEAGsfUwd0///9l/gf/WP/Dz/7fh9gb/JOv0/8PVgAc9gOhdbM7QwwjaU6zrpu6TQlkPJP0PGa7ZNNe9smx54dNwtKW9vknJPxf2cuK6ZWNcV04TWRQ8cQo5TaCfNn57WPGRqhni3yLwxy8Qxh7gwkxREiHmBYe2XfU/6Mcnvs/H2n36//+8/T/1Jd9eTydkuGQN6yp8yZN5u15OontlJcxiJ2H6BDSQ9aLHkZRbKrN0wG8rAisJBXMRSZmqMcmBnRt4tmYCEMHi/YvNoRzS2LsVwwW6SZMA7fcGWc1sur++t/b+X9OXvf/PPH/EPsj9f9V2eV0WNMtpeOu2/HisGunou1jlj+z7FT1O7rOsnHs64ztzpt0U3ftJ2f/C/7Nv68IssFTuqi0kwhVwZGgwTKlg2eUc48Qcd5arAUgJGJmB8YtRI4sKUP0F/8P+H/q/z7GnvH/9z6B39deVv/rVwA8kn0W8R+8YWB1wN5R5RE23AamjKRI+XiSXMSwj7yMR2msZpIy7DxD71f/i3EfXuP/M/9/iH3E+h9WN0sANCvabCxSIIe6F+muHcZT2o1tXlbH7Mw3276u920zTm1OYBZ0k3xyBhDx/7dVYFQQH7gPGC9LWRalfxyPiLhFzEUjDdpKCJjEnEAEHyyOJ0oU1RGuXtyv//3m/p8KdN3/Bc/7/4fYR9f/5Te1wM/J3DSJqPZQlet02J27wwhkzrfQV2kr9jRJ+Ho7dPMlY8d9Up6r9Sf0BS+r//ErjpWz1rIgwKHgcBCBq2WEUxtJpA5ExMDvkcaRsUFwIAyyTi/zfyy6/vec/2f4ev9Pox964v8R9vH6/yi/hfi0Om3hMLVwnPm066fhtOanHsqCsFQ05VnAVBQzKcQlS8W6PE3pZ4/+C/7//v2KBrKU/sAgrDgYH09LhmXFH+KBaa2o4hz76NaXSSBEsWMScxTEMtelGLt//v+N/hcR1/1fT/2fx9hH5P83RwC3h+N2zQ7zhWSnQ7VNt5foEgQ9VfHlPG+SNMvmZlew7pKtz4dtezpNn90BvKz+/N2KaKOpwDy+MotVcIFIISPaFzkAvyzjE8Zap2IqIBBiwRBPKSjrgkSE8bv1P9/0/wC+9v8S8pz/eYh9RPz/wgQApXW6O53Ysc7rtkw322QczpTmWd9XU3KuqpIc5zVN1/vLftc1iyrg53YAL6vvvl85rTW1zhEJhoILXhljOdfWaxPDvFWSYB9js3FUK0aYURQti4AjY5BCufv3/7y5/7/u/3ju/36UfTX/90b/9zdeB3ATIQ/OesoYt1wuqr+IIeulsiY+VhCTfi0YUYhB0DZYYgKHGGdY8AzYb9D/vVkBmEixK5LkMO0GXq0p40UNQ7HmczH2h0KMJ7YjeVKy5rDumjKtuvnzeYOX1fd/X7EYdZkXxihiHWVYuhjpleDxzEAuu4Bi8LfRpwsJ0XHT6My1cNErOM+jixD363++qf8heNX/ffL/h9iHm/+9GfsHsjuxltGyuJz5vkrHnJO23rWEQS2GNqn2eZcRfs632aao86qZxae//fsR/xHKHntGyNLTjzChxnATqZpG1FiGKZIoOvXFaS/j/4qBjAzAS8SdJlyAuDv+f8n/yev9P6ZP/c+H2G39f0D0a4/wjyuBX3QJjixtYRIThr33SBPL47PDpAhLK1mMKdhYhQCboFDwgsRnarl8MsHx+JSA+Ga1j5sjgBH0p3Yau3U3J/UIx6IiXdaUVdnsRkHEeti33WFdrat2PmzXzaaodp+NAMT8/y+rmMszBkraRfuX/B9719rkuHVc/YuG9/34CBIACRIAQQIkAXxx3WdKTsVKqWwn/vfpy5G9o1XoaDNTLM2SvSqttKS+6E53n9OP01YgIG4ueAseTqlIlz9VQD597IC7AcNLt8HhO946gADSfOT8L3/t/4mn/9/Fvqf5v9OBTEO966Zy153Os1gt1/V6KbLzakVLMV6y1bqQsmUFJ6Kcj1PVPhHAy+LfxQJovHY0YImj1JFyBFAuKojgFF5MCeIAvAFv00EyJXGqFULIhkeHL8ngRHiv/2P5Bv+/5v8n/7+PffD+v/HGiMiIjcrpoI3SNGog+DJiqwjSabADvoG1QMqoiEWwiqMgOHOJJHwzHRA3m4HdqaPdbt0WOyZ6kdPLNG/FlLNLMQnWbsd6c94sy/pSbMV2WGdDXstHy/3Jrv6PFTIRUQQPFZFRgVkeo5ERXifROhxcSHebtPdYA27D0RDCTGJ40nmt33//88v9X4Gu+/9CPPd/72Kfsf5/0+fZ3FzKrFtPG9me24FJRnMx8OV6s8u6QzUP3flU9kUrtusmy3nV1MdHBwBX/1dYUGBjLul8cxEAmDGKg2YeCAAEaQRhwHJsOUFSkqTOQQXB4iroqr1W79b/+JL/OafX+7/ymf/vY588/7Pbx0Al2TXieNqLpTythzXbdEfR7rN8R8h5LtaneUOW52Ip+Xnu5uVW5P0jxoKr/4PnATujQVmJtE5VGqxTRUZarQPXSa1JEPgUoH8kxmnJpPeWSxrTNTD+bv7/pv7H2VX/I40BPf3/DvZd1/+66jgOx3pe76eiH9fzaaw72g7NenuocrE+dTkdu6nq5XhuabHbErl5tBjwsjBhESg16WRLFAxQAMEGS4cJN/Ac1AF+M0RwDf+oGSYI/th44anXzhvOtfLv1//6Mv8LAOA6//O8/3Mf+57qf6WYW1q2rC7ndZtRJpf7eZogo4hurvKD3JfjOGwzNu/GmQu2GZr5ESn/L+xl8V98IayyKqExCNjYaIkUjWnpFwMsM0n9y6Zx4ICod0ETxYwgilMnHUmNA8s+cP4Xo1f9L/Hs/9/FPiP/vzkCQIoCHH8uRFFmS7pb1ny7GhtRH+dyPB3O9WVdy67a7lu2rqah3kvSPVq+/9qu/m8QhGujlRMaGcWcAFfHxnLuIwJaJmOa8yeBAU7AUQjCcWSA2xCDh1aMvF//+63+56v+11P/9z72Cf3/9sqf3I/d3DRykGK3zApOx80xH4+tnGdBziLrq8s4bafzYT1U5fmw3A7dowMA4P8/LEya06SQ3iGbq2CYFUDzY5QWUF0aAtaYp4FObVRQXgSHpcKA4SjXKN1wfH/9/8v8n6TX/T8kn/n/Lvbp5v9ukv1x6htOONssSZ1vt1l2JGW36pqm2I7p3Adt6m4+brOBs5pXQz/u+0d3/j8k//+RLrABmI/A89OZb4jhFlEeeBL6R0g6gP+GiBAlIH7LAPfDA7PoMfKWhMi9erf+B/mi/4le5385f+7/3MXe7v9/yPy/UYY5jCxyUXPPhAceDrkeGwCNmkvhAwlB8hiolpH6gClnNCAJYUNoR785IJCb54Arnq1p3Up27i7FVK1of5xp25FL0cyyPW/gk4M4NpvNilS8IcPE8sdjAy+L//xxoa0IBt7EMgr+jpxzNDX7HU5h20UnEKYhCGslsTEm99RcOKK0cZgo9e79vy/6H/zn/j/8wDz9/x72Fv//Qv7j1+7/mxqAIrWLBZDHkJp9ihpiuLEaaCOHH6sYlYjwaer+CZeyjSQ+OO/TeDk1AD6/uQF4cxm46/dFIfNG7vtNJQXdXZZjV9PlZbnJK5Kvdl0LdLMSDWvOZTXsdsUj3gN7WfzH3xdORBmA3guGFdPpXAu4o8KMKXg+ZdM5RoKjChDPgb85ZIwmAaJ75CimF/7Q+b/X+1/P/d/72Af3/+8u/3NTCuwyzfusE3O5qZtJZkWeye58yupC0sOummXZHqdlfxw5X/J8ZNtdUT4iHXhZ/OVvCyyMch4eJXgg4wDJhIrwfhYrgG7A7AQQgsgdZGUdMIRuA9mfp9Ng2iBnzbv3f97e//65/4ee+f8u9lX//3d//5vfzPeX3WVe7Sg9Fpti24tutxtWZU4YYZ0oN/KcFW0umxOHP86Gbpg4f0iH/8peFn//y0IQoYHXc8NEoFbp6ID5B2KCTA3BYJnXQPkZo54ipUkqAngXrXE6fU28f/+Hfs3/JX32/+9in7D+j2/v+81yzmi3nIjcFhfaHPhufyA7sunz6tJmEBouZHkqBK/aaZVlGSfZA0L+X9jV/602gnJso2OJ7FuhhQGaFnjEgTlqkQZygKUHVABcjXkMkd4biO3cYsTs+/X/3+z/4lf9D/Gc/7uLfUL/pzchwHResbrst6ci749nvpqqC83OgpU1mQWr9ofu3Iglu/CabUmX19PMn/7/pz8vcPBaYgZUPjoEPECioCjkeSD+jlKLBTfpKHgi/A4IQNoETIu6Ju0HGiLer//9xv9f9b+pfPb/72Kf0P9vDwDmXVX0bTGUw2l1bsmJz6LLRUXOHSDWjMuxJvt9TuuBXYoRCALEgEenAFf/J04q6TBHkaPAkQoOCIDVGsA9u44DqQCsLmBrDbLEWGaS9E/AJDAOn757/u9N/f/n+V/xxP/3sc+u/61uDgNOdbZfAsJvAOfTqjyy7HToxn635BNdHct1t+pXfT2tCypFe267qnrEeYCXxX+7hVIqeGKQitZxLwnlInB4FpmOtvNoBHworWJee+8hnlPOgQcoFyOOCjz2A/U/XvM/Q+w5/3MX+3z637flfyuynInID21Fy10xdbvDvJvrcRxZ1x1W1X4km6o854fjVNd8K0dC6AN6/C/t6v9IQlC2lIJLYxXSfC/nyCNEVZrmAnbgrDHA/rVVnmqWVLrg2/CAQP8jIIeP3P9/vf/53P+7k31C/M9upnzOhoLMJC/7Xkz1ieR7np3pnot8c9hMHfxUHZd5z5p6O52GvM/y4uEPAL4s/vbDgpGApBQyshhjggIOGx5RyvIMsxCpINZ6HwAPUO0UdcARlOFc6sAUUR+o/8nJq/4P48/+313sX/T/fpfzv+Lm+e9+apbnfNzKhowZF4fNejXRjm6P+1GI4zyM67xst2vZsMOuvxxrVj2c2N//Yi+LP8eFw/CKNgBFozFahcDZiWARO49kMDYqYzBxwXDlOSU+KBVl8PAfaC0oQIAP1P9m1/0fRp71//vYd6D/fXMAWJTHcSZlPpRlzUnXknxVkGw9jIe8qjLC1lWx3BdsM01HiBaZGKr9w0WEq/9LSh1RyhOI4xZLxzCgOHgmHMnrjq8mniBhkvQvvCcjUtNAMPzmmYr0A+9/Af5P87/g/k/9z7vY93T/t1o2cp9v+m6uhnM3tstuPNSrU06yZX/Kj0eybddl352qQ15P7fa0qquH8/ev7WXxb2ZBiTGR0gAYTZo0AUydQCyGyASOBnMM0cE55YKDnM+tlERB6mcpqBuAfO++//1m/4fiK/6Xz/m/+9jt/P9rOZDfVA60BJkoTfSQ3h32kSFLLQfsjwFdciYhCngFQCAaY4IBAJnUJoAWWMWwjsF9c/6/SQgO5LAdGc8YKcZV2V/IZuiWdZWT9tKSYZ+XRT+zJieyIIc24x1pdo83DfCy4D8tODg8BWhvMLVOwN9IehWAaUgSYR02UokAYI1jy6iHoM4Vp0obzgwDOEc+sP7HGL7e/8NP/c+72Ces/93W+9rxS7Y+NN2O7Ghz7Pnh0O5nfmnKLd2SrsyOnJ4JL7vmwrksZ0JX28fz+F/ay4L+sNAIcSwNxUx6ySKxJAATs1oacH9Po1EQv3kgTJOoOOB+rAjVWHnrtPTu/f7/9v73q/+TJ/6/i/2L/f/f5/w/uuX82wPNV8t6IH3OelF2PNseWb/LBSv4tOmbUvBhW4kyO+9OrJvzeXl4dOf/w8/+j41VxCntcBrqF0qRtA2oVYhRQjiP3gFxo1YoCA0Ya2WQxpLBkwfkkfLv7/9/yf/89f4Pl0/8fxf7hPn/9s7f3C+bY15lpBDi1A8bWa+GbT4fBb0U+1NxaY5d323aNju1lThuTqNoH70A8LL4608LYy2OJBhgayES4GHYG8M8Z85HRzwhxmhnAAIY5LzGieBpg2xaCXAQOD7y/p8U1/o/Q8/6/13svf0/zBmJnDGDCfz4WEy1dElK1mAhlHROavjLEBKY084rE5GlErgjjkk56tv7f+Qm+K+aphCtOI381J8HfjqJeSZ8f+SnZhjlZS63/fo8MVqOQ7Y+y322flb/fvZ/l+5/CMy5JkFS67gRxKdszwDmp5ZfUAR7LLggELSTBCgHJCcClfDU6v36f2/0vxm7zv8g+sz/d7HvWv/7ef/v/7SXBYsLo+A9PHg3oZ5YpqUkXLHgZFDYpBN/ShAkIXADJWAKwoDDkgjkgo1MBP2h87+cXO9/yGf97y72CfW/b87/DmPRL9clIWw+nut+U8p+y4qz3I20LMZDU43zpVhPw3jekFXTimn1ePe+v7aXReALxpEEN1fCRMck9zYd9QqesUASAxAQCxSkeUsBx0XFuDRYeXhxzIDFGfbu+V/C3uj/vup/oqf/38W+1v95AwB+pQD0G9N/5IhH7gOQfxWEhRgAnD8NABJsgAoELaRDwA7SjenAfNCYMWxZ2jUJRH1zRRDY6s2IkC8P62xMZb/ukPf1mO/ajmwyUu0O7a6ny3Zuxy4/Tll9Js1J7vNi/2A1wZfFT39feERSZk+HfQL87wSsz5GNFikjBTcOvB+cP9381BZeiDkedFBcKmACKAmAf2T973r/l5Kn/ud97BPW/57z/x9oV//nSc5bAzyDX9J6AegsBhMMTY0/YGQEcSu4JSJaKwIwOIsQRoAULLIOuw+s/3P8D/3fZ/3vLvYJ/f+p//GBdvV/ZCHhS5pUwJiy+NoFxMSnmiC+zuLRtJenPGWGaqPwtf4PqM1QrqJC777//cb/f87/iD73f+9in9D/1c2B/4mc6qo6tkO1XIp5V46ry2mq6THrLnl9OG+2w2Wq5u252h2Xy/N4PE3t0/9//NOCGO2A7AcbeFJkgOwbVCQaSecUwoExoGaOQFAwEAqMZcEbpwwF6B+QQfzd/B84/z/7f0S+7v8/9T/uYl/r//ddXQ1/7Ku5+EcFoD01f+yHbF30Kff+vyqEVHqAjJhBQCCAKhWlimutaGoASAVBn2CniYkkRo88sgTFVDSAfxFYaP/NM0Lk5oTApuRktc5WsqzYfn260JKv9mKXn1uy76uiXJ7nemTN+txLUS3L455X33eEuPo/xw4LjyQOVEJa54ZjYQDpUwS+HjgKMmL4EEsvIo1J+ht5IAcRwgNh4f36/2/uf1JEnvc/72jfk/7HpjhPY3/o5BJ8mazzrl5npF9lUznsVmK56voqk3zTLU8bvm2a9e78nTv3b7CXxV9/XMgEAJxnjqfhfkGMI1JopI2XTnrmEU+DwZg4aZ0l6UkNYyk2p2FBrd+v//el/0eu+3/0f9i7tiW3keS6XyTWLevyCBAgCRLgBSAIAm91tccbtmPDE5bn753o1lraGXPCmu7lukXmQ0sh9VvhZJ1TmXkS5LP/9y7xAet/N+f/nvW/7w/Ev1sww4UmeOlLEmeib1y0Rji89AEzAWBK55TOxh/RelD4j1JrSyORyNO0IfQd/f+++H/S5/zPfeLp//fo/n+If6FRatFgFNNCRRYDSn6GgAyeBCdlYLP/FzM6ubmdE9O842A1p8JFcCgb3pH/f+n/g2f9/z7xI/H/bd4d+qK+Zs20q2G93fN9U7fry3Kzb9Sx3OUnKMb9tBnrY3ndbNV0frRq/2/j0+KXtHCOURdRdFOv57KfclERq11MIgVnTUDR74RE8AOdDVusTygJ8Jfn7l/h3l7//8r/4cX/7+n/ea/4gPz/2f/3jvFp8U8/LYygKkUvrLNUpwhaBisdpgKkbnEma0xapx1TUs9VAaq5g6DsbBoUUAG82f/jf9H/9In/u8QHxP9N/V+e+/q0brLz6bw6sqaSUw3HleLDuu/YatdturEYz2y/Vs1ZHQqY1MO3/7ziXxuqqLVI8KWRQoYowXlNeCRzN6DnL7PBUaCWY3jMMfgExllhCZI6gzLvHfGvXv0/QD7f/+8SH4//C3nz/f/SZ0Vb13x1Htqdynh3rNh5Govd8tgPnB0E3xWyhumylId9N/b75on/xX/xxcuhUWO5897h5Y9pWXC86EHj4QkVtUqoB9jcBsTn6U2gAn9KpglyrQDmHft/X/HP4Dn/e5/4gP0/9OaTXyfPRc+Oo5DNqscPtezLbMyharLyLIuq3bcVmzjrL+xw3U0MNcFz/n/x+V8W2hGlowAXnNJqVvXeaOCMC6OEMwQJG54c9SEyhUyAMZuAphAUV2kmC+/Z//v6/i+e/P8+8RHxf5MAXMSyapdDlTO+O55VvmkvwyHvhrasm/2yl6v1+XjctqdhbEvOJiVW2RP/f/73RfAkgbIyzC4fMjiRrPJewpwAOEuBMIoZADm/YwzPjApmlFJCGLAKZcI7zv8AIfA6//N8/79LfET861v4b8bdet2zep1fxv4k8pVURwZjPzarXb3J8qbfrItmNzTVqSqay+FSPPt/F/zz4mWZp09WJ23xCtYO04CzDBIQjz+iBc6JpEHMvUBUpogpwsUIPnBptXvz/r9v93/yL/2/z/2fd4mPiP+bBYBJbYa6Ps/WPsVxs+qHXB53xRWKbi3LCaptfS2yZVZcr9V6Kdvt9SSe9/+ff15wyUPSRvtkkvaoBrwy0aPcd15yJ61zBLykLgknPKcQFehk8AeRswXI2/t/vvH/eeX/kj77/+4Sfwf/H6FcmL8QyTiZv6PAtYlzG7mWfh4zn0fJqFNAhdfMesXwixMec4UgIIP67nZ/fdMBvBr2x7VUy8NmyK9XdVmP1fFaboQqNtd23V04P3SHut7k+05O42bk+fBo+eDTwv+ysCQxJPjKSIPMnsfAuXSUc+DWSm60VcqbIO284SlSRQ2PNiWAFJMU4N+x/+dL/Z8LeOr/u8SPVP+bdux0WIupG7tOHPaH/FpxFP55o65Fv+37Gtiwz88dXMu+P1/Oq9P60ek/4v/nnxZUJ0HIvPkHb3siVNKKWrBGoNCnEqGeUPoHIhyXLBlvOZ+7A3VAUocqQbzZ//Nb/59X/U+f/r/3iR/C/+fmg8B23ZbTNoNTUUgmrjAqdSk2fcllP+0bnu2v9So/nQ/T8sT3Oa+abHiwjPCCf4S3EpoF4ucBPB8so57hFcwS3v7zIVlUBKgRqCRWakncvKyNeUa0SSK9vf//2/k/8eL/zdnz/r9LfLz6/23537XNenWoZQWi75d8fdkcmq1k+6ku+qGX2fo0qHKTXeCqxKo6yeVz/ce8/wcWBqzwVIFhJAkWU/JA5lK/4ERzZrzg82Ag1z7qBI5FieftAtOOBwEo1d+R/wvy6v/5nP+/Tzz5/z/6BP6x8Yp/G2X0yPZlYMZwMJZ7woAK4+acYDlxPCE5CEmCCAm1AISZKGjpk3DhPfd/KlAv+v+5/+8+8bv4/78t/JPWw/wQlELwNujkdWCI9mQpQ2WHUjIF4yzqSUFBp8R19JgrbHKA/+S+G/9wu/+3WyJ/Rw7Qw9St62s/1edqf1i2nWoHKNvdTnTZum4vRbXM6vxSnKZHe+77TbzgnzrQKirLmcO/CqoYJdpawlGsUWlckskqIXwIBDOFVRLPWSLZo0gUJMS38/9v6/8v/J/RJ/7vEh+w/sdvJoATP7TtUKJ6HJrrqTxuxmu+L9sr74qL7Neq7fK6qnZFo+rTNp/WO2CPngBe8M+FAadR5qukA3dm9gG2EfO5IUFbPECvqMG/MWuAWR+8dioGojjFfCHhHfv/kXO81P/Uc/7/PvHx9P/tif9Lvi2Xp+oC5UmeZT1WteyLCkS2Ltsi7+TAVwp1/0FmU10wyYbdw8Mf8f+fYoFkTRjqGXPBz9afVCmWEjCigXKFbB95P5cQrLUSbwnJLUMp4JWXqPwwXbwZ/+Jr/U+SV/7/7P+5S3zA+5+ymwX/ZQn7qW2P3aZlw2Wq83Zz2I0DG5trWWZLvpHt2J7OgsPlzMcjG7rdg2eAF/zrkKhUTMzLfIXQCbhwTARmk0iOkyRQtwkppQs6Wh0Q9ZYHypjXIJR5O/6p+h/8S8wFL+//T///u8Sv63/jzerf/0v7H3mz9LcvDz0ivM/Gtmmqcj2onBWn9XGvxiHLN7tRbo7XdbPOlufdpoCareARU8EL/pkF5ZzmkczjvIEFZW0UMRErU/AxREYccRE5geMQUsLMTkQU3AlLrHj7/p+v9z9QeNn/w57+H/eJj3j/05v2vnlb1w1fqm7Xbw+HXgzTEvhODf1qvynyDauzZbaFTMGy4+1VnXjz6A4AL/h3QA03nDhqpMSrHbOzMEwayh1j1PrEnSYoCoyIwYOS1AnqiFBaO0m4f0//f6Ze63/kWf+7S3xE/N/0/991bdlAw0WvRihX3XYUh5WC61RNW3GWzfmihmxQ3aHP2LS+ZEt5ffQC4KfFv35eWIVKH0ma0MIET21Qc/+WMUmrJJMixvKkAEAT5HUUYW/Aa6WNhsAljepd6/8v7//0qf/vEz9S/b8Tp76Vp7Vo101zkNlhnCqW9YflpbrmqxNb73fAp1Y244rzqhZt9/Djv6/4Zy8Wf0pH6gmiO4bAEdUJFQDi3xItZltOnpJy5sUMDEU/Jnidko9aqfjm+f9v/H//uv+LPed/7hK/0//7h7JBYpgNPIRAlOHBSSa0RHpgSYjaS4XCEjSdbV4ts5HNSSLhb/NgEgrQIPR3dwPcNAPo+5FP282mvZS7cjicMtidLxN047AdO7nsj1mmmrEYt3VbHDdy3KlH7AZ4vf+5NS5YAlqoeQQQ0zfQZISa+zmMkYHEeQzYUEe1FUwZC5jrrQ5xHtvi7+j/D1zB0//rjvHx6n+/s/+j4ofTuWCrfLMrTkpC228nsct3YzUW52oENW36JasVY0N/PWUiGx8Q8X8bnxZ/+Y8Fo1JGIEj6kaZ5Oj//EZI46GikR0QGwgWdT9MqLbzxnnNCGUvBzW1e79D/97X+h+TiBf/iWf+/S3xE/X/7zi+y9aU+bupLLatxbMflarXdDN0WltfToT+J9bBV+fGyF+2wUQPfqot88AeAV/wzpSTjfnb1pcHOC8BnSyBOSGAsMJIMZ9xiNuCU6uiCQQaAv+Gk4wIV3Hv2/3FFX/d/PfF/l/iQ+L8F/+N0OZxhlYntbO+7X/IVKv2uvHTXHlTfjZM47VajGqcha3iTZ5lsHhz+iP8kFzrZRMVsuu2U5VQ6Mr8HhsDn+j/jMgjK5p1/Aux80N5yLVEWUBrn5UDqPf1/vuh/8uz/vU98RPzfbP/ZyX0NZ9mWAg7d9prBBnnADnglWDOc8mJ/aEeQ3XUlVN7BOd81y0cXAJ8W9vOCUyVETAxhHZkiwKJACWBFxENK2hvmgDhLLQ1OJqpQFWBGsBpYoCBoePP+T/GV/ysuX/t/nvf/XeLX/j9/s//3ZeD/7ft/AT+feWdEkMLQGKJUnPMgEvFaz9+XMgrZpcRPK+AtQ51zNFIByoTguDP8u5uC2K0EcWbL4SiLcVVC1naH0/LS5OVl3MsCCjio0ygvm24tqm5bCa7W7bavf/AE8Wnxy+cFcB4B8zXMnr/UI9SjpwxPZx4AQLRzJAgsUSYJB8kN9VSkQA3EpBxT7s31/2/8v+Sr/wd/7v+6T/wd/L+oUTL42TU6uKhFkiyqyFVQxoVECGMpiUgTzENk85opwryXVOP5G694TN9dArjZDzC0fctXqmrOkO+6KeuKZj9dTjuojs1wydSmUE3eVFlVlvUe8jU/P1xB8NPis11QEaWxwnuEOWjiFWFglBZO0ghcR8bDXAiQSmBuVtJ6AlZrK1ElJNQCb+//I1/7f1/9vzg83//vEr/C/3ff7SRaHxHTVHvPEreUYgpPjNBkdXRg5g8nmBict8w5ieQ/qGQcMKY9F+q73X7Ezd4/UQ3ykh8lbEsAKLNLfzyuyuPhcN4NOc9O6lI2GVynadnAkQFr1g9v/vmnGf/s50UApwwgoKnxJglCLZ7jvPELWZjRsxk/N6jc8KBVtGF2d+KYLqRxNGDG9m/H/2/8/zABPPF/j/iR+n+mMZf7dbfblPWulMdVO22vWbuu9zXH/6lXql3my2NVrEaRNWd+kdX06M9/r/jnaW7nAYQ5s3jxw3yeWs86LPCoEZ9aKskUEdxE62bOZlWQnupoLNVg33H/D/7x0v/31P/3iQ/4/nd75keclqxuJDt1OSy7+pQftlJmRXWRcD12J3kRXbs81911u62WQ3aAQT16Avi0+LfPCwYgbQpGcUOQ9BsnkiMR9QDFY1JWmIjZXEdlFSJUp8QcaCCUURnwd8N78n+qXu9/+uT/d4lv8P+Hbv97839+s/YP3TB207ZUUhyv4zLPJFvl0zSulrC8gNiPzXI1rK8r0V/7phJZua8eHfx/mvH/zz8totVs9v7RHEW/BauQoyUXgwYUBnh+goBjLFhNnIyz5xdlPiSlmQqW4Sm84/wve+X/6rn/5z7xzvO/Nlgrk2BuLhshO9TIB2b/KJWo04wYlHpkNpEwkmirE5XR4U0SJQivtSfsu7nAzXRw7I/8uFvvy52QnSz4ME5bORZiKEcp9ttrvbls8lU9lFu5Pa+zc1GrR3wO+LQIf1lYLk1C+ceCl8QpQxSjgkprQMXkpFAhRjCUMW4Sij2HZE7yCAEMMgIj3lz/+63/D336/94nvsE/A/lHGIDyPgalElfU+tnmD7WhIbOUNCQSjx+TYuq/2bu25caRI+svEut+eQQJgARxJ0iQwFtdI2bHu+uY9Y69/vpNSBMedXdwottiMKwgUw9qid0vDZzMc7KyTroIL5LEXjunvdZysZfmMjrGfrjdf33851DTKmmS4dBf6ro6T1ladKRM1+WeZv1mztN5V2/mEz+wfG769ZHw7SNC/ouA+v/zCvhbwB4bYYJclnwqv1j8iBANXQ7+gBoQYTCPHISbj8tlIYNENPCXqOM23nD/Lyev+GdIPu//3CU+of7HV4/3D7OcE9qtJyL32ZnWPS/bnpRkN6TFuUnoITuT9SkTvGimTZIknCSPLgFeVv/75xUOwQD8gwjceq6EE4JAArACBSyoD5ToALzfumUjwOL0Sg2QACGFXxwBo79h//9N/zPIBE/83yM+Xv//ffr/h75tWD3W2ZrtN/t0PVdiX5Vs6te0OpcHXp56fj6lO7GZSbNt5G6bPzr8Af8yrKzWGNSXNZC1IQ1QhwJA3QYanBFeGS+Y8gH4P+g4gkjkkhslgaQzbi1zH8f/u/0/4m3/N33q/7vEp6z/Vx1An/4/PxrA/39ZBcUVZU5RFJ1HzCCQaChogag1WMSlMUOJExw56jFGKljHiQFxwAGwkX94/p/gd/h/8/+mT/5/l/im/v+zAYi/ZgPf1QDUDtFgAfrEM2K8UTpYhcMy6Me0M0wgQSJT0qhIKUNQeKhTQRBOOGhKd0szsLHtK941hMykbNuuzOWUyT7Pq900cn7s66kTPOfDicqG5X2X9I+2/OtPC/5/+mkVPPExApqpUDaigDyDp6J1tARJhS1TzLvA6HLzP9qArJeMM2Lh2cFH/OP+H+/wz97u/6Mn/79LvMf/l/O/344Dke9JAPDKmChN9FAZHPaRIUst5xFjoilnElSAX0ZLojEmGK0hMyhqF/vJ5Yp5cD98IHi1G3BidUbyrcgL2mey2ez4ccvGvulZVezaohrKPcnatB0vTbaegNOWzeORgZfVr/+3kpCIESQBygKRlClDnMeML3u+QNJRFkEeaKyt00FK7mR0ktugMQ+RaYDvLed/3/x/MZFP/N8j/mD+9/vgjpkJjnBNyLIdmjGLvfEUC1D2xAiFIo98OdqzAnIAsH5rLPwD0I3KYid+/MDvqvpPdylLD/uq7fbbpmzoOt8O9fmYkenIkzk9z+dT1ebFfpoLeazSeeT945X7b+Jl5cWK42WzpyNGRk6j4wYTF7ChDC8WTcveLxSUsgQSO2dMwsNl0SxyzsBj9u7j83/o3fn/a/1n8jn/c5f4bPM/5OrpX7mhdS1mcuiH83Q8Hct+TYYmp/XmWByy/eZcJPPpRNOarDeErOd5fnTvjyVeVr/8sjJ2GeOPmmkgbBLYGsfaU6uiJGrRAlZSDwQAOcaAsnEuVDRSM/iu4QN7w/l/Tvnb/l/21P93iU84/381A+RibmjesCqft00C2WXdztO0eFd2c5H2ss0vl+M+YXN5mblgu2P9iI5/X8bL6h//WMEjwxyYG/IW5Nuy0wsRhRlTylso8ILEAPkBGRLwsrbBWGUU8/C17Hg34sP+P7/7fzKKXvf/iKf/533i1v2/ey8AkehaNqDiUDG2blhz2ExFemh7OaS8P6/326JINkfSdzNNT22RNftTWhbt4RHPAl7xD/mZKkIDjwa4GcgAKoGyRR2CR0EbjYNiCtkQnI3GIu8jhS8utYtSCX1L/2/x6v/FsHji/y7x8f2/UDmWMyAGotH4aDHV0gGNiwYLoaRz8JZIbQgJi3OkVyYiKPsU6GSUTIZ/oQNw9bq/WM99th03hMqpzIZdlXeTpJuhPCTdeRb5hmf9ZqhzOSZ0oHOd7+kDIv7LeFn9VawgXQuo4yD+iZQucqe8QUhzv+z/MCD8LeRsrJVFRHDNMFMkUKkgGWBvsf9w/+/3+X9O387/sHz2/+4S7/D/2kmfvvjph8XAvef/2dV24JTn7HTO5JrSM7skY9/sZbErhnoo67pPztvdZc0OgktWplO/SfILecR2wMvqv/+yispgZDSQAMyQN9JowX2UkKlxFF4vbi2LKYiPTDLiiOWS02VfeJTc+eA+3v8nX/t/8af/533i8/l/X4d8QXZNSuoiL9PNet+NY50cUlKcLlXXA/zP5aFreXm+UDHNIAXGeuqf9X/Bv3eYOw5lXiosRaBWO4uUc1wDILE1joNMk8JZLANB2Eb4QUepQdtJHMxN/T/Zq/8ve+r/+8RnnP97+n/eLl5W4eeVosYzrxHmXim2GIEjJrlauv8EsK6olAL4vmEkQDYAzk9kFMxYDtKAMv5h//93/T/5in8in/7/94nr8z/fXAD+vnmASIAVxuhQsBoJpa0IPDDqMDBMa4QkJnCljTPawi+5F4osK6ThO0LE2h8e/7maDKpzs5NDxjf9eODZac7bYt4VU1a38BveiHTHd9Ox7MhUVyeZyK49P2AyeMO/jhRrCk8CnptAzC7Dmh4Ivw8iUgXaPwZmsLEgl5A0nhgZQMVZpqKlQt2w/8+ZRG/n/0//77vEZ+//q6v9/6lK2jUnSZ0kwADyA0tOfXcZyjWf6OaQb7vNsBmqaZtRKZqx6YpieEj8//q3lY5BehGkjoTwaB2GHMCC4ZzBw4RqbLEI8J/riFDLBjB4tEIwq7ng2oBguO38z5v/j3j2/+4Sn83/k189/T+X53lTUnrIdtl+EF1ZHjd5uqyS70S+k2OSNamsTxx+nRy748R5/oB4/zpeVj/9dYUsMwRbqPgAbUwMFhQFwiUGZkY4C6DntA8cRFwkKoJQCMx6b0OMmjFQfrfDP+h/9pz/u2P8wfzfv+X8r7569y8bd6e2KrPtmPWb9djTfZl0l/WczKxJs/RSV2NxHnmWltNu4NN5zB+x3n8dLyv66wqIF9JROmqFMFRLSOaBG1D22HPumCaRCYx4VDoYahHoO9D+JmACyV4Dj7uh/xd76/+hp//XfeLG/l/3vv4nrx4GrMtOZmRb7DYNQP9EWVushzMRieT1jrFpL9qkOBAxF4Ttx6Kp00eU/4D/n/9nFQDHFhI4DVGGEKgTAWsaiAoOOepwXNb9mcCMdIITqxWGZ6WJVIIvHC7e/v4Px0/83yU+2/w/v6r3S5Z2ddKJpEsaOvesr7q8mLfnvh3kerzkvIWP+oKVXb+ezwdads/p39/wryQka4GoQFpRiTEQNeBswkH+tstIoFv4v1NMvk77cowXwwDJKZY4cC0+fv7/+/kf42/3/9Cz/3eX+Iznf9cXgJ+b/nQZQetfLs3Mqizdn1s+dN0xm5ptfxgvm+rQrk/l2GeC1VBtpkec+XkfLyv/5xUWDpPF7J8FAD3mPiKLFi9gsfA1L0RwwOGi8W6Z7IrKRUUk0UwjE2M0H57/fbf/C73t/xJP/8/7xNf8/48OAL9v/ZeOIB2xW5ZIQyHBliPIAjxghUiwCCqL0VobrqF0xICQx9Q65D3wShxDYPzHHUCutwTncdyNVIhis06LWoi0b/dJsts3F8gAR7aTp3Ha5JdLtpbT2E7b7OEGgl5W5r9WiMQo4FEAZXPKLut/KHA1ZpjCBFkF6n/J12i5B+CppDFaEAYmEqoZEh7d0P/jt/N/4P9P/4+7xDv8fwX/f/E6ICBZaI4ksAIfqcKO4Lc/6xCRYTFYJijjUE20lhERFDiBF04Js5BOqW83AHA69e1xP0/bqcjzWRYsO4tNlrSX/aZKTmPZ51UyTeu0HOZhymifHx7wOsDL6i9hRYNGAiN4PAaqv5EAfaXcsgKcy8gs5HHLiIDiTCLRy/4fipd14NpLr6kIH9f/v+//xeK1/hP0nP+7S3xG/k+v3gBKy7Kuxnk8D0laCjHuyyPIVH6Y+l1WJuWlGrptUomGJcMwsEuajY/eA3jFv6UoWBGo4kZw7kz0xGrjIEdzS7UMxHl4ss5A6uaQAjBjQOy8lkaTIN0t+/+c0lf/T0gET/zfIz75/g92lfsfJSlrcTi1Yi1P2+OW7bqDaFrIC4SMc7Y9zTuyHoH483Hu5vVepMMj9gJe8c+91tFJD6yfMqqcFFp7hEHEaRWIUJo4bQlwAKDnVi5bHljgi1kYJg6kw4fnf9/hn1H55v/75P93iRvj/97jf/yq++fxtN2W2X5dn7qz3G9pfri0w070523WTfm5ro50SC89ry8Vr7Lt+bx+SDuwl9Xf/r4K1uKgKfD+pdcvLQHSFrkEkY+4h+RNIzNELEeCyBJGQ5BWowX8UiON48fnf9/1/9/m/zh54v8u8dX83zv9DxLs6wbA9zUAPQgC5BSmHIcQQCw6YSUHbR+5xTYoja1bXh8bNVqMZQhVNERhoxfwlhD5wzMAVx1Au+JwOR6qedtO2XDZzstNQNoc6+2+L1KxPXUpvXRTMcjL2NCs3BO5e7Qc8LL6j19XwOih2mMeQZwRhKWF1I3IsvjTLrd/KGg6DySOx2XZj3BRQM3XUhhsFpsnf8vzfyzf9P9z/uc+8dnO/697/4/jZcf7bsuq3T5bF9Nu3tYlOayHkYp8v6FNVjW8Ied223Tzplu8wB9c+y/xsvr731diqbxWWL8s9KFUEeuCWoZwGSCeBBJoNFQz4AEBMrcmJlqlvKKYLE3A8OH+/xf7f978P8VT/98lPt/9/+vHff1Ejwlhl5lCcW83EzvUJ747yIbu6Ol0GYbywi+7Xb290ItIWZ6K06OV+2/iFf+g1Zhy0VjrLFYxUO6R0ExZ73FQVgHcbeSGE8jxVuklFUDll05beKb0BvN/5Gv/XynQE//3iE/o/3l15LcpN7Mc2/Uxy2S175LLdBLrY9+12XYmQ1tD+T+deTMkNKn6jmS5fPj1f2/4t444tVz580bouKwBJMYTxQRaBnEV0DeDmdPKGSspRtYHeNSLJxinOlAibjf/xzh+9f/iz/7ffeITnv+xqxKAs2NGZpLmwyCm6kTSlicjbblId/1u6uCtOqzTgdXVfjod0yFJs0e0/PwiXlbSrLwDvs+g9uKIjXFCIARwFPCTdcphQwgRkStk0GIQhiNIOmG8I0yZoA39uP/3N/ofiscT//eIz3b/j19t9o1sfyrmfjNMnaScb9dNXyWnriurRtSCju1lv9/W2+Yi2uP52J7a/uHNf/604F/QFeMsRuBnRGltAeCQy5VmwSzrvazl0gBhQ5FgACjhXgYsOPeGw4dMcBw/7v/1tf4nQjz7f3eJz6f/xdUMkBVdfwas7+aJ9qyXxzk55Ju0HFJxuFT90Axt0k7HeduU2Was88v+ARd+fRWv+AfYE+Sii8xhroJGznGkLGKeIROXUz9qFfEM8rxgQdNgIcdHFDTQBcL0Lfd//7b/g9On/r9LfEL9f33/h0z2+bapL6dKbqvxRCpWcp4WFR9KJsuOX4rjPJ7FOS0nsuZNUhZP/K9++c+VsFzYSA1TyhAM6NPIABSt+3/2rm3HcSS5+otaeY/MR4kiRUmkeBNvessrduEHr9fGeD7fSXUbXT1tDWa2CgI0xUCjC6Wqt6wTcU5mxAkP3jIQBHykcdYZUEHpwJSkhnC+9AQIQOj9/v8/zf9RvOL/KfGC+v9xAqhvQ3Xl2ZadoNrzS0KzOaNdOnRTz6Hv5htrztkM823clrTcbbei/OwXgF82//HPjXTBUWR0hD4Q4djiBYBjDYaIdEURNRG/xmPNcCQJVoSo3KhkVjlKIEQAf+D9H4Z7/w9e/T+fEy+If/5w4ucwiGPeb08thSRr9tfsVhx4UuR9X++n/Skf8oKWI7vsGj7kx7SE9tO3ANzxz2OVN1ECKBWLOTKYCA3x1BZ3bwqSIueI9PHokMIYCPeMebqc8dIysDzVfeD+P8zI1/n/df7nKfF6+p89hH93zUreVbfFzJdUmSBZRabsdG0GPpRsu2PppTixctvQa9flLVxXB7Cl/19slu5rDlZqLaVAlFmJo0jDQlC8yDQFUSAQxbW5u/4A5lRx5q111iyPge+e//nh/u9e/yP9WPH/jHhB/f/w/X9bHYtODENR5FXWsnN7O19hW7cM8nE8zNUtzedkngUlt1sGh9s4rv0/sf7/uvECeJBeOFBGEGsg2Ah18BHsLHAXosoHrYARGgQRXgruJGE+nrwzzIn363/0W/xzsur/p8Sr+f8+3v89XaorFYPIdt1c3tqMk/1Q0kNFoUi7jB6Lqdqyujomt/1hOCYNOX26Zv//J+74R8JKJYjzOIoAcODkEsC5CsRQK5gO4BdLAK+FNdyKQIKNnI8pcI59gP8X++7/g7/t/1r9f58SL6j/MXs49NcVXdWk7W5fNqJmecW7kl3mY9EO56rjjDWVOF/bw+E6X3fZaajz6vTJFcCXzd/Fhsh4OMIrr0B7KQO3hgRmI12LxCB+7mIyX5YDWSQpCkxTQUXgShhsmMXv7/954//7rf4ztur/p8SLz/+qh6mgSa5ncUor0Sc5y7acp9Ukbte+7brjbb9jJanYibDjbiDFLhPdMPPPmAq+bP7nl40jix+zMch7TH0g1nunhPM6hFjglzk/vXg0AwQuuUU4qjxuwVCF47kS//7+39/qf4bX/R/PiRfU/w8VQHLqW5Edxiahl+pSJFla0zrnWeQAp4LeJrK7iLI/pTt6ofXIjvvd4dMrgC+bX/hmsV5U2jPHQiAScfCGaMyl1ctHRjFl6WLatrQGMmUICcFjSyR455YugY+//xNs5f9PiRfE/8P7v5YfSbptz8dmJ4Z6Op77S1nUZcJE37U3Mpyz23xN+7me2K04XstsIp+x5P8QEf//vbGERBBytlgwMNAuMnKtRNRymHMljQQOjDtnnbLLrZ8wUabrEPmbWbY2svfv//n5/X/t/39OvKD+h4fzP5B2qShoxqe6vxzaQ9LekmZIoE/4hTbJcKEnuivT8XSuxOXKT8Vxff9f8C+Uk5HkK0eZdSGmbqwZyJjEF4NvxjVFII0i9L6jRTgupLJWUGU9IVx85P6v/5v/jd+u+H9GvNr8z+P9XwPNK95yVhynXpzK3ZgK2tZ5SzmpYWi35SntEir69JBkxzotmxt8evb/Df/OBsQMs55JUNIvfX2EsmXAR2rNOJLk/uaPF78fiwPBUkqsTKCIKmLsu/d/vtn/uzT+3vd/re9/T4nf8f//l9RAIFEN2EgWESga+SFhUkR6oJHz0i7PyJpLLDhjmmh/n/MM8bepUyFmBMfkn24GfOgF3PczvZ3yvB3SczpWzZafr8ONd/N4mjuR9PV2C+W8n09Fu69zMZ/hM3oB3/HvMYoCTjGHWTw8q9iyDCig4CgwaaWhinG8MH0vFbLBC1DBL85A1BpK5fv9f976/5Gv9/9r/+9T4gX5/9r//4HxZfMPt7Gc+qUHCBPkBTUMAiAbZQDBlILhfOnwEEgbHCQXTmkeaMDICc6Jodp+rP/Xt/7/9f7/KfG7/b9/CP5grXcAgQJenKG51uAUin88WiGPrEIABGLRCBHxLupG5ZQCSxjnECxj4ePg35+gSepuZlne5dvbfn+uSLclFRftfu7yYsy6DnbH/TVpxIUnLd8Nn7Di/xh3/DOrjLCOLEs+lt1eKCq6oDlIR9yyBUxigwwSmMfMzY1DFIgP8Rvs3bIG4P3zv2/8fxh89f9c7/+eEi9Y/x/7/5waljRtymvGSkpO7WkSlykr0qw+ctqMh1t7OUzQsKa6JnQYT0U2f/YEcMe/oowbMDJqNRYMpsx6q4RZXACpohR55b2MBxYRrxiRDpYG/UACWCSMfr//9xv+z+G+/wuTlf8/JV4Q/yv//8D4svn1lw2yUoZY1Y2XTkrFg1gsQBUQpKVROH4l3BNpPOKKa3l/t9XxJCVILSJn//j+P4JX/v+UePH9P+JhM0B1OfJq30zsWp2TbQbzWOWwLatrOh/mbTFsS16kZZ1fjn1RFinLpuNnzAV3/GuNNJfOOc0MAkIUQY4i7ByNCoABMfGnchF3OlivZPwYoqpjBqg3AfRH8v+v+z8ZQuv831PiBev/4xEgNrI+FvntcB0EPWSiO17zMeO0zW+ndnsdWgbJuWkZb9I0r0lTXdjK/4nfUO2ld7G6h3hcximJsEdGKYjfGYa4sB4HBy7+YxBPWdO7Q5dGSllD3fv5/0/zf7De/z8nXm3/B0UPG/7TrubbyxUuNcsyUt72rRh2bBqO/JBfa7Er5kM6DPWentlc8u58rT47+P9twf9//X1DJOeMIwSBSS48FqDj/5qqgOJxOYQ59whx6wj2MYXbQCST8TeNlbAwtw/HPwFY6/9T4tXwz+Uj/PMu2RenKiMz8NtBjE1/aRpxIodjeqppWhXJLhnLnI1tPZxPZVGSdfr/G/5BBOK99pgiypRZhnsY41xaoxgD6QIh1ApLNQlESOqZ5cYHrlg8auH8R+Kff93/x9b7/+fEq+GfPhT8BSR9t09rUbVwTqZLPu6Pc1aIPSUsKZmA9FzfUtgntBRte55HuK74X/p/xMa5EKhTTlIbD0kBuGDc0vWjVdT8yi8DHGFp20RYhMgMcPy5wEIhaiF4+Fj///v8H8Vr/+9T4tX8P8Rj998cTqIn1yv0ST3tbyKbb/X2si8O+4le+OF2LcT1xMahnXb9eWouR7ry/6/419TfCz0LKjJ9TzGyEeiSArWcak/B84h+RDRoiz12nKB44DQIFUmADu/H//f3P4Lu/t+Urf2/T4kXvP8TDyUAVFN9K0u4gjjvtimnU97up/YCt5sgg9h2x3GaT/PQHK7HbGh2p2v92VPAHf9E+WXbT2QAQDjSRiOpLGLYW7YsBuRcK64QlgoTEJH2c+VjoqecRlRLL989//tD///S/0v4Ov//nHiLf/H2/S8ewSs8ADLx0A9smitW7+c0S7fTZaDHZi6G+TYO5TYb68sZtjWZpuScVG1CU6gLCp8wGXzZsL9tZCztiihjuYqinwLHwjktEZI4JnYF2ItlggOsZcEK73Q8LB+PFWkvFZj33/9/9/9FX/1/+Tr/95z4K/n/Vrdk2k0tmyLcoc2bw6XoIuE/Xen+0pwPGa1P/XlMun7P8kOW0jTbf0LE/xh3/BOjKFEyCjeMnBQmIEpi9ZfKRdh7DfL+/ieWkU1kHIuCblnRBTEBYCCMvLv/n/zc/4dW/v+U+I3+fzP+RxD77Y0gFn8kITAwzgOXglAEyltHpfLecySFVdIzQZaG8lhkYhUh2gKx0jAbk8Xy0uzA/dmEIB9eCR7HS30QkFT5uJsmGA7zsZ7SnME+n9pDN1BadVVR5LtLJ25zPtPd+NkSwpfNf9oN1yIiFElDADg3oPTS1++oJ4C8pIwijwCo1yhmeAsSBa09i5KBLIbh7N3zv2/mfwTc9X9MQCv+nxG/6//zh+o/5oyEZaA3/jW4pXtcgeWUB42FkJEyQvyLUZoQHzFundQBGQoxJeAADPy/sAH04cTv0PZpDdWhntO83pKi6WZo+7oe99XYXOfuWIx5wUhB2vnI6/owVZ8O7j/FHf+SCALSExFrOY1ELUIebEDOAhUGIh/gVhDPlVWOI66jNqA6ni8QbZwAePf+zzf6H6G7/wfDq//nU+IN/smP9f+nBuA/5gcS5X0AHRwnwWIX2LI7kvOAMVGUM+AiOGmMiRVEe62UACSpAWMkwyp4+6ffAx9eBp72kHaXy1TTqPer+cbGmSdVfcmKPRG3Y90eh6gObuOwvVb1mHEyf8YG4C8b8o8Nk9ZgJlgk/8h4LJG1mDEXj4dGNmBllHHeKxSCiQKAa4SNYOBM5G2Y8agLPrD+f/P/EWh9/39K/JX8/yrID0y0NYP6PDbnG0uPAz80jRi7pjvX16JJ6/6ct6OYxn6bn4umWOv/gn8jRTCKOiQRYQ4Hv0xwe07dYvdvMQroPhEMmlKkjDbW+uWdV1LJtEPh/ff/+Hv/P73v/xRi7f97Sny0/w8nwklFluGwSBGl5dpjC1xJYURUlVQh6q33zLhYOOLnsY5IjYIkUkpjqfrTt4H88TpwktKxKFNoz+dryQ9bduq7YZfl/eFcbctY/MX2nHTbYTjtsn3DW/EJ7QC+bH6N+Nex4HKlo17DLqYCkFIhIyglYlnyC54x4RQHokJUdEzEbBBierA+nh6m7t38/837P/7K//Ha//uceMH3f/xw/v/a7zq2v83zjUxDeauPrGuP9WmC457V+1PSNVCWI8nLK+urru8Px8++/iPi/9/NhlqmZKT32sUkHIu9scoY0FJFImADFtwC9RAiKEmEKVmuA7wIgkqsLA0f6f/97f2fCr7O/zwlXu/97/H4vzgIftkVu7IrTqdqzNNKiKFOyowc8l2a5ON1rvt8JpyPl7wdTilcPqHi/zEi/v+5IWAChaV5EzvLEGbY6ijngPso0pz0gEWkcTgEoFRKqoOLGoDfZ4SJYeb9+7++638u6Nf9X+v931Pir6T/b2fSVAd26+auY9Wl2k1HWpSXXQnTvj/1fcHJeNldOz6lfX8drlmz7v+4499HZDOCwBCPudbxyIRcJvvJYgAWKzJYQAiUcmy5FwQw2hKJnbc64CDQ+/FPf77/X9//nhJ/Kf4/dfRYlx2MXbGfyC455cmRD122218mnp6HXXNMiuOuO/TntNv2zbRb5/83f/t1gzEVBHEIUi6mjN4ppbjhRi5dQUQIqh3xQguFBNbSx8QdBAuSW6IBsPtI/89v83+r/n9SvH3/+6nj98Xq/3na9kXX1n1bjTTryG73v+xdyZLjSHKdL0rGvhxBAMS+ECCI5Rar2ZhGI41MGuvW1yuQ2W1VUzK2upQ5tM4i/ZRkgqfAc3/u4e7vki1lWsZFPB/zYcrzscANPx27S5XPFI3X8Rn/D//OD3AfAIKKWRTSeYsAkN5YiiSTkisEjHUIB2duFSDhbC23XmKkcYgXgu8iIB+5/+et/v+M/3eyTxj/8c0CQFUlS3culjYE/MvGh+Mcb1d8PLXXIi6n8lq1WX6O57Lr8pws57ZMT8/4/7efDnrf7QEEcQpRjbgGhptd/0vsC/6FwZJazTzlTojgJPA+H8SFFQ465qWh4OP6f37Z/xXoyDP/v4t9M///W/0/v8sZGGn2wV/JbUB38OYMOBYIQKCKGIWIb5DXeJ8R8hIiSYN7oJAIEJwCCpyAmu9mA/S2GiiZ8mOe900dk1OXLQytDbpEdXGtx2I8rii5NPgyR7ha6ks+pFkfPyAbeDmoPx+wYVRYCiyzjGCplUCCUYwD8edeKqNDfqAhlxRQ60BwBNruvoBIgJjhnv8T+D9+zv/dxX6k+l9apO1SR8eGb0dedN145iVf67avqzSNSE7SU3Nq67jg/UbLc8TP/QMi/h/t5YD+cvAUaLMrtwnuqIdOG6yJg5Q5ixENmORkVwPBFiIoOfXWQCkMA8gGBuet/ND5/7f9v/h5/3cX+4T8/3b979TMUx4Pw7yVY3HJmowMEUasr8eYtBErScvzsory6DrldXbCl1Py6A7g5eB+OhgHCYP7iI8H2CslePjGES2g4owBEBi/99yBkAkIz1XwDME3cE2Akxp44z9w/g+91f+f8793st/o//tfCcDvG/+TnioMTQgVFnoINQXBC9C9qxy5fWCUKimlohKGUOMAsBBrA6yluwi9C5nC97uDmynAecjzc7OcyFTlzbYODBdrO0cnnrUTGlB+nk8RTaaq4XXEompLMH00f/CKf8mYCl7aEi8DiwO75Ne+AsBo45S0BClADZCSS6Z9cA0WGh4YgNoHBmAA9kfe/wXm/5r/k2f+fxf7jPFf3lwBiNJLtbCSIZ6e0KmfEeVL0tRb3F0yvK8DrOZyW9fTpcii8N6euuuj4f1bezn87a8HLrz3GjFJGTIAWhRIvdp1fhnU0vOQ7kOKOZEuPKXCByWA5EADIDXTAawfuP+PvNX/CH/O/9zFfhz974xSjMomudALZ+WUt21Sjy2JzvUQxV2W1ygvCrKM1TauHaqP9fbw4j9/+gX/nsn9xp05b5gnPhxX4OHa7JjnADpPOKF63+KAhTP79h9v93FvsAuDBaf/gf3/hFLwpv9Ln/i/h33G+H+zAEi2JjD6Pltz3l7bS3htccIu9JjlVdSfi+3SX6fTmLaszJoooUUTXMODu4CXw89/PhBlubDGOBR8M5SeeU0YEiQkchRoYYxGFEGtCFeMKg+dMtjuXl9RzpV5v/4P+ib+E8if9f+72I9U/6e0G/olzy5Vg8vpinlzwmgr1qJNq7jttnFb5iI5Z0UfkzXq6TQ+N4C/HP7rvw8Oe6CMZsgJZRBngFmyVwQ51JB7I3k4OaS5RB55jNGuDOiN8tKxfX0Dev/8zxf+vwv/7vt/n/1/97HPtv/7dvMPjZLhtLTTsl5nWvF1nPspjk/buCRx2U/JsdiKEk/rca3o3JZtND588v+nX/DvjQiZPHBeU48RhCG1N0yHlGBvyIHQMRtQDjxUWnvhPSDWW7Xv6goPcM4+Mv7/yv/xM/+/i/1I/b/9UtZt10XXKj3Tc5+ej9GWTWvHszWtQ2iZruM6Hqv4wi9o5sWpOaUP7wHe8I9EIP0UYQsQQ8RwqYkXOsBQ4HBIijtDGbUOW6P2fSDGGY09I4Dt697Y+/V/vrr/4+gt/3/y/7vYZ8z/b6783kh3nMc6Z3O6dVWb0/x0Iigq8oFsydRmSTpmY7XmC4qWYSkisj3cfd+39nJgPx2YctprAQLwpHUQKkKtAlACLA3xkkMvcHARBhrFTKB3gbk5zATfpYAg0++v/30V/9/m/wP1eOL/HvYjxf+57XhT9mm2oj7kAGQ+MVYPy6Ud8lPdj3XZlbxNijVdp2ZFRVX126PDf4//Px/EfvnHbSDd0kJLLCEeYur0fl8jINmbg7HV3DEiIdJSw32tI0FcKayEfr/+J+Tfzv9j/qz/38W+7f9Zb3b//CHlP25v/0rynrYJ6+cJdXhtr9E8zf3lOjUhBwjsoGmiOeJZeaRdckxoXOH19IjOIOCfHijwTmEPLASCKoWoB4HzY6St3uUAJSaAOi+sNOEIrSACUEg5ISH+a4Xt++t/5Ev97w3/IbV44v8e9hn5P7rZA1AS0h/zrqNtn/ZDfTxl0XydCEnjy6VZo6lpatxuCTkm5VLm43ltswcfAHw5/Js6MGjDQQTqj/ZKgGHUOe/E60ogQAXYJf4CPjFVgQ5IERg/CzROcqBM+D9WH8n/0S/1v+f8733s8+3/Yjf1f+boPPHtPHT9Oe9OY9ajtlozHqdZRGIyTtekoKjs475k05wmw7ikD47+1/2f+qCFsJwo4qDEEFksoZAqnKcRIavj1ggAA/L3nf/IhONFlkgJSGANgbvtMuEfqf/xhn/03P91H/t8+L+d/zdVtBRNuuTdPMVNh9q5rtpxGucoacaEjOs17oq4o+O1z0iTovF4eeJ/xz8QXhAd2L/Zb/mE2tn9rgfuQ4BHe5oWHAMiVnkegGxtQP3eD+y18eGjku/G/9f6X+AV/+yp/3Ef+yfof4W4oYAREFPonAMKG6Z5CBPcUw21ExJqIwGC2suQd3KMsMDOM+0t24dJ+Pc6BH6zBjBETTes85iMW9TPqC0aPMbnuqnP+cwxT67lMFZJkzTDVmXJ+VQ0+aM5hJfDf/iDdIZy5fYN7EwjhTUzOhACZAhWghHJOA+kwO2rgQF2AkHCDFMKWAkdMPb99/9f9f+/6X8/93/cyT5b/w+7mfuvURKw3c1JnKN0vuYsSuYybadoW/rrspExBP5LQacpa45Zecmq7dFz/91e8a8MRVRyrZFEWrgQ1CFUjBIilMLMvAo0AsUCJ4DSkuDEFbIISWkMBOEn75//+aL/Qfgb/3/i/z72Ff7xt/T/DzkAxG7SfxzF/TrjNaG70GdJr8uE0vOZ0ywpaVlPUT2zot9InsdDnw0Y1+3TAbwc0N7/RzWyUhstQDioXYwNa24AA4gw4QkiIREIrM3uVA5wL2Q4QcAN3vVbGHr//C/4Sv/zdf8fJc/+v7vYe+f/FELMWKBC0g+9A1ZLGzJHTzxSUiNnCaOOaBTof2CNBmsPqXJMU6xB+IHw3wv/27X/htQ9p+MxKdg6RG16jov+uDbFeB2H6Jyv3TnO5tMQ4eOxnKqIZHn0hP9e//+XAzAEGqGwpd4pLU3IBHzwANgqaneRDyfCCXPJA/8ngSpA4o3CGHqruQWev1//90v+T8gr/+fP+d/72Ce8/xM3XUCVLXWW10fa9Pkyk+yUNlVdLHl0SZeop5czq+s+PpWXpTotw5zz7fjoLuDl8K/4oESI/8xJA7HYT0lxJJThYBdxthQor2k4LGA0c0wyHI4WeBbcueWCByL3kfiH5K3/lz7xfxf7hPiHt+t9G98iHKI+4mU64+ZMq+6MKpSPSTG3ER7SGR2nlNGiXeMoiiiKHrHn52t7xT+mAge+Zhw1lEJnlA5MnwgjqQhnJAz2u/yHEIHVBeQby0Lc31MEqryAgMGP6/+hCL31/9Fn/+9d7DPi//bCryuJiyGeiyPCVX/hx3y4zt1xnIe0btp4Yqfs0vflcJ7XIcVo4+T06DnAy+E//3ogXCCmMCPIUSwIY5ajkMQZRwLdJwIoKaCQUDICXUgGEJHMQu2AlExa4t8//4O+uv/b938i/qz/3cc+3/w/vjn+sxZNjiiKz+uMeFVSNlO+dN3WEFLkZZezZcI5zasjw1naZM15WR49/O/xnxwoczQch/eMCU8B4TvfR0pBDzzFwUuT8AAOOOVchngvNdqrA0pT5JiB7P37v7+a/0f0Ff/42f9/F/uN+t8f8v4Pg5vDf3lzypeY51OB03Ydsj6nVUw2Mg3R9XSaivh0TmKcrRspjmNxJcMj7vv/1gL+7QEiCPcdvyxwNCAAYiKAP4ARcACERzT4dhdctSc0ZAl7/z9mDMB9S49H2L1//yf6dv8f4uAZ/+9iHzz/Iw3ATgfmj/a1sXaXkNYCOsaBItIowgBDngiuhMeYBAIJsRGOhahNwwtn/h/NgDdzgfTY8rHL8oWfF9TziaQFXsuoXNe5v2B8nsZ1bfE1LVHUXud+SYtHZAMvB/7zQUqqAhkzWuOAfiCQZhpTAfg+5Aeh1EYEv0A8sYaG1IAGwicDHdBC7xf2Vn9g/Mf0Nf8P/uiJ/3vYM/4/tr3inzIkAvwsoQBJD5FhHguKidcKMmG9IwHv1DEhNMcCKmEkYdQIg/aCj3v3/v+v8v+9FhjwD/Cz/ncX+5H6/8+8OOfJth1Jjdp07ceujtCp5tFKomkchmHa2hqxmXWoO7bnrk6rh/cAr/jnxhqHAlmjQmAuiGI8ZPzeCastCCcKIPAaYER2yT/gPKAy/IIwjrAl+P36P1/m/3/Ff0gwnvi/h30w//c+sEJECNA8vC1754giGApNPZJSEGKQYkZQ6YmkElrBDJAikEuOAo8gwH33/L+45QwuU5ZVaXlspn7mZYZPw9KNOTvPWdqvp7mpL3hMljNtlprWaTbPx/MjOoOXw9/1QQDmhfQgELe9358G74yxR44DarE2FjKHNeeSQcIRd/vkT/AENJyth8DgD6z/B5+C3/p/n/u/7mK/Wf//XZDXTBnqdkF4a01g+94Ii8xr7wgiu0I09FZqpagi4ZXxft8h77Tem0rCV/r7FT9v6/+NcTRHTXaa6DZm9TJt9aVou3gY+TDTdKgqMkZZPVyTIo7q4zU5bw9++/cL/qngGmOsNYLA6eALAl6BVQiBQNo8B5xTykxAPMYAOML8/oTFPiQATgL57vj/pf5HwZv+V/jrif972Ff4/7/kv35fP3AICuZ1gayXIaFkNiT5getDRWH4gjPrkHOceocl99g6iCnBDnBoFZMGf/c4ALlZDzinFaVtl1eniGTpiRDSJ0UTLVEXR9du4PwYdRWZYjSm67lKmvz8iPuAXw5/+fvBQKSRxsIav4/6KeCZUEqCEI2F5Dqwg+DNnYIOeQc9htIjaLBiwHHEPnT/56/7fyl65v93sU/Y/8Nu6n9t47EZkiJCKWPTeMl5HV/KZBsYntNuSudm6Mc+b9toags25NPCHn4C6A3/2mkhtfwf9q5tuW0kyc4XiXXPqkfwApAgcSEJAiReJuq6c42N3Y6N2e6v34TUE1a7g7PtkILTspD2gyzrxS6ezHOqMk+mmGBq7+UJuOXSeu40xcQN3CWDXA4zgcPcQDiPgnrkcAqlnmVvf///0v9LXvr/5v1fD4oPiP+5/e8d4xn/RtjJ/9+DUJZwYrzy4BNJljhBJJ6aS4JJjXzA4ddGE+0YCYRFZlxU5h33f0j2Mv/D5/6/x8S/mP//fY7/3nX/6ovNldXn8tSra8OgyIruWq9OcjgeD/VquBwOm51i2/N2K8Wp2uXH6tM3//9hwv+f/mcRgycSiHMEub0wDhQwj1UZeT+zRvqok0DVb1xIjhtmibEheRe8FskK+ub5/1f3//zF/1PJ+f7/IfHB/X/vt/90wPaVOl0atYRL0RVi255U3WTrPWP9uCku45Yt+80SZD+247JU6/NnTAdPC/7jQmgAnhL1eFzcSsS1cpJGMRn9INSlwO8wYZ23AhDxzmAymBo7eKJSsXe9//+n/7ea6/9D4nvy/99fs8vhfGovp2bg+Zktl11xLTflarcaUAtcttvzjleQL5tuvx0kO/efEvK/iKeF+tMCHBFgpOSehsnvP4nENfI15QSyOEk8icwKCzIoTz24YJihyXDhIaISeLv/xxf9z5/nfzhq0Rn/j4gPqP/13fnfef7/m+Np8dPfsf57wRgki7WfshiIQbWmpqaAoAxlRKOeswJFv59MwqenG8dR0VHw2isi3t7/9+X+X728/7F5/+9j4gPiX93t+dnJQgyH1XXbnVo4H1nTrfd5MxbZ6VqX3VCt9pXIN7dsx5vbrT0V1/P6sxOAZ/ybZGIS3ApEPgp9zgIBDjRq54FNkDeEuenB1kQXqJuaAAKHBPxZDtC3+/9/wT+Il/2/dMb/Q+ID4p/e9f9pd/1hzZr9MYemyQRv85JBsd6LYZV14345jsPhVtdrOYz7/a4euv1trv/hxwVqeyT4qO/BBqXotOjXaio9cgKqXQQtEjBwWnkFKgLHU6MGv0EVizKmd+T//8S/YPP730PiI+L/Lv8XKzVW1UksK+iWFyZGwQp1yfpTty12B3lhh243rBtorkocWllXbTPjn/3nQtJgWdBJGmcUMxCBKMaE8wHPVQiqAx5otEYF440nEQIk5vm0ABAY12/3//ky/8PZi/8Xnfv/HhIfz//j/v1frsaa57U45GNRZ0hOl814u0lktO24Wx+hya/XrszEuL+OUoltV839v08L/48FHh0NU7Ofx+Iv07SFTyRk+pgOIiYDz6JCuDuARCRwbiwmCUa9TDw4lALv2f9DxYv/71z/HxMfsf7f5f/HCva7ZVfy06qols1uBSxrqv3mdt0WxcD69twul5dqKFZjfWv2+aiqz54Anhb/gIVLQRBibfBKGwgiEG6tTxyEUuCjlZSA0IJIQ5yPwQdKhIXJ+U9xbeHt+7+++P9RqV72/876/yHxEfEv7yaA8+HcHDen5bo6qlZsG3muRH3bHU79vjkjETg2at+diqK7dcu87NttU37yBID6Xy4iMYEAFnkFgFhHdkYZCgJCkw7TajBLlbCJIR+QJnkI+NNI6lyYZoBRKbzZ/+PV/u8X/y/OxPz+/5D44PO/92cBhtvYZK0a8+2hukG2WWfQ9pfssAF+3O9GyOvTbXk+XaVcyvVVlPtN/hlTwdMisYWXmLEDVn3w06RvNBx1OEis/ACKMuc45modqJrGgsVkABqItiqBFTqAffv+n1fzvy/4F2Su/w+J70n/j7elqovzfrs57DeqzU9jec1OxaE+cPybQw6n1XLV7tb5TWRVx3u1Gz/789+k/8PCOwtBKqccS5ZiLiBeTSxNT9t+ImMGOBAG1BDPRQKNqkApHrSnJFjkCu+If05e/P9g7v99SHxP+N90l8OxqLLu2OUtq3ZqPMg2Bz4UlzPL9+ft+ba+dawuoOqgWcsRTp+x5P8invGvPVMqBEC9pn000aQguQ2BcsMcIUbypOi0ChQ0Kn9IUYIzHCkbKD21Br9n/w9Vc//vA+ND6v97CWCdFf2h3R76g9rdbqfbKs/L7XAu5ep6bC5HUQwlLNu+FlPv38BL6NVnJwDP+I+RJ8Z1Mk6BC4xHlAB4XIFEPDbOpSSJokinDg82WhVFsFbryI0wzAf75vs/Ib68/z/zfywY8/z/Q+Lr/d/n9rDr/njejZufJX99qf547rJic341EvhNI4I8CIN8jiWnAnOCevxYSZeQbhIjGBgCxMsovKTM6ORioMbjZ4IrClxQp7/ZIOh+g8BFdduL2p1EXxSHUi6XVwnXfpUJIUWnlu3YX9bbdQtDt7tuT+WZjYfvPEEg/vkipGmiH3N2cFLryQucevDWBBsViInWcdAeBYKhFEv+ZAQsHAlEcQng/Jv3fzH6tf8P8sMZ/4+I1/hXvzQA+tU+4N/EBpIGgTXeOi90lNFI64W0whIzOQRD8sgnA37AGDWBgeCagkHmGR1yBebZN08A8rsDwUos63Y413IY825Zjuoo6gpWA1+Oqq9L/Iw1fbeu+0bs99nxxlV2/Hxy4Bn/lCbCQ2IW/0+AxoB6jiQ9XdSK6CAa66UAO1E8wi1TQXphJf4wqGlNKHnz/T97Nf/z4v/Nxdz/85D4uv5/gT8j4uv7AKp+SwYQyCEjSK0YJwhsH7g2MUZJ8BNldBSKKU0dSCpQOloPz+vlPWoFQaQKEL55HujuhYDI2GpZHm5FO5aHQ7Husm7b9svNPjt12WZZHPMmzy7qIo/8eivO1/N1+9kywNPiL39dGM8VHpGhlpFp7geY8lxM3b48JZOMiqj6KYKYaQghhSRDIpoinYvGqCTf0/+LPvf/UjX3/zwkPqD+v2/5Vx7F6njayFaIirPyVF5Vfc0Pm7zdSX4civFUF1c4imPTrXg/lId87v+f8B+V8ITZKN1k0SAnEx6POUHrRERS2iUdkesDGIl0wMRAKIs6MCWsZlwG/v7zf5TP/P8h8QHxr+/iv8rK4dZ0Y9Nm1+M1P54HIffdpT+q840N2eHQnJEI3EQ/9vu6lpf8tvzO5f3/G08LZhdcoNS3yMPSRPS9l1GnYLwzJEHA7zCaouGIeHDcRUnBEuKYiUZrTVJ48/3fa/+fl/5/Ofv/PyY+eP/Pff//Xdatl2XeV9VBrAD69TJvbxsYDvtrsYGdPI/LPT9uqqGBomrqbJt/SjOQp8VPfOEET1Zq74jllurJoRkrvvHGKZV4pNZHj1nBIU8Q3jODEsArK4zAQ0Ni8Gb/79f1n03vf4LO+v8x8QHr/+z/+47xtPjhbwtHZGTUTK/uFAxxwkJECaAUHh7TPsVEwDKjYkIOEFApcGqYtQA0JhrU2/f/vdL/DF78f2f8PyQ+IP7vNwAxKC+yZwp2atr4tVbDpup4Ppzr4txc8vaYnSBfrlfX4tzv1w0b5eUz1vzX8Yx/ZjgFNm33liQZAQhJpGzWBW8FA86CIyTQBJQpj7IApKQ2OhGY9EJq8a79vy/+/2Te//OYmP3//t0n8O+Np8V/8QXWcELStPyTEjkZM2vhINpkjeecRa2oSjqpaDh4R7kWmCqCYh7Ysz3A2/1/vuz/Zc/4ZzDz/8fEv9j/+7v0/5Z3e3uqen2pDwKKy5nX3cBOfd1edw0raynWZd4P62M+5FWT1yVT+xZO7NNf/v3hZ/wj4ceynhD1irugJhIQNf6OMLn/WYVAF8+Ptvg1UjjjmAxUY/GnIkrp39P/U7zc/7HZ//Mx8V3x/+1QHy/XHvrseq1Hcdisy6GR57btNre6OJ766+pwapaXfX/cKFEh27x99hTwtPirWNAIEBNYTqikWP0R/IErgScp9XQ9C9QapQJTSN+495oGwEygvBJUE+HeXv+/8H8UHy/zP3zG/yPie5r/uVwq1mZVcxzUrVyX12y4rJp+XbbXcrXZ7Fb1qhpFdl2d4ZDdxuuwHeGzwx/x735ceB8pAWKUlYQgpBW3UhljiHOYGowFRo3gllplPQr/wCyfTMC18kkx/vb+/1f9vz+///EZ/4+JX+n/2y/agX/3D4CU3n0BvFTbsmWHVZHLan3ODmW2OmZnsdpXcpWd6lI258uWHfhRXaDJ++so2s/3GvC0+O+fFkK5hIfDGB6DRL4WNDBiJhdQzOvEC0UN4B9AJc4D8oQgYoj8+bzA+UTe0f+Pvfj/w3z//5h4hf+XuZlvRvzD2//ujv+p/a1ei7GUw0o2Fa+zW74TWd+1x91W5vuh5GU+qEFcTiN0+6Fd3mb/v6eFnOb/PZb6qZsfpPOOh2n6isHUjG0ZHpNm+KcpmSPop3d/Z7wV1jAPfmoafs/7/xf+z+U8//OY+J74/67h56HbHapivxHncn888dVx2WDFP+2P3Xp9q7rifMyHZVVlil8YFzP+n/GfWFDglFCcYCqnjjoBAShEYVAGkGgTMZgCAmp9YpEcYMrnmiRGU0gGs8U73v8x8jz/Q+Xc//+Q+Ij3f3efALCujxnHus6g3Ay8Osp9c2R7tj2vd0Od8dNmYMvLRsldfVtlWSbZp18B+rT4m1pQaoN1nFDgTAqs7NwH7QxRkYJ3LkmBckBxp0zy1E3zAH5aCEKD8inZ9I79/1ICffH/nfn/Q+Ij4v+uANie8u607MsLH7tGXI98nStxG1f7W1ucW1WoXVPsVF2V3enCc7U8XtoZ/z+IhVLRyIi8zDvjUPhrA0r5qRvQWhnJdEwR6HSZg1xPTy+ClHsEa5LJKh/fvP/zlf8nZz/P/878/yHxwfv/Z//PN8bTgv2wMFxFZY02VPGIUCfOogqYgB+dl4QHahjRKeLh4o+CZ4JZjtxfmci1jO+5/4sT8rL/Z67/D4kPWP/FXfvvXux2VVfKkcmx2ZYrOPQ1b/rqsjqOGzZA1d4u+5XIy916HKsOytV2rv//8ZeFU5EoQ/EIqcVzCSCAaLBJUodMYGoAEmlyAkkRTxUAqBLgEbZRixBYfPP+T/al/08q8bL/c8b/Q+Jr/5/b/W7g30QAUEhalQSbNKKJxmpMCMYlBQmF4zRdTpA+In80imirE8UKoyUWGin81CX4zf2A+m4yWEF1qa9Nv70116wp87LdZh0M2Qpuy74v9uOwPRT95Sqaph+ysj60n7Eb+Gnxv39ecCuR9ltCrUDiH4Wy2k32vtZbrUXUkTMSvIEkCAhHpzsC5TTXRgaCv95+///K/0u89P+p2f/vIfEK/7/y+/pdNgCbu35fcll2ssg6lPr5Od+zozyuqwvfVwOvboNcbpu8W7FlmeX4Dz71y00z239P938/LkLgMSkekARYQ71NICnimllgOpjJlTEh8OWk07gTKNlCmIq29px6j9LtzfVfvML/c/0XfO7/fUh8rf9fGYD96gbgt9l/hSQJQj5EJP86qv9j78qWW0mOq7+IqH15bDS2XtBAozd0vyhqffCEJUsay7K/3lnkdQxnJNi6IgMRvEAGlwAIPlWfzHOycgHFaIHzJ/wTbLQhQYOCREIoK6wPzAeNGcOWGaZdIEp8dzpQY3mzIiA7NbRZZ9dTO0/VUpRENNssK8qSz03bcLm0Bz6cp51cF3NxAGfxaBWBLyv5lxVoMyS5iqDfsCJwXtR7odN9rdXEMEsDd4hy66ViXBKjElaBu1lHnFb8U+P/2/3fc/7vnewHiv9jOVJ2bg8DARm53rK86+ZuVxM6DXQ9TKD1d5drmTW9qHYZX19Yv30wsP8de1nRn1aRpLZebaTwhsABeYj/mPIYsJXI2Og4V1xSQzkxhmNDtQmS6ICM1sSZj9f/vev/EW/1P+RZ/3sX+4L5v9v3f8NpEvOWVSPPq22/kOt6OIo93/MtrXvelc1VrOtlIwTfLWxflzXNHzHn/95eVj/9xwpLhaWPQgXLDbGBRZ7GskbhQ2DOOoHSOCDLUv7fB0tJdJ4SDy+DT7tBPrH+l7/W/wP9f8b/u9iPVP/33P/9/fay+qtZoSAF+OQ07YsgR9MoUIkoEUDwWQgkJfnBiTONhcOWopCGgCGtBAKlgAP6zPpfwvFb/v9Z/3cX+6HwL7Nyt2+O16GW+3ocSM0qzjdFzbuKyerMr0W/jJOYNtVM1rzJquKJ/4R/qgMmif5HRJFHGHHnCUORIgrvKIWjB/gLaZXy3kRgAN4aiuC8SeBWfXz/N3nX///a/8Oe+f/72Nfr/7lN/7vLcb871aLgbBhyuh8Pp2MpSLPUm2EaRLZvJ7k9ZCO/SrYrWpHn5cMnAAD/P61sCMgTK5kinlJBmYFD8yy1/ygTUUh7gBz1hsGHgmYxKCBXmnCnpFGBfHz+5zv+L+jr/E/03P93F/uC+L89/qOgp7bfkN36UAHdF/wylAur1tVczJu+mLlcDkNOaknINFzbjGUPP/4f8B/+fUUVokYj45xDTnntrfRBuWCAyEknQA1wzaOFU/PUs2CJdAzTtAcwKhrMh+//3vf/scT/GcHP+X93sS84/+9m/G+noiKyb4axEsu5aE/b9XipssumkmU9MDluxqwftvSay03HioWcH7Lk91f2hn9vLRaYC+M1A0+esI8pZdFFBU48rQbgLnDBqIUfIXUDBa2CU8imi5wP7//7Vf/f6/4PKZ74v4t9xfz/zYkfxzmfs2vHjofDuty1LKesPORslN2habeX/WlTbA68KRjfDXU1nK79I5b8/cpeVn8MK2mB3xuCDJExTeB22kfp0gRQKzSnGMQARl4hOFBmTfCWWc4cJ4QZju0n5P/Ru/r/1/yfZE/838V+s//vu8GPgnEBEYLTds9IDYYogiJBOJp0m6S98UAo4ZGB58taAeD3MmoLz45yICK/u9pH3Kz3nbNN3tanaZMfyHYaDyLbTOW2GbLlek7DfboT7/qCD8P+uN6X/b5a9g8f/V/r/35eUWEwcdiCcRYwDkJYg6PTkUpptQlEUEV4sBEZzjBP20GtMoYZocCnf5z/v+v/pa/4F/jZ/3cX+4rx/2YC4HgZdpvNpufzzKZzxQ7NVuTz1Oxqmm/Pdc7rS55fWn7OppEep6k+bx/dBbys4s8rLRxT3hGJIyOaKKulxhY4uJRwPgRJ5JlnLjX+iagV5oGlvV9COZvWAXx8/8e7/N9b/S/hz/rfu9gXzP898/+faC8r+4eVAN4Gwh8rhLVi2jPhJMaKEwX0DgUhkbTUpKUgFBPGiGSaOgYvSeRMW/yJ/f/wEKb5v+zJ/+9jn9z/f+/2v9vrADaHM2824jwN5ETnZsymYTr343Ds5m67nI7HbMrkvlzz02a94XlF590jOoNX/CvJuHcYAr7nUsZIgo5SRasCpeAVInptzE3inFpvpSTUKRd50BpODonPvP+nb/u/CXvW/9zFvl78v73+d1yX27wtRr5tRS/quajFsAEykO23l826ExPdSYj7J5EBIyCCTBV5dPqf8n92xXjAUlOmcWBRRgGeWQclY9oAJBMl5/BmIODFmcOC2qgJsYQZpyU1En98/tf7+Z/f8P/U/3exH6n+b2qytiqOpFu2m2Fod/LQ9QO7SNlNx3bupmU8ncod2ZO+2i/NQOhJPPG/+j3g3wiVqnlwtNEnP64RM9pQASdFgwRoeksERRh7J4V3BhQBV0pR7KiCj39m/v/b/h/2rP+5iz33fz22vaz8X1dOKB2idTGGNPRLxaA08phSorkxzkpEJMKpOd8FYIngLphVkdJUDMgV+8z93xy/9v+yZ//vfewL5v9vC4BjVk7zqV9O5+zaXndtNzFe9cPYim4mU1bXp24p65mNy1g1DR9288O7gFf8Ix5YsFEgE6zzjARjMHNRG0RJCNEgpwVX8EWU50Rg4lBME0OsZoQp7T9v/hcn7LX+Rzzxfx/7Tfz/v8Z//EPOwGmXLv619IBuJqmAeAICgLvE6Tz8ipamJGHUOAWXAPGEKQROgYAm4O671QC9yQf2p81yyZehEudh5vtp6uZDf90cc3bo16WYu55c2TkraHmhdOnIvs8f0Bm8rOifV9I656kwQoDztoYSKZO2D2DEMxBuCgSdtIKKCJAPQOKi1DpdBUihLfuw/v9l/xeTr/W/lMon/7+L/Xb+3zsH8DfzQP4hBxCVZABnYx1TgQfAuGPcMIN0qhCS0SGkPbWYYO2JZFRhqb3UEH5MII58tyCgN+eB1FdJ18Uewv9Syks7L2N7GNt124xLuzldLtv9lOdtTuieQ9wR/SFvHy8dAPGfrdLaDyy0BlnGAgh8FEjkkqYt32lkM6YoaAyQl1x6jpNK4ALkngnRS2LDx+t/383/+jb/mz7nf9zFviD/x/jm0O+R5cUln4o1odW5l+vDZZxO6266bOtjkw9it+/P5/LSTvNlS8ki2S57PMj/yl5W/y1X/K3RH1nKMA9UUK8J59or6WMa/I8xt+AOqBQqYAo+HN5LLQERHhnJtfz0/h8i8bP+5y72I+X/N0c2DdfDmg1zVZZXwTbVvpM7uZ5nPhR5Py18aYqsPM3ZWebDth+aB2T8v7ZX/KfdHo5YIkH2p+0eCFmlogViBm5dMAs0zSUfDqFfiMCJ9QIba1EkxKd84Cfm/77d/2H+nP99F/uC8V/c7P9hwObroyBtt+Z5V7frUylEtilGwa/nrhUj6y55X3fXsizyKTvx6dHGff6NveLfWc2V4VaJoBADtm+UhVdECem9SQKOgBMwznsqJBWEEk0lNUJgcPlGfWL/L6fo7f7vqf/vY1+v/ud2/S+b0nxfOozXXdOQim+6gbNuV5RkErt2d2xFMQ9Z3Q5iPRXTupr5w7f/pfv/v66CBsJtiFISB0m1CFZbkTIzkWNuEiqNRt7DGXIGnC4RPGeEMgpJT5X+8P6v9/gXb/s/8bP+7y72I+F/GrtiL8djcbpWfVexKZPtrq8u47mer3XXTN1m7LYnshn3RU+mY705Pbj6/4Z/Qw3oMRwE90amAo4ASi56BWHfEAzKDWRB+giAnjqPKQuEWhLAI6SibvqZ/T9Uvt7/pTbAJ/7vYD8S/p/9P99vL6v/+vMKAnla/osZRiLSAKreBSkZJjYgE3HknBL4UwByjuBAmQAx4LnlXEQrifh4/u9d/p/zN/3/5P93sS+o//HtfR/rS10faS67aihPp4FNS85pJadh1xw26wOpszwreSZ53tHLVbb0eHlwBvCy+vnnFUc2BC01yH2dxn8gqYwD6S9wWgwiRSoPkCkpCF5BoihBKkQhNVAAoQnwhI/in/Ff7v/J2/5P+qz/v4v9Zv7HpTvXRf+7rli2/1sR0AzH33V9tt926bb9n3EQECkQVtR6kTpMfBCSUupZRC6NllVOpjYSJUTE8PihNIYCB8y41N5bajX97gWh9GaFIB/2i2jOvRxK2bRNP/N2M5f9XDfNmVVNv+ZkarfrQ151sq3zQRabH5sivKz+9PsV99hg6zUCfU8U18Fi4Y3yjGMDTNxyEPwITpERFhnWWFlnhVJaaElk+Pj+7/f1v2/5P/zc/3Uf+4rx//YFYLYf6/OhHkEDzPNlzne78jB1Jc+v7Wlo2X4q5fo8NuwyHeRESzmKHxvd/7+9rMyfVoJaxKPjRFOkDEY+SkWDE5obaYDzRwSuW1FqVSrbtMJhHLGQaXMb8Up+fP7XO/xL9tz/dUf7ivi/mQB44v+77RX/RhvmNE3FPsjY4DWEeDgnOE0OXgD4GjHKmiT1wQPAt7EepIAHNYCkj4p8Xv/ft/2/DKPn/I+72Ffr/9M3g/+5qKfrvrqyy3mcWCXHXUnOdE/EVhyOR3ad10N76S/stMtyelr2+/7y6OD/l2/4BwVuqfIJ5AEpGaTjLuX/wS9Yj6PhyFIatXCOJ9hT0GeIgBsHdRYpY596/0df+b/kT/zfxb5g/v+mByjX3WnY1NfsuFQ135cNbY71ZT/mh+Yoz9tq3fLN3CyHuT5vr4dSLv3p4T3Ay+qPZGU1Ssu8qTXIReID0gZZTLERkQssqTYEgO8kJprAoSLw7hpzj6hxQAfIh+//fpn/lZa1vdb/kGf+/y72xed/MXHLGfSSVEdxGU5iLYd9v2eH80U0p2xTETIu2/2wHMh63K4lH5fzsi7F5iGLgV5W9F9XPmqW5ngL77F1wjIAtY8mgtSPImoO7E1JLynBFg4zhhgoaAKCg4veYRo/tf4Xve3/eOL/LvYF9f/tlt9Lc82bYspYRTakKqsrrQ6UZ8fL0k38NLTNseKH88L4+roUm6Jkm4cfAPay+k+2EiH1ZXLp4SCFAm+QynyEFpEA/o3DgTlijTTGWhIxcgzh6ClDxsE/Mv/h+/9f+n85fs3/M/Sc/3Mfe7//59ftv//kOiCjDHMYWWCSmnsm4DlJWMeGY3hDCh9ICJJDCNEyUh8w5YwGJLE3Qjv63QyA3CwGKHi2p3Uj2XietnOR0+6y0OZMpu1xkc14gL+04nI8HHJS8CPpZ/aD3/X9PXtZ/eHfVtIaxcFxW9AAlCsqg+VKY+u9Vy51+FF4Af5ACGu9SmOBlJBKSoCuJUh+eP7HL/U/TLz1/yDy1P93sS8Y/zG5mQHI9iXPm/Op6vrtdns8HoCzTudjd14a0hTH6TKvN/32mvGGnYf2sOdV8XiQ/5W9rP7ylxWcjEz9fEK5COI+cKPgOJ1UHhSAVSw6Q7AhQmFChQOKzlBEPEZlwCUQ93H8v+v/fbv/Z/LZ/38X+5H6f5sqX+R4WgP2ZV2es+s8iHXfnk/b/UK607HhzTDxpstoVrdnst3J7MHRn/Dv+Cqt9IUI7zz8wEDRaOSISmByRtIgvMDUCBatQuDTMXA0p2yQ7n/Yu7LdRrIj+0fi3ZdHMlcyV2aSmUy+3dULMOMxPB4P5usnUmq71dVgo8sSiFaTIUIqkaqnmyfinLixeBXBITClPnz//47/o7f9f/QZ/+9jt/n/v3kdYCOJQO9BTwarIaJoC/EkMOowRsaa9S45ALk0zmgLb3IvFJFaa/iJELH28+b/zOwqtmm3XAHnaZWe6t3UkO0gjxc6L+OpkcmR5oXg7akU9ZACM3jAccAvG282FFvJ4Dz82uhnpHKCKKMU81hxBvGdyIiBmis4NBlWSsCIX1d0IqIUN58a/wViz/m/d7QvuP/3F+Z/d7I59FmxkH6aOZtzAcC+nNqhzOt+rA/dQbbpfsmWc7OQfVX112f8X/FPNDERBwwijhhPOHJIYLvO9wd/wJBGAXSaRwEzgyyJhjFQBTp6DDgl6OPz/97v/32b/4XZc/7HXewr6v+b9X/P8V/fbS+b/yMbCnIeR8qFUpEyTaRwHJwB5yw4RaWynnhlaJAxYAj+yK1QNeAIyDrdlX68/+/d/H/+qv8Rf/b/3sV+Yf/vb7L+T9yk+9e6OzQ71g1FWSQpzS5twVOZt801XWgh0+SQ5fSU9tN2vFyK07g7PXrub7WXDfnTxoOrBs3NTRQyGOkB71E4D86aelBuoP65N+tQQOmEB+1vyLrkGQQDjy4AMfjE+j/0Ov+bYfLM/93Fvl793+2SH87y81glOTs1Y862RB5IXhc8P9WJ2KZX1iXLmPPq0iw1+ATesP706OH/Df+MKkGxVyoghI2UQPUl8pa/rgMzKhBmLTZACrRfB/QLHAW3WiKFjfZWfHj+17v5//hN/2P+7P+9i/1+5/8Pu5a3h2Jb0KzYn7N9T9mxHNq0KHIu+qvcd03WnGeapYepZOn1uJ0e0Bu8bP7CN9oqAhQ/agSi32h4RcUdUP5ICaCfx0ix1CHQtSnABRQDHCJdyZyUClzGJ+b/KHrt/5fkqf/vYl8w/3dT/leX7bkeh/48dDPNR7LbnYrLITsk+2TelcO5LMc9bWS+605VOXMyTg9Z8vsTe8U/HB/HGjsulAbRZgzmCLlgo49Sri3/IMsRHKaCj6iTwBEYc1F6JZgCKvCZ+b8f7v+e8//uZF8w/8dvpgBYt6VlPfWZLPnYZPlwzor8lJ7L/pLW+dJWU5MnOz4VpOFDkcnDtnjAkP8Te8W/8S5qcONMw4kouh5gCIg5hxF10QjrsKaMcO+0dshShamxAv5H1ATcwMf3/5Fv8S+e/T/3sS+o/2/G/13TFaRaBtJexVKelqlLRXci9Z7ynTzWZ0mW/f5K9/KS7GRad8vu4dP/gP/4j82694dR5pjxSEckTeDgBJwUCKQaoohyqpwCYsC1BoWgJJJxbQ32VBFqPyH+o3f1f2/7f+RT/9/FfiH//6uCPwoGBCEheN3uFanBeE0NE4Tjmgbg2huvvA7eOkOsFYB+D8+O5YQoR5kU3633b6Kfb9Mhv7TnyzLNvJLLOPfnJMmv4yVNDv053e2v+wM9L7ul4nN7aLfj9PDsf8X/n/gmRs2iDJGGFeoRCx6sAIEGiFzdAPLEOElBFngWJGKEBvhHkAHDCQdDP5z/f5f/Q2/1vwI9+f9d7Nv+33cJwH+rGjgS4pzj3iOpqbfA40A0guhHPignpDSGK7y2eRtiwrrnDUf4a+p1tFZ5pr5bDNxs/zmfF3o9lOUwZVU2d8ctr07TlY/LfFhGkZz77VY2S7oc6iHtS7FU8vqAbOBlw/+wMQTLoL1YLwBZiMQFCQ4BBRwB9WhtDVag/uGn0s5FBV9EM3ACwWHpGOKfOf9LvOb/OX7G/7vYF9T/DN+CfFPXA6mGPpuP1ZKe2yE/JFvaHa67czPRZp8ROl2EqLZyqGWXLVX+iJD/ib3iP8KpIcs08ow7xKIygQbFjaKCS++tQk4RIkKMFI4NyLmFowZ+sO4A5f7j8z/e1f+TN/2/uoQn/u9gt+v/f94O9KsKgu5+AXhTELTDmHSS74aSsjap6MwO077J8j0ZBDln3ZJJ3pRjM5SntmDj4XR5wGmAL5v//vsGIweRXDLFtJSB6hhJjCgiFSSlQSqxajaDtTJwesZq7zzzSEkJTEDrj+//fT//G7/O/wGm+MT/Pexb/P9k/verIvj4/G9MpdcWYQaEgIBeVJQCn9SKRo0iPF2cE+zWEnR46jzyyBIEgSZ4+EVgof33VwjdZAj5OJd5lw8DvVBRJad8n5wlPe6zpOSkz9h2LrP2REnOKnHm5LiMl9+3T3jZ/CVslPIGKRawCM5jJp0hWgtnGIR3DlIcC0Y1ss5pAQwuIuYtppZJaSkD7/7x/d/oHf//Yf/3U//fxb7a/E9xs/tHdqKriuvpUtft0Fy3+8NIr5fLwOau2Mptl85JP9fJTu7amU99UZMHbPf7mb1s/vrnjWVIKfC4RGmvqQDECwJqn3FKFOdhreAImFHsfFy7gYgzAUdrOaYs6vDx/Z8/zv9jhL/t/yVP/X8X++T5fzEyqwhjyErCFIaHw8BzoyyPEFEUYw58goPgH5nmGnslHNJKGSSBFziGwnePA9Y3R4HM9bXaHuspOe9PYq6JrFg5pQNdSpEeil2SwROXynlKx7ro5roado/oDl429g+bEIm0lggjEDA0iTWzEPpplIFTgP/anx04OG1uNfdAyzQFha68A86wbgP4+PzfH/d/4Tf+/9z/cyf7gvk/fLsCYKzH7pgNu7Q5ip6VHR8b1i77epiqbuSMHTtRnYaiOC2nXX6Y+rI7PCLo39nL5n/+YyN5oGgd/A1yS4joraaaWOkNvCDECyAHyCuGRABlBv7d+YA4CAQhgTgACfjE+t8f4j+Sz/0fd7EvOP/ndsLvOf/nu+0V/9rB2SPAH6dwgBE7gqgnCEUB0AdP7WR0r8sARRAmchsJRl5S7bHTCoeP4x99W/+Pn/m/+9gv6P/fZv3PzdV+17LJy0siy/OeZu0yFH3Jq4Rd2XnYTnl+3if5MU1osVzZfjfuJzYkD4/+Ff9//K8N9R4ro4UgwTLDHNB8bSmwcYEpaAHjLQOaz4LTHuKzDkJrRjWcnxBGRvnx+r93/T/8Lf+Hnv0/d7HfU/zvZFkwMfRM9tV8rK4s20+8OB7FPB7Hqj/Vx6w/V+Uwi8t83pZVfawfnP2/3v//feO0JdIxBl4ZwzEZy42BQ1rH/jquHeEBTs5SygLA3xkWotfrrUDgQhuiP3H/zz/z/+S5/+c+9gXxf/MG4LrsRFuMVZnVVSb6fLgeLtuhqNuawid1Lodkl/T7NF/YtjnRSeyf878g/v9lgwxAzmnCKSFee++Dge9Gh7XUB9GonQ7WBUPgfSu4Cp56QD8T3KLopPv0+h+G6VP/38W+/Px/evMGYOoyutstLLtuRZaRoSO7advmxXAg1+uZctG0x6ZvqmHirTwPaV3lj0cHXjbWb0S0zGNMpNKMBWqYdiauFJ8rFJGRBlPQdfB20ARRIkDjyYBXp4GsQ/rD+v/d/R9ja/6PCPqM/3exT77/0w7RYNdxUp4R442CwKFwEBK9PlRMIEEiU9KoCHQSaY2pU0EQTrhBwn33XYC6OQxof5ILHcmxEbt6KOb5kpFirrOiaoprzrrduZ+yJkmWZCJFIZtTNx0fD/0/4J9LxBTiRCA4iEAsdhpZQhyyMSLkjcfr2h/GvEEmeDiw1XtjJkJwSLlPuP97V/9P3u7/xLP/9y72Be//5O0U4LhrhnS/JZkQ5/FUyjo5HdLrIOicdedsboZ+7Mu23Z7bvRjK80W0j4j59/aKfwC6R9wDtGkEwoYCULjoJSg5gYUnKzPAEiFQchHB8Ung515gDT+kkvZT93/j1/3flDzr/+9jX63+7/b+7y4bz8l1OdXpLGu6312SumO1kMN0maqkyY+n87XvuvSQtmV3aQ9l1z68+l/x/7f/3WCBFQKgh0gJZmvkl5wyZdaabMOBulFLA4dXxBQIAcg7phzj3DsEfh59uP73Xf/vWviz6grxrP+5i/1s/te/BAD+Vv7/JgsA1c1S/6XedjtOts12y+k+H9j2fOwvY7XjC02GvOiTMRnrpcioFO3U9vv9+IBk4GXzn3/cOOH9GnSxcjGgAJws6LVdIzKDAkA/MCYxnI9jGMOnVjK+zgeKgggLTuMT93+DQHzL/z3j/33si+//vj0LLC173qain8+ko0s7befz3J+mczMuY3btmmY7b2Vx2PEu3aU8qeiSPyIdeMU/Uj5EyYOK0puVCtjIhWFwhhxbRAPIf28JcH3gCdKAr4g6gg+w3mKhQNR9OP7/OP+P4bf+f/m8/7+LfTP/533+H0jeNy7gX5TgF32Ap84gB88FxwHChKFOWMm5kpFbbMO6WNZpRLBd2/+CpIQqGiI8c17AU0Lkd+cDblKAYdt0wzKP6Xjd9vO6AZSOybFu6mM5SyrT6TCMVdqkzXCtivSY75vy0SjAy+YfcbMOZUEqOgz+msiIsMWRc8mA7rtoEF4v/4QHam5A53nnwUXoCEemVdQyiI/v/35f/4ef83/uaF+8/wejm8nAZwPQr7E3/CsbKebOCqS1UCp4IoAN6BixNyE4wamR8OWcJpZJE8naMAx/6Cxayzo/c//X2/4P9Iz/97EvmP/HN2/8j1Ml8qGc9/Uh3R67U8dP52teHad6P5bD9nqpk62gF8p7PpfDsiR984ic/729bP78t41y4JURHB+XwghqrRRMOaD/zr4iPyDn4VAxNhZogg8EVB5m3inKiI784/Ef/wz/z/1f97H3+Bc/FQD023HAv24AoJIMMG6sYyrwoDnEdW6YgTjvHJBLh5D21GKCtSeSUYWl9lIHC76COPL99T83MwCC7dp+Hls+X/PT7nAVR9Y2Mpnp7iqm9kAJ66ZT2k4dq4AnLFRsH7AC4GXz979uvMQiGB+Aj1GFsCM8Aonj6ypAbdciAOdA+YPkxwG7qB2K4AowwthhUHafWv/PMX6b/0Ge+L+HfcH9HzdvAMsTO25HIuXI6mq3L097WhYTXVo59rwnc90mlcxKcp2PXUWSbktOjx7+3/Cv14oswzTIMm7XfR+OeiHxuvOLYbrm/uGXyLwiCjkGsl9EF7QgmBEmo/74/N8f+f+a+Fvv/579//ex30P+7+YKsH4/XE5DfS26JRsvxfV8qXvanpricNynojj3Kb30y36Ul6mlWXUgsnw0h/CycX/dGOIsjRDNNdIRnLP2TkqFeYQX6HtE5evURmwhOjviI/huFta7/+gY1vbD9X+EvKv/p2/5v2f9313s9v6/n9OBXwf/ezcAkJsTwI9iOp2adOiLcSh2++2xW7qxP9bt9bSrmqGbDuREeD6dk5kP7SFPh+7hBMAr/jUXbh31DUfnOaBRWR8gBDtvFY7SI4Y9nJA2QiiMkAFHTb03AZAbMAJX8In7fyimb/d/T/5/F/t6/X/kJv+f6yQDgEuaXf6fvWvbcdxIsvtFpbxH5qNEiZIoUjeSEsm3vHoXswZmjVkD+/cbVNnbNTbkdaFqBFeLgUajuqob/ZA6EefEdS4Q46fLUnElt3VRNHt1Za2s+/a8OgyilfyYX6v58tnC/e/sZfZfP850QgZGuWVAmIv4lMoSpYziWnJiEeFCC6aNtcp69N5+7BMO1HgaIAXh1efP/0/zPw+yr4f/+/q/Fqf2rE5rcV5X1UHND/2wZfP2kF223SI/sfV+J/lwVlWfc74txbme7n/d8E8YIx6ZPXCaRujjIzpGjOSoywjKfJQB6BUIQTFHKGFKukSoReZPlXbSfDj//zb+3+b/GYhJ/z/Evt79v/v7P1bHfb9bXq7L/tIWXd92qxL2sq9O5WpzPhyL4TxcMlT7dbaeV4fm0C6nC2Avs/8UM0qit1oS7YW2KRozrvkIJnAaFb6fkS5yUATGrk4iXEzGEqftWDEcezw+fv/72/yfep3/k3LS/w+xr1j/v0sAxFBd8/lx3W9gf9k3AgRfqkYu1pvd/HjaDs3x0ub1aq+KNXJ/ua3K87M7gJfZD3ymkJMRyaR0zoFTHqKlUmsjkbOh1DcarHOSBeQB2iO1S5pKJSMAs8HxT+D/4hv/f53/YWTa//EQ+4r4p/qeAyiEOC42h4PcH1fHc7nI1/PrpRVilTVN1c/bqir5fliKxbLoik196vfPfgD8hn/OdIKkQhKGRG4JV9QACMDgD7cLny4KQ1NM1gTmpJVBUOo8N5pAkvoT+b9Q8rb/k4sp/j/Evif+P4j57liIrOUwRv/59biq8745z9fdDtQql7vzoryuSrbdooOQTdE9ffhH/P+PnWmGodxRsKjluaOOGc6Jh3G/t3Y0gHEKn4olpolTZhwD0AIfWJMkOAVuPrP/9zb/x+S0//Mx9hXj/93+313dHHfXLFfLyz7PxaqF6rQT4lLPj3157dthdZgvdptNtmXNVapica6ePPwj/v/+8yyBRl4PniaiFRMeQnQpRGWF1db5cbODAS+F8iwqzhjzLimJfAH9QrL+w/r/Tf8Ph9f+XzHh/yH2PfT/3O0Anvp//l97mfmfZjQh0plymlDEIvPG2cRT8tYmRTS+DXALRDnKjBeSorc31geiEqdOc5o+kf+PX9/uf0/4f4h9T/W/af/3++1lJn6YGYS9Q1etx7Z+RaPVwiDGkQkEm+LYGZiI53ScBKRWaAS9BmR4gG9KItcf5//f7n+x1/tfnE75v4fYF+T/kt9t+J3uf73XbviX3ISULCp7L0PUgduYZJBMxSQk8cIgEcCnjSnYqIJVDCyhQKUz6Mhj+sT9/1Lc6n8C/8GE/0fYF8z/3Z//2fLDqVmyfLHZLU+g5LktBrFb7Pptv2y2vYRh02asBMaubXeai3n/5Oi/3f/4cSYsJzIRDPIRnEzSG68kDVxxfDiCXA6Q7xtBULmxJPlYCXTcKTJKROLMJ8Z/wW7zfwzYlP9/iH3B+I8flbtLv+brS3nclJdSbfv+3Gd5XmyudSGz7nRoT2J9LWBxvOzF+bqBKy/gop5N8P/GXmb/7WdeJBkdt0GAts4Rb4kYn84zHRlR4IiKmkdCrSZAFT4ksgKgSUshmfwE/v8m/y9f93/LKf4/xL4g/vXd8n+26YbVeldU2+3luloczlz28z26A9kPPcsWLVTtUWT71abcdjznMn/KnX9vDfH/8wyDO5U8xkC9RHbPJNPcj8f+BHoGcNHQhAFZUI5aHzw+XkSGMG4JFsLhP/rw/O+b/j/8z2/4F5P+f4h9Qfz/wQBAsz2uoe3muwsqgeWyYHkP80OZZ/MyE4eh4TzL2VEt+aXen+uqEcWEf8T/2NMPetz0YYL1KAKUDgSCFjHCmMb1SAN4TJST8aSLViHoYHkKXI+C3Xx8/xf91v8Dr/v/6DT/8xB7g//f7fv5U/Jfc+6INviKTkjOgLKQbjxRgiWOKUmSQ8Y4Hot2lEXF8LMlqaGC4s+CeXf6//60f3cY1qu+OqyyzT5vENzNKhPlpiiPRbm/brual5INl43cnXPW93wx3z07+m/7v+zMGhO94kGnoDz1xqUAIjHJjRWORCVAWKosgLOWSWkkOD5OAmuhtEasfmL975f4z6b9n4+x76n+d2lUu+GLvmSLrFxk3ercQMVqBDo/1qU6CD7fyEFeq4od6rxo+e709A7ghn/hKZPEORGQkRkdmKPBU8N9Qlc9HgazCV9PRHTiCl/NKIohezwa5LnT6Bs+Mf8vxW3/9zgGPOH/AfYF8/93+3+n/P/77WX29/+YRamltmPzFY3cC8OUMmEc/NUkEj1GewBDPbqBqC2gs+BWcOkDMyxSyz8+/0N+E//x6yn//xD7Tf/fX/7+l7rb7DeUh6JaiMN5vVlnS77q9mu5hHxfDcuer2GZFaucN8vjZV533bqpF8326aP/iP+oZoqOqX6uIXHBGYsJtZrEN/KgvWSRax2RFsRIg+RWJzDEjCmBhKJAMvT5n5//Y2TS/w+xL5j/E3fvfVzEdls1hRyYHA6bIoPysueHS9Vmp2HFrlAd+3aXibzYLoehaqDInq7f97d2w//Y7p+MQM+spPUyRU91UDpo9NToxYk2Y/9f8B7Df+KOWBWRKlhQxAei+cfn/970/932fwiMHxP+H2FfEP/0/tGvqf/vvfYygx9nBJJiJI7jP147obTRCMcUEjBpnUmaKcv1WCMATViMKQktI+qCYBlh8hP3f0hKxOv9z6n//yH2FfF/t/5f9Vk/72pRbTaLIj+JjItik4kL1Js9uoX1YbldbuR+K2Telrv20DX1FP+tnWnEdRSROa3GMT9KnE0E4zz1GoWABMUl8GCixMcdC4QqootILAkZvA3w8f7fN/u/yWv/D5vq/w+xr4j/uwnAWh2XfLu+ZqLnh4PctJtuW13z9fI0P2z4CTjkzaLtOnWdQ1lVy6aY+P9M8hmxIjgZOOU2jNW+yJDwY6An4+nWSEW0BrQnKjkSLdWCcc/HQUDqAlWefWL+/1f9z/lU/3uIfU/1v2HHToe1GOq+rsVhf1h0W15W+0UF3bIt2raU7LpfNLXsVm3bXJr8tH52+L/iX1BU/kEEo/w4+wc+CAdS2MT42ATohKEaxsqfFzYyGYViiFNqg9NgmRGfeP9bvO7/Z2LC/0Psi9//NHd3gUznP/+UveJfasuDspFAsFpCxLBPRFSSS2nAGR0tcFT+KPtdYJ7xsY3LBEeEB2o/Hv/f3v953f9NYar/PcT+Bfs/BLgQQWrFOAETfeDaxBglQbTjR2lc8arHu3FUeM2sBzbmnDxqBYEUIUB49zzA/X2gc5YtirJfH4eiLNfLZt5sjpfFajc/N/PVYn3KD/m8Va088a5f113dPeH9b+tmUmthOTNO+rEDYDzUQgCSBesStzbwBOPZH2QBkgP3jhpQIAwfGUMy7l9R/1MT/h9iX1D/w93637DcXLrlYbctpMRfl12x3ajmWq76uVyIVbldiP2uydkF2l3ON/v9evHsAuBl9uPPM5DjdR8m8EkoZ8QhqBn1yNIgkDj+USpPYdwLFClx2nmWGHCGT4lSLij5ifz/F/zL6f7XY+yT+b8N1qok2Lgp3kRjNfqDMYkEiaIuIEYQRvBvUKOItjpRFZ2WBJkmcgHtybvbge6PAp9OO1bU6izYSu0O22EJdafkaZmX164/z7u8yJbdrpaoE9pycTxl5ZPy/3+4WdTI+KP3XoxXfnWyYz6HWUO0oIGxSCn4AELYgKE6ElRu+DtGCwNcBg6fef/n1/k/Mt3/eoh9T/m/6f7P++1l9jc2s0nhGxEbrQhKS6RmMprElbYo9gWPwWsAk6g1+ANkcdFa42FkfF5YItmn9v++3v/gU///Q+w39z/fjX4SrY+EMao9skJuKZWKJEZoshhUpAk26GBicN4y5xSS/wDICCRj2nMB6r3o53eLf5fzHnaLqurn+/Nxt9wez2JRw5Ad1JKvLwo2kEPGr8vjwCq+aapr8fTk/99u+7/VLAqtrGS3il5MGN6tjdJJYWyCGIXCt9QWw4PRMjmJIFWKR0Z4Ss4BTx/u//kn/v+6/w+m/P9DbMr/P3v+/x8/zSIzFAyJo4NOAuk/Om6mMQgLfDiDCkBGyaVlCf8ElmlnXQSL30oo2iJ8WP//Pv4rNvH/h9gfzP/8JeO/IvcA38+X2ak8XJfZhq2ul42aL6/Fat/Oh+546QZRH2TdbGXbrqvFumjWu+HZb/+MdsO/144oA4FghNfeoJBDIkAgSjDcKJo0eJMC+gcWE/6GoiA6CA5AWk6MDZ+Hf0kFe8X/xP8fYn/A//+S83/m/vwflE3f9eXilNULmW36CoZLCafFpj8NXJVnaLNVs7syDtezyob5Ypj4/yv+tYKRgrHx2K9XkUsNDolZ5AzY6AhQEADj44gQFTpoQalKxvCkfGQK+Ifx/43/y9f73wzENP/zEPvi/F/e5f9Nu17vVsWiao9XKNY8P3eHeqNO1/Xq2OfXqmx4vexOsupKWa7W1+viKZeBvMx++mFmScDwblQUGOiVU0R6wYi0MSTHgVOOzlr7RGIyUYoAMRonRocRuSY2fOL+z//j/9P9v8fYF6z/36/59ev1satKBPjQNscqG/g2m5+bTqLmXwyVqNUg+eJ66o9yfS3LS8FWzy4BXmZ/+3FGDMGwj88fiCKcMk8oFZKGiD+QMUqN0Z4iTJ2jNkqGj2kjdSJqAOGY/fj+z2/7/0Dd9v8RPsX/h9gf7f/7U+h3ynoZkxIpjMNgOnkd8AMkk6VMIAcAmoJx1korKH6QEtfRR+dschK/5d5d/mN30V/Vl77c7OuqXmRlnyu1WcJue0C6fzmXq+0qP8oyz+uiq1fX1ZDn+254dvTf7n/9+yxhcKc0sWgI8xjiTfCUMsNSAn27BeCCiYkRIwUqPeGkdg6kJgTQwcvPnP8TCl7v/8KU/3uIfcH4T+/3/2XqtN7Lujmeu2XbHVq5OYrrcb0t59szb+anVXXNmMwu4rzpmxPP+uUzcv63dsN/EKjwFYp9N6ZlZCBRUB0chBTRH0gOLoC3KYVxDAiU0ElqwQO+HVX44w/zf/Yt/0fEL/f/pvrfQ+wN/sU/9///LgHwp/KBFgW/p8QRn4wMQgUuRqhTOzaVS1AhshhBpsgNJB4i5VLwSIAGq4zn784HMrjnDM79oTtdIFte5iA2RXk+H5oL316WeT+/skO23ZbN6nDJTvlimB93+QK//3zO4IZ/47hXGqk/ozYIAcwzihhHMR4scn9JwAIP2ozrwZTy6OnHngCqqR8bOe2H4/8b/P+a/5PT/P9D7Ivn/+j9Y+BcnUpR7+rV6ZSLoj7uS1VW/8vetS03biTZ/Zb5ALEq6/4IgiBIgiBIAiBBvDjqas/exrveWW/s12+CckT3ti3H9EjBsVrI6JA61KHoh+LJPCevlYRNPZ5g32Rtds03xeQDKuB9lUvZfEA58LSQ/7EQGHaVSpLEaJ1RVkhqlfNUTj0+iPIkBVcW3bPlxnkiwfkQXOKo0xMn4dX9v5/N/02Hv+/9vzP+H2Jf4v/3CMDfNv5nkrAMIwPQQFFVOkEmkRjptDnKEaqENcZYRH9EFkBIoAw/UsglwdEUIxdf7wJebAkcRTYcz7Bvq2rksG7242W/Es2aF1fRVftTDVndXVnVqbbeq1O/yuRHcwFPC8cXmqKeR+ccjZFJG2qINXe+NpUDjbQick0kMWA0Szw5AUE7I3lAnyCkfX3/72f3//hz/o/O9f+H2HvU/y/v/5vv/32t3fGP0GbCOxUtNTBd/aGKpmkDyNQQjGrOeAUhCYF+wGiplNQqmGlRMLfcWfr6/p9P8z9INO74n+9/Pcbe4f7/F+d/jqVcHfO1VDzPxLmtZLuvDrcdFJu2bc+3Tbft9v1Y1gMDUbf7pl/tP1q4/5U9Lf78PwtFggoIdCUoPiWNMI338MhQklFGmOT4PWmO/6QseD9lAoIXWicmODjz+vj/Cf8M2PP+r3n/50PsM/yDkH9P+Ffex4DqkSlq/VTnsxgcCGPT/GgkftokAcqniAGFBjOdlTRGeeBCqOQ5T2+3/o/zw1Bc21vWHXbL7nBT2+1uU1XVtZaZWF7Ox7GpWn45sVF2krUdLPMPHv0n/P/0l4VLcdrsZ6IG4ggqs6idS1MxLobgEedWcSunpUBRaREJBUWpnNaCMsVBvjr//9n8jxDk+f7vXP9/iL3z/J98Mf13KJr+doQ+u53reluUV7WE1ak8HtTtmi031U1ujkNZl1neVZuV2MNafEQy8LT4+fuFROlHQiAY/Kein2JaIEtDEkAJRckfWEpTHsc7hn5CcHTkSO9EnDaC+ajg9f0/n+I/f9b/dL7/8xj7lub/obwdCthm+2N+rmBZdVVV7ntxW+ZyO6zyLcurvLsdi+q6XakqP+TnZo7/E/5pdFwHoSnR0xUgTWlIOjlqCVPP2k0Yz4iyIplErNHCOUmsZHraDqzjG+JfPsd/mOd/HmPfEv5XNb/2w2bJ+1u12w2Sr6qyVWu1vN1Ev8276yjGwzbbNbfsqPK+6PrDjP/FD2xhhDT4alqpIDzKQI9RXkykbLrfLIQjNnnL0DskRcw0+o9vSvk0+ces1zG9Zf/fM/7pfP/jMfYO8//iRQdQt9fyuLwsl9tz3V5Op7UcVzd5ygcYLt2tZ+dmLzNVwXl9VM2t3u9OH27f55eG+HcLwWQSBpQ0hCUQWij03iz5YHTQTLpAPBPcIvghQbIaHxDVP3iDJCFq94bxX5Dn/d/of2b8P8LeX/6fv3z9q1vXom1GlakjNGsJ6waG9a47XcSl5tmSF4f9jtfZiXVtuzmrbt1+dPhP8z//vFAyWe4l4tu4SAzXnAoVvebGChqlFXxq4ZCEhChDjMwpnaLmFliiFsjr9/9+2v/ByHP+j8oZ/4+wb2f+/8I2jTgLvt8OvdzVy2sh2fm4OTMBR3U5Z/WuaHMm+6LM19tjUZ/QT3x09N/vf/68mAb80DuDj5RaTaXUlMoI+D4iRiW9TtOpX4OOPiouHAQaFJWUJEdoVP4N63+CP9//YzDn/x9i35L+R7p/YOsD36/H8pAxrpbNiNKfc3kct6uTatbD0O0yPlbDKCTfdPU8APi0+FEsTEwGeEIKp5LWBHlbsDokxLeIGJA153G6CoLsDUmddI5JGSSKAqGJIiz4N9z/8wv/FzDP/zzEfmf/1x8y/suX439ZDHBod+eLHBpQZVZ2wyE/i+vptD/k136/L7YSNu1mI/i53q5PdTbH/2f8Q6RT7p96AwEpveboz5OmIU2lgOgMn5aAezlpAGas5N4HSrlCnx9MSOkt9T+X5Hn/x5z/f4i9P/3/O+c/z3W5bvZyK3jf56y8bJp6J+Ew7lf9tZdZebqqYpNdxKD4enuSeb778B4A+f9PC8oYjyEIxDJljqAvl1xgaE9BJ8I8MnzviY34skC14n66+a2pogLjNb7nW97/BiLu839q5v8PsXeY/395/r/rly1fIecfYbjU43HL2/P2uBvUdsWPq13enlRdX2FTd7xv2r4vt7uPLgCeFurnBQ1AENlT+1/ilhlhpgCPMo1aTqM3HAw+L6cJJGXKMwjoAFTkVqUkzFvm/zl/3v9B1dz//xB7ff/vH0f/71fluNntUQXwXIxlLvYXxvoLL3tU/p0sL0MOfaOyUq3KYr0f8CM3x/8J/1PDnwrWBpAWHXnSVpuAFCAKFhX+oVRK1AEKoggQOElWUUuo4UIJoaV7w/q/Yvf8H+Vz/e8h9h7j/4sCALqq531Rd+W14evbdSvHbVm3CPb+esouwx6WvGiuBRTQra7Qbfcf/gA48v//WhjmKXoAbSQwbojjzt0XfAVCvZpm/YNSkicnfdDaCEKo9V4BcdYSGe1b1v9QhN7rf3LW/w+x91b/0y/m/2C1zHZ8WOe9ai+sX8vrUhXtZXsTl+ZUH/LTZZttRijZrcsUy87F9kMu/P3CnhZcLCz6YxKI1X5a/uVdiJYI66lwFAQgUeMeNAp/lOfIBdQ0BuASuvV7bQC/vmX+j8nn/r+5//8h9g7rfy+G/7n+9/X2tIC/LrSySN+mpT/SoENPYKPhxIbgY0hKJE6kdZLwoLmDoMFroNFoqkwkGvSbzv8/x3827/9/jL1D/L+o/8cKTk3Jx/bWtrw5NMthy/b1YVmrYdXv+n4v4HpYdq0Yir7vLt369OHp/zT/+8PCcU89qn43LfiyKN1CsArV2nTpQ+mkg6VJgEXVjzSBhhDBO4O/YoJ2wfvX7//9LP9HJvzj/zvX/x9i8/z/P/oF/rH2tPjeL4TX024vlyjx1nGjbQBDgIjptBvyAg1cQzKWaMWmWyDovr1g1MZEAmfavuH8//P+Twwdc//vQ+ydz//P9z9faXf8S44v5DkkYMJOrT926veTJEx7P9007GcQowIM8nJLYMoUQpwygsEKYcXr839fzv+DIjP/f4h9S/U/cezkpiouF3GRh3FTl6Jod3J1kaK9MlkUq+35dINsXe/PLeds1eWXjwj5/2dPC/bDQnFrA8FHQ2LGpxZgSRD4KPuVk5NvVhbVAcQkpxthTEbv0U0kFqWWgUf9lve/fpn/gXn+5zH2TdX/2m57LFU/ZNWFNafVagfrm8qa/TrP9jlvxo6xfA1HuWKX9nBu645/+AbAO/69k3Dv/yUuJUZAiiSiY0kYI+004oty3Etip5UgxjmP2p/bFHkUxoHh6g3rf/KX+39kxv9D7N3V/16M/pvdEca6GNq+h+FQLAchN8v1tru2x6ytJcsOF3ljvVzXF37Y5WV+rT989L/f//x5gTgHS0gMVHpBCDpnSVwQIDno5DgSPI3kjieUchZAMkXRXbikfXAMRdxb9v+BuO//YnP8f4x9S/n/lp/6szyV/FzWdSOz5jZuIeub/LIdlusTlIdKsPEs69uase2en9vsw3uAO/4N5UrHQBxwJPxBauRqGPVBRRIC/i0QCUnbpBMEyomOkQftkmSWOfTwr5///cT/8duU/ydz//9j7B3yf/1i/z8G/mt57arTqd6L1fp22NyWXdmsDstBFce8vly7rlIC+n2/zDZDXgz8ozuAO/4lvg/zJJqIbppx52kSE79n6KQNMKKYFRa9epSOaXy7wFGfK5MSSToq/ur+Hy4+9f/Cc/yXc/x/iH0x/3tuj/tt9127HYs//XIR+NDX37VdVhbt9JO/x0FwFojyhDhCjY9RGy6VQD6gjRIOowm6DWYTDR6dByjjSMBYg1EoBW4tZ/yrNwTdicxveojllW32q2u/upyGqttmV1CXNm+b5sJ2h/qohs1ut9qMG/wEbtvdpl4dzt+2h3ha/PTXBYCiLoD2lCnumE8xMkPxhfB1EkhjAfEvgpbBWcsIOoXEBeWo6KZzwFa8+v4X/dX+j/n+x2Psc/zLz+t/v64G/CELgJS+iPVsrLr8BAMbYTw3SAYOYliujt1p1yz5ZnU8Q74cVblfZgdVwY5B3n3bWP8te1r8248LiFozA0mBmUZ+hEYPMKm4CNJSIWnSjHNLuLBaWYhCChmQC4RoUMNp9Yb1v+nm6PP97zn+P8Ten/6/k5LfBPxut9/fWKXOed70XT9ct9WO38bzqagPq3PWFooVzbm+yLrAOFfvBgYfD/Bf2NPi+x8XyojgbSTcayDTFUbpuRIUBQGRCtU+KEc5Dei9VfA+JkWYEsGZoE1gIb1+/8+n+X967/9D4THr/4fYO9T/9EUHcB7VmLHj8gZqV1xZfRJVc4IKNu1qez1k7FxcYdkXUmwPtzzLMgEffgXQ0+Jf/nXhtYouAiEpGZnQn5tggjXMe3ywhHE/aQUaXYBOxiP5J4FyBywpqZDCpbes/wt57/+TMM//PMTeIf71i/if839fbcj//32h1LTPM7Hpso+yMnJPrOZBGclA4g9Y1CBQmjujreNcgUOOxwKAmhb1kdfv//+8/v+8/2ee/3uM/U79/28CP0HZHvHBqPYeErMU9SJJE4u0OjqBYSToYGJw3oJzEsEfVDJOAGjPuJJfzf5f3v6h8r5dFUfZnFWVD4fNdbW9rfdyxYDnNZeqqI5joVY5q+X5XN2uqvvowf+f7vs/+AKfhFpFhUs80igRfZNv1gyjO7EpQVCao4uYWH+UYjr9EQM6dO4oc+jt35L/C3XP/wOHGf+PsHcY/1/u/yurQ7kS1TiwvKnqclkOy7pRvKnxWz+us2Wej6fNVrRDvuqr8tw0tzn+/+9fFhHxLFJiyWlBkvUSIpeB4BcnhUbWHwSXNkRHElc+hSj8lN8NhIJ1+NRv2f8rnuf/+Bz/H2LfFP7n/t+vtjv+nVf4DtPC34Sx1wemAYyggXFrqYpKMc24l8ILp6cbAU5wag0SBa0oMeot93+Q5/wfkDn+P8S+pfnfc8322SFrz6ehrvfXW7HaHqFaLasdK075uF6Nmzofe3Hm6/FwWnYgyo8e/p/xj+BznDFukPhrxL0JSdqokyQMUS+VpQIdtiPUOceid5ICs1I7moCimnvL+j/h9/o/yDn//xD7DP8T2s/ku1eWAx2gZFQWKSMkjxGFE8ecEIlSMExwJWQK2k37o6yN1hipiGYOP12aU5Oi/+qEwIsLwfLb9brcHcY1X7X1tlDTVfm8LytRZENZbVVzU2W+GdqsWKrbRlxr9gHPAT8t/vO/FyRKbmiIoACiwIdIZtr5w5nzVlmNDAA5wXTxD4hQltOAmiAo/n/sXdmO49iR7S9K3X15lEiKFBdxFbe3u8IzxtiAYRtjf/1cKsuodPVopguZEKCW4qGrUyWgHm6eiBPbCSwId9hT8un4T77X/9g1/oPX/Z/72CPyf36zATCWuD4cFzIyREhz6c5JPaJsLkmyjDiOOnJZumzNmynP5+RAljabn5wBvO3+8fedCXDTWCHCGbbICSaBCu475OXK2K3JBxQxeJsANJhJiAI7CMgngSpggtEX7P9+3//B1/kfxPlL/+cu9njzP7f5/7mIVj7WhyFJeJk3+3m5sMPQNnWSrqivqzM9XyZ67vd4X7YNSo786dv/7/inGGxNHKdDwm9DFoe13NS9UcjZBEFUWce53iI/xxpZ63n4srfOXNc5lf7C+9/f7n+EjOCF/7vYI8b/m/s/KEnS835NWHLcH3BxKGkezRUru/U4X9qxnNKSN6e8PpP0tAxlzVHz7A7gbfdXvBNQEeeYBZsGAKZcW4wFVVBaY5F01lqnKXQAMk/w1hzQIVdQCgSXLwI1+Pz8L/6Q/9Pr/A998f+72CPi/6bm1/mYV3N/mKsoWovqeKrzoY3iC2qG6sxP5HIoe3ZamnFoTscax/x0evX/dv/9z53ZynmIEi2hltQryg1hWpOAxkDELacGGiUt9VgDxBCzJJAAZCA0kqGQMHxh/+9d/yukFa/4fxd7QPyT2/e/1q4l7WmOUtK3a8vaS7/wZF0G3g0ZOc9tGq8MJ+tMjss80zWe4hf++V92knNGvUAUamioRuo626ssgtYJElwBh1KGkO9hwH/IEAw2VDHurQdKEf/p+v9H/e/3+V/yyv/vY493//P2BeBhjy8jvSwxmkm7HOhaJ1F67pPjuK5TleBhWANBSI91SAni8nBE4+XZ4f+OfyO0JAJhq+SmAEqhRCGrV4AbKXXAvCGB/HOLTSAKzGOhA+YpUIaE4M89+Er9n/f5X4z56/7XXezx8H9b/6dJWdxER8ZJtKddX7C+LM5LjpKs7/tuyYbTUF7WtJoxolVf1pe4fOF/90+/E5iEJ8TgfbiHQw430o+xFFYYQiwzIQPggGrIqOIA2+0qgAEKhp89/sr9P8Lf+T/Ar/tfd7EH5P/oZgMAx1FcjwwNl7Kse5yt5/F4CHAfSDVnXdS1dZGWh7Tn1eUcJxU6kVf+v/uD33lDnAwAV+FhTGDgEBLLoWCBBIjgE7ixJADTSQbl1vWjm3ID8yT8sBEC/Pn7n9/3f77d/0Xoxf/vYj/o/zzw/g+L2vGAaH1s2aWnyXA6l6chyds4PsRVw9c+PxT8VMZ9X3f7jKX5a/v/l2/4B95wHgBNw7tw47304fkAkcryEP+FEZK64AC8BUhT4rRlSnnJnSAseH71hfu/NPwzG/45eOn/3MUeMP4LcMsFFOlcpll5oFWTzRNJj0lVlKc52w/JvG/o0LKyDAlCPszFce6mjK9PefPjo73t7N92gmoHAXNSAgUCwKkFzCIg1fVVCfYOI0EoUpgyEpw6FJA5A5WGQm6dgU/r/32f/+P4mv9D9ML/Xezj/P+v9P+uN4A+r/8HMbdSA0iCQ0BOYbF1l6UU2EvguWCUImgkUh75EGI2GVrgsXY2/MAgk/brKoRxVV6qcsoLulTFiRRFx+a+SpK25uhSoWHIhy6am2PcrHOHU1IX9Hc+IPC203hnhPEQOLc190iAuw0OQQQq7g3izjMsqQJcAKE0FQIH3q+J5yT4ex2gK/gXzv/9S/8HvPb/7mMPuP9zMwN47f/8vF3xL8y20IM9gRZajpkHyvBNDGBTcJQYauQs3GAPPABKayCZ0Jv+H5PCavj5/h/5jv93/T/yqv/dxx6Q/0N8cwBoRsmlPo8kJ8XCcYKOM6YHFKXzqWC4nvMWdQPDJML4VA95iboT+53H9//P3nbsP3ZQKIAhCy5Z4hDsA9iFVAKx4J6FV8JCICklFAoGJQ4fYakYB8YE9rbpAH4a/x/uf77f/0H0Nf97H3vw+5/spvrvOakvS4Mu+6WrqlOSTvyA4jZtznyZ9oesWFjWzGmV7qOhyGJaoiN9RjLwtuN4F9AvNWWQEAqoQEr5bduPMu15wL6zAfoMIE+DpwcCOaaE10o7yZkLDvxL739yfK3/gdf8z33sAe9/3hz/a9Jk39VJmh/rZI8JLZLpNHTduWUXwg8Z6YZ+mWg8IVTNRd0kfOyfEfL/Zm+7P/1lZ7ZuP+ReC4kVYTIkdMQBQIETwWFjxsQ2/OuZ4g5IwiHDNjh2rQL+ITbwS/v/9Hr/j+JX/n8Xe0T+f9MBRH2J59MhKUq2XtYWoYSX/YFc6qQ9tgW6VOdzimqanKommwjP8+jw5PT/Hf9AYC63cx9OS+6sIjZQMYawxIGaCR08tg3/Az0IxC04b4utNMw7CpAgCnj4af2PD/t/3/Z/Xvp/97Ef+f8HAZBfZQCQ/RZ3ID1VGBqIoIV+04oCwQtQB8W2YAogp0pKqQL7d9SHIGMh1gZYS5HelOcJ/Xl3cHMeaFrHMRtD/DpFh/hUMRa3db7fZ/l5HttkIBm/jEt0nOdNAWSslzRpn40QXPGvKTLOY4QEU4htmVtgdFgrhUImrrYEjWEgqfOUQEJpeEQjBVdMM2ldeMcvxD9+r//D1/7PfezH+1/f4Y8A+VEP4Lc5ALuliUZATKFzDihsmOaUCu6phtoJCbWRAEG9tf8cxwgL7HxINi0LvyWI/6wDuC0Hgg6noU54hk6HIWdVxeel7Tk+RQOmfR5H5yPv+DidWNzxiEU5iatn4wNX/EvtgdfacmM02mSAhQZk+69wZFvwx1BxoHH4TiD8iCtnBCOOeQEV4w5+5f4/ptf7n+iV/9/HHpD/85s1v9f8z0/b286ZHTd2m7+ATjHnoWeBlsngogFTUtvt5jfW22AG2yaBHSCK4m3+h2AmjTAAfOX9X/Z+/4+R1/7PXewB8U9uzv/lLYnaLqENIRVGeZfP7Dwfy+TYnChup3TtzunMW9LWQ4THKS+Pr/n/3R/5jlmqARDbYU/tTIC558wGbkYCK0M2UHKJkOUQK+KgApJL7rBBHlDNwyt+/v7H9/4f/bb/i1/1v/vYF/f/lFWKeYICeTTSSSWCPwjsknEPtUBAEoBA+AaUDAglfAgjm+S8Y5QYEUIJ+mlfcDP3HzgqKtZdanbgl3RISdZ07Fzv4wKhcU3Sy5qhwxgSfzquzXrIWdw/G/ff7G1n/rYzXELDmNQCQuJkYPTCk5D8a2g8xCYEf7KVCC2X1HMdvH14Ra6UItYQLfWn638f9n8wuO7/MfjC/13s0fZ/6O1iXzGtUYFxl2RJ3rOmKIboGIdUkjTsmPFxn5xjXl1o+Hg/NMNC6fHZg/8vG/7/zneacq49dkQwALkNgR0psdX/MMESb4u/ADlmwwsygSXZDrMHhoBAiNZCwC+9/4nhNf4D+sr/72KPyP9vDgDzpSn3S1qQYanxEa9xgPgyXXickmKa4jotSVFcovpULH192PM6a58x5n+0t90//hjy/wB4ZmGIu9v0H0eUa40k8YYBwDEgAerMkkDaXPiS9sBhiCSAABq9efcvjP+Ivu//v/Z/72OPdv+P3Sz2H+s6Xop9VSTtBR1431XjzHiKqi5rqrKKl7Itz0U15vlI86GK8ujpi3+/XOf//rSj3qLt7Kei+jrb5zaBby+YlBYEN224dkA4bhhhRHotONmowLYKGPyCQZ/X//9w/w/z6/zPS///PvaA8f92vz+bzu1lHgPXn+fzSsokzqea9k0zJMs5bbtxjsquPlyKsU0YqcKv8/KK/wH/AkgBqYVMb7d+Ns0vQ6DiXBoBubRY8/BQAf+eYeUICt4+uHXIAEMKei3VF/b/v9X/IGcv/N/Dfg/9/5vzgN2+qrtl6uN+3TcTOp8q3EdtWZVtNnHM4zHv+iKu4qpbizRuj6cqezZK8LZjf93iP5XIBC5nIYeSYBBS/uDL+bbl7yTAXDK1CQKHPABo7xlDm0KYDZ/64As+ff/v3+5/ve//v+7/3cdu4//XcoC/7f6XR55T78Nvk5aACamZo45gAyFQWjGOlKNCKqOkDh9SywTiMjBNJgAIKcLX3f/q1vRE9sOYLsV8anK+rlmUdQWhvDhNpyw991157Mp9u5Tp6Ti2wQc8Hxt42/3nn3fOWk4h9Rg7pbQ1WkscnPGm92E4t5AAKQl3Rm6ZAdFYbnt6MjwzD/xAfWn/P0SD6/7va/73PvaA/J/erP8tadrMVZk0y3oZmipa8Snad8NMl4wd1or0bKX4MLVLQ9OpLMccJc8W73+0K/43DU+kPEUUCKGgotZrhhje6gKChL/FVEkW4j1FTiPvqcPaeiyFogKZz8//frj/h/F1/4e97n/exx4Q/5DdJPzxPh3LJivHkp2WpVui4zHPpj6n0dzWl5akU84PzXgm2/DfhHM+vvb/A/4xCPkY59oAY4TfynuEKwUl23SBofIu8DjHKOce2etrShZSOiNE4AQ0EL4vxP+3+h+hr/z/LvaI+Ec3ewBRQs9r1zV91qFpXMtDl9XFMqGlmpNkH+GMdUvXDgTTccBLg6a+eHIC8Lb7w3/tFGUYQSkIdpZLqNwm7Kclp4wbahhQlJDt+M/W2THGKCcEUFhwCzzQCnxe/wt8yP+v+z/4Vf+/j/0f8z/oN6X7kChnEJUIhbxfE6K32jCGgS1CpEJO76mn22ifZtTD68FIrbaooYWGhv30wN9tbb8Q4hE7kKnZxzUfl/Mh7cialkV+LvoIt1kbTzHPeT+d8n5dhnxJnp78/7Lh/89/3jGLHLWSCeykocpgoTDngfJLDkPkR8puR92FsAhSwQR1XHuOJbFQQoDJp/W/P+j/fMv/IX/pf93FHnz+l7GbYiCXBjdFek4KwnoW42lZc7bEZEoWRs75XGZjdjiWU5KzfEj3Q1zyZ3QHV/yj7dSPBw5JqYELD+MkskRjCzV3dBP7RQIrZE14RRdInhWGbwJggfpT6dGn6/8f9D+/9f+2P174v4M94P2fm+1/ljJ6PpSHqi/zvJ6ypGZsbKLqiNLskETZNCzNJVsQpdM568Y84ecnz/6v+z9mh6Uh0kFhBCXBexPJmfQQGsV5CPXUGaYtdgBKzhEiCBBOFLWWOekstV9Q/wc/6v8i8OL/d7HfD//vl+owxnPOKzTvKWuzNFpwg/Ounhnr1mFO4+M5T3lF2qKfupKcnq7Z/7/YFf9OIKuDB1AhoCsM5KYH6A20VkOPqaMh5SdKQMIZAMhrFJICA6xBNmQF3LhP83/0Hf+UbvGfhO+/8H8Pe3D9TwhvigFg1pakL/qkbY8k75tzycqqYCir1haV9b7fT1GWlENSF4hc/oe9K1tyG0uuf1S8+/JIkAC4gQAJkADxMnHXsWOmo2fCYY/HX++8LNldrTbblljDMEXki6pYelDo1sk8uZ3cLoSoX9AfvM2MmEkO/4/c0yi1BRgCZyMII648MH90FfpgMRqrCTh7y4xHPr2mEZalGw78M+//0Kv+75T/P8qesP4v5aT/8Wn2jn/kAPHaGqGBtTHqncceqL1mRnPG081vL6JM7UDFeCDguSMlDHy8I8R7+Znz/+jL/b8J/w+xJ8T/7QLArqkIpP4so+243pdtm21W53N5mhPSH7qibfc5qVarsTp2hWg2fV+/fApwxT/mnisg91qhgCI1MkICAExfM8HgSxG1xVw5ZgMj3Hqe5DlpcFga75RG9+//f6j/Xe9/kHQGeML/A+wJ6383x/8Ocn1YLccxYzuyzy9NW+/mpNjJ+YXNT+3xeDyN+x0RvahJne0P9S7fTvW/WfjnGTOOO2D6zGoDFJ/EQJAhMlp4R+aJQRFJIZRHaeMPAj+OXGHg/whSBu3V3fW/D/P/X/b/iZj0vx5iH/D/lfwvJt+1EOy0S5u/WnrAN5NUoCB0YNzBozIPf0RLU5cwakw0BwfBMYOw4wWJJE2bfd78/7bt8kosxYYeyks3Ltekzk9jTVi7rsS+6E8E4v+83I28P5P6PNJx83ps4G32x7/NiNRYcKYZMYFCpEdJ6x8LERQ4Bio9PA2O0ptgHdB/6pi2zillgRkQy/xn6n+DA7j2//DE/x9iP8L+381xwGn/73+1t9nPchYDpT6I4A018CKaaEoVhP0QDLyHNcDkRLrpiJlwlFNuuGYccy2kBK5O7tf/+aj/dc3/8RT/H2PPpv9Bbg78bBe0qsRIjoe2v3SnbnvISLsvaLXo1sd8s+jX8/F0osuKZAtCsnEcX332P9nbzMuZYAhyfQnsnvjAJWQBIWqCKOJGCo4k+HGkwBlQyBGkMBF8Z3AA/yiNct7fvf+PfnP/g5EJ/w+xZ6z/3Vz/OVRym6T+6XFRVlm9Xkgyr6ttfhlWZdmTc9M2WXaq+nIx7i/1thhF9Wrx/mu74t8BqUc8iqBd0vXDwVMVfdL/SSpAVFOGgjaeCEuRI4m6YYykTEcCqQrm7v7/h/of4+/3/9jE/x9iH/H/fQn/o+//0Zv1v81mt7vQrTwuFvWpOw39erthl/F4yKv98jhvc0nz+lidRZVTyarNQMmrwz/N//xlBnybeEGM5RhFRoQRqa5HvIpaYmQV/FBTDe6bSe8RpAIuKYIKHNKdPknvn//52P8n7/p/0/7fQ+wfkP8zaX2QXIl0xlUHB8FEhxA4UsJpFdKJZ4Wt5Jg5SDKdJE5Z5oArsKQyKf23OgR1sx/I5mSRbXaXshnBNZTLbt6tmnOWb+fHbp5n5aGoi/lJnPiBDpeyHdrhBfP/n/5lBmGXXg+0AQp5OgAYtGSQn5noIf2XXDCVpIEiU8amK6GSBB0RMszgQDi+u/9P0Nf6P5RP+h8Psa/y/987//dk5f/zuC2WZF8VwyYT47CVXU57mb6+DGxX1HLsF7vNoW+K7LzL54JV7AXrAVf840gMUDVm4dG0Rc5KZzzTliGPCbGIc4JRMMozSyJlGkWtlfCMeykJC+oz73+8x38+6X89xp58/pffHP/tTmW5zTdZdWoA9SUtjkPdrsShL/PmUvTVrqPtcjjwatjxXV72ffaSWuBvs/DTzDMgbFJppNIOgJYSfDdRSHOpONAChYzTQPalTodAAvBCzqnQGAFFkER96v4fkdf5HzHh/zH2fPM/t9U/aLHg++Y4l3u+aruhOtPtZlt0+7LZsG1Tb9tiv2/zSzss+qbf8cNpeHn5X8D/v/88o44ojz2X4KatA3KPtAiYYmuIE1QD2efOgQPngXjJjEaYCXDdNoAzkFTeP/9Lvp7/odP+32PsA/4JF9/D+B9d/7s9/0fZbtifsmNbyXJzmW8Oos57+IfIOTkVh229F4KeSsFIsyOjmFeLU/tq6f5v7G0W/22mqcQYvLKyTALBD9pwzBVk/1Z6wmQkClw5IjFgZSzk/xCdhcAWkgRFOEF36/9/rP+9639BKJnw/wj7oet/637flEIu6lWfDYM8l5d1M+QrJper4Vi2Z0rrtt7tVtm+FeNldUnaoC/mEN5mf3MzCOtWQchXwRmWEA8OnSBqA7wQlRDtLVDyyLxSmFGVLgJoAcwtnQyyWqP7+f8v8z9f9D/IpP/xGHu2+39M3yz2r3txzhrBNznnPJ+fT01T5E1dd9s+o/ODPOfVnA/juKh4A2GrKtmrgf1/sLfZn+mMIBGSnof3TGgUHfEsnQRQjjvEHIpIeRoiPLQOXDGpkOOAWp1EgG0SefrM+b93/S9BJ/w/xJ4N/7fvf13my8VhV/fLxYrk/Xkl5st+k+9P83FozsPI2pq33ZqfTmWVlZuu3I7lhH/A/1//nvT/cMBIcScctpwGRDWW3GJpFYP4zglTRgiDUzvAWU+Cs4RwoHeQD2AvPnP+T773/+Wk//EQe8b5v5s1/4WozsW6W+4uBQUWux7PHS2XZS2LdX0mrCuLseWnQ5GJ8zg/kEyem1cvAL7N/vVPM8uVVT4Fc5IGcJTxwSrJRRAuEhc9cSHG6CJ8TrCQRvEoA7FceieNxp84/8vou/4Pk1P+/xB7Qvzzmy3/6f7HN9sV/w4zHSCz18ooIWOUDJBPUCrrRha9xBTejAFOgbdR5cBdmNS8pVIgylW8n///Ev8xw1P8f6A9If7Fzfgv66EZq0p2Umyzec7psDouh+NejqMgZzFv1/1w2VzOh7JLB7+yTddM+P/5rzOELMUq4IiQBghiwtNVn2DgrTzm8A14B6ajdyrQ4ACvwjJGeJJ3FJHeP//74f4HuJRr/Y9N878PsSfEP8Y3a4BntlgfF/06I3TbdDJbHc99nbX9Md9V+8VJFGXXNJvjob8cc0pGyYr5izuAK/61QFEYE7CgGGCPPQNCQKmMnGhlpYNcirF0+VMphSXxTkuhmGHcRkEpuT//R1/t/xFJJ/2fh9jv7P/+v9T/1TeX//Lz6lTvtnl5zg+L7Hygm+28GbJxPrL9Ml9CXnBe92eeL7eXVcsv/bmYuv8J//YvM6GsT3oeznuI/4ZogSNEfBudBq8ulE8CAcZFiqkJEkcbpDQKYfDk3sj77/9+iP/kyv9Z+vGE/wfYU8b/mxoAG8aabFXXfN/kzXGXFeW8P58YyxddV13mp6ra0f24ZNlyM2xW7eGyf/UewBX/SHkOzFvytNYnrQcoSqyjtYLYKL3G0SnCg7bSWHi6ELnAkPYbAQ/PFb0//pOv9L+Be0z9v4fY883/3pb/nPT/vt0A/3+dWREwQjwmkAeFguI8EOLTZ9Y4ohERSglsPVbcCpvufkTh05AOCcLqu/W/P+j/fdH/IFP8f4x9nP/9av7v+8aBjTLMYWSRi5p7Br8mLIEdG47hAyl8ICFIDoxSy0h9wDQtnyIJaYPQjn5zQkBvFgOW2aEZWF+XR7kjTc0lWR0WF1Lu+3Kx2BWXoe4uQ1fwjDe0286rvC5ezx28zf6DzQDEQgWGtUcmKf2mBS5BMUoDQV4pBmDHkNhpwTCA3wofsbVEmiiMkzbQe/EPmP/v+h+Z9H8eaV/jv2126+4P7XrM/2sHcH+q/tB28zJvE9q+a0OAAoe0CDNgBCQYqihVXOt0OwJFqdLSJ3aamEhi9MgjS1CkNnj4RmChv3kgWOqbQ0LN6dCvCtnTy2VdX1jTHumRrtbtkq2ydncu1qfjsmxz8Art4dgVXTP+4BPBV/z7pO3tUwVQa+cJUP4QmCUp1/ccQ46PfBr7MZhAmkDTMQCVFB1TsYfA3413x/8P9X+a9H8Y/MpM+H+E/QPm/yU3BCKEg18qlQ5HGRytC5wrIw03KaBwiqLgBguDFVVCAPQhqODggAmYb+8HspsZAR8um34th938yA7duNhW21wWm9VpsW7LpAKW9W2/3e93ddfwcrvuO/Fjw/039jb7iczSfT8jHHbRKu4iSrs+JAYWMEEeXDWWOD2piYYlDaDgrKKMi0gIgXf7hPvf5Jf6H7/2/7ic6v8PsefT/7qd/3dD3mZlQQgbj+ddC3G+3bD8LLcDLfLhUK2Hsc/LSzecV2RR7cVl8erVv+v+/59nxmrLvcZEWJMuNxMcLLbUIkQUpPfMGa4dV8FILS2NlCMcHTB/JHXEnvJPnP//gn+Bp/3/h9jT6f/eRP+k//s9dsW/1phSqwlFNNCIDVOBCyqUZhqei3oLL6WT3J/WniLPguE0qX8GEzgy+u78/1fzf+/9fzzx/4fYU/b/blb8dlnF6LEp206Uo+yXdL48iGpzudSXSpK8OpJ1tTzUh2bfNNm6YMWk/zv7099nwiKnOdGMO24ZtwFHDWm9FxFyAoWYNs46LaOXnvugnQS+hyRXRCEXI//E/t+X+M+SDOCE/wfYj9T/W0NUJ2J52K9psc0vzfYwbsfdMAysaQ6LdT2Q1bo4Lw/Hy27HN3IghL46/N/xn077RA/JGlVSQE7GKUJJ4FsJTYJIl3/gkXG6CkSADkSlPWOWqRgZDfDl3fc/mPhQ/7vyfyYn/v8Q+/r+16/q/+8VgfsbAJI6iw34BRp1FJoB92f4+hGFtNJ6LzmXykaPVMCcJdlJruGnSgHRdM59cwOA3ZwQ2hebipXbYXWuVueGdF11XDULuu+G47zPx43o8q5m5NAztienho/sxz4KdsU/lUYRAf/flEeMTYzIxuBsoJhyh+F9vLaQ7nMFOZziiOHAcRIBtRH+LpHh8+b/OL7qfzA83f98jD0l/5/m/z/N3maCzRCLWLnIIMbzGLWSyRlITbzGmjOLI0kHv5iimhpGiKVIpQ6u9Cig4Pnd+l+/4f+E02n/5yH2I9X/z504rWh22ZFsscsWQ37sZEVams1p0+5Ezeh8xUfeVxWp22JzotuXlPz9lV3xz9F1LgMncbagvLeeUhJciIQa6ayRDBnEwWtTmXKEqIKQAjEjuWKM4rv7/x/q/8kXpPk/Ms3/PsSerf5P0S30j6uqWA0LuTqtab6/HMtmxbcLNrLTcX4uitN6URyWC1peRrbO2vWZHRcvj/7r/v8fZyLN9eigNGPBq0Cji0pZ4GlIhMBwjMkzqJjuOCCjqDEkqoT+SDU8vv3E+j/E/+v+P5vufz7GnpD/89sSYKu8b1bdYslOq/0ma5bH06JpZF/O68NBbjbkWMvV+rju8vVyfml50b38AMDb7J/cDGibUpJjZQRLZRcGNB9b4ShxiblRytNCPvz4uhsI2IzSKxsVPK2FhJ18av8fX/t/ZOr/PcSm+P/adsU/tlZS43wUaczXQaqmIBHAEuCfzoFQ5zWX8IlLF7+5wUZp6iPmSkOuEO6///Mh/6foGv8lnvR/HmK/2//7vxX3nQteyghvZpyBEGFkuhVPidEoIKeRBGfuYogQ8b12Tnutk6QE5/I/2bu2JcWRJPtHiSI8ro8IBAgJCYGQQG9xXeuxsZ61sZ7Z3fn69aB6urKqjbHNyVyss8CtyihIZb0E7n7cw/2c6BiLH1f/H4b6JMtS7Jdtf4BpLgu5FjB1x2E3nedyPNOigWrFFzI/nep9y8bjw0eAq/+DiNwT4EnTAwITBhhDQEAYp0JgZeAkRW9nMmiqQWZOgsd4n9Y50nKwej//z1f8L6i46v/wZ/1/F/uE+P82/1fJ12ysF+dNf9jLY0fbflmt2mk9P5ybbT/uFtWOrYrLvIT2ctkf1ufj8tEDwMvsP2GWhvuwuKeEMhPT0VFFRKa1Nk4QL/AoMdGn+SCto1DEWyFtIBy0wUo9qHfnf/o7/C+yp//fxX6n//ObACD5fv33DykAKG7eBYI41IzlDWsOi0u5PLSdPC55N+bbdVnOFz3t9hMsT21ZNNvTsirbw+EBmwFX/1eMRy65zFQwXKe5XxqTAiDLpAPJ0q62d4Qbq7QDcFxgLNeagUgqoeED+H+z7/I/kKf/38c+G/+Xutn8o8t8vmXn1eIkjwOcVmLMZXEcygsf2m7XLLqhnG8muoZLP5cwPxTl8/Yv+b//eWZNxGPEeo1hEBYIzNyV5TuSLCgdhCWSUzxT8MpThiVAjMREJpnPnMGqwX/o/f+1/ufw5P+4i33C+/+b+n9TRbt2zabj5XhkbdPm5xLqXZPv5Hl52mLJz+nY5P2Rn4vTqR/6Vbd++AjwMpO/zNDLtXPcpD0gzp29dmYT7ZeIHA+QOamCN4GyDL2UeEiKYJHwABTjedDk4/2fPu//7mM/kv+3crNm4rBncl+NXTWxohz4uuvEeOyO1b6vu2J/qjaHUZzH03xT1V39gIj/W7v6vwDQMfPCKB6IIDEKl9r8mN89KB/TPKDVRnBqQ+IDjwys19QaLViaGvjI+z/4lf+PPOd/72KfDf/fpvYZYNPyA2d1eT6J7S4fCwGH/eYAnO7lcJjvtsVxAeJUrBercl/sukk+fPa/8n//fSYyHjjLFNVORAeOUI3IPrqgTJRJ4JfhC7EGNOZ9yqMRJrMBH6AO/+neP////fwPJozn/d9d7BP2/+XN/d9puRnOy7Yqt5zjn6HalhvRj3VxmfOcFXWZs6bqV3SQp2oFm6ZZ548eAq7+702MVmEAiJiKCWhFAzEmWE0w73Os9TPulNIZMTLaEIFmYBT+gGLNgIf5bvz/iv+TpOdoEhV4+v897Db/1785DoAJApNFjC7D708mlLYi8MAwqZAMU7+Q1ASutHFGW/yQp+slqbXG1yyj1r55IOhmOVBN9f64W53G7R7KenmodvtmKS8lb1jJa8ibpq26C4e9WFwWsl6N9QOOA7zM/vbLLM1vCUE1IjSKkYASLREIEBsFpmOs74CAi9YJroBK6Vji/hMyGoR5WDEI+eH1P5X0if/vYr+7//vE8z+MNediPF7mfbPN++Yiy3K7qapq3AnM/8NhP7XVkQ0dTKIXcOxp/pwAvPo/5Uoygpnd+wDcaCkgZCQyy7Dyx/dWQhRMBMZVtFr5EARwZSDNAcnsA/g/vvL/cPmF/1s853/vYp8Q/98OAEfZn5fbRT4dy3Fiom9PG9YXq93E2n4sW8bPFz5c6s1yKTa7gh/H/AEz/rf2MvvrTzNDgkvc+wA8aEocMVkSAnaOXQV5mKfGqcyoIPEMrQwxcX8DHmFUBoHDu/d/iPy+/w/Zs/6/i73y/yvb9+Wbd28e/zHeGBEZTSySOug0KJ5oIhAsEqtophHqZfgE0SJT6YJZhEQoEQRnLjUJ39wOvK0F3HUV3R7FgdFCVG05LeXxLHi3XNXj+XKYn1fbxfJcHfl8rE91vu8Wdf6IlwEvs5/+a+aiZ0Jj+E5EfyBokARL/6hIsBAQihvqPPE2w1IgS7SABJGeB+MtNTIj7v38n7+7/wPxxP93sR/p/q/oT3W33s37rl/t6a4UU833Kwnj+nSkq+q4OV6Wl542a7nrZbvkk3zEib9v7WXG2QwYGGnQExECeEsIurWmwUbJRJRBCa0zq4hyeJohfYhnHDNBDbMIBvDNh+//ASXP/t9d7Lv+3x9+/4/fBP9jNU6LCuBQbApM/Puq6herJUUAuxerjRzmRbOUuxPHj+f9vr9wvnp47//V/01gTMYkAMaE9Jx4TxCeCYIJn0TQ3PsIgYgMazmukhSYBgg0Ez5NbdP4/vlf+j3/B+HP+b+72I+U/5/8P2+3l9kvciYti1pRwxHeY/aXynos8IlBuB+Y8xQjN+FOEqHASy2ThItVGNeV5C7JBH98/U+f+p/3sU9e/wt5KxjsT3vYV+umqJg4iiWMl2krLks2FhfBmu253gybfFWPxVZs+/W8X9byEeHA1f9tZAwYR8BGfRQ8Rgvpep+AI3hGJGPO+WCMS0pgylJuPQ+SABjPmTbh/frfX/V/MQJd9T+yZ///Lvb5+L/VzfGfId8Wi64ceNGJXtSXshanZcnZfF0clvlRjLCSq7JrxXyql1TQsaKP6PLf2MvsH3+bCWuvBMwZRV+XkCES0CYjwtIYqeOUhUh8zBwjUUqvGfcaOKcBYV66M/x/mP+hT/2v+9hr/C++HQCCf2v+JyrJ0MmNdUlFJmhuHOOGmUynDoGMLsu0x7KAEu2pZKCI1Agqg8VgQR19u/7vzXJAsLzZj8eGj9Oqz7eT6Fizk4sR8kkMzRYoa4d+2Qwtq6p5dwEx7x4vHLzMfvrrTGLclj46UI4bKQQBk2b8rILEAgDCRqelkU5aJ8DjT11II96ZTNeGBN6d/1/rf1/5v4E8+f/vYx+9/69dBsFi7qeeUawGFHq2IkHIzDDtDBOZoJGptF0KwLK0ceZUEJRTbjLh3j4MADep/guQ+b6vj1PVHxtRHrvtaSv2iA+25WpquybfNSW9nA6wWO7PsJXnQ/OI/h/CTIe03EMx++MJRZe28L1MAA4jd2BSRqEBIYEHyUwgFoSJgGVBEmpWIor383+92v+hV//P5LP/dxd79v8f215mf4KZJFxjxYYoLSC8jxAcY5nkoDhjQQbinLL4l0NQVDqSRIIlAFXeyowJ8/79H/q9/+MX6On/97Afqf+/kvPtat3szqdaruvhRGtWcb4sa36smKz2/Fz20zCKcVldaM6beVU+fAS4+j/XGfWWqSyN+icVQOaUdxxDubYCnEbEFjRWB0yEKJ1K7MCKCCks/kYqGD5w/hcYXOf/n/n/PvZDzf+e2lFcClYNfFEV/UTP+Wkn1nzNC6h7ftw2Z5HX01IIvprYut7WsHj0APAy++8/z1yi/8+yKENq+jkGDqv9zGfKEh+wJCfSeRatkj7DJBF9iPiUYI4YRaP4gPv/r/u/nHzp/z/1v+5jn9D/n/yfH2hX/8fMLglm8giQ5L6ZQvivQxAScT7jnHsLVtikBIJRISCSY2kxmDogQALl75///a3/hxXh9f4f/+On/9/DXvn/7/r9/ycCEEOpcD5L6p4khsxb7QFrSBap0ZYGzwQPzOKXRFHCHCTeKBOE5WAz/AX15vU/epsApM3707FndQ7DpTpUlz0c8jJft+0KmtPqPJz2h/luQ4d6GmHVXeQ4f3Tvv/L//WnGvLCeKxuM80YpbTEwJ55vIikWaVjScW50GgjEB5I4D6FMc0QE3mVpcFh/IP8vvlz5/576H/ex7+//Lre3gf+QA0C3pwEWcndqzu2wubTnebtdbfebeY8+v5CXfBjW1TRu6vVwOrO2Hcb5tqn3j7gMePV/iSiM49GAxjPLtDERgRkITUjQSQ5AeUYx9RORKBykI8JplxlJojOgpX5//x9e5f/sy/7vs/6/i31C/P8vBECf8r9vtZfZX/48owq4ZIaoyDWW/jRzUjiEcASSyjc1PqSDCxgPqGAqC5wgrAOwkvu0Avzu/Z/X+Z9/8X/55P+8i/24+X9e8GnFFuOmKPrVmsuhoXTIl+vV5rDdztnmMtIL23K+68cFdGUzjZcHDAYvs/9xMyWlDkJj3S+VpxYwXMfgPYCIWnNtFURCFZcgHJb9Gg+KghMmUQD7DMRH8n//8/6PPPP/XexHuv978n+/3V5m/xFmeFyWo9N5SD19TpxRIrORMJCcEcmDoV56BAk8ZpkEj2laKJNx5yzPqHi//je8mv+lX+7/nv2/u9gnxP+3J347aA+HsQCg4+7cFfvN5Zw3xeEMx+UgTmt5OOZ1WVbLnay7bT6tK/7wCwAvs3/8fSZTJ88Y7zmzjJGopMmI9FYb5wnlGLExH2eccM8k4NvguTAhk4kdAA/4/f7PvuZ/ceX/kvLJ/3MX+4T+T243ALaM7fNN2/JmX+wPdb5az8fhxFix6PvdZX7a7WpopiXLl9vzdnPsLs2jC4C/zKSdsRixPgPqBA2CYm2Gvh8UfuCJ0eAton08taCUMtppgYgOHwX0VarAmPfP/33d/8Xy/0v9z5/+fxf75Pu/7Ob0fy9ptROHUytyeVr3a7bZH0TTzpcVpcNUrE/ThuZDkUs+TPsp34rlI7b/E/+nmBErRFBJ4tdQK73WSetHUWJjIBbRuMmsloxH5ylx2glE/STjikolOfHZ+/v/X/O/5F/0/578P/exz5j/4eYA0JkWp7YZ2JZVFwkFXZ2B53SxPpeVgPa87eihx8S1ACjbflvTQyke0elf2dX/PeXp+k9xBPyOSBmAJGk/a5yy2hoMCcEHw2XmtZXS4NmBsJ6yAN47UB+Z/5nMrvofT/7f+9gH5/97y//ym/K/5bxf5tvVgJCfLaQclvlqfynkWFfndSFLfpzyCrpiN7ZyvWub+Wb1oPnf/GPGZPTGM+ZjYvjwjGgaoxHcB4Lnx7DgchEyFkEi2MeniCVAXFrXpAKkfvf8z6v+v2TX+T9Bnv5/F3s///8fp/+/3uzowPvhIM/DVgxtVx+nYXHifUNhGs/t5Vx2R1ZSMeaQF91xXMODV/+/+r+zlKWtbcIEQXfEuh+PMQSs8Y32Bnwq5zwDhqhAcmk8YA0gNEt4Lp3iB97/cQZX/M/4k//rLvb5+H9ud/86WXab5TTlrKZNcdkf23pOV7WcX9j8dDwcDqepqdH7RUvbvOnauqgeMeV/Yy+zn83MyYCZX3rLCYlaChkwAISYEnzmleYqM1mEELUCIQX1VmTWEBM9y5ICyLv1P+kr/Q965f8Uz/n/+9ht/S+ase/nAX6jBPmXAYFJ64PkSiQaBx2cB6VDCDxDtK9VYIIKRazkhDlFjZMUq0zmMFgwhAj4LXzzCNBNDQA2p4t8W1/W+2lb1+tlP+83+yFHtz/08yJfd6t2NT+JE+/gfFkfz8fz5tEAwcss/jyzTuGJGWqJkJRTdO7UuqUYtrUXHGO7ZOj3Bk/HROs84YF6kjoFURmMCu/f/2Vf+X+u9T889b/uZJ+x/0duNv2fA8BvNfT/v8wUtw7PJXoLQnkuAOuyEB1G7ugz5nWQ/8vele04bm3XfFHpzMMjKXESKXEWKb4EZ0wcJ/A1cmHj+utzqOrE3W3IcKcK8i2LG41Cobrq6WjtvdYe11y/1BxYT2Fw7N4aCYKYI+HhAXj7/O/n+39u8Z9u/b+Psd+5//1Puf8Hg7vdf/kpzec9z8cCJ+drlzU5LfdkIWMXXdJ0LPZpe9jj7LqQIu6LC+m263+f8K+DR9aWECnC0xmD5Yp7aamlhnFiqF83AXMYWIAgjq4dACg4dgyRQuGv1Hvin7/qf4y3/t+H2O/g/w+N/2pIlDOISoSQ55oQDQPkcSCSNnw8WPhAUU/X0r5m4WMUor5WgV0aqrXQ0LBvLvjLu2R/qNB1isdTts8mNkfpJd+jKWuvM8/L6+mQ8ZEkWTxyNKTJPhmTON6yf7f+/7/tGMCCyyDSgthfu3s4l4HoM0mB1xqsSz8DcTPYcAwMplQEthB+32OmxboW7O3z/5/N/5Db/C8hW/x/iP3O/r9/Svyzu9n/Q34gh+5Y1c0xO5dnHKdZf5qGBF0HGi2HaZnGqk6L43Up+FAdlgvdrn/c7v98t2PKcwmN184rqjiQSIbvJSfIISr8mhrAijsEpeEaOImtpIoZ4CyiQe+95/zPp/k/tuH/MbbN//zZL/DnWoj/P+yMdXDl9JJChpgL0HZ67QEQJog5yhRCxhFOFVJYCKqlhihgVDLNoPdevTn//8X+r5v+X9cAbvh/gH3A/B+72/Oz9PGpOxQRShgb+yHn1X44HpaO4Smpx2Q6dU3f5OdzNJ4L1uXjzJ5w4/eX9rLD/7ULMd7o8G40BHeOPaLcUBl+ZJn0xAjsraLcasCswBwib60AhqnA4SgN3O896//gNv8XFMG2//8h9rv1/z8Ef26Ms5z78MlQRgX+qLiVAOMQToADRgLOETfe+YB4K42RVkpuUGB63BtCvnkB2O/U/7spJjQZ83nqD3F3vDZJXpZd18akmMrs0JTntM6XIlpO+6QphkN22uL/7sfvdmsVljCkhFJyZfomRHoCtUbACiOZZUpBLcPTCkSh9kD59Ug4td4a5y3Tb67//1r/A2Cd/yOQbv1/D7Gv+38/awD4TQfwHyv/W09B0Pw2aEknHNNBA4SYvyYAEFRSIScZN4AxoZm2jlgnIQkfNrLeB3FIfHNFAMr7iuAQB4o/D8eCNe2hr+ZDeW5QHqGibM9lj+Pzcp6bQ3eNqgs6jbw+JPWTeYQb/j0XSEDACTSYCSGCG/dCWOc4QNbZtR4QCBxfJ4IIdtYFhucdAuHVpFBWvOP8b/h32/9B8Rb/H2IfkP9DdP8C8Fb//0Z72f272gGjrA1angT0r/P8BnJqkSSSEWYVskLRtSJPIcYaeGWZWGuChjvuHA5/9Y73fwPyb/jf4v9j7IPP/273f99oL7vvftkBgdaTbeGr8kgBEfx2cMyBhUtqrAPrmo91DiAIPUZNkAiUiODkJfAkuAJA3nP/J+Potf9/w/9D7CPG//srf/sKz0WclBVbxqVFKOFVH5OxTtq0LdF4Op8zVNOkODX5RPjxuI+fjO7/xm7454R7yokE4YsFK/6RW/0zZlISJDgTzK+vGCI1JWsHMFFcu+AHgAXU6rfP/322/5fe6v8Qbfz/IfaXwn/fDEVxiJayKtClTLp2nLpojnibdm2cjiOPu6q70KRn9QmXRbon0zPG/M/tZfffv+y8h9AZKXRgZR4BRKUFEjENgA66AAAcBEKgBGa9/0m8kQxL6NYJAGOoc/7t9/8+3/9HXvd/bfX/h9gHxD+62wLcXkqWdvlUVMdD1NZDTYdxScv2UhV93kXLXO0jhmdMGzrl3fW6b56+APCy+8+fd85RgYzRiuF1OQNlfpVs1AoaeLiwlgPvqcdQwqDjLCLU8aDZLPaGe24df8/+n9f6/9b/8yD7K/X/JEVynqsoPvEl5kVd9y0/8mt1bqoySSKSkyQ9pedqX/Bmocc28ILm2eEf8P/Tv+2IgQH2TFhiHfHQ+NsREOScpQQaoNeAvG7/F4Bpv07/m+AunPY8OHVG5dvz/7/W/zGEr/N/2/6vh9hW//+zX+DPtZcd/fsOEow0J5gpoJyxEkFFg7AnxgoQiD5BQQgILTCgwhjOg+9GiCpOA8MD4UHffP/ji/h/w/9aBtzw/wD7K+3/KULkrw953yzFcGnmc9zMbbUfDyiK+/HQdeh4ztK+GYv2UF3Px3Ffbfe/b/i3kGhBjXRaChFIvYGUr0cAlITSeiwlQ55h58JrGeWkgE6vB4I5Jau+A+8Y/wn71P/Pt/z/Q+wDxv+7+B8IO6RDTXga0/A9KidyPtO0H0/HcYi6ExvGpS/H8bh0M8+yph3OW/zf/YfbEcQl4z6wgHXSn0DJhYfABF8tjCPSiVWQAw6IAZIRTxmDFjlFkbMWEP32+I+/6v/DAG/4f4h9wPzf/fx/e+JlEQ9H3O2zU1wXe46i+lQm1znPsgldmr6J4/E0ZfvlfK3LdGGnZycAN/xLDdfmPmssxZq4ENmDXw763uHwkbgNAhgaHARha7OvVRyT1UtQtu4IDr/0nvd/Xvv/t/1fj7IPiH92d/03r+dmOZ34wFkZRwnFc94d5u7Ml4WhC4v6Ypqvx+ulzYYivbTxcWg2/P/8884CGBSbFI6GNwyABy6AnaxN+MrBQN4Cu/Phd2gQd+vpP7huCAMssD0AOTLkzfn/z/r/GLrt/wBb/v8x9sH7/+jddSCHvKHnA2umEdX4er5E0zg1w2U89dc+WerTKZoinh1jWh/iA92X+Jo+oxh42f3jx533xlFDKIIeciJU8Nc6vIbyZM3oCGvheu8vaDZthKYMcScZU4Qz4wQk4u37/35z/5fArf/nIfbR9n/Ru8X/khyaU9SwqInOeGlJWzVpsWRTW/c8vswprcN/tQUpmzZepg6XzfLswf9fbvc/ft4ZDZWXzlvHrWCecqS0DDRABF0ANFFaYY6oh1RySqhwhDAgGVwvAEoXeN573v967f8nW/3vMfaXvf8xjFlWJsf4NDYTP2Y47ea6z1k7ZUlzTadTNeD+MLf0NFe0SrJpip9yHdDL7keyYw7gENUZQI6jNYsrFQZSWmjouuwfC2+t1zCQc4uDP0CKC7pOCSERfADB5D3r/+SGf7jx/8fYX2n/P85PMR2iaGI4zuZzNpxoknYNjoae1U2UsugS4eKE87ygtEjzeOmfngEE/k92TmprDbds3f1LmFeEWukZ0lBaohhwQRtQQb3TSFHLXXDUgmJJEASOWvjm+f8v8n+3/D/d7v89xj5g/u9+/r8ujjTJr3yMozi5jB3CxyDykwgfUbEEvA8owpfDAV9IV6RLkV6ip28AfNn93e0g417wAEPFJfUCQkQxl9ZbHl40PK9D4X01owgj5jkOOg9aiqmUwAJM2TvG/0/zv2jL/z/IPmD/7934fy73C7/U8ZAkvDo20XwdWTy0TZ1kC+rr05mex4me+whHVdugJOXRs8P/Ff9eSuKJ9y7QbiOlQUyvewC5cUaGp5MUUSQd1x4HFyApNQYbCwQI8i4AFbw5/4fg1/M/cLv/+Rj7vP/vy/U//892QBUUv4FAA+MltYRZTNZYDxWF4QecWYec44FLYsk9tg5iSrADHFrFpMHfXAHAdzMAh7htZjLVWccr1NSUo7zdX1F2nrL9vkqvcz1c5yGlMW3wUEanpH7CCsDL7ge0s9wCT5AFVBmEEAAYWRuiMHZrP54jXjKttUd0HQZQnisvIQJCIkEJZ+Lt8/+/xv/X+78YsC3+P8Q+nv6/vwE87fZtVVZXWqYB4O0cRUnTJA3JsqYZ5kN9PaCyLC59UqYl7pLD3B83/b/76W87b5S2FiugsVAaYOg04FqwQAfYWv3jgpt15z/hnkiOoXSUSIsBZMFhi3ed/w/C43X/P9nw/wj7iPr/rgA4RNmlavLqUrHieu2u+zQ95lN/pPu5rceWZNORx83lTLop5xM+8gt7voj/pd3wz/i66ZtjrZwyWGugDJfcSk4E5c5wLXHg/EG8aQk9EFhALdFKBSDXmKC36//f9P9httX/H2IfEP/4LgHYc9yQPp5YPVYjmbpsyvfH/bUm6RznNJ9KFGd4nIt2mk4U5X2F6LMTgJfdL//YMRkivQIEM6C8EtIHkm+hwZxbggRhCCsbZIHmtxEOiYAU3nLqKOdaUw/fEf/0tf8Poy3+P8Q+IP7F3fhfZnOV5VVMT00+TyRLk1NZFXMeDckcNXRoWVU1+/Q4zGU6rxxgiTf8//T9DmCPpCZYABwAHaK+sYJbbcJ7amchc4EHiKALjAj8HyMNHdfIwbU3UHj9DvO/n93/Rfg1/m/6/yH2AfEP7xOAGSVjfb6QIymvHCconTGN0T6bi5Lhej62qBsYJnuMi3o4Vqgrnl0AvOx+MDsmoPCeKS2gd5BqHXj9qgkEsNxyByFy2FOODYTMKssUxjZ8j4mnBAYAvzn//2v8x/w2/4/hdv/zIfbV/b/P8/+AfF0P/GMHAAjX1nEqAm0EXDpjsZDOOQoEM1K4dcQjCEhOITFivTyBjNDEBF9BAGXhA/fNfOD+QoDp3GSM7+t8iueZX7Jr0cxJTvghn7usv2Bc93VV5fG5Z8s1v+L46fYBvuwo2xHi7Zr3985IauDK+onnRpAQ+LUTWCqnHcdSCs68dNg4J4Lw14aptUvo7fu/ftv/g7b630PsI8b/u/N/PTqHID8vy0LyIz6czufTMHJSc7IkC26GORvqy6VIxox12aFizdQ9G96/tped/n4XYrlGHlmtnQ4vSJlkVEnuAZNk7d3QGEmGuQOMqwB3ZKDTTGvLHEdWqvfc//Np/o9s978eYx+w/+duuK95nhHWNYQ35dSWC0mKC83alk1925fNULVJM5Z5N7F5GqO8rNrq2eG/9v/qHfLYEgEpxAjiwPK1DhHYIMqpYsQbgolCQGqB7W1YR+F1U8B6LUxAs45vvuf8D/vU/7/p/4fYB5//JXedQVNk0SVEecSKLF461pVTXM/FGF3jcV8U3X6fHDPUX/GxY3NL63qcnzEV8LL7/vtdoG7CO2wDK9MKKgCChwZCKMJDnLfYM+NdcOOYGbwuBcDhfZ2DwgflzhkRb7//+ev8LyHwdf/HFv8fYl/p/88Bj/4I4DUkyoVQIYN+9FwToqFVdu3ftBCpwAc89XSFtmbUw8D6tdLhD6jWQkPDvv3gz92B/0uzT1jSkimiKQqIPlRnFg9NHqc93R8vfXLsi3k4VHPg/6hP9/v4+oyA/8pe8S9BEPUWc2KYltZCZzx23pj1wQhb64DMII5v5J8oz7mC1CrvoAcegDf3/wXN/3/3P9Ct/s+3+Z/H2Nf9v31TFcO/9sWS/C8H+B/2rm25ceTI+ovEul8eiSuJC0GCIAjgZaMKVeXd2EvY4Q0/7NdvljSO0fSYtnskM6wmM6SWRFHRD4WTebIy8+Th0v7bediW+TnW3n9ThgA0X1sEniIuljFUUaq41gqoAQpSxaIvXjUxgUSZGYcsQSEuDYUfBBb6uy8EObvpJI5dQ4/nauL1oRGndMyGTBZNejgVW3a6tlcyjCzti7w7N9ud5Eex/OAbgl7xHwV94Ai8ch4zAgezemvM6lhU9xQcO8RXq5B2QXomBVm994YICW7CBes+fP/3c/8/k6/xn5Gn/u997Hb//29sB7aAYslDWJG3GgmlrfDcs1g7QhD6hSTGc6XjkLmFF7kTikitddwkh4i1390NdBPru4KK5Fyx/T6r53nXLNUMhKDbk3La5ZI0ad9VZTvvs+Q6dR3pBlr+2Fj/a/ay+XPs/+dwGJh4TJGjlAcChE4S5DnizBG+0lURghxkBi52BANJR0wpLCExCER/eP/nu/v/WPhD8N/jZ/5/F/uC9/+3630zuTSQ2h+GfZKIpS6m9HqZG9pvj9esOY27arjO+6Ua93WfJOPUX+aHFwB+2Vi7AYrvuHIohCDiQB/EdgjukMFpSO4M0nEeXxPIzQMXXAp4g7Rg8N26WnDtn45/iumT/9/FviD+8c2IX4tDwwfR54x3QPK3fNeIfc3pnpH2ekqyQ9fPXJyngsnkzIekbtNHLwC8bMIfN8xLqTAkZphTFojDAmsbVb6pIs4jo6zgjK0KoK6J9h5Qb1cd0Ap/Zoz5xP2/nPHX+V/Kn/o/d7GviP+b/b9lfSgzXi8TTbu6LZNyStpOsq6FL5el2CZpupx2e36e0uxSl33XzU/8//EPG7EKR1ckoqh/EFgZqyEBEGJliluKJAR9QzHG4BoIhvfyNe4BiatAV2mk//j9/6/6f573/3eyL4j/25q/fVuI3a6uq3lJpjzdZmmedkNVX8aMclrTRh6q+kAF4fm1GLdJu82e/F/8z2YVnmLLgglMOUB3rPahICxe46BfQBoHrRSkA4JrjfEqY3xmNiYIgTr98fmfd/U/9Nb/j575/13sb9T//jX1f28G/2t9XdKa0j7f5dVZHOt6SIuMMMKOotjJcZsfMtleOLy8HY7DzHnx6MH/dz/h368mcGw4NZR7FiycDNAB4pBX8GnXgEnQkAjENeBaoFXIuOLJGWGlRBZ9WP/3F/W/yP8ZuIAn/u9h3/b//6L+R8mn1P8YdUiuCJ4UrGPruGZC8hVxpSW3SPkoMmcCdiuQByK1RU6Z4IQKjhnDKPtuH6FuKgTmezbSw0CP48wO22l3PJXZWdSM1jWp6DRtkyph2yKXaS8WzncFrX5shvCKf4sCW8GTS689YJoTDX6bO8kMwjRIZqkn0iCtpEbgIah1KyXUrODuAxby4/qf6Of5v5/m/+Vz/vcu9jf0//8l+3/0TfLf5edLusxDk11lQ/fJlDYda4Tsx2ms07Y4DZfl2HVZlR123XSodt3DX/7/LuLfhI2jbFXIeG6J41RJpRAJymuuvVGCBiQh80ci8riVrpgFIVjQUuFALBYr+dT7/zf+z57zP3exL5j/39b/5dOFdw3nFUnbNMu222JOEiFHKXZTMx/7cwWP4a4U/HK5LMs2YU3+6C7gZfP732+MN4FyoyScGzXOG8O9QspqpBl2VLnYEoAE0s55Bvm+NMxJpFYXFLVGfub830/6fxI96393sa+I/9v6X8d9fj7kQzFc0vFALnwRx0zsyXhknG65nBoCBIA2A7vm0xEo/zF79CuAl82f/w/iP3fcCYqI5wKHqO0nPYuq4JJChkZiQxC2yBKpAuMeK+udkWylNAoCkI/z/3fzf/KV/xP8rP/dxf7m/N8/NvJDiFgdMoB6HDxyFp4epwMLxGhLvGOCe2YJ54pgeGRswNxAlsmpRfAH6rv3f9++/k/6Lm/bpZDjbtgV59MidqdiyXsyJWPGroyexe44NDKjuWhaTpcuf3T4A/7/6783KnbxIwJHCBHeYRNkFPwTxFPvLNOxY/t17zcRGqEoDUQwuHGlZDAm7gn7TP1/hJ71/zvaF5z/vRn+x0FcdjSZG5KkTZJOeT/IlpxpsqXHcyM6Rrc7vvBr25LuXFQXWj/kyq9f2Cv+CQNKxqmJw7zO6XVdNdMEAn9s7uWQ4WsGdGBdnbdKcs0NiaUAobGLsmHyw/f/7/R/mHjFP+HP+/+72D9B/wc8gEGrwvDkeO+RoWu8U+YQLbjF1iuN7aoREMo4/uMlJRBefBA2OAFPCZHf6xDk7WmffT8NfbOU3Zyfp3K5TM2RHoa2rE77TJSXY0an47w/y2k80LyuiNw9mkOA/F9utIqTfiRu+pUsWMtMzAjiKTEnjOCKq7j8m1OkmHdKebFKJbSgTjFu1Sfe//8l/pNn//997MeZ/12armoT1vXlrkyB4k+HkmeyOLRLNtNSZmmVF3TIjuP2PE3lcE6G/aOB/a/Yy+ZP/7mxKi5soZDfc4IB0wqSfUYFhixc4SAkHKIyARuGvJNOeIzkCkkdQ8YopNHH9f+/5f9E4uf9/13sR+L/z/1f32+v+JdCa2lpgEMjluAgjQQXvq6KIi8wGNEo7mgWyBNijHeESclVvMHhwN8+PP/zbv8XQvwV/0/97/vYN/X/d/z/N14HrnqNnX9autULJik8MwI8AF+B1AHkVxIsjSpBcYUUZJLec8wUxBUBySa867vdAb3pDvqCNqToD12S8anelvxYzX3StMfichyqcszoOe9psbRLd5Ftlw8Fezx38IZ/wxGXgGuL4+SvUoIyLCJFo4YFoz38RkVVV25w1HLlwijs2MrANQgvP3P/B2Pibf/vM/7fxX6o+t9pTKpmGfq0LiH0i+PlNO5FL5eSD832XKTixPddTne7gqbdpWjy4/joBQDI//99o4wMlMJReSQ5lwxxBiDXHD4dJPmMU2BrWAWvLIsb/1aCCaQEnjlw9Zh/+P7v1/f/QACe+L+HfUH+f3P8f6nJqSvZcp7PZ9ZB3J/2tGkPSSun7FJdLg0n10MynPmUXy7DOBSnBxT8+MZeNqvZAMenNBb0NfjsVSErJBeQ3WO0Sg6kwGhMvcIsWGcsN6s34BUQRjTAwRISPnH/Xxz8ifhnT/zfxb5g/Jc3+/+WbDdOWVfvK87hY6yr/U4M1yaftzxhebNP2KEeCjLKS13Q3eFQ/uDqXn/fXvHvCfX49YgCwFsot3KChdHKR5lWFxv/JCBTUYn1qqUMGCmlbACvT1byCfP/7+L/m/4fpIJP/N/DvmD8v0n/hyk/J2VBCFv6sTnvCnmuWD7KeqJFPp3a/bRc83IepnFH0vYg5rR8dPof9X/+tBFKwrlxGxWAohizdTxIy8WqFPZUK0SBCuBV6OjAtXIWWL+xEjyCDXEO6FP5P37T/3/e/93FviD+b/L/MztdenEqWV+2bSe23bzsyfbSpeN+SooTKQ81p0sv2rmgdN+w/rx94j/i35so42VX7WMbEOJWGS89pP1OcOadE55gi5HTkAsgjxiXxAu6cicchwP/8P3fz/r/jOPX+M/ps//nLvbJ+v8hMKsIYygKRSusvTIMvIHlgWitGAO2CFGF68A019gpcAtaqVhbgmeQIf/d7QA3dwEd8u4yH8llO/dtu8/Lq0xIdiqPBzlft8munsXuOJVtuU2HepfxhhQPuQv4Ff+YA9Spplw67jCgWmsjvFAAewgKAa2AzhUQbGgIFNLEqAISdcIYj73f5uP1/5/7fwR/q//zZ/y/i321+V8lbgF+Vx3J0ubT+XIh0yFPJi52SbEfrufj9twKuj2MYqYXUbQjO1RpmV7bRwT8N/ay+d8/bJiCzN+TqLvJowRAFP71nBiDBHwIaYPnKwK2r1YjECcoFgydk4ZS4rz9sP7Pu/j/E/+nT/3v+9gX3/8j5M3e38uRHuvykNdMnEVGr/NSiTlj13wWgP+p2Y3gHpprXolqKLdD1shHdAdv+PfMA/yZU1pa5A213BErNXzrqdJBAy9AUQtYrljDq8JLaVcr0Gq4c+QT539ZvAuI+n/iWf+/iz3v/x8P8+/tFf+WGKLtioHQS6cIt9hIjblWcJASgXNYJRwyJAJGA3OTEK+BBxiJg7Wac/Xh+h9B7/L/V/0PgZ77v+9i7/Ev3sd/wsVXIAAK3XIG25wvBUuvuzwfipLL8UDImGRlseurast285XMDLxEO1xTetoflusjigG/4h+CPqHMKokplfBFYc/MGuEeF4Ia5xGkB1gq4zlfjbdwlkx5ERDVQir6Yf3f9/s/3/p/OH7i/y72Dv9vC39+dgC/hQvcff/nzWJgM4z9dSi23eGwpcWlykbStn1PepKc+DTzvC5zeeUn2Q08u162afuQy4AB/2wTiFgtpACYMi+0EQIZCkgXfrVewY/YERO8Fwp5pIRkjAD2jUAec+GU55/f/8Pw8/7vLvYF+f9tAZC5LI9T2+THebkMxzZd6D7d9sPE551IlpadxcJpcj3NR15em2asyMMLgLziX3FqpQvBek5XBn4baTgczAJ6bfMPQAaYEmuc97UaPDwB54CUdauQgnn+4fv/9/d//I3/P+d/72Nf/P6P32wGOJ1qUp1Fz0gu6m6/ZPI8CX7KiuY6zf12Kqo0m+oz316bS5McT2mTPKIveNn8h9/Exb5xJ6u0q1cQ+Z0JRhPrrHAardZ5ExXeVwn03ErtpY6TADpKgRCMtPzw/r93838/6X8Cw3ji/x72Dv/s783//UNs4O7zfzfZAKO5vGS9zPl1abd52aUT3fecirLsT3M1Zn1C20lck0NJmqWc5/0DLgR4xT/C2Jq47xuImvMYvgSHVsckUkRpcAA4rgXXIZDoBwilVgjK425gw5lmn8j//4J//tT/v499Qf6Pb/b8JMVln03VfCH7sixE1RR1NQ7V7izqXp7HS84XORIursdjOTK2T5aHlwB/2ViyMZIaCf/wIMAXY+wQMDbiRaCCwtHJ9bXBU1uOKPYrQY4G7sHJS8Id059Z/+Porf5Hnvi/j31B/N/u+ZPddFzaVg5S1Mk253Ta9dnUH+SyCDKK7XkP3L+ax1M57IvxlFTD8fEi/i/tFf+KCTDJrFMakMeFibcAkiLqVwyMQAXhmbHCO6yM1qsyVGtFPZA3y7UWn7n/423/F3n2/97Hvlr/322xv/a05PP5fO3nvZzTdMkqsRVZfZwO52vOT0XRbFPBRTdl9SlhebuUD5nwf2Ov+NcotmMHCsgnMat3XCgJuX8QK1YeQr0iIhgnqLA0OGVXiXEINm4BNaswn6j/y8nb/k9IG5/4v4f9qv733Vd+9w7/t0t+SduVpJ57cljEvBvmsctEN5BmT3kiT81Fknm/X+heTmkis6abk+f8z8tG8E0s/AGTpxivRGNq6f+zd2VLbmNH9o+Kd18eAQIECIAgiIUg+OK467hnxhMxjomxx18/iaoOq1putltdZUaXihkhqUKini5P5jm54qix80K/LANYl3JxZwk4cRoMWj8I7wxaQPIQgRW84/0fJn7c/yUe8/93sY/I//XN/r8hPfTZPiG5ENMwlrLZjlV27QWd8+OUz4e+G7qybZOp3Yu+nC6i/ewO4GnzJ7sB3maQZSoyxx2SzDMFlIAhLCVWzoJ78M5AcIa3VNp7YyQ3BPPoOKeE87fr/9f9f/hx//eO9uH2/94s+GVlxrK+ao5dVbR1S9NdMRzmMSfLyJNrNl/nqTnu9tVy3cuxya5n/tj+/yP+I5B5JjUIehSQExGiOmFYCLYWcLVzxEfGkQekKk+FwRIR7/l6tnX19Sy8J/6ZfK7/yQf/v4t9tPvft9d9Hqou2e77eV8WVTWQRJJyV8xp0+RJR4951Z54fz0XEyP7ZcxEtd9/umX/P2NPG2c3yCFsgMlbGTR11CLMfAwurD+QAO5cUAXUXxALvMA5ihBVWAobgCesBYB3vP+B18896v93s6/7f141APxDB9CvO/+hIzcUO0ywxxFjyxGogPVoHCLrFwqoo9bacI0DjwEhD3rTIQgnxOIYAuPffg70pkuYr+dzeaZC7Ldptj8IkZ2OVZKUVXs5n/KRlXI6L9vd5ZKncjkflyI/fTY98LTxP2wg2tP14roHBgcu3DqNLThrxUlkQoP8B9fAlTVcgE6IwiqqiJVSKBeojvTt+h99vf+D8cf8313sF/L/v8v4z26K/5pl3SHpRNIlLb2e2KnpdvtrMZ+Og0zPlx0/wj+d9qzuTul17mndXT8b2H/GnvFP1sy+MREjGTwBQo8pQFEKqQzmljkPhN8pGkD1S4QJyH6kqJeaaIOkEG/f//kl/0/pM/7RQ//fxz5e/v/2/q+8a5c6O8/Zcp6qyzJd8ka2fDmcmrzsj111Bf6/3Q9y2BbJ4Tgep+z86RXA00b8bRORlsDkozTCUh+dBvIvJEMGQA8cjQAdkEHGwOjaCRAJVwJ4naFUAP0P5u38/0v/L3/Z/ynoA/93sVf4f5n4XX4yDvy7XwCGf6EbkB5q3nfpmU403W357noZk10j+dSJ4bTjVcqOx1PVy2t+qE+7Mu3Hz0cInjb/STYemJikzPpIlGWBE+YDw8ZpwVnEJOKADFHSRkW8BteuuDBrPiCYKINmb9//9UX/v9T/KH3c/7yPfcD63229v6v3Be1GlsvTNPMq3x4XWe2GfBoPpG0I7WUD/D+jzTk/dVm6XS7950P8T+1p8z9kQ4kEPHMeBcfPe72JokgjQQ1fOYDCXkgRcIAXU+ACJNB0qSMBFy+1g+d/x/2/jOHn+r98zP/exf4h/n8z/KVzwUsZqYSIYQw3RnqNQMcZvVaTNJLwNXFrTUni9ba09lpLRxjnMjrG4vvBv5HLoW337W4Rkgx0PGTHaah3RT/NW94mfJ529HSud3WVnZaRX5f8UQF8xn8IVMvITHRER8yQY9IirSO4aoyDkl5ieEuP1p+0leskJ6fOU/ioIFi8/f7fl/yfpM/xHz/4/33s9v2/f0j/f7DxP75PdmXJKnrddvnpmJ0Oou1HKadddmHsmu5pWc6gAq6CnuieZod99gnJwDP+I4uMEi+4CxDWncLOW3g7JR3lyntlLZUIXkwICPeKWeu1UBxZD57d2vj2+v8X/s9f6n9AMB74v4d9RP5/MwE4HWex5Kw+822dj1dySaeDKHjBc9qMfKjai0ibayYE311Z0VQN3X5CyP/EnjbUb+AFKQj54KSWoPSj8RZJ6pXDivmgfHTUOxnxOhaABTLKebHmApUM4NXRm+d/XuX/GJWP+v8d7cPn/8jNBYCP/N+vsKeN/fcNA2BDiI+IWw3wV4BILtZcIODWOGGDVMSx6F2UTlDwFtIEvaYAOfh2H98+/0++2v9PxQP/97G36//fz/2f65aei/64iKIuhqnohxxgLpt5Zmd5aGhS9bNIF0B7V6VVfhpF9xk3fv7UnoD8b5AQRihMOFOUerSqMwmiHLQaxkZpCPPcWqTXsRwEMAV4Mo6kFRh8hQjuHef/GH+5//GI/3ey7+n+12F7OdYZKxiby6EU+7rsl30/st3hyrfHw1iybLud57Hb8nLapbtu+PTp/xf8G2vQ2uzvpQwQ7omC8EucBFZA1drMFYL22DogbutmUBUd8LYQorXMRinte/b/ro3/a/xnj/7/u9hX/f+v8n8Esa/9wa9rAGbS+iA5fIkokiAqPVV6XRWBgOxrFRh8uRS2kmPmFDFOEqcsczoaBi7CS//NK8BvFgRYQrZp1SxFd62apsjGZCy7c5rXST8meVqcdsddMomJn+hlKYbLcCk/m0N4xj94ZU0c9lIZAa4AAbkPxiN4C4JctErzyKLEQa5jgApTx5HRGjEemF4HAN8R//Druf7/yP/fx74H/N8kBPu57Qoht8dyTi8XeS6WfXfJSyaz8tIXw5nS43BsmjJtB3FdymXdDfzp8P+/f9zI9QB40FHSKDwXMiKxrv6QmnJvBGVr3zZnRrkgjEQcRSuNgCdjFv4b9W/u/2HiS/2PvOz/5w/838W+rv8NXbMf/zDsr/nfMwLtdPjDMCZFPqz1tt8iETRyBHSB8sgpDZoSIcu0JiJqZbUUWMMXi0uvPQjRIAlz2GINn8CeCgFS4Vs9gpY3KcF1qls68+RSN8mWpIKTPN1nu5xmRSeT5tjklOXHemmPXdn1fbVrv+8rgU+bv/x5YzyRVLN1ZMNRkIFm3QbCojUGAcfXUmurg2VGeIPhL0nUAFdKlPd0nQC079j//yP/l4/9X/ex70n/b7dT3xX5cjl2TFSXNh32Jc34st/Wc96fEtI1S7Vlh+HcLhWdjnQmj/6fzZ/DBq3H/KLWQNWIABBqHJgExqaUtREx4xAF4k+VNw64nIuYg5cGecBXYufN2/P/r/p/nvv/6PrxB/7vYG/d/8ftWhAG1oi1VUDkufEQReS6JTYyCN9eUkNBPCL4ja/1ZW6DWfs7vUGCWP2t6Cc3j/9VImUt2Uq+S8hlTJOuSLK9GJus4IINstnWZ/ABSXk5kmVfDSw/P6Z/nvt//mODiBOecOQddx4RFRlA3zjAdlDraXChUUQYyXUrSAS9D3rNIhkEcpY6jNS/YP8fefD/u9gHjP83PUDbXi953+27/aG99EtaFZnkl91SnaelZnWfEtr0LF0O555f2yRPx09//nOd//nrhjFtjWZofTDDgleMI4bZuhSQEg7uGjx8iJQwJhWHl4Q35qD9WTCRAQN4c//vq/1/4Kuf+3/JY//fXey76v8jspr4mQi5FyyZhkzM+WGku3loi+E47bpT0stdmm0vxXCusyO58umzO4Bn/Mu1oQ8RL41fb4AJZyDku2CB7CthFXB9xoj0azrXE+ABlHtvgMNRbAW37s33P1/1/2H0sv+HPur/d7HX/T9f5f9/WzuQUYYBJ7TIRc09E+tsKWAdG47hL6TwgYQgeXweOaE+YMoZDUhib9bu8m9eCEhvLgQ5H3OapgvLr4nIc9IfSXpO2l3RV+R6nSgXh/Z06A51f+atnPqsqT/l/R/AfwjYKW2ksZ5rCL56rcYQjK2VDngByDRCPYoBK2w0klwjeDTEkUEORIF8O/9/tf/rZf6XsEf//13sI8b/mwJgd5inctv387Ua9mNxKFifUCK6ZtiyNhEVa2VZ1UmZnKeyKXZ03GWP+P9ff9soGblXJEYcDWXaGQFenKIAblkK8Nk6ao8FPKUGL2DxuguIYm+5ioo7Qd+e/3/N/1/6f+iD/9/FPiL+bxb3sqQ4N13ZnBuxX5Z+2e52VTkPFd9eTsfpxIq5kml3blk/l3KmlTyLB/4B/0xQHOFpFPFCsXWrHzwd5ZELjZE2mGPg/YQbxLCIKlCvwEMgQozVwhPxjv1/f5//fdT/72Pfw/7PmwpAlgfWTM04bZtzcZzr4dhfT/shH8YsS/dtMdEsnYqxaERH+oFkS1V9NgXwjH/Q//BICrPAKLHOWuoUMtatt5yjYEZzy72VWq2p3CgQvDBWFISABHeB/XvyfyLJy/3Ph/6/i33A+H974q+a+8t+4MdTz5uezkTKUaTDJAdOyuJK6m1anEo2ll0tupqIwy593P/Y/JFv1q5eE0kwQolI8HrAnfJ1HMhFoPjEBg0yQGvkQB/IiNYlvQjEgovg5w15+/4v8ur+H3u5//no/7+P/UL8/03VwEiIc457j6Sm3grClAD3YJAPygkpjeEKC86YISY893lH+DT1OlqrPFPf6gyek5Q/vwxgWui1Ksv+nNf5fDwlvB7PVz4sc7UMYjt1SSIPC8T8ps+6Uiy1/Iz7gJ82f/phI6izDgcVRJBAwEMMa7tm8Aits39YceNkfJ75X3t/tRAOYW0j0qtc9+pfsP97PQP0wP8d7KPd/7zd7F9WHbke8sswTeTS5umFizLd7cd56JLhIGjSnsVCJ7E7nFlbbYvt/H139v46e9rYP29AxAfpDEOWYoy8iDhaT9x63c8QB+EfCyqwDlwrpNB69NdhBrpLM6d5sO84///3+h9/9P/dxT7g/P/N9D9LLv1CyjzN2bGrm/SS9MmxulbnQ52dZCeGvt8e5di1yZkNTcfEY//fuv/n3zaKWoNcxD4g8MlryBcYx6Cw49woIr3nDl4WFBtTCB6SWQeCICgmgSlw+573fzlCL/f/Hv3/d7EPuP//Zvq/SofjlDWX5HCtG15ULW0PTV+ct2V7kF1epyeeLe21XJouv5SVvI7HB/43//2XjYEQHwDYazN/ZAwbbYknXEqg+RRxg6x2PhK9TnBJLrGkynIBzI84pYJ8+/7vV/xf0Of4/9D/97EPd//v9vaPx/2/32DP+LdWRuSxFCoK7bkkgoEM0EJGju26B9h6bHykCh6aAKMDJ2ECdV5bJI3zb+f/9Gv8C/GI/3exD5j/p+SWC6jptdnNWzoeLqfxcs22OavIqTrMp6o9VFSy7DwdxmYQZJlFtq3T7acnAE8b/teN1DIYzjjxmDhKnLfSSWkRgT+B66+TQYqup4Cxj+DgVWBs9fhaEnhqcBZvxj/7sv8PP9f/0aP/7z72AfGPyc2d39uct9e+74ayJ/P52qR9eayXmSyHS54nW1qKfulPI6P8PNKlI/NQf/Ic4DP+NUR5aTRhfO0ADpRbxsQ64uPXhXzKqqi8RR4F6SwzXBhFkXE4uiAV/Bt9x/ofepn/4/iB/7vYK/z/s/afX1UPuHf7P7vZDHBoJd/TXV0KWZ96YPv5mO8PNduLsZ4Ol5q1LK+bvG9mPh2PVd2Pl0/oC542P/zfRkVNsUFRBiLg4eBd+BrgrTEaMSEA8iaayL2k1giuY+D4/9m7ruVWtuPqLzrYOTwCmIAJACYPBm87ynbZcniQLH29e8hrH+peQ6VjUqji4XShWER427O61+rdAUVMI9PYSC0+cv4vZ6/zv+mW/3+KfcL8/8P8X3E4y2ty6pt7MUzN7XJobm19HBOyP/Rj0nWkvORZ34xFm9TLpRyPdfEFEf+X9m3n/7ADNR99EHYd/C+FUN4ohglXiDoUlAc8AgFYU33aOxABZB0O5l20FEcLDvzd/X9v8v/opf6Hwe83/D/DPl/+Xz28/5sOZXpsi4mnrRhEvRS1GJOCs32edsmhFzPNZFa0V7G/1wkRZK7Ihv8V/wbOjUkn1sVscCLKxeDhBFEIBgmpDfUKr8NAHDj5yMS6wskpEZXE0jpF35//Z9/v/1/yfwzjrf73KfYZ9T97uPL3RtLxeplYyapF0pRkN8oP5JjfikrQ661sSTcIyo6UFtehrElXfPUGoG+739OdU0RKE4PEQMA1JdpGp4CaGbtWAkREJNZGWGkkU4KsRcAcUREjNpQISfF78Q9i/3/4PyUv+X+07f96jv26/nd5KP//JjKwrvZby8dtVE4HbRT4A3iahIx43Rqpgeoh+AXWAimjIhbBKo6C4MytRYI/LP/5w1Rg21ak7EXHSCqqa3FPZH8TvE2yer4t3f6WlcfkVvV8P9djfWjaY334imTgBf8sWE20pyqAKlME8E/AWRtwBtJit+5p4hJ4Pl7HfzP4RBpk8bodxCmmuXp//Ce/6f8TW/3vU+xn4v/LvUo70eRDf+f1LNr+lDQ31jbnkdXzkGbX8X5PJV3O14lfpr5KJf/i0X/FP/vTzjtwvZZTY5WHsG405jSsmT1leFAAf6KkwZhQqqSK2nhihFbRUOoi8yR++P5vyrf5X8+xTzj/72EFUCWypGuyQ5lUZ3arip4UvLnMfEzKoaYkv423/iaPVV1W4jTMWbLsv2LI/wv7trNx5wB762X+2q6NJWVRY4yZsZoKwSwg3BBMiHBWSi+Mcs4SKpUB7ONgqXt//8+b/X+v9f8gKzb8P8N+JvwPt7Q/5Bkh7N5NdX/KZF+ydJLVjWbprT0Xt/uc5stwm07keL6I5Zhv+N/9o9gp6gUoNRo4iLa1FpAqa4H/gzCzBEWKRKTMKOlIEIGKgLlzWngfpCDK63fP/3mz/4dS8nr/t/H/p9jfYf+PX4fFO7UKxhACMtQJKzlfh0xZbFc+aZ1GBNuoUQySEqpoiMJGD9GGEfmjDkE+rAfs9udrt8x90t/3zUwuxZn2x7Y+1+1pllQmU9n1VXJOzt29ypM2K85fcP+X/cNOrzFYCYwBy8KtWo0xr1R4EWqB2BBXXWDBwTuOoyVeAyFQAc6Ogmp4f/z/nv/j4nX+n2Bb/e9T7IPzfxDiIWisieM116eoIYYDj8RRQMhwMSoRxRpYlAFCoBCXxAcHgQSiDjVc/fD6b/aQDIxHfu/mhbU3sRR3eq7vS1nQPL0fep5cS5km1/O0LDzPmsvxlhyT8UuWAn7b/dd/7pRhKCCuhBR2bfu3hDmvJFECYc+oVRFTGWPQCCsL722QBBsp1lSvd+/f//fm/o+87v/Z+n+eZJ/y/u9hzd92//ejBvHf7LwygSkUqKMoaucJpgHkgA1wXkTYNe1vIsg3hsCxh4ixWocEiCB94F7g9+v/N/t/EX6p/0Gb/n+KfUL8q4d3fgsZ66LoLkNxOIh7ld2O87jUtAPyn9TtdCqHGbhAORVVdzhMt25cLl8c/q/4R5gbF4gOFGmI91IzitbZjRrkPRYUEeOcXXv9JQGCLtZybhm8Q0QoQqj5yPl/jKz6n4gt//8c+4T4f5wAPHXZ0B2mcqT34cpuLU0ywZb7sVqavG9ELoprXojLuRy6kWbi0I7Nhn/25x2lIOoD89pLIXBAAOtgmXVe+kgMxYIFJgKG85UIKW29MZ5a7dZpTj58QP/v9/5/Iflr/N/yf0+xv9L//zf1+2Dw2HEd54fJujwGUy0dpzwaLISSzkkNL0Pg6XJALJWJyFJJlcZRMhl+fP7X4/1/xfmciosYb3zsp4GPo7jfCb92fDwPNznfs7LPp4XR7Dbs80le9/lW/f+/+EeGcaOD5NJSE61jnFrqwQfItQAAaUcjCt5ToZAS0sK3BHgCt8hjQ96//+t7/x9+nf9Jt/j/HHsv/p89/088JP9Tnt7IpS+7SdyuROb7fLhdjh2f27a+gBCo67QQ5NSfTpx15yJrz/uvHvz/4eX+7w874rkMQQWOApwLXVf+GmU1FloFxajCyrCoLUMcA9Hz3EojgrHWaxaFke+v//ne/0/xS/2v3Pb/Psc+I/9/PPC/ZKw5nK5XfmnSpqsPWb6fp5Gx9DgM52U/ns81vdwTdkjKW3nq2+Xy1SsAvu3Cf+ykJhoUP1cCWBoQewWg5gQRDr5AUeSIUzES6cBnS6J5QBjcgaHMEKByjosPxT970f+Mb/h/hn1G/HP5CP/bAqAftRf8c41lBF5PgPTLSA3RoPyNJxRHtF4GcuEDuAWrg1vHAWiOFQMSAA4Ba84/dP+vYC/3f4Rs939Psc+I/4f5vw3+P2zfdn8MO6xB2HOBgfMrGylRXkluGBFSR4pQRDwoG4RXxAfFiWVOcqwRNyAWtLTvz/+TN/1/L/ofuMeG/2fYz1T/Ow1iPNHDUpPDsT4cb2k3yDPp6WFPm74WV0b3J37n8/lMrn1WjrTa5n9/27E/7tAKfBUIX3f+BoxwoNRjLzx7icQGGU2Nd47IEImNxkVutXYG/o1WfWj/zy/4l9v+7+fY5+v/Ew/Lfed9O8p7212b9nTN+rwhl2rJ5THN9+zI+nFKCk7K5tiUYpzTpOtv6RdX/7/g36+JvHWanwefHbiJUVricbROeCsEnJ71VGHGAKVCSsog7COQ/0jFyJ16//zPN/N/X/N/jG7x/yn2U/F/dj/P2b7Jl5O8TJeBSUYTMfBDfqr2TVvch2Yasz69iDI/7xNenOvuqxOAb7t/+redVIopCfjzjjNQAApp55SRhHuiwQEwh0MUhALBg5OTQnlrOYvWYKOllu+e//kG/7/Ef8I3/f8U+4T45w8JwHJK5+Y0HBM2ni7loUm68dg0cs7317aVZUm6qzwVXTGkRbJfep4NXz39D/j/nd2BeKPR0HXep1cQg52KnKtgxCrodMDA/ammygdDlHTwxmDLNcYGISqMMR/K/7f7v2faz6T/Adw5E13DZFPNbXVnaTHxvG3F3Ld91Qx1mzZjdepmcZvH/amq2/qrwx/w/8//vjPaSKmYWBd6UQ1/gASooI2xFA51debMCxyIlNGsGF2r9AN4fau0Qd5+JP//Bf8b/3+SfcL4Lx+WAN6T03RLrlVRcg6vqSqLkxjmOl32/MDSujiwSzVkZJJjldHT5ZIfNv7/L3bHOUaWReaEIMpA2F/Zvlg3/zHpo2VYYWypBjoQldHWrPfzwkr4gAEHoB+b/3ud/7fF/+fYzxT/02GsW1D2QztkDTkX4l7zJpN0zseeZFV/6pdkGcgll+dBXhN+l90W/1f8EyRIiBZLo5AEF74OAQuMMoEZsgqOLZAIhIBK6oHwBw7qACAKoBaWc03eP//ve/8Pedn/AY5ni/9PsU8Y/x/P/GTXPT3VU5PKE+/PadaNaZ4NyXhqbkmdLZdqOmfHA59ycuZdnspyv+n/Ff9wboh7SwlhDmGDMRYRGSKJC0GDS7DreIAolDTCRgmq30YWmFPMGu0Uf//+nzf9/6/7/7b5X0+yv8P8HyatD5IrATFC6uA8VTqEwJESTqvAgFoqbCXH8AQR4+ApU5Y58BUMKIKX/sfrgR/XA8pDzWZ+Pe3TmlHB5+l6KrIxy/sZ3MEsqvaUdwfSizKrlkNVi2P5xQTBt5341x0cj13bfYNixiArHDeMSnDXGoNHJ4I7xrF1ztG1rUOj6AWJwPxFBBHg2bvnf/+W/1O89f88xX4m/t+zduxEm7MuP5+vYn9d7gXZj9fjVNwOWUvyS8XpvRPnJaO0qFnXb/M/X/BP4jqmiUVmgfNLzz0RnmugaREcg/NsbfUh3CPOoiRMByw8iw5T4HMeaN5H7v8jiL7O/934/1Ps1/O/3hCA/5c3iAS8gePeQ+in3grClAB5YJAPygkpjeEKi7VhmJhAVicR4dfU62it8kz9sBgQDweAjQu9l6dTN6VVOl/bPa+G6c77ZS6XXhzHZr+X5yVZyrpLmpNYKnn/gt7g2478aceDpM4pySHos+htjBFxSTELQPmplhIjqSTW2mu1fq4JnN+q+oKK0pH3x3/06/iP0Zb/e4r9lf7fvwnvKBgX0LoN2jkSKWhHLlAkCEejguXaG6+8Dt46Q6wVIP69jNpyQpSjTIofXv79cPsf3ydddruMt2WaeSWXfm7G4zG797fkWDZjcijuRUnH5bBUfL6Ul30/fTGu/3/ZC/4dQSDYOFVIOGMB0HB+APLg4BQB+RQF+Mpj8NbUKWQQx5RHhZHVKBD9/v2/b+7/2Ev8J5xt/P8p9lPl/5Y8b27nOm2W+zg05+OdFsd9N9z4chKH+5n14s7pYW6XhudzXU8l+fIFwC/415gAN2OcCB1pIMY7ieCAFLfeKmuiFEFoxzRd1zlbFKxEmHPPJMbICfv+/t/v+X+OX+v/8Fb/9xT7hPh/vAB4vM5iSVk18WOVDndyO4xnkfOcp7QeeF9ebuJQ3xMheHZneV3W9Ljh/8+/24W43vHZgGSA2E+tW3d+sXUhSJDIRYIZChHkGyPwG7/qNASuQhpvJBxpfPf8/9/u/5Nyi/9PsQ+e/x0jswrUIbISlP+aUTaMYmV5JForxhwxwimuI9PrWjklHNJKAckkoCPgKftRX6AfjgLZz/W92rf1dByLQcw1kRU7TUlHgQskZX44pvDEJXKekr7Or3NddV90/x+N8ApGB4rpus7PCiockIEghLQYgyu3CHBPteEUeZD8VDNNGMiE1V3o+BH9/+Q38X/b//kc+3z9f4/Df9+d8+xai4KzcTzSfDpdz6Ugl3udjPMo9nk7y/S0n/hNsqxoxfHL3fb91r7tfv/7nVIxIuedoMETggRFggAfkAQ+sJxEYpl+qfRRmGIMgR+ACi7cyLUbKJr34//7/B/Jf+H/2/zPp9hn5P/s4X1/X/fXNu0OybkVDTtdeX9ml6Wou6m69pyx9iqqocvzYRkOWTk1p2v5FYP+G3vBP3XUEakoQdhRyQREd4j3xDCmiId3xFFDIEqTuDoB57XUFGu/1gUBaPX763/f1P/Jl/nffOv/f459RvyrR/DvuKjGNjux7Hb9b/autbdx7MjuL7Lu+/GRpCiRIimJIik+vgT3mWCD/ZDFzG52f/0W3RmMpxtKpmOvELdURttuWQYafXmqTtWtOjXtL/v0tDTNsAi6P4i2ZqIsxjaXU7rs96fDhZ6Kc//g8F/1P/+y4YoGFDXgTzhn1wu/gB3A3iLOvPdBBeSEE0D+MVZuFXi1VNgo1nlBjZT/yP2fr/h/6n/fyz4h/785/tPRqjssWcF5l3AhWdLN/cBO+6HKdnORJ3VF82lZyjm55kQWp3b/iDf+v7VX/FsZXNRwhkrZgIn1XmLI85FXhq4ruYESCKD+ThKkqDCC+yBJINh6Gx1w9nf3/+A3/T+v+/8of+L/LvYG/+q37T/ftgP+LnfgtFtv/rWEaAGPBl2XyOrAuIOkjnn4Ei013pioMdEcHATH6+qptaOUwLu+ux2Q3lQDWHbF+ZDPeVYzdkrLZF+PyZZ322mZBaQI2fbC03M1TPnI+qa41nJ8QHfwsvnJbDCJWAEL14rw4CC0O2eMIE4F6aLk0vgQokOMca+jC55RFoVATnsWJEbvnv99U/9fucDr/s9n/89d7IPr/yuyRQTmGJXTQRsFhEADU5QRW0XWnaAEwTuwXleAqohFsIqDh+DMrUsCvnsdwO1egLatyKETF0ZyUZ3KZSu7SfB2u6vHab4k0+6Qbaeq48lYD3V6brP6Qev/gH8Ityhwo5zzJhJkHXFc80jx2hIs49q3xQKJEbICyTT81EWrDSYU3q6p/Mj7fyLlyv8xfe7/vYt9wvxf3rzzk2m7LM1IMlFcjktzOef9ZXdhu7FnMt+RYjvwpiDH3dw2h6GtpsP2uf9vxT8K1hvg+VRIalx47fCFVwIQAEWEAErHKHUEw0848lgKqS0ylmoctRP8I+d/mWCv/P8Z/+9jnxD/6mbL/3P/53cb5P9+Q4MxXEhMnJFOrN2/kUelgK1xhiQLSKv1GlA7DQcIOZu0kQQEBABZ7r1/v/7Pr/f/+G/5/7P//z72+ep/f6f991DvkprQK+1TyPDH6Xps6m0+9Om5HPK2bsbxVNBteRy6HRPnfsy7R6T8vzHA/x83BEBPV1FPqTV8IlhJwDwNDui/XmdxDY7RMUj2fQycOwP5wLoXGByBdcG/u/7P+K/3/7/0/z3v/+5iX8//d+e67P/QlUv+y7z/cWj+0PXJPu/Wats/QxC45Qgrar1gGgcfgGVS6llEkPPjqNwqIWuUEBF7De+01uKAGZfae0vhAfxuhXB0c0R4bs6ndGgkZVPBWl5U2/3QDqdD2V2v1el6SmUzlnMHzKCY5Z6yoWU/NkN42TC7YRQoOGT1nApFjESOKmuVQgQDKL2G/08kkF4XgxjqlFi7c7AMJEhphYrm/fX/X/k/Za/zP4w++//vYv8P+h8eGAFAG1OOQwCaSJ2wknMlI7fYBqWxdRqeLRs1ipBSEqpoiMJGL+ApIfK76wE3bwDO5WXqL/WyP815N+2XYarP9Ng3+0NbbsV+OG/pdJ7LTgJToHl1ILL4sdH+rb1sQtxAus+Ns0Yp+Ew8jSFKYgmmYW37lRqt1f/otWIqyFX8h3NptTeCW+E0/kD+zyj/Ev/xM/7fxd7gn3Dxz0T3fx39j+P1uN+fm7I/Hcg8iDIb82yf7pMz38n9/sCayzE7XZuxH7ZjTcehPlSPBvdv7GXz1z9tUGSOiWgjdqvuF6cQ67nwCq/6P446zjnAFDPHwY9b7iTVCgUGpwnZAmMfuf+LMfyq/yee8f8u9iPp/+xkctjtj8001HJfXwdSs4rzbVnzrmKyOvOp7JfrKMZtNZOUH5OqfOb/K/5tDIh6on3EwiJHIuT0PDJBFfEYwbfRURylYl4qGiVTMWgriROOR+8+QP/rV/0P8DSv/X9P/Z/72Ff9P2/RT34P+i1mJjjCNSEkSsuYXdtDKV6F4ogBfxB55OvVvhU8YmmlNRZ+AQKHstiJ777wVzfRXxzOZGnyqRsGMh3zdOKiSHdlP3bnpGsETY5XMdNB7JorOx6yfTY2D4/+Ff8/hw1kXpwgiLmMBeGJ4sJ5h+GFVe5TgjsIzLoYMKHUe22tEOC7XZABzlxj+n79L/qm/v96/8fFk//fxf6O/tc3HUC/L/3XkRuKHSbY44ix5SiawANWiASLsORGa224xoFD2FllZaxDEG+IxeuDxr+/H/jmQGB7KYq2mXZsqIpmmS+ClvNxTCAbOA7kQop23CV8O1SNrBORVMuW8kdLCF7xjyQYQpDKg2vGnmMD50OsJUxSCPjOGuk1j+u1vLDes1WeGxmgeEYx5NW7+39+7f/7Rf8XP/V/72Mf3P+nHaLBaqMJPCXGG6WDVTgICY+LdoYJJEhkShoV4WFCGqKHU0EQTrhZxae+mw7c3gU2X+giTudC7k7FOA79aWrGrNldy1PTkqk+l9uaV03F56IUJEmKNns07K/2iv9VxVOJVZ1RemeldFhhAsfnuYkAfO0los5qwpyznllwBMYLD39fwzUN/AP1PyklX+L/U//jLvY2/xdv8f9tNfBfsgGY3d4GNib9ldUFGyH6b699VvCipfuyO02jGJLiPJYDrcaxKC9LMU7TaeAPmA+8bAjfrJq+zrlgiUZCMwcpmuSKGar8KuSqPBbCWKQCw8IKTKUxCHGgA0EEL+S79X/e5P/ytf5HKXrW/+5iny3/1zen/67sKo4VFd2lYTtWJ/PIduQkU8Jzdm3rnHfd/nydl5ZPy3HOSZ7JB8T71/ay+Xe5oRh4vTZRCy+1DYRHCxyfrJf+VmoE5wax3mBFsLLWRXAWinENJ+iVDMS/f/8nepP/k+f+jzvaZ8O/vNn917RLPnfdeJlLOWfZsj2IRGyr83Tsxpy3u12dZIKL07St2pTlzbJ/yIGfrwzw/z8bo4JhxkoTLKZwLEh4Q0RY836ifXDYATitWD+Q9Bxb7RGW8IEJY5ApfGD9j1HxRf//Gf/vYj/A/p/bVwIsIVl6qOf9eTnU9X7bJ31xvqZ5lVz6JE/37e60SwYBxJ9O876buql4NJfwsvnpT5t1jScAmTkeDIAQewj2VnhiBVPUEqD9RvqIGGNBB0S8g7CPMXXgDayj+P33/+jr/h+IJk/838M+m/6/uMn/52SbtfVp3GYFycdrIZLteMiPQ7JM5+u0sO7Eu77kw7Bv0v2h31fLwy//+7cV/4ZuiNZA0pDxa2CPBgfPAlUxcuQ8ClgYtPZsWoeVMdwxERRwPca5QRKBD3+//tev+//Ql/q/eOr/3Mc+4fwfpjcHACeSD6fjlR1YNUuak91EeUqy/VRWgp6mQ0suvaAso7Q89YeaXErxiEX/N/ay+fk/NgEpKwPyBjtJJRUe81XGOTKsjceeELs2ASKltFsFQiNCVoUgFJHSIcY/UP+LU/la/1uvBJ/4v4N9vv4/erMCcACSP9NKXrLsNPTDNJbVgc3Lpc2b4/aSdDm4hNOluYomp5I1h4mSh2cAL5s//ryBLN4BbVNhnb+xxGrLuCHgsr2AlwiH3CDwQB0CIgcpGvB+oSKBHMGtPYHs3fn/G/yjL/U/LJ7zv3exzzf/q27fAKSHPGvLK89b0Yt6LmsxbEvOkn1+2aadGOlO7sr2JJKl3hJBxuqJ/1f8W0F9cEFrSqJzkMIhwLULDqAplMQRG7tOcSlHMHhxZDmLBBsa9Nog7NC75//e6H8Anfiy//eJ/7vYZ+T/Nx3AUs3NYeDdteyStCDlPqtPfSr4cNkPO072Wc7Ghg6HotqR5CS3KXt0+e8v+JcUSBuQfgL0XwTuAhc4rqM4PFo4Q6Qtwp5aqYQOXCLtrAH4K4miMZGID5z/4Zi99v+uVwJP/N/BPh//xzdb/o7HZcov5/JcNsfpMqeH/VbyaTcfrsNcseqSElpfWDo31wtfjkme9umDZ/8r/v/zrxsHpxKi8p44IzQHYHutlDBCiaip98JyHEw0EfIC7/CrEiD8IfCtBZf+bv2vN/1/X/DPyJP/38fezv/+g/b/39cPEEmU68AYClZDmqgtBJTAKLBKBCxSSGICV9o4oy28yP1aRdJaw1dI/az9uGpAtb/yru2r3UGMMyuT4ryw/jJmeV+Lsd03db9kGZunYWmqy7aZmpE8oDd4xb+VVPFAsLSURwdOwK9rv1RYb20B+EogaYiUkTPHPRwwC9oHDhzASQZH+5H6n5TKL/N/z/u/u9hn5P8353321XG/5dUy0exUNft0P6XNSbJTA1+GZZekWba0Rcm7KdsO1f5yOs1P/m//e7NiHM5De0C+wpYiQ7nE3iCI+D4QGWUM67ZfY5XETAWM1l0AgSnOmJPm3fofv9H/eu3/EU/93/vYj6j/xW6nCIcy5y05pEORb8mRVolMU0rqWjRNz1t5Hei+SvpiKWR7TuU0DfP5x/YQL5u//NcGOXDYEP3X4n706ywWdpoiJyOmcF6WMaHW7aAEcRwR+G1I0JULMq5iwN68e/73jf6HpK/1P/ac/7mP/d36/+9Ct3QurGsgKcQHZww367AoopQYjQJyGklJpIshQoTx2jnttZaOrBpSq6Zk/Ljwf7yMsjrM/XnqlnSkp6zuFtYeSVGfDrvhnJVjWWYzlV12pcex4ploH5Dx/9ZeNv/7540zKmqtsPGGQ/5vNMN2rQaadWiTaaao4EqtrN9hZmKwQfCVAuC1HcCi9+t/0K/v/zh+xv+72Gfk/7dTfnGseS8uOeOn7jAlvKhFWXFaMtKMbbo9ni4zF920YzLteJ9WTfZjR/d/bK/4Ny6uov7IOka1lZxqEZE1BNi/8yQQYGXSgdPmVGFtnZdEUaq0iRL8ueTvv/+nX8//MP6s/93FPiH+xe39H6fpvDSN7KWo0iTndCou2+lylMsiyFUkXTlO82G+tvu+3F3b9ND/4Oz+H9sr/hnygWNhLRGeUYRD9AhHzbgFP4CVEyiulzWCAq0DusdioFFiiqxU4BP8u/d/E/bV/l8KKdwT//ewH2D+B+Ob/cA8yQd6KmRPhjY9EnJiWdcn8xb+CVOeZsXULmkv+7lMyo6cx6zdlg+WEbxsXNxwziNwf8KQNB6iuxcy6rh2AmDI1Dj2SDnEKF1bAYOlDjIEYrG1EDCEUvYD938z/rf9P8/53/vYZ4z/N/d/szYjdSNI26U86+o2PR2ESLblVfDp3LXiyrpL1tfddDiU2Zic+CgfDO7f2MvmJ75Rkloc4cyooTjgyJVkCLwAchD2ow1YRi5FBFfuhKZcI2UsAnehDZw1ju/v//9G/4/JZ/5/F/uE+Mc3+X/V9edqzHZiez3udiwfZNNWjF275DzX4zws+SlJq6LIStKPXBzSy8NLgL5s/J83PkRmzLqm4f/Yu7Itx43k6i8q5r48AgSxkwCIHW+5jjVjy8ceH3vGXz+J6tZRSTJl9VSZZ0pkdPfppaqfkjfujciMG85zYLGSfHf2c/u/QAFEqAagVhJjpR3lnlMqZaBqZWX4ycz7+f/t/O+r/ufP+//7xK/4f/xDzv+im93/6ojPZ7aha9fP6zAOVRej/pLi83EorqfyOBfRNo44OaP4iFC8bdujz/7t8Yp/LjxQWBGDmHHeQ6oY3od7sEeWhyN01nrJfKjQnAbhjy7kcqwdloJqqcBH7v/8+v7v6f91p/iM/H9T/5/XKstGVGfxtI4diVPGW0TXcT2nVZ1H8XnMs+RczeeiK5Lz1EzP/b8vh3//z4MWwjoomQt1vmEo/M6hU04AhwLTY06xAIYpwgiziqkgDzAMR8cUD39lH4B/9HP+Dz+e+L9HfML3/zcVwDSwMcfxWgeGr+PjcroO/Ix6HEe47WvWEBzldKPz+YyaPi1HXD3v/7/gH4VjcpZKzRn1zintHVEoYBI5yxmB0CBCnMJWaszg7tW+rwch1ggIpXm//+eP/T/y5f6PPff/3Sc+I//f9Pvqh6LN+LhE1YSbLklKlK48aur0GNVH0mwDxscUtSzBU3+59ueBlI+eAF4Of/7+ICRH+zI/TrRX1HlMd/8fyrVDgfi9pE6gkNE9gCicsAxHDahQJhQGxgfIvt//E/+c//Gz/3ef+IT4J79iAVwU56GkG6Jbk5dHXk8X3Ezn8dhtJzTzc7uO1ZGkZZFs23ng5fHh9n3+PF7xL7HarX4xUIYoAZmXnEOu3Kv/L4FMUUYc2L9JkJAUuJTGee0YAVAwwz5S/3/lf0ie+3/uEp9Q/9+k/9Mw1l12joZuSFt0LthW0zbleM7GHqVVn/drsg7okvGA/SahG78+evs/4P+//EHxoO4BDxW+lxByxGxAoKBYO+A4dt4bri0OeR1QLfHeKSAIe6sNwtJB9u73Pz/u//nB/3OXAU/83yE+eP+P97txXMjimiMioHRCkfBRCuUiklIQYoLONIJKTySV0Ab2AFIIBThygXuA+7i3gPO6NVHLtjSvz6EIOCURb6cxqk8cd1Wx8fRyXeP+ulAa02QhZXVKHzEZvBy+t4d9oQ8JWgwDIC1iRDtHnbG7wbexFjpsCdsdgTVWmIUzRBKGUoFyIkKRIMTH9v++7v964v8u8f793/848z+EXJbT3K/RcCnj4bLyoijzqqrmM4toPF3bral6MnV4YwPD/YDih1z59ZN4xb9AXlBPFKOeMskV894LxLHZzX+d2vd9iJAWJNPC7Pine6OAWa0tEEzqD3z/Swj5Mv/z5P/7xP/D+1+jqN0FIlGAce+Q8sIIC/bGkvIGh08SDvyicVCSYp/2NQgYABFDAFGEmPj2eaCbDYG867MNlVFWxnyKEc6blmUoWrLmmEV10Z0KtM79uFxL1IxjVW7F/GAZ4eXwF38gNpA4o/tmPwC4MpDtPi1MCaOcRrsbBwl0r40GAilFrAvfuN8OYCwNVR/Q//8F/xP8fP97l/iE9f9N/n/W/98er/jXnjPoQ5kWVBlwRHLgqAGIO604DqIglGeEiaADhPT7fhAduH8f/zc8CAIn3u3/8Qb/FH6d/3ve/90lPiH+b2/85HlG2LUlvK3mrtrIqZho1nVs7ru+aoe6O7VjlV9ntsxjlFd1Vz/xv+PfSyQR4yScU1ACAeQcWUH3eSzNfFBuwARs7s8DEAo5goYvaaU1lYQKLZh/v/8X+Ln/L6TP+7+7xGfb/3d7/ydrhnrNL+20kTiOEnQ6ZWxK6XJEU0gLedfxltdJWafZkbS4LpLy8vDo3/H/398dEOFSK+ywlortaz0D0UMc8G73CU6KeUjWQDgJiYMhRWgYjtUDZqgxEgL5gfj/cf/Xk//vEp9t/xe+qf5plFzT5TIu6zTTiq/93I7HY7r1S3Is2zGJi60o8bjGa0XnS3mJ+unBav3/LV4O331/8Ps+H+0Doe9uf8aRkMcpsV67gHyHDSM8nC4nlGmvnAo5QEkJnBAauN2j7eP8f/fh8Ff/z+f8733iLf7Z2/u/X94G/KYLQGWVYp4g7YWRTiohcYC7Z9xDLRCQodYD4TugZEAo4SFzWoSak1FidpXwzXrg9jaQ6ES3lBzn/HQa0ozy6YLQFCdZml/LMiL5OqOVlJSeh/mIu+KyzY9oBvpyMOZgA8qDLBMUh2yOoAIABqTzXRY4Z5GhmAZJBxE2QivLkGTSIez2GWApzPv3/76d/0f46f9/x/iE7/9uNwCTKJvqNq+nmhXrel2PaVrmc1/S49I1Y0eyueRxO13Idc75jEs+PfwI4Mvhj/9zYBQKyT21wjm4azOtPDFYhZ/AcS94wKi1BhgnqAy5QrvwHzAyMqRsK+X77/9/5H/yZf8fJfSJ/3vEZ5v/pTf5Hg1ZlvYTyks0zts4tGXUpWU9dUdCluVa4OZ04i1vTkW5oonTeMSPDv5/etX/JNT/QAUdr8Mpwlf95jEH3FHimAqHqmUoyLmh1hKO9gSOmbCIeGgslNJ9gP/vj/O/4dfT/++O8bvi/43nc10PTZQVSZun4xyztkoWmvQZO220KOsliY5RsixFdmTXcunIA0r+n8TL4Q9/OljguVGS7u571ErosFaaIQiVCYmbQyA4Z5wgiD0A1EFmNdfWI24J2TXDB97/fan/MWHP/t9d4vd0/7dVqGsysvVr35Pm0sRLgevzJT7zJRnLcawpmi/x0NPlNI7DNKRd9vAK4OXA/UGDoNyo1IwyKQBUFllgTPgbph5ihbhmwFEEgIDGUyKg2F2AQkFAlfHOgQ/kf8TBl/7/k//vEr8r/p/Isbge5yJGuGoHHufXaW7ifr6eQho4jizNhrYtr928Xk8YbZyk0ZP//+PfDlI4YfbmP6cUemqh3U2AgAyFv9YYQA1CEUcth9BxAQFzUAgJvQeacSXoB/r//8D/CD/n/+4SnxD/BNzCf9mRY3c90ZaQM0ZlEPjssqT1KW0Lirs5266XbOFB9DfDEU9zWaeP2PL/Sbzi3zKGOQ2nhalm0ErAJBYGW6uYw55irIP+x57g/Vjh3qNXgfixtkpT5BH9yPofv/b/8LP/d5/4hPi/XQB0U1zW23A9Vtk6MtaO3VSwK98yOtRRnx5ZR4vmhPM8xcdmDImhnZ74J98fHDDUW6YlNmzf9SkpDSLAeyM0wAZ5pzlTHCLgoIV4H9wwFmASmF9JZ9X793+/0f8EP/d/3TE+If7xbfzj5nqdTxij+bx0pzZfl/hyui64TyY2Zvzax3VRVMmZ110Zb1lF0RP/f/rLwXOKdDhCTdS+4lPRkAWwgBgQFUS/8ZZLhrCzHFAiqUKKaMXDfyBSGGb9u/1/3uz/Jl/qf8qe9/93iTf4x+jt+x/8dy0DvPf8P7xtBk433I9Td+667BQdj7QtqgknZU+qtCqP4zWn523aloQ1K4lmwpaqf8Bu4Mvhz/96gNKjfSbT7/rbEsR2qDvHGLcY2N36T2sniOSSW8CB9swpEASDNcBL+v75H/RW//Mv87/P/v9d4new/0fc7AcW86XNGD82+RwvC5+ytWiXU054ki/XrJ8wbvqmrvP40rNtzVccz4+mB14O//LPB8UlQkLC3dmPeqWdDbk66DZumHKh2KcO7Ft/bSB7aFDgaO6YC3mbve4CpO/v/8Mf9/+yL/zPn/i/S/yc/7/5wa/AWAMhwylqQjEKVaL1UAnAKVdAI0aB18woLC3UELkd/JZCCQkMX7Pym6//6E31z4eVTVHC+4lFuAiqP6tjzs6oZ+fq1Exje8VVHp1Ifszz5kKyC3v47R9f8e/h3tYneH+aFeQZJA4w8Xrnb4wPv+2P/Q0MhVvQdRQrxiGA3uqQzz3zzn/g/q9A/1/6f/DZ/79LfML6//b9X35Nh2s8lSPehoYsHU5SRtbtWK1t1rcsY0WTFexyLofriFMWd2P7gJL/J/Fy+KsL+p8jzQOWDedGBxEmTVBkhBuPQtYWxgVxYCmX0kkgnJfeckVMSBGCS2zl+/H/1v/ztf/H+PP+/y7xe3r/k/KoTLPLeRlrntXTiGpSUZoUNe0rwquWLsWwTTObk2pFMb1EVfHwAuAV/9rhcH4Y2n0GUO8VGyaKSQqoMFKHag4HvDOKHAfEIgP5vjCEgXDkHhijPtD/jwZy2Of/4PP+/z7xe/L/O6NzvHVLmdKMVc0p78aoGkjHyvZ6JphVOGEx6Y7bBafp2vGZtU//v5cDQQersEKB0xUJh0OBE05a5wASRoUUQCHyQdIpg7iEUBsDsCXhXGUQCFpYTj5y/o9x/Hz/f8f4hPpf3Gz5kymv2HVqE3y6zkuZLcllaY55ehq7amK82KIBj9PaXnBU53Q5ku4hPX/fxsvhuz8cAsEzZiBVISOHWl8LxKwAjhLp90Ufmmmg9zEgY4yGXoYCwQThRgnHiALE+cf5f37d/4fJ8/3vfeLn/t9vLgB+4QD+29r/1gfd6Kl1AfzC7Y9KdMD8bgCEoJIKOcm4AYyJ8LGyjtjdVoZATQL57IXmN08EQnl7IWASd1m0DGXB2i7p6yWpLi3KI1RU3aXqcXzZLkubXNeontB55E1yah5MEbwc3F8Phu+rPcyesTVB4WQMcYHiiZTKE2iDSmOIhXofcAS1RNbp3TF4dwEQAmH8of2/r/7/6Kn/7xKfkP9/Zf6/LU795TSkw3icLmikG2sTVqCpJRRHlC81apoE1wOZT0tbVahNnvyvzIHvhBug7Ig31HsCNDL7XN++CYwbSCRk3FEXEG898zpUCRB6S0Eo7ahk+iPf//zA/8/9n/eJt/X//0H/v80PEAHluQqfjlA0Qrt/lrCm1EOIJA6KkTJvhdbaK6WckkELAIE111oQKL0z3/wYEN8cBkh4SAaB33GUzs26kXmlx6a9pHWC2Fa012LqS7LNUzQ07ZxStBYPxv17vBz8Xw4EB+WvicHAa7ObMyEHJOKA6PAFhR3BDDopJUZB/+9VQKgPABcKMIBgEAMf2P/7+v4Xw+f7/7vEG/xT+Hc9ALj7+M9NxPdDeqZ9s/GIt6hJGUobtKTl0E10OpMoJqdLXZJz1OGh7/MrH9L+0en/C/6939/4Ew4sxkxIFdDPw3mB8O+YBEYWVFvIiDbw9bGHMhCEs5SWMxuOVrx7/8db/Q9f7/8JeNb/d4nPqP/RrQRw3fgW4TZeES9PMz53tGo6VKG8T4r5EuHraUbxeGK0uKzHKIooih6Q8n8SLwf0x4M33gaUK2AEdFQRvD/XFkHpU2UF1xgLAWEQaNxKxZQPxZSwRjqgqVRA/I29K9ttXLuy/UXWmYdHiRRJkaJEkRSnl+CMHXQaQdCNNJC/701VXZRTiarvjd3CdVn7wa4S7Kfjtfdae3Rvzv+93v+B2Jf7f8/+v4fYz1T/f+7/+O12wz+Ecr2u3rKYobUK6BTByiMUXSAEeWuwx3btCraBSyypdjY4x+EzFuDrm/t/Gf/W/4tv8//ief/3MfZ9/3/XHA/9H7rDsv+lI/h0rf/Q9dt8362f/CseglFQiw4hi0A8hqA0E5KDP1BacqCTAZw9NRFDSKGRSL1umzDRCwVBCf4YKfvNOQF5tyAwdizNyFJV113X523CZbUQkvdTs2yntNwtV9bTcZ8f6GHgjShS3v/cEuGGf9D7QNCQVVyE4JQRMiiI+s5LjuM6nmGJZx6cPCXe0oDWU2BUSMXX4d8Q3h7/v/F/dOv/ofI5//cY+4D8n9zd/3EZKpG1xXg4lun2cu7PvL8uWXUZjgfQ+9tlOiZbQSfKGz4W7TwnTf3ZCcAN/8Io4iwSBqsgCDLUWOa8ZloGogJeawHasvilK0jCq1lGI/wYR5jYSN+c/3+V/2P4xv8Fwk/8P8I+Xv7vPv/fN6e5SocxnYdrOc3XaX+UJz7Xl+O+aM9NubTLkBw62SX5tgbvcE2fF0BeNv6PG4EpvTXyOk8wMHq21vh4dApxgDnwMc0Fx+tiUESDojYS4xnBZl0AQLF5z/hP2W3+l6Kn/n+IfcD4f3/edybX4+HQnvrDbieWKpuS8TofabttxvR4GYqyH+fDUg6Hqt3thqm9zqfP7gBeNn+jG2DyQO3N2uwDcV1RQxyl8HYCaYwh7EvDrYGo72QAf2DweqrZBqS5WluD3q7/X93/+5r/p8/7f4+xH9z/+l3e/xP3q39zvRvSqZQ1mbZcXIo8mWlDy/Y8CdEu/ZSn2anMZc0uVTe2R3Yofm5p/6vsZeP+c0MdR2qdzUbgwkkgmCoAPrFCeXgpF5GInmgmNDEIq6iQU0pLpaPDwmj09v1/3/g/l6v+J1I++f9D7Gfi/82lSGkpm2Q3JdeiI8m5n6bDdrfnLO/66VSfLkMnRD8k2ZFc+3xbfPr1n4B/ITacOekEOPLAvBVackUDi5IbhQnAkzvtlMcIwedy7fylwggasANXHwK4+ne8//O1/oee/X+PsY92/+f+/c+jTK5dum/EuZVVMp2KMT3M2VGklLCkZkLuq2bZyzShtWjbah5l/9nJ/799xb9VSIH6F1LEdag3EGYosHsjhKcWMUA4MsoEFohlSgkHXkEhcBrwqMbp8J7z/7/U/5/3Px5jP1X8z0XaJJmQLNnytqtEd6xOc0n2Rdd17Vz0h/54XfJ6ooTX3fF8TY/P+L+JYeOMR5b5AFwf8IctsVGA7hduXfrrsELrZmAPIT9GKojQ2AcP/B+By19rt2+e/8Xy+/w/l8/7vw+xd97/+ejzv/ebgecsY9dxL3eUjmzaDpdTKQ/Foau7qq4v2zEvph1rBZesSudLss0m8hnpwA3/ch3zFVj6sDb1SBM51lQCPwN3HQwE/0Ct1eAbFFXcE8GDC9JhIwk3EKnF/8P9P/Ts/3+IfcD8//35v2Na5bvpfNp1eUFbTnZsYdedmLNzvsu2bOyHfUmLMzv38y5Jl9N++9z/v/mz3CCtjCDMUuGs0pKYoKwDOcA4xP/g2LqimUZLMUeGritd18FAeEbpbQT/YN/c/8e+9f/RG/6pfOb/H2Lfz//9Xf/fbQTw7f1/mEqvLcIMHAIJhioKYURrBdQARanA6RPsNDGRxOgRUFGC4ro0AP4jsNC/eSHwbY/RPz8Qlp8TeSIt6bOMymwa2oWW+W4+1VNVya7bpQfZTunpkBS7sqqbI//ZM4QvG8c2QSkcQPMbirVBHAcZOKgBYG4MQjK487UgIAleZ30EPKE2jHrs4avxRKt3vP/H4NuKf/zs/3uMfcD4z+6eAK+Px5ZUbbMfL9WcXk9tViZbei6X3bUeaH3YEzpMQlRb2R7leT9X2fKTw/v/tBv+gW47vFb5AILrBCBignBiqUTwhXLrOY+ERx44RTGayISUilAPokBh49/z/t+6+H+t/5Fn/u8h9gHxL+529x94zsZjMhV928juQs59WmXnJd+206nsxzqpapbt5+2Bnue5afOpSz+j5n9tLxsfNjwK0P4UuDxRyGPAIqh/wy0G+i8EiVI76agOXCmkmLYe0ciC88oKKax9+/zvt/y/ZF/mf8mz/v8Q+3j7P++3/7e0IZfDhS/XviHDtpS5nCdxKRqSzbWYBM/Geded92QWJD2fqtPu06//W+t/cWPBMTNLqNaAaS10hAcywmpAIZYqCkUJWg8BGmY1tkqyAOzfeRYQuAT6DvP/r+p/X/b/k2f+7zH2w/nfX1X/s8I4HqJg0XtnvIpOeeIQjwYTRpiSOIL6Xx0Dw1zFSFVwwVoTLYeP7G+e/xV36T/d9gcA+nBk+eV6bK9TdTknl4bJjNF6Oe1SxvqyS+duPstDPg5T/uwAAP7/l000Pq5eW0V4ORWD9Ravx1yEthxHYYHEMRuVRavaZw60gZZmLdIp4Qj8ynv2/93ufzGEn/s/HmIfb/7/Bxu/yuNxppVsk+R87a/TeKhKNi/tZV+f0nbb7SXdn9t6EPWeSlaXE/305z8B///+t41YNVpUlGpnItHIGGopClgrzx14AbmWBLSMkhosgQhobCSIg5UheNAG73j/m7Gv93/Es/7/EPuA+p/Kew7gdKyu7JLxZqqyIsmH/XkeT/1JsG1G52k5EypKeV7aISvTPt9eZbL/7ATghn9OVAg4GgC6xl5gZhm8DcR2SpV0SoEXR4yRtQnQC2GjRwTBO0bmMI9R0zfj/1v9jyP83P/zQPuA+Mfkbn0v2fPT0rZNV7RkHJbjri3O1TySuZ72+21CC9HO7aVnlA89nRsydtUnZwA3/Buh6RriGeJOOA1vJGMkgYDc59RGbGU03DsstAoeUcyC9LcXj8RFSt5+/+NV//8t/0/FE/+PsQ83/3f/+tc4JttkGA5nyYu+Gs+pFGeWjG2776viVMlLXe4OSTVkjaTHbToPn/He9/f2sjF/2QDkIyeC4BC4YDQwSRRVjFAc0Hr8I3An0frIjmGQ/zayiMDDBySIRwq9Xf+jV/z/hn/0rP8/xj7c/M9d/FeH9bBX04lB5KxJLkVG9tfdkJ1PYrw0eVIvjIrtVB6T7WmUeZ0Q/sT/F/xHt55klpQHYxT1VDCthOFRO4OoRcY777RUxGsaoiFBRW4IU5RYGiN7e/6PvJ7/+7L/izzn/x5ir+O/eN3//4/VwF9VDXj0AIC6Ww3Y7vmSQfwv9vs+y7kcToQMuzTPirYst6xYZQErOa/7MaGXw2kZf/Zev39mN/xbBODT611f7RWFbxDWQwA3LhiAHiHCAfGRUUPAsWMkELwcSAWKjfIumPBm/OPv9/+BAHji/xF2//7HvzgOaCPoAB6jQ8FqJJS2IvDAqIM/HKD+YtWZXGnjjLbwIfdCEam1hu/wh2bt+5UD+qHbZ3UvLsshy9Os33fb9nLI5mOdn8fxupCi63s2pvWOD3W3nYdx9/kcwMvmb3zjgkLeagkvEz23gG8nMcNIOk2Rdohxzbz1OGJnGfbICGe1J4pTI7HB75n/o+LL/A9/5v8fYh8x/8fvFgDSbT4cm+I4HMVhnts5ybKyGLuSJ9PlfL2wfCzlrhlOrB0LOdJSDuKTa4Ab/jFWOEjOrLFIccPZOuwjOHYOnlYxEZ20WmnMuEVeGKwjl5rTdSiQcWL8O97/+hr/yXP/52PsO/3/o/tfv8oZONCMIPy1BGJ4m+YCbq8D4w7elK3VZPjLWjVC1JhoDu6BY6bWYhKJBH7qHbsB8nO6tMlyrURznXk+jt1c9FNaJ6zod6WYu55MrNkeaNlSunQk7z/jNfCXDREbCwTfScWCIEJoCMES+XDr0oKXwdpxpaQDgRDAv0crDbPRM0IVuPYYPH/P+x/rv2/z/8/+n4fYx+v/uT/+20/7bpdnhLClHY5dkcmuZPtBVhPN9tOlPkzLuM/nfhoKktQnMSf55yP839kN/zoCb5OKBCOIFsEYGoHHCQMu3EfKuffr6L+hSHkf4EEJ1pQyeEzGbJD47fM/r/Z/kxv/h8+e+H+E/VT7f2gy7M8Q0Ydm24mE7cbzTOexo/WhPvecJk3C2VQUPVtE0zUZnT5jxu/v7WVj/7gRnhLrBCWYMCMpjnqlZ0oTBfL+yz5wBDwfKcxEYMFbLon10kTHrbfs7f1/6Pv4T57x/zH20ep/5G70rxJa12Ih7aUb5/7aV5cd6U4ZrZP+0O7LZDxsl+uVpjXZJYTslmX57Np/tZeN+esGR+s8ZSGCy6YRw8MAebM6+sBD9B6btc2PWkeIREIq4ygxwAvWFQ4WMfP2/X/f458h+sz/P8Q+XP/PXb2/HM9lvWPnNi/yJKX76ZTzVGaneklnmss0KfcZ7dNm2HbTlPfdrv+M976/t5fNn/5nvf+tCThjiSwDIaCdBxIAL+eZ0SDFgcNFQ4ghXAgkKGYcmBwoPM0j/JJyb97/87r//4Z/Ip/zP4+xD5j/v7//Y2CHQ92XfCF8ORdlIo/DiZ6H+ppclj0ZZd3M1yphWXlIl6XuZZkUn90FvAD4Nyh4FCxxhNEAJMCtJX8gdgLRG+0PgVFu2eq8MWdqHeIOmkWPOEZSOPXm/P8r/S++8H+Gnvc/H2I/1P+/y/n/++d/xsN13MomTQ/ZmWenpN8dCSkuOSvqXZawRObl8dCVTcLL3dSkJeuf878vmz//aUOVUvAaVkHYdx4QjaIBsgZBWGgVlTXA+LX3GgMZsGtBgBLMMbYYKQI//J71P8xu+38Jftb/HmLP+t9nr//F/9gwEjCoNS6wZ0wHTbyxGrgc/I96D+KAOx0lARdPNGJRCh6Q0cx4tco8+Y7x/5f9/wQ9+38eYh+w/nc3/3+WRc5E2zDZVOOlWtj+MPD8chFjd+mqpj9e9s21KtpRTON1W1THy3P//8vmr36jiaaI4HXsH0nHolhP/BEjqVuP/2EVqOPgtwOoA0FuHcLgBijHQSknMH9z//+3/f9f9/9RIp/1v4fYK/zfAv58N/z/Ltv/+d3wnxYNP6WiGa/kTOfTsB2vY9MP17qbu/1yrustaIW83PFzukt5UtE5+4ThH/D/X2xjIdxTGTVjImpF4MmYj8TLgCwylHq5TgXHqAJzeE3NQ/CnyCl4PROse4f5/2/8nzB66/957v96jP2g/ve7zP/r+/l/eeznaT7uLkm340kx13IZjvKyK+bLQsWxlddk31cjoXJsRbJsd8tnBPx39rL5b7fxCCPJrbMCXLSxmBBtqV5vggjPrA06RMA741hwIZUGLw6OgUr3v+xd2Y4jyZHcLyrGfTwmyTyZF/NOvggRGRELSFoBC2GE+fz1rJ6RalrgrlpVILam6E9dJPopaO5mEe7mmDrKQcV9YP3/5v+z//uJ/0fE77b+p2Oy8iWJy0aMgyxZSeeWxLeqr9PLLU/La1SsgpddMvGhOA/NMn/JZsBX/AsllbHcc0EEAYBLzTbhmXB41/mYgdwXVirvJTMY0jZxTGulgkE7M5DqA/f/EPl6/4+f/P8x8Qnf/+43AEdnWbfdciVDW85FGrEoPU+34nxa4mG5drEYqzmjA/zdXOthipd8+uoU4OVg/nSQngSqtdjn+zDBwQoD4h5zxbxGFFC/KSkIlH9mBRKGwldmc5aSzfFA8Ef2//0y/w8M4In/R8Rn4//q7u1fVrTkVsVLP45kqePjwkV2TPJh7tuorwSN6kmsdBRJNbG6OKWnufqKBf+7eMW/0NvGFQ2W7a9+yHnE7OYVEDmo/buHsyFeCu0IxsDpeNi7f4TEIBGkR0F86P7fX+7/nu9/j4n3+////7n/7/sxakq+DseID+NtHC8n0Tc3miaplDO7ln2dnCZ2uZy7a9pEpDrKL58BXvGvAO1Bot3u21qkiUbWABXfx/08IqDfGKc0MCq1e53+8TttowT+Q9iHgz9w/w9HjH/b//Xs/3tIfEb+f7f/jyf03Da76b/I5+w4VSK7pPW5XKOhGrO4q7ooLtpj1bTzOlSyio7rk//7nw6M6c17jDFTbPcCAZaPAqTv/SXQCaGk44gAFTCMMqj+3Go4O4WVRbtHMHv//j/ynf4n+xqgJ/4fEJ/v/f++A+BwLMelIOzUjE1fVX29xvV8XDk9z1XN03wGjTJHt/pSdvGpoDTJzs/6f/jpp4NXLBiBqbXB7Lt9PHs9nE1C/jYbfMLgL4atgJNWkAsCtlRLDglfYIHoh/r/fuv/kc/+n8fEp9P/dy/8yfkYFWxJTqPsJzomYj7KuJ/ylU/NtapP1ymPshtJ6TpEkkZdnF+/evH/j1/xT5wWaIN07L1UUm8qBMC5t5o4JbnSG/EmAIixEgxrhIEj6BCscJvAWn/g/l+Ov/F/9pz/f0x8Qv5//82PNRHNyqmNZcb7Kk66MU6T4Txm7XIuk7W+TFVyOvIpJRXv0lgW0Zd883sbL4f/+ukApwH0jDCDnSNBU+KkIIpLshElLVbKScjbmLsN0vbeJ+RpsMhL4qmy0nzk/u9f9n/y5/7fx8QnxP99/d8U1WlN4oiM+chLUQ4xl4zUGW/qIyH5JJYxL3tanGo6LyTKhpk+8Q/4t2gLm6AbaDKqgehTFXQgyFCMdtNfzsI++r/fA2oHHM4jFTasoPArQRDT4gP1P/72/of4U/8/JD6f/w+7u/1HXNb6zG4Fn0+8qWgdrUnOomlor3nGk8tc0CKZxczG7iaHy9we19tXhz/g/2d5CJybzSBiPSgyBadChWJQ5TckfcCbtC4o45AHgkA1otZKHqD6WxskZpA2Ps7/lyP+6v8l6HP+9yHxGes/u9sA1Jd9c42747m6ipZlDagAVq952U2XpueMXRtxGbo0HdbhmBRTmzXFF88AL4c//nwIQumwMUMCF8xCpRfSCyEVZcgws1mppERwnoRvaE8N3hPBgBKYfVOYCe/v/3m7//vb+//z/v8x8f7934YQsTlkAPU4+N1H3lGnAwvEaEu8Y4J7+FFxrghm275OjhsvLN8Xy+Cgfnj+n+t76K/zPiHn5ngUIluWtZTTsWq60zmfz0Xd0Ca65mt9u10pAP/WFaecdF/+BvDlQMiBaEod8H2o6IoDBYczBKwD6CWjThFpFQVdzgVloM8VU5IgC5LAmYAdHPX753/pm/6f1/5/8dz/9Zj4jPX/rgBYLjMI/uEqu+o4zrI65xzEfzEufL3Nt/yWll3XVoRUfVWw4XKJ+/mrJ4BX/Id9T4tmWkpDhfMKEOk8R5gZDbk98E1KS5yQLEjKlbXac4cUA7LAmNvo+/t/8Jv6T5/+Xw+MN/in/5b8VxQKudJwipZxCgdHXMBGIcmlQZaAogtWbIZqhy0mu8O82pfNYYbhO6d/+Pmf333+l8Mqpugs+0lENO8WmpZHKSrSi+oSN9PYdvSSRTHLTlnW1CytxbMBGPAv//vAqTcSU2KMRhyYmxOCGOG0ASJArCGYM6ksIcwr0PsO+01hLrW0wSjD3z//S/7x/kfxN/9f/pz/fUh85//5xv+HIPa9HsDiX8kIDgjBPh2+G0R4jwzdhJVA/2XgFluvNLabRgTboFHwkhKqqA/7WnkBvxIifzQjSHIvI3QR8P917s/9LWpnUucV7U/Xsiqv2SypPE9F11/O1bnqbpf0fE3yKvtqGeHl8DM/7HReYEw30GZBKlBre1cfDhj+JIKifRaQ0I17Ttxu3Iw3vg/+ksC9ZsK++/3vrf+HoN/4//P+7yHxwfO/ITCrCGPISsIU1l4ZRrGy8DvSWjG2QV3ZFNeBaa6xU2JDWimDJNkbzZD/YTtgdfcyIG7GtSVjtHZVlcfpLI/kfE3bWq5zdMwuq8jaJa3S6DRcsjMvScK/Gvb3eDn86S8HjizoecGQ1B6StYdcbYMUJli/MWytlAGEv8AU9BraOzmJtVZRrQOk+LC9f/6Hfn//J+lT/z8kPqP+v1vvBeFtPre3KhGy5Zeq44Nsbry4Lb3sc94VXSqavOnjJDlf0kiU/fAVMf82Xg5/pQdjvDMIWD1ReMNuH+lDDLiAdI4BLpHh8GUwlAgGok4aS62Wgm4IGwFp/iPn/zh+7f9h9Nn/85D4fO///8v+n1Sc2xNgn50iDsxe9OWlXgsSZ33fd2s25EM53tJqAXlZ9WUznp/+f6/435yHgo4oCWYTwiMNEo0TzYC7Cb9RRIMWbLPI690feGNG7T4g3DM4QyLdB/p//Or/J57zv4+JT1j/FbqXAKqomNdmuDVttFyX5NrPjF+GcbqKfiVzVJZNfyvKlU236VLXfEzW4/P+H/DP7Yb967Usl9JzyYNjmKj9VhDAbja5IasCHFdAeDOCKc+3nRSANlAS43frf4Lf+P996/8HSvDE/wPi7fz/b+///rkd4F8aCHq4Afh9O4Bq4d3SsvQyRWwR/Tnq26wcynmaj/35lJWn9dLNabbUl+Mx6UY2fsGBoJeD8AeOkZdqb/xH2FGPFLVU7s98SDptqJbGS4+xd8gQoRgyWFDrgjVMADXw+r34B8z/vf//2/5PSp/1/yHx/f1/35b58Ic+v8W/vgjWY/WHfojSuN8/+XcIAqMOQQlBFuF9zlxpJiQUEK605BYpD7SB7q0kG5CHvc0cOWWCEwqqkNlHzn+4Q5jczQlLFddJs85SlJKUlE2n/lwci7nM2Hku80Xc4jwd64bR5jZ2S1Y0v/MW4Vf8K+8BhERQsVlsdjWgmbSY7ReChkCS3jcDbGKDYq+EFh6Ym2GO4D2PY+I/cv6PPfX/Q+MT8n95987/ki5lmpVHXrXZMrM0iasLgDqLhniJWj5cRVm2p6QYlkuydHMmb8ffN7r/73jF/36vtyESmEVwIAGoWFBSaDhJQTRlWmMULN8f/QwGHqAwaAXmFZIBuIAn7CP3f4tX/Y/I8/3/IfEJ7//udv/TrDryIYpmQY/pUqdDxeOka2k09KJpo0REU0TzimZZznmeZMdb/9XhD/jn5OC1006IsFFgYQrBaYG6B5amCLK7tQPCwMqcssrDxxsIBc42boVlIA12l/APxD9/9f+m6Kn/HxOf0P/n7vh/UZTlSi+yO52acRiXOb8UbL1117iqz13Ux5LGTVdNooqpZFWxUPLE/+E/3UFxbY3ELnglNSckUCo9gTxN92U/2G6YeukY0Vx5kHFOOIn3DADnTDH5UP9PkCGv+H/y/8fE+/0/H73/8/77XzydhktTx1QMYrqcY96tQzaytYlbcs5OPD9NbM7p2l3peBub4TSdnvg//MwOSgu2j2JhHiywgE15Yp3khjrE3OaYh1PTnnq9BSGd2qyzgbLAgndmC+b9/J/9A/94v/9nTD79vx4Sn1D/Y313AvAcpVPZZuVUinxdu/WUJEU29wU/LddmvLJ0LuSxnWq2i/+ZFnISX+/K/zfxcqD0wBicijKSQv3HXmvuvHXIAtVXxO8m4BTqvxeOuo0ptq93kT4QbNCeAOiH7v9kv/j/iGf9f0j8nvT/jUWXtmCnkcqpHlg0t3GfrEMXpctFijjhl+5YznFJ8pzXLR+K5Tn/+3L46ecDZpoi7yVQN4U5E3CWnLDd9TPQna45RSwRGxOaQLkX0lMeqIKybQD9oAQ+Hv/4Of/zmPg94b/N+LLckrHLmpUsc0rzmSzxccz7Y5H1WVysRX5NLp1MokvainN9G5/8//CXvx3sZoQ3BqkAB0g20G8kKGv3ZiDEOCGQGAhWTlDjGHBziphVeHcIgPIvrHw3/gn6Hv/s6f//mPjg+R+9IeotQJ/AL8U4o7SHn4oXEhmmN8MEEiQwJY0KlLK90ZSC2hSEE26Q2H48GaD7C4BvbcVy0qRRRYbTtVzZKW3alS91NfG+L27nqVnj7DZPt7UoL1VUDF+QDbwc/vznAwmbU0ZZRiFfcxD9CvS+4cYyGaDSCxQ2RZw0GiHq0OawMxaHTXCy72+k7+//Q2/mf7/N/zzr/2PiDf7Zb/v//ikB/Evtf0YZtmG0O0qCjGSgGdle67HhGD6QwnkCRJMHT7UM1HlMOfzqkISflNAb/WE/cCLvDv+uzXKd5Ok8RZJlRdl1zTDRfDonazST5pTn5RA30+maHG9Re0mOyVdcBvJy+NsfD2Q3+LS70qdBQG23m9oJG9OcIo2Y1nTbOFYg/ZUKyhscLCWQ0B1wAsc+wP/3Df//Nv+3twQ+8f+A+IT8/+79v1iTOL/k8sLm6DZmYpQdleR0ibt4Pa7jSufbmLBrtcy86aehWK/1F0T8b+MV/yIY7TEJYkOOOsuRUjYEE+Tu/e8NNcQKa41WBLstWCwtdgFhtQUjObXvn//5Hv8Ms+f8/0Pi873/38f/qRg7kaTz9UTrpi5PSdzSNuNJxeqipLeFHGtRjUV8pDVtZ5afj+kT/wfjDkpoRjEWFvvAqdSQm81mCJyURJRCysbW7M0/oPXhXJ2WVBNvkXYbMcGwj5z/+3v9f/b/PCQ+4fvffc+PbGpatlTxLJK6kZSlZdYsfdkV3Wm5tm10Hm9zHh2L6ZadWTSMLMq/egJ4OfyVHHY/38A3QUDnY2E8lQJOzW5utwVD8K3ScJgS7cQAAfwJ4nbvFLCe+7CJ99//v8X/fv/H0NP/7zHxCfGv7vp/jPut//w/7F3bcuNIcvUXNet+ecSNBAmAAAgQt7e62mvHxDrGO+Hwfr2rpHG0PBt07FhaxqiFfFC3CD6pcDJPZmWeHKu+b2oa8vxruabjqc2v6cKLLmumeRwrTtG9vqdJuWTFQr76BcAL/r33NOT2VlJCYYA9IB5TzhzxHBBnPeXIQq6IsYEhAB9lACkC2jpLIQ1PP7D/hyL8ev+/8/+n2CfEP0QPBYCzgl63260byhuap61Ob2VbrTNam6UokgyX7Lbe+pFgOo147dA8VF/cAbziXyvnkdIScm+l1oC7kMB5B2NtVuI4ucmdCtin3iqJJIquIvYHkbioD76f/7/Z//k6/xtpwI7/J9hv5n//8Ps/2cPsPw+cPr9d6ra7nK7VFafH09DMY4HWkSZbPm/zvW6P58u6nflY59tEv+C4/9/YC/5h4PuQB38NrSDQicjpDRQeMOCUs4EaGGsZRsZjwJiT4evhKxZKozAKLuFD9f9/1f/b+/+eYp8w/pOH+//upMVZcj+O94rzLi2TYzkGQnkr+JGs80jvqD1VQ/AEa9uh60CXy67/F/FvNfdQWE0xCz+80QoDqKUy0NjwGdHEBzdv4wAwEYAr6gB1nCqvpDZCfeD8H+GUv+T/+/7f59gn3P/zsOMnvbVF02xHPpVjeRz6jZX9cStuaEmnnMwED6zsxprnuGB1Q/HWFl8d/rH//68HaXSI8F5ZHUt/FAfujwLMlSQR+1oITjU1KpyZoxwI5nVw6sBigeIe0I+c/6OYv+h/MbrP/zzFPuH9/+P+X5xNRZuc8dQlA8tIOrcrXucBN+emHSnOuoySpSxHsrFu6I54WXf8R/wrrxlRIZSH4+Mi0HtKiA0/bHTeQlrNrESYWk0ki91AmDJELdIQqhCx4bvnf970/xHCXud/9/6fp9jb+M/e9v/+7TTw38cGrFIsToiFnFE6qeIrJbVngWBqgYAMvh6Eb0DJgFDCw9hASoELB29ileB31wMe7wJt52ScSF2S+V6V+TRmJS17fDoP7TKze1J28/mOq3kuz7etnJelvX/FBQDfDj/9+RC8MhEh5feSEC+ZkhbwKAmmAOdSxk1gxlHtiCBQIw9kIAfhqSOGMhhSh/fX/8Gb+v+r/t9e/3+OvcH//6v7BzhlHEAICmOQxwpCykBgj9BHFVAqrbLCSme1idslWYj+lgeHQOMaGUw4+914fzj7W5G8a5KOJV1yxVtP+ro7nrfT3LcDT6flSNvwqD+TquvTbb7hqvvBpf3+Lgv5/38dDAuYjhd/AnJuMKKSSgy9RDIEfR+8t0VGQ0c8UBGkMuQFwEa5Rgs9FuDd8f/t/p9f8Y92/v8U++D5n2eH/8fFgLzs6DVn3XxHLV6vUzLf526c7s2wDsXWNk0yJ/x0SWmbpznNKrwev+J1wAv+MfLcWoUhcIH0Q08gk4DacHYB9Cxkd8B6pbSV0EhEoAx5PxY6cAGiqIfm/fP/3/l/FP56mf/b8f8U+z/i/x/y/k8+vP9ri+GebetY5zOv8TldsrolNeO3aZmqrDn2433r2ja/5NeyXa6Xst27/yP+yV8OIbjLKLnDVQj/joYAjxQWAjLNMCSaGxOdtjU2DgdLAAXxTpJI7pwC+v39/4j80//e/43xXv97jv0D9n8aRS0jwYcrEOK+QypwAWGBos4rb7BADLuQTmKJnQBQa4OAARAxBFBIC5j43QVB/HAhCO9JVbM0n/ClGetxWMtlmxpyORParkXRVOmtTNN6IdWG6u3CSPPVNgJ9O5io/xn5P8DMBm/OUXDPFkKEotJPXPPBtIvTHM5SGnkC5xp4jag2LrgLivm79/++3f/1yv/D67Dj/xn2Cev/+/6vD7QX/AuCAXWQK4qwComYMAxbS5wGOjC5l7s/gy1zAsvwPxc3gRMSazzO88Ac0Efi/2X/b0j/d/w/xX6k+b9xKYb0dAxv53ab6qE88uFCiolXCz4WS9+cl20uTuu4TCXKmitbs9OO/4h/66R0MHC0cIogZGWGcAeswRxxSbT3xgNKBFXOM8oZcSqcbnAVXhPhQrL3kf1/HL/e/+/9f8+xT9j/99gB5LemyEuWnOtpndktnencXcau7YaN8Jx3p+5UsOM5K6p+LviQ8+rLCwC+4N8D7oUAwjpEjDMyrvfi1BrkuFFaCggppQYqAllIDaykkAenT7hmAagMvhv/3+v/lEDyEv/3+d/n2Cev/5PHZICjqmG3e8tSfj+NJ1J2N3Ztk7xCaNqK030rUToVKafT1m3pheXDV/QF3w7/TA8WC80E5lrSqPwPEYlt/XH7n+fEx9sB4kO+7+NmQBKl3imGWAmAibM0OI+P3P/7mv+DXf/nOfYJ4z9+OP9b4a0+zhkem6Ufly3PCnJB/aWZ+8u1uWBO8unejPXAUKAHeValWfsVMf/WXvDvgeRIIx4LfBgCGpd8GouIZwogi50XFhMTmAHShmMORdQF08JwKSi09APn/yl43f8B9/6f59gnxD98iP/bxrcEd+mK+KWYcdPTqu1RhcohP8/XBN+KGaX3gtHzdc2SJKEo2fH/p38/EKgoAkh4rqzXgMbVfyIKOAqjIaEWKUzi0H94QYRxUCPoqQxsQRvLJfEfyP//J/4TvOt/PMU+mP97TwLPJwRoHt4VKJ1QBEOhqUdSCkIMUswIKj2RNE6bMgOkEApw5JQhwH2cFtC1aO9rh+7Jemuac3GaeYry/tRd+TonaVmtrOyWU3NKsrEqc1qj41ds/33Fv0WeesGwVxI5L4X3DuNwYA5ZaQMuIeVGAmyxVSb84oI7UCpeA0DJqZT6A+d/EHjV/9jv/55jP9L+r1uD6+SaDLd+aZp6Xov83KEqT6sLLvpsO+Zb2WTbnd7Icbv26YjoXv9/wX8AJyMaS42xhk5bbaAAykeZZmkDbQueXMjwkdHMeC00kT5QOwB98ANCcfru/p83+7/BS/2PEbzj/xn2D+j/IVxbx6lgCAMunbFYSOccBSHaS+GixIuAOkQVYgRShiMT3igTXigSmKfl9nfrgT3sASYJytJLvZ667VLXp3xMxrKb0qJKbmNSpKf+2B6TO7vTHi/raViGpfxqDiHgXx1cAHLwxph4yDGjmos4sSEJN1yRcEbBg0MVqEAg6sF5CyW4ZhwIbRAMjhy/P/6/mf951f9Au/7fc+yz9f8+BjvK0+RClmN258OE70c2p7wYpvNKp7Zvrlk/nZNyQye8jgnHya047/o/v+KfCBsCu6DESQEt0TpkZQwyzDy2ADuBnPaxLKhAeIKMD/hUNmR1IdnDmrP39/99j//otf635/9Pss9Y/3voAip2renIbgWh7XBZElrW7FxRfCaomfs0v7a3lbJhORKeDnRMq+bLLwD+dkDmEGgXccgxjVEcA1TWIeikQQZTLRHDJND/wNBceBC4nVdRKCywNhupG2YAfmT/32v8p2jX/3uK/Uj9fy0vT4TdOsK7au6rjRTnKaT4PZuHfqi6se6L7l6Vt5kt8z0pq7rf+39f8e+Dx+aYCqmpRnGlt2WQEGkENcQRYZQWnIZzJeEDQxB1wAIHmMBaCULfj//v8Z+SV/1/sPf/PMU+Y/x/6ADK23G8pdPljrexJUuP8yMj65ZVa3caOnZi5/Z0ZtfmMt7u+MjS/t599RTg28H9fIBGOSjiDkajKZIWhuQMOWk5F8xL54kizgsdJ4KBQ1KCuCoAyZDIIcXd+/d/vq3/8xf+z/f+v+fY55v/QQ+v/xlrLkWXHgm61gnJZnLEp/xWpUeG1r5vrs35emVF0dbHbV5zfjyz5qvDP+D/z385QK48V0hJg4FAcckngT7wgUALAuUX2gnPrDdAIacEhBZgQTxzzAOrAut7//z/d/zDl/n/QBj3/P8p9vnwLx7K/07ppcj6wPmLno2sXs81u+dnSpJTccvTgc34GEDftyzZ6hwxNFdo5/+Hf/vrAXomlFXOO8iMNYI5QzkEcSCQh4xNGKeiqhPEnBKPBQ34D787ziWSAuD363/CN/M/L/0/iO75/1PsDf7xb+H/h7wAkI8vAOjaXi9ZecrG+zIyOvAaj+WaTHwc02HcmmnkDbtuaO6rhJSkYvcvH/4D/n/+lwOW3HgWoIctBh5DwY20zgZ/zajEKIo24HC0MjZpKaYQoT5qAxqrgj8g7v3x/039H7zM/1G44/8p9gnz/8eaX7QLMb+6ErRei5Dmd8t06uZ2y3hD824tbphUTV7cb1t63u7t6XbqvnwC8IJ/F6//HQHCes+Z4NorAq3hmBitgBESOqAc9go7JCiP48FIGyl5PEXN5Qfqf2H4ov/DwD7/+xT7bPf//CH4m34r1mGYb+uZr1m25ReWsLzqluswF7Q/HuskY5S1S171KSma7ZR+efYf8f+LP/DghZnxDisvIXOceKqcUi78ucIZudjHTbUw1EbxX2i0Rs4A4S0WRARX/oH1v1/1PwgE+/zfU+zz5f+7/s9H2rfDn0L89y42bJOQ4HsltNaSMBFHfERIALCymgMjsbACUQyooMogSRBgmHNpgXm//sd3/LNX/g93/Y/n2I90/1+ci+tSJ2nDt5Sf23bo+YWv9bWrq6KIGX9xbI7XOjvzbqOXPuH9l7/+C/jn/3qQHLoQ44FTKEIfMSEEsYohSyPMeRRzV0x6jyXGnDIlGIYaYKZ0YAD6/fU/8Nv6HwB7/v8U+3T7Px/y/xVt2WXMtxyXp4Sm0+lO0a1cOK7pdL+s47XbLgytKcumtSfn67DhLx/9I/7/85eDgCQQeclwOC0ko9oXRQZ4xAMfJzxkBtZJ5QMmUUgJKMLaQgk5Fk5YSyh+//7fN/0/IOIf8V3/4zn2Cet/jxeAlfO1vy8Tn5JluW6kLvLL3NKh68ZivZ7627Rk9a1N79XUF4w0gW2uX50AfDv8BztgzpwTSBPmlYEh8/fKQxoIHInTv8i83P5jCBnxikb1P6cNd9gHhw+dlu4j+f/L/H/IRPb4/xT7kfh/ky1tlZMTIXM5lOxclbf1fBvJsdlo1jZjSfIsm+exy2h5P6bHbrh9eQbw7fDTzweFOdY0MH9DEMeGChbATYVUDqK49QNhwbkNbI0LxZFyOmQLLDh1Hfe5Mv2B8z+/4j+8O/v871PsE8Z/8VDuv0ku89qOW9slS78c+2EmtBrvU8+GFc1JXbfDdqlXMm1Tdb3S+3FN9/hPfjnYkL5RCK3RyBoZhb6CZw5snwPCuUBCh+QfGaoI4wxA+aIALrDiwsYswYCP7P99nf9DeN//8RT7fPX/vf/vI+3bwf90CBk/CyeGtbGQQy2Mwohi6bWzWHMpwj+YEE2dUUQBKKwLJ8wh/m/2rmzHcSy5zhel7r48iotEiosokpJIvgzu2m3D40a7DY/tr59gJtpVXT1qV3UmBGSlogrIAotAPlyeiHNubA6EOrHu1f0/n83/Ei/9f4/8/53sjed/aYdAHAL0iWfEeKN0sAoHIZFhGr4eAR9aZEoaFeGTQlrDR6SCIGvvCRLum52BvHkX0PK0pe2Jz9m8iLGZWLa7ZmkvhqRl/aHJ6vNU5l1ZVpe8Si9T124/ZC3QM/6t0hD2kQomqHVYi8RcaMuI1wjOR8p1y6ckxCLOcMQ8YIjPoPYoNxF4g37D/R+cPOf/iRQP/n8Xe4f6/ybkp/N8rPuD6PiQHegpO56rvGD5XpBTtm+3RZLs5+PhONGp2A4nusv5h2//B/z/m9vgldxLgxU3XEokpAkOmD9ja88PFZFbYTiSkq6XgBgrzWUI2Ekf4WjJW+7//DX+k8f9333svdX/qZvdf5cuP1/zQiZ7sYyn8jjvjx2f86FOl2Ualmzq8u4yHee5rQ+7eT8OTfoRA/4XBvpfbihBzEYNCNTYaI8j0QiBopN6Xe/BwDcgwij4b4koiRhpZqix1MDzwJh7y/n/L/gnjDz4/13sHd7/CX3LBSxD0vRZuSW5EOdhLGSdjods6QW95sdzfm36buiKtt2e21L0xXkS7UcnAM/4V4BkjqOMFDm5Mn/w0MICtTeac+yFCRZHB2fsCEbMcbr2CUbGvVdWRCvecP+vZC/1/4/7//vYl/r/swGgv7sB+Lrxnz5yBDHfBwA/SHuQiRYwvxIAAt+TIUEL6ZAQ8OlYH5gPGjOG4Ztj2gWixDfPA5D8JifYHreX9MJ31x3ndUq3dXFu2LTwiran6nBeDmzu8qXrDv2WiYrm+fb4wRzC04aHjQNNzwkyDGI9FkFr5xCoOAmCDkkDWg0eYAj1Efx1UKAQFLh6TLhbLwUZeb3+/zz+42f9/5j/fR97h/H/2Q398/xfTxK2P+UHMQzjlJIi315zsSxdntbwRfHLsu2ntuyHgg353Mlq/8j/bciPG8eEjypiTGiQXMDRrLPbmRAycG8E5t4qCj6cS5D7HnO6Xg6CC/c6RKvtq+t/CP5s/gd79P/f0T6f///b8P/768CvuhBw2hkVrJYe4L2Wc6MgdGDcrUsdPfyIIBy9WTvNiObgHzhmCoFXIJHAW998HUhvZwD6IT1KnvQFZW1a0Ss7XMom35WkF+ScH+dc8qYYmr4Y2z0bDuMkPp43eNr8h9hgEPPBOm191HJd36CBmAFH84aKNf0vNLhsJjH2PnDngjZoXRUOB608weIN9T/n4mX+p3jU/97F3mH8v13/U+2nel/UCW+6Yrqy/S5vqrqciu2YT9uOjydR1126A6RXu6m/FnL58C3ATxvz08Y5xaQBis9QMHBwSAUvveQ84rAW/bjALAsOpEAIcGzGeh2DRV5owpkTr+///5T/o1Q+z/965P/vY+8v/0dvdgAdDnU900r2aXo8j+fpWlYg8Jf+lDdt1m+HXNL82DcX0eRUsuYw0Uf9z9Pmp1822q9lvRHYGmKUKB+dBj7mlcWKM8lZ8ExpFZkXVsGRckQFEXhl/hRUAn7L+Z/r4t/H/u/72ev3f909/3/ztm9qkmOT9tllWS4DSdrdnJXpkhWHQ3GYjzPpyvNlv5vleOVzmw3kNHy4dT+/s2f8B8Ae03A2QlNm4eScCUJ6Y52QPHIgAsKvKUAg/BKIQoAnVIJys8IYR8nr9//QL/f/UfmI/3exd8j/6c0GoPmSsno3HM55NvQXns7llW4vgu1qsghWHk/dpREJu/KaHUiX1fPCP57i/609bf7ll42MXDHv47oDHI7MRCN8NFIh4PrCgVs3WCksvXXegXfgGmsZONaeWRXhv199/4f+8tv938AIHvN/72J/kP/7U2ogEmADjnuPpKbeCsKUAPdg1sQRRBNpDFdYcMYMMYGsJCHC2xQEpbUKaOY3DwOUt5zB+TzT5VAU/SWv8uvxtOXVeFn4MF8P8yDSc7fdymbO5kPdZ10h5kouH5ANPG3+54eNgWBOPTOCmhhJlOvmRkEFoDFgKw38DTYIZyTz2kfgCMat1V4A3UAYVa/e/8nEp/w/li/3f4/+n7vYZ/h/hv/Q1eX416Fc8v+7EWjPzV+HcbvPhzX4/pmcgKTOYgO0gEYdhWZEOYafH63NptavV01S2eiRChh8A/J4rURzShlOwZ18+5CQm16hOrTpadhn46E/VfVln01JR5qmFkt5bLsdP1+mcemKUnTTXLL8JL7zFsFn/NNghFnX/3EZvQpA9w3G62h/RgJmWDvKuF/FgISIHzycV0BAEMQ6MNg59Pr5X/TL+z/86P+7j71D/n+7AWAQXUbL/TVlMz0eeXEuprK57vbZaXss6ElSuRuT8zSJ61bWTQNOoPiuwf0V9rT52w8bESNgm4sIYLQsKMuJwkDZIuGcAdCxjkgHFZ00GOBvNJMahAFzIjiM41vO/6Hypf6PP+r/7mLfFf4f83++2SD++w2WKkjNMVZMMIcZj5w5xvTqF4ChIeuIsFErjJwWMhpEhZYGmIIOjjD+lvd/jD/X/+AH/7+PfV/4f+z/+1Z72vz88wZ0vFiFP1dCgeTH63YfHADbRpk19AtpHIsKSRkDNwERxbEPHI7YyaDM6+d/fqr/F+JZ/zP5qP+7i71H/CN1ywGk+ySvj9uhXOrDrp/lYc4bUdZdvR327WXJqzTLdsl16KahGPvTjgj5wR3A00aQDbcYkL7u/QlEGRNt0IohbQUGNiAItxK8AosuWoaRlQRZRdaLG+OF08q84fy/X+f/UP6o/7uL/eH8n6+Cv3QueIgMoNyMM4abtYB0HSe/1pADYYSoQaSLIQLivXZOe63lShu5jEAy49vN/zv114TxHFT/dciS/jB3eVFVfX9KWHmt9llXtbtjsZTbpUnzrhyz/Ycc+fEbe8Y/wzFYTYEDqGgB2JEGzddy7YjNWuMfpWJACxhhoAE4olqBe6DwnpBaa/Lq/N+n/X+A/5f5H+zB/+9i39H+v8vhQll3Ks5EMJ7kLB2GedjVhF7PNDlf02K766fDth1FtdvypGdj/uHh/4J/RKJShhkbAqcazi0a5jXVFAeKMCbOrmU+ESCKidQY3nCWaxliMAxz93r+/5n+py/1P+hR/3cXe4f8X/3BCoBzXZZ9O5ZJIpZqN6XX81zTfttds/p0KQ7jdS6Xw6Ws+iS5TP15bj+6B3ja/KvbIAonobgUjnlmkdfeCUpN0I5y5r0R3klJAfUQ+zGoBI+tFYSs/dseR/r6+b+f8f+X/T/skf+7j72/+v/b9b+CL6dtn6bj9pgcKJn4IMfuKA7LdJmGajsOOd035XUEdQn0YNiessf8r6fN3/99Q5BjUmHKrJScO7+OA9DYUM8AjkYxh4wGdIJDZ+s4IKel8MhZpr2J6zzAN+z/Jb/u/3rE/7vYm/f/WoJMlCZ6TqLDPjJkqV07yTDRdO0mEdGvK+aiMSYYrYVEioIqsIphHcM31/rQm+5AdmPCK8GrZNu0y8TnC+jKeRTkNOQZzbtzWxyzlI1Jckr7S9Uux+rjuYOnDf9po4S2UQbCqdTISs+1EFiYdfuPBikOdNwrL4yBwwoepAJCDnQAi3JdBwaq7837/wn8+gf+72EP/H90/Pu4CUIELalFQUoLgV0aeEKADRgMR4VpFJYKqQkPGq9jmwSO2CokuVagBiJ7w/3f6KX/B8sH/7+Lvbf5n7ev/xZZj/M014DmIeFpMTdyudTylBTzaaGi7uU5zcfqSqi89iJdtsny0cX/X1b8/9d/bwKIN4jy65D2oAwNxLOwtuAGh5mO3K5t/msah3MvdcR+HQ8SnANJp4NGb1D/hz/l/+Vz/Q9/7P+7j/3R/f9XyX8rjOMhCha9d8ar6JQn8GVEg+ELYkri6LVd84IMcxUjVcEFa00EUmDAW3zzuL+b8b4ZLnNdtEMzJGk974QoMlmVR4D7pa/zMt91vN7thsM05Nd82e3a6SM2/HxhT5v//NuGaoj5zqJo9arzCQaHTnkMMQYjHQAfEWcg5gsSKVOKU+sgVEeHHHh5HF99/wdg/9T/86z/OXrE/7vYF/t/v+j/Ef9f+89XuQhuOcJA8r1gGgcfhKSgKFlETikclZPAPY0SYo0s8CaIAxww41J7D9pB02+WBLe3gpzlkM7s2gyikdkx3c7LPqHnvsmu7diNbBqbJW1rIkraVZlcSJ195x3CL/i32ILM904oSpywntuoNMPAAgS1BkuhvEQcwz+oo0DcsOFa6MAtcAJs37L/h8jn+h9MHvX/d7F3mP/DN5v7jhXLi23RHXZLVi20nPcTP03DPHYFZZwvx3THpDxzRg7H/fm0Z+Oj/2fz9//dgHSjq7hXBGvtBEPK85XIMVD/0tMQDGKg970WDpyEtauXBpqw3hmqaOyr6/8/j//0mf+Lx/6P+9h32f/Lbq4IrPeyqignJV9mOlTZ8ZTu2v2FHhdeHuu0GS/8Ms9Nluy2p92cJeX2+H17iKfNjz9usAHlr3jkGllw2cLEQGVgnnjK1lkAdq3r1JpZ4qP0gYugnaKg7OC0DNNvOf/vZf8XBR/0wP897P3t/7zd/sOuRJ6b41K0shYA3DPnY5n0bH9k/HLa9WNbnqfxdE2yvC2aqxynR/7/afPDzxtqELcGRH+wDsMZOQV6nyMbVr8gkUXcgct2HDNCGZEqCG2dRZQQJ7l9/f7fz/P/L/P/OH/g/y72pf7/lP/7k+0Adh0gw2N0KFiNhNJWBB4YdRgjY41Y98evq+Wd0RYeci8UWavI4ScCSmnfbhxotdTd0OzO10NHyzrrq6ZrMzmXvGUlr2nStsfqNHPaiXROZb271sP3Hev/mT3jX8moKFckggRQCBNHmFdrZZ+LBgfk1rlAlEaHhZQkSMs09Uw7bggXTofX5//ol/inj/7f+9h71P832f000LJrBnkd6mwiSXoo0pJfhl2StRPPq0tyKtO6TIb9ucqH7fk0JeyjE4CnjfhlA3i21hJCFQZ9j9YOLiwcnJwRQMSJMkhZrThbO7o8w5JGYhWjhoBAc8S8ev/3Z/h/mf9HiXzc/93F3iP+b0d80dZ8FH3O+HE4TFte1KKsOC0Zaa4n8ALHfuZimHZMJgMfk6r58ALgGf9mHdeohPfOM0dCwNiGaCG2K2YsxthHhagRlir4A8xOGuzBZVASHFqXuL+a/3+2/wOTl/1/j/rfu9ht/k8Q+7Ii6CsXAIJDQE5hynEIARnqhJWcA8nkFj4spbF1GhFso0YxSAphh4YobPQQbUBefqs/kDf9QVf209jXy/4458O0X85T3dF2bPaHU5mJ/bnL6NTN5SCnS0vz6kDkh8sHPG2Y32CKFAoykOCttxyCO/9He1e23DhyBP1FQt/HI0AQBHiBAEmQ4Fuf9voI2+Hw9feulia8mlVwPVrKtDVEvoxG0sPENKsqs7sqyzsNIi5GYzmkAhKIAfavpA0hRusZCpxyxqxgWpHb+/9/7P/Dz/yf4cn/9z74Sf/fz63//CYycPf1X1eXAa6Wq5NYbRaXS38o10XbnMhhN2zrJj8u6+320sza3ezcl+PQ0XaZr7fDA67/eol/4uFMiAiIYiMJ0AAdItKIxhDTG39AQAqSMy9EvExmIMJZq6JWxjiEub1Z/7+Kf/ay/49P+7/vgzf7P8Z/04GfbgP5pteAGJlVhLFkE8MU1kEZRrGyPBKtFQN6aYBWch2Z5hp7JRzSoCKRJME4KCsftwxsXOdtwUm+yXNQAFXPQPDvzvtVwUc666vFbraf7dfjYk6l2A7bXdPsH1AMfKn/lAhvEXHaSyjqlkTuDTVWKI68QnBU6bYWSecNBqWAJWMivQRgldp/P7L/hxHysv93uv+7Cz6j/r9qALRYbRclX13OdNZC5S8W52LTStZu4I/jpcqL2ezS1Q3fn2flcbXo23Z8wJD/Ck/ZP/+RARlDKvl/gsSXLOkA6jjIf+GIU4KB5Adtxo1mBhGBg7TRasoYHLmAc/e363/2qzf7f6f6fxf8zP6PNwLgG+V/5IhD/QgQ/CoI+KRYiPk0AESw0YYELaRDQqRBMh+YDxozhi0zTLtAlHh3OtDkqh/gctHPL8ucd2UpCDvzUcqhrI9zKo6X7Ybm2/O6KrpDe5l1dFvQZpOfHkwDPGW/oxnjCAS3FEpTHb0GNQC6XltPjA5IwQlRKQ0oAkjuIAEEiskciBurjJD0A/r/yRv/XzTV//vgv3D/xyTEteQqdY5JHZynSgcQ+kglt8jABBEKWwnC3ylinIQaY5kDrsBQ2jPn3y0BrjYENaftbiHkrK1Pxfksh8XY7M7zmsmyPveL/UBpu2/X67rY7sVlrEdanB6NDzxlf/5NxoDQa8GDSUQuTWoZjBWEOXIU0rQE+o9w4gCWCMkNZlwprTFNJo+U0nD7/s+f9v+nfYRT/N8Dn5H/X+3/J/mloWVRN0U3butmqEbWLvNcHAtGm64uLnJ5KHMhyXpcLmfjcjh938t9vgFP2Z9+n2lGAqNaBCm1StUXyJhxHvKxSp3ASkJ25mkAiCMSfEi7QdLuv+i4wx5+9oH1n+Iv/n9T/N8FH8//4aNiKHaYYI8jxpYjyAI8YPhgBYswFBCtteEaBx4DQh6naVLvObE4hsD4+9uBrtb/rq/rbnOu2HFVby5jL2gzbk95JRfbI+lJ3Z2qnJfH1Uauc5GvLiX9zqf93uI5/i3hiXxZbFGARM2MNST64CxFQRiOPGR35wgwuaiMR5C7DZB/IgRPG4HkR97/cSxe9n9N/j93wSes/+qq3J/8P9+Np+zXf8tkxFDkhVEmOpD6UoL0w4oH6SMX2ChKBcHKgTa38JVBCDOJSRrTDkowfnv//+v3f/zs/0Um/4+7YNr/++j7f+mfMqZSf69zSEtD01YGSNrKESwQCw4jamgUya4tcEuVhlRhUfSGUUcUtUbc7v//Y/3HL/N/fPL/vw8+Yf3HV+v/wGZNPzs1BaGr3UEWEPunttif+vl6s50dRbU47HbLvjuN/ZySi2RV/oAh/xWesj/8NhMGVD1RDg5JuuiCThU+RuMkdzYgnjq3QPSTyDQkABmF54xa+BVE0ibgm/k/ebP/R6Jp/v8uuN7/99IO9H79DyySQdGwyEXNPROeshTs2HAM35ACPmkhSND+VMtIfcCQ7GlAEnsjtKPvdgQkVxlAJ4bDYVP2u8W+XxRN3rVju9916+0ltf737bAkB8Kr4Tg78X67rMq+fbh08JTF32XRxKCN8ohpOLqQAt8ERGV637M4mbUphxhFVklEo0IOW5DoUqZnQMbszfz/7fwfpxP/vwu+q/q/GVeLxZGsF8UwHjtWVELuCB+P46Zareu82BzrRblZnTZN15SboR3KSf9nf/1LJkIQ2iOayrxAIlgLx2IoYlwxp6h2QkHND2kvMI3POwEpJHjI1Qx+SD6g/we/mv976f+Z/H/ug+v+37/QDuT/Z/5/PbL2stzPu8N2x2Wez1dlyVva1pftuTrM2+Mpn61GtihouahpwebyAbcBP2U/kAwYWoR6rgiwfaBgEOnSMOOFVMxq44M3Cuq+UFY7hVGALzGXwNq0xzZ9+fH+f0RO/X93wWes/1ff+wZRL0/ilBeH2X7VH5tG1n1RnArezg+HarO5tIMcNkUtdkKUY3k57h+x5f8rPGV//nUmcXrjk1yny1nGtBECRJpiglJlucNSC4yDCCjqwIH0JzcgpCE3+Bg89jf3/0z1/3+G1/EvviYAv8wPPCrJIMaNdUxB4dfcOJY6ylC6YCYSeAHSnlpMsPZEMqrg0+WlDsl4jjjybvlPr04DzPu64edSnop+Q8ZDQU/H/XEQm01LFsW42Ao2dLt1L4uxpiueb6suf8T6b36TYY+pYwbOBanonJSWKWACaf2PZ9YjS5WPIiLga0jiIJUyEcNfTdoJwPDt+79fvf8z9Nz/I6f3/7vgM9b/qyO/u8vQHniVs6VsS76d0Wqs6H4+7M9HLo/78cK6VTXK8XLKN3RT5Ll4+AXgT5n0GaeEECG08gITga3hHsH/rPc0akqUUZpLpLkDBQDSX4PAS7eDqSeQaYr4R+7/Fejl/X+q//fBJ4x/qa/y/34vejGc+lVFmq5I2z7nq+151YlhzYWQcn0a6YqmWYBybBmVi0cb93mDp+yPNrM6YBU9MDTNI2OEMCD6UiJK0hoGBgo/AtGnOBAMzM0EQZkLQO+SjYuM5vb5nx/7fyinL/p/iv+74NPP/181A5zm/78FT5n/e0a5DIJAjCpjPXaYQv03IVoR08o2OEI4Vc9AASjnZTAmME51MgAgTEKq+Mj6/+L/QyHpTPF/D3zC+j/5f34gnrK/hCyCjtdQ2r0lBoIaiL6nVjvj4ZvBQojDaULYyzQC4EEBeA+CwDnGOXFQ/29//yev5n++9P9M9/93wffk/183tO0OJamKelV2UvD+uLywVbEam7E8NCOXl/o4I2tJyOl47nKWP7z9R5r/DxmlIUCMR8q59ZKkVb/eBCKC0Yoa4bVGUVgPpECZ4LkNQZJoiEEqYqrVzf6/r/w/vsz/wT9iiv974Lvw/7jaATj5f/wnPMe/gPBnyHlNQYoFRLlIK9uRg/gGdW8pqDU4UBE4yDrI68jFCGfoTEjuAErdrP/R6/lf+ez/yyf+fxd8Qv6vrr74TfN/78Zz/EcliTGeWWYh9hjSWEeUWvwij4Yj5IRIrv88IoS9pyATUOA6kCCN1NTcvv/7VfzT5/gneOr/vQs+Yfz/jAA4bbvjeZBDfj5vL2w9L5enlu93u8N83C66fjjP1n1bHFdDNxdsI5gYp/i3f8iUwhDORimJlUFIhUiJ8k7ZtAMwpFmgFKPpTYCKKK0hnFhPmNVA2pzxH6n/v/j/s0n/3wffk/6n9abghzw/CVosztvFYcPnVb+j+WEv2l1eiXzIgePTum44b6q6uDzijf/XeMp+iFm0gjumJIg2B4KfEx8sZgQxrV1EisMROg7fBvXm4YsIWu5Z0hGrrXXx5v2/b+b/GUaT/r8Lfrr/92fk/zet+v3/mf7rx/bcDXJWDrlk9XLd9+1hoM1QVmN+Iu2sadaHeTvMuqq45LtVVVSPSAaeMvZDJjTUeRwUg8qPuLZYGsak4YwwrXhaB4w14c5Kp3DALnLpNbOOMR0i1oJ/ZP8/er7/w2za/3UXfEb+P+3/+jg8Zf/4a5ZCXjjukgOwlwExmtqBPVUEo+CRQyzNBugYUgsgItoZC6eJODZw6pp/pP8nxS/9v3za/3UXfML4F1f7/2R73l02G3mQYlXkc07PdV+e+628XAQZRL5vTudxOQ7d4tBUQ1csD7sp/iH+JQvYY4g9LpKzD5OSMOKjwYY6HDkWDAidjx4xzykkAUm4kmmrmyPCWX3z/B+WP+p/Sqb4vyNexf/zvM942/RPWu0lIiM2KqeTpwTkA22jkBFbRZBmiCD4DSCNSBkVsQhWcRQEZ04pEJTvzQXsKhcYq4odT3NZUHpi53zotkvZ1M1+s19tNl1+WtTngvWCS7Yqx26WV2fygPQ/3f/JTADxV9YEp0l0JHpDnFPeSKSQsoQ5AmEuo7TMKAm5WwjrkbagFCLllNKb/b9ezf99ef9naLr/vwuuz/+/9f/5tgxw7wuA625gw7yt+66eH06b7Wm34HK27jg/lutDs1tu6XKXr6oZKfrNjHd1uYDa8+hsYMKECRMmTJgwYcKECd8z/gV8rwxsABgVAA=="
_autotune_seeded = autotune_seed(_AUTOTUNE_SEED_B64)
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
# FFN_HIDDEN unset (0): build_gpt takes the largest hidden size under the cap for the other settings.
EMBED_RANK = int(os.environ.get("EMBED_RANK", 256))
RESID_DIM = int(os.environ.get("RESID_DIM", 512))
FFN_HIDDEN = int(os.environ.get("FFN_HIDDEN", 0))
# LAST_FFN=h: the last stage's (model_dim wide) blocks' FFN hidden size; 0 = FFN_HIDDEN like the others. Blocks 0..6
# then fill the cap alone.
LAST_FFN = int(os.environ.get("LAST_FFN", 0))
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
# LAST_BLOCKS=n: the last stage owns n distinct model_dim-wide blocks (LAST_FFN wide) and its LOOP passes cycle
# through them (pass i runs block i % n), paid for out of blocks 0..6's FFN by build_gpt.
LAST_BLOCKS = int(os.environ.get("LAST_BLOCKS", 1))
assert 1 <= LAST_BLOCKS <= LOOP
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

# FP8 matmuls (Hopper), after modded-nanogpt's FP8 head (2025-01-13), with dynamic per-tensor scales (amax): the
# loss here is a sum over tokens, so the gradient scale differs from the speedrun's mean loss. x (M, K) @ w (N, K)^T,
# K and N multiples of 16 (callers pad). Forward e4m3 x e4m3 (fast accumulation), backward e5m2 grads.
# FP8_HEAD: the LM head; FP8_MLP: both MLP matmuls (hidden padded to a multiple of 16); FP8_ATTN: q/k/v/proj.
FP8_HEAD = os.environ.get("FP8_HEAD", "0") == "1"
FP8_MLP = os.environ.get("FP8_MLP", "0") == "1"
FP8_ATTN = os.environ.get("FP8_ATTN", "0") == "1"
_E4M3, _E5M2 = 448.0, 57344.0

@torch.compile(dynamic=False)
def _fp8_fwd(x: Tensor, w: Tensor):
    xs = _E4M3 / x.abs().amax().float().clamp_min(1e-30)
    ws = _E4M3 / w.abs().amax().float().clamp_min(1e-30)
    x8 = (x.float() * xs).to(torch.float8_e4m3fn)
    w8 = (w.float() * ws).to(torch.float8_e4m3fn)
    xi, wi = xs.reciprocal(), ws.reciprocal()
    out = torch._scaled_mm(x8, w8.t(), scale_a=xi, scale_b=wi, out_dtype=torch.bfloat16, use_fast_accum=True)
    return out, x8, w8, xi, wi

@torch.compile(dynamic=False)
def _fp8_bwd(g: Tensor, x8: Tensor, w8: Tensor, xi: Tensor, wi: Tensor):
    gs = _E5M2 / g.abs().amax().float().clamp_min(1e-30)
    g8 = (g.float() * gs).to(torch.float8_e5m2)
    gi = gs.reciprocal()
    grad_x = torch._scaled_mm(g8, w8.t().contiguous().t(), scale_a=gi, scale_b=wi, out_dtype=torch.bfloat16)
    grad_w = torch._scaled_mm(x8.t().contiguous(), g8.t().contiguous().t(), scale_a=xi, scale_b=gi,
                              out_dtype=torch.float32).t().contiguous()
    return grad_x, grad_w

@torch.library.custom_op("cpfp8::mm", mutates_args=())
def _fp8_mm_op(x: Tensor, w: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return _fp8_fwd(x, w)

@_fp8_mm_op.register_fake
def _(x, w):
    s = x.new_empty((), dtype=torch.float32)
    return (x.new_empty(x.size(0), w.size(0), dtype=torch.bfloat16), x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            w.new_empty(w.shape, dtype=torch.float8_e4m3fn), s, s.clone())

@torch.library.custom_op("cpfp8::mm_bwd", mutates_args=())
def _fp8_mm_bwd_op(g: Tensor, x8: Tensor, w8: Tensor, xi: Tensor, wi: Tensor) -> tuple[Tensor, Tensor]:
    return _fp8_bwd(g.contiguous(), x8, w8, xi, wi)

@_fp8_mm_bwd_op.register_fake
def _(g, x8, w8, xi, wi):
    return g.new_empty(x8.shape, dtype=torch.bfloat16), g.new_empty(w8.shape, dtype=torch.float32)

def _fp8_setup(ctx, inputs, output):
    x, w = inputs
    _, x8, w8, xi, wi = output
    ctx.save_for_backward(x8, w8, xi, wi)
    ctx.x_dtype, ctx.w_dtype = x.dtype, w.dtype
    ctx.set_materialize_grads(False)

def _fp8_backward(ctx, g, *_):
    x8, w8, xi, wi = ctx.saved_tensors
    grad_x, grad_w = torch.ops.cpfp8.mm_bwd(g, x8, w8, xi, wi)
    return grad_x.to(ctx.x_dtype), grad_w.to(ctx.w_dtype)

_fp8_mm_op.register_autograd(_fp8_backward, setup_context=_fp8_setup)

def fp8_matmul(x: Tensor, w: Tensor) -> Tensor:
    """x (..., K) @ w (N, K)^T in FP8, bf16 out; K and N multiples of 16."""
    out = torch.ops.cpfp8.mm(x.reshape(-1, x.size(-1)).contiguous(), w.contiguous())[0]
    return out.view(*x.shape[:-1], w.size(0))

def fp8_linear(x: Tensor, lin: nn.Linear) -> Tensor:
    return fp8_matmul(x, lin.weight) + lin.bias.type_as(x)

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
        lin = (lambda t, m: fp8_linear(t, m)) if FP8_ATTN and torch.is_grad_enabled() else (lambda t, m: m(t))
        q = lin(x, self.q).view(B, T, self.num_heads, self.head_dim)
        k = lin(x, self.k).view(B, T, self.num_heads, self.head_dim)
        v = lin(x, self.v).view(B, T, self.num_heads, self.head_dim)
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
        y = lin(y, self.proj)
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
        if FP8_MLP and torch.is_grad_enabled():   # hidden padded to a multiple of 16 (zero rows, zero bias)
            pad = (-self.fc.weight.size(0)) % 16
            h = fp8_matmul(x, F.pad(self.fc.weight, (0, 0, 0, pad))) + F.pad(self.fc.bias, (0, pad)).type_as(x)
            h = h.relu().square()
            return fp8_matmul(h, F.pad(self.proj.weight, (0, pad))) + self.proj.bias.type_as(x)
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
        self.blocks = nn.ModuleList([Block(width(i), LAST_FFN if LAST_FFN and i == num_layers - 1 else ffn_hidden, layer=i)
                                     for i in range(num_layers)])
        if LAST_BLOCKS > 1:   # the last stage's other blocks
            self.last_extra = nn.ModuleList([Block(model_dim, LAST_FFN or ffn_hidden, layer=num_layers - 1)
                                             for _ in range(LAST_BLOCKS - 1)])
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
    """The GPT, with FFN_HIDDEN cut by the fewest units that bring ARCH_* parameters under the cap (FFN_HIDDEN unset:
    the largest hidden size under it)."""
    global FFN_HIDDEN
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
    if not FFN_HIDDEN:   # the parameter count is linear in the hidden size
        FFN_HIDDEN = 1 + (PARAM_CAP - count(1)) // (count(2) - count(1))
        print0(f"FFN_HIDDEN {FFN_HIDDEN}: the largest under the cap" + (f" (last stage {LAST_BLOCKS} x {LAST_FFN})"
               if LAST_FFN else ""), console=True)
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

COMP_LEN = int(os.environ.get("COMP_LEN", 78))
GENERAL_ALPHA = float(os.environ.get("GENERAL_ALPHA", 0.9))   # 1.0: no per-token top-K (TOPK = CNS_WORDS = 0)
NORM_KEEP = os.environ.get("NORM_KEEP", "1") == "1"

def _cns_words(h: int, k: int) -> int:
    return 0 if k == 0 else ((math.comb(h, k) - 1).bit_length() + 15) // 16

GENERAL_R = int(COMP_LEN * GENERAL_ALPHA)
TOPK = max(k for k in range(COMP_LEN - GENERAL_R + 1)
           if k + _cns_words(RESID_DIM - GENERAL_R, k) <= COMP_LEN - GENERAL_R)
CNS_H = RESID_DIM - GENERAL_R   # the per-token top-K's index space: the non-general columns
CNS_WORDS = _cns_words(CNS_H, TOPK)
assert TOPK >= 1 or GENERAL_ALPHA == 1.0, \
    f"COMP_LEN {COMP_LEN} at GENERAL_ALPHA {GENERAL_ALPHA} leaves no top-K value (only GENERAL_ALPHA 1.0 runs without one)"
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
    if CNS_WORDS == 0:   # GENERAL_ALPHA 1: no top-K, no words
        return torch.zeros(*idx.shape[:-1], 0, dtype=torch.int16, device=idx.device)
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
    if TOPK == 0:   # GENERAL_ALPHA 1: no indices (and no words to divide by)
        return torch.zeros(*words.shape[:-1], 0, dtype=torch.int64, device=words.device)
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
    WC.EC_BYTES_B = [float(os.environ.get("EC_BYTES", 35))] * 7       # forward: ~2.9 bits per value at COMP_LEN 78
    WC.BWD_EC_BYTES_B = [float(os.environ.get("BWD_EC_BYTES", 21))] * 7   # gradient: ~2.2 bits per value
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

    WC.META_INF = False   # inside torch's metadata inference (see the stage below): sends leave every codec alone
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
    never rebuild the forward codec nor go into the id tables, and leave its rate control as it was: the sender's
    call count and step are saved at the first val send and restored at the next training send, so where the
    validation cut falls (AsyncPP._adapt_cuts, from measured waits) does not change the training sends' codes."""
    if WC.training and not flag:
        WC.val_saved = {k: tk_tx.get(k) for k in ("calls", "step")}
    elif not WC.training and flag and getattr(WC, "val_saved", None) is not None:
        for k, v in WC.val_saved.items():
            if v is None:
                tk_tx.pop(k, None)
            else:
                tk_tx[k] = v
        WC.val_saved = None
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
    if WC.META_INF:   # torch's metadata inference: a send that never goes on the wire; code nothing, change no state
        return torch.zeros(wire_payload_numel(t), dtype=torch.bfloat16, device=t.device), 2 * WC.EC_HEAD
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
    if WC.META_INF:   # torch's backward metadata inference: never sent, code nothing
        return torch.zeros(wire_payload_numel(t), dtype=torch.bfloat16, device=t.device), 2 * WC.BWD_EC_HEAD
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
# PP_SEL_KEEP "k0,...,k7": selective recompute. A recomputing stage keeps the activations of its last k loop
# passes (recomputes only the first LOOP - k in the backward). Those passes run on per-forward copies of the block's
# weights (matrices cast to bf16 as the block itself does, the rest cloned), so their saved graph holds that
# forward's weights and never the live params the optimizer and the async weight stash edit in place.
PP_SEL_KEEP = [int(v) for v in os.environ.get("PP_SEL_KEEP", "").split(",") if v.strip()]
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
        self.sel_keep = (PP_SEL_KEEP[stage_index] if PP_SEL_KEEP and self.recompute == 1 and not self.is_last
                         and not self.is_first else 0)
        assert not self.sel_keep or (0 < self.sel_keep <= LOOP and not ARCH_LOOP_INJECT and not PP_CHUNK
                                     and self.widen is None), "PP_SEL_KEEP: inner stages, no nanobatches"
        self._ck_fn = self._sv_fn = None
        self.extra = gpt.last_extra if self.is_last and LAST_BLOCKS > 1 else None   # registered last: same draws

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
            if FP8_HEAD and torch.is_grad_enabled():
                logits = fp8_linear(self.norm2(x), self.proj).float()
            else:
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

    def _passes(self, x: Tensor, n: int):
        for _ in range(n):
            x = self.block(x)
        return x

    def _pass_on(self, w, x: Tensor):
        return torch.func.functional_call(self.block, w, (x,))

    def _sel_body(self, x: Tensor, tokens: Tensor):
        """_body of an inner stage with PP_SEL_KEEP: the first LOOP - sel_keep passes checkpointed (recomputed
        on the live / stashed weights), the last sel_keep passes saved, on this forward's weight copies."""
        if self._ck_fn is None:
            self._ck_fn = torch.compile(self._passes, dynamic=False)
            self._sv_fn = torch.compile(self._pass_on, dynamic=False)
        e = None
        if self.reembed is not None:
            e = self.reembed(tokens).type_as(x)
            x = x + e
        n_ck = LOOP - self.sel_keep
        if n_ck:
            x = checkpoint(self._ck_fn, x, n_ck, use_reentrant=False)
        w = {n: (p.to(COMPUTE_DTYPE) if p.ndim == 2 and p.dtype == torch.float32 else p.clone())
             for n, p in self.block.named_parameters()}
        for _ in range(self.sel_keep):
            x = self._sv_fn(w, x)
        if e is not None and REEMB_LOCAL:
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
            block = self.extra[i % LAST_BLOCKS - 1] if self.extra is not None and i % LAST_BLOCKS else self.block
            if LOOP_CKPT and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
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
        elif self.sel_keep:
            x = self._sel_body(x, tokens)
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
print0(f"autotune seed: {_autotune_seeded} files written into the inductor cache (rank 0)")
print0("="*100)


########################################
#   Init & optim, shared by pp and ddp #
########################################
# One definition for both modes, so an experiment that edits hyperparameters here moves
# the pipeline run and its DDP twin together.

# Fewer steps reduce T as long as the run still reaches 3.276
TRAIN_STEPS = int(os.environ.get("TRAIN_STEPS", 9500))
# LR schedule horizon: set_hparams sees step / LR_HORIZON (default TRAIN_STEPS = the schedule ends with the run)
LR_HORIZON = int(os.environ.get("LR_HORIZON", TRAIN_STEPS))
assert LR_HORIZON >= TRAIN_STEPS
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
        for b in (stage_mod.block, *(stage_mod.extra or ())):
            mimetic_vo_init(b.attn, gen)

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
# learning rates: MATRIX_LR (if set) replaces OPT_KW's lr; the AdamW / NAdam groups: input embedding, LM head, 1D params
MATRIX_LR = os.environ.get("MATRIX_LR")
EMBED_LR = float(os.environ.get("EMBED_LR", 0.525))
HEAD_LR = float(os.environ.get("HEAD_LR", 0.003))
SCALAR_LR = float(os.environ.get("SCALAR_LR", 0.01125))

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


def _block_spans(n: int, b: int):
    """Contiguous spans of near-equal size <= b covering range(n); None if one block (n <= b or b off)."""
    if not b or n <= b:
        return None
    nb = -(-n // b)
    base, extra = divmod(n, nb)
    spans, s = [], 0
    for i in range(nb):
        e = s + base + (i < extra)
        spans.append((s, e))
        s = e
    return spans


def _rot_rows(x: Tensor, q, spans, inv: bool) -> Tensor:
    """Q^T x (inv: Q x), Q block-diagonal over the row spans when spans is set (q is then a list)."""
    if spans is None:
        return q @ x if inv else q.T @ x
    return torch.cat([(qi @ x[s:e]) if inv else (qi.T @ x[s:e]) for qi, (s, e) in zip(q, spans)], 0)


def _rot_cols(x: Tensor, q, spans, inv: bool) -> Tensor:
    """x Q (inv: x Q^T), Q block-diagonal over the column spans when spans is set (q is then a list)."""
    if spans is None:
        return x @ q.T if inv else x @ q
    return torch.cat([(x[:, s:e] @ qi.T) if inv else (x[:, s:e] @ qi) for qi, (s, e) in zip(q, spans)], 1)


class SoapMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0.0, mu=0.95, beta2=0.90, precondition_frequency=1,
                 denom_power=0.5, eps=1e-8, shard=False, defer_refresh=False, refresh_lag=0, block=0, side_sms=0, cpu_qr=0, cpu_threads=3,
                 **rule_kw):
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
        # refresh_lag k >= 1 (deferred only): each matrix refreshes its basis every k steps (staggered by its
        # index) and the new basis is first used k steps after its refresh was queued; gg still updates every
        # step on the side stream. 0: the original path (refresh every precondition_frequency, due next step).
        self.refresh_lag = refresh_lag if defer_refresh else 0
        self._lag_of = {}   # param -> its own lag (SOAP_LAG per stage on the twin, which holds all eight stages)
        # block b > 0: a side longer than b gets a block-diagonal basis (near-equal contiguous blocks <= b),
        # each block its own gg / Q / refresh; lag path only
        self.block = block
        assert not block or self.refresh_lag, "block-diagonal SOAP needs the lag path (SOAP_LAG)"
        # side_sms > 0: the refresh's side stream lives in a green context of that many SMs (the pipeline keeps the rest)
        # cpu_qr n > 0: a basis side longer than n runs its QR on the host (cpu_threads threads, its own thread),
        # the power iteration stays on the GPU; lag path only
        self.side_sms, self.cpu_qr, self.cpu_threads = side_sms, cpu_qr, cpu_threads
        assert not (side_sms or cpu_qr) or self.refresh_lag, "side_sms / cpu_qr need the lag path (SOAP_LAG)"
        self._t = 0                 # optimizer steps taken
        self._inflight = {}         # lag path: param -> result dict of its queued refresh
        self._jobs = None
        self._win = collections.deque()      # per step: (host wait s, [(need event, end event)])
        self._batches = collections.deque()  # (start, end) events of each step's side-stream work, in order
        self._acc = [0, 0.0, 0.0, 0.0, 0.0]  # steps, side busy ms, stall ms, worst stall ms, host s
        self._last_end = None

    def _init_state(self, p, state):
        state["momentum"] = torch.zeros_like(p)
        rows, cols = p.shape
        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
        for side, n in (("row", rows), ("col", cols)):
            spans = _block_spans(n, getattr(self, "block", 0))
            state[f"bl_{side}"] = spans
            state[f"{side}_gg"] = ([p.new_zeros(e - s, e - s, dtype=torch.float32) for s, e in spans] if spans
                                   else p.new_zeros(n, n, dtype=torch.float32))
        state["q_row"] = state["q_col"] = None
        state["soap_step"] = 0

    @staticmethod
    def _precondition(u: Tensor, state, beta2, denom_power, eps) -> Tensor:
        if state["soap_step"] == 0:   # no basis yet: the first step is plain Muon
            return u
        q_row, q_col = state["q_row"], state["q_col"]
        uf = u.float()
        blr, blc = state.get("bl_row"), state.get("bl_col")
        if blr is None and blc is None:
            proj = q_row.T @ uf @ q_col
        else:
            proj = _rot_cols(_rot_rows(uf, q_row, blr, False), q_col, blc, False)
        state["exp_avg_sq"].mul_(beta2).add_(proj.square(), alpha=1 - beta2)
        scaled = proj / state["exp_avg_sq"].clamp_min(eps * eps).pow(denom_power)
        if blr is None and blc is None:
            precond = q_row @ scaled @ q_col.T
        else:
            precond = _rot_cols(_rot_rows(scaled, q_row, blr, True), q_col, blc, True)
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
        if self.refresh_lag:
            return self._step_lag()
        self._t += 1
        host, waits, batch = 0.0, [], None
        if self._pending is not None:   # last step's refreshes must land before this step reads Q / exp_avg_sq
            t0 = time.perf_counter()
            self._pending.join()
            host = time.perf_counter() - t0
            if self._error is not None:
                raise self._error
            self.refresh_ready = self._side.query()   # True: the refresh finished before it was needed
            need = torch.cuda.Event(enable_timing=True)
            need.record()
            torch.cuda.current_stream().wait_stream(self._side)
            if self._last_end is not None:
                waits.append((need, self._last_end))
            self._last_end = None
            self._pending = None
        self._win.append((host, waits))
        self._report()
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
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for args in deferred:
                    self._update_preconditioner(*args)
                end.record()
                self._batches.append((start, end))
                self._last_end = end
        except BaseException as e:   # re-raised on the training thread at the next step
            self._error = e

    def _report(self, every=10):
        """Every `every` steps, one line per rank: the side stream's refresh work per step, the GPU stall where the
        training stream waited for a refresh (its wait recorded before the refresh had ended), the host wait."""
        # no synchronize: only events that have completed are read, the rest wait for a later report
        a = self._acc
        while self._batches and self._batches[0][1].query():
            start, end = self._batches.popleft()
            a[1] += start.elapsed_time(end)
        while self._win and all(e.query() for need, end in self._win[0][1] for e in (need, end)):
            h, waits = self._win.popleft()
            s = max([0.0] + [need.elapsed_time(end) for need, end in waits])
            a[0] += 1; a[2] += s; a[3] = max(a[3], s); a[4] += h
        if self._t % every or not a[0]:
            return
        n = a[0]
        print(f"REFRESH rank {int(os.environ.get('RANK', 0))} step {self._t} lag {self.refresh_lag}: "
              f"side busy {a[1] / n:.1f} ms/step, gpu stall {a[2] / n:.1f} ms/step (max {a[3]:.1f}), "
              f"host wait {1e3 * a[4] / n:.1f} ms/step over {n} steps, "
              f"mem peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        self._acc = [0, 0.0, 0.0, 0.0, 0.0]

    # ---- lag path ----
    @torch.no_grad()
    def _step_lag(self):
        self._t += 1
        t = self._t
        if self._jobs is None:
            import queue
            if self.side_sms:
                # keep the context: its streams die with it
                self._gctx = torch.cuda.green_contexts.GreenContext(num_sms=self.side_sms)
                self._side = self._gctx.Stream()
            else:
                self._side = torch.cuda.Stream()
            if self.cpu_qr:
                import concurrent.futures
                self._side2 = torch.cuda.Stream()
                self._cpu_pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, initializer=torch.set_num_threads, initargs=(self.cpu_threads,))
            self._jobs = queue.Queue()
            threading.Thread(target=self._lag_worker, args=(torch.cuda.current_device(),), daemon=True).start()
        host, waits = 0.0, []
        for p, r in list(self._inflight.items()):   # land the refreshes due now
            if r["due"] > t:
                continue
            t0 = time.perf_counter()
            r["done"].wait()
            host += time.perf_counter() - t0
            if self._error is not None:
                raise self._error
            need = torch.cuda.Event(enable_timing=True)
            need.record()
            torch.cuda.current_stream().wait_event(r["end"])
            waits.append((need, r["end"]))
            state = self.state[p]
            for q_key, o_key, dim in (("q_row", "o_row", 0), ("q_col", "o_col", 1)):
                state[q_key] = r[q_key]
                if r.get(o_key) is not None:
                    state["exp_avg_sq"] = state["exp_avg_sq"].index_select(dim, r[o_key])
            del self._inflight[p]
        self._win.append((host, waits))
        self._report()
        jobs = []
        for group in self.param_groups:
            lr, wd, mu = group["lr"], group["weight_decay"], group["mu"]
            for i, p in enumerate(group["params"]):
                # refresh every `period` steps (lag x precondition_frequency); matrix i starts at an offset that
                # spreads the matrices evenly over the period (period <= #matrices: offset i, as before)
                k = self._lag_of.get(p, self.refresh_lag)
                period = k * group["precondition_frequency"]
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
                first = state["soap_step"] == 0
                refresh = (not first and p not in self._inflight
                           and (state["soap_step"] + i * max(1, period // len(group["params"]))) % period == 0)
                job = dict(g=g, state=state, beta2=group["beta2"], first=first, refresh=refresh,
                           q_row=state["q_row"], q_col=state["q_col"])
                for x in (g, state["q_row"], state["q_col"]):
                    for y in (x if isinstance(x, list) else [x]):
                        if y is not None:
                            y.record_stream(self._side)
                if first or refresh:
                    job["result"] = r = dict(due=t + (1 if first else k), done=threading.Event())
                    self._inflight[p] = r
                jobs.append(job)
                state["soap_step"] += 1
        self._side.wait_stream(torch.cuda.current_stream())
        if self.refresh_gate is not None:
            self.refresh_gate.clear()
        self._jobs.put((t, jobs))

    @torch.no_grad()
    def _lag_worker(self, device):
        while True:
            t, jobs = self._jobs.get()
            try:
                if self.refresh_gate is not None:
                    self.refresh_gate.wait(timeout=60)
                with torch.cuda.device(device), torch.cuda.stream(self._side):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for job in jobs:
                        self._lag_update(job)
                    end.record()
                    self._batches.append((start, end))
            except BaseException as e:   # re-raised on the training thread when a result is due
                self._error = e
                for job in jobs:
                    if "result" in job:
                        job["result"]["done"].set()

    @torch.no_grad()
    def _cpu_qr_task(self, r, tasks, gpu_done, device):
        try:
            with torch.cuda.device(device), torch.cuda.stream(self._side2):
                self._side2.wait_event(gpu_done)
                for q_key, a in tasks:
                    r[q_key] = torch.linalg.qr(a)[0].to(device)
                r["end"] = torch.cuda.Event(enable_timing=True)
                r["end"].record()
        except BaseException as e:
            self._error = e
        r["done"].set()

    def _lag_update(self, job):
        gf, state, beta2 = job["g"].float(), job["state"], job["beta2"]
        r = job.get("result")
        cpu_tasks = []
        for side, gg_key, q_key, o_key in (("row", "row_gg", "q_row", "o_row"), ("col", "col_gg", "q_col", "o_col")):
            spans = state[f"bl_{side}"]
            ggs = state[gg_key] if spans else [state[gg_key]]
            qs = (job[q_key] if spans else [job[q_key]]) if job["refresh"] else None
            new_q, orders = [], []
            for i, (s, e) in enumerate(spans or [(0, gf.size(0 if side == "row" else 1))]):
                gb = (gf[s:e] if side == "row" else gf[:, s:e]) if spans else gf
                gg = ggs[i]
                gg.lerp_(gb @ gb.T if side == "row" else gb.T @ gb, 1 - beta2)
                if job["first"]:
                    new_q.append(_eigenbasis(gg))
                elif job["refresh"]:
                    q = qs[i]
                    gq = gg @ q
                    order = torch.argsort((q * gq).sum(0), descending=True)
                    if self.cpu_qr and spans is None and gg.size(0) > self.cpu_qr:
                        cpu_tasks.append((q_key, gq[:, order].to("cpu")))   # waits for this stream's work so far
                        new_q.append(None)
                    else:
                        new_q.append(torch.linalg.qr(gq[:, order])[0])
                    orders.append(order + s)
            if job["first"] or job["refresh"]:
                r[q_key] = new_q if spans else new_q[0]
            if job["refresh"]:
                r[o_key] = torch.cat(orders) if spans else orders[0]
        if cpu_tasks:
            gpu_done = torch.cuda.Event()
            gpu_done.record()
            self._cpu_pool.submit(self._cpu_qr_task, r, cpu_tasks, gpu_done, torch.cuda.current_device())
            return
        if r is not None:
            r["end"] = torch.cuda.Event(enable_timing=True)
            r["end"].record()
            r["done"].set()


def build_matrix_optimizer(params):
    shard = PARALLEL == "ddp"   # every twin rank holds every param: split the work
    assert OPTIM == "soap_muon", "this file carries SOAP-Muon only"
    # defer_refresh (same bits, see SoapMuon): on in the pipeline, where it hides the basis refresh behind the
    # next pass; the DDP twin is a loss run and has no pass to hide it in
    kw = dict(lr=0.02, weight_decay=0.05, mu=0.95, beta2=0.90, precondition_frequency=1,
              defer_refresh=PARALLEL == "pp")
    kw.update(OPT_KW)
    if MATRIX_LR:
        kw["lr"] = float(MATRIX_LR)
    lag = os.environ.get("SOAP_LAG", "")
    ks = [int(x) for x in lag.split(",")] if lag else []
    if ks:
        # the lag path (SOAP_LAG / SOAP_BLOCK) also runs on the twin: its refresh queues on a side stream as on the
        # pipeline, so a basis lands as many steps late as there (same math; nothing to hide behind on the twin)
        kw["defer_refresh"] = True
        kw["refresh_lag"] = ks[int(os.environ.get("RANK", 0)) % len(ks)] if len(ks) > 1 else ks[0]
    if os.environ.get("SOAP_BLOCK"):
        kw["block"] = int(os.environ["SOAP_BLOCK"])
    for env, key in (("SOAP_SIDE_SMS", "side_sms"), ("SOAP_CPU_QR", "cpu_qr"), ("SOAP_CPU_THREADS", "cpu_threads")):
        if os.environ.get(env):
            kw[key] = int(os.environ[env])
    if os.environ.get("SOAP_TF32") == "1":   # TF32 for every fp32 matmul: the power iteration, also the rotation
        torch.backends.cuda.matmul.allow_tf32 = True
    print0(f"matrix optimizer: {OPTIM} {kw} shard={shard}", console=True)
    opt = SoapMuon(params, shard=shard, **kw)
    if len(ks) > 1:   # SOAP_LAG per stage: each matrix takes its stage's lag (the twin holds all eight stages)
        opt._lag_of = {p: ks[p._soap_stage % len(ks)] for p in params}
    return opt


def build_optimizers(stage_mods):
    """Stage-conditional groups; the DDP twin passes all eight stages, a pipeline rank its own."""
    adamw_groups, muon_params = [], []
    for i_stage, stage_mod in enumerate(stage_mods):
        stage_index = i_stage if len(stage_mods) > 1 else int(os.environ.get("RANK", 0))
        n_before = len(muon_params)
        if stage_mod.is_first:
            adamw_groups.append(dict(params=[stage_mod.embed.weight], lr=EMBED_LR))
        if stage_mod.is_last:
            adamw_groups.append(dict(params=[stage_mod.proj.weight], lr=HEAD_LR))
        adamw_groups.append(dict(params=[p for p in stage_mod.parameters()
                                         if p.ndim < 2 and not hasattr(p, "_arch_opt")], lr=SCALAR_LR))
        muon_params += [p for b in (stage_mod.block, *(stage_mod.extra or ())) for p in b.parameters()
                        if p.ndim >= 2 and not hasattr(p, "_arch_opt")]
        if stage_mod.is_first:   # the EMBED_RANK -> RESID_DIM lift is a matrix like the blocks'
            muon_params.append(stage_mod.lift.weight)
        if stage_mod.widen is not None:   # so is the last stage's RESID_DIM -> MODEL_DIM widen
            muon_params.append(stage_mod.widen.weight)
        for p in muon_params[n_before:]:   # for SOAP_LAG per stage
            p._soap_stage = stage_index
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
    if policy.startswith("gap") and policy[3:].isdigit():
        return [1 + int(policy[3:]) * (P - 1 - s) for s in range(P)]
    # explicit list 'a,b,...' (e.g. async-16,13,11,9,7,5,3,1), checked as the schedule's warmups() does
    assert all(x.isdigit() for x in policy.split(",")), f"the twin emulates async, async-gap<N>, async-a,b,..., not {kind!r}"
    w = [int(x) for x in policy.split(",")]
    assert len(w) == P and w[-1] >= 1 and all(a > b for a, b in zip(w, w[1:])), f"bad warmup list {w} for {P} stages"
    return w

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
        set_hparams(step, optimizer1, optimizer2, LR_HORIZON)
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
# torch's metadata inference (stage_in / stage_out None) runs the stage's forward and backward through the wire codecs
# at setup and when training starts; none of it is sent. Mark it so the codecs code nothing and change no state.
def _no_wire_state(fn):
    def run(*args, **kwargs):
        WC.META_INF = True
        try:
            return fn(*args, **kwargs)
        finally:
            WC.META_INF = False
    return run
for _name in ("_forward_metadata_inference", "_backward_metadata_inference"):
    setattr(stage, _name, _no_wire_state(getattr(stage, _name)))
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
PROF_STEP = int(os.environ.get("PROF_STEP", 0))   # >0: profile the kernels of PROF_N steps from here
PROF_N = int(os.environ.get("PROF_N", 2))
PROF_RANKS = [int(x) for x in os.environ.get("PROF_RANKS", "1,7").split(",")]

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
        set_hparams(k, optimizer1, optimizer2, LR_HORIZON)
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
            tail_ema.sweep(step, train_steps, pp_val_loss_mean)   # loss run: the other lambdas (0 = raw), clock stopped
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
        if PROF_STEP and step == PROF_STEP and rank in PROF_RANKS:   # kernel time breakdown of PROF_N steps
            _prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU],
                                           record_shapes=os.environ.get("PROF_SHAPES") == "1")
            _prof.__enter__()
        with torch.cuda.stream(pp_stream):   # None: the current stream
            schedule.train_step(step, train_loader)
        if PROF_STEP and step == PROF_STEP + PROF_N - 1 and rank in PROF_RANKS:
            torch.cuda.synchronize()
            _prof.__exit__(None, None, None)
            with open(os.path.join(os.environ.get("PROF_DIR", "."), f"prof_r{rank}.txt"), "w") as _f:
                _f.write(_prof.key_averages(group_by_input_shape=os.environ.get("PROF_SHAPES") == "1").table(
                    sort_by="self_device_time_total", row_limit=80, max_name_column_width=110, max_shapes_column_width=120))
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
