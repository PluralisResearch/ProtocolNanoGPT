# Protocol NanoGPT

Speedrunning Pipeline Parallel Training over Low-Bandwidth Links

Live board with the record-progression plot: [pluralis.ai/protocol-nanogpt](https://pluralis.ai/protocol-nanogpt/#leaderboard).

![Eight GPUs connected across a world map by WAN links, simulated on a single 8 × H100 instance with 200 Mb/s bandwidth and 50 ms latency per stage boundary.](assets/protocol_nanogpt_2.png)

## Communication is the bottleneck to open-source AI.

The properties that define open-source: the ability for anyone to participate, innovate, and build on others' work, do not exist at the foundation model layer. Pluralis Research is developing Protocol Learning to change that through low-bandwidth, heterogeneous multi-party, model parallel training and inference. It means someone with nothing but a credible idea can attract enough compute to train at frontier scale, create a useful model, and, alongside training contributors, make money by doing so.

Why hasn’t it been implemented yet? **When devices communicate only via internet connections, training is bottlenecked by communication and slows to a crawl. The core thesis of Pluralis is that this is solvable.** [ [Read more about Protocol Learning →](https://pluralis.ai/blog/a-third-path-protocol-learning/) ]

Protocol NanoGPT is our speedrun competition for one aspect of this problem. Join us in creating a future where frontier models are owned by the community that builds them, and that no single party controls.

## Protocol NanoGPT Speedrun Challenge

Protocol NanoGPT is a speedrun competition for pipeline parallel LLM training over WAN links adapted from Keller Jordan’s [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). Winners will be announced at the [CODEC-FM workshop](https://collaborative-open-decentralized-fomo.github.io/) at NeurIPS 2026 in Sydney with $18,000 USD in prizes.

This competition isolates a single aspect of Protocol Learning: speeding up pipeline parallel training over WAN links. Train a 203M-parameter model to reach a validation loss of 3.276 on FineWeb in the shortest wall-clock time. This means improving convergence speed and/or per step time. There’s a lot of freedom in how you optimize this. You can change the model architecture, optimizer, pipeline schedule, communication strategy (e.g. compression), and almost anything else outside the simulated WAN setup. The data, batch size, parameter budget, and network conditions stay fixed.

**Setup**: Runs on a single 8xH100 machine with one pipeline stage per GPU. Each link between stages is simulated as a 200 Mb/s connection with 50 ms latency (roughly home internet speed), and the score T is the total time the run would take over those links.

**Timeline**: September 29, 2026 – December 1, 2026.

The code of each entry stays private during this period. Winners will be announced at the [CODEC-FM workshop](https://collaborative-open-decentralized-fomo.github.io/) at NeurIPS 2026 in Sydney.

After the workshop, all submissions will be made public under MIT license and the repository will stay open. Anyone can keep submitting improvements and building on the results.

**Prize (USD)**: 1st place: $10,000, 2nd place: $5,000, 3rd place: $3,000

**Who can participate**: Open to individuals and teams worldwide. Academic and industry participants welcome. No NeurIPS 2026 registration required to submit.

**How to participate**: Read the [quickstart](#quickstart) and follow the instructions to [submit](#register-and-submit) your solution. For questions and discussion, join the [Zulip channel](https://community.pluralis.ai/join/5berbf624pvty3czgyzq3n4i/).

## Quickstart

Quickstart guidelines below: 1) [Repo](#repo) 2) [Score](#score) 3) [Rules](#rules).

Ready to Register? Go to the [Registration form](https://pluralis.ai/protocol-nanogpt/register.html).

Questions? Join the [Zulip channel](https://community.pluralis.ai/join/5berbf624pvty3czgyzq3n4i/).

### Repo

Use the [PluralisResearch/ProtocolNanoGPT](https://github.com/PluralisResearch/ProtocolNanoGPT) repo to get started. The baseline is an 8-layer GPT with width 1024 (203,828,352 parameters), one layer per GPU, adapted from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). We also provide an unoptimised reference implementation of [ReparamSSN](https://github.com/PluralisResearch/ProtocolNanoGPT/blob/main/train_gpt_ssn.py) which is based on our earlier [Subspace Networks paper](https://arxiv.org/abs/2506.01260).

```sh
git clone https://github.com/PluralisResearch/ProtocolNanoGPT.git
cd ProtocolNanoGPT
uv sync
uv run python data/cached_fineweb10B.py
WAN_MODE=off uv run torchrun --standalone --nproc_per_node=8 train_gpt.py   # loss run
WAN_MODE=on  uv run torchrun --standalone --nproc_per_node=8 train_gpt.py   # timing run
```

#### Alternative: Running with Docker (a pinned environment for reproducible verification)

```sh
git clone https://github.com/PluralisResearch/ProtocolNanoGPT.git && cd ProtocolNanoGPT
sudo docker build -t protocol-nanogpt .
sudo docker run -it --rm --gpus all --ipc=host -v $(pwd):/ProtocolNanoGPT protocol-nanogpt python data/cached_fineweb10B.py
sudo docker run -it --rm --gpus all --ipc=host -v $(pwd):/ProtocolNanoGPT -e WAN_MODE=off protocol-nanogpt torchrun --standalone --nproc_per_node=8 train_gpt.py   # loss run
sudo docker run -it --rm --gpus all --ipc=host -v $(pwd):/ProtocolNanoGPT -e WAN_MODE=on  protocol-nanogpt torchrun --standalone --nproc_per_node=8 train_gpt.py   # timing run
```

### Score

`T = total train steps × steady-state step time`

T is the wall-clock time the full run would take if every stage boundary were 200 Mb/s links with 50ms latency. T is measured in two parts. The loss run turns the slow links off so training finishes quickly, and gives the number of steps needed to reach the target loss. The timing run turns the links on and measures the steady-state step time over the simulated WAN connection. The product of the two is T.

| Run | WAN_MODE | Purpose |
|---|---|---|
| Loss run | off | Train to completion to find the number of steps it takes to reach the target loss. |
| Timing run | on | Run long enough to measure the steady-state time per step. |

**Steady-state calculation**. During the timing run, the step time in each 10-step window is recorded. If the variation is within 1% for three consecutive windows, then the run is considered to have reached a steady-state and the median step time of the three windows is used as the steady-state step time. At this point the timing run is stopped and T is calculated. This assumes that the step time is approximately the same throughout training. If your approach has multiple training phases where the step time varies between them, delete the line `if steady_found: break` (the only editable line there) and submit the full log of a complete run with WAN_MODE=on. The run then prints a FULL line with the average step time after window 1, and T = total train steps × that step time.

**Why this approach.** Pipeline schedules can overlap communication and computation, so step time cannot be estimated from message sizes alone. We simulate network timing explicitly to capture this overlap, but use a separate timing run that only needs to reach steady-state since the full simulation can be slow and expensive.

## Rules

### Submissions

1. Fixed data, batch size, and parameter budget. The dataset and batch size are fixed. The model must not have more parameters than the baseline (203,828,352).
2. Per-stage parameter budget. Every pipeline stage must hold between 5% and 25% of the model's body parameters, where `body_params = total_params − embeddings − LM heads`. Embeddings map token ids to vectors and LM heads map vectors to vocabulary logits. The code identifies them as parameters with a dimension of the vocabulary size (50,304). This keeps the model split across the pipeline, rather than one stage holding most of it.
3. Frozen code must not be edited. This applies to any code tagged frozen, including the SimPipelineStage class, the data transfer over the simulated link (including payload accounting), and the data loading code. All other code is editable.
4. Target loss with statistical significance. We follow the [statistical significance test](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_3_optimization#rules) from original modded-nanogpt. This means, for a single run it should pass the validation loss of 3.276 and in the case of close contenders we will conduct multiple runs to determine the ranking.
5. Reproducibility. All code needed to reproduce the run should be in one Python file. Third-party optimizer libraries may not be imported. Copy any code you need into the training script in full, even if this adds thousands of lines.
6. Validation loss frequency: Validation loss computation interval cannot be smaller than 25-steps and the earliest step that passed rule 4 is picked.

## Participation

- Open to individuals and teams worldwide.
- Academic and industry participants welcome. Pluralis Research employees may not submit solutions.
- No NeurIPS 2026 registration required to submit.
- Multiple submissions are allowed but maximum one submission per day.

## Register and Submit

### 1. Register:

Register via the form below. For team participation, list all team members in the “Contributors” field. Once registered, you will receive an email containing a secret token, which is used for submission in Step 2.

[Registration Form](https://pluralis.ai/protocol-nanogpt/register.html)

### 2. Submit Entry

An entry requires two files:

- Your [train_gpt.py](https://github.com/PluralisResearch/ProtocolNanoGPT/blob/main/records/20260917_vanilla_baseline/train_gpt.py).
- One [log.txt](https://github.com/PluralisResearch/ProtocolNanoGPT/blob/main/records/20260917_vanilla_baseline/log.txt) containing both the loss run (WAN_MODE=off, full run) and the timing run (WAN_MODE=on, short run till steady state), each containing the full source code printed.

File names do not matter.

Use the command below to submit. The participant entries will be added to the leaderboard after review.

```sh
ENDPOINT='https://script.google.com/macros/s/AKfycbxe8rs9Uze7R42iwdPXujXTyOeFaaiesHZDGngtL2kpLXkTOsxJT0NKZ-VnfrOppGrS/exec'
TOKEN='...'   # from step 1

# The description will be shown on the leaderboard. Your code stays private.
jq -n --arg tok "$TOKEN" \
      --arg d 'Description of your method in one line' \
      --rawfile t train_gpt.py --rawfile l log.txt \
      '{action:"submit", token:$tok, description:$d, train_gpt:$t, log:$l}' > entry.json

curl -sL "$ENDPOINT" -H 'Content-Type: application/json' --data-binary @entry.json
# → {"ok":true,"id":"2026-09-03-071500-team-velocity","author":"Team Velocity"}
```

## Leaderboard

The final standings include 50 submissions and two Pluralis baselines.

| # | Author | Entry | Rerun T | Evidence | Date |
| ---: | --- | --- | ---: | --- | --- |
| 1 | [Vaibhav Singh](https://x.com/VAIBHAV22155287) | [v4](records/2026-12-02-065228-vaibhav-singh) | **1,022.5 s** | 3.27588 @ 3,100<br>0.32985 s/step<br>9.2 B/token | Dec 2 |
| 2 | [Vaibhav Singh](https://x.com/VAIBHAV22155287) | [v2](records/2026-12-01-044149-vaibhav-singh) | **1,223.8 s** | 3.27560 @ 3,600<br>0.33994 s/step<br>10.7 B/token | Nov 30 |
| 3 | [Paul Janson](https://x.com/janson002) | [MAPL v2.1.1](records/2026-12-02-051723-paul-janson) | **1,234.8 s** | 3.27489 @ 2,375<br>0.51993 s/step<br>18.4 B/token | Dec 2 |
| 4 | [Fable 5.2](https://x.com/fzmushko) | [submit_0](records/2026-12-02-125400-fable-5-2) | **1,495.2 s** | 3.27577 @ 2,500<br>0.59806 s/step<br>17.9 B/token | Dec 2 |
| 5 | [Paul Janson](https://x.com/janson002) | [MAPL v2.1](records/2026-12-01-162943-paul-janson) | **1,657.1 s** | 3.27433 @ 1,625<br>1.01977 s/step<br>28.9 B/token | Dec 1 |
| 6 | [moderntalker](https://x.com/egor__petrov) | [TabM](records/2026-12-01-043847-moderntalker) | **1,701.2 s** | 3.27128 @ 2,000<br>0.85061 s/step<br>10 B/token | Nov 30 |
| 7 | [Vaibhav Singh](https://x.com/VAIBHAV22155287) | [v1](records/2026-11-30-044108-vaibhav-singh) | **1,992.7 s** | 3.27454 @ 4,050<br>0.49201 s/step<br>13.3 B/token | Nov 29 |
| 8 | [Paul Janson](https://x.com/janson002) | [MAPL v2.0.4](records/2026-11-30-161547-paul-janson) | **2,172.0 s** | 3.27511 @ 2,150<br>1.01023 s/step<br>28.8 B/token | Nov 30 |
| 9 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v8](records/2026-12-02-070429-log-postech) | **2,248.1 s** | 3.27518 @ 2,625<br>0.85642 s/step<br>24.4 B/token | Dec 2 |
| 10 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v7](records/2026-12-01-043428-log-postech) | **2,322.8 s** | 3.27543 @ 2,710<br>0.85711 s/step<br>24.4 B/token | Nov 30 |
| 11 | [lusxvr](https://x.com/lusxvr) | [v1](records/2026-12-02-220446-lusxvr) | **2,505.8 s** | 3.27125 @ 2,625<br>0.95460 s/step<br>24.3 B/token | Dec 2 |
| 12 | looped_machines | [Sliding copy](records/2026-11-29-204752-looped-machines) | **2,545.1 s** | 3.27586 @ 4,750<br>0.53582 s/step<br>13.4 B/token | Nov 29 |
| 13 | [Paul Janson](https://x.com/janson002) | [MAPL v2.0.3](records/2026-11-29-161348-paul-janson) | **2,594.7 s** | 3.27471 @ 2,075<br>1.25047 s/step<br>39.7 B/token | Nov 29 |
| 14 | [moderntalker](https://x.com/egor__petrov) | [CatBoost](records/2026-11-30-043637-moderntalker) | **2,649.0 s** | 3.27514 @ 3,350<br>0.79076 s/step<br>9.3 B/token | Nov 29 |
| 15 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v6](records/2026-11-29-034646-log-postech) | **2,728.9 s** | 3.27471 @ 3,050<br>0.89473 s/step<br>25.9 B/token | Nov 28 |
| 16 | [Fable 5.2](https://x.com/fzmushko) | [v0](records/2026-11-28-082007-fable-5-2) | **2,935.4 s** | 3.27119 @ 2,125<br>1.38136 s/step<br>38.5 B/token | Nov 28 |
| 17 | [Paul Janson](https://x.com/janson002) | [MAPL v2.0.2](records/2026-11-27-233544-paul-janson) | **3,254.2 s** | 3.27454 @ 2,350<br>1.38478 s/step<br>39.2 B/token | Nov 27 |
| 18 | [test](https://x.com/Xingyu_9) | [Entropy-coded SSN](records/2026-11-28-144949-test) | **3,289.0 s** | 3.25855 @ 2,750<br>1.19599 s/step<br>22.5 B/token | Nov 28 |
| 19 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v5](records/2026-11-27-095800-log-postech) | **3,329.4 s** | 3.27545 @ 3,275<br>1.01661 s/step<br>30.5 B/token | Nov 27 |
| 20 | [Paul Janson](https://x.com/janson002) | [MAPL v2.01](records/2026-11-24-180234-paul-janson) | **3,462.9 s** | 3.26979 @ 2,500<br>1.38515 s/step<br>39.2 B/token | Nov 24 |
| 21 | [Paul Janson](https://x.com/janson002) | [MAPL v2 freeze](records/2026-11-23-024524-paul-janson) | **4,987.3 s** | 3.27365 @ 2,475<br>2.01507 s/step<br>67.7 B/token | Nov 22 |
| 22 | [Kishore Nori](https://x.com/kishore_nori) | [v3](records/2026-11-28-025230-kishore-nori) | **5,160.3 s** | 3.27541 @ 3,150<br>1.63818 s/step<br>45 B/token | Nov 27 |
| 23 | [Paul Janson](https://x.com/janson002) | [MAPL v2](records/2026-11-22-023918-paul-janson) | **5,549.9 s** | 3.27286 @ 2,375<br>2.33679 s/step<br>70.2 B/token | Nov 21 |
| 24 | [pusse](https://x.com/ryanpussadeniya) | [Async pipeline](records/2026-11-27-102641-pusse) | **5,618.2 s** | 3.27585 @ 2,650<br>2.12007 s/step<br>59.4 B/token | Nov 27 |
| 25 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v4](records/2026-11-16-061320-log-postech) | **5,961.6 s** | 3.27159 @ 3,125<br>1.90770 s/step<br>59.9 B/token | Nov 15 |
| 26 | [test](https://x.com/Xingyu_9) | [Overlapped pipeline](records/2026-10-17-191953-test) | **5,985.6 s** | 3.27467 @ 2,625<br>2.28024 s/step<br>56.9 B/token | Oct 17 |
| 27 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v3](records/2026-11-12-105237-log-postech) | **6,297.6 s** | 3.27598 @ 3,475<br>1.81225 s/step<br>54.4 B/token | Nov 12 |
| 28 | RNDTST | [v0](records/2026-11-25-055237-rndtst) | **7,425.9 s** | 3.27547 @ 2,500<br>2.97038 s/step<br>66 B/token | Nov 24 |
| 29 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v2](records/2026-11-09-045030-log-postech) | **7,501.3 s** | 3.27437 @ 3,225<br>2.32599 s/step<br>65.4 B/token | Nov 8 |
| 30 | [vatsal](https://x.com/vatsalshah01) | [w4_05 MAPL](records/2026-11-26-055336-vatsal) | **9,071.1 s** | 3.27592 @ 2,750<br>3.29858 s/step<br>65.4 B/token | Nov 25 |
| 31 | MM | [Compression v1](records/2026-12-02-014539-mm) | **10,979.5 s** | 3.27599 @ 7,975<br>1.37674 s/step<br>20 B/token | Dec 1 |
| 32 | [Kishore Nori](https://x.com/kishore_nori) | [v2](records/2026-11-22-113513-kishore-nori) | **11,161.2 s** | 3.27551 @ 6,100<br>1.82970 s/step<br>55.6 B/token | Nov 22 |
| 33 | [Kishore Nori](https://x.com/kishore_nori) | [Async subspace pipeline](records/2026-11-12-045552-kishore-nori) | **11,639.2 s** | 3.27572 @ 6,175<br>1.88489 s/step<br>59.3 B/token | Nov 11 |
| 34 | looped_machines | [Async pipeline with token anchors](records/2026-11-27-211205-looped-machines) | **12,384.9 s** | 3.27548 @ 9,000<br>1.37610 s/step<br>36.4 B/token | Nov 27 |
| 35 | [ReopenAI](https://x.com/Re_openAI) | [K128 async pipeline](records/2026-11-26-162409-reopenai) | **12,444.1 s** | 3.26832 @ 1,750<br>7.11094 s/step<br>132 B/token | Nov 26 |
| 36 | random_sequence | [v3](records/2026-10-13-081643-vatsal) | **12,663.3 s** | 3.27497 @ 4,775<br>2.65201 s/step<br>66.4 B/token | Oct 13 |
| 37 | [LOG-POSTECH](https://x.com/sungbin_shin) | [Additional compression with SSN](records/2026-10-30-040428-log-postech) | **13,902.7 s** | 3.27523 @ 4,600<br>3.02233 s/step<br>122.9 B/token | Oct 29 |
| 38 | Canal Pipeline | [Rank-52 pipeline](records/2026-12-01-233459-canal-pipeline) | **14,074.4 s** | 3.27491 @ 5,100<br>2.75968 s/step<br>71 B/token | Dec 1 |
| 39 | random_sequence | [Pipeline optimization](records/2026-10-08-050050-vatsal) | **17,784.5 s** | 3.27570 @ 5,750<br>3.09295 s/step<br>86.5 B/token | Oct 7 |
| 40 | [lusxvr](https://x.com/lusxvr) | [v1](records/2026-11-07-115638-lusxvr) | **41,099.0 s** | 3.27583 @ 7,750<br>5.30310 s/step<br>197 B/token | Nov 7 |
| 41 | [ZHouyuhan](https://x.com/Dayuxiaoshui) | [ReparamSSN 1F1B](records/2026-11-02-025902-zhouyuhan) | **41,826.1 s** | 3.27418 @ 7,625<br>5.48539 s/step<br>207.2 B/token | Nov 1 |
| 42 | vatsal | [Compressed pipeline v2](records/2026-10-07-045530-vatsal) | **47,751.2 s** | 3.27540 @ 5,175<br>9.22729 s/step<br>332 B/token | Oct 6 |
| 43 | [Paul Janson](https://x.com/janson002) | [Quantized MAPL 128](records/2026-10-05-105304-paul-janson) | **72,442.5 s** | 3.27598 @ 6,825<br>10.61429 s/step<br>253.2 B/token | Oct 5 |
| 44 | random_sequence | [SSN 8-bit / 4-bit](records/2026-10-04-231534-vatsal) | **84,813.2 s** | 3.27465 @ 6,150<br>13.79076 s/step<br>396 B/token | Oct 4 |
| 45 | [Dmitry Abulkanou](https://x.com/dabulkhanov_) | [SSN](records/2026-10-30-093153-dmitry-abulkanou) | **87,975.6 s** | 3.27557 @ 9,275<br>9.48524 s/step<br>246 B/token | Oct 30 |
| 46 | [Dmitry Abulkanou](https://x.com/dabulkhanov_) | [SSN K160](records/2026-10-26-171724-dmitry-abulkanou) | **94,334.4 s** | 3.27590 @ 9,275<br>10.17083 s/step<br>246 B/token | Oct 26 |
| 47 | Niklas Hemken | [ReparamSSN int8](records/2026-11-30-151942-niklas-hemken) | **107,280.8 s** | 3.27564 @ 9,175<br>11.69273 s/step<br>326 B/token | Nov 30 |
| 48 | [ZHouyuhan](https://x.com/Dayuxiaoshui) | [ReparamSSN K160](records/2026-11-01-024322-zhouyuhan) | **112,619.9 s** | 3.27540 @ 9,150<br>12.30819 s/step<br>326 B/token | Oct 31 |
| 49 | ravit | [1123_v01](records/2026-11-23-152755-ravit) | **116,564.0 s** | 3.27425 @ 3,500<br>33.30400 s/step<br>1140 B/token | Nov 23 |
| 50 | [Paul Janson](https://x.com/janson002) | [MAPL anchor 64](records/2026-09-30-161520-paul-janson) | **164,524.7 s** | 3.27583 @ 8,225<br>20.00300 s/step<br>646.4 B/token | Sep 30 |
| 51 | [Pluralis Research](https://pluralis.ai/) | [ReparamSSN](records/20260918_reparamssn_baseline) | **181,487.1 s** | 3.27582 @ 9,125<br>19.88900 s/step<br>644 B/token | Sep 18 |
| 52 | [Pluralis Research](https://pluralis.ai/) | [Vanilla NanoGPT](records/20260917_vanilla_baseline) | **293,889.4 s** | 3.27443 @ 2,925<br>100.47500 s/step<br>4096 B/token | Sep 17 |

### All submissions

We thank everyone who participated in the competition. We are releasing all submissions so that the community can learn from, experiment with, and build upon the ideas contributed by every participant.

| # | Author | Entry | Reported T | Date | Reason |
| ---: | --- | --- | ---: | --- | --- |
| 1 | test | [Suffix index](records/2026-12-02-075408-test) | 373.8 s | Dec 2 | Non-trainable state cap: suffix index over 103 training shards |
| 2 | Fable 5.2 | [submit_3](records/2026-12-02-125403-fable-5-2) | 670.7 s | Dec 2 | Non-trainable state cap: n-gram tables and suffix index |
| 3 | Fable 5.2 | [submit_2](records/2026-12-02-125402-fable-5-2) | 925.0 s | Dec 2 | Non-trainable state cap: n-gram tables and suffix index |
| 4 | [Vaibhav Singh](https://x.com/VAIBHAV22155287) | [v4](records/2026-12-02-065228-vaibhav-singh) | 1,007.9 s | Dec 2 | ✅ |
| 5 | moderntalker | [TabPack](records/2026-12-02-044856-moderntalker) | 1,020.9 s | Dec 2 | Non-trainable state cap: 32.75 GB of prediction tables |
| 6 | test | [N-gram tables](records/2026-12-02-074046-test) | 1,161.0 s | Dec 1 | Non-trainable state cap: 232 GiB of prediction tables |
| 7 | [Paul Janson](https://x.com/janson002) | [MAPL v2.1.1](records/2026-12-02-051723-paul-janson) | 1,166.7 s | Dec 2 | ✅ |
| 8 | [Vaibhav Singh](https://x.com/VAIBHAV22155287) | [v2](records/2026-12-01-044149-vaibhav-singh) | 1,197.4 s | Nov 30 | ✅ |
| 9 | Vaibhav Singh | [v3](records/2026-12-02-060711-vaibhav-singh) | 1,214.0 s | Dec 1 |  |
| 10 | Fable 5.2 | [submit_1](records/2026-12-02-125401-fable-5-2) | 1,376.4 s | Dec 2 | Non-trainable state cap: 4.30 GB of n-gram tables |
| 11 | [Fable 5.2](https://x.com/fzmushko) | [submit_0](records/2026-12-02-125400-fable-5-2) | 1,433.4 s | Dec 2 | ✅ |
| 12 | Fable 5.2 | [v4.2](records/2026-12-02-071636-fable-5-2) | 1,510.7 s | Dec 1 | Non-trainable state cap: 4.30 GB of n-gram tables |
| 13 | [Paul Janson](https://x.com/janson002) | [MAPL v2.1](records/2026-12-01-162943-paul-janson) | 1,613.2 s | Dec 1 | ✅ |
| 14 | [moderntalker](https://x.com/egor__petrov) | [TabM](records/2026-12-01-043847-moderntalker) | 1,716.1 s | Nov 30 | ✅ |
| 15 | [Vaibhav Singh](https://x.com/VAIBHAV22155287) | [v1](records/2026-11-30-044108-vaibhav-singh) | 1,920.1 s | Nov 29 | ✅ |
| 16 | [Paul Janson](https://x.com/janson002) | [MAPL v2.0.4](records/2026-11-30-161547-paul-janson) | 2,121.8 s | Nov 30 | ✅ |
| 17 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v8](records/2026-12-02-070429-log-postech) | 2,248.1 s | Dec 2 | ✅ |
| 18 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v7](records/2026-12-01-043428-log-postech) | 2,318.4 s | Nov 30 | ✅ |
| 19 | [moderntalker](https://x.com/egor__petrov) | [CatBoost](records/2026-11-30-043637-moderntalker) | 2,464.8 s | Nov 29 | ✅ |
| 20 | [lusxvr](https://x.com/lusxvr) | [v1](records/2026-12-02-220446-lusxvr) | 2,505.8 s | Dec 2 | ✅ |
| 21 | looped_machines | [Sliding copy](records/2026-11-29-204752-looped-machines) | 2,543.4 s | Nov 29 | ✅ |
| 22 | [Paul Janson](https://x.com/janson002) | [MAPL v2.0.3](records/2026-11-29-161348-paul-janson) | 2,625.4 s | Nov 29 | ✅ |
| 23 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v6](records/2026-11-29-034646-log-postech) | 2,700.2 s | Nov 28 | ✅ |
| 24 | [Fable 5.2](https://x.com/fzmushko) | [v0](records/2026-11-28-082007-fable-5-2) | 2,912.2 s | Nov 28 | ✅ |
| 25 | [test](https://x.com/Xingyu_9) | [Entropy-coded SSN](records/2026-11-28-144949-test) | 3,150.7 s | Nov 28 | ✅ |
| 26 | [Paul Janson](https://x.com/janson002) | [MAPL v2.0.2](records/2026-11-27-233544-paul-janson) | 3,218.3 s | Nov 27 | ✅ |
| 27 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v5](records/2026-11-27-095800-log-postech) | 3,301.2 s | Nov 27 | ✅ |
| 28 | [Paul Janson](https://x.com/janson002) | [MAPL v2.01](records/2026-11-24-180234-paul-janson) | 3,461.3 s | Nov 24 | ✅ |
| 29 | LOG-POSTECH | [v5 (Nov 17)](records/2026-11-17-102511-log-postech) | 4,883.7 s | Nov 17 | Body parameter cap: per-stage split outside 5–25% |
| 30 | [Paul Janson](https://x.com/janson002) | [MAPL v2 freeze](records/2026-11-23-024524-paul-janson) | 5,024.0 s | Nov 22 | ✅ |
| 31 | [Kishore Nori](https://x.com/kishore_nori) | [v3](records/2026-11-28-025230-kishore-nori) | 5,208.8 s | Nov 27 | ✅ |
| 32 | [pusse](https://x.com/ryanpussadeniya) | [Async pipeline](records/2026-11-27-102641-pusse) | 5,560.4 s | Nov 27 | ✅ |
| 33 | [Paul Janson](https://x.com/janson002) | [MAPL v2](records/2026-11-22-023918-paul-janson) | 5,765.6 s | Nov 21 | ✅ |
| 34 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v4](records/2026-11-16-061320-log-postech) | 5,973.2 s | Nov 15 | ✅ |
| 35 | [test](https://x.com/Xingyu_9) | [Overlapped pipeline](records/2026-10-17-191953-test) | 5,994.5 s | Oct 17 | ✅ |
| 36 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v3](records/2026-11-12-105237-log-postech) | 6,007.5 s | Nov 12 | ✅ |
| 37 | sailboat of theseus | [Token relay v1](records/2026-11-07-201239-sailboat-of-theseus) | 6,185.0 s | Nov 7 | Body parameter cap: seven stages have no body weights |
| 38 | RNDTST | [v0](records/2026-11-25-055237-rndtst) | 7,426.0 s | Nov 24 | ✅ |
| 39 | [LOG-POSTECH](https://x.com/sungbin_shin) | [v2](records/2026-11-09-045030-log-postech) | 7,587.2 s | Nov 8 | ✅ |
| 40 | Kartik Vashishta | [Sharded embeddings](records/2026-11-04-052913-kartik-vashishta) | 7,594.5 s | Nov 3 | Body parameter cap: all transformer blocks on the last GPU |
| 41 | sailboat of theseus | [Narrow pipeline v1](records/2026-11-18-053033-sailboat-of-theseus) | 8,093.7 s | Nov 17 | Body parameter cap: first seven stages below 5% each. Missing scheduler module |
| 42 | [vatsal](https://x.com/vatsalshah01) | [w4_05 MAPL](records/2026-11-26-055336-vatsal) | 9,071.1 s | Nov 25 | ✅ |
| 43 | MM | [Compression v1](records/2026-12-02-014539-mm) | 10,979.5 s | Dec 1 | ✅ |
| 44 | [Kishore Nori](https://x.com/kishore_nori) | [v2](records/2026-11-22-113513-kishore-nori) | 11,161.2 s | Nov 22 | ✅ |
| 45 | [Kishore Nori](https://x.com/kishore_nori) | [Async subspace pipeline](records/2026-11-12-045552-kishore-nori) | 11,648.3 s | Nov 11 | ✅ |
| 46 | looped_machines | [Async pipeline with token anchors](records/2026-11-27-211205-looped-machines) | 12,385.0 s | Nov 27 | ✅ |
| 47 | [ReopenAI](https://x.com/Re_openAI) | [K128 async pipeline](records/2026-11-26-162409-reopenai) | 12,444.1 s | Nov 26 | ✅ |
| 48 | ReopenAI | [Final](records/2026-12-02-075827-reopenai) | 12,754.7 s | Dec 2 | Inconsistent run lengths in the loss and timing logs |
| 49 | [LOG-POSTECH](https://x.com/sungbin_shin) | [Additional compression with SSN](records/2026-10-30-040428-log-postech) | 13,826.9 s | Oct 29 | ✅ |
| 50 | random_sequence | [v3](records/2026-10-13-081643-vatsal) | 13,986.3 s | Oct 13 | ✅ |
| 51 | Canal Pipeline | [Rank-52 pipeline](records/2026-12-01-233459-canal-pipeline) | 14,074.4 s | Dec 1 | ✅ |
| 52 | ReopenAI | [v0](records/2026-12-01-073608-reopenai) | 17,415.8 s | Nov 30 | Submitted code differs from both logged runs |
| 53 | random_sequence | [Pipeline optimization](records/2026-10-08-050050-vatsal) | 17,914.2 s | Oct 7 | ✅ |
| 54 | [lusxvr](https://x.com/lusxvr) | [v1](records/2026-11-07-115638-lusxvr) | 41,099.0 s | Nov 7 | ✅ |
| 55 | [ZHouyuhan](https://x.com/Dayuxiaoshui) | [ReparamSSN 1F1B](records/2026-11-02-025902-zhouyuhan) | 44,718.3 s | Nov 1 | ✅ |
| 56 | vatsal | [Compressed pipeline v2](records/2026-10-07-045530-vatsal) | 47,751.2 s | Oct 6 | ✅ |
| 57 | [Paul Janson](https://x.com/janson002) | [Quantized MAPL 128](records/2026-10-05-105304-paul-janson) | 72,634.2 s | Oct 5 | ✅ |
| 58 | random_sequence | [SSN 8-bit / 4-bit](records/2026-10-04-231534-vatsal) | 85,325.3 s | Oct 4 | ✅ |
| 59 | [Dmitry Abulkanou](https://x.com/dabulkhanov_) | [SSN](records/2026-10-30-093153-dmitry-abulkanou) | 87,975.6 s | Oct 30 | ✅ |
| 60 | [Dmitry Abulkanou](https://x.com/dabulkhanov_) | [SSN K160](records/2026-10-26-171724-dmitry-abulkanou) | 94,334.4 s | Oct 26 | ✅ |
| 61 | Niklas Hemken | [ReparamSSN int8](records/2026-11-30-151942-niklas-hemken) | 107,280.8 s | Nov 30 | ✅ |
| 62 | [ZHouyuhan](https://x.com/Dayuxiaoshui) | [ReparamSSN K160](records/2026-11-01-024322-zhouyuhan) | 112,619.9 s | Oct 31 | ✅ |
| 63 | ravit | [1123_v01](records/2026-11-23-152755-ravit) | 116,564.0 s | Nov 23 | ✅ |
| 64 | [Paul Janson](https://x.com/janson002) | [MAPL anchor 64](records/2026-09-30-161520-paul-janson) | 163,822.3 s | Sep 30 | ✅ |
| — | weixi lin | [SSN K2 transport](records/2026-11-01-052141-weixi-lin) | — | Oct 31 | Missing loss and WAN timing runs |

## Citation, Acknowledgment, & Terms

Code written by [Yusuke Miyashita](https://x.com/miyashita_03).

```bibtex
@misc{pluralis2026protocolnanogpt,
  author = {{Pluralis Research}},
  title  = {{Protocol NanoGPT: Speedrunning Pipeline Parallel Training over Low-Bandwidth Links}},
  year   = {2026},
  url    = {https://github.com/PluralisResearch/ProtocolNanoGPT}
}
```

This speedrun is inspired by and built on [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) by Keller Jordan and contributors.

Contact: [protocol@pluralis.ai](mailto:protocol@pluralis.ai)

[Terms of Participation](https://pluralis.ai/protocol-nanogpt/#citation)
