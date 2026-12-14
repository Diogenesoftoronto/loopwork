# Loopwork · Looping, Fast and Slow

**Base Inkling completed nine of nine DOOM trials and missed every decision deadline.**
Cut it from three passes to two and it met every deadline but failed every trial. A small
dialogue adapter finished all nine at two passes. All 451 choices were ready within 83⅓ ms
on the game host. Three arrived after the goal had already been reached.

We wanted to know how much time a model needs to make a choice when it can answer with one letter.
We measured the time to decide, the time to send an answer over a network, and what happened
while a game waited for the next move.

Inkling-2-Mini normally runs twelve shared layers three times. Give it one pass and it answers
“A” to almost everything. On 400 code questions in their original order it picked the first
option 351 times and got 114 right, down from 341 right at three passes.

**Elastic post-training** teaches a single 7.7M-parameter adapter (0.03% of the weights) to
answer after one, two, three or four passes. Our **Halo entry** trained on dialogue alone,
with frozen three-pass Inkling as its teacher. A **separate decision adapter** trained in
PyTorch reached 88.58% with two passes across three answer orders. Base Inkling got 81.92%
with three. Both models read the same question and rank the same letters.

```text
for each update t:
    for each micro-batch j (dialogue x, reply tokens y):
        k = uniform draw from {1, 2, 3, 4}, seeded by (t, j)   # a new depth for every micro-batch
        q = frozen_inkling(x, passes=3)                        # adapter off, no gradient: the teacher is the same weights
        p = adapted_inkling(x, passes=k)                       # shared layers run k times
        loss = 0.5 * CE(y, p) + 0.5 * KL(p || q)               # on reply tokens
        accumulate the gradient of loss for the adapter
    update the adapter                                         # base weights never change
```

The paper gives this as Algorithm 1, with pseudocode for every-pass grading, decision training
with a scoring head, the paired evaluation and early exit from a saved loop state.

**The commit said “Update `models.py`”.** Inkling-2-Mini had ten files to choose from.
It found the right one at its usual three passes through the middle layers. At four passes
it missed every time. We picked this example after scoring. The [paper](paper/paper.pdf)
shows the results for all 400 questions from eight Python projects.

The question behind Loopwork also comes up in building Keating, our AI tutor.
A student may correct a mistake while the tutor is still deciding whether to offer a hint.
How much work should a model spend on a decision that fits in one letter? We studied
that question on code, where we could check answers against source files and commit history.

Across 1,200 paired decisions (400 questions in three answer orders), a fourth pass
**corrected 28 errors and introduced 489**. After we trained a low-rank adapter on dialogue
at one to four passes, the same comparison yielded **40 corrections and 145 new errors**.
The adapter gained 17.25 points averaged equally over the four depths. Both models did
best at three passes, where the base model retained a small lead.

[Paper](paper/paper.pdf) · [Analysis data](paper/results.json) · [Per-item scores](paper/order_eval.json) · [Serving and play](paper/serving.json) · [Controls and timings](paper/controls.json) · [Raw measurements](paper/controls/) · [Training logs](paper/metrics/) · [Research site](https://research.notorganic.info/loopwork/) · [Space](https://huggingface.co/spaces/diogenesoftoronto/loopwork)

White Circle Halo Competition · `ft-inkling` · [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
Team lead: @Diogenesoftoronto · Keith Noel, Not Organic

## The paired H200 evaluation

| Passes | Base | Halo adapter | Change in percentage points | 95% repository bootstrap interval |
| --- | ---: | ---: | ---: | ---: |
| 1 | 30.58% | 50.58% | +20.00 | +15.0 to +25.6 |
| 2 | 46.08% | 68.58% | +22.50 | +18.3 to +27.0 |
| 3 (native) | 81.92% | 80.33% | −1.58 | −3.2 to +0.1 |
| 4 | 43.50% | 71.58% | +28.08 | +25.9 to +30.3 |
| **Equal mean** | **50.52%** | **67.77%** | **+17.25** | **+15.1 to +19.4** |

We tested both models on the same questions and option permutations in one job. Each model made 4,800
decisions on 400 distinct questions. The base got 2,425 right and the adapter got 3,253 right.
Seeds 42, 43 and 44 change answer order. This comparison holds the submitted checkpoint fixed. Changes use unrounded values.
Intervals resample entire repositories 10,000 times, keeping all measurements of a question together.
The depth average was chosen after the original-order experiments and before this rerun. It represents a
workload that uses each depth equally. The one-pass, two-pass and four-pass gains appeared in all eight
repositories. The three-pass interval includes zero.

![UltraChat loss and code accuracy as depth changes](paper/figures/depth.svg)

### Would any dialogue fine-tune have worked?

The fixed-depth dialogue adapter used the same 4,800 training examples and 300 updates. Its
mean code score across depths was **51.42%** against **67.77%** for the Halo adapter. All
eight repositories favoured elastic training on average. The ordering reverses at three passes,
where the fixed adapter wins **83.67% to 80.33%**. Both adapters score best at that depth.

If one in five requests can afford only two passes, the expected scores are 76.20% fixed and
77.98% elastic. The other four requests get three passes. This example assumes independent
budgets and uses the original checkpoints. The paired interval on the difference includes zero.

The [follow-up experiments](paper/controls.json) separated depth sampling from the teacher loss.
We trained each recipe with three seeds. Scoring stopped before every cell completed. The
common comparison includes 400 questions in order 42 at one, two and three passes.
Fixed training scored 51.42%, sampling alone 66.39% and sampling with the teacher 66.47%.
Sampling alone added **539 correct decisions out of 3,600**. The teacher added three more
and took an extra 20.3 minutes per training run. Those totals reuse questions across seeds
and depths. The [interrupted logs](paper/controls/partial.json) contain counts, so we cannot
derive paired intervals for this comparison.

### How much is a pass worth?

- **Training directly on decisions.** In a separate study we trained on 3,799 decision questions
  with a custom PyTorch loop. Reading letters on code, the selected adapter got 1,063 of 1,200
  right at two passes against 983 for native three-pass Inkling. The two-pass adapter corrected
  122 mistakes and introduced 42. It led on seven of eight repositories. A fresh pair of runs
  used the same initialization and selection rule. The common test coverage is one pass in\n  order 42, with 160 of 400 correct for fixed training and 302 for sampled training by letter.
- **Early exit.** Our first router chose a constant depth on all 56 scenarios. The new
  [implementation](src/loopwork/clm/early_exit.py) reads a letter after one or two passes
  and continues from saved state if confidence is below 90%. The paper times each request
  from tokenization through the final choice on one H200. On 400 questions the decision adapter
  stopped early 304 times and got 361 right, equal to three passes, while cutting mean time
  from 231.5 to 186.8 ms. The same rule slowed the dialogue adapter from 230.0 to 237.3 ms.
- **Game deadlines.** The [hosted calls](paper/deadlines.json) include network time. Local
  H200 measurements replay the same 16 prompts with ordinary inference and CUDA Graphs.
  With two passes, the Halo adapter gave 55 correct replies in time across 80 local replays.
  With three passes, it got 65 right but every call missed the 83⅓ ms deadline.
- **Retention.** On WikiText at three passes the Halo adapter increased loss by 0.038 nats/token
  relative to base. The decision adapter increased it by 0.022. These measurements cover one corpus.

### Live DOOM and Quake III

We put Inkling in control of movement in DOOM E1M1 and Quake III Arena Q3DM1. We provided
the distance and bearing to a virtual target. Each episode allowed eight seconds. The previous
key stayed pressed while the model chose the next one. Three goals and three sequences of
shuffled menus give nine trials per setting. The same-host condition runs the game beside the
worker. The remote condition runs a local game and uses authenticated Modal RPC.

At two passes, the fixed-depth dialogue adapter finished 0 of 9 DOOM trials on the H200
host. Halo finished 9 of 9 there and 7 of 9 remotely. Its median time to choose a key rose
from 69.7 to 115.6 ms. In remote Quake III, Halo finished 9 of 9 at 116.8 ms. The response
budget is a scheduling target. We recorded when an input reached the engine separately.

![Two-pass Halo navigation paths from DOOM and Quake III](paper/figures/routes.svg)

The [latency and game results](paper/serving.json) report server time, full round trips, no-op
pings, missed deadlines and navigation outcomes. The [numerical traces](paper/serving/) include
the choices, positions and clock readings behind them. Across both maps we retained 576 trials
including baselines. The interrupted sweeps were remote base code, same-host Quake III with
the decision adapter, and same-host Quake III with the sampled-only dialogue adapter.
The primary Halo comparison and the measured early-exit comparisons are complete.
The browser arena has its own engine and recorded demonstrations.

### Beyond the short trials

In DOOM, a small steering model trained on two-pass Halo choices finished E1M1. It followed
18 supplied waypoints. A script handled the three doors and the exit switch. When a local
copy of base Inkling classified the landmarks instead, one of three menu orders finished.
That run took 41.77 seconds on the game clock and another 66.86 seconds of CPU inference
while the game paused. Asking directly for actions failed in all three orders.

In Quake III, two steering models competed for one pickup on a shared server. We switched
starting sides and connection order between rounds. In the longer races the three-pass
Halo student beat the three-pass base student 3–0. The two-pass decision student beat the
two-pass Halo student 3–0. These are results for the fitted steering models on this route.
The [results](paper/levels.json) and [recorded decisions](paper/levels.json.gz) include
the failed runs and the shorter races.

```bash
uv run python scripts/steering_student.py
uv run python scripts/level_doom.py elastic-2 --no-render
uv run python scripts/level_inkling.py
uv run python scripts/level_inkling.py --classify
uv run python scripts/pickup/series.py --k 2 --out build/series-2
uv run python scripts/pickup/series.py --k 3 --out build/series-3
```

DOOM uses Node and the bundled WebAssembly engine. Only the two landmark experiments need
Unsloth’s Inkling-2-Mini-UD-Q4_K_XL GGUF in the Hugging Face cache. Set `LOOPWORK_LLAMA_BIN`
to the directory containing the matching 64-bit llama.cpp build 13146 shared library. The
[CPU binding](scripts/local_inkling.py) checks the exact library digest before using its ABI.
The pickup series requires Linux x86-64, a C compiler, SDL offscreen rendering and FFmpeg
with libx264. Set `IOQUAKE3_BIN` to the engine, `LOOPWORK_Q3_DATA` to the directory containing
`demoq3/pak0.pk3` and `IMAGEIO_FFMPEG_EXE` to the encoder. Use fresh output directories.

### Two deathmatches and two indie games

Four local players shared the smaller Loopwork arena transformer, with automatic, one,
three or four passes. They competed for one minute on each Quake III map. Each client
used the same scripted controls. On Arena Gate, Auto won 3–2 against One pass. Both
players selected the fourth of six options every time. On The Longest Yard, Auto and
Four passes tied at one. These games give a reason to check the decision log before
drawing conclusions from a score. They are separate from the Inkling evaluation.

We also put quantized base Inkling into the original UNDERRUN and Magnet Blocks engines.
With three menu seeds per game it rebooted the first computer twice and solved the first
board once. Picking the closest endpoint and taking the first offered drag succeeded
three and two times, respectively. The same interface supplied candidate actions to
each policy. The CPU experiments paused the game while the model was running.

The [compressed records](paper/episodes.json.gz) retain per-call times, pass counts
and score changes from both matches. Selected menu positions were recorded only on Arena
Gate. The indie-game records include prompts, logits, engine outcomes and input events.
`uv run python paper/levels.py` recomputes the [tables](paper/levels.json).
`uv run python scripts/itch/replay.py` replays the three Inkling trajectories using the
bundled UNDERRUN engine and verifies the hash of every run's complete position history.

For the six Magnet Blocks replays, supply the original
[game script](https://raw.githubusercontent.com/abagames/crisp-game-lib-11-games/6fea4eefe2deaa42706051d96a04ec9e36104696/docs/magnetblocks/main.js)
as `magnetblocks.txt` and [crisp-game-lib 1.1.1](https://unpkg.com/crisp-game-lib@1.1.1/docs/bundle.js)
as `bundle.js` in a local directory. The host checks both files by SHA-256 before loading
them. With Node 24 and `@napi-rs/canvas@0.1.80` on the Node module path, run
`uv run python scripts/itch/replay.py --magnet /path/to/directory`. The replay compares
the native stage counters and all 1,734 rendered frames against their recorded digests.
The live game requires magnets at least three cells long. We keep the older two-cell
text scenarios separate.

## Reproduce the primary comparison

Use one H200 and the stock `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image.
The paths below start in Loopwork, or `experiments/loopwork` within the Halo fork.
The evaluator reads the base model at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, scores the
permitted answer letters directly in bfloat16, and prints a final JSON record.

```bash
# Local files. The adapter directory must contain adapter_config.json and adapter_model.safetensors.
python scripts/eval_inkling.py --adapter /path/to/adapter --items /path/to/items_test_real.jsonl --out /tmp/paired.json

# After public release, the defaults fetch the same files from Hugging Face.
python scripts/eval_inkling.py
python scripts/eval_inkling.py --model base --seed 42
python scripts/eval_inkling.py --model diogenesoftoronto/loopwork-inkling-elastic --seed 42
```

The default evaluation dataset is `diogenesoftoronto/loopwork-code-eval`. The scorer validates the
question file and published adapter digests. The measured 884.12 seconds included loading cached weights.
Downloads take additional time. For pristine Halo checkouts, the manifest downloads a Python zip app built
from the same scorer and verifies its SHA-256 before running it.

### Training and input provenance

The [Halo trainer extension](src/loopwork/elastic/halo_patch.py) draws a uniform depth from one through
four. The loss puts equal weight on supervised cross-entropy and reverse KL from the student to the
frozen three-pass teacher. Temporarily disabling LoRA avoids storing a second model. Teacher inference
still requires compute and memory. The [launcher](scripts/elastic_sft.py) handles the elastic settings
and invokes Halo's own SFT script. Use a fresh output directory for each training run.

```bash
python scripts/elastic_sft.py configs/inkling2-mini-elastic-lora.yaml --max_steps=300
python scripts/elastic_sft.py configs/inkling2-mini-control-fixedk3.yaml --max_steps=300
torchrun --nproc_per_node 4 scripts/elastic_sft.py configs/inkling2-mini-ep4-expert-lora.yaml --expert_parallel_size=4 --max_steps=75
```

Both single-GPU runs use the [UltraChat 200k training split](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a)
(`train_sft`, `messages`, 0.1% reserved, no packing, seed 42). The [dataset card](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)
credits ChatGPT for the original conversations. We used 300 updates of 16 sequences, logging 4,055,682
unmasked response tokens. The four-GPU comparison used 75 updates of 64 sequences.

The [public-code generator](src/loopwork/data/realcode.py) pins the exact commits of requests, click,
Flask, HTTPX, attrs, Rich, more-itertools and jsonschema. It uses commit metadata, source text and
syntax trees. We checked the context and instruction of every item against all 207,865 conversations
in the source split. The [screen](paper/overlap.json) found one shared 13-word sequence of consecutive
primes and no complete prompt match. It cannot exclude paraphrases or exposure in pretraining.

## Build and verify locally

Use Linux, Python 3.12, uv and just. The PDF uses bundled Source Sans 3, Libertinus Serif and DejaVu Sans Mono. The plots use Liberation Sans.
The public build reads the checked-in snapshot and tables. Only full reaggregation requires the
original runs, which include a supplementary evaluation on five projects shared as aggregate scores only.

```bash
just sync                         # auto-select torch, or use just sync cpu
just check                        # lint, types, tests and consistency checks
uv run python paper/deadlines.py  # verify the 112 hosted calls without API access
uv run python paper/controls.py   # recompute the paired scores and latency comparisons
uv run python paper/serving.py    # verify remote calls and live movement from compressed records
uv run python paper/levels.py     # verify steering, landmark choices and shared-server scores
just paper                        # verify the evidence, redraw plots, compile and sync the PDF
uv run loopwork data fetch-real   # fetch the eight pinned open-source Git projects
uv run python scripts/export_eval.py
uv run --with pyahocorasick python scripts/check_overlap.py
```

[Analysis code](paper/evidence.py) checks all 160 E9 rows against the original predictions during
`just paper-results`. [Report source](paper/paper.typ) and [table generator](paper/aggregate.py) are
included. The [original proposal](paper/proposal.pdf) and `just proposal` retain the earlier pilot work.

## Platforms used

- **White Circle Halo 1.3.0** supplied the distributed SFT trainer, evaluation environment and expert parallelism.
- **Modal** ran nine single-H200 dialogue trainings, the frozen sweep, ten decision runs,
  the paired evaluation, the control evaluations, serving experiments and live games on H200s. Four H100s handled the expert comparison. The small-model experiments and frozen-head
  study each used one H100 per job. Modal Volumes held cached weights and run outputs.
- **Baseten** provided five decision endpoints and GPT-OSS-120B. We tested each on 24 tactical and 16
  transfer scenarios, alongside SubQ Snap. The report lists endpoint IDs. We could not pin provider weights.

### Supporting experiments and demos

The following commands describe the research runs. Cloud jobs incur charges. The H200 runs need cached
weights and the appropriate data on the Modal volume. The E9 comparison also needs the E2 checkpoint.

```bash
uv run loopwork modal e1 --passes 1,2,3,4,6,8 --n 200
uv run loopwork modal e2 --max-steps 300
uv run loopwork modal e2 --config configs/inkling2-mini-control-fixedk3.yaml --max-steps 300
uv run loopwork modal e2 --eval-from /mnt/halo/checkpoints/e2-mini-elastic-lora/checkpoint-300
uv run loopwork modal e2 --config configs/inkling2-mini-control-fixedk3.yaml --eval-from /mnt/halo/checkpoints/e2-mini-ctrl-fixedk3/checkpoint-300
uv run loopwork modal ep4 --trainer elastic-sft --max-steps 75
uv run loopwork modal clm-inkling
uv run loopwork data fetch-hf
uv run loopwork data export-decision
uv run modal volume put halo-runs data/decisions/e9 /data/decisions/e9
uv run loopwork modal decision --epochs 3 --lr-lora 0.0003 --lr-unfreeze 0.00003
```

### Reproduce the controls

The new training jobs use the same pinned data and cached weights. For the seed-42 dialogue
control use the elastic configuration with `--elastic_distill_alpha=0.0` and a fresh
`--output_dir`. For seeds 43 and 44 set `--seed` and `--elastic_seed` to 43 and 1, then
44 and 2. [The launcher](scripts/dialogue_repeats.py) lists all overrides. Each checkpoint
must have its own directory. The Modal training commands below incur charges.

```bash
uv run python scripts/dialogue_control.py
uv run python scripts/dialogue_repeats.py fixed sampled elastic
uv run python scripts/decision_control.py
uv run python scripts/decision_control.py --sampled
```

For local scoring in the Hopper image, set `DATA` to the exported E9 directory. Supply a
PEFT checkpoint directory or an E9 `e2e.pt` to `CHECKPOINT`. Omit `--checkpoint` to time
the base model. The scripts validate dataset hashes and write raw JSON.

```bash
python scripts/control_eval.py "$DATA/items_test_real.jsonl" "$CHECKPOINT" scores.json
python scripts/time_inkling.py "$DATA" times.json --checkpoint "$CHECKPOINT"
python scripts/game_graphs.py "$DATA" graphs.json --checkpoint "$CHECKPOINT"
```

The optional Modal wrappers `scripts/modal_controls.py` and `scripts/modal_timing.py` use
the original volume paths and print function call IDs. Use `python scripts/collect_control.py
NAME CALL_ID` to download each output under `build/controls/`. For timings use `time` or
`graph` as NAME. The original submission scorer and adapter are unchanged.

### Live measurements

These commands require the cached checkpoints and original runtime dependencies. The DOOM
wrapper uses Node 18+ and the supplied WebAssembly engine. The Quake wrapper uses Linux,
SDL offscreen rendering, the native ioquake3 executable (`IOQUAKE3_BIN`) and a local demo
installation (`LOOPWORK_Q3_DATA`). The latter contains `demoq3/pak0.pk3` and its three
matching game modules. No Quake game data is included in the evidence.

```bash
uv run python scripts/live_games.py doom
uv run python scripts/live_games.py quake
uv run python scripts/colocated_doom.py --check
uv run python scripts/live_quake_colocated.py --check
```

The next commands start private, temporary H200 jobs. The co-located runs stage a local
runtime and game files on the worker. They require compatible Linux binaries and permission
to use the assets on that host. Both use the same game harness as the network experiments.
Use a fresh output directory for a new measurement. The code experiment runs with ordinary
inference. Game experiments use a 512-token CUDA graph, one request at a time.

```bash
uv run python scripts/modal_live.py --tasks code --arms decision elastic base
uv run python scripts/modal_live.py --graphs --arms base --tasks bench doom quake lag-doom lag-quake
uv run python scripts/modal_live.py --graphs --arms elastic decision --tasks bench doom quake
uv run python scripts/colocated_doom.py --arms base elastic decision
uv run python scripts/live_quake_colocated.py --arms base elastic decision
uv run python scripts/colocated_doom.py --arms fixed sampled
uv run python scripts/live_quake_colocated.py --arms fixed sampled
```

`python paper/serving.py --pack build/serving` replaces the local public archive with the
new observations. The offline check without `--pack` only reads that archive and recomputes
the summaries. It needs no engine, GPU or credentials.

The two-pass replay uses menu seed 42 with each of the three targets. To regenerate DOOM,
run `python scripts/replay_doom.py --seed 42 --passes 2` with FFmpeg built with libx264,
then `python scripts/race_video.py doom`. The overlay uses each accepted action’s preceding
observation and the recorded probability of the chosen letter. The path map is for the viewer.
The Quake camera replay uses interpolated logged poses with height estimated from the map.
Game installations and recorded movies are separate from the numerical archive.

### Supporting studies

E9 selected the best validation loss from LoRA rates 0.0001, 0.0003 and 0.001, and shared-core
rates 0.00001, 0.00003 and 0.0001. The final command runs the selected rates. Initialization can
precede seeding and fresh runs can differ. Dataset revisions for the supporting studies are in the paper.

- `python scripts/halo_rerun.py --full` runs the small-model E0, E3 and E5 suites in the Halo image.
- `uv run loopwork reproduce --stages e6,e7` runs the earlier provider benchmarks with configured keys.
- `just space` serves the arena locally. [Space documentation](space/README.md) describes its demo behavior.
- In the standalone project, `just site` builds the research site, `just dash` opens the run dashboard
  and `just media` refreshes the arena media. The site dashboard is an earlier snapshot.
