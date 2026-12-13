# Loopwork · Looping, Fast and Slow

**Give Inkling-2-Mini one pass to think instead of three and it answers “A” to almost everything.**
A decision model picks from a list of options in one forward pass and writes nothing. A looped
model adds a dial: repeat the middle layers and the same weights think longer without emitting
a token. On Inkling’s dial only one setting works. At three passes it answers 341 of 400 code
questions. At one pass it picks the first-listed option 351 times and gets 114 right.

**Elastic post-training** fixes the other settings. We draw a new depth, from one to four
passes, for every batch and train a 7.7M-parameter adapter (0.03% of the weights) to answer at
whichever depth it gets. Trained on decisions, it scores 78%, 89%, 91% and 90% at one to four
passes. Our Halo entry is an adapter of the same size trained on dialogue alone, with frozen
three-pass Inkling as its teacher.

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
with a scoring head, the paired evaluation and the depth router.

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

[Paper](paper/paper.pdf) · [Analysis data](paper/results.json) · [Per-item scores](paper/order_eval.json) · [Training logs](paper/metrics/) · [Research site](https://research.notorganic.info/loopwork/) · [Space](https://huggingface.co/spaces/diogenesoftoronto/loopwork)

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
Seeds 42, 43 and 44 change answer order. We trained the adapter once. Changes use unrounded values.
Intervals resample entire repositories 10,000 times, keeping all measurements of a question together.
The depth average was chosen after the original-order experiments and before this rerun. It represents a
workload that uses each depth equally. The one-pass, two-pass and four-pass gains appeared in all eight
repositories. The three-pass interval includes zero.

![UltraChat loss and code accuracy as depth changes](paper/figures/depth.svg)

A fixed-depth adapter had lower held-out UltraChat loss at three passes. Elastic training reduced the
range across depths from 0.640 to 0.088 nats per token. Training took 67.8 minutes versus 52.4 for the
fixed adapter. These runs change both the depth schedule and the loss. The code table compares against
the original base model. We did not test the fixed-depth dialogue adapter on code.

### Separate experiments

- **Decision training (E9).** Starting over from base Inkling, we trained on 3,799 decision questions
  using a custom PyTorch loop. With the learned head the model reached 89.25% at two passes and 91.00%
  at three on the same public-code set in its original answer order. The native-depth gain over base
  was 23 additional correct answers, with 38 corrections and 15 new errors. No shuffled-order rerun
  was performed for this model. It is a separate checkpoint from the Halo submission.
- **Routing (E4).** For each cost setting the router chose one constant depth on all 56 scenarios.
  Fewer layer calls do not establish lower end-to-end latency. The interactive arena uses its own engine.
- **Retention.** On WikiText at three passes the Halo adapter increased loss by 0.038 nats/token
  relative to base. The decision adapter increased it by 0.022. These measurements cover one text corpus.

### What comes next

The paper's conclusion lists the experiments this work leaves open:

- **Settle the comparison.** Three seeds per arm, a fixed-depth decision-training control, and a
  dialogue adapter with depth sampling and no teacher.
- **Keep the native score.** Leave the adapter off at three passes and on elsewhere, then train
  an adapter for exactly that.
- **Read the answer early.** Keep the loop state, read an answer after each pass, and train a
  router to say when to stop.
- **Measure milliseconds, in a game.** Serve the adapters and play the arena live.
- **Find out why position wins.** Follow the option logits across passes, and try subtracting
  each depth's letter prior as a baseline without training.
- **Go past four passes.** Train on one to eight passes with every pass graded.
- **Leave multiple choice.** Draft at one pass and check at three, pick a depth per token, and
  run multi-depth GRPO on Inkling.
- **Widen the test.** More languages, more authors, and a guardrail suite scored at every depth.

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

Use Linux, Python 3.12, uv and just. The PDF uses Liberation Sans and DejaVu Sans Mono.
The public build reads the checked-in snapshot and tables. Only full reaggregation requires the
original runs, which include a supplementary evaluation on five projects shared as aggregate scores only.

```bash
just sync                         # auto-select torch, or use just sync cpu
just check                        # lint, types, tests and consistency checks
just paper                        # verify item scores, redraw the figure, compile and sync the PDF
uv run loopwork data fetch-real   # fetch the eight pinned open-source Git projects
uv run python scripts/export_eval.py
uv run --with pyahocorasick python scripts/check_overlap.py
```

[Analysis code](paper/evidence.py) checks all 160 E9 rows against the original predictions during
`just paper-results`. [Report source](paper/paper.typ) and [table generator](paper/aggregate.py) are
included. The [original proposal](paper/proposal.pdf) and `just proposal` retain the earlier pilot work.

## Platforms used

- **White Circle Halo 1.3.0** supplied the distributed SFT trainer, evaluation environment and expert parallelism.
- **Modal** ran two single-H200 dialogue trainings, an H200 sweep, the paired evaluation and eight H200
  decision runs. Four H100s handled the expert comparison. The small-model experiments and frozen-head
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

E9 selected the best validation loss from LoRA rates 0.0001, 0.0003 and 0.001, and shared-core
rates 0.00001, 0.00003 and 0.0001. The final command runs the selected rates. Initialization can
precede seeding and fresh runs can differ. Dataset revisions for the supporting studies are in the paper.

- `python scripts/halo_rerun.py --full` runs the small-model E0, E3 and E5 suites in the Halo image.
- `uv run loopwork reproduce --stages e6,e7` runs the earlier provider benchmarks with configured keys.
- `just space` serves the arena locally. [Space documentation](space/README.md) describes its demo behavior.
- In the standalone project, `just site` builds the research site, `just dash` opens the run dashboard
  and `just media` refreshes the arena media. The site dashboard is an earlier snapshot.
