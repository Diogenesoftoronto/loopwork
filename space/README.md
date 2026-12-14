---
title: Loopwork · Looping, fast and slow
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Inkling-2-Mini at one to four passes, with code and results
tags:
  - white-circle-halo
  - looped-transformers
  - inkling-2-mini
  - adaptive-compute
  - quake
  - doom
---

# Loopwork · Looping, Fast and Slow

White Circle Halo Competition · `ft-inkling` · Team lead: @Diogenesoftoronto

[Paper](assets/paper.pdf) · [Results](assets/results.json) · [Per-item outcomes](assets/order_eval.json) · [Controls and timings](assets/controls.json) · [Serving and gameplay](assets/serving.json) · [Code](https://github.com/Diogenesoftoronto/loopwork)

At three passes, unmodified Inkling completed all nine DOOM trials and missed every 83⅓ ms
decision deadline. At two passes, it met every deadline and failed every trial. The Halo
dialogue adapter finished all nine at two passes with all 451 choices ready within budget.
The engine reads input on a separate clock. Three replies arrived after the goal was reached.

We ran three short routes with three sequences of shuffled menus, using distance and bearing
from the game. Moving from the game host to remote inference took median response time from
69.7 to 115.6 ms in DOOM. Halo finished seven trials remotely. In remote Quake III it finished
all nine with a median response time of 116.8 ms.

A small model trained on two-pass Halo steering choices finished DOOM E1M1 in 36.91 seconds
with supplied waypoints and scripted interactions. When base Inkling classified landmarks,
one of three menu orders finished, with 41.77 seconds of play and 66.86 seconds of paused
CPU inference. We also ran [Quake III pickup races](assets/levels.json) on a shared server.

In two separate one-minute Quake III deathmatches, four players shared the smaller Loopwork
arena model. The two Arena Gate leaders both picked the same option on every call. The
score was 3–2. Base Inkling also played UNDERRUN and Magnet Blocks with pauses for CPU
inference. It met three of six objectives. Simple rules using the same menus met five.

In a separate test, a hosted model got 16 of 16 game scenarios right. Its fastest reply took 85.92 ms.
At 12 Hz the controller has 83⅓ ms per decision. All sixteen replies would have missed that deadline.
The [recorded calls](assets/deadlines.json) include network time.

A student can correct a mistake while a tutor is still deciding whether to give a hint.
Building Keating made us ask how much work a model should spend on a single choice.
We tested that question on code, where the source and commit history provide an answer key.

Inkling-2-Mini normally makes three passes through a shared block. Across 400 code questions
in three answer orders, a fourth pass corrected 28 mistakes and introduced 489.
After dialogue training, that fourth pass corrected 40 mistakes and introduced 145.

We trained an attention adapter
with Halo on UltraChat, sampling one to four passes and distilling from the frozen three-pass model.
On 400 code questions from eight Python repositories, average accuracy across depths rose from
**50.52% to 67.77%**. At the native depth base Inkling led **81.92% to 80.33%**.
A matched adapter trained only at three passes scored 51.42% on average and 83.67% at three.
The primary evaluation holds the submitted adapter fixed. All nine dialogue runs finished
training. After a scoring interruption, we compared the shared results at one to three passes
in order 42 across three training seeds. Fixed training averaged 51.42%, sampling alone
66.39% and sampling with the teacher 66.47%. Adding the teacher changed the total by
three correct answers in 3,600 decisions.

In a separate experiment an adapter trained on decisions scored **88.58% at two passes**
against **81.92% for base Inkling at three**, with the same letter scorer and answer orders.
On 400 questions in one shuffled order, the decision adapter stopped at two passes 304
times. This policy and three fixed passes both returned 361 correct answers. Mean wait at
the client fell from 305.3 to 253.9 ms.

The paper gives the method, bootstrap intervals, limits, third-party revisions and reproduction commands.
The static Space presents the results and earlier arena demonstrations. The games use their own decision
engine and recorded responses. Their timing does not measure the Halo adapter.

## Platforms used

White Circle Halo 1.3.0 supplied the SFT trainer. Modal ran nine single-H200 dialogue trainings,
the frozen sweep, ten decision runs, a four-H100 expert comparison, the paired H200 test,
the follow-up evaluations, response timing and live navigation experiments.
Small models and frozen-head controls used one H100 at a time. Baseten supplied six endpoints for
external comparisons on two sets of 24 and 16 scenarios. We also tested SubQ Snap.

## Reproduction

From the Halo fork root on one H200 in the Hopper 1.3.0 image, the scorer runs both models
and prints one JSON object with every item outcome.

```bash
python experiments/loopwork/scripts/eval_inkling.py
```

Use `--items` and `--adapter` to supply local files. The default paths use the public release
destinations. The paper identifies the [base model](https://huggingface.co/thinkingmachines/Inkling-2-Mini),
[training split](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) and source projects.

## Run it locally with live models

The hosted Space is static, so model calls fall back to recorded results. Running locally connects the live `/v1/systemone` endpoints and the PyTorch decision head, and streams the Quake III game data from your own install.

```bash
export BASETEN_API_KEY="..."    # optional: live Baseten models
export SUBQ_API_KEY="..."       # optional: live SubQ Snap
export TYPESAFE_API_KEY="..."   # optional: live TypeSafe Jev
just space                      # http://127.0.0.1:7860
```

Third-party engines and game data are credited, with their licenses, in [`vendor/LICENSES.md`](vendor/LICENSES.md).
