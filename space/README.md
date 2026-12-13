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

[Paper](assets/paper.pdf) · [Results](assets/results.json) · [Per-item outcomes](assets/order_eval.json) · [Code](https://github.com/Diogenesoftoronto/loopwork)

A student can correct a mistake while a tutor is still deciding whether to give a hint.
Building Keating made us ask how much work a model should spend on a single choice.
We tested that question on code, where the source and commit history provide an answer key.

Inkling-2-Mini normally makes three passes through a shared block. Across 400 code questions
in three answer orders, a fourth pass corrected 28 mistakes and introduced 489.
After dialogue training, that fourth pass corrected 40 mistakes and introduced 145.

We trained an attention adapter
with Halo on UltraChat, sampling one to four passes and distilling from the frozen three-pass model.
On 400 code questions from eight Python repositories, average accuracy across depths rose from
**50.52% to 67.77%**. Base Inkling kept the highest native-depth score, **81.92% versus 80.33%**.
The three seeds reshuffled choices on the same questions. The adapter was trained once.

The paper gives the method, bootstrap intervals, limits, third-party revisions and reproduction commands.
The static Space presents the results and earlier arena demonstrations. The games use their own decision
engine and recorded responses. Their timing does not measure the Halo adapter.

## Platforms used

White Circle Halo 1.3.0 supplied the SFT trainer. Modal ran two single-H200 dialogue trainings, the
frozen sweep, eight H200 decision runs, a four-H100 expert comparison and the paired H200 test.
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
