---
title: Loopwork · Looping, fast and slow
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: A looped model that decides how long to think
tags:
  - white-circle-halo
  - looped-transformers
  - inkling-2-mini
  - adaptive-compute
  - quake
  - doom
---

# Loopwork: looping, fast and slow

Research by [Not Organic](https://notorganic.info) for the White Circle Halo competition (track `ft-inkling`, post-training `thinkingmachines/Inkling-2-Mini`).

Loopwork is a looped mixture-of-experts transformer that decides how many passes to spend on each decision: one quick loop when the answer is obvious, up to four when it isn't. This Space lets you watch it play.

The full project, with the run dashboard and a source browser, lives at [research.notorganic.info/loopwork](https://research.notorganic.info/loopwork/). Code: [GitHub](https://github.com/Diogenesoftoronto/loopwork).

## What's here

1. **Quake III Arena on The Longest Yard.** A recorded match between four decision models (Loopwork Auto-k, Baseten Mammoth-27B, Joey-2B and GPT-OSS-120B with chain-of-thought). Switch the camera between fighters and record clips in the browser.
2. **DOOM (1993).** `linuxdoom-1.10` compiled to WebAssembly with the shareware Episode 1, driven by a 12 Hz autopilot that reads game memory.
3. **Novel games.** Zero-shot play on *UNDERRUN* and four jam games that no strategy guide covers.
4. **Tetris versus**, **Pac-Man** and **bullet chess**, where every extra loop costs real clock time.
5. **Guardrail and WikiHop**, plus the benchmark results and the research proposal (PDF).
6. **Media kit.** Platform-sized cuts of the match, social cards and ready-to-post copy.

## Run it locally with live models

The hosted Space is static, so model calls fall back to recorded results. Running locally connects the live `/v1/systemone` endpoints and the PyTorch decision head, and streams the Quake III game data from your own install.

```bash
export BASETEN_API_KEY="..."    # optional: live Baseten models
export SUBQ_API_KEY="..."       # optional: live SubQ Snap
export TYPESAFE_API_KEY="..."   # optional: live TypeSafe Jev
just space                      # http://127.0.0.1:7860
```

Third-party engines and game data are credited, with their licenses, in [`vendor/LICENSES.md`](vendor/LICENSES.md).
