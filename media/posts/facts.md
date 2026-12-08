# Fact sheet — Loopwork launch posts

Every number or claim used in `media/posts/`, with the file it came from.
Brand: **Not Organic** (`notorganic`). Project: **Loopwork — Looping, Fast and Slow**.

## Model & method

| Claim | Value | Source |
|---|---|---|
| Base model | Inkling-2-Mini, 26.4B-parameter looped MoE (128 experts, top-8) | `README.md`; `paper/main.typ` (TL;DR, §Breakthrough 2) |
| Looped core | 12 middle layers (6–17) run `k` times; pretrained at k*=3 | `paper/main.typ` §Breakthrough 2 |
| Layer calls | k=3 → 48 per token; k=1 → 24 (−50% core compute); k=2 → 36 (−25%) | `paper/main.typ` §Breakthrough 2 |
| Framework | Halo 1.3.0 (White Circle) | `README.md`; `paper/main.typ` |
| Competition | White Circle Halo Competition, ft-inkling track; partner tracks Modal, Baseten, White Circle | `README.md`; `paper/main.typ` header |

## Pilot results (E0, local GPU, 15 multi-seed runs + controls)

| Claim | Value | Source |
|---|---|---|
| Fixed 3-loop model at k=3 | 83.4% | `paper/main.typ` Fig. 1 caption / Table `tab:e0-results` |
| Same model at k=1 | 34.8% (−48.6 pts) | `paper/main.typ` |
| Same model at k=6 | 48.4% (−35.0 pts) | `paper/main.typ` |
| All-pass elastic at k=1 | 78.4% | `paper/main.typ` |
| All-pass elastic at k=8 (unseen) | 78.6% | `paper/main.typ` |
| Elastic vs. dedicated 1-loop training | +14.1 pts (78.4% vs 64.3%) | `paper/main.typ` |
| Shuffled-label control | 15.1% (chance), flat across k | `paper/main.typ` |

## RL (E5, 17-run 3-seed benchmark)

| Claim | Value | Source |
|---|---|---|
| Elastic distill + Loop-GRPO, 1-loop 2-hop | 69.8% | `paper/main.typ` highlight & Fig. 4 |
| Traditional fixed-k=3 RL | 19.7% | `paper/main.typ` |
| Cold-start multi-k RL | 63.3% | `paper/main.typ` |
| k=8 extrapolation after concert | 78.5% | `paper/main.typ` Fig. 4 |

## Sampler (E3)

| Claim | Value | Source |
|---|---|---|
| Entropy-Gated Loop-Speculative SMC vs. vanilla FwS MCMC | 5.28× faster; 1.57 s vs 8.31 s per trace | `paper/main.typ` highlight & §Stage 1 |

## Decision arena (E6, 24 scenarios, gold option position rotated)

| Claim | Value | Source |
|---|---|---|
| Loopwork Elastic Auto-k | 95.83% acc, 1.92 mean passes, 4.5 ms p50 | `space/assets/decision_benchmark.json` (Baseten Sandbox clean-checkout rerun) |
| Loopwork Fixed k=3 | 95.83% acc, 3.2 ms p50 | `space/assets/decision_benchmark.json` (Baseten Sandbox clean-checkout rerun) |
| Baseten Mammoth-27B | 100% acc, 99.2 ms p50 | `space/assets/decision_benchmark.json` (Baseten Sandbox clean-checkout rerun) |
| Baseten Joey-2B | 91.67% acc, 77.5 ms p50 | `space/assets/decision_benchmark.json` (Baseten Sandbox clean-checkout rerun) |
| GPT-OSS-120B CoT | 62.5% acc, 1292.6 ms p50 | `space/assets/decision_benchmark.json` (Baseten Sandbox clean-checkout rerun) |
| Cloudflare Clef | 100% acc, 193.2 ms p50 | `space/assets/decision_benchmark.json` (clean-checkout rerun on a second machine) |
| SubQ Snap | 100% acc, 89.8 ms p50 | `space/assets/decision_benchmark.json` (Baseten Sandbox clean-checkout rerun) |

## Out-of-distribution games (E7, 16 scenarios, zero game training)

| Claim | Value | Source |
|---|---|---|
| Loopwork Auto-k | 75% overall, 2.62 mean passes (clean-checkout rerun, CPU); 75–93.8% across machines | `space/assets/ood_itch_benchmark.json`; `runs/20261208-2223-e7-ood-doom-quake-itchio`; `media/posts/facts.md` note below |
| Shuffled-rule dead-fish control | 25% overall (18.8–25% across machines) | `space/assets/ood_itch_benchmark.json`; `runs/20261208-2223-e7-ood-doom-quake-itchio` |
| Baseten Bison-31B | 87.5% overall, 12.5% trap capture | `space/assets/ood_itch_benchmark.json`; `runs/20261208-2223-e7-ood-doom-quake-itchio` |
| Baseten Mammoth-27B | 87.5% overall, 6.25% trap capture | `space/assets/ood_itch_benchmark.json`; `runs/20261208-2223-e7-ood-doom-quake-itchio` |
| Baseten Joey-2B | 43.75% overall, 25% trap capture | `space/assets/ood_itch_benchmark.json`; `runs/20261208-2223-e7-ood-doom-quake-itchio` |
| GPT-OSS-120B CoT | 43.75% overall, 1188 ms p50 | `space/assets/ood_itch_benchmark.json`; `runs/20261208-2223-e7-ood-doom-quake-itchio` |
| CoT vs. 12 Hz DOOM budget | ~14× over an 83 ms budget | `paper/main.typ` §OOD |
| Test games | UNDERRUN, MAGNET BLOCKS, POCKET DIMENSIONS RL, CARD Q (all MIT) | `space/assets/ood_itch_benchmark.json` |

## Live Quake III Arena match (ioquake3 1.36)

| Claim | Value | Source |
|---|---|---|
| Map / length | Q3DM17 "The Longest Yard", 35.93 s, 30 fps | `build/q3_live_run/match_summary.json` |
| Loopwork Auto-k | rank 2; 1 frag, 1 death, 275 decisions, 44.9 ms mean latency | `build/q3_live_run/match_summary.json` |
| Baseten Mammoth-27B | rank 1; 1 frag, 0 deaths, 120 decisions, 171.1 ms mean latency | `build/q3_live_run/match_summary.json` |
| GPT-OSS-120B CoT | rank 3; 0 frags, 17 decisions, 1362.0 ms mean latency | `build/q3_live_run/match_summary.json` |
| Baseten Joey-2B | rank 4; 0 frags, 2 deaths, 111.0 ms mean latency | `build/q3_live_run/match_summary.json` |

**Honest framing:** Loopwork did **not** win the live Quake match. It made the most decisions at the lowest latency among the four, and placed second on frags/deaths. Posts say this plainly.

## Framing rules followed

- No "revolutionary", "game-changing", no superlatives.
- "Fast decisions, not a win" for the Quake result.
- Named third parties (SubQ Snap, TypeSafe Jev, Baseten models) are described only as `space/assets/decision_benchmark.json` / `ood_itch_benchmark.json` label them; no affiliations invented.
- All benchmarks are small (16–24 scenarios); posts call them "small" / "pilot" where relevant.

## Could not fully reconcile

- Until commit 3a9997e the E7 zero-shot judge trained for 1,500 steps on a GPU but only 700 (at half the batch) on CPU, so CPU-only reruns scored 31–44%. With the fixed 1,500-step budget, CPU gives 93.8% (Auto-k, 1.38 passes, control 25.0%) and GPU 87.5% (2.12 passes, control 18.8%).
- An earlier E7 run `runs/202608-1458-e7-ood-doom-quake-itchio` reports the Loopwork models at 43.75% (equal to control). The published asset `space/assets/ood_itch_benchmark.json` and the later run `...-1509-...` report 87.5% and are what the paper cites. Posts use the published 1509 numbers.
- The `README.md` Space copy names `DM4: The Bad Place`, while `build/q3_live_run/match_summary.json` records `q3dm17`. Posts say only "Quake III Arena" and cite the match file for numbers.
