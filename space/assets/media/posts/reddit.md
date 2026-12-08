# Reddit

Three subreddit variants. Attach `media/video/loopwork-16x9.mp4` where the sub allows video, otherwise the chart `media/images/og-1200x630.png`.

---

## r/MachineLearning

**Title:** [P] Loopwork: elastic loop counts for a looped MoE decision engine

**Body:**

We post-trained a looped mixture-of-experts (Inkling-2-Mini, 26.4B, 12 middle layers looped, pretrained at 3 passes) so that a single checkpoint is usable at k=1..4+ passes and can choose k per decision. The goal is System-1 decisions (pick an action, rate risk, gate a prompt) without emitting tokens.

The main finding is that the native loop depth is brittle. A model trained only at k=3 peaks at 83.4% at k=3 but drops to 34.8% at k=1 and 48.4% at k=6 on our pilot suite. Supervising all passes during distillation gives 78.4% at k=1 and 78.6% at k=8 (unseen depth). Adding critic-free, 1-GPU offline GRPO with a loop-latency penalty lifts 1-loop 2-hop to 69.8%, vs 19.7% for fixed-k=3 RL and 63.3% for cold-start multi-k RL.

We also compare a contrastive decision head (zero-token Choice/Noul/Score) against live decision-model APIs. Caveat: the eval suites are small (16–24 scenarios), the pilot models are 0.23M–11.1M params, and the flagship post-training run is the plan, not a finished 26B result. Negative controls (shuffled labels, frozen core, coin-flip rewards) are in the paper.

Proposal PDF: https://github.com/Diogenesoftoronto/loopwork/blob/master/paper/proposal.pdf. Repo: https://github.com/Diogenesoftoronto/loopwork.

**First comment (author):**

Details and caveats:

- Pilot E0: 15 multi-seed runs on a local AMD RX 6950 XT, five System-1 tasks (modadd, khop2, parity, assoc, pattern). Shuffled-label control stayed at 15.1% chance across k=1..8.
- E5: 17 runs, 3 seeds, identical 750-step budget from the same k=3 base. "Concert" = 240 steps elastic distillation then Loop-GRPO.
- E6 decision arena: 24 scenarios across Quake, DOOM and a guardrail domain, correct-option position rotated. Loopwork Auto-k 95.8% at 1.92 mean passes / 4.5 ms p50; Baseten Mammoth-27B 100% at 99 ms; GPT-OSS-120B CoT 62.5% at 1,293 ms. Clean-checkout rerun in a Baseten Sandbox.
- E7 OOD: 16 scenarios, 10 on four unseen MIT itch.io games, neutral action keys. Auto-k 75% at 2.6 passes in a clean-checkout rerun (75–94% across machines); shuffled-rule control 25%.
- Live Quake III match: Auto-k placed 2nd (1 frag, 1 death, 44.9 ms mean), Mammoth-27B won (1 frag, 0 deaths, 171 ms). We are reporting it as-is.
- Not yet proven: that these gains survive at 26.4B with full expert LoRA, and that the auto-k router is better than a fixed k on every task. The proposal lists falsification gates for both.

---

## r/LocalLLaMA

**Title:** Loopwork: one looped MoE checkpoint at 1–8 passes, half the compute at 1 loop

**Body:**

We are post-training a looped MoE (Inkling-2-Mini, 26.4B) so you can run the same checkpoint at different loop counts instead of retraining per depth. At k=1 it does 24 layer calls per token instead of 48, so half the core compute; k=2 is 36.

The interesting bit for local use: a stock 3-loop model is bad at other depths. Ours collapsed to 34.8% at 1 loop. Elastic distillation brought that to 78.4%, and 78.6% at 8 loops, twice the depth seen in training. On a small decision suite, Auto-k matched fixed k=3 accuracy (95.8%) at 1.92 average passes and 9.45 ms mean latency. A 4-model live Quake III match had us 2nd, not 1st, so treat this as a promising pilot rather than a win.

Everything runs on Halo 1.3.0; the local pilot models are tiny (0.23M–11.1M), so this is not yet a "run 26B on your laptop" claim.

Space: https://huggingface.co/spaces/diogenesoftoronto/loopwork. Repo: https://github.com/Diogenesoftoronto/loopwork.

**First comment:** The 26.4B numbers in the proposal are a post-training plan with falsification gates, not completed runs. The completed results are the small looped pilot, the sampler verification (5.28× faster than MCMC), the decision arena (24 scenarios) and the OOD suite (16 scenarios). Happy to answer on the elastic distillation objective or the offline GRPO setup.

---

## r/reinforcementlearning

**Title:** Critic-free offline GRPO with a loop-latency tax for elastic-depth decision models

**Body:**

We compare three post-training recipes for a looped transformer that can run at different recurrent depths (k=1..4):

1. Fixed-k=3 GRPO: sharpens k=3 (76.9% → 80.2%) but leaves k=1 broken at 33.1%.
2. Cold-start multi-k GRPO: recovers k=1 (78.0%) but degrades at unseen k=8 (72.6%).
3. Elastic self-distillation, then Loop-GRPO: 69.8% on 1-loop 2-hop, flat k=8 (78.5%), and +1.9 pts retention on an unrewarded held-out task vs distillation alone.

The RL stage uses Halo's `OfflineGRPOTrainer`: group-relative baseline with G=8, a reward of accuracy + a safety score − λ(k−1), zero rollout server, zero critic, chunked fp32 log-probs to fit one GPU. The point we care about is that RL alone and distillation alone each fail differently; sequencing them helps.

Caveats: small models (2.06M trainable params in the E5 runs), short budgets, and a loop-latency penalty that trades accuracy for compute by design. Coin-flip reward and fixed-k controls are in the paper.

Paper: `paper/proposal.pdf`. Code: https://github.com/Diogenesoftoronto/loopwork.

**First comment:** The loop-latency tax is λ(k−1) with λ=0.025 in these runs. When an easy prompt is solved at every depth, k=1 gets the highest group advantage; when only k≥3 solves a multi-hop prompt, advantage concentrates on deeper loops. The E5 figure is 17 runs across 3 seeds.
