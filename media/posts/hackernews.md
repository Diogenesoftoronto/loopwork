# Hacker News

Title limit: 80 characters. No superlatives, no marketing.

## Title (76 chars)

Show HN: Loopwork – a looped MoE that spends fewer passes on easy decisions

## First comment (author, plain text)

Hi HN, I'm one of the Loopwork team. We're in the White Circle Halo competition, building on Halo 1.3.0 and Inkling-2-Mini, a 26.4B looped mixture-of-experts whose middle 12 layers run three times by default.

The idea: a looped model already has a compute knob. We post-train it so one checkpoint works at 1, 2, 3 or 4+ passes and can spend fewer loops on easy decisions and more on hard ones. At one loop it runs 24 layer calls per token instead of 48.

What we actually have so far: small local pilot models (0.23M to 11.1M params), not finished 26B runs. In the pilot, a model trained only at 3 loops peaked at 83.4% there and fell to 34.8% at 1 loop. Training all passes during distillation reached 78.4% at 1 loop and held 78.6% at 8 loops, a depth it never saw. A critic-free offline GRPO pass on one GPU then reached 69.8% on 1-loop 2-hop, vs 19.7% for fixed-k=3 RL.

We also run real games: Quake III via ioquake3, 1993 DOOM as WASM, four MIT itch.io games, Tetris, Pac-Man, and bullet chess with a 5-second clock. On a 16-scenario OOD suite with neutral action keys and zero game training, elastic Auto-k scored 75% at 2.6 average passes in a clean-checkout rerun (75–94% across machines); a shuffled-rule control scored 25%.

What is not proven: that the gains hold at 26.4B with expert LoRA, that auto-k beats a fixed k everywhere, and that any of this beats a state-of-the-art decision API on real tasks. The proposal lists falsification gates for each.

In our live Quake III match, our model placed 2nd, not 1st. It made 275 decisions at 44.9 ms mean latency; Mammoth-27B won at 171 ms. Fast decisions, not a win.

Paper (PDF) and the playable arena are in the links. Happy to answer questions about the elastic distillation objective, the sampler, or the game evals.
