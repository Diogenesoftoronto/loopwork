# Hugging Face

Space: `https://huggingface.co/spaces/diogenesoftoronto/loopwork`.

## Space card blurb (≤ 60 words)

Loopwork: a looped mixture-of-experts that chooses how many passes to spend per decision. Same checkpoint, 1–8 loops: half the core compute at one loop, more loops when the call is hard. Play the Quake, DOOM and itch.io arena, or benchmark decision models side by side. Built on Halo 1.3.0 with Inkling-2-Mini.

## Community / blog post

**Title:** Looping, Fast and Slow: making a looped MoE elastic

A looped transformer repeats its middle layers. That is a free compute knob in principle, and a broken one in practice: a model trained at three loops peaked at 83.4% there and collapsed to 34.8% at one loop. Our fix is to supervise every pass during distillation, so one checkpoint stays usable from 1 to 8 loops: 78.4% at 1 loop, 78.6% at 8, a depth never seen in training. A cheap 1-GPU offline GRPO pass then lifts 1-loop 2-hop reasoning to 69.8% (fixed-k=3 RL: 19.7%).

The arena here is the fun part. You can watch elastic Auto-k, Baseten decision models, and a slow CoT baseline play real Quake III, 1993 DOOM in WASM, Tetris, Pac-Man, 5-second bullet chess, and four MIT itch.io games. Zero-shot on the neutral-action OOD suite, Auto-k scored 75% at 2.6 average passes in a clean-checkout rerun (75–94% across machines); a shuffled-rule control scored 25%.

What we are not claiming: that this is a finished 26B result. The completed numbers come from small local pilot models, a 24-scenario decision arena and a 16-scenario OOD suite. The 26.4B post-training plan, with its falsification gates, is in the proposal PDF. In a live Quake III match our model placed 2nd, not 1st; it made 275 decisions at 44.9 ms while the winner averaged 171 ms. Fast decisions, honest result.

Proposal: `https://github.com/Diogenesoftoronto/loopwork/blob/master/paper/proposal.pdf`. Repo: `https://github.com/Diogenesoftoronto/loopwork`.

## Notes

- The Space is zero-cold-start; mention that in the card if space allows.
- Link the proposal PDF from the Space files.
