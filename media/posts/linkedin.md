# LinkedIn

Limit: 3,000 characters; target 1,300–2,000. Hashtags: 3 max. Attach: `media/video/loopwork-4x5.mp4` (or `loopwork-16x9.mp4`).

## Post

Most deployed models "think harder" by writing more tokens. For a decision that has to land in 30 milliseconds, that is the wrong currency.

Loopwork is our entry in the White Circle Halo competition: a looped mixture-of-experts (Inkling-2-Mini, 26.4B) post-trained so that one checkpoint works at 1, 2, 3 or 4+ recurrent passes, spending fewer loops on easy decisions and more on hard ones. At one loop the model runs 24 layer calls instead of 48: half the core compute.

The problem was real. A model trained only at its native 3 loops peaked at 83.4% and crashed to 34.8% when asked to answer at 1 loop. Supervising every pass lifted 1-loop accuracy to 78.4% and held 78.6% at 8 loops, twice the depth seen in training. A short, critic-free 1-GPU Loop-GRPO pass then reached 69.8% on 1-loop 2-hop reasoning, against 19.7% for fixed-k=3 RL.

We test it where decisions are real: Quake III, 1993 DOOM in WASM, Tetris, Pac-Man, bullet chess with a 5-second clock, and four unseen itch.io games. Zero-shot on the neutral-action OOD suite, Auto-k scored 75% at 2.6 passes in a clean-checkout rerun (75–94% across machines), against 25% for a shuffled-rule control.

Candor matters. In our live Quake III match, Auto-k finished 2nd. It made 275 decisions at 44.9 ms mean latency; Baseten's Mammoth-27B took the match with 1 frag and 0 deaths at 171 ms. Fast is not the same as winning.

The proposal PDF and the playable arena are linked below. Built on Halo 1.3.0.

#AIResearch #MachineLearning #MoE

## Alt text

32-second 4:5 captioned video of a live Quake III Arena match between four AI decision models: Loopwork Auto-k, Baseten Mammoth-27B, Baseten Joey-2B and GPT-OSS-120B with chain-of-thought. A scoreboard shows frags, deaths and average decision time (45 ms, 171 ms, 111 ms and 1,362 ms) and a kill feed names each frag. Captions explain that Loopwork picks one to four loops per decision. It ends on a bar chart of decisions made in the match (Loopwork 275, Mammoth 120, Joey 117, GPT-OSS 17), notes that Mammoth-27B won 1–0, and links the demo.

## Notes

- Hook is the first two lines, before "see more".
- No emoji, per platform culture.
- Link in the first comment rather than the body if reach matters.
