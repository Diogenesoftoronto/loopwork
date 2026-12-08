# YouTube

## Long-form (16:9, `media/video/loopwork-16x9.mp4`, 32 s)

**Title (52 chars):** Loopwork: Looping Fast and Slow in a Decision Engine

**Description:**

A looped mixture-of-experts can already run its middle layers more than once. We post-train it so one checkpoint chooses how many passes to spend per decision: fast when the task is easy, slow when it is hard. At one loop that is 24 layer calls per token instead of 48, half the core compute.

In our pilot, a model trained only at 3 loops fell from 83.4% to 34.8% at 1 loop. Training every pass kept 78.4% at 1 loop and 78.6% at 8. In real games (Quake III, 1993 DOOM, four unseen itch.io games, Tetris, Pac-Man, 5-second bullet chess) elastic Auto-k scored 75–94% zero-shot at about 2.6 passes. In a live Quake III match we placed 2nd, not 1st. We say so.

Chapters
0:00 Four models, one live Quake III match
0:10 Mammoth-27B takes the first frag
0:15 GPT-OSS-120B (1.4 s per decision) falls into the void
0:18 Loopwork answers with a rocket
0:23 Decisions made: 275 vs 120 vs 117 vs 17
0:28 Play the demo, read the proposal

Proposal PDF: https://github.com/Diogenesoftoronto/loopwork/blob/master/paper/proposal.pdf
Playable arena: https://research.notorganic.info/loopwork
Hugging Face Space: https://huggingface.co/spaces/diogenesoftoronto/loopwork

**Tags:** looped transformer, mixture of experts, elastic compute, adaptive computation, decision model, reinforcement learning, GRPO, Quake III, DOOM, machine learning research

## Shorts (9:16, `media/video/loopwork-9x16.mp4`, 32 s)

**Title (31 chars):** One model, many loop counts #shorts

**Description:**

Same checkpoint, 1 to 8 passes. Easy decision: 1 loop, half the compute. Hard decision: loop again. Pilot: 78.4% at 1 loop vs 34.8% for a fixed 3-loop model. Zero-shot in unseen games: 75–94% at ~2.6 passes. Live Quake III match: 2nd place, fastest decisions. #shorts

**Tags:** shorts, looped transformer, mixture of experts, adaptive compute, AI research
