# Discord / Slack announcement

For research Discords and Slacks. Short, no marketing.

## Announcement

**Loopwork — Looping, Fast and Slow**

We post-trained a looped MoE (Inkling-2-Mini, 26.4B on Halo 1.3.0) so one checkpoint works at 1–8 recurrent passes and spends fewer loops on easy decisions. At 1 loop that is 24 layer calls instead of 48: half the core compute.

Pilot numbers: a fixed 3-loop model peaked at 83.4% and fell to 34.8% at 1 loop. Elastic training held 78.4% at 1 loop and 78.6% at 8. A 1-GPU Loop-GRPO pass reached 69.8% on 1-loop 2-hop (vs 19.7% fixed-k=3 RL). Zero-shot on unseen itch.io games + DOOM/Quake: 75% at 2.6 passes in a clean rerun (75–94% across machines); shuffled-rule control 25%.

Honest note: in a live Quake III match we placed 2nd (1 frag, 1 death, 44.9 ms), not 1st (Mammoth-27B won at 171 ms).

Paper: https://github.com/Diogenesoftoronto/loopwork/blob/master/paper/proposal.pdf · Space: https://huggingface.co/spaces/diogenesoftoronto/loopwork · Repo: https://github.com/Diogenesoftoronto/loopwork

## Notes

- Post in a research/showcase channel, not general.
- Links point to the public repo and Space.
