# Mastodon

Limit: 500 characters. CamelCase hashtags. Content warning not needed. Alt text mandatory.

## Post

Most models think harder by writing more tokens. Loopwork thinks harder by looping its middle layers more times: one checkpoint, 1–8 passes, half the core compute at 1 loop.

Pilot: a fixed 3-loop model fell from 83.4% to 34.8% at 1 loop. Elastic training held 78.4% at 1 loop and 78.6% at 8.

Zero-shot on unseen itch.io games and DOOM/Quake: 75% at 2.6 average passes in a clean rerun (75–94% across machines). In a live Quake III match we placed 2nd, not 1st.

#LoopedTransformers #MoE #MachineLearning #HaloAI

## Media

Attach `media/video/loopwork-16x9.mp4`.

**Alt text:** 32-second captioned 16:9 video of a live Quake III Arena match between four AI decision models: Loopwork Auto-k, Baseten Mammoth-27B, Baseten Joey-2B and GPT-OSS-120B with chain-of-thought. A scoreboard shows frags, deaths and average decision time (45 ms, 171 ms, 111 ms and 1,362 ms) and a kill feed names each frag. Captions explain that Loopwork picks one to four loops per decision. It ends on a bar chart of decisions made in the match (Loopwork 275, Mammoth 120, Joey 117, GPT-OSS 17), notes that Mammoth-27B won 1–0, and links the demo.

## Notes

- Hashtags are CamelCase for screen readers.
- Mastodon instances vary; 500 is the common default.
