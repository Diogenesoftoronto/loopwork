# Bluesky

Limit: 300 characters per post. Thread of 3.

## Thread

**1/** Loopwork: a looped MoE that picks how many passes to spend per decision. Easy: 1 loop, half the core compute. Hard: loop again. Pilot: a fixed 3-loop model fell from 83.4% to 34.8% at 1 loop. Elastic training held 78.4%.

**2/** Zero-shot on unseen itch.io games plus DOOM/Quake, no game training: Auto-k scored 75% at 2.6 passes on average in a clean-checkout rerun (75–94% across machines). Shuffled-rule control: 25%.

**3/** Not a sweep. In a live Quake III match Auto-k placed 2nd (1 frag, 1 death, 44.9 ms). Mammoth-27B won at 171 ms. Fast decisions, honest result. Paper and demo: https://research.notorganic.info/loopwork

## Media

Attach `media/video/loopwork-16x9.mp4` to post 1.

**Alt text:** 32-second captioned 16:9 video of a live Quake III Arena match between four AI decision models: Loopwork Auto-k, Baseten Mammoth-27B, Baseten Joey-2B and GPT-OSS-120B with chain-of-thought. A scoreboard shows frags, deaths and average decision time (45 ms, 171 ms, 111 ms and 1,362 ms) and a kill feed names each frag. Captions explain that Loopwork picks one to four loops per decision. It ends on a bar chart of decisions made in the match (Loopwork 275, Mammoth 120, Joey 117, GPT-OSS 17), notes that Mammoth-27B won 1–0, and links the demo.

## Notes

- Bluesky supports alt text on video and images; always fill it.
- Link in post 3, not post 1.
