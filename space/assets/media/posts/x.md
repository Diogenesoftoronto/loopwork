# X (Twitter)

Limit: 280 characters per post. Thread: 7 posts.

## Main post

Loopwork: a looped MoE that chooses how many passes to spend per decision. Easy call: 1 loop, half the core compute. Hard call: loop again. Pilot: a fixed 3-loop model fell from 83.4% to 34.8% at 1 loop. Elastic training held 78.4%.

## Thread

**1/** We built Loopwork: a looped mixture-of-experts that decides how many recurrent passes to spend on each decision. Fast when the situation is easy, slow when it's hard. One checkpoint, k=1 to 8 loops.

**2/** Inkling-2-Mini loops its middle 12 layers 3x by default: 48 layer calls per token. At k=1 it's 24, half the core compute. The knob works. The model trained only at k=3 does not.

**3/** Pilot result: the fixed 3-loop model peaked at 83.4% at 3 loops, then fell to 34.8% at 1 loop and 48.4% at 6. Training every pass lifted 1 loop to 78.4% and held 78.6% at 8, twice the depth it saw.

**4/** Then a cheap, critic-free 1-GPU Loop-GRPO pass on top: 69.8% on 1-loop 2-hop reasoning vs 19.7% for fixed-k=3 RL and 63.3% for cold-start RL. It also curbs forgetting.

**5/** Zero-shot on 4 unseen itch.io games plus DOOM/Quake, with zero game training: Auto-k scored 75% at 2.6 passes on average in a clean-checkout rerun (75–94% across machines). A shuffled-rule control scored 25%.

**6/** What it is not: a finished product. In our live Quake III match Auto-k placed 2nd: 1 frag, 1 death, 275 decisions at 44.9 ms mean. Mammoth-27B won with 1 frag, 0 deaths at 171 ms. Fast decisions, not a win.

**7/** Paper, playable arena and code: proposal PDF and HF Space links in the reply. Built on Halo 1.3.0 and Inkling-2-Mini. Published by Not Organic.

## Media plan

| Post | Media | Alt text |
|---|---|---|
| Main | `media/video/loopwork-16x9.mp4` | 32-second captioned 16:9 video of a live Quake III Arena match between four AI decision models: Loopwork Auto-k, Baseten Mammoth-27B, Baseten Joey-2B and GPT-OSS-120B with chain-of-thought. A scoreboard shows frags, deaths and average decision time (45 ms, 171 ms, 111 ms and 1,362 ms) and a kill feed names each frag. Captions explain that Loopwork picks one to four loops per decision. It ends on a bar chart of decisions made in the match (Loopwork 275, Mammoth 120, Joey 117, GPT-OSS 17), notes that Mammoth-27B won 1–0, and links the demo. |
| 3 | `media/images/x-1600x900.png` | Chart titled "one checkpoint, many loop counts": a fixed 3-loop model collapsing from 83.4% to 34.8% at 1 loop, next to a flat elastic curve holding 78.4% at 1 loop and 78.6% at 8 loops. |
| 6 | `media/images/og-1200x630.png` | Quake III Arena match summary card: Loopwork Auto-k in 2nd with 1 frag and 44.9 ms mean latency, Baseten Mammoth-27B 1st with 171 ms. |
| 7 | `media/images/square-1080.png` | Loopwork wordmark over the line "Looping, Fast and Slow", with Not Organic below. |

## Notes

- Post the main post with the 16:9 video; reply with the thread, or quote-post.
- Best time: weekday morning US Eastern.
- Put the HF Space and repo links in the final reply, not the main post.
- At most 1–2 emoji across the whole thread; none used here.
