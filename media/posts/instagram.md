# Instagram

## Feed caption (4:5 video, `media/video/loopwork-4x5.mp4`)

One checkpoint, many loop counts. Loopwork is a looped mixture-of-experts that chooses how many passes to spend per decision: one loop when the call is easy (half the core compute), more when it is hard.

In our pilot, a fixed 3-loop model fell from 83.4% to 34.8% at one loop. Elastic training held 78.4% at one loop and 78.6% at eight. Zero-shot in four unseen itch.io games and DOOM/Quake: 75% at 2.6 average passes in a clean rerun (75–94% across machines).

And the honest part: in a live Quake III match we placed 2nd, not 1st. Fast decisions, not a win. Paper and playable arena in bio.

#AIResearch #MachineLearning #MoE #DeepLearning #GameAI

**Alt text:** 32-second 4:5 captioned video of a live Quake III Arena match between four AI decision models: Loopwork Auto-k, Baseten Mammoth-27B, Baseten Joey-2B and GPT-OSS-120B with chain-of-thought. A scoreboard shows frags, deaths and average decision time (45 ms, 171 ms, 111 ms and 1,362 ms) and a kill feed names each frag. Captions explain that Loopwork picks one to four loops per decision. It ends on a bar chart of decisions made in the match (Loopwork 275, Mammoth 120, Joey 117, GPT-OSS 17), notes that Mammoth-27B won 1–0, and links the demo.

## Carousel (5 slides, `media/images/square-1080.png`)

**Slide 1**
Headline: **One model, many loop counts**
Line: Easy decisions exit early. Hard ones loop again.

**Slide 2**
Headline: **The knob nobody tuned**
Line: Inkling-2-Mini loops 12 layers 3× by default: 48 layer calls.

**Slide 3**
Headline: **Turn it down and it breaks**
Line: A fixed 3-loop model drops from 83.4% to 34.8% at 1 loop.

**Slide 4**
Headline: **Train every pass, stay flexible**
Line: Elastic training: 78.4% at 1 loop, 78.6% at 8.

**Slide 5**
Headline: **Games, not just benchmarks**
Line: 75–94% zero-shot at ~2.6 passes. Quake match: 2nd, not 1st.

## Notes

- Feed video is 4:5; carousel is square.
- Alt text on every image slide: e.g. "Slide 3: bar chart of a fixed 3-loop model at 83.4% for 3 loops and 34.8% at 1 loop."
- 5 hashtags at most in the caption.
