# Loopwork publication copy

Use [the Halo paper post](halo-x.md) for the H200 evaluation. It links to the Space write-up.
The other materials below describe the earlier arena and proposal pilots.

## Arena archive

Social-media copy for **Loopwork — Looping, Fast and Slow**, published under the **Not Organic** (`notorganic`) brand.
All numbers are sourced in [`facts.md`](./facts.md). Machine-readable version: [`posts.json`](./posts.json).

## Platforms

| Platform | File | Asset | Aspect | Limit / format |
|---|---|---|---|---|
| X | `x.md` | `media/video/loopwork-16x9.mp4` | 16:9 | 280 chars/post; 1 post + 7-post thread |
| LinkedIn | `linkedin.md` | `media/video/loopwork-4x5.mp4` (or 16:9) | 4:5 | 3,000 max; target 1,300–2,000; 3 hashtags |
| Bluesky | `bluesky.md` | `media/video/loopwork-16x9.mp4` | 16:9 | 300 chars/post; thread of 3 |
| Threads | `threads.md` | `media/video/loopwork-9x16.mp4` | 9:16 | 500 chars |
| Mastodon | `mastodon.md` | `media/video/loopwork-16x9.mp4` | 16:9 | 500 chars; CamelCase hashtags; alt text mandatory |
| Reddit · r/MachineLearning | `reddit.md` | `media/images/fig1-elastic-frontier.png` | figure | `[P]`/`[R]` tag; technical |
| Reddit · r/LocalLLaMA | `reddit.md` | `media/images/fig1-elastic-frontier.png` | figure | text post + first comment |
| Reddit · r/reinforcementlearning | `reddit.md` | `media/images/fig4-rl-concert.png` | figure | text post + first comment |
| Hacker News | `hackernews.md` | `media/images/og-1200x630.png` | 1200:630 | "Show HN:" title ≤80 chars |
| YouTube | `youtube.md` | `media/video/loopwork-16x9.mp4` | 16:9 | title ≤70; chapters; plus Shorts |
| TikTok / Reels / Shorts | `tiktok-reels-shorts.md` | `media/video/loopwork-9x16.mp4` | 9:16 | caption ≤150; 3–5 hashtags |
| Instagram | `instagram.md` | `media/video/loopwork-4x5.mp4` | 4:5 | feed caption + 5-slide carousel (square) |
| Hugging Face | `huggingface.md` | `media/images/og-1200x630.png` | 1200:630 | Space card + community post |
| Discord / Slack | `discord-slack.md` | `media/images/og-1200x630.png` | 1200:630 | short announcement |

Video masters are not committed (see `.gitignore`); `just media` rebuilds them. Other image assets: `media/images/x-1600x900.png`, `media/images/linkedin-1200x627.png`, `media/images/youtube-thumb-1280x720.png`, `media/images/square-1080.png`.

## TODO before posting

- [x] Space is live at https://huggingface.co/spaces/diogenesoftoronto/loopwork
- [x] Repo is live at https://github.com/Diogenesoftoronto/loopwork
- [x] Proposal PDF linked: https://github.com/Diogenesoftoronto/loopwork/blob/master/paper/proposal.pdf
- [ ] Confirm all rendered media exists at the exact paths above and captions are inside platform safe zones.
- [ ] Fill alt text on every upload (text is provided in each file and in `posts.json`).
- [ ] Check the Quake map name: `README.md` says DM4: The Bad Place, `build/q3_live_run/match_summary.json` says Q3DM17. Posts say only "Quake III Arena".
- [ ] Decide whether to cite the earlier E7 run discrepancy (see `facts.md`, last section).

## Verify

```bash
python3 -c "import json;json.load(open('media/posts/posts.json'))"
```
