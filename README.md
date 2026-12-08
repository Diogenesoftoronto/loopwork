# Loopwork — *Looping, Fast and Slow*

**Turning a Looped MoE into an Elastic-Speed Decision Engine on White Circle's Halo 1.3.0**

Competition repository for the **White Circle Halo Competition**:
- **Primary Post-Training Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`, 26.4B looped MoE)
- **Partner Tracks:** **Modal**, **Baseten**, and **White Circle**

---

## Key Documents & Interactive Demos

- **Research site:** [research.notorganic.info/loopwork](https://research.notorganic.info/loopwork/): the arena, a static run dashboard, a source browser and the proposal. Built from [`site/`](site/build.py) with `just site`; deployed on Railway from `master`.
- **Hugging Face Space:** [diogenesoftoronto/loopwork](https://huggingface.co/spaces/diogenesoftoronto/loopwork)

- **Plain-English Research Proposal (Typst + PDF):**
  - Source: [`paper/main.typ`](paper/main.typ) & [`paper/template.typ`](paper/template.typ)
  - Compiled PDF: [`paper/proposal.pdf`](paper/proposal.pdf) (regenerate anytime with `just paper`)
- **Interactive HuggingFace Space — Loopwork Nostalgia Arcade & Multi-Model Arena (`space/`):**
  - Launch locally with live PyTorch `ContrastiveDecisionHead` + `/v1/systemone` adapters (`SubQ Snap`, `TypeSafe Jev`, `Baseten Decision Models`): `just space` (or `uv run loopwork space --port 7860`)
  - Deployable directly as a zero-cold-start HuggingFace Space (`space/README.md`, `space/index.html`, `space/arena.js`, `space/vendor/doom.wasm`, `space/app.py`):
    1. **Quake III Arena on The Longest Yard (ioquake3 WebGL) + Video Demo Studio** — Four decision models (`Loopwork Auto-k`, `Baseten Mammoth-27B`, `Joey-2B`, `GPT-OSS-120B CoT`) play a real Quake III match; switch the camera between fighters and record clips in the browser.
    2. **Real 1993 DOOM (`linuxdoom-1.10` WASM + Shareware `doom1.wad`)** — Play E1M1 Hangar in your browser or engage the TypeSafe *Jev*-style 12 Hz Looped Contrastive Autopilot reading live WASM RAM (`players[0]`) + sector threat heat with zero generated tokens.
    3. **itch.io Novelty OOD (`UNDERRUN` 3D WebGL + 4 MIT Jam Games)** — Live playable *UNDERRUN* (`phoboslab`, MIT) + zero-shot evaluation on *MAGNET BLOCKS*, *POCKET DIMENSIONS RL* (7DRL), and *CARD Q* testing contamination-free rule composition where zero strategy guides exist in pretraining.
    4. **1989 TETRIS Versus Battle** — 2-player 7-bag SRS Link-Cable Garbage Duel where continuous gravity runs while `k=1` vs. `k=4` vs. `Elastic Auto-k` (or Human player!) think.
    5. **1980 Arcade PAC-MAN** — Authentic Blinky / Pinky / Inky / Clyde target-tile personalities testing 1-loop reflexes vs. 4-loop pincer lookahead at intersections.
    6. **Hyperbullet Chess (`chess.js` FIDE Engine + 5.0s Clocks)** — Every recurrent loop pass burns real milliseconds off a 5-second bullet chess clock.
    7. **White Circle Search Guardrail, Six Degrees of Wikipedia (`WikiHop`) & Live `/v1/systemone` Benchmark.**
    8. **Media kit** — Platform-sized cuts of the match (16:9, 9:16, 4:5), social cards, and ready-to-post copy for X, LinkedIn, Bluesky, Threads, Mastodon, Reddit, Hacker News, YouTube, TikTok/Reels/Shorts, Instagram, Hugging Face and Discord/Slack.
- **Media (`media/`):** upload-ready videos and stills, plus per-platform copy in [`media/posts/`](media/posts/README.md). Rebuild with `just media` (renders from the recorded Quake III demo with ioquake3, then composites captions, scoreboard and end cards in the Not Organic style).
- **Live Experiment & Dead-Fish Dashboard (`src/loopwork/dashboard/`):**
  - `just dash` (`http://127.0.0.1:8765`) — tails `runs/*/metrics.jsonl` and flags any treatment overlapping its negative control's 95% bootstrap CI.

---

## Quickstart Commands

```bash
just check          # ruff lint + format check, ty typecheck, pytest suite
just paper          # regenerate SVG plots from runs/, compile paper/proposal.pdf, sync space/assets
just space          # serve Loopwork Arena HF Space locally on http://127.0.0.1:7860
just dash           # serve live training & dead-fish run dashboard on http://127.0.0.1:8765
just media          # render social cuts + stills into media/, then sync previews into the Space
uv run loopwork arena providers
uv run loopwork arena benchmark
uv run loopwork arena ood-benchmark
uv run loopwork arena record-video
uv run loopwork runs
```

---

## Competition GitHub Workflow (Private Now → Public Before Cutoff)

Per Halo's Participant Guide and `AGENTS.md`:
1. **Create `halo-private` via Halo's official `setup.sh`** (installs the `halo-competition` GitHub App so 30-minute branch snapshots establish timestamped idea priority while keeping all code private from competitors until judging concludes):
   ```bash
   export PATH="$HOME/.local/bin:$PATH"
   gh auth login
   # Run inside a fresh clone of whitecircle/halo (competition branch):
   bash competition/setup.sh
   ```
2. **Verify `AGENTS.md` hygiene & sync Loopwork + Typst proposal + HF Space into `halo-private`:**
   ```bash
   uv run loopwork repo-sync /path/to/halo-private
   cd /path/to/halo-private
   git add experiments/loopwork
   git commit -m "Add Loopwork elastic looped transformer suite, Typst proposal, and HF Space"
   git push -u origin work
   ```
3. **Final public submission (before Sat Dec 13, 2026, 11:59 PM PT):** set `final_review: true` in `competition/submission.yaml`, push the exact branch to your public `halo` fork, and switch the HuggingFace model, datasets, and Space to public.
