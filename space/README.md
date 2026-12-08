---
title: Loopwork Nostalgia Arcade · Real DOOM, Tetris, Pac-Man & Chess
emoji: 🕹️
colorFrom: teal
colorTo: red
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Watch k=1..4 looped transformers play real DOOM, Tetris, Pac-Man & Bullet Chess
tags:
  - white-circle-halo
  - doom
  - looped-transformers
  - inkling-2-mini
  - contrastive-lm
  - guardrails
---

# Loopwork Nostalgia Arcade — *How Many Loops Does a Thought Need?*

Interactive benchmark and playable showcase for our **White Circle Halo Competition** entry (**Track `ft-inkling`**, post-training `thinkingmachines/Inkling-2-Mini` on **Halo 1.3.0**, plus partner tracks for **Modal**, **Baseten**, and **White Circle**).

Instead of writing hundreds of chain-of-thought tokens just to dodge one fireball or drop one tetromino, a **looped transformer** re-runs its middle 12 layers $k \in \{1..4\}$ times silently inside one forward pass—and scores pre-embedded actions via **Contrastive Decision Heads** (`Choice`, `Noul`, `Score`).

### Four Authentic Nostalgic Classics Wired to Live Looped Decision Heads

1. **REAL DOOM (1993 — `linuxdoom-1.10` WebAssembly + Shareware `doom1.wad` Episode 1 *Knee-Deep in the Dead*):** Play real 1993 DOOM E1M1 in your browser, or switch on our TypeSafe *Jev*-style **12 Hz System-1 Looped Autopilot / Co-Pilot** (`k=1..4` & `Elastic Auto-k`) reading live WASM RAM (`players[0]` health, armor, ammo, X/Y/angle) + framebuffer threat sectors and injecting real Doom hardware key events (`add_browser_event`) with zero generated text tokens.
2. **TETRIS Versus Battle (1989 Link-Cable 2-Player Garbage Duel):** Real 10×20 7-bag SRS Versus Tetris against live gravity. `Fixed k=4` plans 2-piece 4-line **TETRIS!** clears (+4 garbage rows) *until* high-level gravity locks pieces mid-loop; `Elastic Auto-k` stacks 4-line Tetrises when safe and drops to `k=1` fast skimming in the danger zone (or **play Left Board yourself** with Arrow Keys + Space!).
3. **PAC-MAN (1980 Arcade Maze + Original Blinky / Pinky / Inky / Clyde AI):** Authentic 4-ghost target-tile personalities where `k=1` walks into Pinky + Inky pincer traps while `Elastic Auto-k` cruises corridors at `k=1` and runs 4-loop pincer lookahead at intersections.
4. **HYPERBULLET CHESS (`chess.js` Full Legal Chess + 5.0s Clocks):** Every recurrent loop pass burns real milliseconds off a 5-second bullet chess clock—`k=1` never flags on time but blunders into 2-ply forks; `k=4` finds deep tactics but flags on the clock; `Elastic Auto-k` wins both the board and the clock (playable by humans!).
5. **White Circle Search Guardrail + Six Degrees of Wikipedia (`WikiHop`) & Full Research Proposal (`proposal.pdf` + 63 GPU Runs).**

### Run Locally (with Live PyTorch `ContrastiveDecisionHead` Backend)

```bash
just space   # opens http://127.0.0.1:7860
```
