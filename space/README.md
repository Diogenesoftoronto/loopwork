---
title: Loopwork Arena · Quake DM, Real DOOM, Tetris, Pac-Man & Chess
emoji: 🕹️
colorFrom: teal
colorTo: red
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Pit Loopwork, SubQ Snap, TypeSafe Jev & Baseten models in Quake DM & DOOM
tags:
  - white-circle-halo
  - quake
  - doom
  - looped-transformers
  - inkling-2-mini
  - systemone
  - guardrails
---

# Loopwork Arena — *Looping, Fast and Slow: Turning a Looped MoE into an Elastic-Speed Decision Engine*

Interactive multi-model combat arena, nostalgic arcade, and `/v1/systemone` benchmark for our **White Circle Halo Competition** entry (**Track `ft-inkling`**, post-training `thinkingmachines/Inkling-2-Mini` on **Halo 1.3.0**, plus partner tracks for **Modal**, **Baseten**, and **White Circle**).

Instead of writing hundreds of chain-of-thought tokens just to dodge one railgun slug or drop one tetromino, an **elastic looped transformer** re-runs its middle 12 layers $k \in \{1..4\}$ times silently inside one forward pass—exiting at $k=1$ on clear System-1 reflexes and escalating to $k=3\text{--}4$ on multi-hop tactical traps via `/v1/systemone` (`Choice`, `Noul`, `Score`).

### Multi-Model Decision Arena + Five Nostalgic Classics + Built-In Video Recorder

1. **QUAKE DEATHMATCH ARENA (`DM4: The Bad Place` — 4-Model Free-For-All & 1v1 Duel):** Pit **4 different decision models simultaneously** (`Loopwork Elastic Auto-k`, `Baseten Mammoth-27B`, `Baseten Elephant-9B`, `Baseten Joey-2B`, `TypeSafe Jev 1.14`, `SubQ Snap 1.3`, `GPT-OSS-120B CoT`, or **Human WASD+Mouse**) in a 3D raycasted Quake Arena with **Railgun**, **Rocket Launcher**, **Lightning Gun**, and **3× Quad Damage**, where each model's real `ms` latency physically delays its aim and dodging—plus an ELO tournament runner and 1-click **Record Match Video (`.webm`)**!
2. **REAL DOOM (1993 — `linuxdoom-1.10` WebAssembly + Shareware `doom1.wad` Episode 1 *Knee-Deep in the Dead*):** Play real 1993 DOOM E1M1 in your browser, or select `Loopwork Auto-k`, `TypeSafe Jev`, `SubQ Snap`, or `Baseten Mammoth-27B / Joey-2B` to drive our **12 Hz System-1 Autopilot** reading live WASM RAM (`players[0]`) + framebuffer threat sectors.
3. **itch.io NOVELTY OOD (`UNDERRUN` 3D WebGL + 4 MIT Indie/Jam Games):** Play Dominic Szablewski's MIT-licensed 3D WebGL cyber-dungeon shooter *UNDERRUN* with live `/v1/systemone` autopilot, and inspect strict contamination-free zero-shot performance on *MAGNET BLOCKS*, *POCKET DIMENSIONS RL* (7DRL), and *CARD Q*.
3. **TETRIS Versus Battle (1989 Link-Cable 2-Player Garbage Duel):** Real 10×20 7-bag SRS Versus Tetris against live gravity (`k=1` vs. `k=4` vs. `Elastic Auto-k` or Human!).
4. **PAC-MAN (1980 Arcade Maze + Original Blinky / Pinky / Inky / Clyde AI):** Authentic 4-ghost target-tile personalities testing 1-loop reflexes vs. 4-loop pincer lookahead.
5. **HYPERBULLET CHESS (`chess.js` Full Legal Chess + 5.0s Clocks), White Circle Guardrail, WikiHop & Research Proposal (`proposal.pdf`).**

### Run Locally (with Live `/v1/systemone` Connections to Baseten, SubQ Snap & TypeSafe Jev)

```bash
export BASETEN_API_KEY="..."    # optional: enables live Baseten Joey/Elephant/Mammoth/Bison
export SUBQ_API_KEY="..."       # optional: enables live SubQ Snap 1.3
export TYPESAFE_API_KEY="..."   # optional: enables live TypeSafe Jev 1.14
just space                      # opens http://127.0.0.1:7860
```
