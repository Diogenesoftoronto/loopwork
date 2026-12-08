---
title: Loopwork Arena · Elastic Looped Transformers
emoji: 🔁
colorFrom: teal
colorTo: red
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Watch k=1..4 looped transformers trade latency for depth live
tags:
  - white-circle-halo
  - looped-transformers
  - inkling-2-mini
  - contrastive-lm
  - system-1
  - guardrails
---

# Loopwork Arena — *How Many Loops Does a Thought Need?*

Interactive visual benchmark and demonstration suite for our **White Circle Halo Competition** entry (**Track `ft-inkling`**, post-training `thinkingmachines/Inkling-2-Mini` on **Halo 1.3.0**, alongside partner tracks for **Modal**, **Baseten**, and **White Circle**).

Instead of printing hundreds of chain-of-thought tokens just to pick one tool, dodge one attack, or block one prompt injection, a **looped transformer** re-runs its middle 12 layers $k$ times silently inside a single forward pass—and scores pre-embedded candidate actions via lightweight **Contrastive Decision Heads** (`Choice`, `Noul`, `Score`).

### Four Interactive Loop-Depth vs. Latency Environments

1. **LoopFighter (Latency vs. Thinking Depth Duel):** Pit `Fixed k=1` (16 ms reflex), `Fixed k=4` (64 ms deep loop), `Elastic Auto-k` (entropy-gated $k \in \{1..4\}$), `Untuned Fixed-k3 @ k=1` (off-depth collapse), or a **Human Player** against each other at 60 FPS. Close-range jabs interrupt slow $k=4$ loops mid-thought; 2-step feints fool shallow $k=1$ reflexes; `Elastic Auto-k` exits at $k=1$ on obvious jabs and loops to $k=4$ on feints.
2. **System-1 Corridor (TypeSafe *Jev*-Inspired 12 Hz Tactical HUD):** Pseudo-3D raycasted corridor and top-down radar driving live `Choice`, `Noul`, and `Score` probability bars at 12 decisions/sec with zero generated tokens.
3. **WikiHop Speedrun (Six Degrees of Wikipedia Race):** Side-by-side wall-clock race across real Wikipedia concept graphs where outgoing links are pre-embedded contrastive action vectors.
4. **Web Search & White Circle Guardrail Router:** Live agentic search router + indirect prompt-injection shield clearing routine queries in 1 loop ($-50\%$ core compute) and escalating ambiguous payloads to 4 loops.

### Run Locally (with Live PyTorch `ContrastiveDecisionHead` Backend)

```bash
uv run python space/app.py --port 7860
```
