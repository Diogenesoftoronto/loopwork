# Loopwork — *How Many Loops Does a Thought Need?*

**Turning a Looped Transformer into an Elastic-Speed Decision Engine on White Circle's Halo 1.3.0**

Competition repository for the **White Circle Halo Competition**:
- **Primary Post-Training Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`, 26.4B looped MoE)
- **Partner Tracks:** **Modal**, **Baseten**, and **White Circle**

---

## Key Documents & Interactive Demos

- **Plain-English Research Proposal (Typst + PDF):**
  - Source: [`paper/main.typ`](paper/main.typ) & [`paper/template.typ`](paper/template.typ)
  - Compiled PDF: [`paper/proposal.pdf`](paper/proposal.pdf) (regenerate anytime with `just paper`)
- **Interactive HuggingFace Space (`space/`):**
  - Launch locally with live PyTorch `ContrastiveDecisionHead`: `just space` (or `uv run loopwork space --port 7860`)
  - Deployable directly as a zero-cold-start HuggingFace Space (`space/README.md`, `space/index.html`, `space/arena.js`, `space/app.py`):
    1. **LoopFighter Duel** — 60 FPS tactical fighting game pitting `Fixed k=1` (16 ms reflex) vs. `Fixed k=4` (64 ms deep read) vs. `Elastic Auto-k` vs. Human player.
    2. **System-1 Corridor** — TypeSafe *Jev*-inspired 12 Hz 3D corridor & radar driving `Choice`, `Noul`, and `Score` probability bars with zero generated tokens.
    3. **WikiHop Speedrun** — Six Degrees of Wikipedia wall-clock race over pre-embedded link vectors.
    4. **Web Search & White Circle Guardrail Router** — 1-loop fast clearance on clean turns (`-50%` core compute) with automatic 4-loop escalation on indirect prompt injections and reward-hacking attempts.
- **Live Experiment & Dead-Fish Dashboard (`src/loopwork/dashboard/`):**
  - `just dash` (`http://127.0.0.1:8765`) — tails `runs/*/metrics.jsonl` and flags any treatment overlapping its negative control's 95% bootstrap CI.

---

## Quickstart Commands

```bash
just check          # ruff lint + format check, ty typecheck, pytest suite
just paper          # regenerate SVG plots from runs/, compile paper/proposal.pdf, sync space/assets
just space          # serve Loopwork Arena HF Space locally on http://127.0.0.1:7860
just dash           # serve live training & dead-fish run dashboard on http://127.0.0.1:8765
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
