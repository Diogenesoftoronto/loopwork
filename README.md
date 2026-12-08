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

## Reproduce From a Clean Checkout

Nothing here assumes the original authors' machine. `just sync` picks the torch build for the
machine it runs on (NVIDIA CUDA, AMD ROCm, or CPU; force one with `just sync cuda`), and run
metadata records the hardware that actually ran (`LOOPWORK_HOST` or the detected GPU name).

```bash
git clone https://github.com/Diogenesoftoronto/loopwork && cd loopwork
just sync                                   # or: uv sync --group torch-cuda
uv run loopwork reproduce                   # every stage: e0 e3 e5 e6 e7 figures
uv run loopwork reproduce --on modal        # e0/e3/e5 on one Modal H100 in White Circle's Halo 1.3.0 image
uv run loopwork reproduce --quick           # minutes-long smoke of every code path
uv run --group baseten loopwork baseten sandbox-reproduce --ref master   # e6/e7 from a fresh Baseten Sandbox
```

**The judges' rerun** (`run.command` in [`competition/submission.yaml`](competition/submission.yaml)) follows
the Halo rules: from the root of the Halo fork, on the public Halo 1.3.0 image, one NVIDIA GPU, no
tokens, no network, nothing installed. It imports Loopwork from `src/` and uses only torch, numpy,
typer and rich, which the image already ships:

```bash
python experiments/loopwork/scripts/halo_rerun.py          # quick E0/E3/E5, prints the E5 summary as JSON
python experiments/loopwork/scripts/halo_rerun.py --full   # paper scale (~1.25 GPU-hours)
```

**On the public Halo image, unmodified.** Nothing is pip-installed and the image is not rebuilt; Modal
jobs use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` as shipped, with Loopwork on `PYTHONPATH`. No Halo
file is edited either: elastic loop-depth training is a runtime subclass of Halo's `DistributedSFTTrainer`
(`src/loopwork/elastic/halo_patch.py`), run through Halo's own `scripts/training/sft.py` by a launcher that
swaps the trainer in:

```bash
# from the Halo fork root, inside the Halo image
python experiments/loopwork/scripts/elastic_sft.py experiments/loopwork/configs/inkling2-mini-elastic-lora.yaml
torchrun --nproc_per_node 4 experiments/loopwork/scripts/elastic_sft.py \
  experiments/loopwork/configs/inkling2-mini-ep4-expert-lora.yaml --expert_parallel_size=4
uv run loopwork modal ep4 --trainer elastic-sft             # the same EP4 run on 4x H100 on Modal
```

Plain `halo launch sft` refuses these configs because of their `elastic_*` keys; the launcher reads
those keys and passes the rest to Halo unchanged. Details: [`competition/SUBMISSION.md`](competition/SUBMISSION.md).

| Stage | What it re-runs | Where it runs |
|---|---|---|
| `e0` | Looped-transformer loop-scaling + scaling-law suites (seeds 42–44) and dead-fish controls | local GPU/CPU, or Modal H100 (Halo image) |
| `e3` | Projection-sampler benchmark: exact-posterior TV with bootstrap CIs + loop-speculative wall clock | same |
| `e5` | GRPO vs. elastic self-distillation vs. both (seeds 42–44) | same |
| `e6` | 24-scenario `/v1/systemone` decision benchmark (gold option position balanced across slots) | any CPU machine |
| `e7` | 16-scenario zero-shot OOD games suite + shuffled-rule control | any CPU machine |
| `figures` | SVG figures, `paper/proposal.pdf`, Space assets — rebuilt only from `runs/` | any CPU machine |

Providers in e6/e7 run live only when their credentials are set, and are otherwise skipped (never
simulated): `BASETEN_API_KEY` (Baseten Model APIs), `CLM_BASE_URL` (+ `CLM_API_KEY`) for CLM-8B served by stock vLLM +
`clm-serve` (`uv run modal deploy src/loopwork/clm8b_serve.py`), `TYPESAFE_API_KEY`, `SUBQ_API_KEY`.
Modal needs a payment method on file before it runs any GPU, even when credits pay for it.

### Platforms used

| Platform | What we used it for |
|---|---|
| White Circle Halo 1.3.0 | The unmodified container image GPU stages run in on Modal (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`), and its SFT script for elastic training |
| Local AMD RX 6950 XT (ROCm) | The original E0/E3/E5 pilot runs in `runs/` (about 1.25 GPU-hours) |
| Modal | GPU stages of `loopwork reproduce --on modal` (1× H100) and the CLM-8B vLLM server — wired up, not yet run: the workspace needs a card on file for GPUs |
| Baseten Model APIs | Hosted decision models in E6/E7 (`joey-2b`, `elephant-9b`, `mammoth-27b`, `bison-31b`, `groundhog-26b`, `gpt-oss-120b`) |
| Baseten Sandboxes | Clean-checkout reproduction of E6/E7 on a machine we don't control |
| Hugging Face | The public Space (writeup + demos) |
| Railway | research.notorganic.info (code browser, dashboard snapshot) |

Third-party models: Qwen/Qwen3-8B (Apache-2.0) + Contrastive-LM/CLM-v0.1-8B head (Apache-2.0, `contrastive-lm==0.1.0`),
Baseten decision models (via Model APIs).

## Competition GitHub Workflow (Private Now → Public Before Cutoff)

Per Halo's Participant Guide and `AGENTS.md`:
1. **Create `halo-private` via Halo's official `setup.sh`** (installs the `halo-competition` GitHub App so 30-minute branch snapshots establish timestamped idea priority while keeping all code private from competitors until judging concludes):
   ```bash
   curl -fsSL https://raw.githubusercontent.com/whitecircle/halo/competition/competition/setup.sh -o setup.sh
   bash setup.sh   # forks whitecircle/halo (public) + creates halo-private, then opens the GitHub App install page
   ```
2. **Verify `AGENTS.md` hygiene & sync Loopwork + Typst proposal + HF Space into `halo-private`.** This also copies the manifest drafts in [`competition/`](competition/) to the Halo root, keeping the `base_commit` that `setup.sh` wrote:
   ```bash
   uv run loopwork repo-sync /path/to/halo-private
   cd /path/to/halo-private
   git add experiments/loopwork competition/submission.yaml competition/SUBMISSION.md
   git commit -m "Add Loopwork elastic looped transformer suite, Typst proposal, and HF Space"
   git push -u origin work
   ```
3. **Final public submission (before Sat Dec 13, 2026, 11:59 PM PT):** set `final_review: true` in `competition/submission.yaml`, push the exact branch to your public `halo` fork, and switch the HuggingFace model, datasets, and Space to public.
