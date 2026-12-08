# Submission

<!-- DRAFT. `loopwork repo-sync <halo-private>` copies this to <halo-private>/competition/SUBMISSION.md.
Keep it in step with competition/submission.yaml: state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: baseten, modal, white-circle
- Team lead: @Diogenesoftoronto
- Branch of the public fork that holds the final code: work

## What changed and why

Loopwork adds elastic loop depth to looped transformers: the loop count k is sampled during training, so at
inference one model answers fast at k=1 or spends more loops at k=4. On Halo it adds elastic-depth LoRA SFT
with zero-extra-VRAM self-distillation for Inkling-2-Mini (`experiments/loopwork/configs/inkling2-mini-elastic-lora.yaml`,
`experiments/loopwork/src/loopwork/elastic/halo_patch.py`). Small-model experiments test the idea first: loop
scaling and controls (E0), a projection sampler that spends extra loops only where they change the answer
(E3), and GRPO against elastic self-distillation (E5).

## Result

<!-- Fill from result.* in submission.yaml once the numbers are final. -->

## How to reproduce

```bash
python experiments/loopwork/scripts/halo_rerun.py
```

One NVIDIA GPU (measured on H100), no network or tokens, only packages in the Halo 1.3.0 image. It runs the
quick scale of E0, E3 and E5 and prints the E5 summary as JSON. `--full` runs the paper scale. The provider
benchmarks (E6/E7) need API credentials and run separately: `uv run loopwork reproduce --stages e6,e7`, or
`uv run --group baseten loopwork baseten sandbox-reproduce --stages e6,e7` in a Baseten Sandbox.

## What it builds on

Halo 1.3.0 (White Circle). Third-party models used for comparison only: Baseten Model APIs and
Contrastive-LM/CLM-v0.1-8B on Qwen/Qwen3-8B.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Open items before final_review: true

- Run `loopwork modal clm-inkling` (CLM head on frozen Inkling-2-Mini vs bare Inkling; needs a Modal GPU,
  i.e. a card on file), publish the heads, and fill finetune.* and result.*.
- Publish the X post (finetune.post) and the scrubbed trajectories.

## Acknowledgment

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
