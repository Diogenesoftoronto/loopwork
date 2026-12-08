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

## Changes to Halo

None to Halo's source, and none to its image: everything runs on the public
`public.ecr.aws/whitecircle/halo:hopper-1.3.0` as shipped, with no `pip install`, no rebuild and no restart.
All of it lives in `experiments/loopwork/`:

- `src/loopwork/elastic/halo_patch.py`: `DistributedElasticLoopTrainer`, a subclass of
  `halo.trainers.sft.DistributedSFTTrainer` built at import time. Its `compute_loss` samples the loop count k
  for each step and adds self-distillation from the frozen base model at k=3 (adapter disabled, so no second
  copy of the weights).
- `src/loopwork/elastic/launch.py` (entry point `scripts/elastic_sft.py`): moves the `elastic_*` keys out of
  the YAML (Halo's parser refuses unknown keys), loads Halo's own `scripts/training/sft.py`, points its
  `DistributedSFTTrainer` name at the subclass, and calls its `main()`. Everything else (data, LoRA, EP, FSDP,
  checkpointing, logging) is Halo's code path.

Training recipe, from the fork root inside the Halo image:

```bash
# 1 GPU (H200 or another 96 GB+ card): elastic LoRA SFT, and its fixed-k=3 control
python experiments/loopwork/scripts/elastic_sft.py experiments/loopwork/configs/inkling2-mini-elastic-lora.yaml
python experiments/loopwork/scripts/elastic_sft.py experiments/loopwork/configs/inkling2-mini-control-fixedk3.yaml
# 4x H100, EP4
torchrun --nproc_per_node 4 experiments/loopwork/scripts/elastic_sft.py \
  experiments/loopwork/configs/inkling2-mini-ep4-expert-lora.yaml --expert_parallel_size=4
```

`--key=value` overrides after the config go to Halo as usual; `--elastic_<field>=` overrides go to the
trainer. The ft-inkling checkpoint (CLM head on frozen Inkling-2-Mini) needs no Halo change at all:
`cd experiments/loopwork && uv run loopwork modal clm-inkling` runs it on one H100 in the same image.

Checked on the stock image (Modal, CPU): Halo and every Loopwork module import; the launcher finds
`/workspace/scripts/training/sft.py` and the swap takes; Halo's parser accepts the elastic config once the
`elastic_*` keys are removed and refuses it before. `tests/test_elastic_sft_launcher.py` covers the launcher.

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
