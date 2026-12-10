"""Halo 1.3.0 integration for elastic loop-depth self-distillation.

Applied at runtime on the unmodified public Halo image: no Halo source edits, no image rebuild.
`scripts/elastic_sft.py` runs Halo's own `scripts/training/sft.py` with this trainer swapped in.

  * `build_elastic_trainer_cls()` lazily subclasses `halo.trainers.sft.DistributedSFTTrainer`
    so importing `loopwork.elastic` works outside Halo's Docker image too.
  * `RunSchemaCallback` streams Halo trainer logs directly into `loopwork.schema.RunWriter`,
    including per-pass `@k<n>` metrics so our live dashboard and marimo notebooks work out of the box.
"""

from __future__ import annotations

import importlib
from typing import Any

from loopwork.elastic.config import ElasticLoopConfig
from loopwork.elastic.loss import elastic_step_loss
from loopwork.elastic.sampler import PassSchedule
from loopwork.schema import RunWriter

#: Depths every E2 eval sweeps, so the fixed-k=3 control is measured at the same k as the elastic treatment.
EVAL_PASSES = (1, 2, 3, 4)


def build_elastic_trainer_cls(elastic_config: ElasticLoopConfig | None = None) -> type[Any]:
    """Return `DistributedElasticLoopTrainer(DistributedSFTTrainer)`. Requires Halo on PYTHONPATH.

    `elastic_config` binds a default, so the class can stand in for `DistributedSFTTrainer` in a script that
    constructs it without knowing about elastic depth (see `scripts/elastic_sft.py`)."""
    sft_mod = importlib.import_module("halo.trainers.sft")
    base_cls: type[Any] = sft_mod.DistributedSFTTrainer
    bound = elastic_config

    class DistributedElasticLoopTrainer(base_cls):
        """SFT + zero-extra-VRAM loop-depth self-distillation for looped backbones (Inkling-2-Mini)."""

        LOSS_IS_OWN_MEAN = True
        LOSS_READS_LOGITS = True

        def __init__(self, *args: Any, elastic_config: ElasticLoopConfig | None = None, **kwargs: Any) -> None:
            cfg = elastic_config or bound
            if cfg is None:
                raise TypeError("DistributedElasticLoopTrainer needs elastic_config (or one bound at build time)")
            self.elastic_config = cfg
            self._pass_schedule = PassSchedule(cfg)
            self._micro_step = 0
            self._loop_metrics: dict[str, dict[str, list[float]]] = {"train": {}, "eval": {}}
            self._forced_pass: tuple[int, int, dict[str, Any]] | None = None  # (k, n_passes, teacher cache)
            super().__init__(*args, **kwargs)

        def training_step(self, model: Any, inputs: dict[str, Any], num_items_in_batch: Any = None) -> Any:
            """`all_passes`: one Halo training step per depth on the same micro-batch, each loss scaled by 1/len(passes).

            Mathematically identical to summing the per-depth losses into one backward, but only one depth's autograd
            graph is alive at a time (four simultaneous k=1..4 graphs OOM'd at ~137 GiB/GPU under EP4). Halo's FSDP2
            window handling supports several backwards per micro-batch (one extra reduce-scatter each on the window's
            last micro-batch). Every rank runs the same depth sequence, so DeepEP collectives stay symmetric."""
            cfg = self.elastic_config
            if cfg.step_mode != "all_passes" or len(cfg.passes) == 1:
                return super().training_step(model, inputs, num_items_in_batch)
            cache: dict[str, Any] = {}
            count_tokens = (
                self._accumulate_unmasked_output_tokens if hasattr(self, "_accumulate_unmasked_output_tokens") else None
            )
            total = None
            try:
                for i, k in enumerate(cfg.passes):
                    self._forced_pass = (k, len(cfg.passes), cache)
                    if i == 1 and count_tokens is not None:
                        self._accumulate_unmasked_output_tokens = lambda *_a, **_k: None  # count the batch once
                    loss = super().training_step(model, inputs, num_items_in_batch)
                    total = loss if total is None else total + loss
            finally:
                self._forced_pass = None
                if count_tokens is not None:
                    self.__dict__.pop("_accumulate_unmasked_output_tokens", None)
            return total

        def _record(self, metrics: dict[str, Any], mode: str, weight: int) -> None:
            """Accumulate per-depth scalars until the next `log` (Halo's trainer has no `store_batch_metrics`)."""
            bucket = self._loop_metrics[mode]
            for key, val in metrics.items():
                acc = bucket.setdefault(key, [0.0, 0.0])
                acc[0] += float(val) * weight
                acc[1] += weight

        def log(self, logs: dict[str, Any], *args: Any, **kwargs: Any) -> None:
            mode = "eval" if any(k.startswith("eval_") for k in logs) else "train"
            prefix = "eval_" if mode == "eval" else ""
            for key, (total, n) in _world_sums(self._loop_metrics[mode]).items():
                if n:
                    logs[f"{prefix}{key}"] = total / n
            self._loop_metrics[mode] = {}
            super().log(logs, *args, **kwargs)

        def train(self, *args: Any, **kwargs: Any) -> Any:
            """With `LOOPWORK_EVAL_FROM=<checkpoint dir>`: load that LoRA adapter and only run the eval sweep."""
            import os

            ckpt = os.environ.get("LOOPWORK_EVAL_FROM")
            if not ckpt:
                return super().train(*args, **kwargs)
            from peft import set_peft_model_state_dict  # ty: ignore[import-not-found]  # Halo image only
            from safetensors.torch import load_file
            from transformers.trainer_utils import TrainOutput

            state = load_file(os.path.join(ckpt, "adapter_model.safetensors"))
            res = set_peft_model_state_dict(self.model, state)
            unexpected = list(getattr(res, "unexpected_keys", []) or [])
            if unexpected:
                raise RuntimeError(f"adapter keys not in model: {unexpected[:5]} (+{len(unexpected) - 5})")
            print(f"[loopwork] eval-only: loaded {len(state)} adapter tensors from {ckpt}", flush=True)
            metrics = self.evaluate()
            return TrainOutput(global_step=int(self.state.global_step), training_loss=0.0, metrics=metrics)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: int | None = None,
        ) -> Any:
            del num_items_in_batch
            import dataclasses

            step = int(getattr(self.state, "global_step", 0))
            cfg, scale, cache = self.elastic_config, 1.0, None
            if self._forced_pass is not None and model.training:
                student_k, n_passes, cache = self._forced_pass
                cfg, scale = dataclasses.replace(cfg, step_mode="sampled_k"), 1.0 / n_passes
            elif model.training:
                student_k = self._pass_schedule.sample(step, self._micro_step)
                self._micro_step += 1
            else:
                student_k = self.elastic_config.teacher_passes

            extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "labels")}
            out = elastic_step_loss(
                model,
                inputs["input_ids"],
                inputs["labels"],
                cfg,
                student_k,
                attention_mask=inputs.get("attention_mask"),
                extra_forward_kwargs=extra or None,
                teacher_cache=cache,
            )
            if scale != 1.0:
                out = dataclasses.replace(out, total=out.total * scale)
            self._record(
                {
                    f"sft_loss@k{student_k}": out.sft,
                    f"distill_loss@k{student_k}": out.distill,
                    "student_k": float(student_k),
                },
                "train" if model.training else "eval",
                inputs["labels"].size(0),
            )
            return (out.total, None) if return_outputs else out.total

        def prediction_step(
            self,
            model: Any,
            inputs: dict[str, Any],
            prediction_loss_only: bool,
            ignore_keys: list[str] | None = None,
        ) -> tuple[Any, None, None]:
            """Loss-only eval that also measures held-out SFT loss at every elastic depth.

            HF's default `prediction_step` slices `outputs[1:]` for logits, but `compute_loss` returns no
            model outputs (logits are consumed chunk-wise to avoid [N, vocab] fp32 planes). Every rank runs the
            same depth sequence, so DeepEP collectives stay symmetric under EP."""
            import dataclasses

            import torch

            del prediction_loss_only, ignore_keys
            inputs = self._prepare_inputs(inputs)
            extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "labels")}
            per_k_cfg = dataclasses.replace(self.elastic_config, step_mode="sampled_k")
            teacher_total = None
            metrics: dict[str, Any] = {}
            with torch.no_grad():
                for k in sorted({*EVAL_PASSES, *self.elastic_config.passes, self.elastic_config.teacher_passes}):
                    out = elastic_step_loss(
                        model,
                        inputs["input_ids"],
                        inputs["labels"],
                        per_k_cfg,
                        k,
                        attention_mask=inputs.get("attention_mask"),
                        extra_forward_kwargs=extra or None,
                    )
                    metrics[f"sft_loss@k{k}"] = out.sft
                    metrics[f"distill_loss@k{k}"] = out.distill
                    if k == self.elastic_config.teacher_passes:
                        teacher_total = out.total
            self._record(metrics, "eval", inputs["labels"].size(0))
            assert teacher_total is not None
            return teacher_total.detach(), None, None

    return DistributedElasticLoopTrainer


def _world_sums(bucket: dict[str, list[float]]) -> dict[str, list[float]]:
    """COLLECTIVE under torch.distributed: sum each metric's (weighted total, weight) over ranks.

    Under DP/EP every rank sees a different shard of the eval set, so rank 0 alone would log a quarter of it.
    Keys are unioned across ranks first, so a rank that never saw a depth still joins the same all-reduce."""
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return bucket
    gathered: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, sorted(bucket))
    keys = sorted({k for ks in gathered for k in ks})
    if not keys:
        return {}
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    vals = torch.tensor([bucket.get(k, [0.0, 0.0]) for k in keys], dtype=torch.float64, device=device)
    dist.all_reduce(vals)
    return {k: [float(t), float(n)] for k, (t, n) in zip(keys, vals.tolist(), strict=True)}


def make_run_schema_callback(writer: RunWriter) -> Any:
    """A `transformers.TrainerCallback` that forwards every log dict into `RunWriter`."""
    from transformers import TrainerCallback

    class RunSchemaCallback(TrainerCallback):
        def on_log(
            self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any
        ) -> None:
            del args, control, kwargs
            if not logs:
                return
            scalars = {
                (k if "/" in k else f"train/{k}"): float(v)
                for k, v in logs.items()
                if isinstance(v, int | float) and k != "epoch"
            }
            if scalars:
                writer.log(int(state.global_step), **scalars)

    return RunSchemaCallback()
