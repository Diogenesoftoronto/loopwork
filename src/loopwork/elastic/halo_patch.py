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
            super().__init__(*args, **kwargs)

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: int | None = None,
        ) -> Any:
            del num_items_in_batch
            step = int(getattr(self.state, "global_step", 0))
            if model.training:
                student_k = self._pass_schedule.sample(step, self._micro_step)
                self._micro_step += 1
            else:
                student_k = self.elastic_config.teacher_passes

            extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask", "labels")}
            out = elastic_step_loss(
                model,
                inputs["input_ids"],
                inputs["labels"],
                self.elastic_config,
                student_k,
                attention_mask=inputs.get("attention_mask"),
                extra_forward_kwargs=extra or None,
            )
            if hasattr(self, "store_batch_metrics"):
                mode = "train" if model.training else "eval"
                self.store_batch_metrics(
                    {
                        f"sft_loss@k{student_k}": out.sft,
                        f"distill_loss@k{student_k}": out.distill,
                        "student_k": out.total.new_tensor(float(student_k)),
                    },
                    mode,
                    inputs["labels"].size(0),
                )
            return (out.total, None) if return_outputs else out.total

    return DistributedElasticLoopTrainer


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
