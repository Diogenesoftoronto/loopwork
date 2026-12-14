"""Train the fixed-three-pass E9 control or its matched sampled-depth counterpart on one H200.

Run with `uv run python scripts/decision_control.py`. Add --sampled for the paired run. Requires the existing halo-runs
volume with the original E9 inputs and cached Inkling weights. No test data is read.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import modal

from loopwork.cloud import _ENV, HALO_TAG, MOUNT, RUNS, VOLUME_NAME
from loopwork.schema import new_run_id

REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
TRAIN_KS = (3,)
DATA_HASHES = {
    "train": "f87077e19138f4bc972ba5f8d97d149df4d4eed63493f84fc5e1da17c896abad",
    "val": "7efc7b63306840e0d2fed42f752479e2a883d81944ee50712903597ccaa1161a",
}
app = modal.App("loopwork-e9-fixed-k3")
volume = modal.Volume.from_name(VOLUME_NAME, version=2)
image = modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}").entrypoint([]).env(_ENV)
# Only the training code and its imports. All weights and data stay on the volume.
for module in ("schema", "models", "data/schema", "elastic/config", "elastic/sampler", "clm/decision"):
    rel = f"loopwork/{module}.py"
    image = image.add_local_file(Path(__file__).resolve().parents[1] / "src" / rel, f"/workspace/{rel}")


def fixed_config():
    from loopwork.clm.decision import E2EConfig

    return E2EConfig(mode="lora", lr_backbone=3e-4, epochs=3.0, eval_every=20, seed=0)


def train_fixed(model, **kwargs):
    """Restrict only the micro-batch draw in this isolated process. Validation still uses (1, 4)."""
    from loopwork.clm import decision

    with patch.object(decision, "KS", TRAIN_KS):
        return decision.train_e2e(model, **kwargs)


@app.function(
    image=image,
    gpu="H200",
    volumes={MOUNT: volume},
    cpu=8,
    memory=131072,
    timeout=5900,
    max_containers=1,
    retries=0,
    serialized=True,
    include_source=False,
)
def train_control(run_id: str, sampled: bool = False) -> dict:
    import torch

    from loopwork.clm.decision import SpanHead, Tok, load_items, prepare_backbone, train_e2e
    from loopwork.models import load_mini
    from loopwork.schema import RunMeta, RunWriter

    start = time.monotonic()
    data = Path(MOUNT) / "data/decisions/e9"
    for split, expected in DATA_HASHES.items():
        if hashlib.sha256((data / f"items_{split}.jsonl").read_bytes()).hexdigest() != expected:
            raise ValueError(f"E9 {split} differs from the original run")
    train = load_items(data, "train")
    val = load_items(data, "val")
    cfg = fixed_config()
    config = {**asdict(cfg), "train_ks": (1, 2, 3, 4) if sampled else TRAIN_KS}
    device = torch.cuda.get_device_name()
    if "H200" not in device or torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected one H200, got {device}")
    meta = RunMeta(
        run_id,
        "E9",
        "train",
        "modal-H200",
        config={
            "e2e_config": config,
            "revision": REVISION,
            "sha256": DATA_HASHES,
            "n": {"train": len(train), "val": len(val)},
            "device": device,
        },
        tags=["e9", "decision-mix", "lora", "control:sampled" if sampled else "control:fixed-k3"],
        notes="Seeded initialization with validation and selection at k=1 and 4 in both arms.",
    )
    checkpoint = Path(MOUNT) / "checkpoints" / run_id / "e2e.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=False)
    with RunWriter(Path(RUNS), meta) as writer:
        print(f"{run_id} training on {device} with {len(train)} items and {len(val)} validation items", flush=True)
        model, tokenizer = load_mini(local_files_only=True, revision=REVISION)
        tk = Tok.make(tokenizer)
        hidden = model.lm_head.weight.shape[1]
        torch.manual_seed(cfg.seed)
        model, params, count = prepare_backbone(model, cfg)
        if count != 7_716_864:
            raise RuntimeError(f"Unexpected number of trainable backbone weights: {count}")
        head = SpanHead(hidden).to(next(model.parameters()).device)

        def log(step: int, **metrics: float) -> None:
            writer.log(step, **metrics)
            if step % 5 == 0:
                print(
                    f"step={step} elapsed={time.monotonic() - start:.0f}s val={metrics.get('val/head_nll')}", flush=True
                )
            if step % cfg.eval_every == 0:
                volume.commit()

        train_fn = train_e2e if sampled else train_fixed
        result = train_fn(model, tk=tk, head=head, train=train, val=val, cfg=cfg, params=params, log=log)
        if result["total_steps"] != 240 or result["n_micro"] != 1923:
            raise RuntimeError("Unexpected E9 training schedule")
        state = {"head": head.state_dict(), "head_cfg": head.cfg, "backbone": [p.detach().cpu() for p in params]}
        torch.save(state, checkpoint)
        summary = {
            "run_id": run_id,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "trainable_backbone_params": count,
            "e2e_config": config,
            "train": result,
            "elapsed_s": round(time.monotonic() - start),
        }
        writer.artifact("evals/e9_summary.json", summary)
    volume.commit()
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampled", action="store_true")
    args = parser.parse_args()
    label = "sampled" if args.sampled else "fixed-k3"
    run_id = new_run_id(f"e9-control-{label}-lora-{uuid4().hex[:8]}")
    with modal.enable_output(), app.run(detach=True):
        call = train_control.spawn(run_id, args.sampled)
        print(f"run={run_id} call={call.object_id}", flush=True)
