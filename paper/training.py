"""Check the numeric training records for the matched comparisons. No model or network required."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parent / "metrics"
ORIGINAL = {"fixed": "control-fixedk3", "elastic": "elastic-lora"}
COUNTS = ("train/num_input_tokens_seen", "train/num_unmasked_output_tokens_seen", "train/learning_rate")


def load_rows(name: str) -> list[dict]:
    raw = LOGS / f"{name}.jsonl"
    packed = raw.with_suffix(".jsonl.gz")
    if packed.is_file():
        with gzip.open(packed, "rt") as stream:
            return [json.loads(line) for line in stream]
    return [json.loads(line) for line in raw.read_text().splitlines()]


def dialogue_runs() -> dict:
    """Pair on seed. Verify the token and learning rate trajectories, not just their final values."""
    result = {}
    for seed in ("42", "43", "44"):
        schedule = None
        pass_schedule = {}
        for arm in ("fixed", "sampled", "elastic"):
            if seed == "42" and arm in ORIGINAL:
                run = "20261209-1629-e2-" + ORIGINAL[arm]
                (validation,) = load_rows("20261209-1916-e2-" + ORIGINAL[arm] + "-eval")
                rows = load_rows(run)
            else:
                name = "control-sampled-no-teacher" if seed == "42" else f"repeat-{arm}-{seed}"
                run = "20261213-2335-e2-" + name
                rows = load_rows(run)
                (validation,) = (r for r in rows if r["step"] == 300 and "train/eval_sft_loss@k1" in r)
            train = [r for r in rows if "train/loss" in r]
            if [r["step"] for r in train] != list(range(1, 301)) or not all(
                math.isfinite(r["train/loss"]) for r in train
            ):
                raise ValueError(f"Missing or invalid training step in {run}")
            current = [tuple(r[k] for k in COUNTS) for r in train]
            if schedule is not None and current != schedule:
                raise ValueError(f"Token or learning rate mismatch in {run}")
            schedule = current
            if "train/student_k" in train[0]:
                depths = [r["train/student_k"] for r in train]
                if (arm == "fixed" and set(depths) != {3}) or not all(1 <= k <= 4 for k in depths):
                    raise ValueError(f"Unexpected training depth in {run}")
                pass_schedule[arm] = depths
            nll = [validation[f"train/eval_sft_loss@k{k}"] for k in range(1, 5)]
            if not all(math.isfinite(loss) and loss > 0 for loss in nll):
                raise ValueError(f"Invalid evaluation loss in {run}")
            (elapsed,) = (r["train/train_runtime"] for r in rows if "train/train_loss" in r)
            result[f"{arm}-{seed}"] = {
                "run": run,
                "minutes": elapsed / 60,
                "input_tokens": int(current[-1][0]),
                "response_tokens": int(current[-1][1]),
                "validation_nats": nll,
            }
        # The two earliest jobs predate per-update depth logging.
        if seed != "42" and pass_schedule["sampled"] != pass_schedule["elastic"]:
            raise ValueError(f"Mean micro-batch depths differ at seed {seed}")
    for arm in ("fixed", "sampled", "elastic"):
        logs = [result[f"{arm}-{seed}"] for seed in ("42", "43", "44")]
        result[arm] = {
            "validation_nats": np.mean([r["validation_nats"] for r in logs], axis=0).tolist(),
            "minutes": float(np.mean([r["minutes"] for r in logs])),
        }
    return result


def decision_run(name: str, weights_sha256: str) -> dict:
    """Replay checkpoint selection using validation loss. No test labels enter this choice."""
    (path,) = LOGS.glob(f"*-e9-control-{name}*-lora-*.json")
    record = json.loads(path.read_text())
    stats = record["train"]
    if record["checkpoint_sha256"] != weights_sha256 or stats["n_micro"] != 1923 or stats["total_steps"] != 240:
        raise ValueError(f"Training schedule or checkpoint mismatch in {path.name}")
    cfg = record["e2e_config"]
    expected = [3] if name == "fixed" else [1, 2, 3, 4]
    if cfg["seed"] != 0 or cfg["train_ks"] != expected or cfg["lr_backbone"] != 3e-4:
        raise ValueError("Unexpected training recipe")
    best = stats["evals"][0]
    for i, check in enumerate(stats["evals"]):
        if check["step"] != 20 * i or not math.isfinite(check["val/head_nll"]):
            raise ValueError("Missing decision validation record")
        if check["val/head_nll"] < best["val/head_nll"] - 1e-4:
            best = check
    if best["step"] != stats["best_step"] or best["val/head_nll"] != stats["best_val_head_nll"]:
        raise ValueError("Validation selection mismatch")
    return {
        "run": record["run_id"],
        "best_step": stats["best_step"],
        "halvings": stats["halvings"],
        "validation_nats": stats["best_val_head_nll"],
        "last_check": stats["evals"][-1]["step"],
        "minutes": record["elapsed_s"] / 60,
    }
