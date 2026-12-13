"""Paired public-code comparisons. No private examples or predictions are exported."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data/decisions/e9"
DEPTHS = ("1", "2", "3", "4")


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def paired(delta: np.ndarray, repos: list[str]) -> dict:
    """Resample whole repositories with replacement and recompute the item-weighted gain."""
    names = sorted(set(repos))
    ids = np.array([names.index(repo) for repo in repos])
    sizes = np.bincount(ids)
    sums = np.bincount(ids, weights=delta)
    samples = np.random.default_rng(0).integers(len(names), size=(10000, len(names)))
    effects = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    low, high = np.quantile(effects * 100, [0.025, 0.975])
    return {
        "delta_pp": float(delta.mean() * 100),
        "cluster_interval_pp": [float(low), float(high)],
        "by_repo_pp": dict(zip(names, (100 * sums / sizes).tolist(), strict=True)),
        "positive_repos": int((sums > 0).sum()),
    }


def order_summary(raw: dict, repos: list[str]) -> dict:
    if raw["seeds"] != [42, 43, 44] or len(repos) != 400 or len(repos) != raw["n"] or len(set(repos)) != 8:
        raise ValueError("Incomplete order evaluation")
    scores = {}
    for name in ("base", "elastic"):
        if set(raw["scores"][name]) != set(map(str, raw["seeds"])):
            raise ValueError(f"Unexpected seed set for {name}")
        per_seed = []
        for seed in raw["seeds"]:
            if set(raw["scores"][name][str(seed)]) != set(DEPTHS):
                raise ValueError(f"Unexpected depth set for {name}, seed {seed}")
            depths = []
            for k in DEPTHS:
                row = raw["scores"][name][str(seed)][k]
                hits = row["hits"]
                if len(hits) != raw["n"] or set(hits) - {"0", "1"} or hits.count("1") != row["correct"]:
                    raise ValueError(f"Inconsistent hits for {name}, seed {seed}, depth {k}")
                depths.append(list(map(int, hits)))
            per_seed.append(depths)
        scores[name] = np.array(per_seed)
        if not np.isclose(scores[name].mean() * 100, raw["accuracy_pct"][name]):
            raise ValueError(f"{name} mean does not match score file")
    result = {}
    for i, k in enumerate((*DEPTHS, "mean")):
        b, a = [v[:, i] if k != "mean" else v.mean(axis=1) for v in scores.values()]
        result[k] = {
            "base_pct": float(b.mean() * 100),
            "elastic_pct": float(a.mean() * 100),
            "base_by_seed_pct": (b.mean(axis=1) * 100).tolist(),
            "elastic_by_seed_pct": (a.mean(axis=1) * 100).tolist(),
            "base_always_correct": int((b == 1).all(axis=0).sum()),
            "elastic_always_correct": int((a == 1).all(axis=0).sum()),
            **paired((a - b).mean(axis=0), repos),
        }
    return result


POSITION = "0123456789abcdefghijklmnopqrstuvwxyz"


def audit(runs: dict, e9: dict) -> dict:
    """Check every displayed E9 test accuracy and Brier score against the saved prediction files."""
    chosen = {arm: runs[group]["latest"] for arm, group in e9["chosen"].items()}
    train = records(DATA / "items_train.jsonl")

    def prompt(q):
        return q["head"], tuple(q["options"])

    train_prompts = set(map(prompt, train))
    repo_by_id = {r["id"]: r["meta"]["repo"] for r in records(DATA / "examples_test_real.jsonl")}
    report = {"train": len(train), "val": len(records(DATA / "items_val.jsonl")), "sets": {}}
    for split in ("test_synth", "test_hf", "test_real", "bench"):
        questions = records(DATA / f"items_{split}.jsonl")
        overlaps = len(train_prompts.intersection(map(prompt, questions)))
        if overlaps:
            raise ValueError(f"Training prompt overlap in {split}")
        result = {
            "n": len(questions),
            "exact_prompt_overlaps": overlaps,
            "uniform_accuracy": sum(1 / len(q["keys"]) for q in questions) / len(questions),
            "task_counts": dict(Counter(q["task"] for q in questions)),
            "sha256": hashlib.sha256((DATA / f"items_{split}.jsonl").read_bytes()).hexdigest(),
        }
        report["sets"][split] = result
        hit_vectors = {}
        picks = {}
        for key, cells in e9[split].items():
            arm, sc = key.split(".")
            for k, metrics in cells.items():
                path = chosen[arm] / "preds" / f"{split}.{sc}.k{k}.jsonl"
                hits, brier, chosen_at = [], 0.0, []
                for q, r in zip(questions, records(path), strict=True):
                    if (q["id"], q["q"]) != (r["id"], r["q"]):
                        raise ValueError(f"Item order mismatch in {path}")
                    p = [r["p"], 1 - r["p"]] if "p" in r else [r["probs"][name] for name in q["keys"]]
                    hits.append(int(p.index(max(p)) == q["gold"]))
                    chosen_at.append(p.index(max(p)))
                    brier += sum((val - (j == q["gold"])) ** 2 for j, val in enumerate(p))
                if (
                    len(hits) != metrics["n"]
                    or abs(sum(hits) / len(hits) - metrics["acc"]) > 1e-6
                    or abs(brier / len(hits) - metrics["brier"]) > 1e-6
                ):
                    raise ValueError(f"Score mismatch in {path}: {sum(hits)} hits, {metrics}")
                hit_vectors[key, k] = np.array(hits)
                picks[key, k] = chosen_at
        if split in ("test_real", "bench"):
            # Position of the chosen option per question (0 = listed first), one base-36 digit each, so the
            # report can count how often a model answers by position instead of by content.
            result["gold"] = "".join(POSITION[q["gold"]] for q in questions)
            result["choices"] = {f"{key}.k{k}": "".join(POSITION[i] for i in v) for (key, k), v in picks.items()}
        if split == "bench":
            result["ids"] = [q["id"] for q in questions]
            result["suites"] = [q["family"] for q in questions]
        if split == "test_real":
            repos = [repo_by_id[q["id"]] for q in questions]
            result["repo_counts"] = dict(Counter(repos))
            result["repo_order"] = repos
            result["hits"] = {f"{key}.k{k}": "".join(map(str, v)) for (key, k), v in hit_vectors.items()}
            result["paired"] = {}
            for k in range(1, 5):
                base = hit_vectors["base.bare", k]
                after = hit_vectors["lora.head_elastic", k]
                result["paired"][k] = {
                    "base_correct": int(sum(base)),
                    "lora_head_correct": int(sum(after)),
                    "gains": int((after > base).sum()),
                    "losses": int((after < base).sum()),
                    **paired(after - base, repos),
                }
            result["by_task_k3"] = {}
            for task in sorted(result["task_counts"]):
                mask = np.array([q["task"] == task for q in questions])
                result["by_task_k3"][task] = {key: int(h[mask].sum()) for (key, k), h in hit_vectors.items() if k == 3}
        if split == "bench":
            result["letter_hits_k3"] = {
                task: sum(
                    int(h) for q, h in zip(questions, hit_vectors["base.bare", 3], strict=True) if q["task"] == task
                )
                for task in result["task_counts"]
            }
    return report
