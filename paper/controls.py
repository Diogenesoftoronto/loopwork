"""Rebuild the follow-up analyses from aligned public correctness vectors and request times.

The original Halo rerun is immutable. In particular, no seed or scoring method is
selected based on these additional measurements.
"""

from __future__ import annotations

import json
import re
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
from evidence import paired
from partial_scores import summary as matched_scores
from training import decision_run, dialogue_runs

HERE = Path(__file__).resolve().parent
DATA = HERE / "controls"
SEEDS = ("42", "43", "44")
DEPTHS = ("1", "2", "3", "4")
ARMS = ("fixed", "sampled", "elastic")


def read(stem: str) -> dict:
    return json.loads((DATA / f"{stem}.json").read_text())


def vector(bits: str, n: int) -> np.ndarray:
    if len(bits) != n or set(bits) - {"0", "1"}:
        raise ValueError("Invalid or incomplete hit vector")
    return np.array(list(bits), dtype=int)


def matrix(scores: dict, key: str) -> np.ndarray:
    """Returns answer order x depth x question. The inner index always identifies the same question."""
    if set(scores) != set(SEEDS) or any(set(rows) != set(DEPTHS) for rows in scores.values()):
        raise ValueError("Incomplete or unexpected answer-order/depth grid")
    return np.array([[vector(scores[s][k][key], 400) for k in DEPTHS] for s in SEEDS])


def check_run(run: dict, original: dict) -> None:
    if any(run[key] != original[key] for key in ("items_sha256", "revision", "hardware")):
        raise ValueError("Different items, model revision or hardware")
    if not re.fullmatch(r"[0-9a-f]{64}", run["weights_sha256"]):
        raise ValueError("Missing checkpoint digest")


def describe(x: np.ndarray) -> dict:
    """Accept a single run or a stack of runs. Always pool orders, never call them new questions."""
    a = x.reshape(-1, 4, 400)
    return {
        "pct": (100 * a.mean(axis=(0, 2))).tolist(),
        "mean": 100 * float(x.mean()),
        "by_order": (100 * x.reshape(-1, 3, 4, 400).mean(axis=(0, 3))).tolist(),
        "correct": a.sum(axis=(0, 2)).tolist(),
        "all": int(a.all(axis=(0, 1)).sum()),
    }


def contrast(before: np.ndarray, after: np.ndarray, repos: list[str]) -> dict:
    if before.shape != after.shape or before.shape[-1] != len(repos):
        raise ValueError("Expected paired item outcomes")
    diff = (after - before).reshape(-1, len(repos))
    by_item = diff.sum(axis=0) / len(diff)
    result = paired(by_item, repos)
    # Avoid counting a tie as a win due to cancellation of thirds in floating point.
    result["positive_repos"] = sum(v > 1e-9 for v in result["by_repo_pp"].values())
    return {
        **result,
        "gains": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "trials": int(diff.size),
    }


def mixed_budget(fixed: np.ndarray, elastic: np.ndarray, repos: list[str]) -> dict:
    """Expected accuracy when a random fraction of prompts must stop one pass early.

    Preselect one checkpoint. Use the better of k=1,2 for the short budget and k=1,2,3
    otherwise, selecting one constant depth per budget independently of the question.
    The paper shows the k=2 vs k=3 case after checking which depths each model prefers.
    """

    def endpoints(x):
        a = x.reshape(-1, 4, len(repos)).mean(axis=0)
        order = [int(np.argmax(a[:k].mean(axis=1))) for k in (2, 3)]
        return [k + 1 for k in order], a[order]

    k_fixed, f = endpoints(fixed)
    k_elastic, e = endpoints(elastic)
    short, long = (e - f).mean(axis=1)

    # Example workload, selected post hoc, 20% short budgets independent of prompt.
    def mix(x):
        return 0.2 * x[0] + 0.8 * x[1]

    return {
        "fixed_depths": k_fixed,
        "elastic_depths": k_elastic,
        "crossing_pct": float(-100 * long / (short - long)) if long < 0 < short else None,
        "fixed_pct": float(100 * mix(f).mean()),
        "elastic_pct": float(100 * mix(e).mean()),
        "difference": paired(mix(e - f), repos),
    }


def original_controls(original: dict, repos: list[str]) -> dict:
    """Published models, the original training seed and the same three answer orders."""
    base, elastic = (matrix(original["scores"][key], "hits") for key in ("base", "elastic"))
    fixed, decision = read("fixed-42"), read("decision")
    for run in (fixed, decision):
        check_run(run, original)
    f = matrix(fixed["scores"], "letters")
    d = matrix(decision["scores"], "letters")
    head = matrix(decision["scores"], "head")
    return {
        "base": describe(base),
        "fixed": describe(f),
        "elastic": describe(elastic),
        "decision": describe(d),
        "head": describe(head),
        "fixed_over_base": contrast(base, f, repos),
        "elastic_over_fixed": contrast(f, elastic, repos),
        "mixed_budget": mixed_budget(f, elastic, repos),
        "two_over_native": contrast(base[:, 2], d[:, 1], repos),
        "third_pass": contrast(d[:, 1], d[:, 2], repos),
        "third_head": contrast(head[:, 1], head[:, 2], repos),
    }


def timed(rows: dict, n: int, gold: np.ndarray, counts: np.ndarray) -> dict:
    output = {}
    for policy, row in rows.items():
        ms = np.array(row["ms"])
        depth = np.array(list(row["depth"]), dtype=int)
        hits = vector(row["hits"], n)
        choices = np.array([int(c, 16) for c in row["choices"]])
        if (
            choices.shape != (n,)
            or np.any(choices >= counts)
            or ms.shape != (n,)
            or not (np.isfinite(ms) & (ms > 0)).all()
            or not np.array_equal(choices == gold, hits)
        ):
            raise ValueError("Invalid timings or decisions")
        if depth.shape != (n,) or set(row["depth"]) - set(policy.split("-")):
            raise ValueError("Unexpected exit depth")
        out = {
            "n": n,
            "correct": int(hits.sum()),
            "pct": float(hits.mean() * 100),
            "mean": float(ms.mean()),
            "median": float(np.median(ms)),
            "p95": float(np.quantile(ms, 0.95)),
            "on_time": int((ms * 12 <= 1000).sum()),
            "correct_on_time": int(((ms * 12 <= 1000) & (hits == 1)).sum()),
        }
        if "-" in policy:
            early = depth == int(policy[0])
            stock = np.array([int(rows[str(k)]["choices"][i], 16) for i, k in enumerate(depth)])
            # A blind comparison sends the same *fraction* on, without knowing which examples were hard.
            # Expected accuracy is exact under uniform sampling of that many examples without replacement.
            blind = early.mean() * vector(rows[policy[0]]["hits"], n) + (~early).mean() * vector(rows["3"]["hits"], n)
            out.update(
                random_pct=float(100 * blind.mean()),
                random_gain_pp=float(100 * (hits - blind).mean()),
                exits=int(early.sum()),
                mismatches=int((stock != choices).sum()),
                exit_correct=int(hits[early].sum()),
                continued_correct=int(hits[~early].sum()),
                mean_calls=float(np.where(early, 12 + 12 * depth, 54).mean()),
            )
        output[policy] = out
    return output


def blind_frontier(code: dict, budget: float) -> dict | None:
    """Best expected score from a question-independent lottery over the four fixed depths.

    Both cost and accuracy are linear in the mixture. An optimum has at most two nonzero
    weights. Use actual observed mean request time, with no intermediate read overhead.
    This is a descriptive comparison chosen on these data, not a held-out routing policy.
    """
    candidates = []
    for a, b in product(DEPTHS, repeat=2):
        low, high = code[a], code[b]
        if low["mean"] > budget or (a != b and high["mean"] <= budget):
            continue
        p = 0 if a == b else (budget - low["mean"]) / (high["mean"] - low["mean"])
        candidates.append(
            {
                "depths": [a, b],
                "fraction_at_second": p,
                "mean": (1 - p) * low["mean"] + p * high["mean"],
                "pct": (1 - p) * low["pct"] + p * high["pct"],
            }
        )
    return max(candidates, key=lambda c: c["pct"], default=None)


def timing(original: dict, audit: dict) -> dict:
    bench = audit["bench"]
    game_keys = [(i, int(g)) for i, g, s in zip(bench["ids"], bench["gold"], bench["suites"], strict=True) if s == "e7"]

    # Map the original key to its new position under the public scorer's shuffle.
    keys = json.loads((DATA / "timing_keys.json").read_text())
    if keys["items_sha256"] != original["items_sha256"] or len(keys["questions"]) != 400:
        raise ValueError("Wrong timing keys")
    if len({(i, q) for i, q, _ in keys["questions"]}) != 400:
        raise ValueError("Repeated question key")
    code_gold = []
    for (item, question, count), key in zip(keys["questions"], audit["test_real"]["gold"], strict=True):
        if not 2 <= count <= 12:
            raise ValueError("Invalid number of choices")
        order = list(range(count))
        Random(f"42/{item}/{question}").shuffle(order)
        code_gold.append(order.index(int(key, 36)))
    data = {}
    for arm, sha in (
        ("base", None),
        ("elastic", original["adapter_sha256"]),
        ("decision", read("decision")["weights_sha256"]),
    ):
        run = read("time-" + arm)
        if any(run[k] != original[k] for k in ("revision", "items_sha256", "hardware")) or run["weights_sha256"] != sha:
            raise ValueError("Timing checkpoint mismatch")
        if run["game_ids"] != [i for i, _ in game_keys] or run["bench_sha256"] != bench["sha256"]:
            raise ValueError("Wrong game inputs")
        if run["order_seed"] != 42 or run["threshold"] != 0.9 or run["repeats"] != 5:
            raise ValueError("Timing protocol mismatch")
        policies = set(DEPTHS) if arm == "base" else {*DEPTHS, "1-3", "2-3"}
        if set(run["code"]) != policies or set(run["games"]) != policies:
            raise ValueError("Incomplete timing policies")
        code = timed(run["code"], 400, np.array(code_gold), np.array([q[2] for q in keys["questions"]]))
        games = timed(run["games"], 80, np.array([g for _, g in game_keys] * 5), np.full(80, 4))
        for policy in policies:
            c = code[policy]
            c["saving_pct"] = 100 * (1 - c["mean"] / code["3"]["mean"])
            if "-" in policy:
                frontier = blind_frontier(code, c["mean"])
                c["blind"] = frontier
                if frontier is not None:
                    c["over_blind_pp"] = c["pct"] - frontier["pct"]
                hits = vector(run["code"][policy]["hits"], 400)
                c["vs_three"] = contrast(vector(run["code"]["3"]["hits"], 400), hits, audit["test_real"]["repo_order"])
                c["vs_early"] = contrast(
                    vector(run["code"][policy[0]]["hits"], 400), hits, audit["test_real"]["repo_order"]
                )
        data[arm] = {"code": code, "games": games}
    return data


def graphs(original: dict, audit: dict) -> dict:
    bench = audit["bench"]
    games = [(i, int(g)) for i, g, s in zip(bench["ids"], bench["gold"], bench["suites"], strict=True) if s == "e7"]
    data = {}
    for arm, sha in (
        ("base", None),
        ("elastic", original["adapter_sha256"]),
        ("decision", read("decision")["weights_sha256"]),
    ):
        run = read("graph-" + arm)
        if (
            run["revision"] != original["revision"]
            or run["hardware"] != original["hardware"]
            or run["weights_sha256"] != sha
        ):
            raise ValueError("Graph checkpoint mismatch")
        if run["bench_sha256"] != bench["sha256"] or run["game_ids"] != [i for i, _ in games] or run["repeats"] != 5:
            raise ValueError("Unexpected game set or repeats")
        if len(run["tokens"]) != 16 or run["padded"] != 32 * ((max(run["tokens"]) + 31) // 32):
            raise ValueError("Wrong graph size")
        if set(run["scores"]) != set(DEPTHS):
            raise ValueError("Incomplete graph sweep")
        result = {}
        gold = np.array([key for _, key in games] * 5)
        for k, row in run["scores"].items():
            pred = np.array(list(row["choices"]), dtype=int)
            ms = np.array(row["ms"])
            reference = np.array(list(row["eager_choices"]), dtype=int)
            eager_ms = np.array(row["eager_ms"])
            if (
                pred.shape != (80,)
                or reference.shape != (16,)
                or ms.shape != (80,)
                or eager_ms.shape != (16,)
                or np.any(pred > 3)
                or np.any(reference > 3)
                or not all((np.isfinite(t) & (t > 0)).all() for t in (ms, eager_ms))
            ):
                raise ValueError("Bad graph timing data")
            same = pred == np.tile(reference, 5)
            correct = pred == gold
            result[k] = {
                "median": float(np.median(ms)),
                "p95": float(np.quantile(ms, 0.95)),
                "mean": float(ms.mean()),
                "right": int(correct.sum()),
                "within": int((ms * 12 <= 1000).sum()),
                "both": int((correct & (ms * 12 <= 1000)).sum()),
                "mismatches": int((~same).sum()),
                "padded_eager_median": float(np.median(eager_ms)),
                "padded_eager_right": int((reference == gold[:16]).sum()),
            }
        data[arm] = {"padded": run["padded"], "scores": result}
    return data


def summary(results: dict, original: dict) -> dict:
    audit = results["audit"]["sets"]
    repos = audit["test_real"]["repo_order"]
    matched = matched_scores(original)
    return {
        "first": original_controls(original, repos),
        "training": {
            "dialogue": dialogue_runs(),
            "fixed": decision_run("fixed", matched["weights_sha256"]["decision-fixed"]),
            "sampled": decision_run("sampled", matched["weights_sha256"]["decision-sampled"]),
        },
        "matched": matched,
        "timing": timing(original, audit),
        "graphs": graphs(original, audit),
    }


if __name__ == "__main__":
    result = summary(
        json.loads((HERE / "results.json").read_text()), json.loads((HERE / "order_eval.json").read_text())
    )
    (HERE / "controls.json").write_text(json.dumps(result, indent=2) + "\n")
