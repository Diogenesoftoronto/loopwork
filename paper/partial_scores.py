"""Recover completed 400-question cells without inventing per-question outcomes.

Run this file to print the balanced comparison from the bundled evidence. With
--histories DIR it prints the sanitized count file from the scorer's console logs.
Training seeds and answer-order seeds are independent axes.
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "controls"
N = 400
SEEDS = (42, 43, 44)
ARMS = ("fixed", "sampled", "elastic")
GRID = list(product(SEEDS, (1, 2, 3, 4)))
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ITEMS = "c415c667b7fb6ed8e019450b228593b603506ee928ec9926f9f79745edad6fed"
# The scorer emits one line per fully evaluated cell, in GRID order. Bind the
# checkpoint label and expected prefix length before looking at any success counts.
INTERRUPTED = {
    "elastic-43": ("e2-repeat-elastic-43/checkpoint-300", 10),
    "elastic-44": ("e2-repeat-elastic-44/checkpoint-300", 3),
    "sampled-42": ("e2-mini-ctrl-sampled-no-teacher/checkpoint-300", 11),
    "decision-fixed": ("20261213-2335-e9-control-fixed-k3-lora-87b6cc10/e2e.pt", 7),
    "decision-sampled": ("20261213-2343-e9-control-sampled-lora-72394100/e2e.pt", 1),
}
# SHA-256 of adapter_model.safetensors for each dialogue run and e2e.pt for
# each decision run. Pin the run identity even if two files get interchanged.
WEIGHTS = {
    "fixed-42": "16e20b2c77c47e77336aa84bfb2b24bed8c0291709a9f1ff8cfb5e278a229bed",
    "fixed-43": "8ce96306af2decbc8d569126ffb641549462be44afb604afbab31d99f6661b2f",
    "fixed-44": "875db546457a42ceb3e6fba83355ba51fed734c9ece0eec768862ee66574d443",
    "sampled-42": "d293eb2f89a764d1aa90515d609163195ce615b9d8fbd05ff461a24dd8c4ef85",
    "sampled-43": "ae50b7e3d746a8da5e6ab32e7043e6dcf1bba3e04acb9c33dab0b07415f736e9",
    "sampled-44": "203dba0ae35073c9b641e9f207bef160431d70b9673bd714289ff3024809b1a1",
    "elastic-42": "5899db222dcbf5d2fcc50e000f13c44e27a8e929da6648cc8892397c7273944f",
    "elastic-43": "5c82f34baf12a19f68ef4618036dc55b1e245b01b788d5eee4b66c934f4f5725",
    "elastic-44": "dbabca43a320de3af1cbe554f1a3d68e9a722130c5d76a034d100f6412681aa6",
    "decision-fixed": "bdb65ceb873c2c53d0089ef93991a1ab85d3b9ce78a6ff15e794a48ac57c963d",
    "decision-sampled": "5b0c75b410d6fd71802ce848713389ca955e8decc193b3064697e8b4989f555c",
}
LINE = re.compile(r"(\S+) (\d+) (\d+) \{'letters': (\d+)(?:, 'head': (\d+))?\}")


def parse_history(name: str, text: str) -> dict:
    suffix, length = INTERRUPTED[name]
    scores = {}
    cells = []
    for line in text.splitlines():
        match = LINE.fullmatch(line.strip())
        if not match:
            continue
        path, order, depth, letters, head = match.groups()
        if not path.endswith("/" + suffix):
            raise ValueError(f"Unexpected checkpoint for {name}")
        cells.append((int(order), int(depth)))
        cell = {"letters": int(letters)}
        if head is not None:
            cell["head"] = int(head)
        scores.setdefault(order, {})[depth] = cell
    if cells != GRID[:length]:
        raise ValueError(f"Missing, duplicated or unexpected completed cells for {name}")
    validate_counts(name, scores)
    return scores


def validate_counts(name: str, scores: dict) -> None:
    keys = {"letters", "head"} if name.startswith("decision-") else {"letters"}
    expected = {(str(o), str(k)) for o, k in GRID[: INTERRUPTED[name][1]]}
    if {(o, k) for o, row in scores.items() for k in row} != expected or not all(scores.values()):
        raise ValueError(f"Wrong coverage for {name}")
    for order, depth in expected:
        cell = scores[order][depth]
        if set(cell) != keys or any(type(v) is not int or not 0 <= v <= N for v in cell.values()):
            raise ValueError(f"Invalid count or scorer for {name}")


def extract(histories: Path) -> dict:
    runs = {}
    for name in INTERRUPTED:
        scores = parse_history(name, (histories / f"history-{name}.txt").read_text())
        runs[name] = {"weights_sha256": WEIGHTS[name], "scores": scores}
    return {"n": N, "items_sha256": ITEMS, "revision": REVISION, "runs": runs}


def _full(name: str, original: dict) -> dict:
    if name == "elastic-42":
        scores, key = original["scores"]["elastic"], "hits"
        fingerprint = original["adapter_sha256"]
    else:
        run = json.loads((DATA / f"{name}.json").read_text())
        if any(run[k] != original[k] for k in ("items_sha256", "revision", "hardware")):
            raise ValueError(f"Mismatched evaluation for {name}")
        scores, key = run["scores"], "letters"
        fingerprint = run["weights_sha256"]
    if fingerprint != WEIGHTS[name]:
        raise ValueError(f"Wrong checkpoint for {name}")
    if set(scores) != set(map(str, SEEDS)) or any(set(row) != set("1234") for row in scores.values()):
        raise ValueError(f"Incomplete hit grid for {name}")
    counts = {}
    for order, depth in GRID:
        cell = scores[str(order)][str(depth)]
        bits = cell[key]
        if not isinstance(bits, str) or len(bits) != N or set(bits) - {"0", "1"}:
            raise ValueError(f"Invalid hit vector for {name}")
        correct = bits.count("1")
        if key == "hits" and correct != cell["correct"]:
            raise ValueError(f"Wrong total for {name}")
        counts.setdefault(str(order), {})[str(depth)] = {"letters": correct}
    return counts


def _describe(correct: list[int], n: int) -> dict:
    return {"correct": correct, "pct": [100 * c / n for c in correct], "mean": 100 * sum(correct) / (n * len(correct))}


def summary(original: dict | None = None, *, partial: dict | None = None) -> dict:
    """Use only cells observed for every compared run. No imputation or paired intervals."""
    if original is None:
        original = json.loads((HERE / "order_eval.json").read_text())
    if partial is None:
        partial = json.loads((DATA / "partial.json").read_text())
    for source in (original, partial):
        if source["n"] != N or source["items_sha256"] != ITEMS or source["revision"] != REVISION:
            raise ValueError("Unexpected questions or evaluation revision")
    if original["seeds"] != list(SEEDS) or set(partial["runs"]) != set(INTERRUPTED):
        raise ValueError("Unexpected answer orders or checkpoint set")
    counts, completed = {}, {}
    for name, run in partial["runs"].items():
        if run["weights_sha256"] != WEIGHTS[name]:
            raise ValueError(f"Wrong checkpoint for {name}")
        validate_counts(name, run["scores"])
        counts[name] = run["scores"]
        completed[name] = sum(len(row) for row in run["scores"].values())
    labels = [f"{a}-{s}" for a, s in product(ARMS, SEEDS)]
    for name in labels:
        if name not in counts:
            counts[name] = _full(name, original)

    def overlap(names):
        return [(o, k) for o, k in GRID if all(str(k) in counts[name].get(str(o), {}) for name in names)]

    common = overlap(labels)
    if common != [(42, 1), (42, 2), (42, 3)]:
        raise ValueError("Expected complete dialogue coverage at order 42, depths 1 through 3")
    dialogue = {}
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            scores = counts[f"{arm}-{seed}"]
            correct = [scores[str(o)][str(k)]["letters"] for o, k in common]
            runs.append({"seed": seed, **_describe(correct, N)})
        totals = [sum(col) for col in zip(*(r["correct"] for r in runs), strict=True)]
        dialogue[arm] = {**_describe(totals, N * len(runs)), "runs": runs}

    decision = []
    for o, k in overlap(("decision-fixed", "decision-sampled")):
        row = {a: counts[f"decision-{a}"][str(o)][str(k)] for a in ("fixed", "sampled")}
        decision.append({"order": o, "depth": k, **row})
    return {
        "n": N,
        "orders": [42],
        "depths": [1, 2, 3],
        "train_seeds": list(SEEDS),
        "dialogue": dialogue,
        "decision": decision,
        "completed": completed,
        "weights_sha256": dict(WEIGHTS),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.histories) if args.histories else summary(), indent=2))
