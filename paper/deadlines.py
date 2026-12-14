"""Recompute correct replies within a single control tick on the 16 E7 scenarios.

    python paper/deadlines.py           # verify and score the published calls
    python paper/deadlines.py --export  # refresh from the original E7 run

Times are the recorded HTTP round trips in milliseconds. No endpoint is called.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE / "deadlines.json"
RATES = (12, 10, 8)


def hosted(results: dict) -> dict:
    rows = {
        row["provider_id"]: row
        for row in results["e7"]["summaries"]
        if row["provider_id"].startswith(("baseten-", "subq-"))
    }
    if len(rows) != 7 or not all(row["live"] for row in rows.values()):
        raise ValueError("Expected seven live E7 endpoints")
    return rows


def extract(results: dict, details: dict) -> dict:
    """Keep only the fields needed to reproduce the deadline comparison."""
    if details["summaries"] != results["e7"]["summaries"]:
        raise ValueError("The E7 run differs from the report")
    calls = {}
    for provider in hosted(results):
        rows = details["per_item"][provider]
        if any(row["correct"] != (row["pred"] == row["gold"]) for row in rows):
            raise ValueError(f"Inconsistent answer key for {provider}")
        calls[provider] = [{key: row[key] for key in ("id", "correct", "latency_ms")} for row in rows]
    return {"run": results["e7"]["run"], "calls": calls}


def counts(rows: list[dict]) -> tuple[int, ...]:
    """Count correct answers with no limit, then at 12, 10 and 8 Hz, including ties."""
    times = [row["latency_ms"] for row in rows if row["correct"]]
    return (len(times), *(sum(ms * hz <= 1000 for ms in times) for hz in RATES))


def score(data: dict, results: dict) -> dict[str, tuple[int, ...]]:
    summaries = hosted(results)
    if data["run"] != results["e7"]["run"] or data["calls"].keys() != summaries.keys():
        raise ValueError("Wrong E7 run or endpoints")
    bench = results["audit"]["sets"]["bench"]
    ids = [i for i, suite in zip(bench["ids"], bench["suites"], strict=True) if suite == "e7"]
    scores = {}
    for provider, summary in summaries.items():
        rows = data["calls"][provider]
        if len(set(ids)) != 16 or [row["id"] for row in rows] != ids:
            raise ValueError(f"Unexpected scenarios for {provider}")
        times = [row["latency_ms"] for row in rows]
        if not all(math.isfinite(ms) and ms > 0 for ms in times) or not all(
            isinstance(row["correct"], bool) for row in rows
        ):
            raise ValueError(f"Invalid observation for {provider}")
        scores[provider] = counts(rows)
        if (
            scores[provider][0] / len(rows) != summary["overall_acc"]
            or round(statistics.median(times), 2) != summary["p50_latency_ms"]
        ):
            raise ValueError(f"Accuracy or latency mismatch for {provider}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Regenerate deadlines.json from the original run")
    args = parser.parse_args()
    report = json.loads((HERE / "results.json").read_text())
    if args.export:
        source = HERE.parent / "runs" / report["e7"]["run"] / "ood_details.json"
        snapshot = extract(report, json.loads(source.read_text()))
    else:
        snapshot = json.loads(SNAPSHOT.read_text())
    totals = score(snapshot, report)
    if args.export:
        SNAPSHOT.write_text(json.dumps(snapshot, indent=2) + "\n")
    print(f"{'Endpoint':<24}  Right   12 Hz   10 Hz    8 Hz")
    for name, values in totals.items():
        print(f"{name:<24}", *(f"{value:7d}" for value in values))
