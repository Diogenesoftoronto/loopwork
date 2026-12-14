"""Check the public E7 snapshot without contacting the hosted services."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
spec = importlib.util.spec_from_file_location("deadlines", PAPER / "deadlines.py")
assert spec is not None and spec.loader is not None
deadlines = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deadlines)


def test_hosted_deadlines() -> None:
    report = json.loads((PAPER / "results.json").read_text())
    data = json.loads((PAPER / "deadlines.json").read_text())
    assert deadlines.score(data, report) == {
        # No time limit, then one tick at 12, 10 and 8 Hz.
        "baseten-joey-2b": (7, 7, 7, 7),
        "baseten-elephant-9b": (12, 9, 12, 12),
        "baseten-mammoth-27b": (14, 0, 8, 14),
        "baseten-bison-31b": (14, 6, 13, 14),
        "baseten-groundhog-26b": (14, 6, 13, 13),
        "baseten-cot-120b": (7, 0, 0, 0),
        "subq-snap": (16, 0, 13, 16),
    }
    assert min(r["latency_ms"] for r in data["calls"]["subq-snap"]) == 85.92
    source = ROOT / "runs" / data["run"] / "ood_details.json"
    if source.exists():
        assert deadlines.extract(report, json.loads(source.read_text())) == data


def test_inclusive_limits_use_full_tick() -> None:
    rows = [{"correct": True, "latency_ms": ms} for ms in (83.33, 83.34, 100, 100.01, 125, 125.01)]
    rows.append({"correct": False, "latency_ms": 1})
    assert deadlines.counts(rows) == (6, 1, 3, 5)


def test_rejects_missing_or_duplicate_calls() -> None:
    report = json.loads((PAPER / "results.json").read_text())
    data = json.loads((PAPER / "deadlines.json").read_text())
    rows = data["calls"]["subq-snap"]
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="Unexpected scenarios"):
        deadlines.score(data, report)
    del data["calls"]["subq-snap"]
    with pytest.raises(ValueError, match="endpoints"):
        deadlines.score(data, report)
