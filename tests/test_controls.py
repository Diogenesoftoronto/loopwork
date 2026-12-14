"""Verify the follow-up evidence without needing model weights or a GPU."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


@pytest.fixture()
def controls(monkeypatch):
    monkeypatch.syspath_prepend(str(PAPER))
    return importlib.import_module("controls")


def test_original_checkpoints_and_grids(controls):
    original = json.loads((PAPER / "order_eval.json").read_text())
    report = json.loads((PAPER / "results.json").read_text())
    first = controls.original_controls(original, report["audit"]["sets"]["test_real"]["repo_order"])
    assert sum(first["fixed"]["correct"]) == 2468
    assert first["elastic_over_fixed"]["positive_repos"] == 8
    assert first["elastic_over_fixed"]["delta_pp"] == pytest.approx(100 * (3253 - 2468) / 4800)
    assert first["decision"]["correct"][1] == 1063
    assert first["two_over_native"]["gains"] - first["two_over_native"]["losses"] == 80
    assert first["mixed_budget"]["crossing_pct"] == pytest.approx(100 * 40 / (40 + 267))
    assert first["mixed_budget"]["fixed_depths"] == first["mixed_budget"]["elastic_depths"] == [2, 3]
    bad = controls.read("fixed-42")
    bad["items_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Different items"):
        controls.check_run(bad, original)
    bad["scores"]["42"]["1"]["letters"] = "2" * 400
    with pytest.raises(ValueError, match="vector"):
        controls.matrix(bad["scores"], "letters")
    del bad["scores"]["43"]
    with pytest.raises(ValueError, match="grid"):
        controls.matrix(bad["scores"], "letters")


def test_all_followup_files(controls):
    original = json.loads((PAPER / "order_eval.json").read_text())
    report = json.loads((PAPER / "results.json").read_text())
    report_controls = json.loads((PAPER / "controls.json").read_text())
    assert controls.summary(report, original) == report_controls
    for key in ("fixed", "sampled", "elastic"):
        block = report_controls["matched"]["dialogue"][key]
        assert len(block["runs"]) == 3
        assert len(block["pct"]) == 3
        assert block["mean"] == pytest.approx(np.mean([r["mean"] for r in block["runs"]]))
    expected = [original["scores"]["elastic"]["42"][str(k)]["hits"].count("1") for k in (1, 2, 3)]
    assert report_controls["matched"]["dialogue"]["elastic"]["runs"][0]["correct"] == expected
    assert report_controls["first"]["elastic"]["mean"] == pytest.approx(3253 / 4800 * 100)


def test_exit_mismatch_and_deadline_count(controls):
    rows = {
        "1": {"hits": "100", "choices": "011", "depth": "111", "ms": [40, 41, 42]},
        "3": {"hits": "110", "choices": "001", "depth": "333", "ms": [90, 91, 92]},
        "1-3": {"hits": "111", "choices": "000", "depth": "133", "ms": [20, 1000 / 12, 83.34]},
    }
    counts = np.full(3, 2)
    metrics = controls.timed(rows, 3, np.zeros(3), counts)["1-3"]
    assert metrics["correct"] == 3 and metrics["correct_on_time"] == 2
    assert metrics["exits"] == metrics["mismatches"] == 1
    assert metrics["mean_calls"] == (24 + 54 + 54) / 3
    assert metrics["random_pct"] == pytest.approx(100 * (1 / 3 * 1 / 3 + 2 / 3 * 2 / 3))
    rows["1-3"]["hits"] = "110"
    with pytest.raises(ValueError, match="decisions"):
        controls.timed(rows, 3, np.zeros(3), counts)
    rows["1-3"]["choices"] = "002"
    with pytest.raises(ValueError, match="decisions"):
        controls.timed(rows, 3, np.zeros(3), counts)


def test_blind_comparison_allows_nonadjacent_depths(controls):
    rows = {str(i): {"mean": i * 50, "pct": v} for i, v in enumerate([30, 50, 90, 70], start=1)}
    assert controls.blind_frontier(rows, 49) is None
    mix = controls.blind_frontier(rows, 100)
    assert mix["depths"] == ["1", "3"]
    assert mix["fraction_at_second"] == 0.5 and mix["pct"] == 60
    assert controls.blind_frontier(rows, 200)["pct"] == 90


def test_timing_keys_from_public_items(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    scorer = importlib.import_module("eval_inkling")
    keys = json.loads((PAPER / "controls/timing_keys.json").read_text())
    assert keys["items_sha256"] == scorer.ITEMS_SHA
    items = ROOT / "data/decisions/e9/items_test_real.jsonl"
    if items.exists() and scorer.digest(items) == scorer.ITEMS_SHA:
        questions = [scorer.Item.from_json(line) for line in items.read_text().splitlines()]
        assert keys["questions"] == [[q.id, q.q, len(q.options)] for q in questions]


def test_collector_never_overwrites_results(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    collect = importlib.import_module("collect_control")
    data = {name: {"result": name} for name in ("base", "elastic", "decision")}
    out = tmp_path / "time-decision.json"
    out.write_text("keep")
    with pytest.raises(FileExistsError):
        collect.save_results(tmp_path, "time", data)
    assert out.read_text() == "keep" and not (tmp_path / "time-base.json").exists()
    paths = collect.save_results(tmp_path, "graph", data)
    assert [json.loads(path.read_text()) for path in paths] == list(data.values())
