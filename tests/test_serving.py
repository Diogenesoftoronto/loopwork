"""Offline checks for live navigation, transport overhead and the public archive."""

from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


@pytest.fixture()
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(PAPER))
    return importlib.import_module("serving")


def test_live_records_and_summaries(audit):
    result = audit.summary()
    assert result == json.loads((PAPER / "serving.json").read_text())
    for game in ("doom", "quake"):
        task = result[game]
        assert task["controls"]["steer"]["successes"] == 9
        assert task["controls"]["forward"]["successes"] == 3
        assert task["controls"]["random"]["successes"] == 0
        for location in ("colocated", "remote"):
            expected = 72 if game == "quake" and location == "colocated" else 108
            assert sum(m["n"] for model in task[location].values() for m in model.values()) == expected
    assert set(result["quake"]["dialogue"]) == {"fixed"}
    assert set(result["doom"]["dialogue"]) == {"fixed", "sampled"}
    assert set(result["code"]) == {"elastic", "decision"}
    for arm in ("base", "elastic", "decision"):
        for s in result["bench"][arm].values():
            assert s["n"] == 48 and s["both"] <= min(s["right"], s["within"])
            assert s["server"]["mean"] + s["overhead"]["mean"] == pytest.approx(s["return"]["mean"])
    for arm in result["code"]:
        for s in result["code"][arm].values():
            assert s["n"] == 400


def test_movement_validation_and_pairing(audit):
    r = audit.read("doom-controls")["rows"][0]
    steps = audit.check_trial(r)
    assert len(steps) == len(r["steps"])
    changed = copy.deepcopy(r)
    changed["steps"][0][audit.STEP.index("order")] = "0000"
    with pytest.raises(ValueError, match="order"):
        audit.check_trial(changed)
    changed = copy.deepcopy(r)
    changed["steps"][0][audit.STEP.index("applied_at")] = None
    with pytest.raises(ValueError, match="Expired"):
        audit.check_trial(changed)
    changed = copy.deepcopy(r)
    changed["success"] = not r["success"]
    with pytest.raises(ValueError, match="goal"):
        audit.check_trial(changed)


def test_shuffle_is_reversed_before_keypress(audit):
    r = audit.read("doom-elastic")["rows"][0]
    steps = audit.check_trial(r)
    assert all(int(s["order"][s["choice"]]) == s["request"] for s in steps)
    r["steps"][0][audit.STEP.index("request")] = (steps[0]["request"] + 1) % 4
    with pytest.raises(ValueError, match="served choice"):
        audit.check_trial(r)


def test_rpc_output_drops_source_text(tmp_path, audit):
    in_file = tmp_path / "code-test.json"
    output = tmp_path / "score.json.gz"
    row: dict[str, object] = {k: 0 for k in audit.RPC}
    row.update(worker="abc", ping_worker="abc", prompt="do not export", options=["private"])
    in_file.write_text(json.dumps({"meta": {"worker": "abc", "unneeded": "private"}, "rows": [row]}))
    audit.pack_file(in_file, output)
    result = json.loads(audit.gzip.decompress(output.read_bytes()))
    assert result["meta"] == {"worker": "abc"}
    assert "private" not in str(result) and "prompt" not in result["columns"]
    assert result["rows"] == [[0] * len(audit.RPC)]


def test_decision_and_input_are_different_clocks(audit):
    run = audit.navigation("colocated/doom-elastic", "doom", "elastic", audit.DEPTHS)["2"]
    assert (run["queries"], run["late"], run["expired"]) == (451, 0, 3)
    assert run["choices_by_position"] == [9, 253, 143, 46]
    assert run["input_event"] == "first_tick"
    assert run["input_within"] == 4
    assert run["pose_to_input_ms"]["median"] == pytest.approx(3 * 1000 / 35)
    assert run["input_ms"]["median"] > 1000 / 12 > run["ready"]["median"]
    quake = audit.navigation("quake-elastic", "quake", "elastic", audit.DEPTHS)["2"]
    assert quake["input_event"] == "console_ack"
    assert quake["late"] == quake["queries"] == 174
    assert quake["successes"] == 9


def test_reject_changed_waypoint_or_delayed_ack(audit):
    row = audit.read("quake-elastic")["rows"][0]
    changed = copy.deepcopy(row)
    changed["goal"][0] += 1
    with pytest.raises(ValueError, match="Waypoint"):
        audit.check_trial(changed)
    row["steps"][0][audit.STEP.index("applied_at")] = 8_000_001
    with pytest.raises(ValueError, match="timestamp"):
        audit.check_trial(row)
