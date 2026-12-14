"""Independent checks of the movement students, landmark calls and objective events."""

import gzip
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_recorded_levels_match_imitation_policies(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from paper import levels

    report = levels.summary()
    assert report == json.loads((ROOT / "paper/levels.json").read_text())
    assert report["students"]["elastic-2"]["threshold"] == 21
    assert report["students"]["elastic-2"]["test_hits"] == 88
    assert report["doom"]["elastic-2/3"]["exit_s"] == pytest.approx(1292 / 35)
    assert report["doom"]["elastic-2/1"]["exit_s"] is None
    assert report["local"]["label-43"]["calls"] == 18
    assert report["local"]["label-43"]["steps"] == 401
    assert sum(r["exit_s"] is not None for r in report["local"].values()) == 1
    for k, arm in [(3, "elastic-3"), (2, "decision-2")]:
        assert all(report["quake"][f"long-{k}-{i}"]["winner"] == arm for i in (1, 2, 3))
    assert sum(r["moves"] for name, r in report["quake"].items() if name.startswith("long-")) == 1236


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for the game replay")
def test_doom_cpu_choices_reach_exit_from_archive(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    from scripts import level_doom, steering_student

    with gzip.open(ROOT / "paper/levels.json.gz", "rt") as stream:
        record = json.load(stream)["local"]["label-43"]

    def choose(label, i):
        row = record["calls"][i - 1]
        assert label == row["label"]
        return {"picked": row["order"][row["choice"]]}

    result = level_doom.run(
        steering_student.policy("elastic", 2), out=tmp_path, name="replay", choose=choose, render=False
    )
    assert result["status"] == "finished"
    assert result["exit_frame"] == record["exit"]
    assert len(result["decisions"]) == record["steps"]
    assert [e["frame"] for e in result["door_crossings"]] == record["doors"]
    assert result["events"][-1]["kind"] == "intermission"


def test_native_competition_and_indie_game_records(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from paper.episodes import summary

    results = summary()
    gate = results["deathmatch"]["q3dm1"]
    assert [r["score"] for r in gate.values()] == [3, 2, 0, 0]
    assert sum(r["calls"] for r in gate.values()) == 1812
    assert sum(r["slot_counts"][3] for r in gate.values()) == 1799
    assert gate["loopwork-auto"]["four_pass"] == 450
    yard = results["deathmatch"]["q3dm17"]
    assert [r["score"] for r in yard.values()] == [1, 0, 0, 1]
    assert sum(r["calls"] for r in yard.values()) == 1829
    assert all(r["slot_counts"] is None for r in yard.values())
    for key, expected in (("underrun", [2, 3]), ("magnet_blocks", [1, 2])):
        assert [sum(r["success"] for r in results[key][p].values()) for p in ("inkling", "rule")] == expected
