"""Offline checks for the public evidence, scorer and Halo submission."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_module(rel: str):
    path = ROOT / rel
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_manifest() -> dict:
    # In a Halo checkout the two submission files live at the root of the fork.
    local = ROOT / "competition/submission.yaml"
    return yaml.safe_load((local if local.is_file() else ROOT.parents[1] / "competition/submission.yaml").read_text())


def test_paired_result_matches_all_24_cells() -> None:
    raw = json.loads((ROOT / "paper/order_eval.json").read_text())
    data = json.loads((ROOT / "paper/results.json").read_text())
    params = read_manifest()
    assert raw["adapter_sha256"] == params["extra"]["weights_sha256"]
    assert raw["items_sha256"] == params["extra"]["eval_sha256"] == data["audit"]["sets"]["test_real"]["sha256"]
    assert raw["revision"] == params["extra"]["model_revision"]
    assert raw["hardware"] == "NVIDIA " + params["run"]["hardware"]
    assert raw["elapsed_s"] == pytest.approx(params["run"]["minutes"] * 60)
    result = params["result"]
    assert result["repeats"] == len(raw["seeds"]) == 3
    assert result["seed"] == 42
    points = iter(result["points"])
    for seed in raw["seeds"]:
        for depth in range(1, 5):
            point = next(points)
            assert point["label"].split(" (")[0] == f"seed {seed}, depth {depth}"
            for name, key in (("base", "baseline"), ("elastic", "value")):
                row = raw["scores"][name][str(seed)][str(depth)]
                assert point[key] == row["hits"].count("1") * 100 / raw["n"]
    assert next(points, None) is None
    evidence = load_module("paper/evidence.py")
    groups = data["audit"]["sets"]["test_real"]["repo_order"]
    calculated = evidence.order_summary(raw, groups)
    assert calculated == data["order_eval"]
    for name, key in (("base", "baseline"), ("elastic", "value")):
        assert calculated["mean"][name + "_pct"] == pytest.approx(result[key])
    raw["scores"]["elastic"]["42"]["1"]["correct"] += 1
    with pytest.raises(ValueError, match="Inconsistent hits"):
        evidence.order_summary(raw, groups)


def test_answer_shuffle_and_portable_scorer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    scorer = load_module("scripts/eval_inkling.py")
    exporter = load_module("scripts/export_eval.py")
    q = scorer.Item(
        "id",
        "q",
        "test_real",
        "realcode",
        "task",
        "head",
        ["red", "blue", "green"],
        ["a", "b", "c"],
        1,
        [0.0, 1.0, 0.0],
        False,
        False,
    )
    for seed in scorer.SEEDS:
        new = scorer.permute(q, seed)
        assert new == scorer.permute(q, seed)
        assert (new.options[new.gold], new.keys[new.gold], new.target[new.gold]) == ("blue", "b", 1.0)
    assert q.options == ["red", "blue", "green"]
    archive = tmp_path / "eval.pyz"
    assert exporter.portable(archive) in read_manifest()["run"]["command"]
    with pytest.raises(ValueError, match="original public evaluation"):
        scorer.evaluate(archive, None)


def test_space_uses_current_report_and_measured_values() -> None:
    for name in [
        "paper.pdf",
        "results.json",
        "order_eval.json",
        "controls.json",
        "deadlines.json",
        "serving.json",
        "levels.json",
        "figures/routes.svg",
        "figures/depth.svg",
    ]:
        assert (ROOT / "paper" / name).read_bytes() == (ROOT / "space/assets" / Path(name).name).read_bytes()
    data = json.loads((ROOT / "paper/results.json").read_text())
    page = (ROOT / "space/index.html").read_text()
    for k in ("mean", "3"):
        for arm in ("base_pct", "elastic_pct"):
            assert f"{data['order_eval'][k][arm]:.2f}%" in page
    assert data["overlap"] == json.loads((ROOT / "paper/overlap.json").read_text())
    assert data["e9"]["local"]["n"] == 322
    assert data["e9"]["local"]["repos"] == 5
    assert not any(g.startswith("e9-local-") for g in data["run_ids"])
