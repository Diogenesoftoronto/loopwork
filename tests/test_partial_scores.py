"""Verify the count-only fallback independently of the GPU and raw logs."""

import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


@pytest.fixture
def scores(monkeypatch):
    monkeypatch.syspath_prepend(str(PAPER))
    return importlib.import_module("partial_scores")


@pytest.fixture
def partial():
    return json.loads((PAPER / "controls/partial.json").read_text())


def test_only_jointly_measured_cells(scores, partial):
    data = scores.summary()
    assert data["orders"] == [42] and data["depths"] == [1, 2, 3]
    assert data["n"] == 400 and data["train_seeds"] == [42, 43, 44]
    expected = {
        "fixed": [[101, 182, 337], [98, 190, 330], [97, 182, 334]],
        "sampled": [[191, 272, 323], [189, 273, 328], [196, 291, 327]],
        "elastic": [[194, 270, 315], [204, 279, 319], [202, 286, 324]],
    }
    for name, counts in expected.items():
        arm = data["dialogue"][name]
        assert [r["seed"] for r in arm["runs"]] == data["train_seeds"]
        assert [r["correct"] for r in arm["runs"]] == counts
        assert arm["correct"] == [sum(col) for col in zip(*counts, strict=True)]
        assert arm["pct"] == pytest.approx([c / 12 for c in arm["correct"]])
        assert arm["mean"] == pytest.approx(sum(arm["correct"]) / 36)
    assert data["decision"] == [
        {"order": 42, "depth": 1, "fixed": {"letters": 160, "head": 156}, "sampled": {"letters": 302, "head": 302}}
    ]
    # Changing a measured but unmatched count must have zero effect on the comparison.
    partial["runs"]["elastic-43"]["scores"]["42"]["4"]["letters"] = 0
    partial["runs"]["decision-fixed"]["scores"]["43"]["3"]["letters"] = 0
    assert scores.summary(partial=partial) == data


def test_archive_and_training_identities(scores, partial):
    assert "/" not in json.dumps(partial)
    assert set(partial) == {"n", "items_sha256", "revision", "runs"}
    data = scores.summary(partial=partial)
    assert data["completed"] == {
        "elastic-43": 10,
        "elastic-44": 3,
        "sampled-42": 11,
        "decision-fixed": 7,
        "decision-sampled": 1,
    }
    assert len(set(data["weights_sha256"].values())) == 11
    for arm in ("fixed", "sampled"):
        (path,) = (PAPER / "metrics").glob(f"*-e9-control-{arm}*-lora-*.json")
        run = json.loads(path.read_text())
        assert data["weights_sha256"][f"decision-{arm}"] == run["checkpoint_sha256"]
        assert run["e2e_config"]["train_ks"] == ([3] if arm == "fixed" else [1, 2, 3, 4])
    histories = ROOT / "build/controls"
    if all((histories / f"history-{name}.txt").exists() for name in data["completed"]):
        assert scores.extract(histories) == partial


def test_recovery_ignores_unfinished_line_and_never_copies_source_text(scores):
    suffix, _ = scores.INTERRUPTED["decision-sampled"]
    line = f"/private/{suffix} 42 1 {{'letters': 302, 'head': 302}}\n"
    text = "Loading weights\n" + line + f"/private/{suffix} 42 2 {{'letters': 310"
    assert scores.parse_history("decision-sampled", text) == {"42": {"1": {"letters": 302, "head": 302}}}
    with pytest.raises(ValueError, match="duplicated"):
        scores.parse_history("decision-sampled", line + line)
    with pytest.raises(ValueError, match="checkpoint"):
        scores.parse_history("decision-sampled", line.replace(suffix, "other"))


@pytest.mark.parametrize("invalid", [401, -1, 0.4, True, "1100"])
def test_bad_count_rejected_even_outside_shared_grid(scores, partial, invalid):
    partial["runs"]["decision-fixed"]["scores"]["43"]["2"]["head"] = invalid
    with pytest.raises(ValueError, match="count"):
        scores.summary(partial=partial)


def test_missing_cells_and_wrong_runs_rejected(scores, partial):
    cell = partial["runs"]["elastic-44"]["scores"]["42"]
    saved = cell.pop("3")
    with pytest.raises(ValueError, match="coverage"):
        scores.summary(partial=partial)
    cell["3"] = saved
    partial["runs"]["elastic-44"]["weights_sha256"] = partial["runs"]["elastic-43"]["weights_sha256"]
    with pytest.raises(ValueError, match="checkpoint"):
        scores.summary(partial=partial)


def test_full_vectors_are_verified(scores):
    original = json.loads((PAPER / "order_eval.json").read_text())
    original["scores"]["elastic"]["42"]["2"]["hits"] = "1" * 399
    with pytest.raises(ValueError, match="vector"):
        scores.summary(original)
