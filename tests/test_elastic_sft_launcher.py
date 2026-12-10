"""`scripts/elastic_sft.py` runs Halo's own SFT script with the elastic trainer swapped in, editing no Halo file."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import yaml

from loopwork.elastic.launch import split_elastic

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "inkling2-mini-elastic-lora.yaml"

FAKE_SFT = """
import sys
import yaml
from halo.trainers.sft import DistributedSFTTrainer, RESULT

def with_distributed_teardown(fn):
    return fn

def main():
    RESULT["cfg"] = yaml.safe_load(open(sys.argv[1]))
    RESULT["overrides"] = sys.argv[2:]
    RESULT["trainer"] = DistributedSFTTrainer(model=None, args=None)
"""


def _launcher() -> types.ModuleType:
    """The fork's entry script, loaded the way `python experiments/loopwork/scripts/elastic_sft.py` loads it."""
    spec = importlib.util.spec_from_file_location("elastic_sft", ROOT / "scripts" / "elastic_sft.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_split_moves_elastic_keys_out_of_the_halo_yaml() -> None:
    kwargs, halo_yaml, rest = split_elastic(
        CONFIG.read_text(), ["--learning_rate=2e-5", "--elastic_distill_alpha=0.25"]
    )
    assert kwargs == {
        "passes": (1, 2, 3, 4),
        "teacher_passes": 3,
        "distill_alpha": 0.25,
        "loss_kind": "reverse_kl",
        "temperature": 1.0,
    }
    assert not any(k.startswith("elastic_") for k in yaml.safe_load(halo_yaml))
    assert "model_name_or_path: thinkingmachines/Inkling-2-Mini" in halo_yaml
    assert "lora_target_modules:" in halo_yaml
    assert rest == ["--learning_rate=2e-5"]


def test_unknown_elastic_key_is_refused() -> None:
    with pytest.raises(SystemExit, match="elastic_typo"):
        split_elastic("elastic_typo: 1\n", [])


def test_runs_halo_sft_script_with_the_elastic_trainer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "scripts" / "training").mkdir(parents=True)
    (tmp_path / "scripts" / "training" / "sft.py").write_text(FAKE_SFT)

    class DistributedSFTTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.init_kwargs = kwargs

    sft_mod = types.ModuleType("halo.trainers.sft")
    result: dict[str, object] = {}
    vars(sft_mod).update(DistributedSFTTrainer=DistributedSFTTrainer, RESULT=result)
    for name in ("halo", "halo.trainers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "halo.trainers.sft", sft_mod)
    monkeypatch.setenv("HALO_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))

    _launcher().main([str(CONFIG), "--num_train_epochs=0.1", "--elastic_teacher_passes=4"])

    cfg = result["cfg"]
    assert isinstance(cfg, dict)
    assert not any(k.startswith("elastic_") for k in cfg)
    assert cfg["lora_r"] == 16
    assert result["overrides"] == ["--num_train_epochs=0.1"]
    trainer = result["trainer"]
    assert isinstance(trainer, DistributedSFTTrainer)
    assert type(trainer).__name__ == "DistributedElasticLoopTrainer"
    elastic = vars(trainer)["elastic_config"]
    assert elastic.passes == (1, 2, 3, 4)
    assert elastic.teacher_passes == 4


def test_streams_into_runs_schema_on_rank0_and_tags_the_fixed_k3_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    (tmp_path / "scripts" / "training").mkdir(parents=True)
    (tmp_path / "scripts" / "training" / "sft.py").write_text(FAKE_SFT)

    class DistributedSFTTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.callbacks: list[object] = []

        def add_callback(self, cb: object) -> None:
            self.callbacks.append(cb)

    sft_mod = types.ModuleType("halo.trainers.sft")
    result: dict[str, object] = {}
    vars(sft_mod).update(DistributedSFTTrainer=DistributedSFTTrainer, RESULT=result)
    for name in ("halo", "halo.trainers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "halo.trainers.sft", sft_mod)
    monkeypatch.setenv("HALO_ROOT", str(tmp_path))
    monkeypatch.setenv("LOOPWORK_OUT", str(tmp_path / "runs"))
    monkeypatch.setenv("LOOPWORK_RUN_NAME", "e2-control-fixedk3")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setattr(sys, "argv", list(sys.argv))

    _launcher().main([str(ROOT / "configs" / "inkling2-mini-control-fixedk3.yaml")])

    trainer = result["trainer"]
    assert isinstance(trainer, DistributedSFTTrainer)
    assert len(trainer.callbacks) == 1
    (run,) = (tmp_path / "runs").iterdir()
    meta = json.loads((run / "meta.json").read_text())
    assert run.name.endswith("-e2-control-fixedk3")
    assert meta["experiment"] == "E2" and meta["status"] == "done"
    assert "control:fixed-k3" in meta["tags"]
    cfg = result["cfg"]
    assert isinstance(cfg, dict)
    assert cfg["dataset"] == ["HuggingFaceH4/ultrachat_200k@train_sft"]  # compute-matched data
