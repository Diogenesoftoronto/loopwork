"""The fixed-depth decision control changes the training draw alone."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("modal")

from loopwork.clm import decision  # noqa: E402
from loopwork.evals.tiny import CharTokenizer  # noqa: E402


def _launcher():
    script = Path(__file__).resolve().parents[1] / "scripts/decision_control.py"
    spec = importlib.util.spec_from_file_location("decision_control", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_control_matches_selected_e9_settings():
    control = _launcher()
    assert control.fixed_config() == decision.E2EConfig(
        mode="lora", lr_backbone=3e-4, epochs=3, eval_every=20, seed=0, val_n=160, micro_tokens=4096, accum=8
    )


def test_fixed_training_keeps_validation_depths(monkeypatch):
    control = _launcher()
    calls = []

    class Trunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(loop_num_passes=3)
            self.embed = torch.nn.Embedding(256, 4)

        def forward(self, input_ids):
            calls.append((self.training, self.config.loop_num_passes))
            return SimpleNamespace(last_hidden_state=self.embed(input_ids))

    model = torch.nn.Module()
    model.model = Trunk()
    model.lm_head = torch.nn.Linear(4, 256, bias=False)
    item = decision.Item("e", "q", "s", "fam", "t", "q", ["a", "b"], ["a", "b"], 0, [1.0, 0.0], False, False)
    cfg = replace(control.fixed_config(), epochs=1, accum=1, micro_tokens=64, eval_every=2)
    result = control.train_fixed(
        model,
        tk=decision.Tok.make(CharTokenizer()),
        head=decision.SpanHead(4, mlp_hidden=4),
        train=[item] * 4,
        val=[item],
        cfg=cfg,
        params=list(model.parameters()),
        log=lambda *_args, **_kwargs: None,
    )
    assert result["total_steps"] == 4
    assert [k for training, k in calls if training] == [3] * 4
    assert [k for training, k in calls if not training] == [1, 4] * 3
    assert decision.KS == (1, 2, 3, 4)

    def fail(*_args, **_kwargs):
        assert decision.KS == (3,)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(decision, "train_e2e", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        control.train_fixed(model)
    assert decision.KS == (1, 2, 3, 4)
