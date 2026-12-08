"""Dead-fish tests for the eval machinery itself: if the scorer is wrong, every curve is wrong."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest
import torch

from loopwork.evals import scoring
from loopwork.evals.tasks import ExactItem, McItem, Task, build_tasks
from loopwork.schema import EvalRow, Probe, RunMeta, RunWriter, iter_runs, load_run
from loopwork.stats import bootstrap_ci, paired_bootstrap_diff

V = 32


class Bigram(torch.nn.Module):
    """A causal LM whose next-token distribution depends only on the current token, so exact
    log-probs are known in closed form. `passes` mimics a looped config knob."""

    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.table = torch.nn.Parameter(torch.randn(V, V, generator=g), requires_grad=False)
        self.config = SimpleNamespace(loop_num_passes=3)

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.table[input_ids] * self.config.loop_num_passes / 3)


class CharTok:
    """Tokenizer mapping each character to (ord % (V-1)) + 1; 0 is BOS."""

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) % (V - 1) + 1 for c in text]}


def _exact_logprob(model: Bigram, ids: list[int], start: int) -> float:
    lp = torch.log_softmax(model.table, -1)
    prev = [0, *ids]
    return sum(float(lp[prev[t], ids[t]]) for t in range(start, len(ids)))


def test_score_matches_closed_form_and_is_batch_invariant() -> None:
    model, tok = Bigram(), CharTok()
    task = Task("t", (McItem("abc", (" x", " yy", " zzz"), 1), ExactItem("hello", " world")), 0.0)
    pairs = scoring.encode(tok, task)
    big = scoring.score(model, pairs, bos=0, token_budget=10_000)
    one = [scoring.score(model, [p], bos=0)[0] for p in pairs]
    for p, a, b in zip(pairs, big, one, strict=True):
        assert math.isclose(a.logprob, _exact_logprob(model, list(p.ids), p.cont_start), rel_tol=1e-5)
        assert math.isclose(a.logprob, b.logprob, rel_tol=1e-6)  # right padding changes nothing
        assert a.n_tokens == len(p.ids) - p.cont_start


def test_shuffled_key_control_sits_at_chance() -> None:
    """Grading a fixed model against a random key must give ~1/n_choices, whatever the model."""
    model, tok, rng = Bigram(1), CharTok(), random.Random(0)
    items = tuple(McItem("q" * rng.randint(1, 5), (" a", " b", " c", " d"), rng.randrange(4)) for _ in range(800))
    task = Task("mc", items, 0.25)
    pairs = scoring.encode(tok, task)
    sc = scoring.score(model, pairs, bos=0)
    key = [rng.randrange(4) for _ in items]
    ctrl = scoring.grade(task, pairs, sc, key=key)
    ci = bootstrap_ci([float(c) for c in ctrl.correct])
    assert ci.lo < 0.25 < ci.hi


def test_set_loop_passes_reaches_config() -> None:
    model = Bigram()
    assert scoring.set_loop_passes(model, 5) == 1
    assert model.config.loop_num_passes == 5
    assert scoring.set_loop_passes(torch.nn.Linear(2, 2), 5) == 0


def test_layer_calls_matches_inkling2_mini() -> None:
    assert [scoring.layer_calls(k) for k in (1, 2, 3)] == [24, 36, 48]  # 48 at the released k=3


def test_generated_tasks_are_seeded_and_independent() -> None:
    a = build_tasks(["add_2d", "mul_2dx1d"], n=5, seed=7)
    b = build_tasks(["mul_2dx1d"], n=5, seed=7)
    assert a[1].items == b[0].items  # adding a task does not shift another task's items
    assert build_tasks(["add_2d"], n=5, seed=8)[0].items != a[0].items


def test_paired_diff_detects_shift_and_not_noise() -> None:
    rng = random.Random(0)
    base = [float(rng.random() < 0.6) for _ in range(500)]
    same = paired_bootstrap_diff(base, base)
    assert same.lo == same.hi == 0.0
    better = [1.0 if (b or rng.random() < 0.3) else 0.0 for b in base]
    assert paired_bootstrap_diff(better, base).lo > 0


def test_run_writer_roundtrip(tmp_path) -> None:
    meta = RunMeta("r1", "smoke", "eval", "test", tags=["control:shuffled"])
    with RunWriter(tmp_path, meta, usd_per_hour=4.0) as w:
        w.log(1, **{"eval/acc@k1": 0.5, "bad": float("nan")})
        w.eval("sweep", [EvalRow("t", "acc", 0.5, 0.4, 0.6, 10, passes=1, layer_calls=24)])
        w.probe(Probe("p", "x", "y", [1], [1], [[0.0]], "v"))
    run = load_run(tmp_path / "r1")
    assert run.meta.status == "done" and run.meta.controls == ["shuffled"]
    assert run.metrics()[0]["eval/acc@k1"] == 0.5
    assert run.metrics()[0]["bad"] is None
    recs, off = run.metrics_since(0)
    assert len(recs) == 1 and run.metrics_since(off) == ([], off)
    assert run.evals()["sweep"][0].layer_calls == 24
    assert [r.meta.run_id for r in iter_runs(tmp_path)] == ["r1"]


def test_run_writer_marks_failure(tmp_path) -> None:
    with pytest.raises(RuntimeError), RunWriter(tmp_path, RunMeta("r2", "smoke", "eval", "test")):
        raise RuntimeError("boom")
    assert load_run(tmp_path / "r2").meta.status == "failed"
