"""Tests (including dead-fish invariants) for elastic loop-depth self-distillation (E2)."""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from loopwork.elastic import (
    ElasticLoopConfig,
    PassSchedule,
    elastic_step_loss,
    loop_passes,
    token_divergence,
)
from loopwork.evals.tiny import VOCAB, tiny_mini


def test_loop_passes_restores_on_error_and_fails_loud_on_non_looped() -> None:
    model = tiny_mini(passes=3)
    with pytest.raises(RuntimeError), loop_passes(model, 5):
        assert model.config.loop_num_passes == 5
        raise RuntimeError("boom")
    assert model.config.loop_num_passes == 3

    with pytest.raises(ValueError, match="loop_num_passes"), loop_passes(torch.nn.Linear(4, 4), 2):
        pass


def test_pass_schedule_deterministic_and_matches_weights() -> None:
    cfg = ElasticLoopConfig(passes=(1, 2, 3, 4), weights=(1.0, 2.0, 4.0, 1.0), seed=42)
    a, b = PassSchedule(cfg), PassSchedule(cfg)
    seq_a = [a.sample(step, micro) for step in range(400) for micro in (0, 1)]
    seq_b = [b.sample(step, micro) for step in range(400) for micro in (0, 1)]
    assert seq_a == seq_b  # every rank gets identical k with no NCCL collective
    counts = Counter(seq_a)
    assert counts[3] > counts[2] > counts[1]  # respects 4:2:1 weighting


@pytest.mark.parametrize("kind", ["forward_kl", "reverse_kl", "jsd"])
def test_token_divergence_gibbs_inequality(kind) -> None:
    torch.manual_seed(0)
    a = torch.randn(16, 64)
    b = torch.randn(16, 64)
    same = token_divergence(a, a, kind=kind, temperature=1.5)
    diff = token_divergence(a, b, kind=kind, temperature=1.5)
    assert torch.allclose(same, torch.zeros_like(same), atol=1e-6)
    assert bool((diff > 0).all())


def test_elastic_step_loss_on_tiny_inkling_deadfish_and_grad() -> None:
    model = tiny_mini(passes=3).train()
    x = torch.randint(1, VOCAB, (2, 12))
    labels = x.clone()
    labels[:, :4] = -100

    # Dead-fish invariant: same k and no adapter disable => student == teacher => KL == 0.
    cfg_same = ElasticLoopConfig(passes=(3,), teacher_passes=3, disable_adapter_for_teacher=False, distill_alpha=0.5)
    out_same = elastic_step_loss(model, x, labels, cfg_same, student_k=3)
    assert float(out_same.distill) < 1e-5
    assert model.config.loop_num_passes == 3

    # Real elastic step: student k=1 vs teacher k=3 => positive KL and gradients flow.
    cfg_el = ElasticLoopConfig(
        passes=(1, 2, 3, 4), teacher_passes=3, disable_adapter_for_teacher=False, distill_alpha=0.5
    )
    out_el = elastic_step_loss(model, x, labels, cfg_el, student_k=1)
    assert float(out_el.distill) > 1e-6
    assert out_el.n_tokens == 2 * 8
    out_el.total.backward()
    grads = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert grads and sum(grads) > 0.0
    assert model.config.loop_num_passes == 3  # cleanly restored

    # Control arm: distill_alpha=0 skips teacher and yields distill=0.
    cfg_ctrl = ElasticLoopConfig(passes=(3,), teacher_passes=3, distill_alpha=0.0)
    out_ctrl = elastic_step_loss(model, x, labels, cfg_ctrl, student_k=3)
    assert float(out_ctrl.distill) == 0.0


def test_elastic_trainer_prediction_step_is_loss_only_and_sweeps_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions: HF `prediction_step` sliced `outputs[1:]` on our `(loss, None)` and crashed after E2 training;
    per-depth metrics were silently dropped because Halo's trainer has no `store_batch_metrics`."""
    import sys
    import types

    class _StubSFTTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.logged: list[dict[str, float]] = []

        def _prepare_inputs(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            return inputs

        def log(self, logs: dict[str, float], *args: object, **kwargs: object) -> None:
            self.logged.append(dict(logs))

    sft_mod = types.ModuleType("halo.trainers.sft")
    vars(sft_mod)["DistributedSFTTrainer"] = _StubSFTTrainer
    for name in ("halo", "halo.trainers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "halo.trainers.sft", sft_mod)

    from loopwork.elastic.halo_patch import build_elastic_trainer_cls

    cfg = ElasticLoopConfig(passes=(1, 2, 3, 4), teacher_passes=3, disable_adapter_for_teacher=False)
    trainer = build_elastic_trainer_cls(cfg)()
    model = tiny_mini(passes=3).eval()
    x = torch.randint(1, VOCAB, (2, 12))
    labels = x.clone()
    labels[:, :4] = -100

    loss, logits, labs = trainer.prediction_step(model, {"input_ids": x, "labels": labels}, prediction_loss_only=False)
    assert logits is None and labs is None
    assert loss.ndim == 0 and torch.isfinite(loss) and not loss.requires_grad
    trainer.log({"eval_loss": float(loss)})
    trainer.log({"loss": 1.0})  # eval accumulators were drained into the eval log, not leaked into train
    eval_logs, train_logs = trainer.logged
    assert {f"eval_sft_loss@k{k}" for k in (1, 2, 3, 4)} <= set(eval_logs)
    assert eval_logs["eval_distill_loss@k3"] < 1e-5  # student k == teacher k, adapter not disabled
    assert train_logs == {"loss": 1.0}
    assert model.config.loop_num_passes == 3


def test_chunked_losses_match_dense_values_and_grads() -> None:
    """Checkpointed chunking must be numerically identical to the dense fp32 computation (values and grads)."""
    import torch.nn.functional as F

    from loopwork.elastic.loss import chunked_cross_entropy

    torch.manual_seed(0)
    s = torch.randn(37, 50, dtype=torch.bfloat16, requires_grad=True)
    t = torch.randn(37, 50, dtype=torch.bfloat16)
    y = torch.randint(0, 50, (37,))

    dense = F.cross_entropy(s.float(), y) + token_divergence(s, t, chunk_tokens=10_000).mean()
    (g_dense,) = torch.autograd.grad(dense, s)
    chunked = chunked_cross_entropy(s, y, chunk_tokens=8) + token_divergence(s, t, chunk_tokens=8).mean()
    (g_chunk,) = torch.autograd.grad(chunked, s)
    assert torch.allclose(dense, chunked, atol=1e-5)
    assert torch.allclose(g_dense.float(), g_chunk.float(), atol=1e-3)


def test_all_passes_per_depth_backward_matches_joint_backward_and_runs_teacher_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """EP4 OOM fix: one backward per depth (scaled 1/len(passes)) must give the joint all-pass gradient exactly,
    with the frozen teacher run once per micro-batch rather than once per depth."""
    import sys
    import types

    class _StubSFTTrainer:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.state = types.SimpleNamespace(global_step=0)
            self.token_counts = 0

        def _accumulate_unmasked_output_tokens(self, n: int) -> None:
            self.token_counts += 1

        def compute_loss(self, model: torch.nn.Module, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            raise NotImplementedError  # overridden by the elastic subclass

        def training_step(
            self, model: torch.nn.Module, inputs: dict[str, torch.Tensor], n: object = None
        ) -> torch.Tensor:
            self._accumulate_unmasked_output_tokens(1)
            loss = self.compute_loss(model, inputs)
            loss.backward()
            return loss.detach()

        def log(self, logs: dict[str, float], *args: object, **kwargs: object) -> None:
            self.logged = dict(logs)

    sft_mod = types.ModuleType("halo.trainers.sft")
    vars(sft_mod)["DistributedSFTTrainer"] = _StubSFTTrainer
    for name in ("halo", "halo.trainers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "halo.trainers.sft", sft_mod)
    from loopwork.elastic.halo_patch import build_elastic_trainer_cls

    cfg = ElasticLoopConfig(
        passes=(1, 2, 3, 4),
        teacher_passes=3,
        step_mode="all_passes",
        distill_alpha=0.5,
        disable_adapter_for_teacher=False,
    )
    torch.manual_seed(0)
    model = tiny_mini(passes=3).train()
    x = torch.randint(1, VOCAB, (2, 12))
    labels = x.clone()
    labels[:, :4] = -100

    joint = elastic_step_loss(model, x, labels, cfg, student_k=3)
    joint.total.backward()
    g_joint = [p.grad.clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)

    teacher_calls = 0
    orig_forward = model.forward

    def counting_forward(*a: object, **k: object) -> object:
        nonlocal teacher_calls
        teacher_calls += not torch.is_grad_enabled()
        return orig_forward(*a, **k)

    monkeypatch.setattr(model, "forward", counting_forward)
    trainer = build_elastic_trainer_cls(cfg)()
    total = trainer.training_step(model, {"input_ids": x, "labels": labels})
    g_split = [p.grad.clone() for p in model.parameters() if p.grad is not None]

    assert teacher_calls == 1
    assert trainer.token_counts == 1  # the micro-batch's tokens are counted once, not once per depth
    assert torch.allclose(total, joint.total.detach(), atol=1e-5)
    assert len(g_split) == len(g_joint)
    for a, b in zip(g_split, g_joint, strict=True):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)
    trainer.log({"loss": float(total)})
    assert {f"sft_loss@k{k}" for k in (1, 2, 3, 4)} <= set(trainer.logged)
