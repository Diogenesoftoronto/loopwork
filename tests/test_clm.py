"""Tests and dead-fish controls for Looped Contrastive Language Models (E4)."""

from __future__ import annotations

import math

import torch

from loopwork.clm import (
    ContrastiveDecisionHead,
    DualEncoderConfig,
    bidirectional_infonce_loss,
    soft_teacher_kl_loss,
)
from loopwork.evals.tiny import VOCAB, tiny_mini


def test_looped_clm_typed_interfaces_and_loop_depth_sensitivity() -> None:
    backbone = tiny_mini(passes=3).eval()
    head = ContrastiveDecisionHead(DualEncoderConfig(hidden_size=64, embed_dim=32, mlp_hidden=64))
    states = torch.randint(1, VOCAB, (3, 10))
    actions = torch.randint(1, VOCAB, (4, 6))

    # Pre-embed candidate actions once; score states at k=1 vs k=3 passes.
    act_embs = head.encode_actions(backbone, actions, passes=3, freeze_backbone=True)
    st_k1 = head.encode_states(backbone, states, passes=1, freeze_backbone=True)
    st_k3 = head.encode_states(backbone, states, passes=3, freeze_backbone=True)
    assert backbone.config.loop_num_passes == 3  # restored

    p1 = head.choice(st_k1, act_embs)
    p3 = head.choice(st_k3, act_embs)
    assert p1.shape == (3, 4)
    assert torch.allclose(p1.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert (p1 - p3).abs().max().item() > 1e-4  # loop depth actually changes decision probs

    # Noul (binary truth prob) and Score (ordered rubric).
    truth = head.noul(st_k3, act_embs[0:1], act_embs[1:2])
    assert truth.shape == (3,) and bool(((truth > 0) & (truth < 1)).all())

    vals = torch.tensor([1.0, 2.0, 3.0, 4.0])
    expected, probs = head.score(st_k3, act_embs, vals)
    assert expected.shape == (3,) and probs.shape == (3, 4)
    assert bool(((expected >= 1.0) & (expected <= 4.0)).all())


def test_infonce_learns_real_pairing_and_fails_on_shuffled_deadfish() -> None:
    torch.manual_seed(0)
    b, h = 16, 64
    # Planted signal: actions are a clean linear rotation of states.
    rot, _ = torch.linalg.qr(torch.randn(h, h))
    s_raw = torch.randn(b, h)
    a_raw = s_raw @ rot

    def train_head(actions: torch.Tensor) -> float:
        torch.manual_seed(1)
        head = ContrastiveDecisionHead(DualEncoderConfig(hidden_size=h, embed_dim=32, mlp_hidden=64))
        opt = torch.optim.AdamW(head.parameters(), lr=1e-2)
        loss_val = 0.0
        for _ in range(40):
            opt.zero_grad()
            loss = bidirectional_infonce_loss(head.project_state(s_raw), head.project_action(actions), head.logit_scale)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        return loss_val

    real_loss = train_head(a_raw)
    # Dead-fish control: independent random actions evaluated on fresh held-out pairs -> chance log(B).
    torch.manual_seed(99)
    head_ctrl = ContrastiveDecisionHead(DualEncoderConfig(hidden_size=h, embed_dim=32, mlp_hidden=64))
    with torch.no_grad():
        s_fresh = torch.randn(b, h)
        a_indep = torch.randn(b, h)
        ctrl_loss = float(
            bidirectional_infonce_loss(
                head_ctrl.project_state(s_fresh), head_ctrl.project_action(a_indep), head_ctrl.logit_scale
            ).item()
        )
    assert real_loss < 0.25
    assert ctrl_loss > math.log(b) * 0.7


def test_soft_teacher_kl_distills_subq_probabilities() -> None:
    torch.manual_seed(0)
    logits = torch.nn.Parameter(torch.zeros(4, 5))
    teacher_probs = torch.softmax(torch.randn(4, 5) * 2.0, dim=-1)
    opt = torch.optim.Adam([logits], lr=0.2)
    for _ in range(80):
        opt.zero_grad()
        loss = soft_teacher_kl_loss(logits, teacher_probs)
        loss.backward()
        opt.step()
    assert float(soft_teacher_kl_loss(logits, teacher_probs).item()) < 1e-3
    assert torch.allclose(torch.softmax(logits, dim=-1), teacher_probs, atol=2e-2)
