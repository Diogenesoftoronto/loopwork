"""Unit tests for E8 Long-Horizon Agentic, Calibration & Symmetry benchmark."""

from __future__ import annotations

from pathlib import Path

from loopwork.arena.agentic_e8 import (
    ALL_SINGLE_TURN,
    LONG_CONTEXT_SCENARIOS,
    STATEFUL_EPISODES,
    WHEN2CALL_SCENARIOS,
    aa_decision_score,
    brier_from_probs,
    run_agentic_e8_benchmark,
)
from loopwork.arena.providers import DecisionProviderRegistry


def test_e8_scenario_integrity() -> None:
    assert len(WHEN2CALL_SCENARIOS) == 8
    assert len(LONG_CONTEXT_SCENARIOS) == 8
    assert len(STATEFUL_EPISODES) == 2
    for sc in ALL_SINGLE_TURN:
        assert sc.gold_choice in sc.criteria
        assert sc.trap_choice in sc.criteria
        assert sc.gold_choice != sc.trap_choice
        assert len(sc.criteria) == 4
    for ep in STATEFUL_EPISODES:
        assert len(ep.steps) == 6
        for st in ep.steps:
            assert st.gold_choice in st.criteria
            assert st.gold_choice not in st.fatal_choices


def test_brier_and_aa_decision_score() -> None:
    assert brier_from_probs([1.0, 1.0], [True, True]) == 0.0
    assert aa_decision_score(1.0, 0.0) == 100.0
    assert abs(aa_decision_score(0.76, 0.14) - 81.0) < 1e-6


def test_e8_runs_local_loopwork_providers(tmp_path: Path) -> None:
    reg = DecisionProviderRegistry()
    try:
        out_json = tmp_path / "e8.json"
        summaries, run_dir = run_agentic_e8_benchmark(
            reg,
            ["loopwork-k1", "loopwork-auto"],
            runs_root=tmp_path / "runs",
            export_json=out_json,
            allow_twin_fallback=False,
        )
        assert len(summaries) == 2
        assert out_json.exists()
        assert (run_dir / "evals" / "e8_agentic_calibration.json").exists()
        for s in summaries:
            assert 0.0 <= s.overall_acc <= 1.0
            assert 0.0 <= s.brier_score <= 1.0
            assert 0.0 <= s.symmetry_flip_rate <= 1.0
    finally:
        reg.close()
