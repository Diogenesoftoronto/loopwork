"""Tests and dead-fish controls for the Multi-Model Decision Arena (`loopwork.arena`)."""

from __future__ import annotations

import shutil
import statistics
from pathlib import Path

import pytest

from loopwork.arena.benchmark import SCENARIOS, run_decision_benchmark
from loopwork.arena.combat import QuakeArenaMatch, run_elo_tournament
from loopwork.arena.ood_itch import OOD_SCENARIOS, ZeroShotSymbolicLoopedJudge
from loopwork.arena.providers import DecisionProviderRegistry, LoopworkSystemOneEngine
from loopwork.arena.video import record_arena_demo_video


def test_loopwork_systemone_loop_scaling_and_deadfish() -> None:
    engine = LoopworkSystemOneEngine(device="cpu", train_steps=55, seed=2026)
    reg = DecisionProviderRegistry(loopwork_engine=engine)
    summaries, _ = run_decision_benchmark(
        reg,
        ["loopwork-k1", "loopwork-k4", "loopwork-auto"],
        scenarios=SCENARIOS,
        runs_root=None,
    )
    by_id = {s.provider_id: s for s in summaries}
    # Deeper passes & Elastic Auto-k must substantially outperform k=1 on multi-hop traps
    assert by_id["loopwork-k4"].multihop_acc > by_id["loopwork-k1"].multihop_acc + 0.25
    assert by_id["loopwork-auto"].overall_acc >= 0.85
    assert 1.1 < by_id["loopwork-auto"].mean_passes < 3.2

    # Dead-fish control: shuffled state->action pairing collapses to ~25% chance
    df_engine = LoopworkSystemOneEngine(device="cpu", train_steps=40, seed=2026, shuffled_deadfish=True)
    df_reg = DecisionProviderRegistry(loopwork_engine=df_engine)
    df_sum, _ = run_decision_benchmark(df_reg, ["loopwork-k4"], scenarios=SCENARIOS, runs_root=None)
    assert df_sum[0].overall_acc <= 0.46


def test_quake_arena_combat_and_elo_conservation() -> None:
    engine = LoopworkSystemOneEngine(device="cpu", train_steps=20, seed=7)
    reg = DecisionProviderRegistry(loopwork_engine=engine)

    match = QuakeArenaMatch(
        reg,
        ["loopwork-auto", "baseten-mammoth-27b", "typesafe-jev", "baseten-cot-120b"],
        seed=42,
    )
    for _ in range(80):
        match.step()
    board = match.standings()
    assert len(board) == 4

    tourney = run_elo_tournament(
        reg,
        ["loopwork-auto", "typesafe-jev", "subq-snap", "baseten-cot-120b"],
        n_matches=4,
        match_duration_s=8.0,
    )
    elos = [r["elo"] for r in tourney["leaderboard"]]
    # Zero-sum pairwise ELO preserves 1500.0 average rating
    assert abs(statistics.fmean(elos) - 1500.0) < 0.5


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for video encoding test")
def test_record_arena_demo_video_mp4_and_webm(tmp_path: Path) -> None:
    engine = LoopworkSystemOneEngine(device="cpu", train_steps=15, seed=11)
    reg = DecisionProviderRegistry(loopwork_engine=engine)
    mp4_out = tmp_path / "demo.mp4"
    webm_out = tmp_path / "demo.webm"
    res = record_arena_demo_video(
        reg,
        ["loopwork-auto", "typesafe-jev", "subq-snap", "baseten-cot-120b"],
        duration_s=1.5,
        fps=10,
        mp4_path=mp4_out,
        webm_path=webm_out,
    )
    assert res["frames"] >= 14
    assert mp4_out.is_file() and mp4_out.stat().st_size > 10_000
    assert webm_out.is_file() and webm_out.stat().st_size > 5_000


def test_ood_itchio_scenarios_neutral_schema_and_deadfish() -> None:
    tiers = {sc.tier for sc in OOD_SCENARIOS}
    assert tiers == {"nostalgic_physics_ood", "itchio_novel_ood"}
    for sc in OOD_SCENARIOS:
        assert len(sc.criteria) == 4
        assert sc.gold_choice in sc.criteria
        assert sc.trap_choice in sc.criteria
        # Ensure neutral action descriptions do not leak evaluative giveaway keywords
        joined = " ".join(sc.criteria.values()).lower()
        for giveaway in ("optimal", "winning", "suicide", "waste", "blunder", "trap"):
            assert giveaway not in joined, f"Hint leakage {giveaway!r} in {sc.id}"

    df_judge = ZeroShotSymbolicLoopedJudge(steps=25, seed=99, shuffled_deadfish=True)
    correct = sum(
        int(df_judge.evaluate_scenario(sc, passes=4, idx_seed=i)[0] == sc.gold_choice)
        for i, sc in enumerate(OOD_SCENARIOS)
    )
    assert correct / len(OOD_SCENARIOS) <= 0.50
