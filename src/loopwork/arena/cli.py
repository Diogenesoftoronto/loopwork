"""CLI subcommands for the Multi-Model Decision Arena (`loopwork arena ...`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from loopwork.arena.agentic_e8 import run_agentic_e8_benchmark
from loopwork.arena.benchmark import run_decision_benchmark
from loopwork.arena.combat import run_elo_tournament
from loopwork.arena.ood_itch import run_ood_itch_benchmark
from loopwork.arena.providers import DecisionProviderRegistry
from loopwork.arena.video import record_arena_demo_video

app = typer.Typer(no_args_is_help=True, help="Multi-model /v1/systemone benchmark, Quake DM arena, and video demos.")
console = Console()


@app.command("providers")
def list_providers(
    baseten_key_file: Annotated[Path | None, typer.Option(help="Optional path to Baseten API key file.")] = None,
) -> None:
    """List all supported decision models (Loopwork, SubQ Snap, TypeSafe Jev, Baseten) and live status."""
    reg = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    t = Table("ID", "Vendor", "Model", "Mode", "Endpoint", box=None)
    for row in reg.status_catalog():
        mode = "[green]LIVE[/]" if row["live"] else "[yellow]twin (set key)[/]"
        t.add_row(row["id"], row["vendor"], row["api_model"], mode, row["endpoint"])
    console.print(t)


@app.command("benchmark")
def cmd_benchmark(
    providers: str = (
        "baseten-joey-2b,baseten-elephant-9b,baseten-mammoth-27b,baseten-bison-31b,"
        "loopwork-k1,loopwork-k3,loopwork-k4,loopwork-auto,typesafe-jev,subq-snap"
    ),
    baseten_key_file: Annotated[Path | None, typer.Option()] = None,
    export_json: Path = Path("space/assets/decision_benchmark.json"),
) -> None:
    """Run the 24-scenario E6 Multi-Model Decision Benchmark and save to runs/ + space/assets/."""
    reg = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    pids = [p.strip() for p in providers.split(",") if p.strip()]
    summaries, _ = run_decision_benchmark(reg, pids, export_json=export_json)
    t = Table("Provider", "Live", "Overall", "1-Hop", "Multi-Hop", "Blunders", "Noul Brier", "p50 ms", box=None)
    for s in summaries:
        t.add_row(
            s.provider_id,
            "[green]YES[/]" if s.live else "twin",
            f"{s.overall_acc * 100:.1f}%",
            f"{s.onehop_acc * 100:.1f}%",
            f"{s.multihop_acc * 100:.1f}%",
            f"{s.blunder_rate * 100:.1f}%",
            f"{s.noul_brier:.3f}",
            f"{s.p50_latency_ms:.1f}",
        )
    console.print(t)


@app.command("tournament")
def cmd_tournament(
    providers: str = "loopwork-auto,baseten-mammoth-27b,typesafe-jev,subq-snap,baseten-joey-2b,baseten-cot-120b",
    matches: int = 12,
    duration_s: float = 24.0,
    baseten_key_file: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Run a multi-match Quake Deathmatch Arena ELO tournament across decision models."""
    reg = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    pids = [p.strip() for p in providers.split(",") if p.strip()]
    res = run_elo_tournament(reg, pids, n_matches=matches, match_duration_s=duration_s)
    t = Table("Rank", "Model", "ELO", "Frags", "Deaths", "K/D", "Damage", "Avg ms", "Live", box=None)
    for idx, r in enumerate(res["leaderboard"], start=1):
        t.add_row(
            str(idx),
            r["name"],
            f"[bold]{r['elo']:.1f}[/]",
            str(r["frags"]),
            str(r["deaths"]),
            f"{r['kd']:.2f}",
            f"{int(r['damage'])}",
            f"{r['mean_latency_ms']:.1f}",
            "[green]YES[/]" if r["live"] else "twin",
        )
    console.print(t)


@app.command("ood-benchmark")
def cmd_ood_benchmark(
    providers: str = (
        "baseten-joey-2b,baseten-elephant-9b,baseten-mammoth-27b,"
        "baseten-bison-31b,baseten-groundhog-26b,baseten-cot-120b"
    ),
    *,
    baseten_key_file: Annotated[Path | None, typer.Option()] = None,
    export_json: Path = Path("space/assets/ood_itch_benchmark.json"),
) -> None:
    """Run E7 Zero-Shot OOD (DOOM/Quake) & itch.io Novelty (Underrun/MagnetBlocks/PocketRL/CardQ) suite."""
    reg = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    pids = [p.strip() for p in providers.split(",") if p.strip()]
    rows, _ = run_ood_itch_benchmark(reg, pids, export_json=export_json)
    t = Table(
        "Model / Depth",
        "Live",
        "Overall OOD",
        "DOOM/Quake OOD",
        "itch.io Novel",
        "1-Hop Trap%",
        "Noul Acc",
        "Passes",
        "p50 ms",
        box=None,
    )
    for r in rows:
        t.add_row(
            r.provider_id,
            "[green]YES[/]" if r.live else "twin",
            f"{r.overall_acc * 100:.1f}%",
            f"{r.doom_quake_ood_acc * 100:.1f}%",
            f"{r.itchio_novel_acc * 100:.1f}%",
            f"{r.trap_capture_rate * 100:.1f}%",
            f"{r.noul_acc * 100:.1f}%",
            f"{r.mean_passes:.2f}",
            f"{r.p50_latency_ms:.1f}",
        )
    console.print(t)


@app.command("agentic-benchmark")
def cmd_agentic_benchmark(
    providers: str = (
        "baseten-bison-31b,baseten-groundhog-26b,baseten-mammoth-27b,baseten-elephant-9b,"
        "loopwork-k1,loopwork-k3,loopwork-k4,loopwork-auto"
    ),
    *,
    baseten_key_file: Annotated[Path | None, typer.Option()] = None,
    export_json: Path = Path("space/assets/agentic_e8_benchmark.json"),
    allow_twin_fallback: Annotated[bool, typer.Option(help="Include offline twins when API keys are unset.")] = False,
) -> None:
    """Run E8 Long-Horizon Agentic, Calibration (Brier / AA Decision Score) & Symmetry suite."""
    reg = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    pids = [p.strip() for p in providers.split(",") if p.strip()]
    rows, run_dir = run_agentic_e8_benchmark(
        reg, pids, export_json=export_json, allow_twin_fallback=allow_twin_fallback
    )
    t = Table(
        "Provider",
        "Live",
        "Overall",
        "When2Call",
        "Long-Ctx",
        "Ep Step",
        "Ep Done",
        "Brier",
        "AA Score",
        "Flip%",
        "p50 ms",
        box=None,
    )
    for r in rows:
        t.add_row(
            r.provider_id,
            "[green]YES[/]" if r.live else "twin",
            f"{r.overall_acc * 100:.1f}%",
            f"{r.when2call_acc * 100:.1f}%",
            f"{r.long_context_acc * 100:.1f}%",
            f"{r.episode_step_acc * 100:.1f}%",
            f"{r.episode_completion_rate * 100:.0f}%",
            f"{r.brier_score:.3f}",
            f"[bold]{r.aa_decision_score:.1f}[/]",
            f"{r.symmetry_flip_rate * 100:.1f}%",
            f"{r.p50_latency_ms:.1f}",
        )
    console.print(t)
    console.print(f"[dim]saved to {run_dir}[/]")


@app.command("record-video")
def cmd_record_video(
    fighters: str = "loopwork-auto,baseten-mammoth-27b,baseten-joey-2b,baseten-cot-120b",
    *,
    duration_s: float = 16.0,
    fps: int = 20,
    mp4: Path = Path("demos/quake_arena_live_baseten_vs_loopwork.mp4"),
    webm: Path = Path("space/assets/quake_arena_demo.webm"),
    baseten_key_file: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Record a 1280x720 HD Quake Deathmatch Arena highlight video (MP4 + WebM)."""
    reg = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    pids = [p.strip() for p in fighters.split(",") if p.strip()]
    out = record_arena_demo_video(
        reg,
        pids,
        duration_s=duration_s,
        fps=fps,
        mp4_path=mp4,
        webm_path=webm,
    )
    console.print(
        f"[green]✓[/] Recorded {out['frames']} frames ({duration_s:.1f}s) -> "
        f"MP4={out.get('mp4_bytes', 0) / 1e6:.2f} MB, WebM={out.get('webm_bytes', 0) / 1e6:.2f} MB"
    )
    for s in out["standings"]:
        console.print(
            f"  #{s['rank']} {s['name']:<22} Frags={s['frags']:2d}  Deaths={s['deaths']:2d}  "
            f"Dmg={s['damage_dealt']:5.0f}  AvgLatency={s['mean_latency_ms']:.1f}ms  Live={s['live_api']}"
        )


@app.command("quake3-live")
def cmd_quake3_live(
    fighters: str = "loopwork-auto,baseten-mammoth-27b,baseten-joey-2b,baseten-cot-120b",
    *,
    map_name: str = "q3dm17",
    duration_s: float = 34.0,
    fps: int = 30,
    mp4: Path = Path("demos/twitter_real_quake3_arena_h264.mp4"),
    webm: Path = Path("space/assets/quake_arena_demo.webm"),
    baseten_key_file: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Run a LIVE 4-model deathmatch inside real 3D OpenGL Quake III Arena (ioquake3) and record H.264 MP4 + WebM."""
    from loopwork.arena.quake3_live import run_live_quake3_match_and_record

    reg = DecisionProviderRegistry(baseten_key_file=baseten_key_file)
    pids = [p.strip() for p in fighters.split(",") if p.strip()]
    out = run_live_quake3_match_and_record(
        reg,
        pids,
        map_name=map_name,
        duration_s=duration_s,
        fps=fps,
        mp4_path=mp4,
        webm_path=webm,
    )
    console.print(
        f"[green]✓[/] Real Quake III Arena ({out['map_label']}) recorded {out['frames']} frames "
        f"({out['duration_s']}s @ {fps}fps) -> MP4={out['mp4_bytes'] / 1e6:.2f} MB, "
        f"WebM={out['webm_bytes'] / 1e6:.2f} MB"
    )
    for s in out["standings"]:
        console.print(
            f"  #{s['rank']} {s['name']:<22} Frags={s['frags']:2d}  Deaths={s['deaths']:2d}  "
            f"Pickups={s['pickups']:2d}  Decisions={s['decisions']:3d}  "
            f"AvgLatency={s['mean_latency_ms']:.1f}ms  Live={s['live_api']}"
        )
