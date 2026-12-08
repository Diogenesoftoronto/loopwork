"""Typer CLI for the Halo research dashboard (`loopwork dashboard ...`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from loopwork.dashboard.exporter import export_snapshot
from loopwork.dashboard.server import DashboardConfig, serve_dashboard

app = typer.Typer(
    name="dashboard",
    help="Run-tracking and visual-debugging dashboard for Halo looped-depth runs.",
    no_args_is_help=True,
)


@app.command()
def serve(
    port: Annotated[int, typer.Option("--port", help="Port to bind the HTTP server.")] = 8765,
    runs: Annotated[Path, typer.Option("--runs", help="Directory containing run folders.")] = Path("runs"),
    host: Annotated[str, typer.Option("--host", help="Host interface to bind.")] = "127.0.0.1",
    budget: Annotated[float, typer.Option("--budget", help="Default USD budget cap for the cost meter.")] = 450.0,
) -> None:
    """Start the live dashboard HTTP server."""
    config = DashboardConfig(host=host, port=port, runs_dir=runs, budget_usd=budget)
    serve_dashboard(config)


@app.command()
def export(
    out: Annotated[Path, typer.Option("--out", help="Output directory for static snapshot.")] = Path(
        "dashboard/export"
    ),
    runs: Annotated[Path, typer.Option("--runs", help="Directory containing run folders.")] = Path("runs"),
    budget: Annotated[float, typer.Option("--budget", help="Default USD budget cap for the cost meter.")] = 450.0,
    exclude_demo: Annotated[
        bool, typer.Option("--exclude-demo", help="Exclude _demo-* runs from the static snapshot.")
    ] = False,
) -> None:
    """Export a self-contained static HTML + JSON snapshot."""
    stats = export_snapshot(
        runs_dir=runs,
        out_dir=out,
        budget_usd=budget,
        exclude_demo=exclude_demo,
    )
    typer.echo(f"Exported {stats.runs} runs and {stats.probes} probes to {stats.out_dir}")
    typer.echo(f"Preview with: python3 -m http.server -d {stats.out_dir} 8766")


if __name__ == "__main__":
    app()
