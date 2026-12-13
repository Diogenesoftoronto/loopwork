"""`loopwork data ...`: generate, inspect and summarise synthetic decision data."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Annotated

import typer
from rich import print as rprint

from loopwork.data.mix import DEFAULT_WEIGHTS, FAMILIES, iter_examples, summarize
from loopwork.data.schema import DecisionExample

app = typer.Typer(no_args_is_help=True, help="Synthetic decision data with answers known for sure.")


def _weights(spec: str | None) -> dict[str, float]:
    """`code=2,math=1` or `code,math` (equal weights); empty means the default mix."""
    if not spec:
        return dict(DEFAULT_WEIGHTS)
    out: dict[str, float] = {}
    for part in spec.split(","):
        name, _, val = part.partition("=")
        out[name.strip()] = float(val) if val else 1.0
    return out


def _difficulties(spec: str) -> tuple[int, ...]:
    lo, _, hi = spec.partition("-")
    return tuple(range(int(lo), int(hi or lo) + 1))


@app.command()
def gen(
    *,
    out: Annotated[Path, typer.Option(help="Output .jsonl")],
    n: Annotated[int, typer.Option(help="Number of examples")] = 1000,
    split: Annotated[str, typer.Option(help="train | test")] = "train",
    families: Annotated[str | None, typer.Option(help="e.g. code=2,math=1 (default mix if empty)")] = None,
    difficulty: Annotated[str, typer.Option(help="e.g. 1-5 or 3")] = "1-5",
    seed: int = 0,
) -> None:
    if split not in ("train", "test"):
        raise typer.BadParameter("split must be train or test")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w") as fh:
        for ex in iter_examples(
            n, split=split, seed=seed, weights=_weights(families), difficulties=_difficulties(difficulty)
        ):
            fh.write(ex.to_json() + "\n")
            rows.append(ex)
    rprint(f"[green]wrote {len(rows)} {split} examples to {out}[/]")
    rprint(summarize(rows))


@app.command()
def show(
    family: Annotated[str, typer.Argument(help=f"one of {sorted(FAMILIES)}")],
    difficulty: int = 2,
    seed: int = 0,
    wire: Annotated[bool, typer.Option(help="print the /v1/systemone request body")] = False,
) -> None:
    """Print freshly generated examples of one family (all tasks it produces for one source)."""
    exs = FAMILIES[family](random.Random(f"show:{seed}"), difficulty)
    for ex in exs:
        rprint(f"[bold cyan]== {ex.task}  (difficulty {ex.difficulty}, split {ex.split})[/]")
        if wire:
            print(json.dumps(ex.wire(), indent=2))
        else:
            print(ex.state)
        for q in ex.questions:
            rprint(f"[bold]Q {q.id} ({q.type}):[/] {q.instructions}")
            if isinstance(q.criteria, dict):
                for k, v in q.criteria.items():
                    rprint(f"   {'[green]*[/]' if k == q.answer else ' '} {k}: {v}")
            rprint(f"   answer={q.answer!r}" + (f" target={q.target}" if q.target is not None else ""))
        print()


@app.command()
def stats(path: Path) -> None:
    with path.open() as fh:
        rprint(summarize(DecisionExample.from_json(line) for line in fh if line.strip()))


ULTRACHAT_TRAIN_ROWS = 207_865  # HuggingFaceH4/ultrachat_200k@train_sft


@app.command("export-sft")
def export_sft(
    src: Annotated[Path, typer.Argument(help=".jsonl written by `loopwork data gen`")],
    out: Annotated[Path, typer.Option(help="Halo SFT .jsonl (a `messages` column)")],
    chat_share: Annotated[float, typer.Option(help="share of training conversations to replay from chat data")] = 0.25,
) -> None:
    """One user/assistant conversation per question, in Halo's SFT format.

    Prints the `dataset_ratio` that makes the original chat data (UltraChat, the E2 training set) about
    `chat_share` of the mix, so general ability is replayed alongside the new decision tasks.

    Calibration: where a question has an exact `target`, its `answer` is a sample from that target,
    so cross-entropy on these hard labels has the calibrated distribution as its optimum (in
    expectation); heads trained on `choice_items()` can use the soft target directly.
    """
    n = 0
    with src.open() as fh, out.open("w") as wf:
        for line in fh:
            if not line.strip():
                continue
            ex = DecisionExample.from_json(line)
            for q in ex.questions:
                prompt, completion = ex.render(q)
                msgs = [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]
                wf.write(json.dumps({"messages": msgs, "task": ex.task}, ensure_ascii=False) + "\n")
                n += 1
    ratio = min(1.0, chat_share / (1 - chat_share) * n / ULTRACHAT_TRAIN_ROWS)
    rprint(f"[green]wrote {n} conversations to {out}[/]")
    rprint(f"for a {chat_share:.0%} chat replay share: dataset_ratio: [{ratio:.4f}, 1.0]  (ultrachat, decisions)")


@app.command("fetch-real")
def fetch_real() -> None:
    """Clone the pinned real repos used by the held-out `realcode` family."""
    from loopwork.data.realcode import fetch

    for d in fetch():
        rprint(f"[green]ready[/] {d}")


@app.command("score")
def score_cmd(
    examples: Annotated[Path, typer.Argument(help=".jsonl written by `loopwork data gen`")],
    preds: Annotated[Path | None, typer.Option(help="predictions .jsonl (see loopwork.data.metrics)")] = None,
    baseline: Annotated[str | None, typer.Option(help="uniform | oracle: score a reference point instead")] = None,
    out: Annotated[Path | None, typer.Option(help="write the metrics as JSON here")] = None,
    by: Annotated[str, typer.Option(help="extra slices from example meta, e.g. step")] = "step",
) -> None:
    """Calibrated reward, accuracy, Brier, log loss and calibration error per family, task, difficulty."""
    from loopwork.data.metrics import baseline_predictions, score

    with examples.open() as fh:
        exs = [DecisionExample.from_json(line) for line in fh if line.strip()]
    if baseline:
        rows = baseline_predictions(exs, baseline)
    elif preds:
        with preds.open() as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    else:
        raise typer.BadParameter("pass --preds or --baseline")
    by_meta = tuple(m for m in by.split(",") if m)
    metrics = score(exs, rows, by_meta=by_meta)
    if out:
        out.write_text(json.dumps(metrics, indent=2))
    for key, row in metrics.items():
        if key == "all" or key.startswith(("family:", "task:", *(f"{m}:" for m in by_meta))):
            cols = "  ".join(f"{k}={v:.3f}" for k, v in row.items() if k != "n")
            print(f"{key:28s} n={int(row['n']):5d}  {cols}")


@app.command("fetch-hf")
def fetch_hf(
    names: Annotated[str | None, typer.Option(help="comma list, e.g. gsm8k,tabular (default all)")] = None,
) -> None:
    """Stream capped samples of the Hugging Face sources used by the `hf` family into data/hf/."""
    from loopwork.data.hf import fetch

    for key, n in fetch(set(names.split(",")) if names else None).items():
        rprint(f"[green]{key}[/]: {n}")


@app.command("export-decision")
def export_decision(
    *,
    out: Annotated[Path, typer.Option(help="Local output dir")] = Path("data/decisions/e9"),
    n_train: int = 4000,
    n_test: int = 900,
    n_real: int = 400,
    n_hf: int = 400,
    seed: int = 0,
) -> None:
    """E9 sets (train/val/test_synth/test_real/test_hf/bench) as lettered choice items plus their examples.

    Needs `fetch-real` and `fetch-hf` first. Upload with `modal volume put halo-runs <out> /data/decisions/e9`."""
    from loopwork.clm.decision import build_sets

    rprint(build_sets(out, n_train=n_train, n_test=n_test, n_real=n_real, n_hf=n_hf, seed=seed))
