"""Headline figures for the report, drawn from paper/results.json.

Palette: three validated categorical hues (blue, orange, aqua; CVD-safe on all pairs) plus a neutral
gray reserved for baselines, which always carries a dashed line and a direct label as secondary encoding.
Every series is labelled directly at its line end, so identity never depends on color alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#6b7280"
INK, MUTED, GRID, BAND = "#19283c", "#5b6575", "#e3e7ee", "#eef2f8"


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
            "font.size": 8.5,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "svg.hashsalt": "loopwork",
            "svg.fonttype": "none",
        }
    )


def frame(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", color=INK, pad=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=4)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def line(ax, xs, ys, color, label, *, dy=0.0, dashed=False, lw=2.0, bold=False, band=None):
    if band is not None:
        lo, hi = band
        ax.fill_between(xs, lo, hi, color=color, alpha=0.13, lw=0)
    ax.plot(
        xs,
        ys,
        color=color,
        lw=lw,
        ls=(0, (4, 2.5)) if dashed else "-",
        marker="o",
        ms=5.5,
        mec="white",
        mew=1.2,
        zorder=3,
    )
    ax.annotate(
        label,
        (xs[-1], ys[-1]),
        xytext=(7, dy),
        textcoords="offset points",
        va="center",
        fontsize=8,
        color=INK,
        fontweight="bold" if bold else "normal",
    )


def save(fig, path: Path) -> None:
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def fig_frozen(data: dict, out: Path) -> None:
    """E1: frozen Inkling is tuned to three passes; multiples of three recover."""
    sweep = data["e1"]["sweep"]
    ks = [1, 2, 3, 4, 6, 8]
    fig, ax = plt.subplots(figsize=(7.5, 2.55))
    fig.subplots_adjust(left=0.075, right=0.80, top=0.86, bottom=0.15)
    frame(
        ax, "Frozen Inkling-2-Mini is tuned to three passes: one pass collapses, four dips, six recovers", "% correct"
    )
    for k in (3, 6):
        ax.axvspan(k - 0.32, k + 0.32, color=BAND, zorder=0)
    ax.text(3, 108, "native k=3", ha="center", fontsize=7.5, color=MUTED)
    ax.text(6, 108, "k=6 recovers", ha="center", fontsize=7.5, color=MUTED)
    for task, label, color, dy in [
        ("add_3d", "3-digit addition", BLUE, 0),
        ("mmlu", "MMLU", ORANGE, 4),
        ("lambada", "LAMBADA", AQUA, -4),
    ]:
        ys = [100 * sweep[task][str(k)]["value"] for k in ks]
        line(ax, ks, ys, color, label, dy=dy)
    ax.set(xticks=ks, xlim=(0.6, 8.4), ylim=(-4, 116), yticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("passes through the shared block (k)", fontsize=8)
    save(fig, out)


def fig_decision(data: dict, out: Path) -> None:
    """E9: decision training flattens the depth curve on held-out public code."""
    real = data["e9"]["test_real"]
    ks = [1, 2, 3, 4]
    fig, ax = plt.subplots(figsize=(7.5, 2.7))
    fig.subplots_adjust(left=0.075, right=0.77, top=0.86, bottom=0.15)
    frame(ax, "Decision training turns a depth spike into a plateau (400 held-out code questions)", "% correct")
    ax.axvspan(2.8, 3.2, color=BAND, zorder=0)
    series = [
        ("base.bare", "Frozen Inkling", GRAY, True, False, 0),
        ("e2lora.bare", "Halo chat LoRA (E2)", ORANGE, False, False, 0),
        ("unfreeze.bare", "Unfrozen core, 323M", AQUA, False, False, -7),
        ("lora.bare", "Decision LoRA, 7.7M", BLUE, False, True, 7),
    ]
    for key, label, color, dashed, bold, dy in series:
        ys = [100 * real[key][str(k)]["acc"] for k in ks]
        line(ax, ks, ys, color, label, dy=dy, dashed=dashed, bold=bold, lw=2.6 if bold else 2.0)
    base1, lora1 = (100 * real[k]["1"]["acc"] for k in ("base.bare", "lora.bare"))
    ax.annotate(
        "",
        xy=(1, lora1 - 2),
        xytext=(1, base1 + 2),
        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.1},
    )
    ax.text(1.06, 40, f"+{lora1 - base1:.0f} pp\nat one pass", fontsize=7.8, color=INK, va="center")
    ax.set(xticks=ks, xlim=(0.8, 4.2), ylim=(20, 100), yticks=[20, 40, 60, 80, 100])
    ax.set_xticks(ks, ["1", "2", "3 (native)", "4"])
    ax.set_xlabel("passes through the shared block (k)", fontsize=8)
    save(fig, out)


def fig_small(data: dict, out: Path) -> None:
    """E0: deep supervision makes a small looped model depth-invariant."""
    loop = data["e0_loop"]
    ks = [1, 2, 3, 4, 5, 6, 7, 8]
    fig, ax = plt.subplots(figsize=(7.5, 2.7))
    fig.subplots_adjust(left=0.075, right=0.77, top=0.86, bottom=0.15)
    frame(ax, "Supervising every pass gives one flat curve from k=1 to k=8 (small looped model, 3 seeds)", "% correct")
    ax.axvspan(0.7, 4.3, color=BAND, zorder=0)
    ax.text(2.5, 92, "training range", ha="center", fontsize=7.5, color=MUTED)
    series = [
        ("e0-loop-fixedk1", "Fixed k=1", GRAY, True, False, 0),
        ("e0-loop-fixedk3", "Fixed k=3", GRAY, True, False, 4),
        ("e0-loop-elastic-u14", "Elastic, uniform k", ORANGE, False, False, -3),
        ("e0-loop-elastic-w14", "Elastic, weighted k", BLUE, False, False, -2),
        ("e0-loop-elastic-dsup", "Elastic + every-pass loss", AQUA, False, True, 6),
    ]
    for key, label, color, dashed, bold, dy in series:
        cells = loop[key]["sweep"]["all"]
        ys = [100 * cells[str(k)]["mean"] for k in ks]
        band = None
        if not dashed:
            band = (
                [100 * (cells[str(k)]["mean"] - cells[str(k)]["sd"]) for k in ks],
                [100 * (cells[str(k)]["mean"] + cells[str(k)]["sd"]) for k in ks],
            )
        line(ax, ks, ys, color, label, dy=dy, dashed=dashed, bold=bold, band=band, lw=2.6 if bold else 2.0)
    ax.set(xticks=ks, xlim=(0.7, 8.3), ylim=(25, 100), yticks=[25, 50, 75, 100])
    ax.set_xlabel("passes at test time (k); shaded bands are ±1 s.d. over seeds", fontsize=8)
    save(fig, out)


def fig_repos(data: dict, out: Path) -> None:
    """Order evaluation: per-repository gain of the Halo adapter at each depth (diverging, zero-centred)."""
    order = data["order_eval"]
    repos = sorted(order["mean"]["by_repo_pp"], key=lambda r: order["mean"]["by_repo_pp"][r])
    fig, ax = plt.subplots(figsize=(7.5, 3.1))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.86, bottom=0.27)
    frame(ax, "Every repository gains away from native depth; native depth is roughly a wash", "")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.axvline(0, color=MUTED, lw=0.9)
    marks = [
        ("1", BLUE, "o", "k=1"),
        ("2", AQUA, "s", "k=2"),
        ("4", ORANGE, "D", "k=4"),
        ("3", GRAY, "X", "k=3 native"),
    ]
    for i, repo in enumerate(repos):
        vals = [order[k]["by_repo_pp"][repo] for k, *_ in marks]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=2.2, zorder=1)
    for k, color, marker, label in marks:
        ax.scatter(
            [order[k]["by_repo_pp"][r] for r in repos],
            range(len(repos)),
            color=color,
            marker=marker,
            s=34,
            edgecolor="white",
            linewidth=0.9,
            zorder=3,
            label=label,
        )
    ax.set_yticks(range(len(repos)), [r.split("/")[1] for r in repos])
    ax.set_xlabel("change in % correct, Halo LoRA minus base (mean of three answer orders)", fontsize=8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        frameon=False,
        fontsize=7.8,
        ncol=4,
        handletextpad=0.2,
        columnspacing=1.0,
    )
    save(fig, out)


def fig_position(data: dict, out: Path) -> None:
    """Off the native depth the frozen model answers by position: share of answers that pick the first option."""
    real = data["audit"]["sets"]["test_real"]
    n = len(real["gold"])
    ks = [1, 2, 3, 4]
    fig, ax = plt.subplots(figsize=(7.5, 2.7))
    fig.subplots_adjust(left=0.075, right=0.75, top=0.86, bottom=0.15)
    frame(ax, "Off its native depth, frozen Inkling answers with the first option (400 code questions)", "% of answers")
    ax.axvspan(2.8, 3.2, color=BAND, zorder=0)
    truth = 100 * real["gold"].count("0") / n
    ax.axhline(truth, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
    ax.text(1.5, truth - 7, f"first option is correct {truth:.0f}% of the time", ha="center", fontsize=7.5, color=MUTED)
    series = [
        ("base.bare", "Frozen Inkling", GRAY, True, False, 11),
        ("e2lora.bare", "Dialogue adapter", ORANGE, False, False, -4),
        ("lora.bare", "Decision adapter", BLUE, False, True, -1),
    ]
    for key, label, color, dashed, bold, dy in series:
        ys = [100 * real["choices"][f"{key}.k{k}"].count("0") / n for k in ks]
        line(ax, ks, ys, color, label, dy=dy, dashed=dashed, bold=bold, lw=2.6 if bold else 2.0)
    first = 100 * real["choices"]["base.bare.k1"].count("0") / n
    ax.annotate(
        f"{first:.0f}% pick the\nfirst option",
        (1, first),
        xytext=(12, 9),
        textcoords="offset points",
        fontsize=7.8,
        color=INK,
        va="center",
    )
    ax.set(xlim=(0.8, 4.2), ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    ax.set_xticks(ks, ["1", "2", "3 (native)", "4"])
    ax.set_xlabel("passes through the shared block (k)", fontsize=8)
    save(fig, out)


def fig_games(data: dict, out: Path) -> None:
    """Game, guardrail and tool scenarios: hosted endpoints (speed) and Inkling by depth (correct of 56)."""
    bench = data["audit"]["sets"]["bench"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 2.75), gridspec_kw={"width_ratios": [1.0, 1.15]})
    fig.subplots_adjust(left=0.07, right=0.80, top=0.84, bottom=0.17, wspace=0.30)
    frame(a, "A   Writing the reasoning costs a second", "% correct, 16 game scenarios")
    names = {
        "baseten-joey-2b": ("Joey-2B", (6, -3)),
        "baseten-elephant-9b": ("Elephant-9B", (6, -3)),
        "baseten-mammoth-27b": ("", (0, 0)),
        "baseten-bison-31b": ("three 26\u201331B models", (13, -3)),
        "baseten-groundhog-26b": ("", (0, 0)),
        "subq-snap": ("SubQ Snap", (7, -1)),
        "baseten-cot-120b": ("reasoning\nendpoint", (-7, 16)),
    }
    for row in data["e7"]["summaries"]:
        pid = row["provider_id"]
        if pid not in names:
            continue
        slow = pid == "baseten-cot-120b"
        x, y = row["p50_latency_ms"], 100 * row["overall_acc"]
        a.scatter(
            [x],
            [y],
            s=46,
            color=ORANGE if slow else BLUE,
            edgecolor="white",
            linewidth=1.0,
            zorder=3,
            marker="D" if slow else "o",
        )
        label, off = names[pid]
        if label:
            a.annotate(
                label,
                (x, y),
                xytext=off,
                textcoords="offset points",
                fontsize=7.4,
                color=INK,
                ha="right" if slow else "left",
                va="center",
            )
    a.set_xscale("log")
    a.set(xlim=(55, 2200), ylim=(30, 108), yticks=[40, 60, 80, 100])
    a.set_xticks([100, 1000], ["100 ms", "1 s"])
    a.minorticks_off()
    a.set_xlabel("median time per decision (live calls)", fontsize=8)
    a.text(60, 33, "circles: decision models, no text generated", fontsize=7.2, color=MUTED)

    frame(b, "B   One model, four depths", "correct of 56 scenarios")
    b.axvspan(2.8, 3.2, color=BAND, zorder=0)
    ks = [1, 2, 3, 4]
    gold = bench["gold"]
    series = [
        ("base.bare", "Frozen Inkling", GRAY, True, False, 0),
        ("e2lora.bare", "Dialogue adapter", ORANGE, False, False, -5),
        ("lora.bare", "Decision adapter", BLUE, False, True, 5),
    ]
    for key, label, color, dashed, bold, dy in series:
        ys = [sum(c == g for c, g in zip(bench["choices"][f"{key}.k{k}"], gold, strict=True)) for k in ks]
        line(b, ks, ys, color, label, dy=dy, dashed=dashed, bold=bold, lw=2.6 if bold else 2.0)
    b.set(xlim=(0.8, 4.2), ylim=(0, 58), yticks=[0, 14, 28, 42, 56])
    b.set_xticks(ks, ["1", "2", "3 (native)", "4"])
    b.set_xlabel("passes (k)", fontsize=8)
    save(fig, out)


def draw_all(data: dict, figdir: Path) -> list[Path]:
    style()
    made = []
    for fn, name in [
        (fig_frozen, "frozen.svg"),
        (fig_decision, "decision.svg"),
        (fig_small, "small.svg"),
        (fig_repos, "repos.svg"),
        (fig_position, "position.svg"),
        (fig_games, "games.svg"),
    ]:
        fn(data, figdir / name)
        made.append(figdir / name)
    return made
