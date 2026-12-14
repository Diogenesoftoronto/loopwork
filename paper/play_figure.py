"""Draw all matched two-pass Halo trajectories from the archived game runs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from figures import BLUE, GRAY, INK, ORANGE, save, style
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from serving import read

COLOURS = (BLUE, "#088669", ORANGE)


def routes(output: Path) -> None:
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.2))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.10, top=0.92, hspace=0.24, wspace=0.12)
    for row, (game, title) in enumerate((("doom", "DOOM · E1M1"), ("quake", "Quake III · Q3DM1"))):
        points = []
        for col, (prefix, location) in enumerate((("colocated/", "Same host"), ("", "Remote"))):
            ax = axes[row, col]
            records = read(f"{prefix}{game}-elastic")["rows"]
            episodes = [r for r in records if r["policy"] == 2]
            if len(episodes) != 9:
                raise ValueError("Expected 3 goals x 3 orders")
            hits = sum(r["success"] for r in episodes)
            ax.set_title(
                f"{title}    /    {location}     {hits} of 9", fontsize=9.2, color=INK, fontweight="bold", pad=3
            )
            ax.spines[:].set_visible(False)
            ax.set(xticks=[], yticks=[], aspect="equal", facecolor="#f4f7f6")
            for target in (0, 1, 2):
                group = sorted((r for r in episodes if r["target"] == target), key=lambda r: r["seed"])
                c = COLOURS[target]
                goal = np.array(group[0]["goal"]) - np.array(group[0]["initial"][:2])
                ax.add_patch(Circle(goal, 56, facecolor=c + "25", edgecolor=c, lw=1.2, zorder=2))
                points.extend([goal + 56, goal - 56])
                ax.plot([0, goal[0]], [0, goal[1]], ls=(0, (1, 3)), color=GRAY, lw=0.7, zorder=1)
                for r, ls in zip(group, ("-", (0, (4, 2)), (0, (1.5, 1))), strict=True):
                    seq = np.asarray([r["initial"][:2], *[s[:2] for s in r["steps"]]], float)
                    seq = seq - seq[0]
                    points.extend(seq)
                    ax.plot(*seq.T, color=c, lw=1.2, linestyle=ls, alpha=0.80, zorder=3)
                    ax.plot(
                        *seq[-1],
                        marker="o" if r["success"] else "x",
                        ms=4,
                        mew=0.9,
                        mec="white" if r["success"] else c,
                        mfc=c,
                        zorder=4,
                    )
            ax.plot(0, 0, marker="^", ms=6.5, color=INK, mec="white", mew=0.7, zorder=5)
        lo = np.min(points, axis=0) - 45
        hi = np.max(points, axis=0) + 45
        # Keep the same axes across connection types within a map.
        span = max((hi[1] - lo[1]) * 1.56, hi[0] - lo[0])
        mid = (hi[0] + lo[0]) / 2
        for ax in axes[row]:
            ax.set_xlim(mid - span / 2, mid + span / 2)
            ax.set_ylim(lo[1], hi[1])
    handles = [
        Line2D([], [], marker=m, linestyle="none", color=INK, markersize=5, label=t)
        for m, t in (("^", "Start"), ("o", "Reached"), ("x", "Timed out"))
    ]
    handles.extend(
        Line2D([], [], color=c, lw=2, label=t)
        for t, c in zip(("Left", "Ahead", "Right"), (COLOURS[1], COLOURS[0], COLOURS[2]), strict=True)
    )
    fig.legend(
        handles=handles,
        ncol=6,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        frameon=False,
        fontsize=8.2,
        handlelength=1.2,
    )
    save(fig, output)
    output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
