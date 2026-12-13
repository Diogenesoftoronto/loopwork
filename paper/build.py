"""Build the report and its public assets from the checked-in numerical evidence."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import typst
from evidence import order_summary
from figures import draw_all
from style_tables import style_all

HERE = Path(__file__).resolve().parent
# Same validated hues as figures.py: blue (ours), orange (comparison), gray (unmodified base).
TEAL, NAVY, RUST, INK = "#257de0", "#6b7280", "#f47230", "#19283c"


def curves(data: dict) -> None:
    mpl.rcParams.update(
        {
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "svg.hashsalt": "loopwork",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
    fig.subplots_adjust(left=0.068, right=0.98, top=0.82, bottom=0.28, wspace=0.26)
    for ax, title in zip(
        axes, ("A    UltraChat loss  ·  nats/token ↓", "B    Code decisions  ·  % correct ↑"), strict=True
    ):
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", color=INK, pad=10)
        ax.set_xticks([1, 2, 3, 4], ["1", "2", "3 native", "4"])
        ax.set_xlim(0.8, 4.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color="#dce2e9", lw=0.7)
        ax.axvspan(2.8, 3.2, color="#eff3f8", zorder=-1)
    axes[0].set(ylim=(0.75, 1.55), yticks=[0.8, 1, 1.2, 1.4])
    axes[1].set(ylim=(20, 100), yticks=[20, 40, 60, 80, 100])
    for arm, label, color, marker in [
        ("control_fixedk3", "Fixed LoRA", RUST, "s"),
        ("elastic", "Halo LoRA", TEAL, "o"),
    ]:
        axes[0].plot(
            range(1, 5),
            [data["e2"][arm][f"sft_loss@k{k}"] for k in range(1, 5)],
            label=label,
            color=color,
            marker=marker,
            lw=2,
            ms=5,
        )
    for arm, label, color, marker in [
        ("base_pct", "Base", NAVY, "D"),
        ("elastic_pct", "Halo LoRA", TEAL, "o"),
    ]:
        axes[1].plot(
            range(1, 5),
            [data["order_eval"][str(k)][arm] for k in range(1, 5)],
            label=label,
            color=color,
            marker=marker,
            lw=2,
            ms=5,
        )
    for ax in axes:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=len(ax.lines),
            frameon=False,
            fontsize=8,
            handlelength=1.4,
            columnspacing=1.1,
            handletextpad=0.5,
        )
    fig.savefig(HERE / "figures/depth.svg", metadata={"Date": None})
    plt.close(fig)


def main() -> None:
    data = json.loads((HERE / "results.json").read_text())
    raw = json.loads((HERE / "order_eval.json").read_text())
    public = data["audit"]["sets"]["test_real"]
    if raw["items_sha256"] != public["sha256"] or order_summary(raw, public["repo_order"]) != data["order_eval"]:
        raise ValueError("Order evaluation changed. Refresh paper/results.json and tables first.")
    if data["overlap"] != json.loads((HERE / "overlap.json").read_text()):
        raise ValueError("Overlap screen changed. Refresh paper/results.json first.")
    curves(data)
    figs = draw_all(data, HERE / "figures")
    style_all(HERE / "tables")
    pdf, warnings = typst.compile_with_warnings(str(HERE / "paper.typ"), timestamp=1797116400)
    if warnings:
        raise ValueError(warnings)
    (HERE / "paper.pdf").write_bytes(pdf)
    assets = HERE.parent / "space/assets"
    assets.mkdir(parents=True, exist_ok=True)
    for src in ("paper.pdf", "results.json", "order_eval.json", "figures/depth.svg"):
        shutil.copy2(HERE / src, assets / Path(src).name)
    for fig in figs:
        shutil.copy2(fig, assets / fig.name)


if __name__ == "__main__":
    main()
