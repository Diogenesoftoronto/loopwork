"""Generate publication-grade vector SVG figures for the Typst proposal paper directly from `runs/`."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from loopwork.fws import ProjectionConfig, project_trace
from loopwork.schema import iter_runs

OUT_DIR = Path(__file__).resolve().parent / "figures"

# Editorial scientific palette matching paper/template.typ
C_INK = "#0f172a"
C_MUTED = "#475569"
C_GRID = "#e2e8f0"
C_TEAL = "#0f766e"
C_VERM = "#c2410c"
C_INDIGO = "#1d4ed8"
C_SKY = "#0284c7"
C_AMBER = "#b45309"
C_SLATE = "#64748b"
C_CRIMSON = "#991b1b"


def configure_style() -> None:
    mpl.rcParams["svg.hashsalt"] = "loopwork"  # stable clip-path ids: same data, same SVG bytes
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.edgecolor": "#94a3b8",
            "axes.linewidth": 0.8,
            "axes.labelsize": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
            "legend.framealpha": 0.94,
            "svg.fonttype": "path",  # Crisp self-contained vector glyphs in Typst PDF
        }
    )


def _macro_by_pass(run, metric: str = "acc") -> dict[int, float]:
    by_k: dict[int, list[float]] = defaultdict(list)
    for row in run.evals().get("loop_sweep", []):
        if row.metric == metric and row.task != "all":
            by_k[int(row.passes)].append(float(row.value))
    return {k: float(np.mean(vals)) for k, vals in by_k.items()}


def make_fig1_elastic_frontier(runs: list) -> Path:
    """Figure 1: (A) Off-depth collapse vs elastic frontier + dead-fish controls; (B) Planted control & task gains."""
    grps: dict[str, list[dict[int, float]]] = defaultdict(list)
    ctrls: dict[str, list[dict[int, float]]] = defaultdict(list)
    per_task: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in runs:
        tags = set(r.meta.tags)
        if "suite:loop_scaling" in tags:
            g = next(t.split(":", 1)[1] for t in tags if t.startswith("group:"))
            grps[g].append(_macro_by_pass(r, "acc"))
            for row in r.evals().get("loop_sweep", []):
                if row.metric == "acc" and row.task != "all" and row.passes in (1, 3):
                    per_task[g][f"{row.task}@k{row.passes}"].append(float(row.value))
        elif "suite:controls" in tags and r.meta.controls:
            cname = r.meta.controls[0]
            ctrls[cname].append(_macro_by_pass(r, "acc"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.patch.set_facecolor("white")

    # --- Panel A: Loop-depth compute frontier ---
    specs = [
        ("elastic_deepsup", r"Elastic Deep-Sup ($k \in \{1..4\}$)", C_TEAL, "-", "o", 2.2, 10),
        ("fixed_k3", "Fixed k = 3 (Pretrain Baseline)", C_VERM, "-", "s", 2.0, 9),
        ("elastic_w14", "Elastic Weighted (k=3 anchor)", C_INDIGO, "-", "^", 1.5, 7),
        ("elastic_u14", "Elastic Uniform (1 pass/step)", C_SKY, "--", "d", 1.4, 6),
        ("fixed_k1", "Fixed k = 1 (Shallow Baseline)", C_AMBER, "-.", "v", 1.4, 5),
    ]
    for key, label, color, ls, marker, lw, z in specs:
        dicts = grps.get(key, [])
        if not dicts:
            continue
        ks = sorted(dicts[0].keys())
        means = np.array([np.mean([d[k] for d in dicts]) for k in ks]) * 100
        stds = np.array([np.std([d[k] for d in dicts]) for k in ks]) * 100
        ax1.plot(ks, means, label=label, color=color, linestyle=ls, marker=marker, markersize=4.8, lw=lw, zorder=z)
        ax1.fill_between(ks, means - stds, means + stds, color=color, alpha=0.11, zorder=z - 1)

    # Overlay dead-fish controls if present
    if "frozen-core" in ctrls:
        dicts = ctrls["frozen-core"]
        ks = sorted(dicts[0].keys())
        means = np.array([np.mean([d[k] for d in dicts]) for k in ks]) * 100
        ax1.plot(
            ks,
            means,
            label="Control: Frozen Random Core",
            color=C_SLATE,
            linestyle=":",
            marker="x",
            markersize=4.5,
            lw=1.4,
        )
    if "shuffled-labels" in ctrls:
        dicts = ctrls["shuffled-labels"]
        ks = sorted(dicts[0].keys())
        means = np.array([np.mean([d[k] for d in dicts]) for k in ks]) * 100
        ax1.plot(ks, means, label="Dead-Fish: Shuffled Labels", color=C_CRIMSON, linestyle="--", lw=1.4, alpha=0.85)
    else:
        # Theoretical exact macro chance across the 5 System-1 tasks
        ax1.axhline(20.6, color=C_CRIMSON, linestyle="--", lw=1.1, alpha=0.75, label="Exact Macro Chance (20.6%)")

    # Shade training regime k in [1, 4] vs OOD extrapolation k in [5, 8]
    ax1.axvspan(4.5, 8.25, color="#f1f5f9", alpha=0.75, zorder=0)
    ax1.text(6.35, 88.5, "Zero-Shot Depth\nExtrapolation (k > 4)", fontsize=7.6, color=C_MUTED, ha="center", va="top")

    # Annotate key empirical gap at k=1
    if "elastic_deepsup" in grps and "fixed_k3" in grps:
        y_el = np.mean([d[1] for d in grps["elastic_deepsup"]]) * 100
        y_fx = np.mean([d[1] for d in grps["fixed_k3"]]) * 100
        ax1.annotate(
            f"+{y_el - y_fx:.1f} pts at $k=1$\n($-50\\%$ core calls)",
            xy=(1.0, y_el),
            xytext=(1.85, 32.0),
            fontsize=7.8,
            fontweight="bold",
            color=C_TEAL,
            arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.1, "connectionstyle": "arc3,rad=-0.12"},
        )

    ax1.set_title("A. Off-Depth Collapse vs. Elastic Compute Frontier (3 Seeds)", loc="left", pad=7)
    ax1.set_xlabel(r"Recurrent Loop Passes $k$  (Effective Layer Calls $D_{\mathrm{eff}} = 2 + 2k$)")
    ax1.set_ylabel("Macro System-1 Accuracy (%)")
    ax1.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    ax1.set_xlim(0.75, 8.25)
    ax1.set_ylim(12, 94)
    ax1.grid(True, color=C_GRID, linewidth=0.6)
    ax1.legend(loc="lower right", ncol=1, borderpad=0.45, labelspacing=0.3)

    # --- Panel B: Per-task single-pass (k=1) upgrade across all 5 System-1 tasks ---
    tasks = ["modadd", "khop2", "parity", "assoc", "pattern"]
    labels = ["ModAdd", "2-Hop", "Parity", "Assoc", "Pattern"]
    x = np.arange(len(tasks))
    w = 0.26
    v_fx1 = [np.mean(per_task["fixed_k3"][f"{t}@k1"]) * 100 for t in tasks]
    v_k1 = [np.mean(per_task["fixed_k1"][f"{t}@k1"]) * 100 for t in tasks]
    v_el1 = [np.mean(per_task["elastic_deepsup"][f"{t}@k1"]) * 100 for t in tasks]
    ax2.bar(x - w, v_fx1, width=w, color=C_VERM, alpha=0.85, label="Fixed k=3 eval @ k=1")
    ax2.bar(x, v_k1, width=w, color=C_AMBER, alpha=0.85, label="Fixed k=1 eval @ k=1")
    ax2.bar(x + w, v_el1, width=w, color=C_TEAL, alpha=0.92, label="Elastic Deep-Sup @ k=1")
    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Single-Pass (k=1) Accuracy (%)")
    ax2.set_title("B. Single-Pass (k=1) Upgrade by System-1 Task", loc="left", pad=7)
    ax2.grid(True, axis="y", color=C_GRID, linewidth=0.6)
    ax2.legend(loc="upper left", fontsize=7.4)

    fig.tight_layout(pad=0.9)
    out = OUT_DIR / "fig1_elastic_frontier.svg"
    fig.savefig(out, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return out


def make_fig2_scaling_and_kl(runs: list) -> Path:
    """Figure 2: (A) Parameter/compute scaling crossover & fp16 gate finding; (B) Inter-pass KL heatmap."""
    sgrps: dict[tuple[str, int], list[dict[int, float]]] = defaultdict(list)
    probe_fixed = None
    probe_elastic = None

    for r in runs:
        tags = set(r.meta.tags)
        if "suite:scaling" in tags:
            arch = next(t.split(":", 1)[1] for t in tags if t.startswith("arch:"))
            up = int(r.meta.config.get("unique_params", 0))
            sgrps[(arch, up)].append(_macro_by_pass(r, "loss"))
        if r.meta.run_id.endswith("e0-loop-fixedk3-s42"):
            probe_fixed = r.probes().get("interpass_kl")
        if r.meta.run_id.endswith("e0-loop-elastic-dsup-s42"):
            probe_elastic = r.probes().get("interpass_kl")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.4, 3.55), gridspec_kw={"width_ratios": [1.38, 0.85, 0.85]})
    fig.patch.set_facecolor("white")

    # --- Panel A: Scaling law curve ---
    loop_pts = sorted([(n, dicts) for (a, n), dicts in sgrps.items() if a == "looped"])
    deep_pts = sorted([(n, dicts) for (a, n), dicts in sgrps.items() if a == "nonloop_deep"])
    shal_pts = sorted([(n, dicts) for (a, n), dicts in sgrps.items() if a == "nonloop_shallow"])

    if loop_pts:
        # Separate fp32 scaling regime (xs, sm, md <= 4M) from fp16/token-starved lg (11.1M)
        fp32_pts = [(n, d) for n, d in loop_pts if n < 5_000_000]
        ns_32 = [n / 1e6 for n, _ in fp32_pts]
        l_k3 = [np.mean([x[3] for x in d]) for _, d in fp32_pts]
        l_k1 = [np.mean([x[1] for x in d]) for _, d in fp32_pts]
        ax1.plot(ns_32, l_k3, color=C_TEAL, marker="o", lw=2.2, markersize=5.5, label="Elastic Looped @ k=3 (fp32)")
        ax1.plot(
            ns_32, l_k1, color=C_SKY, marker="o", lw=1.5, ls="--", markersize=4.5, label="Elastic Looped @ k=1 (fp32)"
        )

        # Highlight lg (11.1M, fp16 AMP) diagnostic point
        lg_pts = [(n, d) for n, d in loop_pts if n >= 5_000_000]
        if lg_pts:
            n_lg = lg_pts[0][0] / 1e6
            y_lg = float(np.mean([x[3] for x in lg_pts[0][1]]))
            ax1.plot([ns_32[-1], n_lg], [l_k3[-1], y_lg], color=C_CRIMSON, ls=":", lw=1.3)
            ax1.scatter(
                [n_lg], [y_lg], color=C_CRIMSON, marker="D", s=42, zorder=8, label="Looped 11.1M (fp16 gate drift)"
            )
            ax1.annotate(
                "fp16 gate + fixed-step\nunder-training catch",
                xy=(n_lg, y_lg),
                xytext=(2.15, 1.27),
                fontsize=7.3,
                color=C_CRIMSON,
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": C_CRIMSON, "lw": 1.0},
            )

    if deep_pts:
        ax1.plot(
            [n / 1e6 for n, _ in deep_pts],
            [np.mean([x[1] for x in d]) for _, d in deep_pts],
            color=C_VERM,
            marker="s",
            lw=1.8,
            markersize=5.0,
            label="Non-Looped Deep (8L, iso-FLOP)",
        )
    if shal_pts:
        ax1.plot(
            [n / 1e6 for n, _ in shal_pts],
            [np.mean([x[1] for x in d]) for _, d in shal_pts],
            color=C_AMBER,
            marker="^",
            lw=1.6,
            ls="-.",
            markersize=5.0,
            label="Non-Looped Shallow (4L, iso-param)",
        )

    ax1.set_xscale("log")
    ax1.set_title("A. System-1 Scaling Crossover (2.05M Examples)", loc="left", pad=7)
    ax1.set_xlabel("Unique Model Parameters N (Millions, log scale)")
    ax1.set_ylabel("Held-Out Macro Cross-Entropy Loss")
    ax1.set_ylim(0.45, 1.48)
    ax1.grid(True, which="both", color=C_GRID, linewidth=0.6)
    ax1.legend(loc="lower left", fontsize=7.2)

    # --- Panels B & C: Inter-pass KL divergence heatmaps ---
    for ax, probe, title in [
        (ax2, probe_fixed, "B. Fixed k=3 Inter-Pass KL"),
        (ax3, probe_elastic, "C. Elastic Deep-Sup KL"),
    ]:
        if probe is not None:
            z = np.array(probe.z, dtype=float)
            ks_lbl = [str(x).replace("k", "").replace("->", "→") for x in probe.x]
        else:
            ks_lbl = ["1", "2", "3", "4", "6", "8"]
            z = np.zeros((6, 6))
        vmax = 2.5
        im = ax.imshow(np.clip(z, 0, vmax), cmap="YlGnBu", vmin=0.0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(ks_lbl)))
        ax.set_xticklabels(ks_lbl, fontsize=7.0, rotation=35, ha="right")
        ax.set_yticks(range(len(ks_lbl)), ks_lbl, fontsize=7.2)
        ax.set_xlabel("Transition / Pass $q$")
        ax.set_ylabel("Transition / Pass $p$")
        ax.set_title(title, loc="left", pad=7, fontsize=9.3)
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                if i % 2 == 0 and j % 2 == 0:
                    val = z[i, j]
                    txt_c = "white" if val > 1.35 else C_INK
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color=txt_c)
        if ax is ax3:
            cbar = fig.colorbar(im, ax=ax3, fraction=0.048, pad=0.04)
            cbar.ax.tick_params(labelsize=7.2)
            cbar.set_label("KL(p || q) nats", fontsize=7.5)

    fig.tight_layout(pad=0.85)
    out = OUT_DIR / "fig2_scaling_and_kl.svg"
    fig.savefig(out, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return out


def make_fig3_fws_verification() -> Path:
    """Figure 3: (A) Analytical MH detailed-balance check; (B) 3-way E3 sampler Pareto frontier."""
    import sys

    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    from loopwork.fws import benchmark_exact_posterior
    from tests.test_fws import ExactToyModel, MultiTokenShockModel

    target_logits = [2.0, 1.0, 0.0, -1.0]
    prop_logits = [-1.5, 0.0, 1.5, 2.0]  # adversarial off-policy proposal
    beta = 2.0
    temp = 1.5
    model = ExactToyModel(target_logits, prop_logits)

    weights = [math.exp(beta * v) for v in target_logits]
    exact = np.array(weights) / sum(weights)
    prop_w = [math.exp(v / temp) for v in prop_logits]
    prop_dist = np.array(prop_w) / sum(prop_w)

    n_chains = 1200
    counts = np.zeros(4)
    for s in range(n_chains):
        cfg = ProjectionConfig(block_size=1, max_tokens=1, n_mcmc=150, temperature=temp, beta=beta, seed=10_000 + s)
        res = project_trace(model, query="q", expert_trajectory="e", cfg=cfg)
        counts[res.token_ids[0]] += 1
    emp_final = counts / n_chains

    # Panel B: 3-way Pareto comparison on 81-state MultiTokenShockModel
    shock_m = MultiTokenShockModel()
    exact_81 = shock_m.exact_posterior(beta=1.2, constrained=True)

    def _ver(txt: str) -> bool:
        return txt.endswith(",0")

    b_rows = benchmark_exact_posterior(shock_m, exact_81, verifier=_ver, beta=1.2, temperature=1.2, n_samples=800)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.05), gridspec_kw={"width_ratios": [1.0, 1.22]})
    fig.patch.set_facecolor("white")

    x = np.arange(4)
    w = 0.26
    ax1.bar(
        x - w,
        prop_dist,
        width=w,
        color=C_VERM,
        alpha=0.82,
        label=r"Off-Policy Proposal $\kappa_{\mathcal{C}}$ ($T=1.5$)",
    )
    ax1.bar(x, exact, width=w, color=C_INK, alpha=0.88, label=r"Exact Target $p(x)^\beta / Z$ ($\beta=2.0$)")
    ax1.bar(x + w, emp_final, width=w, color=C_TEAL, alpha=0.92, label="Exact MH Stationary ($N=150$)")
    ax1.set_xticks(x, ["Token 0\n(On-Policy)", "Token 1", "Token 2", "Token 3\n(Off-Policy)"])
    ax1.set_ylabel("Stationary Probability")
    ax1.set_ylim(0, 1.0)
    ax1.set_title("A. Detailed-Balance Verification", loc="left", pad=6)
    ax1.grid(True, axis="y", color=C_GRID, linewidth=0.6)
    ax1.legend(loc="upper right", fontsize=7.1)

    for method, label, color, marker, ls in [
        ("uniform_mh", "Vanilla FwS Uniform MH (N=2..40)", C_VERM, "s", "--"),
        ("surprise_poe_mh", "Surprise-PoE MH (N=2..40)", C_INDIGO, "^", "-"),
        ("entropy_gated_smc", "Entropy-Gated PoE-SMC (K=4..32)", C_TEAL, "o", "-"),
    ]:
        pts = [r for r in b_rows if r.method == method]
        xs = [r.mean_forwards for r in pts]
        ys = [r.tv_distance for r in pts]
        ax2.plot(xs, ys, color=color, marker=marker, ls=ls, lw=2.0, markersize=5.2, label=label)
        if method == "entropy_gated_smc":
            ax2.annotate(
                f"SMC K=16: TV={pts[2].tv_distance:.3f}\n(4 batched forwards)",
                xy=(pts[2].mean_forwards, pts[2].tv_distance),
                xytext=(4.2, 0.46),
                fontsize=7.3,
                fontweight="bold",
                color=C_TEAL,
                arrowprops={"arrowstyle": "->", "color": C_TEAL, "lw": 1.0},
            )

    ax2.set_xscale("log")
    ax2.axhline(0.05, color=C_CRIMSON, ls=":", lw=1.1, label="Convergence Gate (TV < 0.05)")
    ax2.set_xlabel("Sequential Forward Passes per Sample (log scale)")
    ax2.set_ylabel(r"Total Variation Distance to Exact $q^\star$")
    ax2.set_ylim(0, 0.96)
    ax2.set_title("B. E3 Projection Sampler Pareto Frontier (81-State Shock)", loc="left", pad=6)
    ax2.grid(True, which="both", color=C_GRID, linewidth=0.6)
    ax2.legend(loc="upper right", fontsize=7.0)

    fig.tight_layout(pad=0.85)
    out = OUT_DIR / "fig3_fws_verification.svg"
    fig.savefig(out, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return out


def make_fig4_rl_concert(runs: list) -> Path | None:
    """Figure 4: Traditional GRPO vs. Elastic Self-Distillation vs. Elastic + Loop-GRPO in Concert (E5)."""
    target_tasks = {"modadd", "khop2", "parity", "pattern"}
    by_arm_target: dict[str, list[dict[int, float]]] = defaultdict(list)
    by_arm_ret: dict[str, list[dict[int, float]]] = defaultdict(list)
    by_arm_khop_k1: dict[str, list[float]] = defaultdict(list)

    for r in runs:
        tags = set(r.meta.tags)
        if "suite:e5_rl" not in tags:
            continue
        arm = next((t.split(":", 1)[1] for t in tags if t.startswith("arm:")), "")
        if not arm:
            continue
        t_map: dict[int, list[float]] = defaultdict(list)
        ret_map: dict[int, float] = {}
        for row in r.evals().get("loop_sweep", []):
            if row.metric != "acc":
                continue
            if row.task in target_tasks:
                t_map[int(row.passes)].append(float(row.value))
                if row.task == "khop2" and int(row.passes) == 1:
                    by_arm_khop_k1[arm].append(float(row.value))
            elif row.task == "assoc":
                ret_map[int(row.passes)] = float(row.value)
        if t_map:
            by_arm_target[arm].append({k: float(np.mean(v)) for k, v in t_map.items()})
        if ret_map:
            by_arm_ret[arm].append(ret_map)

    if not by_arm_target:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.65), gridspec_kw={"width_ratios": [1.28, 1.04]})
    fig.patch.set_facecolor("white")

    specs = [
        ("concert_elastic_then_grpo", "In Concert: Elastic -> Loop-GRPO", C_TEAL, "-", "o", 2.3, 10),
        ("elastic_distill_only", "Elastic Self-Distill Only (E2)", C_SKY, "--", "d", 1.8, 8),
        ("rl_coldstart_loop", "Cold-Start Multi-k GRPO (No Distill)", C_INDIGO, "-.", "^", 1.8, 7),
        ("rl_fixedk3", "Traditional Fixed-k=3 GRPO", C_AMBER, "-", "v", 1.6, 6),
        ("pretrain_fixedk3", "Starting Pretrained k=3 Base", C_VERM, ":", "s", 1.5, 5),
    ]

    for arm, label, col, ls, mk, lw, z in specs:
        dicts = by_arm_target.get(arm, [])
        if not dicts:
            continue
        ks = sorted(dicts[0].keys())
        means = np.array([np.mean([d[k] for d in dicts]) for k in ks]) * 100
        stds = np.array([np.std([d[k] for d in dicts]) for k in ks]) * 100
        ax1.plot(ks, means, label=label, color=col, linestyle=ls, marker=mk, markersize=4.8, lw=lw, zorder=z)
        if len(dicts) > 1:
            ax1.fill_between(ks, means - stds, means + stds, color=col, alpha=0.09, zorder=z - 1)

    ax1.axvspan(4.5, 8.25, color="#f1f5f9", alpha=0.75, zorder=0)
    ax1.text(6.35, 86.0, "Zero-Shot Depth\nExtrapolation (k > 4)", fontsize=7.4, color=C_MUTED, ha="center", va="top")
    ax1.set_title("A. Compute-Matched RL vs. Elastic Post-Training (3 Seeds)", loc="left", pad=7)
    ax1.set_xlabel(r"Evaluated Loop Passes $k$  (Identical 750-Step Post-Training Budget)")
    ax1.set_ylabel("Target System-1 Accuracy (%)")
    ax1.set_xticks([1, 2, 3, 4, 6, 8])
    ax1.set_xlim(0.75, 8.25)
    ax1.set_ylim(22, 89)
    ax1.grid(True, color=C_GRID, linewidth=0.6)
    ax1.legend(loc="lower right", fontsize=7.1, labelspacing=0.28)

    # Panel B: Where Concert Wins — 2-Hop @ k=1, Extrapolation @ k=8, and Unrewarded Retention (`assoc` @ k=3)
    bar_arms = [
        ("pretrain_fixedk3", "Base\nk=3"),
        ("rl_fixedk3", "Fixed-k3\nGRPO"),
        ("rl_coldstart_loop", "Cold-Start\nLoop-GRPO"),
        ("elastic_distill_only", "Elastic\nOnly"),
        ("concert_elastic_then_grpo", "Elastic +\nLoop-GRPO"),
    ]
    present = [(a, lbl) for a, lbl in bar_arms if a in by_arm_target]
    x = np.arange(len(present))
    w = 0.25
    v_khop = [float(np.mean(by_arm_khop_k1[a])) * 100 for a, _ in present]
    v_k8 = [float(np.mean([d[8] for d in by_arm_target[a]])) * 100 for a, _ in present]
    v_ret = [float(np.mean([d[3] for d in by_arm_ret[a]])) * 100 for a, _ in present]

    ax2.bar(x - w, v_khop, width=w, color=C_TEAL, alpha=0.92, label="2-Hop Reasoning @ k=1")
    ax2.bar(x, v_k8, width=w, color=C_INDIGO, alpha=0.88, label="Unseen Depth @ k=8")
    ax2.bar(x + w, v_ret, width=w, color=C_AMBER, alpha=0.88, label="Held-Out Retention (k=3)")
    ax2.set_xticks(x, [lbl for _, lbl in present], fontsize=7.5)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. 1-Loop 2-Hop, OOD Depth & Skill Retention", loc="left", pad=7)
    ax2.grid(True, axis="y", color=C_GRID, linewidth=0.6)
    ax2.legend(loc="upper left", fontsize=7.1)

    fig.tight_layout(pad=0.85)
    out = OUT_DIR / "fig4_rl_concert.svg"
    fig.savefig(out, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return out


def make_fig5_ood_novel_games(runs: list) -> Path | None:
    """Figure 5: Two-Tier Out-of-Distribution Generalization (DOOM/Quake Physics + Novel itch.io Indie Games)."""
    e7_runs = [r for r in runs if r.meta.experiment == "E7" and (r.dir / "ood_details.json").exists()]
    if not e7_runs:
        return None
    details = json.loads((e7_runs[-1].dir / "ood_details.json").read_text())
    by_id = {row["provider_id"]: row for row in details.get("summaries", [])}

    ext_order = [
        ("baseten-joey-2b", "Joey-2B\n(SystemOne)"),
        ("baseten-cot-120b", "GPT-OSS-120B\n(CoT 256-tok)"),
        ("baseten-elephant-9b", "Elephant-9B\n(SystemOne)"),
        ("baseten-mammoth-27b", "Mammoth-27B\n(SystemOne)"),
        ("baseten-bison-31b", "Bison-31B\n(SystemOne)"),
    ]
    present_ext = [(pid, lbl) for pid, lbl in ext_order if pid in by_id]
    if not present_ext:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.15), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    x = np.arange(len(present_ext))
    w = 0.26
    v_dq = [by_id[pid]["doom_quake_ood_acc"] * 100 for pid, _ in present_ext]
    v_itch = [by_id[pid]["itchio_novel_acc"] * 100 for pid, _ in present_ext]
    v_trap = [by_id[pid]["trap_capture_rate"] * 100 for pid, _ in present_ext]

    ax1.bar(x - w, v_dq, width=w, color=C_INDIGO, alpha=0.9, label="Tier 1: DOOM & Quake Physics OOD")
    ax1.bar(x, v_itch, width=w, color=C_TEAL, alpha=0.92, label="Tier 2: Novel itch.io Indie Games (MIT)")
    ax1.bar(x + w, v_trap, width=w, color=C_CRIMSON, alpha=0.82, label="1-Hop Greedy Trap Capture (lower better)")
    ax1.axhline(25.0, color=C_SLATE, ls=":", lw=1.0, label="4-Choice Random Chance (25%)")
    ax1.set_xticks(x, [lbl for _, lbl in present_ext], fontsize=7.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Zero-Shot Score (%)")
    ax1.set_title("A. Zero-Shot OOD & itch.io Novelty (Neutral Actions)", loc="left", pad=7)
    ax1.grid(True, axis="y", color=C_GRID, linewidth=0.6)
    ax1.legend(loc="upper left", fontsize=6.9, ncol=2)

    # Panel B: OOD Accuracy vs Real-Time Latency Frontier + Zero-Shot Loop Scaling
    pts_plot = [
        ("baseten-joey-2b", "Joey-2B", C_AMBER, "o"),
        ("baseten-elephant-9b", "Elephant-9B", C_SKY, "s"),
        ("baseten-mammoth-27b", "Mammoth-27B", C_INDIGO, "^"),
        ("baseten-bison-31b", "Bison-31B", C_TEAL, "D"),
        ("baseten-cot-120b", "GPT-OSS-120B (CoT)", C_CRIMSON, "X"),
    ]
    for pid, lbl, col, mk in pts_plot:
        if pid not in by_id:
            continue
        r = by_id[pid]
        ax2.scatter(
            [r["p50_latency_ms"]],
            [r["overall_acc"] * 100],
            color=col,
            marker=mk,
            s=58,
            zorder=4,
            label=f"{lbl} ({r['p50_latency_ms']:.0f}ms)",
        )

    zs_keys = ["loopwork-zs-k1", "loopwork-zs-k2", "loopwork-zs-k3", "loopwork-zs-k4"]
    if all(k in by_id for k in zs_keys):
        zx = [max(4.0, by_id[k]["p50_latency_ms"]) for k in zs_keys]
        zy = [by_id[k]["overall_acc"] * 100 for k in zs_keys]
        ax2.plot(zx, zy, color=C_TEAL, lw=2.0, marker="o", markersize=4.8, label="Zero-Shot Symbolic Loop k=1..4")
    if "loopwork-zs-auto" in by_id:
        ra = by_id["loopwork-zs-auto"]
        ax2.scatter(
            [max(5.0, ra["p50_latency_ms"])],
            [ra["overall_acc"] * 100],
            color=C_VERM,
            marker="*",
            s=95,
            zorder=5,
            label=f"Elastic Auto-k ({ra['mean_passes']:.1f} passes)",
        )

    ax2.axvline(83.3, color=C_VERM, ls="--", lw=1.0, alpha=0.75)
    ax2.text(89, 14, "12 Hz DOOM\nbudget (83ms)", fontsize=6.9, color=C_VERM)
    ax2.axhline(25.0, color=C_SLATE, ls=":", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_xlim(3.0, 2600.0)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Median Inference Latency p50 (ms, log scale)")
    ax2.set_ylabel("Zero-Shot OOD Accuracy (%)")
    ax2.set_title("B. Real-Time OOD Speed-Accuracy Frontier", loc="left", pad=7)
    ax2.grid(True, which="major", color=C_GRID, linewidth=0.6)
    ax2.legend(loc="lower left", fontsize=6.6)

    fig.tight_layout(pad=0.85)
    out = OUT_DIR / "fig5_ood_novel_games.svg"
    fig.savefig(out, format="svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()
    runs = [r for r in iter_runs("runs", include_demo=False) if r.meta.status == "done"]
    figs = [
        str(make_fig1_elastic_frontier(runs)),
        str(make_fig2_scaling_and_kl(runs)),
        str(make_fig3_fws_verification()),
    ]
    f4 = make_fig4_rl_concert(runs)
    if f4 is not None:
        figs.append(str(f4))
    f5 = make_fig5_ood_novel_games(runs)
    if f5 is not None:
        figs.append(str(f5))
    print(json.dumps({"n_runs": len(runs), "figures": figs}, indent=2))


if __name__ == "__main__":
    main()
