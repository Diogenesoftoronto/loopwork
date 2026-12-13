"""Aggregate `runs/` into `paper/results.json` and Typst table snippets under `paper/tables/`.

Every number quoted in `paper/paper.typ` should come from here. Seeds are deduplicated per run group
(latest finished run per seed wins); `_demo-*` runs and failed runs are ignored.

    uv run python paper/aggregate.py
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from evidence import audit, order_summary

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = Path(__file__).resolve().parent
TABLES = OUT / "tables"

#: The final full `loopwork reproduce --on modal` batch for E0/E5 started here; earlier runs used older code
#: (and the 12:08-12:15 runs were a quick-scale smoke), so mixing them across seeds would be wrong.
FINAL_BATCH = {"e0-": "20261209-1230", "e5-": "20261209-1230"}


def _group_seed(run_id: str) -> tuple[str, str | None]:
    g = re.sub(r"^\d{8}-\d{4}-", "", run_id)
    m = re.search(r"-s(\d+)$", g)
    return (g[: m.start()], m.group(1)) if m else (g, None)


def load_runs() -> dict[str, dict[str, Path]]:
    """group -> seed (or run_id when unseeded) -> latest finished run dir."""
    out: dict[str, dict[str, Path]] = defaultdict(dict)
    for d in sorted(RUNS.iterdir()):
        if d.name.startswith("_") or not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if meta.get("status") != "done":
            continue
        g, seed = _group_seed(d.name)
        cutoff = next((c for pre, c in FINAL_BATCH.items() if g.startswith(pre)), None)
        if cutoff and d.name[:13] < cutoff:
            continue
        out[g][seed or "latest"] = d  # sorted by timestamp, so later overwrites earlier
    return out


def rows(d: Path, name: str) -> list[dict[str, Any]]:
    p = d / "evals" / name
    return json.loads(p.read_text())["rows"] if p.exists() else []


def ms(xs: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(xs),
        "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "n": len(xs),
        "min": min(xs),
        "max": max(xs),
    }


def seeded_sweep(
    dirs: dict[str, Path], metric: str = "acc", *, control_run: bool = False
) -> dict[str, dict[int, dict[str, float]]]:
    """Mean/sd across seeds per (task, passes). Control runs tag every row with `control`, so keep them."""
    acc: dict[tuple[str, int], list[float]] = defaultdict(list)
    for d in dirs.values():
        for r in rows(d, "loop_sweep.json"):
            ok_ctrl = r["control"] is None or (control_run and not str(r["control"]).endswith("-train"))
            if r["metric"] == metric and ok_ctrl and r["passes"] is not None:
                acc[(r["task"], r["passes"])].append(r["value"])
    out: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for (task, k), xs in acc.items():
        out[task][k] = ms(xs)
    return out


def paired_wins(dirs: dict[str, Path], key: str) -> dict[str, dict[str, Any]]:
    """Per task: mean paired acc diff across seeds and #seeds whose bootstrap CI excludes 0 (+/-)."""
    per: dict[str, list[dict[str, float]]] = defaultdict(list)
    for d in dirs.values():
        p = d / "evals" / "paired_diffs.json"
        if not p.exists():
            continue
        block = json.loads(p.read_text()).get("fresh", {}).get(key, {})
        for task, v in block.items():
            per[task].append(v)
    out = {}
    for task, vs in per.items():
        diffs = [v["acc_diff"] for v in vs]
        out[task] = {
            **ms(diffs),
            "sig_pos": sum(v["acc_ci_lo"] > 0 for v in vs),
            "sig_neg": sum(v["acc_ci_hi"] < 0 for v in vs),
        }
    return out


def fmt(x: dict[str, float] | None, pct: bool = True, sd: bool = True) -> str:
    if not x:
        return "—"
    s = 100 if pct else 1
    return f"{x['mean'] * s:.1f} ± {x['sd'] * s:.1f}" if sd and x["n"] > 1 else f"{x['mean'] * s:.1f}"


def _max_step(d: Path) -> int:
    steps = [json.loads(line).get("step", 0) for line in (d / "metrics.jsonl").read_text().splitlines() if line]
    return max(steps, default=0)


def typ_table(path: Path, header: list[str], body: list[list[str]], caption: str, align: str = "left") -> None:
    cols = len(header)
    cells = ", ".join(f"[*{h}*]" for h in header)
    lines = [
        "#figure(",
        "  kind: table,",
        "  table(",
        f"    columns: {cols},",
        f"    align: (left, {', '.join(['right'] * (cols - 1))}),",
        "    stroke: none,",
        "    table.hline(),",
        f"    {cells},",
        "    table.hline(stroke: 0.5pt),",
    ]
    lines.extend("    " + ", ".join(f"[{c}]" for c in r) + "," for r in body)
    lines += ["    table.hline(),", "  ),", f"  caption: [{caption}],", f") <tab:{path.stem.replace('_', '-')}>"]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    for path in (
        OUT / "order_eval.json",
        ROOT / "data/decisions/local/examples_local.jsonl",
        ROOT / "data/decisions/e9/items_train.jsonl",
    ):
        if not path.exists():
            raise SystemExit(f"Full aggregation requires {path}. Use just paper to compile the published tables.")
    TABLES.mkdir(exist_ok=True)
    R = load_runs()
    res: dict[str, Any] = {
        "groups": {g: sorted(v) for g, v in R.items() if not g.startswith("e9-local-")},
        "run_ids": {
            g: [d.name for d in v.values()]
            for g, v in R.items()
            if not g.endswith("-smoke") and not g.startswith("e9-local-")
        },
    }

    # ---- E0: loop-scaling suite on the toy looped transformer -----------------------------------
    e0_groups = {
        "fixed k=1 (param-matched)": "e0-loop-fixedk1",
        "fixed k=3": "e0-loop-fixedk3",
        "elastic uniform k∈[1,4]": "e0-loop-elastic-u14",
        "elastic weighted k∈[1,4]": "e0-loop-elastic-w14",
        "elastic + deep supervision": "e0-loop-elastic-dsup",
    }
    e0 = {}
    body = []
    for label, g in e0_groups.items():
        sw = seeded_sweep(R[g])
        pw = paired_wins(R[g], "k4_minus_k1")
        e0[g] = {"sweep": sw, "paired_k4_minus_k1": pw}
        allk = sw.get("all", {})
        n = allk.get(1, {}).get("n", 0)
        body.append(
            [label, str(n), fmt(allk.get(1)), fmt(allk.get(2)), fmt(allk.get(3)), fmt(allk.get(4)), fmt(allk.get(8))]
        )
    res["e0_loop"] = e0
    typ_table(
        TABLES / "e0_loop.typ",
        ["Training regime", "seeds", "k=1", "k=2", "k=3", "k=4", "k=8"],
        body,
        "Mean accuracy of the small looped transformer (E0) (%) over five synthetic tasks at test-time pass count k "
        "(mean ± s.d. over seeds). k=8 is beyond the training range.",
    )

    # per-task k4 - k1 paired diffs for the elastic regime
    body = []
    for task, v in sorted(e0["e0-loop-elastic-u14"]["paired_k4_minus_k1"].items()):
        body.append([task, fmt(v), f"{v['sig_pos']}/{v['n']}", f"{v['sig_neg']}/{v['n']}"])
    typ_table(
        TABLES / "e0_paired.typ",
        ["Task", "Δacc k4-k1 (pp)", "seeds CI above 0", "seeds CI below 0"],
        body,
        "Paired per-item bootstrap differences between k=4 and k=1 for the elastic-uniform model.",
    )

    # ---- E0 scaling: looped vs param-matched shallow vs compute-matched deep ------------------
    scale = {}
    body = []
    for size in ["xs", "sm", "md", "lg"]:
        row = [size]
        for arch, k in [("loop", 1), ("loop", 4), ("shallow", 1), ("deep", 1)]:
            g = f"e0-scale-{arch}-{size}"
            if g not in R:
                row.append("—")
                continue
            sw = seeded_sweep(R[g])
            scale.setdefault(g, sw)
            row.append(fmt(sw.get("all", {}).get(k)))
        body.append(row)
    res["e0_scale"] = scale
    typ_table(
        TABLES / "e0_scale.typ",
        ["Size", "looped k=1", "looped k=4", "shallow (param-matched)", "deep (compute-matched)"],
        body,
        "Mean accuracy (%) across sizes in E0. The shallow baseline matches parameters. The deep model matches "
        "k=4 layer calls with unshared weights.",
    )

    # ---- E0 controls -----------------------------------------------------------------------------
    ctrl = {}
    body = []
    for label, g, task in [
        ("shuffled labels", "e0-ctrl-shuffled", "all"),
        ("memorization", "e0-ctrl-memorization", "all"),
        ("frozen core", "e0-ctrl-frozencore", "all"),
        ("planted k-hop (positive)", "e0-ctrl-planted-khop2", "khop2"),
        ("planted, shuffled", "e0-ctrl-planted-shuffled", "khop2"),
        ("prelude-message restart", "e0-ablate-preludemsg-khop2", "khop2"),
    ]:
        if g not in R:
            continue
        sw = seeded_sweep(R[g], control_run=True)
        ctrl[g] = sw
        t = sw.get(task, {})
        body.append([label, task, str(t.get(1, {}).get("n", 0)), fmt(t.get(1)), fmt(t.get(4))])
    res["e0_controls"] = ctrl
    typ_table(
        TABLES / "e0_controls.typ",
        ["Control", "task", "seeds", "k=1", "k=4"],
        body,
        "Control accuracy (%) in E0. The planted positive control reaches ceiling at both tested depths. "
        "Only the last row here shows a large gain from extra passes.",
    )

    # ---- E1: Inkling-2-Mini loop sweep, no training ---------------------------------------------
    d = R["e1-loop-sweep"]["latest"]
    e1: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in rows(d, "loop_sweep.json"):
        if r["control"] is None and r["metric"] in ("acc", "exact"):
            e1[r["task"]][r["passes"]] = r
    e1_ctrl = [r for r in rows(d, "loop_sweep.json") if r["control"]]
    e1_paired = rows(d, "loop_sweep_paired.json")
    res["e1"] = {"sweep": e1, "controls": e1_ctrl, "paired_vs_k3": e1_paired}
    res["e1"]["text_nll"] = {r["passes"]: r["value"] for r in rows(d, "loop_sweep.json") if r["metric"] == "nll"}
    res["e1"]["text_tokens_per_s"] = {
        k.split("@k")[1]: v
        for line in (d / "metrics.jsonl").read_text().splitlines()
        for k, v in json.loads(line).items()
        if k.startswith("sys/text_tokens_per_s@k")
    }
    ks = [1, 2, 3, 4, 6, 8]
    body = []
    for task in sorted(e1):
        body.append(
            [task.replace("_", "\\_")] + [f"{e1[task][k]['value'] * 100:.1f}" if k in e1[task] else "—" for k in ks]
        )
    typ_table(
        TABLES / "e1_sweep.typ",
        ["Task"] + [f"k={k}" for k in ks],
        body,
        "E1 Inkling-2-Mini (frozen, native k=3) accuracy / exact-match (%) vs. test-time pass count. "
        "One H200, no training.",
    )

    # ---- E3: sampler benchmark --------------------------------------------------------------------
    d = R["e3-sampler-bench"]["latest"]
    meta = json.loads((d / "meta.json").read_text())
    res["e3"] = {"pareto": rows(d, "e3_sampler_pareto.json"), "gpu_bench": meta["config"].get("gpu_bench", {})}
    body = []
    for name, v in res["e3"]["gpu_bench"].items():
        body.append(
            [
                name.replace("_", "\\_"),
                f"{v['ms_per_query']:.0f}",
                f"{v['seq_forwards']:.0f}",
                f"{v['seq_layer_calls']:.0f}",
                f"{v['mean_base_logp']:.1f}",
            ]
        )
    typ_table(
        TABLES / "e3_gpu.typ",
        ["Sampler", "ms / query", "seq. forwards", "seq. layer calls", "mean base log p"],
        body,
        "E3 on a tiny, randomly initialized model (H100, 32 tokens, three trials of the same prompt). Times are means after warm-up.",
    )
    pareto: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in res["e3"]["pareto"]:
        pareto[r["task"]].append((r["layer_calls"], r["value"]))
    body = []
    for name, pts in pareto.items():
        # Preserve launch order. Sorting tied costs by TV reverses the SMC particle sweep.
        body.append([name.replace("_", "\\_")] + [f"{lc}: {v:.3f}" for lc, v in pts])
    typ_table(
        TABLES / "e3_pareto.typ",
        ["Sampler"] + [f"budget {i + 1}" for i in range(max(len(p) for p in pareto.values()))],
        body,
        "E3 cells give sequential layer calls and total variation (lower is better). Columns use "
        "2, 6, 16 and 40 MH proposals or 4, 8, 16 and 32 SMC particles. Parallel particles add work at equal sequential depth.",
    )

    # ---- E4: CLM heads on frozen Inkling ------------------------------------------------------------
    d = R["e4-inkling-clm"]["latest"]
    e4 = rows(d, "e4_inkling_clm.json")
    res["e4"] = {"run": d.name, "rows": e4, "config": json.loads((d / "meta.json").read_text())["config"]}
    detail = json.loads((d / "evals/inkling_clm_detail.json").read_text())
    res["e4"]["router"] = [
        {k: r[k] for k in ("label", "latency_penalty", "accuracy", "mean_k", "depth_distribution")}
        for r in detail["auto_k_pareto"]
    ]
    idx = {(r["task"], r["metric"], r["passes"], r["control"]): r for r in e4}
    body = []
    for suite in ["e6", "e7", "e8"]:
        for head in ["bare-logprob", "bare-cosine", "clm", "clm-joint"]:
            row = [f"{suite.upper()} {head}"]
            for k in [1, 2, 3, 4]:
                r = idx.get((f"{suite}/{head}", "accuracy", k, None))
                row.append(f"{r['value'] * 100:.0f}" if r else "—")
            controls = [
                r["value"] * 100
                for r in e4
                if r["task"] == f"{suite}/{head}" and r["metric"] == "accuracy" and r["control"]
            ]
            row.append(f"{min(controls):.0f} to {max(controls):.0f}" if controls else "—")
            body.append(row)
    typ_table(
        TABLES / "e4_clm.typ",
        ["Suite / head", "k=1", "k=2", "k=3", "k=4", "shuffled"],
        body,
        "Accuracy (%) on frozen Inkling-2-Mini by suite and pass count in E4 "
        "(chance 25%). The last column gives the range across depths for a head trained on random labels (one seed).",
    )

    # ---- E5: RL arms on the toy model ------------------------------------------------------------------
    e5 = {}
    body = []
    for label, g in [
        ("pretrain fixed k=3", "e5-pretrain-fixedk3"),
        ("pretrain + GRPO fixed k=3", "e5-rl-fixedk3"),
        ("GRPO cold-start looped", "e5-rl-coldstart-loop"),
        ("elastic distill only", "e5-elastic-distill-only"),
        ("elastic → GRPO (concert)", "e5-concert-elastic-then-grpo"),
        ("random-reward GRPO (control)", "e5-ctrl-random-reward-grpo"),
    ]:
        if g not in R:
            continue
        sw = seeded_sweep(R[g], control_run="ctrl" in g)
        e5[g] = sw
        a = sw.get("all", {})
        body.append([label, str(a.get(1, {}).get("n", 0)), fmt(a.get(1)), fmt(a.get(3)), fmt(a.get(4)), fmt(a.get(8))])
    res["e5"] = e5
    typ_table(
        TABLES / "e5_rl.typ",
        ["Arm", "seeds", "k=1", "k=3", "k=4", "k=8"],
        body,
        "Post-training accuracy (%) on the small model at each test depth in E5 (mean ± s.d.).",
    )

    # ---- E6 / E7: live provider decision benchmarks -----------------------------------------------------
    e4_dir = R["e4-inkling-clm"]["latest"]
    suite_items = json.loads((e4_dir / "meta.json").read_text())["config"]["suites"]
    e4_acc = {
        (r["task"], r["passes"]): r
        for r in json.loads((e4_dir / "evals" / "e4_inkling_clm.json").read_text())["rows"]
        if r["metric"] == "accuracy" and r.get("control") is None
    }
    for key, g, _fname in [
        ("e6", "e6-systemone-decision-bench", "benchmark_details.json"),
        ("e7", "e7-ood-doom-quake-itchio", None),
    ]:
        d = R[g]["latest"]
        det = next(d.glob("*details*.json"), None)
        summ = json.loads(det.read_text()).get("summaries", []) if det else []
        res[key] = {"run": d.name, "summaries": summ}
        body = []
        for s in summ:
            if s["provider_id"].startswith(("loopwork", "control:")):
                continue  # the arena's built-in tiny local engine (and its control); Loopwork = Inkling + CLM below
            acc = s.get("overall_acc")
            body.append(
                [
                    s["provider_id"],
                    "live" if s.get("live") else "twin",
                    f"{acc * 100:.0f} [{s.get('ci_lo', 0) * 100:.0f}, {s.get('ci_hi', 0) * 100:.0f}]"
                    if acc is not None
                    else "—",
                    f"{s.get('multihop_acc', float('nan')) * 100:.0f}" if s.get("multihop_acc") is not None else "—",
                    f"{s.get('p50_latency_ms', float('nan')):.0f}",
                ]
            )
        for k in (1, 2, 3, 4):
            r = e4_acc.get((f"{key}/clm", k))
            if r is not None:
                body.append(
                    [
                        f"Inkling + CLM, k={k}",
                        "3 seeds",
                        f"{r['value'] * 100:.0f} [{r['ci_lo'] * 100:.0f}, {r['ci_hi'] * 100:.0f}]",
                        "—",
                        "—",
                    ]
                )
        typ_table(
            TABLES / f"{key}_providers.typ",
            ["Provider", "mode", "acc % [95% CI]", "multi-hop %", "p50 ms"],
            body,
            f"{key.upper()} decisions (n={suite_items[key]}). Loopwork uses the frozen E4 dual encoder. "
            "Dashes indicate unavailable measurements.",
        )

    # ---- E2: Inkling-2-Mini elastic LoRA vs fixed-k3 control, held-out SFT loss by depth ----------------------
    def last_eval(group: str) -> dict[str, float]:
        d = R.get(group, {}).get("latest")
        if d is None:
            return {}
        found: dict[str, float] = {}
        for line in (d / "metrics.jsonl").read_text().splitlines():
            rec = json.loads(line)
            hits = {k.split("eval_", 1)[1]: v for k, v in rec.items() if "eval_" in k and "@k" in k}
            if hits:
                found = hits
        return found

    ctrl, elas = last_eval("e2-control-fixedk3-eval"), last_eval("e2-elastic-lora-eval")
    ep4_dir = R.get("e2-ep4-expert-lora", {}).get("latest")
    ep4 = last_eval("e2-ep4-expert-lora") if ep4_dir is not None and _max_step(ep4_dir) >= 75 else {}
    res["e2"] = {"control_fixedk3": ctrl, "elastic": elas, "ep4_allpass_expert": ep4}
    res["e2"]["runtime_s"] = {
        g: max(
            json.loads(line).get("train/train_runtime", 0)
            for line in (R[g]["latest"] / "metrics.jsonl").read_text().splitlines()
        )
        for g in ("e2-control-fixedk3", "e2-elastic-lora", "e2-ep4-expert-lora")
    }
    # Include only the measured numerical logs, never a run directory, model or example.
    logs = OUT / "metrics"
    logs.mkdir(exist_ok=True)
    for group in (
        "e2-control-fixedk3",
        "e2-elastic-lora",
        "e2-control-fixedk3-eval",
        "e2-elastic-lora-eval",
        "e2-ep4-expert-lora",
    ):
        source = R[group]["latest"]
        payload = (source / "metrics.jsonl").read_bytes()
        for line in payload.splitlines():
            if any(not isinstance(x, (float, int)) for x in json.loads(line).values()):
                raise ValueError(f"Non-numerical entry in {group}")
        (logs / f"{source.name}.jsonl").write_bytes(payload)
    if ctrl and elas:
        header = (
            ["Depth", "Fixed", "Elastic", "Δ vs fixed", "EP4", "Δ vs fixed"]
            if ep4
            else ["Depth", "Fixed", "Elastic", "Δ vs fixed"]
        )
        body = []
        for k in (1, 2, 3, 4):
            c, e = ctrl.get(f"sft_loss@k{k}"), elas.get(f"sft_loss@k{k}")
            if c is None or e is None:
                continue
            row = [f"k={k}" + (" (native)" if k == 3 else ""), f"{c:.3f}", f"{e:.3f}", f"{e - c:+.3f}"]
            if ep4:
                m = ep4[f"sft_loss@k{k}"]
                row += [f"{m:.3f}", f"{m - c:+.3f}"]
            body.append(row)
        typ_table(
            TABLES / "e2_depth.typ",
            header,
            body,
            "Held-out UltraChat loss in nats per token (lower is better). All three adapters trained on 4,800 sequences. "
            "The fixed and elastic runs each used one H200. EP4 used four H100s. Differences use unrounded loss.",
        )

    # ---- E8 ---------------------------------------------------------------------------------------------
    d = R["e8-agentic-calibration"]["latest"]
    res["e8"] = json.loads((d / "evals" / "e8_summary.json").read_text())

    # ---- E9: decision mix at loop depth k; frozen vs E2 LoRA vs LoRA vs unfrozen core ---------------------
    res["e9"] = e9_tables(R)

    if res["e9"]["local"].get("n") != 322 or res["e9"]["local"].get("repos") != 5:
        raise ValueError("Missing filtered supplementary evaluation")
    res["audit"] = audit(R, res["e9"])
    res["overlap"] = json.loads((OUT / "overlap.json").read_text())
    real = res["audit"]["sets"]["test_real"]
    body = []
    for k, row in real["paired"].items():
        lo, hi = row["cluster_interval_pp"]
        body.append(
            [
                f"k={k}",
                str(row["base_correct"]),
                str(row["lora_head_correct"]),
                str(row["gains"]),
                str(row["losses"]),
                f"{row['delta_pp']:+.2f}",
                f"[{lo:+.1f}, {hi:+.1f}]",
                f"{row['positive_repos']}/8",
            ]
        )
    typ_table(
        TABLES / "e9_paired.typ",
        ["Depth", "Base", "Trained", "Corrected", "New errors", "Δ (pp)", "95% interval", "Repos up"],
        body,
        "E9 original order, 400 public-code questions. Base and trained give correct counts for bare Inkling and decision LoRA with head. Corrected and new errors count changes relative to base. Intervals resample repositories.",
    )
    body = []
    for task, cell in real["by_task_k3"].items():
        n = real["task_counts"][task]
        body.append(
            [
                task.removeprefix("real."),
                str(n),
                *(
                    str(cell[key])
                    for key in ["base.bare", "e2lora.bare", "lora.bare", "lora.head_elastic", "unfreeze.head_elastic"]
                ),
            ]
        )
    typ_table(
        TABLES / "e9_tasks.typ",
        ["Task", "n", "Base", "Chat", "Decision", "Decision + head", "Core + head"],
        body,
        "Correct answers by public-code task at k=3, original order. Base, chat LoRA and decision LoRA use the same letter scorer.",
    )
    raw = json.loads((OUT / "order_eval.json").read_text())
    if raw["items_sha256"] != real["sha256"]:
        raise ValueError("Public-code questions differ between evaluations")
    res["order_eval"] = order_summary(raw, real["repo_order"])
    body = []
    for k, row in res["order_eval"].items():
        lo, hi = row["cluster_interval_pp"]
        body.append(
            [
                f"k={k}" if k != "mean" else "Mean",
                f"{row['base_pct']:.2f}",
                f"{row['elastic_pct']:.2f}",
                f"{row['delta_pp']:+.2f}",
                f"[{lo:+.1f}, {hi:+.1f}]",
                f"{row['positive_repos']}/8",
            ]
        )
    typ_table(
        TABLES / "order_eval.typ",
        ["Depth", "Base (%)", "Halo LoRA (%)", "Δ (pp)", "95% interval", "Repos up"],
        body,
        "Paired letter accuracy on 400 public-code questions averaged over three answer orders. The last row weights the four depths equally. Intervals resample eight repositories, keeping all orders and depths together.",
    )
    seed_counts = []
    for seed in raw["seeds"]:
        totals = []
        for model in ("base", "elastic"):
            by_depth = raw["scores"][model][str(seed)]
            totals.extend([sum(cell["correct"] for cell in by_depth.values()), by_depth["3"]["correct"]])
        seed_counts.append([str(seed), str(totals[0]), str(totals[2]), str(totals[1]), str(totals[3])])
    typ_table(
        TABLES / "order_counts.typ",
        ["Order seed", "Base, all", "Adapter, all", "Base, native", "Adapter, native"],
        seed_counts,
        "Correct decisions in the paired H200 run. Each all-depth column is out of 1,600 and each native-depth column is out of 400. Native decisions are included in the all-depth counts.",
    )
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {OUT / 'results.json'} and {len(list(TABLES.glob('*.typ')))} tables")


E9_ARMS = {"base": "frozen", "e2lora": "E2 chat LoRA", "lora": "decision LoRA", "unfreeze": "unfrozen core attn"}
E9_SETS = {
    "test_synth": "held-out synthetic sources",
    "test_real": "held-out real repositories",
    "test_hf": "held-out public datasets",
    "bench": "E6/E7/E8 decision suites",
}


def e9_tables(R: dict[str, dict[str, Path]]) -> dict[str, Any]:
    """One table per eval set (scorer x depth, accuracy and Brier), plus WikiText NLL by arm and depth."""
    summ: dict[str, dict[str, Any]] = {}
    sweep: list[list[str]] = []
    out: dict[str, Any] = {"lr_sweep": {}}
    for arm, arm_label in E9_ARMS.items():
        cands = []
        for g, seeds in R.items():
            if (g == f"e9-decision-{arm}" or g.startswith(f"e9-decision-{arm}-lr")) and not g.endswith("-smoke"):
                f = seeds["latest"] / "evals" / "e9_summary.json"
                if f.exists():
                    cands.append((g, json.loads(f.read_text())))
        if not cands:
            continue
        if arm in ("lora", "unfreeze"):  # learning-rate sweep: keep the run with the best validation loss
            for g, sm in sorted(cands, key=lambda c: c[1]["e2e_config"]["lr_backbone"]):
                tr = sm["train"]
                k3 = sm["results"]["k3"]["test_synth"]["head_elastic"]["test_synth"]
                sweep.append(
                    [
                        arm_label,
                        f"{sm['e2e_config']['lr_backbone']:g}",
                        f"{tr['best_val_head_nll']:.3f}",
                        f"{tr['best_step']} / {tr['total_steps']}",
                        str(tr["halvings"]),
                        f"{100 * k3['acc']:.1f} / {k3['brier']:.3f}",
                    ]
                )
                out["lr_sweep"][g] = {
                    "lr": sm["e2e_config"]["lr_backbone"],
                    **{k: tr[k] for k in ("best_val_head_nll", "best_step", "total_steps", "halvings")},
                }
            cands.sort(key=lambda c: c[1]["train"]["best_val_head_nll"])
        summ[arm] = cands[0][1]
        out.setdefault("chosen", {})[arm] = cands[0][0]
    if not summ:
        return {}
    if sweep:
        typ_table(
            TABLES / "e9_lr_sweep.typ",
            ["Backbone", "lr", "val. log loss", "best step", "halvings", "synth. k=3"],
            sweep,
            "E9 learning-rate sweep for the trained backbones (3 epochs, k sampled from 1 to 4 per micro-batch, head trained "
            "jointly). Validation log loss is the mean of k=1 and k=4 on 160 validation questions. The run with the "
            "lowest is used in the other E9 tables. The last column is accuracy (%) / Brier of the head on held-out "
            "synthetic sources.",
        )
    scorers = [
        ("base", "bare", "bare Inkling letters"),
        ("base", "bare_t", "bare + temperature"),
        ("base", "head_k", "CLM head, one per k"),
        ("base", "head_elastic", "CLM head, elastic"),
        ("e2lora", "bare", "E2 chat LoRA, letters"),
        ("e2lora", "head_elastic", "E2 chat LoRA + elastic head"),
        ("lora", "bare", "decision LoRA, letters"),
        ("lora", "head_elastic", "decision LoRA + head"),
        ("unfreeze", "bare", "unfrozen core, letters"),
        ("unfreeze", "head_elastic", "unfrozen core + head"),
    ]
    ks = (1, 2, 3, 4)
    out["arms"] = sorted(summ)
    for s_name, s_label in E9_SETS.items():
        body, n = [], 0
        for arm, sc, label in scorers:
            if arm not in summ:
                continue
            cells = []
            for k in ks:
                g = summ[arm]["results"].get(f"k{k}", {}).get(s_name, {}).get(sc, {}).get(s_name)
                if g is None:
                    cells.append("-")
                    continue
                n = int(g["n"])
                pct = 100 * round(g["acc"] * n) / n
                cells.append(f"{pct:.2f} / {g['brier']:.3f}")
                out.setdefault(s_name, {}).setdefault(f"{arm}.{sc}", {})[k] = g
            if any(c != "-" for c in cells):
                body.append([label, *cells])
        if body:
            typ_table(
                TABLES / f"e9_{s_name}.typ",
                ["Scorer", "k=1", "k=2", "k=3 (native)", "k=4"],
                body,
                f"Accuracy (%) / multiclass Brier score on {s_label} (n = {n}). Lower Brier is better. One training run per setting.",
            )
    fam_cols = [
        ("base", "bare", "bare"),
        ("base", "head_k", "frozen+head"),
        ("e2lora", "head_elastic", "E2+head"),
        ("lora", "head_elastic", "LoRA+head"),
        ("unfreeze", "head_elastic", "unfrozen+head"),
    ]
    fam_cols = [c for c in fam_cols if c[0] in summ]
    groups = summ["base"]["results"]["k3"]["test_synth"]["bare"]
    fams = sorted(g.split("/", 1)[1] for g in groups if "/" in g)
    body = []
    for fam in fams:
        key = f"test_synth/{fam}"
        row = [fam, str(int(groups[key]["n"]))]
        for arm, sc, _ in fam_cols:
            g = summ[arm]["results"]["k3"]["test_synth"][sc][key]
            row.append(f"{100 * g['acc']:.0f} / {g['brier']:.2f}")
        body.append(row)
    typ_table(
        TABLES / "e9_families.typ",
        ["Family", "n", *(c[2] for c in fam_cols)],
        body,
        "Accuracy (%) / Brier score by family on held-out synthetic questions at k=3. "
        "Tabular, forecast and diagnosis (ptree) questions have noisy answers by construction, so their accuracy "
        "ceiling is well below 100% and Brier is the meaningful column.",
    )
    out["families_k3"] = {fam: row for fam, row in zip(fams, body, strict=True)}

    out["growing_state"] = e9_growing_state(R, out.get("chosen", {}))
    out["local"] = e9_local(R)

    body = []
    for arm, label in E9_ARMS.items():
        if arm not in summ:
            continue
        before = summ[arm].get("wikitext_nll_before")
        after = [summ[arm]["results"].get(f"k{k}", {}).get("wikitext_nll") for k in ks]
        body.append([label, *(f"{a:.3f}" if a is not None else "-" for a in after)])
        if before:
            body.append([f"{label} (before training)", *(f"{before[str(k)]:.3f}" for k in ks)])
        out.setdefault("wikitext_nll", {})[arm] = {"after": after, "before": before}
    if body:
        typ_table(
            TABLES / "e9_wikitext.typ",
            ["Backbone", "k=1", "k=2", "k=3 (native)", "k=4"],
            body,
            "WikiText-103 test negative log-likelihood (nats/token, 24 x 1,024 tokens) of "
            "each backbone at loop depth k. Lower is better.",
        )
    return out


def e9_growing_state(R: dict[str, dict[str, Path]], chosen: dict[str, str]) -> dict[str, Any]:
    """Sequential diagnosis at k=3, bucketed by how many observations the question has seen.

    Needs the local examples file (`loopwork data export-decision`), since predictions carry only ids."""
    ex_path = ROOT / "data" / "decisions" / "e9" / "examples_test_synth.jsonl"
    if not ex_path.exists():
        return {}
    from loopwork.data.metrics import baseline_predictions, score
    from loopwork.data.schema import DecisionExample

    exs = [DecisionExample.from_json(x) for x in ex_path.read_text().splitlines() if x]
    exs = [e for e in exs if e.task == "seq.diagnose"]
    buckets = {"1-2": (1, 2), "4-8": (4, 8), "12-32": (12, 32)}

    def load(arm: str, sc: str) -> list[dict[str, Any]] | None:
        g = chosen.get(arm)
        d = R.get(g, {}).get("latest") if g else None
        f = d / "preds" / f"test_synth.{sc}.k3.jsonl" if d else None
        return [json.loads(x) for x in f.read_text().splitlines() if x] if f and f.exists() else None

    cols = [
        ("posterior", baseline_predictions(exs, "oracle")),
        ("bare", load("base", "bare")),
        ("frozen+head", load("base", "head_k")),
        ("LoRA+head", load("lora", "head_elastic")),
        ("unfrozen+head", load("unfreeze", "head_elastic")),
    ]
    cols = [(n, pr) for n, pr in cols if pr is not None]
    out: dict[str, Any] = {}
    body = []
    for b, (lo, hi) in buckets.items():
        sub = [e for e in exs if lo <= int(e.meta.get("step", 0)) <= hi]
        ids = {e.id for e in sub}
        row = [b, str(len(sub))]
        for name, preds in cols:
            m = score(sub, [r for r in preds if r["id"] in ids])["all"]
            row.append(f"{100 * m['accuracy']:.0f} / {m['brier']:.2f}")
            out.setdefault(name, {})[b] = m
        body.append(row)
    typ_table(
        TABLES / "e9_growing_state.typ",
        ["Observations", "n", *(n for n, _ in cols)],
        body,
        "Sequential Bayesian diagnosis questions on held-out synthetic sources, asked after 1-32 "
        "observations, at k=3. Cells give accuracy (%) / Brier score. The Bayesian posterior is optimal in expectation. One seed per arm.",
    )
    return out


def e9_local(R: dict[str, dict[str, Path]]) -> dict[str, Any]:
    """The saved E9 models scored on the author's own repositories (`loopwork modal decision-eval`).

    Every number is recomputed from the per-question predictions restricted to the questions in the local
    `examples_local.jsonl`, so a repository removed from that file is removed from every table (the run's
    own summary, computed over the full set at run time, is not used)."""
    ex_path = ROOT / "data" / "decisions" / "local" / "examples_local.jsonl"
    runs = {}
    for bb in E9_ARMS:
        d = R.get(f"e9-local-{bb}", {}).get("latest")
        if d is not None and (d / "preds").exists():
            runs[bb] = d
    if not runs or not ex_path.exists():
        return {}
    from loopwork.data.metrics import score
    from loopwork.data.schema import DecisionExample

    if (
        hashlib.sha256(ex_path.read_bytes()).hexdigest()
        != "5b7cdad969e515e46fb9b30ba8b35a2bc6f83b9a30fd6c1d4e6f55d2d73c0d19"
    ):
        raise ValueError("Supplementary set changed. Review the filtered five-repository snapshot before release.")
    exs = [DecisionExample.from_json(x) for x in ex_path.read_text().splitlines() if x]
    ids = {e.id for e in exs}

    def scored(bb: str, sc: str, k: int) -> dict[str, dict[str, float]]:
        f = runs[bb] / "preds" / f"local.{sc}.k{k}.jsonl"
        preds = [r for r in (json.loads(x) for x in f.read_text().splitlines() if x) if r["id"] in ids]
        if len(preds) != len(ids) or {r["id"] for r in preds} != ids:
            raise ValueError("Incomplete supplementary predictions")
        return score(exs, preds, by_meta=("repo",))

    rows_spec = [
        ("base", "bare", "bare Inkling letters"),
        ("base", "head", "frozen + elastic head"),
        ("e2lora", "bare", "E2 chat LoRA, letters"),
        ("e2lora", "head", "E2 chat LoRA + head"),
        ("lora", "bare", "decision LoRA, letters"),
        ("lora", "head", "decision LoRA + head"),
        ("unfreeze", "bare", "unfrozen core, letters"),
        ("unfreeze", "head", "unfrozen core + head"),
    ]
    rows_spec = [r for r in rows_spec if r[0] in runs]
    cache = {(bb, sc, k): scored(bb, sc, k) for bb, sc, _ in rows_spec for k in (1, 2, 3, 4)}
    out: dict[str, Any] = {"overall": {}, "n": len(exs), "repos": len({e.meta.get("repo") for e in exs})}
    body = []
    for bb, sc, label in rows_spec:
        cells = []
        for k in (1, 2, 3, 4):
            g = cache[bb, sc, k]["all"]
            cells.append(f"{100 * g['accuracy']:.1f} / {g['brier']:.3f}")
            out["overall"].setdefault(f"{bb}.{sc}", {})[k] = g
        body.append([label, *cells])
    typ_table(
        TABLES / "e9_local.typ",
        ["Scorer", "k=1", "k=2", "k=3 (native)", "k=4"],
        body,
        f"Accuracy (%) / Brier score on {len(exs)} questions from {out['repos']} of the author's Python projects. These questions were reserved for evaluation.",
    )
    short = {
        ("base", "bare"): "bare",
        ("base", "head"): "frozen+head",
        ("e2lora", "head"): "E2+head",
        ("lora", "head"): "LoRA+head",
        ("unfreeze", "head"): "unfrozen+head",
    }
    cols = [(bb, sc) for bb, sc, _ in rows_spec if (bb, sc) in short]
    for kind, prefix, title in (("task", "task:", "task"), ("repo", "repo:", "repository")):
        first = cache[cols[0][0], cols[0][1], 3]
        body = []
        for key in sorted(k for k in first if k.startswith(prefix)):
            row = [key.removeprefix(prefix).removeprefix("local/"), str(int(first[key]["n"]))]
            row += [f"{100 * cache[bb, sc, 3][key]['accuracy']:.0f}" for bb, sc in cols]
            body.append(row)
            out.setdefault(kind, {})[key] = {f"{bb}.{sc}": cache[bb, sc, 3][key] for bb, sc in cols}
        typ_table(
            TABLES / f"e9_local_{kind}.typ",
            [title.capitalize(), "n", *(short[c] for c in cols)],
            body,
            f"Accuracy (%) at three passes by {title} on the supplementary sample.",
        )
    return out


if __name__ == "__main__":
    main()
