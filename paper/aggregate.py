"""Aggregate `runs/` into `paper/results.json` and Typst table snippets under `paper/tables/`.

Every number quoted in `paper/main.typ` should come from here. Seeds are deduplicated per run group
(latest finished run per seed wins); `_demo-*` runs and failed runs are ignored.

    uv run python paper/aggregate.py
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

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
    TABLES.mkdir(exist_ok=True)
    R = load_runs()
    res: dict[str, Any] = {"groups": {g: sorted(v) for g, v in R.items()}}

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
        "E0 toy looped transformer: mean accuracy (%) over five synthetic tasks at test-time pass count k "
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
        "E0 scaling: mean accuracy (%) across sizes. Shallow matches looped parameters; deep matches looped "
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
        "Dead-fish controls (accuracy %). A real loop effect must vanish under shuffled labels and appear "
        "under the planted positive control.",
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
        "E3 power-sampling on GPU (32 tokens, 3 queries): wall-clock and sequential compute per query.",
    )
    pareto: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for r in res["e3"]["pareto"]:
        pareto[r["task"]].append((r["layer_calls"], r["value"]))
    body = []
    for name, pts in pareto.items():
        pts.sort()
        body.append([name.replace("_", "\\_")] + [f"{lc}: {v:.3f}" for lc, v in pts])
    typ_table(
        TABLES / "e3_pareto.typ",
        ["Sampler"] + [f"budget {i + 1}" for i in range(max(len(p) for p in pareto.values()))],
        body,
        "E3 exact-target benchmark: total-variation distance to the power distribution at increasing "
        "layer-call budgets (layer calls: TV; lower is better).",
    )

    # ---- E4: CLM heads on frozen Inkling ------------------------------------------------------------
    d = R["e4-inkling-clm"]["latest"]
    e4 = rows(d, "e4_inkling_clm.json")
    res["e4"] = {"run": d.name, "rows": e4, "config": json.loads((d / "meta.json").read_text())["config"]}
    idx = {(r["task"], r["metric"], r["passes"], r["control"]): r for r in e4}
    body = []
    for suite in ["e6", "e7", "e8"]:
        for head in ["bare-logprob", "bare-cosine", "clm", "clm-joint"]:
            row = [f"{suite.upper()} {head}"]
            for k in [1, 2, 3, 4]:
                r = idx.get((f"{suite}/{head}", "accuracy", k, None))
                row.append(f"{r['value'] * 100:.0f}" if r else "—")
            r = idx.get((f"{suite}/{head}", "accuracy", 1, "shuffled-labels")) or next(
                (x for x in e4 if x["task"] == f"{suite}/{head}" and x["control"]), None
            )
            row.append(f"{r['value'] * 100:.0f}" if r else "—")
            body.append(row)
    typ_table(
        TABLES / "e4_clm.typ",
        ["Suite / head", "k=1", "k=2", "k=3", "k=4", "shuffled"],
        body,
        "E4 contrastive decision heads on frozen Inkling-2-Mini: accuracy (%) per suite and pass count "
        "(chance 25%). Small n (24/16/16 items); see text for CIs.",
    )

    # ---- E5: RL arms on the toy model ------------------------------------------------------------------
    e5 = {}
    body = []
    for label, g in [
        ("pretrain fixed k=3", "e5-pretrain-fixedk3"),
        ("+ GRPO fixed k=3", "e5-rl-fixedk3"),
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
        "E5 post-training arms on the toy looped model: mean accuracy (%) at test-time k (mean ± s.d.).",
    )

    # ---- E6 / E7: live provider decision benchmarks -----------------------------------------------------
    e4_dir = R["e4-inkling-clm"]["latest"]
    e4_run = e4_dir.name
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
                        f"Loopwork: Inkling-2-Mini + CLM, k={k}",
                        "frozen, 3 seeds",
                        f"{r['value'] * 100:.0f} [{r['ci_lo'] * 100:.0f}, {r['ci_hi'] * 100:.0f}]",
                        "—",
                        "—",
                    ]
                )
        typ_table(
            TABLES / f"{key}_providers.typ",
            ["Provider", "mode", "acc % [95% CI]", "multi-hop %", "p50 ms"],
            body,
            f"{key.upper()} decision benchmark (n={suite_items[key]}). External rows are "
            "live network API calls. Loopwork rows are the E4 dual-encoder CLM head on frozen Inkling-2-Mini at loop depth k "
            f"(same items, run {e4_run}); per-decision latency was not measured in that harness.",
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
    if ctrl and elas:
        header = ["Depth", "fixed-k3 control", "elastic (1 GPU)", "elastic - control"]
        if ep4:
            header += ["all-pass + expert LoRA (4 GPU)", "4 GPU - control"]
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
            "E2 held-out SFT loss (nats/token, UltraChat held-out split, ~200 conversations) of Inkling-2-Mini LoRA "
            "adapters evaluated at every loop depth; lower is better. All arms see the same 4,800 training sequences "
            "(1 GPU: 300 steps x 16; 4 GPU: 75 steps x 64). The 1-GPU arms adapt attention only; the 4-GPU arm (EP4) "
            "also adapts the routed experts and router and supervises all four depths on every micro-batch. One seed per arm.",
        )

    # ---- E8 ---------------------------------------------------------------------------------------------
    d = R["e8-agentic-calibration"]["latest"]
    res["e8"] = json.loads((d / "evals" / "e8_summary.json").read_text())

    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {OUT / 'results.json'} and {len(list(TABLES.glob('*.typ')))} tables")


if __name__ == "__main__":
    main()
