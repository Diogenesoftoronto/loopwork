"""E1 loop sweep, model-agnostic: score every task at every pass count and write schema files.

Dead-fish checks built in:
  * shuffled-key control - the same scores graded against a random answer key must sit at chance;
  * bootstrap CIs on every number, paired CIs for k vs the released k=3 on identical items;
  * held-out NLL and inter-pass KL / top-1 agreement probes on wikitext.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from loopwork.evals import scoring
from loopwork.evals.tasks import McItem, Task, build_tasks
from loopwork.schema import EvalRow, Probe, RunWriter
from loopwork.stats import bootstrap_ci, paired_bootstrap_diff


@dataclass(slots=True, frozen=True)
class SweepConfig:
    passes: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8)
    n_per_task: int = 400
    tasks: tuple[str, ...] = ()  # empty = every registered task
    seed: int = 0
    reference_k: int = 3
    nll_chunks: int = 48
    nll_chunk_len: int = 512
    token_budget: int = 6144

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> SweepConfig:
        d = json.loads(s)
        return cls(
            passes=tuple(d.pop("passes")),
            tasks=tuple(d.pop("tasks")),
            **{k: int(v) for k, v in d.items()},
        )


@dataclass(slots=True)
class _Store:
    results: dict[tuple[str, int], scoring.TaskResult] = field(default_factory=dict)
    tops: dict[int, list] = field(default_factory=dict)


def wikitext_chunks(tok: Any, n: int, length: int):
    import torch
    from datasets import load_dataset

    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = "\n".join(r["text"] for r in wt.select(range(4000)) if r["text"].strip())
    ids = tok(text, add_special_tokens=False)["input_ids"]
    return torch.tensor([ids[i * length : (i + 1) * length] for i in range(n)])


def _rows(task: Task, k: int, lc: int, res: scoring.TaskResult, ctrl: scoring.TaskResult | None) -> list[EvalRow]:
    metric = "acc" if task.is_mc else "exact"
    series: list[tuple[str, Sequence[bool], str | None]] = [(metric, res.correct, None)]
    if res.correct_norm is not None:
        series.append(("acc_norm", res.correct_norm, None))
    if ctrl is not None:
        series.append((metric, ctrl.correct, "shuffled-key"))
    out = []
    for m, vals, control in series:
        ci = bootstrap_ci([float(v) for v in vals])
        out.append(EvalRow(task.name, m, ci.mean, ci.lo, ci.hi, len(vals), k, lc, control, task.chance))
    return out


def run_sweep(model: Any, tok: Any, cfg: SweepConfig, writer: RunWriter, *, text_chunks: Any = None) -> None:
    """`text_chunks` ([n, len] token ids) overrides the wikitext sample used for NLL/divergence probes."""
    import torch

    bos = tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id or 0)
    tasks = build_tasks(list(cfg.tasks) or None, n=cfg.n_per_task, seed=cfg.seed)
    encoded = {t.name: scoring.encode(tok, t) for t in tasks}
    rng = random.Random(1234)
    keys = {
        t.name: [rng.randrange(len(it.choices)) for it in t.items if isinstance(it, McItem)] for t in tasks if t.is_mc
    }
    chunks = text_chunks if text_chunks is not None else wikitext_chunks(tok, cfg.nll_chunks, cfg.nll_chunk_len)
    store, rows = _Store(), []
    geom = scoring.loop_geometry(model)

    def lc(k: int) -> int:
        return scoring.layer_calls(k, **geom)

    writer.meta.config |= {"loop_geometry": geom}

    for k in cfg.passes:
        patched = scoring.set_loop_passes(model, k)
        t0 = time.time()
        metrics: dict[str, float] = {"sys/loop_configs_patched": patched}
        for t in tasks:
            sc = scoring.score(model, encoded[t.name], bos=bos, token_budget=cfg.token_budget)
            res = scoring.grade(t, encoded[t.name], sc)
            ctrl = scoring.grade(t, encoded[t.name], sc, key=keys[t.name]) if t.is_mc else None
            store.results[(t.name, k)] = res
            rows += _rows(t, k, lc(k), res, ctrl)
            metrics[f"eval/{t.name}/{'acc' if t.is_mc else 'exact'}@k{k}"] = sum(res.correct) / len(res.correct)
            if res.nll is not None:
                metrics[f"eval/{t.name}/nll@k{k}"] = sum(res.nll) / len(res.nll)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
        nll, store.tops[k] = scoring.next_token_logprobs(model, chunks)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        per_chunk = nll.mean(1).numpy()
        ci = bootstrap_ci(per_chunk)
        rows.append(EvalRow("wikitext", "nll", ci.mean, ci.lo, ci.hi, len(per_chunk), k, lc(k)))
        metrics |= {
            f"eval/wikitext/nll@k{k}": ci.mean,
            f"sys/text_tokens_per_s@k{k}": chunks.numel() / (time.time() - t1),
            f"sys/task_seconds@k{k}": t1 - t0,
        }
        writer.log(k, **metrics)
        writer.eval("loop_sweep", rows)  # rewrite after each k so the dashboard fills in live
        print(
            f"[k={k}] " + "  ".join(f"{m.split('/')[1]}={v:.3f}" for m, v in metrics.items() if m.startswith("eval/")),
            flush=True,
        )

    _paired_vs_reference(cfg, tasks, store, writer, lc)
    _probes(cfg, store, writer)


def _paired_vs_reference(
    cfg: SweepConfig, tasks: list[Task], store: _Store, writer: RunWriter, lc: Callable[[int], int]
) -> None:
    """Accuracy difference vs the released pass count on identical items (paired bootstrap)."""
    rows = []
    for t in tasks:
        ref = store.results.get((t.name, cfg.reference_k))
        if ref is None:
            continue
        for k in cfg.passes:
            d = paired_bootstrap_diff(
                [float(x) for x in store.results[(t.name, k)].correct], [float(x) for x in ref.correct]
            )
            rows.append(EvalRow(t.name, f"delta_vs_k{cfg.reference_k}", d.mean, d.lo, d.hi, len(ref.correct), k, lc(k)))
    writer.eval("loop_sweep_paired", rows)


def _probes(cfg: SweepConfig, store: _Store, writer: RunWriter) -> None:
    ks = list(cfg.passes)
    agree = [[scoring.top1_agreement(store.tops[a], store.tops[b]) for b in ks] for a in ks]
    kl = [[scoring.topk_kl(store.tops[a], store.tops[b]) for b in ks] for a in ks]
    writer.probe(Probe("top1_agreement", "passes", "passes", ks, ks, agree, "top-1 next-token agreement (wikitext)"))
    writer.probe(
        Probe("interpass_kl", "passes (q)", "passes (p)", ks, ks, kl, "KL(p_row || q_col), nats/token, top-64")
    )
