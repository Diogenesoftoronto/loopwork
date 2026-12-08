"""Training and evaluation driver for E0 looped transformer experiments."""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from loopwork.hosts import detect_host
from loopwork.lab.model import LoopedTransformer, LoopedTransformerConfig, ParamCounts, RestartMode
from loopwork.lab.probes import collect_samples, compute_probes, evaluate_task_at_k, run_loop_sweep
from loopwork.lab.tasks import STANDARD_TASKS, VOCAB_SIZE, TaskDataset
from loopwork.schema import EvalRow, Experiment, RunMeta, RunWriter, new_run_id

KMode = Literal["fixed", "elastic_uniform", "elastic_weighted", "elastic_deep_sup"]
AmpMode = Literal["none", "fp16", "bf16"]


@dataclass(slots=True, frozen=True)
class TrainConfig:
    short_name: str = "e0-smoke"
    experiment: Experiment = "E0"
    runs_dir: Path = Path("runs")
    host: str = field(default_factory=detect_host)
    tasks: tuple[str, ...] = STANDARD_TASKS
    # Architecture
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 384
    n_prelude: int = 1
    n_core: int = 2
    n_coda: int = 1
    restart_mode: RestartMode = "prelude_msg"
    layer_messages: bool = True
    dropout: float = 0.0
    freeze_core: bool = False
    # Loop training schedule
    k_mode: KMode = "elastic_uniform"
    train_k: int = 3
    k_min: int = 1
    k_max: int = 4
    k_weights: tuple[float, ...] = (0.15, 0.20, 0.40, 0.25)
    # Optimization
    steps: int = 1500
    batch_size: int = 256
    lr: float = 1.5e-3
    min_lr: float = 1.5e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    amp: AmpMode = "none"
    # Data & controls
    seed: int = 42
    eval_seed: int = 9999
    shuffled_labels: bool = False
    mem_pool_size: int | None = None
    control_name: str | None = None
    extra_tags: tuple[str, ...] = ()
    notes: str = ""
    # Eval & logging cadence
    log_every: int = 50
    eval_every: int = 250
    eval_items_per_task: int = 600
    quick_eval_items_per_task: int = 200
    eval_passes: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    train_eval_passes: tuple[int, ...] = (1, 2, 3, 4)
    run_probes: bool = True


@dataclass(slots=True, frozen=True)
class TrainResult:
    run_id: str
    run_dir: Path
    gpu_hours: float
    params: ParamCounts
    total_tokens: int
    summary_rows: list[EvalRow]


class _BatchPrefetcher:
    """Background thread overlapping CPU task generation with GPU training."""

    def __init__(self, dataset: TaskDataset, batch_size: int, total_steps: int, qsize: int = 8) -> None:
        self._dataset = dataset
        self._batch_size = batch_size
        self._total_steps = total_steps
        self._q: queue.Queue[tuple[Tensor, Tensor, Tensor, list[str]]] = queue.Queue(maxsize=qsize)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        for _ in range(self._total_steps):
            if self._stop.is_set():
                break
            self._q.put(self._dataset.sample_batch(self._batch_size))

    def next_batch(self) -> tuple[Tensor, Tensor, Tensor, list[str]]:
        return self._q.get()

    def close(self) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break


def _unique_run_id(short_name: str, runs_dir: Path) -> str:
    base = new_run_id(short_name)
    candidate = base
    idx = 2
    while (runs_dir / candidate).exists():
        candidate = f"{base}-{idx}"
        idx += 1
    return candidate


def _cosine_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total - warmup)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _select_amp(amp: AmpMode) -> tuple[torch.dtype | None, bool]:
    if amp == "fp16":
        return torch.float16, True
    if amp == "bf16":
        return torch.bfloat16, False
    return None, False


def _build_optimizer(model: LoopedTransformer, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        pid = id(p)
        if not p.requires_grad or pid in seen:
            continue
        seen.add(pid)
        if p.ndim >= 2 and "emb" not in name:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def _compute_train_loss(
    model: LoopedTransformer,
    x: Tensor,
    pos: Tensor,
    y: Tensor,
    *,
    cfg: TrainConfig,
    k_rng: np.random.Generator,
    k_choices: np.ndarray,
    k_probs: np.ndarray | None,
    amp_dtype: torch.dtype | None,
) -> tuple[Tensor, int, int]:
    ar = torch.arange(x.size(0), device=x.device)
    use_amp = amp_dtype is not None and x.device.type == "cuda"

    if cfg.k_mode == "elastic_deep_sup":
        if use_amp and amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                all_logits = model.forward_all_pass_logits(x, cfg.k_min, cfg.k_max)
                loss = torch.stack([F.cross_entropy(lg[ar, pos].float(), y) for lg in all_logits]).mean()
        else:
            all_logits = model.forward_all_pass_logits(x, cfg.k_min, cfg.k_max)
            loss = torch.stack([F.cross_entropy(lg[ar, pos], y) for lg in all_logits]).mean()
        return loss, cfg.k_max, cfg.k_max

    if cfg.k_mode == "fixed":
        k_step = cfg.train_k
    elif cfg.k_mode == "elastic_uniform":
        k_step = int(k_rng.choice(k_choices))
    elif cfg.k_mode == "elastic_weighted":
        k_step = int(k_rng.choice(k_choices, p=k_probs))
    else:
        msg = f"Unknown k_mode: {cfg.k_mode}"
        raise ValueError(msg)

    if use_amp and amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x, num_passes=k_step)
            loss = F.cross_entropy(logits[ar, pos].float(), y)
    else:
        logits = model(x, num_passes=k_step)
        loss = F.cross_entropy(logits[ar, pos], y)
    return loss, k_step, k_step


def _quick_eval(
    model: LoopedTransformer,
    quick_eval_ds: TaskDataset,
    cfg: TrainConfig,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in cfg.train_eval_passes:
        all_c: list[np.ndarray] = []
        all_l: list[np.ndarray] = []
        for task in cfg.tasks:
            x_e, pos_e, y_e = quick_eval_ds.get_fixed_task_tensors(task)
            c, l_arr = evaluate_task_at_k(model, x_e, pos_e, y_e, num_passes=k, device=device, amp_dtype=amp_dtype)
            all_c.append(c)
            all_l.append(l_arr)
            out[f"eval/{task}_acc@k{k}"] = round(float(c.mean()), 6)
            out[f"eval/{task}_loss@k{k}"] = round(float(l_arr.mean()), 6)
        out[f"eval/acc@k{k}"] = round(float(np.concatenate(all_c).mean()), 6)
        out[f"eval/loss@k{k}"] = round(float(np.concatenate(all_l).mean()), 6)
    return out


def run_experiment(cfg: TrainConfig) -> TrainResult:
    """Train and evaluate one E0 model, writing all outputs via `loopwork.schema.RunWriter`."""
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = _select_amp(cfg.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler and device.type == "cuda")

    model_cfg = LoopedTransformerConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=96,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_prelude=cfg.n_prelude,
        n_core=cfg.n_core,
        n_coda=cfg.n_coda,
        default_passes=cfg.train_k,
        dropout=cfg.dropout,
        restart_mode=cfg.restart_mode,
        layer_messages=cfg.layer_messages,
        freeze_core=cfg.freeze_core,
    )
    model = LoopedTransformer(model_cfg).to(device)
    param_counts = model.count_params()

    tags = [*cfg.extra_tags, f"k_mode:{cfg.k_mode}"]
    if cfg.control_name:
        tags.append(f"control:{cfg.control_name}")
        if "deadfish" not in tags:
            tags.append("deadfish")

    cfg_dict: dict[str, Any] = {
        **asdict(cfg),
        "runs_dir": str(cfg.runs_dir),
        "tasks": list(cfg.tasks),
        "k_weights": list(cfg.k_weights),
        "eval_passes": list(cfg.eval_passes),
        "train_eval_passes": list(cfg.train_eval_passes),
        "extra_tags": list(cfg.extra_tags),
        **param_counts.to_dict(),
        "effective_depth_k1": model.effective_depth(1),
        "effective_depth_k3": model.effective_depth(3),
    }

    run_id = _unique_run_id(cfg.short_name, cfg.runs_dir)
    meta = RunMeta(
        run_id=run_id,
        experiment=cfg.experiment,
        kind="train",
        host=cfg.host,
        config=cfg_dict,
        tags=tags,
        notes=cfg.notes,
    )

    train_ds = TaskDataset(
        tasks=cfg.tasks,
        split="train",
        seed=cfg.seed,
        shuffled_labels=cfg.shuffled_labels,
        fixed_size_per_task=cfg.mem_pool_size,
    )
    eval_ds = TaskDataset(
        tasks=cfg.tasks,
        split="eval",
        seed=cfg.eval_seed,
        shuffled_labels=False,
        fixed_size_per_task=cfg.eval_items_per_task,
    )
    quick_eval_ds = TaskDataset(
        tasks=cfg.tasks,
        split="eval",
        seed=cfg.eval_seed + 1,
        shuffled_labels=False,
        fixed_size_per_task=cfg.quick_eval_items_per_task,
    )

    optimizer = _build_optimizer(model, cfg.lr, cfg.weight_decay)
    k_rng = np.random.default_rng(cfg.seed + 777)
    k_choices = np.arange(cfg.k_min, cfg.k_max + 1)
    k_probs: np.ndarray | None = None
    if cfg.k_mode == "elastic_weighted":
        w = np.asarray(cfg.k_weights, dtype=np.float64)
        if len(w) != len(k_choices):
            msg = f"k_weights length {len(w)} != k range length {len(k_choices)}"
            raise ValueError(msg)
        k_probs = w / w.sum()

    prefetcher = _BatchPrefetcher(train_ds, cfg.batch_size, cfg.steps)
    total_tokens = 0
    total_layer_token_calls = 0
    t_window = time.time()
    tokens_window = 0
    loss_acc = 0.0
    loss_cnt = 0

    try:
        with RunWriter(cfg.runs_dir, meta, usd_per_hour=0.0) as writer:
            for step in range(1, cfg.steps + 1):
                model.train()
                lr = _cosine_lr(step - 1, cfg.warmup_steps, cfg.steps, cfg.lr, cfg.min_lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                x_cpu, pos_cpu, y_cpu, _ = prefetcher.next_batch()
                x = x_cpu.to(device, non_blocking=True)
                pos = pos_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                loss, k_step, eff_k_cost = _compute_train_loss(
                    model,
                    x,
                    pos,
                    y,
                    cfg=cfg,
                    k_rng=k_rng,
                    k_choices=k_choices,
                    k_probs=k_probs,
                    amp_dtype=amp_dtype,
                )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
                scaler.step(optimizer)
                scaler.update()

                step_tokens = int((pos + 1).sum().item())
                total_tokens += step_tokens
                tokens_window += step_tokens
                total_layer_token_calls += step_tokens * model.effective_depth(eff_k_cost)
                loss_acc += float(loss.detach().item())
                loss_cnt += 1

                do_log = step % cfg.log_every == 0 or step in {1, cfg.steps}
                do_eval = (step % cfg.eval_every == 0) or (step == cfg.steps)

                if do_log or do_eval:
                    now = time.time()
                    tok_s = tokens_window / max(1e-6, now - t_window)
                    metrics: dict[str, float] = {
                        "train/loss": round(loss_acc / max(1, loss_cnt), 6),
                        "train/lr": lr,
                        "train/grad_norm": round(grad_norm, 6),
                        "train/k": float(k_step),
                        "train/tokens": float(total_tokens),
                        "train/layer_token_calls": float(total_layer_token_calls),
                        "sys/tokens_per_s": round(tok_s, 2),
                    }
                    loss_acc = 0.0
                    loss_cnt = 0
                    tokens_window = 0
                    t_window = now

                    if do_eval:
                        metrics.update(_quick_eval(model, quick_eval_ds, cfg, device, amp_dtype))
                    writer.log(step, **metrics)

            eval_sets: dict[str, tuple[TaskDataset, str | None]] = (
                {"train_mem": (train_ds, "memorization-train"), "fresh": (eval_ds, "memorization-fresh")}
                if cfg.mem_pool_size is not None
                else {"fresh": (eval_ds, cfg.control_name)}
            )
            sweep_rows, paired_diffs = run_loop_sweep(
                model,
                eval_sets,
                cfg.tasks,
                cfg.eval_passes,
                device=device,
                boot_iters=2000,
                amp_dtype=amp_dtype,
            )
            writer.eval("loop_sweep", sweep_rows, x="passes")
            if paired_diffs:
                writer.artifact("evals/paired_diffs.json", paired_diffs)

            if cfg.run_probes and cfg.n_core > 0:
                probes = compute_probes(
                    model,
                    eval_ds,
                    cfg.tasks,
                    max_passes=max(cfg.eval_passes),
                    device=device,
                    max_items_per_task=256,
                    amp_dtype=amp_dtype,
                )
                for probe in probes:
                    writer.probe(probe)

            sample_ks = [k for k in (1, 2, 3, 4, 6, 8) if k in cfg.eval_passes] or [cfg.eval_passes[0]]
            for rec in collect_samples(
                model,
                eval_ds,
                cfg.tasks,
                sample_ks,
                device=device,
                n_per_task=2,
                amp_dtype=amp_dtype,
            ):
                writer.sample(cfg.steps, rec.prompt, rec.target, rec.outputs)

            summary_target = "all" if len(cfg.tasks) > 1 else cfg.tasks[0]
            summary_rows = [r for r in sweep_rows if r.task == summary_target and r.metric == "acc"]
            run_dir = writer.dir

        return TrainResult(
            run_id=run_id,
            run_dir=run_dir,
            gpu_hours=meta.gpu_hours,
            params=param_counts,
            total_tokens=total_tokens,
            summary_rows=summary_rows,
        )
    finally:
        prefetcher.close()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
