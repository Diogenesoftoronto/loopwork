"""Structured loop-sweep evaluation, paired bootstrap tests, and mechanistic probes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from loopwork.lab.model import LoopedTransformer
from loopwork.lab.tasks import TASK_SPECS, TaskDataset, decode_tokens, token_to_str
from loopwork.schema import EvalRow, Probe
from loopwork.stats import bootstrap_ci, paired_bootstrap_diff


@dataclass(slots=True, frozen=True)
class SampleRecord:
    task: str
    prompt: str
    target: str
    outputs: dict[str, str]


@torch.no_grad()
def evaluate_task_at_k(
    model: LoopedTransformer,
    input_ids: Tensor,
    eq_pos: Tensor,
    targets: Tensor,
    *,
    num_passes: int,
    device: torch.device,
    batch_size: int = 256,
    amp_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-item (correct_01, ce_loss) float64 arrays of length N."""
    model.eval()
    total = input_ids.size(0)
    correct_parts: list[np.ndarray] = []
    loss_parts: list[np.ndarray] = []

    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        x = input_ids[start:end].to(device, non_blocking=True)
        pos = eq_pos[start:end].to(device, non_blocking=True)
        y = targets[start:end].to(device, non_blocking=True)

        if amp_dtype is not None and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(x, num_passes=num_passes)
        else:
            logits = model(x, num_passes=num_passes)

        pred_logits = logits[torch.arange(x.size(0), device=device), pos].float()
        losses = F.cross_entropy(pred_logits, y, reduction="none")
        correct = (pred_logits.argmax(dim=-1) == y).float()
        correct_parts.append(correct.cpu().numpy())
        loss_parts.append(losses.cpu().numpy())

    return np.concatenate(correct_parts).astype(np.float64), np.concatenate(loss_parts).astype(np.float64)


def _mean_chance(tasks: Sequence[str], metric: str) -> float:
    vals = [TASK_SPECS[t].chance_acc if metric == "acc" else TASK_SPECS[t].chance_loss for t in tasks]
    return float(np.mean(vals))


@torch.no_grad()
def run_loop_sweep(
    model: LoopedTransformer,
    eval_datasets: Mapping[str, tuple[TaskDataset, str | None]],
    tasks: Sequence[str],
    passes_list: Sequence[int],
    *,
    device: torch.device,
    batch_size: int = 256,
    boot_iters: int = 2000,
    amp_dtype: torch.dtype | None = None,
) -> tuple[list[EvalRow], dict[str, Any]]:
    """Run loop sweep returning (EvalRow list, paired_diffs artifact dict)."""
    rows: list[EvalRow] = []
    paired_diffs: dict[str, Any] = {}

    for ds_label, (dataset, control_name) in eval_datasets.items():
        per_k_correct: dict[int, dict[str, np.ndarray]] = {}
        per_k_loss: dict[int, dict[str, np.ndarray]] = {}

        for k in passes_list:
            layer_calls = model.effective_depth(k)
            all_correct: list[np.ndarray] = []
            all_loss: list[np.ndarray] = []
            per_k_correct[k] = {}
            per_k_loss[k] = {}

            for task in tasks:
                x, pos, y = dataset.get_fixed_task_tensors(task)
                correct, losses = evaluate_task_at_k(
                    model,
                    x,
                    pos,
                    y,
                    num_passes=k,
                    device=device,
                    batch_size=batch_size,
                    amp_dtype=amp_dtype,
                )
                per_k_correct[k][task] = correct
                per_k_loss[k][task] = losses
                all_correct.append(correct)
                all_loss.append(losses)

                acc_ci = bootstrap_ci(correct, iters=boot_iters, seed=100 + k)
                loss_ci = bootstrap_ci(losses, iters=boot_iters, seed=200 + k)
                spec = TASK_SPECS[task]
                n_items = len(correct)

                rows.append(
                    EvalRow(
                        task=task,
                        metric="acc",
                        value=round(acc_ci.mean, 6),
                        ci_lo=round(acc_ci.lo, 6),
                        ci_hi=round(acc_ci.hi, 6),
                        n=n_items,
                        passes=int(k),
                        layer_calls=int(layer_calls),
                        control=control_name,
                        chance=round(spec.chance_acc, 6),
                    )
                )
                rows.append(
                    EvalRow(
                        task=task,
                        metric="loss",
                        value=round(loss_ci.mean, 6),
                        ci_lo=round(loss_ci.lo, 6),
                        ci_hi=round(loss_ci.hi, 6),
                        n=n_items,
                        passes=int(k),
                        layer_calls=int(layer_calls),
                        control=control_name,
                        chance=round(spec.chance_loss, 6),
                    )
                )

            if len(tasks) > 1:
                cat_c = np.concatenate(all_correct)
                cat_l = np.concatenate(all_loss)
                per_k_correct[k]["all"] = cat_c
                per_k_loss[k]["all"] = cat_l
                acc_ci = bootstrap_ci(cat_c, iters=boot_iters, seed=300 + k)
                loss_ci = bootstrap_ci(cat_l, iters=boot_iters, seed=400 + k)
                rows.append(
                    EvalRow(
                        task="all",
                        metric="acc",
                        value=round(acc_ci.mean, 6),
                        ci_lo=round(acc_ci.lo, 6),
                        ci_hi=round(acc_ci.hi, 6),
                        n=len(cat_c),
                        passes=int(k),
                        layer_calls=int(layer_calls),
                        control=control_name,
                        chance=round(_mean_chance(tasks, "acc"), 6),
                    )
                )
                rows.append(
                    EvalRow(
                        task="all",
                        metric="loss",
                        value=round(loss_ci.mean, 6),
                        ci_lo=round(loss_ci.lo, 6),
                        ci_hi=round(loss_ci.hi, 6),
                        n=len(cat_l),
                        passes=int(k),
                        layer_calls=int(layer_calls),
                        control=control_name,
                        chance=round(_mean_chance(tasks, "loss"), 6),
                    )
                )

        # Paired bootstrap diffs vs k=1 (removes item difficulty variance!)
        if 1 in per_k_correct:
            ds_diffs: dict[str, dict[str, dict[str, float]]] = {}
            task_keys = [*tasks, "all"] if len(tasks) > 1 else list(tasks)
            for k in passes_list:
                if k == 1:
                    continue
                k_key = f"k{k}_minus_k1"
                ds_diffs[k_key] = {}
                for tk in task_keys:
                    d_acc = paired_bootstrap_diff(
                        per_k_correct[k][tk], per_k_correct[1][tk], iters=boot_iters, seed=500 + k
                    )
                    d_loss = paired_bootstrap_diff(per_k_loss[k][tk], per_k_loss[1][tk], iters=boot_iters, seed=600 + k)
                    ds_diffs[k_key][tk] = {
                        "acc_diff": round(d_acc.mean, 6),
                        "acc_ci_lo": round(d_acc.lo, 6),
                        "acc_ci_hi": round(d_acc.hi, 6),
                        "loss_diff": round(d_loss.mean, 6),
                        "loss_ci_lo": round(d_loss.lo, 6),
                        "loss_ci_hi": round(d_loss.hi, 6),
                    }
            paired_diffs[ds_label] = ds_diffs

    return rows, paired_diffs


@torch.no_grad()
def compute_probes(
    model: LoopedTransformer,
    eval_dataset: TaskDataset,
    tasks: Sequence[str],
    *,
    max_passes: int,
    device: torch.device,
    max_items_per_task: int = 256,
    batch_size: int = 128,
    amp_dtype: torch.dtype | None = None,
) -> list[Probe]:
    """Compute logit-lens agreement and inter-pass KL heatmaps as schema Probe objects."""
    model.eval()
    n_pre = model.cfg.n_prelude
    n_core = model.cfg.n_core

    col_labels = [*(f"c{i}" for i in range(n_core)), "coda"]
    pass_labels = [f"k={p}" for p in range(1, max_passes + 1)]
    ll_agree_sum = np.zeros((max_passes, len(col_labels)), dtype=np.float64)
    ll_count = 0

    kl_transitions = [f"k{p}->k{p + 1}" for p in range(1, max_passes)]
    kl_matrix: list[list[float]] = []
    agree_task_matrix: list[list[float]] = []

    for task in tasks:
        x_all, pos_all, _ = eval_dataset.get_fixed_task_tensors(task)
        n_use = min(max_items_per_task, x_all.size(0))
        x_all = x_all[:n_use]
        pos_all = pos_all[:n_use]

        task_kl_sums = np.zeros(max(1, max_passes - 1), dtype=np.float64)
        task_agree_sums = np.zeros(max_passes, dtype=np.float64)
        task_n = 0

        for start in range(0, n_use, batch_size):
            end = min(n_use, start + batch_size)
            x = x_all[start:end].to(device)
            pos = pos_all[start:end].to(device)
            bsz = x.size(0)
            ar = torch.arange(bsz, device=device)

            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    final_logits, probe_states = model.forward_with_probes(x, num_passes=max_passes)
            else:
                final_logits, probe_states = model.forward_with_probes(x, num_passes=max_passes)

            final_pred = final_logits[ar, pos].float().argmax(dim=-1)

            pass_log_probs: list[Tensor] = []
            pass_probs: list[Tensor] = []
            for p_idx in range(max_passes):
                p_logits = probe_states.pass_coda_logits[p_idx][ar, pos].float()
                lp = F.log_softmax(p_logits, dim=-1)
                pass_log_probs.append(lp)
                pass_probs.append(lp.exp())

                agree_final = float((p_logits.argmax(dim=-1) == final_pred).float().sum().item())
                task_agree_sums[p_idx] += agree_final
                ll_agree_sum[p_idx, -1] += agree_final

            for p_idx in range(1, max_passes):
                kl = (pass_probs[p_idx] * (pass_log_probs[p_idx] - pass_log_probs[p_idx - 1])).sum(dim=-1)
                task_kl_sums[p_idx - 1] += float(kl.sum().item())

            lc_states = probe_states.layer_call_states
            for p_idx in range(max_passes):
                for l_idx in range(n_core):
                    state_idx = n_pre + p_idx * n_core + l_idx
                    ll_logits = model.project_to_logits(lc_states[state_idx][ar, pos]).float()
                    ll_agree_sum[p_idx, l_idx] += float((ll_logits.argmax(dim=-1) == final_pred).float().sum().item())

            task_n += bsz
            ll_count += bsz

        kl_matrix.append([round(float(v / max(1, task_n)), 5) for v in task_kl_sums] if max_passes > 1 else [0.0])
        agree_task_matrix.append([round(float(v / max(1, task_n)), 5) for v in task_agree_sums])

    ll_z = [
        [round(float(ll_agree_sum[p, c] / max(1, ll_count)), 5) for c in range(len(col_labels))]
        for p in range(max_passes)
    ]

    return [
        Probe(
            name="logit_lens",
            x_label="layer_call",
            y_label="pass",
            x=col_labels,
            y=pass_labels,
            z=ll_z,
            value_label=f"top1 agreement with final (k={max_passes})",
        ),
        Probe(
            name="interpass_kl",
            x_label="pass_transition",
            y_label="task",
            x=kl_transitions if max_passes > 1 else ["none"],
            y=list(tasks),
            z=kl_matrix,
            value_label="KL(pass_k || pass_{k-1}) nats",
        ),
        Probe(
            name="pass_agreement_by_task",
            x_label="pass",
            y_label="task",
            x=list(range(1, max_passes + 1)),
            y=list(tasks),
            z=agree_task_matrix,
            value_label=f"top1 agreement with final (k={max_passes})",
        ),
    ]


@torch.no_grad()
def collect_samples(
    model: LoopedTransformer,
    eval_dataset: TaskDataset,
    tasks: Sequence[str],
    passes_to_show: Sequence[int],
    *,
    device: torch.device,
    n_per_task: int = 2,
    amp_dtype: torch.dtype | None = None,
) -> list[SampleRecord]:
    model.eval()
    records: list[SampleRecord] = []
    for task in tasks:
        x_all, pos_all, y_all = eval_dataset.get_fixed_task_tensors(task)
        n_use = min(n_per_task, x_all.size(0))
        x = x_all[:n_use].to(device)
        pos = pos_all[:n_use].to(device)
        ar = torch.arange(n_use, device=device)

        preds_by_k: dict[str, list[int]] = {}
        for k in passes_to_show:
            if amp_dtype is not None and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(x, num_passes=k)
            else:
                logits = model(x, num_passes=k)
            preds_by_k[f"k{k}"] = logits[ar, pos].float().argmax(dim=-1).cpu().tolist()

        for i in range(n_use):
            prompt_str = decode_tokens(x_all[i, : int(pos_all[i]) + 1].tolist())
            target_str = token_to_str(int(y_all[i]))
            outputs = {kk: token_to_str(vv[i]) for kk, vv in preds_by_k.items()}
            records.append(SampleRecord(task=task, prompt=prompt_str, target=target_str, outputs=outputs))
    return records
