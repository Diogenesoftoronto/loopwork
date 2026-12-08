"""Controlled local-GPU E5 benchmark: Traditional RL vs. Elastic Self-Distillation vs. Both in Concert.

Every post-training arm starts from the exact same `fixed_k3` pretrained weights (analogous to
`thinkingmachines/Inkling-2-Mini`), trains on 4 target System-1 tasks while holding out `assoc` as an
unrewarded General-Capability Retention check (mirroring Halo's General Check), and executes an
identical post-training step & FLOP budget.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from loopwork.hosts import detect_host
from loopwork.lab.model import LoopedTransformer, LoopedTransformerConfig
from loopwork.lab.probes import run_loop_sweep
from loopwork.lab.tasks import STANDARD_TASKS, VOCAB_SIZE, TaskDataset
from loopwork.lab.train import _BatchPrefetcher, _build_optimizer, _cosine_lr, _unique_run_id
from loopwork.rl.grpo import LoopGRPOConfig, compute_loop_reward, grpo_step_loss
from loopwork.schema import EvalRow, RunMeta, RunWriter

E5Arm = Literal[
    "pretrain_fixedk3",
    "rl_fixedk3",
    "rl_coldstart_loop",
    "elastic_distill_only",
    "concert_elastic_then_grpo",
    "ctrl_random_reward_grpo",
]

TARGET_TASKS: tuple[str, ...] = ("modadd", "khop2", "parity", "pattern")
RETENTION_TASK: str = "assoc"


@dataclass(slots=True, frozen=True)
class E5SuiteConfig:
    runs_dir: Path = Path("runs")
    host: str = field(default_factory=detect_host)
    d_model: int = 192
    n_heads: int = 6
    d_ff: int = 576
    pretrain_steps: int = 3200
    post_steps: int = 750
    concert_elastic_steps: int = 500  # remaining 250 steps run Compute-Aware Loop-GRPO
    batch_size: int = 256
    pretrain_lr: float = 8.0e-4
    elastic_lr: float = 5.0e-4
    rl_lr: float = 2.0e-4
    distill_alpha: float = 0.45
    distill_temp: float = 1.5
    kl_beta: float = 0.03
    loop_cost_penalty: float = 0.025
    rollout_temperature: float = 1.15
    samples_per_depth: int = 2  # 4 depths * 2 = G=8 group size per prompt
    eval_items_per_task: int = 600
    eval_passes: tuple[int, ...] = (1, 2, 3, 4, 6, 8)


def _elastic_distill_step(
    student: LoopedTransformer,
    teacher_k3: LoopedTransformer,
    x: Tensor,
    pos: Tensor,
    y: Tensor,
    *,
    alpha: float,
    temp: float,
) -> Tensor:
    """All-pass E2 elastic loss: `(1-alpha)*CE(p^(k), y) + alpha*T^2*KL(p^(k) || p_teacher^(3))`."""
    ar = torch.arange(x.size(0), device=x.device)
    with torch.no_grad():
        t_logits = teacher_k3(x, num_passes=3)[ar, pos].float() / temp
        t_logp = F.log_softmax(t_logits, dim=-1)

    all_logits = student.forward_all_pass_logits(x, 1, 4)
    losses: list[Tensor] = []
    for lg in all_logits:
        s_raw = lg[ar, pos].float()
        ce = F.cross_entropy(s_raw, y)
        s_logp = F.log_softmax(s_raw / temp, dim=-1)
        s_prob = s_logp.exp()
        # Reverse KL D_KL(student^(k) || teacher^(3)) matching E2 formulation
        rev_kl = (s_prob * (s_logp - t_logp)).sum(dim=-1).mean() * (temp * temp)
        losses.append((1.0 - alpha) * ce + alpha * rev_kl)
    return torch.stack(losses).mean()


def _grpo_rollout_step(
    policy: LoopedTransformer,
    ref_model: LoopedTransformer,
    x: Tensor,
    pos: Tensor,
    y: Tensor,
    *,
    rl_cfg: LoopGRPOConfig,
    samples_per_depth: int,
    fixed_k_only: int | None = None,
    ref_matches_k: bool = False,
    random_rewards: bool = False,
    rng: torch.Generator | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Roll out `G` completions per prompt on GPU and compute Halo-compatible Loop-GRPO loss."""
    bsz = x.size(0)
    ar = torch.arange(bsz, device=x.device)

    if fixed_k_only is not None:
        # Traditional single-depth GRPO: G = 4 * samples_per_depth samples all at `fixed_k_only`
        g = len(rl_cfg.passes_choices) * samples_per_depth
        logits = policy(x, num_passes=fixed_k_only)[ar, pos].float()
        logp = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            ref_lg = ref_model(x, num_passes=fixed_k_only)[ar, pos].float()
            ref_lp_vocab = F.log_softmax(ref_lg, dim=-1)
            probs = F.softmax(logits.detach() / rl_cfg.rollout_temperature, dim=-1)
            actions = torch.multinomial(probs, num_samples=g, replacement=True, generator=rng)  # [B, G]
            ks = torch.full_like(actions, fixed_k_only)
        sel_logp = logp.gather(1, actions).reshape(-1, 1)
        sel_ref_logp = ref_lp_vocab.gather(1, actions).reshape(-1, 1)
    else:
        # Multi-depth Loop-GRPO: `samples_per_depth` rollouts at each k in (1, 2, 3, 4) -> G=8 per prompt
        pass_logits = policy.forward_all_pass_logits(x, 1, 4)
        with torch.no_grad():
            if ref_matches_k:
                ref_pass_logits = ref_model.forward_all_pass_logits(x, 1, 4)
            else:
                ref_k3 = F.log_softmax(ref_model(x, num_passes=3)[ar, pos].float(), dim=-1)
                ref_pass_logits = []

        logp_chunks: list[Tensor] = []
        ref_chunks: list[Tensor] = []
        act_chunks: list[Tensor] = []
        k_chunks: list[Tensor] = []

        for idx, k_val in enumerate(rl_cfg.passes_choices):
            lg_k = pass_logits[idx][ar, pos].float()
            lp_k = F.log_softmax(lg_k, dim=-1)
            with torch.no_grad():
                probs_k = F.softmax(lg_k.detach() / rl_cfg.rollout_temperature, dim=-1)
                act_k = torch.multinomial(
                    probs_k, num_samples=samples_per_depth, replacement=True, generator=rng
                )  # [B, M]
                ref_vocab_k = F.log_softmax(ref_pass_logits[idx][ar, pos].float(), dim=-1) if ref_matches_k else ref_k3
            logp_chunks.append(lp_k.gather(1, act_k))
            ref_chunks.append(ref_vocab_k.gather(1, act_k))
            act_chunks.append(act_k)
            k_chunks.append(torch.full_like(act_k, k_val))

        # Keep each prompt's G=8 group contiguous along row axis!
        actions = torch.cat(act_chunks, dim=1)  # [B, G]
        ks = torch.cat(k_chunks, dim=1)  # [B, G]
        sel_logp = torch.cat(logp_chunks, dim=1).reshape(-1, 1)
        sel_ref_logp = torch.cat(ref_chunks, dim=1).reshape(-1, 1)

    with torch.no_grad():
        if random_rewards:
            rand_u = torch.rand(actions.shape, device=x.device, generator=rng)
            correct = (rand_u > 0.5).float().reshape(-1)
            rewards = correct  # pure coin-flip dead-fish reward
        else:
            correct = (actions == y.unsqueeze(1)).float().reshape(-1)
            rewards = compute_loop_reward(
                correct,
                ks.reshape(-1),
                loop_cost_penalty=0.0 if fixed_k_only is not None else rl_cfg.loop_cost_penalty,
            )

    sup_mask = torch.ones_like(sel_logp)
    out = grpo_step_loss(sel_logp, sup_mask, rewards, rl_cfg, ref_logps=sel_ref_logp)
    stats = {
        "train/loss": float(out.loss.detach().item()),
        "train/pg_loss": float(out.pg_loss.item()),
        "train/kl": float(out.kl_loss.item()),
        "train/reward_mean": float(rewards.mean().item()),
        "train/acc_rollout": float(correct.mean().item()),
        "train/active_groups": out.active_fraction,
    }
    return out.loss, stats


def _evaluate_and_save_arm(
    model: LoopedTransformer,
    *,
    arm: E5Arm,
    seed: int,
    cfg: E5SuiteConfig,
    eval_ds: TaskDataset,
    device: torch.device,
    step_logs: list[tuple[int, dict[str, float]]],
    control_name: str | None = None,
    notes: str = "",
) -> tuple[str, list[EvalRow]]:
    short = f"e5-{arm.replace('_', '-')}-s{seed}"
    run_id = _unique_run_id(short, cfg.runs_dir)
    tags = ["suite:e5_rl", f"arm:{arm}", f"seed:{seed}"]
    if control_name:
        tags.extend([f"control:{control_name}", "deadfish"])

    meta = RunMeta(
        run_id=run_id,
        experiment="E5",
        kind="train",
        host=cfg.host,
        config={
            **asdict(cfg),
            "runs_dir": str(cfg.runs_dir),
            "arm": arm,
            "seed": seed,
            "target_tasks": list(TARGET_TASKS),
            "retention_task": RETENTION_TASK,
            **model.count_params().to_dict(),
        },
        tags=tags,
        notes=notes,
    )

    with RunWriter(cfg.runs_dir, meta, usd_per_hour=0.0) as writer:
        for step, m in step_logs:
            writer.log(step, **m)
        sweep_rows, paired = run_loop_sweep(
            model,
            {"fresh": (eval_ds, control_name)},
            STANDARD_TASKS,
            cfg.eval_passes,
            device=device,
            boot_iters=500,
        )
        writer.eval("loop_sweep", sweep_rows, x="passes")
        if paired:
            writer.artifact("evals/paired_diffs.json", paired)
    return run_id, sweep_rows


def run_e5_seed(seed: int, cfg: E5SuiteConfig | None = None, *, include_deadfish: bool = True) -> dict[str, Any]:
    """Run all E5 arms for one seed starting from an identical `fixed_k3` pretrained checkpoint."""
    cfg = cfg or E5SuiteConfig()
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = LoopedTransformerConfig(
        vocab_size=VOCAB_SIZE,
        max_seq_len=96,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        default_passes=3,
    )
    eval_ds = TaskDataset(
        tasks=STANDARD_TASKS,
        split="eval",
        seed=9999,
        shuffled_labels=False,
        fixed_size_per_task=cfg.eval_items_per_task,
    )

    # 1. Pretrain base `fixed_k3` model across ALL 5 tasks (including `assoc`)
    base_model = LoopedTransformer(model_cfg).to(device)
    pre_ds = TaskDataset(tasks=STANDARD_TASKS, split="train", seed=seed)
    pre_opt = _build_optimizer(base_model, cfg.pretrain_lr, 0.01)
    ar = torch.arange(cfg.batch_size, device=device)
    pre_logs: list[tuple[int, dict[str, float]]] = []
    pre_pf = _BatchPrefetcher(pre_ds, cfg.batch_size, cfg.pretrain_steps)
    try:
        for step in range(1, cfg.pretrain_steps + 1):
            base_model.train()
            lr = _cosine_lr(step - 1, 150, cfg.pretrain_steps, cfg.pretrain_lr, cfg.pretrain_lr * 0.1)
            for pg in pre_opt.param_groups:
                pg["lr"] = lr
            x_c, pos_c, y_c, _ = pre_pf.next_batch()
            x, pos, y = (
                x_c.to(device, non_blocking=True),
                pos_c.to(device, non_blocking=True),
                y_c.to(device, non_blocking=True),
            )
            pre_opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(base_model(x, num_passes=3)[ar, pos], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            pre_opt.step()
            if step % 400 == 0 or step == cfg.pretrain_steps:
                pre_logs.append((step, {"train/loss": round(float(loss.item()), 5), "train/lr": lr}))
    finally:
        pre_pf.close()

    base_model.eval()
    base_state = copy.deepcopy(base_model.state_dict())
    results: dict[str, Any] = {}

    rid, rows = _evaluate_and_save_arm(
        base_model,
        arm="pretrain_fixedk3",
        seed=seed,
        cfg=cfg,
        eval_ds=eval_ds,
        device=device,
        step_logs=pre_logs,
        notes="Pretrained k=3 starting checkpoint across all 5 System-1 tasks.",
    )
    results["pretrain_fixedk3"] = (rid, rows)

    rl_cfg = LoopGRPOConfig(
        group_size=4 * cfg.samples_per_depth,
        passes_choices=(1, 2, 3, 4),
        advantage_method="z_norm",
        pg_formulation="prob_weighted",
        loss_type="grpo",
        kl_beta=cfg.kl_beta,
        min_log_prob=-2.5,
        loop_cost_penalty=cfg.loop_cost_penalty,
        rollout_temperature=cfg.rollout_temperature,
    )

    # Helper to clone starting model
    def _fresh_from_base() -> LoopedTransformer:
        m = LoopedTransformer(model_cfg).to(device)
        m.load_state_dict(copy.deepcopy(base_state))
        return m

    def _run_rl_loop(
        model: LoopedTransformer,
        ref: LoopedTransformer,
        dataset: TaskDataset,
        total_steps: int,
        rng_seed: int,
        *,
        step_offset: int = 0,
        fixed_k_only: int | None = None,
        ref_matches_k: bool = False,
        random_rewards: bool = False,
    ) -> list[tuple[int, dict[str, float]]]:
        opt_local = _build_optimizer(model, cfg.rl_lr, 0.01)
        rng_local = torch.Generator(device=device).manual_seed(rng_seed)
        out_logs: list[tuple[int, dict[str, float]]] = []
        pf = _BatchPrefetcher(dataset, cfg.batch_size, total_steps)
        try:
            for st_i in range(1, total_steps + 1):
                model.train()
                lr_cur = _cosine_lr(st_i - 1, max(10, total_steps // 15), total_steps, cfg.rl_lr, cfg.rl_lr * 0.15)
                for pg in opt_local.param_groups:
                    pg["lr"] = lr_cur
                x_c, pos_c, y_c, _ = pf.next_batch()
                opt_local.zero_grad(set_to_none=True)
                loss_v, st_dict = _grpo_rollout_step(
                    model,
                    ref,
                    x_c.to(device, non_blocking=True),
                    pos_c.to(device, non_blocking=True),
                    y_c.to(device, non_blocking=True),
                    rl_cfg=rl_cfg,
                    samples_per_depth=cfg.samples_per_depth,
                    fixed_k_only=fixed_k_only,
                    ref_matches_k=ref_matches_k,
                    random_rewards=random_rewards,
                    rng=rng_local,
                )
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_local.step()
                if st_i % 60 == 0 or st_i == total_steps:
                    out_logs.append((step_offset + st_i, st_dict))
        finally:
            pf.close()
        return out_logs

    # 2. Arm: Traditional Fixed-k=3 GRPO (750 steps on TARGET_TASKS)
    m_rl_k3 = _fresh_from_base()
    logs = _run_rl_loop(
        m_rl_k3,
        base_model,
        TaskDataset(tasks=TARGET_TASKS, split="train", seed=seed + 100),
        cfg.post_steps,
        seed + 1000,
        fixed_k_only=3,
    )
    results["rl_fixedk3"] = _evaluate_and_save_arm(
        m_rl_k3,
        arm="rl_fixedk3",
        seed=seed,
        cfg=cfg,
        eval_ds=eval_ds,
        device=device,
        step_logs=logs,
        notes="Traditional single-depth GRPO at fixed k=3.",
    )

    # 3. Arm: Cold-Start Multi-Depth Loop-GRPO across k=1..4 (750 steps, no prior elastic distillation)
    m_rl_cold = _fresh_from_base()
    logs = _run_rl_loop(
        m_rl_cold,
        base_model,
        TaskDataset(tasks=TARGET_TASKS, split="train", seed=seed + 100),
        cfg.post_steps,
        seed + 2000,
    )
    results["rl_coldstart_loop"] = _evaluate_and_save_arm(
        m_rl_cold,
        arm="rl_coldstart_loop",
        seed=seed,
        cfg=cfg,
        eval_ds=eval_ds,
        device=device,
        step_logs=logs,
        notes="Cold-start multi-depth Loop-GRPO across k=1..4 without prior elastic distillation.",
    )

    # 4. Arm: Elastic Self-Distillation Only (750 compute-matched steps)
    m_elastic = _fresh_from_base()
    opt = _build_optimizer(m_elastic, cfg.elastic_lr, 0.01)
    ds = TaskDataset(tasks=TARGET_TASKS, split="train", seed=seed + 100)
    logs = []
    concert_snapshot: dict[str, Tensor] | None = None
    el_pf = _BatchPrefetcher(ds, cfg.batch_size, cfg.post_steps)
    try:
        for step in range(1, cfg.post_steps + 1):
            m_elastic.train()
            lr = _cosine_lr(step - 1, 25, cfg.post_steps, cfg.elastic_lr, cfg.elastic_lr * 0.15)
            for pg in opt.param_groups:
                pg["lr"] = lr
            x_c, pos_c, y_c, _ = el_pf.next_batch()
            opt.zero_grad(set_to_none=True)
            loss = _elastic_distill_step(
                m_elastic,
                base_model,
                x_c.to(device, non_blocking=True),
                pos_c.to(device, non_blocking=True),
                y_c.to(device, non_blocking=True),
                alpha=cfg.distill_alpha,
                temp=cfg.distill_temp,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_elastic.parameters(), 1.0)
            opt.step()
            if step == cfg.concert_elastic_steps:
                concert_snapshot = copy.deepcopy(m_elastic.state_dict())
            if step % 60 == 0 or step == cfg.post_steps:
                logs.append((step, {"train/loss": round(float(loss.item()), 5), "train/lr": lr}))
    finally:
        el_pf.close()
    results["elastic_distill_only"] = _evaluate_and_save_arm(
        m_elastic,
        arm="elastic_distill_only",
        seed=seed,
        cfg=cfg,
        eval_ds=eval_ds,
        device=device,
        step_logs=logs,
        notes="E2 Elastic Loop Self-Distillation alone (compute-matched steps).",
    )

    # 5. Arm: IN CONCERT AFTERWARDS (500 steps Elastic Distill -> 250 steps Compute-Aware Loop-GRPO)
    assert concert_snapshot is not None
    m_concert = LoopedTransformer(model_cfg).to(device)
    m_concert.load_state_dict(copy.deepcopy(concert_snapshot))
    ref_elastic = LoopedTransformer(model_cfg).to(device)
    ref_elastic.load_state_dict(copy.deepcopy(concert_snapshot))
    ref_elastic.eval()

    rl_steps_after = cfg.post_steps - cfg.concert_elastic_steps
    logs = _run_rl_loop(
        m_concert,
        ref_elastic,
        TaskDataset(tasks=TARGET_TASKS, split="train", seed=seed + 500),
        rl_steps_after,
        seed + 3000,
        step_offset=cfg.concert_elastic_steps,
        ref_matches_k=True,
    )
    results["concert_elastic_then_grpo"] = _evaluate_and_save_arm(
        m_concert,
        arm="concert_elastic_then_grpo",
        seed=seed,
        cfg=cfg,
        eval_ds=eval_ds,
        device=device,
        step_logs=logs,
        notes="In Concert: Elastic Self-Distillation followed by Compute-Aware Loop-GRPO.",
    )

    # 6. Dead-Fish Control: Random-Reward Loop-GRPO
    if include_deadfish:
        m_ctrl = LoopedTransformer(model_cfg).to(device)
        m_ctrl.load_state_dict(copy.deepcopy(concert_snapshot))
        logs = _run_rl_loop(
            m_ctrl,
            ref_elastic,
            TaskDataset(tasks=TARGET_TASKS, split="train", seed=seed + 500),
            rl_steps_after,
            seed + 4000,
            step_offset=cfg.concert_elastic_steps,
            ref_matches_k=True,
            random_rewards=True,
        )
        results["ctrl_random_reward_grpo"] = _evaluate_and_save_arm(
            m_ctrl,
            arm="ctrl_random_reward_grpo",
            seed=seed,
            cfg=cfg,
            eval_ds=eval_ds,
            device=device,
            step_logs=logs,
            control_name="random-reward-grpo",
            notes="Dead-fish RL control: i.i.d. Bernoulli(0.5) coin-flip rewards independent of correctness.",
        )

    return results


def summarize_e5_suite(all_seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate target-task accuracy, retention-task (`assoc`) accuracy, and macro accuracy across seeds."""
    arms = list(all_seed_results[0].keys())
    summary: dict[str, Any] = {}
    for arm in arms:
        by_k_target: dict[int, list[float]] = {}
        by_k_ret: dict[int, list[float]] = {}
        by_k_all: dict[int, list[float]] = {}
        for seed_res in all_seed_results:
            if arm not in seed_res:
                continue
            _, rows = seed_res[arm]
            for k in (1, 2, 3, 4, 6, 8):
                t_vals = [r.value for r in rows if r.passes == k and r.metric == "acc" and r.task in TARGET_TASKS]
                ret_vals = [r.value for r in rows if r.passes == k and r.metric == "acc" and r.task == RETENTION_TASK]
                all_vals = [r.value for r in rows if r.passes == k and r.metric == "acc" and r.task == "all"]
                if t_vals:
                    by_k_target.setdefault(k, []).append(float(np.mean(t_vals)))
                if ret_vals:
                    by_k_ret.setdefault(k, []).append(float(ret_vals[0]))
                if all_vals:
                    by_k_all.setdefault(k, []).append(float(all_vals[0]))

        summary[arm] = {
            "target_acc": {
                str(k): (round(float(np.mean(v)) * 100, 2), round(float(np.std(v)) * 100, 2))
                for k, v in sorted(by_k_target.items())
            },
            "retention_assoc_acc": {
                str(k): (round(float(np.mean(v)) * 100, 2), round(float(np.std(v)) * 100, 2))
                for k, v in sorted(by_k_ret.items())
            },
            "all_acc": {
                str(k): (round(float(np.mean(v)) * 100, 2), round(float(np.std(v)) * 100, 2))
                for k, v in sorted(by_k_all.items())
            },
        }
    return summary


def run_e5_multi_seed(seeds: tuple[int, ...] = (42, 43, 44), cfg: E5SuiteConfig | None = None) -> dict[str, Any]:
    t0 = time.time()
    all_res = [run_e5_seed(s, cfg, include_deadfish=(i == 0)) for i, s in enumerate(seeds)]
    agg = summarize_e5_suite(all_res)
    agg["elapsed_s"] = round(time.time() - t0, 2)
    return agg
