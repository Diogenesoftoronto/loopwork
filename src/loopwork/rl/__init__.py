"""Cheap critic-free RL (Compute-Aware Loop-GRPO) for looped transformers & Halo 1.3.0."""

from loopwork.rl.grpo import (
    GRPOLossOutput,
    LoopGRPOConfig,
    clamp_negative_advantage_logps,
    compute_group_advantages,
    compute_loop_reward,
    grpo_step_loss,
    schulman_k3_kl,
)
from loopwork.rl.halo_offline_grpo import (
    OfflineRolloutCandidate,
    build_loop_offline_grpo_trainer_cls,
    format_halo_offline_grpo_row,
    write_halo_offline_grpo_jsonl,
)

__all__ = [
    "GRPOLossOutput",
    "LoopGRPOConfig",
    "OfflineRolloutCandidate",
    "build_loop_offline_grpo_trainer_cls",
    "clamp_negative_advantage_logps",
    "compute_group_advantages",
    "compute_loop_reward",
    "format_halo_offline_grpo_row",
    "grpo_step_loss",
    "schulman_k3_kl",
    "write_halo_offline_grpo_jsonl",
]
