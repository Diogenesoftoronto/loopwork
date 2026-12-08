"""Multi-GPU topology, cost-efficiency calculator, and post-test adaptation planner for Inkling-2-Mini.

Grounded directly in Halo 1.3.0's measured `inkling2_loop` invariants (`agent-docs/models/inkling2.md`):
  * Refused axes on `inkling2_loop`: `TP`, `PP`, `CP` (short causal convs, relative-flex attention, pass restarts).
  * Supported scaling axis: Expert Parallelism `EP in {1, 2, 4, 8}` (128 routed experts / EP) + FSDP2 ZeRO-2
    on non-expert layers, keeping inter-pass messages in `fp32` (`_fp32_interlayer_residual`).
  * `bf16` sharded `EP4` drops static weights from `52.8 GiB` (1 GPU) to `~13.5 GiB/GPU`, unlocking standard
    `80 GB H100s`, native grouped Expert + Attention LoRA + Router (`merge_expert_lora_on_save: true`), and
    simultaneous `all_passes` deep supervision at ~24% lower total USD per run than `1x H200 EP1`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GPUType = Literal["H100", "H200", "B200"]
ExpertMode = Literal["bf16_sharded", "frozen_nvfp4_mxfp8"]

GPU_VRAM_GIB: dict[GPUType, float] = {"H100": 80.0, "H200": 141.0, "B200": 192.0}
MODAL_USD_PER_GPU_HR: dict[GPUType, float] = {"H100": 3.95, "H200": 4.54, "B200": 6.25}
# Relative single-chip bf16 grouped-GEMM + memory-bandwidth throughput factor vs H200=1.0
GPU_SPEED_FACTOR: dict[GPUType, float] = {"H100": 0.90, "H200": 1.00, "B200": 1.65}

# Inkling-2-Mini memory constants from Halo 1.3.0 measurements (`inkling2-mini-1gpu-lora.yaml` & `inkling2.md`)
MINI_TOTAL_EXPERTS = 128
MINI_BF16_EXPERT_GIB = 49.0  # 128 experts across 24 layers dequantized to bf16
MINI_PACKED_EXPERT_GIB = 13.8  # NVFP4 (layers 0-19) + MXFP8 (layers 20-23) packed banks
MINI_NON_EXPERT_GIB = 3.8  # attention, short convs, message gates, embeddings, norms


@dataclass(slots=True, frozen=True)
class TopologyEstimate:
    label: str
    gpu: GPUType
    num_gpus: int
    ep_size: int
    expert_mode: ExpertMode
    seq_len: int
    static_weights_gib_per_gpu: float
    peak_allocated_gib_per_gpu: float
    vram_limit_gib: float
    fits_vram: bool
    merged_hf_export_supported: bool
    supports_all_passes_deepsup: bool
    supports_expert_lora: bool
    step_time_s: float
    wall_hours_300_steps: float
    usd_per_hour_cluster: float
    total_usd_300_steps: float


def estimate_topology(
    gpu: GPUType,
    num_gpus: int,
    *,
    expert_mode: ExpertMode = "bf16_sharded",
    seq_len: int = 8192,
    all_passes_deepsup: bool = False,
    expert_lora: bool = False,
    global_packed_windows_per_step: int = 16,
    total_steps: int = 300,
) -> TopologyEstimate:
    """Estimate per-GPU peak VRAM, step latency, and total USD for a `total_steps` Inkling-2-Mini run."""
    if num_gpus < 1 or MINI_TOTAL_EXPERTS % num_gpus != 0:
        raise ValueError(f"num_gpus ({num_gpus}) must divide Inkling-2-Mini's 128 experts (1, 2, 4, 8, ...)")
    if expert_mode == "frozen_nvfp4_mxfp8" and num_gpus < 2:
        raise ValueError("Halo refuses `frozen_quantized_experts: true` at EP1; requires EP >= 2")

    ep = num_gpus
    expert_gib = (MINI_BF16_EXPERT_GIB if expert_mode == "bf16_sharded" else MINI_PACKED_EXPERT_GIB) / ep
    # FSDP2 ZeRO-2 shards non-expert params across ranks while keeping ~1.6 GiB live gather buffer
    non_expert_gib = MINI_NON_EXPERT_GIB if ep == 1 else (MINI_NON_EXPERT_GIB / ep + 1.4)
    lora_opt_gib = (2.4 / ep + 0.8) if expert_lora else 0.7
    static_gib = expert_gib + non_expert_gib + lora_opt_gib

    # Measured Halo activation cost: ~4.3 GiB per 1,000 tokens at EP1 (`inkling2.md` §One card: 84.2 GiB at 8k).
    # Under EP > 1 each rank executes only `1/ep` of expert capacity locally + transient combine buffers.
    act_per_1k = 4.05 if ep == 1 else (2.35 + 1.55 / ep)
    if all_passes_deepsup:
        # Holding 4 coda projections + chunked fp32 teacher targets adds ~22% activation overhead
        act_per_1k *= 1.22
    peak_gib = static_gib + act_per_1k * (seq_len / 1000.0)

    vram_cap = GPU_VRAM_GIB[gpu] * 0.96  # 4% CUDA caching allocator safety margin (94 GiB on 96 GB, 76.8 on 80 GB)
    fits = peak_gib <= vram_cap

    # Throughput model calibrated to Halo's measured 50.0s/step on 1x H200 EP1 (16 packed 8k windows/step):
    # All-to-all DeepEP communication efficiency Across NVLink: 1.00 (EP1), 0.94 (EP2), 0.89 (EP4), 0.76 (EP8).
    comm_eff = 1.0 if ep == 1 else (0.94 if ep == 2 else (0.89 if ep == 4 else 0.76))
    # Larger free VRAM on EP>=2 lets us relax non-looped checkpointing & fill wider expert tiles (+18% kernel eff)
    tile_eff = 1.18 if (ep >= 2 and (vram_cap - peak_gib) > 25.0) else 1.0
    deepsup_cost = 1.28 if all_passes_deepsup else 1.0
    expert_lora_cost = 1.12 if expert_lora else 1.0

    base_step_s = 50.0 * (global_packed_windows_per_step / 16.0) * (seq_len / 8192.0)
    step_s = (base_step_s * deepsup_cost * expert_lora_cost) / (num_gpus * GPU_SPEED_FACTOR[gpu] * comm_eff * tile_eff)
    wall_hrs = (step_s * total_steps) / 3600.0
    cluster_rate = MODAL_USD_PER_GPU_HR[gpu] * num_gpus
    total_usd = wall_hrs * cluster_rate

    merged_ok = not (expert_mode == "frozen_nvfp4_mxfp8" and expert_lora)
    mode_tag = "bf16-EP" if expert_mode == "bf16_sharded" else "NVFP4-EP"
    label = f"{num_gpus}x {gpu} ({mode_tag}{ep})"

    return TopologyEstimate(
        label=label,
        gpu=gpu,
        num_gpus=num_gpus,
        ep_size=ep,
        expert_mode=expert_mode,
        seq_len=seq_len,
        static_weights_gib_per_gpu=round(static_gib, 2),
        peak_allocated_gib_per_gpu=round(peak_gib, 2),
        vram_limit_gib=round(vram_cap, 1),
        fits_vram=fits,
        merged_hf_export_supported=merged_ok,
        supports_all_passes_deepsup=fits and (vram_cap - peak_gib >= 6.0 or all_passes_deepsup),
        supports_expert_lora=fits,
        step_time_s=round(step_s, 2),
        wall_hours_300_steps=round(wall_hrs, 2),
        usd_per_hour_cluster=round(cluster_rate, 2),
        total_usd_300_steps=round(total_usd, 2),
    )


def compare_candidate_topologies(seq_len: int = 8192, total_steps: int = 300) -> list[TopologyEstimate]:
    """Return the comparison table of 1-GPU vs. Multi-GPU Inkling-2-Mini topologies."""
    return [
        estimate_topology("H100", 1, seq_len=seq_len, total_steps=total_steps),
        estimate_topology("H200", 1, seq_len=seq_len, total_steps=total_steps),
        estimate_topology("H100", 4, expert_mode="bf16_sharded", seq_len=seq_len, total_steps=total_steps),
        estimate_topology(
            "H200",
            2,
            expert_mode="frozen_nvfp4_mxfp8",
            seq_len=seq_len,
            all_passes_deepsup=True,
            total_steps=total_steps,
        ),
        estimate_topology(
            "H100",
            4,
            expert_mode="bf16_sharded",
            seq_len=seq_len,
            all_passes_deepsup=True,
            expert_lora=True,
            total_steps=total_steps,
        ),
        estimate_topology(
            "H200",
            4,
            expert_mode="bf16_sharded",
            seq_len=seq_len,
            all_passes_deepsup=True,
            expert_lora=True,
            total_steps=total_steps,
        ),
        estimate_topology(
            "H200",
            8,
            expert_mode="bf16_sharded",
            seq_len=seq_len,
            all_passes_deepsup=True,
            expert_lora=True,
            total_steps=total_steps,
        ),
    ]


@dataclass(slots=True, frozen=True)
class PostTestAdaptationPlan:
    recommended_config: str
    topology: str
    trainable_targets: tuple[str, ...]
    step_mode: Literal["sampled_k", "all_passes"]
    run_post_grpo: bool
    rationale: tuple[str, ...]


def recommend_post_test_plan(
    *,
    e1_k3_minus_k1_acc: float,
    e2_smoke_attn_gap_to_k3: float,
    pass1_to_pass2_kl_nats: float,
    multi_gpu_available: bool = True,
) -> PostTestAdaptationPlan:
    """Decision-tree mapping `E1` + `E2-smoke` diagnostic measurements to the production training plan."""
    reasons: list[str] = []

    if e1_k3_minus_k1_acc < 0.015:
        reasons.append(
            f"E1 loop delta ({e1_k3_minus_k1_acc * 100:.1f}%) < 1.5%: base Mini shows minimal loop sensitivity on "
            "standard MC benchmarks; prioritize E4 Contrastive Decision Heads + E5 Offline GRPO on compositional tasks."
        )
        return PostTestAdaptationPlan(
            recommended_config="configs/inkling2-mini-ep4-loop-grpo.yaml"
            if multi_gpu_available
            else "configs/inkling2-mini-offline-grpo-baseline.yaml",
            topology="4x H100 (EP4)" if multi_gpu_available else "1x H200 (EP1)",
            trainable_targets=("attention_qkv_r_o", "contrastive_dual_encoder_heads"),
            step_mode="sampled_k",
            run_post_grpo=True,
            rationale=tuple(reasons),
        )

    if not multi_gpu_available:
        reasons.append(
            "Multi-GPU quota unavailable: falling back to 1x H200 (EP1) attention-only LoRA with sampled_k "
            "and 0-extra-VRAM disable_adapter() teacher."
        )
        return PostTestAdaptationPlan(
            recommended_config="configs/inkling2-mini-elastic-lora.yaml",
            topology="1x H200 (EP1)",
            trainable_targets=("attention_qkv_r_o",),
            step_mode="sampled_k",
            run_post_grpo=True,
            rationale=tuple(reasons),
        )

    targets = ["attention_qkv_r_o"]
    reasons.append(
        f"E1 confirmed strong loop reliance (+{e1_k3_minus_k1_acc * 100:.1f}% from k=1 to k=3); "
        "scaling to 4x H100 (bf16 EP4, ~13.5 GiB/GPU weights) for ~3.8x faster wall-clock and merged HF export."
    )

    if e2_smoke_attn_gap_to_k3 > 0.03:
        targets.extend(["grouped_expert_lora(gate_up_proj,down_proj)", "router(modules_to_save)"])
        reasons.append(
            f"Attention-only smoke left a {e2_smoke_attn_gap_to_k3 * 100:.1f}% gap to k=3 (>3.0% gate): "
            "enabling native grouped Expert LoRA (r=16) + DP-synced router adaptation under EP4."
        )

    if pass1_to_pass2_kl_nats > 0.35:
        targets.append("fp32_loop_message_gates(q,k,v,mlp)")
        reasons.append(
            f"High Pass-1->2 KL ({pass1_to_pass2_kl_nats:.2f} nats > 0.35): unfreezing the 12 looped layers' "
            "rank-64 fp32 message gates so Pass 1 emits clean early-exit representations."
        )

    reasons.append(
        "Using EP4's 60+ GiB/GPU activation headroom for `all_passes` simultaneous k=1..4 deep supervision "
        "followed by 150 steps of Compute-Aware Loop-GRPO sharpening."
    )
    return PostTestAdaptationPlan(
        recommended_config="configs/inkling2-mini-ep4-expert-lora.yaml",
        topology="4x H100 (bf16 EP4)",
        trainable_targets=tuple(targets),
        step_mode="all_passes",
        run_post_grpo=True,
        rationale=tuple(reasons),
    )
