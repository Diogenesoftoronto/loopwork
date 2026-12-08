"""KL-Gated Product-of-Experts & Loop-Speculative Sequential Monte Carlo (E3 fast projection).

Replaces Algorithm 1's serial Metropolis-Hastings loop with `K` batched particles generated in a
single left-to-right sweep:
  1. At each step, base logits `p(. | q, x_<t)` and expert-conditioned logits `kappa_C(. | q, tau, x_<t)`
     are fused via an adaptive token-level KL shock gate `gamma_t in [gamma_min, gamma_max]`.
  2. Incremental importance weights telescope exactly to `p(x | q)^beta * 1[x in C(tau)]`.
  3. Low-variance systematic resampling triggers when `ESS < ess_threshold * K`.
  4. Optional loop-speculative drafting (`draft_passes=1`, `target_passes=3`) drafts tokens at
     50% fewer layer calls and evaluates exact `k=3` target weights in one parallel block pass.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch

from loopwork.fws.config import SMCConfig
from loopwork.fws.prompts import format_proposal_prompt


class BatchedSequenceModel(Protocol):
    """Batched logit & block-scoring interface (implemented by `HFSequenceModel` and toy Markov models)."""

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def eos_id(self) -> int | None: ...

    def next_token_logits_batch(
        self, sequences: Sequence[Sequence[int]], *, passes: int | None = None
    ) -> torch.Tensor: ...

    def score_blocks_batch(
        self,
        prefixes: Sequence[Sequence[int]],
        blocks: Sequence[Sequence[int]],
        *,
        passes: int | None = None,
    ) -> list[float]: ...


def _calls_per_forward(model: object, passes: int | None) -> int:
    fn = getattr(model, "calls_per_forward", None)
    return int(fn(passes)) if callable(fn) else 1


def normalize_log_weights(log_w: Sequence[float]) -> tuple[list[float], float]:
    """Return `(normalized_probs, log_mean_weight)` using stable log-sum-exp."""
    m = max(log_w)
    if not math.isfinite(m):
        u = 1.0 / len(log_w)
        return [u] * len(log_w), float("-inf")
    exps = [math.exp(v - m) for v in log_w]
    s = sum(exps)
    probs = [e / s for e in exps]
    log_mean = m + math.log(s / len(log_w))
    return probs, log_mean


def effective_sample_size(probs: Sequence[float]) -> float:
    denom = sum(p * p for p in probs)
    return (1.0 / denom) if denom > 0.0 else 0.0


def systematic_resample(probs: Sequence[float], rng: random.Random) -> list[int]:
    """Low-variance O(K) systematic resampling returning parent indices `[0 .. K-1]`."""
    k = len(probs)
    u0 = rng.random() / k
    ancestors: list[int] = []
    cdf = probs[0]
    idx = 0
    for j in range(k):
        target = u0 + j / k
        while target > cdf and idx < k - 1:
            idx += 1
            cdf += probs[idx]
        ancestors.append(idx)
    return ancestors


def adaptive_kl_gate(
    log_p_base_t: torch.Tensor,
    log_p_hint_t: torch.Tensor,
    cfg: SMCConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fused proposal `log_q [B, V]` and gate `gamma [B]` via epistemic entropy reduction.

    Measures `delta_H = H(p_base) - H(kappa_hint)`:
      * Stylistic clash (`H(p_base)` already small): `delta_H <= 0` -> gate stays near `gamma_min`,
        preserving base phrasing and preventing importance-weight collapse!
      * Knowledge gap (`H(p_base)` large, `H(kappa_hint)` sharp): `delta_H > 0` -> gate opens toward
        `gamma_max`, injecting the expert hint only where the base model lacks certainty.
    """
    if cfg.gamma_max >= 1.0 and cfg.gamma_min >= 1.0:
        ones = torch.ones(log_p_base_t.size(0), device=log_p_base_t.device)
        return log_p_hint_t, ones
    if cfg.kl_gate_alpha <= 0.0:
        g = torch.full((log_p_base_t.size(0),), cfg.gamma_max, device=log_p_base_t.device)
    else:
        h_base = -(log_p_base_t.exp() * log_p_base_t).sum(dim=-1)
        h_hint = -(log_p_hint_t.exp() * log_p_hint_t).sum(dim=-1)
        delta_h = h_base - h_hint
        sig = torch.sigmoid(cfg.kl_gate_alpha * (delta_h - cfg.kl_gate_delta))
        g = cfg.gamma_min + (cfg.gamma_max - cfg.gamma_min) * sig
    g_col = g.unsqueeze(-1)
    fused_logits = (1.0 - g_col) * log_p_base_t + g_col * log_p_hint_t
    return torch.log_softmax(fused_logits, dim=-1), g


@dataclass(slots=True, frozen=True)
class SMCStats:
    n_particles: int
    resamples: int
    final_ess: float
    mean_gate_gamma: float
    valid_particles: int
    selected_logp: float
    log_marginal_estimate: float
    forward_passes: int
    layer_call_units: int
    info_preserved: bool | None

    @property
    def ess_ratio(self) -> float:
        return self.final_ess / self.n_particles if self.n_particles > 0 else 0.0

    def dead_fish_flags(self) -> list[str]:
        flags: list[str] = []
        if self.n_particles >= 4 and self.ess_ratio < 0.12:
            flags.append(f"weight_collapse: ess_ratio={self.ess_ratio:.2f} < 0.12")
        if self.info_preserved is False:
            flags.append("info_lost: zero particles passed verifier")
        return flags


@dataclass(slots=True, frozen=True)
class SMCResult:
    token_ids: tuple[int, ...]
    text: str
    particles: tuple[tuple[int, ...], ...]
    weights: tuple[float, ...]
    stats: SMCStats


def project_smc(
    model: BatchedSequenceModel,
    *,
    query: str,
    expert_trajectory: str,
    cfg: SMCConfig,
    verifier: Callable[[str], bool] | None = None,
) -> SMCResult:
    """Run batched KL-Gated Product-of-Experts (and optional Loop-Speculative) SMC."""
    rng = random.Random(cfg.seed)
    k = cfg.n_particles
    eos = model.eos_id()
    base_prompt = model.encode(query)
    prop_prompt = model.encode(format_proposal_prompt(query, expert_trajectory, partial=""))

    speculative = cfg.draft_passes != cfg.target_passes
    draft_c = _calls_per_forward(model, cfg.draft_passes)
    target_c = _calls_per_forward(model, cfg.target_passes)

    particles: list[list[int]] = [[] for _ in range(k)]
    finished: list[bool] = [False] * k
    log_w: list[float] = [0.0] * k
    # Track pending block slices for loop-speculative target scoring.
    block_start: list[int] = [0] * k
    pending_log_q: list[float] = [0.0] * k
    cum_target_logp: list[float] = [0.0] * k

    resamples = 0
    forwards = 0
    call_units = 0
    gate_vals: list[float] = []

    def flush_speculative_weights() -> None:
        nonlocal forwards, call_units
        active_idx = [i for i in range(k) if len(particles[i]) > block_start[i]]
        if not active_idx:
            return
        prefixes = [[*base_prompt, *particles[i][: block_start[i]]] for i in active_idx]
        blocks = [particles[i][block_start[i] :] for i in active_idx]
        target_lps = model.score_blocks_batch(prefixes, blocks, passes=cfg.target_passes)
        forwards += 1
        call_units += target_c
        for idx_pos, i in enumerate(active_idx):
            lp_tgt = target_lps[idx_pos]
            cum_target_logp[i] += lp_tgt
            log_w[i] += cfg.beta * lp_tgt - pending_log_q[i]
            pending_log_q[i] = 0.0
            block_start[i] = len(particles[i])

    for step in range(cfg.max_tokens):
        active = [i for i in range(k) if not finished[i]]
        if not active:
            break

        # Single batched forward over [unhinted_active..., hinted_active...] at draft depth.
        unhinted_seqs = [[*base_prompt, *particles[i]] for i in active]
        hinted_seqs = [[*prop_prompt, *particles[i]] for i in active]
        both_logits = model.next_token_logits_batch([*unhinted_seqs, *hinted_seqs], passes=cfg.draft_passes)
        forwards += 1
        call_units += draft_c

        n_act = len(active)
        z_base = both_logits[:n_act]
        z_hint = both_logits[n_act:]
        log_p_base_1 = torch.log_softmax(z_base, dim=-1)
        log_p_base_t = torch.log_softmax(z_base / cfg.temperature, dim=-1)
        log_p_hint_t = torch.log_softmax(z_hint / cfg.temperature, dim=-1)

        log_q, gammas = adaptive_kl_gate(log_p_base_t, log_p_hint_t, cfg)
        gate_vals.extend(float(v) for v in gammas.tolist())

        gen_t = torch.Generator(device=log_q.device).manual_seed(rng.randrange(2**31))
        sampled = torch.multinomial(log_q.exp(), num_samples=1, generator=gen_t).squeeze(-1)

        for pos, i in enumerate(active):
            tok = int(sampled[pos].item())
            lq = float(log_q[pos, tok].item())
            particles[i].append(tok)
            if speculative:
                pending_log_q[i] += lq
            else:
                lp1 = float(log_p_base_1[pos, tok].item())
                cum_target_logp[i] += lp1
                log_w[i] += cfg.beta * lp1 - lq
            if eos is not None and tok == eos:
                finished[i] = True

        at_boundary = ((step + 1) % cfg.resample_every == 0) or (step == cfg.max_tokens - 1) or all(finished)
        if at_boundary:
            if speculative:
                flush_speculative_weights()
            is_last = (step == cfg.max_tokens - 1) or all(finished)
            probs, log_mean = normalize_log_weights(log_w)
            ess = effective_sample_size(probs)
            if not is_last and ess < cfg.ess_threshold * k:
                anc = systematic_resample(probs, rng)
                particles = [list(particles[a]) for a in anc]
                finished = [finished[a] for a in anc]
                cum_target_logp = [cum_target_logp[a] for a in anc]
                block_start = [len(p) for p in particles]
                pending_log_q = [0.0] * k
                log_w = [log_mean] * k
                resamples += 1

    if speculative:
        flush_speculative_weights()

    # Apply terminal verifier constraint 1[x in C(tau)] if provided.
    decoded = [model.decode(p) for p in particles]
    if verifier is not None:
        valid_mask = [bool(verifier(txt)) for txt in decoded]
        n_valid = sum(valid_mask)
        if n_valid > 0:
            masked_log_w = [lw if ok else float("-inf") for lw, ok in zip(log_w, valid_mask, strict=True)]
            final_probs, log_z = normalize_log_weights(masked_log_w)
            preserved: bool | None = True
        else:
            final_probs, log_z = normalize_log_weights(log_w)
            preserved = False
    else:
        n_valid = k
        final_probs, log_z = normalize_log_weights(log_w)
        preserved = None

    final_ess = effective_sample_size(final_probs)
    chosen = rng.choices(range(k), weights=final_probs, k=1)[0]
    stats = SMCStats(
        n_particles=k,
        resamples=resamples,
        final_ess=final_ess,
        mean_gate_gamma=sum(gate_vals) / len(gate_vals) if gate_vals else 0.0,
        valid_particles=n_valid,
        selected_logp=cum_target_logp[chosen],
        log_marginal_estimate=log_z,
        forward_passes=forwards,
        layer_call_units=call_units,
        info_preserved=preserved,
    )
    return SMCResult(
        token_ids=tuple(particles[chosen]),
        text=decoded[chosen],
        particles=tuple(tuple(p) for p in particles),
        weights=tuple(final_probs),
        stats=stats,
    )
