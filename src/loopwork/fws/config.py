"""Configuration for Finetuning-with-Sampling (FwS) projection and SMC samplers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class ProjectionConfig:
    """Blockwise Metropolis-Hastings hyperparameters (arXiv:2610.02140 + Surprise-MH / Loop-Speculative).

    Setting `surprise_eta > 0` switches cut selection from uniform `1/L` to surprise-targeted
    `q_cut(m | x) proportional to exp(eta * [-log p(x_m | q, x_<m)])` with exact Hastings ratio
    correction. Setting `draft_passes` and `target_passes` drafts proposals at shallow loop depth
    (e.g. `k=1`) while scoring target `log p` in parallel at `target_passes` (e.g. `k=3`).
    """

    block_size: int = 24
    max_tokens: int = 96
    n_mcmc: int = 4
    temperature: float = 1.0
    beta: float = 1.0  # inverse-temperature on target p(x)^beta (1.0 = exact information projection)
    surprise_eta: float = 0.0  # 0.0 = uniform cuts; >0 = target high-surprise off-policy shock tokens
    proposal_gamma: float = 1.0  # 1.0 = pure kappa_C proposal; <1.0 = PoE blend (1-gamma)*base + gamma*hint
    draft_passes: int | None = None
    target_passes: int | None = None
    enforce_verifier_in_chain: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        if self.block_size < 1 or self.max_tokens < 1:
            raise ValueError("block_size and max_tokens must be >= 1")
        if self.n_mcmc < 0:
            raise ValueError("n_mcmc must be >= 0")
        if self.temperature <= 0.0 or self.beta <= 0.0:
            raise ValueError("temperature and beta must be > 0")
        if self.surprise_eta < 0.0:
            raise ValueError("surprise_eta must be >= 0")
        if not (0.0 <= self.proposal_gamma <= 1.0):
            raise ValueError("proposal_gamma must be in [0, 1]")


@dataclass(slots=True, frozen=True)
class SMCConfig:
    """KL-Gated Product-of-Experts & Loop-Speculative Sequential Monte Carlo (E3 fast sampler).

    Advances `n_particles` in parallel in one GPU batch. At each step, base logits and expert-hinted
    logits are fused with adaptive weight `gamma_t in [gamma_min, gamma_max]` driven by token-level
    `KL(hint || base)`, and exact incremental importance weights target `p(x | q)^beta * 1[x in C]`.
    """

    n_particles: int = 8
    max_tokens: int = 96
    resample_every: int = 8
    ess_threshold: float = 0.5  # systematic resample when ESS < ess_threshold * n_particles
    temperature: float = 1.0
    beta: float = 1.0
    gamma_min: float = 0.05
    gamma_max: float = 0.75
    kl_gate_alpha: float = 2.0  # 0.0 = constant gamma_max; >0 = sigmoid KL-shock gate
    kl_gate_delta: float = 0.5  # KL threshold (nats) where gate opens halfway
    draft_passes: int | None = None  # shallow loop passes for token drafting (e.g. 1)
    target_passes: int | None = None  # deep loop passes for block target scoring (e.g. 3)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n_particles < 1 or self.max_tokens < 1 or self.resample_every < 1:
            raise ValueError("n_particles, max_tokens, and resample_every must be >= 1")
        if not (0.0 <= self.ess_threshold <= 1.0):
            raise ValueError("ess_threshold must be in [0, 1]")
        if self.temperature <= 0.0 or self.beta <= 0.0:
            raise ValueError("temperature and beta must be > 0")
        if not (0.0 <= self.gamma_min <= self.gamma_max <= 1.0):
            raise ValueError("require 0 <= gamma_min <= gamma_max <= 1")
        if self.kl_gate_alpha < 0.0:
            raise ValueError("kl_gate_alpha must be >= 0")
