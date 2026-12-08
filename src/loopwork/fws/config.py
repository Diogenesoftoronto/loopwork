"""Configuration for Finetuning-with-Sampling (FwS) projection sampling."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class ProjectionConfig:
    """Algorithm 1 hyperparameters (arXiv:2610.02140).

    Expected token cost per trace scales as `N_mcmc * T^2 / (4 * block_size)`, so for System-1
    answers and short rationales (`T <= 96`), small blocks (`block_size=16..32`) are cheap.
    """

    block_size: int = 24
    max_tokens: int = 96
    n_mcmc: int = 4
    temperature: float = 1.0
    beta: float = 1.0  # inverse-temperature on target p(x)^beta (1.0 = exact information projection)
    enforce_verifier_in_chain: bool = False  # if True, reject proposals that fail verifier during MH
    seed: int = 0

    def __post_init__(self) -> None:
        if self.block_size < 1 or self.max_tokens < 1:
            raise ValueError("block_size and max_tokens must be >= 1")
        if self.n_mcmc < 0:
            raise ValueError("n_mcmc must be >= 0")
        if self.temperature <= 0.0 or self.beta <= 0.0:
            raise ValueError("temperature and beta must be > 0")
