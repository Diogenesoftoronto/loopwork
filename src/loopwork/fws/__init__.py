"""Finetuning with Sampling (arXiv:2610.02140) and parallel E3 upgrades:
* `project_trace`: vanilla blockwise Metropolis-Hastings (Algorithm 1);
* `project_surprise_mh`: surprise-targeted MH attacking off-policy shock tokens with exact Hastings correction;
* `project_smc`: batched KL-gated Product-of-Experts & Loop-Speculative Sequential Monte Carlo.
"""

from loopwork.fws.benchmark import SamplerBenchRow, benchmark_exact_posterior
from loopwork.fws.config import ProjectionConfig, SMCConfig
from loopwork.fws.prompts import PROPOSAL_TEMPLATE, format_proposal_prompt
from loopwork.fws.sampler import (
    HFSequenceModel,
    MCMCStats,
    ProjectionResult,
    SequenceModel,
    mh_accept_log_ratio,
    project_surprise_mh,
    project_trace,
    surprise_cut_logprobs,
)
from loopwork.fws.smc import (
    BatchedSequenceModel,
    SMCResult,
    SMCStats,
    adaptive_kl_gate,
    effective_sample_size,
    normalize_log_weights,
    project_smc,
    systematic_resample,
)

__all__ = [
    "PROPOSAL_TEMPLATE",
    "BatchedSequenceModel",
    "HFSequenceModel",
    "MCMCStats",
    "ProjectionConfig",
    "ProjectionResult",
    "SMCConfig",
    "SMCResult",
    "SMCStats",
    "SamplerBenchRow",
    "SequenceModel",
    "adaptive_kl_gate",
    "benchmark_exact_posterior",
    "effective_sample_size",
    "format_proposal_prompt",
    "mh_accept_log_ratio",
    "normalize_log_weights",
    "project_smc",
    "project_surprise_mh",
    "project_trace",
    "surprise_cut_logprobs",
    "systematic_resample",
]
