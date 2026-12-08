"""Finetuning with Sampling (Karan, Chen & Du, arXiv:2610.02140): blockwise Metropolis-Hastings
projection sampling that rewrites off-policy expert demonstrations into the target model's own
distribution while preserving task correctness.
"""

from loopwork.fws.config import ProjectionConfig
from loopwork.fws.prompts import PROPOSAL_TEMPLATE, format_proposal_prompt
from loopwork.fws.sampler import (
    HFSequenceModel,
    MCMCStats,
    ProjectionResult,
    SequenceModel,
    mh_accept_log_ratio,
    project_trace,
)

__all__ = [
    "PROPOSAL_TEMPLATE",
    "HFSequenceModel",
    "MCMCStats",
    "ProjectionConfig",
    "ProjectionResult",
    "SequenceModel",
    "format_proposal_prompt",
    "mh_accept_log_ratio",
    "project_trace",
]
