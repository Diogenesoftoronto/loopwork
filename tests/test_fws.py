"""Dead-fish tests for Finetuning-with-Sampling (FwS, arXiv:2610.02140) MCMC projection."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence

from loopwork.evals.tiny import CharTokenizer, tiny_mini
from loopwork.fws import HFSequenceModel, MCMCStats, ProjectionConfig, mh_accept_log_ratio, project_trace


class ExactToyModel:
    """1-token sequence model with analytically known target p(x) and biased proposal kappa(x).

    Used to verify exact Metropolis-Hastings detailed balance at non-unit temperature and beta:
    if `log_q_rev` or the MH ratio had ANY temperature/normalization bug, the empirical stationary
    distribution would drift away from `p(x)^beta / Z`.
    """

    def __init__(self, target_logits: list[float], prop_logits: list[float]) -> None:
        self._target = target_logits
        self._prop = prop_logits

    def encode(self, text: str) -> list[int]:
        # Distinguish base query (len 1) from conditioned proposal prompt (len 2).
        return [1] if "expert solution" not in text else [1, 2]

    def decode(self, ids: Sequence[int]) -> str:
        return ",".join(str(i) for i in ids)

    def eos_id(self) -> int | None:
        return None

    def _log_probs(self, prompt_ids: Sequence[int], temperature: float) -> list[float]:
        raw = self._target if len(prompt_ids) == 1 else self._prop
        scaled = [v / temperature for v in raw]
        m = max(scaled)
        lse = m + math.log(sum(math.exp(v - m) for v in scaled))
        return [v - lse for v in scaled]

    def logprob(self, prompt_ids: Sequence[int], completion_ids: Sequence[int], *, temperature: float = 1.0) -> float:
        lp = self._log_probs(prompt_ids, temperature)
        return sum(lp[t] for t in completion_ids)

    def sample(
        self,
        prompt_ids: Sequence[int],
        prefix_ids: Sequence[int],
        n_tokens: int,
        *,
        temperature: float,
        rng: random.Random,
    ) -> tuple[list[int], float]:
        del prefix_ids
        lp = self._log_probs(prompt_ids, temperature)
        probs = [math.exp(v) for v in lp]
        toks = rng.choices(range(len(probs)), weights=probs, k=n_tokens)
        return toks, sum(lp[t] for t in toks)


def test_mh_stationary_distribution_matches_exact_target() -> None:
    """With non-unit temperature=1.5 and beta=2.0, Algorithm 1 must sample from p(x)^beta / Z,
    even though the proposal kappa_C is strongly skewed the opposite way."""
    target_logits = [2.0, 1.0, 0.0, -1.0]
    prop_logits = [-1.5, 0.0, 1.5, 2.0]  # deliberately opposes target
    beta = 2.0
    model = ExactToyModel(target_logits, prop_logits)

    counts: Counter[int] = Counter()
    n_chains = 1500
    # Proposal assigns only ~4.6% mass to token 0, so ~150 steps are needed for mixing ((1-0.046)^150 < 1e-3).
    for s in range(n_chains):
        cfg = ProjectionConfig(block_size=1, max_tokens=1, n_mcmc=150, temperature=1.5, beta=beta, seed=s)
        res = project_trace(model, query="q", expert_trajectory="e", cfg=cfg)
        counts[res.token_ids[0]] += 1

    # Exact stationary distribution proportional to exp(beta * target_logits).
    weights = [math.exp(beta * v) for v in target_logits]
    z = sum(weights)
    exact = [w / z for w in weights]
    empirical = [counts[i] / n_chains for i in range(len(target_logits))]
    tv = 0.5 * sum(abs(a - b) for a, b in zip(exact, empirical, strict=True))
    assert tv < 0.04, f"MH stationary mismatch: empirical={empirical}, exact={exact}, TV={tv:.4f}"


def test_mh_ratio_symmetry_and_dead_fish_flags() -> None:
    assert (
        mh_accept_log_ratio(log_p_prop=-1.0, log_p_curr=-2.0, log_q_curr_given_prop=-1.0, log_q_prop_given_curr=-1.0)
        == 0.0
    )
    frozen = MCMCStats(
        proposals=10, accepted=0, rejected_by_verifier=0, initial_logp=-5.0, final_logp=-5.0, info_preserved=True
    )
    assert any("frozen_chain" in f for f in frozen.dead_fish_flags())
    lost = MCMCStats(
        proposals=10, accepted=5, rejected_by_verifier=0, initial_logp=-5.0, final_logp=-3.0, info_preserved=False
    )
    assert any("info_lost" in f for f in lost.dead_fish_flags())


def test_project_trace_end_to_end_on_tiny_inkling() -> None:
    seq_model = HFSequenceModel(tiny_mini(passes=3), CharTokenizer())
    cfg = ProjectionConfig(block_size=4, max_tokens=8, n_mcmc=2, temperature=1.0, seed=7)
    res = project_trace(seq_model, query="2+2=", expert_trajectory="4", cfg=cfg, verifier=lambda s: len(s) > 0)
    assert len(res.token_ids) == 8
    assert res.stats.proposals == 4
    assert res.stats.info_preserved is True
    assert math.isfinite(res.stats.initial_logp) and math.isfinite(res.stats.final_logp)
