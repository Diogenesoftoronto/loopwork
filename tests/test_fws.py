"""Dead-fish & exact stationary-distribution tests for FwS MH, Surprise-MH, and KL-Gated SMC."""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter
from collections.abc import Sequence

import torch

from loopwork.evals.tiny import CharTokenizer, tiny_mini
from loopwork.fws import (
    HFSequenceModel,
    MCMCStats,
    ProjectionConfig,
    SMCConfig,
    mh_accept_log_ratio,
    project_smc,
    project_surprise_mh,
    project_trace,
)


class ExactToyModel:
    """1-token sequence model with analytically known target p(x) and biased proposal kappa(x)."""

    def __init__(self, target_logits: list[float], prop_logits: list[float]) -> None:
        self._target = target_logits
        self._prop = prop_logits

    def encode(self, text: str) -> list[int]:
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


class MultiTokenShockModel:
    """4-token, 3-symbol sequence model (3^4 = 81 states) with an enumerable closed-form target.

    Models the core E3 phenomenon:
      * Positions 0, 2: stylistic tokens where base p and expert kappa agree on token 0.
      * Position 1 ("off-policy shock"): expert unnaturally favors token 2 while base favors 0.
      * Position 3 (answer token): base prefers wrong answer 1, while expert & verifier enforce x[3] == 0.
    """

    VOCAB = 3
    LENGTH = 4
    BASE_TABLE = (
        (2.1, 0.1, -1.4),  # t=0: base confident in style token 0
        (2.3, -0.2, -1.8),  # t=1: base confident in style token 0 (low H_base)
        (1.9, 0.2, -1.2),  # t=2: base confident in style token 0
        (-0.1, 0.2, -0.1),  # t=3: base uncertain about answer (high H_base -> positive delta_H!)
    )
    HINT_TABLE = (
        (2.0, 0.1, -1.2),  # t=0: agrees
        (-1.7, -0.2, 2.3),  # t=1: OFF-POLICY SHOCK (expert writes token 2; delta_H <= 0!)
        (1.8, 0.2, -1.1),  # t=2: agrees
        (2.5, -1.1, -1.4),  # t=3: expert sharply guides to gold answer 0 (low H_hint -> delta_H >> 0!)
    )

    def encode(self, text: str) -> list[int]:
        return [1] if "expert solution" not in text else [1, 2]

    def decode(self, ids: Sequence[int]) -> str:
        return ",".join(str(i) for i in ids)

    def eos_id(self) -> int | None:
        return None

    def _is_hint(self, prompt_or_seq: Sequence[int]) -> bool:
        return len(prompt_or_seq) >= 2 and prompt_or_seq[0] == 1 and prompt_or_seq[1] == 2

    def _step_logits(self, is_hint: bool, pos: int, prev_tok: int | None) -> tuple[float, ...]:
        table = self.HINT_TABLE if is_hint else self.BASE_TABLE
        row = table[min(pos, self.LENGTH - 1)]
        # Add mild Markov coupling from previous token so positions are non-independent.
        shift = 0.25 if (prev_tok == 0) else (-0.15 if prev_tok == 2 else 0.0)
        return (row[0] + shift, row[1] - 0.5 * shift, row[2] - 0.5 * shift)

    def _step_logprobs(self, is_hint: bool, pos: int, prev_tok: int | None, temperature: float) -> list[float]:
        raw = self._step_logits(is_hint, pos, prev_tok)
        scaled = [v / temperature for v in raw]
        m = max(scaled)
        lse = m + math.log(sum(math.exp(v - m) for v in scaled))
        return [v - lse for v in scaled]

    def token_logprobs(
        self,
        prompt_ids: Sequence[int],
        completion_ids: Sequence[int],
        *,
        temperature: float = 1.0,
        passes: int | None = None,
    ) -> list[float]:
        del passes
        is_hint = self._is_hint(prompt_ids)
        prompt_base_len = 2 if is_hint else 1
        prefix = list(prompt_ids[prompt_base_len:])
        out: list[float] = []
        for idx, tok in enumerate(completion_ids):
            pos = len(prefix) + idx
            prev = prefix[-1] if (idx == 0 and prefix) else (completion_ids[idx - 1] if idx > 0 else None)
            lp = self._step_logprobs(is_hint, pos, prev, temperature)
            out.append(lp[tok])
        return out

    def logprob(self, prompt_ids: Sequence[int], completion_ids: Sequence[int], *, temperature: float = 1.0) -> float:
        return sum(self.token_logprobs(prompt_ids, completion_ids, temperature=temperature))

    def sample(
        self,
        prompt_ids: Sequence[int],
        prefix_ids: Sequence[int],
        n_tokens: int,
        *,
        temperature: float,
        rng: random.Random,
    ) -> tuple[list[int], float]:
        is_hint = self._is_hint(prompt_ids)
        seq = list(prefix_ids)
        out: list[int] = []
        logq = 0.0
        for _ in range(n_tokens):
            pos = len(seq)
            prev = seq[-1] if seq else None
            lp = self._step_logprobs(is_hint, pos, prev, temperature)
            probs = [math.exp(v) for v in lp]
            tok = rng.choices(range(self.VOCAB), weights=probs, k=1)[0]
            seq.append(tok)
            out.append(tok)
            logq += lp[tok]
        return out, logq

    def next_token_logits_batch(self, sequences: Sequence[Sequence[int]], *, passes: int | None = None) -> torch.Tensor:
        del passes
        rows = []
        for s in sequences:
            is_hint = self._is_hint(s)
            p_len = 2 if is_hint else 1
            comp = s[p_len:]
            pos = len(comp)
            prev = comp[-1] if comp else None
            rows.append(self._step_logits(is_hint, pos, prev))
        return torch.tensor(rows, dtype=torch.float32)

    def score_blocks_batch(
        self,
        prefixes: Sequence[Sequence[int]],
        blocks: Sequence[Sequence[int]],
        *,
        passes: int | None = None,
    ) -> list[float]:
        return [sum(self.token_logprobs(p, b, passes=passes)) for p, b in zip(prefixes, blocks, strict=True)]

    def exact_posterior(self, *, beta: float = 1.0, constrained: bool = True) -> dict[tuple[int, ...], float]:
        """Enumerate all 81 trajectories and compute exact p(x)^beta * 1[x in C] / Z."""
        unnorm: dict[tuple[int, ...], float] = {}
        for seq in itertools.product(range(self.VOCAB), repeat=self.LENGTH):
            if constrained and seq[-1] != 0:
                unnorm[seq] = 0.0
            else:
                lp = self.logprob([1], seq, temperature=1.0)
                unnorm[seq] = math.exp(beta * lp)
        z = sum(unnorm.values())
        return {k: v / z for k, v in unnorm.items()}


def _tv_distance(exact: dict[tuple[int, ...], float], counts: Counter[tuple[int, ...]], n: int) -> float:
    return 0.5 * sum(abs(exact[seq] - counts[seq] / n) for seq in exact)


def test_mh_stationary_distribution_matches_exact_target() -> None:
    """With non-unit temperature=1.5 and beta=2.0, Algorithm 1 must sample from p(x)^beta / Z."""
    target_logits = [2.0, 1.0, 0.0, -1.0]
    prop_logits = [-1.5, 0.0, 1.5, 2.0]
    beta = 2.0
    model = ExactToyModel(target_logits, prop_logits)

    counts: Counter[int] = Counter()
    n_chains = 1500
    for s in range(n_chains):
        cfg = ProjectionConfig(block_size=1, max_tokens=1, n_mcmc=150, temperature=1.5, beta=beta, seed=s)
        res = project_trace(model, query="q", expert_trajectory="e", cfg=cfg)
        counts[res.token_ids[0]] += 1

    weights = [math.exp(beta * v) for v in target_logits]
    z = sum(weights)
    exact = [w / z for w in weights]
    empirical = [counts[i] / n_chains for i in range(len(target_logits))]
    tv = 0.5 * sum(abs(a - b) for a, b in zip(exact, empirical, strict=True))
    assert tv < 0.04, f"MH stationary mismatch: empirical={empirical}, exact={exact}, TV={tv:.4f}"


def test_surprise_mh_unbiased_and_faster_than_uniform_on_shock_tokens() -> None:
    """Surprise-PoE MH must:
    1. Dramatically beat vanilla uniform FwS MH in Total Variation at low budget (N_mcmc=4) by
       locating the t=1 shock token AND proposing PoE base-supported repairs;
    2. Remain strictly unbiased (converge to exact 81-state p(x)^beta / Z at N_mcmc=35).
    """
    model = MultiTokenShockModel()
    exact_unconstrained = model.exact_posterior(beta=1.2, constrained=False)

    n_trials = 900
    c_unif: Counter[tuple[int, ...]] = Counter()
    c_surp: Counter[tuple[int, ...]] = Counter()
    c_conv: Counter[tuple[int, ...]] = Counter()
    for s in range(n_trials):
        r_u = project_trace(
            model,
            query="q",
            expert_trajectory="e",
            cfg=ProjectionConfig(block_size=4, max_tokens=4, n_mcmc=4, temperature=1.2, beta=1.2, seed=s),
        )
        r_s = project_surprise_mh(
            model,
            query="q",
            expert_trajectory="e",
            eta=1.2,
            proposal_gamma=0.45,
            cfg=ProjectionConfig(block_size=4, max_tokens=4, n_mcmc=4, temperature=1.2, beta=1.2, seed=s),
        )
        c_unif[r_u.token_ids] += 1
        c_surp[r_s.token_ids] += 1

    tv_unif_4 = _tv_distance(exact_unconstrained, c_unif, n_trials)
    tv_surp_4 = _tv_distance(exact_unconstrained, c_surp, n_trials)
    assert tv_surp_4 < tv_unif_4 - 0.30, f"Expected Surprise-PoE MH ({tv_surp_4:.3f}) << Uniform MH ({tv_unif_4:.3f})"

    # Verify Hastings cut-ratio + PoE reverse-kernel ratio matches the 81-state i.i.d. oracle floor (~0.047-0.074)!
    for s in range(1200):
        r_c = project_surprise_mh(
            model,
            query="q",
            expert_trajectory="e",
            eta=1.2,
            proposal_gamma=0.45,
            cfg=ProjectionConfig(block_size=4, max_tokens=4, n_mcmc=30, temperature=1.2, beta=1.2, seed=5000 + s),
        )
        c_conv[r_c.token_ids] += 1
    tv_conv = _tv_distance(exact_unconstrained, c_conv, 1200)
    assert tv_conv < 0.075, f"Surprise-PoE MH asymptotic bias detected: TV={tv_conv:.4f}"


def test_kl_gated_smc_matches_constrained_information_projection_in_one_sweep() -> None:
    """Entropy-Gated PoE-SMC (K=16 particles, 4 batched steps) must recover the exact constrained
    81-state information projection `p(x)^beta * 1[x_3 == 0] / Z` in ONE left-to-right sweep."""
    model = MultiTokenShockModel()
    exact_constrained = model.exact_posterior(beta=1.2, constrained=True)

    def verifier(txt: str) -> bool:
        return txt.endswith(",0")

    counts: Counter[tuple[int, ...]] = Counter()
    cloud_mass: dict[tuple[int, ...], float] = {seq: 0.0 for seq in exact_constrained}
    n_runs = 1000
    for s in range(n_runs):
        cfg = SMCConfig(
            n_particles=16,
            max_tokens=4,
            resample_every=2,
            temperature=1.2,
            beta=1.2,
            gamma_min=0.05,
            gamma_max=0.85,
            kl_gate_alpha=4.0,
            kl_gate_delta=0.35,
            seed=s,
        )
        res = project_smc(model, query="q", expert_trajectory="e", cfg=cfg, verifier=verifier)
        assert res.stats.info_preserved is True
        assert res.stats.forward_passes == 4  # strictly 1 batched forward per token!
        counts[res.token_ids] += 1
        for part, w in zip(res.particles, res.weights, strict=True):
            cloud_mass[part] += w / n_runs

    tv_single = _tv_distance(exact_constrained, counts, n_runs)
    tv_cloud = 0.5 * sum(abs(exact_constrained[seq] - cloud_mass[seq]) for seq in exact_constrained)
    assert tv_single < 0.06, f"Entropy-Gated SMC single-draw mismatch: TV={tv_single:.4f}"
    assert tv_cloud < tv_single and tv_cloud < 0.045, f"Rao-Blackwellized cloud mismatch: TV={tv_cloud:.4f}"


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


def test_loop_speculative_smc_and_mh_on_tiny_inkling() -> None:
    raw_model = tiny_mini(passes=3)
    seq_model = HFSequenceModel(raw_model, CharTokenizer())

    # 1. Vanilla MH
    cfg_mh = ProjectionConfig(block_size=4, max_tokens=8, n_mcmc=2, temperature=1.0, seed=7)
    res_mh = project_trace(seq_model, query="2+2=", expert_trajectory="4", cfg=cfg_mh, verifier=lambda s: len(s) > 0)
    assert len(res_mh.token_ids) == 8 and res_mh.stats.info_preserved is True

    # 2. Loop-Speculative KL-Gated SMC: draft at k=1 (6 layer calls), score blocks at k=3 (10 layer calls)
    cfg_spec = SMCConfig(
        n_particles=6,
        max_tokens=8,
        resample_every=4,
        draft_passes=1,
        target_passes=3,
        seed=11,
    )
    cfg_full = SMCConfig(
        n_particles=6,
        max_tokens=8,
        resample_every=4,
        draft_passes=3,
        target_passes=3,
        seed=11,
    )
    res_spec = project_smc(seq_model, query="2+2=", expert_trajectory="4", cfg=cfg_spec, verifier=lambda s: len(s) > 0)
    res_full = project_smc(seq_model, query="2+2=", expert_trajectory="4", cfg=cfg_full, verifier=lambda s: len(s) > 0)
    assert len(res_spec.token_ids) == 8
    assert raw_model.config.loop_num_passes == 3  # loop depth restored cleanly
    assert math.isfinite(res_spec.stats.selected_logp)
    # Loop-speculative drafting must strictly reduce total decoder-layer call units vs k=3-only SMC!
    assert res_spec.stats.layer_call_units < res_full.stats.layer_call_units
