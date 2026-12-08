"""Blockwise & Surprise-Targeted Metropolis-Hastings projection sampling (arXiv:2610.02140 + E3 upgrades)."""

from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from loopwork.elastic.sampler import loop_passes
from loopwork.evals.scoring import layer_calls, loop_geometry
from loopwork.fws.config import ProjectionConfig
from loopwork.fws.prompts import format_proposal_prompt


class SequenceModel(Protocol):
    """Minimal interface for MH projection sampling (also supports batched SMC via optional methods)."""

    def encode(self, text: str) -> list[int]: ...

    def decode(self, ids: Sequence[int]) -> str: ...

    def eos_id(self) -> int | None: ...

    def logprob(self, prompt_ids: Sequence[int], completion_ids: Sequence[int], *, temperature: float = 1.0) -> float:
        """Exact `sum_t log p_T(completion[t] | prompt, completion[:t])` under `softmax(logits / temperature)`."""
        ...

    def sample(
        self,
        prompt_ids: Sequence[int],
        prefix_ids: Sequence[int],
        n_tokens: int,
        *,
        temperature: float,
        rng: random.Random,
    ) -> tuple[list[int], float]:
        """Autoregressively sample up to `n_tokens` tokens after `prompt_ids + prefix_ids`.
        Returns `(new_tokens, log_q_new_tokens)` under the sampling distribution."""
        ...


def _token_logprobs_for_model(
    model: SequenceModel,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    temperature: float = 1.0,
    passes: int | None = None,
) -> list[float]:
    """Per-token log-probs `[len(completion_ids)]` in 1 forward pass when supported, fallback otherwise."""
    if not completion_ids:
        return []
    fn = getattr(model, "token_logprobs", None)
    if callable(fn):
        res: Any = fn(prompt_ids, completion_ids, temperature=temperature, passes=passes)
        return [float(v) for v in res]
    return [
        model.logprob([*prompt_ids, *completion_ids[:t]], [completion_ids[t]], temperature=temperature)
        for t in range(len(completion_ids))
    ]


def surprise_cut_logprobs(tok_logps: Sequence[float], eta: float) -> list[float]:
    """Compute `log q_cut(m | x)` where `q_cut(m | x) proportional to exp(eta * (-log p(x_m | x_<m)))`.

    At `eta == 0`, returns uniform `[-log(L), ..., -log(L)]`.
    """
    n = len(tok_logps)
    if n == 0:
        return []
    if eta <= 0.0:
        u = -math.log(n)
        return [u] * n
    scores = [-eta * lp for lp in tok_logps]
    m = max(scores)
    lse = m + math.log(sum(math.exp(s - m) for s in scores))
    return [s - lse for s in scores]


@dataclass(slots=True, frozen=True)
class MCMCStats:
    proposals: int
    accepted: int
    rejected_by_verifier: int
    initial_logp: float
    final_logp: float
    info_preserved: bool | None
    forward_passes: int = 0
    layer_call_units: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposals if self.proposals > 0 else 0.0

    @property
    def logp_gain(self) -> float:
        return self.final_logp - self.initial_logp

    def dead_fish_flags(self) -> list[str]:
        """Diagnostic warnings when the chain is probably not doing useful projection."""
        flags: list[str] = []
        if self.proposals >= 4 and self.acceptance_rate < 0.05:
            flags.append("frozen_chain: acceptance_rate < 0.05")
        if self.proposals >= 8 and self.acceptance_rate > 0.98:
            flags.append("unchecked_random_walk: acceptance_rate > 0.98")
        if self.info_preserved is False:
            flags.append("info_lost: final trace failed verifier")
        return flags


@dataclass(slots=True, frozen=True)
class ProjectionResult:
    token_ids: tuple[int, ...]
    text: str
    stats: MCMCStats


def mh_accept_log_ratio(
    *,
    log_p_prop: float,
    log_p_curr: float,
    log_q_curr_given_prop: float,
    log_q_prop_given_curr: float,
    log_cut_curr_given_prop: float = 0.0,
    log_cut_prop_given_curr: float = 0.0,
    beta: float = 1.0,
) -> float:
    """Exact log Metropolis-Hastings acceptance ratio including optional non-uniform cut Hastings ratio.

    Satisfies per-index detailed balance `pi(x) q_cut(m|x) kappa(x'|x,m) A_m(x',x) == symmetric`
    for every cut index `m`, which sums over `m` to exact global detailed balance `pi(x) P(x->x') = pi(x') P(x'->x)`.
    """
    raw = (
        beta * (log_p_prop - log_p_curr)
        + (log_q_curr_given_prop - log_q_prop_given_curr)
        + (log_cut_curr_given_prop - log_cut_prop_given_curr)
    )
    return min(0.0, raw)


def _sample_proposal(
    model: SequenceModel,
    base_prompt_ids: Sequence[int],
    prop_prompt_ids: Sequence[int],
    prefix_ids: Sequence[int],
    n_tokens: int,
    *,
    temperature: float,
    proposal_gamma: float,
    passes: int | None,
    rng: random.Random,
) -> tuple[list[int], float]:
    batch_fn = getattr(model, "next_token_logits_batch", None)
    if proposal_gamma >= 1.0 or not callable(batch_fn):
        raw_model = getattr(model, "model", None)
        ctx = loop_passes(raw_model, passes) if (passes is not None and raw_model is not None) else nullcontext()
        with ctx:
            return model.sample(prop_prompt_ids, prefix_ids, n_tokens, temperature=temperature, rng=rng)

    seq = list(prefix_ids)
    out: list[int] = []
    total_logq = 0.0
    eos = model.eos_id()
    for _ in range(n_tokens):
        logits: Any = batch_fn([[*base_prompt_ids, *seq], [*prop_prompt_ids, *seq]], passes=passes)
        gen_t = torch.Generator(device=logits.device).manual_seed(rng.randrange(2**31))
        lp_base = torch.log_softmax(logits[0].float() / temperature, dim=-1)
        lp_hint = torch.log_softmax(logits[1].float() / temperature, dim=-1)
        log_q = torch.log_softmax((1.0 - proposal_gamma) * lp_base + proposal_gamma * lp_hint, dim=-1)
        tok = int(torch.multinomial(log_q.exp(), num_samples=1, generator=gen_t).item())
        out.append(tok)
        seq.append(tok)
        total_logq += float(log_q[tok].item())
        if eos is not None and tok == eos:
            break
    return out, total_logq


def _proposal_logprob(
    model: SequenceModel,
    base_prompt_ids: Sequence[int],
    prop_prompt_ids: Sequence[int],
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    *,
    temperature: float,
    proposal_gamma: float,
    passes: int | None,
) -> tuple[float, int]:
    """Return `(log_q(suffix | prefix), forward_passes_used)` matching `_sample_proposal`."""
    batch_fn = getattr(model, "next_token_logits_batch", None)
    if proposal_gamma >= 1.0 or not callable(batch_fn):
        lps = _token_logprobs_for_model(
            model, [*prop_prompt_ids, *prefix_ids], suffix_ids, temperature=temperature, passes=passes
        )
        return sum(lps), 1
    if not suffix_ids:
        return 0.0, 0
    # Evaluate all suffix prefix steps in ONE batched forward pass!
    unhinted = [[*base_prompt_ids, *prefix_ids, *suffix_ids[:t]] for t in range(len(suffix_ids))]
    hinted = [[*prop_prompt_ids, *prefix_ids, *suffix_ids[:t]] for t in range(len(suffix_ids))]
    m = len(suffix_ids)
    logits: Any = batch_fn([*unhinted, *hinted], passes=passes)
    lp_base = torch.log_softmax(logits[:m].float() / temperature, dim=-1)
    lp_hint = torch.log_softmax(logits[m:].float() / temperature, dim=-1)
    log_q = torch.log_softmax((1.0 - proposal_gamma) * lp_base + proposal_gamma * lp_hint, dim=-1)
    tgt = torch.tensor(list(suffix_ids), dtype=torch.long, device=log_q.device)
    return float(log_q.gather(-1, tgt[:, None]).sum().item()), 1


def _calls_per_forward(model: SequenceModel, passes: int | None) -> int:
    fn = getattr(model, "calls_per_forward", None)
    if callable(fn):
        return int(fn(passes))
    return 1


def project_trace(
    model: SequenceModel,
    *,
    query: str,
    expert_trajectory: str,
    cfg: ProjectionConfig,
    verifier: Callable[[str], bool] | None = None,
) -> ProjectionResult:
    """Run blockwise MH projection (uniform when `surprise_eta == 0`, surprise-targeted when `> 0`)."""
    rng = random.Random(cfg.seed)
    eos = model.eos_id()
    base_prompt_ids = model.encode(query)
    prop_prompt_ids = model.encode(format_proposal_prompt(query, expert_trajectory, partial=""))

    draft_c = _calls_per_forward(model, cfg.draft_passes)
    target_c = _calls_per_forward(model, cfg.target_passes)

    x: list[int] = []
    proposals = 0
    accepted = 0
    rejected_ver = 0
    forwards = 0
    call_units = 0
    initial_logp: float | None = None

    n_blocks = math.ceil(cfg.max_tokens / cfg.block_size)
    for b in range(n_blocks):
        target_len = min(cfg.max_tokens, (b + 1) * cfg.block_size)
        need = target_len - len(x)
        if need <= 0:
            break

        ext, _ = _sample_proposal(
            model,
            base_prompt_ids,
            prop_prompt_ids,
            x,
            need,
            temperature=cfg.temperature,
            proposal_gamma=cfg.proposal_gamma,
            passes=cfg.draft_passes,
            rng=rng,
        )
        forwards += len(ext)
        call_units += len(ext) * draft_c
        x = [*x, *ext]

        curr_tok_lps = _token_logprobs_for_model(model, base_prompt_ids, x, passes=cfg.target_passes)
        forwards += 1
        call_units += target_c
        log_p_curr = sum(curr_tok_lps)
        if initial_logp is None:
            initial_logp = log_p_curr

        for _ in range(cfg.n_mcmc):
            if not x:
                break
            cut_logps_curr = surprise_cut_logprobs(curr_tok_lps, cfg.surprise_eta)
            cut_weights = [math.exp(lp) for lp in cut_logps_curr]
            m = rng.choices(range(len(x)), weights=cut_weights, k=1)[0]

            prefix = x[:m]
            suffix_curr = x[m:]
            suffix_prop, log_q_fwd = _sample_proposal(
                model,
                base_prompt_ids,
                prop_prompt_ids,
                prefix,
                len(suffix_curr),
                temperature=cfg.temperature,
                proposal_gamma=cfg.proposal_gamma,
                passes=cfg.draft_passes,
                rng=rng,
            )
            forwards += len(suffix_prop)
            call_units += len(suffix_prop) * draft_c
            x_prop = [*prefix, *suffix_prop]
            proposals += 1

            if (
                cfg.enforce_verifier_in_chain
                and verifier is not None
                and b == n_blocks - 1
                and not verifier(model.decode(x_prop))
            ):
                rejected_ver += 1
                continue

            prop_tok_lps = _token_logprobs_for_model(model, base_prompt_ids, x_prop, passes=cfg.target_passes)
            forwards += 1
            call_units += target_c
            log_p_prop = sum(prop_tok_lps)
            cut_logps_prop = surprise_cut_logprobs(prop_tok_lps, cfg.surprise_eta)

            log_q_rev, rev_fwds = _proposal_logprob(
                model,
                base_prompt_ids,
                prop_prompt_ids,
                prefix,
                suffix_curr,
                temperature=cfg.temperature,
                proposal_gamma=cfg.proposal_gamma,
                passes=cfg.draft_passes,
            )
            forwards += rev_fwds
            call_units += rev_fwds * draft_c

            log_alpha = mh_accept_log_ratio(
                log_p_prop=log_p_prop,
                log_p_curr=log_p_curr,
                log_q_curr_given_prop=log_q_rev,
                log_q_prop_given_curr=log_q_fwd,
                log_cut_curr_given_prop=cut_logps_prop[m],
                log_cut_prop_given_curr=cut_logps_curr[m],
                beta=cfg.beta,
            )
            if math.log(max(rng.random(), 1e-30)) <= log_alpha:
                x = x_prop
                curr_tok_lps = prop_tok_lps
                log_p_curr = log_p_prop
                accepted += 1

        if eos is not None and eos in x:
            x = x[: x.index(eos) + 1]
            break

    final_logp = sum(_token_logprobs_for_model(model, base_prompt_ids, x, passes=cfg.target_passes)) if x else 0.0
    text = model.decode(x)
    preserved = verifier(text) if verifier is not None else None
    stats = MCMCStats(
        proposals=proposals,
        accepted=accepted,
        rejected_by_verifier=rejected_ver,
        initial_logp=initial_logp if initial_logp is not None else final_logp,
        final_logp=final_logp,
        info_preserved=preserved,
        forward_passes=forwards,
        layer_call_units=call_units,
    )
    return ProjectionResult(tuple(x), text, stats)


def project_surprise_mh(
    model: SequenceModel,
    *,
    query: str,
    expert_trajectory: str,
    cfg: ProjectionConfig,
    eta: float = 1.0,
    proposal_gamma: float | None = None,
    verifier: Callable[[str], bool] | None = None,
) -> ProjectionResult:
    """Convenience wrapper running Surprise-Targeted MH (with optional PoE `proposal_gamma`)."""
    use_cfg = dataclasses.replace(
        cfg,
        surprise_eta=eta if cfg.surprise_eta == 0.0 else cfg.surprise_eta,
        proposal_gamma=proposal_gamma if proposal_gamma is not None else cfg.proposal_gamma,
    )
    return project_trace(model, query=query, expert_trajectory=expert_trajectory, cfg=use_cfg, verifier=verifier)


class HFSequenceModel:
    """`SequenceModel` + batched SMC backend for any PyTorch/HF causal LM (Inkling-2-Mini, `tiny_mini`)."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tok = tokenizer
        self._dev = next(model.parameters()).device
        self._bos = getattr(tokenizer, "bos_token_id", None)
        if self._bos is None:
            self._bos = getattr(tokenizer, "eos_token_id", None)
        self._geom = loop_geometry(model)

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: Sequence[int]) -> str:
        if hasattr(self.tok, "decode"):
            return str(self.tok.decode(list(ids), skip_special_tokens=True))
        return " ".join(str(i) for i in ids)

    def eos_id(self) -> int | None:
        return getattr(self.tok, "eos_token_id", None)

    def calls_per_forward(self, passes: int | None = None) -> int:
        if not self._geom:
            return 1
        k = passes if passes is not None else int(getattr(self.model.config, "loop_num_passes", 3))
        return layer_calls(k, **self._geom)

    def _with_bos(self, ids: Sequence[int]) -> list[int]:
        return [self._bos, *ids] if self._bos is not None else list(ids)

    @torch.no_grad()
    def token_logprobs(
        self,
        prompt_ids: Sequence[int],
        completion_ids: Sequence[int],
        *,
        temperature: float = 1.0,
        passes: int | None = None,
    ) -> list[float]:
        if not completion_ids:
            return []
        full = self._with_bos([*prompt_ids, *completion_ids])
        start = len(full) - len(completion_ids)
        x = torch.tensor([full], dtype=torch.long, device=self._dev)
        ctx = loop_passes(self.model, passes) if (passes is not None and self._geom) else nullcontext()
        with ctx:
            logits = self.model(input_ids=x).logits[0].float() / temperature
        logp = torch.log_softmax(logits, dim=-1)
        pos = torch.arange(start - 1, len(full) - 1, device=self._dev)
        tgt = torch.tensor(list(completion_ids), dtype=torch.long, device=self._dev)
        return [float(v) for v in logp[pos].gather(-1, tgt[:, None]).squeeze(-1).tolist()]

    @torch.no_grad()
    def logprob(self, prompt_ids: Sequence[int], completion_ids: Sequence[int], *, temperature: float = 1.0) -> float:
        return sum(self.token_logprobs(prompt_ids, completion_ids, temperature=temperature))

    @torch.no_grad()
    def next_token_logits_batch(self, sequences: Sequence[Sequence[int]], *, passes: int | None = None) -> torch.Tensor:
        """Batched next-token logits `[B, V]` in fp32 using right padding (exact for causal LMs)."""
        with_bos = [self._with_bos(s) for s in sequences]
        pad_id = self._bos if self._bos is not None else 0
        max_len = max(len(s) for s in with_bos)
        x = torch.full((len(with_bos), max_len), pad_id, dtype=torch.long, device=self._dev)
        last_idx = []
        for r, s in enumerate(with_bos):
            x[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=self._dev)
            last_idx.append(len(s) - 1)
        ctx = loop_passes(self.model, passes) if (passes is not None and self._geom) else nullcontext()
        with ctx:
            logits = self.model(input_ids=x).logits.float()
        rows = torch.arange(len(with_bos), device=self._dev)
        cols = torch.tensor(last_idx, dtype=torch.long, device=self._dev)
        return logits[rows, cols]

    @torch.no_grad()
    def score_blocks_batch(
        self,
        prefixes: Sequence[Sequence[int]],
        blocks: Sequence[Sequence[int]],
        *,
        passes: int | None = None,
    ) -> list[float]:
        """Score `sum_t log p(block_i[t] | prefix_i, block_i[:t])` for all `B` rows in ONE forward pass."""
        fulls = [self._with_bos([*p, *b]) for p, b in zip(prefixes, blocks, strict=True)]
        pad_id = self._bos if self._bos is not None else 0
        max_len = max(len(s) for s in fulls)
        x = torch.full((len(fulls), max_len), pad_id, dtype=torch.long, device=self._dev)
        for r, s in enumerate(fulls):
            x[r, : len(s)] = torch.tensor(s, dtype=torch.long, device=self._dev)
        ctx = loop_passes(self.model, passes) if (passes is not None and self._geom) else nullcontext()
        with ctx:
            logp = torch.log_softmax(self.model(input_ids=x).logits.float(), dim=-1)
        scores: list[float] = []
        for r, (s, blk) in enumerate(zip(fulls, blocks, strict=True)):
            if not blk:
                scores.append(0.0)
                continue
            start = len(s) - len(blk)
            pos = torch.arange(start - 1, len(s) - 1, device=self._dev)
            tgt = torch.tensor(list(blk), dtype=torch.long, device=self._dev)
            scores.append(float(logp[r, pos].gather(-1, tgt[:, None]).sum().item()))
        return scores

    @torch.no_grad()
    def sample(
        self,
        prompt_ids: Sequence[int],
        prefix_ids: Sequence[int],
        n_tokens: int,
        *,
        temperature: float,
        rng: random.Random,
    ) -> tuple[list[int], float]:
        seq = self._with_bos([*prompt_ids, *prefix_ids])
        gen_t = torch.Generator(device=self._dev).manual_seed(rng.randrange(2**31))
        out: list[int] = []
        total_logq = 0.0
        eos = self.eos_id()
        for _ in range(n_tokens):
            x = torch.tensor([seq], dtype=torch.long, device=self._dev)
            logits = self.model(input_ids=x).logits[0, -1].float() / temperature
            logp = torch.log_softmax(logits, dim=-1)
            tok = int(torch.multinomial(logp.exp(), num_samples=1, generator=gen_t).item())
            out.append(tok)
            seq.append(tok)
            total_logq += float(logp[tok].item())
            if eos is not None and tok == eos:
                break
        return out, total_logq
