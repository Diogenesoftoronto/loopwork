"""Blockwise Metropolis-Hastings projection sampling (arXiv:2610.02140, Algorithm 1)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from loopwork.fws.config import ProjectionConfig
from loopwork.fws.prompts import format_proposal_prompt


class SequenceModel(Protocol):
    """Minimal interface needed by Algorithm 1: score any completion and sample a continuation."""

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


@dataclass(slots=True, frozen=True)
class MCMCStats:
    proposals: int
    accepted: int
    rejected_by_verifier: int
    initial_logp: float
    final_logp: float
    info_preserved: bool | None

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
    beta: float = 1.0,
) -> float:
    """Log Metropolis-Hastings acceptance ratio `min(0, beta*(log p' - log p) + log q(x|x') - log q(x'|x))`."""
    raw = beta * (log_p_prop - log_p_curr) + (log_q_curr_given_prop - log_q_prop_given_curr)
    return min(0.0, raw)


def project_trace(
    model: SequenceModel,
    *,
    query: str,
    expert_trajectory: str,
    cfg: ProjectionConfig,
    verifier: Callable[[str], bool] | None = None,
) -> ProjectionResult:
    """Run Algorithm 1 on one `(query, expert_trajectory)` pair.

    In block stage `b = 0, 1, ...`:
      1. Extend the current prefix by up to `block_size` tokens via the conditioned proposal `kappa_C`.
      2. Run `n_mcmc` Metropolis-Hastings steps over the full prefix `[0 : len(x)]`:
         - sample cut index `m ~ Uniform({0, ..., len(x) - 1})`,
         - resample the suffix of length `len(x) - m` from `kappa_C(. | query, expert, x[:m])`,
         - accept with probability `min(1, [p(x')/p(x)]^beta * kappa_C(x[m:]|...) / kappa_C(x'[m:]|...))`.
      3. Stop early if an EOS token is produced at the end of a stage.
    """
    rng = random.Random(cfg.seed)
    eos = model.eos_id()
    base_prompt_ids = model.encode(query)
    prop_prompt_ids = model.encode(format_proposal_prompt(query, expert_trajectory, partial=""))

    x: list[int] = []
    proposals = 0
    accepted = 0
    rejected_ver = 0
    initial_logp: float | None = None

    n_blocks = math.ceil(cfg.max_tokens / cfg.block_size)
    for b in range(n_blocks):
        target_len = min(cfg.max_tokens, (b + 1) * cfg.block_size)
        need = target_len - len(x)
        if need <= 0:
            break

        ext, _ = model.sample(prop_prompt_ids, x, need, temperature=cfg.temperature, rng=rng)
        x = [*x, *ext]
        log_p_curr = model.logprob(base_prompt_ids, x)
        if initial_logp is None:
            initial_logp = log_p_curr

        for _ in range(cfg.n_mcmc):
            if not x:
                break
            m = rng.randrange(len(x))
            prefix = x[:m]
            suffix_curr = x[m:]
            suffix_prop, log_q_fwd = model.sample(
                prop_prompt_ids, prefix, len(suffix_curr), temperature=cfg.temperature, rng=rng
            )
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

            log_p_prop = model.logprob(base_prompt_ids, x_prop)
            # Reverse proposal probability: exact log_softmax(logits / temperature) for suffix_curr.
            log_q_rev = model.logprob([*prop_prompt_ids, *prefix], suffix_curr, temperature=cfg.temperature)
            log_alpha = mh_accept_log_ratio(
                log_p_prop=log_p_prop,
                log_p_curr=log_p_curr,
                log_q_curr_given_prop=log_q_rev,
                log_q_prop_given_curr=log_q_fwd,
                beta=cfg.beta,
            )
            if math.log(max(rng.random(), 1e-30)) <= log_alpha:
                x = x_prop
                log_p_curr = log_p_prop
                accepted += 1

        if eos is not None and eos in x:
            x = x[: x.index(eos) + 1]
            break

    final_logp = model.logprob(base_prompt_ids, x) if x else 0.0
    text = model.decode(x)
    preserved = verifier(text) if verifier is not None else None
    stats = MCMCStats(
        proposals=proposals,
        accepted=accepted,
        rejected_by_verifier=rejected_ver,
        initial_logp=initial_logp if initial_logp is not None else final_logp,
        final_logp=final_logp,
        info_preserved=preserved,
    )
    return ProjectionResult(tuple(x), text, stats)


class HFSequenceModel:
    """`SequenceModel` backed by any PyTorch/HF causal LM (works with Inkling-2-Mini and `tiny_mini`)."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tok = tokenizer
        self._dev = next(model.parameters()).device
        self._bos = getattr(tokenizer, "bos_token_id", None)
        if self._bos is None:
            self._bos = getattr(tokenizer, "eos_token_id", None)

    def encode(self, text: str) -> list[int]:
        return list(self.tok(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: Sequence[int]) -> str:
        if hasattr(self.tok, "decode"):
            return str(self.tok.decode(list(ids), skip_special_tokens=True))
        return " ".join(str(i) for i in ids)

    def eos_id(self) -> int | None:
        return getattr(self.tok, "eos_token_id", None)

    def _with_bos(self, ids: Sequence[int]) -> list[int]:
        return [self._bos, *ids] if self._bos is not None else list(ids)

    @torch.no_grad()
    def logprob(self, prompt_ids: Sequence[int], completion_ids: Sequence[int], *, temperature: float = 1.0) -> float:
        if not completion_ids:
            return 0.0
        full = self._with_bos([*prompt_ids, *completion_ids])
        start = len(full) - len(completion_ids)
        x = torch.tensor([full], dtype=torch.long, device=self._dev)
        logits = self.model(input_ids=x).logits[0].float() / temperature
        logp = torch.log_softmax(logits, dim=-1)
        pos = torch.arange(start - 1, len(full) - 1, device=self._dev)
        tgt = torch.tensor(list(completion_ids), dtype=torch.long, device=self._dev)
        return float(logp[pos].gather(-1, tgt[:, None]).sum().item())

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
