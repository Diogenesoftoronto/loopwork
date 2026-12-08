"""Enumerable toy sequence model for E3: 3^4 = 81 trajectories with a closed-form target.

Shared by the E3 benchmark (`loopwork lab e3`) and the exactness tests in tests/test_fws.py.
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Sequence

import torch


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
