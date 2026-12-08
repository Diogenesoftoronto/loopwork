"""Batched teacher-forced scoring for causal LMs, plus the one knob looped models expose.

Right padding is exact for a causal model (no position attends forward, causal convs only look
back), so batches need no attention mask and padded positions are simply ignored.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopwork.evals.tasks import McItem, Task

if TYPE_CHECKING:
    import torch


def set_loop_passes(model: Any, k: int) -> int:
    """Set the pass count of every looped sub-config (Inkling-2-Mini reads it on each forward).
    Returns how many configs were patched; 0 means the model is not looped."""
    hit = 0
    seen: set[int] = set()
    for m in [model, *model.modules()]:
        cfgs = [getattr(m, "config", None)]
        cfgs.append(getattr(cfgs[0], "text_config", None) if cfgs[0] is not None else None)
        for cfg in cfgs:
            if cfg is not None and id(cfg) not in seen and hasattr(cfg, "loop_num_passes"):
                cfg.loop_num_passes = k
                seen.add(id(cfg))
                hit += 1
    return hit


def layer_calls(k: int, *, n_layers: int = 24, loop_start: int = 6, loop_end: int = 18) -> int:
    """Decoder-layer calls per token at k passes (defaults: Inkling-2-Mini, 48 at the released k=3)."""
    return n_layers + (k - 1) * (loop_end - loop_start)


def loop_geometry(model: Any) -> dict[str, int]:
    """Read (n_layers, loop_start, loop_end) from a looped model's config; Mini's values otherwise."""
    for m in [model, *model.modules()]:
        cfg = getattr(m, "config", None)
        cfg = getattr(cfg, "text_config", cfg)
        if cfg is not None and hasattr(cfg, "loop_layer_index_start"):
            return {
                "n_layers": int(cfg.num_hidden_layers),
                "loop_start": int(cfg.loop_layer_index_start),
                "loop_end": int(cfg.loop_layer_index_end),
            }
    return {}


@dataclass(slots=True, frozen=True)
class Pair:
    item: int
    choice: int
    ids: tuple[int, ...]
    cont_start: int  # first index of the continuation inside ids


@dataclass(slots=True, frozen=True)
class PairScore:
    logprob: float
    n_tokens: int
    all_argmax: bool


def encode(tok: Any, task: Task) -> list[Pair]:
    pairs: list[Pair] = []
    for i, it in enumerate(task.items):
        conts = it.choices if isinstance(it, McItem) else (it.target,)
        ctx = tok(it.ctx, add_special_tokens=False)["input_ids"]
        for c, cont in enumerate(conts):
            full = tok(it.ctx + cont, add_special_tokens=False)["input_ids"]
            p = next((j for j, (a, b) in enumerate(zip(ctx, full, strict=False)) if a != b), min(len(ctx), len(full)))
            pairs.append(Pair(i, c, tuple(full), min(p, len(full) - 1)))
    return pairs


def _batches(pairs: Sequence[Pair], token_budget: int) -> list[list[int]]:
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i].ids))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(pairs[i].ids) + 1) > token_budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return [*out, cur] if cur else out


def score(model: Any, pairs: Sequence[Pair], *, bos: int, token_budget: int = 6144) -> list[PairScore]:
    import torch

    dev = next(model.parameters()).device
    res: list[PairScore | None] = [None] * len(pairs)
    for idx in _batches(pairs, token_budget):
        batch = [pairs[i] for i in idx]
        ids = torch.full((len(batch), max(len(b.ids) for b in batch) + 1), bos, dtype=torch.long)
        for r, b in enumerate(batch):
            ids[r, 1 : 1 + len(b.ids)] = torch.tensor(b.ids)
        with torch.no_grad():
            logits = model(input_ids=ids.to(dev)).logits.float()
        logp = torch.log_softmax(logits, -1)
        for r, (i, b) in enumerate(zip(idx, batch, strict=True)):
            pos = torch.arange(b.cont_start, len(b.ids), device=dev)  # logits[t] predicts ids[t+1] = b.ids[t]
            tgt = torch.tensor(b.ids[b.cont_start :], device=dev)
            lp = logp[r, pos].gather(-1, tgt[:, None]).squeeze(-1)
            res[i] = PairScore(float(lp.sum()), len(tgt), bool((logits[r, pos].argmax(-1) == tgt).all()))
        del logits, logp
    assert all(r is not None for r in res)
    return [r for r in res if r is not None]


@dataclass(slots=True, frozen=True)
class TaskResult:
    correct: tuple[bool, ...]
    correct_norm: tuple[bool, ...] | None  # length-normalised MC accuracy
    nll: tuple[float, ...] | None  # per-token NLL of exact targets


def grade(
    task: Task, pairs: Sequence[Pair], scores: Sequence[PairScore], *, key: Sequence[int] | None = None
) -> TaskResult:
    """Grade scored pairs. `key` overrides the gold labels (used by the shuffled-key control)."""
    if not task.is_mc:
        return TaskResult(tuple(s.all_argmax for s in scores), None, tuple(-s.logprob / s.n_tokens for s in scores))
    by_item: dict[int, list[tuple[int, PairScore]]] = {}
    for p, s in zip(pairs, scores, strict=True):
        by_item.setdefault(p.item, []).append((p.choice, s))
    correct, correct_norm = [], []
    for i, it in enumerate(task.items):
        assert isinstance(it, McItem)
        gold = key[i] if key is not None else it.label
        cs = sorted(by_item[i])
        correct.append(max(cs, key=lambda c: c[1].logprob)[0] == gold)
        correct_norm.append(max(cs, key=lambda c: c[1].logprob / max(1, len(it.choices[c[0]])))[0] == gold)
    return TaskResult(tuple(correct), tuple(correct_norm), None)


def next_token_logprobs(model: Any, chunks: torch.Tensor, *, batch: int = 8, topk: int = 64):
    """Held-out NLL per token and the top-k next-token distribution (for inter-pass divergences)."""
    import torch

    nlls, tops = [], []
    with torch.no_grad():
        for b in range(0, len(chunks), batch):
            x = chunks[b : b + batch].to(next(model.parameters()).device)
            lp = torch.log_softmax(model(input_ids=x).logits.float(), -1)[:, :-1]
            nlls.append(-lp.gather(-1, x[:, 1:, None]).squeeze(-1).cpu())
            t = lp.topk(topk, -1)
            tops.append((t.values.cpu(), t.indices.cpu()))
    return torch.cat(nlls), tops


def topk_kl(p_tops: list, q_tops: list) -> float:
    """KL(p || q) per token on p's top-k support; q's mass outside its own top-k floored at its k-th value."""
    import torch

    tot, cnt = 0.0, 0
    for (vp, ip), (vq, iq) in zip(p_tops, q_tops, strict=True):
        match = ip[..., :, None] == iq[..., None, :]
        lq = torch.where(match.any(-1), (vq[..., None, :] * match).sum(-1), vq[..., -1:].expand_as(vp))
        tot += float((vp.exp() * (vp - lq)).sum())
        cnt += vp.shape[0] * vp.shape[1]
    return tot / cnt


def top1_agreement(p_tops: list, q_tops: list) -> float:
    import torch

    a = torch.cat([i[..., 0].flatten() for _, i in p_tops])
    b = torch.cat([i[..., 0].flatten() for _, i in q_tops])
    return float((a == b).float().mean())
