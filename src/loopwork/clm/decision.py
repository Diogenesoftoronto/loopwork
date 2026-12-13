"""E9 on Inkling-2-Mini: the decision mix at loop depth k = 1..4, and what to train for it.

Every question in the decision data (`loopwork.data`) becomes a lettered multiple-choice prompt
(yes/no questions become two options). One forward pass at depth `k` gives, per item:

  * the letter logits at the last position (Inkling answering as a plain LM: `bare`);
  * the final hidden state and each option's mean hidden state (what the CLM head reads).

Arms (one Modal job each, run in parallel):

  * `base`     frozen Inkling. Bare letters, bare letters with one temperature fitted on validation,
               and a `SpanHead` trained on cached features (one head per k and one elastic head for
               all k), chosen by a small learning-rate / weight-decay sweep on validation log loss.
  * `e2lora`   the same, with the E2 elastic LoRA adapter (general chat SFT, not decision data)
               loaded, to see whether a general LoRA helps or hurts the head.
  * `lora`     LoRA (r=16 on attention, as E2) and the head trained together on the decision mix,
               k sampled from {1,2,3,4} each step.
  * `unfreeze` the same, but instead of LoRA every attention and norm weight in the looped core
               (layers 6-17) is trainable.

Training uses soft cross-entropy against the exact target distribution where the generator knows
it (a proper scoring rule, so the minimiser is the true probability), plus the same loss on the
letter logits so the LM path keeps answering. Learning rates warm up, follow a cosine, and are
halved whenever validation log loss stops improving; the best validation state is kept.

Every arm also measures WikiText-103 perplexity at each k, so forgetting shows up next to the gains.
Predictions are written in the `loopwork data score` format for the paper's tables.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from loopwork.data.schema import LETTERS, DecisionExample

KS: tuple[int, ...] = (1, 2, 3, 4)
EVAL_SETS: tuple[str, ...] = ("test_synth", "test_real", "test_hf", "bench")
LORA_TARGETS = r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


# --------------------------------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Item:
    """One lettered choice question with its exact (or one-hot) target distribution."""

    id: str  # example id
    q: str  # question id
    set: str
    family: str
    task: str
    head: str  # state + question
    options: list[str]
    keys: list[str]
    gold: int
    target: list[float]
    exact: bool  # target is the true-process distribution, not just the observed answer
    noul: bool
    step: int | None = None
    difficulty: int = 0

    @classmethod
    def from_json(cls, line: str) -> Item:
        return cls(**json.loads(line))


def items_from_example(ex: DecisionExample, set_name: str) -> list[Item]:
    out: list[Item] = []
    for q in ex.questions:
        head = f"{ex.state}\n\nQUESTION: {q.instructions}\n"
        common = {
            "id": ex.id,
            "q": q.id,
            "set": set_name,
            "family": ex.family,
            "task": ex.task,
            "head": head,
            "step": ex.meta.get("step"),
            "difficulty": ex.difficulty,
        }
        if q.type == "choice" and isinstance(q.criteria, dict):
            keys = [str(k) for k in q.criteria]
            gold = keys.index(str(q.answer))
            if isinstance(q.target, dict):
                tgt = [float(q.target.get(k, 0.0)) for k in keys]
                s = sum(tgt)
                tgt, exact = [t / s for t in tgt], True
            else:
                tgt, exact = [1.0 if i == gold else 0.0 for i in range(len(keys))], False
            out.append(
                Item(
                    **common,
                    options=[str(v) for v in q.criteria.values()],
                    keys=keys,
                    gold=gold,
                    target=tgt,
                    exact=exact,
                    noul=False,
                )
            )
        elif q.type == "noul":
            yes = float(q.answer) >= 0.5
            if q.target is not None:
                p = float(q.target)  # ty: ignore[invalid-argument-type]
                tgt, exact = [p, 1.0 - p], True
            else:
                tgt, exact = ([1.0, 0.0] if yes else [0.0, 1.0]), False
            out.append(
                Item(
                    **common,
                    options=["yes", "no"],
                    keys=["1", "0"],
                    gold=0 if yes else 1,
                    target=tgt,
                    exact=exact,
                    noul=True,
                )
            )
    return out


def bench_items() -> list[Item]:
    """E6/E7/E8 decision suites (the paper's earlier E4 benchmark) as general-capability items."""
    from loopwork.clm.inkling import benchmark_items

    return [
        Item(
            id=it.id,
            q="q",
            set="bench",
            family=it.suite,
            task=f"bench.{it.suite}",
            head=f"{it.prompt}\n\nQUESTION: Which action is best?\n",
            options=list(it.options),
            keys=[str(i) for i in range(len(it.options))],
            gold=it.gold,
            target=[1.0 if i == it.gold else 0.0 for i in range(len(it.options))],
            exact=False,
            noul=False,
        )
        for it in benchmark_items(include_e8=True)
    ]


def _val_group(group: str) -> bool:
    import hashlib

    h = int.from_bytes(hashlib.sha256(f"loopwork-val:{group}".encode()).digest()[:8], "big")
    return h / 2**64 < 0.08


def build_sets(
    out: Path, *, n_train: int = 4000, n_test: int = 900, n_real: int = 400, n_hf: int = 400, seed: int = 0
) -> dict[str, int]:
    """Write `examples_<set>.jsonl` (DecisionExample, for `loopwork data score`) and `items_<set>.jsonl`.

    Validation is carved out of the train split by a second group hash, so no source is in both."""
    from loopwork.data.mix import DEFAULT_WEIGHTS, iter_examples

    out.mkdir(parents=True, exist_ok=True)
    synth_test = {f: w for f, w in DEFAULT_WEIGHTS.items() if f != "hf"}
    plans: dict[str, tuple[int, str, dict[str, float] | None]] = {
        "trainval": (n_train, "train", None),
        "test_synth": (n_test, "test", synth_test),
        "test_real": (n_real, "test", {"realcode": 1.0}),
        "test_hf": (n_hf, "test", {"hf": 1.0}),
    }
    counts: dict[str, int] = {}
    for name, (n, split, weights) in plans.items():
        exs = list(iter_examples(n, split=split, seed=seed, weights=weights))  # ty: ignore[invalid-argument-type]
        groups = {"train": [e for e in exs if not _val_group(e.group)], "val": [e for e in exs if _val_group(e.group)]}
        named = groups if name == "trainval" else {name: exs}
        for set_name, rows in named.items():
            items = [it for e in rows for it in items_from_example(e, set_name)]
            (out / f"examples_{set_name}.jsonl").write_text("".join(e.to_json() + "\n" for e in rows))
            (out / f"items_{set_name}.jsonl").write_text("".join(json.dumps(asdict(it)) + "\n" for it in items))
            counts[set_name] = len(items)
    bench = bench_items()
    (out / "items_bench.jsonl").write_text("".join(json.dumps(asdict(it)) + "\n" for it in bench))
    counts["bench"] = len(bench)
    return counts


_SECRETISH = re.compile(
    r"(?i)(api[_-]?key|secret|token|passw(or)?d|bearer|auth)\w*\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"
    r"|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?=[A-Za-z+]*[0-9])(?=[0-9+]*[A-Za-z])[A-Za-z0-9+]{32,}={0,2}"
    r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)


def looks_sensitive(ex: DecisionExample) -> bool:
    """Anything resembling a credential, a long opaque token or an email address."""
    texts = [ex.state, *(q.instructions for q in ex.questions)]
    texts += [str(v) for q in ex.questions if isinstance(q.criteria, dict) for v in q.criteria.values()]
    return any(_SECRETISH.search(t) for t in texts)


def build_local_set(
    out: Path,
    repos: Sequence[Path],
    *,
    per_repo: int = 60,
    seed: int = 0,
    name: str = "local",
    names: dict[Path, str] | None = None,
) -> dict[str, Any]:
    """`real.*` questions from local git checkouts (read at HEAD), for an eval-only set.

    Items that look like they contain a secret or an email address are dropped before anything is written."""
    from loopwork.data import realcode

    out.mkdir(parents=True, exist_ok=True)
    names = names or {}
    exs: list[DecisionExample] = []
    report: dict[str, Any] = {}
    for path in repos:
        key = realcode.register_local(path, names.get(path))
        rng = random.Random(f"local:{seed}:{key}")
        got: dict[str, DecisionExample] = {}
        dropped = 0
        cap = min(per_repo, 12 * len(realcode.load_repo(key).files))  # small repos would repeat themselves
        for _ in range(per_repo * 40):
            if len(got) >= cap:
                break
            for ex in realcode.generate_from(rng, rng.randint(1, 5), key):
                if ex.id in got:
                    continue
                if looks_sensitive(ex):
                    dropped += 1
                    continue
                got[ex.id] = ex
        exs += got.values()
        report[key] = {"examples": len(got), "dropped_sensitive": dropped, "files": len(realcode.load_repo(key).files)}
    items = [it for e in exs for it in items_from_example(e, name)]
    (out / f"examples_{name}.jsonl").write_text("".join(e.to_json() + "\n" for e in exs))
    (out / f"items_{name}.jsonl").write_text("".join(json.dumps(asdict(it)) + "\n" for it in items))
    report["items"] = len(items)
    return report


def load_items(data_dir: Path, name: str, limit: int | None = None) -> list[Item]:
    rows = [Item.from_json(line) for line in (data_dir / f"items_{name}.jsonl").read_text().splitlines() if line]
    if limit is not None and len(rows) > limit:
        rows = random.Random(f"limit:{name}").sample(rows, limit)
    return rows


# --------------------------------------------------------------------------------------------------
# Tokenization (segments tokenized separately so option spans are exact)
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Encoded:
    ids: list[int]
    spans: list[tuple[int, int]]  # [start, end) per option


@dataclass(slots=True)
class Tok:
    tok: Any
    bos: int
    letter_ids: list[int]
    max_len: int = 2048

    @classmethod
    def make(cls, tok: Any, max_len: int = 2048) -> Tok:
        bos = tok.bos_token_id if tok.bos_token_id is not None else (tok.eos_token_id or 0)
        letter_ids: list[int] = []
        for letter in LETTERS[:16]:
            ids = tok(f" {letter}", add_special_tokens=False)["input_ids"]
            letter_ids.append(ids[-1])
        if len(set(letter_ids)) != len(letter_ids):
            raise RuntimeError(f"letter tokens collide: {letter_ids}")
        return cls(tok, bos, letter_ids, max_len)

    def encode(self, it: Item) -> Encoded:
        enc = self.tok
        head = enc(it.head, add_special_tokens=False)["input_ids"]
        opts = [enc(f"{LETTERS[i]}. {o}\n", add_special_tokens=False)["input_ids"] for i, o in enumerate(it.options)]
        tail = enc("Answer with one letter.\nAnswer:", add_special_tokens=False)["input_ids"]
        budget = self.max_len - 1 - len(tail) - sum(len(o) for o in opts)
        if budget < 64:  # very long options: trim each option instead of the state
            cap = max(8, (self.max_len - 1 - len(tail) - 64) // max(1, len(opts)))
            opts = [o[:cap] for o in opts]
            budget = self.max_len - 1 - len(tail) - sum(len(o) for o in opts)
        head = head[-budget:] if len(head) > budget else head  # keep the question end of the state
        ids = [self.bos, *head]
        spans = []
        for o in opts:
            spans.append((len(ids), len(ids) + len(o)))
            ids += o
        ids += tail
        return Encoded(ids, spans)


# --------------------------------------------------------------------------------------------------
# Backbone access
# --------------------------------------------------------------------------------------------------


def _base(model: Any) -> Any:
    get = getattr(model, "get_base_model", None)
    return get() if callable(get) else model


def trunk(model: Any) -> Any:
    b = _base(model)
    inner = getattr(b, "model", None)
    lm = getattr(inner, "language_model", None) if inner is not None else None
    return lm if lm is not None else inner


def letter_logits(model: Any, h_last: torch.Tensor, letter_ids: Sequence[int]) -> torch.Tensor:
    """`[B, H]` final hidden -> `[B, L]` (softcapped) logits of the letter tokens only."""
    b = _base(model)
    w = b.lm_head.weight[list(letter_ids)]  # [L, H]
    logits = (h_last.to(w.dtype) @ w.T).float()
    cap = getattr(b, "logit_softcap", None)
    return cap(logits) if cap is not None else logits


def forward_batch(model: Any, tk: Tok, batch: Sequence[Encoded], dev: torch.device) -> tuple[torch.Tensor, ...]:
    """Right-padded forward (no mask needed: causal attention, we only read real positions).

    Returns final hidden `[B,H]`, option means `[B,C,H]`, option mask `[B,C]`, letter logits `[B,C]`."""
    t_max = max(len(e.ids) for e in batch)
    c_max = max(len(e.spans) for e in batch)
    ids = torch.full((len(batch), t_max), tk.bos, dtype=torch.long)
    for r, e in enumerate(batch):
        ids[r, : len(e.ids)] = torch.tensor(e.ids)
    hidden = trunk(model)(input_ids=ids.to(dev)).last_hidden_state  # [B,T,H]
    rows = torch.arange(len(batch), device=dev)
    last = torch.tensor([len(e.ids) - 1 for e in batch], device=dev)
    h_last = hidden[rows, last]
    seg = torch.zeros(len(batch), c_max, t_max, device=dev, dtype=hidden.dtype)
    mask = torch.zeros(len(batch), c_max, dtype=torch.bool, device=dev)
    for r, e in enumerate(batch):
        for c, (s, t) in enumerate(e.spans):
            seg[r, c, s:t] = 1.0 / max(1, t - s)
            mask[r, c] = True
    opts = torch.einsum("bct,bth->bch", seg, hidden)
    lets = letter_logits(model, h_last, tk.letter_ids[:c_max]).masked_fill(~mask, -1e4)
    return h_last, opts, mask, lets


def _batches(lens: Sequence[int], token_budget: int) -> list[list[int]]:
    order = sorted(range(len(lens)), key=lambda i: lens[i])
    out: list[list[int]] = []
    cur: list[int] = []
    for i in order:
        if cur and (len(cur) + 1) * lens[i] > token_budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return [*out, cur] if cur else out


@dataclass
class Features:
    final: torch.Tensor  # [N,H] fp16
    opts: torch.Tensor  # [N,C,H] fp16
    mask: torch.Tensor  # [N,C] bool
    letters: torch.Tensor  # [N,C] fp32
    target: torch.Tensor  # [N,C] fp32
    gold: torch.Tensor  # [N] long

    def to(self, dev: torch.device | str) -> Features:
        return Features(*(getattr(self, f).to(dev) for f in ("final", "opts", "mask", "letters", "target", "gold")))

    def take(self, idx: torch.Tensor) -> Features:
        return Features(*(getattr(self, f)[idx] for f in ("final", "opts", "mask", "letters", "target", "gold")))

    def __len__(self) -> int:
        return int(self.gold.shape[0])


def targets(items: Sequence[Item], c_max: int) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.zeros(len(items), c_max)
    for i, it in enumerate(items):
        t[i, : len(it.target)] = torch.tensor(it.target)
    return t, torch.tensor([it.gold for it in items], dtype=torch.long)


@torch.no_grad()
def extract(model: Any, tk: Tok, items: Sequence[Item], k: int, *, token_budget: int = 24576) -> Features:
    from loopwork.elastic.sampler import loop_passes

    dev = next(model.parameters()).device
    encs = [tk.encode(it) for it in items]
    c_max = max(len(e.spans) for e in encs)
    h = int(_base(model).lm_head.weight.shape[1])
    final = torch.zeros(len(items), h, dtype=torch.float16)
    opts = torch.zeros(len(items), c_max, h, dtype=torch.float16)
    mask = torch.zeros(len(items), c_max, dtype=torch.bool)
    lets = torch.full((len(items), c_max), -1e4)
    with loop_passes(_base(model), k):
        for idx in _batches([len(e.ids) for e in encs], token_budget):
            f, o, m, lg = forward_batch(model, tk, [encs[i] for i in idx], dev)
            c = o.shape[1]
            ix = torch.tensor(idx)
            final[ix] = f.half().cpu()
            opts[ix, :c] = o.half().cpu()
            mask[ix, :c] = m.cpu()
            lets[ix, :c] = lg.cpu()
    tgt, gold = targets(items, c_max)
    return Features(final, opts, mask, lets, tgt, gold)


# --------------------------------------------------------------------------------------------------
# Head
# --------------------------------------------------------------------------------------------------


class SpanHead(nn.Module):
    """Scores each option from [final, option, final * option] plus a learned weight on the LM's own
    letter log-probabilities (so the head starts from what Inkling already answers)."""

    def __init__(self, hidden_size: int, mlp_hidden: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.cfg = {"hidden_size": hidden_size, "mlp_hidden": mlp_hidden, "dropout": dropout}
        self.norm_f = nn.LayerNorm(hidden_size)
        self.norm_o = nn.LayerNorm(hidden_size)
        self.net = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(3 * hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)  # ty: ignore[invalid-argument-type]
        nn.init.zeros_(self.net[-1].bias)  # ty: ignore[invalid-argument-type]
        self.prior = nn.Parameter(torch.tensor(1.0))

    def forward(
        self, final: torch.Tensor, opts: torch.Tensor, mask: torch.Tensor, letters: torch.Tensor
    ) -> torch.Tensor:
        f = self.norm_f(final.float()).unsqueeze(1).expand(-1, opts.shape[1], -1)
        o = self.norm_o(opts.float())
        s = self.net(torch.cat([f, o, f * o], dim=-1)).squeeze(-1)
        prior = F.log_softmax(letters.float().masked_fill(~mask, -1e4), dim=-1)
        return (s + self.prior * prior).masked_fill(~mask, -1e4)


def soft_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(logits.float(), dim=-1)).sum(-1).mean()


def head_logits(head: SpanHead, feats: Features, bs: int = 512) -> torch.Tensor:
    out = []
    head.eval()
    with torch.no_grad():
        for i in range(0, len(feats), bs):
            sl = feats.take(torch.arange(i, min(i + bs, len(feats)), device=feats.gold.device))
            out.append(head(sl.final, sl.opts, sl.mask, sl.letters))
    return torch.cat(out)


@dataclass
class HeadFit:
    lr: float
    wd: float
    best_step: int
    val_nll: float
    history: list[dict[str, float]] = field(default_factory=list)


def fit_head(
    train: Features,
    val: Features,
    *,
    lr: float,
    wd: float,
    steps: int = 1500,
    bs: int = 256,
    seed: int = 0,
    eval_every: int = 50,
    patience: int = 6,
) -> tuple[SpanHead, HeadFit]:
    """AdamW, warmup + cosine, early stop on validation soft log loss (best state kept)."""
    torch.manual_seed(seed)
    dev = train.gold.device
    head = SpanHead(train.final.shape[-1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    warm = 50
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))
    )
    g = torch.Generator(device="cpu").manual_seed(seed)
    best = (float("inf"), 0, {n: p.detach().clone() for n, p in head.state_dict().items()})
    fit = HeadFit(lr, wd, 0, float("inf"))
    bad = 0
    for step in range(1, steps + 1):
        head.train()
        idx = torch.randint(0, len(train), (bs,), generator=g).to(dev)
        b = train.take(idx)
        loss = soft_ce(head(b.final, b.opts, b.mask, b.letters), b.target)
        opt.zero_grad()
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            vl = head_logits(head, val)
            v_nll = float(soft_ce(vl, val.target))
            v_acc = float((vl.argmax(-1) == val.gold).float().mean())
            fit.history.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "val_nll": v_nll,
                    "val_acc": v_acc,
                    "grad_norm": gn,
                    "lr": sched.get_last_lr()[0],
                }
            )
            if v_nll < best[0] - 1e-4:
                best, bad = (v_nll, step, {n: p.detach().clone() for n, p in head.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    head.load_state_dict(best[2])
    fit.val_nll, fit.best_step = best[0], best[1]
    return head.eval(), fit


def sweep_head(
    train: Features,
    val: Features,
    *,
    grid: Iterable[tuple[float, float]] = ((3e-4, 0.01), (1e-3, 0.01), (1e-3, 0.1), (3e-3, 0.1)),
) -> tuple[SpanHead, HeadFit, list[HeadFit]]:
    fits = [fit_head(train, val, lr=lr, wd=wd) for lr, wd in grid]
    best = min(range(len(fits)), key=lambda i: fits[i][1].val_nll)
    return fits[best][0], fits[best][1], [f for _, f in fits]


def fit_temperature(letters: torch.Tensor, target: torch.Tensor) -> float:
    """One temperature for the bare letter logits, by validation soft log loss (grid + refine)."""
    best_t, best = 1.0, float("inf")
    for t in np.exp(np.linspace(math.log(0.05), math.log(20.0), 61)):
        v = float(soft_ce(letters / float(t), target))
        if v < best:
            best_t, best = float(t), v
    return best_t


# --------------------------------------------------------------------------------------------------
# Metrics and predictions
# --------------------------------------------------------------------------------------------------


def probs_rows(items: Sequence[Item], probs: torch.Tensor) -> list[dict[str, Any]]:
    """`loopwork data score` prediction rows."""
    out = []
    p = probs.detach().float().cpu().numpy()
    for i, it in enumerate(items):
        if it.noul:
            out.append({"id": it.id, "q": it.q, "p": float(p[i, 0])})
        else:
            out.append({"id": it.id, "q": it.q, "probs": {k: float(p[i, j]) for j, k in enumerate(it.keys)}})
    return out


def summarize(items: Sequence[Item], probs: torch.Tensor) -> dict[str, dict[str, float]]:
    """Accuracy, multiclass Brier, log loss, top-prob ECE, and RLCR confidence reward, per set/family."""
    p = probs.detach().float().cpu()
    groups: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        groups[f"{it.set}"].append(i)
        groups[f"{it.set}/{it.family}"].append(i)
    out: dict[str, dict[str, float]] = {}
    for g, idx in groups.items():
        ix = torch.tensor(idx)
        pi = p[ix]
        gold = torch.tensor([items[i].gold for i in idx])
        onehot = F.one_hot(gold, pi.shape[1]).float()
        top, pred = pi.max(-1)
        hit = (pred == gold).float()
        brier = ((pi - onehot) ** 2).sum(-1)
        nll = -torch.log(pi.gather(1, gold[:, None]).squeeze(1).clamp_min(1e-6))
        bins = torch.clamp((top * 10).long(), max=9)
        ece = sum(
            float((bins == b).float().mean()) * abs(float(top[bins == b].mean() - hit[bins == b].mean()))
            for b in range(10)
            if (bins == b).any()
        )
        out[g] = {
            "n": float(len(idx)),
            "acc": float(hit.mean()),
            "brier": float(brier.mean()),
            "nll": float(nll.mean()),
            "ece": float(ece),
            "conf_reward": float((hit - (top - hit) ** 2).mean()),
        }
    return out


# --------------------------------------------------------------------------------------------------
# WikiText perplexity (forgetting check)
# --------------------------------------------------------------------------------------------------


@torch.no_grad()
def wikitext_nll(model: Any, tok: Any, k: int, *, n_chunks: int = 24, chunk: int = 1024) -> float:
    from datasets import load_dataset

    from loopwork.elastic.sampler import loop_passes

    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    text = "".join(ds["text"][:4000])
    ids = tok(text, add_special_tokens=False)["input_ids"][: n_chunks * chunk]
    dev = next(model.parameters()).device
    b = _base(model)
    total, count = 0.0, 0
    with loop_passes(b, k):
        for i in range(0, len(ids) - chunk + 1, chunk):
            x = torch.tensor([ids[i : i + chunk]], device=dev)
            h = trunk(model)(input_ids=x).last_hidden_state[0, :-1]
            logits = b.lm_head(h).float()
            cap = getattr(b, "logit_softcap", None)
            logits = cap(logits) if cap is not None else logits
            total += float(F.cross_entropy(logits, x[0, 1:], reduction="sum"))
            count += chunk - 1
            del h, logits
    return total / max(1, count)


# --------------------------------------------------------------------------------------------------
# End-to-end training (LoRA or unfrozen looped-core attention) with the head
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class E2EConfig:
    mode: str  # "lora" | "unfreeze"
    lr_backbone: float
    lr_head: float = 1e-3
    lora_r: int = 16
    lora_alpha: int = 32
    micro_tokens: int = 4096  # token budget per micro-batch
    accum: int = 8  # micro-batches per optimizer step
    epochs: float = 1.0
    warmup: int = 20
    backbone_delay: int = 20  # head-only steps before the backbone starts moving
    lm_weight: float = 0.5
    eval_every: int = 40
    val_n: int = 160
    patience: int = 3  # evals without improvement before the learning rate is halved
    max_halvings: int = 3
    weight_decay: float = 0.0
    seed: int = 0


def prepare_backbone(model: Any, cfg: E2EConfig) -> tuple[Any, list[nn.Parameter], int]:
    """Freeze everything, then open LoRA adapters or the looped core's attention + norms."""
    for p in model.parameters():
        p.requires_grad_(False)
    if cfg.mode == "lora":
        from peft import LoraConfig, get_peft_model  # ty: ignore[import-not-found]  # Halo image only

        lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGETS)
        model = get_peft_model(model, lcfg)
        params = [p for n, p in model.named_parameters() if "lora_" in n]
    elif cfg.mode == "unfreeze":
        t = trunk(model)
        tc = t.config
        lo, hi = int(tc.loop_layer_index_start), int(tc.loop_layer_index_end)
        params = []
        for i in range(lo, hi):
            for n, p in t.layers[i].named_parameters():
                if "self_attn" in n or "norm" in n:
                    params.append(p)
    else:
        raise ValueError(cfg.mode)
    for p in params:
        p.requires_grad_(True)
    n = sum(p.numel() for p in params)
    _base(model).config.use_cache = False
    _base(model).gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model, params, n


def _micro_batches(encs: Sequence[Encoded], token_budget: int, rng: random.Random) -> list[list[int]]:
    """Length-bucketed micro-batches, shuffled."""
    bs = _batches([len(e.ids) for e in encs], token_budget)
    rng.shuffle(bs)
    return bs


def train_e2e(
    model: Any,
    *,
    tk: Tok,
    head: SpanHead,
    train: Sequence[Item],
    val: Sequence[Item],
    cfg: E2EConfig,
    params: list[nn.Parameter],
    log: Any,
) -> dict[str, Any]:
    """Elastic-k end-to-end training; returns the training record. `log(step, **metrics)` streams metrics."""
    from loopwork.elastic.sampler import loop_passes

    dev = next(model.parameters()).device
    rng = random.Random(cfg.seed)
    torch.manual_seed(cfg.seed)
    encs = [tk.encode(it) for it in train]
    val_items = random.Random(1).sample(list(val), min(cfg.val_n, len(val)))
    order: list[list[int]] = []
    while len(order) < cfg.epochs * len(_batches([len(e.ids) for e in encs], cfg.micro_tokens)):
        order += _micro_batches(encs, cfg.micro_tokens, rng)
    n_micro = int(cfg.epochs * len(_batches([len(e.ids) for e in encs], cfg.micro_tokens)))
    order = order[:n_micro]
    total_steps = max(1, n_micro // cfg.accum)
    # bf16 weights get fp32 master copies, so updates far below bf16 resolution still accumulate
    masters = [p if p.dtype == torch.float32 else p.detach().float().clone().requires_grad_(True) for p in params]
    groups = [
        {"params": list(head.parameters()), "lr": cfg.lr_head, "weight_decay": 0.01, "name": "head"},
        {"params": masters, "lr": cfg.lr_backbone, "weight_decay": cfg.weight_decay, "name": "backbone"},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)
    base_lrs = [cfg.lr_head, cfg.lr_backbone]
    scale = 1.0  # plateau halving

    def lr_at(step: int, gi: int) -> float:
        s = step - (cfg.backbone_delay if gi == 1 else 0)
        if s < 0:
            return 0.0
        warm = min(1.0, (s + 1) / cfg.warmup)
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, step / total_steps)))
        return base_lrs[gi] * warm * cos * scale

    def snapshot() -> dict[str, torch.Tensor]:
        return {
            **{f"head.{n}": p.detach().float().cpu().clone() for n, p in head.state_dict().items()},
            **{f"bb.{i}": m.detach().float().cpu().clone() for i, m in enumerate(masters)},
        }

    def restore(s: dict[str, torch.Tensor]) -> None:
        head.load_state_dict({n[5:]: v for n, v in s.items() if n.startswith("head.")})
        with torch.no_grad():
            for i, (p, m) in enumerate(zip(params, masters, strict=True)):
                m.copy_(s[f"bb.{i}"])
                if m is not p:
                    p.copy_(m.to(p.dtype))

    def evaluate() -> dict[str, float]:
        model.eval()
        head.eval()
        out: dict[str, float] = {}
        for k in (1, 4):
            f = extract(model, tk, val_items, k, token_budget=16384).to(dev)
            hl = head_logits(head, f)
            out[f"val/head_nll@k{k}"] = float(soft_ce(hl, f.target))
            out[f"val/head_acc@k{k}"] = float((hl.argmax(-1) == f.gold).float().mean())
            out[f"val/lm_nll@k{k}"] = float(soft_ce(f.letters, f.target))
            out[f"val/lm_acc@k{k}"] = float((f.letters.argmax(-1) == f.gold).float().mean())
        out["val/head_nll"] = 0.5 * (out["val/head_nll@k1"] + out["val/head_nll@k4"])
        model.train()
        head.train()
        return out

    record: dict[str, Any] = {"total_steps": total_steps, "n_micro": n_micro, "evals": []}
    v0 = evaluate()
    log(0, **v0)
    record["evals"].append({"step": 0, **v0})
    best = (v0["val/head_nll"], 0, snapshot())
    bad, halvings = 0, 0
    model.train()
    head.train()
    t0 = time.time()
    acc_loss = acc_head = acc_lm = 0.0
    tokens = 0
    step = 0
    for mi, idx in enumerate(order):
        k = rng.choice(KS)
        batch = [encs[i] for i in idx]
        items = [train[i] for i in idx]
        with loop_passes(_base(model), k):
            f, o, m, lg = forward_batch(model, tk, batch, dev)
        tgt, _ = targets(items, o.shape[1])
        tgt = tgt.to(dev)
        hl = head(f, o, m, lg)
        l_head = soft_ce(hl, tgt)
        l_lm = soft_ce(lg, tgt)
        loss = (l_head + cfg.lm_weight * l_lm) / cfg.accum
        loss.backward()
        acc_loss += float(loss) * cfg.accum
        acc_head += float(l_head)
        acc_lm += float(l_lm)
        tokens += sum(len(e.ids) for e in batch)
        if (mi + 1) % cfg.accum:
            continue
        for gi, g in enumerate(opt.param_groups):
            g["lr"] = lr_at(step, gi)
        for p, m in zip(params, masters, strict=True):
            if m is not p:
                m.grad = None if p.grad is None else p.grad.float()
                p.grad = None
        gn_bb = float(torch.nn.utils.clip_grad_norm_(masters, 1.0))
        gn_head = float(torch.nn.utils.clip_grad_norm_(list(head.parameters()), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for p, m in zip(params, masters, strict=True):
                if m is not p:
                    p.copy_(m.to(p.dtype))
        step += 1
        rec = {
            "train/loss": acc_loss / cfg.accum,
            "train/head_ce": acc_head / cfg.accum,
            "train/lm_ce": acc_lm / cfg.accum,
            "train/grad_norm_backbone": gn_bb,
            "train/grad_norm_head": gn_head,
            "train/lr_backbone": opt.param_groups[1]["lr"],
            "train/lr_head": opt.param_groups[0]["lr"],
            "train/prior_weight": float(head.prior),
            "train/tokens_per_s": tokens / max(1e-6, time.time() - t0),
            "train/progress": step / total_steps,
        }
        acc_loss = acc_head = acc_lm = 0.0
        if not all(math.isfinite(v) for v in rec.values()):
            restore(best[2])
            scale *= 0.5
            halvings += 1
            rec["event/nonfinite_restore"] = 1.0
        if step % cfg.eval_every == 0 or step == total_steps:
            v = evaluate()
            rec.update(v)
            record["evals"].append({"step": step, **v})
            if v["val/head_nll"] < best[0] - 1e-4:
                best, bad = (v["val/head_nll"], step, snapshot()), 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    if halvings >= cfg.max_halvings:
                        log(step, **rec, **{"event/early_stop": 1.0})
                        break
                    restore(best[2])  # go back to the best state and continue at half the rate
                    scale *= 0.5
                    halvings += 1
                    bad = 0
                    rec["event/lr_halved"] = scale
        log(step, **rec)
    restore(best[2])
    record |= {"best_step": best[1], "best_val_head_nll": best[0], "halvings": halvings, "seconds": time.time() - t0}
    model.eval()
    head.eval()
    return record


# --------------------------------------------------------------------------------------------------
# The job
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StudyConfig:
    arm: str  # base | e2lora | lora | unfreeze
    data_dir: str
    ks: tuple[int, ...] = KS
    n_train: int | None = None  # cap on training items (None = all)
    n_eval: int | None = None  # cap per eval set
    head_steps: int = 1500
    lr_backbone: float | None = None
    epochs: float = 1.0
    adapter: str = "/mnt/halo/checkpoints/e2-mini-elastic-lora/checkpoint-300"
    wikitext_chunks: int = 24
    micro_tokens: int = 4096
    accum: int = 8
    eval_every: int = 20
    smoke: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> StudyConfig:
        d = json.loads(s)
        d["ks"] = tuple(d["ks"])
        return cls(**d)


def _load_adapter(model: Any, path: str) -> tuple[Any, int]:
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict  # ty: ignore[import-not-found]
    from safetensors.torch import load_file

    acfg = json.loads((Path(path) / "adapter_config.json").read_text())
    lcfg = LoraConfig(
        r=int(acfg["r"]),
        lora_alpha=int(acfg["lora_alpha"]),
        lora_dropout=0.0,
        target_modules=acfg["target_modules"],
    )
    model = get_peft_model(model, lcfg)
    state = load_file(str(Path(path) / "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, state)
    unexpected = list(getattr(res, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError(f"adapter keys not in model: {unexpected[:5]} ({len(unexpected)} total)")
    return model.eval(), len(state)


def run_study(runs_dir: Path, cfg: StudyConfig, *, loader: Any = None) -> str:
    """One arm of E9. Writes metrics live and predictions/summaries under `runs/<run_id>/`."""
    from loopwork.hosts import detect_host
    from loopwork.schema import RunMeta, RunWriter, new_run_id

    if loader is None:
        from loopwork.models import load_mini

        loader = load_mini
    t0 = time.time()
    data = Path(cfg.data_dir)
    train = load_items(data, "train", cfg.n_train)
    val = load_items(data, "val", 64 if cfg.smoke else 600)
    evals = {s: load_items(data, s, cfg.n_eval) for s in EVAL_SETS}
    meta = RunMeta(
        new_run_id(
            f"e9-decision-{cfg.arm}"
            + (f"-lr{cfg.lr_backbone:g}" if cfg.lr_backbone else "")
            + ("-smoke" if cfg.smoke else "")
        ),
        "E9",
        "train" if cfg.arm in ("lora", "unfreeze") else "eval",
        detect_host(),
        config={**asdict(cfg), "n": {"train": len(train), "val": len(val), **{s: len(v) for s, v in evals.items()}}},
        tags=["e9", "decision-mix", cfg.arm],
        notes="Decision mix at loop depth k: bare letters vs CLM span head; frozen vs E2 LoRA vs LoRA vs unfrozen core.",
    )
    with RunWriter(runs_dir, meta) as w:
        model, tok = loader()
        tk = Tok.make(tok)
        dev = next(model.parameters()).device
        summary: dict[str, Any] = {"arm": cfg.arm, "load_s": round(time.time() - t0)}
        preds_dir = w.dir / "preds"
        preds_dir.mkdir(exist_ok=True)

        def dump(name: str, items: Sequence[Item], probs: torch.Tensor) -> dict[str, dict[str, float]]:
            (preds_dir / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in probs_rows(items, probs)))
            return summarize(items, probs)

        if cfg.arm == "e2lora":
            model, n_ad = _load_adapter(model, cfg.adapter)
            summary["adapter_tensors"] = n_ad

        if cfg.arm in ("base", "e2lora"):
            feats: dict[int, dict[str, Features]] = {}
            for k in cfg.ks:
                tk0 = time.time()
                feats[k] = {
                    "train": extract(model, tk, train, k),
                    "val": extract(model, tk, val, k),
                    **{s: extract(model, tk, v, k) for s, v in evals.items()},
                }
                w.log(k, **{"extract/seconds": time.time() - tk0, "extract/k": float(k)})
                print(f"[e9] {cfg.arm} k={k} features in {time.time() - tk0:.0f}s", flush=True)
            results: dict[str, Any] = {}
            elastic_train = Features(
                *(
                    _cat_pad([getattr(feats[k]["train"], f) for k in cfg.ks], f)
                    for f in ("final", "opts", "mask", "letters", "target", "gold")
                )
            ).to(dev)
            elastic_val = Features(
                *(
                    _cat_pad([getattr(feats[k]["val"], f) for k in cfg.ks], f)
                    for f in ("final", "opts", "mask", "letters", "target", "gold")
                )
            ).to(dev)
            e_head, e_fit, e_fits = sweep_head(elastic_train, elastic_val)
            results["elastic_head_fit"] = asdict(e_fit)
            results["elastic_head_sweep"] = [{k: v for k, v in asdict(f).items() if k != "history"} for f in e_fits]
            for f in e_fits:
                for h in f.history:
                    w.log(
                        int(h["step"]),
                        **{f"head_sweep/lr{f.lr:g}_wd{f.wd:g}/{m}": v for m, v in h.items() if m != "step"},
                    )
            torch.save(
                {"state_dict": e_head.state_dict(), "cfg": e_head.cfg},
                _ckpt_dir(runs_dir, meta.run_id) / "elastic_head.pt",
            )
            for k in cfg.ks:
                kv = feats[k]["val"]
                temp = fit_temperature(kv.letters, kv.target)
                tr, va = feats[k]["train"].to(dev), kv.to(dev)
                k_head, k_fit, _ = sweep_head(tr, va, grid=((e_fit.lr, e_fit.wd),))
                results[f"k{k}"] = {
                    "temperature": temp,
                    "head_fit": {kk: v for kk, v in asdict(k_fit).items() if kk != "history"},
                }
                for s, items in evals.items():
                    fe = feats[k][s]
                    res_s = {
                        "bare": dump(f"{s}.bare.k{k}", items, F.softmax(fe.letters, -1)),
                        "bare_t": dump(f"{s}.bare_t.k{k}", items, F.softmax(fe.letters / temp, -1)),
                        "head_k": dump(f"{s}.head_k.k{k}", items, F.softmax(head_logits(k_head, fe.to(dev)), -1)),
                        "head_elastic": dump(
                            f"{s}.head_elastic.k{k}", items, F.softmax(head_logits(e_head, fe.to(dev)), -1)
                        ),
                    }
                    results[f"k{k}"][s] = res_s
                results[f"k{k}"]["wikitext_nll"] = wikitext_nll(model, tok, k, n_chunks=cfg.wikitext_chunks)
                print(f"[e9] {cfg.arm} k={k} {json.dumps(_brief(results[f'k{k}']))}", flush=True)
                w.log(k, **_flat(f"eval@k{k}", _brief(results[f"k{k}"])))
            summary["results"] = results
        else:
            lr_bb = cfg.lr_backbone if cfg.lr_backbone is not None else (2e-4 if cfg.arm == "lora" else 2e-5)
            e2e = E2EConfig(
                mode=cfg.arm,
                lr_backbone=lr_bb,
                epochs=cfg.epochs,
                micro_tokens=cfg.micro_tokens,
                accum=cfg.accum,
                eval_every=2 if cfg.smoke else cfg.eval_every,
                val_n=16 if cfg.smoke else 160,
            )
            pre_wiki = {k: wikitext_nll(model, tok, k, n_chunks=cfg.wikitext_chunks) for k in cfg.ks}
            summary["wikitext_nll_before"] = pre_wiki
            model, params, n_params = prepare_backbone(model, e2e)
            summary["trainable_backbone_params"] = n_params
            print(f"[e9] {cfg.arm}: {n_params / 1e6:.1f}M trainable backbone params, lr {lr_bb:g}", flush=True)
            head = SpanHead(int(_base(model).lm_head.weight.shape[1])).to(dev)
            rec = train_e2e(model, tk=tk, head=head, train=train, val=val, cfg=e2e, params=params, log=w.log)
            summary["train"] = rec
            summary["e2e_config"] = asdict(e2e)
            torch.save(
                {"head": head.state_dict(), "head_cfg": head.cfg, "backbone": [p.detach().cpu() for p in params]},
                _ckpt_dir(runs_dir, meta.run_id) / "e2e.pt",
            )
            results = {}
            for k in cfg.ks:
                res_k: dict[str, Any] = {}
                for s, items in evals.items():
                    fe = extract(model, tk, items, k).to(dev)
                    res_k[s] = {
                        "bare": dump(f"{s}.bare.k{k}", items, F.softmax(fe.letters, -1)),
                        "head_elastic": dump(f"{s}.head_elastic.k{k}", items, F.softmax(head_logits(head, fe), -1)),
                    }
                res_k["wikitext_nll"] = wikitext_nll(model, tok, k, n_chunks=cfg.wikitext_chunks)
                results[f"k{k}"] = res_k
                print(f"[e9] {cfg.arm} k={k} {json.dumps(_brief(res_k))}", flush=True)
                w.log(10_000 + k, **_flat(f"eval@k{k}", _brief(res_k)))
            summary["results"] = results
        summary["elapsed_s"] = round(time.time() - t0)
        w.artifact("evals/e9_summary.json", summary)
    return meta.run_id


def _ckpt_dir(runs_dir: Path, run_id: str) -> Path:
    """Weights go next to the runs dir (the volume's checkpoints/), not into the synced run dir."""
    d = runs_dir.parent / "checkpoints" / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cat_pad(ts: list[torch.Tensor], name: str) -> torch.Tensor:
    """Concatenate per-k feature tensors whose option dimension may differ."""
    if name in ("final", "gold"):
        return torch.cat(ts)
    c = max(t.shape[1] for t in ts)
    fill = {"mask": False, "letters": -1e4, "target": 0.0, "opts": 0.0}[name]
    out = []
    for t in ts:
        pad_shape = (t.shape[0], c - t.shape[1], *t.shape[2:])
        out.append(torch.cat([t, torch.full(pad_shape, fill, dtype=t.dtype)], dim=1) if t.shape[1] < c else t)
    return torch.cat(out)


def _brief(res: dict[str, Any]) -> dict[str, Any]:
    """Set-level acc/brier per scorer, for logs."""
    out: dict[str, Any] = {}
    for s, scorers in res.items():
        if not isinstance(scorers, dict) or s not in EVAL_SETS:
            if s == "wikitext_nll":
                out[s] = round(float(scorers), 4)
            continue
        for sc, groups in scorers.items():
            g = groups.get(s, {})
            out[f"{s}/{sc}"] = {
                "acc": round(g.get("acc", float("nan")), 4),
                "brier": round(g.get("brier", float("nan")), 4),
            }
    return out


def _flat(prefix: str, d: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                out[f"{prefix}/{k}/{kk}"] = float(vv)
        else:
            out[f"{prefix}/{k}"] = float(v)
    return out


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    for line in path.read_text().splitlines():
        if line:
            yield json.loads(line)


# --------------------------------------------------------------------------------------------------
# Scoring saved E9 models on another item set (e.g. the user's own repositories)
# --------------------------------------------------------------------------------------------------

CKPT_ROOT = "/mnt/halo/checkpoints"


@dataclass(frozen=True, slots=True)
class CheckpointEval:
    backbone: str  # base | e2lora | lora | unfreeze
    source_run: str  # the E9 run whose weights are loaded
    data_dir: str
    sets: tuple[str, ...] = ("local",)
    ks: tuple[int, ...] = KS
    label: str = "local"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, s: str) -> CheckpointEval:
        d = json.loads(s)
        return cls(
            backbone=d["backbone"],
            source_run=d["source_run"],
            data_dir=d["data_dir"],
            sets=tuple(d["sets"]),
            ks=tuple(d["ks"]),
            label=d["label"],
        )


def run_checkpoint_eval(runs_dir: Path, cfg: CheckpointEval, *, loader: Any = None) -> str:
    """Load an E9 backbone + head from the volume and score `cfg.sets` at every k (no training)."""
    from loopwork.hosts import detect_host
    from loopwork.schema import RunMeta, RunWriter, new_run_id

    if loader is None:
        from loopwork.models import load_mini

        loader = load_mini
    t0 = time.time()
    data = Path(cfg.data_dir)
    sets = {s: load_items(data, s) for s in cfg.sets}
    meta = RunMeta(
        new_run_id(f"e9-{cfg.label}-{cfg.backbone}"),
        "E9",
        "eval",
        detect_host(),
        config={**asdict(cfg), "n": {s: len(v) for s, v in sets.items()}},
        tags=["e9", "checkpoint-eval", cfg.label, cfg.backbone],
        notes=f"E9 {cfg.backbone} weights from {cfg.source_run}, scored on {', '.join(cfg.sets)}.",
    )
    with RunWriter(runs_dir, meta) as w:
        model, tok = loader()
        tk = Tok.make(tok)
        dev = next(model.parameters()).device
        ck = Path(CKPT_ROOT) / cfg.source_run
        h = int(_base(model).lm_head.weight.shape[1])
        head = SpanHead(h).to(dev)
        if cfg.backbone in ("base", "e2lora"):
            if cfg.backbone == "e2lora":
                model, _ = _load_adapter(model, StudyConfig(arm="e2lora", data_dir="").adapter)
            head.load_state_dict(torch.load(ck / "elastic_head.pt", map_location=dev)["state_dict"])
        else:
            state = torch.load(ck / "e2e.pt", map_location="cpu")
            model, params, _ = prepare_backbone(model, E2EConfig(mode=cfg.backbone, lr_backbone=0.0))
            if len(params) != len(state["backbone"]):
                raise RuntimeError(f"{len(params)} trainable tensors vs {len(state['backbone'])} saved")
            with torch.no_grad():
                for p, v in zip(params, state["backbone"], strict=True):
                    p.copy_(v.to(p.dtype))
            head.load_state_dict(state["head"])
            model.eval()
        head.eval()
        preds_dir = w.dir / "preds"
        preds_dir.mkdir(exist_ok=True)
        results: dict[str, Any] = {}
        for k in cfg.ks:
            res_k: dict[str, Any] = {}
            for s, items in sets.items():
                fe = extract(model, tk, items, k).to(dev)
                scored = {"bare": F.softmax(fe.letters, -1), "head": F.softmax(head_logits(head, fe), -1)}
                res_k[s] = {}
                for sc, probs in scored.items():
                    rows = probs_rows(items, probs)
                    (preds_dir / f"{s}.{sc}.k{k}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                    res_k[s][sc] = summarize(items, probs)
            results[f"k{k}"] = res_k
            brief = {f"{s}/{sc}": round(g[s]["acc"], 4) for s, v in res_k.items() for sc, g in v.items()}
            print(f"[e9-eval] {cfg.backbone} k={k} {json.dumps(brief)}", flush=True)
            w.log(k, **{f"acc@k{k}/{n}": a for n, a in brief.items()})
        w.artifact(
            "evals/e9_checkpoint_eval.json",
            {"config": asdict(cfg), "results": results, "elapsed_s": round(time.time() - t0)},
        )
    return meta.run_id
