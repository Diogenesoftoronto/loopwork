"""E4 on the real backbone: a contrastive decision head (CLM) on frozen Inkling-2-Mini, versus bare Inkling.

For each loop count k in {1..4} (`loop_passes`), Inkling encodes every situation and action text once
(last-token hidden state). Three scorers then pick one of the 4 options in each E6 / E7 scenario:

  * `bare-logprob`  bare Inkling as a generator: mean token log-prob of each option after the prompt;
  * `bare-cosine`   bare Inkling as an encoder: cosine between raw situation and option embeddings;
  * `clm`           Inkling + a ContrastiveDecisionHead trained with InfoNCE on `DECISION_TRAIN_CASES`
                    (28 hand-written cases whose wording is disjoint from the benchmark strings).

A dead-fish control trains the same head on shuffled gold labels. The trained heads (a few MB each)
are the checkpoint; the backbone is never updated.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from loopwork.clm.heads import ContrastiveDecisionHead, DualEncoderConfig, pool_hidden
from loopwork.elastic.sampler import loop_passes
from loopwork.hosts import detect_host
from loopwork.schema import EvalRow, RunMeta, RunWriter, new_run_id
from loopwork.stats import bootstrap_ci

KS: tuple[int, ...] = (1, 2, 3, 4)
SEEDS: tuple[int, ...] = (0, 1, 2)


@dataclass(slots=True, frozen=True)
class ChoiceItem:
    """One 4-way decision: a situation, its option texts, and the index of the correct option."""

    id: str
    suite: str  # "train" | "e6" | "e7"
    prompt: str
    options: tuple[str, ...]
    gold: int


def train_items() -> list[ChoiceItem]:
    from loopwork.arena.providers import DECISION_TRAIN_CASES

    return [
        ChoiceItem(f"train-{i}", "train", state, tuple(opts), 0)
        for i, (state, opts, _multihop) in enumerate(DECISION_TRAIN_CASES)
    ]


def benchmark_items() -> list[ChoiceItem]:
    """E6 (24) and E7 (16) scenarios as 4-way choices, criteria keys in their benchmark order."""
    from loopwork.arena.benchmark import SCENARIOS
    from loopwork.arena.ood_itch import OOD_SCENARIOS

    out: list[ChoiceItem] = []
    for suite, scs in (("e6", SCENARIOS), ("e7", OOD_SCENARIOS)):
        for sc in scs:
            keys = list(sc.criteria)
            out.append(
                ChoiceItem(
                    sc.id,
                    suite,
                    f"{sc.instructions}\nSituation: {sc.state}",
                    tuple(f"{k}: {sc.criteria[k] or k}" for k in keys),
                    keys.index(sc.gold_choice),
                )
            )
    return out


# --------------------------------------------------------------------------------------------------
# Backbone access (any HF causal / image-text-to-text model with `loop_num_passes` in its config)
# --------------------------------------------------------------------------------------------------


def _device(model: Any) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def encode(model: Any, tok: Any, texts: Sequence[str], k: int, *, batch: int = 16) -> torch.Tensor:
    """Last-token final hidden state `[N, H]` (fp32, CPU) at `k` loop passes."""
    out: list[torch.Tensor] = []
    with loop_passes(model, k):
        for i in range(0, len(texts), batch):
            enc = tok(list(texts[i : i + batch]), return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {n: t.to(_device(model)) for n, t in enc.items()}
            hidden = model(**enc, output_hidden_states=True).hidden_states[-1]
            out.append(pool_hidden(hidden.float(), enc["attention_mask"], mode="last").cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def option_logprob(model: Any, tok: Any, prompt: str, options: Sequence[str], k: int) -> list[float]:
    """Mean log-prob of each option's tokens after `prompt + "\\nBest action:"` at `k` passes."""
    head = f"{prompt}\nBest action:"
    n_head = len(tok(head)["input_ids"])
    enc = tok([f"{head} {o}" for o in options], return_tensors="pt", padding=True)
    enc = {n: t.to(_device(model)) for n, t in enc.items()}
    with loop_passes(model, k):
        logits = model(**enc).logits.float()
    logp = F.log_softmax(logits[:, :-1], dim=-1)
    ids = enc["input_ids"][:, 1:]
    tok_lp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    mask = enc["attention_mask"][:, 1:].clone()
    mask[:, : max(0, n_head - 1)] = 0  # score only the option's own tokens
    return (tok_lp * mask).sum(-1).div(mask.sum(-1).clamp(min=1)).cpu().tolist()


# --------------------------------------------------------------------------------------------------
# Heads
# --------------------------------------------------------------------------------------------------


def item_logits(head: ContrastiveDecisionHead, state_emb: torch.Tensor, option_emb: torch.Tensor) -> torch.Tensor:
    """Scaled cosine `[N, C]` between each situation and its own C options (`[N,H]`, `[N,C,H]`)."""
    n, c, h = option_emb.shape
    s = head.project_state(state_emb)
    a = head.project_action(option_emb.reshape(n * c, h)).view(n, c, -1)
    return head.logit_scale * torch.einsum("ne,nce->nc", s, a)


def train_head(
    state_emb: torch.Tensor,
    option_emb: torch.Tensor,
    gold: torch.Tensor,
    *,
    seed: int,
    steps: int = 300,
    embed_dim: int = 256,
    mlp_hidden: int = 1024,
    val_suites: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    log_every: int = 10,
    history: list[dict[str, float]] | None = None,
) -> ContrastiveDecisionHead:
    """InfoNCE over each case's 4 options. `state_emb [N,H]`, `option_emb [N,4,H]`, `gold [N]`.

    When `history` is provided, records step-by-step training loss/acc, gradient norm, learning rate,
    logit scale, and held-out validation loss/acc across `val_suites` every `log_every` steps.
    """
    torch.manual_seed(seed)
    h = option_emb.shape[-1]
    head = ContrastiveDecisionHead(DualEncoderConfig(hidden_size=h, embed_dim=embed_dim, mlp_hidden=mlp_hidden))
    lr = 1e-3
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    head.train()
    for step in range(1, steps + 1):
        opt.zero_grad()
        logits = item_logits(head, state_emb, option_emb)
        loss = F.cross_entropy(logits, gold)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=float("inf")).item())
        opt.step()
        if history is not None and (step == 1 or step % log_every == 0 or step == steps):
            rec: dict[str, float] = {
                "step": float(step),
                "train/loss": float(loss.item()),
                "train/acc": float((logits.argmax(-1) == gold).float().mean().item()),
                "train/grad_norm": grad_norm,
                "train/lr": lr,
                "train/logit_scale": float(head.logit_scale.item()),
            }
            if val_suites:
                head.eval()
                with torch.no_grad():
                    v_losses: list[float] = []
                    v_accs: list[float] = []
                    for sname, (vs, vo, vg) in val_suites.items():
                        vlogits = item_logits(head, vs, vo)
                        vloss = float(F.cross_entropy(vlogits, vg).item())
                        vacc = float((vlogits.argmax(-1) == vg).float().mean().item())
                        rec[f"val/{sname}_loss"] = vloss
                        rec[f"val/{sname}_acc"] = vacc
                        v_losses.append(vloss)
                        v_accs.append(vacc)
                    rec["val/loss"] = float(np.mean(v_losses))
                    rec["val/acc"] = float(np.mean(v_accs))
                head.train()
            history.append(rec)
    return head.eval()


@torch.no_grad()
def head_predict(head: ContrastiveDecisionHead, state_emb: torch.Tensor, option_emb: torch.Tensor) -> np.ndarray:
    return item_logits(head, state_emb, option_emb).argmax(-1).numpy()


def cosine_predict(state_emb: torch.Tensor, option_emb: torch.Tensor) -> np.ndarray:
    return F.cosine_similarity(state_emb.unsqueeze(1), option_emb, dim=-1).argmax(-1).numpy()


# --------------------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------------------


def _acc_rows(task: str, correct: dict[str, np.ndarray], k: int, control: str | None = None) -> list[EvalRow]:
    rows = []
    for suite, hits in correct.items():
        ci = bootstrap_ci(hits.astype(float).tolist())
        rows.append(
            EvalRow(
                task=f"{suite}/{task}",
                metric="accuracy",
                value=ci.mean,
                ci_lo=ci.lo,
                ci_hi=ci.hi,
                n=int(hits.size),
                passes=k,
                control=control,
                chance=0.25,
            )
        )
    return rows


def run_inkling_clm(
    runs_dir: Path,
    *,
    loader: Callable[[], tuple[Any, Any]] | None = None,
    ks: Sequence[int] = KS,
    seeds: Sequence[int] = SEEDS,
    head_steps: int = 300,
    model_id: str = "thinkingmachines/Inkling-2-Mini",
) -> str:
    """Encode, train heads, score E6/E7 for every k; returns the run id. Heads land in `checkpoints/`."""
    if loader is None:
        from loopwork.models import load_mini

        def loader() -> tuple[Any, Any]:
            return load_mini(model_id)

    t0 = time.time()
    model, tok = loader()
    if getattr(tok, "pad_token", None) is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    train, bench = train_items(), benchmark_items()
    suites = {s: [it for it in bench if it.suite == s] for s in ("e6", "e7")}
    meta = RunMeta(
        new_run_id("e4-inkling-clm"),
        "E4",
        "train",
        detect_host(),
        config={
            "model": model_id,
            "ks": list(ks),
            "seeds": list(seeds),
            "head_steps": head_steps,
            "n_train": len(train),
        },
        tags=["clm", "inkling", "control:shuffled-labels"],
        notes="Contrastive decision head on frozen Inkling-2-Mini vs bare Inkling (log-prob and cosine) on E6/E7.",
    )
    detail: dict[str, Any] = {"per_k": {}}
    rows: list[EvalRow] = []
    with RunWriter(runs_dir, meta) as w:
        ckpt = w.dir / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        gold_tr = torch.tensor([it.gold for it in train])
        shuffled = torch.randint(0, 4, (len(train),), generator=torch.Generator().manual_seed(7))  # dead-fish labels
        for k in ks:
            tk = time.time()
            s_tr = encode(model, tok, [it.prompt for it in train], k)
            o_tr = encode(model, tok, [o for it in train for o in it.options], k).view(len(train), 4, -1)
            per_suite: dict[str, dict[str, np.ndarray]] = {
                "bare-logprob": {},
                "bare-cosine": {},
                "clm": {},
                "deadfish": {},
            }
            encoded_suites: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            for suite, items in suites.items():
                gold_t = torch.tensor([it.gold for it in items], dtype=torch.long)
                s_ev = encode(model, tok, [it.prompt for it in items], k)
                o_ev = encode(model, tok, [o for it in items for o in it.options], k).view(len(items), 4, -1)
                encoded_suites[suite] = (s_ev, o_ev, gold_t)
                gold = gold_t.numpy()
                lp = np.array([np.argmax(option_logprob(model, tok, it.prompt, it.options, k)) for it in items])
                per_suite["bare-logprob"][suite] = lp == gold
                per_suite["bare-cosine"][suite] = cosine_predict(s_ev, o_ev) == gold

            seed_histories: list[list[dict[str, float]]] = []
            heads_for_k: list[ContrastiveDecisionHead] = []
            for seed in seeds:
                hist: list[dict[str, float]] = []
                head = train_head(
                    s_tr,
                    o_tr,
                    gold_tr,
                    seed=seed,
                    steps=head_steps,
                    val_suites=encoded_suites,
                    history=hist,
                )
                heads_for_k.append(head)
                seed_histories.append(hist)
                torch.save(
                    {
                        "state_dict": head.state_dict(),
                        "config": dataclasses.asdict(head.cfg),
                        "k": k,
                        "seed": seed,
                    },
                    ckpt / f"clm_head_k{k}_s{seed}.pt",
                )
            df = train_head(s_tr, o_tr, shuffled, seed=0, steps=head_steps)
            for suite, (s_ev, o_ev, gold_t) in encoded_suites.items():
                gold = gold_t.numpy()
                per_suite["clm"][suite] = np.concatenate([head_predict(h, s_ev, o_ev) == gold for h in heads_for_k])
                per_suite["deadfish"][suite] = head_predict(df, s_ev, o_ev) == gold

            # Log seed-averaged step-by-step training + held-out validation curves tagged by @k{k}
            if seed_histories and seed_histories[0]:
                n_pts = len(seed_histories[0])
                metric_names = [m for m in seed_histories[0][0] if m != "step"]
                for idx in range(n_pts):
                    step_i = int(seed_histories[0][idx]["step"])
                    step_metrics = {
                        f"{m}@k{k}": float(np.mean([h[idx][m] for h in seed_histories])) for m in metric_names
                    }
                    w.log(step_i, **step_metrics)
            rows += _acc_rows("bare-logprob", per_suite["bare-logprob"], k)
            rows += _acc_rows("bare-cosine", per_suite["bare-cosine"], k)
            rows += _acc_rows("clm", per_suite["clm"], k)
            rows += _acc_rows("clm", per_suite["deadfish"], k, control="shuffled-labels")
            detail["per_k"][str(k)] = {
                scorer: {s: float(v.mean()) for s, v in d.items()} for scorer, d in per_suite.items()
            }
            detail["per_k"][str(k)]["seconds"] = round(time.time() - tk, 1)
            w.log(k, **{f"{sc}_{s}": float(v.mean()) for sc, d in per_suite.items() for s, v in d.items()})
            print(f"[e4-inkling] k={k} {json.dumps(detail['per_k'][str(k)])}", flush=True)
        w.eval("e4_inkling_clm", rows)
        detail["elapsed_s"] = round(time.time() - t0, 1)
        w.artifact("evals/inkling_clm_detail.json", detail)
    return meta.run_id
