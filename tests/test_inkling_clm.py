"""CPU test of the E4 Inkling CLM pipeline on a tiny fake looped model (no download, no GPU)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from loopwork.clm import inkling


class _Tok:
    """Byte-level tokenizer with the slice of the HF tokenizer API that `inkling` uses."""

    pad_token = None
    eos_token = "<eos>"
    padding_side = "left"

    def __call__(self, texts, return_tensors=None, padding=False, truncation=False, max_length=512):
        if isinstance(texts, str):
            return {"input_ids": [1, *(b % 250 + 2 for b in texts.encode())]}
        rows = [[1, *(b % 250 + 2 for b in t.encode())][:max_length] for t in texts]
        width = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
            mask[i, : len(r)] = 1
        return {"input_ids": ids, "attention_mask": mask}


class _LoopedLM(nn.Module):
    """Embedding + one shared block applied `loop_num_passes` times + LM head."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(loop_num_passes=3)
        self.emb = nn.Embedding(256, 32)
        self.block = nn.GRU(32, 32, batch_first=True)
        self.lm = nn.Linear(32, 256)

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        h = self.emb(input_ids)
        hs = [h]
        for _ in range(self.config.loop_num_passes):
            h = h + self.block(h)[0]
            hs.append(h)
        return SimpleNamespace(logits=self.lm(h), hidden_states=tuple(hs))


def test_items_cover_benchmarks_and_training_cases() -> None:
    bench = inkling.benchmark_items()
    assert sum(it.suite == "e6" for it in bench) == 24
    assert sum(it.suite == "e7" for it in bench) == 16
    assert sum(it.suite == "e8" for it in bench) == 16
    assert all(len(it.options) == 4 and 0 <= it.gold < 4 for it in bench)
    train = inkling.train_items()
    assert len(train) >= 28
    # Training wording must not reuse any benchmark option verbatim.
    bench_opts = {o for it in bench for o in it.options}
    assert not bench_opts & {o for it in train for o in it.options}


def test_encode_depends_on_loop_count() -> None:
    torch.manual_seed(0)
    model, tok = _LoopedLM().eval(), _Tok()
    tok.pad_token = tok.eos_token
    e1 = inkling.encode(model, tok, ["a short state", "another"], 1)
    e3 = inkling.encode(model, tok, ["a short state", "another"], 3)
    assert e1.shape == (2, 32)
    assert not torch.allclose(e1, e3)
    assert model.config.loop_num_passes == 3  # restored


def test_head_learns_separable_choices() -> None:
    torch.manual_seed(0)
    n, h = 32, 16
    states = torch.randn(n, h)
    options = torch.randn(n, 4, h)
    gold = torch.randint(0, 4, (n,))
    options[torch.arange(n), gold] = states + 0.05 * torch.randn(n, h)  # gold option ~ state
    head = inkling.train_head(states, options, gold, seed=0, steps=150, embed_dim=16, mlp_hidden=32)
    assert (inkling.head_predict(head, states, options) == gold.numpy()).mean() > 0.9


def test_run_inkling_clm_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(0)
    run_id = inkling.run_inkling_clm(
        tmp_path, loader=lambda: (_LoopedLM().eval(), _Tok()), ks=(1, 2), seeds=(0,), head_steps=5
    )
    run = tmp_path / run_id
    detail = json.loads((run / "evals" / "inkling_clm_detail.json").read_text())
    assert set(detail["per_k"]) == {"1", "2"}
    assert set(detail["per_k"]["1"]) >= {
        "bare-logprob",
        "bare-cosine",
        "clm",
        "clm-joint",
        "deadfish",
        "deadfish-joint",
    }
    assert (run / "checkpoints" / "clm_head_k2_s0.pt").is_file()
    assert (run / "checkpoints" / "clm_joint_k2_s0.pt").is_file()
    assert json.loads((run / "meta.json").read_text())["status"] == "done"
