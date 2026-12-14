"""Evaluate a saved dialogue or decision checkpoint on the three pinned code permutations.

Inside the Halo 1.3.0 image, pass a local PEFT directory or an E9 e2e.pt file.
The Modal wrapper loads the existing HF cache and checkpoints from halo-runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_inkling import ITEMS_SHA, REVISION, SEEDS, digest, permute  # noqa: E402

from loopwork.clm.decision import (  # noqa: E402
    KS,
    E2EConfig,
    Item,
    SpanHead,
    Tok,
    _base,
    _load_adapter,
    extract,
    head_logits,
    prepare_backbone,
)
from loopwork.models import load_mini  # noqa: E402


def load(checkpoint: Path | None, offline: bool):
    import torch

    model, tokenizer = load_mini(local_files_only=offline, revision=REVISION)
    head = None
    sha = None
    if checkpoint is not None and checkpoint.is_dir():
        sha = digest(checkpoint / "adapter_model.safetensors")
        model, n = _load_adapter(model, str(checkpoint))
        if n != 240:
            raise ValueError(f"Expected 240 adapter tensors, found {n}")
    elif checkpoint is not None:
        sha = digest(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model, params, _ = prepare_backbone(model, E2EConfig(mode="lora", lr_backbone=0.0))
        with torch.no_grad():
            for p, v in zip(params, state["backbone"], strict=True):
                if p.shape != v.shape:
                    raise ValueError("Decision checkpoint tensor shape mismatch")
                p.copy_(v.to(p.dtype))
        head = SpanHead(int(_base(model).lm_head.weight.shape[1])).to(next(model.parameters()).device)
        head.load_state_dict(state["head"])
        head.eval()
    return model.eval(), Tok.make(tokenizer), head, sha


def public_questions(items: Path) -> list[Item]:
    if digest(items) != ITEMS_SHA:
        raise ValueError("Expected pinned public-code file")
    return [Item.from_json(s) for s in items.read_text().splitlines()]


def score(items: Path, checkpoint: Path, offline: bool) -> dict:
    import torch

    start = time.monotonic()
    questions = public_questions(items)
    model, tk, head, sha = load(checkpoint, offline)
    scores = {}
    for seed in SEEDS:
        batch = [permute(q, seed) for q in questions]
        rows = {}
        for k in KS:
            f = extract(model, tk, batch, k)
            logits = {"letters": f.letters}
            if head is not None:
                logits["head"] = head_logits(head, f.to(next(model.parameters()).device)).cpu()
            row = {}
            for name, values in logits.items():
                hits = values.argmax(-1).eq(f.gold).tolist()
                row[name] = "".join(str(int(h)) for h in hits)
            rows[str(k)] = row
            print(checkpoint, seed, k, {s: h.count("1") for s, h in row.items()}, flush=True)
        scores[str(seed)] = rows
    return dict(
        revision=REVISION,
        hardware=torch.cuda.get_device_name(),
        items_sha256=ITEMS_SHA,
        weights_sha256=sha,
        scores=scores,
        elapsed_s=round(time.monotonic() - start, 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("items", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(score(args.items, args.checkpoint, args.offline), indent=2) + "\n")
