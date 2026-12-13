"""Score base Inkling and/or a Halo PEFT adapter on the pinned public-code questions.

Run inside the Halo image. Seeds vary answer order, keeping items and weights fixed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if Path(__file__).is_file():
    sys.path.insert(0, str(ROOT / "src"))

from loopwork.clm.decision import KS, Item, Tok, _load_adapter, extract  # noqa: E402
from loopwork.models import MINI_ID, load_mini  # noqa: E402

ITEMS_SHA = "c415c667b7fb6ed8e019450b228593b603506ee928ec9926f9f79745edad6fed"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SEEDS = (42, 43, 44)
EVAL_REPO = "diogenesoftoronto/loopwork-code-eval"
ADAPTER = "diogenesoftoronto/loopwork-inkling-elastic"
WEIGHTS_SHA = "5899db222dcbf5d2fcc50e000f13c44e27a8e929da6648cc8892397c7273944f"
CONFIG_SHA = "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0"


def permute(item: Item, seed: int) -> Item:
    order = list(range(len(item.keys)))
    random.Random(f"{seed}/{item.id}/{item.q}").shuffle(order)
    return replace(
        item,
        options=[item.options[i] for i in order],
        keys=[item.keys[i] for i in order],
        target=[item.target[i] for i in order],
        gold=order.index(item.gold),
    )


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def public_items() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(EVAL_REPO, filename="items_test_real.jsonl", repo_type="dataset"))


def evaluate(items: Path, adapter: str | None, *, base=True, seeds=SEEDS, offline=False) -> dict:
    import torch
    from huggingface_hub import snapshot_download

    start = time.monotonic()
    if digest(items) != ITEMS_SHA:
        raise ValueError(f"Expected original public evaluation file with SHA256 {ITEMS_SHA}")
    questions = [Item.from_json(line) for line in items.read_text().splitlines()]
    if len(questions) != 400 or len({(q.id, q.q) for q in questions}) != 400:
        raise ValueError("Expected 400 distinct questions")
    model, tokenizer = load_mini(local_files_only=offline, revision=REVISION)
    tk = Tok.make(tokenizer)
    result = dict(
        model=MINI_ID,
        revision=REVISION,
        hardware=torch.cuda.get_device_name(),
        n=len(questions),
        items_sha256=ITEMS_SHA,
        seeds=list(seeds),
        scores={},
    )
    for name in (["base"] if base else []) + (["elastic"] if adapter else []):
        if name == "elastic":
            path = Path(adapter)
            if not path.is_dir():
                path = Path(
                    snapshot_download(
                        adapter,
                        allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
                        local_files_only=offline,
                    )
                )
            result["adapter_sha256"] = digest(path / "adapter_model.safetensors")
            if adapter == ADAPTER and (
                result["adapter_sha256"] != WEIGHTS_SHA or digest(path / "adapter_config.json") != CONFIG_SHA
            ):
                raise ValueError("Published adapter does not match the measured checkpoint")
            model, tensors = _load_adapter(model, str(path))
            result["adapter_tensors"] = tensors
        scores = {}
        for seed in seeds:
            batch = [permute(q, seed) for q in questions]
            rows = {}
            for k in KS:
                features = extract(model, tk, batch, k)
                hits = features.letters.argmax(-1).eq(features.gold).tolist()
                rows[str(k)] = {"correct": sum(hits), "hits": "".join(str(int(h)) for h in hits)}
                print(f"{name} seed={seed} k={k} {sum(hits)}/{len(hits)}", flush=True)
            scores[str(seed)] = rows
        result["scores"][name] = scores
    result["accuracy_pct"] = {
        name: statistics.mean(row["correct"] for rows in scores.values() for row in rows.values())
        * 100
        / len(questions)
        for name, scores in result["scores"].items()
    }
    result["elapsed_s"] = round(time.monotonic() - start, 2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, help="local test file (default: download the public evaluation)")
    parser.add_argument("--model", default="both", help="both, base, or an adapter path/Hub ID")
    parser.add_argument("--adapter", default=ADAPTER)
    parser.add_argument("--seed", type=int, help="score a single order instead of 42, 43, 44")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    base = args.model in ("base", "both", MINI_ID)
    adapter = args.adapter if args.model == "both" else (None if base else args.model)
    result = evaluate(
        args.items or public_items(), adapter, base=base, seeds=SEEDS if args.seed is None else (args.seed,)
    )
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
