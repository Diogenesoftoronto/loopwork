"""Screen the original public-repository prompts against the entire UltraChat train_sft split.

uv run --with pyahocorasick python scripts/check_overlap.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import ahocorasick
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download


def normalize(text: str) -> str:
    return " " + " ".join(re.findall(r"\w+", text.lower())) + " "


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=Path, default=root / "build/release/eval/items_test_real.jsonl")
    items = parser.parse_args().items
    sha = "c415c667b7fb6ed8e019450b228593b603506ee928ec9926f9f79745edad6fed"
    if hashlib.sha256(items.read_bytes()).hexdigest() != sha:
        raise ValueError("Expected the measured evaluation file")
    source = snapshot_download(
        "HuggingFaceH4/ultrachat_200k",
        repo_type="dataset",
        revision="8049631c405ae6576f93f445c6b8166f76f5505a",
        allow_patterns=["data/train_sft*.parquet"],
        local_dir=root / "build/ultrachat",
    )
    prompts = [normalize(json.loads(line)["head"]) for line in items.read_text().splitlines()]
    if len(prompts) != 400:
        raise ValueError("Expected the 400 public-code questions")
    tree = ahocorasick.Automaton()
    for i, prompt in enumerate(prompts):
        words = prompt.split()
        for j in range(len(words) - 12):
            window = " " + " ".join(words[j : j + 13]) + " "
            tree.add_word(window, tree.get(window, set()) | {i})
    tree.make_automaton()
    matched, complete = set(), set()
    longest = {}
    conversations = turns = 0
    for file in sorted((Path(source) / "data").glob("train_sft*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=512, columns=["messages"]):
            conversations += len(batch)
            for messages in batch.column(0).to_pylist():
                for message in messages:
                    turns += 1
                    text = normalize(message["content"])
                    candidates = {i for _, indices in tree.iter(text) for i in indices}
                    for i in candidates:
                        words = prompts[i].split()
                        block = SequenceMatcher(None, words, text.split(), autojunk=False).find_longest_match()
                        if block.size > longest.get(i, 0):
                            longest[i] = block.size
                    matched.update(candidates)
                    complete.update(i for i in candidates if prompts[i] in text)
    if conversations != 207865:
        raise ValueError(f"Check train_sft row count: {conversations}")
    print(
        json.dumps(
            dict(
                conversations=conversations,
                turns=turns,
                items=len(prompts),
                longest_match_words=longest,
                items_with_shared_13gram=len(matched),
                full_prompt_matches=len(complete),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
