"""Regenerate the public evaluation and portable scorer. Run from Loopwork after data fetch-real.

Only the pinned open-source repositories are read. Outputs stay under build/release/eval.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from eval_inkling import ITEMS_SHA, digest

from loopwork.clm.decision import items_from_example
from loopwork.data.mix import iter_examples
from loopwork.data.realcode import REPOS, cache_dir

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "build/release/eval"
MODULES = ("models", "clm/decision", "data/schema", "elastic/sampler", "elastic/config")


def portable(destination: Path) -> str:
    """Make a deterministic Python zip app that can run in the stock Halo image on either branch."""
    with ZipFile(destination, "w") as app:
        for package in ("loopwork", "loopwork/data", "loopwork/clm", "loopwork/elastic"):
            app.writestr(ZipInfo(f"{package}/__init__.py"), b"")
        for module in MODULES:
            path = f"loopwork/{module}.py"
            app.writestr(ZipInfo(path), (ROOT / "src" / path).read_bytes())
        app.writestr(ZipInfo("__main__.py"), (ROOT / "scripts/eval_inkling.py").read_bytes())
        app.writestr(ZipInfo("LICENSE"), (ROOT / "LICENSE").read_bytes())
    return digest(destination)


def main() -> None:
    refs = []
    for repo, commit, _ in REPOS:
        folder = repo.replace("/", "__")
        src = cache_dir() / folder
        if subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip() != commit:
            raise ValueError(f"Unexpected revision for {repo}")
        notices = [p for p in src.iterdir() if p.is_file() and p.name.startswith(("LICENSE", "NOTICE", "COPYING"))]
        if not notices:
            raise ValueError(f"Missing notices for {repo}")
        dest = DEST / "licenses" / folder
        dest.mkdir(exist_ok=True, parents=True)
        for p in notices:
            (dest / p.name).write_bytes(subprocess.check_output(["git", "-C", str(src), "show", f"{commit}:{p.name}"]))
        refs.append(f"- [{repo}](https://github.com/{repo}/tree/{commit}) at `{commit}`")
    items = [
        asdict(it)
        for e in iter_examples(400, split="test", seed=0, weights={"realcode": 1.0})
        for it in items_from_example(e, "test_real")
    ]
    path = DEST / "items_test_real.jsonl"
    path.write_text("".join(json.dumps(it) + "\n" for it in items))
    if len(items) != 400 or digest(path) != ITEMS_SHA:
        raise ValueError("Generated items do not match the measured evaluation")
    sha = portable(DEST / "eval.pyz")
    card = (
        """---
language: en
tags: [white-circle-halo, code, multiple-choice]
configs:
- config_name: default
  data_files:
  - split: test
    path: items_test_real.jsonl
---

# Loopwork public-code evaluation

Test data for the **White Circle Halo Competition**, track `ft-inkling`. Team lead: @Diogenesoftoronto.

The 400 questions cover eight Python packages. Tasks include file localization from a commit message,
masked lines, matching docstrings to functions, exception handling, call reachability by name, structural
clones and recognizing renamed functions. Source excerpts were selected, elided and transformed into
questions. Answer keys come from syntax trees, text or Git history. Syntactic calls can differ from runtime
behavior. Pretraining exposure is unknown. Use this as a paired test of the same models and prompts.

Each JSON line holds an example ID and question ID (`id`, `q`), prompt prefix (`head`), choices
(`options` and `keys`), zero-based correct index (`gold`), target vector and task metadata. Only the prompt
and lettered choices are shown to the model. Seeds 42, 43 and 44 vary option order. The headline metric
weights all 400 questions, three orders and four depths equally. There are 400 distinct questions.
Read [the report](https://huggingface.co/spaces/diogenesoftoronto/loopwork) for the native-depth tradeoff.

## Rebuild

In Loopwork with Python 3.12 and Git, run `uv run loopwork data fetch-real` and
`uv run python scripts/export_eval.py`. This uses the test-only generator with seed 0.
The archive `eval.pyz` contains the Python evaluator and its Loopwork dependencies for the stock Halo image.
It is built directly from the public source. Verify the archive digest against the competition manifest before use.

- Item SHA-256 `"""
        + ITEMS_SHA
        + """`
- Scorer SHA-256 `"""
        + sha
        + """`

## Sources and notices

Original code remains subject to the terms provided under `licenses/` for each upstream project.
The Loopwork evaluator includes its own LICENSE.

"""
        + "\n".join(refs)
        + "\n"
    )
    (DEST / "README.md").write_text(card)
    print(f"{len(items)} items, SHA-256 {ITEMS_SHA}\neval.pyz SHA-256 {sha}")


if __name__ == "__main__":
    main()
