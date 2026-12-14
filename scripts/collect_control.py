"""Collect the JSON output of a detached experiment without loading the model again.

python scripts/collect_control.py fixed-42 fc-... --out build/controls
python scripts/collect_control.py time fc-... --out build/controls  # or graph
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def save_results(out: Path, name: str, result: dict) -> list[Path]:
    if name in {"time", "graph"}:
        if set(result) != {"base", "elastic", "decision"}:
            raise ValueError("Incomplete timing experiment")
        files = {f"{name}-{arm}": row for arm, row in result.items()}
    elif set(result.get("scores", {})) == {"42", "43", "44"} and Path(name).name == name:
        files = {name: result}
    else:
        raise ValueError("Expected a three-order evaluation or full timing sweep")
    out.mkdir(parents=True, exist_ok=True)
    destinations = [out / f"{stem}.json" for stem in files]
    for dest in destinations:
        if dest.exists():
            raise FileExistsError(dest)
    for dest, data in zip(destinations, files.values(), strict=True):
        with dest.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    return destinations


if __name__ == "__main__":
    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="score name, time or graph")
    parser.add_argument("call_id", help="Modal function call ID from the launcher")
    parser.add_argument("--out", type=Path, default=Path("build/controls"))
    args = parser.parse_args()
    data = modal.FunctionCall.from_id(args.call_id).get()
    for path in save_results(args.out, args.name, data):
        print(path)
