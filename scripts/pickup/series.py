"""Record students racing for three wins, switching sides and server slots each round.

    python scripts/pickup/series.py --k 3 --out build/series-3

At k=3 the students imitate Elastic and Base. At k=2 they imitate Elastic and
Decision. Only learned steering policies run during play. Seven rounds is the
limit if draws prevent either player from reaching three wins.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.pickup.match import race
from scripts.steering_student import fit, policy


def play(k, out):
    if k not in (2, 3):
        raise ValueError("Choose the two- or three-pass students")
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    arms = ["elastic", "base" if k == 3 else "decision"]
    names = [f"{arm}-{k}" for arm in arms]
    policies = [policy(arm, k) for arm in arms]
    scores = [0, 0]
    rows = []
    required_wins, max_rounds = 3, 7
    report = dict(
        names=names,
        hz=30,
        max_seconds=8,
        required_wins=required_wins,
        switch_every_round=True,
        max_rounds=max_rounds,
        teachers=[fit(arm, k) for arm in arms],
        rounds=rows,
        wins=scores,
        winner=None,
    )
    index = out / "series.json"
    index.write_text(json.dumps(report, indent=2) + "\n")
    for i in range(max_rounds):
        path = out / f"round-{i + 1}"
        d = race(
            policies,
            out=path,
            names=names,
            swap=bool(i % 2),
            turn=64,
            hz=30,
            approach="long",
            seconds=8.0,
        )
        w = d["winner"]
        if w is not None:
            scores[w] += 1
        rows.append(
            dict(
                number=i + 1,
                directory=path.name,
                sha256=hashlib.sha256((path / "match.json").read_bytes()).hexdigest(),
                winner=w,
                duration_s=d["duration_s"],
                score=scores.copy(),
            )
        )
        if max(scores) == required_wins:
            report["winner"] = scores.index(required_wins)
        index.write_text(json.dumps(report, indent=2) + "\n")
        if report["winner"] is not None:
            break
    print("series", k, "scores", scores, flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, choices=(2, 3), required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    play(a.k, a.out)
