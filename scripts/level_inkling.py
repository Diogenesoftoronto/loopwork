"""Optional slow control layer over a route-following movement policy. CPU, turn-based."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

from level_doom import run
from local_inkling import Inkling
from steering_student import fit, policy

OUT = Path(__file__).resolve().parents[1] / "build/level/observer"
OPTIONS = {
    "continue": "Continue along the route without interacting.",
    "use": "Use the nearby door or switch, then continue.",
    "stop": "Stop the run here.",
}


CATEGORIES = {
    "continue": "Part of the path, like a floor or passage.",
    "use": "An object to activate, like a switch or a door.",
    "stop": "A result screen, like a game over message.",
}


def menu(label, order, classify=False):
    if classify:
        prompt = f"Classify this DOOM map label. Which category describes the label itself?\nLabel: {label}\n"
        return (
            prompt
            + "".join(f"{letter}. {CATEGORIES[n]}\n" for letter, n in zip("ABC", order, strict=True))
            + "Answer with one letter.\nAnswer:"
        )
    prompt = f"DOOM E1M1. Finish the level quickly by following a marked route. You have reached this landmark: {label}. What should you do here?\n"
    return (
        prompt
        + "".join(f"{letter}. {OPTIONS[n]}\n" for letter, n in zip("ABC", order, strict=True))
        + "Answer with one letter.\nAnswer:"
    )


def play(model, seed, out, classify=False):
    rng = random.Random(seed)

    def choose(label, i):
        order = rng.sample(list(OPTIONS), 3)
        result = model.choose(menu(label, order, classify))
        picked = order[result["choice"]]
        print(i, label, picked, round(result["ms"], 1), "ms", flush=True)
        return dict(**result, order=order, picked=picked)

    t0 = time.monotonic()
    result = run(
        policy("elastic", 2), name=f"local-{seed}", out=out, model=fit("elastic", 2), choose=choose, render=False
    )
    print("total elapsed", round(time.monotonic() - t0, 2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classify", action="store_true", help="Post hoc change from choosing an action to classifying a map label"
    )
    args = parser.parse_args()
    out = OUT / "classified" if args.classify else OUT
    out.mkdir(exist_ok=True, parents=True)
    with Inkling() as model:
        for seed in (42, 43, 44):
            file = out / f"local-{seed}.json"
            if file.exists():
                raise FileExistsError(file)
            play(model, seed, out, args.classify)
