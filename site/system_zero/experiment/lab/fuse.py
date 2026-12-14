"""Late fusion over an indexed recording. Do not use within-file z-scores for unbounded live input."""

import json
import re
import time

import numpy as np
from common import OUT, ROOT, read, save, summary


def standard(x):
    return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-7)


def terms(s):
    return set(re.findall("[a-z0-9]+", s.lower())) - set(
        ["a", "the", "is", "it", "on", "and", "of", "in", "with", "at", "to"]
    )


def fuse(rows, data, queries):
    # Separate language semantics from exact domain vocabulary, then combine with independent visual evidence.
    recall = np.array(
        [[len(terms(q["hear"]) & terms(r["text"])) / max(len(terms(q["hear"])), 1) for r in rows] for q in queries]
    )
    semantic = data["hear"] @ data["text"].T
    valid = np.array([r["speech"] >= 0.05 and bool(r["text"].strip()) for r in rows])
    audio = np.zeros_like(recall)
    if valid.any():
        audio[:, valid] = standard(0.5 * standard(semantic[:, valid]) + 0.5 * standard(recall[:, valid]))
    recall[:, ~valid] = 0
    frame = standard(data["see"] @ data["frame"].T)
    video = standard(data["see"] @ data["video"].T)
    return dict(
        words=recall, speech=audio, frame=frame, video=video, cheap=(audio + frame) / 2, both=(audio + video) / 2
    )


def score(x, queries, rows):
    # Answers are consulted only for evaluation after retrieval.
    ok = []
    for scores, q in zip(x, queries, strict=True):
        a, b = q["target"]
        order = np.argsort(-scores, kind="stable")
        ok.append(
            next(
                (j + 1 for j, i in enumerate(order) if a <= (rows[i]["start"] + rows[i]["end"]) / 2 < b), len(order) + 1
            )
        )
    return ok


if __name__ == "__main__":
    data = dict(np.load(OUT / "vectors.npz"))
    queries = json.loads((ROOT / "queries.json").read_text())
    rows = read("speech.json")["rows"]
    vals = fuse(rows, data, queries)
    results = {"queries": queries, "scores": {}, "ranks": {}}
    for key, x in vals.items():
        results["scores"][key] = x.round(6).tolist()
        ranks = score(x, queries, rows)
        results["ranks"][key] = ranks
        print(key, "top 1:", ranks.count(1), "ranks", ranks, "best times", x.argmax(1) * 3)
    t = []
    for n in range(1100):
        start = time.perf_counter()
        y = ((vals["speech"] + vals["video"]) / 2).argsort(axis=1)
        if n >= 100:
            t.append(time.perf_counter() - start)
    results["rescore"] = summary(t)
    save("fusion.json", results)
