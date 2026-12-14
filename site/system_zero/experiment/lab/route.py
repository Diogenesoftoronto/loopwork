"""Run visual retrieval only to disambiguate the best keyword matches."""

import json
import os
from pathlib import Path

from common import ROOT, clock, read, save
from fuse import terms


def shortlist(query, rows):
    keys = terms(query["hear"])
    count = [len(keys & terms(r["text"])) if r["speech"] >= 0.05 else 0 for r in rows]
    high = max(count)
    return [i for i, n in enumerate(count) if n == high]


def route(queries, rows, benchmark=False):
    stats = {}
    with clock(stats, "match"):
        candidates = [shortlist(q, rows) for q in queries]
        ties = [j for j, c in enumerate(candidates) if len(c) > 1]
        needed = sorted(set(i for j in ties for i in candidates[j]))
        chosen = [c[0] for c in candidates]
    if ties:
        from clipstral import Clipstral, decode_video, sample

        with clock(stats, "decode_video"):
            _, images = decode_video()
        with clock(stats, "load_clip"):
            clip = Clipstral()
        if benchmark:
            with clock(stats, "warmup"):
                clip.see(sample(images, rows[needed[0]]))
                clip.encode_text(["hello"])
        with clock(stats, "video"):
            vectors = {i: clip.see(sample(images, rows[i])) for i in needed}
        with clock(stats, "query"):
            prompts = clip.encode_text([queries[j]["see"] for j in ties])
            for j, prompt in zip(ties, prompts, strict=True):
                chosen[j] = max(candidates[j], key=lambda i: vectors[i] @ prompt)
    hits = []
    for q, i in zip(queries, chosen, strict=True):
        if "target" in q:
            mid = (rows[i]["start"] + rows[i]["end"]) / 2
            hits.append(q["target"][0] <= mid < q["target"][1])
    return dict(stats=stats, candidates=candidates, encoded=needed, chosen=chosen, hits=hits)


if __name__ == "__main__":
    rows = read("speech.json")["rows"]
    cues = os.environ.get("CUES")
    queries = json.loads(Path(cues or ROOT / "queries.json").read_text())
    result = route(queries, rows, benchmark=not cues)
    if not cues:
        save("route.json", result)
    for c, i in zip(result["candidates"], result["chosen"], strict=True):
        print(json.dumps(dict(candidates=[rows[j]["start"] for j in c], best=rows[i]), ensure_ascii=False))
    print("Encoded", len(result["encoded"]), "of", len(rows), "windows")
