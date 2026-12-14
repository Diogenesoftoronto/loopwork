"""Regression checks for the included run. No model weights required."""

import numpy as np
from common import OUT, read
from fuse import fuse, score
from route import shortlist

data = dict(np.load(OUT / "vectors.npz"))
rows = read("speech.json")["rows"]
f = read("fusion.json")
q = f["queries"]
assert len(rows) == 28 and data["video"].shape == (28, 1024)
for name, scores in fuse(rows, data, q).items():
    np.testing.assert_allclose(scores, f["scores"][name], atol=1e-5)
    assert score(scores, q, rows) == f["ranks"][name]
assert f["ranks"]["words"].count(1) == 7 and f["ranks"]["both"].count(1) == 8
for blank in [dict(text=""), dict(speech=0)]:
    missing = fuse([dict(r, **blank) for r in rows], data, q)
    assert not np.any(missing["speech"]) and not np.any(missing["words"])
    assert np.isfinite(missing["both"]).all()
route = read("route.json")
assert [shortlist(prompt, rows) for prompt in q] == route["candidates"]
assert route["encoded"] == [0, 7, 12] and all(route["hits"])
for j, c in enumerate(route["candidates"]):
    winner = max(c, key=lambda i: data["see"][j] @ data["video"][i])
    assert winner == route["chosen"][j]
    assert q[j]["target"][0] <= (rows[winner]["start"] + rows[winner]["end"]) / 2 < q[j]["target"][1]
chain = read("chain.json")
first = read("judge.json")["results"]
assert len(chain["samples"]) == 15 and [r["score"] > 0.5 for r in first[:6]] == [False, True, False, True, False, False]
assert all(abs(r["score"] - first[2 * (i % 3) + 1]["score"]) < 1e-4 for i, r in enumerate(chain["samples"]))
assert first[-1]["score"] < 0.5
p = read("physics.json")
assert len(p["frames"]) == 41 and abs(p["pred"]["hit"] - p["truth"]["hit"]) < 0.003
assert set(p["frames"][0]) == {"scene", "mask", "depth"}
a, b = read("separation.json")["sisdr"]
assert b > a
print("Passed the recorded search, missing speech, tie routing, tutor, separation and physics checks.")
