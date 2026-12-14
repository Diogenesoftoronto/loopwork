"""Offline multimodal index. No captions, scene timings or answer keys are used for feature extraction."""

import json
import os
import resource
import time
from pathlib import Path

import numpy as np
from clipstral import Clipstral, decode_video, sample
from common import OUT, ROOT, clock, read, save, summary

stats = {}
speech = read("speech.json")
rows = speech["rows"]
queries = json.loads(Path(os.environ.get("CUES", ROOT / "queries.json")).read_text())
with clock(stats, "decode_video"):
    pixels, images = decode_video()
with clock(stats, "motion"):
    # Thumbnail changes are a cheap reason to wake the full encoder.
    thumb = pixels[:, ::8, ::8, :].astype("float32") / 255
    change = np.abs(np.diff(thumb, axis=0)).mean((1, 2, 3))
with clock(stats, "load_clip"):
    clip = Clipstral()
print("model", sum(t.numel() for t in clip.model.parameters()), flush=True)


def bench(name, fn):
    lat = []
    data = []
    with clock(stats, name):
        for row in rows:
            t = time.perf_counter()
            data.append(fn(row))
            lat.append(time.perf_counter() - t)
    stats[name]["latency"] = summary(lat)
    stats[name]["times"] = lat
    print(name, stats[name]["latency"], flush=True)
    return np.stack(data)


with clock(stats, "warmup"):
    clip.see(sample(images, rows[0]), True)
    clip.encode_text(["hello"])
frame = bench("frame", lambda r: clip.see(sample(images, r), False))
video = bench("video", lambda r: clip.see(sample(images, r), True))
speechvec = bench("text", lambda r: clip.encode_text([r["text"] or "silence"])[0])
with clock(stats, "queries"):
    hear = clip.encode_text([q["hear"] for q in queries])
    prompts = clip.encode_text([q["see"] for q in queries])
np.savez_compressed(OUT / "vectors.npz", frame=frame, video=video, text=speechvec, hear=hear, see=prompts)
stats["motion_scores"] = change.tolist()
stats["image_count"] = len(images)
stats["peak_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
save("vision.json", stats)
