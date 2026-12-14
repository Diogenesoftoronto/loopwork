"""Replay three isolated learner turns. Time warm perception -> constrained decision in-process."""

import json
import subprocess as sp
import time

import numpy as np
from common import ROOT, clock, media, read, save, summary
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model
from judge import judge
from models import ASR, local

audio = np.frombuffer(media(["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le"]), dtype="<f4").copy()
whisper = WhisperModel(local(ASR), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
vad = get_vad_model()
turns = read("handoff.json")["rows"]
proc = sp.Popen(["node", str(ROOT / "handoff.mjs"), "--pipe"], text=True, stdin=sp.PIPE, stdout=sp.PIPE)
timings = []


def process(x):
    t = time.perf_counter()
    probs = vad(np.pad(x, (0, (-len(x)) % 512))).ravel()
    a = time.perf_counter()
    text = " ".join(
        s.text.strip()
        for s in whisper.transcribe(x, language="en", beam_size=1, temperature=0, condition_on_previous_text=False)[0]
    )
    b = time.perf_counter()
    proc.stdin.write(text.replace("\n", " ") + "\n")
    proc.stdin.flush()
    packet = json.loads(proc.stdout.readline())
    c = time.perf_counter()
    score, _ = judge(text, packet["note"])
    d = time.perf_counter()
    return dict(
        text=text,
        matched=packet["note"],
        score=score,
        voice=bool((probs > 0.5).any()),
        ms=dict(vad=a - t, asr=b - a, memory=c - b, decision=d - c, all=d - t),
    )


lat = []
process(audio[: int(1.9 * 16000)])
with clock(m := {}, "pipeline"):
    for i in range(5):
        for row in turns:
            a, b = row["a"], row["b"]
            out = process(audio[round(a * 16000) : round(b * 16000)])
            lat.append(out)
            if i == 0:
                print(out, flush=True)
proc.stdin.close()
proc.wait()
m["latency"] = {k: summary([n["ms"][k] for n in lat]) for k in lat[0]["ms"]}
m["samples"] = lat
print(m["latency"])
save("chain.json", m)
