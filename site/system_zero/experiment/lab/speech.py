import os
import sys
import time

import numpy as np
from common import THREADS, clock, media, save, summary, windows
from faster_whisper import WhisperModel
from faster_whisper.vad import get_vad_model
from models import ASR, local

stats = {}
with clock(stats, "decode_audio"):
    audio = np.frombuffer(media(["-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le"]), dtype="<f4").copy()
length = len(audio) / 16000
slices = windows(length)
with clock(stats, "load_vad"):
    vad = get_vad_model()
with clock(stats, "vad"):
    probs = vad(np.pad(audio, (0, (-len(audio)) % 512))).ravel()
with clock(stats, "load_asr"):
    model = WhisperModel(
        local(ASR), device="cpu", compute_type="int8", cpu_threads=THREADS, num_workers=1, local_files_only=True
    )


def transcribe(audio, beam=1):
    segments = model.transcribe(
        audio, language="en", beam_size=beam, temperature=0, word_timestamps=True, condition_on_previous_text=False
    )[0]
    return [dict(w=w.word.strip(), s=w.start, e=w.end) for seg in segments for w in seg.words]


def speech_fraction(a, b):
    activity = probs[round(a / 0.032) : round(b / 0.032)]
    return float(np.mean(activity >= 0.5)) if activity.size else 0.0


def coverage(words):
    return sum(any(a <= (t["s"] + t["e"]) / 2 < b for t in words) for a, b in slices if speech_fraction(a, b) >= 0.25)


with clock(stats, "asr"):
    words = transcribe(audio)
    # A short clip may end with an early end-of-transcript token. Retry the
    # whole clip with more context than transcribing each window in isolation.
    if (
        os.environ.get("CUES")
        and length <= 30
        and coverage(words) < sum(speech_fraction(a, b) >= 0.25 for a, b in slices)
    ):
        retry = transcribe(audio, beam=4)
        if coverage(retry) > coverage(words):
            words = retry
rows = []
for a, b in slices:
    w = [t["w"] for t in words if a <= (t["s"] + t["e"]) / 2 < b]
    rows.append(dict(start=a, end=b, speech=speech_fraction(a, b), text=" ".join(w)))
    print(a, rows[-1]["text"], round(rows[-1]["speech"], 2))
save("speech.json", dict(length=length, rows=rows, words=words, vad=probs.round(3).tolist(), stats=stats))
if os.environ.get("CUES"):
    sys.exit(0)
delays = []
with clock(stats, "asr_isolated"):
    for r in rows:
        a, b = r["start"], r["end"]
        start = time.perf_counter()
        r["isolated"] = " ".join(w["w"] for w in transcribe(audio[round(a * 16000) : round(b * 16000)]))
        delays.append(time.perf_counter() - start)
stats["asr_latency"] = summary(delays)
print(stats["asr_latency"])
save("speech.json", dict(length=length, rows=rows, words=words, vad=probs.round(3).tolist(), stats=stats))
