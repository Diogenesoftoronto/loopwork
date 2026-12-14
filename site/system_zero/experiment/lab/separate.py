"""UVR MDX-Net Voc_FT by Anjok07 and aufr33. Overlap-add the estimates."""

import subprocess as sp
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from common import FF, OUT, ROOT, SRC, THREADS, clock, media, save, summary
from scipy.io import wavfile
from scipy.signal import resample_poly

torch.set_num_threads(THREADS)
s = {}
rate = 44100
with clock(s, "load"):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = THREADS
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession(
        str(Path.home() / ".cache/zero-lab/UVR-MDX-NET-Voc_FT.onnx"), opts, providers=["CPUExecutionProvider"]
    )
with clock(s, "decode"):
    mix = (
        np.frombuffer(media(["-map", "0:a:0", "-ac", "2", "-ar", str(rate), "-f", "f32le"]), dtype="<f4")
        .copy()
        .reshape(-1, 2)
        .T
    )
length = mix.shape[1]
fft = 7680
hop = 1024
dim = 3072
block = 255 * hop
step = block // 2


def vocals(x):
    a = torch.stft(torch.from_numpy(x), fft, hop, window=win, return_complex=True)
    X = torch.view_as_real(a[:, :dim]).permute(0, 3, 1, 2).reshape(1, 4, dim, 256).contiguous().numpy()
    X[:, :, :3] = 0
    v = net.run(None, {net.get_inputs()[0].name: X})[0]
    y = torch.view_as_complex(torch.from_numpy(v).reshape(2, 2, dim, 256).permute(0, 2, 3, 1).contiguous())
    z = torch.zeros_like(a)
    z[:, :dim] = y
    return torch.istft(z, fft, hop, window=win, length=block).numpy() * 1.021


with clock(s, "separate"):
    win = torch.hann_window(fft)
    padded = np.pad(mix, ((0, 0), (step, block)))
    out = np.zeros_like(padded)
    weights = np.hanning(block).astype("float32")
    lat = []
    for i in range(0, length + step, step):
        ts = time.perf_counter()
        out[:, i : i + block] += vocals(padded[:, i : i + block]) * weights
        lat.append(time.perf_counter() - ts)
    voice = out[:, step : step + length]
    music = mix - voice
s["latency"] = summary(lat)
for name, data in [("voice", voice), ("background", music)]:
    sp.run(
        [
            FF,
            "-y",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(rate),
            "-ac",
            "2",
            "-i",
            "-",
            "-b:a",
            "144k",
            str(OUT / (name + ".mp3")),
        ],
        input=data.T.copy().tobytes(),
        check=True,
    )


# The separate original voice is used only as an evaluation reference.
def sisdr(estimate, target):
    a = estimate.mean(0).astype("float64")[: len(target)]
    b = target[: len(a)]
    a -= a.mean()
    b = b - b.mean()
    t = b * (a @ b) / (b @ b)
    return float(10 * np.log10((t @ t) / ((a - t) @ (a - t))))


if SRC.name == "System-Zero.mp4":
    orig = wavfile.read(ROOT.parent / "film/audio/voice.wav")[1]
    ref = resample_poly(orig, 147, 80).astype("float64")
    s["sisdr"] = [sisdr(x, ref) for x in [mix, voice]]
print(s)
save("separation.json", s)
