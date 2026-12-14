import json
import os
import resource
import subprocess as sp
import time
from contextlib import contextmanager
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent
SRC = Path(os.environ.get("MEDIA", ROOT.parent / "System-Zero.mp4")).resolve()
OUT = Path(os.environ.get("OUTPUT", ROOT / "out")).resolve()
OUT.mkdir(exist_ok=True, parents=True)
FF = os.environ.get("FFMPEG", imageio_ffmpeg.get_ffmpeg_exe())
THREADS = 4
WINDOW = 3


def windows(length):
    n = max(1, int(length / WINDOW + 0.5))
    return [(i * WINDOW, (i + 1) * WINDOW if i < n - 1 else length) for i in range(n)]


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=1))


def read(name):
    return json.loads((OUT / name).read_text())


def media(args):
    return sp.check_output([FF, "-v", "error", "-threads", "4", "-i", str(SRC), *args, "-"])


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + r.ru_utime + r.ru_stime


@contextmanager
def clock(stats, label):
    a = time.perf_counter()
    b = cpu()
    yield
    stats[label] = dict(wall=time.perf_counter() - a, cpu=cpu() - b, rss=psutil.Process().memory_info().rss / 1e9)
    print(label, stats[label], flush=True)


def summary(values):
    return dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)), n=len(values))
