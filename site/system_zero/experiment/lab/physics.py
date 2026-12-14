"""An orthographic tabletop, a ballistic flight and a measured image-space tracker."""

import base64
import io
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import OUT, THREADS, clock, save, summary
from PIL import Image

S = {}
opts = ort.SessionOptions()
opts.intra_op_num_threads = THREADS
opts.inter_op_num_threads = 1
with clock(S, "load"):
    depth = ort.InferenceSession(
        str(Path.home() / ".cache/zero-lab/depth.onnx"), opts, providers=["CPUExecutionProvider"]
    )
W, H = 640, 360
scale = 85
base = 253
sn = 0.36
cs = np.sqrt(1 - sn * sn)
R = 0.231
G = 9.81
X0 = -2.68
Y0 = 1.17
VX = 3.66
VY = 4.21
goal = 1.4
half = 0.39
fps = 24


def flight(t):
    a, b = Y0, VY
    x = X0 + VX * t
    while True:
        dt = (b + math.sqrt(b * b + 2 * G * (a - R))) / G
        if dt >= t:
            return x, a + b * t - G * t * t / 2
        t -= dt
        a = R
        b = math.sqrt(b * b + 2 * G * (a - R)) * 0.56
        if b < 0.025:
            return x, R


Y, X = np.mgrid[:H, :W].astype("float32")
x = (X - W / 2) / scale
h = (base - Y) / scale
z = -h / sn


# Distant backdrop, floor and analytic cylinder intersections.
def mix(a, b, t):
    return np.asarray(a, dtype="float32") * (1 - t[:, :, None]) + np.asarray(b, dtype="float32") * t[:, :, None]


def clip(t):
    return np.clip(t, 0, 1)


def paint(img, mask, color):
    img[mask] = color[mask] if isinstance(color, np.ndarray) and color.ndim == 3 else color


stage = mix([196, 202, 235], [249, 250, 255], clip(0.36 + 0.6 * np.exp(-0.15 * (x + 1) ** 2 - 0.04 * z**2)))
gr = np.minimum(abs(x - np.round(x)) * scale, abs(z - np.round(z)) * scale * sn)
stage = mix(stage, [142, 147, 194], 0.49 * clip(1 - gr))
wall = mix([138, 149, 200], [205, 212, 244], clip(0.8 - (h - 1.67) * 0.5 - 0.06 * x))
paint(stage, z < -4.6, wall)
for cx, cz, height, rad, rgb in [
    (-3.34, -3.22, 1.36, 0.6, [124, 106, 222]),
    (-2.34, -3.4, 0.65, 0.44, [154, 145, 233]),
    (2.99, -2.43, 1.68, 0.61, [124, 103, 224]),
    (2.0, -2.53, 0.66, 0.32, [177, 167, 245]),
    (-3.42, 2.4, 0.62, 0.61, [97, 86, 188]),
    (3.23, 2.67, 0.76, 0.66, [114, 96, 220]),
]:
    dx = x - cx
    stage = mix(stage, [54, 46, 118], 0.36 * np.exp(-((dx - 0.14) ** 2 + (z - cz) ** 2) / (rad * 1.42) ** 2))
    face = np.sqrt(np.maximum(0, rad**2 - dx**2))
    valid = (abs(dx) < rad) & (h > -(cz + face) * sn) & (h < height * cs - (cz + face) * sn)
    paint(stage, valid, mix(np.array(rgb) * 0.56, rgb, clip(0.4 + 0.54 * (face - dx) / rad)))
    top = np.hypot(dx, (h - height * cs) / sn + cz) < rad
    paint(stage, top, np.minimum(255, np.array(rgb) + np.array([55, 57, 32])).tolist())


def render(t):
    bx, by = flight(t)
    dx = x - bx
    dy = h - by * cs
    d = np.sqrt(dx * dx + dy * dy)
    nz = np.sqrt(np.maximum(0, 1 - (d / R) ** 2))
    nx = dx / R
    ny = dy / R
    light = clip(-0.52 * nx + 0.75 * ny + 0.41 * nz)
    spec = clip(-0.32 * nx + 0.48 * ny + 0.824 * nz) ** 40
    shadow = np.exp(-((dx - 0.125 * by) ** 2 + (z + 0.14 * by) ** 2) / (0.028 + 0.05 * by))
    img = mix(stage, [36, 29, 109], shadow * 0.5 / (0.7 + by * 0.5))
    ball = mix([145, 35, 18], [255, 131, 43], light**0.65) + spec[:, :, None] * 120
    ball += clip(-ny)[:, :, None] * np.array([54, 13, 12])
    img = mix(img, ball, clip(0.55 + (R - d) * scale))
    return np.clip(img, 0, 255).astype("uint8")


def detect(img):
    # No access to the scene or ball coordinates.
    r, g, b = img.transpose(2, 0, 1).astype("int16")
    mask = (r > 118) & (r - g > 47) & (r - b > 68)
    yy, xx = np.nonzero(mask)
    return [float(xx.mean()), float(yy.mean())], mask


def predict(centers):
    # Known camera calibration, gravitational acceleration and radius.
    ts = np.arange(len(centers)) / fps
    x, y = np.array(centers).T
    vx, x0 = np.polyfit(ts, (x - W / 2) / scale, 1)
    vy, y0 = np.polyfit(ts, (base - y) / (scale * cs) + 0.5 * G * ts**2, 1)
    T = (vy + np.sqrt(vy**2 + 2 * G * (y0 - R))) / G
    return dict(vx=vx, vy=vy, x0=x0, y0=y0, hit=x0 + vx * T, t=T)


def estimate(img):
    small = np.asarray(Image.fromarray(img).resize((336, 196), Image.Resampling.BICUBIC), "float32") / 255
    batch = ((small - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype("float32")
    return depth.run(None, {"pixel_values": batch})[0][0]


def jpg(img, q=80):
    f = io.BytesIO()
    Image.fromarray(img).save(f, format="JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(f.getvalue()).decode()


imgs = [render(i / fps) for i in range(41)]
masks = []
centers = []
depths = []
estimate(imgs[0])
for name, fn in [("mask", detect), ("depth", estimate)]:
    lat = []
    with clock(S, name):
        for img in imgs:
            t = time.perf_counter()
            v = fn(img)
            lat.append(time.perf_counter() - t)
            if name == "mask":
                center, mask = v
                centers.append(center)
                masks.append(mask)
            else:
                depths.append(v)
    S[name]["latency"] = summary(lat)
n = 11
lat = []
for _ in range(300):
    start = time.perf_counter()
    estimate1 = predict(centers[:n])
    lat.append(time.perf_counter() - start)
S["project"] = summary(lat)
t = (VY + math.sqrt(VY**2 + 2 * G * (Y0 - R))) / G
print(S, estimate1, flight(t))
vmin, vmax = np.percentile(np.array(depths), [1, 99])
pal = np.array([[20, 21, 52], [74, 55, 163], [88, 106, 225], [54, 199, 205], [225, 248, 139]])
frames = []
for i, (img, d, m) in enumerate(zip(imgs, depths, masks, strict=True)):
    rel = clip((d - vmin) / (vmax - vmin))
    imgD = np.stack([np.interp(rel * 4, np.arange(5), p) for p in pal.T], -1).astype("uint8")
    cut = np.where(m[:, :, None], img, [24, 25, 50]).astype("uint8")
    frames.append(dict(scene=jpg(img, 85), mask=jpg(cut, 88), depth=jpg(imgD, 85)))
    if i == n - 1:
        for k, v in frames[-1].items():
            (OUT / (k + ".jpg")).write_bytes(base64.b64decode(v.split(",")[1]))
save(
    "physics.json",
    dict(
        stats=S,
        fps=fps,
        r=R,
        scale=scale,
        base=base,
        cs=cs,
        gravity=G,
        goal=goal,
        half=half,
        n=n,
        centers=centers,
        pred=estimate1,
        truth=dict(t=t, hit=flight(t)[0]),
        frames=frames,
    ),
)
