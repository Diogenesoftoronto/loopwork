# ruff: noqa: RUF001  # on-screen typography uses real quotes, dashes and the multiplication sign
"""Broadcast edits of the live Quake III match, in Not Organic branding.

Takes the clean 1080p60 program feed re-rendered from the spectator demo
(`build/q3_live_run/spec/demoq3/demos/match_showcase.dm_71`, HUD off) and
composites a branded edit for each social shape:

* ``16x9``  1920x1080  X, LinkedIn, YouTube, Bluesky, Threads, Mastodon
* ``9x16``  1080x1920  TikTok, Instagram Reels, YouTube Shorts
* ``4x5``   1080x1350  Instagram feed, LinkedIn mobile feed
* ``space`` 1280x720   the uncut 36 s match with a light HUD for the Space player

Every number on screen comes from ``build/q3_live_run/match_summary.json`` and
the server log; nothing is estimated. Frames are drawn with Pillow and piped
into an ffmpeg that has libx264 (the OBS Flatpak build on Fedora).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parents[3]
FONTS = REPO / "space" / "vendor" / "fonts"
BRAND = REPO / "space" / "assets" / "brand"
SOURCE = REPO / "build" / "broadcast" / "q3_clean_1080p60.mp4"
SUMMARY = REPO / "build" / "q3_live_run" / "match_summary.json"
SPACE_URL = "huggingface.co/spaces/diogenesoftoronto/loopwork"
FPS = 60

# notorganic palette (portal dark theme + brand naturals)
PAGE = (20, 37, 28)
PAGE_DEEP = (8, 24, 14)
PANEL = (29, 50, 38)
INK = (238, 243, 231)
INK_SOFT = (193, 208, 187)
INK_MUTED = (159, 180, 151)
LEAF = (200, 228, 106)
SUN = (242, 200, 121)
DUSK = (169, 182, 224)
CLAY = (246, 166, 136)

SRC_W, SRC_H = 1920, 1080


# --------------------------------------------------------------------------
# Match facts
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Fighter:
    slot: int
    name: str
    short: str
    color: tuple[int, int, int]
    decisions: int
    latency_ms: float
    frags: int
    deaths: int


@dataclass(frozen=True)
class Kill:
    t: float  # seconds on the demo timeline
    killer: int | None  # slot, None for the world
    victim: int
    weapon: str


# Server log minute:second minus 6 s = demo time. Calibrated on the gib frame of
# Loopwork's rocket on Joey-2B (log 0:37, demo 31.0 s); it also lines up with
# the director's camera cuts (Mammoth POV 12.2 s, GPT deathcam 19.2 s).
LOG_TO_DEMO_S = 6.0
KILLS: tuple[Kill, ...] = (
    Kill(18 - LOG_TO_DEMO_S, 3, 2, "rocket splash"),
    Kill(21 - LOG_TO_DEMO_S, 1, 0, "machine gun"),
    Kill(28 - LOG_TO_DEMO_S, None, 3, "fell into the void"),
    Kill(37 - LOG_TO_DEMO_S, 0, 2, "rocket"),
)

_SHORT = {0: "Loopwork Auto-k", 1: "Mammoth-27B", 2: "Joey-2B", 3: "GPT-OSS-120B CoT"}
_COLOR = {0: LEAF, 1: SUN, 2: DUSK, 3: CLAY}


def load_fighters(summary_path: Path = SUMMARY) -> dict[int, Fighter]:
    data = json.loads(summary_path.read_text())
    out: dict[int, Fighter] = {}
    for s in data["standings"]:
        slot = int(s["slot"])
        out[slot] = Fighter(
            slot=slot,
            name=str(s["name"]),
            short=_SHORT.get(slot, str(s["name"])),
            color=_COLOR.get(slot, INK),
            decisions=int(s["decisions"]),
            latency_ms=float(s["mean_latency_ms"]),
            frags=int(s["frags"]),
            deaths=int(s["deaths"]),
        )
    return out


def score_at(t: float, fighters: dict[int, Fighter]) -> dict[int, tuple[int, int]]:
    """(frags, deaths) per slot at demo time ``t``; a world kill costs the victim a frag."""
    sc = {slot: [0, 0] for slot in fighters}
    for k in KILLS:
        if k.t > t:
            break
        sc[k.victim][1] += 1
        if k.killer is None:
            sc[k.victim][0] -= 1
        else:
            sc[k.killer][0] += 1
    return {s: (max(f, 0), d) for s, (f, d) in sc.items()}


# --------------------------------------------------------------------------
# Type & drawing helpers
# --------------------------------------------------------------------------
@lru_cache(maxsize=128)
def sans(size: int, weight: int = 500) -> ImageFont.FreeTypeFont:
    f = ImageFont.truetype(str(FONTS / "figtree-latin.woff2"), size=size)
    f.set_variation_by_axes([weight])
    return f


@lru_cache(maxsize=32)
def serif(size: int, italic: bool = False) -> ImageFont.FreeTypeFont:
    name = "newsreader-400-italic.woff2" if italic else "newsreader-500.woff2"
    return ImageFont.truetype(str(FONTS / name), size=size)


@lru_cache(maxsize=32)
def mono(size: int, weight: int = 400) -> ImageFont.FreeTypeFont:
    name = "ibm-plex-mono-500.woff2" if weight >= 500 else "ibm-plex-mono-400.woff2"
    return ImageFont.truetype(str(FONTS / name), size=size)


@lru_cache(maxsize=8)
def knot(size: int, color: tuple[int, int, int] = LEAF) -> Image.Image:
    mark = Image.open(BRAND / "notorganic-knot.png").convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    solid = Image.new("RGBA", mark.size, (*color, 255))
    solid.putalpha(mark.getchannel("A"))
    return solid


def rgba(c: tuple[int, int, int], a: float) -> tuple[int, int, int, int]:
    return (c[0], c[1], c[2], int(255 * a))


def shadowed_panel(
    size: tuple[int, int], radius: int, fill: tuple[int, int, int, int], shadow: int = 18
) -> Image.Image:
    """A rounded panel with a soft, offset shadow (elevation, not a halo)."""
    w, h = size
    pad = shadow * 2
    img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle(
        (pad, pad + shadow // 2, pad + w, pad + h + shadow // 2), radius, fill=(0, 0, 0, 120)
    )
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(shadow)))
    ImageDraw.Draw(img).rounded_rectangle((pad, pad, pad + w, pad + h), radius, fill=fill)
    return img


def wrap_rich(text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[list[tuple[str, bool]]]:
    """Word-wrap text where *stars* mark highlighted words. Returns lines of (word, hi)."""
    words: list[tuple[str, bool]] = []
    hi = False
    for raw in text.split(" "):
        w = raw
        start = w.startswith("*")
        if start:
            hi = True
            w = w[1:]
        end = w.endswith("*")
        if end:
            w = w[:-1]
        words.append((w, hi))
        if end:
            hi = False
    lines: list[list[tuple[str, bool]]] = [[]]
    space = font.getlength(" ")
    cur = 0.0
    for w, h in words:
        wl = font.getlength(w)
        if lines[-1] and cur + space + wl > max_w:
            lines.append([])
            cur = 0.0
        cur += (space if lines[-1] else 0) + wl
        lines[-1].append((w, h))
    return lines


def draw_rich(  # noqa: PLR0917
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    lines: list[list[tuple[str, bool]]],
    font: ImageFont.FreeTypeFont,
    line_h: float,
    color: tuple[int, int, int] = INK,
    hi_color: tuple[int, int, int] = LEAF,
    align: str = "left",
    width: float = 0,
) -> None:
    x0, y = xy
    space = font.getlength(" ")
    for line in lines:
        lw = sum(font.getlength(w) for w, _ in line) + space * (len(line) - 1)
        x = x0 + (width - lw) / 2 if align == "center" else x0
        for w, h in line:
            draw.text((x, y), w, font=font, fill=hi_color if h else color)
            x += font.getlength(w) + space
        y += line_h


def text_block_size(
    lines: list[list[tuple[str, bool]]], font: ImageFont.FreeTypeFont, line_h: float
) -> tuple[int, int]:
    space = font.getlength(" ")
    w = max((sum(font.getlength(x) for x, _ in ln) + space * (len(ln) - 1)) for ln in lines)
    return int(w), int(line_h * len(lines))


def ease_out(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def with_alpha(img: Image.Image, a: float) -> Image.Image:
    if a >= 0.999:
        return img
    out = img.copy()
    out.putalpha(out.getchannel("A").point(lambda v: int(v * a)))
    return out


# --------------------------------------------------------------------------
# Edit decision list
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Caption:
    start: float  # seconds on the output timeline
    end: float
    text: str


@dataclass(frozen=True)
class Shot:
    src_in: float  # demo seconds
    src_out: float
    label: str = ""  # whose camera

    @property
    def dur(self) -> float:
        return self.src_out - self.src_in


@dataclass
class Edit:
    shots: list[Shot]
    captions: list[Caption]
    stats_s: float = 5.0
    end_s: float = 3.2
    hud: bool = True
    cards: bool = True
    _starts: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        t = 0.0
        for s in self.shots:
            self._starts.append(t)
            t += s.dur

    @property
    def play_s(self) -> float:
        return sum(s.dur for s in self.shots)

    @property
    def total_s(self) -> float:
        return self.play_s + ((self.stats_s + self.end_s) if self.cards else 0.0)

    def locate(self, t: float) -> tuple[int, float] | None:
        """Map output time to (shot index, demo time)."""
        for i, (s, st) in enumerate(zip(self.shots, self._starts, strict=True)):
            if st <= t < st + s.dur:
                return i, s.src_in + (t - st)
        return None


def social_edit(f: dict[int, Fighter]) -> Edit:
    lw, cot = f[0], f[3]
    shots = [
        Shot(0.5, 11.3, "Loopwork Auto-k"),
        Shot(12.2, 16.6, "Mammoth-27B"),
        Shot(19.6, 22.8, "GPT-OSS-120B CoT"),
        Shot(27.4, 32.6, "Loopwork Auto-k"),
    ]
    starts = [0.0]
    for s in shots[:-1]:
        starts.append(starts[-1] + s.dur)
    caps = [
        Caption(0.15, 3.4, "Four AI models. One real *Quake III* match."),
        Caption(3.6, 7.2, "*Loopwork* decides how long to think: one loop when it’s easy, up to four when it isn’t."),
        Caption(
            7.4,
            starts[1] - 0.1,
            f"Its average decision: *{lw.latency_ms:.0f}\u00a0ms.* The chain-of-thought model’s: *{cot.latency_ms / 1000:.2f}\u00a0s.*",
        ),
        Caption(starts[1] + 0.15, starts[2] - 0.1, "*Baseten Mammoth-27B* takes the first frag, on Loopwork."),
        Caption(
            starts[2] + 0.15,
            starts[3] - 0.1,
            f"At {cot.latency_ms / 1000:.1f}\u00a0s per decision, *GPT-OSS-120B* falls into the void.",
        ),
        Caption(starts[3] + 0.15, starts[3] + shots[3].dur - 0.1, "*Loopwork* answers with a rocket on Joey-2B."),
    ]
    return Edit(shots=shots, captions=caps)


def space_edit() -> Edit:
    return Edit(shots=[Shot(0.0, 35.8)], captions=[], cards=False)


# --------------------------------------------------------------------------
# Layout per aspect
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Layout:
    key: str
    w: int
    h: int
    game: tuple[int, int, int, int]  # x, y, w, h of the gameplay window
    game_radius: int
    cap_box: tuple[int, int, int]  # x, y, max width (caption anchor)
    cap_size: int
    cap_center: bool
    cap_panel: bool
    board: tuple[int, int, int]  # x, y, width
    board_cols: int
    bug: tuple[int, int]
    scale: float  # UI scale relative to 1080p


LAYOUTS = {
    "16x9": Layout(
        "16x9",
        1920,
        1080,
        (0, 0, 1920, 1080),
        0,
        (160, 1080 - 96, 1600),
        46,
        True,
        True,
        (1920 - 48 - 540, 40, 540),
        1,
        (48, 40),
        1.0,
    ),
    "9x16": Layout(
        "9x16",
        1080,
        1920,
        (0, 590, 1080, 760),
        0,
        (72, 300, 920),
        62,
        False,
        False,
        (40, 1372, 1000),
        2,
        (72, 196),
        1.25,
    ),
    "4x5": Layout(
        "4x5", 1080, 1350, (0, 286, 1080, 720), 0, (60, 104, 960), 46, False, False, (40, 1032, 1000), 2, (60, 40), 1.1
    ),
    "space": Layout(
        "space", 1280, 720, (0, 0, 1280, 720), 0, (0, 0, 0), 0, True, True, (1280 - 28 - 380, 24, 380), 1, (28, 24), 0.7
    ),
}


def background(lay: Layout) -> Image.Image:
    """Forest ground with a soft top-down light, used outside the gameplay window."""
    bg = Image.new("RGB", (lay.w, lay.h), PAGE)
    glow = Image.new("L", (lay.w, lay.h), 0)
    ImageDraw.Draw(glow).ellipse((-lay.w * 0.3, -lay.h * 0.55, lay.w * 1.3, lay.h * 0.5), fill=60)
    glow = glow.filter(ImageFilter.GaussianBlur(lay.w // 6))
    lit = Image.new("RGB", (lay.w, lay.h), (36, 62, 45))
    bg.paste(lit, (0, 0), glow)
    deep = Image.new("L", (lay.w, lay.h), 0)
    ImageDraw.Draw(deep).rectangle((0, int(lay.h * 0.75), lay.w, lay.h), fill=90)
    deep = deep.filter(ImageFilter.GaussianBlur(lay.h // 8))
    bg.paste(Image.new("RGB", (lay.w, lay.h), PAGE_DEEP), (0, 0), deep)
    return bg.convert("RGBA")


@lru_cache(maxsize=8)
def brand_bug(scale: float, on_video: bool) -> Image.Image:
    s = scale
    mark = knot(int(40 * s))
    f1, f2 = sans(int(26 * s), 700), sans(int(19 * s), 500)
    t1, t2 = "Loopwork", "Not Organic Research"
    w = int(40 * s + 12 * s + max(f1.getlength(t1), f2.getlength(t2)) + (32 * s if on_video else 0))
    h = int(56 * s)
    pad = int(14 * s) if on_video else 0
    img = Image.new("RGBA", (w + pad, h + pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if on_video:
        d.rounded_rectangle((0, 0, w + pad - 1, h + pad - 1), int(18 * s), fill=rgba(PAGE, 0.78))
    ox, oy = pad // 2 + int(8 * s if on_video else 0), pad // 2
    img.alpha_composite(mark, (ox, oy + (h - mark.height) // 2))
    tx = ox + mark.width + int(12 * s)
    d.text((tx, oy + int(3 * s)), t1, font=f1, fill=INK)
    d.text((tx, oy + int(31 * s)), t2, font=f2, fill=INK_SOFT)
    return img


_TINY = {0: "Loopwork", 1: "Mammoth-27B", 2: "Joey-2B", 3: "GPT-OSS CoT"}


def scoreboard(lay: Layout, f: dict[int, Fighter], score: dict[int, tuple[int, int]]) -> Image.Image:
    s = lay.scale
    order = sorted(f.values(), key=lambda x: (-score[x.slot][0], score[x.slot][1], x.slot))
    cols = lay.board_cols
    bw = lay.board[2]
    row_h = int(46 * s)
    rows = (len(order) + cols - 1) // cols
    head_h = int(38 * s)
    pad = int(18 * s)
    h = pad * 2 + head_h + rows * row_h
    panel = shadowed_panel((bw, h), int(20 * s), rgba(PAGE, 0.88), shadow=int(14 * s))
    off = int(28 * s)
    d = ImageDraw.Draw(panel)
    fx, fy = off + pad, off + pad
    right = off + bw - pad
    rule = rgba(mix(INK, PAGE, 0.14), 0.88)
    hf, lf = sans(int(18 * s), 600), sans(int(15 * s), 500)
    d.text((fx, fy + head_h * 0.35), "Live match", font=hf, fill=INK_SOFT, anchor="lm")
    col_w = (bw - pad * 2) / cols
    # right-anchored numeric columns (single-column board)
    c_lat, c_d, c_f = right, right - int(132 * s), right - int(196 * s)
    if cols == 1:
        for x, lab in ((c_f, "F"), (c_d, "D"), (c_lat, "avg decision")):
            d.text((x, fy + head_h * 0.35), lab, font=lf, fill=INK_MUTED, anchor="rm")
    else:
        d.text((right, fy + head_h * 0.35), "frags–deaths · avg decision", font=lf, fill=INK_MUTED, anchor="rm")
    for i, fi in enumerate(order):
        c, r = i % cols, i // cols
        x = fx + c * col_w
        y = fy + head_h + r * row_h
        if cols == 1:
            d.line((fx, y, right, y), fill=rule, width=1)
        sw = int(12 * s)
        cy = y + row_h / 2
        d.rounded_rectangle((x, cy - sw / 2, x + sw, cy + sw / 2), int(3 * s), fill=fi.color)
        fr, de = score[fi.slot]
        lat_col = CLAY if fi.latency_ms > 500 else INK_SOFT
        if cols == 1:
            d.text((x + sw + int(12 * s), cy), fi.short, font=sans(int(22 * s), 650), fill=INK, anchor="lm")
            mf = mono(int(21 * s), 500)
            d.text((c_f, cy), str(fr), font=mf, fill=INK, anchor="rm")
            d.text((c_d, cy), str(de), font=mf, fill=INK_MUTED, anchor="rm")
            d.text((c_lat, cy), f"{fi.latency_ms:,.0f} ms", font=mono(int(19 * s)), fill=lat_col, anchor="rm")
        else:
            d.text(
                (x + sw + int(10 * s), cy),
                _TINY.get(fi.slot, fi.short),
                font=sans(int(21 * s), 650),
                fill=INK,
                anchor="lm",
            )
            rx = x + col_w - (int(14 * s) if c == 0 else 0)
            d.text((rx, cy), f"{fr}–{de} · {fi.latency_ms:,.0f} ms", font=mono(int(18 * s)), fill=lat_col, anchor="rm")
    return panel


@lru_cache(maxsize=64)
def caption_layer(lay_key: str, text: str) -> Image.Image:
    lay = LAYOUTS[lay_key]
    x, y, maxw = lay.cap_box
    font = sans(lay.cap_size, 650)
    lh = lay.cap_size * 1.22
    inner = maxw - (64 if lay.cap_panel else 0)
    lines = wrap_rich(text, font, inner)
    tw, th = text_block_size(lines, font, lh)
    img = Image.new("RGBA", (lay.w, lay.h), (0, 0, 0, 0))
    if lay.cap_panel:
        pw, ph = tw + 64, th + 40
        px = (lay.w - pw) // 2
        py = y - ph
        panel = shadowed_panel((pw, ph), 22, rgba(PAGE, 0.9), shadow=16)
        img.alpha_composite(panel, (px - 32, py - 32))
        draw_rich(ImageDraw.Draw(img), (px + 32, py + 18), lines, font, lh)
    else:
        draw_rich(ImageDraw.Draw(img), (x, y), lines, font, lh)
    return img


def kill_toast(lay: Layout, k: Kill, f: dict[int, Fighter]) -> Image.Image:
    s = lay.scale
    fn, fw = sans(int(21 * s), 650), sans(int(19 * s), 500)
    vic = f[k.victim]
    parts: list[tuple[str, ImageFont.FreeTypeFont, tuple[int, int, int], tuple[int, int, int] | None]] = []
    if k.killer is None:
        parts = [(vic.short, fn, INK, vic.color), (k.weapon, fw, INK_MUTED, None)]
    else:
        kil = f[k.killer]
        parts = [
            (kil.short, fn, INK, kil.color),
            ("fragged", fw, INK_MUTED, None),
            (vic.short, fn, INK, vic.color),
            (f"· {k.weapon}", fw, INK_MUTED, None),
        ]
    gap = int(10 * s)
    sw = int(10 * s)
    w = sum(p[1].getlength(p[0]) + (sw + gap if p[3] else 0) for p in parts) + gap * (len(parts) - 1) + int(36 * s)
    h = int(46 * s)
    panel = shadowed_panel((int(w), h), int(14 * s), rgba(PAGE, 0.9), shadow=int(10 * s))
    off = int(20 * s)
    d = ImageDraw.Draw(panel)
    x = off + int(18 * s)
    for text, font, col, swc in parts:
        if swc:
            d.rounded_rectangle((x, off + h / 2 - sw / 2, x + sw, off + h / 2 + sw / 2), int(3 * s), fill=swc)
            x += sw + gap
        d.text((x, off + h / 2), text, font=font, fill=col, anchor="lm")
        x += font.getlength(text) + gap
    return panel


def camera_chip(lay: Layout, label: str) -> Image.Image:
    s = lay.scale
    f = sans(int(19 * s), 600)
    txt = f"Camera · {label}"
    w = int(f.getlength(txt) + 36 * s)
    h = int(38 * s)
    panel = shadowed_panel((w, h), int(19 * s), rgba(PAGE, 0.8), shadow=int(8 * s))
    off = int(16 * s)
    ImageDraw.Draw(panel).text((off + int(18 * s), off + h / 2), txt, font=f, fill=INK_SOFT, anchor="lm")
    return panel


# --------------------------------------------------------------------------
# Cards
# --------------------------------------------------------------------------
def mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    """Solid blend of ``a`` into ``b`` (ImageDraw replaces alpha instead of blending)."""
    return (round(b[0] + (a[0] - b[0]) * t), round(b[1] + (a[1] - b[1]) * t), round(b[2] + (a[2] - b[2]) * t))


CARD_SCALE = {"16x9": 1.45, "9x16": 1.55, "4x5": 1.15, "space": 1.0}


def stats_card(lay: Layout, f: dict[int, Fighter], p: float) -> Image.Image:
    """Decisions made in the same 36 s, bars growing in with ``p`` in [0, 1.6]."""
    img = background(lay)
    portrait = lay.h > lay.w
    s = CARD_SCALE[lay.key]
    mx = int(150 if lay.key == "16x9" else 64 * s)
    cw = lay.w - mx * 2
    layer = Image.new("RGBA", (lay.w, lay.h * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    title = "Same 36 seconds. *Very different* thinking budgets."
    tf = serif(int(60 * s))
    lines = wrap_rich(title, tf, cw)
    draw_rich(d, (mx, 0), lines, tf, 68 * s, hi_color=LEAF)
    y = len(lines) * 68 * s + 40 * s
    d.text((mx, y), "Decisions made in the match", font=sans(int(24 * s), 600), fill=INK_SOFT)
    y += 48 * s
    order = sorted(f.values(), key=lambda x: -x.decisions)
    top = max(x.decisions for x in order)
    track = mix(INK, PAGE, 0.08)
    bh = int(22 * s)
    for i, fi in enumerate(order):
        pp = ease_out((p - i * 0.08) / 0.6)
        lat = f"{fi.latency_ms:,.0f} ms avg"
        lat_col = CLAY if fi.latency_ms > 500 else INK_MUTED
        if portrait:
            d.text((mx, y), fi.short, font=sans(int(25 * s), 650), fill=INK)
            d.text((mx + cw, y + 3 * s), lat, font=mono(int(20 * s)), fill=lat_col, anchor="ra")
            y += 40 * s
            bx, bw_full = mx, cw - int(90 * s)
        else:
            d.text((mx, y + bh / 2), fi.short, font=sans(int(25 * s), 650), fill=INK, anchor="lm")
            bx = mx + int(270 * s)
            bw_full = cw - int(270 * s) - int(300 * s)
            d.text((mx + cw, y + bh / 2), lat, font=mono(int(20 * s)), fill=lat_col, anchor="rm")
        d.rounded_rectangle((bx, y, bx + bw_full, y + bh), bh // 2, fill=track)
        bw = max(bh, int(bw_full * fi.decisions / top * pp))
        d.rounded_rectangle((bx, y, bx + bw, y + bh), bh // 2, fill=fi.color)
        d.text(
            (bx + bw_full + 16 * s, y + bh / 2),
            f"{round(fi.decisions * pp)}",
            font=mono(int(24 * s), 500),
            fill=INK,
            anchor="lm",
        )
        y += bh + (30 if portrait else 26) * s
    y += 22 * s
    win = max(f.values(), key=lambda x: (x.frags, -x.deaths))
    lw = f[0]
    ratio = lw.decisions / max(1, win.decisions)
    verdict = f"*{win.short}* won this one, {win.frags}–{win.deaths}. Loopwork went {lw.frags}–{lw.deaths} and made {ratio:.1f}× as many decisions."
    vf = sans(int(28 * s), 550)
    vl = wrap_rich(verdict, vf, cw)
    vlayer = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    draw_rich(ImageDraw.Draw(vlayer), (mx, y), vl, vf, 40 * s, color=INK_SOFT, hi_color=SUN)
    layer.alpha_composite(with_alpha(vlayer, ease_out((p - 0.45) / 0.4)))
    content_h = int(y + len(vl) * 40 * s)
    oy = (lay.h - content_h) // 2 - (int(40 * s) if portrait else 0)
    img.alpha_composite(layer.crop((0, 0, lay.w, content_h)), (0, max(oy, int(lay.bug[1] + 90))))
    img.alpha_composite(brand_bug(lay.scale, False), lay.bug)
    return img


def end_card(lay: Layout, p: float) -> Image.Image:
    img = background(lay)
    d = ImageDraw.Draw(img)
    s = {"16x9": 1.2, "9x16": 1.35, "4x5": 1.05}.get(lay.key, 1.0)
    a = ease_out(p / 0.35)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    mk = knot(int(150 * s))
    cy = lay.h // 2 - int(150 * s)
    layer.alpha_composite(mk, ((lay.w - mk.width) // 2, cy - mk.height // 2 - int(30 * s)))
    t1 = "Looping, fast and slow"
    size = int(84 * s)
    while serif(size).getlength(t1) > lay.w - 96 and size > 40:
        size -= 2
    ld.text((lay.w / 2, cy + int(120 * s)), t1, font=serif(size), fill=INK, anchor="mm")
    sub = "A looped model that decides how long to think."
    sf = sans(int(32 * s), 500)
    if sf.getlength(sub) > lay.w - 120:
        sf = sans(int(27 * s), 500)
    ld.text((lay.w / 2, cy + int(200 * s)), sub, font=sf, fill=INK_SOFT, anchor="mm")
    cta = "Play the demo and read the proposal"
    ld.text((lay.w / 2, cy + int(300 * s)), cta, font=sans(int(28 * s), 600), fill=INK, anchor="mm")
    uf = mono(int(26 * s), 500)
    if uf.getlength(SPACE_URL) > lay.w - 100:
        uf = mono(int(22 * s), 500)
    uw = uf.getlength(SPACE_URL) + 48 * s
    ux0 = (lay.w - uw) / 2
    uy = cy + int(342 * s)
    ld.rounded_rectangle((ux0, uy, ux0 + uw, uy + int(58 * s)), int(29 * s), fill=LEAF)
    ld.text((lay.w / 2, uy + int(29 * s)), SPACE_URL, font=uf, fill=(16, 37, 25), anchor="mm")
    ld.text(
        (lay.w / 2, uy + int(130 * s)), "Not Organic Research", font=sans(int(22 * s), 600), fill=INK_MUTED, anchor="mm"
    )
    img.alpha_composite(with_alpha(layer, a))
    _ = d
    return img


# --------------------------------------------------------------------------
# Frame pipeline
# --------------------------------------------------------------------------
def _ffmpeg_with_x264() -> list[str]:
    sys_ff = shutil.which("ffmpeg") or "ffmpeg"
    ok = subprocess.run(
        [
            sys_ff,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.1",
            "-c:v",
            "libx264",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if ok.returncode == 0:
        return [sys_ff]
    return ["flatpak", "run", f"--filesystem={REPO}", "--filesystem=/tmp", "--command=ffmpeg", "com.obsproject.Studio"]


def source_frames(path: Path, w: int, h: int, fps: int = FPS) -> Iterator[Image.Image]:
    """Decode the program feed (H.264) at ``w``x``h``; system ffmpeg on Fedora can't, the OBS one can."""
    ff = _ffmpeg_with_x264()
    proc = subprocess.Popen(
        [
            *ff,
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"fps={fps},scale={w}:{h}:flags=lanczos",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    n = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                break
            yield Image.frombuffer("RGB", (w, h), buf, "raw", "RGB", 0, 1)
    finally:
        proc.stdout.close()
        proc.wait()


def crop_cover(frame: Image.Image, w: int, h: int, focus_x: float = 0.5) -> Image.Image:
    sw, sh = frame.size
    scale = max(w / sw, h / sh)
    rw, rh = int(sw * scale + 0.5), int(sh * scale + 0.5)
    img = frame.resize((rw, rh), Image.Resampling.LANCZOS) if (rw, rh) != frame.size else frame
    x0 = int((rw - w) * focus_x)
    y0 = (rh - h) // 2
    return img.crop((x0, y0, x0 + w, y0 + h))


def render(aspect: str, out: Path, *, source: Path = SOURCE, edit: Edit | None = None, webm: bool = False) -> Path:
    lay = LAYOUTS[aspect]
    f = load_fighters()
    ed = edit or (space_edit() if aspect == "space" else social_edit(f))
    fps = 30 if aspect == "space" else FPS
    total_frames = round(ed.total_s * fps)
    bg = background(lay)
    bug = brand_bug(lay.scale, aspect in ("16x9", "space"))

    out.parent.mkdir(parents=True, exist_ok=True)
    master = REPO / "build" / "broadcast" / f"{out.stem}_master.webm"
    master.parent.mkdir(parents=True, exist_ok=True)
    if webm:
        enc = [shutil.which("ffmpeg") or "ffmpeg"]
        codec = [
            "-c:v",
            "libvpx-vp9",
            # Near-lossless intermediate; `_vp9_two_pass` makes the shipped file.
            "-b:v",
            "0",
            "-crf",
            "18",
            "-row-mt",
            "1",
            "-deadline",
            "good",
            "-cpu-used",
            "2",
            "-pix_fmt",
            "yuv420p",
        ]
        audio: list[str] = ["-an"]
        inputs: list[str] = []
    else:
        enc = _ffmpeg_with_x264()
        codec = [
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "17",
            "-profile:v",
            "high",
            "-level",
            "4.2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
        # Some feeds (Instagram, LinkedIn) are happier with an audio stream; the OBS
        # ffmpeg has no lavfi, so make 60 s of silence with the system one.
        silence = REPO / "build" / "broadcast" / "silence.wav"
        if not silence.is_file():
            silence.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    shutil.which("ffmpeg") or "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=channel_layout=stereo:sample_rate=48000",
                    "-t",
                    "60",
                    str(silence),
                ],
                check=True,
            )
        inputs = ["-i", str(silence)]
        audio = ["-c:a", "aac", "-b:a", "96k", "-shortest"]
    cmd = [
        *enc, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{lay.w}x{lay.h}", "-r", str(fps), "-i", "-",
        *inputs, *codec, *audio, str(master if webm else out),
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    gx, gy, gw, gh = lay.game
    focus = 0.5
    src_iter = source_frames(source, SRC_W, SRC_H, fps)
    src_t = -1.0 / fps
    cur_src: Image.Image | None = None
    board_cache: dict[tuple[tuple[int, tuple[int, int]], ...], Image.Image] = {}
    toast_cache: dict[int, Image.Image] = {}
    chip_cache: dict[str, Image.Image] = {}
    game_mask = None
    if lay.game_radius:
        game_mask = Image.new("L", (gw, gh), 0)
        ImageDraw.Draw(game_mask).rounded_rectangle((0, 0, gw - 1, gh - 1), lay.game_radius, fill=255)

    for i in range(total_frames):
        t = i / fps
        loc = ed.locate(t)
        if loc is not None:
            shot_i, st = loc
            while src_t + 1e-6 < st - 0.5 / fps:
                nxt = next(src_iter, None)
                if nxt is None:
                    break
                cur_src = nxt
                src_t += 1.0 / fps
            frame = bg.copy() if aspect in ("9x16", "4x5") else Image.new("RGBA", (lay.w, lay.h))
            if cur_src is not None:
                g = crop_cover(cur_src, gw, gh, focus).convert("RGBA")
                frame.paste(g, (gx, gy), game_mask)
            # shot-in flash-free dip: 6 frames ease from 70% to 100% at each cut
            if ed.shots and shot_i > 0 and (t - ed._starts[shot_i]) < 0.1:
                k = (t - ed._starts[shot_i]) / 0.1
                frame = Image.blend(Image.new("RGBA", frame.size, (*PAGE_DEEP, 255)), frame, 0.6 + 0.4 * k)
            if ed.hud:
                frame.alpha_composite(bug, lay.bug)
                sc = score_at(st, f)
                key = tuple(sorted(sc.items()))
                if key not in board_cache:
                    board_cache[key] = scoreboard(lay, f, sc)
                b = board_cache[key]
                off = int(28 * lay.scale)
                frame.alpha_composite(b, (lay.board[0] - off, lay.board[1] - off))
                # kill toasts: 3.2 s after each kill that happens on screen
                ty = lay.board[1] + b.height - off * 2 + int(14 * lay.scale)
                for ki, k in enumerate(KILLS):
                    age = st - k.t
                    if 0 <= age < 3.2:
                        if ki not in toast_cache:
                            toast_cache[ki] = kill_toast(lay, k, f)
                        tst = toast_cache[ki]
                        a = ease_out(age / 0.25) * (1 - ease_out((age - 2.8) / 0.4))
                        toff = int(20 * lay.scale)
                        tx = (
                            lay.board[0] + lay.board[2] - tst.width + toff
                            if aspect in ("16x9", "space")
                            else (lay.w - tst.width) // 2 + toff
                        )
                        tyy = ty if aspect in ("16x9", "space") else gy + int(18 * lay.scale)
                        frame.alpha_composite(
                            with_alpha(tst, a), (tx - toff, tyy - toff + int((1 - ease_out(age / 0.25)) * 8))
                        )
                        ty += tst.height - toff
                # camera chip on social cuts
                label = ed.shots[shot_i].label
                if label and aspect != "space":
                    chip = chip_cache.get(label) or camera_chip(lay, label)
                    chip_cache[label] = chip
                    coff = int(16 * lay.scale)
                    if aspect == "16x9":
                        cx, cy = lay.bug[0] - coff, lay.bug[1] + bug.height + int(10 * lay.scale) - coff
                    else:
                        cx, cy = gx + int(20 * lay.scale) - coff, gy + gh - chip.height + coff - int(20 * lay.scale)
                    frame.alpha_composite(chip, (cx, cy))
            if aspect in ("9x16", "4x5"):
                frame.alpha_composite(bug, lay.bug) if not ed.hud else None
        else:
            tc = t - ed.play_s
            if tc < ed.stats_s:
                frame = stats_card(lay, f, tc / ed.stats_s * 1.6)
            else:
                frame = end_card(lay, (tc - ed.stats_s) / ed.end_s)
            if tc < 0.25:  # crossfade from the last gameplay frame
                pass
        for cap in ed.captions:
            if cap.start <= t < cap.end:
                layer = caption_layer(lay.key, cap.text)
                a = ease_out((t - cap.start) / 0.22) * (1 - ease_out((t - (cap.end - 0.2)) / 0.2))
                frame.alpha_composite(with_alpha(layer, a), (0, int((1 - ease_out((t - cap.start) / 0.22)) * 10)))
        proc.stdin.write(frame.convert("RGB").tobytes())

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed for {aspect}")
    if webm:
        _vp9_two_pass(master, out)
    return out


def _vp9_two_pass(src: Path, out: Path, kbps: int = 1300) -> Path:
    """Two-pass VP9 for the Space cut.

    The Space ships through the Halo sync, which caps each file at 9.5 MB. A single
    constrained-quality pass at that size smears Quake's floor textures; two passes
    with alt-ref frames keep them sharp at about 6 MB for 36 s of 720p30.
    """
    ff = shutil.which("ffmpeg") or "ffmpeg"
    log = out.with_suffix(".vp9log")
    common = [
        "-c:v", "libvpx-vp9", "-b:v", f"{kbps}k", "-maxrate", f"{kbps * 14 // 10}k", "-minrate", f"{kbps // 2}k",
        "-row-mt", "1", "-tile-columns", "2", "-auto-alt-ref", "1", "-lag-in-frames", "25",
        "-pix_fmt", "yuv420p", "-an", "-passlogfile", str(log), "-deadline", "good",
    ]  # fmt: skip
    subprocess.run(
        [ff, "-v", "error", "-y", "-i", str(src), *common, "-pass", "1", "-cpu-used", "4", "-f", "null", "-"],
        check=True,
    )
    subprocess.run(
        [ff, "-v", "error", "-y", "-i", str(src), *common, "-pass", "2", "-cpu-used", "1", str(out)], check=True
    )
    for f in log.parent.glob(f"{log.name}*"):
        f.unlink()
    return out


def still(frame_t: float, out: Path, w: int, h: int, *, title: str, kicker_free_sub: str) -> Path:
    """Social card: a real gameplay frame under a forest gradient, title in Newsreader."""
    src = None
    for i, fr in enumerate(source_frames(SOURCE, SRC_W, SRC_H, 10)):
        if i >= int(frame_t * 10):
            src = fr
            break
    assert src is not None
    img = crop_cover(src, w, h, 0.62).convert("RGBA")
    shade = Image.new("L", (w, h), 0)
    sd = ImageDraw.Draw(shade)
    for x in range(w):
        sd.line((x, 0, x, h), fill=int(235 * max(0.0, 1 - x / (w * 0.78)) ** 1.1))
    img.paste(Image.new("RGBA", (w, h), (*PAGE_DEEP, 255)), (0, 0), shade)
    d = ImageDraw.Draw(img)
    s = min(w / 1200, h / 630)
    m = int(64 * s)
    img.alpha_composite(brand_bug(s * 1.05, False), (m, m))
    tf = serif(int(92 * s))
    lines = wrap_rich(title, tf, int(w * 0.58))
    ty = h - m - int(len(lines) * 96 * s) - int(84 * s)
    draw_rich(d, (m, ty), lines, tf, 96 * s, hi_color=LEAF)
    d.text((m, h - m - int(40 * s)), kicker_free_sub, font=sans(int(30 * s), 550), fill=INK_SOFT)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out, optimize=True)
    return out


def render_all(out_dir: Path = REPO / "media") -> list[Path]:
    made = [
        render("16x9", out_dir / "video" / "loopwork-16x9.mp4"),
        render("9x16", out_dir / "video" / "loopwork-9x16.mp4"),
        render("4x5", out_dir / "video" / "loopwork-4x5.mp4"),
        render("space", REPO / "space" / "assets" / "quake_arena_demo.webm", webm=True),
    ]
    title = "Looping, *fast* and slow"
    sub = "Four AI models, one real Quake III match"
    for name, (w, h) in {
        "og-1200x630": (1200, 630),
        "x-1600x900": (1600, 900),
        "linkedin-1200x627": (1200, 627),
        "youtube-thumb-1280x720": (1280, 720),
        "square-1080": (1080, 1080),
    }.items():
        made.append(still(30.1, out_dir / "images" / f"{name}.png", w, h, title=title, kicker_free_sub=sub))
    stats = out_dir / "images" / "match-stats-1920x1080.png"
    stats_card(LAYOUTS["16x9"], load_fighters(), 1.6).convert("RGB").save(stats, optimize=True)
    made.append(stats)
    return made


if __name__ == "__main__":
    import sys

    which = sys.argv[1:] or ["all"]
    if which == ["all"]:
        for p in render_all():
            print(p)
    else:
        for a in which:
            if a == "stills":
                continue
            ext = "webm" if a == "space" else "mp4"
            dest = (
                REPO / "space" / "assets" / "quake_arena_demo.webm"
                if a == "space"
                else REPO / "media" / "video" / f"loopwork-{a}.{ext}"
            )
            print(render(a, dest, webm=a == "space"))
