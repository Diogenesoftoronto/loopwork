"""Broadcast 1280x720 HD MP4 & WebM highlight-reel generator for Quake Multi-Model Deathmatch.

Streams RGB24 frames rendered via Pillow (3D first-person raycasted Quake POV + overhead DM4 radar
+ live 4-model `/v1/systemone` Choice/Noul/Score/Latency telemetry) directly into `ffmpeg`.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from loopwork.arena.combat import (
    ARENA_H,
    ARENA_W,
    DT,
    PILLARS,
    FighterState,
    QuakeArenaMatch,
    raycast_distance,
)
from loopwork.arena.providers import DecisionProviderRegistry

VIDEO_W = 1280
VIDEO_H = 720

_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_FONT_CANDIDATES_BOLD = (
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Bold.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSansMono[wght].ttf",
)
_FONT_CANDIDATES_REG = (
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSansMono[wght].ttf",
)


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (size, bold)
    cached = _FONT_CACHE.get(key)
    if cached is not None:
        return cached
    paths = _FONT_CANDIDATES_BOLD if bold else _FONT_CANDIDATES_REG
    for p in paths:
        if Path(p).is_file():
            f = ImageFont.truetype(p, size=size)
            _FONT_CACHE[key] = f
            return f
    f_def = ImageFont.load_default(size=size)
    _FONT_CACHE[key] = f_def
    return f_def


def _hex_rgb(h: str) -> tuple[int, int, int]:
    s = h.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _dim(rgb: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    return (
        max(0, min(255, int(rgb[0] * factor))),
        max(0, min(255, int(rgb[1] * factor))),
        max(0, min(255, int(rgb[2] * factor))),
    )


def _pick_mp4_encoder_args(ffmpeg_bin: str) -> list[str]:
    candidates = [
        ["-c:v", "libx264", "-preset", "fast", "-crf", "23"],
        ["-c:v", "libsvtav1", "-preset", "10", "-crf", "30"],
        ["-c:v", "mpeg4", "-q:v", "3"],
    ]
    for args in candidates:
        probe = subprocess.run(
            [
                ffmpeg_bin,
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.1:r=10",
                *args,
                "-pix_fmt",
                "yuv420p",
                "-f",
                "mp4",
                "-movflags",
                "frag_keyframe+empty_moov",
                "pipe:1",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return args
    return ["-c:v", "mpeg4", "-q:v", "3"]


def _draw_3d_pov(
    draw: ImageDraw.ImageDraw,
    match: QuakeArenaMatch,
    cam: FighterState,
    box: tuple[int, int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    w = x1 - x0
    h = y1 - y0
    horizon = y0 + int(h * 0.48)

    # Ceiling & gothic floor bands
    draw.rectangle((x0, y0, x1, horizon), fill=(15, 19, 30))
    draw.rectangle((x0, y0, x1, y0 + int(h * 0.22)), fill=(10, 13, 22))
    draw.rectangle((x0, horizon, x1, y1), fill=(26, 24, 28))
    draw.rectangle((x0, horizon + int(h * 0.24), x1, y1), fill=(36, 32, 36))

    fov = 1.12  # ~64 deg
    n_cols = 100
    col_w = w / n_cols
    zbuf = [30.0] * n_cols

    for col in range(n_cols):
        rel = (col / (n_cols - 1)) - 0.5
        ray_ang = cam.angle + rel * fov
        dx, dy = math.cos(ray_ang), math.sin(ray_ang)
        raw_d = raycast_distance(cam.x, cam.y, dx, dy, max_dist=26.0)
        perp_d = max(0.25, raw_d * math.cos(rel * fov))
        zbuf[col] = perp_d
        wall_h = min(h, int((h * 0.92) / perp_d))
        wy0 = max(y0, horizon - wall_h // 2)
        wy1 = min(y1, horizon + wall_h // 2)
        shade = max(0.18, min(1.0, 1.35 / (1.0 + 0.14 * perp_d)))
        # Alternating gothic bronze/slate stone tone
        base_stone = (108, 92, 76) if (col % 2 == 0) else (96, 84, 72)
        cx0 = int(x0 + col * col_w)
        cx1 = int(x0 + (col + 1) * col_w) + 1
        draw.rectangle((cx0, wy0, cx1, wy1), fill=_dim(base_stone, shade))

    # Project sprites (pickups, rockets, enemy fighters) sorted back-to-front
    sprites: list[tuple[float, str, tuple[int, int, int], str]] = []
    for p in match.pickups:
        if not p.ready:
            continue
        col_map = {
            "quad": (56, 189, 248),
            "mega": (34, 197, 94),
            "armor": (239, 68, 68),
            "rail": (45, 212, 191),
            "rocket": (249, 115, 22),
            "lg": (96, 165, 250),
        }
        dx_s, dy_s = p.x - cam.x, p.y - cam.y
        dist = math.hypot(dx_s, dy_s)
        ang_diff = math.atan2(dy_s, dx_s) - cam.angle
        while ang_diff > math.pi:
            ang_diff -= 2 * math.pi
        while ang_diff < -math.pi:
            ang_diff += 2 * math.pi
        if abs(ang_diff) < fov * 0.62 and dist > 0.4:
            sprites.append((dist, f"pickup:{p.kind}", col_map.get(p.kind, (200, 200, 200)), f"{ang_diff:.4f}"))

    for r in match.rockets:
        dx_s, dy_s = r.x - cam.x, r.y - cam.y
        dist = math.hypot(dx_s, dy_s)
        ang_diff = math.atan2(dy_s, dx_s) - cam.angle
        while ang_diff > math.pi:
            ang_diff -= 2 * math.pi
        while ang_diff < -math.pi:
            ang_diff += 2 * math.pi
        if abs(ang_diff) < fov * 0.62 and dist > 0.35:
            sprites.append((dist, "rocket", (251, 146, 60), f"{ang_diff:.4f}"))

    for f in match.fighters:
        if f.slot == cam.slot:
            continue
        dx_s, dy_s = f.x - cam.x, f.y - cam.y
        dist = math.hypot(dx_s, dy_s)
        ang_diff = math.atan2(dy_s, dx_s) - cam.angle
        while ang_diff > math.pi:
            ang_diff -= 2 * math.pi
        while ang_diff < -math.pi:
            ang_diff += 2 * math.pi
        if abs(ang_diff) < fov * 0.60 and dist > 0.35:
            sprites.append((dist, f"bot:{f.name}:{int(f.hp)}", _hex_rgb(f.color_hex), f"{ang_diff:.4f}"))

    sprites.sort(key=lambda item: item[0], reverse=True)
    for dist, kind, rgb, ang_s in sprites:
        ang_diff = float(ang_s)
        sx = int(x0 + (0.5 + ang_diff / fov) * w)
        col_idx = max(0, min(n_cols - 1, int(((sx - x0) / w) * n_cols)))
        if dist > zbuf[col_idx] + 0.35:
            continue
        if kind.startswith("bot:"):
            _, bname, bhp = kind.split(":", 2)
            bh = min(int(h * 0.75), max(16, int((h * 0.74) / dist)))
            bw = max(10, int(bh * 0.52))
            by0 = horizon - int(bh * 0.42)
            by1 = horizon + int(bh * 0.58)
            # Torso + visor + outline
            draw.rectangle((sx - bw // 2, by0, sx + bw // 2, by1), fill=rgb, outline=(15, 23, 42), width=2)
            draw.rectangle(
                (sx - bw // 3, by0 + 3, sx + bw // 3, by0 + max(6, bh // 5)),
                fill=(248, 250, 252),
            )
            if dist < 14.0:
                draw.text((sx - 34, max(y0 + 4, by0 - 15)), f"{bname} ({bhp})", fill=rgb, font=_font(11, bold=True))
        elif kind == "rocket":
            rad = max(4, min(22, int(28 / dist)))
            draw.ellipse((sx - rad, horizon - rad, sx + rad, horizon + rad), fill=(251, 191, 36), outline=rgb, width=2)
        elif kind.startswith("pickup:"):
            pkind = kind.split(":", 1)[1]
            rad = max(5, min(20, int(30 / dist)))
            py = min(y1 - 26, horizon + int(18 / max(0.7, dist)))
            draw.polygon(
                [(sx, py - rad), (sx + rad, py), (sx, py + rad), (sx - rad, py)], fill=rgb, outline=(255, 255, 255)
            )
            if pkind == "quad" and dist < 15.0:
                draw.text((sx - 18, py - rad - 13), "QUAD", fill=(125, 211, 252), font=_font(10, bold=True))

    # First-person weapon barrel & muzzle beam
    cx, cy = x0 + w // 2, horizon
    draw.line((cx - 8, cy, cx + 8, cy), fill=(94, 234, 212), width=1)
    draw.line((cx, cy - 8, cx, cy + 8), fill=(94, 234, 212), width=1)

    gun_rgb = _hex_rgb(cam.color_hex) if cam.quad_timer <= 0 else (56, 189, 248)
    draw.polygon(
        [(cx - 26, y1), (cx + 26, y1), (cx + 11, y1 - 52), (cx - 11, y1 - 52)],
        fill=_dim(gun_rgb, 0.55),
        outline=gun_rgb,
    )
    if cam.weapon_cd > 0.65 and cam.weapon in ("rail", "rocket"):
        beam_c = (45, 212, 191) if cam.weapon == "rail" else (251, 146, 60)
        draw.line((cx, y1 - 52, cx, cy), fill=beam_c, width=3)

    # POV Banner & Quake Bottom Status Bar
    draw.rectangle((x0, y0, x1, y0 + 24), fill=(9, 13, 22))
    q_badge = "  ⚡ 3X QUAD DAMAGE!" if cam.quad_timer > 0 else ""
    draw.text(
        (x0 + 8, y0 + 5),
        f"3D QUAKE POV: {cam.name} [{cam.weapon.upper()}] · k={cam.last_passes} · {cam.last_latency_ms:.0f}ms{q_badge}",
        fill=_hex_rgb(cam.color_hex),
        font=_font(12, bold=True),
    )
    draw.rectangle((x0, y1 - 24, x1, y1), fill=(9, 13, 22))
    draw.text(
        (x0 + 10, y1 - 19),
        f"HP {int(max(0, cam.hp)):3d}   ARMOR {int(cam.armor):3d}   FRAGS {cam.frags:2d}   ACT: {cam.current_action}",
        fill=(226, 232, 240),
        font=_font(12, bold=True),
    )
    draw.rectangle(box, outline=(51, 65, 85), width=2)


def _draw_radar(draw: ImageDraw.ImageDraw, match: QuakeArenaMatch, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    draw.rectangle(box, fill=(10, 15, 26), outline=(51, 65, 85), width=2)

    pad = 12
    sx = (w - 2 * pad) / ARENA_W
    sy = (h - 28 - pad) / ARENA_H
    ox = x0 + pad
    oy = y0 + 24

    draw.text(
        (x0 + 8, y0 + 5),
        "DM4 OVERHEAD TACTICAL RADAR · SOLID = REAL POS · RING = MODEL'S LAGGED SENSORY POS",
        fill=(148, 163, 184),
        font=_font(11, bold=True),
    )

    # Subtle arena grid
    for gx in range(0, int(ARENA_W) + 1, 4):
        px = int(ox + gx * sx)
        draw.line((px, oy, px, int(oy + ARENA_H * sy)), fill=(22, 30, 46), width=1)
    for gy in range(0, int(ARENA_H) + 1, 4):
        py = int(oy + gy * sy)
        draw.line((ox, py, int(ox + ARENA_W * sx), py), fill=(22, 30, 46), width=1)

    # Pillars
    for p in PILLARS:
        px0 = int(ox + (p.x - p.hw) * sx)
        py0 = int(oy + (p.y - p.hh) * sy)
        px1 = int(ox + (p.x + p.hw) * sx)
        py1 = int(oy + (p.y + p.hh) * sy)
        draw.rectangle((px0, py0, px1, py1), fill=(51, 65, 85), outline=(100, 116, 139), width=1)

    # Pickups
    p_colors = {
        "quad": (56, 189, 248),
        "mega": (34, 197, 94),
        "armor": (239, 68, 68),
        "rail": (45, 212, 191),
        "rocket": (249, 115, 22),
        "lg": (96, 165, 250),
    }
    for p in match.pickups:
        px, py = int(ox + p.x * sx), int(oy + p.y * sy)
        c = p_colors.get(p.kind, (203, 213, 225))
        if p.ready:
            draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=c, outline=(255, 255, 255), width=1)
        else:
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline=_dim(c, 0.45), width=1)

    # Beams & explosions
    for b in match.beams:
        bx0, by0 = int(ox + b.x0 * sx), int(oy + b.y0 * sy)
        bx1, by1 = int(ox + b.x1 * sx), int(oy + b.y1 * sy)
        c = _hex_rgb(b.color_hex)
        if b.kind == "explosion":
            draw.ellipse((bx0 - 20, by0 - 20, bx0 + 20, by0 + 20), outline=(251, 146, 60), width=3)
        else:
            w_line = 3 if b.kind == "rail" else 2
            draw.line((bx0, by0, bx1, by1), fill=c, width=w_line)

    # Rockets
    for r in match.rockets:
        rx, ry = int(ox + r.x * sx), int(oy + r.y * sy)
        draw.ellipse((rx - 4, ry - 4, rx + 4, ry + 4), fill=(251, 191, 36), outline=(239, 68, 68))

    # Fighters
    for f in match.fighters:
        fx, fy = int(ox + f.x * sx), int(oy + f.y * sy)
        rgb = _hex_rgb(f.color_hex)
        if f.quad_timer > 0:
            draw.ellipse((fx - 12, fy - 12, fx + 12, fy + 12), outline=(56, 189, 248), width=2)
        draw.ellipse((fx - 8, fy - 8, fx + 8, fy + 8), fill=rgb, outline=(255, 255, 255), width=2)
        ax = int(fx + math.cos(f.angle) * 14)
        ay = int(fy + math.sin(f.angle) * 14)
        draw.line((fx, fy, ax, ay), fill=(255, 255, 255), width=2)
        draw.text((fx + 10, fy - 8), f"{f.name} ({f.frags})", fill=rgb, font=_font(11, bold=True))


def _draw_telemetry_panel(draw: ImageDraw.ImageDraw, match: QuakeArenaMatch, box: tuple[int, int, int, int]) -> None:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=(11, 16, 28), outline=(51, 65, 85), width=2)
    draw.text(
        (x0 + 14, y0 + 10),
        "LIVE /v1/systemone + PYTORCH CLM FIGHTER TELEMETRY",
        fill=(94, 234, 212),
        font=_font(14, bold=True),
    )

    ordered = sorted(match.fighters, key=lambda f: (f.frags, f.damage_dealt), reverse=True)
    cy = y0 + 36
    card_h = 108
    for rank, f in enumerate(ordered, start=1):
        rgb = _hex_rgb(f.color_hex)
        cbox = (x0 + 12, cy, x1 - 12, cy + card_h - 6)
        draw.rectangle(cbox, fill=(17, 24, 39), outline=_dim(rgb, 0.75), width=2)

        mode_tag = "LIVE API" if f.live_api else "TWIN"
        if f.provider_id.startswith("loopwork"):
            mode_tag = f"PYTORCH k={f.last_passes}"
        header = f"#{rank} {f.name}  [{mode_tag}]"
        draw.text((cbox[0] + 10, cy + 7), header, fill=rgb, font=_font(13, bold=True))

        stats_txt = (
            f"FRAGS: {f.frags:2d}  D: {f.deaths:2d}  DMG: {int(f.damage_dealt):4d}  "
            f"HP/ARM: {int(max(0, f.hp)):3d}/{int(f.armor):3d}"
        )
        draw.text((cbox[0] + 275, cy + 8), stats_txt, fill=(226, 232, 240), font=_font(12, bold=True))

        # Choice + top probability bar
        top_p = f.last_probs.get(f.current_action, 0.75)
        draw.text(
            (cbox[0] + 10, cy + 31),
            f"Choice: {f.current_action:<22} ({top_p * 100:4.0f}%)",
            fill=(203, 213, 225),
            font=_font(12),
        )
        bx0, bx1 = cbox[0] + 345, cbox[2] - 14
        draw.rectangle((bx0, cy + 33, bx1, cy + 45), fill=(30, 41, 59))
        fill_w = int((bx1 - bx0) * max(0.04, min(1.0, top_p)))
        draw.rectangle((bx0, cy + 33, bx0 + fill_w, cy + 45), fill=rgb)

        # Latency bar + Noul + Score
        lat_color = (
            (20, 184, 166) if f.last_latency_ms < 60 else ((245, 158, 11) if f.last_latency_ms < 220 else (239, 68, 68))
        )
        draw.text(
            (cbox[0] + 10, cy + 55),
            f"Latency: {f.last_latency_ms:6.1f} ms (avg {f.mean_latency_ms:5.1f} ms)  |  Noul(Safe): {f.last_noul:.2f}  |  Score(Risk): {f.last_score:.1f}/3",
            fill=(148, 163, 184),
            font=_font(11),
        )
        lx0, lx1 = cbox[0] + 10, cbox[2] - 14
        draw.rectangle((lx0, cy + 76, lx1, cy + 86), fill=(30, 41, 59))
        lat_frac = min(1.0, math.log10(max(10.0, f.last_latency_ms)) / 3.2)
        draw.rectangle((lx0, cy + 76, lx0 + int((lx1 - lx0) * lat_frac), cy + 86), fill=lat_color)

        cy += card_h

    # Frag feed box at bottom right
    fbox = (x0 + 12, cy + 2, x1 - 12, y1 - 10)
    draw.rectangle(fbox, fill=(7, 11, 19), outline=(30, 41, 59), width=1)
    draw.text(
        (fbox[0] + 10, fbox[1] + 6),
        "LIVE QUAKE ARENA FRAG & POWERUP FEED",
        fill=(251, 191, 36),
        font=_font(12, bold=True),
    )
    recent = match.frag_feed[-6:] or ["[ 0.0s] Match started in DM4: The Bad Place — Quad spawns in 2.0s!"]
    for idx, line in enumerate(recent):
        draw.text((fbox[0] + 10, fbox[1] + 26 + idx * 20), line[:74], fill=(203, 213, 225), font=_font(11))


def render_match_frame(match: QuakeArenaMatch, *, title: str) -> Image.Image:
    img = Image.new("RGB", (VIDEO_W, VIDEO_H), (6, 9, 16))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle((0, 0, VIDEO_W, 48), fill=(13, 19, 33))
    draw.line((0, 48, VIDEO_W, 48), fill=(20, 184, 166), width=2)
    draw.text((16, 14), title, fill=(248, 250, 252), font=_font(15, bold=True))
    draw.text(
        (VIDEO_W - 350, 15),
        f"LOOPING, FAST AND SLOW  |  CLOCK {match.time_s:5.1f}s",
        fill=(94, 234, 212),
        font=_font(13, bold=True),
    )

    # Active POV follows current match leader (or Loopwork Auto-k at start)
    cam = sorted(match.fighters, key=lambda f: (f.frags, f.slot == 0), reverse=True)[0]
    _draw_3d_pov(draw, match, cam, (14, 58, 634, 410))
    _draw_radar(draw, match, (14, 420, 634, 708))
    _draw_telemetry_panel(draw, match, (644, 58, 1266, 708))
    return img


def record_arena_demo_video(
    registry: DecisionProviderRegistry,
    provider_ids: Sequence[str],
    *,
    duration_s: float = 16.0,
    fps: int = 20,
    mp4_path: Path | None = Path("demos/quake_arena_baseten_vs_loopwork.mp4"),
    webm_path: Path | None = None,
    seed: int = 2026,
    decision_interval_s: float = 1.1,
    allow_twin_fallback: bool = True,
    title: str = "QUAKE ARENA DM4 · LOOPWORK AUTO-K vs BASETEN DECISION MODELS & COT",
) -> dict[str, Any]:
    """Simulate a 4-model Quake Deathmatch and encode MP4 and/or WebM highlight videos via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH")

    match = QuakeArenaMatch(
        registry,
        provider_ids,
        seed=seed,
        decision_interval_s=decision_interval_s,
        allow_twin_fallback=allow_twin_fallback,
    )
    total_ticks = max(1, int(duration_s / DT))
    # DT is 0.05s (20 Hz); render 1 frame every (20 / fps) ticks
    stride = max(1, round((1.0 / DT) / fps))

    procs: list[tuple[Path, subprocess.Popen[bytes]]] = []
    if mp4_path is not None:
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        h264_args = _pick_mp4_encoder_args(ffmpeg_bin)
        p_mp4 = subprocess.Popen(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{VIDEO_W}x{VIDEO_H}",
                "-r",
                str(fps),
                "-i",
                "-",
                *h264_args,
                "-pix_fmt",
                "yuv420p",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE,
        )
        procs.append((mp4_path, p_mp4))

    if webm_path is not None:
        webm_path.parent.mkdir(parents=True, exist_ok=True)
        p_webm = subprocess.Popen(
            [
                ffmpeg_bin,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{VIDEO_W}x{VIDEO_H}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libvpx-vp9",
                "-b:v",
                "650k",
                "-crf",
                "33",
                "-deadline",
                "realtime",
                "-cpu-used",
                "6",
                "-pix_fmt",
                "yuv420p",
                str(webm_path),
            ],
            stdin=subprocess.PIPE,
        )
        procs.append((webm_path, p_webm))

    frames_written = 0
    try:
        for tick_idx in range(total_ticks):
            match.step()
            if tick_idx % stride == 0:
                frame = render_match_frame(match, title=title)
                raw = frame.tobytes()
                for _, proc in procs:
                    assert proc.stdin is not None
                    proc.stdin.write(raw)
                frames_written += 1
    finally:
        for out_path, proc in procs:
            if proc.stdin is not None:
                proc.stdin.close()
            rc = proc.wait(timeout=60)
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc} while encoding {out_path}")

    outputs: dict[str, Any] = {
        "frames": frames_written,
        "duration_s": duration_s,
        "standings": match.standings(),
        "frag_feed": list(match.frag_feed),
    }
    if mp4_path is not None and mp4_path.exists():
        outputs["mp4_path"] = str(mp4_path)
        outputs["mp4_bytes"] = mp4_path.stat().st_size
    if webm_path is not None and webm_path.exists():
        outputs["webm_path"] = str(webm_path)
        outputs["webm_bytes"] = webm_path.stat().st_size
    return outputs
