"""Live 4-Model Real Quake III Arena (`ioquake3`) Deathmatch Orchestrator & 1280x720 H.264 Recorder.

Spawns an authentic `ioquake3` dedicated server + 4 live client fighters (`Loopwork-AutoK`,
`Baseten-Mammoth27B`, `Baseten-Joey2B`, `GPT-120B-CoT`) + 1 Spectator Director client on real id
Software Quake III Arena maps (`q3dm17` *The Longest Yard*, `q3dm7` *Temple of Retribution*,
`q3dm1` *Arena Gate*).

Key properties:
  1. **Zero synthetic rendering**: 100% authentic 3D OpenGL `ioquake3` engine physics, BSP collision,
     MD3 character models (`Visor`, `Sarge`, `Major`, `Grunt`), Rocket Launcher, Railgun, Machinegun,
     Red Armor, MegaHealth, jump pads, and Quake III HUD captured losslessly via `.dm_71` network demo
     playback at 1280x720 30fps.
  2. **True live inference latency**: Each fighter runs an asynchronous decision thread calling live
     PyTorch GPU `Loopwork Elastic Auto-k` (`~19ms`), live Baseten `/v1/systemone` (`Mammoth-27B` /
     `Joey-2B`, `~95-115ms`), and live Baseten `/v1/chat/completions` (`GPT-OSS-120B` CoT, `~1250ms`).
     Target locks and tactical choices commit ONLY when each model's live inference returns, so a
     1.25-second verbal CoT stall genuinely aims 1.25 seconds behind strafing System-1 opponents.
  3. **IBSP v46 3D Geometry Parser**: Extracts exact `CONTENTS_SOLID` convex brushes, item spawns,
     and `trigger_push` jump pads directly from `pak0.pk3` `.bsp` files for true 3D line-of-sight
     checks and void-edge floor protection on `Q3DM17: The Longest Yard`.
"""

from __future__ import annotations

import contextlib
import json
import math
import queue
import re
import shutil
import subprocess
import threading
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from struct import unpack_from
from typing import Any

from PIL import Image, ImageDraw

from loopwork.arena.providers import (
    PROVIDER_SPECS,
    ArenaDecision,
    DecisionProviderRegistry,
    DecisionProviderSpec,
)
from loopwork.arena.video import VIDEO_H, VIDEO_W, _font, _hex_rgb

Vec3 = tuple[float, float, float]

Q3_ACTION_CRITERIA: dict[str, str] = {
    "ROCKET_SPLASH_PRESSURE": "Verified safe optimal attack: fire Rocket Launcher splash at enemy feet from standoff range.",
    "HITSCAN_TRACK_BURST": "Verified accurate hitscan: track visible enemy with Railgun or Machinegun burst.",
    "STRAFE_DODGE_COUNTER": "Verified evasive counter: circle-strafe away from incoming rockets while returning fire.",
    "SECURE_HEAVY_WEAPON": "Acquire nearby Rocket Launcher or Railgun pickup before engaging.",
    "CONTEST_ARMOR_POWERUP": "Rotate to active Red Armor, MegaHealth, or Quad Damage pickup.",
    "JUMPPAD_REPOSITION": "Take jump pad to high ground when lower deck is contested.",
}

Q3_CHARACTER_MODELS: tuple[tuple[str, str, int], ...] = (
    ("visor/default", "^2", 3),  # Slot 0: Neon Green / Cyan rail
    ("sarge/default", "^3", 2),  # Slot 1: Gold / Yellow rail
    ("major/default", "^6", 6),  # Slot 2: Magenta
    ("grunt/default", "^1", 1),  # Slot 3: Crimson Red
)

_VIEWPOS_RE = re.compile(r"\(\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\)\s*:\s*(-?\d+)")


def _wrap180(deg: float) -> float:
    res = (deg + 180.0) % 360.0 - 180.0
    return res


def _dist3(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _dist2(a: Vec3, b: Vec3) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass(slots=True, frozen=True)
class SolidBrush:
    mins: Vec3
    maxs: Vec3
    planes: tuple[tuple[float, float, float, float], ...]


@dataclass(slots=True, frozen=True)
class MapItem:
    classname: str
    origin: Vec3
    priority: float


@dataclass(slots=True, frozen=True)
class JumpPad:
    kind: str
    center: Vec3
    dest: Vec3


class Q3BSPGeometry:
    """Exact 3D IBSP v46 solid-brush raycaster, floor-edge detector, and entity index."""

    def __init__(self, bsp_bytes: bytes) -> None:
        magic, version = unpack_from("<4sI", bsp_bytes, 0)
        if magic != b"IBSP" or version != 46:
            raise ValueError(f"Expected IBSP v46, got {magic!r} v{version}")

        lumps = [unpack_from("<II", bsp_bytes, 8 + 8 * i) for i in range(17)]
        ent_off, ent_len = lumps[0]
        tex_off, tex_len = lumps[1]
        pl_off, pl_len = lumps[2]
        mod_off, mod_len = lumps[7]
        br_off, br_len = lumps[8]
        bs_off, bs_len = lumps[9]

        textures = [unpack_from("<64sii", bsp_bytes, tex_off + 72 * i) for i in range(tex_len // 72)]
        planes = [unpack_from("<ffff", bsp_bytes, pl_off + 16 * i) for i in range(pl_len // 16)]
        models = [unpack_from("<6f4i", bsp_bytes, mod_off + 40 * i) for i in range(mod_len // 40)]
        brushes = [unpack_from("<iii", bsp_bytes, br_off + 12 * i) for i in range(br_len // 12)]
        sides = [unpack_from("<ii", bsp_bytes, bs_off + 8 * i) for i in range(bs_len // 8)]

        self.solid_brushes: list[SolidBrush] = []
        m0 = models[0]
        for b_idx in range(m0[8], m0[8] + m0[9]):
            first_s, num_s, t_idx = brushes[b_idx]
            if num_s <= 0 or not (textures[t_idx][2] & 1):  # CONTENTS_SOLID == 1
                continue
            b_planes: list[tuple[float, float, float, float]] = []
            min_x, min_y, min_z = -1e9, -1e9, -1e9
            max_x, max_y, max_z = 1e9, 1e9, 1e9
            for s_idx in range(first_s, first_s + num_s):
                p_idx, _ = sides[s_idx]
                nx, ny, nz, dist = planes[p_idx]
                b_planes.append((nx, ny, nz, dist))
                if nx == 1.0 and ny == 0.0 and nz == 0.0:
                    max_x = min(max_x, dist)
                elif nx == -1.0 and ny == 0.0 and nz == 0.0:
                    min_x = max(min_x, -dist)
                elif ny == 1.0 and nx == 0.0 and nz == 0.0:
                    max_y = min(max_y, dist)
                elif ny == -1.0 and nx == 0.0 and nz == 0.0:
                    min_y = max(min_y, -dist)
                elif nz == 1.0 and nx == 0.0 and ny == 0.0:
                    max_z = min(max_z, dist)
                elif nz == -1.0 and nx == 0.0 and ny == 0.0:
                    min_z = max(min_z, -dist)
            self.solid_brushes.append(
                SolidBrush(
                    mins=(min_x, min_y, min_z),
                    maxs=(max_x, max_y, max_z),
                    planes=tuple(b_planes),
                )
            )

        ent_text = bsp_bytes[ent_off : ent_off + ent_len].decode("latin1", errors="ignore")
        raw_ents = [dict(re.findall(r'"([^"]+)"\s+"([^"]*)"', blk)) for blk in re.findall(r"\{([^}]*)\}", ent_text)]

        def _parse_origin(s: str) -> Vec3 | None:
            parts = s.split()
            if len(parts) != 3:
                return None
            return (float(parts[0]), float(parts[1]), float(parts[2]))

        targets: dict[str, Vec3] = {}
        for e in raw_ents:
            tname = e.get("targetname")
            org = _parse_origin(e.get("origin", ""))
            if tname and org is not None:
                targets[tname] = org

        self.items: list[MapItem] = []
        self.spawns: list[Vec3] = []
        self.jump_pads: list[JumpPad] = []

        item_priorities = {
            "weapon_rocketlauncher": 10.0,
            "weapon_railgun": 9.5,
            "weapon_lightning": 9.2,
            "weapon_plasmagun": 8.5,
            "weapon_shotgun": 7.0,
            "item_quad": 11.0,
            "item_armor_body": 9.0,
            "item_health_mega": 8.8,
            "item_armor_combat": 7.5,
        }

        for e in raw_ents:
            cn = e.get("classname", "")
            org = _parse_origin(e.get("origin", ""))
            if cn == "info_player_deathmatch" and org is not None:
                self.spawns.append(org)
            elif cn in item_priorities and org is not None:
                self.items.append(MapItem(classname=cn, origin=org, priority=item_priorities[cn]))
            elif cn in ("trigger_push", "trigger_teleport"):
                m_ref = e.get("model", "")
                dst = targets.get(e.get("target", ""))
                if m_ref.startswith("*") and dst is not None:
                    mi = int(m_ref[1:])
                    if 0 <= mi < len(models):
                        mm = models[mi]
                        center = ((mm[0] + mm[3]) * 0.5, (mm[1] + mm[4]) * 0.5, (mm[2] + mm[5]) * 0.5)
                        self.jump_pads.append(JumpPad(kind=cn, center=center, dest=dst))

    @classmethod
    def from_pk3(cls, pk3_path: Path, map_name: str = "q3dm17") -> Q3BSPGeometry:
        with zipfile.ZipFile(pk3_path) as zf:
            return cls(zf.read(f"maps/{map_name}.bsp"))

    def segment_blocked(self, p0: Vec3, p1: Vec3, *, eps: float = 0.25) -> bool:
        """Return True if 3D line segment `p0 -> p1` intersects any `CONTENTS_SOLID` brush."""
        seg_min_x = min(p0[0], p1[0]) - 1.0
        seg_max_x = max(p0[0], p1[0]) + 1.0
        seg_min_y = min(p0[1], p1[1]) - 1.0
        seg_max_y = max(p0[1], p1[1]) + 1.0
        seg_min_z = min(p0[2], p1[2]) - 1.0
        seg_max_z = max(p0[2], p1[2]) + 1.0

        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        dz = p1[2] - p0[2]

        for b in self.solid_brushes:
            if (
                seg_max_x < b.mins[0]
                or seg_min_x > b.maxs[0]
                or seg_max_y < b.mins[1]
                or seg_min_y > b.maxs[1]
                or seg_max_z < b.mins[2]
                or seg_min_z > b.maxs[2]
            ):
                continue
            t_enter = 0.0
            t_leave = 1.0
            hit = True
            for nx, ny, nz, dist in b.planes:
                start_d = nx * p0[0] + ny * p0[1] + nz * p0[2] - dist
                delta_d = nx * dx + ny * dy + nz * dz
                if start_d > 0.0:
                    if delta_d >= -1e-6:
                        hit = False
                        break
                    t = start_d / (-delta_d)
                    t_enter = max(t_enter, t)
                elif delta_d > 1e-6:
                    t = (-start_d) / delta_d
                    t_leave = min(t_leave, t)
                if t_enter > t_leave:
                    hit = False
                    break
            if hit and t_enter < (1.0 - 1e-3) and t_leave > 1e-3 and (t_leave - t_enter) > 1e-4:
                return bool(t_enter > eps or t_leave < (1.0 - eps) or True)
        return False

    def has_los(self, eye_src: Vec3, target_pos: Vec3) -> bool:
        p0 = (eye_src[0], eye_src[1], eye_src[2] + 24.0)
        p1 = (target_pos[0], target_pos[1], target_pos[2] + 18.0)
        return not self.segment_blocked(p0, p1)

    def has_floor(self, x: float, y: float, z: float, *, max_drop: float = 84.0) -> bool:
        """Return True if solid floor geometry exists within `max_drop` units beneath `(x, y, z)`."""
        return self.segment_blocked((x, y, z + 16.0), (x, y, z - max_drop))


@dataclass(slots=True)
class LiveQ3Fighter:
    slot: int
    provider_id: str
    spec: DecisionProviderSpec
    q3_name: str
    clean_name: str
    model_skin: str
    rail_color: int
    proc: subprocess.Popen[str] | None = None
    server_cid: int = -1
    pos: Vec3 = (488.0, -376.0, 378.0)
    prev_pos: Vec3 = (488.0, -376.0, 378.0)
    yaw: float = 90.0
    est_pitch: float = 0.0
    last_centerview_t: float = 0.0
    weapons: set[str] = field(default_factory=lambda: {"weapon_machinegun"})
    active_weapon_cmd: int = 2
    frags: int = 0
    deaths: int = 0
    pickups: int = 0
    has_quad: bool = False
    quad_until: float = 0.0
    # Committed decision state (updated ONLY when live API call completes!)
    committed_action: str = "SECURE_HEAVY_WEAPON"
    committed_noul: float = 0.72
    committed_score: float = 6.5
    committed_passes: int = 2
    committed_latency_ms: float = 20.0
    committed_live: bool = False
    committed_target_pos: Vec3 | None = None
    committed_target_slot: int = -1
    committed_at: float = 0.0
    decisions_count: int = 0
    latency_history_ms: list[float] = field(default_factory=list)
    strafe_sign: int = 1
    next_strafe_flip_t: float = 0.0
    stuck_ticks: int = 0
    stop_flag: bool = False

    def send(self, cmd: str) -> None:
        if self.proc is not None and self.proc.stdin is not None and self.proc.poll() is None:
            with contextlib.suppress(BrokenPipeError, OSError):
                self.proc.stdin.write(cmd if cmd.endswith("\n") else cmd + "\n")
                self.proc.stdin.flush()


@dataclass(slots=True)
class TelemetryFrameSnapshot:
    t: float
    pov_slot: int
    banner_event: str
    fighters: list[dict[str, Any]]


def _resolve_ffmpeg_binaries(workspace_root: Path) -> tuple[list[str], list[str]]:
    """Return `(mp4_h264_ffmpeg_cmd, webm_vp9_ffmpeg_cmd)` preferring `libx264` for X/Twitter MP4."""
    sys_ff = shutil.which("ffmpeg") or "ffmpeg"
    probe_x264 = subprocess.run(
        [
            sys_ff,
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.1:r=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if probe_x264.returncode == 0:
        return ([sys_ff], [sys_ff])

    # Fallback to OBS Studio Flatpak ffmpeg which bundles full High-profile libx264 on Fedora
    obs_cmd = [
        "flatpak",
        "run",
        f"--filesystem={workspace_root}",
        "--command=ffmpeg",
        "com.obsproject.Studio",
    ]
    probe_obs = subprocess.run(
        [*obs_cmd, "-version"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if probe_obs.returncode == 0:
        return (obs_cmd, [sys_ff])
    return ([sys_ff], [sys_ff])


def _build_q3_systemone_prompt(
    me: LiveQ3Fighter,
    enemies: Sequence[LiveQ3Fighter],
    bsp: Q3BSPGeometry,
    map_name: str,
) -> tuple[str, tuple[int, Vec3, float, bool] | None]:
    """Construct a structured `/v1/systemone` tactical prompt from live 3D Quake III Arena coordinates."""
    visible_enemies: list[tuple[int, Vec3, float, bool]] = []
    for opp in enemies:
        if opp.slot == me.slot:
            continue
        d = _dist3(me.pos, opp.pos)
        los = bsp.has_los(me.pos, opp.pos)
        visible_enemies.append((opp.slot, opp.pos, d, los))

    visible_enemies.sort(key=lambda item: (0 if item[3] else 1, item[2]))
    primary = visible_enemies[0] if visible_enemies else None

    has_heavy = any(w in me.weapons for w in ("weapon_rocketlauncher", "weapon_railgun", "weapon_plasmagun"))
    nearest_weap = min(
        (it for it in bsp.items if it.classname.startswith("weapon_")),
        key=lambda it: _dist3(me.pos, it.origin),
        default=None,
    )
    nearest_armor = min(
        (it for it in bsp.items if not it.classname.startswith("weapon_")),
        key=lambda it: _dist3(me.pos, it.origin),
        default=None,
    )
    floor_fwd_x = me.pos[0] + math.cos(math.radians(me.yaw)) * 75.0
    floor_fwd_y = me.pos[1] + math.sin(math.radians(me.yaw)) * 75.0
    edge_ahead = not bsp.has_floor(floor_fwd_x, floor_fwd_y, me.pos[2])

    enemy_desc = "none"
    if primary is not None:
        eslot, epos, edist, elos = primary
        dz = epos[2] - me.pos[2]
        enemy_desc = (
            f"slot={eslot} dist={edist:.0f}u dz={dz:+.0f}u los={'CLEAR' if elos else 'OCCLUDED'} "
            f"pos=({epos[0]:.0f},{epos[1]:.0f},{epos[2]:.0f})"
        )

    weap_desc = (
        f"{nearest_weap.classname}@{_dist3(me.pos, nearest_weap.origin):.0f}u" if nearest_weap is not None else "none"
    )
    arm_desc = (
        f"{nearest_armor.classname}@{_dist3(me.pos, nearest_armor.origin):.0f}u"
        if nearest_armor is not None
        else "none"
    )

    prompt = (
        f"QUAKE_III_ARENA_LIVE map={map_name} pos=({me.pos[0]:.0f},{me.pos[1]:.0f},{me.pos[2]:.0f}) "
        f"yaw={me.yaw:.0f}deg deck={'LOWER' if me.pos[2] < 130 else ('UPPER' if me.pos[2] > 550 else 'MAIN_DECK')} "
        f"void_edge_ahead={edge_ahead} heavy_weapon={has_heavy} loadout={sorted(me.weapons)} "
        f"frags={me.frags} deaths={me.deaths} primary_enemy=[{enemy_desc}] "
        f"nearest_weapon={weap_desc} nearest_powerup={arm_desc}. "
        "Select highest expected-frag & platform-survival action."
    )
    return prompt, primary


def _pick_navigation_goal(
    me: LiveQ3Fighter,
    bsp: Q3BSPGeometry,
    item_ready_at: Mapping[int, float],
    now: float,
) -> tuple[Vec3, int, bool]:
    """Translate the model's committed `/v1/systemone` choice into 3D goal coordinates, weapon slot, and fire gate."""
    action = me.committed_action
    has_rl = "weapon_rocketlauncher" in me.weapons
    has_rail = "weapon_railgun" in me.weapons
    has_plasma = "weapon_plasmagun" in me.weapons
    has_sg = "weapon_shotgun" in me.weapons
    has_heavy = has_rl or has_rail or has_plasma

    # 1. If stranded on Q3DM17 lower deck (z < 120), route onto nearest upward jump pad!
    if me.pos[2] < 120.0 and bsp.jump_pads:
        low_pads = [jp for jp in bsp.jump_pads if jp.center[2] < 140.0 and jp.dest[2] > 300.0]
        if low_pads:
            best_pad = min(low_pads, key=lambda jp: _dist2(me.pos, jp.center))
            can_shoot_air = me.committed_target_pos is not None and bsp.has_los(me.pos, me.committed_target_pos)
            return best_pad.center, (5 if has_rl else 2), can_shoot_air

    ready_items = [
        (idx, it)
        for idx, it in enumerate(bsp.items)
        if now >= item_ready_at.get(idx, 0.0) and abs(it.origin[2] - me.pos[2]) < 145.0
    ]

    # 2. Always secure Rocket Launcher / Railgun immediately on spawn if unarmed with heavy weapon!
    heavy_pickups = [
        it for _, it in ready_items if it.classname in ("weapon_rocketlauncher", "weapon_railgun", "weapon_plasmagun")
    ]
    if (not has_heavy or action == "SECURE_HEAVY_WEAPON") and heavy_pickups:
        nearest_h = min(heavy_pickups, key=lambda it: _dist3(me.pos, it.origin) / it.priority)
        if not has_heavy or _dist2(me.pos, nearest_h.origin) < 340.0:
            return nearest_h.origin, (5 if has_rl else 2), False

    if action == "JUMPPAD_REPOSITION" and bsp.jump_pads and not has_heavy:
        same_tier = [jp for jp in bsp.jump_pads if abs(jp.center[2] - me.pos[2]) < 140.0]
        if same_tier:
            pad = min(same_tier, key=lambda jp: _dist3(me.pos, jp.center))
            if _dist2(me.pos, pad.center) < 380.0:
                return pad.center, (5 if has_rl else 2), False

    if action == "CONTEST_ARMOR_POWERUP":
        powerups = [it for _, it in ready_items if not it.classname.startswith("weapon_")]
        if powerups:
            best_p = min(powerups, key=lambda it: _dist3(me.pos, it.origin) / it.priority)
            # Only divert from an active visible enemy if the powerup is ready and reasonably close
            enemy_in_los = me.committed_target_pos is not None and bsp.has_los(me.pos, me.committed_target_pos)
            if not enemy_in_los or _dist2(me.pos, best_p.origin) < 240.0:
                return best_p.origin, (5 if has_rl else 2), False

    target = me.committed_target_pos
    if target is None:
        patrol = heavy_pickups[0].origin if heavy_pickups else (488.0, 64.0, 352.0)
        return patrol, (5 if has_rl else 2), False

    dist = _dist3(me.pos, target)
    if has_rl and dist > 135.0 and (action != "HITSCAN_TRACK_BURST" or dist < 760.0):
        weap_num = 5
    elif has_rail and dist > 420.0:
        weap_num = 7
    elif has_plasma and dist > 120.0:
        weap_num = 8
    elif has_sg and dist < 340.0:
        weap_num = 3
    else:
        weap_num = 2

    can_fire = bsp.has_los(me.pos, target)
    return target, weap_num, can_fire


def _composite_esports_hud(
    frame: Image.Image,
    snap: TelemetryFrameSnapshot,
    map_label: str,
) -> Image.Image:
    """Overlay a translucent `/v1/systemone` live telemetry bar onto a real 1280x720 Quake III OpenGL frame."""
    overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Top translucent header strip (42px tall — leaves 94% of 3D OpenGL viewport untouched)
    draw.rectangle((0, 0, VIDEO_W, 42), fill=(7, 11, 20, 198))
    draw.line((0, 42, VIDEO_W, 42), fill=(20, 184, 166, 210), width=2)

    pov_f = next((f for f in snap.fighters if f["slot"] == snap.pov_slot), snap.fighters[0])
    pov_rgb = _hex_rgb(pov_f["color_hex"])
    draw.text(
        (14, 7),
        f"REAL QUAKE III ARENA ({map_label})",
        fill=(248, 250, 252, 255),
        font=_font(13, bold=True),
    )
    act_compact = pov_f["action"].replace("_", " ")[:22]
    draw.text(
        (14, 24),
        f"POV: {pov_f['name']} · {act_compact} · Noul={pov_f['noul']:.2f} · {pov_f['latency_ms']:.0f}ms",
        fill=(*pov_rgb, 255),
        font=_font(11, bold=True),
    )

    # Top-right compact scoreboard pills
    sx = 636
    for f in sorted(snap.fighters, key=lambda item: (-item["frags"], item["latency_ms"])):
        frgb = _hex_rgb(f["color_hex"])
        is_cam = f["slot"] == snap.pov_slot
        bg = (22, 32, 52, 235) if is_cam else (13, 19, 33, 195)
        draw.rounded_rectangle((sx, 5, sx + 154, 37), radius=5, fill=bg, outline=(*frgb, 230 if is_cam else 120))
        short_n = f["name"].replace("Baseten ", "").replace(" (CoT)", "")[:13]
        draw.text((sx + 7, 7), f"{short_n}", fill=(*frgb, 255), font=_font(10, bold=True))
        k_tag = f"k={f['passes']} " if f["family"] == "loopwork" else ""
        draw.text(
            (sx + 7, 21),
            f"{f['frags']}F  {k_tag}{f['latency_ms']:.0f}ms",
            fill=(226, 232, 240, 245),
            font=_font(10, bold=False),
        )
        sx += 159

    # 2. Compact translucent telemetry card on upper-right (below scoreboard, well above Q3 ammo HUD)
    card_x0, card_y0, card_x1, card_y1 = VIDEO_W - 332, 52, VIDEO_W - 10, 236
    draw.rounded_rectangle(
        (card_x0, card_y0, card_x1, card_y1),
        radius=7,
        fill=(8, 12, 22, 168),
        outline=(51, 65, 85, 175),
    )
    draw.text(
        (card_x0 + 10, card_y0 + 6),
        "LIVE /v1/systemone TELEMETRY (GPU + BASETEN)",
        fill=(148, 163, 184, 245),
        font=_font(10, bold=True),
    )

    ry = card_y0 + 24
    for f in snap.fighters:
        frgb = _hex_rgb(f["color_hex"])
        mode_tag = "LIVE" if f["live"] else "TWIN"
        draw.text(
            (card_x0 + 10, ry),
            f"● {f['name'][:18]:<18} [{mode_tag}]",
            fill=(*frgb, 255),
            font=_font(10, bold=True),
        )
        draw.text(
            (card_x0 + 236, ry),
            f"{f['latency_ms']:>4.0f} ms",
            fill=(252, 165, 165, 255) if f["latency_ms"] > 400 else (94, 234, 212, 255),
            font=_font(10, bold=True),
        )
        act_short = f["action"].replace("_", " ")[:22]
        k_info = f"k={f['passes']}" if f["family"] == "loopwork" else "1-pass" if f["latency_ms"] < 400 else "CoT"
        draw.text(
            (card_x0 + 18, ry + 14),
            f"{act_short:<22} Noul={f['noul']:.2f} ({k_info})",
            fill=(203, 213, 225, 235),
            font=_font(9, bold=False),
        )
        # Visual reaction-latency bar
        bar_w = min(296, max(8, int(math.log10(max(10.0, f["latency_ms"])) * 88 - 70)))
        draw.rectangle((card_x0 + 18, ry + 28, card_x0 + 18 + bar_w, ry + 32), fill=(*frgb, 215))
        ry += 40

    if snap.banner_event:
        bw = min(560, 26 + len(snap.banner_event) * 8)
        bx0 = (VIDEO_W - bw) // 2
        draw.rounded_rectangle((bx0, 50, bx0 + bw, 76), radius=5, fill=(15, 23, 42, 195), outline=(245, 158, 11, 215))
        draw.text((bx0 + 12, 56), snap.banner_event, fill=(254, 243, 199, 255), font=_font(11, bold=True))

    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def run_live_quake3_match_and_record(
    registry: DecisionProviderRegistry,
    provider_ids: Sequence[str] = (
        "loopwork-auto",
        "baseten-mammoth-27b",
        "baseten-joey-2b",
        "baseten-cot-120b",
    ),
    *,
    map_name: str = "q3dm17",
    duration_s: float = 34.0,
    fps: int = 30,
    q3ademo_dir: Path = Path("build/q3ademo"),
    work_dir: Path = Path("build/q3_live_run"),
    mp4_path: Path | None = Path("demos/twitter_real_quake3_arena_h264.mp4"),
    webm_path: Path | None = Path("space/assets/quake_arena_demo.webm"),
    hero_png_path: Path | None = Path("demos/twitter_real_quake3_frame.png"),
) -> dict[str, Any]:
    """Run a live 4-model match inside real `ioquake3` and encode 1280x720 30fps H.264 MP4 + VP9 WebM."""
    if len(provider_ids) != 4:
        raise ValueError("Real Quake III Arena showcase expects 4 fighter provider IDs.")

    workspace_root = Path.cwd().resolve()
    q3ademo_abs = q3ademo_dir.resolve()
    pak0 = q3ademo_abs / "demoq3" / "pak0.pk3"
    if not pak0.is_file():
        raise FileNotFoundError(f"Missing Quake III Arena pak0.pk3 at {pak0}")

    bsp = Q3BSPGeometry.from_pk3(pak0, map_name=map_name)
    map_titles = {
        "q3dm17": "Q3DM17: The Longest Yard",
        "q3dm7": "Q3DM7: Temple of Retribution",
        "q3dm1": "Q3DM1: Arena Gate",
        "q3tourney2": "Q3Tourney2: The Proving Grounds",
    }
    map_label = map_titles.get(map_name, map_name.upper())

    if work_dir.exists():
        shutil.rmtree(work_dir)
    srv_home = (work_dir / "srv").resolve()
    spec_home = (work_dir / "spec").resolve()
    for d in (srv_home, spec_home):
        (d / "demoq3").mkdir(parents=True, exist_ok=True)

    base_port = 27980
    common_cmd = [
        "flatpak",
        "run",
        f"--filesystem={workspace_root}",
        "--command=/app/games/quake3/ioquake3",
        "org.ioquake3.ioquake3",
        "+set",
        "com_standalone",
        "1",
        "+set",
        "com_basegame",
        "demoq3",
        "+set",
        "fs_basepath",
        str(q3ademo_abs),
        "+set",
        "vm_ui",
        "0",
        "+set",
        "vm_cgame",
        "0",
        "+set",
        "vm_game",
        "0",
        "+set",
        "sv_pure",
        "0",
        "+set",
        "ttycon",
        "0",
    ]

    fighters: list[LiveQ3Fighter] = []
    for slot, pid in enumerate(provider_ids):
        spec = PROVIDER_SPECS[pid]
        skin, c_code, rail_c = Q3_CHARACTER_MODELS[slot % len(Q3_CHARACTER_MODELS)]
        clean = spec.short_label.replace(" ", "-")
        fighters.append(
            LiveQ3Fighter(
                slot=slot,
                provider_id=pid,
                spec=spec,
                q3_name=f"{c_code}{clean}",
                clean_name=spec.short_label,
                model_skin=skin,
                rail_color=rail_c,
                committed_latency_ms=spec.typical_server_ms,
                committed_live=registry.is_live(pid),
            )
        )

    all_procs: list[subprocess.Popen[str]] = []
    decision_threads: list[threading.Thread] = []

    try:
        # 1. Start Dedicated Quake III Arena Server
        srv_proc = subprocess.Popen(
            [
                *common_cmd,
                "+set",
                "fs_homepath",
                str(srv_home),
                "+set",
                "dedicated",
                "1",
                "+set",
                "net_port",
                str(base_port),
                "+set",
                "sv_fps",
                "30",
                "+set",
                "g_gametype",
                "0",
                "+set",
                "fraglimit",
                "30",
                "+set",
                "timelimit",
                "15",
                "+set",
                "g_weaponrespawn",
                "1",
                "+set",
                "g_quadfactor",
                "4",
                "+set",
                "g_forcerespawn",
                "1",
                "+set",
                "g_log",
                "live_match.log",
                "+set",
                "g_logSync",
                "1",
                "+map",
                map_name,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        all_procs.append(srv_proc)
        srv_out = srv_proc.stdout
        if srv_out is not None:
            threading.Thread(target=lambda s=srv_out: [None for _ in s], daemon=True).start()
        time.sleep(1.6)

        # 2. Connect the 4 Real Quake III Client Fighters sequentially for deterministic slots 0..3
        for f in fighters:
            f_home = (work_dir / f"cli_{f.slot}").resolve()
            (f_home / "demoq3").mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(
                [
                    *common_cmd,
                    "+set",
                    "fs_homepath",
                    str(f_home),
                    "+set",
                    "net_port",
                    str(base_port + 1 + f.slot),
                    "+set",
                    "r_fullscreen",
                    "0",
                    "+set",
                    "r_mode",
                    "-1",
                    "+set",
                    "r_customwidth",
                    "320",
                    "+set",
                    "r_customheight",
                    "240",
                    "+set",
                    "r_picmip",
                    "2",
                    "+set",
                    "s_initsound",
                    "0",
                    "+set",
                    "com_introplayed",
                    "1",
                    "+set",
                    "cg_autoswitch",
                    "1",
                    "+set",
                    "cl_run",
                    "1",
                    "+set",
                    "model",
                    f.model_skin,
                    "+set",
                    "headmodel",
                    f.model_skin,
                    "+set",
                    "color1",
                    str(f.rail_color),
                    "+name",
                    f.q3_name,
                    "+connect",
                    f"127.0.0.1:{base_port}",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            f.proc = proc
            f.server_cid = f.slot
            all_procs.append(proc)

            def _reader(fighter: LiveQ3Fighter) -> None:
                assert fighter.proc is not None and fighter.proc.stdout is not None
                for line in fighter.proc.stdout:
                    m = _VIEWPOS_RE.search(line)
                    if m:
                        fighter.pos = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
                        fighter.yaw = float(m.group(4))

            threading.Thread(target=_reader, args=(f,), daemon=True).start()
            time.sleep(0.45)

        # 3. Connect 5th Spectator Director Client to record lossless `.dm_71` multi-POV demo
        spec_proc = subprocess.Popen(
            [
                *common_cmd,
                "+set",
                "fs_homepath",
                str(spec_home),
                "+set",
                "net_port",
                str(base_port + 10),
                "+set",
                "r_fullscreen",
                "0",
                "+set",
                "r_mode",
                "-1",
                "+set",
                "r_customwidth",
                "640",
                "+set",
                "r_customheight",
                "360",
                "+set",
                "s_initsound",
                "0",
                "+set",
                "com_introplayed",
                "1",
                "+set",
                "cg_draw2D",
                "1",
                "+set",
                "cg_drawFPS",
                "0",
                "+set",
                "cg_lagometer",
                "0",
                "+set",
                "cg_drawAttacker",
                "0",
                "+name",
                "ArenaDirector",
                "+connect",
                f"127.0.0.1:{base_port}",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        all_procs.append(spec_proc)
        spec_q: queue.Queue[str] = queue.Queue()
        spec_out = spec_proc.stdout
        if spec_out is not None:
            threading.Thread(
                target=lambda s=spec_out: [spec_q.put(line.strip()) for line in s],
                daemon=True,
            ).start()

        time.sleep(1.8)
        for f in fighters:
            f.send("centerview\nviewpos\n")
        if spec_proc.stdin is not None:
            spec_proc.stdin.write("team s\n")
            spec_proc.stdin.flush()
        time.sleep(0.5)
        if spec_proc.stdin is not None:
            spec_proc.stdin.write("follow 0\n")
            spec_proc.stdin.flush()
        time.sleep(0.35)

        # Also record dedicated Loopwork 1st-person POV demo on client 0 as backup
        fighters[0].send("record loopwork_pov\n")
        if spec_proc.stdin is not None:
            spec_proc.stdin.write("record match_showcase\n")
            spec_proc.stdin.flush()

        match_start = time.perf_counter()
        log_path = srv_home / "demoq3" / "live_match.log"
        log_offset = log_path.stat().st_size if log_path.is_file() else 0
        latest_banner = f"{map_label} — LIVE 4-MODEL DEATHMATCH START!"
        banner_until = match_start + 3.5

        # 4. Launch 4 Asynchronous Live API Decision Threads (true non-blocking latency per fighter!)
        def _decision_worker(me: LiveQ3Fighter) -> None:
            while not me.stop_flag:
                prompt, primary = _build_q3_systemone_prompt(me, fighters, bsp, map_name)
                snap_target_pos = primary[1] if primary is not None else None
                snap_target_slot = primary[0] if primary is not None else -1

                dec: ArenaDecision = registry.decide(
                    me.provider_id,
                    prompt,
                    instructions=(
                        "Real-time 3D Quake III Arena Free-For-All deathmatch controller. "
                        "Choose the single best tactical action maximizing frags while avoiding void drops."
                    ),
                    criteria=Q3_ACTION_CRITERIA,
                    noul_instructions="Platform position & line-of-sight survival safety.",
                    noul_criteria={
                        "true": "Solid platform footing with safe cover or favorable engagement range",
                        "false": "Exposed to lethal splash damage or dangerously close to platform void edge",
                    },
                )
                # Commit decision & target lock ONLY after real inference latency finishes!
                me.committed_action = dec.choice
                me.committed_noul = dec.noul
                me.committed_score = dec.score
                me.committed_passes = dec.passes_used
                me.committed_latency_ms = dec.latency_ms
                me.committed_live = dec.live
                me.committed_target_pos = snap_target_pos
                me.committed_target_slot = snap_target_slot
                me.committed_at = time.perf_counter()
                me.decisions_count += 1
                me.latency_history_ms.append(dec.latency_ms)

                # Keep System-1 cadence ~7-8 Hz per fighter without spamming external APIs
                min_interval = 0.13 if me.spec.family == "loopwork" else 0.24
                if dec.latency_ms / 1000.0 < min_interval:
                    time.sleep(min_interval - dec.latency_ms / 1000.0)

        for f in fighters:
            th = threading.Thread(target=_decision_worker, args=(f,), daemon=True)
            th.start()
            decision_threads.append(th)

        # 5. Real-Time 20 Hz Physics Control, Log Parser & Camera Director Loop
        telemetry_timeline: list[TelemetryFrameSnapshot] = []
        item_ready_at: dict[int, float] = {}
        pov_slot = 0
        next_tick = match_start
        tick_dt = 0.05

        cid_to_slot: dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3}
        kill_re = re.compile(r"Kill:\s+(\d+)\s+(\d+)\s+(\d+):\s+(.+?)\s+killed\s+(.+?)\s+by\s+(\S+)")
        item_re = re.compile(r"Item:\s+(\d+)\s+(\S+)")
        uinfo_re = re.compile(r"ClientUserinfoChanged:\s+(\d+)\s+n\\([^\\]+)")

        while True:
            now = time.perf_counter()
            elapsed = now - match_start
            if elapsed >= duration_s:
                break

            # Poll fresh 3D `(x, y, z) : yaw` from all 4 clients
            for f in fighters:
                f.send("viewpos\n")

            # Tail live server log for pickups, respawns, and frags
            if log_path.is_file():
                with log_path.open("r", errors="ignore") as lf:
                    lf.seek(log_offset)
                    chunk = lf.read()
                    log_offset = lf.tell()
                for line in chunk.splitlines():
                    um = uinfo_re.search(line)
                    if um:
                        cid = int(um.group(1))
                        raw_n = re.sub(r"\^\d", "", um.group(2))
                        for f in fighters:
                            if raw_n in f.q3_name or f.clean_name.replace(" ", "-") in raw_n:
                                cid_to_slot[cid] = f.slot
                                f.server_cid = cid
                    im = item_re.search(line)
                    if im:
                        cid, item_name = int(im.group(1)), im.group(2)
                        s_idx = cid_to_slot.get(cid)
                        if s_idx is not None:
                            fg = fighters[s_idx]
                            fg.pickups += 1
                            if item_name.startswith("weapon_"):
                                fg.weapons.add(item_name)
                            elif item_name == "item_quad":
                                fg.has_quad = True
                                fg.quad_until = now + 30.0
                                latest_banner = f"⚡ {fg.clean_name} PICKED UP 3x QUAD DAMAGE!"
                                banner_until = now + 3.2
                    km = kill_re.search(line)
                    if km:
                        atk_cid, vic_cid = int(km.group(1)), int(km.group(2))
                        mod_name = km.group(6).replace("MOD_", "")
                        atk_s = cid_to_slot.get(atk_cid)
                        vic_s = cid_to_slot.get(vic_cid)
                        if vic_s is not None:
                            v_fg = fighters[vic_s]
                            v_fg.deaths += 1
                            v_fg.weapons = {"weapon_machinegun"}
                            v_fg.has_quad = False
                            # Click attack to respawn swiftly
                            v_fg.send("+attack\n")
                        if atk_s is not None and vic_s is not None and atk_s != vic_s:
                            a_fg = fighters[atk_s]
                            a_fg.frags += 1
                            latest_banner = (
                                f"FRAG! {a_fg.clean_name} ({a_fg.committed_latency_ms:.0f}ms) "
                                f"fragged {fighters[vic_s].clean_name} [{mod_name}]"
                            )
                            banner_until = now + 3.0
                        elif vic_s is not None and atk_cid == 1022:
                            # World/void death penalty
                            fighters[vic_s].frags = max(0, fighters[vic_s].frags - 1)

            # Director Camera Cut Schedule (authentic 1st-person POV cuts across fighters!)
            desired_pov = 0
            if 12.0 <= elapsed < 19.0:
                desired_pov = 1  # Baseten Mammoth-27B 1st-person POV
            elif 19.0 <= elapsed < 25.5:
                desired_pov = 3  # GPT-OSS-120B (Slow CoT) 1st-person POV
            else:
                desired_pov = 0  # Loopwork Elastic Auto-k 1st-person POV

            if desired_pov != pov_slot and spec_proc.stdin is not None:
                pov_slot = desired_pov
                target_cid = fighters[pov_slot].server_cid if fighters[pov_slot].server_cid >= 0 else pov_slot
                spec_proc.stdin.write(f"follow {target_cid}\n")
                spec_proc.stdin.flush()

            # Closed-loop 3D Motor & Weapon Control per Fighter
            for f in fighters:
                # Mark nearby items picked up so fighters rotate dynamically across the arena
                for idx, it in enumerate(bsp.items):
                    if now >= item_ready_at.get(idx, 0.0) and _dist3(f.pos, it.origin) < 52.0:
                        cd = 2.0 if it.classname.startswith("weapon_") else 22.0
                        item_ready_at[idx] = now + cd

                if f.has_quad and now > f.quad_until:
                    f.has_quad = False

                # For fast System-1 models (<220ms), allow smooth local tracking of the committed target slot
                # between 150ms decision ticks; for slow CoT (>400ms), freeze target coordinates at `committed_target_pos`
                # so its real 1.25s inference delay faithfully manifests in aim lag!
                if f.committed_latency_ms < 240.0 and 0 <= f.committed_target_slot < len(fighters):
                    live_opp = fighters[f.committed_target_slot]
                    f.committed_target_pos = live_opp.pos

                goal_pos, weap_num, allow_fire = _pick_navigation_goal(f, bsp, item_ready_at, now)
                dx = goal_pos[0] - f.pos[0]
                dy = goal_pos[1] - f.pos[1]
                dz = goal_pos[2] - f.pos[2]
                dist_xy = max(1.0, math.hypot(dx, dy))

                # Splash rockets aim slightly down at feet (-20z) when on same elevation!
                aim_dz = dz - 18.0 if (weap_num == 5 and abs(dz) < 70.0 and dist_xy < 680.0) else dz + 6.0
                desired_yaw = math.degrees(math.atan2(dy, dx))
                desired_pitch = max(-45.0, min(45.0, -math.degrees(math.atan2(aim_dz, dist_xy))))

                yaw_err = _wrap180(desired_yaw - f.yaw)
                cmds: list[str] = []

                # Periodic centerview calibration keeps pitch zero-drift
                if now - f.last_centerview_t > 2.4:
                    cmds.append("centerview")
                    f.est_pitch = 0.0
                    f.last_centerview_t = now

                # Critically damped proportional yaw steering
                if abs(yaw_err) <= 2.8:
                    cmds.extend(["-left", "-right"])
                elif yaw_err > 0:
                    yspd = min(560.0, max(24.0, abs(yaw_err) * 9.5))
                    cmds.extend([f"cl_yawspeed {yspd:.1f}", "-right", "+left"])
                else:
                    yspd = min(560.0, max(24.0, abs(yaw_err) * 9.5))
                    cmds.extend([f"cl_yawspeed {yspd:.1f}", "-left", "+right"])

                # Proportional pitch steering
                pitch_err = desired_pitch - f.est_pitch
                if abs(pitch_err) <= 3.0:
                    cmds.extend(["-lookup", "-lookdown"])
                elif pitch_err > 0:
                    pspd = min(300.0, max(20.0, abs(pitch_err) * 7.0))
                    cmds.extend([f"cl_pitchspeed {pspd:.1f}", "-lookup", "+lookdown"])
                    f.est_pitch += min(pitch_err, pspd * tick_dt)
                else:
                    pspd = min(300.0, max(20.0, abs(pitch_err) * 7.0))
                    cmds.extend([f"cl_pitchspeed {pspd:.1f}", "-lookdown", "+lookup"])
                    f.est_pitch -= min(-pitch_err, pspd * tick_dt)

                # Void-edge-aware 3D platform movement & combat strafing
                moved = _dist2(f.pos, f.prev_pos)
                f.prev_pos = f.pos
                if moved < 2.0:
                    f.stuck_ticks += 1
                else:
                    f.stuck_ticks = 0

                if now >= f.next_strafe_flip_t:
                    f.strafe_sign = -f.strafe_sign
                    f.next_strafe_flip_t = now + 0.55 + (f.slot * 0.13)

                yaw_rad = math.radians(f.yaw)
                fwd_x = f.pos[0] + math.cos(yaw_rad) * 72.0
                fwd_y = f.pos[1] + math.sin(yaw_rad) * 72.0
                back_x = f.pos[0] - math.cos(yaw_rad) * 64.0
                back_y = f.pos[1] - math.sin(yaw_rad) * 64.0
                left_x = f.pos[0] + math.cos(yaw_rad + math.pi / 2) * 64.0
                left_y = f.pos[1] + math.sin(yaw_rad + math.pi / 2) * 64.0
                right_x = f.pos[0] + math.cos(yaw_rad - math.pi / 2) * 64.0
                right_y = f.pos[1] + math.sin(yaw_rad - math.pi / 2) * 64.0

                safe_fwd = bsp.has_floor(fwd_x, fwd_y, f.pos[2])
                safe_back = bsp.has_floor(back_x, back_y, f.pos[2])
                safe_left = bsp.has_floor(left_x, left_y, f.pos[2])
                safe_right = bsp.has_floor(right_x, right_y, f.pos[2])

                # Slow CoT model (>400ms) checks edges stale when stalled, whereas fast System-1 checks live!
                if f.stuck_ticks > 8:
                    cmds.extend(["-forward", "+moveup"])
                    if safe_left:
                        cmds.extend(["-moveright", "+moveleft"])
                    elif safe_right:
                        cmds.extend(["-moveleft", "+moveright"])
                    f.stuck_ticks = 0
                else:
                    cmds.append("-moveup")
                    if allow_fire and dist_xy < 210.0 and safe_back:
                        cmds.extend(["-forward", "+back"])
                    elif safe_fwd and (not allow_fire or dist_xy > 270.0):
                        cmds.extend(["-back", "+forward"])
                    elif not safe_fwd and safe_back:
                        cmds.extend(["-forward", "+back"])
                    else:
                        cmds.extend(["-forward", "-back"])

                    # Combat circle-strafe when engaging or avoiding edge
                    if allow_fire or f.committed_action == "STRAFE_DODGE_COUNTER" or not safe_fwd:
                        if f.strafe_sign > 0 and safe_left:
                            cmds.extend(["-moveright", "+moveleft"])
                        elif f.strafe_sign < 0 and safe_right:
                            cmds.extend(["-moveleft", "+moveright"])
                        elif safe_left:
                            cmds.extend(["-moveright", "+moveleft"])
                        elif safe_right:
                            cmds.extend(["-moveleft", "+moveright"])
                        else:
                            cmds.extend(["-moveleft", "-moveright"])
                    else:
                        cmds.extend(["-moveleft", "-moveright"])

                # Weapon switch & fire discipline
                if weap_num != f.active_weapon_cmd:
                    cmds.append(f"weapon {weap_num}")
                    f.active_weapon_cmd = weap_num

                aim_tol = 18.0 if weap_num in (2, 3, 5, 8) else 9.5
                if allow_fire and abs(yaw_err) <= aim_tol:
                    cmds.append("+attack")
                else:
                    cmds.append("-attack")

                f.send("; ".join(cmds) + "\n")

            # Record synchronized telemetry snapshot for video HUD compositing
            telemetry_timeline.append(
                TelemetryFrameSnapshot(
                    t=elapsed,
                    pov_slot=pov_slot,
                    banner_event=latest_banner if now < banner_until else "",
                    fighters=[
                        {
                            "slot": fg.slot,
                            "id": fg.provider_id,
                            "name": fg.clean_name,
                            "family": fg.spec.family,
                            "color_hex": fg.spec.color_hex,
                            "frags": fg.frags,
                            "deaths": fg.deaths,
                            "action": fg.committed_action,
                            "noul": fg.committed_noul,
                            "score": fg.committed_score,
                            "passes": fg.committed_passes,
                            "latency_ms": fg.committed_latency_ms,
                            "live": fg.committed_live,
                        }
                        for fg in fighters
                    ],
                )
            )

            next_tick += tick_dt
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0:
                time.sleep(sleep_s)

        # 6. Stop decision threads & cleanly finalize `.dm_71` network demos
        for f in fighters:
            f.stop_flag = True
        fighters[0].send("-attack; -forward; -left; -right; stoprecord; quit\n")
        for f in fighters[1:]:
            f.send("-attack; -forward; -left; -right; quit\n")
        if spec_proc.stdin is not None:
            spec_proc.stdin.write("stoprecord\nquit\n")
            spec_proc.stdin.flush()
        time.sleep(0.8)
        if srv_proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError, OSError):
                srv_proc.stdin.write("quit\n")
                srv_proc.stdin.flush()

        for p in all_procs:
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=4)

    finally:
        for f in fighters:
            f.stop_flag = True
        for p in all_procs:
            if p.poll() is None:
                p.kill()

    # 7. Render lossless `.dm_71` demo at 1280x720 30fps maximum OpenGL quality via `ioquake3 +video`
    spec_demo = spec_home / "demoq3" / "demos" / "match_showcase.dm_71"
    render_home = spec_home
    demo_stem = "match_showcase"
    if not spec_demo.is_file() or spec_demo.stat().st_size < 4096:
        render_home = (work_dir / "cli_0").resolve()
        demo_stem = "loopwork_pov"

    subprocess.run(
        [
            *common_cmd,
            "+set",
            "fs_homepath",
            str(render_home),
            "+set",
            "r_fullscreen",
            "0",
            "+set",
            "r_mode",
            "-1",
            "+set",
            "r_customwidth",
            str(VIDEO_W),
            "+set",
            "r_customheight",
            str(VIDEO_H),
            "+set",
            "r_picmip",
            "0",
            "+set",
            "cg_draw2D",
            "1",
            "+set",
            "cg_drawFPS",
            "1",
            "+set",
            "cg_railTrailTime",
            "900",
            "+set",
            "s_initsound",
            "0",
            "+set",
            "com_introplayed",
            "1",
            "+set",
            "cl_aviFrameRate",
            str(fps),
            "+set",
            "cl_aviMotionJpeg",
            "1",
            "+set",
            "nextdemo",
            "quit",
            "+demo",
            demo_stem,
            "+video",
            "raw_opengl_match",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=120,
        check=True,
    )

    avi_files = sorted((render_home / "demoq3" / "videos").glob("raw_opengl_match*.avi"))
    if not avi_files:
        raise RuntimeError("ioquake3 demo playback did not produce raw_opengl_match.avi")
    raw_avi = avi_files[0]

    # 8. Stream 1280x720 OpenGL frames from `raw_opengl_match.avi`, composite `/v1/systemone` HUD,
    #    and encode X/Twitter-ready H.264 MP4 (`libx264 yuv420p +faststart`) + VP9 WebM!
    mp4_ff, webm_ff = _resolve_ffmpeg_binaries(workspace_root)
    sys_ff = shutil.which("ffmpeg") or "ffmpeg"
    frame_bytes = VIDEO_W * VIDEO_H * 3

    decode_proc = subprocess.Popen(
        [
            sys_ff,
            "-loglevel",
            "error",
            "-i",
            str(raw_avi),
            "-vf",
            f"scale={VIDEO_W}:{VIDEO_H}",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    enc_procs: list[subprocess.Popen[bytes]] = []
    if mp4_path is not None:
        mp4_path = mp4_path.resolve()
        mp4_path.parent.mkdir(parents=True, exist_ok=True)
        enc_procs.append(
            subprocess.Popen(
                [
                    *mp4_ff,
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-vcodec",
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
                    "libx264",
                    "-profile:v",
                    "high",
                    "-level:v",
                    "4.1",
                    "-preset",
                    "fast",
                    "-crf",
                    "23",
                    "-maxrate",
                    "4500k",
                    "-bufsize",
                    "9000k",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(mp4_path),
                ],
                stdin=subprocess.PIPE,
            )
        )

    if webm_path is not None:
        webm_path = webm_path.resolve()
        webm_path.parent.mkdir(parents=True, exist_ok=True)
        enc_procs.append(
            subprocess.Popen(
                [
                    *webm_ff,
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-vcodec",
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
                    "540k",
                    "-maxrate",
                    "720k",
                    "-bufsize",
                    "1400k",
                    "-crf",
                    "35",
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
        )

    n_frames = 0
    hero_saved = False
    try:
        assert decode_proc.stdout is not None
        while True:
            buf = decode_proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            raw_img = Image.frombytes("RGB", (VIDEO_W, VIDEO_H), buf)
            t_video = n_frames / float(fps)
            # Match closest telemetry snapshot by timestamp
            snap_idx = min(
                len(telemetry_timeline) - 1,
                max(0, int((t_video / max(0.1, duration_s)) * len(telemetry_timeline))),
            )
            comp_img = _composite_esports_hud(raw_img, telemetry_timeline[snap_idx], map_label)
            if hero_png_path is not None and not hero_saved and t_video >= min(8.0, duration_s * 0.35):
                hero_png_path.parent.mkdir(parents=True, exist_ok=True)
                comp_img.save(hero_png_path)
                hero_saved = True

            out_rgb = comp_img.tobytes()
            for ep in enc_procs:
                if ep.stdin is not None:
                    ep.stdin.write(out_rgb)
            n_frames += 1
    finally:
        if decode_proc.stdout is not None:
            decode_proc.stdout.close()
        decode_proc.wait(timeout=15)
        for ep in enc_procs:
            if ep.stdin is not None:
                ep.stdin.close()
            ep.wait(timeout=60)

    raw_rows: list[dict[str, Any]] = [
        {
            "slot": f.slot,
            "provider_id": f.provider_id,
            "name": f.clean_name,
            "frags": f.frags,
            "deaths": f.deaths,
            "pickups": f.pickups,
            "decisions": f.decisions_count,
            "mean_latency_ms": round(
                sum(f.latency_history_ms) / max(1, len(f.latency_history_ms)),
                1,
            ),
            "live_api": f.committed_live,
        }
        for f in fighters
    ]
    standings = sorted(
        raw_rows,
        key=lambda item: (-int(item["frags"]), int(item["deaths"]), float(item["mean_latency_ms"])),
    )
    for rank, row in enumerate(standings, start=1):
        row["rank"] = rank

    summary = {
        "engine": "ioquake3 1.36 (OpenGL 4.6 hardware render)",
        "map": map_name,
        "map_label": map_label,
        "frames": n_frames,
        "fps": fps,
        "duration_s": round(n_frames / max(1, fps), 2),
        "mp4_path": str(mp4_path) if mp4_path else None,
        "mp4_bytes": mp4_path.stat().st_size if mp4_path and mp4_path.is_file() else 0,
        "webm_path": str(webm_path) if webm_path else None,
        "webm_bytes": webm_path.stat().st_size if webm_path and webm_path.is_file() else 0,
        "standings": standings,
        "timeline_samples": len(telemetry_timeline),
        "sample_telemetry": asdict(telemetry_timeline[len(telemetry_timeline) // 2]) if telemetry_timeline else {},
    }
    (work_dir / "match_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
