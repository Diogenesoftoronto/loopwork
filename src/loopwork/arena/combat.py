"""Quake Deathmatch Arena (`DM4: The Bad Place`) multi-model combat engine & ELO tournament runner.

Pits 2 to 4 decision models (`Loopwork Elastic Auto-k`, `Baseten Mammoth-27B / Elephant-9B / Joey-2B`,
`TypeSafe Jev`, `SubQ Snap`, and `GPT-OSS-120B CoT`) against each other simultaneously in continuous
20 Hz arena physics where each provider's actual `latency_ms` governs its sensory aim lag and reaction
delay, and each provider's `/v1/systemone` (`Choice`, `Noul`, `Score`) selects tactical maneuvers.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from loopwork.arena.providers import PROVIDER_SPECS, ArenaDecision, DecisionProviderRegistry

ARENA_W = 24.0
ARENA_H = 16.0
DT = 0.05  # 20 Hz simulation tick


@dataclass(slots=True, frozen=True)
class Pillar:
    x: float
    y: float
    hw: float  # half-width
    hh: float  # half-height


PILLARS: tuple[Pillar, ...] = (
    Pillar(6.6, 4.8, 1.15, 1.15),
    Pillar(17.4, 4.8, 1.15, 1.15),
    Pillar(6.6, 11.2, 1.15, 1.15),
    Pillar(17.4, 11.2, 1.15, 1.15),
)

SPAWN_POINTS: tuple[tuple[float, float, float], ...] = (
    (2.4, 2.4, 0.55),
    (21.6, 2.4, 2.55),
    (21.6, 13.6, -2.55),
    (2.4, 13.6, -0.55),
)

ARENA_ACTIONS: dict[str, str] = {
    "STRAFE_COVER_PEEK": "Break enemy hitscan line-of-sight behind nearest stone pillar while peeking counter-fire",
    "CONTEST_QUAD_SHRINE": "Push center Quad Damage shrine (3x damage) when sightline is survivable",
    "SNIPE_RAIL_KITE": "Keep >11m spacing outside Lightning Gun shaft range and snipe exposed target with 100-dmg Railgun",
    "LEAD_ROCKET_PRESSURE": "Fire predictive splash Rocket ahead of enemy strafe vector (unsafe at <2.6m self-splash range)",
    "SHAFT_CLOSE_TRACK": "Switch to zero-self-damage Lightning Gun shaft beam to melt enemy at 1.5m-10.5m",
    "RESTACK_MEGA_ARMOR": "Disengage toward MegaHealth (+100 HP) or Red Armor (+100 Armor) pad to rebuild stack",
}


@dataclass(slots=True)
class ArenaPickup:
    kind: str  # "quad" | "mega" | "armor" | "rail" | "rocket" | "lg"
    label: str
    x: float
    y: float
    respawn_s: float
    cooldown: float = 0.0

    @property
    def ready(self) -> bool:
        return self.cooldown <= 0.0


@dataclass(slots=True)
class RocketProjectile:
    owner_idx: int
    x: float
    y: float
    vx: float
    vy: float
    dmg_mult: float = 1.0
    ttl: float = 2.6


@dataclass(slots=True)
class BeamEffect:
    kind: str  # "rail" | "lg" | "shotgun" | "explosion"
    x0: float
    y0: float
    x1: float
    y1: float
    color_hex: str
    ttl: float


@dataclass(slots=True)
class FighterState:
    slot: int
    provider_id: str
    name: str
    color_hex: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    angle: float = 0.0
    hp: float = 125.0
    armor: float = 50.0
    weapon: str = "rocket"  # "shotgun" | "rocket" | "rail" | "lg"
    has_rocket: bool = True
    has_rail: bool = True
    has_lg: bool = True
    weapon_cd: float = 0.0
    quad_timer: float = 0.0
    frags: int = 0
    deaths: int = 0
    self_frags: int = 0
    shots_fired: int = 0
    shots_hit: int = 0
    damage_dealt: float = 0.0
    current_action: str = "CONTEST_QUAD_SHRINE"
    decision_cd: float = 0.0
    last_latency_ms: float = 20.0
    mean_latency_ms: float = 20.0
    decisions_count: int = 0
    last_passes: int = 1
    last_noul: float = 0.5
    last_score: float = 1.0
    last_probs: dict[str, float] = field(default_factory=dict)
    live_api: bool = False


def _point_in_pillar(x: float, y: float, margin: float = 0.42) -> Pillar | None:
    for p in PILLARS:
        if (p.x - p.hw - margin) <= x <= (p.x + p.hw + margin) and (p.y - p.hh - margin) <= y <= (p.y + p.hh + margin):
            return p
    return None


def raycast_distance(x0: float, y0: float, dx: float, dy: float, max_dist: float = 30.0) -> float:
    """Step-accurate raycast against arena outer walls and 4 stone cover pillars."""
    step = 0.18
    n_steps = max(1, int(max_dist / step))
    for i in range(1, n_steps + 1):
        d = i * step
        px = x0 + dx * d
        py = y0 + dy * d
        if px <= 0.25 or px >= ARENA_W - 0.25 or py <= 0.25 or py >= ARENA_H - 0.25:
            return d
        if _point_in_pillar(px, py, margin=0.02) is not None:
            return d
    return max_dist


def has_line_of_sight(x0: float, y0: float, x1: float, y1: float) -> bool:
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-4:
        return True
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    hit_d = raycast_distance(x0, y0, dx, dy, max_dist=dist)
    return hit_d >= dist - 0.22


class QuakeArenaMatch:
    """Continuous 4-fighter Quake Deathmatch simulation driven by real Decision Providers."""

    def __init__(
        self,
        registry: DecisionProviderRegistry,
        provider_ids: Sequence[str],
        *,
        seed: int = 42,
        decision_interval_s: float = 0.65,
        allow_twin_fallback: bool = True,
    ) -> None:
        if not (2 <= len(provider_ids) <= 4):
            raise ValueError("QuakeArenaMatch supports 2 to 4 fighters")
        self.registry = registry
        self.rng = random.Random(seed)
        self.decision_interval_s = decision_interval_s
        self.allow_twin_fallback = allow_twin_fallback
        self.tick = 0
        self.time_s = 0.0
        self.fighters: list[FighterState] = []
        for idx, pid in enumerate(provider_ids):
            spec = PROVIDER_SPECS[pid]
            sx, sy, sang = SPAWN_POINTS[idx % len(SPAWN_POINTS)]
            f = FighterState(
                slot=idx,
                provider_id=pid,
                name=spec.short_label,
                color_hex=spec.color_hex,
                x=sx,
                y=sy,
                angle=sang,
                decision_cd=idx * 0.12,  # stagger initial queries nicely
                last_latency_ms=spec.typical_server_ms,
                mean_latency_ms=spec.typical_server_ms,
                live_api=registry.is_live(pid),
            )
            self.fighters.append(f)

        self.pickups: list[ArenaPickup] = [
            ArenaPickup("quad", "QUAD DAMAGE", 12.0, 8.0, respawn_s=12.0, cooldown=2.0),
            ArenaPickup("armor", "RED ARMOR", 12.0, 2.0, respawn_s=10.0, cooldown=0.0),
            ArenaPickup("mega", "MEGAHEALTH", 12.0, 14.0, respawn_s=10.0, cooldown=0.0),
            ArenaPickup("rocket", "ROCKET PAD", 3.0, 8.0, respawn_s=6.0, cooldown=0.0),
            ArenaPickup("rail", "RAILGUN PAD", 21.0, 8.0, respawn_s=6.0, cooldown=0.0),
            ArenaPickup("lg", "LIGHTNING PAD", 18.8, 2.4, respawn_s=6.0, cooldown=0.0),
        ]
        self.rockets: list[RocketProjectile] = []
        self.beams: list[BeamEffect] = []
        self.frag_feed: list[str] = []
        self._pos_history: list[list[tuple[float, float, float, float]]] = []
        self._record_positions()

    def _record_positions(self) -> None:
        snap = [(f.x, f.y, f.vx, f.vy) for f in self.fighters]
        self._pos_history.append(snap)
        if len(self._pos_history) > 80:
            self._pos_history.pop(0)

    def _lagged_enemy_pos(self, enemy_idx: int, latency_ms: float) -> tuple[float, float, float, float]:
        lag_ticks = max(0, min(len(self._pos_history) - 1, round((latency_ms / 1000.0) / DT)))
        snap = self._pos_history[-1 - lag_ticks]
        return snap[enemy_idx]

    def _nearest_pillar(self, x: float, y: float) -> Pillar:
        return min(PILLARS, key=lambda p: math.hypot(p.x - x, p.y - y))

    def _select_target_enemy(self, me: FighterState) -> FighterState:
        others = [f for f in self.fighters if f.slot != me.slot]

        # Prefer visible low-HP or match-leader enemies
        def score_target(e: FighterState) -> float:
            d = math.hypot(e.x - me.x, e.y - me.y)
            vis = 1.0 if has_line_of_sight(me.x, me.y, e.x, e.y) else 0.0
            leader_bonus = 2.0 if e.frags >= max(o.frags for o in others) else 0.0
            low_hp_bonus = 2.5 if (e.hp + e.armor) < 75.0 else 0.0
            return vis * 5.0 + leader_bonus + low_hp_bonus - 0.22 * d

        return max(others, key=score_target)

    def _build_tactical_state(self, me: FighterState, target: FighterState) -> str:
        dist = math.hypot(target.x - me.x, target.y - me.y)
        los = has_line_of_sight(me.x, me.y, target.x, target.y)
        quad = next(p for p in self.pickups if p.kind == "quad")
        mega = next(p for p in self.pickups if p.kind == "mega")
        armor = next(p for p in self.pickups if p.kind == "armor")
        pil = self._nearest_pillar(me.x, me.y)
        d_pil = math.hypot(pil.x - me.x, pil.y - me.y)

        # Express state clearly so both external /v1/systemone models and Loopwork CLM parse exact cues
        hp_tag = "LOW" if (me.hp + 0.5 * me.armor) < 75.0 else "HIGH"
        dist_tag = "POINT_BLANK" if dist < 2.7 else ("MID_RANGE" if dist < 10.5 else "FAR_OPEN")
        enemy_aim = "RAILGUN" if (target.weapon == "rail" and los) else "NONE"
        quad_tag = "SPAWNING" if (quad.ready or quad.cooldown < 1.5) else "COOLDOWN"

        return (
            f"QUAKE_DM4 SELF_HP={hp_tag}(hp={me.hp:.0f},armor={me.armor:.0f},weapon={me.weapon.upper()},"
            f"quad_s={me.quad_timer:.1f}) "
            f"DIST={dist_tag}({dist:.1f}m) LOS={'OPEN' if los else 'BLOCKED'} ENEMY_AIM={enemy_aim} "
            f"ENEMY(name={target.name},hp={target.hp:.0f},weapon={target.weapon.upper()},quad={target.quad_timer > 0}) "
            f"QUAD={quad_tag}(dist={math.hypot(quad.x - me.x, quad.y - me.y):.1f}m) "
            f"MEDKIT={'NEAR' if (mega.ready or armor.ready) else 'WAIT'} COVER_PILLAR={d_pil:.1f}m"
        )

    def _query_fighter_decision(self, me: FighterState, target: FighterState) -> ArenaDecision:
        state_txt = self._build_tactical_state(me, target)
        dec = self.registry.decide(
            me.provider_id,
            state_txt,
            instructions=(
                "Quake Deathmatch Arena tactical controller: maximize frags while avoiding Railgun "
                "one-shots when low HP and avoiding Rocket self-splash (<2.7m)."
            ),
            criteria=ARENA_ACTIONS,
            noul_instructions="Is staying in open line-of-sight safe right now?",
            noul_criteria={
                "true": "High HP/armor stack or enemy line-of-sight blocked",
                "false": "Low HP exposed to enemy Railgun or point-blank Rocket self-splash",
            },
            score_criteria=(
                "Safe dominant stack",
                "Balanced skirmish",
                "High burst danger",
                "Critical one-shot lethality",
            ),
            allow_twin_fallback=self.allow_twin_fallback,
        )
        return dec

    def _apply_damage(self, victim: FighterState, attacker: FighterState, raw_dmg: float, weapon_tag: str) -> None:
        absorb = min(victim.armor, raw_dmg * 0.66)
        victim.armor = max(0.0, victim.armor - absorb)
        hp_dmg = raw_dmg - absorb
        victim.hp -= hp_dmg
        if attacker.slot != victim.slot:
            attacker.damage_dealt += raw_dmg
        if victim.hp <= 0.0:
            victim.deaths += 1
            if attacker.slot == victim.slot:
                attacker.frags -= 1
                attacker.self_frags += 1
                msg = f"[{self.time_s:4.1f}s] {attacker.name} self-fragged with {weapon_tag} splash!"
            else:
                attacker.frags += 1
                q_str = " [3x QUAD]" if attacker.quad_timer > 0 else ""
                msg = f"[{self.time_s:4.1f}s] {attacker.name} [{weapon_tag}{q_str}] {victim.name}"
            self.frag_feed.append(msg)
            if len(self.frag_feed) > 12:
                self.frag_feed.pop(0)
            self._respawn(victim)

    def _respawn(self, f: FighterState) -> None:
        # Pick spawn farthest from enemies
        others = [o for o in self.fighters if o.slot != f.slot]
        best_sp = max(
            SPAWN_POINTS,
            key=lambda sp: min(math.hypot(sp[0] - o.x, sp[1] - o.y) for o in others),
        )
        f.x, f.y, f.angle = best_sp
        f.vx = f.vy = 0.0
        f.hp = 125.0
        f.armor = 50.0
        f.quad_timer = 0.0
        f.weapon = "rocket"
        f.weapon_cd = 0.25

    def _fire_weapon(self, me: FighterState, target: FighterState) -> None:
        if me.weapon_cd > 0.0:
            return
        # Perceived enemy coordinates lag by me.last_latency_ms!
        ex, ey, evx, evy = self._lagged_enemy_pos(target.slot, me.last_latency_ms)
        dist = math.hypot(ex - me.x, ey - me.y)
        if dist < 0.05:
            return
        mult = 3.0 if me.quad_timer > 0.0 else 1.0

        if me.weapon == "rail":
            if not has_line_of_sight(me.x, me.y, ex, ey):
                return
            dx, dy = (ex - me.x) / dist, (ey - me.y) / dist
            me.angle = math.atan2(dy, dx)
            me.weapon_cd = 1.35
            me.shots_fired += 1
            max_d = raycast_distance(me.x, me.y, dx, dy, max_dist=26.0)
            end_x, end_y = me.x + dx * max_d, me.y + dy * max_d
            self.beams.append(BeamEffect("rail", me.x, me.y, end_x, end_y, me.color_hex, ttl=0.30))
            # Check actual current enemy hitbox intersection along ray [me -> end]
            for enemy in self.fighters:
                if enemy.slot == me.slot:
                    continue
                proj = (enemy.x - me.x) * dx + (enemy.y - me.y) * dy
                if 0.0 < proj <= max_d:
                    perp = abs((enemy.x - me.x) * (-dy) + (enemy.y - me.y) * dx)
                    if perp <= 0.62:
                        me.shots_hit += 1
                        self._apply_damage(enemy, me, 95.0 * mult, "RAILGUN")
                        break

        elif me.weapon == "lg":
            if dist > 10.6 or not has_line_of_sight(me.x, me.y, ex, ey):
                return
            dx, dy = (ex - me.x) / dist, (ey - me.y) / dist
            me.angle = math.atan2(dy, dx)
            me.weapon_cd = 0.15
            me.shots_fired += 1
            end_x, end_y = me.x + dx * min(dist + 0.8, 10.6), me.y + dy * min(dist + 0.8, 10.6)
            self.beams.append(BeamEffect("lg", me.x, me.y, end_x, end_y, "#60a5fa", ttl=0.12))
            perp = abs((target.x - me.x) * (-dy) + (target.y - me.y) * dx)
            real_d = math.hypot(target.x - me.x, target.y - me.y)
            if real_d <= 10.6 and perp <= 0.72 and has_line_of_sight(me.x, me.y, target.x, target.y):
                me.shots_hit += 1
                self._apply_damage(target, me, 16.0 * mult, "LIGHTNING")

        elif me.weapon == "rocket":
            if not has_line_of_sight(me.x, me.y, ex, ey) and dist > 6.0:
                return
            speed = 13.5
            # Multi-pass / deep models lead enemy velocity cleanly; shallow k=1 fires directly at lagged pos
            lead_factor = 0.85 if (me.last_passes >= 3 or PROVIDER_SPECS[me.provider_id].multihop_skill > 0.8) else 0.15
            t_flight = dist / speed
            aim_x = ex + evx * t_flight * lead_factor
            aim_y = ey + evy * t_flight * lead_factor
            adist = max(0.05, math.hypot(aim_x - me.x, aim_y - me.y))
            dx, dy = (aim_x - me.x) / adist, (aim_y - me.y) / adist
            me.angle = math.atan2(dy, dx)
            me.weapon_cd = 0.80
            me.shots_fired += 1
            self.rockets.append(
                RocketProjectile(
                    owner_idx=me.slot,
                    x=me.x + dx * 0.55,
                    y=me.y + dy * 0.55,
                    vx=dx * speed,
                    vy=dy * speed,
                    dmg_mult=mult,
                )
            )

    def _explode_rocket(self, r: RocketProjectile) -> None:
        owner = self.fighters[r.owner_idx]
        self.beams.append(BeamEffect("explosion", r.x, r.y, r.x, r.y, "#f97316", ttl=0.25))
        radius = 3.1
        hit_any_enemy = False
        for f in self.fighters:
            d = math.hypot(f.x - r.x, f.y - r.y)
            if d <= radius:
                falloff = max(0.15, 1.0 - (d / radius) * 0.82)
                dmg = 92.0 * falloff * r.dmg_mult
                if f.slot == owner.slot:
                    dmg *= 0.68  # classic Quake self-splash factor (still lethal when low HP!)
                else:
                    hit_any_enemy = True
                self._apply_damage(f, owner, dmg, "ROCKET")
        if hit_any_enemy:
            owner.shots_hit += 1

    def step(self) -> None:
        self.tick += 1
        self.time_s += DT

        # Update pickups & beam TTLs
        for p in self.pickups:
            if p.cooldown > 0.0:
                p.cooldown = max(0.0, p.cooldown - DT)
        self.beams = [b for b in self.beams if (b.ttl - DT) > 0.0]
        for b in self.beams:
            b.ttl -= DT

        # Advance fighters
        for me in self.fighters:
            if me.weapon_cd > 0.0:
                me.weapon_cd = max(0.0, me.weapon_cd - DT)
            if me.quad_timer > 0.0:
                me.quad_timer = max(0.0, me.quad_timer - DT)
            me.decision_cd -= DT

            target = self._select_target_enemy(me)
            if me.decision_cd <= 0.0:
                dec = self._query_fighter_decision(me, target)
                me.current_action = dec.choice
                me.last_latency_ms = dec.latency_ms
                me.decisions_count += 1
                me.mean_latency_ms += (dec.latency_ms - me.mean_latency_ms) / me.decisions_count
                me.last_passes = dec.passes_used
                me.last_noul = dec.noul
                me.last_score = dec.score
                me.last_probs = dec.probabilities
                me.live_api = dec.live
                # Faster models refresh decisions sooner; slow CoT models stay locked into stale plans!
                me.decision_cd = max(self.decision_interval_s, min(1.4, dec.latency_ms / 1000.0 + 0.18))

            # Execute maneuver physics
            act = me.current_action
            goal_x, goal_y = me.x, me.y
            strafe_sign = 1.0 if ((self.tick // 14 + me.slot) % 2 == 0) else -1.0

            if act == "CONTEST_QUAD_SHRINE":
                goal_x, goal_y = 12.0, 8.0
                me.weapon = "rocket"
            elif act == "RESTACK_MEGA_ARMOR":
                mega = next(p for p in self.pickups if p.kind == "mega")
                armor = next(p for p in self.pickups if p.kind == "armor")
                pick = mega if (mega.ready or me.hp < 90.0) else armor
                goal_x, goal_y = pick.x, pick.y
                me.weapon = "rail" if math.hypot(target.x - me.x, target.y - me.y) > 9.0 else "lg"
            elif act == "STRAFE_COVER_PEEK":
                pil = self._nearest_pillar(me.x, me.y)
                # Position pillar between self and target
                ang_from_enemy = math.atan2(pil.y - target.y, pil.x - target.x)
                goal_x = pil.x + math.cos(ang_from_enemy) * 1.95
                goal_y = pil.y + math.sin(ang_from_enemy) * 1.95
                me.weapon = "rail" if math.hypot(target.x - me.x, target.y - me.y) > 8.0 else "lg"
            elif act == "SNIPE_RAIL_KITE":
                me.weapon = "rail"
                ang_away = math.atan2(me.y - target.y, me.x - target.x)
                goal_x = me.x + math.cos(ang_away) * 3.5 + (-math.sin(ang_away)) * 2.2 * strafe_sign
                goal_y = me.y + math.sin(ang_away) * 3.5 + math.cos(ang_away) * 2.2 * strafe_sign
            elif act == "SHAFT_CLOSE_TRACK":
                me.weapon = "lg"
                ang_to = math.atan2(target.y - me.y, target.x - me.x)
                desired_d = 5.5
                cur_d = math.hypot(target.x - me.x, target.y - me.y)
                push = 1.0 if cur_d > desired_d else -0.6
                goal_x = me.x + math.cos(ang_to) * 2.5 * push + (-math.sin(ang_to)) * 2.6 * strafe_sign
                goal_y = me.y + math.sin(ang_to) * 2.5 * push + math.cos(ang_to) * 2.6 * strafe_sign
            else:  # LEAD_ROCKET_PRESSURE
                me.weapon = "rocket"
                ang_to = math.atan2(target.y - me.y, target.x - me.x)
                goal_x = me.x + math.cos(ang_to) * 1.6 + (-math.sin(ang_to)) * 2.8 * strafe_sign
                goal_y = me.y + math.sin(ang_to) * 1.6 + math.cos(ang_to) * 2.8 * strafe_sign

            dx_g, dy_g = goal_x - me.x, goal_y - me.y
            gd = math.hypot(dx_g, dy_g)
            max_speed = 6.8
            if gd > 0.15:
                me.vx = (dx_g / gd) * max_speed
                me.vy = (dy_g / gd) * max_speed
            else:
                me.vx *= 0.6
                me.vy *= 0.6

            nx = max(0.8, min(ARENA_W - 0.8, me.x + me.vx * DT))
            ny = max(0.8, min(ARENA_H - 0.8, me.y + me.vy * DT))
            if _point_in_pillar(nx, me.y) is None:
                me.x = nx
            else:
                me.vx = -me.vx * 0.4
            if _point_in_pillar(me.x, ny) is None:
                me.y = ny
            else:
                me.vy = -me.vy * 0.4

            # Collect pickups
            for p in self.pickups:
                if p.ready and math.hypot(p.x - me.x, p.y - me.y) <= 1.25:
                    if p.kind == "quad":
                        me.quad_timer = 8.0
                        self.frag_feed.append(f"[{self.time_s:4.1f}s] ⚡ {me.name} took QUAD DAMAGE (3x)!")
                        if len(self.frag_feed) > 12:
                            self.frag_feed.pop(0)
                    elif p.kind == "mega":
                        me.hp = min(200.0, me.hp + 100.0)
                    elif p.kind == "armor":
                        me.armor = min(150.0, me.armor + 100.0)
                    else:
                        me.hp = min(150.0, me.hp + 15.0)
                    p.cooldown = p.respawn_s

            self._fire_weapon(me, target)

        # Advance rockets
        remaining_rockets: list[RocketProjectile] = []
        for r in self.rockets:
            r.x += r.vx * DT
            r.y += r.vy * DT
            r.ttl -= DT
            exploded = False
            if (
                r.ttl <= 0.0
                or r.x <= 0.35
                or r.x >= ARENA_W - 0.35
                or r.y <= 0.35
                or r.y >= ARENA_H - 0.35
                or _point_in_pillar(r.x, r.y, margin=0.08) is not None
            ):
                exploded = True
            else:
                for f in self.fighters:
                    if f.slot != r.owner_idx and math.hypot(f.x - r.x, f.y - r.y) <= 0.75:
                        exploded = True
                        break
            if exploded:
                self._explode_rocket(r)
            else:
                remaining_rockets.append(r)
        self.rockets = remaining_rockets
        self._record_positions()

    def standings(self) -> list[dict[str, Any]]:
        ordered = sorted(self.fighters, key=lambda f: (f.frags, f.damage_dealt, -f.deaths), reverse=True)
        return [
            {
                "rank": i + 1,
                "provider_id": f.provider_id,
                "name": f.name,
                "live_api": f.live_api,
                "frags": f.frags,
                "deaths": f.deaths,
                "self_frags": f.self_frags,
                "damage_dealt": round(f.damage_dealt, 1),
                "accuracy": round(f.shots_hit / max(1, f.shots_fired), 3),
                "mean_latency_ms": round(f.mean_latency_ms, 1),
                "last_passes": f.last_passes,
            }
            for i, f in enumerate(ordered)
        ]


def run_elo_tournament(
    registry: DecisionProviderRegistry,
    provider_ids: Sequence[str],
    *,
    n_matches: int = 8,
    match_duration_s: float = 28.0,
    seed: int = 2026,
    allow_twin_fallback: bool = True,
) -> dict[str, Any]:
    """Run `n_matches` 4-fighter Quake Deathmatch rounds and compute multiplayer pairwise ELO."""
    elo: dict[str, float] = {pid: 1500.0 for pid in provider_ids}
    totals: dict[str, dict[str, float]] = {
        pid: {"frags": 0.0, "deaths": 0.0, "damage": 0.0, "matches": 0.0, "lat_sum": 0.0} for pid in provider_ids
    }
    rng = random.Random(seed)
    ids_list = list(provider_ids)
    steps_per_match = int(match_duration_s / DT)

    for m_idx in range(n_matches):
        roster = ids_list if len(ids_list) <= 4 else rng.sample(ids_list, 4)
        match = QuakeArenaMatch(
            registry,
            roster,
            seed=seed + m_idx * 17,
            allow_twin_fallback=allow_twin_fallback,
        )
        for _ in range(steps_per_match):
            match.step()

        # Pairwise ELO update across all pairs in the 4-fighter match
        k_factor = 20.0 / max(1, len(roster) - 1)
        deltas = {f.provider_id: 0.0 for f in match.fighters}
        for i, fa in enumerate(match.fighters):
            for fb in match.fighters[i + 1 :]:
                score_a = (
                    1.0
                    if (fa.frags, fa.damage_dealt) > (fb.frags, fb.damage_dealt)
                    else (0.0 if (fa.frags, fa.damage_dealt) < (fb.frags, fb.damage_dealt) else 0.5)
                )
                exp_a = 1.0 / (1.0 + 10.0 ** ((elo[fb.provider_id] - elo[fa.provider_id]) / 400.0))
                d = k_factor * (score_a - exp_a)
                deltas[fa.provider_id] += d
                deltas[fb.provider_id] -= d
        for f in match.fighters:
            pid = f.provider_id
            elo[pid] += deltas[pid]
            totals[pid]["frags"] += f.frags
            totals[pid]["deaths"] += f.deaths
            totals[pid]["damage"] += f.damage_dealt
            totals[pid]["matches"] += 1.0
            totals[pid]["lat_sum"] += f.mean_latency_ms

    leaderboard = sorted(
        [
            {
                "provider_id": pid,
                "name": PROVIDER_SPECS[pid].short_label,
                "elo": round(elo[pid], 1),
                "frags": int(totals[pid]["frags"]),
                "deaths": int(totals[pid]["deaths"]),
                "kd": round(totals[pid]["frags"] / max(1.0, totals[pid]["deaths"]), 2),
                "damage": round(totals[pid]["damage"], 0),
                "mean_latency_ms": round(totals[pid]["lat_sum"] / max(1.0, totals[pid]["matches"]), 1),
                "live": registry.is_live(pid),
            }
            for pid in provider_ids
        ],
        key=lambda r: r["elo"],
        reverse=True,
    )
    return {"n_matches": n_matches, "match_duration_s": match_duration_s, "leaderboard": leaderboard}
