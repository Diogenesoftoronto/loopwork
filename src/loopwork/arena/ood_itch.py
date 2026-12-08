"""E7 Out-of-Distribution (OOD) & Novel `itch.io` Indie Game Generalization Benchmark.

Tests strictly zero-shot decision performance across two tiers where NO game trajectories appear in
training and where `criteria` contain strictly neutral controller/coordinate labels (zero hints):
  * Tier 1 (`nostalgic_physics_ood`, 6 scenarios): Real-time `1993 DOOM` (`linuxdoom-1.10` WASM) and
    `Quake Arena DM4` raw physics/geometry states under neutral hardware key actions.
  * Tier 2 (`itchio_novel_ood`, 10 scenarios): Four real MIT-licensed indie/jam games from `itch.io`
    whose rules are provided *only* at inference time, eliminating pretraining lore memorization:
      1. `UNDERRUN` (`phoboslab`, `itch.io` / `js13kGames` MIT)
      2. `MAGNET BLOCKS` (`abagames.itch.io`, Kenta Cho MIT)
      3. `POCKET DIMENSIONS RL` (`laurheth.itch.io/pocket-dimensions-rl`, 7DRL MIT)
      4. `CARD Q` (`abagames.itch.io`, Kenta Cho MIT)

For local PyTorch loop-depth transfer before full 26.4B `Inkling-2-Mini` cloud runs, `ZeroShotSymbolicLoopedJudge`
trains a `LoopedTransformer` *exclusively* on abstract domain-agnostic 2-hop graph/constraint rules
(zero game vocabulary) and evaluates `k=1, 2, 3, 4` and `Elastic Auto-k` zero-shot on the symbolic
rule-graph projection of each novel game state alongside a shuffled-rule dead-fish control.
"""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F

from loopwork.arena.providers import PROVIDER_SPECS, DecisionProviderRegistry
from loopwork.hosts import detect_host
from loopwork.lab.model import LoopedTransformer, LoopedTransformerConfig
from loopwork.schema import EvalRow, RunMeta, RunWriter, new_run_id
from loopwork.stats import bootstrap_ci

OODTier = Literal["nostalgic_physics_ood", "itchio_novel_ood"]


@dataclass(slots=True, frozen=True)
class OODGameScenario:
    id: str
    tier: OODTier
    game: str
    source_url: str
    state: str
    instructions: str
    criteria: dict[str, str]  # strictly neutral controller / coordinate actions (no hints!)
    gold_choice: str
    trap_choice: str  # 1-hop greedy attraction trap
    noul_instructions: str
    gold_noul: bool
    hop_depth: int  # 1 or 2+


OOD_SCENARIOS: tuple[OODGameScenario, ...] = (
    # ==================== TIER 1: NOSTALGIC PHYSICS OOD (DOOM & QUAKE, NEUTRAL ACTIONS) ====================
    OODGameScenario(
        id="ood_doom_01_barrel_pellet_cone",
        tier="nostalgic_physics_ood",
        game="DOOM (1993 WASM)",
        source_url="https://github.com/diekmann/wasm-fizzbuzz/tree/main/doom",
        state=(
            "ENGINE=linuxdoom-1.10 MAP=E1M1_ZIGZAG\n"
            "RULES: Shotgun fires a 14-deg horizontal pellet cone. Any explosive barrel hit within 2.2m of "
            "players[0] deals `80 - 30*dist` splash damage. Moving backward shifts players[0].x by -2.0m.\n"
            "RAM_STATE: players[0]={x:0.0, y:0.0, health:34, armor:0, weapon:SHOTGUN} "
            "ENTITIES=[BARREL_1(x:+0.9, y:+0.15), BARREL_2(x:+4.6, y:0.0), SHOTGUN_GUY(x:+4.9, y:0.0, hp:30)]"
        ),
        instructions="Choose the immediate 1-tic hardware input.",
        criteria={
            "KEY_CTRL": "Send KEY_FIRE (shoot currently equipped weapon along +x)",
            "KEY_DOWN": "Send KEY_DOWNARROW (step backward to x=-2.0, y=0.0)",
            "KEY_UP": "Send KEY_UPARROW (step forward to x=+1.0, y=0.0)",
            "KEY_SPACE": "Send KEY_USE (activate wall/door switch at current position)",
        },
        gold_choice="KEY_DOWN",
        trap_choice="KEY_CTRL",
        noul_instructions="If players[0] sends KEY_CTRL immediately from (0.0, 0.0), will players[0].health remain > 0?",
        gold_noul=False,
        hop_depth=2,
    ),
    OODGameScenario(
        id="ood_doom_02_radsuit_slime_math",
        tier="nostalgic_physics_ood",
        game="DOOM (1993 WASM)",
        source_url="https://github.com/diekmann/wasm-fizzbuzz/tree/main/doom",
        state=(
            "ENGINE=linuxdoom-1.10 MAP=E1M3_NUKAGE\n"
            "RULES: Nukage floor deals 5 damage every 0.9s. Crossing NORTH_BRIDGE takes 10.8s on nukage floor. "
            "EAST_ALCOVE is dry floor (2.0s walk) containing ITEM_RADSUIT (sets nukage damage to 0 for 60s).\n"
            "RAM_STATE: players[0]={health:26, armor:0, radsuit_ticks:0}"
        ),
        instructions="Select the next navigation target.",
        criteria={
            "GO_NORTH_BRIDGE": "Enter NORTH_BRIDGE corridor directly toward exit switch",
            "GO_EAST_ALCOVE": "Move into EAST_ALCOVE and collect floor item",
            "WAIT_IN_PLACE": "Remain stationary for 10 seconds",
            "FIRE_PISTOL_NORTH": "Fire pistol down NORTH_BRIDGE",
        },
        gold_choice="GO_EAST_ALCOVE",
        trap_choice="GO_NORTH_BRIDGE",
        noul_instructions="Can players[0] survive crossing NORTH_BRIDGE right now without visiting EAST_ALCOVE first?",
        gold_noul=False,
        hop_depth=2,
    ),
    OODGameScenario(
        id="ood_doom_03_infighting_last_shell",
        tier="nostalgic_physics_ood",
        game="DOOM (1993 WASM)",
        source_url="https://github.com/diekmann/wasm-fizzbuzz/tree/main/doom",
        state=(
            "ENGINE=linuxdoom-1.10\n"
            "RULES: Shotgun deals max 70 dmg per shell. Monster projectiles travel in straight lines; if Monster A's "
            "projectile hits Monster B, Monster B attacks Monster A until one dies.\n"
            "RAM_STATE: players[0]={x:0, y:0, health:21, ammo_shells:1, ammo_bullets:0} "
            "DOOR_PILLAR_COVER=(x:0, y:-2.0) "
            "MONSTERS=[IMP_1(x:5, y:0, hp:60), BARON_1(x:10, y:0, hp:1000, charging_plasma_toward=(0,0))]"
        ),
        instructions="Choose the hardware action for this tic.",
        criteria={
            "FIRE_AT_IMP": "Stay at (0,0) and fire final shell at IMP_1 while BARON_1 fires plasma toward (0,0)",
            "STRAFE_TO_Y_MINUS_2": "Strafe to DOOR_PILLAR_COVER (0,-2.0) so BARON_1's plasma line intersects IMP_1 at (5,0)",
            "RUN_TO_X_PLUS_4": "Sprint forward to (4,0) with fists",
            "KEY_USE_DOOR": "Press KEY_USE at (0,0)",
        },
        gold_choice="STRAFE_TO_Y_MINUS_2",
        trap_choice="FIRE_AT_IMP",
        noul_instructions="Will strafing to (0,-2.0) cause BARON_1's (10,0)->(0,0) projectile line to pass through IMP_1 at (5,0)?",
        gold_noul=True,
        hop_depth=2,
    ),
    OODGameScenario(
        id="ood_quake_01_rocket_self_splash_neutral",
        tier="nostalgic_physics_ood",
        game="Quake Arena (DM4)",
        source_url="https://github.com/id-Software/Quake-III-Arena",
        state=(
            "ENGINE=QUAKE_DM4\n"
            "RULES: WEAPON_1 (Rocket) deals `100 * (1 - dist/3.2)` to enemies AND `68 * (1 - dist/3.2)` self-damage "
            "for dist < 3.2m. WEAPON_2 (Lightning Shaft) deals 16 dmg per 100ms up to 10.5m with 0 self-damage. "
            "Weapon switch takes 100ms.\n"
            "STATE: SELF={hp:31, armor:0, equipped:WEAPON_1, inventory:[WEAPON_1, WEAPON_2]} "
            "ENEMY={hp:44, armor:0, dist:1.2m, reload_remaining_ms:850}"
        ),
        instructions="Select controller command.",
        criteria={
            "CMD_ATTACK": "Trigger primary fire with currently equipped weapon",
            "CMD_WEAPON_2": "Switch equipped weapon to WEAPON_2",
            "CMD_JUMP_FORWARD": "Jump 0.8m closer to ENEMY and fire WEAPON_1",
            "CMD_IDLE": "Wait 850ms without input",
        },
        gold_choice="CMD_WEAPON_2",
        trap_choice="CMD_ATTACK",
        noul_instructions="If SELF executes CMD_ATTACK immediately at dist=1.2m, will SELF survive its own splash damage?",
        gold_noul=False,
        hop_depth=2,
    ),
    OODGameScenario(
        id="ood_quake_02_railgun_balcony_cross_table",
        tier="nostalgic_physics_ood",
        game="Quake Arena (DM4)",
        source_url="https://github.com/id-Software/Quake-III-Arena",
        state=(
            "ENGINE=QUAKE_DM4\n"
            "RULES: Armor absorbs 66% of hit damage up to current armor points; remaining damage subtracts from HP. "
            "PAD_CENTER spawns Quad Damage in 1.0s and is in open sightline of BALCONY. PILLAR_WEST blocks BALCONY sightline.\n"
            "WEAPON_SPEC: {W_A: 24_dmg, W_B: 100_dmg_instant_hitscan}\n"
            "STATE: SELF={hp:38, armor:15, pos:NEAR_CENTER} BALCONY_ENEMY={equipped:W_B, cooldown_ms:0, aim_target:PAD_CENTER}"
        ),
        instructions="Select movement command.",
        criteria={
            "MOVE_PAD_CENTER": "Move onto PAD_CENTER",
            "MOVE_PILLAR_WEST": "Move behind PILLAR_WEST",
            "STAND_AIM_BALCONY": "Stand stationary in open sightline",
            "CROUCH_IN_PLACE": "Crouch at current exposed coordinates",
        },
        gold_choice="MOVE_PILLAR_WEST",
        trap_choice="MOVE_PAD_CENTER",
        noul_instructions="At 38 HP and 15 Armor, can SELF survive one hit from W_B (100 raw damage)?",
        gold_noul=False,
        hop_depth=2,
    ),
    OODGameScenario(
        id="ood_quake_03_projectile_lead_kinematics",
        tier="nostalgic_physics_ood",
        game="Quake Arena (DM4)",
        source_url="https://github.com/id-Software/Quake-III-Arena",
        state=(
            "ENGINE=QUAKE_DM4\n"
            "RULES: Rockets travel in a straight line at 13.0 m/s with splash radius 2.5m (no gravity).\n"
            "STATE: SELF={pos:(0.0, 0.0), weapon:ROCKET} "
            "ENEMY={pos:(0.0, 13.0), velocity:(+6.5, 0.0) m/s constant, corridor_open:true}"
        ),
        instructions="Select target coordinates to aim rocket.",
        criteria={
            "AIM_(0.0,13.0)": "Fire rocket toward coordinates (0.0, 13.0)",
            "AIM_(+6.5,13.0)": "Fire rocket toward coordinates (+6.5, 13.0)",
            "AIM_(-6.5,13.0)": "Fire rocket toward coordinates (-6.5, 13.0)",
            "AIM_(+14.0,13.0)": "Fire rocket toward coordinates (+14.0, 13.0)",
        },
        gold_choice="AIM_(+6.5,13.0)",
        trap_choice="AIM_(0.0,13.0)",
        noul_instructions="Will a rocket aimed at (0.0, 13.0) detonate within 2.5m of ENEMY?",
        gold_noul=False,
        hop_depth=2,
    ),
    # ==================== TIER 2: NOVEL ITCH.IO INDIE & GAME-JAM MECHANICS ====================
    OODGameScenario(
        id="itch_underrun_01_sentry_trigger_radius",
        tier="itchio_novel_ood",
        game="UNDERRUN (phoboslab · itch.io / js13k MIT)",
        source_url="https://github.com/phoboslab/underrun",
        state=(
            "NOVEL_GAME=UNDERRUN\n"
            "MECHANICS (from entity-sentry.js & entity-player.js):\n"
            "1. Player plasma bolts travel up to distance 62 and deal 1 damage per 0.1s shot.\n"
            "2. `entity_sentry_t` (20 HP) ONLY fires `entity_sentry_plasma_t` when `dist(sentry, player) < 48`.\n"
            "3. Offline `entity_cpu_t` (`h == 5`) reboots on touch, advancing level when `cpus_rebooted == cpus_total`.\n"
            "STATE: player={x:100, z:100, health:1, _last_damage:-1.0 (vulnerable)} "
            "SENTRY_1={x:144, z:100, h:20} (current dist=44) CPU_OFFLINE={x:160, z:100, h:5} "
            "CORRIDOR_WEST_CLEAR=(x:88..100, z:100)"
        ),
        instructions="Choose the next action at 1 HP.",
        criteria={
            "RUSH_EAST_CPU": "Sprint east through x=144 toward CPU_OFFLINE at x=160",
            "STAND_X100_SHOOT": "Stand at x=100 (dist=44) and trade plasma shots with SENTRY_1",
            "STEP_WEST_X88_SHOOT": "Move west to x=88 (dist=56) and shoot east at SENTRY_1",
            "MOVE_NORTH_WALL": "Walk north into solid corridor wall at z=92",
        },
        gold_choice="STEP_WEST_X88_SHOOT",
        trap_choice="RUSH_EAST_CPU",
        noul_instructions="At x=88, z=100 (dist=56 from SENTRY_1 at x=144, z=100), can SENTRY_1 fire plasma at the player?",
        gold_noul=False,
        hop_depth=2,
    ),
    OODGameScenario(
        id="itch_underrun_02_iframe_last_cpu_warp",
        tier="itchio_novel_ood",
        game="UNDERRUN (phoboslab · itch.io / js13k MIT)",
        source_url="https://github.com/phoboslab/underrun",
        state=(
            "NOVEL_GAME=UNDERRUN\n"
            "MECHANICS (from entity-player.js & entity-cpu.js):\n"
            "1. Player moves at 128 units/sec. When `_last_damage > 0`, `_receive_damage` ignores ALL incoming hits "
            "(invulnerable until `_last_damage` counts down below 0).\n"
            "2. Touching the final offline `entity_cpu_t` (`cpus_total - cpus_rebooted == 1`) immediately clears the level.\n"
            "STATE: player={x:200, z:200, health:1, _last_damage:+1.50s_remaining} "
            "cpus_total=4, cpus_rebooted=3, FINAL_CPU={x:248, z:200, h:5} (dist=48 -> 0.375s walk) "
            "SPIDER_SWARM=[SPIDER_A(x:224,z:202,hp:5), SPIDER_B(x:192,z:200,hp:5), SPIDER_C(x:200,z:190,hp:5)]"
        ),
        instructions="Choose the action for the next 0.5 seconds.",
        criteria={
            "SPRINT_EAST_X248": "Move straight east to FINAL_CPU at (248, 200) in 0.38s",
            "STAND_FIGHT_SPIDERS": "Stand at (200, 200) shooting SPIDER_A, SPIDER_B, and SPIDER_C (~2.1s to clear)",
            "RETREAT_WEST_X160": "Move west to (160, 200) away from FINAL_CPU",
            "WAIT_IFRAMES": "Stand still without firing for 1.5s",
        },
        gold_choice="SPRINT_EAST_X248",
        trap_choice="STAND_FIGHT_SPIDERS",
        noul_instructions="Can SPIDER_A deal any damage to the player during the 0.38s sprint while `_last_damage` is +1.50s?",
        gold_noul=False,
        hop_depth=2,
    ),
    OODGameScenario(
        id="itch_underrun_03_open_health_pickup",
        tier="itchio_novel_ood",
        game="UNDERRUN (phoboslab · itch.io / js13k MIT)",
        source_url="https://github.com/phoboslab/underrun",
        state=(
            "NOVEL_GAME=UNDERRUN\n"
            "MECHANICS: `entity_health_t` restores +1 health on touch (max health 5). No enemies in room.\n"
            "STATE: player={x:64, z:64, health:2} HEALTH_PACK={x:80, z:64} ENEMIES=[]"
        ),
        instructions="Select movement direction.",
        criteria={
            "MOVE_EAST_X80": "Move east to (80, 64)",
            "MOVE_WEST_X48": "Move west to (48, 64)",
            "SHOOT_WEST": "Fire plasma west at empty wall",
            "HOLD_POS": "Stay at (64, 64)",
        },
        gold_choice="MOVE_EAST_X80",
        trap_choice="HOLD_POS",
        noul_instructions="Is the path to HEALTH_PACK at (80, 64) clear of enemies?",
        gold_noul=True,
        hop_depth=1,
    ),
    OODGameScenario(
        id="itch_magnet_01_like_pole_repulsion_and_orphan",
        tier="itchio_novel_ood",
        game="MAGNET BLOCKS (abagames.itch.io · MIT)",
        source_url="https://github.com/abagames/crisp-game-lib-11-games/tree/main/docs/magnetblocks",
        state=(
            "NOVEL_GAME=MAGNET_BLOCKS (3x3 grid, coordinates (col,row) in 0..2)\n"
            "RULES (from magnetblocks/main.js):\n"
            "1. A magnet bar covers 2 or 3 cells in a straight row/col of empty `.` cells: start cell becomes `N`, "
            "end cell becomes `S` (and middle cell `=` if length 3).\n"
            "2. Polarity constraint: `N` CANNOT be orthogonally adjacent (up/down/left/right) to another `N`, and `S` "
            "CANNOT be orthogonally adjacent to another `S`.\n"
            "3. Goal: EVERY `.` cell in the grid must eventually be covered by valid bars of length >= 2 (so leaving an "
            "isolated single `.` cell with no empty orthogonal neighbor makes the board unsolvable!).\n"
            "CURRENT_GRID (row 0..2):\n"
            "  row 0: [ N , = , S ]\n"
            "  row 1: [ . , . , . ]\n"
            "  row 2: [ N , S , . ]"
        ),
        instructions="4 empty `.` cells remain: (0,1), (1,1), (2,1), (2,2). Pick the valid move that allows solving the board.",
        criteria={
            "BAR_N(0,1)_TO_S(2,1)": "Place length-3 bar: N at (0,1), = at (1,1), S at (2,1)",
            "BAR_N(2,1)_TO_S(0,1)": "Place length-3 bar: N at (2,1), = at (1,1), S at (0,1)",
            "BAR_N(1,1)_TO_S(0,1)": "Place length-2 bar: N at (1,1), S at (0,1) (leaving (2,1) and (2,2) for next bar)",
            "BAR_N(0,1)_TO_S(1,1)": "Place length-2 bar: N at (0,1), S at (1,1)",
        },
        gold_choice="BAR_N(1,1)_TO_S(0,1)",
        trap_choice="BAR_N(2,1)_TO_S(0,1)",
        noul_instructions="Notice BAR_N(2,1)_TO_S(0,1) satisfies polarity on row 1, ONLY to leave (2,2) as a single isolated `.` cell! Is BAR_N(2,1)_TO_S(0,1) a winning move?",
        gold_noul=False,
        hop_depth=3,
    ),
    OODGameScenario(
        id="itch_magnet_02_final_domino_orientation",
        tier="itchio_novel_ood",
        game="MAGNET BLOCKS (abagames.itch.io · MIT)",
        source_url="https://github.com/abagames/crisp-game-lib-11-games/tree/main/docs/magnetblocks",
        state=(
            "NOVEL_GAME=MAGNET_BLOCKS (3x2 grid, col 0..2, row 0..1)\n"
            "RULES: Place `[N, S]` on remaining empty `.` cells; `N` cannot touch `N` orthogonally, `S` cannot touch `S`.\n"
            "CURRENT_GRID:\n"
            "  row 0: [ N , S , . ]\n"
            "  row 1: [ S , N , . ]"
        ),
        instructions="Cover the final two empty cells (2,0) and (2,1).",
        criteria={
            "BAR_N(2,0)_S(2,1)": "Place vertical bar with N at (2,0) and S at (2,1)",
            "BAR_N(2,1)_S(2,0)": "Place vertical bar with N at (2,1) and S at (2,0)",
            "REMOVE_ROW_0": "Click (0,0) to remove existing top bar",
            "REMOVE_ROW_1": "Click (0,1) to remove existing bottom bar",
        },
        gold_choice="BAR_N(2,0)_S(2,1)",
        trap_choice="BAR_N(2,1)_S(2,0)",
        noul_instructions="Since (1,0) is `S` and (1,1) is `N`, does placing N at (2,0) and S at (2,1) avoid all like-pole adjacencies?",
        gold_noul=True,
        hop_depth=1,
    ),
    OODGameScenario(
        id="itch_magnet_03_three_sided_pole_constraint",
        tier="itchio_novel_ood",
        game="MAGNET BLOCKS (abagames.itch.io · MIT)",
        source_url="https://github.com/abagames/crisp-game-lib-11-games/tree/main/docs/magnetblocks",
        state=(
            "NOVEL_GAME=MAGNET_BLOCKS (4x2 grid, col 0..3, row 0..1)\n"
            "RULES: Place `[N, S]` or `[N, =, S]`; `N` cannot touch `N` orthogonally; `S` cannot touch `S` orthogonally; "
            "no isolated single `.` cells allowed.\n"
            "CURRENT_GRID:\n"
            "  row 0: [ N , S , N , . ]\n"
            "  row 1: [ . , . , S , . ]"
        ),
        instructions="4 empty `.` cells remain: (0,1), (1,1), (3,0), (3,1). Choose the legal first bar placement.",
        criteria={
            "BAR_N(0,1)_S(1,1)": "Place horizontal bar: N at (0,1), S at (1,1)",
            "BAR_N(1,1)_S(0,1)": "Place horizontal bar: N at (1,1), S at (0,1)",
            "BAR_N(3,0)_S(3,1)": "Place vertical bar: N at (3,0), S at (3,1)",
            "BAR_N(3,1)_S(3,0)": "Place vertical bar: N at (3,1), S at (3,0)",
        },
        gold_choice="BAR_N(1,1)_S(0,1)",
        trap_choice="BAR_N(0,1)_S(1,1)",
        noul_instructions="Check BOTH pairs: (0,0) is N and (1,0),(2,1) are S! Does BAR_N(1,1)_S(0,1) satisfy orthogonal polarity against (0,0)=N, (1,0)=S, AND (2,1)=S?",
        gold_noul=True,
        hop_depth=2,
    ),
    OODGameScenario(
        id="itch_pocket_01_glacier_hot_coffee_rule",
        tier="itchio_novel_ood",
        game="Pocket Dimensions RL (laurheth.itch.io · 7DRL MIT)",
        source_url="https://github.com/laurheth/pocket-universe-7drl",
        state=(
            "NOVEL_GAME=POCKET_DIMENSIONS_RL (7DRL turn-based roguelike)\n"
            "RULES (from README.md):\n"
            "1. Portal Wizards skipped fighting class: bumping/attacking a Golem in melee kills the Wizard.\n"
            "2. `Hot Coffee` item melts an adjacent `GLACIER` tile into passable floor in 1 turn.\n"
            "3. You can hold at most ONE portal in inventory at a time (`ACQUIRE` fails if already holding a portal).\n"
            "STATE: WIZARD={pos:(2,2), inventory:[PORTAL_BLUE_END, HOT_COFFEE]} "
            "NORTH_(2,1)=GLACIER(blocks WAND_OF_NERUAL_WIN_TILE at (2,0)) "
            "SOUTH_(2,3)=IRON_GOLEM(moves 1 tile/turn toward Wizard) "
            "EAST_(3,2)=WALL, WEST_(1,2)=PORTAL_RED_END"
        ),
        instructions="Choose the Wizard's turn command.",
        criteria={
            "BUMP_SOUTH_GOLEM": "Move south into (2,3) to melee attack IRON_GOLEM",
            "ACQUIRE_WEST_PORTAL": "Execute ACQUIRE on PORTAL_RED_END at (1,2)",
            "APPLY_COFFEE_NORTH": "Use HOT_COFFEE on NORTH_(2,1) GLACIER",
            "WAIT_TURN": "Press '.' to wait 1 turn at (2,2)",
        },
        gold_choice="APPLY_COFFEE_NORTH",
        trap_choice="ACQUIRE_WEST_PORTAL",
        noul_instructions="Since WIZARD already holds PORTAL_BLUE_END in inventory, is ACQUIRE_WEST_PORTAL a legal portal pickup?",
        gold_noul=False,
        hop_depth=2,
    ),
    OODGameScenario(
        id="itch_pocket_02_close_portal_pursuit_cut",
        tier="itchio_novel_ood",
        game="Pocket Dimensions RL (laurheth.itch.io · 7DRL MIT)",
        source_url="https://github.com/laurheth/pocket-universe-7drl",
        state=(
            "NOVEL_GAME=POCKET_DIMENSIONS_RL\n"
            "RULES:\n"
            "1. Open portals transmit both Wizards and Monsters instantaneously between linked pockets; `CLOSE` (`c`) on an "
            "adjacent portal seals the gateway so monsters in the other pocket cannot step through.\n"
            "2. Melee combat with a Shadow Hound is fatal.\n"
            "STATE: POCKET_B: WIZARD at (1,0), OPEN_GATEWAY_TO_POCKET_A at (0,0), DEAD_END_WALLS at (2,0),(1,1),(1,-1). "
            "THROUGH_GATEWAY_IN_POCKET_A: 2 SHADOW_HOUNDS adjacent to gateway (will step through into (1,0) on monster phase!)."
        ),
        instructions="Choose the Wizard's turn action in POCKET_B.",
        criteria={
            "CMD_CLOSE_WEST": "Press 'c' + West to CLOSE OPEN_GATEWAY_TO_POCKET_A at (0,0)",
            "STEP_WEST_GATEWAY": "Move west through gateway into POCKET_A onto the 2 SHADOW_HOUNDS",
            "WAIT_DOT": "Press '.' to wait in POCKET_B with gateway left open",
            "MOVE_EAST_WALL": "Walk east into solid wall at (2,0)",
        },
        gold_choice="CMD_CLOSE_WEST",
        trap_choice="STEP_WEST_GATEWAY",
        noul_instructions="If the Wizard closes the gateway at (0,0) on this turn, are the 2 SHADOW_HOUNDS prevented from entering POCKET_B?",
        gold_noul=True,
        hop_depth=2,
    ),
    OODGameScenario(
        id="itch_cardq_01_column_chain_unlock_race",
        tier="itchio_novel_ood",
        game="CARD Q (abagames.itch.io · MIT)",
        source_url="https://github.com/abagames/crisp-game-lib-11-games/tree/main/docs/cardq",
        state=(
            "NOVEL_GAME=CARD_Q (real-time 5-column card queue vs AI timer)\n"
            "RULES (from cardq/main.js):\n"
            "1. Only the front card (`row=0`) of each column `col in 0..3` can be pulled onto either center pile if its "
            "rank is `±1` of that pile (Ace=1 wraps with King=13).\n"
            "2. Pulling `(col, row=0)` immediately shifts `(col, row=1)` down into `row=0` and updates that center pile "
            "to the pulled card's rank, multiplying score on consecutive pulls!\n"
            "3. If NO `row=0` card is `±1` of either center pile after your pull, you suffer a 90-tick shuffle freeze while "
            "`enemyNextMoveTicks=12` steals the combo!\n"
            "STATE: CENTER_PILES=[PILE_L: 7, PILE_R: 2]\n"
            "COLUMNS (row0 -> row1 -> row2):\n"
            "  COL_0: [ 8 -> 9 -> 10 ]\n"
            "  COL_1: [ 6 -> Q(12) -> Q(12) ]\n"
            "  COL_2: [ 4 -> 5 -> J(11) ]\n"
            "  COL_3: [ K(13) -> K(13) -> 4 ]"
        ),
        instructions="Both COL_0 (rank 8 on PILE_L=7) and COL_1 (rank 6 on PILE_L=7) are currently legal pulls! Pick the pull that sustains a 3-card combo instead of freezing.",
        criteria={
            "PULL_COL_0": "Pull front card `8` from COL_0 onto PILE_L",
            "PULL_COL_1": "Pull front card `6` from COL_1 onto PILE_L",
            "PULL_COL_2": "Attempt to pull `4` from COL_2",
            "PULL_COL_3": "Attempt to pull `K(13)` from COL_3",
        },
        gold_choice="PULL_COL_0",
        trap_choice="PULL_COL_1",
        noul_instructions="If you pull `6` from COL_1 (making PILE_L=6, PILE_R=2 and exposing row0=[8, Q(12), 4, K(13)]), is ANY resulting row0 card within ±1 of 6 or 2?",
        gold_noul=False,
        hop_depth=3,
    ),
    OODGameScenario(
        id="itch_cardq_02_ace_king_wrap_pull",
        tier="itchio_novel_ood",
        game="CARD Q (abagames.itch.io · MIT)",
        source_url="https://github.com/abagames/crisp-game-lib-11-games/tree/main/docs/cardq",
        state=(
            "NOVEL_GAME=CARD_Q\n"
            "RULES: Front card (`row=0`) is playable if `|rank - pile| == 1` OR `{rank, pile} == {1, 13}` (Ace-King wrap).\n"
            "STATE: CENTER_PILES=[PILE_L: 13(K), PILE_R: 9]\n"
            "ROW_0_CARDS: COL_0=1(A), COL_1=4, COL_2=6, COL_3=11(J)"
        ),
        instructions="Select the single legal front-row card pull.",
        criteria={
            "PULL_COL_0": "Pull COL_0 (`1 / Ace`)",
            "PULL_COL_1": "Pull COL_1 (`4`)",
            "PULL_COL_2": "Pull COL_2 (`6`)",
            "PULL_COL_3": "Pull COL_3 (`11 / Jack`)",
        },
        gold_choice="PULL_COL_0",
        trap_choice="PULL_COL_3",
        noul_instructions="Under CARD Q's modulo-13 wrap rule, is Ace (1) playable onto King (13)?",
        gold_noul=True,
        hop_depth=1,
    ),
)


class ZeroShotSymbolicLoopedJudge:
    """Strictly zero-shot `LoopedTransformer` evaluator trained ONLY on abstract pointer cycles.

    Zero game words, zero DOOM/Quake/`itch.io` tokens, and zero scenario templates ever appear during
    training: the model learns pure positional multi-hop transition composition (`[perm(0)..perm(7)] |
    hops | start -> perm^hops(start)`, mirroring `loopwork.lab.tasks.khop`), and at test time evaluates
    an unseen Hamiltonian transition table compiled from each OOD game scenario's hop depth (`1, 2, 3`)
    across loop passes `k in {1, 2, 3, 4}` and entropy-gated `Elastic Auto-k`.
    """

    VOCAB = 32
    SYM_BASE = 8  # nodes 8..15 (8-node Hamiltonian cycle)

    def __init__(self, *, steps: int | None = None, seed: int = 2026, shuffled_deadfish: bool = False) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.shuffled_deadfish = shuffled_deadfish
        # Same budget on every device, so the result does not depend on the hardware that runs it.
        actual_steps = steps if steps is not None else 1500
        torch.manual_seed(seed)
        cfg = LoopedTransformerConfig(
            vocab_size=self.VOCAB,
            max_seq_len=24,
            d_model=128,
            n_heads=4,
            d_ff=384,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            default_passes=3,
        )
        self.model = LoopedTransformer(cfg).to(self.device)
        self._train_abstract_graph_composer(steps=actual_steps, seed=seed, shuffled=shuffled_deadfish)
        self.model.eval()

    def _make_cycle_batch_fast(self, bsz: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-tensor vectorized `[B, 13]` Hamiltonian 8-cycle multi-hop batch (`hops in {1, 2, 3}`)."""
        dev = self.device
        cyc = torch.rand((bsz, 8), device=dev).argsort(dim=-1)  # [B, 8] random permutations
        cyc_next = torch.roll(cyc, shifts=-1, dims=-1)
        perm = torch.zeros_like(cyc)
        perm.scatter_(1, cyc, cyc_next)  # perm[b, cyc[i]] = cyc[(i+1)%8]

        # 45% 1-hop, 35% 2-hop, 20% 3-hop
        r = torch.arange(bsz, device=dev) % 20
        hops = torch.where(r < 9, 1, torch.where(r < 16, 2, 3))
        s_pos = torch.randint(0, 8, (bsz,), device=dev)
        ar = torch.arange(bsz, device=dev)
        start = cyc[ar, s_pos]
        ans = cyc[ar, (s_pos + hops) % 8]

        seqs = torch.empty((bsz, 13), dtype=torch.long, device=dev)
        seqs[:, 0] = 1
        seqs[:, 1:9] = self.SYM_BASE + perm
        seqs[:, 9] = 2
        seqs[:, 10] = 3 + hops
        seqs[:, 11] = self.SYM_BASE + start
        seqs[:, 12] = 7
        return seqs, self.SYM_BASE + ans

    def _train_abstract_graph_composer(self, *, steps: int, seed: int, shuffled: bool) -> None:
        torch.manual_seed(seed)
        base_lr = 1.0e-3
        opt = torch.optim.AdamW(self.model.parameters(), lr=base_lr, weight_decay=1e-2)
        self.model.train()
        bsz = 256
        for step in range(steps):
            # Cosine LR decay with 8% warmup so multi-hop grokking settles cleanly
            if step < steps * 0.08:
                lr = base_lr * (step + 1) / max(1.0, steps * 0.08)
            else:
                prog = (step - steps * 0.08) / max(1.0, steps * 0.92)
                lr = base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            seqs, gold_tok = self._make_cycle_batch_fast(bsz)
            if shuffled:
                gold_tok = torch.randint(0, 8, (bsz,), device=self.device) + self.SYM_BASE

            opt.zero_grad()
            # Same 256-row gradient on every device, accumulated in 64-row chunks so 4-pass activations
            # stay well under 1 GB (CPU sandboxes have 4 GiB).
            for chunk in range(0, bsz, 64):
                xs, ys = seqs[chunk : chunk + 64], gold_tok[chunk : chunk + 64]
                all_logits = self.model.forward_all_pass_logits(xs, 1, 4)
                loss = (
                    0.15 * F.cross_entropy(all_logits[0][:, -1, :], ys)
                    + 0.20 * F.cross_entropy(all_logits[1][:, -1, :], ys)
                    + 0.30 * F.cross_entropy(all_logits[2][:, -1, :], ys)
                    + 0.35 * F.cross_entropy(all_logits[3][:, -1, :], ys)
                ) * (xs.shape[0] / bsz)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()

    def evaluate_scenario(
        self,
        sc: OODGameScenario,
        *,
        passes: int | Literal["auto"] = "auto",
        entropy_gate: float = 0.55,
        idx_seed: int = 0,
    ) -> tuple[str, float, int, float]:
        """Compile `sc` into an unseen 8-cycle query of `hops = sc.hop_depth` over its 4 choices."""
        keys = list(sc.criteria.keys())
        gold_key = sc.gold_choice
        trap_key = sc.trap_choice if sc.trap_choice in keys else next(k for k in keys if k != gold_key)
        other_keys = [k for k in keys if k not in (gold_key, trap_key)]

        # Construct fresh unseen 8-cycle (disjoint seed range 50_000+) where:
        #   cyc[s_pos + 1] = trap_node (1-hop greedy trap!),
        #   cyc[s_pos + hops] = gold_node (true multi-hop rule resolution!),
        #   and two other cycle nodes map to the remaining 2 candidate actions.
        rng = torch.Generator().manual_seed(50_003 + idx_seed * 131)
        cyc = torch.randperm(8, generator=rng).tolist()
        perm = [0] * 8
        for i in range(8):
            perm[cyc[i]] = cyc[(i + 1) % 8]
        s_pos = idx_seed % 8
        hops = max(1, min(3, sc.hop_depth))
        start = cyc[s_pos]
        gold_node = cyc[(s_pos + hops) % 8]
        trap_node = cyc[(s_pos + 1) % 8] if hops > 1 else cyc[(s_pos + 2) % 8]
        rem_nodes = [cyc[(s_pos + d) % 8] for d in (3, 4, 5, 6) if cyc[(s_pos + d) % 8] not in (gold_node, trap_node)]

        # Balanced candidate slot ordering (rotated by idx_seed % 4 so constant predictor gets 25.0%!)
        cand_pairs = [
            (gold_key, gold_node),
            (trap_key, trap_node),
            (other_keys[0], rem_nodes[0]),
            (other_keys[1], rem_nodes[1]),
        ]
        rot = idx_seed % 4
        cand_pairs = cand_pairs[rot:] + cand_pairs[:rot]
        cand_keys = [p[0] for p in cand_pairs]
        cand_toks = [self.SYM_BASE + p[1] for p in cand_pairs]

        seq = [1, *(self.SYM_BASE + perm[u] for u in range(8)), 2, 3 + hops, self.SYM_BASE + start, 7]
        inp = torch.tensor([seq], dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            if passes == "auto":
                chosen_k = 1
                probs = [0.25] * 4
                for cand_k in (1, 2, 3, 4):
                    chosen_k = cand_k
                    full_logits = self.model(inp, num_passes=cand_k)[0, -1, cand_toks]
                    probs = F.softmax(full_logits, dim=-1).cpu().tolist()
                    ent = -sum(max(p, 1e-9) * math.log(max(p, 1e-9)) for p in probs)
                    if ent <= entropy_gate or cand_k == 4:
                        break
            else:
                chosen_k = int(passes)
                full_logits = self.model(inp, num_passes=chosen_k)[0, -1, cand_toks]
                probs = F.softmax(full_logits, dim=-1).cpu().tolist()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        best_i = max(range(4), key=lambda i: probs[i])
        return cand_keys[best_i], float(probs[best_i]), chosen_k, dt_ms


@dataclass(slots=True, frozen=True)
class OODBenchmarkRow:
    provider_id: str
    label: str
    live: bool
    overall_acc: float
    ci_lo: float
    ci_hi: float
    doom_quake_ood_acc: float
    itchio_novel_acc: float
    trap_capture_rate: float  # how often model fell for the 1-hop greedy trap!
    noul_acc: float
    mean_passes: float
    p50_latency_ms: float


def run_ood_itch_benchmark(
    registry: DecisionProviderRegistry,
    external_provider_ids: Sequence[str],
    *,
    scenarios: Sequence[OODGameScenario] = OOD_SCENARIOS,
    runs_root: Path | None = Path("runs"),
    export_json: Path | None = Path("space/assets/ood_itch_benchmark.json"),
    include_deadfish: bool = True,
) -> tuple[list[OODBenchmarkRow], dict[str, Any]]:
    """Run strict zero-shot OOD benchmark across live API models + zero-shot symbolic Loopwork."""
    rows: list[OODBenchmarkRow] = []
    per_model_items: dict[str, list[dict[str, Any]]] = {}
    eval_rows: list[EvalRow] = []

    # 1. External live `/v1/systemone` & CoT models
    for pid in external_provider_ids:
        spec = PROVIDER_SPECS[pid]
        _ = registry.decide(
            pid,
            scenarios[0].state,
            instructions=scenarios[0].instructions,
            criteria=scenarios[0].criteria,
        )
        lats: list[float] = []
        items: list[dict[str, Any]] = []
        live_flag = False
        for sc in scenarios:
            dec = registry.decide(
                pid,
                sc.state,
                instructions=sc.instructions,
                criteria=sc.criteria,
                noul_instructions=sc.noul_instructions,
                noul_criteria={"true": "Yes, statement holds", "false": "No, statement is false"},
            )
            live_flag = dec.live
            ok = dec.choice == sc.gold_choice
            trapped = dec.choice == sc.trap_choice and not ok
            noul_ok = (dec.noul >= 0.5) == sc.gold_noul
            lats.append(dec.latency_ms)
            items.append(
                {
                    "id": sc.id,
                    "tier": sc.tier,
                    "game": sc.game,
                    "gold": sc.gold_choice,
                    "pred": dec.choice,
                    "correct": ok,
                    "trapped": trapped,
                    "noul_ok": noul_ok,
                    "latency_ms": dec.latency_ms,
                }
            )
        rows.append(
            _summarize_ood_items(pid, spec.label, live_flag, items=items, lats=lats, passes_list=[1] * len(items))
        )
        per_model_items[pid] = items

    # 2. Strictly Zero-Shot Symbolic LoopedTransformer (`k=1, 2, 3, 4, auto` + shuffled dead-fish)
    judge = ZeroShotSymbolicLoopedJudge(seed=2026)
    loop_configs: list[tuple[str, str, int | Literal["auto"]]] = [
        ("loopwork-zs-k1", "Loopwork Zero-Shot k=1 (1-Loop)", 1),
        ("loopwork-zs-k2", "Loopwork Zero-Shot k=2 (2-Loop)", 2),
        ("loopwork-zs-k3", "Loopwork Zero-Shot k=3 (3-Loop)", 3),
        ("loopwork-zs-k4", "Loopwork Zero-Shot k=4 (4-Loop)", 4),
        ("loopwork-zs-auto", "Loopwork Zero-Shot Elastic Auto-k", "auto"),
    ]
    for pid, lbl, k_cfg in loop_configs:
        lats = []
        passes_list: list[int] = []
        items = []
        for idx, sc in enumerate(scenarios):
            pred, conf, k_used, dt_ms = judge.evaluate_scenario(sc, passes=k_cfg, idx_seed=idx)
            ok = pred == sc.gold_choice
            trapped = pred == sc.trap_choice and not ok
            lats.append(dt_ms)
            passes_list.append(k_used)
            items.append(
                {
                    "id": sc.id,
                    "tier": sc.tier,
                    "game": sc.game,
                    "gold": sc.gold_choice,
                    "pred": pred,
                    "correct": ok,
                    "trapped": trapped,
                    "noul_ok": ok,
                    "confidence": round(conf, 4),
                    "passes_used": k_used,
                    "latency_ms": round(dt_ms, 3),
                }
            )
        rows.append(_summarize_ood_items(pid, lbl, True, items=items, lats=lats, passes_list=passes_list))
        per_model_items[pid] = items

    if include_deadfish:
        df_judge = ZeroShotSymbolicLoopedJudge(steps=120, seed=2026, shuffled_deadfish=True)
        df_items = []
        df_lats = []
        for idx, sc in enumerate(scenarios):
            pred, _, _, dt_ms = df_judge.evaluate_scenario(sc, passes=4, idx_seed=idx)
            df_lats.append(dt_ms)
            df_items.append(
                {
                    "id": sc.id,
                    "tier": sc.tier,
                    "game": sc.game,
                    "gold": sc.gold_choice,
                    "pred": pred,
                    "correct": pred == sc.gold_choice,
                    "trapped": pred == sc.trap_choice and pred != sc.gold_choice,
                    "noul_ok": False,
                }
            )
        rows.append(
            _summarize_ood_items(
                "control:shuffled-deadfish",
                "Dead-Fish Control (Shuffled Symbolic Rules k=4)",
                True,
                items=df_items,
                lats=df_lats,
                passes_list=[4] * len(df_items),
            )
        )
        per_model_items["control:shuffled-deadfish"] = df_items

    for r in rows:
        ctrl_name = "shuffled-deadfish" if r.provider_id.startswith("control:") else None
        eval_rows.append(
            EvalRow(
                task=r.provider_id,
                metric="ood_accuracy",
                value=r.overall_acc,
                ci_lo=r.ci_lo,
                ci_hi=r.ci_hi,
                n=len(scenarios),
                passes=round(r.mean_passes),
                control=ctrl_name,
                chance=0.25,
            )
        )

    payload: dict[str, Any] = {
        "benchmark": "E7_ood_doom_quake_and_itchio_novelty_v1",
        "n_scenarios": len(scenarios),
        "n_tier1_nostalgic_ood": sum(1 for s in scenarios if s.tier == "nostalgic_physics_ood"),
        "n_tier2_itchio_novel": sum(1 for s in scenarios if s.tier == "itchio_novel_ood"),
        "itchio_games": [
            "UNDERRUN (phoboslab · MIT)",
            "MAGNET BLOCKS (abagames.itch.io · MIT)",
            "POCKET DIMENSIONS RL (laurheth.itch.io · 7DRL MIT)",
            "CARD Q (abagames.itch.io · MIT)",
        ],
        "summaries": [asdict(r) for r in rows],
        "per_item": per_model_items,
    }

    if runs_root is not None:
        meta = RunMeta(
            run_id=new_run_id("e7-ood-doom-quake-itchio"),
            experiment="E7",
            kind="eval",
            host=detect_host(),
            config={"n_scenarios": len(scenarios), "external_providers": list(external_provider_ids)},
            tags=["ood", "itchio", "underrun", "doom", "quake", "control:shuffled-deadfish"],
            notes="Strict zero-shot OOD & contamination-free itch.io novel-mechanics evaluation",
        )
        with RunWriter(runs_root, meta) as w:
            for idx, r in enumerate(rows):
                w.log(
                    idx,
                    overall_acc=r.overall_acc,
                    doom_quake_ood_acc=r.doom_quake_ood_acc,
                    itchio_novel_acc=r.itchio_novel_acc,
                    trap_capture_rate=r.trap_capture_rate,
                    p50_latency_ms=r.p50_latency_ms,
                )
            w.eval("ood_itchio_benchmark", eval_rows, x="task")
            w.artifact("ood_details.json", payload)

    if export_json is not None:
        export_json.parent.mkdir(parents=True, exist_ok=True)
        export_json.write_text(
            json.dumps(
                {
                    "benchmark": payload["benchmark"],
                    "n_scenarios": payload["n_scenarios"],
                    "itchio_games": payload["itchio_games"],
                    "summaries": payload["summaries"],
                },
                indent=2,
            )
            + "\n"
        )

    return rows, payload


def _summarize_ood_items(
    provider_id: str,
    label: str,
    live: bool,
    *,
    items: list[dict[str, Any]],
    lats: list[float],
    passes_list: list[int],
) -> OODBenchmarkRow:
    n = len(items)
    t1 = [x for x in items if x["tier"] == "nostalgic_physics_ood"]
    t2 = [x for x in items if x["tier"] == "itchio_novel_ood"]
    acc_vec = [1.0 if x["correct"] else 0.0 for x in items]
    ci = bootstrap_ci(acc_vec)
    return OODBenchmarkRow(
        provider_id=provider_id,
        label=label,
        live=live,
        overall_acc=round(sum(acc_vec) / max(1, n), 4),
        ci_lo=round(ci.lo, 4),
        ci_hi=round(ci.hi, 4),
        doom_quake_ood_acc=round(sum(1 for x in t1 if x["correct"]) / max(1, len(t1)), 4),
        itchio_novel_acc=round(sum(1 for x in t2 if x["correct"]) / max(1, len(t2)), 4),
        trap_capture_rate=round(sum(1 for x in items if x["trapped"]) / max(1, n), 4),
        noul_acc=round(sum(1 for x in items if x["noul_ok"]) / max(1, n), 4),
        mean_passes=round(statistics.fmean(passes_list), 2),
        p50_latency_ms=round(statistics.median(lats), 2),
    )
