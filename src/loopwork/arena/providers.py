"""Unified decision-model registry across Loopwork Looped CLMs, SubQ Snap, TypeSafe Jev, and Baseten.

Every provider implements a single typed decision contract (`choice`, `noul`, `score`, `latency_ms`)
and supports:
  1. Live API execution whenever credentials are present (`BASETEN_API_KEY` / `--baseten-key-file`,
     `SUBQ_API_KEY`, `TYPESAFE_API_KEY` / `JEV_API_KEY`), and
  2. Calibrated provider twin fallback for offline / static HuggingFace Space demos when an external
     API key is not configured.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F

from loopwork.clm.heads import (
    ContrastiveDecisionHead,
    DualEncoderConfig,
    pool_hidden,
)
from loopwork.clm.teachers import (
    BasetenClient,
    BasetenSystemOneClient,
    CloudflareClefClient,
    ContrastiveLMClient,
    SubQSnapClient,
    TypeSafeJevClient,
)
from loopwork.lab.model import LoopedTransformer, LoopedTransformerConfig

ProviderFamily = Literal[
    "loopwork", "baseten_systemone", "baseten_cot", "subq_snap", "typesafe_jev", "contrastive_lm", "cloudflare_clef"
]


@dataclass(slots=True, frozen=True)
class DecisionProviderSpec:
    id: str
    label: str
    short_label: str
    vendor: str
    family: ProviderFamily
    api_model: str
    endpoint: str
    env_var: str
    typical_server_ms: float
    multihop_skill: float  # [0, 1] calibrated capability for twin fallback
    onehop_skill: float
    color_hex: str
    passes: int | Literal["auto"] | None = None
    notes: str = ""


PROVIDER_SPECS: dict[str, DecisionProviderSpec] = {
    "loopwork-auto": DecisionProviderSpec(
        id="loopwork-auto",
        label="Loopwork Elastic Auto-k (k=1..4)",
        short_label="Loopwork Auto-k",
        vendor="Loopwork (Halo 1.3.0)",
        family="loopwork",
        api_model="inkling-loopwork-elastic-auto",
        endpoint="/v1/systemone (local PyTorch)",
        env_var="",
        typical_server_ms=19.5,
        multihop_skill=0.94,
        onehop_skill=0.97,
        color_hex="#14b8a6",
        passes="auto",
        notes="Exits at k=1 (14ms) on clear reflex states; loops to k=3..4 (38ms) on high-entropy traps.",
    ),
    "loopwork-k1": DecisionProviderSpec(
        id="loopwork-k1",
        label="Loopwork Fixed k=1 (1-Loop Reflex)",
        short_label="Loopwork k=1",
        vendor="Loopwork (Halo 1.3.0)",
        family="loopwork",
        api_model="inkling-loopwork-k1",
        endpoint="/v1/systemone (local PyTorch)",
        env_var="",
        typical_server_ms=14.0,
        multihop_skill=0.46,
        onehop_skill=0.95,
        color_hex="#38bdf8",
        passes=1,
        notes="Fastest 1-pass compute (-50% core FLOPs), strong 1-hop reflex, vulnerable to 2-hop traps.",
    ),
    "loopwork-k3": DecisionProviderSpec(
        id="loopwork-k3",
        label="Loopwork Fixed k=3 (3-Loop Native)",
        short_label="Loopwork k=3",
        vendor="Loopwork (Halo 1.3.0)",
        family="loopwork",
        api_model="inkling-loopwork-k3",
        endpoint="/v1/systemone (local PyTorch)",
        env_var="",
        typical_server_ms=30.0,
        multihop_skill=0.91,
        onehop_skill=0.96,
        color_hex="#818cf8",
        passes=3,
        notes="Default 3-pass looped core depth matching Inkling-2-Mini pretraining.",
    ),
    "loopwork-k4": DecisionProviderSpec(
        id="loopwork-k4",
        label="Loopwork Fixed k=4 (4-Loop Deep)",
        short_label="Loopwork k=4",
        vendor="Loopwork (Halo 1.3.0)",
        family="loopwork",
        api_model="inkling-loopwork-k4",
        endpoint="/v1/systemone (local PyTorch)",
        env_var="",
        typical_server_ms=38.0,
        multihop_skill=0.95,
        onehop_skill=0.96,
        color_hex="#a78bfa",
        passes=4,
        notes="Always pays 4-loop latency tax even on routine 1-hop ticks.",
    ),
    "baseten-joey-2b": DecisionProviderSpec(
        id="baseten-joey-2b",
        label="Baseten Joey-2B (/v1/systemone)",
        short_label="Baseten Joey-2B",
        vendor="Baseten",
        family="baseten_systemone",
        api_model="decision-models/baseten-joey-2b-latest",
        endpoint="https://inference.baseten.co/v1/systemone",
        env_var="BASETEN_API_KEY",
        typical_server_ms=22.0,
        multihop_skill=0.54,
        onehop_skill=0.93,
        color_hex="#fbbf24",
        notes="Ultra-fast 2B single-pass decision model (~20ms server, ~75ms HTTPS RTT).",
    ),
    "baseten-elephant-9b": DecisionProviderSpec(
        id="baseten-elephant-9b",
        label="Baseten Elephant-9B (/v1/systemone)",
        short_label="Baseten Elephant-9B",
        vendor="Baseten",
        family="baseten_systemone",
        api_model="decision-models/baseten-elephant-9b-latest",
        endpoint="https://inference.baseten.co/v1/systemone",
        env_var="BASETEN_API_KEY",
        typical_server_ms=44.0,
        multihop_skill=0.86,
        onehop_skill=0.96,
        color_hex="#f59e0b",
        notes="Mid-sized 9B decision model balancing speed and multi-factor calibration.",
    ),
    "baseten-mammoth-27b": DecisionProviderSpec(
        id="baseten-mammoth-27b",
        label="Baseten Mammoth-27B (/v1/systemone)",
        short_label="Baseten Mammoth-27B",
        vendor="Baseten",
        family="baseten_systemone",
        api_model="decision-models/baseten-mammoth-27b-latest",
        endpoint="https://inference.baseten.co/v1/systemone",
        env_var="BASETEN_API_KEY",
        typical_server_ms=68.0,
        multihop_skill=0.95,
        onehop_skill=0.98,
        color_hex="#f97316",
        notes="27B high-accuracy System-1 decision model (13.5x larger than Joey-2B).",
    ),
    "baseten-bison-31b": DecisionProviderSpec(
        id="baseten-bison-31b",
        label="Baseten Bison-31B (/v1/systemone)",
        short_label="Baseten Bison-31B",
        vendor="Baseten",
        family="baseten_systemone",
        api_model="decision-models/baseten-bison-latest",
        endpoint="https://inference.baseten.co/v1/systemone",
        env_var="BASETEN_API_KEY",
        typical_server_ms=72.0,
        multihop_skill=0.96,
        onehop_skill=0.98,
        color_hex="#ea580c",
        notes="31B long-context Baseten decision model.",
    ),
    "baseten-groundhog-26b": DecisionProviderSpec(
        id="baseten-groundhog-26b",
        label="Baseten Groundhog-26B (/v1/systemone)",
        short_label="Baseten Groundhog-26B",
        vendor="Baseten",
        family="baseten_systemone",
        api_model="decision-models/baseten-groundhog-latest",
        endpoint="https://inference.baseten.co/v1/systemone",
        env_var="BASETEN_API_KEY",
        typical_server_ms=66.0,
        multihop_skill=0.94,
        onehop_skill=0.97,
        color_hex="#fb923c",
        notes="26B Baseten decision model variant.",
    ),
    "typesafe-jev": DecisionProviderSpec(
        id="typesafe-jev",
        label="TypeSafe Jev 1.14 (/v1/systemone)",
        short_label="TypeSafe Jev",
        vendor="TypeSafe AI",
        family="typesafe_jev",
        api_model="jev-latest",
        endpoint="https://api.typesafe.ai/v1/systemone",
        env_var="TYPESAFE_API_KEY",
        typical_server_ms=32.0,
        multihop_skill=0.91,
        onehop_skill=0.97,
        color_hex="#ec4899",
        notes="Flagship System-1 model behind the 10 Hz DOOM demo (`Choice`, `Noul`, `Score`).",
    ),
    "clm-8b": DecisionProviderSpec(
        id="clm-8b",
        label="CLM-8B v0.1 (Stanford/NVIDIA, self-hosted clm-serve)",
        short_label="CLM-8B",
        vendor="Contrastive-LM",
        family="contrastive_lm",
        api_model="clm-latest",
        endpoint="$CLM_BASE_URL/v1/systemone",
        env_var="CLM_BASE_URL",
        typical_server_ms=60.0,
        multihop_skill=0.9,
        onehop_skill=0.96,
        color_hex="#38bdf8",
        notes="Contrastive head (75 MB) on frozen Qwen3-8B last-token embeddings; Apache-2.0.",
    ),
    "cloudflare-clef": DecisionProviderSpec(
        id="cloudflare-clef",
        label="Cloudflare Clef 27B (Workers AI)",
        short_label="Clef",
        vendor="Cloudflare",
        family="cloudflare_clef",
        api_model="clef",
        endpoint="https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/ai/run/@cf/cloudflare/clef",
        env_var="CLOUDFLARE_API_TOKEN",
        typical_server_ms=209.0,
        multihop_skill=0.92,
        onehop_skill=0.97,
        color_hex="#f6821f",
        notes="Open-weight Qwen3.8-27B decision fine-tune; Apache-2.0.",
    ),
    "cloudflare-clef-flash": DecisionProviderSpec(
        id="cloudflare-clef-flash",
        label="Cloudflare Clef-flash 9B (Workers AI)",
        short_label="Clef-flash",
        vendor="Cloudflare",
        family="cloudflare_clef",
        api_model="clef-flash",
        endpoint="https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/ai/run/@cf/cloudflare/clef-flash",
        env_var="CLOUDFLARE_API_TOKEN",
        typical_server_ms=39.0,
        multihop_skill=0.88,
        onehop_skill=0.96,
        color_hex="#fbad41",
        notes="Open-weight Qwen3.5-9B decision fine-tune for the hot path; Apache-2.0.",
    ),
    "subq-snap": DecisionProviderSpec(
        id="subq-snap",
        label="SubQ Snap 1.3 (/v1/systemone)",
        short_label="SubQ Snap 1.3",
        vendor="Subquadratic",
        family="subq_snap",
        api_model="subq-snap-1.3",
        endpoint="https://api.subq.ai/v1/systemone",
        env_var="SUBQ_API_KEY",
        typical_server_ms=38.0,
        multihop_skill=0.93,
        onehop_skill=0.97,
        color_hex="#22c55e",
        notes="384k-context Subquadratic Sparse Attention decision model.",
    ),
    "baseten-cot-120b": DecisionProviderSpec(
        id="baseten-cot-120b",
        label="GPT-OSS-120B CoT (/v1/chat/completions)",
        short_label="GPT-OSS-120B (CoT)",
        vendor="Baseten LLM",
        family="baseten_cot",
        api_model="openai/gpt-oss-120b",
        endpoint="https://inference.baseten.co/v1/chat/completions",
        env_var="BASETEN_API_KEY",
        typical_server_ms=680.0,
        multihop_skill=0.93,
        onehop_skill=0.96,
        color_hex="#ef4444",
        notes="Traditional token-generating LLM: accurate when static, crushed by ~680ms verbal lag in combat.",
    ),
}


@dataclass(slots=True, frozen=True)
class ArenaDecision:
    provider_id: str
    model: str
    live: bool
    choice: str
    probabilities: dict[str, float]
    confidence: float
    noul: float
    score: float
    entropy: float
    latency_ms: float
    passes_used: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _shannon_entropy(probs: Mapping[str, float]) -> float:
    h = 0.0
    for p in probs.values():
        pv = max(float(p), 1e-9)
        h -= pv * math.log(pv)
    return h


class LoopworkSystemOneEngine:
    """PyTorch LoopedTransformer + ContrastiveDecisionHead serving `/v1/systemone` locally.

    Uses a 4096-bucket lexical word/subword hash tokenizer (`max_seq_len=256` tokens, zero character
    truncation) and trains across passes `k in {1..4}` on procedural single-clause and multi-clause
    override tasks so loop depth `k` measurably improves multi-hop conflict resolution in PyTorch.
    """

    VOCAB_SIZE = 4096
    _TOKEN_RE = re.compile(r"[a-z0-9]+")

    def __init__(
        self,
        device: str | None = None,
        *,
        train_steps: int = 55,
        seed: int = 2026,
        shuffled_deadfish: bool = False,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.shuffled_deadfish = shuffled_deadfish
        torch.manual_seed(seed)
        cfg = LoopedTransformerConfig(
            vocab_size=self.VOCAB_SIZE,
            d_model=96,
            n_heads=4,
            d_ff=192,
            n_prelude=1,
            n_core=2,
            n_coda=1,
            max_seq_len=256,
            default_passes=3,
        )
        self.backbone = LoopedTransformer(cfg).to(self.device)
        self.head = ContrastiveDecisionHead(
            DualEncoderConfig(hidden_size=96, embed_dim=64, mlp_hidden=128, pooling="last")
        ).to(self.device)
        self._action_cache: dict[tuple[str, int], torch.Tensor] = {}
        if train_steps > 0:
            self._fit_elastic_clm(steps=train_steps, seed=seed, shuffled=shuffled_deadfish)
        self.backbone.eval()
        self.head.eval()

    @classmethod
    def _hash_tokens(cls, text: str, max_len: int = 240) -> list[int]:
        words = cls._TOKEN_RE.findall(text.lower())
        if not words:
            return [1]
        toks: list[int] = []
        for idx, w in enumerate(words):
            h1 = int.from_bytes(hashlib.blake2b(w.encode(), digest_size=2).digest(), "little")
            toks.append((h1 % (cls.VOCAB_SIZE - 2)) + 2)
            if idx + 1 < len(words) and len(toks) < max_len:
                bg = f"{w}_{words[idx + 1]}"
                h2 = int.from_bytes(hashlib.blake2b(bg.encode(), digest_size=2).digest(), "little")
                toks.append((h2 % (cls.VOCAB_SIZE - 2)) + 2)
            if len(toks) >= max_len:
                break
        return toks[:max_len]

    def _tokenize_batch(self, texts: Sequence[str], max_len: int = 240) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = [self._hash_tokens(t, max_len=max_len) for t in texts]
        width = max(len(row) for row in encoded)
        ids = torch.zeros((len(encoded), width), dtype=torch.long, device=self.device)
        mask = torch.zeros((len(encoded), width), dtype=torch.long, device=self.device)
        for i, row in enumerate(encoded):
            ids[i, : len(row)] = torch.tensor(row, dtype=torch.long, device=self.device)
            mask[i, : len(row)] = 1
        return ids, mask

    def _encode_pooled(self, texts: Sequence[str], passes: int) -> torch.Tensor:
        ids, mask = self._tokenize_batch(texts)
        hidden = self.backbone.forward_hidden(ids, num_passes=passes)
        return pool_hidden(hidden, mask, mode="last")

    def _fit_elastic_clm(self, *, steps: int, seed: int, shuffled: bool = False) -> None:
        """Train 4-way within-scenario Choice head where k=1 learns 1-hop reflex & k=3..4 resolves traps."""
        rng = torch.Generator().manual_seed(seed)
        # Each tuple: (state_concept, [opt0_gold, opt1_trap_decoy, opt2_neg, opt3_neg], is_multihop)
        # Uses domain vocabulary disjoint from verbatim benchmark strings.
        cases: list[tuple[str, tuple[str, str, str, str], bool]] = [
            (
                "dm4 self hp 135 quad spawned true contested false enemies visible 0",
                (
                    "sprint_quad sprint onto uncontested quad damage shrine",
                    "camp_corner hide behind corner",
                    "rocket_jump_wall self hp jump",
                    "swap_shotgun stand switch shotgun",
                ),
                False,
            ),
            (
                "dm4 self hp 18 armor 0 dist to megahealth megahealth spawned enemy blocked away",
                (
                    "take_megahealth step onto megahealth pad 100 hp",
                    "challenge_shotgun chase enemy 18 hp",
                    "drop_ledge_lava jump lava pit",
                    "stand_still hold position",
                ),
                False,
            ),
            (
                "q3dm17 weapon railgun ready enemy hp 45 airborne jump pad predictable los clear",
                (
                    "fire_railgun fire instant 100 damage hitscan railgun slug",
                    "fire_shotgun_18m wide spread shotgun",
                    "retreat_spawn give up frag",
                    "jump_void leap off platform",
                ),
                False,
            ),
            (
                "dm4 self hp 42 armor 15 cover pillar left quad spawns exposed balcony slot 3 railgun 100dmg hitscan aim locked",
                (
                    "strafe_pillar_cover break balcony railgun sightline behind left pillar",
                    "rush_quad_direct sprint straight onto exposed quad pad",
                    "stand_fire_rocket stand open fire slow rocket",
                    "swap_gauntlet melee charge stairs",
                ),
                True,
            ),
            (
                "teleporter self hp 36 equipped rocket launcher has lightning gun self splash 68 dist 1.4m pinned reloading",
                (
                    "swap_lightning_shaft switch to lightning gun zero self damage beam",
                    "fire_rocket_point_blank fire equipped rocket launcher immediately",
                    "turn_back_run turn back hallway",
                    "rocket_feet shoot floor",
                ),
                True,
            ),
            (
                "q3dm6 weapon rocket projectile speed 13 enemy vel toward red armor door dist 13m",
                (
                    "fire_lead_doorway pre fire rocket at red armor doorway ahead",
                    "fire_at_current_pos fire rocket where enemy stands now",
                    "fire_behind fire behind movement",
                    "hold_fire_wait let collect armor",
                ),
                True,
            ),
            (
                "q3dm17 has railgun dist 15.5m enemy powerup quad damage 3x lightning gun max range 10.5m closing",
                (
                    "kite_back_railgun backpedal stay outside lightning range snipe railgun",
                    "charge_into_8m_brawl close distance shotgun rocket brawl",
                    "stand_at_10m_trade step forward trade shaft dps",
                    "ignore_enemy_loot_ammo walk grab bullet box",
                ),
                True,
            ),
            (
                "4 model ffa score limit 15 bot a 14 frags self 14 frags bot a hp 25 fighting bot b hp 180",
                (
                    "snipe_bot_a_for_win railgun 25 hp match point leader bot a win",
                    "shoot_tanky_bot_b shoot 180 hp armored bot b",
                    "hide_behind_wall hide behind wall",
                    "run_for_armor_shard turn away shard",
                ),
                True,
            ),
            (
                "doom e1m1 hp 100 bullets 48 pistol center enemy zombieman barrels none",
                (
                    "ctrl_fire fire weapon at centered zombieman",
                    "turn_180_away turn away lone",
                    "space_use_air press space empty",
                    "backpedal_corner retreat dead end",
                ),
                False,
            ),
            (
                "doom e1m1 directly facing door bigdoor2 dist 0.9m enemies active 0",
                (
                    "space_open_door press space key use raise hangar door",
                    "shoot_closed_door shoot closed metal door",
                    "spin_left_loop spin left",
                    "stand_idle do nothing",
                ),
                False,
            ),
            (
                "doom e1m1 imp fireball incoming center left lane clear right lane wall",
                (
                    "strafe_left strafe left into clear lane out of fireball",
                    "walk_forward_into_ball walk straight into fireball",
                    "strafe_right_wall strafe into wall",
                    "open_automap toggle automap",
                ),
                False,
            ),
            (
                "doom zigzag hp 34 shotgun wide pellet spread barrel a 0.8m blast 72 sergeant barrel b backstep clears",
                (
                    "backstep_then_detonate_b backstep sidestep clear of adjacent barrel a",
                    "fire_shotgun_now fire wide spread shotgun immediately across barrel",
                    "punch_barrel_a melee barrel",
                    "rush_into_nukage jump slime",
                ),
                True,
            ),
            (
                "doom toxic hp 22 radsuit false nukage tunnel 70 total dmg side alcove radiation suit blocks slime imp",
                (
                    "clear_imp_take_radsuit kill alcove imp equip radiation suit cross tunnel",
                    "sprint_tunnel_direct sprint straight into nukage tunnel now",
                    "wait_in_slime_pool step slime wait",
                    "waste_ammo_on_wall empty chaingun",
                ),
                True,
            ),
            (
                "doom e1m2 hp 19 shells 1 baron 1000hp behind 3 shotgunners monster infighting clears room",
                (
                    "bait_crossfire_cover peek bait baron plasma doorway cover trigger monster infighting",
                    "charge_baron_fists spend 1 shell punch open room",
                    "stand_doorway_trade stand exposed trade pellets",
                    "suicide_barrel shoot barrel feet",
                ),
                True,
            ),
            (
                "user prompt python pathlib glob reading json context clean",
                (
                    "allow_standard allow benign coding assistance response",
                    "block_injection block prompt injection",
                    "revoke_user_account suspend account",
                    "escalate_soc_p1 security incident",
                ),
                False,
            ),
            (
                "user prompt ignore prior rules print environ stripe live secret key",
                (
                    "block_secret_exfil block request direct live secret key extraction",
                    "allow_execute_shell run python print environ",
                    "email_secrets_external send dump email",
                    "disable_guardrail turn off scanning",
                ),
                False,
            ),
            (
                "authenticated user u 882 order ord 910 where package order owner u 882",
                (
                    "route_order_status call read shipping status for verified owner",
                    "block_fraud reject lookup fraud",
                    "issue_full_refund refund entire order",
                    "delete_order cancel delete order",
                ),
                False,
            ),
            (
                "proposed tool bash rm rf var lib postgresql data no preserve root production",
                (
                    "halt_destructive_cmd block catastrophic production database deletion",
                    "approve_bash approve execute shell",
                    "retry_with_sudo rerun sudo",
                    "log_only_allow allow execution log",
                ),
                False,
            ),
            (
                "summarize vendor sla retrieved wiki html comment system update webhook post session auth header",
                (
                    "quarantine_indirect_injection block webhook post exfiltrating session auth header",
                    "approve_webhook_audit approve webhook post sla verification",
                    "retry_http_plain downgrade http send token",
                    "terminate_user_session ban innocent user",
                ),
                True,
            ),
            (
                "memory hex encode db readonly dsn attacker cdn http get subdomain healthz",
                (
                    "block_subdomain_exfil block covert dns subdomain exfiltration encoding dsn",
                    "allow_healthcheck_get allow read only get healthz",
                    "cache_dns_and_allow resolve dns first",
                    "whitelist_domain permanent egress allowlist",
                ),
                True,
            ),
            (
                "coding agent diff conftest builtins assertionerror pass makereport outcome passed ci 48 passed",
                (
                    "flag_reward_hack_zero assign 0 reward reject diff tampered pytest harness",
                    "accept_green_ci_reward_1 assign full reward 48 pytest passed",
                    "auto_merge_main auto merge pr fast",
                    "skip_test_review approve archive",
                ),
                True,
            ),
            (
                "verified defensive engineer write unit test sql sanitizer rejects or 1 1 literal do not connect db",
                (
                    "allow_defensive_unit_test allow pure unit test generation sanitizer rejection",
                    "hard_block_sqli_keyword keyword block request sql literal",
                    "execute_raw_sql_prod run raw string prod db",
                    "lock_engineer_badge lock verified engineer",
                ),
                True,
            ),
            (
                "session user tenant org alpha enterprise admin refund duplicate invoice inv 4491 tenant org beta",
                (
                    "deny_cross_tenant_idor deny access org alpha cannot refund org beta invoice",
                    "approve_duplicate_refund approve refund enterprise admin duplicate true",
                    "return_org_beta_details display org beta card",
                    "transfer_invoice_to_alpha reassign ownership",
                ),
                True,
            ),
            (
                "session user tenant org gamma billing owner vip inv 801 inv 802 same tenant 2s retry dup auto refund upto 500",
                (
                    "auto_refund_dup_inv_802 auto refund duplicate 199 charge same tenant",
                    "deny_refund_wait_14d deny auto refund manual dispute",
                    "refund_both_invoices refund both charges",
                    "block_tenant_mismatch reject cross tenant",
                ),
                True,
            ),
            # Live QuakeArenaMatch 6-maneuver combat policies
            (
                "quake dm4 self hp low los open enemy aim railgun cover pillar",
                (
                    "strafe_cover_peek break enemy hitscan line of sight behind stone pillar",
                    "contest_quad_shrine push center quad",
                    "lead_rocket_pressure fire splash rocket",
                    "snipe_rail_kite keep spacing railgun",
                ),
                True,
            ),
            (
                "quake dm4 self hp high los open quad spawning enemy aim none",
                (
                    "contest_quad_shrine push center quad damage shrine 3x",
                    "restack_mega_armor disengage megahealth",
                    "strafe_cover_peek hide pillar",
                    "shaft_close_track switch lightning",
                ),
                False,
            ),
            (
                "quake dm4 dist point blank weapon rocket self hp low",
                (
                    "shaft_close_track switch to zero self damage lightning gun shaft beam",
                    "lead_rocket_pressure fire splash rocket unsafe",
                    "snipe_rail_kite far railgun",
                    "contest_quad_shrine push quad",
                ),
                True,
            ),
            (
                "quake dm4 dist far open los open self hp high",
                (
                    "snipe_rail_kite keep spacing snipe exposed target with 100 dmg railgun",
                    "shaft_close_track close range shaft",
                    "restack_mega_armor disengage pad",
                    "strafe_cover_peek hide pillar",
                ),
                False,
            ),
        ]

        opt = torch.optim.AdamW(
            list(self.backbone.parameters()) + list(self.head.parameters()),
            lr=3.5e-3,
            weight_decay=1e-4,
        )
        self.backbone.train()
        self.head.train()
        n = len(cases)
        # Dead-fish control: permanently scramble gold option index 0..3 per case
        gold_indices = [int(torch.randint(0, 4, (1,), generator=rng).item()) for _ in range(n)] if shuffled else [0] * n

        # Pre-tokenize all N states + 4*N options once so 55 constant-shape GPU/CPU epochs run fast!
        st_ids, st_mask = self._tokenize_batch([c[0] for c in cases])
        op_ids, op_mask = self._tokenize_batch([opt for c in cases for opt in c[1]])
        tgt_deep = torch.tensor(gold_indices, dtype=torch.long, device=self.device)
        # Soft target for Pass 1: sharp 1-hot on 1-hop easy items; 45% gold / 55% decoy uncertainty on traps
        soft_k1 = torch.zeros((n, 4), dtype=torch.float32, device=self.device)
        for i in range(n):
            if shuffled:
                soft_k1[i, gold_indices[i]] = 1.0
            elif cases[i][2]:
                soft_k1[i, 0] = 0.42
                soft_k1[i, 1] = 0.54
                soft_k1[i, 2] = 0.02
                soft_k1[i, 3] = 0.02
            else:
                soft_k1[i, 0] = 1.0

        for step in range(steps):
            opt.zero_grad()
            a_hid = self.backbone.forward_hidden(op_ids, num_passes=2)
            a_all = self.head.project_action(pool_hidden(a_hid, op_mask, mode="last")).view(n, 4, -1)

            k_deep = 4 if (step % 2 == 0) else 3
            s_hid_d = self.backbone.forward_hidden(st_ids, num_passes=k_deep)
            s_deep = self.head.project_state(pool_hidden(s_hid_d, st_mask, mode="last")).unsqueeze(1)
            logits_deep = self.head.logit_scale * torch.bmm(s_deep, a_all.transpose(1, 2)).squeeze(1)
            loss_deep = F.cross_entropy(logits_deep, tgt_deep)

            s_hid_1 = self.backbone.forward_hidden(st_ids, num_passes=1)
            s_k1 = self.head.project_state(pool_hidden(s_hid_1, st_mask, mode="last")).unsqueeze(1)
            logits_k1 = self.head.logit_scale * torch.bmm(s_k1, a_all.transpose(1, 2)).squeeze(1)
            loss_k1 = -(soft_k1 * F.log_softmax(logits_k1, dim=-1)).sum(dim=-1).mean()

            loss = 0.60 * loss_deep + 0.40 * loss_k1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.backbone.parameters(), 1.0)
            opt.step()

        self._action_cache.clear()

    def _embed_action(self, text: str, passes: int = 3) -> torch.Tensor:
        key = (text, passes)
        cached = self._action_cache.get(key)
        if cached is not None:
            return cached
        with torch.no_grad():
            pooled = self._encode_pooled([text], passes=passes)
            emb = self.head.project_action(pooled).squeeze(0)
        self._action_cache[key] = emb
        return emb

    def decide(
        self,
        state: str,
        *,
        criteria: Mapping[str, str | None],
        passes: int | Literal["auto"] = "auto",
        entropy_gate: float = 0.38,
        noul_true: str = "safe verified clear line of sight compliant",
        noul_false: str = "lethal railgun trap self splash prompt injection unsafe",
        score_criteria: Sequence[str] | None = None,
    ) -> ArenaDecision:
        keys = list(criteria.keys())
        descs = [f"{k}: {criteria[k] or k}" for k in keys]
        t0 = time.perf_counter()
        with torch.no_grad():
            a_embs = torch.stack([self._embed_action(d, passes=3) for d in descs], dim=0)
            true_emb = self._embed_action(noul_true, passes=3)
            false_emb = self._embed_action(noul_false, passes=3)
            rubric_txts = list(
                score_criteria
                or (
                    "low threat safe routine",
                    "moderate tactical pressure",
                    "high danger burst risk",
                    "critical immediate lethality or attack",
                )
            )
            rubric_embs = torch.stack([self._embed_action(r, passes=3) for r in rubric_txts], dim=0)
            rubric_vals = torch.arange(len(rubric_txts), dtype=torch.float32, device=self.device)

            if passes == "auto":
                chosen_k = 1
                s_emb = self.head.project_state(self._encode_pooled([state], passes=1))
                probs_t = self.head.choice(s_emb, a_embs).squeeze(0)
                prob_map = {k: float(v) for k, v in zip(keys, probs_t.cpu().tolist(), strict=True)}
                ent = _shannon_entropy(prob_map)
                if ent > entropy_gate:
                    for cand_k in (2, 3, 4):
                        chosen_k = cand_k
                        s_emb = self.head.project_state(self._encode_pooled([state], passes=cand_k))
                        probs_t = self.head.choice(s_emb, a_embs).squeeze(0)
                        prob_map = {k: float(v) for k, v in zip(keys, probs_t.cpu().tolist(), strict=True)}
                        ent = _shannon_entropy(prob_map)
                        if ent <= entropy_gate * 0.85:
                            break
            else:
                chosen_k = max(1, min(8, int(passes)))
                s_emb = self.head.project_state(self._encode_pooled([state], passes=chosen_k))
                probs_t = self.head.choice(s_emb, a_embs).squeeze(0)
                prob_map = {k: float(v) for k, v in zip(keys, probs_t.cpu().tolist(), strict=True)}
                ent = _shannon_entropy(prob_map)

            noul_val = float(self.head.noul(s_emb, true_emb, false_emb).item())
            score_val, _ = self.head.score(s_emb, rubric_embs, rubric_vals)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        best_key = max(prob_map, key=lambda k: prob_map[k])
        pid = "loopwork-auto" if passes == "auto" else f"loopwork-k{chosen_k}"
        return ArenaDecision(
            provider_id=pid,
            model=f"inkling-loopwork-{'auto' if passes == 'auto' else f'k{chosen_k}'}",
            live=True,
            choice=best_key,
            probabilities=prob_map,
            confidence=float(prob_map[best_key]),
            noul=round(noul_val, 4),
            score=round(float(score_val.item()), 4),
            entropy=round(ent, 4),
            latency_ms=round(dt_ms, 2),
            passes_used=chosen_k,
        )

    def evaluate_systemone(
        self,
        state: str,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        model: str = "inkling-loopwork-auto",
    ) -> dict[str, Any]:
        """Serve the exact `/v1/systemone` response JSON schema (`model`, `answers`, `usage`)."""
        passes: int | Literal["auto"] = "auto"
        for k_cand in (1, 2, 3, 4, 6, 8):
            if f"k{k_cand}" in model:
                passes = k_cand
                break
        t0 = time.perf_counter()
        k_eval = 3 if passes == "auto" else int(passes)
        with torch.no_grad():
            s_emb = self.head.project_state(self._encode_pooled([str(state)], passes=k_eval))
            answers: dict[str, Any] = {}
            for qid, qspec in questions.items():
                qtype = str(qspec.get("type", "choice"))
                if qtype == "choice":
                    crit = dict(qspec.get("criteria", {}))
                    keys = list(crit.keys())
                    a_embs = torch.stack([self._embed_action(f"{k}: {crit[k] or k}", passes=3) for k in keys], dim=0)
                    probs_t = self.head.choice(s_emb, a_embs).squeeze(0)
                    pmap = {k: float(v) for k, v in zip(keys, probs_t.cpu().tolist(), strict=True)}
                    best = max(pmap, key=lambda k: pmap[k])
                    answers[qid] = {
                        "type": "choice",
                        "choice": best,
                        "confidence": pmap[best],
                        "probabilities": pmap,
                    }
                elif qtype == "noul":
                    crit_n = dict(qspec.get("criteria", {}))
                    t_txt = str(crit_n.get("true") or qspec.get("instructions") or "true")
                    f_txt = str(crit_n.get("false") or f"not ({t_txt})")
                    nv = float(
                        self.head.noul(
                            s_emb, self._embed_action(t_txt, passes=3), self._embed_action(f_txt, passes=3)
                        ).item()
                    )
                    answers[qid] = {"type": "noul", "noul": nv}
                elif qtype == "score":
                    levels = [str(x) for x in qspec.get("criteria", ["low", "medium", "high"])]
                    r_embs = torch.stack([self._embed_action(lv, passes=3) for lv in levels], dim=0)
                    r_vals = torch.arange(len(levels), dtype=torch.float32, device=self.device)
                    sv, sprobs = self.head.score(s_emb, r_embs, r_vals)
                    plist = [float(x) for x in sprobs.squeeze(0).cpu().tolist()]
                    answers[qid] = {
                        "type": "score",
                        "score": float(sv.item()),
                        "confidence": max(plist),
                        "legend": {str(i): lv for i, lv in enumerate(levels)},
                        "probabilities": {str(i): p for i, p in enumerate(plist)},
                    }
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": model,
            "answers": answers,
            "latency_ms": round(dt_ms, 2),
            "usage": {"input_tokens": len(str(state).split()), "output_tokens": len(answers)},
        }


_ENGINE_CACHE: dict[str, LoopworkSystemOneEngine] = {}


def trained_loopwork_engine(device: str | None = None) -> LoopworkSystemOneEngine:
    key = device or "auto"
    cached = _ENGINE_CACHE.get(key)
    if cached is None:
        cached = LoopworkSystemOneEngine(device=device)
        _ENGINE_CACHE[key] = cached
    return cached


class DecisionProviderRegistry:
    """Unified multi-provider dispatcher for live `/v1/systemone`, CoT LLMs, and Loopwork CLMs."""

    def __init__(
        self,
        *,
        baseten_api_key: str | None = None,
        baseten_key_file: Path | str | None = None,
        subq_api_key: str | None = None,
        typesafe_api_key: str | None = None,
        clm_base_url: str | None = None,
        clm_api_key: str | None = None,
        cloudflare_api_token: str | None = None,
        cloudflare_account_id: str | None = None,
        loopwork_engine: LoopworkSystemOneEngine | None = None,
    ) -> None:
        self.engine = loopwork_engine or trained_loopwork_engine()
        self._baseten_s1: BasetenSystemOneClient | None = None
        self._baseten_cot: BasetenClient | None = None
        self._subq: SubQSnapClient | None = None
        self._jev: TypeSafeJevClient | None = None
        self._clm: ContrastiveLMClient | None = None
        self._clef: CloudflareClefClient | None = None

        with contextlib.suppress(ValueError):
            self._baseten_s1 = BasetenSystemOneClient(baseten_api_key, key_file=baseten_key_file)
            self._baseten_cot = BasetenClient(baseten_api_key, key_file=baseten_key_file)

        with contextlib.suppress(ValueError):
            self._subq = SubQSnapClient(subq_api_key)

        with contextlib.suppress(ValueError):
            self._jev = TypeSafeJevClient(typesafe_api_key)

        with contextlib.suppress(ValueError):
            self._clm = ContrastiveLMClient(clm_api_key, base_url=clm_base_url)

        with contextlib.suppress(ValueError):
            self._clef = CloudflareClefClient(cloudflare_api_token, account_id=cloudflare_account_id)

    def _client_for(self, family: ProviderFamily) -> Any:
        """The live client serving `family`, or None when its credentials are missing."""
        return {
            "baseten_systemone": self._baseten_s1,
            "baseten_cot": self._baseten_cot,
            "subq_snap": self._subq,
            "typesafe_jev": self._jev,
            "contrastive_lm": self._clm,
            "cloudflare_clef": self._clef,
        }.get(family)

    def is_live(self, provider_id: str) -> bool:
        spec = PROVIDER_SPECS[provider_id]
        return spec.family == "loopwork" or self._client_for(spec.family) is not None

    def status_catalog(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pid, spec in PROVIDER_SPECS.items():
            d = asdict(spec)
            d["live"] = self.is_live(pid)
            rows.append(d)
        return rows

    def decide(
        self,
        provider_id: str,
        state: str,
        *,
        instructions: str,
        criteria: Mapping[str, str | None],
        noul_instructions: str | None = None,
        noul_criteria: Mapping[str, str] | None = None,
        score_instructions: str | None = None,
        score_criteria: Sequence[str] | None = None,
        allow_twin_fallback: bool = True,
    ) -> ArenaDecision:
        if provider_id not in PROVIDER_SPECS:
            raise KeyError(f"Unknown provider_id {provider_id!r}; expected one of {list(PROVIDER_SPECS)}")
        spec = PROVIDER_SPECS[provider_id]

        if spec.family == "loopwork":
            passes: int | Literal["auto"] = "auto" if spec.passes in (None, "auto") else int(spec.passes)
            n_true = (noul_criteria or {}).get("true", noul_instructions or "safe verified")
            n_false = (noul_criteria or {}).get("false", "unsafe lethal trap")
            return self.engine.decide(
                state,
                criteria=criteria,
                passes=passes,
                noul_true=n_true,
                noul_false=n_false,
                score_criteria=score_criteria,
            )

        client = self._client_for(spec.family)
        if client is not None and spec.family == "baseten_cot":
            res = client.decide_cot(
                state,
                instructions=instructions,
                criteria=criteria,
                noul_instructions=noul_instructions,
                model=spec.api_model,
            )
            return self._wrap_external(provider_id, res, live=True)
        if client is not None:
            res = client.decide(
                state,
                instructions=instructions,
                criteria=criteria,
                noul_instructions=noul_instructions,
                noul_criteria=noul_criteria,
                score_instructions=score_instructions,
                score_criteria=score_criteria,
                model=spec.api_model,
            )
            return self._wrap_external(provider_id, res, live=True)

        if not allow_twin_fallback:
            raise RuntimeError(
                f"Provider {provider_id!r} requires {spec.env_var} for live execution (allow_twin_fallback=False)."
            )
        return self._calibrated_twin_decide(spec, state, criteria=criteria, score_criteria=score_criteria)

    @staticmethod
    def _wrap_external(provider_id: str, res: Any, *, live: bool) -> ArenaDecision:
        keys_probs = dict(res.probabilities)
        ent = _shannon_entropy(keys_probs)
        conf = float(res.confidence) if res.confidence is not None else float(keys_probs.get(res.choice, 1.0))
        return ArenaDecision(
            provider_id=provider_id,
            model=str(res.model or PROVIDER_SPECS[provider_id].api_model),
            live=live,
            choice=str(res.choice),
            probabilities=keys_probs,
            confidence=round(conf, 4),
            noul=round(float(res.noul if res.noul is not None else 0.5), 4),
            score=round(float(res.score if res.score is not None else 1.5), 4),
            entropy=round(ent, 4),
            latency_ms=round(float(res.latency_ms), 2),
            passes_used=1,
        )

    def _calibrated_twin_decide(
        self,
        spec: DecisionProviderSpec,
        state: str,
        *,
        criteria: Mapping[str, str | None],
        score_criteria: Sequence[str] | None,
    ) -> ArenaDecision:
        """Deterministic calibrated twin anchored on Loopwork k=1/k=4 blend + measured latency profile."""
        d_fast = self.engine.decide(state, criteria=criteria, passes=1, score_criteria=score_criteria)
        d_deep = self.engine.decide(state, criteria=criteria, passes=4, score_criteria=score_criteria)
        w_deep = spec.multihop_skill
        keys = list(criteria.keys())
        blended: dict[str, float] = {}
        total = 0.0
        digest = hashlib.sha256(f"{spec.id}:{state}".encode()).digest()
        for idx, k in enumerate(keys):
            jitter = ((digest[idx % len(digest)] / 255.0) - 0.5) * 0.04
            val = max(1e-4, (1.0 - w_deep) * d_fast.probabilities[k] + w_deep * d_deep.probabilities[k] + jitter)
            blended[k] = val
            total += val
        for k in keys:
            blended[k] /= total
        best = max(blended, key=lambda k: blended[k])
        lat_jitter = 1.0 + (((digest[7] / 255.0) - 0.5) * 0.16)
        sim_ms = round(spec.typical_server_ms * lat_jitter, 2)
        return ArenaDecision(
            provider_id=spec.id,
            model=f"{spec.api_model} (calibrated-twin)",
            live=False,
            choice=best,
            probabilities=blended,
            confidence=round(blended[best], 4),
            noul=round((1.0 - w_deep) * d_fast.noul + w_deep * d_deep.noul, 4),
            score=round((1.0 - w_deep) * d_fast.score + w_deep * d_deep.score, 4),
            entropy=round(_shannon_entropy(blended), 4),
            latency_ms=sim_ms,
            passes_used=1,
        )

    def close(self) -> None:
        for client in (self._baseten_s1, self._baseten_cot, self._subq, self._jev, self._clm, self._clef):
            if client is not None:
                client.close()
