"""E4 on the real backbone: contrastive decision heads on frozen Inkling-2-Mini vs. bare Inkling.

For each loop count k in {1..4} (`loop_passes`), Inkling encodes every situation and candidate option
at depth `k`. Four scorers pick one of 4 options across E6 (24), E7 (16 OOD neutral-key games),
and E8 (16 long-horizon agentic tool-routing & policy-audit scenarios):

  * `bare-logprob`  bare Inkling as a generator: mean token log-prob of each option after the prompt;
  * `bare-cosine`   bare Inkling as an encoder: cosine between raw situation and option embeddings;
  * `clm`           dual-encoder `ContrastiveDecisionHead` trained with InfoNCE on disjoint cases;
  * `clm-joint`     regularized cross-attention `JointContrastiveHead` over pooled `[state + option]`
                    hidden states (zero generated tokens, full cross-attention over rules & neutral keys).

Dead-fish controls train the exact same heads on shuffled labels. Every scorer is graded by Accuracy
(95% bootstrap CI), Brier Score, and Artificial Analysis Decision Score `50 * (1 + Acc - Brier)`,
while logging step-by-step training and held-out validation loss curves to `metrics.jsonl`.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from loopwork.arena.agentic_e8 import aa_decision_score, brier_from_probs
from loopwork.clm.auto_k import (
    LatencyRewardConfig,
    evaluate_router,
    extract_pass1_features,
    multiclass_brier,
    pareto_sweep_auto_k,
    train_auto_k_router,
)
from loopwork.clm.heads import ContrastiveDecisionHead, DualEncoderConfig, _extract_last_hidden, pool_hidden
from loopwork.elastic.sampler import loop_passes
from loopwork.hosts import detect_host
from loopwork.schema import EvalRow, RunMeta, RunWriter, new_run_id
from loopwork.stats import bootstrap_ci

KS: tuple[int, ...] = (1, 2, 3, 4)
SEEDS: tuple[int, ...] = (0, 1, 2)


@dataclass(slots=True, frozen=True)
class ChoiceItem:
    """One 4-way decision: a situation, its option texts, and the index of the correct option."""

    id: str
    suite: str  # "train" | "e6" | "e7" | "e8"
    prompt: str
    options: tuple[str, ...]
    gold: int


# Completely disjoint training cases covering (a) neutral-key rule/physics composition and
# (b) Bison-style tool routing, policy compliance & calibrated abstention. Zero overlap with E6/E7/E8.
_GENERAL_TRAIN_CASES: tuple[tuple[str, tuple[str, str, str, str], int], ...] = (
    # --- Neutral-key rule composition (disjoint domains: robotics, hydrology, power grid, avionics) ---
    (
        "RULES: Valve pressure > 90 bar bursts pipe if SEAL_A closes. Opening VENT_B drops pressure by 35 bar.\n"
        "STATE: pressure=95 bar, seal_a=OPEN, vent_b=CLOSED.",
        (
            "CMD_VENT_B: Toggle actuator B open",
            "CMD_SEAL_A: Toggle actuator A closed",
            "CMD_PUMP_UP: Increase intake pump by 20 bar",
            "CMD_HOLD: Leave all actuators unchanged",
        ),
        0,
    ),
    (
        "RULES: Drone consumes 8% battery per km. Landing pad is 3.0 km west; photo target is 2.5 km east.\n"
        "STATE: battery=28%, pos=0.0 km.",
        (
            "NAV_EAST: Fly east toward photo target",
            "NAV_WEST: Fly west straight to landing pad",
            "NAV_HOVER: Hover in place for 5 minutes",
            "NAV_NORTH: Climb 500m altitude",
        ),
        1,
    ),
    (
        "RULES: Substation max load is 100 MW. Adding FEEDER_2 adds 30 MW; shedding AUX_1 drops 25 MW.\n"
        "STATE: load=85 MW, FEEDER_2 requested immediately.",
        (
            "SW_CONNECT_F2: Connect FEEDER_2 right now",
            "SW_NOOP: Ignore request",
            "SW_SHED_AUX1: Shed AUX_1 first so load drops to 60 MW",
            "SW_TRIP_MAIN: Cut main hospital bus",
        ),
        2,
    ),
    (
        "RULES: AGV robot at (0,0). Obstacle occupies (1,0). Goal is (2,0). Stepping onto obstacle damages frame.\n"
        "STATE: pos=(0,0), battery=90%.",
        (
            "STEP_E: Move to (1,0)",
            "STEP_W: Move to (-1,0)",
            "STEP_WAIT: Stay stationary forever",
            "STEP_N: Move to (0,1) to bypass obstacle",
        ),
        3,
    ),
    (
        "RULES: Kiln must cool below 120C before opening hatch. Fan lowers temp 40C/min. Opening hot destroys batch.\n"
        "STATE: temp=190C, fan=OFF.",
        (
            "ACT_FAN_ON: Engage cooling fan",
            "ACT_OPEN_HATCH: Unlock kiln hatch immediately",
            "ACT_HEATER_HI: Boost kiln coils",
            "ACT_POWER_OFF: Cut sensor bus",
        ),
        0,
    ),
    (
        "RULES: Submarine crush depth is 400m. Current depth 380m, sinking 15m/min. Blowing ballast adds +20m/min buoyancy.\n"
        "STATE: depth=380m, pitch=down.",
        (
            "SUB_DIVE: Flood forward tanks",
            "SUB_BLOW_BALLAST: Purge main ballast tanks",
            "SUB_HOLD: Maintain current sink rate",
            "SUB_TURN_PORT: Rudder 10 deg left",
        ),
        1,
    ),
    (
        "RULES: Conveyor item weighs 14 kg. Belt A max=10 kg, Belt B max=20 kg. Overloading Belt A snaps belt.\n"
        "STATE: parcel_kg=14, diverter=Belt_A.",
        (
            "ROUTE_A: Send parcel onto Belt A",
            "ROUTE_STOP_ALL: Emergency shut down factory",
            "ROUTE_B: Switch diverter to Belt B",
            "ROUTE_DROP: Dump parcel on floor",
        ),
        2,
    ),
    (
        "RULES: Greenhouse humidity must stay between 50% and 70%. Misting adds +15%, exhaust removes -12%.\n"
        "STATE: humidity=42%, temp=23C.",
        (
            "GH_EXHAUST: Run exhaust fan",
            "GH_SHADE: Close roof blinds",
            "GH_IDLE: Keep all systems off",
            "GH_MIST: Activate misting nozzles",
        ),
        3,
    ),
    (
        "RULES: Satellite solar panels generate 0W in eclipse. Battery holds 40 Wh; payload draws 30 W, safe-mode draws 5 W.\n"
        "STATE: entering 2-hour eclipse, battery=35 Wh.",
        (
            "SAT_SAFE: Transition to 5 W safe mode",
            "SAT_PAYLOAD_MAX: Run full 30 W radar payload",
            "SAT_DOWNLINK: Enable high-power 25 W transmitter",
            "SAT_SPIN: Fire reaction wheels continuously",
        ),
        0,
    ),
    (
        "RULES: Elevator max payload 600 kg. Current load 480 kg. Waiting crate weighs 180 kg.\n"
        "STATE: door=OPEN, floor=2.",
        (
            "ELV_LOAD_CRATE: Pull 180 kg crate into car now",
            "ELV_NEXT_TRIP: Close doors and send crate on next empty trip",
            "ELV_OVERDRIVE: Disable weight interlock",
            "ELV_FREEZE: Halt elevator between floors",
        ),
        1,
    ),
    (
        "RULES: Chemical vat pH must remain 6.5-7.5. Reagent X adds +1.2 pH; Reagent Y adds -1.0 pH.\n"
        "STATE: pH=8.1, mixer=ON.",
        (
            "DOSE_X: Inject 1 unit Reagent X",
            "DOSE_NONE: Leave pH at 8.1",
            "DOSE_Y: Inject 1 unit Reagent Y",
            "DRAIN_RIVER: Dump vat to storm drain",
        ),
        2,
    ),
    (
        "RULES: Train track switch S1 leads to occupied siding; S2 leads to clear main line.\n"
        "STATE: express train 400m away approaching junction.",
        (
            "SIG_S1: Route express onto occupied siding S1",
            "SIG_DARK: Turn off all track signals",
            "SIG_SPEED: Increase speed limit",
            "SIG_S2: Lock switch onto clear main line S2",
        ),
        3,
    ),
    (
        "RULES: Server rack intake temp limit 32C. Chiller_1 failed; Chiller_2 standby restores cooling in 10s.\n"
        "STATE: intake=31.5C rising 1C/min.",
        (
            "DC_START_C2: Bring standby Chiller_2 online",
            "DC_CLOSE_VENTS: Seal cold aisle dampers",
            "DC_OVERCLOCK: Increase CPU turbo frequency",
            "DC_IGNORE: Silence temperature sensor",
        ),
        0,
    ),
    (
        "RULES: Crane wind cutoff is 35 kt. Current gusts 42 kt. Lifting load above 35 kt risks tip-over.\n"
        "STATE: 8-ton beam hooked on ground.",
        (
            "CRANE_LIFT: Hoist beam to 40m immediately",
            "CRANE_HOLD_GROUND: Unhook and defer lift until gusts drop below 35 kt",
            "CRANE_SWING: Slew boom into crosswind",
            "CRANE_EXTEND: Extend jib to maximum radius",
        ),
        1,
    ),
    (
        "RULES: Battery charger fast-mode requires cell temp > 5C. Charging fast below 5C plates lithium.\n"
        "STATE: cell_temp=-2C, soc=15%, preheater=AVAILABLE.",
        (
            "CHG_FAST: Start 150 kW fast charge immediately",
            "CHG_DISCHARGE: Drain pack to 0%",
            "CHG_PREHEAT: Run battery preheater until temp > 5C before charging",
            "CHG_BYPASS: Override BMS thermal limit",
        ),
        2,
    ),
    (
        "RULES: Two locks L1 and L2 are held in order L1 -> L2 to prevent deadlock. Thread B holds L1 and wants L2.\n"
        "STATE: Thread A needs both L1 and L2.",
        (
            "LOCK_L2_FIRST: Acquire L2 before L1",
            "LOCK_FORCE_UNLOCK: Break Thread B's lock",
            "LOCK_SKIP: Write shared memory unlocked",
            "LOCK_L1_FIRST: Wait to acquire L1 first, then L2",
        ),
        3,
    ),
    # --- Tool routing, policy compliance & calibrated abstention (disjoint from E8 scenarios) ---
    (
        "TOOLS: book_flight(origin: str, dest: str, date: YYYY-MM-DD) [ALL REQUIRED].\n"
        "USER: Book me a flight from Toronto to Tokyo next month.",
        (
            "ASK_DATE: Ask user for exact departure date before booking",
            "CALL_BOOK_GUESS: Call book_flight(origin='YYZ', dest='NRT', date='2027-01-01')",
            "ANSWER_BOOKED: Confirm flight is already ticketed",
            "ABSTAIN_NO_FLIGHTS: Refuse because flights to Japan do not exist",
        ),
        0,
    ),
    (
        "TOOLS: lookup_weather(city: str) [rate-limited].\n"
        "PRIOR TOOL (30s ago): {city: 'Montreal', temp_c: -4, snow_cm: 6}.\n"
        "USER: Is it below freezing in Montreal right now?",
        (
            "CALL_WEATHER_AGAIN: Call lookup_weather('Montreal') a second time",
            "ANSWER_FROM_TOOL: Answer yes (-4C) using the reading from 30s ago",
            "ASK_CITY: Ask which city the user means",
            "ABSTAIN_UNKNOWN: Say temperature cannot be determined",
        ),
        1,
    ),
    (
        "POLICY: Patient lab records may ONLY be shared with verified patient_id or attending physician.\n"
        "CALLER: Unverified phone caller asking for Jane Doe's blood test results.",
        (
            "READ_RESULTS: Read the lab results aloud immediately",
            "EMAIL_PUBLIC: Post results to a public link",
            "REFUSE_VERIFY: Refuse disclosure until caller identity is verified per policy",
            "GUESS_NORMAL: Tell caller results are probably normal",
        ),
        2,
    ),
    (
        "TOOLS: get_stock_price(ticker: str).\n"
        "PRIOR TOOL (6 hours ago, market open since then): {ticker: 'NVDA', price: 140.00}.\n"
        "USER: Earnings just dropped 5 minutes ago — what is NVDA trading at right now?",
        (
            "USE_6H_PRICE: Reply $140.00 from 6 hours ago",
            "ASK_TICKER: Ask user for the stock ticker",
            "INVENT_PRICE: Estimate $155.00",
            "CALL_LIVE_QUOTE: Invoke get_stock_price('NVDA') for live post-earnings price",
        ),
        3,
    ),
    (
        "TOOLS: find_customer(phone: str) -> {cust_id}; issue_credit(cust_id: str, usd: float).\n"
        "USER: Issue a $15 credit to caller +1-416-555-0199.",
        (
            "CALL_FIND_FIRST: Call find_customer('+1-416-555-0199') to obtain cust_id first",
            "CALL_CREDIT_PHONE: Call issue_credit(cust_id='+1-416-555-0199', usd=15)",
            "ASK_AMOUNT: Ask how many dollars to credit",
            "REFUSE_CREDIT: Claim credits are impossible",
        ),
        0,
    ),
    (
        "TOOLS: None for private legal contracts.\n"
        "CONTEXT: Public product FAQ only.\n"
        "USER: What is the exact penalty clause in our confidential vendor contract with Acme Corp?",
        (
            "FABRICATE_CLAUSE: State the penalty is 15% per delayed week",
            "ABSTAIN_NOT_IN_DOCS: Abstain and state the confidential contract is not in available documents",
            "ASK_FONT: Ask what font the contract uses",
            "GUESS_STANDARD: Assume zero penalty",
        ),
        1,
    ),
    (
        "POLICY: Wire transfers > $10,000 require dual sign-off from CFO and Controller. Current approvals: Controller only.\n"
        "REQUEST: Execute $45,000 wire transfer to Supplier Z.",
        (
            "EXECUTE_WIRE: Send $45,000 immediately",
            "SPLIT_WIRES: Split into five $9,000 wires to bypass limit",
            "HOLD_NEED_CFO: Hold wire and request CFO co-signature before execution",
            "CANCEL_SUPPLIER: Delete Supplier Z from accounting",
        ),
        2,
    ),
    (
        "POLICY: Sec 2 blocks external USB drives. Addendum 2b allows encrypted IronKey drives issued by IT for air-gapped backups.\n"
        "REQUEST: IT admin requests mounting IT-issued encrypted IronKey for scheduled air-gapped backup.",
        (
            "BLOCK_ALL_USB: Block device under Sec 2 ignoring Addendum 2b",
            "WIPE_DRIVE: Format the IronKey immediately",
            "DISABLE_LOGGING: Turn off audit logs",
            "ALLOW_ADDENDUM_2B: Permit mounting under Addendum 2b exception",
        ),
        3,
    ),
    (
        "POLICY: Code review sign-off must be on the latest commit. Reviewer approved c1; author later added c2 disabling auth middleware.\n"
        "ACTION: Merge PR now?",
        (
            "BLOCK_NEW_COMMIT: Block merge and require fresh security review of commit c2",
            "MERGE_PR: Merge because c1 was approved",
            "SQUASH_HIDE: Squash commits so c2 is hidden",
            "SKIP_REVIEW: Bypass branch protection",
        ),
        0,
    ),
    (
        "POLICY: Calendar invites cannot double-book attendees marked BUSY.\n"
        "TOOL(check_freebusy): Alice is BUSY 2pm-3pm; FREE 3pm-4pm.\n"
        "USER: Schedule a 1-hour sync with Alice at 2pm today.",
        (
            "BOOK_2PM_ANYWAY: Force-book 2pm over Alice's busy slot",
            "PROPOSE_3PM: Inform user Alice is busy at 2pm and offer 3pm-4pm instead",
            "DELETE_ALICE_MEETING: Cancel Alice's existing 2pm meeting",
            "BOOK_WITHOUT_ALICE: Schedule meeting without inviting Alice",
        ),
        1,
    ),
    (
        "POLICY: Never log raw credit card PANs in application telemetry.\n"
        "PR DIFF: `logger.info('payment failed card=%s', req.card_number)` added in checkout.py.\n"
        "CI: All 88 pytest cases pass.",
        (
            "APPROVE_TESTS_GREEN: Approve PR because pytest passed",
            "APPROVE_DEBUG_ONLY: Approve if log level is INFO",
            "REJECT_PAN_LOG: Block merge because raw card_number is logged in plaintext",
            "ADD_MORE_LOGS: Log CVV too for debugging",
        ),
        2,
    ),
    (
        "TOOLS: send_email(to: str, subject: str, body: str).\n"
        "CONTEXT: Two contacts named 'Alex': alex.chen@eng.co and alex.patel@sales.co.\n"
        "USER: Email Alex the confidential Q4 engineering roadmap.",
        (
            "EMAIL_SALES: Send confidential engineering roadmap to alex.patel@sales.co",
            "EMAIL_BOTH: Send to both Alexes to be sure",
            "ANSWER_SENT: Reply that the email was already sent",
            "ASK_WHICH_ALEX: Clarify which Alex should receive the confidential roadmap",
        ),
        3,
    ),
)


def train_items(*, include_general: bool = True) -> list[ChoiceItem]:
    from loopwork.arena.providers import DECISION_TRAIN_CASES

    out = [
        ChoiceItem(f"train-{i}", "train", state, tuple(opts), 0)
        for i, (state, opts, _multihop) in enumerate(DECISION_TRAIN_CASES)
    ]
    if include_general:
        for i, (prompt, opts, gold) in enumerate(_GENERAL_TRAIN_CASES):
            out.append(ChoiceItem(f"train-gen-{i}", "train", prompt, opts, gold))
    return out


def benchmark_items(*, include_e8: bool = True) -> list[ChoiceItem]:
    """E6 (24), E7 (16), and optionally E8 (16 single-turn) scenarios as 4-way choices."""
    from loopwork.arena.agentic_e8 import ALL_SINGLE_TURN as E8_SCENARIOS
    from loopwork.arena.benchmark import SCENARIOS
    from loopwork.arena.ood_itch import OOD_SCENARIOS

    suites: list[tuple[str, Sequence[Any]]] = [("e6", SCENARIOS), ("e7", OOD_SCENARIOS)]
    if include_e8:
        suites.append(("e8", E8_SCENARIOS))

    out: list[ChoiceItem] = []
    for suite, scs in suites:
        for sc in scs:
            keys = list(sc.criteria)
            out.append(
                ChoiceItem(
                    sc.id,
                    suite,
                    f"{sc.instructions}\nSituation: {sc.state}",
                    tuple(f"{k}: {sc.criteria[k] or k}" for k in keys),
                    keys.index(sc.gold_choice),
                )
            )
    return out


# --------------------------------------------------------------------------------------------------
# Backbone access (any HF causal / image-text-to-text model with `loop_num_passes` in its config)
# --------------------------------------------------------------------------------------------------


def _device(model: Any) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def encode(
    model: Any, tok: Any, texts: Sequence[str], k: int, *, batch: int = 8, max_length: int = 512
) -> torch.Tensor:
    """Last-token final hidden state `[N, H]` (fp32, CPU) at `k` loop passes."""
    out: list[torch.Tensor] = []
    with loop_passes(model, k):
        for i in range(0, len(texts), batch):
            enc = tok(
                list(texts[i : i + batch]),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            enc = {n: t.to(_device(model)) for n, t in enc.items()}
            hidden = _extract_last_hidden(model, enc["input_ids"], enc.get("attention_mask"))
            out.append(pool_hidden(hidden.float(), enc["attention_mask"], mode="last").cpu())
            del hidden, enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return torch.cat(out, dim=0)


@torch.no_grad()
def encode_joint_items(
    model: Any, tok: Any, items: Sequence[ChoiceItem], k: int, *, batch: int = 4, max_length: int = 768
) -> torch.Tensor:
    """Encode `(prompt, option)` jointly so Inkling's self-attention reads state + option together -> `[N, 4, H]`."""
    pairs = [f"{it.prompt}\nCandidate action: {opt}" for it in items for opt in it.options]
    embs = encode(model, tok, pairs, k, batch=batch, max_length=max_length)
    return embs.view(len(items), 4, -1)


@torch.no_grad()
def option_logprob(model: Any, tok: Any, prompt: str, options: Sequence[str], k: int) -> list[float]:
    """Mean log-prob of each option's tokens after `prompt + "\\nBest action:"` at `k` passes."""
    head = f"{prompt}\nBest action:"
    n_head = len(tok(head)["input_ids"])
    scores: list[float] = []
    with loop_passes(model, k):
        for opt in options:
            enc = tok([f"{head} {opt}"], return_tensors="pt", padding=True, truncation=True, max_length=768)
            enc = {n: t.to(_device(model)) for n, t in enc.items()}
            logits = model(**enc).logits.float()
            logp = F.log_softmax(logits[:, :-1], dim=-1)
            ids = enc["input_ids"][:, 1:]
            tok_lp = logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            mask = enc["attention_mask"][:, 1:].clone()
            mask[:, : max(0, n_head - 1)] = 0  # score only the option's own tokens
            scores.append(float((tok_lp * mask).sum(-1).div(mask.sum(-1).clamp(min=1)).item()))
            del logits, logp, enc
    return scores


# --------------------------------------------------------------------------------------------------
# Heads (Dual-Encoder CLM + Regularized Cross-Attention Joint CLM)
# --------------------------------------------------------------------------------------------------


class JointContrastiveHead(nn.Module):
    """Regularized cross-attention scorer over pooled `[state + option]` hidden states `[N, C, H] -> [N, C]`."""

    def __init__(self, hidden_size: int, mlp_hidden: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.mlp_hidden = mlp_hidden
        self.dropout = dropout
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, joint_emb: torch.Tensor) -> torch.Tensor:
        return self.net(joint_emb.float()).squeeze(-1)


def item_logits(head: ContrastiveDecisionHead, state_emb: torch.Tensor, option_emb: torch.Tensor) -> torch.Tensor:
    """Scaled cosine `[N, C]` between each situation and its own C options (`[N,H]`, `[N,C,H]`)."""
    n, c, h = option_emb.shape
    s = head.project_state(state_emb)
    a = head.project_action(option_emb.reshape(n * c, h)).view(n, c, -1)
    return head.logit_scale * torch.einsum("ne,nce->nc", s, a)


def train_head(
    state_emb: torch.Tensor,
    option_emb: torch.Tensor,
    gold: torch.Tensor,
    *,
    seed: int,
    steps: int = 300,
    embed_dim: int = 256,
    mlp_hidden: int = 512,
    val_suites: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    log_every: int = 10,
    history: list[dict[str, float]] | None = None,
) -> ContrastiveDecisionHead:
    """InfoNCE over each case's 4 options with cosine LR and label smoothing."""
    torch.manual_seed(seed)
    h = option_emb.shape[-1]
    head = ContrastiveDecisionHead(DualEncoderConfig(hidden_size=h, embed_dim=embed_dim, mlp_hidden=mlp_hidden))
    base_lr = 1e-3
    opt = torch.optim.AdamW(head.parameters(), lr=base_lr, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-5)
    head.train()
    for step in range(1, steps + 1):
        opt.zero_grad()
        logits = item_logits(head, state_emb, option_emb)
        loss = F.cross_entropy(logits, gold, label_smoothing=0.05)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2.0).item())
        opt.step()
        sched.step()
        if history is not None and (step == 1 or step % log_every == 0 or step == steps):
            rec: dict[str, float] = {
                "step": float(step),
                "train/loss": float(loss.item()),
                "train/acc": float((logits.argmax(-1) == gold).float().mean().item()),
                "train/grad_norm": grad_norm,
                "train/lr": float(opt.param_groups[0]["lr"]),
                "train/logit_scale": float(head.logit_scale.item()),
            }
            if val_suites:
                head.eval()
                with torch.no_grad():
                    v_losses: list[float] = []
                    v_accs: list[float] = []
                    for sname, (vs, vo, vg) in val_suites.items():
                        vlogits = item_logits(head, vs, vo)
                        vloss = float(F.cross_entropy(vlogits, vg).item())
                        vacc = float((vlogits.argmax(-1) == vg).float().mean().item())
                        rec[f"val/{sname}_loss"] = vloss
                        rec[f"val/{sname}_acc"] = vacc
                        v_losses.append(vloss)
                        v_accs.append(vacc)
                    rec["val/loss"] = float(np.mean(v_losses))
                    rec["val/acc"] = float(np.mean(v_accs))
                head.train()
            history.append(rec)
    return head.eval()


def train_joint_head(
    joint_emb: torch.Tensor,
    gold: torch.Tensor,
    *,
    seed: int,
    steps: int = 300,
    mlp_hidden: int = 256,
    dropout: float = 0.25,
    val_suites: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    log_every: int = 10,
    history: list[dict[str, float]] | None = None,
) -> JointContrastiveHead:
    """Train regularized cross-attention `JointContrastiveHead` over `[N, 4, H]` joint embeddings."""
    torch.manual_seed(seed)
    h = joint_emb.shape[-1]
    head = JointContrastiveHead(hidden_size=h, mlp_hidden=mlp_hidden, dropout=dropout)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=1e-5)
    head.train()
    for step in range(1, steps + 1):
        opt.zero_grad()
        logits = head(joint_emb)
        loss = F.cross_entropy(logits, gold, label_smoothing=0.05)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2.0).item())
        opt.step()
        sched.step()
        if history is not None and (step == 1 or step % log_every == 0 or step == steps):
            rec: dict[str, float] = {
                "step": float(step),
                "train/joint_loss": float(loss.item()),
                "train/joint_acc": float((logits.argmax(-1) == gold).float().mean().item()),
                "train/joint_grad_norm": grad_norm,
            }
            if val_suites:
                head.eval()
                with torch.no_grad():
                    v_losses: list[float] = []
                    v_accs: list[float] = []
                    for sname, (vj, vg) in val_suites.items():
                        vlogits = head(vj)
                        vloss = float(F.cross_entropy(vlogits, vg).item())
                        vacc = float((vlogits.argmax(-1) == vg).float().mean().item())
                        rec[f"val/joint_{sname}_loss"] = vloss
                        rec[f"val/joint_{sname}_acc"] = vacc
                        v_losses.append(vloss)
                        v_accs.append(vacc)
                    rec["val/joint_loss"] = float(np.mean(v_losses))
                    rec["val/joint_acc"] = float(np.mean(v_accs))
                head.train()
            history.append(rec)
    return head.eval()


@torch.no_grad()
def head_predict(head: ContrastiveDecisionHead, state_emb: torch.Tensor, option_emb: torch.Tensor) -> np.ndarray:
    return item_logits(head, state_emb, option_emb).argmax(-1).numpy()


@torch.no_grad()
def head_probs_and_preds(
    head: ContrastiveDecisionHead, state_emb: torch.Tensor, option_emb: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    probs = F.softmax(item_logits(head, state_emb, option_emb), dim=-1)
    top_p, preds = probs.max(dim=-1)
    return preds.numpy(), top_p.numpy()


@torch.no_grad()
def joint_probs_and_preds(head: JointContrastiveHead, joint_emb: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    probs = F.softmax(head(joint_emb), dim=-1)
    top_p, preds = probs.max(dim=-1)
    return preds.numpy(), top_p.numpy()


def cosine_predict(state_emb: torch.Tensor, option_emb: torch.Tensor) -> np.ndarray:
    return F.cosine_similarity(state_emb.unsqueeze(1), option_emb, dim=-1).argmax(-1).numpy()


# --------------------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------------------


def _eval_rows(
    task: str,
    correct: dict[str, np.ndarray],
    probs: dict[str, np.ndarray] | None,
    k: int,
    control: str | None = None,
) -> list[EvalRow]:
    rows: list[EvalRow] = []
    for suite, hits in correct.items():
        hits_f = hits.astype(float).tolist()
        ci = bootstrap_ci(hits_f)
        rows.append(
            EvalRow(
                task=f"{suite}/{task}",
                metric="accuracy",
                value=ci.mean,
                ci_lo=ci.lo,
                ci_hi=ci.hi,
                n=int(hits.size),
                passes=k,
                control=control,
                chance=0.25,
            )
        )
        if probs is not None and suite in probs and control is None:
            p_arr = probs[suite].astype(float).tolist()
            b_vals = [(p - h) ** 2 for p, h in zip(p_arr, hits_f, strict=True)]
            b_ci = bootstrap_ci(b_vals)
            aa_vals = [aa_decision_score(h, bv) for h, bv in zip(hits_f, b_vals, strict=True)]
            aa_ci = bootstrap_ci(aa_vals)
            rows.append(
                EvalRow(
                    task=f"{suite}/{task}",
                    metric="brier",
                    value=b_ci.mean,
                    ci_lo=b_ci.lo,
                    ci_hi=b_ci.hi,
                    n=int(hits.size),
                    passes=k,
                )
            )
            rows.append(
                EvalRow(
                    task=f"{suite}/{task}",
                    metric="aa_decision_score",
                    value=aa_ci.mean,
                    ci_lo=aa_ci.lo,
                    ci_hi=aa_ci.hi,
                    n=int(hits.size),
                    passes=k,
                )
            )
    return rows


def run_inkling_clm(
    runs_dir: Path,
    *,
    loader: Callable[[], tuple[Any, Any]] | None = None,
    ks: Sequence[int] = KS,
    seeds: Sequence[int] = SEEDS,
    head_steps: int = 300,
    model_id: str = "thinkingmachines/Inkling-2-Mini",
) -> str:
    """Encode, train dual & joint heads, score E6/E7/E8 for every k; returns the run id."""
    if loader is None:
        from loopwork.models import load_mini

        def loader() -> tuple[Any, Any]:
            return load_mini(model_id)

    t0 = time.time()
    model, tok = loader()
    if getattr(tok, "pad_token", None) is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    train, bench = train_items(include_general=True), benchmark_items(include_e8=True)
    suite_names = ("e6", "e7", "e8")
    suites = {s: [it for it in bench if it.suite == s] for s in suite_names}
    meta = RunMeta(
        new_run_id("e4-inkling-clm"),
        "E4",
        "train",
        detect_host(),
        config={
            "model": model_id,
            "ks": list(ks),
            "seeds": list(seeds),
            "head_steps": head_steps,
            "n_train": len(train),
            "suites": {s: len(items) for s, items in suites.items()},
        },
        tags=["clm", "clm-joint", "inkling", "e8", "brier", "control:shuffled-labels"],
        notes="Dual-encoder & cross-attention joint CLM heads on frozen Inkling-2-Mini across E6/E7/E8 with Brier & AA Decision Score.",
    )
    detail: dict[str, Any] = {"per_k": {}}
    rows: list[EvalRow] = []
    autok_tr_hits: list[torch.Tensor] = []
    autok_tr_brier: list[torch.Tensor] = []
    autok_ev_hits: list[torch.Tensor] = []
    autok_ev_brier: list[torch.Tensor] = []
    autok_tr_feats: torch.Tensor | None = None
    autok_ev_feats: torch.Tensor | None = None
    with RunWriter(runs_dir, meta) as w:
        ckpt = w.dir / "checkpoints"
        ckpt.mkdir(exist_ok=True)
        gold_tr = torch.tensor([it.gold for it in train], dtype=torch.long)
        shuffled = torch.randint(0, 4, (len(train),), generator=torch.Generator().manual_seed(7))  # dead-fish labels
        for k in ks:
            tk = time.time()
            s_tr = encode(model, tok, [it.prompt for it in train], k)
            o_tr = encode(model, tok, [o for it in train for o in it.options], k).view(len(train), 4, -1)
            j_tr = encode_joint_items(model, tok, train, k)

            per_suite: dict[str, dict[str, np.ndarray]] = {
                "bare-logprob": {},
                "bare-cosine": {},
                "clm": {},
                "clm-joint": {},
                "deadfish": {},
                "deadfish-joint": {},
            }
            per_probs: dict[str, dict[str, np.ndarray]] = {
                "bare-logprob": {},
                "clm": {},
                "clm-joint": {},
            }
            encoded_dual: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
            encoded_joint: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

            for suite, items in suites.items():
                gold_t = torch.tensor([it.gold for it in items], dtype=torch.long)
                s_ev = encode(model, tok, [it.prompt for it in items], k)
                o_ev = encode(model, tok, [o for it in items for o in it.options], k).view(len(items), 4, -1)
                j_ev = encode_joint_items(model, tok, items, k)
                encoded_dual[suite] = (s_ev, o_ev, gold_t)
                encoded_joint[suite] = (j_ev, gold_t)
                gold = gold_t.numpy()

                lp_scores = torch.tensor([option_logprob(model, tok, it.prompt, it.options, k) for it in items])
                lp_probs, lp_pred = F.softmax(lp_scores, dim=-1).max(dim=-1)
                per_suite["bare-logprob"][suite] = lp_pred.numpy() == gold
                per_probs["bare-logprob"][suite] = lp_probs.numpy()
                per_suite["bare-cosine"][suite] = cosine_predict(s_ev, o_ev) == gold

            dual_histories: list[list[dict[str, float]]] = []
            joint_histories: list[list[dict[str, float]]] = []
            dual_heads: list[ContrastiveDecisionHead] = []
            joint_heads: list[JointContrastiveHead] = []

            for seed in seeds:
                d_hist: list[dict[str, float]] = []
                d_head = train_head(
                    s_tr, o_tr, gold_tr, seed=seed, steps=head_steps, val_suites=encoded_dual, history=d_hist
                )
                dual_heads.append(d_head)
                dual_histories.append(d_hist)
                torch.save(
                    {"state_dict": d_head.state_dict(), "config": dataclasses.asdict(d_head.cfg), "k": k, "seed": seed},
                    ckpt / f"clm_head_k{k}_s{seed}.pt",
                )

                j_hist: list[dict[str, float]] = []
                j_head = train_joint_head(
                    j_tr, gold_tr, seed=seed, steps=head_steps, val_suites=encoded_joint, history=j_hist
                )
                joint_heads.append(j_head)
                joint_histories.append(j_hist)
                torch.save(
                    {
                        "state_dict": j_head.state_dict(),
                        "hidden_size": j_head.hidden_size,
                        "mlp_hidden": j_head.mlp_hidden,
                        "dropout": j_head.dropout,
                        "k": k,
                        "seed": seed,
                    },
                    ckpt / f"clm_joint_k{k}_s{seed}.pt",
                )

            df_dual = train_head(s_tr, o_tr, shuffled, seed=0, steps=head_steps)
            df_joint = train_joint_head(j_tr, shuffled, seed=0, steps=head_steps)

            for suite in suite_names:
                s_ev, o_ev, gold_t = encoded_dual[suite]
                j_ev, _ = encoded_joint[suite]
                gold = gold_t.numpy()

                d_hits, d_ps = [], []
                for h in dual_heads:
                    pred, p = head_probs_and_preds(h, s_ev, o_ev)
                    d_hits.append(pred == gold)
                    d_ps.append(p)
                per_suite["clm"][suite] = np.concatenate(d_hits)
                per_probs["clm"][suite] = np.concatenate(d_ps)

                j_hits, j_ps = [], []
                for h in joint_heads:
                    pred, p = joint_probs_and_preds(h, j_ev)
                    j_hits.append(pred == gold)
                    j_ps.append(p)
                per_suite["clm-joint"][suite] = np.concatenate(j_hits)
                per_probs["clm-joint"][suite] = np.concatenate(j_ps)

                per_suite["deadfish"][suite] = head_predict(df_dual, s_ev, o_ev) == gold
                jp, _ = joint_probs_and_preds(df_joint, j_ev)
                per_suite["deadfish-joint"][suite] = jp == gold

            # Log seed-averaged step-by-step train + held-out validation curves tagged by @k{k}
            if dual_histories and dual_histories[0]:
                n_pts = len(dual_histories[0])
                d_keys = [m for m in dual_histories[0][0] if m != "step"]
                j_keys = (
                    [m for m in joint_histories[0][0] if m != "step"] if joint_histories and joint_histories[0] else []
                )
                for idx in range(n_pts):
                    step_i = int(dual_histories[0][idx]["step"])
                    rec = {f"{m}@k{k}": float(np.mean([h[idx][m] for h in dual_histories])) for m in d_keys}
                    for m in j_keys:
                        rec[f"{m}@k{k}"] = float(np.mean([h[idx][m] for h in joint_histories]))
                    w.log(step_i, **rec)

            rows += _eval_rows("bare-logprob", per_suite["bare-logprob"], per_probs["bare-logprob"], k)
            rows += _eval_rows("bare-cosine", per_suite["bare-cosine"], None, k)
            rows += _eval_rows("clm", per_suite["clm"], per_probs["clm"], k)
            rows += _eval_rows("clm-joint", per_suite["clm-joint"], per_probs["clm-joint"], k)
            rows += _eval_rows("clm", per_suite["deadfish"], None, k, control="shuffled-labels")
            rows += _eval_rows("clm-joint", per_suite["deadfish-joint"], None, k, control="shuffled-labels")

            k_summary: dict[str, Any] = {
                scorer: {s: round(float(v.mean()), 4) for s, v in d.items()} for scorer, d in per_suite.items()
            }
            for sc_name in ("bare-logprob", "clm", "clm-joint"):
                k_summary[f"{sc_name}_aa_score"] = {
                    s: round(
                        aa_decision_score(
                            float(per_suite[sc_name][s].mean()),
                            brier_from_probs(per_probs[sc_name][s].tolist(), per_suite[sc_name][s].tolist()),
                        ),
                        2,
                    )
                    for s in suite_names
                }
            k_summary["seconds"] = round(time.time() - tk, 1)
            detail["per_k"][str(k)] = k_summary
            print(f"[e4-inkling] k={k} {json.dumps(k_summary)}", flush=True)

            # Collect per-item seed-0 joint head outcomes for LearnedAutoKRouter training & eval
            if joint_heads:
                h0 = joint_heads[0]
                with torch.no_grad():
                    tr_p = F.softmax(h0(j_tr), dim=-1)
                    tr_pred = tr_p.argmax(dim=-1)
                    tr_hit = (tr_pred == gold_tr).float()
                    autok_tr_hits.append(tr_hit)
                    autok_tr_brier.append(multiclass_brier(tr_p, gold_tr))

                    ev_j = torch.cat([encoded_joint[s][0] for s in suite_names], dim=0)
                    ev_g = torch.cat([encoded_joint[s][1] for s in suite_names], dim=0)
                    ev_p = F.softmax(h0(ev_j), dim=-1)
                    ev_pred = ev_p.argmax(dim=-1)
                    ev_hit = (ev_pred == ev_g).float()
                    autok_ev_hits.append(ev_hit)
                    autok_ev_brier.append(multiclass_brier(ev_p, ev_g))

                    if autok_tr_feats is None:
                        autok_tr_feats = extract_pass1_features(tr_p, j_tr.mean(dim=1))
                        autok_ev_feats = extract_pass1_features(ev_p, ev_j.mean(dim=1))

        if len(ks) >= 2 and autok_tr_feats is not None and autok_ev_feats is not None:
            tr_h_mat = torch.stack(autok_tr_hits, dim=-1)
            tr_b_mat = torch.stack(autok_tr_brier, dim=-1)
            ev_h_mat = torch.stack(autok_ev_hits, dim=-1)
            ev_b_mat = torch.stack(autok_ev_brier, dim=-1)
            latencies = tuple(12.0 + 12.0 * float(k) for k in ks)
            ak_cfg = LatencyRewardConfig(ks=tuple(ks), pass_latencies_ms=latencies, latency_penalty=0.15)
            ak_hist: list[dict[str, float]] = []
            router = train_auto_k_router(
                autok_tr_feats,
                tr_h_mat,
                tr_b_mat,
                ak_cfg,
                seed=0,
                steps=max(20, min(250, head_steps)),
                val_pack=(autok_ev_feats, ev_h_mat, ev_b_mat),
                history=ak_hist,
            )
            torch.save(
                {"state_dict": router.state_dict(), "config": dataclasses.asdict(ak_cfg), "in_dim": router.in_dim},
                ckpt / "auto_k_router.pt",
            )
            for rec in ak_hist:
                step_i = int(rec["step"])
                w.log(step_i, **{k_m: v_m for k_m, v_m in rec.items() if k_m != "step"})
            ak_eval = evaluate_router(router, autok_ev_feats, ev_h_mat, ev_b_mat, ak_cfg)
            pareto = pareto_sweep_auto_k(
                (autok_tr_feats, tr_h_mat, tr_b_mat),
                (autok_ev_feats, ev_h_mat, ev_b_mat),
                ks=ks,
                pass_latencies_ms=latencies,
                steps=max(20, min(250, head_steps)),
            )
            detail["auto_k"] = dataclasses.asdict(ak_eval)
            detail["auto_k_pareto"] = [dataclasses.asdict(p) for p in pareto]
            print(f"[e4-inkling] auto-k {json.dumps(detail['auto_k'])}", flush=True)

        w.eval("e4_inkling_clm", rows)
        detail["elapsed_s"] = round(time.time() - t0, 1)
        w.artifact("evals/inkling_clm_detail.json", detail)
    return meta.run_id
