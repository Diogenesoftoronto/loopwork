"""Tables and time series drawn from generative processes we choose, with exact probabilities.

TabPFN-style: we sample a random generative process, show data from it as evidence, and ask about a
held-out row or a future value. Because we drew the process ourselves, each question carries the
exact probability of every answer under the true process (`Question.target`), and `answer` is one
realised outcome sampled from it.

Why train on `target` rather than only `answer`: for cross-entropy or Brier loss with a soft target
q, the minimiser of the expected loss given the evidence is E[q | evidence]. With q the true-process
probability, that is exactly the Bayesian posterior predictive given the evidence (the model never
sees the parameters, only rows drawn from them). So the soft target is unbiased for the calibrated
answer and has lower variance than the sampled label: calibration comes for free.

- `tabular.classify`  choice (+ noul for two classes): label of the query row of a table whose labels
  follow a random softmax model over the features (with interactions at higher difficulty).
  Columns that carry no signal are left out at low difficulty and added as noise at high difficulty.
- `forecast.exceed`   noul: will the value h steps ahead exceed a threshold?
- `forecast.range`    choice: which range will the value h steps ahead fall in?
  Series: level + trend + seasonality + AR(1) noise, so the h-step distribution is Gaussian with a
  closed-form mean and variance.
"""

from __future__ import annotations

import math
import random

from loopwork.data.schema import DecisionExample, Question, stable_id

TABLE_DOMAINS: tuple[tuple[str, tuple[str, ...], tuple[tuple[str, float, float], ...]], ...] = (
    (
        "churned",
        ("no", "yes"),
        (
            ("tenure_months", 24, 12),
            ("monthly_spend", 60, 25),
            ("support_tickets", 2, 1.5),
            ("logins_per_week", 5, 3),
            ("discount_pct", 10, 6),
            ("age", 40, 12),
        ),
    ),
    (
        "risk",
        ("low", "medium", "high"),
        (
            ("income_k", 55, 20),
            ("debt_ratio", 0.35, 0.15),
            ("late_payments", 1, 1),
            ("account_age_y", 8, 5),
            ("open_lines", 4, 2),
            ("inquiries", 1.5, 1),
        ),
    ),
    (
        "failure_mode",
        ("none", "bearing", "overheat", "electrical"),
        (
            ("vibration_mm_s", 3, 1.2),
            ("temp_c", 65, 10),
            ("current_a", 12, 3),
            ("rpm", 1500, 200),
            ("hours_since_service", 400, 150),
            ("humidity_pct", 45, 15),
        ),
    ),
    (
        "triage",
        ("routine", "urgent", "emergency"),
        (
            ("heart_rate", 85, 18),
            ("resp_rate", 17, 4),
            ("temp_c", 37.2, 0.8),
            ("spo2", 96, 2.5),
            ("pain_score", 4, 2.5),
            ("age", 50, 18),
        ),
    ),
    (
        "yield_class",
        ("low", "average", "high"),
        (
            ("rain_mm", 600, 150),
            ("soil_n_ppm", 30, 10),
            ("sun_hours", 1800, 250),
            ("seed_density", 8, 2),
            ("frost_days", 10, 6),
            ("slope_deg", 4, 3),
        ),
    ),
    (
        "converted",
        ("no", "yes"),
        (
            ("pages_viewed", 6, 4),
            ("session_min", 7, 5),
            ("cart_items", 1.5, 1.5),
            ("visits", 3, 2),
            ("email_opens", 2, 2),
            ("ad_clicks", 1, 1),
        ),
    ),
)

SERIES_DOMAINS: tuple[tuple[str, str], ...] = (
    ("daily orders at a warehouse", "orders"),
    ("hourly CPU load of a server", "percent"),
    ("weekly sign-ups for a product", "sign-ups"),
    ("daily mean temperature at a station", "deg C"),
    ("daily requests to an API", "thousand requests"),
    ("monthly electricity use of a building", "MWh"),
)


def _softmax(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _sample(rng: random.Random, p: list[float]) -> int:
    u, acc = rng.random(), 0.0
    for i, v in enumerate(p):
        acc += v
        if u < acc:
            return i
    return len(p) - 1


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def generate_table(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    label, classes, feats = rng.choice(TABLE_DOMAINS)
    k = len(classes)
    n_signal = min(len(feats), 1 + (difficulty + 1) // 2 + rng.randint(0, 1))
    n_noise = min(len(feats) - n_signal, max(0, difficulty - 2))
    chosen = rng.sample(feats, n_signal + n_noise)
    signal = chosen[:n_signal]
    strength = rng.uniform(0.6, 2.5)
    w = [[rng.gauss(0, strength) if j < n_signal else 0.0 for j in range(len(chosen))] for _ in range(k)]
    b = [rng.gauss(0, 0.5) for _ in range(k)]
    inter = (
        [(rng.randrange(n_signal), rng.randrange(n_signal), [rng.gauss(0, strength / 2) for _ in range(k)])]
        if difficulty >= 3 and n_signal >= 2
        else []
    )
    order = list(range(len(chosen)))
    rng.shuffle(order)  # signal and noise columns interleaved
    cols = [chosen[i] for i in order]

    def row() -> tuple[list[float], list[float]]:
        shown, z = [], []
        for _, mu, sd in cols:
            v = max(0.0, round(mu + sd * rng.gauss(0, 1), 2 if sd < 1 else 1))  # all quantities are >= 0
            shown.append(v)
            z.append((v - mu) / sd)  # the label model reads the displayed value exactly
        zz = [z[order.index(j)] for j in range(len(chosen))]
        logits = [b[c] + sum(w[c][j] * zz[j] for j in range(len(chosen))) for c in range(k)]
        for i, j, coef in inter:
            for c in range(k):
                logits[c] += coef[c] * zz[i] * zz[j]
        return shown, _softmax(logits)

    n_rows = (12, 20, 32, 48, 64)[difficulty - 1]
    lines = [" | ".join([*(c[0] for c in cols), label])]
    for _ in range(n_rows):
        x, p = row()
        lines.append(" | ".join([*map(str, x), classes[_sample(rng, p)]]))
    xq, pq = row()
    lines.append(" | ".join([*map(str, xq), "?"]))
    state = f"TABLE: each row is one case; `{label}` was recorded for every row except the last.\n" + "\n".join(lines)
    y = classes[_sample(rng, pq)]
    opts = {c: f"{label} = {c}" for c in classes}
    qs = [
        Question(
            "label",
            "choice",
            f"What is `{label}` for the last row?",
            y,
            opts,
            target={c: round(p, 6) for c, p in zip(classes, pq, strict=True)},
        )
    ]
    if k == 2:
        qs.append(
            Question(
                "positive",
                "noul",
                f"Is `{label}` = {classes[1]} for the last row?",
                float(y == classes[1]),
                target=round(pq[1], 6),
            )
        )
    group = stable_id("tabular", label, rng.random())
    meta = {"signal_columns": [c[0] for c in signal], "rows": n_rows, "interaction": bool(inter)}
    return [
        DecisionExample(stable_id(group, "t"), "tabular", "tabular.classify", state, tuple(qs), difficulty, group, meta)
    ]


def generate_series(rng: random.Random, difficulty: int) -> list[DecisionExample]:
    what, unit = rng.choice(SERIES_DOMAINS)
    n = (24, 36, 48, 72, 96)[difficulty - 1]
    mu = rng.uniform(20, 200)
    sigma = rng.uniform(0.02, 0.12) * mu
    phi = rng.uniform(0.0, 0.95)
    slope = rng.uniform(-0.5, 0.5) * sigma if difficulty >= 2 and rng.random() < 0.6 else 0.0
    period = rng.choice([7, 12]) if difficulty >= 3 and rng.random() < 0.6 else 0
    amp = rng.uniform(0.5, 3.0) * sigma if period else 0.0
    phase = rng.uniform(0, 2 * math.pi)

    def det(t: int) -> float:
        return mu + slope * t + (amp * math.sin(2 * math.pi * t / period + phase) if period else 0.0)

    z = rng.gauss(0, sigma / math.sqrt(1 - phi * phi))
    xs = []
    for t in range(1, n + 1):
        if t > 1:
            z = phi * z + rng.gauss(0, sigma)
        xs.append(round(det(t) + z, 1))
    h = rng.randint(1, min(difficulty, 5))
    mean = det(n + h) + phi**h * z
    sd = sigma * math.sqrt((1 - phi ** (2 * h)) / (1 - phi * phi))
    zf = z
    for _ in range(h):
        zf = phi * zf + rng.gauss(0, sigma)
    realised = det(n + h) + zf

    head = f"SERIES: {what} ({unit}), t = 1..{n}, oldest first.\n" + ", ".join(map(str, xs))
    when = "the next value" if h == 1 else f"the value {h} steps after the last one (t = {n + h})"
    group = stable_id("forecast", what, rng.random())
    meta = {"h": h, "phi": round(phi, 3), "trend": slope != 0.0, "season": period}

    c = round(mean + rng.uniform(-1.5, 1.5) * sd, 1)
    p_exceed = 1.0 - _phi((c - mean) / sd)
    q1 = Question("exceed", "noul", f"Will {when} be above {c}?", float(realised > c), target=round(p_exceed, 6))

    width = sd * rng.uniform(0.6, 1.4)
    centre = mean + rng.uniform(-0.5, 0.5) * sd
    edges = [round(centre + width * e, 1) for e in (-1, 0, 1)]
    cdf = [_phi((e - mean) / sd) for e in edges]
    probs = [cdf[0], cdf[1] - cdf[0], cdf[2] - cdf[1], 1 - cdf[2]]
    keys = ["below", "low_mid", "high_mid", "above"]
    texts = [f"below {edges[0]}", f"{edges[0]} to {edges[1]}", f"{edges[1]} to {edges[2]}", f"above {edges[2]}"]
    bin_ = keys[sum(realised > e for e in edges)]
    q2 = Question(
        "range",
        "choice",
        f"Which range will {when} fall in?",
        bin_,
        dict(zip(keys, texts, strict=True)),
        target={k: round(p, 6) for k, p in zip(keys, probs, strict=True)},
    )
    return [
        DecisionExample(stable_id(group, "e"), "forecast", "forecast.exceed", head, (q1,), difficulty, group, meta),
        DecisionExample(stable_id(group, "r"), "forecast", "forecast.range", head, (q2,), difficulty, group, meta),
    ]
