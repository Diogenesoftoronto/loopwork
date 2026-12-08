// Shared formatting, color ramps, EMA smoothing, @k grouping, and LCS diffing.

export const RUN_PALETTE = [
  "#60a9dc", // steel blue
  "#dfa04e", // warm amber
  "#4bc090", // emerald
  "#d96d6d", // vermilion
  "#9c84e0", // muted iris
  "#58c4c9", // teal
  "#d988b9", // dusty rose
  "#a3bd5a", // olive lime
];

// Sequential perceptual ramp for per-loop-pass (@k1 -> @kN)
const K_RAMP_STOPS = [
  [79, 126, 168],  // cool slate blue (low k)
  [54, 164, 168],  // crisp teal
  [104, 198, 138], // sage emerald
  [222, 182, 76],  // golden ochre
  [230, 126, 66],  // warm terracotta
  [217, 79, 79],   // signal coral (high k)
];

export function kColor(idx, total) {
  if (total <= 1) return "rgb(96, 169, 220)";
  const t = Math.max(0, Math.min(1, idx / (total - 1)));
  const scaled = t * (K_RAMP_STOPS.length - 1);
  const i = Math.min(K_RAMP_STOPS.length - 2, Math.floor(scaled));
  const f = scaled - i;
  const a = K_RAMP_STOPS[i];
  const b = K_RAMP_STOPS[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * f);
  const g = Math.round(a[1] + (b[1] - a[1]) * f);
  const bl = Math.round(a[2] + (b[2] - a[2]) * f);
  return `rgb(${r}, ${g}, ${bl})`;
}

export function runColor(index, isControl = false) {
  if (isControl) return "#8a95a6";
  return RUN_PALETTE[index % RUN_PALETTE.length];
}

export function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function fmtDuration(seconds) {
  if (seconds == null || !Number.isFinite(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  if (m > 0) return `${m}m ${String(sec).padStart(2, "0")}s`;
  return `${sec}s`;
}

export function fmtUsd(v) {
  if (v == null || !Number.isFinite(v)) return "$0.00";
  return `$${v.toFixed(2)}`;
}

export function fmtNum(v, digits = 4) {
  if (v == null || !Number.isFinite(v)) return "—";
  if (Math.abs(v) > 0 && Math.abs(v) < 1e-3) return v.toExponential(2);
  if (Math.abs(v) >= 1000) return v.toLocaleString(undefined, { maximumFractionDigits: 1 });
  return Number(v.toFixed(digits)).toString();
}

export function fmtSigned(v, digits = 3) {
  if (v == null || !Number.isFinite(v)) return "—";
  const prefix = v > 0 ? "+" : "";
  return `${prefix}${v.toFixed(digits)}`;
}

/** Parse metric key into { base, k } if ending with @k<n>. */
export function parsePassKey(key) {
  const m = /^(.+)@k(\d+)$/.exec(key);
  if (!m) return { base: key, k: null };
  return { base: m[1], k: parseInt(m[2], 10) };
}

/** Group metric keys into passGroups (Map<base, [{key, k}]>) and scalarKeys ([]). */
export function groupMetricKeys(keys) {
  const passMap = new Map();
  const scalars = [];
  for (const key of keys) {
    const { base, k } = parsePassKey(key);
    if (k !== null) {
      if (!passMap.has(base)) passMap.set(base, []);
      passMap.get(base).push({ key, k });
    } else {
      scalars.push(key);
    }
  }
  for (const list of passMap.values()) {
    list.sort((a, b) => a.k - b.k);
  }
  return { passMap, scalars: scalars.sort() };
}

/** Bias-corrected EMA over numeric array with nulls preserved. */
export function applyEma(values, alpha) {
  if (!alpha || alpha <= 0) return values.slice();
  const out = new Array(values.length).fill(null);
  let ema = null;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v == null || !Number.isFinite(v)) continue;
    if (ema === null) {
      ema = v;
    } else {
      ema = alpha * ema + (1 - alpha) * v;
    }
    out[i] = ema;
  }
  return out;
}

/** Sort output pass keys like k1, k2, k3, k4, k8 numerically. */
export function sortPassKeys(keys) {
  return [...keys].sort((a, b) => {
    const ma = /^k?(\d+)$/i.exec(a);
    const mb = /^k?(\d+)$/i.exec(b);
    if (ma && mb) return parseInt(ma[1], 10) - parseInt(mb[1], 10);
    return a.localeCompare(b);
  });
}

/** LCS diff between target tokens and output tokens. Returns [{type:'eq'|'ins'|'miss', text}]. */
export function diffTokens(targetStr, outputStr, mode = "word") {
  const tokenize = (s) =>
    mode === "char"
      ? [...(s ?? "")]
      : (s ?? "").match(/\S+|\s+/g) || [];

  const a = tokenize(targetStr);
  const b = tokenize(outputStr);
  const n = a.length;
  const m = b.length;

  // Guard huge sequences
  if (n * m > 120000) {
    return [{ type: targetStr === outputStr ? "eq" : "ins", text: outputStr ?? "" }];
  }

  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const ops = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      ops.push({ type: "eq", text: b[j] });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      ops.push({ type: "miss", text: a[i] });
      i++;
    } else {
      ops.push({ type: "ins", text: b[j] });
      j++;
    }
  }
  while (i < n) ops.push({ type: "miss", text: a[i++] });
  while (j < m) ops.push({ type: "ins", text: b[j++] });

  // Merge adjacent runs of same type
  const merged = [];
  for (const op of ops) {
    if (merged.length && merged[merged.length - 1].type === op.type) {
      merged[merged.length - 1].text += op.text;
    } else {
      merged.push({ ...op });
    }
  }
  return merged;
}

export function similarityScore(targetStr, outputStr) {
  const t = (targetStr ?? "").trim();
  const o = (outputStr ?? "").trim();
  if (!t && !o) return 1;
  if (!t || !o) return 0;
  if (t === o) return 1;
  const ops = diffTokens(t, o, "char");
  let eq = 0;
  for (const op of ops) if (op.type === "eq") eq += op.text.length;
  return (2 * eq) / (t.length + o.length);
}
