// View 03: Compute-Frontier view from evals/*.json
// Plots performance vs test-time compute (loop passes k or layer calls),
// with plain-English framing, headline KPIs, percentage formatting for accuracy,
// translucent 95% CI ribbons, dashed negative-control curves, and click-to-solo legend items.

import { escHtml, fmtNum, fmtSigned, RUN_PALETTE } from "./utils.js";

const fState = {
  xMode: "auto", // auto | passes | layer_calls
  metric: "ALL",
  selectedEvalKey: null, // null -> auto-select newest eval so we never open on a 100-line spaghetti plot
  layout: "overlay", // overlay | multiples
  showCi: true,
  showControls: true,
  soloKey: null, // click a legend item to focus one curve
};

const TASK_LABELS = {
  "e6/clm": "E6 · CLM Head",
  "e6/bare-logprob": "E6 · Bare Log-Prob",
  "e6/bare-cosine": "E6 · Bare Cosine",
  "e7/clm": "E7 OOD · CLM Head",
  "e7/bare-logprob": "E7 OOD · Bare Log-Prob",
  "e7/bare-cosine": "E7 OOD · Bare Cosine",
  modadd: "Modular Add",
  khop2: "2-Hop Reasoning",
  parity: "Parity",
  assoc: "Associative Recall",
  pattern: "Pattern Match",
  all: "Macro Average",
};

function friendlyTask(task) {
  return TASK_LABELS[task] || task;
}

function isPctMetric(metric) {
  const m = String(metric || "").toLowerCase();
  return m === "acc" || m === "accuracy" || m.endsWith("_acc") || m.includes("accuracy");
}

function fmtMetric(val, metric) {
  if (val == null || !Number.isFinite(val)) return "—";
  if (isPctMetric(metric)) return `${(val * 100).toFixed(1)}%`;
  return fmtNum(val, 3);
}

function fmtDelta(delta, metric) {
  if (delta == null || !Number.isFinite(delta)) return "—";
  if (isPctMetric(metric)) {
    const pts = delta * 100;
    return `${pts >= 0 ? "+" : ""}${pts.toFixed(1)} pts`;
  }
  return fmtSigned(delta, 3);
}

function friendlyMetricLabel(metric) {
  const m = String(metric || "").toLowerCase();
  if (m === "acc" || m === "accuracy") return "Accuracy (%) — higher is better";
  if (m === "loss" || m === "nll") return `${metric.toUpperCase()} — lower is better`;
  return metric;
}

function lowerIsBetter(metric) {
  const m = String(metric || "").toLowerCase();
  return m === "loss" || m === "nll" || m.includes("err") || m.includes("latency") || m.includes("tv");
}

export function renderFrontierView(container, ctx) {
  const evalEntries = (ctx.allEvals || [])
    .filter((e) => ctx.showDemo || !e.is_demo)
    .slice()
    .sort((a, b) => String(b.dir_name || "").localeCompare(String(a.dir_name || "")));

  if (evalEntries.length === 0) {
    container.innerHTML = `
      <div class="section-head">
        <div>
          <h2 class="section-title">Compute Frontier</h2>
          <p class="section-caption">Performance vs. thinking passes from <code>runs/*/evals/*.json</code>. Negative controls draw dashed in grey.</p>
        </div>
      </div>
      <div class="empty-state">
        <h3>No eval sweeps found</h3>
        <p>Write structured sweep results to <code>runs/&lt;run_id&gt;/evals/*.json</code> following <code>docs/RUN_SCHEMA.md</code>.</p>
      </div>`;
    return;
  }

  const evalKeys = evalEntries.map((e) => `${e.dir_name}::${e.eval_name}`);
  if (fState.selectedEvalKey === null || (fState.selectedEvalKey !== "ALL" && !evalKeys.includes(fState.selectedEvalKey))) {
    // Prefer the newest non-control eval that has multiple pass counts (e.g. e4_inkling_clm or loop_sweep)
    const preferred =
      evalEntries.find((e) => !e.is_control && (e.data?.rows || []).length >= 4) || evalEntries[0];
    fState.selectedEvalKey = `${preferred.dir_name}::${preferred.eval_name}`;
    fState.soloKey = null;
  }

  const activeEntries =
    fState.selectedEvalKey === "ALL"
      ? evalEntries
      : evalEntries.filter((e) => `${e.dir_name}::${e.eval_name}` === fState.selectedEvalKey);

  const metricSet = new Set();
  let hasLayerCalls = false;
  for (const e of activeEntries) {
    for (const r of e.data?.rows || []) {
      if (r && r.metric) metricSet.add(String(r.metric));
      if (r && typeof r.layer_calls === "number" && Number.isFinite(r.layer_calls)) hasLayerCalls = true;
    }
  }
  const metrics = [...metricSet].sort();
  if (fState.metric === "ALL" || !metricSet.has(fState.metric)) {
    fState.metric = metrics.includes("accuracy") ? "accuracy" : metrics.includes("acc") ? "acc" : metrics[0] || "acc";
  }

  const effectiveX =
    fState.xMode === "auto"
      ? hasLayerCalls
        ? "layer_calls"
        : "passes"
      : fState.xMode === "layer_calls" && !hasLayerCalls
      ? "passes"
      : fState.xMode;

  // Normalize rows for chosen metric
  const rows = [];
  for (const e of activeEntries) {
    const declaredX = String(e.data?.x || "passes");
    for (const r of e.data?.rows || []) {
      if (!r || String(r.metric || "value") !== fState.metric) continue;
      if (typeof r.value !== "number" || !Number.isFinite(r.value)) continue;
      const xVal =
        effectiveX === "layer_calls"
          ? r.layer_calls ?? r.passes ?? r[declaredX]
          : r.passes ?? r[declaredX] ?? r.layer_calls;
      if (typeof xVal !== "number" || !Number.isFinite(xVal)) continue;
      const ctrlLabel = r.control || (e.is_control ? e.control_tags.join(", ") || "control" : null);
      rows.push({
        run_id: e.run_id,
        dir_name: e.dir_name,
        eval_name: e.eval_name,
        task: String(r.task || "default"),
        metric: fState.metric,
        x: xVal,
        passes: r.passes,
        layer_calls: r.layer_calls,
        value: r.value,
        ci_lo: typeof r.ci_lo === "number" ? r.ci_lo : null,
        ci_hi: typeof r.ci_hi === "number" ? r.ci_hi : null,
        chance: typeof r.chance === "number" ? r.chance : null,
        n: r.n ?? null,
        control: ctrlLabel,
        is_control: ctrlLabel !== null,
      });
    }
  }

  const multiRun = new Set(rows.map((r) => r.run_id)).size > 1;
  const tasks = [...new Set(rows.map((r) => r.task))].sort();
  const taskColors = new Map(tasks.map((t, i) => [t, RUN_PALETTE[i % RUN_PALETTE.length]]));

  // Compute plain-English summary KPIs for the active selection
  const treatRows = rows.filter((r) => !r.is_control);
  const ctrlRows = rows.filter((r) => r.is_control);
  const bestComparator = lowerIsBetter(fState.metric)
    ? (a, b) => a.value - b.value
    : (a, b) => b.value - a.value;
  const bestTreat = treatRows.slice().sort(bestComparator)[0] || null;
  const matchedCtrl = bestTreat
    ? ctrlRows.find((c) => c.task === bestTreat.task && c.x === bestTreat.x) ||
      ctrlRows.find((c) => c.x === bestTreat.x) ||
      ctrlRows[0] ||
      null
    : null;
  const uniquePasses = [...new Set(rows.map((r) => r.passes).filter((v) => typeof v === "number"))].sort((a, b) => a - b);

  const summaryHtml = bestTreat
    ? `
    <div class="frontier-summary">
      <div class="frontier-kpi">
        <span class="frontier-kpi-label">Best result</span>
        <strong class="frontier-kpi-val">${escHtml(fmtMetric(bestTreat.value, fState.metric))}</strong>
        <span class="frontier-kpi-sub">${escHtml(friendlyTask(bestTreat.task))} at ${
          bestTreat.passes != null ? `k=${bestTreat.passes} pass${bestTreat.passes === 1 ? "" : "es"}` : `${effectiveX}=${bestTreat.x}`
        }${bestTreat.ci_lo != null ? ` (95% CI ${fmtMetric(bestTreat.ci_lo, fState.metric)}–${fmtMetric(bestTreat.ci_hi, fState.metric)})` : ""}</span>
      </div>
      <div class="frontier-kpi">
        <span class="frontier-kpi-label">vs. Negative Control</span>
        <strong class="frontier-kpi-val ${
          matchedCtrl &&
          ((lowerIsBetter(fState.metric) && bestTreat.value < matchedCtrl.value) ||
            (!lowerIsBetter(fState.metric) && bestTreat.value > matchedCtrl.value))
            ? "good"
            : ""
        }">${matchedCtrl ? escHtml(fmtDelta(bestTreat.value - matchedCtrl.value, fState.metric)) : "No control"}</strong>
        <span class="frontier-kpi-sub">${
          matchedCtrl
            ? `${escHtml(matchedCtrl.control)}: ${escHtml(fmtMetric(matchedCtrl.value, fState.metric))}`
            : "Enable Controls or select a sweep with a dead-fish control"
        }</span>
      </div>
      <div class="frontier-kpi">
        <span class="frontier-kpi-label">How to read this</span>
        <strong class="frontier-kpi-val" style="font-size:14px">${
          uniquePasses.length
            ? `k = ${uniquePasses[0]} → ${uniquePasses[uniquePasses.length - 1]} loops`
            : `${rows.length} points`
        }</strong>
        <span class="frontier-kpi-sub">Left = faster (fewer loops), right = deeper thinking. Solid = model, dashed grey = dead-fish control. Click any legend item to isolate it.</span>
      </div>
    </div>`
    : "";

  const xLabel =
    effectiveX === "layer_calls"
      ? "Compute budget: Layer calls (more →)"
      : "Test-time compute: Recurrent loop passes k (faster ← · → deeper)";
  const yLabel = friendlyMetricLabel(fState.metric);

  container.innerHTML = `
    <div class="section-head">
      <div>
        <h2 class="section-title">Compute Frontier</h2>
        <p class="section-caption">How accuracy changes as the model spends more recurrent thinking passes (<code>k</code>). Shaded ribbons are 95% bootstrap CIs; dashed grey lines are negative controls.</p>
      </div>
      <div class="toolbar-group">
        <select class="select mono" id="f-eval-sel" aria-label="Select evaluation run">
          ${evalKeys
            .map((k) => {
              const [dir, ev] = k.split("::");
              return `<option value="${escHtml(k)}" ${fState.selectedEvalKey === k ? "selected" : ""}>${escHtml(dir)} · ${escHtml(ev)}</option>`;
            })
            .join("")}
          <option value="ALL" ${fState.selectedEvalKey === "ALL" ? "selected" : ""}>All eval files (${evalEntries.length})</option>
        </select>

        <div class="pill-group">
          ${metrics
            .map(
              (m) => `<button class="pill-btn ${fState.metric === m ? "active" : ""}" data-fmetric="${escHtml(m)}">${escHtml(m)}</button>`
            )
            .join("")}
        </div>

        ${
          hasLayerCalls
            ? `<div class="pill-group">
                <button class="pill-btn ${effectiveX === "passes" ? "active" : ""}" data-fx="passes">Loop passes (k)</button>
                <button class="pill-btn ${effectiveX === "layer_calls" ? "active" : ""}" data-fx="layer_calls">Layer calls</button>
              </div>`
            : ""
        }

        <div class="pill-group">
          <button class="pill-btn ${fState.layout === "overlay" ? "active" : ""}" data-flayout="overlay">Combined</button>
          <button class="pill-btn ${fState.layout === "multiples" ? "active" : ""}" data-flayout="multiples">By Task</button>
        </div>

        <button class="btn small ${fState.showCi ? "active" : ""}" id="f-ci-btn">95% CI</button>
        <button class="btn small ${fState.showControls ? "active" : ""}" id="f-ctrl-btn">Controls</button>
      </div>
    </div>

    ${summaryHtml}
    <div class="frontier-grid ${fState.layout === "overlay" ? "overlay" : ""}" id="frontier-grid"></div>
  `;

  // Wire controls
  const evalSel = container.querySelector("#f-eval-sel");
  if (evalSel) {
    evalSel.addEventListener("change", (e) => {
      fState.selectedEvalKey = e.target.value;
      fState.soloKey = null;
      renderFrontierView(container, ctx);
    });
  }
  container.querySelectorAll("[data-fmetric]").forEach((b) =>
    b.addEventListener("click", () => {
      fState.metric = b.dataset.fmetric;
      renderFrontierView(container, ctx);
    })
  );
  container.querySelectorAll("[data-fx]").forEach((b) =>
    b.addEventListener("click", () => {
      fState.xMode = b.dataset.fx;
      renderFrontierView(container, ctx);
    })
  );
  container.querySelectorAll("[data-flayout]").forEach((b) =>
    b.addEventListener("click", () => {
      fState.layout = b.dataset.flayout;
      renderFrontierView(container, ctx);
    })
  );
  container.querySelector("#f-ci-btn")?.addEventListener("click", () => {
    fState.showCi = !fState.showCi;
    renderFrontierView(container, ctx);
  });
  container.querySelector("#f-ctrl-btn")?.addEventListener("click", () => {
    fState.showControls = !fState.showControls;
    renderFrontierView(container, ctx);
  });

  const grid = container.querySelector("#frontier-grid");
  if (!grid) return;

  const rerender = () => renderFrontierView(container, ctx);

  if (fState.layout === "overlay") {
    const titlePrefix =
      fState.selectedEvalKey === "ALL"
        ? `All Runs (${evalEntries.length})`
        : fState.selectedEvalKey.replace("::", " · ");
    const card = buildFrontierCard({
      title: `${titlePrefix}`,
      rows,
      taskColors,
      xLabel,
      yLabel,
      metric: fState.metric,
      effectiveX,
      multiRun,
      tall: true,
      onSoloChange: rerender,
    });
    grid.appendChild(card);
  } else {
    for (const task of tasks) {
      const taskRows = rows.filter((r) => r.task === task);
      const card = buildFrontierCard({
        title: `${friendlyTask(task)}`,
        rows: taskRows,
        taskColors,
        xLabel: effectiveX === "layer_calls" ? "Layer calls" : "Loop passes (k)",
        yLabel: isPctMetric(fState.metric) ? "Accuracy (%)" : fState.metric,
        metric: fState.metric,
        effectiveX,
        multiRun,
        tall: false,
        onSoloChange: rerender,
      });
      grid.appendChild(card);
    }
  }
}

function buildFrontierCard({ title, rows, taskColors, xLabel, yLabel, metric, effectiveX, multiRun, tall, onSoloChange }) {
  const card = document.createElement("article");
  card.className = "chart-card";

  // Group rows into series by (run_id, eval_name, task, control)
  const seriesMap = new Map();
  for (const r of rows) {
    if (r.is_control && !fState.showControls) continue;
    const key = `${r.run_id}|${r.eval_name}|${r.task}|${r.control || ""}`;
    if (!seriesMap.has(key)) {
      seriesMap.set(key, {
        key,
        task: r.task,
        run_id: r.run_id,
        control: r.control,
        is_control: r.is_control,
        color: r.is_control ? "#8a95a6" : taskColors.get(r.task) || "#60a9dc",
        points: [],
      });
    }
    seriesMap.get(key).points.push(r);
  }

  const seriesList = [...seriesMap.values()].map((s) => {
    s.points.sort((a, b) => a.x - b.x);
    return s;
  });
  seriesList.sort((a, b) => (a.is_control === b.is_control ? a.task.localeCompare(b.task) : a.is_control ? -1 : 1));

  const allPts = seriesList.flatMap((s) => s.points);
  if (allPts.length === 0) {
    card.innerHTML = `<div class="chart-head"><span class="chart-title">${escHtml(title)}</span></div>
      <div class="muted mono" style="padding:24px;text-align:center">No points to display.</div>`;
    return card;
  }

  const xs = allPts.map((p) => p.x);
  const ys = allPts.flatMap((p) => [p.value, ...(fState.showCi && p.ci_lo != null ? [p.ci_lo, p.ci_hi] : [])]);
  let xMin = Math.min(...xs);
  let xMax = Math.max(...xs);
  if (xMin === xMax) {
    xMin -= 1;
    xMax += 1;
  }
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);
  const yPad = (yMax - yMin || 0.1) * 0.12;
  yMin = Math.max(0, yMin - yPad);
  yMax = isPctMetric(metric) ? Math.min(1.05, yMax + yPad) : yMax + yPad;

  const W = tall ? 960 : 540;
  const H = tall ? 380 : 280;
  const pad = { top: 20, right: 64, bottom: 44, left: 62 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const sy = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  const uniqueX = [...new Set(xs)].sort((a, b) => a - b);
  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + (i / 4) * (yMax - yMin));

  const gridSvg = [
    ...yTicks.map((yv) => {
      const yy = sy(yv).toFixed(1);
      const lbl = isPctMetric(metric) ? `${Math.round(yv * 100)}%` : fmtNum(yv, 3);
      return `<line x1="${pad.left}" x2="${W - pad.right}" y1="${yy}" y2="${yy}" stroke="var(--chart-grid)" stroke-width="1"/>
        <text x="${pad.left - 8}" y="${yy}" dy="0.35em" text-anchor="end" fill="var(--chart-axis)" font-family="IBM Plex Mono, monospace" font-size="11">${lbl}</text>`;
    }),
    ...uniqueX.map((xv) => {
      const xx = sx(xv).toFixed(1);
      const xTickLbl = effectiveX === "passes" ? `k=${xv}` : `${xv}`;
      return `<line x1="${xx}" x2="${xx}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--chart-grid)" stroke-width="1"/>
        <text x="${xx}" y="${H - pad.bottom + 17}" text-anchor="middle" fill="var(--chart-axis)" font-family="IBM Plex Mono, monospace" font-size="11">${xTickLbl}</text>`;
    }),
  ].join("");

  const chanceVals = [...new Set(allPts.map((p) => p.chance).filter((v) => typeof v === "number"))];
  const chanceSvg =
    chanceVals.length === 1 && chanceVals[0] >= yMin && chanceVals[0] <= yMax
      ? `<line x1="${pad.left}" x2="${W - pad.right}" y1="${sy(chanceVals[0]).toFixed(1)}" y2="${sy(chanceVals[0]).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="3 4" stroke-width="1.2"/>
         <text x="${W - pad.right - 4}" y="${(sy(chanceVals[0]) - 5).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-family="IBM Plex Mono, monospace" font-size="10">random chance (${fmtMetric(chanceVals[0], metric)})</text>`
      : "";

  const bandsSvg = [];
  const linesSvg = [];
  const dotsSvg = [];
  const endLabelsSvg = [];
  const hasSolo = fState.soloKey && seriesList.some((s) => s.key === fState.soloKey);

  for (const s of seriesList) {
    const muted = hasSolo && s.key !== fState.soloKey;
    const opacity = muted ? 0.14 : 1.0;
    const pts = s.points;

    if (fState.showCi && !muted) {
      const ciPts = pts.filter((p) => p.ci_lo != null && p.ci_hi != null);
      if (ciPts.length >= 2) {
        const top = ciPts.map((p) => `${sx(p.x).toFixed(1)},${sy(p.ci_hi).toFixed(1)}`);
        const bot = [...ciPts].reverse().map((p) => `${sx(p.x).toFixed(1)},${sy(p.ci_lo).toFixed(1)}`);
        bandsSvg.push(
          `<polygon points="${[...top, ...bot].join(" ")}" fill="${s.color}" fill-opacity="${s.is_control ? 0.08 : 0.14}" stroke="none"/>`
        );
      }
      for (const p of ciPts) {
        const xx = sx(p.x).toFixed(1);
        bandsSvg.push(
          `<line x1="${xx}" x2="${xx}" y1="${sy(p.ci_lo).toFixed(1)}" y2="${sy(p.ci_hi).toFixed(1)}" stroke="${s.color}" stroke-opacity="${s.is_control ? 0.3 : 0.5}" stroke-width="1.2"/>`
        );
      }
    }

    const pathD = pts
      .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.value).toFixed(1)}`)
      .join(" ");
    linesSvg.push(
      `<path d="${pathD}" fill="none" stroke="${s.color}" stroke-opacity="${opacity}" stroke-width="${s.is_control ? 1.8 : muted ? 1.6 : 2.6}" ${
        s.is_control ? 'stroke-dasharray="6 4"' : ""
      } stroke-linejoin="round" stroke-linecap="round"/>`
    );

    pts.forEach((p, idx) => {
      dotsSvg.push(
        `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.value).toFixed(1)}" r="${s.is_control ? 3.2 : 4.4}"
          fill="${s.is_control ? "var(--surface)" : s.color}" fill-opacity="${opacity}" stroke="${s.color}" stroke-opacity="${opacity}" stroke-width="1.8"
          class="frontier-pt" data-skey="${escHtml(s.key)}" data-pidx="${idx}"/>`
      );
    });

    // Direct end-of-line value badge for unmuted series when not overcrowded
    if (!muted && seriesList.length <= 12 && pts.length > 0) {
      const last = pts[pts.length - 1];
      endLabelsSvg.push(
        `<text x="${(sx(last.x) + 8).toFixed(1)}" y="${sy(last.value).toFixed(1)}" dy="0.35em" fill="${s.color}" font-family="IBM Plex Mono, monospace" font-size="10.5" font-weight="${s.is_control ? "400" : "600"}">${fmtMetric(last.value, metric)}</text>`
      );
    }
  }

  const legendItems = seriesList
    .map((s) => {
      const base = friendlyTask(s.task);
      const runBit = multiRun ? ` (${s.run_id.slice(-14)})` : "";
      const lbl = s.is_control ? `${base} · control: ${s.control}${runBit}` : `${base}${runBit}`;
      const isMuted = hasSolo && s.key !== fState.soloKey;
      const isSolo = hasSolo && s.key === fState.soloKey;
      return `<button type="button" class="legend-item frontier-legend-btn ${isMuted ? "muted-series" : ""} ${isSolo ? "solo-series" : ""}" data-skey="${escHtml(s.key)}" style="color:${s.color}" title="Click to isolate this curve">
        <span class="legend-line ${s.is_control ? "dashed" : ""}"></span>
        <span style="color:var(--text-2)">${escHtml(lbl)}</span>
      </button>`;
    })
    .join("");

  const nRange = [...new Set(allPts.map((p) => p.n).filter((v) => v != null))].sort((a, b) => a - b);
  const nLabel =
    nRange.length === 0 ? "—" : nRange.length === 1 ? `n=${nRange[0]}` : `n=${nRange[0]}–${nRange[nRange.length - 1]}`;

  card.innerHTML = `
    <div class="chart-head">
      <span class="chart-title">${escHtml(title)}</span>
      <span class="muted mono" style="font-size:11px">${nLabel} · 95% bootstrap CI${hasSolo ? " · filtered (click again to reset)" : ""}</span>
    </div>
    <div class="frontier-svg-wrap">
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block" role="img" aria-label="${escHtml(title)}">
        ${gridSvg}
        ${chanceSvg}
        <line x1="${pad.left}" x2="${W - pad.right}" y1="${H - pad.bottom}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1"/>
        <line x1="${pad.left}" x2="${pad.left}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1"/>
        <text x="${pad.left + plotW / 2}" y="${H - 7}" text-anchor="middle" fill="var(--text-2)" font-family="IBM Plex Mono, monospace" font-size="11">${escHtml(xLabel)}</text>
        <text transform="translate(15 ${pad.top + plotH / 2}) rotate(-90)" text-anchor="middle" fill="var(--text-2)" font-family="IBM Plex Mono, monospace" font-size="11">${escHtml(yLabel)}</text>
        ${bandsSvg.join("")}
        ${linesSvg.join("")}
        ${endLabelsSvg.join("")}
        <line class="f-crosshair" x1="0" x2="0" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--accent)" stroke-dasharray="3 3" stroke-width="1" style="display:none"/>
        ${dotsSvg.join("")}
      </svg>
      <div class="frontier-tooltip"></div>
    </div>
    <div class="frontier-legend">${legendItems}</div>
  `;

  // Click legend item to solo/un-solo a series
  card.querySelectorAll(".frontier-legend-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.skey;
      fState.soloKey = fState.soloKey === k ? null : k;
      onSoloChange();
    });
  });

  // Interactive hover across x columns
  const wrap = card.querySelector(".frontier-svg-wrap");
  const svg = card.querySelector("svg");
  const tip = card.querySelector(".frontier-tooltip");
  const crosshair = card.querySelector(".f-crosshair");

  svg.addEventListener("mousemove", (ev) => {
    const rect = svg.getBoundingClientRect();
    const mx = ((ev.clientX - rect.left) / rect.width) * W;
    if (mx < pad.left - 8 || mx > W - pad.right + 8) {
      tip.style.display = "none";
      crosshair.style.display = "none";
      return;
    }
    let bestX = uniqueX[0];
    let bestDist = Infinity;
    for (const xv of uniqueX) {
      const d = Math.abs(sx(xv) - mx);
      if (d < bestDist) {
        bestDist = d;
        bestX = xv;
      }
    }
    const cx = sx(bestX);
    crosshair.setAttribute("x1", cx.toFixed(1));
    crosshair.setAttribute("x2", cx.toFixed(1));
    crosshair.style.display = "block";

    const atX = allPts.filter((p) => p.x === bestX);
    const samplePt = atX[0];
    const headerBits = [
      `<strong>${effectiveX === "passes" ? `k = ${bestX} loop${bestX === 1 ? "" : "s"}` : `${effectiveX} = ${bestX}`}</strong>`,
    ];
    if (samplePt?.passes != null && effectiveX !== "passes") headerBits.push(`k=${samplePt.passes}`);
    if (samplePt?.layer_calls != null && effectiveX !== "layer_calls") headerBits.push(`calls=${samplePt.layer_calls}`);

    const byTask = new Map();
    for (const p of atX) {
      if (!byTask.has(p.task)) byTask.set(p.task, { treat: null, ctrl: null });
      if (p.is_control) byTask.get(p.task).ctrl = p;
      else byTask.get(p.task).treat = p;
    }

    const lines = [...byTask.entries()].map(([task, pair]) => {
      const col = taskColors.get(task) || "#60a9dc";
      const tStr = pair.treat
        ? `<strong>${fmtMetric(pair.treat.value, metric)}</strong>` +
          (pair.treat.ci_lo != null
            ? ` <span class="muted">[${fmtMetric(pair.treat.ci_lo, metric)}, ${fmtMetric(pair.treat.ci_hi, metric)}]</span>`
            : "")
        : "—";
      let cStr = "";
      if (pair.ctrl) {
        const gap = pair.treat ? pair.treat.value - pair.ctrl.value : null;
        const overlap =
          pair.treat && pair.treat.ci_lo != null && pair.ctrl.ci_lo != null
            ? pair.treat.ci_lo <= pair.ctrl.ci_hi && pair.ctrl.ci_lo <= pair.treat.ci_hi
            : false;
        cStr = `<div style="padding-left:12px;color:var(--muted)">ctrl (${escHtml(pair.ctrl.control)}): ${fmtMetric(pair.ctrl.value, metric)}${
          gap != null
            ? ` · <span style="color:${overlap ? "var(--red)" : "var(--green)"}">${fmtDelta(gap, metric)}${overlap ? " (CI overlap)" : ""}</span>`
            : ""
        }</div>`;
      }
      return `<div style="margin-top:5px">
        <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${col};margin-right:5px"></span>
        <span>${escHtml(friendlyTask(task))}:</span> ${tStr}
        ${cStr}
      </div>`;
    });

    tip.innerHTML = `<div>${headerBits.join(" · ")}</div>${lines.join("")}`;
    tip.style.display = "block";
    const tipX = (cx / W) * wrap.clientWidth;
    const placeLeft = tipX > wrap.clientWidth * 0.58;
    tip.style.left = placeLeft ? `${Math.max(8, tipX - tip.offsetWidth - 14)}px` : `${tipX + 14}px`;
    tip.style.top = "12px";
  });

  svg.addEventListener("mouseleave", () => {
    tip.style.display = "none";
    crosshair.style.display = "none";
  });

  return card;
}
