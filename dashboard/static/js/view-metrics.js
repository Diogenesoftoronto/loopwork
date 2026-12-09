// View 02: Run comparison charts (uPlot) with automatic @k<n> grouping,
// sequential color ramp, EMA smoothing slider, and log-Y toggle.

import {
  applyEma,
  escHtml,
  fmtNum,
  groupMetricKeys,
  kColor,
  runColor,
} from "./utils.js";

const mState = {
  ema: 0.35,
  logY: false,
  xAxis: "step", // step | rel_min
  groupPasses: true,
  showRawGhost: true,
  metricQuery: "",
  preset: "overview", // overview | loss | val_acc | optim | custom
  selectedItems: new Set(), // "pass:<base>" or "scalar:<key>"
  initializedSelection: false,
  expandedCards: new Set(),
};

function selectPreset(preset, chartItems) {
  mState.preset = preset;
  mState.selectedItems.clear();
  const pick = (pred) => chartItems.filter(pred);
  let chosen = [];
  if (preset === "overview") {
    chosen = [
      ...pick((c) => c.label === "train/loss" || c.label === "train/loss@k*"),
      ...pick((c) => c.label === "eval/loss@k*" || c.label === "val/loss@k*" || c.label === "val/e6_loss@k*"),
      ...pick((c) => c.label === "eval/acc@k*" || c.label === "val/acc@k*" || c.label === "val/e6_acc@k*"),
      ...pick((c) => c.label === "train/grad_norm" || c.label === "train/grad_norm@k*"),
      ...pick((c) => c.label === "train/lr" || c.label === "train/lr@k*"),
      ...pick((c) => c.label === "sys/tokens_per_s"),
    ];
  } else if (preset === "loss") {
    chosen = pick((c) => c.label.includes("loss"));
  } else if (preset === "val_acc") {
    chosen = pick((c) => c.label.includes("acc") || c.label.includes("clm_"));
  } else if (preset === "optim") {
    chosen = pick(
      (c) =>
        c.label.includes("grad_norm") ||
        c.label.includes("/lr") ||
        c.label.includes("tokens_per_s") ||
        c.label.includes("logit_scale")
    );
  }
  const seen = new Set();
  for (const item of chosen) {
    if (seen.has(item.id)) continue;
    seen.add(item.id);
    mState.selectedItems.add(item.id);
    if (mState.selectedItems.size >= 6) break;
  }
  if (mState.selectedItems.size === 0) {
    for (const item of chartItems.slice(0, 4)) mState.selectedItems.add(item.id);
  }
}

function buildDiagnosticsStrip(chosenRuns, ctx) {
  if (!chosenRuns.length) return "";
  // Summarize across the primary (first selected) run so the user immediately sees
  // Train Loss, Held-Out Val Loss + Generalization Gap, Held-Out Val Acc, and Optim Health.
  const primary = chosenRuns[0];
  const rows = ctx.metricsCache.get(primary.dir_name) || [];
  if (!rows.length) return "";

  const firstVal = (keys) => {
    for (const r of rows) {
      for (const k of keys) {
        if (typeof r[k] === "number" && Number.isFinite(r[k])) return { step: r.step, val: r[k], key: k };
      }
    }
    return null;
  };
  const lastVal = (keys) => {
    for (let i = rows.length - 1; i >= 0; i--) {
      const r = rows[i];
      for (const k of keys) {
        if (typeof r[k] === "number" && Number.isFinite(r[k])) return { step: r.step, val: r[k], key: k };
      }
    }
    return null;
  };
  const bestVal = (keys, minimize) => {
    let best = null;
    for (const r of rows) {
      for (const k of keys) {
        const v = r[k];
        if (typeof v !== "number" || !Number.isFinite(v)) continue;
        if (!best || (minimize ? v < best.val : v > best.val)) best = { step: r.step, val: v, key: k };
      }
    }
    return best;
  };

  const keys = primary.metric_keys || [];
  const trainLossKeys = keys.filter((k) => k === "train/loss" || k.startsWith("train/loss@"));
  const valLossKeys = keys.filter(
    (k) => k.startsWith("eval/loss") || k.startsWith("val/loss") || k.startsWith("val/e6_loss")
  );
  const valAccKeys = keys.filter(
    (k) =>
      k.startsWith("eval/acc") ||
      k.startsWith("val/acc") ||
      k.startsWith("val/e6_acc") ||
      k === "clm_e6"
  );
  const gradKeys = keys.filter((k) => k.includes("grad_norm"));
  const lrKeys = keys.filter((k) => k.includes("/lr"));
  const tpsKeys = keys.filter((k) => k.includes("tokens_per_s"));

  const t0 = firstVal(trainLossKeys);
  const tLast = lastVal(trainLossKeys);
  const vBestLoss = bestVal(valLossKeys, true);
  const vBestAcc = bestVal(valAccKeys, false);
  const gLast = lastVal(gradKeys);
  const lrLast = lastVal(lrKeys);
  const tpsLast = lastVal(tpsKeys);

  const dropPct =
    t0 && tLast && t0.val > 0 ? `${(((tLast.val - t0.val) / t0.val) * 100).toFixed(1)}% from step ${t0.step}` : "";
  const gapStr =
    tLast && vBestLoss
      ? `val−train gap: ${(vBestLoss.val - tLast.val) >= 0 ? "+" : ""}${fmtNum(vBestLoss.val - tLast.val, 3)}`
      : "";

  return `
    <div class="frontier-summary" style="margin-bottom:14px">
      <div class="frontier-kpi">
        <span class="frontier-kpi-label">Train Loss · ${escHtml(primary.run_id.slice(-22))}</span>
        <strong class="frontier-kpi-val">${tLast ? fmtNum(tLast.val, 4) : "—"}</strong>
        <span class="frontier-kpi-sub">${tLast ? `step ${tLast.step}${dropPct ? ` (${dropPct})` : ""}` : "No train/loss stream logged"}</span>
      </div>
      <div class="frontier-kpi">
        <span class="frontier-kpi-label">Best Held-Out Val Loss</span>
        <strong class="frontier-kpi-val">${vBestLoss ? fmtNum(vBestLoss.val, 4) : "—"}</strong>
        <span class="frontier-kpi-sub">${vBestLoss ? `${escHtml(vBestLoss.key)} @ step ${vBestLoss.step}${gapStr ? ` · ${gapStr}` : ""}` : "No held-out val loss logged"}</span>
      </div>
      <div class="frontier-kpi">
        <span class="frontier-kpi-label">Best Held-Out Accuracy</span>
        <strong class="frontier-kpi-val good">${vBestAcc ? `${(vBestAcc.val * 100).toFixed(1)}%` : "—"}</strong>
        <span class="frontier-kpi-sub">${vBestAcc ? `${escHtml(vBestAcc.key)} @ step ${vBestAcc.step}` : "No held-out accuracy logged"}</span>
      </div>
      <div class="frontier-kpi">
        <span class="frontier-kpi-label">Optimization Health</span>
        <strong class="frontier-kpi-val" style="font-size:15px">${gLast ? `‖∇‖ ${fmtNum(gLast.val, 2)}` : "—"}${lrLast ? ` · lr ${lrLast.val.toExponential(1)}` : ""}</strong>
        <span class="frontier-kpi-sub">${tpsLast ? `${Math.round(tpsLast.val).toLocaleString()} tok/s · ` : ""}${rows.length} logged points${chosenRuns.length > 1 ? ` · comparing ${chosenRuns.length} runs` : ""}</span>
      </div>
    </div>`;
}

let activePlots = [];

function destroyPlots() {
  for (const p of activePlots) {
    try { p.destroy(); } catch {}
  }
  activePlots = [];
}

function getCssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function renderMetricsView(container, ctx) {
  destroyPlots();

  const metricRuns = ctx.visibleRuns.filter((r) => r.has_metrics);
  const chosenRuns = metricRuns.filter((r) => ctx.selectedRuns.has(r.dir_name));

  // Collect union of metric keys across chosen runs (fallback to all metricRuns if none selected)
  const keyPoolRuns = chosenRuns.length ? chosenRuns : metricRuns;
  const keySet = new Set();
  for (const r of keyPoolRuns) {
    for (const k of r.metric_keys || []) keySet.add(k);
  }
  const allKeys = [...keySet].sort();
  const { passMap, scalars } = groupMetricKeys(allKeys);

  // Build selectable chart descriptors
  const chartItems = [];
  if (mState.groupPasses) {
    for (const [base, members] of [...passMap.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
      chartItems.push({ id: `pass:${base}`, label: `${base}@k*`, kind: "pass", base, members });
    }
    for (const key of scalars) {
      chartItems.push({ id: `scalar:${key}`, label: key, kind: "scalar", key });
    }
  } else {
    for (const key of allKeys) {
      chartItems.push({ id: `scalar:${key}`, label: key, kind: "scalar", key });
    }
  }

  // Default initial selection: use the ML Overview preset (train loss, held-out val loss/acc, grad norm, lr)
  if (!mState.initializedSelection && chartItems.length > 0) {
    mState.initializedSelection = true;
    selectPreset(mState.preset, chartItems);
  }

  const visibleItems = chartItems.filter((item) =>
    !mState.metricQuery || item.label.toLowerCase().includes(mState.metricQuery.toLowerCase())
  );
  const activeItems = chartItems.filter((item) => mState.selectedItems.has(item.id));
  const diagStrip = buildDiagnosticsStrip(chosenRuns, ctx);

  container.innerHTML = `
    <div class="section-head">
      <div>
        <h2 class="section-title">Training &amp; Held-Out Validation Curves</h2>
        <p class="section-caption">Live step-by-step training loss, held-out validation loss &amp; accuracy, gradient norms, and learning rate. Keys ending in <code>@k&lt;n&gt;</code> group by loop depth; negative controls render dashed.</p>
      </div>
      <div class="toolbar-group">
        <div class="pill-group" role="group" aria-label="Metric presets">
          <button class="pill-btn ${mState.preset === "overview" ? "active" : ""}" data-mpreset="overview">ML Overview</button>
          <button class="pill-btn ${mState.preset === "loss" ? "active" : ""}" data-mpreset="loss">Train vs Val Loss</button>
          <button class="pill-btn ${mState.preset === "val_acc" ? "active" : ""}" data-mpreset="val_acc">Held-Out Acc</button>
          <button class="pill-btn ${mState.preset === "optim" ? "active" : ""}" data-mpreset="optim">Optim Health</button>
        </div>
        <div class="slider-wrap" title="Exponential moving average smoothing">
          <span>EMA</span>
          <input type="range" id="ema-slider" min="0" max="0.95" step="0.05" value="${mState.ema}" />
          <span id="ema-val" style="min-width:32px">${mState.ema.toFixed(2)}</span>
        </div>
        <button class="btn small ${mState.logY ? "active" : ""}" id="btn-logy">Log-Y</button>
        <button class="btn small ${mState.groupPasses ? "active" : ""}" id="btn-group-k">Group @k</button>
        <button class="btn small ${mState.showRawGhost ? "active" : ""}" id="btn-ghost">Raw ghost</button>
        <div class="pill-group">
          <button class="pill-btn ${mState.xAxis === "step" ? "active" : ""}" data-xaxis="step">step</button>
          <button class="pill-btn ${mState.xAxis === "rel_min" ? "active" : ""}" data-xaxis="rel_min">elapsed min</button>
        </div>
      </div>
    </div>

    ${diagStrip}

    ${
      metricRuns.length === 0
        ? `<div class="empty-state">
            <h3>No metric streams yet</h3>
            <p>Producers append JSON lines with <code>step</code>, <code>t</code>, and scalar keys to <code>runs/&lt;run_id&gt;/metrics.jsonl</code>.</p>
          </div>`
        : `<div class="metrics-layout">
            <aside class="metrics-sidebar">
              <div class="side-card">
                <div class="side-title">
                  <span>Runs (${chosenRuns.length}/${metricRuns.length})</span>
                  <span>
                    <button class="btn small" id="m-runs-all" style="padding:1px 6px">All</button>
                    <button class="btn small" id="m-runs-none" style="padding:1px 6px">None</button>
                  </span>
                </div>
                <div class="check-list">
                  ${metricRuns
                    .map((r, idx) => {
                      const col = runColor(idx, r.is_control);
                      const checked = ctx.selectedRuns.has(r.dir_name);
                      return `
                        <label class="check-item" title="${escHtml(r.run_id)}">
                          <input type="checkbox" class="m-run-cb" data-dir="${escHtml(r.dir_name)}" ${checked ? "checked" : ""} />
                          <span class="swatch ${r.is_control ? "dashed" : ""}" style="background:${col}"></span>
                          <span class="mono" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1">${escHtml(r.run_id)}</span>
                          ${r.status === "running" ? '<span class="live-dot pulsing" style="width:6px;height:6px"></span>' : ""}
                        </label>`;
                    })
                    .join("")}
                </div>
              </div>

              <div class="side-card">
                <div class="side-title">
                  <span>Metrics (${activeItems.length}/${chartItems.length})</span>
                  <span>
                    <button class="btn small" id="m-keys-all" style="padding:1px 6px">All</button>
                    <button class="btn small" id="m-keys-none" style="padding:1px 6px">Clear</button>
                  </span>
                </div>
                <input class="input mono" id="m-key-search" type="search" placeholder="Search keys…" value="${escHtml(mState.metricQuery)}" style="width:100%;margin-bottom:8px" />
                <div class="check-list" style="max-height:340px">
                  ${visibleItems
                    .map((item) => {
                      const checked = mState.selectedItems.has(item.id);
                      const badge =
                        item.kind === "pass"
                          ? `<span class="tag" style="font-size:9.5px;padding:0 4px">${item.members.length}k</span>`
                          : "";
                      return `
                        <label class="check-item">
                          <input type="checkbox" class="m-key-cb" data-id="${escHtml(item.id)}" ${checked ? "checked" : ""} />
                          <span class="mono" style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escHtml(item.label)}</span>
                          ${badge}
                        </label>`;
                    })
                    .join("")}
                </div>
              </div>
            </aside>

            <div>
              ${
                chosenRuns.length === 0
                  ? `<div class="empty-state"><h3>Select at least one run</h3><p>Check runs in the sidebar to plot their metric streams.</p></div>`
                  : activeItems.length === 0
                  ? `<div class="empty-state"><h3>Select metric keys to plot</h3><p>Pick scalar keys or <code>@k*</code> pass groups from the sidebar.</p></div>`
                  : `<div class="charts-grid" id="charts-grid">
                      ${activeItems.map((item) => renderChartShell(item)).join("")}
                    </div>`
              }
            </div>
          </div>`
    }
  `;

  // Wire controls
  const emaSlider = container.querySelector("#ema-slider");
  if (emaSlider) {
    emaSlider.addEventListener("input", (e) => {
      mState.ema = parseFloat(e.target.value);
      const v = container.querySelector("#ema-val");
      if (v) v.textContent = mState.ema.toFixed(2);
      mountAllPlots(container, chosenRuns, metricRuns, activeItems, ctx);
    });
  }

  const toggleBtn = (id, field, rerenderAll = false) => {
    const el = container.querySelector(id);
    if (!el) return;
    el.addEventListener("click", () => {
      mState[field] = !mState[field];
      if (field === "groupPasses") {
        mState.selectedItems.clear();
        mState.initializedSelection = false;
      }
      renderMetricsView(container, ctx);
    });
  };
  toggleBtn("#btn-logy", "logY");
  toggleBtn("#btn-group-k", "groupPasses");
  toggleBtn("#btn-ghost", "showRawGhost");

  container.querySelectorAll("[data-mpreset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      selectPreset(btn.dataset.mpreset, chartItems);
      renderMetricsView(container, ctx);
    });
  });

  container.querySelectorAll("[data-xaxis]").forEach((btn) => {
    btn.addEventListener("click", () => {
      mState.xAxis = btn.dataset.xaxis;
      renderMetricsView(container, ctx);
    });
  });

  container.querySelectorAll(".m-run-cb").forEach((cb) => {
    cb.addEventListener("change", () => ctx.toggleSelectRun(cb.dataset.dir, cb.checked));
  });

  const allRunsBtn = container.querySelector("#m-runs-all");
  if (allRunsBtn) allRunsBtn.addEventListener("click", () => metricRuns.forEach((r) => ctx.toggleSelectRun(r.dir_name, true)));
  const noneRunsBtn = container.querySelector("#m-runs-none");
  if (noneRunsBtn) noneRunsBtn.addEventListener("click", () => metricRuns.forEach((r) => ctx.toggleSelectRun(r.dir_name, false)));

  const keySearch = container.querySelector("#m-key-search");
  if (keySearch) {
    keySearch.addEventListener("input", (e) => {
      mState.metricQuery = e.target.value;
      renderMetricsView(container, ctx);
      const next = container.querySelector("#m-key-search");
      if (next) {
        next.focus();
        next.setSelectionRange(next.value.length, next.value.length);
      }
    });
  }

  container.querySelectorAll(".m-key-cb").forEach((cb) => {
    cb.addEventListener("change", () => {
      if (cb.checked) mState.selectedItems.add(cb.dataset.id);
      else mState.selectedItems.delete(cb.dataset.id);
      renderMetricsView(container, ctx);
    });
  });

  const allKeysBtn = container.querySelector("#m-keys-all");
  if (allKeysBtn) {
    allKeysBtn.addEventListener("click", () => {
      visibleItems.forEach((it) => mState.selectedItems.add(it.id));
      renderMetricsView(container, ctx);
    });
  }
  const noneKeysBtn = container.querySelector("#m-keys-none");
  if (noneKeysBtn) {
    noneKeysBtn.addEventListener("click", () => {
      mState.selectedItems.clear();
      renderMetricsView(container, ctx);
    });
  }

  container.querySelectorAll(".btn-expand-chart").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = btn.dataset.id;
      if (mState.expandedCards.has(id)) mState.expandedCards.delete(id);
      else mState.expandedCards.add(id);
      renderMetricsView(container, ctx);
    });
  });

  if (chosenRuns.length > 0 && activeItems.length > 0) {
    mountAllPlots(container, chosenRuns, metricRuns, activeItems, ctx);
  }
}

function renderChartShell(item) {
  const expanded = mState.expandedCards.has(item.id);
  const rampLegend =
    item.kind === "pass"
      ? `<div class="k-ramp-legend">
          ${item.members
            .map(
              (m, i) =>
                `<span class="k-chip"><span class="k-dot" style="background:${kColor(i, item.members.length)}"></span>k${m.k}</span>`
            )
            .join("")}
        </div>`
      : "";

  return `
    <article class="chart-card ${expanded ? "expanded" : ""}" data-chart-id="${escHtml(item.id)}">
      <div class="chart-head">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <span class="chart-title">${escHtml(item.label)}</span>
          ${rampLegend}
        </div>
        <button class="btn small btn-expand-chart" data-id="${escHtml(item.id)}" title="Toggle full width">
          ${expanded ? "⤡" : "⤢"}
        </button>
      </div>
      <div class="chart-readout" data-readout-for="${escHtml(item.id)}">
        <span class="muted">Hover to inspect · drag to zoom · double-click to reset</span>
      </div>
      <div class="chart-mount" data-mount-for="${escHtml(item.id)}"></div>
    </article>
  `;
}

function mountAllPlots(container, chosenRuns, allMetricRuns, activeItems, ctx) {
  destroyPlots();
  if (typeof window.uPlot === "undefined") return;

  const gridColor = getCssVar("--chart-grid") || "rgba(255,255,255,0.06)";
  const axisColor = getCssVar("--chart-axis") || "#7a869a";
  const runIdxMap = new Map(allMetricRuns.map((r, i) => [r.dir_name, i]));

  for (const item of activeItems) {
    const mount = container.querySelector(`[data-mount-for="${CSS.escape(item.id)}"]`);
    const readout = container.querySelector(`[data-readout-for="${CSS.escape(item.id)}"]`);
    if (!mount) continue;
    mount.innerHTML = "";

    const seriesSpecs = [];
    const xSet = new Set();

    // Gather raw (x -> y) maps per series
    const rawMaps = [];
    for (let rPos = 0; rPos < chosenRuns.length; rPos++) {
      const run = chosenRuns[rPos];
      const rows = ctx.metricsCache.get(run.dir_name) || [];
      if (rows.length === 0) continue;

      const tStart = rows.find((r) => typeof r.t === "number")?.t ?? 0;
      const getX = (row) =>
        mState.xAxis === "rel_min"
          ? typeof row.t === "number"
            ? (row.t - tStart) / 60.0
            : null
          : typeof row.step === "number"
          ? row.step
          : null;

      if (item.kind === "pass") {
        // Distinguish multiple runs via line dash pattern; color encodes pass k sequentially!
        const dashForRun = run.is_control ? [5, 4] : rPos === 0 ? null : rPos === 1 ? [8, 3] : [2, 3];
        const widthForRun = run.is_control ? 1.6 : 2;
        item.members.forEach((mem, kIdx) => {
          const pts = new Map();
          for (const row of rows) {
            const x = getX(row);
            const y = row[mem.key];
            if (x == null || typeof y !== "number" || !Number.isFinite(y)) continue;
            if (mState.logY && y <= 0) continue;
            pts.set(x, y);
            xSet.add(x);
          }
          if (pts.size > 0) {
            rawMaps.push(pts);
            seriesSpecs.push({
              label: chosenRuns.length > 1 ? `${run.run_id} · k${mem.k}` : `k${mem.k}`,
              color: kColor(kIdx, item.members.length),
              dash: dashForRun,
              width: widthForRun,
            });
          }
        });
      } else {
        const pts = new Map();
        for (const row of rows) {
          const x = getX(row);
          const y = row[item.key];
          if (x == null || typeof y !== "number" || !Number.isFinite(y)) continue;
          if (mState.logY && y <= 0) continue;
          pts.set(x, y);
          xSet.add(x);
        }
        if (pts.size > 0) {
          rawMaps.push(pts);
          seriesSpecs.push({
            label: run.run_id,
            color: runColor(runIdxMap.get(run.dir_name) ?? rPos, run.is_control),
            dash: run.is_control ? [5, 4] : null,
            width: run.is_control ? 1.8 : 2.1,
          });
        }
      }
    }

    const xs = [...xSet].sort((a, b) => a - b);
    if (xs.length === 0 || seriesSpecs.length === 0) {
      mount.innerHTML = `<div class="muted mono" style="padding:28px 0;text-align:center;font-size:12px">
        ${mState.logY ? "No strictly positive values for Log-Y scale." : "Waiting for data points…"}
      </div>`;
      continue;
    }

    const data = [xs];
    const uSeries = [{ label: mState.xAxis === "rel_min" ? "min" : "step" }];
    const primaryIndices = [];

    seriesSpecs.forEach((spec, idx) => {
      const pts = rawMaps[idx];
      const rawArr = xs.map((x) => (pts.has(x) ? pts.get(x) : null));
      const smoothed = mState.ema > 0 ? applyEma(rawArr, mState.ema) : rawArr;

      if (mState.ema > 0 && mState.showRawGhost) {
        data.push(rawArr);
        uSeries.push({
          label: `${spec.label} (raw)`,
          stroke: spec.color,
          width: 1,
          alpha: 0.24,
          spanGaps: true,
          points: { show: false },
          _ghost: true,
        });
      }

      primaryIndices.push({ dataIdx: data.length, spec });
      data.push(smoothed);
      uSeries.push({
        label: spec.label,
        stroke: spec.color,
        width: spec.width,
        dash: spec.dash || undefined,
        spanGaps: true,
        points: { show: xs.length <= 2, size: 5 },
      });
    });

    const width = Math.max(320, Math.floor(mount.clientWidth || 480));
    const height = mState.expandedCards.has(item.id) ? 340 : 235;

    const opts = {
      width,
      height,
      padding: [10, 12, 0, 4],
      scales: {
        x: { time: false },
        y: { distr: mState.logY ? 3 : 1 },
      },
      axes: [
        {
          stroke: axisColor,
          grid: { stroke: gridColor, width: 1 },
          ticks: { stroke: gridColor, width: 1 },
          font: '11px "IBM Plex Mono", monospace',
          values: (_u, vals) =>
            vals.map((v) => (mState.xAxis === "rel_min" ? `${v.toFixed(1)}m` : String(Math.round(v)))),
        },
        {
          stroke: axisColor,
          grid: { stroke: gridColor, width: 1 },
          ticks: { stroke: gridColor, width: 1 },
          font: '11px "IBM Plex Mono", monospace',
          size: 56,
          values: (_u, vals) => vals.map((v) => fmtNum(v, 3)),
        },
      ],
      cursor: { drag: { x: true, y: false } },
      series: uSeries,
      hooks: {
        setCursor: [
          (u) => {
            if (!readout) return;
            const idx = u.cursor.idx;
            if (idx == null || xs[idx] == null) {
              readout.innerHTML = `<span class="muted">Hover to inspect · drag to zoom · double-click to reset</span>`;
              return;
            }
            const xLbl = mState.xAxis === "rel_min" ? `${xs[idx].toFixed(1)} min` : `step ${xs[idx]}`;
            const parts = [`<strong style="color:var(--text)">${escHtml(xLbl)}</strong>`];
            for (const p of primaryIndices) {
              const v = data[p.dataIdx][idx];
              if (v == null) continue;
              parts.push(
                `<span style="display:inline-flex;align-items:center;gap:4px">
                  <span style="width:7px;height:7px;border-radius:50%;background:${p.spec.color};display:inline-block"></span>
                  <span>${escHtml(p.spec.label)}</span>
                  <strong style="color:var(--text)">${fmtNum(v, 4)}</strong>
                </span>`
              );
            }
            readout.innerHTML = parts.join("");
          },
        ],
      },
    };

    const plot = new window.uPlot(opts, data, mount);
    activePlots.push(plot);
  }
}
