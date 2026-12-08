// View 03: Compute-Frontier view from evals/*.json
// Plots value vs layer_calls (or passes / declared x), one line per task,
// translucent CI ribbons, and dashed grey control curves.

import { escHtml, fmtNum, fmtSigned, RUN_PALETTE } from "./utils.js";

const fState = {
  xMode: "layer_calls", // layer_calls | passes | declared
  metric: "ALL",
  selectedEvalKey: "ALL",
  layout: "overlay", // overlay | multiples
  showCi: true,
  showControls: true,
};

export function renderFrontierView(container, ctx) {
  const evalEntries = (ctx.allEvals || []).filter((e) => ctx.showDemo || !e.is_demo);

  if (evalEntries.length === 0) {
    container.innerHTML = `
      <div class="section-head">
        <div>
          <h2 class="section-title">Compute Frontier</h2>
          <p class="section-caption">Loop-depth scaling from <code>runs/*/evals/*.json</code>. Controls draw dashed in neutral slate.</p>
        </div>
      </div>
      <div class="empty-state">
        <h3>No eval sweeps found</h3>
        <p>Write structured sweep results to <code>runs/&lt;run_id&gt;/evals/loop_sweep.json</code> following <code>docs/RUN_SCHEMA.md</code>.</p>
      </div>`;
    return;
  }

  // Collect available metrics and eval sources
  const evalKeys = evalEntries.map((e) => `${e.dir_name}::${e.eval_name}`);
  const activeEntries =
    fState.selectedEvalKey === "ALL"
      ? evalEntries
      : evalEntries.filter((e) => `${e.dir_name}::${e.eval_name}` === fState.selectedEvalKey);

  const metricSet = new Set();
  for (const e of activeEntries) {
    for (const r of e.data?.rows || []) {
      if (r && r.metric) metricSet.add(String(r.metric));
    }
  }
  const metrics = [...metricSet].sort();
  if (fState.metric === "ALL" || !metricSet.has(fState.metric)) {
    fState.metric = metrics[0] || "acc";
  }

  // Normalize rows for chosen metric
  const rows = [];
  for (const e of activeEntries) {
    const declaredX = String(e.data?.x || "passes");
    for (const r of e.data?.rows || []) {
      if (!r || String(r.metric || "value") !== fState.metric) continue;
      if (typeof r.value !== "number" || !Number.isFinite(r.value)) continue;
      const xVal =
        fState.xMode === "layer_calls"
          ? r.layer_calls ?? r.passes ?? r[declaredX]
          : fState.xMode === "passes"
          ? r.passes ?? r[declaredX] ?? r.layer_calls
          : r[declaredX] ?? r.passes ?? r.layer_calls;
      if (typeof xVal !== "number" || !Number.isFinite(xVal)) continue;
      const ctrlLabel = r.control || (e.is_control ? e.control_tags.join(", ") || "control" : null);
      rows.push({
        run_id: e.run_id,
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

  const tasks = [...new Set(rows.map((r) => r.task))].sort();
  const taskColors = new Map(tasks.map((t, i) => [t, RUN_PALETTE[i % RUN_PALETTE.length]]));

  container.innerHTML = `
    <div class="section-head">
      <div>
        <h2 class="section-title">Compute Frontier</h2>
        <p class="section-caption">Metric vs test-time compute (<code>${escHtml(fState.xMode)}</code>). Shaded ribbons show 95% CIs; dashed grey curves are dead-fish controls.</p>
      </div>
      <div class="toolbar-group">
        <select class="select mono" id="f-eval-sel">
          <option value="ALL" ${fState.selectedEvalKey === "ALL" ? "selected" : ""}>All eval files (${evalEntries.length})</option>
          ${evalKeys
            .map((k) => `<option value="${escHtml(k)}" ${fState.selectedEvalKey === k ? "selected" : ""}>${escHtml(k.replace("::", " / "))}</option>`)
            .join("")}
        </select>

        <div class="pill-group">
          ${metrics
            .map(
              (m) => `<button class="pill-btn ${fState.metric === m ? "active" : ""}" data-fmetric="${escHtml(m)}">${escHtml(m)}</button>`
            )
            .join("")}
        </div>

        <div class="pill-group">
          <button class="pill-btn ${fState.xMode === "layer_calls" ? "active" : ""}" data-fx="layer_calls">layer_calls</button>
          <button class="pill-btn ${fState.xMode === "passes" ? "active" : ""}" data-fx="passes">passes</button>
        </div>

        <div class="pill-group">
          <button class="pill-btn ${fState.layout === "overlay" ? "active" : ""}" data-flayout="overlay">Overlay</button>
          <button class="pill-btn ${fState.layout === "multiples" ? "active" : ""}" data-flayout="multiples">By Task</button>
        </div>

        <button class="btn small ${fState.showCi ? "active" : ""}" id="f-ci-btn">CI bands</button>
        <button class="btn small ${fState.showControls ? "active" : ""}" id="f-ctrl-btn">Controls</button>
      </div>
    </div>

    <div class="frontier-grid ${fState.layout === "overlay" ? "overlay" : ""}" id="frontier-grid"></div>
  `;

  // Wire controls
  const evalSel = container.querySelector("#f-eval-sel");
  if (evalSel) {
    evalSel.addEventListener("change", (e) => {
      fState.selectedEvalKey = e.target.value;
      renderFrontierView(container, ctx);
    });
  }
  container.querySelectorAll("[data-fmetric]").forEach((b) =>
    b.addEventListener("click", () => { fState.metric = b.dataset.fmetric; renderFrontierView(container, ctx); })
  );
  container.querySelectorAll("[data-fx]").forEach((b) =>
    b.addEventListener("click", () => { fState.xMode = b.dataset.fx; renderFrontierView(container, ctx); })
  );
  container.querySelectorAll("[data-flayout]").forEach((b) =>
    b.addEventListener("click", () => { fState.layout = b.dataset.flayout; renderFrontierView(container, ctx); })
  );
  container.querySelector("#f-ci-btn")?.addEventListener("click", () => { fState.showCi = !fState.showCi; renderFrontierView(container, ctx); });
  container.querySelector("#f-ctrl-btn")?.addEventListener("click", () => { fState.showControls = !fState.showControls; renderFrontierView(container, ctx); });

  const grid = container.querySelector("#frontier-grid");
  if (!grid) return;

  if (fState.layout === "overlay") {
    const card = buildFrontierCard({
      title: `All Tasks · ${fState.metric} vs ${fState.xMode}`,
      rows,
      taskColors,
      xLabel: fState.xMode === "layer_calls" ? "Layer calls (12 + 12·k)" : fState.xMode,
      yLabel: fState.metric,
      tall: true,
    });
    grid.appendChild(card);
  } else {
    for (const task of tasks) {
      const taskRows = rows.filter((r) => r.task === task);
      const card = buildFrontierCard({
        title: `${task} · ${fState.metric}`,
        rows: taskRows,
        taskColors,
        xLabel: fState.xMode === "layer_calls" ? "Layer calls" : fState.xMode,
        yLabel: fState.metric,
        tall: false,
      });
      grid.appendChild(card);
    }
  }
}

function buildFrontierCard({ title, rows, taskColors, xLabel, yLabel, tall }) {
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
  // Draw controls underneath treatments so treatments stay vivid
  seriesList.sort((a, b) => (a.is_control === b.is_control ? a.task.localeCompare(b.task) : a.is_control ? -1 : 1));

  // Compute domain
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
  if (xMin === xMax) { xMin -= 1; xMax += 1; }
  let yMin = Math.min(...ys);
  let yMax = Math.max(...ys);
  const yPad = (yMax - yMin || 0.1) * 0.12;
  yMin = Math.max(0, yMin - yPad);
  yMax = yMax + yPad;

  const W = tall ? 960 : 540;
  const H = tall ? 370 : 275;
  const pad = { top: 18, right: 24, bottom: 42, left: 56 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const sx = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
  const sy = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

  // Unique x ticks from actual sweep x values
  const uniqueX = [...new Set(xs)].sort((a, b) => a - b);
  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + (i / 4) * (yMax - yMin));

  const gridSvg = [
    ...yTicks.map((yv) => {
      const yy = sy(yv).toFixed(1);
      return `<line x1="${pad.left}" x2="${W - pad.right}" y1="${yy}" y2="${yy}" stroke="var(--chart-grid)" stroke-width="1"/>
        <text x="${pad.left - 8}" y="${yy}" dy="0.35em" text-anchor="end" fill="var(--chart-axis)" font-family="IBM Plex Mono, monospace" font-size="11">${fmtNum(yv, 3)}</text>`;
    }),
    ...uniqueX.map((xv) => {
      const xx = sx(xv).toFixed(1);
      return `<line x1="${xx}" x2="${xx}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--chart-grid)" stroke-width="1"/>
        <text x="${xx}" y="${H - pad.bottom + 16}" text-anchor="middle" fill="var(--chart-axis)" font-family="IBM Plex Mono, monospace" font-size="11">${xv}</text>`;
    }),
  ].join("");

  // Optional chance baselines (only drawn when a single unique chance exists on this card, e.g. By Task)
  const chanceVals = [...new Set(allPts.map((p) => p.chance).filter((v) => typeof v === "number"))];
  const chanceSvg =
    chanceVals.length === 1 && chanceVals[0] >= yMin && chanceVals[0] <= yMax
      ? `<line x1="${pad.left}" x2="${W - pad.right}" y1="${sy(chanceVals[0]).toFixed(1)}" y2="${sy(chanceVals[0]).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="2 4" stroke-width="1.2"/>
         <text x="${W - pad.right - 4}" y="${(sy(chanceVals[0]) - 4).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-family="IBM Plex Mono, monospace" font-size="10">chance ${fmtNum(chanceVals[0], 2)}</text>`
      : "";

  // Build CI polygons + polylines + point markers
  const bandsSvg = [];
  const linesSvg = [];
  const dotsSvg = [];

  for (const s of seriesList) {
    const pts = s.points;
    if (fState.showCi) {
      const ciPts = pts.filter((p) => p.ci_lo != null && p.ci_hi != null);
      if (ciPts.length >= 2) {
        const top = ciPts.map((p) => `${sx(p.x).toFixed(1)},${sy(p.ci_hi).toFixed(1)}`);
        const bot = [...ciPts].reverse().map((p) => `${sx(p.x).toFixed(1)},${sy(p.ci_lo).toFixed(1)}`);
        bandsSvg.push(
          `<polygon points="${[...top, ...bot].join(" ")}" fill="${s.color}" fill-opacity="${s.is_control ? 0.1 : 0.16}" stroke="none"/>`
        );
      }
      // Subtle vertical CI whiskers
      for (const p of ciPts) {
        const xx = sx(p.x).toFixed(1);
        bandsSvg.push(
          `<line x1="${xx}" x2="${xx}" y1="${sy(p.ci_lo).toFixed(1)}" y2="${sy(p.ci_hi).toFixed(1)}" stroke="${s.color}" stroke-opacity="${s.is_control ? 0.35 : 0.55}" stroke-width="1.2"/>`
        );
      }
    }

    const pathD = pts
      .map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.x).toFixed(1)},${sy(p.value).toFixed(1)}`)
      .join(" ");
    linesSvg.push(
      `<path d="${pathD}" fill="none" stroke="${s.color}" stroke-width="${s.is_control ? 1.8 : 2.4}" ${
        s.is_control ? 'stroke-dasharray="6 4"' : ""
      } stroke-linejoin="round" stroke-linecap="round"/>`
    );

    pts.forEach((p, idx) => {
      dotsSvg.push(
        `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.value).toFixed(1)}" r="${s.is_control ? 3.2 : 4.2}"
          fill="${s.is_control ? "var(--surface)" : s.color}" stroke="${s.color}" stroke-width="1.8"
          class="frontier-pt" data-skey="${escHtml(s.key)}" data-pidx="${idx}"/>`
      );
    });
  }

  const legendItems = seriesList
    .map((s) => {
      const lbl = s.is_control ? `${s.task} [ctrl: ${s.control}]` : s.task;
      return `<span class="legend-item" style="color:${s.color}">
        <span class="legend-line ${s.is_control ? "dashed" : ""}"></span>
        <span style="color:var(--text-2)">${escHtml(lbl)}</span>
      </span>`;
    })
    .join("");

  card.innerHTML = `
    <div class="chart-head">
      <span class="chart-title">${escHtml(title)}</span>
      <span class="muted mono" style="font-size:11px">n=${allPts[0]?.n ?? "—"} · 95% CI</span>
    </div>
    <div class="frontier-svg-wrap">
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block" role="img" aria-label="${escHtml(title)}">
        ${gridSvg}
        ${chanceSvg}
        <line x1="${pad.left}" x2="${W - pad.right}" y1="${H - pad.bottom}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1"/>
        <line x1="${pad.left}" x2="${pad.left}" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--border-strong)" stroke-width="1"/>
        <text x="${pad.left + plotW / 2}" y="${H - 6}" text-anchor="middle" fill="var(--text-2)" font-family="IBM Plex Mono, monospace" font-size="11">${escHtml(xLabel)}</text>
        <text transform="translate(15 ${pad.top + plotH / 2}) rotate(-90)" text-anchor="middle" fill="var(--text-2)" font-family="IBM Plex Mono, monospace" font-size="11">${escHtml(yLabel)}</text>
        ${bandsSvg.join("")}
        ${linesSvg.join("")}
        <line class="f-crosshair" x1="0" x2="0" y1="${pad.top}" y2="${H - pad.bottom}" stroke="var(--accent)" stroke-dasharray="3 3" stroke-width="1" style="display:none"/>
        ${dotsSvg.join("")}
      </svg>
      <div class="frontier-tooltip"></div>
    </div>
    <div class="frontier-legend">${legendItems}</div>
  `;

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
    // Snap to closest uniqueX
    let bestX = uniqueX[0];
    let bestDist = Infinity;
    for (const xv of uniqueX) {
      const d = Math.abs(sx(xv) - mx);
      if (d < bestDist) { bestDist = d; bestX = xv; }
    }
    const cx = sx(bestX);
    crosshair.setAttribute("x1", cx.toFixed(1));
    crosshair.setAttribute("x2", cx.toFixed(1));
    crosshair.style.display = "block";

    const atX = allPts.filter((p) => p.x === bestX);
    const samplePt = atX[0];
    const headerBits = [`<strong>${escHtml(fState.xMode)} = ${bestX}</strong>`];
    if (samplePt?.passes != null && fState.xMode !== "passes") headerBits.push(`passes=${samplePt.passes}`);
    if (samplePt?.layer_calls != null && fState.xMode !== "layer_calls") headerBits.push(`calls=${samplePt.layer_calls}`);

    // Pair treatment vs control per task at this x
    const byTask = new Map();
    for (const p of atX) {
      if (!byTask.has(p.task)) byTask.set(p.task, { treat: null, ctrl: null });
      if (p.is_control) byTask.get(p.task).ctrl = p;
      else byTask.get(p.task).treat = p;
    }

    const lines = [...byTask.entries()].map(([task, pair]) => {
      const col = taskColors.get(task) || "#60a9dc";
      const tStr = pair.treat
        ? `<strong>${fmtNum(pair.treat.value, 3)}</strong>` +
          (pair.treat.ci_lo != null ? ` <span class="muted">[${fmtNum(pair.treat.ci_lo, 3)}, ${fmtNum(pair.treat.ci_hi, 3)}]</span>` : "")
        : "—";
      let cStr = "";
      if (pair.ctrl) {
        const gap = pair.treat ? pair.treat.value - pair.ctrl.value : null;
        const overlap =
          pair.treat && pair.treat.ci_lo != null && pair.ctrl.ci_lo != null
            ? pair.treat.ci_lo <= pair.ctrl.ci_hi && pair.ctrl.ci_lo <= pair.treat.ci_hi
            : false;
        cStr = `<div style="padding-left:12px;color:var(--muted)">ctrl (${escHtml(pair.ctrl.control)}): ${fmtNum(pair.ctrl.value, 3)}${
          gap != null
            ? ` · <span style="color:${overlap ? "var(--red)" : "var(--green)"}">Δ ${fmtSigned(gap, 3)}${overlap ? " (CI overlap)" : ""}</span>`
            : ""
        }</div>`;
      }
      return `<div style="margin-top:5px">
        <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:${col};margin-right:5px"></span>
        <span>${escHtml(task)}:</span> ${tStr}
        ${cStr}
      </div>`;
    });

    tip.innerHTML = `<div style="border-bottom:1px solid var(--border);padding-bottom:4px;margin-bottom:4px">${headerBits.join(" · ")}</div>${lines.join("")}`;
    tip.style.display = "block";
    const px = ev.clientX - rect.left;
    const py = ev.clientY - rect.top;
    const placeLeft = px > rect.width * 0.62;
    tip.style.left = placeLeft ? `${Math.max(8, px - tip.offsetWidth - 14)}px` : `${Math.min(rect.width - tip.offsetWidth - 8, px + 14)}px`;
    tip.style.top = `${Math.max(8, Math.min(rect.height - tip.offsetHeight - 8, py - 10))}px`;
  });

  svg.addEventListener("mouseleave", () => {
    tip.style.display = "none";
    crosshair.style.display = "none";
  });

  return card;
}
