// View 04: Probe Heatmaps (logit lens across passes, inter-pass KL, expert load per pass)
// High-DPI Canvas heatmap with scientific colormaps, colorbar, and hover readout.

import { escHtml, fmtNum } from "./utils.js";

const COLORMAPS = {
  viridis: [
    [68, 1, 84],
    [72, 40, 120],
    [62, 74, 137],
    [49, 104, 142],
    [38, 130, 142],
    [31, 158, 137],
    [53, 183, 121],
    [109, 205, 89],
    [180, 222, 44],
    [253, 231, 37],
  ],
  magma: [
    [10, 8, 28],
    [36, 17, 74],
    [81, 18, 124],
    [130, 37, 129],
    [182, 54, 121],
    [227, 89, 102],
    [251, 136, 97],
    [254, 188, 129],
    [252, 244, 182],
  ],
  cividis: [
    [0, 32, 77],
    [35, 62, 108],
    [77, 90, 118],
    [117, 118, 118],
    [159, 148, 111],
    [204, 181, 95],
    [253, 231, 56],
  ],
  rdbu: [
    [45, 95, 165],
    [104, 158, 204],
    [186, 214, 232],
    [238, 238, 238],
    [244, 188, 158],
    [219, 112, 88],
    [176, 42, 48],
  ],
};

function sampleCmap(name, t) {
  const stops = COLORMAPS[name] || COLORMAPS.viridis;
  const clamped = Math.max(0, Math.min(1, t));
  const pos = clamped * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(pos));
  const f = pos - i;
  const a = stops[i];
  const b = stops[i + 1];
  const r = Math.round(a[0] + (b[0] - a[0]) * f);
  const g = Math.round(a[1] + (b[1] - a[1]) * f);
  const bl = Math.round(a[2] + (b[2] - a[2]) * f);
  return [r, g, bl];
}

const pState = {
  selectedKey: null, // "<dir_name>::<probe_name>"
  cmap: "viridis",
  transpose: false,
  showValues: true,
  rowNorm: false,
};

export function focusProbeKey(dirName, probeName = null) {
  pState.selectedKey = probeName ? `${dirName}::${probeName}` : `${dirName}::`;
}

export async function renderProbesView(container, ctx) {
  const probeItems = [];
  for (const r of ctx.visibleRuns) {
    for (const pname of r.probe_names || []) {
      probeItems.push({
        key: `${r.dir_name}::${pname}`,
        dirName: r.dir_name,
        runId: r.run_id,
        experiment: r.experiment,
        probeName: pname,
      });
    }
  }

  if (probeItems.length === 0) {
    container.innerHTML = `
      <div class="section-head">
        <div>
          <h2 class="section-title">Mechanistic Probes</h2>
          <p class="section-caption">Heatmaps from <code>runs/*/probes/*.json</code> (logit lens, inter-pass KL, MoE expert routing).</p>
        </div>
      </div>
      <div class="empty-state">
        <h3>No probe matrices found</h3>
        <p>Write heatmaps with <code>RunWriter.probe(Probe(...))</code> to <code>runs/&lt;run_id&gt;/probes/&lt;name&gt;.json</code>.</p>
      </div>`;
    return;
  }

  // Resolve selection
  if (pState.selectedKey && pState.selectedKey.endsWith("::")) {
    const dir = pState.selectedKey.slice(0, -2);
    const match = probeItems.find((p) => p.dirName === dir);
    pState.selectedKey = match ? match.key : probeItems[0].key;
  }
  if (!pState.selectedKey || !probeItems.some((p) => p.key === pState.selectedKey)) {
    pState.selectedKey = probeItems[0].key;
  }
  const active = probeItems.find((p) => p.key === pState.selectedKey) || probeItems[0];

  // Ensure probe payload loaded
  const probeData = await ctx.ensureProbe(active.dirName, active.probeName);

  container.innerHTML = `
    <div class="section-head">
      <div>
        <h2 class="section-title">Mechanistic Probes</h2>
        <p class="section-caption">2D tensor inspection across looped layers, passes, and experts. Hover any cell for exact readout &amp; marginals.</p>
      </div>
      <div class="toolbar-group">
        <select class="select mono" id="p-cmap">
          <option value="viridis" ${pState.cmap === "viridis" ? "selected" : ""}>Viridis</option>
          <option value="magma" ${pState.cmap === "magma" ? "selected" : ""}>Magma</option>
          <option value="cividis" ${pState.cmap === "cividis" ? "selected" : ""}>Cividis</option>
          <option value="rdbu" ${pState.cmap === "rdbu" ? "selected" : ""}>RdBu (diverging)</option>
        </select>
        <button class="btn small ${pState.transpose ? "active" : ""}" id="p-transpose">Transpose X↔Y</button>
        <button class="btn small ${pState.showValues ? "active" : ""}" id="p-values">Cell numbers</button>
        <button class="btn small ${pState.rowNorm ? "active" : ""}" id="p-rownorm">Row z-norm</button>
      </div>
    </div>

    <div class="probe-layout">
      <aside class="side-card">
        <div class="side-title"><span>Available Probes (${probeItems.length})</span></div>
        ${probeItems
          .map(
            (p) => `
            <button class="probe-list-btn ${p.key === active.key ? "active" : ""}" data-pkey="${escHtml(p.key)}">
              <div class="probe-list-name">${escHtml(p.probeName)}</div>
              <div class="probe-list-run">${escHtml(p.experiment)} · ${escHtml(p.runId)}</div>
            </button>`
          )
          .join("")}
      </aside>

      <div class="panel heatmap-stage">
        <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px">
          <div>
            <strong class="mono" style="font-size:14px">${escHtml(probeData?.name || active.probeName)}</strong>
            <span class="muted mono" style="font-size:11.5px;margin-left:8px">${escHtml(probeData?.value_label || "")}</span>
          </div>
          <span class="muted mono" style="font-size:11px">${escHtml(active.runId)}</span>
        </div>

        <div class="heatmap-readout-bar" id="hm-readout">
          <span class="muted">Hover over a cell to inspect exact value and row/column averages.</span>
          <span class="mono muted" id="hm-range"></span>
        </div>

        <div class="heatmap-canvas-wrap" id="hm-wrap"></div>
      </div>
    </div>
  `;

  // Wire controls
  container.querySelector("#p-cmap")?.addEventListener("change", (e) => {
    pState.cmap = e.target.value;
    renderProbesView(container, ctx);
  });
  container.querySelector("#p-transpose")?.addEventListener("click", () => {
    pState.transpose = !pState.transpose;
    renderProbesView(container, ctx);
  });
  container.querySelector("#p-values")?.addEventListener("click", () => {
    pState.showValues = !pState.showValues;
    renderProbesView(container, ctx);
  });
  container.querySelector("#p-rownorm")?.addEventListener("click", () => {
    pState.rowNorm = !pState.rowNorm;
    renderProbesView(container, ctx);
  });
  container.querySelectorAll(".probe-list-btn").forEach((b) => {
    b.addEventListener("click", () => {
      pState.selectedKey = b.dataset.pkey;
      renderProbesView(container, ctx);
    });
  });

  if (probeData) {
    mountHeatmap(container.querySelector("#hm-wrap"), container.querySelector("#hm-readout"), container.querySelector("#hm-range"), probeData);
  }
}

function mountHeatmap(wrap, readoutEl, rangeEl, probe) {
  if (!wrap || !Array.isArray(probe.z) || probe.z.length === 0) {
    if (wrap) wrap.innerHTML = `<div class="muted mono" style="padding:24px;text-align:center">Empty probe matrix.</div>`;
    return;
  }

  let xLabels = (probe.x || []).map(String);
  let yLabels = (probe.y || []).map(String);
  let xTitle = String(probe.x_label || "x");
  let yTitle = String(probe.y_label || "y");
  let rawZ = probe.z;

  // Auto-align if z dimensions are transposed relative to (y, x)
  if (rawZ.length === xLabels.length && (rawZ[0]?.length ?? 0) === yLabels.length && xLabels.length !== yLabels.length) {
    rawZ = yLabels.map((_, r) => xLabels.map((__, c) => rawZ[c]?.[r] ?? null));
  }

  if (pState.transpose) {
    const nRows = rawZ[0]?.length ?? 0;
    const nCols = rawZ.length;
    rawZ = Array.from({ length: nRows }, (_, r) => Array.from({ length: nCols }, (__, c) => rawZ[c]?.[r] ?? null));
    [xLabels, yLabels] = [yLabels, xLabels];
    [xTitle, yTitle] = [yTitle, xTitle];
  }

  const nRows = rawZ.length;
  const nCols = rawZ[0]?.length ?? 0;
  if (xLabels.length < nCols) xLabels = Array.from({ length: nCols }, (_, i) => xLabels[i] ?? String(i));
  if (yLabels.length < nRows) yLabels = Array.from({ length: nRows }, (_, i) => yLabels[i] ?? String(i));

  // Optional row normalization for color mapping (keep raw values for hover readout!)
  let colorZ = rawZ;
  if (pState.rowNorm) {
    colorZ = rawZ.map((row) => {
      const nums = row.filter((v) => typeof v === "number" && Number.isFinite(v));
      if (!nums.length) return row;
      const mn = Math.min(...nums);
      const mx = Math.max(...nums);
      const span = mx - mn || 1;
      return row.map((v) => (typeof v === "number" && Number.isFinite(v) ? (v - mn) / span : null));
    });
  }

  const flatColor = colorZ.flat().filter((v) => typeof v === "number" && Number.isFinite(v));
  const flatRaw = rawZ.flat().filter((v) => typeof v === "number" && Number.isFinite(v));
  const cMin = flatColor.length ? Math.min(...flatColor) : 0;
  const cMax = flatColor.length ? Math.max(...flatColor) : 1;
  const rMin = flatRaw.length ? Math.min(...flatRaw) : 0;
  const rMax = flatRaw.length ? Math.max(...flatRaw) : 1;
  const cSpan = cMax - cMin || 1;

  if (rangeEl) {
    rangeEl.textContent = `range [${fmtNum(rMin, 3)}, ${fmtNum(rMax, 3)}] · ${nRows}×${nCols}`;
  }

  // Row and column means for marginal readout
  const rowMeans = rawZ.map((row) => {
    const ns = row.filter((v) => typeof v === "number" && Number.isFinite(v));
    return ns.length ? ns.reduce((a, b) => a + b, 0) / ns.length : null;
  });
  const colMeans = Array.from({ length: nCols }, (_, c) => {
    const ns = rawZ.map((r) => r[c]).filter((v) => typeof v === "number" && Number.isFinite(v));
    return ns.length ? ns.reduce((a, b) => a + b, 0) / ns.length : null;
  });

  // Geometry
  const availW = Math.max(480, (wrap.clientWidth || 760) - 8);
  const padLeft = 86;
  const padTop = 26;
  const padRight = 84; // colorbar
  const padBottom = 64;
  const cellW = Math.max(26, Math.min(58, Math.floor((availW - padLeft - padRight) / Math.max(1, nCols))));
  const cellH = Math.max(28, Math.min(52, Math.floor(380 / Math.max(1, nRows))));
  const gridW = cellW * nCols;
  const gridH = cellH * nRows;
  const totalW = padLeft + gridW + padRight;
  const totalH = padTop + gridH + padBottom;

  const dpr = window.devicePixelRatio || 1;
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(totalW * dpr);
  canvas.height = Math.round(totalH * dpr);
  canvas.style.width = `${totalW}px`;
  canvas.style.height = `${totalH}px`;
  canvas.style.display = "block";
  canvas.style.cursor = "crosshair";

  wrap.innerHTML = "";
  wrap.appendChild(canvas);

  const cssAxis = getComputedStyle(document.documentElement).getPropertyValue("--chart-axis").trim() || "#8b95a5";
  const cssBorder = getComputedStyle(document.documentElement).getPropertyValue("--border").trim() || "#252e3c";
  const cssText = getComputedStyle(document.documentElement).getPropertyValue("--text").trim() || "#e6ebf2";
  const cssAccent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#dfa04e";

  function draw(hoverR = -1, hoverC = -1) {
    const g = canvas.getContext("2d");
    if (!g) return;
    g.save();
    g.scale(dpr, dpr);
    g.clearRect(0, 0, totalW, totalH);

    // Draw cells
    for (let r = 0; r < nRows; r++) {
      for (let c = 0; c < nCols; c++) {
        const x = padLeft + c * cellW;
        const y = padTop + r * cellH;
        const cv = colorZ[r][c];
        const rv = rawZ[r][c];
        if (typeof cv === "number" && Number.isFinite(cv)) {
          const t = (cv - cMin) / cSpan;
          const [cr, cg, cb] = sampleCmap(pState.cmap, t);
          g.fillStyle = `rgb(${cr},${cg},${cb})`;
          g.fillRect(x, y, cellW, cellH);

          if (pState.showValues && cellW >= 30 && cellH >= 24 && typeof rv === "number") {
            const lum = 0.299 * cr + 0.587 * cg + 0.114 * cb;
            g.fillStyle = lum > 142 ? "#11151b" : "#f4f6fa";
            g.font = '10.5px "IBM Plex Mono", monospace';
            g.textAlign = "center";
            g.textBaseline = "middle";
            g.fillText(fmtNum(rv, 2), x + cellW / 2, y + cellH / 2);
          }
        } else {
          g.fillStyle = cssBorder;
          g.fillRect(x, y, cellW, cellH);
        }
        g.strokeStyle = "rgba(0,0,0,0.16)";
        g.lineWidth = 0.6;
        g.strokeRect(x + 0.3, y + 0.3, cellW - 0.6, cellH - 0.6);
      }
    }

    // Hover outline
    if (hoverR >= 0 && hoverC >= 0) {
      g.strokeStyle = cssAccent;
      g.lineWidth = 2.2;
      g.strokeRect(padLeft + hoverC * cellW + 1, padTop + hoverR * cellH + 1, cellW - 2, cellH - 2);
    }

    // Y tick labels
    g.fillStyle = cssAxis;
    g.font = '11px "IBM Plex Mono", monospace';
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (let r = 0; r < nRows; r++) {
      g.fillStyle = r === hoverR ? cssText : cssAxis;
      g.fillText(yLabels[r].slice(0, 10), padLeft - 8, padTop + r * cellH + cellH / 2);
    }

    // X tick labels
    g.textBaseline = "top";
    const rotateX = cellW < 38 || xLabels.some((s) => s.length > 5);
    for (let c = 0; c < nCols; c++) {
      const cx = padLeft + c * cellW + cellW / 2;
      const cy = padTop + gridH + 7;
      g.save();
      g.fillStyle = c === hoverC ? cssText : cssAxis;
      if (rotateX) {
        g.translate(cx, cy);
        g.rotate(-Math.PI / 4);
        g.textAlign = "right";
        g.fillText(xLabels[c].slice(0, 10), 0, 0);
      } else {
        g.textAlign = "center";
        g.fillText(xLabels[c].slice(0, 10), cx, cy);
      }
      g.restore();
    }

    // Axis titles
    g.fillStyle = cssAxis;
    g.font = '11px "IBM Plex Sans", sans-serif';
    g.textAlign = "center";
    g.textBaseline = "bottom";
    g.fillText(xTitle, padLeft + gridW / 2, totalH - 4);

    g.save();
    g.translate(14, padTop + gridH / 2);
    g.rotate(-Math.PI / 2);
    g.textAlign = "center";
    g.textBaseline = "top";
    g.fillText(yTitle, 0, 0);
    g.restore();

    // Colorbar
    const cbX = padLeft + gridW + 18;
    const cbW = 14;
    for (let py = 0; py < gridH; py++) {
      const t = 1 - py / Math.max(1, gridH - 1);
      const [cr, cg, cb] = sampleCmap(pState.cmap, t);
      g.fillStyle = `rgb(${cr},${cg},${cb})`;
      g.fillRect(cbX, padTop + py, cbW, 1.5);
    }
    g.strokeStyle = cssBorder;
    g.lineWidth = 1;
    g.strokeRect(cbX, padTop, cbW, gridH);

    g.fillStyle = cssAxis;
    g.font = '10.5px "IBM Plex Mono", monospace';
    g.textAlign = "left";
    g.textBaseline = "middle";
    const ticks = [
      { frac: 0, val: pState.rowNorm ? 1 : rMax },
      { frac: 0.5, val: pState.rowNorm ? 0.5 : (rMin + rMax) / 2 },
      { frac: 1, val: pState.rowNorm ? 0 : rMin },
    ];
    for (const tk of ticks) {
      g.fillText(fmtNum(tk.val, 2), cbX + cbW + 6, padTop + tk.frac * gridH);
    }

    g.restore();
  }

  draw();

  canvas.addEventListener("mousemove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    const c = Math.floor((mx - padLeft) / cellW);
    const r = Math.floor((my - padTop) / cellH);
    if (r >= 0 && r < nRows && c >= 0 && c < nCols) {
      draw(r, c);
      const val = rawZ[r][c];
      const rm = rowMeans[r];
      const cm = colMeans[c];
      if (readoutEl) {
        readoutEl.innerHTML = `
          <span>
            <span class="muted">${escHtml(yTitle)}=</span><strong>${escHtml(yLabels[r])}</strong>
            <span class="muted" style="margin-left:10px">${escHtml(xTitle)}=</span><strong>${escHtml(xLabels[c])}</strong>
            <span class="muted" style="margin-left:12px">value=</span><strong style="color:var(--accent)">${typeof val === "number" ? fmtNum(val, 4) : "null"}</strong>
          </span>
          <span class="muted">row μ=${fmtNum(rm, 3)} · col μ=${fmtNum(cm, 3)}</span>
        `;
      }
    } else {
      draw(-1, -1);
    }
  });

  canvas.addEventListener("mouseleave", () => {
    draw(-1, -1);
  });
}
