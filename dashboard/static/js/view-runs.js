// View 01: Runs Table + KPI strip + expandable config/notes inspector.

import { escHtml, expLabel, expSummary, fmtDuration, fmtNum, fmtUsd } from "./utils.js";

const filterState = {
  query: "",
  experiment: "ALL",
  status: "ALL",
  kind: "ALL",
  role: "ALL", // ALL | treatment | control
  expanded: new Set(),
};

export function renderRunsView(container, ctx) {
  const { visibleRuns, selectedRuns, budgetUsd, deadfish } = ctx;

  const experiments = ["ALL", ...new Set(visibleRuns.map((r) => r.experiment))].sort((a, b) =>
    a === "ALL" ? -1 : b === "ALL" ? 1 : a.localeCompare(b)
  );

  const filtered = visibleRuns.filter((r) => {
    if (filterState.experiment !== "ALL" && r.experiment !== filterState.experiment) return false;
    if (filterState.status !== "ALL" && r.status !== filterState.status) return false;
    if (filterState.kind !== "ALL" && r.kind !== filterState.kind) return false;
    if (filterState.role === "control" && !r.is_control) return false;
    if (filterState.role === "treatment" && r.is_control) return false;
    if (filterState.query) {
      const q = filterState.query.toLowerCase();
      const hay = `${r.run_id} ${r.host} ${r.notes} ${r.tags.join(" ")} ${r.experiment} ${expLabel(r.experiment)}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const totalUsd = visibleRuns.reduce((acc, r) => acc + (r.usd || 0), 0);
  const totalGpuH = visibleRuns.reduce((acc, r) => acc + (r.gpu_hours || 0), 0);
  const nRunning = visibleRuns.filter((r) => r.status === "running").length;
  const nFailed = visibleRuns.filter((r) => r.status === "failed").length;
  const nControls = visibleRuns.filter((r) => r.is_control).length;
  const pctBudget = budgetUsd > 0 ? (100 * totalUsd) / budgetUsd : 0;

  let overlapCount = 0;
  for (const exp of deadfish?.experiments || []) {
    for (const c of exp.checks || []) {
      if (!ctx.showDemo && c.is_demo) continue;
      if (c.verdict === "overlap") overlapCount++;
    }
  }

  container.innerHTML = `
    <div class="section-head">
      <div>
        <h2 class="section-title">Experiment Runs</h2>
        <p class="section-caption">Live registry from <code>runs/*/meta.json</code>. Controls carry hatched <code>control:*</code> badges; select runs to overlay in Metrics.</p>
      </div>
      <div class="toolbar-group">
        <button class="btn primary" id="btn-compare-selected" ${selectedRuns.size === 0 ? "disabled" : ""}>
          Compare ${selectedRuns.size} in Metrics →
        </button>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi">
        <div class="kpi-label">Active / Total Runs</div>
        <div class="kpi-value">${nRunning} <span class="muted" style="font-size:15px">/ ${visibleRuns.length}</span></div>
        <div class="kpi-sub">${nControls} dead-fish controls · ${nFailed} failed</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Compute Used</div>
        <div class="kpi-value">${totalGpuH.toFixed(2)} <span class="muted" style="font-size:14px">GPU·h</span></div>
        <div class="kpi-sub">Across ${new Set(visibleRuns.map((r) => r.host)).size} host(s)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Budget Burn</div>
        <div class="kpi-value" style="color:${pctBudget > 100 ? "var(--red)" : pctBudget > 80 ? "var(--amber)" : "var(--text)"}">
          ${fmtUsd(totalUsd)} <span class="muted" style="font-size:14px">/ ${fmtUsd(budgetUsd)}</span>
        </div>
        <div class="kpi-sub">${pctBudget.toFixed(1)}% of configured cap</div>
      </div>
      <div class="kpi" style="cursor:pointer" id="kpi-deadfish">
        <div class="kpi-label">Dead-Fish CI Overlaps</div>
        <div class="kpi-value" style="color:${overlapCount > 0 ? "var(--red)" : "var(--green)"}">${overlapCount}</div>
        <div class="kpi-sub">${overlapCount > 0 ? "Treatment CI overlaps control — inspect" : "All checked treatments clear control"}</div>
      </div>
    </div>

    <div class="toolbar">
      <div class="toolbar-group">
        <input class="input mono" id="runs-search" type="search" placeholder="Filter run_id, host, tag, notes…" value="${escHtml(filterState.query)}" style="width:240px" />
        <div class="pill-group" id="exp-pills">
          ${experiments
            .map(
              (e) =>
                `<button class="pill-btn ${filterState.experiment === e ? "active" : ""}" data-exp="${escHtml(e)}" title="${escHtml(expSummary(e) || "All experiments")}">${escHtml(expLabel(e))}</button>`
            )
            .join("")}
        </div>
      </div>
      <div class="toolbar-group">
        <select class="select" id="runs-status-sel">
          <option value="ALL" ${filterState.status === "ALL" ? "selected" : ""}>Status: All</option>
          <option value="running" ${filterState.status === "running" ? "selected" : ""}>Running</option>
          <option value="done" ${filterState.status === "done" ? "selected" : ""}>Done</option>
          <option value="failed" ${filterState.status === "failed" ? "selected" : ""}>Failed</option>
        </select>
        <select class="select" id="runs-kind-sel">
          <option value="ALL" ${filterState.kind === "ALL" ? "selected" : ""}>Kind: All</option>
          <option value="train" ${filterState.kind === "train" ? "selected" : ""}>train</option>
          <option value="eval" ${filterState.kind === "eval" ? "selected" : ""}>eval</option>
          <option value="probe" ${filterState.kind === "probe" ? "selected" : ""}>probe</option>
        </select>
        <select class="select" id="runs-role-sel">
          <option value="ALL" ${filterState.role === "ALL" ? "selected" : ""}>Role: All</option>
          <option value="treatment" ${filterState.role === "treatment" ? "selected" : ""}>Treatment only</option>
          <option value="control" ${filterState.role === "control" ? "selected" : ""}>Controls only</option>
        </select>
      </div>
    </div>

    ${
      filterState.experiment !== "ALL" && expSummary(filterState.experiment)
        ? `<div class="frontier-kpi" style="margin-bottom:12px">
            <span class="frontier-kpi-label">${escHtml(expLabel(filterState.experiment))}</span>
            <span class="frontier-kpi-sub">${escHtml(expSummary(filterState.experiment))}</span>
          </div>`
        : ""
    }

    ${
      filtered.length === 0
        ? `<div class="empty-state">
            <h3>No runs match these filters</h3>
            <p>Start a producer writing into <code>runs/&lt;run_id&gt;/meta.json</code>, toggle <code>_demo</code> in the header, or clear active filters.</p>
          </div>`
        : `<div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th style="width:32px"><input type="checkbox" id="runs-select-all" title="Toggle all visible metrics runs" /></th>
                  <th>Status</th>
                  <th>Exp</th>
                  <th>Run</th>
                  <th>Tags</th>
                  <th>Host</th>
                  <th class="num">Step</th>
                  <th class="num">Elapsed</th>
                  <th class="num">GPU·h</th>
                  <th class="num">Cost</th>
                  <th>Artifacts</th>
                </tr>
              </thead>
              <tbody>
                ${filtered.map((r) => renderRunRow(r, selectedRuns.has(r.dir_name), filterState.expanded.has(r.dir_name))).join("")}
              </tbody>
            </table>
          </div>`
    }
  `;

  // Wire events
  const searchEl = container.querySelector("#runs-search");
  if (searchEl) {
    searchEl.addEventListener("input", (e) => {
      filterState.query = e.target.value;
      renderRunsView(container, ctx);
      const next = container.querySelector("#runs-search");
      if (next) {
        next.focus();
        next.setSelectionRange(next.value.length, next.value.length);
      }
    });
  }

  container.querySelectorAll("#exp-pills .pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      filterState.experiment = btn.dataset.exp;
      renderRunsView(container, ctx);
    });
  });

  const bindSelect = (id, key) => {
    const el = container.querySelector(id);
    if (el) el.addEventListener("change", (e) => { filterState[key] = e.target.value; renderRunsView(container, ctx); });
  };
  bindSelect("#runs-status-sel", "status");
  bindSelect("#runs-kind-sel", "kind");
  bindSelect("#runs-role-sel", "role");

  const kpiDf = container.querySelector("#kpi-deadfish");
  if (kpiDf) kpiDf.addEventListener("click", () => ctx.switchTab("deadfish"));

  const cmpBtn = container.querySelector("#btn-compare-selected");
  if (cmpBtn) cmpBtn.addEventListener("click", () => ctx.switchTab("metrics"));

  const selAll = container.querySelector("#runs-select-all");
  if (selAll) {
    const metricRuns = filtered.filter((r) => r.has_metrics);
    selAll.checked = metricRuns.length > 0 && metricRuns.every((r) => selectedRuns.has(r.dir_name));
    selAll.addEventListener("change", () => {
      if (selAll.checked) {
        metricRuns.forEach((r) => ctx.toggleSelectRun(r.dir_name, true));
      } else {
        metricRuns.forEach((r) => ctx.toggleSelectRun(r.dir_name, false));
      }
    });
  }

  container.querySelectorAll(".run-select-cb").forEach((cb) => {
    cb.addEventListener("change", () => ctx.toggleSelectRun(cb.dataset.dir, cb.checked));
  });

  container.querySelectorAll(".run-id-cell").forEach((cell) => {
    cell.addEventListener("click", () => {
      const d = cell.dataset.dir;
      if (filterState.expanded.has(d)) filterState.expanded.delete(d);
      else filterState.expanded.add(d);
      renderRunsView(container, ctx);
    });
  });

  container.querySelectorAll(".jump-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const { tab, dir } = btn.dataset;
      if (tab === "metrics") ctx.toggleSelectRun(dir, true);
      if (tab === "samples") ctx.focusSampleRun(dir);
      if (tab === "probes") ctx.focusProbeRun(dir);
      ctx.switchTab(tab);
    });
  });
}

function renderRunRow(r, isSelected, isExpanded) {
  const tagsHtml = r.tags
    .map((t) => {
      const cls = t.startsWith("control:") ? "tag control" : t === "demo" ? "tag demo" : "tag";
      return `<span class="${cls}">${escHtml(t)}</span>`;
    })
    .join("");

  const artifacts = [];
  if (r.has_metrics) {
    artifacts.push(`<button class="btn small jump-btn" data-tab="metrics" data-dir="${escHtml(r.dir_name)}">metrics (${r.metrics_rows})</button>`);
  }
  if (r.eval_names.length) {
    artifacts.push(`<button class="btn small jump-btn" data-tab="frontier" data-dir="${escHtml(r.dir_name)}">evals (${r.eval_names.length})</button>`);
  }
  if (r.probe_names.length) {
    artifacts.push(`<button class="btn small jump-btn" data-tab="probes" data-dir="${escHtml(r.dir_name)}">probes (${r.probe_names.length})</button>`);
  }
  if (r.has_samples) {
    artifacts.push(`<button class="btn small jump-btn" data-tab="samples" data-dir="${escHtml(r.dir_name)}">samples (${r.samples_count})</button>`);
  }

  const rowClasses = ["run-row"];
  if (r.is_control) rowClasses.push("control-row");
  if (isSelected) rowClasses.push("selected-row");

  let detailHtml = "";
  if (isExpanded) {
    const latestPairs = Object.entries(r.latest_metrics || {})
      .slice(0, 14)
      .map(([k, v]) => `<tr><td class="mono">${escHtml(k)}</td><td class="num">${fmtNum(v)}</td></tr>`)
      .join("");

    detailHtml = `
      <tr class="run-detail-row">
        <td colspan="11">
          <div class="detail-grid">
            <div class="detail-box">
              <h4>Config &amp; Notes</h4>
              ${r.notes ? `<p style="margin:0 0 10px;color:var(--text)">${escHtml(r.notes)}</p>` : ""}
              <pre>${escHtml(JSON.stringify(r.config, null, 2))}</pre>
            </div>
            <div class="detail-box">
              <h4>Latest Scalars (step ${r.last_step ?? "—"})</h4>
              ${
                latestPairs
                  ? `<table class="data-table"><tbody>${latestPairs}</tbody></table>`
                  : `<p class="muted" style="margin:0">No metrics.jsonl entries for this run.</p>`
              }
            </div>
          </div>
        </td>
      </tr>`;
  }

  return `
    <tr class="${rowClasses.join(" ")}">
      <td>
        <input type="checkbox" class="run-select-cb" data-dir="${escHtml(r.dir_name)}" ${isSelected ? "checked" : ""} ${!r.has_metrics ? "disabled title='No metrics.jsonl'" : ""} />
      </td>
      <td><span class="status-pill ${escHtml(r.status)}"><span class="dot"></span>${escHtml(r.status)}</span></td>
      <td><span class="exp-badge">${escHtml(r.experiment)}</span> <span class="run-kind">${escHtml(r.kind)}</span></td>
      <td>
        <div class="run-id-cell" data-dir="${escHtml(r.dir_name)}" title="Click to inspect config & latest scalars">
          ${isExpanded ? "▾" : "▸"} ${escHtml(r.run_id)}
        </div>
        ${r.notes ? `<div class="run-notes-preview" title="${escHtml(r.notes)}">${escHtml(r.notes)}</div>` : ""}
      </td>
      <td><div class="tags-wrap">${tagsHtml || '<span class="muted">—</span>'}</div></td>
      <td class="mono" style="font-size:12px;color:var(--text-2)">${escHtml(r.host)}</td>
      <td class="num">${r.last_step != null ? r.last_step : "—"}</td>
      <td class="num">${fmtDuration(r.elapsed_s)}</td>
      <td class="num">${r.gpu_hours.toFixed(2)}</td>
      <td class="num">${fmtUsd(r.usd)}</td>
      <td><div class="toolbar-group" style="gap:4px">${artifacts.join("") || '<span class="muted">—</span>'}</div></td>
    </tr>
    ${detailHtml}
  `;
}
