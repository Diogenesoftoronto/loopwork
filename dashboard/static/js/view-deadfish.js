// View 06: Dead-Fish Checks panel
// Lists control runs next to treatment runs per experiment, shows treatment-vs-control
// gap with 95% CI + miniature SVG interval plot, and flags RED on any CI overlap.

import { escHtml, fmtNum, fmtSigned } from "./utils.js";

const dfState = {
  onlyFlagged: false,
  sourceFilter: "ALL", // ALL | eval | metrics
};

export function renderDeadfishView(container, ctx) {
  const rawExps = ctx.deadfish?.experiments || [];
  const experiments = rawExps
    .map((exp) => {
      const treats = (exp.treatment_runs || []).filter((r) => ctx.showDemo || !r.is_demo);
      const ctrls = (exp.control_runs || []).filter((r) => ctx.showDemo || !r.is_demo);
      const checks = (exp.checks || []).filter((c) => {
        if (!ctx.showDemo && c.is_demo) return false;
        if (dfState.onlyFlagged && c.verdict !== "overlap") return false;
        if (dfState.sourceFilter === "eval" && !c.source.startsWith("eval")) return false;
        if (dfState.sourceFilter === "metrics" && c.source !== "metrics_tail_approx") return false;
        return true;
      });
      return { ...exp, treatment_runs: treats, control_runs: ctrls, visible_checks: checks };
    })
    .filter((exp) => exp.treatment_runs.length > 0 || exp.control_runs.length > 0 || exp.visible_checks.length > 0);

  const allChecks = experiments.flatMap((e) => e.visible_checks);
  const totalOverlap = allChecks.filter((c) => c.verdict === "overlap").length;
  const totalPass = allChecks.filter((c) => c.verdict === "pass").length;
  const missingCtrlExps = experiments.filter((e) => e.control_runs.length === 0 && e.visible_checks.length === 0).length;

  container.innerHTML = `
    <div class="section-head">
      <div>
        <h2 class="section-title">Dead-Fish Controls &amp; CI Audit</h2>
        <p class="section-caption">Every treatment must separate cleanly from its ablated control. Any overlapping 95% CI is flagged red.</p>
      </div>
      <div class="toolbar-group">
        <div class="pill-group">
          <button class="pill-btn ${dfState.sourceFilter === "ALL" ? "active" : ""}" data-dfsrc="ALL">All sources</button>
          <button class="pill-btn ${dfState.sourceFilter === "eval" ? "active" : ""}" data-dfsrc="eval">Eval CIs only</button>
          <button class="pill-btn ${dfState.sourceFilter === "metrics" ? "active" : ""}" data-dfsrc="metrics">Stream tail</button>
        </div>
        <button class="btn small ${dfState.onlyFlagged ? "active" : ""}" id="df-only-flagged">Only red flags</button>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi">
        <div class="kpi-label">Experiments Audited</div>
        <div class="kpi-value">${experiments.length}</div>
        <div class="kpi-sub">${missingCtrlExps > 0 ? `${missingCtrlExps} missing a control:* run` : "All have paired controls"}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Separated (Pass)</div>
        <div class="kpi-value" style="color:var(--green)">${totalPass}</div>
        <div class="kpi-sub">Disjoint 95% CIs</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Overlapping (Red Flag)</div>
        <div class="kpi-value" style="color:${totalOverlap > 0 ? "var(--red)" : "var(--green)"}">${totalOverlap}</div>
        <div class="kpi-sub">${totalOverlap > 0 ? "Effect indistinguishable from dead fish" : "Zero overlapping CIs"}</div>
      </div>
    </div>

    ${
      experiments.length === 0
        ? `<div class="empty-state">
            <h3>No experiments to audit</h3>
            <p>Tag control runs with <code>control:&lt;ablation&gt;</code> in <code>meta.json</code> or add control rows to <code>evals/*.json</code>.</p>
          </div>`
        : experiments.map((exp) => renderExperimentAudit(exp)).join("")
    }
  `;

  container.querySelectorAll("[data-dfsrc]").forEach((b) =>
    b.addEventListener("click", () => { dfState.sourceFilter = b.dataset.dfsrc; renderDeadfishView(container, ctx); })
  );
  container.querySelector("#df-only-flagged")?.addEventListener("click", () => {
    dfState.onlyFlagged = !dfState.onlyFlagged;
    renderDeadfishView(container, ctx);
  });
}

function renderIntervalSvg(check) {
  const t = check.treatment;
  const c = check.control;
  if (t.ci_lo == null || t.ci_hi == null || c.ci_lo == null || c.ci_hi == null) {
    return `<span class="muted mono" style="font-size:10.5px">no CI</span>`;
  }
  const lo = Math.min(t.ci_lo, c.ci_lo);
  const hi = Math.max(t.ci_hi, c.ci_hi);
  const pad = (hi - lo || 0.05) * 0.14;
  const minX = lo - pad;
  const maxX = hi + pad;
  const W = 136;
  const H = 26;
  const sx = (v) => 6 + ((v - minX) / (maxX - minX || 1)) * (W - 12);
  const tCol = check.verdict === "overlap" ? "var(--red)" : "var(--green)";

  return `
    <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="display:block" aria-label="Treatment vs control CI">
      <line x1="${sx(c.ci_lo).toFixed(1)}" x2="${sx(c.ci_hi).toFixed(1)}" y1="18" y2="18" stroke="var(--ctrl-border)" stroke-width="2.5" stroke-dasharray="3 2"/>
      <circle cx="${sx(c.value).toFixed(1)}" cy="18" r="2.8" fill="var(--ctrl-border)"/>
      <line x1="${sx(t.ci_lo).toFixed(1)}" x2="${sx(t.ci_hi).toFixed(1)}" y1="8" y2="8" stroke="${tCol}" stroke-width="2.5"/>
      <circle cx="${sx(t.value).toFixed(1)}" cy="8" r="3.2" fill="${tCol}"/>
    </svg>
  `;
}

function renderExperimentAudit(exp) {
  const nOver = exp.visible_checks.filter((c) => c.verdict === "overlap").length;
  const nPass = exp.visible_checks.filter((c) => c.verdict === "pass").length;
  const hasAnyCtrl = exp.control_runs.length > 0 || exp.visible_checks.length > 0;

  let headBadge = `<span class="verdict-pill pass">${nPass} pass</span>`;
  if (nOver > 0) headBadge = `<span class="verdict-pill overlap">${nOver} CI overlap · ${nPass} pass</span>`;
  else if (!hasAnyCtrl) headBadge = `<span class="verdict-pill warn">no control run yet</span>`;

  const renderRosterItem = (r, isCtrl) => `
    <div class="roster-item ${isCtrl ? "ctrl" : ""}">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escHtml(r.run_id)}</span>
      <span style="display:inline-flex;gap:5px;align-items:center;flex-shrink:0">
        ${isCtrl ? r.control_tags.map((t) => `<span class="tag control">${escHtml(t)}</span>`).join("") : `<span class="tag">${escHtml(r.kind)}</span>`}
        <span class="status-pill ${escHtml(r.status)}" style="padding:1px 6px;font-size:10px">${escHtml(r.status)}</span>
      </span>
    </div>`;

  const checksTable =
    exp.visible_checks.length === 0
      ? `<div style="padding:14px 16px;color:var(--muted);font-family:'IBM Plex Mono',monospace;font-size:12px">
          ${
            hasAnyCtrl
              ? "No paired metrics/eval rows matched current filters."
              : "Add a control run tagged control:* or include control rows in evals/*.json to audit this experiment."
          }
        </div>`
      : `<div style="overflow-x:auto">
          <table class="data-table">
            <thead>
              <tr>
                <th>Verdict</th>
                <th>Task · Metric</th>
                <th>Point</th>
                <th>Control</th>
                <th class="num">Treatment (95% CI)</th>
                <th class="num">Control (95% CI)</th>
                <th class="num">Gap Δ (95% CI)</th>
                <th>Interval</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              ${exp.visible_checks
                .map((c) => {
                  const isOv = c.verdict === "overlap";
                  const tCi =
                    c.treatment.ci_lo != null
                      ? `[${fmtNum(c.treatment.ci_lo, 3)}, ${fmtNum(c.treatment.ci_hi, 3)}]`
                      : "—";
                  const cCi =
                    c.control.ci_lo != null
                      ? `[${fmtNum(c.control.ci_lo, 3)}, ${fmtNum(c.control.ci_hi, 3)}]`
                      : "—";
                  const gCi =
                    c.gap_ci_lo != null
                      ? `[${fmtSigned(c.gap_ci_lo, 3)}, ${fmtSigned(c.gap_ci_hi, 3)}]`
                      : "";
                  const srcLabel =
                    c.source === "eval_inline"
                      ? "eval (inline)"
                      : c.source === "eval_cross_run"
                      ? "eval (cross-run)"
                      : "stream tail*";

                  return `
                    <tr class="${isOv ? "overlap-row" : ""}">
                      <td>
                        <span class="verdict-pill ${isOv ? "overlap" : c.verdict === "pass" ? "pass" : "warn"}">
                          ${isOv ? "overlap" : c.verdict === "pass" ? "clear" : "no ci"}
                        </span>
                      </td>
                      <td class="mono"><strong>${escHtml(c.task)}</strong> <span class="muted">· ${escHtml(c.metric)}</span></td>
                      <td class="mono">${escHtml(c.x_key)}=${escHtml(c.x_val)}</td>
                      <td><span class="tag control">${escHtml(c.control_label)}</span></td>
                      <td class="num"><strong>${fmtNum(c.treatment.value, 3)}</strong> <span class="muted">${tCi}</span></td>
                      <td class="num">${fmtNum(c.control.value, 3)} <span class="muted">${cCi}</span></td>
                      <td class="num" style="color:${isOv ? "var(--red)" : "var(--green)"}">
                        <strong>${fmtSigned(c.gap, 3)}</strong> <span class="muted">${gCi}</span>
                      </td>
                      <td>${renderIntervalSvg(c)}</td>
                      <td class="mono muted" style="font-size:11px" title="${escHtml(c.treatment_run)} vs ${escHtml(c.control_run)}">${srcLabel}</td>
                    </tr>`;
                })
                .join("")}
            </tbody>
          </table>
        </div>`;

  return `
    <section class="exp-audit-card ${nOver > 0 ? "has-overlap" : ""}">
      <div class="exp-audit-head">
        <div style="display:flex;align-items:center;gap:10px">
          <span class="exp-badge" style="font-size:13px">${escHtml(exp.experiment)}</span>
          <span class="muted mono" style="font-size:12px">${exp.treatment_runs.length} treatment · ${exp.control_runs.length} control run(s)</span>
        </div>
        ${headBadge}
      </div>

      <div class="exp-roster">
        <div class="roster-col">
          <h4>Treatment Runs</h4>
          ${exp.treatment_runs.map((r) => renderRosterItem(r, false)).join("") || '<span class="muted mono" style="font-size:11.5px">None</span>'}
        </div>
        <div class="roster-col">
          <h4>Control Runs (dead-fish)</h4>
          ${
            exp.control_runs.map((r) => renderRosterItem(r, true)).join("") ||
            `<span class="muted mono" style="font-size:11.5px">${
              exp.visible_checks.length > 0 ? "Controls embedded inline in evals/*.json" : "None — add a control:* run"
            }</span>`
          }
        </div>
      </div>

      ${checksTable}
    </section>
  `;
}
