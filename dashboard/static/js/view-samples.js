// View 05: Side-by-side generations per loop count k from samples.jsonl,
// diff-highlighted against target.

import { diffTokens, escHtml, kColor, similarityScore, sortPassKeys } from "./utils.js";

const sState = {
  selectedRun: null,
  stepFilter: "ALL",
  diffMode: "word", // word | char | clean
  query: "",
  showMissingTargetTokens: true,
};

export function focusSampleRunDir(dirName) {
  sState.selectedRun = dirName;
  sState.stepFilter = "ALL";
}

export async function renderSamplesView(container, ctx) {
  const sampleRuns = ctx.visibleRuns.filter((r) => r.has_samples);

  if (sampleRuns.length === 0) {
    container.innerHTML = `
      <div class="section-head">
        <div>
          <h2 class="section-title">Loop-Pass Generations</h2>
          <p class="section-caption">Side-by-side outputs per <code>k</code> from <code>runs/*/samples.jsonl</code>, diff-highlighted against target.</p>
        </div>
      </div>
      <div class="empty-state">
        <h3>No generation samples found</h3>
        <p>Log samples with <code>RunWriter.sample(step, prompt, target, {"k1": ..., "k4": ...})</code>.</p>
      </div>`;
    return;
  }

  if (!sState.selectedRun || !sampleRuns.some((r) => r.dir_name === sState.selectedRun)) {
    sState.selectedRun = sampleRuns[0].dir_name;
  }

  const rows = await ctx.ensureSamples(sState.selectedRun);
  const steps = ["ALL", ...new Set(rows.map((r) => String(r.step ?? "—")))];
  if (!steps.includes(sState.stepFilter)) sState.stepFilter = "ALL";

  const filtered = rows.filter((row) => {
    if (sState.stepFilter !== "ALL" && String(row.step ?? "—") !== sState.stepFilter) return false;
    if (sState.query) {
      const q = sState.query.toLowerCase();
      const hay = `${row.prompt ?? ""} ${row.target ?? ""} ${Object.values(row.outputs || {}).join(" ")}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  container.innerHTML = `
    <div class="section-head">
      <div>
        <h2 class="section-title">Loop-Pass Generations</h2>
        <p class="section-caption">Inspect how extra passes refine answers. Highlighted spans show deviations from target (<span class="diff-ins">extra/wrong</span>, <span class="diff-miss">missing from target</span>).</p>
      </div>
      <div class="toolbar-group">
        <select class="select mono" id="s-run-sel">
          ${sampleRuns
            .map(
              (r) =>
                `<option value="${escHtml(r.dir_name)}" ${r.dir_name === sState.selectedRun ? "selected" : ""}>${escHtml(r.run_id)} (${r.samples_count})</option>`
            )
            .join("")}
        </select>

        <select class="select mono" id="s-step-sel">
          ${steps
            .map(
              (st) =>
                `<option value="${escHtml(st)}" ${sState.stepFilter === st ? "selected" : ""}>${st === "ALL" ? "All steps" : `step ${st}`}</option>`
            )
            .join("")}
        </select>

        <div class="pill-group">
          <button class="pill-btn ${sState.diffMode === "word" ? "active" : ""}" data-sdiff="word">Word diff</button>
          <button class="pill-btn ${sState.diffMode === "char" ? "active" : ""}" data-sdiff="char">Char diff</button>
          <button class="pill-btn ${sState.diffMode === "clean" ? "active" : ""}" data-sdiff="clean">Raw</button>
        </div>

        <input class="input mono" id="s-query" type="search" placeholder="Search prompt / output…" value="${escHtml(sState.query)}" style="width:200px" />
      </div>
    </div>

    ${
      filtered.length === 0
        ? `<div class="empty-state"><h3>No samples match</h3><p>Adjust step filter or search text.</p></div>`
        : filtered.map((row, idx) => renderSampleCard(row, idx)).join("")
    }
  `;

  container.querySelector("#s-run-sel")?.addEventListener("change", (e) => {
    sState.selectedRun = e.target.value;
    sState.stepFilter = "ALL";
    renderSamplesView(container, ctx);
  });
  container.querySelector("#s-step-sel")?.addEventListener("change", (e) => {
    sState.stepFilter = e.target.value;
    renderSamplesView(container, ctx);
  });
  container.querySelectorAll("[data-sdiff]").forEach((b) =>
    b.addEventListener("click", () => { sState.diffMode = b.dataset.sdiff; renderSamplesView(container, ctx); })
  );
  const qEl = container.querySelector("#s-query");
  if (qEl) {
    qEl.addEventListener("input", (e) => {
      sState.query = e.target.value;
      renderSamplesView(container, ctx);
      const next = container.querySelector("#s-query");
      if (next) { next.focus(); next.setSelectionRange(next.value.length, next.value.length); }
    });
  }
}

function renderDiffHtml(target, output) {
  if (sState.diffMode === "clean" || target == null || target === "") {
    return escHtml(output ?? "");
  }
  const ops = diffTokens(String(target), String(output ?? ""), sState.diffMode);
  return ops
    .map((op) => {
      if (op.type === "eq") return `<span class="diff-eq">${escHtml(op.text)}</span>`;
      if (op.type === "ins") return `<span class="diff-ins" title="Not in target">${escHtml(op.text)}</span>`;
      if (op.type === "miss" && sState.showMissingTargetTokens) {
        return `<span class="diff-miss" title="Missing from target">${escHtml(op.text)}</span>`;
      }
      return "";
    })
    .join("");
}

function renderSampleCard(row, idx) {
  const outputs = row.outputs && typeof row.outputs === "object" ? row.outputs : {};
  const keys = sortPassKeys(Object.keys(outputs));
  const target = row.target;

  const colsHtml = keys
    .map((k, kIdx) => {
      const out = String(outputs[k] ?? "");
      const hasTarget = target != null && String(target) !== "";
      const exact = hasTarget && out.trim() === String(target).trim();
      const sim = hasTarget ? similarityScore(String(target), out) : null;
      const badge = exact
        ? `<span class="verdict-pill pass">exact</span>`
        : sim != null
        ? `<span class="tag">${Math.round(sim * 100)}% match</span>`
        : "";

      return `
        <div class="sample-k-col ${exact ? "exact" : ""}">
          <div class="sample-k-head">
            <span style="display:inline-flex;align-items:center;gap:6px">
              <span class="k-dot" style="background:${kColor(kIdx, keys.length)}"></span>
              <strong>${escHtml(k)}</strong>
            </span>
            ${badge}
          </div>
          <div class="sample-k-body">${renderDiffHtml(target, out)}</div>
        </div>
      `;
    })
    .join("");

  return `
    <article class="sample-card">
      <div class="sample-meta">
        <span>Sample #${idx + 1}${row.task ? ` · ${escHtml(row.task)}` : ""}</span>
        <span>step ${escHtml(row.step ?? "—")} · ${keys.length} pass column(s)</span>
      </div>
      <div class="sample-prompt-box">
        <div class="box-label">Prompt</div>
        <div>${escHtml(row.prompt ?? "")}</div>
      </div>
      ${
        target != null && String(target) !== ""
          ? `<div class="sample-target-box">
              <div class="box-label">Target</div>
              <div>${escHtml(target)}</div>
            </div>`
          : ""
      }
      <div class="sample-k-grid">${colsHtml || '<span class="muted">No outputs recorded.</span>'}</div>
    </article>
  `;
}
