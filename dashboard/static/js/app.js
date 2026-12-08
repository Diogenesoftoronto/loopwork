// Main application controller: live 3s polling, byte-offset metrics tailing,
// theme/budget/demo controls, and view routing.

import {
  fetchAllEvals,
  fetchDeadfish,
  fetchMetricsChunk,
  fetchProbe,
  fetchRuns,
  fetchSamplesChunk,
  IS_STATIC,
} from "./api.js";
import { fmtUsd } from "./utils.js";
import { renderDeadfishView } from "./view-deadfish.js";
import { renderFrontierView } from "./view-frontier.js";
import { renderMetricsView } from "./view-metrics.js";
import { focusProbeKey, renderProbesView } from "./view-probes.js";
import { renderRunsView } from "./view-runs.js";
import { focusSampleRunDir, renderSamplesView } from "./view-samples.js";

const POLL_MS = 3000;

const state = {
  activeTab: "runs",
  runs: [],
  allEvals: [],
  deadfish: { experiments: [] },
  selectedRuns: new Set(),
  autoSelectedInit: false,
  showDemo: true,
  budgetUsd: parseFloat(localStorage.getItem("halo_budget_usd") || "") || 450,
  theme: localStorage.getItem("halo_theme") || "dark",

  // Byte-offset caches for live tailing
  metricsCache: new Map(),   // dir_name -> row[]
  metricsOffsets: new Map(), // dir_name -> byte_offset
  samplesCache: new Map(),   // dir_name -> row[]
  samplesOffsets: new Map(), // dir_name -> byte_offset
  probesCache: new Map(),    // "dir::probe" -> probeData
  lastSyncTime: null,
};

function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("halo_theme", theme);
  const icon = document.getElementById("theme-icon");
  if (icon) icon.dataset.mode = theme === "dark" ? "to-light" : "to-dark";
}

function getVisibleRuns() {
  return state.runs.filter((r) => state.showDemo || !r.is_demo);
}

function updateMasthead() {
  const visible = getVisibleRuns();
  const totalUsd = visible.reduce((a, r) => a + (r.usd || 0), 0);
  const totalGpuH = visible.reduce((a, r) => a + (r.gpu_hours || 0), 0);
  const pct = state.budgetUsd > 0 ? Math.min(100, (100 * totalUsd) / state.budgetUsd) : 0;

  const usdEl = document.getElementById("cost-usd");
  const budEl = document.getElementById("budget-btn");
  const gpuEl = document.getElementById("cost-gpuh");
  const fillEl = document.getElementById("cost-bar-fill");
  if (usdEl) usdEl.textContent = fmtUsd(totalUsd);
  if (budEl) budEl.textContent = `$${Math.round(state.budgetUsd)}`;
  if (gpuEl) gpuEl.textContent = `${totalGpuH.toFixed(1)} GPU·h`;
  if (fillEl) {
    fillEl.style.width = `${pct}%`;
    fillEl.className = "cost-bar-fill" + (totalUsd > state.budgetUsd ? " over" : pct > 80 ? " warn" : "");
  }

  // Tab badges
  const setBadge = (id, val, alert = false) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = String(val);
    el.classList.toggle("alert", alert);
  };
  const metricSelected = visible.filter((r) => r.has_metrics && state.selectedRuns.has(r.dir_name)).length;
  const evalCount = visible.reduce((a, r) => a + (r.eval_names?.length || 0), 0);
  const probeCount = visible.reduce((a, r) => a + (r.probe_names?.length || 0), 0);
  const sampleCount = visible.reduce((a, r) => a + (r.samples_count || 0), 0);
  let overlapCount = 0;
  for (const exp of state.deadfish?.experiments || []) {
    for (const c of exp.checks || []) {
      if (!state.showDemo && c.is_demo) continue;
      if (c.verdict === "overlap") overlapCount++;
    }
  }

  setBadge("badge-runs", visible.length);
  setBadge("badge-selected", metricSelected);
  setBadge("badge-evals", evalCount);
  setBadge("badge-probes", probeCount);
  setBadge("badge-samples", sampleCount);
  setBadge("badge-deadfish", overlapCount > 0 ? `${overlapCount}!` : "ok", overlapCount > 0);
}

function makeCtx() {
  return {
    visibleRuns: getVisibleRuns(),
    selectedRuns: state.selectedRuns,
    showDemo: state.showDemo,
    budgetUsd: state.budgetUsd,
    allEvals: state.allEvals,
    deadfish: state.deadfish,
    metricsCache: state.metricsCache,
    switchTab,
    toggleSelectRun: async (dirName, on) => {
      if (on) {
        state.selectedRuns.add(dirName);
        await pullMetricsForRun(dirName);
      } else {
        state.selectedRuns.delete(dirName);
      }
      renderActiveView();
    },
    focusSampleRun: (dirName) => focusSampleRunDir(dirName),
    focusProbeRun: (dirName) => focusProbeKey(dirName),
    ensureSamples: async (dirName) => {
      await pullSamplesForRun(dirName);
      return state.samplesCache.get(dirName) || [];
    },
    ensureProbe: async (dirName, probeName) => {
      const key = `${dirName}::${probeName}`;
      if (!state.probesCache.has(key)) {
        const res = await fetchProbe(dirName, probeName);
        state.probesCache.set(key, res?.data || null);
      }
      return state.probesCache.get(key);
    },
  };
}

async function pullMetricsForRun(dirName) {
  const offset = state.metricsOffsets.get(dirName) || 0;
  try {
    const chunk = await fetchMetricsChunk(dirName, offset);
    let arr = state.metricsCache.get(dirName);
    if (!arr || chunk.truncated) {
      arr = [];
      state.metricsCache.set(dirName, arr);
    }
    if (chunk.rows && chunk.rows.length > 0) {
      arr.push(...chunk.rows);
    }
    state.metricsOffsets.set(dirName, chunk.next_offset ?? offset);
    return (chunk.rows?.length || 0) > 0 || chunk.truncated;
  } catch {
    return false;
  }
}

async function pullSamplesForRun(dirName) {
  const offset = state.samplesOffsets.get(dirName) || 0;
  try {
    const chunk = await fetchSamplesChunk(dirName, offset);
    let arr = state.samplesCache.get(dirName);
    if (!arr || chunk.truncated) {
      arr = [];
      state.samplesCache.set(dirName, arr);
    }
    if (chunk.rows && chunk.rows.length > 0) {
      arr.push(...chunk.rows);
    }
    state.samplesOffsets.set(dirName, chunk.next_offset ?? offset);
    return (chunk.rows?.length || 0) > 0 || chunk.truncated;
  } catch {
    return false;
  }
}

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".tab").forEach((el) => {
    const on = el.dataset.tab === tab;
    el.classList.toggle("active", on);
    el.setAttribute("aria-selected", String(on));
  });
  document.querySelectorAll(".view").forEach((el) => {
    el.classList.toggle("active", el.id === `view-${tab}`);
  });
  renderActiveView();
}

async function renderActiveView() {
  updateMasthead();
  const ctx = makeCtx();
  const el = document.getElementById(`view-${state.activeTab}`);
  if (!el) return;

  if (state.activeTab === "runs") renderRunsView(el, ctx);
  else if (state.activeTab === "metrics") renderMetricsView(el, ctx);
  else if (state.activeTab === "frontier") renderFrontierView(el, ctx);
  else if (state.activeTab === "probes") await renderProbesView(el, ctx);
  else if (state.activeTab === "samples") await renderSamplesView(el, ctx);
  else if (state.activeTab === "deadfish") renderDeadfishView(el, ctx);
}

function setLiveStatus(ok, text) {
  const dot = document.getElementById("live-dot");
  const txt = document.getElementById("live-text");
  const foot = document.getElementById("foot-status");
  if (IS_STATIC) {
    if (dot) dot.className = "live-dot static";
    if (txt) txt.textContent = "STATIC SNAPSHOT";
    if (foot) {
      const ts = window.__HALO_EXPORTED_AT__ ? new Date(window.__HALO_EXPORTED_AT__).toLocaleString() : "";
      foot.textContent = `Static snapshot${ts ? ` · exported ${ts}` : ""}`;
    }
    return;
  }
  if (dot) dot.className = ok ? "live-dot pulsing" : "live-dot err";
  if (txt) txt.textContent = ok ? "LIVE · 3s" : "OFFLINE";
  if (foot) foot.textContent = text;
}

async function syncOnce(isInitial = false) {
  try {
    const [runsRes, evalsRes, dfRes] = await Promise.all([
      fetchRuns(),
      fetchAllEvals(),
      fetchDeadfish(),
    ]);

    const prevSig = JSON.stringify(
      state.runs.map((r) => [r.dir_name, r.status, r.metrics_bytes, r.samples_count, r.usd, r.eval_names.length])
    );

    state.runs = runsRes.runs || [];
    state.allEvals = evalsRes.evals || [];
    state.deadfish = dfRes || { experiments: [] };

    if (isInitial && !localStorage.getItem("halo_budget_usd") && typeof runsRes.budget_usd === "number") {
      state.budgetUsd = runsRes.budget_usd;
    }

    // Auto-select metric runs on first load (up to 4)
    if (!state.autoSelectedInit && state.runs.length > 0) {
      state.autoSelectedInit = true;
      const metricRuns = state.runs.filter((r) => r.has_metrics);
      for (const r of metricRuns.slice(0, 4)) state.selectedRuns.add(r.dir_name);
    }

    // Incrementally pull metrics for all selected runs (and samples if viewing samples)
    let streamUpdated = false;
    const metricPulls = [...state.selectedRuns].map((dir) => pullMetricsForRun(dir));
    const pullResults = await Promise.all(metricPulls);
    if (pullResults.some(Boolean)) streamUpdated = true;

    if (state.activeTab === "samples") {
      const sampleRuns = getVisibleRuns().filter((r) => r.has_samples);
      const sRes = await Promise.all(sampleRuns.map((r) => pullSamplesForRun(r.dir_name)));
      if (sRes.some(Boolean)) streamUpdated = true;
    }

    const nextSig = JSON.stringify(
      state.runs.map((r) => [r.dir_name, r.status, r.metrics_bytes, r.samples_count, r.usd, r.eval_names.length])
    );

    state.lastSyncTime = new Date();
    setLiveStatus(true, `Last synced ${state.lastSyncTime.toLocaleTimeString()} · ${state.runs.length} run(s)`);

    if (isInitial || prevSig !== nextSig || streamUpdated) {
      await renderActiveView();
    } else {
      updateMasthead();
    }
  } catch (err) {
    setLiveStatus(false, `Sync error: ${err.message}`);
  }
}

function initUi() {
  applyTheme(state.theme);

  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
    renderActiveView();
  });

  document.getElementById("toggle-demo")?.addEventListener("change", (e) => {
    state.showDemo = e.target.checked;
    renderActiveView();
  });

  document.getElementById("budget-btn")?.addEventListener("click", () => {
    const raw = window.prompt("Set total compute budget cap (USD):", String(state.budgetUsd));
    if (raw == null) return;
    const val = parseFloat(raw);
    if (Number.isFinite(val) && val > 0) {
      state.budgetUsd = val;
      localStorage.setItem("halo_budget_usd", String(val));
      renderActiveView();
    }
  });

  document.querySelectorAll(".tab").forEach((el) => {
    el.addEventListener("click", () => switchTab(el.dataset.tab));
  });

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (state.activeTab === "metrics" || state.activeTab === "probes") {
        renderActiveView();
      }
    }, 160);
  });
}

async function boot() {
  initUi();
  await syncOnce(true);
  if (!IS_STATIC) {
    window.setInterval(() => {
      if (!document.hidden) syncOnce(false);
    }, POLL_MS);
  }
}

boot();
