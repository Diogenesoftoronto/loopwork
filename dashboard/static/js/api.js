// Unified data client supporting both live server (/api/*) and static export (./data/*).

export const IS_STATIC = Boolean(window.__HALO_STATIC__);

async function fetchJson(url) {
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} (${url})`);
  return res.json();
}

export async function fetchRuns() {
  if (IS_STATIC) return fetchJson("./data/manifest.json");
  return fetchJson("/api/runs");
}

export async function fetchAllEvals() {
  if (IS_STATIC) return fetchJson("./data/evals.json");
  return fetchJson("/api/evals");
}

export async function fetchDeadfish() {
  if (IS_STATIC) return fetchJson("./data/deadfish.json");
  return fetchJson("/api/deadfish");
}

export async function fetchMetricsChunk(dirName, offset = 0) {
  if (IS_STATIC) {
    if (offset > 0) return { dir_name: dirName, offset, next_offset: offset, truncated: false, rows: [] };
    return fetchJson(`./data/runs/${encodeURIComponent(dirName)}/metrics.json`);
  }
  return fetchJson(`/api/runs/${encodeURIComponent(dirName)}/metrics?offset=${offset}`);
}

export async function fetchSamplesChunk(dirName, offset = 0) {
  if (IS_STATIC) {
    if (offset > 0) return { dir_name: dirName, offset, next_offset: offset, truncated: false, rows: [] };
    return fetchJson(`./data/runs/${encodeURIComponent(dirName)}/samples.json`);
  }
  return fetchJson(`/api/runs/${encodeURIComponent(dirName)}/samples?offset=${offset}`);
}

export async function fetchProbe(dirName, probeName) {
  if (IS_STATIC) {
    return fetchJson(
      `./data/runs/${encodeURIComponent(dirName)}/probes/${encodeURIComponent(probeName)}.json`
    );
  }
  return fetchJson(
    `/api/runs/${encodeURIComponent(dirName)}/probes/${encodeURIComponent(probeName)}`
  );
}
