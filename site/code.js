/* Source browser: fuzzy-ish file finder on the code index, and line highlighting from #L-n anchors. */
(() => {
  const input = document.getElementById("file-filter");
  const results = document.getElementById("file-results");
  const data = document.getElementById("file-index");
  if (input && results && data) {
    const files = JSON.parse(data.textContent || "[]");
    const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
    const score = (path, q) => {
      const p = path.toLowerCase();
      const name = p.slice(p.lastIndexOf("/") + 1);
      if (name.startsWith(q)) return 0;
      if (name.includes(q)) return 1;
      if (p.includes(q)) return 2;
      let i = 0;
      for (const ch of p) if (ch === q[i]) i++;
      return i === q.length ? 3 : -1;
    };
    const render = () => {
      const q = input.value.trim().toLowerCase();
      if (!q) { results.hidden = true; results.innerHTML = ""; return; }
      const hits = files
        .map(([path, lines]) => ({ path, lines, s: score(path, q) }))
        .filter((h) => h.s >= 0)
        .sort((a, b) => a.s - b.s || a.path.length - b.path.length)
        .slice(0, 12);
      results.hidden = false;
      results.innerHTML = hits.length
        ? hits.map((h) => `<li><a href="/loopwork/code/${encodeURI(h.path)}.html"><span>${esc(h.path)}</span><span class="num">${h.lines.toLocaleString()} lines</span></a></li>`).join("")
        : `<li class="none">No files match “${esc(q)}”.</li>`;
    };
    input.addEventListener("input", render);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        const first = results.querySelector("a");
        if (first) window.location.href = first.getAttribute("href");
      }
    });
  }

  // Highlight the target line and keep "View on GitHub" pointing at it.
  const mark = () => {
    document.querySelectorAll(".hl .line-target").forEach((el) => el.classList.remove("line-target"));
    const m = /^#L-(\d+)$/.exec(window.location.hash);
    const gh = document.querySelector("[data-gh]");
    if (gh) gh.href = gh.dataset.gh + (m ? `#L${m[1]}` : "");
    if (!m) return;
    const anchor = document.getElementById(`L-${m[1]}`);
    if (anchor) anchor.classList.add("line-target");
  };
  window.addEventListener("hashchange", mark);
  mark();
})();
