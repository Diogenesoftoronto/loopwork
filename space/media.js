/* Media kit tab: platform cuts, stills and per-platform posts.
   Source of truth lives in /media (repo root); `space/app.py --sync-only`
   copies it to space/assets/media so the static Space can serve it. */
(() => {
  "use strict";

  const BASE = "assets/media/";

  const CUTS = {
    "16x9": { file: "video/loopwork-16x9.mp4", spec: "1920×1080 master · 720p preview", use: "X, LinkedIn, YouTube, Bluesky, Threads, Mastodon" },
    "9x16": { file: "video/loopwork-9x16.mp4", spec: "1080×1920 master · preview", use: "TikTok, Instagram Reels, YouTube Shorts" },
    "4x5": { file: "video/loopwork-4x5.mp4", spec: "1080×1350 master · preview", use: "Instagram feed, LinkedIn mobile feed" },
  };

  const STILLS = [
    { file: "images/og-1200x630.jpg", label: "Link preview", spec: "1200×630 · HN, Reddit, Slack" },
    { file: "images/x-1600x900.jpg", label: "X card", spec: "1600×900" },
    { file: "images/linkedin-1200x627.jpg", label: "LinkedIn", spec: "1200×627" },
    { file: "images/youtube-thumb-1280x720.jpg", label: "YouTube thumbnail", spec: "1280×720" },
    { file: "images/square-1080.jpg", label: "Square", spec: "1080×1080 · Instagram" },
  ];

  const $ = (id) => document.getElementById(id);
  const esc = (t) =>
    String(t ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

  /* ---------- Cuts ---------- */
  const player = $("mediaCutPlayer");
  const dl = $("mediaCutDownload");
  function showCut(key) {
    const cut = CUTS[key];
    if (!cut || !player) return;
    document.querySelectorAll("#mediaCutGroup .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.cut === key));
    const src = BASE + cut.file;
    if (!player.src.endsWith(src)) {
      player.src = src;
      player.load();
    }
    $("mediaCutSpec").textContent = cut.spec;
    $("mediaCutUse").textContent = cut.use;
    dl.href = src;
    dl.setAttribute("download", cut.file.split("/").pop());
  }
  document.querySelectorAll("#mediaCutGroup .seg-btn").forEach((b) => b.addEventListener("click", () => showCut(b.dataset.cut)));

  /* ---------- Stills ---------- */
  const grid = $("mediaAssetGrid");
  if (grid) {
    grid.innerHTML = STILLS.map(
      (s) => `
      <a class="asset" href="${BASE + s.file}" download>
        <img src="${BASE + s.file}" alt="${esc(s.label)} image for Loopwork" loading="lazy" onerror="this.closest('.asset').hidden=true" />
        <span>${esc(s.label)}</span>
        <span class="spec">${esc(s.spec)}</span>
      </a>`
    ).join("");
  }

  /* ---------- Posts ---------- */
  const picker = $("mediaPlatformPicker");
  const view = $("mediaPostView");
  let platforms = [];

  // Parse a "280 chars/post" style limit into a number, if there is one.
  function limitOf(p) {
    const m = String(p.limits || "").replace(/,/g, "").match(/(\d{2,5})\s*(?:chars|characters)/i);
    return m ? Number(m[1]) : null;
  }
  // X counts every URL as 23 characters; everything else counts code points.
  function lengthOf(text, slug) {
    let t = String(text || "");
    if (slug === "x") t = t.replace(/https?:\/\/\S+/g, "x".repeat(23));
    return Array.from(t).length;
  }

  function renderPlatform(idx) {
    const p = platforms[idx];
    if (!p) return;
    picker.querySelectorAll(".chip").forEach((c, i) => c.setAttribute("aria-pressed", i === idx ? "true" : "false"));
    const limit = limitOf(p);
    const posts = (p.posts || [])
      .map((post, i) => {
        const n = lengthOf(post.text, p.slug);
        const over = limit && n > limit;
        return `
        <article class="post">
          <div class="post-head">
            <span class="label">${esc(post.label || `Post ${i + 1}`)}</span>
            <span class="count ${over ? "over" : ""}">${n}${limit ? ` / ${limit}` : ""}</span>
            <button class="btn copy-btn" type="button" data-copy="${i}"><svg aria-hidden="true"><use href="#i-copy"/></svg>Copy</button>
          </div>
          <p class="post-body">${esc(post.text)}</p>
        </article>`;
      })
      .join("");
    view.innerHTML = `
      <div class="platform-head">
        <h3>${esc(p.platform)}</h3>
        <span class="spec">${esc([p.format, p.aspect, p.limits].filter(Boolean).join(" · "))}</span>
      </div>
      ${posts}
      <div class="post-notes">
        ${p.asset ? `<p><strong>Attach:</strong> <code>${esc(p.asset)}</code></p>` : ""}
        ${p.alt ? `<p><strong>Alt text:</strong> ${esc(p.alt)}</p>` : ""}
        ${p.notes ? `<p><strong>Notes:</strong> ${esc(p.notes)}</p>` : ""}
      </div>`;
    view.querySelectorAll("[data-copy]").forEach((btn) =>
      btn.addEventListener("click", async () => {
        const text = p.posts[Number(btn.dataset.copy)].text;
        try {
          await navigator.clipboard.writeText(text);
        } catch {
          const ta = Object.assign(document.createElement("textarea"), { value: text });
          document.body.append(ta);
          ta.select();
          document.execCommand("copy");
          ta.remove();
        }
        btn.dataset.copied = "true";
        btn.lastChild.textContent = "Copied";
        setTimeout(() => {
          btn.dataset.copied = "false";
          btn.lastChild.textContent = "Copy";
        }, 1600);
      })
    );
    // Match the player to the platform's native shape.
    const a = String(p.aspect || "");
    if (a.includes("9:16")) showCut("9x16");
    else if (a.includes("4:5")) showCut("4x5");
    else if (a.includes("16:9")) showCut("16x9");
  }

  async function loadPosts() {
    try {
      const res = await fetch(BASE + "posts/posts.json", { cache: "no-cache" });
      if (!res.ok) throw new Error(String(res.status));
      platforms = await res.json();
      if (!Array.isArray(platforms) || !platforms.length) throw new Error("empty");
      picker.innerHTML = platforms
        .map((p, i) => `<button class="chip" type="button" aria-pressed="false" data-idx="${i}">${esc(p.platform)}</button>`)
        .join("");
      picker.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => renderPlatform(Number(c.dataset.idx))));
      renderPlatform(0);
    } catch (err) {
      view.innerHTML = `<p class="empty-note">Posts aren’t synced into this Space yet. Run <code>uv run python space/app.py --sync-only</code> to copy <code>media/</code> into <code>space/assets/media</code>.</p>`;
    }
  }

  let loaded = false;
  function ensureLoaded() {
    if (loaded) return;
    loaded = true;
    showCut("16x9");
    loadPosts();
  }
  document.addEventListener("arena:tab", (ev) => {
    if (ev.detail === "media") ensureLoaded();
  });
  if (document.getElementById("panel-media")?.classList.contains("active")) ensureLoaded();
})();
