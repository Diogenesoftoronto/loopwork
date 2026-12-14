"""Build research.notorganic.info: the Not Organic research hub.

Static output, no server code:

    /                      research home
    /system-zero/          perception experiment, film, recorded run and code
    /system-zero/lab/      speech, video, motion and latency lab
    /system-zero/playground/ teachable text signals
    /loopwork/             project page (results, explore, thanks)
    /loopwork/arena/       the Hugging Face Space mini-apps (space/)
    /loopwork/dashboard/   run dashboard, static snapshot (site/snapshot/dashboard)
    /loopwork/code/        source browser with links back to GitHub
    /loopwork/paper.pdf    the research report
    /loopwork/results.json the analysis snapshot
    /loopwork/order_eval.json per-item scores from the paired evaluation
    /loopwork/controls.json follow-up comparisons and timing summaries
    /loopwork/deadlines.json recorded calls for the 16 game prompts
    /loopwork/serving.json remote timings and live game outcomes
    /loopwork/levels.json level completion and shared-server races

Usage: python site/build.py --out build/research-site [--ref <commit>]
Needs only `pygments` and `markdown`. Works from a plain checkout (no .git needed).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import markdown
import system_zero
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import TextLexer, get_lexer_by_name, get_lexer_for_filename
from pygments.util import ClassNotFound

REPO = Path(__file__).resolve().parents[1]
GITHUB = "https://github.com/Diogenesoftoronto/loopwork"
SPACE = "https://huggingface.co/spaces/diogenesoftoronto/loopwork"
SITE = "https://research.notorganic.info"
HOME = "https://notorganic.info"

# Source browser scope: our code and writing, not vendored engines or binary media.
SKIP_DIRS = {
    ".git", ".venv", "__pycache__", ".ruff_cache", ".pytest_cache", "node_modules",
    "build", "competition", "checkpoints", "runs", "runs-rerun", "demos", "space/vendor", "site/snapshot", "site/system_zero", "media/images", "media/video",
    "space/assets", "dashboard/static/vendor", "dashboard/static/brand", "dashboard/export", "__marimo__",
}  # fmt: skip
SKIP_FILES = {"uv.lock"}
TEXT_EXT = {
    ".py", ".js", ".css", ".html", ".md", ".toml", ".json", ".yaml", ".yml", ".typ", ".txt",
    ".sh", ".cfg", ".ini", ".dhall", ".gitignore", ".python-version", "",
}  # fmt: skip
MAX_BYTES = 400_000
LEXER_ALIASES = {".typ": "text", ".dhall": "haskell", "justfile": "make", ".python-version": "text"}


# ---------------------------------------------------------------------------
# Page chrome
# ---------------------------------------------------------------------------

ICONS = {
    "github": '<path d="M8 1.5a6.5 6.5 0 0 0-2.06 12.67c.33.06.44-.14.44-.31v-1.1c-1.8.4-2.18-.87-2.18-.87-.3-.75-.72-.95-.72-.95-.59-.4.04-.4.04-.4.65.05 1 .67 1 .67.58 1 1.52.71 1.89.54.06-.42.23-.71.41-.87-1.44-.16-2.95-.72-2.95-3.2 0-.71.25-1.29.67-1.74-.07-.17-.29-.83.06-1.72 0 0 .55-.18 1.79.66a6.2 6.2 0 0 1 3.26 0c1.24-.84 1.79-.66 1.79-.66.35.89.13 1.55.06 1.72.42.45.67 1.03.67 1.74 0 2.49-1.52 3.04-2.96 3.2.23.2.44.6.44 1.2v1.79c0 .17.11.38.45.31A6.5 6.5 0 0 0 8 1.5Z" fill="currentColor" stroke="none"/>',
    "arrow": '<path d="M4 12 12 4M6 4h6v6"/>',
    "play": '<path d="M5 3.5v9l7-4.5-7-4.5Z" fill="currentColor"/>',
    "doc": '<path d="M4 1.75h5.5L12.5 4.75V14.25H4Z"/><path d="M9.5 1.75v3h3M6 8h4.5M6 10.5h4.5"/>',
    "code": '<path d="M5.5 4.5 2 8l3.5 3.5M10.5 4.5 14 8l-3.5 3.5"/>',
    "chart": '<path d="M2 13.5h12M4 11V7.5M7 11V4.5M10 11V8M13 11V6"/>',
    "share": '<path d="M8 10V2.5M5 5.5l3-3 3 3M3 9v4.5h10V9"/>',
    "space": '<path d="M2.5 4.5h11v8h-11zM5.5 2.5h5"/>',
    "folder": '<path d="M1.75 3.75h4.5l1.5 1.5h6.5v7.5H1.75Z"/>',
    "file": '<path d="M4 1.75h5.5L12.5 4.75V14.25H4Z"/><path d="M9.5 1.75v3h3"/>',
}


def icon(name: str, size: int = 16) -> str:
    return (
        f'<svg class="ic" width="{size}" height="{size}" viewBox="0 0 16 16" fill="none" stroke="currentColor" '
        f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'
    )


def page(*, title: str, description: str, body: str, path: str, active: str = "", extra_head: str = "") -> str:
    canonical = SITE + path
    github = system_zero.SOURCE if active == "system-zero" else GITHUB
    cover = system_zero.COVER if active == "system-zero" else "/assets/og.jpg"
    nav = [
        ("System Zero", "/system-zero/", "system-zero"),
        ("Loopwork", "/loopwork/", "loopwork"),
        ("Arena", "/loopwork/arena/", "arena"),
        ("Dashboard", "/loopwork/dashboard/", "dashboard"),
        ("Code", "/loopwork/code/", "code"),
    ]
    if active == "system-zero":
        nav = [
            ("All projects", "/", "home"),
            ("System Zero", "/system-zero/", "system-zero"),
            ("Perception lab", "/system-zero/lab/", "lab"),
            ("Playground", "/system-zero/playground/", "playground"),
        ]
    links = "".join(
        f'<a href="{href}"{' aria-current="page"' if key == active else ""}>{label}</a>' for label, href, key in nav
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<meta name="description" content="{html.escape(description)}" />
<link rel="canonical" href="{canonical}" />
<meta property="og:type" content="website" />
<meta property="og:title" content="{html.escape(title)}" />
<meta property="og:description" content="{html.escape(description)}" />
<meta property="og:url" content="{canonical}" />
<meta property="og:image" content="{SITE}{cover}" />
<meta name="twitter:card" content="summary_large_image" />
<meta name="theme-color" content="#14251c" />
<link rel="icon" type="image/png" href="/assets/brand/notorganic-icon.png" />
<link rel="apple-touch-icon" href="/assets/brand/notorganic-icon-180.png" />
<link rel="preload" href="/assets/fonts/figtree-latin.woff2" as="font" type="font/woff2" crossorigin />
<link rel="stylesheet" href="/assets/research.css" />
{extra_head}
</head>
<body>
<a class="skip-link" href="#main">Skip to content</a>
<header class="topbar">
  <div class="wrap topbar-inner">
    <a class="wordmark" href="/"><span class="mark" aria-hidden="true"></span><span class="wm-name">Not Organic</span><span class="wm-div" aria-hidden="true"></span><span class="wm-sub">Research</span></a>
    <nav class="topnav" aria-label="Site">{links}<a class="gh" href="{github}" rel="noopener">{icon("github")}<span>GitHub</span></a></nav>
  </div>
</header>
<main id="main">
{body}
</main>
<footer class="footer">
  <div class="wrap footer-inner">
    <a class="wordmark small" href="{HOME}"><span class="mark" aria-hidden="true"></span><span class="wm-name">Not Organic</span></a>
    <p>Open research · <a href="/">All projects</a> · <a href="{github}">Apache-2.0 code on GitHub</a></p>
  </div>
</footer>
</body>
</html>
"""


SPONSORS = [
    ("White Circle", "https://whitecircle.ai", "Organizer · Halo", '<img src="/assets/sponsors/white-circle.svg" alt="White Circle" width="1304" height="198" loading="lazy" />'),
    ("Thinking Machines", "https://thinkingmachines.ai", "Inkling-2-Mini · ft-inkling", '<span class="lockup"><img class="mark-img" src="/assets/sponsors/thinking-machines.png" alt="" width="180" height="180" loading="lazy" /><span class="lockup-name">Thinking Machines</span></span>'),
    ("Modal", "https://modal.com", "Training compute", '<img src="/assets/sponsors/modal.svg" alt="Modal" width="290" height="50" loading="lazy" />'),
    ("Baseten", "https://www.baseten.co", "Decision model endpoints", '<img src="/assets/sponsors/baseten.svg" alt="Baseten" width="1368" height="285" loading="lazy" />'),
    ("Hugging Face", "https://huggingface.co", "Hosting the Space", '<span class="lockup"><img class="mark-img" src="/assets/sponsors/hugging-face.svg" alt="" width="95" height="88" loading="lazy" /><span class="lockup-name">Hugging Face</span></span>'),
    ("AWS", "https://aws.amazon.com", "GPUs that re-run every entry", '<span class="lockup"><span class="lockup-name">AWS</span></span>'),
]  # fmt: skip


def thanks_section() -> str:
    cards = "".join(
        f'<li><a href="{url}" rel="noopener" aria-label="{html.escape(name)}: {html.escape(role)}">{logo}<span class="role">{html.escape(role)}</span></a></li>'
        for name, url, role, logo in SPONSORS
    )
    return f"""<section class="wrap thanks" aria-labelledby="thanks-title">
  <div class="thanks-copy">
    <h2 id="thanks-title">Thank you</h2>
    <p>Loopwork was built for the Halo competition. Thank you to <a href="https://whitecircle.ai">White Circle</a> for Halo and for running it, and to the partners whose models, compute and hosting made these runs possible.</p>
  </div>
  <ul class="sponsors">{cards}</ul>
</section>"""


# ---------------------------------------------------------------------------
# Home and project pages
# ---------------------------------------------------------------------------

def findings(data: dict) -> list[tuple[str, str, str, str]]:
    orders = data["order_eval"]
    mean, native = orders["mean"], orders["3"]
    original = data["controls"]["first"]
    decision = original["decision"]
    return [
        (f"{mean['elastic_pct']:.2f}%", "Across four depths",
         f"Base Inkling scored {mean['base_pct']:.2f}%. A matched adapter trained only at three passes scored {original['fixed']['mean']:.2f}%. Each checkpoint saw the same three answer orders.",
         "Halo adapter · 400 code questions"),
        (f"{native['elastic_pct']:.2f}%", "At the native depth",
         f"At three passes the fixed adapter led with {original['fixed']['pct'][2]:.2f}%, followed by base Inkling at {native['base_pct']:.2f}% and the Halo adapter shown here.",
         "Dialogue controls · three passes"),
        (f"{mean['elastic_always_correct']} / 400", "Correct every time",
         f"The adapter got these questions right at all four depths in all three answer orders. Base Inkling did so on {mean['base_always_correct']} questions.",
         "Exploratory consistency check"),
        (f"{decision['pct'][1]:.2f}%", "Two passes instead of three",
         "A separate adapter trained on decisions beat the three-pass base model on seven of eight repositories using one fewer pass. Both read letters directly.",
         "Decision study · three answer orders"),
    ]


def explore_cards(n_files: int, n_runs: int) -> str:
    cards = [
        ("/loopwork/arena/", "play", "Arena", "Interactive demos and recorded matches illustrate decision making. The arena runs separately from the Inkling evaluation."),
        ("/loopwork/dashboard/", "chart", "Run dashboard", f"Historical snapshot of {n_runs} earlier runs. The paper and JSON files contain the latest results."),
        ("/loopwork/code/", "code", "Source", f"Browse {n_files} files of training, evaluation and arena code, each linked to its line on GitHub."),
        ("/loopwork/results.json", "doc", "Analysis data", "Tables, run IDs, paired comparisons, repository-level differences and uncertainty intervals in JSON."),
        ("/loopwork/order_eval.json", "chart", "Per-question results", "Download the 24 correctness vectors for the paired H200 experiment, with input and adapter checksums."),
        ("/loopwork/controls.json", "chart", "Controls and timing", "Training repeats, paired controls, early exits, CUDA Graphs and request times on one H200."),
        ("/loopwork/deadlines.json", "doc", "Game deadlines", "Check which of the 112 recorded hosted calls returned a correct answer in time for the next tick."),
        (f"{GITHUB}/tree/master/paper/controls", "code", "Raw observations", "Inspect per-question outcomes, cell totals for interrupted runs and request times."),
        ("/loopwork/serving.json", "chart", "Live play and serving", "Check round trips, time to choose a movement, and navigation results by model, depth and game."),
        (f"{GITHUB}/tree/master/paper/serving", "code", "Game traces", "Inspect positions, movement keys, shuffled menus and clocks for every trial."),
        ("https://huggingface.co/datasets/diogenesoftoronto/loopwork-code-eval", "doc", "Code evaluation set", "Get the pinned questions and the portable scoring program used in the competition."),
        (SPACE, "space", "Hugging Face Space", "Read the write-up and explore the demonstrations."),
    ]  # fmt: skip
    items = "".join(
        f'<li><a class="card explore" href="{href}"{' rel="noopener"' if href.startswith("http") else ""}>'
        f'<span class="explore-head">{icon(ic, 18)}<span class="explore-title">{title}</span>{icon("arrow", 14)}</span>'
        f'<span class="explore-body">{desc}</span></a></li>'
        for href, ic, title, desc in cards
    )
    return f'<ul class="explore-grid">{items}</ul>'


def project_page(n_files: int, n_runs: int, data: dict) -> str:
    serving = data["serving"]
    games = []
    for game, name in (("doom","DOOM E1M1"),("quake","Quake III Q3DM1")):
        for location, label in (("colocated","Same host"),("remote","Remote")):
            r = serving[game][location]["elastic"]["2"]
            games.append(
                f'<li><span class="kpi-value">{r["successes"]} / 9</span><span class="kpi-label">{name}</span>'
                f'<p>{r["ready"]["median"]:.1f} ms per move at the median. '
                f'{r["queries"] - r["late"]} of {r["queries"]} choices were ready within 83⅓ ms.</p>'
                f'<span class="kpi-src">{label} · two passes</span></li>'
            )
    results = "".join(
        f'<li><span class="kpi-value">{v}</span><span class="kpi-label">{k}</span><p>{d}</p><span class="kpi-src">{s}</span></li>'
        for v, k, d, s in findings(data)
    )
    body = f"""
<section class="wrap hero">
  <div class="hero-copy">
    <h1>Looping, <em>fast</em> and slow</h1>
    <p class="lede">At three passes, Inkling finished all nine DOOM trials and missed every decision deadline. At two, it met every deadline and failed every trial. We trained an adapter on dialogue alone. At two passes on the game host, it finished all nine with all 451 choices ready within 83⅓ ms.</p>
    <ul class="meta"><li>White Circle Halo 1.3.0</li><li>Track <code>ft-inkling</code></li><li>Inkling-2-Mini, 26.4B looped MoE</li><li>Modal and Baseten</li></ul>
    <div class="actions">
      <a class="btn primary" href="/loopwork/paper.pdf">{icon("doc")}Read the paper</a>
      <a class="btn" href="/loopwork/arena/#quake">{icon("play")}Open the arena</a>
      <a class="btn" href="{GITHUB}" rel="noopener">{icon("github")}View on GitHub</a>
    </div>
  </div>
  <figure class="hero-media">
    <a href="/loopwork/arena/assets/depth.svg"><img src="/loopwork/arena/assets/depth.svg" width="750" height="260" style="width:100%;height:auto" alt="Held-out dialogue loss and code accuracy at one to four passes. All three code accuracy curves peak at three passes." /></a>
    <figcaption>The shaded band marks the native three passes. Left, dialogue loss against a fixed-depth adapter. Right, both adapters and base Inkling on code.</figcaption>
  </figure>
</section>

<section class="wrap block" aria-labelledby="results-title">
  <div class="block-head"><h2 id="results-title">One more pass</h2><p>Inkling-2-Mini normally runs its middle layers three times. On 400 code questions in three answer orders, a fourth pass corrected <strong>28 errors</strong> and introduced <strong>489</strong>. After training on dialogue at several depths, a fourth pass corrected <strong>40</strong> and introduced <strong>145</strong>.</p></div>
  <ul class="kpis">{results}</ul>
  <p>All nine dialogue runs finished training. After a scoring interruption we compared the same 400 questions in one order at one, two and three passes across three training seeds. Varying depth during training added 539 correct choices out of 3,600. The teacher added three more. <a href="/loopwork/controls.json">Check the training runs.</a></p>
</section>

<section class="wrap block" aria-labelledby="clock-title">
  <div class="block-head"><h2 id="clock-title">The game keeps moving</h2><p>Building Keating, our AI tutor, made us wonder when a good decision arrives too late. In DOOM and Quake III, the player holds the last key until the next reply. The controller gets a distance and bearing, four movements and eight seconds to reach a target. We timed each choice against an 83⅓ ms budget. The engine reads that input on its own clock. In the two-pass DOOM run on one host, three replies arrived after the player had reached the goal.</p></div>
  <ul class="kpis">{"".join(games)}</ul>
  <figure class="hero-media" style="max-width:56rem;margin:2rem auto 0">
    <a href="/loopwork/arena/assets/routes.svg"><img src="/loopwork/arena/assets/routes.svg" width="750" height="520" loading="lazy" style="width:100%;height:auto" alt="Position traces for the two-pass Halo adapter over three targets and three menu shuffles on each map, on the same host and over the network." /></a>
    <figcaption>Every two-pass Halo trial. Circles mark the targets. Left, game and model on one H200 host. Right, a local game calling a private Modal worker. <a href="/loopwork/serving.json">View the measurements.</a></figcaption>
  </figure>
</section>

<section class="wrap block" aria-labelledby="level-title">
  <div class="block-head"><h2 id="level-title">Three doors and an exit switch</h2><p>A steering model trained on two-pass Halo choices finished DOOM’s first level in 36.91 seconds on a supplied route, with scripted interactions. We then asked a local copy of Inkling to classify each landmark. One of three menu orders finished. That run took 41.77 seconds of play and 66.86 seconds of CPU time with the game paused. We also raced pairs of steering models for the same pickup in Quake III. <a href="/loopwork/levels.json">Inspect every outcome.</a></p></div>
  <div class="block-head"><h2>Same choices, different scores</h2><p>Four players shared the smaller Loopwork arena model in two Quake III deathmatches. The top two on Arena Gate each chose the same option on every call. The score was 3–2. On two indie games, UNDERRUN and Magnet Blocks, base Inkling met three of six objectives with the game paused during inference. Simple rules using the same menus met five.</p></div>
</section>

<section class="wrap block" aria-labelledby="time-title">
  <div class="block-head"><h2 id="time-title">When to take a third pass</h2><p>A separate decision adapter stopped after two passes on 304 of 400 code questions. The client waited 253.9 ms on average, down from 305.3 ms with three fixed passes. Both got 361 right. The dialogue adapter stopped too rarely to save time on the local test.</p></div>
</section>

<section class="wrap block" aria-labelledby="explore-title">
  <div class="block-head"><h2 id="explore-title">Explore</h2><p>Inspect the measurements, read the code or try the arena.</p></div>
  {explore_cards(n_files, n_runs)}
</section>

{thanks_section()}
"""
    return page(
        title="Loopwork · Not Organic Research",
        description="How an Inkling-2-Mini adapter changes accuracy at one to four passes. Paper, measurements and source code.",
        body=body,
        path="/loopwork/",
        active="loopwork",
    )


def home_page(n_files: int, n_runs: int) -> str:
    body = f"""
<section class="wrap home-hero">
  <h1>Research</h1>
  <p class="lede">Open experiments from Not Organic. Every project ships its code, its run data and a plain-English write-up.</p>
</section>

<section class="wrap projects" aria-label="Projects">
  <a class="card project" href="/system-zero/">
    <img src="{system_zero.COVER}" alt="" width="1200" height="630" />
    <div class="project-copy">
      <span class="project-when">December 2026 · Multimodal perception</span>
      <h2>System Zero <em>and the timing of a hint</em></h2>
      <p>“My brain is buffering” comes up three times. Can small models find the right moment in a lesson and remember what the student meant?</p>
      <span class="project-link">Try the experiment{icon("arrow", 14)}</span>
    </div>
  </a>
  <a class="card project" href="/loopwork/">
    <img src="/assets/og.jpg" alt="Loopwork title card over a Quake III Arena match" width="1200" height="630" />
    <div class="project-copy">
      <span class="project-when">December 2026 · White Circle Halo</span>
      <h2>Loopwork: looping, <em>fast</em> and slow</h2>
      <p>Can a model choose how long to think? We measured code accuracy and response time, then put Inkling-2-Mini in control of live DOOM and Quake III navigation.</p>
      <span class="project-link">Open the project{icon("arrow", 14)}</span>
    </div>
  </a>
</section>

{thanks_section()}
"""
    return page(
        title="Not Organic Research",
        description="Open experiments from Not Organic, with code, run data and write-ups.",
        body=body,
        path="/",
    )


def not_found_page() -> str:
    body = """<section class="wrap home-hero"><h1>Not found</h1><p class="lede">That page isn't here. Browse <a href="/">all research projects</a>.</p></section>"""
    return page(title="Not found · Not Organic Research", description="Page not found.", body=body, path="/404.html")


# ---------------------------------------------------------------------------
# Source browser
# ---------------------------------------------------------------------------


@dataclass
class Node:
    name: str
    path: str  # repo-relative, "" for root
    dirs: dict[str, Node] = field(default_factory=dict)
    files: list[SourceFile] = field(default_factory=list)


@dataclass
class SourceFile:
    path: str
    size: int
    lines: int


def _skipped(rel: str) -> bool:
    parts = rel.split("/")
    return parts[0] == "data" or any("/".join(parts[:i]) in SKIP_DIRS or parts[i - 1] in SKIP_DIRS for i in range(1, len(parts) + 1))


def collect_sources(repo: Path) -> list[SourceFile]:
    out: list[SourceFile] = []
    for root, dirnames, filenames in os.walk(repo):
        rel_root = Path(root).relative_to(repo).as_posix()
        rel_root = "" if rel_root == "." else rel_root
        dirnames[:] = sorted(d for d in dirnames if not _skipped(f"{rel_root}/{d}".lstrip("/")))
        for fn in sorted(filenames):
            rel = f"{rel_root}/{fn}".lstrip("/")
            p = repo / rel
            ext = p.suffix.lower() if p.suffix else ("" if fn not in {".gitignore", ".python-version"} else fn)
            if p.is_symlink() or fn.startswith(".env") or fn in SKIP_FILES or fn.endswith((".min.js", ".min.css")) or (ext not in TEXT_EXT and fn != "justfile"):
                continue
            size = p.stat().st_size
            if size > MAX_BYTES:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            out.append(SourceFile(rel, size, text.count("\n") + (0 if text.endswith("\n") or not text else 1)))
    return out


def build_tree(files: list[SourceFile]) -> Node:
    root = Node("loopwork", "")
    for f in files:
        node = root
        parts = f.path.split("/")
        for i, part in enumerate(parts[:-1]):
            node = node.dirs.setdefault(part, Node(part, "/".join(parts[: i + 1])))
        node.files.append(f)
    return root


def code_url(path: str, is_dir: bool = False) -> str:
    if is_dir:
        return "/loopwork/code/" + (path + "/" if path else "")
    return f"/loopwork/code/{path}.html"


def tree_nav(node: Node, current: str) -> str:
    def walk(n: Node) -> str:
        parts = []
        for name in sorted(n.dirs):
            d = n.dirs[name]
            is_open = current == d.path or current.startswith(d.path + "/")
            parts.append(
                f"<li><details{' open' if is_open else ''}><summary>{icon('folder', 14)}<span>{html.escape(name)}</span></summary>"
                f"<ul>{walk(d)}</ul></details></li>"
            )
        for f in sorted(n.files, key=lambda x: x.path):
            fn = f.path.rsplit("/", 1)[-1]
            cur = ' aria-current="page"' if f.path == current else ""
            parts.append(
                f'<li><a href="{code_url(f.path)}"{cur}>{icon("file", 14)}<span>{html.escape(fn)}</span></a></li>'
            )
        return "".join(parts)

    return f'<nav class="tree" aria-label="Files"><ul>{walk(node)}</ul></nav>'


def breadcrumb(path: str, is_dir: bool) -> str:
    crumbs = [f'<a href="{code_url("", True)}">loopwork</a>']
    parts = [p for p in path.split("/") if p]
    for i, part in enumerate(parts):
        sub = "/".join(parts[: i + 1])
        last = i == len(parts) - 1
        if last:
            crumbs.append(f'<span aria-current="page">{html.escape(part)}</span>')
        else:
            crumbs.append(f'<a href="{code_url(sub, True)}">{html.escape(part)}</a>')
    return '<nav class="crumbs" aria-label="Breadcrumb">' + '<span class="sep">/</span>'.join(crumbs) + "</nav>"


_HREF = re.compile(r'(href|src)="(?![a-zA-Z][a-zA-Z0-9+.\-]*:|/)([^"#:?][^"]*)"')


_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s")


def _loosen_lists(text: str) -> str:
    """GitHub renders a list right after a paragraph line; Python-Markdown needs a blank line first."""
    lines, out, fence = text.split("\n"), [], False
    for line in lines:
        if line.lstrip().startswith("```"):
            fence = not fence
        prev = out[-1] if out else ""
        if (
            not fence
            and _LIST_ITEM.match(line)
            and prev.strip()
            and not _LIST_ITEM.match(prev)
            and not prev.startswith((" ", "\t"))
        ):
            out.append("")
        out.append(line)
    return "\n".join(out)


def render_markdown(text: str, base_dir: str, known: set[str]) -> str:
    out = markdown.markdown(
        _loosen_lists(text), extensions=["tables", "fenced_code", "sane_lists"], output_format="html"
    )

    def fix(m: re.Match[str]) -> str:
        attr, href = m.group(1), m.group(2)
        anchor = ""
        if "#" in href:
            href, anchor = href.split("#", 1)
            anchor = "#" + anchor
        target = os.path.normpath(os.path.join(base_dir, href)).replace("\\", "/").lstrip("./")
        if target in {"paper/figures/depth.svg", "paper/figures/routes.svg"}:
            return f'{attr}="/loopwork/arena/assets/{target.split("/")[-1]}{anchor}"'
        if target in {"paper/paper.pdf", "paper/results.json", "paper/order_eval.json", "paper/controls.json", "paper/deadlines.json", "paper/serving.json", "paper/levels.json", "paper/proposal.pdf"}:
            return f'{attr}="/loopwork/{target.split("/")[-1]}{anchor}"'
        if target in known:
            return f'{attr}="{code_url(target)}{anchor}"'
        if any(k.startswith(target.rstrip("/") + "/") for k in known):
            return f'{attr}="{code_url(target.rstrip("/"), True)}{anchor}"'
        return f'{attr}="{GITHUB}/blob/HEAD/{target}{anchor}"'

    return _HREF.sub(fix, out)


def lexer_for(path: str, text: str):
    name = path.rsplit("/", 1)[-1]
    alias = LEXER_ALIASES.get(name) or LEXER_ALIASES.get(Path(name).suffix)
    if alias:
        return TextLexer() if alias == "text" else get_lexer_by_name(alias)
    try:
        return get_lexer_for_filename(name, text)
    except ClassNotFound:
        return TextLexer()


def code_shell(*, title: str, path: str, is_dir: bool, tree: Node, main: str, actions: str) -> str:
    body = f"""
<div class="wrap code-layout">
  <aside class="code-side">
    <details class="side-toggle" open><summary>Files</summary>{tree_nav(tree, path)}</details>
  </aside>
  <section class="code-main">
    <div class="code-head">{breadcrumb(path, is_dir)}<div class="code-actions">{actions}</div></div>
    {main}
  </section>
</div>"""
    return page(
        title=f"{title} · Loopwork source",
        description=f"{path or 'loopwork'} in the Loopwork repository by Not Organic.",
        body=body,
        path=code_url(path, is_dir),
        active="code",
        extra_head='<script src="/assets/code.js" defer></script>',
    )


def build_code(repo: Path, out: Path, ref: str) -> int:
    files = collect_sources(repo)
    tree = build_tree(files)
    known = {f.path for f in files}
    fmt = HtmlFormatter(cssclass="hl", linenos="table", lineanchors="L", anchorlinenos=True, wrapcode=True)
    blob = f"{GITHUB}/blob/{ref}"

    for f in files:
        text = (repo / f.path).read_text(encoding="utf-8")
        gh = f"{blob}/{f.path}"
        actions = (
            f'<span class="file-meta">{f.lines:,} lines · {f.size / 1024:.1f} KB</span>'
            f'<a class="btn small" href="{gh}" rel="noopener" data-gh="{gh}">{icon("github")}View on GitHub</a>'
        )
        if f.path.endswith(".md"):
            base = f.path.rsplit("/", 1)[0] if "/" in f.path else ""
            main = f'<article class="prose">{render_markdown(text, base, known)}</article>'
        else:
            main = f'<div class="code-view">{highlight(text, lexer_for(f.path, text), fmt)}</div>'
        dest = out / "loopwork" / "code" / f"{f.path}.html"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            code_shell(title=f.path, path=f.path, is_dir=False, tree=tree, main=main, actions=actions), encoding="utf-8"
        )

    def dir_pages(node: Node) -> None:
        rows = []
        for name in sorted(node.dirs):
            d = node.dirs[name]
            count = sum(1 for f in files if f.path.startswith(d.path + "/"))
            rows.append(
                f'<tr><td><a href="{code_url(d.path, True)}">{icon("folder", 14)}{html.escape(name)}/</a></td><td class="num">{count} files</td><td class="num"></td></tr>'
            )
        for f in sorted(node.files, key=lambda x: x.path):
            fn = f.path.rsplit("/", 1)[-1]
            rows.append(
                f'<tr><td><a href="{code_url(f.path)}">{icon("file", 14)}{html.escape(fn)}</a></td><td class="num">{f.lines:,} lines</td><td class="num">{f.size / 1024:.1f} KB</td></tr>'
            )
        listing = f'<table class="listing"><thead><tr><th>Name</th><th class="num">Lines</th><th class="num">Size</th></tr></thead><tbody>{"".join(rows)}</tbody></table>'
        readme = next((f for f in node.files if f.path.rsplit("/", 1)[-1].lower() == "readme.md"), None)
        extra = ""
        if readme:
            base = readme.path.rsplit("/", 1)[0] if "/" in readme.path else ""
            extra = f'<article class="prose readme">{render_markdown((repo / readme.path).read_text(encoding="utf-8"), base, known)}</article>'
        search = ""
        if not node.path:
            index = json.dumps([[f.path, f.lines] for f in files], separators=(",", ":"))
            search = (
                '<div class="search"><label for="file-filter">Find a file</label>'
                '<input id="file-filter" type="search" placeholder="e.g. broadcast, loop_grpo, arena.css" autocomplete="off" spellcheck="false" />'
                f'<ul id="file-results" class="results" hidden></ul><script type="application/json" id="file-index">{index}</script></div>'
            )
        gh = f"{GITHUB}/tree/{ref}/{node.path}" if node.path else f"{GITHUB}/tree/{ref}"
        actions = f'<a class="btn small" href="{gh}" rel="noopener">{icon("github")}View on GitHub</a>'
        main = search + listing + extra
        dest = out / "loopwork" / "code" / node.path / "index.html"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            code_shell(
                title=node.path or "loopwork", path=node.path, is_dir=True, tree=tree, main=main, actions=actions
            ),
            encoding="utf-8",
        )
        for d in node.dirs.values():
            dir_pages(d)

    dir_pages(tree)
    return len(files)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def copy_static(repo: Path, out: Path) -> int:
    assets = out / "assets"
    shutil.copytree(repo / "space" / "vendor" / "fonts", assets / "fonts")
    shutil.copytree(repo / "space" / "assets" / "brand", assets / "brand")
    shutil.copytree(repo / "space" / "assets" / "sponsors", assets / "sponsors")
    shutil.copy2(repo / "site" / "research.css", assets / "research.css")
    shutil.copy2(repo / "site" / "code.js", assets / "code.js")
    og = repo / "space" / "assets" / "media" / "images" / "og-1200x630.jpg"
    if og.exists():
        shutil.copy2(og, assets / "og.jpg")

    proj = out / "loopwork"
    shutil.copytree(
        repo / "space",
        proj / "arena",
        ignore=shutil.ignore_patterns("app.py", "README.md", "__pycache__", "*.pyc"),
    )
    for filename in ("paper.pdf", "results.json", "order_eval.json", "controls.json", "deadlines.json", "serving.json", "levels.json", "proposal.pdf"):
        source = repo / "paper" / filename
        if source.read_bytes() != (proj / "arena/assets" / filename).read_bytes():
            raise ValueError(f"Space has a stale {filename}. Rebuild the paper first.")
        shutil.copy2(source, proj / filename)

    snap = repo / "site" / "snapshot" / "dashboard"
    if any("e9-local-" in path.name for path in (snap / "data/runs").iterdir()):
        raise ValueError("Dashboard contains local evaluation runs. Use the public snapshot.")
    dash = proj / "dashboard"
    shutil.copytree(snap, dash)
    shutil.copytree(
        repo / "dashboard" / "static", dash / "static", ignore=shutil.ignore_patterns("index.html"), dirs_exist_ok=True
    )
    manifest = json.loads((snap / "data" / "manifest.json").read_text(encoding="utf-8"))
    return len(manifest.get("runs", []))


def git_ref(repo: Path) -> str:
    for var in ("RAILWAY_GIT_COMMIT_SHA", "SOURCE_COMMIT", "GIT_COMMIT"):
        if os.environ.get(var):
            return os.environ[var]
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "master"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=REPO)
    ap.add_argument("--out", type=Path, default=REPO / "build" / "research-site")
    ap.add_argument("--ref", default=None, help="commit or branch for GitHub links (default: HEAD)")
    args = ap.parse_args()
    repo, out = args.repo.resolve(), args.out.resolve()
    ref = args.ref or git_ref(repo)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    n_runs = copy_static(repo, out)
    n_files = build_code(repo, out, ref)
    article = system_zero.publish(out, SITE)
    (out / "system-zero/index.html").write_text(
        page(
            title="System Zero · Not Organic Research",
            description="See how a tutor finds a moment in a lesson, recalls a phrase and decides when to help. Try the demos and check the CPU timings.",
            body=article, path=system_zero.BASE, active="system-zero",
        ),
        encoding="utf-8",
    )
    (out / "index.html").write_text(home_page(n_files, n_runs), encoding="utf-8")
    data = json.loads((repo / "paper/results.json").read_text())
    data["controls"] = json.loads((repo / "paper/controls.json").read_text())
    data["serving"] = json.loads((repo / "paper/serving.json").read_text())
    (out / "loopwork" / "index.html").write_text(project_page(n_files, n_runs, data), encoding="utf-8")
    (out / "404.html").write_text(not_found_page(), encoding="utf-8")
    (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {SITE}/sitemap.xml\n", encoding="utf-8")
    urls = ["/", *system_zero.URLS, "/loopwork/", "/loopwork/arena/", "/loopwork/dashboard/", "/loopwork/code/"]
    sitemap = "".join(f"<url><loc>{SITE}{u}</loc></url>" for u in urls)
    (out / "sitemap.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{sitemap}</urlset>\n',
        encoding="utf-8",
    )
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"Built {out} · {n_files} source files · {n_runs} runs · {total / 1e6:.1f} MB · ref {ref[:12]}")


if __name__ == "__main__":
    main()
