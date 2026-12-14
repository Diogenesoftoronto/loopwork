"""Publish System Zero's recorded run without any model or network dependencies."""

import json
import shutil
import zipfile
from html import escape
from pathlib import Path

from .experiment import bundle

BASE = "/system-zero/"
COVER = BASE + "media/cover.jpg"
SOURCE = "https://github.com/Diogenesoftoronto/loopwork/tree/master/site/system_zero/experiment"
ROOT = Path(__file__).resolve().parent
URLS = (BASE, BASE + "lab/", BASE + "playground/")


def measurements(data):
    """Sum the warm stages, including query encoding for both video strategies."""
    audio = data["speech"]["stats"]
    vision = data["vision"]
    route = data["route"]
    words = sum(audio[k]["wall"] for k in ("decode_audio", "vad", "asr"))
    full = words + sum(vision[k]["wall"] for k in ("text", "decode_video", "video", "queries"))
    tied = words + sum(route["stats"][k]["wall"] for k in ("match", "decode_video", "video", "query"))
    ranks = data["fusion"]["ranks"]
    return {
        "words": {"seconds": words, "hits": ranks["words"].count(1)},
        "full": {"seconds": full, "hits": ranks["both"].count(1)},
        "ties": {"seconds": tied, "hits": sum(route["hits"])},
        "queries": len(route["hits"]),
        "encoded": len(route["encoded"]),
        "windows": len(data["speech"]["rows"]),
    }


def archive(dest, data):
    # Only ship known experiment inputs, never local models, user indexes or build caches.
    files = [
        "README.md",
        "LICENSE",
        "System-Zero.mp4",
        "System-Zero.srt",
        "film/audio/voice.wav",
        "bundle.py",
        "distill.py",
        "package.json",
        "test.mjs",
        "ui.test.mjs",
        "lab/README.md",
        "lab/requirements.txt",
        "lab/queries.json",
        "lab/handoff.mjs",
        "lab/test.mjs",
        "lab/out/vectors.npz",
        "lab/ui/index.tpl",
        "lab/ui/style.css",
        "lab/ui/lab.js",
        *(f"lab/out/{key}.json" for key in bundle.RECORDS),
        *(f"lab/out/{name}" for name in bundle.MEDIA),
        *(f"src/{name}" for name in ("main.html", "shell.css", "style.css", "ui.js", "engine.js", "data.js")),
        *(f"assets/{name}" for name in ("icons.json", "sans.woff2", "vectors.bin", "words.json")),
        *(f"assets/{name}-LICENSE.txt" for name in ("BGE", "FONT", "ICONS")),
        *(
            f"lab/{name}.py"
            for name in (
                "check",
                "clipstral",
                "common",
                "fuse",
                "judge",
                "latency",
                "models",
                "physics",
                "prepare-media",
                "route",
                "separate",
                "speech",
                "vision",
                "zero",
            )
        ),
    ]
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as kit:
        for name in files:
            kit.write(bundle.ROOT / name, "System-Zero/" + name)
        kit.writestr("System-Zero/index.html", bundle.playground())
        kit.writestr("System-Zero/Perception-Lab.html", bundle.lab(data))


def hosted_app(document, title, sibling, label, *, site, slug):
    meta = f"""
<link rel="canonical" href="{site}{BASE}{slug}/">
<link rel="icon" href="/assets/brand/notorganic-icon.png">
<meta property="og:title" content="{title} · System Zero">
<meta property="og:image" content="{site}{COVER}">
<style>
.research-nav {{display:flex;justify-content:space-between;align-items:center;
  font:600 14px DM,sans-serif;border-bottom:1px solid var(--border);margin-bottom:6px}}
.research-nav a {{color:#5142c4;text-decoration:none;padding:12px 0}}
.research-nav a:hover {{text-decoration:underline}}
</style>"""
    nav = f"""<div class="research-nav">
<a href="{BASE}">← Research</a><a href="{BASE}{sibling}/">{label} →</a>
</div>"""
    return document.replace("</head>", meta + "</head>").replace('<div class="page">', '<div class="page">' + nav, 1)


def film_navigation():
    """Read the film's WebVTT tracks so chapter jumps and transcript stay in sync."""
    def seconds(clock):
        h, m, s = clock.split(":")
        return round(int(h) * 3600 + int(m) * 60 + float(s), 3)

    def stamp(duration):
        m, s = divmod(int(duration), 60)
        return f"{m}:{s:02}"

    def cues(filename):
        blocks = (ROOT / "media" / filename).read_text(encoding="utf-8").strip().split("\n\n")
        if blocks.pop(0) != "WEBVTT":
            raise ValueError(f"Invalid caption file {filename}")
        for block in blocks:
            interval, *lines = block.splitlines()
            start, end = interval.split(" --> ")
            yield seconds(start), seconds(end), escape(" ".join(lines))

    sections = list(cues("chapters.vtt"))
    subtitles = list(cues("findings.vtt"))
    options = []
    transcript = []
    for number, (start, end, name) in enumerate(sections, 1):
        anchor = f"#film-{number:02}"
        options.append(f'<option value="{start}" data-anchor="{anchor}">{stamp(start)} · {name}</option>')
        lines = [s for t, _, s in subtitles if start <= t < end]
        if not lines:
            raise ValueError(f"Missing captions in chapter {name}")
        transcript.append(f'<h3><a href="{anchor}"><time>{stamp(start)}</time> {name}</a></h3>')
        for i in range(0, len(lines), 4):
            transcript.append("<p>" + " ".join(lines[i:i + 4]) + "</p>")
    return {
        "chapters": "".join(options),
        "chapter_count": len(sections),
        "transcript": "\n    ".join(transcript),
        "runtime": stamp(sections[-1][1]),
    }


def publish(out, site):
    dest = out / "system-zero"
    lab = dest / "lab"
    playground = dest / "playground"
    lab.mkdir(parents=True)
    playground.mkdir()
    shutil.copytree(ROOT / "media", dest / "media")
    for name in bundle.MEDIA:
        shutil.copyfile(bundle.ROOT / "lab/out" / name, lab / name)
    shutil.copyfile(bundle.ROOT / "System-Zero.mp4", dest / "lesson.mp4")

    data = bundle.records()
    (lab / "index.html").write_text(
        hosted_app(bundle.lab(data, hosted=True), "Perception lab", "playground", "Teach a cue", site=site, slug="lab"),
        encoding="utf-8",
    )
    (playground / "index.html").write_text(
        hosted_app(bundle.playground(), "Text playground", "lab", "Perception lab", site=site, slug="playground"),
        encoding="utf-8",
    )
    kit = dest / "system-zero.zip"
    archive(kit, data)

    stats = measurements(data)
    # Leave the embedded JPEG frames in the player and downloadable kit.
    raw = {**data, "physics": {k: v for k, v in data["physics"].items() if k != "frames"}}
    report = {
        "scope": "Eight hand-written searches on one synthetic lesson. One Ryzen 7 5700X, four model threads.",
        "units": "Timing fields are seconds, including chain.samples[].ms. RSS in decimal GB. Positions in metres.",
        "retrieval": stats,
        "records": raw,
    }
    (dest / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    strategies = (("words", "Words alone"), ("ties", "Video on ties"), ("full", "Full index"))
    comparison = "".join(
        f'<li><span>{label}</span><span class="sz-track" aria-hidden="true">'
        f'<span style="width:{100 * stats[key]["seconds"] / stats["full"]["seconds"]:.2f}%"></span></span>'
        f"<strong>{stats[key]['seconds']:.1f} s</strong><span>{stats[key]['hits']}/{stats['queries']} found</span></li>"
        for key, label in strategies
    )
    latency = data["chain"]["latency"]["all"]
    return (
        (ROOT / "article.html")
        .read_text(encoding="utf-8")
        .format(
            **film_navigation(),
            comparison=comparison,
            encoded=stats["encoded"],
            windows=stats["windows"],
            p50=round(latency["p50"] * 1000),
            p95=round(latency["p95"] * 1000),
            source=SOURCE,
            methods=SOURCE.replace("/tree/", "/blob/") + "/lab/README.md",
            kit_mb=round(kit.stat().st_size / 1e6),
        )
    )
