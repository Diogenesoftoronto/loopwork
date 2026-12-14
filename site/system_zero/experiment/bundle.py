"""Build the two portable System Zero demos. Uses only the Python standard library."""

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECORDS = ("speech", "fusion", "physics", "vision", "judge", "handoff", "chain", "separation", "route")
MEDIA = ("demo.webm", "voice-small.mp3", "background-small.mp3", "poster.jpg", "lesson.vtt")


def text(relative):
    return (ROOT / relative).read_text(encoding="utf-8")


def encoded(relative):
    return base64.b64encode((ROOT / relative).read_bytes()).decode("ascii")


def records():
    return {key: json.loads(text(f"lab/out/{key}.json")) for key in RECORDS}


def playground():
    icons = text("assets/icons.json")
    vocabulary = text("assets/words.json")
    script = ";\n".join(
        [
            f"const icons={icons}",
            f"const vocabulary={vocabulary}",
            f"const vectorData='{encoded('assets/vectors.bin')}'",
            *(text(f"src/{name}.js") for name in ("data", "engine", "ui")),
        ]
    )
    credits = "\n".join(text(f"assets/{name}-LICENSE.txt") for name in ("BGE", "FONT", "ICONS"))
    css = text("src/style.css").replace("FONT_DATA", encoded("assets/sans.woff2"))
    return (
        text("src/main.html")
        .replace("/*STYLES*/", css)
        .replace("/*SHELL*/", text("src/shell.css"))
        .replace("/*APP*/", script)
        .replace("<!--CREDITS-->", f'<script type="text/plain" id="licenses">{credits}</script>')
    )


def lab(data, *, hosted=False):
    def source(name, mime):
        if hosted:
            return f"/system-zero/lab/{name}"
        return f"data:{mime};base64,{encoded('lab/out/' + name)}"

    css = text("src/shell.css") + ".page{max-width:1120px;padding-top:14px}:root{color-scheme:light}"
    values = json.dumps(data, separators=(",", ":")).replace("</", r"<\/")
    return (
        text("lab/ui/index.tpl")
        .replace("/*BASE*/", css)
        .replace("/*STYLE*/", text("lab/ui/style.css"))
        .replace("/*LOGIC*/", text("lab/ui/lab.js"))
        .replace("__FONT__", encoded("assets/sans.woff2"))
        .replace("__DATA__", values)
        .replace("__VIDEO__", source("demo.webm", "video/webm"))
        .replace("__FALLBACK__", '<source src="/system-zero/lesson.mp4" type="video/mp4">' if hosted else "")
        .replace("__CAPTIONS__", source("lesson.vtt", "text/vtt"))
        .replace("__VOICE__", source("voice-small.mp3", "audio/mpeg"))
        .replace("__BACK__", source("background-small.mp3", "audio/mpeg"))
        .replace("__POSTER__", source("poster.jpg", "image/jpeg"))
        .replace("</body>", f'<script type="text/plain" id="license">{text("assets/FONT-LICENSE.txt")}</script></body>')
    )


if __name__ == "__main__":
    (ROOT / "index.html").write_text(playground(), encoding="utf-8")
    (ROOT / "Perception-Lab.html").write_text(lab(records()), encoding="utf-8")
