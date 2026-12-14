"""The public Loopwork film, transcript and results, built from the published measurements."""

import json
import shutil
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
MOVIE = "/loopwork/media/loopwork.mp4"
MODELS = {"base": "Base Inkling", "elastic": "Halo adapter", "decision": "Decision adapter"}
GAMES = {"doom": "DOOM", "quake": "Quake III"}
HOSTS = {"colocated": "Same host", "remote": "Remote"}
HIGHLIGHTS = [
    (2, "tutor", "When to give a hint"),
    (4, "loop", "Inside Inkling"),
    (8, "doom", "DOOM · The exit"),
    (10, "quake", "Quake III · Deathmatch"),
    (11, "indie", "The indie games"),
]


def seconds(time):
    hours, minutes, secs = time.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(secs)


def stamp(time):
    minutes, secs = divmod(int(time), 60)
    return f"{minutes:02}:{secs:02}"


def read_track(name):
    blocks = (MEDIA / f"{name}.vtt").read_text(encoding="utf-8").strip().split("\n\n")
    if blocks.pop(0) != "WEBVTT":
        raise ValueError(f"Bad {name} track")
    last = 0
    for block in blocks:
        timing, *lines = block.splitlines()
        begin, end = map(seconds, timing.split(" --> "))
        if not last <= begin < end or not lines:
            raise ValueError(f"Invalid {name} cue at {begin}")
        yield begin, end, escape(" ".join(lines))
        last = end


def film():
    chapters = list(read_track("chapters"))
    captions = list(read_track("captions"))
    if chapters[0][0] or chapters[-1][1] < captions[-1][1]:
        raise ValueError("Film chapters do not cover the transcript")
    options, transcript, highlights = [], [], []

    def link(index, label, cls=""):
        start = chapters[index - 1][0]
        return (
            f'<a class="{cls}" data-chapter="{index}" href="{MOVIE}#t={start}"><time>{stamp(start)}</time>{label}</a>'
        )

    for index, (start, end, title) in enumerate(chapters, 1):
        options.append(f'<option value="{start}">{stamp(start)} · {title}</option>')
        parts = [s for t, _, s in captions if start <= t < end]
        if not parts:
            raise ValueError(f"Missing transcript for {title}")
        transcript.append(f"<section><h3>{link(index, title)}</h3>")
        lines = []
        for part in parts:
            if lines and (part.startswith("[") or (len(lines) >= 3 and lines[-1].endswith((".", "?", "!")))):
                transcript.append("<p>" + " ".join(lines) + "</p>")
                lines = []
            lines.append(part)
        transcript.append("<p>" + " ".join(lines) + "</p></section>")
    for index, image, title in HIGHLIGHTS:
        highlights.append(
            link(
                index,
                f'<img width="640" height="360" src="/loopwork/media/{image}.jpg" alt=""><span>{title}</span>',
                "lw-still",
            )
        )
    return {
        "chapters": "".join(options),
        "transcript": "\n".join(transcript),
        "stills": "\n".join(highlights),
        "runtime": stamp(chapters[-1][1]),
        "chapter_count": len(chapters),
        "movie": MOVIE,
        "deadline_link": link(3, "Watch the DOOM trials", "lw-watch"),
        "training_link": link(5, "See the training method", "lw-watch"),
        "latency_link": link(7, "Watch the timing test", "lw-watch"),
        "doors_link": link(8, "Watch the level attempt", "lw-watch"),
        "match_link": link(10, "Watch the match", "lw-watch"),
        "indie_link": link(11, "Watch both games", "lw-watch"),
    }


def trial_table(serving):
    # The co-located Quake decision-adapter run was never recorded.
    groups = []
    for game, game_label in GAMES.items():
        for host, host_label in HOSTS.items():
            runs = serving[game][host]
            for depth in range(1, 5):
                key = f"{game}-{host}-{depth}"
                label = f"{game_label} · {host_label} · {depth} pass{'es' if depth > 1 else ''}"
                hidden = "" if key == "doom-colocated-2" else " hidden"
                groups.append(f'<tbody data-run="{key}" aria-label="{label}"{hidden}>')
                for model, title in MODELS.items():
                    row = runs.get(model, {}).get(str(depth))
                    groups.append(f'<tr class="lw-{model}"><th scope="row">{title}</th>')
                    if row is None:
                        groups.append('<td colspan="3" class="lw-missing">Not measured for this setup</td></tr>')
                        continue
                    median = row["ready"]["median"]
                    done, trials = row["successes"], row["n"]
                    ontime, calls = row["queries"] - row["late"], row["queries"]
                    # A common 0 to 200 ms axis makes changes in hosting and depth comparable.
                    if not 0 <= median <= 200 or not 0 <= ontime <= calls or not 0 <= done <= trials:
                        raise ValueError(f"Unexpected trial record for {key} {title}")
                    dots = "".join(f"<i{'' if i < done else ' class=empty'}></i>" for i in range(trials))
                    groups.append(
                        f'<td data-label="Median reply"><span class="lw-speed"><b>{median:.1f} ms</b>'
                        f'<span class="lw-track" aria-hidden="true"><i style="width:{median / 2:.3f}%"></i></span></span></td>'
                        f'<td data-label="On time">{ontime:,} / {calls:,}</td>'
                        f'<td data-label="Targets reached"><span class="lw-reached"><b>{done} / {trials}</b>'
                        f'<span aria-hidden="true">{dots}</span></span></td></tr>'
                    )
                groups.append("</tbody>")
    return "\n".join(groups)


def accuracy_table(first):
    rows = []
    for key, name in (("base", "Base Inkling"), ("fixed", "Fixed at three"), ("elastic", "Halo adapter")):
        values = first[key]["pct"]
        cells = "".join(
            f'<td data-pass="{depth}"><span>{value:.2f}%</span><i aria-hidden="true" style="width:{value:.3f}%"></i></td>'
            for depth, value in enumerate(values, 1)
        )
        rows.append(
            f'<tr class="lw-{key}"><th scope="row">{name}</th>{cells}<td data-pass="Mean">{first[key]["mean"]:.2f}%</td></tr>'
        )
    return "".join(rows)


def match_table(players):
    rows = []
    for player, name in (("auto", "Auto"), ("k1", "One pass"), ("k3", "Three passes"), ("k4", "Four passes")):
        result = players[f"loopwork-{player}"]
        rows.append(
            f'<tr><th scope="row">{name}</th><td>{result["score"]}</td><td>{result["median_ms"]:.1f} ms</td>'
            f"<td>{result['slot_counts'][3]} / {result['calls']}</td></tr>"
        )
    return "".join(rows)


def publish(repo, out, icon, explore, thanks):
    def read(name):
        return json.loads((repo / "paper" / f"{name}.json").read_text(encoding="utf-8"))

    target = out / "loopwork"
    for asset in ("film.js", "page.css"):
        shutil.copy2(ROOT / asset, target / asset)
    shutil.copytree(MEDIA, target / "media")
    if not (target / "media" / "loopwork.mp4").is_file():
        raise FileNotFoundError(MOVIE)
    data, serving, levels = read("results"), read("serving"), read("levels")
    first = read("controls")["first"]
    players = levels["deathmatch"]["q3dm1"]
    bench = serving["bench"]["elastic"]["2"]
    door = levels["local"]["label-43"]
    code = serving["code"]["decision"]
    intro = serving["doom"]["colocated"]
    return (
        (ROOT / "article.html")
        .read_text(encoding="utf-8")
        .format(
            **film(),
            play=icon("play", 32),
            document=icon("doc"),
            arrow=icon("arrow"),
            explore=explore,
            thanks=thanks,
            games=trial_table(serving),
            accuracy=accuracy_table(first),
            fast=intro["base"]["2"],
            adapted=intro["elastic"]["2"],
            mean=data["order_eval"]["mean"],
            first=first,
            bench=bench,
            exits=code["2-3"],
            fixed=code["3"],
            players=match_table(players),
            selected=sum(p["slot_counts"][3] for p in players.values()),
            calls=sum(p["calls"] for p in players.values()),
            door=door,
            exit=levels["doom"]["elastic-2/3"]["exit_s"],
            gains=first["decision"]["pct"][1],
            indie={
                model: sum(
                    run["success"] for game in ("underrun", "magnet_blocks") for run in levels[game][model].values()
                )
                for model in ("inkling", "rule")
            },
        )
    )
