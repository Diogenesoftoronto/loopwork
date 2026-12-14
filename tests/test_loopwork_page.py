"""Check the film and game comparisons against their sources without a network."""

import importlib.util
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "site/loopwork_page"
spec = importlib.util.spec_from_file_location("loopwork_page", PAGE / "__init__.py")
assert spec is not None and spec.loader is not None
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)


def test_film_chapters_and_transcript():
    chapters = list(page.read_track("chapters"))
    captions = list(page.read_track("captions"))
    data = page.film()
    assert data["runtime"] == "17:56"
    assert len(chapters) == data["chapter_count"] == 12
    assert all(a[1] == b[0] for a, b in itertools.pairwise(chapters))
    assert len(captions) == 303
    assert all(line in data["transcript"] for _, _, line in captions)
    for index, image, _ in page.HIGHLIGHTS:
        assert (PAGE / "media" / f"{image}.jpg").is_file()
        assert f'#t={chapters[index - 1][0]}"' in data["stills"]


def test_model_comparisons_cover_recorded_runs():
    source = json.loads((ROOT / "paper/serving.json").read_text())
    table = page.trial_table(source)
    assert table.count("<tbody ") == 16
    assert table.count(" hidden>") == 15
    assert table.count("Not measured") == 4
    for game in page.GAMES:
        for host in page.HOSTS:
            for depth in range(1, 5):
                group = table.split(f'data-run="{game}-{host}-{depth}"')[1].split("</tbody>")[0]
                for name in page.MODELS:
                    row = group.split(f'class="lw-{name}"')[1].split("</tr>")[0]
                    if name not in source[game][host]:
                        assert "Not measured" in row
                        continue
                    record = source[game][host][name][str(depth)]
                    assert f"{record['ready']['median']:.1f} ms" in row
                    assert f"{record['queries'] - record['late']} / {record['queries']}" in row
                    assert f"{record['successes']} / {record['n']}" in row
                    assert row.count("<i class=empty>") == record["n"] - record["successes"]


def test_scoreboard_uses_match_specific_decisions():
    matches = json.loads((ROOT / "paper/levels.json").read_text())["deathmatch"]
    recorded = matches["q3dm1"]
    rendered = page.match_table(recorded)
    assert rendered.count("<tr>") == len(recorded)
    for player in recorded.values():
        assert f"{player['median_ms']:.1f} ms" in rendered
        assert f"{player['slot_counts'][3]} / {player['calls']}" in rendered
    # The other map has scores and timing, but no recorded menu slots.
    assert all(p["slot_counts"] is None for p in matches["q3dm17"].values())
