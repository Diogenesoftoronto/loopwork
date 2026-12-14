"""Exercise the network client with local functions only, without an account or GPU."""

import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("live_client")


@pytest.fixture
def data(client, tmp_path, monkeypatch):
    for kind, count, sha in (("bench", 16, "BENCH_SHA"), ("test_real", 400, "ITEMS_SHA")):
        questions = [
            {
                "id": f"item-{i}",
                "q": "q",
                "family": "e7" if kind == "bench" else "realcode",
                "head": f"prompt text {i}",
                "options": ["one", "two", "three", "four"],
                "gold": 1,
            }
            for i in range(count)
        ]
        if kind == "bench":
            questions.insert(0, {"family": "e6"})
        path = tmp_path / f"items_{kind}.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in questions))
        monkeypatch.setattr(client, sha, hashlib.sha256(path.read_bytes()).hexdigest())
    return tmp_path


def test_clock_boundaries_and_ping(client, monkeypatch):
    ticks = iter([10_000_000_000, 10_083_333_334, 10_090_000_000, 10_090_425_061])
    monkeypatch.setattr(client, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks)))
    response = dict(server_ms=62.010004, worker="w", passes=2, choice=1, confidence=0.95, tokens=12)
    result = client.call(lambda _: response, {"prompt": "p", "options": ["a", "b"], "passes": "2-3"})
    assert result["roundtrip_ns"] == 83_333_334 and result["roundtrip_ms"] > 1000 / 12
    assert result["residual_ms"] == pytest.approx(21.32333)
    assert all(result[k] == v for k, v in response.items()) and "roundtrip_ms" not in response
    ping = client.call(lambda _: {"server_ms": 0.002, "worker": "w"}, {"ping": True})
    assert ping["roundtrip_ms"] == 0.425061 and ping["residual_ms"] == pytest.approx(0.423061)


def test_e7_three_passes_over_all_scenarios_and_matched_pings(client, data):
    calls = []

    def rpc(payload):
        calls.append(payload)
        if payload["ping"]:
            return {"server_ms": 0, "worker": "w"}
        return dict(server_ms=0, worker="w", choice=1, passes=payload["passes"], echo=payload)

    rows = client.bench_e7(rpc, data, graph=True)
    assert len(rows) == 16 * 4 * 3 and len(calls) == 2 * len(rows)
    for i, row in enumerate(rows):
        decision, ping = calls[2 * i : 2 * i + 2]
        assert decision["graph"] and not decision["ping"]
        assert ping == {**decision, "ping": True}
        assert decision["options"] == ["one", "two", "three", "four"]
        assert row["worker"] == row["ping_worker"] == "w"
        assert row["repeat"] == i // 64 and row["id"] == f"item-{i // 4 % 16}"
        assert row["correct"] and row["passes"] == row["policy"] == decision["passes"]
        assert row["ping_roundtrip_ms"] == row["ping_roundtrip_ns"] / 1e6
        assert set(row) == {
            "id",
            "q",
            "repeat",
            "policy",
            "passes",
            "correct",
            *client.TIMINGS,
            *("ping_" + t for t in client.TIMINGS),
        }
    orders = [tuple(r["policy"] for r in rows[i : i + 4]) for i in range(0, len(rows), 4)]
    assert len(set(orders)) > 1 and all(sorted(order) == [1, 2, 3, 4] for order in orders)
    assert "prompt text" not in json.dumps(rows, allow_nan=False)


def test_code_keeps_permuted_gold_and_adaptive_depth(client, data):
    queries = []

    def rpc(request):
        if request["ping"]:
            return {"server_ms": 0, "worker": "w"}
        queries.append(request)
        assert not request.get("graph")
        policy = request["passes"]
        depth = (2 if len(queries) % 2 else 3) if policy == "2-3" else policy
        return dict(server_ms=0, worker="w", choice=request["options"].index("two"), passes=depth)

    rows = client.bench_code(rpc, data / "items_test_real.jsonl")
    assert len(rows) == len(queries) == 1200 and all(r["correct"] for r in rows)
    assert queries[0]["options"] == ["two", "four", "one", "three"]
    assert queries[3]["options"] == ["four", "two", "three", "one"]
    assert {r["passes"] for r in rows if r["policy"] == "2-3"} == {2, 3}
    for i in range(400):
        group = rows[3 * i : 3 * i + 3]
        assert {r["policy"] for r in group} == {2, 3, "2-3"}
        assert all(r["id"] == f"item-{i}" and r["q"] == "q" for r in group)
    base = client.bench_code(rpc, data, policies=(3,), limit=2)
    assert [(r["id"], r["passes"]) for r in base] == [("item-0", 3), ("item-1", 3)]


def test_bad_input_stops_before_sending(client, data):
    def unexpected(_):
        pytest.fail("No RPC expected")

    with pytest.raises(ValueError, match="policy"):
        client.bench_e7(unexpected, data, policies=(3, "2-3"), graph=True)
    with pytest.raises(ValueError, match="limit"):
        client.bench_code(unexpected, data, limit=401)
    (data / "items_test_real.jsonl").write_text("other content")
    with pytest.raises(ValueError, match="pinned"):
        client.bench_code(unexpected, data)


@pytest.mark.parametrize("invalid", [{"server_ms": -1}, {"server_ms": float("nan")}, {"choice": 2}, {"passes": 1}])
def test_bad_responses_are_not_counted(client, invalid):
    response = {"server_ms": 0, "worker": "w", "choice": 1, "passes": 3, **invalid}
    with pytest.raises(ValueError):
        client.call(lambda _: response, {"prompt": "p", "options": ["a", "b"], "passes": "2-3"})
