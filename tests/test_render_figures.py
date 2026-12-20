"""Tests for render_figures data logic (pure stdlib; no matplotlib needed)."""

from graphbench import render_figures as rf


def _rec(host, dev, tool, algo, graph, avg_ms, ts="2026-01-01T00:00:00Z"):
    return (
        (host, dev, tool, algo, graph),
        {
            "host": host,
            "device": dev,
            "tool": tool,
            "algo": algo,
            "graph": graph,
            "status": "ok",
            "avg_ms": avg_ms,
            "ts": ts,
        },
    )


BASE_KEY = ("h1", "host-cpu", "lagraph", "bfs")


def test_speedup_series_normal():
    rec = dict(
        [
            _rec("h1", "v100", "spla", "bfs", "g1", 2.0),
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1", 10.0),
        ]
    )
    assert rf.speedup_series(rec, "h1", "v100", "spla", "bfs", ["g1"], BASE_KEY) == [5.0]


def test_speedup_series_zero_avg_measured_is_skipped():
    # A zero-meaningful timing on the measured side must not raise
    # ZeroDivisionError; the graph is skipped (None).
    rec = dict(
        [
            _rec("h1", "v100", "spla", "bfs", "g1", 0.0),
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1", 10.0),
        ]
    )
    assert rf.speedup_series(rec, "h1", "v100", "spla", "bfs", ["g1"], BASE_KEY) == [None]


def test_speedup_series_zero_avg_baseline_is_skipped():
    rec = dict(
        [
            _rec("h1", "v100", "spla", "bfs", "g1", 2.0),
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1", 0.0),
        ]
    )
    assert rf.speedup_series(rec, "h1", "v100", "spla", "bfs", ["g1"], BASE_KEY) == [None]


def test_speedup_series_missing_records_are_skipped():
    rec = dict([_rec("h1", "v100", "spla", "bfs", "g1", 2.0)])
    assert rf.speedup_series(rec, "h1", "v100", "spla", "bfs", ["g1"], BASE_KEY) == [None]
