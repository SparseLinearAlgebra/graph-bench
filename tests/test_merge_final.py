"""Characterization tests for merge_final.dedupe."""

from graphbench import merge_final


def _rec(ts, status, **overrides):
    rec = {
        "ts": ts,
        "host": "h",
        "device": "d",
        "tool": "t",
        "algo": "a",
        "graph": "g",
        "status": status,
    }
    rec.update(overrides)
    return rec


def test_dedupe_ok_beats_later_error():
    ok = _rec("2026-01-01T00:00:00Z", "ok")
    err = _rec("2026-01-02T00:00:00Z", "error")
    kept, dropped = merge_final.dedupe([ok, err])
    assert kept == [ok]
    assert dropped == 1


def test_dedupe_latest_ts_wins():
    old = _rec("2026-01-01T00:00:00Z", "ok")
    new = _rec("2026-01-02T00:00:00Z", "ok")
    kept, dropped = merge_final.dedupe([old, new])
    assert kept == [new]
    assert dropped == 1


def test_dedupe_distinct_keys_all_kept():
    a = _rec("2026-01-01T00:00:00Z", "ok")
    b = _rec("2026-01-01T00:00:00Z", "ok", graph="g2")
    kept, dropped = merge_final.dedupe([a, b])
    assert sorted(kept, key=lambda r: r["graph"]) == [a, b]
    assert dropped == 0
