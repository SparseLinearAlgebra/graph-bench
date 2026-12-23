"""Characterization tests for stats (record building + jsonl roundtrip)."""

import json
import re
import statistics

from graphbench import driver, stats


def test_make_record_ok():
    result = driver.ExecutionResult(warm_up=100.5, times=[50.25, 51.75, 49.0])
    rec = stats.make_record(
        host="h1",
        device="d1",
        tool="spla",
        tool_version="v1",
        algo="bfs",
        graph="bcsstk08",
        result=result,
        params={"num_iterations": 10, "source": 0},
    )
    assert rec["host"] == "h1"
    assert rec["device"] == "d1"
    assert rec["tool"] == "spla"
    assert rec["tool_version"] == "v1"
    assert rec["algo"] == "bfs"
    assert rec["graph"] == "bcsstk08"
    assert rec["params"] == {"num_iterations": 10, "source": 0}
    assert rec["status"] == "ok"
    assert rec["warmup_ms"] == 100.5
    assert rec["avg_ms"] == round((50.25 + 51.75 + 49.0) / 3, 4)
    assert rec["sd_ms"] == round(statistics.stdev([50.25, 51.75, 49.0]), 4)
    assert rec["min_ms"] == 49.0
    assert rec["max_ms"] == 51.75
    assert "error" not in rec
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", rec["ts"])


def test_make_record_error():
    rec = stats.make_record(
        host="h1",
        device="d1",
        tool="spla",
        tool_version=None,
        algo="bfs",
        graph="bcsstk08",
        status="error",
        error="boom",
    )
    assert rec["status"] == "error"
    assert rec["error"] == "boom"
    for field in ("warmup_ms", "avg_ms", "sd_ms", "min_ms", "max_ms"):
        assert field not in rec


def test_load_runs_append_run_roundtrip(tmp_path):
    path = tmp_path / "runs.jsonl"
    rec1 = stats.make_record(
        "h1", "d1", "spla", "v1", "bfs", "bcsstk08", result=driver.ExecutionResult(1.0, [2.0, 3.0])
    )
    rec2 = stats.make_record(
        "h1", "d1", "spla", "v1", "sssp", "bcsstk08", status="error", error="oom"
    )
    stats.append_run(path, rec1)
    stats.append_run(path, rec2)
    assert stats.load_runs(path) == [rec1, rec2]


def test_load_runs_missing_file_is_empty(tmp_path):
    assert stats.load_runs(tmp_path / "absent.jsonl") == []


def test_load_runs_skips_torn_final_line(tmp_path, capsys):
    # A torn final line (e.g. a kill -9 mid-append) must not crash readers;
    # the valid record is kept and the bad line is skipped with a warning.
    path = tmp_path / "runs.jsonl"
    rec = stats.make_record(
        "h1", "d1", "spla", "v1", "bfs", "bcsstk08", result=driver.ExecutionResult(1.0, [2.0, 3.0])
    )
    path.write_text(json.dumps(rec) + "\n" + '{"ts": "2026-01-01T00:00:00Z", "host": "h1"' + "\n")
    assert stats.load_runs(path) == [rec]
    err = capsys.readouterr().err
    assert "line 2" in err
    assert "malformed" in err


def test_load_runs_skips_non_object_json_lines(tmp_path, capsys):
    # Valid JSON that is not an object (e.g. a stray array or number) is
    # malformed for a runs file: warn and skip, like torn lines.
    path = tmp_path / "runs.jsonl"
    rec = stats.make_record(
        "h1", "d1", "spla", "v1", "bfs", "bcsstk08", result=driver.ExecutionResult(1.0, [2.0, 3.0])
    )
    path.write_text(json.dumps(rec) + "\n" + "[1, 2, 3]\n" + "42\n")
    assert stats.load_runs(path) == [rec]
    err = capsys.readouterr().err
    assert "line 2" in err and "non-object" in err
    assert "line 3" in err and "non-object" in err
