"""Tests for render_figures data logic (pure stdlib; no matplotlib needed)."""

import json

import pytest

from graphbench import render_figures as rf

HOSTS = [
    {
        "id": "h1",
        "devices": [
            {"id": "host-cpu", "type": "cpu"},
            {"id": "pocl-cpu", "type": "cpu", "opencl": {"platform": 0, "device": 1}},
            {"id": "v100", "type": "gpu", "cores": 5120, "opencl": {"platform": 0, "device": 0}},
        ],
    }
]


def _write_data(tmp_path, monkeypatch, runs, hosts=None, graphs=("g1",)):
    """Point render_figures at synthetic data files in tmp_path."""
    (tmp_path / "hosts.json").write_text(
        json.dumps({"hosts": hosts if hosts is not None else HOSTS})
    )
    lines = [json.dumps(r) for r in runs]
    (tmp_path / "runs.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))
    (tmp_path / "dataset.json").write_text(
        json.dumps({"graphs": [{"source-file": f"{g}.mtx", "size": "1 1 100"} for g in graphs]})
    )
    monkeypatch.setattr(rf, "HOSTS_FILE", tmp_path / "hosts.json")
    monkeypatch.setattr(rf, "RUNS_FILE", tmp_path / "runs.jsonl")
    monkeypatch.setattr(rf, "DATASET_FILE", tmp_path / "dataset.json")
    return tmp_path


def _rec_dict(host, dev, tool, algo, graph, avg_ms, ts="2026-01-01T00:00:00Z"):
    return {
        "ts": ts,
        "host": host,
        "device": dev,
        "tool": tool,
        "algo": algo,
        "graph": graph,
        "status": "ok",
        "avg_ms": avg_ms,
    }


def _rec(host, dev, tool, algo, graph, avg_ms, ts="2026-01-01T00:00:00Z"):
    return ((host, dev, tool, algo, graph), _rec_dict(host, dev, tool, algo, graph, avg_ms, ts))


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


def test_pick_host_single_host():
    rec = dict([_rec("h1", "vega8", "spla", "bfs", "g1", 2.0)])
    assert rf.pick_host_for_device(rec, "vega8") == ("h1", "vega8")


def test_pick_host_no_records():
    assert rf.pick_host_for_device({}, "vega8") is None


def test_pick_host_multi_host_most_records_wins(capsys):
    rec = dict(
        [
            _rec("ha", "vega8", "spla", "bfs", "g1", 2.0),
            _rec("ha", "vega8", "spla", "sssp", "g1", 2.0),
            _rec("hb", "vega8", "spla", "bfs", "g1", 2.0),
        ]
    )
    assert rf.pick_host_for_device(rec, "vega8") == ("ha", "vega8")
    err = capsys.readouterr().err
    assert "warning" in err and "vega8" in err and "'ha'" in err and "hb" in err


def test_pick_host_multi_host_tie_breaks_lexicographically(capsys):
    rec = dict(
        [
            _rec("hb", "vega8", "spla", "bfs", "g1", 2.0),
            _rec("ha", "vega8", "spla", "bfs", "g1", 2.0),
        ]
    )
    assert rf.pick_host_for_device(rec, "vega8") == ("ha", "vega8")
    assert "warning" in capsys.readouterr().err


def test_gpu_pairs_multi_host_device_not_dropped(capsys):
    # A device with spla ok records on two hosts used to vanish from the
    # scalability figure with no warning; it must be picked deterministically.
    rec = dict(
        [
            _rec("ha", "vega8", "spla", "bfs", "g1", 2.0),
            _rec("hb", "vega8", "spla", "bfs", "g1", 2.0),
            _rec("h1", "v100", "spla", "bfs", "g1", 2.0),
        ]
    )
    pairs = rf.gpu_pairs(rec)
    assert ("ha", "vega8") in pairs
    assert ("h1", "v100") in pairs
    assert "warning" in capsys.readouterr().err


@pytest.mark.parametrize("formats_arg", ["", ","])
def test_main_empty_formats_errors(tmp_path, monkeypatch, formats_arg):
    # '--formats ""' (or ',') used to exit 0 and write nothing; it must be
    # a usage error.
    _write_data(tmp_path, monkeypatch, [])
    with pytest.raises(SystemExit) as exc:
        rf.main(["--outdir", str(tmp_path / "figs"), "--formats", formats_arg])
    assert exc.value.code == 2


def test_main_empty_common_set_exits_without_writing(tmp_path, monkeypatch, capsys):
    # A host without ok records on the required platforms must not produce
    # three empty figures: error + non-zero exit, nothing written.
    _write_data(
        tmp_path,
        monkeypatch,
        [_rec_dict("h1", "v100", "spla", "bfs", "g1", 2.0)],  # no lagraph records
    )
    monkeypatch.setattr(rf, "HAS_FIGURES_EXTRA", True)
    outdir = tmp_path / "figs"
    with pytest.raises(SystemExit) as exc:
        rf.main(["--outdir", str(outdir), "--host", "h1"])
    assert exc.value.code != 0
    written = list(outdir.iterdir()) if outdir.exists() else []
    assert written == []
    err = capsys.readouterr().err
    assert "refusing to write empty figures" in err
    assert "'h1'" in err
