"""Tests for render_dashboard (HTML emission from synthetic data files)."""

import json
import re

import pytest

from graphbench import render_dashboard as rd

HOSTS = [
    {
        "id": "h1",
        "os": "Linux",
        "cpu": "Test CPU",
        "ram_gib": 16,
        "swap_gib": 0,
        "devices": [
            {"id": "host-cpu", "name": "Host CPU (native)", "vendor": "unknown", "type": "cpu"},
            {
                "id": "v100",
                "name": "V100",
                "vendor": "nvidia",
                "type": "gpu",
                "label": "NVIDIA Tesla V100",
                "cores": 5120,
                "opencl": {"platform": 0, "device": 0},
            },
        ],
    }
]


def _rec(
    host, device, tool, algo, graph, status="ok", avg_ms=10.0, ts="2026-01-01T00:00:00Z", error=None
):
    r = {
        "ts": ts,
        "host": host,
        "device": device,
        "tool": tool,
        "algo": algo,
        "graph": graph,
        "status": status,
    }
    if status == "ok":
        r.update({"warmup_ms": 1.0, "avg_ms": avg_ms, "sd_ms": 0.1, "min_ms": 1.0, "max_ms": 2.0})
    else:
        r["error"] = error or "reason"
    return r


@pytest.fixture()
def patched(tmp_path, monkeypatch):
    """Point render_dashboard at synthetic data files in tmp_path."""

    def _patch(hosts=None, runs=None, raw_runs=None, graphs=("g1",)):
        (tmp_path / "hosts.json").write_text(
            json.dumps({"hosts": hosts if hosts is not None else HOSTS})
        )
        if raw_runs is not None:
            (tmp_path / "runs.jsonl").write_text(raw_runs)
        else:
            lines = [json.dumps(r) for r in (runs or [])]
            (tmp_path / "runs.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))
        (tmp_path / "dataset.json").write_text(
            json.dumps(
                {
                    "graphs": [
                        {"source-file": f"{g}.mtx", "type": "unordered", "size": "10 10 100"}
                        for g in graphs
                    ]
                }
            )
        )
        monkeypatch.setattr(rd, "HOSTS_FILE", tmp_path / "hosts.json")
        monkeypatch.setattr(rd, "RUNS_FILE", tmp_path / "runs.jsonl")
        monkeypatch.setattr(rd, "DATASET_FILE", tmp_path / "dataset.json")
        monkeypatch.setattr(rd, "OUT_FILE", tmp_path / "index.html")
        return tmp_path

    return _patch


def data_script(html):
    """The inlined JSON payload of the rendered dashboard."""
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    assert m, "data script not found"
    return m.group(1)


def test_render_dashboard_survives_torn_final_line(patched, capsys):
    # A torn final line must not crash the render (stats.load_runs warns
    # and skips it); the valid record is still in the payload.
    good = _rec("h1", "host-cpu", "lagraph", "bfs", "g1")
    d = patched(raw_runs=json.dumps(good) + "\n" + '{"ts": "2026-01-01T00:00:00Z", "host": "h1"\n')
    rd.main([])
    payload = json.loads(data_script((d / "index.html").read_text()))
    assert len(payload["runs"]) == 1
    err = capsys.readouterr().err
    assert "malformed" in err


def test_render_dashboard_survives_non_object_json_line(patched, capsys):
    good = _rec("h1", "host-cpu", "lagraph", "bfs", "g1")
    d = patched(raw_runs=json.dumps(good) + "\n" + "[1, 2, 3]\n")
    rd.main([])
    payload = json.loads(data_script((d / "index.html").read_text()))
    assert len(payload["runs"]) == 1
    err = capsys.readouterr().err
    assert "non-object" in err
