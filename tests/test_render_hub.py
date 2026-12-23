"""Tests for render_hub (site landing page from synthetic data files)."""

import json
import re

import pytest

from graphbench import render_hub as rh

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
    },
    {
        "id": "h2",
        "os": "Darwin",
        "cpu": "Apple M1",
        "ram_gib": 16,
        "swap_gib": 0,
        "devices": [
            {"id": "host-cpu", "name": "Host CPU (native)", "vendor": "unknown", "type": "cpu"},
        ],
    },
]


def _rec(host, device, tool, algo, graph, ts="2026-01-01T00:00:00Z"):
    return {
        "ts": ts,
        "host": host,
        "device": device,
        "tool": tool,
        "tool_version": "test",
        "algo": algo,
        "graph": graph,
        "params": {},
        "status": "ok",
        "warmup_ms": 0.0,
        "avg_ms": 10.0,
        "sd_ms": 0.1,
        "min_ms": 9.0,
        "max_ms": 11.0,
    }


@pytest.fixture
def patched(tmp_path, monkeypatch):
    def _patch(hosts=HOSTS, runs=None, raw_runs=None, graphs=("g1", "g2")):
        (tmp_path / "hosts.json").write_text(json.dumps({"hosts": hosts}))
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
        monkeypatch.setattr(rh, "HOSTS_FILE", tmp_path / "hosts.json")
        monkeypatch.setattr(rh, "RUNS_FILE", tmp_path / "runs.jsonl")
        monkeypatch.setattr(rh, "DATASET_FILE", tmp_path / "dataset.json")
        monkeypatch.setattr(rh, "OUT_FILE", tmp_path / "index.html")
        return tmp_path

    return _patch


def data_script(html):
    """The inlined JSON payload of the rendered hub."""
    m = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    assert m, "data script not found"
    return m.group(1)


def test_render_hub_cards_link_to_dashboard_and_docs(patched):
    # The hub deploys at the site root: the dashboard at /dashboard/ and the
    # docs at /docs/, so the cards use relative hrefs.
    d = patched()
    rh.main([])
    html = (d / "index.html").read_text()
    assert '<a class="card" href="dashboard/">\n      <h2>Results dashboard</h2>' in html
    assert '<a class="card" href="docs/">\n      <h2>Documentation</h2>' in html


def test_render_hub_promotes_doctor_preflight(patched):
    # doctor is a local, read-only preflight (it inspects the visitor's
    # machine, so it cannot be run for them from the published page): the
    # hub must tell visitors to run it before `run`.
    d = patched()
    rh.main([])
    html = (d / "index.html").read_text()
    assert "<h3>Check your machine first</h3>" in html
    assert "python3 -m graphbench doctor" in html
    assert "read-only" in html
    assert html.index("python3 -m graphbench doctor") < html.index("python3 -m graphbench run")


def test_render_hub_stats_from_data(patched):
    d = patched(
        runs=[
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1"),
            _rec("h1", "v100", "gunrock", "bfs", "g1"),
            _rec("h2", "host-cpu", "lagraph", "tc", "g2"),
        ]
    )
    rh.main([])
    payload = json.loads(data_script((d / "index.html").read_text()))
    assert payload["hosts"] == 2
    assert payload["devices"] == 3
    assert payload["records"] == 3
    assert payload["graphs"] == 2
    assert payload["generated"]


def test_render_hub_survives_torn_final_line(patched, capsys):
    # A torn final line must not crash the render (stats.load_runs warns
    # and skips it); the valid record is still counted.
    good = _rec("h1", "host-cpu", "lagraph", "bfs", "g1")
    d = patched(raw_runs=json.dumps(good) + "\n" + '{"ts": "2026-01-01T00:00:00Z", "host": "h1"\n')
    rh.main([])
    payload = json.loads(data_script((d / "index.html").read_text()))
    assert payload["records"] == 1
    assert "malformed" in capsys.readouterr().err
