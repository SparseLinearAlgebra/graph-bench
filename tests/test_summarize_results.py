"""Tests for summarize_results (markdown summary of runs.jsonl)."""

import json

import pytest

from graphbench import summarize_results as sr

HOSTS = [
    {
        "id": "h1",
        "devices": [
            {"id": "host-cpu", "type": "cpu"},
            {"id": "v100", "type": "gpu", "cores": 100},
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
def patched_paths(tmp_path, monkeypatch):
    """Point summarize_results at synthetic data files in tmp_path."""

    def _patch(hosts, runs, graphs=("g1",)):
        (tmp_path / "hosts.json").write_text(json.dumps({"hosts": hosts}))
        lines = [json.dumps(r) for r in runs]
        (tmp_path / "runs.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))
        (tmp_path / "dataset.json").write_text(
            json.dumps({"graphs": [{"source-file": f"{g}.mtx", "size": "1 1 100"} for g in graphs]})
        )
        monkeypatch.setattr(sr, "HOSTS_FILE", tmp_path / "hosts.json")
        monkeypatch.setattr(sr, "RUNS_FILE", tmp_path / "runs.jsonl")
        monkeypatch.setattr(sr, "DATASET_FILE", tmp_path / "dataset.json")
        return tmp_path

    return _patch


def test_summarize_survives_zero_avg_record(patched_paths, capsys):
    # A zero-meaningful timing on the spla (denominator) side must not raise
    # ZeroDivisionError; the graph is skipped in the speedup section.
    patched_paths(
        HOSTS,
        [
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1", avg_ms=10.0),
            _rec("h1", "v100", "spla", "bfs", "g1", avg_ms=0.0),
        ],
    )
    sr.main([])
    out = capsys.readouterr().out
    assert "| h1 | v100 | bfs |" not in out


def test_summarize_survives_zero_avg_gunrock_denominator(patched_paths, capsys):
    patched_paths(
        HOSTS,
        [
            _rec("h1", "v100", "spla", "bfs", "g1", avg_ms=0.0),
            _rec("h1", "v100", "gunrock", "bfs", "g1", avg_ms=5.0),
        ],
    )
    sr.main([])
    out = capsys.readouterr().out
    assert "| h1 | v100 | bfs |" not in out


def test_coverage_cell_shows_skipped(patched_paths, capsys):
    # A host that skipped infeasible graphs must not show identical
    # coverage to one that ran them: the cell and totals carry the skip.
    patched_paths(
        HOSTS,
        [
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1"),
            _rec("h1", "host-cpu", "lagraph", "sssp", "g1", status="skipped", error="infeasible"),
        ],
    )
    sr.main([])
    out = capsys.readouterr().out
    assert (
        "| host | device | tool | bfs | sssp | pr | tc | total ok | total err | total skip |" in out
    )
    assert "| h1 | host-cpu | lagraph | 1/0 | 0/0/1 | 0/0 | 0/0 | 1 | 0 | 1 |" in out


def test_coverage_cell_without_skip_has_no_third_component(patched_paths, capsys):
    patched_paths(
        HOSTS,
        [
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1"),
            _rec("h1", "host-cpu", "lagraph", "sssp", "g1", status="error", error="oom"),
        ],
    )
    sr.main([])
    out = capsys.readouterr().out
    assert "| h1 | host-cpu | lagraph | 1/0 | 0/1 | 0/0 | 0/0 | 1 | 1 | 0 |" in out


def test_gpu_section_excludes_pocl_cpu(patched_paths, capsys):
    # pocl-cpu is a CPU device: its spla records must not appear under the
    # 'gpu' column of the GPU-vs-CPU speedup section.
    hosts = [
        {
            "id": "h1",
            "devices": [
                {"id": "host-cpu", "type": "cpu"},
                {"id": "pocl-cpu", "type": "cpu"},
                {"id": "v100", "type": "gpu", "cores": 100},
            ],
        }
    ]
    patched_paths(
        hosts,
        [
            _rec("h1", "host-cpu", "lagraph", "bfs", "g1", avg_ms=10.0),
            _rec("h1", "pocl-cpu", "spla", "bfs", "g1", avg_ms=5.0),
            _rec("h1", "v100", "spla", "bfs", "g1", avg_ms=2.0),
        ],
    )
    sr.main([])
    out = capsys.readouterr().out
    section = out.split("## spla-on-GPU vs lagraph-on-CPU")[1].split("## spla vs gunrock")[0]
    assert "pocl-cpu" not in section
    assert "| h1 | v100 | bfs |" in section


def test_summarize_survives_torn_final_line(patched_paths, capsys):
    # A torn final line must not crash the summary (stats.load_runs warns
    # and skips it); the valid record is still summarized.
    d = patched_paths(
        HOSTS,
        [_rec("h1", "host-cpu", "lagraph", "bfs", "g1", avg_ms=10.0)],
    )
    (d / "runs.jsonl").write_text(
        (d / "runs.jsonl").read_text() + '{"ts": "2026-01-01T00:00:00Z", "host": "h1"\n'
    )
    sr.main([])
    captured = capsys.readouterr()
    assert "| h1 | host-cpu | lagraph |" in captured.out
    assert "malformed" in captured.err
