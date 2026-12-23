"""Unit tests for smoke (capability probe bookkeeping + floor evaluation).

Pure functions only: no hardware, no network, no subprocesses.
"""

import json

import pytest

from graphbench import benchmark, collect, config, run, smoke


def _exp(floor, graphs=("synth1k",)):
    return {"runner": "test", "graphs": list(graphs), "floor": floor}


# --- opencl bootstrap ---------------------------------------------------------


def test_bootstrap_opencl_persists_to_registry(tmp_path, monkeypatch):
    # First run on a runner whose committed entry lacks opencl indices:
    # bootstrap fills them in and saves the host back to hosts.json.
    hosts_file = tmp_path / "hosts.json"
    host = {
        "id": "runner",
        "devices": [
            {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"},
        ],
    }
    hosts_file.write_text(json.dumps({"hosts": [dict(host)]}))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    mapping = [
        {
            "platform": 0,
            "name": "NVIDIA CUDA",
            "devices": [{"device": 0, "name": "GeForce GT 1030", "vendor": "nvidia"}],
        }
    ]
    populated = smoke.bootstrap_opencl(host, mapping)
    assert populated == ["gt1030"]
    saved = json.loads(hosts_file.read_text())["hosts"][0]
    assert saved["devices"][1]["opencl"] == {"platform": 0, "device": 0}


def test_bootstrap_opencl_noop_when_complete(tmp_path, monkeypatch):
    hosts_file = tmp_path / "hosts.json"
    host = {
        "id": "runner",
        "devices": [
            {
                "id": "gt1030",
                "vendor": "nvidia",
                "type": "gpu",
                "name": "NVIDIA GeForce GT 1030",
                "opencl": {"platform": 0, "device": 0},
            }
        ],
    }
    hosts_file.write_text(json.dumps({"hosts": [dict(host)]}))
    before = hosts_file.read_text()
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    assert smoke.bootstrap_opencl(host, []) == []
    assert hosts_file.read_text() == before  # untouched


# --- expectations ------------------------------------------------------------


def test_load_committed_expectations():
    exp = smoke.load_expectations()
    assert exp["runner"] == "jbLabSelfHostedCI"
    assert exp["graphs"] == ["synth1k", "synth10k"]
    floor = smoke.floor_cells(exp)
    assert ("spla", "gt1030") in floor
    assert ("spla", "rx6750xt") in floor
    assert ("spla", "pocl-cpu") in floor
    assert ("gunrock", "gt1030") in floor  # CUDA backend
    assert ("gunrock", "rx6750xt") in floor  # HIP backend
    assert ("lagraph", "host-cpu") in floor
    assert len(floor) == 6


def test_load_expectations_custom_path(tmp_path):
    p = tmp_path / "exp.json"
    p.write_text(json.dumps(_exp([{"tool": "lagraph", "device": "host-cpu"}])))
    exp = smoke.load_expectations(p)
    assert smoke.floor_cells(exp) == {("lagraph", "host-cpu")}


def test_floor_cells_empty():
    assert smoke.floor_cells({"graphs": ["synth1k"], "floor": []}) == set()


def test_unknown_graph_in_expectations_exits_clearly(tmp_path):
    # A typo'd graph id must give a clear error, not a raw KeyError.
    p = tmp_path / "exp.json"
    p.write_text(json.dumps({"runner": "t", "graphs": ["synth1kk"], "floor": []}))
    with pytest.raises(SystemExit) as exc:
        smoke.main(["--expectations", str(p)])
    assert "synth1kk" in str(exc.value)


# --- bench status ------------------------------------------------------------


def _rec(tool, device, status, algo="bfs", graph="synth1k"):
    return {"tool": tool, "device": device, "status": status, "algo": algo, "graph": graph}


def test_bench_status_ok_beats_error():
    recs = [
        _rec("spla", "gt1030", "error"),
        _rec("spla", "gt1030", "ok"),
        _rec("gunrock", "gt1030", "error"),
    ]
    assert smoke.bench_status(recs) == {
        ("spla", "gt1030"): "ok",
        ("gunrock", "gt1030"): "error",
    }


def test_bench_status_empty():
    assert smoke.bench_status([]) == {}


# --- verify aggregation -------------------------------------------------------


def test_aggregate_verify_fail_dominates():
    assert smoke.aggregate_verify([("PASS", ""), ("FAIL", "boom")]) == "FAIL"


def test_aggregate_verify_pass_if_any():
    assert smoke.aggregate_verify([("SKIP", "no binary"), ("PASS", "")]) == "PASS"
    assert smoke.aggregate_verify([("WARN", "x"), ("PASS", "")]) == "PASS"


def test_aggregate_verify_warn_over_skip():
    assert smoke.aggregate_verify([("SKIP", "x"), ("WARN", "y")]) == "WARN"
    assert smoke.aggregate_verify([("SKIP", "x")]) == "SKIP"


def test_aggregate_verify_empty():
    assert smoke.aggregate_verify([]) is None


# --- floor evaluation ----------------------------------------------------------


def test_evaluate_floor_met():
    exp = _exp([{"tool": "spla", "device": "gt1030"}, {"tool": "lagraph", "device": "host-cpu"}])
    cells = {
        ("spla", "gt1030"): {"bench": "ok", "verify": "PASS"},
        ("lagraph", "host-cpu"): {"bench": "ok", "verify": "PASS"},
    }
    failures, warnings = smoke.evaluate(cells, exp)
    assert failures == []
    assert warnings == []


def test_evaluate_floor_missing_cell():
    exp = _exp([{"tool": "spla", "device": "gt1030"}])
    failures, _ = smoke.evaluate({}, exp)
    assert len(failures) == 1
    assert "spla/gt1030" in failures[0]


def test_evaluate_floor_bench_error():
    exp = _exp([{"tool": "spla", "device": "gt1030"}])
    cells = {("spla", "gt1030"): {"bench": "error", "verify": None}}
    failures, _ = smoke.evaluate(cells, exp)
    assert len(failures) == 1
    assert "bench error" in failures[0]


def test_evaluate_floor_verify_fail():
    exp = _exp([{"tool": "spla", "device": "gt1030"}])
    cells = {("spla", "gt1030"): {"bench": "ok", "verify": "FAIL"}}
    failures, _ = smoke.evaluate(cells, exp)
    assert len(failures) == 1
    assert "verify FAIL" in failures[0]


def test_evaluate_floor_verify_not_pass():
    # A standard (unpatched) lagraph build yields WARN, not PASS: the floor
    # is not met.
    exp = _exp([{"tool": "lagraph", "device": "host-cpu"}])
    cells = {("lagraph", "host-cpu"): {"bench": "ok", "verify": "WARN"}}
    failures, _ = smoke.evaluate(cells, exp)
    assert len(failures) == 1
    assert "WARN" in failures[0]


def test_evaluate_non_floor_error_warns_only():
    exp = _exp([{"tool": "spla", "device": "gt1030"}])
    cells = {
        ("spla", "gt1030"): {"bench": "ok", "verify": "PASS"},
        ("gunrock", "rx6750xt"): {"bench": "error", "verify": None},
    }
    failures, warnings = smoke.evaluate(cells, exp)
    assert failures == []
    assert len(warnings) == 1
    assert "gunrock/rx6750xt" in warnings[0]


def test_evaluate_non_floor_ok_is_quiet():
    exp = _exp([{"tool": "spla", "device": "gt1030"}])
    cells = {
        ("spla", "gt1030"): {"bench": "ok", "verify": "PASS"},
        ("lagraph", "host-cpu"): {"bench": "ok", "verify": None},
    }
    failures, warnings = smoke.evaluate(cells, exp)
    assert failures == []
    assert warnings == []


# --- --fresh (stale smoke file on the persistent self-hosted runner) ----------


def _stale_ok_rec():
    return {
        "ts": "2026-01-01T00:00:00Z",
        "host": "testhost",
        "device": "host-cpu",
        "tool": "lagraph",
        "algo": "bfs",
        "graph": "synth1k",
        "status": "ok",
        "warmup_ms": 1.0,
        "avg_ms": 1.0,
        "sd_ms": 0.0,
        "min_ms": 1.0,
        "max_ms": 1.0,
    }


@pytest.fixture()
def smoke_env(tmp_path, monkeypatch):
    """smoke.main with host resolution, data prep and the bench loop mocked;
    a stale ok record pre-seeds the per-host smoke file."""
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(config, "ROOT", tmp_path)
    host = {
        "id": "testhost",
        "devices": [{"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "x"}],
    }
    monkeypatch.setattr(run, "resolve_or_register", lambda args: host)
    monkeypatch.setattr(smoke, "_ensure_smoke_data", lambda graphs: None)
    out_file = tmp_path / "results" / "smoke_testhost.jsonl"
    out_file.write_text(json.dumps(_stale_ok_rec()) + "\n")
    captured = {}

    def fake_run_bench(
        host, devices, algos, tool_filter, graphs, params, out, completed=None, cells=None
    ):
        captured.setdefault("completed", []).append(completed)

    monkeypatch.setattr(benchmark, "run_bench", fake_run_bench)
    exp = tmp_path / "exp.json"
    exp.write_text(json.dumps({"runner": "t", "graphs": ["synth1k"], "floor": []}))
    return captured, str(exp)


def test_fresh_flag_ignores_stale_records(smoke_env):
    # A pre-existing ok record must NOT cause a skip when --fresh is passed:
    # the stale smoke file is deleted at start (it persists on the runner).
    captured, exp = smoke_env
    rc = smoke.main(["--fresh", "--expectations", exp])
    assert rc == 0
    # The probe stage saw no completed cells: the stale record was ignored.
    assert captured["completed"][0] == set()


def test_without_fresh_stale_records_resume(smoke_env):
    # Control: without --fresh the stale ok record resumes (is skipped).
    captured, exp = smoke_env
    rc = smoke.main(["--expectations", exp])
    assert rc == 0
    assert captured["completed"][0] == {("testhost", "host-cpu", "lagraph", "bfs", "synth1k")}
