"""Unit tests for smoke (capability probe bookkeeping + floor evaluation).

Pure functions only: no hardware, no network, no subprocesses.
"""

import json

from graphbench import smoke


def _exp(floor, graphs=("synth1k",)):
    return {"runner": "test", "graphs": list(graphs), "floor": floor}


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
