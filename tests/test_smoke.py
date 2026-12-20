"""Unit tests for smoke (capability probe bookkeeping + floor evaluation).

Pure functions only: no hardware, no network, no subprocesses.
"""

import json
import socket
from pathlib import Path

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
    assert exp["runner"] == "i7-4790-gt1030-rx6750xt"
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
    # The host carries a GPU (gt1030) in addition to the native CPU: floor
    # tests that expect a "bench missing" failure for a GPU cell rely on the
    # device being REGISTERED (an unregistered floor device is a stale
    # expectation and is skipped, not failed).
    host = {
        "id": "testhost",
        "devices": [
            {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "x"},
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"},
        ],
    }
    # A registry that already knows "testhost": the fingerprint-drift guard
    # must not fire for a host that was NOT newly auto-registered this run.
    hosts_file = tmp_path / "results" / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": [dict(host)]}))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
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


# --- runner-scoped floor (foreign host vs the expectations' runner) ----------


def _rewrite_exp(exp, floor, runner="t"):
    """Point the smoke_env expectations file at a non-empty floor."""
    Path(exp).write_text(json.dumps({"runner": runner, "graphs": ["synth1k"], "floor": floor}))


def test_runner_matches_hostname_case_insensitive():
    assert smoke.runner_matches("JBLabSelfHostedCI", "i7-4790-gt1030-rx6750xt", "jbLabSelfHostedCI")
    assert not smoke.runner_matches("other-box", "i7-4790-gt1030-rx6750xt", "jbLabSelfHostedCI")


def test_runner_matches_host_id():
    # The runner field may alternatively hold the registry host id (slug).
    assert smoke.runner_matches("anybox", "i7-4790-gt1030-rx6750xt", "i7-4790-gt1030-rx6750xt")
    assert not smoke.runner_matches("anybox", "ryzen-v100", "i7-4790-gt1030-rx6750xt")


def test_runner_matches_missing_runner_field():
    # No runner field: the floor cannot be attributed to a host, so it never
    # matches (the floor is skipped, not enforced, everywhere).
    assert not smoke.runner_matches("anything", "anything", None)
    assert not smoke.runner_matches("anything", "anything", "")


def test_foreign_host_skips_floor_still_benches(smoke_env, monkeypatch, capsys):
    # A host that is not the expectations' runner: the floor devices are
    # absent, but the run must succeed and the tiny graphs must still run.
    captured, exp = smoke_env
    _rewrite_exp(exp, [{"tool": "spla", "device": "gt1030"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "contributor-laptop")
    rc = smoke.main(["--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 0
    # Tiny graphs still ran: both the probe and the bench stage executed.
    assert len(captured["completed"]) == 2
    # Floor skipped with an informational message, not failed.
    assert "capability floor is for runner 't'; skipping floor on this host" in out
    # Per-cell bench status is still reported.
    assert "bench ok: lagraph/host-cpu" in out
    assert "SMOKE PASSED" in out
    assert "SMOKE FAILED" not in out


def test_stale_ok_record_unregistered_device_not_floor_fail(smoke_env, monkeypatch, capsys):
    # A resumed smoke file may hold an ok-record for a device that is no
    # longer in the registry (removed by a later curation). The cell must be
    # treated as not-run, not bench-ok/verify-missing (a spurious floor
    # FAIL "verify missing").
    captured, exp = smoke_env
    stale = _stale_ok_rec()
    stale["device"] = "oldgpu"  # not in the registry's devices
    stale["tool"] = "spla"
    out_file = Path(config.ROOT) / "results" / "smoke_testhost.jsonl"
    out_file.write_text(json.dumps(stale) + "\n")
    _rewrite_exp(exp, [{"tool": "spla", "device": "oldgpu"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "t")
    rc = smoke.main(["--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SMOKE PASSED" in out
    assert "verify missing" not in out
    # The stale record is surfaced, not silent.
    assert "ignoring stale record for unregistered device: spla/oldgpu" in out
    assert "skipping floor cell spla/oldgpu: device not in registry" in out
    # The probe and bench stages still ran (the stale record did not abort).
    assert len(captured["completed"]) == 2


def test_matching_runner_enforces_floor_missing(smoke_env, monkeypatch, capsys):
    # On the runner itself the floor is enforced: an absent floor device
    # fails the run (the self-hosted CI relies on this).
    captured, exp = smoke_env
    _rewrite_exp(exp, [{"tool": "spla", "device": "gt1030"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "t")
    rc = smoke.main(["--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 1
    assert "floor spla/gt1030: bench missing (need ok)" in out
    assert "SMOKE FAILED" in out


def test_matching_runner_floor_met_passes(smoke_env, monkeypatch, capsys):
    # On the runner with the floor met (ok-timings + verify-PASS) the run
    # passes, and verify is actually exercised on the floor cell.
    captured, exp = smoke_env
    _rewrite_exp(exp, [{"tool": "lagraph", "device": "host-cpu"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "t")
    calls = []

    def fake_verify(*a, **k):
        calls.append(1)
        return "PASS"

    monkeypatch.setattr(smoke, "_verify_cell", fake_verify)
    rc = smoke.main(["--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 0
    assert calls == [1]  # verify ran on the floor cell
    assert "SMOKE PASSED" in out
    assert "SMOKE FAILED" not in out


def test_no_floor_override_on_matching_runner(smoke_env, monkeypatch, capsys):
    # --no-floor skips the floor even on the matching runner.
    captured, exp = smoke_env
    _rewrite_exp(exp, [{"tool": "spla", "device": "gt1030"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "t")
    rc = smoke.main(["--no-floor", "--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 0
    assert "floor check disabled (--no-floor)" in out
    assert "SMOKE PASSED" in out
    assert "SMOKE FAILED" not in out


def test_enforce_floor_override_on_foreign_host(smoke_env, monkeypatch, capsys):
    # --enforce-floor enforces the floor even on a foreign host.
    captured, exp = smoke_env
    _rewrite_exp(exp, [{"tool": "spla", "device": "gt1030"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "contributor-laptop")
    rc = smoke.main(["--enforce-floor", "--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 1
    assert "floor spla/gt1030: bench missing (need ok)" in out
    assert "SMOKE FAILED" in out


def test_floor_flags_are_mutually_exclusive(smoke_env):
    captured, exp = smoke_env
    with pytest.raises(SystemExit):
        smoke.main(["--no-floor", "--enforce-floor", "--expectations", exp])


# --- fingerprint-drift guard (new host id on a run that names a runner) ------


def test_new_host_id_on_named_runner_fails_drift(smoke_env, monkeypatch, capsys):
    # A brand-new auto-registered host id on a run that names a specific runner
    # is treated as fingerprint drift: the floor FAILS (not skips), so CI cannot
    # go green with the capability gate silently off.
    captured, exp = smoke_env
    # Point the registry at a file that does NOT contain the resolved host id:
    # the run therefore auto-registered a brand-new host this time.
    hosts_file = Path(exp).parent / "hosts_new.json"
    hosts_file.write_text(json.dumps({"hosts": [{"id": "otherhost", "devices": []}]}))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    _rewrite_exp(exp, [{"tool": "spla", "device": "gt1030"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "contributor-laptop")
    rc = smoke.main(["--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 1
    assert "suspected fingerprint drift" in out
    assert "SMOKE FAILED" in out
    # Failed fast: the probe/bench stages never ran.
    assert captured == {}


def test_known_foreign_host_does_not_trigger_drift(smoke_env, monkeypatch, capsys):
    # Control: a foreign host that is ALREADY in the registry (not newly
    # auto-registered) keeps the old behavior -- the floor is skipped, not
    # failed, even though the hostname does not match the runner.
    captured, exp = smoke_env
    _rewrite_exp(exp, [{"tool": "spla", "device": "gt1030"}])
    monkeypatch.setattr(socket, "gethostname", lambda: "contributor-laptop")
    rc = smoke.main(["--expectations", exp])
    out = capsys.readouterr().out
    assert rc == 0
    assert "skipping floor on this host" in out
    assert "SMOKE PASSED" in out
    assert "fingerprint drift" not in out


def test_bootstrap_opencl_written_atomically(tmp_path, monkeypatch):
    # The registry write must go through collect.write_atomic (crash-safe),
    # not a plain write_text.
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
    calls = []
    monkeypatch.setattr(collect, "write_atomic", lambda p, t: calls.append((p, t)))
    mapping = [
        {
            "platform": 0,
            "name": "NVIDIA CUDA",
            "devices": [{"device": 0, "name": "GeForce GT 1030", "vendor": "nvidia"}],
        }
    ]
    smoke.bootstrap_opencl(host, mapping)
    assert len(calls) == 1
    path, text = calls[0]
    assert path == hosts_file
    saved = json.loads(text)["hosts"][0]
    assert saved["devices"][1]["opencl"] == {"platform": 0, "device": 0}
