"""Unit tests for benchmark: fingerprint host resolution, per-host default
out file, and resume/skip logic (A1/A7/A8)."""

import json

import pytest

from graphbench import benchmark, config, dataset, driver, hostmatch

I7_4790 = "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"

HOSTS = [
    {
        "id": "testhost",
        "cpu": I7_4790,
        "devices": [
            {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
        ],
        "tools": {},
    }
]

# A host with an OpenCL (spla) device: the mapping check applies to it.
SPLA_HOST = {
    "id": "splahost",
    "cpu": I7_4790,
    "devices": [
        {
            "id": "rx6750xt",
            "vendor": "amd",
            "type": "gpu",
            "name": "RX 6750 XT",
            "opencl": {"platform": 0, "device": 0},
        },
    ],
    "tools": {},
}


def _ok_rec(**over):
    rec = {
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
    rec.update(over)
    return rec


def _bench_env(monkeypatch):
    monkeypatch.setattr(benchmark, "load_hosts", lambda: HOSTS)
    monkeypatch.setattr(hostmatch, "live_fingerprint", lambda: (I7_4790, []))


def _read(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_default_out_is_per_host_working_file():
    assert benchmark.default_out("i7-rx6750xt") == str(
        config.ROOT / "results" / "runs_i7-rx6750xt.jsonl"
    )


def test_completed_cells_ok_only(tmp_path):
    p = tmp_path / "runs.jsonl"
    p.write_text(
        "\n".join(
            json.dumps(r)
            for r in (
                _ok_rec(),
                _ok_rec(status="error", error="boom"),
                _ok_rec(status="skipped"),
                _ok_rec(graph="synth10k"),
            )
        )
        + "\n"
    )
    assert benchmark.completed_cells(p) == {
        ("testhost", "host-cpu", "lagraph", "bfs", "synth1k"),
        ("testhost", "host-cpu", "lagraph", "bfs", "synth10k"),
    }


def test_parse_exclusions():
    assert benchmark.parse_exclusions(None) == set()
    assert benchmark.parse_exclusions("") == set()
    assert benchmark.parse_exclusions("twitter7") == {(None, "twitter7")}
    assert benchmark.parse_exclusions("tc:twitter7, pr:twitter7") == {
        ("tc", "twitter7"),
        ("pr", "twitter7"),
    }
    with pytest.raises(ValueError, match="Unknown algo"):
        benchmark.parse_exclusions("bogus:twitter7")
    with pytest.raises(ValueError, match="Unknown graph"):
        benchmark.parse_exclusions("tc:no-such-graph")


def test_run_bench_excluded_pair_skipped(tmp_path, monkeypatch, capsys):
    _bench_env(monkeypatch)
    out = tmp_path / "runs_testhost.jsonl"

    class _OkDriver:
        def exceptions(self):
            return {}

        def run(self, graph, algorithm, params):
            return driver.ExecutionResult(times=[1.0])

    monkeypatch.setattr(benchmark, "drivers_for", lambda: {"lagraph": _OkDriver()})
    graphs = {
        "bfs": [dataset.GRAPHS_DATA["synth1k"], dataset.GRAPHS_DATA["synth10k"]],
        "tc": [dataset.GRAPHS_DATA["synth1k"]],
    }
    benchmark.run_bench(
        HOSTS[0],
        HOSTS[0]["devices"],
        ["bfs", "tc"],
        None,
        graphs,
        {"num_iterations": 1},
        str(out),
        excluded={("bfs", "synth10k")},
    )
    recs = _read(out)
    assert {(r["algo"], r["graph"]) for r in recs} == {("bfs", "synth1k"), ("tc", "synth1k")}
    assert "Skip (excluded): host-cpu lagraph bfs synth10k" in capsys.readouterr().out


def test_run_bench_negative_cycle_sssp_skipped(tmp_path, monkeypatch, capsys):
    _bench_env(monkeypatch)
    out = tmp_path / "runs_testhost.jsonl"

    class _OkDriver:
        def exceptions(self):
            return {}

        def run(self, graph, algorithm, params):
            return driver.ExecutionResult(times=[1.0])

    monkeypatch.setattr(benchmark, "drivers_for", lambda: {"lagraph": _OkDriver()})
    graphs = {"sssp": [dataset.GRAPHS_DATA["1138_bus"], dataset.GRAPHS_DATA["synth1k"]]}
    benchmark.run_bench(
        HOSTS[0],
        HOSTS[0]["devices"],
        ["sssp"],
        None,
        graphs,
        {"num_iterations": 1, "source": 0},
        str(out),
    )
    recs = _read(out)
    assert {(r["algo"], r["graph"]) for r in recs} == {("sssp", "synth1k")}
    assert "Skip (negative cycle): host-cpu lagraph sssp 1138_bus" in capsys.readouterr().out


def test_completed_cells_missing_file(tmp_path):
    assert benchmark.completed_cells(tmp_path / "nope.jsonl") == set()


def test_bench_resolves_host_by_fingerprint(tmp_path, monkeypatch):
    _bench_env(monkeypatch)
    out = tmp_path / "runs_testhost.jsonl"

    # The driver is faked to fail: the cell must be recorded as an error,
    # proving the host was resolved (no --host passed) and the loop ran.
    # (Deterministic: does not depend on the lagraph binary being absent on
    # the machine running the tests.)
    class _FailingDriver:
        def exceptions(self):
            return {}

        def run(self, *a, **k):
            raise RuntimeError("fake driver failure")

    monkeypatch.setattr(benchmark, "drivers_for", lambda: {"lagraph": _FailingDriver()})
    benchmark.main(
        [
            "--device",
            "host-cpu",
            "--tool",
            "lagraph",
            "--algo",
            "bfs",
            "--graph",
            "synth1k",
            "--num-iterations",
            "3",
            "--timeout",
            "5",
            "--out",
            str(out),
        ]
    )
    recs = _read(out)
    assert len(recs) == 1
    assert recs[0]["host"] == "testhost"
    assert recs[0]["status"] == "error"


def test_bench_unknown_explicit_host_exits(tmp_path, monkeypatch):
    _bench_env(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        benchmark.main(["--host", "nope", "--out", str(tmp_path / "x.jsonl")])
    assert "nope" in str(exc.value.code)
    assert "testhost" in str(exc.value.code)  # available ids listed


def test_bench_resume_skips_done_cells(tmp_path, monkeypatch, capsys):
    _bench_env(monkeypatch)
    out = tmp_path / "runs_testhost.jsonl"
    out.write_text(json.dumps(_ok_rec()) + "\n")
    benchmark.main(
        [
            "--device",
            "host-cpu",
            "--tool",
            "lagraph",
            "--algo",
            "bfs",
            "--graph",
            "synth1k",
            "--num-iterations",
            "3",
            "--timeout",
            "5",
            "--out",
            str(out),
            "--resume",
        ]
    )
    assert len(_read(out)) == 1  # skipped: no new record
    assert "Skip (done)" in capsys.readouterr().out


def test_bench_rerun_overrides_resume(tmp_path, monkeypatch):
    _bench_env(monkeypatch)
    out = tmp_path / "runs_testhost.jsonl"
    out.write_text(json.dumps(_ok_rec()) + "\n")
    benchmark.main(
        [
            "--device",
            "host-cpu",
            "--tool",
            "lagraph",
            "--algo",
            "bfs",
            "--graph",
            "synth1k",
            "--num-iterations",
            "3",
            "--timeout",
            "5",
            "--out",
            str(out),
            "--resume",
            "--rerun",
        ]
    )
    assert len(_read(out)) == 2  # re-ran despite the ok record


def test_run_bench_cells_allowlist(tmp_path, monkeypatch):
    _bench_env(monkeypatch)
    out = tmp_path / "runs_testhost.jsonl"
    host = HOSTS[0]
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    # Empty allowlist: nothing runs.
    benchmark.run_bench(host, host["devices"], ["bfs"], None, graphs, params, str(out), cells=set())
    assert _read(out) == []
    # The allowlisted cell runs (a record - ok or error - proves the loop
    # reached it).
    benchmark.run_bench(
        host,
        host["devices"],
        ["bfs"],
        None,
        graphs,
        params,
        str(out),
        cells={("lagraph", "host-cpu")},
    )
    recs = _read(out)
    assert len(recs) == 1
    assert (recs[0]["tool"], recs[0]["device"]) == ("lagraph", "host-cpu")


def test_run_bench_empty_times_records_error_and_continues(tmp_path, monkeypatch):
    # A "successful" driver run with zero timed iterations (tool
    # output-format drift, --num-iterations 0) must yield an error record,
    # not crash the loop: make_record would raise statistics.mean([]) and
    # lose every remaining cell (and this one, which did run).
    class _EmptyTimesDriver:
        def exceptions(self):
            return {}

        def run(self, *a, **k):
            return driver.ExecutionResult(warm_up=1.0, times=[])

    monkeypatch.setattr(benchmark, "drivers_for", lambda: {"lagraph": _EmptyTimesDriver()})
    out = tmp_path / "runs.jsonl"
    host = HOSTS[0]
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"], dataset.GRAPHS_DATA["synth10k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    benchmark.run_bench(host, host["devices"], ["bfs"], None, graphs, params, str(out))
    recs = _read(out)
    # Both cells ran: the first did not crash the loop, the second was reached.
    assert len(recs) == 2
    assert all(r["status"] == "error" for r in recs)
    assert all("no timed iterations" in r["error"] for r in recs)


def test_bench_without_resume_reruns(tmp_path, monkeypatch):
    _bench_env(monkeypatch)
    out = tmp_path / "runs_testhost.jsonl"
    out.write_text(json.dumps(_ok_rec()) + "\n")
    benchmark.main(
        [
            "--device",
            "host-cpu",
            "--tool",
            "lagraph",
            "--algo",
            "bfs",
            "--graph",
            "synth1k",
            "--num-iterations",
            "3",
            "--timeout",
            "5",
            "--out",
            str(out),
        ]
    )
    assert len(_read(out)) == 2  # default behavior unchanged: re-runs


# --- OpenCL mapping check vs. best-effort build (available_tools) -------------


def test_run_bench_skips_opencl_check_when_spla_not_available(tmp_path, monkeypatch):
    # spla didn't build (best-effort): the mapping check is skipped (spla won't
    # run), NOT a hard-exit. The spla/gunrock cells are skipped as not-built, so
    # no records are written.
    out = tmp_path / "runs.jsonl"
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    benchmark.run_bench(
        SPLA_HOST,
        SPLA_HOST["devices"],
        ["bfs"],
        None,
        graphs,
        params,
        str(out),
        available_tools={"lagraph"},
    )
    assert _read(out) == []


def test_run_bench_skips_opencl_check_when_spla_binary_missing(tmp_path, monkeypatch, capsys):
    # S1: a missing spla binary means spla cannot run at all (no wrong-device
    # risk) -> the check is skipped with a note, NOT a hard-exit, even for a
    # bench-style call (available_tools=None). The spla cell then errors
    # individually in the loop.
    from graphbench import opencl_enum

    def no_bin(root):
        raise opencl_enum.OpenCLEnumError("spla binary not found")

    monkeypatch.setattr(opencl_enum, "find_spla_bin", no_bin)
    # Deterministic missing binary: point the driver at an empty dir (does
    # not depend on spla being built on the machine running the tests).
    monkeypatch.setenv("BENCH_DRIVER_SPLA", str(tmp_path / "no-spla"))
    out = tmp_path / "runs.jsonl"
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    benchmark.run_bench(SPLA_HOST, SPLA_HOST["devices"], ["bfs"], None, graphs, params, str(out))
    assert "skipping OpenCL mapping check" in capsys.readouterr().out
    # The spla cell was attempted (and errored on the missing binary), not
    # silently skipped by the check.
    assert any(r["tool"] == "spla" and r["status"] == "error" for r in _read(out))


def test_run_bench_opencl_check_exits_on_mapping_mismatch(tmp_path, monkeypatch):
    # spla binary present but the registry mapping does not match what spla
    # sees (stale indices / no device found) -> hard-exit (never run spla on an
    # unverified device, which could be the wrong one or a silent CPU fallback).
    from graphbench import opencl_enum

    monkeypatch.setattr(opencl_enum, "find_spla_bin", lambda root: "/fake/bfs")
    monkeypatch.setattr(opencl_enum, "find_enum_bin", lambda root: "/fake/opencl_enum")
    monkeypatch.setattr(opencl_enum, "enumerate", lambda root: [])  # no devices found
    out = tmp_path / "runs.jsonl"
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    with pytest.raises(SystemExit) as exc:
        benchmark.run_bench(
            SPLA_HOST,
            SPLA_HOST["devices"],
            ["bfs"],
            None,
            graphs,
            params,
            str(out),
            available_tools={"spla", "lagraph"},
        )
    assert "Fix opencl.platform/device" in str(exc.value)


def test_run_bench_opencl_check_skipped_when_spla_filtered_out(tmp_path, monkeypatch, capsys):
    # The tool_filter conjunct of spla_will_run: --tool gunrock (spla filtered
    # out) with a missing spla binary must NOT hard-exit.
    from graphbench import opencl_enum

    def no_bin(root):
        raise opencl_enum.OpenCLEnumError("spla binary not found")

    monkeypatch.setattr(opencl_enum, "find_spla_bin", no_bin)
    out = tmp_path / "runs.jsonl"
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    benchmark.run_bench(
        SPLA_HOST,
        SPLA_HOST["devices"],
        ["bfs"],
        {"gunrock"},
        graphs,
        params,
        str(out),
    )
    # No hard-exit (the test would have raised), and the check was skipped.
    assert "skipping OpenCL mapping check" not in capsys.readouterr().out


# --- OpenCL mapping auto-repair (stale index recovered by identity) -----------


def _stale_spla_device():
    # A registry entry whose stored index no longer resolves (ICD order
    # shifted): the name still identity-matches the enumerated device.
    return {
        "id": "rx6750xt",
        "vendor": "amd",
        "type": "gpu",
        "name": "AMD Radeon RX 6750 XT",
        "opencl": {"platform": 5, "device": 9},  # stale
    }


def _amd_mapping(platform=1, device=0):
    return [
        {
            "platform": platform,
            "name": "AMD GPU",
            "devices": [{"device": device, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"}],
        }
    ]


def test_verify_opencl_mapping_repairs_stale(monkeypatch, capsys):
    # A stale mapping that match_device CAN resolve by identity is repaired in
    # memory (no hard-exit); the caller's devices list is corrected in place.
    from graphbench import opencl_enum

    monkeypatch.setattr(opencl_enum, "find_spla_bin", lambda root: "/fake/bfs")
    monkeypatch.setattr(opencl_enum, "find_enum_bin", lambda root: "/fake/opencl_enum")
    monkeypatch.setattr(opencl_enum, "enumerate", lambda root: _amd_mapping())
    devices = [_stale_spla_device()]
    benchmark.verify_opencl_mapping(devices, None, {"spla"})  # no SystemExit
    assert devices[0]["opencl"] == {"platform": 1, "device": 0}
    out = capsys.readouterr().out
    assert "repaired stale opencl mapping for 'rx6750xt'" in out
    assert "graphbench opencl --fix" in out


def test_verify_opencl_mapping_exits_when_unresolvable(monkeypatch):
    # A stale mapping that match_device CANNOT resolve (two same-vendor
    # candidates both identity-match the entry name) is left untouched ->
    # hard-exit (never run spla on a guess).
    from graphbench import opencl_enum

    ambiguous = [
        {
            "platform": 0,
            "name": "AMD GPU",
            "devices": [
                {"device": 0, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"},
                {"device": 1, "name": "AMD Radeon RX 6750", "vendor": "amd"},
            ],
        }
    ]
    monkeypatch.setattr(opencl_enum, "find_spla_bin", lambda root: "/fake/bfs")
    monkeypatch.setattr(opencl_enum, "find_enum_bin", lambda root: "/fake/opencl_enum")
    monkeypatch.setattr(opencl_enum, "enumerate", lambda root: ambiguous)
    devices = [_stale_spla_device()]
    devices[0]["opencl"] = {"platform": 0, "device": 5}  # stale (non-existent)
    with pytest.raises(SystemExit):
        benchmark.verify_opencl_mapping(devices, None, {"spla"})
    assert devices[0]["opencl"] == {"platform": 0, "device": 5}  # untouched


def test_verify_opencl_mapping_skips_when_enum_bin_missing(monkeypatch, capsys):
    # The spla binary is built but the opencl_enum tool is not (Windows/MSVC
    # gates the target off): the check is skipped with a note that the mapping
    # is UNVERIFIED, NOT a hard-exit (spla can still run on the stored
    # indices). The stored mapping is left untouched.
    from graphbench import opencl_enum

    monkeypatch.setattr(opencl_enum, "find_spla_bin", lambda root: "/fake/bfs")

    def no_enum(root):
        raise opencl_enum.OpenCLEnumError("opencl_enum binary not found")

    monkeypatch.setattr(opencl_enum, "find_enum_bin", no_enum)
    devices = [_stale_spla_device()]
    benchmark.verify_opencl_mapping(devices, None, {"spla"})  # no SystemExit
    out = capsys.readouterr().out
    assert "skipping OpenCL mapping check" in out
    assert "UNVERIFIED" in out
    assert "graphbench opencl --audit" in out
    assert devices[0]["opencl"] == {"platform": 5, "device": 9}  # untouched


def test_run_bench_proceeds_when_enum_bin_missing(tmp_path, monkeypatch, capsys):
    # End-to-end: spla built but opencl_enum not (Windows/MSVC) -> the check
    # is skipped with a note and the bench proceeds (spla runs on the stored
    # indices), instead of hard-exiting before any record is written.
    from graphbench import opencl_enum

    monkeypatch.setattr(opencl_enum, "find_spla_bin", lambda root: "/fake/bfs")

    def no_enum(root):
        raise opencl_enum.OpenCLEnumError("opencl_enum binary not found")

    monkeypatch.setattr(opencl_enum, "find_enum_bin", no_enum)

    class _OkDriver:
        def exceptions(self):
            return {}

        def run(self, *a, **k):
            return driver.ExecutionResult(warm_up=1.0, times=[1.0, 1.0, 1.0])

    monkeypatch.setattr(benchmark, "drivers_for", lambda: {"spla": _OkDriver()})
    out = tmp_path / "runs.jsonl"
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    benchmark.run_bench(
        SPLA_HOST,
        SPLA_HOST["devices"],
        ["bfs"],
        None,
        graphs,
        params,
        str(out),
        available_tools={"spla", "lagraph"},
    )
    assert "skipping OpenCL mapping check" in capsys.readouterr().out
    assert any(r["tool"] == "spla" and r["status"] == "ok" for r in _read(out))


def test_run_bench_opencl_check_repairs_stale_and_proceeds(tmp_path, monkeypatch):
    # End-to-end: a stale mapping that match_device can resolve is repaired in
    # memory and the bench proceeds (no hard-exit), writing a record for the
    # corrected device.
    from graphbench import opencl_enum

    monkeypatch.setattr(opencl_enum, "find_spla_bin", lambda root: "/fake/bfs")
    monkeypatch.setattr(opencl_enum, "find_enum_bin", lambda root: "/fake/opencl_enum")
    monkeypatch.setattr(opencl_enum, "enumerate", lambda root: _amd_mapping())

    class _OkDriver:
        def exceptions(self):
            return {}

        def run(self, *a, **k):
            return driver.ExecutionResult(warm_up=1.0, times=[1.0, 1.0, 1.0])

    monkeypatch.setattr(benchmark, "drivers_for", lambda: {"spla": _OkDriver()})
    host = {
        "id": "splahost",
        "cpu": I7_4790,
        "devices": [_stale_spla_device()],
        "tools": {},
    }
    out = tmp_path / "runs.jsonl"
    graphs = {"bfs": [dataset.GRAPHS_DATA["synth1k"]]}
    params = {"num_iterations": 3, "source": 0, "timeout": 5}
    benchmark.run_bench(
        host, host["devices"], ["bfs"], None, graphs, params, str(out), available_tools={"spla"}
    )
    # The stale mapping was repaired in memory...
    assert host["devices"][0]["opencl"] == {"platform": 1, "device": 0}
    # ...and the bench proceeded, writing a record for the (repaired) device.
    recs = _read(out)
    assert len(recs) == 1
    assert recs[0]["device"] == "rx6750xt"
    assert recs[0]["status"] == "ok"
