"""Unit tests for the run orchestrator (stage-skip, filter passthrough,
resume, infeasible-graph skipping). Stages are mocked; no hardware/network."""

import http.client
import json
import shutil
import urllib.error
from types import SimpleNamespace

import pytest

from graphbench import (
    benchmark,
    build_all,
    build_gunrock,
    build_lagraph,
    build_spla,
    collect,
    config,
    dataset,
    download,
    preflight,
    register,
    run,
)

I7_4790 = "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"

HOST = {
    "id": "testhost",
    "cpu": I7_4790,
    "devices": [
        {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
    ],
    "tools": {},
}


def _ok_rec():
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
def run_env(tmp_path, monkeypatch):
    """Isolated registry + all stages mocked out; returns the out file."""
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": [dict(HOST)]}))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    monkeypatch.setattr(collect, "detect_cpu", lambda: I7_4790)
    monkeypatch.setattr(collect, "detect_opencl", lambda: [])
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(build_all, "detect_backends", lambda: [])
    monkeypatch.setattr(run, "spla_built", lambda root=None: True)
    monkeypatch.setattr(run, "gunrock_built", lambda root=None, backend="nvidia": True)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: True)
    monkeypatch.setattr(run, "graphs_ready", lambda graphs: [])
    monkeypatch.setattr(
        download,
        "plan",
        lambda: [{"id": g, "feasible": True, "reasons": []} for g in dataset.GRAPHS_DATA],
    )
    out_file = tmp_path / "runs_testhost.jsonl"
    monkeypatch.setattr(benchmark, "default_out", lambda host_id: str(out_file))
    return out_file


def test_spla_built_requires_all_targets(tmp_path):
    # A build that died partway (bfs built, tc not) must NOT count as built:
    # the run would otherwise fail later on the missing target.
    assert not run.spla_built(tmp_path)
    build = tmp_path / "deps" / "spla" / "build"
    build.mkdir(parents=True)
    (build / "bfs").touch()
    assert not run.spla_built(tmp_path)  # partial
    for name in run._spla_target_names():
        (build / name).touch()
    assert run.spla_built(tmp_path)


def test_gunrock_built_requires_all_targets(tmp_path):
    assert not run.gunrock_built(tmp_path, "nvidia")
    bindir = tmp_path / "deps" / "gunrock" / "build-nvidia" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "bfs").touch()
    assert not run.gunrock_built(tmp_path, "nvidia")  # partial
    for t in build_gunrock.GUNROCK_TARGETS:
        (bindir / t).touch()
    assert run.gunrock_built(tmp_path, "nvidia")
    assert not run.gunrock_built(tmp_path, "amd")


def test_lagraph_built_requires_all_targets(tmp_path):
    assert not run.lagraph_built(tmp_path)
    d = tmp_path / "deps" / "lagraph" / "build_git" / "src" / "benchmark"
    d.mkdir(parents=True)
    (d / "bfs_demo").touch()
    assert not run.lagraph_built(tmp_path)  # partial
    for t in build_lagraph.LAGRAPH_TARGETS:
        (d / t).touch()
    assert run.lagraph_built(tmp_path)


@pytest.fixture()
def build_stage_env(tmp_path, monkeypatch):
    """_build_stage with preflight/probes mocked and a fake deps/ tree."""
    deps = tmp_path / "deps"
    (deps / "gunrock").mkdir(parents=True)
    (deps / "gunrock" / "CMakeLists.txt").touch()
    monkeypatch.setattr(config, "DEPS", deps)
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(preflight, "missing", lambda tools: {})
    monkeypatch.setattr(build_all, "detect_backends", lambda: ["nvidia", "amd"])
    monkeypatch.setattr(run, "spla_built", lambda root=None: True)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: True)
    monkeypatch.setattr(run, "gunrock_built", lambda root=None, backend="nvidia": False)
    built = []
    monkeypatch.setattr(build_gunrock, "build", lambda args: built.append(args.backend) or 0)
    return built


def test_build_stage_dual_backend(build_stage_env):
    # Both toolkits detected (self-hosted runner): gunrock is built for BOTH
    # backends, each into its own build dir; no error is raised.
    run._build_stage(SimpleNamespace(backend=None, arch=None, j=4, rocm_ref=None))
    assert build_stage_env == ["nvidia", "amd"]


def test_build_stage_backend_filter(build_stage_env):
    run._build_stage(SimpleNamespace(backend="amd", arch=None, j=4, rocm_ref=None))
    assert build_stage_env == ["amd"]


def test_build_stage_best_effort_continues_on_failure(tmp_path, monkeypatch, capsys):
    # A tool that fails to build is skipped, NOT fatal: the pipeline
    # continues with whatever built (here: lagraph only).
    deps = tmp_path / "deps"
    (deps / "spla").mkdir(parents=True)
    (deps / "spla" / "CMakeLists.txt").touch()
    monkeypatch.setattr(config, "DEPS", deps)
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(preflight, "missing", lambda tools: {})
    monkeypatch.setattr(build_all, "detect_backends", lambda: [])
    monkeypatch.setattr(run, "spla_built", lambda root=None: False)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: True)
    monkeypatch.setattr(build_spla, "build", lambda args: 1)  # non-zero = failure
    available = run._build_stage(SimpleNamespace(backend=None, arch=None, j=4, rocm_ref=None))
    assert available == {"lagraph"}
    assert "spla build failed" in capsys.readouterr().out


def test_build_stage_lagraph_system_exit_not_fatal(tmp_path, monkeypatch, capsys):
    # build_lagraph.main can SystemExit (e.g. the GraphBLAS tarball download
    # fails offline): best-effort means skip with a warning, never fatal.
    deps = tmp_path / "deps"
    (deps / "lagraph").mkdir(parents=True)
    (deps / "lagraph" / "CMakeLists.txt").touch()
    monkeypatch.setattr(config, "DEPS", deps)
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(preflight, "missing", lambda tools: {})
    monkeypatch.setattr(build_all, "detect_backends", lambda: [])
    monkeypatch.setattr(run, "spla_built", lambda root=None: True)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: False)

    def exit_lagraph(argv):
        raise SystemExit("error: failed to download GraphBLAS: offline")

    monkeypatch.setattr(build_lagraph, "main", exit_lagraph)
    available = run._build_stage(SimpleNamespace(backend=None, arch=None, j=4, rocm_ref=None))
    assert available == {"spla"}
    assert "lagraph build failed" in capsys.readouterr().out


def test_build_stage_notes_partial_spla_build(tmp_path, monkeypatch, capsys):
    # A spla build that died partway (only bfs present) is noticed before the
    # rebuild, so the user knows why the "already built" skip did not apply.
    deps = tmp_path / "deps"
    (deps / "spla").mkdir(parents=True)
    (deps / "spla" / "CMakeLists.txt").touch()
    (deps / "spla" / "build").mkdir(parents=True)
    (deps / "spla" / "build" / "bfs").touch()  # partial: only bfs
    monkeypatch.setattr(config, "DEPS", deps)
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(preflight, "missing", lambda tools: {})
    monkeypatch.setattr(build_all, "detect_backends", lambda: [])
    monkeypatch.setattr(run, "spla_built", lambda root=None: False)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: True)
    monkeypatch.setattr(build_spla, "build", lambda args: 0)
    run._build_stage(SimpleNamespace(backend=None, arch=None, j=4, rocm_ref=None))
    out = capsys.readouterr().out
    assert "partially built" in out
    assert "tc" in out  # a missing target is named


def test_build_stage_skips_missing_toolchain(tmp_path, monkeypatch, capsys):
    # A detected backend whose compiler is missing is skipped (not fatal).
    deps = tmp_path / "deps"
    (deps / "gunrock").mkdir(parents=True)
    (deps / "gunrock" / "CMakeLists.txt").touch()
    monkeypatch.setattr(config, "DEPS", deps)
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(preflight, "missing", lambda tools: {"hipcc": "gunrock amd backend"})
    monkeypatch.setattr(build_all, "detect_backends", lambda: ["amd"])
    monkeypatch.setattr(run, "spla_built", lambda root=None: True)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: True)
    monkeypatch.setattr(run, "gunrock_built", lambda root=None, backend="nvidia": False)
    built = []
    monkeypatch.setattr(build_gunrock, "build", lambda args: built.append(args.backend) or 0)
    available = run._build_stage(SimpleNamespace(backend=None, arch=None, j=4, rocm_ref=None))
    assert available == {"spla", "lagraph"}
    assert built == []  # gunrock never attempted
    assert "hipcc missing" in capsys.readouterr().out


def test_build_stage_skips_spla_without_patch(tmp_path, monkeypatch, capsys):
    # build_spla.build preflights {"cmake", "patch"} and sys.exits when patch
    # is missing: _build_stage must catch that at the pre-check level (skip
    # with a warning), honoring the best-effort contract, not die.
    deps = tmp_path / "deps"
    (deps / "spla").mkdir(parents=True)
    (deps / "spla" / "CMakeLists.txt").touch()
    monkeypatch.setattr(config, "DEPS", deps)
    monkeypatch.setattr(shutil, "which", lambda t: "/usr/bin/cmake" if t == "cmake" else None)
    monkeypatch.setattr(run, "spla_built", lambda root=None: False)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: True)
    available = run._build_stage(SimpleNamespace(backend=None, arch=None, j=4, rocm_ref=None))
    assert available == {"lagraph"}  # spla skipped, not fatal
    out = capsys.readouterr().out
    assert "spla:" in out
    assert "patch" in out


def test_run_main_exits_when_no_tools_available(run_env, monkeypatch):
    # Nothing built and nothing buildable -> a clear error, not a silent no-op.
    monkeypatch.setattr(run, "_build_stage", lambda args: set())
    with pytest.raises(SystemExit) as exc:
        run.main(
            ["--graph", "synth1k", "--algo", "bfs", "--tool", "lagraph", "--device", "host-cpu"]
        )
    assert "no tools are available" in str(exc.value)


def test_tool_available_per_backend():
    # Gunrock is keyed per backend: a host that built only the nvidia backend
    # skips gunrock on its amd GPU (and vice versa).
    avail = {"spla", "gunrock:nvidia", "lagraph"}
    assert benchmark._tool_available("spla", {"vendor": "nvidia"}, avail)
    assert benchmark._tool_available("lagraph", {"vendor": "unknown"}, avail)
    assert benchmark._tool_available("gunrock", {"vendor": "nvidia"}, avail)
    assert not benchmark._tool_available("gunrock", {"vendor": "amd"}, avail)


def test_tool_name_available():
    # A tool requested by NAME is available if any of its backends built
    # (gunrock is keyed per backend).
    avail = {"spla", "gunrock:nvidia", "lagraph"}
    assert run._tool_name_available("spla", avail)
    assert run._tool_name_available("lagraph", avail)
    assert run._tool_name_available("gunrock", avail)
    assert not run._tool_name_available("gunrock", {"spla", "lagraph"})
    assert not run._tool_name_available("spla", {"lagraph"})


def test_run_main_requested_tool_not_available_exits(run_env, monkeypatch):
    # S4: --tool gunrock but gunrock didn't build (no backend) -> a clear
    # error, not a successful-looking empty run (every cell "Skip (not built)").
    monkeypatch.setattr(benchmark, "run_bench", lambda *a, **k: None)
    with pytest.raises(SystemExit) as exc:
        run.main(
            ["--graph", "synth1k", "--algo", "bfs", "--tool", "gunrock", "--device", "host-cpu"]
        )
    assert "none of the requested tool(s)" in str(exc.value)


def test_run_main_spla_needed_for_conv_exits_early(run_env, monkeypatch):
    # S2: spla didn't build and the selected graph lacks its .conv -> exit
    # BEFORE downloading (spla produces the .conv that gunrock/lagraph read).
    g = dataset.GRAPHS_DATA["synth1k"]
    monkeypatch.setattr(g, "path", lambda: run_env.parent / "synth1k.conv", raising=False)
    monkeypatch.setattr(run, "_build_stage", lambda args: {"lagraph"})  # no spla
    with pytest.raises(SystemExit) as exc:
        run.main(
            ["--graph", "synth1k", "--algo", "bfs", "--tool", "lagraph", "--device", "host-cpu"]
        )
    assert "spla is required to convert" in str(exc.value)


def test_run_main_calls_verify_opencl_mapping_before_data(run_env, monkeypatch):
    # S3: run.main verifies the OpenCL mapping (with the resolved tool_filter
    # and available set) before the data stage.
    calls = []
    monkeypatch.setattr(
        benchmark,
        "verify_opencl_mapping",
        lambda devices, tool_filter, available: calls.append((tool_filter, available)),
    )
    monkeypatch.setattr(benchmark, "run_bench", lambda *a, **k: None)
    run.main(["--graph", "synth1k", "--algo", "bfs", "--tool", "lagraph", "--device", "host-cpu"])
    assert len(calls) == 1
    tool_filter, available = calls[0]
    assert tool_filter == {"lagraph"}
    assert "lagraph" in available and "spla" in available


def test_run_skip_build_does_not_check_jobs(run_env, monkeypatch):
    # --skip-build runs no build: the -j sanity check must not fire (a
    # spurious warning for a value that is never used).
    calls = []
    monkeypatch.setattr(preflight, "check_jobs", lambda j: calls.append(j))
    monkeypatch.setattr(benchmark, "run_bench", lambda *a, **k: None)
    run.main(
        [
            "--graph",
            "synth1k",
            "--algo",
            "bfs",
            "--tool",
            "lagraph",
            "--device",
            "host-cpu",
            "--skip-build",
            "--j",
            "10000",
        ]
    )
    assert calls == []


def test_run_build_checks_jobs(run_env, monkeypatch):
    # Without --skip-build a build may run: the -j sanity check fires.
    calls = []
    monkeypatch.setattr(preflight, "check_jobs", lambda j: calls.append(j))
    # spla included: without it the .conv-requirement check exits first.
    monkeypatch.setattr(run, "_build_stage", lambda args: {"spla", "lagraph"})
    monkeypatch.setattr(benchmark, "run_bench", lambda *a, **k: None)
    run.main(
        [
            "--graph",
            "synth1k",
            "--algo",
            "bfs",
            "--tool",
            "lagraph",
            "--device",
            "host-cpu",
            "--j",
            "10000",
        ]
    )
    assert calls == [10000]


def test_select_graphs_explicit():
    gs = run.select_graphs("synth1k,bcsstk08", "all")
    assert [g.id for g in gs] == ["synth1k", "bcsstk08"]


def test_select_graphs_unknown_exits():
    with pytest.raises(SystemExit):
        run.select_graphs("nope", "all")


def test_select_graphs_default_per_algo():
    gs = run.select_graphs(None, "bfs")
    assert [g.id for g in gs] == [g.id for g in dataset.GRAPHS["bfs"]]
    # Deduped across algos.
    gs = run.select_graphs(None, "all")
    assert len(gs) == len({g.id for g in gs})


def test_select_graphs_algo_subset_union():
    # Comma-separated subset: order-preserving deduped union of the lists.
    gs = run.select_graphs(None, "bfs,pr")
    seen, expected = set(), []
    for algo in ("bfs", "pr"):
        for g in dataset.GRAPHS[algo]:
            if g.id not in seen:
                seen.add(g.id)
                expected.append(g.id)
    assert [g.id for g in gs] == expected


def test_select_graphs_algo_subset_strips_whitespace():
    assert run.select_graphs(None, "bfs, pr") == run.select_graphs(None, "bfs,pr")


def test_select_graphs_unknown_algo_exits():
    with pytest.raises(SystemExit) as exc:
        run.select_graphs(None, "bogus")
    assert exc.value.code == "Unknown algorithm(s): ['bogus']"
    with pytest.raises(SystemExit) as exc:
        run.select_graphs(None, "bfs,bogus")
    assert exc.value.code == "Unknown algorithm(s): ['bogus']"


def test_skipped_records_shape():
    host = {"id": "h", "tools": {}}
    devices = [{"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "x"}]
    recs = run.skipped_records(host, devices, ["bfs"], None, "twitter7", "needs ~47.0 GB RAM")
    assert len(recs) == 1
    r = recs[0]
    assert r["status"] == "skipped"
    assert r["graph"] == "twitter7"
    assert r["host"] == "h" and r["device"] == "host-cpu" and r["tool"] == "lagraph"
    assert "needs ~47.0 GB RAM" in r["error"]


def test_skipped_records_respect_tool_filter():
    host = {"id": "h", "tools": {}}
    devices = [{"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "x"}]
    assert run.skipped_records(host, devices, ["bfs"], {"spla"}, "twitter7", "x") == []


def test_skipped_records_skip_unbuilt_tools():
    # A tool that didn't build (best-effort) gets no skipped records: the
    # bench stage skips it as 'not built' without writing records, and the
    # skipped stage must agree (a 'skipped' record claims the cell was
    # considered, which a never-built tool was not).
    host = {"id": "h", "tools": {}}
    devices = [
        {
            "id": "gt1030",
            "vendor": "nvidia",
            "type": "gpu",
            "name": "GT 1030",
            "opencl": {"platform": 0, "device": 1},
        },
        {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "x"},
    ]
    # Only lagraph built: the gpu device's spla+gunrock cells get no records.
    recs = run.skipped_records(host, devices, ["bfs"], None, "twitter7", "x", available={"lagraph"})
    assert [(r["device"], r["tool"]) for r in recs] == [("host-cpu", "lagraph")]


def test_skipped_records_gunrock_per_backend():
    # Gunrock is keyed per backend: an nvidia-only build records the nvidia
    # GPU's cells but not the AMD GPU's.
    host = {"id": "h", "tools": {}}
    devices = [
        {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "GT 1030"},
        {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "RX 6750 XT"},
    ]
    recs = run.skipped_records(
        host, devices, ["bfs"], None, "twitter7", "x", available={"gunrock:nvidia"}
    )
    assert [(r["device"], r["tool"]) for r in recs] == [("gt1030", "gunrock")]


def test_skipped_records_available_superset_is_noop():
    # When every applicable tool is built, filtering by `available` changes
    # nothing: the filter is a no-op, not a behavior change.
    host = {"id": "h", "tools": {}}
    devices = [
        {
            "id": "gt1030",
            "vendor": "nvidia",
            "type": "gpu",
            "name": "GT 1030",
            "opencl": {"platform": 0, "device": 1},
        },
        {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "RX 6750 XT"},
        {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "x"},
    ]
    all_built = {"spla", "gunrock:nvidia", "gunrock:amd", "lagraph"}
    assert run.skipped_records(
        host, devices, ["bfs", "pr"], None, "twitter7", "x", available=all_built
    ) == run.skipped_records(host, devices, ["bfs", "pr"], None, "twitter7", "x")


def test_run_main_passthrough_and_resume(run_env, monkeypatch):
    captured = {}

    def fake_run_bench(
        host,
        devices,
        algos,
        tool_filter,
        graphs,
        params,
        out,
        completed=None,
        available_tools=None,
        excluded=None,
    ):
        captured.update(
            host=host,
            devices=devices,
            algos=algos,
            tool_filter=tool_filter,
            graphs=graphs,
            params=params,
            out=out,
            completed=completed,
        )

    monkeypatch.setattr(benchmark, "run_bench", fake_run_bench)
    run_env.write_text(json.dumps(_ok_rec()) + "\n")

    rc = run.main(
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
        ]
    )
    assert rc == 0
    assert captured["host"]["id"] == "testhost"
    assert [d["id"] for d in captured["devices"]] == ["host-cpu"]
    assert captured["algos"] == ["bfs"]
    assert captured["tool_filter"] == {"lagraph"}
    assert [g.id for g in captured["graphs"]["bfs"]] == ["synth1k"]
    assert captured["params"]["num_iterations"] == 3
    assert captured["out"] == str(run_env)
    # Resume: the existing ok cell is passed to run_bench as completed.
    assert captured["completed"] == {("testhost", "host-cpu", "lagraph", "bfs", "synth1k")}


def test_run_main_default_respects_per_algo_catalog(run_env, monkeypatch):
    # Without --graph, run must bench each algo only on ITS catalog's graphs.
    # The catalog deliberately excludes OOM-prone cells (e.g. tc on twitter7 /
    # mycielskian19); flattening the union onto every algo would bench them.
    captured = {}
    monkeypatch.setattr(
        benchmark,
        "run_bench",
        lambda host, devices, algos, tool_filter, graphs, params, out, completed=None, available_tools=None, excluded=None: (
            captured.update(graphs=graphs, algos=algos)
        ),
    )
    rc = run.main(["--device", "host-cpu", "--tool", "lagraph", "--algo", "all"])
    assert rc == 0
    for algo in captured["algos"]:
        catalog_ids = {g.id for g in dataset.GRAPHS[algo]}
        benched = {g.id for g in captured["graphs"][algo]}
        assert benched <= catalog_ids, (
            f"{algo}: benched {sorted(benched - catalog_ids)} outside its catalog"
        )
    # The catalogs differ per algo, so the per-algo lists must too: tc's list
    # is a strict subset of bfs's (tc excludes graphs bfs includes).
    assert {g.id for g in captured["graphs"]["tc"]} < {g.id for g in captured["graphs"]["bfs"]}


def test_run_main_explicit_graph_overrides_catalog(run_env, monkeypatch):
    # An explicit --graph is honored for every requested algo even when it is
    # outside that algo's catalog (the user asked for that specific cell),
    # matching `bench`'s behavior.
    captured = {}
    monkeypatch.setattr(
        benchmark,
        "run_bench",
        lambda host, devices, algos, tool_filter, graphs, params, out, completed=None, available_tools=None, excluded=None: (
            captured.update(graphs=graphs, algos=algos)
        ),
    )
    # twitter7 is in bfs's catalog but NOT tc's; requesting it explicitly for tc
    # must still run tc on it.
    rc = run.main(
        ["--device", "host-cpu", "--tool", "lagraph", "--algo", "tc", "--graph", "twitter7"]
    )
    assert rc == 0
    assert {g.id for g in captured["graphs"]["tc"]} == {"twitter7"}


def test_run_main_rerun_clears_completed(run_env, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        benchmark,
        "run_bench",
        lambda host, devices, algos, tool_filter, graphs, params, out, completed=None, available_tools=None, excluded=None: (
            captured.update(completed=completed)
        ),
    )
    run_env.write_text(json.dumps(_ok_rec()) + "\n")
    run.main(
        [
            "--graph",
            "synth1k",
            "--algo",
            "bfs",
            "--tool",
            "lagraph",
            "--device",
            "host-cpu",
            "--rerun",
        ]
    )
    assert captured["completed"] == set()


def test_run_main_infeasible_graph_records_skipped(run_env, monkeypatch, capsys):
    monkeypatch.setattr(
        download,
        "plan",
        lambda: [
            {"id": "synth1k", "feasible": True, "reasons": []},
            {
                "id": "twitter7",
                "feasible": False,
                "reasons": ["needs ~47.0 GB RAM, 31.0 GB available"],
            },
        ],
    )
    captured = {}
    monkeypatch.setattr(
        benchmark,
        "run_bench",
        lambda host, devices, algos, tool_filter, graphs, params, out, completed=None, available_tools=None, excluded=None: (
            captured.update(graphs=graphs)
        ),
    )
    rc = run.main(
        [
            "--graph",
            "synth1k,twitter7",
            "--algo",
            "bfs",
            "--tool",
            "lagraph",
            "--device",
            "host-cpu",
        ]
    )
    assert rc == 0
    recs = [json.loads(line) for line in run_env.read_text().splitlines() if line.strip()]
    assert len(recs) == 1
    assert recs[0]["status"] == "skipped"
    assert recs[0]["graph"] == "twitter7"
    assert [g.id for g in captured["graphs"]["bfs"]] == ["synth1k"]
    assert "infeasible" in capsys.readouterr().out


def test_run_main_skipped_record_written_once(run_env, monkeypatch):
    monkeypatch.setattr(
        download,
        "plan",
        lambda: [
            {"id": "synth1k", "feasible": True, "reasons": []},
            {"id": "twitter7", "feasible": False, "reasons": ["needs RAM"]},
        ],
    )
    monkeypatch.setattr(benchmark, "run_bench", lambda *a, **k: None)
    run.main(
        [
            "--graph",
            "synth1k,twitter7",
            "--algo",
            "bfs",
            "--tool",
            "lagraph",
            "--device",
            "host-cpu",
        ]
    )
    first = run_env.read_text()
    run.main(
        [
            "--graph",
            "synth1k,twitter7",
            "--algo",
            "bfs",
            "--tool",
            "lagraph",
            "--device",
            "host-cpu",
        ]
    )
    assert run_env.read_text() == first  # idempotent


def test_run_main_auto_registers_new_host(tmp_path, monkeypatch):
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": []}))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    monkeypatch.setattr(collect, "detect_cpu", lambda: I7_4790)
    monkeypatch.setattr(collect, "detect_opencl", lambda: [])
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(build_all, "detect_backends", lambda: [])
    monkeypatch.setattr(run, "spla_built", lambda root=None: True)
    monkeypatch.setattr(run, "gunrock_built", lambda root=None, backend="nvidia": True)
    monkeypatch.setattr(run, "lagraph_built", lambda root=None: True)
    monkeypatch.setattr(run, "graphs_ready", lambda graphs: [])
    monkeypatch.setattr(
        download,
        "plan",
        lambda: [{"id": g, "feasible": True, "reasons": []} for g in dataset.GRAPHS_DATA],
    )
    out_file = tmp_path / "runs_i7-4790.jsonl"
    monkeypatch.setattr(benchmark, "default_out", lambda host_id: str(out_file))

    calls = []

    def fake_register(argv):
        calls.append(argv)
        doc = json.loads(hosts_file.read_text())
        doc["hosts"].append(dict(HOST, id=argv[1]))
        hosts_file.write_text(json.dumps(doc))
        return 0

    monkeypatch.setattr(register, "main", fake_register)
    monkeypatch.setattr(benchmark, "run_bench", lambda *a, **k: None)

    rc = run.main(
        ["--graph", "synth1k", "--algo", "bfs", "--tool", "lagraph", "--device", "host-cpu"]
    )
    assert rc == 0
    assert calls == [["--host", "i7-4790"]]  # derived slug (CPU-only machine)


def test_prepare_graphs_download_failure_exits(tmp_path, monkeypatch):
    # A persistent download failure (e.g. MD5 mismatch after re-fetch) must
    # stop the pipeline with a clear message, not a raw traceback.
    g = dataset.GRAPHS_DATA["bcsstk08"]
    monkeypatch.setattr(g, "path_original", lambda: tmp_path / "bcsstk08.mtx", raising=False)

    def boom(gid):
        raise RuntimeError(f"MD5 mismatch for {gid}.mtx.gz (after re-fetch)")

    monkeypatch.setattr(download, "download_graph", boom)
    with pytest.raises(SystemExit) as exc:
        run._prepare_graphs([g])
    assert "bcsstk08" in str(exc.value)
    assert "MD5 mismatch" in str(exc.value)


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(
            urllib.error.URLError("Name or service not known"),
            id="urlerror-dns",
        ),
        pytest.param(OSError(28, "No space left on device"), id="oserror-enospc"),
        # Mid-stream CDN drop with a declared Content-Length: NOT an OSError,
        # so it needs the explicit http.client.HTTPException in the catch.
        pytest.param(
            http.client.IncompleteRead(b"partial", 6_500_000_000),
            id="http-incompleteread",
        ),
    ],
)
def test_prepare_graphs_download_failure_exits_actionably(tmp_path, monkeypatch, exc):
    # A download failure (network, mid-stream HTTP drop, or disk) must stop
    # the pipeline with an actionable message (which graph, the reason, the
    # offline options), not a raw traceback.
    g = dataset.GRAPHS_DATA["bcsstk08"]
    monkeypatch.setattr(g, "path_original", lambda: tmp_path / "bcsstk08.mtx", raising=False)

    def boom(gid):
        raise exc

    monkeypatch.setattr(download, "download_graph", boom)
    with pytest.raises(SystemExit) as excinfo:
        run._prepare_graphs([g])
    msg = str(excinfo.value)
    assert "bcsstk08" in msg
    assert str(exc) in msg
    assert "data extract bcsstk08" in msg
    assert "dataset/cache" in msg


def test_run_source_flag_is_int(run_env, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        benchmark,
        "run_bench",
        lambda host, devices, algos, tool_filter, graphs, params, out, completed=None, available_tools=None, excluded=None: (
            captured.update(params=params)
        ),
    )
    run.main(
        [
            "--graph",
            "synth1k",
            "--algo",
            "bfs",
            "--tool",
            "lagraph",
            "--device",
            "host-cpu",
            "--source",
            "5",
        ]
    )
    assert captured["params"]["source"] == 5


def test_run_main_ambiguous_fingerprint_hard_stops(tmp_path, monkeypatch):
    # Two identical registry entries match the live fingerprint: run must
    # hard-stop (like register), NOT auto-register a third duplicate.
    twin = dict(HOST, id="testhost-b")
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": [dict(HOST), twin]}))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    monkeypatch.setattr(collect, "detect_cpu", lambda: I7_4790)
    monkeypatch.setattr(collect, "detect_opencl", lambda: [])

    with pytest.raises(SystemExit) as exc:
        run.resolve_or_register(SimpleNamespace(host=None))
    msg = str(exc.value)
    assert "testhost" in msg and "testhost-b" in msg
    assert "--host" in msg
    # No duplicate was auto-registered.
    assert len(json.loads(hosts_file.read_text())["hosts"]) == 2
