"""Unit tests for verify.py.

Two concerns:

- The OpenCL mapping is verified (against what the spla binary actually
  sees) before any spla check runs on an unverified device - the one
  command whose job is catching wrong-device runs.
- The check_* functions look tool binaries up with the platform executable
  extension: on Windows the binaries carry a .exe suffix, and without it
  every cell is a false SKIP ("no binary") even though the tool is built.
"""

from types import SimpleNamespace

import pytest

from graphbench import benchmark, config, verify

I7_4790 = "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"

CONV = b"%%MatrixMarket matrix coordinate pattern general\n4 4 3\n1 2\n2 3\n3 4\n"

# A host with a CPU device (lagraph) and an OpenCL/spla device: the mapping
# check applies to the spla device, and --device/--tool filtering must shrink
# the list handed to it.
HOSTS = [
    {
        "id": "testhost",
        "cpu": I7_4790,
        "devices": [
            {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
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
]


def test_verify_verifies_opencl_mapping_with_filtered_selection(monkeypatch):
    # verify.main must pass the FINAL (post --device/--tool filtering) device
    # list and tool_filter to verify_opencl_mapping, so a stale OpenCL index is
    # caught/repaired before any spla check runs on an unverified device.
    calls = []

    def fake_mapping(devices, tool_filter=None, available_tools=None):
        calls.append(
            {"devices": devices, "tool_filter": tool_filter, "available_tools": available_tools}
        )
        raise SystemExit("mapping-check-done")

    monkeypatch.setattr(verify, "load_hosts", lambda: HOSTS)
    monkeypatch.setattr(benchmark, "verify_opencl_mapping", fake_mapping)
    with pytest.raises(SystemExit) as exc:
        verify.main(["--host", "testhost", "--device", "rx6750xt", "--tool", "spla"])
    assert str(exc.value.code) == "mapping-check-done"
    assert len(calls) == 1
    # The filtered device list (host-cpu excluded) and the tool filter reach
    # the check; available_tools defaults to None.
    assert [d["id"] for d in calls[0]["devices"]] == ["rx6750xt"]
    assert calls[0]["tool_filter"] == {"spla"}
    assert calls[0]["available_tools"] is None


def test_verify_hard_exit_before_any_checks(monkeypatch):
    # When the mapping is unresolvable, verify_opencl_mapping hard-exits;
    # verify must stop BEFORE running any checks (no check_* invoked).
    called = []

    def fake_mapping(devices, tool_filter=None, available_tools=None):
        raise SystemExit("Fix opencl.platform/device in results/hosts.json")

    def _make_fake(name):
        def fake(*a, **k):
            called.append(name)
            return ("PASS", "")

        return fake

    monkeypatch.setattr(verify, "load_hosts", lambda: HOSTS)
    monkeypatch.setattr(benchmark, "verify_opencl_mapping", fake_mapping)
    for fn in ("check_spla", "check_gunrock", "check_lagraph"):
        monkeypatch.setattr(verify, fn, _make_fake(fn))
    with pytest.raises(SystemExit) as exc:
        verify.main(["--host", "testhost"])
    assert "Fix opencl.platform/device" in str(exc.value.code)
    assert called == []  # the device loop never ran


def test_verify_repaired_opencl_indices_reach_check_spla(monkeypatch):
    # The in-place repair by verify_opencl_mapping must flow into check_spla:
    # a regression that snapshots device["opencl"] before the check (or copies
    # the devices list) would pass the call-arg/ordering tests above but feed
    # check_spla the STALE indices. Pin that the REPAIRED values arrive.
    host = {
        "id": "testhost",
        "cpu": I7_4790,
        "devices": [
            {
                "id": "rx6750xt",
                "vendor": "amd",
                "type": "gpu",
                "name": "RX 6750 XT",
                "opencl": {"platform": 5, "device": 9},  # stale
            },
        ],
        "tools": {},
    }

    def fake_mapping(devices, tool_filter=None, available_tools=None):
        # Simulate the in-place repair: mutate the device dict the caller holds.
        devices[0]["opencl"] = {"platform": 1, "device": 0}

    seen = []

    def fake_check_spla(graph, algo, platform, device_idx, niters, source, timeout):
        seen.append((platform, device_idx))
        return ("PASS", "")

    monkeypatch.setattr(verify, "load_hosts", lambda: [host])
    monkeypatch.setattr(benchmark, "verify_opencl_mapping", fake_mapping)
    monkeypatch.setattr(verify, "check_spla", fake_check_spla)
    with pytest.raises(SystemExit) as exc:
        verify.main(["--host", "testhost", "--tool", "spla", "--algo", "bfs", "--graph", "synth1k"])
    assert exc.value.code == 0  # success (no FAILs)
    # check_spla received the REPAIRED indices (1, 0), not the stale (5, 9).
    assert seen == [(1, 0)]


def test_verify_tool_filter_strips_whitespace(monkeypatch):
    # --tool "spla, gunrock" (space after the comma) must yield {"spla",
    # "gunrock"}, not {"spla", " gunrock"}: the latter would silently skip
    # gunrock cells (and mis-feed verify_opencl_mapping). Aligns with the
    # strip pattern in bench.main / run.py.
    calls = []

    def fake_mapping(devices, tool_filter=None, available_tools=None):
        calls.append(tool_filter)
        raise SystemExit("mapping-check-done")

    monkeypatch.setattr(verify, "load_hosts", lambda: HOSTS)
    monkeypatch.setattr(benchmark, "verify_opencl_mapping", fake_mapping)
    with pytest.raises(SystemExit):
        verify.main(["--host", "testhost", "--tool", "spla, gunrock"])
    assert calls == [{"spla", "gunrock"}]


# --- argument validation (bad ids must not raw-raise) -------------------------


def test_verify_unknown_graph_exits_listing_available(monkeypatch):
    # --graph with a typo'd id must exit with the available list, not a raw
    # KeyError.
    monkeypatch.setattr(verify, "load_hosts", lambda: HOSTS)
    with pytest.raises(SystemExit) as exc:
        verify.main(["--host", "testhost", "--graph", "no-such-graph"])
    msg = str(exc.value.code)
    assert "no-such-graph" in msg
    assert "synth1k" in msg  # available graphs are listed


def test_verify_unknown_algo_exits_listing_available(monkeypatch):
    # --algo with a bogus id (no --graph) must exit with the available list,
    # not a raw KeyError from dataset.GRAPHS[algo].
    monkeypatch.setattr(verify, "load_hosts", lambda: HOSTS)
    with pytest.raises(SystemExit) as exc:
        verify.main(["--host", "testhost", "--algo", "bogus"])
    msg = str(exc.value.code)
    assert "bogus" in msg
    assert "bfs" in msg  # available algos are listed


def test_verify_unknown_device_exits_listing_available(monkeypatch):
    # --device with a typo'd id must exit with the host's device ids, not
    # silently verify nothing (0 PASS, 0 FAIL, exit 0).
    monkeypatch.setattr(verify, "load_hosts", lambda: HOSTS)
    with pytest.raises(SystemExit) as exc:
        verify.main(["--host", "testhost", "--device", "bogus"])
    msg = str(exc.value.code)
    assert "bogus" in msg
    assert "host-cpu" in msg and "rx6750xt" in msg


def test_verify_device_filter_on_deviceless_host_keeps_old_behavior(monkeypatch):
    # A host that genuinely has no devices: an empty selection is not an
    # error - verify proceeds and exits 0 with no cells.
    empty_host = {"id": "emptyhost", "cpu": I7_4790, "devices": [], "tools": {}}
    monkeypatch.setattr(verify, "load_hosts", lambda: [empty_host])
    with pytest.raises(SystemExit) as exc:
        verify.main(["--host", "emptyhost", "--device", "bogus"])
    assert exc.value.code == 0


# --- executable lookup (platform extension) ----------------------------------


class _FakeGraph:
    """Minimal stand-in for dataset.Graph: only the path methods are used."""

    def __init__(self, conv_path, mtx_path=None):
        self.id = "tiny"
        self._conv = conv_path
        self._mtx = mtx_path

    def path(self):
        return self._conv

    def path_original(self):
        return self._mtx


def _fake_run(monkeypatch, calls, stdout):
    """Monkeypatch verify.subprocess.run to record argv and return `stdout`."""

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(verify.subprocess, "run", fake_run)


def test_check_spla_uses_platform_exe_ext(tmp_path, monkeypatch):
    build = tmp_path / "spla_build"
    build.mkdir()
    (build / "bfs.exe").touch()
    monkeypatch.setattr(verify, "SPLA_BUILD", build)
    monkeypatch.setattr(config, "EXECUTABLE_EXT", ".exe")
    mtx = tmp_path / "g.mtx"
    mtx.touch()
    g = _FakeGraph(None, mtx)
    calls = []
    _fake_run(monkeypatch, calls, "CHECK acc\n")
    st, msg = verify.check_spla(g, "bfs", 0, 0, 1, 0, None)
    assert st == "PASS"
    assert calls[0][0] == str(build / "bfs.exe")


def test_check_spla_skips_when_only_extless_binary(tmp_path, monkeypatch):
    # With EXECUTABLE_EXT=".exe" an extension-less binary is not the one the
    # lookup wants: the cell is SKIP ("no binary"), not executed.
    build = tmp_path / "spla_build"
    build.mkdir()
    (build / "bfs").touch()
    monkeypatch.setattr(verify, "SPLA_BUILD", build)
    monkeypatch.setattr(config, "EXECUTABLE_EXT", ".exe")
    mtx = tmp_path / "g.mtx"
    mtx.touch()
    g = _FakeGraph(None, mtx)
    calls = []
    _fake_run(monkeypatch, calls, "")
    st, msg = verify.check_spla(g, "bfs", 0, 0, 1, 0, None)
    assert (st, msg) == ("SKIP", "no binary")
    assert calls == []  # never invoked


def test_check_gunrock_uses_platform_exe_ext(tmp_path, monkeypatch):
    gr = tmp_path / "gunrock"
    bindir = gr / "build-nvidia" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "bfs.exe").touch()
    monkeypatch.setattr(verify, "GR_ROOT", gr)
    monkeypatch.setattr(config, "EXECUTABLE_EXT", ".exe")
    conv = tmp_path / "g.conv"
    conv.write_bytes(CONV)
    g = _FakeGraph(conv)
    calls = []
    _fake_run(monkeypatch, calls, "Number of errors : 0\n")
    st, msg = verify.check_gunrock(g, "bfs", "nvidia", 1, 0, None)
    assert st == "PASS"
    assert calls[0][0] == str(bindir / "bfs.exe")


def test_check_lagraph_uses_platform_exe_ext(tmp_path, monkeypatch):
    lb = tmp_path / "lagraph_bench"
    lb.mkdir()
    (lb / "bfs_demo.exe").touch()
    monkeypatch.setattr(verify, "LAGRAPH_BUILD", lb)
    monkeypatch.setattr(config, "EXECUTABLE_EXT", ".exe")
    conv = tmp_path / "g.conv"
    conv.write_bytes(CONV)
    g = _FakeGraph(conv)
    calls = []
    _fake_run(monkeypatch, calls, "check: 1.234 sec\n")
    st, msg = verify.check_lagraph(g, "bfs", 1, 0, None)
    assert st == "PASS"
    assert calls[0][0] == str(lb / "bfs_demo.exe")


# --- lagraph pr rank-sum bounds -----------------------------------------------


def _fake_pr_run(monkeypatch, dump_values, stdout="nsinks: 0\n"):
    """Monkeypatch verify.subprocess.run for the pr demo: write the given
    ranks to the ANSWER_DUMP file the check reads back."""

    def fake_run(cmd, **kw):
        env = kw.get("env") or {}
        if "ANSWER_DUMP" in env:
            with open(env["ANSWER_DUMP"], "w") as f:
                for v in dump_values:
                    f.write(f"{v:.6g}\n")
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(verify.subprocess, "run", fake_run)


def _lagraph_pr_env(tmp_path, monkeypatch):
    lb = tmp_path / "lagraph_bench"
    lb.mkdir()
    (lb / "gappagerank_demo").touch()
    monkeypatch.setattr(verify, "LAGRAPH_BUILD", lb)
    conv = tmp_path / "g.conv"
    conv.write_bytes(CONV)
    return _FakeGraph(conv)


def test_check_lagraph_pr_sum_within_convergence_slack_passes(tmp_path, monkeypatch):
    # LAGr_PageRankGAP stops at L1 residual < 1e-4, so a correct answer on a
    # sink-free graph (exact sum 1.0) can sit up to ~tol/(1-d) ~ 6.7e-4 above
    # 1.0. A sum of 1.0005 is within the +1e-3 tolerance: PASS, not a
    # false FAIL.
    g = _lagraph_pr_env(tmp_path, monkeypatch)
    _fake_pr_run(monkeypatch, [0.5, 0.5005])
    st, msg = verify.check_lagraph(g, "pr", 1, 0, None)
    assert st == "PASS"


def test_check_lagraph_pr_sum_beyond_tolerance_fails(tmp_path, monkeypatch):
    # 1.002 is beyond the +1e-3 tolerance: still a FAIL (gross error).
    g = _lagraph_pr_env(tmp_path, monkeypatch)
    _fake_pr_run(monkeypatch, [0.5, 0.502])
    st, msg = verify.check_lagraph(g, "pr", 1, 0, None)
    assert st == "FAIL"
    assert "outside" in msg


def test_check_lagraph_pr_lower_bound_unchanged(tmp_path, monkeypatch):
    # The lower bound (0.15) is exact and unchanged: 0.149 still FAILs.
    g = _lagraph_pr_env(tmp_path, monkeypatch)
    _fake_pr_run(monkeypatch, [0.149])
    st, msg = verify.check_lagraph(g, "pr", 1, 0, None)
    assert st == "FAIL"
    assert "outside" in msg
