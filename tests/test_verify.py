"""Unit tests for verify.main: the OpenCL mapping is verified (against what
the spla binary actually sees) before any spla check runs on an unverified
device - the one command whose job is catching wrong-device runs."""

import pytest

from graphbench import benchmark, verify

I7_4790 = "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"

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
