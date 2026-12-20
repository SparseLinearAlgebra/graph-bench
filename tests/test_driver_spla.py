"""Characterization tests for driver_spla._parse_output."""

import pytest

from graphbench import driver_spla
from graphbench.driver import ExecutionResult


def test_parse_output_happy_path(fixture_dir):
    out = (fixture_dir / "driver_spla_happy.txt").read_bytes()
    res = driver_spla.DriverSpla._parse_output(out)
    assert isinstance(res, ExecutionResult)
    assert res.warm_up == 100.5
    assert res.times == [50.25, 51.75, 49.0]


def test_parse_output_fewer_than_three_values_raises(fixture_dir):
    out = (fixture_dir / "driver_spla_short.txt").read_bytes()
    with pytest.raises(ValueError, match="at least 3"):
        driver_spla.DriverSpla._parse_output(out)


def test_parse_output_no_timing_line_raises(fixture_dir):
    out = (fixture_dir / "driver_spla_no_timing.txt").read_bytes()
    with pytest.raises(ValueError, match=r"gpu\(ms\)"):
        driver_spla.DriverSpla._parse_output(out)


def test_parse_output_last_timing_line_wins(fixture_dir):
    out = (fixture_dir / "driver_spla_last_line_wins.txt").read_bytes()
    res = driver_spla.DriverSpla._parse_output(out)
    assert res.warm_up == 100.5
    assert res.times == [50.25, 51.75, 49.0]


def _spla_output(env=None, gpu="gpu(ms): 100.5, 50.25, 51.75, 49.0,"):
    """Build a minimal spla example output. ``env=None`` omits the env line."""
    lines = ["Loading graph from /tmp/tiny.mtx", "n=1000 m=2000"]
    if env is not None:
        lines.append(f"env: {env}")
    lines.append(gpu)
    lines.append("done")
    return ("\n".join(lines)).encode("ASCII")


def test_parse_output_env_none_raises():
    # A CPU fallback (env: none) means the gpu(ms) timings are CPU timings
    # mislabeled as GPU: refuse to parse so the bench loop records an error.
    out = _spla_output(env="none")
    with pytest.raises(ValueError, match="CPU fallback"):
        driver_spla.DriverSpla._parse_output(out)


def test_parse_output_env_device_parses():
    # A real accelerator (env: <device name>) parses normally.
    out = _spla_output(env="OpenCL Acc AMD device: AMD Radeon RX 6750 XT vendor:amd")
    res = driver_spla.DriverSpla._parse_output(out)
    assert isinstance(res, ExecutionResult)
    assert res.warm_up == 100.5
    assert res.times == [50.25, 51.75, 49.0]


def test_parse_output_no_env_line_parses():
    # Older builds without an env line still parse (backward compatible).
    out = _spla_output(env=None)
    res = driver_spla.DriverSpla._parse_output(out)
    assert isinstance(res, ExecutionResult)
    assert res.warm_up == 100.5
    assert res.times == [50.25, 51.75, 49.0]


def _spla_output_env_after_crlf(env):
    """spla output with the env line AFTER the gpu(ms) line and CRLF endings
    (Windows). The parser must handle both the position and the line endings."""
    lines = [
        "Loading graph from /tmp/tiny.mtx",
        "n=1000 m=2000",
        "gpu(ms): 100.5, 50.25, 51.75, 49.0,",
        f"env: {env}",
        "done",
    ]
    return ("\r\n".join(lines)).encode("ASCII")


def test_parse_output_env_none_after_gpu_crlf_raises():
    # A CPU fallback (env: none) still raises when the env line comes after
    # the gpu(ms) line and the output uses CRLF line endings.
    out = _spla_output_env_after_crlf("none")
    with pytest.raises(ValueError, match="CPU fallback"):
        driver_spla.DriverSpla._parse_output(out)


def test_parse_output_env_device_after_gpu_crlf_parses():
    # Same position/endings with a real accelerator parses normally.
    out = _spla_output_env_after_crlf("OpenCL Acc AMD device: AMD Radeon RX 6750 XT vendor:amd")
    res = driver_spla.DriverSpla._parse_output(out)
    assert isinstance(res, ExecutionResult)
    assert res.warm_up == 100.5
    assert res.times == [50.25, 51.75, 49.0]


def test_argv_passes_undirected_for_all_algos(monkeypatch):
    # Data contract: spla benchmarks the undirected closure (--undirected=1)
    # for ALL four algos, matching gunrock/lagraph's .conv input. Pin the argv
    # so a regression that drops the flag (or makes it conditional) is caught.
    from graphbench import dataset

    captured = {}

    def fake_check_output(cmd, **kwargs):
        captured["cmd"] = cmd
        return _spla_output(env="OpenCL Acc AMD device: AMD Radeon RX 6750 XT vendor:amd")

    monkeypatch.setattr(driver_spla.subprocess, "check_output", fake_check_output)

    drv = driver_spla.DriverSpla()
    g = dataset.GRAPH_bcsstk08
    params = {"platform": 0, "device": 0, "timeout": None, "source": 0, "num_iterations": 3}

    for algo in ("bfs", "sssp", "pr", "tc"):
        drv.run(g, algo, dict(params))
        assert "--undirected=1" in captured["cmd"], f"{algo}: --undirected=1 missing from argv"
