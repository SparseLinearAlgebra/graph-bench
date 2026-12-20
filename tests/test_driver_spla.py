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
