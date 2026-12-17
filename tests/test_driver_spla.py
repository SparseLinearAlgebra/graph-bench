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
