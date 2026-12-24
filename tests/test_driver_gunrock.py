"""Characterization tests for driver_gunrock (_parse_time, _symmetric_mtx)."""

import os

import pytest

from graphbench import config, driver_gunrock


class _FakeGraph:
    """Minimal stand-in for dataset.Graph: only .id and .path() are used."""

    id = "tiny"

    def __init__(self, path):
        self._path = path

    def path(self):
        return self._path


def test_exe_names_follow_platform_extension(monkeypatch):
    # On Windows the gunrock examples are <name>.exe; the driver must append
    # the platform extension (empty on Linux/macOS) or every run is a
    # FileNotFoundError.
    monkeypatch.setattr(config, "EXECUTABLE_EXT", ".exe")
    d = driver_gunrock.DriverGunrock()
    assert (d.bfs, d.sssp, d.pr, d.tc) == ("bfs.exe", "sssp.exe", "pr.exe", "tc.exe")


def test_parse_time_happy_path(fixture_dir):
    out = (fixture_dir / "driver_gunrock_time.txt").read_bytes()
    assert driver_gunrock.DriverGunrock._parse_time(out) == 12.34


def test_parse_time_missing_line_raises(fixture_dir):
    out = (fixture_dir / "driver_gunrock_no_time.txt").read_bytes()
    with pytest.raises(ValueError, match="GPU Elapsed Time"):
        driver_gunrock.DriverGunrock._parse_time(out)


def test_symmetric_mtx_upper_triangle(fixture_dir):
    conv = fixture_dir / "driver_gunrock_conv.conv"
    tmp = driver_gunrock.DriverGunrock._symmetric_mtx(_FakeGraph(conv))
    try:
        with open(tmp) as f:
            lines = f.read().splitlines()
    finally:
        os.unlink(tmp)
    assert lines[0] == "%%MatrixMarket matrix coordinate real symmetric"
    assert lines[1] == "4 4 4"
    assert lines[2:] == ["1 2 2.5", "1 3 4", "2 4 1.5", "3 4 0.5"]
