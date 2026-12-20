"""Characterization tests for driver_lagraph._parse_output (all 4 algo formats).

The fixture texts reproduce the exact printf formats of the LAGraph demos
(deps/lagraph/src/benchmark/{bfs,sssp,gappagerank,tc}_demo.c):
  bfs: "parent only  pushpull trial: %2d threads: %2d src: %12ld %10.4f sec"
       (token 9; warmup "warmup: parent only, pushpull: %g sec", token 4)
  sssp: "sssp15:  threads: %2d trial: %2d source %12ld time: %10.4f sec" (token 8)
  pr:   "trial: %2d time: %10.4f sec" (token 3)
  tc:   "trial %2d: %12.6f sec rate %6.2f  # triangles: %g" (token 2;
        warmup "nthreads: %3d time: %12.6f rate: %6.2f (Sandia_ULT, one trial)",
        token 3)
"""

import tempfile
from pathlib import Path

import pytest

from graphbench import driver_lagraph
from graphbench.driver import ExecutionResult


def test_temporary_sources_file_roundtrip():
    # The sources file is created in the system temp dir (not the CWD, whose
    # name used to embed time.ctime() -- ':' is illegal in Windows file
    # names), holds the serialized sources, and is removed on exit.
    with driver_lagraph.TemporarySourcesFile([1, 2, 3]) as f:
        assert f.name.endswith(".mtx")
        assert Path(f.name).parent == Path(tempfile.gettempdir())
        assert Path(f.name).read_bytes() == driver_lagraph.make_sources_content([1, 2, 3])
    assert not Path(f.name).exists()


def test_parse_bfs(fixture_dir):
    out = (fixture_dir / "driver_lagraph_bfs.txt").read_bytes()
    res = driver_lagraph.DriverLaGraph._parse_output(out, "parent only", 9, "warmup", 4)
    assert isinstance(res, ExecutionResult)
    assert res.warm_up == pytest.approx(1.234)
    assert res.times == [pytest.approx(1.234), pytest.approx(2.0)]


def test_parse_sssp(fixture_dir):
    out = (fixture_dir / "driver_lagraph_sssp.txt").read_bytes()
    res = driver_lagraph.DriverLaGraph._parse_output(out, "sssp", 8)
    assert res.warm_up == 0
    assert res.times == [pytest.approx(1.234), pytest.approx(2.0)]


def test_parse_pr(fixture_dir):
    out = (fixture_dir / "driver_lagraph_pr.txt").read_bytes()
    res = driver_lagraph.DriverLaGraph._parse_output(out, "trial:", 3)
    assert res.warm_up == 0
    assert res.times == [pytest.approx(1.234), pytest.approx(2.0)]


def test_parse_tc(fixture_dir):
    out = (fixture_dir / "driver_lagraph_tc.txt").read_bytes()
    res = driver_lagraph.DriverLaGraph._parse_output(out, "trial ", 2, "nthreads: ", 3)
    assert res.warm_up == pytest.approx(0.5)
    assert res.times == [pytest.approx(1.234), pytest.approx(2.0)]
