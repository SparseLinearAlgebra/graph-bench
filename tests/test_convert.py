"""Characterization tests for the single .mtx -> .conv conversion path.

spla's convert tool is faked with a small Python script that records the
argv it was invoked with and writes a deterministic .conv, so these tests
pin the exact command line and output of ``graphbench.convert.convert_graph``
-- the single path used by ``graphbench convert``, ``graphbench data convert``,
and the internal callers (``run``, ``smoke``).
"""

import stat
import subprocess

import pytest

from graphbench import config, convert, dataset, prepare_dataset

FIXTURE_MTX = b"%%MatrixMarket matrix coordinate directed real\n4 4 3\n1 2 1.0\n2 3 1.0\n3 4 1.0\n"
EXPECTED_CONV = b"%%MatrixMarket matrix coordinate pattern general\n4 4 3\n1 2\n2 3\n3 4\n"

FAKE_TOOL = """\
#!/usr/bin/env python3
import os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_TOOL_LOG"], "a") as f:
    f.write("\\t".join(args) + "\\n")
out = next(a.split("=", 1)[1] for a in args if a.startswith("--out="))
with open(out, "wb") as f:
    f.write(b"%%MatrixMarket matrix coordinate pattern general\\n4 4 3\\n1 2\\n2 3\\n3 4\\n")
"""

FAILING_TOOL = """\
#!/usr/bin/env python3
import sys
sys.exit(3)
"""


@pytest.fixture()
def fake_tool(tmp_path, monkeypatch):
    """Point the conversion path at a fake spla convert tool in tmp_path.

    Returns (tool_path, log_path); the log accumulates one tab-joined argv
    line per tool invocation.
    """
    ds = tmp_path / "dataset"
    ds.mkdir()
    (ds / "bcsstk08.mtx").write_bytes(FIXTURE_MTX)
    monkeypatch.setattr(config, "DATASET", ds)

    log = tmp_path / "tool_log.txt"
    log.touch()  # exists even when the tool is never invoked
    monkeypatch.setenv("FAKE_TOOL_LOG", str(log))
    tool = tmp_path / "convert"
    tool.write_text(FAKE_TOOL)
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(convert, "SPLA_DATA_TOOL", tool)
    return tool, log


def _argv_lines(log):
    return [line.split("\t") for line in log.read_text().splitlines()]


def test_convert_graph_pins_command_and_output(fake_tool):
    _, log = fake_tool
    status = convert.convert_graph(dataset.GRAPH_bcsstk08)
    assert status == "converted"
    conv = config.DATASET / "bcsstk08.mtx.conv"
    assert conv.read_bytes() == EXPECTED_CONV
    # No --stats_only flag when statsonly is None (spla's default).
    assert _argv_lines(log) == [
        [f"--in={config.DATASET / 'bcsstk08.mtx'}", f"--out={config.DATASET / 'bcsstk08.mtx.conv'}"]
    ]


def test_convert_graph_statsonly_flag_is_explicit(fake_tool):
    _, log = fake_tool
    assert convert.convert_graph(dataset.GRAPH_bcsstk08, statsonly=True) == "converted"
    (config.DATASET / "bcsstk08.mtx.conv").unlink()
    assert convert.convert_graph(dataset.GRAPH_bcsstk08, statsonly=False) == "converted"
    assert _argv_lines(log) == [
        [
            f"--in={config.DATASET / 'bcsstk08.mtx'}",
            f"--out={config.DATASET / 'bcsstk08.mtx.conv'}",
            "--stats_only=True",
        ],
        [
            f"--in={config.DATASET / 'bcsstk08.mtx'}",
            f"--out={config.DATASET / 'bcsstk08.mtx.conv'}",
            "--stats_only=False",
        ],
    ]


def test_convert_graph_skips_existing_conv(fake_tool):
    _, log = fake_tool
    conv = config.DATASET / "bcsstk08.mtx.conv"
    weighted = b"%%MatrixMarket matrix coordinate real general\n4 4 3\n1 2 1.0\n"
    conv.write_bytes(weighted)
    assert convert.convert_graph(dataset.GRAPH_bcsstk08, skip_existing=True) == "skipped-exists"
    assert conv.read_bytes() == weighted  # untouched
    assert log.read_text() == ""  # tool never invoked


def test_convert_graph_regenerates_pattern_conv(fake_tool):
    _, log = fake_tool
    conv = config.DATASET / "bcsstk08.mtx.conv"
    # Stale pre-weighted-format .conv: pattern banner, weights dropped.
    conv.write_bytes(b"%%MatrixMarket matrix coordinate pattern general\n4 4 3\n1 2\n2 3\n3 4\n")
    assert convert.convert_graph(dataset.GRAPH_bcsstk08, skip_existing=True) == "converted"
    assert conv.read_bytes() == EXPECTED_CONV
    assert len(_argv_lines(log)) == 1  # tool invoked despite existing file


@pytest.mark.parametrize(
    "content,expected",
    [
        (b"%%MatrixMarket matrix coordinate real general\n", True),
        (b"%%MatrixMarket matrix coordinate pattern general\n", False),
        (b"", False),
        (b"sentinel", False),
    ],
)
def test_is_weighted_conv(tmp_path, content, expected):
    p = tmp_path / "x.conv"
    p.write_bytes(content)
    assert convert._is_weighted_conv(p) is expected
    assert convert._is_weighted_conv(tmp_path / "missing.conv") is False


def test_convert_graph_missing_mtx(fake_tool):
    _, log = fake_tool
    (config.DATASET / "bcsstk08.mtx").unlink()
    assert convert.convert_graph(dataset.GRAPH_bcsstk08) == "skipped-no-mtx"
    assert log.read_text() == ""  # tool never invoked


def test_convert_graph_failure_raises(fake_tool, tmp_path, monkeypatch):
    tool = tmp_path / "failing_convert"
    tool.write_text(FAILING_TOOL)
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(convert, "SPLA_DATA_TOOL", tool)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        convert.convert_graph(dataset.GRAPH_bcsstk08)
    assert exc.value.returncode == 3


def test_cli_convert_routes_through_single_path(fake_tool, capsys):
    convert.main([])
    out = capsys.readouterr().out
    # The one graph with a .mtx is converted; the rest are skipped loudly.
    assert f"Output graph to {config.DATASET / 'bcsstk08.mtx.conv'}" in out
    assert "SKIP twitter7: no twitter7.mtx" in out
    assert "Done!" in out
    # Exactly one tool invocation, with the explicit --stats_only=False the
    # CLI passes (its --statsonly flag defaults to False).
    _, log = fake_tool
    assert _argv_lines(log) == [
        [
            f"--in={config.DATASET / 'bcsstk08.mtx'}",
            f"--out={config.DATASET / 'bcsstk08.mtx.conv'}",
            "--stats_only=False",
        ]
    ]


def test_cli_convert_reports_failures(fake_tool, tmp_path, monkeypatch, capsys):
    tool = tmp_path / "failing_convert"
    tool.write_text(FAILING_TOOL)
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(convert, "SPLA_DATA_TOOL", tool)
    with pytest.raises(SystemExit) as exc:
        convert.main([])
    assert "bcsstk08" in str(exc.value)
    assert "FAILED bcsstk08 (spla convert exit 3)" in capsys.readouterr().out


def test_data_convert_routes_through_single_path(fake_tool, capsys):
    prepare_dataset.cmd_convert([dataset.GRAPH_bcsstk08])
    out = capsys.readouterr().out
    assert "convert: bcsstk08" in out
    assert "Convert done." in out
    conv = config.DATASET / "bcsstk08.mtx.conv"
    assert conv.read_bytes() == EXPECTED_CONV
    # No --stats_only flag: the data action never passes one.
    _, log = fake_tool
    assert _argv_lines(log) == [
        [f"--in={config.DATASET / 'bcsstk08.mtx'}", f"--out={config.DATASET / 'bcsstk08.mtx.conv'}"]
    ]


def test_data_convert_skips_existing_and_missing(fake_tool, capsys):
    weighted = b"%%MatrixMarket matrix coordinate real general\n4 4 3\n1 2 1.0\n"
    (config.DATASET / "bcsstk08.mtx.conv").write_bytes(weighted)
    prepare_dataset.cmd_convert([dataset.GRAPH_bcsstk08, dataset.GRAPH_twitter7])
    out = capsys.readouterr().out
    assert "skip (exists): bcsstk08" in out
    assert "SKIP (no .mtx): twitter7" in out
    assert (config.DATASET / "bcsstk08.mtx.conv").read_bytes() == weighted


def test_data_convert_failure_exits_cleanly(fake_tool, tmp_path, monkeypatch, capsys):
    tool = tmp_path / "failing_convert"
    tool.write_text(FAILING_TOOL)
    tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(convert, "SPLA_DATA_TOOL", tool)
    with pytest.raises(SystemExit) as exc:
        prepare_dataset.cmd_convert([dataset.GRAPH_bcsstk08])
    assert "bcsstk08" in str(exc.value)
    assert "spla convert exit 3" in str(exc.value)
