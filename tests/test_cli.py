"""Characterization tests for the graphbench CLI facade (cli.main dispatch)."""

import subprocess
import sys
from pathlib import Path

import pytest

from graphbench import cli

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_validate_dispatch_returns_zero():
    # Runs the real validator against the committed results/ (hosts.json +
    # runs.jsonl); the facade must return the module's exit code (0).
    assert cli.main(["validate"]) == 0


def test_unknown_top_level_command_exits_two():
    # argparse rejects the invalid choice with the standard exit code 2.
    with pytest.raises(SystemExit) as exc:
        cli.main(["definitely-not-a-command"])
    assert exc.value.code == 2


def test_no_args_returns_two():
    assert cli.main([]) == 2


def test_help_exits_zero():
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0


def test_bare_group_returns_two():
    # A group with no subcommand prints its subcommand list and fails
    # (render; bare `build` is the exception - it builds everything).
    assert cli.main(["render"]) == 2


def test_bare_build_dispatches_to_build_all(monkeypatch):
    from graphbench import build_all

    calls = []
    monkeypatch.setattr(build_all, "main", lambda argv: calls.append(argv) or 0)
    assert cli.main(["build"]) == 0
    assert calls == [[]]


def test_build_flags_dispatch_to_build_all(monkeypatch):
    # Flags after `build` are build_all's flags, not subcommands:
    # `graphbench build --tool spla` must reach build_all with the full args.
    from graphbench import build_all

    calls = []
    monkeypatch.setattr(build_all, "main", lambda argv: calls.append(argv) or 0)
    assert cli.main(["build", "--tool", "spla", "--j", "8"]) == 0
    assert calls == [["--tool", "spla", "--j", "8"]]


def test_build_tool_dispatches_to_single_tool_module(monkeypatch):
    # `build <tool>` still routes to the single-tool module, not build_all:
    # the flag-dispatch change must not swallow the subcommand path.
    from graphbench import build_spla

    calls = []
    monkeypatch.setattr(build_spla, "main", lambda argv: calls.append(argv) or 0)
    assert cli.main(["build", "spla", "--j", "2"]) == 0
    assert calls == [["--j", "2"]]


def test_build_help_shows_build_all_flags(capsys):
    # `build --help` shows build_all's flag listing, not the subcommand list.
    with pytest.raises(SystemExit) as exc:
        cli.main(["build", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--tool" in out
    assert "--backend" in out


@pytest.mark.parametrize("cmd", ["detect", "register", "run", "smoke"])
def test_new_subcommand_help_exits_zero(cmd):
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "--help"])
    assert exc.value.code == 0


def test_unknown_group_subcommand_returns_two():
    assert cli.main(["render", "bogus"]) == 2


def test_facade_import_does_not_load_matplotlib():
    # The base CLI must stay stdlib-only at startup: importing the facade in
    # a fresh interpreter must not pull in matplotlib (render figures'
    # dependency). Run in a subprocess so no other test can pollute
    # sys.modules; a missing matplotlib would also fail the import, which
    # pins the same invariant.
    code = (
        "import graphbench.cli, sys; raise SystemExit(0 if 'matplotlib' not in sys.modules else 1)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
