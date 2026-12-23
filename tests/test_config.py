"""Tests for config (platform constants)."""

import importlib

import pytest

from graphbench import config


def test_supported_os_maps_to_canonical_name():
    # The live OS must resolve to one of the canonical names (this test runs
    # on a supported OS in CI: linux / darwin / windows).
    assert config.SYSTEM in ("linux", "darwin", "windows")
    assert config.EXECUTABLE_EXT in ("", ".exe")
    assert config.LIBRARY_EXT in (".so", ".dylib", ".dll")


def test_unsupported_os_exits_with_actionable_message(monkeypatch):
    # An unsupported OS (FreeBSD, ...) must fail at import with a clear
    # message, not a raw KeyError from the dict lookup.
    monkeypatch.setattr(config.platform, "system", lambda: "FreeBSD")
    with pytest.raises(SystemExit) as exc:
        importlib.reload(config)
    msg = str(exc.value.code)
    assert "unsupported OS" in msg
    assert "FreeBSD" in msg
    assert "linux, darwin, windows" in msg
    # The failed reload left the module half-initialized (SYSTEM=None):
    # undo the stub and reload to restore a healthy module for other tests.
    monkeypatch.undo()
    importlib.reload(config)
    assert config.SYSTEM in ("linux", "darwin", "windows")
