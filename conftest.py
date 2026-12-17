"""Pytest bootstrap: put the repo root (the graphbench package) on sys.path."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture()
def fixture_dir():
    """Directory holding the canned output/data fixtures for the tests."""
    return Path(__file__).resolve().parent / "tests" / "fixtures"
