"""Pytest bootstrap: put the pipeline code on sys.path.

Pre-move the modules live in scripts/ (imported top-level); post-move the
package lives at the repo root (imported as graphbench.*).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))


@pytest.fixture()
def fixture_dir():
    """Directory holding the canned output/data fixtures for the tests."""
    return Path(__file__).resolve().parent / "tests" / "fixtures"
