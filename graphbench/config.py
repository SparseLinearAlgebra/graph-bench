"""Shared paths and platform constants for the pipeline."""

import os
import pathlib
import platform

ROOT = pathlib.Path(__file__).parent.parent
DATASET = ROOT / "dataset"
DEPS = ROOT / "deps"
METAFILES = ROOT / "metafiles"

SYSTEM = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}[platform.system()]
EXECUTABLE_EXT = {"macos": "", "windows": ".exe", "linux": ""}[SYSTEM]
LIBRARY_EXT = {"macos": ".dylib", "linux": ".so", "windows": ".dll"}[SYSTEM]
DATASET_SUFFIX = ".conv"

DEFAULT_NUM_ITERATIONS = 10
DEFAULT_SOURCE_VERTEX = 0


def default_jobs() -> int:
    """Default parallel build jobs: the number of logical CPUs (>= 1).

    Falls back to 4 when the CPU count is undeterminable. Override with --j.
    """
    return os.cpu_count() or 4
