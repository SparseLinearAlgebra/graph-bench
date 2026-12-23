"""Shared paths and platform constants for the pipeline."""

import os
import pathlib
import platform

ROOT = pathlib.Path(__file__).parent.parent
DATASET = ROOT / "dataset"
DEPS = ROOT / "deps"
METAFILES = ROOT / "metafiles"


def _detect_system() -> str:
    """Canonical OS name, or an actionable SystemExit on an unsupported OS
    (FreeBSD, ...) - not a raw KeyError from the dict lookup."""
    system = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}.get(platform.system())
    if system is None:
        raise SystemExit(
            f"graphbench: unsupported OS {platform.system()!r} (supported: linux, darwin, windows)"
        )
    return system


SYSTEM = _detect_system()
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


def runtime_output_flatten_args(build_dir: str) -> list[str]:
    """CMake -D flags that flatten a multi-config build's runtime artifacts
    (executables, and on Windows the DLLs of shared libraries) into
    ``build_dir``.

    Multi-config generators (Windows/Visual Studio) append ``/<Config>`` to
    the output directory even when it is set explicitly - only the per-config
    variants (CMAKE_RUNTIME_OUTPUT_DIRECTORY_<CONFIG>) suppress the suffix
    (verified with CMake 4.5 / Ninja Multi-Config). Single-config generators
    (Linux/macOS) already emit into the target's own directory, so no flags
    are returned and the build layout is untouched.
    """
    if SYSTEM != "windows":
        return []
    return [
        f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_{cfg}={build_dir}"
        for cfg in ("RELEASE", "DEBUG", "RELWITHDEBINFO", "MINSIZEREL")
    ]
