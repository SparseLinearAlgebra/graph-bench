"""Build spla (OpenCL) with cmake (Unix Makefiles) into deps/spla/build/.

Produces the four algorithm examples (bfs, sssp, pr, tc), the convert tool
used for dataset preparation (.mtx -> .conv), and the opencl_enum
device-enumeration tool (see opencl_enum.py).
"""

import argparse
import itertools
import shutil
import subprocess

from . import config, preflight

SPLA_PATH = config.DEPS / "spla"
SPLA_BUILD = SPLA_PATH / "build"
SPLA_TARGETS = ["bfs", "sssp", "pr", "tc", "convert", "opencl_enum"]
# Adds the opencl_enum device-enumeration tool (see opencl_enum.py). Applied at
# build time, like the gunrock patches (submodules are never edited in place).
SPLA_OPENCL_ENUM_PATCH = config.ROOT / "patches" / "spla-opencl-enum.patch"
_OPENCL_ENUM_MARKER = "add_executable(opencl_enum"


def _apply_opencl_enum_patch():
    """Apply the opencl_enum patch (adds the device-enumeration tool). Idempotent."""
    cmake_file = SPLA_PATH / "CMakeLists.txt"
    if not cmake_file.exists():
        print(f"WARNING: {cmake_file} not found; skipping opencl_enum patch")
        return 0
    if _OPENCL_ENUM_MARKER in cmake_file.read_text():
        print("opencl_enum patch already applied; skipping")
        return 0
    if not SPLA_OPENCL_ENUM_PATCH.exists():
        print(f"ERROR: patch not found: {SPLA_OPENCL_ENUM_PATCH}")
        return 1
    print(f"Applying {SPLA_OPENCL_ENUM_PATCH.name} to spla...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(SPLA_OPENCL_ENUM_PATCH)],
        cwd=str(SPLA_PATH),
        capture_output=True,
        text=True,
    )
    # 0 = all hunks applied, 1 = some hunks already applied (safe with --forward)
    if result.returncode not in (0, 1):
        print("Failed to apply opencl_enum patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("opencl_enum patch applied")
    return 0


def _wipe_foreign_build():
    """Wipe the build dir if it was configured with a different CMake
    generator (e.g. a pre-change Ninja build), which would otherwise trip a
    generator-mismatch error when reconfiguring with Unix Makefiles."""
    cache = SPLA_BUILD / "CMakeCache.txt"
    if not cache.exists():
        return
    for line in cache.read_text().splitlines():
        if line.startswith("CMAKE_GENERATOR:INTERNAL="):
            if line.split("=", 1)[1] != "Unix Makefiles":
                shutil.rmtree(SPLA_BUILD, ignore_errors=True)
            return


def build(args):
    preflight.check_tools({"cmake": "spla build", "patch": "spla opencl_enum patch"})
    _wipe_foreign_build()
    if _apply_opencl_enum_patch() != 0:
        return 1
    try:
        print(f"Build spla inside {SPLA_PATH} directory")
        subprocess.check_call(
            [
                "cmake",
                str(SPLA_PATH),
                "-B",
                str(SPLA_BUILD),
                "-G",
                "Unix Makefiles",
                "-DCMAKE_BUILD_TYPE=Release",
            ]
        )
        subprocess.check_call(
            ["cmake", "--build", str(SPLA_BUILD)]
            + list(itertools.chain(*[["-t", t] for t in SPLA_TARGETS]))
            + ["-j", str(args.j)]
        )
    except subprocess.CalledProcessError as error:
        print("Failed to build spla. Error:", error)
        return 1

    print("Done!")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench build spla", description=__doc__)
    parser.add_argument(
        "--j",
        default=config.default_jobs(),
        type=int,
        help="Number of threads used to build (default: nproc)",
    )
    args = parser.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    exit(main())
