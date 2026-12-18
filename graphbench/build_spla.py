"""Build spla (OpenCL) with cmake (Unix Makefiles) into deps/spla/build/.

Produces the four algorithm examples (bfs, sssp, pr, tc) plus the convert
tool used for dataset preparation (.mtx -> .conv).
"""

import argparse
import itertools
import shutil
import subprocess

from . import config, preflight

SPLA_PATH = config.DEPS / "spla"
SPLA_BUILD = SPLA_PATH / "build"
SPLA_TARGETS = ["bfs", "sssp", "pr", "tc", "convert"]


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
    preflight.check_tools({"cmake": "spla build"})
    _wipe_foreign_build()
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
