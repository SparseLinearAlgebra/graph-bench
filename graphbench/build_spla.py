"""Build spla (OpenCL) with cmake + ninja into deps/spla/build/.

Produces the four algorithm examples (bfs, sssp, pr, tc) plus the convert
tool used for dataset preparation (.mtx -> .conv).
"""

import argparse
import itertools
import subprocess

from . import config, preflight

SPLA_PATH = config.DEPS / "spla"
SPLA_BUILD = SPLA_PATH / "build"
SPLA_TARGETS = ["bfs", "sssp", "pr", "tc", "convert"]


def build(args):
    preflight.check_tools({"cmake": "spla build", "ninja": "spla build (Ninja generator)"})
    try:
        print(f"Build spla inside {SPLA_PATH} directory")
        subprocess.check_call(
            [
                "cmake",
                str(SPLA_PATH),
                "-B",
                str(SPLA_BUILD),
                "-G",
                "Ninja",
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
    parser.add_argument("--j", default=4, help="Number of threads used to build")
    args = parser.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    exit(main())
