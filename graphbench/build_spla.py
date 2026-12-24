"""Build spla (OpenCL) with cmake into deps/spla/build/.

Produces the four algorithm examples (bfs, sssp, pr, tc), the convert tool
used for dataset preparation (.mtx -> .conv), and the opencl_enum
device-enumeration tool (see opencl_enum.py).
"""

import argparse
import itertools
import platform
import subprocess

from . import config, preflight

SPLA_PATH = config.DEPS / "spla"
SPLA_BUILD = SPLA_PATH / "build"
SPLA_TARGETS = ["bfs", "sssp", "pr", "tc", "convert", "opencl_enum"]
# Adds the opencl_enum device-enumeration tool (see opencl_enum.py). Applied at
# build time, like the gunrock patches (submodules are never edited in place).
SPLA_OPENCL_ENUM_PATCH = config.ROOT / "patches" / "spla-opencl-enum.patch"
_OPENCL_ENUM_MARKER = "add_executable(opencl_enum"
# Wires the already-parsed --undirected option into the four example loaders so
# spla benchmarks the undirected closure (matching gunrock/lagraph's .conv).
# Applied at build time, like the opencl_enum patch (submodules are never
# edited in place).
SPLA_UNDIRECTED_PATCH = config.ROOT / "patches" / "spla-undirected.patch"
_UNDIRECTED_MARKER = 'args["undirected"].as<bool>()'
# Makes `spla convert` write a weighted (real general) .conv with i j w
# triples instead of dropping weights (pattern). Without this, gunrock and
# LAGraph benchmark an unweighted graph while spla benchmarks the weighted
# .mtx, so their sssp answers are not comparable. Applied at build time.
SPLA_WEIGHTED_CONV_PATCH = config.ROOT / "patches" / "spla-weighted-conv.patch"
_WEIGHTED_CONV_MARKER = "matrix coordinate real general"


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


def _apply_undirected_patch():
    """Wire --undirected into the four example loaders. Idempotent.

    The marker is checked in examples/bfs.cpp (the first of the four files the
    patch touches); a present marker means the patch was already applied.
    """
    bfs_file = SPLA_PATH / "examples" / "bfs.cpp"
    if not bfs_file.exists():
        print(f"WARNING: {bfs_file} not found; skipping undirected patch")
        return 0
    if _UNDIRECTED_MARKER in bfs_file.read_text():
        print("undirected patch already applied; skipping")
        return 0
    if not SPLA_UNDIRECTED_PATCH.exists():
        print(f"ERROR: patch not found: {SPLA_UNDIRECTED_PATCH}")
        return 1
    print(f"Applying {SPLA_UNDIRECTED_PATCH.name} to spla...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(SPLA_UNDIRECTED_PATCH)],
        cwd=str(SPLA_PATH),
        capture_output=True,
        text=True,
    )
    # 0 = all hunks applied, 1 = some hunks already applied (safe with --forward)
    if result.returncode not in (0, 1):
        print("Failed to apply undirected patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("undirected patch applied")
    return 0


def _apply_weighted_conv_patch():
    """Write weights into .conv output (real general, i j w). Idempotent."""
    io_file = SPLA_PATH / "src" / "io.cpp"
    if not io_file.exists():
        print(f"WARNING: {io_file} not found; skipping weighted-conv patch")
        return 0
    if _WEIGHTED_CONV_MARKER in io_file.read_text():
        print("weighted-conv patch already applied; skipping")
        return 0
    if not SPLA_WEIGHTED_CONV_PATCH.exists():
        print(f"ERROR: patch not found: {SPLA_WEIGHTED_CONV_PATCH}")
        return 1
    print(f"Applying {SPLA_WEIGHTED_CONV_PATCH.name} to spla...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(SPLA_WEIGHTED_CONV_PATCH)],
        cwd=str(SPLA_PATH),
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1):
        print("Failed to apply weighted-conv patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("weighted-conv patch applied")
    return 0


def build(args):
    preflight.check_tools({"cmake": "spla build", "patch": "spla patches"})
    # An uninitialized submodule is an empty dir: without this check the
    # failure surfaces as a cryptic CMake error ("does not appear to contain
    # CMakeLists.txt"), not the obvious cause.
    if not (SPLA_PATH / "CMakeLists.txt").exists():
        print(
            f"error: {SPLA_PATH} is not a spla checkout (no CMakeLists.txt). "
            f"Initialize the submodule first: git submodule update --init deps/spla"
        )
        return 1
    if _apply_opencl_enum_patch() != 0:
        return 1
    if _apply_undirected_patch() != 0:
        return 1
    if _apply_weighted_conv_patch() != 0:
        return 1
    try:
        print(f"Build spla inside {SPLA_PATH} directory")
        subprocess.check_call(
            [
                "cmake",
                str(SPLA_PATH),
                "-B",
                str(SPLA_BUILD),
                "-DCMAKE_BUILD_TYPE=Release",
                # Flatten a multi-config (Windows/VS) build's executables +
                # DLL into the build root (no-op on single-config platforms).
                *config.runtime_output_flatten_args(str(SPLA_BUILD)),
                # Optional override; callers that build via a minimal namespace
                # (build_all.py, run.py) don't set it, so default to none.
                *getattr(args, "extra_cmake", []),
            ]
        )
        # opencl_enum is gated off on MSVC (see the patch) and is a device-
        # enumeration utility, not a benchmark target, so skip requesting it on
        # Windows (where the CI uses MSVC); the target would not exist there.
        targets = [
            t for t in SPLA_TARGETS if not (t == "opencl_enum" and platform.system() == "Windows")
        ]
        # --config Release: multi-config generators (Windows/VS) default to
        # Debug, which is wrong for benchmark binaries; a no-op on
        # single-config generators (the build type is fixed at configure).
        subprocess.check_call(
            ["cmake", "--build", str(SPLA_BUILD), "--config", "Release"]
            + list(itertools.chain(*[["-t", t] for t in targets]))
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
    parser.add_argument(
        "--extra-cmake",
        action="append",
        default=[],
        help="Extra cmake -D flag (repeatable). Use the '=' form so the "
        "'-'-prefixed value isn't parsed as an option, e.g. "
        "--extra-cmake=-DFOO=bar",
    )
    args = parser.parse_args(argv)
    preflight.check_jobs(args.j)
    return build(args)


if __name__ == "__main__":
    exit(main())
