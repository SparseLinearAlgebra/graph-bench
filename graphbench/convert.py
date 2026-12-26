"""Convert dataset .mtx graphs to .conv edge lists via spla's convert tool.

spla reads the raw 1-based .mtx; Gunrock and LAGraph read the 1-based
.conv edge list. Requires a built spla (deps/spla/build/convert).

This module is the single conversion path for the whole pipeline: the
``graphbench convert`` CLI, the ``graphbench data convert`` action, and the
internal callers (``run``, ``smoke``) all go through :func:`convert_graph`.
"""

import argparse
import subprocess
import sys

from . import config, dataset

SPLA = config.DEPS / "spla"
SPLA_BUILD = SPLA / "build"
SPLA_DATA_TOOL = SPLA_BUILD / ("convert" + config.EXECUTABLE_EXT)


def require_tool():
    """Exit with a clear message if spla's convert tool is not built."""
    if not SPLA_DATA_TOOL.exists():
        sys.exit(
            f"spla convert tool not found: {SPLA_DATA_TOOL} "
            f"(build spla first: python3 -m graphbench build spla)"
        )


def _is_weighted_conv(path):
    """True if *path* is a weighted ``real`` .conv (the current format).

    Pre-weighted-format .conv files carry a ``pattern`` banner and silently
    drop edge weights; they must be regenerated, not reused.
    """
    try:
        with open(path, "rb") as f:
            banner = f.readline().decode(errors="replace")
    except OSError:
        return False
    return " real " in banner


def convert_graph(graph, statsonly=None, skip_existing=False, quiet=False):
    """Convert one graph's .mtx to .conv via spla's convert tool.

    statsonly: None omits the flag (spla's default); True/False passes
    ``--stats_only=<bool>`` explicitly.
    skip_existing: treat an already-present *weighted* .conv as a no-op.
    A present but stale (``pattern``-banner or unreadable) .conv is
    regenerated instead, so hosts upgrading from the unweighted format
    do not silently keep benchmarking weights-as-1.0.
    quiet: suppress the tool's stdout.

    Returns "converted", "skipped-no-mtx", or "skipped-exists".
    Raises subprocess.CalledProcessError if the tool exits non-zero.
    """
    src = graph.path_original()
    dst = graph.path()
    if not src.exists():
        return "skipped-no-mtx"
    if skip_existing and dst.exists() and _is_weighted_conv(dst):
        return "skipped-exists"
    cmd = [str(SPLA_DATA_TOOL), f"--in={src}", f"--out={dst}"]
    if statsonly is not None:
        cmd.append(f"--stats_only={statsonly}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL if quiet else None)
    return "converted"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench convert", description=__doc__)
    parser.add_argument(
        "--statsonly", default=False, help="Save only graph stats, dropping the matrix data"
    )
    args = parser.parse_args(argv)
    require_tool()
    print("Convert graphs:")
    failed = []
    for graph in dataset.GRAPHS_DATA.values():
        try:
            status = convert_graph(graph, statsonly=args.statsonly)
        except subprocess.CalledProcessError as e:
            failed.append(graph.id)
            print(f" FAILED {graph.id} (spla convert exit {e.returncode})")
            continue
        if status == "skipped-no-mtx":
            # Partial datasets are legitimate (e.g. smoke graphs only);
            # skip what is absent, but say so explicitly.
            print(f" SKIP {graph.id}: no {graph.path_original().name}")
        else:
            print(f" Output graph to {graph.path()}")
    if failed:
        sys.exit(f"conversion failed for: {', '.join(failed)}")
    print("Done!")


if __name__ == "__main__":
    main()
