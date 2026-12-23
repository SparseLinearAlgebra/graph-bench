"""Convert dataset .mtx graphs to .conv edge lists via spla's convert tool.

spla reads the raw 0-based .mtx; Gunrock and LAGraph read the 1-based
.conv edge list. Requires a built spla (deps/spla/build/convert).
"""

import argparse
import subprocess
import sys

from . import config, dataset

SPLA = config.DEPS / "spla"
SPLA_BUILD = SPLA / "build"
SPLA_DATA_TOOL = SPLA_BUILD / "convert"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench convert", description=__doc__)
    parser.add_argument(
        "--statsonly", default=False, help="Save only graph stats, dropping the matrix data"
    )
    args = parser.parse_args(argv)
    statsonly = args.statsonly
    if not SPLA_DATA_TOOL.exists():
        sys.exit(
            f"spla convert tool not found: {SPLA_DATA_TOOL} "
            f"(build spla first: python3 -m graphbench build spla)"
        )
    print("Convert graphs:")
    failed = []
    for graph in dataset.GRAPHS_DATA.values():
        src = graph.path_original()
        if not src.exists():
            # Partial datasets are legitimate (e.g. smoke graphs only);
            # skip what is absent, but say so explicitly.
            print(f" SKIP {graph.id}: no {src.name}")
            continue
        rc = subprocess.call(
            [
                str(SPLA_DATA_TOOL),
                f"--in={src}",
                f"--out={graph.path()}",
                f"--stats_only={statsonly}",
            ]
        )
        if rc != 0:
            failed.append(graph.id)
            print(f" FAILED {graph.id} (spla convert exit {rc})")
        else:
            print(f" Output graph to {graph.path()}")
    if failed:
        sys.exit(f"conversion failed for: {', '.join(failed)}")
    print("Done!")


if __name__ == "__main__":
    main()
