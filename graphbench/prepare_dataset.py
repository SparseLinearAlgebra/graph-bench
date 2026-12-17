"""Prepare the benchmark dataset on this host.

The canonical store is ``dataset.zip`` (in the repo root). This script
extracts individual ``.mtx`` files from the zip into ``dataset/`` and runs
the spla ``convert`` tool to produce the ``.conv`` edge-lists that gunrock
and lagraph consume.

Disk strategy: on hosts with limited free space, process graphs in batches
and ``clean`` between batches. On roomy hosts, ``extract --all`` +
``convert --all`` materialises everything at once.

Usage:
  prepare_dataset.py extract [graph ...]   # extract .mtx from zip (default: all real)
  prepare_dataset.py convert [graph ...]   # .mtx -> .conv via spla convert tool
  prepare_dataset.py clean   [graph ...]   # delete .mtx and .conv
  prepare_dataset.py status                 # show presence + sizes + free disk
"""

import argparse
import shutil
import subprocess
import sys

from . import config, dataset

ZIP = config.ROOT / "dataset.zip"
CONVERT = config.DEPS / "spla" / "build" / "convert"
SYNTH_PREFIX = "synth"


def real_graphs():
    """All registered graphs except the synthetic smoke graphs."""
    return [g for g in dataset.GRAPHS_DATA.values() if not g.identifier.startswith(SYNTH_PREFIX)]


def select(graph_args):
    if not graph_args:
        return real_graphs()
    by_id = {g.identifier: g for g in dataset.GRAPHS_DATA.values()}
    unknown = [g for g in graph_args if g not in by_id]
    if unknown:
        sys.exit(f"Unknown graph(s): {unknown}")
    return [by_id[g] for g in graph_args]


def free_gb():
    du = shutil.disk_usage(config.DATASET)
    return du.free / 1e9


def cmd_extract(graphs):
    if not ZIP.exists():
        sys.exit(f"dataset.zip not found at {ZIP}")
    for g in graphs:
        dest = g.path_original()
        if dest.exists():
            print(f"  skip (exists): {g.identifier}")
            continue
        print(f"  extract: {g.identifier}  (free {free_gb():.1f} GB)")
        # -d ROOT: the zip stores entries as "dataset/<file>", so extracting
        # into ROOT lands them at ROOT/dataset/<file> regardless of CWD.
        subprocess.run(
            ["unzip", "-o", "-q", str(ZIP), f"dataset/{g.file()}", "-d", str(config.ROOT)],
            check=True,
        )
    print(f"Extract done. Free {free_gb():.1f} GB")


def cmd_convert(graphs):
    if not CONVERT.exists():
        sys.exit(f"spla convert tool not found at {CONVERT} (build spla first)")
    for g in graphs:
        src = g.path_original()
        dst = g.path()
        if not src.exists():
            print(f"  SKIP (no .mtx): {g.identifier}")
            continue
        if dst.exists():
            print(f"  skip (exists): {g.identifier}")
            continue
        print(f"  convert: {g.identifier}  (free {free_gb():.1f} GB)")
        subprocess.run(
            [str(CONVERT), f"--in={src}", f"--out={dst}"], check=True, stdout=subprocess.DEVNULL
        )
    print(f"Convert done. Free {free_gb():.1f} GB")


def cmd_clean(graphs):
    for g in graphs:
        for p in (g.path_original(), g.path()):
            if p.exists():
                p.unlink()
                print(f"  removed {p.name}")


def cmd_status(_graphs):
    print(
        f"dataset.zip: {'present' if ZIP.exists() else 'MISSING'} "
        f"({ZIP.stat().st_size / 1e9:.1f} GB)"
        if ZIP.exists()
        else "dataset.zip: MISSING"
    )
    print(f"free disk: {free_gb():.1f} GB")
    print(f"{'graph':<22} {'mtx':>10} {'conv':>10}")
    for g in real_graphs():
        m = g.path_original()
        c = g.path()
        ms = f"{m.stat().st_size / 1e6:.0f}M" if m.exists() else "-"
        cs = f"{c.stat().st_size / 1e6:.0f}M" if c.exists() else "-"
        print(f"{g.identifier:<22} {ms:>10} {cs:>10}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graphbench data", description=__doc__)
    ap.add_argument("action", choices=["extract", "convert", "clean", "status"])
    ap.add_argument("graphs", nargs="*", help="graph ids (default: all real)")
    args = ap.parse_args(argv)
    graphs = select(args.graphs) if args.action != "status" else []
    {"extract": cmd_extract, "convert": cmd_convert, "clean": cmd_clean, "status": cmd_status}[
        args.action
    ](graphs)


if __name__ == "__main__":
    main()
