"""Prepare the benchmark dataset on this host.

Two sources:
  * ``dataset.zip`` (legacy, in the repo root) - ``extract`` pulls individual
    ``.mtx`` files out of the zip.
  * Zenodo (preferred) - ``download`` fetches per-graph ``.mtx.gz`` files
    from the manifest (metafiles/zenodo_manifest.json), MD5-verifies them
    into ``dataset/cache/`` and decompresses to ``dataset/<id>.mtx``.

``convert`` runs the spla ``convert`` tool to produce the ``.conv``
edge-lists that gunrock and lagraph consume.

Disk strategy: on hosts with limited free space, process graphs in batches
and ``clean`` between batches. On roomy hosts, ``download`` + ``convert``
materialises everything at once (``download`` defaults to the graphs the
feasibility planner deems runnable on this host).

Usage:
  python3 -m graphbench data download [graph ...]  # fetch from Zenodo (default: all feasible)
  python3 -m graphbench data plan                  # feasibility per graph (RAM + disk)
  python3 -m graphbench data extract [graph ...]   # extract .mtx from zip (default: all real)
  python3 -m graphbench data convert [graph ...]   # .mtx -> .conv via spla convert tool
  python3 -m graphbench data clean   [graph ...]   # delete .mtx and .conv
  python3 -m graphbench data status                 # show presence + sizes + free disk
"""

import argparse
import shutil
import subprocess
import sys
import urllib.error

from . import config, dataset

ZIP = config.ROOT / "dataset.zip"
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
        try:
            subprocess.run(
                ["unzip", "-o", "-q", str(ZIP), f"dataset/{g.file()}", "-d", str(config.ROOT)],
                check=True,
            )
        except subprocess.CalledProcessError as e:
            # Corrupt/truncated zip or member-name mismatch: report like the
            # other actions (message + non-zero exit), not a raw traceback.
            sys.exit(f"extraction failed for {g.identifier} (unzip exit {e.returncode})")
    print(f"Extract done. Free {free_gb():.1f} GB")


def cmd_convert(graphs):
    """Convert the given graphs via the single conversion path (convert module)."""
    from . import convert

    convert.require_tool()
    for g in graphs:
        try:
            status = convert.convert_graph(g, skip_existing=True, quiet=True)
        except subprocess.CalledProcessError as e:
            sys.exit(f"conversion failed for {g.identifier} (spla convert exit {e.returncode})")
        if status == "skipped-no-mtx":
            print(f"  SKIP (no .mtx): {g.identifier}")
        elif status == "skipped-exists":
            print(f"  skip (exists): {g.identifier}")
        else:
            print(f"  convert: {g.identifier}  (free {free_gb():.1f} GB)")
    print(f"Convert done. Free {free_gb():.1f} GB")


def cmd_clean(graphs):
    for g in graphs:
        for p in (g.path_original(), g.path()):
            if p.exists():
                p.unlink()
                print(f"  removed {p.name}")


def cmd_download(graph_args):
    from . import download

    if graph_args:
        graphs = select(graph_args)
    else:
        rows = download.plan()
        for r in rows:
            if not r["feasible"]:
                print(f"  infeasible: {r['id']} ({'; '.join(r['reasons'])})")
        graphs = [dataset.GRAPHS_DATA[g] for g in download.feasible_ids(rows)]
    failed = []
    for g in graphs:
        try:
            rc = download.download_graph(g.identifier)
        except (RuntimeError, KeyError, urllib.error.URLError) as e:
            # URLError: a 404/DNS failure is a network error, not a
            # RuntimeError - report it like the other failures.
            failed.append(g.identifier)
            print(f"  FAILED {g.identifier}: {e}")
        else:
            print(f"  {rc}: {g.identifier}")
    if failed:
        sys.exit(f"download failed for: {', '.join(failed)}")
    print("Download done.")


def cmd_plan():
    from . import download

    rows = download.plan()
    print(f"{'graph':<22} {'feasible':<10} reasons")
    for r in rows:
        mark = "yes" if r["feasible"] else "NO"
        print(f"{r['id']:<22} {mark:<10} {'; '.join(r['reasons'])}")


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
    ap.add_argument("action", choices=["download", "plan", "extract", "convert", "clean", "status"])
    ap.add_argument(
        "graphs", nargs="*", help="graph ids (default: all real; for download: all feasible)"
    )
    args = ap.parse_args(argv)
    if args.action == "plan":
        cmd_plan()
    elif args.action == "download":
        cmd_download(args.graphs)
    elif args.action == "status":
        cmd_status([])
    else:
        {"extract": cmd_extract, "convert": cmd_convert, "clean": cmd_clean}[args.action](
            select(args.graphs)
        )


if __name__ == "__main__":
    main()
