#!/usr/bin/env python3
"""
Render static figures for the spla README from results/.

Data sources (same as render_dashboard.py):
  results/hosts.json     host/device registry (cores per device)
  results/runs.jsonl     benchmark records
  metafiles/dataset.json graph metadata (nnz)

All figures show the SAME set of graphs: those with ok records on
every platform of all figures, for all four algorithms (no failures
anywhere in any figure).

Figures (written to --outdir, default docs/figures/) in the formats
given by --formats (comma-separated, default "png"; "pdf" is vector
output for LaTeX):

  1. nvidia_comparison.png
     "Comparison on a Nvidia GPU" (spla README style): one panel per
     algorithm, host = ryzen-v100. Three bars per graph: spla on PoCL
     (CPU), spla on the V100 and Gunrock on the V100. y = relative
     speedup vs LAGraph on the host CPU (dashed 1.0 line = LAGraph
     baseline).

  2. gpu_scalability.png
     "Scalability on different GPUs" (spla README style): one panel
     per algorithm; one bar per GPU device (all five), y = spla
     throughput in edges/s per smallest shader unit.
     Floating legend with full device names and core counts.

  3. igpu_comparison.png
     "Comparison running on integrated GPUs" (spla README style):
     one panel per algorithm; one bar per integrated GPU (AMD Vega 8,
     Intel Iris Xe, IMG PowerVR), y = relative speedup vs LAGraph on
     the iGPU's own host CPU (dashed 1.0 line = CPU baseline).

Usage:
  python3 -m graphbench render figures [--outdir docs/figures]
                                    [--formats png,pdf]
"""

import argparse
import json
import re
import sys
from pathlib import Path

from . import config

# matplotlib/numpy are the optional `figures` extra: the data-loading and
# selection logic in this module is pure stdlib (and tested without the
# extra); only the plotting functions need it.
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    HAS_FIGURES_EXTRA = True
except ImportError:
    plt = None
    np = None
    HAS_FIGURES_EXTRA = False

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"
DATASET_FILE = config.ROOT / "metafiles" / "dataset.json"

ALGOS = ("bfs", "sssp", "pr", "tc")

# GPU devices for the scalability figure (bar and legend order):
# AMD Vega 8, AMD RX 6750 XT, NVIDIA Tesla V100, Intel Iris Xe, IMG PowerVR.
GPU_DEVICES = ("vega8", "rx6750xt", "v100", "irisxe", "powervr")
GPU_COLORS = {
    "powervr": "#ef4444",
    "vega8": "#f59e0b",
    "irisxe": "#2563eb",
    "rx6750xt": "#16a34a",
    "v100": "#9333ea",
}
# Integrated GPU devices for the iGPU comparison figure (bar and
# legend order): AMD Vega 8, Intel Iris Xe, IMG PowerVR.
IGPU_DEVICES = ("vega8", "irisxe", "powervr")

# Display names are read from the registry `label` field (set by
# graphbench label); the iGPU legend pairs each iGPU with its host
# CPU ("<host CPU>, <iGPU>").


def load_data():
    graphs = {}
    for g in json.loads(DATASET_FILE.read_text())["graphs"]:
        gid = g["source-file"].removesuffix(".mtx")
        _rows, _cols, nnz = (int(x) for x in g["size"].split())
        graphs[gid] = nnz

    hosts = {}
    host_cpu = {}
    for h in json.loads(HOSTS_FILE.read_text())["hosts"]:
        host_cpu[h["id"]] = h.get("cpu", "")
        for d in h["devices"]:
            hosts[(h["id"], d["id"])] = {
                "cores": d.get("cores"),
                "label": d.get("label") or d.get("name", d["id"]),
            }

    # avg_ms indexed by (host, device, tool, algo, graph); keep the latest
    # record per key (append-only file, re-runs supersede).
    rec: dict[tuple[str, ...], dict] = {}
    for line in RUNS_FILE.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") != "ok" or r.get("avg_ms") is None:
            continue
        key = (r["host"], r["device"], r["tool"], r["algo"], r["graph"])
        prev = rec.get(key)
        if prev is None or r["ts"] >= prev["ts"]:
            rec[key] = r
    return graphs, hosts, host_cpu, rec


def by_nnz(graphs, ids):
    """Order graph ids by ascending nnz (small data left, large right)."""
    return sorted(ids, key=lambda g: graphs[g])


def clean_cpu(cpu):
    """Clean a raw CPU model string for the iGPU legend: strip marketing and
    trademark noise ('13th Gen Intel(R) Core(TM) i5-1340P' ->
    'Intel Core i5-1340P')."""
    s = re.sub(r"\s+with Radeon Graphics$", "", cpu)
    s = re.sub(r"\b\d+(st|nd|rd|th) Gen\s+", "", s)
    s = re.sub(r"\((R|TM|C)\)", "", s)
    return re.sub(r"\s+", " ", s).strip()


def pick_host_for_device(rec, d):
    """(host, device) for a GPU/iGPU device id, or None when the device
    has no spla ok records. When the device has records on several
    hosts, pick deterministically (most ok records; tie ->
    lexicographically smallest host id) and warn, instead of silently
    dropping the device from the figure."""
    counts: dict[str, int] = {}
    for r in rec.values():
        if r["tool"] == "spla" and r["device"] == d:
            counts[r["host"]] = counts.get(r["host"], 0) + 1
    if not counts:
        return None
    if len(counts) > 1:
        best = min(counts, key=lambda h: (-counts[h], h))
        print(
            f"warning: device '{d}' has spla ok records on {len(counts)} hosts "
            f"({', '.join(sorted(counts))}); using '{best}' ({counts[best]} records)",
            file=sys.stderr,
        )
        return (best, d)
    return (next(iter(counts)), d)


def gpu_pairs(rec):
    """(host, device) for each GPU device, in GPU_DEVICES order."""
    return [p for p in (pick_host_for_device(rec, d) for d in GPU_DEVICES) if p]


def igpu_pairs(rec):
    """(host, device) for each iGPU device, in IGPU_DEVICES order."""
    return [p for p in (pick_host_for_device(rec, d) for d in IGPU_DEVICES) if p]


def common_graphs(rec, graphs, pairs, ipairs, host="ryzen-v100"):
    """Graphs with ok records on every platform of ALL figures, for
    all algorithms — the shared graph set."""
    plats = [
        (host, "host-cpu", "lagraph"),
        (host, "pocl-cpu", "spla"),
        (host, "v100", "spla"),
        (host, "v100", "gunrock"),
    ]
    plats += [(h, d, "spla") for h, d in pairs]
    plats += [(h, "host-cpu", "lagraph") for h, _ in ipairs]
    sel = [g for g in graphs if all((h, d, t, a, g) in rec for h, d, t in plats for a in ALGOS)]
    sel = by_nnz(graphs, sel)
    # Visual tweak: show roadNet-CA before coAuthorsCiteseer.
    if "coAuthorsCiteseer" in sel and "roadNet-CA" in sel:
        i, j = sel.index("coAuthorsCiteseer"), sel.index("roadNet-CA")
        sel[i], sel[j] = sel[j], sel[i]
    return sel


def speedup_series(rec, host, dev, tool, algo, gs, base_key):
    """Per-graph speedup of (host, dev, tool) vs the baseline record at
    base_key + (g,): None where either side is missing or has a
    non-positive avg_ms (a zero-meaningful timing is not a valid
    measurement and must not be divided by)."""
    vals: list[float | None] = []
    for g in gs:
        a = rec.get((host, dev, tool, algo, g))
        b = rec.get(base_key + (g,))
        if not a or not b or a["avg_ms"] <= 0 or b["avg_ms"] <= 0:
            vals.append(None)
        else:
            vals.append(b["avg_ms"] / a["avg_ms"])
    return vals


def save_fig(fig, out, formats):
    """Save the figure in each requested format (png rasterized at
    150 dpi, pdf as vector — for LaTeX). `out` supplies the base name."""
    for fmt in formats:
        p = out.with_suffix("." + fmt)
        if fmt == "png":
            fig.savefig(p, dpi=150)
        else:
            fig.savefig(p)
        print(f"wrote {p}")
    plt.close(fig)


def plot_bars(ax, xs, vals, width, label=None, color=None):
    """Bars with NaN gaps (keeps x positions aligned)."""
    arr = np.ma.masked_invalid(
        np.array([v if v is not None else np.nan for v in vals], dtype=float)
    )
    ax.bar(xs, arr, width=width, label=label, color=color)


def fig_nvidia_comparison(rec, graphs, hosts, gs, out, formats, host="ryzen-v100"):
    """spla & gunrock on the V100 vs spla-PoCL on the CPU; the dashed
    1.0 line is the LAGraph-on-CPU baseline (no LAGraph bar)."""
    base_dev, cpu_dev, gpu_dev = "host-cpu", "pocl-cpu", "v100"
    gpu_info = hosts.get((host, gpu_dev))
    gpu_label = gpu_info["label"] if gpu_info else gpu_dev
    series = (
        ("spla (PoCL/CPU)", cpu_dev, "spla", "#93c5fd"),
        (f"spla ({gpu_label})", gpu_dev, "spla", "#2563eb"),
        (f"gunrock ({gpu_label})", gpu_dev, "gunrock", "#f59e0b"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, algo in zip(axes.flat, ALGOS, strict=True):
        base_key = (host, base_dev, "lagraph", algo)
        x = range(len(gs))
        w = 0.25
        for si, (label, dev, tool, color) in enumerate(series):
            vals = speedup_series(rec, host, dev, tool, algo, gs, base_key)
            xs = [i + (si - 1) * w for i in x]
            plot_bars(ax, xs, vals, w, label=label, color=color)
        ax.axhline(1.0, color="#475569", lw=1, ls="--")  # LAGraph baseline
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.02)
        ax.set_title(algo.upper(), fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels(gs, rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel("speedup vs LAGraph")
    axes[0][0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save_fig(fig, out, formats)


def fig_gpu_scalability(rec, graphs, hosts, pairs, gs, out, formats):
    """spla throughput per core on every GPU device, one panel per
    algorithm; floating legend with full device names + core counts."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, algo in zip(axes.flat, ALGOS, strict=True):
        x = range(len(gs))
        w = 0.16
        # Offset by the count of PLOTTED series so a cores-less device
        # skipped by `continue` can't leave the remaining bars asymmetric.
        plotted = 0
        for h, d in pairs:
            info = hosts.get((h, d))
            cores = info["cores"] if info else None
            if not cores:
                continue
            vals: list[float | None] = []
            for g in gs:
                r = rec.get((h, d, "spla", algo, g))
                nnz = graphs.get(g)
                if not r or not nnz or r["avg_ms"] <= 0:
                    vals.append(None)
                else:
                    vals.append(nnz / (r["avg_ms"] / 1000.0) / cores)
            xs = [i + (plotted - 2) * w for i in x]
            plot_bars(
                ax, xs, vals, w, label=f"{info['label']} ({cores} cores)", color=GPU_COLORS[d]
            )
            plotted += 1
        ax.set_yscale("log")
        ax.set_title(algo.upper(), fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels(gs, rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel("edges / s / core")
    axes[0][0].legend(fontsize=9, loc="upper left", framealpha=0.55)
    fig.tight_layout()
    save_fig(fig, out, formats)


def fig_igpu_comparison(rec, graphs, hosts, host_cpu, pairs, gs, out, formats):
    """spla on the three integrated GPUs, each normalized against
    LAGraph on its own host's CPU; one panel per algorithm."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, algo in zip(axes.flat, ALGOS, strict=True):
        x = range(len(gs))
        w = 0.25
        # Offset by the count of PLOTTED series (same rationale as
        # fig_gpu_scalability).
        plotted = 0
        for h, d in pairs:
            info = hosts.get((h, d))
            cores = info["cores"] if info else None
            if not cores:
                continue
            base_key = (h, "host-cpu", "lagraph", algo)
            vals = speedup_series(rec, h, d, "spla", algo, gs, base_key)
            xs = [i + (plotted - 1) * w for i in x]
            plot_bars(
                ax,
                xs,
                vals,
                w,
                label=f"{clean_cpu(host_cpu[h])}, {info['label']}",
                color=GPU_COLORS[d],
            )
            plotted += 1
        ax.axhline(1.0, color="#475569", lw=1, ls="--")  # CPU baseline
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.02)
        ax.set_title(algo.upper(), fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels(gs, rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel("speedup vs LAGraph")
    axes[0][0].legend(fontsize=8, loc="upper left", framealpha=0.55)
    fig.tight_layout()
    save_fig(fig, out, formats)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graphbench render figures")
    ap.add_argument(
        "--outdir",
        default=str(config.ROOT / "docs" / "figures"),
        help="Output directory for the figures",
    )
    ap.add_argument("--host", default="ryzen-v100", help="Host whose devices the figures show")
    ap.add_argument(
        "--formats",
        default="png",
        help="comma-separated output formats: png, pdf (pdf is vector, for LaTeX)",
    )
    args = ap.parse_args(argv)

    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    if not formats:
        ap.error("--formats must name at least one format (png, pdf)")
    for f in formats:
        if f not in ("png", "pdf"):
            ap.error(f"unsupported format {f!r} (use png, pdf)")
    if not HAS_FIGURES_EXTRA:
        ap.error(
            "matplotlib is required for 'render figures' "
            "(install the 'figures' extra: pip install 'graphbench[figures]')"
        )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    graphs, hosts, host_cpu, rec = load_data()
    pairs = gpu_pairs(rec)
    ipairs = igpu_pairs(rec)
    gs = common_graphs(rec, graphs, pairs, ipairs, args.host)
    if not gs:
        # Writing three empty figures (and committing them over the
        # publication figures in docs/figures/) would silently corrupt the
        # published results; fail loudly instead.
        print(
            f"error: no graphs with ok records on every required platform for host "
            f"'{args.host}' (lagraph+spla on host-cpu/pocl-cpu, spla+gunrock on v100, "
            f"plus the GPU/iGPU device pairs); refusing to write empty figures. "
            f"Check that the host has ok records on all of these platforms.",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"common graphs ({len(gs)}): {', '.join(gs)}")
    fig_nvidia_comparison(
        rec, graphs, hosts, gs, outdir / "nvidia_comparison.png", formats, args.host
    )
    fig_gpu_scalability(rec, graphs, hosts, pairs, gs, outdir / "gpu_scalability.png", formats)
    fig_igpu_comparison(
        rec, graphs, hosts, host_cpu, ipairs, gs, outdir / "igpu_comparison.png", formats
    )


if __name__ == "__main__":
    main()
