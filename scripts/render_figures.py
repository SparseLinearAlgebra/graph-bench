#!/usr/bin/env python3
"""
Render static figures for the spla README from results/.

Data sources (same as render_dashboard.py):
  results/hosts.json     host/device registry (cores per device)
  results/runs.jsonl     benchmark records
  metafiles/dataset.json graph metadata (nnz)

Figures (PNG, 150 dpi, written to --outdir, default docs/figures/):

  1. tools_vs_lagraph.png
     One subplot per algorithm, host = zhigul (the only NVIDIA host):
     bars = speedup of spla-on-v100 and gunrock-on-v100 vs LAGraph on the
     same host's CPU (baseline = 1.0 line). Shows spla vs gunrock vs
     lagraph per algo on the shared NVIDIA device.

  2. spla_portability.png
     spla on every device (all hosts): one line per host:device,
     y = nnz/s/core (throughput normalized by the device's smallest
     shader-unit count). Shows the same spla code running across
     Intel/AMD/NVIDIA/PowerVR GPUs and PoCL CPUs.

Usage:
  python3 scripts/render_figures.py [--outdir docs/figures]
                                    [--graphs g1,g2,...]
                                    [--host zhigul] [--device v100]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"
DATASET_FILE = config.ROOT / "metafiles" / "dataset.json"

ALGOS = ("bfs", "sssp", "pr", "tc")

# Representative spread across ~5 orders of magnitude of nnz.
DEFAULT_GRAPHS = [
    "1138_bus", "bcsstk08", "coAuthorsCiteseer", "hollywood-2009",
    "com-Orkut", "indochina-2004", "mycielskian19", "twitter7",
]


def load_data():
    graphs = {}
    for g in json.loads(DATASET_FILE.read_text())["graphs"]:
        gid = g["source-file"].removesuffix(".mtx")
        _rows, _cols, nnz = (int(x) for x in g["size"].split())
        graphs[gid] = nnz

    hosts = {}
    for h in json.loads(HOSTS_FILE.read_text())["hosts"]:
        for d in h["devices"]:
            hosts[(h["id"], d["id"])] = d.get("cores")

    # avg_ms indexed by (host, device, tool, algo, graph); keep the latest
    # record per key (append-only file, re-runs supersede).
    rec = {}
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
    return graphs, hosts, rec


def speedup(rec, host, dev, tool, algo, graph, base_key):
    """tool-on-dev time divided by baseline time (None if either missing)."""
    a = rec.get((host, dev, tool, algo, graph))
    b = rec.get(base_key)
    if not a or not b or b["avg_ms"] <= 0:
        return None
    return b["avg_ms"] / a["avg_ms"]


def fig_tools_vs_lagraph(rec, graphs, out, host, device, graph_list):
    """spla & gunrock on `device` vs LAGraph on the same host's CPU."""
    base_dev = "host-cpu"
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle(f"spla vs gunrock vs LAGraph — {host} / {device} "
                 f"(speedup vs LAGraph on {host} CPU)", fontsize=13, fontweight="bold")
    for ax, algo in zip(axes.flat, ALGOS):
        xs = []
        sp_vals, gr_vals = [], []
        for g in graph_list:
            base = (host, base_dev, "lagraph", algo, g)
            if base not in rec:
                continue
            xs.append(g)
            sp_vals.append(speedup(rec, host, device, "spla", algo, g, base))
            gr_vals.append(speedup(rec, host, device, "gunrock", algo, g, base))
        x = range(len(xs))
        w = 0.38
        ax.bar([i - w / 2 for i in x], [v if v else 0 for v in sp_vals],
               width=w, label=f"spla ({device})", color="#2563eb")
        ax.bar([i + w / 2 for i in x], [v if v else 0 for v in gr_vals],
               width=w, label=f"gunrock ({device})", color="#f59e0b")
        ax.axhline(1.0, color="#94a3b8", lw=1, ls="--")  # LAGraph baseline
        ax.set_yscale("log")
        ax.set_title(algo.upper(), fontweight="bold")
        ax.set_xticks(list(x))
        ax.set_xticklabels(xs, rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0][0].legend(fontsize=9, loc="upper right")
    fig.text(0.5, 0.01,
             "y = speedup vs LAGraph on the same host's CPU (log scale); "
             "dashed line = LAGraph baseline (1.0)",
             ha="center", fontsize=9, color="#64748b")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def fig_spla_portability(rec, graphs, hosts, out, graph_list):
    """spla on every device, normalized to nnz/s/core."""
    # collect (host, device) pairs that have spla records, in stable order
    pairs = sorted({(r["host"], r["device"]) for r in rec.values()
                    if r["tool"] == "spla"})
    fig, ax = plt.subplots(figsize=(12, 7))
    for (h, d) in pairs:
        cores = hosts.get((h, d))
        if not cores:
            continue
        ys, xs = [], []
        for g in graph_list:
            r = rec.get((h, d, "spla", "bfs", g))
            nnz = graphs.get(g)
            if not r or not nnz or r["avg_ms"] <= 0:
                continue
            ys.append(nnz / (r["avg_ms"] / 1000.0) / cores)
            xs.append(g)
        if not xs:
            continue
        label = f"{d} ({h})" if d == "pocl-cpu" else d
        ax.plot(xs, ys, marker="o", ms=4, lw=1.5, label=label)
    ax.set_yscale("log")
    ax.set_ylabel("nnz / s / core (BFS, log scale)", fontsize=10)
    ax.set_xlabel("graph", fontsize=10)
    ax.set_title("spla portability — same code, all devices "
                 "(throughput per smallest shader unit)", fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(config.ROOT / "docs" / "figures"))
    ap.add_argument("--graphs", default=",".join(DEFAULT_GRAPHS))
    ap.add_argument("--host", default="zhigul")
    ap.add_argument("--device", default="v100")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    graph_list = [g.strip() for g in args.graphs.split(",") if g.strip()]

    graphs, hosts, rec = load_data()
    fig_tools_vs_lagraph(rec, graphs, outdir / "tools_vs_lagraph.png",
                         args.host, args.device, graph_list)
    fig_spla_portability(rec, graphs, hosts, outdir / "spla_portability.png",
                         graph_list)


if __name__ == "__main__":
    main()
