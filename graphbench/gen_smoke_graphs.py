#!/usr/bin/env python3
"""
Generate small synthetic undirected graphs used as MOCK data for the smoke bench.

Creates dataset/<id>.mtx (Matrix Market, directed storage, one entry per edge)
and registers the graphs in metafiles/dataset.json (idempotent).
After running this, run `python3 -m graphbench convert` to produce the .conv files
(needs a built spla).

Pure Python (no numpy) so it also works on RISC-V hosts.
"""

import json
import random
import statistics

from . import config

SEED = 42

# id -> (vertices, edges)
GRAPHS = {
    "synth1k": (500, 1000),
    "synth10k": (1000, 10000),
    "synth100k": (2000, 100000),
}


def generate(n, m, seed):
    """Random undirected graph: m unique edges among n vertices (no loops)."""
    rng = random.Random(seed)
    edges: set[tuple[int, int]] = set()
    while len(edges) < m:
        i = rng.randrange(n)
        j = rng.randrange(n)
        if i != j:
            edges.add((i, j) if i < j else (j, i))
    return sorted(edges)


def degree_stats(n, edges):
    deg = [0] * n
    for i, j in edges:
        deg[i] += 1
        deg[j] += 1
    avg = sum(deg) / n
    sd = statistics.pstdev(deg)
    return deg, avg, sd


def deg_distribution(deg, bins=10):
    """Histogram of degrees as 'lo hi frac' strings (like dataset.json entries)."""
    lo, hi = 0, max(deg)
    if hi <= 0:
        return ["0 1 1.0"]
    step = max(1, (hi - lo + 1) // bins)
    out = []
    for b in range(lo, hi + 1, step):
        b_lo, b_hi = b, min(b + step, hi + 1)
        cnt = sum(1 for d in deg if b_lo <= d < b_hi)
        if cnt:
            out.append(f"{b_lo} {b_hi} {cnt / len(deg):.7f}")
    return out


def write_mtx(path, n, edges):
    lines = [
        "%%MatrixMarket matrix coordinate directed real",
        "% synthetic undirected graph (mock data for smoke bench)",
        f"{n} {n} {len(edges)}",
    ]
    lines += [f"{i + 1} {j + 1} 1.0" for i, j in edges]
    path.write_text("\n".join(lines) + "\n")


def dataset_entry(name, n, edges):
    deg, avg, sd = degree_stats(n, edges)
    return {
        "meta-info": "synthetic undirected graph (mock data for smoke bench)",
        "link": "synthetic",
        "source-file": f"{name}.mtx",
        "type": "unordered",
        "deg-avg": round(avg, 5),
        "deg-sd": round(sd, 5),
        "deg-min": min(deg),
        "deg-max": max(deg),
        "deg-distribution": deg_distribution(deg),
        "size": f"{n} {n} {2 * len(edges)}",
    }


def ensure_probe_graph(name="synth1k"):
    """Ensure ``dataset/<name>.mtx`` exists, generating it if missing.

    Unlike :func:`main`, this writes ONLY the ``.mtx`` file and does NOT touch
    ``metafiles/dataset.json`` (so it leaves no reformat/data diff). The OpenCL
    probe (``opencl_enum``) needs a tiny graph to load in order to enumerate
    devices as spla sees them; a fresh clone has no ``.mtx`` files, so without
    this the probe would fail and detection would silently fall back to
    clinfo's (unreliable) platform ordering.
    """
    if name not in GRAPHS:
        raise KeyError(f"unknown smoke graph: {name}")
    dataset_dir = config.DATASET
    dataset_dir.mkdir(parents=True, exist_ok=True)
    mtx_path = dataset_dir / f"{name}.mtx"
    if mtx_path.exists():
        return mtx_path
    n, m = GRAPHS[name]
    edges = generate(n, m, SEED)
    write_mtx(mtx_path, n, edges)
    print(f"Generated probe graph {mtx_path} ({n} vertices, {len(edges)} edges)")
    return mtx_path


def main(argv=None):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    dataset_dir = config.DATASET
    dataset_dir.mkdir(parents=True, exist_ok=True)
    meta_path = config.METAFILES / "dataset.json"
    meta = json.loads(meta_path.read_text())
    graphs = meta["graphs"]

    for name, (n, m) in GRAPHS.items():
        edges = generate(n, m, SEED)
        mtx_path = dataset_dir / f"{name}.mtx"
        write_mtx(mtx_path, n, edges)
        entry = dataset_entry(name, n, edges)
        graphs[:] = [g for g in graphs if g.get("source-file") != f"{name}.mtx"]
        graphs.append(entry)
        print(f"Generated {mtx_path} ({n} vertices, {len(edges)} edges)")

    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    print(f"Updated {meta_path}")
    print("Next: run graphbench convert (needs built spla) to produce .conv files")


if __name__ == "__main__":
    main()
