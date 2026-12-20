#!/usr/bin/env python3
"""
Generate small synthetic undirected graphs used as MOCK data for the smoke bench.

Creates dataset/<id>.mtx (Matrix Market, directed storage, one entry per edge)
and registers the graphs in metafiles/dataset.json. Registration is idempotent
from the FIRST run: existing entries are updated in place (position preserved),
so a fresh-checkout run reproduces the committed dataset.json byte-for-byte.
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


def undirected_closure_count(edges):
    """Directed-arc count of the undirected closure of ``edges``.

    Mirrors spla's convert/loader: for each stored arc ``(i, j)`` add ``(i, j)``
    and, when ``i != j``, the reverse ``(j, i)``; self-loops count once and
    duplicate arcs collapse. This is the entry count of the ``.conv`` edge list
    that every tool benchmarks (the undirected closure).
    """
    arcs = set()
    for i, j in edges:
        arcs.add((i, j))
        if i != j:
            arcs.add((j, i))
    return len(arcs)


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
        # Every tool benchmarks the UNDIRECTED CLOSURE (spla via --undirected,
        # gunrock/lagraph via the .conv edge list), so the honest nnz for
        # normalization is the closure's arc count -- stored ∪ reverse,
        # self-loops counted once -- NOT the MTX's one-entry-per-edge storage.
        # "unordered" (both directions) matches the real graphs and lets the
        # dashboard halve nnz to recover the undirected edge count.
        "type": "unordered",
        "deg-avg": round(avg, 5),
        "deg-sd": round(sd, 5),
        "deg-min": min(deg),
        "deg-max": max(deg),
        "deg-distribution": deg_distribution(deg),
        "size": f"{n} {n} {undirected_closure_count(edges)}",
    }


def _register(dataset_dir, meta_path):
    """Generate the synth .mtx files and (re)register them in dataset.json.

    Existing entries are updated IN PLACE (position preserved) so a run on a
    fresh checkout reproduces the committed dataset.json byte-for-byte; an
    entry is appended only if it is absent (first-ever registration).
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(meta_path.read_text())
    graphs = meta["graphs"]

    for name, (n, m) in GRAPHS.items():
        edges = generate(n, m, SEED)
        mtx_path = dataset_dir / f"{name}.mtx"
        write_mtx(mtx_path, n, edges)
        entry = dataset_entry(name, n, edges)
        source_file = f"{name}.mtx"
        for idx, g in enumerate(graphs):
            if g.get("source-file") == source_file:
                graphs[idx] = entry
                break
        else:
            graphs.append(entry)
        print(f"Generated {mtx_path} ({n} vertices, {len(edges)} edges)")

    # indent=2 matches the committed file's style: a different indent would
    # reformat the ENTIRE dataset.json on every regeneration (a huge diff).
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")


def main(argv=None):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    meta_path = config.METAFILES / "dataset.json"
    _register(config.DATASET, meta_path)
    print(f"Updated {meta_path}")
    print("Next: run graphbench convert (needs built spla) to produce .conv files")
    return 0


if __name__ == "__main__":
    main()
