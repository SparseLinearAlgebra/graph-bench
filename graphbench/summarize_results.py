#!/usr/bin/env python3
"""
Summarize results/runs.jsonl for the final results document.

Prints (to stdout, markdown):
  1. coverage matrix: host x device x tool -> ok/error counts per algo
  2. error inventory (every error record with its reason)
  3. key comparisons:
     - spla-on-GPU vs lagraph-on-CPU speedup per host (median over graphs)
     - spla vs gunrock on the same GPU (median ratio)
     - spla per-core throughput (nnz/s/core) per device, median over graphs

Usage:  python3 -m graphbench summarize
"""

import json
import statistics
from collections import defaultdict

from . import config, stats

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"
DATASET_FILE = config.ROOT / "metafiles" / "dataset.json"
ALGOS = ("bfs", "sssp", "pr", "tc")


def load():
    nnz = {}
    for g in json.loads(DATASET_FILE.read_text())["graphs"]:
        nnz[g["source-file"].removesuffix(".mtx")] = int(g["size"].split()[2])
    hosts = json.loads(HOSTS_FILE.read_text())["hosts"]
    # stats.load_runs tolerates torn final lines and non-object JSON lines
    # (warns on stderr) instead of crashing on them.
    runs = stats.load_runs(RUNS_FILE)
    return nnz, hosts, runs


def latest(runs):
    """Latest record per (host, device, tool, algo, graph)."""
    rec: dict[tuple[str, ...], dict] = {}
    for r in runs:
        key = (r["host"], r["device"], r["tool"], r["algo"], r["graph"])
        if key not in rec or r["ts"] >= rec[key]["ts"]:
            rec[key] = r
    return rec


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def fmt(x, spec=".2f"):
    return format(x, spec) if x is not None else "-"


def main(argv=None):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    nnz, hosts, runs = load()
    rec = latest(runs)

    host_order = [h["id"] for h in hosts]
    dev_tool = defaultdict(set)
    for (h, d, t, _, _), _ in rec.items():
        dev_tool[(h, d)].add(t)

    print("## Coverage (latest record per host:device:tool:algo:graph)\n")
    header = (
        "| host | device | tool | " + " | ".join(ALGOS) + " | total ok | total err | total skip |"
    )
    print(header)
    print("|" + "---|" * (8 + len(ALGOS)))
    for h in host_order:
        for (hh, d), tools in sorted(dev_tool.items()):
            if hh != h:
                continue
            for t in sorted(tools):
                cells = []
                ok = err = skip = 0
                for a in ALGOS:
                    o = sum(
                        1
                        for (h2, d2, t2, a2, g2), r in rec.items()
                        if h2 == h and d2 == d and t2 == t and a2 == a and r["status"] == "ok"
                    )
                    e = sum(
                        1
                        for (h2, d2, t2, a2, g2), r in rec.items()
                        if h2 == h and d2 == d and t2 == t and a2 == a and r["status"] == "error"
                    )
                    s = sum(
                        1
                        for (h2, d2, t2, a2, g2), r in rec.items()
                        if h2 == h and d2 == d and t2 == t and a2 == a and r["status"] == "skipped"
                    )
                    ok += o
                    err += e
                    skip += s
                    # ok/err, with /skip shown only when > 0 (a host that
                    # skipped infeasible graphs must not look identical to
                    # one that ran them)
                    cells.append(f"{o}/{e}" + (f"/{s}" if s else ""))
                print(f"| {h} | {d} | {t} | " + " | ".join(cells) + f" | {ok} | {err} | {skip} |")

    print("\n## Error inventory\n")
    errs = [(k, r) for k, r in rec.items() if r["status"] == "error"]
    for (h, d, t, a, g), r in sorted(errs):
        print(f"- {h} / {d} / {t} / {a} / {g}: {(r.get('error') or '')[:110]}")

    print("\n## spla-on-GPU vs lagraph-on-CPU (median speedup over shared graphs)\n")
    print("| host | gpu | algo | median speedup | graphs |")
    print("|---|---|---|---|---|")
    # This section is about GPU-vs-CPU speedup: only registry devices with
    # type 'gpu' qualify (pocl-cpu is a CPU device, not a GPU).
    gpu_devs = {h["id"]: {d["id"] for d in h["devices"] if d.get("type") == "gpu"} for h in hosts}
    for h in host_order:
        cpus = {
            d
            for (hh, d, t, a, g), r in rec.items()
            if hh == h and t == "lagraph" and r["status"] == "ok"
        }
        for d in sorted(cpus):
            for (hh, dd), tools in dev_tool.items():
                if hh != h or "spla" not in tools or dd == d or dd not in gpu_devs.get(h, set()):
                    continue
                for a in ALGOS:
                    ratios = []
                    for g in nnz:
                        base = rec.get((h, d, "lagraph", a, g))
                        gpu = rec.get((h, dd, "spla", a, g))
                        if (
                            base
                            and gpu
                            and base["status"] == "ok"
                            and gpu["status"] == "ok"
                            and gpu["avg_ms"] > 0
                        ):
                            ratios.append(base["avg_ms"] / gpu["avg_ms"])
                    if ratios:
                        print(f"| {h} | {dd} | {a} | {fmt(med(ratios))}x | {len(ratios)} |")

    print("\n## spla vs gunrock on the same GPU (median ratio, >1 = spla faster)\n")
    print("| host | gpu | algo | median spla/gunrock | graphs |")
    print("|---|---|---|---|---|")
    for h in host_order:
        for (hh, dd), tools in dev_tool.items():
            if hh != h or not {"spla", "gunrock"} <= tools:
                continue
            for a in ALGOS:
                ratios = []
                for g in nnz:
                    s = rec.get((h, dd, "spla", a, g))
                    gr = rec.get((h, dd, "gunrock", a, g))
                    if (
                        s
                        and gr
                        and s["status"] == "ok"
                        and gr["status"] == "ok"
                        and s["avg_ms"] > 0
                    ):
                        ratios.append(gr["avg_ms"] / s["avg_ms"])
                if ratios:
                    print(f"| {h} | {dd} | {a} | {fmt(med(ratios))}x | {len(ratios)} |")

    print("\n## spla per-core throughput (median nnz/s/core over graphs, BFS)\n")
    cores = {}
    for h in hosts:
        for d in h["devices"]:
            cores[(h["id"], d["id"])] = d.get("cores")
    print("| host | device | cores | median nnz/s/core |")
    print("|---|---|---|---|")
    for (h, d), c in sorted(cores.items()):
        if not c:
            continue
        vals = []
        for g, n in nnz.items():
            r = rec.get((h, d, "spla", "bfs", g))
            if r and r["status"] == "ok" and r["avg_ms"] > 0:
                vals.append(n / (r["avg_ms"] / 1000.0) / c)
        if vals:
            print(f"| {h} | {d} | {c} | {med(vals):,.0f} |")


if __name__ == "__main__":
    main()
