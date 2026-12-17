"""One-command benchmark pipeline: build -> register -> data -> bench.

Stages (each skipped when its outcome is already present):
  1. build   - spla (always), gunrock (when nvcc/hipcc is present), lagraph
               (always; clones + builds SuiteSparse:GraphBLAS on first run)
  2. host    - resolve this machine against results/hosts.json by hardware
               fingerprint; a brand-new machine is auto-registered under its
               derived hardware slug (e.g. i7-4790-gt1030-rx6750xt)
  3. data    - feasibility-plan the selected graphs (RAM + disk); infeasible
               graphs are recorded as per-cell status:"skipped" records (once)
               and skipped; missing .mtx files are downloaded from Zenodo
               (synth* graphs are generated), missing .conv via spla convert
  4. bench   - the benchmark loop, resuming from the per-host working file
               (results/runs_<host>.jsonl) unless --rerun

Usage:
  python3 -m graphbench run
  python3 -m graphbench run --graph synth1k --algo bfs --tool lagraph
  python3 -m graphbench run --rerun
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from . import (
    benchmark,
    build_all,
    build_gunrock,
    build_lagraph,
    build_spla,
    collect,
    config,
    dataset,
    download,
    hostmatch,
    preflight,
    register,
    stats,
)

# --- build-stage probes (binary presence => already built) ------------------


def spla_built(root=None):
    root = Path(root) if root is not None else config.ROOT
    return (root / "deps" / "spla" / "build" / ("bfs" + config.EXECUTABLE_EXT)).exists()


def gunrock_built(root=None, backend="nvidia"):
    root = Path(root) if root is not None else config.ROOT
    return (
        root / "deps" / "gunrock" / f"build-{backend}" / "bin" / ("bfs" + config.EXECUTABLE_EXT)
    ).exists()


def lagraph_built(root=None):
    root = Path(root) if root is not None else config.ROOT
    return (
        root
        / "deps"
        / "lagraph"
        / "build_git"
        / "src"
        / "benchmark"
        / ("bfs_demo" + config.EXECUTABLE_EXT)
    ).exists()


def _build_stage(args):
    # Each detected toolkit gets its own gunrock build (build-<backend>);
    # a host with both nvcc and hipcc builds BOTH backends.
    backends = [args.backend] if args.backend else build_all.detect_backends()

    needed = {}
    if not spla_built():
        needed.update({"cmake": "spla build", "ninja": "spla build"})
    for b in backends:
        if not gunrock_built(b):
            needed.update(
                {
                    "cmake": "gunrock build",
                    "patch": "gunrock atomic-fix patch",
                    "nvcc" if b == "nvidia" else "hipcc": f"gunrock {b} backend",
                }
            )
    if not lagraph_built():
        needed["cmake"] = "lagraph build"
    preflight.check_tools(needed)

    if not spla_built():
        if not (config.DEPS / "spla" / "CMakeLists.txt").exists():
            sys.exit("deps/spla is not initialized; run: git submodule update --init deps/spla")
        print("== Building spla ==")
        if build_spla.build(SimpleNamespace(j=args.j)):
            sys.exit("spla build failed")

    for b in backends:
        if not gunrock_built(b):
            if not (config.DEPS / "gunrock" / "CMakeLists.txt").exists():
                sys.exit(
                    "deps/gunrock is not initialized; run: git submodule update --init deps/gunrock"
                )
            print(f"== Building gunrock ({b} backend) ==")
            if build_gunrock.build(
                SimpleNamespace(
                    backend=b,
                    arch=args.arch,
                    j=args.j,
                    cc=None,
                    cxx=None,
                    cudacxx=None,
                    tests=None,
                    extra_cmake=[],
                )
            ):
                sys.exit(f"gunrock build failed ({b})")

    if not lagraph_built():
        if not (config.DEPS / "lagraph" / "CMakeLists.txt").exists():
            sys.exit(
                "deps/lagraph is not initialized; run: git submodule update --init deps/lagraph"
            )
        print("== Building lagraph (clones + builds SuiteSparse:GraphBLAS) ==")
        build_lagraph.main(["--j", str(args.j)])


# --- host resolution (auto-register a new machine) --------------------------


def _load_hosts():
    if not collect.HOSTS_FILE.exists():
        sys.exit(f"Hosts registry not found: {collect.HOSTS_FILE} (run graphbench register first)")
    return json.loads(collect.HOSTS_FILE.read_text())["hosts"]


def resolve_or_register(args):
    """Resolve this machine against the registry by fingerprint; a
    brand-new machine is auto-registered under its derived hardware slug."""
    hosts = _load_hosts()
    try:
        return hostmatch.resolve_host(hosts, explicit=args.host)
    except hostmatch.AmbiguousHostError as e:
        # Multiple registry entries match this fingerprint: hard-stop (like
        # register) instead of auto-registering a third duplicate.
        sys.exit(str(e))
    except hostmatch.HostResolutionError as e:
        if args.host:
            sys.exit(str(e))
        # A brand-new machine (zero matches): auto-register it under its
        # derived hardware slug, then resolve again.
        cpu, _gpu_names = hostmatch.live_fingerprint()
        devices = collect.detect_opencl()
        gpu_ids = [d["id"] for d in devices if d.get("type") == "gpu"]
        slug = hostmatch.derive_host_slug(cpu, gpu_ids)
        print(f"No registry match; auto-registering this machine as '{slug}' ...")
        register.main(["--host", slug])
        hosts = _load_hosts()
        try:
            return hostmatch.resolve_host(hosts, explicit=slug)
        except hostmatch.HostResolutionError as e2:
            sys.exit(str(e2))


# --- graph selection + data stage --------------------------------------------


def select_graphs(graph_arg, algo_arg):
    """Flat, deduped, order-preserving list of selected Graph objects.

    ``graph_arg=None`` selects the per-algo default lists, unioned over the
    comma-separated ``algo_arg`` subset (all algos when ``"all"``); otherwise
    the comma-separated graph ids are looked up.
    """
    if graph_arg is None:
        algos = (
            dataset.ALGORITHMS if algo_arg == "all" else [a.strip() for a in algo_arg.split(",")]
        )
        unknown = set(algos) - set(dataset.GRAPHS)
        if unknown:
            sys.exit(f"Unknown algorithm(s): {sorted(unknown)}")
        seen, out = set(), []
        for algo in algos:
            for g in dataset.GRAPHS[algo]:
                if g.id not in seen:
                    seen.add(g.id)
                    out.append(g)
        return out
    ids = [g.strip() for g in graph_arg.split(",")]
    unknown = set(ids) - set(dataset.GRAPHS_DATA.keys())
    if unknown:
        sys.exit(f"Unknown graph(s): {sorted(unknown)}")
    seen, out = set(), []
    for gid in ids:
        if gid not in seen:
            seen.add(gid)
            out.append(dataset.GRAPHS_DATA[gid])
    return out


def graphs_ready(graphs):
    """Selected graphs missing their .mtx or .conv files."""
    return [g for g in graphs if not (g.path_original().exists() and g.path().exists())]


def _prepare_graphs(graphs):
    """Materialize missing .mtx (Zenodo / synth generation / legacy zip) and
    .conv (spla convert) files for the given graphs."""
    from . import gen_smoke_graphs, prepare_dataset

    manifest = download.load_manifest()
    for g in graphs:
        if g.path_original().exists():
            continue
        if g.id in manifest["graphs"]:
            print(f"  download: {g.id}")
            try:
                download.download_graph(g.id)
            except (RuntimeError, KeyError) as e:
                # e.g. persistent MD5 mismatch after re-fetch: stop the
                # pipeline with a clear message, not a raw traceback.
                sys.exit(f"error: failed to download {g.id}: {e}")
        elif g.id.startswith(prepare_dataset.SYNTH_PREFIX):
            print(f"  generate: {g.id} (synthetic smoke graph)")
            gen_smoke_graphs.main()
        else:
            sys.exit(
                f"error: {g.id}.mtx is missing and not in the Zenodo manifest; "
                f"use `graphbench data extract {g.id}` (legacy dataset.zip)"
            )
    need_conv = [g for g in graphs if not g.path().exists()]
    if need_conv:
        prepare_dataset.cmd_convert(need_conv)


def skipped_records(host, devices, algos, tool_filter, graph_id, reason):
    """status:"skipped" records for every (device, tool, algo) cell of an
    infeasible graph (respecting the tool filter)."""
    recs = []
    for device in devices:
        for tool in benchmark.applicable_tools(device):
            if tool_filter is not None and tool not in tool_filter:
                continue
            for algo in algos:
                recs.append(
                    stats.make_record(
                        host["id"],
                        device["id"],
                        tool,
                        host.get("tools", {}).get(tool),
                        algo,
                        graph_id,
                        params={},
                        status="skipped",
                        error=reason,
                    )
                )
    return recs


# --- main ---------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graphbench run", description=__doc__)
    ap.add_argument(
        "--host",
        default=None,
        help="Host id from results/hosts.json (default: auto-detect via hardware "
        "fingerprint; a new machine is auto-registered under its derived slug)",
    )
    ap.add_argument(
        "--device", default="all", help="Device id(s) from hosts.json, comma separated, or 'all'"
    )
    ap.add_argument(
        "--algo",
        default="all",
        help="Algorithm(s) to test, comma separated [all, bfs, sssp, pr, tc]",
    )
    ap.add_argument("--tool", default="all", help="Tool to test [all, gunrock, lagraph, spla]")
    ap.add_argument(
        "--graph", help="Comma separated graph ids to run (default: all graphs of each algo)"
    )
    ap.add_argument("--num-iterations", default=10, type=int, help="Timed iterations per cell")
    ap.add_argument(
        "--source",
        default=config.DEFAULT_SOURCE_VERTEX,
        type=int,
        help="Source vertex for bfs, sssp, etc.",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-run timeout in seconds (0 = no timeout)",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Jsonl file to append results to (default: results/runs_<host>.jsonl)",
    )
    ap.add_argument(
        "--rerun", action="store_true", help="Re-run cells that already have an ok record"
    )
    ap.add_argument("--j", default=4, type=int, help="Number of threads used to build")
    ap.add_argument(
        "--backend",
        default=None,
        choices=["nvidia", "amd"],
        help="gunrock backend (default: auto-detect from nvcc/hipcc)",
    )
    ap.add_argument("--arch", default=None, help="gunrock target arch (default: auto-detect)")
    ap.add_argument(
        "--skip-build", action="store_true", help="Skip the build stage (tools already built)"
    )
    args = ap.parse_args(argv)

    # 1. Build (skipped per-tool when the binaries already exist).
    if not args.skip_build:
        _build_stage(args)

    # 2. Host resolution (auto-registers a brand-new machine).
    host = resolve_or_register(args)

    if args.device == "all":
        devices = host["devices"]
    else:
        wanted = [d.strip() for d in args.device.split(",")]
        devices = [d for d in host["devices"] if d["id"] in wanted]
        missing = set(wanted) - {d["id"] for d in devices}
        if missing:
            sys.exit(
                f"Unknown device(s) {sorted(missing)} for host '{host['id']}'. "
                f"Available: {[d['id'] for d in host['devices']]}"
            )

    algos = dataset.ALGORITHMS if args.algo == "all" else [a.strip() for a in args.algo.split(",")]
    tool_filter = None if args.tool == "all" else set(t.strip() for t in args.tool.split(","))
    selected = select_graphs(args.graph, args.algo)

    # 3. Data: feasibility plan, skipped records for infeasible graphs, then
    #    materialize the feasible ones.
    out = args.out or benchmark.default_out(host["id"])
    feasibility = {r["id"]: r for r in download.plan()}
    feasible, infeasible = [], []
    for g in selected:
        row = feasibility.get(g.id)
        if row is None or row["feasible"]:
            feasible.append(g)
        else:
            infeasible.append((g, "; ".join(row["reasons"])))

    existing = {
        (r.get("host"), r.get("device"), r.get("tool"), r.get("algo"), r.get("graph"))
        for r in stats.load_runs(out)
    }
    for g, reason in infeasible:
        print(f"infeasible: {g.id} ({reason}) - recording skipped cells")
        for rec in skipped_records(
            host, devices, algos, tool_filter, g.id, f"infeasible on this host: {reason}"
        ):
            cell = (rec["host"], rec["device"], rec["tool"], rec["algo"], rec["graph"])
            if cell not in existing:
                stats.append_run(out, rec)
                existing.add(cell)

    missing = graphs_ready(feasible)
    if missing:
        print(f"Preparing data for: {[g.id for g in missing]}")
        _prepare_graphs(missing)

    # 4. Bench (resume from the per-host working file unless --rerun).
    graphs = {algo: feasible for algo in algos}
    params = {
        "num_iterations": args.num_iterations,
        "source": args.source,
        "timeout": args.timeout or None,
    }
    completed = benchmark.completed_cells(out) if not args.rerun else set()
    benchmark.run_bench(host, devices, algos, tool_filter, graphs, params, out, completed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
