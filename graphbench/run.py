"""One-command benchmark pipeline: build -> register -> data -> bench.

Stages (each skipped when its outcome is already present):
  1. build   - spla, gunrock (per detected nvcc/hipcc backend), lagraph
               (clones + builds SuiteSparse:GraphBLAS on first run).
               Best-effort: a tool that fails to build, or whose toolchain
               is missing, is skipped (with a warning) rather than fatal;
               the bench runs only the tools that actually built.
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
import http.client
import json
import sys
import urllib.error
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


def _spla_target_names():
    """spla binaries the pipeline needs (mirrors build_spla's target list).

    opencl_enum is gated off on Windows (MSVC), so it is not required there.
    """
    return [
        t + config.EXECUTABLE_EXT
        for t in build_spla.SPLA_TARGETS
        if not (t == "opencl_enum" and config.SYSTEM == "windows")
    ]


def _missing_targets(build_dir: Path, names: list[str]) -> list[str]:
    """Names from *names* that have no binary in *build_dir*."""
    return [n for n in names if not (build_dir / n).exists()]


def spla_built(root=None):
    """ALL required spla binaries exist. Probing only bfs would report a
    build that died partway (bfs built, tc not) as "built", and the run
    would fail later on the missing target."""
    root = Path(root) if root is not None else config.ROOT
    return not _missing_targets(root / "deps" / "spla" / "build", _spla_target_names())


def gunrock_built(root=None, backend="nvidia"):
    root = Path(root) if root is not None else config.ROOT
    bin_dir = root / "deps" / "gunrock" / f"build-{backend}" / "bin"
    return not _missing_targets(
        bin_dir, [t + config.EXECUTABLE_EXT for t in build_gunrock.GUNROCK_TARGETS]
    )


def lagraph_built(root=None):
    root = Path(root) if root is not None else config.ROOT
    targets_dir = root / "deps" / "lagraph" / "build_git" / "src" / "benchmark"
    return not _missing_targets(targets_dir, build_lagraph.LAGRAPH_TARGETS)


def _note_partial_build(tool: str, build_dir: Path, names: list[str]) -> None:
    """Notice a build that died partway (some, not all, targets present)."""
    if not build_dir.is_dir():
        return
    missing = _missing_targets(build_dir, names)
    if missing:
        print(f"{tool}: partially built (missing: {', '.join(missing)}); rebuilding")


def _build_stage(args):
    """Build the tools this host can build (best-effort).

    A tool that fails to build - or whose required toolchain is missing - is
    recorded and skipped, NOT fatal: the pipeline continues with whatever
    built (or was already built). This is what makes the one-command path work
    for a new user with a partial/finicky setup (e.g. a GPU toolkit that won't
    build) instead of dying before any results. Returns the set of available
    tool keys - ``{"spla", "gunrock:nvidia", "gunrock:amd", "lagraph"}`` - so
    the bench stage runs only these (an unbuilt tool is skipped rather than
    producing a wall of FileNotFoundError error records).
    """
    # Each detected toolkit gets its own gunrock build (build-<backend>);
    # a host with both nvcc and hipcc builds BOTH backends.
    backends = [args.backend] if args.backend else build_all.detect_backends()

    # cmake is a hard requirement for any build; fail fast if it's missing and
    # something still needs building (otherwise every tool would be skipped).
    if (
        not spla_built() or any(not gunrock_built(b) for b in backends) or not lagraph_built()
    ) and preflight.missing({"cmake": "all builds"}):
        preflight.check_tools({"cmake": "all builds"})

    available = set()

    # --- spla (OpenCL; needs cmake + patch for the opencl_enum patch) ---
    if spla_built():
        available.add("spla")
    else:
        # Must mirror build_spla.build's preflight ({"cmake", "patch"}): a
        # tool missing here would sys.exit inside build_spla.build, violating
        # the best-effort contract (skip with a warning, never fatal).
        missing = preflight.missing({"cmake": "spla build", "patch": "spla opencl_enum patch"})
        if missing:
            print(f"spla: {', '.join(missing)} missing; skipping")
        elif not (config.DEPS / "spla" / "CMakeLists.txt").exists():
            print(
                "spla: deps/spla is not initialized; skipping "
                "(git submodule update --init deps/spla)"
            )
        else:
            _note_partial_build("spla", config.DEPS / "spla" / "build", _spla_target_names())
            print("== Building spla ==")
            if build_spla.build(SimpleNamespace(j=args.j)):
                print("WARNING: spla build failed; continuing without spla")
            else:
                available.add("spla")

    # --- gunrock (per detected backend; needs patch + the compiler) ---
    for b in backends:
        key = f"gunrock:{b}"
        if gunrock_built(b):
            available.add(key)
            continue
        compiler = "nvcc" if b == "nvidia" else "hipcc"
        missing = preflight.missing(
            {"patch": "gunrock atomic-fix patch", compiler: f"gunrock {b} backend"}
        )
        if missing:
            print(f"gunrock ({b}): {', '.join(missing)} missing; skipping")
            continue
        if not (config.DEPS / "gunrock" / "CMakeLists.txt").exists():
            print(
                f"gunrock ({b}): deps/gunrock is not initialized; skipping "
                "(git submodule update --init deps/gunrock)"
            )
            continue
        _note_partial_build(
            f"gunrock ({b})",
            config.DEPS / "gunrock" / f"build-{b}" / "bin",
            [t + config.EXECUTABLE_EXT for t in build_gunrock.GUNROCK_TARGETS],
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
                rocm_ref=args.rocm_ref,
            )
        ):
            print(f"WARNING: gunrock ({b}) build failed; continuing without it")
        else:
            available.add(key)

    # --- lagraph (CPU; needs cmake only) ---
    if lagraph_built():
        available.add("lagraph")
    elif not (config.DEPS / "lagraph" / "CMakeLists.txt").exists():
        print(
            "lagraph: deps/lagraph is not initialized; skipping "
            "(git submodule update --init deps/lagraph)"
        )
    else:
        _note_partial_build(
            "lagraph",
            config.DEPS / "lagraph" / "build_git" / "src" / "benchmark",
            build_lagraph.LAGRAPH_TARGETS,
        )
        print("== Building lagraph (clones + builds SuiteSparse:GraphBLAS) ==")
        try:
            build_lagraph.main(["--j", str(args.j)])
            available.add("lagraph")
        except (SystemExit, Exception) as e:  # best-effort: skip, never fatal
            print(f"WARNING: lagraph build failed ({e}); continuing without lagraph")

    return available


def _available_from_binaries():
    """Tool keys whose binaries already exist (for --skip-build)."""
    available = set()
    if spla_built():
        available.add("spla")
    # Scan existing per-backend build dirs (not just toolchains on PATH): a
    # toolkit removed after a build (e.g. a ROCm upgrade) still leaves a usable
    # build-<backend>/bin/bfs.
    gunrock_dir = config.DEPS / "gunrock"
    if gunrock_dir.is_dir():
        for bdir in sorted(gunrock_dir.glob("build-*")):
            backend = bdir.name[len("build-") :]
            if gunrock_built(backend=backend):
                available.add(f"gunrock:{backend}")
    if lagraph_built():
        available.add("lagraph")
    return available


def _tool_name_available(tool, available):
    """True if a tool requested by NAME (spla/gunrock/lagraph) is in the
    available set. Gunrock is keyed per backend (``gunrock:<vendor>``), so it
    counts as available if ANY backend built."""
    if tool == "gunrock":
        return any(k.startswith("gunrock:") for k in available)
    return tool in available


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
        if hostmatch.cpu_key_degenerate(cpu):
            # A degenerate key must never silently auto-register: it would
            # make the entry indistinguishable from other unknown-CPU
            # machines (and later merge into one of them).
            sys.exit(
                f"error: could not determine a reliable CPU model for this machine "
                f"(detected: {cpu!r}); refusing to auto-register with a degenerate "
                "fingerprint. Pass --host=<id> explicitly."
            )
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
            except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                # Download failure (DNS, connection, mid-stream HTTP drop,
                # disk): an actionable message with the offline options, not
                # a raw traceback. (URLError is an OSError subclass; named
                # for clarity. HTTPException covers mid-stream drops like
                # IncompleteRead/BadStatusLine, which are NOT OSErrors.)
                sys.exit(
                    f"error: failed to download {g.id}: {e}\n"
                    f"Looks like a download failure. Offline options:\n"
                    f"  - graphbench data extract {g.id} (from a local dataset.zip)\n"
                    f"  - pre-seed dataset/cache/{g.id}.mtx.gz (MD5-verified, no fetch)"
                )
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


def _cell_tool_available(tool, device, available):
    """Device-aware availability: a gunrock cell on an AMD device needs the
    amd backend built (gunrock is keyed per backend in the available set).
    Mirrors benchmark._tool_available, which run_bench uses for the same
    purpose."""
    if tool == "gunrock":
        return f"gunrock:{device.get('vendor')}" in available
    return tool in available


def skipped_records(host, devices, algos, tool_filter, graph_id, reason, available=None):
    """status:"skipped" records for every (device, tool, algo) cell of an
    infeasible graph (respecting the tool filter, and -- when *available* is
    given -- only the tools that actually built: a tool that didn't build
    gets no records at all, mirroring run_bench's 'Skip (not built)')."""
    recs = []
    for device in devices:
        for tool in benchmark.applicable_tools(device):
            if tool_filter is not None and tool not in tool_filter:
                continue
            if available is not None and not _cell_tool_available(tool, device, available):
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
    ap.add_argument(
        "--exclude-graph",
        help="Comma separated graph ids to skip, as 'graph' (all algos) or "
        "'algo:graph' (one pair), e.g. --exclude-graph tc:twitter7",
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
    ap.add_argument(
        "--j",
        default=config.default_jobs(),
        type=int,
        help="Number of threads used to build (default: nproc)",
    )
    ap.add_argument(
        "--backend",
        default=None,
        choices=["nvidia", "amd"],
        help="gunrock backend (default: auto-detect from nvcc/hipcc)",
    )
    ap.add_argument("--arch", default=None, help="gunrock target arch (default: auto-detect)")
    ap.add_argument(
        "--rocm-ref",
        default=None,
        help="rocm-libraries ref for the gunrock AMD build, e.g. rocm-7.2.4 "
        "(default: auto-detect from the installed ROCm version)",
    )
    ap.add_argument(
        "--skip-build", action="store_true", help="Skip the build stage (tools already built)"
    )
    args = ap.parse_args(argv)
    # -j only matters when a build will actually run; --skip-build runs none.
    if not args.skip_build:
        preflight.check_jobs(args.j)

    # 1. Build (best-effort; skipped per-tool when the binaries already exist).
    available = _available_from_binaries() if args.skip_build else _build_stage(args)
    if not available:
        sys.exit(
            "error: no tools are available to benchmark (none built, none already present).\n"
            "Install the required toolchains (cmake, and a GPU toolkit for\n"
            "gunrock) and re-run, or build a tool explicitly: graphbench build <tool>."
        )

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

    # An explicitly requested tool that didn't build is a clear error, not a
    # successful-looking empty run (every cell would be "Skip (not built)").
    if tool_filter is not None and not any(_tool_name_available(t, available) for t in tool_filter):
        built = ", ".join(sorted(available)) or "none"
        sys.exit(
            f"error: none of the requested tool(s) {sorted(tool_filter)} are available "
            f"on this host (they did not build, or their toolchain is missing). "
            f"Available: {built}. Build the tool first: graphbench build <tool>."
        )

    # Verify the OpenCL mapping BEFORE the (potentially long) data stage: a
    # broken/missing ICD would otherwise only surface as a hard-exit after all
    # the downloads and converts.
    benchmark.verify_opencl_mapping(devices, tool_filter, available)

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
            host,
            devices,
            algos,
            tool_filter,
            g.id,
            f"infeasible on this host: {reason}",
            available=available,
        ):
            cell = (rec["host"], rec["device"], rec["tool"], rec["algo"], rec["graph"])
            if cell not in existing:
                stats.append_run(out, rec)
                existing.add(cell)

    missing = graphs_ready(feasible)
    # spla produces the .conv files that gunrock/lagraph read (and runs the
    # OpenCL benchmarks). If it didn't build, a graph that lacks its .conv
    # cannot be prepared - fail fast (before downloading) rather than waste the
    # download and die in the convert step.
    if "spla" not in available and any(not g.path().exists() for g in feasible):
        sys.exit(
            "error: spla is required to convert .mtx -> .conv (the format "
            "gunrock/lagraph read) and to run the OpenCL benchmarks, but it did "
            "not build on this host. Build it first: python3 -m graphbench build spla"
        )
    if missing:
        print(f"Preparing data for: {[g.id for g in missing]}")
        _prepare_graphs(missing)

    # 4. Bench (resume from the per-host working file unless --rerun).
    # By default respect the per-algo catalog, which deliberately excludes
    # OOM-prone cells (e.g. tc on twitter7 / mycielskian19). `feasible` is the
    # union over algos, so assigning it wholesale to every algo would bench
    # cells outside that algo's catalog. An explicit --graph overrides the
    # catalog: the user asked for that specific cell, so run it for every
    # requested algo (matching `bench`'s behavior).
    if args.graph is None:
        catalog_ids = {algo: {g.id for g in dataset.GRAPHS[algo]} for algo in algos}
        graphs = {algo: [g for g in feasible if g.id in catalog_ids[algo]] for algo in algos}
    else:
        graphs = {algo: feasible for algo in algos}
    params = {
        "num_iterations": args.num_iterations,
        "source": args.source,
        "timeout": args.timeout or None,
    }
    completed = benchmark.completed_cells(out) if not args.rerun else set()
    try:
        excluded = benchmark.parse_exclusions(args.exclude_graph)
    except ValueError as e:
        sys.exit(str(e))
    benchmark.run_bench(
        host,
        devices,
        algos,
        tool_filter,
        graphs,
        params,
        out,
        completed,
        available_tools=available,
        excluded=excluded,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
