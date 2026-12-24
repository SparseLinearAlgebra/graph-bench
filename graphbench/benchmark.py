"""Benchmark loop: time every applicable (device, tool, algo, graph) cell.

Resolves the host (hardware fingerprint or --host), selects the cells each
device can run (spla on opencl devices, gunrock on nvidia/amd GPUs, lagraph
on host-cpu), and appends one JSON record per cell to the per-host working
file (results/runs_<host>.jsonl by default). With --resume, cells that
already have an ok record in the target file are skipped; --rerun forces
them. A per-run timeout turns a hung tool into an error record instead of
stalling the pipeline.
"""

import argparse
import json
import sys
from pathlib import Path

from . import config, dataset, driver, driver_gunrock, driver_lagraph, driver_spla, hostmatch, stats
from .types import Device, Host

HOSTS_FILE = config.ROOT / "results" / "hosts.json"


def load_hosts() -> list[Host]:
    if not HOSTS_FILE.exists():
        sys.exit(f"Hosts registry not found: {HOSTS_FILE} (run graphbench register first)")
    return json.loads(HOSTS_FILE.read_text())["hosts"]


def applicable_tools(device: Device) -> list[str]:
    """Tools that can run on the given device entry from hosts.json.

    spla runs on any device with an `opencl` mapping: GPU devices, and
    PoCL CPU devices (spla >= b7d2159, gh-235: set_device falls back to
    CPU devices on GPU-less platforms).
    """
    tools: list[str] = []
    if "opencl" in device:
        tools.append("spla")
    if device.get("type") == "gpu" and device.get("vendor") in ("nvidia", "amd"):
        tools.append("gunrock")
    if device.get("id") == "host-cpu":
        tools.append("lagraph")
    return tools


def _tool_available(tool: str, device: Device, available_tools: set[str]) -> bool:
    """True if ``tool`` is in the available set. Gunrock is keyed per backend
    (``gunrock:<vendor>``) so a host that built only the nvidia backend skips
    gunrock on its amd GPU and vice versa."""
    if tool == "gunrock":
        return f"gunrock:{device.get('vendor')}" in available_tools
    return tool in available_tools


def default_out(host_id: str) -> str:
    """Per-host working file (gitignored). The canonical results/runs.jsonl
    is only touched by merge, so local runs never dirty the committed file."""
    return str(config.ROOT / "results" / f"runs_{host_id}.jsonl")


def completed_cells(path: str | Path) -> set[tuple[str | None, ...]]:
    """(host, device, tool, algo, graph) keys of ok records in a runs.jsonl
    file (missing file -> empty set). Error/skipped records do not count:
    a failed cell is retried on resume."""
    cells: set[tuple[str | None, ...]] = set()
    for r in stats.load_runs(path):
        if r.get("status") == "ok":
            cells.add(
                (r.get("host"), r.get("device"), r.get("tool"), r.get("algo"), r.get("graph"))
            )
    return cells


def verify_opencl_mapping(
    devices: list[Device],
    tool_filter: set[str] | None = None,
    available_tools: set[str] | None = None,
) -> None:
    """Verify the OpenCL platform/device mapping in hosts.json against what the
    spla binary actually sees, before running spla. Hard-exits when the mapping
    cannot be verified (spla would otherwise run on an unverified device -
    possibly the wrong one, or a silent CPU fallback - and record mislabeled
    "ok" timings).

    A *stale* mapping is first attempted to be repaired by identity
    (``opencl_enum.sync_opencl`` -> ``match_device``, which never guesses): if
    that clears every problem, the device entries are corrected in place and
    the run continues on the right device (the caller's ``devices`` list is
    mutated, so the bench loop that follows uses the fix). The correction is
    in-memory only - ``results/hosts.json`` is left for ``graphbench opencl
    --fix`` to persist. Anything still unresolvable hard-exits as before.

    Skipped when spla will not run: no OpenCL devices, spla filtered out, or
    spla not in ``available_tools`` (best-effort build). A *missing* spla
    binary means spla cannot run at all (no wrong-device risk), so the check is
    skipped too - the spla cells then error individually in the bench loop.

    A *missing* opencl_enum binary (the enumeration tool was not built - e.g.
    Windows/MSVC, where the target is gated off) also skips the check, with a
    note that the mapping is UNVERIFIED on this host and ``graphbench opencl
    --audit`` is unavailable; spla then runs on the stored indices as-is. A
    failed enumeration *run* (timeout, non-zero exit) still hard-exits.
    """
    spla_devices = [d for d in devices if "opencl" in d]
    spla_will_run = (tool_filter is None or "spla" in tool_filter) and (
        available_tools is None or "spla" in available_tools
    )
    if not (spla_devices and spla_will_run):
        return
    from . import opencl_enum

    try:
        opencl_enum.find_spla_bin(config.ROOT)
    except opencl_enum.OpenCLEnumError as e:
        print(f"note: skipping OpenCL mapping check ({e})")
        return
    try:
        opencl_enum.find_enum_bin(config.ROOT)
    except opencl_enum.OpenCLEnumError as e:
        # The enumeration tool is not built (e.g. Windows/MSVC gates the
        # opencl_enum target off): the mapping cannot be verified on this
        # host, so skip with a loud note instead of hard-exiting - spla
        # itself can run, on the stored indices as-is.
        print(
            f"note: skipping OpenCL mapping check ({e}); the OpenCL device "
            "mapping is UNVERIFIED on this host and `graphbench opencl "
            "--audit` is unavailable. spla will run on the indices stored in "
            "results/hosts.json as-is."
        )
        return
    try:
        mapping = opencl_enum.enumerate(config.ROOT)
    except opencl_enum.OpenCLEnumError as e:
        sys.exit(
            f"error: cannot verify the OpenCL mapping before running spla: {e}\n"
            "spla would run on an unverified device (possibly the wrong one).\n"
            "Build spla and ensure the OpenCL ICD is installed, then re-run."
        )

    def _problems() -> dict[str, str]:
        return {
            d["id"]: err for d in spla_devices if (err := opencl_enum.verify_device(mapping, d))
        }

    problems = _problems()
    if problems:
        # A stale mapping is recoverable: re-resolve the affected devices by
        # identity (match_device never guesses) and, if that clears every
        # problem, continue with the corrected in-memory indices. add_missing=
        # False so the check never newly enables a spla cell mid-run.
        _added, repaired, _unresolved = opencl_enum.sync_opencl(mapping, devices, add_missing=False)
        problems = _problems()
        if not problems:
            for dev_id in repaired:
                print(f"repaired stale opencl mapping for '{dev_id}' (in memory)")
            print(
                "note: results/hosts.json is now out of date; run "
                "`graphbench opencl --fix` to persist the corrected mapping."
            )
            return
        print("ERROR: hosts.json OpenCL mapping does not match what spla sees:")
        for p in problems.values():
            print(f"  - {p}")
        print("\nActual mapping (spla binary):")
        print(opencl_enum.format_table(mapping))
        sys.exit(
            "Fix opencl.platform/device in results/hosts.json "
            "(see `graphbench opencl --fix`) and re-run."
        )


def parse_exclusions(spec: str | None) -> set[tuple[str | None, str]]:
    """Parse ``--exclude-graph``: comma-separated ``graph`` or ``algo:graph``.

    A bare graph excludes it for every algo; ``algo:graph`` excludes one
    (algo, graph) pair. Returns {(algo_or_None, graph_id)}; raises
    ValueError on an unknown algo or graph.
    """
    out: set[tuple[str | None, str]] = set()
    if not spec:
        return out
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        algo: str | None
        algo, sep, graph = item.partition(":")
        if not sep:
            algo, graph = None, item
        if algo is not None and algo not in dataset.ALGORITHMS:
            raise ValueError(f"Unknown algo '{algo}' in --exclude-graph")
        if graph not in dataset.GRAPHS_DATA:
            raise ValueError(f"Unknown graph '{graph}' in --exclude-graph")
        out.add((algo, graph))
    return out


def run_bench(
    host: Host,
    devices: list[Device],
    algos: list[str],
    tool_filter: set[str] | None,
    graphs: dict[str, list[dataset.Graph]],
    params: dict,
    out: str,
    completed: set[tuple[str | None, ...]] | None = None,
    cells: set[tuple[str, str]] | None = None,
    available_tools: set[str] | None = None,
    excluded: set[tuple[str | None, str]] | None = None,
) -> None:
    """Run the benchmark loop for the given selection, appending records to
    ``out``. Cells in ``completed`` (resume) are skipped. ``cells`` (an
    optional set of (tool, device_id) pairs) restricts the run to those
    cells. ``available_tools`` (an optional set of tool keys, e.g.
    ``{"spla", "gunrock:nvidia", "lagraph"}``) restricts the run to tools that
    actually built - the ``run`` orchestrator passes this so a tool that failed
    to build is skipped rather than producing a wall of error records. Shared
    by the ``bench`` subcommand, the ``run`` orchestrator and the ``smoke``
    bench."""
    completed = completed or set()
    excluded = excluded or set()

    # Sanity-check the OpenCL platform/device mapping in hosts.json against
    # what the spla binary actually sees (its bundled ICD loader enumerates
    # vendor ICDs in raw readdir() order, which can differ from clinfo's and
    # even change between runs - see opencl_enum.py). A stale mapping would
    # silently run on the wrong device or fall back to CPU-only.
    verify_opencl_mapping(devices, tool_filter, available_tools)

    print("Run benchmarks:")
    print(f" host: {host['id']}")
    print(f" devices: {[d['id'] for d in devices]}")
    print(f" algos: {repr(algos)}")
    print(f" tools: {sorted(tool_filter) if tool_filter is not None else 'all'}")
    print(f" graphs: {sorted({g.id for gs in graphs.values() for g in gs})}")
    print(f" params: {repr(params)}")
    print(f" out: {out}")

    drivers = drivers_for()

    # device -> algo -> tool -> graph -> ExecutionResult
    run_stats: dict[str, dict[str, dict[str, dict[str, driver.ExecutionResult]]]] = dict()

    for device in devices:
        for tool in applicable_tools(device):
            if tool_filter is not None and tool not in tool_filter:
                continue
            if available_tools is not None and not _tool_available(tool, device, available_tools):
                print(f"  Skip (not built): {device['id']} {tool}")
                continue
            if cells is not None and (tool, device["id"]) not in cells:
                continue
            drv = drivers[f"gunrock:{device['vendor']}"] if tool == "gunrock" else drivers[tool]

            run_params = dict(params)
            if "opencl" in device:
                run_params["platform"] = str(device["opencl"]["platform"])
                run_params["device"] = str(device["opencl"]["device"])

            for algorithm in algos:
                for g in graphs[algorithm]:
                    if algorithm in drv.exceptions() and g.id in drv.exceptions()[algorithm]:
                        print(f"  Skip: {device['id']} {tool} {algorithm} {g.id}")
                        continue

                    if (algorithm, g.id) in excluded or (None, g.id) in excluded:
                        print(f"  Skip (excluded): {device['id']} {tool} {algorithm} {g.id}")
                        continue

                    # sssp on a graph with a negative cycle reachable from
                    # the (default) source has no finite answer: every
                    # relaxation-based tool (spla, gunrock, LAGraph
                    # delta-stepping) loops forever. Skip for all tools;
                    # the flag is only valid for source 0.
                    if (
                        algorithm == "sssp"
                        and int(params.get("source", 0)) == 0
                        and g.json.get("negative-cycle-from-source")
                    ):
                        print(f"  Skip (negative cycle): {device['id']} {tool} {algorithm} {g.id}")
                        continue

                    cell = (host["id"], device["id"], tool, algorithm, g.id)
                    if cell in completed:
                        print(f"  Skip (done): {device['id']} {tool} {algorithm} {g.id}")
                        continue

                    print(f"  Run: {device['id']} {tool} {algorithm} {g.id}")
                    try:
                        res = drv.run(g, algorithm, run_params)
                        if not res.times:
                            # A "successful" run with zero timed iterations
                            # (tool output-format drift, --num-iterations 0)
                            # would crash make_record (statistics.mean([]))
                            # and kill the whole loop; treat it as a failed
                            # run instead.
                            raise ValueError("no timed iterations in output")
                    except Exception as e:
                        # Execution failed (tool error, timeout, unparseable
                        # output): record it and move on.
                        record = stats.make_record(
                            host["id"],
                            device["id"],
                            tool,
                            host.get("tools", {}).get(tool),
                            algorithm,
                            g.id,
                            params=run_params,
                            status="error",
                            error=e,
                        )
                        stats.append_run(out, record)
                        print(f"    FAILED: {e}")
                        continue
                    # Recording/printing a successful run must not be able to
                    # fail: it happens outside the try so a display bug can
                    # never leave a stray error record after a good one.
                    record = stats.make_record(
                        host["id"],
                        device["id"],
                        tool,
                        host.get("tools", {}).get(tool),
                        algorithm,
                        g.id,
                        result=res,
                        params=run_params,
                    )
                    stats.append_run(out, record)
                    run_stats.setdefault(device["id"], {}).setdefault(algorithm, {}).setdefault(
                        tool, {}
                    )[g.id] = res
                    print(f"    Result: {res}")

    # Console summary per device/algo
    for dev_id, algo_stats in run_stats.items():
        for algo, tool_stats in algo_stats.items():
            print("-" * 30 + f" {dev_id} / {algo} " + "-" * 30)
            stats.print_table(stats.build_table(tool_stats, lambda x: x.avg()))


def drivers_for() -> dict[str, driver.Driver]:
    return {
        "spla": driver_spla.DriverSpla(),
        "gunrock:nvidia": driver_gunrock.DriverGunrock(backend="nvidia"),
        "gunrock:amd": driver_gunrock.DriverGunrock(backend="amd"),
        "lagraph": driver_lagraph.DriverLaGraph(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="graphbench bench", description=__doc__)
    parser.add_argument(
        "--host",
        default=None,
        help="Host id from results/hosts.json (default: auto-detect via hardware fingerprint)",
    )
    parser.add_argument(
        "--device", default="all", help="Device id(s) from hosts.json, comma separated, or 'all'"
    )
    parser.add_argument(
        "--algo",
        default="all",
        help="Algorithm(s) to test, comma separated [all, bfs, sssp, pr, tc]",
    )
    parser.add_argument("--tool", default="all", help="Tool to test [all, gunrock, lagraph, spla]")
    parser.add_argument(
        "--num-iterations",
        default=10,
        help="Timed iterations per cell (spla needs >= 3 for a meaningful stdev)",
    )
    parser.add_argument(
        "--source",
        default=config.DEFAULT_SOURCE_VERTEX,
        type=int,
        help="Source vertex for bfs, sssp, etc.",
    )
    parser.add_argument(
        "--graph", help="Comma separated graph ids to run (default: all graphs of each algo)"
    )
    parser.add_argument(
        "--exclude-graph",
        help="Comma separated graph ids to skip, as 'graph' (all algos) or "
        "'algo:graph' (one pair), e.g. --exclude-graph tc:twitter7",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Jsonl file to append benchmark results to (default: results/runs_<host>.jsonl)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cells that already have an ok record in the target file",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Re-run cells even if they have an ok record (overrides --resume)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=3600,
        help="Per-run timeout in seconds; a hung tool then records an "
        "error instead of stalling the whole pipeline (0 = no timeout)",
    )
    args = parser.parse_args(argv)

    hosts = load_hosts()
    try:
        host = hostmatch.resolve_host(hosts, explicit=args.host)
    except hostmatch.HostResolutionError as e:
        sys.exit(str(e))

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

    if args.graph is None:
        graphs = dataset.GRAPHS
    else:
        graph_ids = [g.strip() for g in args.graph.split(",")]
        unknown = set(graph_ids) - set(dataset.GRAPHS_DATA.keys())
        if unknown:
            sys.exit(f"Unknown graph(s) {sorted(unknown)}")
        graphs = {algo: [dataset.GRAPHS_DATA[g] for g in graph_ids] for algo in algos}

    params = {
        "num_iterations": int(args.num_iterations),
        "source": int(args.source),
        "timeout": args.timeout or None,
    }

    out = args.out or default_out(host["id"])
    completed = completed_cells(out) if (args.resume and not args.rerun) else set()
    try:
        excluded = parse_exclusions(args.exclude_graph)
    except ValueError as e:
        sys.exit(str(e))
    run_bench(host, devices, algos, tool_filter, graphs, params, out, completed, excluded=excluded)


if __name__ == "__main__":
    main()
