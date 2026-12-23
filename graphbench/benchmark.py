import argparse
import json
import socket
import sys

from . import config, dataset, driver, driver_gunrock, driver_lagraph, driver_spla, stats

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
DEFAULT_OUT = config.ROOT / "results" / "runs.jsonl"


def load_hosts():
    if not HOSTS_FILE.exists():
        sys.exit(f"Hosts registry not found: {HOSTS_FILE} (run graphbench collect first)")
    return json.loads(HOSTS_FILE.read_text())["hosts"]


def applicable_tools(device):
    """Tools that can run on the given device entry from hosts.json.

    spla runs on any device with an `opencl` mapping: GPU devices, and
    PoCL CPU devices (spla >= b7d2159, gh-235: set_device falls back to
    CPU devices on GPU-less platforms).
    """
    tools = []
    if "opencl" in device:
        tools.append("spla")
    if device.get("type") == "gpu" and device.get("vendor") in ("nvidia", "amd"):
        tools.append("gunrock")
    if device.get("id") == "host-cpu":
        tools.append("lagraph")
    return tools


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench bench")
    parser.add_argument(
        "--host",
        default=socket.gethostname(),
        help="Host id from results/hosts.json (default: this hostname)",
    )
    parser.add_argument(
        "--device", default="all", help="Device id(s) from hosts.json, comma separated, or 'all'"
    )
    parser.add_argument("--algo", default="all", help="Algorithm to test [all, bfs, sssp, pr, tc]")
    parser.add_argument("--tool", default="all", help="Tool to test [all, gunrock, lagraph, spla]")
    parser.add_argument("--num-iterations", default=10, help="Number of iteration to run each test")
    parser.add_argument(
        "--source", default=config.DEFAULT_SOURCE_VERTEX, help="Source vertex for bfs, sssp, etc."
    )
    parser.add_argument(
        "--graph", help="Comma separated graph ids to run (default: all graphs of each algo)"
    )
    parser.add_argument(
        "--out", default=str(DEFAULT_OUT), help="Jsonl file to append benchmark results to"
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
    host = next((h for h in hosts if h["id"] == args.host), None)
    if host is None and args.host == socket.gethostname():
        # fall back to matching the machine's hostname (host id may differ)
        host = next((h for h in hosts if h.get("hostname") == args.host), None)
    if host is None:
        sys.exit(
            f"Host '{args.host}' not found in {HOSTS_FILE}. "
            f"Run graphbench collect on that host first."
        )

    if args.device == "all":
        devices = host["devices"]
    else:
        wanted = [d.strip() for d in args.device.split(",")]
        devices = [d for d in host["devices"] if d["id"] in wanted]
        missing = set(wanted) - {d["id"] for d in devices}
        if missing:
            sys.exit(
                f"Unknown device(s) {sorted(missing)} for host '{args.host}'. "
                f"Available: {[d['id'] for d in host['devices']]}"
            )

    algos = dataset.ALGORITHMS if args.algo == "all" else [a.strip() for a in args.algo.split(",")]
    tool_filter = None if args.tool == "all" else set(t.strip() for t in args.tool.split(","))

    # Sanity-check the OpenCL platform/device mapping in hosts.json against
    # what the spla binary actually sees (its bundled ICD loader enumerates
    # vendor ICDs in raw readdir() order, which can differ from clinfo's and
    # even change between runs - see opencl_enum.py). A stale mapping would
    # silently run on the wrong device or fall back to CPU-only.
    spla_devices = [d for d in devices if "opencl" in d]
    if spla_devices and (tool_filter is None or "spla" in tool_filter):
        from . import opencl_enum

        try:
            mapping = opencl_enum.enumerate(config.ROOT)
        except opencl_enum.OpenCLEnumError as e:
            print(f"warning: cannot verify OpenCL mapping ({e}); continuing")
        else:
            problems = [
                err for d in spla_devices for err in [opencl_enum.verify_device(mapping, d)] if err
            ]
            if problems:
                print("ERROR: hosts.json OpenCL mapping does not match what spla sees:")
                for p in problems:
                    print(f"  - {p}")
                print("\nActual mapping (spla binary):")
                print(opencl_enum.format_table(mapping))
                sys.exit(
                    "Fix opencl.platform/device in results/hosts.json "
                    "(see graphbench opencl) and re-run."
                )

    if args.graph is None:
        graphs = dataset.GRAPHS
    else:
        graph_ids = [g.strip() for g in args.graph.split(",")]
        unknown = set(graph_ids) - set(dataset.GRAPHS_DATA.keys())
        if unknown:
            sys.exit(f"Unknown graph(s) {sorted(unknown)}")
        graphs = {algo: [dataset.GRAPHS_DATA[g] for g in graph_ids] for algo in algos}

    drivers = {
        "spla": driver_spla.DriverSpla(),
        "gunrock:nvidia": driver_gunrock.DriverGunrock(backend="nvidia"),
        "gunrock:amd": driver_gunrock.DriverGunrock(backend="amd"),
        "lagraph": driver_lagraph.DriverLaGraph(),
    }

    params = {
        "num_iterations": int(args.num_iterations),
        "source": int(args.source),
        "timeout": args.timeout or None,
    }

    print("Run benchmarks:")
    print(f" host: {host['id']}")
    print(f" devices: {[d['id'] for d in devices]}")
    print(f" algos: {repr(algos)}")
    print(f" tools: {sorted(tool_filter) if tool_filter is not None else 'all'}")
    print(f" graphs: {args.graph or 'all per algo'}")
    print(f" params: {repr(params)}")
    print(f" out: {args.out}")

    # device -> algo -> tool -> graph -> ExecutionResult
    run_stats: dict[str, dict[str, dict[str, dict[str, driver.ExecutionResult]]]] = dict()

    for device in devices:
        for tool in applicable_tools(device):
            if tool_filter is not None and tool not in tool_filter:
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

                    print(f"  Run: {device['id']} {tool} {algorithm} {g.id}")
                    try:
                        res = drv.run(g, algorithm, run_params)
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
                        stats.append_run(args.out, record)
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
                    stats.append_run(args.out, record)
                    run_stats.setdefault(device["id"], {}).setdefault(algorithm, {}).setdefault(
                        tool, {}
                    )[g.id] = res
                    print(f"    Result: {res}")

    # Console summary per device/algo
    for dev_id, algo_stats in run_stats.items():
        for algo, tool_stats in algo_stats.items():
            print("-" * 30 + f" {dev_id} / {algo} " + "-" * 30)
            stats.print_table(stats.build_table(tool_stats, lambda x: x.avg()))


if __name__ == "__main__":
    main()
