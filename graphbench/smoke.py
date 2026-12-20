"""Smoke bench: cheap pipeline regression test for this host.

Stages:
  1. data    - ensure the synthetic smoke graphs exist (gen_smoke_graphs,
               NO download) and are converted to .conv
  2. host    - resolve this machine by fingerprint (auto-registers, like run)
  3. probe   - run one trivial cell (smallest graph, bfs) on every applicable
               (device, tool) cell to learn what is actually available here
  4. bench   - run the small graph set (expectations["graphs"]) on every
               available cell, appending to results/smoke_<host>.jsonl
  5. floor   - every (tool, device) in expectations["floor"] must have
               ok-timings AND verify-PASS (no FAIL, at least one PASS);
               non-floor cells are informational (warn-skip). Enforced only
               on the runner the expectations were authored for (the
               "runner" field); on any other host the floor is skipped and
               the tiny-graph run is a sanity check only. --no-floor /
               --enforce-floor override the auto decision. A brand-new
               auto-registered host id on a run that names a runner is
               treated as fingerprint drift and FAILS (not skips) the floor.

Fails only on wrong answers (verify FAIL), crashes/timeouts/parse failures
(bench error records on floor cells), a floor cell that is not available, or
an OpenCL mapping mismatch (inherited from benchmark.run_bench, which
hard-exits) — and only when the floor is enforced (see stage 5).

Usage:
  python3 -m graphbench smoke
  python3 -m graphbench smoke --expectations metafiles/smoke_expectations.json
  python3 -m graphbench smoke --no-floor        # sanity check only, anywhere
  python3 -m graphbench smoke --enforce-floor   # enforce the floor on a foreign host
"""

import argparse
import json
import socket
import sys
from pathlib import Path

from . import benchmark, collect, config, dataset, opencl_enum, run, stats, verify

EXPECTATIONS = config.METAFILES / "smoke_expectations.json"


def load_expectations(path=EXPECTATIONS) -> dict:
    """Load the smoke floor config: {"runner", "graphs": [...],
    "floor": [{"tool", "device"}, ...]}."""
    exp = json.loads(Path(path).read_text())
    if not exp.get("graphs"):
        sys.exit(f"smoke expectations {path}: 'graphs' must be a non-empty list")
    for e in exp.get("floor", []):
        if "tool" not in e or "device" not in e:
            sys.exit(f"smoke expectations {path}: floor entries need 'tool' and 'device'")
    return exp


def floor_cells(expectations: dict) -> set:
    """The (tool, device) pairs the runner is expected to support."""
    return {(e["tool"], e["device"]) for e in expectations.get("floor", [])}


def runner_matches(hostname: str, host_id: str, runner: str | None) -> bool:
    """True if this machine is the runner the expectations were authored for.

    The expectations' ``runner`` field holds the registry host id (hardware
    slug) the floor was authored for; the machine's hostname is accepted as
    well, so the field may alternatively hold a hostname. Comparison is
    case-insensitive. A missing/empty ``runner`` never matches: the floor
    cannot be attributed to a specific host.
    """
    if not runner:
        return False
    r = runner.casefold()
    return hostname.casefold() == r or host_id.casefold() == r


def bench_status(records) -> dict:
    """(tool, device) -> 'ok' | 'error' from bench records (ok beats error)."""
    status = {}
    for r in records:
        key = (r.get("tool"), r.get("device"))
        if r.get("status") == "ok":
            status[key] = "ok"
        elif r.get("status") == "error" and status.get(key) != "ok":
            status[key] = "error"
    return status


def aggregate_verify(checks) -> str | None:
    """Aggregate per-algo verify statuses: FAIL dominates, then PASS, then
    WARN, then SKIP; None when there were no checks at all."""
    sts = [c[0] for c in checks]
    if not sts:
        return None
    if "FAIL" in sts:
        return "FAIL"
    if "PASS" in sts:
        return "PASS"
    if "WARN" in sts:
        return "WARN"
    return "SKIP"


def evaluate(cells: dict, expectations: dict, floor: set | None = None):
    """Pure floor evaluation.

    ``cells`` maps (tool, device) -> {"bench": "ok"|"error"|"missing",
    "verify": "PASS"|"FAIL"|"WARN"|"SKIP"|None}. ``floor`` overrides the
    expectations' floor (smoke.main passes the floor restricted to devices
    that are still in the registry). Returns (failures, warnings): floor
    violations fail the smoke; non-floor bench errors only warn.
    """
    if floor is None:
        floor = floor_cells(expectations)
    failures, warnings = [], []
    for tool, device in sorted(floor):
        cell = cells.get((tool, device))
        if cell is None or cell.get("bench") != "ok":
            st = cell.get("bench") if cell else "missing"
            failures.append(f"floor {tool}/{device}: bench {st} (need ok)")
            continue
        v = cell.get("verify")
        if v == "FAIL":
            failures.append(f"floor {tool}/{device}: verify FAIL")
        elif v != "PASS":
            failures.append(f"floor {tool}/{device}: verify {v or 'missing'} (need PASS)")
    for (tool, device), cell in sorted(cells.items()):
        if (tool, device) in floor:
            continue
        if cell.get("bench") == "error":
            warnings.append(f"non-floor {tool}/{device}: bench error (warn-skip)")
    return failures, warnings


def _ensure_smoke_data(graphs):
    """Generate the synthetic smoke graphs (no download) and convert them."""
    from . import gen_smoke_graphs, prepare_dataset

    need_mtx = [g for g in graphs if not g.path_original().exists()]
    if need_mtx:
        print(f"Generating synthetic smoke graphs: {[g.id for g in need_mtx]}")
        gen_smoke_graphs.main()
    need_conv = [g for g in graphs if not g.path().exists()]
    if need_conv:
        prepare_dataset.cmd_convert(need_conv)


def _save_host_devices(host):
    """Write the host's (possibly updated) devices back to results/hosts.json."""
    doc = json.loads(collect.HOSTS_FILE.read_text())
    for h in doc["hosts"]:
        if h.get("id") == host["id"]:
            h["devices"] = host["devices"]
            break
    collect.write_atomic(collect.HOSTS_FILE, json.dumps(doc, indent=2) + "\n")


def bootstrap_opencl(host, mapping):
    """Populate missing opencl mappings for the host from the enumerated
    mapping (first run on a runner whose committed entry lacks them), and
    persist the change to results/hosts.json. Returns the populated ids."""
    populated = opencl_enum.populate_opencl(mapping, host)
    if populated:
        _save_host_devices(host)
    return populated


def _verify_cell(device, tool, graph, algos, niters, source, timeout):
    """Run the verify checks for one (tool, device) across all algos; return
    the aggregate status."""
    checks = []
    for algo in algos:
        if tool == "spla":
            st, msg = verify.check_spla(
                graph,
                algo,
                device["opencl"]["platform"],
                device["opencl"]["device"],
                niters,
                source,
                timeout,
            )
        elif tool == "gunrock":
            st, msg = verify.check_gunrock(graph, algo, device["vendor"], niters, source, timeout)
        else:  # lagraph
            st, msg = verify.check_lagraph(graph, algo, niters, source, timeout)
        checks.append((st, msg))
        print(f"  [verify {st:<4}] {tool}/{device['id']} {algo} {msg}")
    return aggregate_verify(checks)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graphbench smoke", description=__doc__)
    ap.add_argument(
        "--expectations",
        default=str(EXPECTATIONS),
        help="Floor config (default: metafiles/smoke_expectations.json)",
    )
    ap.add_argument(
        "--host",
        default=None,
        help="Host id from results/hosts.json (default: auto-detect via hardware "
        "fingerprint; a new machine is auto-registered)",
    )
    ap.add_argument(
        "--num-iterations",
        default=3,
        type=int,
        help="Timed iterations per cell (spla needs >= 3)",
    )
    ap.add_argument(
        "--source",
        default=config.DEFAULT_SOURCE_VERTEX,
        type=int,
        help="Source vertex for bfs, sssp, etc.",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Per-bench-run timeout in seconds (0 = no timeout)",
    )
    ap.add_argument(
        "--verify-timeout",
        type=int,
        default=300,
        help="Per-verify-run timeout in seconds (0 = no timeout)",
    )
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="Delete the per-host smoke file first (no resume). The file is "
        "gitignored but persists on the self-hosted runner, so CI passes this "
        "to keep exercising the bench stage on every run.",
    )
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--no-floor",
        action="store_true",
        help="Skip the capability floor even on the expectations' runner "
        "(tiny-graph sanity check only)",
    )
    grp.add_argument(
        "--enforce-floor",
        action="store_true",
        help="Enforce the capability floor even on a host that is not the expectations' runner",
    )
    args = ap.parse_args(argv)

    expectations = load_expectations(args.expectations)
    unknown = [g for g in expectations["graphs"] if g not in dataset.GRAPHS_DATA]
    if unknown:
        sys.exit(f"smoke expectations {args.expectations}: unknown graph id(s) {unknown}")
    smoke_graphs = [dataset.GRAPHS_DATA[g] for g in expectations["graphs"]]
    verify_graph = smoke_graphs[0]

    # 1. Data: synthetic smoke graphs only (never downloads).
    _ensure_smoke_data(smoke_graphs)

    # 2. Host resolution (auto-registers a brand-new machine). Snapshot the
    # registry's host ids first so we can tell a brand-new auto-registered host
    # apart from one that was already known (the fingerprint-drift guard below).
    try:
        known_ids = {h.get("id") for h in json.loads(collect.HOSTS_FILE.read_text())["hosts"]}
    except (OSError, ValueError):
        known_ids = None  # no readable registry: "newly registered" is undecidable
    host = run.resolve_or_register(args)
    newly_registered = known_ids is not None and host["id"] not in known_ids
    devices = host["devices"]
    # Floor enforcement: auto-decided by whether this machine is the runner
    # the expectations were authored for; the flags override either way.
    runner = expectations.get("runner")
    if args.no_floor:
        enforce_floor = False
    elif args.enforce_floor:
        enforce_floor = True
    else:
        enforce_floor = runner_matches(socket.gethostname(), host["id"], runner)
    # Fingerprint-drift guard: a brand-new host id on a run that names a
    # specific runner almost certainly means the runner's fingerprint drifted
    # (e.g. a driver update changed the GPU/CPU name string), so the runner
    # zero-matched and a NEW slug was auto-registered. Silently skipping the
    # floor here would let CI go green with the capability gate OFF, so fail
    # loudly instead. Only in the auto-decision path: --no-floor /
    # --enforce-floor are explicit user choices and are respected as-is.
    if not args.no_floor and not args.enforce_floor and newly_registered and runner:
        print(
            f"ERROR: auto-registered a NEW host id '{host['id']}', but the "
            f"expectations name runner '{runner}'. A brand-new host id on a run "
            "that expects a specific runner almost certainly means fingerprint "
            "drift (e.g. a driver update changed the GPU/CPU name string). "
            "Refusing to silently skip the capability floor."
        )
        print("\nSMOKE FAILED: suspected fingerprint drift (new host id on a named runner)")
        return 1
    out = str(config.ROOT / "results" / f"smoke_{host['id']}.jsonl")
    if args.fresh and Path(out).exists():
        Path(out).unlink()
        print(f"Removed stale smoke file: {out}")

    # 2b. OpenCL bootstrap: a freshly committed runner entry has no opencl
    # indices (they can only be learned by running spla on the box). Enumerate
    # as spla sees it, fill in the missing mappings, and persist so the next
    # run - and the committed registry - is correct.
    missing = [d["id"] for d in devices if d.get("id") != "host-cpu" and "opencl" not in d]
    if missing:
        try:
            mapping = opencl_enum.enumerate(config.ROOT)
        except opencl_enum.OpenCLEnumError as e:
            print(f"opencl bootstrap skipped ({e}); spla cells will be unavailable")
        else:
            print(f"== OpenCL bootstrap ({', '.join(missing)}) ==")
            populated = bootstrap_opencl(host, mapping)
            if populated:
                print(f"Populated opencl mappings for: {populated} (saved to results/hosts.json)")
    params = {
        "num_iterations": args.num_iterations,
        "source": args.source,
        "timeout": args.timeout or None,
    }

    # 3. Capability probe: one trivial cell per applicable (device, tool).
    print(f"== Capability probe ({verify_graph.id}/bfs on every applicable cell) ==")
    benchmark.run_bench(
        host,
        devices,
        ["bfs"],
        None,
        {"bfs": [verify_graph]},
        params,
        out,
        benchmark.completed_cells(out),
    )
    records = stats.load_runs(out)
    available = {(r["tool"], r["device"]) for r in records if r.get("status") == "ok"}
    applicable = {(t, d["id"]) for d in devices for t in benchmark.applicable_tools(d)}
    for cell in sorted(applicable - available):
        print(f"  not available: {cell[0]}/{cell[1]} (probe did not produce ok-timings)")

    # 4. Bench the small graph set on every available cell (resumes the probe).
    print(f"== Smoke bench ({[g.id for g in smoke_graphs]} on {len(available)} cells) ==")
    graphs = {algo: smoke_graphs for algo in dataset.ALGORITHMS}
    benchmark.run_bench(
        host,
        devices,
        dataset.ALGORITHMS,
        None,
        graphs,
        params,
        out,
        benchmark.completed_cells(out),
        cells=available,
    )

    # 5. Floor check: ok-timings + verify-PASS on every floor cell.
    print("== Floor check ==")
    records = stats.load_runs(out)
    bench_st = bench_status(records)
    by_id = {d["id"]: d for d in devices}
    # A resumed smoke file may hold ok-records for a device that is no longer
    # in the registry (removed by a later curation). Such a cell is not-run,
    # not bench-ok/verify-missing: drop its bench status and skip its floor
    # check (a floor entry for an unregistered device is a stale expectation,
    # not a capability loss - the device is gone from the registry by
    # definition, so the floor cannot be met or unmet by it).
    stale = sorted(key for key in bench_st if key[1] not in by_id)
    for tool, device_id in stale:
        print(f"  ignoring stale record for unregistered device: {tool}/{device_id}")
    bench_st = {key: st for key, st in bench_st.items() if key[1] in by_id}
    if not enforce_floor:
        if args.no_floor:
            print("  floor check disabled (--no-floor) — running tiny-graph sanity check only")
        elif runner:
            print(
                f"  capability floor is for runner '{runner}'; skipping floor on this host — "
                "running tiny-graph sanity check only"
            )
        else:
            print(
                "  expectations have no 'runner' field; skipping floor — "
                "running tiny-graph sanity check only"
            )
        for (tool, device_id), st in sorted(bench_st.items()):
            print(f"  bench {st}: {tool}/{device_id}")
        print("\nSMOKE PASSED")
        return 0
    cells = {key: {"bench": st, "verify": None} for key, st in bench_st.items()}
    floor = {c for c in floor_cells(expectations) if c[1] in by_id}
    for tool, device_id in sorted(floor_cells(expectations) - floor):
        print(f"  skipping floor cell {tool}/{device_id}: device not in registry")
    for tool, device_id in sorted(floor):
        state = cells.setdefault((tool, device_id), {"bench": "missing", "verify": None})
        if state["bench"] != "ok":
            continue
        state["verify"] = _verify_cell(
            by_id[device_id],
            tool,
            verify_graph,
            dataset.ALGORITHMS,
            1,
            args.source,
            args.verify_timeout or None,
        )
    failures, warnings = evaluate(cells, expectations, floor)
    for w in warnings:
        print(f"  WARN: {w}")
    for f in failures:
        print(f"  FAIL: {f}")
    if failures:
        print(f"\nSMOKE FAILED: {len(failures)} floor violation(s)")
        return 1
    print("\nSMOKE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
