"""Verify answer correctness across tools (self-check phase).

For each (device, tool, graph, algo) on the given host, run the tool with its
built-in CPU-reference check and report PASS/FAIL:

  * spla    : the example always computes a naive CPU reference and compares
              the GPU result to it, printing ``CHECK acc`` (stdout) and, on any
              mismatch, ``VERIFY:`` lines (stderr). The mismatch branch is a
              plain ``if`` (not only ``assert``), so it fires in Release too.
              PASS iff ``CHECK acc`` is present and no ``VERIFY:`` line appears.
  * gunrock : run the example with ``--validate`` (compares GPU vs its own CPU
              reference) and parse ``Number of errors : N``. PASS iff N == 0.
  * lagraph : requires a build with LG_CHECK_RESULT=1 (patches/lagraph-answer-check.patch). bfs/sssp run the built-in
               slow-reference checks (LG_check_bfs / LG_check_sssp) on trial 0;
               tc compares the demo's count against the brute-force
               LG_check_tri; pr has no built-in check, so the demo's
               ANSWER_DUMP ranks are sanity-checked (sum ~= 1, all >= 0).
               Full cross-tool comparison of pr (and of bfs/sssp distances)
               against reference.py is done separately on small graphs.

Usage:
  python3 -m graphbench verify [--host H] [--device all|ids] [--algo all|...]
                               [--tool all|...] [--graph g1,g2,...]
                               [--niters N] [--source S]
"""

import argparse
import json
import os
import re
import subprocess
import sys

from . import benchmark, config, dataset, hostmatch

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
SPLA_BUILD = config.DEPS / "spla" / "build"
GR_ROOT = config.DEPS / "gunrock"
LAGRAPH_BUILD = config.DEPS / "lagraph" / "build_git" / "src" / "benchmark"
LAGRAPH_DEMOS = {"bfs": "bfs_demo", "sssp": "sssp_demo", "pr": "gappagerank_demo", "tc": "tc_demo"}


def load_hosts():
    return json.loads(HOSTS_FILE.read_text())["hosts"]


def applicable_tools(device):
    tools = []
    if "opencl" in device:
        tools.append("spla")
    if device.get("type") == "gpu" and device.get("vendor") in ("nvidia", "amd"):
        tools.append("gunrock")
    if device.get("id") == "host-cpu":
        tools.append("lagraph")
    return tools


def check_spla(graph, algo, platform, device_idx, niters, source, timeout):
    if not graph.path_original().exists():
        return "SKIP", "no .mtx"
    exe = SPLA_BUILD / (algo + config.EXECUTABLE_EXT)
    if not exe.exists():
        return "SKIP", "no binary"
    cmd = [
        str(exe),
        f"--mtxpath={graph.path_original()}",
        f"--niters={niters}",
        f"--source={source}",
        "--run-cpu=0",
        "--undirected=0",
        f"--platform={platform}",
        f"--device={device_idx}",
    ]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "FAIL", f"timeout after {timeout}s"
    # A non-zero exit (crash, even after the success marker was printed) is a
    # failure, not a pass: GPU memory corruption can segfault in finalize()
    # after "CHECK acc" is already on stdout.
    if p.returncode != 0:
        return "FAIL", f"exit {p.returncode}"
    out = p.stdout + "\n" + p.stderr
    n_verify = sum(1 for line in out.splitlines() if "VERIFY:" in line)
    if n_verify:
        return "FAIL", f"{n_verify} VERIFY lines"
    if "CHECK acc" in out:
        return "PASS", ""
    return "WARN", "no 'CHECK acc' (GPU check did not run?)"


def check_gunrock(graph, algo, backend, niters, source, timeout):
    from . import driver_gunrock

    exe = GR_ROOT / f"build-{backend}" / "bin" / (algo + config.EXECUTABLE_EXT)
    if not exe.exists():
        return "SKIP", "no binary"
    if not graph.path().exists():
        return "SKIP", "no .conv"
    # The gunrock `pr` example has no --validate flag; `tc` validates but takes
    # no --src (triangle counting has no source vertex). Passing an
    # unrecognized option makes cxxopts abort before any output.
    if algo == "pr":
        return "SKIP", "pr example has no --validate"
    tmp = driver_gunrock.DriverGunrock._symmetric_mtx(graph)
    try:
        cmd = [str(exe), f"--market={tmp}", "--validate"]
        if algo in ("bfs", "sssp"):
            cmd.append(f"--src={source}")
        if algo == "tc":
            # tc::run only reduces the total when --reduce is set; otherwise
            # total_triangles stays 0 and the total comparison is a false
            # positive. Per-vertex counts are always computed.
            cmd.append("--reduce")
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "FAIL", f"timeout after {timeout}s"  # finally: unlinks tmp
        if p.returncode != 0:  # finally: unlinks tmp
            return "FAIL", f"exit {p.returncode}"
        m = re.search(r"Number of errors\s*:\s*(\d+)", p.stdout)
        if not m:
            return "WARN", "no 'Number of errors' in output"
        n = int(m.group(1))
        return ("PASS" if n == 0 else "FAIL"), f"errors={n}"
    finally:
        os.unlink(tmp)


def check_lagraph(graph, algo, niters, source, timeout):
    import tempfile

    exe = LAGRAPH_BUILD / (LAGRAPH_DEMOS[algo] + config.EXECUTABLE_EXT)
    if not exe.exists():
        return "SKIP", "no binary (build lagraph first)"
    if not graph.path().exists():
        return "SKIP", "no .conv"
    # Needs a build with LG_CHECK_RESULT=1 (patches/lagraph-answer-check.patch);
    # otherwise the check lines below are absent and we report WARN.
    cmd = [str(exe), str(graph.path())]
    tmp_src = tmp_dump = None
    env = dict(os.environ)
    try:
        if algo in ("bfs", "sssp"):
            fd, tmp_src = tempfile.mkstemp(suffix=".mtx")
            with os.fdopen(fd, "w") as f:
                # 1-based source, single trial
                f.write(f"%%MatrixMarket matrix array real general\n% source\n1 1\n{source + 1}\n")
            cmd.append(tmp_src)
        if algo == "pr":
            fd, tmp_dump = tempfile.mkstemp(suffix=".txt")
            os.close(fd)
            env["ANSWER_DUMP"] = tmp_dump
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "FAIL", f"timeout after {timeout}s"  # finally: unlinks temps
        if p.returncode != 0:  # finally: unlinks temps
            return "FAIL", f"exit {p.returncode}"
        out = p.stdout + "\n" + p.stderr
        if "error:" in out:
            line = next(ln for ln in out.splitlines() if "error:" in ln)
            return "FAIL", line.strip()[:80]
        if algo == "bfs":
            if not re.search(r"check: [\d.e+-]+ sec", out):
                return "WARN", "no check line (LG_CHECK_RESULT=1 build?)"
            return "PASS", ""
        if algo == "sssp":
            if not re.search(r"total check time: [\d.e+-]+ sec", out):
                return "WARN", "no check line (LG_CHECK_RESULT=1 build?)"
            return "PASS", ""
        if algo == "tc":
            m_slow = re.search(r"# of triangles: (\d+) slow time", out)
            if not m_slow:
                return "WARN", "no slow-tri line (LG_CHECK_RESULT=1 build?)"
            # The demo's own count: the warmup line prints it as an exact
            # integer on its own line (trial lines use scientific notation).
            # Both counts must be present to compare; a missing demo line means
            # the check could not run, so report WARN (not a silent PASS).
            m_demo = re.search(r"^# of triangles: (\d+)\s*$", out, re.M)
            if not m_demo:
                return "WARN", "no demo count line (cannot compare)"
            if int(m_slow.group(1)) != int(m_demo.group(1)):
                return "FAIL", f"slow={m_slow.group(1)} demo={m_demo.group(1)}"
            return "PASS", f"tri={m_slow.group(1)}"
        # pr: sanity-check the dumped ranks (no built-in check exists).
        # LAGr_PageRankGAP IGNORES sinks (documented in LAGr_PageRankGAP.c):
        # mass leaks at vertices with no outgoing edges, so the total rank sum
        # S is < 1. Exactly how much leaks depends on how much rank reaches the
        # sinks, so a point estimate is unreliable -- the old "1 - d*N/n"
        # assumed sinks receive no inflow and false-FAILED sink-heavy graphs.
        # Instead check the tight bound: S = 1 - (d/(1-d))*T where T is the
        # steady-state rank on sinks, hence 1 - d <= S <= 1 (d = 0.85 ->
        # 0.15 <= S <= 1). This catches gross errors (negative ranks, mass
        # leaking away entirely) without rejecting correct answers.
        # The UPPER bound carries a +1e-3 tolerance: LAGr_PageRankGAP stops
        # when the L1 residual < tol (1e-4 in the demo), so a correct answer
        # can sit up to ~tol/(1-d) ~ 6.7e-4 above the exact steady state -
        # for a sink-free graph the exact sum is 1.0, so a correct sum can
        # legitimately reach ~1.00067. The margin covers that convergence
        # slack plus the %g dump noise (~1e-7). The lower bound is exact.
        m_nsink = re.search(r"nsinks: (\d+)", out)
        n_sinks = int(m_nsink.group(1)) if m_nsink else 0
        vals: list[float] = []
        with open(tmp_dump) as f:  # type: ignore[arg-type]  # tmp_dump set in the pr branch above
            for line in f:
                if line.strip():
                    vals.append(float(line))
        if not vals:
            return "WARN", "empty ANSWER_DUMP"
        s = sum(vals)
        lo, hi = 1.0 - 0.85, 1.0 + 1e-3
        if s < lo or s > hi or min(vals) < 0:
            return "FAIL", (
                f"sum={s:.6f} outside [{lo:.2f}, {hi:.4f}] (nsinks={n_sinks}) min={min(vals):.3g}"
            )
        return "PASS", f"n={len(vals)} sum={s:.6f} nsinks={n_sinks}"
    finally:
        for t in (tmp_src, tmp_dump):
            if t and os.path.exists(t):
                os.unlink(t)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graphbench verify", description=__doc__)
    ap.add_argument(
        "--host",
        default=None,
        help="Host id from results/hosts.json (default: auto-detect via hardware fingerprint)",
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
        "--graph", help="Comma separated graph ids to verify (default: all graphs of each algo)"
    )
    ap.add_argument(
        "--niters",
        type=int,
        default=1,
        help="Runs per cell for spla (default 1); gunrock and lagraph run their "
        "demos' fixed trial counts and ignore this",
    )
    ap.add_argument(
        "--source",
        type=int,
        default=config.DEFAULT_SOURCE_VERTEX,
        help="Source vertex for bfs, sssp, etc.",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-run timeout in seconds; a hung tool then reports "
        "FAIL instead of stalling (0 = no timeout)",
    )
    args = ap.parse_args(argv)
    timeout = args.timeout or None

    hosts = load_hosts()
    try:
        host = hostmatch.resolve_host(hosts, explicit=args.host)
    except hostmatch.HostResolutionError as e:
        sys.exit(str(e))

    if args.device == "all":
        devices = host["devices"]
    else:
        wanted = [x.strip() for x in args.device.split(",")]
        devices = [d for d in host["devices"] if d["id"] in wanted]
        if not devices and host["devices"]:
            # A typo'd --device must not silently verify nothing (0 PASS,
            # 0 FAIL, exit 0): the host has devices, so an empty selection
            # means every requested id was unknown.
            sys.exit(
                f"Unknown device(s) {sorted(set(wanted))} for host '{host['id']}'. "
                f"Available: {[d['id'] for d in host['devices']]}"
            )
    algos = dataset.ALGORITHMS if args.algo == "all" else [a.strip() for a in args.algo.split(",")]
    unknown = set(algos) - set(dataset.ALGORITHMS)
    if unknown:
        sys.exit(f"Unknown algorithm(s) {sorted(unknown)}. Available: {list(dataset.ALGORITHMS)}")
    tool_filter = None if args.tool == "all" else set(t.strip() for t in args.tool.split(","))

    if args.graph:
        by_id = {g.identifier: g for g in dataset.GRAPHS_DATA.values()}
        graph_ids = [g.strip() for g in args.graph.split(",")]
        unknown = set(graph_ids) - set(by_id)
        if unknown:
            sys.exit(f"Unknown graph(s) {sorted(unknown)}. Available: {sorted(by_id)}")
        graphs = [by_id[g] for g in graph_ids]
        graphs_by_algo = {a: graphs for a in algos}
    else:
        graphs_by_algo = dataset.GRAPHS

    # Verify the OpenCL platform/device mapping in hosts.json against what the
    # spla binary actually sees before running spla (its bundled ICD loader
    # enumerates vendor ICDs in raw readdir() order, which can differ from
    # clinfo's and even change between runs - see opencl_enum.py). A stale
    # mapping would silently verify the wrong device, or a silent CPU fallback
    # (env: none), and still print PASS. The in-place repair flows into the
    # loop below (same devices list).
    benchmark.verify_opencl_mapping(devices, tool_filter)

    print(
        f"Verify on host={host['id']} devices={[d['id'] for d in devices]} "
        f"algos={algos} tools={sorted(tool_filter) if tool_filter else 'all'}"
    )
    results = []
    for device in devices:
        for tool in applicable_tools(device):
            if tool_filter is not None and tool not in tool_filter:
                continue
            for algo in algos:
                for g in graphs_by_algo[algo]:
                    if tool == "spla":
                        st, msg = check_spla(
                            g,
                            algo,
                            device["opencl"]["platform"],
                            device["opencl"]["device"],
                            args.niters,
                            args.source,
                            timeout,
                        )
                    elif tool == "gunrock":
                        st, msg = check_gunrock(
                            g, algo, device["vendor"], args.niters, args.source, timeout
                        )
                    else:  # lagraph
                        st, msg = check_lagraph(g, algo, args.niters, args.source, timeout)
                    results.append((device["id"], tool, algo, g.id, st, msg))
                    print(f"  [{st:<4}] {device['id']:<10} {tool:<8} {algo:<5} {g.id:<20} {msg}")

    fails = [r for r in results if r[4] == "FAIL"]
    warns = [r for r in results if r[4] == "WARN"]
    print(
        f"\nSummary: {sum(1 for r in results if r[4] == 'PASS')} PASS, "
        f"{len(fails)} FAIL, {len(warns)} WARN, "
        f"{sum(1 for r in results if r[4] == 'SKIP')} SKIP, "
        f"{sum(1 for r in results if r[4] == 'TODO')} TODO"
    )
    if fails:
        print("FAILURES:")
        for r in fails:
            print(f"  {r}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
