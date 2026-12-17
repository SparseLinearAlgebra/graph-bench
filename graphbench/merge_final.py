#!/usr/bin/env python3
"""
Merge the per-host final benchmark files into results/runs.jsonl.

The final benchmark (2026-11-29) supersedes the smoke-test records that
currently live in runs.jsonl (those remain in git history, commit cf8fc10).
The merged file contains ONLY the final records: 4 hosts, 18 real
graphs, Release builds.

Steps:
  1. sanity-check each per-host file (schema, host id, no duplicate keys)
  2. replace results/runs.jsonl with the concatenation (host order below)
  3. run validate.py
  4. run render_dashboard.py

Usage:  python3 -m graphbench.merge_final [--skip-render]
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from . import config

ROOT = config.ROOT
RUNS = ROOT / "results" / "runs.jsonl"

# Deterministic host order for the merged file. The per-host working
# files (gitignored) keep their original local names and records use
# the original local host ids.
HOST_FILES = [
    ("vkutuev-pc", "runs_vkutuev-pc_final.jsonl"),
    ("zhigul", "runs_zhigul_final.jsonl"),
    ("streamer", "runs_streamer_final.jsonl"),
    ("jupiter", "runs_jupiter_final.jsonl"),
]

# The published merged file uses hardware-slug host ids instead of the
# local names (which contain personal info). Records are remapped after
# loading, so re-merging stays consistent with the published file.
HOST_RENAME = {
    "vkutuev-pc": "i5-irisxe",
    "zhigul": "ryzen-v100",
    "streamer": "i7-rx6750xt",
    "jupiter": "milkv-jupiter",
}

REQUIRED = ("ts", "host", "device", "tool", "algo", "graph", "status")


def dedupe(records):
    """One record per (host, device, tool, algo, graph): prefer status ok,
    then latest ts. Re-runs (e.g. a host resume re-running 10 partial
    gunrock bfs graphs) supersede earlier records; an ok record is never
    discarded in favor of a later error record (transient hardware failure).
    Returns (kept, n_dropped)."""
    best: dict[tuple[str, ...], dict] = {}
    for r in records:
        key = (r["host"], r["device"], r["tool"], r["algo"], r["graph"])
        cur = best.get(key)
        if cur is None:
            best[key] = r
            continue
        # (status ok first, then ts) — higher wins
        rank_new = (r["status"] == "ok", r["ts"])
        rank_cur = (cur["status"] == "ok", cur["ts"])
        if rank_new > rank_cur:
            best[key] = r
    return list(best.values()), len(records) - len(best)


def check_file(path: Path, expect_host: str):
    """Return (records, problems)."""
    problems = []
    records = []
    seen = set()
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {i}: bad JSON ({e})")
            continue
        for f in REQUIRED:
            if f not in r:
                problems.append(f"line {i}: missing field '{f}'")
        if r.get("host") != expect_host:
            problems.append(f"line {i}: host={r.get('host')!r}, expected {expect_host!r}")
        if r.get("status") == "ok":
            for f in ("warmup_ms", "avg_ms", "sd_ms", "min_ms", "max_ms"):
                if not isinstance(r.get(f), (int, float)):
                    problems.append(f"line {i}: ok record missing numeric {f}")
        key = (
            r.get("ts"),
            r.get("host"),
            r.get("device"),
            r.get("tool"),
            r.get("algo"),
            r.get("graph"),
        )
        if key in seen:
            problems.append(f"line {i}: DUPLICATE record {key}")
        seen.add(key)
        records.append(line)
    return records, problems


def main(argv=None):
    ap = argparse.ArgumentParser(prog="merge_final")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args(argv)

    all_records = []
    ok = True
    for host, fname in HOST_FILES:
        path = ROOT / "results" / fname
        if not path.exists():
            print(f"MISSING: {path}")
            ok = False
            continue
        lines, problems = check_file(path, host)
        c: Counter[tuple[str, str, str]] = Counter()
        for line in lines:
            r = json.loads(line)
            c[(r["device"], r["tool"], r["status"])] += 1
        print(f"\n{fname}: {len(lines)} records")
        for k in sorted(c):
            print(f"   {k[0]:10s} {k[1]:9s} {k[2]:6s} {c[k]}")
        for p in problems:
            print(f"   PROBLEM: {p}")
            ok = False
        for line in lines:
            r = json.loads(line)
            r["host"] = HOST_RENAME.get(r["host"], r["host"])
            all_records.append(r)

    if not ok:
        print("\nProblems found — aborting, runs.jsonl untouched.")
        sys.exit(1)

    kept, dropped = dedupe(all_records)
    if dropped:
        print(
            f"\nDeduplicated {dropped} superseded records "
            f"(prefer ok, then latest ts); {len(kept)} kept."
        )

    RUNS.write_text("\n".join(json.dumps(r) for r in kept) + "\n")
    print(f"Wrote {RUNS} ({len(kept)} records)")

    print("\n=== graphbench validate ===")
    rc = subprocess.call([sys.executable, "-m", "graphbench", "validate"], cwd=str(ROOT))
    if rc != 0:
        print("validate FAILED")
        sys.exit(rc)

    if not args.skip_render:
        print("\n=== graphbench render dashboard ===")
        rc = subprocess.call(
            [sys.executable, "-m", "graphbench", "render", "dashboard"], cwd=str(ROOT)
        )
        if rc != 0:
            print("render dashboard FAILED")
            sys.exit(rc)

    print("\nDONE")


if __name__ == "__main__":
    main()
