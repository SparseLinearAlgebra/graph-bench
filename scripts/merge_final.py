#!/usr/bin/env python3
"""
Merge the per-host final benchmark files into results/runs.jsonl.

The final benchmark (2026-11-29) supersedes the smoke-test records that
currently live in runs.jsonl (those remain in git history, commit cf8fc10).
The merged file contains ONLY the final records: 4 hosts (jblab excluded),
18 real graphs, Release builds.

Steps:
  1. sanity-check each per-host file (schema, host id, no duplicate keys)
  2. replace results/runs.jsonl with the concatenation (host order below)
  3. run validate.py
  4. run render_dashboard.py

Usage:  python3 scripts/merge_final.py [--skip-render]
"""
import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402

ROOT = config.ROOT
RUNS = ROOT / "results" / "runs.jsonl"

# Deterministic host order for the merged file.
HOST_FILES = [
    ("vkutuev-pc", "runs_vkutuev-pc_final.jsonl"),
    ("zhigul", "runs_zhigul_final.jsonl"),
    ("streamer", "runs_streamer_final.jsonl"),
    ("jupiter", "runs_jupiter_final.jsonl"),
]

REQUIRED = ("ts", "host", "device", "tool", "algo", "graph", "status")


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
        key = (r.get("ts"), r.get("host"), r.get("device"), r.get("tool"),
               r.get("algo"), r.get("graph"))
        if key in seen:
            problems.append(f"line {i}: DUPLICATE record {key}")
        seen.add(key)
        records.append(line)
    return records, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    all_lines = []
    ok = True
    for host, fname in HOST_FILES:
        path = ROOT / "results" / fname
        if not path.exists():
            print(f"MISSING: {path}")
            ok = False
            continue
        lines, problems = check_file(path, host)
        c = Counter()
        for line in lines:
            r = json.loads(line)
            c[(r["device"], r["tool"], r["status"])] += 1
        print(f"\n{fname}: {len(lines)} records")
        for k in sorted(c):
            print(f"   {k[0]:10s} {k[1]:9s} {k[2]:6s} {c[k]}")
        for p in problems:
            print(f"   PROBLEM: {p}")
            ok = False
        all_lines.extend(lines)

    if not ok:
        print("\nProblems found — aborting, runs.jsonl untouched.")
        sys.exit(1)

    RUNS.write_text("\n".join(all_lines) + "\n")
    print(f"\nWrote {RUNS} ({len(all_lines)} records)")

    print("\n=== validate.py ===")
    rc = subprocess.call([sys.executable, str(Path(__file__).parent / "validate.py")])
    if rc != 0:
        print("validate.py FAILED")
        sys.exit(rc)

    if not args.skip_render:
        print("\n=== render_dashboard.py ===")
        rc = subprocess.call([sys.executable, str(Path(__file__).parent / "render_dashboard.py")])
        if rc != 0:
            print("render_dashboard.py FAILED")
            sys.exit(rc)

    print("\nDONE")


if __name__ == "__main__":
    main()
