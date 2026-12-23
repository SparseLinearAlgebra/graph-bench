#!/usr/bin/env python3
"""
Validate results/hosts.json and results/runs.jsonl.

Used locally before committing results and in CI on PRs.
Exits non-zero if any problem is found.
"""

import argparse
import json
import sys
from pathlib import Path

from . import config, dataset

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"

TOOLS = {"spla", "gunrock", "lagraph"}
ALGOS = {"bfs", "sssp", "pr", "tc"}
STATUSES = {"ok", "error", "skipped"}
NUMERIC_FIELDS = ("warmup_ms", "avg_ms", "sd_ms", "min_ms", "max_ms")
REQUIRED_RECORD_FIELDS = ("ts", "host", "device", "tool", "algo", "graph", "status")


def validate_hosts(doc):
    errors = []
    hosts = doc.get("hosts")
    if not isinstance(hosts, list):
        return ["hosts.json: top-level 'hosts' list missing"]
    seen_hosts = set()
    for h in hosts:
        hid = h.get("id", "<no id>")
        if hid in seen_hosts:
            errors.append(f"hosts.json: duplicate host id '{hid}'")
        seen_hosts.add(hid)
        devices = h.get("devices")
        if not isinstance(devices, list) or not devices:
            errors.append(f"hosts.json: host '{hid}' has no devices")
            continue
        seen_devs = set()
        for d in devices:
            did = d.get("id", "<no id>")
            for f in ("id", "vendor", "type", "name"):
                if f not in d:
                    errors.append(f"hosts.json: host '{hid}' device '{did}' missing field '{f}'")
            if did in seen_devs:
                errors.append(f"hosts.json: host '{hid}' duplicate device id '{did}'")
            seen_devs.add(did)
            if d.get("type") not in ("gpu", "cpu"):
                errors.append(
                    f"hosts.json: host '{hid}' device '{did}' invalid type '{d.get('type')}'"
                )
            ff = d.get("form_factor")
            if ff is not None:
                if ff not in ("integrated", "discrete"):
                    errors.append(
                        f"hosts.json: host '{hid}' device '{did}' invalid form_factor '{ff}'"
                    )
                elif d.get("type") != "gpu":
                    errors.append(
                        f"hosts.json: host '{hid}' device '{did}' has form_factor "
                        f"but type is not 'gpu'"
                    )
            if "mobile" in d:
                if not isinstance(d["mobile"], bool):
                    errors.append(f"hosts.json: host '{hid}' device '{did}' mobile must be bool")
                elif d.get("form_factor") != "discrete":
                    errors.append(
                        f"hosts.json: host '{hid}' device '{did}' has 'mobile' "
                        f"but form_factor is not 'discrete'"
                    )
            oc = d.get("opencl")
            if oc is not None:
                for f in ("platform", "device"):
                    if not isinstance(oc.get(f), int):
                        errors.append(
                            f"hosts.json: host '{hid}' device '{did}' opencl.{f} must be int"
                        )
                # spla targets both GPU devices and PoCL CPU devices
                # (spla >= b7d2159, gh-235), so opencl mappings are valid
                # on any device type.
    return errors


def validate_runs(runs, hosts):
    errors = []
    hosts_by_id = {h.get("id"): h for h in hosts}
    graphs = set(dataset.GRAPHS_DATA.keys())
    for i, r in enumerate(runs, start=1):
        where = f"runs.jsonl line {i}"
        for f in REQUIRED_RECORD_FIELDS:
            if f not in r:
                errors.append(f"{where}: missing field '{f}'")
        if r.get("host") not in hosts_by_id:
            errors.append(f"{where}: unknown host '{r.get('host')}'")
        else:
            dev_ids = {d.get("id") for d in hosts_by_id[r["host"]].get("devices", [])}
            if r.get("device") not in dev_ids:
                errors.append(f"{where}: host '{r['host']}' has no device '{r.get('device')}'")
        if r.get("tool") not in TOOLS:
            errors.append(f"{where}: unknown tool '{r.get('tool')}'")
        if r.get("algo") not in ALGOS:
            errors.append(f"{where}: unknown algo '{r.get('algo')}'")
        if r.get("graph") not in graphs:
            errors.append(f"{where}: unknown graph '{r.get('graph')}'")
        if r.get("status") not in STATUSES:
            errors.append(f"{where}: invalid status '{r.get('status')}'")
        if r.get("status") == "ok":
            for f in NUMERIC_FIELDS:
                v = r.get(f)
                if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0:
                    errors.append(f"{where}: field '{f}' must be a non-negative number, got {v!r}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench validate", description=__doc__)
    parser.add_argument("--hosts", default=str(HOSTS_FILE), help="Registry file to validate")
    parser.add_argument("--runs", default=str(RUNS_FILE), help="Records file to validate")
    args = parser.parse_args(argv)

    errors = []
    hosts_doc = json.loads(Path(args.hosts).read_text())
    hosts = hosts_doc.get("hosts", [])
    errors += validate_hosts(hosts_doc)

    runs_path = Path(args.runs)
    runs = []
    if runs_path.exists():
        for i, line in enumerate(runs_path.read_text().splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append(f"runs.jsonl line {i}: invalid JSON: {e}")
    errors += validate_runs(runs, hosts)

    if errors:
        print(f"INVALID: {len(errors)} problem(s) found")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    print(f"OK: {len(hosts)} host(s), {len(runs)} run record(s)")


if __name__ == "__main__":
    main()
