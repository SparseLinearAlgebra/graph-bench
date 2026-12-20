#!/usr/bin/env python3
"""
Validate results/hosts.json and results/runs.jsonl.

Used locally before committing results and in CI on PRs.
Exits non-zero if any problem is found.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TypeGuard

from . import config, dataset

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"

TOOLS = {"spla", "gunrock", "lagraph"}
ALGOS = {"bfs", "sssp", "pr", "tc"}
STATUSES = {"ok", "error", "skipped"}
NUMERIC_FIELDS = ("warmup_ms", "avg_ms", "sd_ms", "min_ms", "max_ms")
REQUIRED_RECORD_FIELDS = ("ts", "host", "device", "tool", "algo", "graph", "status")
# Canonical ts format (stats.utc_now_iso): strict ISO-8601 UTC, second
# precision. A malformed ts also breaks merge's latest-ts ranking.
TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")

# Publish-safe host/device id: lowercase letters/digits separated by single
# dashes (e.g. 'ryzen-v100'). The format check cannot enforce publish-safety
# itself: a slug like 'someuser-pc' passes the regex but must never be
# published (no usernames or local hostnames).
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _is_number(v: object) -> TypeGuard[int | float]:
    """True for int/float values (bool excluded)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_hosts(doc):
    errors = []
    hosts = doc.get("hosts")
    if not isinstance(hosts, list):
        return ["hosts.json: top-level 'hosts' list missing"]
    seen_hosts = set()
    for h in hosts:
        hid = h.get("id")
        if not isinstance(hid, str) or not hid:
            errors.append("hosts.json: host entry is missing a string 'id'")
            hid = "<no id>"
        elif not SLUG_RE.match(hid):
            errors.append(
                f"hosts.json: host id '{hid}' is not a publish-safe slug "
                f"(lowercase alphanumerics separated by single dashes)"
            )
        if hid in seen_hosts:
            errors.append(f"hosts.json: duplicate host id '{hid}'")
        seen_hosts.add(hid)
        devices = h.get("devices")
        if not isinstance(devices, list) or not devices:
            errors.append(f"hosts.json: host '{hid}' has no devices")
            continue
        seen_devs = set()
        seen_opencl: dict[tuple[int, int], str] = {}
        for d in devices:
            did = d.get("id", "<no id>")
            for f in ("id", "vendor", "type", "name"):
                if f not in d:
                    errors.append(f"hosts.json: host '{hid}' device '{did}' missing field '{f}'")
            if isinstance(did, str) and did and not SLUG_RE.match(did):
                errors.append(
                    f"hosts.json: host '{hid}' device id '{did}' is not a publish-safe slug "
                    f"(lowercase alphanumerics separated by single dashes)"
                )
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
                    v = oc.get(f)
                    if not isinstance(v, int) or isinstance(v, bool):
                        errors.append(
                            f"hosts.json: host '{hid}' device '{did}' opencl.{f} must be int"
                        )
                    elif v < 0:
                        errors.append(
                            f"hosts.json: host '{hid}' device '{did}' opencl.{f} "
                            f"must be >= 0, got {v}"
                        )
                # Two devices must not point at the same physical OpenCL
                # device (same platform + device indices).
                if isinstance(oc.get("platform"), int) and isinstance(oc.get("device"), int):
                    oc_key = (oc["platform"], oc["device"])
                    if oc_key in seen_opencl:
                        errors.append(
                            f"hosts.json: host '{hid}' device '{did}' duplicates opencl "
                            f"(platform, device) {oc_key!r} of device '{seen_opencl[oc_key]}'"
                        )
                    else:
                        seen_opencl[oc_key] = did
                # spla targets both GPU devices and PoCL CPU devices
                # (spla >= b7d2159, gh-235), so opencl mappings are valid
                # on any device type.
    return errors


def validate_runs(runs, hosts):
    errors = []
    hosts_by_id = {h.get("id"): h for h in hosts}
    graphs = set(dataset.GRAPHS_DATA.keys())
    seen_keys: dict[tuple[object, ...], int] = {}
    for i, r in enumerate(runs, start=1):
        where = f"runs.jsonl line {i}"
        if not isinstance(r, dict):
            errors.append(
                f"{where}: not a JSON object (got {type(r).__name__}); "
                f"each line must be one record object"
            )
            continue
        for f in REQUIRED_RECORD_FIELDS:
            if f not in r:
                errors.append(f"{where}: missing field '{f}'")
        # Dedup invariant: at most one record per (host, device, tool, algo,
        # graph); consumers resolve duplicates by latest ts, so the canonical
        # file should never contain them.
        key = (r.get("host"), r.get("device"), r.get("tool"), r.get("algo"), r.get("graph"))
        if key in seen_keys:
            errors.append(
                f"{where}: duplicate key (host, device, tool, algo, graph) {key!r} "
                f"(first seen at line {seen_keys[key]})"
            )
        else:
            seen_keys[key] = i
        if r.get("host") not in hosts_by_id:
            errors.append(f"{where}: unknown host '{r.get('host')}'")
        else:
            devices_by_id = {d.get("id"): d for d in hosts_by_id[r["host"]].get("devices", [])}
            device = devices_by_id.get(r.get("device"))
            if device is None:
                errors.append(f"{where}: host '{r['host']}' has no device '{r.get('device')}'")
            else:
                # Tool/device applicability: lagraph is CPU-only (it runs on
                # the native host CPU, never on a GPU or PoCL device);
                # gunrock is GPU-only (CUDA/HIP, never on a CPU or PoCL
                # device); spla needs the device's opencl mapping to target
                # it.
                if r.get("tool") == "lagraph" and r.get("device") != "host-cpu":
                    errors.append(
                        f"{where}: lagraph is CPU-only: device must be 'host-cpu', "
                        f"got '{r.get('device')}'"
                    )
                if r.get("tool") == "gunrock" and device.get("type") != "gpu":
                    errors.append(
                        f"{where}: gunrock is GPU-only (CUDA/HIP): device must have "
                        f"type 'gpu', got '{device.get('type')}'"
                    )
                if r.get("tool") == "spla" and "opencl" not in device:
                    errors.append(
                        f"{where}: spla requires an opencl mapping, but host '{r['host']}' "
                        f"device '{r.get('device')}' has none"
                    )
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
            # A zero mean/min/max on an ok record is not a valid measurement
            # (sub-50 us runs serialize as 0.0 after rounding to 4 dp) and
            # would poison every consumer that divides by it.
            for f in ("avg_ms", "min_ms", "max_ms"):
                v = r.get(f)
                if _is_number(v) and v == 0:
                    errors.append(
                        f"{where}: field '{f}' is 0 on an ok record "
                        f"(host={r.get('host')} device={r.get('device')} tool={r.get('tool')} "
                        f"algo={r.get('algo')} graph={r.get('graph')} ts={r.get('ts')}): "
                        f"a zero-meaningful timing is not a valid measurement; "
                        f"re-run the benchmark or remove the record"
                    )
            # Timing consistency is a warning, not an error: a min > max or
            # an avg outside [min, max] smells like a bad measurement, but
            # the record is still usable (consumers divide by avg only).
            mn, mx, av = r.get("min_ms"), r.get("max_ms"), r.get("avg_ms")
            if _is_number(mn) and _is_number(mx) and _is_number(av):
                if mn > mx or not (mn <= av <= mx):
                    print(
                        f"warning: {where}: timing inconsistency "
                        f"(host={r.get('host')} device={r.get('device')} tool={r.get('tool')} "
                        f"algo={r.get('algo')} graph={r.get('graph')} ts={r.get('ts')}): "
                        f"min_ms={mn} max_ms={mx} avg_ms={av} (expected min <= avg <= max)",
                        file=sys.stderr,
                    )
        if r.get("status") in ("error", "skipped") and "error" not in r:
            errors.append(
                f"{where}: status '{r.get('status')}' record is missing the 'error' field"
            )
        ts = r.get("ts")
        if "ts" in r and not (isinstance(ts, str) and TS_RE.fullmatch(ts)):
            errors.append(
                f"{where}: ts must be an ISO-8601 UTC timestamp (YYYY-MM-DDTHH:MM:SSZ), got {ts!r}"
            )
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
