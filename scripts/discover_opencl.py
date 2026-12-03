#!/usr/bin/env python3
"""Show the OpenCL platform/device mapping as seen by the spla binary,
and audit it against results/hosts.json.

Usage:
  python3 scripts/discover_opencl.py            # print the mapping table
  python3 scripts/discover_opencl.py --audit    # also check hosts.json entries

spla's statically-linked ICD loader enumerates vendor ICDs in raw readdir()
order, which can differ from clinfo's order and can even change between
runs. If --audit reports a mismatch, fix the opencl.platform/device values
in results/hosts.json to match the table (or re-run this script after
changing the ICD configuration).

Note: only platforms with GPU-type devices are listed - spla's set_device
filters CL_DEVICE_TYPE_GPU, so CPU-only platforms (e.g. PoCL) are not
usable by spla and must not carry an opencl mapping in hosts.json.
"""
import argparse
import json
import socket
import sys
from pathlib import Path

import opencl_enum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true",
                        help="audit the current host's entries in results/hosts.json")
    parser.add_argument("--host", default=None,
                        help="host id to audit (default: this hostname)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    try:
        mapping = opencl_enum.enumerate(repo_root)
    except opencl_enum.OpenCLEnumError as e:
        sys.exit(f"error: {e}")

    print(f"OpenCL GPU devices as seen by the spla binary "
          f"({opencl_enum.find_spla_bin(repo_root)}):")
    print(opencl_enum.format_table(mapping))

    if args.audit:
        host_id = args.host or socket.gethostname()
        hosts_file = repo_root / "results" / "hosts.json"
        if not hosts_file.exists():
            sys.exit(f"error: {hosts_file} not found")
        hosts = json.loads(hosts_file.read_text())
        host = next((h for h in hosts["hosts"] if h["id"] == host_id), None)
        if host is None and host_id == socket.gethostname():
            host = next((h for h in hosts["hosts"]
                         if h.get("hostname") == host_id), None)
        if host is None:
            sys.exit(f"error: host '{host_id}' not in {hosts_file.name} "
                     f"(available: {[h['id'] for h in hosts['hosts']]})")
        print(f"\nAuditing hosts.json entries for '{host_id}':")
        bad = 0
        for dev in host["devices"]:
            if "opencl" not in dev:
                print(f"  skipped  {dev['id']}: not an OpenCL target")
                continue
            err = opencl_enum.verify_device(mapping, dev)
            if err:
                bad += 1
                print(f"  MISMATCH {dev['id']}: {err}")
            else:
                oc = dev["opencl"]
                print(f"  ok       {dev['id']}: "
                      f"platform {oc['platform']}/device {oc['device']}")
        if bad:
            sys.exit(f"\n{bad} device(s) misconfigured - fix opencl.platform/device "
                     f"in results/hosts.json to match the table above.")
        print("\nAll devices consistent.")


if __name__ == "__main__":
    main()
