#!/usr/bin/env python3
"""Show the OpenCL platform/device mapping as seen by the spla binary,
audit it against results/hosts.json, and repair it.

Usage:
  python3 -m graphbench opencl            # print the mapping table
  python3 -m graphbench opencl --audit    # also check hosts.json entries
  python3 -m graphbench opencl --fix      # repair stale + fill missing mappings

spla's statically-linked ICD loader enumerates vendor ICDs in raw readdir()
order, which can differ from clinfo's order and can even change between
runs. If --audit reports a mismatch, run --fix: it re-resolves each device by
identity (vendor + name, never guessing) and rewrites the opencl.platform/
device values in results/hosts.json. A device that cannot be resolved
unambiguously is left untouched and reported - fix that one by hand.

Since spla >= b7d2159 (gh-235), set_device falls back to CPU devices on
GPU-less platforms, so the table also lists PoCL CPU devices (marked
[cpu], vendor pocl_cpu); they are valid opencl targets in hosts.json.
"""

import argparse
import json
import sys
from pathlib import Path

from . import collect, hostmatch, opencl_enum


def main(argv=None, repo_root=None):
    parser = argparse.ArgumentParser(prog="graphbench opencl", description=__doc__)
    parser.add_argument(
        "--audit",
        action="store_true",
        help="audit the current host's entries in results/hosts.json",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="repair stale and fill missing opencl mappings in results/hosts.json",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="host id to audit/fix (default: auto-detect via hardware fingerprint)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="with --fix --host: allow rewriting that host's mapping from this "
        "machine's enumeration even when this machine's fingerprint does not "
        "match it",
    )
    args = parser.parse_args(argv)

    repo_root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    try:
        mapping = opencl_enum.enumerate(repo_root)
    except opencl_enum.OpenCLEnumError as e:
        sys.exit(f"error: {e}")

    print(f"OpenCL devices as seen by spla's ICD loader ({opencl_enum.find_enum_bin(repo_root)}):")
    print(opencl_enum.format_table(mapping))

    if not (args.audit or args.fix):
        return

    hosts_file = repo_root / "results" / "hosts.json"
    if not hosts_file.exists():
        sys.exit(f"error: {hosts_file} not found")
    hosts = json.loads(hosts_file.read_text())["hosts"]
    try:
        host = hostmatch.resolve_host(hosts, explicit=args.host)
    except hostmatch.HostResolutionError as e:
        sys.exit(f"error: {e}")
    host_id = host["id"]

    if args.fix and args.host is not None:
        _guard_remote_fix(hosts, host_id, args.force)

    if args.fix:
        _fix(mapping, host, host_id, hosts_file)
        return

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
            print(f"  ok       {dev['id']}: platform {oc['platform']}/device {oc['device']}")
    if bad:
        sys.exit(
            f"\n{bad} device(s) misconfigured - run `graphbench opencl --fix` to "
            f"repair, or fix opencl.platform/device in results/hosts.json to "
            f"match the table above."
        )
    print("\nAll devices consistent.")


def _guard_remote_fix(hosts, host_id: str, force: bool) -> None:
    """Refuse ``--fix --host <other-host>`` when this machine is clearly a
    different host.

    --fix persists THIS machine's enumeration to the named host's entry.
    With an explicit --host the resolution is a pure id lookup (no
    fingerprint check), so running it on the wrong box would silently
    rewrite another machine's mapping with this machine's indices - a
    wrong-device run waiting to happen. Compare the explicit id against
    this machine's fingerprint:
      - exactly one match, a different id -> refuse (clear error; --force
        overrides, for the rare legitimate cross-machine repair);
      - zero or multiple matches -> warn and proceed (the fingerprint is
        inconclusive - e.g. a new or drifted machine - so refusing would
        block legitimate use).
    """
    if force:
        return
    cpu, gpu_names = hostmatch.live_fingerprint()
    matches = hostmatch.match_hosts(hosts, cpu, gpu_names)
    if len(matches) == 1 and matches[0].get("id") != host_id:
        sys.exit(
            f"error: this machine's fingerprint matches host '{matches[0]['id']}', "
            f"not '{host_id}'; refusing to rewrite '{host_id}'s opencl mapping "
            "from this machine's enumeration (use --force to override)"
        )
    if len(matches) != 1:
        print(
            f"warning: this machine's fingerprint does not uniquely match "
            f"'{host_id}' ({len(matches)} match(es)); its opencl mapping will be "
            "written from THIS machine's enumeration"
        )


def _fix(mapping, host, host_id: str, hosts_file: Path) -> None:
    """Repair stale and fill missing opencl mappings for the host, persisting
    the change to results/hosts.json. Prints a before/after for each changed
    device. Exits non-zero if any device could not be resolved unambiguously
    (left untouched, for manual attention)."""
    print(f"\nFixing opencl mappings for '{host_id}':")
    before = {d["id"]: d.get("opencl") for d in host["devices"]}
    added, repaired, unresolved = opencl_enum.sync_opencl(mapping, host["devices"])
    for d in host["devices"]:
        dev_id, oc = d["id"], d.get("opencl")
        if dev_id in added:
            print(f"  added    {dev_id}: platform {oc['platform']}/device {oc['device']}")
        elif dev_id in repaired:
            b = before[dev_id]
            print(
                f"  repaired {dev_id}: was platform {b['platform']}/device "
                f"{b['device']}, now platform {oc['platform']}/device {oc['device']}"
            )
    if added or repaired:
        doc = json.loads(hosts_file.read_text())
        for h in doc["hosts"]:
            if h.get("id") == host_id:
                h["devices"] = host["devices"]
                break
        collect.write_atomic(hosts_file, json.dumps(doc, indent=2) + "\n")
        print(f"\nUpdated {hosts_file}")
    else:
        print("  (nothing to fix)")
    if unresolved:
        print(
            f"\nwarning: could not unambiguously resolve: {', '.join(unresolved)} "
            f"- fix these manually to match the table above."
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
