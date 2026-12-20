"""Register this machine in results/hosts.json (fingerprint-driven).

Detects the hardware (CPU, OpenCL devices, RAM, tool versions), matches the
live fingerprint against the registry, and merges the entry:

  * fingerprint matches an existing host  -> idempotent refresh of that host
  * fingerprint matches multiple hosts    -> hard stop (pass --host=<id>)
  * no match (a new machine)              -> requires an explicit --host, or
    --yes to accept the derived hardware slug (e.g. i7-4790-gt1030-rx6750xt);
    interactively (tty) it asks first.

An explicit --host that names an existing entry whose fingerprint does not
match this machine is refused (it would clobber another machine's record).
Creating a NEW entry whose fingerprint already matches a registry host is
refused too (it would make every future auto-resolution on this machine
ambiguous); --force overrides.

Usage:
  python3 -m graphbench register
  python3 -m graphbench register --yes
  python3 -m graphbench register --host=my-slug
  python3 -m graphbench register --host=my-slug --force
  python3 -m graphbench register --tool-version spla=b7d2159
"""

import argparse
import json
import sys

from . import collect, hostmatch


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graphbench register", description=__doc__)
    ap.add_argument(
        "--host",
        default=None,
        help="Explicit host id (required for a new machine without --yes)",
    )
    ap.add_argument(
        "--yes", action="store_true", help="Non-interactive: accept the derived slug for a new host"
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Create the entry even when the fingerprint already matches a registry host "
        "(makes future auto-resolution on this machine ambiguous)",
    )
    ap.add_argument(
        "--tool-version",
        action="append",
        default=[],
        metavar="TOOL=VERSION",
        help="Override detected tool version (repeatable)",
    )
    args = ap.parse_args(argv)

    tool_versions = {}
    for kv in args.tool_version:
        if "=" not in kv:
            sys.exit(f"--tool-version expects TOOL=VERSION, got '{kv}'")
        k, v = kv.split("=", 1)
        tool_versions[k.strip()] = v.strip()

    cpu = collect.detect_cpu()
    devices = collect.detect_opencl()
    gpu_names = [d["name"] for d in devices if d.get("type") == "gpu"]
    gpu_ids = [d["id"] for d in devices if d.get("type") == "gpu"]

    doc = collect.load_hosts_doc()
    hosts = doc["hosts"]
    matches = hostmatch.match_hosts(hosts, cpu, gpu_names)

    if args.host:
        host_id = args.host
        existing = next((h for h in hosts if h["id"] == host_id), None)
        if existing is not None and existing not in matches:
            where = f" (it matches {[h['id'] for h in matches]})" if matches else ""
            sys.exit(
                f"error: this machine's fingerprint does not match host '{host_id}' "
                f"in {collect.HOSTS_FILE}{where}. Refusing to overwrite another "
                "machine's record; re-run on the matching machine or fix the registry."
            )
        if existing is None and matches and not args.force:
            # A second entry with the same fingerprint makes every future
            # fingerprint resolution on this machine ambiguous (2 matches)
            # - a self-inflicted trap with no warning at creation.
            sys.exit(
                f"error: this machine's fingerprint already matches host(s) "
                f"{[h['id'] for h in matches]} in {collect.HOSTS_FILE}; creating a "
                f"duplicate entry '{host_id}' will make future auto-resolution "
                "ambiguous. Use --host <matching id> to refresh that entry, or "
                "--force to create the duplicate anyway."
            )
    elif len(matches) == 1:
        host_id = matches[0]["id"]
        print(f"Fingerprint matches registry host '{host_id}' - refreshing entry.")
    elif len(matches) > 1:
        sys.exit(
            f"error: fingerprint matches multiple hosts: {[h['id'] for h in matches]}; "
            "pass --host=<id> to disambiguate."
        )
    else:
        if hostmatch.cpu_key_degenerate(cpu):
            # A degenerate key must never silently auto-register: it would
            # make the entry indistinguishable from other unknown-CPU
            # machines (and later merge into one of them).
            sys.exit(
                f"error: could not determine a reliable CPU model for this machine "
                f"(detected: {cpu!r}); a degenerate fingerprint would make this "
                "entry indistinguishable from other unknown-CPU machines. "
                "Pass --host=<id> explicitly to register anyway."
            )
        slug = hostmatch.derive_host_slug(cpu, gpu_ids)
        if any(h.get("id") == slug for h in hosts):
            # matches is empty by construction in this branch, so the
            # colliding entry CANNOT be a matching one: merging into it
            # would clobber another machine's record.
            sys.exit(
                f"error: the derived host id '{slug}' is already taken by a registry "
                f"entry whose fingerprint does not match this machine; refusing to "
                "merge into it. Re-run with --host=<different-id>."
            )
        if args.yes:
            host_id = slug
            print(f"No registry match; registering new host '{slug}'.")
        elif sys.stdin.isatty():
            ans = input(f"No registry match. Register new host '{slug}'? [y/N] ")
            if ans.strip().lower() not in ("y", "yes"):
                sys.exit("Aborted (no host registered).")
            host_id = slug
        else:
            sys.exit(
                f"error: this machine is not in {collect.HOSTS_FILE}.\n"
                f"Suggested id: {slug}\n"
                f"Re-run with --host={slug} (or --yes to accept the derived slug)."
            )

    existing = next((h for h in hosts if h["id"] == host_id), None)
    entry = collect.build_entry(host_id, tool_versions, existing=existing, detected=devices)
    if "ram_gib" not in entry:
        entry["ram_gib"] = collect.detect_ram_gib()

    doc["hosts"] = [h for h in hosts if h["id"] != host_id]
    doc["hosts"].append(entry)
    doc["hosts"].sort(key=lambda h: h["id"])
    collect.HOSTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    collect.write_atomic(collect.HOSTS_FILE, json.dumps(doc, indent=2) + "\n")
    print(f"Registered host '{host_id}' in {collect.HOSTS_FILE}")
    print(f"Next: python3 -m graphbench label --host={host_id}")
    return 0


if __name__ == "__main__":
    main()
