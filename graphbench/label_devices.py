#!/usr/bin/env python3
"""
Set or update display labels for devices in results/hosts.json.

The `label` field is the human-readable name shown by the dashboard and the
static figures. It is display-only: scripts key off the device `id`, so
changing a label never affects benchmark records or the reproducibility of the
pipeline. Labels are set once per device and persist in the registry.

This is the human-in-the-loop companion to graphbench collect (which detects
hardware and assigns deterministic ids). It does not need the hardware: it
operates purely on the registry file, so you can label any host's devices from
any machine.

Usage:
  python3 -m graphbench label --host=ryzen-v100            # interactive
  python3 -m graphbench label --all --yes                  # fill defaults
  python3 -m graphbench label --host=ryzen-v100 --label v100="NVIDIA V100"
  python3 -m graphbench label --host=ryzen-v100 --force    # re-label all
"""

import argparse
import json
import re
import sys

from . import collect, config

HOSTS_FILE = config.ROOT / "results" / "hosts.json"


def derive_label(name, dev_id=None):
    """Best-effort display label from the device (a default the user can
    override). CPU devices get a fixed short form; GPUs keep the vendor name
    with trademark markers stripped."""
    if dev_id == "pocl-cpu":
        return "PoCL CPU"
    if dev_id == "host-cpu":
        return "Host CPU"
    return re.sub(r"\((R|TM)\)", "", name).strip()


def load_hosts_doc():
    if not HOSTS_FILE.exists():
        sys.exit(f"Registry not found: {HOSTS_FILE} (run graphbench collect first)")
    return json.loads(HOSTS_FILE.read_text())


def prompt_label(dev, current):
    default = current or derive_label(dev["name"], dev["id"])
    try:
        val = input(f"  [{dev['id']}] {dev['name']}\n      label [{default}]: ").strip()
    except EOFError:
        return default
    return val or default


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="graphbench label",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--host", help="Host id from results/hosts.json")
    ap.add_argument("--all", action="store_true", help="Label every host in the registry")
    ap.add_argument(
        "--label",
        action="append",
        default=[],
        metavar="ID=TEXT",
        help="Set a device label non-interactively (repeatable)",
    )
    ap.add_argument(
        "--force", action="store_true", help="Re-prompt devices that already have a label"
    )
    ap.add_argument("--yes", action="store_true", help="Accept derived defaults without prompting")
    args = ap.parse_args(argv)

    labels = {}
    for kv in args.label:
        if "=" not in kv:
            sys.exit(f"--label expects ID=TEXT, got '{kv}'")
        k, v = kv.split("=", 1)
        labels[k.strip()] = v.strip()

    doc = load_hosts_doc()
    hosts = doc["hosts"]
    if args.all:
        targets = hosts
    elif args.host:
        targets = [h for h in hosts if h["id"] == args.host]
        if not targets:
            sys.exit(f"Host '{args.host}' not found. Available: {[h['id'] for h in hosts]}")
    else:
        sys.exit("Specify --host=<id> or --all.")

    known = {d["id"] for h in targets for d in h["devices"]}
    unknown = set(labels) - known
    if unknown:
        sys.exit(f"Unknown device id(s) {sorted(unknown)}. Available: {sorted(known)}")

    before = json.dumps(doc, indent=2) + "\n"
    interactive = sys.stdin.isatty() and not args.yes
    for h in targets:
        print(f"host: {h['id']}")
        for d in h["devices"]:
            if d["id"] in labels:
                new = labels[d["id"]]
                if new == d.get("label"):
                    print(f"  [{d['id']}] unchanged {new!r}")
                    continue
                d["label"] = new
                print(f"  [{d['id']}] set {new!r}")
                continue
            current = d.get("label")
            if current and not args.force:
                print(f"  [{d['id']}] kept {current!r}")
                continue
            if interactive:
                new = prompt_label(d, current)
            else:
                new = current or derive_label(d["name"], d["id"])
            if new == current:
                print(f"  [{d['id']}] unchanged {new!r}")
                continue
            d["label"] = new
            verb = "updated" if current else "set"
            print(f"  [{d['id']}] {verb} {new!r}")

    after = json.dumps(doc, indent=2) + "\n"
    if after == before:
        # Nothing changed: don't rewrite the registry (a needless rewrite
        # bumps the mtime and would dirty a clean checkout).
        print(f"\n{HOSTS_FILE} unchanged (no labels changed)")
    else:
        collect.write_atomic(HOSTS_FILE, after)
        print(f"\nUpdated {HOSTS_FILE}")


if __name__ == "__main__":
    main()
