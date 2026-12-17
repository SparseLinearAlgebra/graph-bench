"""Hardware survey for this machine (read-only).

Prints the detected host entry (JSON on stdout): OS, CPU, RAM, and the
OpenCL devices as seen by the spla binary when it is built (clinfo
fallback otherwise). Unlike ``collect``, it never writes to the registry;
it also reports whether the machine matches a registered host and, if not,
suggests a hardware-slug id (see ``graphbench register``).

Usage:
  python3 -m graphbench detect
"""

import argparse
import json
import sys

from . import collect, hostmatch


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench detect", description=__doc__)
    parser.parse_args(argv)

    cpu = collect.detect_cpu()
    devices = collect.detect_opencl()
    gpu_names = [d["name"] for d in devices if d.get("type") == "gpu"]
    gpu_ids = [d["id"] for d in devices if d.get("type") == "gpu"]

    doc = collect.load_hosts_doc()
    matches = hostmatch.match_hosts(doc["hosts"], cpu, gpu_names)
    if len(matches) == 1:
        host_id = matches[0]["id"]
        note = f"matches registry host '{host_id}'"
    else:
        host_id = hostmatch.derive_host_slug(cpu, gpu_ids)
        note = "no registry match; suggested id"

    entry = collect.build_entry(host_id, {}, existing=None, detected=devices)
    entry["ram_gib"] = collect.detect_ram_gib()
    print(json.dumps(entry, indent=2))

    print(f"\nHost id: {host_id} ({note})", file=sys.stderr)
    if len(matches) > 1:
        print(
            f"note: fingerprint is ambiguous: {[h['id'] for h in matches]}; "
            "pass --host=<id> explicitly",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    main()
