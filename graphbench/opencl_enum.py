"""Enumerate OpenCL platforms/devices AS SEEN BY THE SPLA BINARY.

spla statically links the Khronos ICD loader, which enumerates the vendor
ICD files in raw readdir() order (unsorted). That order can differ from
what clinfo (the system loader) reports, and can even change between
runs, so the platform indices in hosts.json - which come from clinfo -
can be stale. A stale mapping silently runs on the wrong device (or,
worse, on a CPU-only platform spla falls back to CPU-only mode with
`env: none` and no error).

This module determines the authoritative mapping by running the actual
spla `bfs` binary and parsing the `env:` line it prints. That is exactly
what spla sees and uses - no dlopen/ctypes fragility.

How it works
------------
On startup `spla::Library::get()` initializes the OpenCL accelerator with
platform/device taken from the SPLA_OPENCL_PLATFORM / SPLA_OPENCL_DEVICE
environment variables (default 0/0). spla's set_device prefers GPU-type
devices and falls back to CPU devices (e.g. PoCL) when the platform has
no GPU (spla >= b7d2159, gh-235); if the platform has no device at all,
initialization fails and the library falls back to CPU-only, printing
`env: none`.

So probing platform p with SPLA_OPENCL_PLATFORM=p yields:
  env: none                                      -> p has no device
  env: OpenCL Acc <P> device: <D> vendor:<v> ... -> p has a device;
      v in {nvidia, amd, intel, img} -> GPU, v == pocl_cpu -> PoCL CPU

Device index d > 0 on a working platform is probed with --device=d; if
the resulting env line is unchanged (stale), device d does not exist.

Probes run with --run-cpu=false --run-gpu=false on a tiny graph, so they
never execute an algorithm and finish in well under a second.

Used by:
  - graphbench opencl  (human-readable table / hosts.json audit)
  - graphbench bench        (runtime sanity check before spla runs)
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from . import config, hostmatch

MAX_PLATFORMS = 8
MAX_DEVICES = 4
PROBE_TIMEOUT = 60  # seconds; a hung probe counts as "no device"

GPU_VENDORS = ("nvidia", "amd", "intel", "img")
POCL_VENDOR = "pocl_cpu"  # spla's vendor code for PoCL CPU devices

ENV_RE = re.compile(
    r"^env: OpenCL Acc (?P<platform>.+) device: (?P<device>.+) "
    r"vendor:(?P<vendor>\S+) mcu:\d+ wave:\d+ mwgs:\d+\s*$"
)


class OpenCLEnumError(Exception):
    pass


def find_spla_bin(repo_root: Path) -> Path:
    """Path to the spla bfs binary (honors BENCH_DRIVER_SPLA like the driver)."""
    try:
        exec_dir = Path(os.environ["BENCH_DRIVER_SPLA"])
    except KeyError:
        exec_dir = repo_root / "deps" / "spla" / "build"
    bin_path = exec_dir / ("bfs" + config.EXECUTABLE_EXT)
    if not bin_path.exists():
        raise OpenCLEnumError(f"spla binary not found: {bin_path} (build spla first)")
    return bin_path


def _probe(repo_root: Path, platform: int, device: int) -> str | None:
    """Run one probe; return the raw `env:` line, or None on failure/timeout."""
    bin_path = find_spla_bin(repo_root)
    graph = config.DATASET / "synth1k.mtx"
    if not graph.exists():
        # The probe needs a tiny graph to load. A fresh clone has none, so
        # generate the synthetic one on demand (idempotent, no dataset.json
        # mutation) instead of failing - otherwise enumeration silently falls
        # back to clinfo's unreliable platform ordering on first run.
        from . import gen_smoke_graphs

        try:
            gen_smoke_graphs.ensure_probe_graph("synth1k")
        except OSError as e:
            # e.g. a read-only dataset/ dir: surface as the uniform probe error
            # (a clear hard-exit message) rather than a raw traceback.
            raise OpenCLEnumError(f"cannot generate probe graph {graph}: {e}") from e
    env = dict(os.environ)
    env["SPLA_OPENCL_PLATFORM"] = str(platform)
    env["SPLA_OPENCL_DEVICE"] = "0"
    try:
        proc = subprocess.run(
            [
                str(bin_path),
                f"--mtxpath={graph}",
                f"--platform={platform}",
                f"--device={device}",
                "--niters=1",
                "--run-cpu=false",
                "--run-gpu=false",
            ],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    for line in (proc.stdout + proc.stderr).splitlines():
        if line.startswith("env: "):
            return line
    return None


def _parse_env(line: str | None):
    """Parse an env line; return (platform_name, device_name, vendor) or None."""
    if line is None or line == "env: none":
        return None
    m = ENV_RE.match(line)
    if not m:
        return None
    return m.group("platform"), m.group("device"), m.group("vendor")


def enumerate(repo_root: Path):
    """Return [{platform, name, devices: [{device, name, vendor}]}] for every
    platform that has at least one device, as seen by the spla binary.
    GPU devices carry vendor in {nvidia, amd, intel, img}; PoCL CPU
    devices carry vendor 'pocl_cpu' (spla >= b7d2159, gh-235)."""
    mapping = []
    for p in range(MAX_PLATFORMS):
        line0 = _probe(repo_root, p, 0)
        parsed = _parse_env(line0)
        if parsed is None:
            continue
        platform_name, dev0_name, vendor = parsed
        devices = [{"device": 0, "name": dev0_name, "vendor": vendor}]
        prev_line = line0
        for d in range(1, MAX_DEVICES):
            line = _probe(repo_root, p, d)
            parsed_d = _parse_env(line)
            # stale env line (== device 0) or probe failure -> no such device
            if parsed_d is None or line == prev_line:
                break
            devices.append({"device": d, "name": parsed_d[1], "vendor": parsed_d[2]})
            prev_line = line
        mapping.append({"platform": p, "name": platform_name, "devices": devices})
    return mapping


def lookup(mapping, platform: int, device: int):
    """Return the device dict at (platform, device) or None if not found."""
    for p in mapping:
        if p["platform"] != platform:
            continue
        for d in p["devices"]:
            if d["device"] == device:
                return d
    return None


def verify_device(mapping, device_entry) -> str | None:
    """Check that the (platform, device) in a hosts.json device entry resolves
    to a device with a matching vendor, as seen by the spla binary.

    GPU entries (vendor nvidia/amd/intel/img) must resolve to the same GPU
    vendor; cpu entries must resolve to a 'pocl_cpu' device. Returns None if
    OK, else an error message. Entries without an `opencl` key are not
    OpenCL targets and are skipped.
    """
    oc = device_entry.get("opencl")
    if oc is None:
        return None
    actual = lookup(mapping, oc["platform"], oc["device"])
    if actual is None:
        seen = (
            ", ".join(
                f"platform {p['platform']}: " + ", ".join(d["name"] for d in p["devices"])
                for p in mapping
            )
            or "none"
        )
        return (
            f"opencl platform {oc['platform']}/device {oc['device']} has no "
            f"device (spla sees: {seen})"
        )
    expected_vendor = device_entry.get("vendor")
    if device_entry.get("type") == "cpu":
        if actual["vendor"] != POCL_VENDOR:
            return (
                f"opencl platform {oc['platform']}/device {oc['device']} "
                f"resolves to vendor '{actual['vendor']}' ({actual['name']}), "
                f"expected a PoCL CPU device"
            )
        return None
    if expected_vendor in GPU_VENDORS and actual["vendor"] != expected_vendor:
        return (
            f"opencl platform {oc['platform']}/device {oc['device']} resolves "
            f"to vendor '{actual['vendor']}' ({actual['name']}), expected "
            f"'{expected_vendor}'"
        )
    return None


def match_device(mapping, device_entry):
    """Find the (platform, device) in the enumerated mapping that corresponds
    to a hosts.json device entry, or None.

    GPU entries match by vendor (nvidia/amd/intel/img); CPU entries match
    the 'pocl_cpu' vendor (PoCL). When several enumerated devices share the
    vendor, the device name disambiguates (hostmatch._identity_match -
    identity-grade, so different models sharing brand tokens do not
    collide); an ambiguous or absent match returns None - the entry is left
    unmapped rather than guessed (a wrong guess silently runs on the wrong
    device). A lone candidate is name-checked too, for named GPU entries:
    with two same-vendor GPUs in the registry but only one visible to spla
    (driver issue, probe timeout), the invisible device must not inherit
    the visible one's index. CPU entries keep the shortcut (the PoCL
    registry name never identity-matches the enumerated CPU name).
    """
    if device_entry.get("type") == "cpu":
        wanted = POCL_VENDOR
    else:
        wanted = device_entry.get("vendor")
    if wanted not in GPU_VENDORS and wanted != POCL_VENDOR:
        return None
    candidates = [
        (p["platform"], d["device"], d["name"])
        for p in mapping
        for d in p["devices"]
        if d["vendor"] == wanted
    ]
    if not candidates:
        return None
    name = device_entry.get("name", "")
    if len(candidates) == 1:
        p, d, n = candidates[0]
        # A lone candidate is trusted only when the entry has no name to
        # contradict it (see docstring). GPU-only: PoCL CPU entries keep
        # the shortcut.
        if device_entry.get("type") != "cpu" and name and not hostmatch._identity_match(name, n):
            return None
        return {"platform": p, "device": d}
    named = [(p, d) for p, d, n in candidates if hostmatch._identity_match(name, n)]
    if len(named) == 1:
        return {"platform": named[0][0], "device": named[0][1]}
    return None


def populate_opencl(mapping, host):
    """Fill in missing opencl mappings for the host's OpenCL-target devices
    (every device except host-cpu) from the enumerated mapping.

    Mutates the host entry in place. Returns the list of populated device
    ids (empty when nothing was missing or matchable).
    """
    populated = []
    for dev in host.get("devices", []):
        if dev.get("id") == "host-cpu" or "opencl" in dev:
            continue
        m = match_device(mapping, dev)
        if m is None:
            print(
                f"  opencl bootstrap: no unambiguous match for device "
                f"'{dev.get('id')}' ({dev.get('name')}); leaving unmapped"
            )
            continue
        dev["opencl"] = m
        populated.append(dev["id"])
    return populated


def format_table(mapping) -> str:
    lines = []
    for p in mapping:
        lines.append(f"  platform {p['platform']}: {p['name']}")
        for d in p["devices"]:
            kind = "cpu" if d["vendor"] == POCL_VENDOR else "gpu"
            lines.append(f"    device {d['device']}: [{kind}] {d['name']} (vendor: {d['vendor']})")
    return "\n".join(lines)
