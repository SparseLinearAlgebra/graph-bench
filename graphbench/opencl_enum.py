"""Enumerate OpenCL platforms/devices AS SEEN BY SPLA'S EMBEDDED ICD LOADER.

spla statically links the Khronos ICD loader, which enumerates the vendor
ICD files in raw readdir() order (unsorted). That order can differ from
what clinfo (the system loader) reports, and can even change between
runs, so the platform indices in hosts.json - which come from clinfo -
can be stale. A stale mapping silently runs on the wrong device (or,
worse, on a CPU-only platform spla falls back to CPU-only mode with
`env: none` and no error).

This module determines the authoritative mapping by running a small
``opencl_enum`` tool built as part of spla (added by
patches/spla-opencl-enum.patch) that links spla's own ICD loader. The tool
drives ``spla::CLAccelerator::set_platform``/``set_device`` - the exact
calls the runtime makes - and reports each platform/device together with
the vendor code spla assigns (nvidia/amd/intel/img, or pocl_cpu for PoCL
CPU devices, spla >= b7d2159, gh-235). Because it reuses spla's own logic,
the result is authoritative: no graph file is needed, no algorithm runs,
and a single process launch suffices. (The previous approach ran the full
``bfs`` binary once per platform/device and parsed its ``env:`` line.)

The tool prints tab-separated lines, one per platform and per device:
  P\t<platform_index>\t<platform_name>
  D\t<platform_index>\t<device_index>\t<device_name>\t<vendor_code>

Used by:
  - graphbench opencl  (human-readable table / hosts.json audit / --fix repair)
  - graphbench bench        (runtime sanity check + in-memory auto-repair)
  - graphbench smoke        (bootstrap of missing mappings on first run)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from . import config, hostmatch

ENUM_TIMEOUT = 60  # seconds; a hung enumeration is a hard error

GPU_VENDORS = ("nvidia", "amd", "intel", "img")
POCL_VENDOR = "pocl_cpu"  # spla's vendor code for PoCL CPU devices


class OpenCLEnumError(Exception):
    pass


def find_spla_bin(repo_root: Path) -> Path:
    """Path to the spla bfs binary (honors BENCH_DRIVER_SPLA like the driver).

    Used as the "is spla built" gate: if bfs is present, spla can run, so the
    OpenCL mapping SHOULD be verified. A missing opencl_enum binary (e.g.
    Windows/MSVC, where the target is gated off) makes the runtime check skip
    with a note (the mapping is then unverified); a failed enumeration *run*
    (timeout, non-zero exit) is a hard error - never run spla on a device the
    check could not verify.
    """
    try:
        exec_dir = Path(os.environ["BENCH_DRIVER_SPLA"])
    except KeyError:
        exec_dir = repo_root / "deps" / "spla" / "build"
    bin_path = exec_dir / ("bfs" + config.EXECUTABLE_EXT)
    if not bin_path.exists():
        raise OpenCLEnumError(f"spla binary not found: {bin_path} (build spla first)")
    return bin_path


def find_enum_bin(repo_root: Path) -> Path:
    """Path to the opencl_enum binary (honors BENCH_DRIVER_SPLA like the driver).

    The device-enumeration tool built as part of spla (see
    patches/spla-opencl-enum.patch); it links spla's own ICD loader, so it
    reports the authoritative platform/device order.
    """
    try:
        exec_dir = Path(os.environ["BENCH_DRIVER_SPLA"])
    except KeyError:
        exec_dir = repo_root / "deps" / "spla" / "build"
    bin_path = exec_dir / ("opencl_enum" + config.EXECUTABLE_EXT)
    if not bin_path.exists():
        raise OpenCLEnumError(f"opencl_enum binary not found: {bin_path} (build spla first)")
    return bin_path


def _run_enum(repo_root: Path) -> str:
    """Run the opencl_enum tool once; return its stdout.

    Raises OpenCLEnumError if the binary is missing, times out, or exits
    non-zero. A successful run with no platforms yields empty stdout (parsed
    to an empty mapping by the caller) - that is a valid "no OpenCL" result,
    not an error.
    """
    bin_path = find_enum_bin(repo_root)
    try:
        proc = subprocess.run(
            [str(bin_path)],
            capture_output=True,
            text=True,
            timeout=ENUM_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        raise OpenCLEnumError(f"opencl_enum timed out after {ENUM_TIMEOUT}s") from None
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:200]
        raise OpenCLEnumError(f"opencl_enum exited with code {proc.returncode}: {detail}")
    return proc.stdout


def _parse_enum_output(text: str):
    """Parse opencl_enum's tab-separated output into the mapping structure.

    Lines are ``P\\t<pidx>\\t<platform_name>`` and
    ``D\\t<pidx>\\t<didx>\\t<device_name>\\t<vendor_code>``. Platforms are
    returned in the order the tool emitted them (spla's ICD-loader order),
    restricted to those with at least one device.
    """
    platforms: dict[int, dict] = {}
    order: list[int] = []
    for line in text.splitlines():
        parts = line.split("\t")
        if not parts or not parts[0]:
            continue
        if parts[0] == "P" and len(parts) >= 3:
            try:
                pidx = int(parts[1])
            except ValueError:
                # A malformed index (truncated output, future format drift)
                # is a hard error, not a silently-skipped line: the mapping
                # would be incomplete and every consumer would mis-resolve.
                raise OpenCLEnumError(f"malformed platform line: {line!r}") from None
            if pidx not in platforms:
                platforms[pidx] = {"platform": pidx, "name": parts[2], "devices": []}
                order.append(pidx)
        elif parts[0] == "D" and len(parts) >= 5:
            try:
                pidx = int(parts[1])
                didx = int(parts[2])
            except ValueError:
                raise OpenCLEnumError(f"malformed device line: {line!r}") from None
            plat = platforms.get(pidx)
            if plat is None:  # defensive: a D line with no preceding P line
                plat = {"platform": pidx, "name": "", "devices": []}
                platforms[pidx] = plat
                order.append(pidx)
            plat["devices"].append({"device": didx, "name": parts[3], "vendor": parts[4]})
    return [platforms[p] for p in order if platforms[p]["devices"]]


def enumerate(repo_root: Path):
    """Return [{platform, name, devices: [{device, name, vendor}]}] for every
    platform that has at least one device, as seen by spla's embedded ICD
    loader (the authoritative order). GPU devices carry vendor in
    {nvidia, amd, intel, img}; PoCL CPU devices carry vendor 'pocl_cpu'
    (spla >= b7d2159, gh-235)."""
    return _parse_enum_output(_run_enum(repo_root))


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
    # Vendor match is necessary but not sufficient: on a same-vendor multi-GPU
    # host a stale or swapped index resolves to the OTHER card, which shares
    # the vendor. Require an identity-grade name match too (mirrors
    # match_device) so a same-vendor swap is caught instead of silently
    # benchmarking the wrong GPU. Skipped when the entry has no name to check.
    name = device_entry.get("name", "")
    if name and not hostmatch._identity_match(name, actual["name"]):
        return (
            f"opencl platform {oc['platform']}/device {oc['device']} resolves "
            f"to '{actual['name']}' but the registry entry is '{name}' "
            f"(same-vendor index swap?)"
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


def sync_opencl(mapping, devices, *, add_missing=True, repair=True):
    """Add missing and/or repair stale opencl mappings for the given device
    entries, resolved by identity via match_device.

    Mutates the device entries in place. Returns ``(added, repaired,
    unresolved)`` device-id lists:
      - ``added``: devices that had no mapping and were assigned one;
      - ``repaired``: devices whose stored mapping was stale and corrected;
      - ``unresolved``: devices that already carry a mapping which
        match_device cannot re-resolve unambiguously - left untouched
        (never guess; a wrong guess silently runs on the wrong device).

    ``host-cpu`` (the native CPU, not an OpenCL target) is never touched.
    ``add_missing=False`` skips devices without a mapping (the runtime check
    uses this so it never newly enables a spla cell mid-run); ``repair=False``
    skips devices that already have a mapping (the bootstrap uses this so it
    only fills gaps and never disturbs a curated index).

    Unlike :func:`populate_opencl` (bootstrap-only, host-shaped), this is the
    general workhorse shared by the runtime auto-repair and ``opencl --fix``.
    """
    added, repaired, unresolved = [], [], []
    for dev in devices:
        if dev.get("id") == "host-cpu":
            continue
        m = match_device(mapping, dev)
        if m is None:
            if "opencl" in dev:
                unresolved.append(dev["id"])
            continue
        if "opencl" in dev:
            if repair and dev["opencl"] != m:
                dev["opencl"] = m
                repaired.append(dev["id"])
        elif add_missing:
            dev["opencl"] = m
            added.append(dev["id"])
    return added, repaired, unresolved


def format_table(mapping) -> str:
    lines = []
    for p in mapping:
        lines.append(f"  platform {p['platform']}: {p['name']}")
        for d in p["devices"]:
            kind = "cpu" if d["vendor"] == POCL_VENDOR else "gpu"
            lines.append(f"    device {d['device']}: [{kind}] {d['name']} (vendor: {d['vendor']})")
    return "\n".join(lines)
