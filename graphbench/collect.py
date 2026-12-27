#!/usr/bin/env python3
"""
Host survey for the results registry.

Detects hostname, OS, CPU, OpenCL platforms/devices and tool versions, then
prints a hosts.json entry (stdout) or merges it into results/hosts.json (--merge).

Usage:
  python3 -m graphbench collect                # print entry for this host
  python3 -m graphbench collect --merge        # merge entry into results/hosts.json
  python3 -m graphbench collect --host=ryzen-v100 --tool-version spla=816e64fa

Device ids are deterministic (alias table + slug fallback); the host id is the
--host value (default: this machine's hostname). After collecting, set display
labels for the dashboard/figures:
  python3 -m graphbench label --host=<id>
"""

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import cast

from . import config
from .types import ClinfoRow, Device, Host, HostsDoc

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
TOOLS = ("spla", "gunrock", "lagraph")


def run_cmd(
    cmd: list[str], *, raise_on_error: bool = True, merge_stderr: bool = False
) -> str | None:
    """Run a command, returning decoded stdout, or None if it cannot run.

    With raise_on_error=True (default) a non-zero exit counts as failure.
    Pass raise_on_error=False for "list" commands (clinfo, rocminfo) that can
    partially succeed -- e.g. one broken ICD among several -- and still print
    the healthy devices before exiting non-zero. Pass merge_stderr=True to fold
    stderr into the captured output: clinfo, when an ICD is broken, can emit
    its platform list (or an error) to stderr rather than stdout.
    """
    err = subprocess.STDOUT if merge_stderr else subprocess.DEVNULL
    try:
        if raise_on_error:
            out = subprocess.check_output(cmd, stderr=err)
        else:
            out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err).stdout
        return out.decode("utf-8", "replace")
    except Exception:
        return None


def detect_os() -> str:
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    except Exception:
        pass
    return platform.platform()


def _cpuinfo_lines(path: str = "/proc/cpuinfo") -> list[str]:
    """Lines of /proc/cpuinfo, or [] when unreadable."""
    try:
        return Path(path).read_text().splitlines()
    except Exception:
        return []


def _arm_cpu_name(lines: list[str]) -> str | None:
    """Stable, descriptive CPU name for ARM cores from /proc/cpuinfo lines.

    ARM cpuinfo has no 'model name' line; assemble one from the board
    'Hardware' line (when present) and the core's implementer/part ids,
    prefixed with the machine architecture, e.g.
    'aarch64 (Hardware: nvidia, implementer 0x41, part 0xd0c)' or
    'aarch64 (implementer 0x41, part 0xd82)'. None when nothing usable is
    found (the caller falls back to platform.processor()).
    """
    fields = {}
    for line in lines:
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip().lower()] = value.strip()
    bits = []
    if fields.get("hardware"):
        bits.append(f"Hardware: {fields['hardware']}")
    if fields.get("cpu implementer") and fields.get("cpu part"):
        bits.append(f"implementer {fields['cpu implementer']}, part {fields['cpu part']}")
    if not bits:
        return None
    return f"{platform.machine()} ({', '.join(bits)})"


def _darwin_cpu_name() -> str | None:
    """CPU model string on macOS, or None off-Darwin / when undetectable.

    macOS has no lscpu or /proc/cpuinfo, and platform.processor() is just
    'arm' on Apple Silicon - which would coarsen every M-series Mac to the
    same fingerprint. Probe sysctl's brand string ('Apple M1 Pro'), then
    the hardware model ('MacBookPro18,3').
    """
    if platform.system() != "Darwin":
        return None
    brand = run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    if brand and brand.strip():
        return brand.strip()
    model = run_cmd(["sysctl", "-n", "hw.model"])
    if model and model.strip():
        return model.strip()
    return None


def detect_cpu() -> str:
    """CPU model string for the registry.

    Darwin: sysctl's machdep.cpu.brand_string, then hw.model (see
    _darwin_cpu_name). x86: lscpu's 'Model name', then /proc/cpuinfo's
    'model name' (behavior unchanged). ARM: neither source has a model
    name, so assemble a stable name from /proc/cpuinfo's ARM fields
    (_arm_cpu_name). Last resort: platform.processor(), widened with
    platform.machine() when the former is empty or 'unknown'.
    """
    darwin = _darwin_cpu_name()
    if darwin:
        return darwin
    out = run_cmd(["lscpu"])
    if out:
        for line in out.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    lines = _cpuinfo_lines()
    for line in lines:
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    arm = _arm_cpu_name(lines)
    if arm:
        return arm
    proc = (platform.processor() or "").strip()
    if not proc or proc == "unknown":
        machine = (platform.machine() or "").strip()
        if machine and machine != "unknown":
            return machine
    return proc or "unknown"


def detect_ram_gib(meminfo_path: str = "/proc/meminfo") -> int | None:
    """Total system RAM in GiB (rounded), or None when undetectable.

    /proc/meminfo's MemTotal on Linux; platform fallbacks elsewhere (macOS
    hw.memsize, Windows ullTotalPhys) so a new host registers with a number
    instead of a null ram_gib.
    """
    try:
        for line in Path(meminfo_path).read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024 / 1024)
    except Exception:
        pass
    from . import download  # lazy: sibling pipeline module, needed only for the fallbacks

    system = platform.system()
    if system == "Darwin":
        nbytes = download._ram_bytes_macos()
    elif system == "Windows":
        nbytes = download._ram_bytes_windows("ullTotalPhys")
    else:
        return None
    return round(nbytes / 1024**3) if nbytes is not None else None


# Vendor toolchains that ship their own clinfo and shadow the distro one when
# prepended to PATH (the self-hosted workflow does this for nvcc/hipcc).
_VENDOR_CLINFO_MARKERS = ("/opt/rocm/", "/usr/local/cuda/")
_DISTRO_CLINFO_PATHS = ("/usr/bin/clinfo", "/usr/local/bin/clinfo")


def clinfo_bin() -> str:
    """Resolve the clinfo binary, preferring the distro one over a vendor one.

    ROCm/CUDA ship a clinfo that emits a non-standard, label-less full dump
    (no "Platform #N:" lines) instead of the -l list. When such a vendor
    clinfo shadows the distro one on PATH, prefer the distro clinfo so the
    -l list format is stable. Falls back to the PATH clinfo when no distro
    clinfo is present.
    """
    path_clinfo = shutil.which("clinfo")
    if path_clinfo and not any(m in path_clinfo for m in _VENDOR_CLINFO_MARKERS):
        return path_clinfo
    for p in _DISTRO_CLINFO_PATHS:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return path_clinfo or "clinfo"


def detect_opencl_clinfo() -> list[ClinfoRow]:
    """Parse `clinfo -l` into [{platform, device, name, type}].

    NOTE: clinfo's platform order comes from the system ICD loader and can
    differ from what spla's bundled loader sees. Use only for discovering
    CPU-only devices (which no tool can target) and as a fallback when the
    spla binary is not built.
    """
    # clinfo exits non-zero when ANY platform's ICD fails to load (e.g. a
    # broken NVIDIA driver) even though it still lists the healthy platforms;
    # tolerate that. With a broken ICD it can also emit the list to stderr, so
    # merge stderr into the captured output (the parser ignores non-matching
    # lines, so driver noise is harmless).
    out = run_cmd([clinfo_bin(), "-l"], raise_on_error=False, merge_stderr=True)
    if not out:
        return []
    devices: list[ClinfoRow] = []
    plat = None
    for line in out.splitlines():
        m = re.match(r"\s*Platform #(\d+):\s*(.+)", line)
        if m:
            plat = (int(m.group(1)), m.group(2).strip())
            continue
        m = re.match(r"\s*`--\s*Device #(\d+):\s*(.+)", line)
        if m and plat is not None:
            name = m.group(2).strip()
            is_cpu = ("Portable Computing Language" in plat[1]) or re.search(r"\bcpu\b", name, re.I)
            devices.append(
                {
                    "platform": plat[0],
                    "device": int(m.group(1)),
                    "name": name,
                    "type": "cpu" if is_cpu else "gpu",
                }
            )
    return devices


def detect_opencl() -> list[Device]:
    """Detect OpenCL devices for the registry.

    GPU devices and PoCL CPU devices: authoritative platform/device mapping
    from the spla binary probe (opencl_enum.enumerate) - clinfo's order is
    not reliable for spla. Since spla >= b7d2159 (gh-235) set_device falls
    back to CPU devices on GPU-less platforms, the probe also sees PoCL CPU
    devices (vendor 'pocl_cpu'); their registry vendor is derived from the
    device name (the host CPU's vendor). clinfo CPU devices are added only
    when the probe did not see them (e.g. spla binary not built yet -
    indices then unverified, run graphbench opencl after building
    spla).
    """
    clinfo_devices = detect_opencl_clinfo()
    try:
        from . import opencl_enum

        spla_mapping = opencl_enum.enumerate(config.ROOT)
    except opencl_enum.OpenCLEnumError:
        spla_mapping = None

    if spla_mapping is None:
        return [
            {
                "id": derive_id(d["name"]),
                "vendor": vendor_of(d["name"], d["type"]),
                "type": d["type"],
                "name": d["name"],
                "opencl": {"platform": d["platform"], "device": d["device"]},
                **device_attrs(d["name"], d["type"]),
                **gpu_spec_attrs(d["name"], d["type"]),
            }
            for d in clinfo_devices
        ]

    devices: list[Device] = []
    probed_cpu_names = []
    for p in spla_mapping:
        for d in p["devices"]:
            is_pocl_cpu = d["vendor"] == opencl_enum.POCL_VENDOR
            dev_type = "cpu" if is_pocl_cpu else "gpu"
            devices.append(
                {
                    "id": derive_id(d["name"], is_pocl_cpu=is_pocl_cpu),
                    "vendor": vendor_of(d["name"], dev_type) if is_pocl_cpu else d["vendor"],
                    "type": dev_type,
                    "name": d["name"],
                    "opencl": {"platform": p["platform"], "device": d["device"]},
                    **device_attrs(d["name"], dev_type),
                    **gpu_spec_attrs(d["name"], dev_type),
                }
            )
            if is_pocl_cpu:
                probed_cpu_names.append(d["name"])
    for d in clinfo_devices:
        if d["type"] == "cpu" and not any(_names_match(n, d["name"]) for n in probed_cpu_names):
            devices.append(
                {
                    "id": derive_id(d["name"]),
                    "vendor": vendor_of(d["name"], d["type"]),
                    "type": "cpu",
                    "name": d["name"],
                }
            )
    return devices


def detect_tool_version(tool: str) -> str | None:
    dep = config.DEPS / tool
    if (dep / ".git").exists():
        out = run_cmd(["git", "-C", str(dep), "describe", "--tags", "--always"])
        if out:
            return out.strip()
    return None


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s or "device"


# Known devices -> short, stable ids. Patterns are regexes searched in the
# lowercased, trademark-stripped device name (so "Intel(R) Iris(R) Xe
# Graphics" matches "iris\s+xe" while "Intel Iris Plus Graphics" does not,
# and "V100S" does not match "v100"); the first match wins, so put more
# specific patterns first. Reproduces the curated registry ids so re-runs
# and new contributors get the same id without hand-editing; extend it when
# adding a new GPU. Unknown devices fall back to slug(name).
DEVICE_ALIAS = (
    (r"gfx90c", "vega8"),
    (r"v100(?![a-z0-9])", "v100"),
    (r"iris\s+xe", "irisxe"),
    (r"6750\s+xt", "rx6750xt"),
    (r"gt\s+1030", "gt1030"),
    (r"powervr", "powervr"),
)
POCL_CPU_ID = "pocl-cpu"

# Curated per-GPU specs (cores / memory_gb / form_factor), keyed by lowercase
# device-name substring (first match wins, like DEVICE_ALIAS; put more
# specific keys first). Lives in metafiles/gpu_specs.json;
# a missing or malformed table degrades to "no specs", never a crash.
GPU_SPECS_FILE = config.METAFILES / "gpu_specs.json"
SPEC_FIELDS = ("cores", "memory_gb", "form_factor")


def derive_id(name: str, is_pocl_cpu: bool = False) -> str:
    """Deterministic device id: canonical PoCL id, alias-table match, or slug."""
    if is_pocl_cpu:
        return POCL_CPU_ID
    nl = re.sub(r"\((r|tm)\)", "", name.lower())
    for pattern, dev_id in DEVICE_ALIAS:
        if re.search(pattern, nl):
            return dev_id
    return slug(name)


def vendor_of(name: str, dev_type: str) -> str:
    nl = name.lower()
    # Product-family names carry no brand word: clinfo reports
    # "Tesla V100-SXM2-32GB" / "GeForce RTX 4090", not "NVIDIA ...".
    if "nvidia" in nl or any(m in nl for m in ("tesla", "geforce", "rtx", "gtx", "quadro")):
        return "nvidia"
    # Bare AMD GPU targets ("gfx90c:xnack+") likewise lack "amd"/"radeon".
    if "amd" in nl or "radeon" in nl or "radv" in nl or re.match(r"gfx[0-9a-f]+", nl):
        return "amd"
    if "intel" in nl:
        return "intel"
    if "powervr" in nl or "imagin" in nl:
        return "img"
    return "unknown"


# Name markers for GPU form factor / mobile detection (heuristic only;
# curated values in hosts.json always win on merge).
INTEGRATED_MARKERS = (
    "igpu",
    "integrated",
    "iris",
    "uhd graphics",
    "hd graphics",
    "powervr",
    "adreno",
    "mali",
    "apple m",
    "apple a",
    # SoC / embedded: the GPU is part of a system-on-chip (known SoCs also
    # carry form_factor in the spec table; this catches unknown ones by name)
    "gb10",
    "spark",
    "jetson",
    "orin",
    "xavier",
    "tegra",
    "dgx",
)
DISCRETE_MARKERS = (
    "geforce",
    "radeon rx",
    "radeon pro",
    "radeon hd",
    "firepro",
    "tesla",
    "quadro",
    "rtx",
    "gtx",
    "gt ",
)
MOBILE_MARKERS = ("laptop", "mobile", "max-q", "max q")


def load_gpu_specs(path: Path | None = None) -> dict:
    """Load the GPU spec table (metafiles/gpu_specs.json): a mapping of
    lowercase device-name substrings to spec dicts (cores / memory_gb /
    form_factor, plus free-form notes). Returns {} when the file is missing
    or malformed - a broken table must never break detection."""
    if path is None:
        path = GPU_SPECS_FILE
    try:
        table = json.loads(Path(path).read_text())
    except Exception:
        print(
            f"warning: GPU spec table {path} missing or unreadable; continuing without it",
            file=sys.stderr,
        )
        return {}
    if not isinstance(table, dict):
        print(
            f"warning: GPU spec table {path} is not a JSON object; continuing without it",
            file=sys.stderr,
        )
        return {}
    return table


def gpu_spec_attrs(name: str, dev_type: str, path: Path | None = None) -> dict:
    """Spec-table attributes (cores / memory_gb / form_factor) for a GPU name:
    the first table key that appears in the lowercased name, or {} for CPUs
    and unknown names. The table is curated data: it overrides the
    name-marker heuristics (device_attrs) but never curated values in
    hosts.json (build_entry keeps those on merge)."""
    if dev_type != "gpu":
        return {}
    nl = name.lower()
    for key, spec in load_gpu_specs(path).items():
        if key in nl and isinstance(spec, dict):
            return {k: v for k, v in spec.items() if k in SPEC_FIELDS}
    return {}


def device_attrs(name: str, dev_type: str) -> Device:
    """Derive form_factor / mobile for a GPU from its name; {} for CPUs.

    - form_factor: "integrated" | "discrete" (omitted when unrecognized)
    - mobile: bool, only for discrete GPUs (GTX 980M, RTX 4070 Laptop GPU,
      MX550, ... vs the desktop full version)
    """
    if dev_type != "gpu":
        return {}
    nl = name.lower()
    # AMD APUs name their iGPU "Radeon 680M" (no "RX") -> integrated
    if re.search(r"\bradeon\s+\d+m\b", nl) or any(m in nl for m in INTEGRATED_MARKERS):
        return {"form_factor": "integrated"}
    if any(m in nl for m in DISCRETE_MARKERS):
        mobile = bool(re.search(r"\bmx\d+\b|\b\d+m\b", nl) or any(m in nl for m in MOBILE_MARKERS))
        return {"form_factor": "discrete", "mobile": mobile}
    return {}


def _names_match(a: str, b: str) -> bool:
    """Fuzzy device-name match: substring, or >=2 significant shared tokens
    (equality or prefix), e.g. 'NVIDIA Tesla V100' ~ 'Tesla V100-SXM2-32GB'."""
    a, b = a.lower(), b.lower()
    if a in b or b in a:
        return True
    ta = set(re.split(r"[\s\-()]+", a))
    tb = set(re.split(r"[\s\-()]+", b))
    common = 0
    for x in ta:
        for y in tb:
            if len(x) >= 3 and len(y) >= 3 and (x == y or x.startswith(y) or y.startswith(x)):
                common += 1
                break
    return common >= 2


def build_entry(
    host_id: str,
    tool_versions: dict[str, str],
    existing: Host | None = None,
    detected: list[Device] | None = None,
) -> Host:
    if detected is None:
        detected = detect_opencl()

    if existing is not None:
        # Lazy import: hostmatch imports collect at module level, so a
        # module-level import here would be circular.
        from . import hostmatch

        # Idempotent merge: keep curated device ids AND names, refresh the
        # opencl mapping (it can drift - the spla probe is authoritative),
        # add newly detected devices with slug ids, keep curated devices the
        # probe does not see (e.g. GPUs invisible to spla's ICD loader).
        # GPU devices match by identity-grade name (hostmatch._identity_match,
        # not the fuzzier collect._names_match) so a same-vendor sibling model
        # (e.g. RX 580 vs RX 6750 XT) cannot absorb another entry's opencl index.
        devices = [cast(Device, dict(d)) for d in existing.get("devices", [])]
        for d in detected:
            match = None
            if d.get("type") == "cpu" and "opencl" in d:
                # PoCL CPU device (spla >= b7d2159): match the curated
                # non-native cpu entry, whether or not it already carries an
                # opencl mapping (keeps re-runs idempotent).
                match = next(
                    (m for m in devices if m.get("id") != "host-cpu" and m.get("type") == "cpu"),
                    None,
                )
            elif "opencl" in d:
                match = next(
                    (
                        m
                        for m in devices
                        if m.get("type") == "gpu"
                        and hostmatch._identity_match(m.get("name", ""), d["name"])
                    ),
                    None,
                )
                if match is None:
                    match = next((m for m in devices if m.get("opencl") == d["opencl"]), None)
            elif d.get("type") == "gpu":
                # GPU without an opencl mapping (invisible to OpenCL): match
                # a curated GPU by name so re-runs stay idempotent.
                match = next(
                    (
                        m
                        for m in devices
                        if "opencl" not in m
                        and m.get("type") == "gpu"
                        and hostmatch._identity_match(m.get("name", ""), d["name"])
                    ),
                    None,
                )
            else:
                # CPU-only OpenCL device: match a curated non-native cpu entry
                match = next(
                    (
                        m
                        for m in devices
                        if "opencl" not in m
                        and m.get("id") != "host-cpu"
                        and m.get("type") == "cpu"
                    ),
                    None,
                )
            if match is not None:
                match["vendor"] = d["vendor"]
                match["type"] = d["type"]
                if "opencl" in d:
                    match["opencl"] = d["opencl"]
                # curated name is kept; only fill in when missing
                if not match.get("name"):
                    match["name"] = d["name"]
                # curated values win; fill in the rest from detection
                for attr in ("form_factor", "mobile", "cores", "memory_gb"):
                    if attr not in match and attr in d:
                        match[attr] = d[attr]
            else:
                devices.append(d)
    else:
        devices = [
            # native host CPU (for CPU-only tools like lagraph; not an OpenCL device)
            cast(
                Device,
                {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
            )
        ] + detected

    tools = {}
    for t in TOOLS:
        if t in tool_versions:
            tools[t] = tool_versions[t]  # explicit override wins
        elif existing is not None and t in existing.get("tools", {}):
            tools[t] = existing["tools"][t]  # curated wins over auto-detect
        else:
            v = detect_tool_version(t)
            if v:
                tools[t] = v

    entry: dict[str, object] = {"id": host_id, "os": detect_os(), "cpu": detect_cpu()}
    # Preserve curated host-level fields (ram_gib, swap_gib, ...) across
    # re-runs; os/cpu/devices/tools are refreshed. hostname is dropped (a
    # local, non-publish-safe string).
    if existing is not None:
        for k, val in existing.items():
            if k not in ("id", "os", "cpu", "devices", "tools", "hostname"):
                entry[k] = val
    entry["devices"] = devices
    entry["tools"] = tools
    return cast(Host, entry)


def load_hosts_doc() -> HostsDoc:
    if HOSTS_FILE.exists():
        return json.loads(HOSTS_FILE.read_text())
    return {"hosts": []}


def write_atomic(path: Path, text: str) -> None:
    """Atomically write text to path: write to a unique same-directory temp
    file (tempfile.mkstemp), then os.replace onto the target, so a crash or
    power loss mid-write never leaves a torn or half-written file. The temp
    file is removed if the write fails."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _print_followup(host_id: str, used_default_host: bool) -> None:
    """Print the host id + next-step hint to stderr, so stdout stays pure
    JSON (redirectable / pipeable) while the user still sees the hint."""
    lines = [
        "",
        f"Host id: {host_id}",
        f"Next:    python3 -m graphbench label --host={host_id}",
    ]
    if used_default_host:
        lines.append(f"note: host id defaults to this machine's hostname ('{host_id}');")
        lines.append(
            "      for a publish-safe id re-run with --host=<slug> (e.g. --host=i5-irisxe)"
        )
    print("\n".join(lines), file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="graphbench collect", description=__doc__)
    parser.add_argument(
        "--host", default=None, help="Host id to register (default: this machine's hostname)"
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge entry into results/hosts.json (replaces existing entry)",
    )
    parser.add_argument(
        "--tool-version",
        action="append",
        default=[],
        metavar="TOOL=VERSION",
        help="Override detected tool version (repeatable)",
    )
    args = parser.parse_args(argv)

    tool_versions = {}
    for kv in args.tool_version:
        if "=" not in kv:
            sys.exit(f"--tool-version expects TOOL=VERSION, got '{kv}'")
        k, v = kv.split("=", 1)
        tool_versions[k.strip()] = v.strip()

    used_default_host = args.host is None
    host_id = args.host if not used_default_host else socket.gethostname()

    doc = load_hosts_doc()
    existing = next((h for h in doc["hosts"] if h.get("id") == host_id), None)

    # Survey the local machine once and reuse it for both the fingerprint guard
    # and the entry build (avoids a double survey and keeps them consistent).
    from . import hostmatch  # lazy: hostmatch imports collect (circular at module level)

    cpu = detect_cpu()
    devices = detect_opencl()

    # Refuse to refresh an EXISTING entry from a machine whose fingerprint does
    # not match it (mirrors register.py): surveying the local machine and
    # merging it into another host's record would clobber that host's devices.
    if args.merge and existing is not None:
        gpu_names = [d["name"] for d in devices if d.get("type") == "gpu"]
        matches = hostmatch.match_hosts(doc["hosts"], cpu, gpu_names)
        if existing not in matches:
            where = f" (it matches {[h['id'] for h in matches]})" if matches else ""
            sys.exit(
                f"error: this machine's fingerprint does not match host '{host_id}' "
                f"in {HOSTS_FILE}{where}. Refusing to overwrite another machine's "
                "record; re-run on the matching machine, or use --host=<new-slug> "
                "to register this machine separately."
            )

    entry = build_entry(host_id, tool_versions, existing=existing, detected=devices)

    if args.merge:
        doc["hosts"] = [h for h in doc["hosts"] if h.get("id") != host_id]
        doc["hosts"].append(entry)
        doc["hosts"].sort(key=lambda h: h["id"])
        HOSTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(HOSTS_FILE, json.dumps(doc, indent=2) + "\n")
        print(f"Merged host '{host_id}' into {HOSTS_FILE}")
    else:
        print(json.dumps(entry, indent=2))

    _print_followup(host_id, used_default_host)


if __name__ == "__main__":
    main()
