"""Read-only capability preflight: what will `graphbench run` do on this host?

Surveys the machine (OS / CPU / RAM / devices) and the toolchains on PATH,
then prints a per-device plan of which tools can target each device and why,
plus the prerequisites that are missing. It is strictly read-only: it never
builds, registers, downloads, or writes anything. Run it before `graphbench
run` on a new machine to see exactly what to expect and to catch capability
gaps (a missing GPU toolkit, no OpenCL ICD, a CUDA too old for the arch)
before committing to a long build.

GPUs are detected via the vendor tooling (nvidia-smi / rocminfo), not via
OpenCL, so a GPU with no OpenCL ICD (e.g. an NVIDIA DGX Spark) is still
reported and planned for gunrock. For the authoritative "what does spla
actually see" OpenCL mapping, use `graphbench opencl --audit`; doctor
predicts from the installed ICDs.

Usage:
  python3 -m graphbench doctor [--strict] [--json]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import build_gunrock, build_spla, collect, config, hostmatch
from .types import ClinfoRow

# Best-effort minimum CUDA toolkit for recent GPU arches, as (major, minor).
# Only the arches that commonly bite (too-new GPU, too-old CUDA) are listed;
# an arch absent here yields no warning (the build still fails clearly if the
# pair truly cannot compile). A hint, not authoritative.
_MIN_CUDA_FOR_ARCH: dict[str, tuple[int, int]] = {
    "120": (12, 8),  # Blackwell (consumer)
    "121": (12, 8),  # Blackwell (DGX Spark GB10)
    "90": (11, 8),  # Hopper
    "89": (11, 8),  # Ada Lovelace
    "86": (11, 4),  # Ampere (GA10x)
    "80": (11, 0),  # Ampere (GA100)
}


def _which(name: str) -> str | None:
    """shutil.which wrapper (indirection so tests can stub PATH)."""
    return shutil.which(name)


def _nvidia_gpus() -> list[dict]:
    """NVIDIA GPUs from nvidia-smi: [{id, vendor, type, name, compute_cap}].

    Independent of OpenCL, so a GPU with no OpenCL ICD (e.g. DGX Spark) is
    still detected and planned for gunrock. compute_cap is the 'NN' form
    (e.g. '121' for sm_121).
    """
    out = collect.run_cmd(
        ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
        raise_on_error=False,
    )
    if not out:
        return []
    gpus: list[dict] = []
    for line in out.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        name, cap = line.rsplit(",", 1)
        name, cap = name.strip(), cap.strip()
        if not name or cap.upper() == "N/A":
            continue
        gpus.append(
            {
                "id": collect.derive_id(name),
                "vendor": "nvidia",
                "type": "gpu",
                "name": name,
                "compute_cap": cap.replace(".", ""),
            }
        )
    return gpus


def _amd_gpus() -> list[dict]:
    """AMD GPUs from rocminfo: [{id, vendor, type, name}].

    Best-effort: rocminfo's GPU agents are the ones whose marker is a gfx
    target; the following 'Name:' line is the marketing name. Independent of
    OpenCL (rarely needed - AMD GPUs usually ship an OpenCL ICD).
    """
    out = collect.run_cmd(["rocminfo"], raise_on_error=False)
    if not out:
        return []
    gpus: list[dict] = []
    marker: str | None = None  # <...> tag of the current agent, if any
    for line in out.splitlines():
        m = re.match(r"\s*Agent \d+(?::\s*<([^>]*)>)?", line)
        if m:
            marker = m.group(1)
            continue
        m = re.match(r"\s*Name:\s*(.+)", line)
        if not m:
            continue
        name = m.group(1).strip()
        if marker and marker.startswith("gfx"):
            # Classic layout: Agent N: <gfx1031> followed by the marketing
            # name ("AMD Radeon RX 6750 XT").
            gpus.append(
                {"id": collect.derive_id(name), "vendor": "amd", "type": "gpu", "name": name}
            )
            marker = None
        elif marker is None and re.match(r"gfx[0-9a-f]+", name):
            # Newer layout: bare "Agent N" whose Name: line is the gfx
            # target itself ("gfx90c"); the following "Marketing Name:" is
            # generic ("AMD Radeon Graphics") and would not dedupe with
            # clinfo's gfx listing, so keep the target as the identity.
            gpus.append(
                {"id": collect.derive_id(name), "vendor": "amd", "type": "gpu", "name": name}
            )
    return gpus


def _find_icd_files() -> list[str]:
    """OpenCL ICD vendor files: /etc/OpenCL/vendors + OCL_ICD_VENDORS, plus
    the macOS system dirs (/System/Library/OpenCL/vendors and
    /Library/OpenCL/vendors) - on macOS without clinfo, ICDs installed under
    /System/Library would otherwise be missed (a false "no OpenCL ICD")."""
    dirs = ["/etc/OpenCL/vendors"]
    if config.SYSTEM == "macos":
        dirs.extend(["/System/Library/OpenCL/vendors", "/Library/OpenCL/vendors"])
    dirs.extend(d for d in os.environ.get("OCL_ICD_VENDORS", "").split(":") if d)
    files: list[str] = []
    for d in dirs:
        p = Path(d)
        if p.is_dir():
            files.extend(str(f) for f in sorted(p.glob("*.icd")))
    return files


def _clinfo_diagnostic() -> dict:
    """Diagnose why clinfo is present but lists no platforms.

    Runs clinfo once more (merging stderr) and returns {summary, raw}:
      summary - a one-line reason: exit code, how many lines / platform lines
                were actually captured, the first line, and the env vars that
                steer the ICD loader (so a CI job's stripped environment shows
                up next to the failure).
      raw     - the full captured output, so the report can show exactly what
                clinfo emitted (often ICD-loader error spam in a broken env).
    """
    try:
        proc = subprocess.run(
            [collect.clinfo_bin(), "-l"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        raw = proc.stdout.decode("utf-8", "replace")
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        plats = sum(1 for ln in lines if re.match(r"Platform #\d+:", ln))
        first = lines[0][:60] if lines else "(no output)"
        env = ", ".join(
            f"{k}={os.environ.get(k, '<unset>')}"
            for k in ("XDG_DATA_DIRS", "OCL_ICD_VENDORS", "LD_LIBRARY_PATH")
        )
        clinfo_path = collect.clinfo_bin()
        summary = (
            f"exit {proc.returncode}; captured {len(lines)} line(s), {plats} platform(s); "
            f"first: {first}; clinfo={clinfo_path}; {env}"
        )
        return {"summary": summary, "raw": raw}
    except Exception as e:  # noqa: BLE001 - diagnostic must never crash doctor
        return {"summary": f"failed to run: {e}", "raw": ""}


def _opencl_info() -> dict:
    """Predict OpenCL availability from the installed ICDs (read-only, no spla).

    Returns {source, available, devices, note}. source is one of:
      "clinfo"    - clinfo on PATH; devices = clinfo's view ([{name, type}])
      "icd-files" - no clinfo, but OpenCL ICD vendor files were found
      "none"      - no clinfo and no ICD files
    """
    if _which("clinfo"):
        devs = collect.detect_opencl_clinfo()
        if devs:
            return {
                "source": "clinfo",
                "available": True,
                "devices": [{"name": d["name"], "type": d["type"]} for d in devs],
                "note": f"clinfo sees {len(devs)} device(s)",
            }
        icd = _find_icd_files()
        icd_note = f"; ICD files: {', '.join(icd)}" if icd else "; no ICD vendor files found"
        diag = _clinfo_diagnostic()
        return {
            "source": "clinfo",
            "available": False,
            "devices": [],
            "note": f"clinfo listed no platforms ({diag['summary']}{icd_note})",
            "detail": diag["raw"],
        }
    icd = _find_icd_files()
    if icd:
        return {
            "source": "icd-files",
            "available": True,
            "devices": [],
            "note": f"{len(icd)} ICD vendor file(s) (clinfo not installed)",
        }
    return {
        "source": "none",
        "available": False,
        "devices": [],
        "note": "no OpenCL ICD found (clinfo not installed)",
    }


def _spla_built(root: Path) -> bool:
    """All required spla binaries exist (same target set as run.spla_built).

    Probing only bfs would report a build that died partway as "built".
    opencl_enum is gated off on Windows (MSVC), so it is not required there.
    """
    build_dir = root / "deps" / "spla" / "build"
    return all(
        (build_dir / (t + config.EXECUTABLE_EXT)).exists()
        for t in build_spla.SPLA_TARGETS
        if not (t == "opencl_enum" and config.SYSTEM == "windows")
    )


def _gunrock_built(root: Path, backend: str) -> bool:
    return (
        root / "deps" / "gunrock" / f"build-{backend}" / "bin" / ("bfs" + config.EXECUTABLE_EXT)
    ).exists()


def _lagraph_built(root: Path) -> bool:
    return (
        root
        / "deps"
        / "lagraph"
        / "build_git"
        / "src"
        / "benchmark"
        / ("bfs_demo" + config.EXECUTABLE_EXT)
    ).exists()


# A bare AMD GPU target (e.g. "gfx1031") as listed by the native APP platform.
_BARE_GFX = re.compile(r"gfx[0-9a-f]+", re.I)


def _clinfo_gpu_rows(rows: list[ClinfoRow]) -> list[ClinfoRow]:
    """clinfo GPU rows, dropping bare gfx-target duplicates.

    AMD exposes the same GPU under several platforms: rusticl's marketing name
    ("AMD Radeon RX 6750 XT (...)") and the native APP platform's bare target
    ("gfx1031"). Keep the marketing name; drop the bare target when a richer
    AMD listing is present, otherwise it would show up as a phantom GPU.
    """
    gpus = [d for d in rows if d["type"] == "gpu"]

    def bare(d: ClinfoRow) -> bool:
        return bool(_BARE_GFX.fullmatch(d["name"].strip()))

    def amd(d: ClinfoRow) -> bool:
        # Rich (non-bare) AMD listing only: a bare gfx target now also
        # resolves to vendor "amd", which must not count as its own sibling.
        return not bare(d) and (
            collect.vendor_of(d["name"], "gpu") == "amd" or "radeon" in d["name"].lower()
        )

    if not any(bare(d) for d in gpus):
        return gpus
    if not any((not bare(d)) and amd(d) for d in gpus):
        return gpus  # no richer AMD listing; keep the bare target
    return [d for d in gpus if not (bare(d) and not amd(d))]


def _detect_devices() -> list[dict]:
    """Full physical device inventory (GPUs + CPUs), independent of OpenCL.

    GPUs come from the vendor tools (nvidia-smi / rocminfo) for clean names;
    clinfo contributes OpenCL mappings for those GPUs plus any CPU devices
    (PoCL). Entries are deduped by derive_id(name) + identity match so the
    same GPU seen by two sources merges into one (keeping the vendor tool's
    id/name and gaining the OpenCL mapping).
    """
    by_key: dict[tuple[str, str], dict] = {}
    order: list[tuple[str, str]] = []

    def add(dev: dict) -> None:
        # Merge by derive_id(name) + identity, not by (vendor, id): a clinfo
        # row whose vendor is unrecognized ("unknown") must still merge into
        # the vendor-tool row for the same GPU, gaining its OpenCL mapping.
        # (derive_id, not dev["id"]: vendor tools may use curated ids such
        # as "gb10" while clinfo rows only carry the raw name.)
        dev_key = collect.derive_id(dev.get("name", ""))
        for existing in by_key.values():
            if collect.derive_id(existing.get("name", "")) == dev_key and hostmatch._identity_match(
                existing.get("name", ""), dev.get("name", "")
            ):
                if "opencl" in dev and "opencl" not in existing:
                    existing["opencl"] = dev["opencl"]
                return
        key = (dev.get("vendor", ""), dev.get("id") or dev_key)
        if key in by_key:
            if "opencl" in dev and "opencl" not in by_key[key]:
                by_key[key]["opencl"] = dev["opencl"]
            return
        by_key[key] = dict(dev)
        order.append(key)

    clinfo_rows = collect.detect_opencl_clinfo()
    for g in _nvidia_gpus():
        add(g)
    for g in _amd_gpus():
        add(g)
    for d in _clinfo_gpu_rows(clinfo_rows):
        add(
            {
                "id": collect.derive_id(d["name"]),
                "vendor": collect.vendor_of(d["name"], "gpu"),
                "type": "gpu",
                "name": d["name"],
                "opencl": {"platform": d["platform"], "device": d["device"]},
            }
        )
    for d in clinfo_rows:
        if d["type"] != "cpu":
            continue
        add(
            {
                "id": collect.POCL_CPU_ID,
                "vendor": collect.vendor_of(d["name"], "cpu"),
                "type": "cpu",
                "name": d["name"],
                "opencl": {"platform": d["platform"], "device": d["device"]},
            }
        )
    add({"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"})
    return [by_key[k] for k in order]


def _applicable_tools(device: dict) -> list[str]:
    """Tools that could target this device.

    Like benchmark.applicable_tools, but a GPU always gets a spla row (marked
    unavailable when no OpenCL ICD exposes it) so the plan explains the gap.
    """
    tools: list[str] = []
    if device.get("type") == "gpu" and device.get("vendor") in ("nvidia", "amd"):
        tools.append("gunrock")
    if device.get("type") == "gpu" or "opencl" in device:
        tools.append("spla")
    if device.get("id") == "host-cpu":
        tools.append("lagraph")
    return tools


def _eval_gunrock(device: dict, ctx: dict) -> tuple[bool | None, str]:
    vendor = device.get("vendor")
    backend = vendor  # "nvidia" or "amd"
    compiler = "nvcc" if backend == "nvidia" else "hipcc"
    if not _which(compiler):
        return False, f"{compiler} not on PATH"
    if backend == "nvidia":
        arch = ctx["cuda_arch"]
        if arch is None:
            return False, "cannot detect CUDA arch (nvidia-smi unavailable / no GPU)"
        cuda = ctx["cuda_version"]
        min_cuda = _MIN_CUDA_FOR_ARCH.get(arch)
        if cuda is not None and min_cuda is not None and cuda < min_cuda:
            return (
                False,
                f"CUDA {cuda[0]}.{cuda[1]} likely too old for sm_{arch} "
                f"(needs >= {min_cuda[0]}.{min_cuda[1]})",
            )
        ver = f"CUDA {cuda[0]}.{cuda[1]}" if cuda else "nvcc"
        built = ctx["gunrock_built"].get("nvidia")
        return True, f"{ver}, sm_{arch}" + (" (already built)" if built else "")
    arch = ctx["hip_arch"]
    if arch is None:
        return False, "cannot detect HIP arch (rocminfo unavailable / no GPU)"
    built = ctx["gunrock_built"].get("amd")
    return True, f"hipcc, {arch}" + (" (already built)" if built else "")


def _eval_spla(device: dict, ctx: dict) -> tuple[bool | None, str]:
    oc = ctx["opencl"]
    if not oc["available"]:
        return False, "no OpenCL ICD found"
    if oc["source"] != "clinfo":
        # Only ICD vendor files, no clinfo: we know OpenCL is present but not
        # which devices it exposes, so the verdict is uncertain for any device.
        return None, "OpenCL ICD present (clinfo not installed; device exposure unknown)"
    if device.get("type") == "cpu":
        if any(d["type"] == "cpu" for d in oc["devices"]):
            return True, "OpenCL CPU device present (clinfo)"
        return False, "OpenCL present but no CPU device (clinfo)"
    name = device.get("name", "")
    vendor = device.get("vendor")
    for d in oc["devices"]:
        if d["type"] != "gpu":
            continue
        # Vendor is a hint only: when either side is unrecognized, fall
        # through to the identity match instead of rejecting outright.
        clinfo_vendor = collect.vendor_of(d["name"], "gpu")
        if (
            vendor
            and vendor != "unknown"
            and clinfo_vendor != "unknown"
            and clinfo_vendor != vendor
        ):
            continue
        if not name or hostmatch._identity_match(name, d["name"]):
            return True, f"OpenCL GPU present (clinfo: {d['name']})"
    return False, "OpenCL present but no matching GPU (clinfo)"


def _eval_lagraph(device: dict, ctx: dict) -> tuple[bool | None, str]:
    if not _which("cmake"):
        return False, "cmake not on PATH"
    cc = _which("cc") or _which("gcc") or _which("clang")
    if not cc:
        return False, "no C compiler found (cc/gcc/clang)"
    built = ctx["lagraph_built"]
    return True, "cmake + C compiler present" + (" (already built)" if built else "")


_EVALUATORS: dict[str, Callable[[dict, dict], tuple[bool | None, str]]] = {
    "spla": _eval_spla,
    "gunrock": _eval_gunrock,
    "lagraph": _eval_lagraph,
}


def _prereqs(ctx: dict) -> list[dict]:
    out: list[dict] = []
    cmake = _which("cmake")
    out.append(
        {
            "name": "cmake",
            "ok": bool(cmake),
            "note": "present" if cmake else "not found (required for all builds)",
        }
    )
    patch = _which("patch")
    out.append(
        {
            "name": "patch",
            "ok": bool(patch),
            "note": "present" if patch else "not found (required for spla/gunrock patches)",
        }
    )
    nvcc = _which("nvcc")
    cuda = ctx["cuda_version"]
    out.append(
        {
            "name": "nvcc",
            "ok": bool(nvcc),
            "note": (f"CUDA {cuda[0]}.{cuda[1]}" if cuda else "present (version unknown)")
            if nvcc
            else "not found (NVIDIA/CUDA backend unavailable)",
        }
    )
    hipcc = _which("hipcc")
    out.append(
        {
            "name": "hipcc",
            "ok": bool(hipcc),
            "note": "present" if hipcc else "not found (AMD/HIP backend unavailable)",
        }
    )
    clinfo = _which("clinfo")
    out.append(
        {
            "name": "clinfo",
            "ok": bool(clinfo),
            "note": "present" if clinfo else "not installed (OpenCL introspection limited)",
        }
    )
    oc = ctx["opencl"]
    out.append(
        {
            "name": "OpenCL ICD",
            "ok": bool(oc["available"]),
            "note": oc["note"],
            "detail": oc.get("detail", ""),
        }
    )
    return out


def build_report(root: Path | None = None) -> dict:
    """Gather all the read-only facts about this host into a report dict."""
    root = Path(root) if root is not None else config.ROOT
    cpu = collect.detect_cpu()
    devices = _detect_devices()
    gpu_names = [d["name"] for d in devices if d.get("type") == "gpu"]

    doc = collect.load_hosts_doc()
    matches = hostmatch.match_hosts(doc["hosts"], cpu, gpu_names)
    gpu_ids = [d["id"] for d in devices if d.get("type") == "gpu"]
    if len(matches) == 1:
        registry = {
            "matched": True,
            "id": matches[0]["id"],
            "note": f"matches registry host '{matches[0]['id']}'",
        }
    else:
        slug = hostmatch.derive_host_slug(cpu, gpu_ids)
        if len(matches) > 1:
            note = (
                f"ambiguous fingerprint: {[h['id'] for h in matches]}; "
                f"suggested id '{slug}' (pass --host explicitly to `run`)"
            )
        else:
            note = (
                f"no registry match; suggested id '{slug}' (new machine -- `run` auto-registers it)"
            )
        registry = {"matched": False, "id": slug, "note": note}

    has_nvidia = any(d.get("type") == "gpu" and d.get("vendor") == "nvidia" for d in devices)
    has_amd = any(d.get("type") == "gpu" and d.get("vendor") == "amd" for d in devices)
    ctx = {
        "os": collect.detect_os(),
        "cpu": cpu,
        "ram_gib": collect.detect_ram_gib(),
        "devices": devices,
        "registry": registry,
        "opencl": _opencl_info(),
        "cuda_version": build_gunrock._nvcc_version() if has_nvidia else None,
        "cuda_arch": build_gunrock.detect_cuda_arch() if has_nvidia else None,
        "hip_arch": build_gunrock.detect_hip_arch() if has_amd else None,
        "spla_built": _spla_built(root),
        "gunrock_built": {b: _gunrock_built(root, b) for b in ("nvidia", "amd")},
        "lagraph_built": _lagraph_built(root),
    }

    device_rows: list[dict] = []
    for dev in devices:
        rows = []
        for tool in _applicable_tools(dev):
            ok, reason = _EVALUATORS[tool](dev, ctx)
            rows.append({"tool": tool, "ok": ok, "reason": reason})
        device_rows.append({"device": dev, "rows": rows})

    will_bench: list[str] = []
    unavailable: list[str] = []
    uncertain: list[str] = []
    for dr in device_rows:
        did = dr["device"]["id"]
        for row in dr["rows"]:
            cell = f"{row['tool']}({did})"
            if row["ok"] is True:
                will_bench.append(cell)
            elif row["ok"] is False:
                unavailable.append(f"{cell} — {row['reason']}")
            else:
                uncertain.append(f"{cell} — {row['reason']}")

    return {
        "host": {
            "os": ctx["os"],
            "cpu": ctx["cpu"],
            "ram_gib": ctx["ram_gib"],
            "registry": registry,
        },
        "devices": device_rows,
        "prereqs": _prereqs(ctx),
        "plan": {"will_bench": will_bench, "unavailable": unavailable, "uncertain": uncertain},
    }


def _mark(ok: bool | None) -> str:
    return "✓" if ok is True else ("✗" if ok is False else "?")


def _format_detail(raw: str, max_lines: int = 1000) -> list[str]:
    """Render a captured command's raw output as an indented diagnostic block.

    Capped at max_lines so a pathological (e.g. looping) tool cannot flood the
    report; a truncation note is added when the cap is hit.
    """
    lines = raw.splitlines()
    total = len(lines)
    shown = lines[:max_lines]
    out = [f"    clinfo -l output ({total} line(s), stderr merged):"]
    out.extend(f"      {ln}" if ln else "      " for ln in shown)
    if total > max_lines:
        out.append(f"      … ({total - max_lines} more line(s) truncated)")
    return out


def render(report: dict) -> str:
    """Format the report dict as human-readable text."""
    L: list[str] = []
    L.append("graphbench doctor — capability preflight (read-only)")
    L.append("")
    host = report["host"]
    L.append("Host")
    L.append(f"  os:       {host['os']}")
    L.append(f"  cpu:      {host['cpu']}")
    ram = host["ram_gib"]
    L.append(f"  ram:      {ram} GiB" if ram is not None else "  ram:      unknown")
    L.append(f"  registry: {host['registry']['note']}")
    L.append("")
    L.append("Devices & tool plan")
    for dr in report["devices"]:
        dev = dr["device"]
        kind = "GPU" if dev.get("type") == "gpu" else "CPU"
        header = f"  {kind:<3} {dev['id']}"
        name = dev.get("name", "")
        if name and name != "Host CPU (native)":
            header += f"  ({name})"
        L.append(header)
        if not dr["rows"]:
            L.append("      (no applicable tool)")
            continue
        for row in dr["rows"]:
            L.append(f"      {row['tool']:<8} {_mark(row['ok'])}  {row['reason']}")
    L.append("")
    L.append("Prerequisites")
    for p in report["prereqs"]:
        L.append(f"  {p['name']:<12} {'✓' if p['ok'] else '✗'}  {p['note']}")
        if p.get("detail"):
            L.extend(_format_detail(p["detail"]))
    L.append("")
    L.append("Plan")
    plan = report["plan"]
    L.append("  will bench:    " + (", ".join(plan["will_bench"]) or "(none)"))
    for u in plan["unavailable"]:
        L.append(f"  unavailable:   {u}")
    for u in plan["uncertain"]:
        L.append(f"  uncertain:     {u}")
    L.append("")
    L.append("Next: python3 -m graphbench run   (builds what it can, benches the rest)")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphbench doctor", description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit 1 if no (device, tool) cell is runnable (for CI gating)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the report as JSON (for scripting) instead of text",
    )
    args = parser.parse_args(argv)
    report = build_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render(report))
    if args.strict and not report["plan"]["will_bench"]:
        print("error: no runnable (device, tool) cells", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
