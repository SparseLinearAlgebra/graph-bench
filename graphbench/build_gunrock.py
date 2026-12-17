"""Build Gunrock for one GPU backend (nvidia=CUDA, amd=HIP).

Applies the v2.2.0 atomic fix (idempotent), auto-detects the target arch
(nvidia-smi / rocminfo, with a warned built-in fallback), and builds the
four algorithm targets into deps/gunrock/build-<backend>/ -- the directory
the drivers and verify already look in. Gunrock v2.x builds exactly one
backend at a time; a host with both toolkits gets one build per backend.
"""

import argparse
import itertools
import os
import re
import subprocess

from . import config, preflight

GUNROCK_PATH = config.DEPS / "gunrock"
GUNROCK_TARGETS = ["bfs", "sssp", "pr", "tc"]
GUNROCK_PATCH = config.ROOT / "patches" / "gunrock-v2.2.0-atomic-fix.patch"
# Marker string that indicates the atomic fix is already present in math.hxx.
_ATOMIC_FIX_MARKER = "defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)"


def _run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8", "replace")
    except Exception:
        return None


def build_dir(backend: str):
    """Per-backend build dir: deps/gunrock/build-<backend>.

    This is the path driver_gunrock/verify already look in, so building
    directly here removes the old manual-rename step (audit A2).
    """
    return GUNROCK_PATH / f"build-{backend}"


def detect_cuda_arch():
    """Highest CUDA compute capability on this host as 'NN' (e.g. '61' for a
    GT 1030), or None when nvidia-smi is unavailable/has no GPU."""
    out = _run_cmd(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
    if not out:
        return None
    caps = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            cap = tuple(int(x) for x in line.split("."))
        except ValueError:
            continue  # malformed line (e.g. "N/A"): skip, don't crash the max()
        caps.append((cap, line))
    if not caps:
        return None
    return "".join(max(caps, key=lambda c: c[0])[1].split("."))


def detect_hip_arch():
    """First AMD gfx target reported by rocminfo (e.g. 'gfx1031'), or None."""
    out = _run_cmd(["rocminfo"])
    if not out:
        return None
    m = re.search(r"\bgfx\d+\b", out)
    return m.group(0) if m else None


def resolve_arch(backend: str, arch):
    """Auto-detect the gunrock target arch; fall back to the built-in default
    with a warning when detection is impossible (pass --arch to override)."""
    if arch:
        return arch
    detected = detect_cuda_arch() if backend == "nvidia" else detect_hip_arch()
    if detected:
        print(f"Auto-detected {backend} arch: {detected}")
        return detected
    fallback = "70" if backend == "nvidia" else "gfx90a"
    print(
        f"warning: could not auto-detect the {backend} arch; falling back to "
        f"'{fallback}' (pass --arch to override)"
    )
    return fallback


def apply_patches():
    """Apply the gunrock v2.2.0 atomic fix (idempotent).

    gunrock v2.2.0 regressed the device-atomic guard in
    include/gunrock/util/math.hxx from ``#ifdef __CUDA_ARCH__`` (v2.0/v2.1) to
    ``#if __HIP_DEVICE_COMPILE__``. The latter is only defined by hipcc (AMD),
    so the NVIDIA/NVCC build falls into a host fallback where atomic::min/max
    do not write back to *address -- silently breaking BFS/SSSP (no edges are
    ever traversed). The patch restores the CUDA path for both backends.
    """
    math_hxx = GUNROCK_PATH / "include" / "gunrock" / "util" / "math.hxx"
    if not math_hxx.exists():
        print(f"WARNING: {math_hxx} not found; skipping patch")
        return 0
    if _ATOMIC_FIX_MARKER in math_hxx.read_text():
        print("gunrock atomic fix already applied; skipping")
        return 0
    if not GUNROCK_PATCH.exists():
        print(f"ERROR: patch not found: {GUNROCK_PATCH}")
        return 1
    print(f"Applying {GUNROCK_PATCH.name} to gunrock...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(GUNROCK_PATCH)],
        cwd=str(GUNROCK_PATH),
        capture_output=True,
        text=True,
    )
    # 0 = all hunks applied, 1 = some hunks already applied (safe with --forward)
    if result.returncode not in (0, 1):
        print("Failed to apply gunrock patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("gunrock atomic fix applied")
    return 0


def build(args):
    preflight.check_tools(
        {
            "cmake": "gunrock build",
            "patch": "gunrock atomic-fix patch",
            "nvcc" if args.backend == "nvidia" else "hipcc": f"gunrock {args.backend} backend",
        }
    )
    if apply_patches() != 0:
        return 1
    arch = resolve_arch(args.backend, args.arch)
    bdir = build_dir(args.backend)
    try:
        env = os.environ.copy()
        if args.cc:
            env["CC"] = args.cc
        if args.cxx:
            env["CXX"] = args.cxx
        if args.cudacxx:
            env["CUDAHOSTCXX"] = args.cudacxx

        # Gunrock v2.x ("essentials") requires exactly one backend to be ON.
        if args.backend == "nvidia":
            backend_flags = ["-DESSENTIALS_NVIDIA_BACKEND=ON", "-DESSENTIALS_AMD_BACKEND=OFF"]
            arch_flag = f"-DCMAKE_CUDA_ARCHITECTURES={arch}"
        else:
            backend_flags = ["-DESSENTIALS_AMD_BACKEND=ON", "-DESSENTIALS_NVIDIA_BACKEND=OFF"]
            arch_flag = f"-DCMAKE_HIP_ARCHITECTURES={arch}"

        # Unit tests: gunrock defaults to ON for NVIDIA, OFF for AMD.
        if args.tests:
            backend_flags.append(
                f"-DESSENTIALS_BUILD_TESTS={'ON' if args.tests == 'on' else 'OFF'}"
            )

        print(f"Build gunrock ({args.backend} backend) inside {GUNROCK_PATH} directory")
        print(
            f"Using env: CC={env.get('CC')} CXX={env.get('CXX')} CUDAHOSTCXX={env.get('CUDAHOSTCXX')}"
        )
        subprocess.check_call(
            [
                "cmake",
                str(GUNROCK_PATH),
                "-B",
                str(bdir),
                *backend_flags,
                arch_flag,
                *args.extra_cmake,
            ],
            env=env,
        )
        subprocess.check_call(
            ["cmake", "--build", str(bdir)]
            + list(itertools.chain(*[["-t", t] for t in GUNROCK_TARGETS]))
            + ["-j", str(args.j)]
        )
    except subprocess.CalledProcessError as error:
        print("Failed to build gunrock. Error:", error)
        return 1

    print("Done!")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench build gunrock", description=__doc__)
    parser.add_argument("--j", default=4, help="Number of threads used to build")
    parser.add_argument(
        "--backend",
        default="nvidia",
        choices=["nvidia", "amd"],
        help="GPU backend to build for (nvidia=CUDA, amd=HIP)",
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="Target architecture. NVIDIA: compute cap e.g. 70 (V100), 80 (A100). "
        "AMD: gfx target e.g. gfx90a, gfx90c, gfx942. "
        "Default: auto-detect (nvidia-smi / rocminfo), with a warning on fallback",
    )
    parser.add_argument("--cc", default=None, help="Path to the C compiler (sets CC)")
    parser.add_argument("--cxx", default=None, help="Path to the C++ compiler (sets CXX)")
    parser.add_argument(
        "--cudacxx", default=None, help="Path to the CUDA host compiler (sets CUDAHOSTCXX)"
    )
    parser.add_argument(
        "--tests",
        default=None,
        choices=["on", "off"],
        help="Build unit tests (gunrock default: on for nvidia, off for amd)",
    )
    parser.add_argument(
        "--extra-cmake",
        nargs="*",
        default=[],
        help="Extra cmake -D flags. NOTE: values starting with '-' "
        "must use the '=' form, e.g. --extra-cmake=-DFOO=bar",
    )
    args = parser.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    exit(main())
