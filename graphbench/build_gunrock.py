"""Build Gunrock for one GPU backend (nvidia=CUDA, amd=HIP).

Applies the v2.2.0 atomic fix (idempotent), auto-detects the target arch
(nvidia-smi / rocminfo; failing clearly when detection is impossible and no
--arch is given), and builds the
four algorithm targets into deps/gunrock/build-<backend>/ -- the directory
the drivers and verify already look in. Gunrock v2.x builds exactly one
backend at a time; a host with both toolkits gets one build per backend.

Toolchain preflight: the NVIDIA backend fails fast when nvcc's version can't
compile with the effective host C++ compiler (an incompatible pair otherwise
surfaces as ~100 cryptic `__half`/avx512fp16intrin.h errors mid-build); the
AMD backend derives the ROCm root from hipcc and adds it to CMAKE_PREFIX_PATH
so find_package(hip) works on non-default ROCm prefixes, and ensures the
bundled rocprim/hipcub version headers exist (gunrock's sparse-checkout
fallback generates rocthrust's but not theirs).
"""

import argparse
import collections
import itertools
import os
import pathlib
import platform
import re
import shutil
import subprocess

from . import config, preflight

GUNROCK_PATH = config.DEPS / "gunrock"
GUNROCK_TARGETS = ["bfs", "sssp", "pr", "tc"]
GUNROCK_PATCH = config.ROOT / "patches" / "gunrock-v2.2.0-atomic-fix.patch"
# Marker string that indicates the atomic fix is already present in math.hxx.
_ATOMIC_FIX_MARKER = "defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)"
# Pins the rocm-libraries sparse-checkout to a ROCm-matching release (AMD).
GUNROCK_ROCM_REF_PATCH = config.ROOT / "patches" / "gunrock-rocm-libraries-ref.patch"
# Marker indicating the ref-pinning patch is already present in the CMake.
_ROCM_REF_MARKER = 'REF "${ROCM_LIBRARIES_REF}"'
# Fixes rocthrust's NV_IF_TARGET host/device dispatch under clang-based HIP (AMD).
GUNROCK_ROCM_NVIF_TARGET_PATCH = config.ROOT / "patches" / "rocm-libraries-hip-nv-if-target.patch"
# Marker indicating the dispatch fix is already present in rocthrust's libcxx.h.
_ROCM_NVIF_TARGET_MARKER = "HIP host/device dispatch fix."
# Guards the NVIDIA branch's -lstdc++fs link item for MSVC (Windows). gunrock
# v2.2.0 leaves it unguarded on the NVIDIA branch (the AMD branch is guarded),
# so an MSVC link fails with LNK1181. Mirrors the AMD branch's guard.
GUNROCK_MSVC_STDCXXFS_PATCH = config.ROOT / "patches" / "gunrock-msvc-stdcxxfs.patch"
# Defines WIN32_LEAN_AND_MEAN for the Windows (MSVC) build. gunrock's
# sysinfo.hxx includes <WinSock2.h> then <Windows.h>; under MSVC a preceding
# windows.h include drags in the legacy winsock.h, so the WinSock2.h include
# fails with a winsock.h/WinSock2.h redeclaration error. The patch defines
# WIN32_LEAN_AND_MEAN (guarded by if(WIN32)) so windows.h omits winsock.h.
GUNROCK_WIN32_LEAN_AND_MEAN_PATCH = config.ROOT / "patches" / "gunrock-win32-lean-and-mean.patch"


def _run_cmd(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8", "replace")
    except Exception:
        return None


def _run_streaming(cmd, env, tail=40):
    """Run *cmd*, streaming its output live while keeping the last *tail*
    lines. Returns ``(returncode, tail_lines)``.

    The tail is what a failure report prints: when a long CMake configure or
    build dies, the error is usually in the last lines, and re-printing them
    keeps the diagnosis together with the hint even if the terminal scrolled.
    """
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    buf: collections.deque[str] = collections.deque(maxlen=tail)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            buf.append(line.rstrip("\n"))
        return proc.wait(), list(buf)
    except KeyboardInterrupt:
        proc.kill()
        proc.wait()
        raise


def build_dir(backend: str):
    """Per-backend build dir: deps/gunrock/build-<backend>.

    This is the path driver_gunrock/verify already look in, so building
    directly here removes the old manual-rename step (audit A2).
    """
    return GUNROCK_PATH / f"build-{backend}"


def detect_cuda_archs():
    """All distinct CUDA compute capabilities on this host as 'NN' strings
    (e.g. ['61', '86']), sorted ascending by capability, or [] when
    nvidia-smi is unavailable/has no GPU."""
    out = _run_cmd(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"])
    if not out:
        return []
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
    # Distinct (by capability), sorted numerically (not lexicographically:
    # 10.0 > 9.0).
    by_cap = {cap: line for cap, line in caps}
    return ["".join(line.split(".")) for cap, line in sorted(by_cap.items())]


def detect_cuda_arch():
    """Highest CUDA compute capability on this host as 'NN' (e.g. '61' for a
    GT 1030), or None when nvidia-smi is unavailable/has no GPU."""
    archs = detect_cuda_archs()
    return archs[-1] if archs else None


def detect_hip_archs():
    """All distinct AMD gfx targets reported by rocminfo (e.g. ['gfx1031',
    'gfx90a']), in first-seen order, or [] when rocminfo is unavailable.

    Gfx targets are hex and may end in a letter (gfx90a on MI100/MI200,
    gfx90c on MI250), so the pattern accepts [0-9a-f], not just digits.
    """
    out = _run_cmd(["rocminfo"])
    if not out:
        return []
    seen = []
    for m in re.finditer(r"\bgfx[0-9a-f]+\b", out):
        if m.group(0) not in seen:
            seen.append(m.group(0))
    return seen


def detect_hip_arch():
    """First AMD gfx target reported by rocminfo (e.g. 'gfx1031'), or None."""
    archs = detect_hip_archs()
    return archs[0] if archs else None


def detect_rocm_root():
    """ROCm install root derived from hipcc's resolved path, or None.

    hipcc lives at ``<rocm>/bin/hipcc`` and the CMake config at
    ``<rocm>/lib/cmake/hip/hip-config.cmake``. We verify the latter exists
    before trusting the derived root, so a non-standard layout yields None
    (and a downstream warning) rather than a silently-wrong CMAKE_PREFIX_PATH.
    """
    hipcc = shutil.which("hipcc")
    if not hipcc:
        return None
    root = os.path.dirname(os.path.dirname(os.path.realpath(hipcc)))
    if os.path.exists(os.path.join(root, "lib", "cmake", "hip", "hip-config.cmake")):
        return root
    return None


def detect_rocm_version():
    """Installed ROCm release version (e.g. '7.2.4'), or None.

    Reads ``<rocm>/.info/version`` (written by the ROCm installer); falls back
    to parsing a versioned install-dir name (e.g. ``/opt/rocm-7.2.4``). This is
    the ROCm *release* version, not the HIP packaging version (``7.2.53211``)
    that hip-config reports -- the rocm-libraries release tags are keyed on the
    former (``rocm-7.2.4``).
    """
    root = detect_rocm_root()
    if not root:
        return None
    info = os.path.join(root, ".info", "version")
    if os.path.exists(info):
        try:
            v = pathlib.Path(info).read_text().strip()
        except OSError:
            v = ""
        if re.fullmatch(r"\d+\.\d+(\.\d+)?", v):
            return v
    # Fallback: a versioned install dir, e.g. /opt/rocm-7.2.4
    m = re.search(r"rocm-(\d+\.\d+(?:\.\d+)?)$", root.rstrip("/"))
    return m.group(1) if m else None


def resolve_rocm_ref(args):
    """The rocm-libraries ref for the AMD backend, or None (use the built-in
    default). Priority: an explicit ``-DROCM_LIBRARIES_REF`` already in
    ``extra_cmake`` > ``--rocm-ref`` > the auto-detected ROCm version.

    rocm-libraries only publishes ``rocm-7.x`` release tags, so a detected
    non-7.x version still yields ``rocm-<ver>`` (the closest intent) but with a
    warning that the tag may not exist and how to override it.
    """
    if any(a.startswith("-DROCM_LIBRARIES_REF") for a in args.extra_cmake):
        return None  # the user already set it explicitly
    if getattr(args, "rocm_ref", None):
        return args.rocm_ref
    ver = detect_rocm_version()
    if not ver:
        print(
            "warning: could not auto-detect the ROCm version; using the built-in "
            "rocm-libraries default (override with --rocm-ref)"
        )
        return None
    ref = f"rocm-{ver}"
    print(f"Auto-detected ROCm {ver}; using rocm-libraries ref '{ref}'")
    if not ver.startswith("7."):
        print(
            f"warning: rocm-libraries only publishes rocm-7.x release tags, so "
            f"'{ref}' may not exist. If the build fails to fetch it, override "
            f"with --rocm-ref=<tag>."
        )
    return ref


class ArchDetectionError(Exception):
    """No explicit --arch was given and auto-detection failed.

    A guessed arch (e.g. sm_70) compiles but cannot RUN on a newer GPU (no
    forward compatibility), so the failure would surface later as a confusing
    'no kernel image is available for execution on the device' runtime error.
    Failing at build time with an actionable message is strictly better.
    """


def _multi_arch_warning(backend: str, archs, chosen: str) -> str:
    """Warn when auto-detection sees several distinct GPU archs: the build
    targets only *chosen*, and kernels are not forward-compatible, so the
    other GPU(s) would fail at runtime with 'no kernel image is available
    for execution on the device' -- a confusing error far from its cause."""
    all_archs = ", ".join(archs)
    pick = "the highest" if backend == "nvidia" else "the first"
    gpu = (
        "NVIDIA GPUs with different compute capabilities"
        if backend == "nvidia"
        else "AMD GPUs with different gfx targets"
    )
    return (
        f"warning: multiple {gpu} detected: {all_archs}. Building for {pick} "
        f"({chosen}) only; kernels are not forward-compatible, so the other "
        f"GPU(s) will fail at runtime with 'no kernel image is available for "
        f"execution on the device'. Build for all of them with "
        f'--arch "{";".join(archs)}" (semicolon-separated), or pass the arch '
        f"of the GPU you benchmark."
    )


def resolve_arch(backend: str, arch):
    """Resolve the gunrock target arch. An explicit *arch* always wins;
    otherwise auto-detect (nvidia-smi / rocminfo). When detection fails and
    no explicit arch was given, raise ArchDetectionError: a guessed arch
    (e.g. sm_70) compiles but cannot run on a newer GPU (no forward
    compatibility), so the user would later hit a confusing 'no kernel image
    is available for execution on the device' runtime error instead of a
    clear build-time failure. A host with several distinct GPU archs gets a
    warning: the build targets one arch, and the others would fail at
    runtime."""
    if arch:
        return arch
    # One detector call (nvidia-smi / rocminfo are not free): the plural list
    # is the primitive, the chosen arch is derived from it.
    archs = detect_cuda_archs() if backend == "nvidia" else detect_hip_archs()
    if not archs:
        raise ArchDetectionError(
            f"could not auto-detect the {backend} target arch (nvidia-smi / "
            f"rocminfo unavailable or no GPU found). Pass --arch explicitly, e.g. "
            f"'--arch 121' for NVIDIA Blackwell (sm_121) or '--arch gfx90a' for "
            f"AMD: a guessed arch compiles but cannot run on a newer GPU (no "
            f"forward compatibility), surfacing later as 'no kernel image is "
            f"available for execution on the device'."
        )
    # nvidia: the highest capability (no forward compatibility); amd: the
    # first-seen target.
    detected = archs[-1] if backend == "nvidia" else archs[0]
    if len(archs) > 1:
        print(_multi_arch_warning(backend, archs, detected))
    print(f"Auto-detected {backend} arch: {detected}")
    return detected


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


def _apply_rocm_ref_patch():
    """Apply the rocm-libraries ref-pinning patch (idempotent, AMD backend).

    Gunrock's FetchThrustCUB.cmake checks out the rocm-libraries monorepo at
    'develop', which targets a newer ROCm and is incompatible with the runner's
    ROCm (it uses __hip_assert / bfloat16 operators absent in older runtimes).
    The patch pins the checkout to a release tag (rocm-7.2.4 by default,
    overridable via -DROCM_LIBRARIES_REF) and drops the 'reuse existing clone'
    guard so a stale 'develop' checkout in a persistent workspace is corrected.
    """
    cmake_file = GUNROCK_PATH / "cmake" / "FetchThrustCUB.cmake"
    if not cmake_file.exists():
        print(f"WARNING: {cmake_file} not found; skipping rocm ref patch")
        return 0
    if _ROCM_REF_MARKER in cmake_file.read_text():
        print("rocm-libraries ref patch already applied; skipping")
        return 0
    if not GUNROCK_ROCM_REF_PATCH.exists():
        print(f"ERROR: patch not found: {GUNROCK_ROCM_REF_PATCH}")
        return 1
    print(f"Applying {GUNROCK_ROCM_REF_PATCH.name} to gunrock...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(GUNROCK_ROCM_REF_PATCH)],
        cwd=str(GUNROCK_PATH),
        capture_output=True,
        text=True,
    )
    # 0 = all hunks applied, 1 = some hunks already applied (safe with --forward)
    if result.returncode not in (0, 1):
        print("Failed to apply rocm ref patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("rocm-libraries ref patch applied")
    return 0


def _apply_rocm_nv_if_target_patch():
    """Fix rocthrust's NV_IF_TARGET host/device dispatch under clang-based HIP.

    rocthrust's ``thrust/detail/config/libcxx.h`` includes ``<cuda/std/version>``
    before its own HIP-aware ``nv/target.h``, so the system-installed CCCL wins
    the shared ``_NV__TARGET_MACROS`` include guard. That CCCL detection only
    recognizes NVCC / NVC++ / clang-CUDA (it requires ``__CUDA__`` and/or
    ``__CUDA_ARCH__``); under clang-based HIP neither is defined, so it falls
    back to host-only and ``NV_IF_TARGET(NV_IS_HOST, ...)`` always selects the
    host branch -- even in the device pass -- instantiating host-only calls
    (``throw``, ``hipMalloc``, ``hipGetLastError``, ...) in device code and
    breaking the build. (``__CUDA_ARCH__`` is intentionally absent from the HIP
    device pass by design; the CCCL simply does not know about
    ``__HIP_DEVICE_COMPILE__``.)

    The patch re-asserts the ``_NV_TARGET_BOOL___NV_IS_HOST/_DEVICE`` dispatch
    values from ``__HIP_DEVICE_COMPILE__`` (defined only in the device pass).
    It targets a file in the rocm-libraries sparse checkout, which exists only
    after CMake configure, so this runs post-configure / pre-build. Idempotent;
    a no-op when the sparse checkout is absent (the find_package path).
    """
    libcxx = (
        GUNROCK_PATH
        / "externals"
        / "rocm_libraries-src"
        / "projects"
        / "rocthrust"
        / "thrust"
        / "detail"
        / "config"
        / "libcxx.h"
    )
    if not libcxx.is_file():
        print("rocm-libraries sparse checkout not present; skipping NV_IF_TARGET patch")
        return 0
    if _ROCM_NVIF_TARGET_MARKER in libcxx.read_text(errors="replace"):
        print("rocthrust NV_IF_TARGET dispatch fix already applied; skipping")
        return 0
    if not GUNROCK_ROCM_NVIF_TARGET_PATCH.exists():
        print(f"ERROR: patch not found: {GUNROCK_ROCM_NVIF_TARGET_PATCH}")
        return 1
    # The patch paths are relative to the rocm-libraries clone root (the
    # directory containing 'projects/').
    src_root = next((p for p in libcxx.parents if (p / "projects").is_dir()), None)
    if src_root is None:
        print("WARNING: could not locate rocm-libraries clone root; skipping NV_IF_TARGET patch")
        return 0
    print(f"Applying {GUNROCK_ROCM_NVIF_TARGET_PATCH.name} to rocm-libraries...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(GUNROCK_ROCM_NVIF_TARGET_PATCH)],
        cwd=str(src_root),
        capture_output=True,
        text=True,
    )
    # 0 = all hunks applied, 1 = some hunks already applied (safe with --forward)
    if result.returncode not in (0, 1):
        print("Failed to apply rocthrust NV_IF_TARGET patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("rocthrust NV_IF_TARGET dispatch fix applied")
    return 0


def _apply_msvc_stdcxxfs_patch():
    """Guard the NVIDIA branch's -lstdc++fs link item for MSVC (idempotent).

    gunrock v2.2.0 links ``-lstdc++fs`` unguarded on the NVIDIA branch of
    CMakeLists.txt (the AMD branch is already guarded with
    ``$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:...>``). Under MSVC (Windows) the
    unguarded item reaches link.exe verbatim and fails with
    ``LNK1181: Cannot open input file '-lstdc++fs'``. The patch mirrors the
    AMD guard onto the NVIDIA branch; on GCC/Clang hosts the guard evaluates
    to ``-lstdc++fs`` (unchanged behavior).

    Idempotency: the unguarded line is the bug signature. Once patched it is
    gone (both branches carry the guard), so its absence means "already
    applied" and we skip -- which also avoids patch writing a .rej file.
    """
    cmake_file = GUNROCK_PATH / "CMakeLists.txt"
    if not cmake_file.exists():
        print(f"WARNING: {cmake_file} not found; skipping MSVC stdc++fs patch")
        return 0
    if not re.search(r"^\s*-lstdc\+\+fs\s*$", cmake_file.read_text(), re.MULTILINE):
        print("gunrock MSVC stdc++fs guard already present; skipping")
        return 0
    if not GUNROCK_MSVC_STDCXXFS_PATCH.exists():
        print(f"ERROR: patch not found: {GUNROCK_MSVC_STDCXXFS_PATCH}")
        return 1
    print(f"Applying {GUNROCK_MSVC_STDCXXFS_PATCH.name} to gunrock...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(GUNROCK_MSVC_STDCXXFS_PATCH)],
        cwd=str(GUNROCK_PATH),
        capture_output=True,
        text=True,
    )
    # 0 = all hunks applied, 1 = some hunks already applied (safe with --forward)
    if result.returncode not in (0, 1):
        print("Failed to apply gunrock MSVC stdc++fs patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("gunrock MSVC stdc++fs guard applied")
    return 0


def _apply_win32_lean_and_mean_patch():
    """Define WIN32_LEAN_AND_MEAN for the Windows (MSVC) build (idempotent).

    gunrock's include/gunrock/util/sysinfo.hxx includes <WinSock2.h> then
    <Windows.h>. Under MSVC, if any other header pulls in windows.h first,
    windows.h drags in the legacy winsock.h, and the subsequent WinSock2.h
    include fails with a winsock.h/WinSock2.h redeclaration error (e.g.
    "redeclaration cannot add dllexport/dllimport to WSAGetLastError"). The
    patch defines WIN32_LEAN_AND_MEAN (guarded by if(WIN32)) so windows.h omits
    the legacy socket header and only WinSock2.h provides the declarations.

    Idempotency: the add_compile_definitions(WIN32_LEAN_AND_MEAN) line is the
    signature. Once present, the patch is already applied and we skip -- which
    also avoids patch writing a .rej file.
    """
    cmake_file = GUNROCK_PATH / "CMakeLists.txt"
    if not cmake_file.exists():
        print(f"WARNING: {cmake_file} not found; skipping WIN32_LEAN_AND_MEAN patch")
        return 0
    if "add_compile_definitions(WIN32_LEAN_AND_MEAN)" in cmake_file.read_text():
        print("gunrock WIN32_LEAN_AND_MEAN already present; skipping")
        return 0
    if not GUNROCK_WIN32_LEAN_AND_MEAN_PATCH.exists():
        print(f"ERROR: patch not found: {GUNROCK_WIN32_LEAN_AND_MEAN_PATCH}")
        return 1
    print(f"Applying {GUNROCK_WIN32_LEAN_AND_MEAN_PATCH.name} to gunrock...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(GUNROCK_WIN32_LEAN_AND_MEAN_PATCH)],
        cwd=str(GUNROCK_PATH),
        capture_output=True,
        text=True,
    )
    # 0 = all hunks applied, 1 = some hunks already applied (safe with --forward)
    if result.returncode not in (0, 1):
        print("Failed to apply gunrock WIN32_LEAN_AND_MEAN patch:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print("gunrock WIN32_LEAN_AND_MEAN applied")
    return 0


def _purge_stale_build_dir(bdir, backend):
    """Delete the stale CMake cache of a build dir whose cache no longer
    matches reality (moved source dir, or a cached compiler removed by a
    toolchain upgrade).

    The self-hosted runner's workspace persists between runs. When the
    toolchain changes (e.g. a ROCm upgrade removes /opt/rocm-6.4.2), a stale
    CMakeCache.txt still points CMake at the old compiler and the configure
    aborts with 'CMAKE_HIP_COMPILER ... is not a full path to an existing
    compiler tool'; likewise a relocated checkout leaves CMAKE_HOME_DIRECTORY
    pointing at the old path. Both are detected and the stale cache deleted
    so CMake reconfigures cleanly. No-op when the build dir is absent or its
    cache still matches.
    """
    key = "CMAKE_HIP_COMPILER" if backend == "amd" else "CMAKE_CUDA_COMPILER"
    preflight.purge_stale_cmake_cache(bdir, GUNROCK_PATH, compiler_key=key)


def _max_supported_gcc(cuda_major, cuda_minor):
    """Highest GCC major the given CUDA release supports as host compiler
    (Linux x86_64), or None when unknown (the check is then skipped)."""
    if cuda_major == 11:
        return 11
    if cuda_major == 12:
        if cuda_minor <= 1:
            return 11
        if cuda_minor <= 5:
            return 12
        if cuda_minor <= 7:
            return 13
        return 14  # 12.8+
    if cuda_major >= 13:
        return 14
    return None


def _nvcc_version():
    """(major, minor) parsed from `nvcc --version`, or None."""
    out = _run_cmd(["nvcc", "--version"])
    if not out:
        return None
    m = re.search(r"release (\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _gcc_major(compiler):
    """Major version of a GCC/G++ host compiler, or None if not GCC / undeterminable."""
    out = _run_cmd([compiler, "--version"])
    if not out:
        return None
    first = out.splitlines()[0]
    low = first.lower()
    if "gcc" not in low and "g++" not in low:
        return None  # not a GCC compiler (e.g. clang) -- skip the check
    m = re.search(r"(\d+)\.\d+", first)
    return int(m.group(1)) if m else None


def _check_cuda_host_compat(env):
    """Fail fast when nvcc cannot compile with the effective host C++ compiler.

    An incompatible pair (e.g. CUDA 12.0 + GCC 13) otherwise surfaces as ~100
    cryptic `__half`/avx512fp16intrin.h errors deep into the build. The GCC
    support table is Linux x86_64-only, so the check is skipped (returns 0)
    on other platforms (e.g. Windows, ARM) or when the effective host
    compiler is MSVC (cl). Returns 0 on OK or when a version can't be
    determined (skip), 1 on incompatible.
    """
    # The GCC support table below is for Linux x86_64 only. On other platforms
    # nvcc's host-compiler support differs, so applying the table produces
    # false positives (e.g. a MinGW g++ on a Windows PATH, or a
    # vendor-supported GCC on aarch64). Skip the check there.
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        print(
            f"note: skipping the CUDA host-compiler check on "
            f"{platform.system()}/{platform.machine()} (the GCC table is Linux x86_64-only)"
        )
        return 0
    host_cc = env.get("CUDAHOSTCXX") or env.get("CXX") or "g++"
    # MSVC (cl) as the effective host compiler: the GCC table is irrelevant.
    if os.path.basename(host_cc) in ("cl", "cl.exe"):
        print(
            f"note: skipping the CUDA host-compiler check (effective host "
            f"compiler is MSVC: {host_cc})"
        )
        return 0
    cuda = _nvcc_version()
    if cuda is None:
        return 0
    host_major = _gcc_major(host_cc)
    if host_major is None:
        return 0
    max_gcc = _max_supported_gcc(*cuda)
    if max_gcc is None or host_major <= max_gcc:
        return 0
    print(
        f"error: nvcc (CUDA {cuda[0]}.{cuda[1]}) does not support host compiler "
        f"GCC {host_major} (max supported: GCC {max_gcc})."
    )
    print(f"  Effective host compiler: {host_cc}")
    print("  Fix: use a newer CUDA toolkit (e.g. CUDA >= 12.6 supports GCC 13), or")
    print("  point the build at a compatible host compiler via --cc/--cxx/--cudacxx.")
    return 1


def _add_rocm_to_prefix_path(env):
    """Append the auto-detected ROCm root to CMAKE_PREFIX_PATH so Gunrock's
    `find_package(hip)` can locate hip-config.cmake on non-default prefixes."""
    root = detect_rocm_root()
    if root is None:
        print(
            "warning: could not auto-detect the ROCm root from hipcc; if the AMD build "
            'fails with "Could not find a package configuration file provided by '
            '"hip", set CMAKE_PREFIX_PATH to your ROCm install (e.g. /opt/rocm)'
        )
        return
    existing = env.get("CMAKE_PREFIX_PATH")
    env["CMAKE_PREFIX_PATH"] = f"{existing}:{root}" if existing else root
    print(f"ROCm root: {root} (added to CMAKE_PREFIX_PATH)")


def _defines_single_int_version(path, lib):
    """True if *path* exists and defines <lib>_VERSION as a bare integer token.

    The bundled config.hpp token-pastes the version macro into an inline
    namespace, so it must be a single integer (e.g. 300400), never an
    expression (e.g. '2 * 100000 + 13 * 100 + 1'). Used to decide whether an
    existing header is already correct or must be regenerated.
    """
    try:
        content = path.read_text(errors="replace")
    except OSError:
        return False
    return re.search(rf"^\s*#\s*define\s+{lib}_VERSION\s+\d+\s*$", content, re.M) is not None


def _ensure_rocm_version_headers(externals=None):
    """Ensure the bundled rocprim/hipcub version headers exist (AMD backend).

    Gunrock's FetchThrustCUB.cmake sparse-checkout fallback generates
    rocthrust_version.hpp but not the rocprim/hipcub siblings, so the bundled
    config.hpp fails to compile ('hipcub_version.hpp file not found' /
    'ROCPRIM_VERSION undeclared'). For each bundled <lib>/config.hpp that
    includes <lib>_version.hpp, ensure that header exists next to it.

    The version macro MUST be a single integer token (major*100000 + minor*100
    + patch): the bundled develop-branch config.hpp token-pastes it into an
    inline namespace (e.g. ROCPRIM_300400_NS), so an expression like
    '2 * 100000 + 13 * 100 + 1' (the format of packaged version headers) breaks
    the token-paste. We therefore never copy a system header; instead we render
    the bundled <lib>_version.hpp.in template (mirroring gunrock's rocthrust
    handling) or, if the template is absent, emit a minimal single-integer stub.
    No-op when the sparse-checkout is absent (find_package path). An existing
    header is kept only if it already defines the version as a single integer;
    a stale header in the wrong (expression) format -- e.g. left behind in the
    persistent self-hosted runner workspace by an earlier run -- is regenerated.
    """
    if externals is None:
        externals = GUNROCK_PATH / "externals"
    externals = pathlib.Path(externals)
    if not externals.is_dir():
        return
    # Single-integer version, mirroring gunrock's rocthrust default. The value
    # only feeds the inline-namespace name and any #if version guards, so a
    # recent, realistic default suffices. 300400 == 3.4.0 (the example in the
    # develop-branch config.hpp comment).
    major, minor, patch = 3, 4, 0
    number = major * 100000 + minor * 100 + patch
    for lib in ("rocprim", "hipcub"):
        LIB = lib.upper()
        for config_hpp in externals.rglob(f"{lib}/config.hpp"):
            try:
                includes_ver = f"{lib}_version.hpp" in config_hpp.read_text(errors="replace")
            except OSError:
                continue
            if not includes_ver:
                continue  # this config.hpp does not pull in the version header
            d = config_hpp.parent
            ver_hpp = d / f"{lib}_version.hpp"
            if _defines_single_int_version(ver_hpp, LIB):
                continue  # already correct (cache restore or a prior run)
            template = d / f"{lib}_version.hpp.in"
            if template.is_file():
                content = template.read_text(errors="replace")
                # The version placeholders use the lowercase lib name; the
                # hipcub CCCL placeholders are uppercase.
                for key, val in (
                    (f"@{lib}_VERSION_NUMBER@", str(number)),
                    (f"@{lib}_VERSION_MAJOR@", str(major)),
                    (f"@{lib}_VERSION_MINOR@", str(minor)),
                    (f"@{lib}_VERSION_PATCH@", str(patch)),
                    ("@HIPCUB_CCCL_VERSION_NUMBER@", "300003"),
                    ("@HIPCUB_CCCL_VERSION_MAJOR@", "3"),
                    ("@HIPCUB_CCCL_VERSION_MINOR@", "0"),
                    ("@HIPCUB_CCCL_VERSION_PATCH@", "3"),
                ):
                    content = content.replace(key, val)
                ver_hpp.write_text(content)
                print(f"generated {lib}_version.hpp from template {template}")
            else:
                stub = (
                    f"#ifndef {LIB}_VERSION_HPP_\n"
                    f"#define {LIB}_VERSION_HPP_\n"
                    f"#define {LIB}_VERSION {number}\n"
                    f"#define {LIB}_VERSION_MAJOR {major}\n"
                    f"#define {LIB}_VERSION_MINOR {minor}\n"
                    f"#define {LIB}_VERSION_PATCH {patch}\n"
                )
                if lib == "hipcub":
                    stub += (
                        "#define HIPCUB_CCCL_VERSION 300003\n"
                        "#define HIPCUB_CCCL_VERSION_MAJOR 3\n"
                        "#define HIPCUB_CCCL_VERSION_MINOR 0\n"
                        "#define HIPCUB_CCCL_VERSION_PATCH 3\n"
                    )
                stub += f"#endif // {LIB}_VERSION_HPP_\n"
                ver_hpp.write_text(stub)
                print(f"generated minimal {lib}_version.hpp stub at {ver_hpp}")


def _configure_hint(backend: str) -> str:
    """Actionable causes for a CMake CONFIGURE failure, per backend.

    Gunrock's configure fetches dependencies from GitHub (FetchContent):
    cxxopts/json/cmake-modules plus cccl (NVIDIA) or a sparse checkout of
    rocm-libraries (AMD, when find_package misses). A network failure or a
    blocked git access dies here, before any compilation.
    """
    if backend == "amd":
        return (
            "Likely causes:\n"
            "  - CMake fetches rocm-libraries (rocThrust/rocPRIM) from GitHub as a\n"
            "    sparse checkout when find_package(rocprim/rocthrust) misses; a\n"
            "    network failure or blocked git access fails the configure here.\n"
            "    Check connectivity, or pre-place the checkout under\n"
            "    deps/gunrock/externals/rocm_libraries-src/.\n"
            "  - A broken or mismatched HIP/ROCm toolkit (hipcc vs ROCm version)."
        )
    return (
        "Likely causes:\n"
        "  - CMake fetches dependencies (cccl, cxxopts, ...) from GitHub;\n"
        "    a network failure or blocked git access fails the configure here.\n"
        "    Check connectivity.\n"
        "  - A broken or mismatched CUDA toolkit (nvcc vs CMake)."
    )


def _build_hint(backend: str) -> str:
    """Actionable causes for a CMake BUILD (compile/link) failure."""
    return (
        "Likely causes:\n"
        f"  - A broken or mismatched {'HIP/ROCm' if backend == 'amd' else 'CUDA'} toolkit.\n"
        "  - Out of memory: a high -j spawns many compiler processes at once;\n"
        "    retry with a lower -j."
    )


def build(args):
    preflight.check_tools(
        {
            "cmake": "gunrock build",
            "patch": "gunrock atomic-fix patch",
            "nvcc" if args.backend == "nvidia" else "hipcc": f"gunrock {args.backend} backend",
        }
    )
    # An uninitialized submodule is an empty dir: without this check the
    # failure surfaces as a cryptic CMake error ("does not appear to contain
    # CMakeLists.txt"), not the obvious cause.
    if not (GUNROCK_PATH / "CMakeLists.txt").exists():
        print(
            f"error: {GUNROCK_PATH} is not a gunrock checkout (no CMakeLists.txt). "
            f"Initialize the submodule first: git submodule update --init deps/gunrock"
        )
        return 1
    if apply_patches() != 0:
        return 1
    if args.backend == "nvidia" and _apply_msvc_stdcxxfs_patch() != 0:
        return 1
    if platform.system() == "Windows" and _apply_win32_lean_and_mean_patch() != 0:
        return 1
    if args.backend == "amd" and _apply_rocm_ref_patch() != 0:
        return 1
    try:
        arch = resolve_arch(args.backend, args.arch)
    except ArchDetectionError as error:
        print(f"error: {error}")
        return 1
    bdir = build_dir(args.backend)
    _purge_stale_build_dir(bdir, args.backend)
    env = os.environ.copy()
    if args.cc:
        env["CC"] = args.cc
    if args.cxx:
        env["CXX"] = args.cxx
    if args.cudacxx:
        env["CUDAHOSTCXX"] = args.cudacxx

    # Backend-specific toolchain checks (fail fast with an actionable error).
    if args.backend == "nvidia":
        if _check_cuda_host_compat(env) != 0:
            return 1
    else:
        _add_rocm_to_prefix_path(env)

    # Gunrock v2.x ("essentials") requires exactly one backend to be ON.
    if args.backend == "nvidia":
        backend_flags = ["-DESSENTIALS_NVIDIA_BACKEND=ON", "-DESSENTIALS_AMD_BACKEND=OFF"]
        arch_flag = f"-DCMAKE_CUDA_ARCHITECTURES={arch}"
    else:
        backend_flags = ["-DESSENTIALS_AMD_BACKEND=ON", "-DESSENTIALS_NVIDIA_BACKEND=OFF"]
        arch_flag = f"-DCMAKE_HIP_ARCHITECTURES={arch}"

    # Unit tests: gunrock defaults to ON for NVIDIA, OFF for AMD.
    if args.tests:
        backend_flags.append(f"-DESSENTIALS_BUILD_TESTS={'ON' if args.tests == 'on' else 'OFF'}")

    # AMD: pin the rocm-libraries checkout to a ref matching the installed
    # ROCm (auto-detected, or --rocm-ref / -DROCM_LIBRARIES_REF override).
    rocm_ref = resolve_rocm_ref(args) if args.backend == "amd" else None

    print(f"Build gunrock ({args.backend} backend) inside {GUNROCK_PATH} directory")
    print(
        f"Using env: CC={env.get('CC')} CXX={env.get('CXX')} CUDAHOSTCXX={env.get('CUDAHOSTCXX')}"
    )
    cmake_cmd = [
        "cmake",
        str(GUNROCK_PATH),
        "-B",
        str(bdir),
        *backend_flags,
        arch_flag,
        # Flatten a multi-config (Windows/VS) build's executables into
        # <bdir>/bin (where the driver looks; gunrock's own
        # EXECUTABLE_OUTPUT_PATH already points there, but the multi-config
        # generator appends /<Config> unless the per-config variants are
        # set). No-op on single-config platforms.
        *config.runtime_output_flatten_args(str(bdir / "bin")),
    ]
    if rocm_ref:
        cmake_cmd.append(f"-DROCM_LIBRARIES_REF={rocm_ref}")
    cmake_cmd.extend(args.extra_cmake)

    # Stage 1: configure. It gets its own failure report because a configure
    # death is almost always a dependency-fetch or toolkit problem, not a
    # compile problem -- the old single "Failed to build gunrock" message
    # gave no way to tell the stages apart.
    rc, tail = _run_streaming(cmake_cmd, env)
    if rc != 0:
        print(f"\nerror: gunrock ({args.backend}) CMake configure failed (exit {rc}).")
        if tail:
            print("Last lines of the configure output:")
            for line in tail:
                print(f"  {line}")
        print(_configure_hint(args.backend))
        return 1

    if args.backend == "amd":
        _ensure_rocm_version_headers()
        if _apply_rocm_nv_if_target_patch() != 0:
            return 1

    # Stage 2: build. --config Release: multi-config generators (Windows/VS)
    # default to Debug, which is wrong for benchmark binaries; a no-op on
    # single-config generators (the build type is fixed at configure).
    build_cmd = (
        ["cmake", "--build", str(bdir), "--config", "Release"]
        + list(itertools.chain(*[["-t", t] for t in GUNROCK_TARGETS]))
        + ["-j", str(args.j)]
    )
    rc, tail = _run_streaming(build_cmd, env)
    if rc != 0:
        print(f"\nerror: gunrock ({args.backend}) build failed (exit {rc}).")
        if tail:
            print("Last lines of the build output:")
            for line in tail:
                print(f"  {line}")
        print(_build_hint(args.backend))
        return 1

    print("Done!")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench build gunrock", description=__doc__)
    parser.add_argument(
        "--j",
        default=config.default_jobs(),
        type=int,
        help="Number of threads used to build (default: nproc)",
    )
    parser.add_argument(
        "--backend",
        default="nvidia",
        choices=["nvidia", "amd"],
        help="GPU backend to build for (nvidia=CUDA, amd=HIP)",
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="Target architecture. NVIDIA: compute cap e.g. 70 (V100), 80 (A100), "
        "121 (Blackwell). AMD: gfx target e.g. gfx90a, gfx90c, gfx942. "
        "Default: auto-detect (nvidia-smi / rocminfo); the build fails with a "
        "clear error when detection is impossible",
    )
    parser.add_argument(
        "--rocm-ref",
        default=None,
        help="rocm-libraries ref to check out (AMD only), e.g. rocm-7.2.4. "
        "Default: auto-detect from the installed ROCm version",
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
    preflight.check_jobs(args.j)
    return build(args)


if __name__ == "__main__":
    exit(main())
