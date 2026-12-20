"""``graphbench build`` (no subcommand): build every tool this host can build.

Auto-detects what to build:
  * spla    - always (OpenCL; needs cmake)
  * gunrock - for EACH detected GPU compiler toolkit: nvcc -> nvidia
    backend, hipcc -> amd backend; when both are present (as on the
    self-hosted runner) BOTH are built, each into its own build dir
    (needs cmake + patch + the compilers)
  * lagraph - always (needs cmake; GraphBLAS is cloned/built as needed)

Use ``graphbench build <tool>`` to build a single tool explicitly.
"""

import argparse
import shutil
import sys
from types import SimpleNamespace

from . import build_gunrock, build_lagraph, build_spla, config, preflight


def detect_backends() -> list:
    """Gunrock backends buildable on this host, from the compiler toolkits."""
    backends = []
    if shutil.which("nvcc"):
        backends.append("nvidia")
    if shutil.which("hipcc"):
        backends.append("amd")
    return backends


def _build_tool(name: str, fn) -> int:
    """Best-effort wrapper: a tool that fails to build FOR ANY REASON (patch
    application, CMake configure, the build itself, or an unexpected
    exception such as a failed git clone) is reported and skipped, not
    fatal -- `build all` continues with the remaining tools (per
    AGENTS.md). Returns a non-zero rc on failure."""
    try:
        return fn() or 0
    except (
        SystemExit,
        Exception,
    ) as e:  # best-effort by design; KeyboardInterrupt still propagates
        # Collapse newlines: a caught SystemExit can carry a multi-line
        # message (e.g. install_graphblas's), and the WARNING stays one line.
        reason = " ".join(str(e).split()) or type(e).__name__
        print(f"WARNING: {name} failed to build: {reason} -- continuing")
        return 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="graphbench build", description=__doc__)
    ap.add_argument(
        "--tool",
        default="all",
        choices=["all", "spla", "gunrock", "lagraph"],
        help="Restrict to a single tool (default: auto-detect all buildable)",
    )
    ap.add_argument(
        "--j",
        default=config.default_jobs(),
        type=int,
        help="Number of threads used to build (default: nproc)",
    )
    ap.add_argument(
        "--backend",
        default=None,
        choices=["nvidia", "amd"],
        help="gunrock backend (default: auto-detect from nvcc/hipcc)",
    )
    ap.add_argument("--arch", default=None, help="gunrock target arch (default: auto-detect)")
    ap.add_argument(
        "--rocm-ref",
        default=None,
        help="rocm-libraries ref for the gunrock AMD build, e.g. rocm-7.2.4 "
        "(default: auto-detect from the installed ROCm version)",
    )
    args = ap.parse_args(argv)
    preflight.check_jobs(args.j)

    tools = ["spla", "gunrock", "lagraph"] if args.tool == "all" else [args.tool]
    backends = [args.backend] if args.backend else detect_backends()

    # Preflight for everything we are about to build (clear errors up front).
    # Deliberately fail-fast (unlike `run`'s best-effort skip): `build` is an
    # explicit build command, so a missing toolchain is a hard error here.
    needed = {"cmake": "all builds"}
    if "gunrock" in tools:
        needed["patch"] = "gunrock atomic-fix patch"
        for b in backends:
            needed["nvcc" if b == "nvidia" else "hipcc"] = f"gunrock {b} backend"
    preflight.check_tools(needed)

    rc = 0
    if "spla" in tools:
        rc |= _build_tool("spla", lambda: build_spla.build(SimpleNamespace(j=args.j)))
    if "gunrock" in tools:
        if not backends:
            print(
                "gunrock: no nvcc/hipcc on PATH; skipping (install a CUDA/HIP toolkit to build it)"
            )
        else:
            for b in backends:
                rc |= _build_tool(
                    f"gunrock ({b})",
                    lambda b=b: build_gunrock.build(
                        SimpleNamespace(
                            backend=b,
                            arch=args.arch,
                            j=args.j,
                            cc=None,
                            cxx=None,
                            cudacxx=None,
                            tests=None,
                            extra_cmake=[],
                            rocm_ref=args.rocm_ref,
                        )
                    ),
                )
    if "lagraph" in tools:
        rc |= _build_tool("lagraph", lambda: build_lagraph.main(["--j", str(args.j)]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
