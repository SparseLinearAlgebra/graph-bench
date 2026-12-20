"""Build preflight: verify required executables are on PATH and the
requested build parallelism is sane.

Called before builds/downloads so a missing tool produces one clear,
actionable error instead of a cryptic subprocess failure mid-build.
"""

import os
import re
import shutil
import sys
from pathlib import Path


def missing(tools: dict) -> dict:
    """``tools`` maps tool name -> purpose; returns the subset not on PATH."""
    return {t: why for t, why in tools.items() if shutil.which(t) is None}


def check_tools(tools: dict) -> None:
    """Exit with a clear error listing every missing tool (and why it is needed)."""
    miss = missing(tools)
    if miss:
        print("error: required tool(s) not found on PATH:")
        for t, why in miss.items():
            print(f"  - {t} (needed for {why})")
        sys.exit(1)


# At most one warning per process: orchestrated paths (build all / run)
# check the same -j once at the top level and again inside the lagraph
# subcommand, and the user should see the warning once.
_jobs_warned = False


def check_jobs(jobs: int) -> None:
    """Warn (not fail) when the requested build parallelism is far above the
    CPU count.

    An absurd -j (e.g. 10000) spawns thousands of compiler processes at once
    and can exhaust process/memory limits, OOM-killing the build with a
    confusing 'Killed' error. A soft sanity check, not a cap: the user's
    value is honored, but the risk is flagged before the build starts.
    Warns at most once per process (see _jobs_warned).
    """
    global _jobs_warned
    ncpu = os.cpu_count() or 4
    limit = max(32, 2 * ncpu)
    if jobs > limit and not _jobs_warned:
        _jobs_warned = True
        print(
            f"warning: -j {jobs} is far above this host's {ncpu} logical CPUs. "
            f"A very high -j spawns many compiler processes at once and can "
            f"OOM-kill the build with a confusing 'Killed' error; consider a "
            f"lower value (e.g. --j {limit})."
        )


def purge_stale_cmake_cache(
    bdir: str | Path, source_dir: str | Path, compiler_key: str | None = None
) -> None:
    """Wipe a CMake build dir whose cache no longer matches reality.

    Two stale-cache failure modes, both of which otherwise surface as a
    cryptic CMake error mid-configure:
    - the source dir moved (the cache's CMAKE_HOME_DIRECTORY points at the
      old path) -- e.g. the repo was copied or the checkout relocated;
    - the cached compiler no longer exists (a toolchain upgrade removed it).

    No-op when the build dir or its CMakeCache.txt is absent, or when the
    cache still matches. Paths are compared normalized (absolute,
    case-folded on case-insensitive filesystems), so a relative source_dir
    matches the absolute path CMake recorded.
    """
    cache = Path(bdir) / "CMakeCache.txt"
    if not cache.is_file():
        return
    try:
        text = cache.read_text(errors="replace")
    except OSError:
        return
    reasons = []
    m = re.search(r"^CMAKE_HOME_DIRECTORY:PATH=(.+)$", text, re.MULTILINE)
    if m:
        cached = m.group(1).strip()
        if _norm(cached) != _norm(source_dir):
            reasons.append(f"cached source dir '{cached}' != actual '{source_dir}'")
    if compiler_key:
        m = re.search(rf"^{re.escape(compiler_key)}:FILEPATH=(.+)$", text, re.MULTILINE)
        if m:
            compiler = m.group(1).strip()
            if compiler and not os.path.exists(compiler):
                reasons.append(f"cached {compiler_key} '{compiler}' no longer exists")
    if reasons:
        print(f"stale build dir {bdir}: {'; '.join(reasons)}; wiping and reconfiguring")
        shutil.rmtree(bdir, ignore_errors=True)


def _norm(p: str | Path) -> str:
    """Normalize a path for comparison: absolute, then case-folded on
    case-insensitive filesystems (Windows/macOS)."""
    return os.path.normcase(os.path.normpath(os.path.abspath(str(p))))
