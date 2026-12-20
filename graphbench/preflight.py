"""Build preflight: verify required executables are on PATH and the
requested build parallelism is sane.

Called before builds/downloads so a missing tool produces one clear,
actionable error instead of a cryptic subprocess failure mid-build.
"""

import os
import shutil
import sys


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
