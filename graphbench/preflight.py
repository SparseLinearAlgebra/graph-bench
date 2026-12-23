"""Toolchain preflight: verify required executables are on PATH.

Called before builds/downloads so a missing tool produces one clear,
actionable error instead of a cryptic subprocess failure mid-build.
"""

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
