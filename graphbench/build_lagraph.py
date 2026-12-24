"""Build LAGraph against SuiteSparse:GraphBLAS.

By default GraphBLAS is cloned into deps/graphblas and built there with
-DGRAPHBLAS_COMPACT=ON (the CPU JIT instead of the ~2200 precompiled
FactoryKernels units -- safe for the standard semirings the benchmarks
use, and roughly halves the compile phase on small hosts). The four
benchmark demos land in deps/lagraph/build_git/src/benchmark/. Alternative
GraphBLAS sources: --gb_download (precompiled conda-forge tarball,
x86-64 only) or --gb_include/--gb_library (a local install); exactly one of
the three may be given.
"""

import argparse
import http.client
import os
import platform
import shutil
import subprocess
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from . import config, preflight

DEFAULT_GRB_VERSION = "10.5.3"
DEFAULT_CONDA_GRB_PACKAGE_HASH = {"macos": "h4a89273", "windows": "h0e60522", "linux": "h9c3ff4c"}[
    config.SYSTEM
]
CONDA_PLATFORM = {"macos": "osx-64", "windows": "win-64", "linux": "linux-64"}[config.SYSTEM]
LAGRAPH_TARGETS = [
    "bfs_demo" + config.EXECUTABLE_EXT,
    "tc_demo" + config.EXECUTABLE_EXT,
    "gappagerank_demo" + config.EXECUTABLE_EXT,
    "sssp_demo" + config.EXECUTABLE_EXT,
]
SUITESPARSE_GITHUB = "https://github.com/DrTimothyAldenDavis/GraphBLAS"
SUITESPRSE_BRANCH = "v10.5.3"
SUITESPRSE_PATH = config.DEPS / "graphblas"
# Keeps sssp_demo in FP64 instead of force-casting the matrix to INT32
# (which truncated float weights). Applied at build time, idempotently.
LAGRAPH_SSSP_FP64_PATCH = config.ROOT / "patches" / "lagraph-sssp-fp64.patch"
_SSSP_FP64_MARKER = "false, false, false, GrB_FP64, false, argc, argv"
# Seconds per socket operation for the prebuilt-tarball download: a stalled
# connection must raise (not wedge the build forever), like download.fetch.
GRB_FETCH_TIMEOUT = 60


def check_paths_exist(paths: list[str]) -> bool:
    return sum(map(lambda p: not os.path.exists(p), paths)) == 0


def _source_head(src_dir: str) -> str | None:
    """The source dir's git HEAD (full SHA), or None when it is not a git
    repo (e.g. a tarball transfer) or git fails."""
    try:
        out = subprocess.check_output(
            ["git", "-C", src_dir, "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
    except Exception:
        return None
    return out.decode("ascii").strip()


def _gb_library_candidates(gb_build: str) -> list[str]:
    """Candidate paths of the built GraphBLAS shared library.

    The Makefiles/Ninja/MinGW generators name it libgraphblas.<ext>; the MSVC
    generator drops the 'lib' prefix (graphblas.dll), so on Windows both are
    accepted (the default VS generator works too).
    """
    names = ["libgraphblas" + config.LIBRARY_EXT]
    if config.SYSTEM == "windows":
        names.append("graphblas" + config.LIBRARY_EXT)
    return [os.path.join(gb_build, name) for name in names]


# The shared libraries the benchmark demos link against (see
# deps/lagraph/src/benchmark/CMakeLists.txt). On Windows each is a DLL the
# demo must find at startup; the names cover both the MSVC spelling
# (lagraph.dll) and the MinGW/GNU spelling (liblagraph.dll).
_DEMO_DLL_NAMES = {
    "lagraph.dll",
    "liblagraph.dll",
    "lagraphx.dll",
    "liblagraphx.dll",
    "lagraphtest.dll",
    "liblagraphtest.dll",
}


def _stage_dlls_for_demos(lagraph_build_dir: str, graphblas_library: str, targets_dir: str) -> None:
    """Copy the DLLs the demos link against next to the demo executables.

    Windows has no build-tree RPATH: a demo started from its own directory
    only finds DLLs there (then system directories, then PATH). The LAGraph,
    LAGraphX and lagraphtest DLLs are emitted to <build>/dlls (a target-level
    RUNTIME_OUTPUT_DIRECTORY in the submodule's CMake, which the per-config
    flatten flags cannot override) and graphblas.dll to the GraphBLAS build
    root, so without this copy the demos fail to start with
    "'<dll>' was not found". No-op off Windows, where the .so/.dylib are
    found via the build-tree RPATH CMake sets by default.

    Idempotent across repeated builds: targets_dir is pruned from the walk,
    so DLLs a previous run staged there are not re-copied (copying src == dst
    would raise SameFileError).
    """
    if config.SYSTEM != "windows":
        return

    staged: list[str] = []

    def stage(src: str) -> None:
        shutil.copy2(src, os.path.join(targets_dir, os.path.basename(src)))
        staged.append(os.path.basename(src))

    # The three LAGraph DLLs: locate them anywhere in the build tree except
    # targets_dir (see above). When both configs were ever built
    # (dlls/Debug + dlls/Release), prefer the Release copy - the build is
    # --config Release, so that is the one the demos were linked against.
    candidates: dict[str, list[str]] = {}
    targets_norm = os.path.normpath(targets_dir)
    for dirpath, dirnames, filenames in os.walk(lagraph_build_dir):
        if os.path.normpath(dirpath) == targets_norm:
            dirnames[:] = []  # prune targets_dir (and everything under it)
            continue
        for name in filenames:
            if name.lower() in _DEMO_DLL_NAMES:
                candidates.setdefault(name.lower(), []).append(os.path.join(dirpath, name))

    for name in sorted(candidates):
        paths = candidates[name]
        release = [p for p in paths if "release" in p.lower()]
        stage(release[0] if release else paths[0])

    if not candidates:
        print(
            f"WARNING: no LAGraph DLLs (lagraph/lagraphx/lagraphtest) found under "
            f"{lagraph_build_dir} to stage next to the demos in {targets_dir}; "
            f"the demos will fail to start on Windows ('<dll>' was not found) "
            f"unless the DLLs are reachable another way (e.g. via PATH)."
        )

    # graphblas.dll: the built library itself, when it is a DLL (a static
    # GraphBLAS needs no staging).
    if graphblas_library.lower().endswith(".dll"):
        stage(graphblas_library)

    if staged:
        print(f"Staged DLLs next to the demos in {targets_dir}: {', '.join(sorted(staged))}")


def build_graphblas(
    output_directory: str, env_vars: dict[str, str], jobs: int, force_rebuild: bool
) -> tuple[str, str]:
    if not os.path.exists(output_directory):
        os.makedirs(output_directory)

    gb_include = os.path.join(output_directory, "Include")
    gb_build = os.path.join(output_directory, "build")

    # A relocated checkout leaves the cache's CMAKE_HOME_DIRECTORY pointing at
    # the old path (cryptic CMake error); a toolchain upgrade can remove the
    # cached compiler. Delete the stale cache so any reconfigure (missing
    # library, forced rebuild) starts clean.
    preflight.purge_stale_cmake_cache(gb_build, output_directory, compiler_key="CMAKE_CXX_COMPILER")

    def _find_gb_library() -> str | None:
        for candidate in _gb_library_candidates(gb_build):
            if os.path.exists(candidate):
                return candidate
        return None

    gb_library = _find_gb_library()

    # After a dependabot bump, actions/checkout's submodule reset restores
    # the TRACKED sources (including Include/GraphBLAS.h) to the new version,
    # but the GENERATED build outputs (the rest of Include/,
    # build/libgraphblas.so) are untracked and survive the reset -- a plain
    # "outputs exist" skip would then compile the demos against the OLD .so
    # with the NEW headers. The marker (also untracked, so it survives the
    # reset) records the source HEAD the build was made from; a mismatch
    # forces a rebuild. Non-git source dirs (tarball transfers) have no HEAD:
    # the plain already-built check stands.
    marker = os.path.join(gb_build, "graphblas-source-head")
    current_head = _source_head(output_directory)
    if current_head is not None:
        try:
            # An empty marker (interrupted write) means "unknown", not a
            # mismatch: treat it as absent instead of forcing a spurious
            # rebuild.
            recorded_head = Path(marker).read_text().strip() or None
        except OSError:
            recorded_head = None
        if recorded_head is not None and recorded_head != current_head:
            print(
                f"GraphBLAS source moved ({recorded_head[:12]} -> {current_head[:12]}); rebuilding"
            )
            force_rebuild = True

    if os.path.exists(gb_include) and gb_library is not None and not force_rebuild:
        print(f"GraphBLAS already built: include: `{gb_include}`, library: `{gb_library}`")
        return gb_include, gb_library

    gb_cloned = check_paths_exist([gb_include])

    if not gb_cloned:
        print(f"Cloning GraphBLAS from {SUITESPARSE_GITHUB} to the {output_directory}")
        subprocess.check_call(["git", "clone", "--recursive", SUITESPARSE_GITHUB, output_directory])

        # Machine-readable branch name. Parsing `git status`'s human-readable
        # first line ("On branch X") breaks on localized git output, a
        # detached HEAD ("HEAD detached at ..." -> wrong token), or any format
        # drift. A detached HEAD reports "HEAD", which is != the branch and so
        # triggers the checkout below.
        gb_current_branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=output_directory
            )
            .decode("ascii")
            .strip()
        )

        if gb_current_branch != SUITESPRSE_BRANCH:
            print(f"Checking out branch {SUITESPRSE_BRANCH}")
            subprocess.check_call(["git", "checkout", SUITESPRSE_BRANCH], cwd=output_directory)
        else:
            print(f"On the branch {SUITESPRSE_BRANCH}")
    else:
        print(f"GraphBLAS is already cloned to the {output_directory}")

    print(f"Building GraphBLAS in the {gb_build}")

    # The build dir is a git-tracked placeholder in the GraphBLAS repo, but it
    # is absent in tarball transfers (which exclude */build) - create it.
    os.makedirs(gb_build, exist_ok=True)

    env = os.environ.copy()
    for env_var, env_value in env_vars.items():
        env[env_var] = env_value

    # GRAPHBLAS_COMPACT=ON skips the ~2200 FactoryKernels/*.c compile units
    # (64% of the tree) in favor of the CPU JIT, which covers the standard
    # semirings our benchmarks use (bfs/sssp/pr/tc). Roughly halves the
    # GraphBLAS compile phase on small hosts.
    subprocess.check_call(
        ["cmake", "..", "-DGRAPHBLAS_COMPACT=ON", *config.runtime_output_flatten_args(gb_build)],
        cwd=gb_build,
        env=env,
    )
    parallel_arg = []
    if jobs != 0:
        parallel_arg.append(f"--parallel={jobs}")

    # cmake --build (not a bare `make`): generator-agnostic, so the build
    # works with whatever generator CMake picked (Unix Makefiles on Linux,
    # MinGW Makefiles on the Windows CI, Visual Studio on a Windows dev box).
    # --config Release: multi-config generators default to Debug, which is
    # wrong for benchmark binaries; a no-op on single-config generators.
    subprocess.check_call(
        ["cmake", "--build", ".", "--config", "Release"] + parallel_arg, cwd=gb_build, env=env
    )

    gb_library = _find_gb_library()
    if gb_library is None:
        raise Exception(f"GraphBLAS library was not found in the {gb_build}")

    # Record what this build was made from (a fresh clone was not a git repo
    # when probed above, so re-probe before giving up on the marker).
    if current_head is None:
        current_head = _source_head(output_directory)
    if current_head is not None:
        Path(marker).write_text(current_head + "\n")

    print(f"Successfully built GraphBLAS: {gb_library}")

    return gb_include, gb_library


def validate_graphblas(gb_include, gb_library):
    if not check_paths_exist([gb_library]):
        raise Exception(f"This GraphBLAS library does not exist: {gb_library}")
    if not check_paths_exist([gb_include]):
        raise Exception(f"This GraphBLAS include path does not exist: {gb_include}")

    return gb_include, gb_library


def install_graphblas(grb_url: str, output_directory: str, ignore_cached: bool) -> tuple[str, str]:
    graphblas_include = os.path.join(output_directory, "include")
    graphblas_library = os.path.join(output_directory, "lib", "libgraphblas" + config.LIBRARY_EXT)

    if not os.path.exists(output_directory):
        os.makedirs(output_directory)
    elif not ignore_cached:
        if check_paths_exist([graphblas_include, graphblas_library]):
            print(f"GraphBLAS is already installed in the {output_directory}")
            return graphblas_include, graphblas_library

    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.11 (KHTML, like Gecko) Chrome/23.0.1271.64 Safari/537.11",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Charset": "ISO-8859-1,utf-8;q=0.7,*;q=0.3",
        "Accept-Encoding": "none",
        "Accept-Language": "en-US,en;q=0.8",
        "Connection": "keep-alive",
    }

    grb_download_req = urllib.request.Request(grb_url, headers=headers)
    gb_archive_path = os.path.join(output_directory, "archive")
    print(f"Downloading graphblas: {grb_url}")
    try:
        with urllib.request.urlopen(grb_download_req, timeout=GRB_FETCH_TIMEOUT) as graphblas_tar:
            content = graphblas_tar.read()
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        raise SystemExit(
            f"error: failed to download GraphBLAS from {grb_url}: {e}\n"
            "Looks like a network failure. Offline options:\n"
            "  - use the source build instead: graphbench build lagraph (default --gb_build)\n"
            "  - point --gb_include/--gb_library at a local GraphBLAS install"
        ) from e
    try:
        with open(gb_archive_path, "wb") as dest_file:
            dest_file.write(content)
    except OSError as e:
        raise SystemExit(
            f"error: failed to write the GraphBLAS archive to {gb_archive_path}: {e}\n"
            "Check that the disk has enough free space and the directory is writable."
        ) from e
    print(f"Graphblas archive is downloaded: {gb_archive_path}")
    try:
        with tarfile.open(gb_archive_path, "r:bz2") as gb_unarchived:
            gb_unarchived.extractall(output_directory)
    except ImportError as e:
        # Missing bz2 support (minimal systems), not a bad archive.
        try:
            os.remove(gb_archive_path)
        except OSError:
            pass
        raise SystemExit(
            f"error: failed to unpack the GraphBLAS archive {gb_archive_path}: {e}\n"
            "The prebuilt tarball is bzip2-compressed; install bzip2 support for "
            "Python (e.g. 'apt install libbz2-dev' / 'brew install bzip2'), or use "
            "the source build instead: graphbench build lagraph (default --gb_build)."
        ) from e
    except (OSError, tarfile.TarError) as e:
        # A corrupt/truncated archive (bad download), not a missing codec.
        try:
            os.remove(gb_archive_path)
        except OSError:
            pass
        raise SystemExit(
            f"error: failed to unpack the GraphBLAS archive {gb_archive_path}: {e}\n"
            "The archive appears corrupt or truncated. Re-download it (delete "
            f"{gb_archive_path} if it remains), or use the source build instead: "
            "graphbench build lagraph (default --gb_build)."
        ) from e
    print(f"Graphblas is unarchived: {output_directory}")
    os.remove(gb_archive_path)
    if not check_paths_exist([graphblas_include, graphblas_library]):
        raise SystemExit(
            f"error: the GraphBLAS archive did not produce the expected layout "
            f"(missing {graphblas_include} or {graphblas_library}); --grb_url may "
            f"point at a different package layout. Use the source build instead "
            f"(default --gb_build) or point --gb_include/--gb_library at a local "
            f"install."
        )
    return graphblas_include, graphblas_library


def _apply_sssp_fp64_patch(lagraph_root: str) -> str:
    """Apply the sssp_demo FP64 patch (idempotent).

    Returns "applied" (newly applied), "already" (was present), or
    "failed". Callers must rebuild when it returns "applied": the
    already-built shortcut below keys off file existence only.
    """
    demo = os.path.join(lagraph_root, "src", "benchmark", "sssp_demo.c")
    if not os.path.exists(demo):
        print(f"WARNING: {demo} not found; skipping sssp-fp64 patch")
        return "already"
    if _SSSP_FP64_MARKER in open(demo).read():
        print("sssp-fp64 patch already applied; skipping")
        return "already"
    if not LAGRAPH_SSSP_FP64_PATCH.exists():
        print(f"ERROR: patch not found: {LAGRAPH_SSSP_FP64_PATCH}")
        return "failed"
    print(f"Applying {LAGRAPH_SSSP_FP64_PATCH.name} to lagraph...")
    result = subprocess.run(
        ["patch", "-p1", "--forward", "-i", str(LAGRAPH_SSSP_FP64_PATCH)],
        cwd=lagraph_root,
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1):
        print("Failed to apply sssp-fp64 patch:")
        print(result.stdout)
        print(result.stderr)
        return "failed"
    print("sssp-fp64 patch applied")
    return "applied"


def build_lagraph(
    graphblas_include: str,
    graphblas_library: str,
    lagraph_root: str,
    env_vars: dict[str, str],
    jobs: int,
    gb_method: str,
    force_rebuild: bool,
) -> None:
    graphblas_include = os.path.abspath(graphblas_include)
    graphblas_library = os.path.abspath(graphblas_library)
    lagraph_root = os.path.abspath(lagraph_root)
    patch_state = _apply_sssp_fp64_patch(lagraph_root)
    if patch_state == "failed":
        raise SystemExit(1)
    if patch_state == "applied":
        # Sources changed under existing binaries; bypass the
        # existence-only already-built shortcut below.
        force_rebuild = True

    # Named config_summary (not config): a local `config` would shadow the
    # module import used below for the flatten flags.
    config_summary = {
        "GraphBLAS include": graphblas_include,
        "GraphBLAS library": graphblas_library,
        "LaGraph root     ": lagraph_root,
    }

    print(
        "Building LaGraph with configuration:",
        "\n".join(map(lambda kv: f"{kv[0]}: `{kv[1]}`", config_summary.items())),
        sep="\n",
    )

    lagraph_build_dir = os.path.join(lagraph_root, "build_" + gb_method)

    # Same stale-cache protection as build_graphblas: a relocated checkout or
    # a toolchain upgrade invalidates the cache, so any reconfigure (missing
    # targets, forced rebuild) starts clean.
    preflight.purge_stale_cmake_cache(
        lagraph_build_dir, lagraph_root, compiler_key="CMAKE_CXX_COMPILER"
    )

    targets_dir = os.path.join(lagraph_build_dir, "src", "benchmark")
    targets_paths = list(map(lambda t: os.path.join(targets_dir, t), LAGRAPH_TARGETS))

    all_targets_str = "\t" + "\n\t".join(targets_paths)

    if not force_rebuild and check_paths_exist(targets_paths):
        print(f"All targets are already built:\n{all_targets_str}")
        _stage_dlls_for_demos(lagraph_build_dir, graphblas_library, targets_dir)
        return

    if not os.path.exists(lagraph_build_dir):
        os.makedirs(lagraph_build_dir)

    env_vars["GRAPHBLAS_INCLUDE_DIR"] = graphblas_include
    env_vars["GRAPHBLAS_LIBRARY"] = graphblas_library

    env = os.environ.copy()
    for env_var, env_value in env_vars.items():
        env[env_var] = env_value

    subprocess.check_call(
        [
            "cmake",
            "..",
            f"-DGRAPHBLAS_INCLUDE_DIR={graphblas_include}",
            f"-DGRAPHBLAS_LIBRARY={graphblas_library}",
            # Flatten a multi-config (Windows/VS) build's executables into the
            # demos dir (where the driver/verify look; the default multi-config
            # layout would be <dir>/<Config>/). No-op on single-config
            # platforms.
            *config.runtime_output_flatten_args(targets_dir),
        ],
        cwd=lagraph_build_dir,
        env=env,
    )

    parallel_arg = []
    if jobs != 0:
        parallel_arg.append(f"--parallel={jobs}")

    # cmake --build (not a bare `make`): generator-agnostic, so the build
    # works with whatever generator CMake picked (Unix Makefiles on Linux,
    # MinGW Makefiles on the Windows CI, Visual Studio on a Windows dev box).
    # --config Release: multi-config generators default to Debug, which is
    # wrong for benchmark binaries; a no-op on single-config generators.
    subprocess.check_call(
        ["cmake", "--build", ".", "--config", "Release"] + parallel_arg, cwd=lagraph_build_dir
    )

    if not check_paths_exist(targets_paths):
        raise Exception(
            f"All of the following targets were expected to build, but some did not: {all_targets_str}"
        )

    _stage_dlls_for_demos(lagraph_build_dir, graphblas_library, targets_dir)

    print(f"Successfully built LaGraph:\n{all_targets_str}")


def clear_empty_vals(d: dict) -> dict:
    return dict(filter(lambda i: i[1] is not None, d.items()))


def warn_if_prebuilt_unsupported() -> bool:
    """Loudly warn when --gb_download is used on a non-x86-64 machine.

    The prebuilt conda-forge GraphBLAS tarball is x86-64-only
    (CONDA_PLATFORM), so on e.g. aarch64/arm64 it fails to link or run. The
    warning is impossible to miss but does not stop the build: an informed
    user can still proceed. The default source build (--gb_build) works on
    any architecture. Returns True when the warning was emitted.
    """
    machine = platform.machine()
    if machine.lower() in ("x86_64", "amd64"):
        return False
    print(
        f"WARNING: --gb_download fetches a prebuilt conda-forge GraphBLAS "
        f"tarball for x86-64 ({CONDA_PLATFORM}), which cannot link or run on "
        f"this {machine} machine. Use the default source build (--gb_build) "
        f"instead. Continuing anyway because --gb_download was explicitly "
        f"requested."
    )
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(prog="graphbench build lagraph", description=__doc__)

    parser.add_argument(
        "--j",
        default=config.default_jobs(),
        type=int,
        help="Number of threads used to build (default: nproc; set to 0 to remove this flag)",
        dest="jobs",
    )
    parser.add_argument(
        "--cc",
        default=None,
        help="Path to CC compiler (automatically detected by cmake by default)",
    )
    parser.add_argument(
        "--cxx",
        default=None,
        help="Path to CXX compiler (automatically detected by cmake by default)",
    )
    parser.add_argument(
        "--gb_build",
        default=None,
        help="Clone GraphBLAS to the `gb_build` dir and use this version to build LaGraph "
        "(default: deps/graphblas, the in-repo submodule)",
    )
    parser.add_argument(
        "--gb_download",
        default=None,
        help="GraphBLAS.SuiteSparse download dir. Set if you want to use precompiled "
        "version (x86-64-only tarball; a loud warning is emitted on other "
        "architectures). Or set `gb_include` `gb_library`",
    )
    parser.add_argument("--gb_include", default=None, help="Path to the GraphBLAS headers")
    parser.add_argument(
        "--gb_library",
        default=None,
        help="Path to the GraphBLAS library: libgraphblas.(so|dylib|dll)",
    )
    parser.add_argument(
        "--lg", default=os.path.join(config.DEPS, "lagraph"), help="LaGraph source directory"
    )
    parser.add_argument(
        "--grb_url",
        default=f"https://anaconda.org/conda-forge/graphblas/{DEFAULT_GRB_VERSION}/download/{CONDA_PLATFORM}/graphblas-{DEFAULT_GRB_VERSION}-{DEFAULT_CONDA_GRB_PACKAGE_HASH}_0.tar.bz2",
        help="URL of the precompiled GraphBLAS archive to download (default: conda-forge tarball)",
    )
    parser.add_argument(
        "--ignore_cached_grb",
        action="store_true",
        help="Ignore downloaded GraphBLAS binaries in the `gb_download` dir",
    )
    parser.add_argument("--force_rebuild_lg", action="store_true", help="Rebuild LaGraph")
    parser.add_argument("--force_rebuild_gb", action="store_true", help="Rebuild GraphBLAS")
    args = parser.parse_args(argv)

    if args.jobs < 0:
        raise Exception("`jobs` must be non-negative")
    preflight.check_jobs(args.jobs)

    # No source option at all -> the historical default: a source build in
    # the in-repo submodule (deps/graphblas). The substitution must happen
    # before the exactly-one check below (and every other use of args.gb_build).
    if args.gb_build is None and args.gb_download is None and args.gb_include is None:
        args.gb_build = str(SUITESPRSE_PATH)

    gb_download = args.gb_download is not None
    gb_build = args.gb_build is not None
    gb_use_local = args.gb_include is not None

    if sum([gb_download, gb_build, gb_use_local]) != 1:
        raise Exception(
            "Please choose exactly one option for GraphBLAS: download, build or use local version"
        )

    if gb_use_local and not args.gb_library:
        raise Exception("Set `gb_library` to use local version of GraphBLAS")

    if not os.path.exists(args.lg):
        raise Exception(f"LaGraph path does not exist: {args.lg}")
    # An uninitialized submodule is an existing EMPTY dir: without this check
    # the failure surfaces as a cryptic CMake error ("does not appear to
    # contain CMakeLists.txt"), not the obvious cause. SystemExit (not a bare
    # Exception): the direct CLI path must print a clean one-line error, not
    # a traceback.
    if not os.path.exists(os.path.join(args.lg, "CMakeLists.txt")):
        raise SystemExit(
            f"error: {args.lg} is not a lagraph checkout (no CMakeLists.txt). "
            f"Initialize the submodule first: git submodule update --init deps/lagraph"
        )

    env_vars = clear_empty_vals({"CC": args.cc, "CXX": args.cxx})

    if gb_download:
        warn_if_prebuilt_unsupported()
        gb_method = "conda"
        gb_include_path, gb_library_path = install_graphblas(
            args.grb_url, args.gb_download, args.ignore_cached_grb
        )
    elif gb_build:
        gb_method = "git"
        gb_include_path, gb_library_path = build_graphblas(
            args.gb_build, env_vars, args.jobs, args.force_rebuild_gb
        )
    else:
        gb_method = "local"
        gb_include_path, gb_library_path = validate_graphblas(args.gb_include, args.gb_library)

    build_lagraph(
        gb_include_path,
        gb_library_path,
        args.lg,
        env_vars,
        args.jobs,
        gb_method,
        args.force_rebuild_lg,
    )
    print("Done!")


if __name__ == "__main__":
    main()
