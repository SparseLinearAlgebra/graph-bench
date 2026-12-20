# Building tools

`graphbench build` (no subcommand) builds **every tool this host can build**,
auto-detecting what is possible:

```shell
python3 -m graphbench build                 # everything buildable here
python3 -m graphbench build --tool spla     # one tool (== build spla)
```

| Tool | Always? | Needs |
|:-----|:--------|:------|
| spla | always | `cmake`, an OpenCL ICD at runtime |
| gunrock | per detected toolkit | `cmake`, `patch`, `nvcc` (nvidia) and/or `hipcc` (amd) |
| lagraph | always | `cmake`, a C compiler (GraphBLAS is cloned + built as needed) |

A host with neither `nvcc` nor `hipcc` simply skips gunrock (with a message);
nothing fails.

## Preflight checks

Before building, `graphbench` checks the executables each build needs
(spla: `cmake`; gunrock: `cmake` + `patch` + `nvcc` or `hipcc`)
and exits with one clear, actionable error listing **all** missing tools
and why each is needed — instead of a cryptic subprocess failure
mid-build. The LAGraph build has no preflight: it needs `cmake` and a C
compiler, but a missing compiler surfaces later as a GraphBLAS build
failure. `run` only preflights for the tools it actually still has to
build (a tool whose binaries already exist is skipped, along with its
requirements).

## spla

```shell
python3 -m graphbench build spla [--j N]
```

Builds the pinned spla submodule (`deps/spla`) with cmake (the platform's
default generator) into `deps/spla/build/`. The four algorithm examples
(`bfs`, `sssp`, `pr`, `tc`) and the `opencl_enum` device-enumeration tool
land in `deps/spla/build/`. On Windows (multi-config Visual Studio
generator) the build passes per-config `CMAKE_RUNTIME_OUTPUT_DIRECTORY` flags
so the examples and the `spla` DLL land there flat, as on Linux.

## gunrock — dual backend

```shell
python3 -m graphbench build gunrock [--backend nvidia|amd] [--arch ARCH]
                                     [--j N] [--tests on|off]
                                     [--cc C] [--cxx CXX] [--cudacxx CXX]
                                     [--extra-cmake -DFOO=bar ...]
```

Gunrock v2.x ("essentials") builds for **exactly one backend at a time**, so
the build is per-backend:

- `graphbench build` (and `run`) build gunrock **for each detected toolkit**:
  `nvcc` → nvidia, `hipcc` → amd, and **both** when both are present (as on
  the self-hosted runner) — one build each.
- `graphbench build gunrock` with no `--backend` defaults to nvidia; pass
  `--backend amd` for HIP.

Each backend builds into its own directory, `deps/gunrock/build-<backend>/`
— the same place the drivers and `verify` look, so there is no manual
rename step.

**Arch auto-detection:** nvidia → highest compute capability from
`nvidia-smi` (e.g. `61` for a GT 1030, `121` for Blackwell `sm_121`); amd →
first `gfx*` target from `rocminfo` (e.g. `gfx1031`). When detection is
impossible and no `--arch` is given, the build **fails with a clear error**
rather than guessing an arch — a guessed arch compiles but cannot run on a
newer GPU (no forward compatibility). Pass `--arch` to set it explicitly
(e.g. `--arch 70` on a GPU-less build box).

The build automatically applies
[`patches/gunrock-v2.2.0-atomic-fix.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/gunrock-v2.2.0-atomic-fix.patch)
(both backends),
[`patches/gunrock-msvc-stdcxxfs.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/gunrock-msvc-stdcxxfs.patch)
(NVIDIA backend),
[`patches/gunrock-win32-lean-and-mean.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/gunrock-win32-lean-and-mean.patch)
(Windows), and, for the AMD backend,
[`patches/gunrock-rocm-libraries-ref.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/gunrock-rocm-libraries-ref.patch)
and
[`patches/rocm-libraries-hip-nv-if-target.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/rocm-libraries-hip-nv-if-target.patch)
(all idempotent) — see [Patches](#patches).

## lagraph

```shell
python3 -m graphbench build lagraph [--j N] [--force_rebuild_lg] [--force_rebuild_gb]
```

Builds LAGraph against SuiteSparse:GraphBLAS. By default GraphBLAS is
cloned into `deps/graphblas` (the pinned submodule) and built there; the
LAGraph demos land in `deps/lagraph/build_git/src/benchmark/`. Alternative
GraphBLAS sources exist for special cases (`--gb_download` for a precompiled
conda-forge tarball, `--gb_include`/`--gb_library` for a local install) —
exactly one of the three may be given.

**Compact GraphBLAS build.** The GraphBLAS configure passes
`-DGRAPHBLAS_COMPACT=ON`, which skips the ~2200 precompiled
FactoryKernels compile units (64% of the tree) in favor of the CPU JIT.
That is safe for this benchmark: the JIT covers the standard semirings the
four algorithms use (bfs/sssp/pr/tc), and the trade-off is roughly halving
the GraphBLAS compile phase on small hosts.

**CMake cache gotcha:** the CMake cache encodes the source directory. If the
tree moves, `rm -f CMakeCache.txt` in the build dir before reconfiguring.

**Windows:** the build drives GraphBLAS and LAGraph with
`cmake --build --config Release` (generator-agnostic — Unix Makefiles, MinGW
Makefiles, or Visual Studio) and passes per-config
`CMAKE_RUNTIME_OUTPUT_DIRECTORY` flags so the demos land in
`deps/lagraph/build_git/src/benchmark/` flat, as on Linux (the multi-config VS
generator would otherwise nest them under `<dir>/<Config>/`). It also stages
the DLLs the demos link against (`lagraph`, `lagraphx`, `lagraphtest`,
`graphblas`) next to the demos: Windows has no build-tree RPATH, and the
LAGraph DLLs are emitted to `build_git/dlls/` by the submodule's CMake.

## Patches

The `deps/*` submodules are pinned at upstream commits and are **never
modified in place**; all local changes live in
[`patches/`](https://github.com/SparseLinearAlgebra/graph-bench/tree/main/patches):

| Patch | Purpose | Applied |
|:------|:--------|:--------|
| `gunrock-v2.2.0-atomic-fix.patch` | Bug fix: gunrock v2.2.0 atomic-add loses the CUDA path | automatically by `graphbench build gunrock` |
| `gunrock-msvc-stdcxxfs.patch` | MSVC compat: guards the NVIDIA branch's `-lstdc++fs` link item (unguarded in v2.2.0), which fails the MSVC link with `LNK1181` | automatically by `graphbench build gunrock` (NVIDIA backend) |
| `gunrock-win32-lean-and-mean.patch` | MSVC compat: defines `WIN32_LEAN_AND_MEAN` so `windows.h` omits the legacy `winsock.h`, which otherwise conflicts with the `WinSock2.h` that `sysinfo.hxx` includes (a `winsock.h`/`WinSock2.h` redeclaration error) | automatically by `graphbench build gunrock` (Windows) |
| `gunrock-rocm-libraries-ref.patch` | ROCm compat: pins the rocm-libraries sparse-checkout to a release matching the installed ROCm | automatically by `graphbench build gunrock` (AMD backend) |
| `rocm-libraries-hip-nv-if-target.patch` | ROCm compat: fixes rocthrust's `NV_IF_TARGET` host/device dispatch, which the system CCCL mis-routes to host-only under clang-based HIP (see [Troubleshooting](troubleshooting.md#amdgunrock-rocm-build-failure)) | automatically by `graphbench build gunrock` (AMD backend, post-configure) |
| `spla-opencl-enum.patch` | Adds the `opencl_enum` device-enumeration tool (links spla's own ICD loader; used by `graphbench opencl`/`bench` to learn spla's authoritative platform/device order) | automatically by `graphbench build spla` |
| `spla-answer-dump.patch` | Verification: spla examples dump their answers | on demand, for verify builds |
| `gunrock-answer-dump.patch` | Verification: gunrock BFS dumps its answer | on demand, for verify builds |
| `lagraph-answer-check.patch` | Verification: enables `LG_CHECK_RESULT=1` + answer dump/check in the LAGraph demos | on demand (e.g. `scripts/lagraph_verify.sh`) |

The gunrock atomic fix matters: v2.2.0 regressed the device-atomic guard in
`include/gunrock/util/math.hxx` from `#ifdef __CUDA_ARCH__` to
`#if __HIP_DEVICE_COMPILE__`, so the NVCC build fell into a host fallback
where `atomic::min/max` never write back — silently breaking BFS/SSSP (no
edges traversed). The patch restores the CUDA path for both backends.

The rocm-libraries ref pin matters for the AMD backend: gunrock's
`cmake/FetchThrustCUB.cmake` sparse-checks-out the `ROCm/rocm-libraries`
monorepo at `develop`, which tracks a *newer* ROCm than the one installed and
fails to compile against older runtimes (it uses `__hip_assert` and bfloat16
operators absent in ROCm 6.4). The patch pins the checkout to a release tag
matching the installed ROCm and drops the "reuse existing clone" guard so a
stale `develop` checkout in a persistent self-hosted runner workspace is
corrected on the next build.

The ref is **auto-detected** from the installed ROCm version (read from
`<rocm>/.info/version`, falling back to a versioned install-dir name such as
`/opt/rocm-7.2.4`) and passed as `-DROCM_LIBRARIES_REF=rocm-<version>`.
Override it with `--rocm-ref=<ref>` (on `graphbench run`, `graphbench build`,
or `graphbench build gunrock`) or `-DROCM_LIBRARIES_REF=<ref>` via
`--extra-cmake`. Note that `ROCm/rocm-libraries` only publishes `rocm-7.x`
release tags, so a ROCm 6.x install gets a warning that the auto-detected tag
may not exist — pick a known-good ref with `--rocm-ref` in that case.
