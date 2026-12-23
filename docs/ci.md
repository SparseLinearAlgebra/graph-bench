# CI

Four tracks, in four workflows:

| Workflow | Where | When | What |
|:---------|:------|:-----|:-----|
| [`ci.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/ci.yml) | GitHub-hosted | every PR + push | unit tests (Python 3.10 + 3.15 matrix), lint (ruff check, ruff format, mypy), docs build (`mkdocs build --strict`) |
| [`dashboard.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/dashboard.yml) | GitHub-hosted | PR: validate · push to `main` / manual: deploy | validate `results/`; build the combined site (dashboard at `/`, docs at `/docs/`) and deploy to GitHub Pages |
| [`self-hosted-pipeline.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/self-hosted-pipeline.yml) | **self-hosted** runner (real GPUs) | push to `main` + `dev` + PRs (no path filter) / manual | full-pipeline regression: build all tools (incremental via the persistent workspace) + `graphbench smoke --fresh` against the expected-capability floor |
| [`cross-platform-build.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/cross-platform-build.yml) | GitHub-hosted (Windows + macOS) | push to `main` + `dev` / manual | compile every buildable tool the self-hosted runner can't reach: Windows (spla, gunrock-nvidia, lagraph) + macOS (spla, lagraph) |

All steps run through `uv` with `--locked`, so a stale `uv.lock` fails the
build (complements Dependabot's `uv.lock` tracking).

## Track 1 — GitHub-hosted unit tests

No hardware, no dataset: the test suite is pure-Python characterization tests
of the pipeline logic (fingerprint matching, merge/dedupe, record handling,
CLI dispatch, ...). The docs job runs `mkdocs build --strict`, so broken
links or nav entries fail the PR.

## Track 2 — results validation + Pages deploy

- **PR:** `graphbench validate` on the committed `results/` — a PR that
  breaks the dataset does not merge.
- **push to `main` / `workflow_dispatch`:** render the hub
  (`hub/index.html`) and the dashboard (`dashboard/index.html`), build the
  docs (`mkdocs build --site-dir site/docs`), assemble the combined tree
  (hub at `/`, dashboard at `/dashboard/`, docs at `/docs/`), upload the
  dashboard as an Actions artifact, and deploy the combined site to GitHub
  Pages
  (<https://sparselinearalgebra.github.io/graph-bench/>).

GitHub Pages is configured with *Build and deployment → Source: GitHub
Actions*; the workflow carries the `pages: write` + `id-token: write`
permissions and a `github-pages` environment.

## Track 3 — self-hosted pipeline

The runner is the only machine with the full GPU stack (NVIDIA *and* AMD),
so build + end-to-end pipeline verification happen there; dev machines stay
lean.

- `runs-on: self-hosted` — the runner advertises the generic `self-hosted`
  **label**, not its hostname; matching anything else queues forever.
- Triggers: push to `main` and `dev`, **pull requests**, and manual dispatch
  — **no path filter**, so every push/PR runs the pipeline and the merged /
  integrated state is always validated (not just pushes that happen to touch
  pipeline files). Feature branches are covered by the `pull_request`
  trigger, so they don't double-run on the `push` trigger. Fork PRs can't
  reach self-hosted runners (GitHub restriction); this repo pushes branches
  directly, so every PR is eligible.
- 120-minute timeout. `concurrency` (grouped per `github.ref`,
  `cancel-in-progress: true`): a new push to the same branch cancels the
  superseded run — the runner is a single machine, so stale runs must not
  queue.
- **No build cache:** the runner's workspace is persistent across runs, so
  `graphbench build` is incremental in the steady state (a few minutes). A
  cold build (~30 min) only happens on a fresh/wiped workspace or after a
  submodule bump — acceptable for a single-machine self-hosted runner. The
  build logic is idempotent (graphblas/lagraph skip when their outputs
  exist; spla/gunrock's cmake is a no-op on a consistent tree; both
  patches apply idempotently), so re-runs stay cheap.
- **Toolchain PATH + preflight:** the runner's *ambient* PATH is not a
  reliable CI dependency (the runner snapshots PATH into a `.path` file at
  install, and that snapshot can go stale — see the runner runbook). So the
  workflow declares its own needs: a step prepends `/usr/local/cuda/bin` +
  `/opt/rocm/bin` to `GITHUB_PATH` (skipping missing dirs), and a preflight
  step then checks that `nvcc` and `hipcc` resolve (the capability floor requires
  both gunrock backends), failing fast with an actionable message if not.
- Steps: checkout (with submodules) → set up GPU toolchain PATH → check GPU
  toolchain availability → build all tools → **LAGraph verify-capable
  rebuild** (apply
  [`patches/lagraph-answer-check.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/lagraph-answer-check.patch),
  drop the stale CMake cache, rebuild the four benchmark demos — the floor
  requires lagraph verify-PASS) → **clean stale smoke results**
  (`rm -f results/smoke_*.jsonl` — the file is gitignored but *persists* on
  the self-hosted runner, so without this the 2nd run would resume from the
  1st) → `graphbench smoke --fresh`.

### The capability floor

`metafiles/smoke_expectations.json` declares the (tool, device) pairs the
runner is expected to support — currently six cells: spla on `gt1030` +
`rx6750xt` + `pocl-cpu`, gunrock on `gt1030` + `rx6750xt`, lagraph on
`host-cpu` — plus the tiny graph set (`synth1k`, `synth10k`). Every floor
cell must produce **ok-timings AND verify-PASS**; non-floor cells are
informational (warn-skip), so a partially capable machine degrades gracefully
instead of failing. Runner hardware changes are a **data change** in that
file, not a code change.

To add a (tool, device) pair to the floor: add `{"tool": ..., "device": ...}`
to the `floor` list in `metafiles/smoke_expectations.json` and commit.

### The runner's registry entry + OpenCL bootstrap

The runner is a curated host in the registry:
`i7-4790-gt1030-rx6750xt` in `results/hosts.json`, so the pipeline run resolves
to it by fingerprint instead of auto-registering a throwaway entry.

Its `opencl` platform/device indices are **deliberately absent** from the
committed entry: spla's ICD-loader ordering (see
[Verifying correctness](verifying.md#opencl-index-stability)) can only be
learned by running spla on the box. The first `graphbench smoke` run on the
runner **bootstraps** the mapping — it enumerates the devices as spla sees
them, fills in the missing indices (identity-grade name matching; refuses to
guess on ambiguity), and persists them to the local `hosts.json`. The CI
working copy is discarded, so the committed registry is only updated when
someone commits the post-bootstrap file. Until then, the spla cells are
simply unavailable on that host (and the floor would fail — bootstrap first).

## Track 4 — cross-platform build matrix

The self-hosted runner covers **Linux** comprehensively (all tools, both
gunrock backends, real GPUs). This workflow adds the OSes it cannot reach —
**Windows** and **macOS** — by *compiling* every buildable tool on hosted
runners. Hosted runners have **no GPUs**, so this is a compile test (toolkits
present, no device): it proves the build scripts work cross-platform, not that
the algorithms run. The **runtime** path (drivers launching the built
binaries) is therefore not exercised in CI on Windows or macOS — the Windows
runtime specifics (multi-config output flattening, DLL staging) are pinned by
unit tests and by the build itself, but an end-to-end run on a Windows machine
is their first real validation.

Both OSes live in a **single workflow** (`cross-platform-build.yml`), one
matrix cell per (os, tool). macOS runners are Apple Silicon (arm64) and
**structurally capacity-constrained** — under demand peaks, a job can be
*cancelled before any step runs* ("job was not acquired by Runner of type
hosted"), marking the run red for an infra reason, not a code failure. That is
accepted: a cancelled macOS cell is re-run when capacity frees up, and the
per-cell signal is read independently (the matrix uses `fail-fast: false`, so
one cell's failure doesn't mask the others).

**Common to all cells:**
- **Triggers:** push to `main` + `dev` and manual dispatch — **not** every PR
  (building CUDA/OpenCL/GraphBLAS is slow and expensive; the integrated state
  is what matters).
- **Uniform build step:** `uv run --locked python -m graphbench build
  <tool>`; the toolchain setup is the tool-specific part, in `if:`-gated
  `Set up ...` steps. `fail-fast: false` so one cell's failure doesn't mask the
  others.

**Windows cells:**
- **Matrix:** spla, gunrock-nvidia, lagraph. Excluded: gunrock-amd (ROCm is
  Linux-only). Runners: spla + lagraph on `windows-latest`; gunrock-nvidia on
  `windows-2022` (see below).
- **spla:** `-DSPLA_BUILD_TESTS=OFF` compile-tests the six benchmark targets,
  not spla's own unit tests (scoping, not a workaround: `build_spla`'s
  per-config flatten flags also fix the flat-output layout their `POST_BUILD`
  DLL copy assumes).
- **gunrock-nvidia:** pinned to **`windows-2022`** (VS 2022, stable) — unlike
  the other cells, which use `windows-latest`. `windows-latest` now ships
  **VS 2026 (MSVC 14.52)**, and CUDA's `cudafe++` **crashes** (`0xC0000005`) on
  it: a recurring issue, since each VS 2026 point release breaks older CUDA
  (18.6.0/MSVC 14.51 broke CUDA 12.6; 18.11.4+ broke CUDA 13.2), and the
  [`Jimver/cuda-toolkit`](https://github.com/Jimver/cuda-toolkit) action's
  newest CUDA (13.3.1) still predates MSVC 14.52 support (the fix needs 13.4+,
  which the action doesn't offer). VS 2022 is a stable, CUDA-12.x-supported
  target, so this one cell is pinned to it. Installs the CUDA toolkit
  (CUDA **12.9.2**, the latest 12.x) via `method: local` (the full installer)
  because the VS generator needs the CUDA Visual Studio integration that a
  sub-package-only install omits. 12.9.2 still supports `sm_70` (Volta), the
  arch this GPU-less runner compiles for via the explicit `--arch 70` in
  `build_args` (`build_gunrock` fails fast when it can't auto-detect an arch,
  so the target is pinned). The host compiler is set via `--cudacxx cl` (sets
  `CUDAHOSTCXX=cl`): the VS generator ignores it (it uses `cl` from VS), but it
  makes `build_gunrock`'s host-compat preflight skip the GCC check (the
  runner's MinGW g++ would otherwise be detected); leaving `CXX` unset lets the
  VS generator locate `cl` via vswhere (`CXX=cl` would break CMake's
  compiler-ID detection, since `cl` is not on the default PATH). A patch
  (`gunrock-msvc-stdcxxfs.patch`) guards gunrock's otherwise-unguarded
  `-lstdc++fs` link item on the NVIDIA branch, which would fail the MSVC link
  with `LNK1181`). A second patch, `gunrock-win32-lean-and-mean.patch`,
  defines `WIN32_LEAN_AND_MEAN` so `windows.h` omits the legacy `winsock.h` —
  which otherwise conflicts with the `WinSock2.h` that gunrock's `sysinfo.hxx`
  includes (a `winsock.h`/`WinSock2.h` redeclaration error, ~94 errors in
  `bfs.cu`). `--tests off` skips gunrock's googletest fetch.
- **lagraph:** no toolchain setup — `cmake` + the Visual Studio generator are
  preinstalled, and `build_lagraph.py` drives both the GraphBLAS and LAGraph
  builds with `cmake --build --config Release` (generator-agnostic). The
  multi-config VS output is flattened by per-config
  `CMAKE_RUNTIME_OUTPUT_DIRECTORY` flags the script passes, it accepts both
  the MinGW (`libgraphblas.dll`) and MSVC (`graphblas.dll`) library names, and
  it stages the DLLs the demos link against next to the demos. GraphBLAS is
  built from source (the `--gb_download` conda-forge tarball is a `.conda` zip
  the script's bz2-only extractor can't read).

**macOS cells:**
- **Matrix:** spla, lagraph. Excluded: gunrock (no CUDA/ROCm on macOS).
- **spla:** links the **system OpenCL framework**
  (`find_package(OpenCL REQUIRED)`). Apple deprecated OpenCL in macOS 10.14
  (Mojave) but the SDK still ships it; the toolchain step reports whether the
  framework is present so a missing-framework failure is unambiguous. If it
  proves unavailable, the macOS spla cell is dropped (a data change in the
  matrix).
- **lagraph:** driven by `cmake --build` (Unix Makefiles) from the preinstalled
  Xcode Command Line Tools.
- **Reading a red run:** a cancelled job carrying "capacity constraints" /
  "not acquired by Runner" annotations is GitHub runner scarcity, **not** a
  build failure — re-run when capacity frees up before investigating the code.
