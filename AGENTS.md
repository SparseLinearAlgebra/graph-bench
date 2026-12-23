# AGENTS.md — graph-bench

Entry point for AI agents working on this repository. Read this first, then
[README.md](README.md) for the two basic scenarios (run / contribute); the
advanced topics live in the MkDocs site under [docs/](docs/).

## What this is

A **reproducible, cross-hardware benchmark** of three graph-analysis
frameworks — **spla** (OpenCL; runs on GPUs *and* PoCL CPU), **Gunrock**
(CUDA/HIP; NVIDIA/AMD GPUs), and **LAGraph** (SuiteSparse:GraphBLAS, OpenMP;
the CPU baseline) — across five diverse hosts (x86-64 Intel, x86-64 AMD, and
a RISC-V board). It measures four algorithms (**bfs, sssp, pr, tc**) on 18
sparse graphs (15 real-world + 3 synthetic).

Outputs:
- `results/runs.jsonl` — the canonical append-only results dataset (one JSON
  record per tool × algo × graph × device × host).
- `results/hosts.json` — the host/device registry.
- `dashboard/index.html` — a self-contained interactive ECharts dashboard
  (generated; deployed to GitHub Pages by CI).
- `docs/figures/` — three static publication figures (generated).

The pipeline is **data-driven**: the dashboard and figures derive everything
(hosts, devices, tools, algorithms, graphs) from the data files, so adding new
hardware needs **no code changes** — just new records.

## Repo layout

| Path | What it is |
|---|---|
| `graphbench/` | The whole pipeline (Python package; run via `python3 -m graphbench`). |
| `scripts/` | Shell ops scripts (e.g. `lagraph_verify.sh`). |
| `results/hosts.json` | Host/device registry (committed). |
| `results/runs.jsonl` | Canonical results records (committed). |
| `results/runs_*.jsonl`, `results/smoke_*.jsonl` | Per-host working files written by `bench`/`run`/`smoke` (**gitignored**). |
| `dataset/` | Graph matrices `.mtx` + converted `.conv` (**gitignored** except `instructions.txt`). |
| `dataset.zip` | Canonical dataset archive, ~8.7 GB (**gitignored**). |
| `dataset-mock/` | Regenerable synthetic smoke graphs (**gitignored**). |
| `deps/` | Four git submodules: `spla`, `gunrock`, `lagraph`, `graphblas`. |
| `patches/` | Local modifications to the submodules (applied with `patch -p1`). |
| `metafiles/dataset.json` | Per-graph metadata (sizes, degree stats). |
| `docs/` | MkDocs site sources (advanced topics) + `figures/` — static publication figures (generated). |
| `mkdocs.yml` | Docs site config (Material theme; built with the `docs` extra). |
| `dashboard/` | Generated dashboard (**gitignored**). |
| `site/` | Combined Pages site build dir: hub at `/`, dashboard at `/dashboard/`, docs at `/docs/` (**gitignored**). |
| `.github/workflows/ci.yml` | CI: unit tests (3.10/3.15 matrix) + lint (ruff, mypy) + `mkdocs build --strict` on PRs. |
| `.github/workflows/dashboard.yml` | CI: validate on PR; build + deploy the combined site (hub at `/`, dashboard at `/dashboard/`, docs at `/docs/`) to Pages on push-main. |
| `.github/workflows/self-hosted-pipeline.yml` | CI: full-pipeline regression on the **self-hosted** runner (real GPUs) — push to main/dev + PRs (`graphbench smoke --fresh`; incremental builds via the persistent workspace, no cache). Runner = the curated `i7-4790-gt1030-rx6750xt` host (gotcha #9). |
| `.github/workflows/cross-platform-build.yml` | CI: compile every buildable tool on **hosted** runners — Windows (spla, gunrock-nvidia, lagraph) + macOS (spla, lagraph) — on push to main/dev + manual. Compile test only (hosted runners have no GPUs). macOS cells can be cancelled by GitHub runner capacity (arm64 scarcity); re-run when it frees up. |
| `.github/dependabot.yml` | Dependabot (weekly): gitsubmodule (`deps/`), `uv` (`uv.lock`), github-actions. |
| `metafiles/smoke_expectations.json` | Expected-capability floor for the self-hosted runner (data, not code). |

## The pipeline (golden path)

```
Preflight:         python3 -m graphbench doctor
                   # read-only: what will `run` do on this host (per-device
                   # tool plan + missing prerequisites); catch gaps early

One command:       python3 -m graphbench run
                   # build (spla/gunrock/lagraph; best-effort - a tool that
                   #       fails to build is skipped, not fatal; skipped when
                   #       binaries exist)
                   # -> host resolve (fingerprint; auto-registers new machines)
                   # -> data (feasibility plan; Zenodo download; .conv convert;
                   #    infeasible graphs recorded as status:"skipped")
                   # -> bench (resumes results/runs_<host>.jsonl unless --rerun)

Smoke test:       python3 -m graphbench smoke
                   # tiny synth graphs on every available cell + capability
                   # floor (metafiles/smoke_expectations.json); no downloads

Step by step:
1. Build tools        python3 -m graphbench build            # all buildable tools
                      python3 -m graphbench build spla       # or one tool
2. Prepare data       python3 -m graphbench data download <g>  # Zenodo, MD5-verified
                      python3 -m graphbench data plan        # feasibility (RAM + disk)
                      python3 -m graphbench convert          # .mtx -> .conv (needs spla built)
3. Register host      python3 -m graphbench detect           # read-only survey
                      python3 -m graphbench register         # fingerprint-driven merge
4. Set display labels python3 -m graphbench label --host=<slug>
5. Run benchmarks     python3 -m graphbench bench            # -> results/runs_<host>.jsonl
6. Verify correctness python3 -m graphbench verify --host <slug> --device <dev> --tool <tool>
7. Validate           python3 -m graphbench validate                 # MUST pass before committing
8. Render             python3 -m graphbench render dashboard         # -> dashboard/index.html
                      python3 -m graphbench render hub               # -> hub/index.html (site landing page)
                      python3 -m graphbench render figures           # -> docs/figures/
```

See [README.md](README.md) for the two basic scenarios and
[docs/](docs/) for the advanced topics (running, dataset, building,
results, verifying, CI, contributing, troubleshooting).

## Data model

### `results/hosts.json` — the registry
`{"hosts": [ ... ]}`. Each host:
- `id` — a **hardware slug** (e.g. `ryzen-v100`), the key used everywhere.
  **Publish-safe** (no personal info).
- `os`, `cpu` — auto-detected, refreshed on merge.
- `ram_gib`, `swap_gib` — curated.
- `devices` — list of device entries (below).
- `tools` — map `tool → version` for the tools built on that host.

Each device:
- `id` — the **stable key** all scripts key off (`host-cpu`, `pocl-cpu`, `v100`,
  `vega8`, `irisxe`, `rx6750xt`, `powervr`). Deterministic: PoCL→`pocl-cpu`,
  then a small alias table, else a slug of the name.
- `name` — the raw vendor string (provenance).
- `label` — the **human-readable display name** (dashboard/figures).
  **Display-only** — scripts key off `id`, never `label`. Set by
  `label_devices.py`.
- `vendor` (nvidia/amd/intel/img/unknown), `type` (cpu/gpu), `form_factor`
  (integrated/discrete), `mobile`, `memory_gb`.
- `cores` — count of the GPU's **smallest shader unit** (CUDA cores, AMD SPs,
  Intel EU×8). Used to normalize throughput (nnz/s/core).
- `opencl` — `{platform, device}` indices **as seen by spla's embedded ICD
  loader** (authoritative; `clinfo` order is NOT reliable). Absent on
  `host-cpu`.

Display resolution order everywhere: `label ?? name ?? id`.

### `results/runs.jsonl` — the records
One JSON object per line:
```json
{"ts":"...","host":"...","device":"...","tool":"spla|gunrock|lagraph","tool_version":"...",
 "algo":"bfs|sssp|pr|tc","graph":"...","params":{...},"status":"ok|error|skipped",
 "warmup_ms":0.0,"avg_ms":0.0,"sd_ms":0.0,"min_ms":0.0,"max_ms":0.0}
```
- `status:"ok"` → the five `*_ms` fields (mean of the timed iterations after
  1 warmup).
- `status:"error"` → an `error` message instead of timings (honest hardware
  limits, not software bugs).
- `status:"skipped"` → the graph was infeasible on this host (RAM/disk, per
  the feasibility planner); the `error` field carries the reason. Written
  once per cell by `run`; no timings.
- **Append-only.** Consumers resolve duplicates by **latest `ts` per
  `(host, device, tool, algo, graph)`**; `graphbench merge` dedupes preferring
  `ok` over a later error (a transient failure never discards a good record).

## Conventions

- **Commits:** Conventional Commits — `type(scope): imperative summary`
  (≤72 chars, no trailing period). Types in use: `feat`, `fix`, `chore`,
  `docs`, `refactor`, `style`, `build`, `ci`, and a **custom `data`** type for
  committing result records. Multi-line bodies with bullets for significant
  changes.
- **Publish-safe naming:** host ids are hardware slugs, never local
  hostnames/usernames. No `/home/...` paths or usernames in any committed
  file — use `~/...` in error text. `hostname` is dropped from the registry on
  merge.
- **Validate before committing:** `python3 -m graphbench validate` must pass (it
  also runs in CI on every PR).
- **Generated files are never hand-edited:** `dashboard/`, `docs/figures/*`,
  and the merged `results/runs.jsonl` are produced by scripts.

## Critical gotchas (read before touching `deps/` or `results/`)

1. **Submodules are pinned upstream and never edited in place.** All local
   changes live in `patches/`. The working tree is *supposed* to show dirty
   submodules (`git status` → `m deps/gunrock`, `m deps/lagraph`,
   `m deps/spla`) because the patches are applied — **do not** "clean" this
   with `git checkout` / `git submodule update`; that removes the
   instrumentation and the Gunrock bug fix. To change a tool, write a patch in
   `patches/`.
2. **Patch application is split.** Several gunrock patches are auto-applied by
   `build_gunrock.py` (all idempotent): `gunrock-v2.2.0-atomic-fix.patch`
   (all backends), `gunrock-msvc-stdcxxfs.patch` (NVIDIA; guards the
   `-lstdc++fs` link item for MSVC), `gunrock-win32-lean-and-mean.patch`
    (Windows; defines `WIN32_LEAN_AND_MEAN` to avoid a `winsock.h`/`WinSock2.h`
    conflict), and `gunrock-rocm-libraries-ref.patch` +
   `rocm-libraries-hip-nv-if-target.patch` (AMD only; the latter post-configure).
   The spla
   `spla-opencl-enum.patch` (adds the `opencl_enum` device-enumeration tool)
   is auto-applied by `build_spla.py`. The three verification patches
   (`spla-answer-dump`, `gunrock-answer-dump`, `lagraph-answer-check`) are
   applied **on demand** for verify builds (`lagraph_verify.sh` automates the
   LAGraph one).
3. **OpenCL platform indices are unstable.** spla statically links its own ICD
   loader, which enumerates vendor `.icd` files in raw `readdir()` order — this
   differs from `clinfo -l` (alphabetical) and can change between runs. A stale
   `opencl.platform/device` in `hosts.json` silently runs on the wrong device.
   **Never trust `clinfo` for spla** — use `python3 -m graphbench opencl
   --audit` to inspect and `--fix` to repair (it re-resolves each device by
   identity, never guessing, and rewrites `hosts.json`). `benchmark.py`
   auto-repairs a stale mapping in memory and continues; it hard-exits only
   when a device cannot be resolved unambiguously.
4. **Gunrock build dir is per-backend.** `build_gunrock.py` builds directly
   into `deps/gunrock/build-<backend>` (matching where
   `driver_gunrock.py`/`verify.py` look). A host with both `nvcc` and `hipcc`
   builds BOTH backends (one dir each); `--backend` restricts to one.
5. **LAGraph build dir + CMake cache.** The driver hardcodes
   `deps/lagraph/build_git/src/benchmark` (use `build_lagraph.py`'s default
   `--gb_build` to get `build_git`). The CMake cache encodes the source dir; if
   the tree moves, `rm -f CMakeCache.txt` before reconfiguring.
6. **Two input formats.** spla reads the raw 1-based `.mtx`; Gunrock and
   LAGraph read the 1-based `.conv` edge list (produced by spla's `convert`).
   Building spla is a prerequisite for dataset prep.
7. **Memory hazards.** `spla convert` on `twitter7` peaks ~47 GB RAM;
   `mycielskian19` ~21.6 GB. Skip infeasible graphs on small hosts (the
   `status:"skipped"` records in `results/runs.jsonl` document which cells
   were infeasible).
8. **spla is pinned to an untagged main commit** (`401722e`, the tip of
   `main`; the spla repo publishes no release tags at all). The pin was
   bumped from `b7d2159` (which includes PoCL CPU support from gh-235,
   `d0b1b64`) to pick up correctness fixes (BFS pull-mode transpose, sssp
   feedback counting, MtxLoader index validation). Don't "upgrade" it
   without understanding the `pocl_cpu` vendor token used by
   `opencl_enum.py`/`collect.py`/`benchmark.py` (it depends on spla >=
   b7d2159).
9. **The self-hosted runner's opencl indices are bootstrapped, not curated.**
    The committed `i7-4790-gt1030-rx6750xt` entry in `results/hosts.json`
    has no `opencl` mappings: spla's ICD-loader ordering (gotcha #3) can only
    be learned by running spla on the runner. The first `graphbench smoke`
    run there enumerates the mapping, fills in the missing indices, and saves
    them to the local `hosts.json` (the CI working copy is discarded — commit
    the updated file after the first run to make it permanent). Until then,
    the spla cells are simply unavailable on that host.

### Never commit
`dataset/*` (except `dataset/instructions.txt`), `dataset/cache/`,
`dataset.zip`, `dataset-mock/`, `dashboard/`, `site/`,
`results/runs_*.jsonl` + `results/smoke_*.jsonl` (per-host working
files), any `*.csv` or `*.pdf`, `__pycache__/`, `.venv/`,
`.mypy_cache/`, `.ruff_cache/`, `a.out`, `.idea/`. (All are in
`.gitignore`.)

## CLI quick reference

| Command | Purpose | Key options |
|---|---|---|
| `graphbench run` | One-command pipeline: build (best-effort) → register → data → bench | `--graph`, `--algo`, `--tool`, `--device`, `--num-iterations`, `--source`, `--timeout`, `--out`, `--rerun`, `--skip-build`, `--j`, `--backend`, `--arch`, `--rocm-ref` |
| `graphbench smoke` | Smoke bench: tiny graphs on every available cell + capability floor | `--expectations`, `--host`, `--num-iterations`, `--source`, `--timeout`, `--verify-timeout`, `--fresh` |
| `graphbench detect` | Read-only hardware survey; suggests a host id | (none) |
| `graphbench doctor` | Capability preflight: what will `run` do on this host (read-only) | `--strict` (exit 1 if nothing runnable), `--json` |
| `graphbench register` | Register this machine (fingerprint-driven) | `--host <slug>` (new machines), `--yes`, `--tool-version TOOL=VER` |
| `graphbench collect` | Survey host → `hosts.json` (legacy manual path) | `--host <slug>`, `--merge`, `--tool-version TOOL=VER` |
| `graphbench label` | Set display `label`s | `--host <id>` / `--all`, `--label ID=TEXT`, `--force`, `--yes` |
| `graphbench bench` | Run benchmarks → `results/runs_<host>.jsonl` | `--host`, `--device`, `--algo`, `--tool`, `--graph`, `--num-iterations` (≥ 3 for spla), `--source`, `--out`, `--timeout` (seconds, default 3600, 0 = off), `--resume`, `--rerun` |
| `graphbench verify` | Correctness self-checks | `--host`, `--device`, `--tool`, `--algo`, `--graph`, `--niters` (default 1), `--timeout` (seconds, default 600, 0 = off) |
| `graphbench validate` | Schema/consistency check | `--hosts`, `--runs` |
| `graphbench render dashboard` | → `dashboard/index.html` | (none) |
| `graphbench render figures` | → `docs/figures/` | `--outdir`, `--host` (default `ryzen-v100`), `--formats png,pdf` |
| `graphbench data` | Materialize dataset (Zenodo per-graph / `dataset.zip`) | `download <g>` / `plan` / `extract` / `convert` / `clean` / `status` |
| `graphbench convert` | `.mtx` → `.conv` (via spla) | `--statsonly` |
| `graphbench build` | Build every tool this host can build | `--tool`, `--j`, `--backend`, `--arch`, `--rocm-ref` |
| `graphbench build spla` / `graphbench build gunrock` / `graphbench build lagraph` | Build one tool | see each `-h` |
| `graphbench opencl` | Audit/repair the OpenCL mapping | `--audit`, `--fix`, `--host` |
| `graphbench synth` | Generate the small synthetic smoke graphs (synth1k/10k/100k) | (none) |
| `graphbench reference` | Pure-Python reference answers + dump comparison | `bfs\|sssp\|pr\|tc <conv> [src]`, `compare <kind> <conv> <dump> [src]` |
| `graphbench summarize` | Markdown summary of `runs.jsonl` (coverage, errors, comparisons) | (none) |
| `graphbench merge` | Merge a per-host working file → canonical `runs.jsonl` + `hosts.json` | `[working-file]`, `--rename OLD=NEW`, `--yes`, `--no-refresh`, `--render` |

Env overrides: `BENCH_DRIVER_SPLA` / `BENCH_DRIVER_LAGRAPH` redirect the
executable dirs; `TMPDIR` for hosts whose `/tmp` is too small for Gunrock's
temp symmetric MTX.

## Where to look
- **[README.md](README.md)** — the two basic scenarios (run a benchmark /
  contribute results).
- **[docs/](docs/)** — the MkDocs site: running, dataset, building (patch
  table), results, verifying, CI, contributing, troubleshooting.
- **`dashboard/index.html`** (generated) — the live view of all results;
  rebuild locally with `python3 -m graphbench render dashboard`.
- **`graphbench/opencl_enum.py`** (module docstring) — the **platform-index
  gotcha**: why `clinfo`'s ordering is not what spla sees.
