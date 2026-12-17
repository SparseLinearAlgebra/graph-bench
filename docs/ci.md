# CI

Three tracks, in three workflows:

| Workflow | Where | When | What |
|:---------|:------|:-----|:-----|
| [`ci.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/ci.yml) | GitHub-hosted | every PR + push | unit tests (Python 3.10 + 3.15 matrix), lint (ruff check, ruff format, mypy), docs build (`mkdocs build --strict`) |
| [`dashboard.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/dashboard.yml) | GitHub-hosted | PR: validate · push to `main` / manual: deploy | validate `results/`; build the combined site (dashboard at `/`, docs at `/docs/`) and deploy to GitHub Pages |
| [`smoke.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/smoke.yml) | **self-hosted** runner | push to `main` + PRs (path-filtered) / manual | build all tools (cached per submodule hash) + `graphbench smoke --fresh` against the expected-capability floor |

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
- **push to `main` / `workflow_dispatch`:** render the dashboard
  (`dashboard/index.html`), build the docs (`mkdocs build --site-dir
  site/docs`), assemble the combined tree (dashboard at `/`, docs at
  `/docs/`), upload the dashboard as an Actions artifact, and deploy the
  combined site to GitHub Pages
  (<https://sparselinearalgebra.github.io/graph-bench/>).

GitHub Pages is configured with *Build and deployment → Source: GitHub
Actions*; the workflow carries the `pages: write` + `id-token: write`
permissions and a `github-pages` environment.

## Track 3 — self-hosted smoke bench

The runner is the only machine with the full GPU stack (NVIDIA *and* AMD),
so build + smoke verification happen there; dev machines stay lean.

- `runs-on: self-hosted` — the runner advertises the generic `self-hosted`
  **label**, not its hostname; matching anything else queues forever.
- Triggers: push to `main`, **pull requests**, and manual dispatch — all
  path-filtered to pipeline-relevant changes (`graphbench/**`, `deps/**`,
  `patches/**`, `metafiles/**`, `results/hosts.json`, `pyproject.toml`,
  `uv.lock`, the workflow itself). Fork PRs can't reach self-hosted runners
  (GitHub restriction); this repo pushes branches directly, so every PR is
  eligible.
- 120-minute timeout. `concurrency` (grouped per `github.ref`,
  `cancel-in-progress: true`): a new push to the same branch cancels the
  superseded run — the runner is a single machine, so stale runs must not
  queue.
- **Build cache** (`actions/cache`, one entry per tool): each `deps/` tree
  — sources + applied patches + build dirs — is cached under
  `smokebuild-v1-<tool>-<submodule SHA>[-<patch hash>]-<build-code
  hash>-<toolchain hash>`:
  - spla: SHA + build code + toolchain
  - gunrock: SHA + `patches/gunrock*` + build code + toolchain
  - graphblas: SHA + build code + toolchain
  - lagraph: SHA + `patches/lagraph*` + **graphblas SHA** (LAGraph links
    against it) + build code + toolchain

  "Build code" = `graphbench/build_*.py` + `graphbench/config.py` + the
  workflow itself; "toolchain" = a hash of the `nvcc`/`hipcc`/`cmake`/
  `ninja`/`gcc`/`g++` versions on the runner. A hit restores the exact tree
  state the previous run ended in (patched + built), so `graphbench build`
  is a no-op: graphblas/lagraph skip explicitly when their outputs exist,
  spla/gunrock's cmake+ninja is incremental (the cache preserves mtimes),
  and both patches are applied idempotently. A PR that doesn't touch the
  tools therefore skips the ~hour-long build. Force a cold build by bumping
  the `smokebuild-v1` prefix or clearing the repo's caches (Actions →
  *Caches* page). CMake caches encode absolute paths, so the runner's
  workspace path must stay stable — a path change fails loudly; fix by
  bumping the prefix. GitHub's cache limit is 10 GB per entry / 10 GB total
  (soft) per repo; the gunrock entry (both GPU backends) is the biggest —
  eviction degrades to a cold build, no correctness impact.
- Steps: checkout (with submodules) → compute cache key inputs → restore
  the four build caches → build all tools → **LAGraph verify-capable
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
`i7-4790-gt1030-rx6750xt` in `results/hosts.json`, so the smoke run resolves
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
