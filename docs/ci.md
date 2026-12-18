# CI

Three tracks, in three workflows:

| Workflow | Where | When | What |
|:---------|:------|:-----|:-----|
| [`ci.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/ci.yml) | GitHub-hosted | every PR + push | unit tests (Python 3.10 + 3.15 matrix), lint (ruff check, ruff format, mypy), docs build (`mkdocs build --strict`) |
| [`dashboard.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/dashboard.yml) | GitHub-hosted | PR: validate · push to `main` / manual: deploy | validate `results/`; build the combined site (dashboard at `/`, docs at `/docs/`) and deploy to GitHub Pages |
| [`smoke.yml`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/.github/workflows/smoke.yml) | **self-hosted** runner | push to `main` + `dev` + PRs (no path filter) / manual | build all tools (incremental via the persistent workspace) + `graphbench smoke --fresh` against the expected-capability floor |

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
- Triggers: push to `main` and `dev`, **pull requests**, and manual dispatch
  — **no path filter**, so every push/PR runs the smoke and the merged /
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
  exist; spla/gunrock's cmake+ninja is a no-op on a consistent tree; both
  patches apply idempotently), so re-runs stay cheap.
- **Toolchain PATH + preflight:** the runner's *ambient* PATH is not a
  reliable CI dependency (the runner snapshots PATH into a `.path` file at
  install, and that snapshot can go stale — see the runner runbook). So the
  workflow declares its own needs: a step prepends `/usr/local/cuda/bin` +
  `/opt/rocm/bin` to `GITHUB_PATH` (skipping missing dirs), and a preflight
  step then checks that `nvcc` and `hipcc` resolve (the smoke floor requires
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
