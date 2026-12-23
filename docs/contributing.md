# Contributing

## Branch model

- `main` — the stable line; the Pages site and the self-hosted pipeline CI
  track it.
- `dev` — the integration branch; **feature branches open PRs to `dev`**.
- `feat/*` / `fix/*` / `chore/*` — per-task branches off `dev`, merged back
  with **rebase-merge** (linear history).

## Commit conventions

[Conventional Commits](https://www.conventionalcommits.org/):
`type(scope): imperative summary` (≤ 72 chars, no trailing period), with a
body explaining *what* changed and *why* for significant changes.

Types in use: `feat`, `fix`, `chore`, `docs`, `refactor`, `style`, `build`,
`ci`, and a custom **`data`** type for committing result records.

## The contribution checklist (results)

1. `python3 -m graphbench run` on your host (see [Running
   benchmarks](running.md)).
2. `python3 -m graphbench merge` (see [Results](results.md#merge)).
3. `python3 -m graphbench validate` — **must pass** (CI re-runs it on the
   PR).
4. Commit `results/hosts.json` + `results/runs.jsonl` and open a PR to
   `dev`.

Publish-safe naming: host ids are hardware slugs, never local
hostnames/usernames; no `/home/...` paths or usernames in any committed
file.

## Dependabot

Weekly, three ecosystems:

- **gitsubmodule** — the four vendored tools (`deps/spla`, `deps/gunrock`,
  `deps/lagraph`, `deps/graphblas`); a PR per submodule when a newer
  commit/tag is available on the tracked branch.
- **uv** — the Python dependencies in `uv.lock` (the PEP 735 `dev` group:
  pytest/ruff/mypy; runtime `dependencies = []` stays empty).
- **github-actions** — the `uses:` actions in the workflows; official
  `actions/*` updates are batched into one PR per cycle.

Reviewing a submodule bump: read the upstream changelog between the pinned
and proposed commits, re-run the self-hosted pipeline (it runs on every PR),
and watch the capability floor.

## Adding a graph

1. Add the `.mtx.gz` to the Zenodo record and extend
   `metafiles/zenodo_manifest.json` (file, URL, MD5, size, and
   `peak_ram_gb` if you can measure it).
2. Add the graph's metadata to `metafiles/dataset.json` (size, degree
   stats, source link).
3. Add the `GRAPH_*` constant and include it in the per-algorithm lists in
   `graphbench/dataset.py`.
4. `python3 -m graphbench data download <id>` + `convert`, then `run` it.

## Adding a host

Just run the pipeline on it — the machine auto-registers under its derived
hardware slug (see [Running benchmarks](running.md)). Afterwards, set
display labels (`python3 -m graphbench label --host=<id>`), review the
merged registry entry, and merge the results (see [Results](results.md)).

## Adding a tool

1. Vendor it as a git submodule under `deps/` (pinned at an upstream commit;
   local changes go in `patches/`, never in the submodule).
2. Add a builder (`graphbench/build_<tool>.py`, wired into `build_all`), a
   driver (`graphbench/driver_<tool>.py` implementing the `driver`
   interface), and the tool's verify self-check in `graphbench/verify.py`.
3. Add the tool to `benchmark.applicable_tools` (which devices it runs on)
   and to the validators' known-tool sets.
4. Extend the capability floor in `metafiles/smoke_expectations.json` if the
   self-hosted runner can run it.
