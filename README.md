# graph-bench

[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/LICENSE.md)

A reproducible, cross-hardware benchmark of three graph-analysis frameworks —
**spla** (OpenCL; GPUs *and* PoCL CPU), **Gunrock** (CUDA/HIP; NVIDIA/AMD
GPUs), and **LAGraph** (SuiteSparse:GraphBLAS, OpenMP; the CPU baseline) —
measuring **bfs, sssp, pr, tc** on 18 sparse graphs (15 real-world + 3
synthetic). Results from
many hosts are merged into one canonical dataset and visualized in a live
[dashboard](https://sparselinearalgebra.github.io/graph-bench/dashboard/).

## Scenario A — Run a benchmark

One command builds the tools, registers this machine (identified by its
hardware fingerprint), fetches the data this host can afford, and runs the
benchmarks:

```shell
git clone https://github.com/SparseLinearAlgebra/graph-bench.git
cd graph-bench
git submodule update --init --recursive
python3 -m graphbench run
```

(Alternatively `uv sync && uv run graphbench run` — see
[Development](#development).)

What `run` does, in order — each stage is skipped when its outcome is already
present:

1. **build** — spla (always), gunrock for *each* detected GPU toolkit
   (`nvcc` → nvidia, `hipcc` → amd, both when both are present), lagraph
   (clones + builds SuiteSparse:GraphBLAS on first run). **Best-effort:** a
   tool that fails to build — or whose toolchain is missing — is skipped (with
   a warning), not fatal, so a partial setup still yields results for the tools
   that do build.
2. **host** — resolves this machine against `results/hosts.json` by hardware
   fingerprint (CPU model + GPU names); a brand-new machine is auto-registered
   under a derived hardware slug (e.g. `i7-4790-gt1030-rx6750xt`).
3. **data** — feasibility-plans the selected graphs (RAM + disk); infeasible
   ones are recorded as `status:"skipped"` (with the reason) instead of
   failing the run; missing graphs are downloaded from Zenodo (MD5-verified).
4. **bench** — the benchmark loop, resuming the per-host working file
   `results/runs_<host>.jsonl` (re-running skips cells that already have an
   `ok` record).

Key knobs (full list: `python3 -m graphbench run -h`):

| Flag | Meaning |
|:-----|:--------|
| `--host` | Host id (default: auto-detect by fingerprint) |
| `--device` | Device id(s), comma separated, or `all` |
| `--tool` | `all` / `spla` / `gunrock` / `lagraph` |
| `--algo` | `all` / `bfs` / `sssp` / `pr` / `tc` |
| `--graph` | Comma-separated graph ids (default: all of each algo) |
| `--num-iterations` | Timed iterations per cell (default 10) |
| `--rerun` | Re-run cells that already have an `ok` record |
| `--skip-build` | Skip the build stage (tools already built) |

For a fast pipeline regression test on this machine — tiny synthetic graphs,
no downloads, plus an expected-capability floor:

```shell
python3 -m graphbench smoke
```

## Scenario B — Contribute results

To add results from your own hardware:

1. Run the pipeline on your host (Scenario A).
2. Merge the per-host working file into the canonical results:

   ```shell
   python3 -m graphbench merge
   ```

   With no argument, `merge` picks up the sole `results/runs_<host>.jsonl`
   working file (the one `run`/`bench` just wrote); with several working
   files present, pass the path explicitly
   (`graphbench merge results/runs_<host>.jsonl`).

   If the host id in the working file is not registered yet, you are prompted
   for a publish-safe slug (a hardware slug — never a username or local
   hostname); non-interactively, pass `--rename OLD=NEW --yes`. The merge is
   an incremental **union** with the canonical file, deduped per
   (host, device, tool, algo, graph) — an `ok` record is never discarded in
   favor of a later error — so other hosts' records are never disturbed and
   re-merging the same file is idempotent.
3. Validate:

   ```shell
   python3 -m graphbench validate
   ```

4. Commit `results/hosts.json` + `results/runs.jsonl` and open a pull
   request. CI validates the results on the PR and, on merge, rebuilds the
   dashboard and deploys it to GitHub Pages.

## Tools

| Name | What it is | Platform | Technology | Needs |
|:-----|:-----------|:---------|:-----------|:------|
| [spla](https://github.com/JetBrains-Research/spla) | Generalized sparse linear algebra for multi-GPU computation | GPU + CPU (PoCL) | OpenCL | `cmake`, `patch`; an OpenCL ICD at runtime (a vendor GPU driver or [PoCL](https://pocl.org) for the CPU) |
| [Gunrock](https://github.com/gunrock/gunrock) | High-performance graph primitives | GPU | CUDA / HIP | `cmake`, `patch`, `nvcc` (CUDA) and/or `hipcc` (ROCm); network access at configure time (fetches its dependencies) |
| [LAGraph](https://github.com/GraphBLAS/LAGraph) | Graph algorithms on SuiteSparse:GraphBLAS | CPU | OpenMP | `cmake`, a C/C++ compiler (SuiteSparse:GraphBLAS is cloned + built on first run) |

All three also need `git` (the tools are pinned submodules) and Python ≥ 3.10
(the pipeline itself is pure stdlib — no install step). A tool whose
requirements are missing is skipped with a warning, not fatal (Scenario A).
Per-tool build details:
[Building tools](https://sparselinearalgebra.github.io/graph-bench/docs/building/).

## What's here

- **[Documentation](https://sparselinearalgebra.github.io/graph-bench/docs/)** —
  advanced topics: running, the dataset, building, results, verifying, CI,
  contributing, troubleshooting (sources in [`docs/`](./docs)).
- `results/` — the canonical dataset: `runs.jsonl` (records) + `hosts.json`
  (host/device registry).
- `docs/figures/` — three static publication figures (regenerated by
  `python3 -m graphbench render figures`).
- `dashboard/index.html` — the live dashboard (generated; deployed to GitHub
  Pages by CI).

## Development

The pipeline is a pure-stdlib Python package (`graphbench/`) that runs from a
bare checkout with no install step:

```shell
python3 -m graphbench --help   # from the repo root, plain python3
```

For development (tests, lint, types) use [uv](https://docs.astral.sh/uv/):

```shell
uv sync                # create .venv with dev tools (pytest, ruff, mypy)
uv run pytest          # characterization tests
uv run ruff check .    # lint
uv run ruff format .   # format
uv run mypy graphbench # type check
```

Optional extras: `uv sync --extra figures` (matplotlib + numpy, for
`render figures`) and `uv sync --extra docs` (mkdocs-material, for the
documentation site).

## License

This project is licensed under the MIT License. License text can be found in
the [license file](./LICENSE.md).
