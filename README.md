# graph-bench

[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/LICENSE.md)

Benchmarks suite for performance study of various graph analysis frameworks for CPU/GPU computations.

## Quickstart

One command builds the tools, registers this machine (identified by its
hardware fingerprint), fetches the data this host can afford, and runs the
benchmarks:

```shell
git clone https://github.com/SparseLinearAlgebra/graph-bench.git
cd graph-bench
git submodule update --init --recursive
python3 -m graphbench run
```

`run` is resumable: results land in the per-host working file
`results/runs_<host>.jsonl`, and re-running skips cells that already have an
`ok` record. Graphs that do not fit in this host's RAM/disk are recorded as
`status:"skipped"` (with the reason) instead of failing the run. A brand-new
machine is auto-registered under a derived hardware slug
(e.g. `i7-4790-gt1030-rx6750xt`). Selection flags: `--graph`, `--algo`,
`--tool`, `--device`, `--skip-build`, `--rerun` (see `python3 -m graphbench
run -h`).

For a fast pipeline regression test on this machine — tiny synthetic graphs,
no downloads, plus an expected-capability floor:

```shell
python3 -m graphbench smoke
```

The step-by-step workflow (and what each stage does) is in
[Instructions](#instructions).

## Tools description

| Name       | Brief                                                              | Platform | Technology |                                        Source Page |
|:-----------|:-------------------------------------------------------------------|---------:|-----------:|---------------------------------------------------:|
| Spla       | Generalized linear sparse linear algebra for multi-GPU computation |      GPU |     OpenCL | [link](https://github.com/JetBrains-Research/spla) |
| Gunrock    | High-performance graph primitives on GPUs                          |      GPU |       CUDA |         [link](https://github.com/gunrock/gunrock) |
| LaGraph    | Collection of graph algorithms for SuiteSparse:GraphBLAS libray    |      CPU |     OpenMP |       [link](https://github.com/GraphBLAS/LAGraph) |

## Dataset description

| Name              | Vertices |   Edges | Avg Deg | Sd Deg | Min Deg |   Max Deg |                                                                                              Link |
|:------------------|---------:|--------:|--------:|-------:|--------:|----------:|--------------------------------------------------------------------------------------------------:|
| bcsstk08          |     1.1K |    5.9K |    11.1 |   21.1 |     0.0 |     338.0 | [link](https://suitesparse-collection-website.herokuapp.com/MM/HB/bcsstk08.tar.gz) |
| 1138_bus          |     1.1K |    1.5K |     2.6 |    1.8 |     1.0 |      17.0 | [link](https://suitesparse-collection-website.herokuapp.com/MM/HB/1138_bus.tar.gz) |
| bcsstk33          |     8.7K |  291.6K |    66.7 |   16.1 |    19.0 |     140.0 | [link](https://suitesparse-collection-website.herokuapp.com/MM/HB/bcsstk33.tar.gz) |
| coAuthorsCiteseer |   227.3K |    1.6M |     7.2 |   10.6 |     0.0 |    1372.0 | [link](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/coAuthorsCiteseer.tar.gz) |
| mycielskian19     |   393.2K |  903.2M |  2296.4 | 3950.8 |     0.0 |  196606.0 |                                            [link](http://sparse.tamu.edu/Mycielski/mycielskian19) |
| coPapersDBLP      |   540.5K |   30.5M |    56.4 |   66.2 |     0.0 |    3299.0 |      [link](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/coPapersDBLP.tar.gz) |
| amazon-2008       |   735.3K |    7.0M |     9.6 |    7.6 |     0.0 |    1077.0 |                                                    [link](http://sparse.tamu.edu/LAW/amazon-2008) |
| hollywood-2009    |     1.1M |  112.8M |    98.9 |  271.9 |     0.0 |   11467.0 |         [link](https://suitesparse-collection-website.herokuapp.com/MM/LAW/hollywood-2009.tar.gz) |
| belgium_osm       |     1.4M |    3.1M |     2.2 |    0.5 |     0.0 |      10.0 |                                               [link](http://sparse.tamu.edu/DIMACS10/belgium_osm) |
| roadNet-CA        |     2.0M |    5.5M |     2.8 |    1.0 |     0.0 |      12.0 |            [link](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/roadNet-CA.tar.gz) |
| com-Orkut         |     3.1M |  234.4M |    76.3 |  154.8 |     0.0 |   33313.0 |             [link](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/com-Orkut.tar.gz) |
| cit-Patents       |     3.8M |   33.0M |     8.8 |   10.5 |     0.0 |     793.0 |           [link](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/cit-Patents.tar.gz) |
| rgg_n_2_22_s0     |     4.2M |   60.7M |    14.5 |    3.8 |     0.0 |      36.0 |     [link](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/rgg_n_2_22_s0.tar.gz) |
| soc-LiveJournal   |     4.8M |   85.7M |    17.7 |   52.0 |     0.0 |   20333.0 |      [link](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/soc-LiveJournal1.tar.gz) |
| indochina-2004    |     7.4M |  302.0M |    40.7 |  329.6 |     0.0 |  256425.0 |         [link](https://suitesparse-collection-website.herokuapp.com/MM/LAW/indochina-2004.tar.gz) |
| rgg_n_2_23_s0     |     8.4M |  127.0M |    15.1 |    3.9 |     0.0 |      40.0 |     [link](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/rgg_n_2_23_s0.tar.gz) |
| road_central      |    14.1M |   33.9M |     2.4 |    0.9 |     0.0 |       8.0 |                                              [link](http://sparse.tamu.edu/DIMACS10/road_central) |
| twitter7          |    41.7M | 2405.0M |    57.7 |  401.5 |     0.0 | 2997490.0 |                                                      [link](http://sparse.tamu.edu/SNAP/twitter7) |

## Patches

The `deps/*` submodules are pinned at upstream commits and are never modified
in place; all local changes live in [patches/](./patches):

| Patch | Purpose | Applied |
|:------|:--------|:--------|
| `gunrock-v2.2.0-atomic-fix.patch` | Bug fix: gunrock v2.2.0 atomic-add loses the CUDA path | automatically by `graphbench build gunrock` |
| `spla-answer-dump.patch` | Verification: spla examples dump their answers | on demand, for verify builds |
| `gunrock-answer-dump.patch` | Verification: gunrock BFS dumps its answer | on demand, for verify builds |
| `lagraph-answer-check.patch` | Verification: enables `LG_CHECK_RESULT=1` + answer dump/check in the LAGraph demos | on demand (e.g. `scripts/lagraph_verify.sh`) |

## Instructions

### 1. How to get source code

Download benchmark repository source code.

```shell
git clone https://github.com/SparseLinearAlgebra/graph-bench.git
```

Within repo folder init git submodule to get all source code of tools.

```shell
git submodule update --init --recursive
```

### 2. How to build tools

Build every tool this host can build in one go (spla and lagraph always;
gunrock for each detected backend — `nvcc` → nvidia, `hipcc` → amd, and both
when both toolkits are present):

```shell
python3 -m graphbench build
```

Or build a single tool:

#### 2.1 Spla

Build bundled Spla library.

```shell
python3 -m graphbench build spla
```

#### 2.2 Gunrock

Build bundled Gunrock library. The build automatically applies
`patches/gunrock-v2.2.0-atomic-fix.patch` (see [Patches](#patches)).

```shell
python3 -m graphbench build gunrock
```

#### 2.3 LaGraph

Build bundled SuiteSparse and LaGraph libraries.

```shell
python3 -m graphbench build lagraph
```

### 3. How to download data

Graphs are fetched **per graph** from
[Zenodo](https://doi.org/10.5281/zenodo.25309425) with MD5 verification
(cached in `dataset/cache/`, decompressed into [dataset](./dataset)):

```shell
python3 -m graphbench data download <graph-id>   # one graph
python3 -m graphbench data plan                  # feasibility plan (RAM + disk)
```

`graphbench run` does this automatically for whatever it needs. The legacy
single-archive path still works: download
[dataset.zip](https://drive.google.com/file/d/14RHaC_Ze_qoeb2GuhXOkirVaTvkRlv35/view?usp=share_link)
into the repo root, then `python3 -m graphbench data extract`.

### 4. How to prepare data

After dataset unpack into [dataset](./dataset) folder you have to run convert tool to prepare graphs.

```shell
python3 -m graphbench convert
```

This tool uses spla `convert.exe` to convert source `.mtx` files into undirected `.mtx` graphs.

### 5. How to run benchmarks

Benchmarks are recorded per host and per device. The registry of known hosts
and devices lives in [results/hosts.json](./results/hosts.json); measurements
are appended to [results/runs.jsonl](./results/runs.jsonl) (one JSON record per
tool × algorithm × graph run, with host/device metadata and avg/sd/min/max timings).

Host entries carry an `id` (a hardware slug, e.g. `ryzen-v100`), `os`, `cpu`,
`ram_gib` (and `swap_gib` where known), the device list, and per-tool versions.
Device entries carry optional attributes: `vendor` (nvidia/amd/intel/img/unknown),
`type` (cpu/gpu), `form_factor` (integrated/discrete, GPU only), `mobile` (bool,
discrete GPUs only), `memory_gb`, `cores`, and `label`. `cores` is the count of
the *smallest shader unit* of the GPU (CUDA cores, AMD SPs, Intel EU×8 ALUs,
...), the same convention as the original benchmark figures — it is used to
normalize throughput (nnz/s/core). `label` is the human-readable name shown by
the dashboard and figures (set by `graphbench label`); scripts key off
the device `id`, so labels are display-only and never affect the results.

#### 5.1 Register your host

Host registration is **fingerprint-driven**: the machine is identified by its
CPU model + GPU device names, so the same machine resolves to the same
registry entry on every run (no hostname guessing). On the machine you want
to benchmark:

```shell
python3 -m graphbench detect      # read-only survey; prints the suggested host id
python3 -m graphbench register    # merge this machine into results/hosts.json
```

`graphbench run`, `bench` and `smoke` do this automatically — a brand-new
machine is auto-registered under its derived hardware slug. The legacy
`graphbench collect --host=<slug> --merge` still works for manual control.

The survey detects the OS, CPU, OpenCL platforms/devices and tool versions.
OpenCL indices are taken from the spla binary's own ICD loader (authoritative
— `clinfo`'s alphabetical ordering is not what applications see); audit them
with `python3 -m graphbench opencl --audit`:

```shell
python3 -m graphbench collect             # print the detected host entry
python3 -m graphbench collect --merge     # merge it into results/hosts.json
```

Device ids are assigned deterministically: a small alias table maps known GPUs
to short stable ids (`v100`, `vega8`, `irisxe`, ...), and unknown devices fall
back to a slug of the vendor name. The host id is the `--host` value (default:
this machine's hostname) — pass a publish-safe slug, e.g. `--host=i5-irisxe`.
Re-running `--merge` is idempotent: curated device ids are kept, names and
versions are refreshed.

Once the host is registered, set display labels for its devices — the
human-readable names shown by the dashboard and figures. This step is
hardware-independent (it edits the registry, not the hardware), so it can be
run from any machine:

```shell
python3 -m graphbench label --host=<id>        # interactive
python3 -m graphbench label --all --yes        # fill derived defaults
```

Review the merged entry (device ids, labels, tool versions) before committing.

#### 5.2 Run benchmarks

Run all algorithms & graphs & tools on all devices of this host.

```shell
python3 -m graphbench bench
```

Select particular devices (comma separated, no space).

```shell
python3 -m graphbench bench --device=v100,pocl-cpu
```

Run particular tool for performance measurements. Use comma and no space to select multiple.

```shell
python3 -m graphbench bench --tool=[all, spla, lagraph, gunrock]
```

Run particular algorithm for performance measurements. Use comma and no space to select multiple.

```shell
python3 -m graphbench bench --algo=[all, bfs, sssp, pr, tc]
```

Run particular graphs. Small synthetic mock graphs (`synth1k`, `synth10k`,
`synth100k`) are generated by `graphbench synth` for quick smoke runs.

```shell
python3 -m graphbench bench --graph=synth1k,synth10k,synth100k
```

The host is resolved by fingerprint (override with `--host`); results are
appended to the per-host working file `results/runs_<host>.jsonl` (override
the target with `--out`). Re-running with `--resume` skips cells that already
have an `ok` record; `--rerun` forces them. The canonical
`results/runs.jsonl` is produced by merging the per-host files
(`python3 -m graphbench merge`).
Validate the results before committing:

```shell
python3 -m graphbench validate
```

See help for more options.

```shell
python3 -m graphbench bench -h
```

#### 5.3 Verify correctness

Timings are only meaningful if the answers are right. `graphbench verify`
runs each tool's built-in CPU-reference self-checks and reports PASS/FAIL:

```shell
python3 -m graphbench verify --host <host-id> --device <device> --tool <tool>
```

- **spla** — the examples always compute a naive CPU reference and compare
  (`CHECK acc` / `VERIFY:` lines).
- **gunrock** — `--validate` (GPU vs its own CPU reference).
- **lagraph** — built-in `LG_check_*` checks; requires a build with
  `LG_CHECK_RESULT=1` (apply `patches/lagraph-answer-check.patch`, see
  `scripts/lagraph_verify.sh`). PageRank is checked **sink-aware**: LAGraph's
  GAP method ignores sinks, so the expected rank sum is `1 − d·N/n` when the
  graph has isolated vertices.

Small-graph spot checks additionally compare answer dumps against the
pure-Python reference (`graphbench reference`).

### 6. Contributing results

To add results from your own hardware:

1. Clone the repo and init the submodules (step 1).
2. Run the pipeline: `python3 -m graphbench run` — it builds the tools,
   registers the host (fingerprint-driven), downloads the data this host can
   afford, and benches; re-running resumes where it left off.
3. Set device labels: `python3 -m graphbench label --host=<id>`.
4. Merge the working file into the canonical results:
   `python3 -m graphbench merge results/runs_<host>.jsonl` (or just
   `graphbench merge` to pick up `results/runs_<hostname>.jsonl`). If the host
   id in the working file is not registered yet, you are prompted for a
   publish-safe slug (no usernames or local hostnames — the format check
   can't enforce that); non-interactively, pass `--rename OLD=NEW --yes`. The
   merge unions the records with the canonical file (deduped per
   host/device/tool/algo/graph — a later error never discards an ok record),
   refreshes the host's registry entry, and validates before writing anything.
   The registry refresh surveys the **local** machine, so run `merge` on the
   host that produced the working file; to fold in records only (e.g. when
   consolidating another host's file), pass `--no-refresh` — `hosts.json` is
   left untouched and the host must already be registered.
6. Validate: `python3 -m graphbench validate`.
7. Commit `results/hosts.json` + `results/runs.jsonl` and open a pull request.

CI validates the results on the PR and, on merge, rebuilds the
dashboard and deploys it to GitHub Pages (also uploaded as a GitHub
Actions artifact). To render the dashboard locally:

```shell
python3 -m graphbench render dashboard   # -> dashboard/index.html (self-contained)
```

The dashboard derives everything (hosts, devices, tools, algorithms, graphs)
from the data, so new hardware needs no code changes. Its Data tab shows a
Hosts panel (OS, CPU, RAM, GPUs per host) alongside the raw records.

## Results

The live view of all results is the interactive dashboard (see
[Contributing results](#6-contributing-results)): it derives hosts, devices,
tools, algorithms and graphs from `results/` and is rebuilt by CI on every
merge.

Static figures (spla-README style, all sharing the same 9-graph set) live in
[docs/figures/](./docs/figures) and are regenerated deterministically:

```shell
python3 -m graphbench render figures                # PNG (150 dpi)
python3 -m graphbench render figures --formats pdf  # vector PDF (for LaTeX)
```

| Figure | Shows |
|:-------|:------|
| `nvidia_comparison` | spla (PoCL/CPU), spla (V100) and gunrock (V100) vs the LAGraph-on-CPU baseline, per algorithm |
| `gpu_scalability` | spla throughput in edges/s per smallest shader unit on all five GPUs, per algorithm |
| `igpu_comparison` | spla on three integrated GPUs (Vega 8, Iris Xe, PowerVR) vs LAGraph on each iGPU's own host CPU, per algorithm |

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

Rendering the static figures needs the optional `figures` extra
(matplotlib + numpy): `uv sync --extra figures`.

A self-hosted smoke CI (`.github/workflows/smoke.yml`) runs on every push to
`main` on the benchmark runner: it builds all tools (plus a LAGraph
verify-capable rebuild), cleans the stale per-host smoke file, then runs
`graphbench smoke --fresh` — tiny synthetic graphs on every available cell,
checked against the expected-capability floor in
[`metafiles/smoke_expectations.json`](./metafiles/smoke_expectations.json).
Runner hardware changes are a data change in that file, not a code change.

The runner is a curated host in the registry
(`i7-4790-gt1030-rx6750xt` in `results/hosts.json`), so the smoke run
resolves to it by fingerprint instead of auto-registering a throwaway entry.
Its `opencl` platform/device indices are deliberately absent from the
committed entry: spla's ICD-loader ordering can only be learned by running
spla on the box. The first `graphbench smoke` run on the runner enumerates
the mapping, fills in the missing indices, and saves them to the local
`hosts.json` (the CI working copy is discarded — commit the updated file
after the first run to make it permanent). Until then, the spla cells are
simply unavailable on that host.

## License

This project licensed under MIT License. License text can be found in the
[license file](./LICENSE.md).