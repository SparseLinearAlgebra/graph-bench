# Getting started

## Prerequisites

The pipeline itself is **pure-stdlib Python ≥ 3.10** — no install step, no
runtime dependencies. The *tools under test* need their own toolchains;
`graphbench` preflights for them before building and tells you exactly what
is missing:

| Tool | Toolchain | Notes |
|:-----|:----------|:------|
| spla | `cmake`, `ninja`, an OpenCL ICD | the ICD is a GPU vendor driver (NVIDIA/AMD/Intel) and/or [PoCL](https://portablecl.org/) for the CPU device |
| gunrock | `cmake`, `patch`, `nvcc` (CUDA) and/or `hipcc` (ROCm) | one build per detected toolkit; both when both are present |
| lagraph | `cmake`, a C compiler | SuiteSparse:GraphBLAS is cloned and built automatically on first run |

A host with none of the GPU toolkits can still run lagraph (CPU baseline) and
spla-on-PoCL.

## Install options

### Bare checkout (recommended for benchmarking)

```shell
git clone https://github.com/SparseLinearAlgebra/graph-bench.git
cd graph-bench
git submodule update --init --recursive   # the four tools under test
python3 -m graphbench run
```

Works on any host with Python ≥ 3.10 — including exotic ones (the RISC-V
board in the dataset ran this way).

### uv (for development)

[uv](https://docs.astral.sh/uv/) manages the interpreter and the dev tools
(pytest, ruff, mypy) plus optional extras:

```shell
uv sync                        # dev tools
uv sync --extra figures        # + matplotlib/numpy (render figures)
uv sync --extra docs           # + mkdocs-material (documentation site)
uv run graphbench run
```

## First run

`python3 -m graphbench run` is the whole pipeline: build → host
resolution → data → bench. On a fresh machine expect:

1. **Builds** — spla, gunrock (per detected backend), lagraph +
   SuiteSparse:GraphBLAS. This is the slow part on first run (GraphBLAS
   dominates; the compact build keeps it manageable).
2. **Host registration** — the machine is fingerprinted (CPU model + GPU
   names) and matched against `results/hosts.json`; a brand-new machine is
   auto-registered under a derived hardware slug (e.g.
   `i7-4790-gt1030-rx6750xt`).
3. **Data** — the feasibility planner (free RAM + free disk) decides which
   graphs this host can run; the rest are recorded as `status:"skipped"`.
   Missing graphs are downloaded per-graph from Zenodo (MD5-verified, cached
   in `dataset/cache/`).
4. **Bench** — every applicable (device, tool, algo, graph) cell is timed and
   appended to the per-host working file `results/runs_<host>.jsonl`.

Interrupt it at any point and re-run: every stage resumes. See
[Running benchmarks](running.md) for the full flag reference.

## Sanity check

Before trusting timings, verify answers:

```shell
python3 -m graphbench verify --tool spla --device <your-device>
```

See [Verifying correctness](verifying.md).
