# New hardware

Contributing results from a machine that is new to the dataset — a new CPU
architecture (ARM64/aarch64, RISC-V), a new GPU architecture (e.g. Blackwell
`sm_121`), or a SoC with unified memory (e.g. the NVIDIA DGX Spark / GB10
Grace-Blackwell: ARM64 CPU, Blackwell GPU, 128 GB unified memory).

The pipeline is data-driven: adding new hardware needs **no code changes** —
just new records. This page covers what to expect per tool, the contribution
flow, and the pitfalls specific to new/exotic hardware.

## What makes a host "exotic"

- **New CPU architecture** — e.g. ARM64/aarch64 (DGX Spark, Jetson) or
  RISC-V (already in the dataset). The pipeline itself is pure-stdlib Python
  and runs anywhere; the *tools under test* are what vary.
- **New GPU architecture** — e.g. Blackwell `sm_121` (GB10). The CUDA
  toolkit must support the arch and the tool's kernels must compile for it.
- **SoC / unified memory** — CPU and GPU share one memory pool (GB10:
  128 GB unified; Jetson). The feasibility planner plans against system RAM,
  which is the same pool the GPU draws from.

### What to expect per tool

| Tool | Runs on | Expectation on brand-new hardware |
|:-----|:--------|:----------------------------------|
| lagraph | CPU (OpenMP) | **The safe bet.** Pure C, built from source on any architecture. |
| gunrock | NVIDIA/AMD GPU (CUDA/HIP) | May need verification on a brand-new GPU arch: the CUDA toolkit must support it and the kernels must compile for it. It might not work first try. |
| spla | GPU + PoCL CPU (OpenCL) | May need verification: it needs the vendor's OpenCL ICD to support the GPU. On NVIDIA the OpenCL path is de-maintained (see [Troubleshooting](troubleshooting.md#opencl-on-nvidia-spla)). It might not work first try. |

A tool that fails to build or run is skipped (with a warning), not fatal — a
partial setup still yields results for the tools that do work, and the
`status:"error"` / `status:"skipped"` records document the gaps honestly.

## Preflight: see the plan first (recommended)

Before committing to a long build on a new machine, run the read-only
capability preflight to see exactly what `graphbench run` will do and to catch
gaps early (a missing GPU toolkit, no OpenCL ICD, a CUDA too old for the
arch):

```shell
python3 -m graphbench doctor
```

It prints a per-device plan (which tools can target each device and why), the
prerequisites that are missing, and the resulting bench plan. It is strictly
read-only — it never builds, registers, downloads, or writes anything. GPUs
are detected via `nvidia-smi` / `rocminfo`, so a GPU with no OpenCL ICD (e.g.
the DGX Spark) is still reported and planned for gunrock. Flags: `--strict`
(exit non-zero if nothing is runnable, for CI) and `--json` (machine-readable).
For the authoritative "what does spla actually see" OpenCL mapping, use
`graphbench opencl --audit`.

## The contribution flow

0. **Preflight** (recommended): `python3 -m graphbench doctor` — see the plan
   and catch capability gaps before the build (above).

1. **Run the pipeline** on your host (see [Getting
   started](getting-started.md)):

   ```shell
   python3 -m graphbench run
   ```

2. **Merge** the per-host working file into the canonical results — **on the
   host that produced the results** (see [Results](results.md#merge)):

   ```shell
   python3 -m graphbench merge
   ```

   `merge` re-surveys the **local** machine to refresh the host's registry
   entry, so it must run where the results were produced (to fold in records
   only, elsewhere, pass `--no-refresh`).

3. **Validate** — must pass (CI re-runs it on the PR):

   ```shell
   python3 -m graphbench validate
   ```

4. **Commit** `results/hosts.json` + `results/runs.jsonl` and **open a PR to
   `dev`** (see [Contributing](contributing.md) for the branch model and
   commit conventions).

## Curating the registry entry

After `merge`, review your host's entry in `results/hosts.json`:

- **Auto-detected:** `os`, `cpu` (ARM64 hosts are detected properly — no
  more `"unknown"`), the device list (`id`, `name`, `vendor`, `type`,
  `opencl` mapping), and the `tools` versions.
- **GPU specs from the spec table:** for GPUs known to
  `metafiles/gpu_specs.json`, `cores`, `memory_gb`, and `form_factor` are
  auto-populated from the table. **Curated values in `hosts.json` still
  win** — a hand-set value is never overwritten by the table. SoC GPUs
  (GB10, Jetson, …) are classified `form_factor: "integrated"`.
- **Unknown GPU:** if your GPU is not in the spec table, set `cores` (count
  of the GPU's smallest shader unit — CUDA cores, AMD SPs, Intel EU×8 — used
  to normalize throughput), `memory_gb`, and `form_factor` by hand in
  `hosts.json`.
- **Curated by hand (as always):** `ram_gib`, `swap_gib`, and display
  `label`s (`python3 -m graphbench label --host=<id>`).

### Adding a GPU to the spec table

If you are confident in your GPU's specs, add it to
`metafiles/gpu_specs.json` so future runs auto-populate them: an entry keyed
by the GPU name with its `cores`, `memory_gb`, and `form_factor`. Only add
specs you are sure of — `cores` feeds the per-core throughput normalization
across the whole dataset.

## Smoke-testing your own host

`graphbench smoke` is a cheap pipeline regression test: tiny synthetic graphs
on every available cell, no downloads.

The capability floor in `metafiles/smoke_expectations.json` describes the
**self-hosted runner**. On any other host the floor is **skipped** (with a
message) — the tiny-graph sanity run still happens on every available cell.
Overrides:

- `--no-floor` — skip the floor even on the runner.
- `--enforce-floor` — enforce the floor on a non-runner host (e.g. you are
  replicating the runner's setup).

```shell
python3 -m graphbench smoke
python3 -m graphbench smoke --enforce-floor
```

> **On the runner (or with `--enforce-floor`):** the floor requires lagraph
> **verify-PASS**, which needs the answer-check instrumentation
> (`LG_CHECK_RESULT=1`). A plain `graphbench build` does not apply it, so the
> lagraph floor cell fails with `verify WARN`. Run
> `scripts/lagraph_verify.sh <host-id>` (patch + rebuild) before the smoke —
> CI does this in a dedicated step (see [CI](ci.md#track-3-self-hosted-pipeline)).

## Pitfalls

| Pitfall | What happens | Fix |
|:--------|:-------------|:----|
| gunrock arch auto-detection | The build auto-detects the target arch from `nvidia-smi` / `rocminfo`. If detection fails and no `--arch` is passed, the build **fails** with a clear error instead of silently targeting an old arch. | Ensure `nvidia-smi` works and reports the GPU's compute capability; otherwise pass `--arch` explicitly (e.g. `--arch 121` for Blackwell `sm_121`, `--arch gfx1031` for an RX 6750 XT). |
| lagraph `--gb_download` on ARM | The prebuilt conda-forge GraphBLAS tarball is **x86-64 only**. On ARM the build warns loudly and steers you to the default source build. | Don't use `--gb_download` on ARM — use the default source build (GraphBLAS is cloned and built automatically). |
| Fork PRs and the self-hosted pipeline | PRs from forks cannot trigger the self-hosted pipeline. | That pipeline exercises the **maintainer's** runner, not your hardware — it does not block your contribution. The hosted CI (validate + docs) still runs on your PR. |
