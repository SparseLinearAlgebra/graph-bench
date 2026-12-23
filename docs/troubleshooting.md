# Troubleshooting

## "required tool(s) not found on PATH"

The preflight check (see [Building tools](building.md#preflight-checks))
lists every missing tool and why it is needed. Install the named toolchain
and re-run — the build stage resumes, so already-built tools are not
rebuilt.

- `ninja` missing → `sudo apt install ninja-build` (or your distro's
  equivalent).
- `nvcc` / `hipcc` missing → install the CUDA / ROCm toolkit. gunrock is
  then simply skipped by `build`/`run` until the toolkit is present.
- `patch` missing → `sudo apt install patch`.

## Wrong OpenCL device / "OpenCL mapping mismatch" hard exit

Symptoms: the benchmark hard-exits with an OpenCL mapping mismatch, or
numbers look like they came from a different device.

Cause: spla's embedded ICD loader enumerates vendor `.icd` files in raw
`readdir()` order, which drifts from `clinfo` and can change between runs
(driver updates, ICD files added/removed). The `opencl` indices in
`results/hosts.json` went stale.

Fix:

```shell
python3 -m graphbench opencl --audit    # shows the table spla sees + mismatches
```

Update the `opencl.platform`/`opencl.device` values in `results/hosts.json`
to match the table (or re-run the audit after changing the ICD
configuration). Never take the indices from `clinfo`. See [Verifying
correctness](verifying.md#opencl-index-stability).

## OOM on big graphs

Symptoms: a cell records `status:"error"` with an OOM/kill message, or the
host freezes during `spla convert` on a huge graph.

The feasibility planner is conservative but not perfect (heuristic estimates
for graphs without a measured `peak_ram_gb`). Options:

- Let it be: the error record is honest data — it documents that the cell is
  infeasible on that host.
- Free RAM and re-run the cell (`--rerun` with a `--graph` filter).
- On disk-constrained hosts, batch: `data download <subset>` → `convert` →
  `run --graph <subset>` → `data clean <subset>`, repeat.

Known peaks: `twitter7` ≈ 47 GB, `mycielskian19` ≈ 21.6 GB (measured, in
the manifest).

## "this machine does not match any host in results/hosts.json"

The fingerprint (CPU model + GPU names) found no registry entry. Expected on
a brand-new machine for `bench`/`verify` (they do not auto-register) —
register it first:

```shell
python3 -m graphbench detect      # read-only survey; prints the suggested id
python3 -m graphbench register    # merge it into results/hosts.json
```

`run` and `smoke` auto-register new machines under their derived hardware
slug, so this error from them usually means the registry file is missing or
was not pulled.

## "fingerprint matches multiple hosts" (ambiguous)

Two registry entries describe the same hardware (e.g. the same machine
registered twice under different slugs). This is a hard stop by design —
auto-registering would add a third duplicate. Pass `--host=<id>` to pick
the right entry, then clean up the duplicate in `results/hosts.json`.

## MD5 mismatch on download

`data download` re-fetches once on an MD5 mismatch and then fails with a
clear error. Causes: a corrupted partial download (the `.part` + rename
scheme prevents most of these), or the manifest's MD5 disagreeing with the
Zenodo file (the manifest is wrong — recompute and fix it). Clear
`dataset/cache/<id>.mtx.gz` and retry.

## LAGraph build fails after moving the tree

The CMake cache encodes the source directory. If `deps/lagraph` or
`deps/graphblas` moved, `rm -f CMakeCache.txt` in the relevant build dir
(`deps/lagraph/build_git`, `deps/graphblas/build`) before reconfiguring, or
pass `--force_rebuild_lg` / `--force_rebuild_gb`.

## gunrock arch fallback warning

`warning: could not auto-detect the nvidia arch; falling back to '70'`
means `nvidia-smi` reported no usable compute capability (driver/GPU
mismatch, or no GPU visible). Check `nvidia-smi` works, then pass
`--arch` explicitly (e.g. `--arch 61` for a GT 1030, `--arch gfx1031` for
an RX 6750 XT).

## Driver mismatch (GPU visible to the OS but not to the tool)

- **spla** sees devices via OpenCL: if a GPU is missing from
  `graphbench opencl`, the vendor's OpenCL ICD is not installed/visible
  (or the driver predates OpenCL support for that GPU).
- **gunrock** needs the matching toolkit: an AMD GPU needs ROCm (`hipcc`),
  not just CUDA. A build for the wrong backend produces a binary that
  cannot see the GPU.
- **nvidia-smi works but CUDA apps fail** → driver/CUDA toolkit version
  skew; check `nvidia-smi`'s "Driver Version" against the installed CUDA
  toolkit.

## AMD/gunrock ROCm build failure

Symptom: the AMD (HIP) gunrock build fails inside rocthrust/rocPRIM/hipCUB
with `use of undeclared identifier '__CUDA_ARCH__'` / `__HIP_DEVICE_COMPILE__`,
or host-only calls (`throw`, `hipMalloc`, `std::system_error`) firing "compiling
for gfxNNNN" (the device pass).

Two distinct causes, both handled automatically by `graphbench build gunrock`:

- **`NV_IF_TARGET` host/device mis-routing.** rocthrust's `libcxx.h` includes
  `<cuda/std/version>` before its own HIP-aware `nv/target.h`, so the
  system-installed CCCL wins the shared `_NV__TARGET_MACROS` guard. That CCCL
  detection only recognizes NVCC/NVC++/clang-CUDA; under clang-based HIP it
  falls back to host-only, so `NV_IF_TARGET(NV_IS_HOST, …)` always takes the
  host branch in device code. Fixed by
  [`patches/rocm-libraries-hip-nv-if-target.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/rocm-libraries-hip-nv-if-target.patch),
  which re-asserts the dispatch from `__HIP_DEVICE_COMPILE__` (defined only in
  the device pass). Note `__CUDA_ARCH__` is **intentionally absent** from the
  HIP device pass by design (clang gates it on `!LangOpts.HIP`) — it is not a
  regression and downgrading ROCm does not change it.
- **rocm-libraries / ROCm version skew.** The rocm-libraries sparse-checkout
  (pinned by `gunrock-rocm-libraries-ref.patch`) must match the installed ROCm
  runtime; a mismatch surfaces as `__hip_assert` / `__hip_bfloat162` errors.
  Align the pin (`-DROCM_LIBRARIES_REF=rocm-X.Y.Z`) with the installed ROCm.
