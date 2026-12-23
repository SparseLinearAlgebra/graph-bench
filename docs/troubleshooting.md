# Troubleshooting

## "required tool(s) not found on PATH"

The preflight check (see [Building tools](building.md#preflight-checks))
lists every missing tool and why it is needed. Install the named toolchain
and re-run — the build stage resumes, so already-built tools are not
rebuilt.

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
python3 -m graphbench opencl --fix      # rewrites the stale indices in hosts.json
```

`--fix` re-resolves each device by identity (vendor + name, never guessing) and
updates the `opencl.platform`/`opencl.device` values in `results/hosts.json` to
match the table. A device it cannot resolve unambiguously is left untouched and
reported — fix that one by hand. Note that `bench`/`run` already *auto-repair*
a stale mapping in memory and continue (so a one-off drift no longer blocks a
run); `--fix` is what makes the correction permanent in the committed registry.
Never take the indices from `clinfo`. See [Verifying
correctness](verifying.md#opencl-index-stability).

## OpenCL on NVIDIA (spla)

NVIDIA's OpenCL driver path is de-maintained: new NVIDIA GPUs (and new
drivers) may not expose a conformant OpenCL device at all, and the runtime
that does exist may be incomplete. Symptoms of a broken/non-conformant
runtime:

- the GPU is missing from `graphbench opencl` (spla's enumeration) even
  though `nvidia-smi` sees it;
- spla cells record `status:"error"` (crashes, timeouts, init failures);
- spla answers fail verification (`verify` FAIL/WARN) — a non-conformant
  runtime can produce wrong results, not just failures.

What to do: accept that spla cells may be **absent or suspect** on new
NVIDIA hardware — that is honest data, not a bug in your setup. The error
records document it automatically; **note it in the PR** so the dataset
records the gap. The other tools (gunrock via CUDA, lagraph on the CPU) are
unaffected.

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

## Results from two machines interleaved under one host id

Symptom: records from two physically distinct machines appear under a single
host id (interleaved timestamps, performance that jumps between runs).

Cause: `run`/`bench` resolve the host by hardware fingerprint (CPU model +
GPU names). Two machines with identical CPUs and GPUs match the *same*
registry entry and silently share it — the ambiguity hard-stop above only
fires when a fingerprint matches *two registry entries*, not when two
machines share one entry. Both machines then append to the same per-host
working file.

Fix: register the second machine under a distinct id
(`python3 -m graphbench register --host <other-slug> --force` — its
fingerprint already matches the first machine's entry, so `--force` is
required), then pass `--host` explicitly on both machines. Once both
entries exist, auto-resolution on either machine hard-stops as ambiguous —
that is the reminder to keep passing `--host`.

## Smoke floor fails: lagraph `verify WARN` on the runner

Symptom: `graphbench smoke` on the self-hosted runner (or with
`--enforce-floor`) fails the capability floor with
`floor lagraph/host-cpu: verify WARN (need PASS)`.

Cause: the floor requires lagraph verify-PASS, which needs the answer-check
instrumentation (`LG_CHECK_RESULT=1` + `ANSWER_DUMP`). A plain
`graphbench build` produces the lagraph demos without it, so `verify` finds
no check line and reports WARN. CI sidesteps this with a dedicated
"LAGraph verify-capable rebuild" step (see [CI](ci.md#track-3-self-hosted-pipeline)).

Fix: run `scripts/lagraph_verify.sh <host-id>` (applies
`patches/lagraph-answer-check.patch` and rebuilds the four benchmark demos),
then re-run the smoke.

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

## gunrock arch detection failure

When the target arch cannot be auto-detected (`nvidia-smi` / `rocminfo`
reported no usable compute capability — driver/GPU mismatch, or no GPU
visible) and no `--arch` is passed, the build **fails** with a clear error
telling you to pass `--arch` — it no longer silently falls back to an old
arch. Check `nvidia-smi` works, then pass `--arch` explicitly (e.g.
`--arch 61` for a GT 1030, `--arch 121` for a Blackwell `sm_121`,
`--arch gfx1031` for an RX 6750 XT).

## New GPU architecture (e.g. Blackwell sm_121)

Software support for a brand-new GPU architecture may be immature. Three
distinct failure modes — tell them apart before fixing the wrong thing:

1. **Arch misdetection** — the build targeted the wrong arch. Symptom: the
   build succeeds, but the binary fails at runtime with "no kernel image is
   available for execution on the device" (`cudaErrorNoKernelImageForDevice`).
   How to tell: compare the arch the build used (printed as "Auto-detected
   nvidia arch: NN", or your `--arch`) against the GPU's actual compute
   capability (`nvidia-smi --query-gpu=compute_cap --format=csv,noheader`).
   A mismatch means detection saw a different/older GPU, or `nvidia-smi`
   misreports. Fix: make `nvidia-smi` report the right GPU, or pass `--arch`
   explicitly (e.g. `--arch 121` for `sm_121`).
2. **Kernel won't run** — the arch is supported by the toolkit and the build
   targeted it, but the tool's kernels still fail to compile or launch for
   it (arch-specific code paths, missing PTX, …). Symptom: a build failure
   mentioning the arch, or a launch/runtime error despite a matching arch.
   Fix: usually a tool/toolkit version problem — try a newer CUDA toolkit
   and/or a newer tool revision; if it persists, it is a genuine gap (see
   below).
3. **Genuinely unsupported arch** — the installed CUDA toolkit predates the
   arch. Symptom: the build fails because nvcc does not recognize the arch
   (e.g. "unsupported gpu architecture 'compute_121'"). Fix: upgrade the
   CUDA toolkit to a release that supports the arch (e.g. CUDA 13.x for
   Blackwell `sm_121`).

In all three cases the first things to check are the same: `nvidia-smi`
works and reports the expected compute capability, and the build's target
arch matches it (pass `--arch` to be explicit).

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

## ARM64 notes

Anything architecture-specific a contributor on an ARM64 host (e.g. the
DGX Spark / GB10 Grace-Blackwell SoC) should know:

- **lagraph:** use the default source build. `--gb_download` (the prebuilt
  conda-forge GraphBLAS tarball) is **x86-64 only** — on ARM the build warns
  loudly and steers you to the source build, which clones and builds
  GraphBLAS automatically.
- **gunrock:** arch auto-detection relies on `nvidia-smi`. On a new
  ARM64 + GPU SoC (e.g. GB10, Blackwell `sm_121`), make sure `nvidia-smi`
  works and reports the compute capability; otherwise the build fails asking
  for `--arch` (pass `--arch 121` for `sm_121`). See [gunrock arch detection
  failure](#gunrock-arch-detection-failure).
- **CPU detection:** ARM64 hosts are detected properly — the registry `cpu`
  field carries the real model string, not `"unknown"`.
- **Unified memory (SoCs):** the feasibility planner plans against system
  RAM, which on a SoC is the same pool the GPU draws from — expect more
  `status:"skipped"` records for the biggest graphs than on a host with
  separate GPU memory.
- **spla:** needs an OpenCL ICD — the vendor's GPU driver (see [OpenCL on
  NVIDIA](#opencl-on-nvidia-spla)) and/or [PoCL](https://portablecl.org/) for
  the CPU device.
