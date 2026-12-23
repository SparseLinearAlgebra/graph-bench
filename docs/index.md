# graph-bench

A reproducible, cross-hardware benchmark of three graph-analysis frameworks:

| Tool | Stack | Runs on |
|:-----|:------|:--------|
| [spla](https://github.com/JetBrains-Research/spla) | OpenCL | GPUs *and* the host CPU (via PoCL) |
| [Gunrock](https://github.com/gunrock/gunrock) | CUDA / HIP | NVIDIA / AMD GPUs |
| [LAGraph](https://github.com/GraphBLAS/LAGraph) | SuiteSparse:GraphBLAS, OpenMP | the host CPU (baseline) |

Four algorithms — **bfs, sssp, pr, tc** — are measured on 18 sparse graphs
(15 real-world + 3 synthetic), on every (device, tool) cell each host
supports. The pipeline
is a pure-stdlib Python package: `python3 -m graphbench run` builds the
tools, registers the machine by hardware fingerprint, downloads the data the
host can afford, and benches — resuming where it left off.

Results from all hosts live in one canonical dataset
(`results/runs.jsonl` + `results/hosts.json`), visualized by the
[dashboard](../) (this site's root) and by the three static publication
figures below.

## The publication figures

All three figures share the same 9-graph set and are regenerated
deterministically from the canonical results:

```shell
python3 -m graphbench render figures                # PNG (150 dpi)
python3 -m graphbench render figures --formats pdf  # vector PDF (for LaTeX)
```

| Figure | Shows |
|:-------|:------|
| ![NVIDIA comparison](figures/nvidia_comparison.png){ width="90%" } | spla (PoCL/CPU), spla (V100) and gunrock (V100) vs the LAGraph-on-CPU baseline, per algorithm |
| ![GPU scalability](figures/gpu_scalability.png){ width="90%" } | spla throughput in edges/s per smallest shader unit on all five GPUs, per algorithm |
| ![iGPU comparison](figures/igpu_comparison.png){ width="90%" } | spla on three integrated GPUs (Vega 8, Iris Xe, PowerVR) vs LAGraph on each iGPU's own host CPU, per algorithm |

## Where to go next

- New here? Start with [Getting started](getting-started.md).
- Running your own hardware? [Running benchmarks](running.md) and
  [Results](results.md) (the contribute-a-PR flow).
- Curious how the pieces work? [Dataset](data.md), [Building
  tools](building.md), [Verifying correctness](verifying.md),
  [CI](ci.md).
- Something broke? [Troubleshooting](troubleshooting.md).
