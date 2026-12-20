# Running benchmarks

`graphbench run` is the one-command pipeline: **build → host → data →
bench**. Each stage is skipped when its outcome is already present, so a
second invocation resumes instead of repeating work.

```shell
python3 -m graphbench run
```

> **New machine?** Run `python3 -m graphbench doctor` first — a read-only
> preflight that shows the per-device tool plan and any missing prerequisites
> (GPU toolkit, OpenCL ICD, CUDA version) before you commit to a long build.
> See [New hardware](new-hardware.md#preflight-see-the-plan-first-recommended).

## Flags

| Flag | Default | Meaning |
|:-----|:--------|:--------|
| `--host` | auto-detect | Host id from `results/hosts.json`. Default: resolve this machine by hardware fingerprint; a brand-new machine is auto-registered under its derived slug. Pass explicitly to disambiguate (an ambiguous fingerprint hard-stops and asks for it). |
| `--device` | `all` | Device id(s) from the host's registry entry, comma separated (no spaces), or `all`. |
| `--algo` | `all` | `all`, or a comma-separated subset of `bfs, sssp, pr, tc`. |
| `--tool` | `all` | `all`, or a comma-separated subset of `spla, gunrock, lagraph`. |
| `--graph` | all of each algo | Comma-separated graph ids (see [Dataset](data.md) for the list). Unknown ids are a hard error. |
| `--num-iterations` | `10` | Timed iterations per cell (after one warm-up). spla needs ≥ 3 for a meaningful stdev. |
| `--source` | `0` | Source vertex for bfs/sssp/etc. |
| `--timeout` | `3600` | Per-run timeout in seconds; a hung tool then records an error instead of stalling the pipeline. `0` = no timeout. |
| `--out` | `results/runs_<host>.jsonl` | Jsonl file to append results to. |
| `--rerun` | off | Re-run cells that already have an `ok` record in the target file. |
| `--j` | `nproc` | Threads used to build (logical CPU count; 4 only when the CPU count is undeterminable). |
| `--backend` | auto-detect | gunrock backend: `nvidia` or `amd` (default: from `nvcc`/`hipcc` on PATH). |
| `--arch` | auto-detect | gunrock target arch (default: `nvidia-smi` / `rocminfo`). |
| `--skip-build` | off | Skip the build stage entirely (tools already built). |

## Selection

Selection is the cross product of the selected **devices × tools × algos ×
graphs**, filtered to what each device can actually run:

- **spla** runs on any device with an `opencl` mapping in the registry —
  GPU devices *and* PoCL CPU devices.
- **gunrock** runs on nvidia/amd GPU devices (the backend must have been
  built for it).
- **lagraph** runs on the `host-cpu` device.

Examples:

```shell
# one cell: lagraph on the CPU, bfs on one graph
python3 -m graphbench run --graph synth1k --algo bfs --tool lagraph

# everything on one GPU, two algorithms
python3 -m graphbench run --device=v100 --algo bfs,pr

# re-measure the cells that already succeeded
python3 -m graphbench run --rerun
```

## Resume and `--rerun`

Results are appended to the **per-host working file**
`results/runs_<host>.jsonl` (gitignored; override with `--out`). On start,
`run` loads the cells that already have an `ok` record in that file and
skips them — an interrupted campaign continues where it stopped. `--rerun`
drops that resume set and re-measures everything selected.

The canonical `results/runs.jsonl` is *not* written by `run` — it is produced
by [`graphbench merge`](results.md#merge), so local runs never dirty the
committed dataset.

## Infeasible graphs

Before downloading, the feasibility planner estimates each graph's peak RAM
(measured value from the manifest when present, otherwise a documented
heuristic) and its disk footprint, against this host's free RAM and disk.
Graphs that do not fit are **not** attempted: one `status:"skipped"` record
per (device, tool, algo) cell is written (once — re-runs don't duplicate
them), with the reason in the `error` field, e.g.
`infeasible on this host: needs ~47.0 GB RAM, 31.0 GB available`. This keeps
small hosts honest: the canonical dataset documents *which* cells were
infeasible *where*, instead of failing the run.

## The lower-level loop: `graphbench bench`

`bench` is the benchmark stage alone (no build, no data, no host
registration beyond resolution) — useful when the data is already prepared
and you want to drive the loop directly:

```shell
python3 -m graphbench bench --device=v100,pocl-cpu --tool=spla --algo bfs
```

Same selection flags as `run`, plus `--resume` (skip cells that already have
an `ok` record in the target file — opt-in for `bench`, the default for
`run`) and `--rerun` (re-run cells even if they have an `ok` record;
overrides `--resume`).
