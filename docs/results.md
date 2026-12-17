# Results

The canonical dataset is two committed files:

- `results/runs.jsonl` — one JSON record per tool × algo × graph × device ×
  host run.
- `results/hosts.json` — the host/device registry.

Everything else (dashboards, figures, summaries) is derived from these.

## Record schema (`runs.jsonl`)

One JSON object per line:

```json
{"ts":"...","host":"...","device":"...","tool":"spla|gunrock|lagraph","tool_version":"...",
 "algo":"bfs|sssp|pr|tc","graph":"...","params":{...},"status":"ok|error|skipped",
 "warmup_ms":0.0,"avg_ms":0.0,"sd_ms":0.0,"min_ms":0.0,"max_ms":0.0}
```

- `status:"ok"` — the five `*_ms` fields are present (mean/sd/min/max over
  the timed iterations after one warm-up).
- `status:"error"` — an `error` message instead of timings. Honest hardware
  limits (driver issues, OOM, hangs past the timeout) are recorded, not
  hidden.
- `status:"skipped"` — the graph was infeasible on this host (see
  [Dataset](data.md#feasibility)); the `error` field carries the reason.

**Dedupe rule.** Consumers resolve duplicates by **latest `ts` per
`(host, device, tool, algo, graph)`**, preferring `status:"ok"` — a
transient failure never discards a good record.

## Registry schema (`hosts.json`)

`{"hosts": [ ... ]}`. Each host:

- `id` — a **hardware slug** (e.g. `ryzen-v100`), the key used everywhere.
  Publish-safe: never a local hostname or username.
- `os`, `cpu` — auto-detected, refreshed on merge.
- `ram_gib`, `swap_gib` — curated.
- `devices` — list of device entries (below).
- `tools` — map `tool → version` for the tools built on that host.

Each device:

- `id` — the **stable key** all scripts key off (`host-cpu`, `pocl-cpu`,
  `v100`, `vega8`, `irisxe`, `rx6750xt`, `powervr`, ...). Deterministic:
  PoCL → `pocl-cpu`, then a small alias table, else a slug of the name.
- `name` — the raw vendor string (provenance).
- `label` — the **human-readable display name** (dashboard/figures).
  Display-only: scripts key off `id`, never `label`. Set by
  `graphbench label`.
- `vendor` (nvidia/amd/intel/img/unknown), `type` (cpu/gpu), `form_factor`
  (integrated/discrete, GPU only), `mobile` (bool, discrete GPUs only),
  `memory_gb`.
- `cores` — count of the GPU's **smallest shader unit** (CUDA cores, AMD SPs,
  Intel EU×8). Used to normalize throughput (nnz/s/core).
- `opencl` — `{platform, device}` indices **as seen by spla's embedded ICD
  loader** (authoritative; `clinfo` order is NOT reliable — see
  [Verifying correctness](verifying.md#opencl-index-stability)). Absent on
  `host-cpu`.

Display resolution order everywhere: `label ?? name ?? id`.

## Per-host working files

`run`/`bench`/`smoke` never touch the canonical files. They append to
gitignored per-host working files:

- `results/runs_<host>.jsonl` — benchmark records.
- `results/smoke_<host>.jsonl` — smoke-bench records.

The canonical `results/runs.jsonl` is only written by `merge`.

## Merge

`graphbench merge` folds one host's working file into the canonical results
and refreshes that host's registry entry:

```shell
python3 -m graphbench merge                          # the sole results/runs_<host>.jsonl
python3 -m graphbench merge results/runs_myhost.jsonl
python3 -m graphbench merge --rename old=new --yes   # non-interactive rename
python3 -m graphbench merge other-host.jsonl --no-refresh   # records only
```

With no argument, `merge` uses the sole `results/runs_<host>.jsonl` working
file (announcing which one it picked); with several present it refuses and
asks for an explicit path.

Semantics:

- **Incremental union.** Other hosts' records are never disturbed; re-merging
  the same working file is **idempotent**.
- **Dedupe** per `(host, device, tool, algo, graph)`: `status:"ok"`
  preferred, then latest `ts`.
- **Rename UX.** If the working file's host id is not registered, you are
  prompted for a publish-safe slug (the format is checked — lowercase
  dash-separated — but publish-safety is yours: never a username or local
  hostname). Non-interactively, `--rename OLD=NEW --yes` is required; a
  needed-but-unprovided rename refuses to run.
- **Registry refresh.** The host's entry is refreshed with the same merge
  rules as `collect --merge` (curated fields preserved; os/cpu/devices/tools
  refreshed from detection). The refresh surveys the **local** machine, so
  run `merge` on the host that produced the working file. To fold in records
  only (consolidating another host's file elsewhere), pass `--no-refresh`:
  `hosts.json` is left untouched and the host must already be registered.
- **Validate before writing.** The merged result is validated in memory;
  only then are the canonical files replaced (atomically, `hosts.json`
  first).
- `--render` rebuilds the dashboard afterwards.

## Validate

`graphbench validate` checks the committed dataset; it must pass before
committing results (CI runs it on every PR):

- `hosts.json`: top-level `hosts` list; unique host ids; each host has
  devices; each device has `id`/`vendor`/`type`/`name`, a valid `type`,
  consistent `form_factor`/`mobile` (GPU-only, discrete-only), and integer
  `opencl.platform`/`opencl.device` when present.
- `runs.jsonl`: every line is JSON with the required fields
  (`ts`, `host`, `device`, `tool`, `algo`, `graph`, `status`); host and
  device exist in the registry; tool/algo/graph are known; status is one of
  `ok|error|skipped`; `ok` records carry non-negative numeric timings.

```shell
python3 -m graphbench validate
```

## Summarize

`graphbench summarize` prints a markdown summary of `runs.jsonl`: coverage
matrix (host × device × tool → ok/error per algo), per-host graph coverage,
an error inventory, and key comparisons (spla-on-GPU vs lagraph-on-CPU
speedup, spla vs gunrock on the same GPU, spla per-core throughput).
