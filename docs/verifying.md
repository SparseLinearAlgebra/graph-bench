# Verifying correctness

Timings are only meaningful if the answers are right. `graphbench verify`
runs each tool's built-in CPU-reference self-checks and reports PASS/FAIL:

```shell
python3 -m graphbench verify --host <host-id> --device <device> --tool <tool>
# plus: --algo, --graph, --niters (default 1), --source, --timeout (default 600 s, 0 = off)
```

## Per-tool checks

- **spla** — the examples always compute a naive CPU reference and compare
  the GPU result to it, printing `CHECK acc` (stdout) and, on any mismatch,
  `VERIFY:` lines (stderr). The mismatch branch is a plain `if` (not only
  `assert`), so it fires in Release builds too. **PASS** iff `CHECK acc` is
  present and no `VERIFY:` line appears.
- **gunrock** — the example runs with `--validate` (GPU vs its own CPU
  reference) and prints `Number of errors : N`. **PASS** iff N == 0.
- **lagraph** — requires a build with `LG_CHECK_RESULT=1` (apply
  [`patches/lagraph-answer-check.patch`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/patches/lagraph-answer-check.patch);
  `scripts/lagraph_verify.sh` automates patch + rebuild). bfs/sssp run the
  built-in slow-reference checks (`LG_check_bfs` / `LG_check_sssp`) on trial
  0; tc compares the demo's count against the brute-force `LG_check_tri`; pr
  has no built-in check, so the demo's `ANSWER_DUMP` ranks are sanity-checked
  against a bound: the rank sum S must lie in `[1 − d, 1]` (damping
  d = 0.85, so 0.15 ≤ S ≤ 1) and every rank must be ≥ 0. LAGraph's GAP
  method ignores sinks, so rank mass leaks at vertices with no outgoing
  edges and S < 1; exactly how much leaks depends on how much rank reaches
  the sinks, so the check uses the bound rather than a point estimate (the
  old `1 − d·N/n` formula assumed sinks receive no inflow and false-FAILED
  sink-heavy graphs).

Small-graph spot checks additionally compare answer dumps against the
pure-Python reference:

```shell
python3 -m graphbench reference bfs <graph.conv> [source]
python3 -m graphbench reference compare <kind> <graph.conv> <dumpfile> [source]
```

`reference` computes bfs/sssp distances, PageRank (power iteration, damping
0.85) and triangle counts in plain Python (stdlib only — it also runs on
RISC-V hosts).

## OpenCL index stability

spla statically links its own ICD loader, which enumerates vendor `.icd`
files in raw `readdir()` order. That order:

- differs from `clinfo -l` (alphabetical), and
- can change between runs (ICD files added/removed, e.g. by driver updates).

The `opencl: {platform, device}` indices in `results/hosts.json` are
therefore **as seen by spla's loader**, not by `clinfo`. A stale mapping
silently runs the benchmark on the wrong device.

Mitigations:

1. **Audit / repair** — `python3 -m graphbench opencl` prints the mapping table
   as spla sees it; `--audit` checks it against the registry entries and reports
   mismatches; `--fix` re-resolves each device by identity (vendor + name, never
   guessing) and rewrites the stale `opencl.platform`/`device` values in
   `hosts.json` (it also fills in missing mappings). A device that cannot be
   resolved unambiguously is left untouched and reported for manual attention.
2. **Auto-repair + hard exit** — `benchmark.py` verifies the mapping before
   running spla. A *stale* mapping is first repaired by identity (the same
   never-guess matcher as `--fix`): if that clears every problem, the run
   continues on the corrected device (in memory only — `hosts.json` is left for
   `graphbench opencl --fix` to persist). It still **hard-exits** rather than
   produce numbers for the wrong device when the mapping *cannot be verified at
   all* (a device that can't be resolved unambiguously, or the `opencl_enum`
   tool fails — e.g. spla not built or no OpenCL ICD). Running spla on an
   unverified mapping risks the wrong device or a silent CPU fallback, so it
   refuses to continue. (The check is skipped when spla will not run — filtered
   out or not built.)

Since spla ≥ b7d2159 (gh-235), `set_device` falls back to CPU devices on
GPU-less platforms, so the table also lists PoCL CPU devices (marked
`[cpu]`, vendor `pocl_cpu`); they are valid `opencl` targets in
`hosts.json`.
