# Dataset

The benchmark graphs are 18 sparse matrices — 15 real-world + 3 synthetic
(`mycielskian19`, `rgg_n_2_22_s0`, `rgg_n_2_23_s0`) — plus three tiny
synthetic smoke graphs (`synth1k`/`synth10k`/`synth100k`), generated locally
by `graphbench synth` (no download).

## The Zenodo dataset

The canonical dataset is published per-graph on
[Zenodo record 25309425](https://zenodo.org/records/25309425)
(DOI [10.5281/zenodo.25309425](https://doi.org/10.5281/zenodo.25309425)):
one gzip-compressed `.mtx` file per graph. The committed manifest
[`metafiles/zenodo_manifest.json`](https://github.com/SparseLinearAlgebra/graph-bench/blob/main/metafiles/zenodo_manifest.json)
lists
each graph's file, URL, **MD5** and size, plus a measured `peak_ram_gb` where
one exists.

Fetching is per-graph and MD5-verified:

```shell
python3 -m graphbench data download            # all graphs feasible on this host
python3 -m graphbench data download twitter7   # one graph
python3 -m graphbench data plan                # feasibility per graph (RAM + disk)
```

`download` fetches `dataset/cache/<id>.mtx.gz` (gitignored cache), verifies
the MD5 (one re-fetch on mismatch, then a hard error), and decompresses to
`dataset/<id>.mtx`. It is idempotent: a valid cache + `.mtx` pair is skipped
without any network traffic. `graphbench run` does all of this automatically
for whatever it needs.

## Feasibility

`data plan` (and the data stage of `run`) estimate, per graph, whether this
host can handle it:

- **RAM** — the manifest's measured `peak_ram_gb` wins when present
  (`twitter7` ≈ 47 GB, `mycielskian19` ≈ 21.6 GB); otherwise a documented
  heuristic: compressed size × 6 (gzip ratio) × 2 (the pipeline holds the
  matrix plus working copies at peak).
- **Disk** — cache + decompressed size vs free disk.

Graphs that do not fit are skipped (recorded as `status:"skipped"` by
`run`), so a 32 GB host simply does not attempt `twitter7`. On hosts with
limited free space, process graphs in batches and `data clean` between
batches:

```shell
python3 -m graphbench data clean [graph ...]   # delete .mtx and .conv
python3 -m graphbench data status              # presence + sizes + free disk
```

## The graphs

| Name | Vertices | Entries (converted) | Avg Deg | Sd Deg | Min Deg | Max Deg | Source |
|:-----|---------:|------:|--------:|-------:|--------:|--------:|:-------|
| bcsstk08 | 1.1K | 11.9K | 11.1 | 21.1 | 0.0 | 338.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/HB/bcsstk08.tar.gz) |
| 1138_bus | 1.1K | 2.9K | 2.6 | 1.8 | 1.0 | 17.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/HB/1138_bus.tar.gz) |
| bcsstk33 | 8.7K | 583.2K | 66.7 | 16.1 | 19.0 | 140.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/HB/bcsstk33.tar.gz) |
| coAuthorsCiteseer | 227.3K | 1.6M | 7.2 | 10.6 | 0.0 | 1372.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/coAuthorsCiteseer.tar.gz) |
| mycielskian19 | 393.2K | 903.2M | 2296.4 | 3950.8 | 0.0 | 196606.0 | [Matrix Market](http://sparse.tamu.edu/Mycielski/mycielskian19) |
| coPapersDBLP | 540.5K | 30.5M | 56.4 | 66.2 | 0.0 | 3299.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/coPapersDBLP.tar.gz) |
| amazon-2008 | 735.3K | 7.0M | 9.6 | 7.6 | 0.0 | 1077.0 | [Matrix Market](http://sparse.tamu.edu/LAW/amazon-2008) |
| hollywood-2009 | 1.1M | 112.8M | 98.9 | 271.9 | 0.0 | 11467.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/LAW/hollywood-2009.tar.gz) |
| belgium_osm | 1.4M | 3.1M | 2.2 | 0.5 | 0.0 | 10.0 | [Matrix Market](http://sparse.tamu.edu/DIMACS10/belgium_osm) |
| roadNet-CA | 2.0M | 5.5M | 2.8 | 1.0 | 0.0 | 12.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/roadNet-CA.tar.gz) |
| com-Orkut | 3.1M | 234.4M | 76.3 | 154.8 | 0.0 | 33313.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/com-Orkut.tar.gz) |
| cit-Patents | 3.8M | 33.0M | 8.8 | 10.5 | 0.0 | 793.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/cit-Patents.tar.gz) |
| rgg_n_2_22_s0 | 4.2M | 60.7M | 14.5 | 3.8 | 0.0 | 36.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/rgg_n_2_22_s0.tar.gz) |
| soc-LiveJournal | 4.8M | 85.7M | 17.7 | 52.0 | 0.0 | 20333.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/SNAP/soc-LiveJournal1.tar.gz) |
| indochina-2004 | 7.4M | 302.0M | 40.7 | 329.6 | 0.0 | 256425.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/LAW/indochina-2004.tar.gz) |
| rgg_n_2_23_s0 | 8.4M | 127.0M | 15.1 | 3.9 | 0.0 | 40.0 | [SuiteSparse](https://suitesparse-collection-website.herokuapp.com/MM/DIMACS10/rgg_n_2_23_s0.tar.gz) |
| road_central | 14.1M | 33.9M | 2.4 | 0.9 | 0.0 | 8.0 | [Matrix Market](http://sparse.tamu.edu/DIMACS10/road_central) |
| twitter7 | 41.7M | 2405.0M | 57.7 | 401.5 | 0.0 | 2997490.0 | [Matrix Market](http://sparse.tamu.edu/SNAP/twitter7) |

"Entries (converted)" is the entry count of the converted `.conv` edge list —
the **undirected closure** every tool benchmarks. For the 14 symmetric-banner
graphs it is 2× the stored upper-triangle count (e.g. `coAuthorsCiteseer` has
≈ 814K undirected edges); for the 4 general/directed-banner graphs
(`cit-Patents`, `soc-LiveJournal`, `indochina-2004`, `twitter7`) it is stored ∪
reverse (≤ 2× stored, reciprocal pairs collapse). spla reaches the same closure
via `--undirected` (the loader auto-expands symmetric banners and adds reverse
arcs for the directed ones), so all three tools measure the same graph.

Per-algorithm coverage: bfs and sssp run on all 18; pr on 17 (no
indochina-2004); tc on 13.

## Two input formats

The tools do not all read the same file:

- **spla** reads the raw 1-based `.mtx` (`dataset/<id>.mtx`).
- **Gunrock and LAGraph** read the 1-based `.conv` edge list
  (`dataset/<id>.conv`), produced by spla's `convert` tool:

  ```shell
  python3 -m graphbench convert            # all graphs
  python3 -m graphbench data convert <g>   # one graph (same thing)
  ```

  Building spla is therefore a prerequisite for dataset preparation.

The `.conv` is a **weighted** `real general` edge list (`i j w`, 1-based,
undirected closure, self-loops removed) — the same weights spla reads from
the `.mtx` (pattern files get weight 1.0), so all three tools solve the
same weighted problem. `spla convert` writes weights via
`patches/spla-weighted-conv.patch`; Gunrock's driver preserves them when
rewriting the `.conv` as a symmetric temp file, and LAGraph's `sssp_demo`
keeps FP64 weights via `patches/lagraph-sssp-fp64.patch`. A `.conv` left
over from the old unweighted format (`pattern` banner) is treated as stale
and regenerated automatically by `run`/`smoke`/`data convert`.

Two graphs (`1138_bus`, `bcsstk08`) have negative weights and a negative
cycle reachable from the default source (vertex 0): shortest paths are
then undefined and every relaxation-based tool loops forever. Their `sssp`
cells are skipped for all tools (flagged `negative-cycle-from-source` in
`metafiles/dataset.json`); other algorithms on them run normally.

## Legacy zip path

The pre-Zenodo single-archive flow still works: download the ~8.7 GB
[dataset.zip](https://drive.google.com/file/d/14RHaC_Ze_qoeb2GuhXOkirVaTvkRlv35/view?usp=share_link)
into the repo root, then

```shell
python3 -m graphbench data extract [graph ...]   # pull .mtx files out of the zip
```
