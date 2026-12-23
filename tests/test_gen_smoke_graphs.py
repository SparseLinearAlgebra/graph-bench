"""Tests for gen_smoke_graphs: the synthetic smoke graph metadata must be
honest about what the benchmark actually measures.

Every tool benchmarks the UNDIRECTED CLOSURE (spla via --undirected,
gunrock/lagraph via the .conv edge list), so the declared nnz (3rd field of
"size") must equal the closure's arc count -- stored ∪ reverse, self-loops
counted once -- NOT the MTX's one-entry-per-edge storage. The declared "type"
must be "unordered" (both directions) so the dashboard halves nnz to recover
the undirected edge count. This guards against the metadata drifting from the
measured problem (the old bug declared nnz = len(edges) with type "directed"
while the tools measured the 2x closure, a 2x undercount in normalization).
"""

import json

from graphbench import config
from graphbench import gen_smoke_graphs as gsg


def _mtx_lines(path):
    """Non-comment, non-blank lines of a MatrixMarket coordinate file."""
    return [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("%")]


def _count_mtx_entries(path):
    """Number of data (edge) entries: all non-comment lines minus the dims line."""
    return len(_mtx_lines(path)) - 1  # lines[0] is the "rows cols nnz" dims line


def test_declared_nnz_equals_undirected_closure(tmp_path):
    # For every synth graph: the MTX stores ONE entry per undirected edge
    # (directed banner, upper triangle), but the declared nnz is the
    # UNDIRECTED CLOSURE arc count (what every tool benchmarks) -- stored ∪
    # reverse, self-loops counted once. The synth generator emits unique,
    # loop-free, one-direction edges, so the closure is exactly 2*m arcs.
    for name, (n, m) in gsg.GRAPHS.items():
        edges = gsg.generate(n, m, gsg.SEED)
        mtx = tmp_path / f"{name}.mtx"
        gsg.write_mtx(mtx, n, edges)

        # The MTX stores one entry per edge (directed banner); its dims line
        # reflects the stored count, not the closure.
        mtx_entries = _count_mtx_entries(mtx)
        assert mtx_entries == len(edges) == m
        dims = _mtx_lines(mtx)[0]
        assert dims == f"{n} {n} {mtx_entries}"

        # The declared nnz is the undirected-closure arc count, and the type is
        # "unordered" (both directions) so the dashboard halves it to recover
        # the undirected edge count.
        entry = gsg.dataset_entry(name, n, edges)
        declared_nnz = int(entry["size"].split()[2])
        assert declared_nnz == gsg.undirected_closure_count(edges)
        assert declared_nnz == 2 * m
        assert entry["type"] == "unordered"


def test_committed_dataset_json_synth_entries_consistent():
    # The committed metafiles/dataset.json synth entries must match what the
    # generator produces (guards against a hand-edit drifting from the code).
    meta = json.loads((config.METAFILES / "dataset.json").read_text())
    by_file = {g["source-file"]: g for g in meta["graphs"]}
    for name, (n, m) in gsg.GRAPHS.items():
        edges = gsg.generate(n, m, gsg.SEED)
        expected = gsg.dataset_entry(name, n, edges)
        committed = by_file[f"{name}.mtx"]
        assert committed == expected, f"{name}: committed dataset.json entry drifted from generator"


def test_register_is_idempotent_from_first_run(tmp_path):
    # Simulate `graphbench synth` on a fresh checkout: run the registration
    # against a copy of the committed dataset.json. The FIRST run must
    # reproduce it byte-for-byte (order + content) -- the in-place update
    # preserves each synth entry's position -- and a second run is a no-op.
    committed = (config.METAFILES / "dataset.json").read_bytes()
    meta_copy = tmp_path / "dataset.json"
    meta_copy.write_bytes(committed)
    dataset_dir = tmp_path / "dataset"

    gsg._register(dataset_dir, meta_copy)
    assert meta_copy.read_bytes() == committed, "first synth run rewrote dataset.json"

    gsg._register(dataset_dir, meta_copy)
    assert meta_copy.read_bytes() == committed, "second synth run rewrote dataset.json"
