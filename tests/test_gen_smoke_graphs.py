"""Tests for gen_smoke_graphs: the synthetic smoke graph metadata must match
the MTX file it emits.

The declared nnz (3rd field of "size") must equal the number of entries
actually written to the MTX, and the declared "type" must describe that
storage. This guards against the metadata drifting from the file again (the
old bug declared nnz = 2*edges with type "unordered" while the MTX held only
one entry per edge, a 2x overcount in throughput normalization).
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


def test_declared_nnz_equals_actual_mtx_entries(tmp_path):
    # For every synth graph, the declared nnz must equal the number of entries
    # actually written to the MTX, and the declared type must describe that
    # storage (one entry per edge -> "directed", NOT the both-directions
    # "unordered" convention that would make the dashboard halve the nnz).
    for name, (n, m) in gsg.GRAPHS.items():
        edges = gsg.generate(n, m, gsg.SEED)
        mtx = tmp_path / f"{name}.mtx"
        gsg.write_mtx(mtx, n, edges)

        actual = _count_mtx_entries(mtx)
        entry = gsg.dataset_entry(name, n, edges)
        declared_nnz = int(entry["size"].split()[2])

        assert declared_nnz == actual, f"{name}: declared nnz {declared_nnz} != actual {actual}"
        assert declared_nnz == len(edges) == m
        assert entry["type"] == "directed"

        # The MTX dims line must agree with the declared nnz too.
        dims = _mtx_lines(mtx)[0]
        assert dims == f"{n} {n} {actual}"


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
