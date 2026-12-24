"""Characterization tests for reference.py's pure computations.

Tiny inline graphs with hand-computed expected values; no files, no
subprocess.
"""

import random

import pytest

from graphbench import reference


def _adj(n, edges):
    """0-based adjacency (list of sets) from undirected edge pairs."""
    adj = [set() for _ in range(n)]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    return adj


def _write_conv(path, n, adj):
    """Write a 1-based .conv edge-list (undirected, each edge once)."""
    edges = [(i, j) for i in range(n) for j in adj[i] if i < j]
    with open(path, "w") as f:
        f.write(f"{n} {n} {2 * len(edges)}\n")
        for i, j in edges:
            f.write(f"{i + 1} {j + 1}\n")


def _leak_pr(n, adj, stop_resid, damping=0.85, max_iter=100000):
    """Leak-model power iteration (spla/lagraph semantics), stopped when the
    L1 residual drops below ``stop_resid`` -- mimics a tool's convergence."""
    p = [1.0 / n] * n
    for _ in range(max_iter):
        new = [(1.0 - damping) / n] * n
        for i in range(n):
            if adj[i]:
                c = damping * p[i] / len(adj[i])
                for v in adj[i]:
                    new[v] += c
        resid = sum(abs(new[i] - p[i]) for i in range(n))
        p = new
        if resid < stop_resid:
            break
    return p


def _redist_pr(n, adj, stop_resid, damping=0.85, max_iter=100000):
    """Gunrock-style power iteration WITH dangling redistribution, stopped
    when the max-abs residual drops below ``stop_resid``."""
    p = [1.0 / n] * n
    for _ in range(max_iter):
        dsum = damping * sum(p[i] for i in range(n) if not adj[i])
        new = [(1.0 - damping + dsum) / n] * n
        for i in range(n):
            if adj[i]:
                c = damping * p[i] / len(adj[i])
                for v in adj[i]:
                    new[v] += c
        resid = max(abs(new[i] - p[i]) for i in range(n))
        p = new
        if resid < stop_resid:
            break
    return p


def test_bfs_distances_and_unreachable():
    #   0 - 1 - 3
    #   |     |
    #   2 - 4      (5 isolated)
    adj = _adj(6, [(0, 1), (1, 3), (0, 2), (2, 4), (3, 4)])
    assert reference.bfs(6, adj, 0) == [0, 1, 1, 2, 2, -1]
    assert reference.bfs(6, adj, 3) == [2, 1, 2, 0, 1, -1]


def test_pagerank_path_graph_exact():
    # Path 0-1-2: hand-solved fixed point [19/74, 18/37, 19/74].
    adj = _adj(3, [(0, 1), (1, 2)])
    pr = reference.pagerank(3, adj)
    assert pr == pytest.approx([19 / 74, 18 / 37, 19 / 74])
    assert sum(pr) == pytest.approx(1.0)


def test_pagerank_dangling_node_leak_model():
    # Edge 0-1 plus isolated (dangling) node 2. The reference uses the LEAK
    # model (no dangling redistribution), matching spla + LAGraph GAP: mass
    # leaks at the isolated node, so the ranks sum to 1 - damping*m/n =
    # 1 - 0.85/3, not 1. Hand-solved fixed point: [1/3, 1/3, 1/20].
    adj = _adj(3, [(0, 1)])
    pr = reference.pagerank(3, adj)
    assert pr == pytest.approx([1 / 3, 1 / 3, 1 / 20])
    assert sum(pr) == pytest.approx(1 - 0.85 / 3)


def test_compare_pr_catches_wrong_vector_on_large_graph(tmp_path):
    # ~20k-vertex 2-regular ring: every rank is 1/n = 5e-5, far below the
    # old absolute tolerance of 1e-4, so a completely wrong vector (all
    # zeros) slipped past the old per-element check. The new scale-invariant
    # normalized-L1 comparison catches it.
    n = 20000
    adj = [set() for _ in range(n)]
    for i in range(n):
        adj[i] = {(i - 1) % n, (i + 1) % n}
    ref = reference.pagerank(n, adj)
    assert max(ref) < 1e-4  # premise: ranks are small on a large graph
    conv = tmp_path / "ring.conv"
    dump = tmp_path / "zeros.txt"
    _write_conv(conv, n, adj)
    dump.write_text("\n".join("0.0" for _ in range(n)) + "\n")
    assert reference.compare("pr", str(conv), str(dump)) == 1


def test_compare_pr_accepts_early_stopped_correct_vector(tmp_path):
    # A vector from the SAME leak power iteration stopped at residual ~1e-4
    # (mimicking a tool's convergence) must PASS the comparison.
    n = 10000
    adj = [set() for _ in range(n)]
    for i in range(n):
        adj[i] = {(i - 1) % n, (i + 1) % n}
    for i in range(1, n):  # hub at 0 -> non-regular, gradual convergence
        adj[i].add(0)
        adj[0].add(i)
    early = _leak_pr(n, adj, stop_resid=1e-4)
    conv = tmp_path / "hub.conv"
    dump = tmp_path / "early.txt"
    _write_conv(conv, n, adj)
    dump.write_text("\n".join(repr(x) for x in early) + "\n")
    assert reference.compare("pr", str(conv), str(dump)) == 0


def test_compare_pr_leak_model_matches_on_isolated_graph(tmp_path):
    # Graph with isolated vertices (like synth1k): a leak-model tool
    # simulation (spla/lagraph semantics) must match the leak-model
    # reference -- no false mismatch.
    n = 500
    adj = [set() for _ in range(n)]
    rng = random.Random(42)
    for i in range(n - 7):  # last 7 vertices isolated
        for _ in range(3):
            j = rng.randrange(n - 7)
            if j != i:
                adj[i].add(j)
                adj[j].add(i)
    for i in range(n - 7, n):
        adj[i] = set()
    assert sum(1 for i in range(n) if not adj[i]) == 7
    tool = _leak_pr(n, adj, stop_resid=1e-4)
    conv = tmp_path / "iso.conv"
    dump = tmp_path / "tool.txt"
    _write_conv(conv, n, adj)
    dump.write_text("\n".join(repr(x) for x in tool) + "\n")
    assert reference.compare("pr", str(conv), str(dump)) == 0


def test_compare_pr_accepts_gunrock_redistribution_variant(tmp_path):
    # gunrock's PR redistributes dangling mass; on a graph with m isolated
    # vertices its answer differs from the leak reference by exactly
    # damping*m/n in normalized L1. The comparison widens its tolerance by
    # that amount, so a correct gunrock answer still passes.
    n = 500
    adj = [set() for _ in range(n)]
    rng = random.Random(7)
    for i in range(n - 7):
        for _ in range(3):
            j = rng.randrange(n - 7)
            if j != i:
                adj[i].add(j)
                adj[j].add(i)
    for i in range(n - 7, n):
        adj[i] = set()
    gunrock_vec = _redist_pr(n, adj, stop_resid=1e-12)
    conv = tmp_path / "iso.conv"
    dump = tmp_path / "gunrock.txt"
    _write_conv(conv, n, adj)
    dump.write_text("\n".join(repr(x) for x in gunrock_vec) + "\n")
    assert reference.compare("pr", str(conv), str(dump)) == 0


def test_sssp_weighted_negative_weights_no_cycle():
    # Directed negative weights without a negative cycle: 0->1 (-2),
    # 1->2 (1) beats 0->2 (5). (An undirected negative edge would be a
    # negative 2-cycle, hence the asymmetric adjacency here.)
    wadj = [[(1, -2.0), (2, 5.0)], [(2, 1.0)], []]
    dist, neg = reference.sssp_weighted(3, wadj, 0)
    assert not neg
    assert dist == [0.0, -2.0, -1.0]


def test_sssp_weighted_negative_cycle_detected():
    # Undirected negative edge = 2-cycle of total weight -4.
    wadj = [[(1, -2.0)], [(0, -2.0)]]
    dist, neg = reference.sssp_weighted(2, wadj, 0)
    assert neg


def test_sssp_weighted_unreachable():
    wadj = [[(1, 3.0)], [(0, 3.0)], []]
    dist, neg = reference.sssp_weighted(3, wadj, 0)
    assert not neg
    assert dist == [0.0, 3.0, None]


def test_compare_sssp_weighted(tmp_path):
    conv = tmp_path / "g.conv"
    conv.write_text(
        "%%MatrixMarket matrix coordinate real general\n"
        "3 3 6\n1 2 2.0\n2 1 2.0\n1 3 5.0\n3 1 5.0\n2 3 1.0\n3 2 1.0\n"
    )
    dump = tmp_path / "dump.txt"
    dump.write_text("0.0\n2.0\n3.0\n")
    assert reference.compare("sssp", str(conv), str(dump), 0, "spla") == 0
    dump.write_text("0.0\n2.0\n2.0\n")
    assert reference.compare("sssp", str(conv), str(dump), 0, "spla") == 1


def test_compare_sssp_negative_cycle(tmp_path):
    conv = tmp_path / "g.conv"
    conv.write_text("2 2 2\n1 2 -1.0\n2 1 -1.0\n")
    dump = tmp_path / "dump.txt"
    dump.write_text("0.0\n-1.0\n")
    assert reference.compare("sssp", str(conv), str(dump), 0, "spla") == 1
    adj = _adj(3, [(0, 1), (1, 2), (2, 0)])
    total, per = reference.triangle_count(3, adj)
    assert total == 1
    # per[v] counts triangles CONTAINING v (each triangle credited to all 3
    # of its vertices) -- the standard per-vertex convention gunrock dumps.
    assert per == [1, 1, 1]


def test_triangle_count_diamond():
    # Two triangles sharing edge 0-1: {0,1,2} and {0,1,3}.
    adj = _adj(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)])
    total, per = reference.triangle_count(4, adj)
    assert total == 2
    # 0 and 1 sit in both triangles; 2 and 3 in one each.
    assert per == [2, 2, 1, 1]


def test_triangle_count_complete_graph_k4():
    adj = _adj(4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    total, per = reference.triangle_count(4, adj)
    assert total == 4
    # Every vertex sits in 3 of the 4 triangles (matches gunrock's dump).
    assert per == [3, 3, 3, 3]


def test_triangle_count_none():
    adj = _adj(3, [(0, 1), (1, 2)])
    total, per = reference.triangle_count(3, adj)
    assert total == 0
    assert per == [0, 0, 0]


def test_normalize_bfs_spla_convention():
    # spla bfs: source=1, unreachable=0 -> 0-based, 0 becomes -1.
    assert reference.normalize("bfs", "spla", ["1", "2", "0"]) == ["0", "1", "-1"]


def test_normalize_bfs_gunrock_convention():
    # gunrock bfs: source=0, unreachable=INT_MAX (>= 2**30) -> -1.
    assert reference.normalize("bfs", "gunrock", ["0", "1", "2147483648"]) == ["0", "1", "-1"]


def test_normalize_sssp_inf_convention():
    # sssp: unreachable = huge float -> -1; distances rounded to hops.
    assert reference.normalize("sssp", "spla", ["0.0", "1.0", "1e30"]) == ["0", "1", "-1"]


def test_normalize_sssp_sentinels():
    # gunrock's sssp dump converts the FLT_MAX sentinel to int -> INT_MIN
    # (-2147483648); spla dumps FLT_MAX directly. Both must normalize to -1.
    assert reference.normalize("sssp", "gunrock", ["0", "1", "-2147483648"]) == ["0", "1", "-1"]
    assert reference.normalize("sssp", "spla", ["0", "1", "3.4028235e+38"]) == ["0", "1", "-1"]
    # A legitimate large hop distance (1e7 < 1e8) is left untouched.
    assert reference.normalize("sssp", "spla", ["10000000"]) == ["10000000"]


def test_normalize_passthrough_for_pr_and_tc():
    vals = ["0.5", "0.5"]
    assert reference.normalize("pr", "spla", vals) == vals
    assert reference.normalize("tc", "gunrock", vals) == vals


def test_compare_sssp_requires_tool():
    # sssp comparison requires an explicit tool (the raw unreachable
    # sentinel is tool-specific); a missing/unknown tool is a clean error
    # naming the valid tools. Validation happens before any file is read.
    with pytest.raises(ValueError, match="spla, gunrock, lagraph"):
        reference.compare("sssp", "nope.conv", "nope.dump")
    # An explicit valid tool passes validation (the missing files then fail
    # with a plain FileNotFoundError, proving the gate is tool-specific).
    with pytest.raises(FileNotFoundError):
        reference.compare("sssp", "nope.conv", "nope.dump", tool="spla")


# --- prepare_dataset.cmd_extract error handling (F11) ----------------------


def test_data_extract_failure_exits_cleanly(tmp_path, monkeypatch):
    # A failing unzip (corrupt/truncated zip, member-name mismatch) must exit
    # with a clean message, not a raw CalledProcessError traceback.
    import subprocess

    from graphbench import prepare_dataset

    zip_path = tmp_path / "dataset.zip"
    zip_path.write_bytes(b"PK\x03\x04")
    monkeypatch.setattr(prepare_dataset, "ZIP", zip_path)
    monkeypatch.setattr(prepare_dataset, "free_gb", lambda: 1.0)

    class _FakeGraph:
        identifier = "fakegraph"

        def path_original(self):
            return tmp_path / "dataset" / "fakegraph.mtx"  # does not exist

        def file(self):
            return "fakegraph.mtx"

    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(returncode=9, cmd=["unzip"])

    monkeypatch.setattr(prepare_dataset.subprocess, "run", fake_run)
    with pytest.raises(SystemExit) as exc:
        prepare_dataset.cmd_extract([_FakeGraph()])
    assert "fakegraph" in str(exc.value)
    assert "unzip exit 9" in str(exc.value)
