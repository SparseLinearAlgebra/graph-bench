"""Characterization tests for reference.py's pure computations.

Tiny inline graphs with hand-computed expected values; no files, no
subprocess. (sssp has no separate function: on these unweighted graphs it
is bfs itself.)
"""

import pytest

from graphbench import reference


def _adj(n, edges):
    """0-based adjacency (list of sets) from undirected edge pairs."""
    adj = [set() for _ in range(n)]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    return adj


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


def test_pagerank_dangling_node_exact():
    # Edge 0-1 plus isolated (dangling) node 2: [20/43, 20/43, 3/43].
    adj = _adj(3, [(0, 1)])
    pr = reference.pagerank(3, adj)
    assert pr == pytest.approx([20 / 43, 20 / 43, 3 / 43])


def test_triangle_count_single_triangle():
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
