"""Ground-truth reference answers + cross-tool comparison.

Reads a `.conv` edge-list (1-based, undirected, no self-loops) and computes
reference answers with plain Python (networkx-free, stdlib only):

  * bfs  : shortest-hop distances from the source (int, -1 if unreachable)
  * sssp : weighted Bellman-Ford distances from the source (float, -1 if
           unreachable); reports a negative cycle reachable from the source
           instead of distances, since shortest paths are then undefined
  * pr   : PageRank (leak model, power iteration, damping 0.85) -- matches
           spla + LAGraph GAP on the undirected-closure input; see pagerank()
  * tc   : total triangle count (and per-vertex containment counts)

Also compares a tool's dumped answer file against the reference.

Usage:
  python3 -m graphbench reference bfs  <graph.conv> [source]
  python3 -m graphbench reference sssp <graph.conv> [source]
  python3 -m graphbench reference pr   <graph.conv>
  python3 -m graphbench reference tc   <graph.conv>
  python3 -m graphbench reference compare <kind> <graph.conv> <dumpfile> [source] [tool]

``compare`` maps a tool's dumped answer onto the reference convention before
comparing. ``tool`` (spla | gunrock | lagraph) selects that convention. It is
REQUIRED for ``sssp`` (the unreachable sentinel is tool-specific: spla dumps
FLT_MAX, gunrock dumps INT_MIN) and optional for bfs/pr/tc (default: no
convention shift).
"""

import collections
import sys

# Tools whose answer dumps `compare` knows how to normalize. "raw" (the
# default when no tool is given) means "no convention shift".
VALID_TOOLS = ("spla", "gunrock", "lagraph")

# PageRank damping factor: all three tools use 0.85.
DAMPING = 0.85
# Base normalized-L1 tolerance for PR comparison. It must exceed the tools'
# convergence residual (the loosest is lagraph GAP's L1 tol of 1e-4, whose
# distance to the true fixed point is <= ~1e-4/(1-0.85) ~= 7e-4) yet stay far
# below any real discrepancy (a wrong answer differs by O(1) in normalized
# L1). On graphs with isolated vertices the tolerance is widened by
# DAMPING*m/n to also cover gunrock's dangling-redistribution variant (see
# pagerank's docstring).
PR_BASE_TOL = 1e-3


def load_conv(path):
    """Return (n, adj) with 0-based adjacency (list of sets)."""
    n = None
    edges = []
    with open(path) as f:
        for line in f:
            if line.startswith("%") or not line.strip():
                continue
            parts = line.split()
            if n is None:
                n = int(parts[0])
                continue
            i, j = int(parts[0]) - 1, int(parts[1]) - 1  # 1-based -> 0-based
            edges.append((i, j))
    adj: list[set[int]] = [set() for _ in range(n)]  # type: ignore[arg-type]  # n is int: .conv always has a header line
    for i, j in edges:
        if i == j:
            continue
        adj[i].add(j)
        adj[j].add(i)
    return n, adj


def bfs(n, adj, source=0):
    dist = [-1] * n
    dist[source] = 0
    q = collections.deque([source])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def load_conv_weighted(path):
    """Return (n, wadj): 0-based weighted adjacency (list of (neighbor, weight)).

    Reads the weighted ``real general`` .conv written by the patched
    ``spla convert`` (third column = weight; pattern files default to 1.0).
    The undirected closure is applied (both directions), matching what the
    tools benchmark. Duplicate edges keep the minimum weight.
    """
    n = None
    edges = []
    with open(path) as f:
        for line in f:
            if line.startswith("%") or not line.strip():
                continue
            parts = line.split()
            if n is None:
                n = int(parts[0])
                continue
            i, j = int(parts[0]) - 1, int(parts[1]) - 1
            w = float(parts[2]) if len(parts) > 2 else 1.0
            edges.append((i, j, w))
    wadj: list[list[tuple[int, float]]] = [[] for _ in range(n)]  # type: ignore[arg-type]
    best: dict[tuple[int, int], float] = {}
    for i, j, w in edges:
        if i == j:
            continue
        for a, b in ((i, j), (j, i)):
            if w < best.get((a, b), float("inf")):
                best[(a, b)] = w
    for (a, b), w in best.items():
        wadj[a].append((b, w))
    return n, wadj


def sssp_weighted(n, wadj, source=0):
    """Bellman-Ford shortest paths. Returns (dist, has_negative_cycle).

    ``dist`` uses None for unreachable vertices. ``has_negative_cycle`` is
    True when a negative cycle is reachable from ``source`` (distances are
    then undefined / -inf, and every relaxation-based tool loops forever).
    Negative weights without a reachable negative cycle converge normally.
    """
    dist: list[float | None] = [None] * n
    dist[source] = 0.0
    for _ in range(n - 1):
        changed = False
        for u in range(n):
            if dist[u] is None:
                continue
            for v, w in wadj[u]:
                if dist[v] is None or dist[u] + w < dist[v] - 1e-12:
                    dist[v] = dist[u] + w
                    changed = True
        if not changed:
            break
    has_negative_cycle = False
    for u in range(n):
        if dist[u] is None:
            continue
        for v, w in wadj[u]:
            if dist[v] is None or dist[u] + w < dist[v] - 1e-12:
                has_negative_cycle = True
    return dist, has_negative_cycle


def pagerank(n, adj, damping=DAMPING, tol=1e-12, max_iter=1000):
    """PageRank by power iteration, modelling what the tools actually compute.

    Leak model (NO dangling redistribution):

        p <- (1 - damping)/n  +  damping * D^-1 p

    where D^-1 has a 1/deg(i) row for each non-isolated vertex i and a ZERO
    row for isolated (degree-0) vertices, so rank mass LEAKS at isolated
    vertices. This is exactly what the tools compute:

      * spla (examples/pr.cpp): builds A[i][j] = alpha/indeg(j) with no
        redistribution, then iterates p = A p + (1-alpha)/n.
      * LAGraph GAP (LAGr_PageRankGAP.c): documented to "ignore dangling
        nodes"; iterates p = (1-alpha)/n + A'(alpha p ./ outdeg) with outdeg
        clamped to >= 1, so sinks contribute nothing.

    On the benchmark's data contract -- the undirected closure (.conv input)
    -- spla's G^T formulation equals the forward one, so both tools match
    this model. Initialization is the uniform 1/n and damping is 0.85, as in
    all three tools. Iterates to a tight L1 residual so the reference is far
    more accurate than any tool's converged output.

    Note: gunrock's PR instead REDISTRIBUTES dangling mass (p <-
    (1-d+dsum)/n + d*D^-1 p, dsum = d * total rank on isolated vertices). On
    a graph with m isolated vertices its answer differs from this leak
    reference by exactly damping*m/n in normalized L1 (the leaked mass,
    recycled); `compare` widens its tolerance by that amount so a correct
    gunrock answer still passes.
    """
    pr = [1.0 / n] * n
    for _ in range(max_iter):
        new = [(1.0 - damping) / n] * n
        for i in range(n):
            if adj[i]:
                contrib = damping * pr[i] / len(adj[i])
                for v in adj[i]:
                    new[v] += contrib
        diff = sum(abs(new[i] - pr[i]) for i in range(n))
        pr = new
        if diff < tol:
            break
    return pr


def triangle_count(n, adj):
    """Return (total, per_vertex).

    ``per_vertex[v]`` is the number of triangles CONTAINING ``v`` (each
    triangle is credited to all 3 of its vertices) -- the standard
    per-vertex convention that gunrock's per-vertex tc dump uses. ``total``
    is the number of triangles.

    O(sum over edges of min(deg)) via a (degree, id) orientation: edges point
    from lower to higher, so every triangle is discovered exactly once, at its
    orientation-source (lowest) vertex.
    """
    deg = [len(adj[i]) for i in range(n)]
    oriented: list[set[int]] = [set() for _ in range(n)]
    for u in range(n):
        for v in adj[u]:
            if (deg[u] < deg[v]) or (deg[u] == deg[v] and u < v):
                oriented[u].add(v)
    per = [0] * n
    total = 0
    for u in range(n):
        for v in oriented[u]:
            for w in oriented[v]:
                if w in adj[u]:
                    # triangle {u, v, w}, found once (u is the source)
                    total += 1
                    per[u] += 1
                    per[v] += 1
                    per[w] += 1
    return total, per


def read_dump(path):
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals.append(line)
    return vals


def normalize(kind, tool, vals):
    """Map a tool's raw dump onto the reference convention (source=0, unreach=-1).

    Conventions (verified against the tool sources):
      * spla    bfs : source=1, unreachable=0        -> v-1 (0 becomes -1)
      * spla    sssp: source=0, unreachable=INF(float)-> INF becomes -1
      * gunrock bfs : source=0, unreachable=INT_MAX  -> INT_MAX becomes -1
      * gunrock sssp: source=0, unreachable=INT_MIN  -> |v|>1e8 becomes -1
        (its dump converts the FLT_MAX sentinel to int -> INT_MIN)
    * pr / tc : no convention shift (compared directly)
    """
    if kind not in ("bfs", "sssp"):
        return vals
    out = []
    for v in vals:
        fv = float(v)
        if kind == "bfs":
            iv = int(fv)
            if tool == "spla":
                out.append(iv - 1 if iv > 0 else -1)
            elif tool == "gunrock":
                out.append(-1 if iv >= (1 << 30) else iv)
            else:
                out.append(iv)
        else:  # sssp (float distances; kept for API completeness)
            # Unreachable sentinel: spla dumps FLT_MAX (a huge positive
            # float); gunrock's dump converts that FLT_MAX to int, which
            # yields INT_MIN (-2147483648). No legitimate hop distance
            # exceeds 1e8 (max < n <= ~46M for every catalog graph), so any
            # |v| > 1e8 is a sentinel -> -1. (Subsumes the old fv >= 1e30.)
            if tool in ("spla", "gunrock") and abs(fv) > 1e8:
                out.append(-1)
            else:
                out.append(int(round(fv)))
    return [str(x) for x in out]


def compare(kind, conv_path, dump_path, source=0, tool="raw"):
    if kind == "sssp" and tool not in VALID_TOOLS:
        raise ValueError(
            f"sssp comparison requires the tool argument (one of "
            f"{', '.join(VALID_TOOLS)}); the raw sssp unreachable sentinel is "
            f"tool-specific (got {tool!r})"
        )
    n, adj = load_conv(conv_path)
    dump = read_dump(dump_path)
    if kind == "sssp":
        # Weighted Bellman-Ford on the canonical weighted .conv. Tools use
        # FP32/FP64, so compare with a tolerance, not exact equality.
        wn, wadj = load_conv_weighted(conv_path)
        ref, has_neg_cycle = sssp_weighted(wn, wadj, source)
        if has_neg_cycle:
            print(
                "sssp: negative cycle reachable from source; "
                "shortest paths are undefined (tools loop forever)"
            )
            return 1
        if len(dump) != len(ref):
            print(f"MISMATCH length: dump={len(dump)} ref={len(ref)}")
            return 1
        bad = 0
        for i, (d, r) in enumerate(zip(dump, ref, strict=True)):
            fv = float(d)
            if r is None:
                if abs(fv) <= 1e8:  # not a tool unreachable sentinel
                    bad += 1
                    if bad <= 5:
                        print(f"  diff at {i}: dump={d} ref=unreachable")
            elif abs(fv) > 1e8 or abs(fv - r) > 1e-4 + 1e-5 * abs(r):
                bad += 1
                if bad <= 5:
                    print(f"  diff at {i}: dump={d} ref={r}")
        print(f"sssp: {bad}/{len(dump)} values differ")
        return 1 if bad else 0
    if kind == "bfs":
        ref = bfs(n, adj, source)
        ref_str = [str(x) for x in ref]
    elif kind == "pr":
        ref = pagerank(n, adj)
        ref_str = [repr(x) for x in ref]
    elif kind == "tc":
        total, per = triangle_count(n, adj)
        # spla dumps a single total; gunrock/lagraph may dump per-vertex
        if len(dump) == 1:
            ref_str = [str(total)]
        else:
            ref_str = [str(x) for x in per]
    else:
        raise ValueError(kind)

    if len(dump) != len(ref_str):
        print(f"MISMATCH length: dump={len(dump)} ref={len(ref_str)}")
        return 1
    if kind in ("bfs", "sssp"):
        dump = normalize(kind, tool, dump)
    if kind == "pr":
        # Scale-invariant comparison: normalized L1 distance. The old
        # absolute 1e-4 tolerance was vacuous on large graphs, where typical
        # ranks are ~1/n (e.g. 2.4e-8 on twitter7) -- a completely wrong
        # vector passed. The tolerance covers the tools' convergence residual
        # (PR_BASE_TOL) plus, on graphs with m isolated vertices, the exact
        # damping*m/n gap to gunrock's dangling-redistribution variant.
        m = sum(1 for i in range(n) if not adj[i])
        tol = PR_BASE_TOL + DAMPING * m / n
        diffs = [abs(float(d) - r) for d, r in zip(dump, ref, strict=True)]
        norm = sum(diffs) / max(1.0, sum(ref))
        for i in sorted(range(n), key=lambda i: -diffs[i])[:5]:
            if diffs[i] > 0:
                print(f"  PR diff at {i}: dump={dump[i]} ref={ref[i]:.6g}")
        ok = norm <= tol
        print(f"PR: normalized L1 = {norm:.3e} (tol {tol:.3e}; {m} isolated)")
        return 0 if ok else 1
    else:
        bad = 0
        for i, (d, r) in enumerate(zip(dump, ref_str, strict=True)):
            if d != r:
                bad += 1
                if bad <= 5:
                    print(f"  diff at {i}: dump={d} ref={r}")
        print(f"{kind}: {bad}/{len(dump)} values differ")
        return 1 if bad else 0


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) < 1:
        print(__doc__)
        return 2
    if argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "compare":
        # compare <kind> <conv> <dumpfile> [source] [tool]
        kind, conv, dump = argv[1], argv[2], argv[3]
        src = int(argv[4]) if len(argv) > 4 else 0
        tool = argv[5] if len(argv) > 5 else "raw"
        try:
            return compare(kind, conv, dump, src, tool)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    kind = argv[0]
    conv = argv[1]
    if kind == "sssp":
        src = int(argv[2]) if len(argv) > 2 else 0
        wn, wadj = load_conv_weighted(conv)
        ans, has_neg_cycle = sssp_weighted(wn, wadj, src)
        if has_neg_cycle:
            print("negative cycle reachable from source", file=sys.stderr)
            return 1
        print("\n".join("-1" if d is None else repr(d) for d in ans))
        return 0
    n, adj = load_conv(conv)
    if kind == "bfs":
        src = int(argv[2]) if len(argv) > 2 else 0
        ans = bfs(n, adj, src)
        print("\n".join(str(x) for x in ans))
    elif kind == "pr":
        ans = pagerank(n, adj)
        print("\n".join(repr(x) for x in ans))
    elif kind == "tc":
        total, per = triangle_count(n, adj)
        print(total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
