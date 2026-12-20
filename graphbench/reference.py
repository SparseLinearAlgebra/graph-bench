"""Ground-truth reference answers + cross-tool comparison.

Reads a `.conv` edge-list (1-based, undirected, no self-loops) and computes
reference answers with plain Python (networkx-free, stdlib only):

  * bfs  : shortest-hop distances from the source (int, -1 if unreachable)
  * sssp : same as bfs for these unweighted graphs
  * pr   : PageRank (power iteration, damping 0.85, tol 1e-10)
  * tc   : total triangle count (and per-vertex counts)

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


def pagerank(n, adj, damping=0.85, tol=1e-10, max_iter=1000):
    out_deg = [max(len(adj[i]), 1) for i in range(n)]
    pr = [1.0 / n] * n
    for _ in range(max_iter):
        new = [(1 - damping) / n] * n
        dangling = sum(pr[i] for i in range(n) if len(adj[i]) == 0)
        for i in range(n):
            contrib = damping * pr[i] / out_deg[i]
            for v in adj[i]:
                new[v] += contrib
        new = [x + damping * dangling / n for x in new]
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
        else:  # sssp (float distances; unweighted graphs -> integer hops)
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
    if kind in ("bfs", "sssp"):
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
        bad = 0
        for i, (d, r) in enumerate(zip(dump, ref_str, strict=True)):
            if abs(float(d) - float(r)) > 1e-4:
                bad += 1
                if bad <= 5:
                    print(f"  PR diff at {i}: dump={d} ref={r}")
        print(f"PR: {bad}/{len(dump)} values differ > 1e-4")
        return 1 if bad else 0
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
    n, adj = load_conv(conv)
    if kind in ("bfs", "sssp"):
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
