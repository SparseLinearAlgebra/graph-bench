"""Site hub page: the landing page at the site root.

The combined Pages site is: hub at ``/``, dashboard at ``/dashboard/``,
docs at ``/docs/``. The hub is a small, data-driven landing page (like the
dashboard, generated from ``results/hosts.json`` + ``results/runs.jsonl`` +
``metafiles/dataset.json``) with two cards routing to the dashboard and the
documentation, plus a one-command quick start. Generating it from the
canonical data keeps the counts (hosts, records, graphs) fresh without
hand-editing.

Usage:
    python3 -m graphbench render hub
"""

import json
from datetime import datetime, timezone

from . import config, stats

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"
DATASET_FILE = config.ROOT / "metafiles" / "dataset.json"
OUT_FILE = config.ROOT / "hub" / "index.html"


def load_payload() -> dict:
    """Counts for the hub's stats line, from the canonical data files."""
    hosts = json.loads(HOSTS_FILE.read_text())["hosts"]
    # stats.load_runs tolerates torn final lines and non-object JSON lines
    # (a crashed writer must not blank the published hub).
    runs = stats.load_runs(RUNS_FILE)
    graphs = json.loads(DATASET_FILE.read_text())["graphs"]
    return {
        "hosts": len(hosts),
        "devices": sum(len(h.get("devices", [])) for h in hosts),
        "records": len(runs),
        "graphs": len(graphs),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>graph-bench — cross-hardware graph-framework benchmark</title>
<meta name="description" content="A reproducible, cross-hardware benchmark of three graph-analysis frameworks (spla/OpenCL, Gunrock/CUDA-HIP, LAGraph/GraphBLAS) measuring bfs, sssp, pr, tc on 18 sparse graphs.">
<style>
  :root {
    --bg: #f3f5f9; --panel: #ffffff; --border: #e2e8f0;
    --fg: #1e293b; --dim: #64748b; --accent: #2563eb;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
  .wrap { max-width: 760px; margin: 0 auto; padding: 48px 24px 32px; }
  h1 { margin: 0 0 8px; font-size: 32px; font-weight: 700; }
  .pitch { margin: 0 0 8px; font-size: 16px; line-height: 1.55; }
  .stats { color: var(--dim); font-size: 13px; margin: 0 0 28px; }
  .cards { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 560px) { .cards { grid-template-columns: 1fr; } }
  .card { display: block; background: var(--panel); border: 1px solid var(--border);
          border-radius: 12px; padding: 20px; text-decoration: none; color: inherit; }
  .card:hover { border-color: var(--accent); }
  .card h2 { margin: 0 0 6px; font-size: 18px; font-weight: 650; color: var(--accent); }
  .card p { margin: 0; font-size: 14px; line-height: 1.5; color: var(--dim); }
  h3 { margin: 28px 0 8px; font-size: 15px; font-weight: 650; }
  pre { background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
        padding: 12px 14px; overflow-x: auto; font-size: 13px; margin: 0; }
  footer { color: var(--dim); font-size: 12px; padding: 28px 0 0; }
  footer a { color: var(--dim); }
</style>
</head>
<body>
<div class="wrap">
  <h1>graph-bench</h1>
  <p class="pitch">A reproducible, cross-hardware benchmark of three
    graph-analysis frameworks — <strong>spla</strong> (OpenCL),
    <strong>Gunrock</strong> (CUDA/HIP), and <strong>LAGraph</strong>
    (SuiteSparse:GraphBLAS) — measuring <strong>bfs, sssp, pr, tc</strong>
    on 18 sparse graphs.</p>
  <p class="stats" id="stats"></p>

  <div class="cards">
    <a class="card" href="dashboard/">
      <h2>Results dashboard</h2>
      <p>Live benchmark results: every (host, device, tool, algo, graph)
        cell, with charts and filters.</p>
    </a>
    <a class="card" href="docs/">
      <h2>Documentation</h2>
      <p>How to run, build, verify, and contribute results — plus the
        dataset, CI, and troubleshooting.</p>
    </a>
  </div>

  <h3>Quick start</h3>
  <pre>git clone https://github.com/SparseLinearAlgebra/graph-bench.git
cd graph-bench
git submodule update --init --recursive
python3 -m graphbench doctor
python3 -m graphbench run</pre>

  <h3>Check your machine first</h3>
  <p class="pitch"><code>python3 -m graphbench doctor</code> is a read-only
    preflight: it reports your host and registry match, a per-device tool
    plan (which of spla / Gunrock / LAGraph can target each device, and
    why not), missing prerequisites, and what <code>run</code> will bench.
    Run it before <code>run</code> to catch gaps early — it changes
    nothing. Add <code>--strict</code> to exit non-zero when nothing is
    runnable, or <code>--json</code> for machine-readable output.</p>

  <footer>Data: results/runs.jsonl + results/hosts.json ·
    rendered by graphbench render hub ·
    <a href="https://github.com/SparseLinearAlgebra/graph-bench">source on GitHub</a></footer>
</div>
<script id="data" type="application/json">__DATA__</script>
<script>
  const DATA = JSON.parse(document.getElementById("data").textContent);
  document.getElementById("stats").textContent =
    `${DATA.records} records · ${DATA.hosts} hosts · ${DATA.devices} devices · ` +
    `${DATA.graphs} graphs · generated ${DATA.generated}`;
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    payload = load_payload()
    # Escape '</' so a registry string containing '</script>' cannot
    # terminate the data script early and blank the published page
    # ('\/' is a valid JSON escape for '/', so the payload still parses).
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("__DATA__", data)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(html)
    try:
        shown = OUT_FILE.relative_to(config.ROOT)
    except ValueError:
        shown = OUT_FILE  # rendered to a non-default location (e.g. a test)
    print(
        f"wrote {shown} ({OUT_FILE.stat().st_size / 1024:.0f} KiB, "
        f"{payload['records']} records, {payload['hosts']} hosts)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
