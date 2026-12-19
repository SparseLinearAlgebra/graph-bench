"""Record construction and jsonl I/O for the results files.

Makes the per-run JSON records (stats.make_record), appends/loads the
jsonl working files, and provides the small formatting helpers the
summaries use.
"""

import datetime
import json
import pathlib
import sys

from . import dataset


def is_number(n):
    try:
        float(n)
        return True
    except ValueError:
        return False


def pretty_size(size):
    if size < 1000:
        return f"{size:.1f}"
    elif size < 1000 * 1000:
        return f"{(size / 1000.0):.1f}K"
    else:
        return f"{(size / 1000000.0):.1f}M"


def print_table(table):
    for row in table:
        print(", ".join([str(v) for v in row]))


def build_table(cols: dict, prop):
    header = ["graph"]
    rows: dict[str, list] = dict()

    for col in cols.values():
        for row_name in col.keys():
            if row_name not in rows:
                rows[row_name] = []

    for name, col in cols.items():
        header.append(name)
        for row_name in rows:
            if row_name in col:
                rows[row_name].append(prop(col[row_name]))
            else:
                rows[row_name].append("none")

    return [header] + [[row_name] + row_data for row_name, row_data in rows.items()]


def output_stats(run_stats: dict):
    for algo, stats in run_stats.items():
        print("-" * 40 + f" {algo} " + "-" * 40)
        print_table(build_table(stats, lambda x: x.avg()))


# ---------------------------------------------------------------------------
# JSONL results (canonical format)
#
# One record per tool x algo x graph measurement, appended to results/runs.jsonl:
#   {"ts": "...", "host": "...", "device": "...", "tool": "...",
#    "tool_version": "...", "algo": "...", "graph": "...",
#    "params": {...}, "status": "ok",
#    "warmup_ms": ..., "avg_ms": ..., "sd_ms": ..., "min_ms": ..., "max_ms": ...}
# Failed runs carry "status": "error" and an "error" message instead of timings.
# ---------------------------------------------------------------------------


def utc_now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_runs(path):
    """Load all records from a runs.jsonl file (missing file -> empty list).

    Malformed lines (e.g. a torn final line from a kill -9 mid-append) are
    skipped with a warning on stderr; valid lines are always kept.
    """
    p = pathlib.Path(path)
    if not p.exists():
        return []
    runs = []
    with open(p) as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if line:
                try:
                    runs.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(
                        f"warning: {p}: line {lineno}: skipping malformed line: {e}",
                        file=sys.stderr,
                    )
    return runs


def append_run(path, record):
    """Append a single record to a runs.jsonl file (creates it if missing)."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(record) + "\n")


def make_record(
    host, device, tool, tool_version, algo, graph, result=None, params=None, status="ok", error=None
):
    """Build a runs.jsonl record from an ExecutionResult (or error info)."""
    rec = {
        "ts": utc_now_iso(),
        "host": host,
        "device": device,
        "tool": tool,
        "tool_version": tool_version,
        "algo": algo,
        "graph": graph,
        "params": params or {},
        "status": status,
    }
    if status == "ok" and result is not None:
        rec.update(
            {
                "warmup_ms": round(result.warm_up, 4),
                "avg_ms": round(result.avg(), 4),
                "sd_ms": round(result.safe_sd(), 4),
                "min_ms": round(result.minimum(), 4),
                "max_ms": round(result.maximum(), 4),
            }
        )
    if error is not None:
        rec["error"] = str(error)
    return rec


def output_stats_graphs(file_to_save):
    with open(file_to_save, "w") as file:
        file.write("|Name|Vertices|Edges|Avg Deg|Sd Deg|Min Deg|Max Deg|Link|\n")
        file.write("|:---|-------:|----:|------:|-----:|------:|------:|---:|\n")
        for name, graph in dataset.GRAPHS_DATA.items():
            file.write(
                f"|"
                f"{name}|"
                f"{pretty_size(graph.dim[0])}|"
                f"{pretty_size(graph.size)}|"
                f"{graph.deg_avg:.1f}|"
                f"{graph.deg_sd:.1f}|"
                f"{graph.deg_min:.1f}|"
                f"{graph.deg_max:.1f}|"
                f"[link]({graph.link})|\n"
            )
