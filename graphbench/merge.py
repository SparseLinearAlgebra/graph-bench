#!/usr/bin/env python3
"""
Merge a per-host working file into the canonical results.

Folds one host's benchmark records (a per-host working file, e.g.
results/runs_<host>.jsonl) into the canonical results/runs.jsonl and refreshes
that host's entry in results/hosts.json. This is an incremental UNION: other
hosts' records are never disturbed, and re-merging the same working file is
idempotent. (The retired one-off merge_final replaced runs.jsonl wholesale.)

NOTE: the registry refresh surveys the LOCAL machine (like collect --merge),
so it verifies the local machine's fingerprint matches the target host and
refuses otherwise (re-run on the matching machine, or pass --no-refresh).
To fold in records only (e.g. when consolidating another host's file on a
different machine), pass --no-refresh: hosts.json is left untouched and the
host must already be registered.

Steps:
  1. sanity-check the working file (JSON, required fields, one host, numeric
     timings on ok records)
  2. resolve the host id: registered -> as-is; unregistered -> interactive
     prompt for a publish-safe slug, or --rename OLD=NEW (+ --yes) when
     non-interactive; refuse to run non-interactively when a rename is needed
     but not provided. The slug format is checked, but publish-safety is the
     user's responsibility: never a username or local hostname.
  3. union the records with the canonical file, deduping per
     (host, device, tool, algo, graph): status ok preferred, then latest ts
     (a transient failure never discards a good record)
  4. refresh the host's registry entry with collect's merge rules (curated
     fields preserved; os/cpu/devices/tools refreshed from detection);
     register the host if absent. Skipped with --no-refresh (records-only).
  5. validate the merged result in memory; only then replace the canonical
     files (atomically, hosts.json first)
  6. optionally rebuild the dashboard (--render; always renders the default
     results/ locations, ignoring --hosts/--runs)

Usage:
  python3 -m graphbench merge                          # the sole results/runs_<host>.jsonl
  python3 -m graphbench merge results/runs_zhigul.jsonl
  python3 -m graphbench merge --rename zhigul=ryzen-v100 --yes
  python3 -m graphbench merge other-host.jsonl --no-refresh   # records only
"""

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import cast

from . import collect, config, hostmatch, stats, validate
from .types import HostsDoc, RunRecord

HOSTS_FILE = config.ROOT / "results" / "hosts.json"
RUNS_FILE = config.ROOT / "results" / "runs.jsonl"

REQUIRED = ("ts", "host", "device", "tool", "algo", "graph", "status")
NUMERIC_FIELDS = ("warmup_ms", "avg_ms", "sd_ms", "min_ms", "max_ms")

# Publish-safe host id: lowercase letters/digits separated by single dashes
# (e.g. 'ryzen-v100'). The format check cannot enforce publish-safety itself:
# a slug like 'someuser-pc' passes the regex but must never be published
# (no usernames or local hostnames).
SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def record_key(r: RunRecord) -> tuple[str, str, str, str, str]:
    """Dedupe key: (host, device, tool, algo, graph)."""
    return (r["host"], r["device"], r["tool"], r["algo"], r["graph"])


def _rank(r: RunRecord) -> tuple[bool, str]:
    """Dedupe rank: status ok first, then latest ts (higher wins)."""
    return (r["status"] == "ok", r["ts"])


def dedupe(records: list[RunRecord]) -> tuple[list[RunRecord], int]:
    """One record per (host, device, tool, algo, graph): prefer status ok,
    then latest ts. Re-runs (e.g. a host resume re-running partial graphs)
    supersede earlier records; an ok record is never discarded in favor of a
    later error record (transient hardware failure).
    Returns (kept, n_dropped)."""
    best: dict[tuple[str, str, str, str, str], RunRecord] = {}
    for r in records:
        key = record_key(r)
        cur = best.get(key)
        if cur is None or _rank(r) > _rank(cur):
            best[key] = r
    return list(best.values()), len(records) - len(best)


def merge_records(
    canonical: list[RunRecord], incoming: list[RunRecord]
) -> tuple[list[RunRecord], int]:
    """Union canonical + incoming records, deduped per record_key with the
    same rule as dedupe(). Canonical record order is preserved (a superseded
    record is replaced in place); keys only in incoming are appended in
    incoming order. Returns (merged, n_dropped). Idempotent: merging the same
    incoming file twice leaves the result unchanged."""
    order: list[tuple[str, str, str, str, str]] = []
    best: dict[tuple[str, str, str, str, str], RunRecord] = {}
    for r in [*canonical, *incoming]:
        key = record_key(r)
        cur = best.get(key)
        if cur is None:
            best[key] = r
            order.append(key)
        elif _rank(r) > _rank(cur):
            best[key] = r
    return [best[k] for k in order], len(canonical) + len(incoming) - len(order)


def check_working_file(path: Path) -> tuple[list[RunRecord], list[str]]:
    """Sanity-check a per-host working file. Returns (records, problems):
    every line must be a JSON object with the required fields, all records
    must share one host id, and ok records must carry numeric timings."""
    problems: list[str] = []
    records: list[RunRecord] = []
    host: str | None = None
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            problems.append(f"line {i}: bad JSON ({e})")
            continue
        for f in REQUIRED:
            if f not in r:
                problems.append(f"line {i}: missing field '{f}'")
        h = r.get("host")
        if h is None or h == "":
            problems.append(f"line {i}: host is null or empty")
        elif host is None:
            host = h
        elif h != host:
            problems.append(f"line {i}: host={h!r}, expected {host!r} (one host per working file)")
        if r.get("status") == "ok":
            for f in NUMERIC_FIELDS:
                v = r.get(f)
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    problems.append(f"line {i}: ok record missing numeric {f}")
        records.append(r)
    if not records:
        problems.append("no records")
    return records, problems


def _is_interactive() -> bool:
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (AttributeError, ValueError, OSError):
        return False


def _slug_ok(s: str) -> bool:
    return bool(SLUG_RE.match(s))


def _confirm(prompt: str) -> bool:
    try:
        ans = input(prompt).strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes")


def resolve_host_id(
    working_host: str,
    registered: set[str],
    rename: tuple[str, str] | None,
    yes: bool,
) -> str:
    """Resolve the publish-safe host id for the working file's records.

    Registered -> use as-is. Unregistered -> the --rename pair (confirmed
    interactively, or with --yes non-interactively), or an interactive prompt
    defaulting to the working file's host id. Exits with a diagnostic when a
    rename is needed but not (fully) provided.
    """
    if working_host in registered:
        if rename is not None:
            sys.exit(
                f"host '{working_host}' is already registered; --rename is not needed "
                f"(drop it, or remove the host from hosts.json first)"
            )
        return working_host

    interactive = _is_interactive()
    if rename is not None:
        old, new = rename
        if old != working_host:
            sys.exit(f"--rename OLD must be the working file's host '{working_host}', got '{old}'")
        if not _slug_ok(new):
            sys.exit(f"'{new}' is not a publish-safe slug (lowercase letters, digits, dashes)")
        if not yes:
            if interactive:
                if not _confirm(f"Rename host '{old}' -> '{new}' in the merged records? [y/N] "):
                    sys.exit("aborted")
            else:
                sys.exit(
                    f"host '{old}' is not registered and stdin is not a TTY; "
                    f"add --yes to confirm the rename non-interactively"
                )
        return new

    if not interactive:
        sys.exit(
            f"host '{working_host}' is not registered in hosts.json and stdin is not a TTY; "
            f"re-run interactively to choose a publish-safe slug, or pass "
            f"--rename {working_host}=<slug> --yes"
        )
    print(f"Host '{working_host}' (from the working file) is not registered in hosts.json.")
    print("Enter a publish-safe host id to register it under (lowercase letters, digits,")
    print("dashes; e.g. 'ryzen-v100'). Press Enter to keep the working file's host id.")
    try:
        val = input(f"  host id [{working_host}]: ").strip()
    except EOFError:
        sys.exit("aborted")
    target = val or working_host
    if not _slug_ok(target):
        sys.exit(f"'{target}' is not a publish-safe slug (lowercase letters, digits, dashes)")
    return target


def merge_hosts_entry(hosts_doc: HostsDoc, target_id: str) -> HostsDoc:
    """Refresh target_id's registry entry using collect's merge rules
    (curated fields preserved; os/cpu/devices/tools refreshed from detection;
    hostname dropped). Registers the host if absent. Returns the updated doc.

    The refresh surveys the LOCAL machine, so it first verifies (via the
    fingerprint matcher) that this machine actually IS the target host; a
    mismatch is refused (it would clobber the target's os/cpu/devices with
    this machine's). A not-yet-registered target is exempt: registering a
    new host from the local machine is the intended flow."""
    existing = next((h for h in hosts_doc["hosts"] if h.get("id") == target_id), None)
    cpu = collect.detect_cpu()
    devices = collect.detect_opencl()
    gpu_names = [d["name"] for d in devices if d.get("type") == "gpu"]
    if existing is not None:
        matches = hostmatch.match_hosts(hosts_doc["hosts"], cpu, gpu_names)
        if existing not in matches:
            where = f" (it matches {[h.get('id') for h in matches]})" if matches else ""
            sys.exit(
                f"this machine's fingerprint does not match host '{target_id}' in the "
                f"registry{where}; refusing to refresh its entry from this machine. "
                f"Re-run on the matching machine, or re-run with --no-refresh to fold "
                f"in records only."
            )
    entry = collect.build_entry(target_id, {}, existing=existing, detected=devices)
    hosts_doc["hosts"] = [h for h in hosts_doc["hosts"] if h.get("id") != target_id]
    hosts_doc["hosts"].append(entry)
    hosts_doc["hosts"].sort(key=lambda h: h["id"])
    return hosts_doc


def write_atomic(path: Path, text: str) -> None:
    """Write text to path via a unique same-directory temp file
    (tempfile.mkstemp) + os.replace, so a crash or a concurrent merge never
    leaves a torn or half-written canonical file. The temp file is removed if
    the write fails."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphbench merge", description=__doc__)
    parser.add_argument(
        "working_file",
        nargs="?",
        default=None,
        help=(
            "Per-host working file to merge (default: the sole results/runs_<host>.jsonl, "
            "when exactly one exists)"
        ),
    )
    parser.add_argument(
        "--rename",
        metavar="OLD=NEW",
        default=None,
        help="Rename the working file's host id (OLD must match it); NEW must be a publish-safe slug",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm the rename without prompting (required for non-interactive renames)",
    )
    parser.add_argument(
        "--no-refresh",
        action="store_true",
        help=(
            "Skip the registry refresh (records-only merge; hosts.json is left untouched). "
            "The host must already be registered. Use when folding in another host's file "
            "on a different machine."
        ),
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Rebuild dashboard/index.html afterwards (always renders the default results/ locations)",
    )
    parser.add_argument(
        "--hosts", default=str(HOSTS_FILE), help="Registry file (default: results/hosts.json)"
    )
    parser.add_argument(
        "--runs",
        default=str(RUNS_FILE),
        help="Canonical records file (default: results/runs.jsonl)",
    )
    args = parser.parse_args(argv)

    rename = None
    if args.rename is not None:
        if "=" not in args.rename:
            sys.exit(f"--rename expects OLD=NEW, got '{args.rename}'")
        old, new = args.rename.split("=", 1)
        rename = (old.strip(), new.strip())

    # 1. Resolve the working file. With no argument, use the sole
    #    results/runs_*.jsonl (the pattern cannot match the canonical
    #    runs.jsonl); refuse when there is nothing or more than one.
    wf = args.working_file
    if wf is None:
        results_dir = config.ROOT / "results"
        candidates = sorted(results_dir.glob("runs_*.jsonl")) if results_dir.exists() else []
        if len(candidates) == 1:
            wf = candidates[0]
            print(f"No working file given; using the sole one found: {wf}")
        elif not candidates:
            sys.exit(
                "no per-host working files found in results/ "
                "(expected runs_<host>.jsonl from `graphbench run`/`bench`)"
            )
        else:
            sys.exit(
                "multiple per-host working files found in results/: "
                + ", ".join(p.name for p in candidates)
                + "; pass a path explicitly"
            )
    wf = Path(wf)
    if not wf.exists():
        sys.exit(f"working file not found: {wf}")

    # 2. Sanity-check the working file.
    records, problems = check_working_file(wf)
    if problems:
        print(f"INVALID working file {wf}:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        sys.exit(1)
    working_host = records[0]["host"]

    # 3. Load the registry and resolve the host id.
    hosts_path = Path(args.hosts)
    if not hosts_path.exists():
        sys.exit(f"registry not found: {hosts_path} (run graphbench collect first)")
    hosts_doc = json.loads(hosts_path.read_text())
    registered = {h.get("id") for h in hosts_doc.get("hosts", [])}
    target = resolve_host_id(working_host, registered, rename, args.yes)

    # 4. Union + dedupe (rename the incoming records' host if needed).
    # dict(r, host=...) yields a plain dict, not a RunRecord, hence the cast.
    incoming: list[RunRecord] = (
        [cast(RunRecord, dict(r, host=target)) for r in records]
        if target != working_host
        else records
    )
    canonical = stats.load_runs(args.runs)
    merged, dropped = merge_records(canonical, incoming)

    # 5. Refresh the registry entry (registers the host if absent). Skipped
    # with --no-refresh: records-only merge, hosts.json left untouched (the
    # host must already be registered for validation to pass).
    if not args.no_refresh:
        hosts_doc = merge_hosts_entry(hosts_doc, target)

    # 6. Validate the merged result in memory before touching anything.
    errors = validate.validate_hosts(hosts_doc) + validate.validate_runs(merged, hosts_doc["hosts"])
    if errors:
        print("INVALID merged result - canonical files left untouched:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    # 7. Write: hosts.json first (additive), then runs.jsonl; both atomic.
    write_atomic(hosts_path, json.dumps(hosts_doc, indent=2) + "\n")
    runs_path = Path(args.runs)
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(runs_path, "\n".join(json.dumps(r) for r in merged) + ("\n" if merged else ""))

    # Summary.
    canon_keys = {record_key(r) for r in canonical}
    inc_keys = {record_key(r) for r in incoming}
    added = len(inc_keys - canon_keys)
    superseded = dropped - (len(incoming) - len(inc_keys)) - (len(canonical) - len(canon_keys))
    renamed = f" (host '{working_host}' -> '{target}')" if target != working_host else ""
    print(f"Merged {wf}: {len(incoming)} record(s){renamed}")
    print(f"  runs: {len(canonical)} -> {len(merged)} ({added} added, {superseded} superseded)")
    if args.no_refresh:
        print("  hosts.json untouched (--no-refresh)")
    else:
        verb = "updated" if target in registered else "registered"
        print(f"  host '{target}' {verb} in {hosts_path}")
    print(f"  validated OK: {len(hosts_doc['hosts'])} host(s), {len(merged)} run record(s)")

    if args.render:
        from . import render_dashboard

        print("\n=== graphbench render dashboard ===")
        render_dashboard.main([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
