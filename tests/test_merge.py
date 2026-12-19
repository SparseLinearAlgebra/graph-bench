"""Tests for the `graphbench merge` command (Phase 3 merge UX).

Covers:
- host-id resolution: registered / unregistered+interactive (mocked input) /
  unregistered non-interactive without --rename (must refuse) / --rename path
- union+dedupe semantics: ok beats later error, latest ts wins, multi-host
  non-interference, idempotent re-merge
- hosts.json entry merge: curated fields preserved, devices refreshed
- registry refresh guard: refused when the local fingerprint does not match
  the target host (canonical files untouched), proceeds when it matches
- failure safety: invalid incoming -> canonical files untouched
"""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from graphbench import collect, config, merge, validate

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------


def _dev(did, dtype="gpu", name=None, **extra):
    d = {"id": did, "vendor": "unknown", "type": dtype, "name": name or did}
    d.update(extra)
    return d


def _host(hid, devices, tools=None, **extra):
    e = {"id": hid, "os": "TestOS", "cpu": "Test CPU", "devices": devices}
    e.update(extra)
    e["tools"] = tools or {}
    return e


def _rec(ts, host, device, tool="spla", algo="bfs", graph="bcsstk08", status="ok", **extra):
    r = {
        "ts": ts,
        "host": host,
        "device": device,
        "tool": tool,
        "algo": algo,
        "graph": graph,
        "status": status,
        "params": {},
    }
    if status == "ok":
        r.update({"warmup_ms": 1.0, "avg_ms": 2.0, "sd_ms": 0.1, "min_ms": 1.5, "max_ms": 2.5})
    else:
        r["error"] = "boom"
    r.update(extra)
    return r


def _write_jsonl(path, records):
    Path(path).write_text("\n".join(json.dumps(r) for r in records) + "\n")


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write_hosts(path, doc):
    Path(path).write_text(json.dumps(doc, indent=2) + "\n")


def _stub_detection(monkeypatch, devices):
    """Stub the hardware survey so registry refresh is deterministic."""
    monkeypatch.setattr(collect, "detect_opencl", lambda: devices)
    monkeypatch.setattr(collect, "detect_os", lambda: "TestOS")
    monkeypatch.setattr(collect, "detect_cpu", lambda: "Test CPU")
    monkeypatch.setattr(collect, "detect_tool_version", lambda tool: None)


class _TTY:
    def isatty(self):
        return True


def _tty(monkeypatch, answers):
    """Make stdin a TTY and feed canned answers to input()."""
    monkeypatch.setattr(sys, "stdin", _TTY())
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(it))


@pytest.fixture()
def results(tmp_path):
    """A tmp results/ dir: two registered hosts + a small canonical runs.jsonl."""
    d = tmp_path / "results"
    d.mkdir()
    hosts = {
        "hosts": [
            _host(
                "host-a",
                [
                    _dev("host-cpu", "cpu", name="Host CPU (native)"),
                    _dev(
                        "v100",
                        name="NVIDIA Tesla V100-SXM2-32GB",
                        vendor="nvidia",
                        opencl={"platform": 0, "device": 0},
                        cores=5120,
                        memory_gb=32,
                        form_factor="discrete",
                        mobile=False,
                        label="NVIDIA Tesla V100",
                    ),
                ],
                tools={"spla": "v1"},
                ram_gib=16,
            ),
            _host(
                "host-b",
                [
                    _dev("host-cpu", "cpu", name="Host CPU (native)"),
                    _dev(
                        "vega8",
                        name="AMD Radeon gfx90c (iGPU)",
                        vendor="amd",
                        opencl={"platform": 1, "device": 0},
                        label="AMD Radeon Vega 8",
                    ),
                ],
                tools={"spla": "v1"},
            ),
        ]
    }
    _write_hosts(d / "hosts.json", hosts)
    canonical = [
        _rec("2026-01-01T00:00:00Z", "host-a", "v100", algo="bfs"),
        _rec("2026-01-01T00:00:01Z", "host-a", "v100", algo="sssp"),
        _rec("2026-01-01T00:00:02Z", "host-b", "vega8", algo="bfs"),
    ]
    _write_jsonl(d / "runs.jsonl", canonical)
    return d


def _args(results, *extra):
    return [
        *extra,
        "--hosts",
        str(results / "hosts.json"),
        "--runs",
        str(results / "runs.jsonl"),
    ]


# ---------------------------------------------------------------------------
# Pure dedupe / union semantics (ported from the retired merge_final tests)
# ---------------------------------------------------------------------------


def test_dedupe_ok_beats_later_error():
    ok = _rec("2026-01-01T00:00:00Z", "h", "d")
    err = _rec("2026-01-02T00:00:00Z", "h", "d", status="error")
    kept, dropped = merge.dedupe([ok, err])
    assert kept == [ok]
    assert dropped == 1


def test_dedupe_latest_ts_wins():
    old = _rec("2026-01-01T00:00:00Z", "h", "d")
    new = _rec("2026-01-02T00:00:00Z", "h", "d")
    kept, dropped = merge.dedupe([old, new])
    assert kept == [new]
    assert dropped == 1


def test_dedupe_distinct_keys_all_kept():
    a = _rec("2026-01-01T00:00:00Z", "h", "d")
    b = _rec("2026-01-01T00:00:00Z", "h", "d", graph="bcsstk33")
    kept, dropped = merge.dedupe([a, b])
    assert sorted(kept, key=lambda r: r["graph"]) == [a, b]
    assert dropped == 0


def test_merge_records_preserves_canonical_order_and_appends_new():
    canon = [
        _rec("2026-01-01T00:00:00Z", "host-a", "v100", algo="bfs"),
        _rec("2026-01-01T00:00:01Z", "host-a", "v100", algo="sssp"),
        _rec("2026-01-01T00:00:02Z", "host-b", "vega8", algo="bfs"),
    ]
    incoming = [
        _rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr"),
        _rec("2026-01-02T00:00:01Z", "host-a", "v100", algo="bfs"),  # supersedes canon[0]
    ]
    merged, dropped = merge.merge_records(canon, incoming)
    assert dropped == 1
    assert [(r["host"], r["algo"]) for r in merged] == [
        ("host-a", "bfs"),
        ("host-a", "sssp"),
        ("host-b", "bfs"),
        ("host-a", "pr"),
    ]
    # The superseded record is the newer one, in its original position.
    assert merged[0]["ts"] == "2026-01-02T00:00:01Z"


def test_merge_records_ok_beats_later_error_across_files():
    canon = [_rec("2026-01-01T00:00:00Z", "h", "d", status="ok")]
    inc = [_rec("2026-01-02T00:00:00Z", "h", "d", status="error")]
    merged, dropped = merge.merge_records(canon, inc)
    assert merged == canon
    assert dropped == 1


def test_merge_records_later_ok_supersedes_earlier_error():
    canon = [_rec("2026-01-01T00:00:00Z", "h", "d", status="error")]
    inc = [_rec("2026-01-02T00:00:00Z", "h", "d", status="ok")]
    merged, dropped = merge.merge_records(canon, inc)
    assert merged == inc
    assert dropped == 1


def test_merge_records_idempotent():
    canon = [_rec("2026-01-01T00:00:00Z", "h", "d")]
    inc = [
        _rec("2026-01-02T00:00:00Z", "h", "d"),
        _rec("2026-01-02T00:00:01Z", "h", "d", algo="pr"),
    ]
    once, _ = merge.merge_records(canon, inc)
    twice, dropped = merge.merge_records(once, inc)
    assert twice == once
    assert dropped == len(inc)


# ---------------------------------------------------------------------------
# Host-id resolution
# ---------------------------------------------------------------------------


def test_registered_host_used_as_is(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_host-a.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")])
    assert merge.main(_args(results, str(wf))) == 0
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "host-a" and r["algo"] == "pr" for r in after)


def test_unregistered_interactive_prompt_accepts_default(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    _tty(monkeypatch, [""])  # press Enter -> keep the working file's host id
    assert merge.main(_args(results, str(wf))) == 0
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "zhigul" for r in after)
    hosts = json.loads((results / "hosts.json").read_text())
    assert any(h["id"] == "zhigul" for h in hosts["hosts"])


def test_unregistered_interactive_prompt_renames(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    _tty(monkeypatch, ["ryzen-v100"])
    assert merge.main(_args(results, str(wf))) == 0
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "ryzen-v100" for r in after)
    assert not any(r["host"] == "zhigul" for r in after)


def test_unregistered_interactive_prompt_rejects_bad_slug(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    _tty(monkeypatch, ["My PC!"])
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0


def test_unregistered_non_interactive_without_rename_refuses(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    runs_before = (results / "runs.jsonl").read_text()
    hosts_before = (results / "hosts.json").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0
    assert (results / "runs.jsonl").read_text() == runs_before
    assert (results / "hosts.json").read_text() == hosts_before


def test_rename_non_interactive_with_yes(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    assert merge.main(_args(results, str(wf), "--rename", "zhigul=ryzen-v100", "--yes")) == 0
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "ryzen-v100" for r in after)
    assert not any(r["host"] == "zhigul" for r in after)


def test_rename_non_interactive_without_yes_refuses(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    runs_before = (results / "runs.jsonl").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf), "--rename", "zhigul=ryzen-v100"))
    assert exc.value.code != 0
    assert (results / "runs.jsonl").read_text() == runs_before


def test_rename_interactive_confirms(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    _tty(monkeypatch, ["y"])
    assert merge.main(_args(results, str(wf), "--rename", "zhigul=ryzen-v100")) == 0
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "ryzen-v100" for r in after)


def test_rename_interactive_decline_aborts(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    _tty(monkeypatch, ["n"])
    runs_before = (results / "runs.jsonl").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf), "--rename", "zhigul=ryzen-v100"))
    assert exc.value.code != 0
    assert (results / "runs.jsonl").read_text() == runs_before


def test_rename_old_must_match_working_host(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf), "--rename", "other=ryzen-v100", "--yes"))
    assert exc.value.code != 0


def test_rename_invalid_slug_refuses(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf), "--rename", "zhigul=Bad Slug!", "--yes"))
    assert exc.value.code != 0


def test_rename_unneeded_when_registered_refuses(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_host-a.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")])
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf), "--rename", "host-a=other", "--yes"))
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# Working-file resolution (no positional argument)
# ---------------------------------------------------------------------------


def test_default_working_file_sole_match(results, tmp_path, monkeypatch, capsys):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    monkeypatch.setattr(config, "ROOT", tmp_path)
    wf = results / "runs_host-a.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")])
    assert merge.main(_args(results)) == 0
    # The chosen file is announced.
    assert f"using the sole one found: {wf}" in capsys.readouterr().out
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "host-a" and r["algo"] == "pr" for r in after)


def test_default_working_file_none_found(results, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results))
    assert "no per-host working files found" in exc.value.code
    assert "runs_<host>.jsonl" in exc.value.code


def test_default_working_file_multiple_lists_candidates(results, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    _write_jsonl(results / "runs_host-a.jsonl", [_rec("2026-01-02T00:00:00Z", "host-a", "v100")])
    _write_jsonl(results / "runs_host-b.jsonl", [_rec("2026-01-02T00:00:00Z", "host-b", "vega8")])
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results))
    assert "runs_host-a.jsonl" in exc.value.code
    assert "runs_host-b.jsonl" in exc.value.code
    assert "pass a path explicitly" in exc.value.code


def test_explicit_working_file_wins_over_default(results, tmp_path, monkeypatch):
    _stub_detection(
        monkeypatch,
        [_dev("vega8", name="AMD Radeon gfx90c (iGPU)", opencl={"platform": 1, "device": 0})],
    )
    monkeypatch.setattr(config, "ROOT", tmp_path)
    _write_jsonl(
        results / "runs_host-a.jsonl", [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")]
    )
    _write_jsonl(
        results / "runs_host-b.jsonl", [_rec("2026-01-02T00:00:00Z", "host-b", "vega8", algo="pr")]
    )
    assert merge.main(_args(results, str(results / "runs_host-b.jsonl"))) == 0
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "host-b" and r["algo"] == "pr" for r in after)
    assert not any(r["host"] == "host-a" and r["algo"] == "pr" for r in after)


# ---------------------------------------------------------------------------
# Union + dedupe end-to-end (multi-host non-interference, idempotency)
# ---------------------------------------------------------------------------


def test_merge_multi_host_non_interference(results, monkeypatch):
    _stub_detection(
        monkeypatch,
        [_dev("vega8", name="AMD Radeon gfx90c (iGPU)", opencl={"platform": 1, "device": 0})],
    )
    wf = results / "runs_host-b.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-b", "vega8", algo="pr")])
    host_a_before = [r for r in _read_jsonl(results / "runs.jsonl") if r["host"] == "host-a"]
    assert merge.main(_args(results, str(wf))) == 0
    after = _read_jsonl(results / "runs.jsonl")
    # Merging host-b never alters host-a's records.
    assert [r for r in after if r["host"] == "host-a"] == host_a_before
    assert any(r["host"] == "host-b" and r["algo"] == "pr" for r in after)


def test_merge_idempotent(results, monkeypatch):
    _stub_detection(
        monkeypatch,
        [_dev("vega8", name="AMD Radeon gfx90c (iGPU)", opencl={"platform": 1, "device": 0})],
    )
    wf = results / "runs_host-b.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-b", "vega8", algo="pr")])
    args = _args(results, str(wf))
    assert merge.main(args) == 0
    runs_first = (results / "runs.jsonl").read_text()
    hosts_first = (results / "hosts.json").read_text()
    assert merge.main(args) == 0
    assert (results / "runs.jsonl").read_text() == runs_first
    assert (results / "hosts.json").read_text() == hosts_first


# ---------------------------------------------------------------------------
# hosts.json entry merge
# ---------------------------------------------------------------------------


def test_hosts_entry_curated_fields_preserved_devices_refreshed(results, monkeypatch):
    # The stubbed local machine matches host-a's fingerprint (same CPU, same
    # GPU set); the newly detected device is a PoCL CPU (CPU devices do not
    # affect the GPU fingerprint).
    _stub_detection(
        monkeypatch,
        [
            _dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 3, "device": 1}),
            _dev(
                "pocl-cpu",
                "cpu",
                name="AMD Ryzen 7 PRO 5755G (PoCL)",
                opencl={"platform": 0, "device": 0},
            ),
        ],
    )
    wf = results / "runs_host-a.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")])
    assert merge.main(_args(results, str(wf))) == 0
    hosts = json.loads((results / "hosts.json").read_text())
    a = next(h for h in hosts["hosts"] if h["id"] == "host-a")
    # Curated host-level field preserved.
    assert a["ram_gib"] == 16
    # Curated tool version preserved (detection found nothing).
    assert a["tools"] == {"spla": "v1"}
    v100 = next(d for d in a["devices"] if d["id"] == "v100")
    # opencl mapping refreshed from detection.
    assert v100["opencl"] == {"platform": 3, "device": 1}
    # Curated device fields preserved.
    assert v100["label"] == "NVIDIA Tesla V100"
    assert v100["cores"] == 5120
    assert v100["memory_gb"] == 32
    assert v100["form_factor"] == "discrete"
    assert v100["mobile"] is False
    # Newly detected device added.
    assert "pocl-cpu" in [d["id"] for d in a["devices"]]


def test_hosts_entry_registers_new_host(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_newhost.jsonl"
    _write_jsonl(
        wf,
        [
            _rec("2026-01-02T00:00:00Z", "newhost", "host-cpu", tool="lagraph"),
            _rec("2026-01-02T00:00:01Z", "newhost", "v100"),
        ],
    )
    _tty(monkeypatch, ["newhost"])  # accept the default id
    assert merge.main(_args(results, str(wf))) == 0
    hosts = json.loads((results / "hosts.json").read_text())
    nh = next(h for h in hosts["hosts"] if h["id"] == "newhost")
    assert {"host-cpu", "v100"} <= {d["id"] for d in nh["devices"]}
    # The merged result validates.
    assert validate.validate_hosts(hosts) == []
    assert validate.validate_runs(_read_jsonl(results / "runs.jsonl"), hosts["hosts"]) == []


# ---------------------------------------------------------------------------
# Registry refresh guard: the local machine must match the target host
# ---------------------------------------------------------------------------


def test_refresh_refused_when_local_machine_does_not_match(results, monkeypatch):
    # The local machine (stubbed) is a different machine than host-a: merging
    # host-a's working file here must refuse the refresh and leave both
    # canonical files untouched.
    _stub_detection(
        monkeypatch,
        [_dev("rx6750xt", name="AMD Radeon RX 6750 XT", opencl={"platform": 0, "device": 0})],
    )
    monkeypatch.setattr(collect, "detect_cpu", lambda: "Laptop CPU")
    wf = results / "runs_host-a.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")])
    runs_before = (results / "runs.jsonl").read_text()
    hosts_before = (results / "hosts.json").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0
    msg = str(exc.value.code)
    assert "host-a" in msg
    assert "--no-refresh" in msg
    assert (results / "runs.jsonl").read_text() == runs_before
    assert (results / "hosts.json").read_text() == hosts_before


def test_refresh_refused_when_local_machine_matches_another_host(results, monkeypatch):
    # The local machine IS host-b, but the working file is host-a's: the
    # error must name the host the fingerprint actually matches.
    _stub_detection(
        monkeypatch,
        [_dev("vega8", name="AMD Radeon gfx90c (iGPU)", opencl={"platform": 1, "device": 0})],
    )
    wf = results / "runs_host-a.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")])
    runs_before = (results / "runs.jsonl").read_text()
    hosts_before = (results / "hosts.json").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0
    assert "host-b" in str(exc.value.code)
    assert (results / "runs.jsonl").read_text() == runs_before
    assert (results / "hosts.json").read_text() == hosts_before


def test_refresh_proceeds_when_local_machine_matches_target(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_host-a.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-a", "v100", algo="pr")])
    assert merge.main(_args(results, str(wf))) == 0
    hosts = json.loads((results / "hosts.json").read_text())
    a = next(h for h in hosts["hosts"] if h["id"] == "host-a")
    # The local survey was used: the opencl mapping was refreshed.
    v100 = next(d for d in a["devices"] if d["id"] == "v100")
    assert v100["opencl"] == {"platform": 0, "device": 0}


# ---------------------------------------------------------------------------
# Records-only mode (--no-refresh): hosts.json untouched, no detection
# ---------------------------------------------------------------------------


def test_no_refresh_leaves_hosts_untouched_and_merges_records(results, monkeypatch):
    def _no_detect():
        raise AssertionError("detection must not run with --no-refresh")

    monkeypatch.setattr(collect, "detect_opencl", _no_detect)
    wf = results / "runs_host-b.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "host-b", "vega8", algo="pr")])
    hosts_before = (results / "hosts.json").read_text()
    assert merge.main(_args(results, str(wf), "--no-refresh")) == 0
    assert (results / "hosts.json").read_text() == hosts_before
    after = _read_jsonl(results / "runs.jsonl")
    assert any(r["host"] == "host-b" and r["algo"] == "pr" for r in after)


def test_no_refresh_unregistered_host_fails_validation(results, monkeypatch):
    # --no-refresh does not register the host, so an unregistered host fails
    # validation and neither canonical file is touched.
    wf = results / "runs_zhigul.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "zhigul", "v100")])
    _tty(monkeypatch, ["zhigul"])  # accept the default id
    runs_before = (results / "runs.jsonl").read_text()
    hosts_before = (results / "hosts.json").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf), "--no-refresh"))
    assert exc.value.code != 0
    assert (results / "runs.jsonl").read_text() == runs_before
    assert (results / "hosts.json").read_text() == hosts_before


# ---------------------------------------------------------------------------
# Failure safety: canonical files untouched on any failure
# ---------------------------------------------------------------------------


def test_invalid_incoming_canonical_untouched(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_bad.jsonl"
    # ok record missing its numeric timing fields
    wf.write_text(
        json.dumps(
            {
                "ts": "2026-01-02T00:00:00Z",
                "host": "host-a",
                "device": "v100",
                "tool": "spla",
                "algo": "bfs",
                "graph": "bcsstk08",
                "status": "ok",
            }
        )
        + "\n"
    )
    runs_before = (results / "runs.jsonl").read_text()
    hosts_before = (results / "hosts.json").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0
    assert (results / "runs.jsonl").read_text() == runs_before
    assert (results / "hosts.json").read_text() == hosts_before


def test_bad_json_incoming_refused(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_bad.jsonl"
    wf.write_text("not json\n")
    runs_before = (results / "runs.jsonl").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0
    assert (results / "runs.jsonl").read_text() == runs_before


def test_null_host_incoming_refused(results, monkeypatch, capsys):
    # A null/empty host must be rejected by the working-file check with a
    # clear error, not slip through to a confusing "host 'None'" prompt.
    wf = results / "runs_nullhost.jsonl"
    rec = _rec("2026-01-02T00:00:00Z", "host-a", "v100")
    rec["host"] = None
    _write_jsonl(wf, [rec])
    runs_before = (results / "runs.jsonl").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0
    assert "INVALID working file" in capsys.readouterr().err
    assert (results / "runs.jsonl").read_text() == runs_before


def test_multi_host_working_file_refused(results, monkeypatch):
    _stub_detection(
        monkeypatch, [_dev("v100", name="NVIDIA Tesla V100", opencl={"platform": 0, "device": 0})]
    )
    wf = results / "runs_mixed.jsonl"
    _write_jsonl(
        wf,
        [
            _rec("2026-01-02T00:00:00Z", "host-a", "v100"),
            _rec("2026-01-02T00:00:01Z", "host-b", "vega8"),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0


def test_validation_failure_canonical_untouched(results, monkeypatch):
    # Structurally valid record, but the device does not exist on the host
    # (detection sees no OpenCL devices) -> in-memory validation must fail
    # and neither canonical file may be touched.
    _stub_detection(monkeypatch, [])
    wf = results / "runs_ghost.jsonl"
    _write_jsonl(wf, [_rec("2026-01-02T00:00:00Z", "ghost", "v100")])
    _tty(monkeypatch, ["ghost"])
    runs_before = (results / "runs.jsonl").read_text()
    hosts_before = (results / "hosts.json").read_text()
    with pytest.raises(SystemExit) as exc:
        merge.main(_args(results, str(wf)))
    assert exc.value.code != 0
    assert (results / "runs.jsonl").read_text() == runs_before
    assert (results / "hosts.json").read_text() == hosts_before


def test_write_atomic_removes_temp_on_failure(tmp_path, monkeypatch):
    target = tmp_path / "out.jsonl"

    def _boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        merge.write_atomic(target, "data")
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# Working-file resolution
# ---------------------------------------------------------------------------


def test_default_working_file_picks_sole_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    d = tmp_path / "results"
    d.mkdir()
    _write_hosts(
        d / "hosts.json",
        {"hosts": [_host("testhost", [_dev("host-cpu", "cpu", name="Host CPU (native)")])]},
    )
    _write_jsonl(d / "runs.jsonl", [])
    _write_jsonl(
        d / "runs_testhost.jsonl",
        [_rec("2026-01-02T00:00:00Z", "testhost", "host-cpu", tool="lagraph")],
    )
    _stub_detection(monkeypatch, [])
    assert merge.main(["--hosts", str(d / "hosts.json"), "--runs", str(d / "runs.jsonl")]) == 0
    assert len(_read_jsonl(d / "runs.jsonl")) == 1


def test_missing_default_working_file_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    with pytest.raises(SystemExit) as exc:
        merge.main([])
    assert exc.value.code != 0


def test_explicit_missing_working_file_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        merge.main([str(tmp_path / "nope.jsonl")])
    assert exc.value.code != 0


# ---------------------------------------------------------------------------
# CLI wiring + spot check
# ---------------------------------------------------------------------------


def test_cli_dispatch_merge_help():
    from graphbench import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(["merge", "--help"])
    assert exc.value.code == 0


def test_spot_check_merge_into_copy_of_canonical(tmp_path, monkeypatch):
    """Merge a small canned working file into a copy of the repo's real
    canonical results: the result must be valid, deduped, and preserve the
    other hosts' records."""
    src = config.ROOT / "results"
    dst = tmp_path / "results"
    shutil.copytree(src, dst)
    # Stub the survey to match i5-irisxe's real fingerprint (the refresh
    # refuses to run from a non-matching machine); the detected GPU matches
    # the curated one, so the curated devices stay as-is.
    entry = next(
        h for h in json.loads((dst / "hosts.json").read_text())["hosts"] if h["id"] == "i5-irisxe"
    )
    _stub_detection(
        monkeypatch,
        [
            {
                "id": d["id"],
                "vendor": d.get("vendor", "unknown"),
                "type": "gpu",
                "name": d["name"],
                **({"opencl": d["opencl"]} if "opencl" in d else {}),
            }
            for d in entry["devices"]
            if d.get("type") == "gpu"
        ],
    )
    monkeypatch.setattr(collect, "detect_cpu", lambda: entry["cpu"])
    canon = _read_jsonl(dst / "runs.jsonl")
    base = next(r for r in canon if r["host"] == "i5-irisxe" and r["status"] == "ok")
    wf = dst / "runs_i5-irisxe.jsonl"
    _write_jsonl(
        wf,
        [
            dict(base, ts="2026-12-17T00:00:00Z", avg_ms=base["avg_ms"] + 1),  # supersedes
            dict(base, ts="2026-12-17T00:00:01Z", algo="sssp"),  # new or superseding
        ],
    )
    assert (
        merge.main([str(wf), "--hosts", str(dst / "hosts.json"), "--runs", str(dst / "runs.jsonl")])
        == 0
    )
    after = _read_jsonl(dst / "runs.jsonl")
    hosts = json.loads((dst / "hosts.json").read_text())
    # Valid.
    assert validate.validate_hosts(hosts) == []
    assert validate.validate_runs(after, hosts["hosts"]) == []
    # Deduped: one record per (host, device, tool, algo, graph).
    keys = [(r["host"], r["device"], r["tool"], r["algo"], r["graph"]) for r in after]
    assert len(keys) == len(set(keys))
    # The superseded record is the newer one.
    k = (base["host"], base["device"], base["tool"], base["algo"], base["graph"])
    matches = [r for r in after if (r["host"], r["device"], r["tool"], r["algo"], r["graph"]) == k]
    assert len(matches) == 1
    assert matches[0]["ts"] == "2026-12-17T00:00:00Z"
    # Every other host's records are preserved (count never shrinks).
    for h in {r["host"] for r in canon}:
        assert sum(1 for r in after if r["host"] == h) >= sum(1 for r in canon if r["host"] == h)
