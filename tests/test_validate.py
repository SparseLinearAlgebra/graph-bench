"""Characterization tests for validate (hosts.json + runs.jsonl checks)."""

import json

from graphbench import validate


def _hosts_doc(fixture_dir, name):
    return json.loads((fixture_dir / name).read_text())


def _runs(fixture_dir, name):
    text = (fixture_dir / name).read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _runs_errors(fixture_dir, name):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    return validate.validate_runs(_runs(fixture_dir, name), hosts)


def _valid_record(**over):
    """A record that passes every check (lagraph on host-cpu, ok)."""
    rec = {
        "ts": "2026-01-01T00:00:00Z",
        "host": "h1",
        "device": "host-cpu",
        "tool": "lagraph",
        "tool_version": "v1.2.2",
        "algo": "bfs",
        "graph": "bcsstk08",
        "params": {},
        "status": "ok",
        "warmup_ms": 1.0,
        "avg_ms": 2.0,
        "sd_ms": 0.1,
        "min_ms": 1.5,
        "max_ms": 2.5,
    }
    rec.update(over)
    return rec


def test_validate_hosts_valid(fixture_dir):
    doc = _hosts_doc(fixture_dir, "validate_hosts_valid.json")
    assert validate.validate_hosts(doc) == []


def test_validate_hosts_duplicate_host_id(fixture_dir):
    doc = _hosts_doc(fixture_dir, "validate_hosts_dup_host.json")
    errors = validate.validate_hosts(doc)
    assert any("duplicate host id" in e for e in errors)


def test_validate_hosts_missing_device_field(fixture_dir):
    doc = _hosts_doc(fixture_dir, "validate_hosts_missing_field.json")
    errors = validate.validate_hosts(doc)
    assert any("missing field 'vendor'" in e for e in errors)


def test_validate_hosts_bad_device_type(fixture_dir):
    doc = _hosts_doc(fixture_dir, "validate_hosts_bad_type.json")
    errors = validate.validate_hosts(doc)
    assert any("invalid type 'tpu'" in e for e in errors)


def test_validate_runs_valid(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    runs = _runs(fixture_dir, "validate_runs_valid.jsonl")
    assert validate.validate_runs(runs, hosts) == []


def test_validate_runs_unknown_tool(fixture_dir):
    errors = _runs_errors(fixture_dir, "validate_runs_bad_tool.jsonl")
    assert any("unknown tool" in e for e in errors)


def test_validate_runs_unknown_algo(fixture_dir):
    errors = _runs_errors(fixture_dir, "validate_runs_bad_algo.jsonl")
    assert any("unknown algo" in e for e in errors)


def test_validate_runs_unknown_graph(fixture_dir):
    errors = _runs_errors(fixture_dir, "validate_runs_bad_graph.jsonl")
    assert any("unknown graph" in e for e in errors)


def test_validate_runs_bad_status(fixture_dir):
    errors = _runs_errors(fixture_dir, "validate_runs_bad_status.jsonl")
    assert any("invalid status" in e for e in errors)


def test_validate_runs_negative_timing(fixture_dir):
    errors = _runs_errors(fixture_dir, "validate_runs_negative_timing.jsonl")
    assert any("non-negative" in e for e in errors)


# --- New consistency checks (in-memory records/registry) --------------------


def test_validate_runs_duplicate_key(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    runs = [_valid_record(), _valid_record(ts="2026-01-01T00:00:01Z")]
    errors = validate.validate_runs(runs, hosts)
    assert any("duplicate key" in e and "line 2" in e for e in errors)


def test_validate_runs_lagraph_on_gpu(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    runs = [_valid_record(device="v100")]
    errors = validate.validate_runs(runs, hosts)
    assert any("lagraph is CPU-only" in e and "'v100'" in e for e in errors)


def test_validate_runs_spla_without_opencl(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    runs = [_valid_record(tool="spla", device="host-cpu")]
    errors = validate.validate_runs(runs, hosts)
    assert any("opencl mapping" in e and "'host-cpu'" in e for e in errors)


def test_validate_runs_spla_with_opencl_is_clean(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    runs = [_valid_record(tool="spla", device="v100")]
    assert validate.validate_runs(runs, hosts) == []


def test_validate_runs_error_missing_error_field(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    for status in ("error", "skipped"):
        errors = validate.validate_runs([_valid_record(status=status)], hosts)
        assert any("missing the 'error' field" in e for e in errors), status


def test_validate_runs_non_dict_record_reported_not_raised(fixture_dir):
    # A valid-JSON non-object line must be reported as an error, not
    # crash validate with an AttributeError traceback.
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    for bad in ([1, 2, 3], 42, "a string", None):
        errors = validate.validate_runs([bad], hosts)
        assert any("not a JSON object" in e for e in errors), bad


def test_validate_runs_bad_ts(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    for bad in (None, "yesterday", "2026-01-01 00:00:00", 1767225600):
        errors = validate.validate_runs([_valid_record(ts=bad)], hosts)
        assert any("ISO-8601" in e for e in errors), bad


def test_validate_runs_zero_avg_rejected(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    errors = validate.validate_runs([_valid_record(avg_ms=0.0)], hosts)
    assert any(
        "avg_ms" in e and "re-run the benchmark or remove the record" in e for e in errors
    ), errors


def test_validate_runs_zero_min_max_rejected(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    errors = validate.validate_runs([_valid_record(min_ms=0.0, max_ms=0.0)], hosts)
    assert any("'min_ms' is 0" in e for e in errors), errors
    assert any("'max_ms' is 0" in e for e in errors), errors


def test_validate_runs_zero_avg_names_the_record(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    errors = validate.validate_runs([_valid_record(avg_ms=0.0)], hosts)
    e = next(e for e in errors if "avg_ms" in e)
    for part in (
        "host=h1",
        "device=host-cpu",
        "tool=lagraph",
        "algo=bfs",
        "graph=bcsstk08",
        "ts=2026-01-01T00:00:00Z",
    ):
        assert part in e, (part, e)


def test_validate_runs_positive_timings_accepted(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    assert validate.validate_runs([_valid_record()], hosts) == []


def test_validate_runs_new_checks_clean(fixture_dir):
    hosts = _hosts_doc(fixture_dir, "validate_hosts_valid.json")["hosts"]
    runs = [
        _valid_record(),  # lagraph on host-cpu, ok
        _valid_record(tool="spla", device="v100", algo="tc", status="error", error="oom"),
    ]
    assert validate.validate_runs(runs, hosts) == []


def test_validate_hosts_duplicate_opencl_indices(fixture_dir):
    doc = _hosts_doc(fixture_dir, "validate_hosts_valid.json")
    # A second device pointing at the same physical OpenCL device as v100.
    doc["hosts"][0]["devices"].append(
        {
            "id": "pocl-cpu",
            "vendor": "unknown",
            "type": "cpu",
            "name": "PoCL (host CPU)",
            "opencl": {"platform": 0, "device": 0},
        }
    )
    errors = validate.validate_hosts(doc)
    assert any("duplicates opencl" in e and "'pocl-cpu'" in e for e in errors)
