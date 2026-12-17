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
