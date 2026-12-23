"""Tests for discover_opencl._fix (persistent opencl mapping repair)."""

import json

import pytest

from graphbench import discover_opencl

MAPPING = [
    {
        "platform": 0,
        "name": "NVIDIA CUDA",
        "devices": [{"device": 0, "name": "GeForce GT 1030", "vendor": "nvidia"}],
    },
    {
        "platform": 1,
        "name": "AMD GPU",
        "devices": [{"device": 0, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"}],
    },
]


def _write_hosts(tmp_path, host):
    f = tmp_path / "hosts.json"
    f.write_text(json.dumps({"hosts": [host]}, indent=2) + "\n")
    return f


def test_fix_repairs_and_persists(tmp_path, capsys):
    host = {
        "id": "h",
        "devices": [
            {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
            # stale: points at a non-existent index
            {
                "id": "gt1030",
                "vendor": "nvidia",
                "type": "gpu",
                "name": "NVIDIA GeForce GT 1030",
                "opencl": {"platform": 9, "device": 9},
            },
            # missing: no mapping yet
            {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"},
        ],
    }
    hosts_file = _write_hosts(tmp_path, host)
    discover_opencl._fix(MAPPING, host, "h", hosts_file)  # no SystemExit
    # Persisted to the file.
    saved = json.loads(hosts_file.read_text())["hosts"][0]
    by_id = {d["id"]: d for d in saved["devices"]}
    assert by_id["gt1030"]["opencl"] == {"platform": 0, "device": 0}  # repaired
    assert by_id["rx6750xt"]["opencl"] == {"platform": 1, "device": 0}  # added
    assert "opencl" not in by_id["host-cpu"]  # native CPU never touched
    out = capsys.readouterr().out
    assert "repaired gt1030" in out
    assert "added    rx6750xt" in out
    assert "Updated" in out


def test_fix_nothing_to_fix_does_not_rewrite(tmp_path, capsys):
    host = {
        "id": "h",
        "devices": [
            {
                "id": "gt1030",
                "vendor": "nvidia",
                "type": "gpu",
                "name": "NVIDIA GeForce GT 1030",
                "opencl": {"platform": 0, "device": 0},  # already correct
            }
        ],
    }
    hosts_file = _write_hosts(tmp_path, host)
    before = hosts_file.read_text()
    discover_opencl._fix(MAPPING, host, "h", hosts_file)
    assert hosts_file.read_text() == before  # not rewritten
    assert "nothing to fix" in capsys.readouterr().out


def test_fix_unresolved_exits_and_leaves_untouched(tmp_path, capsys):
    # Two same-vendor candidates both identity-match the entry name ->
    # ambiguous -> unresolved. The stale mapping is left untouched (not
    # persisted) and the command exits non-zero.
    ambiguous = [
        {
            "platform": 0,
            "name": "AMD GPU",
            "devices": [
                {"device": 0, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"},
                {"device": 1, "name": "AMD Radeon RX 6750", "vendor": "amd"},
            ],
        }
    ]
    host = {
        "id": "h",
        "devices": [
            {
                "id": "rx6750xt",
                "vendor": "amd",
                "type": "gpu",
                "name": "AMD Radeon RX 6750 XT",
                "opencl": {"platform": 0, "device": 5},  # stale, unresolvable
            }
        ],
    }
    hosts_file = _write_hosts(tmp_path, host)
    with pytest.raises(SystemExit) as exc:
        discover_opencl._fix(ambiguous, host, "h", hosts_file)
    assert exc.value.code == 1
    # Left untouched (not persisted).
    saved = json.loads(hosts_file.read_text())["hosts"][0]
    assert saved["devices"][0]["opencl"] == {"platform": 0, "device": 5}
    assert "could not unambiguously resolve" in capsys.readouterr().out
