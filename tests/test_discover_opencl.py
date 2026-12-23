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

# A second host (the "other machine") with a V100, plus the enumeration this
# machine would report for it.
V100_MAPPING = [
    {
        "platform": 0,
        "name": "NVIDIA CUDA",
        "devices": [{"device": 0, "name": "Tesla V100 SXM2 32GB", "vendor": "nvidia"}],
    },
]
LOCAL_HOST = {
    "id": "i7-4790-gt1030-rx6750xt",
    "cpu": "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz",
    "devices": [
        {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"},
    ],
}
RYZEN_HOST = {
    "id": "ryzen-v100",
    "cpu": "AMD Ryzen 7 PRO 5755G",
    "devices": [
        {"id": "v100", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA Tesla V100 SXM2 32GB"},
    ],
}


def _stub_main_env(tmp_path, monkeypatch, mapping, local_matches):
    """Wire discover_opencl.main to a tmp registry with a stubbed
    enumeration and a controlled local fingerprint."""
    (tmp_path / "results").mkdir()
    hosts_file = tmp_path / "results" / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": [LOCAL_HOST, RYZEN_HOST]}, indent=2) + "\n")
    monkeypatch.setattr(discover_opencl.opencl_enum, "enumerate", lambda root: mapping)
    monkeypatch.setattr(
        discover_opencl.opencl_enum, "find_enum_bin", lambda root: tmp_path / "opencl_enum"
    )
    monkeypatch.setattr(discover_opencl.hostmatch, "live_fingerprint", lambda: ("cpu", ["gpu"]))
    monkeypatch.setattr(
        discover_opencl.hostmatch,
        "match_hosts",
        lambda hosts, cpu, gpus: [h for h in hosts if h["id"] in local_matches],
    )
    return hosts_file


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


# --- --fix --host <other-host> guard ------------------------------------------
#
# --fix persists THIS machine's enumeration to the named host's entry. With an
# explicit --host the resolution is a pure id lookup, so running it on the
# wrong box would silently rewrite another machine's mapping.


def test_fix_explicit_other_host_refused(tmp_path, monkeypatch, capsys):
    # The local fingerprint matches a DIFFERENT registered host: refuse,
    # naming both hosts, and leave the registry untouched.
    hosts_file = _stub_main_env(tmp_path, monkeypatch, V100_MAPPING, ["i7-4790-gt1030-rx6750xt"])
    before = hosts_file.read_text()
    with pytest.raises(SystemExit) as exc:
        discover_opencl.main(["--fix", "--host", "ryzen-v100"], repo_root=tmp_path)
    msg = str(exc.value.code)
    assert "i7-4790-gt1030-rx6750xt" in msg and "ryzen-v100" in msg
    assert "--force" in msg
    assert hosts_file.read_text() == before  # not rewritten


def test_fix_explicit_other_host_force_proceeds(tmp_path, monkeypatch, capsys):
    # --force overrides the refusal: the mapping is written from this
    # machine's enumeration.
    hosts_file = _stub_main_env(tmp_path, monkeypatch, V100_MAPPING, ["i7-4790-gt1030-rx6750xt"])
    discover_opencl.main(["--fix", "--host", "ryzen-v100", "--force"], repo_root=tmp_path)
    saved = json.loads(hosts_file.read_text())["hosts"]
    ryzen = next(h for h in saved if h["id"] == "ryzen-v100")
    assert ryzen["devices"][0]["opencl"] == {"platform": 0, "device": 0}


def test_fix_explicit_local_host_proceeds_silently(tmp_path, monkeypatch, capsys):
    # The local fingerprint matches the explicit host: no warning, no
    # refusal, the mapping is repaired as usual.
    hosts_file = _stub_main_env(tmp_path, monkeypatch, MAPPING, ["i7-4790-gt1030-rx6750xt"])
    discover_opencl.main(["--fix", "--host", "i7-4790-gt1030-rx6750xt"], repo_root=tmp_path)
    out = capsys.readouterr().out
    assert "warning" not in out
    saved = json.loads(hosts_file.read_text())["hosts"]
    local = next(h for h in saved if h["id"] == "i7-4790-gt1030-rx6750xt")
    assert local["devices"][0]["opencl"] == {"platform": 0, "device": 0}


def test_fix_explicit_host_no_local_match_warns_and_proceeds(tmp_path, monkeypatch, capsys):
    # The local fingerprint matches NOTHING (new or drifted machine): warn
    # (not refuse) that the mapping is written from this machine's
    # enumeration, then proceed.
    hosts_file = _stub_main_env(tmp_path, monkeypatch, V100_MAPPING, [])
    discover_opencl.main(["--fix", "--host", "ryzen-v100"], repo_root=tmp_path)
    out = capsys.readouterr().out
    assert "warning" in out and "ryzen-v100" in out
    saved = json.loads(hosts_file.read_text())["hosts"]
    ryzen = next(h for h in saved if h["id"] == "ryzen-v100")
    assert ryzen["devices"][0]["opencl"] == {"platform": 0, "device": 0}


def test_fix_written_atomically(tmp_path, monkeypatch):
    # The registry write must go through collect.write_atomic (crash-safe),
    # not a plain write_text.
    hosts_file = _stub_main_env(tmp_path, monkeypatch, MAPPING, ["i7-4790-gt1030-rx6750xt"])
    calls = []
    monkeypatch.setattr(discover_opencl.collect, "write_atomic", lambda p, t: calls.append((p, t)))
    discover_opencl.main(["--fix", "--host", "i7-4790-gt1030-rx6750xt"], repo_root=tmp_path)
    assert len(calls) == 1
    path, text = calls[0]
    assert path == hosts_file
    saved = json.loads(text)["hosts"]
    local = next(h for h in saved if h["id"] == "i7-4790-gt1030-rx6750xt")
    assert local["devices"][0]["opencl"] == {"platform": 0, "device": 0}
