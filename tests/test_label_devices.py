"""Characterization tests for label_devices (derive_label + main honesty)."""

import copy
import json

import pytest

from graphbench import label_devices

HOST = {
    "id": "h",
    "devices": [
        {
            "id": "gt1030",
            "name": "NVIDIA GeForce GT 1030",
            "label": "NVIDIA GeForce GT 1030",
        }
    ],
}


def _write_hosts(tmp_path, hosts):
    f = tmp_path / "hosts.json"
    f.write_text(json.dumps({"hosts": copy.deepcopy(hosts)}, indent=2) + "\n")
    return f


def test_derive_label_pocl_cpu():
    name = "Intel(R) Core(TM) i5-8259U CPU @ 2.30GHz"
    assert label_devices.derive_label(name, "pocl-cpu") == "PoCL CPU"


def test_derive_label_host_cpu():
    assert label_devices.derive_label("Host CPU (native)", "host-cpu") == "Host CPU"


def test_derive_label_strips_trademark_markers():
    assert (
        label_devices.derive_label("Intel(R) Iris(R) Xe Graphics", "irisxe")
        == "Intel Iris Xe Graphics"
    )
    assert (
        label_devices.derive_label("AMD Radeon(TM) RX 6750 XT", "rx6750xt")
        == "AMD Radeon RX 6750 XT"
    )


# --- main: honesty (unknown ids, no-op rewrites) ------------------------------


def test_label_unknown_device_id_exits_listing_available(tmp_path, monkeypatch):
    # An unknown --label id must exit with the available ids, not be
    # silently ignored.
    hosts_file = _write_hosts(tmp_path, [dict(HOST)])
    monkeypatch.setattr(label_devices, "HOSTS_FILE", hosts_file)
    with pytest.raises(SystemExit) as exc:
        label_devices.main(["--host", "h", "--label", "nosuch=Foo"])
    msg = str(exc.value.code)
    assert "nosuch" in msg
    assert "gt1030" in msg  # available ids are listed


def test_label_noop_relabel_does_not_rewrite(tmp_path, monkeypatch, capsys):
    # Non-TTY + --force on an already-labeled device with the SAME value:
    # the registry must not be rewritten (mtime + content) and the report
    # must say "unchanged", not "updated".
    hosts_file = _write_hosts(tmp_path, [dict(HOST)])
    monkeypatch.setattr(label_devices, "HOSTS_FILE", hosts_file)
    before = hosts_file.read_text()
    mtime_before = hosts_file.stat().st_mtime_ns
    label_devices.main(["--host", "h", "--force", "--label", "gt1030=NVIDIA GeForce GT 1030"])
    out = capsys.readouterr().out
    assert "unchanged" in out
    assert "Updated" not in out
    assert hosts_file.read_text() == before
    assert hosts_file.stat().st_mtime_ns == mtime_before


def test_label_changed_value_is_written(tmp_path, monkeypatch, capsys):
    # Control: a value that actually changes is written and reported.
    hosts_file = _write_hosts(tmp_path, [dict(HOST)])
    monkeypatch.setattr(label_devices, "HOSTS_FILE", hosts_file)
    label_devices.main(["--host", "h", "--label", "gt1030=GT 1030"])
    out = capsys.readouterr().out
    assert "Updated" in out
    saved = json.loads(hosts_file.read_text())["hosts"][0]
    assert saved["devices"][0]["label"] == "GT 1030"


def test_label_update_written_atomically(tmp_path, monkeypatch):
    # The registry write must go through collect.write_atomic (crash-safe),
    # not a plain write_text.
    hosts_file = _write_hosts(tmp_path, [dict(HOST)])
    monkeypatch.setattr(label_devices, "HOSTS_FILE", hosts_file)
    calls = []
    monkeypatch.setattr(label_devices.collect, "write_atomic", lambda p, t: calls.append((p, t)))
    label_devices.main(["--host", "h", "--label", "gt1030=GT 1030"])
    assert len(calls) == 1
    path, text = calls[0]
    assert path == hosts_file
    assert json.loads(text)["hosts"][0]["devices"][0]["label"] == "GT 1030"
