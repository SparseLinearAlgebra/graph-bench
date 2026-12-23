"""Unit tests for register (fingerprint-driven host registration)."""

import json
import os

import pytest

from graphbench import collect, register

I7_4790 = "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"
RX6750XT = "AMD Radeon RX 6750 XT"
GT1030 = "NVIDIA GeForce GT 1030"

EXISTING_HOST = {
    "id": "i7-rx6750xt",
    "os": "Debian GNU/Linux forky/sid",
    "cpu": I7_4790,
    "ram_gib": 31,
    "devices": [
        {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
        {
            "id": "rx6750xt",
            "vendor": "amd",
            "type": "gpu",
            "name": "AMD Radeon RX 6750 XT (gfx1031)",
        },
    ],
    "tools": {"spla": "b7d2159"},
}


@pytest.fixture()
def reg_env(tmp_path, monkeypatch):
    """Isolated registry + canned detection for register.main."""
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": [dict(EXISTING_HOST)]}, indent=2))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    monkeypatch.setattr(collect, "detect_cpu", lambda: I7_4790)
    monkeypatch.setattr(collect, "detect_os", lambda: "Ubuntu 24.04.2 LTS")
    monkeypatch.setattr(
        collect,
        "detect_opencl",
        lambda: [{"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": RX6750XT}],
    )
    monkeypatch.setattr(collect, "detect_tool_version", lambda tool: None)
    monkeypatch.setattr(collect, "detect_ram_gib", lambda *a, **k: 31)
    return hosts_file


def _read(hosts_file):
    return json.loads(hosts_file.read_text())


def _set_gpus(monkeypatch, gpus):
    monkeypatch.setattr(collect, "detect_opencl", lambda: gpus)


def test_register_refreshes_matched_host(reg_env):
    rc = register.main([])
    assert rc == 0
    doc = _read(reg_env)
    assert [h["id"] for h in doc["hosts"]] == ["i7-rx6750xt"]
    h = doc["hosts"][0]
    assert h["ram_gib"] == 31  # curated value preserved
    assert h["tools"].get("spla") == "b7d2159"  # curated tool version preserved


def test_register_refresh_is_idempotent(reg_env):
    register.main([])
    first = reg_env.read_text()
    register.main([])
    assert reg_env.read_text() == first


def test_register_writes_registry_atomically(reg_env):
    rc = register.main([])
    assert rc == 0
    assert [h["id"] for h in _read(reg_env)["hosts"]] == ["i7-rx6750xt"]
    assert list(reg_env.parent.glob("*.tmp")) == []


def test_register_crash_mid_write_leaves_registry_untouched(reg_env, monkeypatch):
    # A crash at the os.replace step must leave the registry untouched: a
    # plain write_text would have torn it, so this proves the register write
    # path goes through write_atomic.
    before = reg_env.read_text()

    def _boom(*a, **k):
        raise OSError("simulated crash")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        register.main([])
    assert reg_env.read_text() == before
    assert list(reg_env.parent.glob("*.tmp")) == []


def test_register_new_machine_non_tty_hard_stops(reg_env, monkeypatch):
    # A different machine (extra GPU) is not in the registry.
    _set_gpus(
        monkeypatch,
        [
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": GT1030},
            {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": RX6750XT},
        ],
    )
    with pytest.raises(SystemExit) as exc:
        register.main([])
    assert exc.value.code != 0
    msg = str(exc.value.code)
    assert "i7-4790-gt1030-rx6750xt" in msg  # suggested slug
    assert "--yes" in msg
    # Registry untouched.
    assert [h["id"] for h in _read(reg_env)["hosts"]] == ["i7-rx6750xt"]


def test_register_new_machine_yes_accepts_slug(reg_env, monkeypatch):
    _set_gpus(
        monkeypatch,
        [
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": GT1030},
            {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": RX6750XT},
        ],
    )
    rc = register.main(["--yes"])
    assert rc == 0
    doc = _read(reg_env)
    assert sorted(h["id"] for h in doc["hosts"]) == ["i7-4790-gt1030-rx6750xt", "i7-rx6750xt"]
    new = next(h for h in doc["hosts"] if h["id"] == "i7-4790-gt1030-rx6750xt")
    assert new["ram_gib"] == 31  # detected RAM filled in for new hosts
    assert new["os"] == "Ubuntu 24.04.2 LTS"


def test_register_new_machine_interactive_confirm(reg_env, monkeypatch):
    _set_gpus(monkeypatch, [{"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": GT1030}])

    class FakeTTY:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    rc = register.main([])
    assert rc == 0
    assert "i7-4790-gt1030" in [h["id"] for h in _read(reg_env)["hosts"]]


def test_register_new_machine_interactive_decline(reg_env, monkeypatch):
    _set_gpus(monkeypatch, [{"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": GT1030}])

    class FakeTTY:
        def isatty(self):
            return True

    monkeypatch.setattr("sys.stdin", FakeTTY())
    monkeypatch.setattr("builtins.input", lambda *a: "n")
    with pytest.raises(SystemExit):
        register.main([])
    assert [h["id"] for h in _read(reg_env)["hosts"]] == ["i7-rx6750xt"]


def test_register_degenerate_cpu_key_refuses_auto_registration(reg_env, monkeypatch):
    # A degenerate CPU key ('unknown') must never auto-register: it would
    # make the entry indistinguishable from other unknown-CPU machines.
    monkeypatch.setattr(collect, "detect_cpu", lambda: "unknown")
    with pytest.raises(SystemExit) as exc:
        register.main(["--yes"])
    msg = str(exc.value.code)
    assert "--host" in msg
    # Registry untouched.
    assert [h["id"] for h in _read(reg_env)["hosts"]] == ["i7-rx6750xt"]


def test_register_ambiguous_fingerprint_hard_stops(reg_env):
    twin = dict(EXISTING_HOST, id="i7-rx6750xt-b")
    reg_env.write_text(json.dumps({"hosts": [EXISTING_HOST, twin]}))
    with pytest.raises(SystemExit) as exc:
        register.main([])
    msg = str(exc.value.code)
    assert "i7-rx6750xt" in msg and "i7-rx6750xt-b" in msg


def test_register_derived_slug_collision_refused(reg_env, monkeypatch):
    # The derived slug equals an existing entry whose fingerprint does NOT
    # match this machine: merging into it would clobber that machine's
    # record, so hard-stop (the --host branch has this guard; the derived
    # slug branch must too).
    other = dict(
        EXISTING_HOST,
        id="i7-4790-gt1030-rx6750xt",
        cpu="Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz",
    )
    reg_env.write_text(json.dumps({"hosts": [EXISTING_HOST, other]}))
    _set_gpus(
        monkeypatch,
        [
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": GT1030},
            {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": RX6750XT},
        ],
    )
    with pytest.raises(SystemExit) as exc:
        register.main(["--yes"])
    msg = str(exc.value.code)
    assert "i7-4790-gt1030-rx6750xt" in msg
    assert "--host" in msg
    # No merge: the other machine's entry is untouched.
    doc = _read(reg_env)
    assert len(doc["hosts"]) == 2
    other_now = next(h for h in doc["hosts"] if h["id"] == "i7-4790-gt1030-rx6750xt")
    assert other_now["cpu"] == "Intel(R) Core(TM) i7-8700 CPU @ 3.20GHz"


def test_register_explicit_new_host_matching_fingerprint_refused(reg_env):
    # Deliberate behavior change: creating a second entry with a fingerprint
    # that already matches a registry host makes every future auto-resolution
    # on this machine ambiguous, so it is refused (previously allowed).
    with pytest.raises(SystemExit) as exc:
        register.main(["--host=my-new-box"])
    msg = str(exc.value.code)
    assert "i7-rx6750xt" in msg  # the matching host is named
    assert "--force" in msg
    assert [h["id"] for h in _read(reg_env)["hosts"]] == ["i7-rx6750xt"]


def test_register_explicit_new_host_matching_fingerprint_force(reg_env):
    # --force creates the duplicate anyway (the old, now-explicit behavior).
    rc = register.main(["--host=my-new-box", "--force"])
    assert rc == 0
    assert "my-new-box" in [h["id"] for h in _read(reg_env)["hosts"]]


def test_register_explicit_host_conflicting_fingerprint_refused(reg_env, monkeypatch):
    # --host points at the existing entry, but the live machine's fingerprint
    # does not match it (different GPU set) -> refuse to clobber it.
    _set_gpus(monkeypatch, [{"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": GT1030}])
    with pytest.raises(SystemExit) as exc:
        register.main(["--host=i7-rx6750xt"])
    assert "fingerprint" in str(exc.value.code)
    assert [h["id"] for h in _read(reg_env)["hosts"]] == ["i7-rx6750xt"]
