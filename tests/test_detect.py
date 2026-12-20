"""Unit tests for detect (hardware survey) and collect.detect_ram_gib."""

import json

from graphbench import collect, detect


def test_detect_ram_gib_parses_meminfo(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       32234328 kB\nMemFree:         1234567 kB\nMemAvailable:    20000000 kB\n"
    )
    assert collect.detect_ram_gib(str(meminfo)) == 31  # 32234328 kB ~= 30.75 GiB


def test_detect_ram_gib_missing_file(monkeypatch):
    # Pinned to Linux: the other platforms have fallbacks that WOULD detect
    # RAM here.
    monkeypatch.setattr(collect.platform, "system", lambda: "Linux")
    assert collect.detect_ram_gib("/nonexistent/meminfo") is None


def test_detect_ram_gib_macos_fallback(monkeypatch):
    # macOS: hw.memsize (total RAM) so a new host registers with a number.
    from graphbench import download

    monkeypatch.setattr(collect.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        download.subprocess,
        "check_output",
        lambda cmd, **kw: b"17179869184\n",  # 16 GiB
    )
    assert collect.detect_ram_gib("/nonexistent/meminfo") == 16


def test_detect_ram_gib_windows_fallback(monkeypatch):
    # Windows: GlobalMemoryStatusEx's ullTotalPhys (total RAM).
    from graphbench import download

    class _Byref:
        def __init__(self, obj):
            self.obj = obj

    class _Kernel32:
        def GlobalMemoryStatusEx(self, stat_ref):
            stat_ref.obj.ullTotalPhys = 16 * 1024**3
            stat_ref.obj.ullAvailPhys = 8 * 1024**3
            return True

    class _FakeCtypes:
        class Structure:
            _fields_ = []

        class _Windll:
            kernel32 = _Kernel32()

        windll = _Windll()
        byref = _Byref
        c_ulong = int
        c_ulonglong = int

        @staticmethod
        def sizeof(cls):
            return 64

    monkeypatch.setattr(collect.platform, "system", lambda: "Windows")
    monkeypatch.setattr(download, "ctypes", _FakeCtypes())
    assert collect.detect_ram_gib("/nonexistent/meminfo") == 16


def test_detect_main_prints_entry_and_suggested_id(tmp_path, capsys, monkeypatch):
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": []}))
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    monkeypatch.setattr(collect, "detect_cpu", lambda: "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz")
    monkeypatch.setattr(collect, "detect_os", lambda: "Ubuntu 24.04.2 LTS")
    monkeypatch.setattr(
        collect,
        "detect_opencl",
        lambda: [
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"},
            {
                "id": "pocl-cpu",
                "vendor": "intel",
                "type": "cpu",
                "name": "PoCL (host CPU)",
                "opencl": {"platform": 0, "device": 0},
            },
        ],
    )
    monkeypatch.setattr(collect, "detect_tool_version", lambda tool: None)
    monkeypatch.setattr(collect, "detect_ram_gib", lambda *a, **k: 31)

    rc = detect.main([])
    assert rc == 0
    out = capsys.readouterr()
    entry = json.loads(out.out)
    assert entry["id"] == "i7-4790-gt1030"  # suggested slug (no registry match)
    assert entry["os"] == "Ubuntu 24.04.2 LTS"
    assert entry["cpu"] == "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"
    assert entry["ram_gib"] == 31
    ids = [d["id"] for d in entry["devices"]]
    assert ids[0] == "host-cpu"  # native CPU entry first
    assert "gt1030" in ids and "pocl-cpu" in ids
    assert "i7-4790-gt1030" in out.err


def test_detect_main_reports_registry_match(tmp_path, capsys, monkeypatch):
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(
        json.dumps(
            {
                "hosts": [
                    {
                        "id": "i7-rx6750xt",
                        "cpu": "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz",
                        "devices": [
                            {
                                "id": "host-cpu",
                                "vendor": "unknown",
                                "type": "cpu",
                                "name": "Host CPU (native)",
                            },
                            {
                                "id": "rx6750xt",
                                "vendor": "amd",
                                "type": "gpu",
                                "name": "AMD Radeon RX 6750 XT (gfx1031)",
                            },
                        ],
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    monkeypatch.setattr(collect, "detect_cpu", lambda: "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz")
    monkeypatch.setattr(collect, "detect_os", lambda: "Debian GNU/Linux forky/sid")
    monkeypatch.setattr(
        collect,
        "detect_opencl",
        lambda: [
            {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"},
        ],
    )
    monkeypatch.setattr(collect, "detect_tool_version", lambda tool: None)
    monkeypatch.setattr(collect, "detect_ram_gib", lambda *a, **k: 31)

    rc = detect.main([])
    assert rc == 0
    out = capsys.readouterr()
    entry = json.loads(out.out)
    assert entry["id"] == "i7-rx6750xt"  # matched registry id, not a new slug
    assert "matches registry host" in out.err
