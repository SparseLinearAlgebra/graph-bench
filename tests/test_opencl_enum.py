"""Characterization tests for opencl_enum (_parse_enum_output, verify_device)."""

from pathlib import Path

import pytest

from graphbench import opencl_enum

# Fake spla-binary mapping: platform 0 = NVIDIA GPU, platform 1 = PoCL CPU.
FAKE_MAPPING = [
    {
        "platform": 0,
        "name": "NVIDIA CUDA",
        "devices": [{"device": 0, "name": "Tesla V100 SXM2 32GB", "vendor": "nvidia"}],
    },
    {
        "platform": 1,
        "name": "Portable Computing Language",
        "devices": [{"device": 0, "name": "Intel(R) Core(TM) i5-8259U", "vendor": "pocl_cpu"}],
    },
]


def test_parse_enum_output_valid():
    text = (
        "P\t0\tNVIDIA CUDA\n"
        "D\t0\t0\tTesla V100 SXM2 32GB\tnvidia\n"
        "P\t1\tPortable Computing Language\n"
        "D\t1\t0\tIntel(R) Core(TM) i5-8259U\tpocl_cpu\n"
    )
    assert opencl_enum._parse_enum_output(text) == FAKE_MAPPING


def test_parse_enum_output_empty():
    assert opencl_enum._parse_enum_output("") == []
    assert opencl_enum._parse_enum_output("\n\n") == []


def test_parse_enum_output_platform_without_devices_dropped():
    # A P line with no following D lines (a platform with no usable device)
    # is dropped, matching the old probe's "no device" behaviour.
    text = "P\t0\tEmpty Platform\nP\t1\tNVIDIA CUDA\nD\t1\t0\tTesla V100\tnvidia\n"
    mapping = opencl_enum._parse_enum_output(text)
    assert [p["platform"] for p in mapping] == [1]


def test_parse_enum_output_preserves_order_and_multiple_devices():
    text = (
        "P\t0\tAMD GPU\n"
        "D\t0\t0\tAMD Radeon RX 6750 XT\tamd\n"
        "D\t0\t1\tAMD Radeon RX 580\tamd\n"
        "P\t1\tNVIDIA CUDA\n"
        "D\t1\t0\tGeForce GT 1030\tnvidia\n"
    )
    mapping = opencl_enum._parse_enum_output(text)
    assert [p["platform"] for p in mapping] == [0, 1]
    assert [d["device"] for d in mapping[0]["devices"]] == [0, 1]
    assert mapping[0]["devices"][1]["name"] == "AMD Radeon RX 580"


def test_parse_enum_output_ignores_malformed_lines():
    text = (
        "garbage line\n"
        "P\t0\tNVIDIA CUDA\n"
        "D\t0\t0\tTesla V100\tnvidia\n"
        "D\t0\t0\ttoo-few-fields\n"  # only 4 fields -> ignored
        "P\t1\n"  # only 2 fields -> ignored
    )
    mapping = opencl_enum._parse_enum_output(text)
    assert mapping == [
        {
            "platform": 0,
            "name": "NVIDIA CUDA",
            "devices": [{"device": 0, "name": "Tesla V100", "vendor": "nvidia"}],
        }
    ]


def test_parse_enum_output_handles_full_cap_table():
    # The enum tool caps at 64 platforms x 64 devices; the parser must
    # capture a full table without dropping rows.
    lines = []
    for p in range(64):
        lines.append(f"P\t{p}\tPlatform {p}\n")
        for d in range(64):
            lines.append(f"D\t{p}\t{d}\tDevice {p}-{d}\tnvidia\n")
    mapping = opencl_enum._parse_enum_output("".join(lines))
    assert len(mapping) == 64
    assert all(len(plat["devices"]) == 64 for plat in mapping)
    assert mapping[63]["devices"][63] == {
        "device": 63,
        "name": "Device 63-63",
        "vendor": "nvidia",
    }


def test_parse_enum_output_bad_platform_index_raises():
    # A non-integer platform index (truncation, format drift) is a hard
    # error - the mapping would be incomplete and silently mis-resolve.
    with pytest.raises(opencl_enum.OpenCLEnumError) as exc:
        opencl_enum._parse_enum_output("P\tx\tNVIDIA CUDA\n")
    assert "malformed platform line" in str(exc.value)


def test_parse_enum_output_bad_device_index_raises():
    # Same for the device indices: OpenCLEnumError, not a raw ValueError.
    with pytest.raises(opencl_enum.OpenCLEnumError) as exc:
        opencl_enum._parse_enum_output("P\t0\tNVIDIA CUDA\nD\t0\ty\tTesla V100\tnvidia\n")
    assert "malformed device line" in str(exc.value)


# --- find_enum_bin / _run_enum ------------------------------------------------


def test_find_enum_bin_uses_bench_driver_spla(tmp_path, monkeypatch):
    exe = tmp_path / "opencl_enum"
    exe.write_text("x")
    monkeypatch.setenv("BENCH_DRIVER_SPLA", str(tmp_path))
    assert opencl_enum.find_enum_bin(Path("/nonexistent")) == exe


def test_find_enum_bin_missing_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_DRIVER_SPLA", str(tmp_path))  # empty dir
    with pytest.raises(opencl_enum.OpenCLEnumError):
        opencl_enum.find_enum_bin(Path("/nonexistent"))


def _fake_proc(returncode=0, stdout="", stderr=""):
    class Proc:
        pass

    p = Proc()
    p.returncode = returncode
    p.stdout = stdout
    p.stderr = stderr
    return p


def test_run_enum_returns_stdout(tmp_path, monkeypatch):
    (tmp_path / "opencl_enum").write_text("x")
    monkeypatch.setenv("BENCH_DRIVER_SPLA", str(tmp_path))
    out = "P\t0\tPlat\nD\t0\t0\tDev\tnvidia\n"
    monkeypatch.setattr(opencl_enum.subprocess, "run", lambda *a, **k: _fake_proc(stdout=out))
    assert opencl_enum._run_enum(Path("/nonexistent")) == out


def test_run_enum_nonzero_exit_raises(tmp_path, monkeypatch):
    (tmp_path / "opencl_enum").write_text("x")
    monkeypatch.setenv("BENCH_DRIVER_SPLA", str(tmp_path))
    monkeypatch.setattr(
        opencl_enum.subprocess, "run", lambda *a, **k: _fake_proc(returncode=1, stderr="boom")
    )
    with pytest.raises(opencl_enum.OpenCLEnumError) as exc:
        opencl_enum._run_enum(Path("/nonexistent"))
    assert "boom" in str(exc.value)


def test_run_enum_timeout_raises(tmp_path, monkeypatch):
    (tmp_path / "opencl_enum").write_text("x")
    monkeypatch.setenv("BENCH_DRIVER_SPLA", str(tmp_path))

    def boom(*a, **k):
        raise opencl_enum.subprocess.TimeoutExpired(cmd="opencl_enum", timeout=1)

    monkeypatch.setattr(opencl_enum.subprocess, "run", boom)
    with pytest.raises(opencl_enum.OpenCLEnumError):
        opencl_enum._run_enum(Path("/nonexistent"))


def test_enumerate_parses_run_output(monkeypatch):
    monkeypatch.setattr(opencl_enum, "_run_enum", lambda root: "P\t0\tPlat\nD\t0\t0\tDev\tnvidia\n")
    assert opencl_enum.enumerate(Path("/nonexistent")) == [
        {
            "platform": 0,
            "name": "Plat",
            "devices": [{"device": 0, "name": "Dev", "vendor": "nvidia"}],
        }
    ]


def test_verify_device_matching_vendor():
    entry = {
        "id": "v100",
        "vendor": "nvidia",
        "type": "gpu",
        "opencl": {"platform": 0, "device": 0},
    }
    assert opencl_enum.verify_device(FAKE_MAPPING, entry) is None


def test_verify_device_wrong_vendor():
    entry = {"id": "v100", "vendor": "amd", "type": "gpu", "opencl": {"platform": 0, "device": 0}}
    err = opencl_enum.verify_device(FAKE_MAPPING, entry)
    assert err is not None
    assert "'nvidia'" in err and "'amd'" in err


def test_verify_device_missing_device():
    entry = {
        "id": "v100",
        "vendor": "nvidia",
        "type": "gpu",
        "opencl": {"platform": 0, "device": 5},
    }
    err = opencl_enum.verify_device(FAKE_MAPPING, entry)
    assert err is not None
    assert "has no device" in err


def test_verify_device_cpu_expects_pocl():
    entry = {
        "id": "pocl-cpu",
        "vendor": "intel",
        "type": "cpu",
        "opencl": {"platform": 1, "device": 0},
    }
    assert opencl_enum.verify_device(FAKE_MAPPING, entry) is None


def test_verify_device_cpu_pointing_at_gpu():
    entry = {
        "id": "pocl-cpu",
        "vendor": "intel",
        "type": "cpu",
        "opencl": {"platform": 0, "device": 0},
    }
    err = opencl_enum.verify_device(FAKE_MAPPING, entry)
    assert err is not None
    assert "PoCL CPU" in err


def test_verify_device_without_opencl_is_skipped():
    entry = {"id": "host-cpu", "vendor": "unknown", "type": "cpu"}
    assert opencl_enum.verify_device(FAKE_MAPPING, entry) is None


def test_verify_device_same_vendor_swap_caught():
    # Two same-vendor GPUs: a stale/swapped index resolves to the OTHER card,
    # which shares the vendor. The identity-grade name check must catch this
    # (a vendor-only check would pass it and silently benchmark the wrong GPU).
    mapping = [
        {
            "platform": 0,
            "name": "NVIDIA CUDA",
            "devices": [
                {"device": 0, "name": "GeForce GT 1030", "vendor": "nvidia"},
                {"device": 1, "name": "Tesla V100 SXM2 32GB", "vendor": "nvidia"},
            ],
        },
    ]
    # Correct index: the resolved device identity-matches the entry name -> OK.
    ok = {
        "id": "gt1030",
        "vendor": "nvidia",
        "type": "gpu",
        "name": "GeForce GT 1030",
        "opencl": {"platform": 0, "device": 0},
    }
    assert opencl_enum.verify_device(mapping, ok) is None
    # Swapped index: resolves to the V100 (same vendor) -> caught.
    swapped = {
        "id": "gt1030",
        "vendor": "nvidia",
        "type": "gpu",
        "name": "GeForce GT 1030",
        "opencl": {"platform": 0, "device": 1},
    }
    err = opencl_enum.verify_device(mapping, swapped)
    assert err is not None
    assert "swap" in err
    # An entry with no name falls back to vendor-only (no identity check).
    unnamed = {
        "id": "gt1030",
        "vendor": "nvidia",
        "type": "gpu",
        "opencl": {"platform": 0, "device": 1},
    }
    assert opencl_enum.verify_device(mapping, unnamed) is None


# --- opencl bootstrap (match_device / populate_opencl) ------------------------
#
# Fake mapping shaped like the self-hosted smoke runner: platform 0 = NVIDIA
# GT 1030, platform 1 = AMD RX 6750 XT, platform 2 = PoCL CPU.

RUNNER_MAPPING = [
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
    {
        "platform": 2,
        "name": "Portable Computing Language",
        "devices": [{"device": 0, "name": "Intel(R) Core(TM) i7-4790", "vendor": "pocl_cpu"}],
    },
]


def test_match_device_gpu_by_vendor():
    dev = {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"}
    assert opencl_enum.match_device(RUNNER_MAPPING, dev) == {"platform": 0, "device": 0}


def test_match_device_pocl_cpu():
    dev = {"id": "pocl-cpu", "vendor": "intel", "type": "cpu", "name": "PoCL (host CPU)"}
    assert opencl_enum.match_device(RUNNER_MAPPING, dev) == {"platform": 2, "device": 0}


def test_match_device_disambiguates_by_name():
    # Two AMD GPUs: the name decides which one.
    mapping = [
        {
            "platform": 0,
            "name": "AMD GPU",
            "devices": [
                {"device": 0, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"},
                {"device": 1, "name": "AMD Radeon RX 580", "vendor": "amd"},
            ],
        }
    ]
    dev = {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"}
    assert opencl_enum.match_device(mapping, dev) == {"platform": 0, "device": 0}


def test_match_device_ambiguous_name_returns_none():
    # Both candidates fuzzy-match the entry name: refuse to guess.
    mapping = [
        {
            "platform": 0,
            "name": "AMD GPU",
            "devices": [
                {"device": 0, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"},
                {"device": 1, "name": "AMD Radeon RX 6750", "vendor": "amd"},
            ],
        }
    ]
    dev = {"id": "x", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"}
    assert opencl_enum.match_device(mapping, dev) is None


def test_match_device_no_candidate_returns_none():
    dev = {"id": "powervr", "vendor": "img", "type": "gpu", "name": "PowerVR BXE-2-32"}
    assert opencl_enum.match_device(RUNNER_MAPPING, dev) is None


def test_match_device_single_candidate_rejects_invisible_sibling():
    # The registry has two AMD GPUs but spla sees only one (driver issue,
    # probe timeout): the visible card matches, but the invisible one must
    # NOT inherit the visible card's index - a lone candidate is still
    # name-checked for named GPU entries (never guess).
    mapping = [
        {
            "platform": 0,
            "name": "AMD GPU",
            "devices": [{"device": 0, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"}],
        }
    ]
    rx6750xt = {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"}
    rx580 = {"id": "rx580", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 580"}
    assert opencl_enum.match_device(mapping, rx6750xt) == {"platform": 0, "device": 0}
    assert opencl_enum.match_device(mapping, rx580) is None


def test_populate_opencl_fills_missing_only():
    host = {
        "id": "i7-4790-gt1030-rx6750xt",
        "devices": [
            {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"},
            {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"},
            {"id": "pocl-cpu", "vendor": "intel", "type": "cpu", "name": "PoCL (host CPU)"},
        ],
    }
    populated = opencl_enum.populate_opencl(RUNNER_MAPPING, host)
    assert populated == ["gt1030", "rx6750xt", "pocl-cpu"]
    by_id = {d["id"]: d for d in host["devices"]}
    assert by_id["gt1030"]["opencl"] == {"platform": 0, "device": 0}
    assert by_id["rx6750xt"]["opencl"] == {"platform": 1, "device": 0}
    assert by_id["pocl-cpu"]["opencl"] == {"platform": 2, "device": 0}
    assert "opencl" not in by_id["host-cpu"]  # native CPU is not an OpenCL target


def test_populate_opencl_keeps_existing_mappings():
    host = {
        "id": "h",
        "devices": [
            {
                "id": "gt1030",
                "vendor": "nvidia",
                "type": "gpu",
                "name": "NVIDIA GeForce GT 1030",
                "opencl": {"platform": 7, "device": 3},
            }
        ],
    }
    assert opencl_enum.populate_opencl(RUNNER_MAPPING, host) == []
    assert host["devices"][0]["opencl"] == {"platform": 7, "device": 3}


# --- opencl auto-repair (sync_opencl) -----------------------------------------


def test_sync_opencl_repairs_stale():
    # A stored index that no longer resolves (ICD order shifted) is corrected
    # to the identity-matched device.
    devs = [
        {
            "id": "gt1030",
            "vendor": "nvidia",
            "type": "gpu",
            "name": "NVIDIA GeForce GT 1030",
            "opencl": {"platform": 9, "device": 9},  # stale
        }
    ]
    added, repaired, unresolved = opencl_enum.sync_opencl(RUNNER_MAPPING, devs)
    assert (added, unresolved) == ([], [])
    assert repaired == ["gt1030"]
    assert devs[0]["opencl"] == {"platform": 0, "device": 0}


def test_sync_opencl_adds_missing():
    devs = [{"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"}]
    added, repaired, unresolved = opencl_enum.sync_opencl(RUNNER_MAPPING, devs)
    assert (repaired, unresolved) == ([], [])
    assert added == ["gt1030"]
    assert devs[0]["opencl"] == {"platform": 0, "device": 0}


def test_sync_opencl_add_missing_false_leaves_missing():
    # The runtime check uses add_missing=False so it never newly enables a
    # spla cell mid-run: a device without a mapping is left alone.
    devs = [{"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"}]
    added, repaired, unresolved = opencl_enum.sync_opencl(RUNNER_MAPPING, devs, add_missing=False)
    assert (added, repaired, unresolved) == ([], [], [])
    assert "opencl" not in devs[0]


def test_sync_opencl_unresolved_stale_left_untouched():
    # Two same-vendor candidates both identity-match the entry name ->
    # match_device refuses to guess; the stale mapping is left untouched and
    # reported as unresolved (the caller hard-exits rather than run on a guess).
    mapping = [
        {
            "platform": 0,
            "name": "AMD GPU",
            "devices": [
                {"device": 0, "name": "AMD Radeon RX 6750 XT", "vendor": "amd"},
                {"device": 1, "name": "AMD Radeon RX 6750", "vendor": "amd"},
            ],
        }
    ]
    devs = [
        {
            "id": "rx6750xt",
            "vendor": "amd",
            "type": "gpu",
            "name": "AMD Radeon RX 6750 XT",
            "opencl": {"platform": 0, "device": 5},  # stale (non-existent index)
        }
    ]
    added, repaired, unresolved = opencl_enum.sync_opencl(mapping, devs)
    assert (added, repaired) == ([], [])
    assert unresolved == ["rx6750xt"]
    assert devs[0]["opencl"] == {"platform": 0, "device": 5}  # untouched


def test_sync_opencl_skips_host_cpu():
    devs = [{"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"}]
    added, repaired, unresolved = opencl_enum.sync_opencl(RUNNER_MAPPING, devs)
    assert (added, repaired, unresolved) == ([], [], [])
    assert "opencl" not in devs[0]


def test_sync_opencl_no_change_when_correct():
    devs = [
        {
            "id": "gt1030",
            "vendor": "nvidia",
            "type": "gpu",
            "name": "NVIDIA GeForce GT 1030",
            "opencl": {"platform": 0, "device": 0},  # already correct
        }
    ]
    added, repaired, unresolved = opencl_enum.sync_opencl(RUNNER_MAPPING, devs)
    assert (added, repaired, unresolved) == ([], [], [])
