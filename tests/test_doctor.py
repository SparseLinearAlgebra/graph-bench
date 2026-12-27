"""Unit + integration tests for the read-only `graphbench doctor` preflight."""

import json
from pathlib import Path
from unittest import mock

import pytest

from graphbench import doctor


@pytest.fixture
def on_path(monkeypatch):
    """Stub doctor._which so PATH lookups are deterministic."""

    def _set(*names):
        monkeypatch.setattr(doctor, "_which", lambda n: f"/usr/bin/{n}" if n in names else None)

    return _set


# --- _eval_gunrock -----------------------------------------------------------


def test_spla_built_requires_all_targets(tmp_path):
    # A partial build (bfs only) must not report as built.
    build_dir = tmp_path / "deps" / "spla" / "build"
    build_dir.mkdir(parents=True)
    (build_dir / ("bfs" + doctor.config.EXECUTABLE_EXT)).touch()
    assert doctor._spla_built(tmp_path) is False
    for t in doctor.build_spla.SPLA_TARGETS:
        if t == "opencl_enum" and doctor.config.SYSTEM == "windows":
            continue
        (build_dir / (t + doctor.config.EXECUTABLE_EXT)).touch()
    assert doctor._spla_built(tmp_path) is True


def test_gunrock_nvidia_ok(on_path):
    on_path("nvcc")
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {"cuda_arch": "121", "cuda_version": (12, 8), "gunrock_built": {"nvidia": False}}
    ok, reason = doctor._eval_gunrock(dev, ctx)
    assert ok is True and "sm_121" in reason


def test_gunrock_nvidia_missing_nvcc(on_path):
    on_path()  # nothing on PATH
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {"cuda_arch": "121", "cuda_version": None, "gunrock_built": {}}
    ok, reason = doctor._eval_gunrock(dev, ctx)
    assert ok is False and "nvcc" in reason


def test_gunrock_nvidia_no_arch(on_path):
    on_path("nvcc")
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {"cuda_arch": None, "cuda_version": (12, 8), "gunrock_built": {}}
    ok, reason = doctor._eval_gunrock(dev, ctx)
    assert ok is False and "arch" in reason


def test_gunrock_nvidia_cuda_too_old(on_path):
    on_path("nvcc")
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {"cuda_arch": "121", "cuda_version": (12, 4), "gunrock_built": {}}
    ok, reason = doctor._eval_gunrock(dev, ctx)
    assert ok is False and "too old" in reason


def test_gunrock_amd_ok(on_path):
    on_path("hipcc")
    dev = {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"}
    ctx = {"hip_arch": "gfx1031", "gunrock_built": {"amd": False}}
    ok, reason = doctor._eval_gunrock(dev, ctx)
    assert ok is True and "gfx1031" in reason


def test_gunrock_amd_missing_hipcc(on_path):
    on_path()
    dev = {"id": "rx6750xt", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 6750 XT"}
    ctx = {"hip_arch": "gfx1031", "gunrock_built": {}}
    ok, reason = doctor._eval_gunrock(dev, ctx)
    assert ok is False and "hipcc" in reason


# --- _eval_spla --------------------------------------------------------------


def test_spla_no_opencl():
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {"opencl": {"source": "none", "available": False, "devices": [], "note": "x"}}
    ok, reason = doctor._eval_spla(dev, ctx)
    assert ok is False and "no OpenCL" in reason


def test_spla_gpu_matched_via_clinfo():
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {
        "opencl": {
            "source": "clinfo",
            "available": True,
            "devices": [{"name": "NVIDIA GB10", "type": "gpu"}],
            "note": "x",
        }
    }
    ok, _ = doctor._eval_spla(dev, ctx)
    assert ok is True


def test_spla_gpu_tesla_matched_via_clinfo():
    # zhigul regression: clinfo names the V100 "Tesla V100-SXM2-32GB"
    # (no "NVIDIA" substring); the nvidia-smi row must still match it.
    dev = {"id": "v100", "vendor": "nvidia", "type": "gpu", "name": "Tesla V100-SXM2-32GB"}
    ctx = {
        "opencl": {
            "source": "clinfo",
            "available": True,
            "devices": [{"name": "Tesla V100-SXM2-32GB", "type": "gpu"}],
            "note": "x",
        }
    }
    ok, _ = doctor._eval_spla(dev, ctx)
    assert ok is True


def test_spla_gpu_no_matching_clinfo():
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {
        "opencl": {
            "source": "clinfo",
            "available": True,
            "devices": [{"name": "AMD Radeon RX 6750 XT", "type": "gpu"}],
            "note": "x",
        }
    }
    ok, reason = doctor._eval_spla(dev, ctx)
    assert ok is False and "no matching GPU" in reason


def test_spla_pocl_cpu():
    dev = {"id": "pocl-cpu", "vendor": "intel", "type": "cpu", "name": "PoCL (host CPU)"}
    ctx = {
        "opencl": {
            "source": "clinfo",
            "available": True,
            "devices": [{"name": "Intel CPU", "type": "cpu"}],
            "note": "x",
        }
    }
    ok, _ = doctor._eval_spla(dev, ctx)
    assert ok is True


def test_spla_icd_files_uncertain():
    dev = {"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
    ctx = {"opencl": {"source": "icd-files", "available": True, "devices": [], "note": "x"}}
    ok, _ = doctor._eval_spla(dev, ctx)
    assert ok is None  # presence known, GPU exposure unknown


def test_spla_cpu_icd_files_uncertain():
    # A PoCL CPU with only ICD files (no clinfo): we can't confirm a CPU
    # device is exposed, so the verdict is uncertain, not a hard "unavailable".
    dev = {"id": "pocl-cpu", "vendor": "intel", "type": "cpu", "name": "PoCL (host CPU)"}
    ctx = {"opencl": {"source": "icd-files", "available": True, "devices": [], "note": "x"}}
    ok, _ = doctor._eval_spla(dev, ctx)
    assert ok is None


# --- _eval_lagraph -----------------------------------------------------------


def test_lagraph_ok(on_path):
    on_path("cmake", "cc")
    dev = {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"}
    ok, _ = doctor._eval_lagraph(dev, {"lagraph_built": False})
    assert ok is True


def test_lagraph_no_cmake(on_path):
    on_path("cc")
    dev = {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"}
    ok, reason = doctor._eval_lagraph(dev, {"lagraph_built": False})
    assert ok is False and "cmake" in reason


def test_lagraph_no_cc(on_path):
    on_path("cmake")
    dev = {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"}
    ok, reason = doctor._eval_lagraph(dev, {"lagraph_built": False})
    assert ok is False and "C compiler" in reason


# --- _nvidia_gpus / _amd_gpus parsing ---------------------------------------


def test_nvidia_gpus_parses_nvidia_smi(monkeypatch):
    monkeypatch.setattr(
        doctor.collect,
        "run_cmd",
        lambda cmd, **kw: (
            "NVIDIA GB10, 12.1\nNVIDIA GeForce GT 1030, 6.1\n" if cmd[0] == "nvidia-smi" else None
        ),
    )
    gpus = doctor._nvidia_gpus()
    assert [g["compute_cap"] for g in gpus] == ["121", "61"]
    assert gpus[0]["vendor"] == "nvidia" and gpus[0]["type"] == "gpu"


def test_nvidia_gpus_empty_when_no_smi(monkeypatch):
    monkeypatch.setattr(doctor.collect, "run_cmd", lambda cmd, **kw: None)
    assert doctor._nvidia_gpus() == []


def test_amd_gpus_parses_rocminfo(monkeypatch):
    rocminfo = (
        "  Agent 0: <CPU>\n    Name: AMD Ryzen 7\n"
        "  Agent 1: <gfx1031> *\n    Name: AMD Radeon RX 6750 XT\n"
    )
    monkeypatch.setattr(
        doctor.collect, "run_cmd", lambda cmd, **kw: rocminfo if cmd[0] == "rocminfo" else None
    )
    gpus = doctor._amd_gpus()
    assert [g["name"] for g in gpus] == ["AMD Radeon RX 6750 XT"]  # CPU agent excluded
    assert gpus[0]["vendor"] == "amd"


def test_amd_gpus_parses_bare_agent_gfx_name(monkeypatch):
    # Newer rocminfo: bare "Agent N" whose Name: line is the gfx target.
    rocminfo = (
        "HSA Agents\n"
        "Agent 1\n  Name:                    AMD Ryzen 7 PRO 5755G with Radeon Graphics\n"
        "Agent 2\n  Name:                    gfx90c\n"
        "  Marketing Name:          AMD Radeon Graphics\n"
    )
    monkeypatch.setattr(
        doctor.collect, "run_cmd", lambda cmd, **kw: rocminfo if cmd[0] == "rocminfo" else None
    )
    gpus = doctor._amd_gpus()
    assert [g["name"] for g in gpus] == ["gfx90c"]  # CPU agent excluded
    assert gpus[0]["vendor"] == "amd" and gpus[0]["id"] == "vega8"


# --- clinfo_bin (prefer distro clinfo over a vendor one) ---------------------


def test_clinfo_bin_keeps_distro_clinfo(monkeypatch):
    # PATH clinfo is the distro one (not under a vendor dir): use it as-is.
    monkeypatch.setattr(doctor.collect.shutil, "which", lambda n: "/usr/bin/clinfo")
    assert doctor.collect.clinfo_bin() == "/usr/bin/clinfo"


def test_clinfo_bin_prefers_distro_over_vendor(monkeypatch):
    # PATH clinfo is ROCm's (vendor); a distro clinfo exists: prefer the distro.
    monkeypatch.setattr(doctor.collect.shutil, "which", lambda n: "/opt/rocm/bin/clinfo")
    monkeypatch.setattr(doctor.collect.os.path, "isfile", lambda p: p == "/usr/bin/clinfo")
    monkeypatch.setattr(doctor.collect.os, "access", lambda p, m: True)
    assert doctor.collect.clinfo_bin() == "/usr/bin/clinfo"


def test_clinfo_bin_falls_back_to_vendor_when_no_distro(monkeypatch):
    # PATH clinfo is a vendor one and no distro clinfo exists: keep the vendor.
    monkeypatch.setattr(doctor.collect.shutil, "which", lambda n: "/opt/rocm/bin/clinfo")
    monkeypatch.setattr(doctor.collect.os.path, "isfile", lambda p: False)
    assert doctor.collect.clinfo_bin() == "/opt/rocm/bin/clinfo"


# --- _opencl_info ------------------------------------------------------------


def test_opencl_info_none(on_path, monkeypatch):
    on_path()  # no clinfo
    monkeypatch.setattr(doctor, "_find_icd_files", lambda: [])
    info = doctor._opencl_info()
    assert info["available"] is False and info["source"] == "none"


def test_opencl_info_icd_files(on_path, monkeypatch):
    on_path()  # no clinfo
    monkeypatch.setattr(doctor, "_find_icd_files", lambda: ["/etc/OpenCL/vendors/nvidia.icd"])
    info = doctor._opencl_info()
    assert info["available"] is True and info["source"] == "icd-files"


def test_opencl_info_clinfo(on_path, monkeypatch):
    on_path("clinfo")
    monkeypatch.setattr(
        doctor.collect,
        "detect_opencl_clinfo",
        lambda: [{"platform": 0, "device": 0, "name": "NVIDIA GB10", "type": "gpu"}],
    )
    info = doctor._opencl_info()
    assert info["available"] is True and info["source"] == "clinfo"
    assert info["devices"] == [{"name": "NVIDIA GB10", "type": "gpu"}]


def test_opencl_info_clinfo_empty_has_diagnostic(on_path, monkeypatch):
    # clinfo present but lists no platforms (e.g. a broken ICD): the note
    # carries the exit code + first line + ICD files instead of a bare
    # "no platforms".
    on_path("clinfo")
    monkeypatch.setattr(doctor.collect, "detect_opencl_clinfo", lambda: [])
    monkeypatch.setattr(doctor, "_find_icd_files", lambda: ["/etc/OpenCL/vendors/nvidia.icd"])
    fake = mock.Mock(returncode=1, stdout=b"pci id for fd 9: 10de:1d01, driver (null)\n")
    monkeypatch.setattr(doctor.subprocess, "run", lambda *a, **kw: fake)
    info = doctor._opencl_info()
    assert info["available"] is False and info["source"] == "clinfo"
    assert "exit 1" in info["note"] and "driver (null)" in info["note"]
    assert "/etc/OpenCL/vendors/nvidia.icd" in info["note"]


# --- _find_icd_files (per-OS ICD dirs) ----------------------------------------


def _remap_icd_dirs(monkeypatch, tmp_path, dirs):
    """Remap the absolute ICD vendor dirs to tmp_path (they don't exist on a
    Linux test box); /etc/OpenCL/vendors is remapped to an absent dir so the
    result is deterministic."""
    remap = {"/etc/OpenCL/vendors": tmp_path / "absent-etc"}
    for i, d in enumerate(dirs):
        target = tmp_path / f"icd-dir-{i}"
        target.mkdir(parents=True, exist_ok=True)
        remap[d] = target
    real_path = Path
    monkeypatch.setattr(doctor, "Path", lambda s: real_path(remap.get(s, s)))
    monkeypatch.delenv("OCL_ICD_VENDORS", raising=False)
    return remap


def test_find_icd_files_macos_scans_system_dirs(monkeypatch, tmp_path):
    # On macOS the ICDs live under /System/Library (and /Library); without
    # clinfo those dirs must be scanned or doctor false-reports "no OpenCL
    # ICD found" (matters: CI builds spla on macOS).
    monkeypatch.setattr(doctor.config, "SYSTEM", "macos")
    remap = _remap_icd_dirs(
        monkeypatch,
        tmp_path,
        ["/System/Library/OpenCL/vendors", "/Library/OpenCL/vendors"],
    )
    (remap["/System/Library/OpenCL/vendors"] / "Apple.icd").touch()
    (remap["/Library/OpenCL/vendors"] / "PoCL.icd").touch()
    files = doctor._find_icd_files()
    assert str(remap["/System/Library/OpenCL/vendors"] / "Apple.icd") in files
    assert str(remap["/Library/OpenCL/vendors"] / "PoCL.icd") in files


def test_find_icd_files_linux_ignores_macos_dirs(monkeypatch, tmp_path):
    # On Linux the macOS dirs are not scanned (they don't exist there).
    monkeypatch.setattr(doctor.config, "SYSTEM", "linux")
    _remap_icd_dirs(monkeypatch, tmp_path, ["/System/Library/OpenCL/vendors"])
    assert doctor._find_icd_files() == []


# --- _detect_devices dedup/merge --------------------------------------------


def test_detect_devices_merges_opencl_into_gpu(monkeypatch):
    # nvidia-smi sees the GPU (no opencl); clinfo also sees it (with opencl).
    # The merged entry must carry the opencl mapping.
    monkeypatch.setattr(
        doctor,
        "_nvidia_gpus",
        lambda: [{"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}],
    )
    monkeypatch.setattr(doctor, "_amd_gpus", lambda: [])
    monkeypatch.setattr(
        doctor.collect,
        "detect_opencl_clinfo",
        lambda: [{"platform": 0, "device": 0, "name": "NVIDIA GB10", "type": "gpu"}],
    )
    devices = doctor._detect_devices()
    gpu = next(d for d in devices if d["id"] == "gb10")
    assert gpu["opencl"] == {"platform": 0, "device": 0}  # merged in
    assert sum(1 for d in devices if d["id"] == "gb10") == 1  # deduped
    assert any(d["id"] == "host-cpu" for d in devices)


def test_detect_devices_merges_tesla_clinfo_into_nvidia_row(monkeypatch):
    # zhigul regression: nvidia-smi and clinfo both see the V100, but the
    # clinfo name has no brand word. Must yield ONE v100 entry carrying
    # the OpenCL mapping, not a duplicate "unknown" entry.
    monkeypatch.setattr(
        doctor,
        "_nvidia_gpus",
        lambda: [{"id": "v100", "vendor": "nvidia", "type": "gpu", "name": "Tesla V100-SXM2-32GB"}],
    )
    monkeypatch.setattr(doctor, "_amd_gpus", lambda: [])
    monkeypatch.setattr(
        doctor.collect,
        "detect_opencl_clinfo",
        lambda: [{"platform": 1, "device": 0, "name": "Tesla V100-SXM2-32GB", "type": "gpu"}],
    )
    devices = doctor._detect_devices()
    v100s = [d for d in devices if d["id"] == "v100"]
    assert len(v100s) == 1
    assert v100s[0]["vendor"] == "nvidia"
    assert v100s[0]["opencl"] == {"platform": 1, "device": 0}


def test_detect_devices_no_opencl_keeps_gpu_without_mapping(monkeypatch):
    # DGX Spark case: nvidia-smi sees the GPU, but there is no OpenCL ICD at all.
    monkeypatch.setattr(
        doctor,
        "_nvidia_gpus",
        lambda: [{"id": "gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}],
    )
    monkeypatch.setattr(doctor, "_amd_gpus", lambda: [])
    monkeypatch.setattr(doctor.collect, "detect_opencl_clinfo", lambda: [])
    devices = doctor._detect_devices()
    gpu = next(d for d in devices if d["id"] == "gb10")
    assert "opencl" not in gpu  # no ICD -> no mapping, but the GPU is still listed


# --- _clinfo_gpu_rows (bare gfx dedup) --------------------------------------


def test_clinfo_gpu_rows_drops_bare_gfx():
    # AMD GPU listed twice: rusticl marketing name + native APP bare target.
    # The bare "gfx1031" is dropped; the marketing name and the NVIDIA GPU stay.
    rows = [
        {"platform": 0, "device": 0, "name": "NVIDIA GeForce GT 1030", "type": "gpu"},
        {
            "platform": 1,
            "device": 0,
            "name": "AMD Radeon RX 6750 XT (radeonsi, navi22)",
            "type": "gpu",
        },
        {"platform": 2, "device": 0, "name": "gfx1031", "type": "gpu"},
    ]
    assert [d["name"] for d in doctor._clinfo_gpu_rows(rows)] == [
        "NVIDIA GeForce GT 1030",
        "AMD Radeon RX 6750 XT (radeonsi, navi22)",
    ]


def test_clinfo_gpu_rows_keeps_bare_gfx_without_rich_sibling():
    # Only a bare gfx target (no rusticl marketing name): keep it.
    rows = [{"platform": 0, "device": 0, "name": "gfx1031", "type": "gpu"}]
    assert [d["name"] for d in doctor._clinfo_gpu_rows(rows)] == ["gfx1031"]


def test_detect_devices_runner_scenario(monkeypatch):
    # The self-hosted runner: NVIDIA GT 1030 (nvidia-smi), AMD RX 6750 XT
    # visible only via clinfo (rusticl + bare gfx1031), and a PoCL CPU.
    # Expect exactly gt1030, rx6750xt, pocl-cpu, host-cpu (no phantom gfx1031).
    monkeypatch.setattr(
        doctor,
        "_nvidia_gpus",
        lambda: [
            {"id": "gt1030", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GeForce GT 1030"}
        ],
    )
    monkeypatch.setattr(doctor, "_amd_gpus", lambda: [])  # rocminfo failed
    monkeypatch.setattr(
        doctor.collect,
        "detect_opencl_clinfo",
        lambda: [
            {"platform": 0, "device": 0, "name": "NVIDIA GeForce GT 1030", "type": "gpu"},
            {
                "platform": 1,
                "device": 0,
                "name": "AMD Radeon RX 6750 XT (radeonsi, navi22)",
                "type": "gpu",
            },
            {"platform": 2, "device": 0, "name": "gfx1031", "type": "gpu"},
            {
                "platform": 3,
                "device": 0,
                "name": "cpu-haswell-Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz",
                "type": "cpu",
            },
        ],
    )
    devices = doctor._detect_devices()
    assert {d["id"] for d in devices} == {"gt1030", "rx6750xt", "pocl-cpu", "host-cpu"}
    # The AMD GPU gained its OpenCL mapping from clinfo (rusticl platform).
    amd = next(d for d in devices if d["id"] == "rx6750xt")
    assert amd["opencl"] == {"platform": 1, "device": 0}
    # The PoCL CPU carries the canonical id and a CPU OpenCL mapping.
    pocl = next(d for d in devices if d["id"] == "pocl-cpu")
    assert pocl["type"] == "cpu" and pocl["opencl"] == {"platform": 3, "device": 0}
    # The GPU ids resolve to the runner's registry slug.
    gpu_ids = [d["id"] for d in devices if d.get("type") == "gpu"]
    slug = doctor.hostmatch.derive_host_slug("Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz", gpu_ids)
    assert slug == "i7-4790-gt1030-rx6750xt"


# --- run_cmd non-zero-exit tolerance -----------------------------------------


def test_run_cmd_tolerates_nonzero_exit():
    # clinfo/rocminfo can print healthy devices then exit non-zero (one broken
    # ICD). raise_on_error=False must keep the stdout; the default must not.
    assert doctor.collect.run_cmd(["sh", "-c", "echo hi; exit 3"], raise_on_error=False) == "hi\n"
    assert doctor.collect.run_cmd(["sh", "-c", "echo hi; exit 3"]) is None


# --- build_report / render / main (DGX Spark scenario) ----------------------


def _spark(monkeypatch):
    """A DGX Spark: aarch64, GB10 GPU (no OpenCL ICD), nvcc CUDA 12.8, cmake+cc."""
    monkeypatch.setattr(
        doctor.collect,
        "detect_cpu",
        lambda: "aarch64 (Hardware: nvidia, implementer 0x41, part 0xd0c)",
    )
    monkeypatch.setattr(doctor.collect, "detect_os", lambda: "Ubuntu 24.04.2 LTS")
    monkeypatch.setattr(doctor.collect, "detect_ram_gib", lambda *a, **k: 121)
    monkeypatch.setattr(doctor.collect, "load_hosts_doc", lambda: {"hosts": []})
    monkeypatch.setattr(doctor.collect, "detect_opencl_clinfo", lambda: [])
    monkeypatch.setattr(
        doctor,
        "_nvidia_gpus",
        lambda: [
            {
                "id": "gb10",
                "vendor": "nvidia",
                "type": "gpu",
                "name": "NVIDIA GB10",
                "compute_cap": "121",
            }
        ],
    )
    monkeypatch.setattr(doctor, "_amd_gpus", lambda: [])
    monkeypatch.setattr(
        doctor,
        "_opencl_info",
        lambda: {
            "source": "none",
            "available": False,
            "devices": [],
            "note": "no OpenCL ICD found (clinfo not installed)",
        },
    )
    monkeypatch.setattr(doctor.build_gunrock, "_nvcc_version", lambda: (12, 8))
    monkeypatch.setattr(doctor.build_gunrock, "detect_cuda_arch", lambda: "121")
    monkeypatch.setattr(doctor.build_gunrock, "detect_hip_arch", lambda: None)
    monkeypatch.setattr(
        doctor, "_which", lambda n: f"/usr/bin/{n}" if n in ("nvcc", "cmake", "cc") else None
    )
    monkeypatch.setattr(doctor, "_spla_built", lambda root: False)
    monkeypatch.setattr(doctor, "_gunrock_built", lambda root, b: False)
    monkeypatch.setattr(doctor, "_lagraph_built", lambda root: False)


def test_report_dgx_spark(monkeypatch):
    _spark(monkeypatch)
    report = doctor.build_report()
    plan = report["plan"]
    assert "gunrock(gb10)" in plan["will_bench"]
    assert "lagraph(host-cpu)" in plan["will_bench"]
    # spla on the GPU is unavailable (no OpenCL ICD)
    assert any(u.startswith("spla(gb10)") for u in plan["unavailable"])
    assert report["host"]["ram_gib"] == 121
    assert report["host"]["registry"]["matched"] is False


def test_registry_ambiguous(monkeypatch):
    # Two registry hosts share the fingerprint: the note must say "ambiguous",
    # not "no registry match".
    _spark(monkeypatch)
    monkeypatch.setattr(
        doctor.hostmatch,
        "match_hosts",
        lambda hosts, cpu, gpu_names: [{"id": "host-a"}, {"id": "host-b"}],
    )
    reg = doctor.build_report()["host"]["registry"]
    assert reg["matched"] is False
    assert "ambiguous" in reg["note"]
    assert "host-a" in reg["note"] and "host-b" in reg["note"]


def test_render_dgx_spark(monkeypatch, capsys):
    _spark(monkeypatch)
    rc = doctor.main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "gunrock" in out and "sm_121" in out
    assert "no OpenCL ICD found" in out  # the spla gap is explained
    assert "will bench:" in out


def test_main_strict_exits_one_when_nothing_runnable(monkeypatch, capsys):
    # A bare CPU box with no cmake/cc/nvcc/hipcc and no OpenCL: nothing runnable.
    monkeypatch.setattr(doctor.collect, "detect_cpu", lambda: "some cpu")
    monkeypatch.setattr(doctor.collect, "detect_os", lambda: "Linux")
    monkeypatch.setattr(doctor.collect, "detect_ram_gib", lambda *a, **k: 8)
    monkeypatch.setattr(doctor.collect, "load_hosts_doc", lambda: {"hosts": []})
    monkeypatch.setattr(doctor.collect, "detect_opencl_clinfo", lambda: [])
    monkeypatch.setattr(doctor, "_nvidia_gpus", lambda: [])
    monkeypatch.setattr(doctor, "_amd_gpus", lambda: [])
    monkeypatch.setattr(
        doctor,
        "_opencl_info",
        lambda: {"source": "none", "available": False, "devices": [], "note": "none"},
    )
    monkeypatch.setattr(doctor.build_gunrock, "_nvcc_version", lambda: None)
    monkeypatch.setattr(doctor.build_gunrock, "detect_cuda_arch", lambda: None)
    monkeypatch.setattr(doctor.build_gunrock, "detect_hip_arch", lambda: None)
    monkeypatch.setattr(doctor, "_which", lambda n: None)
    monkeypatch.setattr(doctor, "_spla_built", lambda root: False)
    monkeypatch.setattr(doctor, "_gunrock_built", lambda root, b: False)
    monkeypatch.setattr(doctor, "_lagraph_built", lambda root: False)

    assert doctor.main(["--strict"]) == 1
    assert "no runnable" in capsys.readouterr().err
    # Without --strict the same report is a success (it is a diagnostic, not a gate).
    assert doctor.main([]) == 0


def test_main_json_emits_valid_report(monkeypatch, capsys):
    _spark(monkeypatch)
    assert doctor.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["plan"]["will_bench"]
    assert "devices" in report and "prereqs" in report


# --- _format_detail / clinfo raw-output rendering ----------------------------


def test_format_detail_indents_and_counts():
    raw = "line one\n\nline three\n"
    block = doctor._format_detail(raw)
    assert block[0].endswith("3 line(s), stderr merged):")
    assert "      line one" in block
    assert "      line three" in block


def test_format_detail_truncates_when_capped():
    raw = "\n".join(f"line {i}" for i in range(10))
    block = doctor._format_detail(raw, max_lines=4)
    assert any("more line(s) truncated" in ln for ln in block)
    # Only the first 4 content lines are shown.
    assert "      line 3" in block and "      line 4" not in block


def test_render_shows_clinfo_detail_when_no_platforms():
    # A report whose OpenCL ICD prereq carries a detail block must render it.
    report = {
        "host": {"os": "Linux", "cpu": "cpu", "ram_gib": 8, "registry": {"note": "n/a"}},
        "devices": [],
        "prereqs": [
            {
                "name": "OpenCL ICD",
                "ok": False,
                "note": "clinfo listed no platforms (exit 0; captured 401 line(s), 0 platform(s))",
                "detail": "pci id for fd 9: 10de:1d01, driver (null)\nError: clGetDeviceIDs failed\n",
            }
        ],
        "plan": {"will_bench": [], "unavailable": [], "uncertain": []},
    }
    out = doctor.render(report)
    assert "clinfo -l output (2 line(s), stderr merged):" in out
    assert "pci id for fd 9: 10de:1d01, driver (null)" in out
    assert "Error: clGetDeviceIDs failed" in out
