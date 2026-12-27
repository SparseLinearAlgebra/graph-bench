"""Characterization tests for collect (device id / vendor / attrs derivation)."""

import json
import os

import pytest

from graphbench import collect


def test_slug():
    assert collect.slug("NVIDIA Tesla V100") == "nvidia-tesla-v100"
    assert collect.slug("  --Weird__Name--  ") == "weird-name"
    assert collect.slug("???") == "device"


def test_derive_id_alias_table():
    assert collect.derive_id("AMD Radeon Graphics (gfx90c)") == "vega8"
    assert collect.derive_id("NVIDIA Tesla V100-SXM2-32GB") == "v100"
    assert collect.derive_id("Intel(R) Iris(R) Xe Graphics") == "irisxe"
    assert collect.derive_id("AMD Radeon RX 6750 XT") == "rx6750xt"
    assert collect.derive_id("PowerVR Rogue B-Series-GE8") == "powervr"
    assert collect.derive_id("NVIDIA GeForce GT 1030") == "gt1030"


def test_derive_id_pocl_cpu():
    name = "Intel(R) Core(TM) i5-8259U CPU @ 2.30GHz"
    assert collect.derive_id(name, is_pocl_cpu=True) == "pocl-cpu"


def test_derive_id_slug_fallback():
    assert collect.derive_id("Some Unknown GPU 9000") == "some-unknown-gpu-9000"


def test_derive_id_alias_tightened():
    # The old bare-substring patterns collided across different products:
    # 'iris' matched both Iris Xe and Iris Plus, 'v100' matched V100S. Two
    # different machines would then get the same device id.
    assert collect.derive_id("Intel Iris Plus Graphics") == "intel-iris-plus-graphics"
    assert collect.derive_id("NVIDIA V100S") == "nvidia-v100s"
    # The curated registry names still derive the curated ids.
    assert collect.derive_id("Intel(R) Iris(R) Xe Graphics") == "irisxe"
    assert collect.derive_id("NVIDIA Tesla V100-SXM2-32GB") == "v100"
    assert collect.derive_id("NVIDIA Tesla V100") == "v100"


def test_vendor_of():
    assert collect.vendor_of("NVIDIA Tesla V100", "gpu") == "nvidia"
    assert collect.vendor_of("AMD Radeon RX 6750 XT", "gpu") == "amd"
    assert collect.vendor_of("RADV (AMD GPU)", "gpu") == "amd"
    assert collect.vendor_of("Intel(R) Iris(R) Xe Graphics", "gpu") == "intel"
    assert collect.vendor_of("PowerVR Rogue B-Series", "gpu") == "img"
    assert collect.vendor_of("Mystery Accelerator 9000", "gpu") == "unknown"


def test_vendor_of_product_names_without_brand():
    # clinfo reports product names with no brand word; these must still
    # resolve, or doctor dedupes/evaluates the GPU twice (zhigul V100).
    assert collect.vendor_of("Tesla V100-SXM2-32GB", "gpu") == "nvidia"
    assert collect.vendor_of("GeForce RTX 4090", "gpu") == "nvidia"
    assert collect.vendor_of("Quadro RTX 8000", "gpu") == "nvidia"
    assert collect.vendor_of("gfx90c:xnack+", "gpu") == "amd"
    assert collect.vendor_of("gfx1031", "gpu") == "amd"


def test_device_attrs_cpu_is_empty():
    assert collect.device_attrs("Intel Core i5", "cpu") == {}


def test_device_attrs_integrated():
    assert collect.device_attrs("Intel(R) Iris(R) Xe Graphics", "gpu") == {
        "form_factor": "integrated"
    }
    assert collect.device_attrs("AMD Radeon 680M", "gpu") == {"form_factor": "integrated"}


def test_device_attrs_soc_markers():
    # SoC / embedded: the GPU is part of a system-on-chip.
    assert collect.device_attrs("NVIDIA GB10", "gpu") == {"form_factor": "integrated"}
    assert collect.device_attrs("NVIDIA DGX Spark", "gpu") == {"form_factor": "integrated"}
    assert collect.device_attrs("NVIDIA Jetson AGX Orin", "gpu") == {"form_factor": "integrated"}
    assert collect.device_attrs("NVIDIA Tegra X1", "gpu") == {"form_factor": "integrated"}


def test_device_attrs_discrete():
    assert collect.device_attrs("AMD Radeon RX 6750 XT", "gpu") == {
        "form_factor": "discrete",
        "mobile": False,
    }
    assert collect.device_attrs("NVIDIA GeForce RTX 4070 Laptop GPU", "gpu") == {
        "form_factor": "discrete",
        "mobile": True,
    }


def test_device_attrs_unrecognized():
    assert collect.device_attrs("NVIDIA A100", "gpu") == {}


def test_names_match():
    assert collect._names_match("NVIDIA Tesla V100", "Tesla V100-SXM2-32GB")
    assert collect._names_match("Intel(R) Iris(R) Xe Graphics", "Intel Iris Xe")
    assert not collect._names_match("Intel Core i5", "NVIDIA Tesla V100")


# --- GPU spec table (metafiles/gpu_specs.json) ---------------------------------


def _write_spec_table(tmp_path, table):
    path = tmp_path / "gpu_specs.json"
    path.write_text(json.dumps(table))
    return path


def test_shipped_gpu_specs_table_loads():
    # The committed table must be valid and carry the DGX Spark entry.
    assert collect.load_gpu_specs()["gb10"] == {
        "cores": 6144,
        "memory_gb": 128,
        "form_factor": "integrated",
        "note": "NVIDIA DGX Spark (Grace-Blackwell SoC, unified memory)",
    }
    assert collect.gpu_spec_attrs("NVIDIA GB10", "gpu") == {
        "cores": 6144,
        "memory_gb": 128,
        "form_factor": "integrated",
    }


def test_gpu_spec_attrs_fills_known_gpu(tmp_path):
    table = _write_spec_table(
        tmp_path,
        {
            "gb10": {
                "cores": 6144,
                "memory_gb": 128,
                "form_factor": "integrated",
                "note": "free-form notes are not copied into device entries",
            }
        },
    )
    assert collect.gpu_spec_attrs("NVIDIA GB10", "gpu", path=table) == {
        "cores": 6144,
        "memory_gb": 128,
        "form_factor": "integrated",
    }


def test_gpu_spec_attrs_case_insensitive_substring(tmp_path):
    table = _write_spec_table(
        tmp_path, {"6750 xt": {"cores": 2560, "memory_gb": 12, "form_factor": "discrete"}}
    )
    assert collect.gpu_spec_attrs("AMD Radeon RX 6750 XT (gfx1031)", "gpu", path=table) == {
        "cores": 2560,
        "memory_gb": 12,
        "form_factor": "discrete",
    }


def test_gpu_spec_attrs_unknown_name_and_cpu(tmp_path):
    table = _write_spec_table(tmp_path, {"gb10": {"cores": 6144}})
    assert collect.gpu_spec_attrs("Mystery GPU 9000", "gpu", path=table) == {}
    assert collect.gpu_spec_attrs("Intel Core i5", "cpu", path=table) == {}


def test_gpu_spec_attrs_missing_or_malformed_table(tmp_path):
    # A broken table degrades to "no specs", never a crash.
    assert collect.gpu_spec_attrs("NVIDIA GB10", "gpu", path=tmp_path / "nope.json") == {}
    bad = tmp_path / "gpu_specs.json"
    bad.write_text("{not json")
    assert collect.gpu_spec_attrs("NVIDIA GB10", "gpu", path=bad) == {}
    not_object = tmp_path / "gpu_specs2.json"
    not_object.write_text("[1, 2, 3]")
    assert collect.gpu_spec_attrs("NVIDIA GB10", "gpu", path=not_object) == {}


def test_detect_opencl_fills_spec_table_fields(tmp_path, monkeypatch):
    from graphbench import opencl_enum

    table = _write_spec_table(
        tmp_path, {"gb10": {"cores": 6144, "memory_gb": 128, "form_factor": "integrated"}}
    )
    monkeypatch.setattr(collect, "GPU_SPECS_FILE", table)
    monkeypatch.setattr(collect, "detect_opencl_clinfo", lambda: [])
    monkeypatch.setattr(
        opencl_enum,
        "enumerate",
        lambda root: [
            {
                "platform": 0,
                "name": "NVIDIA CUDA",
                "devices": [{"device": 0, "name": "NVIDIA GB10", "vendor": "nvidia"}],
            }
        ],
    )
    devices = collect.detect_opencl()
    assert devices[0]["id"] == "nvidia-gb10"  # slug fallback (no alias entry)
    assert devices[0]["cores"] == 6144
    assert devices[0]["memory_gb"] == 128
    assert devices[0]["form_factor"] == "integrated"


def test_detect_opencl_spec_table_beats_name_markers(tmp_path, monkeypatch):
    from graphbench import opencl_enum

    # 'gtx' is a discrete marker; the curated table says integrated.
    table = _write_spec_table(tmp_path, {"foo gtx": {"form_factor": "integrated"}})
    monkeypatch.setattr(collect, "GPU_SPECS_FILE", table)
    monkeypatch.setattr(collect, "detect_opencl_clinfo", lambda: [])
    monkeypatch.setattr(
        opencl_enum,
        "enumerate",
        lambda root: [
            {
                "platform": 0,
                "name": "Foo",
                "devices": [{"device": 0, "name": "Foo GTX 9000", "vendor": "nvidia"}],
            }
        ],
    )
    devices = collect.detect_opencl()
    assert devices[0]["form_factor"] == "integrated"


def test_build_entry_fills_spec_fields_when_missing(monkeypatch):
    monkeypatch.setattr(collect, "detect_os", lambda: "Ubuntu 24.04")
    monkeypatch.setattr(collect, "detect_cpu", lambda: "test-cpu")
    monkeypatch.setattr(collect, "detect_tool_version", lambda tool: None)
    detected = [
        {
            "id": "nvidia-gb10",
            "vendor": "nvidia",
            "type": "gpu",
            "name": "NVIDIA GB10",
            "cores": 6144,
            "memory_gb": 128,
            "form_factor": "integrated",
        }
    ]
    existing = {
        "id": "dgx-spark",
        "os": "Ubuntu 24.04",
        "cpu": "test-cpu",
        "devices": [
            {"id": "nvidia-gb10", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA GB10"}
        ],
    }
    entry = collect.build_entry("dgx-spark", {}, existing=existing, detected=detected)
    dev = entry["devices"][0]
    assert dev["cores"] == 6144
    assert dev["memory_gb"] == 128
    assert dev["form_factor"] == "integrated"


def test_build_entry_curated_values_win_over_detection(monkeypatch):
    monkeypatch.setattr(collect, "detect_os", lambda: "Ubuntu 24.04")
    monkeypatch.setattr(collect, "detect_cpu", lambda: "test-cpu")
    monkeypatch.setattr(collect, "detect_tool_version", lambda tool: None)
    detected = [
        {
            "id": "gt1030",
            "vendor": "nvidia",
            "type": "gpu",
            "name": "NVIDIA GeForce GT 1030",
            "cores": 384,
            "memory_gb": 2,
            "form_factor": "discrete",
        }
    ]
    existing = {
        "id": "i7-gt1030",
        "os": "Ubuntu 24.04",
        "cpu": "test-cpu",
        "devices": [
            {
                "id": "gt1030",
                "vendor": "nvidia",
                "type": "gpu",
                "name": "NVIDIA GeForce GT 1030",
                "cores": 999,  # curated value must survive the merge
            }
        ],
    }
    entry = collect.build_entry("i7-gt1030", {}, existing=existing, detected=detected)
    dev = entry["devices"][0]
    assert dev["cores"] == 999  # curated wins
    assert dev["memory_gb"] == 2  # missing curated field is still filled
    assert dev["form_factor"] == "discrete"


# --- ARM CPU detection ----------------------------------------------------------


def test_arm_cpu_name_with_hardware_line(monkeypatch):
    monkeypatch.setattr(collect.platform, "machine", lambda: "aarch64")
    lines = (
        "processor\t: 0\n"
        "BogoMIPS\t: 48.00\n"
        "CPU implementer\t: 0x41\n"
        "CPU architecture: 8\n"
        "CPU variant\t: 0x0\n"
        "CPU part\t: 0xd09\n"
        "CPU revision\t: 0\n"
        "Hardware\t: nvidia\n"
    ).splitlines()
    assert collect._arm_cpu_name(lines) == (
        "aarch64 (Hardware: nvidia, implementer 0x41, part 0xd09)"
    )


def test_arm_cpu_name_without_hardware_line(monkeypatch):
    monkeypatch.setattr(collect.platform, "machine", lambda: "aarch64")
    lines = ["CPU implementer\t: 0x41", "CPU part\t: 0xd82"]
    assert collect._arm_cpu_name(lines) == "aarch64 (implementer 0x41, part 0xd82)"


def test_arm_cpu_name_no_usable_fields():
    assert collect._arm_cpu_name([]) is None
    # x86 cpuinfo has 'model' (a number) but none of the ARM fields: no name.
    x86 = (
        "processor\t: 0\n"
        "vendor_id\t: GenuineIntel\n"
        "model name\t: Intel(R) CPU\n"
        "cpu family\t: 6\n"
        "model\t: 158\n"
        "stepping\t: 13\n"
    ).splitlines()
    assert collect._arm_cpu_name(x86) is None


def test_cpuinfo_lines_missing_file():
    assert collect._cpuinfo_lines("/nonexistent/cpuinfo") == []


def test_detect_cpu_arm_fallback(tmp_path, monkeypatch):
    # No lscpu model name, no cpuinfo 'model name': the ARM fields yield a
    # descriptive, stable string instead of 'unknown'.
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("CPU implementer\t: 0x41\nCPU part\t: 0xd82\n")
    monkeypatch.setattr(collect, "run_cmd", lambda cmd: None)
    monkeypatch.setattr(
        collect, "_cpuinfo_lines", lambda path="/proc/cpuinfo": cpuinfo.read_text().splitlines()
    )
    monkeypatch.setattr(collect.platform, "machine", lambda: "aarch64")
    assert collect.detect_cpu() == "aarch64 (implementer 0x41, part 0xd82)"


def test_detect_cpu_last_resort_processor(monkeypatch):
    monkeypatch.setattr(collect, "run_cmd", lambda cmd: None)
    monkeypatch.setattr(collect, "_cpuinfo_lines", lambda path="/proc/cpuinfo": [])
    monkeypatch.setattr(collect.platform, "processor", lambda: "riscv64")
    assert collect.detect_cpu() == "riscv64"


def test_detect_cpu_x86_path_unchanged(monkeypatch):
    lscpu_out = "Architecture: x86_64\nModel name: Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz\n"
    monkeypatch.setattr(collect, "run_cmd", lambda cmd: lscpu_out if cmd == ["lscpu"] else None)
    assert collect.detect_cpu() == "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"


# --- Darwin (Apple Silicon) CPU detection --------------------------------------


def test_detect_cpu_darwin_brand_string(monkeypatch):
    # macOS has no lscpu//proc/cpuinfo: sysctl's brand string identifies the
    # chip (platform.processor() is just 'arm' on Apple Silicon, which would
    # coarsen every M-series Mac to the same fingerprint).
    monkeypatch.setattr(collect.platform, "system", lambda: "Darwin")

    def fake_run_cmd(cmd, **kw):
        if cmd == ["sysctl", "-n", "machdep.cpu.brand_string"]:
            return "Apple M1 Pro\n"
        return None

    monkeypatch.setattr(collect, "run_cmd", fake_run_cmd)
    assert collect.detect_cpu() == "Apple M1 Pro"


def test_detect_cpu_darwin_hw_model_fallback(monkeypatch):
    monkeypatch.setattr(collect.platform, "system", lambda: "Darwin")

    def fake_run_cmd(cmd, **kw):
        if cmd == ["sysctl", "-n", "hw.model"]:
            return "MacBookPro18,3\n"
        return None

    monkeypatch.setattr(collect, "run_cmd", fake_run_cmd)
    assert collect.detect_cpu() == "MacBookPro18,3"


def test_detect_cpu_last_resort_machine_when_processor_empty(monkeypatch):
    # Empty/'unknown' processor: widen with the machine/ISA string.
    monkeypatch.setattr(collect, "run_cmd", lambda cmd: None)
    monkeypatch.setattr(collect, "_cpuinfo_lines", lambda path="/proc/cpuinfo": [])
    monkeypatch.setattr(collect.platform, "processor", lambda: "")
    monkeypatch.setattr(collect.platform, "machine", lambda: "riscv64")
    assert collect.detect_cpu() == "riscv64"


# --- Atomic registry writes ----------------------------------------------------


def test_write_atomic_writes_exact_content(tmp_path):
    target = tmp_path / "hosts.json"
    collect.write_atomic(target, '{"hosts": []}\n')
    assert target.read_text() == '{"hosts": []}\n'
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_atomic_removes_temp_on_failure(tmp_path, monkeypatch):
    target = tmp_path / "out.jsonl"

    def _boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        collect.write_atomic(target, "data")
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_write_atomic_failure_leaves_existing_target_unchanged(tmp_path, monkeypatch):
    target = tmp_path / "hosts.json"
    target.write_text("original\n")

    def _boom(*a, **k):
        raise OSError("simulated crash")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError):
        collect.write_atomic(target, "replacement\n")
    assert target.read_text() == "original\n"
    assert list(tmp_path.glob("*.tmp")) == []


def _stub_survey(monkeypatch):
    """Stub the hardware survey so collect.main is deterministic."""
    monkeypatch.setattr(collect, "detect_cpu", lambda: "Test CPU")
    monkeypatch.setattr(collect, "detect_os", lambda: "TestOS")
    monkeypatch.setattr(collect, "detect_opencl", lambda: [])
    monkeypatch.setattr(collect, "detect_tool_version", lambda tool: None)


def test_collect_merge_writes_registry_atomically(tmp_path, monkeypatch):
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": []}, indent=2) + "\n")
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    _stub_survey(monkeypatch)
    collect.main(["--merge", "--host=testhost"])
    doc = json.loads(hosts_file.read_text())
    assert [h["id"] for h in doc["hosts"]] == ["testhost"]
    assert list(tmp_path.glob("*.tmp")) == []


def test_collect_merge_crash_mid_write_leaves_registry_untouched(tmp_path, monkeypatch):
    # A crash at the os.replace step must leave the registry untouched: a
    # plain write_text would have torn it, so this proves the merge write
    # path goes through write_atomic.
    hosts_file = tmp_path / "hosts.json"
    hosts_file.write_text(json.dumps({"hosts": []}, indent=2) + "\n")
    monkeypatch.setattr(collect, "HOSTS_FILE", hosts_file)
    _stub_survey(monkeypatch)

    def _boom(*a, **k):
        raise OSError("simulated crash")

    monkeypatch.setattr(os, "replace", _boom)
    before = hosts_file.read_text()
    with pytest.raises(OSError):
        collect.main(["--merge", "--host=testhost"])
    assert hosts_file.read_text() == before
    assert list(tmp_path.glob("*.tmp")) == []
