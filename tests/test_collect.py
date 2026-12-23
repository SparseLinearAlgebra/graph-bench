"""Characterization tests for collect (device id / vendor / attrs derivation)."""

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


def test_vendor_of():
    assert collect.vendor_of("NVIDIA Tesla V100", "gpu") == "nvidia"
    assert collect.vendor_of("AMD Radeon RX 6750 XT", "gpu") == "amd"
    assert collect.vendor_of("RADV (AMD GPU)", "gpu") == "amd"
    assert collect.vendor_of("Intel(R) Iris(R) Xe Graphics", "gpu") == "intel"
    assert collect.vendor_of("PowerVR Rogue B-Series", "gpu") == "img"
    assert collect.vendor_of("Mystery Accelerator 9000", "gpu") == "unknown"


def test_device_attrs_cpu_is_empty():
    assert collect.device_attrs("Intel Core i5", "cpu") == {}


def test_device_attrs_integrated():
    assert collect.device_attrs("Intel(R) Iris(R) Xe Graphics", "gpu") == {
        "form_factor": "integrated"
    }
    assert collect.device_attrs("AMD Radeon 680M", "gpu") == {"form_factor": "integrated"}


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
