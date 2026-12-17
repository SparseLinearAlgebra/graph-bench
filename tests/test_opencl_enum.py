"""Characterization tests for opencl_enum (_parse_env, verify_device)."""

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


def test_parse_env_valid():
    line = (
        "env: OpenCL Acc NVIDIA CUDA device: Tesla V100 SXM2 32GB "
        "vendor:nvidia mcu:32 wave:32 mwgs:256"
    )
    assert opencl_enum._parse_env(line) == ("NVIDIA CUDA", "Tesla V100 SXM2 32GB", "nvidia")


def test_parse_env_none_and_env_none():
    assert opencl_enum._parse_env(None) is None
    assert opencl_enum._parse_env("env: none") is None


def test_parse_env_malformed():
    missing_fields = "env: OpenCL Acc NVIDIA CUDA device: Tesla V100 vendor:nvidia"
    assert opencl_enum._parse_env(missing_fields) is None
    assert opencl_enum._parse_env("garbage line") is None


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
