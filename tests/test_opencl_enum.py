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
