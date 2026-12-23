"""Unit tests for hostmatch (live fingerprint matching + host slug derivation)."""

from graphbench import hostmatch

# Registry-shaped host entries (subset of the real hosts.json fields).
HOST_I7_RX = {
    "id": "i7-rx6750xt",
    "cpu": "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz",
    "devices": [
        {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
        {
            "id": "rx6750xt",
            "vendor": "amd",
            "type": "gpu",
            "name": "AMD Radeon RX 6750 XT (gfx1031)",
        },
        {"id": "pocl-cpu", "vendor": "intel", "type": "cpu", "name": "PoCL (host CPU)"},
    ],
}
HOST_RYZEN_V100 = {
    "id": "ryzen-v100",
    "cpu": "AMD Ryzen 7 PRO 5755G with Radeon Graphics",
    "devices": [
        {"id": "host-cpu", "vendor": "amd", "type": "cpu", "name": "Host CPU (native)"},
        {"id": "vega8", "vendor": "amd", "type": "gpu", "name": "AMD Radeon gfx90c (iGPU)"},
        {"id": "v100", "vendor": "nvidia", "type": "gpu", "name": "NVIDIA Tesla V100-SXM2-32GB"},
        {"id": "pocl-cpu", "vendor": "amd", "type": "cpu", "name": "PoCL (host CPU)"},
    ],
}
HOST_CPU_ONLY = {
    "id": "cpu-only-box",
    "cpu": "Spacemit(R) X60",
    "devices": [
        {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
    ],
}

I7_4790 = "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz"
RX6750XT = "AMD Radeon RX 6750 XT"


def test_cpu_model_key_intel():
    assert hostmatch._cpu_model_key(I7_4790) == "i7-4790"
    assert hostmatch._cpu_model_key("13th Gen Intel(R) Core(TM) i5-1340P") == "i5-1340p"


def test_cpu_model_key_ryzen():
    assert hostmatch._cpu_model_key("AMD Ryzen 7 PRO 5755G with Radeon Graphics") == "ryzen-7-pro-5755g"


def test_cpu_model_key_fallback_full_string():
    assert hostmatch._cpu_model_key("Spacemit(R) X60") == "spacemit x60"


def test_cpu_matches_same_model_different_clock():
    assert hostmatch.cpu_matches(I7_4790, "Intel(R) Core(TM) i7-4790 CPU @ 3.20GHz")


def test_cpu_matches_trademark_markers_absent():
    assert hostmatch.cpu_matches("Intel Core i7-4790", I7_4790)


def test_cpu_mismatch_different_model():
    assert not hostmatch.cpu_matches(I7_4790, "13th Gen Intel(R) Core(TM) i5-1340P")
    assert not hostmatch.cpu_matches(I7_4790, "AMD Ryzen 7 PRO 5755G with Radeon Graphics")


def test_gpu_set_matches_exact():
    assert hostmatch.gpu_set_matches([RX6750XT], HOST_I7_RX["devices"])


def test_gpu_set_matches_name_variant():
    # Registry name carries the (gfx1031) suffix; detection does not.
    assert hostmatch.gpu_set_matches(["AMD Radeon RX 6750 XT"], HOST_I7_RX["devices"])


def test_gpu_set_mismatch_subset():
    # The smoke runner has BOTH a GT 1030 and the RX 6750 XT: a strict subset
    # of i7-rx6750xt's GPUs must NOT match (it is a different machine).
    assert not hostmatch.gpu_set_matches(["NVIDIA GeForce GT 1030", RX6750XT], HOST_I7_RX["devices"])


def test_gpu_set_mismatch_superset():
    assert not hostmatch.gpu_set_matches([RX6750XT, "NVIDIA GeForce GT 1030"], HOST_I7_RX["devices"])


def test_gpu_set_matches_multiple_gpus_order_insensitive():
    devices = HOST_RYZEN_V100["devices"]
    assert hostmatch.gpu_set_matches(
        ["NVIDIA Tesla V100-SXM2-32GB", "AMD Radeon gfx90c (iGPU)"], devices
    )
    assert hostmatch.gpu_set_matches(
        ["AMD Radeon gfx90c (iGPU)", "NVIDIA Tesla V100-SXM2-32GB"], devices
    )


def test_gpu_set_cpu_only_host():
    assert hostmatch.gpu_set_matches([], HOST_CPU_ONLY["devices"])
    assert not hostmatch.gpu_set_matches([RX6750XT], HOST_CPU_ONLY["devices"])


def test_match_hosts_unique():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100, HOST_CPU_ONLY]
    matches = hostmatch.match_hosts(hosts, I7_4790, [RX6750XT])
    assert [h["id"] for h in matches] == ["i7-rx6750xt"]


def test_match_hosts_none():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100]
    # Same CPU family, different GPU set -> no match.
    matches = hostmatch.match_hosts(hosts, I7_4790, ["NVIDIA GeForce GT 1030", RX6750XT])
    assert matches == []


def test_match_hosts_ambiguous():
    twin = dict(HOST_I7_RX, id="i7-rx6750xt-b")
    hosts = [HOST_I7_RX, twin]
    matches = hostmatch.match_hosts(hosts, I7_4790, [RX6750XT])
    assert sorted(h["id"] for h in matches) == ["i7-rx6750xt", "i7-rx6750xt-b"]


def test_resolve_host_explicit_wins():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100]
    host = hostmatch.resolve_host(hosts, explicit="ryzen-v100", cpu=I7_4790, gpu_names=[RX6750XT])
    assert host["id"] == "ryzen-v100"


def test_resolve_host_explicit_unknown_raises():
    hosts = [HOST_I7_RX]
    try:
        hostmatch.resolve_host(hosts, explicit="nope", cpu=I7_4790, gpu_names=[RX6750XT])
        assert False, "expected HostResolutionError"
    except hostmatch.HostResolutionError as e:
        assert "nope" in str(e)
        assert "i7-rx6750xt" in str(e)  # available ids listed


def test_resolve_host_fingerprint_unique():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100]
    host = hostmatch.resolve_host(hosts, cpu=I7_4790, gpu_names=[RX6750XT])
    assert host["id"] == "i7-rx6750xt"


def test_resolve_host_fingerprint_none_lists_available():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100]
    try:
        hostmatch.resolve_host(hosts, cpu="ARM Cortex-A78", gpu_names=[])
        assert False, "expected HostResolutionError"
    except hostmatch.HostResolutionError as e:
        msg = str(e)
        assert "i7-rx6750xt" in msg and "ryzen-v100" in msg
        assert "register" in msg


def test_resolve_host_fingerprint_ambiguous():
    twin = dict(HOST_I7_RX, id="i7-rx6750xt-b")
    hosts = [HOST_I7_RX, twin]
    try:
        hostmatch.resolve_host(hosts, cpu=I7_4790, gpu_names=[RX6750XT])
        assert False, "expected HostResolutionError"
    except hostmatch.HostResolutionError as e:
        assert "i7-rx6750xt" in str(e) and "i7-rx6750xt-b" in str(e)


def test_derive_host_slug_cpu_plus_gpus_sorted():
    assert (
        hostmatch.derive_host_slug(I7_4790, ["rx6750xt", "gt1030"])
        == "i7-4790-gt1030-rx6750xt"
    )


def test_derive_host_slug_single_gpu():
    assert hostmatch.derive_host_slug(I7_4790, ["rx6750xt"]) == "i7-4790-rx6750xt"


def test_derive_host_slug_no_gpus():
    assert hostmatch.derive_host_slug(I7_4790, []) == "i7-4790"
    assert hostmatch.derive_host_slug("Spacemit(R) X60", []) == "spacemit-x60"
