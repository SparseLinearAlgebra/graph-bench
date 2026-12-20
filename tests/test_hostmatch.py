"""Unit tests for hostmatch (live fingerprint matching + host slug derivation)."""

import json
from pathlib import Path

import pytest

from graphbench import hostmatch

REPO_ROOT = Path(__file__).resolve().parent.parent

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
HOST_RX580 = {
    "id": "i7-rx580",
    "cpu": "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz",
    "devices": [
        {"id": "host-cpu", "vendor": "unknown", "type": "cpu", "name": "Host CPU (native)"},
        {"id": "rx580", "vendor": "amd", "type": "gpu", "name": "AMD Radeon RX 580"},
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
    assert (
        hostmatch._cpu_model_key("AMD Ryzen 7 PRO 5755G with Radeon Graphics")
        == "ryzen-7-pro-5755g"
    )


def test_cpu_model_key_fallback_full_string():
    assert hostmatch._cpu_model_key("Spacemit(R) X60") == "spacemit x60"


def test_cpu_model_key_ryzen_ai_variants_differ():
    # Modern AMD names put the model AFTER a qualifier word; the old regex
    # degraded them all to bare 'ryzen' (two different machines -> identical
    # fingerprint -> results silently attributed to the wrong box).
    k1 = hostmatch._cpu_model_key("AMD Ryzen AI 9 HX 370")
    k2 = hostmatch._cpu_model_key("AMD Ryzen AI 7 350")
    assert k1 != k2
    assert k1 != "ryzen" and k2 != "ryzen"


def test_cpu_model_key_threadripper_not_bare_ryzen():
    assert hostmatch._cpu_model_key("AMD Ryzen Threadripper 3960X") != "ryzen"


def test_cpu_model_key_ryzen_existing_keys_unchanged():
    # Names the old regex already handled must keep their keys.
    assert (
        hostmatch._cpu_model_key("AMD Ryzen 7 PRO 5755G with Radeon Graphics")
        == "ryzen-7-pro-5755g"
    )
    assert hostmatch._cpu_model_key("AMD Ryzen 5 5600G") == "ryzen-5-5600g"
    assert hostmatch._cpu_model_key("AMD Ryzen 9 7950X") == "ryzen-9-7950x"


def test_cpu_model_key_fallback_spacing_insensitive():
    # Superficial lscpu wording differences (extra spaces) must not change
    # the key of the SAME machine (a miss here auto-registers a duplicate
    # entry for a machine that is already in the registry).
    a = hostmatch._cpu_model_key("Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz")
    b = hostmatch._cpu_model_key("Intel(R) Xeon(R)        CPU E5-2680 v4 @ 2.40GHz")
    assert a == b == "intel xeon e5-2680 v4"


def test_cpu_model_key_fallback_collapses_repeated_vendor():
    a = hostmatch._cpu_model_key("Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz")
    b = hostmatch._cpu_model_key("Intel Intel Xeon E5-2680 v4")
    assert a == b


def test_cpu_matches_same_model_different_clock():
    assert hostmatch.cpu_matches(I7_4790, "Intel(R) Core(TM) i7-4790 CPU @ 3.20GHz")


def test_cpu_matches_trademark_markers_absent():
    assert hostmatch.cpu_matches("Intel Core i7-4790", I7_4790)


def test_cpu_mismatch_different_model():
    assert not hostmatch.cpu_matches(I7_4790, "13th Gen Intel(R) Core(TM) i5-1340P")
    assert not hostmatch.cpu_matches(I7_4790, "AMD Ryzen 7 PRO 5755G with Radeon Graphics")


def test_cpu_key_degenerate():
    assert hostmatch.cpu_key_degenerate("unknown")
    assert hostmatch.cpu_key_degenerate("")
    assert not hostmatch.cpu_key_degenerate(I7_4790)
    assert not hostmatch.cpu_key_degenerate("AMD Ryzen AI 9 HX 370")


def test_gpu_set_matches_exact():
    assert hostmatch.gpu_set_matches([RX6750XT], HOST_I7_RX["devices"])


def test_gpu_set_matches_name_variant():
    # Registry name carries the (gfx1031) suffix; detection does not.
    assert hostmatch.gpu_set_matches(["AMD Radeon RX 6750 XT"], HOST_I7_RX["devices"])


def test_gpu_set_mismatch_subset():
    # The smoke runner has BOTH a GT 1030 and the RX 6750 XT: a strict subset
    # of i7-rx6750xt's GPUs must NOT match (it is a different machine).
    assert not hostmatch.gpu_set_matches(
        ["NVIDIA GeForce GT 1030", RX6750XT], HOST_I7_RX["devices"]
    )


def test_gpu_set_mismatch_superset():
    assert not hostmatch.gpu_set_matches(
        [RX6750XT, "NVIDIA GeForce GT 1030"], HOST_I7_RX["devices"]
    )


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


def test_identity_match_rejects_different_models():
    # Brand tokens dominate the fuzzy match; the numeric model tokens must
    # still agree, or a live i7+RX6750XT machine would resolve to a registry
    # host that is i7+RX580 (results silently attributed to the wrong box).
    assert not hostmatch._identity_match("AMD Radeon RX 6750 XT", "AMD Radeon RX 580")
    assert not hostmatch._identity_match("NVIDIA GeForce GT 1030", "NVIDIA GeForce GTX 1050")
    # Different models with a single shared brand token: no match (the
    # fuzzy match alone already rejects these).
    assert not hostmatch._identity_match("Vega 8", "Vega 10")


def test_identity_match_rejects_different_skus():
    # Same model number, different SKU/memory: NOT the same card (the old
    # token-INTERSECTION accepted these: {100,16} & {100,32} = {100}).
    assert not hostmatch._identity_match(
        "NVIDIA Tesla V100-SXM2-16GB", "NVIDIA Tesla V100-PCIe-32GB"
    )
    # Same model number, product qualifier: NOT the same card.
    assert not hostmatch._identity_match("NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 4060 Ti")
    assert not hostmatch._identity_match("NVIDIA GeForce GTX 1050", "NVIDIA GeForce GTX 1050 Ti")


def test_identity_match_rejects_bare_brand_vs_numbered_model():
    # Exactly one side carries a model number: a bare brand name cannot
    # prove identity with a numbered model.
    assert not hostmatch._identity_match("AMD Radeon Graphics", "AMD Radeon RX 6750 XT")


def test_identity_match_accepts_same_model_variants():
    assert hostmatch._identity_match("AMD Radeon RX 6750 XT", "AMD Radeon RX 6750 XT (gfx1031)")
    assert hostmatch._identity_match("NVIDIA Tesla V100", "NVIDIA Tesla V100-SXM2-32GB")
    # Numeric tokens present and agreeing (2, 32): same model, different
    # marketing strings.
    assert hostmatch._identity_match("PowerVR B-Series BXE-2-32", "PowerVR BXE-2-32")
    # No numeric tokens on either side: significant token sets agree
    # ('graphics' is generic filler).
    assert hostmatch._identity_match("Intel UHD", "Intel UHD Graphics")


def test_identity_match_rejects_digitless_product_variants():
    # No numeric tokens on either side: the significant token sets must be
    # EQUAL, so a product qualifier is a different product (the fuzzy match
    # alone accepted these).
    assert not hostmatch._identity_match("Intel Iris Xe", "Intel Iris Xe Max")
    assert not hostmatch._identity_match("Intel Iris Xe Graphics", "Intel Iris Plus Graphics")
    # Identical names still match.
    assert hostmatch._identity_match("Intel Iris Xe Graphics", "Intel Iris Xe Graphics")


def test_gpu_set_mismatch_different_gpu_model():
    # Same card family, different model: NOT the same machine.
    assert not hostmatch.gpu_set_matches(["AMD Radeon RX 6750 XT"], HOST_RX580["devices"])


def test_match_hosts_unique():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100, HOST_CPU_ONLY]
    matches = hostmatch.match_hosts(hosts, I7_4790, [RX6750XT])
    assert [h["id"] for h in matches] == ["i7-rx6750xt"]


def test_match_hosts_none():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100]
    # Same CPU family, different GPU set -> no match.
    matches = hostmatch.match_hosts(hosts, I7_4790, ["NVIDIA GeForce GT 1030", RX6750XT])
    assert matches == []


def test_match_hosts_same_cpu_different_gpu_model_no_match():
    # Same CPU, different GPU model: must NOT resolve (wrong machine).
    assert hostmatch.match_hosts([HOST_RX580], I7_4790, [RX6750XT]) == []
    assert hostmatch.match_hosts([HOST_I7_RX], I7_4790, ["AMD Radeon RX 580"]) == []


def test_match_hosts_same_cpu_same_gpu_model_matches():
    assert [h["id"] for h in hostmatch.match_hosts([HOST_I7_RX], I7_4790, [RX6750XT])] == [
        "i7-rx6750xt"
    ]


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
    with pytest.raises(hostmatch.HostResolutionError) as exc:
        hostmatch.resolve_host(hosts, explicit="nope", cpu=I7_4790, gpu_names=[RX6750XT])
    msg = str(exc.value)
    assert "nope" in msg
    assert "i7-rx6750xt" in msg  # available ids listed


def test_resolve_host_fingerprint_unique():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100]
    host = hostmatch.resolve_host(hosts, cpu=I7_4790, gpu_names=[RX6750XT])
    assert host["id"] == "i7-rx6750xt"


def test_resolve_host_fingerprint_none_lists_available():
    hosts = [HOST_I7_RX, HOST_RYZEN_V100]
    with pytest.raises(hostmatch.HostResolutionError) as exc:
        hostmatch.resolve_host(hosts, cpu="ARM Cortex-A78", gpu_names=[])
    msg = str(exc.value)
    assert "i7-rx6750xt" in msg and "ryzen-v100" in msg
    assert "register" in msg


def test_resolve_host_fingerprint_ambiguous():
    twin = dict(HOST_I7_RX, id="i7-rx6750xt-b")
    hosts = [HOST_I7_RX, twin]
    with pytest.raises(hostmatch.HostResolutionError) as exc:
        hostmatch.resolve_host(hosts, cpu=I7_4790, gpu_names=[RX6750XT])
    msg = str(exc.value)
    assert "i7-rx6750xt" in msg and "i7-rx6750xt-b" in msg


def test_resolve_host_ambiguous_is_distinct_error_type():
    # Multiple matches must be distinguishable from zero matches: callers
    # (run/smoke) auto-register on zero matches but must hard-stop on
    # ambiguity (auto-registering would add a third duplicate entry).
    twin = dict(HOST_I7_RX, id="i7-rx6750xt-b")
    hosts = [HOST_I7_RX, twin]
    with pytest.raises(hostmatch.AmbiguousHostError):
        hostmatch.resolve_host(hosts, cpu=I7_4790, gpu_names=[RX6750XT])
    # Zero matches is NOT ambiguous.
    with pytest.raises(hostmatch.HostResolutionError) as exc:
        hostmatch.resolve_host(hosts, cpu="ARM Cortex-A78", gpu_names=[])
    assert not isinstance(exc.value, hostmatch.AmbiguousHostError)


def test_derive_host_slug_cpu_plus_gpus_sorted():
    assert hostmatch.derive_host_slug(I7_4790, ["rx6750xt", "gt1030"]) == "i7-4790-gt1030-rx6750xt"


def test_derive_host_slug_single_gpu():
    assert hostmatch.derive_host_slug(I7_4790, ["rx6750xt"]) == "i7-4790-rx6750xt"


def test_derive_host_slug_no_gpus():
    assert hostmatch.derive_host_slug(I7_4790, []) == "i7-4790"
    assert hostmatch.derive_host_slug("Spacemit(R) X60", []) == "spacemit-x60"


# --- committed registry: the self-hosted smoke runner -------------------------


def test_committed_registry_has_smoke_runner_entry():
    # The smoke runner has a curated entry: the smoke CI must resolve to it
    # (idempotent path), not auto-register a throwaway host on every run.
    doc = json.loads((REPO_ROOT / "results" / "hosts.json").read_text())
    runner = next((h for h in doc["hosts"] if h["id"] == "i7-4790-gt1030-rx6750xt"), None)
    assert runner is not None
    # The floor cells (metafiles/smoke_expectations.json) key off these ids.
    dev_ids = {d["id"] for d in runner["devices"]}
    assert {"gt1030", "rx6750xt", "pocl-cpu", "host-cpu"} <= dev_ids


def test_runner_fingerprint_resolves_uniquely_against_committed_registry():
    # The runner's live fingerprint (i7-4790 + GT 1030 + RX 6750 XT) must
    # match EXACTLY the runner entry - not i7-rx6750xt (one GPU fewer), not
    # any other host.
    doc = json.loads((REPO_ROOT / "results" / "hosts.json").read_text())
    matches = hostmatch.match_hosts(
        doc["hosts"],
        "Intel(R) Core(TM) i7-4790 CPU @ 3.60GHz",
        ["NVIDIA GeForce GT 1030", "AMD Radeon RX 6750 XT"],
    )
    assert [h["id"] for h in matches] == ["i7-4790-gt1030-rx6750xt"]
