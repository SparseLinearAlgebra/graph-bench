"""Live host fingerprinting and resolution against results/hosts.json.

Fixes the ``--host``-always-fails problem: the old default was
``socket.gethostname()``, which is never in the registry (the registry
deliberately drops local hostnames on merge, for publish safety). Instead,
the live machine is fingerprinted (CPU model + detected GPU device names)
and matched against the registry:

  * exactly one match  -> that host is used
  * zero matches       -> clear error listing the available host ids
  * multiple matches   -> clear error listing the candidates

The fingerprint uses GPU device names only (plus the CPU string): PoCL CPU
devices are derived from the host CPU and carry curated names in the
registry, so they would not match reliably.

Matching rules:
  * CPU: the extracted model key must be equal (``i7-4790``,
    ``i5-1340p``, ``ryzen-7-pro-5755g``, ...). Clock speeds and trademark
    markers are ignored. A CPU name that yields no model token (bare
    'ryzen', Xeon/EPYC, ...) keys to the normalized full string.
  * GPUs: the detected GPU name set must be in bijection with the host's
    GPU device names (identity-grade match: fuzzy name match PLUS agreeing
    numeric model tokens, so different models sharing brand tokens do not
    match). A strict subset or superset is a different machine and does
    NOT match.
"""

import re

from . import collect


class HostResolutionError(Exception):
    """Raised when the live machine cannot be resolved to exactly one host."""


class AmbiguousHostError(HostResolutionError):
    """The fingerprint matches MULTIPLE registry hosts.

    Distinct from the zero-match case: callers auto-register a brand-new
    machine on zero matches, but must hard-stop on ambiguity (auto-registering
    would silently add a third duplicate entry).
    """


def _cpu_fallback_key(s: str) -> str:
    """Normalized full-string key for a CPU without a recognizable model token.

    Conservative normalization so the SAME machine's lscpu wording varies
    less across distros (not so that different machines collide): drop the
    generic 'cpu' word, collapse repeated adjacent tokens ('Intel Intel'
    -> 'Intel'), trim.
    """
    out: list[str] = []
    for tok in s.split():
        if tok == "cpu":
            continue
        if out and out[-1] == tok:
            continue
        out.append(tok)
    return " ".join(out)


def _cpu_model_key(cpu: str) -> str:
    """Extract a comparable CPU model key from a raw CPU string.

    Intel: the ``iN-NNNN`` model token (``i7-4790``, ``i5-1340p``).
    AMD:   the ``ryzen [N] [PRO] [NNNNX]`` token (``ryzen-7-pro-5755g``).
    A bare ``ryzen`` with no model information (modern names put the model
    after a qualifier word: 'Ryzen AI 9 HX 370', 'Ryzen Threadripper
    3960X') falls through to the normalized full string, as does any other
    unrecognized CPU.
    """
    s = cpu.lower()
    s = re.sub(r"\((r|tm)\)", "", s)
    s = re.sub(r"\s*@\s*[\d.]+\s*ghz.*$", "", s)  # drop the clock suffix
    s = re.sub(r"\s+", " ", s).strip()
    m = re.search(r"\bi\d-\d+[a-z]*\b", s)
    if m:
        return m.group(0)
    m = re.search(r"\bryzen(?:\s+\d+)?(?:\s+pro)?(?:\s+\d+[a-z]*)?", s)
    if m and m.group(0) != "ryzen":
        return re.sub(r"\s+", "-", m.group(0))
    return _cpu_fallback_key(s)


def cpu_matches(a: str, b: str) -> bool:
    """True if two CPU strings denote the same CPU model."""
    return _cpu_model_key(a) == _cpu_model_key(b)


def cpu_key_degenerate(cpu: str) -> bool:
    """True when the CPU string yields no usable model key (empty or
    'unknown'): such a fingerprint cannot distinguish one machine from
    another, so auto-registration must refuse it."""
    key = _cpu_model_key(cpu)
    return not key or key == "unknown"


def _numeric_tokens(name: str) -> set:
    """Numeric model tokens in a GPU name ('RX 6750 XT' -> {'6750'})."""
    return set(re.findall(r"\d+", name.lower()))


# Product qualifiers: when the numeric model tokens AGREE, a name differing
# only by one of these is a different product ('RTX 4060' vs 'RTX 4060 Ti',
# 'GTX 1050' vs 'GTX 1050 Ti').
_QUALIFIER_TOKENS = frozenset({"ti", "max", "super", "ultra"})


def _significant_tokens(name: str) -> set:
    """Lowercase alphanumeric tokens of a GPU name, minus generic filler."""
    return set(re.findall(r"[a-z0-9]+", name.lower())) - {"graphics", "gpu"}


def _identity_match(a: str, b: str) -> bool:
    """Identity-grade GPU name match for fingerprint RESOLUTION.

    Stricter than collect._names_match (which is correctly tolerant for
    device-name MERGING in the registry, a different job): in addition to
    the fuzzy name match, the numeric model tokens must agree, so different
    models sharing brand tokens do not match ('RX 6750 XT' != 'RX 580',
    'GT 1030' != 'GTX 1050', 'V100-SXM2-16GB' != 'V100-PCIe-32GB').

    Numeric-token rules:
      * both sides numbered: the smaller set must be a SUBSET of the larger
        (conflicting model numbers reject; a proper subset is a same-model
        variant - 'RX 6750 XT' ~ 'RX 6750 XT (gfx1031)', 'V100' ~
        'V100-SXM2-32GB');
      * exactly one side numbered: reject (a bare brand name cannot prove
        identity with a numbered model - 'AMD Radeon Graphics' !=
        'AMD Radeon RX 6750 XT').

    When the numeric sets are EQUAL, a differing product qualifier
    ('RTX 4060' vs 'RTX 4060 Ti') is a different product; other token
    differences are marketing variants of the same chip ('PowerVR
    B-Series BXE-2-32' ~ 'PowerVR BXE-2-32').

    Names without numeric tokens on EITHER side: the significant token
    sets (generic filler 'graphics'/'gpu' aside) must be EQUAL, so a
    product qualifier is a different product ('Intel Iris Xe' !=
    'Intel Iris Xe Max') while 'Intel UHD' ~ 'Intel UHD Graphics'.
    """
    if not collect._names_match(a, b):
        return False
    ta, tb = _numeric_tokens(a), _numeric_tokens(b)
    if ta and tb:
        if not (ta <= tb or tb <= ta):
            return False
        if ta == tb and (_significant_tokens(a) ^ _significant_tokens(b)) & _QUALIFIER_TOKENS:
            return False
    elif ta or tb:
        return False
    else:
        if _significant_tokens(a) != _significant_tokens(b):
            return False
    return True


def _perfect_match(detected, host_names) -> bool:
    """Bijection check: every detected name matches exactly one host name
    (and vice versa), via _identity_match. Backtracking (sets are tiny)."""
    if len(detected) != len(host_names):
        return False
    n = len(host_names)

    def dfs(i: int, used: frozenset) -> bool:
        if i == n:
            return True
        for j in range(n):
            if j in used:
                continue
            if _identity_match(detected[i], host_names[j]):
                if dfs(i + 1, used | {j}):
                    return True
        return False

    return dfs(0, frozenset())


def gpu_set_matches(detected_names, host_devices) -> bool:
    """True if the detected GPU names are in bijection with the host's GPU
    device names (CPU devices, incl. host-cpu/PoCL, are ignored)."""
    host_gpus = [d.get("name", "") for d in host_devices if d.get("type") == "gpu"]
    return _perfect_match(list(detected_names), host_gpus)


def match_hosts(hosts, cpu, gpu_names) -> list:
    """Return the registry host entries matching the live (cpu, gpu) fingerprint."""
    out = []
    for h in hosts:
        if not cpu_matches(h.get("cpu", ""), cpu):
            continue
        if gpu_set_matches(gpu_names, h.get("devices", [])):
            out.append(h)
    return out


def live_fingerprint():
    """Detect this machine's (cpu, gpu device names) for matching.

    Reuses collect's detection: the spla binary probe when built (authoritative
    device names), clinfo as fallback.
    """
    cpu = collect.detect_cpu()
    devices = collect.detect_opencl()
    gpu_names = [d["name"] for d in devices if d.get("type") == "gpu"]
    return cpu, gpu_names


def resolve_host(hosts, explicit=None, cpu=None, gpu_names=None):
    """Resolve the registry host entry for this machine.

    With ``explicit`` (a --host value): match by id (then the legacy
    ``hostname`` field), else raise. Without it: live fingerprint matching;
    exactly one match is required. Raises HostResolutionError with a message
    listing the available host ids otherwise.
    """
    available = [h.get("id", "?") for h in hosts]
    if explicit is not None:
        host = next((h for h in hosts if h.get("id") == explicit), None)
        if host is None:
            host = next((h for h in hosts if h.get("hostname") == explicit), None)
        if host is None:
            raise HostResolutionError(
                f"host '{explicit}' not found in results/hosts.json (available: {available})"
            )
        return host
    if cpu is None or gpu_names is None:
        cpu, gpu_names = live_fingerprint()
    matches = match_hosts(hosts, cpu, gpu_names)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise HostResolutionError(
            "this machine does not match any host in results/hosts.json "
            f"(available: {available}).\n"
            "Register it first: python3 -m graphbench register"
        )
    raise AmbiguousHostError(
        "this machine's fingerprint matches multiple hosts: "
        f"{[h.get('id') for h in matches]}. Pass --host=<id> to disambiguate."
    )


def derive_host_slug(cpu: str, gpu_device_ids) -> str:
    """Hardware slug for a new host: normalized CPU model + sorted GPU device
    ids, e.g. (i7-4790, [rx6750xt]) -> ``i7-4790-rx6750xt`` (the registry's
    existing convention). CPU-only machines get the CPU part alone."""
    parts = [collect.slug(_cpu_model_key(cpu))]
    parts.extend(sorted(gpu_device_ids))
    return "-".join(p for p in parts if p)
