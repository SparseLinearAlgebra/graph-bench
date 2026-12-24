"""Typed views of the pipeline's JSON data model.

These TypedDicts are the single source of truth for the shapes of the data
files the pipeline reads and writes. They mirror the "Data model" section of
AGENTS.md; if the two disagree, this module (and the mypy errors it produces)
is authoritative.

The files are JSON, so the values arrive as plain dicts. We annotate the
*access sites* with these types (via casts at the JSON boundary) rather than
converting to dataclasses, because the records are appended/read as raw JSON
lines and shared across processes.

Python 3.10 has no ``typing.Required``/``NotRequired``, and the project is
stdlib-only (no ``typing_extensions``), so the JSON-backed dicts use
``total=False``: every field is optional at the type level. That still catches
the two classes of bug that matter here -- a misspelled key and a wrong value
type. Enforcement of *required* fields stays in ``validate.py``
(``REQUIRED_RECORD_FIELDS``), which runs in CI.

Enum-like fields (``vendor``, ``type``, ``status``, ``algo``, ``tool``) are
typed as ``str`` rather than ``Literal`` on purpose: the pipeline is
data-driven, so new hardware/tools/algorithms are added as data, not code, and
a ``Literal`` would turn a legitimate new value into a type error.
"""

from typing import TypedDict


class OpenCLIndex(TypedDict):
    """``{platform, device}`` indices as seen by spla's embedded ICD loader.

    Both fields are always present together (see gotcha #3 in AGENTS.md), so
    this is the one ``total=True`` dict in the module.
    """

    platform: int
    device: int


class ClinfoRow(TypedDict):
    """One row parsed from ``clinfo -l`` (collect.detect_opencl_clinfo).

    An intermediate, non-persisted shape: unlike a registry ``Device`` (which
    nests the indices under ``opencl``), the raw clinfo row carries the
    platform/device indices at the top level.
    """

    platform: int
    device: int
    name: str
    type: str


class Device(TypedDict, total=False):
    """One entry in a host's ``devices`` list (results/hosts.json).

    ``id`` and ``name`` are the only guaranteed fields; the rest are filled in
    by detection/curation and may be absent (e.g. ``opencl`` is absent on
    ``host-cpu``, ``cores`` only on GPUs with a known shader-unit count).
    """

    id: str
    name: str
    label: str
    vendor: str
    type: str
    form_factor: str
    mobile: bool
    memory_gb: float
    cores: int
    opencl: OpenCLIndex


class Host(TypedDict, total=False):
    """One entry in the host registry (results/hosts.json)."""

    id: str
    os: str
    cpu: str
    # None on a freshly-detected entry whose RAM is undetectable; curated to a
    # number before the host is published to the registry.
    ram_gib: float | None
    swap_gib: float
    devices: list[Device]
    tools: dict[str, str]


class HostsDoc(TypedDict):
    """Top-level shape of results/hosts.json: ``{"hosts": [...]}``."""

    hosts: list[Host]


class RunRecord(TypedDict, total=False):
    """One line of results/runs.jsonl.

    Conditional fields: the five ``*_ms`` timings are present only when
    ``status == "ok"``; ``error`` is present when ``status`` is ``"error"`` or
    ``"skipped"`` (carrying the reason). ``params`` holds algorithm parameters
    (observed: ``num_iterations``/``source`` ints, ``device``/``platform`` strs)
    plus a runtime ``timeout`` that is ``None`` when the run has no timeout
    (``--timeout 0``), hence the nullable value type.
    """

    ts: str
    host: str
    device: str
    tool: str
    # None when the tool is not yet in host.tools (make_record stores it as-is;
    # it serializes to null). Current data has no nulls, but the code allows it.
    tool_version: str | None
    algo: str
    graph: str
    params: dict[str, str | int | None]
    status: str
    warmup_ms: float
    avg_ms: float
    sd_ms: float
    min_ms: float
    max_ms: float
    error: str


# Dict-based form (not the class form) because several keys contain hyphens
# and are not valid Python identifiers.
GraphMeta = TypedDict(
    "GraphMeta",
    {
        "source-file": str,
        "meta-info": str,
        "link": str,
        "type": str,
        "size": str,
        "deg-min": int,
        "deg-max": int,
        "deg-avg": float,
        "deg-sd": float,
        "deg-distribution": list[str],
        # True when a negative cycle is reachable from the default source
        # (vertex 0): sssp distances are then undefined and every
        # relaxation-based tool loops forever. Computed once with a
        # Bellman-Ford probe; see reference.sssp_weighted.
        "negative-cycle-from-source": bool,
    },
    total=False,
)
