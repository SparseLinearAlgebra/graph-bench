"""Per-graph dataset download from Zenodo with MD5 verification.

The manifest (metafiles/zenodo_manifest.json, Zenodo record 25309425, DOI
10.5281/zenodo.25309425) lists each canonical graph as an individual
gzip-compressed ``.mtx`` file with its URL, MD5 and size. ``download_graph``
fetches one graph into ``dataset/cache/<id>.mtx.gz``, MD5-verifies it (one
re-fetch on mismatch, then fail), and decompresses it to
``dataset/<id>.mtx``. It is idempotent: a valid cache + .mtx pair is
skipped without any network traffic.

The feasibility planner (``plan``) estimates, per graph, whether this host
can handle it from free RAM (/proc/meminfo) and free disk
(shutil.disk_usage): the manifest's measured ``peak_ram_gb`` wins when
present, otherwise a documented heuristic (compressed size * GZIP_RATIO *
RAM_FACTOR) is used.
"""

import gzip
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

from . import config

MANIFEST = config.METAFILES / "zenodo_manifest.json"
CACHE_DIR = config.DATASET / "cache"

# Heuristics for graphs without a measured peak_ram_gb: MTX text gzips at
# roughly 6:1, and the convert/bench pipeline holds the matrix plus working
# copies in memory at peak (~2x the decompressed size).
GZIP_RATIO = 6.0
RAM_FACTOR = 2.0


def load_manifest(path=MANIFEST) -> dict:
    return json.loads(Path(path).read_text())


def graph_entry(manifest: dict, graph_id: str) -> dict:
    graphs = manifest["graphs"]
    if graph_id not in graphs:
        raise KeyError(f"graph '{graph_id}' not in manifest {MANIFEST}")
    return graphs[graph_id]


def url_for(manifest: dict, graph_id: str) -> str:
    return graph_entry(manifest, graph_id)["url"]


def md5_of(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, opener=urllib.request.urlopen) -> None:
    """Stream ``url`` to ``dest`` atomically (.part file + rename)."""
    tmp = dest.with_name(dest.name + ".part")
    with opener(url) as resp:
        with open(tmp, "wb") as f:
            shutil.copyfileobj(resp, f)
    tmp.replace(dest)


def download_graph(
    graph_id: str,
    manifest: dict | None = None,
    cache_dir=CACHE_DIR,
    dataset_dir=config.DATASET,
    opener=urllib.request.urlopen,
) -> str:
    """Download, MD5-verify and decompress one graph.

    Returns "skipped" (valid cache + .mtx already present), "downloaded"
    (fetched and/or decompressed), or raises RuntimeError on a persistent
    MD5 mismatch (one re-fetch is attempted first).
    """
    manifest = manifest or load_manifest()
    entry = graph_entry(manifest, graph_id)
    cache_dir = Path(cache_dir)
    dataset_dir = Path(dataset_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    gz = cache_dir / entry["file"]
    mtx = dataset_dir / f"{graph_id}.mtx"

    did_work = False
    cache_ok = gz.exists() and md5_of(gz) == entry["md5"]
    if not cache_ok:
        fetch(entry["url"], gz, opener)
        if md5_of(gz) != entry["md5"]:
            # One re-fetch on mismatch, then fail.
            fetch(entry["url"], gz, opener)
            if md5_of(gz) != entry["md5"]:
                raise RuntimeError(
                    f"MD5 mismatch for {entry['file']}: expected {entry['md5']}, "
                    f"got {md5_of(gz)} (after re-fetch)"
                )
        did_work = True
    if not mtx.exists():
        with gzip.open(gz, "rb") as fin, open(mtx, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        did_work = True
    return "downloaded" if did_work else "skipped"


def free_ram_gb(meminfo_path="/proc/meminfo") -> float | None:
    """Available system RAM in GB (MemAvailable), None when undetectable.

    None (not 0.0): a silent 0.0 made plan() mark every graph infeasible
    with a bogus "0.0 GB available" reason, and `run` benched nothing
    without saying why.
    """
    try:
        for line in Path(meminfo_path).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    return None


def free_disk_gb(path=config.DATASET) -> float:
    return shutil.disk_usage(path).free / 1e9


def est_decompressed_bytes(compressed_size: int) -> int:
    return int(compressed_size * GZIP_RATIO)


def est_peak_ram_gb(entry: dict) -> float:
    """Peak RAM estimate for a manifest entry (GB)."""
    if entry.get("peak_ram_gb") is not None:
        return float(entry["peak_ram_gb"])
    return est_decompressed_bytes(entry["size"]) / 1e9 * RAM_FACTOR


def plan(
    manifest: dict | None = None, ram_gb: float | None = None, disk_gb: float | None = None
) -> list:
    """Feasibility per manifest graph: [{'id', 'feasible', 'reasons'}].

    A graph is feasible when its estimated peak RAM fits in the free RAM and
    its cache + decompressed size fit on the free disk. ``ram_gb``/``disk_gb``
    default to probing this host (MemAvailable, shutil.disk_usage).
    """
    manifest = manifest or load_manifest()
    if ram_gb is None:
        ram_gb = free_ram_gb()
        if ram_gb is None:
            print(
                "warning: free RAM undetectable (/proc/meminfo missing); "
                "treating every graph as infeasible",
                file=sys.stderr,
            )
    if disk_gb is None:
        disk_gb = free_disk_gb()
    out = []
    for gid, entry in manifest["graphs"].items():
        reasons = []
        ram = est_peak_ram_gb(entry)
        if ram_gb is None:
            reasons.append("free RAM undetectable (/proc/meminfo missing)")
        elif ram > ram_gb:
            reasons.append(f"needs ~{ram:.1f} GB RAM, {ram_gb:.1f} GB available")
        disk_need = (entry["size"] + est_decompressed_bytes(entry["size"])) / 1e9
        if disk_need > disk_gb:
            reasons.append(f"needs ~{disk_need:.1f} GB disk, {disk_gb:.1f} GB free")
        out.append({"id": gid, "feasible": not reasons, "reasons": reasons})
    return out


def feasible_ids(rows: list) -> list:
    return [r["id"] for r in rows if r["feasible"]]
