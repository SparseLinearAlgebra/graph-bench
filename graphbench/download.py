"""Per-graph dataset download from Zenodo with MD5 verification.

The manifest (metafiles/zenodo_manifest.json, Zenodo record 25309425, DOI
10.5281/zenodo.25309425) lists each canonical graph as an individual
gzip-compressed ``.mtx`` file with its URL, MD5 and size. ``download_graph``
fetches one graph into ``dataset/cache/<id>.mtx.gz``, MD5-verifies it (one
re-fetch on mismatch, then fail), and decompresses it to
``dataset/<id>.mtx``. It is idempotent: a valid cache + .mtx pair is
skipped without any network traffic.

The feasibility planner (``plan``) estimates, per graph, whether this host
can handle it from free RAM (/proc/meminfo on Linux, with macOS/Windows
fallbacks) and free disk (shutil.disk_usage): the manifest's measured
``peak_ram_gb`` wins when present, otherwise a documented heuristic
(compressed size * GZIP_RATIO * RAM_FACTOR) is used.
"""

import ctypes
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
import urllib.error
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

# Network robustness: a stalled CDN connection must raise (not hang the
# pipeline forever), and transient failures (DNS blip, mid-stream drop,
# HTTP 5xx/429) are retried with a short backoff.
FETCH_TIMEOUT = 60  # seconds per connection
FETCH_ATTEMPTS = 3
RETRY_BACKOFF_S = 2.0  # base; attempt N waits RETRY_BACKOFF_S * N seconds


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


def _is_transient(err: Exception) -> bool:
    """Worth retrying: connection-level failures, timeouts, and HTTP 5xx/429.
    Definitive HTTP 4xx (except 429) and non-network errors are not."""
    if isinstance(err, urllib.error.HTTPError):
        return err.code == 429 or err.code >= 500
    return isinstance(err, (urllib.error.URLError, OSError, TimeoutError, ConnectionError))


def _check_content_length(resp, expected_size, url):
    """Fail fast when the advertised Content-Length contradicts the manifest
    size: a wrong-length body would only be caught by the MD5 check after
    streaming the whole file (worst case: the 6.5 GB twitter7)."""
    if expected_size is None:
        return
    headers = getattr(resp, "headers", None)
    if headers is None:
        return
    cl = headers.get("Content-Length")
    if cl is None:
        return
    try:
        advertised = int(cl)
    except ValueError:
        return
    if advertised != expected_size:
        raise RuntimeError(
            f"Content-Length mismatch for {url}: server advertises {advertised} bytes, "
            f"manifest expects {expected_size} bytes"
        )


def fetch(
    url: str, dest: Path, expected_size: int | None = None, opener=urllib.request.urlopen
) -> None:
    """Stream ``url`` to ``dest`` atomically (.part file + rename).

    A stalled connection raises after FETCH_TIMEOUT seconds instead of
    hanging. Transient network failures (connection errors, timeouts,
    HTTP 5xx/429) are retried up to FETCH_ATTEMPTS times with a short
    backoff; definitive HTTP 4xx (except 429) fails fast. When
    ``expected_size`` is given and the response advertises a Content-Length,
    a mismatch fails fast (before the body is hashed by the caller). On
    permanent failure the .part file is removed and the error re-raised;
    ``dest`` is only ever written via the atomic rename.
    """
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, FETCH_ATTEMPTS + 1):
        try:
            with opener(url, timeout=FETCH_TIMEOUT) as resp:
                _check_content_length(resp, expected_size, url)
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(resp, f)
            break
        except Exception as err:
            if not _is_transient(err) or attempt == FETCH_ATTEMPTS:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(RETRY_BACKOFF_S * attempt)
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
        fetch(entry["url"], gz, entry.get("size"), opener)
        if md5_of(gz) != entry["md5"]:
            # One re-fetch on mismatch, then fail.
            fetch(entry["url"], gz, entry.get("size"), opener)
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


def _ram_bytes_macos() -> int | None:
    """macOS total physical RAM in bytes (`sysctl -n hw.memsize`).

    Total, not available: the available figure needs psutil (vm_stat
    parsing); total is a sound upper bound for the feasibility planner,
    which only has to reject graphs that cannot possibly fit.
    """
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL)
        return int(out.decode().strip())
    except Exception:
        return None


def _ram_bytes_windows(field: str) -> int | None:
    """Windows RAM in bytes from GlobalMemoryStatusEx.

    ``field`` selects ``"ullAvailPhys"`` (available) or ``"ullTotalPhys"``
    (total). None when the API call fails or this is not Windows.
    """

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    windll = getattr(ctypes, "windll", None)  # Windows-only attribute
    if windll is None:
        return None
    try:
        kernel32 = windll.kernel32
    except AttributeError:
        return None
    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
        return None
    return getattr(stat, field)


def free_ram_gb(meminfo_path="/proc/meminfo") -> float | None:
    """Available system RAM in GB, None when undetectable.

    Probes in order: /proc/meminfo's MemAvailable (Linux; the true
    available figure), then platform fallbacks -- macOS `sysctl -n
    hw.memsize` (TOTAL physical RAM, an upper bound: the available figure
    needs psutil) and Windows GlobalMemoryStatusEx's ullAvailPhys (true
    available). None (not 0.0): a silent 0.0 made plan() mark every graph
    infeasible with a bogus "0.0 GB available" reason, and `run` benched
    nothing without saying why.
    """
    try:
        for line in Path(meminfo_path).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass
    system = platform.system()
    if system == "Darwin":
        nbytes = _ram_bytes_macos()
    elif system == "Windows":
        nbytes = _ram_bytes_windows("ullAvailPhys")
    else:
        return None
    return nbytes / 1024**3 if nbytes is not None else None


def free_disk_gb(path=config.DATASET) -> float:
    return shutil.disk_usage(path).free / 1e9


def est_decompressed_bytes(compressed_size: int) -> int:
    return int(compressed_size * GZIP_RATIO)


def est_peak_ram_gb(entry: dict) -> float:
    """Peak RAM estimate for a manifest entry (GB)."""
    if entry.get("peak_ram_gb") is not None:
        return float(entry["peak_ram_gb"])
    return est_decompressed_bytes(entry["size"]) / 1e9 * RAM_FACTOR


def _present_bytes(*paths: Path) -> int:
    """Total bytes already on disk for *paths* (missing/unreadable -> 0)."""
    total = 0
    for p in paths:
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


def plan(
    manifest: dict | None = None,
    ram_gb: float | None = None,
    disk_gb: float | None = None,
    dataset_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> list:
    """Feasibility per manifest graph: [{'id', 'feasible', 'reasons'}].

    A graph is feasible when its estimated peak RAM fits in the free RAM and
    its cache + decompressed size fit on the free disk. ``ram_gb``/``disk_gb``
    default to probing this host (MemAvailable, shutil.disk_usage).
    Bytes already on disk (the ``.mtx.gz`` cache and/or the decompressed
    ``.mtx``) are credited against the disk need, so a prepared host is not
    reported infeasible for graphs it already has.
    """
    manifest = manifest or load_manifest()
    dataset_dir = Path(dataset_dir) if dataset_dir is not None else config.DATASET
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    manifest = manifest or load_manifest()
    if ram_gb is None:
        ram_gb = free_ram_gb()
        if ram_gb is None:
            # The planner is a predictor: an undetectable RAM budget is
            # UNKNOWN, not infeasible. Fabricated "skipped" records are wrong
            # data; a real OOM surfaces as an honest status:"error" record at
            # bench time. The disk check still applies.
            print(
                "warning: free RAM undetectable; treating the RAM constraint "
                "as unknown (a real OOM surfaces as an error record at bench time)",
                file=sys.stderr,
            )
    if disk_gb is None:
        disk_gb = free_disk_gb()
    out = []
    for gid, entry in manifest["graphs"].items():
        reasons = []
        ram = est_peak_ram_gb(entry)
        if ram_gb is not None and ram > ram_gb:
            reasons.append(f"needs ~{ram:.1f} GB RAM, {ram_gb:.1f} GB available")
        disk_need = (entry["size"] + est_decompressed_bytes(entry["size"])) / 1e9
        present = _present_bytes(cache_dir / entry["file"], dataset_dir / f"{gid}.mtx") / 1e9
        disk_need = max(0.0, disk_need - present)
        if disk_need > disk_gb:
            reasons.append(f"needs ~{disk_need:.1f} GB disk, {disk_gb:.1f} GB free")
        out.append({"id": gid, "feasible": not reasons, "reasons": reasons})
    return out


def feasible_ids(rows: list) -> list:
    return [r["id"] for r in rows if r["feasible"]]
