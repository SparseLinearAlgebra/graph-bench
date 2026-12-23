"""Unit tests for download (Zenodo per-graph fetch, MD5 verify, feasibility).

HTTP is mocked (no network); disk/RAM probes are injected or mocked.
"""

import gzip
import hashlib
import io
import urllib.error

import pytest

from graphbench import dataset, download

SMALL = b"%%MatrixMarket matrix coordinate directed real\n10 10 20\n1 2 1.0\n"


def _gz(data: bytes) -> bytes:
    return gzip.compress(data)


def _manifest(entries):
    return {"record": "25309425", "graphs": entries}


def _entry(gid, data=None, md5=None, size=None):
    payload = _gz(data if data is not None else SMALL)
    return {
        "file": f"{gid}.mtx.gz",
        "url": f"https://zenodo.org/records/25309425/files/{gid}.mtx.gz",
        "md5": md5 or hashlib.md5(payload).hexdigest(),
        "size": size or len(payload),
        "peak_ram_gb": None,
    }


def _opener(payloads):
    """Fake urlopen: returns BytesIO payloads in order (last one repeats).
    An element that is an exception instance is raised instead."""
    calls = []

    def opener(url, timeout=None):
        calls.append(url)
        payload = payloads[min(len(calls) - 1, len(payloads) - 1)]
        if isinstance(payload, BaseException):
            raise payload
        if isinstance(payload, (bytes, bytearray)):
            return io.BytesIO(payload)
        return payload  # response-like object (e.g. _Resp)

    return opener, calls


class _Resp(io.BytesIO):
    """BytesIO with a headers mapping, like a urlopen response."""

    def __init__(self, data, content_length):
        super().__init__(data)
        self.headers = {"Content-Length": str(content_length)}


def test_committed_manifest_shape():
    m = download.load_manifest()
    assert m["record"] == "25309425"
    assert m["doi"] == "10.5281/zenodo.25309425"
    assert len(m["graphs"]) == 18
    # Every manifest graph is a registered dataset graph.
    assert set(m["graphs"]) <= set(dataset.GRAPHS_DATA)
    for gid, e in m["graphs"].items():
        assert e["file"] == f"{gid}.mtx.gz"
        assert e["url"] == f"https://zenodo.org/records/25309425/files/{gid}.mtx.gz"
        assert len(e["md5"]) == 32
        assert e["size"] > 0
    # The two known memory hogs carry peak_ram_gb; the rest are null.
    assert m["graphs"]["twitter7"]["peak_ram_gb"] == 47.0
    assert m["graphs"]["mycielskian19"]["peak_ram_gb"] == 21.6
    assert m["graphs"]["bcsstk08"]["peak_ram_gb"] is None


def test_url_for():
    m = _manifest({"g1": _entry("g1")})
    assert download.url_for(m, "g1").endswith("/g1.mtx.gz")
    with pytest.raises(KeyError):
        download.url_for(m, "nope")


def test_md5_of(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"hello")
    assert download.md5_of(p) == hashlib.md5(b"hello").hexdigest()


def test_download_graph_happy_path(tmp_path):
    m = _manifest({"g1": _entry("g1")})
    opener, calls = _opener([_gz(SMALL)])
    rc = download.download_graph(
        "g1", manifest=m, cache_dir=tmp_path / "cache", dataset_dir=tmp_path, opener=opener
    )
    assert rc == "downloaded"
    assert calls == [m["graphs"]["g1"]["url"]]
    gz = tmp_path / "cache" / "g1.mtx.gz"
    mtx = tmp_path / "g1.mtx"
    assert gz.exists() and mtx.exists()
    assert gzip.decompress(gz.read_bytes()) == SMALL
    assert mtx.read_bytes() == SMALL


def test_download_graph_idempotent(tmp_path):
    m = _manifest({"g1": _entry("g1")})
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "g1.mtx.gz").write_bytes(_gz(SMALL))
    (tmp_path / "g1.mtx").write_bytes(SMALL)
    opener, calls = _opener([_gz(SMALL)])
    rc = download.download_graph(
        "g1", manifest=m, cache_dir=cache, dataset_dir=tmp_path, opener=opener
    )
    assert rc == "skipped"
    assert calls == []  # no network


def test_download_graph_redecompresses_without_fetch(tmp_path):
    m = _manifest({"g1": _entry("g1")})
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "g1.mtx.gz").write_bytes(_gz(SMALL))
    opener, calls = _opener([_gz(SMALL)])
    rc = download.download_graph(
        "g1", manifest=m, cache_dir=cache, dataset_dir=tmp_path, opener=opener
    )
    assert rc == "downloaded"
    assert calls == []  # valid cache: no re-fetch
    assert (tmp_path / "g1.mtx").read_bytes() == SMALL


def test_download_graph_corrupt_refetches_once_then_ok(tmp_path):
    m = _manifest({"g1": _entry("g1")})
    opener, calls = _opener([b"corrupted", _gz(SMALL)])
    rc = download.download_graph(
        "g1", manifest=m, cache_dir=tmp_path / "cache", dataset_dir=tmp_path, opener=opener
    )
    assert rc == "downloaded"
    assert len(calls) == 2  # one re-fetch on mismatch
    assert (tmp_path / "g1.mtx").read_bytes() == SMALL


def test_download_graph_corrupt_twice_fails(tmp_path):
    m = _manifest({"g1": _entry("g1")})
    opener, calls = _opener([b"corrupted"])  # repeats
    with pytest.raises(RuntimeError) as exc:
        download.download_graph(
            "g1", manifest=m, cache_dir=tmp_path / "cache", dataset_dir=tmp_path, opener=opener
        )
    assert "MD5" in str(exc.value)
    assert len(calls) == 2  # original + one re-fetch, then fail
    assert not (tmp_path / "g1.mtx").exists()


# ---------------------------------------------------------------------------
# fetch(): timeout, retry on transient errors, Content-Length check
# ---------------------------------------------------------------------------


def test_fetch_passes_timeout_to_opener(tmp_path):
    payload = _gz(SMALL)
    seen = []

    def opener(url, timeout=None):
        seen.append(timeout)
        return io.BytesIO(payload)

    dest = tmp_path / "g1.mtx.gz"
    download.fetch("https://example.org/g1.mtx.gz", dest, opener=opener)
    assert seen == [download.FETCH_TIMEOUT]
    assert dest.read_bytes() == payload


def test_fetch_retries_transient_errors_then_succeeds(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    payload = _gz(SMALL)
    opener, calls = _opener(
        [
            urllib.error.URLError("connection reset by peer"),
            ConnectionError("network unreachable"),
            payload,
        ]
    )
    dest = tmp_path / "g1.mtx.gz"
    download.fetch("https://example.org/g1.mtx.gz", dest, opener=opener)
    assert len(calls) == 3  # two failures, then success
    assert dest.read_bytes() == payload
    assert sleeps == [download.RETRY_BACKOFF_S, 2 * download.RETRY_BACKOFF_S]
    assert not dest.with_name(dest.name + ".part").exists()


def test_fetch_timeout_retries_then_fails_cleanly(tmp_path, monkeypatch):
    # A stalled connection must not hang: it raises after FETCH_ATTEMPTS
    # attempts (with backoff) and leaves no file behind.
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    opener, calls = _opener([TimeoutError("timed out")])  # repeats
    dest = tmp_path / "g1.mtx.gz"
    with pytest.raises(TimeoutError):
        download.fetch("https://example.org/g1.mtx.gz", dest, opener=opener)
    assert len(calls) == download.FETCH_ATTEMPTS
    assert sleeps == [download.RETRY_BACKOFF_S, 2 * download.RETRY_BACKOFF_S]
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()  # no stale partial


def test_fetch_http_404_fails_fast(tmp_path, monkeypatch):
    # A definitive 4xx (except 429) is not retried.
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    opener, calls = _opener([urllib.error.HTTPError("u", 404, "Not Found", None, None)])
    with pytest.raises(urllib.error.HTTPError):
        download.fetch("https://example.org/g1.mtx.gz", tmp_path / "g1.mtx.gz", opener=opener)
    assert len(calls) == 1
    assert sleeps == []


def test_fetch_http_503_and_429_are_retried(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    payload = _gz(SMALL)
    opener, calls = _opener(
        [
            urllib.error.HTTPError("u", 503, "Service Unavailable", None, None),
            urllib.error.HTTPError("u", 429, "Too Many Requests", None, None),
            payload,
        ]
    )
    dest = tmp_path / "g1.mtx.gz"
    download.fetch("https://example.org/g1.mtx.gz", dest, opener=opener)
    assert len(calls) == 3
    assert dest.read_bytes() == payload
    assert len(sleeps) == 2


def test_fetch_wrong_content_length_fails_fast(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", lambda s: sleeps.append(s))
    payload = _gz(SMALL)
    opener, calls = _opener([_Resp(payload, len(payload) + 1)])
    dest = tmp_path / "g1.mtx.gz"
    with pytest.raises(RuntimeError) as exc:
        download.fetch(
            "https://example.org/g1.mtx.gz", dest, expected_size=len(payload), opener=opener
        )
    assert "Content-Length" in str(exc.value)
    assert len(calls) == 1  # definitive mismatch: no retry
    assert sleeps == []
    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


def test_fetch_matching_content_length_ok(tmp_path):
    payload = _gz(SMALL)
    opener, _ = _opener([_Resp(payload, len(payload))])
    dest = tmp_path / "g1.mtx.gz"
    download.fetch("https://example.org/g1.mtx.gz", dest, expected_size=len(payload), opener=opener)
    assert dest.read_bytes() == payload


def test_download_graph_fails_fast_on_content_length_mismatch(tmp_path):
    # The manifest size is threaded into fetch: a wrong-length body fails
    # before the body is streamed/hashed.
    m = _manifest({"g1": _entry("g1")})
    payload = _gz(SMALL)
    opener, calls = _opener([_Resp(payload, 12345)])
    with pytest.raises(RuntimeError) as exc:
        download.download_graph(
            "g1", manifest=m, cache_dir=tmp_path / "cache", dataset_dir=tmp_path, opener=opener
        )
    assert "Content-Length" in str(exc.value)
    assert len(calls) == 1


def test_free_ram_gb_parses_meminfo(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 32234328 kB\nMemAvailable: 20000000 kB\n")
    assert download.free_ram_gb(str(p)) == pytest.approx(19.07, abs=0.01)


def test_free_ram_gb_missing(monkeypatch):
    # Undetectable RAM must be distinguishable from "0 GB free": a silent 0.0
    # made plan() mark every graph infeasible with a bogus "0.0 GB available"
    # reason, and `run` benched nothing without saying why. (Pinned to Linux:
    # the other platforms have fallbacks that WOULD detect RAM here.)
    monkeypatch.setattr(download.platform, "system", lambda: "Linux")
    assert download.free_ram_gb("/nonexistent/meminfo") is None


def test_free_ram_gb_macos_sysctl_fallback(monkeypatch):
    # macOS: /proc/meminfo is absent -> `sysctl -n hw.memsize` (total RAM,
    # an upper bound) is used instead of marking everything infeasible.
    monkeypatch.setattr(download.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(
        download.subprocess,
        "check_output",
        lambda cmd, **kw: b"17179869184\n",  # 16 GiB
    )
    assert download.free_ram_gb("/nonexistent/meminfo") == pytest.approx(16.0)


def test_free_ram_gb_macos_sysctl_failure_returns_none(monkeypatch):
    import subprocess

    monkeypatch.setattr(download.platform, "system", lambda: "Darwin")

    def boom(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(download.subprocess, "check_output", boom)
    assert download.free_ram_gb("/nonexistent/meminfo") is None


class _FakeByref:
    def __init__(self, obj):
        self.obj = obj


class _FakeKernel32:
    def __init__(self, total_phys=0, avail_phys=0, ok=True):
        self.total_phys = total_phys
        self.avail_phys = avail_phys
        self.ok = ok

    def GlobalMemoryStatusEx(self, stat_ref):
        if not self.ok:
            return False
        stat_ref.obj.ullTotalPhys = self.total_phys
        stat_ref.obj.ullAvailPhys = self.avail_phys
        return True


class _FakeCtypes:
    """Just enough of ctypes for _ram_bytes_windows (Structure/byref/windll)."""

    class Structure:
        _fields_ = []

    class _Windll:
        def __init__(self, kernel32):
            self.kernel32 = kernel32

    def __init__(self, kernel32):
        self.windll = self._Windll(kernel32)
        self.byref = _FakeByref
        self.sizeof = lambda cls: 64
        self.c_ulong = int
        self.c_ulonglong = int


def test_free_ram_gb_windows_global_memory_status(monkeypatch):
    # Windows: GlobalMemoryStatusEx's ullAvailPhys (true available RAM).
    fake = _FakeCtypes(_FakeKernel32(avail_phys=8 * 1024**3))
    monkeypatch.setattr(download.platform, "system", lambda: "Windows")
    monkeypatch.setattr(download, "ctypes", fake)
    assert download.free_ram_gb("/nonexistent/meminfo") == pytest.approx(8.0)


def test_free_ram_gb_windows_api_failure_returns_none(monkeypatch):
    fake = _FakeCtypes(_FakeKernel32(ok=False))
    monkeypatch.setattr(download.platform, "system", lambda: "Windows")
    monkeypatch.setattr(download, "ctypes", fake)
    assert download.free_ram_gb("/nonexistent/meminfo") is None


def test_plan_ram_undetectable_treats_ram_as_unknown(monkeypatch, capsys):
    # RAM undetectable after all fallbacks: the RAM constraint is UNKNOWN,
    # not infeasible (fabricated "skipped" records are wrong data; a real
    # OOM surfaces as an honest error record at bench time).
    m = _manifest({"a": _entry("a", size=1_000), "b": _entry("b", size=1_000)})
    monkeypatch.setattr(download, "free_ram_gb", lambda *a: None)
    rows = download.plan(manifest=m, ram_gb=None, disk_gb=10.0)
    assert all(r["feasible"] for r in rows)
    assert all(r["reasons"] == [] for r in rows)
    assert "undetectable" in capsys.readouterr().err


def test_plan_ram_undetectable_disk_check_still_applies(monkeypatch, capsys):
    # The disk constraint is independent of the RAM probe.
    m = _manifest({"big": _entry("big", size=5_000_000_000)})
    monkeypatch.setattr(download, "free_ram_gb", lambda *a: None)
    rows = download.plan(manifest=m, ram_gb=None, disk_gb=10.0)
    assert rows[0]["feasible"] is False
    assert any("disk" in r for r in rows[0]["reasons"])


def test_est_peak_ram_gb_uses_manifest_value():
    assert download.est_peak_ram_gb({"peak_ram_gb": 47.0, "size": 1}) == 47.0


def test_est_peak_ram_gb_heuristic_for_null():
    # 100 MB compressed * 6 (gzip ratio) * 2 (working copies) = 1.2 GB
    assert download.est_peak_ram_gb({"peak_ram_gb": None, "size": 100_000_000}) == pytest.approx(
        1.2
    )


def test_plan_feasible_and_infeasible():
    m = _manifest(
        {
            "small": _entry("small", size=1_000_000),
            "big_ram": {**_entry("big_ram", size=1_000_000), "peak_ram_gb": 47.0},
            "big_disk": _entry("big_disk", size=5_000_000_000),
        }
    )
    rows = {r["id"]: r for r in download.plan(manifest=m, ram_gb=31.0, disk_gb=10.0)}
    assert rows["small"]["feasible"] is True
    assert rows["small"]["reasons"] == []
    assert rows["big_ram"]["feasible"] is False
    assert any("RAM" in r for r in rows["big_ram"]["reasons"])
    assert rows["big_disk"]["feasible"] is False
    assert any("disk" in r for r in rows["big_disk"]["reasons"])


def test_plan_credits_already_present_files(tmp_path):
    # E17: a prepared host must not be reported infeasible for graphs it
    # already has on disk. size=1 MB -> ~7 MB fresh need; with both files
    # present at full size it needs nothing.
    m = _manifest({"g": _entry("g", size=1_000_000)})
    cache, data = tmp_path / "cache", tmp_path / "dataset"
    cache.mkdir()
    data.mkdir()
    gz = cache / "g.mtx.gz"
    with open(gz, "wb") as f:
        f.truncate(1_000_000)
    mtx = data / "g.mtx"
    with open(mtx, "wb") as f:
        f.truncate(6_000_000)  # decompressed estimate (GZIP_RATIO)
    rows = download.plan(manifest=m, ram_gb=31.0, disk_gb=0.0, dataset_dir=data, cache_dir=cache)
    assert rows[0]["feasible"] is True
    # Only the cache present: the decompressed .mtx still has to be written.
    mtx.unlink()
    rows = download.plan(manifest=m, ram_gb=31.0, disk_gb=0.0, dataset_dir=data, cache_dir=cache)
    assert rows[0]["feasible"] is False
    assert any("disk" in r for r in rows[0]["reasons"])


def test_plan_feasible_ids():
    m = _manifest(
        {"a": _entry("a", size=1_000), "b": {**_entry("b", size=1_000), "peak_ram_gb": 99.0}}
    )
    rows = download.plan(manifest=m, ram_gb=31.0, disk_gb=10.0)
    assert download.feasible_ids(rows) == ["a"]


def test_plan_probes_host_when_no_budgets(monkeypatch):
    # Regression: the no-arg path must probe the host, not call None.
    m = _manifest({"a": _entry("a", size=1_000)})
    monkeypatch.setattr(download, "free_ram_gb", lambda *a: 31.0)
    monkeypatch.setattr(download, "free_disk_gb", lambda *a: 10.0)
    rows = download.plan(manifest=m)
    assert rows[0]["feasible"] is True


def test_data_plan_dispatch(monkeypatch, capsys):
    from graphbench import prepare_dataset

    monkeypatch.setattr(
        download,
        "plan",
        lambda: [
            {"id": "bcsstk08", "feasible": True, "reasons": []},
            {
                "id": "twitter7",
                "feasible": False,
                "reasons": ["needs ~47.0 GB RAM, 31.0 GB available"],
            },
        ],
    )
    prepare_dataset.main(["plan"])
    out = capsys.readouterr().out
    assert "bcsstk08" in out and "yes" in out
    assert "twitter7" in out and "NO" in out


def test_data_download_dispatch_explicit_graph(monkeypatch, capsys):
    from graphbench import prepare_dataset

    calls = []
    monkeypatch.setattr(download, "download_graph", lambda gid: calls.append(gid) or "downloaded")
    prepare_dataset.main(["download", "bcsstk08"])
    assert calls == ["bcsstk08"]
    assert "downloaded: bcsstk08" in capsys.readouterr().out


def test_data_download_dispatch_default_uses_feasible(monkeypatch, capsys):
    from graphbench import prepare_dataset

    monkeypatch.setattr(
        download,
        "plan",
        lambda: [
            {"id": "bcsstk08", "feasible": True, "reasons": []},
            {
                "id": "twitter7",
                "feasible": False,
                "reasons": ["needs ~47.0 GB RAM, 31.0 GB available"],
            },
        ],
    )
    calls = []
    monkeypatch.setattr(download, "download_graph", lambda gid: calls.append(gid) or "downloaded")
    prepare_dataset.main(["download"])
    assert calls == ["bcsstk08"]  # infeasible graph not fetched by default
    assert "infeasible: twitter7" in capsys.readouterr().out


def test_data_download_catches_url_error(monkeypatch, capsys):
    # A 404/DNS failure is a URLError, not a RuntimeError: it must be caught
    # and reported like the other failures, not a raw traceback.
    import urllib.error

    from graphbench import prepare_dataset

    monkeypatch.setattr(
        download, "plan", lambda: [{"id": "bcsstk08", "feasible": True, "reasons": []}]
    )

    def boom(gid):
        raise urllib.error.URLError("HTTP Error 404: Not Found")

    monkeypatch.setattr(download, "download_graph", boom)
    with pytest.raises(SystemExit) as exc:
        prepare_dataset.main(["download"])
    assert "bcsstk08" in str(exc.value)
    assert "FAILED bcsstk08" in capsys.readouterr().out
