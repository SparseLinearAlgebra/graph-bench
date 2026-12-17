"""Unit tests for download (Zenodo per-graph fetch, MD5 verify, feasibility).

HTTP is mocked (no network); disk/RAM probes are injected or mocked.
"""

import gzip
import hashlib
import io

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
    """Fake urlopen: returns BytesIO payloads in order (last one repeats)."""
    calls = []

    def opener(url):
        calls.append(url)
        payload = payloads[min(len(calls) - 1, len(payloads) - 1)]
        return io.BytesIO(payload)

    return opener, calls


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


def test_free_ram_gb_parses_meminfo(tmp_path):
    p = tmp_path / "meminfo"
    p.write_text("MemTotal: 32234328 kB\nMemAvailable: 20000000 kB\n")
    assert download.free_ram_gb(str(p)) == pytest.approx(19.07, abs=0.01)


def test_free_ram_gb_missing():
    # Undetectable RAM must be distinguishable from "0 GB free": a silent 0.0
    # made plan() mark every graph infeasible with a bogus "0.0 GB available"
    # reason, and `run` benched nothing without saying why.
    assert download.free_ram_gb("/nonexistent/meminfo") is None


def test_plan_ram_undetectable_marks_all_infeasible_loudly(monkeypatch, capsys):
    m = _manifest({"a": _entry("a", size=1_000), "b": _entry("b", size=1_000)})
    monkeypatch.setattr(download, "free_ram_gb", lambda *a: None)
    rows = download.plan(manifest=m, ram_gb=None, disk_gb=10.0)
    assert all(not r["feasible"] for r in rows)
    assert all(any("undetectable" in reason for reason in r["reasons"]) for r in rows)
    assert "undetectable" in capsys.readouterr().err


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
