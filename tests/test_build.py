"""Unit tests for build automation (backend/arch detection, build dir, preflight)."""

import shutil

import pytest

from graphbench import build_all, build_gunrock, build_lagraph, config, preflight


def _which(monkeypatch, present):
    monkeypatch.setattr(shutil, "which", lambda t: f"/usr/bin/{t}" if t in present else None)


# --- backend detection -----------------------------------------------------


def test_detect_backends_nvcc(monkeypatch):
    _which(monkeypatch, {"nvcc"})
    assert build_all.detect_backends() == ["nvidia"]


def test_detect_backends_hipcc(monkeypatch):
    _which(monkeypatch, {"hipcc"})
    assert build_all.detect_backends() == ["amd"]


def test_detect_backends_both(monkeypatch):
    _which(monkeypatch, {"nvcc", "hipcc"})
    assert build_all.detect_backends() == ["nvidia", "amd"]


def test_detect_backends_none(monkeypatch):
    _which(monkeypatch, set())
    assert build_all.detect_backends() == []


# --- arch detection ---------------------------------------------------------


def test_detect_cuda_arch_single(monkeypatch):
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: "6.1\n")
    assert build_gunrock.detect_cuda_arch() == "61"  # GT 1030 (CC 6.1)


def test_detect_cuda_arch_multi_gpu_picks_highest_numeric(monkeypatch):
    # Numeric (not lexicographic) comparison: 10.0 > 9.0.
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: "9.0\n10.0\n")
    assert build_gunrock.detect_cuda_arch() == "100"


def test_detect_cuda_arch_unavailable(monkeypatch):
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: None)
    assert build_gunrock.detect_cuda_arch() is None


def test_detect_cuda_arch_ignores_malformed_lines(monkeypatch):
    # nvidia-smi can emit non-numeric lines (e.g. "N/A"); they must be
    # skipped, not crash the max() with a ValueError.
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: "6.1\nN/A\n")
    assert build_gunrock.detect_cuda_arch() == "61"
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: "N/A\n")
    assert build_gunrock.detect_cuda_arch() is None


def test_detect_hip_arch(monkeypatch):
    rocminfo = (
        "ROCm software version = 6.2.0\n"
        "Agent 1\n\n  Name:                    gfx1031\n"
        "  Target:                    gfx1031\n"
    )
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: rocminfo)
    assert build_gunrock.detect_hip_arch() == "gfx1031"


def test_detect_hip_arch_unavailable(monkeypatch):
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: None)
    assert build_gunrock.detect_hip_arch() is None


def test_resolve_arch_explicit_wins(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_cuda_arch", lambda: "61")
    assert build_gunrock.resolve_arch("nvidia", "80") == "80"
    assert "Auto-detected" not in capsys.readouterr().out


def test_resolve_arch_auto(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_cuda_arch", lambda: "61")
    assert build_gunrock.resolve_arch("nvidia", None) == "61"
    assert "Auto-detected" in capsys.readouterr().out


def test_resolve_arch_fallback_warns(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_cuda_arch", lambda: None)
    assert build_gunrock.resolve_arch("nvidia", None) == "70"
    monkeypatch.setattr(build_gunrock, "detect_hip_arch", lambda: None)
    assert build_gunrock.resolve_arch("amd", None) == "gfx90a"
    assert "warning" in capsys.readouterr().out


# --- build dir naming (A2 fix) ----------------------------------------------


def test_gunrock_build_dir_per_backend():
    assert build_gunrock.build_dir("nvidia") == config.DEPS / "gunrock" / "build-nvidia"
    assert build_gunrock.build_dir("amd") == config.DEPS / "gunrock" / "build-amd"


# --- preflight ----------------------------------------------------------------


def test_preflight_missing_lists_tools(monkeypatch, capsys):
    _which(monkeypatch, set())
    with pytest.raises(SystemExit) as exc:
        preflight.check_tools({"ninja": "spla build", "cmake": "all builds"})
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "ninja" in out and "cmake" in out
    assert "spla build" in out


def test_preflight_all_present(monkeypatch):
    _which(monkeypatch, {"ninja", "cmake"})
    preflight.check_tools({"ninja": "spla build", "cmake": "all builds"})  # no exit


def test_preflight_partial(monkeypatch):
    _which(monkeypatch, {"cmake"})
    miss = preflight.missing({"ninja": "spla build", "cmake": "all builds"})
    assert miss == {"ninja": "spla build"}


# --- bare `graphbench build` dispatch ----------------------------------------


def test_build_all_dispatches_detected_tools(monkeypatch, capsys):
    _which(monkeypatch, {"cmake", "ninja", "patch", "nvcc"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)
    monkeypatch.setattr(
        build_all.build_gunrock, "build", lambda args: calls.append(f"gunrock:{args.backend}") or 0
    )
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main([])
    assert rc == 0
    assert calls == ["spla", "gunrock:nvidia", "lagraph"]


def test_build_all_skips_gunrock_without_toolkit(monkeypatch, capsys):
    _which(monkeypatch, {"cmake", "ninja", "patch"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)
    monkeypatch.setattr(build_all.build_gunrock, "build", lambda args: calls.append("gunrock") or 0)
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main([])
    assert rc == 0
    assert calls == ["spla", "lagraph"]
    assert "skipping" in capsys.readouterr().out


def test_build_all_tool_filter(monkeypatch):
    _which(monkeypatch, {"cmake", "ninja", "patch", "nvcc"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)
    monkeypatch.setattr(build_all.build_gunrock, "build", lambda args: calls.append("gunrock") or 0)
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main(["--tool", "spla"])
    assert rc == 0
    assert calls == ["spla"]


def test_build_all_dual_backend_builds_both(monkeypatch):
    # Both toolkits present (as on the self-hosted runner): gunrock is built
    # for EACH backend, into its own build dir.
    _which(monkeypatch, {"cmake", "ninja", "patch", "nvcc", "hipcc"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)
    monkeypatch.setattr(
        build_all.build_gunrock, "build", lambda args: calls.append(f"gunrock:{args.backend}") or 0
    )
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main([])
    assert rc == 0
    assert calls == ["spla", "gunrock:nvidia", "gunrock:amd", "lagraph"]


def test_build_all_backend_filter_with_both_toolkits(monkeypatch):
    _which(monkeypatch, {"cmake", "ninja", "patch", "nvcc", "hipcc"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)
    monkeypatch.setattr(
        build_all.build_gunrock, "build", lambda args: calls.append(f"gunrock:{args.backend}") or 0
    )
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main(["--backend", "amd"])
    assert rc == 0
    assert calls == ["spla", "gunrock:amd", "lagraph"]


def test_build_all_preflight_failure(monkeypatch, capsys):
    _which(monkeypatch, {"cmake"})  # ninja missing
    with pytest.raises(SystemExit) as exc:
        build_all.main([])
    assert exc.value.code == 1
    assert "ninja" in capsys.readouterr().out


# --- GraphBLAS configure ------------------------------------------------------


def test_build_graphblas_configures_compact(monkeypatch, tmp_path):
    # GRAPHBLAS_COMPACT=ON skips the ~2200 FactoryKernels compile units
    # (safe for our benchmarks: standard JIT-able semirings only).
    out = tmp_path / "graphblas"
    state = {"built": False}

    def fake_exists(p):
        p = str(p)
        if p.endswith("Include"):
            return True  # already cloned -> skip the clone
        if p.endswith("libgraphblas.so"):
            return state["built"]
        if p.startswith(str(out)):
            return False  # nothing else exists yet (makedirs creates it)
        return True

    calls = []

    def fake_check_call(cmd, **kw):
        calls.append(list(cmd))
        if cmd[0] == "make":
            state["built"] = True

    monkeypatch.setattr(build_lagraph.os.path, "exists", fake_exists)
    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    cmake_calls = [c for c in calls if c[0] == "cmake"]
    assert cmake_calls == [["cmake", "..", "-DGRAPHBLAS_COMPACT=ON"]]
