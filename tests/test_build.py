"""Unit tests for build automation (backend/arch detection, build dir, preflight)."""

import os
import shutil
import subprocess
import tarfile
import urllib.error
from pathlib import Path

import pytest

from graphbench import build_all, build_gunrock, build_lagraph, build_spla, config, preflight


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


def test_detect_hip_arch_letter_suffix(monkeypatch):
    # Letter-suffixed gfx targets (gfx90a on MI100/MI200, gfx90c on MI250)
    # must match too -- the old \bgfx\d+\b pattern required a digit at the
    # end, so detection failed on those hosts.
    rocminfo = (
        "ROCm software version = 6.2.0\n"
        "Agent 1\n\n  Name:                    gfx90a\n"
        "  Target:                    gfx90a\n"
    )
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: rocminfo)
    assert build_gunrock.detect_hip_arch() == "gfx90a"
    rocminfo = (
        "ROCm software version = 6.4.0\n"
        "Agent 1\n\n  Name:                    gfx90c\n"
        "  Target:                    gfx90c\n"
    )
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: rocminfo)
    assert build_gunrock.detect_hip_arch() == "gfx90c"


def test_detect_hip_arch_unavailable(monkeypatch):
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: None)
    assert build_gunrock.detect_hip_arch() is None


def test_resolve_arch_explicit_wins(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: ["61"])
    assert build_gunrock.resolve_arch("nvidia", "80") == "80"
    assert "Auto-detected" not in capsys.readouterr().out


def test_resolve_arch_auto(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: ["61"])
    assert build_gunrock.resolve_arch("nvidia", None) == "61"
    assert "Auto-detected" in capsys.readouterr().out


def test_resolve_arch_fails_when_detection_fails(monkeypatch):
    # No explicit --arch and detection impossible -> fail with an actionable
    # error (a guessed arch compiles but cannot run on a newer GPU, e.g.
    # Blackwell sm_121, so the old silent fallback was a trap).
    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: [])
    with pytest.raises(build_gunrock.ArchDetectionError) as exc:
        build_gunrock.resolve_arch("nvidia", None)
    msg = str(exc.value)
    assert "--arch" in msg
    assert "121" in msg  # concrete Blackwell example
    assert "gfx90a" in msg  # concrete AMD example
    monkeypatch.setattr(build_gunrock, "detect_hip_archs", lambda: [])
    with pytest.raises(build_gunrock.ArchDetectionError):
        build_gunrock.resolve_arch("amd", None)


def test_resolve_arch_explicit_wins_when_detection_fails(monkeypatch):
    # An explicit --arch always wins, even when auto-detection is impossible.
    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: [])
    assert build_gunrock.resolve_arch("nvidia", "121") == "121"
    monkeypatch.setattr(build_gunrock, "detect_hip_archs", lambda: [])
    assert build_gunrock.resolve_arch("amd", "gfx90a") == "gfx90a"


def test_resolve_arch_detects_once(monkeypatch):
    # The detector must run exactly once (nvidia-smi / rocminfo are not
    # free): the old code ran it twice -- singular for the value, plural for
    # the multi-arch warning.
    calls = []

    def fake_archs():
        calls.append(1)
        return ["86"]

    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", fake_archs)
    assert build_gunrock.resolve_arch("nvidia", None) == "86"
    assert calls == [1]


def test_detect_cuda_archs_distinct_sorted(monkeypatch):
    # Duplicate GPUs collapse; the sort is numeric (10.0 > 9.0), not
    # lexicographic.
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: "6.1\n8.6\n6.1\n9.0\n10.0\n")
    assert build_gunrock.detect_cuda_archs() == ["61", "86", "90", "100"]
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: None)
    assert build_gunrock.detect_cuda_archs() == []


def test_detect_hip_archs_distinct_first_seen(monkeypatch):
    rocminfo = (
        "Agent 1\n  Name: gfx1031\n  Target: gfx1031\n"
        "Agent 2\n  Name: gfx90a\n  Target: gfx90a\n"
        "Agent 3\n  Name: gfx1031\n  Target: gfx1031\n"
    )
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: rocminfo)
    assert build_gunrock.detect_hip_archs() == ["gfx1031", "gfx90a"]
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: None)
    assert build_gunrock.detect_hip_archs() == []


def test_resolve_arch_multi_arch_warns_nvidia(monkeypatch, capsys):
    # A host with GPUs of different compute capabilities: the build targets
    # the highest only, and the warning names the consequence (runtime
    # 'no kernel image' on the other GPU) and the fix (--arch "61;86").
    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: ["61", "86"])
    assert build_gunrock.resolve_arch("nvidia", None) == "86"
    out = capsys.readouterr().out
    assert "warning" in out
    assert "61, 86" in out
    assert '--arch "61;86"' in out
    assert "no kernel image" in out


def test_resolve_arch_multi_arch_warns_amd(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_hip_archs", lambda: ["gfx1031", "gfx90a"])
    assert build_gunrock.resolve_arch("amd", None) == "gfx1031"
    out = capsys.readouterr().out
    assert "warning" in out
    assert "gfx1031, gfx90a" in out
    assert '--arch "gfx1031;gfx90a"' in out


def test_resolve_arch_single_arch_no_warning(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: ["86"])
    assert build_gunrock.resolve_arch("nvidia", None) == "86"
    assert "warning" not in capsys.readouterr().out


def test_build_fails_before_cmake_when_arch_undetected(monkeypatch, capsys, tmp_path):
    # build() converts the detection failure into a clean error BEFORE
    # invoking CMake (no guessed-arch build that later fails at runtime).
    from types import SimpleNamespace

    gunrock = tmp_path / "gunrock"
    gunrock.mkdir()
    (gunrock / "CMakeLists.txt").touch()
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", gunrock)
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(build_gunrock, "apply_patches", lambda: 0)
    monkeypatch.setattr(build_gunrock, "_apply_msvc_stdcxxfs_patch", lambda: 0)
    monkeypatch.setattr(build_gunrock.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: [])

    def no_cmake(*args, **kwargs):
        raise AssertionError("cmake must not be invoked when the arch is undetected")

    monkeypatch.setattr(build_gunrock, "_run_streaming", no_cmake)
    args = SimpleNamespace(
        backend="nvidia",
        arch=None,
        cc=None,
        cxx=None,
        cudacxx=None,
        tests=None,
        extra_cmake=[],
        j=4,
    )
    assert build_gunrock.build(args) == 1
    out = capsys.readouterr().out
    assert "error" in out
    assert "--arch" in out


# --- uninitialized submodule (empty deps/<tool> dir) --------------------------


def test_build_gunrock_uninitialized_submodule_clear_error(monkeypatch, capsys, tmp_path):
    # deps/gunrock is an empty dir (uninitialized submodule): a clear
    # "initialize the submodule" error, not a CMake mystery.
    from types import SimpleNamespace

    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", tmp_path / "gunrock")  # absent

    def no_cmake(*args, **kwargs):
        raise AssertionError("cmake must not be invoked without a checkout")

    monkeypatch.setattr(build_gunrock, "_run_streaming", no_cmake)
    args = SimpleNamespace(
        backend="nvidia",
        arch="61",
        cc=None,
        cxx=None,
        cudacxx=None,
        tests=None,
        extra_cmake=[],
        j=4,
    )
    assert build_gunrock.build(args) == 1
    out = capsys.readouterr().out
    assert "git submodule update --init deps/gunrock" in out


def test_build_spla_uninitialized_submodule_clear_error(monkeypatch, capsys, tmp_path):
    from types import SimpleNamespace

    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(build_spla, "SPLA_PATH", tmp_path / "spla")  # absent

    def no_cmake(*args, **kwargs):
        raise AssertionError("cmake must not be invoked without a checkout")

    monkeypatch.setattr(build_spla.subprocess, "check_call", no_cmake)
    assert build_spla.build(SimpleNamespace(j=4)) == 1
    out = capsys.readouterr().out
    assert "git submodule update --init deps/spla" in out


def test_build_lagraph_uninitialized_submodule_clear_error(tmp_path):
    # An uninitialized submodule is an EXISTING empty dir: the plain
    # "path does not exist" check passes, so the CMakeLists.txt check must
    # catch it with the obvious cause -- as a SystemExit (clean one-line
    # error on the direct CLI path), not a bare Exception (traceback).
    lg = tmp_path / "lagraph"
    lg.mkdir()
    with pytest.raises(SystemExit) as exc:
        build_lagraph.main(["--lg", str(lg)])
    assert "error:" in str(exc.value)
    assert "git submodule update --init deps/lagraph" in str(exc.value)


# --- gunrock configure/build failure diagnostics ------------------------------


def _gunrock_args(backend="nvidia", **over):
    from types import SimpleNamespace

    ns = dict(
        backend=backend,
        arch=None,
        cc=None,
        cxx=None,
        cudacxx=None,
        tests=None,
        extra_cmake=[],
        j=4,
        rocm_ref=None,
    )
    ns.update(over)
    return SimpleNamespace(**ns)


def _stub_gunrock_checkout(monkeypatch, tmp_path, backend):
    gunrock = tmp_path / "gunrock"
    gunrock.mkdir()
    (gunrock / "CMakeLists.txt").touch()
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", gunrock)
    monkeypatch.setattr(preflight, "check_tools", lambda tools: None)
    monkeypatch.setattr(build_gunrock, "apply_patches", lambda: 0)
    monkeypatch.setattr(build_gunrock, "_apply_msvc_stdcxxfs_patch", lambda: 0)
    monkeypatch.setattr(build_gunrock, "_apply_rocm_ref_patch", lambda: 0)
    monkeypatch.setattr(build_gunrock.platform, "system", lambda: "Linux")
    if backend == "nvidia":
        monkeypatch.setattr(build_gunrock, "_check_cuda_host_compat", lambda env: 0)
        monkeypatch.setattr(build_gunrock, "detect_cuda_archs", lambda: ["86"])
    else:
        monkeypatch.setattr(build_gunrock, "_add_rocm_to_prefix_path", lambda env: None)
        monkeypatch.setattr(build_gunrock, "resolve_rocm_ref", lambda args: None)
        monkeypatch.setattr(build_gunrock, "detect_hip_archs", lambda: ["gfx90a"])


def test_run_streaming_streams_and_keeps_tail(monkeypatch, capsys):
    rc, tail = build_gunrock._run_streaming(
        ["sh", "-c", "echo one; echo two; echo three; exit 3"], dict(os.environ)
    )
    assert rc == 3
    assert tail == ["one", "two", "three"]
    assert "one\ntwo\nthree\n" in capsys.readouterr().out


def test_build_gunrock_configure_failure_reports_stage_and_hint(monkeypatch, capsys, tmp_path):
    # A configure failure (e.g. the AMD rocm-libraries fetch dies on the
    # network) is reported as CONFIGURE, with the tail of the output and a
    # backend-specific hint -- not the old generic "Failed to build gunrock".
    _stub_gunrock_checkout(monkeypatch, tmp_path, "amd")

    def fail_configure(cmd, env, tail=40):
        return 1, [
            "CMake Error at cmake/GitCheckout.cmake:42 (message):",
            "fatal: unable to access 'https://github.com/ROCm/rocm-libraries/'",
        ]

    monkeypatch.setattr(build_gunrock, "_run_streaming", fail_configure)
    assert build_gunrock.build(_gunrock_args("amd")) == 1
    out = capsys.readouterr().out
    assert "CMake configure failed" in out
    assert "fatal: unable to access" in out  # the tail is printed
    assert "rocm-libraries" in out  # the AMD fetch hint


def test_build_gunrock_build_failure_reports_stage(monkeypatch, capsys, tmp_path):
    # A compile/link failure is reported as BUILD (configure succeeded),
    # with the tail and the OOM/-j hint.
    _stub_gunrock_checkout(monkeypatch, tmp_path, "nvidia")
    stages = []

    def fake_run(cmd, env, tail=40):
        stages.append("build" if cmd[1] == "--build" else "configure")
        if cmd[1] == "--build":
            return 1, ["cc1plus: fatal error: Killed signal terminated program cc1plus"]
        return 0, []

    monkeypatch.setattr(build_gunrock, "_run_streaming", fake_run)
    assert build_gunrock.build(_gunrock_args("nvidia")) == 1
    out = capsys.readouterr().out
    assert stages == ["configure", "build"]
    assert "build failed" in out
    assert "configure failed" not in out
    assert "Killed signal" in out  # the tail is printed
    assert "lower -j" in out  # the OOM hint


def test_build_gunrock_success_runs_both_stages(monkeypatch, tmp_path):
    _stub_gunrock_checkout(monkeypatch, tmp_path, "nvidia")
    cmds = []

    def fake_run(cmd, env, tail=40):
        cmds.append(cmd)
        return 0, []

    monkeypatch.setattr(build_gunrock, "_run_streaming", fake_run)
    assert build_gunrock.build(_gunrock_args("nvidia")) == 0
    assert len(cmds) == 2
    assert cmds[0][0] == "cmake" and "-B" in cmds[0]  # configure
    assert cmds[1][1] == "--build"  # build


# --- build dir naming (A2 fix) ----------------------------------------------


def test_gunrock_build_dir_per_backend():
    assert build_gunrock.build_dir("nvidia") == config.DEPS / "gunrock" / "build-nvidia"
    assert build_gunrock.build_dir("amd") == config.DEPS / "gunrock" / "build-amd"


# --- preflight ----------------------------------------------------------------


def test_preflight_missing_lists_tools(monkeypatch, capsys):
    _which(monkeypatch, set())
    with pytest.raises(SystemExit) as exc:
        preflight.check_tools({"make": "build", "cmake": "configure"})
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "make" in out and "cmake" in out
    assert "build" in out


def test_preflight_all_present(monkeypatch):
    _which(monkeypatch, {"make", "cmake"})
    preflight.check_tools({"make": "build", "cmake": "configure"})  # no exit


def test_preflight_partial(monkeypatch):
    _which(monkeypatch, {"cmake"})
    miss = preflight.missing({"make": "build", "cmake": "configure"})
    assert miss == {"make": "build"}


def test_check_jobs_warns_on_absurd_j(monkeypatch, capsys):
    # An absurd -j (thousands of compiler processes) risks an OOM-killed
    # build with a confusing 'Killed' error: warn before the build starts.
    monkeypatch.setattr(preflight, "_jobs_warned", False)
    monkeypatch.setattr(preflight.os, "cpu_count", lambda: 16)
    preflight.check_jobs(10000)
    out = capsys.readouterr().out
    assert "warning" in out
    assert "10000" in out
    assert "16 logical CPUs" in out


def test_check_jobs_quiet_within_limit(monkeypatch, capsys):
    # Reasonable values (up to max(32, 2*ncpu)) are not nagged about.
    monkeypatch.setattr(preflight, "_jobs_warned", False)
    monkeypatch.setattr(preflight.os, "cpu_count", lambda: 16)
    preflight.check_jobs(32)  # == limit
    preflight.check_jobs(16)  # == nproc (the default)
    assert capsys.readouterr().out == ""


def test_check_jobs_warns_once_per_process(monkeypatch, capsys):
    # Orchestrated paths check the same -j more than once (top level +
    # the lagraph subcommand); the user sees the warning once.
    monkeypatch.setattr(preflight, "_jobs_warned", False)
    monkeypatch.setattr(preflight.os, "cpu_count", lambda: 16)
    preflight.check_jobs(10000)
    preflight.check_jobs(10000)
    assert capsys.readouterr().out.count("warning") == 1


def test_build_all_warns_on_absurd_j(monkeypatch, capsys):
    # The warning fires at the CLI entry point, before any build starts.
    _which(monkeypatch, {"cmake", "patch"})
    monkeypatch.setattr(preflight, "_jobs_warned", False)
    monkeypatch.setattr(preflight.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: 0)
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: None)
    build_all.main(["--j", "10000"])
    assert "warning: -j 10000" in capsys.readouterr().out


def test_default_jobs_tracks_cpu_count(monkeypatch):
    # Default build jobs track the CPU count (nproc); fall back to 4 when the
    # count is undeterminable.
    monkeypatch.setattr(config.os, "cpu_count", lambda: 16)
    assert config.default_jobs() == 16
    monkeypatch.setattr(config.os, "cpu_count", lambda: 1)
    assert config.default_jobs() == 1
    monkeypatch.setattr(config.os, "cpu_count", lambda: None)
    assert config.default_jobs() == 4


# --- toolchain preflight (CUDA/host-compiler, ROCm prefix) --------------------


def _run_cmd_by_tool(monkeypatch, mapping):
    """Mock _run_cmd to return mapping[cmd[0]] (None when the tool is absent)."""
    monkeypatch.setattr(build_gunrock, "_run_cmd", lambda cmd: mapping.get(cmd[0]))


def _linux_x86_64(monkeypatch):
    """Force the platform to Linux x86_64 so the GCC-table tests are
    independent of the host running them (the check is platform-gated)."""
    monkeypatch.setattr(build_gunrock.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build_gunrock.platform, "machine", lambda: "x86_64")


def _fake_rocm(tmp_path, with_config=True):
    """Create a minimal <tmp>/rocm layout; return the rocm root Path."""
    rocm = tmp_path / "rocm"
    (rocm / "bin").mkdir(parents=True)
    (rocm / "bin" / "hipcc").write_text("#!/bin/sh\n")
    if with_config:
        (rocm / "lib" / "cmake" / "hip").mkdir(parents=True)
        (rocm / "lib" / "cmake" / "hip" / "hip-config.cmake").write_text("# fake")
    return rocm


def test_detect_rocm_root(monkeypatch, tmp_path):
    rocm = _fake_rocm(tmp_path)
    monkeypatch.setattr(
        shutil, "which", lambda t: str(rocm / "bin" / "hipcc") if t == "hipcc" else None
    )
    assert build_gunrock.detect_rocm_root() == os.path.realpath(str(rocm))


def test_detect_rocm_root_no_config(monkeypatch, tmp_path):
    # hipcc present but no hip-config.cmake under the derived root -> not trusted.
    rocm = _fake_rocm(tmp_path, with_config=False)
    monkeypatch.setattr(
        shutil, "which", lambda t: str(rocm / "bin" / "hipcc") if t == "hipcc" else None
    )
    assert build_gunrock.detect_rocm_root() is None


def test_detect_rocm_root_not_on_path(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda t: None)
    assert build_gunrock.detect_rocm_root() is None


# --- ROCm release-version detection + rocm-libraries ref ----------------------


def _fake_rocm_versioned(tmp_path, dirname, version=None):
    """A <tmp>/<dirname> ROCm layout; optionally write .info/version."""
    rocm = tmp_path / dirname
    (rocm / "bin").mkdir(parents=True)
    (rocm / "bin" / "hipcc").write_text("#!/bin/sh\n")
    (rocm / "lib" / "cmake" / "hip").mkdir(parents=True)
    (rocm / "lib" / "cmake" / "hip" / "hip-config.cmake").write_text("# fake")
    if version is not None:
        (rocm / ".info").mkdir(parents=True)
        (rocm / ".info" / "version").write_text(version + "\n")
    return rocm


def test_detect_rocm_version_from_info_file(monkeypatch, tmp_path):
    rocm = _fake_rocm_versioned(tmp_path, "rocm", version="7.2.4")
    monkeypatch.setattr(
        shutil, "which", lambda t: str(rocm / "bin" / "hipcc") if t == "hipcc" else None
    )
    assert build_gunrock.detect_rocm_version() == "7.2.4"


def test_detect_rocm_version_from_dir_name(monkeypatch, tmp_path):
    # No .info/version, but a versioned install dir name -> parsed from the path.
    rocm = _fake_rocm_versioned(tmp_path, "rocm-6.4.2", version=None)
    monkeypatch.setattr(
        shutil, "which", lambda t: str(rocm / "bin" / "hipcc") if t == "hipcc" else None
    )
    assert build_gunrock.detect_rocm_version() == "6.4.2"


def test_detect_rocm_version_info_file_wins_over_dir_name(monkeypatch, tmp_path):
    # .info/version is authoritative even when the dir name disagrees.
    rocm = _fake_rocm_versioned(tmp_path, "rocm-9.9.9", version="7.2.4")
    monkeypatch.setattr(
        shutil, "which", lambda t: str(rocm / "bin" / "hipcc") if t == "hipcc" else None
    )
    assert build_gunrock.detect_rocm_version() == "7.2.4"


def test_detect_rocm_version_ignores_malformed_info_file(monkeypatch, tmp_path):
    # A non-numeric .info/version falls back to the dir name (or None).
    rocm = _fake_rocm_versioned(tmp_path, "rocm", version="not-a-version")
    monkeypatch.setattr(
        shutil, "which", lambda t: str(rocm / "bin" / "hipcc") if t == "hipcc" else None
    )
    assert build_gunrock.detect_rocm_version() is None


def test_detect_rocm_version_none_without_rocm(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda t: None)
    assert build_gunrock.detect_rocm_version() is None


def _ns(extra_cmake=None, rocm_ref=None):
    from types import SimpleNamespace

    return SimpleNamespace(extra_cmake=extra_cmake or [], rocm_ref=rocm_ref)


def test_resolve_rocm_ref_auto_detect(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_rocm_version", lambda: "7.2.4")
    assert build_gunrock.resolve_rocm_ref(_ns()) == "rocm-7.2.4"
    assert "Auto-detected ROCm 7.2.4" in capsys.readouterr().out


def test_resolve_rocm_ref_explicit_flag_wins(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_rocm_version", lambda: "7.2.4")
    assert build_gunrock.resolve_rocm_ref(_ns(rocm_ref="rocm-7.0.1")) == "rocm-7.0.1"
    # The explicit flag suppresses the auto-detect message.
    assert "Auto-detected" not in capsys.readouterr().out


def test_resolve_rocm_ref_extra_cmake_wins(monkeypatch):
    # An explicit -DROCM_LIBRARIES_REF already in extra_cmake is respected as-is
    # (resolve returns None so build() does not append a duplicate).
    monkeypatch.setattr(build_gunrock, "detect_rocm_version", lambda: "7.2.4")
    assert (
        build_gunrock.resolve_rocm_ref(_ns(extra_cmake=["-DROCM_LIBRARIES_REF=rocm-7.1.1"])) is None
    )


def test_resolve_rocm_ref_non7x_warns(monkeypatch, capsys):
    # rocm-libraries only publishes rocm-7.x tags; a 6.x install still yields
    # rocm-<ver> (closest intent) but with a warning that the tag may not exist.
    monkeypatch.setattr(build_gunrock, "detect_rocm_version", lambda: "6.4.2")
    assert build_gunrock.resolve_rocm_ref(_ns()) == "rocm-6.4.2"
    assert "may not exist" in capsys.readouterr().out


def test_resolve_rocm_ref_undetected_warns(monkeypatch, capsys):
    monkeypatch.setattr(build_gunrock, "detect_rocm_version", lambda: None)
    assert build_gunrock.resolve_rocm_ref(_ns()) is None
    assert "could not auto-detect" in capsys.readouterr().out


def test_add_rocm_to_prefix_path_appends(monkeypatch, tmp_path, capsys):
    rocm = _fake_rocm(tmp_path)
    monkeypatch.setattr(
        shutil, "which", lambda t: str(rocm / "bin" / "hipcc") if t == "hipcc" else None
    )
    env = {"CMAKE_PREFIX_PATH": "/existing"}
    build_gunrock._add_rocm_to_prefix_path(env)
    assert env["CMAKE_PREFIX_PATH"] == f"/existing:{os.path.realpath(str(rocm))}"
    assert "ROCm root" in capsys.readouterr().out


def test_add_rocm_to_prefix_path_warns_when_undetected(monkeypatch, capsys):
    monkeypatch.setattr(shutil, "which", lambda t: None)
    env = {}
    build_gunrock._add_rocm_to_prefix_path(env)
    assert "CMAKE_PREFIX_PATH" not in env
    assert "warning" in capsys.readouterr().out


def test_max_supported_gcc_table():
    f = build_gunrock._max_supported_gcc
    assert f(11, 8) == 11
    assert f(12, 0) == 11
    assert f(12, 1) == 11
    assert f(12, 2) == 12
    assert f(12, 5) == 12
    assert f(12, 6) == 13
    assert f(12, 7) == 13
    assert f(12, 8) == 14
    assert f(13, 0) == 14


def test_cuda_host_compat_incompatible(monkeypatch, capsys):
    # CUDA 12.0 (max GCC 11) + system GCC 13 -> the exact failure we hit on the
    # runner; must fail fast with an actionable message, not 100 nvcc errors.
    _linux_x86_64(monkeypatch)
    _run_cmd_by_tool(
        monkeypatch,
        {
            "nvcc": "Cuda compilation tools, release 12.0, V12.0.140\n",
            "g++": "g++ (Ubuntu 13.3.0-6ubuntu2) 13.3.0\n",
        },
    )
    assert build_gunrock._check_cuda_host_compat({}) == 1
    out = capsys.readouterr().out
    assert "does not support host compiler" in out
    assert "GCC 13" in out


def test_cuda_host_compat_ok(monkeypatch):
    # CUDA 12.8 supports up to GCC 14, so GCC 13 is fine.
    _linux_x86_64(monkeypatch)
    _run_cmd_by_tool(
        monkeypatch,
        {
            "nvcc": "Cuda compilation tools, release 12.8, V12.8.93\n",
            "g++": "g++ (Ubuntu 13.3.0-6ubuntu2) 13.3.0\n",
        },
    )
    assert build_gunrock._check_cuda_host_compat({}) == 0


def test_cuda_host_compat_skip_no_nvcc(monkeypatch):
    _linux_x86_64(monkeypatch)
    _run_cmd_by_tool(monkeypatch, {})  # nvcc absent -> version undeterminable -> skip
    assert build_gunrock._check_cuda_host_compat({}) == 0


def test_cuda_host_compat_respects_cudacxx(monkeypatch):
    # Default g++ (13) is incompatible with CUDA 12.0, but an explicit
    # CUDAHOSTCXX pointing at g++-11 (GCC 11) is compatible.
    _linux_x86_64(monkeypatch)
    _run_cmd_by_tool(
        monkeypatch,
        {
            "nvcc": "Cuda compilation tools, release 12.0, V12.0.140\n",
            "g++": "g++ (Ubuntu 13.3.0) 13.3.0\n",
            "g++-11": "g++-11 (Ubuntu 11.4.0) 11.4.0\n",
        },
    )
    assert build_gunrock._check_cuda_host_compat({}) == 1
    assert build_gunrock._check_cuda_host_compat({"CUDAHOSTCXX": "g++-11"}) == 0


def test_cuda_host_compat_skipped_on_non_linux(monkeypatch, capsys):
    # The GCC table is Linux x86_64-only: on Windows (where nvcc uses MSVC as
    # the host compiler) a MinGW g++ on PATH must not trigger a spurious
    # failure, even though the same pair fails the table on Linux x86_64.
    monkeypatch.setattr(build_gunrock.platform, "system", lambda: "Windows")
    monkeypatch.setattr(build_gunrock.platform, "machine", lambda: "AMD64")
    _run_cmd_by_tool(
        monkeypatch,
        {
            "nvcc": "Cuda compilation tools, release 12.0, V12.0.140\n",
            "g++": "g++ (MinGW-W64 x86_64-posix-seh, built by Brecht Sanders) 13.2.0\n",
        },
    )
    assert build_gunrock._check_cuda_host_compat({}) == 0
    assert "skipping" in capsys.readouterr().out


def test_cuda_host_compat_skipped_on_non_x86_64(monkeypatch, capsys):
    # ARM (e.g. NVIDIA DGX Spark / Jetson): a vendor-supported GCC+CUDA pair
    # must not be rejected by the x86_64 table.
    monkeypatch.setattr(build_gunrock.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build_gunrock.platform, "machine", lambda: "aarch64")
    _run_cmd_by_tool(
        monkeypatch,
        {
            "nvcc": "Cuda compilation tools, release 12.0, V12.0.140\n",
            "g++": "g++ (Ubuntu 13.3.0-6ubuntu2) 13.3.0\n",
        },
    )
    assert build_gunrock._check_cuda_host_compat({}) == 0
    assert "skipping" in capsys.readouterr().out


def test_cuda_host_compat_skipped_for_msvc_host(monkeypatch, capsys):
    # MSVC (cl) as the effective host compiler: the GCC table is irrelevant,
    # so the check is skipped even on Linux x86_64 (_gcc_major never consulted).
    _linux_x86_64(monkeypatch)
    _run_cmd_by_tool(
        monkeypatch,
        {"nvcc": "Cuda compilation tools, release 12.0, V12.0.140\n"},
    )

    def no_gcc_major(compiler):
        raise AssertionError("_gcc_major must not be consulted for an MSVC host compiler")

    monkeypatch.setattr(build_gunrock, "_gcc_major", no_gcc_major)
    assert build_gunrock._check_cuda_host_compat({"CUDAHOSTCXX": "cl"}) == 0
    assert build_gunrock._check_cuda_host_compat({"CUDAHOSTCXX": "C:/msvc/bin/cl.exe"}) == 0
    assert "skipping" in capsys.readouterr().out


# --- bundled rocprim/hipcub version headers (AMD sparse-checkout) -------------


def test_ensure_rocm_version_headers_stub_single_integer(tmp_path):
    # config.hpp pulls in the version header but it is absent and no template
    # exists -> a minimal stub is generated. The version macro MUST be a single
    # integer token (the bundled config.hpp token-pastes it into an inline
    # namespace), never an arithmetic expression.
    externals = tmp_path / "externals"
    inc = (
        externals
        / "rocm_libraries-src"
        / "projects"
        / "rocprim"
        / "rocprim"
        / "include"
        / "rocprim"
    )
    inc.mkdir(parents=True)
    (inc / "config.hpp").write_text('#include "rocprim_version.hpp"\n')
    build_gunrock._ensure_rocm_version_headers(externals)
    ver = inc / "rocprim_version.hpp"
    assert ver.is_file()
    text = ver.read_text()
    assert "#define ROCPRIM_VERSION 300400" in text
    # The version line must be a bare integer, not an expression.
    ver_line = next(
        line for line in text.splitlines() if line.startswith("#define ROCPRIM_VERSION ")
    )
    assert "*" not in ver_line and "+" not in ver_line


def test_ensure_rocm_version_headers_renders_template(tmp_path):
    # A bundled .hpp.in template is present -> it is rendered with a
    # single-integer version (mirroring gunrock's rocthrust handling).
    externals = tmp_path / "externals"
    inc = externals / "x" / "hipcub" / "hipcub" / "include" / "hipcub"
    inc.mkdir(parents=True)
    (inc / "config.hpp").write_text('#include "hipcub_version.hpp"\n')
    (inc / "hipcub_version.hpp.in").write_text(
        "#define HIPCUB_VERSION @hipcub_VERSION_NUMBER@\n"
        "#define HIPCUB_VERSION_MAJOR @hipcub_VERSION_MAJOR@\n"
        "#define HIPCUB_CCCL_VERSION @HIPCUB_CCCL_VERSION_NUMBER@\n"
    )
    build_gunrock._ensure_rocm_version_headers(externals)
    text = (inc / "hipcub_version.hpp").read_text()
    assert "#define HIPCUB_VERSION 300400" in text
    assert "#define HIPCUB_VERSION_MAJOR 3" in text
    assert "#define HIPCUB_CCCL_VERSION 300003" in text
    assert "@" not in text  # every placeholder was substituted


def test_ensure_rocm_version_headers_stub_includes_cccl_for_hipcub(tmp_path):
    # The hipcub stub must also define HIPCUB_CCCL_VERSION (the develop
    # config.hpp references it); rocprim does not need it.
    externals = tmp_path / "externals"
    hinc = externals / "x" / "hipcub" / "hipcub" / "include" / "hipcub"
    rinc = externals / "y" / "rocprim" / "rocprim" / "include" / "rocprim"
    hinc.mkdir(parents=True)
    rinc.mkdir(parents=True)
    (hinc / "config.hpp").write_text('#include "hipcub_version.hpp"\n')
    (rinc / "config.hpp").write_text('#include "rocprim_version.hpp"\n')
    build_gunrock._ensure_rocm_version_headers(externals)
    assert "HIPCUB_CCCL_VERSION" in (hinc / "hipcub_version.hpp").read_text()
    assert "CCCL" not in (rinc / "rocprim_version.hpp").read_text()


def test_ensure_rocm_version_headers_noop_when_present(tmp_path):
    # The header already exists with a single-integer version (e.g. cache
    # restore or a prior run) -> left untouched.
    externals = tmp_path / "externals"
    inc = externals / "x" / "hipcub" / "hipcub" / "include" / "hipcub"
    inc.mkdir(parents=True)
    (inc / "config.hpp").write_text('#include "hipcub_version.hpp"\n')
    (inc / "hipcub_version.hpp").write_text("#define HIPCUB_VERSION 1\n")
    build_gunrock._ensure_rocm_version_headers(externals)
    assert (inc / "hipcub_version.hpp").read_text() == "#define HIPCUB_VERSION 1\n"


def test_ensure_rocm_version_headers_regenerates_stale_expression(tmp_path):
    # A stale header in the wrong (expression) format -- e.g. left in the
    # persistent runner workspace by an earlier system-copy run -- is detected
    # and regenerated as a single integer.
    externals = tmp_path / "externals"
    inc = externals / "x" / "rocprim" / "rocprim" / "include" / "rocprim"
    inc.mkdir(parents=True)
    (inc / "config.hpp").write_text('#include "rocprim_version.hpp"\n')
    (inc / "rocprim_version.hpp").write_text("#define ROCPRIM_VERSION 2 * 100000 + 13 * 100 + 1\n")
    build_gunrock._ensure_rocm_version_headers(externals)
    text = (inc / "rocprim_version.hpp").read_text()
    assert "#define ROCPRIM_VERSION 300400" in text
    assert "2 * 100000" not in text


def test_ensure_rocm_version_headers_ignores_unrelated_config(tmp_path):
    # A config.hpp that does NOT include the version header is ignored.
    externals = tmp_path / "externals"
    inc = externals / "x" / "rocprim" / "rocprim" / "include" / "rocprim"
    inc.mkdir(parents=True)
    (inc / "config.hpp").write_text("// no version include\n")
    build_gunrock._ensure_rocm_version_headers(externals)
    assert not (inc / "rocprim_version.hpp").exists()


# --- rocm-libraries ref pinning (AMD) ----------------------------------------


def test_apply_rocm_ref_patch_skips_when_marker_present(tmp_path, monkeypatch):
    # Idempotency: the CMake already carries the pinned-ref marker (e.g. a
    # persistent workspace from a prior run) -> the patch is not re-applied,
    # and the patch file is never even consulted.
    gunrock = tmp_path / "gunrock"
    cmake = gunrock / "cmake"
    cmake.mkdir(parents=True)
    cmake_file = cmake / "FetchThrustCUB.cmake"
    cmake_file.write_text('REF "${ROCM_LIBRARIES_REF}"\n')
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", gunrock)
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_REF_PATCH", tmp_path / "missing.patch")
    assert build_gunrock._apply_rocm_ref_patch() == 0
    assert cmake_file.read_text() == 'REF "${ROCM_LIBRARIES_REF}"\n'


def test_apply_rocm_ref_patch_skips_when_cmake_absent(tmp_path, monkeypatch):
    # No gunrock checkout (e.g. submodule not initialized) -> graceful no-op.
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", tmp_path / "gunrock")
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_REF_PATCH", tmp_path / "missing.patch")
    assert build_gunrock._apply_rocm_ref_patch() == 0


def test_apply_rocm_ref_patch_errors_when_patch_missing(tmp_path, monkeypatch, capsys):
    # The CMake needs the patch but the patch file is absent from the repo ->
    # fail loudly (return 1) rather than silently build against the wrong ref.
    gunrock = tmp_path / "gunrock"
    cmake = gunrock / "cmake"
    cmake.mkdir(parents=True)
    (cmake / "FetchThrustCUB.cmake").write_text("REF develop\n")
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", gunrock)
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_REF_PATCH", tmp_path / "missing.patch")
    assert build_gunrock._apply_rocm_ref_patch() == 1
    assert "patch not found" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("patch") is None, reason="patch(1) not available")
def test_apply_rocm_ref_patch_applies(tmp_path, monkeypatch):
    # A CMake still on 'develop' plus a present patch -> the patch is applied
    # and the pinned-ref marker appears (the 'develop' ref is gone).
    gunrock = tmp_path / "gunrock"
    cmake = gunrock / "cmake"
    cmake.mkdir(parents=True)
    cmake_file = cmake / "FetchThrustCUB.cmake"
    cmake_file.write_text("line1\nline2\n      REF develop\nline4\nline5\n")
    patch_file = tmp_path / "ref.patch"
    patch_file.write_text(
        "--- a/cmake/FetchThrustCUB.cmake\n"
        "+++ b/cmake/FetchThrustCUB.cmake\n"
        "@@ -3 +3 @@\n"
        "-      REF develop\n"
        '+      REF "${ROCM_LIBRARIES_REF}"\n'
    )
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", gunrock)
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_REF_PATCH", patch_file)
    assert build_gunrock._apply_rocm_ref_patch() == 0
    text = cmake_file.read_text()
    assert 'REF "${ROCM_LIBRARIES_REF}"' in text
    assert "REF develop" not in text


# --- rocthrust NV_IF_TARGET host/device dispatch fix (clang-based HIP) -------


def _nvif_libcxx(tmp_path):
    libcxx = (
        tmp_path
        / "gunrock"
        / "externals"
        / "rocm_libraries-src"
        / "projects"
        / "rocthrust"
        / "thrust"
        / "detail"
        / "config"
        / "libcxx.h"
    )
    libcxx.parent.mkdir(parents=True)
    return libcxx


def test_apply_rocm_nv_if_target_patch_skips_when_marker_present(tmp_path, monkeypatch):
    # Idempotency: libcxx.h already carries the dispatch-fix marker (e.g. a
    # persistent workspace from a prior run) -> the patch is not re-applied,
    # and the patch file is never even consulted.
    libcxx = _nvif_libcxx(tmp_path)
    libcxx.write_text("// HIP host/device dispatch fix.\n")
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", tmp_path / "gunrock")
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_NVIF_TARGET_PATCH", tmp_path / "missing.patch")
    assert build_gunrock._apply_rocm_nv_if_target_patch() == 0
    assert libcxx.read_text() == "// HIP host/device dispatch fix.\n"


def test_apply_rocm_nv_if_target_patch_skips_when_checkout_absent(tmp_path, monkeypatch):
    # No rocm-libraries sparse checkout (the find_package path) -> graceful no-op.
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", tmp_path / "gunrock")
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_NVIF_TARGET_PATCH", tmp_path / "missing.patch")
    assert build_gunrock._apply_rocm_nv_if_target_patch() == 0


def test_apply_rocm_nv_if_target_patch_errors_when_patch_missing(tmp_path, monkeypatch, capsys):
    # libcxx.h needs the patch but the patch file is absent from the repo ->
    # fail loudly (return 1) rather than silently build against the broken dispatch.
    libcxx = _nvif_libcxx(tmp_path)
    libcxx.write_text("#include <cuda/std/version>\n")
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", tmp_path / "gunrock")
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_NVIF_TARGET_PATCH", tmp_path / "missing.patch")
    assert build_gunrock._apply_rocm_nv_if_target_patch() == 1
    assert "patch not found" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("patch") is None, reason="patch(1) not available")
def test_apply_rocm_nv_if_target_patch_applies(tmp_path, monkeypatch):
    # A libcxx.h without the marker plus a present patch -> the patch is applied
    # and the dispatch-fix marker appears.
    libcxx = _nvif_libcxx(tmp_path)
    libcxx.write_text("line1\nline2\nline3\n")
    patch_file = tmp_path / "nvif.patch"
    patch_file.write_text(
        "--- a/projects/rocthrust/thrust/detail/config/libcxx.h\n"
        "+++ b/projects/rocthrust/thrust/detail/config/libcxx.h\n"
        "@@ -1,3 +1,4 @@\n"
        " line1\n"
        " line2\n"
        " line3\n"
        "+// HIP host/device dispatch fix.\n"
    )
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", tmp_path / "gunrock")
    monkeypatch.setattr(build_gunrock, "GUNROCK_ROCM_NVIF_TARGET_PATCH", patch_file)
    assert build_gunrock._apply_rocm_nv_if_target_patch() == 0
    assert "HIP host/device dispatch fix." in libcxx.read_text()


# --- stale build-dir purge (persistent workspace + toolchain change) ---------


def test_purge_stale_build_dir_deletes_cache_when_compiler_missing(tmp_path):
    # A persistent-workspace build dir whose cached compiler was removed by a
    # toolchain upgrade (e.g. ROCm 6.4.2 -> 7.2.4) has its stale cache
    # deleted so CMake reconfigures against the current toolchain; the rest
    # of the build dir is left intact.
    bdir = tmp_path / "build-amd"
    bdir.mkdir()
    (bdir / "CMakeCache.txt").write_text(
        "CMAKE_HIP_COMPILER:FILEPATH=/nonexistent/rocm-6.4.2/lib/llvm/bin/clang++\n"
        "CMAKE_HIP_ARCHITECTURES:UNINITIALIZED=gfx1031\n"
    )
    (bdir / "artifact.o").write_text("x")
    build_gunrock._purge_stale_build_dir(bdir, "amd")
    assert not (bdir / "CMakeCache.txt").exists()
    assert (bdir / "artifact.o").is_file()


def test_purge_stale_build_dir_keeps_when_compiler_exists(tmp_path):
    # The cached compiler still exists -> the build dir is left intact (a
    # normal incremental build).
    bdir = tmp_path / "build-amd"
    bdir.mkdir()
    fake_compiler = tmp_path / "clang++"
    fake_compiler.write_text("#!/bin/sh\n")
    (bdir / "CMakeCache.txt").write_text(f"CMAKE_HIP_COMPILER:FILEPATH={fake_compiler}\n")
    (bdir / "artifact.o").write_text("x")
    build_gunrock._purge_stale_build_dir(bdir, "amd")
    assert bdir.is_dir()
    assert (bdir / "artifact.o").is_file()


def test_purge_stale_build_dir_noop_when_absent(tmp_path):
    # No build dir (fresh checkout) -> graceful no-op, no exception.
    build_gunrock._purge_stale_build_dir(tmp_path / "build-amd", "amd")


def test_purge_stale_build_dir_nvidia_uses_cuda_compiler(tmp_path):
    # The nvidia backend keys off CMAKE_CUDA_COMPILER, not CMAKE_HIP_COMPILER.
    bdir = tmp_path / "build-nvidia"
    bdir.mkdir()
    (bdir / "CMakeCache.txt").write_text(
        "CMAKE_CUDA_COMPILER:FILEPATH=/nonexistent/cuda/bin/nvcc\n"
    )
    build_gunrock._purge_stale_build_dir(bdir, "nvidia")
    assert not (bdir / "CMakeCache.txt").exists()


# --- stale CMake cache: moved source dir (shared helper) ----------------------


def test_purge_stale_cache_deletes_cache_on_source_mismatch(tmp_path):
    # A relocated checkout leaves CMAKE_HOME_DIRECTORY pointing at the old
    # path: delete the cache (CMakeCache.txt + CMakeFiles/) so CMake
    # reconfigures instead of failing cryptically -- but keep the rest of
    # the build dir, including git-tracked files (the GraphBLAS build dir
    # holds a tracked build/.gitignore placeholder).
    bdir = tmp_path / "build"
    bdir.mkdir()
    (bdir / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:PATH={tmp_path}/old-location\n")
    (bdir / "CMakeFiles").mkdir()
    (bdir / "CMakeFiles" / "CMakeCXXCompiler.cmake").write_text("x")
    (bdir / ".gitignore").write_text("*")  # the tracked placeholder
    (bdir / "artifact.o").write_text("x")
    preflight.purge_stale_cmake_cache(bdir, tmp_path / "new-location")
    assert not (bdir / "CMakeCache.txt").exists()
    assert not (bdir / "CMakeFiles").exists()
    assert (bdir / ".gitignore").is_file()  # tracked content survives
    assert (bdir / "artifact.o").is_file()


def test_purge_stale_cache_keeps_matching_source(tmp_path):
    bdir = tmp_path / "build"
    bdir.mkdir()
    (bdir / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:PATH={tmp_path / 'src'}\n")
    (bdir / "artifact.o").write_text("x")
    preflight.purge_stale_cmake_cache(bdir, tmp_path / "src")
    assert (bdir / "artifact.o").is_file()


def test_purge_stale_cache_relative_source_matches_absolute(tmp_path, monkeypatch):
    # Callers may pass a relative source dir; CMake records an absolute path.
    # Compared after abspath, they must match (no spurious wipe).
    src = tmp_path / "src"
    bdir = src / "build"
    bdir.mkdir(parents=True)
    (bdir / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:PATH={src}\n")
    (bdir / "artifact.o").write_text("x")
    monkeypatch.chdir(tmp_path)
    preflight.purge_stale_cmake_cache("src/build", "src")
    assert (bdir / "artifact.o").is_file()


def test_purge_stale_cache_noop_without_cache(tmp_path):
    preflight.purge_stale_cmake_cache(tmp_path / "build", tmp_path / "src")


def test_purge_stale_cache_noop_without_home_directory(tmp_path):
    # Ancient CMake caches lack CMAKE_HOME_DIRECTORY: with no compiler key
    # asked for, there is nothing to compare -- no deletion.
    bdir = tmp_path / "build"
    bdir.mkdir()
    (bdir / "CMakeCache.txt").write_text("CMAKE_SYSTEM_NAME:INTERNAL=Linux\n")
    (bdir / "CMakeFiles").mkdir()
    (bdir / "CMakeFiles" / "CMakeCXXCompiler.cmake").write_text("x")
    (bdir / "artifact.o").write_text("x")
    preflight.purge_stale_cmake_cache(bdir, tmp_path / "src")
    assert (bdir / "CMakeCache.txt").is_file()
    assert (bdir / "CMakeFiles" / "CMakeCXXCompiler.cmake").is_file()
    assert (bdir / "artifact.o").is_file()


def test_purge_gunrock_deletes_cache_on_source_mismatch(tmp_path, monkeypatch):
    # The gunrock wrapper now also detects a moved source dir (previously it
    # only checked the cached compiler).
    gunrock = tmp_path / "gunrock"
    gunrock.mkdir()
    bdir = tmp_path / "build-amd"
    bdir.mkdir()
    (bdir / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:PATH={tmp_path}/old-gunrock\n")
    (bdir / "artifact.o").write_text("x")
    monkeypatch.setattr(build_gunrock, "GUNROCK_PATH", gunrock)
    build_gunrock._purge_stale_build_dir(bdir, "amd")
    assert not (bdir / "CMakeCache.txt").exists()
    assert (bdir / "artifact.o").is_file()


def test_build_lagraph_deletes_stale_cache(tmp_path, monkeypatch, capsys):
    # A relocated lagraph checkout (stale CMAKE_HOME_DIRECTORY) has its cache
    # deleted before CMake runs, instead of failing with a cryptic cache error.
    root = tmp_path / "lagraph"
    root.mkdir()
    (root / "CMakeLists.txt").touch()
    bdir = root / "build_git"
    bdir.mkdir()
    (bdir / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:PATH={tmp_path}/old-lagraph\n")
    calls = []

    def fake_check_call(cmd, **kw):
        calls.append(cmd)
        if cmd[0] == "cmake" and cmd[1] == "--build":
            targets = bdir / "src" / "benchmark"
            targets.mkdir(parents=True, exist_ok=True)
            for t in build_lagraph.LAGRAPH_TARGETS:
                (targets / t).write_text("x")

    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(build_lagraph, "_stage_dlls_for_demos", lambda *a: None)
    build_lagraph.build_lagraph(
        str(tmp_path / "gb" / "Include"),
        str(tmp_path / "gb" / "libgraphblas.so"),
        str(root),
        {},
        4,
        "git",
        False,
    )
    assert not (bdir / "CMakeCache.txt").exists()  # deleted
    assert any(c[0] == "cmake" and c[1] == "--build" for c in calls)
    assert "stale CMake cache" in capsys.readouterr().out


def test_build_graphblas_deletes_stale_cache(tmp_path, monkeypatch, capsys):
    # Same protection for the GraphBLAS build dir: a relocated source dir is
    # detected via CMAKE_HOME_DIRECTORY and the stale cache is deleted (the
    # tracked build/.gitignore placeholder survives).
    out = tmp_path / "graphblas"
    (out / "Include").mkdir(parents=True)
    gb_build = out / "build"
    gb_build.mkdir()
    (gb_build / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:PATH={tmp_path}/old-grb\n")

    def fake_check_call(cmd, **kw):
        if cmd[0] == "cmake" and cmd[1] == "--build":
            (gb_build / ("libgraphblas" + config.LIBRARY_EXT)).write_text("x")

    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(
        build_lagraph.subprocess, "check_output", lambda cmd, **kw: b"d" * 40 + b"\n"
    )
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    assert not (gb_build / "CMakeCache.txt").exists()
    assert "stale CMake cache" in capsys.readouterr().out


# --- bare `graphbench build` dispatch ----------------------------------------


def test_build_all_dispatches_detected_tools(monkeypatch, capsys):
    _which(monkeypatch, {"cmake", "patch", "nvcc"})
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
    _which(monkeypatch, {"cmake", "patch"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)
    monkeypatch.setattr(build_all.build_gunrock, "build", lambda args: calls.append("gunrock") or 0)
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main([])
    assert rc == 0
    assert calls == ["spla", "lagraph"]
    assert "skipping" in capsys.readouterr().out


def test_build_all_tool_filter(monkeypatch):
    _which(monkeypatch, {"cmake", "patch", "nvcc"})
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
    _which(monkeypatch, {"cmake", "patch", "nvcc", "hipcc"})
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
    _which(monkeypatch, {"cmake", "patch", "nvcc", "hipcc"})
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
    _which(monkeypatch, set())  # cmake missing
    with pytest.raises(SystemExit) as exc:
        build_all.main([])
    assert exc.value.code == 1
    assert "cmake" in capsys.readouterr().out


# --- best-effort per-tool failure handling ------------------------------------


def test_build_all_lagraph_exception_is_not_fatal(monkeypatch, capsys):
    # build_lagraph.main raises (e.g. the GraphBLAS git clone fails offline,
    # or CMake configure fails): report it and continue, not a traceback
    # that aborts the whole run.
    _which(monkeypatch, {"cmake", "patch"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)

    def boom(argv):
        calls.append("lagraph")
        raise RuntimeError("git clone failed: network unreachable")

    monkeypatch.setattr(build_all.build_lagraph, "main", boom)
    rc = build_all.main([])
    assert rc != 0
    assert calls == ["spla", "lagraph"]
    out = capsys.readouterr().out
    assert "lagraph failed to build" in out
    assert "git clone failed" in out
    assert "continuing" in out


def test_build_all_gunrock_failure_continues(monkeypatch, capsys):
    _which(monkeypatch, {"cmake", "patch", "nvcc"})
    calls = []
    monkeypatch.setattr(build_all.build_spla, "build", lambda args: calls.append("spla") or 0)

    def fail_gunrock(args):
        calls.append(f"gunrock:{args.backend}")
        raise OSError("nvcc: broken install")

    monkeypatch.setattr(build_all.build_gunrock, "build", fail_gunrock)
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main([])
    assert rc != 0
    assert calls == ["spla", "gunrock:nvidia", "lagraph"]  # lagraph still built
    out = capsys.readouterr().out
    assert "gunrock (nvidia) failed to build" in out
    assert "nvcc: broken install" in out


def test_build_all_system_exit_is_not_fatal(monkeypatch, capsys):
    # A tool that sys.exits mid-build (e.g. a preflight inside it) is
    # reported and skipped, not fatal to the other tools.
    _which(monkeypatch, {"cmake", "patch"})
    calls = []

    def exit_spla(args):
        raise SystemExit(1)

    monkeypatch.setattr(build_all.build_spla, "build", exit_spla)
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: calls.append("lagraph"))
    rc = build_all.main([])
    assert rc != 0
    assert calls == ["lagraph"]
    assert "spla failed to build" in capsys.readouterr().out


def test_build_all_multiline_reason_stays_one_line(monkeypatch, capsys):
    # A caught SystemExit can carry a multi-line message (e.g.
    # install_graphblas's): the WARNING must stay a single line.
    _which(monkeypatch, {"cmake", "patch"})

    def exit_spla(args):
        raise SystemExit("error: failed to download GraphBLAS: offline\n  - use --gb_build")

    monkeypatch.setattr(build_all.build_spla, "build", exit_spla)
    monkeypatch.setattr(build_all.build_lagraph, "main", lambda argv: None)
    build_all.main([])
    out = capsys.readouterr().out
    assert (
        "WARNING: spla failed to build: error: failed to download GraphBLAS: offline "
        "- use --gb_build -- continuing" in out
    )


# --- multi-config (Windows) output flattening ---------------------------------


def test_runtime_output_flatten_args_empty_off_windows(monkeypatch):
    # Single-config platforms (Linux/macOS): no flags, so the default layout
    # (executables in the target's own directory) is untouched.
    for system in ("linux", "macos"):
        monkeypatch.setattr(config, "SYSTEM", system)
        assert config.runtime_output_flatten_args("/b") == []


def test_runtime_output_flatten_args_windows_per_config(monkeypatch):
    # Windows (multi-config VS generator): per-config variants for every
    # standard config. The base CMAKE_RUNTIME_OUTPUT_DIRECTORY is NOT enough:
    # the multi-config generator appends /<Config> to it even when set
    # explicitly (verified with CMake 4.5 / Ninja Multi-Config).
    monkeypatch.setattr(config, "SYSTEM", "windows")
    assert config.runtime_output_flatten_args("/b") == [
        f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY_{cfg}=/b"
        for cfg in ("RELEASE", "DEBUG", "RELWITHDEBINFO", "MINSIZEREL")
    ]


# --- Windows DLL staging -------------------------------------------------------


def test_stage_dlls_for_demos_copies_linked_dlls(monkeypatch, tmp_path):
    # Windows: the demos link the shared LAGraph/LAGraphX/lagraphtest (emitted
    # to <build>/dlls by the submodule's CMake) plus GraphBLAS; stage all four
    # next to the demos so the loader finds them (no build-tree RPATH on
    # Windows).
    monkeypatch.setattr(config, "SYSTEM", "windows")
    build = tmp_path / "build_git"
    targets = build / "src" / "benchmark"
    (build / "dlls").mkdir(parents=True)
    targets.mkdir(parents=True)
    for name in ("lagraph.dll", "lagraphx.dll", "lagraphtest.dll"):
        (build / "dlls" / name).write_bytes(b"x")
    gb_dll = tmp_path / "graphblas" / "build" / "graphblas.dll"
    gb_dll.parent.mkdir(parents=True)
    gb_dll.write_bytes(b"x")

    build_lagraph._stage_dlls_for_demos(str(build), str(gb_dll), str(targets))

    for name in ("lagraph.dll", "lagraphx.dll", "lagraphtest.dll", "graphblas.dll"):
        assert (targets / name).is_file()


def test_stage_dlls_for_demos_finds_config_suffixed_dll_dir(monkeypatch, tmp_path):
    # The <build>/dlls dir may carry a multi-config <Config> suffix; the walk
    # finds the DLLs either way. A non-DLL GraphBLAS (static) is not staged.
    monkeypatch.setattr(config, "SYSTEM", "windows")
    build = tmp_path / "build_git"
    targets = build / "src" / "benchmark"
    (build / "dlls" / "Release").mkdir(parents=True)
    targets.mkdir(parents=True)
    (build / "dlls" / "Release" / "lagraph.dll").write_bytes(b"x")

    build_lagraph._stage_dlls_for_demos(str(build), str(tmp_path / "graphblas.lib"), str(targets))

    assert (targets / "lagraph.dll").is_file()
    assert not (targets / "graphblas.lib").exists()


def test_stage_dlls_for_demos_noop_off_windows(monkeypatch, tmp_path):
    # Linux/macOS: the .so/.dylib are found via the build-tree RPATH CMake sets
    # by default, so nothing is staged.
    monkeypatch.setattr(config, "SYSTEM", "linux")
    build = tmp_path / "build_git"
    targets = build / "src" / "benchmark"
    (build / "dlls").mkdir(parents=True)
    targets.mkdir(parents=True)
    (build / "dlls" / "lagraph.dll").write_bytes(b"x")

    build_lagraph._stage_dlls_for_demos(str(build), str(tmp_path / "libgraphblas.so"), str(targets))

    assert list(targets.iterdir()) == []


def test_stage_dlls_is_idempotent_across_repeated_builds(monkeypatch, tmp_path):
    # A second build (the already-built shortcut or --force_rebuild_lg) walks
    # a tree that already carries the staged DLLs in targets_dir; staging must
    # not die with SameFileError (src == dst) nor duplicate anything.
    monkeypatch.setattr(config, "SYSTEM", "windows")
    build = tmp_path / "build_git"
    targets = build / "src" / "benchmark"
    (build / "dlls").mkdir(parents=True)
    targets.mkdir(parents=True)
    for name in ("lagraph.dll", "lagraphx.dll", "lagraphtest.dll"):
        (build / "dlls" / name).write_bytes(b"x")
    gb_dll = tmp_path / "graphblas" / "build" / "graphblas.dll"
    gb_dll.parent.mkdir(parents=True)
    gb_dll.write_bytes(b"x")

    build_lagraph._stage_dlls_for_demos(str(build), str(gb_dll), str(targets))
    build_lagraph._stage_dlls_for_demos(str(build), str(gb_dll), str(targets))  # 2nd build

    assert sorted(p.name for p in targets.iterdir()) == [
        "graphblas.dll",
        "lagraph.dll",
        "lagraphtest.dll",
        "lagraphx.dll",
    ]


def test_stage_dlls_prefers_release_when_both_configs_built(monkeypatch, tmp_path):
    # Both configs ever built (dlls/Debug + dlls/Release): the build is
    # --config Release, so the Release copy is the one the demos were linked
    # against - it must win regardless of os.walk visit order.
    monkeypatch.setattr(config, "SYSTEM", "windows")
    build = tmp_path / "build_git"
    targets = build / "src" / "benchmark"
    (build / "dlls" / "Debug").mkdir(parents=True)
    (build / "dlls" / "Release").mkdir(parents=True)
    targets.mkdir(parents=True)
    (build / "dlls" / "Debug" / "lagraph.dll").write_bytes(b"debug")
    (build / "dlls" / "Release" / "lagraph.dll").write_bytes(b"release")

    build_lagraph._stage_dlls_for_demos(str(build), str(tmp_path / "graphblas.lib"), str(targets))

    assert (targets / "lagraph.dll").read_bytes() == b"release"


def test_stage_dlls_warns_when_no_lagraph_dlls_found(monkeypatch, tmp_path, capsys):
    # A layout change that hides the LAGraph DLLs must not pass silently: the
    # failure would otherwise surface at RUN time as "'lagraph.dll' was not
    # found". (A missing graphblas.dll is fine - static GraphBLAS needs no
    # staging - so the warning is about the LAGraph trio only.)
    monkeypatch.setattr(config, "SYSTEM", "windows")
    build = tmp_path / "build_git"
    targets = build / "src" / "benchmark"
    build.mkdir(parents=True)
    targets.mkdir(parents=True)

    build_lagraph._stage_dlls_for_demos(str(build), str(tmp_path / "graphblas.lib"), str(targets))

    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "lagraph" in out.lower()
    assert list(targets.iterdir()) == []


# --- GraphBLAS configure ------------------------------------------------------


def test_gb_library_candidates_accept_msvc_name_on_windows(monkeypatch):
    # The MSVC generator drops the 'lib' prefix (graphblas.dll); on Windows
    # both names are accepted, on other platforms only libgraphblas.<ext>.
    # (LIBRARY_EXT is fixed at import time, so patch it alongside SYSTEM.)
    monkeypatch.setattr(config, "SYSTEM", "windows")
    monkeypatch.setattr(config, "LIBRARY_EXT", ".dll")
    assert build_lagraph._gb_library_candidates("/b") == [
        "/b/libgraphblas.dll",
        "/b/graphblas.dll",
    ]
    monkeypatch.setattr(config, "SYSTEM", "linux")
    monkeypatch.setattr(config, "LIBRARY_EXT", ".so")
    assert build_lagraph._gb_library_candidates("/b") == ["/b/libgraphblas.so"]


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
        if cmd[0] == "cmake" and cmd[1] == "--build":
            state["built"] = True

    monkeypatch.setattr(build_lagraph.os.path, "exists", fake_exists)
    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    configure_calls = [c for c in calls if c[0] == "cmake" and c[1] != "--build"]
    build_calls = [c for c in calls if c[0] == "cmake" and c[1] == "--build"]
    assert configure_calls == [["cmake", "..", "-DGRAPHBLAS_COMPACT=ON"]]
    # The build is driven by cmake --build (generator-agnostic: Unix Makefiles
    # on Linux, Visual Studio on the Windows CI), not a bare `make`.
    assert build_calls == [["cmake", "--build", ".", "--config", "Release", "--parallel=4"]]


# --- prebuilt GraphBLAS download guard (x86-64 only) --------------------------


def test_gb_download_warns_on_arm(monkeypatch, capsys):
    # The prebuilt conda-forge tarball is x86-64-only; on ARM (aarch64/arm64)
    # the --gb_download path must warn loudly (but still let the user proceed).
    for machine in ("aarch64", "arm64"):
        monkeypatch.setattr(build_lagraph.platform, "machine", lambda m=machine: m)
        assert build_lagraph.warn_if_prebuilt_unsupported() is True
        out = capsys.readouterr().out
        assert "WARNING" in out
        assert machine in out
        assert "--gb_build" in out


def test_gb_download_no_warning_on_x86_64(monkeypatch, capsys):
    # The x86-64 --gb_download path works exactly as before: no warning.
    for machine in ("x86_64", "AMD64"):
        monkeypatch.setattr(build_lagraph.platform, "machine", lambda m=machine: m)
        assert build_lagraph.warn_if_prebuilt_unsupported() is False
        assert capsys.readouterr().out == ""


# --- prebuilt GraphBLAS download robustness (timeout / bz2 / layout) ----------


class _FakeResp:
    def read(self):
        return b"x"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_tarfile_ok(monkeypatch, out_dir):
    """tarfile.open that 'unpacks' into the expected layout."""

    def fake_open(path, mode):
        (Path(out_dir) / "include").mkdir(parents=True, exist_ok=True)
        lib = Path(out_dir) / "lib"
        lib.mkdir(parents=True, exist_ok=True)
        (lib / ("libgraphblas" + config.LIBRARY_EXT)).write_text("x")

        class T:
            def extractall(self, d):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return T()

    monkeypatch.setattr(build_lagraph.tarfile, "open", fake_open)


def test_install_graphblas_download_uses_timeout(monkeypatch, tmp_path):
    # A stalled CDN connection must raise after the timeout, not wedge the
    # build forever.
    out = tmp_path / "grb"
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["timeout"] = timeout
        return _FakeResp()

    monkeypatch.setattr(build_lagraph.urllib.request, "urlopen", fake_urlopen)
    _fake_tarfile_ok(monkeypatch, str(out))
    build_lagraph.install_graphblas("http://example/x.tar.bz2", str(out), False)
    assert seen["timeout"] == build_lagraph.GRB_FETCH_TIMEOUT


def test_install_graphblas_network_failure_clear_error(monkeypatch, tmp_path):
    # A download failure stops with an actionable message (offline options),
    # not a raw traceback.
    out = tmp_path / "grb"

    def fake_urlopen(req, timeout=None):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(build_lagraph.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SystemExit) as exc:
        build_lagraph.install_graphblas("http://example/x.tar.bz2", str(out), False)
    msg = str(exc.value)
    assert "failed to download" in msg
    assert "--gb_build" in msg


def test_install_graphblas_bz2_missing_clear_error(monkeypatch, tmp_path):
    # Minimal systems lack the bz2 module: a clear error naming the fix, not
    # a raw ImportError.
    out = tmp_path / "grb"
    monkeypatch.setattr(
        build_lagraph.urllib.request, "urlopen", lambda req, timeout=None: _FakeResp()
    )

    def no_bz2(path, mode):
        raise ImportError("Can't find a usable libbz2._bz2 module")

    monkeypatch.setattr(build_lagraph.tarfile, "open", no_bz2)
    with pytest.raises(SystemExit) as exc:
        build_lagraph.install_graphblas("http://example/x.tar.bz2", str(out), False)
    msg = str(exc.value)
    assert "failed to unpack" in msg
    assert "bzip2" in msg


def test_install_graphblas_corrupt_archive_clear_error(monkeypatch, tmp_path):
    # A corrupt/truncated archive (bad download) gets the re-download advice,
    # NOT the bzip2-install advice (the old single message said bzip2 for
    # every unpack failure).
    out = tmp_path / "grb"
    monkeypatch.setattr(
        build_lagraph.urllib.request, "urlopen", lambda req, timeout=None: _FakeResp()
    )

    def corrupt_tar(path, mode):
        raise tarfile.TarError("unexpected end of data")

    monkeypatch.setattr(build_lagraph.tarfile, "open", corrupt_tar)
    with pytest.raises(SystemExit) as exc:
        build_lagraph.install_graphblas("http://example/x.tar.bz2", str(out), False)
    msg = str(exc.value)
    assert "corrupt or truncated" in msg
    assert "bzip2" not in msg


def test_install_graphblas_write_failure_clear_error(monkeypatch, tmp_path):
    # A disk-full (or unwritable dir) while saving the downloaded archive is
    # a clear error, not a raw OSError traceback.
    out = tmp_path / "grb"
    monkeypatch.setattr(
        build_lagraph.urllib.request, "urlopen", lambda req, timeout=None: _FakeResp()
    )

    def no_space(path, mode="r", *a, **kw):
        raise OSError(28, "No space left on device")

    # raising=False: `open` is a builtin, not a module attribute; setting it
    # shadows the builtin within the module's namespace.
    monkeypatch.setattr(build_lagraph, "open", no_space, raising=False)
    with pytest.raises(SystemExit) as exc:
        build_lagraph.install_graphblas("http://example/x.tar.bz2", str(out), False)
    msg = str(exc.value)
    assert "failed to write" in msg
    assert "free space" in msg


def test_install_graphblas_bad_layout_clear_error(monkeypatch, tmp_path):
    # An archive that does not produce the expected include/lib layout is a
    # clear error (the old code ignored the check and failed obscurely later).
    out = tmp_path / "grb"
    monkeypatch.setattr(
        build_lagraph.urllib.request, "urlopen", lambda req, timeout=None: _FakeResp()
    )

    class EmptyTar:
        def extractall(self, d):
            pass  # produces nothing

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(build_lagraph.tarfile, "open", lambda path, mode: EmptyTar())
    with pytest.raises(SystemExit) as exc:
        build_lagraph.install_graphblas("http://example/x.tar.bz2", str(out), False)
    assert "expected layout" in str(exc.value)


# --- GraphBLAS source-option selection (main-level) ---------------------------


def _lg_dir(tmp_path):
    lg = tmp_path / "lagraph"
    lg.mkdir(exist_ok=True)
    (lg / "CMakeLists.txt").touch()  # a real checkout has one
    return str(lg)


def test_gb_options_none_defaults_to_submodule_source_build(monkeypatch, tmp_path):
    # No source option -> the historical default: a source build in
    # deps/graphblas (the in-repo submodule).
    calls = {}

    def fake_build_graphblas(out, env, jobs, force):
        calls["gb_build"] = out
        return ("/inc", "/lib")

    monkeypatch.setattr(build_lagraph, "build_graphblas", fake_build_graphblas)
    monkeypatch.setattr(build_lagraph, "build_lagraph", lambda *a, **k: None)
    build_lagraph.main(["--lg", _lg_dir(tmp_path)])
    assert calls["gb_build"] == str(build_lagraph.SUITESPRSE_PATH)


def test_gb_download_option_gets_past_check(monkeypatch, tmp_path):
    # Regression: --gb_download used to ALWAYS raise "exactly one option"
    # because --gb_build had a non-None default (args.gb_build is not None
    # was always true).
    calls = {}

    def fake_install(url, out, ignore):
        calls["gb_download"] = out
        return ("/inc", "/lib")

    monkeypatch.setattr(build_lagraph, "install_graphblas", fake_install)
    monkeypatch.setattr(build_lagraph, "warn_if_prebuilt_unsupported", lambda: False)
    monkeypatch.setattr(build_lagraph, "build_lagraph", lambda *a, **k: None)
    build_lagraph.main(["--gb_download", str(tmp_path / "grb"), "--lg", _lg_dir(tmp_path)])
    assert calls["gb_download"] == str(tmp_path / "grb")


def test_gb_include_and_library_get_past_check(monkeypatch, tmp_path):
    calls = {}
    monkeypatch.setattr(
        build_lagraph,
        "validate_graphblas",
        lambda inc, lib: calls.setdefault("local", (inc, lib)),
    )
    monkeypatch.setattr(build_lagraph, "build_lagraph", lambda *a, **k: None)
    build_lagraph.main(["--gb_include", "/inc", "--gb_library", "/lib", "--lg", _lg_dir(tmp_path)])
    assert calls["local"] == ("/inc", "/lib")


def test_gb_build_explicit_path_is_honored(monkeypatch, tmp_path):
    # An explicit --gb_build must be passed through verbatim, not replaced
    # by the SUITESPRSE_PATH default.
    calls = {}

    def fake_build_graphblas(out, env, jobs, force):
        calls["gb_build"] = out
        return ("/inc", "/lib")

    monkeypatch.setattr(build_lagraph, "build_graphblas", fake_build_graphblas)
    monkeypatch.setattr(build_lagraph, "build_lagraph", lambda *a, **k: None)
    custom = str(tmp_path / "custom-gb")
    build_lagraph.main(["--gb_build", custom, "--lg", _lg_dir(tmp_path)])
    assert calls["gb_build"] == custom


def test_gb_two_explicit_options_still_raises(monkeypatch, tmp_path):
    # Explicit combinations remain mutually exclusive.
    with pytest.raises(Exception, match="exactly one option"):
        build_lagraph.main(
            ["--gb_build", "/gb", "--gb_download", "/grb", "--lg", _lg_dir(tmp_path)]
        )
    with pytest.raises(Exception, match="exactly one option"):
        build_lagraph.main(
            [
                "--gb_include",
                "/inc",
                "--gb_library",
                "/lib",
                "--gb_build",
                "/gb",
                "--lg",
                _lg_dir(tmp_path),
            ]
        )


# --- GraphBLAS source-HEAD marker (stale build after a submodule bump) --------


def _built_gb_dir(tmp_path, head):
    """A GraphBLAS dir that looks already built (untracked artifacts)."""
    out = tmp_path / "graphblas"
    (out / "Include").mkdir(parents=True)
    (out / "build").mkdir(parents=True)
    (out / "build" / "libgraphblas.so").write_text("x")
    if head is not None:
        (out / "build" / "graphblas-source-head").write_text(head + "\n")
    return out


def test_build_graphblas_rebuilds_when_source_head_moved(monkeypatch, tmp_path):
    # A submodule bump resets the tracked files but leaves the untracked
    # build artifacts: a marker mismatch must force a rebuild, not a skip.
    out = _built_gb_dir(tmp_path, "a" * 40)
    calls = []

    def fake_check_call(cmd, **kw):
        calls.append(list(cmd))

    def fake_check_output(cmd, **kw):
        assert cmd == ["git", "-C", str(out), "rev-parse", "HEAD"]
        return b"b" * 40 + b"\n"

    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(build_lagraph.subprocess, "check_output", fake_check_output)
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    assert any(c[0] == "cmake" for c in calls)  # rebuilt, not skipped
    assert (out / "build" / "graphblas-source-head").read_text().strip() == "b" * 40


def test_build_graphblas_skips_when_marker_matches(monkeypatch, tmp_path):
    out = _built_gb_dir(tmp_path, "a" * 40)
    calls = []
    monkeypatch.setattr(
        build_lagraph.subprocess, "check_call", lambda cmd, **kw: calls.append(list(cmd))
    )
    monkeypatch.setattr(
        build_lagraph.subprocess, "check_output", lambda cmd, **kw: b"a" * 40 + b"\n"
    )
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    assert calls == []  # already built + marker matches: skipped


def test_build_graphblas_non_git_source_keeps_plain_check(monkeypatch, tmp_path):
    # A non-git source dir (e.g. a tarball transfer) has no HEAD: the plain
    # already-built check stands (no marker logic, no rebuild).
    out = _built_gb_dir(tmp_path, None)
    calls = []

    def no_git(cmd, **kw):
        raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(
        build_lagraph.subprocess, "check_call", lambda cmd, **kw: calls.append(list(cmd))
    )
    monkeypatch.setattr(build_lagraph.subprocess, "check_output", no_git)
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    assert calls == []


def test_build_graphblas_writes_marker_after_build(monkeypatch, tmp_path):
    out = tmp_path / "graphblas"
    (out / "Include").mkdir(parents=True)  # "cloned" but not built yet

    def fake_check_call(cmd, **kw):
        if cmd[0] == "cmake" and cmd[1] == "--build":
            (out / "build" / "libgraphblas.so").write_text("x")

    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(
        build_lagraph.subprocess, "check_output", lambda cmd, **kw: b"c" * 40 + b"\n"
    )
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    assert (out / "build" / "graphblas-source-head").read_text().strip() == "c" * 40


def test_build_graphblas_fresh_clone_reprobes_and_writes_marker(monkeypatch, tmp_path):
    # A fresh --gb_build <new-dir>: the initial probe runs against an empty
    # (non-git) dir and fails; after the clone the re-probe must succeed and
    # the marker must be written -- the ONLY path that ever records a marker
    # for a fresh clone.
    out = tmp_path / "graphblas"
    probes = 0

    def fake_check_call(cmd, **kw):
        if cmd[0] == "cmake" and cmd[1] == "--build":
            (out / "build" / "libgraphblas.so").write_text("x")

    def fake_check_output(cmd, **kw):
        nonlocal probes
        if cmd[-2:] == ["rev-parse", "HEAD"]:
            probes += 1
            if probes == 1:
                raise subprocess.CalledProcessError(128, cmd)  # not a git repo yet
            return b"d" * 40 + b"\n"
        assert cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]
        return b"v10.5.3\n"

    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(build_lagraph.subprocess, "check_output", fake_check_output)
    build_lagraph.build_graphblas(str(out), {}, 4, False)
    assert probes == 2  # initial probe failed, post-clone re-probe succeeded
    assert (out / "build" / "graphblas-source-head").read_text().strip() == "d" * 40


def test_build_graphblas_detached_head_checks_out_branch(monkeypatch, tmp_path):
    # A fresh clone lands on a detached HEAD: rev-parse --abbrev-ref reports
    # "HEAD" (the old `git status` first-line parse would have grabbed the
    # wrong token). It must be treated as "not on the branch" and trigger the
    # checkout of the pinned branch.
    out = tmp_path / "graphblas"

    def fake_check_call(cmd, **kw):
        if cmd[0] == "git" and cmd[1] == "clone":
            (out / "Include").mkdir(parents=True)  # the clone "lands"
        if cmd[0] == "git" and cmd[1] == "checkout":
            assert cmd == ["git", "checkout", build_lagraph.SUITESPRSE_BRANCH]
        if cmd[0] == "cmake" and cmd[1] == "--build":
            (out / "build" / "libgraphblas.so").write_text("x")

    def fake_check_output(cmd, **kw):
        if cmd[-2:] == ["rev-parse", "HEAD"]:
            raise subprocess.CalledProcessError(128, cmd)  # not a git repo yet
        assert cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]
        return b"HEAD\n"  # detached

    monkeypatch.setattr(build_lagraph.subprocess, "check_call", fake_check_call)
    monkeypatch.setattr(build_lagraph.subprocess, "check_output", fake_check_output)
    build_lagraph.build_graphblas(str(out), {}, 4, False)


# --- spla --undirected wiring (all backends) ---------------------------------


def _spla_bfs(tmp_path):
    examples = tmp_path / "spla" / "examples"
    examples.mkdir(parents=True)
    return examples / "bfs.cpp"


def test_apply_undirected_patch_skips_when_marker_present(tmp_path, monkeypatch):
    # Idempotency: bfs.cpp already carries the wired load call (e.g. a
    # persistent workspace from a prior run) -> the patch is not re-applied,
    # and the patch file is never even consulted.
    bfs = _spla_bfs(tmp_path)
    bfs.write_text("loader.load(p, true, " + build_spla._UNDIRECTED_MARKER + ")\n")
    monkeypatch.setattr(build_spla, "SPLA_PATH", tmp_path / "spla")
    monkeypatch.setattr(build_spla, "SPLA_UNDIRECTED_PATCH", tmp_path / "missing.patch")
    assert build_spla._apply_undirected_patch() == 0
    assert build_spla._UNDIRECTED_MARKER in bfs.read_text()


def test_apply_undirected_patch_skips_when_checkout_absent(tmp_path, monkeypatch):
    # No spla checkout (e.g. submodule not initialized) -> graceful no-op.
    monkeypatch.setattr(build_spla, "SPLA_PATH", tmp_path / "spla")
    monkeypatch.setattr(build_spla, "SPLA_UNDIRECTED_PATCH", tmp_path / "missing.patch")
    assert build_spla._apply_undirected_patch() == 0


def test_apply_undirected_patch_errors_when_patch_missing(tmp_path, monkeypatch, capsys):
    # bfs.cpp needs the patch but the patch file is absent from the repo ->
    # fail loudly (return 1) rather than silently build without --undirected.
    bfs = _spla_bfs(tmp_path)
    bfs.write_text("loader.load(args[OPT_MTXPATH].as<std::string>())\n")
    monkeypatch.setattr(build_spla, "SPLA_PATH", tmp_path / "spla")
    monkeypatch.setattr(build_spla, "SPLA_UNDIRECTED_PATCH", tmp_path / "missing.patch")
    assert build_spla._apply_undirected_patch() == 1
    assert "patch not found" in capsys.readouterr().out


@pytest.mark.skipif(shutil.which("patch") is None, reason="patch(1) not available")
def test_apply_undirected_patch_applies(tmp_path, monkeypatch):
    # A bfs.cpp still on the single-arg load call plus a present patch -> the
    # patch is applied and the wired load call (the marker) appears.
    bfs = _spla_bfs(tmp_path)
    bfs.write_text("line1\n    if (!loader.load(args[OPT_MTXPATH].as<std::string>())) {\nline3\n")
    wired = (
        "    if (!loader.load(args[OPT_MTXPATH].as<std::string>(), true, "
        + build_spla._UNDIRECTED_MARKER
        + ")) {"
    )
    patch_file = tmp_path / "undirected.patch"
    patch_file.write_text(
        "--- a/examples/bfs.cpp\n"
        "+++ b/examples/bfs.cpp\n"
        "@@ -1,3 +1,3 @@\n"
        " line1\n"
        "-    if (!loader.load(args[OPT_MTXPATH].as<std::string>())) {\n"
        "+" + wired + "\n"
        " line3\n"
    )
    monkeypatch.setattr(build_spla, "SPLA_PATH", tmp_path / "spla")
    monkeypatch.setattr(build_spla, "SPLA_UNDIRECTED_PATCH", patch_file)
    assert build_spla._apply_undirected_patch() == 0
    text = bfs.read_text()
    assert build_spla._UNDIRECTED_MARKER in text
    assert "loader.load(args[OPT_MTXPATH].as<std::string>())" not in text
