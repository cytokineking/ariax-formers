# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression tests for Release-Polish Lane 2 (REL-CLI)."""
from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest

import ariax_formers as afm
from ariax_formers import cli
from ariax_formers._hook import sitecustomize as afm_hook
from ariax_formers.core import backends as afm_backends
from ariax_formers.core import env as afm_env
from ariax_formers.jax import build as jax_build
from ariax_formers.jax import mpnn_ops
from ariax_formers.jax import pairformer_ops
from ariax_formers.torch import build as torch_build

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "AFM_DISABLE",
        "AFM_BACKEND",
        "AFM_PRECISION",
        "AFM_VERBOSE",
        "AFM_AUTO_PATCH",
        "AFM_AUTO_PATCH_STRICT",
        "JAX_PLATFORMS",
        "MLX_MAX_OPS_PER_BUFFER",
        "MLX_MAX_MB_PER_BUFFER",
    ):
        env.pop(key, None)
    return env


def test_safe_cache_status_and_clear_ignore_unrelated_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    cache_root = tmp_path / "shared_cache"
    monkeypatch.setenv("AFM_CACHE_DIR", str(cache_root))

    # Unrelated user directory & files MUST NOT be counted or deleted.
    unrelated_dir = cache_root / "my_other_app"
    unrelated_dir.mkdir(parents=True)
    user_so = unrelated_dir / "libcustom.so"
    user_dylib = unrelated_dir / "libcustom.dylib"
    user_json = unrelated_dir / "config.json"
    user_so.write_bytes(b"user-so")
    user_dylib.write_bytes(b"user-dylib")
    user_json.write_text('{"keep": true}', encoding="utf-8")

    # Package subdirs containing both owned files and stray unrelated files.
    cuda_dir = cache_root / "cuda_trunk"
    cuda_dir.mkdir(parents=True)
    owned_core = cuda_dir / "libariax_formers_core_sm90a_deadbeefdeadbeef.so"
    owned_core_lock = cuda_dir / "libariax_formers_core_sm90a_deadbeefdeadbeef.so.lock"
    owned_tc2 = cuda_dir / "libtc2_legacy.so"
    stray_in_cuda = cuda_dir / "user_notes.json"
    stray_so_in_cuda = cuda_dir / "other_lib.so"
    owned_core.write_bytes(b"core-1234")
    owned_core_lock.write_bytes(b"lock")
    owned_tc2.write_bytes(b"tc2")
    stray_in_cuda.write_text("{}", encoding="utf-8")
    stray_so_in_cuda.write_bytes(b"keep-me")

    obj_dir = cache_root / "obj" / "sm90a"
    obj_dir.mkdir(parents=True)
    owned_obj = obj_dir / "kernel_abc.o"
    stray_obj = obj_dir / "notes.json"
    owned_obj.write_bytes(b"obj-bytes")
    stray_obj.write_text("keep", encoding="utf-8")

    metal_dir = cache_root / "metal_mps"
    metal_dir.mkdir(parents=True)
    owned_metal = metal_dir / "libariax_formers_core_metal.dylib"
    owned_metallib = metal_dir / "ariax_formers.metallib"
    stray_metal = metal_dir / "unrelated.dylib"
    owned_metal.write_bytes(b"metal")
    owned_metallib.write_bytes(b"metallib")
    stray_metal.write_bytes(b"keep-dylib")

    slab_dir = tmp_path / "slabs"
    assert cli.main(["cache", "status", "--slab-dir", str(slab_dir), "--json"]) == 0
    st = json.loads(capsys.readouterr().out)
    kc = st["kernel_cache"]
    assert "my_other_app" not in kc["subdirs"]
    assert kc["subdirs"]["obj"]["files"] == 1
    assert kc["subdirs"]["cuda_trunk"]["files"] == 2
    assert kc["subdirs"]["metal_mps"]["files"] == 2
    assert kc["total_files"] == 5

    assert cli.main(["cache", "clear", "--slab-dir", str(slab_dir), "--json"]) == 0
    cl = json.loads(capsys.readouterr().out)
    assert cl["kernel_cache"]["removed_files"] == 5

    # Owned artifacts removed; lockfiles and unrelated files untouched everywhere.
    assert not owned_core.exists()
    assert owned_core_lock.is_file()
    assert not owned_tc2.exists()
    assert not owned_obj.exists()
    assert not owned_metal.exists()
    assert not owned_metallib.exists()
    assert user_so.is_file()
    assert user_dylib.is_file()
    assert user_json.is_file()
    assert stray_in_cuda.is_file()
    assert stray_so_in_cuda.is_file()
    assert stray_obj.is_file()
    assert stray_metal.is_file()


def test_cli_help_json_flag_order_and_permission_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Crisp help output for both entrypoints.
    with pytest.raises(SystemExit) as exc1:
        cli.main(["--help"])
    assert exc1.value.code == 0
    help_main = capsys.readouterr().out
    for token in (
        "Quickstart:",
        "ariax-formers activate",
        "ariax-formers deactivate",
        "ariax-formers doctor",
        "ariax-formers prebuild",
        "AFM_DISABLE=1",
        "AFM_NO_BANNER=1",
        "LicenseRef-AriaxBio-SAL-1.2",
        "AGENTS.md",
    ):
        assert token in help_main
    assert help_main.index("activate") < help_main.index("doctor")

    with pytest.raises(SystemExit) as exc2:
        cli.main_accel(["--help"])
    assert exc2.value.code == 0
    help_accel = capsys.readouterr().out
    for token in (
        "Examples:",
        "ariax-accel colabfold_batch",
        "AFM_DISABLE=1",
        "AFM_NO_BANNER=1",
        "LicenseRef-AriaxBio-SAL-1.2",
        "AGENTS.md",
    ):
        assert token in help_accel

    # Bare --json still emits status JSON.
    assert cli.main(["--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert "backend" in st_json and "plugins" in st_json
    assert st_json["license"] == "LicenseRef-AriaxBio-SAL-1.2"
    assert st_json["agent_policy"] == "AGENTS.md"

    # --json <subcmd> runs the requested subcommand (not _cmd_status!).
    sp = tmp_path / "site-packages"
    assert cli.main(["--json", "doctor", "--site-packages", str(sp)]) == 0
    doc_json = json.loads(capsys.readouterr().out)
    assert "accelerators" in doc_json and "tools" in doc_json

    assert cli.main(["--json", "activate", "--site-packages", str(sp)]) == 0
    act_json = json.loads(capsys.readouterr().out)
    assert act_json["action"] == "activate"
    assert act_json["path"] == str(sp.resolve() / cli.AUTOLOAD_PTH_NAME)

    assert cli.main(["--json", "deactivate", "--site-packages", str(sp)]) == 0
    deact_json = json.loads(capsys.readouterr().out)
    assert deact_json["action"] == "deactivate"
    assert deact_json["removed"] is True

    assert cli.main(["--json", "status"]) == 0
    st2_json = json.loads(capsys.readouterr().out)
    assert "plugins" in st2_json

    # PermissionError in activate/deactivate yields clean actionable stderr message.
    def _raise_perm(*_args, **_kwargs):
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(cli.tempfile, "mkstemp", _raise_perm)
    assert cli.main(["activate", "--site-packages", str(sp)]) == 1
    err_act = capsys.readouterr().err
    assert "read-only" in err_act and "ariax-accel" in err_act

    monkeypatch.undo()
    assert cli.main(["activate", "--site-packages", str(sp)]) == 0
    capsys.readouterr()
    monkeypatch.setattr(Path, "unlink", _raise_perm)
    assert cli.main(["deactivate", "--site-packages", str(sp)]) == 1
    err_deact = capsys.readouterr().err
    assert "read-only" in err_deact and "ariax-accel" in err_deact


def test_activate_deactivate_ownership_atomic_and_mutual_exclusion(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    import shlex

    # --user and --site-packages are mutually exclusive on both activate and deactivate.
    sp_spaces = tmp_path / "site packages dir"
    for cmd in ("activate", "deactivate"):
        with pytest.raises(SystemExit) as exc:
            cli.main([cmd, "--user", "--site-packages", str(sp_spaces)])
        assert exc.value.code == 2
    capsys.readouterr()

    # Foreign .pth file MUST NOT be overwritten by activate or removed by deactivate.
    sp_spaces.mkdir()
    pth = sp_spaces / cli.AUTOLOAD_PTH_NAME
    foreign_content = "import sys; sys.stderr.write('custom user pth\\n')\n"
    pth.write_text(foreign_content, encoding="utf-8")
    assert cli.main(["activate", "--site-packages", str(sp_spaces)]) == 1
    assert "unmanaged" in capsys.readouterr().err
    assert pth.read_text(encoding="utf-8") == foreign_content
    assert cli.main(["deactivate", "--site-packages", str(sp_spaces)]) == 1
    assert "unmanaged" in capsys.readouterr().err
    assert pth.read_text(encoding="utf-8") == foreign_content

    # Symlinked .pth MUST NOT be overwritten or removed.
    target = tmp_path / "real_target.pth"
    target.write_text(cli.AUTOLOAD_PTH_CONTENT, encoding="utf-8")
    pth.unlink()
    pth.symlink_to(target)
    assert cli.main(["activate", "--site-packages", str(sp_spaces)]) == 1
    assert "unmanaged" in capsys.readouterr().err
    assert pth.is_symlink()
    assert cli.main(["deactivate", "--site-packages", str(sp_spaces)]) == 1
    assert "unmanaged" in capsys.readouterr().err
    assert pth.is_symlink() and target.is_file()
    pth.unlink()

    # Clean atomic activate quotes paths with spaces and leaves no .tmp artifacts.
    assert cli.main(["--json", "activate", "--site-packages", str(sp_spaces)]) == 0
    act = json.loads(capsys.readouterr().out)
    assert act["deactivate_command"] == (
        f"ariax-formers deactivate --site-packages {shlex.quote(str(sp_spaces.resolve()))}"
    )
    assert [p.name for p in sp_spaces.iterdir()] == [cli.AUTOLOAD_PTH_NAME]
    assert cli.main(["--json", "deactivate", "--site-packages", str(sp_spaces)]) == 0
    deact = json.loads(capsys.readouterr().out)
    assert deact["removed"] is True
    assert not pth.exists()


def test_audit_w1_pth_template_validation_and_permissions(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    sp = tmp_path / "site-packages"
    sp.mkdir()
    pth = sp / cli.AUTOLOAD_PTH_NAME

    # (a) Managed header + extra path entry MUST be rejected by ownership, activate, and deactivate.
    with_extra_path = cli.AUTOLOAD_PTH_CONTENT + "/opt/team/lib\n"
    pth.write_text(with_extra_path, encoding="utf-8")
    assert cli._is_managed_autoload_pth(pth) is False
    assert cli._inspect_pth_hook(pth) == (False, False, "hook_unexpected_entry")
    assert cli.main(["activate", "--site-packages", str(sp)]) == 1
    assert "unmanaged" in capsys.readouterr().err
    assert pth.read_text(encoding="utf-8") == with_extra_path
    assert cli.main(["deactivate", "--site-packages", str(sp)]) == 1
    assert "unmanaged" in capsys.readouterr().err
    assert pth.read_text(encoding="utf-8") == with_extra_path

    # (b) Unrelated team.install_lazy_hooks(...) call MUST be rejected with or without header.
    unrelated_hook = 'import team; team.install_lazy_hooks("ariax_formers._hook.sitecustomize")\n'
    for candidate in (
        unrelated_hook,
        "\n".join(cli._AUTOLOAD_PTH_HEADER_LINES) + "\n" + unrelated_hook,
    ):
        pth.write_text(candidate, encoding="utf-8")
        assert cli._is_managed_autoload_pth(pth) is False
        assert cli._inspect_pth_hook(pth)[0] is False
        assert cli.main(["activate", "--site-packages", str(sp)]) == 1
        assert "unmanaged" in capsys.readouterr().err
        assert cli.main(["deactivate", "--site-packages", str(sp)]) == 1
        assert "unmanaged" in capsys.readouterr().err
        assert pth.read_text(encoding="utf-8") == candidate

    # (c) Existing 0o600 managed .pth preserves 0o600 after re-activate; new file respects umask 0o077.
    pth.unlink()
    old_umask = os.umask(0o077)
    try:
        assert cli.main(["activate", "--site-packages", str(sp)]) == 0
        capsys.readouterr()
        assert (os.lstat(pth).st_mode & 0o777) == 0o600
    finally:
        os.umask(old_umask)

    old_umask = os.umask(0o022)
    try:
        assert (os.lstat(pth).st_mode & 0o777) == 0o600
        assert cli.main(["activate", "--site-packages", str(sp)]) == 0
        capsys.readouterr()
        assert (os.lstat(pth).st_mode & 0o777) == 0o600
    finally:
        os.umask(old_umask)


def test_pth_pep420_safety_and_no_embedded_path_for_site_packages(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Standard site-packages install (pkg_parent == target_dir) MUST NOT embed pkg_parent.
    pkg_parent = Path(afm.__file__).resolve().parent.parent
    fake_sp = tmp_path / "std_sp"
    fake_sp.mkdir()
    monkeypatch.setattr(cli, "_resolve_site_packages", lambda **_kw: pkg_parent)
    captured_writes: dict[Path, str] = {}
    fake_tmp = fake_sp / ".ariax_formers_autoload.pth.fake.tmp"

    def _fake_mkstemp(dir=None, prefix="", suffix=""):
        return os.open(fake_tmp, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600), str(fake_tmp)

    monkeypatch.setattr(cli.tempfile, "mkstemp", _fake_mkstemp)
    monkeypatch.setattr(cli.os, "chmod", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        cli.os,
        "replace",
        lambda src, dst: captured_writes.setdefault(Path(dst), Path(src).read_text(encoding="utf-8")),
    )
    monkeypatch.setattr(Path, "mkdir", lambda self, parents=False, exist_ok=False: None)
    assert cli.main(["activate"]) == 0
    capsys.readouterr()
    pth_written = captured_writes[pkg_parent / cli.AUTOLOAD_PTH_NAME]
    assert str(pkg_parent) not in pth_written
    assert 'find_spec("ariax_formers._hook.sitecustomize")' in pth_written
    assert "except Exception:" in pth_written
    monkeypatch.undo()

    # PEP 420 empty namespace directory MUST NOT crash Python startup via site.addpackage.
    ns_root = tmp_path / "pep420_site"
    (ns_root / "ariax_formers").mkdir(parents=True)
    pth_file = ns_root / cli.AUTOLOAD_PTH_NAME
    pth_file.write_text(cli.AUTOLOAD_PTH_CONTENT, encoding="utf-8")
    code = (
        f"import site, sys; sys.path = [{str(ns_root)!r}] + [p for p in sys.path if 'ariax-formers' not in p]; "
        f"site.addpackage({str(ns_root)!r}, {cli.AUTOLOAD_PTH_NAME!r}, set()); "
        "print('STARTUP_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-S", "-B", "-c", code],
        env=_clean_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STARTUP_OK" in proc.stdout

    # Embedded path pointing at a broken/nonexistent checkout is inert and detected properly.
    bad_sp = tmp_path / "bad_sp"
    bad_sp.mkdir()
    bad_pth = bad_sp / cli.AUTOLOAD_PTH_NAME
    bad_pth.write_text(cli._build_autoload_pth_content(tmp_path / "missing_dir"), encoding="utf-8")
    hook_valid, pkg_ok, reason = cli._inspect_pth_hook(bad_pth)
    assert hook_valid is True and pkg_ok is False and reason == "package_not_discoverable"


def test_sitecustomize_no_eager_macos_jax_platforms_and_deduplicates_finder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    afm_hook.remove_lazy_hooks()
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(afm_hook, "_metaljax_spec_present", lambda: True)

    configured = {"called": False}
    fake_apple = types.ModuleType("ariax_formers.metal._apple")

    def _boom_configure():
        configured["called"] = True
        os.environ["JAX_PLATFORMS"] = "metal,cpu"

    fake_apple.configure_before_jax = _boom_configure
    monkeypatch.setitem(sys.modules, "ariax_formers.metal._apple", fake_apple)

    try:
        # auto mode at .pth startup MUST NOT mutate JAX_PLATFORMS or invoke configure_before_jax.
        f1 = afm_hook.install_lazy_hooks(default_auto=True)
        assert f1 is not None
        assert configured["called"] is False
        assert "JAX_PLATFORMS" not in os.environ

        # Simulate a second module instance (top-level sitecustomize vs package hook)
        # trying to install the same default-auto finder.
        spec = importlib.util.spec_from_file_location(
            "afm_second_sitecustomize_mod",
            str(REPO_ROOT / "python" / "ariax_formers" / "_hook" / "sitecustomize.py"),
        )
        assert spec is not None and spec.loader is not None
        mod2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod2)

        f2 = mod2.install_lazy_hooks(default_auto=True)
        assert f2 is None
        finders = [f for f in sys.meta_path if type(f).__name__ == "_AriaxAutoPatchFinder"]
        assert len(finders) == 1

        # Explicit --strict/--targets replaces the broad default-auto finder cleanly (still 1 finder).
        f3 = mod2.install_lazy_hooks(targets={"colabfold"}, strict=True)
        assert f3 is not None
        finders_after = [f for f in sys.meta_path if type(f).__name__ == "_AriaxAutoPatchFinder"]
        assert len(finders_after) == 1
        assert getattr(finders_after[0], "_strict") is True

        # remove_lazy_hooks on original module removes finder installed by mod2.
        afm_hook.remove_lazy_hooks()
        assert not any(type(f).__name__ == "_AriaxAutoPatchFinder" for f in sys.meta_path)
    finally:
        afm_hook.remove_lazy_hooks()


def test_jax_build_cache_dir_and_cold_compile_notice(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    custom_cache = tmp_path / "hpc_cache"
    monkeypatch.setenv("AFM_CACHE_DIR", str(custom_cache))
    assert jax_build._cache_dir("cuda_trunk") == custom_cache / "cuda_trunk"
    assert jax_build._obj_cache_dir("sm_90a") == custom_cache / "obj" / "sm_90a"
    assert "ariax-formers" not in str(jax_build._obj_cache_dir("sm90a"))

    fake_so = custom_cache / "cuda_trunk" / "libariax_formers_core_sm90a_0123456789abcdef.so"
    monkeypatch.setattr(jax_build, "prebuilt_trunk_libs", lambda _arch: None)
    monkeypatch.setattr(
        jax_build,
        "_core_build_spec",
        lambda _cc: {
            "arch_tag": "sm90a",
            "aflags": [],
            "nvcc": "nvcc",
            "cxx": "c++",
            "is_linux": True,
            "h_flags": [],
            "d_flags": [],
            "host_cxx_tag": "cxx",
            "cuda_tag": "cuda",
            "cudart_args": [],
            "cuda_link_args": [],
            "core_digest": "0123456789abcdef",
        },
    )
    monkeypatch.setattr(jax_build, "_discover_trunk_sources", lambda _arch: ([tmp_path / "a.cpp"], []))
    monkeypatch.setattr(
        jax_build,
        "plan_core_object_cache",
        lambda *a, **kw: [{"kind": "host", "src": tmp_path / "a.cpp", "obj_path": tmp_path / "a.o", "compile": True}],
    )
    monkeypatch.setattr(
        jax_build,
        "_compile_host_tu",
        lambda *a, **kw: (tmp_path / "a.o", ["c++"], types.SimpleNamespace(returncode=1, stdout="", stderr="stop")),
    )

    monkeypatch.delenv("AFM_QUIET", raising=False)
    monkeypatch.delenv("AFM_NO_BANNER", raising=False)
    with pytest.raises(RuntimeError, match="Compile failed"):
        jax_build.build_core_lib(cc=(9, 0), force=True)
    err = capsys.readouterr().err
    assert "Compiling native CUDA kernels for sm90a" in err
    assert str(fake_so.parent) in err

    # Suppressed with AFM_QUIET=1.
    monkeypatch.setenv("AFM_QUIET", "1")
    with pytest.raises(RuntimeError, match="Compile failed"):
        jax_build.build_core_lib(cc=(9, 0), force=True)
    assert capsys.readouterr().err == ""


def test_so_lock_and_tmp_excluded_from_jax_globs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cache_dir = tmp_path / "cuda_trunk"
    cache_dir.mkdir()
    real_core = cache_dir / "libariax_formers_core_sm90a_aaaa.so"
    lock_core = cache_dir / "libariax_formers_core_sm90a_aaaa.so.lock"
    tmp_core = cache_dir / "libariax_formers_core_sm90a_zzzz.so.tmp"
    real_ffi = cache_dir / "libariax_formers_jax_ffi_sm90a.so"
    lock_ffi = cache_dir / "libariax_formers_jax_ffi_sm90a.so.lock"
    for p in (real_core, lock_core, tmp_core, real_ffi, lock_ffi):
        p.write_bytes(b"x")

    assert pairformer_ops._pick_arch_matched_glob(cache_dir, "sm90a") == real_core
    assert mpnn_ops._pick_arch_matched_glob(cache_dir, "sm90a") == real_core
    assert pairformer_ops._pick_arch_matched_glob(cache_dir, None) == real_core
    assert mpnn_ops._pick_arch_matched_glob(cache_dir, None) == real_core

    monkeypatch.setenv("AFM_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("AFM_JAX_FFI_SO", raising=False)
    # Unversioned/unmanifested FFI .so without detected arch/JAX fails closed (prevents ABI clashes).
    assert pairformer_ops._discover_jax_ffi_so() is None
    assert mpnn_ops._discover_jax_ffi_so() is None
    # Matching arch + JAX version + manifest resolves cleanly while ignoring .lock/.tmp.
    ver_ffi = cache_dir / "libariax_formers_jax_ffi_sm90a_0.12.2_abcd1234.so"
    ver_ffi.write_bytes(b"x")
    (cache_dir / "libariax_formers_jax_ffi_sm90a_0.12.2_abcd1234.so.lock").write_bytes(b"x")
    from ariax_formers.jax import build as _jb
    _jb.write_jax_ffi_manifest(
        ver_ffi, arch_tag="sm90a", core_so_path=real_core, core_digest="aaaa", jax_tag="0.12.2"
    )
    assert (
        _jb.select_jax_ffi_so(
            [str(ver_ffi), f"{ver_ffi}.lock"],
            arch_tag="sm90a",
            jax_tag="0.12.2",
            expected_core_digest="aaaa",
        )
        == ver_ffi
    )


def test_torch_build_arch_norm_memoization_and_compat(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    torch_build.reset_build_failure_cache()
    assert torch_build.normalize_arch_tag("sm_80") == "sm80"
    assert torch_build.normalize_arch_tag("sm_90") == "sm90a"
    assert torch_build.normalize_arch_tag("sm_100") == "sm100a"
    assert torch_build.normalize_arch_tag("sm_120") == "sm120a"
    assert torch_build.normalize_arch_tag("cpu-arm64") == "cpu-arm64"

    # Guard _torch_ext_build_spec when find_csrc_root() is None -> load_torch_ext returns None cleanly.
    monkeypatch.setattr(torch_build, "find_csrc_root", lambda: None)
    assert torch_build._torch_ext_build_spec(arch_tag="sm_80", core_path=None, has_cuda=False) is None
    assert (
        torch_build.load_torch_ext(
            arch_tag="sm_80",
            core_so_path=tmp_path / "missing_core.so",
            allow_build=False,
        )
        is None
    )

    # Memoize fatal build failure and emit ONE clear stderr warning across 5 calls
    # (auto_build=False prebuilt/cache probe may still run before suppressing auto_build=True).
    auto_build_calls = {"n": 0}
    monkeypatch.setattr(torch_build, "find_csrc_root", lambda: REPO_ROOT / "csrc")

    def _missing_nvcc(arch_tag, *, auto_build=False):
        assert arch_tag == "sm80"
        if auto_build:
            auto_build_calls["n"] += 1
            raise RuntimeError("nvcc not found; cannot build core library.")
        return None

    monkeypatch.setattr(torch_build, "find_core_library", _missing_nvcc)
    monkeypatch.setattr(torch_build, "_find_packaged_wheel_binaries", lambda *a, **kw: (None, None))
    for _ in range(5):
        assert torch_build.load_torch_ext(arch_tag="sm_80", allow_build=True) is None
    err = capsys.readouterr().err
    assert auto_build_calls["n"] == 1
    assert err.count("missing_nvcc") == 1
    assert "conda install -c conda-forge" in err and "cuda-nvcc" in err

    # Older PyTorch include_paths/library_paths TypeError fallback.
    fake_cpp_ext = types.SimpleNamespace(
        include_paths=lambda cuda=False: ["/inc/cuda"] if cuda else ["/inc/cpu"],
        library_paths=lambda cuda=False: ["/lib/cuda"] if cuda else ["/lib/cpu"],
    )
    assert torch_build._cpp_ext_include_paths(fake_cpp_ext, "cpu") == ["/inc/cpu"]
    assert torch_build._cpp_ext_include_paths(fake_cpp_ext, "cuda") == ["/inc/cuda"]
    assert torch_build._cpp_ext_library_paths(fake_cpp_ext, "cpu") == ["/lib/cpu"]
    assert torch_build._cpp_ext_library_paths(fake_cpp_ext, "cuda") == ["/lib/cuda"]
    torch_build.reset_build_failure_cache()


def test_doctor_arch_gate_abi3_mps_recommendations_tpu_and_banner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. T4 (sm_75), V100 (sm_70), B200 (sm_100) must report unsupported_arch (NOT ok/available).
    for cc, gpu_name in (((7, 5), "Tesla T4"), ((7, 0), "Tesla V100"), ((10, 0), "B200")):
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_capability=lambda _i=0, _cc=cc: _cc,
            get_device_name=lambda _i=0, _n=gpu_name: _n,
        )
        fake_torch.version = types.SimpleNamespace(cuda="12.4")
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "torch")
        monkeypatch.setattr(afm_backends, "_CUDA_BACKEND_FACTORY", None)
        entry = afm_backends._probe_cuda_entry([], torch_installed=True)
        assert entry["available"] is False
        assert entry["eligible"] is False
        assert entry["reason"] == "unsupported_arch"
        assert "unsupported_arch (graceful fail-open)" in entry["details"]

    # 2. A100 (sm_80) IS eligible (and available when nvcc or prebuilt core is present).
    fake_torch_80 = types.ModuleType("torch")
    fake_torch_80.cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_capability=lambda _i=0: (8, 0),
        get_device_name=lambda _i=0: "NVIDIA A100",
    )
    fake_torch_80.version = types.SimpleNamespace(cuda="12.4")
    monkeypatch.setitem(sys.modules, "torch", fake_torch_80)
    entry_80 = afm_backends._probe_cuda_entry([], torch_installed=True)
    assert entry_80["eligible"] is True
    caps_80 = entry_80.get("capabilities") or {}
    if caps_80.get("has_prebuilt_core") or caps_80.get("has_nvcc"):
        assert entry_80["available"] is True and entry_80["reason"] == "ok"
    else:
        assert entry_80["available"] is False and entry_80["reason"] == "missing_nvcc_or_prebuilt_wheel"

    # 3. stable_abi3.so alone MUST NOT set has_prebuilt_torch_ext=True.
    fake_lib = tmp_path / "_lib"
    fake_lib.mkdir()
    (fake_lib / "libariax_formers_torch_ext_stable_abi3.so").write_bytes(b"abi3")
    (fake_lib / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "ariax_formers.wheel_manifest.v1",
                "arches": ["sm80"],
                "binaries": [
                    {
                        "kind": "torch_ext_stable_abi3",
                        "filename": "libariax_formers_torch_ext_stable_abi3.so",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AFM_CACHE_DIR", str(tmp_path / "empty_cache"))
    monkeypatch.setattr(torch_build, "_PACKAGED_LIB_DIR", fake_lib)
    monkeypatch.setattr(torch_build, "get_torch_abi_tag", lambda: ("2_16_0", "torch:2.16.0|cxx11:1|cuda:12.4|py:3.12"))
    real_backends_file = afm_backends.__file__
    monkeypatch.setattr(afm_backends, "__file__", str(tmp_path / "sub" / "backends.py"))
    try:
        readiness = afm_backends._cuda_build_readiness("sm_80", torch_installed=True)
        assert readiness["has_prebuilt_torch_ext"] is False
    finally:
        monkeypatch.setattr(afm_backends, "__file__", real_backends_file)

    # 4. TPU status filters "non_tpu".
    class _FakeTpuBackend:
        def is_available(self):
            return False

        def describe_hardware(self):
            return {"available": False, "eligible": False, "device": "non_tpu", "reason": "not_tpu"}

    monkeypatch.setattr(afm_backends, "_load_tpu_backend", lambda: _FakeTpuBackend())
    tpu_entry = afm_backends._probe_tpu_entry([])
    assert tpu_entry["name"] == "Cloud TPU"
    assert tpu_entry["arch"] is None

    # 5. Recommendations: no pip install nvidia-cuda-nvcc-cu12, no [jax] for PyTorch-only CPU, macOS MPS shown.
    monkeypatch.setattr(afm_backends, "_probe_cuda_entry", lambda *_a, **_kw: {
        "kind": "cuda",
        "available": True,
        "eligible": True,
        "name": "A100",
        "arch": "sm_80",
        "version": "12.4",
        "details": "ok",
        "reason": "ok",
        "missing_extras": ["nvcc"],
        "capabilities": {"has_prebuilt_core": False, "has_nvcc": False, "has_prebuilt_torch_ext": False, "has_python_h": True},
        "supported_precisions": ["exact"],
    })
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(afm_backends.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "torch")
    prob = afm_backends.probe_accelerators()
    joined = "\n".join(prob["recommendations"])
    assert "conda install -c conda-forge" in joined
    assert "cuda-nvcc" in joined

    monkeypatch.setattr(afm_backends, "_probe_cuda_entry", lambda *_a, **_kw: {
        "kind": "cuda",
        "available": False,
        "eligible": False,
        "name": "CPU",
        "arch": None,
        "version": None,
        "details": "not detected",
        "reason": "not_detected",
        "missing_extras": [],
        "capabilities": {},
        "supported_precisions": ["exact"],
    })
    prob_cpu = afm_backends.probe_accelerators()
    assert not any("ariax-formers[jax]" in r for r in prob_cpu["recommendations"])
    assert not any("ariax-formers[jax-cuda]" in r for r in prob_cpu["recommendations"])

    # macOS arm64 PyTorch MPS surfacing (default-ON, clean AFM_MPS=0 opt-out).
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(afm_backends.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(afm_backends, "_load_metal_backend", lambda: None)
    monkeypatch.delenv("AFM_MPS", raising=False)
    monkeypatch.delenv("AFM_MPS_EXPERIMENTAL", raising=False)
    monkeypatch.delenv("AFM_BACKEND", raising=False)
    fake_mps_torch = types.ModuleType("torch")
    fake_mps_torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_mps_torch)
    metal_entry = afm_backends._probe_metal_entry([])
    assert metal_entry["available"] is True
    assert metal_entry["capabilities"].get("torch_mps_available") is True
    assert metal_entry["capabilities"].get("mps_enabled") is True
    assert "PyTorch MPS ready" in metal_entry["details"]
    assert "AFM_MPS_EXPERIMENTAL=1" not in metal_entry["details"]

    monkeypatch.setenv("AFM_MPS", "0")
    metal_entry_off = afm_backends._probe_metal_entry([])
    assert metal_entry_off["available"] is False
    assert metal_entry_off["capabilities"].get("mps_enabled") is False
    assert "PyTorch MPS disabled" in metal_entry_off["details"]
    monkeypatch.delenv("AFM_MPS", raising=False)

    # 6. Banner emits once per process by default on non-TTY (plain text), respects AFM_BANNER=0, + ASCII fallback.
    monkeypatch.delenv("AFM_DISABLE", raising=False)
    monkeypatch.delenv("AFM_NO_BANNER", raising=False)
    monkeypatch.delenv("AFM_QUIET", raising=False)
    monkeypatch.delenv("AFM_BANNER", raising=False)
    afm_backends.reset_activation_banners()
    non_tty = io.StringIO()
    assert afm_backends.emit_startup_banner("cuda", "sm_90a", stream=non_tty) is True
    assert afm_backends.emit_startup_banner("cuda", "second call", stream=non_tty) is False
    non_tty_out = non_tty.getvalue()
    assert "ariax-formers" in non_tty_out
    assert non_tty_out.count("Powered by ariax-formers") == 1
    assert "\033[" not in non_tty_out

    afm_backends.reset_activation_banners()
    monkeypatch.setenv("AFM_BANNER", "0")
    suppressed = io.StringIO()
    assert afm_backends.emit_startup_banner("cuda", "sm_90a", stream=suppressed) is False
    assert suppressed.getvalue() == ""
    monkeypatch.delenv("AFM_BANNER", raising=False)

    class _AsciiTTY(io.StringIO):
        encoding = "ascii"

        def isatty(self) -> bool:
            return True

    afm_backends.reset_activation_banners()
    ascii_tty = _AsciiTTY()
    assert afm_backends.emit_startup_banner("metal", "Apple M4", stream=ascii_tty) is True
    ascii_out = ascii_tty.getvalue()
    assert ascii_out.isascii()
    assert "ariax-formers" in ascii_out


def test_prebuild_skips_cpu_only_torch(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    core_so = tmp_path / "core.so"
    core_so.write_bytes(b"core")
    fake_jax_build = types.ModuleType("ariax_formers.jax.build")
    fake_jax_build.build_core_lib = lambda *, cc=None, force=False: core_so
    fake_jax_build.arch_flags = lambda _cc: ("sm120a", [])

    called = {"torch_ext": False}
    fake_torch_build = types.ModuleType("ariax_formers.torch.build")
    fake_torch_build._CUDA_CC_MAP = {(12, 0): ("sm120a", 120)}
    fake_torch_build.build_torch_ext = lambda **_kw: called.__setitem__("torch_ext", True)

    fake_cpu_torch = types.ModuleType("torch")
    fake_cpu_torch.version = types.SimpleNamespace(cuda=None)
    monkeypatch.setitem(sys.modules, "torch", fake_cpu_torch)
    monkeypatch.setitem(sys.modules, "ariax_formers.jax.build", fake_jax_build)
    monkeypatch.setitem(sys.modules, "ariax_formers.torch.build", fake_torch_build)
    if "ariax_formers.jax" in sys.modules:
        monkeypatch.setattr(sys.modules["ariax_formers.jax"], "build", fake_jax_build, raising=False)
    if "ariax_formers.torch" in sys.modules:
        monkeypatch.setattr(sys.modules["ariax_formers.torch"], "build", fake_torch_build, raising=False)
    monkeypatch.setattr(afm_backends, "_safe_find_spec", lambda name: name == "torch")

    assert cli.main(["prebuild", "--backend", "cuda", "--arch", "sm120a"]) == 0
    out = capsys.readouterr().out
    assert called["torch_ext"] is False
    assert "CPU-only torch" in out


def test_hopper_wide_default_off_stderr_prints_and_comment_scrub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AFM_HOPPER_WIDE", raising=False)
    assert afm_env.hopper_wide_mode() == "off"
    hdr = (REPO_ROOT / "csrc" / "core" / "kernels" / "sm90a" / "pf_wide_diff_sm90a.cuh").read_text(encoding="utf-8")
    assert "if (!raw || raw[0] == '\\0') return AFM_HOPPER_WIDE_OFF;" in hdr
    assert "default off" in hdr

    for rel in (
        "python/ariax_formers/plugins/boltz2.py",
        "python/ariax_formers/torch/diffusion_graph.py",
        "python/ariax_formers/torch/convert.py",
        "csrc/torch_ext/afm_torch_bridge.cpp",
        "csrc/core/kernels/sm100a/tcgen05_probe_sm100a.cuh",
        "csrc/core/kernels/sm120a/mxfp8_sm120a.cuh",
        "csrc/metal_core/afm_metal_kernels.metal",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert not re.search(r"Astra|Seat 3|Silicon Scout|Clean-room", txt, flags=re.I), rel

    for rel in (
        "python/ariax_formers/plugins/boltz2.py",
        "python/ariax_formers/plugins/esmfold2.py",
        "python/ariax_formers/plugins/esmc.py",
        "python/ariax_formers/tpu/_tpu_compile.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for m in re.finditer(r"^\s*print\((.*?)\)\s*$", txt, flags=re.M | re.S):
            assert "file=sys.stderr" in m.group(1), (rel, m.group(0))


def test_resolve_cuda_include_dirs_skips_usr_include(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ariax_formers.torch import build as torch_build

    custom_inc = tmp_path / "cuda" / "include"
    custom_inc.mkdir(parents=True)
    monkeypatch.setattr(torch_build, "_candidate_cuda_roots", lambda: [Path("/usr"), tmp_path / "cuda"])
    monkeypatch.setattr(torch_build.os.path, "isdir", lambda p: str(p) in ("/usr/include", str(custom_inc)))
    monkeypatch.setattr(torch_build.os.path, "realpath", lambda p: "/usr/include" if str(p) == "/usr/include" else str(p))

    incs = torch_build._resolve_cuda_include_dirs(include_torch_cpp_ext=False)
    assert "/usr/include" not in incs
    assert str(custom_inc) in incs
