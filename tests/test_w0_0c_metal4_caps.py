# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 0 Track 0C tests: Metal 4 / Apple10 caps probe, dual MSL3/MSL4 loader & build cache."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from ariax_formers.metal import mps_build


def _make_fake_csrc(base: Path) -> Path:
    csrc = base / "csrc"
    core = csrc / "metal_core"
    kernels = core / "kernels"
    engine = core / "engine"
    bridge = csrc / "torch_mps_ext"
    kernels.mkdir(parents=True)
    engine.mkdir(parents=True)
    bridge.mkdir(parents=True)
    (core / "afm_metal_v1.h").write_text("// abi\n", encoding="utf-8")
    (core / "afm_metal_caps.h").write_text("// caps h\n", encoding="utf-8")
    (core / "afm_metal_pairformer_v1.h").write_text("// pf v1\n", encoding="utf-8")
    (core / "afm_metal_esmc_v1.h").write_text("// esmc v1\n", encoding="utf-8")
    (core / "afm_metal_msa_v1.h").write_text("// msa v1\n", encoding="utf-8")
    (core / "afm_metal_diffusion_v1.h").write_text("// diff v1\n", encoding="utf-8")
    (core / "afm_metal_bwd_v1.h").write_text("// bwd v1\n", encoding="utf-8")
    (core / "afm_metal_ipa_sm_v1.h").write_text("// ipa_sm v1\n", encoding="utf-8")
    (core / "afm_metal_mpnn_sparse_v1.h").write_text("// mpnn_sparse v1\n", encoding="utf-8")
    (core / "afm_metal_w8_v1.h").write_text("// w8 v1\n", encoding="utf-8")
    (core / "afm_metal_kernels.metal").write_text("// kernels\n", encoding="utf-8")
    (kernels / "afm_w8a16_m4.metal").write_text("// w8 m4\n", encoding="utf-8")
    (kernels / "afm_w8a16_sg.metal").write_text("// w8 sg\n", encoding="utf-8")
    (core / "afm_metal_core.mm").write_text("// core\n", encoding="utf-8")
    (core / "afm_metal_caps.mm").write_text("// caps mm\n", encoding="utf-8")
    (engine / "afm_metal_pairformer.mm").write_text("// pf engine v1\n", encoding="utf-8")
    (engine / "afm_metal_esmc.mm").write_text("// esmc engine v1\n", encoding="utf-8")
    (engine / "afm_metal_msa.mm").write_text("// msa engine v1\n", encoding="utf-8")
    (engine / "afm_metal_diffusion.mm").write_text("// diff engine v1\n", encoding="utf-8")
    (engine / "afm_metal_bwd.mm").write_text("// bwd engine v1\n", encoding="utf-8")
    (engine / "afm_metal_ipa_sm.mm").write_text("// ipa_sm engine v1\n", encoding="utf-8")
    (engine / "afm_metal_mpnn_sparse.mm").write_text("// mpnn_sparse engine v1\n", encoding="utf-8")
    (engine / "afm_metal_w8.mm").write_text("// w8 engine v1\n", encoding="utf-8")
    (bridge / "afm_torch_mps_bridge.mm").write_text("// bridge\n", encoding="utf-8")
    return csrc


# ---------------------------------------------------------------------------
# 1. Pure CPU tests (zero Metal/MPS runtime execution)
# ---------------------------------------------------------------------------


def test_cpu_zero_eager_accelerator_imports() -> None:
    code = r"""
import sys

class Blocker:
    def find_spec(self, fullname, path, target=None):
        top = fullname.split('.')[0]
        if top in ('torch', 'jax', 'numpy', 'metaljax'):
            raise AssertionError(f'Forbidden eager import: {fullname}')
        return None

sys.meta_path.insert(0, Blocker())
import ariax_formers.metal.mps_build as mb
assert mb.AFM_METAL_ABI_VERSION == 1
assert mb.AFM_METAL_CAPS_ABI_VERSION == 1
assert 'torch' not in sys.modules
assert 'jax' not in sys.modules
assert 'numpy' not in sys.modules
print('OK')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PY_ROOT)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert proc.stdout.strip() == "OK"


def test_cpu_c99_caps_header_and_ctypes_layout() -> None:
    header = REPO_ROOT / "csrc" / "metal_core" / "afm_metal_caps.h"
    assert header.is_file()
    code = f"""
#include <stddef.h>
#include "{header}"
int main(void) {{
    if (AFM_METAL_CAPS_ABI_VERSION != 1u) return 1;
    if (sizeof(AfmMetalDeviceCapsV1) != 168u) return 2;
    if (offsetof(AfmMetalDeviceCapsV1, max_threadgroup_memory_bytes) != 16u) return 3;
    if (offsetof(AfmMetalDeviceCapsV1, recommended_max_working_set_bytes) != 24u) return 4;
    if (offsetof(AfmMetalDeviceCapsV1, max_buffer_length) != 32u) return 5;
    if (offsetof(AfmMetalDeviceCapsV1, device_name) != 40u) return 6;
    return 0;
}}
"""
    proc = subprocess.run(
        ["clang", "-x", "c", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", "-"],
        input=code,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"C99 compile error:\n{proc.stderr}"

    s = mps_build._AfmMetalDeviceCapsV1
    assert ctypes.sizeof(s) == 168
    assert s.max_threadgroup_memory_bytes.offset == 16
    assert s.recommended_max_working_set_bytes.offset == 24
    assert s.max_buffer_length.offset == 32
    assert s.device_name.offset == 40


def test_cpu_cache_key_determinism_and_sensitivity(tmp_path: Path) -> None:
    csrc = _make_fake_csrc(tmp_path)
    files = mps_build.metal_source_files(csrc)
    base_kwargs = {
        "compiler_path": "/usr/bin/clang++",
        "compiler_version": "Apple clang version 21.0.0",
        "mac_version": "27.0.1",
        "sdk_version": "27.0",
        "compile_flags": ("-ObjC++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror"),
    }

    d0 = mps_build._compute_build_digest(files, "2.8.0", "source", **base_kwargs)
    d1 = mps_build._compute_build_digest(files, "2.8.0", "source", **base_kwargs)
    assert d0 == d1
    assert len(d0) == 16

    assert d0 != mps_build._compute_build_digest(
        files, "2.8.0", "source", **{**base_kwargs, "compiler_path": "/opt/llvm/clang++"}
    )
    assert d0 != mps_build._compute_build_digest(
        files, "2.8.0", "source", **{**base_kwargs, "compiler_version": "Apple clang version 20.0.0"}
    )
    assert d0 != mps_build._compute_build_digest(
        files, "2.8.0", "source", **{**base_kwargs, "mac_version": "26.4.0"}
    )
    assert d0 != mps_build._compute_build_digest(
        files, "2.8.0", "source", **{**base_kwargs, "sdk_version": "26.4"}
    )
    assert d0 != mps_build._compute_build_digest(
        files,
        "2.8.0",
        "source",
        **{**base_kwargs, "compile_flags": ("-ObjC++", "-std=c++20", "-O2", "-Wall", "-Wextra")},
    )

    # Editing afm_metal_caps.h or afm_metal_caps.mm must invalidate the digest.
    (csrc / "metal_core" / "afm_metal_caps.h").write_text("// caps h v2\n", encoding="utf-8")
    d_hdr = mps_build._compute_build_digest(files, "2.8.0", "source", **base_kwargs)
    assert d_hdr != d0

    (csrc / "metal_core" / "afm_metal_caps.mm").write_text("// caps mm v2\n", encoding="utf-8")
    d_mm = mps_build._compute_build_digest(files, "2.8.0", "source", **base_kwargs)
    assert d_mm != d_hdr

    # Adding or modifying a shader under csrc/metal_core/kernels/ must invalidate the digest.
    kdir = csrc / "metal_core" / "kernels"
    kdir.mkdir(exist_ok=True)
    gemm = kdir / "afm_gemm_m4.metal"
    gemm.write_text("// gemm v1\n", encoding="utf-8")
    files_k1 = mps_build.metal_source_files(csrc)
    d_k1 = mps_build._compute_build_digest(files_k1, "2.8.0", "source", **base_kwargs)
    assert d_k1 != d_mm

    gemm.write_text("// gemm v2\n", encoding="utf-8")
    d_k2 = mps_build._compute_build_digest(files_k1, "2.8.0", "source", **base_kwargs)
    assert d_k2 != d_k1


def test_cpu_multi_file_kernel_discovery(tmp_path: Path) -> None:
    csrc = _make_fake_csrc(tmp_path)
    assert [p.name for p in mps_build.discover_metal_kernel_files(csrc)] == [
        "afm_w8a16_m4.metal",
        "afm_w8a16_sg.metal",
    ]

    files_single = mps_build.metal_source_files(csrc)
    for req in (
        "abi_header",
        "caps_header",
        "w8_header",
        "kernels_metal",
        "w8a16_m4_metal",
        "w8a16_sg_metal",
        "core_mm",
        "caps_mm",
        "bridge_mm",
    ):
        assert req in files_single

    kdir = csrc / "metal_core" / "kernels"
    nested = kdir / "sub"
    nested.mkdir(parents=True)
    (kdir / "afm_gemm_m4.metal").write_text("// gemm\n", encoding="utf-8")
    (kdir / "afm_attn_m4.metal").write_text("// attn\n", encoding="utf-8")
    (nested / "afm_trimul_m4.metal").write_text("// trimul\n", encoding="utf-8")
    (kdir / "afm_common_m4.h").write_text("// common header\n", encoding="utf-8")
    (kdir / "README.txt").write_text("ignored\n", encoding="utf-8")
    (csrc / "metal_core" / "extra_helper.h").write_text("// helper\n", encoding="utf-8")
    (csrc / "metal_core" / "notes.md").write_text("ignored\n", encoding="utf-8")

    discovered = mps_build.discover_metal_kernel_files(csrc)
    rels = [p.relative_to(kdir).as_posix() for p in discovered]
    assert rels == [
        "afm_attn_m4.metal",
        "afm_gemm_m4.metal",
        "afm_w8a16_m4.metal",
        "afm_w8a16_sg.metal",
        "sub/afm_trimul_m4.metal",
    ]

    files_multi = mps_build.metal_source_files(csrc)
    assert "core/extra_helper.h" in files_multi
    assert "kernels/afm_common_m4.h" in files_multi
    assert "kernels/afm_gemm_m4.metal" in files_multi
    assert "kernels/afm_attn_m4.metal" in files_multi
    assert "kernels/sub/afm_trimul_m4.metal" in files_multi
    assert all(not k.endswith(".txt") and not k.endswith(".md") for k in files_multi)


def test_cpu_msl4_disable_env_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not mps_build.msl4_disabled_by_env({})
    for val in ("0", "false", "no", "off", ""):
        assert not mps_build.msl4_disabled_by_env({"AFM_METAL_DISABLE_MSL4": val})
    for val in ("1", "true", "YES", "on", " 1 "):
        assert mps_build.msl4_disabled_by_env({"AFM_METAL_DISABLE_MSL4": val})

    csrc = _make_fake_csrc(tmp_path)
    files = mps_build.metal_source_files(csrc)
    fixed = {
        "compiler_path": "/usr/bin/clang++",
        "compiler_version": "Apple clang version 21.0.0",
        "mac_version": "27.0.1",
        "sdk_version": "27.0",
        "compile_flags": ("-ObjC++", "-std=c++20", "-O3"),
    }
    monkeypatch.delenv("AFM_METAL_DISABLE_MSL4", raising=False)
    d_on = mps_build._compute_build_digest(files, "none", "source", **fixed)
    monkeypatch.setenv("AFM_METAL_DISABLE_MSL4", "1")
    d_off = mps_build._compute_build_digest(files, "none", "source", **fixed)
    assert d_on == d_off


# ---------------------------------------------------------------------------
# 2. Live Apple Silicon MPS / Metal 4 tests (never executed under `-k cpu`)
# ---------------------------------------------------------------------------

def _require_live_mps() -> None:
    if not mps_build.is_macos_arm64():
        pytest.skip("No live Apple Silicon MPS device")
    try:
        import torch

        ok = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        ok = False
    if not ok:
        pytest.skip("No live Apple Silicon MPS device")


@pytest.mark.gpu
def test_mps_query_device_caps_m5_max() -> None:
    _require_live_mps()
    res = mps_build.build_metal_mps_backend(werror=True, build_torch_ext=False)
    assert res.core_dylib.is_file()

    caps = mps_build.query_metal_device_caps(dylib_path=res.core_dylib)
    assert caps["abi_version"] == 1
    assert caps["struct_size"] == 168
    assert caps["supports_metal3"] == 1
    if caps["gpu_family_apple10"]:
        assert caps["gpu_family_apple9"] == 1
        assert caps["supports_metal4"] == 1
        assert caps["msl4_compile_ok"] == 1
        assert caps["supports_mpp_matmul2d_bf16"] == 1
        assert caps["supports_mpp_matmul2d_f16"] == 1
    assert caps["max_threadgroup_memory_bytes"] >= 32768
    assert caps["recommended_max_working_set_bytes"] > 0
    assert caps["max_buffer_length"] > 0
    assert len(caps["device_name"]) > 0


@pytest.mark.gpu
def test_mps_disable_msl4_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_live_mps()
    res = mps_build.build_metal_mps_backend(werror=True, build_torch_ext=False)
    monkeypatch.setenv("AFM_METAL_DISABLE_MSL4", "1")
    caps = mps_build.query_metal_device_caps(dylib_path=res.core_dylib)
    if caps["gpu_family_apple10"]:
        assert caps["supports_metal4"] == 1
    assert caps["msl4_compile_ok"] == 0
    assert caps["supports_mpp_matmul2d_bf16"] == 0
    assert caps["supports_mpp_matmul2d_f16"] == 0


@pytest.mark.gpu
def test_mps_binary_archive_cache_creation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _require_live_mps()
    caps_h = REPO_ROOT / "csrc" / "metal_core" / "afm_metal_caps.h"
    caps_mm = REPO_ROOT / "csrc" / "metal_core" / "afm_metal_caps.mm"
    driver_mm = tmp_path / "archive_probe.mm"
    driver_bin = tmp_path / "archive_probe"
    archive_dir = tmp_path / "archives"

    driver_mm.write_text(
        f"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "{caps_h}"
int main(void) {{
  @autoreleasepool {{
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSString* src = @"#include <metal_stdlib>\\nusing namespace metal;\\n"
                     "kernel void k_id(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ x[i] = x[i]; }}\\n";
    NSString* err = nil;
    id<MTLLibrary> lib = afm_metal_compile_library_v1(dev, src, 3u, 1u, true, nil, &err);
    if (!lib) return 2;
    id<MTLComputePipelineState> p1 = afm_metal_new_pso_cached_v1(dev, lib, @"k_id", @"test_src_v1", &err);
    if (!p1) return 3;
    id<MTLComputePipelineState> p2 = afm_metal_new_pso_cached_v1(dev, lib, @"k_id", @"test_src_v1", &err);
    if (!p2) return 4;
    return 0;
  }}
}}
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            "clang++",
            "-ObjC++",
            "-std=c++20",
            "-O2",
            "-fobjc-arc",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(caps_h.parent),
            str(caps_mm),
            str(driver_mm),
            "-framework",
            "Metal",
            "-framework",
            "Foundation",
            "-o",
            str(driver_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    env = dict(os.environ)
    env["AFM_METAL_ARCHIVE_DIR"] = str(archive_dir)
    env.pop("AFM_METAL_ARCHIVE_DISABLE", None)
    run_proc = subprocess.run([str(driver_bin)], env=env, capture_output=True, text=True, check=False)
    assert run_proc.returncode == 0, f"probe failed rc={run_proc.returncode}: {run_proc.stderr}"
    archives = list(archive_dir.glob("*.metalarchive"))
    assert len(archives) >= 1

    # Verify disable toggle works seamlessly.
    monkeypatch.setenv("AFM_METAL_ARCHIVE_DISABLE", "1")
    disabled_dir = tmp_path / "archives_disabled"
    env["AFM_METAL_ARCHIVE_DIR"] = str(disabled_dir)
    env["AFM_METAL_ARCHIVE_DISABLE"] = "1"
    run_proc2 = subprocess.run([str(driver_bin)], env=env, capture_output=True, text=True, check=False)
    assert run_proc2.returncode == 0
    assert not disabled_dir.exists()
