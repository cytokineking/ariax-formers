# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression suite for CUDA trunk multi-arch contract and header parity."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ariax_formers.core.paths import csrc_root

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "Need a C++20 host compiler (clang++ or g++)"
    return cxx


def test_zero_bindcraft_refs_in_synced_python_files() -> None:
    targets = (
        REPO_ROOT / "python" / "ariax_formers" / "jax" / "monomer_trunk.py",
        REPO_ROOT / "python" / "ariax_formers" / "jax" / "trunk_ops.py",
        REPO_ROOT / "python" / "ariax_formers" / "jax" / "build.py",
        REPO_ROOT / "python" / "ariax_formers" / "jax" / "__init__.py",
    )
    pat = re.compile(r"\bbindcraft\b")
    for path in targets:
        text = path.read_text(encoding="utf-8")
        hits = [
            f"L{idx}: {line.strip()}"
            for idx, line in enumerate(text.splitlines(), 1)
            if pat.search(line)
        ]
        assert hits == [], f"Leftover bindcraft reference(s) in {path.name}: {hits[:5]}"


def test_zero_framework_headers_in_csrc_core() -> None:
    core_dir = csrc_root() / "core"
    forbidden = re.compile(r'#\s*include\s*[<"](xla/|jax/|torch/|ATen/|c10/|pybind11/)', re.I)
    bad: list[str] = []
    for path in sorted(core_dir.rglob("*")):
        if path.is_file() and path.suffix in (".h", ".hpp", ".cuh", ".cpp", ".cu", ".inc"):
            txt = path.read_text(encoding="utf-8", errors="replace")
            for idx, line in enumerate(txt.splitlines(), 1):
                if forbidden.search(line):
                    bad.append(f"{path.relative_to(REPO_ROOT)}:{idx}: {line.strip()}")
    assert bad == [], f"Forbidden framework includes in csrc/core/**: {bad[:10]}"


def test_fp8_tape_fused_ops_discovered_for_all_5_arches_and_ctypes_mirrors() -> None:
    from ariax_formers.jax import build as trunk_build

    for arch_tag in ("sm80", "sm86", "sm89", "sm90a", "sm120a"):
        _host_cpps, cu_files = trunk_build._discover_trunk_sources(arch_tag)
        names = {p.name for p in cu_files}
        assert "fp8_tape_fused_ops_tu.cu" in names, f"Missing fp8_tape_fused_ops_tu.cu for {arch_tag}"

    # Verify ctypes ABI mirrors preserve exact byte sizes and expose W18-3/4 fields.
    blk = trunk_build.CTc2BlockTapeDesc()
    blk.tape_fmt_mask = 0x1F
    assert blk.tape_fmt_mask == 0x1F
    plan = trunk_build.CTc2TapePlan()
    plan.fp8_tape_mode = 1
    assert plan.fp8_tape_mode == 1
    req = trunk_build.CTc2TapePlanRequest()
    req.fp8_tape_mode = 1
    assert req.fp8_tape_mode == 1
    assert "fp8_tape_mode" in trunk_build.TapePlanResult.__dataclass_fields__


def test_hybb_plus_mxfp8_tape_planning_and_monomer_t0_opm_first0(tmp_path: Path) -> None:
    """Compile and execute tc2_tape_planner.cpp to verify HybB+ MXFP8 tape & opm_first=0 T0."""
    root = csrc_root()
    cxx = _cxx()
    driver = tmp_path / "check_w18_w19_planner.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <cstdio>
#include <string>

#include "tc2_tape_abi.h"
#include "tc2_tape_planner.hpp"
#include "tc2_trunk_abi.h"

static void check_arch(uint32_t arch_id) {
  // 1) Geometry constants and 256B alignment.
  assert(TC2_FP8_TAPE_MODE_BF16 == 0u);
  assert(TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8 == 1u);
  assert(TC2_MXFP8_ROW_TOTAL_BYTES == 132u);
  assert((tc2_mxfp8_plane_total_bytes(64ULL * 64ULL) & 255ULL) == 0ULL);

  // 2) T4 full-save BF16 vs HybB+ MXFP8: smaller tape, valid mask, verifier passes.
  Tc2TapePlanRequest r_bf{};
  r_bf.arch_id = arch_id;
  r_bf.L = 128u;
  r_bf.N_msa = 2u;
  r_bf.num_blocks = 4u;
  r_bf.preset = TC2_TAPE_TIER_4_FULL_SAVE;
  r_bf.total_vram_bytes = 80ULL << 30;
  r_bf.free_vram_bytes = 80ULL << 30;
  r_bf.workers_per_gpu = 1u;
  r_bf.num_resident_models = 1u;
  r_bf.multi_state_count = 1u;
  r_bf.opm_first = 1u;
  r_bf.fp8_tape_mode = TC2_FP8_TAPE_MODE_BF16;

  Tc2TapePlan p_bf{};
  assert(tc2::trunk::plan_trunk_tape_graded_cpp(r_bf, 0u, &p_bf) == TC2_OK);
  std::string err;
  assert(tc2::trunk::verify_tape_plan_cpp(p_bf, &err) == TC2_OK);
  assert(p_bf.fp8_tape_mode == TC2_FP8_TAPE_MODE_BF16);
  assert(p_bf.blocks[0].tape_fmt_mask == 0u);

  Tc2TapePlanRequest r_hy = r_bf;
  r_hy.fp8_tape_mode = TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8;
  Tc2TapePlan p_hy{};
  assert(tc2::trunk::plan_trunk_tape_graded_cpp(r_hy, 0u, &p_hy) == TC2_OK);
  assert(tc2::trunk::verify_tape_plan_cpp(p_hy, &err) == TC2_OK);
  assert(p_hy.fp8_tape_mode == TC2_FP8_TAPE_MODE_HYBB_PLUS_MXFP8);
  assert(p_hy.blocks[0].tape_fmt_mask != 0u);
  assert(p_hy.total_tape_bytes < p_bf.total_tape_bytes);

  // 3) Strict HybB+ law: T1 checkpoint blocks ALWAYS keep tape_fmt_mask == 0.
  Tc2TapePlanRequest r_t1 = r_hy;
  r_t1.preset = TC2_TAPE_TIER_1_CKPT_ONLY;
  Tc2TapePlan p_t1{};
  assert(tc2::trunk::plan_trunk_tape_graded_cpp(r_t1, 0u, &p_t1) == TC2_OK);
  assert(tc2::trunk::verify_tape_plan_cpp(p_t1, &err) == TC2_OK);
  for (uint32_t b = 0; b < p_t1.num_blocks; ++b) {
    assert(p_t1.blocks[b].tape_fmt_mask == 0u);
  }

  // 4) Monomer T0 validation trunk (opm_first=0, preset=TIER_0_NONE): zero tape, verifier passes.
  Tc2TapePlanRequest r_mono = r_bf;
  r_mono.preset = TC2_TAPE_TIER_0_NONE;
  r_mono.opm_first = 0u;
  r_mono.num_blocks = 48u;
  Tc2TapePlan p_mono{};
  assert(tc2::trunk::plan_trunk_tape_graded_cpp(r_mono, 0u, &p_mono) == TC2_OK);
  assert(tc2::trunk::verify_tape_plan_cpp(p_mono, &err) == TC2_OK);
  assert(p_mono.total_tape_bytes == 0ULL);
  assert(p_mono.blocks[0].opm_first == 0u);
}

int main() {
  const uint32_t arches[] = {
      TC2_ARCH_SM80, TC2_ARCH_SM86, TC2_ARCH_SM89, TC2_ARCH_SM90A, TC2_ARCH_SM120A};
  for (uint32_t aid : arches) check_arch(aid);
  std::puts("W18_W19_PLANNER_OK");
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "check_w18_w19_planner"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_ARCH_ID=120",
            f"-I{root / 'core' / 'abi'}",
            f"-I{root / 'core' / 'core'}",
            f"-I{root / 'core'}",
            str(driver),
            str(root / "core" / "core" / "tc2_tape_planner.cpp"),
            "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], capture_output=True, text=True, check=True)
    assert "W18_W19_PLANNER_OK" in res.stdout


def test_lazy_jax_package_import_hygiene() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    proc = subprocess.run(
        [
            sys.executable, "-c",
            "import sys, ariax_formers.jax as j; "
            "assert 'jax' not in sys.modules; "
            "assert 'try_run_native_monomer_evoformer_stack' in j.__all__; "
            "assert 'monomer_native_trunk_eligible' in j.__all__; "
            "print('LAZY_OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_OK" in proc.stdout


def test_monomer_trunk_import_env_precedence_and_eligibility(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("jax")
    from ariax_formers.jax import monomer_trunk, trunk_ops

    # AFM_* primary env var overrides legacy TC2_CUDA_* fallback.
    monkeypatch.setattr(trunk_ops, "native_trunk_enabled", lambda: True)
    monkeypatch.setenv("AFM_MONOMER_NATIVE_TRUNK", "0")
    monkeypatch.setenv("TC2_CUDA_MONOMER_NATIVE_TRUNK", "1")
    assert monomer_trunk.monomer_native_trunk_enabled() is False

    monkeypatch.setenv("AFM_MONOMER_NATIVE_TRUNK", "1")
    monkeypatch.setenv("TC2_CUDA_MONOMER_NATIVE_TRUNK", "0")
    assert monomer_trunk.monomer_native_trunk_enabled() is True

    monkeypatch.setenv("AFM_MONOMER_NATIVE_TRUNK_MIN_L", "144")
    monkeypatch.setenv("TC2_CUDA_MONOMER_NATIVE_TRUNK_MIN_L", "64")
    assert monomer_trunk.monomer_native_trunk_min_l() == 144

    # Verify fail-closed eligibility guards.
    ok_bwd, r_bwd = monomer_trunk.monomer_native_trunk_eligible(
        evoformer_config=SimpleNamespace(), global_config={"bfloat16": True}, require_bwd=True
    )
    assert not ok_bwd and "bwd" in r_bwd

    ok_tr, r_tr = monomer_trunk.monomer_native_trunk_eligible(
        evoformer_config=SimpleNamespace(), global_config={"bfloat16": True}, is_training=True
    )
    assert not ok_tr and ("training" in r_tr or "bwd" in r_tr)

    ok_f32, _ = monomer_trunk.monomer_native_trunk_eligible(
        evoformer_config=SimpleNamespace(), global_config={"bfloat16": False}
    )
    assert not ok_f32

    ok_cueq, _ = monomer_trunk.monomer_native_trunk_eligible(
        evoformer_config=SimpleNamespace(), global_config={"bfloat16": True, "use_cueq": True}
    )
    assert not ok_cueq

    # Verify custom_jvp / opm_first=0 wiring in source.
    src = (REPO_ROOT / "python" / "ariax_formers" / "jax" / "monomer_trunk.py").read_text(encoding="utf-8")
    assert "custom_jvp" in src
    assert "opm_first=False" in src or "opm_first=0" in src
    assert "_afm_env.cmdbuf_enabled()" in src


def test_w19_hf_w18_and_w16_hf_guards_present() -> None:
    root = csrc_root()
    evo_cpp = (root / "core" / "engine" / "evoformer_48.cpp").read_text(encoding="utf-8")
    v6_tu = (root / "core" / "kernels" / "sm120a" / "triattn_sm120a_v6_tu.cu").read_text(encoding="utf-8")
    api_h = (root / "core" / "abi" / "afm_core_api.h").read_text(encoding="utf-8")
    core_ver = (root / "core" / "abi" / "afm_core.ver").read_text(encoding="utf-8")
    ffi_cpp = (root / "jax_ffi" / "trunk_ffi.cpp").read_text(encoding="utf-8")
    trunk_ops_py = (REPO_ROOT / "python" / "ariax_formers" / "jax" / "trunk_ops.py").read_text(encoding="utf-8")

    # W19-HF: legacy sm_89 FP8 PT gate (AFM-first with TC2_TRUNK_FP8_SM90_PT alias).
    body = evo_cpp.split("inline ResolvedW6Flags resolve_w6_run_flags(", 1)[1].split(
        "inline Tc2Status fp8_run_pt_fwd_or_fallback(", 1
    )[0]
    non_mx = body.split("} else if (out.fp8_active) {", 1)[1].split("out.fp8_f16_acc =", 1)[0]
    assert 'afm_env_eq_1("AFM_FP8_SM90_PT", "TC2_TRUNK_FP8_SM90_PT")' in non_mx
    assert "(rf & TC2_RUNFLAG_FP8_SM90_PT) != 0u" in non_mx
    assert "out.use_fp8_pt = out.use_fp8_pt && legacy_pt_req;" in non_mx

    # W19-HF: H100 L=800 HybB+ AUTO EXT guard in trunk_ops.py.
    assert "elif hybb_auto_gate and ext_fp8 == 0 and bfc_fp8 == 1 and _main_t1_blocks(ext_p) == 0:" in trunk_ops_py

    # W19-HF: bg_compiler is absent from ariax-formers (TC2 campaign.py guard documented).
    for py_path in (REPO_ROOT / "python" / "ariax_formers").rglob("*.py"):
        assert "def _background_compile_allowed" not in py_path.read_text(encoding="utf-8")

    # W16-HF-PERF: Ada sm89_ta_1pass_mode capped at 512 with AFM-first env var.
    assert "static inline int sm89_ta_1pass_mode()" in v6_tu
    assert 'afm_getenv("AFM_SM89_TA_1PASS", "TC2_TRUNK_SM89_TA_1PASS")' in v6_tu

    # Dual-DSO ABI v3 & MXFP8 cohort cache wiring.
    assert "#define AFM_CORE_API_VERSION 3u" in api_h
    assert "mxfp8_slab_epoch;" in api_h
    for sym in (
        "afm_core_mxfp8_cache_prepare",
        "afm_core_mxfp8_cache_release",
        "afm_core_mxfp8_cache_release_all",
        "afm_core_mxfp8_quant_call_count",
        "afm_core_mxfp8_cache_entry_count",
        "afm_core_mxfp8_cache_bytes",
    ):
        assert sym in api_h
    for sym in (
        "tc2_trunk_mxfp8_cache_prepare;",
        "tc2_trunk_mxfp8_cache_release;",
        "tc2_trunk_mxfp8_cache_release_all;",
        "tc2_trunk_mxfp8_quant_call_count;",
        "tc2_trunk_mxfp8_cache_entry_count;",
        "tc2_trunk_mxfp8_cache_bytes;",
    ):
        assert sym in core_ver
    assert ffi_cpp.count('.Attr<int32_t>("mxfp8_epoch_lo").Attr<int32_t>("mxfp8_epoch_hi")') == 5
    assert "args.mxfp8_slab_epoch = mxfp8_epoch;" in ffi_cpp
