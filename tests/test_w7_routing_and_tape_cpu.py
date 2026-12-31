# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Worker W7-A CPU verification suite:
  1. Zero-sync-on-hit, capture-safe mask provenance classifier & LRU cache.
  2. ProteinHunter outer-product separable & all-valid mask tagging.
  3. Granular route & seam telemetry packing (56B AfmPfRouteStats + ops.py).
  4. C++20 (-Werror) ABI, HD!=C_z + qkvg_b scratch, TRIMUL_MXFP8, DIFF_* flags,
     AfmPfDiffFwdArgsV2, vram_budget_bytes tape plan, and Seam 1 scratch order.
  5. PLM ESM2_OP_FLAGS TAPE_AUTO default & T1 sizing for ESM2-3B-scale shapes.
  6. Protenix v2 default (c_z=256, H_tri=4, D_tri=32) accepted by plugin & convert.py.
  7. convert.py O(1) frozen-plan hot path & invalidation on load_state_dict/mutate/grad/train.
  8. convert.py multi-seed fp32_3way verify & mask provenance preservation across crops.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path
import shutil
import subprocess
import types

import pytest
import torch
import torch.nn as nn

from ariax_formers.plugins import boltz2 as boltz2_plugin
from ariax_formers.plugins import protenix as protenix_plugin
from ariax_formers.torch import ops as torch_ops

afm_convert = importlib.import_module("ariax_formers.torch.convert")
from ariax_formers.torch.ops import (
    ESM2_OP_FLAGS,
    EsmcFlag,
    FallbackReason,
    ModelKind,
    OpFlag,
    RouteKind,
    _query_esmc_tape_bytes_meta,
    get_last_pf_route_stats,
    resolve_pf_vram_budget_bytes,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _find_cxx() -> str:
    for cand in ("clang++", "g++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    pytest.skip("No host C++ compiler found")


# ---------------------------------------------------------------------------
# 1. Safe mask provenance classifier & cache
# ---------------------------------------------------------------------------


def test_mask_provenance_classifier_types_cache_version_and_holes(monkeypatch: pytest.MonkeyPatch):
    boltz2_plugin.clear_mask_provenance_cache()
    bit_all = int(OpFlag.MASK_ALL_VALID)
    bit_sep = int(OpFlag.MASK_SEPARABLE_PADDED)

    # All-valid across float, uint8, and bool dtypes.
    for dt in (torch.float32, torch.uint8, torch.bool):
        pm = torch.ones((1, 8, 8), dtype=dt)
        sm = torch.ones((1, 8), dtype=dt)
        flags1 = boltz2_plugin._resolve_op_mask_flags(pair_mask=pm, seq_mask=sm, has_seq_mask=True)
        assert flags1 == bit_all
        st1 = boltz2_plugin.get_mask_provenance_cache_stats()
        scans_after_first = st1["scans"]
        hits_after_first = st1["hits"]
        # Second call MUST hit cache with 0 additional scans!
        flags2 = boltz2_plugin._resolve_op_mask_flags(pair_mask=pm, seq_mask=sm, has_seq_mask=True)
        assert flags2 == bit_all
        st2 = boltz2_plugin.get_mask_provenance_cache_stats()
        assert st2["scans"] == scans_after_first
        assert st2["hits"] > hits_after_first

    # In-place mutation bumps _version and MUST invalidate cache!
    pm_mut = torch.ones((1, 6, 6), dtype=torch.float32)
    sm_mut = torch.ones((1, 6), dtype=torch.float32)
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_mut, seq_mask=sm_mut, has_seq_mask=True) == bit_all
    pm_mut[0, 2, 4] = 0.0  # Arbitrary hole!
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_mut, seq_mask=sm_mut, has_seq_mask=True) == 0

    # Separable outer-product mask (padded suffix) -> MASK_SEPARABLE_PADDED.
    sm_pad = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]], dtype=torch.float32)
    pm_pad = sm_pad.unsqueeze(-1) * sm_pad.unsqueeze(-2)
    boltz2_plugin.clear_mask_provenance_cache()
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_pad, seq_mask=sm_pad, has_seq_mask=True) == bit_sep
    scans_sep = boltz2_plugin.get_mask_provenance_cache_stats()["scans"]
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_pad, seq_mask=sm_pad, has_seq_mask=True) == bit_sep
    assert boltz2_plugin.get_mask_provenance_cache_stats()["scans"] == scans_sep

    # Non-separable 2D masks MUST stay untagged (return 0): hole, asymmetric, packed batch.
    pm_hole = pm_pad.clone()
    pm_hole[0, 1, 2] = 0.0
    pm_hole[0, 2, 1] = 0.0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_hole, seq_mask=sm_pad, has_seq_mask=True) == 0

    pm_asym = torch.ones((1, 4, 4), dtype=torch.float32)
    pm_asym[0, 0, 3] = 0.0
    sm_4 = torch.ones((1, 4), dtype=torch.float32)
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_asym, seq_mask=sm_4, has_seq_mask=True) == 0

    pm_packed = torch.zeros((1, 4, 4), dtype=torch.float32)
    pm_packed[0, :2, :2] = 1.0
    pm_packed[0, 2:, 2:] = 1.0
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_packed, seq_mask=sm_4, has_seq_mask=True) == 0

    # Existing _afm_mask_kind tag is trusted with 0 scans (accepts both "separable_padded" and "separable").
    boltz2_plugin.clear_mask_provenance_cache()
    pm_tag_all = torch.zeros((1, 3, 3), dtype=torch.float32)
    pm_tag_all._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    sm_tag_all = torch.zeros((1, 3), dtype=torch.float32)
    sm_tag_all._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_tag_all, seq_mask=sm_tag_all, has_seq_mask=True) == bit_all
    assert boltz2_plugin.get_mask_provenance_cache_stats()["scans"] == 0

    pm_tag_sep = torch.zeros((1, 3, 3), dtype=torch.float32)
    sm_tag_sep = torch.zeros((1, 3), dtype=torch.float32)
    boltz2_plugin._bind_separable_mask_tag(pm_tag_sep, sm_tag_sep)
    sm_tag_sep._afm_mask_kind = "separable"  # type: ignore[attr-defined]
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_tag_sep, seq_mask=sm_tag_sep, has_seq_mask=True) == bit_sep
    assert boltz2_plugin.get_mask_provenance_cache_stats()["scans"] == 0

    # Capture safety: cache miss inside CUDA graph capture skips scanning and returns 0.
    boltz2_plugin.clear_mask_provenance_cache()
    monkeypatch.setattr(boltz2_plugin, "_is_tensor_stream_capturing", lambda _t: True)
    pm_cap = torch.ones((1, 5, 5), dtype=torch.float32)
    sm_cap = torch.ones((1, 5), dtype=torch.float32)
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_cap, seq_mask=sm_cap, has_seq_mask=True) == 0
    st_cap = boltz2_plugin.get_mask_provenance_cache_stats()
    assert st_cap["scans"] == 0
    assert st_cap["skips_capture"] >= 1




# ---------------------------------------------------------------------------
# 2. Granular route telemetry, vram budget helper & ESM2 TAPE_AUTO
# ---------------------------------------------------------------------------


def test_ops_route_stats_vram_budget_and_esm2_tape_auto(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(torch_ops, "get_loaded_torch_ext", lambda: None)
    with torch_ops._NATIVE_PF_LOCK:
        prev_ext = torch_ops._LAST_CUDA_EXT
        torch_ops._LAST_CUDA_EXT = None
    try:
        st = get_last_pf_route_stats()
    finally:
        with torch_ops._NATIVE_PF_LOCK:
            torch_ops._LAST_CUDA_EXT = prev_ext

    for key in (
        "v1_trimul_blocks",
        "v1_triattn_blocks",
        "seam1_blocks",
        "seam25_blocks",
        "pairtrans_bf16_blocks",
        "pairtrans_mxfp8_blocks",
        "trimul_mxfp8_blocks",
        "tape_tier",
        "tape_bytes",
    ):
        assert key in st and st[key] == 0

    # resolve_pf_vram_budget_bytes honors AFM_PF_VRAM_BUDGET_MB and safe auto cap.
    monkeypatch.delenv("AFM_PF_VRAM_BUDGET_MB", raising=False)
    assert resolve_pf_vram_budget_bytes("auto", torch.device("cpu")) == (3584 << 20)
    assert resolve_pf_vram_budget_bytes(0.0, torch.device("cpu")) == 0
    assert resolve_pf_vram_budget_bytes(2.0, torch.device("cpu")) == (2 << 30)
    monkeypatch.setenv("AFM_PF_VRAM_BUDGET_MB", "1536")
    assert resolve_pf_vram_budget_bytes("auto", torch.device("cpu")) == (1536 << 20)
    monkeypatch.setenv("AFM_PF_VRAM_BUDGET_MB", "0")
    assert resolve_pf_vram_budget_bytes(4.0, torch.device("cpu")) == 0

    # ESM2_OP_FLAGS is strictly architectural (NO TAPE_AUTO baked in).
    assert not bool(ESM2_OP_FLAGS & int(EsmcFlag.TAPE_AUTO))
    esm2_auto_flags = ESM2_OP_FLAGS | int(EsmcFlag.TAPE_AUTO)
    class _FakeCudaTensor:
        is_cuda = True
        shape = (1, 1024, 2560)  # ESM2-3B hidden width

    t_auto = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=esm2_auto_flags,
        vram_budget_bytes=0,
    )
    t_res = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=int(EsmcFlag.ACT_GELU | EsmcFlag.TAPE_RESIDENT),
        vram_budget_bytes=0,
    )
    t_t0 = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=int(EsmcFlag.ACT_GELU),
        vram_budget_bytes=0,
    )
    # 1024x2560x36 fits inside the 3 GiB default budget; verify L=256 also uses T1!
    class _FakeCudaTensor256:
        is_cuda = True
        shape = (1, 256, 2560)

    t256_auto = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor256(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=esm2_auto_flags,
        vram_budget_bytes=0,
    )
    t256_res = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor256(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=int(EsmcFlag.ACT_GELU | EsmcFlag.TAPE_RESIDENT),
        vram_budget_bytes=0,
    )
    t256_t0 = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor256(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=int(EsmcFlag.ACT_GELU),
        vram_budget_bytes=0,
    )
    # ESM2-3B at L=1024 fits inside the 3 GiB default budget (~1.89 GiB -> T1);
    # at L=2048 (~3.78 GiB > 3 GiB) TAPE_AUTO safely drops back to T0.
    class _FakeCudaTensor2048:
        is_cuda = True
        shape = (1, 2048, 2560)

    t2048_auto = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor2048(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=esm2_auto_flags,
        vram_budget_bytes=0,
    )
    t2048_t0 = _query_esmc_tape_bytes_meta(
        _FakeCudaTensor2048(),  # type: ignore[arg-type]
        n_layers=36,
        n_heads=40,
        save_for_bwd=True,
        ff_hidden=10240,
        op_flags=int(EsmcFlag.ACT_GELU),
        vram_budget_bytes=0,
    )
    assert t_auto == t_res and t_auto > t_t0
    assert t256_auto == t256_res and t256_auto > t256_t0
    assert t2048_auto == t2048_t0


# ---------------------------------------------------------------------------
# 3. C++20 (-Werror) ABI, HD!=C_z, TRIMUL_MXFP8, DIFF_*, telemetry & budget
# ---------------------------------------------------------------------------


def test_cpp_engine_routing_abi_mxfp8_trimul_and_seam1(tmp_path: Path):
    cxx = _find_cxx()
    core_root = _repo_root() / "csrc" / "core"
    api_cpp = core_root / "core" / "afm_pairformer_api.cpp"
    engine_cpp = core_root / "engine" / "pairformer_engine.cpp"

    driver = tmp_path / "test_w7_driver.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include "abi/afm_pairformer_v2_api.h"
#include "engine/pairformer_engine.hpp"

using namespace ariax_formers::pf;

static AfmPfConfig make_cfg(uint32_t arch, uint32_t L, uint32_t cz, uint32_t cmid,
                            uint32_t htri, uint32_t dtri, uint64_t flags) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(AfmPfConfig);
  c.arch_id = arch;
  c.model_kind = AFM_PF_MODEL_PROTENIX_V2;
  c.num_blocks = 2;
  c.L = L;
  c.B_samples = 1;
  c.C_z = cz;
  c.C_z_mid = cmid;
  c.C_s = 0;
  c.H_tri = htri;
  c.D_tri = dtri;
  c.trans_factor = 4;
  c.op_flags = flags;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
  return c;
}

int main() {
  // 1) ABI sizes and flag uniqueness.
  static_assert(sizeof(AfmPfConfig) == 144, "AfmPfConfig size");
  static_assert(sizeof(AfmPfRouteStats) == 56, "AfmPfRouteStats size");
  static_assert(sizeof(AfmPfDiffFwdArgs) == 264, "AfmPfDiffFwdArgs size");
  static_assert(sizeof(AfmPfDiffFwdArgsV2) == 272, "AfmPfDiffFwdArgsV2 size");
  static_assert(AFM_PF_OP_TRIMUL_MXFP8 == (1ULL << 29));
  static_assert(AFM_PF_OP_DIFF_SCOND_BROADCAST_B == (1ULL << 30));
  static_assert(AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS == (1ULL << 31));
  static_assert(AFM_PF_OP_VALID_MASK == ((1ULL << 39) - 1ULL));

  // 2) Lossless granular telemetry packing inside 56B AfmPfRouteStats.reserved.
  uint64_t packed = afm_pf_pack_route_telemetry(48, 48, 12, 6, 32, 16, 0x05, 8);
  uint32_t v1_tm = 0, v1_ta = 0, s1 = 0, s25 = 0, pt_bf = 0, pt_mx = 0, tier = 0, tm_mx = 0;
  assert(afm_pf_unpack_route_telemetry(packed, &v1_tm, &v1_ta, &s1, &s25, &pt_bf, &pt_mx, &tier, &tm_mx) == 1);
  assert(v1_tm == 48 && v1_ta == 48 && s1 == 12 && s25 == 6 && pt_bf == 32 && pt_mx == 16 && tier == 5 && tm_mx == 8);
  assert(afm_pf_unpack_route_telemetry(0ULL, &v1_tm, &v1_ta, &s1, &s25, &pt_bf, &pt_mx, &tier, &tm_mx) == 0);

  // 3) Relaxed HD != C_z (Protenix v2 default: c_z=256, H_tri=4, D_tri=32) accepted generically,
  //    strictly excluded from has_v1_pair_c128; HD > C_z sizes qkvg_b with max(C_z, HD).
  {
    AfmPfConfig pv2 = make_cfg(120, 64, 256, 128, 4, 32, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_MASK_ALL_VALID);
    PfBlockLayout blk{};
    AfmPfSizes sz{};
    assert(pf_compute_layout(pv2, &blk, &sz) == AFM_PF_OK);
    assert(blk.has_v1_pair_c128 == 0);
    // Reject bad HD (not multiple of 32).
    AfmPfConfig bad_hd = make_cfg(120, 64, 256, 128, 3, 16, AFM_PF_OP_TRANS_SWIGLU);
    assert(pf_validate_config(bad_hd) == AFM_PF_ERR_INVALID_ARG);
    // Reject HD > C_z under-sized check: ensure scratch grows when HD > C_z.
    AfmPfConfig hd_small = make_cfg(120, 64, 128, 0, 4, 32, AFM_PF_OP_SKIP_TRIMUL | AFM_PF_OP_TRANS_SWIGLU);
    AfmPfConfig hd_big = make_cfg(120, 64, 128, 0, 16, 64, AFM_PF_OP_SKIP_TRIMUL | AFM_PF_OP_TRANS_SWIGLU);
    AfmPfSizes sz_small{}, sz_big{};
    assert(pf_compute_layout(hd_small, nullptr, &sz_small) == AFM_PF_OK);
    assert(pf_compute_layout(hd_big, nullptr, &sz_big) == AFM_PF_OK);
    assert(sz_big.fwd_scratch_bytes > sz_small.fwd_scratch_bytes);
  }

  // 4) Opt-in AFM_PF_OP_TRIMUL_MXFP8 validation & slab layout separation.
  {
    // Rejected without FAST_MXFP8.
    AfmPfConfig bad_no_mx = make_cfg(120, 64, 256, 128, 8, 32, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_TRIMUL_MXFP8);
    assert(pf_validate_config(bad_no_mx) == AFM_PF_ERR_INVALID_ARG);
    // Rejected on sm_90.
    AfmPfConfig bad_arch = make_cfg(90, 64, 256, 128, 8, 32, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8);
    assert(pf_validate_config(bad_arch) == AFM_PF_ERR_UNSUPPORTED_ARCH);
    // PairTrans-only FAST_MXFP8 unchanged vs opt-in FAST_MXFP8 | TRIMUL_MXFP8 adds TriMul E4M3/UE8M0 weights.
    AfmPfConfig pt_mx = make_cfg(120, 64, 256, 128, 8, 32, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    AfmPfConfig tm_mx = make_cfg(120, 64, 256, 128, 8, 32, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_FAST_MXFP8 | AFM_PF_OP_TRIMUL_MXFP8 | AFM_PF_OP_MASK_ALL_VALID);
    PfBlockLayout b_pt{}, b_tm{};
    AfmPfSizes s_pt{}, s_tm{};
    assert(pf_compute_layout(pt_mx, &b_pt, &s_pt) == AFM_PF_OK);
    assert(pf_compute_layout(tm_mx, &b_tm, &s_tm) == AFM_PF_OK);
    assert(b_pt.tm_out.has_mxfp8 == 0 && b_pt.pair_trans.has_mxfp8 == 1);
    assert(b_tm.tm_out.has_mxfp8 == 1 && b_tm.tm_in.has_mxfp8 == 1 && b_tm.pair_trans.has_mxfp8 == 1);
    assert(s_tm.slab_bytes > s_pt.slab_bytes);
    assert(b_tm.bwd_supported == 0);
  }

  // 5) Additive Diffusion flags & AfmPfDiffFwdArgsV2 validation.
  {
    AfmPfConfig non_diff = make_cfg(120, 32, 128, 128, 4, 32, AFM_PF_OP_DIFF_SCOND_BROADCAST_B);
    assert(pf_validate_config(non_diff) == AFM_PF_ERR_INVALID_ARG);
    AfmPfConfig non_diff2 = make_cfg(120, 32, 128, 128, 4, 32, AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS);
    assert(pf_validate_config(non_diff2) == AFM_PF_ERR_INVALID_ARG);

    AfmPfConfig dcfg{};
    dcfg.struct_bytes = sizeof(AfmPfConfig);
    dcfg.arch_id = 120;
    dcfg.model_kind = AFM_PF_MODEL_DIFFUSION;
    dcfg.num_blocks = 2;
    dcfg.L = 32;
    dcfg.B_samples = 2;
    dcfg.C_z = 128;
    dcfg.C_s = 256;
    dcfg.H_s = 8;
    dcfg.D_s = 32;
    dcfg.trans_factor = 2;
    dcfg.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_DIFF_SCOND_BROADCAST_B;
    dcfg.ln_eps_f32 = 1e-5f;
    dcfg.norm_pair = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
    dcfg.norm_single = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
    dcfg.norm_msa = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
    assert(pf_validate_config(dcfg) == AFM_PF_OK);
    // Now wired: null pointers fail with AFM_PF_ERR_INVALID_ARG instead of UNSUPPORTED.
    AfmPfDiffFwdArgsV2 dv2{};
    dv2.base.struct_bytes = sizeof(AfmPfDiffFwdArgsV2);
    dv2.base.cfg = dcfg;
    assert(pf_diff_transformer_fwd(reinterpret_cast<const AfmPfDiffFwdArgs*>(&dv2), nullptr) == AFM_PF_ERR_INVALID_ARG);

    // DIFF_PRECOMP_E4M3_BIAS requires SINGLE_PRECOMPUTED_BIAS, V2 args, pair_bias_scales_in != nullptr, z_in == nullptr.
    dcfg.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN |
                    AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS |
                    AFM_PF_OP_DIFF_SCOND_BROADCAST_B;
    dcfg.C_z = 0;
    AfmPfSizes dsz{};
    assert(pf_compute_layout(dcfg, nullptr, &dsz) == AFM_PF_OK);
    auto fp = [](uintptr_t p) { return reinterpret_cast<void*>(p << 32); };
    AfmPfDiffFwdArgsV2 ev2{};
    ev2.base.struct_bytes = sizeof(AfmPfDiffFwdArgsV2);
    ev2.base.cfg = dcfg;
    ev2.base.a_in = fp(1);
    ev2.base.a_out = fp(2);
    ev2.base.s_cond = fp(3);
    ev2.base.pair_bias_in = fp(4);
    ev2.base.slab = fp(0x10);
    ev2.base.slab_bytes = dsz.slab_bytes;
    ev2.base.scratch = fp(0x100);
    ev2.base.scratch_bytes = dsz.fwd_scratch_bytes;
    ev2.base.cublas_ws = fp(0x400);
    ev2.base.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    // Missing pair_bias_scales_in -> INVALID_ARG.
    assert(pf_diff_transformer_fwd(reinterpret_cast<const AfmPfDiffFwdArgs*>(&ev2), nullptr) == AFM_PF_ERR_INVALID_ARG);
    // Non-null z_in with DIFF_PRECOMP_E4M3_BIAS -> INVALID_ARG.
    ev2.pair_bias_scales_in = static_cast<const float*>(fp(5));
    ev2.base.z_in = fp(6);
    assert(pf_diff_transformer_fwd(reinterpret_cast<const AfmPfDiffFwdArgs*>(&ev2), nullptr) == AFM_PF_ERR_INVALID_ARG);
    // Valid V2 args pass validation (reach -DTC2_HAS_CUDA=0 stub return UNSUPPORTED_ARCH).
    ev2.base.z_in = nullptr;
    assert(pf_diff_transformer_fwd(reinterpret_cast<const AfmPfDiffFwdArgs*>(&ev2), nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
    // Non-V2 struct with DIFF_PRECOMP_E4M3_BIAS -> INVALID_ARG.
    AfmPfDiffFwdArgs ev1 = ev2.base;
    ev1.struct_bytes = sizeof(AfmPfDiffFwdArgs);
    assert(pf_diff_transformer_fwd(&ev1, nullptr) == AFM_PF_ERR_INVALID_ARG);
    // Unexpected pair_bias_scales_in without DIFF_PRECOMP_E4M3_BIAS -> INVALID_ARG.
    ev2.base.cfg.op_flags &= ~AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS;
    assert(pf_diff_transformer_fwd(reinterpret_cast<const AfmPfDiffFwdArgs*>(&ev2), nullptr) == AFM_PF_ERR_INVALID_ARG);
    // Broadcast with B>1 and no precomputed bias / COMP_HBM_STORAGE -> UNSUPPORTED.
    AfmPfDiffFwdArgsV2 bno{};
    bno.base.struct_bytes = sizeof(AfmPfDiffFwdArgsV2);
    bno.base.cfg = dcfg;
    bno.base.cfg.C_z = 128;
    bno.base.cfg.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_ADALN | AFM_PF_OP_DIFF_SCOND_BROADCAST_B;
    AfmPfSizes bsz{};
    assert(pf_compute_layout(bno.base.cfg, nullptr, &bsz) == AFM_PF_OK);
    bno.base.a_in = fp(1);
    bno.base.a_out = fp(2);
    bno.base.s_cond = fp(3);
    bno.base.z_in = fp(4);
    bno.base.slab = fp(0x10);
    bno.base.slab_bytes = bsz.slab_bytes;
    bno.base.scratch = fp(0x100);
    bno.base.scratch_bytes = bsz.fwd_scratch_bytes;
    bno.base.cublas_ws = fp(0x400);
    bno.base.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    // Wave 11: Broadcast with B>1 and raw z_in (C_z=128) is now supported -> reaches stub UNSUPPORTED_ARCH.
    assert(pf_diff_transformer_fwd(reinterpret_cast<const AfmPfDiffFwdArgs*>(&bno), nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  }

  // 6) vram_budget_bytes propagates through pf_compute_layout & selects T1 when generous.
  {
    AfmPfConfig bz = make_cfg(120, 128, 128, 128, 4, 32, AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB);
    bz.model_kind = AFM_PF_MODEL_BOLTZ2;
    bz.num_blocks = 8;
    bz.C_s = 384;
    bz.H_s = 16;
    bz.D_s = 24;
    AfmPfSizes s_t0{}, s_auto{};
    afm_pf_set_vram_budget_bytes(&bz, 0ULL);
    assert(pf_compute_layout(bz, nullptr, &s_t0) == AFM_PF_OK);
    afm_pf_set_vram_budget_bytes(&bz, 2ULL << 30);
    assert(pf_compute_layout(bz, nullptr, &s_auto) == AFM_PF_OK);
    assert(s_auto.bwd_tape_bytes >= s_t0.bwd_tape_bytes);
    assert(s_auto.bwd_tape_bytes <= (2ULL << 30));
    assert(s_t0.reserved[0] == 0ULL);
    assert(s_auto.reserved[0] != 0ULL);
  }

  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "test_w7_driver"
    cmd = [
        cxx,
        "-std=c++20",
        "-O2",
        "-DTC2_HAS_CUDA=0",
        "-Wall",
        "-Wextra",
        "-Werror",
        f"-I{core_root}",
        str(driver),
        str(api_cpp),
        str(engine_cpp),
        "-o",
        str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"Run failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"


# ---------------------------------------------------------------------------
# 4. Protenix v2 default (c_z=256, H_tri=4, D_tri=32) accepted
# ---------------------------------------------------------------------------


class _MiniSwiGlu(nn.Module):
    def __init__(self, c: int, h: int) -> None:
        super().__init__()
        self.layernorm = nn.LayerNorm(c)
        self.linear_a = nn.Linear(c, h, bias=False)
        self.linear_b = nn.Linear(c, h, bias=False)
        self.linear_no_bias = nn.Linear(h, c, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.layernorm(x)
        return self.linear_no_bias(torch.nn.functional.silu(self.linear_a(y)) * self.linear_b(y))


class _MiniTriMul(nn.Module):
    def __init__(self, c_z: int, c_mid: int) -> None:
        super().__init__()
        self.layer_norm_in = nn.LayerNorm(c_z)
        self.layer_norm_out = nn.LayerNorm(c_mid)
        self.linear_a_p = nn.Linear(c_z, c_mid, bias=False)
        self.linear_a_g = nn.Linear(c_z, c_mid, bias=False)
        self.linear_b_p = nn.Linear(c_z, c_mid, bias=False)
        self.linear_b_g = nn.Linear(c_z, c_mid, bias=False)
        self.linear_g = nn.Linear(c_z, c_z, bias=False)
        self.linear_z = nn.Linear(c_mid, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return z


class _MiniTriAttn(nn.Module):
    def __init__(self, c_z: int, h_tri: int, d_tri: int) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(c_z)
        self.linear_q = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_k = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_v = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_g = nn.Linear(c_z, h_tri * d_tri, bias=False)
        self.linear_b = nn.Linear(c_z, h_tri, bias=False)
        self.linear_o = nn.Linear(h_tri * d_tri, c_z, bias=False)

    def forward(self, z: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return z


class _MiniApb(nn.Module):
    def __init__(self, c_s: int, c_z: int, h_s: int) -> None:
        super().__init__()
        self.layernorm_a = nn.LayerNorm(c_s)
        self.layernorm_z = nn.LayerNorm(c_z)
        self.linear_z = nn.Linear(c_z, h_s, bias=False)
        self.linear_q = nn.Linear(c_s, c_s, bias=True)
        self.linear_k = nn.Linear(c_s, c_s, bias=False)
        self.linear_v = nn.Linear(c_s, c_s, bias=False)
        self.linear_g = nn.Linear(c_s, c_s, bias=False)
        self.linear_o = nn.Linear(c_s, c_s, bias=False)


class _MiniProtenixV2Block(nn.Module):
    def __init__(self, c_z: int = 256, c_mid: int = 128, c_s: int = 384, h_tri: int = 4, d_tri: int = 32, h_s: int = 16) -> None:
        super().__init__()
        self.tri_mul_out = _MiniTriMul(c_z, c_mid)
        self.tri_mul_in = _MiniTriMul(c_z, c_mid)
        self.tri_att_start = _MiniTriAttn(c_z, h_tri, d_tri)
        self.tri_att_end = _MiniTriAttn(c_z, h_tri, d_tri)
        self.pair_transition = _MiniSwiGlu(c_z, c_z * 4)
        self.attention_pair_bias = _MiniApb(c_s, c_z, h_s)
        self.single_transition = _MiniSwiGlu(c_s, c_s * 4)

    def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None = None):
        return s, z


class _MiniProtenixV2Stack(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_MiniProtenixV2Block() for _ in range(2)])

    def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None = None):
        for blk in self.blocks:
            s, z = blk(s, z, pair_mask=pair_mask)
        return s, z


def test_protenix_v2_default_hd_ne_cz_accepted():
    mod = _MiniProtenixV2Stack().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    spec = protenix_plugin.detect_protenix_module(mod)
    assert spec is not None
    assert spec.variant == "v2"
    assert spec.model_kind == int(ModelKind.PROTENIX_V2)
    assert spec.c_z == 256 and spec.h_tri == 4 and spec.d_tri == 32

    descs = afm_convert.inspect_model(mod)
    # Candidate is accepted (NOT rejected with h_tri_d_tri_mismatch_c_z).
    assert not any(d.reason == "h_tri_d_tri_mismatch_c_z" for d in descs)


# ---------------------------------------------------------------------------
# 5. convert.py O(1) hot path & multi-seed fp32_3way verify
# ---------------------------------------------------------------------------


class _DummyPf(nn.Module):
    def __init__(self, n_blocks: int = 2, c_s: int = 8, c_z: int = 8) -> None:
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(c_s), requires_grad=False) for _ in range(40)])
        self.n_blocks = n_blocks
        self.c_s = c_s
        self.c_z = c_z
        self.seen_calls: list[tuple[int, int]] = []

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask=None, pair_mask=None):
        self.seen_calls.append((int(z.shape[-2]), int(s.shape[-2])))
        return s + 0.0, z + 0.0


def _make_state(mod: _DummyPf, *, verify: bool = False):
    arch = afm_convert.ArchitectureDescriptor(
        family="pairformer",
        dialect="boltz2",
        model_kind=int(ModelKind.BOLTZ2),
        n_blocks=mod.n_blocks,
        C_z=mod.c_z,
        C_mid=mod.c_z,
        C_s=mod.c_s,
        C_m=0,
        C_opm=0,
        H_tri=2,
        D_tri=max(1, mod.c_z // 2),
        H_s=2,
        D_s=max(1, mod.c_s // 2),
        H_m=0,
        D_m=0,
        pair_trans_hidden=mod.c_z * 2,
        single_trans_hidden=mod.c_s * 2,
        msa_trans_hidden=0,
        trans_factor=2,
        trans_kind="swiglu",
        norm_kind="LN",
        norm_has_offset=True,
        eps=1e-5,
        attn_mask_bias=-1e6,
        op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
    )
    desc = afm_convert.ConvertedModuleDescriptor(
        path="pf",
        module_type=type(mod).__name__,
        arch=arch,
        eligible=True,
        status="converted",
        reason="ok",
        detector="dummy",
    )
    report = afm_convert.ConvertReport()
    cache = afm_convert.TorchWeightSlabCache()
    cache.ensure_epoch_hook(mod)
    state = afm_convert._ConvertedModuleState(
        path="pf",
        mod_ref=afm_convert.weakref.ref(mod),
        saved_orig_forward=boltz2_plugin._capture_orig_forward(mod),
        orig_forward_ref=afm_convert._make_non_retaining_forward_ref(mod, mod.forward),
        desc=desc,
        extractor=lambda _m: {},
        arg_style="boltz2_pf",
        slab_op_flags=arch.op_flags,
        cache=cache,
        report_ref=afm_convert.weakref.ref(report),
        verify=verify,
        enable_frozen_bwd=False,
        vram_tape_budget_gb="auto",
        compile_glue=False,
        verbose=False,
        orig_sig=None,
        verify_status="pending" if verify else "skipped",
        verify_mode="skipped",
    )
    afm_convert._install_wrapper(state)
    return state, report


def test_convert_o1_hot_path_and_invalidation(monkeypatch: pytest.MonkeyPatch):
    mod = _DummyPf().eval()
    state, report = _make_state(mod, verify=False)
    monkeypatch.setattr(
        afm_convert,
        "_run_native_dispatch",
        lambda _st, _k, inp, *, save_for_bwd: ((inp["s"], inp["z"]), 1),
    )
    s = torch.randn(1, 8, 8)
    z = torch.randn(1, 8, 8, 8)
    for _ in range(5):
        mod(s, z)
    assert state.frozen_plan_full_walks == 1
    assert state.frozen_plan_fast_hits == 4

    # load_state_dict bumps epoch -> triggers exactly 1 refresh walk.
    mod.load_state_dict(mod.state_dict())
    mod(s, z)
    assert state.frozen_plan_full_walks == 2

    # In-place mutation on sampled parameter triggers immediate refresh walk.
    with torch.no_grad():
        mod.weights[0].add_(1.0)
    mod(s, z)
    assert state.frozen_plan_full_walks == 3

    # requires_grad_(True) on sampled param fails open cleanly.
    mod.weights[0].requires_grad_(True)
    mod(s, z)
    assert state.last_fallback_reason == "param_requires_grad"
    assert report.fallback_hits >= 1
    mod.weights[0].requires_grad_(False)
    mod(s, z)

    # train() fails open immediately without full walk.
    walks_before_train = state.frozen_plan_full_walks
    mod.train()
    mod(s, z)
    assert state.last_fallback_reason == "training_mode"
    assert state.frozen_plan_full_walks == walks_before_train


def test_verify_slice_preserves_mask_tags_and_multiseed_3way(monkeypatch: pytest.MonkeyPatch):
    sm = torch.tensor([[1.0, 1.0, 0.0, 0.0] * 24])
    pm = sm.unsqueeze(-1) * sm.unsqueeze(-2)
    sm._afm_mask_kind = "separable_padded"  # type: ignore[attr-defined]
    pm._afm_mask_kind = "separable_padded"  # type: ignore[attr-defined]
    v_sub, was_sliced = afm_convert._slice_verify_inputs(
        "pairformer",
        {"s": torch.randn(1, 96, 8), "z": torch.randn(1, 96, 96, 8), "seq_mask": sm, "pair_mask": pm},
        max_seq_len=64,
        slice_seq_len=64,
        start_offset=16,
    )
    assert was_sliced is True
    assert getattr(v_sub["seq_mask"], "_afm_mask_kind", None) == "separable_padded"
    assert getattr(v_sub["pair_mask"], "_afm_mask_kind", None) == "separable_padded"
    assert v_sub["z"].shape[-2] == 64

    # 3-seed fp32_3way: passes median non-inferiority across 3 deterministic crops on L=96.
    mod = _DummyPf(n_blocks=64, c_s=8, c_z=8).eval()
    state, _ = _make_state(mod, verify=True)

    def _mock_orig(_st, _kind, v_in):
        s_in, z_in = v_in["s"], v_in["z"]
        if torch.is_autocast_enabled("cpu"):
            g = torch.Generator().manual_seed(17)
            d = torch.randn(z_in.shape, generator=g)
            d = d / d.norm() * z_in.float().norm() * 0.25
            return (s_in, z_in + d.to(z_in.dtype))
        return (s_in, z_in)

    def _mock_nat_good(_st, _kind, v_in, *, save_for_bwd):
        s_in, z_in = v_in["s"], v_in["z"]
        g = torch.Generator().manual_seed(23)
        d = torch.randn(z_in.shape, generator=g)
        d = d / d.norm() * z_in.float().norm() * 0.12
        return (s_in, z_in + d.to(z_in.dtype)), 1

    monkeypatch.setattr(afm_convert, "_call_orig_for_verify", _mock_orig)
    monkeypatch.setattr(afm_convert, "_run_native_dispatch", _mock_nat_good)

    s96 = torch.randn(1, 96, 8)
    z96 = torch.randn(1, 96, 96, 8)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ok, metrics, _ = afm_convert._verify_first_use(
            state, "pairformer", {"s": s96, "z": z96, "seq_mask": sm, "pair_mask": pm}, verify_bwd=False
        )
    assert ok is True, metrics
    assert metrics["verify_mode"] == "fp32_3way"
    assert metrics["fp32_metrics"]["num_seeds"] == 3
    assert metrics["fp32_metrics"]["seed_ids"] == [0, 1, 2]
    assert len(metrics["fp32_metrics"]["seeds"]) == 3
    assert metrics["fp32_metrics"]["seeds"][1]["start_offset"] == 16
    assert metrics["fp32_metrics"]["seeds"][2]["start_offset"] == 32

    # Catastrophic single-seed spike (even if other seeds pass) MUST revert!
    call_idx = {"n": 0}

    def _mock_nat_catastrophic(_st, _kind, v_in, *, save_for_bwd):
        call_idx["n"] += 1
        s_in, z_in = v_in["s"], v_in["z"]
        if call_idx["n"] == 3:
            g = torch.Generator().manual_seed(99)
            d = torch.randn(z_in.shape, generator=g)
            d = d / d.norm() * z_in.float().norm() * 0.90
            return (s_in, z_in + d.to(z_in.dtype)), 1
        g = torch.Generator().manual_seed(23)
        d = torch.randn(z_in.shape, generator=g)
        d = d / d.norm() * z_in.float().norm() * 0.12
        return (s_in, z_in + d.to(z_in.dtype)), 1

    monkeypatch.setattr(afm_convert, "_run_native_dispatch", _mock_nat_catastrophic)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        ok_bad, m_bad, _ = afm_convert._verify_first_use(
            state, "pairformer", {"s": s96, "z": z96}, verify_bwd=False
        )
    assert ok_bad is False
    assert "catastrophic" in m_bad["fp32_3way_fail_reason"]


# ---------------------------------------------------------------------------
# 6. Pre-GPU Audit P1 Findings #1-#8 & #9a Regression Tests
# ---------------------------------------------------------------------------


def test_regression1_convert_full_param_check_and_versionless_inference(monkeypatch: pytest.MonkeyPatch):
    mod = _DummyPf().eval()  # 40 parameters -> index 1 was previously unsampled!
    state, report = _make_state(mod, verify=False)
    monkeypatch.setattr(
        afm_convert,
        "_run_native_dispatch",
        lambda _st, _k, inp, *, save_for_bwd: ((inp["s"], inp["z"]), 1),
    )
    s = torch.randn(1, 8, 8)
    z = torch.randn(1, 8, 8, 8)
    mod(s, z)
    assert state.frozen_plan_full_walks == 1
    assert len(state.frozen_param_samples) == 40

    # Mutation on previously unsampled index 1 MUST trigger immediate refresh walk!
    with torch.no_grad():
        mod.weights[1].add_(2.0)
    mod(s, z)
    assert state.frozen_plan_full_walks == 2

    # requires_grad_(True) on previously unsampled index 1 MUST fail open immediately!
    mod.weights[1].requires_grad_(True)
    mod(s, z)
    assert state.last_fallback_reason == "param_requires_grad"
    assert report.fallback_hits >= 1
    mod.weights[1].requires_grad_(False)
    mod(s, z)
    assert state.frozen_plan_valid is True

    # Versionless inference_mode() parameter MUST disable frozen plan & local slab reuse!
    with torch.inference_mode():
        inf_mod = _DummyPf().eval()
        inf_mod.weights[1] = nn.Parameter(torch.randn(8), requires_grad=False)
    inf_state, _ = _make_state(inf_mod, verify=False)
    inf_state.frozen_slab_entry = object()
    inf_state.frozen_slab_key = ("cpu", "bf16_ref", 0, int(inf_state.slab_op_flags))
    ok, _ = afm_convert._check_or_refresh_frozen_plan(inf_state, inf_mod)
    assert ok is True
    assert inf_state.frozen_plan_valid is False
    assert inf_state.frozen_has_versionless is True
    assert inf_state.frozen_slab_entry is None
    assert inf_state.frozen_slab_key is None
    assert inf_state.frozen_param_samples == ()
    # Subsequent call still re-scans (never caches versionless fast path).
    prev_walks = inf_state.frozen_plan_full_walks
    afm_convert._check_or_refresh_frozen_plan(inf_state, inf_mod)
    assert inf_state.frozen_plan_full_walks == prev_walks + 1


def test_regression2_mask_cache_no_inference_and_strict_identity():
    boltz2_plugin.clear_mask_provenance_cache()
    # Versionless inference_mode() masks MUST NOT be cached.
    with torch.inference_mode():
        pm_inf = torch.ones((1, 4, 4), dtype=torch.float32)
        sm_inf = torch.ones((1, 4), dtype=torch.float32)
    assert boltz2_plugin._mask_tensor_version_token(pm_inf) is None
    assert boltz2_plugin.classify_pair_mask_provenance(pm_inf, sm_inf) is None
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_inf, seq_mask=sm_inf, has_seq_mask=True) == 0
    assert boltz2_plugin.get_mask_provenance_cache_stats()["size"] == 0

    # Strict object identity: distinct Tensor wrapper sharing storage/data_ptr/_version MUST NOT hit.
    base_pm = torch.ones((1, 4, 4), dtype=torch.float32)
    alias_pm = base_pm.view_as(base_pm)
    assert alias_pm is not base_pm
    assert alias_pm.data_ptr() == base_pm.data_ptr()
    assert boltz2_plugin._classify_single_mask_all_valid(base_pm) == "all_valid"
    st_before = boltz2_plugin.get_mask_provenance_cache_stats()
    assert boltz2_plugin._classify_single_mask_all_valid(alias_pm) == "all_valid"
    st_after = boltz2_plugin.get_mask_provenance_cache_stats()
    assert st_after["hits"] == st_before["hits"]
    assert st_after["scans"] == st_before["scans"] + 1

    # Same for classify_pair_mask_provenance.
    boltz2_plugin.clear_mask_provenance_cache()
    base_sm = torch.ones((1, 4), dtype=torch.float32)
    alias_sm = base_sm.view_as(base_sm)
    assert boltz2_plugin.classify_pair_mask_provenance(base_pm, base_sm) == "all_valid"
    st_p1 = boltz2_plugin.get_mask_provenance_cache_stats()
    assert boltz2_plugin.classify_pair_mask_provenance(alias_pm, alias_sm) == "all_valid"
    st_p2 = boltz2_plugin.get_mask_provenance_cache_stats()
    assert st_p2["hits"] == st_p1["hits"]
    assert st_p2["scans"] == st_p1["scans"] + 1


def test_regression3_capture_checked_before_cache_hit(monkeypatch: pytest.MonkeyPatch):
    boltz2_plugin.clear_mask_provenance_cache()
    pm = torch.ones((1, 6, 6), dtype=torch.float32)
    sm = torch.ones((1, 6), dtype=torch.float32)
    # Warm cache outside capture.
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm, seq_mask=sm, has_seq_mask=True) == int(
        OpFlag.MASK_ALL_VALID
    )
    assert boltz2_plugin.get_mask_provenance_cache_stats()["size"] >= 1

    # Inside CUDA graph capture, warm cache MUST NOT be consulted!
    monkeypatch.setattr(boltz2_plugin, "_is_tensor_stream_capturing", lambda _t: True)
    st_before = boltz2_plugin.get_mask_provenance_cache_stats()
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm, seq_mask=sm, has_seq_mask=True) == 0
    assert boltz2_plugin.classify_pair_mask_provenance(pm, sm) is None
    assert boltz2_plugin._classify_single_mask_all_valid(pm) is None
    st_after = boltz2_plugin.get_mask_provenance_cache_stats()
    assert st_after["hits"] == st_before["hits"]
    assert st_after["scans"] == st_before["scans"]
    assert st_after["skips_capture"] > st_before["skips_capture"]

    # Explicit caller-attached invariant tag IS still honored during capture.
    pm_tag = torch.ones((1, 6, 6), dtype=torch.float32)
    sm_tag = torch.ones((1, 6), dtype=torch.float32)
    pm_tag._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    sm_tag._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_tag, seq_mask=sm_tag, has_seq_mask=True) == int(
        OpFlag.MASK_ALL_VALID
    )


def test_regression4_separable_tag_bound_to_originating_seq_mask(monkeypatch: pytest.MonkeyPatch):
    boltz2_plugin.clear_mask_provenance_cache()
    sm_a = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    pm_a = sm_a.unsqueeze(-1) * sm_a.unsqueeze(-2)
    boltz2_plugin._bind_separable_mask_tag(pm_a, sm_a)

    # Matching bound (pair_mask, seq_mask) hits with 0 scans!
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_a, seq_mask=sm_a, has_seq_mask=True) == int(
        OpFlag.MASK_SEPARABLE_PADDED
    )
    assert boltz2_plugin.get_mask_provenance_cache_stats()["scans"] == 0

    # Mismatched untagged seq_mask_b=[1,1,0] MUST NOT drop pair_mask!
    sm_b = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    assert boltz2_plugin.classify_pair_mask_provenance(pm_a, sm_b) == "opaque"
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_a, seq_mask=sm_b, has_seq_mask=True) == 0

    # Even if seq_mask_b is also tagged "separable_padded" (different tensor), MUST detect mismatch!
    pm_b = sm_b.unsqueeze(-1) * sm_b.unsqueeze(-2)
    boltz2_plugin._bind_separable_mask_tag(pm_b, sm_b)
    sm_b._afm_mask_kind = "separable_padded"  # type: ignore[attr-defined]
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_a, seq_mask=sm_b, has_seq_mask=True) == 0

    # In-place mutation of originating sm_a bumps version -> binding invalidated!
    sm_a_mut = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    pm_a_mut = sm_a_mut.unsqueeze(-1) * sm_a_mut.unsqueeze(-2)
    boltz2_plugin._bind_separable_mask_tag(pm_a_mut, sm_a_mut)
    sm_a_mut[0, 1] = 1.0
    sm_a_mut[0, 2] = 0.0
    assert boltz2_plugin.classify_pair_mask_provenance(pm_a_mut, sm_a_mut) == "opaque"
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_a_mut, seq_mask=sm_a_mut, has_seq_mask=True) == 0

    # Inside capture, unbound/mismatched separable tag falls back to None / 0 (never drops pair_mask).
    monkeypatch.setattr(boltz2_plugin, "_is_tensor_stream_capturing", lambda _t: True)
    assert boltz2_plugin.classify_pair_mask_provenance(pm_a, sm_b) is None
    assert boltz2_plugin._resolve_op_mask_flags(pair_mask=pm_a, seq_mask=sm_b, has_seq_mask=True) == 0

    # _slice_verify_inputs re-binds bound pair_mask to sliced seq_mask, drops stale foreign binding.
    sm_long = torch.tensor([[1.0, 1.0, 0.0, 0.0] * 24])
    pm_long = sm_long.unsqueeze(-1) * sm_long.unsqueeze(-2)
    boltz2_plugin._bind_separable_mask_tag(pm_long, sm_long)
    v_ok, _ = afm_convert._slice_verify_inputs(
        "pairformer",
        {"s": torch.randn(1, 96, 8), "z": torch.randn(1, 96, 96, 8), "seq_mask": sm_long, "pair_mask": pm_long},
        max_seq_len=64,
        slice_seq_len=64,
    )
    assert boltz2_plugin._is_separable_tag_bound_to(v_ok["pair_mask"], v_ok["seq_mask"])

    sm_foreign = torch.tensor([[1.0, 0.0, 1.0, 0.0] * 24])
    v_bad, _ = afm_convert._slice_verify_inputs(
        "pairformer",
        {"s": torch.randn(1, 96, 8), "z": torch.randn(1, 96, 96, 8), "seq_mask": sm_foreign, "pair_mask": pm_long},
        max_seq_len=64,
        slice_seq_len=64,
    )
    assert getattr(v_bad["pair_mask"], "_afm_mask_kind", None) is None


def test_regression5_preserve_invalid_residual_in_boltz2(monkeypatch: pytest.MonkeyPatch):
    captured_flags: list[int] = []

    spec = boltz2_plugin.Boltz2ModuleSpec(
        kind="pairformer",
        n_blocks=2,
        c_z=128,
        c_z_mid=128,
        c_s=384,
        c_m=0,
        c_opm=0,
        h_tri=4,
        d_tri=32,
        h_s=16,
        d_s=24,
        h_msa=0,
        d_msa=0,
        pair_trans_hidden=512,
        single_trans_hidden=1536,
        msa_trans_hidden=0,
        trans_factor=4,
        op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
        norm_has_offset=True,
        eps_norm=1e-5,
        is_canonical_depth=False,
    )
    monkeypatch.setattr(boltz2_plugin, "_get_boltz2_slab", lambda *a, **kw: torch.empty((256,), dtype=torch.uint8))
    monkeypatch.setattr(boltz2_plugin, "_get_workspace", lambda _d: torch.empty((256,), dtype=torch.uint8))
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pairformer_fwd",
        lambda s, z, sm, pm, slab, ws, mk, flags, *rest: (
            captured_flags.append(int(flags)),
            (s.clone(), z.clone(), torch.empty((0,), dtype=torch.uint8)),
        )[1],
    )

    s = torch.randn(1, 6, 384, requires_grad=True)
    z = torch.randn(1, 6, 6, 128, requires_grad=True)
    sm = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0, 0.0]])
    pm = sm.unsqueeze(-1) * sm.unsqueeze(-2)
    boltz2_plugin._bind_separable_mask_tag(pm, sm)

    sm_all = torch.ones((1, 6))
    pm_all = torch.ones((1, 6, 6))
    sm_all._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    pm_all._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]

    # Boltz-2 patch_module adds MASK_PRESERVE_INVALID_RESIDUAL on padded calls (same flags for fwd & bwd).
    class _FakeBoltzPf(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(self, s, z, mask=None, pair_mask=None):
            return s, z

    b_mod = _FakeBoltzPf().eval()
    monkeypatch.setattr(boltz2_plugin, "detect_boltz2_module", lambda _m: spec)
    assert boltz2_plugin.patch_module(b_mod).active
    b_mod(s, z, sm, pm)
    assert bool(captured_flags[-1] & int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL))
    b_mod(s, z, sm_all, pm_all)
    assert bool(captured_flags[-1] & int(OpFlag.MASK_ALL_VALID))
    assert not bool(captured_flags[-1] & int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL))
    boltz2_plugin.unpatch_module(b_mod)


def test_regression6_resolve_pf_vram_budget_t0_fallback(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AFM_PF_VRAM_BUDGET_MB", raising=False)
    # 64 x C128 L=512 C_s=384 has_single=True -> min T0 ~4.02 GiB > 3.5 GiB default auto cap.
    min_t0 = torch_ops._compute_pf_t0_tape_bytes(
        num_blocks=64, seq_len=512, c_z=128, c_s=384, has_single=True
    )
    assert min_t0 > (3584 << 20)
    assert resolve_pf_vram_budget_bytes(
        "auto", torch.device("cpu"), num_blocks=64, seq_len=512, c_z=128, c_s=384, has_single=True
    ) == 0

    # Mock CUDA with ample free VRAM (16 GiB): returns 0 so C++ selects T0 minimum instead of OOM!
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (16 << 30, 24 << 30))
    assert resolve_pf_vram_budget_bytes(
        "auto", torch.device("cuda:0"), num_blocks=64, seq_len=512, c_z=128, c_s=384, has_single=True
    ) == 0

    # Mock CUDA with insufficient free VRAM (2 GiB < min_t0): keep cap < min_t0 so C++ rejects OOM!
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (2 << 30, 24 << 30))
    low_b = resolve_pf_vram_budget_bytes(
        "auto", torch.device("cuda:0"), num_blocks=64, seq_len=512, c_z=128, c_s=384, has_single=True
    )
    assert 0 < low_b < min_t0

    # Explicit env / numeric caps remain strictly enforced!
    monkeypatch.setenv("AFM_PF_VRAM_BUDGET_MB", "3584")
    assert resolve_pf_vram_budget_bytes(
        "auto", torch.device("cpu"), num_blocks=64, seq_len=512, c_z=128, c_s=384, has_single=True
    ) == (3584 << 20)
    monkeypatch.delenv("AFM_PF_VRAM_BUDGET_MB", raising=False)
    assert resolve_pf_vram_budget_bytes(
        3.5, torch.device("cpu"), num_blocks=64, seq_len=512, c_z=128, c_s=384, has_single=True
    ) == int(3.5 * (1024.0 ** 3))


def test_regression7_fake_impl_rank3_tiered_tape_and_esmc_rstd():
    class _FakeZRank3:
        is_cuda = True
        shape = (64, 64, 256)

        def numel(self):
            return 64 * 64 * 256

    class _FakeSRank2:
        is_cuda = True
        shape = (64, 384)

        def numel(self):
            return 64 * 384

    base_flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
    t0 = torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeZRank3(),  # type: ignore[arg-type]
        _FakeSRank2(),  # type: ignore[arg-type]
        base_flags,
        4,
        True,
        c_z_mid=128,
        h_tri=4,
        d_tri=32,
        h_s=16,
        d_s=24,
        vram_budget_bytes=0,
        model_kind=int(ModelKind.PROTENIX_V2),
    )
    t_big = torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeZRank3(),  # type: ignore[arg-type]
        _FakeSRank2(),  # type: ignore[arg-type]
        base_flags,
        4,
        True,
        c_z_mid=128,
        h_tri=4,
        d_tri=32,
        h_s=16,
        d_s=24,
        vram_budget_bytes=1 << 30,
        model_kind=int(ModelKind.PROTENIX_V2),
    )
    assert t_big > t0 > 0

    # D_tri=64 and H_tri=16 are supported in native backward; D_tri=128 and H_tri=17 return 0 tape bytes.
    assert torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeZRank3(), _FakeSRank2(), base_flags, 4, True,  # type: ignore[arg-type]
        c_z_mid=128, h_tri=4, d_tri=64, h_s=16, d_s=24, vram_budget_bytes=1 << 30,
        model_kind=int(ModelKind.PROTENIX_V2),
    ) > 0
    assert torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeZRank3(), _FakeSRank2(), base_flags, 4, True,  # type: ignore[arg-type]
        c_z_mid=128, h_tri=4, d_tri=128, h_s=16, d_s=24, vram_budget_bytes=1 << 30,
        model_kind=int(ModelKind.PROTENIX_V2),
    ) == 0
    assert torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeZRank3(), _FakeSRank2(), base_flags, 4, True,  # type: ignore[arg-type]
        c_z_mid=128, h_tri=16, d_tri=16, h_s=16, d_s=24, vram_budget_bytes=1 << 30,
        model_kind=int(ModelKind.PROTENIX_V2),
    ) > 0
    assert torch_ops._query_pf_bwd_tape_bytes_meta(
        _FakeZRank3(), _FakeSRank2(), base_flags, 4, True,  # type: ignore[arg-type]
        c_z_mid=128, h_tri=17, d_tri=16, h_s=16, d_s=24, vram_budget_bytes=1 << 30,
        model_kind=int(ModelKind.PROTENIX_V2),
    ) == 0

    # Also verify exact T0/T1A/T1B/T2 progression and FakeTensorMode dispatch on rank-3 z.
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fz3 = torch.empty((64, 64, 256), dtype=torch.bfloat16)
        fs2 = torch.empty((64, 384), dtype=torch.bfloat16)
        fsm2 = torch.ones((64,), dtype=torch.bfloat16)
        fpm2 = torch.ones((64, 64), dtype=torch.bfloat16)
        fslab = torch.empty((256,), dtype=torch.uint8)
        fws = torch.empty((256,), dtype=torch.uint8)
        so_f, zo_f, tape_f = torch.ops.ariax_formers.pairformer_fwd(
            fs2, fz3, fsm2, fpm2, fslab, fws,
            int(ModelKind.PROTENIX_V2), base_flags, 4, 128, 4, 32, 16, 24,
            1024, 1536, 1e-5, -1e9, True, True, 0,
        )
        assert so_f.shape == fs2.shape and zo_f.shape == fz3.shape and tape_f.ndim == 1
        zpo_f, tapepo_f = torch.ops.ariax_formers.pair_only_fwd(
            fz3, fpm2, fslab, fws,
            int(ModelKind.BOLTZ2), int(OpFlag.TRANS_SWIGLU), 2, 128, 4, 32,
            1024, 1e-5, True, True, 0,
        )
        assert zpo_f.shape == fz3.shape and tapepo_f.ndim == 1

    # ESMC T1 resident tape MUST include 2 * num_layers * align256(4 * B * L) for both FP32 rstd arrays.
    class _FakeEsmc:
        is_cuda = True
        shape = (2, 128, 256)

    nl = 4
    tokens = 2 * 128
    rstd_expected = 2 * nl * torch_ops._align256(4 * tokens)
    lse_layer = torch_ops._align256(tokens * 4 * 4)
    without_rstd = torch_ops._align256(
        torch_ops._align256(nl * torch_ops._align256(tokens * 256 * 2)) * 2
        + torch_ops._align256(nl * torch_ops._align256(tokens * 3 * 256 * 2))
        + torch_ops._align256(nl * torch_ops._align256(tokens * 256 * 2))
        + torch_ops._align256(nl * torch_ops._align256(tokens * 1024 * 2))
        + torch_ops._align256(nl * lse_layer)
    )
    got_t1 = _query_esmc_tape_bytes_meta(
        _FakeEsmc(),  # type: ignore[arg-type]
        n_layers=nl,
        n_heads=4,
        save_for_bwd=True,
        ff_hidden=1024,
        op_flags=int(EsmcFlag.ACT_GELU | EsmcFlag.TAPE_RESIDENT),
        vram_budget_bytes=0,
    )
    assert got_t1 == without_rstd + rstd_expected


def test_regression8_protenix_v2_d64_fwd_ok_bwd_falls_back(monkeypatch: pytest.MonkeyPatch):
    class _MiniProtenixV2D64Stack(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_blocks = 2
            self.c_s = 384
            self.c_z = 256
            self.blocks = nn.ModuleList(
                [_MiniProtenixV2Block(c_z=256, c_mid=128, c_s=384, h_tri=4, d_tri=64, h_s=16) for _ in range(2)]
            )
            self.orig_calls = 0

        def forward(self, s: torch.Tensor, z: torch.Tensor, pair_mask: torch.Tensor | None = None):
            self.orig_calls += 1
            return s + 0.0, z + 0.0

    mod = _MiniProtenixV2D64Stack().eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    spec = protenix_plugin.detect_protenix_module(mod)
    assert spec is not None and spec.d_tri == 64

    native_calls: list[bool] = []
    monkeypatch.setattr(
        torch_ops,
        "pack_pairformer_slab",
        lambda *a, **kw: torch.empty((256,), dtype=torch.uint8),
    )
    monkeypatch.setattr(protenix_plugin, "_get_workspace", lambda _d: torch.empty((256,), dtype=torch.uint8))
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "pairformer_fwd",
        lambda s, z, sm, pm, slab, ws, mk, flags, nb, cm, ht, dt, hs, ds, pth, sth, eps, amb, nho, save_bwd, budget: (
            native_calls.append(bool(save_bwd)),
            (s.clone(), z.clone(), torch.empty((0,), dtype=torch.uint8)),
        )[1],
    )
    assert protenix_plugin.patch_module(mod).active
    s = torch.randn(1, 8, 384)
    z = torch.randn(1, 8, 8, 256)
    with torch.no_grad():
        mod(s, z)
    assert native_calls == [False]
    assert mod.orig_calls == 0

    # Wave 8 added D_tri=64 native backward; verify D_tri=64 dispatches native save_for_bwd=True.
    s_g = torch.randn(1, 8, 384, requires_grad=True)
    z_g = torch.randn(1, 8, 8, 256, requires_grad=True)
    mod(s_g, z_g)
    assert native_calls == [False, True]
    assert mod.orig_calls == 0
    protenix_plugin.unpatch_module(mod)

    # Separate auto-routing backward gate in convert.py rejects non-D32 H_tri=16 on C_z=256.
    monkeypatch.delenv("AFM_ALLOW_WIDE_H16_BWD", raising=False)
    mod_c = _MiniProtenixV2D64Stack().eval()
    for p in mod_c.parameters():
        p.requires_grad_(False)
    state_c, _ = _make_state(mod_c, verify=False)  # type: ignore[arg-type]
    state_c.enable_frozen_bwd = True
    state_c.arg_style = "protenix_pf"
    state_c.desc = afm_convert.ConvertedModuleDescriptor(
        path="pf",
        module_type=type(mod_c).__name__,
        arch=afm_convert.ArchitectureDescriptor(
            family="pairformer",
            dialect="protenix",
            model_kind=int(ModelKind.PROTENIX_V2),
            n_blocks=2,
            C_z=256,
            C_mid=128,
            C_s=384,
            H_tri=16,
            D_tri=16,
            H_s=16,
            D_s=24,
            pair_trans_hidden=1024,
            single_trans_hidden=1536,
            trans_factor=4,
            trans_kind="swiglu",
            norm_kind="LN",
            op_flags=int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB),
        ),
        eligible=True,
        status="converted",
        reason="ok",
        detector="protenix",
    )
    state_c.slab_op_flags = state_c.desc.arch.op_flags
    conv_native_calls: list[bool] = []
    monkeypatch.setattr(
        afm_convert,
        "_run_native_dispatch",
        lambda _st, _k, inp, *, save_for_bwd: (
            conv_native_calls.append(bool(save_for_bwd)),
            ((inp["s"], inp["z"]), 1),
        )[1],
    )
    with torch.no_grad():
        mod_c(s, z)
    assert conv_native_calls == [False]
    mod_c(s_g, z_g)
    assert conv_native_calls == [False]
    assert state_c.last_fallback_reason == "wide_h_tri_bwd_disabled_auto"
    assert mod_c.orig_calls == 1


def test_regression9a_esm2_op_flags_and_budget_strictness(monkeypatch: pytest.MonkeyPatch):
    assert not bool(ESM2_OP_FLAGS & int(EsmcFlag.TAPE_AUTO))
    assert not bool(ESM2_OP_FLAGS & int(EsmcFlag.TAPE_RESIDENT))
    seen: list[tuple[int, int]] = []
    monkeypatch.setattr(
        torch.ops.ariax_formers,
        "esmc_fwd",
        lambda x, sid, slab, ws, nl, nh, ffh, fp8, sik, cah, sb, rs, rb, le, ab, fb, xof, flags, budget: (
            seen.append((int(flags), int(budget))),
            (x, torch.empty((0,)), torch.empty((0,), dtype=torch.uint8)),
        )[1],
    )
    x = torch.randn(1, 8, 64)
    slab = torch.empty((256,), dtype=torch.uint8)
    ws = torch.empty((256,), dtype=torch.uint8)

    # Default: no TAPE_AUTO, budget=0 (T0).
    torch_ops.esm2_forward(x, slab, ws, n_layers=1, n_heads=1, ff_hidden=128)
    assert seen[-1] == (ESM2_OP_FLAGS, 0)

    # Explicit TAPE_RESIDENT: no TAPE_AUTO conflict, budget=0.
    torch_ops.esm2_forward(
        x, slab, ws, n_layers=1, n_heads=1, ff_hidden=128, op_flags=int(EsmcFlag.TAPE_RESIDENT)
    )
    assert seen[-1] == (ESM2_OP_FLAGS | int(EsmcFlag.TAPE_RESIDENT), 0)

    # Explicit TAPE_AUTO with vram_budget_bytes=None -> default 3 GiB.
    torch_ops.esm2_forward(
        x, slab, ws, n_layers=1, n_heads=1, ff_hidden=128, op_flags=int(EsmcFlag.TAPE_AUTO)
    )
    assert seen[-1] == (ESM2_OP_FLAGS | int(EsmcFlag.TAPE_AUTO), 3 << 30)

    # Explicit TAPE_AUTO with vram_budget_bytes=0 -> MUST respect 0 strictly!
    torch_ops.esm2_forward(
        x, slab, ws, n_layers=1, n_heads=1, ff_hidden=128, op_flags=int(EsmcFlag.TAPE_AUTO), vram_budget_bytes=0
    )
    assert seen[-1] == (ESM2_OP_FLAGS | int(EsmcFlag.TAPE_AUTO), 0)

    # Conflicting TAPE_AUTO | TAPE_RESIDENT rejected.
    with pytest.raises(ValueError, match="mutually exclusive"):
        torch_ops.esm2_forward(
            x, slab, ws, n_layers=1, n_heads=1, ff_hidden=128,
            op_flags=int(EsmcFlag.TAPE_AUTO | EsmcFlag.TAPE_RESIDENT),
        )

    # Non-zero budget without TAPE_AUTO rejected.
    with pytest.raises(ValueError, match="must be 0"):
        torch_ops.esm2_forward(
            x, slab, ws, n_layers=1, n_heads=1, ff_hidden=128, op_flags=0, vram_budget_bytes=4096
        )
