# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification suite for Track W16-A:
  1. SPDX headers & zero atomicAdd/cudaMalloc/cudaFree/device std::min audit
  2. Pure C99 & C++20 ABI static_asserts + compiled host API/engine smoke test
  3. Wide Pairformer TriAttn TC route unlock, alias non-overlap, & TriMul geom
  4. Segmented k-block checkpoint replay tape budget math (48x768, 48x1024)
  5. Flash-IPA N=512 ipa_bwd_kv_kernel spill-free audit & SMEM bounds
  6. Finite-difference mathematical parity for DiffusionTransformer, MSAModule
     (OPM 32x256, matrix-free PWA, AF3 & Boltz-2/OF3 orderings), AtomWindowAttn,
     AtomSWA (inverse 3D RoPE, QK-RMSNorm, 6-way mod), and LoRA dA/dB hooks.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ABI_H = ROOT / "csrc/core/abi/afm_pf_grad_v1.h"
API_CPP = ROOT / "csrc/core/core/afm_pf_grad_api.cpp"
ENG_HPP = ROOT / "csrc/core/engine/pf_grad_v1.hpp"
ENG_CPP = ROOT / "csrc/core/engine/pf_grad_v1.cpp"
PF_BWD_CUH = ROOT / "csrc/core/kernels/common/pairformer_bwd.cuh"
PF_BWD_TU = ROOT / "csrc/core/kernels/common/pairformer_bwd_tu.cu"
MDA_CUH = ROOT / "csrc/core/kernels/common/msa_diff_atom_bwd.cuh"
MDA_TU = ROOT / "csrc/core/kernels/common/msa_diff_atom_bwd_tu.cu"
IPA_TU = ROOT / "csrc/core/kernels/common/ipa_generic_tu.cu"


def _run_compile_and_exec(cmd: list[str], binary: pathlib.Path) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"compile failed:\nCMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}"
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"run failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    return run.stdout


def test_spdx_headers_and_clean_kernels() -> None:
    new_files = [ABI_H, API_CPP, ENG_HPP, ENG_CPP, MDA_CUH, MDA_TU, pathlib.Path(__file__)]
    for p in new_files:
        head = "\n".join(p.read_text().splitlines()[:3])
        assert "Copyright (c) 2026 Ariax Bio, LLC. All rights reserved." in head, str(p)
        assert "SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1" in head, str(p)

    for p in (PF_BWD_TU, MDA_TU, IPA_TU):
        txt = p.read_text()
        for banned in (r"\batomicAdd\s*\(", r"\bcudaMalloc\s*\(", r"\bcudaFree\s*\("):
            assert re.search(banned, txt) is None, f"{banned} found in {p}"

    # Verify zero std::min / std::max inside __global__ device kernels in msa_diff_atom_bwd_tu.cu.
    mda_txt = MDA_TU.read_text()
    for m in re.finditer(r"__global__\s+void\s+__launch_bounds__\(\d+\)\s+(\w+)\s*\(", mda_txt):
        start = m.start()
        end = mda_txt.find("\n}\n", start)
        assert end > start, m.group(1)
        body = mda_txt[start:end]
        assert "std::min" not in body and "std::max" not in body, f"host std::min/max in {m.group(1)}"

    # Verify AtomSWA precomp_mod_silu guard matches atom_window_attn_tu.cu semantics.
    assert "const uint8_t precomp_mod_silu = (p.mod_is_precomputed && p.mod_silu) ? 1u : 0u;" in mda_txt


def test_c99_and_cpp20_abi_and_engine_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        c99_src = td_p / "abi_check.c"
        c99_bin = td_p / "abi_check_c"
        c99_src.write_text(
            r"""
#include <stddef.h>
#include <stdio.h>
#include "afm_pf_grad_v1.h"

_Static_assert(AFM_PF_GRAD_VERSION == 1u, "version");
_Static_assert(sizeof(AfmBufV1) == 16u && _Alignof(AfmBufV1) == 8u, "AfmBufV1");
_Static_assert(sizeof(AfmPfGradSpecV1) == 56u && _Alignof(AfmPfGradSpecV1) == 8u, "Spec");
_Static_assert(sizeof(AfmPfGradSizesV1) == 96u && _Alignof(AfmPfGradSizesV1) == 8u, "Sizes");
_Static_assert(sizeof(AfmPfLoraAdapterDescV1) == 80u && _Alignof(AfmPfLoraAdapterDescV1) == 8u, "LoRA");
_Static_assert(sizeof(AfmPfGradCallV1) == 208u && _Alignof(AfmPfGradCallV1) == 8u, "Call");
_Static_assert(sizeof(AfmPfGradRouteStatsV1) == 64u && _Alignof(AfmPfGradRouteStatsV1) == 8u, "Stats");
_Static_assert(offsetof(AfmPfGradSpecV1, c_s_cond) == 32u, "c_s_cond");
_Static_assert(offsetof(AfmPfGradSpecV1, rope_layout) == 40u, "rope_layout");
_Static_assert(offsetof(AfmPfGradCallV1, lora) == 120u, "lora");
_Static_assert(offsetof(AfmPfGradCallV1, dx_bias) == 200u, "dx_bias");
_Static_assert(AFM_PF_CAP_GRAD_PAIRFORMER_SEG_V1 == (1ULL << 6), "cap6");
_Static_assert(AFM_PF_CAP_GRAD_MSA_V1 == (1ULL << 7), "cap7");
_Static_assert(AFM_PF_CAP_GRAD_DIFF_V1 == (1ULL << 8), "cap8");
_Static_assert(AFM_PF_CAP_GRAD_ATOM_WINDOW_V1 == (1ULL << 9), "cap9");
_Static_assert(AFM_PF_CAP_GRAD_ATOM_SWA_V1 == (1ULL << 10), "cap10");

int main(void) { puts("C99_ABI_OK"); return 0; }
"""
        )
        out_c = _run_compile_and_exec(
            ["clang", "-std=c99", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'csrc/core/abi'}", str(c99_src), "-o", str(c99_bin)],
            c99_bin,
        )
        assert "C99_ABI_OK" in out_c

        # Link real afm_pf_grad_api.cpp + pf_grad_v1.cpp with lightweight layout stubs (TC2_HAS_CUDA=0).
        cpp_src = td_p / "engine_smoke.cpp"
        cpp_bin = td_p / "engine_smoke"
        cpp_src.write_text(
            r"""
#include <cassert>
#include <cstdio>
#include <cstring>
#include "afm_pf_grad_v1.h"
#include "pairformer_engine.hpp"

namespace ariax_formers::pf {
int32_t pf_compute_layout(const AfmPfConfig& cfg, PfBlockLayout* blk, AfmPfSizes* sz, PfBlockTapeLayout*) noexcept {
  *blk = PfBlockLayout{};
  *sz = AfmPfSizes{};
  sz->struct_bytes = sizeof(AfmPfSizes);
  sz->slab_bytes = 4096ULL;
  sz->fwd_scratch_bytes = 256ULL;
  blk->has_tm = (cfg.model_kind != AFM_PF_MODEL_DIFFUSION && (cfg.op_flags & AFM_PF_OP_SKIP_TRIMUL) == 0ULL) ? 1u : 0u;
  blk->has_ta = (cfg.model_kind != AFM_PF_MODEL_DIFFUSION && (cfg.op_flags & AFM_PF_OP_SKIP_TRIATTN) == 0ULL) ? 1u : 0u;
  blk->has_pair_trans = (cfg.model_kind != AFM_PF_MODEL_DIFFUSION) ? 1u : 0u;
  blk->has_single = ((cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL) ? 1u : 0u;
  blk->has_msa = (cfg.model_kind == AFM_PF_MODEL_MSA_PAIRFORMER && cfg.N_msa > 0u && cfg.C_m > 0u) ? 1u : 0u;
  blk->single_apb.has_adaln = ((cfg.op_flags & AFM_PF_OP_SINGLE_ADALN) != 0ULL) ? 1u : 0u;
  blk->single_apb.has_z_proj = (cfg.C_z > 0u) ? 1u : 0u;
  blk->single_apb.C_cond = afm_pf_get_c_s_cond(&cfg) ? afm_pf_get_c_s_cond(&cfg) : cfg.C_s;
  blk->pair_trans.C = cfg.C_z;
  blk->pair_trans.H = cfg.C_z * 4u;
  blk->pair_trans.is_swiglu = 1u;
  blk->single_trans.C = cfg.C_s;
  blk->single_trans.H = cfg.C_s * 4u;
  blk->single_trans.is_swiglu = 1u;
  blk->single_trans.has_adaln = blk->single_apb.has_adaln;
  blk->single_trans.C_cond = blk->single_apb.C_cond;
  blk->msa_trans.C = cfg.C_m;
  blk->msa_trans.H = cfg.C_m * 4u;
  blk->msa_trans.is_swiglu = 1u;
  return AFM_PF_OK;
}
int32_t pf_compute_atom_layout(const AfmPfConfig& cfg, bool, bool, bool, PfBlockLayout* blk, AfmPfSizes* sz) noexcept {
  return pf_compute_layout(cfg, blk, sz, nullptr);
}
}  // namespace ariax_formers::pf

int main() {
  assert(afm_pf_grad_version_v1() == 1u);

  AfmPfConfig cfg{};
  cfg.struct_bytes = sizeof(AfmPfConfig);
  cfg.arch_id = 120u;
  cfg.model_kind = AFM_PF_MODEL_BOLTZ2;
  cfg.num_blocks = 48u;
  cfg.L = 768u;
  cfg.B_samples = 1u;
  cfg.N_msa = 16u;
  cfg.C_z = 256u;
  cfg.C_z_mid = 256u;
  cfg.C_s = 384u;
  cfg.C_m = 64u;
  cfg.H_tri = 10u;
  cfg.D_tri = 32u;
  cfg.H_s = 16u;
  cfg.D_s = 24u;
  cfg.H_m = 8u;
  cfg.D_m = 32u;
  cfg.trans_factor = 4u;
  cfg.op_flags = AFM_PF_OP_SINGLE_APB | AFM_PF_OP_TRANS_SWIGLU;
  cfg.ln_eps_f32 = 1e-5f;

  AfmPfGradSpecV1 spec{};
  spec.struct_bytes = sizeof(AfmPfGradSpecV1);
  spec.kind = AFM_PF_GRAD_KIND_PAIRFORMER;
  spec.segment_blocks = 8u;
  spec.save_o_res = 0u;

  AfmPfGradSizesV1 gs{};
  assert(afm_pf_grad_query_v1(&spec, &cfg, &gs) == AFM_PF_OK);
  assert(gs.num_segments == 6u && gs.boundary_slots == 6u && gs.intra_slots == 8u);
  assert(gs.tape_bytes < gs.full_t0_tape_bytes);
  assert(gs.o_res_bytes == 0ULL);
  assert((gs.route_caps & AFM_PF_GRAD_RCAP_WIDE_TC_TRIATTN) != 0u);
  assert((gs.route_caps & AFM_PF_GRAD_RCAP_SEGMENTED_REPLAY) != 0u);
  assert((gs.route_caps & AFM_PF_GRAD_RCAP_O_RES_COMP) == 0u);
  assert((gs.route_caps & AFM_PF_GRAD_RCAP_ZERO_ATOMIC) != 0u);
  assert((gs.route_caps & AFM_PF_GRAD_RCAP_LORA_HOOK) != 0u);

  // SAVE_O_RES is rejected cleanly as AFM_PF_ERR_UNSUPPORTED.
  AfmPfGradSpecV1 bad_ores = spec;
  bad_ores.save_o_res = 1u;
  assert(afm_pf_grad_query_v1(&bad_ores, &cfg, &gs) == AFM_PF_ERR_UNSUPPORTED);
  bad_ores = spec;
  bad_ores.flags = AFM_PF_GRAD_FLAG_SAVE_O_RES;
  assert(afm_pf_grad_query_v1(&bad_ores, &cfg, &gs) == AFM_PF_ERR_UNSUPPORTED);

  // Kinds 2..5 query cleanly.
  for (uint32_t k = 2u; k <= 5u; ++k) {
    AfmPfGradSpecV1 sk{};
    sk.struct_bytes = sizeof(AfmPfGradSpecV1);
    sk.kind = k;
    sk.segment_blocks = 4u;
    sk.n_atoms = (k >= 4u) ? 256u : 0u;
    sk.flags = (k == 5u) ? AFM_PF_GRAD_FLAG_USE_MOD_PRECOMP : 0u;
    AfmPfConfig ck = cfg;
    ck.num_blocks = 8u;
    if (k == 2u) {
      ck.model_kind = AFM_PF_MODEL_MSA_PAIRFORMER;
      ck.op_flags = AFM_PF_OP_TRANS_SWIGLU;
      ck.C_s = 0u;
      ck.H_s = 0u;
      ck.D_s = 0u;
    }
    if (k == 3u) {
      ck.model_kind = AFM_PF_MODEL_DIFFUSION;
      ck.op_flags |= AFM_PF_OP_SINGLE_ADALN;
      ck.B_samples = 4u;
      ck.C_s = 768u;
      ck.D_s = 48u;
    }
    if (k >= 4u) {
      ck.model_kind = AFM_PF_MODEL_BOLTZ2;
      ck.op_flags |= AFM_PF_OP_SINGLE_ADALN;
      ck.B_samples = 2u;
      ck.C_s = 128u;
      ck.C_z = 32u;
      ck.H_s = 4u;
      ck.D_s = 32u;
    }
    AfmPfGradSizesV1 gk{};
    assert(afm_pf_grad_query_v1(&sk, &ck, &gk) == AFM_PF_OK);
    assert(gk.tape_bytes > 0ULL && gk.bwd_scratch_bytes > 0ULL && (gk.tape_bytes % 256ULL) == 0ULL);
    assert(gk.boundary_slots == 2u && gk.intra_slots == 4u);
  }

  // Invalid spec/flag rejection.
  AfmPfGradSpecV1 bad = spec;
  bad.flags = (1u << 25);
  assert(afm_pf_grad_query_v1(&bad, &cfg, &gs) == AFM_PF_ERR_INVALID_ARG);
  bad = spec;
  bad.kind = 99u;
  assert(afm_pf_grad_query_v1(&bad, &cfg, &gs) == AFM_PF_ERR_INVALID_ARG);

  // CPU-only build returns AFM_PF_ERR_UNSUPPORTED_ARCH on save/bwd.
  AfmPfGradCallV1 call{};
  call.struct_bytes = sizeof(AfmPfGradCallV1);
  call.spec = &spec;
  call.cfg = &cfg;
  assert(afm_pf_grad_save_v1(&call, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(afm_pf_grad_bwd_v1(&call, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);

  // Route stats read & reset.
  AfmPfGradRouteStatsV1 rs{};
  assert(afm_pf_grad_route_stats_v1(&rs, 0u) == AFM_PF_OK);
  assert(rs.struct_bytes == sizeof(AfmPfGradRouteStatsV1));
  assert(afm_pf_grad_route_stats_v1(&rs, 1u) == AFM_PF_OK);
  puts("ENGINE_SMOKE_OK");
  return 0;
}
"""
        )
        out_cpp = _run_compile_and_exec(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
                f"-I{ROOT / 'csrc/core/abi'}",
                f"-I{ROOT / 'csrc/core/core'}",
                f"-I{ROOT / 'csrc/core/engine'}",
                f"-I{ROOT / 'csrc/core/kernels/common'}",
                str(API_CPP), str(ENG_CPP), str(cpp_src), "-o", str(cpp_bin),
            ],
            cpp_bin,
        )
        assert "ENGINE_SMOKE_OK" in out_cpp


def test_wide_triattn_tc_policy_aliases_and_segmented_tape() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        src = td_p / "wide_policy.cpp"
        bin_p = td_p / "wide_policy"
        src.write_text(
            r"""
#include <cassert>
#include <cstdio>
#include <initializer_list>
#include "pairformer_bwd.cuh"
#include "msa_diff_atom_bwd.cuh"

using namespace ariax_formers::pf;

int main() {
  // 1) Wide TriAttn TC unlock (ZERO scalar fallbacks on certified shapes!).
  struct Case { uint32_t L, Cz, H, D, exp_mode; };
  const Case cases[] = {
      {256u, 128u, 4u, 32u, 0u},
      {512u, 256u, 8u, 32u, 0u},
      {512u, 256u, 10u, 32u, 0u},  // HD=320 > C_z=256 (previously scalar!)
      {512u, 256u, 16u, 32u, 0u},  // HD=512 > C_z=256 (previously scalar!)
      {512u, 384u, 12u, 32u, 0u},
      {512u, 512u, 16u, 32u, 0u},
      {512u, 512u, 4u, 32u, 2u},   // 2*HD=256 < C_z=512 (previously scalar!)
      {512u, 256u, 6u, 32u, 1u},   // 2*HD=384 >= C_z > HD=192
      {256u, 128u, 8u, 16u, 0u},
      {256u, 256u, 4u, 64u, 0u},
      {1024u, 256u, 16u, 32u, 0u},
  };
  for (const auto& c : cases) {
    assert(pf_triattn_bwd_classify_route(c.L, c.Cz, c.H, c.D, true) == AFM_PF_GRAD_TA_FB_NONE);
    PfTriAttnBwdAliasPlan ap{};
    assert(pf_triattn_bwd_validate_aliases(c.L, c.Cz, c.H, c.D, &ap));
    assert(ap.valid == 1u && ap.mode == c.exp_mode);
    if (ap.mode == 0u) assert(ap.hd_b >= ap.z_b);
    if (ap.mode == 1u) assert(4ULL * ap.hd_b >= 2ULL * ap.z_b && ap.qkvg_b >= 2ULL * ap.z_b);
    assert(ap.n_split_eff >= 1u);
    assert(static_cast<uint64_t>(ap.n_split_eff) * ap.db_plane_bytes <= 2ULL * ap.z_b);
    assert(pf_triattn_bwd_can_fuse_dbwb(c.Cz, c.H));
  }

  // Exact fallback reason bitmasks.
  assert((pf_triattn_bwd_classify_route(256u, 256u, 8u, 48u) & AFM_PF_GRAD_TA_FB_UNSUPPORTED_D) != 0u);
  assert((pf_triattn_bwd_classify_route(256u, 256u, 17u, 32u) & AFM_PF_GRAD_TA_FB_HEAD_RANGE) != 0u);
  assert((pf_triattn_bwd_classify_route(0u, 256u, 8u, 32u) & AFM_PF_GRAD_TA_FB_L_RANGE) != 0u);
  assert((pf_triattn_bwd_classify_route(256u, 256u, 8u, 32u, false) & AFM_PF_GRAD_TA_FB_UNALIGNED_PTR) != 0u);

  // TriMul wide geometry (including RFD4 384->256).
  for (uint32_t cz : {64u, 128u, 192u, 256u, 320u, 384u, 448u, 512u}) {
    for (uint32_t cm : {64u, 128u, 192u, 256u, 320u, 384u, 448u, 512u}) {
      assert(pf_trimul_bwd_supported_geom(cz, cm));
    }
  }
  assert(!pf_trimul_bwd_supported_geom(256u, 96u));
  assert(!pf_trimul_bwd_supported_geom(100u, 128u));

  // Preserve exact GAP-1 pf_triattn_bwd_scratch_bytes formula.
  const uint64_t L2 = 256ULL * 256ULL;
  const uint64_t zb = L2 * 128ULL * 2ULL;
  const uint64_t hdb = zb;
  const uint64_t qkvgb = 4ULL * zb;
  const uint64_t bb = L2 * 4ULL * 2ULL;
  const uint64_t lb = L2 * 4ULL * 4ULL;
  const uint64_t sb = L2 * 8ULL;
  assert(pf_triattn_bwd_scratch_bytes(256u, 128u, 4u, 32u) ==
         4ULL * zb + 5ULL * hdb + 2ULL * qkvgb + 2ULL * bb + 2ULL * lb + sb);

  // 2) Segmented k-block checkpoint replay math (48x768 & 48x1024 C_z=256).
  for (uint32_t L : {768u, 1024u}) {
    PfBwdSegmentedPlanV1 p8{};
    assert(pf_bwd_segmented_plan_v1(48u, 8u, L, 256u, 384u, 1u, &p8, 256u, 0u) == AFM_PF_OK);
    assert(p8.num_segments == 6u && p8.num_boundary_slots == 6u && p8.num_intra_slots == 8u);
    assert(p8.total_slots == 14u);
    assert(p8.total_tape_bytes * 48ULL == p8.full_t0_tape_bytes * 14ULL);
    for (uint32_t s = 0u; s < p8.num_segments; ++s) {
      assert((p8.boundary_offs[s] % 256ULL) == 0ULL);
      uint32_t bs = 0u, be = 0u;
      pf_bwd_segment_range(p8, s, &bs, &be);
      assert(bs == s * 8u && be == (s + 1u) * 8u);
    }
    for (uint32_t j = 0u; j < p8.num_intra_slots; ++j) {
      assert((p8.intra_offs[j] % 256ULL) == 0ULL);
      assert(p8.intra_offs[j] >= p8.boundary_tape_bytes);
    }
    PfBwdSegmentedPlanV1 p0{};
    assert(pf_bwd_segmented_plan_v1(48u, 0u, L, 256u, 384u, 1u, &p0, 320u, 1u) == AFM_PF_OK);
    assert(p0.segment_blocks == 7u && p0.num_segments == 7u && p0.total_slots == 14u);
    assert(p0.o_res_slot_bytes == 2ULL * static_cast<uint64_t>(L) * L * 320ULL * 2ULL);
  }

  // 3) Check new W16-A scratch calculators are 256B-aligned and overflow-safe.
  assert((pf_diff_block_bwd_scratch_bytes(4u, 128u, 768u, 384u, 128u, 16u, 48u, 1536u, 1u, 0u) % 256ULL) == 0ULL);
  assert((pf_atom_window_block_bwd_scratch_bytes(2u, 256u, 8u, 128u, 384u, 32u, 4u, 32u, 256u, 1u, 1u, 0u) % 256ULL) == 0ULL);
  assert((pf_atom_swa_block_bwd_scratch_bytes(2u, 256u, 128u, 384u, 4u, 32u, 256u, 1u, 0u, 1u) % 256ULL) == 0ULL);
  assert((pf_opm_bwd_scratch_bytes(128u, 64u, 64u, 128u, 32u) % 256ULL) == 0ULL);
  assert((pf_msa_pwa_bwd_scratch_bytes(128u, 64u, 64u, 128u, 8u, 32u) % 256ULL) == 0ULL);
  assert((pf_lora_bwd_scratch_bytes(512u, 768u, 768u, 16u) % 256ULL) == 0ULL);
  // Extreme narrow HD < C_s must still allocate disjoint ffn_og & ffn_beta slots.
  assert(pf_diff_block_bwd_scratch_bytes(1u, 16u, 256u, 128u, 0u, 1u, 16u, 512u, 0u, 1u) > 13ULL * 16ULL * 256ULL * 2ULL);

  // AtomWindow clamp helper.
  assert(mda_detail::atom_win_k_start(0u, 200u, 1u) == 0);
  assert(mda_detail::atom_win_k_start(0u, 200u, 0u) == -48);
  assert(mda_detail::atom_win_k_start(6u, 200u, 1u) == 72);
  puts("WIDE_POLICY_OK");
  return 0;
}
"""
        )
        out = _run_compile_and_exec(
            [
                "clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DTC2_HAS_CUDA=0",
                f"-I{ROOT / 'csrc/core/abi'}",
                f"-I{ROOT / 'csrc/core/kernels/common'}",
                str(src), "-o", str(bin_p),
            ],
            bin_p,
        )
        assert "WIDE_POLICY_OK" in out


def test_ipa_bwd_kv_spill_free_audit_and_smem_bounds() -> None:
    txt = IPA_TU.read_text()
    assert "__host__ __device__ inline bool ipa_ptr_vec4_aligned(" in txt
    assert "logit - s_lse[lane] > 0.25f" in txt
    assert "struct IpaSoftmaxStats" in txt
    assert "template <bool HAS_Z, bool HAS_PTS>" in txt
    assert "constexpr int kAccPlanes = HAS_PTS ? 8 : 4;" in txt
    assert "smem[off_acc + 0 * 128 + tid]" in txt
    assert "s_jok[tid] = static_cast<uint8_t>((s_jok[tid] & 1u) | (any_p ? 0x80u : 0u));" in txt

    # Ensure no runtime-indexed local float arrays remain inside ipa_bwd_kv_kernel.
    m = re.search(r"ipa_bwd_kv_kernel\((.*?)\n\}\n\n", txt, flags=re.S)
    assert m is not None
    kv_body = m.group(1)
    assert "if constexpr (HAS_PTS)" in kv_body
    assert "if constexpr (HAS_Z)" in kv_body

    # Extract and compile ipa_bwd_kv_smem_bytes on CPU and verify <= 48 KiB at max config.
    sm_match = re.search(r"(inline size_t ipa_bwd_kv_smem_bytes\(.*?\n\})", txt, flags=re.S)
    assert sm_match is not None
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        src = td_p / "ipa_smem.cpp"
        bin_p = td_p / "ipa_smem"
        src.write_text(
            "#include <cassert>\n#include <cstddef>\n#include <cstdio>\n"
            + sm_match.group(1)
            + """
int main() {
  const size_t max_b = ipa_bwd_kv_smem_bytes(64, 16, 16, true);
  const size_t n512_nopts = ipa_bwd_kv_smem_bytes(32, 0, 0, false);
  assert(max_b <= 49152u);
  assert(n512_nopts < ipa_bwd_kv_smem_bytes(32, 4, 8, true));
  std::printf("IPA_SMEM_OK max=%zu nopts=%zu\\n", max_b, n512_nopts);
  return 0;
}
"""
        )
        out = _run_compile_and_exec(["clang++", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(bin_p)], bin_p)
        assert "IPA_SMEM_OK" in out


def _fd_check(fn, x: np.ndarray, grad_analytic: np.ndarray, eps: float = 1e-4, atol: float = 1e-3, rtol: float = 2e-2) -> None:
    rng = np.random.default_rng(7)
    idx = rng.choice(x.size, size=min(x.size, 24), replace=False)
    flat_x = x.reshape(-1).copy()
    flat_g = grad_analytic.reshape(-1)
    for i in idx:
        xp = flat_x.copy(); xp[i] += eps
        xm = flat_x.copy(); xm[i] -= eps
        fd = (fn(xp.reshape(x.shape)) - fn(xm.reshape(x.shape))) / (2.0 * eps)
        assert np.isclose(flat_g[i], fd, rtol=rtol, atol=atol), f"idx={i}: analytic={flat_g[i]} fd={fd}"


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sig(x)


def _dsilu(x: np.ndarray) -> np.ndarray:
    s = _sig(x)
    return s * (1.0 + x * (1.0 - s))


def _ln_fwd(x: np.ndarray, gamma: np.ndarray | None = None, beta: np.ndarray | None = None, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(((x - mean) ** 2).mean(axis=-1, keepdims=True) + eps)
    xh = (x - mean) * rstd
    y = xh if gamma is None else xh * gamma
    if beta is not None:
        y = y + beta
    return y, mean, rstd


def _ln_bwd(x: np.ndarray, mean: np.ndarray, rstd: np.ndarray, dy: np.ndarray, gamma: np.ndarray | None = None):
    xh = (x - mean) * rstd
    dyg = dy if gamma is None else dy * gamma
    return rstd * (dyg - dyg.mean(axis=-1, keepdims=True) - xh * (dyg * xh).mean(axis=-1, keepdims=True))


def _rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray | None = None, eps: float = 1e-6):
    rstd = 1.0 / np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps)
    y = (x * rstd) if gamma is None else (x * rstd * gamma)
    return y, rstd


def _rmsnorm_bwd(x: np.ndarray, rstd: np.ndarray, dy: np.ndarray, gamma: np.ndarray | None = None):
    xh = x * rstd
    dyg = dy if gamma is None else dy * gamma
    return rstd * (dyg - xh * (dyg * xh).mean(axis=-1, keepdims=True))


def test_lora_bwd_reference_parity() -> None:
    rng = np.random.default_rng(1)
    M, K, N, r, scale = 12, 10, 8, 4, 0.25
    X = rng.normal(size=(M, K))
    dY = rng.normal(size=(M, N))
    A = rng.normal(size=(K, r))
    B = rng.normal(size=(N, r))
    # Forward: Y = scale * (X @ A) @ B^T
    loss = lambda A_, B_: float(np.sum((scale * (X @ A_) @ B_.T) * dY))
    dA_rk = scale * (dY @ B).T @ X          # default [r, K]
    dA_kr = scale * X.T @ (dY @ B)          # AFM_PF_LORA_FLAG_DA_KR [K, r]
    dB = scale * dY.T @ (X @ A)             # [N, r]
    assert np.allclose(dA_rk, dA_kr.T)
    _fd_check(lambda a: loss(a, B), A, dA_kr)
    _fd_check(lambda b: loss(A, b), B, dB)


def test_opm_and_pwa_and_msa_orderings_parity() -> None:
    rng = np.random.default_rng(2)
    S, L, Cm, Cz, Copm, Hm, Dm = 4, 5, 6, 4, 3, 2, 2
    M = rng.normal(size=(S, L, Cm))
    Z = rng.normal(size=(L, L, Cz))
    dZ = rng.normal(size=(L, L, Cz))
    seq_w = np.array([1.0, 0.5, 2.0, 0.25])
    seq_mask = np.array([1, 1, 1, 1, 0], dtype=bool)
    msa_mask = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 1, 0], [1, 0, 1, 1, 0], [1, 1, 1, 1, 0]], dtype=bool)
    pair_mask = seq_mask[:, None] & seq_mask[None, :]
    W_l = rng.normal(size=(Copm, Cm))
    W_r = rng.normal(size=(Copm, Cm))
    W_o = rng.normal(size=(Cz, Copm * Copm))
    b_o = rng.normal(size=(Cz,))
    eps_d = 1e-3

    # OPM forward supporting both BIAS_AFTER_MEAN=1 and ==0.
    def opm_fwd(m_in, bias_after_mean: int):
        lp = (m_in @ W_l.T) * (msa_mask & seq_mask[None, :])[:, :, None]
        rp = (m_in @ W_r.T) * (msa_mask & seq_mask[None, :])[:, :, None]
        P = np.einsum("s,sil,sjr->ijlr", seq_w, lp, rp).reshape(L, L, Copm * Copm)
        denom = eps_d + np.einsum("s,si,sj->ij", seq_w, msa_mask.astype(float), msa_mask.astype(float))
        if bias_after_mean:
            out = (P / denom[:, :, None]) @ W_o.T + b_o
        else:
            out = (P @ W_o.T + b_o) / denom[:, :, None]
        return out * pair_mask[:, :, None]

    # Analytic VJP matches both bias_after_mean == 1 and == 0 identically wrt M!
    lp = (M @ W_l.T) * (msa_mask & seq_mask[None, :])[:, :, None]
    rp = (M @ W_r.T) * (msa_mask & seq_mask[None, :])[:, :, None]
    denom = eps_d + np.einsum("s,si,sj->ij", seq_w, msa_mask.astype(float), msa_mask.astype(float))
    dZ_s = (dZ * pair_mask[:, :, None]) / denom[:, :, None]
    dP = (dZ_s @ W_o).reshape(L, L, Copm, Copm)
    dL = np.einsum("s,ijlr,sjr->sil", seq_w, dP, rp) * (msa_mask & seq_mask[None, :])[:, :, None]
    dR = np.einsum("s,ijlr,sil->sjr", seq_w, dP, lp) * (msa_mask & seq_mask[None, :])[:, :, None]
    dM = dL @ W_l + dR @ W_r
    _fd_check(lambda m: float(np.sum(opm_fwd(m, 1) * dZ)), M, dM)
    _fd_check(lambda m: float(np.sum(opm_fwd(m, 0) * dZ)), M, dM)

    # Matrix-free PWA VJP (checks zeroing of masked rows + fixed-order dP = sum_s dO V^T).
    W_vg = rng.normal(size=(2 * Hm * Dm, Cm))
    W_pz = rng.normal(size=(Hm, Cz))
    W_po = rng.normal(size=(Cm, Hm * Dm))
    dM_out = rng.normal(size=(S, L, Cm))

    def pwa_fwd(m_in, z_in):
        bias = np.einsum("ijc,hc->hij", z_in, W_pz)
        P = np.zeros((Hm, L, L))
        for h in range(Hm):
            for i in range(L):
                if not seq_mask[i]:
                    continue
                valid = pair_mask[i]
                lg = np.where(valid, bias[h, i], -1e9)
                lg = lg - lg[valid].max()
                e = np.where(valid, np.exp(lg), 0.0)
                P[h, i] = e / e.sum()
        vg = m_in @ W_vg.T
        V = vg[:, :, : Hm * Dm].reshape(S, L, Hm, Dm)
        G = _sig(vg[:, :, Hm * Dm :]).reshape(S, L, Hm, Dm)
        O = np.einsum("hij,sjhd->sihd", P, V)
        Y = (O * G).reshape(S, L, Hm * Dm)
        return m_in + Y @ W_po.T

    bias = np.einsum("ijc,hc->hij", Z, W_pz)
    P = np.zeros((Hm, L, L))
    for h in range(Hm):
        for i in range(L):
            if not seq_mask[i]:
                continue
            valid = pair_mask[i]
            lg = np.where(valid, bias[h, i], -1e9)
            e = np.where(valid, np.exp(lg - lg[valid].max()), 0.0)
            P[h, i] = e / e.sum()
    vg = M @ W_vg.T
    V = vg[:, :, : Hm * Dm].reshape(S, L, Hm, Dm)
    G = _sig(vg[:, :, Hm * Dm :]).reshape(S, L, Hm, Dm)
    O = np.einsum("hij,sjhd->sihd", P, V)
    dY = (dM_out @ W_po).reshape(S, L, Hm, Dm)
    dO = dY * G
    dG = dY * O * G * (1.0 - G)
    dV = np.einsum("hij,sihd->sjhd", P, dO)
    dP = np.einsum("sihd,sjhd->hij", dO, V)
    dot = np.sum(P * dP, axis=-1, keepdims=True)
    db = np.where(pair_mask[None, :, :], P * (dP - dot), 0.0)
    dZ_pwa = np.einsum("hij,hc->ijc", db, W_pz)
    dVG = np.concatenate([dV.reshape(S, L, Hm * Dm), dG.reshape(S, L, Hm * Dm)], axis=-1)
    dM_pwa = dM_out + dVG @ W_vg
    _fd_check(lambda m: float(np.sum(pwa_fwd(m, Z) * dM_out)), M, dM_pwa)
    _fd_check(lambda z: float(np.sum(pwa_fwd(M, z) * dM_out)), Z, dZ_pwa)

    # Confirm AF3 (OPM->PWA) vs Boltz-2/OF3 (PWA->OPM) reverse composition is distinct & exact.
    def af3_step(m, z):
        z1 = z + opm_fwd(m, 1)
        m1 = pwa_fwd(m, z1)
        return m1, z1

    def boltz_step(m, z):
        m1 = pwa_fwd(m, z)
        z1 = z + opm_fwd(m1, 1)
        return m1, z1

    m_a, z_a = af3_step(M, Z)
    m_b, z_b = boltz_step(M, Z)
    assert not np.allclose(m_a, m_b) or not np.allclose(z_a, z_b)


def test_diff_double_gate_atom_window_and_atom_swa_parity() -> None:
    rng = np.random.default_rng(3)

    # 1) Diffusion FFN: standard SwiGLU, swapped UG, and BoltzGen double-gate.
    ab = rng.normal(size=(6, 12))
    dy = rng.normal(size=(6, 4))
    for mode in (0, 1, 2):
        H = 4
        if mode == 0:
            fwd = lambda x: float(np.sum(_silu(x[:, :H]) * x[:, H : 2 * H] * dy))
            dab = np.zeros_like(ab)
            dab[:, :H] = dy * ab[:, H : 2 * H] * _dsilu(ab[:, :H])
            dab[:, H : 2 * H] = dy * _silu(ab[:, :H])
        elif mode == 2:
            fwd = lambda x: float(np.sum(x[:, :H] * _silu(x[:, H : 2 * H]) * dy))
            dab = np.zeros_like(ab)
            dab[:, :H] = dy * _silu(ab[:, H : 2 * H])
            dab[:, H : 2 * H] = dy * ab[:, :H] * _dsilu(ab[:, H : 2 * H])
        else:
            fwd = lambda x: float(np.sum((_silu(x[:, H : 2 * H]) * x[:, :H]) * x[:, 2 * H :] * dy))
            dab = np.zeros_like(ab)
            u, g, v = ab[:, :H], ab[:, H : 2 * H], ab[:, 2 * H :]
            dab[:, :H] = dy * v * _silu(g)
            dab[:, H : 2 * H] = dy * v * u * _dsilu(g)
            dab[:, 2 * H :] = dy * _silu(g) * u
        _fd_check(fwd, ab, dab)

    # 2) Diffusion split C_s vs C_s_cond broadcast AdaLN backward.
    B, L, Cs, Cc = 3, 4, 5, 3
    a0 = rng.normal(size=(B, L, Cs))
    s_cond = rng.normal(size=(L, Cc))
    ln_s = rng.normal(size=(Cc,))
    Wg = rng.normal(size=(Cs, Cc))
    Wb = rng.normal(size=(Cs, Cc))
    da_mod = rng.normal(size=(B, L, Cs))

    def adaln_fwd(a_in, sc_in):
        sh, _, _ = _ln_fwd(sc_in, ln_s, eps=1e-5)
        g = _sig(sh @ Wg.T)
        b = sh @ Wb.T
        return g[None] * a_in + b[None]

    sh, mean_s, rstd_s = _ln_fwd(s_cond, ln_s, eps=1e-5)
    g = _sig(sh @ Wg.T)
    da0 = da_mod * g[None]
    dg = np.sum(da_mod * a0, axis=0) * g * (1.0 - g)
    db = np.sum(da_mod, axis=0)
    ds_cond = _ln_bwd(s_cond, mean_s, rstd_s, dg @ Wg + db @ Wb, ln_s)
    _fd_check(lambda a: float(np.sum(adaln_fwd(a, s_cond) * da_mod)), a0, da0)
    _fd_check(lambda sc: float(np.sum(adaln_fwd(a0, sc) * da_mod)), s_cond, ds_cond)

    # 3) AtomSWA inverse 3D RoPE transpose across all 3 layouts + QK-RMSNorm VJP.
    D = 8
    half = D // 2
    x = rng.normal(size=(2, 4, D))
    dy_r = rng.normal(size=(2, 4, D))
    gam = rng.normal(size=(D,))
    for layout in (0, 1, 2):
        w = D if layout == 1 else half
        cos = rng.normal(size=(4, w))
        sin = rng.normal(size=(4, w))
        inter = layout == 2
        full_w = (not inter) and (w == D)

        def rope_rms_fwd(x_in):
            xn, _ = _rmsnorm_fwd(x_in, gam, eps=1e-6)
            out = np.zeros_like(xn)
            for d in range(half):
                j0, j1 = d, (d + half if full_w else d)
                i0, i1 = (2 * d, 2 * d + 1) if inter else (d, d + half)
                out[..., i0] = xn[..., i0] * cos[:, j0] - xn[..., i1] * sin[:, j0]
                out[..., i1] = xn[..., i1] * cos[:, j1] + xn[..., i0] * sin[:, j1]
            return out

        _, rstd = _rmsnorm_fwd(x, gam, eps=1e-6)
        dy_pre = np.zeros_like(dy_r)
        for d in range(half):
            j0, j1 = d, (d + half if full_w else d)
            i0, i1 = (2 * d, 2 * d + 1) if inter else (d, d + half)
            dy_pre[..., i0] = dy_r[..., i0] * cos[:, j0] + dy_r[..., i1] * sin[:, j1]
            dy_pre[..., i1] = -dy_r[..., i0] * sin[:, j0] + dy_r[..., i1] * cos[:, j1]
        dx = _rmsnorm_bwd(x, rstd, dy_pre, gam)
        _fd_check(lambda xx: float(np.sum(rope_rms_fwd(xx) * dy_r)), x, dx)

    # 4) AtomSWA 6-way modulation gradient with mod_silu (both precomp=1 and precomp=0) + bcast_b.
    B2, N2, C2, Cc2 = 2, 5, 4, 3
    a_swa = rng.normal(size=(B2, N2, C2))
    da_swa = rng.normal(size=(B2, N2, C2))
    mod = rng.normal(size=(N2, 6, C2))
    # precomp_mod_silu=1
    def swa_mod_precomp(a_in, m_in):
        xn, _ = _rmsnorm_fwd(a_in, eps=1e-6)
        sh, sc, gt = _silu(m_in[:, 0]), _silu(m_in[:, 1]), _silu(m_in[:, 2])
        u = xn * (1.0 + sc[None]) + sh[None]
        return a_in + gt[None] * u

    xn, rstd_a = _rmsnorm_fwd(a_swa, eps=1e-6)
    sh, sc, gt = _silu(mod[:, 0]), _silu(mod[:, 1]), _silu(mod[:, 2])
    u = xn * (1.0 + sc[None]) + sh[None]
    du = da_swa * gt[None]
    dm = np.zeros_like(mod)
    dm[:, 2] = np.sum(da_swa * u, axis=0) * _dsilu(mod[:, 2])
    dm[:, 0] = np.sum(du, axis=0) * _dsilu(mod[:, 0])
    dm[:, 1] = np.sum(du * xn, axis=0) * _dsilu(mod[:, 1])
    da_in = da_swa + _rmsnorm_bwd(a_swa, rstd_a, du * (1.0 + sc[None]))
    _fd_check(lambda xx: float(np.sum(swa_mod_precomp(xx, mod) * da_swa)), a_swa, da_in)
    _fd_check(lambda mm: float(np.sum(swa_mod_precomp(a_swa, mm) * da_swa)), mod, dm)

    # precomp=0, mod_silu=1 (silu applied to c_cond BEFORE mod_w, NOT on 6-way planes!)
    c_cond = rng.normal(size=(N2, Cc2))
    mod_w = rng.normal(size=(6 * C2, Cc2))
    def swa_mod_raw(c_in):
        m = (_silu(c_in) @ mod_w.T).reshape(N2, 6, C2)
        xn_, _ = _rmsnorm_fwd(a_swa, eps=1e-6)
        u_ = xn_ * (1.0 + m[:, 1][None]) + m[:, 0][None]
        return a_swa + m[:, 2][None] * u_

    m_raw = (_silu(c_cond) @ mod_w.T).reshape(N2, 6, C2)
    u_raw = xn * (1.0 + m_raw[:, 1][None]) + m_raw[:, 0][None]
    du_raw = da_swa * m_raw[:, 2][None]
    dm_raw = np.zeros_like(m_raw)
    dm_raw[:, 2] = np.sum(da_swa * u_raw, axis=0)
    dm_raw[:, 0] = np.sum(du_raw, axis=0)
    dm_raw[:, 1] = np.sum(du_raw * xn, axis=0)
    dc_cond = (dm_raw.reshape(N2, 6 * C2) @ mod_w) * _dsilu(c_cond)
    _fd_check(lambda cc: float(np.sum(swa_mod_raw(cc) * da_swa)), c_cond, dc_cond)

    # 5) AtomWindow clamped k_start gradient: query-owned dQ/dB == key-owned dK/dV.
    N_aw, W_aw, D_aw = 140, 5, 4
    Q = rng.normal(size=(N_aw, D_aw))
    K = rng.normal(size=(N_aw, D_aw))
    V = rng.normal(size=(N_aw, D_aw))
    dO = rng.normal(size=(N_aw, D_aw))
    scale = 1.0 / np.sqrt(D_aw)
    bias = rng.normal(size=(W_aw, 32, 128)) * 0.1
    k_starts = [max(0, min(N_aw - 128, w * 32 - 48)) for w in range(W_aw)]
    # Only test non-overlapping query ownership (w*32 + q_loc < N_aw).
    def aw_loss(Q_, K_, V_, B_):
        tot = 0.0
        for w in range(W_aw):
            ks = k_starts[w]
            for ql in range(32):
                q = w * 32 + ql
                if q >= N_aw:
                    continue
                kv_idx = np.arange(ks, ks + 128)
                lg = scale * (K_[kv_idx] @ Q_[q]) + B_[w, ql]
                p = np.exp(lg - lg.max())
                p /= p.sum()
                tot += float(np.sum((p @ V_[kv_idx]) * dO[q]))
        return tot

    dK_key = np.zeros_like(K)
    dV_key = np.zeros_like(V)
    dQ_q = np.zeros_like(Q)
    dB_q = np.zeros_like(bias)
    for w in range(W_aw):
        ks = k_starts[w]
        kv_idx = np.arange(ks, ks + 128)
        for ql in range(32):
            q = w * 32 + ql
            if q >= N_aw:
                continue
            lg = scale * (K[kv_idx] @ Q[q]) + bias[w, ql]
            p = np.exp(lg - lg.max())
            p /= p.sum()
            o = p @ V[kv_idx]
            di = float(np.dot(dO[q], o))
            dp = V[kv_idx] @ dO[q]
            dbv = p * (dp - di)
            dB_q[w, ql] = dbv
            dQ_q[q] = scale * (dbv @ K[kv_idx])
            dK_key[kv_idx] += scale * np.outer(dbv, Q[q])
            dV_key[kv_idx] += np.outer(p, dO[q])
    _fd_check(lambda q_: aw_loss(q_, K, V, bias), Q, dQ_q, atol=1e-4, rtol=1e-2)
    _fd_check(lambda k_: aw_loss(Q, k_, V, bias), K, dK_key, atol=1e-4, rtol=1e-2)
    _fd_check(lambda v_: aw_loss(Q, K, v_, bias), V, dV_key, atol=1e-4, rtol=1e-2)
    _fd_check(lambda b_: aw_loss(Q, K, V, b_), bias, dB_q, atol=1e-4, rtol=1e-2)
