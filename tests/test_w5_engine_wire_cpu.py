# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Wave 5 end-to-end CPU verification for C-ABI v2.2, engine wiring, and plugins.

Verifies every merged Wave 5 pillar without requiring a GPU:
  1. Build system & version scripts: boltzgen_ops_tu.cu registered, all exported
     C-ABI symbols covered by afm_core.ver / afm_torch.ver, zero forbidden CUDA
     tokens in afm_torch_bridge.cpp.
  2. Nocuda compiled shared library (afm_pairformer_api.cpp + pairformer_engine.cpp
     + esmc_engine.cpp):
       - W5-C256-WIDE: C_z in {64, 128, 192, 256, 320, 384, 448, 512}, C_s=512,
         D_tri=64, H_tri=16, decoupled C_z_mid with skip_triattn=1, plus rejections.
       - W5-BWD-OPT: vram_budget_bytes > 0 activates T1_OLSE / T1_TCLL / k_full_blocks.
       - W5-ESMC: T1_RESIDENT, MXFP8_BLK32, and ESM2-3B (ACT_GELU | LN_BIAS | FP8_BF16_ENDPOINTS).
       - W5-BOLTZGEN-OPS + AtomWindow V2 C-ABI exports and nocuda contracts.
  3. CUDA-1 mock dispatch harness (pairformer_engine.cpp, -DTC2_HAS_CUDA=1 -DTC2_ARCH_ID=120):
       - Diffusion !bo.has_q_bias bug REMOVED (has_q_bias=1 routes to v2 with q_b!).
       - Diffusion COMP_HBM_STORAGE precomputes E4M3 pair biases & passes bias_is_e4m3=1.
       - Diffusion C_s=768 routes through pf_diff_adaln_swiglu_fused_launch /
         launch_mxfp8_diff_ffw_swiglu (keeping QKVg & OutProj strictly BF16!) and
         windowed conditioning (pf_diff_adaln_cond_window_launch).
       - C_z=256 BF16 Seam 1 & C_z=512 launch_pair_trans_wide_sm120a & comp_hbm_storage.
       - MSA OPM FAST_MXFP8 routes to tc2::trunk::launch_mxfp8_fused_opm.
       - T1_TCLL saves tm_t_cll in fwd and calls pf_trimul_bwd_with_saved_tcll_launch in bwd.
       - afm_pf_atom_window_attn_fwd routes to pf_atom_window_attn_fwd_v2_launch.
  4. Optional BoltzGen (``AFM_TEST_BOLTZGEN_SRC``) MiniTriangularUpdate, MiniformerModule,
     MiniformerNoSeqModule, and ConditionedTransitionBlock convert & match upstream.
  5. plugins/esmfold2_pipeline.py plumbs esmc_fp8_mode=2, esmc_op_flags, and
     esmc_vram_budget_bytes cleanly and resets on unpatch.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest
from _cuda_mock_helpers import ENGINE_FP32_LAUNCHER_STUBS_BODY
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
CORE_DIR = REPO / "csrc" / "core"
ABI_DIR = CORE_DIR / "abi"
ENGINE_DIR = CORE_DIR / "engine"
TORCH_EXT_DIR = REPO / "csrc" / "torch_ext"
_BOLTZGEN_SRC_ENV = os.environ.get("AFM_TEST_BOLTZGEN_SRC") or ""
BOLTZGEN_SRC = Path(_BOLTZGEN_SRC_ENV) if _BOLTZGEN_SRC_ENV else None

sys.path.insert(0, str(REPO / "python"))

from ariax_formers.jax import build as jax_build
from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.torch.convert import convert as afm_convert_fn, unconvert as afm_unconvert_fn
from ariax_formers.torch import ops as torch_ops
from ariax_formers.torch.ops import EsmcFlag, EsmcFp8Mode, OpFlag
from ariax_formers.torch.weight_cache import TorchWeightSlabCache


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


def _write_cuda_stubs(stub_dir: Path) -> None:
    (stub_dir / "cuda_runtime.h").write_text(
        """
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaError_t;
typedef int cudaMemcpyKind;
typedef int cudaDeviceAttr;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaEventDisableTiming = 2,
  cudaStreamNonBlocking = 1,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToDevice = 3,
  cudaStreamCaptureStatusNone = 0,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
typedef int cudaStreamCaptureStatus;
extern "C" cudaError_t cudaGetDevice(int*);
extern "C" cudaError_t cudaSetDevice(int);
extern "C" cudaError_t cudaDeviceGetAttribute(int*, int, int);
extern "C" cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*);
extern "C" cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t);
extern "C" cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t);
extern "C" cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t);
extern "C" cudaError_t cudaMemset2DAsync(void*, size_t, int, size_t, size_t, cudaStream_t);
extern "C" cudaError_t cudaMalloc(void**, size_t);
extern "C" cudaError_t cudaFree(void*);
extern "C" cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
extern "C" cudaError_t cudaEventDestroy(cudaEvent_t);
extern "C" cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t cudaEventSynchronize(cudaEvent_t);
extern "C" cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
extern "C" cudaError_t cudaStreamDestroy(cudaStream_t);
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);
extern "C" cudaError_t cudaGetLastError(void);
extern "C" const char* cudaGetErrorString(cudaError_t);
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        "#pragma once\ntypedef struct { unsigned short x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (stub_dir / "cuda_fp16.h").write_text(
        "#pragma once\ntypedef struct { unsigned short x; } __half;\n",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """
#pragma once
#include <stddef.h>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
extern "C" cublasStatus_t cublasCreate(cublasHandle_t*);
extern "C" cublasStatus_t cublasSetStream(cublasHandle_t, void*);
extern "C" cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t);
extern "C" cublasStatus_t cublasGemmEx(
    cublasHandle_t, int, int, int, int, int, const void*,
    const void*, int, int, const void*, int, int, const void*,
    void*, int, int, int, int);
""",
        encoding="utf-8",
    )


def test_w5_build_version_scripts_and_source_hygiene():
    # 1) boltzgen_ops_tu.cu registered in build system.
    for arch_tag in ("sm80", "sm90a", "sm120a"):
        host_cpps, cu_files = jax_build._discover_trunk_sources(arch_tag)
        names = {p.name for p in host_cpps} | {p.name for p in cu_files}
        assert "boltzgen_ops_tu.cu" in names

    # 2) Every afm_pf_* and afm_esmc_* declared in C-ABI headers matches afm_core.ver.
    core_ver = (ABI_DIR / "afm_core.ver").read_text(encoding="utf-8")
    assert "afm_pf_*;" in core_ver
    assert "afm_esmc_*;" in core_ver
    assert "local:" in core_ver

    pf_h = (ABI_DIR / "afm_pairformer_v2_api.h").read_text(encoding="utf-8")
    esmc_h = (ABI_DIR / "afm_esmc_api.h").read_text(encoding="utf-8")
    for expected in (
        "afm_pf_boltzgen_mini_trimul_query_sizes",
        "afm_pf_boltzgen_mini_trimul_fwd",
        "afm_pf_boltzgen_miniformer_query_sizes",
        "afm_pf_boltzgen_miniformer_fwd",
        "afm_pf_boltzgen_cond_trans_query_sizes",
        "afm_pf_boltzgen_cond_trans_fwd",
        "afm_pf_atom_window_attn_fwd",
    ):
        assert expected in pf_h
    assert "AFM_ESMC_FLAG_ACT_GELU" in esmc_h
    assert "AFM_ESMC_FLAG_LN_BIAS" in esmc_h
    assert "AFM_ESMC_FLAG_FP8_BF16_ENDPOINTS" in esmc_h
    assert "AFM_ESMC_FP8_MXFP8_BLK32" in esmc_h

    # 3) Version script hygiene for afm_torch.ver and zero CUDA tokens in afm_torch_bridge.cpp.
    torch_ver = (TORCH_EXT_DIR / "afm_torch.ver").read_text(encoding="utf-8")
    assert "afm_torch_*;" in torch_ver and "PyInit_*;" in torch_ver
    bridge_stripped = _strip_cpp_comments((TORCH_EXT_DIR / "afm_torch_bridge.cpp").read_text(encoding="utf-8"))
    for forbidden in ("cudaMalloc", "cudaFree", "cublasCreate", "cublasGemm", "<<<", "__global__", "TORCH_LIBRARY"):
        assert forbidden not in bridge_stripped

    # 4) Engine source invariants: !bo.has_q_bias bug gone, opmFusedH16K NOT enabled,
    #    SINGLE_TRANS_FP32 disables MXFP8 diff FFW, pf_should_fuse_diff_epilogue_res honored.
    eng_cpp = _strip_cpp_comments((ENGINE_DIR / "pairformer_engine.cpp").read_text(encoding="utf-8"))
    assert "!bo.has_q_bias" not in eng_cpp
    assert "pf_diff_multisample_apb_attn_v2_launch" in eng_cpp
    assert "pf_diff_precompute_all_biases_e4m3_launch" in eng_cpp
    assert "pf_diff_adaln_swiglu_cublas_launch" in eng_cpp
    assert "pf_diff_adaln_cond_direct_asym_launch" in eng_cpp
    assert "pf_diff_adaln_norm_modulate_v3_launch" in eng_cpp
    assert "pf_diff_outproj_gated_res_launch" in eng_cpp
    assert "pf_should_fuse_diff_epilogue_res" in eng_cpp
    assert "launch_mxfp8_diff_ffw_swiglu" in eng_cpp
    assert "launch_mxfp8_fused_opm" in eng_cpp
    assert "launch_seam1_tm_out_k3_to_tm_in_k1" in eng_cpp
    assert "launch_pair_trans_wide_sm120a" in eng_cpp
    assert "pf_trimul_fwd_save_tcll_launch" in eng_cpp
    assert "pf_trimul_bwd_with_saved_tcll_launch" in eng_cpp
    assert "pf_atom_window_attn_fwd_v2_launch" in eng_cpp
    assert "opmFusedH16K" not in eng_cpp
    assert "AFM_PF_OP_SINGLE_TRANS_FP32" in eng_cpp


def test_w5_nocuda_cabi_queries_and_graded_tape(tmp_path: Path):
    driver = tmp_path / "nocuda_driver.cpp"
    driver.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include "abi/afm_esmc_api.h"
#include "abi/afm_pairformer_v2_api.h"

static AfmPfConfig mk_pf(uint32_t arch, uint32_t kind) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = arch;
  c.model_kind = kind;
  c.num_blocks = 2;
  c.L = 64;
  c.B_samples = 1;
  c.C_z = 128;
  c.C_z_mid = 128;
  c.C_s = 384;
  c.H_tri = 4;
  c.D_tri = 32;
  c.H_s = 16;
  c.D_s = 24;
  c.trans_factor = 4;
  c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 1, 0, 1e-5f};
  return c;
}

int main() {
  // 1) W5-C256-WIDE widths: 64..512 step 64, C_s=512, D_tri=64, H_tri=16.
  for (uint32_t cz : {64u, 128u, 192u, 256u, 320u, 384u, 448u, 512u}) {
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_BOLTZ2);
    c.C_z = cz; c.C_z_mid = cz;
    c.H_tri = cz / 32u; c.D_tri = 32u;
    c.C_s = 512; c.H_s = 16; c.D_s = 32;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    assert(sz.slab_bytes > 0 && sz.fwd_scratch_bytes > 0);
  }
  // IntelliFold-2 C_z=512, H_tri=8 x D_tri=64.
  {
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_BOLTZ2);
    c.C_z = 512; c.C_z_mid = 512; c.H_tri = 8; c.D_tri = 64;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
  }
  // RFD4-Proteina decoupled C_z=384 -> C_z_mid=256 with SKIP_TRIATTN.
  {
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_ESMFOLD2);
    c.C_z = 384; c.C_z_mid = 256; c.H_tri = 0; c.D_tri = 0;
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
  }
  // Protenix(c_z=256, hidden_scale_up=False) H_tri=4*D_tri=32 (HD=128 != 256) now accepted generically;
  // invalid HD (H_tri=3, D_tri=16 => HD=48, not multiple of 32) rejected when !skip_triattn.
  {
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_PROTENIX_V2);
    c.C_z = 256; c.C_z_mid = 256; c.H_tri = 4; c.D_tri = 32;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    c.H_tri = 3; c.D_tri = 16;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
  }
  // Reject C_z=96, C_z=576, reserved[3]=1, op_flags=(1<<32).
  {
    AfmPfSizes sz{};
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_BOLTZ2);
    c.C_z = 96; c.C_z_mid = 96;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
    c = mk_pf(120, AFM_PF_MODEL_BOLTZ2);
    c.C_z = 576; c.C_z_mid = 576;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
    c = mk_pf(120, AFM_PF_MODEL_BOLTZ2);
    c.reserved[3] = 1u;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
    c = mk_pf(120, AFM_PF_MODEL_BOLTZ2);
    c.op_flags |= (1ULL << 32);
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_INVALID_ARG);
  }

  // 2) W5-BWD-OPT: vram_budget_bytes > 0 activates T1_OLSE (bit 0), T1_TCLL (bit 1), k_full_blocks.
  {
    AfmPfConfig c = mk_pf(120, AFM_PF_MODEL_BOLTZ2);
    c.num_blocks = 4; c.L = 128; c.C_z = 128; c.C_z_mid = 128;
    AfmPfSizes sz0{}, sz_big{};
    assert(afm_pf_query_sizes(&c, &sz0) == AFM_PF_OK);
    assert(sz0.reserved[0] == 0ULL && sz0.reserved[1] == 0ULL);

    afm_pf_set_vram_budget_bytes(&c, 2ULL << 30);
    assert(afm_pf_get_vram_budget_bytes(&c) == (2ULL << 30));
    assert(afm_pf_query_sizes(&c, &sz_big) == AFM_PF_OK);
    assert((sz_big.reserved[0] & 1ULL) != 0ULL);
    assert((sz_big.reserved[0] & 2ULL) == 0ULL);  // P1-09: V1 C_z=128 route skips T1_TCLL.
    assert(sz_big.reserved[1] > 0ULL);
    assert(sz_big.bwd_tape_bytes > sz0.bwd_tape_bytes);

    // Non-V1 C_z=256 route activates T1_TCLL (bit 1).
    AfmPfConfig c256 = mk_pf(120, AFM_PF_MODEL_ESMFOLD2);
    c256.num_blocks = 4; c256.L = 128; c256.C_z = 256; c256.C_z_mid = 256;
    c256.H_tri = 0; c256.D_tri = 0; c256.C_s = 0; c256.H_s = 0; c256.D_s = 0;
    c256.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    afm_pf_set_vram_budget_bytes(&c256, 2ULL << 30);
    AfmPfSizes sz256{};
    assert(afm_pf_query_sizes(&c256, &sz256) == AFM_PF_OK);
    assert((sz256.reserved[0] & 2ULL) != 0ULL);
  }

  // 3) W5-BOLTZGEN-OPS + AtomWindow V2 nocuda entrypoints.
  {
    AfmPfBoltzGenMiniTriMulConfig mt{};
    mt.struct_bytes = sizeof(mt); mt.arch_id = 120; mt.B = 1; mt.L = 16; mt.C_z = 64; mt.C_mid = 32;
    mt.eps_in = 1e-5f; mt.eps_out = 1e-5f; mt.eps_post = 1e-5f;
    AfmPfBoltzGenSizes bsz{};
    assert(afm_pf_boltzgen_mini_trimul_query_sizes(&mt, &bsz) == AFM_PF_OK);
    assert(bsz.scratch_bytes > 0);
    AfmPfBoltzGenMiniTriMulArgs ma{}; ma.struct_bytes = sizeof(ma); ma.cfg = mt;
    uint8_t dummy = 0;
    ma.z_in = &dummy; ma.z_out = &dummy; ma.scratch = &dummy; ma.cublas_ws = &dummy;
    ma.scratch_bytes = bsz.scratch_bytes; ma.cublas_ws_bytes = bsz.cublas_ws_bytes;
    assert(afm_pf_boltzgen_mini_trimul_fwd(&ma, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);

    AfmPfBoltzGenMiniformerConfig mf{};
    mf.struct_bytes = sizeof(mf); mf.arch_id = 120; mf.num_blocks = 2; mf.B = 1; mf.L = 16;
    mf.C_z = 64; mf.C_mid = 32; mf.C_s = 64; mf.H_s = 4; mf.D_s = 16;
    mf.H_z_trans = 128; mf.H_s_trans = 128; mf.has_single = 1; mf.is_swiglu = 1; mf.eps = 1e-5f;
    assert(afm_pf_boltzgen_miniformer_query_sizes(&mf, &bsz) == AFM_PF_OK);
    assert(bsz.scratch_bytes > 0);
    AfmPfBoltzGenMiniformerArgs mfa{}; mfa.struct_bytes = sizeof(mfa); mfa.cfg = mf;
    AfmPfBoltzGenMiniformerLayerRaw dummy_layers[2]{};
    mfa.layers = dummy_layers; mfa.s_in = &dummy; mfa.s_out = &dummy; mfa.z_in = &dummy; mfa.z_out = &dummy;
    mfa.scratch = &dummy; mfa.cublas_ws = &dummy;
    mfa.scratch_bytes = bsz.scratch_bytes; mfa.cublas_ws_bytes = bsz.cublas_ws_bytes;
    assert(afm_pf_boltzgen_miniformer_fwd(&mfa, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);

    AfmPfBoltzGenCondTransConfig ct{};
    ct.struct_bytes = sizeof(ct); ct.arch_id = 120; ct.num_tokens = 32;
    ct.C_a = 64; ct.C_cond = 64; ct.H = 128; ct.eps_a = 1e-5f; ct.eps_s = 1e-5f; ct.eps_post = 1e-5f;
    assert(afm_pf_boltzgen_cond_trans_query_sizes(&ct, &bsz) == AFM_PF_OK);
    assert(bsz.scratch_bytes > 0);
    AfmPfBoltzGenCondTransArgs cta{}; cta.struct_bytes = sizeof(cta); cta.cfg = ct;
    cta.a_in = &dummy; cta.s_cond = &dummy; cta.a_out = &dummy;
    cta.scratch = &dummy; cta.cublas_ws = &dummy;
    cta.scratch_bytes = bsz.scratch_bytes; cta.cublas_ws_bytes = bsz.cublas_ws_bytes;
    assert(afm_pf_boltzgen_cond_trans_fwd(&cta, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);

    AfmPfAtomWindowAttnArgs awa{}; awa.struct_bytes = sizeof(awa);
    assert(afm_pf_atom_window_attn_fwd(&awa, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  }

  // 4) W5-ESMC: T1_RESIDENT, MXFP8_BLK32, and ESM2-3B flags.
  {
    AfmEsmcConfig ec{};
    ec.struct_bytes = sizeof(ec);
    ec.arch_id = 120;
    ec.n_layers = 4;
    ec.d_model = 256;
    ec.n_heads = 4;
    ec.head_dim = AFM_ESMC_HEAD_DIM;
    ec.ff_hidden = 1024;
    ec.batch_size = 2;
    ec.seq_len = 64;
    ec.fp8_weight_mode = AFM_ESMC_FP8_MXFP8_BLK32;
    ec.save_for_bwd = 1;
    ec.residue_scaling_factor_f32 = 1.0f;
    ec.rope_base_f32 = 10000.0f;
    ec.ln_eps_f32 = 1e-5f;
    ec.op_flags = AFM_ESMC_FLAG_TAPE_RESIDENT | AFM_ESMC_FLAG_ACT_GELU |
                  AFM_ESMC_FLAG_LN_BIAS | AFM_ESMC_FLAG_FP8_BF16_ENDPOINTS;
    AfmEsmcSizes esz{};
    assert(afm_esmc_query_sizes(&ec, &esz) == AFM_ESMC_OK);
    assert(esz.reserved[0] == AFM_ESMC_TAPE_T1_RESIDENT);
    assert(esz.bwd_tape_bytes > 0 && esz.slab_bytes > 0);

    // TAPE_AUTO with tight budget selects T0_COMPACT; generous budget selects T1_RESIDENT.
    ec.op_flags = AFM_ESMC_FLAG_TAPE_AUTO;
    afm_esmc_set_vram_budget_bytes(&ec, 1024ULL);
    assert(afm_esmc_query_sizes(&ec, &esz) == AFM_ESMC_OK);
    assert(esz.reserved[0] == AFM_ESMC_TAPE_T0_COMPACT);

    afm_esmc_set_vram_budget_bytes(&ec, 1ULL << 30);
    assert(afm_esmc_query_sizes(&ec, &esz) == AFM_ESMC_OK);
    assert(esz.reserved[0] == AFM_ESMC_TAPE_T1_RESIDENT);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "nocuda_driver"
    cmd = [
        "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
        "-DTC2_HAS_CUDA=0",
        f"-I{ABI_DIR}", f"-I{CORE_DIR}",
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        str(ENGINE_DIR / "esmc_engine.cpp"),
        str(driver),
        "-o", str(exe),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Compile failed:\n{proc.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Run failed (rc={run.returncode}):\n{run.stderr}"


def test_w5_cuda_mock_dispatch_all_pillars(tmp_path: Path):
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_cuda_stubs(stub_dir)

    harness = tmp_path / "w5_harness.cpp"
    harness.write_text(
        r"""
#include <cassert>
#include <cstdint>
#include <vector>

#include "abi/afm_pairformer_v2_api.h"
#include "abi/tc2_arch_ops.h"
#include "engine/pairformer_engine.hpp"
#include "kernels/common/atom_window_attn.cuh"
#include "kernels/common/boltzgen_ops.cuh"
#include "kernels/common/diffusion_200step.cuh"
#include "kernels/common/extra_msa_populated.cuh"
#include "kernels/common/msa_opm_mxfp8.hpp"
#include "kernels/common/msa_pwa.cuh"
#include "kernels/common/pair_swiglu.cuh"
#include "kernels/common/pairformer_bwd.cuh"
#include "kernels/common/single_apb.cuh"
#include "kernels/common/trimul_c256.cuh"
#include "kernels/sm120a/pairformer_megafuse_sm120a.cuh"
#include "kernels/sm120a/pairformer_mxfp8_sm120a.cuh"

static int g_diff_precomp_e4m3 = 0;
static int g_diff_ms_v2 = 0;
static int g_diff_ms_v2_has_qb = 0;
static int g_diff_ms_v2_is_e4m3 = 0;
static const void* g_diff_ms_v2_bias_ptrs[4] = {};
static const float* g_diff_ms_v2_scale_ptrs[4] = {};
static int g_diff_ms_v2_idx = 0;
static int g_diff_cond_win = 0;
static int g_diff_cond_2site = 0;
static uint64_t g_diff_cond_2site_M = 0;
static int g_diff_norm_mod_v2 = 0;
static uint64_t g_diff_norm_mod_v2_cond_L = 0;
static int g_diff_outproj_v2 = 0;
static uint64_t g_diff_outproj_v2_cond_L = 0;
static int g_diff_adaln_swiglu_fused = 0;
static int g_diff_adaln_swiglu_v2 = 0;
static uint64_t g_diff_adaln_swiglu_v2_cond_L = 0;
static int g_mxfp8_diff_ffw = 0;
static int g_seam1 = 0;
static int g_pair_trans_wide = 0;
static int g_mxfp8_opm = 0;
static const uint8_t* g_mxfp8_opm_pair_mask = nullptr;
static int g_tm_save_tcll = 0;
static int g_tm_bwd_saved_tcll = 0;
static int g_tm_comp_hbm = 0;
static int g_atom_win_v2 = 0;

extern "C" {
cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int* v, int attr, int) {
  *v = (attr == cudaDevAttrComputeCapabilityMajor) ? 12 : 0;
  return cudaSuccess;
}
cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void*, const void*, size_t, int, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, int, cudaStream_t) { return cudaSuccess; }
cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<cublasHandle_t>(0x1); return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
cublasStatus_t cublasGemmEx(
    cublasHandle_t, int, int, int, int, int, const void*,
    const void*, int, int, const void*, int, int, const void*,
    void*, int, int, int, int) { return CUBLAS_STATUS_SUCCESS; }
Tc2Status tc2_trunk_get_arch_ops(uint32_t, const Tc2ArchOps** out) {
  static Tc2ArchOps ops{};
  *out = &ops;
  return TC2_OK;
}
}

namespace tc2::trunk {
int32_t launch_mxfp8_fused_opm(int32_t, const MxFp8FusedOpmParams& p, int32_t, void*) noexcept {
  ++g_mxfp8_opm;
  g_mxfp8_opm_pair_mask = p.pair_mask_2d;
  return AFM_PF_OK;
}
}

namespace ariax_formers::pf {
int32_t pf_write_slab_header_async(void*, const void*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_pack_launch(uint32_t, uint32_t, uint8_t, uint8_t, const AfmPfTriMulRaw&, uint8_t*, const PfTriMulOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_pack_launch(uint32_t, uint32_t, uint32_t, uint8_t, const AfmPfTriAttnRaw&, uint8_t*, const PfTriAttnOffsets&, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_pack_v1_pair_c128_launch(uint32_t, uint8_t, const AfmPfTriMulRaw&, const AfmPfTriMulRaw&, const AfmPfTriAttnRaw&, const AfmPfTriAttnRaw&, uint8_t*, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_fwd_launch(const PfTriMulParams& p, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  if (p.comp_hbm_storage) ++g_tm_comp_hbm;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_save_tcll_launch(const PfTriMulParams&, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_tm_save_tcll;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_ctr_only_launch(const PfTriMulParams& p, const void*, void*, uint32_t* out_np, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  if (p.comp_hbm_storage) ++g_tm_comp_hbm;
  if (out_np) *out_np = p.L;
  return AFM_PF_OK;
}
int32_t pf_trimul_fwd_from_ab_launch(const PfTriMulParams& p, const void*, const void*, const void*, uint32_t, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  if (p.comp_hbm_storage) ++g_tm_comp_hbm;
  return AFM_PF_OK;
}
int32_t pf_triattn_fwd_launch(const PfTriAttnParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_fwd_launch(const PfTransParams&, const void*, const void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trans_bwd_launch(const PfTransParams&, const void*, const float*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_fwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, void*, const uint8_t*, const uint8_t*, float*, void*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_opm_fwd_launch(const PfOpmParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const uint8_t*, const float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fwd_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_msa_pwa_fused_v2_launch(const PfMsaPwaParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_launch(const PfTriMulParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_trimul_bwd_with_saved_tcll_launch(const PfTriMulParams&, const void*, const void* saved_t_cll, const void*, void*, const uint8_t*, const uint8_t*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  assert(saved_t_cll != nullptr);
  ++g_tm_bwd_saved_tcll;
  return AFM_PF_OK;
}
int32_t pf_trans_swiglu_bwd_launch(const PfTransParams&, const void*, const void*, const float*, const void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_triattn_bwd_zero_atomic_launch(const PfTriAttnParams&, const void*, const void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_single_apb_bwd_launch(const PfSingleApbParams&, const void*, const void*, const void*, const void*, const void*, void*, void*, void*, void*, const uint8_t*, const uint8_t*, const void*, const void*, const float*, uint8_t, uint8_t, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_norm_rows_launch(const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t, const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_adaln_launch(const void*, const void*, void*, void*, const float*, const void*, const float*, const void*, uint64_t, uint32_t, float, void*, void*, cublasHandle_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_gated_residual_launch(const void*, const void*, const float*, const void*, const float*, void*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_e4m3_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, uint8_t*, float*, void*, cudaStream_t) noexcept {
  ++g_diff_precomp_e4m3;
  return AFM_PF_OK;
}
int32_t pf_diff_transpose_llh_to_hll_launch(const void*, void*, uint64_t, uint64_t, uint64_t, uint32_t, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_bf16_bias_to_e4m3_launch(const void*, uint8_t*, float*, uint32_t, uint64_t, cudaStream_t) noexcept {
  ++g_diff_precomp_e4m3;
  return AFM_PF_OK;
}
int32_t pf_diff_multisample_apb_attn_launch(const PfDiffAttnParams&, const void*, const void*, const void*, const void*, const void*, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_multisample_apb_attn_v2_launch(const PfDiffAttnV2Params& p, const void*, const void*, const void*, const void*, const float* q_b, const void* pair_bias_in, const float* bias_scales, const uint8_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {
  ++g_diff_ms_v2;
  if (q_b != nullptr) ++g_diff_ms_v2_has_qb;
  if (p.bias_is_e4m3) ++g_diff_ms_v2_is_e4m3;
  if (g_diff_ms_v2_idx < 4) {
    g_diff_ms_v2_bias_ptrs[g_diff_ms_v2_idx] = pair_bias_in;
    g_diff_ms_v2_scale_ptrs[g_diff_ms_v2_idx] = bias_scales;
    ++g_diff_ms_v2_idx;
  }
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_window_launch(const PfDiffCondWindowParams&, const void*, const float*, const float*, const void*, const void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_win;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_launch(uint64_t, uint32_t, float, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_win;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_2site_launch(
    uint64_t M, uint32_t, float, float, const void*,
    const float*, const void*, const void*, const void*,
    const float*, const void*, const void*, const void*,
    void*, void*, void*, void*, void*, void*, void*,
    void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_2site;
  g_diff_cond_2site_M = M;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_v2_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, float, uint64_t cond_L, cudaStream_t) noexcept {
  ++g_diff_norm_mod_v2;
  g_diff_norm_mod_v2_cond_L = cond_L;
  return AFM_PF_OK;
}
int32_t pf_diff_outproj_gated_res_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  return AFM_PF_OK;
}
int32_t pf_diff_outproj_gated_res_v2_launch(uint64_t, uint32_t, uint32_t, uint8_t, const void*, const void*, const void*, const void*, const float*, void*, void*, void*, uint64_t, int, uint64_t cond_L, cudaStream_t) noexcept {
  ++g_diff_outproj_v2;
  g_diff_outproj_v2_cond_L = cond_L;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_fused_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, const void*, const void*, const void*, const float*, void*, void*, cudaStream_t) noexcept {
  ++g_diff_adaln_swiglu_fused;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_cublas_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_adaln_swiglu_fused;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_swiglu_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t cond_L, cudaStream_t) noexcept {
  ++g_diff_adaln_swiglu_v2;
  g_diff_adaln_swiglu_v2_cond_L = cond_L;
  return AFM_PF_OK;
}
int32_t pf_atom_window_attn_fwd_v2_launch(const PfAtomWindowAttnParams&, uint8_t, uint8_t, const void*, const void*, const void*, const int32_t*, const int32_t*, const uint8_t*, void*, void*, float*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_atom_win_v2;
  return AFM_PF_OK;
}
int32_t pf_boltzgen_mini_trimul_fwd_launch(const PfBoltzGenMiniTriMulParams&, const void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_miniformer_stack_fwd_launch(const PfBoltzGenMiniformerLayerParams*, uint32_t, const void*, const void*, void*, void*, const uint8_t*, const uint8_t*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_cond_trans_fwd_launch(const PfBoltzGenCondTransParams&, const void*, const void*, const void*, void*, void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept { return AFM_PF_OK; }
"""
        + ENGINE_FP32_LAUNCHER_STUBS_BODY
        + r"""
void pf_diff_set_cublaslt_tile(int) noexcept { }
int32_t pf_diff_gemm_nt_bf16_lt(cublasHandle_t, int, cudaStream_t, void*, uint64_t, int, int, int, const void*, int, const void*, int, void*, int, float, float) noexcept { return AFM_PF_OK; }
int32_t pf_kabsch_align_fwd_launch(const float*, const float*, const float*, float*, uint32_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_edm_step_update_launch(const PfDiffEdmStepParams&, const float*, const float*, float*, float*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_step_idx_advance_launch(uint32_t*, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_add_q_bias_inplace_launch(void*, const float*, uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_unpack_llbh_to_bhll_launch(const void*, void*, uint32_t, uint32_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_fold_extra_and_mask_bf16_launch(void*, uint32_t, uint32_t, uint32_t, const void*, uint8_t, const uint8_t*, const uint8_t*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_precompute_all_biases_launch(const PfDiffPrecomputeBiasParams&, const void*, const PfDiffBiasBlockWeights*, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_diff_adaln_cond_direct_asym_launch(uint64_t, uint32_t, uint32_t, float, uint8_t, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_win;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_cond_direct_2site_asym_launch(uint64_t M, uint32_t, uint32_t, float, float, uint8_t, const void*, const float*, const void*, const void*, const void*, const float*, const void*, const void*, const void*, void*, void*, void*, void*, void*, void*, void*, void*, uint64_t, int, cudaStream_t) noexcept {
  ++g_diff_cond_2site;
  g_diff_cond_2site_M = M;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_norm_modulate_v3_launch(const void*, const void*, const float*, const void*, uint64_t, void*, uint64_t, uint32_t, uint8_t, float, uint64_t cond_L, cudaStream_t) noexcept {
  ++g_diff_norm_mod_v2;
  g_diff_norm_mod_v2_cond_L = cond_L;
  return AFM_PF_OK;
}
int32_t pf_diff_adaln_double_gate_cublas_v2_launch(const PfDiffAdalnSwigluParams&, const void*, const void*, const float*, const void*, uint64_t, const void*, const void*, const void*, const float*, const float*, const float*, uint8_t, void*, void*, void*, void*, uint64_t, void*, uint64_t, int, uint64_t, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_boltzgen_qk_norm_packed_qkvg_launch(const PfBoltzGenQkNormParams&, void*, cudaStream_t) noexcept { return AFM_PF_OK; }
namespace megafuse {
int32_t launch_seam1_tm_out_k3_to_tm_in_k1(int32_t, const Seam1LaunchParams&, int32_t, void*) noexcept {
  ++g_seam1;
  return AFM_PF_OK;
}
int32_t launch_seam25_swiglu_dual_emit(int32_t, const Seam25LaunchParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_pair_trans_wide_sm120a(int32_t, const PairTransWideParams&, int32_t, void*) noexcept {
  ++g_pair_trans_wide;
  return AFM_PF_OK;
}
}
namespace mxfp8 {
int32_t launch_pack_bf16_to_mxfp8_hbm(int32_t, const void*, uint8_t*, uint8_t*, uint64_t, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_pair_swiglu(int32_t, int32_t, const MxFp8PairSwiGluParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_diff_ffw_swiglu(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, int32_t, void*) noexcept {
  ++g_mxfp8_diff_ffw;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_diff_ffw_swiglu_ws(int32_t, int32_t, const MxFp8DiffFfwSwiGluParams&, uint64_t, void*, uint64_t, int32_t, void*) noexcept {
  ++g_mxfp8_diff_ffw;
  return AFM_PF_OK;
}
int32_t launch_mxfp8_trimul_k1_producer(int32_t, int32_t, int32_t, const MxFp8TriMulK1Params&, int32_t, void*) noexcept { return AFM_PF_OK; }
int32_t launch_mxfp8_trimul_contraction(int32_t, int32_t, const MxFp8TriMulCtrParams&, int32_t, void*) noexcept { return AFM_PF_OK; }
}
}  // namespace ariax_formers::pf

static void* fp(uintptr_t p) { return reinterpret_cast<void*>(p << 32); }

static AfmPfConfig mk_cfg(uint32_t kind) {
  AfmPfConfig c{};
  c.struct_bytes = sizeof(c);
  c.arch_id = 120;
  c.model_kind = kind;
  c.num_blocks = 1;
  c.L = 64;
  c.B_samples = 1;
  c.C_z = 256;
  c.C_z_mid = 256;
  c.H_tri = 0;
  c.D_tri = 0;
  c.trans_factor = 4;
  c.ln_eps_f32 = 1e-5f;
  c.norm_pair = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_single = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  c.norm_msa = {AFM_PF_NORM_LN, 1, 0, 0, 1e-5f};
  return c;
}

int main() {
  // 1) Diffusion with has_q_bias=1 + COMP_HBM_STORAGE + C_s=768 + D=48 + DIFF_WINDOWED_COND!
  {
    AfmPfConfig c = mk_cfg(AFM_PF_MODEL_DIFFUSION);
    c.B_samples = 5; c.L = 64;
    c.C_z = 128; c.C_z_mid = 0; c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                 AFM_PF_OP_SINGLE_Q_BIAS | AFM_PF_OP_COMP_HBM_STORAGE | AFM_PF_OP_DIFF_WINDOWED_COND;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfDiffFwdArgs da{};
    da.struct_bytes = sizeof(da); da.cfg = c;
    da.a_in = fp(1); da.s_cond = fp(2); da.z_in = fp(3); da.a_out = fp(4);
    da.slab = fp(0x10); da.slab_bytes = sz.slab_bytes;
    da.scratch = fp(0x100); da.scratch_bytes = sz.fwd_scratch_bytes;
    da.cublas_ws = fp(0x400); da.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_diff_precomp_e4m3 == 1);
    assert(g_diff_ms_v2 == 1 && g_diff_ms_v2_has_qb == 1 && g_diff_ms_v2_is_e4m3 == 1);
    assert(g_diff_cond_win == 2 && g_diff_adaln_swiglu_fused == 1 && g_mxfp8_diff_ffw == 0);

    // With FAST_MXFP8 (L=64 -> routed to launch_mxfp8_diff_ffw_swiglu_ws).
    c.op_flags |= AFM_PF_OP_FAST_MXFP8;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    da.cfg = c; da.slab_bytes = sz.slab_bytes; da.scratch_bytes = sz.fwd_scratch_bytes;
    assert(afm_pf_diff_transformer_fwd(&da, nullptr) == AFM_PF_OK);
    assert(g_mxfp8_diff_ffw == 1);

    // P1-05: SINGLE_TRANS_FP32 is cleanly rejected with AFM_PF_ERR_UNSUPPORTED until generic FP32 exists.
    c.op_flags |= AFM_PF_OP_SINGLE_TRANS_FP32;
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_ERR_UNSUPPORTED);
  }

  // 2) C_z=256 BF16 Seam 1 (with P1-08 >= 7*z scratch) + COMP_HBM_STORAGE.
  {
    AfmPfConfig c = mk_cfg(AFM_PF_MODEL_ESMFOLD2);
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_COMP_HBM_STORAGE;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    const uint64_t seam1_min_ws = static_cast<uint64_t>(c.L) * c.L * c.C_z * 2ULL * 10ULL;
    fa.scratch = fp(0x100); fa.scratch_bytes = std::max(sz.fwd_scratch_bytes, seam1_min_ws);
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_seam1 == 1 && g_tm_comp_hbm >= 1 && g_pair_trans_wide == 0);
  }

  // 3) C_z=512 routes through launch_pair_trans_wide_sm120a.
  {
    AfmPfConfig c = mk_cfg(AFM_PF_MODEL_ESMFOLD2);
    c.C_z = 512; c.C_z_mid = 512;
    c.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c; fa.z_in = fp(1); fa.z_out = fp(2);
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_pair_trans_wide == 1);
  }

  // 4) MSA OPM under FAST_MXFP8 dispatches tc2::trunk::launch_mxfp8_fused_opm.
  {
    AfmPfConfig c = mk_cfg(AFM_PF_MODEL_MSA_PAIRFORMER);
    c.C_z = 128; c.C_z_mid = 0; c.N_msa = 32; c.C_m = 64; c.H_m = 8; c.D_m = 8;
    c.op_flags = AFM_PF_OP_SKIP_TRIMUL | AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_FAST_MXFP8;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfMsaModuleFwdArgs ma{};
    ma.struct_bytes = sizeof(ma); ma.cfg = c;
    ma.m_in = fp(1); ma.z_in = fp(2); ma.z_out = fp(3); ma.m_out = fp(4);
    ma.slab = fp(0x10); ma.slab_bytes = sz.slab_bytes;
    ma.scratch = fp(0x100); ma.scratch_bytes = sz.fwd_scratch_bytes;
    ma.cublas_ws = fp(0x400); ma.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    ma.pair_mask_2d_u8 = static_cast<const uint8_t*>(fp(0x9));
    assert(afm_pf_msa_module_fwd(&ma, nullptr) == AFM_PF_OK);
    assert(g_mxfp8_opm == 1);
    assert(g_mxfp8_opm_pair_mask == ma.pair_mask_2d_u8);
  }

  // 4b) W7 post-merge: DIFF_SCOND_BROADCAST_B + DIFF_PRECOMP_E4M3_BIAS (per-block stride H_s*L*L bytes).
  {
    g_diff_ms_v2 = 0; g_diff_ms_v2_is_e4m3 = 0; g_diff_ms_v2_idx = 0;
    g_diff_cond_2site = 0; g_diff_norm_mod_v2 = 0; g_diff_outproj_v2 = 0;
    g_diff_adaln_swiglu_v2 = 0; g_diff_cond_win = 0;
    AfmPfConfig c = mk_cfg(AFM_PF_MODEL_DIFFUSION);
    c.num_blocks = 2; c.B_samples = 5; c.L = 64;
    c.C_z = 0; c.C_z_mid = 0; c.C_s = 768; c.H_s = 16; c.D_s = 48; c.trans_factor = 2;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_SINGLE_ADALN |
                 AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | AFM_PF_OP_SINGLE_PER_BLOCK_BIAS |
                 AFM_PF_OP_DIFF_SCOND_BROADCAST_B | AFM_PF_OP_DIFF_PRECOMP_E4M3_BIAS;
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    AfmPfDiffFwdArgsV2 dv2{};
    dv2.base.struct_bytes = sizeof(AfmPfDiffFwdArgsV2);
    dv2.base.cfg = c;
    dv2.base.a_in = fp(1); dv2.base.a_out = fp(2); dv2.base.s_cond = fp(3);
    dv2.base.z_in = nullptr;
    dv2.base.pair_bias_in = fp(4);
    dv2.pair_bias_scales_in = static_cast<const float*>(fp(5));
    dv2.base.slab = fp(0x10); dv2.base.slab_bytes = sz.slab_bytes;
    dv2.base.scratch = fp(0x100); dv2.base.scratch_bytes = sz.fwd_scratch_bytes;
    dv2.base.cublas_ws = fp(0x400); dv2.base.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_diff_transformer_fwd(reinterpret_cast<const AfmPfDiffFwdArgs*>(&dv2), nullptr) == AFM_PF_OK);
    assert(g_diff_cond_win == 0);
    assert(g_diff_cond_2site == 2 && g_diff_cond_2site_M == 64ULL);
    assert(g_diff_norm_mod_v2 == 2 && g_diff_norm_mod_v2_cond_L == 64ULL);
    assert(g_diff_outproj_v2 == 2 && g_diff_outproj_v2_cond_L == 64ULL);
    assert(g_diff_adaln_swiglu_v2 == 2 && g_diff_adaln_swiglu_v2_cond_L == 64ULL);
    assert(g_diff_ms_v2 == 2 && g_diff_ms_v2_is_e4m3 == 2);
    const auto* bp0 = static_cast<const uint8_t*>(g_diff_ms_v2_bias_ptrs[0]);
    const auto* bp1 = static_cast<const uint8_t*>(g_diff_ms_v2_bias_ptrs[1]);
    assert(static_cast<uint64_t>(bp1 - bp0) == 16ULL * 64ULL * 64ULL);
    assert(g_diff_ms_v2_scale_ptrs[1] - g_diff_ms_v2_scale_ptrs[0] == 16);
  }

  // 5) W5-BWD-OPT: real vram_budget_bytes triggers T1_TCLL save in fwd & saved-tcll bwd.
  {
    AfmPfConfig c = mk_cfg(AFM_PF_MODEL_AF3);
    c.C_z = 128; c.C_z_mid = 128; c.C_s = 384; c.H_tri = 4; c.D_tri = 32; c.H_s = 16; c.D_s = 24;
    c.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB | AFM_PF_OP_MASK_PRESERVE_INVALID_RESIDUAL;
    afm_pf_set_vram_budget_bytes(&c, 2ULL << 30);
    AfmPfSizes sz{};
    assert(afm_pf_query_sizes(&c, &sz) == AFM_PF_OK);
    assert((sz.reserved[0] & 2ULL) != 0ULL);
    AfmPfPairformerFwdArgs fa{};
    fa.struct_bytes = sizeof(fa); fa.cfg = c;
    fa.s_in = fp(1); fa.s_out = fp(2); fa.z_in = fp(3); fa.z_out = fp(4);
    fa.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    fa.slab = fp(0x10); fa.slab_bytes = sz.slab_bytes;
    fa.scratch = fp(0x100); fa.scratch_bytes = sz.fwd_scratch_bytes;
    fa.cublas_ws = fp(0x400); fa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    fa.tape_out = fp(0x500); fa.tape_bytes = sz.bwd_tape_bytes; fa.save_for_bwd = 1;
    assert(afm_pf_pairformer_fwd(&fa, nullptr) == AFM_PF_OK);
    assert(g_tm_save_tcll == 2);

    AfmPfPairformerBwdArgs ba{};
    ba.struct_bytes = sizeof(ba); ba.cfg = c;
    ba.ds_out = fp(5); ba.dz_out = fp(6); ba.ds_in = fp(7); ba.dz_in = fp(8);
    ba.seq_mask_u8 = static_cast<const uint8_t*>(fp(9));
    ba.slab = fp(0x10); ba.slab_bytes = sz.slab_bytes;
    ba.tape_in = fp(0x500); ba.tape_bytes = sz.bwd_tape_bytes;
    ba.scratch = fp(0x100); ba.scratch_bytes = sz.bwd_scratch_bytes;
    ba.cublas_ws = fp(0x400); ba.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_pairformer_bwd(&ba, nullptr) == AFM_PF_OK);
    assert(g_tm_bwd_saved_tcll == 2);
  }

  // 6) AtomWindowAttention routes through pf_atom_window_attn_fwd_v2_launch.
  {
    AfmPfAtomWindowAttnArgs awa{};
    awa.struct_bytes = sizeof(awa);
    awa.arch_id = 120; awa.B = 1; awa.N_atoms = 64; awa.W = 2;
    awa.H = 4; awa.D = 32; awa.C_atom = 128; awa.C_atompair = 16;
    awa.op_flags = AFM_PF_OP_COMP_HBM_STORAGE;
    awa.a_in = fp(1); awa.z_atom_in = fp(2); awa.a_out = fp(3);
    awa.scratch = fp(0x100); awa.scratch_bytes = 64ULL << 20;
    awa.cublas_ws = fp(0x400); awa.cublas_ws_bytes = AFM_PF_CUBLAS_WS_BYTES;
    assert(afm_pf_atom_window_attn_fwd(&awa, nullptr) == AFM_PF_OK);
    assert(g_atom_win_v2 == 1);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    bin_path = tmp_path / "w5_harness"
    cmd = [
        "c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
        "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
        f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{stub_dir}",
        str(CORE_DIR / "core" / "afm_pairformer_api.cpp"),
        str(ENGINE_DIR / "pairformer_engine.cpp"),
        str(harness),
        "-o", str(bin_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Harness compile failed:\n{proc.stderr}"
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"Harness run failed (rc={run.returncode}):\n{run.stderr}"


def test_w5_real_boltzgen_ops_and_convert(monkeypatch: pytest.MonkeyPatch):
    if BOLTZGEN_SRC is None or not BOLTZGEN_SRC.is_dir():
        pytest.skip("Optional BoltzGen checkout not present (set AFM_TEST_BOLTZGEN_SRC)")
    import importlib.util
    import types

    def _has_real_mod(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except ValueError:
            return False

    if not _has_real_mod("einops"):
        ein = types.ModuleType("einops")
        ein_l = types.ModuleType("einops.layers")
        ein_t = types.ModuleType("einops.layers.torch")

        class _Rearrange(nn.Module):
            def __init__(self, pattern: str):
                super().__init__()
                self.pattern = pattern

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.pattern == "b ... h -> b h ...":
                    return x.permute(0, x.ndim - 1, *range(1, x.ndim - 1))
                raise NotImplementedError(self.pattern)

        ein_t.Rearrange = _Rearrange  # type: ignore[attr-defined]
        ein_l.torch = ein_t  # type: ignore[attr-defined]
        ein.layers = ein_l  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "einops", ein)
        monkeypatch.setitem(sys.modules, "einops.layers", ein_l)
        monkeypatch.setitem(sys.modules, "einops.layers.torch", ein_t)
    if not _has_real_mod("scipy"):
        import numpy as np

        sc = types.ModuleType("scipy")
        sc_stats = types.ModuleType("scipy.stats")

        class _TruncNorm:
            @staticmethod
            def ppf(q, a: float, b: float):
                return np.zeros_like(np.asarray(q, dtype=np.float64))

            @staticmethod
            def std(a: float, b: float, loc: float = 0.0, scale: float = 1.0) -> float:
                return 1.0

            @staticmethod
            def rvs(a: float, b: float, loc: float = 0.0, scale: float = 1.0, size: int = 1):
                return np.random.default_rng(0).normal(loc, scale, size=size)

        sc_stats.truncnorm = _TruncNorm()  # type: ignore[attr-defined]
        sc.stats = sc_stats  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "scipy", sc)
        monkeypatch.setitem(sys.modules, "scipy.stats", sc_stats)
    if str(BOLTZGEN_SRC) not in sys.path:
        monkeypatch.syspath_prepend(str(BOLTZGEN_SRC))
    from boltzgen.model.layers.miniformer import MiniformerModule, MiniformerNoSeqModule
    from boltzgen.model.layers.triangular import MiniTriangularUpdate
    from boltzgen.model.modules.transformers import ConditionedTransitionBlock

    torch.manual_seed(11)
    # 1) MiniTriangularUpdate
    tm = MiniTriangularUpdate(dim=16).eval().requires_grad_(False)
    with torch.no_grad():
        for p in tm.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    z = torch.randn(1, 5, 5, 16) * 0.2
    pm = torch.ones(1, 5, 5)
    pm[0, 4, :] = 0.0
    pm[0, :, 4] = 0.0
    ref_tm = tm(z, mask=pm)
    rep_tm = afm_convert_fn(tm, verify=True, cache=TorchWeightSlabCache())
    assert rep_tm.total_converted == 1
    try:
        got_tm = tm(z, mask=pm)
        assert (got_tm - ref_tm).abs().max().item() < 1e-5
    finally:
        assert afm_unconvert_fn(tm) == 1

    # 2) ConditionedTransitionBlock (double-gated real BoltzGen signature)
    ctb = ConditionedTransitionBlock(dim_single=16, dim_single_cond=16, expansion_factor=2).eval().requires_grad_(False)
    with torch.no_grad():
        for p in ctb.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    a = torch.randn(1, 5, 16) * 0.2
    s_cond = torch.randn(1, 5, 16) * 0.2
    ref_ctb = ctb(a, s_cond)
    rep_ctb = afm_convert_fn(ctb, verify=True, cache=TorchWeightSlabCache())
    assert rep_ctb.total_converted == 1
    try:
        got_ctb = ctb(a, s_cond)
        assert (got_ctb - ref_ctb).abs().max().item() < 1e-5
    finally:
        assert afm_unconvert_fn(ctb) == 1

    # 3) MiniformerNoSeqModule
    mfn = MiniformerNoSeqModule(token_z=16, num_blocks=1, dropout=0.0, post_layer_norm=False).eval().requires_grad_(False)
    with torch.no_grad():
        for p in mfn.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    ref_mfn = mfn(z, pm)
    rep_mfn = afm_convert_fn(mfn, verify=True, cache=TorchWeightSlabCache())
    assert rep_mfn.total_converted == 1
    try:
        got_mfn = mfn(z, pm)
        assert (got_mfn - ref_mfn).abs().max().item() < 1e-5
    finally:
        assert afm_unconvert_fn(mfn) == 1

    # 4) MiniformerModule (with sequence track + s_to_z)
    mf = MiniformerModule(
        token_s=16, token_z=16, num_blocks=1, num_heads=4,
        dropout=0.0, use_s_to_z=True, post_layer_norm=False,
    ).eval().requires_grad_(False)
    with torch.no_grad():
        for p in mf.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    s = torch.randn(1, 5, 16) * 0.2
    sm = torch.tensor([[1.0, 1.0, 1.0, 1.0, 0.0]])
    ref_s, ref_z = mf(s, z, sm, pm)
    rep_mf = afm_convert_fn(mf, verify=True, cache=TorchWeightSlabCache())
    assert rep_mf.total_converted == 1
    try:
        got_s, got_z = mf(s, z, sm, pm)
        assert (got_s - ref_s).abs().max().item() < 1e-5
        assert (got_z - ref_z).abs().max().item() < 1e-5
    finally:
        assert afm_unconvert_fn(mf) == 1

    # Sanity check direct ops.boltzgen_cond_trans_fwd schema export & mock preservation.
    assert callable(torch_ops.boltzgen_cond_trans_fwd)
    assert callable(torch_ops.boltzgen_mini_trimul_fwd)
    assert callable(torch_ops.boltzgen_miniformer_fwd)
    assert not bg_plugin.detect_boltzgen_cond_trans_module(nn.Linear(4, 4))


