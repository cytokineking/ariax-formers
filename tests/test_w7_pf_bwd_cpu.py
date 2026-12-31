# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Worker W7-B CPU verification suite for Pairformer backward CUDA kernels & planner.

Covers:
  1. Static hygiene (LicenseRef-AriaxBio-SAL-1.2, zero forbidden tokens, SMEM <= 48 KiB,
     balanced delimiters, sm_120a arch guards, backward-compatible launcher signatures,
     dynamic PairTrans chunk sizing & in-place SwiGLU/ReLU wiring).
  2. 5-arch (80, 86, 89, 90, 120) x 2-compiler (clang++, g++-16) -std=c++20
     -Wall -Wextra -Werror compile checks for pairformer_bwd.cuh, pairformer_bwd_tu.cu,
     and triattn_bwd_det_sm120a.cuh.
  3. Compiled C++20 planner, scratch, register-resident SMEM layout, and sm_120a TMA
     eligibility tests (Boltz-2 64xC128 L=384 < 12 GiB, ESMFold2 48xC256 L=335 < 10 GiB).
  4. Cooperative lockstep ARM64 fiber GPU kernel simulation executing verbatim extracted
     production kernels against PyTorch FP64 autograd:
       - triattn_bwd_dq_db_reg_tc_kernel<D, TRANSPOSED_MASK> (single-strip & multi-strip,
         D in {16, 32}, ending in {0, 1}, odd L, seq_mask + pair_mask_2d, NaN poison,
         bitwise determinism, dx_cos >= 0.999, exact parity vs triattn_bwd_dq_db_tc_kernel)
       - norm_bwd_subwarp_vec_kernel across C in {64, 128, 256, 384, 512}, LN/RMS/Identity,
         BF16/FP32/FP32+BF16/5-way BF16, partial-warp tail rows, residual, accum_dst, alias
       - fused_accum_transpose_ll_01_f32_kernel (4-way and 5-way, odd L)
       - tm_pad_cll_kernel + tm_unpad_cll_kernel + odd-L padded contraction equivalence
       - trans_swiglu_bwd_inplace_kernel, trans_swiglu_act_kernel,
         trans_relu_bwd_inplace_kernel, trans_relu_act_kernel,
         adaln_bwd_pointwise_kernel, add_bf16_inplace_kernel
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import shutil
import subprocess
import textwrap

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = REPO_ROOT / "csrc" / "core"
ABI_DIR = CORE_DIR / "abi"
COMMON_DIR = CORE_DIR / "kernels" / "common"
SM120_DIR = CORE_DIR / "kernels" / "sm120a"

BWD_HDR = COMMON_DIR / "pairformer_bwd.cuh"
BWD_TU = COMMON_DIR / "pairformer_bwd_tu.cu"
DET_HDR = SM120_DIR / "triattn_bwd_det_sm120a.cuh"


from _cuda_mock_helpers import find_cxx_compilers


def _compilers() -> list[str]:
    return find_cxx_compilers()


def _extract_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Could not find anchor {anchor!r}"
    line_start = src.rfind("\n", 0, idx) + 1
    prev_end = line_start - 1
    if prev_end > 0:
        prev_start = src.rfind("\n", 0, prev_end) + 1
        if src[prev_start:prev_end].lstrip().startswith("template <"):
            line_start = prev_start
    brace = src.index("{", idx)
    depth = 0
    for i in range(brace, len(src)):
        ch = src[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[line_start : i + 1]
    raise AssertionError(f"Unclosed block for anchor {anchor!r}")


def _write_cuda_stubs(stub_inc: Path) -> None:
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_runtime.h").write_text(
        textwrap.dedent(
            """\
            #pragma once
            #include <stddef.h>
            #include <stdint.h>
            typedef int cudaError_t;
            typedef void* cudaStream_t;
            typedef int cudaStreamCaptureStatus;
            typedef int cudaMemcpyKind;
            enum {
              cudaSuccess = 0,
              cudaStreamCaptureStatusNone = 0,
              cudaMemcpyHostToDevice = 1,
              cudaMemcpyDeviceToDevice = 3
            };
            inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = 0; return 0; }
            inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
            inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return 0; }
            inline cudaError_t cudaGetLastError() { return 0; }
            """
        ),
        encoding="utf-8",
    )
    (stub_inc / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (stub_inc / "cublas_v2.h").write_text(
        textwrap.dedent(
            """\
            #pragma once
            #include <stddef.h>
            #include "cuda_runtime.h"
            typedef int cublasStatus_t;
            typedef void* cublasHandle_t;
            typedef int cublasOperation_t;
            typedef int cudaDataType_t;
            typedef int cublasComputeType_t;
            typedef int cublasGemmAlgo_t;
            enum {
              CUBLAS_STATUS_SUCCESS = 0,
              CUBLAS_OP_N = 0,
              CUBLAS_OP_T = 1,
              CUDA_R_16BF = 14,
              CUBLAS_COMPUTE_32F = 68,
              CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
            };
            inline cublasStatus_t cublasCreate(cublasHandle_t*) { return 0; }
            inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
            inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
            inline cublasStatus_t cublasGemmEx(
                cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
                const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
            inline cublasStatus_t cublasGemmStridedBatchedEx(
                cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                const void*, const void*, cudaDataType_t, int, long long int,
                const void*, cudaDataType_t, int, long long int,
                const void*, void*, cudaDataType_t, int, long long int,
                int, cublasComputeType_t, cublasGemmAlgo_t) { return 0; }
            """
        ),
        encoding="utf-8",
    )


def _bf16_u16(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16)


def _u16_f32(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.bfloat16).to(torch.float32)


def _ptr(t: torch.Tensor | None):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.to(torch.float64).reshape(-1)
    bf = b.to(torch.float64).reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) == 0.0 else 0.0
    return float((af * bf).sum() / denom)


def _assert_close(name: str, got: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float):
    assert torch.isfinite(got).all(), f"{name} contains non-finite values"
    ref_d = ref.detach().to(torch.float64)
    diff = (got.detach().to(torch.float64) - ref_d).abs()
    tol = atol + rtol * ref_d.abs()
    excess = float((diff - tol).max())
    assert excess <= 0.0, (
        f"{name} mismatch: max_abs={float(diff.max()):.6e}, "
        f"ref_max={float(ref_d.abs().max()):.6e}, excess={excess:.6e}"
    )


# -----------------------------------------------------------------------------
# 1. Static source hygiene, SPDX license, guards, wiring & SMEM checks
# -----------------------------------------------------------------------------
def test_w7_static_hygiene_and_wiring():
    forbidden = (
        "atomicAdd",
        "cudaMalloc",
        "cudaFree",
        "cudaDeviceSynchronize",
        "getenv",
        "tma_reduce_add",
        "red.global",
        "cp.reduce.",
    )
    for path in (BWD_HDR, BWD_TU, DET_HDR):
        txt = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.2" in txt, f"Missing SPDX license in {path}"
        for tok in forbidden:
            assert tok not in txt, f"Forbidden token {tok!r} in {path}"
        code_only = "\n".join(line.split("//", 1)[0] for line in txt.splitlines())
        assert code_only.count("{") == code_only.count("}"), f"Unbalanced braces in {path}"
        assert code_only.count("(") == code_only.count(")"), f"Unbalanced parens in {path}"

    hdr_txt = BWD_HDR.read_text(encoding="utf-8")
    tu_txt = BWD_TU.read_text(encoding="utf-8")
    det_txt = DET_HDR.read_text(encoding="utf-8")

    # Backward-compatible public signatures untouched.
    for sig in (
        "int32_t pf_trimul_bwd_launch(",
        "int32_t pf_trimul_bwd_with_saved_tcll_launch(",
        "int32_t pf_trimul_bwd_from_saved_launch(",
        "int32_t pf_trans_swiglu_bwd_launch(",
        "int32_t pf_triattn_bwd_zero_atomic_launch(",
        "int32_t pf_single_apb_bwd_launch(",
        "pf_bwd_plan_tape_from_cfg(",
    ):
        assert sig in hdr_txt, f"Missing {sig!r} in pairformer_bwd.cuh"
    for sig in (
        "int32_t pf_trimul_bwd_launch(",
        "int32_t pf_trimul_bwd_with_saved_tcll_launch(",
        "int32_t pf_trimul_bwd_from_saved_launch(",
        "int32_t pf_trans_swiglu_bwd_launch(",
        "int32_t pf_triattn_bwd_zero_atomic_launch(",
        "int32_t pf_single_apb_bwd_launch(",
    ):
        assert sig in tu_txt, f"Missing {sig!r} in pairformer_bwd_tu.cu"

    # sm_120a guards & zero -lcuda dependency.
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)" in det_txt
    assert "ta_bwd_det_sm120_is_eligible(" in det_txt
    assert "ta_bwd_det_sm120_launch_tma(" in det_txt
    assert "cudaGetDriverEntryPoint" in det_txt

    # Default tape planner keeps T1_TA_OLSE false while persisting T1_APB_OLSE (Wave 10).
    plan_from_cfg_def = hdr_txt[hdr_txt.index("/*allow_t1_ta_olse=*/") - 40 : hdr_txt.index("/*allow_t1_tm_tcll=*/") + 60]
    assert "/*allow_t1_ta_olse=*/false" in plan_from_cfg_def
    assert "/*allow_t1_apb_olse=*/true" in plan_from_cfg_def

    # Mission 1A/2/3/4/5 wiring inside pairformer_bwd_tu.cu.
    ta_fn = _extract_block(tu_txt, "int32_t pf_triattn_bwd_zero_atomic_launch(")
    for tok in (
        "pf_triattn_reg_dq_plan(",
        "launch_dq_db_reg_tc<32, true>(",
        "launch_dq_db_reg_tc<32, false>(",
        "launch_dq_db_reg_tc<16, true>(",
        "launch_dq_db_reg_tc<16, false>(",
        "fused_accum_transpose_ll_01_f32_kernel<<<",
        "launch_norm_bwd_f32dy_plus_bf16(",
        "launch_norm_bwd_5way_bf16(",
        "four_in_o && qkvg_contig",
    ):
        assert tok in ta_fn, f"Missing {tok!r} in pf_triattn_bwd_zero_atomic_launch"

    tm_fn = _extract_block(tu_txt, "int32_t pf_trimul_bwd_impl(")
    tm_saved = _extract_block(tu_txt, "int32_t pf_trimul_bwd_from_saved_launch(")
    assert tm_fn.count("launch_tri_batched_ctr_padded(") == 4
    assert tm_saved.count("launch_tri_batched_ctr_padded(") == 2

    pt_fn = _extract_block(tu_txt, "int32_t pf_trans_swiglu_bwd_launch(")
    assert "trans_swiglu_bwd_inplace_kernel<<<" in pt_fn
    assert "trans_relu_bwd_inplace_kernel<<<" in pt_fn
    assert "calc_chunk_bytes" in pt_fn
    assert "launch_norm_bwd_bf16dy(" in pt_fn

    # Zero 64-bit div/mod inside vectorized SwiGLU/ReLU kernels.
    for anchor in (
        "__global__ void __launch_bounds__(256) trans_swiglu_bwd_inplace_kernel(",
        "__global__ void __launch_bounds__(256) trans_swiglu_act_kernel(",
        "__global__ void __launch_bounds__(256) trans_relu_bwd_inplace_kernel(",
        "__global__ void __launch_bounds__(256) trans_relu_act_kernel(",
    ):
        body = _extract_block(tu_txt, anchor)
        assert "uint4" in body
        assert "/ H" not in body
        assert "% H" not in body


# -----------------------------------------------------------------------------
# 2. 5-arch x 2-compiler -std=c++20 -Wall -Wextra -Werror compile checks
# -----------------------------------------------------------------------------
def test_w7_five_arch_two_compiler_cpp20_compile(tmp_path: Path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)

    hdr_tu = tmp_path / "check_w7_hdrs.cpp"
    hdr_tu.write_text(
        '#include "pairformer_bwd.cuh"\n'
        '#include "triattn_bwd_det_sm120a.cuh"\n'
        "int check_w7() {\n"
        "  auto rp = ariax_formers::pf::pf_triattn_reg_dq_plan(384u, 32u);\n"
        "  const bool ok = tc2_ta_bwd_det_sm120::ta_bwd_det_sm120_is_eligible(12, 384, 384, 4, 32, false, false);\n"
        "  return static_cast<int>(rp.total_smem_bytes + (ok ? 1u : 0u));\n"
        "}\n",
        encoding="utf-8",
    )

    compilers = _compilers()
    assert compilers

    for cxx in compilers:
        tag = Path(cxx).name
        for aid in (80, 86, 89, 90, 120):
            for mode in ("nocuda", "stubcuda"):
                extra = ["-DTC2_HAS_CUDA=0"] if mode == "nocuda" else ["-DTC2_HAS_CUDA=1", f"-I{stub_inc}"]
                subprocess.run(
                    [
                        cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        f"-DTC2_ARCH_ID={aid}", f"-I{COMMON_DIR}", f"-I{SM120_DIR}", f"-I{ABI_DIR}",
                        f"-I{CORE_DIR}", *extra, "-c", str(hdr_tu),
                        "-o", str(tmp_path / f"hdr_{tag}_{aid}_{mode}.o"),
                    ],
                    check=True,
                )
            subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}", "-DTC2_HAS_CUDA=0",
                    "-x", "c++", f"-I{COMMON_DIR}", f"-I{SM120_DIR}", f"-I{ABI_DIR}", f"-I{CORE_DIR}",
                    "-c", str(BWD_TU), "-o", str(tmp_path / f"tu_{tag}_{aid}.o"),
                ],
                check=True,
            )


# -----------------------------------------------------------------------------
# 3. Host C++20 planner, scratch, reg-dQ SMEM layout & sm_120a TMA eligibility
# -----------------------------------------------------------------------------
def test_w7_planner_budgets_scratch_and_reg_dq_plan(tmp_path: Path):
    driver = tmp_path / "test_w7_planners.cpp"
    driver.write_text(
        textwrap.dedent(
            """\
            #include <cassert>
            #include <cstdint>
            #include <cstdio>
            #include <initializer_list>
            #include "pairformer_bwd.cuh"
            #include "triattn_bwd_det_sm120a.cuh"

            using namespace ariax_formers::pf;
            using namespace tc2_ta_bwd_det_sm120;

            static constexpr uint64_t GiB = 1ULL << 30;
            static bool a256(uint64_t v) { return (v & 255ULL) == 0ULL; }

            int main() {
              // 1) Boltz-2 64xC128 L=384: peak VRAM < 12 GiB under 11 GiB tape budget,
              //    T1A caches apb_bias + tiny s_post_apb while keeping ta_o/apb_o strictly disabled.
              AfmPfConfig bz{};
              bz.struct_bytes = sizeof(bz);
              bz.arch_id = 120u;
              bz.model_kind = AFM_PF_MODEL_BOLTZ2;
              bz.num_blocks = 64u; bz.L = 384u; bz.C_z = 128u; bz.C_z_mid = 128u;
              bz.C_s = 384u; bz.H_tri = 4u; bz.D_tri = 32u; bz.H_s = 16u; bz.D_s = 24u;
              bz.trans_factor = 4u;
              bz.ln_eps_f32 = 1e-5f;
              bz.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;

              PfBwdTapePlan bz0{}, bz4{}, bz11{}, bz12{};
              assert(pf_bwd_plan_tape_from_cfg(bz, 0ULL, true, false, &bz0) == AFM_PF_OK);
              assert(pf_bwd_plan_tape_from_cfg(bz, 4ULL * GiB, true, false, &bz4) == AFM_PF_OK);
              assert(pf_bwd_plan_tape_from_cfg(bz, 11ULL * GiB, true, false, &bz11) == AFM_PF_OK);
              assert(pf_bwd_plan_tape_from_cfg(bz, 12ULL * GiB, true, false, &bz12) == AFM_PF_OK);
              assert(bz0.total_bytes < 3ULL * GiB);
              assert(bz4.total_bytes <= 4ULL * GiB);
              assert(bz11.total_bytes <= 11ULL * GiB);
              assert(bz12.total_bytes <= 12ULL * GiB);
              // Tiny post-APB s + pre-gate SingleAPB O/LSE saved in T1A at 4 GiB; ta_o remains disabled.
              assert(bz4.blocks[0].apb_bias != 0ULL);
              assert(bz4.blocks[0].s_post_apb != 0ULL);
              assert(bz4.blocks[0].ta_o[0] == 0ULL && bz4.blocks[0].apb_o != 0ULL);
              assert(bz4.blocks[0].ta_lse[0] == 0ULL && bz4.blocks[0].apb_lse != 0ULL);
              assert(a256(bz4.blocks[0].s_post_apb));
              // Peak VRAM (tape + max sublayer scratch + dz_tmp + s_buf + 32 MiB cuBLAS ws).
              const uint64_t bz4_peak = pf_bwd_plan_peak_vram_bytes(bz4, bz);
              const uint64_t bz11_peak = pf_bwd_plan_peak_vram_bytes(bz11, bz);
              if (!(bz4_peak > bz4.total_bytes && bz4_peak < 6ULL * GiB)) {
                std::fprintf(stderr, "bz4_total=%llu bz4_peak=%llu\\n",
                             static_cast<unsigned long long>(bz4.total_bytes),
                             static_cast<unsigned long long>(bz4_peak));
              }
              assert(bz4_peak > bz4.total_bytes && bz4_peak < 6ULL * GiB);
              assert(bz11_peak > bz11.total_bytes && bz11_peak < 12ULL * GiB);

              // 2) ESMFold2 48xC256 L=335 (SKIP_TRIATTN): peak VRAM < 10 GiB under 9 GiB tape budget.
              AfmPfConfig esm{};
              esm.struct_bytes = sizeof(esm);
              esm.arch_id = 120u;
              esm.model_kind = AFM_PF_MODEL_ESMFOLD2;
              esm.num_blocks = 48u; esm.L = 335u; esm.C_z = 256u; esm.C_z_mid = 256u;
              esm.trans_factor = 4u;
              esm.ln_eps_f32 = 1e-5f;
              esm.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;

              PfBwdTapePlan esm0{}, esm9{};
              assert(pf_bwd_plan_tape_from_cfg(esm, 0ULL, false, false, &esm0) == AFM_PF_OK);
              assert(pf_bwd_plan_tape_from_cfg(esm, 9ULL * GiB, false, false, &esm9) == AFM_PF_OK);
              assert(esm9.total_bytes <= 9ULL * GiB);
              assert((esm9.tier_mask & PF_BWD_TAPE_T1_TCLL) != 0u);
              assert((esm9.tier_mask & PF_BWD_TAPE_T1_OLSE) == 0u);
              const uint64_t esm9_peak = pf_bwd_plan_peak_vram_bytes(esm9, esm);
              assert(esm9_peak > esm9.total_bytes && esm9_peak < 10ULL * GiB);

              // 3) Register-resident TriAttn dQ+dB SMEM plan across L and D in {16, 32}.
              const uint32_t ls[] = {1u, 17u, 64u, 127u, 128u, 234u, 335u, 384u, 448u, 512u, 768u, 832u, 1024u, 2048u};
              for (uint32_t D : {16u, 32u}) {
                for (uint32_t L : ls) {
                  const PfTaRegDqPlan p = pf_triattn_reg_dq_plan(L, D);
                  assert(p.fits_48k == 1u);
                  assert(p.total_smem_bytes == p.static_smem_bytes + p.dynamic_smem_bytes);
                  assert(p.total_smem_bytes <= 49152u);
                  const uint32_t n_kt = (L + 63u) / 64u;
                  assert(p.n_strips * p.k_strip_kt >= n_kt);
                  assert((p.n_strips - 1u) * p.k_strip_kt < n_kt);
                  if (L <= 384u) assert(p.n_strips == 1u);
                  if (L > 384u && L <= 768u) assert(p.n_strips == 2u);
                  if (p.k_strip_ld >= 32u) assert((p.k_strip_ld & 31u) != 0u);
                }
              }
              assert(pf_triattn_reg_dq_plan(0u, 32u).fits_48k == 0u);
              assert(pf_triattn_reg_dq_plan(128u, 24u).fits_48k == 0u);

              // 4) TriMul from_saved scratch calculator across C_z, C_mid in {64..512}.
              const uint32_t cs[] = {64u, 128u, 192u, 256u, 320u, 384u, 448u, 512u};
              for (uint32_t L : {17u, 128u, 335u, 384u}) {
                for (uint32_t Cz : cs) {
                  for (uint32_t Cm : cs) {
                    const uint64_t fs = pf_trimul_bwd_from_saved_scratch_bytes(L, Cz, Cm);
                    const uint64_t rc = pf_trimul_bwd_scratch_bytes(L, Cz, Cm);
                    assert(fs > 0ULL && a256(fs));
                    assert(rc > 0ULL && a256(rc));
                    if (Cm <= 3u * Cz) assert(fs <= rc);
                  }
                }
              }
              assert(pf_trimul_bwd_from_saved_scratch_bytes(0xFFFFFFFFu, 512u, 512u) == 0ULL);

              // 5) Dynamic PairTrans chunk-size reduction check (in-place ab + caller scratch_bytes).
              auto trans_chunks = [](uint64_t tokens, uint32_t C, uint32_t H, uint64_t avail_ws) -> uint64_t {
                uint64_t per_tok = 2ULL * C * 2ULL + 2ULL * H * 2ULL + H * 2ULL + 8ULL;
                uint64_t t_fit = (avail_ws - 4096ULL) / per_tok;
                if (t_fit >= tokens) return 1ULL;
                t_fit &= ~255ULL;
                return (tokens + t_fit - 1ULL) / t_fit;
              };
              const uint64_t bz_ws = pf_triattn_bwd_scratch_bytes(384u, 128u, 4u, 32u);
              const uint64_t esm_ws = pf_trimul_bwd_scratch_bytes(335u, 256u, 256u);
              assert(trans_chunks(384ULL * 384ULL, 128u, 512u, bz_ws) == 1ULL);
              assert(trans_chunks(335ULL * 335ULL, 256u, 1024u, esm_ws) == 2ULL);

              // 6) sm_120a 1-pass TMA eligibility gate checks.
              assert(ta_bwd_det_sm120_is_eligible(12, 384, 384, 4, 32, false, false));
              assert(ta_bwd_det_sm120_is_eligible(12, 128, 64, 4, 32, false, false));
              assert(!ta_bwd_det_sm120_is_eligible(9, 384, 384, 4, 32, false, false));
              assert(!ta_bwd_det_sm120_is_eligible(12, 335, 335, 4, 32, false, false));  // odd L
              assert(!ta_bwd_det_sm120_is_eligible(12, 384, 384, 8, 32, false, false));  // H != 4
              assert(!ta_bwd_det_sm120_is_eligible(12, 384, 384, 4, 16, false, false));  // D != 32
              assert(!ta_bwd_det_sm120_is_eligible(12, 384, 384, 4, 32, true, false));   // seq_mask
              assert(!ta_bwd_det_sm120_is_eligible(12, 384, 384, 4, 32, false, true));   // pair_mask_2d
              assert(!ta_bwd_det_sm120_is_eligible(12, 128, 129, 4, 32, false, false));  // row_cnt > L

              std::printf("W7_PLAN_OK bz4_peak=%.3fGiB bz11_peak=%.3fGiB esm9_peak=%.3fGiB\\n",
                          static_cast<double>(bz4_peak) / static_cast<double>(GiB),
                          static_cast<double>(bz11_peak) / static_cast<double>(GiB),
                          static_cast<double>(esm9_peak) / static_cast<double>(GiB));
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    bin_path = tmp_path / "test_w7_planners"
    subprocess.run(
        [
            _compilers()[0], "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=0", "-DTC2_ARCH_ID=120",
            f"-I{COMMON_DIR}", f"-I{SM120_DIR}", f"-I{ABI_DIR}",
            str(driver), "-o", str(bin_path),
        ],
        check=True,
    )
    res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    assert "W7_PLAN_OK" in res.stdout


# -----------------------------------------------------------------------------
# 4. Cooperative lockstep ARM64 fiber GPU simulator for W7-B production kernels
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def w7_sim_lib(tmp_path_factory: pytest.TempPathFactory):
    tmp_path = tmp_path_factory.mktemp("w7_pf_bwd_sim")
    tu_src = BWD_TU.read_text(encoding="utf-8")

    extracted = "\n\n".join(
        [
            _extract_block(tu_src, "int ta_swz_d(int r, int c16)"),
            _extract_block(tu_src, "int ta_swz_b32(int r, int c16)"),
            _extract_block(tu_src, "int ta_swz_b64(int r, int c16)"),
            _extract_block(tu_src, "__device__ __forceinline__ bool is_valid_lse("),
            _extract_block(tu_src, "float subwarp_sum(float v)"),
            _extract_block(tu_src, "void __launch_bounds__(256) norm_bwd_subwarp_vec_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) fused_accum_transpose_ll_01_f32_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) tm_pad_cll_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) tm_unpad_cll_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) trans_swiglu_bwd_inplace_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) trans_swiglu_act_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) trans_relu_bwd_inplace_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) trans_relu_act_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) adaln_bwd_pointwise_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) add_bf16_inplace_kernel("),
            _extract_block(tu_src, "void __launch_bounds__(128, 3) triattn_bwd_dq_db_tc_kernel("),
            _extract_block(tu_src, "void __launch_bounds__(128, 2) triattn_bwd_dq_db_reg_tc_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) triattn_bwd_reduce_db_det_kernel("),
        ]
    )
    # Replace extern __shared__ declaration with pointer to simulator dynamic SMEM buffer.
    extracted = extracted.replace(
        "extern __shared__ float s_dbias[];",
        "float* s_dbias = reinterpret_cast<float*>(g_dyn_smem);",
    )

    sim_cpp = tmp_path / "w7_sim.cpp"
    sim_cpp.write_text(
        textwrap.dedent(
            r"""
            #define _XOPEN_SOURCE 700
            #include <ucontext.h>
            #include <algorithm>
            #include <cassert>
            #include <cfloat>
            #include <cmath>
            #include <cstdint>
            #include <cstdlib>
            #include <cstring>
            #include <functional>
            #include <vector>

            using std::exp2f;
            using std::expf;
            using std::fmaf;
            using std::fmaxf;
            using std::isfinite;
            using std::log2f;
            using std::sqrtf;

            #define __global__
            #define __device__
            #define __forceinline__ inline
            #define __restrict__
            #define __shared__ static
            #define __align__(n) __attribute__((aligned(n)))
            #define __launch_bounds__(...)

            struct uint3 { unsigned x, y, z; };
            struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
            struct uint4 { unsigned x, y, z, w; };
            struct float2 { float x, y; };
            struct float4 { float x, y, z, w; };
            static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }
            static inline float2 make_float2(float a, float b) { return {a,b}; }
            static inline float4 make_float4(float a, float b, float c, float d) { return {a,b,c,d}; }

            struct __nv_bfloat16 { uint16_t raw; };
            using bf = __nv_bfloat16;
            static constexpr float kLog2E = 1.4426950408889634f;
            static constexpr uint32_t AFM_PF_NORM_LN = 0u;
            static constexpr uint32_t AFM_PF_NORM_RMS = 1u;
            static constexpr uint32_t AFM_PF_NORM_IDENTITY = 2u;

            alignas(16) static uint8_t g_dyn_smem[65536];

            static inline float __bfloat162float(bf b) {
              uint32_t u = static_cast<uint32_t>(b.raw) << 16;
              float f; std::memcpy(&f, &u, 4); return f;
            }
            static inline bf __float2bfloat16_rn(float f) {
              if (std::isnan(f)) return {0x7fc0u};
              uint32_t u; std::memcpy(&u, &f, 4);
              uint32_t rounding_bias = 0x7fffu + ((u >> 16) & 1u);
              if (std::isfinite(f)) u += rounding_bias;
              return {static_cast<uint16_t>(u >> 16)};
            }
            static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
            static inline float __expf(float x) { return std::exp(x); }
            static inline float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
            static inline float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
            static inline float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
            static inline uint32_t pack_bf16x2(float lo, float hi) {
              return static_cast<uint32_t>(__float2bfloat16_rn(lo).raw) |
                     (static_cast<uint32_t>(__float2bfloat16_rn(hi).raw) << 16);
            }
            static inline float ex2_ftz(float x) {
              float r = std::exp2(x);
              return (std::fabs(r) < FLT_MIN && r != 0.0f) ? 0.0f : r;
            }
            template <typename T> static inline T __ldg(const T* p) { return *p; }

            static constexpr int kMaxThreads = 256;
            static char g_stacks[kMaxThreads][64 * 1024] __attribute__((aligned(16)));
            static uint3 g_tidx[kMaxThreads];
            static uint3 blockIdx{0, 0, 0};
            static dim3 blockDim{1, 1, 1};
            static dim3 gridDim{1, 1, 1};
            static int g_cur_tid = 0;
            static bool g_done[kMaxThreads];
            static bool g_at_bar[kMaxThreads];
            static bool g_at_warp[kMaxThreads];
            static const std::function<void()>* g_active_fn = nullptr;
            #define threadIdx (g_tidx[g_cur_tid])

            #if defined(__aarch64__) && defined(__APPLE__)
            static void* g_sched_sp = nullptr;
            static void* g_fsp[kMaxThreads];
            extern "C" void w7_fiber_swap(void** from_sp, void* to_sp);
            __asm__(
                ".text\n"
                ".p2align 2\n"
                ".globl _w7_fiber_swap\n"
                "_w7_fiber_swap:\n"
                "  sub sp, sp, #176\n"
                "  stp x19, x20, [sp, #0]\n"
                "  stp x21, x22, [sp, #16]\n"
                "  stp x23, x24, [sp, #32]\n"
                "  stp x25, x26, [sp, #48]\n"
                "  stp x27, x28, [sp, #64]\n"
                "  stp x29, x30, [sp, #80]\n"
                "  stp d8,  d9,  [sp, #96]\n"
                "  stp d10, d11, [sp, #112]\n"
                "  stp d12, d13, [sp, #128]\n"
                "  stp d14, d15, [sp, #144]\n"
                "  mov x9, sp\n"
                "  str x9, [x0]\n"
                "  mov sp, x1\n"
                "  ldp x19, x20, [sp, #0]\n"
                "  ldp x21, x22, [sp, #16]\n"
                "  ldp x23, x24, [sp, #32]\n"
                "  ldp x25, x26, [sp, #48]\n"
                "  ldp x27, x28, [sp, #64]\n"
                "  ldp x29, x30, [sp, #80]\n"
                "  ldp d8,  d9,  [sp, #96]\n"
                "  ldp d10, d11, [sp, #112]\n"
                "  ldp d12, d13, [sp, #128]\n"
                "  ldp d14, d15, [sp, #144]\n"
                "  add sp, sp, #176\n"
                "  ret\n"
            );
            static inline void fiber_yield() { w7_fiber_swap(&g_fsp[g_cur_tid], g_sched_sp); }
            #else
            static ucontext_t g_sched_ctx;
            static ucontext_t g_fctx[kMaxThreads];
            static inline void fiber_yield() { swapcontext(&g_fctx[g_cur_tid], &g_sched_ctx); }
            #endif
            static inline void __syncthreads() { g_at_bar[g_cur_tid] = true; fiber_yield(); }

            struct WarpState {
              int count = 0;
              float shfl_f[32];
              float shfl_out[32];
              uint32_t ldsm_addr[32];
              uint32_t ldsm_out[32][4];
              uint32_t mma_a[32][4];
              uint32_t mma_b0[32];
              uint32_t mma_b1[32];
              float mma_d_out[32][4];
              void reset() { count = 0; }
              template <typename Fn>
              void collective(Fn&& on_last) {
                const int base = g_cur_tid & ~31;
                g_at_warp[g_cur_tid] = true;
                if (++count == 32) {
                  on_last();
                  count = 0;
                  for (int i = 0; i < 32; ++i) g_at_warp[base + i] = false;
                }
                fiber_yield();
              }
            };
            static WarpState g_warps[8];
            static inline int cur_wid() { return g_cur_tid >> 5; }
            static inline int cur_lane() { return g_cur_tid & 31; }

            static inline float __shfl_xor_sync(unsigned, float v, int mask) {
              WarpState& w = g_warps[cur_wid()];
              int l = cur_lane();
              w.shfl_f[l] = v;
              w.collective([&]() { for (int i = 0; i < 32; ++i) w.shfl_out[i] = w.shfl_f[i ^ mask]; });
              return w.shfl_out[l];
            }

            static char g_smem_anchor[16];
            static inline uint32_t smem_u32(const void* p) {
              intptr_t diff = reinterpret_cast<const char*>(p) - g_smem_anchor;
              assert(diff > -0x40000000LL && diff < 0x40000000LL);
              return static_cast<uint32_t>(static_cast<int32_t>(diff));
            }
            static inline void* smem_ptr(uint32_t u) {
              return const_cast<char*>(g_smem_anchor + static_cast<intptr_t>(static_cast<int32_t>(u)));
            }

            struct CpOp { uint32_t dst; const void* src; };
            static std::vector<CpOp> g_cp_pending[kMaxThreads];
            static std::vector<std::vector<CpOp>> g_cp_groups[kMaxThreads];
            static inline void cp16_nb(uint32_t dst, const void* src) {
              assert((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
              assert((reinterpret_cast<uintptr_t>(smem_ptr(dst)) & 15ULL) == 0ULL);
              g_cp_pending[g_cur_tid].push_back({dst, src});
            }
            static inline void cp_commit() {
              g_cp_groups[g_cur_tid].push_back(std::move(g_cp_pending[g_cur_tid]));
              g_cp_pending[g_cur_tid].clear();
            }
            template <int N> static inline void cp_wait() {
              auto& grps = g_cp_groups[g_cur_tid];
              while (static_cast<int>(grps.size()) > N) {
                for (const CpOp& op : grps.front()) std::memcpy(smem_ptr(op.dst), op.src, 16);
                grps.erase(grps.begin());
              }
            }
            static inline uint32_t lds32(uint32_t addr) {
              uint32_t v; std::memcpy(&v, smem_ptr(addr), 4); return v;
            }
            static inline void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int row = l >> 2;
                  int col_b = (l & 3) * 4;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + row])) + col_b;
                    std::memcpy(&w.ldsm_out[l][m], p, 4);
                  }
                }
              });
              for (int m = 0; m < 4; ++m) r[m] = w.ldsm_out[t][m];
            }
            static inline void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int gid = l >> 2;
                  int tid4 = l & 3;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p0 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4])) + gid * 2;
                    const uint8_t* p1 = static_cast<const uint8_t*>(smem_ptr(w.ldsm_addr[m * 8 + 2 * tid4 + 1])) + gid * 2;
                    uint16_t u0, u1;
                    std::memcpy(&u0, p0, 2);
                    std::memcpy(&u1, p1, 2);
                    w.ldsm_out[l][m] = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                  }
                }
              });
              for (int m = 0; m < 4; ++m) r[m] = w.ldsm_out[t][m];
            }
            static inline void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              for (int i = 0; i < 4; ++i) { w.mma_a[t][i] = a[i]; w.mma_d_out[t][i] = d[i]; }
              w.mma_b0[t] = b0; w.mma_b1[t] = b1;
              w.collective([&]() {
                float A[16][16], B[16][8];
                for (int l = 0; l < 32; ++l) {
                  int r = l >> 2, c = (l & 3) * 2;
                  A[r][c] = bf16_lo(w.mma_a[l][0]); A[r][c+1] = bf16_hi(w.mma_a[l][0]);
                  A[r+8][c] = bf16_lo(w.mma_a[l][1]); A[r+8][c+1] = bf16_hi(w.mma_a[l][1]);
                  A[r][c+8] = bf16_lo(w.mma_a[l][2]); A[r][c+9] = bf16_hi(w.mma_a[l][2]);
                  A[r+8][c+8] = bf16_lo(w.mma_a[l][3]); A[r+8][c+9] = bf16_hi(w.mma_a[l][3]);
                  int n = r;
                  B[c][n] = bf16_lo(w.mma_b0[l]); B[c+1][n] = bf16_hi(w.mma_b0[l]);
                  B[c+8][n] = bf16_lo(w.mma_b1[l]); B[c+9][n] = bf16_hi(w.mma_b1[l]);
                }
                for (int l = 0; l < 32; ++l) {
                  int gid = l >> 2, tid4 = l & 3;
                  int rows[2] = {gid, gid + 8}, cols[2] = {2 * tid4, 2 * tid4 + 1};
                  for (int ri = 0; ri < 2; ++ri) for (int ci = 0; ci < 2; ++ci) {
                    float acc = w.mma_d_out[l][ri * 2 + ci];
                    for (int k = 0; k < 16; ++k) acc = std::fma(A[rows[ri]][k], B[k][cols[ci]], acc);
                    w.mma_d_out[l][ri * 2 + ci] = acc;
                  }
                }
              });
              for (int i = 0; i < 4; ++i) d[i] = w.mma_d_out[t][i];
            }

            // === VERBATIM EXTRACTED PRODUCTION KERNELS ===
            """
            + "\n"
            + extracted
            + "\n"
            + textwrap.dedent(
                r"""
                static void fiber_entry() {
                  (*g_active_fn)();
                  g_done[g_cur_tid] = true;
                  fiber_yield();
                }

                #if defined(__aarch64__) && defined(__APPLE__)
                static void fiber_trampoline() { fiber_entry(); __builtin_trap(); }
                #endif

                template <typename Fn>
                static void launch_cta(dim3 grid, dim3 block, Fn&& fn) {
                  const int nt = static_cast<int>(block.x * block.y * block.z);
                  assert(nt <= kMaxThreads && (nt % 32) == 0);
                  blockDim = block;
                  gridDim = grid;
                  std::function<void()> bound(std::forward<Fn>(fn));
                  g_active_fn = &bound;
                  for (unsigned bz = 0; bz < grid.z; ++bz)
                    for (unsigned by = 0; by < grid.y; ++by)
                      for (unsigned bx = 0; bx < grid.x; ++bx) {
                        blockIdx = {bx, by, bz};
                        for (int w = 0; w < 8; ++w) g_warps[w].reset();
                        for (int t = 0; t < nt; ++t) {
                          g_tidx[t] = {static_cast<unsigned>(t % block.x),
                                       static_cast<unsigned>((t / block.x) % block.y),
                                       static_cast<unsigned>(t / (block.x * block.y))};
                          g_done[t] = g_at_bar[t] = g_at_warp[t] = false;
                          g_cp_pending[t].clear(); g_cp_groups[t].clear();
                #if defined(__aarch64__) && defined(__APPLE__)
                          uintptr_t sp_top = reinterpret_cast<uintptr_t>(g_stacks[t] + sizeof(g_stacks[t])) & ~uintptr_t(15);
                          sp_top -= 176;
                          std::memset(reinterpret_cast<void*>(sp_top), 0, 176);
                          reinterpret_cast<uintptr_t*>(sp_top)[11] = reinterpret_cast<uintptr_t>(&fiber_trampoline);
                          g_fsp[t] = reinterpret_cast<void*>(sp_top);
                #else
                          getcontext(&g_fctx[t]);
                          g_fctx[t].uc_stack.ss_sp = g_stacks[t];
                          g_fctx[t].uc_stack.ss_size = sizeof(g_stacks[t]);
                          g_fctx[t].uc_link = nullptr;
                          makecontext(&g_fctx[t], fiber_entry, 0);
                #endif
                        }
                        for (;;) {
                          bool progressed = false, any_live = false;
                          for (int t = 0; t < nt; ++t) {
                            if (g_done[t]) continue;
                            any_live = true;
                            if (!g_at_bar[t] && !g_at_warp[t]) {
                              g_cur_tid = t;
                              progressed = true;
                #if defined(__aarch64__) && defined(__APPLE__)
                              w7_fiber_swap(&g_sched_sp, g_fsp[t]);
                #else
                              swapcontext(&g_sched_ctx, &g_fctx[t]);
                #endif
                            }
                          }
                          if (!any_live) break;
                          if (!progressed) {
                            bool all_bar = true;
                            for (int t = 0; t < nt; ++t) if (!g_done[t] && !g_at_bar[t]) all_bar = false;
                            assert(all_bar && "Deadlock in simulated CTA!");
                            for (int t = 0; t < nt; ++t) g_at_bar[t] = false;
                          }
                        }
                      }
                  g_active_fn = nullptr;
                }

                extern "C" void sim_norm_bwd_vec(
                    const void* x_in, const float* stats, const void* dy0,
                    const void* t1, const void* t2, const void* t3, const void* t4,
                    const void* res_in, void* dx_in,
                    uint64_t num_rows, uint32_t C, uint32_t norm_kind, uint32_t has_scale,
                    const float* gamma, uint32_t accum_dst, int mode) {
                  // mode: 0=bf16, 1=f32, 2=f32+extra_bf16, 3=5way_bf16
                  auto run = [&](auto sw_tag, auto vi_tag) {
                    constexpr uint32_t SW = decltype(sw_tag)::value;
                    constexpr uint32_t VI = decltype(vi_tag)::value;
                    const uint32_t rpb = 256u / SW;
                    const unsigned g = static_cast<unsigned>(std::max<uint64_t>(1ULL, (num_rows + rpb - 1ULL) / rpb));
                    if (mode == 0) {
                      launch_cta({g,1,1}, {256,1,1}, [&]{
                        norm_bwd_subwarp_vec_kernel<SW, VI, false, false, false>(
                            static_cast<const bf*>(x_in), stats, dy0, nullptr, nullptr, nullptr, nullptr,
                            static_cast<const bf*>(res_in), static_cast<bf*>(dx_in),
                            num_rows, norm_kind, has_scale, gamma, accum_dst);
                      });
                    } else if (mode == 1) {
                      launch_cta({g,1,1}, {256,1,1}, [&]{
                        norm_bwd_subwarp_vec_kernel<SW, VI, true, false, false>(
                            static_cast<const bf*>(x_in), stats, dy0, nullptr, nullptr, nullptr, nullptr,
                            static_cast<const bf*>(res_in), static_cast<bf*>(dx_in),
                            num_rows, norm_kind, has_scale, gamma, accum_dst);
                      });
                    } else if (mode == 2) {
                      launch_cta({g,1,1}, {256,1,1}, [&]{
                        norm_bwd_subwarp_vec_kernel<SW, VI, true, true, false>(
                            static_cast<const bf*>(x_in), stats, dy0, nullptr, nullptr, nullptr, static_cast<const bf*>(t4),
                            static_cast<const bf*>(res_in), static_cast<bf*>(dx_in),
                            num_rows, norm_kind, has_scale, gamma, accum_dst);
                      });
                    } else {
                      launch_cta({g,1,1}, {256,1,1}, [&]{
                        norm_bwd_subwarp_vec_kernel<SW, VI, false, false, true>(
                            static_cast<const bf*>(x_in), stats, dy0,
                            static_cast<const bf*>(t1), static_cast<const bf*>(t2),
                            static_cast<const bf*>(t3), static_cast<const bf*>(t4),
                            static_cast<const bf*>(res_in), static_cast<bf*>(dx_in),
                            num_rows, norm_kind, has_scale, gamma, accum_dst);
                      });
                    }
                  };
                  if (C == 64u) run(std::integral_constant<uint32_t, 8>{}, std::integral_constant<uint32_t, 1>{});
                  else if (C == 128u) run(std::integral_constant<uint32_t, 16>{}, std::integral_constant<uint32_t, 1>{});
                  else if (C == 256u) run(std::integral_constant<uint32_t, 32>{}, std::integral_constant<uint32_t, 1>{});
                  else if (C == 384u) run(std::integral_constant<uint32_t, 16>{}, std::integral_constant<uint32_t, 3>{});
                  else if (C == 512u) run(std::integral_constant<uint32_t, 32>{}, std::integral_constant<uint32_t, 2>{});
                  else assert(false);
                }

                extern "C" void sim_fused_accum_tr(
                    const void* t0, const void* t1, const void* t2, const void* t3, const void* t4,
                    float* dst, uint32_t L, uint32_t C_vec8) {
                  launch_cta({(L+7)/8, (L+7)/8, 1}, {256,1,1}, [&]{
                    fused_accum_transpose_ll_01_f32_kernel(
                        static_cast<const bf*>(t0), static_cast<const bf*>(t1),
                        static_cast<const bf*>(t2), static_cast<const bf*>(t3),
                        static_cast<const bf*>(t4), dst, L, C_vec8);
                  });
                }

                extern "C" void sim_pad_unpad_cll(
                    const void* src, void* padded, void* dst, uint32_t L, uint32_t np, uint32_t C) {
                  launch_cta({(np+31)/32, (np+7)/8, C}, {32,8,1}, [&]{
                    tm_pad_cll_kernel(static_cast<const bf*>(src), static_cast<bf*>(padded), L, np, C);
                  });
                  launch_cta({(L+31)/32, (L+7)/8, C}, {32,8,1}, [&]{
                    tm_unpad_cll_kernel(static_cast<const bf*>(padded), static_cast<bf*>(dst), L, np, C);
                  });
                }

                extern "C" void sim_pt_kernels(
                    void* ab, const void* dy, void* act_out, const float* b1,
                    uint64_t tokens, uint32_t H, int is_swiglu) {
                  const dim3 g(((H+7)/8 + 31)/32, static_cast<unsigned>((tokens+7)/8), 1);
                  if (is_swiglu) {
                    launch_cta(g, {32,8,1}, [&]{ trans_swiglu_act_kernel(static_cast<const bf*>(ab), static_cast<bf*>(act_out), tokens, H); });
                    launch_cta(g, {32,8,1}, [&]{ trans_swiglu_bwd_inplace_kernel(static_cast<bf*>(ab), static_cast<const bf*>(dy), tokens, H); });
                  } else {
                    launch_cta(g, {32,8,1}, [&]{ trans_relu_act_kernel(static_cast<const bf*>(ab), b1, static_cast<bf*>(act_out), tokens, H); });
                    launch_cta(g, {32,8,1}, [&]{ trans_relu_bwd_inplace_kernel(static_cast<bf*>(ab), b1, static_cast<const bf*>(dy), tokens, H); });
                  }
                }

                extern "C" void sim_adaln_add(
                    const void* dxn, const void* a0, const void* ga, void* da0, void* dga,
                    void* dst_add, const void* src_add, uint64_t total) {
                  launch_cta({static_cast<unsigned>(std::max<uint64_t>(1, (total+255)/256)),1,1}, {256,1,1}, [&]{
                    adaln_bwd_pointwise_kernel(
                        static_cast<const bf*>(dxn), static_cast<const bf*>(a0), static_cast<const bf*>(ga),
                        static_cast<bf*>(da0), static_cast<bf*>(dga), total);
                  });
                  launch_cta({static_cast<unsigned>(std::max<uint64_t>(1, (total+255)/256)),1,1}, {256,1,1}, [&]{
                    add_bf16_inplace_kernel(static_cast<bf*>(dst_add), static_cast<const bf*>(src_add), total);
                  });
                }

                extern "C" void sim_triattn_dq_db_compare(
                    const void* q, const void* k, const void* v, const void* do_b,
                    const void* b_llh, const float* lse, const float* dlt,
                    const uint8_t* seq_m, const uint8_t* pair_m,
                    float* dq_f32_tmp, void* dq_reg_out, void* dq_old_out,
                    float* db_reg_part, float* db_old_part,
                    void* db_reg_out, void* db_old_out,
                    uint32_t L, uint32_t H, uint32_t D, uint32_t n_split,
                    uint32_t ending, uint32_t k_strip_kt, uint32_t n_strips, uint32_t k_strip_ld) {
                  const float scale = 1.0f / sqrtf(static_cast<float>(D));
                  const float scale_log2 = scale * kLog2E;
                  const uint32_t o_chunk = (L + n_split - 1u) / n_split;
                  const uint32_t n_sp = (L + o_chunk - 1u) / o_chunk;
                  auto run_one = [&](auto d_tag, auto tr_tag) {
                    constexpr int DV = decltype(d_tag)::value;
                    constexpr bool TR = decltype(tr_tag)::value;
                    launch_cta({(L+15)/16, H, n_sp}, {128,1,1}, [&]{
                      triattn_bwd_dq_db_reg_tc_kernel<DV, TR>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, seq_m, pair_m,
                          dq_f32_tmp, static_cast<bf*>(dq_reg_out), db_reg_part,
                          L, H, o_chunk, k_strip_kt, n_strips, k_strip_ld, scale, scale_log2);
                    });
                    launch_cta({(L+63)/64, H, n_sp}, {128,1,1}, [&]{
                      triattn_bwd_dq_db_tc_kernel<DV, TR>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, seq_m, pair_m,
                          dq_f32_tmp, static_cast<bf*>(dq_old_out), db_old_part,
                          L, H, o_chunk, scale, scale_log2);
                    });
                  };
                  if (D == 32u) {
                    if (ending) run_one(std::integral_constant<int,32>{}, std::integral_constant<bool,true>{});
                    else        run_one(std::integral_constant<int,32>{}, std::integral_constant<bool,false>{});
                  } else {
                    if (ending) run_one(std::integral_constant<int,16>{}, std::integral_constant<bool,true>{});
                    else        run_one(std::integral_constant<int,16>{}, std::integral_constant<bool,false>{});
                  }
                  launch_cta({(L+31)/32, (L+7)/8, 1}, {32,8,1}, [&]{
                    if (H <= 8u) {
                      triattn_bwd_reduce_db_det_kernel<9>(db_reg_part, static_cast<bf*>(db_reg_out), L, H, n_sp);
                    } else {
                      triattn_bwd_reduce_db_det_kernel<17>(db_reg_part, static_cast<bf*>(db_reg_out), L, H, n_sp);
                    }
                  });
                  launch_cta({(L+31)/32, (L+7)/8, 1}, {32,8,1}, [&]{
                    if (H <= 8u) {
                      triattn_bwd_reduce_db_det_kernel<9>(db_old_part, static_cast<bf*>(db_old_out), L, H, n_sp);
                    } else {
                      triattn_bwd_reduce_db_det_kernel<17>(db_old_part, static_cast<bf*>(db_old_out), L, H, n_sp);
                    }
                  });
                }
                """
            )
        ),
        encoding="utf-8",
    )

    so_path = tmp_path / "libw7_sim.so"
    subprocess.run(
        [_compilers()[0], "-std=c++20", "-O2", "-shared", "-fPIC", str(sim_cpp), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.sim_norm_bwd_vec.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
    ]
    lib.sim_fused_accum_tr.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_pad_unpad_cll.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_pt_kernels.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int,
    ]
    lib.sim_adaln_add.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
    ]
    lib.sim_triattn_dq_db_compare.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    return lib


def _ref_triattn_dq_db(q, k, v, do, b_llh, seq_m, pair_m, ending, D):
    L, H = q.shape[0], q.shape[2]
    scale = 1.0 / math.sqrt(D)
    q64 = q.to(torch.float64).detach().requires_grad_(True)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    d64 = do.to(torch.float64)
    b64 = b_llh.to(torch.float64).detach().requires_grad_(True)
    lse_out = torch.full((L, L, H), -1e38, dtype=torch.float32)
    dlt_out = torch.zeros((L, L, H), dtype=torch.float32)
    loss = torch.zeros((), dtype=torch.float64)
    log2e = 1.4426950408889634

    for o in range(L):
        if seq_m is not None and int(seq_m[o]) == 0:
            continue
        k_valid = torch.ones(L, dtype=torch.bool)
        if seq_m is not None:
            k_valid &= (seq_m != 0)
        if pair_m is not None:
            k_valid &= (pair_m[:, o] != 0) if ending else (pair_m[o, :] != 0)
        if not bool(k_valid.any()):
            continue
        for h in range(H):
            qh = q64[o, :, h, :]
            kh = k64[o, :, h, :]
            vh = v64[o, :, h, :]
            dh = d64[o, :, h, :]
            bh = b64[:, :, h]
            sc = (qh @ kh.T) * scale + bh
            sc = sc.masked_fill(~k_valid.unsqueeze(0), -float("inf"))
            lse = torch.logsumexp(sc, dim=-1)
            lse_out[o, :, h] = (lse * log2e).to(torch.float32)
            p = torch.softmax(sc, dim=-1)
            oh = p @ vh
            dlt_out[o, :, h] = (dh * oh).sum(dim=-1).to(torch.float32)
            loss = loss + (oh * dh).sum()
    dq_ref, db_ref = torch.autograd.grad(loss, (q64, b64))
    return dq_ref, db_ref, lse_out, dlt_out


@pytest.mark.parametrize("D", [16, 32])
@pytest.mark.parametrize("ending", [0, 1])
@pytest.mark.parametrize("n_strips,L", [(1, 33), (2, 71)])
def test_w7_reg_dq_db_kernel_vs_old_and_fp64(w7_sim_lib, D: int, ending: int, n_strips: int, L: int):
    torch.manual_seed(700 + D * 13 + ending * 7 + L)
    H = 2
    HD = H * D
    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    do = (torch.randn(L, L, H, D) * 0.3).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.3).to(torch.bfloat16)
    seq_m = torch.ones(L, dtype=torch.uint8)
    seq_m[L // 3] = 0
    seq_m[-1] = 0
    pair_m = (torch.rand(L, L) > 0.15).to(torch.uint8)

    dq_ref, db_ref, lse_log2, dlt = _ref_triattn_dq_db(q, k, v, do, b, seq_m, pair_m, ending, D)

    # Poison masked keys with NaNs to verify mask handling never leaks NaN.
    k_p = k.clone()
    v_p = v.clone()
    for o in range(L):
        for kk in range(L):
            bad = (int(seq_m[o]) == 0 or int(seq_m[kk]) == 0 or
                   int(pair_m[kk, o] if ending else pair_m[o, kk]) == 0)
            if bad:
                k_p[o, kk] = float("nan")
                v_p[o, kk] = float("nan")

    q_u, k_u, v_u, do_u, b_u = (_bf16_u16(t) for t in (q, k_p, v_p, do, b))
    lse_c = lse_log2.contiguous()
    dlt_c = dlt.contiguous()
    n_split = 3
    k_strip_kt = 1 if n_strips == 2 else ((L + 63) // 64)
    k_strip_ld = min(k_strip_kt * 64, ((L + 7) & ~7))
    if (k_strip_ld & 31) == 0:
        k_strip_ld += 8

    dq_f32_tmp = torch.full((L, L, HD), 777.0, dtype=torch.float32)
    dq_reg_1 = torch.full((L, L, HD), 0x7FC0, dtype=torch.uint16)
    dq_reg_2 = torch.full((L, L, HD), 0x7FC0, dtype=torch.uint16)
    dq_old = torch.full((L, L, HD), 0x7FC0, dtype=torch.uint16)
    db_reg_part = torch.full((n_split, H, L, L), 777.0, dtype=torch.float32)
    db_old_part = torch.full((n_split, H, L, L), 777.0, dtype=torch.float32)
    db_reg_1 = torch.full((L, L, H), 0x7FC0, dtype=torch.uint16)
    db_reg_2 = torch.full((L, L, H), 0x7FC0, dtype=torch.uint16)
    db_old = torch.full((L, L, H), 0x7FC0, dtype=torch.uint16)

    for dq_r, db_r in ((dq_reg_1, db_reg_1), (dq_reg_2, db_reg_2)):
        w7_sim_lib.sim_triattn_dq_db_compare(
            _ptr(q_u), _ptr(k_u), _ptr(v_u), _ptr(do_u), _ptr(b_u),
            _ptr(lse_c), _ptr(dlt_c), _ptr(seq_m), _ptr(pair_m),
            _ptr(dq_f32_tmp), _ptr(dq_r), _ptr(dq_old),
            _ptr(db_reg_part), _ptr(db_old_part),
            _ptr(db_r), _ptr(db_old),
            L, H, D, n_split, ending, k_strip_kt, n_strips, k_strip_ld,
        )

    # Bitwise determinism across repeated runs.
    assert torch.equal(dq_reg_1, dq_reg_2)
    assert torch.equal(db_reg_1, db_reg_2)

    dq_got = _u16_f32(dq_reg_1).reshape(L, L, H, D)
    db_got = _u16_f32(db_reg_1)
    dq_old_f = _u16_f32(dq_old).reshape(L, L, H, D)
    db_old_f = _u16_f32(db_old)

    assert _cos_sim(dq_got, dq_ref) >= 0.999
    assert _cos_sim(db_got, db_ref) >= 0.999
    _assert_close("dq_vs_old", dq_got, dq_old_f, atol=2e-3, rtol=1e-2)
    _assert_close("db_vs_old", db_got, db_old_f, atol=2e-3, rtol=1e-2)


@pytest.mark.parametrize("C", [64, 128, 256, 384, 512])
@pytest.mark.parametrize("norm_kind", [0, 1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_w7_norm_bwd_subwarp_vec_vs_fp64(w7_sim_lib, C: int, norm_kind: int, mode: int):
    torch.manual_seed(900 + C + norm_kind * 11 + mode * 17)
    rows = 17  # Non-multiple of 8/16/32 -> tests partial-warp shuffle safety!
    eps = 1e-5
    x = (torch.randn(rows, C) * 0.8).to(torch.bfloat16)
    gamma = torch.randn(C, dtype=torch.float32) * 0.5 + 1.0
    res = (torch.randn(rows, C) * 0.3).to(torch.bfloat16)
    base_out = (torch.randn(rows, C) * 0.2).to(torch.bfloat16)
    t0 = (torch.randn(rows, C) * 0.4).to(torch.bfloat16)
    t1 = (torch.randn(rows, C) * 0.3).to(torch.bfloat16)
    t2 = (torch.randn(rows, C) * 0.2).to(torch.bfloat16)
    t3 = (torch.randn(rows, C) * 0.25).to(torch.bfloat16)
    t4 = (torch.randn(rows, C) * 0.15).to(torch.bfloat16)
    dy_f32 = torch.randn(rows, C, dtype=torch.float32) * 0.4

    x64 = x.to(torch.float64)
    mean = x64.mean(dim=-1, keepdim=True) if norm_kind == 0 else torch.zeros((rows, 1), dtype=torch.float64)
    var = (((x64 - mean) ** 2).mean(dim=-1, keepdim=True) if norm_kind == 0 else (x64 ** 2).mean(dim=-1, keepdim=True))
    rstd = torch.rsqrt(var + eps)
    stats = torch.stack([mean.squeeze(-1), rstd.squeeze(-1)], dim=-1).to(torch.float32).contiguous()

    if mode == 0:
        dy_ref = t0.to(torch.float64)
        dy0_p, ts = _ptr(_bf16_u16(t0)), (None, None, None, None)
    elif mode == 1:
        dy_ref = dy_f32.to(torch.float64)
        dy0_p, ts = _ptr(dy_f32), (None, None, None, None)
    elif mode == 2:
        dy_ref = dy_f32.to(torch.float64) + t4.to(torch.float64)
        dy0_p, ts = _ptr(dy_f32), (None, None, None, _ptr(_bf16_u16(t4)))
    else:
        dy_ref = (t0.to(torch.float64) + t1.to(torch.float64) + t2.to(torch.float64)
                  + t3.to(torch.float64) + t4.to(torch.float64))
        dy0_p = _ptr(_bf16_u16(t0))
        ts = tuple(_ptr(_bf16_u16(z)) for z in (t1, t2, t3, t4))

    g64 = gamma.to(torch.float64)
    if norm_kind == 2:
        ref = dy_ref
    else:
        dy_g = dy_ref * g64
        xhat = (x64 - stats[:, 0:1].to(torch.float64)) * stats[:, 1:2].to(torch.float64)
        s1 = dy_g.mean(dim=-1, keepdim=True) if norm_kind == 0 else 0.0
        s2 = (dy_g * xhat).mean(dim=-1, keepdim=True)
        ref = stats[:, 1:2].to(torch.float64) * (dy_g - s1 - xhat * s2)
    ref_res_acc = ref + res.to(torch.float64) + base_out.to(torch.float64)

    x_u = _bf16_u16(x)
    res_u = _bf16_u16(res)
    out_u = _bf16_u16(base_out).clone()
    w7_sim_lib.sim_norm_bwd_vec(
        _ptr(x_u), _ptr(stats), dy0_p, ts[0], ts[1], ts[2], ts[3],
        _ptr(res_u), _ptr(out_u), rows, C, norm_kind, 1, _ptr(gamma), 1, mode,
    )
    _assert_close(f"norm_bwd_C{C}_k{norm_kind}_m{mode}", _u16_f32(out_u), ref_res_acc, atol=2e-2, rtol=2e-2)

    # Alias safety check: x_in == dx_in when accum_dst == 0 and res_grad_in == nullptr.
    alias_u = x_u.clone()
    w7_sim_lib.sim_norm_bwd_vec(
        _ptr(alias_u), _ptr(stats), dy0_p, ts[0], ts[1], ts[2], ts[3],
        None, _ptr(alias_u), rows, C, norm_kind, 1, _ptr(gamma), 0, mode,
    )
    _assert_close(f"norm_bwd_alias_C{C}_k{norm_kind}_m{mode}", _u16_f32(alias_u), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("use_t4", [False, True])
def test_w7_fused_accum_transpose_f32(w7_sim_lib, use_t4: bool):
    torch.manual_seed(1234 + int(use_t4))
    L, C = 13, 128
    ts = [(torch.randn(L, L, C) * 0.4).to(torch.bfloat16) for _ in range(5)]
    tu = [_bf16_u16(t) for t in ts]
    dst = torch.full((L, L, C), -99.0, dtype=torch.float32)
    w7_sim_lib.sim_fused_accum_tr(
        _ptr(tu[0]), _ptr(tu[1]), _ptr(tu[2]), _ptr(tu[3]),
        _ptr(tu[4]) if use_t4 else None, _ptr(dst), L, C // 8,
    )
    ref = ts[0].to(torch.float32) + ts[1].to(torch.float32) + ts[2].to(torch.float32) + ts[3].to(torch.float32)
    if use_t4:
        ref = ref + ts[4].to(torch.float32)
    ref = ref.transpose(0, 1).contiguous()
    _assert_close("fused_accum_tr", dst, ref, atol=1e-6, rtol=1e-6)


def test_w7_trimul_odd_l_pad_unpad_exact(w7_sim_lib):
    torch.manual_seed(335)
    L, np, C = 127, 128, 8
    a = (torch.randn(C, L, L) * 0.5).to(torch.bfloat16)
    b = (torch.randn(C, L, L) * 0.5).to(torch.bfloat16)
    a_pad = torch.full((C, np, np), 0x7FC0, dtype=torch.uint16)
    b_pad = torch.full((C, np, np), 0x7FC0, dtype=torch.uint16)
    a_rt = torch.full((C, L, L), 0x7FC0, dtype=torch.uint16)
    b_rt = torch.full((C, L, L), 0x7FC0, dtype=torch.uint16)
    w7_sim_lib.sim_pad_unpad_cll(_ptr(_bf16_u16(a)), _ptr(a_pad), _ptr(a_rt), L, np, C)
    w7_sim_lib.sim_pad_unpad_cll(_ptr(_bf16_u16(b)), _ptr(b_pad), _ptr(b_rt), L, np, C)
    assert torch.equal(a_rt, _bf16_u16(a))
    assert torch.equal(b_rt, _bf16_u16(b))
    ap = _u16_f32(a_pad)
    bp = _u16_f32(b_pad)
    assert float(ap[:, L, :].abs().max()) == 0.0 and float(ap[:, :, L].abs().max()) == 0.0
    assert float(bp[:, L, :].abs().max()) == 0.0 and float(bp[:, :, L].abs().max()) == 0.0
    # Zero-padded contraction matches unpadded contraction identically.
    ref = torch.bmm(a.to(torch.float32), b.to(torch.float32).transpose(1, 2))
    got = torch.bmm(ap, bp.transpose(1, 2))[:, :L, :L]
    _assert_close("odd_l_ctr", got, ref, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("H", [7, 256, 515, 1024])
@pytest.mark.parametrize("is_swiglu", [0, 1])
def test_w7_vectorized_pairtrans_inplace_kernels(w7_sim_lib, H: int, is_swiglu: int):
    torch.manual_seed(4000 + H + is_swiglu * 31)
    T = 11
    ab = (torch.randn(T, 2 * H if is_swiglu else H) * 0.7).to(torch.bfloat16)
    dy = (torch.randn(T, H) * 0.5).to(torch.bfloat16)
    b1 = torch.randn(H, dtype=torch.float32) * 0.2

    ab64 = ab.to(torch.float64).detach().requires_grad_(True)
    if is_swiglu:
        y_ref = F.silu(ab64[:, :H]) * ab64[:, H:]
    else:
        y_ref = F.relu(ab64 + b1.to(torch.float64))
    (dab_ref,) = torch.autograd.grad((y_ref * dy.to(torch.float64)).sum(), ab64)

    ab_u = _bf16_u16(ab).clone()
    dy_u = _bf16_u16(dy)
    act_u = torch.full((T, H), 0x7FC0, dtype=torch.uint16)
    w7_sim_lib.sim_pt_kernels(_ptr(ab_u), _ptr(dy_u), _ptr(act_u), _ptr(b1), T, H, is_swiglu)
    _assert_close(f"pt_act_H{H}_sg{is_swiglu}", _u16_f32(act_u), y_ref, atol=2e-2, rtol=2e-2)
    _assert_close(f"pt_bwd_inplace_H{H}_sg{is_swiglu}", _u16_f32(ab_u), dab_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("total", [19, 1024])
def test_w7_adaln_bwd_and_add_vec_kernels(w7_sim_lib, total: int):
    torch.manual_seed(5000 + total)
    dxn = (torch.randn(total) * 0.6).to(torch.bfloat16)
    a0 = (torch.randn(total) * 0.7).to(torch.bfloat16)
    ga = torch.rand(total).to(torch.bfloat16)
    dst_add = (torch.randn(total) * 0.5).to(torch.bfloat16)
    src_add = (torch.randn(total) * 0.5).to(torch.bfloat16)

    da0 = torch.full((total,), 0x7FC0, dtype=torch.uint16)
    dga = torch.full((total,), 0x7FC0, dtype=torch.uint16)
    dst_u = _bf16_u16(dst_add).clone()
    w7_sim_lib.sim_adaln_add(
        _ptr(_bf16_u16(dxn)), _ptr(_bf16_u16(a0)), _ptr(_bf16_u16(ga)),
        _ptr(da0), _ptr(dga), _ptr(dst_u), _ptr(_bf16_u16(src_add)), total,
    )
    dx64, a64, g64 = dxn.to(torch.float64), a0.to(torch.float64), ga.to(torch.float64)
    _assert_close("adaln_da0", _u16_f32(da0), dx64 * g64, atol=1e-2, rtol=2e-2)
    _assert_close("adaln_dga", _u16_f32(dga), dx64 * a64 * g64 * (1.0 - g64), atol=1e-2, rtol=2e-2)
    _assert_close("add_inplace", _u16_f32(dst_u), dst_add.to(torch.float64) + src_add.to(torch.float64), atol=1e-2, rtol=2e-2)


def test_w7_fix_cuda_p1_3_peak_vram_matches_engine(tmp_path: Path):
    driver = tmp_path / "check_p1_3_peak.cpp"
    exe = tmp_path / "check_p1_3_peak"
    driver.write_text(
        textwrap.dedent(
            """\
            #include <cassert>
            #include <cstdint>
            #include "engine/pairformer_engine.hpp"
            #include "kernels/common/pairformer_bwd.cuh"

            using namespace ariax_formers::pf;
            static constexpr uint64_t MiB = 1ULL << 20;
            static constexpr uint64_t GiB = 1ULL << 30;

            static void check_parity(AfmPfConfig cfg, uint64_t budget) {
              afm_pf_set_vram_budget_bytes(&cfg, budget);
              AfmPfSizes sz{};
              assert(pf_compute_layout(cfg, nullptr, &sz, nullptr) == AFM_PF_OK);
              const bool has_single = (cfg.op_flags & AFM_PF_OP_SINGLE_APB) != 0ULL && cfg.C_s > 0u;
              PfBwdTapePlan plan{};
              assert(pf_bwd_plan_tape_from_cfg(cfg, budget, has_single, false, &plan) == AFM_PF_OK);
              const uint64_t peak = pf_bwd_plan_peak_vram_bytes(plan, cfg);
              const uint64_t eng_peak = sz.bwd_tape_bytes + sz.bwd_scratch_bytes + sz.cublas_ws_bytes;
              assert(peak == eng_peak);
            }

            int main() {
              // 1) Boltz-2 64xC128 L=384 (4 GiB and 11 GiB tape budgets)
              AfmPfConfig bz{};
              bz.struct_bytes = sizeof(bz);
              bz.arch_id = 120u;
              bz.model_kind = AFM_PF_MODEL_BOLTZ2;
              bz.num_blocks = 64u; bz.B_samples = 1u; bz.L = 384u; bz.C_z = 128u; bz.C_z_mid = 128u;
              bz.C_s = 384u; bz.H_tri = 4u; bz.D_tri = 32u; bz.H_s = 16u; bz.D_s = 24u;
              bz.trans_factor = 4u;
              bz.ln_eps_f32 = 1e-5f;
              bz.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
              check_parity(bz, 4ULL * GiB);
              check_parity(bz, 11ULL * GiB);

              // 2) ESMFold2 48xC256 L=335 (SKIP_TRIATTN)
              AfmPfConfig esm{};
              esm.struct_bytes = sizeof(esm);
              esm.arch_id = 120u;
              esm.model_kind = AFM_PF_MODEL_ESMFOLD2;
              esm.num_blocks = 48u; esm.B_samples = 1u; esm.L = 335u; esm.C_z = 256u; esm.C_z_mid = 256u;
              esm.trans_factor = 4u;
              esm.ln_eps_f32 = 1e-5f;
              esm.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
              check_parity(esm, 9ULL * GiB);

              // 3) Wide L=1024, C_z=256 full block (regression for >= 3 GiB underreport vs 2*z_b).
              AfmPfConfig w{};
              w.struct_bytes = sizeof(w);
              w.arch_id = 120u;
              w.model_kind = AFM_PF_MODEL_BOLTZ2;
              w.num_blocks = 1u; w.B_samples = 1u; w.L = 1024u; w.C_z = 256u; w.C_z_mid = 256u;
              w.C_s = 384u; w.H_tri = 8u; w.D_tri = 32u; w.H_s = 16u; w.D_s = 24u;
              w.trans_factor = 4u;
              w.ln_eps_f32 = 1e-5f;
              w.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
              check_parity(w, 0ULL);
              PfBwdTapePlan wp{};
              assert(pf_bwd_plan_tape_from_cfg(w, 0ULL, true, false, &wp) == AFM_PF_OK);
              const uint64_t w_peak = pf_bwd_plan_peak_vram_bytes(wp, w);
              const uint64_t z_b = 512ULL * MiB;
              const uint64_t s_b = 768ULL * 1024ULL;
              // 9*z_b (4.5 GiB) + 4*s_b + cublas(32 MiB) + max(sub, fwd_ws_floor).
              assert(w_peak >= wp.total_bytes + 9ULL * z_b + 4ULL * s_b + 32ULL * MiB);

              // 4) HD > C_z backward-eligible config (L=64, C_z=64, H_tri=4, D_tri=32 -> o_b=1 MiB).
              AfmPfConfig asym{};
              asym.struct_bytes = sizeof(asym);
              asym.arch_id = 120u;
              asym.model_kind = AFM_PF_MODEL_BOLTZ2;
              asym.num_blocks = 1u; asym.B_samples = 1u; asym.L = 64u; asym.C_z = 64u; asym.C_z_mid = 64u;
              asym.H_tri = 4u; asym.D_tri = 32u;
              asym.trans_factor = 4u;
              asym.ln_eps_f32 = 1e-5f;
              asym.op_flags = AFM_PF_OP_TRANS_SWIGLU;
              check_parity(asym, 0ULL);
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    res = subprocess.run(
        [
            _compilers()[0], "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=0",
            f"-I{ABI_DIR}", f"-I{CORE_DIR}",
            str(driver),
            str(CORE_DIR / "engine" / "pairformer_engine.cpp"),
            "-o", str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Compile failed:\n{res.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, f"Check binary failed:\n{run.stderr}"
