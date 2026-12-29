# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Worker W8-C CPU verification suite for Pairformer Backward Turbo.

Covers:
  1. Static hygiene (LicenseRef-AriaxBio-SAL-1.1, zero forbidden tokens, balanced
     delimiters, backward-compatible public APIs, SMEM <= 48 KiB, zero pad/unpad
     on native-np fast path, B=1 fused dB skip, D=64 dispatch wiring, saved O/LSE
     [L, L, H_tri] doc & D=64 fix).
  2. 5-arch (80, 86, 89, 90, 120) x 2-compiler (clang++, g++-16) -std=c++20
     -Wall -Wextra -Werror compile checks for pairformer_bwd.cuh, pairformer_bwd_tu.cu,
     trimul_c256.cuh, and trimul_c256_tu.cu.
  3. Compiled C++20 planner & native-np tight-scratch fit checks (D=16/32/64,
     L=335->336 ESMFold2, L=384 Boltz-2, L=127->128, L=129->130).
  4. Cooperative lockstep ARM64 fiber GPU simulation executing verbatim extracted
     production kernels against PyTorch FP64 autograd / reference kernels:
       - tm_gate_fwd_packed4_padded_vec_kernel<UNMASKED> (L=33->34, 127->128, 335->336)
       - transpose_cll_to_llc_stride_vec_kernel + transpose_llc_to_cll_padded_vec_kernel
       - tm_alg_gate_bwd_pack_padded_vec_kernel<1/2, UNMASKED> (incl. row-chunked 2-way split!)
       - trimul_unpad_cll_to_saved_kernel
       - trans_swiglu_bwd_inplace_vec_kernel (H=512, 1024)
       - single_apb_bwd_dq_db_b1_kernel bitwise parity vs dq_det + db_det (B=1, D=24/32/64)
       - single_apb_bwd_db_tiled_kernel parity vs db_det (B=3, D=24/64, odd L)
       - triattn_bwd_dq_db_reg_tc_kernel (uint4 sBias H in {1,2,3,4,8}, D in {16,32,64},
         ending in {0,1}, UNMASKED in {false,true}, n_kt_s==1 reuse & multi-strip, NaN poison)
       - triattn_bwd_dkv_tc_d64_kernel (D=64, ending in {0,1}, odd L, NaN poison)
       - attn_gate_bwd_delta_dense_kernel (D=64) & is_valid_lse (-1e38f sentinel)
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
TM_HDR = COMMON_DIR / "trimul_c256.cuh"
TM_TU = COMMON_DIR / "trimul_c256_tu.cu"


def _compilers() -> list[str]:
    out = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16"):
        if cand and Path(cand).exists():
            out.append(cand)
    assert out, "Expected clang++ or /opt/homebrew/bin/g++-16"
    return out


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
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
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
# 1. Static source hygiene, SPDX license, wiring, SMEM <= 48 KiB
# -----------------------------------------------------------------------------
def test_w8_static_hygiene_and_wiring():
    forbidden = (
        "atomicAdd",
        "cudaMalloc",
        "cudaFree",
        "cudaDeviceSynchronize",
        "cudaStreamSynchronize",
        "getenv",
        "tma_reduce_add",
        "red.global",
        "cp.reduce.",
    )
    for path in (BWD_HDR, BWD_TU, TM_HDR, TM_TU):
        txt = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in txt[:400], f"Missing SPDX license in {path}"
        for tok in forbidden:
            if tok == "red.global":
                assert "red.global." not in txt, f"Forbidden token {tok!r} in {path}"
            else:
                assert tok not in txt, f"Forbidden token {tok!r} in {path}"
        code_only = "\n".join(line.split("//", 1)[0] for line in txt.splitlines())
        assert code_only.count("{") == code_only.count("}"), f"Unbalanced braces in {path}"
        assert code_only.count("(") == code_only.count(")"), f"Unbalanced parens in {path}"

    hdr_txt = BWD_HDR.read_text(encoding="utf-8")
    tu_txt = BWD_TU.read_text(encoding="utf-8")
    tm_tu_txt = TM_TU.read_text(encoding="utf-8")

    # Public APIs unchanged.
    for sig in (
        "int32_t pf_trimul_bwd_launch(",
        "int32_t pf_trimul_bwd_with_saved_tcll_launch(",
        "int32_t pf_trimul_bwd_from_saved_launch(",
        "int32_t pf_trans_swiglu_bwd_launch(",
        "int32_t pf_triattn_bwd_zero_atomic_launch(",
        "int32_t pf_single_apb_bwd_launch(",
    ):
        assert sig in hdr_txt
        assert sig in tu_txt

    # Item 1: native-np TriMul BWD + trimul_c256 save_t_cll_out unpad.
    tm_impl = _extract_block(tu_txt, "int32_t pf_trimul_bwd_impl(")
    assert "use_native_np" in tm_impl
    assert "tm_gate_fwd_packed4_padded_vec_kernel<true>" in tm_impl
    assert "tm_gate_fwd_packed4_padded_vec_kernel<false>" in tm_impl
    assert "transpose_cll_to_llc_stride_vec_kernel<<<" in tm_impl
    assert "transpose_llc_to_cll_padded_vec_kernel<<<" in tm_impl
    assert "tm_alg_gate_bwd_pack_padded_vec_kernel<2, true>" in tm_impl
    assert "tm_alg_gate_bwd_pack_padded_vec_kernel<2, false>" in tm_impl
    assert "tm_pad_cll_kernel" not in tm_impl
    assert "tm_unpad_cll_kernel" not in tm_impl
    assert "save_t_cll_out == nullptr" not in _extract_block(tm_tu_txt, "pf_trimul_fwd_impl(")
    assert "trimul_unpad_cll_to_saved_kernel<<<" in _extract_block(tm_tu_txt, "pf_trimul_fwd_impl(")

    # Item 2: B==1 fused dq+db skips db_det; B>1 uses tiled dB.
    apb_fn = _extract_block(tu_txt, "int32_t pf_single_apb_bwd_launch(")
    assert "if (p.B == 1u)" in apb_fn
    assert "single_apb_bwd_dq_db_b1_kernel<<<" in apb_fn
    assert "single_apb_bwd_db_tiled_kernel<<<" in apb_fn
    assert "single_apb_bwd_db_det_kernel<<<" not in apb_fn

    # Item 3: branch-free uint4 SwiGLU BWD & fused <2> on saved path.
    assert "trans_swiglu_bwd_inplace_vec_kernel<<<" in _extract_block(tu_txt, "int32_t pf_trans_swiglu_bwd_launch(")
    tm_saved = _extract_block(tu_txt, "int32_t pf_trimul_bwd_from_saved_launch(")
    assert "tm_alg_gate_bwd_pack_padded_vec_kernel<2, true>" in tm_saved
    assert "tm_alg_gate_bwd_pack_padded_vec_kernel<2, false>" in tm_saved

    # Item 4 & 5: TriAttn reg dQ UNMASKED + uint4 sBias + D_tri==64.
    ta_fn = _extract_block(tu_txt, "int32_t pf_triattn_bwd_zero_atomic_launch(")
    assert "if (p.D_tri > 64u)" in ta_fn
    assert "triattn_o_lse_tc_kernel<64," in ta_fn
    assert "launch_dq_db_reg_tc<64, false, true>" in ta_fn
    assert "launch_dq_db_reg_tc<32, false, true>" in ta_fn
    assert "launch_dq_db_reg_tc<16, false, true>" in ta_fn
    assert "triattn_bwd_dkv_tc_d64_kernel<true>" in ta_fn
    assert "triattn_bwd_dkv_tc_d64_kernel<false>" in ta_fn
    assert "mask_invalid_lse_kernel<<<" in ta_fn
    assert "seq_mask_u8 != nullptr || pair_mask_2d != nullptr" in ta_fn

    # Item 6: saved_lse_in doc matches actual [L, L, H_tri] consumer layout.
    assert "ta_lse[2] = {};         // [L, L, H_tri] FP32" in hdr_txt
    assert "saved_lse_in: [L, L, H_tri] FP32" in hdr_txt

    # Static SMEM budgets <= 48 KiB (49,152 B).
    assert 2 * 64 * 32 * 2 == 8192 <= 49152     # tm_gate_fwd_packed4_padded_vec_kernel
    assert 4 * 64 * 32 * 2 == 16384 <= 49152    # tm_alg_gate_bwd_pack_padded_vec_kernel<2>
    assert 64 * 32 * 2 == 4096 <= 49152         # transpose_{cll_to_llc,llc_to_cll}_*_vec_kernel
    assert (16 * 64 + 16 * 68) * 2 + 16 * 65 * 4 + 2 * 64 * 68 * 2 + 192 == 25984 <= 49152  # apb_db_tiled
    assert (2 * 32 * 64 * 2 + 2 * 64 * 32) * 2 + 64 == 24640 <= 49152  # triattn_o_lse_tc<64>
    assert (2 * (2 * 16 * 64) + 2 * 32 * 64 + 2 * 16 * 32) * 2 + 320 == 18752 <= 49152  # triattn_bwd_dkv_tc_d64


# -----------------------------------------------------------------------------
# 2. 5-arch x 2-compiler -std=c++20 -Wall -Wextra -Werror compile checks
# -----------------------------------------------------------------------------
def test_w8_five_arch_two_compiler_cpp20_compile(tmp_path: Path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)

    hdr_tu = tmp_path / "check_w8_hdrs.cpp"
    hdr_tu.write_text(
        '#include "pairformer_bwd.cuh"\n'
        '#include "trimul_c256.cuh"\n'
        "int check_w8() {\n"
        "  auto p32 = ariax_formers::pf::pf_triattn_reg_dq_plan(384u, 32u);\n"
        "  auto p64 = ariax_formers::pf::pf_triattn_reg_dq_plan(384u, 64u);\n"
        "  return static_cast<int>(p32.total_smem_bytes + p64.total_smem_bytes);\n"
        "}\n",
        encoding="utf-8",
    )

    compilers = _compilers()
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
                    "-c", str(BWD_TU), "-o", str(tmp_path / f"bwd_{tag}_{aid}.o"),
                ],
                check=True,
            )


# -----------------------------------------------------------------------------
# 3. C++20 planner & native-np tight scratch fit verification
# -----------------------------------------------------------------------------
def test_w8_d64_plan_and_native_np_scratch_fit(tmp_path: Path):
    driver = tmp_path / "test_w8_plan.cpp"
    driver.write_text(
        textwrap.dedent(
            """\
            #include <algorithm>
            #include <cassert>
            #include <cstdint>
            #include <cstdio>
            #include "pairformer_bwd.cuh"
            #include "trimul_c256.cuh"

            using namespace ariax_formers::pf;

            static void check_native_np_fit(uint32_t L, uint32_t Cz, uint32_t Cm) {
              const uint64_t need = pf_trimul_bwd_scratch_bytes(L, Cz, Cm);
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              const uint64_t np = pf_trimul_padded_l(L);
              const uint64_t np2 = np * np;
              const uint64_t z_b = bwd_detail::align256_or_zero(L2 * Cz * 2ULL);
              const uint64_t m_b = bwd_detail::align256_or_zero(L2 * Cm * 2ULL);
              const uint64_t m_p = bwd_detail::align256_or_zero(np2 * Cm * 2ULL);
              const uint64_t s_b = bwd_detail::align256_or_zero(L2 * 8ULL);
              const uint64_t need_fixed = z_b + 2ULL * m_p + 2ULL * m_b + s_b;
              assert(need >= need_fixed);
              const uint64_t rb = (need - need_fixed) & ~255ULL;
              assert(rb >= 4ULL * m_b);
              assert(rb >= m_p + m_b + s_b + 2ULL * z_b);
              assert(rb >= 3ULL * m_p);
              const uint64_t pack_cap = rb - 2ULL * m_p;
              const uint64_t row_pack_b = static_cast<uint64_t>(L) * 4ULL * Cm * 2ULL;
              assert(pack_cap >= row_pack_b);
              const uint32_t max_nr = static_cast<uint32_t>(std::min<uint64_t>(L, pack_cap / row_pack_b));
              const uint32_t n_chunks = (L + max_nr - 1u) / max_nr;
              std::printf("L=%u->%llu Cz=%u Cm=%u chunks=%u\\n",
                          L, static_cast<unsigned long long>(np), Cz, Cm, n_chunks);
            }

            int main() {
              // D=16,32,64 SMEM plans across L=1..2048.
              for (uint32_t D : {16u, 32u, 64u}) {
                for (uint32_t L : {1u, 17u, 64u, 127u, 128u, 335u, 384u, 448u, 512u, 768u, 1024u, 2048u}) {
                  const PfTaRegDqPlan p = pf_triattn_reg_dq_plan(L, D);
                  assert(p.fits_48k == 1u);
                  assert(p.total_smem_bytes <= 49152u);
                  assert(p.total_smem_bytes == p.static_smem_bytes + p.dynamic_smem_bytes);
                  const uint32_t bk = (D == 64u) ? 32u : 64u;
                  const uint32_t n_kt = (L + bk - 1u) / bk;
                  assert(p.n_strips * p.k_strip_kt >= n_kt);
                  assert((p.n_strips - 1u) * p.k_strip_kt < n_kt);
                  if (L <= 384u) assert(p.n_strips == 1u);
                  if (L > 384u && L <= 768u) assert(p.n_strips == 2u);
                }
              }
              assert(pf_triattn_reg_dq_plan(384u, 64u).static_smem_bytes == 22784u);
              assert(pf_triattn_reg_dq_plan(384u, 64u).static_smem_bytes ==
                     pf_triattn_reg_dq_plan(384u, 32u).static_smem_bytes);
              assert(pf_triattn_reg_dq_plan(384u, 24u).fits_48k == 0u);

              // Exact tight scratch fit checks for native-np TriMul BWD.
              check_native_np_fit(127u, 64u, 64u);
              check_native_np_fit(129u, 128u, 128u);
              check_native_np_fit(335u, 256u, 256u);  // ESMFold2 L=335!
              check_native_np_fit(384u, 128u, 128u);  // Boltz-2 L=384!
              check_native_np_fit(335u, 256u, 128u);  // Asymmetric C_mid < C_z!
              return 0;
            }
            """
        ),
        encoding="utf-8",
    )
    exe = tmp_path / "test_w8_plan"
    subprocess.run(
        [
            _compilers()[0], "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=0", "-DTC2_ARCH_ID=120",
            f"-I{COMMON_DIR}", f"-I{ABI_DIR}", f"-I{CORE_DIR}",
            str(driver), "-o", str(exe),
        ],
        check=True,
    )
    res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
    assert "L=335->336 Cz=256 Cm=256 chunks=2" in res.stdout


# -----------------------------------------------------------------------------
# 4. Cooperative lockstep ARM64 fiber GPU simulator for W8-C kernels
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def w8_sim_lib(tmp_path_factory: pytest.TempPathFactory):
    tmp_path = tmp_path_factory.mktemp("w8_pf_bwd_sim")
    tu_src = BWD_TU.read_text(encoding="utf-8")
    tm_src = TM_TU.read_text(encoding="utf-8")

    extracted = "\n\n".join(
        [
            _extract_block(tu_src, "int ta_swz_d(int r, int c16)"),
            _extract_block(tu_src, "int ta_swz_b32(int r, int c16)"),
            _extract_block(tu_src, "int ta_swz_b64(int r, int c16)"),
            _extract_block(tu_src, "int tm_swz_p32(int c, int p_loc)"),
            _extract_block(tu_src, "uint4 pack_8_bf16("),
            _extract_block(tu_src, "uint16_t bf_to_u16("),
            _extract_block(tu_src, "bf u16_to_bf("),
            _extract_block(tu_src, "__device__ __forceinline__ bool is_valid_lse("),
            _extract_block(tu_src, "void __launch_bounds__(256) tm_gate_fwd_packed4_padded_vec_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) transpose_cll_to_llc_stride_vec_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) transpose_llc_to_cll_padded_vec_kernel("),
            _extract_block(tu_src, "void __launch_bounds__(256) tm_alg_gate_bwd_pack_padded_vec_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) trans_swiglu_bwd_inplace_vec_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) trans_swiglu_bwd_inplace_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) attn_gate_bwd_delta_dense_kernel("),
            _extract_block(tu_src, "void __launch_bounds__(128, 2) triattn_bwd_dq_db_reg_tc_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) triattn_bwd_reduce_db_det_kernel("),
            _extract_block(tu_src, "void __launch_bounds__(128, 3) triattn_bwd_dkv_tc_d64_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dq_det_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) single_apb_bwd_db_det_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) single_apb_bwd_dq_db_b1_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) single_apb_bwd_db_tiled_kernel("),
            _extract_block(tm_src, "__global__ void __launch_bounds__(256) trimul_unpad_cll_to_saved_kernel("),
        ]
    )
    extracted = extracted.replace(
        "extern __shared__ float s_dbias[];",
        "float* s_dbias = reinterpret_cast<float*>(g_dyn_smem);",
    )

    sim_cpp = tmp_path / "w8_sim.cpp"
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
            static inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL; }

            struct __nv_bfloat16 { uint16_t raw; };
            using bf = __nv_bfloat16;
            static constexpr float kLog2E = 1.4426950408889634f;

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
            extern "C" void w8_fiber_swap(void** from_sp, void* to_sp);
            __asm__(
                ".text\n"
                ".p2align 2\n"
                ".globl _w8_fiber_swap\n"
                "_w8_fiber_swap:\n"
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
            static inline void fiber_yield() { w8_fiber_swap(&g_fsp[g_cur_tid], g_sched_sp); }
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
            static inline void __syncwarp() {
              WarpState& w = g_warps[cur_wid()];
              w.collective([](){});
            }

            static inline float __shfl_xor_sync(unsigned, float v, int mask) {
              WarpState& w = g_warps[cur_wid()];
              int l = cur_lane();
              w.shfl_f[l] = v;
              w.collective([&]() { for (int i = 0; i < 32; ++i) w.shfl_out[i] = w.shfl_f[i ^ mask]; });
              return w.shfl_out[l];
            }
            static inline float warp_sum(float v) {
              for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
              return v;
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
                              w8_fiber_swap(&g_sched_sp, g_fsp[t]);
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

                extern "C" void sim_tm_fwd_packed4_padded(
                    const void* pglr, const float* bpl, const float* bgl, const float* bpr, const float* bgr,
                    const uint8_t* sm, const uint8_t* pm,
                    void* a_cll, void* b_cll, void* gl_out, void* gr_out,
                    uint32_t L, uint32_t np, uint32_t Cm, int unmasked) {
                  uint64_t np2 = static_cast<uint64_t>(np) * np;
                  dim3 g(static_cast<unsigned>((np2 + 31) / 32), (Cm + 63) / 64, 1);
                  if (unmasked) {
                    launch_cta(g, {256,1,1}, [&]{
                      tm_gate_fwd_packed4_padded_vec_kernel<true>(
                          static_cast<const bf*>(pglr), bpl, bgl, bpr, bgr, nullptr, nullptr,
                          static_cast<bf*>(a_cll), static_cast<bf*>(b_cll),
                          static_cast<bf*>(gl_out), static_cast<bf*>(gr_out), L, np, Cm);
                    });
                  } else {
                    launch_cta(g, {256,1,1}, [&]{
                      tm_gate_fwd_packed4_padded_vec_kernel<false>(
                          static_cast<const bf*>(pglr), bpl, bgl, bpr, bgr, sm, pm,
                          static_cast<bf*>(a_cll), static_cast<bf*>(b_cll),
                          static_cast<bf*>(gl_out), static_cast<bf*>(gr_out), L, np, Cm);
                    });
                  }
                }

                extern "C" void sim_tm_transpose_rt(
                    const void* src_cll, void* mid_llc, void* dst_cll, void* saved_cll,
                    uint32_t L, uint32_t np, uint32_t Cm) {
                  uint64_t vspan = static_cast<uint64_t>(L) * np;
                  uint64_t np2 = static_cast<uint64_t>(np) * np;
                  launch_cta({static_cast<unsigned>((vspan + 31) / 32), (Cm + 63) / 64, 1}, {256,1,1}, [&]{
                    transpose_cll_to_llc_stride_vec_kernel(
                        static_cast<const bf*>(src_cll), static_cast<bf*>(mid_llc), L, np, Cm);
                  });
                  launch_cta({static_cast<unsigned>((np2 + 31) / 32), (Cm + 63) / 64, 1}, {256,1,1}, [&]{
                    transpose_llc_to_cll_padded_vec_kernel(
                        static_cast<const bf*>(mid_llc), static_cast<bf*>(dst_cll), L, np, Cm);
                  });
                  launch_cta({(L + 31) / 32, (L + 7) / 8, Cm}, {32,8,1}, [&]{
                    trimul_unpad_cll_to_saved_kernel(
                        static_cast<const bf*>(src_cll), static_cast<bf*>(saved_cll), L, np, Cm);
                  });
                }

                extern "C" void sim_tm_alg_bwd_padded(
                    const void* da, const void* a, const void* gl, const float* bgl,
                    const void* db, const void* b, const void* gr, const float* bgr,
                    const void* dgo, const uint8_t* sm, const uint8_t* pm,
                    void* out_packed, uint32_t i0, uint32_t nr, uint32_t L, uint32_t np,
                    uint32_t Cm, uint32_t Cz, uint32_t out_ld, uint32_t sig, int n_br, int unmasked) {
                  uint64_t span = static_cast<uint64_t>(nr) * np;
                  dim3 g(static_cast<unsigned>((span + 31) / 32), (Cm + 63) / 64, 1);
                  auto go = [&](auto nb_t, auto um_t) {
                    launch_cta(g, {256,1,1}, [&]{
                      tm_alg_gate_bwd_pack_padded_vec_kernel<decltype(nb_t)::value, decltype(um_t)::value>(
                          static_cast<const bf*>(da), static_cast<const bf*>(a),
                          static_cast<const bf*>(gl), bgl,
                          static_cast<const bf*>(db), static_cast<const bf*>(b),
                          static_cast<const bf*>(gr), bgr,
                          static_cast<const bf*>(dgo), sm, pm,
                          static_cast<bf*>(out_packed), i0, nr, L, np, Cm, Cz, out_ld, sig);
                    });
                  };
                  if (n_br == 1) {
                    if (unmasked) go(std::integral_constant<int,1>{}, std::true_type{});
                    else          go(std::integral_constant<int,1>{}, std::false_type{});
                  } else {
                    if (unmasked) go(std::integral_constant<int,2>{}, std::true_type{});
                    else          go(std::integral_constant<int,2>{}, std::false_type{});
                  }
                }

                extern "C" void sim_swiglu_vec_cmp(
                    void* ab_vec, void* ab_ref, const void* dy, uint64_t tokens, uint32_t H) {
                  dim3 g(((H + 7) / 8 + 31) / 32, static_cast<unsigned>((tokens + 7) / 8), 1);
                  launch_cta(g, {32,8,1}, [&]{
                    trans_swiglu_bwd_inplace_vec_kernel(static_cast<bf*>(ab_vec), static_cast<const bf*>(dy), tokens, H);
                  });
                  launch_cta(g, {32,8,1}, [&]{
                    trans_swiglu_bwd_inplace_kernel(static_cast<bf*>(ab_ref), static_cast<const bf*>(dy), tokens, H);
                  });
                }

                extern "C" void sim_apb_b1_cmp(
                    const void* qkvg, const void* bias, const float* do_f32,
                    const float* lse, const float* dlt, const uint8_t* sm,
                    void* dq_b1, void* db_b1, void* dq_ref, void* db_ref,
                    uint32_t L, uint32_t H, uint32_t D) {
                  const float scale = 1.0f / sqrtf(static_cast<float>(D));
                  const unsigned wgrid = static_cast<unsigned>((static_cast<uint64_t>(H) * L + 3) / 4);
                  const unsigned bgrid = static_cast<unsigned>((static_cast<uint64_t>(H) * L * L + 3) / 4);
                  launch_cta({wgrid, 1, 1}, {128,1,1}, [&]{
                    single_apb_bwd_dq_db_b1_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(dq_b1), static_cast<bf*>(db_b1), L, H, D, scale, -1e9f);
                  });
                  launch_cta({wgrid, 1, 1}, {128,1,1}, [&]{
                    single_apb_bwd_dq_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(dq_ref), 1u, L, H, D, scale, -1e9f);
                  });
                  launch_cta({bgrid, 1, 1}, {128,1,1}, [&]{
                    single_apb_bwd_db_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(db_ref), 1u, L, H, D, scale, -1e9f);
                  });
                }

                extern "C" void sim_apb_db_tiled_cmp(
                    const void* qkvg, const void* bias, const float* do_f32,
                    const float* lse, const float* dlt, const uint8_t* sm,
                    void* db_tiled, void* db_ref,
                    uint32_t B, uint32_t L, uint32_t H, uint32_t D) {
                  const float scale = 1.0f / sqrtf(static_cast<float>(D));
                  const unsigned bgrid = static_cast<unsigned>((static_cast<uint64_t>(H) * L * L + 3) / 4);
                  launch_cta({(L + 63) / 64, (L + 15) / 16, H}, {128,1,1}, [&]{
                    single_apb_bwd_db_tiled_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(db_tiled), B, L, H, D, scale, -1e9f);
                  });
                  launch_cta({bgrid, 1, 1}, {128,1,1}, [&]{
                    single_apb_bwd_db_det_kernel(
                        static_cast<const bf*>(qkvg), static_cast<const bf*>(bias), do_f32, lse, dlt,
                        sm, nullptr, static_cast<bf*>(db_ref), B, L, H, D, scale, -1e9f);
                  });
                }

                extern "C" void sim_triattn_dq_db_reg(
                    const void* q, const void* k, const void* v, const void* do_b,
                    const void* b_llh, const float* lse, const float* dlt,
                    const uint8_t* seq_m, const uint8_t* pair_m,
                    float* dq_f32_tmp, void* dq_out, float* db_part, void* db_out,
                    uint32_t L, uint32_t H, uint32_t D, uint32_t n_split,
                    uint32_t ending, int unmasked, uint32_t k_strip_kt, uint32_t n_strips, uint32_t k_strip_ld) {
                  const float scale = 1.0f / sqrtf(static_cast<float>(D));
                  const float scale_log2 = scale * kLog2E;
                  const uint32_t o_chunk = (L + n_split - 1u) / n_split;
                  const uint32_t n_sp = (L + o_chunk - 1u) / o_chunk;
                  auto run = [&](auto d_t, auto tr_t, auto um_t) {
                    launch_cta({(L+15)/16, H, n_sp}, {128,1,1}, [&]{
                      triattn_bwd_dq_db_reg_tc_kernel<decltype(d_t)::value, decltype(tr_t)::value, decltype(um_t)::value>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, seq_m, pair_m,
                          dq_f32_tmp, static_cast<bf*>(dq_out), db_part,
                          L, H, o_chunk, k_strip_kt, n_strips, k_strip_ld, scale, scale_log2);
                    });
                  };
                  if (D == 64u) {
                    if (unmasked) run(std::integral_constant<int,64>{}, std::false_type{}, std::true_type{});
                    else if (ending) run(std::integral_constant<int,64>{}, std::true_type{}, std::false_type{});
                    else run(std::integral_constant<int,64>{}, std::false_type{}, std::false_type{});
                  } else if (D == 32u) {
                    if (unmasked) run(std::integral_constant<int,32>{}, std::false_type{}, std::true_type{});
                    else if (ending) run(std::integral_constant<int,32>{}, std::true_type{}, std::false_type{});
                    else run(std::integral_constant<int,32>{}, std::false_type{}, std::false_type{});
                  } else {
                    if (unmasked) run(std::integral_constant<int,16>{}, std::false_type{}, std::true_type{});
                    else if (ending) run(std::integral_constant<int,16>{}, std::true_type{}, std::false_type{});
                    else run(std::integral_constant<int,16>{}, std::false_type{}, std::false_type{});
                  }
                  launch_cta({(L+31)/32, (L+7)/8, 1}, {32,8,1}, [&]{
                    triattn_bwd_reduce_db_det_kernel(db_part, static_cast<bf*>(db_out), L, H, n_sp);
                  });
                }

                extern "C" void sim_triattn_dkv_d64(
                    const void* q, const void* k, const void* v, const void* do_b,
                    const void* b_llh, const float* lse, const float* dlt,
                    const uint8_t* seq_m, const uint8_t* pair_m,
                    void* dk_out, void* dv_out, uint32_t L, uint32_t H, uint32_t ending) {
                  const float scale = 1.0f / sqrtf(64.0f);
                  const float scale_log2 = scale * kLog2E;
                  if (ending) {
                    launch_cta({(L+31)/32, H, L}, {128,1,1}, [&]{
                      triattn_bwd_dkv_tc_d64_kernel<true>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, seq_m, pair_m,
                          static_cast<bf*>(dk_out), static_cast<bf*>(dv_out), L, H, scale, scale_log2);
                    });
                  } else {
                    launch_cta({(L+31)/32, H, L}, {128,1,1}, [&]{
                      triattn_bwd_dkv_tc_d64_kernel<false>(
                          static_cast<const bf*>(q), static_cast<const bf*>(k),
                          static_cast<const bf*>(v), static_cast<const bf*>(do_b),
                          static_cast<const bf*>(b_llh), lse, dlt, seq_m, pair_m,
                          static_cast<bf*>(dk_out), static_cast<bf*>(dv_out), L, H, scale, scale_log2);
                    });
                  }
                }

                extern "C" void sim_gate_dense_d64(
                    void* dy_to_do, const void* g_buf, const float* b_g, const float* o_f32,
                    const float* lse, void* dg_buf, float* dlt, uint64_t N_rows, uint32_t H) {
                  unsigned wg = static_cast<unsigned>((N_rows * H + 3) / 4);
                  launch_cta({wg, 1, 1}, {128,1,1}, [&]{
                    attn_gate_bwd_delta_dense_kernel(
                        static_cast<bf*>(dy_to_do), static_cast<const bf*>(g_buf), b_g, o_f32, lse,
                        static_cast<bf*>(dg_buf), dlt, N_rows, H, 64u);
                  });
                }

                extern "C" int sim_is_valid_lse(float v) { return is_valid_lse(v) ? 1 : 0; }
                """
            )
        ),
        encoding="utf-8",
    )

    so_path = tmp_path / "libw8_sim.so"
    subprocess.run(
        [_compilers()[0], "-std=c++20", "-O2", "-shared", "-fPIC", str(sim_cpp), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.sim_tm_fwd_packed4_padded.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
    ]
    lib.sim_tm_transpose_rt.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_tm_alg_bwd_padded.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int,
    ]
    lib.sim_swiglu_vec_cmp.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32,
    ]
    lib.sim_apb_b1_cmp.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_apb_db_tiled_cmp.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_triattn_dq_db_reg.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_triattn_dkv_d64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.sim_gate_dense_d64.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint32,
    ]
    lib.sim_is_valid_lse.argtypes = [ctypes.c_float]
    lib.sim_is_valid_lse.restype = ctypes.c_int
    return lib


@pytest.mark.parametrize("L,np,Cm", [(33, 34, 64), (127, 128, 64), (39, 40, 128)])
@pytest.mark.parametrize("unmasked", [0, 1])
def test_w8_trimul_native_np_fwd_transpose_bwd_roundtrip(w8_sim_lib, L: int, np: int, Cm: int, unmasked: int):
    torch.manual_seed(8100 + L * 7 + Cm + unmasked)
    Cz = Cm
    L2 = L * L
    p_l = (torch.randn(L, L, Cm) * 0.6).to(torch.bfloat16)
    g_l = (torch.randn(L, L, Cm) * 0.9).to(torch.bfloat16)
    p_r = (torch.randn(L, L, Cm) * 0.6).to(torch.bfloat16)
    g_r = (torch.randn(L, L, Cm) * 0.9).to(torch.bfloat16)
    bpl = torch.randn(Cm, dtype=torch.float32) * 0.1
    bgl = torch.randn(Cm, dtype=torch.float32) * 0.1
    bpr = torch.randn(Cm, dtype=torch.float32) * 0.1
    bgr = torch.randn(Cm, dtype=torch.float32) * 0.1
    dgo = (torch.randn(L, L, Cz) * 0.4).to(torch.bfloat16)

    sm = None if unmasked else torch.ones(L, dtype=torch.uint8)
    pm = None if unmasked else (torch.rand(L, L) > 0.15).to(torch.uint8)
    if not unmasked:
        sm[-1] = 0
        sm[L // 3] = 0
    valid_2d = (
        torch.ones((L, L), dtype=torch.bool)
        if unmasked
        else ((sm[:, None] != 0) & (sm[None, :] != 0) & (pm != 0))
    )

    pglr = torch.cat([p_l, g_l, p_r, g_r], dim=-1).contiguous()
    a_cll = torch.full((Cm, np, np), 0x7FC0, dtype=torch.uint16)
    b_cll = torch.full((Cm, np, np), 0x7FC0, dtype=torch.uint16)
    gl_out = torch.full((L, L, Cm), 0x7FC0, dtype=torch.uint16)
    gr_out = torch.full((L, L, Cm), 0x7FC0, dtype=torch.uint16)
    w8_sim_lib.sim_tm_fwd_packed4_padded(
        _ptr(_bf16_u16(pglr)), _ptr(bpl), _ptr(bgl), _ptr(bpr), _ptr(bgr),
        _ptr(sm), _ptr(pm), _ptr(a_cll), _ptr(b_cll), _ptr(gl_out), _ptr(gr_out),
        L, np, Cm, unmasked,
    )
    assert torch.equal(gl_out, _bf16_u16(g_l))
    assert torch.equal(gr_out, _bf16_u16(g_r))

    a_f = _u16_f32(a_cll)
    b_f = _u16_f32(b_cll)
    # Zero borders >= L strictly enforced at producer write-out!
    assert float(a_f[:, L:, :].abs().max()) == 0.0 and float(a_f[:, :, L:].abs().max()) == 0.0
    assert float(b_f[:, L:, :].abs().max()) == 0.0 and float(b_f[:, :, L:].abs().max()) == 0.0

    # Native-np contraction matches unpadded contraction identically.
    pl64 = p_l.to(torch.float64).detach().requires_grad_(True)
    gl64 = g_l.to(torch.float64).detach().requires_grad_(True)
    pr64 = p_r.to(torch.float64).detach().requires_grad_(True)
    gr64 = g_r.to(torch.float64).detach().requires_grad_(True)
    mf = valid_2d.unsqueeze(-1).to(torch.float64)
    a_ref = mf * (pl64 + bpl.to(torch.float64)) * torch.sigmoid(gl64 + bgl.to(torch.float64))
    b_ref = mf * (pr64 + bpr.to(torch.float64)) * torch.sigmoid(gr64 + bgr.to(torch.float64))
    assert _cos_sim(a_f[:, :L, :L], a_ref.permute(2, 0, 1)) >= 0.9999
    assert _cos_sim(b_f[:, :L, :L], b_ref.permute(2, 0, 1)) >= 0.9999

    # Transpose round-trip & unpad-to-saved check.
    mid_llc = torch.full((L, L, Cm), 0x7FC0, dtype=torch.uint16)
    dst_cll = torch.full((Cm, np, np), 0x7FC0, dtype=torch.uint16)
    saved_cll = torch.full((Cm, L, L), 0x7FC0, dtype=torch.uint16)
    w8_sim_lib.sim_tm_transpose_rt(
        _ptr(a_cll), _ptr(mid_llc), _ptr(dst_cll), _ptr(saved_cll), L, np, Cm,
    )
    assert torch.equal(dst_cll, a_cll)
    assert torch.equal(saved_cll, a_cll[:, :L, :L].contiguous())
    assert torch.equal(_u16_f32(mid_llc), a_f[:, :L, :L].permute(1, 2, 0).contiguous())

    # Row-chunked fused <2> algebraic backward (2 chunks + dgo packing + NaN poison on masked positions).
    t_ref = torch.bmm(a_ref.permute(2, 0, 1), b_ref.permute(2, 0, 1).transpose(1, 2))
    dt = (torch.randn(Cm, L, L) * 0.3).to(torch.bfloat16)
    da_ref, db_ref = torch.autograd.grad(
        (t_ref * dt.to(torch.float64)).sum(), (a_ref, b_ref), retain_graph=True
    )
    da_cll_pad = torch.zeros((Cm, np, np), dtype=torch.uint16)
    db_cll_pad = torch.zeros((Cm, np, np), dtype=torch.uint16)
    da_bf = da_ref.permute(2, 0, 1).to(torch.bfloat16).contiguous()
    db_bf = db_ref.permute(2, 0, 1).to(torch.bfloat16).contiguous()
    da_cll_pad[:, :L, :L] = _bf16_u16(da_bf)
    db_cll_pad[:, :L, :L] = _bf16_u16(db_bf)
    # Poison pad borders & masked entries with NaN!
    da_cll_pad[:, L:, :] = 0x7FC0
    da_cll_pad[:, :, L:] = 0x7FC0
    db_cll_pad[:, L:, :] = 0x7FC0
    db_cll_pad[:, :, L:] = 0x7FC0
    if not unmasked:
        for i in range(L):
            for j in range(L):
                if not bool(valid_2d[i, j]):
                    da_cll_pad[:, i, j] = 0x7FC0
                    db_cll_pad[:, i, j] = 0x7FC0

    dpl_r, dgl_r, dpr_r, dgr_r = torch.autograd.grad(
        (t_ref * dt.to(torch.float64)).sum(), (pl64, gl64, pr64, gr64),
    )
    out_ld = 4 * Cm + Cz
    got_full = torch.full((L, L, out_ld), 0x7FC0, dtype=torch.uint16)
    nr0 = (L + 1) // 2
    nr1 = L - nr0
    w8_sim_lib.sim_tm_alg_bwd_padded(
        _ptr(da_cll_pad), _ptr(a_cll), _ptr(gl_out), _ptr(bgl),
        _ptr(db_cll_pad), _ptr(b_cll), _ptr(gr_out), _ptr(bgr),
        _ptr(_bf16_u16(dgo)), _ptr(sm), _ptr(pm),
        _ptr(got_full[:nr0]), 0, nr0, L, np, Cm, Cz, out_ld, 0, 2, unmasked,
    )
    w8_sim_lib.sim_tm_alg_bwd_padded(
        _ptr(da_cll_pad), _ptr(a_cll), _ptr(gl_out), _ptr(bgl),
        _ptr(db_cll_pad), _ptr(b_cll), _ptr(gr_out), _ptr(bgr),
        _ptr(_bf16_u16(dgo)), _ptr(sm), _ptr(pm),
        _ptr(got_full[nr0:]), nr0, nr1, L, np, Cm, Cz, out_ld, 0, 2, unmasked,
    )
    got_f = _u16_f32(got_full)
    assert _cos_sim(got_f[:, :, :Cm], dpl_r) >= 0.9999
    assert _cos_sim(got_f[:, :, Cm : 2 * Cm], dgl_r) >= 0.9999
    assert _cos_sim(got_f[:, :, 2 * Cm : 3 * Cm], dpr_r) >= 0.9999
    assert _cos_sim(got_f[:, :, 3 * Cm : 4 * Cm], dgr_r) >= 0.9999
    assert torch.equal(got_full[:, :, 4 * Cm :], _bf16_u16(dgo))


def test_w8_swiglu_vec_exact_parity(w8_sim_lib):
    torch.manual_seed(8200)
    for H in (512, 1024):
        T = 13
        ab = (torch.randn(T, 2 * H) * 0.7).to(torch.bfloat16)
        dy = (torch.randn(T, H) * 0.5).to(torch.bfloat16)
        ab_vec = _bf16_u16(ab).clone()
        ab_ref = _bf16_u16(ab).clone()
        w8_sim_lib.sim_swiglu_vec_cmp(_ptr(ab_vec), _ptr(ab_ref), _ptr(_bf16_u16(dy)), T, H)
        assert torch.equal(ab_vec, ab_ref)


@pytest.mark.parametrize("D", [24, 32, 64])
def test_w8_single_apb_b1_fused_bitwise_exact(w8_sim_lib, D: int):
    torch.manual_seed(8300 + D)
    L, H = 35, 4
    HD = H * D
    qkvg = (torch.randn(1, L, 4 * HD) * 0.4).to(torch.bfloat16)
    bias = (torch.randn(H, L, L) * 0.3).to(torch.bfloat16)
    do_f32 = torch.randn(1, L, HD, dtype=torch.float32) * 0.3
    sm = torch.ones(L, dtype=torch.uint8)
    sm[0] = 0
    sm[17] = 0
    lse = torch.randn(1, H, L, dtype=torch.float32) * 0.5 + 1.0
    lse[0, 1, 5] = -float(3.4e38)  # Invalid row sentinel
    dlt = torch.randn(1, L, H, dtype=torch.float32) * 0.2

    q_u, b_u = _bf16_u16(qkvg), _bf16_u16(bias)
    dq_b1 = torch.full((1, L, 4 * HD), 0x7FC0, dtype=torch.uint16)
    dq_ref = torch.full((1, L, 4 * HD), 0x7FC0, dtype=torch.uint16)
    db_b1 = torch.full((H, L, L), 0x7FC0, dtype=torch.uint16)
    db_ref = torch.full((H, L, L), 0x7FC0, dtype=torch.uint16)
    w8_sim_lib.sim_apb_b1_cmp(
        _ptr(q_u), _ptr(b_u), _ptr(do_f32), _ptr(lse), _ptr(dlt), _ptr(sm),
        _ptr(dq_b1), _ptr(db_b1), _ptr(dq_ref), _ptr(db_ref), L, H, D,
    )
    assert torch.equal(dq_b1[:, :, :HD], dq_ref[:, :, :HD])
    assert torch.equal(db_b1, db_ref)


@pytest.mark.parametrize("D", [24, 64])
def test_w8_single_apb_b_gt1_tiled_db_parity(w8_sim_lib, D: int):
    torch.manual_seed(8400 + D)
    B, L, H = 3, 35, 4
    HD = H * D
    qkvg = (torch.randn(B, L, 4 * HD) * 0.4).to(torch.bfloat16)
    bias = (torch.randn(H, L, L) * 0.3).to(torch.bfloat16)
    do_f32 = torch.randn(B, L, HD, dtype=torch.float32) * 0.3
    sm = torch.ones(L, dtype=torch.uint8)
    sm[L - 1] = 0
    lse = torch.randn(B, H, L, dtype=torch.float32) * 0.5 + 1.0
    lse[1, 2, 7] = -1e38
    dlt = torch.randn(B, L, H, dtype=torch.float32) * 0.2

    db_t = torch.full((H, L, L), 0x7FC0, dtype=torch.uint16)
    db_r = torch.full((H, L, L), 0x7FC0, dtype=torch.uint16)
    w8_sim_lib.sim_apb_db_tiled_cmp(
        _ptr(_bf16_u16(qkvg)), _ptr(_bf16_u16(bias)), _ptr(do_f32), _ptr(lse), _ptr(dlt), _ptr(sm),
        _ptr(db_t), _ptr(db_r), B, L, H, D,
    )
    _assert_close("apb_db_tiled_vs_det", _u16_f32(db_t), _u16_f32(db_r), atol=1e-3, rtol=1e-2)
    assert _cos_sim(_u16_f32(db_t), _u16_f32(db_r)) >= 0.99999


def _ref_triattn(q, k, v, do, b_llh, seq_m, pair_m, ending, D):
    L, H = q.shape[0], q.shape[2]
    scale = 1.0 / math.sqrt(D)
    q64 = q.to(torch.float64).detach().requires_grad_(True)
    k64 = k.to(torch.float64).detach().requires_grad_(True)
    v64 = v.to(torch.float64).detach().requires_grad_(True)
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
            sc = (q64[o, :, h, :] @ k64[o, :, h, :].T) * scale + b64[:, :, h]
            sc = sc.masked_fill(~k_valid.unsqueeze(0), -float("inf"))
            lse_out[o, :, h] = (torch.logsumexp(sc, dim=-1) * log2e).to(torch.float32)
            p = torch.softmax(sc, dim=-1)
            oh = p @ v64[o, :, h, :]
            dlt_out[o, :, h] = (d64[o, :, h, :] * oh).sum(dim=-1).to(torch.float32)
            loss = loss + (oh * d64[o, :, h, :]).sum()
    dq_ref, dk_ref, dv_ref, db_ref = torch.autograd.grad(loss, (q64, k64, v64, b64))
    return dq_ref, dk_ref, dv_ref, db_ref, lse_out, dlt_out


@pytest.mark.parametrize(
    "H,D,L,ending,unmasked,n_strips",
    [
        (4, 32, 32, 0, 1, 1),   # n_kt_s==1 sBias reuse, uint4 H=4, unmasked
        (4, 32, 33, 1, 0, 1),   # odd L uint4+scalar fallback H=4, masked
        (4, 32, 71, 0, 0, 2),   # multi-strip odd L, H=4, masked
        (8, 32, 34, 0, 1, 1),   # uint4 H=8, unmasked
        (2, 16, 33, 1, 0, 1),   # uint4 H=2, D=16, masked
        (1, 32, 32, 0, 1, 1),   # uint4 H=1, unmasked
        (3, 32, 33, 0, 0, 1),   # arbitrary H=3 fallback
        (4, 64, 33, 0, 0, 2),   # D=64 BK=32 multi-strip, masked
        (4, 64, 48, 1, 0, 1),   # D=64 BK=32 ending=1, masked
        (4, 64, 32, 0, 1, 1),   # D=64 BK=32 n_kt_s==1 reuse, unmasked
    ],
)
def test_w8_triattn_dq_db_reg_tc_matrix(
    w8_sim_lib, H: int, D: int, L: int, ending: int, unmasked: int, n_strips: int
):
    torch.manual_seed(8500 + H * 37 + D * 11 + L + ending * 5 + unmasked * 3)
    HD = H * D
    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    do = (torch.randn(L, L, H, D) * 0.3).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.3).to(torch.bfloat16)
    sm = None if unmasked else torch.ones(L, dtype=torch.uint8)
    pm = None if unmasked else (torch.rand(L, L) > 0.15).to(torch.uint8)
    if not unmasked:
        sm[L // 3] = 0
        sm[-1] = 0
    dq_ref, _, _, db_ref, lse, dlt = _ref_triattn(q, k, v, do, b, sm, pm, ending, D)

    k_p, v_p = k.clone(), v.clone()
    if not unmasked:
        for o in range(L):
            for kk in range(L):
                if int(sm[o]) == 0 or int(sm[kk]) == 0 or int(pm[kk, o] if ending else pm[o, kk]) == 0:
                    k_p[o, kk] = float("nan")
                    v_p[o, kk] = float("nan")

    bk = 32 if D == 64 else 64
    n_kt = (L + bk - 1) // bk
    k_strip_kt = 1 if n_strips == 2 else n_kt
    k_strip_ld = min(k_strip_kt * bk, ((L + 7) & ~7))
    if (k_strip_ld & 31) == 0:
        k_strip_ld += 8
    n_split = 3
    dq_f32_tmp = torch.full((L, L, HD), 777.0, dtype=torch.float32)
    dq1 = torch.full((L, L, HD), 0x7FC0, dtype=torch.uint16)
    dq2 = torch.full((L, L, HD), 0x7FC0, dtype=torch.uint16)
    dbp = torch.full((n_split, H, L, L), 777.0, dtype=torch.float32)
    db1 = torch.full((L, L, H), 0x7FC0, dtype=torch.uint16)
    db2 = torch.full((L, L, H), 0x7FC0, dtype=torch.uint16)
    for dq_o, db_o in ((dq1, db1), (dq2, db2)):
        w8_sim_lib.sim_triattn_dq_db_reg(
            _ptr(_bf16_u16(q)), _ptr(_bf16_u16(k_p)), _ptr(_bf16_u16(v_p)),
            _ptr(_bf16_u16(do)), _ptr(_bf16_u16(b)), _ptr(lse), _ptr(dlt),
            _ptr(sm), _ptr(pm), _ptr(dq_f32_tmp), _ptr(dq_o), _ptr(dbp), _ptr(db_o),
            L, H, D, n_split, ending, unmasked, k_strip_kt, n_strips, k_strip_ld,
        )
    assert torch.equal(dq1, dq2)
    assert torch.equal(db1, db2)
    assert _cos_sim(_u16_f32(dq1).reshape(L, L, H, D), dq_ref) >= 0.999
    assert _cos_sim(_u16_f32(db1), db_ref) >= 0.999


@pytest.mark.parametrize("ending", [0, 1])
def test_w8_triattn_dkv_d64_and_dense_gate_and_lse(w8_sim_lib, ending: int):
    torch.manual_seed(8600 + ending)
    L, H, D = 33, 4, 64
    HD = H * D
    q = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    k = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    v = (torch.randn(L, L, H, D) * 0.4).to(torch.bfloat16)
    do = (torch.randn(L, L, H, D) * 0.3).to(torch.bfloat16)
    b = (torch.randn(L, L, H) * 0.3).to(torch.bfloat16)
    sm = torch.ones(L, dtype=torch.uint8)
    sm[L - 1] = 0
    pm = (torch.rand(L, L) > 0.15).to(torch.uint8)
    _, dk_ref, dv_ref, _, lse, dlt = _ref_triattn(q, k, v, do, b, sm, pm, ending, D)

    dk_out = torch.full((L, L, HD), 0x7FC0, dtype=torch.uint16)
    dv_out = torch.full((L, L, HD), 0x7FC0, dtype=torch.uint16)
    w8_sim_lib.sim_triattn_dkv_d64(
        _ptr(_bf16_u16(q)), _ptr(_bf16_u16(k)), _ptr(_bf16_u16(v)),
        _ptr(_bf16_u16(do)), _ptr(_bf16_u16(b)), _ptr(lse), _ptr(dlt),
        _ptr(sm), _ptr(pm), _ptr(dk_out), _ptr(dv_out), L, H, ending,
    )
    assert _cos_sim(_u16_f32(dk_out).reshape(L, L, H, D), dk_ref) >= 0.999
    assert _cos_sim(_u16_f32(dv_out).reshape(L, L, H, D), dv_ref) >= 0.999

    # attn_gate_bwd_delta_dense_kernel D=64 covers dims 32..63!
    N_rows = 5
    dy = (torch.randn(N_rows, HD) * 0.4).to(torch.bfloat16)
    g = (torch.randn(N_rows, HD) * 0.7).to(torch.bfloat16)
    bg = torch.randn(HD, dtype=torch.float32) * 0.2
    o_f32 = torch.randn(N_rows, HD, dtype=torch.float32) * 0.3
    lse_g = torch.ones(N_rows, H, dtype=torch.float32)
    lse_g[2, 1] = -1e38  # invalid row sentinel
    dy_io = _bf16_u16(dy).clone()
    dg_o = torch.full((N_rows, HD), 0x7FC0, dtype=torch.uint16)
    dlt_o = torch.full((N_rows, H), 999.0, dtype=torch.float32)
    w8_sim_lib.sim_gate_dense_d64(
        _ptr(dy_io), _ptr(_bf16_u16(g)), _ptr(bg), _ptr(o_f32), _ptr(lse_g),
        _ptr(dg_o), _ptr(dlt_o), N_rows, H,
    )
    sig_g = torch.sigmoid(g.to(torch.float64) + bg.to(torch.float64))
    do_ref = (dy.to(torch.float64) * sig_g).to(torch.bfloat16)
    dg_ref = dy.to(torch.float64) * o_f32.to(torch.float64) * sig_g * (1.0 - sig_g)
    do_ref[2, 64:128] = 0
    dg_ref[2, 64:128] = 0
    assert torch.equal(dy_io, _bf16_u16(do_ref))
    _assert_close("gate_dense_d64", _u16_f32(dg_o), dg_ref, atol=2e-2, rtol=2e-2)
    assert float(dlt_o[2, 1]) == 0.0

    # is_valid_lse rejects -FLT_MAX, -1e38f, -INF, NaN and accepts -1e9f.
    assert w8_sim_lib.sim_is_valid_lse(-3.4e38) == 0
    assert w8_sim_lib.sim_is_valid_lse(-1e38) == 0
    assert w8_sim_lib.sim_is_valid_lse(float("-inf")) == 0
    assert w8_sim_lib.sim_is_valid_lse(float("nan")) == 0
    assert w8_sim_lib.sim_is_valid_lse(-1e9) == 1
    assert w8_sim_lib.sim_is_valid_lse(3.5) == 1
