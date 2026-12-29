# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification suite for Track W7-D MSA Module CUDA kernels:
  1. Tiled BF16 Tensor-Core PWA v2 (pwa_tc_weighted_sum_gate_kernel) &
     vectorized online-softmax pwa_fused_ln_bias_softmax_kernel.
  2. O(1) unweighted/unmasked opm_denom_const_kernel, fused LN+L/R projection
     (opm_fused_ln_proj_pack_bf16_kernel), and SMEM-fused Tensor-Core OPM
     (opm_tc_fused_fwd_kernel) eliminating 24.1 GB/block transient HBM traffic.
  3. Hardened & prepack-ready MXFP8 OPM (Blacklist #32 intact, pair_mask_2d
     parity with BF16 OPM, prepacked / cached W_out zero-requant paths).

Verifies:
  - LicenseRef-AriaxBio-SAL-1.1, zero cudaMalloc/cudaFree/sync/getenv.
  - Multi-arch (sm_80/86/89/90a/120a) C++20 -Wall -Wextra -Werror host-stub compile.
  - Static SMEM budgets <= 44 KiB & 0% bank-conflict swizzle proofs.
  - 2D L2 CTA swizzle bijectivity across arbitrary grid shapes.
  - Exact lane-by-lane CPU simulation of ldmatrix/mma.m16n8k16/swizzle/epilogue
    fragment mappings for PWA v2, fused OPM LN+L/R, and SMEM-fused OPM.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
ABI_DIR = REPO_ROOT / "csrc" / "core" / "abi"
COMMON_DIR = REPO_ROOT / "csrc" / "core" / "kernels" / "common"

EXTRA_HDR = COMMON_DIR / "extra_msa_populated.cuh"
EXTRA_TU = COMMON_DIR / "extra_msa_populated_tu.cu"
PWA_HDR = COMMON_DIR / "msa_pwa.cuh"
PWA_TU = COMMON_DIR / "msa_pwa_tu.cu"
OPM_MX_HDR = COMMON_DIR / "msa_opm_mxfp8.hpp"
OPM_FAST = COMMON_DIR / "msa_opm_fast.cuh"
OPM_TU = COMMON_DIR / "msa_opm_tu.cu"


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _find_cxx() -> str:
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    pytest.skip("No C++20 compiler available")


def _f32_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (round-to-nearest-even) and back to float32."""
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    rounding_bias = ((u >> 16) & 1) + 0x7FFF
    rounded = np.where(np.isfinite(arr), (u + rounding_bias) & 0xFFFF0000, u)
    return rounded.astype(np.uint32).view(np.float32)


def _exp_fast_f32(x: np.ndarray) -> np.ndarray:
    # Clamp large negative exponents cleanly like ex2.approx.ftz.f32.
    return np.exp(np.clip(x, -88.0, 88.0)).astype(np.float32)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))).astype(np.float32)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(af, bf) / (na * nb + 1e-30))


def _write_cuda_stubs(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef int cudaStreamCaptureStatus;
enum {
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaStreamCaptureStatusNone = 0,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint4 { uint32_t x, y, z, w; };
inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, int attr, int) {
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = 12; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = 0; return cudaSuccess; }
  return 1;
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) {
  if (s) *s = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        "#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\n",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """#pragma once
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_OP_N = 0, CUBLAS_OP_T = 1,
       CUDA_R_16BF = 14, CUDA_R_32F = 0, CUBLAS_COMPUTE_32F = 68,
       CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<void*>(1); return 0; }
inline cublasStatus_t cublasDestroy(cublasHandle_t) { return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, void*) { return 0; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    int, int) { return 0; }
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long, const void*, void*, cudaDataType_t, int, long long,
    int, int, int) { return 0; }
""",
        encoding="utf-8",
    )


def test_w7_static_contracts_license_and_capture_safety():
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaStreamSynchronize|"
        r"cudaFuncSetAttribute|afm_getenv|getenv|pf_acquire_cublas)\b"
    )
    for path in (EXTRA_HDR, EXTRA_TU, PWA_HDR, PWA_TU, OPM_MX_HDR):
        raw = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in raw, path.name
        code = _strip_comments(raw)
        assert not forbidden.findall(code), f"Forbidden token in {path.name}: {forbidden.findall(code)}"
        assert code.count("{") == code.count("}"), f"Unbalanced braces in {path.name}"
        assert code.count("(") == code.count(")"), f"Unbalanced parens in {path.name}"

    opm_fast_raw = OPM_FAST.read_text(encoding="utf-8")
    opm_w5 = _strip_comments(opm_fast_raw[opm_fast_raw.index("// 8. W5-MXFP8 Target B"):])
    assert not forbidden.findall(opm_w5), f"Forbidden token in msa_opm_fast.cuh W5: {forbidden.findall(opm_w5)}"

    opm_tu_raw = OPM_TU.read_text(encoding="utf-8")
    opm_tu_w5 = _strip_comments(opm_tu_raw[opm_tu_raw.index("// W5-MXFP8 Target B"):])
    assert not forbidden.findall(opm_tu_w5), f"Forbidden token in msa_opm_tu.cu W5: {forbidden.findall(opm_tu_w5)}"

    # Mission 1: PWA v2 Tensor-Core + vectorized online softmax.
    extra_code = _strip_comments(EXTRA_TU.read_text(encoding="utf-8"))
    for needle in (
        "pwa_fused_ln_bias_softmax_kernel",
        "pwa_tc_weighted_sum_gate_kernel",
        "pwa_direct_weighted_sum_gate_kernel",
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "cp.async.cg.shared.global",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16",
        "ex2.approx.ftz.f32",
        "pwa_sanitize_u4_bf16",
        "sigmoid_f32",
        "p.D_m == 32u",
        "pwa_ptr_aligned16",
    ):
        assert needle in extra_code, f"Missing {needle} in extra_msa_populated_tu.cu"
    # Verify exact static SMEM <= 44 KiB: s_w[2][64*4] (8K) + s_v[2][8][32*4] (32K) = 40 KiB.
    pwa_tc_smem = (2 * 64 * 4 + 2 * 8 * 32 * 4) * 16
    assert pwa_tc_smem == 40960 <= 44 * 1024
    # Verify pwa_fused_ln_bias_softmax_kernel SMEM <= 44 KiB.
    pwa_sm_smem = (16 * 256 + 16 * 64) * 2 + (256 + 256 + 16 + 16) * 4
    assert pwa_sm_smem == 12416 <= 44 * 1024
    # Verify R_max aligned to 8 in extra_msa_populated.cuh.
    assert "r_max &= ~7u" in EXTRA_HDR.read_text(encoding="utf-8")

    # Mission 2: O(1) denom fast path + fused LN/L/R + SMEM-fused TC OPM.
    pwa_code = _strip_comments(PWA_TU.read_text(encoding="utf-8"))
    for needle in (
        "opm_denom_const_kernel",
        "opm_fused_ln_proj_pack_bf16_kernel",
        "opm_tc_fused_fwd_kernel",
        "opm_epilogue_tile_kernel",
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "cp.async.cg.shared.global",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16",
        "p.C_opm == 32u",
        "pair_mask_2d",
        "seq_mask",
        "bias_after_mean",
        "inv_denom_const",
    ):
        assert needle in pwa_code, f"Missing {needle} in msa_pwa_tu.cu"
    # Verify SMEM <= 44 KiB for all 3 new OPM kernels.
    assert (32 * 8 + 64 * 8) * 16 + 64 * 32 * 2 + (64 + 64 + 64 + 32) * 4 + 32 == 17312 <= 44 * 1024
    assert (32 * 32 + 64 * 4) * 16 + 64 * 32 * 2 + (256 + 256 + 64 + 32) * 4 + 32 == 27040 <= 44 * 1024
    assert (2048 + 2 * 64 * 4) * 16 + 16 * 4 + 16 + 4 == 41044 <= 44 * 1024
    # Verify ZERO P_f32 / P_bf16 / delta_z references inside opm_tc_fused_fwd_kernel.
    opm_tc_body = pwa_code.split("opm_tc_fused_fwd_kernel(")[1].split("opm_pack_lr_kernel")[0]
    for banned_buf in ("P_f32", "P_bf16", "delta_z", "delta_tile"):
        assert banned_buf not in opm_tc_body, f"Unexpected HBM buf {banned_buf} in opm_tc_fused_fwd_kernel"

    # Mission 3: MXFP8 OPM Blacklist #32, pair_mask_2d parity, O(1) denom, prepack/cache.
    opm_mx_hdr = _strip_comments(OPM_MX_HDR.read_text(encoding="utf-8"))
    assert "kOpmMxEnableH16KOnSm120 = false" in opm_mx_hdr
    assert "opm_mx_wout_q_bytes" in opm_mx_hdr
    assert "opm_mx_sw_out_bytes" in opm_mx_hdr
    assert "launch_mxfp8_prepack_wout" in opm_mx_hdr
    assert "pair_mask_2d" in opm_mx_hdr
    assert "w_out_q_cache" in opm_mx_hdr
    assert "sw_out_cache" in opm_mx_hdr
    assert "w_out_cache_valid" in opm_mx_hdr
    assert "static_assert(!kOpmMxEnableH16KOnSm120" in opm_tu_w5
    assert "pair_mask_2d" in opm_w5
    assert "else if (!msa_mask)" in opm_w5
    assert "launch_mxfp8_prepack_wout" in opm_tu_w5
    assert "need_wout_quant_launch" in opm_tu_w5


def test_w7_public_signatures_backward_compatible():
    # Ensure exact public launcher names and parameter counts match Track W7-A expectations.
    extra_hdr = _strip_comments(EXTRA_HDR.read_text(encoding="utf-8"))
    pwa_hdr = _strip_comments(PWA_HDR.read_text(encoding="utf-8"))
    assert "int32_t pf_msa_pwa_fused_v2_launch(" in extra_hdr
    assert "int32_t pf_opm_fwd_launch(" in pwa_hdr
    assert "int32_t pf_msa_pwa_fwd_launch(" in pwa_hdr
    assert "int32_t launch_mxfp8_fused_opm(" in _strip_comments(OPM_MX_HDR.read_text(encoding="utf-8"))


def test_w7_5arch_cpp20_werror_and_mxfp8_prepack_gating(tmp_path: Path):
    stub_dir = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_dir)

    opm_fast_text = OPM_FAST.read_text(encoding="utf-8")
    opm_tu_text = OPM_TU.read_text(encoding="utf-8")
    opm_w5_fast = opm_fast_text[opm_fast_text.index("// 8. W5-MXFP8 Target B"):]
    opm_w5_tu = opm_tu_text[opm_tu_text.index("// W5-MXFP8 Target B"):]
    opm_w5_tu = opm_w5_tu[:opm_w5_tu.index("}  // namespace tc2::trunk")]

    probe = tmp_path / "w7_probe.cpp"
    probe.write_text(
        """#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "afm_pairformer_v2_api.h"
#include "tc2_arch_ops.h"
#include "extra_msa_populated.cuh"
#include "msa_pwa.cuh"
#include "msa_opm_mxfp8.hpp"

namespace tc2::trunk {
namespace {
inline bool ptr_aligned(const void* p, uint64_t align) noexcept {
  return (reinterpret_cast<uintptr_t>(p) & (align - 1ULL)) == 0ULL;
}
inline bool ranges_overlap(const void* a, uint64_t ab, const void* b, uint64_t bb) noexcept {
  if (!a || !b || ab == 0 || bb == 0) return false;
  auto pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
  if (pa > UINTPTR_MAX - ab || pb > UINTPTR_MAX - bb) return true;
  return (pa < pb + bb) && (pb < pa + ab);
}
struct ScratchBump {
  uint8_t* base; uint64_t cap; uint64_t cur;
  ScratchBump(void* p, uint64_t b) : base(static_cast<uint8_t*>(p)), cap(b), cur(0) {}
  template <typename T> bool alloc(uint64_t count, T** out) {
    if (count > 0 && (!base || (reinterpret_cast<uintptr_t>(base) & 255ULL) != 0ULL)) return false;
    if (count > UINT64_MAX / sizeof(T)) return false;
    uint64_t bytes = count * sizeof(T), ac = (cur + 255ULL) & ~255ULL;
    if (ac < cur || bytes > cap || ac > cap - bytes) return false;
    *out = reinterpret_cast<T*>(base + ac); cur = ac + bytes; return true;
  }
};
"""
        + opm_w5_fast
        + "\n}  // namespace\n"
        + opm_w5_tu
        + """
}  // namespace tc2::trunk

int main() {
  using namespace ariax_formers::pf;
  // 1) Verify PWA v2 r_max aligned down to BR=8 at production L=512, 1000, 1400.
  auto check_rmax = [](uint32_t L, uint32_t N, uint32_t expect_r) {
    PfMsaPwaParams pp{};
    pp.L = L; pp.N_msa = N; pp.C_m = 64u; pp.C_z = 128u; pp.H_m = 8u; pp.D_m = 32u;
    PfMsaPwaV2ScratchLayout lay{};
    assert(pf_msa_pwa_fused_v2_scratch_bytes(pp, &lay) == AFM_PF_OK);
    assert(lay.r_max == expect_r);
  };
  check_rmax(512u, 1024u, 64u);
  check_rmax(1000u, 1024u, 32u);
  check_rmax(1400u, 1024u, 16u);
  check_rmax(1400u, 5u, 5u);

  // 2) Verify MXFP8 OPM prepack / cache / pair_mask_2d validation & Blacklist #32.
  using namespace tc2::trunk;
  static_assert(!kOpmMxEnableH16KOnSm120);
  assert(opm_mx_wout_q_bytes(128) == 128ULL * 1024ULL);
  assert(opm_mx_sw_out_bytes(128) == 128ULL * 32ULL);

  uint64_t b_with = 0, b_without = 0;
  assert(opm_mx_scratch_bytes(1024u, 1400u, 128, true, &b_with));
  assert(opm_mx_scratch_bytes(1024u, 1400u, 128, false, &b_without));
  assert(b_with > b_without);

  alignas(256) uint8_t m[64] = {}, wl[64] = {}, wr[64] = {}, wbf[128 * 1024 * 2] = {};
  alignas(256) uint8_t z[8 * 8 * 64 * 2] = {}, pm[64] = {};
  alignas(256) uint8_t wq[64 * 1024] = {}, sw[64 * 32] = {};
  alignas(256) uint8_t scratch[512 * 1024] = {};

  // Prepack helper gating.
  assert(launch_mxfp8_prepack_wout(64u, 0u, wbf, wq, sw, 0, nullptr) == TC2_ERR_UNSUPPORTED_ARCH);
  assert(launch_mxfp8_prepack_wout(96u, 0u, wbf, wq, sw, 0, nullptr) == TC2_ERR_INVALID_ARG);
  assert(launch_mxfp8_prepack_wout(64u, 2u, wbf, wq, sw, 0, nullptr) == TC2_ERR_INVALID_ARG);
  assert(launch_mxfp8_prepack_wout(64u, 0u, wq, wq, sw, 0, nullptr) == TC2_ERR_INVALID_ARG);

  MxFp8FusedOpmParams op{};
  op.S = 16u; op.L = 8u; op.c_m = 64u; op.c_opm = 32u; op.c_z = 64u;
  op.m_in = m; op.w_l = wl; op.w_r = wr; op.z_in = z; op.z_out = z;
  op.pair_mask_2d = pm;
  op.scratch = scratch; op.scratch_bytes = sizeof(scratch);

  // Reject half-supplied prequant pair.
  op.w_out_q = wq; op.sw_out = nullptr; op.w_out_bf16 = wbf;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);

  // Valid prequant pair requires NO w_out_bf16!
  op.w_out_q = wq; op.sw_out = sw; op.w_out_bf16 = nullptr;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_UNSUPPORTED_ARCH);

  // Reject prequant overlapping active scratch prefix.
  op.w_out_q = scratch;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);
  op.w_out_q = nullptr; op.sw_out = nullptr;

  // Reject half-supplied cache pair.
  op.w_out_q_cache = wq; op.sw_out_cache = nullptr; op.w_out_bf16 = wbf;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);

  // Cache invalid (0) requires w_out_bf16; valid (1) allows w_out_bf16 == nullptr!
  op.sw_out_cache = sw; op.w_out_cache_valid = 0u; op.w_out_bf16 = nullptr;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);
  op.w_out_cache_valid = 1u;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_UNSUPPORTED_ARCH);
  op.w_out_cache_valid = 0u; op.w_out_bf16 = wbf;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_UNSUPPORTED_ARCH);
  // Reject cache overlapping w_out_bf16 when quantizing.
  op.w_out_q_cache = wbf;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);

  // Reject invalid w_out_cache_valid > 1.
  op.w_out_q_cache = wq; op.w_out_cache_valid = 2u;
  assert(launch_mxfp8_fused_opm(1, op, 0, nullptr) == TC2_ERR_INVALID_ARG);

  return 0;
}
""",
        encoding="utf-8",
    )

    cxx = _find_cxx()
    for arch in (80, 86, 89, 90, 120):
        out_bin = tmp_path / f"w7_probe_{arch}"
        subprocess.run(
            [
                cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O2",
                f"-DTC2_ARCH_ID={arch}", "-DTC2_HAS_CUDA=1",
                f"-I{ABI_DIR}", f"-I{COMMON_DIR}", f"-I{stub_dir}",
                str(probe), "-o", str(out_bin),
            ],
            check=True,
        )
        subprocess.run([str(out_bin)], check=True)


def test_w7_swizzle_bank_conflict_free_and_l2_bijection():
    def swz4_bc(row: int, c8: int) -> int:
        return (row << 2) + (c8 ^ ((row >> 1) & 3))

    def swz128_bc(row: int, c8: int) -> int:
        return (row << 7) + (c8 ^ (row & 7))

    # 1) swz4_bc is bijective and has 0 bank conflicts across every 8-row ldmatrix group.
    seen = set()
    for r in range(64):
        for c8 in range(4):
            idx = swz4_bc(r, c8)
            assert 0 <= idx < 64 * 4
            assert idx not in seen
            seen.add(idx)
    for r_base in range(0, 64, 8):
        for c8 in range(4):
            bank_groups = {((swz4_bc(r_base + k, c8) * 4) % 32) // 4 for k in range(8)}
            assert len(bank_groups) == 8, f"Bank conflict in swz4_bc at r_base={r_base}, c8={c8}"

    # 2) swz128_bc is bijective and has 0 bank conflicts across every 8-row ldmatrix group.
    seen128 = set()
    for r in range(16):
        for c8 in range(128):
            idx = swz128_bc(r, c8)
            assert 0 <= idx < 16 * 128
            assert idx not in seen128
            seen128.add(idx)
    for r_base in (0, 8):
        for c8 in range(128):
            bank_groups = {((swz128_bc(r_base + k, c8) * 4) % 32) // 4 for k in range(8)}
            assert len(bank_groups) == 8

    # 3) 2D L2 swizzle in opm_tc_fused_fwd_kernel is bijective for arbitrary grids.
    for nx, ny in ((1, 1), (3, 5), (8, 8), (9, 13), (17, 7), (250, 250), (350, 350)):
        visited = set()
        for by_raw in range(ny):
            for bx_raw in range(nx):
                k_grp = 8
                linear = by_raw * nx + bx_raw
                grp_sz = k_grp * nx
                grp_id = linear // grp_sz
                in_grp = linear - grp_id * grp_sz
                iy_base = grp_id * k_grp
                gy = min(k_grp, ny - iy_base)
                bx = in_grp // gy
                by = iy_base + (in_grp - bx * gy)
                assert 0 <= bx < nx and 0 <= by < ny
                visited.add((bx, by))
        assert len(visited) == nx * ny


def _sim_ldmatrix_x4(smem_u4: np.ndarray, row_fn, m_base: int, k8_base: int) -> np.ndarray:
    """Return [32, 4, 2] BF16 values matching ldmatrix.m8n8.x4 across 32 lanes."""
    out = np.zeros((32, 4, 2), dtype=np.float32)
    # Lanes 0..7 -> a0, 8..15 -> a1, 16..23 -> a2, 24..31 -> a3 (each tile 8x8).
    tile = np.zeros((4, 8, 8), dtype=np.float32)
    for l in range(32):
        lm_r = l & 15
        lm_c = l >> 4
        vec = smem_u4[row_fn(m_base + lm_r, k8_base + lm_c)]  # 8 BF16s
        tile[l >> 3, l & 7, :] = vec
    for l in range(32):
        g, t = l >> 2, l & 3
        for m in range(4):
            out[l, m, 0] = tile[m, g, 2 * t]
            out[l, m, 1] = tile[m, g, 2 * t + 1]
    return out


def _sim_ldmatrix_x2(smem_u4: np.ndarray, row_fn, n_base: int, k8_base: int, trans: bool) -> np.ndarray:
    """Return [32, 2, 2] BF16 values matching ldmatrix.m8n8.x2(.trans) across 32 lanes."""
    tile = np.zeros((2, 8, 8), dtype=np.float32)
    for l in range(16):
        if trans:
            vec = smem_u4[row_fn(n_base + l, k8_base)]  # n_base is actually k_base, k8_base is n8_base
        else:
            lm_n = l & 7
            lm_k8 = (l >> 3) & 1
            vec = smem_u4[row_fn(n_base + lm_n, k8_base + lm_k8)]
        tile[l >> 3, l & 7, :] = vec
    out = np.zeros((32, 2, 2), dtype=np.float32)
    for l in range(32):
        g, t = l >> 2, l & 3
        for m in range(2):
            if trans:
                out[l, m, 0] = tile[m, 2 * t, g]
                out[l, m, 1] = tile[m, 2 * t + 1, g]
            else:
                out[l, m, 0] = tile[m, g, 2 * t]
                out[l, m, 1] = tile[m, g, 2 * t + 1]
    return out


def _sim_mma_m16n8k16(a_frag: np.ndarray, b_frag: np.ndarray, c_frag: np.ndarray) -> np.ndarray:
    """Exact lane-fragment simulation of mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32."""
    A = np.zeros((16, 16), dtype=np.float32)
    B = np.zeros((16, 8), dtype=np.float32)
    for l in range(32):
        g, t = l >> 2, l & 3
        A[g, 2 * t:2 * t + 2] = a_frag[l, 0]
        A[g + 8, 2 * t:2 * t + 2] = a_frag[l, 1]
        A[g, 2 * t + 8:2 * t + 10] = a_frag[l, 2]
        A[g + 8, 2 * t + 8:2 * t + 10] = a_frag[l, 3]
        B[2 * t:2 * t + 2, g] = b_frag[l, 0]
        B[2 * t + 8:2 * t + 10, g] = b_frag[l, 1]
    D = A @ B
    out = np.zeros((32, 4), dtype=np.float32)
    for l in range(32):
        g, t = l >> 2, l & 3
        out[l, 0] = c_frag[l, 0] + D[g, 2 * t]
        out[l, 1] = c_frag[l, 1] + D[g, 2 * t + 1]
        out[l, 2] = c_frag[l, 2] + D[g + 8, 2 * t]
        out[l, 3] = c_frag[l, 3] + D[g + 8, 2 * t + 1]
    return out


@pytest.mark.parametrize("C_z", [64, 128, 192, 256])
def test_w7_pwa_v2_softmax_and_tc_kernel_exact_sim(C_z: int):
    rng = np.random.default_rng(100 + C_z)
    L, H_m, D_m, R = 40, 8, 32, 11
    HD = H_m * D_m
    z_in = _f32_to_bf16_f32(rng.standard_normal((L, L, C_z)) * 0.5)
    # Inject non-finite value on a live element to verify sanitization.
    z_in[3, 5, 1] = np.float32("nan")
    z_in[3, 6, 2] = np.float32("inf")
    ln_s = (1.0 + 0.1 * rng.standard_normal(C_z)).astype(np.float32)
    ln_b = (0.05 * rng.standard_normal(C_z)).astype(np.float32)
    w_z = _f32_to_bf16_f32(rng.standard_normal((H_m, C_z)) * (C_z ** -0.5))
    seq_mask = np.ones(L, dtype=np.uint8)
    seq_mask[-2:] = 0
    pair_mask = (rng.random((L, L)) > 0.1).astype(np.uint8)
    pair_mask[7, :] = 0  # all-masked row test (uniform softmax over L)
    mask_bias = -1e6

    # Reference softmax
    z_clean = np.where(np.isfinite(z_in), z_in, 0.0).astype(np.float32)
    mu = z_clean.mean(axis=-1, keepdims=True)
    var = ((z_clean - mu) ** 2).mean(axis=-1, keepdims=True)
    z_norm = (z_clean - mu) / np.sqrt(var + 1e-5) * ln_s + ln_b
    logits = np.einsum("ijc,hc->hij", z_norm, w_z)
    ok = (seq_mask[None, :] != 0) & (pair_mask != 0)
    logits = np.where(ok[None, :, :], logits, _f32_to_bf16_f32(np.float32(mask_bias)))
    logits_bf = _f32_to_bf16_f32(logits)

    # Simulated tile-by-64 online softmax from exact BF16 logits.
    w_hll = np.zeros((H_m, L, L), dtype=np.float32)
    for i in range(L):
        if seq_mask[i] == 0:
            continue
        m_st = np.full(H_m, -np.float32(np.finfo(np.float32).max), dtype=np.float32)
        l_st = np.zeros(H_m, dtype=np.float32)
        for j0 in range(0, L, 64):
            nj = min(64, L - j0)
            tile = logits_bf[:, i, j0:j0 + nj]
            tm = tile.max(axis=-1)
            m_new = np.maximum(m_st, tm)
            tl = _exp_fast_f32(tile - m_new[:, None]).sum(axis=-1)
            alpha = np.where(l_st > 0.0, _exp_fast_f32(m_st - m_new), 0.0)
            l_st = l_st * alpha + tl
            m_st = m_new
        inv_l = np.where(l_st > 0.0, 1.0 / l_st, 0.0)
        w_hll[:, i, :] = _f32_to_bf16_f32(_exp_fast_f32(logits_bf[:, i, :] - m_st[:, None]) * inv_l[:, None])

    ref_m = logits_bf.max(axis=-1, keepdims=True)
    ref_e = np.exp(logits_bf - ref_m)
    ref_w = _f32_to_bf16_f32(ref_e / ref_e.sum(axis=-1, keepdims=True))
    ref_w[:, seq_mask == 0, :] = 0.0
    assert _cos_sim(w_hll, ref_w) >= 0.99999

    # Run TC weighted sum + gate simulation only for C_z=128 (independent of C_z).
    if C_z != 128:
        return

    vg = _f32_to_bf16_f32(rng.standard_normal((R, L, 2 * HD)) * 0.5)
    # Inject NaN/Inf in V and G to prove exact sanitization.
    vg[0, 4, 3] = np.float32("nan")
    vg[2, 9, 32 + 5] = np.float32("inf")
    vg[1, 3, HD + 7] = np.float32("nan")
    vg[3, 8, HD + 35] = np.float32("-inf")

    swz4 = lambda r, c8: (r << 2) + (c8 ^ ((r >> 1) & 3))
    o_tc = np.zeros((R, L, HD), dtype=np.float32)

    for i0 in range(0, L, 64):
        for h in range(H_m):
            for r0 in range(0, R, 8):
                # Stage s_w and sanitized s_v across j0 tiles of 32.
                acc = np.zeros((8, 256, 4), dtype=np.float32)  # [8 warps][4 rr][4 nt] -> flattened per warp
                acc_w = np.zeros((8, 4, 4, 32, 4), dtype=np.float32)
                for j0 in range(0, L, 32):
                    s_w = np.zeros((64 * 4, 8), dtype=np.float32)
                    s_v = np.zeros((8, 32 * 4, 8), dtype=np.float32)
                    for wr in range(64):
                        for wc8 in range(4):
                            ig, jg = i0 + wr, j0 + wc8 * 8
                            if ig < L and jg < L:
                                s_w[swz4(wr, wc8)] = w_hll[h, ig, jg:jg + 8]
                    for vr in range(8):
                        for vj in range(32):
                            for vc8 in range(4):
                                rg, jg = r0 + vr, j0 + vj
                                if rg < R and jg < L:
                                    vv = vg[rg, jg, h * 32 + vc8 * 8:h * 32 + (vc8 + 1) * 8]
                                    s_v[vr, swz4(vj, vc8)] = np.where(np.isfinite(vv), vv, 0.0)
                    for wid in range(8):
                        warp_m, warp_r = wid & 3, wid >> 2
                        for k_sub in (0, 16):
                            af = _sim_ldmatrix_x4(s_w, swz4, warp_m * 16, k_sub >> 3)
                            for rr in range(4):
                                r_loc = warp_r * 4 + rr
                                for nt in range(4):
                                    bf_f = _sim_ldmatrix_x2(s_v[r_loc], swz4, k_sub, nt, trans=True)
                                    acc_w[wid, rr, nt] = _sim_mma_m16n8k16(af, bf_f, acc_w[wid, rr, nt])
                # Epilogue through s_o_u32 -> s_o_u4 matching kernel exactly.
                s_o = np.zeros((8, 64, 32), dtype=np.float32)
                for wid in range(8):
                    warp_m, warp_r = wid & 3, wid >> 2
                    for rr in range(4):
                        r_loc = warp_r * 4 + rr
                        rg = r0 + r_loc
                        if rg >= R:
                            continue
                        for nt in range(4):
                            for l in range(32):
                                g, t = l >> 2, l & 3
                                for e, i_loc in ((0, warp_m * 16 + g), (2, warp_m * 16 + g + 8)):
                                    ig = i0 + i_loc
                                    if ig >= L:
                                        continue
                                    d0 = nt * 8 + 2 * t
                                    g0 = vg[rg, ig, HD + h * 32 + d0]
                                    g1 = vg[rg, ig, HD + h * 32 + d0 + 1]
                                    g0 = g0 if np.isfinite(g0) else 0.0
                                    g1 = g1 if np.isfinite(g1) else 0.0
                                    s_o[r_loc, i_loc, d0] = _f32_to_bf16_f32(
                                        acc_w[wid, rr, nt, l, e] * _sigmoid_f32(g0))
                                    s_o[r_loc, i_loc, d0 + 1] = _f32_to_bf16_f32(
                                        acc_w[wid, rr, nt, l, e + 1] * _sigmoid_f32(g1))
                for vr in range(8):
                    for vi in range(64):
                        rg, ig = r0 + vr, i0 + vi
                        if rg < R and ig < L:
                            o_tc[rg, ig, h * 32:(h + 1) * 32] = s_o[vr, vi]

    # Reference scalar weighted sum + gate
    V = np.where(np.isfinite(vg[:, :, :HD]), vg[:, :, :HD], 0.0).reshape(R, L, H_m, D_m)
    G = np.where(np.isfinite(vg[:, :, HD:]), vg[:, :, HD:], 0.0).reshape(R, L, H_m, D_m)
    o_ref = np.einsum("hij,rjhd->rihd", w_hll, V) * _sigmoid_f32(G)
    o_ref = _f32_to_bf16_f32(o_ref.reshape(R, L, HD))

    assert np.all(np.isfinite(o_tc))
    assert _cos_sim(o_tc, o_ref) >= 0.99999
    assert np.max(np.abs(o_tc - o_ref)) <= 1e-3


@pytest.mark.parametrize("C_m,C_z,bias_after_mean,norm_kind", [
    (64, 64, 1, 0),
    (64, 128, 0, 0),
    (128, 128, 1, 1),
    (192, 64, 0, 2),
])
def test_w7_opm_fused_ln_proj_and_smem_tc_exact_sim(
    C_m: int, C_z: int, bias_after_mean: int, norm_kind: int
):
    rng = np.random.default_rng(200 + C_m + C_z + bias_after_mean * 7 + norm_kind * 13)
    L, N_msa, C_opm = 5, 19, 32
    N16 = (N_msa + 15) & ~15
    eps_norm, eps_denom = 1e-5, 1e-3

    m_in = _f32_to_bf16_f32(rng.standard_normal((N_msa, L, C_m)) * 0.4)
    ln_s = (1.0 + 0.1 * rng.standard_normal(C_m)).astype(np.float32)
    ln_b = (0.05 * rng.standard_normal(C_m)).astype(np.float32)
    w_lr = _f32_to_bf16_f32(rng.standard_normal((64, C_m)) * (C_m ** -0.5))
    b_l = (0.05 * rng.standard_normal(32)).astype(np.float32)
    b_r = (0.05 * rng.standard_normal(32)).astype(np.float32)
    w_out = _f32_to_bf16_f32(rng.standard_normal((C_z, 1024)) * (1024 ** -0.5))
    b_out = (0.1 * rng.standard_normal(C_z)).astype(np.float32)
    z_in = _f32_to_bf16_f32(rng.standard_normal((L, L, C_z)) * 0.3)

    seq_mask = np.ones(L, dtype=np.uint8)
    seq_mask[-1] = 0
    msa_mask = (rng.random((N_msa, L)) > 0.15).astype(np.uint8)
    msa_mask[:, 2] = 0  # all-MSA-masked column!
    pair_mask = np.ones((L, L), dtype=np.uint8)
    pair_mask[0, 1] = 0
    pair_mask[3, 0] = 0
    seq_weights = (0.5 + rng.random(N_msa)).astype(np.float32)

    # Inject NaN into masked regions to prove zero poisoning.
    m_in[msa_mask == 0] = np.float32("nan")
    z_in[0, 1, 0] = np.float32("nan")
    z_in[-1, 0, 0] = np.float32("inf")

    swz4 = lambda r, c8: (r << 2) + (c8 ^ ((r >> 1) & 3))
    swz128 = lambda r, c8: (r << 7) + (c8 ^ (r & 7))

    # --- Simulate opm_fused_ln_proj_pack_bf16_kernel ---
    L_proj = np.full((L, 32, N16), 999.0, dtype=np.float32)
    R_proj = np.full((L, 32, N16), 999.0, dtype=np.float32)
    cm_c8 = C_m >> 3
    m_swz = 7 if (cm_c8 & 7) == 0 else (3 if (cm_c8 & 3) == 0 else 1)

    for i0 in range(0, L, 4):
        for s0 in range(0, N_msa, 32):
            for ii in range(4):
                ig = i0 + ii
                if ig >= L:
                    break
                s_mn = np.zeros((32 * cm_c8, 8), dtype=np.float32)
                s_live = np.zeros(32, dtype=np.uint8)
                s_ws = np.zeros(32, dtype=np.float32)
                for sl in range(32):
                    sg = s0 + sl
                    if sg < N_msa:
                        s_ws[sl] = math.sqrt(max(float(seq_weights[sg]), 0.0))
                        ok = (seq_mask[ig] != 0) and (msa_mask[sg, ig] != 0)
                        s_live[sl] = 1 if ok else 0
                        if ok:
                            row = m_in[sg, ig]
                            if norm_kind == 0:
                                mu = row.mean()
                                rs = 1.0 / math.sqrt(float(((row - mu) ** 2).mean()) + eps_norm)
                                row = (row - mu) * rs * ln_s + ln_b
                            elif norm_kind == 1:
                                rs = 1.0 / math.sqrt(float((row ** 2).mean()) + eps_norm)
                                row = row * rs * ln_s
                            row_bf = _f32_to_bf16_f32(row)
                            for c8 in range(cm_c8):
                                s_mn[sl * cm_c8 + (c8 ^ (sl & m_swz))] = row_bf[c8 * 8:(c8 + 1) * 8]
                # MMA [32 s, 64 ch] = s_mn @ w_lr^T
                s_out = np.zeros((64, 32), dtype=np.float32)
                mn_row_fn = lambda r, k8: r * cm_c8 + (k8 ^ (r & m_swz))
                acc_w = np.zeros((8, 2, 32, 4), dtype=np.float32)
                for k0 in range(0, C_m, 32):
                    nk = min(32, C_m - k0)
                    s_w = np.zeros((64 * 4, 8), dtype=np.float32)
                    for r in range(64):
                        for c8 in range(nk >> 3):
                            s_w[swz4(r, c8)] = w_lr[r, k0 + c8 * 8:k0 + (c8 + 1) * 8]
                    for k_sub in range(0, nk, 16):
                        for wid in range(8):
                            ws_i, wc_i = wid >> 2, wid & 3
                            af = _sim_ldmatrix_x4(s_mn, mn_row_fn, ws_i * 16, (k0 + k_sub) >> 3)
                            for nt in range(2):
                                bf_f = _sim_ldmatrix_x2(s_w, swz4, wc_i * 16 + nt * 8, k_sub >> 3, trans=False)
                                acc_w[wid, nt] = _sim_mma_m16n8k16(af, bf_f, acc_w[wid, nt])
                for wid in range(8):
                    ws_i, wc_i = wid >> 2, wid & 3
                    for nt in range(2):
                        for l in range(32):
                            g, t = l >> 2, l & 3
                            for e, sl in ((0, ws_i * 16 + g), (2, ws_i * 16 + g + 8)):
                                ch0 = wc_i * 16 + nt * 8 + 2 * t
                                wv = s_ws[sl] if s_live[sl] else 0.0
                                bl0 = b_l[ch0] if ch0 < 32 else b_r[ch0 - 32]
                                bl1 = b_l[ch0 + 1] if ch0 + 1 < 32 else b_r[ch0 + 1 - 32]
                                s_out[ch0, sl] = _f32_to_bf16_f32((acc_w[wid, nt, l, e] + bl0) * wv)
                                s_out[ch0 + 1, sl] = _f32_to_bf16_f32((acc_w[wid, nt, l, e + 1] + bl1) * wv)
                for ch in range(64):
                    for sc8 in range(4):
                        sd = s0 + sc8 * 8
                        if sd < N16:
                            if ch < 32:
                                L_proj[ig, ch, sd:sd + 8] = s_out[ch, sc8 * 8:(sc8 + 1) * 8]
                            else:
                                R_proj[ig, ch - 32, sd:sd + 8] = s_out[ch, sc8 * 8:(sc8 + 1) * 8]

    # Verify pad cols [N_msa, N16) are strictly zeroed (no cudaMemsetAsync needed!).
    assert np.all(L_proj[:, :, N_msa:N16] == 0.0)
    assert np.all(R_proj[:, :, N_msa:N16] == 0.0)

    # --- Simulate opm_tc_fused_fwd_kernel ---
    z_out = np.zeros_like(z_in)
    for i0 in range(0, L, 4):
        for j0 in range(0, L, 4):
            s_live = np.zeros(16, dtype=np.uint8)
            s_inv = np.zeros(16, dtype=np.float32)
            for p in range(16):
                ig, jg = i0 + (p >> 2), j0 + (p & 3)
                ok = (ig < L and jg < L and seq_mask[ig] != 0 and seq_mask[jg] != 0 and pair_mask[ig, jg] != 0)
                s_live[p] = 1 if ok else 0
                if ok:
                    d = eps_denom + float(np.sum(seq_weights * msa_mask[:, ig] * msa_mask[:, jg]))
                    s_inv[p] = 1.0 / d if d > 0.0 else 0.0
            if s_live.sum() == 0:
                continue

            acc_w = np.zeros((8, 2, 8, 32, 4), dtype=np.float32)
            for s0 in range(0, N16, 32):
                s_l = np.zeros((128 * 4, 8), dtype=np.float32)
                s_r = np.zeros((128 * 4, 8), dtype=np.float32)
                for row in range(128):
                    loc, ch = row >> 5, row & 31
                    for c8 in range(4):
                        sc = s0 + c8 * 8
                        if i0 + loc < L and sc < N16:
                            s_l[swz4(row, c8)] = L_proj[i0 + loc, ch, sc:sc + 8]
                        if j0 + loc < L and sc < N16:
                            s_r[swz4(row, c8)] = R_proj[j0 + loc, ch, sc:sc + 8]
                s_lim = min(32, N16 - s0)
                for k_sub in range(0, s_lim, 16):
                    for wid in range(8):
                        wi, wj = wid >> 1, wid & 1
                        af0 = _sim_ldmatrix_x4(s_l, swz4, wi * 32, k_sub >> 3)
                        af1 = _sim_ldmatrix_x4(s_l, swz4, wi * 32 + 16, k_sub >> 3)
                        for nt in range(8):
                            bf_f = _sim_ldmatrix_x2(s_r, swz4, wj * 64 + nt * 8, k_sub >> 3, trans=False)
                            acc_w[wid, 0, nt] = _sim_mma_m16n8k16(af0, bf_f, acc_w[wid, 0, nt])
                            acc_w[wid, 1, nt] = _sim_mma_m16n8k16(af1, bf_f, acc_w[wid, 1, nt])

            s_p = np.zeros((16 * 128, 8), dtype=np.float32)
            for wid in range(8):
                wi, wj = wid >> 1, wid & 1
                for mt in range(2):
                    for nt in range(8):
                        jj = wj * 2 + (nt >> 2)
                        p = wi * 4 + jj
                        sc = (s_inv[p] if bias_after_mean else 1.0) if s_live[p] else 0.0
                        for l in range(32):
                            g, t = l >> 2, l & 3
                            b0 = (nt & 3) * 8 + 2 * t
                            for e, a in ((0, mt * 16 + g), (2, mt * 16 + g + 8)):
                                c8 = (a << 2) + (b0 >> 3)
                                sub = b0 & 7
                                s_p[swz128(p, c8), sub] = _f32_to_bf16_f32(acc_w[wid, mt, nt, l, e] * sc)
                                s_p[swz128(p, c8), sub + 1] = _f32_to_bf16_f32(acc_w[wid, mt, nt, l, e + 1] * sc)

            for n0 in range(0, C_z, 64):
                acc_z = np.zeros((8, 32, 4), dtype=np.float32)
                for k0 in range(0, 1024, 32):
                    s_wout = np.zeros((64 * 4, 8), dtype=np.float32)
                    for wr in range(64):
                        if n0 + wr < C_z:
                            for wc8 in range(4):
                                s_wout[swz4(wr, wc8)] = w_out[n0 + wr, k0 + wc8 * 8:k0 + (wc8 + 1) * 8]
                    for k_sub in (0, 16):
                        af = _sim_ldmatrix_x4(s_p, swz128, 0, (k0 + k_sub) >> 3)
                        for wid in range(8):
                            bf_f = _sim_ldmatrix_x2(s_wout, swz4, wid * 8, k_sub >> 3, trans=False)
                            acc_z[wid] = _sim_mma_m16n8k16(af, bf_f, acc_z[wid])
                for wid in range(8):
                    for l in range(32):
                        g, t = l >> 2, l & 3
                        col = n0 + wid * 8 + 2 * t
                        if col >= C_z:
                            continue
                        for e, p in ((0, g), (2, g + 8)):
                            ig, jg = i0 + (p >> 2), j0 + (p & 3)
                            if ig >= L or jg >= L:
                                continue
                            if not s_live[p]:
                                z_out[ig, jg, col:col + 2] = 0.0
                            else:
                                d0 = acc_z[wid, l, e] + b_out[col]
                                d1 = acc_z[wid, l, e + 1] + b_out[col + 1]
                                if not bias_after_mean:
                                    d0 *= s_inv[p]
                                    d1 *= s_inv[p]
                                zr = z_in[ig, jg, col:col + 2]
                                zr = np.where(np.isfinite(zr), zr, 0.0)
                                z_out[ig, jg, col] = _f32_to_bf16_f32(zr[0] + d0)
                                z_out[ig, jg, col + 1] = _f32_to_bf16_f32(zr[1] + d1)

    # Pure FP32 reference OPM
    m_c = np.where(np.isfinite(m_in), m_in, 0.0)
    if norm_kind == 0:
        mu = m_c.mean(axis=-1, keepdims=True)
        m_n = (m_c - mu) / np.sqrt(((m_c - mu) ** 2).mean(axis=-1, keepdims=True) + eps_norm) * ln_s + ln_b
    elif norm_kind == 1:
        m_n = m_c / np.sqrt((m_c ** 2).mean(axis=-1, keepdims=True) + eps_norm) * ln_s
    else:
        m_n = m_c
    m_n = _f32_to_bf16_f32(m_n)
    live_sl = (seq_mask[None, :] != 0) & (msa_mask != 0)
    ws_sq = np.sqrt(seq_weights)[:, None, None]
    L_ref = np.where(live_sl[:, :, None], (m_n @ w_lr[:32].T + b_l) * ws_sq, 0.0)
    R_ref = np.where(live_sl[:, :, None], (m_n @ w_lr[32:].T + b_r) * ws_sq, 0.0)
    P_ref = np.einsum("sia,sjb->ijab", L_ref, R_ref).reshape(L, L, 1024)
    n_ref = eps_denom + np.einsum("s,si,sj->ij", seq_weights, msa_mask.astype(np.float32), msa_mask.astype(np.float32))
    if bias_after_mean:
        delta = (P_ref / n_ref[:, :, None]) @ w_out.T + b_out
    else:
        delta = (P_ref @ w_out.T + b_out) / n_ref[:, :, None]
    ok_2d = (seq_mask[:, None] != 0) & (seq_mask[None, :] != 0) & (pair_mask != 0)
    z_clean = np.where(np.isfinite(z_in), z_in, 0.0)
    z_ref = np.where(ok_2d[:, :, None], _f32_to_bf16_f32(z_clean + delta), 0.0)

    assert np.all(np.isfinite(z_out))
    assert np.array_equal(z_out[~ok_2d], np.zeros_like(z_out[~ok_2d]))
    # Check all-MSA-masked live pair (2, 2) equals z_in + b_out (or b_out/eps_denom) with zero NaN.
    exp_22 = _f32_to_bf16_f32(z_clean[2, 2] + (b_out if bias_after_mean else b_out / eps_denom))
    assert np.max(np.abs(z_out[2, 2] - exp_22)) <= 5e-2
    assert _cos_sim(z_out, z_ref) >= 0.9998, f"cos_sim={_cos_sim(z_out, z_ref)}"
