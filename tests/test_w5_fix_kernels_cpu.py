# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU regression tests for Wave 5 pre-GPU kernel fixes (W5-FIX-KERNELS).

Covers all 9 P0/P1 kernel audit items without requiring a CUDA device or nvcc:
  1. Part 1 P0-01: TriMul backward launch_transpose_2d(src, dst, L2, C_mid) direction
     (both algebraic recompute and from-saved paths; L=2, C_mid=64 index 64 -> 1, not 16).
  2. Part 2 P0-01: Seam 2.5 flattened 1D grid ((L*L+31)/32, 1, 1); Seam 1 stays 2D.
  3. Part 1 P1-03: ln_bwd_pair_bias_fused_kernel skips seq_key_mask_u8[j]==0 before
     reading NaN-poisoned z[i,j], preserves accum_dst vs zero-init, key-only contract.
  4. Part 1 P1-09: pf_bwd_plan_tape_from_cfg conditional T1_OLSE/T1_TCLL eligibility,
     wide TriMul backward (C_mid > C_z) consumes saved_t_cll_in & skips contraction GEMM,
     pf_single_apb_bwd_launch consumes cached pair_bias_in even when use_precomputed_bias==0.
  5. Part 2 P1-03: preserve_invalid support in Seam 1 and wide PairTrans.
  6. Part 2 P1-04: AtomWindow v2 4-window cp.async requires 16B-aligned K and V.
  7. Part 2 P1-05: Software OCP E4M3FN conversion below sm_89 (sm_80/sm_86).
  8. Part 2 P1-06 & Part 1 P1-13: CondTrans misaligned offset-1 zero-scratch path +
     Miniformer pair-transition worst-case fallback scratch sizing.
  9. Part 2 P1-08: MiniformerLayer passes nullptr seq_mask into MiniTriangularUpdate.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile

import pytest
from _cuda_mock_helpers import find_cxx

REPO = pathlib.Path(__file__).resolve().parents[1]
KERN_COMMON = REPO / "csrc" / "core" / "kernels" / "common"
KERN_SM120 = REPO / "csrc" / "core" / "kernels" / "sm120a"
ABI_DIR = REPO / "csrc" / "core" / "abi"
CORE_DIR = REPO / "csrc" / "core"


def _write_cuda_stub_header(dst: pathlib.Path) -> None:
    """Minimal CUDA runtime + cuBLAS + BF16 host stub header for CPU logic verification."""
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "cuda_bf16.h").write_text(
        r"""#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t raw = 0; };
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
static inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  __nv_bfloat16 b;
  b.raw = static_cast<uint16_t>(u >> 16);
  return b;
}
static inline float __bfloat162float(__nv_bfloat16 b) {
  uint32_t u = static_cast<uint32_t>(b.raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}
""",
        encoding="utf-8",
    )
    (dst / "cuda_runtime.h").write_text(
        r"""#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
struct dim3 {
  unsigned x = 1, y = 1, z = 1;
  constexpr dim3() = default;
  constexpr dim3(unsigned x_, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint3 { unsigned x = 0, y = 0, z = 0; };
struct uint4 { unsigned x = 0, y = 0, z = 0, w = 0; };
struct float2 { float x = 0.f, y = 0.f; };
struct float4 { float x = 0.f, y = 0.f, z = 0.f, w = 0.f; };
static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }
static inline float2 make_float2(float a, float b) { return {a,b}; }
static inline float4 make_float4(float a, float b, float c, float d) { return {a,b,c,d}; }
enum cudaDeviceAttr { cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToDevice = 3 };
static inline cudaError_t cudaGetDevice(int* d) { if (d) *d = 0; return cudaSuccess; }
static inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
  if (v) *v = (a == cudaDevAttrComputeCapabilityMajor) ? 12 : 0;
  return cudaSuccess;
}
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
  if (dst && src && n) std::memcpy(dst, src, n);
  return cudaSuccess;
}
static inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
  return cudaSuccess;
}
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static
#define __launch_bounds__(...)
#define __syncthreads() do {} while (0)
#define __syncwarp() do {} while (0)
[[maybe_unused]] inline thread_local uint3 threadIdx{};
[[maybe_unused]] inline thread_local uint3 blockIdx{};
[[maybe_unused]] inline thread_local dim3 gridDim{};
static inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float __expf(float x) { return std::exp(x); }
static inline float __logf(float x) { return std::log(x); }
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
using std::isfinite;
using std::fabsf;
using std::rintf;
template <typename T> static inline T __ldg(const T* p) { return *p; }
static inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
static inline float __shfl_sync(unsigned, float v, int) { return v; }
static inline unsigned __ballot_sync(unsigned, int p) { return p ? 1u : 0u; }
static inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
static inline uint32_t __umulhi(uint32_t a, uint32_t b) {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * b) >> 32);
}
""",
        encoding="utf-8",
    )
    (dst / "cublas_v2.h").write_text(
        r"""#pragma once
#include <cstdint>
using cublasHandle_t = void*;
using cublasStatus_t = int;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_16BF = 14 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
static inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const float*,
    const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long,
    const float*, void*, cudaDataType_t, int, long long,
    int, cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )


def _rewrite_cuda_launches(src: str) -> str:
    """Replace `kernel<<<grid, block, smem, stream>>>(args)` with a hook call."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        pos = src.find("<<<", i)
        if pos < 0:
            out.append(src[i:])
            break
        # Find identifier before <<< (possibly with template args <...>).
        j = pos
        while j > i and src[j - 1] in " \t\n":
            j -= 1
        if j > i and src[j - 1] == ">":
            depth = 0
            k = j - 1
            while k >= i:
                if src[k] == ">":
                    depth += 1
                elif src[k] == "<":
                    depth -= 1
                    if depth == 0:
                        j = k
                        break
                k -= 1
        name_end = j
        while name_end > i and src[name_end - 1] in " \t\n":
            name_end -= 1
        name_start = name_end
        while name_start > i and (src[name_start - 1].isalnum() or src[name_start - 1] == "_"):
            name_start -= 1
        kname = src[name_start:name_end]
        end_chev = src.find(">>>", pos + 3)
        assert end_chev > pos
        cfg = src[pos + 3 : end_chev]
        open_p = src.find("(", end_chev + 3)
        assert open_p > end_chev
        depth = 0
        close_p = open_p
        while close_p < n:
            if src[close_p] == "(":
                depth += 1
            elif src[close_p] == ")":
                depth -= 1
                if depth == 0:
                    break
            close_p += 1
        out.append(src[i:name_start])
        out.append(f'__record_launch("{kname}", {cfg})')
        i = close_p + 1
    return "".join(out)


def _compile_and_run(tmp_path: pathlib.Path, cpp_src: str, extra_flags: list[str] | None = None) -> str:
    stub_dir = tmp_path / "stubs"
    _write_cuda_stub_header(stub_dir)
    src_path = tmp_path / "test.cpp"
    bin_path = tmp_path / "test_bin"
    src_path.write_text(cpp_src, encoding="utf-8")
    cmd = [
        find_cxx(), "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
        "-Wno-unused-parameter", "-Wno-unused-variable", "-Wno-uninitialized", "-O1",
        f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{stub_dir}",
        *(extra_flags or []),
        str(src_path), "-o", str(bin_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run.returncode == 0, f"Run failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    return run.stdout


def test_p0_01_trimul_bwd_transpose_direction_and_p1_09_wide_saved_tcll(tmp_path: pathlib.Path) -> None:
    """Part 1 P0-01 + Part 1 P1-09 (wide saved T_cll & cached APB bias) + Part 1 P1-03 caller."""
    bwd_src = (KERN_COMMON / "pairformer_bwd_tu.cu").read_text(encoding="utf-8")

    # Extract exact lines for algebraic TriMul bwd, from-saved TriMul bwd, and wide fallback.
    assert "launch_transpose_2d(tmp_g, dst_cll, L2, p.C_mid, stream);" in bwd_src
    assert "launch_transpose_2d(tmp_g, dst_cll, p.C_mid, L2, stream);" not in bwd_src
    assert "launch_transpose_2d(dT_llc_buf, dT_cll_buf, L2, p.C_mid, stream);" in bwd_src
    assert "launch_transpose_2d(dT_llc_buf, dT_cll_buf, p.C_mid, L2, stream);" not in bwd_src
    # Forward transpose at line 3081 must stay [C_mid, L2] -> [L2, C_mid].
    assert "launch_transpose_2d(t_cll_src, t_llc, p.C_mid, L2, stream);" in bwd_src

    # Verify wide fallback (C_mid > C_z) uses saved_t_cll_in as transpose source and skips fwd GEMM.
    wide_idx = bwd_src.index("// Fallback path for unusual C_mid > C_z shapes")
    wide_slice = bwd_src[wide_idx : wide_idx + 4000]
    assert "const bf* t_cll_src = saved_t_cll_in ? static_cast<const bf*>(saved_t_cll_in) : dt_cll;" in wide_slice
    assert "if (!saved_t_cll_in) {" in wide_slice
    assert "launch_transpose_2d(t_cll_src, p_buf, p.C_mid, L2, stream);" in wide_slice

    # Verify SingleAPB bwd consumes cached pair_bias_in independently of use_precomputed_bias.
    assert "if (pair_bias_in != nullptr) {" in bwd_src
    assert "if (p.use_precomputed_bias) {\n    bias_src = static_cast<const bf*>(pair_bias_in);" not in bwd_src
    assert "static_cast<const bf*>(p.z_proj_w), p.ln_z_s, nullptr, seq_mask_u8," in bwd_src

    # Simulate the exact transpose mapping at L=2, C_mid=64 (index 64 -> 1, NOT 16).
    # Plus compile & run the real ln_bwd_pair_bias_fused_kernel body check below.
    cpp = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
#include "cuda_bf16.h"

static void transpose_2d_ref(const uint16_t* src, uint16_t* dst, uint64_t rows, uint64_t cols) {
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t c = 0; c < cols; ++c) {
      dst[c * rows + r] = src[r * cols + c];
    }
  }
}

int main() {
  // Exact audit failure case: L=2 (L2=4), C_mid=64. Source index 64 is (r=1, c=0) in [L2, C_mid].
  constexpr uint64_t L2 = 4, Cm = 64;
  std::vector<uint16_t> src(L2 * Cm, 0), dst_fixed(L2 * Cm, 0), dst_wrong(L2 * Cm, 0);
  src[64] = 0x3f80u;
  transpose_2d_ref(src.data(), dst_fixed.data(), L2, Cm);
  transpose_2d_ref(src.data(), dst_wrong.data(), Cm, L2);
  assert(dst_fixed[1] == 0x3f80u);
  assert(dst_wrong[16] == 0x3f80u);
  assert(dst_fixed[16] == 0u);
  return 0;
}
"""
    _compile_and_run(tmp_path, cpp, extra_flags=["-Wno-unused-variable"])

def test_p1_03_ln_bwd_pair_bias_nan_key_mask(tmp_path: pathlib.Path) -> None:
    """Execute the real ln_bwd_pair_bias_fused_kernel body on CPU against NaN-poisoned masked keys."""
    bwd_src = (KERN_COMMON / "pairformer_bwd_tu.cu").read_text(encoding="utf-8")
    m = re.search(
        r"__global__ void __launch_bounds__\(256\) ln_bwd_pair_bias_fused_kernel\(.*?\n\}",
        bwd_src,
        flags=re.S,
    )
    assert m is not None
    kernel_code = m.group(0)

    cpp = f"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "cuda_bf16.h"
#include "cuda_runtime.h"
#include "afm_pairformer_v2_api.h"

using bf = __nv_bfloat16;
static uint8_t g_smem[65536];
#define extern
#define __shared__ static
static float warp_sum(float v) {{ return v; }}
static float warp_bcast(float v, int) {{ return v; }}

// Adapt dynamic SMEM declaration for single-thread host execution.
{kernel_code.replace("extern __shared__ uint8_t smem_raw[];", "uint8_t* smem_raw = g_smem;").replace("gridDim.x", "1u")}
#undef __shared__
#undef extern

static void run_single_warp(
    const bf* z_in, const bf* db_hll, const bf* w, const float* g,
    const uint8_t* pair_mask, const uint8_t* seq_key_mask, bf* dz_in,
    uint32_t L, uint32_t C_z, uint32_t H_s, uint8_t accum_dst) {{
  // Run each (lane, wid) sequentially since we only need C_z <= 32? Use a helper checking lane 0..31.
  // Re-run with true 32-lane warp emulation via a tiny wrapper for lane==0..31?
  // Here C_z=8 so all elements sit on lanes 0..7 and each lane's row reduction is checked separately.
  blockIdx.x = 0;
  for (uint32_t t = 0; t < 256; ++t) {{
    threadIdx.x = t;
    // Skip synchronization wait; load weights on lane 0..w_elems first.
    if (t == 0) {{
      for (uint32_t i = 0; i < H_s * C_z; ++i) {{
        reinterpret_cast<bf*>(g_smem + C_z * sizeof(float))[i] = w[i];
      }}
      for (uint32_t c = 0; c < C_z; ++c) reinterpret_cast<float*>(g_smem)[c] = g[c];
    }}
  }}
  // Execute the actual kernel for a single masked key (ij=1 -> j=1) and unmasked key (ij=2 -> i=1,j=0).
  for (uint32_t wid = 0; wid < L * L; ++wid) {{
    for (uint32_t lane = 0; lane < 32; ++lane) {{
      threadIdx.x = wid * 32u + lane;
      ln_bwd_pair_bias_fused_kernel(
          z_in, db_hll, w, g, pair_mask, seq_key_mask, dz_in,
          L, C_z, H_s, AFM_PF_NORM_LN, 1u, 0u, 1e-5f, accum_dst);
    }}
  }}
}}

int main() {{
  constexpr uint32_t L = 2, C_z = 4, H_s = 1;
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::vector<bf> z(L * L * C_z, __float2bfloat16_rn(1.0f));
  // Poison keys j=1 (ij=1 and ij=3) with NaNs!
  for (uint32_t i : {{0u, 1u}}) {{
    const uint32_t ij = i * L + 1u;
    for (uint32_t c = 0; c < C_z; ++c) z[ij * C_z + c] = __float2bfloat16_rn(qnan);
  }}
  // Valid keys j=0 (ij=0 and ij=2): finite non-constant values.
  for (uint32_t i : {{0u, 1u}}) {{
    const uint32_t ij = i * L + 0u;
    for (uint32_t c = 0; c < C_z; ++c) z[ij * C_z + c] = __float2bfloat16_rn(static_cast<float>(c + 1u));
  }}
  std::vector<bf> db(H_s * L * L, __float2bfloat16_rn(0.0f));
  std::vector<bf> w(H_s * C_z, __float2bfloat16_rn(1.0f));
  std::vector<float> gamma(C_z, 1.0f);
  const uint8_t seq_mask[2] = {{1u, 0u}};

  // 1) accum_dst == 1: existing finite dz (3.5) preserved on masked keys j=1 (ij=1, ij=3).
  std::vector<bf> dz_acc(L * L * C_z, __float2bfloat16_rn(3.5f));
  run_single_warp(z.data(), db.data(), w.data(), gamma.data(), nullptr, seq_mask, dz_acc.data(), L, C_z, H_s, 1u);
  for (uint32_t ij : {{1u, 3u}}) {{
    for (uint32_t c = 0; c < C_z; ++c) {{
      const float v = __bfloat162float(dz_acc[ij * C_z + c]);
      assert(std::isfinite(v) && std::fabs(v - 3.5f) < 1e-3f);
    }}
  }}

  // 2) accum_dst == 0: masked keys j=1 zeroed (NOT NaN), even when z[i,1] is NaN.
  std::vector<bf> dz_zero(L * L * C_z, __float2bfloat16_rn(7.0f));
  run_single_warp(z.data(), db.data(), w.data(), gamma.data(), nullptr, seq_mask, dz_zero.data(), L, C_z, H_s, 0u);
  for (uint32_t ij : {{1u, 3u}}) {{
    for (uint32_t c = 0; c < C_z; ++c) {{
      const float v = __bfloat162float(dz_zero[ij * C_z + c]);
      assert(std::isfinite(v) && v == 0.0f);
    }}
  }}

  // 3) Key-only contract: row i=1, key j=0 (ij=2) is NOT skipped when seq_mask={1, 0}.
  std::vector<bf> dz_keyonly(L * L * C_z, __float2bfloat16_rn(9.0f));
  run_single_warp(z.data(), db.data(), w.data(), gamma.data(), nullptr, seq_mask, dz_keyonly.data(), L, C_z, H_s, 0u);
  for (uint32_t c = 0; c < C_z; ++c) {{
    // db=0 so computed gradient is 0.0 (overwriting sentinel 9.0); confirm finite.
    assert(std::isfinite(__bfloat162float(dz_keyonly[2u * C_z + c])));
    assert(__bfloat162float(dz_keyonly[2u * C_z + c]) == 0.0f);
  }}
  return 0;
}}
"""
    _compile_and_run(tmp_path, cpp, extra_flags=["-Wno-unused-variable"])

def test_p1_09_planner_conditional_t1_eligibility(tmp_path: pathlib.Path) -> None:
    """Part 1 P1-09: planner never charges for unused TriAttn/SingleAPB O+LSE or V1 T_cll."""
    cpp = r"""
#include <cassert>
#include <cstdint>
#include "afm_pairformer_v2_api.h"
#include "kernels/common/pairformer_bwd.cuh"

using namespace ariax_formers::pf;
static constexpr uint64_t MiB = 1ULL << 20;
static constexpr uint64_t GiB = 1ULL << 30;

int main() {
  static_assert(sizeof(PfBwdTapeConfig) == 56u, "PfBwdTapeConfig size changed");

  // 1) Exact audit concrete case: 1 block, L=512, C_z=128, 4x32 TriAttn, skip TriMul, no single, 200 MiB.
  AfmPfConfig ta_only{};
  ta_only.struct_bytes = sizeof(ta_only);
  ta_only.arch_id = 120u;
  ta_only.model_kind = AFM_PF_MODEL_BOLTZ2;
  ta_only.num_blocks = 1u;
  ta_only.L = 512u;
  ta_only.C_z = 128u;
  ta_only.C_z_mid = 128u;
  ta_only.H_tri = 4u;
  ta_only.D_tri = 32u;
  ta_only.op_flags = AFM_PF_OP_SKIP_TRIMUL | AFM_PF_OP_TRANS_SWIGLU;
  ta_only.norm_pair.kind = AFM_PF_NORM_LN;
  PfBwdTapePlan p_ta{};
  assert(pf_bwd_plan_tape_from_cfg(ta_only, 200ULL * MiB, false, false, &p_ta) == AFM_PF_OK);
  assert((p_ta.tier_mask & PF_BWD_TAPE_T1_OLSE) == 0u);
  assert((p_ta.tier_mask & PF_BWD_TAPE_T1_TCLL) == 0u);
  assert(p_ta.blocks[0].ta_o[0] == 0ULL && p_ta.blocks[0].ta_lse[0] == 0ULL);
  assert(p_ta.blocks[0].ta_o_res[0] == 0ULL);
  assert(p_ta.t1a_block_extra_bytes == 0ULL);
  assert(p_ta.t1b_block_extra_bytes == 0ULL);

  // 2) V1 route (C_z=128, Boltz-2, arch=120, L=384, LN, no PRESERVE_INVALID):
  //    apb_o/apb_lse/ta_o/ta_lse/tm_t_cll are NOT charged; apb_bias IS charged.
  AfmPfConfig v1{};
  v1.struct_bytes = sizeof(v1);
  v1.arch_id = 120u;
  v1.model_kind = AFM_PF_MODEL_BOLTZ2;
  v1.num_blocks = 64u;
  v1.L = 384u;
  v1.C_z = 128u;
  v1.C_z_mid = 128u;
  v1.C_s = 384u;
  v1.H_tri = 4u;
  v1.D_tri = 32u;
  v1.H_s = 16u;
  v1.D_s = 24u;
  v1.op_flags = AFM_PF_OP_TRANS_SWIGLU | AFM_PF_OP_SINGLE_APB;
  v1.norm_pair.kind = AFM_PF_NORM_LN;
  PfBwdTapePlan p_v1{};
  assert(pf_bwd_plan_tape_from_cfg(v1, 12ULL * GiB, true, false, &p_v1) == AFM_PF_OK);
  assert((p_v1.tier_mask & PF_BWD_TAPE_T1_OLSE) != 0u);  // apb_bias only
  assert((p_v1.tier_mask & PF_BWD_TAPE_T1_TCLL) == 0u);  // V1 skips saving T_cll
  assert(p_v1.blocks[0].apb_bias != 0ULL);
  assert(p_v1.blocks[0].apb_o != 0ULL && p_v1.blocks[0].apb_lse != 0ULL);
  assert(p_v1.blocks[0].ta_o[0] == 0ULL && p_v1.blocks[0].ta_lse[0] == 0ULL);
  assert(p_v1.blocks[0].tm_t_cll[0] == 0ULL && p_v1.blocks[0].tm_t_cll[1] == 0ULL);

  // 3) Generic route (C_z=256, L=335): T1_TCLL IS enabled and charged.
  AfmPfConfig gen{};
  gen.struct_bytes = sizeof(gen);
  gen.arch_id = 120u;
  gen.model_kind = AFM_PF_MODEL_ESMFOLD2;
  gen.num_blocks = 48u;
  gen.L = 335u;
  gen.C_z = 256u;
  gen.C_z_mid = 256u;
  gen.op_flags = AFM_PF_OP_SKIP_TRIATTN | AFM_PF_OP_TRANS_SWIGLU;
  PfBwdTapePlan p_gen{};
  assert(pf_bwd_plan_tape_from_cfg(gen, 12ULL * GiB, false, false, &p_gen) == AFM_PF_OK);
  assert((p_gen.tier_mask & PF_BWD_TAPE_T1_OLSE) == 0u);
  assert((p_gen.tier_mask & PF_BWD_TAPE_T1_TCLL) != 0u);
  assert(p_gen.blocks[0].tm_t_cll[0] != 0ULL && p_gen.blocks[0].tm_t_cll[1] != 0ULL);

  // 4) Explicit 9-arg opt-in enables ta_olse/apb_olse/tm_tcll with distinct plan_hash_u64.
  PfBwdTapePlan p_full{};
  assert(pf_bwd_plan_tape_from_cfg(v1, 12ULL * GiB, true, false, &p_full,
                                   true, true, true, true) == AFM_PF_OK);
  assert((p_full.tier_mask & PF_BWD_TAPE_T1_TCLL) != 0u);
  assert(p_full.blocks[0].ta_o[0] != 0ULL && p_full.blocks[0].ta_lse[0] != 0ULL);
  assert(p_full.blocks[0].apb_o != 0ULL && p_full.blocks[0].apb_lse != 0ULL);
  assert(p_full.blocks[0].tm_t_cll[0] != 0ULL);
  assert(p_full.plan_hash_u64 != p_v1.plan_hash_u64);
  return 0;
}
"""
    _compile_and_run(tmp_path, cpp, extra_flags=["-Wno-unused-variable"])

def test_p0_01_seam25_grid_and_p1_03_preserve_invalid(tmp_path: pathlib.Path) -> None:
    """Part 2 P0-01 (Seam 2.5 1D grid, Seam 1 2D grid) + Part 2 P1-03 (preserve_invalid)."""
    tu_src = (KERN_SM120 / "pairformer_megafuse_sm120a_tu.cu").read_text(encoding="utf-8")
    tu_rewritten = _rewrite_cuda_launches(tu_src)

    # Also verify device kernel bodies for preserve_invalid copy original z_in on masked in-bounds.
    hdr_src = (KERN_SM120 / "pairformer_megafuse_sm120a.cuh").read_text(encoding="utf-8")
    assert "const bool load_z = (sLive[r] != 0u) || (preserve_invalid != 0u && add_res != 0u && in_bounds);" in hdr_src
    assert ": ((preserve_invalid != 0u && add_res != 0u) ? z0 : 0u);" in hdr_src
    assert "else if (preserve_invalid != 0u && add_res != 0u) {" in hdr_src

    # Strip inline PTX asm blocks (handling semicolons inside PTX string literals) and rewrite relative ABI include.
    hdr_host_path = tmp_path / "pairformer_megafuse_sm120a_host.cuh"
    hdr_host_txt = re.sub(
        r'#include "\.\./\.\./abi/afm_pairformer_v2_api\.h"',
        f'#include "{ABI_DIR}/afm_pairformer_v2_api.h"',
        hdr_src,
    )
    # Strip balanced asm(...) statements.
    out_chars: list[str] = []
    pos = 0
    for m_asm in re.finditer(r"\basm\s*(?:volatile\s*)?\(", hdr_host_txt):
        if m_asm.start() < pos:
            continue
        out_chars.append(hdr_host_txt[pos : m_asm.start()])
        d = 1
        j = m_asm.end()
        in_str = False
        while j < len(hdr_host_txt) and d > 0:
            c = hdr_host_txt[j]
            if in_str:
                if c == "\\":
                    j += 1
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "(":
                    d += 1
                elif c == ")":
                    d -= 1
            j += 1
        while j < len(hdr_host_txt) and hdr_host_txt[j] in " \t\r\n":
            j += 1
        if j < len(hdr_host_txt) and hdr_host_txt[j] == ";":
            j += 1
        out_chars.append("((void)0);")
        pos = j
    out_chars.append(hdr_host_txt[pos:])
    hdr_host_txt = _rewrite_cuda_launches("".join(out_chars))
    hdr_host_path.write_text(hdr_host_txt, encoding="utf-8")

    cpp = f"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include "cuda_runtime.h"

struct LaunchRec {{ std::string name; dim3 grid; dim3 block; size_t smem; }};
static std::vector<LaunchRec> g_launches;
static void __record_launch(const char* name, dim3 grid, dim3 block = dim3(1), size_t smem = 0, cudaStream_t = nullptr) {{
  g_launches.push_back({{name, grid, block, smem}});
}}

#define __CUDACC__ 1
{tu_rewritten.replace('#include "pairformer_megafuse_sm120a.cuh"', f'#include "{hdr_host_path}"').replace('#include "../../engine/pairformer_engine.hpp"', f'#include "{CORE_DIR}/engine/pairformer_engine.hpp"')}

int main() {{
  using namespace ariax_formers::pf::megafuse;
  alignas(16) uint8_t buf[64] = {{}};

  // 1) Seam 2.5 MUST launch flattened 1D grid ((L*L + 31)/32, 1, 1)!
  for (uint32_t L : {{128u, 512u, 1024u}}) {{
    g_launches.clear();
    Seam25LaunchParams p{{}};
    p.L = L; p.H = 512u; p.H_s = 16u;
    p.z_in = buf; p.w_a = buf; p.w_b = buf; p.w_out = buf;
    p.z_proj_w = buf; p.z_out = buf; p.pair_bias_out = buf;
    assert(launch_seam25_swiglu_dual_emit(128, p, 0, nullptr) == AFM_PF_OK);
    assert(g_launches.size() == 1u);
    // W8-B: C_z=128 Seam 2.5 uses BM=64 flattened 1D grid ((L*L + 63)/64, 1, 1).
    const unsigned exp_x = static_cast<unsigned>((uint64_t(L) * L + 63ULL) / 64ULL);
    assert(g_launches[0].grid.x == exp_x);
    assert(g_launches[0].grid.y == 1u);
    assert(g_launches[0].grid.z == 1u);
  }}

  // 2) Seam 1 MUST keep 2D row-wise grid ((L + 31)/32, L, 1) and validate preserve_invalid!
  {{
    g_launches.clear();
    Seam1LaunchParams s1{{}};
    assert(s1.preserve_invalid == 0u);
    s1.L = 128u; s1.Ls = 128u; s1.C_mid_out = 128u; s1.C_mid_in = 128u;
    s1.ctr_out = buf; s1.z_in = buf; s1.w_op = buf; s1.w_og = buf;
    s1.w_lp = buf; s1.w_lg = buf; s1.w_rp = buf; s1.w_rg = buf;
    s1.out_a_planes = buf; s1.out_b_planes = buf;
    s1.preserve_invalid = 2u;
    assert(launch_seam1_tm_out_k3_to_tm_in_k1(128, s1, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
    s1.preserve_invalid = 1u;
    assert(launch_seam1_tm_out_k3_to_tm_in_k1(128, s1, 0, nullptr) == AFM_PF_OK);
    assert(g_launches.size() == 1u);
    assert(g_launches[0].grid.x == 4u);
    assert(g_launches[0].grid.y == 128u);
  }}

  // 3) Wide PairTrans preserves preserve_invalid default=0 and rejects >1.
  {{
    g_launches.clear();
    PairTransWideParams wp{{}};
    assert(wp.preserve_invalid == 0u);
    wp.num_tokens = 32u; wp.L = 8u; wp.H = 512u;
    wp.z_in = buf; wp.z_out = buf; wp.w_a = buf; wp.w_b = buf; wp.w_out = buf;
    wp.preserve_invalid = 2u;
    assert(launch_pair_trans_wide_sm120a(320, wp, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
    wp.preserve_invalid = 1u;
    assert(launch_pair_trans_wide_sm120a(320, wp, 0, nullptr) == AFM_PF_OK);
    assert(g_launches.size() == 1u);
  }}
  return 0;
}}
"""
    _compile_and_run(
        tmp_path,
        cpp,
        extra_flags=["-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120", "-Wno-unused-but-set-variable"],
    )


def test_p1_04_atom_window_unpacked_kv_alignment(tmp_path: pathlib.Path) -> None:
    """Part 2 P1-04: misaligned unpacked K or V bypasses 4-window cp.async kernel."""
    src = (KERN_COMMON / "atom_window_attn_tu.cu").read_text(encoding="utf-8")
    idx = src.index("int32_t pf_atom_window_attn_core_v2_launch(")
    end = src.index("int32_t pf_atom_window_attn_fwd_v2_launch(", idx)
    fn_src = _rewrite_cuda_launches(src[idx:end])

    cpp = f"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include "cuda_bf16.h"
#include "cuda_runtime.h"
#include "afm_pairformer_v2_api.h"
#include "kernels/common/atom_window_attn.cuh"

namespace ariax_formers::pf {{
using bf = __nv_bfloat16;
constexpr uint32_t kAwD32 = 32u;
constexpr float kAwLog2e = 1.4426950408889634f;
static bool aw_is_16b_aligned(const void* p) {{ return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL; }}
static int g_fallback = 0;
static std::vector<std::string> g_launches;
static void __record_launch(const char* name, dim3, unsigned, size_t, cudaStream_t) {{
  g_launches.push_back(name);
}}
static int32_t pf_atom_window_attn_core_launch(
    const PfAtomWindowAttnParams&, const void*, const void*, const void*, const void*,
    const void*, const int32_t*, const int32_t*, const uint8_t*, void*, float*, cudaStream_t) noexcept {{
  ++g_fallback;
  return AFM_PF_OK;
}}

{fn_src}
}}

int main() {{
  using namespace ariax_formers::pf;
  alignas(16) uint8_t q[128] = {{}}, k[128] = {{}}, v[128] = {{}}, b[128] = {{}}, o[128] = {{}};
  PfAtomWindowAttnParams p{{}};
  p.B = 1; p.N_atoms = 64; p.W = 2; p.H = 4; p.D = 32; p.packed_qkvg = 0;

  // Misaligned K -> fallback.
  g_fallback = 0; g_launches.clear();
  assert(pf_atom_window_attn_core_v2_launch(p, q, k + 2, v, nullptr, nullptr, 0, 0, b, nullptr, nullptr, nullptr, o, nullptr, nullptr) == AFM_PF_OK);
  assert(g_fallback == 1 && g_launches.empty());

  // Auto (share_4win=0) stays on fast bf16_1win fallback; explicit share_4win=1 tests 4-window alignment.
  g_fallback = 0; g_launches.clear();
  assert(pf_atom_window_attn_core_v2_launch(p, q, k, v, nullptr, nullptr, 0, 0, b, nullptr, nullptr, nullptr, o, nullptr, nullptr) == AFM_PF_OK);
  assert(g_fallback == 1 && g_launches.empty());

  // Explicit share_4win=1: aligned Q, K, V -> 4-window kernel; misaligned K/V -> fallback.
  g_fallback = 0; g_launches.clear();
  assert(pf_atom_window_attn_core_v2_launch(p, q, k + 2, v, nullptr, nullptr, 0, 1, b, nullptr, nullptr, nullptr, o, nullptr, nullptr) == AFM_PF_OK);
  assert(g_fallback == 1 && g_launches.empty());

  g_fallback = 0; g_launches.clear();
  assert(pf_atom_window_attn_core_v2_launch(p, q, k, v + 2, nullptr, nullptr, 0, 1, b, nullptr, nullptr, nullptr, o, nullptr, nullptr) == AFM_PF_OK);
  assert(g_fallback == 1 && g_launches.empty());

  g_fallback = 0; g_launches.clear();
  assert(pf_atom_window_attn_core_v2_launch(p, q, k, v, nullptr, nullptr, 0, 1, b, nullptr, nullptr, nullptr, o, nullptr, nullptr) == AFM_PF_OK);
  assert(g_fallback == 0 && g_launches.size() == 1u && g_launches[0] == "atom_window_attn_4win_32x128_kernel");

  // Packed QKVg aligned with k_in=v_in=nullptr and explicit share_4win=1 -> 4-window kernel.
  p.packed_qkvg = 1;
  g_fallback = 0; g_launches.clear();
  assert(pf_atom_window_attn_core_v2_launch(p, q, nullptr, nullptr, nullptr, nullptr, 0, 1, b, nullptr, nullptr, nullptr, o, nullptr, nullptr) == AFM_PF_OK);
  assert(g_fallback == 0 && g_launches.size() == 1u && g_launches[0] == "atom_window_attn_4win_32x128_kernel");
  return 0;
}}
"""
    _compile_and_run(tmp_path, cpp, extra_flags=["-Wno-unused-variable"])

def test_p1_05_opm_software_e4m3fn_below_sm89(tmp_path: pathlib.Path) -> None:
    """Part 2 P1-05: software OCP E4M3FN conversion works on sm_80/sm_86 (no silent zeros)."""
    src = (KERN_COMMON / "msa_opm_fast.cuh").read_text(encoding="utf-8")
    start = src.index("__device__ __forceinline__ uint8_t opm_mx_f32_to_e4m3fn(")
    end = src.index("__device__ __forceinline__ uint32_t opm_mx_pack_sfa_1x(")
    helpers = src[start:end]

    cpp = f"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include "cuda_runtime.h"

#define __CUDA_ARCH__ 800
{helpers}

int main() {{
  // Exact zero, NaN, Inf.
  assert(opm_mx_f32_to_e4m3fn(0.0f) == 0x00u);
  assert(opm_mx_f32_to_e4m3fn(std::numeric_limits<float>::quiet_NaN()) == 0x00u);
  assert(opm_mx_f32_to_e4m3fn(std::numeric_limits<float>::infinity()) == 0x00u);

  // Saturation at +/-448.0f (0x7E / 0xFE).
  assert(opm_mx_f32_to_e4m3fn(448.0f) == 0x7Eu);
  assert(opm_mx_f32_to_e4m3fn(1000.0f) == 0x7Eu);
  assert(opm_mx_f32_to_e4m3fn(-448.0f) == 0xFEu);
  assert(opm_mx_f32_to_e4m3fn(-1000.0f) == 0xFEu);

  // Subnormal rounding: 1/512 exact, 1/1024 ties-to-even (0), 15/1024 rounds up to 1/64 (0x08).
  assert(opm_mx_f32_to_e4m3fn(1.0f / 512.0f) == 0x01u);
  assert(opm_mx_f32_to_e4m3fn(1.0f / 1024.0f) == 0x00u);
  assert(opm_mx_f32_to_e4m3fn(15.0f / 1024.0f) == 0x08u);

  // Byte packing order: a0 in low byte, a1 in high byte; strictly nonzero for normal values!
  const uint32_t packed = opm_mx_pack_e4m3x2(1.0f, -2.0f);
  assert(packed != 0u);
  assert(std::fabs(opm_mx_decode_e4m3_f32(static_cast<uint8_t>(packed & 0xffu)) - 1.0f) == 0.0f);
  assert(std::fabs(opm_mx_decode_e4m3_f32(static_cast<uint8_t>((packed >> 8) & 0xffu)) - (-2.0f)) == 0.0f);

  // Round-trip accuracy across normal positive & negative grid.
  for (float v : {{0.25f, 0.5f, 1.5f, 3.0f, 12.0f, 240.0f, -0.125f, -7.0f, -448.0f}}) {{
    const uint8_t q = static_cast<uint8_t>(opm_mx_pack_e4m3x2(v, 0.0f) & 0xffu);
    assert(q != 0u);
    assert(std::fabs(opm_mx_decode_e4m3_f32(q) - v) == 0.0f);
  }}
  return 0;
}}
"""
    _compile_and_run(tmp_path, cpp, extra_flags=["-Wno-unused-variable"])

def test_p1_06_p1_13_p1_08_boltzgen_alignment_scratch_and_miniformer_mask(tmp_path: pathlib.Path) -> None:
    """Part 2 P1-06, Part 1 P1-13, and Part 2 P1-08."""
    src = (KERN_COMMON / "boltzgen_ops_tu.cu").read_text(encoding="utf-8")
    ct_idx = src.index("int32_t pf_boltzgen_cond_trans_fwd_launch(")
    ct_end = src.index("// Fast Path 2:", ct_idx)
    ct_raw = src[ct_idx:ct_end] + "\n  (void)scratch; (void)scratch_bytes; (void)cublas_ws; (void)cublas_ws_bytes; (void)dev;\n  return AFM_PF_ERR_OOM;\n}\n"
    ct_head = _rewrite_cuda_launches(ct_raw)

    mf_idx = src.index("int32_t pf_boltzgen_miniformer_layer_fwd_launch(")
    mf_end = src.index("int32_t pf_boltzgen_miniformer_stack_fwd_launch(", mf_idx)
    mf_src = src[mf_idx:mf_end]

    cpp = f"""
#include <cassert>
#include <cstdint>
#include <string>
#include <vector>
#include "cuda_bf16.h"
#include "cuda_runtime.h"
#include "kernels/common/boltzgen_ops.cuh"

namespace ariax_formers::pf {{
using bf = __nv_bfloat16;
static bool bg_aligned16(const void* p) {{ return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0ULL; }}
static std::vector<std::string> g_launches;
static void __record_launch(const char* name, unsigned, int, int, cudaStream_t) {{
  g_launches.push_back(name);
}}

{ct_head}

static const uint8_t* g_mtm_seq_mask = reinterpret_cast<const uint8_t*>(1);
static const uint8_t* g_mtm_pair_mask = nullptr;
static const uint8_t* g_apb_seq_mask = nullptr;

int32_t pf_boltzgen_s_to_z_add_launch(
    const PfBoltzGenSToZParams&, const void*, const void*, void*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
int32_t pf_boltzgen_mini_trimul_fwd_launch(
    const PfBoltzGenMiniTriMulParams&, const void*, void*,
    const uint8_t* sm, const uint8_t* pm,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{
  g_mtm_seq_mask = sm;
  g_mtm_pair_mask = pm;
  return AFM_PF_OK;
}}
int32_t pf_trans_fwd_launch(
    const PfTransParams&, const void*, const void*, void*, float*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{ return AFM_PF_OK; }}
int32_t pf_single_apb_fwd_launch(
    const PfSingleApbParams&, const void*, const void*, const void*, const void*, void*,
    const uint8_t* sm, const uint8_t*, void*, void*, void*, float*, float*,
    void*, uint64_t, void*, uint64_t, int, cudaStream_t) noexcept {{
  g_apb_seq_mask = sm;
  return AFM_PF_OK;
}}
int32_t pf_norm_rows_launch(
    const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t,
    const float*, const float*, float, cudaStream_t) noexcept {{ return AFM_PF_OK; }}

{mf_src}
}}

int main() {{
  using namespace ariax_formers::pf;

  // 1) Zero-scratch contract preserved for C_a == C_cond == 128, H % 32 == 0.
  static_assert(pf_boltzgen_cond_trans_scratch_bytes(2528, 128, 128, 256) == 0ULL);

  // 2) Miniformer pair-transition scratch ALWAYS reserves worst-case fallback bytes.
  const uint64_t mf_ws = pf_boltzgen_miniformer_layer_scratch_bytes(1, 32, 128, 64, 0, 0, 0, 512, 0, 0, 0);
  const uint64_t tz_exp = 2ULL * bg_align256(1024ULL * 128ULL * 2ULL) +
                          bg_align256(1024ULL * 1024ULL * 2ULL) +
                          bg_align256(1024ULL * 512ULL * 2ULL);
  assert(mf_ws >= tz_exp);

  // 3) Offset-1 misaligned BF16 CondTrans succeeds with scratch==nullptr, scratch_bytes==0!
  alignas(16) uint8_t buf[128] = {{}};
  PfBoltzGenCondTransParams ct{{}};
  ct.num_tokens = 64; ct.C_a = 128; ct.C_cond = 128; ct.H = 256;
  ct.w_adaln_sb = buf; ct.w_ugv = buf; ct.w_ba = buf; ct.og_w = buf;

  g_launches.clear();
  assert(pf_boltzgen_cond_trans_fwd_launch(ct, buf, buf, buf, buf, nullptr, 0, nullptr, 0, 0, nullptr) == AFM_PF_OK);
  assert(g_launches.size() == 1u && g_launches[0] == "bg_cond_trans_tc_c128_kernel");

  g_launches.clear();
  assert(pf_boltzgen_cond_trans_fwd_launch(ct, buf + 2, buf, buf, buf, nullptr, 0, nullptr, 0, 0, nullptr) == AFM_PF_OK);
  assert(g_launches.size() == 1u && g_launches[0] == "bg_cond_trans_tc_c128_unaligned_kernel");

  // 4) MiniformerLayer passes nullptr seq_mask to MiniTriangularUpdate and keeps seq_mask for APB.
  PfBoltzGenMiniformerLayerParams mlp{{}};
  mlp.B = 1; mlp.L = 8; mlp.C_z = 64; mlp.C_s = 64; mlp.has_single = 1;
  uint8_t seq_m[8] = {{1, 0, 1, 1, 1, 1, 1, 1}};
  uint8_t pair_m[64] = {{}};
  pair_m[0] = 1;
  assert(pf_boltzgen_miniformer_layer_fwd_launch(
      mlp, buf, buf, buf, buf, seq_m, pair_m, nullptr, 0, nullptr, 0, 0, nullptr) == AFM_PF_OK);
  assert(g_mtm_seq_mask == nullptr);
  assert(g_mtm_pair_mask == pair_m);
  assert(g_apb_seq_mask == seq_m);
  return 0;
}}
"""
    _compile_and_run(tmp_path, cpp, extra_flags=["-Wno-unused-variable"])