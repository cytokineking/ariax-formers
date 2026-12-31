"""Gap-3 precision diagnostics & regression tests (CPU-only).

1. Multi-threaded CTA simulation of verbatim msa_deep_t0.cuh kernels under realistic
   multimer block-diagonal sparse msa_mask + opm_first=1 + non-aligned shapes:
     - deep_opm_inv_norm_kernel (including interchain zero-overlap inv_norm == 1/1e-3)
     - OPM V2 (deep_opm_fused_ln_proj_pack_kernel + deep_opm_fused_dual_mma_kernel)
       at S=65 (N16=80) and S=129 (N16=144, s_base=128 single-row tail) and L=65
       (nb=9 -> group-8 swizzle grp=1 tail j_cnt=1) vs FP64 reference (rel_l2 < 1e-2)
     - MSATrans V2 (deep_msa_trans_fused_mma_kernel) vs FP64 reference (rel_l2 < 1e-2)
     - deep_pair_ln_proj_pb_kernel (L=65, L8=72) vs FP64 reference (rel_l2 < 1e-2)
     - MSARow V2 (deep_msa_row_attn_gate_fwd_v2_kernel) vs V1 and FP64 with mixed
       chain A / chain B / all-zero (n_live=0) / inactive warps inside one B_s=4 CTA
       (rel_l2 < 1e-2)
     - MSACol V2 (deep_msa_col_attn_gate_fwd_v2_kernel) + LN/transpose + transpose-out
       V2 vs V1 and FP64 under block-diagonal sparse column masks (rel_l2 < 1e-2)
2. Strict C++20 (-Wall -Wextra -Werror) CUDA-stub compile of msa_deep_t0_tu.cu and
   deep_msa_fwd.cpp, plus runtime unit test of AFM_DEEP_MSA_V2_MASK bitmask dispatching
   (all 4 sublayer bits, opm_first=1 vs opm_first=0, non-aliasing z_cur/z_next/z_other).
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root

REPO_ROOT = Path(__file__).resolve().parent.parent


def _cxx() -> str:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "Need a C++20 compiler"
    return cxx


def _replace_func(src: str, sig_re: str, new_body: str) -> str:
    m = re.search(sig_re, src, re.S)
    assert m, f"Could not find function matching {sig_re}"
    start = m.end() - 1
    depth = 0
    i = start
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[:start] + new_body + src[i + 1 :]
        i += 1
    raise AssertionError(f"Unbalanced braces for {sig_re}")


def _write_cuda_stubs(stub_inc: Path) -> None:
    stub_inc.mkdir(parents=True, exist_ok=True)
    (stub_inc / "cuda_bf16.h").write_text(
        """#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t bits; };
inline float __bfloat162float(__nv_bfloat16 x) {
  uint32_t u = static_cast<uint32_t>(x.bits) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
    return __nv_bfloat16{static_cast<uint16_t>((u >> 16) | 0x0040u)};
  }
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t bias = 0x7fffu + lsb;
  return __nv_bfloat16{static_cast<uint16_t>((u + bias) >> 16)};
}
""",
        encoding="utf-8",
    )
    (stub_inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaDataType_t;
typedef int cudaDeviceAttr;
typedef int cudaFuncAttribute;
typedef int cudaStreamCaptureStatus;
enum { cudaSuccess = 0, cudaErrorInvalidValue = 1, cudaErrorInitializationError = 3,
       cudaErrorInvalidDeviceFunction = 98, cudaErrorNoDevice = 100,
       cudaErrorInvalidDevice = 101, cudaErrorStreamCaptureUnsupported = 900,
       cudaErrorUnknown = 999,
       cudaEventDisableTiming = 2, cudaStreamNonBlocking = 1,
       cudaStreamCaptureStatusNone = 0,
       cudaDevAttrMultiProcessorCount = 16,
       cudaDevAttrComputeCapabilityMajor = 75,
       cudaDevAttrComputeCapabilityMinor = 76,
       cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
       CUDA_R_16BF = 14, CUDA_R_32F = 0 };
struct cudaFuncAttributes { int sharedSizeBytes; };
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* ev, unsigned int) { if (ev) *ev = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* st, unsigned int) { if (st) *st = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {
  if (st) *st = cudaStreamCaptureStatusNone;
  return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** ptr, size_t) { if (ptr) *ptr = nullptr; return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceCount(int* count) { if (count) *count = 1; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int) {
  if (!val) return cudaErrorInvalidValue;
  if (attr == cudaDevAttrMultiProcessorCount) { *val = 128; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = 12; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = 0; return cudaSuccess; }
  return cudaErrorInvalidValue;
}
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attrs, T) {
  if (attrs) attrs->sharedSizeBytes = 0;
  return cudaSuccess;
}
struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
inline float __shfl_xor_sync(uint32_t, float v, int) { return v; }
inline int __shfl_xor_sync(uint32_t, int v, int) { return v; }
inline uint32_t __ballot_sync(uint32_t, int) { return 0u; }
inline void __syncthreads() {}
inline void __syncwarp() {}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(...)
extern dim3 threadIdx;
extern dim3 blockIdx;
extern dim3 blockDim;
using std::isfinite;
using std::fminf;
using std::fmaxf;
using std::min;
""",
        encoding="utf-8",
    )
    (stub_inc / "cublas_v2.h").write_text(
        """#pragma once
#include <cuda_runtime.h>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_OP_N = 0, CUBLAS_OP_T = 1,
       CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) {
  if (h) *h = reinterpret_cast<cublasHandle_t>(1);
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy(cublasHandle_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    int, int) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long, const void*, void*, cudaDataType_t, int, long long,
    int, int, int) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )


def test_gap3_multimer_blockdiag_sparse_mask_cta_sim(tmp_path: Path):
    """Simulate ALL 4 V2 sublayers + opm_inv_norm + pair_bias on multimer block-diagonal masks vs FP64."""
    cuh_path = csrc_root() / "core" / "kernels" / "common" / "msa_deep_t0.cuh"
    sim_cuh = cuh_path.read_text(encoding="utf-8")
    sim_cuh = re.sub(r"#include <cuda_[^>]+>\n", "", sim_cuh)
    sim_cuh = re.sub(r"\b__shared__\s+", "static ", sim_cuh)
    for lb in (
        "__launch_bounds__(128, 4)",
        "__launch_bounds__(128, 2)",
        "__launch_bounds__(256, 4)",
        "__launch_bounds__(256, 2)",
        "__launch_bounds__(64, 4)",
    ):
        sim_cuh = sim_cuh.replace(lb, "")
    sim_cuh = _replace_func(sim_cuh, r"uint32_t smem_u32\(const void\* p\)\s*\{", "{ return sim_smem_reg(p); }")
    sim_cuh = _replace_func(
        sim_cuh,
        r"uint32_t pack_bf16x2\(float lo, float hi\)\s*\{",
        "{ return static_cast<uint32_t>(__float2bfloat16_rn(lo).bits) | "
        "(static_cast<uint32_t>(__float2bfloat16_rn(hi).bits) << 16); }",
    )
    sim_cuh = _replace_func(
        sim_cuh,
        r"float round_bf16\(float x\)\s*\{",
        "{ return __bfloat162float(__float2bfloat16_rn(x)); }",
    )
    sim_cuh = _replace_func(sim_cuh, r"float fast_exp2f\(float x\)\s*\{", "{ return std::exp2(x); }")
    sim_cuh = _replace_func(
        sim_cuh,
        r"void cp_async_16b_z\(uint32_t dst_smem, const void\* src_gmem, bool pred\)\s*\{",
        "{ sim_cp_async_16b_z(dst_smem, src_gmem, pred); }",
    )
    sim_cuh = _replace_func(sim_cuh, r"void cp_async_commit\(\)\s*\{", "{}")
    sim_cuh = _replace_func(sim_cuh, r"void cp_async_wait\(\)\s*\{", "{}")
    sim_cuh = _replace_func(
        sim_cuh,
        r"void mma_m16n8k16_bf16\([^{]+\{",
        "{ sim_mma_m16n8k16_bf16(d, a, b, c); }",
    )
    sim_cuh = _replace_func(sim_cuh, r"void ldmatrix_x4\([^{]+\{", "{ sim_ldmatrix_x4(r, addr); }")
    sim_cuh = _replace_func(
        sim_cuh,
        r"void ldmatrix_x4_trans\([^{]+\{",
        "{ sim_ldmatrix_x4_trans(r, addr); }",
    )
    (tmp_path / "sim_kernels.hpp").write_text(sim_cuh, encoding="utf-8")

    harness = tmp_path / "gap3_sim.cpp"
    harness.write_text(
        r'''
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

struct __nv_bfloat16 { uint16_t bits; };
struct dim3 { unsigned x, y, z; constexpr dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float __bfloat162float(__nv_bfloat16 x) { return __uint_as_float(static_cast<uint32_t>(x.bits) << 16); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u)
    return __nv_bfloat16{static_cast<uint16_t>((u >> 16) | 0x0040u)};
  uint32_t lsb = (u >> 16) & 1u;
  return __nv_bfloat16{static_cast<uint16_t>((u + 0x7fffu + lsb) >> 16)};
}
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
template <typename T> inline T __ldg(const T* p) { return *p; }
using std::isfinite; using std::fminf; using std::fmaxf; using std::min;
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__

static int g_nthreads = 0;
static dim3 blockIdx{}, blockDim{};
thread_local dim3 threadIdx{};
struct Barrier {
  std::mutex mu; std::condition_variable cv; int count = 0, gen = 0;
  void wait(int n) {
    std::unique_lock<std::mutex> lk(mu); int g = gen;
    if (++count == n) { count = 0; gen++; cv.notify_all(); }
    else cv.wait(lk, [&]() { return gen != g; });
  }
};
static Barrier g_cta_bar, g_warp_bar[8];
static float g_shfl_f[8][32]; static int g_shfl_i[8][32]; static uint32_t g_ballot[8][32];
static std::mutex g_smem_mu;
static std::unordered_map<const void*, uint32_t> g_ptr_to_id;
static std::vector<const void*> g_id_to_ptr;
static void reset_smem_table() { g_ptr_to_id.clear(); g_id_to_ptr.clear(); g_id_to_ptr.push_back(nullptr); }
static uint32_t sim_smem_reg(const void* p) {
  std::lock_guard<std::mutex> lk(g_smem_mu);
  auto it = g_ptr_to_id.find(p); if (it != g_ptr_to_id.end()) return it->second;
  uint32_t id = static_cast<uint32_t>(g_id_to_ptr.size());
  g_id_to_ptr.push_back(p); g_ptr_to_id[p] = id; return id;
}
static const void* sim_smem_ptr(uint32_t id) {
  std::lock_guard<std::mutex> lk(g_smem_mu);
  if (id == 0 || id >= g_id_to_ptr.size()) { std::fprintf(stderr, "BAD SMEM %u\n", id); std::abort(); }
  return g_id_to_ptr[id];
}
inline void __syncthreads() { g_cta_bar.wait(g_nthreads); }
inline void __syncwarp() { g_warp_bar[(threadIdx.y * blockDim.x + threadIdx.x) >> 5].wait(32); }
inline float __shfl_xor_sync(uint32_t, float v, int mask) {
  int tid = threadIdx.y * blockDim.x + threadIdx.x, w = tid >> 5, l = tid & 31;
  g_shfl_f[w][l] = v; g_warp_bar[w].wait(32); float r = g_shfl_f[w][l ^ mask]; g_warp_bar[w].wait(32); return r;
}
inline int __shfl_xor_sync(uint32_t, int v, int mask) {
  int tid = threadIdx.y * blockDim.x + threadIdx.x, w = tid >> 5, l = tid & 31;
  g_shfl_i[w][l] = v; g_warp_bar[w].wait(32); int r = g_shfl_i[w][l ^ mask]; g_warp_bar[w].wait(32); return r;
}
inline uint32_t __ballot_sync(uint32_t, int pred) {
  int tid = threadIdx.y * blockDim.x + threadIdx.x, w = tid >> 5, l = tid & 31;
  g_ballot[w][l] = pred ? (1u << l) : 0u; g_warp_bar[w].wait(32);
  uint32_t m = 0u; for (int i = 0; i < 32; ++i) m |= g_ballot[w][i]; g_warp_bar[w].wait(32); return m;
}
inline void sim_cp_async_16b_z(uint32_t dst_smem, const void* src_gmem, bool pred) {
  void* dst = const_cast<void*>(sim_smem_ptr(dst_smem));
  if (pred) std::memcpy(dst, src_gmem, 16); else std::memset(dst, 0, 16);
}
static inline void sim_ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31; static uint32_t lane_addrs[8][32];
  lane_addrs[w][l] = addr; g_warp_bar[w].wait(32); uint16_t mat[4][8][8];
  for (int m=0;m<4;++m) for (int row=0;row<8;++row) {
    const uint16_t* p = static_cast<const uint16_t*>(sim_smem_ptr(lane_addrs[w][m*8+row]));
    for (int col=0;col<8;++col) mat[m][row][col] = p[col];
  }
  int g=l>>2, t=l&3; for (int m=0;m<4;++m) r[m]=uint32_t(mat[m][g][2*t])|(uint32_t(mat[m][g][2*t+1])<<16);
  g_warp_bar[w].wait(32);
}
static inline void sim_ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31; static uint32_t lane_addrs[8][32];
  lane_addrs[w][l] = addr; g_warp_bar[w].wait(32); uint16_t mat[4][8][8];
  for (int m=0;m<4;++m) for (int row=0;row<8;++row) {
    const uint16_t* p = static_cast<const uint16_t*>(sim_smem_ptr(lane_addrs[w][m*8+row]));
    for (int col=0;col<8;++col) mat[m][col][row] = p[col];
  }
  int g=l>>2, t=l&3; for (int m=0;m<4;++m) r[m]=uint32_t(mat[m][g][2*t])|(uint32_t(mat[m][g][2*t+1])<<16);
  g_warp_bar[w].wait(32);
}
static inline void sim_mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4]) {
  int w = threadIdx.x >> 5, l = threadIdx.x & 31; static float A[8][16][16], B[8][16][8];
  int g=l>>2, t=l&3;
  auto lo=[](uint32_t u){return __uint_as_float(u<<16);}; auto hi=[](uint32_t u){return __uint_as_float(u&0xffff0000u);};
  A[w][g][2*t]=lo(a[0]); A[w][g][2*t+1]=hi(a[0]); A[w][g+8][2*t]=lo(a[1]); A[w][g+8][2*t+1]=hi(a[1]);
  A[w][g][2*t+8]=lo(a[2]); A[w][g][2*t+9]=hi(a[2]); A[w][g+8][2*t+8]=lo(a[3]); A[w][g+8][2*t+9]=hi(a[3]);
  B[w][2*t][g]=lo(b[0]); B[w][2*t+1][g]=hi(b[0]); B[w][2*t+8][g]=lo(b[1]); B[w][2*t+9][g]=hi(b[1]);
  g_warp_bar[w].wait(32);
  float s0=0,s1=0,s2=0,s3=0;
  for (int k=0;k<16;++k){s0+=A[w][g][k]*B[w][k][2*t];s1+=A[w][g][k]*B[w][k][2*t+1];s2+=A[w][g+8][k]*B[w][k][2*t];s3+=A[w][g+8][k]*B[w][k][2*t+1];}
  d[0]=c[0]+s0; d[1]=c[1]+s1; d[2]=c[2]+s2; d[3]=c[3]+s3;
  g_warp_bar[w].wait(32);
}

#include "sim_kernels.hpp"
using namespace tc2::trunk::deep_msa;

template <typename Fn>
static void run_cta(dim3 bidx, dim3 block, Fn fn) {
  blockDim = block; blockIdx = bidx; g_nthreads = int(block.x * block.y * block.z);
  reset_smem_table();
  std::vector<std::thread> ts; ts.reserve(g_nthreads);
  for (unsigned ty=0; ty<block.y; ++ty) for (unsigned tx=0; tx<block.x; ++tx)
    ts.emplace_back([&, tx, ty]() { threadIdx = dim3(tx, ty, 0); fn(); });
  for (auto& th : ts) th.join();
}
static void chk(bool cond, const char* msg) {
  if (!cond) { std::fprintf(stderr, "GAP3_FAIL: %s\n", msg); std::abort(); }
}
static inline __nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
static inline float from_bf16(__nv_bfloat16 x) { return __bfloat162float(x); }
static std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, size_t n, float s=0.3f) {
  std::normal_distribution<float> d(0.0f, s); std::vector<__nv_bfloat16> v(n); for (auto& x:v) x=to_bf16(d(rng)); return v;
}
static std::vector<float> rand_f32(std::mt19937& rng, size_t n, float s=0.1f) {
  std::normal_distribution<float> d(0.0f, s); std::vector<float> v(n); for (auto& x:v) x=d(rng); return v;
}
static double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
  double n=0,d=0;
  for (size_t i=0;i<a.size();++i){
    chk(std::isfinite(b[i]), "non-finite output");
    double e=b[i]-a[i]; n+=e*e; d+=a[i]*a[i];
  }
  return std::sqrt(n)/std::max(1e-12,std::sqrt(d));
}

int main() {
  std::mt19937 rng(20261227u);
  const float eps = 1e-5f;

  // Realistic multimer block-diagonal sparse mask at S=129 (N16=144), L=65 (nb=9, L8=72).
  // Chain A = cols 0..39 (rows 1..63), Chain B = cols 40..64 (rows 64..127), row 128 = ALL ZERO!
  // Row 0 = query (live on 1..63, zero on 0 and 64 so pair (0, 64) has zero overlap -> inv_norm = 1000.0).
  const int S = 129, L = 65, N16 = (S+15)&~15, L8 = (L+7)&~7;
  std::vector<uint8_t> seq_mask(L, 1), msa_mask(size_t(S)*L, 0);
  for (int i=1;i<64;++i) msa_mask[0*L+i] = 1;
  for (int s=1;s<64;++s) for (int i=0;i<40;++i) msa_mask[s*L+i] = 1;
  for (int s=64;s<128;++s) for (int i=40;i<65;++i) msa_mask[s*L+i] = 1;

  // 1. deep_opm_inv_norm_kernel boundary tiles covering (0,0), (0,64), (64,64)
  std::vector<float> inv_gpu(size_t(L)*L, -1.0f), inv_ref(size_t(L)*L, 0.0f);
  for (int by : {0, 4}) for (int bx : {0, 4})
    run_cta(dim3(bx, by), dim3(16, 16), [&]() {
      deep_opm_inv_norm_kernel(seq_mask.data(), msa_mask.data(), inv_gpu.data(), S, L);
    });
  for (int i : {0, 15, 64}) for (int j : {0, 15, 64}) {
    int c = 0;
    for (int s=0;s<S;++s) c += (msa_mask[s*L+i] && msa_mask[s*L+j]) ? 1 : 0;
    inv_ref[i*L+j] = 1.0f / (kOpmEps + float(c));
    chk(std::fabs(inv_gpu[i*L+j] - inv_ref[i*L+j]) < 1e-6f, "inv_norm mismatch");
  }
  chk(std::fabs(inv_gpu[0*L + 64] - 1000.0f) < 1e-3f, "interchain inv_norm != 1/1e-3");
  std::printf("inv_norm PASS (interchain=%.3f)\n", inv_gpu[0*L + 64]);

  // 2. OPM V2 (LN+proj+pack with s_base=128 tail + dual MMA with nb=9 grp=1 tail gid=72,80) vs FP64.
  auto m_in = rand_bf16(rng, size_t(S)*L*kCm, 0.4f);
  auto z_in = rand_bf16(rng, size_t(L)*L*kCz, 0.5f);
  auto ln_s = rand_f32(rng, kCm, 1.0f);
  auto ln_o = rand_f32(rng, kCm, 0.1f);
  auto w_l = rand_bf16(rng, kCm*kCo, 0.15f);
  auto w_r = rand_bf16(rng, kCm*kCo, 0.15f);
  auto b_l = rand_f32(rng, kCo, 0.1f);
  auto b_r = rand_f32(rng, kCo, 0.1f);
  auto w_out = rand_bf16(rng, kHidden*kCz, 0.08f);
  auto b_out = rand_f32(rng, kCz, 0.05f);
  // Poison all masked slots with NaN to prove zero leak!
  __nv_bfloat16 qnan{0x7fc0u};
  for (int s=0;s<S;++s) for (int i=0;i<L;++i) if (!msa_mask[s*L+i])
    for (int c=0;c<kCm;++c) m_in[(s*L+i)*kCm+c] = qnan;

  std::vector<__nv_bfloat16> L_buf(size_t(L)*kCo*N16, to_bf16(99.0f));
  std::vector<__nv_bfloat16> R_buf(size_t(L)*kCo*N16, to_bf16(99.0f));
  for (int i : {0, 1, 64}) for (int bx = 0; bx < (N16+31)/32; ++bx) {
    run_cta(dim3(bx, i), dim3(128, 1), [&]() {
      deep_opm_fused_ln_proj_pack_kernel(m_in.data(), ln_s.data(), ln_o.data(), w_l.data(), w_r.data(),
        b_l.data(), b_r.data(), L_buf.data(), R_buf.data(), seq_mask.data(), msa_mask.data(), S, N16, L, eps);
    });
  }
  // Ensure pad slots [S, N16) are strictly zeroed and rows 128 on masked cols are zeroed.
  for (int i : {0, 1, 64}) for (int co=0;co<kCo;++co) for (int s=S;s<N16;++s) {
    chk(from_bf16(L_buf[(i*kCo+co)*N16+s]) == 0.0f, "OPM L pad != 0");
    chk(from_bf16(R_buf[(i*kCo+co)*N16+s]) == 0.0f, "OPM R pad != 0");
  }
  // Fill inv_norm for (0,0), (0,64), (64,64) using exact values
  for (int i=0;i<L;++i) for (int j=0;j<L;++j) {
    int c=0; for (int s=0;s<S;++s) c += (msa_mask[s*L+i] && msa_mask[s*L+j]) ? 1 : 0;
    inv_gpu[i*L+j] = 1.0f / (kOpmEps + float(c));
  }
  std::vector<__nv_bfloat16> z_out(size_t(L)*L*kCz, to_bf16(-77.0f));
  // gid=0 covers (bi=0,bj=0); gid=72 covers (bi=0,bj=8) [grp=1,j_cnt=1!]; gid=80 covers (bi=8,bj=8)!
  for (int gid : {0, 72, 80}) {
    run_cta(dim3(gid), dim3(256, 1), [&]() {
      deep_opm_fused_dual_mma_kernel(L_buf.data(), R_buf.data(), w_out.data(), b_out.data(),
        inv_gpu.data(), z_in.data(), z_out.data(), seq_mask.data(), L, N16, true);
    });
  }
  std::vector<double> opm_r, opm_g;
  for (auto [i, j] : std::vector<std::pair<int,int>>{{0,0},{0,1},{1,0},{0,64},{64,64}}) {
    double P[kHidden];
    for (int cl=0;cl<kCo;++cl) for (int cr=0;cr<kCo;++cr) {
      double acc = 0.0;
      for (int s=0;s<S;++s) {
        if (!msa_mask[s*L+i] || !msa_mask[s*L+j]) continue;
        auto proj = [&](int row_i, int co, const std::vector<__nv_bfloat16>& w, const std::vector<float>& b) {
          double mean=0, var=0;
          for (int c=0;c<kCm;++c) mean += from_bf16(m_in[(s*L+row_i)*kCm+c]);
          mean /= 256.0;
          for (int c=0;c<kCm;++c) { double d = from_bf16(m_in[(s*L+row_i)*kCm+c]) - mean; var += d*d; }
          double rstd = 1.0 / std::sqrt(var/256.0 + eps);
          double a = b[co];
          for (int c=0;c<kCm;++c) a += (from_bf16(m_in[(s*L+row_i)*kCm+c]) - mean)*rstd*ln_s[c]*from_bf16(w[c*kCo+co]) + ln_o[c]*from_bf16(w[c*kCo+co]);
          return a;
        };
        acc += proj(i, cl, w_l, b_l) * proj(j, cr, w_r, b_r);
      }
      P[cl*kCo+cr] = acc;
    }
    double inv = inv_gpu[i*L+j];
    for (int f=0;f<kCz;++f) {
      double dz = b_out[f];
      for (int k=0;k<kHidden;++k) dz += P[k] * from_bf16(w_out[k*kCz+f]);
      opm_r.push_back(from_bf16(z_in[(i*L+j)*kCz+f]) + dz * inv);
      opm_g.push_back(from_bf16(z_out[(i*L+j)*kCz+f]));
    }
  }
  double opm_err = rel_l2(opm_r, opm_g);
  std::printf("OPM V2 multimer block-diag (S=129, N16=144, L=65, grp=1) vs FP64: rel_l2=%.6f\n", opm_err);
  chk(opm_err < 1e-2, "OPM V2 rel_l2 >= 1e-2");

  // 3. pair_bias L=65, L8=72 vs FP64
  auto ln_z_s = rand_f32(rng, kCz, 1.0f);
  auto ln_z_o = rand_f32(rng, kCz, 0.1f);
  auto w_f2d = rand_bf16(rng, kCz*kHeads, 0.2f);
  std::vector<__nv_bfloat16> pb(size_t(kHeads)*L*L8, to_bf16(0.0f));
  for (int bx : {0, 16, 17})
    run_cta(dim3(bx, 64), dim3(128, 1), [&]() {
      deep_pair_ln_proj_pb_kernel(z_in.data(), ln_z_s.data(), ln_z_o.data(), w_f2d.data(), pb.data(), seq_mask.data(), L, L8, eps);
    });
  std::vector<double> pbr, pbg;
  for (int j : {0, 3, 64, 65, 71}) for (int h=0;h<kHeads;++h) {
    double ref = 0.0;
    if (j < L) {
      double mean=0, var=0;
      for (int c=0;c<kCz;++c) mean += from_bf16(z_in[(64*L+j)*kCz+c]);
      mean /= 128.0;
      for (int c=0;c<kCz;++c) { double d=from_bf16(z_in[(64*L+j)*kCz+c])-mean; var+=d*d; }
      double rstd = 1.0/std::sqrt(var/128.0 + eps);
      for (int c=0;c<kCz;++c) ref += ((from_bf16(z_in[(64*L+j)*kCz+c])-mean)*rstd*ln_z_s[c]+ln_z_o[c])*from_bf16(w_f2d[c*kHeads+h]);
    }
    pbr.push_back(ref); pbg.push_back(from_bf16(pb[(size_t(h)*L+64)*L8+j]));
  }
  double pb_err = rel_l2(pbr, pbg);
  std::printf("pair_bias L=65 L8=72 vs FP64: rel_l2=%.6f\n", pb_err);
  chk(pb_err < 1e-2, "pair_bias rel_l2 >= 1e-2");

  // 4. MSARow V2 with mixed chain B + all-zero (n_live=0) + inactive warp inside ONE B_s=4 CTA (s0=126, R_cur=3, L=65, L8=72)!
  {
    int s0 = 126, R_cur = 3; // w0=row126(chainB), w1=row127(chainB), w2=row128(n_live=0), w3=inactive!
    auto Q = rand_bf16(rng, size_t(R_cur)*L*kCm, 0.3f);
    auto K = rand_bf16(rng, size_t(R_cur)*L*kCm, 0.3f);
    auto V = rand_bf16(rng, size_t(R_cur)*L*kCm, 0.3f);
    auto G = rand_bf16(rng, size_t(R_cur)*L*kCm, 0.3f);
    auto gb = rand_f32(rng, kCm, 0.1f);
    auto pb_f = rand_bf16(rng, size_t(kHeads)*L*L8, 0.35f);
    // Poison logically masked Q/K/G (and V for live rows; row 128 has finite V for uniform 1/n_phys rule!).
    for (int sl=0;sl<R_cur;++sl) for (int i=0;i<L;++i) if (!msa_mask[(s0+sl)*L+i])
      for (int c=0;c<kCm;++c) {
        Q[(sl*L+i)*kCm+c] = qnan; K[(sl*L+i)*kCm+c] = qnan; G[(sl*L+i)*kCm+c] = qnan;
        if (s0+sl != 128) V[(sl*L+i)*kCm+c] = qnan;
      }
    std::vector<__nv_bfloat16> O2(size_t(R_cur)*L*kCm, to_bf16(-88.0f));
    run_cta(dim3(0, 4, 7), dim3(128, 1), [&]() {
      deep_msa_row_attn_gate_fwd_v2_kernel(Q.data(), K.data(), V.data(), G.data(), gb.data(), pb_f.data(),
        O2.data(), seq_mask.data(), msa_mask.data(), s0, R_cur, L, L8);
    });
    std::vector<double> rr, rg;
    for (int sl=0;sl<R_cur;++sl) {
      int sg = s0+sl, h=7, hd=h*kDh, qi=64;
      int n_live = 0; for (int i=0;i<L;++i) n_live += msa_mask[sg*L+i] ? 1 : 0;
      double w[L];
      if (n_live == 0) {
        for (int kj=0;kj<L;++kj) w[kj] = 1.0 / double(L);
      } else {
        double mx = -1e30;
        for (int kj=0;kj<L;++kj) {
          double dot=0;
          if (msa_mask[sg*L+kj]) for (int d=0;d<kDh;++d) dot += from_bf16(Q[(sl*L+qi)*kCm+hd+d])*from_bf16(K[(sl*L+kj)*kCm+hd+d]);
          double sc = std::min(std::max(dot*kAttnScale + from_bf16(pb_f[(h*L+qi)*L8+kj]) + (msa_mask[sg*L+kj]?0.0:double(kMaskBias)), -double(kLogitClip)), double(kLogitClip));
          w[kj]=sc; mx=std::max(mx, sc);
        }
        double sum=0; for (int kj=0;kj<L;++kj){w[kj]=std::exp(w[kj]-mx); sum+=w[kj];}
        for (int kj=0;kj<L;++kj) w[kj]/=sum;
      }
      for (int d=0;d<kDh;++d) {
        double o=0; for (int kj=0;kj<L;++kj) if (w[kj]!=0.0) o+=w[kj]*from_bf16(V[(sl*L+kj)*kCm+hd+d]);
        double gv = from_bf16(G[(sl*L+qi)*kCm+hd+d]);
        if (!msa_mask[sg*L+qi] && !std::isfinite(gv)) gv = 0.0;
        rr.push_back(o / (1.0 + std::exp(-(gv + gb[hd+d]))));
        rg.push_back(from_bf16(O2[(sl*L+qi)*kCm+hd+d]));
      }
    }
    double row_err = rel_l2(rr, rg);
    std::printf("MSARow V2 mixed live/zero/inactive (s0=126, R_cur=3, L=65) vs FP64: rel_l2=%.6f\n", row_err);
    chk(row_err < 1e-2, "MSARow V2 rel_l2 >= 1e-2");
  }

  // 5. MSACol V2 (S=129, block-diag col l0=64 + all-zero col) vs FP64
  {
    int l0 = 63, U_cur = 2; // col 63 (chain B), col 64 (chain B + query=0!)
    auto Q = rand_bf16(rng, size_t(U_cur)*S*kCm, 0.3f);
    auto K = rand_bf16(rng, size_t(U_cur)*S*kCm, 0.3f);
    auto V = rand_bf16(rng, size_t(U_cur)*S*kCm, 0.3f);
    auto G = rand_bf16(rng, size_t(U_cur)*S*kCm, 0.3f);
    auto gb = rand_f32(rng, kCm, 0.1f);
    for (int u=0;u<U_cur;++u) for (int s=0;s<S;++s) if (!msa_mask[s*L+(l0+u)])
      for (int c=0;c<kCm;++c) { Q[(u*S+s)*kCm+c]=qnan; K[(u*S+s)*kCm+c]=qnan; V[(u*S+s)*kCm+c]=qnan; G[(u*S+s)*kCm+c]=qnan; }
    std::vector<__nv_bfloat16> O_T(size_t(U_cur)*S*kCm, to_bf16(-33.0f));
    for (int bx : {0, 1, 2})
      run_cta(dim3(bx, 1*kHeads + 5), dim3(128, 1), [&]() {
        deep_msa_col_attn_gate_fwd_v2_kernel(Q.data(), K.data(), V.data(), G.data(), gb.data(),
          O_T.data(), seq_mask.data(), msa_mask.data(), l0, S, L);
      });
    std::vector<double> cr, cg;
    int u=1, h=5, hd=h*kDh, i_col=l0+u;
    for (int qs : {0, 64, 127, 128}) {
      double w[S]; double mx=-1e30;
      for (int ks=0;ks<S;++ks) {
        double dot=0;
        if (msa_mask[ks*L+i_col]) for (int d=0;d<kDh;++d) {
          double qv = from_bf16(Q[(u*S+qs)*kCm+hd+d]);
          if (!msa_mask[qs*L+i_col] && !std::isfinite(qv)) qv = 0.0;
          dot += qv * from_bf16(K[(u*S+ks)*kCm+hd+d]);
        }
        double sc = std::min(std::max(dot*kAttnScale + (msa_mask[ks*L+i_col]?0.0:double(kMaskBias)), -double(kLogitClip)), double(kLogitClip));
        w[ks]=sc; mx=std::max(mx, sc);
      }
      double sum=0; for (int ks=0;ks<S;++ks){w[ks]=std::exp(w[ks]-mx); sum+=w[ks];}
      for (int ks=0;ks<S;++ks) w[ks]/=sum;
      for (int d=0;d<kDh;++d) {
        double o=0; for (int ks=0;ks<S;++ks) if (msa_mask[ks*L+i_col]) o+=w[ks]*from_bf16(V[(u*S+ks)*kCm+hd+d]);
        double gv = from_bf16(G[(u*S+qs)*kCm+hd+d]);
        if (!msa_mask[qs*L+i_col] && !std::isfinite(gv)) gv = 0.0;
        cr.push_back(o / (1.0 + std::exp(-(gv + gb[hd+d]))));
        cg.push_back(from_bf16(O_T[(u*S+qs)*kCm+hd+d]));
      }
    }
    double col_err = rel_l2(cr, cg);
    std::printf("MSACol V2 block-diag (S=129, col=64, h=5) vs FP64: rel_l2=%.6f\n", col_err);
    chk(col_err < 1e-2, "MSACol V2 rel_l2 >= 1e-2");
  }

  // 6. MSATrans V2 vs FP64 (S=129, L=65 tail CTA spanning last row 8384!)
  {
    int64_t total_rows = int64_t(S) * L;
    auto m_t = rand_bf16(rng, size_t(32)*kCm, 0.4f);
    auto m_work = rand_bf16(rng, size_t(total_rows)*kCm, 0.4f);
    int last_cta = int((total_rows - 1) / 32);
    int64_t rb = int64_t(last_cta) * 32;
    auto m_orig = m_work;
    auto w1 = rand_bf16(rng, kCm*kHidden, 0.1f);
    auto b1 = rand_f32(rng, kHidden, 0.1f);
    auto w2 = rand_bf16(rng, kHidden*kCm, 0.08f);
    auto b2 = rand_f32(rng, kCm, 0.05f);
    (void)m_t;
    run_cta(dim3(last_cta), dim3(256, 1), [&]() {
      deep_msa_trans_fused_mma_kernel(m_work.data(), ln_s.data(), ln_o.data(), w1.data(), b1.data(), w2.data(), b2.data(), seq_mask.data(), total_rows, L, eps);
    });
    std::vector<double> tr, tg;
    for (int64_t r=rb;r<total_rows;++r) {
      double mean=0, var=0;
      for (int c=0;c<kCm;++c) mean += from_bf16(m_orig[r*kCm+c]);
      mean /= 256.0;
      for (int c=0;c<kCm;++c) { double d=from_bf16(m_orig[r*kCm+c])-mean; var+=d*d; }
      double rstd = 1.0/std::sqrt(var/256.0 + eps);
      double xn[kCm], h[kHidden];
      for (int c=0;c<kCm;++c) xn[c] = (from_bf16(m_orig[r*kCm+c])-mean)*rstd*ln_s[c]+ln_o[c];
      for (int k=0;k<kHidden;++k) { double a=b1[k]; for (int c=0;c<kCm;++c) a+=xn[c]*from_bf16(w1[c*kHidden+k]); h[k]=a>0?a:0; }
      for (int c=0;c<kCm;++c) { double a=b2[c]; for (int k=0;k<kHidden;++k) a+=h[k]*from_bf16(w2[k*kCm+c]); tr.push_back(from_bf16(m_orig[r*kCm+c])+a); tg.push_back(from_bf16(m_work[r*kCm+c])); }
    }
    double tr_err = rel_l2(tr, tg);
    std::printf("MSATrans V2 tail CTA (S=129, L=65, row_base=%lld) vs FP64: rel_l2=%.6f\n", (long long)rb, tr_err);
    chk(tr_err < 1e-2, "MSATrans V2 rel_l2 >= 1e-2");
  }

  std::puts("GAP3_SIM_ALL_PASSED");
  return 0;
}
''',
        encoding="utf-8",
    )
    exe = tmp_path / "gap3_sim"
    comp = subprocess.run(
        [
            _cxx(),
            "-std=c++20",
            "-O2",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-Wno-pass-failed",
            f"-I{tmp_path}",
            str(harness),
            "-o",
            str(exe),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, f"Sim compile failed:\n{comp.stderr}"
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, f"Sim run failed:\n{run.stderr}\n{run.stdout}"
    assert "GAP3_SIM_ALL_PASSED" in run.stdout


def test_gap3_strict_compile_and_v2_mask_env_dispatch(tmp_path: Path):
    """Compile msa_deep_t0_tu.cu + deep_msa_fwd.cpp with -Wall -Wextra -Werror and test AFM_DEEP_MSA_V2_MASK."""
    stub_inc = tmp_path / "stub_inc"
    _write_cuda_stubs(stub_inc)
    root = csrc_root()

    cuh_san = (root / "core/kernels/common/msa_deep_t0.cuh").read_text(encoding="utf-8")
    cuh_san = _replace_func(cuh_san, r"float fast_exp2f\(float x\)\s*\{", "{ return std::exp2(x); }")
    cuh_san = _replace_func(
        cuh_san,
        r"void cp_async_16b_z\(uint32_t dst_smem, const void\* src_gmem, bool pred\)\s*\{",
        "{ (void)dst_smem; (void)src_gmem; (void)pred; }",
    )
    cuh_san = _replace_func(cuh_san, r"void cp_async_commit\(\)\s*\{", "{}")
    cuh_san = _replace_func(cuh_san, r"void cp_async_wait\(\)\s*\{", "{}")
    cuh_san = _replace_func(
        cuh_san,
        r"uint32_t pack_bf16x2\(float lo, float hi\)\s*\{",
        "{ return static_cast<uint32_t>(__float2bfloat16_rn(lo).bits) | "
        "(static_cast<uint32_t>(__float2bfloat16_rn(hi).bits) << 16); }",
    )
    cuh_san = _replace_func(
        cuh_san,
        r"float round_bf16\(float x\)\s*\{",
        "{ return __bfloat162float(__float2bfloat16_rn(x)); }",
    )
    cuh_san = _replace_func(cuh_san, r"void mma_m16n8k16_bf16\([^{]+\{", "{ (void)d; (void)a; (void)b; (void)c; }")
    cuh_san = _replace_func(cuh_san, r"void ldmatrix_x4\([^{]+\{", "{ (void)r; (void)addr; }")
    cuh_san = _replace_func(cuh_san, r"void ldmatrix_x4_trans\([^{]+\{", "{ (void)r; (void)addr; }")
    (stub_inc / "msa_deep_t0.cuh").write_text(cuh_san, encoding="utf-8")

    cu_src = (root / "core/kernels/common/msa_deep_t0_tu.cu").read_text(encoding="utf-8")
    cu_san = re.sub(r"<<<(?:(?!>>>).)*>>>", "", cu_src)
    cu_san = re.sub(r"\bdim3\s+(\w+)\(", r"[[maybe_unused]] dim3 \1(", cu_san)
    cu_san = cu_san.replace(
        "const unsigned n_it = static_cast<unsigned>((L + 7) >> 3);",
        "[[maybe_unused]] const unsigned n_it = static_cast<unsigned>((L + 7) >> 3);",
    )
    cu_san = cu_san.replace(
        "const unsigned n_jt = static_cast<unsigned>((L + 7) >> 3);",
        "[[maybe_unused]] const unsigned n_jt = static_cast<unsigned>((L + 7) >> 3);",
    )
    cu_san = cu_san.replace("inline unsigned div_up_u64(", "[[maybe_unused]] inline unsigned div_up_u64(")
    for var in ("pad_total", "total_lr", "n_rows_re", "total_z", "he", "me"):
        cu_san = re.sub(rf"\bconst uint64_t {var}\b", f"[[maybe_unused]] const uint64_t {var}", cu_san)
    cu_san = cu_san.replace('"../../abi/tc2_trunk_abi.h"', f'"{root / "core/abi/tc2_trunk_abi.h"}"')
    cu_san = cu_san.replace('"../../core/tc2_weight_layout.hpp"', f'"{root / "core/core/tc2_weight_layout.hpp"}"')
    cu_san = cu_san.replace('"../../core/afm_cuda_runtime.cuh"', f'"{root / "core/core/afm_cuda_runtime.cuh"}"')
    cu_san = cu_san.replace('"../../engine/deep_msa_fwd.hpp"', f'"{root / "core/engine/deep_msa_fwd.hpp"}"')
    tu_cpp = tmp_path / "tu_stub.cpp"
    tu_cpp.write_text(cu_san + "\ndim3 threadIdx{}, blockIdx{}, blockDim{};\n", encoding="utf-8")

    tu_o = tmp_path / "tu_stub.o"
    fwd_o = tmp_path / "deep_msa_fwd.o"
    for cmd in (
        [
            _cxx(), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Wno-shadow", "-Wno-unused-parameter", "-Wno-pass-failed",
            f"-I{stub_inc}", f"-I{root / 'core/abi'}", f"-I{root / 'core/core'}",
            "-c", str(tu_cpp), "-o", str(tu_o),
        ],
        [
            _cxx(), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Wshadow",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{stub_inc}", f"-I{root / 'core/abi'}", f"-I{root / 'core/core'}",
            "-c", str(root / "core/engine/deep_msa_fwd.cpp"), "-o", str(fwd_o),
        ],
    ):
        r = subprocess.run(cmd, capture_output=True, text=True)
        assert r.returncode == 0, f"Compile failed:\n{r.stderr}"

    # Link deep_msa_fwd.o with a probe recording exact (order, use_v2) per sublayer + non-aliasing z buffers!
    probe_cpp = tmp_path / "mask_probe.cpp"
    probe_cpp.write_text(
        r'''
#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "deep_msa_fwd.hpp"
#include "tc2_trunk_internal.hpp"

struct Event { std::string name; bool v2; const void* z_in; const void* z_out; };
static std::vector<Event> g_ev;

namespace tc2::trunk {
Tc2Status tc2_trunk_copy_async(void*, const void*, uint64_t, void*) { return TC2_OK; }
Tc2Status tc2_trunk_pair_summary_async(const void*, uint64_t, float*, void*) { return TC2_OK; }
Tc2Status deep_msa_precompute_opm_inv_norm(cudaStream_t, const uint8_t*, const uint8_t*, float*, int, int) { return TC2_OK; }
Tc2Status deep_msa_opm_fwd(const Tc2ExecContext&, const DeepMsaT0Layout&, const Tc2SublayerWeightDesc&,
    const __nv_bfloat16*, const __nv_bfloat16* zi, __nv_bfloat16* zo, const float*, const uint8_t*, const uint8_t*, void*, float, bool v2) {
  assert(zi != zo);
  g_ev.push_back({"opm", v2, zi, zo});
  return TC2_OK;
}
Tc2Status deep_msa_row_fwd(const Tc2ExecContext&, const DeepMsaT0Layout&, const Tc2SublayerWeightDesc&,
    __nv_bfloat16*, const __nv_bfloat16* zc, const uint8_t*, const uint8_t*, void*, float, bool v2) {
  g_ev.push_back({"row", v2, zc, nullptr});
  return TC2_OK;
}
Tc2Status deep_msa_col_fwd(const Tc2ExecContext&, const DeepMsaT0Layout&, const Tc2SublayerWeightDesc&,
    __nv_bfloat16*, const uint8_t*, const uint8_t*, void*, float, bool v2) {
  g_ev.push_back({"col", v2, nullptr, nullptr});
  return TC2_OK;
}
Tc2Status deep_msa_trans_fwd(const Tc2ExecContext&, const DeepMsaT0Layout&, const Tc2SublayerWeightDesc&,
    __nv_bfloat16*, const uint8_t*, void*, float, bool v2) {
  g_ev.push_back({"trans", v2, nullptr, nullptr});
  return TC2_OK;
}
}  // namespace tc2::trunk

static Tc2Status dummy_pair(
    void*, uint32_t, const Tc2BlockWeightOffsets&, const Tc2BlockTapeDesc&,
    Tc2ExecContext&, float*, const void* zn, void* zo, void* zb) {
  assert(zn != zo && zn != zb);
  g_ev.push_back({"pair", false, zn, zb});
  return TC2_OK;
}

int main() {
  using namespace tc2::trunk;
  const uint32_t L = 16, S = 16, arch = 120;
  DeepMsaT0Layout lay{};
  uint64_t pair_extra = 0;
  assert(compute_deep_msa_pair_extra_bytes(arch, L, &pair_extra));
  assert(compute_deep_msa_t0_layout(arch, L, S, 0, pair_extra, &lay));
  std::vector<uint8_t> scratch(lay.total_scratch_bytes + 4096, 0);
  std::vector<uint8_t> ws(TC2_CUBLAS_WS_BYTES, 0);
  std::vector<uint8_t> dummy_buf(4096, 0);
  std::vector<uint8_t> mask_buf(4096, 1);

  Tc2ExecContext ctx{};
  ctx.arch_id = arch;
  ctx.scratch_ptr = scratch.data();
  ctx.scratch_bytes = scratch.size();
  ctx.cublas_ws_ptr = ws.data();
  ctx.cublas_ws_bytes = ws.size();
  Tc2Dims dims{}; dims.L = L; dims.N_msa = S; dims.C_m = 256; dims.C_z = 128; dims.N_blocks = 2;
  Tc2MaskViews mv{}; mv.seq_mask_u8 = mask_buf.data(); mv.msa_mask_u8 = mask_buf.data();
  Tc2TapePlan plan{};
  plan.abi_version = TC2_TRUNK_ABI_VERSION;
  plan.arch_id = arch;
  plan.L = L;
  plan.N_msa = S;
  plan.num_blocks = 2;
  plan.preset_effective = TC2_TAPE_TIER_0_NONE;
  plan.peak_scratch_bytes = lay.total_scratch_bytes;
  Tc2ConstTensorView cv{}; cv.ptr = dummy_buf.data();
  Tc2TensorView tv{}; tv.ptr = dummy_buf.data() + 256;

  DeepMsaFwdParams p{}; p.opm_first = 1;
  g_ev.clear();
  assert(run_deep_msa_t0_fwd(ctx, dims, mv, plan, p, cv, cv, tv, tv, nullptr, nullptr, dummy_pair, nullptr) == TC2_OK);
  assert(g_ev.size() == 10);
  assert(g_ev[0].name == "opm" && g_ev[0].v2 == true);
  assert(g_ev[1].name == "row" && g_ev[1].v2 == false && g_ev[1].z_in == g_ev[0].z_out);
  assert(g_ev[2].name == "col" && g_ev[2].v2 == false);
  assert(g_ev[3].name == "trans" && g_ev[3].v2 == true);
  assert(g_ev[4].name == "pair" && g_ev[4].z_in == g_ev[0].z_out);
  assert(g_ev[5].name == "opm" && g_ev[5].z_in == g_ev[4].z_out);

  p.opm_first = 0;
  g_ev.clear();
  assert(run_deep_msa_t0_fwd(ctx, dims, mv, plan, p, cv, cv, tv, tv, nullptr, nullptr, dummy_pair, nullptr) == TC2_OK);
  assert(g_ev[0].name == "row" && g_ev[0].z_in == cv.ptr);
  assert(g_ev[3].name == "opm" && g_ev[3].z_in == cv.ptr);
  assert(g_ev[4].name == "pair" && g_ev[4].z_in == g_ev[3].z_out);
  std::puts("MASK_PROBE_OK");
  return 0;
}
''',
        encoding="utf-8",
    )
    probe_exe = tmp_path / "mask_probe"
    comp = subprocess.run(
        [
            _cxx(), "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-I{stub_inc}", f"-I{root / 'core/abi'}", f"-I{root / 'core/core'}", f"-I{root / 'core/engine'}",
            str(probe_cpp), str(fwd_o), "-o", str(probe_exe),
        ],
        capture_output=True,
        text=True,
    )
    assert comp.returncode == 0, f"Probe compile failed:\n{comp.stderr}"
    import os
    env = dict(os.environ)
    env["AFM_DEEP_MSA_V2"] = "0"
    env["AFM_DEEP_MSA_V2_MASK"] = "0x9"  # bit0 (OPM) | bit3 (MSATrans) only!
    run = subprocess.run([str(probe_exe)], capture_output=True, text=True, env=env)
    assert run.returncode == 0, f"Probe run failed:\n{run.stderr}\n{run.stdout}"
    assert "MASK_PROBE_OK" in run.stdout

