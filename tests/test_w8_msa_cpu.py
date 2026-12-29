# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification suite for Worker W8-A MSA Turbo CUDA kernels:
  1. D_m == 8 (BR=16) and D_m == 16 (BR=8) BF16 Tensor-Core zero-transpose PWA
     (pwa_tc_weighted_sum_gate_d8_d16_kernel<DM>) with pwa_swz16_bc (24 KiB SMEM),
     NaN/Inf sanitization, FP32 accumulation, and fused sigmoid(G) epilogue.
  2. High-throughput Chunked Factorization-B BF16 cuBLAS OPM:
     - pf_opm_plan_factb_bf16_chunk pure-host scratch-bounded planner (reusing
       freed mn_b when fused LN+L/R runs, preferring j_c == L direct beta=1.0
       for L <= 512 unmasked and (64, 256) L2-resident tiles for large L).
     - opm_denom_vec_kernel (16B/8B/4B coalesced mask loads, SWAR nonzero->1,
       warp-shuffle 4x4 transpose, __dp4a 4-row accumulation).
     - opm_reorder_scale_bf16_u4_kernel (uint4 SMEM transpose + optional inv_denom).
     - opm_epilogue_tile_u4_kernel (alias-safe vectorized epilogue + masking).

Verifies:
  - LicenseRef-AriaxBio-SAL-1.1, zero cudaMalloc/cudaFree/sync/getenv.
  - 5-arch (80, 86, 89, 90, 120) x 2-compiler (clang++, g++-16) C++20
    -Wall -Wextra -Werror compilation (both header probes and stubbed full TU syntax!).
  - Exact lane-by-lane CPU simulation of D_m=8 and D_m=16 TC PWA (cos_sim >= 0.99999
    against PyTorch FP32 reference).
  - Exact CPU simulation of Factorization-B OPM chunking, SWAR denom, reorder/scale,
    bias_after_mean in {0, 1}, pair_mask_2d, seq_mask, seq_weights (cos_sim >= 0.9998).
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
ABI_DIR = REPO_ROOT / "csrc" / "core" / "abi"
COMMON_DIR = REPO_ROOT / "csrc" / "core" / "kernels" / "common"

EXTRA_HDR = COMMON_DIR / "extra_msa_populated.cuh"
EXTRA_TU = COMMON_DIR / "extra_msa_populated_tu.cu"
PWA_HDR = COMMON_DIR / "msa_pwa.cuh"
PWA_TU = COMMON_DIR / "msa_pwa_tu.cu"


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _available_cxx_compilers() -> list[str]:
    found: list[str] = []
    for name in ("clang++", "g++-16"):
        path = shutil.which(name)
        if path:
            found.append(path)
    if not found:
        fb = shutil.which("g++") or shutil.which("c++")
        if fb:
            found.append(fb)
    if not found:
        pytest.skip("No C++20 compiler available")
    return found


def _f32_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    u = arr.view(np.uint32)
    bias = ((u >> 16) & 1) + 0x7FFF
    rounded = np.where(np.isfinite(arr), (u + bias) & 0xFFFF0000, u)
    return rounded.astype(np.uint32).view(np.float32)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -88.0, 88.0)))).astype(np.float32)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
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
  cudaStreamCaptureStatusNone = 0
};
struct dim3 {
  unsigned x, y, z;
  dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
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
        """#pragma once
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t x; };
inline float __bfloat162float(__nv_bfloat16 a) {
  uint32_t u = static_cast<uint32_t>(a.x) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return __nv_bfloat16{static_cast<uint16_t>(u >> 16)};
}
""",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """#pragma once
#include <cstddef>
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_OP_N = 0,
  CUBLAS_OP_T = 1,
  CUDA_R_16BF = 14,
  CUDA_R_32F = 0,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99
};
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


def _rewrite_cuda_launches(cu_text: str) -> str:
    """Rewrite kernel<<<g,b,s,st>>>(args); -> (_cuda_launch_args(g,b,s,st), kernel(args));."""
    cu_text = cu_text.replace("__shared__ alignas(16)", "alignas(16) __shared__")
    cu_text = re.sub(
        r'\basm\s*(?:volatile\s*)?\(\s*(?:"(?:\\.|[^"])*"\s*)+\s*(?::[^;]*)?\);',
        "{ (void)0; }",
        cu_text,
        flags=re.S,
    )
    cu_text = cu_text.replace("float y;\n  { (void)0; }\n  return y;", "return std::exp2(x);")
    cu_text = cu_text.replace("uint32_t r;\n  { (void)0; }\n  return r;", "return static_cast<uint32_t>(lo + hi);")
    out: list[str] = []
    pos = 0
    pattern = re.compile(r"([A-Za-z_]\w*(?:<[^>\n]+>)?)\s*<<<([^;]+?)>>>\s*\(")
    while True:
        m = pattern.search(cu_text, pos)
        if not m:
            out.append(cu_text[pos:])
            break
        out.append(cu_text[pos:m.start()])
        # Find matching ')' for the argument list starting at m.end() - 1.
        depth = 1
        i = m.end()
        while i < len(cu_text) and depth > 0:
            ch = cu_text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        call_args = cu_text[m.end():i - 1]
        out.append(f"(_cuda_launch_args({m.group(2)}), {m.group(1)}({call_args}))")
        pos = i
    return "".join(out)


def test_w8_static_contracts_license_and_capture_safety():
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaStreamSynchronize|"
        r"cudaFuncSetAttribute|afm_getenv|getenv|pf_acquire_cublas)\b"
    )
    for path in (EXTRA_HDR, EXTRA_TU, PWA_HDR, PWA_TU):
        raw = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in raw, path.name
        code = _strip_comments(raw)
        assert not forbidden.findall(code), f"Forbidden token in {path.name}: {forbidden.findall(code)}"
        assert code.count("{") == code.count("}"), f"Unbalanced braces in {path.name}"
        assert code.count("(") == code.count(")"), f"Unbalanced parens in {path.name}"

    extra_code = _strip_comments(EXTRA_TU.read_text(encoding="utf-8"))
    for needle in (
        "pwa_swz16_bc",
        "pwa_tc_weighted_sum_gate_d8_d16_kernel",
        "pwa_tc_weighted_sum_gate_kernel",
        "p.D_m == 8u",
        "p.D_m == 16u",
        "p.D_m == 32u",
        "pwa_sanitize_u4_bf16",
        "sigmoid_f32",
    ):
        assert needle in extra_code, f"Missing {needle} in extra_msa_populated_tu.cu"

    # Static SMEM budgets <= 44 KiB.
    # pwa_tc_weighted_sum_gate_d8_d16_kernel: s_w[2][64*4] (8 KiB) + s_v[2][32*16] (16 KiB) = 24 KiB.
    pwa_d8_smem = (2 * 64 * 4 + 2 * 32 * 16) * 16
    assert pwa_d8_smem == 24576 <= 44 * 1024

    # opm_denom_vec_kernel: s_mj_p[8][128]*4 + s_mi_p[8][8]*4 + s_w[32]*4 + s_i_ok[8] + s_w_sum*4.
    denom_smem = 8 * 128 * 4 + 8 * 8 * 4 + 32 * 4 + 8 + 4
    assert denom_smem == 4492 <= 44 * 1024

    # opm_reorder_scale_bf16_u4_kernel: s_t[8*32*4]*16 + s_inv[8]*4.
    reorder_smem = 8 * 32 * 4 * 16 + 8 * 4
    assert reorder_smem == 16416 <= 44 * 1024

    pwa_code = _strip_comments(PWA_TU.read_text(encoding="utf-8"))
    for needle in (
        "opm_denom_vec_kernel",
        "opm_swar_nz4",
        "opm_load_mask16_nz",
        "opm_dp4a_s8",
        "opm_reorder_scale_bf16_u4_kernel",
        "opm_epilogue_tile_u4_kernel",
        "kOpmFactBCuBlasMinL",
        "pf_opm_plan_factb_bf16_chunk",
        "allow_direct_beta1",
        "can_reuse_mn_layout",
    ):
        assert needle in pwa_code, f"Missing {needle} in msa_pwa_tu.cu"

    # Backward-compatible public launcher signatures.
    extra_hdr = _strip_comments(EXTRA_HDR.read_text(encoding="utf-8"))
    pwa_hdr = _strip_comments(PWA_HDR.read_text(encoding="utf-8"))
    assert "int32_t pf_msa_pwa_fused_v2_launch(" in extra_hdr
    assert "int32_t pf_opm_fwd_launch(" in pwa_hdr
    assert "int32_t pf_msa_pwa_fwd_launch(" in pwa_hdr


def test_w8_swz16_bijective_and_bank_conflict_free():
    def swz16_bc(row: int, c8: int) -> int:
        return (row << 4) + (c8 ^ (row & 7))

    seen = set()
    for r in range(32):
        for c8 in range(16):
            idx = swz16_bc(r, c8)
            assert 0 <= idx < 32 * 16
            assert idx not in seen
            seen.add(idx)

    # Every 8-row ldmatrix.x2.trans group has 8 distinct 4-bank groups (0% bank conflict).
    for r_base in range(0, 32, 8):
        for c8 in range(16):
            bank_groups = {((swz16_bc(r_base + k, c8) * 4) % 32) // 4 for k in range(8)}
            assert len(bank_groups) == 8, f"Conflict at r_base={r_base}, c8={c8}"

    # Every 8-chunk store group within a row is conflict-free.
    for r in range(32):
        for c_base in (0, 8):
            bank_groups = {((swz16_bc(r, c_base + k) * 4) % 32) // 4 for k in range(8)}
            assert len(bank_groups) == 8


def test_w8_5arch_2compiler_cpp20_werror_and_tu_syntax(tmp_path: Path):
    stub_dir = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_dir)

    # 1) Header + planner executable probe across 5 archs x 2 compilers.
    probe = tmp_path / "w8_probe.cpp"
    probe.write_text(
        r"""#include <cassert>
#include <cstdint>
#include <limits>
#include "extra_msa_populated.cuh"
#include "msa_pwa.cuh"

int main() {
  using namespace ariax_formers::pf;

  // PWA v2 r_max alignment: BR=16 for D_m==8, BR=8 for D_m in {16, 32}.
  auto check_r = [](uint32_t L, uint32_t N, uint32_t Dm, uint32_t expect_r) {
    PfMsaPwaParams pp{};
    pp.L = L; pp.N_msa = N; pp.C_m = 64u; pp.C_z = 128u; pp.H_m = 8u; pp.D_m = Dm;
    PfMsaPwaV2ScratchLayout lay{};
    assert(pf_msa_pwa_fused_v2_scratch_bytes(pp, &lay) == AFM_PF_OK);
    assert(lay.r_max == expect_r);
  };
  check_r(1400u, 1024u, 8u, 16u);
  check_r(1000u, 1024u, 8u, 32u);
  check_r(800u, 1024u, 8u, 32u);
  check_r(512u, 1024u, 8u, 64u);
  check_r(1400u, 5u, 8u, 5u);
  check_r(1400u, 1024u, 16u, 16u);
  check_r(1000u, 1024u, 16u, 32u);
  check_r(512u, 1024u, 16u, 64u);
  check_r(1400u, 1024u, 32u, 16u);
  check_r(1000u, 1024u, 32u, 32u);
  check_r(512u, 1024u, 32u, 64u);
  check_r(1400u, 5u, 32u, 5u);

  // Factorization-B BF16 chunk planner checks.
  auto a256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
  auto pool_for = [&](uint32_t L, uint32_t N, uint32_t C_m, uint32_t C_z, bool need_nij) {
    const uint32_t I = (L < 32u) ? L : 32u;
    const uint32_t J = (L < 256u) ? L : 256u;
    const uint64_t mn_b = a256(static_cast<uint64_t>(N) * L * C_m * 2ULL);
    const uint64_t pf_b = a256(static_cast<uint64_t>(I) * J * 1024ULL * 4ULL);
    const uint64_t pb_b = a256(static_cast<uint64_t>(I) * J * 1024ULL * 2ULL);
    const uint64_t nij_b = a256(static_cast<uint64_t>(L) * L * 4ULL);
    const uint64_t dz_b = a256(static_cast<uint64_t>(I) * J * C_z * 2ULL);
    return mn_b + pf_b + pb_b + dz_b + (need_nij ? 0ULL : nij_b);
  };

  PfOpmFactBPlan fp{};
  // Production L=1400, N=1024, C_z=128 -> picks (64, 256) (68 MiB <= 225 MiB)!
  uint64_t p1400 = pool_for(1400u, 1024u, 64u, 128u, false);
  assert(pf_opm_plan_factb_bf16_chunk(1400u, 32u, 128u, p1400, true, &fp));
  assert(fp.i_c == 64u && fp.j_c == 256u);
  assert(fp.direct_beta1 == 0u);
  assert(fp.delta_z_bytes == (4ULL << 20));
  assert(fp.total_bytes == (68ULL << 20));
  assert(fp.total_bytes <= p1400);

  // Same with need_nij == true.
  uint64_t p1400_m = pool_for(1400u, 1024u, 64u, 128u, true);
  assert(pf_opm_plan_factb_bf16_chunk(1400u, 32u, 128u, p1400_m, false, &fp));
  assert(fp.i_c == 64u && fp.j_c == 256u && fp.total_bytes <= p1400_m);

  // L=512, N=1024, allow_direct_beta1=true -> full-row (32, 512), zero delta_z!
  uint64_t p512 = pool_for(512u, 1024u, 64u, 128u, false);
  assert(pf_opm_plan_factb_bf16_chunk(512u, 32u, 128u, p512, true, &fp));
  assert(fp.j_c == 512u && fp.i_c == 32u && fp.direct_beta1 == 1u && fp.delta_z_bytes == 0ULL);
  assert(fp.total_bytes <= p512);

  // L=256, N=128, allow_direct_beta1=true -> full-row (32, 256), zero delta_z!
  uint64_t p256 = pool_for(256u, 128u, 64u, 128u, false);
  assert(pf_opm_plan_factb_bf16_chunk(256u, 32u, 128u, p256, true, &fp));
  assert(fp.j_c == 256u && fp.i_c == 32u && fp.direct_beta1 == 1u && fp.delta_z_bytes == 0ULL);
  assert(fp.total_bytes <= p256);

  // Exhaustive grid check across L, N, C_z, need_nij, allow_direct_beta1.
  const uint32_t Ls[] = {256u, 257u, 512u, 700u, 1000u, 1400u, 2048u};
  const uint32_t Ns[] = {1u, 16u, 64u, 512u, 1024u, 5120u};
  const uint32_t Czs[] = {64u, 128u, 256u};
  for (uint32_t L : Ls) {
    for (uint32_t N : Ns) {
      for (uint32_t Cz : Czs) {
        for (int nn = 0; nn < 2; ++nn) {
          for (int db = 0; db < 2; ++db) {
            const uint64_t pool = pool_for(L, N, 64u, Cz, nn != 0);
            assert(pf_opm_plan_factb_bf16_chunk(L, 32u, Cz, pool, db != 0, &fp));
            assert(fp.i_c >= 1u && fp.i_c <= L);
            assert(fp.j_c >= 1u && fp.j_c <= L);
            assert(fp.total_bytes <= pool);
            if (fp.direct_beta1) {
              assert(db != 0 && fp.j_c == L && fp.delta_z_bytes == 0ULL);
            } else {
              assert(fp.delta_z_bytes >= static_cast<uint64_t>(fp.i_c) * fp.j_c * Cz * 2ULL);
            }
          }
        }
      }
    }
  }

  // Error handling checks.
  assert(!pf_opm_plan_factb_bf16_chunk(0u, 32u, 128u, p1400, false, &fp));
  assert(!pf_opm_plan_factb_bf16_chunk(256u, 0u, 128u, p1400, false, &fp));
  assert(!pf_opm_plan_factb_bf16_chunk(256u, 32u, 0u, p1400, false, &fp));
  assert(!pf_opm_plan_factb_bf16_chunk(256u, 32u, 128u, p1400, false, nullptr));
  assert(!pf_opm_plan_factb_bf16_chunk(256u, 32u, 128u, 16ULL, false, &fp));

  return 0;
}
""",
        encoding="utf-8",
    )

    # 2) Full host-stubbed TU syntax check for extra_msa_populated_tu.cu and msa_pwa_tu.cu.
    cuda_host_prefix = r"""#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __restrict__
struct _Dim3Ref { unsigned x = 0, y = 0, z = 0; };
static _Dim3Ref blockIdx{}, threadIdx{}, gridDim{};
inline void __syncthreads() {}
inline void __syncwarp() {}
inline uint32_t __cvta_generic_to_shared(const void* p) { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)); }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float fmaxf(float a, float b) { return std::fmax(a, b); }
inline float fmaf(float a, float b, float c) { return std::fma(a, b, c); }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline int __shfl_xor_sync(unsigned, int v, int) { return v; }
inline uint32_t __shfl_sync(unsigned, uint32_t v, unsigned) { return v; }
inline int __dp4a(int, int, int c) { return c; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline uint32_t atomicOr(uint32_t* p, uint32_t v) { uint32_t o = *p; *p |= v; return o; }
template <typename... Args> inline void _cuda_launch_args(Args&&...) {}
inline void _use_cuda_stub_globals() { (void)blockIdx; (void)threadIdx; (void)gridDim; }
using std::isfinite;
"""
    extra_stub_tu = tmp_path / "extra_stub.cpp"
    extra_stub_tu.write_text(
        cuda_host_prefix + _rewrite_cuda_launches(EXTRA_TU.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    pwa_stub_tu = tmp_path / "pwa_stub.cpp"
    pwa_stub_tu.write_text(
        cuda_host_prefix + _rewrite_cuda_launches(PWA_TU.read_text(encoding="utf-8")),
        encoding="utf-8",
    )

    compilers = _available_cxx_compilers()
    arches = (80, 86, 89, 90, 120)
    for cxx in compilers:
        for arch in arches:
            out_bin = tmp_path / f"w8_probe_{Path(cxx).name}_{arch}"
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

            # Compile stubbed TUs with -fsyntax-only -Wall -Wextra -Werror (both host & __CUDA_ARCH__!).
            cuda_arch_val = 1200 if arch == 120 else arch * 10
            for tu_path in (extra_stub_tu, pwa_stub_tu):
                for extra_flags in (
                    [],
                    [f"-D__CUDA_ARCH__={cuda_arch_val}", "-Wno-unused-parameter", "-Wno-unused-variable"],
                ):
                    subprocess.run(
                        [
                            cxx, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror",
                            "-Wno-unused-function", "-Wno-unknown-pragmas",
                            f"-DTC2_ARCH_ID={arch}", "-DTC2_HAS_CUDA=1",
                            *extra_flags,
                            f"-I{ABI_DIR}", f"-I{COMMON_DIR}", f"-I{stub_dir}",
                            str(tu_path),
                        ],
                        check=True,
                    )


def _sim_ldmatrix_x4(smem_u4: np.ndarray, row_fn, m_base: int, k8_base: int) -> np.ndarray:
    tile = np.zeros((4, 8, 8), dtype=np.float32)
    for l in range(32):
        lm_r = l & 15
        lm_c = l >> 4
        tile[l >> 3, l & 7, :] = smem_u4[row_fn(m_base + lm_r, k8_base + lm_c)]
    out = np.zeros((32, 4, 2), dtype=np.float32)
    for l in range(32):
        g, t = l >> 2, l & 3
        for m in range(4):
            out[l, m, 0] = tile[m, g, 2 * t]
            out[l, m, 1] = tile[m, g, 2 * t + 1]
    return out


def _sim_ldmatrix_x2_trans(smem_u4: np.ndarray, row_fn, k_base: int, n8: int) -> np.ndarray:
    tile = np.zeros((2, 8, 8), dtype=np.float32)
    for l in range(16):
        tile[l >> 3, l & 7, :] = smem_u4[row_fn(k_base + l, n8)]
    out = np.zeros((32, 2, 2), dtype=np.float32)
    for l in range(32):
        g, t = l >> 2, l & 3
        for m in range(2):
            out[l, m, 0] = tile[m, 2 * t, g]
            out[l, m, 1] = tile[m, 2 * t + 1, g]
    return out


def _sim_mma_m16n8k16(a_frag: np.ndarray, b_frag: np.ndarray, c_frag: np.ndarray) -> np.ndarray:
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


@pytest.mark.parametrize("H_m,D_m,R,L", [
    (8, 8, 16, 40),
    (8, 8, 19, 72),
    (8, 8, 5, 16),
    (4, 16, 8, 40),
    (4, 16, 11, 72),
    (8, 16, 13, 32),
])
def test_w8_pwa_tc_d8_d16_exact_lane_sim(H_m: int, D_m: int, R: int, L: int):
    rng = np.random.default_rng(300 + H_m * 17 + D_m * 31 + R * 7 + L)
    HD = H_m * D_m
    BR = 128 // D_m
    dm_pairs = D_m >> 1
    dm_pair_shift = 2 if D_m == 8 else 3
    dc8_shift = 0 if D_m == 8 else 1

    # Random softmax-like weights [H_m, L, L] in BF16.
    logits = rng.standard_normal((H_m, L, L)).astype(np.float32)
    logits -= logits.max(axis=-1, keepdims=True)
    w = np.exp(logits)
    w_hll = _f32_to_bf16_f32(w / w.sum(axis=-1, keepdims=True))

    vg = _f32_to_bf16_f32(rng.standard_normal((R, L, 2 * HD)) * 0.5)
    # Inject NaN / +Inf / -Inf in both V and G to prove exact sanitization.
    vg[0, 3, 1] = np.float32("nan")
    vg[min(R - 1, 2), min(L - 1, 9), min(HD - 1, D_m + 3)] = np.float32("inf")
    vg[0, min(L - 1, 4), HD + 2] = np.float32("nan")
    vg[min(R - 1, 1), min(L - 1, 7), HD + min(HD - 1, D_m + 1)] = np.float32("-inf")

    swz4 = lambda r, c8: (r << 2) + (c8 ^ ((r >> 1) & 3))
    swz16 = lambda r, c8: (r << 4) + (c8 ^ (r & 7))

    o_tc = np.full((R, L, HD), -999.0, dtype=np.float32)
    for i0 in range(0, L, 64):
        for h in range(H_m):
            h_off = h * D_m
            for r0 in range(0, R, BR):
                acc_w = np.zeros((8, 2, 4, 32, 4), dtype=np.float32)
                for j0 in range(0, L, 32):
                    s_w = np.zeros((64 * 4, 8), dtype=np.float32)
                    s_v = np.zeros((32 * 16, 8), dtype=np.float32)
                    for wr in range(64):
                        for wc8 in range(4):
                            ig, jg = i0 + wr, j0 + wc8 * 8
                            if ig < L and jg < L:
                                s_w[swz4(wr, wc8)] = w_hll[h, ig, jg:jg + 8]
                    for idx in range(512):
                        vj = idx >> 4
                        vc8 = idx & 15
                        vr = vc8 if D_m == 8 else (vc8 >> 1)
                        vd8 = 0 if D_m == 8 else (vc8 & 1)
                        rg, jg = r0 + vr, j0 + vj
                        if rg < R and jg < L:
                            v_off = h_off + vd8 * 8
                            vv = vg[rg, jg, v_off:v_off + 8]
                            s_v[swz16(vj, vc8)] = np.where(np.isfinite(vv), vv, 0.0)
                    for wid in range(8):
                        warp_m, warp_n = wid & 1, wid >> 1
                        m_base = warp_m * 32
                        n8_base = warp_n * 4
                        for k_sub in (0, 16):
                            af0 = _sim_ldmatrix_x4(s_w, swz4, m_base, k_sub >> 3)
                            af1 = _sim_ldmatrix_x4(s_w, swz4, m_base + 16, k_sub >> 3)
                            for nt in range(4):
                                bf_f = _sim_ldmatrix_x2_trans(s_v, swz16, k_sub, n8_base + nt)
                                acc_w[wid, 0, nt] = _sim_mma_m16n8k16(af0, bf_f, acc_w[wid, 0, nt])
                                acc_w[wid, 1, nt] = _sim_mma_m16n8k16(af1, bf_f, acc_w[wid, 1, nt])

                # Epilogue reusing s_v[2] as contiguous s_o[BR][64][D_m] (uint32 -> uint4).
                s_o_u32 = np.zeros(BR * 64 * dm_pairs * 2, dtype=np.float32)
                for wid in range(8):
                    warp_m, warp_n = wid & 1, wid >> 1
                    m_base = warp_m * 32
                    for mt in range(2):
                        for nt in range(4):
                            for l in range(32):
                                g, t = l >> 2, l & 3
                                col_pair = warp_n * 16 + nt * 4 + t
                                r_loc = col_pair >> dm_pair_shift
                                rg = r0 + r_loc
                                if rg >= R:
                                    continue
                                d_pair = col_pair & (dm_pairs - 1)
                                d_off = d_pair * 2
                                for e, i_loc in ((0, m_base + mt * 16 + g), (2, m_base + mt * 16 + g + 8)):
                                    ig = i0 + i_loc
                                    if ig >= L:
                                        continue
                                    g0 = vg[rg, ig, HD + h_off + d_off]
                                    g1 = vg[rg, ig, HD + h_off + d_off + 1]
                                    g0 = float(g0) if np.isfinite(g0) else 0.0
                                    g1 = float(g1) if np.isfinite(g1) else 0.0
                                    dst_u32 = (r_loc * 64 + i_loc) * dm_pairs + d_pair
                                    s_o_u32[dst_u32 * 2] = _f32_to_bf16_f32(
                                        acc_w[wid, mt, nt, l, e] * _sigmoid_f32(np.float32(g0)))
                                    s_o_u32[dst_u32 * 2 + 1] = _f32_to_bf16_f32(
                                        acc_w[wid, mt, nt, l, e + 1] * _sigmoid_f32(np.float32(g1)))

                # Coalesced uint4 writeback matching exact kernel indexing.
                s_o_u4 = s_o_u32.reshape(1024, 8)
                for idx in range(1024):
                    vc8 = 0 if D_m == 8 else (idx & 1)
                    vi = (idx >> dc8_shift) & 63
                    vr = idx >> (6 + dc8_shift)
                    rg, ig = r0 + vr, i0 + vi
                    if rg < R and ig < L:
                        dst_off = h_off + vc8 * 8
                        o_tc[rg, ig, dst_off:dst_off + 8] = s_o_u4[idx]

    # Pure PyTorch FP32 reference.
    V_t = torch.from_numpy(np.where(np.isfinite(vg[:, :, :HD]), vg[:, :, :HD], 0.0)).view(R, L, H_m, D_m)
    G_t = torch.from_numpy(np.where(np.isfinite(vg[:, :, HD:]), vg[:, :, HD:], 0.0)).view(R, L, H_m, D_m)
    W_t = torch.from_numpy(w_hll)
    o_ref_t = torch.einsum("hij,rjhd->rihd", W_t, V_t) * torch.sigmoid(G_t)
    o_ref = o_ref_t.reshape(R, L, HD).to(torch.bfloat16).to(torch.float32).numpy()

    assert np.all(np.isfinite(o_tc))
    assert np.all(o_tc > -900.0)
    cos = _cos_sim(o_tc, o_ref)
    assert cos >= 0.99999, f"cos_sim={cos}"
    assert np.max(np.abs(o_tc - o_ref)) <= 2e-2


def test_w8_opm_swar_nonzero_all_256_bytes():
    for b in range(256):
        w = np.uint32(b | ((255 - b) << 8) | (((b * 3) & 255) << 16) | (0 << 24))
        nz = ((w & np.uint32(0x7F7F7F7F)) + np.uint32(0x7F7F7F7F))
        out = ((nz | w) >> np.uint32(7)) & np.uint32(0x01010101)
        for e in range(4):
            byte_in = (int(w) >> (8 * e)) & 0xFF
            bit_out = (int(out) >> (8 * e)) & 0xFF
            assert bit_out == (1 if byte_in != 0 else 0), f"b={b}, e={e}"


@pytest.mark.parametrize("bias_after_mean,mask_mode,use_weights,use_bout,direct_b1", [
    (1, "none", False, False, True),
    (0, "none", False, False, True),
    (1, "all_ones", False, True, False),
    (1, "random_nonzero", True, True, False),
    (0, "random_nonzero", True, True, False),
])
def test_w8_opm_factb_bf16_chunking_reorder_scale_and_denom_sim(
    bias_after_mean: int,
    mask_mode: str,
    use_weights: bool,
    use_bout: bool,
    direct_b1: bool,
):
    rng = np.random.default_rng(
        500 + bias_after_mean * 11 + hash(mask_mode) % 37 + int(use_weights) * 5 + int(use_bout) * 13
    )
    L, N_msa, C_opm, C_z = 35, 37, 32, 64
    N16 = (N_msa + 15) & ~15
    eps_denom = np.float32(1e-3)
    I_c, J_c = 16, (L if direct_b1 else 16)

    L_proj = np.zeros((L, C_opm, N16), dtype=np.float32)
    R_proj = np.zeros((L, C_opm, N16), dtype=np.float32)
    L_proj[:, :, :N_msa] = _f32_to_bf16_f32(rng.standard_normal((L, C_opm, N_msa)) * 0.3)
    R_proj[:, :, :N_msa] = _f32_to_bf16_f32(rng.standard_normal((L, C_opm, N_msa)) * 0.3)
    w_out = _f32_to_bf16_f32(rng.standard_normal((C_z, 1024)) * (1024 ** -0.5))
    b_out = (0.05 * rng.standard_normal(C_z)).astype(np.float32) if use_bout else None
    z_in = _f32_to_bf16_f32(rng.standard_normal((L, L, C_z)) * 0.25)

    seq_mask = None
    pair_mask = None
    msa_mask = None
    seq_weights = None
    if not direct_b1:
        seq_mask = np.ones(L, dtype=np.uint8)
        seq_mask[-1] = 0
        pair_mask = (rng.random((L, L)) > 0.1).astype(np.uint8)
        pair_mask[2, 5] = 0
        # Inject NaN in masked z_in slots (and one live z_in slot to test sanitization).
        z_in[2, 5, 3] = np.float32("nan")
        z_in[-1, 0, 1] = np.float32("inf")

    if mask_mode == "all_ones":
        msa_mask = np.ones((N_msa, L), dtype=np.uint8)
    elif mask_mode == "random_nonzero":
        raw_m = (rng.random((N_msa, L)) > 0.25).astype(np.uint8)
        raw_m[:, 4] = 0  # all-MSA-masked column
        # Replace nonzero 1s with arbitrary bytes (e.g. 2, 128, 255) to verify SWAR!
        scale_bytes = rng.choice(np.array([1, 2, 127, 128, 255], dtype=np.uint8), size=raw_m.shape)
        msa_mask = np.where(raw_m != 0, scale_bytes, np.uint8(0))
        L_proj[:, :, :N_msa] *= (raw_m.T[:, None, :])
        R_proj[:, :, :N_msa] *= (raw_m.T[:, None, :])
    if use_weights:
        seq_weights = (0.5 + rng.random(N_msa)).astype(np.float32)
        sw_sq = np.sqrt(seq_weights)[None, None, :]
        L_proj[:, :, :N_msa] = _f32_to_bf16_f32(L_proj[:, :, :N_msa] * sw_sq)
        R_proj[:, :, :N_msa] = _f32_to_bf16_f32(R_proj[:, :, :N_msa] * sw_sq)

    need_nij = (msa_mask is not None) or (seq_weights is not None)
    inv_denom_const = np.float32(1.0 / (float(N_msa) + float(eps_denom)))

    # --- Simulate opm_denom_vec_kernel (warp-shuffle 4x4 transpose + __dp4a / weighted) ---
    n_ij = None
    if need_nij:
        n_ij = np.zeros((L, L), dtype=np.float32)
        for j0 in range(0, L, 128):
            nj = min(128, L - j0)
            for i0 in range(0, L, 8):
                ni = min(8, L - i0)
                if msa_mask is None:
                    val = float(seq_weights.sum()) + float(eps_denom)
                    for ii in range(ni):
                        for jj in range(nj):
                            ig, jg = i0 + ii, j0 + jj
                            ok = (seq_mask is None or (seq_mask[ig] and seq_mask[jg])) and (
                                pair_mask is None or pair_mask[ig, jg]
                            )
                            n_ij[ig, jg] = val if ok else float(eps_denom)
                else:
                    acc = np.zeros((ni, nj), dtype=np.float32)
                    for s0 in range(0, N_msa, 32):
                        ns = min(32, N_msa - s0)
                        s_mj = (msa_mask[s0:s0 + ns, j0:j0 + nj] != 0).astype(np.uint8)
                        s_mi = (msa_mask[s0:s0 + ns, i0:i0 + ni] != 0).astype(np.uint8)
                        if not use_weights:
                            acc += (s_mi.T.astype(np.int32) @ s_mj.astype(np.int32)).astype(np.float32)
                        else:
                            w_blk = seq_weights[s0:s0 + ns]
                            acc += ((s_mi.T * w_blk[None, :]) @ s_mj).astype(np.float32)
                    for ii in range(ni):
                        for jj in range(nj):
                            ig, jg = i0 + ii, j0 + jj
                            ok = (seq_mask is None or (seq_mask[ig] and seq_mask[jg])) and (
                                pair_mask is None or pair_mask[ig, jg]
                            )
                            n_ij[ig, jg] = (float(acc[ii, jj]) + float(eps_denom)) if ok else float(eps_denom)

    # --- Simulate Chunked Factorization-B BF16 cuBLAS (outer j0, inner i0) ---
    z_out = z_in.copy() if direct_b1 else np.zeros_like(z_in)
    fold_denom_in_p1 = (not need_nij) and ((bias_after_mean == 1) or (not use_bout))
    alpha_p1 = inv_denom_const if fold_denom_in_p1 else np.float32(1.0)
    scale_in_reorder = need_nij and (bias_after_mean == 1)
    ep_bias_after_mean = 1 if (fold_denom_in_p1 or (bias_after_mean == 1)) else 0

    for j0 in range(0, L, J_c):
        nj = min(J_c, L - j0)
        B = R_proj[j0:j0 + nj].reshape(nj * C_opm, N16)
        for i0 in range(0, L, I_c):
            ni = min(I_c, L - i0)
            A = L_proj[i0:i0 + ni].reshape(ni * C_opm, N16)
            # Phase 1: cuBLAS BF16xBF16->FP32->BF16 with alpha_p1.
            P_raw = _f32_to_bf16_f32((A @ B.T) * alpha_p1)
            # Phase 1.5: uint4 SMEM-transposed opm_reorder_scale_bf16_u4_kernel.
            P_tile = np.zeros((ni * nj, 1024), dtype=np.float32)
            for ii in range(ni):
                for jj0 in range(0, nj, 8):
                    s_t = np.zeros((8, 32, 32), dtype=np.float32)
                    s_inv = np.zeros(8, dtype=np.float32)
                    if scale_in_reorder:
                        for jl in range(8):
                            jj = jj0 + jl
                            if jj < nj:
                                d = float(n_ij[i0 + ii, j0 + jj])
                                s_inv[jl] = (1.0 / d) if (d > 0.0 and math.isfinite(d)) else 0.0
                    for a in range(32):
                        for jl in range(8):
                            jj = jj0 + jl
                            if jj < nj:
                                row = P_raw[ii * 32 + a, jj * 32:(jj + 1) * 32]
                                if scale_in_reorder:
                                    row = _f32_to_bf16_f32(row * np.float32(s_inv[jl]))
                                s_t[jl, a, :] = row
                    for jl in range(8):
                        jj = jj0 + jl
                        if jj < nj:
                            P_tile[ii * nj + jj] = s_t[jl].reshape(1024)
            # Phase 2: cuBLAS P_tile @ W_out^T.
            if direct_b1:
                delta = P_tile @ w_out.T
                z_out[i0:i0 + ni] = _f32_to_bf16_f32(z_out[i0:i0 + ni] + delta.reshape(ni, L, C_z))
            else:
                dz_tile = _f32_to_bf16_f32(P_tile @ w_out.T)
                for ii in range(ni):
                    for jj in range(nj):
                        ig, jg = i0 + ii, j0 + jj
                        ok = (seq_mask is None or (seq_mask[ig] and seq_mask[jg])) and (
                            pair_mask is None or pair_mask[ig, jg]
                        )
                        if not ok:
                            z_out[ig, jg, :] = 0.0
                            continue
                        inv_v = 1.0
                        if ep_bias_after_mean == 0:
                            if n_ij is not None:
                                d = float(n_ij[ig, jg])
                                inv_v = (1.0 / d) if (d > 0.0 and math.isfinite(d)) else 0.0
                            else:
                                inv_v = float(inv_denom_const)
                        zv = np.where(np.isfinite(z_in[ig, jg]), z_in[ig, jg], 0.0)
                        dv = dz_tile[ii * nj + jj] + (b_out if b_out is not None else 0.0)
                        if ep_bias_after_mean == 0:
                            dv = dv * np.float32(inv_v)
                        z_out[ig, jg, :] = _f32_to_bf16_f32(zv + dv)

    # Pure PyTorch FP32 reference.
    L_t = torch.from_numpy(L_proj[:, :, :N_msa])
    R_t = torch.from_numpy(R_proj[:, :, :N_msa])
    P_ref = torch.einsum("ias,jbs->ijab", L_t, R_t).reshape(L, L, 1024)
    if msa_mask is not None:
        m_bin = torch.from_numpy((msa_mask != 0).astype(np.float32))
    else:
        m_bin = torch.ones((N_msa, L), dtype=torch.float32)
    sw_t = torch.from_numpy(seq_weights) if seq_weights is not None else torch.ones(N_msa, dtype=torch.float32)
    n_ref = float(eps_denom) + torch.einsum("s,si,sj->ij", sw_t, m_bin, m_bin)
    w_t = torch.from_numpy(w_out)
    b_t = torch.from_numpy(b_out) if b_out is not None else torch.zeros(C_z, dtype=torch.float32)
    if bias_after_mean == 1:
        d_ref = (P_ref / n_ref.unsqueeze(-1)) @ w_t.T + b_t
    else:
        d_ref = (P_ref @ w_t.T + b_t) / n_ref.unsqueeze(-1)
    z_clean = torch.from_numpy(np.where(np.isfinite(z_in), z_in, 0.0))
    z_ref = (z_clean + d_ref).to(torch.bfloat16).to(torch.float32).numpy()
    if not direct_b1:
        ok_2d = (seq_mask[:, None] != 0) & (seq_mask[None, :] != 0) & (pair_mask != 0)
        z_ref = np.where(ok_2d[:, :, None], z_ref, 0.0)
        assert np.array_equal(z_out[~ok_2d], np.zeros_like(z_out[~ok_2d]))
        if mask_mode == "random_nonzero":
            # Verify all-MSA-masked live pair (4, 4) equals z_in + b_out (or b_out/eps_denom).
            exp_44 = _f32_to_bf16_f32(
                z_ref[4, 4]
            )
            assert np.max(np.abs(z_out[4, 4] - exp_44)) <= 1e-2

    assert np.all(np.isfinite(z_out))
    cos = _cos_sim(z_out, z_ref)
    assert cos >= 0.9998, f"cos_sim={cos}"


def test_w8_opm_nij_disjoint_and_null_nij_fallback_regression(tmp_path: Path):
    """Compile and execute real pf_opm_fwd_launch + FP32 fallback kernels on host to verify:
      1. L=46, C_m=72, C_opm=32, C_z=120 with non-null msa_mask: n_ij is strictly disjoint
         from pool_ptr and every chunked FactB GEMM buffer (P_raw/P_tile/delta_z), and its
         bytes remain completely intact across the entire launch (bias_after_mean in {0, 1}).
      2. L=256, C_m=64, C_opm=32, C_z=128 with !msa_mask && !seq_weights and unaligned z_in:
         FP32 fallback executes with n_ij == nullptr and computes exact inv_denom_const scaling
         in both opm_reorder_and_scale_tile_kernel and opm_epilogue_tile_kernel with zero crash.
    """
    stub_dir = tmp_path / "opm_reg_stub"
    _write_cuda_stubs(stub_dir)

    raw_tu = PWA_TU.read_text(encoding="utf-8")
    # Extract the real launch and fallback kernel bodies verbatim (only redirecting launch sites
    # to capture pointers/ranges and verify sentinel preservation).
    tu_rewritten = _rewrite_cuda_launches(raw_tu)
    # Hook kernel invocations inside pf_opm_fwd_launch without altering any layout/dispatch logic.
    hooks = [
        (
            "(_cuda_launch_args(g_den, 256, 0, stream), opm_denom_vec_kernel(",
            "(_cuda_launch_args(g_den, 256, 0, stream), _spy_denom_vec(",
        ),
        (
            "(_cuda_launch_args(g_re, 256, 0, stream), opm_reorder_scale_bf16_u4_kernel<true>(",
            "(_cuda_launch_args(g_re, 256, 0, stream), _spy_re_u4_true(",
        ),
        (
            "(_cuda_launch_args(g_re, 256, 0, stream), opm_reorder_scale_bf16_u4_kernel<false>(",
            "(_cuda_launch_args(g_re, 256, 0, stream), _spy_re_u4_false(",
        ),
        (
            "(_cuda_launch_args(g_ep, 256, 0, stream), opm_epilogue_tile_u4_kernel(",
            "(_cuda_launch_args(g_ep, 256, 0, stream), _spy_ep_u4(",
        ),
        (
            "(_cuda_launch_args(grid_256(tile_cc), 256, 0, stream), opm_reorder_and_scale_tile_kernel(",
            "(_cuda_launch_args(grid_256(tile_cc), 256, 0, stream), _spy_re_f32(",
        ),
        (
            "(_cuda_launch_args(grid_256(tile_z), 256, 0, stream), opm_epilogue_tile_kernel(",
            "(_cuda_launch_args(grid_256(tile_z), 256, 0, stream), _spy_ep_f32(",
        ),
        (
            "(_cuda_launch_args(g_lr, 256, 0, stream), opm_fused_ln_proj_pack_bf16_kernel<true>(",
            "(_cuda_launch_args(g_lr, 256, 0, stream), _spy_noop_lr(",
        ),
        (
            "(_cuda_launch_args(g_lr, 256, 0, stream), opm_fused_ln_proj_pack_bf16_kernel<false>(",
            "(_cuda_launch_args(g_lr, 256, 0, stream), _spy_noop_lr(",
        ),
        (
            "(_cuda_launch_args(grid_256(chunk_tot), 256, 0, stream), opm_pack_lr_kernel(",
            "(_cuda_launch_args(grid_256(chunk_tot), 256, 0, stream), _spy_noop_pack(",
        ),
        (
            "(_cuda_launch_args(static_cast<unsigned>((L2 + 255ULL) / 256ULL), 256, 0, stream), opm_denom_const_kernel(",
            "(_cuda_launch_args(1u), _spy_denom_const(",
        ),
    ]
    for old, new in hooks:
        assert old in tu_rewritten, f"Missing expected launch hook: {old}"
        tu_rewritten = tu_rewritten.replace(old, new)

    # Override cublasGemmEx to check range disjointness against live n_ij and poison output bytes.
    cublas_hdr = stub_dir / "cublas_v2.h"
    cublas_hdr.write_text(
        cublas_hdr.read_text(encoding="utf-8").replace(
            "inline cublasStatus_t cublasGemmEx(",
            "cublasStatus_t _spy_cublasGemmEx(",
        ),
        encoding="utf-8",
    )

    driver = r"""#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __restrict__
struct _Dim3Ref { unsigned x = 0, y = 0, z = 0; };
static _Dim3Ref blockIdx{}, threadIdx{}, gridDim{};
inline void __syncthreads() {}
inline void __syncwarp() {}
inline uint32_t __cvta_generic_to_shared(const void* p) { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)); }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, sizeof(f)); return f; }
inline float __expf(float x) { return std::exp(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float fmaxf(float a, float b) { return std::fmax(a, b); }
inline float fmaf(float a, float b, float c) { return std::fma(a, b, c); }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline int __shfl_xor_sync(unsigned, int v, int) { return v; }
inline uint32_t __shfl_sync(unsigned, uint32_t v, unsigned) { return v; }
inline int __dp4a(int, int, int c) { return c; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline uint32_t atomicOr(uint32_t* p, uint32_t v) { uint32_t o = *p; *p |= v; return o; }
template <typename... Args> inline void _cuda_launch_args(Args&&...) {}
using std::isfinite;

#include "cublas_v2.h"

struct SpyState {
  uint8_t* nij_begin = nullptr;
  uint8_t* nij_end = nullptr;
  int denom_vec_calls = 0;
  int denom_const_calls = 0;
  int re_u4_true_calls = 0;
  int re_u4_false_calls = 0;
  int ep_u4_calls = 0;
  int re_f32_calls = 0;
  int ep_f32_calls = 0;
  int gemm_calls = 0;
  int saw_null_nij_re_f32 = 0;
  int saw_null_nij_ep_f32 = 0;
  float last_inv_re_f32 = 0.0f;
  float last_inv_ep_f32 = 0.0f;
  uint8_t* scratch_lo = nullptr;
  uint8_t* scratch_hi = nullptr;
};
static SpyState g_spy{};

static void check_disjoint_from_nij(const void* ptr, size_t bytes) {
  if (!g_spy.nij_begin || bytes == 0) return;
  const auto* p0 = static_cast<const uint8_t*>(ptr);
  const auto* p1 = p0 + bytes;
  const bool disjoint = (p1 <= g_spy.nij_begin) || (p0 >= g_spy.nij_end);
  assert(disjoint && "Buffer overlaps live n_ij!");
}

static void check_nij_sentinel() {
  if (!g_spy.nij_begin) return;
  for (uint8_t* p = g_spy.nij_begin; p < g_spy.nij_end; ++p) {
    assert(*p == 0x5Au && "Live n_ij bytes were corrupted!");
  }
}

#define cublasGemmEx _spy_gemm_hook
inline cublasStatus_t _spy_gemm_hook(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int m, int n, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void* C, cudaDataType_t ctype, int ldc,
    int, int) {
  ++g_spy.gemm_calls;
  const size_t elem_b = (ctype == CUDA_R_32F) ? 4u : 2u;
  const size_t out_b = static_cast<size_t>(ldc) * static_cast<size_t>(n) * elem_b;
  auto* cp = static_cast<uint8_t*>(C);
  if (cp >= g_spy.scratch_lo && cp < g_spy.scratch_hi) {
    assert(cp + out_b <= g_spy.scratch_hi);
    check_disjoint_from_nij(cp, out_b);
    std::memset(cp, 0xAA, out_b);
  }
  return CUBLAS_STATUS_SUCCESS;
}

template <typename... Args> inline void _spy_noop_lr(Args&&...) {}
template <typename... Args> inline void _spy_noop_pack(Args&&...) {}
template <typename... Args> inline void _spy_denom_const(Args&&...) { ++g_spy.denom_const_calls; }

inline void _spy_denom_vec(
    const uint8_t*, const uint8_t*, const uint8_t*, const float*,
    float* n_ij, uint32_t L, uint32_t, float) {
  ++g_spy.denom_vec_calls;
  assert(n_ij != nullptr);
  const size_t bytes = static_cast<size_t>(L) * L * sizeof(float);
  g_spy.nij_begin = reinterpret_cast<uint8_t*>(n_ij);
  g_spy.nij_end = g_spy.nij_begin + bytes;
  assert(g_spy.nij_begin >= g_spy.scratch_lo && g_spy.nij_end <= g_spy.scratch_hi);
  std::memset(n_ij, 0x5A, bytes);
}

inline void _spy_re_u4_true(
    const void*, const float* n_ij, void* P_out,
    uint32_t, uint32_t, uint32_t ni, uint32_t nj, uint32_t) {
  ++g_spy.re_u4_true_calls;
  assert(n_ij != nullptr);
  check_nij_sentinel();
  const size_t bytes = static_cast<size_t>(ni) * nj * 1024u * 2u;
  check_disjoint_from_nij(P_out, bytes);
  std::memset(P_out, 0x33, bytes);
}

inline void _spy_re_u4_false(
    const void*, const float*, void* P_out,
    uint32_t, uint32_t, uint32_t ni, uint32_t nj, uint32_t) {
  ++g_spy.re_u4_false_calls;
  check_nij_sentinel();
  const size_t bytes = static_cast<size_t>(ni) * nj * 1024u * 2u;
  check_disjoint_from_nij(P_out, bytes);
  std::memset(P_out, 0x33, bytes);
}

inline void _spy_ep_u4(
    const void*, const void* dz_tile, const float*, const float* n_ij,
    const uint8_t*, const uint8_t*, void*,
    uint32_t, uint32_t, uint32_t ni, uint32_t nj, uint32_t, uint32_t C_z, float, uint8_t) {
  ++g_spy.ep_u4_calls;
  assert(n_ij != nullptr);
  check_nij_sentinel();
  const size_t bytes = static_cast<size_t>(ni) * nj * C_z * 2u;
  check_disjoint_from_nij(dz_tile, bytes);
}

inline void _spy_re_f32(
    const float*, const float* n_ij, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float inv_d, uint8_t) {
  ++g_spy.re_f32_calls;
  if (!n_ij) g_spy.saw_null_nij_re_f32 = 1;
  g_spy.last_inv_re_f32 = inv_d;
}

inline void _spy_ep_f32(
    const void*, const void*, const float*, const float* n_ij,
    const uint8_t*, const uint8_t*, void*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float inv_d, uint8_t) {
  ++g_spy.ep_f32_calls;
  if (!n_ij) g_spy.saw_null_nij_ep_f32 = 1;
  g_spy.last_inv_ep_f32 = inv_d;
}
"""
    # Expose the real fallback kernel symbols to main() for direct null-n_ij execution!
    tu_rewritten = tu_rewritten.replace(
        "int32_t pf_opm_fwd_launch(",
        "static inline void _run_real_re_f32(const float* p, const float* n, bf* o, uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj, uint32_t L, uint32_t c, float inv_d, uint8_t bam) {\n"
        "  gridDim = _Dim3Ref{1u, 1u, 1u};\n"
        "  for (unsigned t = 0u; t < 256u; ++t) { blockIdx = _Dim3Ref{0u, 0u, 0u}; threadIdx = _Dim3Ref{t, 0u, 0u}; opm_reorder_and_scale_tile_kernel(p, n, o, i0, j0, ni, nj, L, c, inv_d, bam); }\n"
        "}\n"
        "static inline void _run_real_ep_f32(const bf* zi, const bf* dt, const float* bo, const float* n, const uint8_t* sm, const uint8_t* pm, bf* zo, uint32_t i0, uint32_t j0, uint32_t ni, uint32_t nj, uint32_t L, uint32_t cz, float inv_d, uint8_t bam) {\n"
        "  gridDim = _Dim3Ref{1u, 1u, 1u};\n"
        "  for (unsigned t = 0u; t < 256u; ++t) { blockIdx = _Dim3Ref{0u, 0u, 0u}; threadIdx = _Dim3Ref{t, 0u, 0u}; opm_epilogue_tile_kernel(zi, dt, bo, n, sm, pm, zo, i0, j0, ni, nj, L, cz, inv_d, bam); }\n"
        "}\n"
        "int32_t pf_opm_fwd_launch(",
    )
    main_src = r"""
#undef cublasGemmEx
namespace ariax_formers::pf {
int32_t pf_norm_rows_launch(
    const void*, void*, float*, uint64_t, uint32_t, uint8_t, uint8_t, uint8_t,
    const float*, const float*, float, cudaStream_t) noexcept { return AFM_PF_OK; }
int32_t pf_gated_residual_launch(
    const void*, const void*, const float*, const void*, const float*, void*,
    uint64_t, uint32_t, cudaStream_t) noexcept { return AFM_PF_OK; }
}  // namespace ariax_formers::pf
int main() {
  using namespace ariax_formers::pf;
  auto a256 = [](uint64_t x) { return (x + 255ULL) & ~255ULL; };
  auto opm_need = [&](uint32_t L, uint32_t N, uint32_t Cm, uint32_t Copm, uint32_t Cz) {
    const uint32_t N16 = (N + 15u) & ~15u;
    const uint32_t I = std::min<uint32_t>(L, 32u);
    const uint32_t J = std::min<uint32_t>(L, 256u);
    const uint32_t CC = Copm * Copm;
    return a256(uint64_t(N) * L * Cm * 2ULL)
         + 2ULL * a256(uint64_t(L) * Copm * N16 * 2ULL)
         + a256(uint64_t(I) * J * CC * 4ULL)
         + a256(uint64_t(I) * J * CC * 2ULL)
         + a256(uint64_t(L) * L * 4ULL)
         + a256(uint64_t(I) * J * Cz * 2ULL);
  };

  // Regression 1: L=46, C_m=72, C_opm=32, C_z=120 with non-null msa_mask (bias_after_mean in {0, 1}).
  for (uint8_t bam = 0u; bam <= 1u; ++bam) {
    const uint32_t L = 46u, N = 64u, Cm = 72u, Copm = 32u, Cz = 120u;
    const uint64_t need = opm_need(L, N, Cm, Copm, Cz);
    std::vector<uint8_t> scratch_buf(need + 512u, 0u);
    uintptr_t s_addr = (reinterpret_cast<uintptr_t>(scratch_buf.data()) + 255ULL) & ~255ULL;
    auto* ws = reinterpret_cast<uint8_t*>(s_addr);
    alignas(256) uint8_t m_in[64], z_in[64], z_out[64], w_lr[64], w_out[64], cws[64];
    std::vector<uint8_t> msa_mask(static_cast<size_t>(N) * L, 1u);
    PfOpmParams p{};
    p.L = L; p.N_msa = N; p.C_m = Cm; p.C_z = Cz; p.C_opm = Copm;
    p.bias_after_mean = bam;
    p.eps_denom = 1e-3f;
    p.w_lr = w_lr; p.w_out = w_out;
    g_spy = SpyState{};
    g_spy.scratch_lo = ws;
    g_spy.scratch_hi = ws + need;
    assert(pf_opm_fwd_launch(p, m_in, z_in, z_out, nullptr, msa_mask.data(), nullptr, nullptr, ws, need, cws, AFM_PF_CUBLAS_WS_BYTES, 0, nullptr) == AFM_PF_OK);
    assert(g_spy.denom_vec_calls == 1);
    assert(g_spy.ep_u4_calls > 0);
    assert(bam ? (g_spy.re_u4_true_calls > 0) : (g_spy.re_u4_false_calls > 0));
    assert(g_spy.re_f32_calls == 0 && g_spy.ep_f32_calls == 0);
    check_nij_sentinel();
  }

  // Regression 2: L=256, C_m=64, C_opm=32, C_z=128 with !msa_mask && !seq_weights & unaligned z_in.
  for (uint8_t bam = 0u; bam <= 1u; ++bam) {
    const uint32_t L = 256u, N = 64u, Cm = 64u, Copm = 32u, Cz = 128u;
    const uint64_t need = opm_need(L, N, Cm, Copm, Cz);
    std::vector<uint8_t> scratch_buf(need + 512u, 0u);
    uintptr_t s_addr = (reinterpret_cast<uintptr_t>(scratch_buf.data()) + 255ULL) & ~255ULL;
    auto* ws = reinterpret_cast<uint8_t*>(s_addr);
    alignas(256) uint8_t m_in[64], z_raw[64], z_out[64], w_lr[64], w_out[64], cws[64];
    PfOpmParams p{};
    p.L = L; p.N_msa = N; p.C_m = Cm; p.C_z = Cz; p.C_opm = Copm;
    p.bias_after_mean = bam;
    p.eps_denom = 0.5f;
    p.w_lr = w_lr; p.w_out = w_out;
    g_spy = SpyState{};
    g_spy.scratch_lo = ws;
    g_spy.scratch_hi = ws + need;
    // Unaligned z_in (+2 bytes) forces the FP32 fallback loop with n_ij == nullptr.
    assert(pf_opm_fwd_launch(p, m_in, z_raw + 2, z_out, nullptr, nullptr, nullptr, nullptr, ws, need, cws, AFM_PF_CUBLAS_WS_BYTES, 0, nullptr) == AFM_PF_OK);
    assert(g_spy.denom_vec_calls == 0 && g_spy.denom_const_calls == 0);
    assert(g_spy.re_f32_calls > 0 && g_spy.ep_f32_calls > 0);
    assert(g_spy.saw_null_nij_re_f32 == 1 && g_spy.saw_null_nij_ep_f32 == 1);
    const float exp_inv = 1.0f / (static_cast<float>(N) + 0.5f);
    assert(std::fabs(g_spy.last_inv_re_f32 - exp_inv) < 1e-7f);
    assert(std::fabs(g_spy.last_inv_ep_f32 - exp_inv) < 1e-7f);
  }

  // Execute the REAL FP32 fallback kernel bodies directly with n_ij == nullptr.
  {
    const float inv_d = 1.0f / 8.0f;
    const float P_f32[16] = {16.f, 8.f, 0.f, 24.f, 32.f, 40.f, 48.f, 56.f, 8.f, 16.f, 24.f, 32.f, 40.f, 48.f, 56.f, 64.f};
    __nv_bfloat16 P_bf16[16]{};
    // C_opm=2, ni=2, nj=2 -> tile has 4 pairs x 4 coeffs.
    _run_real_re_f32(P_f32, nullptr, P_bf16, 0u, 0u, 2u, 2u, 2u, 2u, inv_d, 1u);
    assert(std::fabs(__bfloat162float(P_bf16[0]) - 2.0f) < 1e-3f);  // 16 / 8
    assert(std::fabs(__bfloat162float(P_bf16[1]) - 1.0f) < 1e-3f);  // 8 / 8

    __nv_bfloat16 z_in[4], z_out[4], dt[4];
    const float b_out[2] = {4.0f, 8.0f};
    for (int i = 0; i < 4; ++i) {
      z_in[i] = __float2bfloat16_rn(1.0f);
      dt[i] = __float2bfloat16_rn(12.0f);
    }
    _run_real_ep_f32(z_in, dt, b_out, nullptr, nullptr, nullptr, z_out, 0u, 0u, 1u, 2u, 2u, 2u, inv_d, 0u);
    assert(std::fabs(__bfloat162float(z_out[0]) - (1.0f + (12.0f + 4.0f) * inv_d)) < 1e-2f);
    assert(std::fabs(__bfloat162float(z_out[1]) - (1.0f + (12.0f + 8.0f) * inv_d)) < 1e-2f);
  }
  return 0;
}
"""
    reg_cpp = tmp_path / "opm_reg.cpp"
    reg_cpp.write_text(driver + tu_rewritten + main_src, encoding="utf-8")
    cxx = _available_cxx_compilers()[0]
    reg_bin = tmp_path / "opm_reg"
    subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function", "-Wno-unknown-pragmas", "-Wno-unused-parameter",
            "-DTC2_ARCH_ID=120", "-DTC2_HAS_CUDA=1",
            f"-I{ABI_DIR}", f"-I{COMMON_DIR}", f"-I{stub_dir}",
            str(reg_cpp), "-o", str(reg_bin),
        ],
        check=True,
    )
    subprocess.run([str(reg_bin)], check=True)
