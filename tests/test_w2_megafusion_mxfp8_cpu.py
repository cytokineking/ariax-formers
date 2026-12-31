"""Wave-2 (W2-MEGA-MXFP8) CPU tests: invariants, 5-arch -Werror compile, gating, and numerical sims."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
from _cuda_mock_helpers import ensure_mock_cuda_runtime_extras, find_cxx_compilers
import torch
import torch.nn.functional as F

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = WORKTREE_ROOT / "csrc" / "core"
SM120_DIR = WORKTREE_ROOT / "csrc" / "core" / "kernels" / "sm120a"
ABI_DIR = WORKTREE_ROOT / "csrc" / "core" / "abi"

NEW_FILES = [
    SM120_DIR / "pairformer_megafuse_sm120a.cuh",
    SM120_DIR / "pairformer_megafuse_sm120a_tu.cu",
    SM120_DIR / "pairformer_mxfp8_sm120a.cuh",
    SM120_DIR / "pairformer_mxfp8_sm120a_tu.cu",
]

AFM_PF_OK = 0
AFM_PF_ERR_INVALID_ARG = 1
AFM_PF_ERR_UNSUPPORTED_ARCH = 2


def _strip_cpp_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


def _compilers() -> list[str]:
    return find_cxx_compilers()


def _write_cuda_stubs(stub_dir: Path) -> None:
    stub_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "cuda_bf16.h").write_text(
        """#pragma once
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t raw; };
inline float __bfloat162float(__nv_bfloat16 x) {
  uint32_t u = static_cast<uint32_t>(x.raw) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = 0u;
  std::memcpy(&u, &f, sizeof(u));
  u += 0x7fffu + ((u >> 16) & 1u);
  return {static_cast<uint16_t>(u >> 16)};
}
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_fp16.h").write_text(
        """#pragma once
#include <cstdint>
struct __half2 { uint32_t raw; };
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef int cudaStreamCaptureStatus;
enum { cudaSuccess = 0, cudaStreamCaptureStatusNone = 0 };
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { if (s) *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
enum cudaDeviceAttr {
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76
};
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
inline int g_stub_cc_major = 12;
inline int g_stub_cc_minor = 0;
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* val, cudaDeviceAttr attr, int) {
  if (attr == cudaDevAttrComputeCapabilityMajor) { *val = g_stub_cc_major; return cudaSuccess; }
  if (attr == cudaDevAttrComputeCapabilityMinor) { *val = g_stub_cc_minor; return cudaSuccess; }
  return 1;
}
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    ensure_mock_cuda_runtime_extras(stub_dir)
    (stub_dir / "cublas_v2.h").write_text(
        """#pragma once
#include "cuda_runtime.h"
typedef void* cublasHandle_t;
typedef int cublasStatus_t;
typedef int cublasOperation_t;
typedef int cudaDataType_t;
typedef int cublasComputeType_t;
typedef int cublasGemmAlgo_t;
enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUDA_R_16BF = 14, CUDA_R_32F = 0, CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = nullptr; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType_t, int, long long, const void*, cudaDataType_t, int, long long, const void*, void*, cudaDataType_t, int, long long, int, cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )


def test_w2_files_exist_and_capture_safe_invariants():
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaFuncSetAttribute|getenv)\s*\("
    )
    for path in NEW_FILES:
        assert path.exists(), f"Missing expected file: {path}"
        code = _strip_cpp_comments(path.read_text(encoding="utf-8"))
        hits = forbidden.findall(code)
        assert not hits, f"Forbidden token(s) {hits} in {path.name}"

    mega_hdr = (SM120_DIR / "pairformer_megafuse_sm120a.cuh").read_text(encoding="utf-8")
    mxfp_hdr = (SM120_DIR / "pairformer_mxfp8_sm120a.cuh").read_text(encoding="utf-8")
    assert "namespace ariax_formers::pf::megafuse" in mega_hdr
    assert "namespace ariax_formers::pf::mxfp8" in mxfp_hdr
    assert "__CUDA_ARCH__ >= 1200" in mega_hdr
    assert "__CUDA_ARCH__ >= 1200" in mxfp_hdr
    assert "__CUDA_ARCH__ >= 890" in mxfp_hdr
    assert "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0" in mxfp_hdr
    assert "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16" in mxfp_hdr
    assert "cvt.rn.f16x2.e4m3x2" in mxfp_hdr
    assert "pf_dequant_mxfp8_32_to_bf16_reg" in mxfp_hdr
    assert "pf_pack_bf16_to_mxfp8_hbm_kernel" in mxfp_hdr
    assert "pf_seam1_tm_out_k3_to_tm_in_k1_kernel" in mega_hdr
    assert "pf_seam25_swiglu_dual_emit_kernel" in mega_hdr
    assert "kMaxSmem48K = 48 * 1024" in mega_hdr
    assert "kMaxSmem48K = 48 * 1024" in mxfp_hdr


def test_w2_5arch_host_cpp17_werror_compile(tmp_path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    compilers = _compilers()
    archs = (80, 86, 89, 90, 120)
    tus = (
        SM120_DIR / "pairformer_megafuse_sm120a_tu.cu",
        SM120_DIR / "pairformer_mxfp8_sm120a_tu.cu",
    )
    for cxx in compilers:
        cxx_tag = Path(cxx).name
        for aid in archs:
            for tu in tus:
                obj = tmp_path / f"{cxx_tag}_{aid}_{tu.stem}.o"
                subprocess.run(
                    [
                        cxx, "-x", "c++", "-std=c++17", "-O2",
                        "-Wall", "-Wextra", "-Werror",
                        "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={aid}",
                        f"-I{CORE_DIR}",
                        f"-I{ABI_DIR}",
                        f"-I{SM120_DIR}",
                        f"-I{stub_inc}",
                        "-c", str(tu),
                        "-o", str(obj),
                    ],
                    check=True,
                )
            # Also verify pure CPU mode (no CUDA headers) compiles headers cleanly.
            pure_chk = tmp_path / f"{cxx_tag}_{aid}_pure.cpp"
            pure_chk.write_text(
                '#include "pairformer_megafuse_sm120a.cuh"\n'
                '#include "pairformer_mxfp8_sm120a.cuh"\n'
                'int ok_pure() {\n'
                '  static_assert(ariax_formers::pf::megafuse::Seam1SmemBytes<128>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::megafuse::Seam1SmemBytes<256>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::megafuse::Seam25SmemBytes<128, 32>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::megafuse::Seam25SmemBytes<256, 32>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::megafuse::Seam25SmemBytes<256, 64>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::MxFp8TriMulK1SmemBytes<128>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::MxFp8TriMulK1SmemBytes<256>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::MxFp8TriMulCtrSmemBytes<128>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::MxFp8TriMulCtrSmemBytes<256>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::MxFp8SwiGluSmemBytes<128>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::MxFp8SwiGluSmemBytes<256>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::Fp8F16TriMulCtrSmemBytes::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::Fp8F16SwiGluSmemBytes<128>::kTotal <= 49152);\n'
                '  static_assert(ariax_formers::pf::mxfp8::Fp8F16SwiGluSmemBytes<256>::kTotal <= 49152);\n'
                '  return 1;\n'
                '}\n',
                encoding="utf-8",
            )
            subprocess.run(
                [
                    cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}",
                    f"-I{ABI_DIR}", f"-I{SM120_DIR}",
                    "-c", str(pure_chk),
                    "-o", str(tmp_path / f"{cxx_tag}_{aid}_pure.o"),
                ],
                check=True,
            )


def test_w2_host_gating_fastdiv_and_ue8m0_cpp_harness(tmp_path):
    stub_inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(stub_inc)
    cxx = _compilers()[0]
    harness = tmp_path / "harness.cpp"
    harness.write_text(
        """#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "pairformer_megafuse_sm120a.cuh"
#include "pairformer_mxfp8_sm120a.cuh"

int main() {
  using namespace ariax_formers::pf;
  // 1) FastDiv exactness across L=1..257 + production sizes.
  const uint32_t test_Ls[] = {1,2,3,5,7,8,15,16,31,32,63,64,97,127,128,129,192,255,256,257,384,512,768,1024};
  for (uint32_t L : test_Ls) {
    auto fd = megafuse::FastDiv::make(L);
    const uint32_t cap = (L <= 257) ? (L * L) : (L * 8u);
    for (uint32_t x = 0; x < cap; ++x) {
      uint32_t q = 0u, r = 0u;
      if (fd.mult == 0u) { q = x >> fd.shift; r = x & (fd.d - 1u); }
      else if (fd.mult == 1u) { q = x / fd.d; r = x - q * fd.d; }
      else { q = static_cast<uint32_t>((static_cast<uint64_t>(x) * fd.mult) >> (32u + fd.shift)); r = x - q * fd.d; }
      assert(q == x / L && r == x % L);
    }
  }

  // 2) Compressed storage sizing: exact 1.03125 B/elem vs 2.0 B/elem BF16.
  const uint64_t elems = 384ULL * 384ULL * 256ULL;
  const uint64_t comp_b = mxfp8::comp_storage_total_bytes(elems);
  assert(comp_b == elems + elems / 32ULL);
  assert(comp_b * 32ULL == elems * 33ULL);

  // 3) Strict opt-in gating (precision_mode=0 MUST return AFM_PF_ERR_UNSUPPORTED_ARCH).
  mxfp8::MxFp8TriMulCtrParams ctr{};
  mxfp8::MxFp8TriMulK1Params k1{};
  mxfp8::MxFp8PairSwiGluParams sw{};
  mxfp8::Fp8F16TriMulCtrParams fctr{};
  mxfp8::Fp8F16PairSwiGluParams fsw{};
  assert(mxfp8::launch_mxfp8_trimul_k1_producer(0, 128, 128, k1, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(mxfp8::launch_mxfp8_trimul_contraction(0, 128, ctr, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(mxfp8::launch_mxfp8_pair_swiglu(0, 128, sw, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(mxfp8::launch_fp8_f16_trimul_contraction(0, 128, fctr, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(mxfp8::launch_fp8_f16_pair_swiglu(0, 128, fsw, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(mxfp8::launch_pack_bf16_to_mxfp8_hbm(0, nullptr, nullptr, nullptr, 32, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(mxfp8::launch_unpack_mxfp8_hbm_to_bf16(0, nullptr, nullptr, nullptr, 32, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);

  // Wrong non-zero precision_mode -> AFM_PF_ERR_INVALID_ARG.
  assert(mxfp8::launch_mxfp8_trimul_contraction(2, 128, ctr, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(mxfp8::launch_fp8_f16_trimul_contraction(1, 128, fctr, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(mxfp8::launch_pack_bf16_to_mxfp8_hbm(1, nullptr, nullptr, nullptr, 32, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);

  // Valid opt-in mode with stub cc=120 passes arch check and hits INVALID_ARG on null ptrs (or UNSUPPORTED_ARCH w/o __CUDACC__).
  megafuse::Seam1LaunchParams s1{};
  megafuse::Seam25LaunchParams s25{};
  assert(megafuse::launch_seam1_tm_out_k3_to_tm_in_k1(96, s1, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(megafuse::launch_seam25_swiglu_dual_emit(96, s25, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);

  // 4) Host UE8M0 encoder/decoder invariants.
  float inv = 0.0f;
  assert(mxfp8::amax_to_ue8m0_host(0.0f, inv) == 127u && inv == 0.0f);
  assert(mxfp8::amax_to_ue8m0_host(448.0f, inv) == 127u && std::fabs(inv - 1.0f) < 1e-6f);
  assert(mxfp8::amax_to_ue8m0_host(449.0f, inv) == 128u && std::fabs(inv - 0.5f) < 1e-6f);
  assert(mxfp8::amax_to_ue8m0_host(224.0f, inv) == 126u && std::fabs(inv - 2.0f) < 1e-6f);
  assert(mxfp8::ue8m0_to_f32_host(127u) == 1.0f);
  assert(mxfp8::ue8m0_to_f32_host(128u) == 2.0f);
  assert(mxfp8::ue8m0_to_f32_host(255u) == 0.0f);
  assert(std::fabs(mxfp8::ue8m0_to_f32_host(0u) - std::ldexp(1.0f, -127)) < 1e-45f);
  // Check round-trip ceiling property over 8 decades.
  for (int e = -20; e <= 20; ++e) {
    float a = std::ldexp(1.37f, e);
    uint8_t sc = mxfp8::amax_to_ue8m0_host(a, inv);
    float s = mxfp8::ue8m0_to_f32_host(sc);
    assert(a * inv <= 448.001f);
    assert(std::fabs(s * inv - 1.0f) < 1e-6f);
  }
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "harness"
    subprocess.run(
        [
            cxx, "-x", "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=120",
            f"-I{CORE_DIR}", f"-I{ABI_DIR}", f"-I{SM120_DIR}", f"-I{stub_inc}",
            str(harness),
            str(SM120_DIR / "pairformer_megafuse_sm120a_tu.cu"),
            str(SM120_DIR / "pairformer_mxfp8_sm120a_tu.cu"),
            "-o", str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)

    # Verify non-Blackwell arch_id=89 returns AFM_PF_ERR_UNSUPPORTED_ARCH for MXFP8/Megafuse
    # while allowing FP8-f16 and Bet-3 past the arch gate.
    harness_89 = tmp_path / "harness_89.cpp"
    harness_89.write_text(
        """#include <cassert>
#include "pairformer_megafuse_sm120a.cuh"
#include "pairformer_mxfp8_sm120a.cuh"
int main() {
  using namespace ariax_formers::pf;
  megafuse::Seam1LaunchParams s1{};
  megafuse::Seam25LaunchParams s25{};
  mxfp8::MxFp8TriMulCtrParams ctr{};
  mxfp8::Fp8F16TriMulCtrParams fctr{};
  assert(megafuse::launch_seam1_tm_out_k3_to_tm_in_k1(128, s1, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(megafuse::launch_seam25_swiglu_dual_emit(128, s25, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  assert(mxfp8::launch_mxfp8_trimul_contraction(1, 128, ctr, 0, nullptr) == AFM_PF_ERR_UNSUPPORTED_ARCH);
  // FP8-f16 and Bet-3 pass the arch check on sm_89 and return INVALID_ARG for empty params.
  assert(mxfp8::launch_fp8_f16_trimul_contraction(2, 128, fctr, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  assert(mxfp8::launch_pack_bf16_to_mxfp8_hbm(3, nullptr, nullptr, nullptr, 32, 0, nullptr) == AFM_PF_ERR_INVALID_ARG);
  return 0;
}
""",
        encoding="utf-8",
    )
    exe89 = tmp_path / "harness_89"
    subprocess.run(
        [
            cxx, "-x", "c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
            "-DTC2_HAS_CUDA=1", "-DTC2_ARCH_ID=89",
            f"-I{CORE_DIR}", f"-I{ABI_DIR}", f"-I{SM120_DIR}", f"-I{stub_inc}",
            str(harness_89),
            str(SM120_DIR / "pairformer_megafuse_sm120a_tu.cu"),
            str(SM120_DIR / "pairformer_mxfp8_sm120a_tu.cu"),
            "-o", str(exe89),
        ],
        check=True,
    )
    subprocess.run([str(exe89)], check=True)


def _norm_ref(x: torch.Tensor, kind: str, gamma: torch.Tensor | None, beta: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    if kind == "identity":
        return xf
    if kind == "ln":
        mu = xf.mean(dim=-1, keepdim=True)
        var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + eps)
    else:
        var = (xf ** 2).mean(dim=-1, keepdim=True)
        y = xf * torch.rsqrt(var + eps)
    if gamma is not None:
        y = y * gamma.float()
    if beta is not None and kind == "ln":
        y = y + beta.float()
    return y


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


def _quant_mxfp8_block32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = x.shape
    xb = x.float().reshape(-1, 32)
    amax = xb.abs().amax(dim=1, keepdim=True)
    need = (amax / 448.0).clamp(min=1e-30)
    exp = ((need.view(torch.int32) + 0x007FFFFF) >> 23).clamp(1, 254)
    scale = torch.ldexp(torch.ones_like(amax), exp - 127)
    inv_s = torch.where(amax > 1e-30, 1.0 / scale, torch.zeros_like(scale))
    q = (xb * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.reshape(shape), exp.to(torch.uint8).reshape(*shape[:-1], shape[-1] // 32)


def _dequant_mxfp8_block32_to_bf16(q: torch.Tensor, exp_u8: torch.Tensor) -> torch.Tensor:
    shape = q.shape
    qb = q.reshape(-1, 32).float()
    eb = exp_u8.reshape(-1, 1).to(torch.int32)
    scale = torch.ldexp(torch.ones_like(eb, dtype=torch.float32), eb - 127)
    return (qb * scale).to(torch.bfloat16).reshape(shape)


@pytest.mark.parametrize("c_z", [128, 256])
@pytest.mark.parametrize("norm_kind", ["ln", "rms"])
def test_w2_seam1_numerical_equivalence(c_z: int, norm_kind: str):
    torch.manual_seed(17 + c_z)
    L = 19  # non-multiple of 8/32 tail check
    Ls = (L + 7) & ~7
    c_mid = c_z
    eps = 1e-5

    ctr_out = torch.zeros((c_mid, Ls, Ls), dtype=torch.bfloat16)
    ctr_out[:, :L, :L] = torch.randn((c_mid, L, L), dtype=torch.float32).bfloat16()
    z_in = torch.randn((L * L, c_z), dtype=torch.float32).bfloat16()

    ln_out_s = torch.randn(c_mid) * 0.2 + 1.0
    ln_out_b = torch.randn(c_mid) * 0.1 if norm_kind == "ln" else None
    ln_in_s = torch.randn(c_z) * 0.2 + 1.0
    ln_in_b = torch.randn(c_z) * 0.1 if norm_kind == "ln" else None
    ln_next_s = torch.randn(c_z) * 0.2 + 1.0
    ln_next_b = torch.randn(c_z) * 0.1 if norm_kind == "ln" else None

    s = c_z ** -0.5
    w_op = (torch.randn(c_z, c_mid) * s).bfloat16()
    w_og = (torch.randn(c_z, c_z) * s).bfloat16()
    b_op = torch.randn(c_z) * 0.05
    b_og = torch.randn(c_z) * 0.05
    w_lp = (torch.randn(c_mid, c_z) * s).bfloat16()
    w_lg = (torch.randn(c_mid, c_z) * s).bfloat16()
    w_rp = (torch.randn(c_mid, c_z) * s).bfloat16()
    w_rg = (torch.randn(c_mid, c_z) * s).bfloat16()
    b_lp = torch.randn(c_mid) * 0.05
    b_lg = torch.randn(c_mid) * 0.05
    b_rp = torch.randn(c_mid) * 0.05
    b_rg = torch.randn(c_mid) * 0.05

    seq_mask = torch.ones(L, dtype=torch.bool)
    seq_mask[-2:] = False
    pair_mask = seq_mask[:, None] & seq_mask[None, :]
    pair_mask[3, 5] = False
    live_flat = pair_mask.reshape(-1)
    keep_u8 = (torch.rand(L, c_z) > 0.25).float()
    keep_rate = 0.75

    # Exact PyTorch FP32-accumulated reference (unfused K3 -> Z_mid -> K1 -> incoming contraction).
    ctr_tok = ctr_out[:, :L, :L].permute(1, 2, 0).reshape(L * L, c_mid)
    ctr_n = _norm_ref(ctr_tok, norm_kind, ln_out_s, ln_out_b, eps)
    z_n0 = _norm_ref(z_in, norm_kind, ln_in_s, ln_in_b, eps)
    p_ref = ctr_n @ w_op.float().T + b_op
    g_ref = torch.sigmoid(z_n0 @ w_og.float().T + b_og)
    drop_flat = (keep_u8 / keep_rate).repeat(L, 1)
    z_mid_ref = torch.where(
        live_flat[:, None],
        z_in.float() + p_ref * g_ref * drop_flat,
        torch.zeros_like(z_in.float()),
    )
    zn_next_ref = _norm_ref(z_mid_ref, norm_kind, ln_next_s, ln_next_b, eps)
    a_ref_tok = torch.where(
        live_flat[:, None],
        (zn_next_ref @ w_lp.float().T + b_lp) * torch.sigmoid(zn_next_ref @ w_lg.float().T + b_lg),
        torch.zeros((L * L, c_mid)),
    )
    b_ref_tok = torch.where(
        live_flat[:, None],
        (zn_next_ref @ w_rp.float().T + b_rp) * torch.sigmoid(zn_next_ref @ w_rg.float().T + b_rg),
        torch.zeros((L * L, c_mid)),
    )
    # Unified incoming contraction via plane transpose: a_plane[c, j, i] = a[i, j, c].
    a_plane_ref = a_ref_tok.reshape(L, L, c_mid).permute(2, 1, 0)
    b_plane_ref = b_ref_tok.reshape(L, L, c_mid).permute(2, 1, 0)
    ctr_in_ref = torch.einsum("kic,kjc->ijc", a_ref_tok.reshape(L, L, c_mid), b_ref_tok.reshape(L, L, c_mid))

    # Kernel simulation matching exact Seam 1 BF16 intermediate rounding & tanh-based sigmoid.
    ctr_n_bf = ctr_n.bfloat16().float()
    z_n0_bf = z_n0.bfloat16().float()
    p_k = ctr_n_bf @ w_op.float().T + b_op
    g_k = 0.5 + 0.5 * torch.tanh(0.5 * (z_n0_bf @ w_og.float().T + b_og))
    z_mid_k = torch.where(
        live_flat[:, None],
        (z_in.float() + (p_k * g_k * drop_flat).bfloat16().float()).bfloat16().float(),
        torch.zeros_like(z_in.float()),
    )
    zn_next_k = _norm_ref(z_mid_k, norm_kind, ln_next_s, ln_next_b, eps).bfloat16().float()
    a_k_tok = torch.where(
        live_flat[:, None],
        ((zn_next_k @ w_lp.float().T + b_lp) * (0.5 + 0.5 * torch.tanh(0.5 * (zn_next_k @ w_lg.float().T + b_lg)))).bfloat16().float(),
        torch.zeros((L * L, c_mid)),
    )
    b_k_tok = torch.where(
        live_flat[:, None],
        ((zn_next_k @ w_rp.float().T + b_rp) * (0.5 + 0.5 * torch.tanh(0.5 * (zn_next_k @ w_rg.float().T + b_rg)))).bfloat16().float(),
        torch.zeros((L * L, c_mid)),
    )
    a_plane_k = torch.zeros((c_mid, Ls, Ls), dtype=torch.bfloat16)
    b_plane_k = torch.zeros((c_mid, Ls, Ls), dtype=torch.bfloat16)
    a_plane_k[:, :L, :L] = a_k_tok.reshape(L, L, c_mid).permute(2, 1, 0).bfloat16()
    b_plane_k[:, :L, :L] = b_k_tok.reshape(L, L, c_mid).permute(2, 1, 0).bfloat16()

    # Check incoming contraction identity A_plane @ B_plane^T == einsum("kic,kjc->ijc").
    ctr_in_k = torch.matmul(a_plane_k[:, :L, :L].float(), b_plane_k[:, :L, :L].float().transpose(-1, -2)).permute(1, 2, 0)

    # Against BF16-rounded PyTorch reference, error should be strictly < 1e-3 (and small vs FP32 ref too).
    ctr_n_bfr = _norm_ref(ctr_tok, norm_kind, ln_out_s, ln_out_b, eps).bfloat16().float()
    z_n0_bfr = _norm_ref(z_in, norm_kind, ln_in_s, ln_in_b, eps).bfloat16().float()
    z_mid_bfr = torch.where(
        live_flat[:, None],
        (z_in.float() + ((ctr_n_bfr @ w_op.float().T + b_op) * torch.sigmoid(z_n0_bfr @ w_og.float().T + b_og) * drop_flat).bfloat16().float()).bfloat16().float(),
        torch.zeros_like(z_in.float()),
    )
    zn_next_bfr = _norm_ref(z_mid_bfr, norm_kind, ln_next_s, ln_next_b, eps).bfloat16().float()
    a_bfr = torch.where(
        live_flat[:, None],
        ((zn_next_bfr @ w_lp.float().T + b_lp) * torch.sigmoid(zn_next_bfr @ w_lg.float().T + b_lg)).bfloat16().float(),
        torch.zeros((L * L, c_mid)),
    ).reshape(L, L, c_mid).permute(2, 1, 0)
    b_bfr = torch.where(
        live_flat[:, None],
        ((zn_next_bfr @ w_rp.float().T + b_rp) * torch.sigmoid(zn_next_bfr @ w_rg.float().T + b_rg)).bfloat16().float(),
        torch.zeros((L * L, c_mid)),
    ).reshape(L, L, c_mid).permute(2, 1, 0)

    assert _rel_l2(a_plane_k[:, :L, :L], a_bfr) < 1e-3
    assert _rel_l2(b_plane_k[:, :L, :L], b_bfr) < 1e-3
    assert _rel_l2(z_mid_k, z_mid_bfr) < 1e-3
    assert _rel_l2(ctr_in_k, ctr_in_ref) < 1e-2
    assert _rel_l2(a_plane_k[:, :L, :L], a_plane_ref) < 1e-2
    # Dead mask rows strictly zero.
    assert torch.all(a_plane_k[:, :, -2:] == 0)
    assert torch.all(b_plane_k[:, :, -2:] == 0)
    # Verify HBM round-trip savings formula at L=384:
    # one-way = 384^2 * C_z * 2 B (75.5 MB at C=256, 37.75 MB at C=128);
    # round-trip (write + read) = 2 * one-way (151.0 MB at C=256, 75.5 MB at C=128).
    one_way_bytes = 384 * 384 * c_z * 2
    saved_bytes = 2 * one_way_bytes
    assert one_way_bytes == (75_497_472 if c_z == 256 else 37_748_736)
    assert saved_bytes == (150_994_944 if c_z == 256 else 75_497_472)


@pytest.mark.parametrize("c_z,h,h_s", [(128, 512, 16), (128, 512, 32), (256, 1024, 16), (256, 1024, 17)])
def test_w2_seam25_swiglu_dual_emit_equivalence(c_z: int, h: int, h_s: int):
    torch.manual_seed(101 + c_z + h_s)
    L = 17
    eps = 1e-5
    z_in = torch.randn((L * L, c_z), dtype=torch.float32).bfloat16()
    pt_s = torch.randn(c_z) * 0.15 + 1.0
    apb_s = torch.randn(c_z) * 0.15 + 1.0
    s_in = c_z ** -0.5
    s_h = h ** -0.5
    w_a = (torch.randn(h, c_z) * s_in).bfloat16()
    w_b = (torch.randn(h, c_z) * s_in).bfloat16()
    w_out = (torch.randn(c_z, h) * s_h).bfloat16()
    z_proj_w = (torch.randn(h_s, c_z) * s_in).bfloat16()

    seq_mask = torch.ones(L, dtype=torch.bool)
    seq_mask[-1] = False
    live_flat = (seq_mask[:, None] & seq_mask[None, :]).reshape(-1)

    # PyTorch BF16 reference (separate PairTrans SwiGLU -> Z_out -> Single APB z_proj).
    x_n = _norm_ref(z_in, "ln", pt_s, None, eps).bfloat16().float()
    h_ref = (F.silu(x_n @ w_a.float().T) * (x_n @ w_b.float().T)).bfloat16().float()
    z_out_ref = torch.where(
        live_flat[:, None],
        (z_in.float() + (h_ref @ w_out.float().T).bfloat16().float()).bfloat16().float(),
        torch.zeros_like(z_in.float()),
    )
    zn_apb_ref = _norm_ref(z_out_ref, "ln", apb_s, None, eps).bfloat16().float()
    pb_ref = (zn_apb_ref @ z_proj_w.float().T).reshape(L, L, h_s).permute(2, 0, 1).bfloat16()
    pb_ref = torch.where(live_flat.reshape(1, L, L), pb_ref, torch.zeros_like(pb_ref))

    # Seam 2.5 kernel sim (BH=64 hidden slices, tanh-based silu, head-major emit directly from sZ).
    acc_y = torch.zeros((L * L, c_z), dtype=torch.float32)
    for h0 in range(0, h, 64):
        a = x_n @ w_a[h0:h0 + 64].float().T
        b = x_n @ w_b[h0:h0 + 64].float().T
        silu_a = a * (0.5 + 0.5 * torch.tanh(0.5 * a))
        h_sl = (silu_a * b).bfloat16().float()
        acc_y += h_sl @ w_out[:, h0:h0 + 64].float().T
    z_out_k = torch.where(
        live_flat[:, None],
        (z_in.float() + acc_y.bfloat16().float()).bfloat16().float(),
        torch.zeros_like(z_in.float()),
    )
    zn_apb_k = _norm_ref(z_out_k, "ln", apb_s, None, eps).bfloat16().float()
    pb_k = (zn_apb_k @ z_proj_w.float().T).reshape(L, L, h_s).permute(2, 0, 1).bfloat16()
    pb_k = torch.where(live_flat.reshape(1, L, L), pb_k, torch.zeros_like(pb_k))

    assert _rel_l2(z_out_k, z_out_ref) < 1e-3
    assert _rel_l2(pb_k, pb_ref) < 1e-3
    assert pb_k.shape == (h_s, L, L)
    assert torch.all(pb_k[:, -1, :] == 0)
    assert torch.all(pb_k[:, :, -1] == 0)


def test_w2_mxfp8_block32_ue8m0_roundtrip_and_outliers():
    torch.manual_seed(2026)
    # 1) Exact power-of-two / 3-bit-mantissa vectors round-trip bit-exact (rel_l2 == 0.0).
    exact_vals = torch.tensor(
        [0.0, 1.0, -1.0, 1.5, -1.25, 2.0, 4.0, 0.5, 0.25, 3.0, -3.5, 8.0, 16.0, -12.0, 32.0, 64.0] * 16,
        dtype=torch.float32,
    ).reshape(8, 32)
    qx, ex = _quant_mxfp8_block32(exact_vals)
    dqx = _dequant_mxfp8_block32_to_bf16(qx, ex).float()
    assert _rel_l2(dqx, exact_vals) == 0.0

    # 2) Biological-scale 100x cross-block dynamic range outlier tensor.
    #    Note: E4M3 (3 mantissa bits) has an information-theoretic floor rel_l2 ~ 0.026
    #    (vs BF16 ~ 0.0016), while achieving cos_sim > 0.9995 and crushing per-tensor scaling
    #    on low-magnitude blocks under extreme dynamic range!
    blk_scales = torch.pow(10.0, torch.linspace(-1.0, 1.0, 128)).reshape(128, 1)  # 100x range
    x = (torch.randn(128, 32) * blk_scales).contiguous()
    q, e = _quant_mxfp8_block32(x)
    dq_bf16 = _dequant_mxfp8_block32_to_bf16(q, e).float()
    rel = _rel_l2(dq_bf16, x)
    cos = float(F.cosine_similarity(dq_bf16.reshape(1, -1), x.reshape(1, -1)).item())
    assert rel < 0.032, f"Unexpected E4M3 block-32 rel_l2={rel}"
    assert cos > 0.9995, f"Unexpected E4M3 block-32 cos_sim={cos}"

    # Verify register-decode exactness: float(q_e4m3) * 2^(exp-127) cast to BF16 == 0.0 diff vs fp16->scale->bf16.
    dq_via_fp16 = (q.reshape(-1, 32).half().float() * torch.ldexp(torch.ones((128, 1)), e.reshape(128, 1).int() - 127)).to(torch.bfloat16)
    assert torch.equal(dq_via_fp16.view(torch.int16), _dequant_mxfp8_block32_to_bf16(q, e).view(torch.int16))

    # 3) Demonstrate block-32 UE8M0 superiority over per-tensor E4M3 under 1e6x outlier block
    #    (beyond E4M3's ~131,072x normal+subnormal dynamic range).
    x_ext = torch.randn(64, 32)
    x_ext[0] *= 1e6
    q_b, e_b = _quant_mxfp8_block32(x_ext)
    dq_b = _dequant_mxfp8_block32_to_bf16(q_b, e_b).float()
    sc_t = x_ext.abs().amax() / 448.0
    dq_t = (x_ext / sc_t).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc_t
    rel_small_blk = _rel_l2(dq_b[1:], x_ext[1:])
    rel_small_ten = _rel_l2(dq_t[1:], x_ext[1:])
    assert rel_small_blk < 0.035
    assert rel_small_ten > 0.50  # per-tensor E4M3 collapses into subnormals/zero on small blocks!

    # 4) Verify compressed storage ratio: 1.03125 B/elem vs 2.0 B/elem (~48.44% VRAM savings).
    n_elems = 384 * 384 * 256
    assert (n_elems + n_elems // 32) / n_elems == pytest.approx(1.03125)


def test_w2_fp8_f16_qmax22_bk64_overflow_proof():
    qmax = 22.0
    bk = 64
    assert bk * qmax * qmax == 30976.0 < 65504.0

    # Test adversarial worst-case (+22, +22) and alternating (+22, -22) across L=1..4096.
    lengths = [1, 2, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 384, 512, 768, 1024, 1536, 2048, 4096]
    max_chunk_seen = 0.0
    for L in lengths:
        Lp64 = (L + 63) & ~63
        a = torch.zeros(Lp64, dtype=torch.float8_e4m3fn)
        b = torch.zeros(Lp64, dtype=torch.float8_e4m3fn)
        a[:L] = torch.full((L,), qmax, dtype=torch.float32).to(torch.float8_e4m3fn)
        b[:L] = torch.full((L,), qmax, dtype=torch.float32).to(torch.float8_e4m3fn)
        acc_f32 = torch.tensor(0.0, dtype=torch.float32)
        for k0 in range(0, Lp64, bk):
            # Exact FP16 chunk accumulation matching mma.sync.m16n8k32.f16.e4m3.e4m3.f16.
            d16 = (a[k0:k0 + bk].half() * b[k0:k0 + bk].half()).sum(dtype=torch.float16)
            assert torch.isfinite(d16), f"FP16 overflow at L={L}, k0={k0}"
            if k0 + bk <= L:
                # Full BK=64 chunk of 22*22 = 484 sums to exact 30,976.0 (divisible by FP16 ULP=16).
                assert float(d16.item()) == 30976.0
            max_chunk_seen = max(max_chunk_seen, float(d16.abs().item()))
            acc_f32 = acc_f32 + d16.float()
        assert torch.isfinite(acc_f32)
        # Partial tail chunks have <= 0.5 ULP FP16 rounding (<= 4 at 15,004 -> rel <= 3e-4).
        assert float(acc_f32.item()) == pytest.approx(qmax * qmax * L, rel=1e-3)

        # Alternating sign test (+22, -22)
        b_alt = torch.zeros(Lp64, dtype=torch.float8_e4m3fn)
        signs = torch.where((torch.arange(L) % 2) == 0, qmax, -qmax)
        b_alt[:L] = signs.to(torch.float8_e4m3fn)
        acc_alt = torch.tensor(0.0, dtype=torch.float32)
        for k0 in range(0, Lp64, bk):
            d16 = (a[k0:k0 + bk].half() * b_alt[k0:k0 + bk].half()).sum(dtype=torch.float16)
            assert torch.isfinite(d16)
            acc_alt = acc_alt + d16.float()
        expected = (qmax * qmax) if (L % 2 == 1) else 0.0
        assert float(acc_alt.item()) == pytest.approx(expected, abs=1e-3)

    assert max_chunk_seen == 30976.0
    assert max_chunk_seen < 65504.0


@pytest.mark.parametrize("c_z,h", [(128, 512), (256, 1024)])
def test_w2_mxfp8_and_fp8f16_trimul_swiglu_sim(c_z: int, h: int):
    torch.manual_seed(77 + c_z)
    L = 32
    # 1) TriMul contraction MXFP8 vs FP8-f16 vs FP32 ref.
    a = torch.randn(c_z, L, L)
    b = torch.randn(c_z, L, L)
    ref_ctr = torch.matmul(a, b.transpose(-1, -2))

    aq, ae = _quant_mxfp8_block32(a)
    bq, be = _quant_mxfp8_block32(b)
    mx_ctr = torch.matmul(
        _dequant_mxfp8_block32_to_bf16(aq, ae).float(),
        _dequant_mxfp8_block32_to_bf16(bq, be).float().transpose(-1, -2),
    )
    assert torch.isfinite(mx_ctr).all()
    assert float(F.cosine_similarity(mx_ctr.reshape(1, -1), ref_ctr.reshape(1, -1)).item()) > 0.998

    # FP8-f16 (qmax=22, BK=64)
    sa = a.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 22.0
    sb = b.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 22.0
    aq16 = (a / sa).clamp(-22.0, 22.0).to(torch.float8_e4m3fn)
    bq16 = (b / sb).clamp(-22.0, 22.0).to(torch.float8_e4m3fn)
    d16 = torch.matmul(aq16.half().float(), bq16.half().float().transpose(-1, -2)).half()
    assert torch.isfinite(d16).all()
    f16_ctr = d16.float() * sa * sb.transpose(-1, -2)
    assert float(F.cosine_similarity(f16_ctr.reshape(1, -1), ref_ctr.reshape(1, -1)).item()) > 0.997

    # 2) PairTrans SwiGLU MXFP8 vs FP32 ref.
    tokens = 64
    z_in = torch.randn(tokens, c_z)
    ln_s = torch.randn(c_z) * 0.1 + 1.0
    w_a = torch.randn(h, c_z) * (c_z ** -0.5)
    w_b = torch.randn(h, c_z) * (c_z ** -0.5)
    w_out = torch.randn(c_z, h) * (h ** -0.5)
    xn = _norm_ref(z_in, "ln", ln_s, None, 1e-5)
    ref_sw = z_in + (F.silu(xn @ w_a.T) * (xn @ w_b.T)) @ w_out.T

    xq, xe = _quant_mxfp8_block32(xn)
    waq, wae = _quant_mxfp8_block32(w_a)
    wbq, wbe = _quant_mxfp8_block32(w_b)
    woq, woe = _quant_mxfp8_block32(w_out)
    xd = _dequant_mxfp8_block32_to_bf16(xq, xe).float()
    ha = xd @ _dequant_mxfp8_block32_to_bf16(waq, wae).float().T
    hb = xd @ _dequant_mxfp8_block32_to_bf16(wbq, wbe).float().T
    h_act = ha * (0.5 + 0.5 * torch.tanh(0.5 * ha)) * hb
    hq, he = _quant_mxfp8_block32(h_act)
    mx_sw = z_in + _dequant_mxfp8_block32_to_bf16(hq, he).float() @ _dequant_mxfp8_block32_to_bf16(woq, woe).float().T
    assert torch.isfinite(mx_sw).all()
    assert float(F.cosine_similarity(mx_sw.reshape(1, -1), ref_sw.reshape(1, -1)).item()) > 0.998
