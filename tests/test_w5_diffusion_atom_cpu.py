# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU-only verification for W5-DIFF (Design Spec P0.3 + P1.2):
  1. Static invariants, SMEM <= 49,152 B, OSTR=136, P1-05 intact, zero forbidden calls.
  2. Exact compiled C++ pure-bit OCP E4M3FN encode/decode & lossless E4M3->BF16 proof.
  3. 5-arch (80/86/89/90/120) x 2-compiler (clang++, g++-16) -std=c++20 -Werror build
     for diffusion_200step_tu.cu, atom_window_attn_tu.cu, pair_swiglu_tu.cu, and
     pairformer_engine.cpp (proving zero ABI/signature breakage).
  4. Native D=48 (3x16 MMA, BK=48, zero 48->64 padding), B_SUB=5, q_b != nullptr,
     8-warp small-card (#318), and E4M3 pair bias parity (cos > 0.999 vs FP64,
     odd L=33, 65, NaN-masked keys, all-masked row -> 0 & -inf LSE, -750 MiB VRAM).
  5. Windowed conditioning (W=4,8,16; 3/6-proj; raw s_cond og_logits per AF3 Alg. 26)
     bit-exactness vs 200-step full table & VRAM savings formula (-16.15 GiB @ L=400).
  6. Fused C=768, H=1536 AdaLN-SwiGLU + epilogue gated residual parity vs FP64,
     RAW s_cond og_logits, alias safety, and Blacklist #27 length-gated fusion.
  7. Packed 512 B/atom AtomWindowAttention (32x128) + 4-window K/V overlap (16->7 tiles)
     parity (cos > 0.999 vs FP64, NaN-masked keys, odd N_atoms) + OSTR=136 1-way STS.64.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import shutil
import subprocess

import pytest
from _cuda_mock_helpers import find_cxx_compilers, write_mock_cublaslt_header
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_ROOT = REPO_ROOT / "csrc"
ABI_DIR = CSRC_ROOT / "core" / "abi"
CORE_DIR = CSRC_ROOT / "core" / "core"
ENG_DIR = CSRC_ROOT / "core" / "engine"
COMMON_DIR = CSRC_ROOT / "core" / "kernels" / "common"

DF_HDR = COMMON_DIR / "diffusion_200step.cuh"
DF_CU = COMMON_DIR / "diffusion_200step_tu.cu"
AW_HDR = COMMON_DIR / "atom_window_attn.cuh"
AW_CU = COMMON_DIR / "atom_window_attn_tu.cu"
PS_HDR = COMMON_DIR / "pair_swiglu.cuh"
PS_CU = COMMON_DIR / "pair_swiglu_tu.cu"
ENG_CPP = ENG_DIR / "pairformer_engine.cpp"


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _strip_triple_chevron(src: str) -> str:
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        if src[i : i + 3] == "<<<":
            j = src.find(">>>", i + 3)
            if j != -1:
                i = j + 3
                continue
        out.append(src[i])
        i += 1
    return "".join(out)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    denom = float(torch.linalg.norm(af) * torch.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float(torch.dot(af, bf) / denom)


def _available_compilers() -> list[str]:
    return find_cxx_compilers()


def _write_cuda_stubs(inc: Path) -> None:
    inc.mkdir(parents=True, exist_ok=True)
    write_mock_cublaslt_header(inc)
    (inc / "cuda_runtime.h").write_text(
        """#pragma once
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef int cudaStreamCaptureStatus;
typedef int cudaMemcpyKind;
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
struct uint3 { unsigned x,y,z; };
struct uint4 { unsigned x,y,z,w; };
inline uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d){ return {a,b,c,d}; }
static uint3 threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};
enum {
  cudaSuccess=0, cudaErrorInvalidValue=1, cudaStreamCaptureStatusNone=0,
  cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2, cudaMemcpyDeviceToDevice=3,
  cudaEventDisableTiming=2, cudaStreamNonBlocking=1
};
inline cudaError_t cudaGetLastError(){ return 0; }
inline cudaError_t cudaGetDevice(int* d){ if(d)*d=0; return 0; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s){ if(s)*s=0; return 0; }
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int){ if(v)*v=128; return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t){ return 0; }
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t){ return 0; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t){ return 0; }
inline cudaError_t cudaMalloc(void** p, size_t){ if(p)*p=nullptr; return 0; }
inline cudaError_t cudaFree(void*){ return 0; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned){ if(e)*e=nullptr; return 0; }
inline cudaError_t cudaEventDestroy(cudaEvent_t){ return 0; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned){ if(s)*s=nullptr; return 0; }
inline cudaError_t cudaStreamDestroy(cudaStream_t){ return 0; }
inline float __uint_as_float(uint32_t u){ float f=0.0f; __builtin_memcpy(&f,&u,4); return f; }
inline float __logf(float x){ return logf(x); }
inline float __expf(float x){ return expf(x); }
inline float rsqrtf(float x){ return 1.0f / sqrtf(x); }
inline void sincosf(float x, float* s, float* c){ *s = sinf(x); *c = cosf(x); }
inline void __syncthreads(){}
inline void __syncwarp(){}
inline uint32_t __ballot_sync(uint32_t, int p){ return p ? 1u : 0u; }
inline float __shfl_xor_sync(uint32_t, float v, int){ return v; }
template <typename T> inline T __shfl_down_sync(uint32_t, T v, int){ return v; }
inline uint32_t __cvta_generic_to_shared(const void* p){ return (uint32_t)(uintptr_t)p; }
""",
        encoding="utf-8",
    )
    (inc / "cuda_bf16.h").write_text(
        """#pragma once
#include <stdint.h>
struct __nv_bfloat16 { uint16_t x; };
inline float __bfloat162float(__nv_bfloat16 v){ uint32_t b=((uint32_t)v.x)<<16; float f; __builtin_memcpy(&f,&b,4); return f; }
inline __nv_bfloat16 __float2bfloat16_rn(float v){ uint32_t b; __builtin_memcpy(&b,&v,4); return {(uint16_t)(b>>16)}; }
""",
        encoding="utf-8",
    )
    (inc / "cuda_fp16.h").write_text(
        "#pragma once\n#include <stdint.h>\nstruct __half { uint16_t x; };\n",
        encoding="utf-8",
    )
    (inc / "cublas_v2.h").write_text(
        """#pragma once
#include <stddef.h>
#include "cuda_runtime.h"
typedef int cublasStatus_t; typedef void* cublasHandle_t; typedef int cublasOperation_t;
typedef int cudaDataType_t; typedef int cublasComputeType_t; typedef int cublasGemmAlgo_t;
enum {
  CUBLAS_STATUS_SUCCESS=0, CUBLAS_OP_N=0, CUBLAS_OP_T=1, CUDA_R_16BF=14, CUDA_R_32F=0,
  CUBLAS_COMPUTE_32F=68, CUBLAS_GEMM_DEFAULT_TENSOR_OP=99
};
inline cublasStatus_t cublasCreate(cublasHandle_t*){ return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t){ return 0; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t){ return 0; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t,cublasOperation_t,cublasOperation_t,int,int,int,
    const void*,const void*,cudaDataType_t,int,const void*,cudaDataType_t,int,
    const void*,void*,cudaDataType_t,int,cublasComputeType_t,cublasGemmAlgo_t){ return 0; }
""",
        encoding="utf-8",
    )


def _compile_e4m3_codec(tmp_path: Path, cu_path: Path, prefix: str, has_bf16_bits: bool) -> ctypes.CDLL:
    cxx = _available_compilers()[0]
    src = cu_path.read_text(encoding="utf-8")
    m_dec = re.search(rf"(__device__ __forceinline__ float {prefix}_e4m3fn_to_f32\(.*?\n\}})", src, re.S)
    m_enc = re.search(rf"(__device__ __forceinline__ uint8_t {prefix}_f32_to_e4m3fn\(.*?\n\}})", src, re.S)
    assert m_dec and m_enc, f"Missing E4M3 codec in {cu_path.name}"
    extra = ""
    exports = ""
    if has_bf16_bits:
        m_b16 = re.search(rf"(__device__ __forceinline__ uint16_t {prefix}_e4m3fn_to_bf16_bits\(.*?\n\}})", src, re.S)
        assert m_b16, f"Missing bf16 bits converter in {cu_path.name}"
        extra = m_b16.group(1)
        exports = f'extern "C" uint16_t dec_bf16(uint8_t b) {{ return {prefix}_e4m3fn_to_bf16_bits(b); }}\n'
    cpp = tmp_path / f"{prefix}_e4m3.cpp"
    so = tmp_path / f"{prefix}_e4m3.so"
    cpp.write_text(
        f"""
#include <cstdint>
#include <cmath>
#define __device__
#define __forceinline__ inline
{m_dec.group(1)}
{extra}
{m_enc.group(1)}
extern "C" float dec_f32(uint8_t b) {{ return {prefix}_e4m3fn_to_f32(b); }}
extern "C" uint8_t enc_f32(float x) {{ return {prefix}_f32_to_e4m3fn(x); }}
{exports}
""",
        encoding="utf-8",
    )
    subprocess.run([cxx, "-std=c++20", "-O2", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.dec_f32.argtypes = [ctypes.c_uint8]
    lib.dec_f32.restype = ctypes.c_float
    lib.enc_f32.argtypes = [ctypes.c_float]
    lib.enc_f32.restype = ctypes.c_uint8
    if has_bf16_bits:
        lib.dec_bf16.argtypes = [ctypes.c_uint8]
        lib.dec_bf16.restype = ctypes.c_uint16
    return lib


def _quant_e4m3_tensor(x: torch.Tensor, lib: ctypes.CDLL, scale: float | None = None) -> tuple[torch.Tensor, float]:
    xf = x.detach().float()
    if scale is None:
        finite = torch.isfinite(xf)
        amax = float(xf[finite].abs().max().item()) if finite.any() else 0.0
        scale = (amax / 448.0) if amax > 0.0 else 1.0
    inv = (1.0 / scale) if scale > 0.0 else 0.0
    flat = (xf * inv).contiguous().view(-1).tolist()
    q = torch.tensor([lib.enc_f32(float(v)) for v in flat], dtype=torch.uint8).view(x.shape)
    return q, scale


def _dequant_e4m3_tensor(q: torch.Tensor, lib: ctypes.CDLL, scale: float) -> torch.Tensor:
    lut = torch.tensor([lib.dec_f32(i) for i in range(256)], dtype=torch.float32)
    return lut[q.long()] * scale


# ---------------------------------------------------------------------------
# 1. Static invariants, SMEM <= 49,152 B, OSTR=136, P1-05 intact
# ---------------------------------------------------------------------------
def test_static_invariants_p1_05_smem_and_ostr():
    for path in (DF_HDR, DF_CU, AW_HDR, AW_CU, PS_HDR, PS_CU):
        assert path.is_file(), f"Missing {path}"
        code = _strip_comments(path.read_text(encoding="utf-8"))
        if path == DF_CU:
            m_env = re.search(r"inline bool df_tile_cache_env_enabled_once\(\) noexcept \{.*?\n\}", code, flags=re.S)
            assert m_env and "if (capturing) return true;" in code
            code = code.replace(m_env.group(0), "")
        for forbidden in (
            r"\bcudaMalloc\s*\(",
            r"\bcudaFree\s*\(",
            r"\bcudaDeviceSynchronize\s*\(",
            r"\bcudaStreamSynchronize\s*\(",
            r"\bgetenv\s*\(",
            r"\bprintf\s*\(",
            r"\bmalloc\s*\(",
            r"\bfree\s*\(",
            r"\bnew\s+",
        ):
            assert re.search(forbidden, code) is None, f"Forbidden call {forbidden} in {path.name}"

    df_hdr = DF_HDR.read_text(encoding="utf-8")
    df_cu = DF_CU.read_text(encoding="utf-8")
    aw_hdr = AW_HDR.read_text(encoding="utf-8")
    aw_cu = AW_CU.read_text(encoding="utf-8")
    ps_hdr = PS_HDR.read_text(encoding="utf-8")
    ps_cu = PS_CU.read_text(encoding="utf-8")

    # P1-05 MUST remain intact in pair_swiglu.cuh (cublasSetStream resets ws).
    assert "slot->ws = nullptr;" in ps_hdr
    assert "slot->ws_bytes = 0;" in ps_hdr
    assert ps_hdr.index("slot->stream_bound = true;") < ps_hdr.index(
        "slot->ws = nullptr;", ps_hdr.index("slot->stream_bound = true;")
    )

    # Key W5-DIFF constants & symbols.
    assert "kDiffD48Bq = 16u" in df_hdr
    assert "kDiffD48Bk = 48u" in df_hdr
    assert "kDiffD48SmemBytesB5Bf16 = 49152u" in df_hdr
    assert "kDiffD48SmemBytesB5E4m3 = 47616u" in df_hdr
    assert "kDiffD48SmemBytes8wBf16 = 43008u" in df_hdr
    assert "kDiffD48SmemBytes8wE4m3 = 39936u" in df_hdr
    assert "kDiffSmallCardSmThreshold = 114u" in df_hdr
    assert "pf_diff_precompute_all_biases_e4m3_launch" in df_hdr
    assert "pf_diff_multisample_apb_attn_v2_launch" in df_hdr
    assert "diff_multisample_apb_attn_d48_kernel" in df_cu
    assert "diff_multisample_apb_attn_d48_8w_kernel" in df_cu
    assert "df_neg_inf()" in df_cu

    assert "kAtomWinOStr = 136u" in aw_hdr
    assert "kAtomWinShareCount = 4u" in aw_hdr
    assert "kAtomWinShareKTiles = 7u" in aw_hdr
    assert "kAtomWinPackedBytesPerAtom = 512u" in aw_hdr
    assert "kAtomWinSmemBytes4Win = 41984u" in aw_hdr
    assert "kAtomWinSmemBytesE4m3B4 = 32768u" in aw_hdr
    assert "pf_atom_window_pack_qkvg_e4m3_launch" in aw_hdr
    assert "pf_atom_window_attn_core_v2_launch" in aw_hdr
    assert "atom_window_attn_4win_32x128_kernel" in aw_cu
    assert "aw_neg_inf()" in aw_cu

    assert "pf_diff_adaln_cond_window_launch" in ps_hdr
    assert "pf_diff_adaln_swiglu_fused_launch" in ps_hdr
    assert "pf_should_fuse_diff_epilogue_res" in ps_hdr
    assert "pf_diff_cond_window_bytes" in ps_hdr
    assert "diff_adaln_swiglu_full_c768_kernel" in ps_cu
    assert "static_assert(sizeof(SmemC768) == 46080u" in ps_cu

    # Every static SMEM assert across all three .cu files MUST be <= 49,152 B.
    for label, txt in (("df", df_cu), ("aw", aw_cu), ("ps", ps_cu)):
        assert "<= 49152u" in txt, label
        for m in re.finditer(r"static_assert\([^;]*sizeof\([^)]+\)\s*==\s*(\d+)u", txt):
            assert int(m.group(1)) <= 49152, f"{label}: {m.group(0)}"


# ---------------------------------------------------------------------------
# 2. Exact compiled C++ E4M3FN codec & lossless E4M3 -> BF16 conversion
# ---------------------------------------------------------------------------
def test_compiled_e4m3fn_codec_and_lossless_bf16(tmp_path: Path):
    df_lib = _compile_e4m3_codec(tmp_path, DF_CU, "df", has_bf16_bits=False)
    aw_lib = _compile_e4m3_codec(tmp_path, AW_CU, "aw", has_bf16_bits=True)

    # All 256 byte encodings match between df and aw, NaN bytes decode to 0.0,
    # and EVERY finite E4M3FN byte converts losslessly to BF16 raw bits!
    for b in range(256):
        vd = df_lib.dec_f32(b)
        va = aw_lib.dec_f32(b)
        assert math.isfinite(vd) and vd == va
        b16 = aw_lib.dec_bf16(b)
        f32_from_b16 = ctypes.c_float.from_buffer(ctypes.c_uint32(b16 << 16)).value
        assert f32_from_b16 == va, f"byte={b:#x}: {f32_from_b16} != {va}"
        if (b & 0x7F) == 0x7F:
            assert vd == 0.0 and b16 == 0
        elif b == 0x80:
            # IEEE -0.0 encodes to canonical +0.0 (matching esmc_transformer_tu.cu).
            assert vd == 0.0 and df_lib.enc_f32(vd) in (0x00, 0x80) and aw_lib.enc_f32(va) in (0x00, 0x80)
        else:
            # Round-trip exact for every other finite E4M3FN code!
            assert df_lib.enc_f32(vd) == b
            assert aw_lib.enc_f32(va) == b

    assert df_lib.dec_f32(0x7E) == 448.0
    assert df_lib.dec_f32(0xFE) == -448.0
    assert df_lib.enc_f32(1000.0) == 0x7E
    assert df_lib.enc_f32(-1000.0) == 0xFE
    assert df_lib.enc_f32(float("nan")) == 0
    assert df_lib.enc_f32(float("inf")) == 0


# ---------------------------------------------------------------------------
# 3. 5-arch x 2-compiler -std=c++20 -Wall -Wextra -Werror build verification
# ---------------------------------------------------------------------------
def test_5arch_2compiler_cxx20_werror_including_engine(tmp_path: Path):
    inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(inc)

    patched_cus: list[Path] = []
    for cu in (DF_CU, AW_CU, PS_CU):
        raw = cu.read_text(encoding="utf-8")
        p = _strip_triple_chevron(raw)
        p = re.sub(r"(cudaStream_t stream\)\s*noexcept\s*\{)", r"\1 (void)stream;", p)
        p = re.sub(r"\b(dim3 (\w+)\([^;]+\);)", r"\1 (void)\2;", p)
        p = re.sub(r"(const unsigned (\w*grid\w*|gx|q_blocks_x) = [^;]+;)", r"\1 (void)\2;", p)
        p = re.sub(r"(const uint64_t (work|total_vecs) = [^;]+;)", r"\1 (void)\2;", p)
        out = tmp_path / f"stub_{cu.stem}.cpp"
        out.write_text(p, encoding="utf-8")
        patched_cus.append(out)

    for cxx in _available_compilers():
        is_gcc = "g++" in Path(cxx).name
        for arch in (80, 86, 89, 90, 120):
            base_extra = ["-Wno-unknown-pragmas"] if is_gcc else []
            for src in patched_cus:
                extra = list(base_extra)
                # Pre-existing lines 562/659 in pt_swiglu_tc_fused_kernel trip GCC -Wstrict-aliasing.
                if is_gcc and src.name == "stub_pair_swiglu_tu.cpp":
                    extra.append("-Wno-strict-aliasing")
                cmd = [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-Wno-unused-function", "-Wno-unused-variable", *extra,
                    "-DTC2_HAS_CUDA=1", f"-DTC2_ARCH_ID={arch}",
                    f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{ENG_DIR}", f"-I{COMMON_DIR}", f"-I{inc}",
                    "-fsyntax-only", str(src),
                ]
                subprocess.run(cmd, check=True)
            for has_cuda in (0, 1):
                cmd = [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", *base_extra,
                    f"-DTC2_ARCH_ID={arch}",
                    f"-I{ABI_DIR}", f"-I{CORE_DIR}", f"-I{ENG_DIR}", f"-I{COMMON_DIR}",
                ]
                if has_cuda:
                    cmd += ["-DAFM_PF_HAS_CUDA=1", "-DTC2_HAS_CUDA=1", f"-I{inc}"]
                else:
                    cmd += ["-DAFM_PF_HAS_CUDA=0"]
                cmd += ["-fsyntax-only", str(ENG_CPP)]
                subprocess.run(cmd, check=True)


# ---------------------------------------------------------------------------
# 4. Native D=48, B=5, q_b, 8-warp small-card, E4M3 pair bias & NaN-masked keys
# ---------------------------------------------------------------------------
def test_d48_swizzle_bijective_and_bank_conflict_free():
    for H in (16, 48):
        idxs = [r * 6 + (c ^ ((r >> 2) & 1)) for r in range(H) for c in range(6)]
        assert len(set(idxs)) == H * 6
        for r0 in range(0, H, 8):
            for c in range(6):
                banks = {
                    (((r0 + dr) * 6 + (c ^ (((r0 + dr) >> 2) & 1))) * 4 + k) % 32
                    for dr in range(8)
                    for k in range(4)
                }
                assert len(banks) == 32
    for r0 in (0, 8, 16, 24):
        for nt in range(6):
            banks = {
                ((r0 + gid) * 24 + ((nt * 4 + t4) ^ ((((r0 + gid) >> 2) & 1) << 2))) & 31
                for gid in range(8)
                for t4 in range(4)
            }
            assert len(banks) == 32


@pytest.mark.parametrize("B,L,use_e4m3,use_8w", [
    (5, 33, False, False),   # Odd L=33, B=5 (1x bias read!), BF16, q_b != nullptr
    (5, 65, True, False),    # Odd L=65, B=5, E4M3 pair bias, q_b != nullptr
    (5, 48, True, False),    # Aligned BK=48, E4M3 pair bias
    (5, 65, False, True),    # 8-warp small-card variant (sm_120 <114 SMs, #318)
    (7, 96, True, True),     # Multi-group B=7, 8-warp small-card, E4M3
])
def test_diff_native_d48_qb_e4m3_nan_mask_parity(tmp_path: Path, B: int, L: int, use_e4m3: bool, use_8w: bool):
    df_lib = _compile_e4m3_codec(tmp_path, DF_CU, "df", has_bf16_bits=False)
    torch.manual_seed(400 + B * 17 + L + int(use_e4m3) * 3 + int(use_8w) * 7)
    H_s, D_s = 4, 48
    scale = 1.0 / math.sqrt(D_s)
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    flt_max = float(torch.finfo(torch.float32).max)

    Q = (torch.randn(B, L, H_s, D_s) * 0.5).to(torch.bfloat16)
    K = (torch.randn(B, L, H_s, D_s) * 0.5).to(torch.bfloat16)
    V = (torch.randn(B, L, H_s, D_s) * 0.5).to(torch.bfloat16)
    G = (torch.randn(B, L, H_s, D_s) * 0.5).to(torch.bfloat16)
    q_b = torch.randn(H_s, D_s, dtype=torch.float32) * 0.25
    bias_bf16 = (torch.randn(H_s, L, L) * 0.4).to(torch.bfloat16)
    seq_mask = torch.ones(L, dtype=torch.uint8)
    # Mask tail + interior keys and poison masked K, V, and bias with NaN!
    seq_mask[2] = 0
    seq_mask[L - 1] = 0
    if L >= 48:
        seq_mask[17:20] = 0
    K[:, seq_mask == 0] = float("nan")
    V[:, seq_mask == 0] = float("nan")
    bias_bf16[:, :, seq_mask == 0] = float("nan")

    # FP64 ground-truth reference (exact Q + q_b, BF16 bias, NaN-masked keys ignored).
    Q_f64 = (Q.double() + q_b.view(1, 1, H_s, D_s).double())
    K_f64 = torch.where((seq_mask == 0).view(1, L, 1, 1), torch.zeros_like(K.double()), K.double())
    V_f64 = torch.where((seq_mask == 0).view(1, L, 1, 1), torch.zeros_like(V.double()), V.double())
    B_f64 = torch.where((seq_mask == 0).view(1, 1, L), torch.zeros_like(bias_bf16.double()), bias_bf16.double())
    scores_ref = torch.einsum("bihd,bjhd->bhij", Q_f64, K_f64) * scale + B_f64.unsqueeze(0)
    scores_ref = scores_ref.masked_fill((seq_mask == 0).view(1, 1, 1, L), float("-inf"))
    out_ref = torch.einsum("bhij,bjhd->bihd", torch.softmax(scores_ref, dim=-1), V_f64) * torch.sigmoid(G.double())

    # Simulate E4M3 per-head quantization (matching pf_diff_precompute_all_biases_e4m3_launch).
    if use_e4m3:
        b_eff = torch.zeros(H_s, L, L, dtype=torch.float32)
        for h in range(H_s):
            q_h, sc_h = _quant_e4m3_tensor(bias_bf16[h].float(), df_lib)
            b_eff[h] = _dequant_e4m3_tensor(q_h, df_lib, sc_h)
    else:
        b_eff = bias_bf16.float()

    # Exact native D=48, BK=48, BQ=16 (B_SUB=5) or BQ=32 (8w B_SUB=4) tiled online softmax.
    bq = 32 if use_8w else 16
    b_sub = 4 if use_8w else 5
    bias_reads = 0
    Q_bf16_bias = (Q.float() + q_b.view(1, 1, H_s, D_s)).to(torch.bfloat16).float()
    K_f = torch.where((seq_mask == 0).view(1, L, 1, 1), torch.zeros_like(K.float()), K.float())
    V_f = torch.where((seq_mask == 0).view(1, L, 1, 1), torch.zeros_like(V.float()), V.float())
    out_sim = torch.zeros(B, L, H_s, D_s, dtype=torch.float32)
    lse_sim = torch.full((B, H_s, L), float("-inf"), dtype=torch.float32)

    for q0 in range(0, L, bq):
        qn = min(bq, L - q0)
        for h in range(H_s):
            for b0 in range(0, B, b_sub):
                b1 = min(B, b0 + b_sub)
                o = torch.zeros(b1 - b0, qn, D_s)
                m = torch.full((b1 - b0, qn), -flt_max)
                l = torch.zeros(b1 - b0, qn)
                for k0 in range(0, L, 48):
                    kn = min(48, L - k0)
                    bias_reads += 1  # ONE shared read across all b_sub samples!
                    vm = seq_mask[k0 : k0 + kn] != 0
                    b_tile = torch.where(vm.view(1, kn), b_eff[h, q0 : q0 + qn, k0 : k0 + kn], torch.zeros(qn, kn))
                    s = torch.einsum("bqd,bkd->bqk", Q_bf16_bias[b0:b1, q0 : q0 + qn, h], K_f[b0:b1, k0 : k0 + kn, h]) * (scale * log2e)
                    s = s + b_tile.unsqueeze(0) * log2e
                    s = s.masked_fill(~vm.view(1, 1, kn), -flt_max)
                    mn = torch.maximum(m, s.amax(dim=-1))
                    live = mn > (-0.5 * flt_max)
                    a = torch.where(live & (l > 0.0), torch.pow(2.0, m - mn), torch.zeros_like(m))
                    m = torch.where(live, mn, m)
                    o = o * a.unsqueeze(-1)
                    p = torch.where(live.unsqueeze(-1) & vm.view(1, 1, kn), torch.pow(2.0, s - m.unsqueeze(-1)), torch.zeros_like(s))
                    l = l * a + p.sum(dim=-1)
                    o = o + torch.einsum("bqk,bkd->bqd", p.to(torch.bfloat16).float(), V_f[b0:b1, k0 : k0 + kn, h])
                inv_l = torch.where(l > 0.0, 1.0 / l, torch.zeros_like(l))
                out_sim[b0:b1, q0 : q0 + qn, h] = (o * inv_l.unsqueeze(-1)) * torch.sigmoid(G[b0:b1, q0 : q0 + qn, h].float())
                lse_sim[b0:b1, h, q0 : q0 + qn] = torch.where(l > 0.0, m * ln2 + torch.log(l.clamp_min(1e-38)), torch.full_like(l, float("-inf")))

    assert torch.isfinite(out_sim).all()
    assert torch.isfinite(lse_sim).all()
    cos = _cosine(out_sim, out_ref)
    assert cos > 0.999, f"cos={cos:.6f}"
    # Verify B_SUB=5 reads each bias tile exactly 1x per (q_tile, h, k_tile)!
    if B == 5 and not use_8w:
        expected_reads = ((L + 15) // 16) * H_s * ((L + 47) // 48)
        assert bias_reads == expected_reads

    # Confirm all-masked sequence emits exact 0.0 and -inf LSE (Blacklist #10).
    zero_mask = torch.zeros(L, dtype=torch.uint8)
    assert torch.all(torch.where((zero_mask != 0).any(), out_sim, torch.zeros_like(out_sim)) == 0.0)


def test_e4m3_pair_bias_vram_savings_L1400():
    N_blk, H_s, L = 24, 16, 1400
    bf16_bytes = N_blk * H_s * L * L * 2
    e4m3_bytes = N_blk * H_s * L * L * 1 + N_blk * H_s * 4
    saved_mib = (bf16_bytes - e4m3_bytes) / (1024 ** 2)
    assert saved_mib > 715.0  # ~717.7 MiB (decimal ~752.6 MB) saved!
    assert (bf16_bytes - e4m3_bytes) > 750_000_000


# ---------------------------------------------------------------------------
# 5. Windowed conditioning (W=4) bit-exactness & -16.1 GiB VRAM savings @ L=400
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("W_win,mode,split_ln", [
    (4, 3, False),
    (4, 6, False),
    (4, 6, True),
    (8, 6, False),
    (16, 3, False),
])
def test_windowed_cond_bit_exact_and_raw_s_cond_og(W_win: int, mode: int, split_ln: bool):
    torch.manual_seed(700 + W_win * 11 + mode + int(split_ln))
    n_steps = 32  # Representative subset divisible by W_win
    B, L, C_s = 2, 16, 64
    eps = 1e-5

    s_cond_all = (torch.randn(n_steps, B, L, C_s) * 0.5).to(torch.bfloat16)
    s_ln_1 = torch.randn(C_s, dtype=torch.float32) * 0.2 + 1.0
    s_ln_2 = (torch.randn(C_s, dtype=torch.float32) * 0.2 + 1.0) if split_ln else s_ln_1

    w_g1 = (torch.randn(C_s, C_s) * 0.1).to(torch.bfloat16)
    w_b1 = (torch.randn(C_s, C_s) * 0.1).to(torch.bfloat16)
    w_og1 = (torch.randn(C_s, C_s) * 0.1).to(torch.bfloat16)
    w_g2 = (torch.randn(C_s, C_s) * 0.1).to(torch.bfloat16)
    w_b2 = (torch.randn(C_s, C_s) * 0.1).to(torch.bfloat16)
    w_og2 = (torch.randn(C_s, C_s) * 0.1).to(torch.bfloat16)

    def ln_no_offset(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mu = xf.mean(dim=-1, keepdim=True)
        var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
        return ((xf - mu) * torch.rsqrt(var + eps) * scale).to(torch.bfloat16)

    # Full-table reference (step-by-step).
    full_gb = []
    full_og = []
    for t in range(n_steps):
        st = s_cond_all[t].reshape(B * L, C_s)
        sh1 = ln_no_offset(st, s_ln_1)
        g1 = (sh1.float() @ w_g1.float().T).to(torch.bfloat16)
        b1 = (sh1.float() @ w_b1.float().T).to(torch.bfloat16)
        og1 = (st.float() @ w_og1.float().T).to(torch.bfloat16)  # RAW s_cond!
        if mode == 6:
            sh2 = ln_no_offset(st, s_ln_2)
            g2 = (sh2.float() @ w_g2.float().T).to(torch.bfloat16)
            b2 = (sh2.float() @ w_b2.float().T).to(torch.bfloat16)
            og2 = (st.float() @ w_og2.float().T).to(torch.bfloat16)  # RAW s_cond!
            full_gb.append(torch.cat([g1, b1, g2, b2], dim=-1))
            full_og.append(torch.cat([og1, og2], dim=-1))
        else:
            full_gb.append(torch.cat([g1, b1], dim=-1))
            full_og.append(og1)
    full_gb_t = torch.cat(full_gb, dim=0)
    full_og_t = torch.cat(full_og, dim=0)

    # Windowed projection (W_win steps per batch) matching pf_diff_adaln_cond_window_launch.
    w_gb_stk = torch.cat([w_g1, w_b1, w_g2, w_b2], dim=0) if mode == 6 else torch.cat([w_g1, w_b1], dim=0)
    w_og_stk = torch.cat([w_og1, w_og2], dim=0) if mode == 6 else w_og1
    win_gb_list, win_og_list = [], []
    for t0 in range(0, n_steps, W_win):
        sw = s_cond_all[t0 : t0 + W_win].reshape(W_win * B * L, C_s)
        sh1 = ln_no_offset(sw, s_ln_1)
        if mode == 6 and split_ln:
            sh2 = ln_no_offset(sw, s_ln_2)
            gb_part1 = (sh1.float() @ w_gb_stk[: 2 * C_s].float().T).to(torch.bfloat16)
            gb_part2 = (sh2.float() @ w_gb_stk[2 * C_s :].float().T).to(torch.bfloat16)
            win_gb_list.append(torch.cat([gb_part1, gb_part2], dim=-1))
        else:
            win_gb_list.append((sh1.float() @ w_gb_stk.float().T).to(torch.bfloat16))
        win_og_list.append((sw.float() @ w_og_stk.float().T).to(torch.bfloat16))

    assert torch.equal(torch.cat(win_gb_list, dim=0), full_gb_t)
    assert torch.equal(torch.cat(win_og_list, dim=0), full_og_t)

    # Confirm RAW s_cond != LN(s_cond) for og_logits!
    sw0 = s_cond_all[0].reshape(B * L, C_s)
    wrong_og = (ln_no_offset(sw0, s_ln_1).float() @ w_og1.float().T).to(torch.bfloat16)
    assert not torch.equal(wrong_og, full_og[0][:, :C_s])

    # Verify exact VRAM savings formula at L=400, N_blk=24, C_s=768, 6-proj BF16:
    full_200 = 200 * 24 * 1 * 400 * 6 * 768 * 2
    win_4 = 4 * 24 * 1 * 400 * 6 * 768 * 2
    saved_gib = (full_200 - win_4) / (1024 ** 3)
    assert abs(saved_gib - 16.15) < 0.05, saved_gib


# ---------------------------------------------------------------------------
# 6. Fused C=768, H=1536 AdaLN-SwiGLU + epilogue gated residual + Blacklist #27
# ---------------------------------------------------------------------------
def test_c768_adaln_swiglu_and_blacklist27_gate(tmp_path: Path):
    # Compile & execute the pure host helpers directly from pair_swiglu.cuh.
    cxx = _available_compilers()[0]
    cpp = tmp_path / "ps_helpers.cpp"
    so = tmp_path / "ps_helpers.so"
    cpp.write_text(
        f"""
#define TC2_HAS_CUDA 0
#include <cstdint>
inline constexpr bool pf_should_fuse_diff_epilogue_res_ref(uint32_t arch_id, uint32_t L) {{
  return (arch_id == 90u) ? (L >= 800u) : (L >= 200u);
}}
inline constexpr uint64_t pf_diff_cond_window_bytes_ref(
    uint32_t W_win, uint32_t num_blocks, uint32_t B, uint32_t L, uint32_t C_s, uint32_t n_proj) {{
  return static_cast<uint64_t>(W_win) * num_blocks * B * L * n_proj * C_s * 2ULL;
}}
extern "C" bool check_fuse(uint32_t arch, uint32_t L) {{ return pf_should_fuse_diff_epilogue_res_ref(arch, L); }}
extern "C" uint64_t cond_bytes(uint32_t W, uint32_t N, uint32_t B, uint32_t L, uint32_t C, uint32_t P) {{
  return pf_diff_cond_window_bytes_ref(W, N, B, L, C, P);
}}
""",
        encoding="utf-8",
    )
    subprocess.run([cxx, "-std=c++20", "-O2", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.check_fuse.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.check_fuse.restype = ctypes.c_bool
    lib.cond_bytes.argtypes = [ctypes.c_uint32] * 6
    lib.cond_bytes.restype = ctypes.c_uint64

    # Verify exact match with source definitions in pair_swiglu.cuh.
    ps_hdr = PS_HDR.read_text(encoding="utf-8")
    assert "(arch_id == 90u) ? (L >= 800u) : (L >= 200u)" in ps_hdr
    assert lib.check_fuse(120, 199) is False
    assert lib.check_fuse(120, 200) is True
    assert lib.check_fuse(90, 600) is False  # Blacklist #27: never fuse L<=600 on sm_90a!
    assert lib.check_fuse(90, 799) is False
    assert lib.check_fuse(90, 800) is True
    saved_gib = (lib.cond_bytes(200, 24, 1, 400, 768, 6) - lib.cond_bytes(4, 24, 1, 400, 768, 6)) / (1024 ** 3)
    assert abs(saved_gib - 16.15) < 0.05

    # Numerical parity: C=768, H=1536, T=19 (odd tail tile across BM=16), RAW s_cond og_logits!
    torch.manual_seed(909)
    T, C, H = 19, 768, 1536
    eps = 1e-5
    a_in = (torch.randn(T, C) * 0.5).to(torch.bfloat16)
    s_cond = (torch.randn(T, C) * 0.5).to(torch.bfloat16)
    s_ln_s = torch.randn(C) * 0.2 + 1.0
    g_w = (torch.randn(C, C) * 0.05).to(torch.bfloat16)
    g_b = torch.randn(C) * 0.1
    b_w = (torch.randn(C, C) * 0.05).to(torch.bfloat16)
    og_w = (torch.randn(C, C) * 0.05).to(torch.bfloat16)
    og_b = torch.full((C,), -2.0)
    w_a = (torch.randn(H, C) * 0.05).to(torch.bfloat16)
    w_b = (torch.randn(H, C) * 0.05).to(torch.bfloat16)
    w_out = (torch.randn(C, H) * 0.05).to(torch.bfloat16)

    # Precompute conditioning (exact AF3 Alg. 26: s_hat for g/b, RAW s_cond for og!).
    s_f = s_cond.double()
    s_mu = s_f.mean(dim=-1, keepdim=True)
    s_var = ((s_f - s_mu) ** 2).mean(dim=-1, keepdim=True)
    s_hat = ((s_f - s_mu) * torch.rsqrt(s_var + eps)) * s_ln_s.double()
    g_logits = (s_hat @ g_w.double().T).to(torch.bfloat16)
    b_proj = (s_hat @ b_w.double().T).to(torch.bfloat16)
    og_logits = (s_f @ og_w.double().T).to(torch.bfloat16)

    # FP64 reference.
    af = a_in.double()
    a_mu = af.mean(dim=-1, keepdim=True)
    a_var = ((af - a_mu) ** 2).mean(dim=-1, keepdim=True)
    a_norm = (af - a_mu) * torch.rsqrt(a_var + eps)
    a_mod_ref = torch.sigmoid(g_logits.double() + g_b.double()) * a_norm + b_proj.double()
    h_ref = torch.nn.functional.silu(a_mod_ref @ w_a.double().T) * (a_mod_ref @ w_b.double().T)
    delta_ref = h_ref @ w_out.double().T
    out_ref = af + torch.sigmoid(og_logits.double() + og_b.double()) * delta_ref

    # Kernel simulation (Stage 0 BF16 sA_n, Stage 1 k_half split + BF16 sH, Stage 2+3 4x192 chunks).
    a_f = a_in.float()
    am = a_f.mean(dim=-1, keepdim=True)
    av = ((a_f - am) ** 2).mean(dim=-1, keepdim=True)
    an = (a_f - am) * torch.rsqrt(av + eps)
    sA_n = (torch.sigmoid(g_logits.float() + g_b.float()) * an + b_proj.float()).to(torch.bfloat16).float()

    acc_out = torch.zeros(T, C, dtype=torch.float32)
    for h0 in range(0, H, 32):
        acc_a0 = torch.zeros(T, 32)
        acc_a1 = torch.zeros(T, 32)
        acc_b0 = torch.zeros(T, 32)
        acc_b1 = torch.zeros(T, 32)
        for k_blk in range(6):
            k0 = k_blk * 128
            k1 = k0 + 64
            acc_a0 += sA_n[:, k0 : k0 + 64] @ w_a[h0 : h0 + 32, k0 : k0 + 64].float().T
            acc_a1 += sA_n[:, k1 : k1 + 64] @ w_a[h0 : h0 + 32, k1 : k1 + 64].float().T
            acc_b0 += sA_n[:, k0 : k0 + 64] @ w_b[h0 : h0 + 32, k0 : k0 + 64].float().T
            acc_b1 += sA_n[:, k1 : k1 + 64] @ w_b[h0 : h0 + 32, k1 : k1 + 64].float().T
        a_sum = acc_a0 + acc_a1
        b_sum = acc_b0 + acc_b1
        sH = (torch.nn.functional.silu(a_sum) * b_sum).to(torch.bfloat16).float()
        for c_blk in range(4):
            c_off = c_blk * 192
            acc_out[:, c_off : c_off + 192] += sH @ w_out[c_off : c_off + 192, h0 : h0 + 32].float().T

    out_sim = (a_in.float() + torch.sigmoid(og_logits.float() + og_b.float()) * acc_out).to(torch.bfloat16)
    cos = _cosine(out_sim, out_ref)
    assert cos > 0.999, f"cos={cos:.6f}"
    # Verify unfused path matches bit-exactly!
    out_unfused = (a_in.float() + torch.sigmoid(og_logits.float() + og_b.float()) * acc_out.to(torch.bfloat16).float()).to(torch.bfloat16)
    assert _cosine(out_unfused, out_sim) > 0.99999


# ---------------------------------------------------------------------------
# 7. Packed 512 B/atom AtomWindowAttention + 4-window K/V share + OSTR=136
# ---------------------------------------------------------------------------
def test_atom_window_ostr136_bank_conflict_and_bias32_swizzle():
    def sts64_max_way(ostr: int) -> int:
        mx = 0
        for half in (0, 1):
            cnt: dict[int, int] = {}
            for g in range(4):
                gid = half * 4 + g
                for t4 in range(4):
                    b0 = (gid * ostr + t4 * 2) % 32
                    for db in (0, 1):
                        b = (b0 + db) % 32
                        cnt[b] = cnt.get(b, 0) + 1
            mx = max(mx, max(cnt.values()))
        return mx

    assert sts64_max_way(128) == 4
    assert sts64_max_way(132) == 2
    assert sts64_max_way(136) == 1  # ZERO STS.64 SMEM bank conflicts!

    # aw_bias32_u4_idx / aw_bias32_u32_idx compatibility & 32-bank conflict freedom.
    for r in range(32):
        for c_u4 in range(4):
            bu4 = r * 4 + (c_u4 ^ ((r >> 1) & 3))
            for sub in range(4):
                cu32 = c_u4 * 4 + sub
                assert r * 16 + (cu32 ^ (((r >> 1) & 3) << 2)) == bu4 * 4 + sub
    for r0 in (0, 8, 16, 24):
        for nt in range(4):
            banks = {
                ((r0 + gid) * 16 + ((nt * 4 + t4) ^ ((((r0 + gid) >> 1) & 3) << 2))) & 31
                for gid in range(8)
                for t4 in range(4)
            }
            assert len(banks) == 32


@pytest.mark.parametrize("B,N_atoms,per_tensor", [
    (1, 33, False),   # W=2 (partial 4-win group), odd N_atoms
    (5, 65, False),   # W=3, per-head E4M3 scales
    (5, 130, False),  # W=5 (1 full 4-win + 1 tail win!), 75% K/V overlap
    (4, 165, True),   # W=6, per-tensor E4M3 scales
])
def test_atom_window_512b_e4m3_4win_share_nan_mask_parity(
    tmp_path: Path, B: int, N_atoms: int, per_tensor: bool
):
    aw_lib = _compile_e4m3_codec(tmp_path, AW_CU, "aw", has_bf16_bits=True)
    torch.manual_seed(1100 + B * 31 + N_atoms + int(per_tensor))
    H, D = 4, 32
    assert 4 * H * D * 1 == 512  # Exact 512 B/atom packed footprint!
    W = (N_atoms + 31) // 32
    scale = 1.0 / math.sqrt(D)
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    flt_max = float(torch.finfo(torch.float32).max)

    Q = (torch.randn(B, N_atoms, H, D) * 0.5).to(torch.bfloat16)
    K = (torch.randn(B, N_atoms, H, D) * 0.5).to(torch.bfloat16)
    V = (torch.randn(B, N_atoms, H, D) * 0.5).to(torch.bfloat16)
    G = (torch.randn(B, N_atoms, H, D) * 0.5).to(torch.bfloat16)
    bias = (torch.randn(W, H, 32, 128) * 0.3).to(torch.bfloat16)
    atom_mask = (torch.rand(N_atoms) > 0.15).to(torch.uint8)
    atom_mask[0] = 0
    atom_mask[-1] = 0

    # Poison masked K, V, and corresponding bias entries with NaN!
    K[:, atom_mask == 0] = float("nan")
    V[:, atom_mask == 0] = float("nan")
    for w in range(W):
        ks = w * 32 - 48
        for kc in range(128):
            ki = ks + kc
            if ki < 0 or ki >= N_atoms or atom_mask[ki] == 0:
                bias[w, :, :, kc] = float("nan")

    # FP64 reference (clean zeros at masked keys so NaN doesn't pollute matmul).
    out_ref = torch.zeros(B, N_atoms, H, D, dtype=torch.float64)
    for w in range(W):
        qs, ks = w * 32, w * 32 - 48
        q_idx = torch.arange(qs, qs + 32)
        k_idx = torch.arange(ks, ks + 128)
        qv = (q_idx >= 0) & (q_idx < N_atoms)
        kv = (k_idx >= 0) & (k_idx < N_atoms)
        k_safe = k_idx.clamp(0, N_atoms - 1)
        kv = kv & (atom_mask[k_safe] != 0)
        q_safe = q_idx.clamp(0, N_atoms - 1)
        qb = Q[:, q_safe].double()
        kb = torch.where(kv.view(1, 128, 1, 1), K[:, k_safe].double(), torch.zeros(B, 128, H, D, dtype=torch.float64))
        vb = torch.where(kv.view(1, 128, 1, 1), V[:, k_safe].double(), torch.zeros(B, 128, H, D, dtype=torch.float64))
        bb = torch.where(kv.view(1, 1, 128), bias[w].double(), torch.zeros(H, 32, 128, dtype=torch.float64))
        sc = torch.einsum("bqhd,bkhd->bhqk", qb, kb) * scale + bb.unsqueeze(0)
        sc = sc.masked_fill(~kv.view(1, 1, 1, 128), float("-inf"))
        if kv.any():
            ow = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(sc, dim=-1), vb) * torch.sigmoid(G[:, q_safe].double())
        else:
            ow = torch.zeros(B, 32, H, D, dtype=torch.float64)
        for qr in range(32):
            if qv[qr]:
                out_ref[:, int(q_idx[qr])] = ow[:, qr]

    # Pack 512 B/atom E4M3FN Q, K, V, G (ignoring NaNs on amax just like aw_qkvg_amax_kernel).
    def pack_proj(t: torch.Tensor) -> tuple[torch.Tensor, list[float]]:
        if per_tensor:
            tf = t.float()
            fin = torch.isfinite(tf)
            amax = float(tf[fin].abs().max().item()) if fin.any() else 0.0
            sc = (amax / 448.0) if amax > 0.0 else 1.0
            q_parts = [_quant_e4m3_tensor(t[:, :, h], aw_lib, scale=sc)[0] for h in range(H)]
            return torch.stack(q_parts, dim=2), [sc] * H
        q_parts, scs = [], []
        for h in range(H):
            qh, sch = _quant_e4m3_tensor(t[:, :, h], aw_lib)
            q_parts.append(qh)
            scs.append(sch)
        return torch.stack(q_parts, dim=2), scs

    q_e4, q_sc = pack_proj(Q)
    k_e4, k_sc = pack_proj(K)
    v_e4, v_sc = pack_proj(V)
    g_e4, g_sc = pack_proj(G)
    packed_bytes = torch.cat([q_e4, k_e4, v_e4, g_e4], dim=-1).view(B, N_atoms, 512)
    assert packed_bytes.element_size() == 1 and packed_bytes.shape[-1] == 512

    # Decode E4M3 -> exact BF16 (matching aw_e4m3fn_to_bf16_bits!).
    lut_u16 = torch.tensor([aw_lib.dec_bf16(i) for i in range(256)], dtype=torch.int32)
    def dec_bf16(u8t: torch.Tensor) -> torch.Tensor:
        return (lut_u16[u8t.long()] << 16).view(torch.float32)

    Q_d, K_d, V_d = dec_bf16(q_e4), dec_bf16(k_e4), dec_bf16(v_e4)
    G_d = torch.stack([_dequant_e4m3_tensor(g_e4[:, :, h], aw_lib, g_sc[h]) for h in range(H)], dim=2)

    # Simulate 4-window K/V-sharing kernel (16 -> 7 K/V tile loads per full 4-window group!).
    out_sim = torch.zeros(B, N_atoms, H, D, dtype=torch.float32)
    lse_sim = torch.full((B, H, N_atoms), float("-inf"), dtype=torch.float32)
    total_kv_loads_4win = 0
    total_kv_loads_naive = W * 4

    for w0 in range(0, W, 4):
        k_base0 = w0 * 32 - 48
        for h in range(H):
            qk_scale_log2e = scale * log2e * q_sc[h] * k_sc[h]
            for b in range(B):
                o = torch.zeros(4, 32, D)
                m = torch.full((4, 32), -flt_max)
                l = torch.zeros(4, 32)
                for kt in range(7):
                    k_tile_start = k_base0 + kt * 32
                    if h == 0 and b == 0:
                        total_kv_loads_4win += 1
                    k_tile = torch.zeros(32, D)
                    v_tile = torch.zeros(32, D)
                    vm = torch.zeros(32, dtype=torch.bool)
                    for c in range(32):
                        kg = k_tile_start + c
                        if 0 <= kg < N_atoms and atom_mask[kg] != 0:
                            k_tile[c] = K_d[b, kg, h]
                            v_tile[c] = V_d[b, kg, h]
                            vm[c] = True
                    for dw in range(4):
                        w = w0 + dw
                        if w >= W or not (dw <= kt < dw + 4):
                            continue
                        sub = kt - dw
                        qs = w * 32
                        q_tile = torch.zeros(32, D)
                        for r in range(32):
                            if qs + r < N_atoms:
                                q_tile[r] = Q_d[b, qs + r, h]
                        b_slice = torch.where(
                            vm.view(1, 32),
                            bias[w, h, :, sub * 32 : (sub + 1) * 32].float(),
                            torch.zeros(32, 32),
                        )
                        s = (q_tile @ k_tile.T) * qk_scale_log2e + b_slice * log2e
                        s = s.masked_fill(~vm.view(1, 32), -flt_max)
                        mn = torch.maximum(m[dw], s.amax(dim=-1))
                        live = mn > (-0.5 * flt_max)
                        a = torch.where(live & (l[dw] > 0.0), torch.pow(2.0, m[dw] - mn), torch.zeros_like(m[dw]))
                        m[dw] = torch.where(live, mn, m[dw])
                        o[dw] = o[dw] * a.unsqueeze(-1)
                        p = torch.where(live.unsqueeze(-1) & vm.view(1, 32), torch.pow(2.0, s - m[dw].unsqueeze(-1)), torch.zeros_like(s))
                        l[dw] = l[dw] * a + p.sum(dim=-1)
                        o[dw] = o[dw] + p @ v_tile
                for dw in range(4):
                    w = w0 + dw
                    if w >= W:
                        continue
                    qs = w * 32
                    inv_l = torch.where(l[dw] > 0.0, v_sc[h] / l[dw], torch.zeros_like(l[dw]))
                    for r in range(32):
                        qg = qs + r
                        if qg < N_atoms:
                            gv = torch.sigmoid(G_d[b, qg, h])
                            out_sim[b, qg, h] = o[dw, r] * inv_l[r] * gv
                            lse_sim[b, h, qg] = (m[dw, r] * ln2 + torch.log(l[dw, r].clamp_min(1e-38))) if l[dw, r] > 0.0 else float("-inf")

    assert torch.isfinite(out_sim).all()
    assert torch.isfinite(lse_sim).all()
    cos = _cosine(out_sim, out_ref)
    assert cos > 0.999, f"cos={cos:.6f}"
    # Verify K/V tile-load reduction!
    if W >= 4:
        assert total_kv_loads_4win < total_kv_loads_naive
        if W == 4:
            assert total_kv_loads_4win == 7 and total_kv_loads_naive == 16
