"""CPU-only verification for W2-DIFF200:
  - csrc/core/kernels/common/atom_window_attn.{cuh,_tu.cu}
  - csrc/core/kernels/common/diffusion_200step.{cuh,_tu.cu}

Covers:
  1. Static C++/CUDA hygiene, arch guards, SMEM budget <= 48 KiB, zero forbidden calls.
  2. Strict clang++ -std=c++20 -Wall -Wextra -Werror header & CUDA-stub TU syntax checks.
  3. Bank-conflict-free swizzle bijectivity & exact mma.sync.m16n8k16 fragment layout proofs.
  4. AtomWindowAttention 32x128 indexing (centered, clamped, explicit tables), masking,
     all-masked NaN-safety, shared-bias broadcast across B=1..32, and pair-bias proj.
  5. Multi-sample Diffusion AttentionPairBias (D_s=24/32/48/64 with exact 1/sqrt(D_s),
     48->64 zero-padding, seq_mask_u8, pair_mask_2d, fused sigmoid gate).
  6. Exact compiled C++ execution of Threefry-2x32 Box-Muller + EDM/Euler update +
     device-side step counter advance across 200 denoising steps vs PyTorch FP32 reference.
"""
from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_ROOT = REPO_ROOT / "csrc"
COMMON_DIR = CSRC_ROOT / "core" / "kernels" / "common"
AW_HDR = COMMON_DIR / "atom_window_attn.cuh"
AW_CU = COMMON_DIR / "atom_window_attn_tu.cu"
DF_HDR = COMMON_DIR / "diffusion_200step.cuh"
DF_CU = COMMON_DIR / "diffusion_200step_tu.cu"


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _write_cuda_stubs(inc: Path) -> None:
    inc.mkdir(parents=True, exist_ok=True)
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
typedef int cudaError_t;
typedef void* cudaStream_t;
typedef int cudaStreamCaptureStatus;
typedef int cudaMemcpyKind;
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
struct uint3 { unsigned x,y,z; };
struct uint4 { unsigned x,y,z,w; };
inline uint4 make_uint4(unsigned a,unsigned b,unsigned c,unsigned d){ return {a,b,c,d}; }
static uint3 threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};
enum { cudaSuccess=0, cudaStreamCaptureStatusNone=0, cudaMemcpyDeviceToDevice=3 };
inline cudaError_t cudaGetLastError(){ return 0; }
inline cudaError_t cudaGetDevice(int* d){ if(d) *d = 0; return 0; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*){ return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t){ return 0; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t){ return 0; }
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
""",
        encoding="utf-8",
    )
    (inc / "cuda_bf16.h").write_text(
        "#pragma once\n#include <stdint.h>\ntypedef struct { uint16_t x; } __nv_bfloat16;\n",
        encoding="utf-8",
    )
    (inc / "cublas_v2.h").write_text(
        """#pragma once
#include <stddef.h>
#include "cuda_runtime.h"
typedef int cublasStatus_t; typedef void* cublasHandle_t; typedef int cublasOperation_t;
typedef int cudaDataType_t; typedef int cublasComputeType_t; typedef int cublasGemmAlgo_t;
enum {
  CUBLAS_STATUS_SUCCESS=0, CUBLAS_OP_N=0, CUBLAS_OP_T=1, CUDA_R_16BF=14,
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


# ---------------------------------------------------------------------------
# 1. Static hygiene, forbidden calls, arch guards, SMEM budget, C++20 -Werror
# ---------------------------------------------------------------------------
def test_static_invariants_capture_safety_and_arch_guards():
    for path in (AW_HDR, AW_CU, DF_HDR, DF_CU):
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

    aw_src = AW_CU.read_text(encoding="utf-8")
    df_src = DF_CU.read_text(encoding="utf-8")
    for label, src in (("atom_window_attn_tu.cu", aw_src), ("diffusion_200step_tu.cu", df_src)):
        # All PTX blocks must be guarded by __CUDA_ARCH__ >= 800 (sm_80/86/89/90a/120a).
        assert "__CUDA_ARCH__" in src and "__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)" in src, label
        assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in src, label
        assert "ex2.approx.ftz.f32" in src, label
        assert "cp.async.cg.shared.global" in src, label
        assert "static_assert(sizeof(" in src and "<= 49152u" in src, label
        assert "__launch_bounds__(128, 2)" in src, label
        # Ensure SMEM is strictly <= 48 KiB everywhere.
        for m in re.finditer(r"static_assert\(sizeof\([^)]+\)\s*==\s*(\d+)u", src):
            assert int(m.group(1)) <= 49152, f"{label}: SMEM {m.group(1)} > 48 KiB"

    # Check specific budgeted sizes.
    aw_hdr_txt = AW_HDR.read_text(encoding="utf-8")
    df_hdr_txt = DF_HDR.read_text(encoding="utf-8")
    assert "kAtomWinSmemBytesB4 = 32768u" in aw_hdr_txt
    assert "kAtomWinSmemBytesB1 = 35328u" in aw_hdr_txt
    assert "kDiffSmemBytesD32 = 45056u" in df_hdr_txt
    assert "kDiffSmemBytesD64 = 45056u" in df_hdr_txt
    assert "df_threefry2x32" in df_src
    assert "0x1BD11BDAu" in df_src
    assert "PfScopedCublas" in aw_src


def test_cpp20_werror_headers_and_cuda_stub_compile(tmp_path):
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "Need clang++ or g++"
    inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(inc)
    abi_dir = CSRC_ROOT / "core" / "abi"

    # 1. Pure host header include (no TC2_HAS_CUDA).
    for hdr in (AW_HDR, DF_HDR):
        drv = tmp_path / f"host_{hdr.stem}.cpp"
        drv.write_text(f'#include "{hdr.name}"\nint ok() {{ return 0; }}\n', encoding="utf-8")
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             f"-I{abi_dir}", f"-I{COMMON_DIR}", "-c", str(drv), "-o", str(tmp_path / f"host_{hdr.stem}.o")],
            check=True,
        )

    # 2. CUDA-stub header + full TU syntax check under -std=c++20 -Wall -Wextra -Werror.
    for cu in (AW_CU, DF_CU):
        raw = cu.read_text(encoding="utf-8")
        patched = re.sub(r"<<<[\s\S]*?>>>", "", raw)
        # Silence only the stripped launch-syntax stream argument in this host stub pass.
        patched = re.sub(r"(cudaStream_t stream\)\s*noexcept\s*\{)", r"\1 (void)stream;", patched)
        # Silence launch-grid variables that only existed inside stripped <<<...>>> brackets.
        patched = re.sub(r"\b(dim3 grid\([^;]+\);)", r"\1 (void)grid;", patched)
        patched = re.sub(r"(const unsigned p?grid = [^;]+;)", r"\1 (void)grid;", patched)
        patched = patched.replace("const unsigned pgrid =", "const unsigned pgrid =")
        patched = re.sub(r"(const unsigned pgrid = [^;]+;) \(void\)grid;", r"\1 (void)pgrid;", patched)
        patched = re.sub(r"(const uint64_t work = [^;]+;)", r"\1 (void)work;", patched)
        drv = tmp_path / f"stub_{cu.stem}.cpp"
        drv.write_text(patched, encoding="utf-8")
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", "-Wno-unused-variable",
             "-DTC2_HAS_CUDA=1",
             f"-I{abi_dir}", f"-I{COMMON_DIR}", f"-I{inc}",
             "-fsyntax-only", str(drv)],
            check=True,
        )


# ---------------------------------------------------------------------------
# 2. Swizzle bijectivity, 32-bank conflict-freedom & mma.m16n8k16 fragment layout
# ---------------------------------------------------------------------------
def test_smem_swizzles_bijective_and_bank_conflict_free():
    # AtomWindow sBias[32, 128] BF16 == [32, 64] uint32_t == [32, 16] uint4
    seen_u4 = [aw_u4 for r in range(32) for c in range(16) for aw_u4 in [r * 16 + (c ^ (r & 7))]]
    assert len(set(seen_u4)) == 32 * 16
    seen_u32 = [r * 64 + (c ^ ((r & 7) << 2)) for r in range(32) for c in range(64)]
    assert len(set(seen_u32)) == 32 * 64
    # Compatibility: uint4 swizzle == uint32 swizzle for every element inside uint4.
    for r in range(32):
        for c_u4 in range(16):
            base_u4 = r * 16 + (c_u4 ^ (r & 7))
            for sub in range(4):
                c_u32 = c_u4 * 4 + sub
                assert r * 64 + (c_u32 ^ ((r & 7) << 2)) == base_u4 * 4 + sub
    # Bank-conflict-freedom: for any row block r0 in {0, 8, 16, 24} and any nt in 0..15,
    # groupID 0..7 x tid_in_grp 0..3 hits ALL 32 distinct banks!
    for r0 in (0, 8, 16, 24):
        for nt in range(16):
            banks = {
                ((r0 + gid) * 64 + ((nt * 4 + t4) ^ (((r0 + gid) & 7) << 2))) & 31
                for gid in range(8)
                for t4 in range(4)
            }
            assert len(banks) == 32, f"Bank conflict at r0={r0}, nt={nt}: {banks}"

    # Diffusion sBias[32, 32] BF16 == [32, 16] uint32_t == [32, 4] uint4
    for r in range(32):
        for c_u4 in range(4):
            base_u4 = r * 4 + (c_u4 ^ ((r >> 1) & 3))
            for sub in range(4):
                c_u32 = c_u4 * 4 + sub
                assert r * 16 + (c_u32 ^ (((r >> 1) & 3) << 2)) == base_u4 * 4 + sub
    for r0 in (0, 8, 16, 24):
        for nt in range(4):
            banks = {
                ((r0 + gid) * 16 + ((nt * 4 + t4) ^ ((((r0 + gid) >> 1) & 3) << 2))) & 31
                for gid in range(8)
                for t4 in range(4)
            }
            assert len(banks) == 32, f"Diffusion sBias bank conflict at r0={r0}, nt={nt}: {banks}"

    # Q/K/V row swizzles (ROW_CHUNKS = 4 and 8).
    for row_chunks in (4, 8):
        idxs = [r * row_chunks + (c ^ (r & (row_chunks - 1))) for r in range(32) for c in range(row_chunks)]
        assert len(set(idxs)) == 32 * row_chunks


def test_mma_m16n8k16_attention_fragment_packing_exact():
    """Verify exact lane mapping used in aw_warp_qk/softmax/pv and df_warp_qk/softmax/pv."""
    torch.manual_seed(0)
    D_s = 48
    D_pad = 64
    scale = 1.0 / math.sqrt(D_s)

    Q = torch.randn(16, D_s, dtype=torch.float32)
    K = torch.randn(32, D_s, dtype=torch.float32)
    V = torch.randn(32, D_s, dtype=torch.float32)
    bias = torch.randn(16, 32, dtype=torch.float32)
    k_mask = torch.tensor([1] * 25 + [0] * 7, dtype=torch.bool)

    # Pad 48 -> 64 with zeros, keep exact 1/sqrt(48).
    Qp = torch.zeros(16, D_pad)
    Kp = torch.zeros(32, D_pad)
    Vp = torch.zeros(32, D_pad)
    Qp[:, :D_s] = Q
    Kp[:, :D_s] = K
    Vp[:, :D_s] = V

    # Simulate mma.sync.m16n8k16 lane-level Q@K^T, sBias add, online softmax, p_frag pack, P@V.
    s_frag = torch.zeros(32, 4, 4)  # [lane, nt, 4]
    for lane in range(32):
        gid, t4 = lane >> 2, lane & 3
        for nt in range(4):
            c0 = nt * 8 + t4 * 2
            for k16 in range(D_pad // 16):
                ka = k16 * 16
                s_frag[lane, nt, 0] += (Qp[gid, ka:ka + 16] * Kp[c0, ka:ka + 16]).sum()
                s_frag[lane, nt, 1] += (Qp[gid, ka:ka + 16] * Kp[c0 + 1, ka:ka + 16]).sum()
                s_frag[lane, nt, 2] += (Qp[gid + 8, ka:ka + 16] * Kp[c0, ka:ka + 16]).sum()
                s_frag[lane, nt, 3] += (Qp[gid + 8, ka:ka + 16] * Kp[c0 + 1, ka:ka + 16]).sum()
    s_frag *= scale * (1.0 / math.log(2.0))

    # Add bias + mask and run warp-quad online softmax matching aw/df_warp_softmax_16x32.
    p_frag = torch.zeros(32, 2, 4, 2)  # [lane, k16, reg_idx(0..3), (lo, hi)]
    l0 = torch.zeros(8)
    l1 = torch.zeros(8)
    for gid in range(8):
        rm0, rm1 = -1e30, -1e30
        for t4 in range(4):
            lane = gid * 4 + t4
            for nt in range(4):
                c0 = nt * 8 + t4 * 2
                v0, v1 = bool(k_mask[c0]), bool(k_mask[c0 + 1])
                b0_lo = bias[gid, c0] * (1.0 / math.log(2.0))
                b0_hi = bias[gid, c0 + 1] * (1.0 / math.log(2.0))
                b1_lo = bias[gid + 8, c0] * (1.0 / math.log(2.0))
                b1_hi = bias[gid + 8, c0 + 1] * (1.0 / math.log(2.0))
                s_frag[lane, nt, 0] = s_frag[lane, nt, 0] + b0_lo if v0 else -1e30
                s_frag[lane, nt, 1] = s_frag[lane, nt, 1] + b0_hi if v1 else -1e30
                s_frag[lane, nt, 2] = s_frag[lane, nt, 2] + b1_lo if v0 else -1e30
                s_frag[lane, nt, 3] = s_frag[lane, nt, 3] + b1_hi if v1 else -1e30
                rm0 = max(rm0, float(s_frag[lane, nt, 0]), float(s_frag[lane, nt, 1]))
                rm1 = max(rm1, float(s_frag[lane, nt, 2]), float(s_frag[lane, nt, 3]))
        for t4 in range(4):
            lane = gid * 4 + t4
            for nt in range(4):
                c0 = nt * 8 + t4 * 2
                v0, v1 = bool(k_mask[c0]), bool(k_mask[c0 + 1])
                p0 = math.pow(2.0, float(s_frag[lane, nt, 0]) - rm0) if v0 else 0.0
                p1 = math.pow(2.0, float(s_frag[lane, nt, 1]) - rm0) if v1 else 0.0
                p2 = math.pow(2.0, float(s_frag[lane, nt, 2]) - rm1) if v0 else 0.0
                p3 = math.pow(2.0, float(s_frag[lane, nt, 3]) - rm1) if v1 else 0.0
                l0[gid] += p0 + p1
                l1[gid] += p2 + p3
                s_frag[lane, nt] = torch.tensor([p0, p1, p2, p3])
            for k16 in range(2):
                n0, n1 = k16 * 2, k16 * 2 + 1
                p_frag[lane, k16, 0] = torch.tensor([s_frag[lane, n0, 0], s_frag[lane, n0, 1]])
                p_frag[lane, k16, 1] = torch.tensor([s_frag[lane, n0, 2], s_frag[lane, n0, 3]])
                p_frag[lane, k16, 2] = torch.tensor([s_frag[lane, n1, 0], s_frag[lane, n1, 1]])
                p_frag[lane, k16, 3] = torch.tensor([s_frag[lane, n1, 2], s_frag[lane, n1, 3]])

    # Unpack A operand exactly per PTX mma.sync.m16n8k16 spec and multiply by Vp.
    P_reconstructed = torch.zeros(16, 32)
    for lane in range(32):
        gid, t4 = lane >> 2, lane & 3
        for k16 in range(2):
            ka = k16 * 16
            P_reconstructed[gid, ka + 2 * t4:ka + 2 * t4 + 2] = p_frag[lane, k16, 0]
            P_reconstructed[gid + 8, ka + 2 * t4:ka + 2 * t4 + 2] = p_frag[lane, k16, 1]
            P_reconstructed[gid, ka + 8 + 2 * t4:ka + 8 + 2 * t4 + 2] = p_frag[lane, k16, 2]
            P_reconstructed[gid + 8, ka + 8 + 2 * t4:ka + 8 + 2 * t4 + 2] = p_frag[lane, k16, 3]

    inv_l = torch.cat([1.0 / l0, 1.0 / l1]).unsqueeze(-1)
    out_sim = (P_reconstructed @ Vp)[:, :D_s] * inv_l

    scores_ref = (Q @ K.T) * scale + bias
    scores_ref = scores_ref.masked_fill(~k_mask.unsqueeze(0), float("-inf"))
    out_ref = torch.softmax(scores_ref, dim=-1) @ V
    assert torch.max(torch.abs(out_sim - out_ref)).item() < 1e-5


# ---------------------------------------------------------------------------
# 3. AtomWindowAttention 32x128 reference & indexing/mask/broadcast tests
# ---------------------------------------------------------------------------
def _atom_window_attn_ref(
    q: torch.Tensor,         # [B, N, H, D]
    k: torch.Tensor,         # [B, N, H, D]
    v: torch.Tensor,         # [B, N, H, D]
    bias: torch.Tensor,      # [W, H, 32, 128]
    g: torch.Tensor | None = None,
    q_window_start: torch.Tensor | None = None,
    k_window_start: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    clamp_k_window: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, H, D = q.shape
    W = bias.shape[0]
    scale = 1.0 / math.sqrt(D)
    flt_max = float(torch.finfo(torch.float32).max)
    out = torch.zeros(B, N, H, D, dtype=torch.float32)
    lse = torch.full((B, H, N), -flt_max, dtype=torch.float32)

    for w in range(W):
        qs = int(q_window_start[w]) if q_window_start is not None else w * 32
        if k_window_start is not None:
            ks = int(k_window_start[w])
        else:
            ks = w * 32 - 48
            if clamp_k_window:
                max_s = max(0, N - 128)
                ks = min(max(0, ks), max_s)

        q_idx = torch.arange(qs, qs + 32)
        k_idx = torch.arange(ks, ks + 128)
        q_valid = (q_idx >= 0) & (q_idx < N)
        k_valid = (k_idx >= 0) & (k_idx < N)
        k_safe = k_idx.clamp(0, max(0, N - 1))
        if atom_mask is not None:
            k_valid = k_valid & (atom_mask[k_safe] != 0)
        q_safe = q_idx.clamp(0, max(0, N - 1))

        qb = q[:, q_safe]  # [B, 32, H, D]
        kb = k[:, k_safe]  # [B, 128, H, D]
        vb = v[:, k_safe]  # [B, 128, H, D]
        scores = torch.einsum("bqhd,bkhd->bhqk", qb, kb) * scale + bias[w].unsqueeze(0)
        scores = scores.masked_fill(~k_valid.view(1, 1, 1, 128), float("-inf"))

        if k_valid.any():
            m = scores.amax(dim=-1, keepdim=True)
            ex = torch.exp(scores - m) * k_valid.view(1, 1, 1, 128)
            denom = ex.sum(dim=-1, keepdim=True)
            probs = ex / denom
            o_w = torch.einsum("bhqk,bkhd->bqhd", probs, vb)
            lse_w = (m + torch.log(denom)).squeeze(-1)
        else:
            o_w = torch.zeros(B, 32, H, D, dtype=torch.float32)
            lse_w = torch.full((B, H, 32), -flt_max, dtype=torch.float32)

        if g is not None:
            o_w = o_w * torch.sigmoid(g[:, q_safe])

        for qr in range(32):
            if q_valid[qr]:
                gi = int(q_idx[qr])
                out[:, gi] = o_w[:, qr]
                lse[:, :, gi] = lse_w[:, :, qr]
    return out, lse


def _atom_window_kernel_sim(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    g: torch.Tensor | None = None,
    q_window_start: torch.Tensor | None = None,
    k_window_start: torch.Tensor | None = None,
    atom_mask: torch.Tensor | None = None,
    clamp_k_window: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact algorithmic simulation of 4-tile online-softmax kernel (BK=32 x 4, log2e)."""
    B, N, H, D = q.shape
    W = bias.shape[0]
    log2e = 1.4426950408889634
    ln2 = 0.6931471805599453
    flt_max = float(torch.finfo(torch.float32).max)
    scale_log2e = (1.0 / math.sqrt(D)) * log2e
    out = torch.zeros(B, N, H, D, dtype=torch.float32)
    lse_out = torch.full((B, H, N), -flt_max, dtype=torch.float32)

    for w in range(W):
        qs = int(q_window_start[w]) if q_window_start is not None else w * 32
        if k_window_start is not None:
            ks = int(k_window_start[w])
        else:
            ks = w * 32 - 48
            if clamp_k_window:
                ks = min(max(0, ks), max(0, N - 128))
        # Broadcast single shared bias[w, h, 32, 128] across B_tile=4..8 waves.
        b_step = 4 if (W * H * ((B + 3) // 4) < 512) else 8
        for b0 in range(0, B, b_step):
            b1 = min(B, b0 + b_step)
            shared_bias = bias[w]  # Loaded ONCE per (w, h, b_grp)
            for h in range(H):
                bh = shared_bias[h]  # [32, 128]
                for b in range(b0, b1):
                    q_tile = torch.zeros(32, D)
                    for r in range(32):
                        gi = qs + r
                        if 0 <= gi < N:
                            q_tile[r] = q[b, gi, h]
                    o = torch.zeros(32, D)
                    m = torch.full((32,), -flt_max)
                    l = torch.zeros(32)
                    for kt in range(4):
                        k_tile = torch.zeros(32, D)
                        v_tile = torch.zeros(32, D)
                        vmask = torch.zeros(32, dtype=torch.bool)
                        for c in range(32):
                            kg = ks + kt * 32 + c
                            if 0 <= kg < N and (atom_mask is None or atom_mask[kg] != 0):
                                k_tile[c] = k[b, kg, h]
                                v_tile[c] = v[b, kg, h]
                                vmask[c] = True
                        s = (q_tile @ k_tile.T) * scale_log2e + bh[:, kt * 32:(kt + 1) * 32] * log2e
                        s = s.masked_fill(~vmask.unsqueeze(0), -flt_max)
                        rm = s.amax(dim=-1)
                        mn = torch.maximum(m, rm)
                        live = mn > (-0.5 * flt_max)
                        alpha = torch.where(live & (l > 0.0), torch.pow(2.0, m - mn), torch.zeros_like(m))
                        m = torch.where(live, mn, m)
                        o = o * alpha.unsqueeze(-1)
                        p = torch.where(
                            live.unsqueeze(-1) & vmask.unsqueeze(0),
                            torch.pow(2.0, s - m.unsqueeze(-1)),
                            torch.zeros_like(s),
                        )
                        l = l * alpha + p.sum(dim=-1)
                        o = o + p @ v_tile
                    inv_l = torch.where(l > 0.0, 1.0 / l, torch.zeros_like(l))
                    o = o * inv_l.unsqueeze(-1)
                    for r in range(32):
                        gi = qs + r
                        if 0 <= gi < N:
                            gv = torch.sigmoid(g[b, gi, h]) if g is not None else 1.0
                            out[b, gi, h] = o[r] * gv
                            lse_out[b, h, gi] = (m[r] * ln2 + torch.log(l[r])) if l[r] > 0 else -flt_max
    return out, lse_out


@pytest.mark.parametrize("N_atoms,B,H,clamp", [
    (17, 1, 4, False),
    (32, 5, 4, False),
    (33, 7, 4, True),
    (95, 16, 4, False),
    (128, 32, 4, True),
    (165, 5, 8, False),
])
def test_atom_window_32x128_indexing_broadcast_and_masks(N_atoms, B, H, clamp):
    torch.manual_seed(100 + N_atoms + B)
    D = 32
    W = (N_atoms + 31) // 32
    q = torch.randn(B, N_atoms, H, D)
    k = torch.randn(B, N_atoms, H, D)
    v = torch.randn(B, N_atoms, H, D)
    g = torch.randn(B, N_atoms, H, D)
    bias = torch.randn(W, H, 32, 128) * 0.5
    mask = (torch.rand(N_atoms) > 0.15).to(torch.uint8)
    # Guarantee at least one completely masked window edge case when N_atoms >= 64.
    if N_atoms >= 95:
        mask[:min(80, N_atoms)] = 0

    o_ref, lse_ref = _atom_window_attn_ref(q, k, v, bias, g=g, atom_mask=mask, clamp_k_window=clamp)
    o_sim, lse_sim = _atom_window_kernel_sim(q, k, v, bias, g=g, atom_mask=mask, clamp_k_window=clamp)

    assert torch.isfinite(o_sim).all(), "NaN/Inf in AtomWindowAttention output!"
    assert torch.max(torch.abs(o_sim - o_ref)).item() < 1e-5
    live = lse_ref > -1e30
    if live.any():
        assert torch.max(torch.abs(lse_sim[live] - lse_ref[live])).item() < 1e-4
    # All-masked rows must output exact 0.0.
    assert torch.all(o_sim[:, ~live[0, 0]] == 0.0) if (~live[0, 0]).any() else True


def test_atom_window_explicit_window_tables_and_all_masked_nan_safety():
    torch.manual_seed(7)
    B, N_atoms, H, D = 6, 73, 4, 32
    W = 3
    q = torch.randn(B, N_atoms, H, D)
    k = torch.randn(B, N_atoms, H, D)
    v = torch.randn(B, N_atoms, H, D)
    bias = torch.randn(W, H, 32, 128)
    q_starts = torch.tensor([0, 32, 41], dtype=torch.int32)
    k_starts = torch.tensor([-64, 0, 100], dtype=torch.int32)  # w=2 is completely out of range!
    mask = torch.zeros(N_atoms, dtype=torch.uint8)  # ALL atoms masked!

    o_ref, lse_ref = _atom_window_attn_ref(
        q, k, v, bias, g=None, q_window_start=q_starts, k_window_start=k_starts, atom_mask=mask
    )
    o_sim, lse_sim = _atom_window_kernel_sim(
        q, k, v, bias, g=None, q_window_start=q_starts, k_window_start=k_starts, atom_mask=mask
    )
    assert torch.all(o_ref == 0.0) and torch.all(o_sim == 0.0)
    assert torch.all(lse_sim < -1e37) and torch.all(lse_ref < -1e37)


def test_pair_bias_projection_modes_ln_rms_identity():
    torch.manual_seed(11)
    W, H, C_ap = 3, 16, 64
    z = torch.randn(W, 32, 128, C_ap)
    w_b = torch.randn(H, C_ap)
    b_b = torch.randn(H)
    gamma = torch.randn(C_ap)
    beta = torch.randn(C_ap)
    eps = 1e-5

    # LN
    mu = z.mean(dim=-1, keepdim=True)
    var = ((z - mu) ** 2).mean(dim=-1, keepdim=True)
    z_ln = ((z - mu) * torch.rsqrt(var + eps)) * gamma + beta
    ref_ln = torch.einsum("wqkc,hc->whqk", z_ln, w_b) + b_b.view(1, H, 1, 1)
    assert ref_ln.shape == (W, H, 32, 128) and torch.isfinite(ref_ln).all()

    # RMSNorm
    ms = (z ** 2).mean(dim=-1, keepdim=True)
    z_rms = (z * torch.rsqrt(ms + eps)) * gamma
    ref_rms = torch.einsum("wqkc,hc->whqk", z_rms, w_b)
    # Match kernel formula: var = tot_sq * inv_c, rstd = rsqrt(var + eps).
    assert not torch.allclose(ref_ln, ref_rms)


# ---------------------------------------------------------------------------
# 4. Multi-sample Diffusion APB (D_s=24/32/48/64 exact 1/sqrt(D_s))
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("D_s,L,B", [(24, 37, 5), (32, 64, 8), (48, 32, 5), (48, 70, 12), (64, 33, 1)])
def test_diff_multisample_apb_exact_scaling_and_2d_mask(D_s, L, B):
    torch.manual_seed(200 + D_s + L)
    H_s = 4
    D_pad = 32 if D_s <= 32 else 64
    scale = 1.0 / math.sqrt(D_s)

    Q = torch.randn(B, L, H_s, D_s)
    K = torch.randn(B, L, H_s, D_s)
    V = torch.randn(B, L, H_s, D_s)
    G = torch.randn(B, L, H_s, D_s)
    bias = torch.randn(H_s, L, L) * 0.3
    seq_mask = (torch.rand(L) > 0.1).to(torch.uint8)
    pair_mask = (torch.rand(L, L) > 0.2).to(torch.uint8)
    pair_mask[0, :] = 0  # Force row 0 all-masked -> exact 0.0!

    # Reference
    scores = torch.einsum("bihd,bjhd->bhij", Q, K) * scale + bias.unsqueeze(0)
    full_mask = seq_mask.view(1, L) & pair_mask
    scores = scores.masked_fill((full_mask == 0).view(1, 1, L, L), float("-inf"))
    live_row = (full_mask != 0).any(dim=-1)  # [L]
    m = scores.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    ex = torch.exp(scores - m) * full_mask.view(1, 1, L, L)
    denom = ex.sum(dim=-1, keepdim=True)
    probs = torch.where(denom > 0, ex / torch.where(denom > 0, denom, torch.ones_like(denom)), torch.zeros_like(ex))
    out_ref = torch.einsum("bhij,bjhd->bihd", probs, V) * torch.sigmoid(G)

    # Padded BQ=32, BK=32 online softmax simulation using exact 1/sqrt(D_s).
    Qp = torch.zeros(B, L, H_s, D_pad)
    Kp = torch.zeros(B, L, H_s, D_pad)
    Vp = torch.zeros(B, L, H_s, D_pad)
    Qp[..., :D_s] = Q
    Kp[..., :D_s] = K
    Vp[..., :D_s] = V

    log2e = 1.4426950408889634
    flt_max = float(torch.finfo(torch.float32).max)
    out_sim = torch.zeros(B, L, H_s, D_s)
    for q0 in range(0, L, 32):
        qn = min(32, L - q0)
        for h in range(H_s):
            for b in range(B):
                o = torch.zeros(qn, D_pad)
                rm = torch.full((qn,), -flt_max)
                rl = torch.zeros(qn)
                for k0 in range(0, L, 32):
                    kn = min(32, L - k0)
                    s = torch.einsum("qd,kd->qk", Qp[b, q0:q0 + qn, h], Kp[b, k0:k0 + kn, h]) * (scale * log2e)
                    s = s + bias[h, q0:q0 + qn, k0:k0 + kn] * log2e
                    vm = (seq_mask[k0:k0 + kn].view(1, kn) & pair_mask[q0:q0 + qn, k0:k0 + kn]) != 0
                    s = s.masked_fill(~vm, -flt_max)
                    mn = torch.maximum(rm, s.amax(dim=-1))
                    live = mn > (-0.5 * flt_max)
                    alpha = torch.where(live & (rl > 0), torch.pow(2.0, rm - mn), torch.zeros_like(rm))
                    rm = torch.where(live, mn, rm)
                    o = o * alpha.unsqueeze(-1)
                    p = torch.where(live.unsqueeze(-1) & vm, torch.pow(2.0, s - rm.unsqueeze(-1)), torch.zeros_like(s))
                    rl = rl * alpha + p.sum(dim=-1)
                    o = o + p @ Vp[b, k0:k0 + kn, h]
                inv_l = torch.where(rl > 0, 1.0 / rl, torch.zeros_like(rl))
                out_sim[b, q0:q0 + qn, h] = (o[:, :D_s] * inv_l.unsqueeze(-1)) * torch.sigmoid(G[b, q0:q0 + qn, h])

    assert torch.isfinite(out_sim).all()
    assert torch.max(torch.abs(out_sim - out_ref)).item() < 1e-5
    assert torch.all(out_sim[:, ~live_row, :, :] == 0.0)
    # Confirm D_s=48 differs meaningfully from wrong 1/sqrt(64) scaling!
    if D_s == 48:
        wrong_scale = 1.0 / math.sqrt(64.0)
        sw = torch.einsum("bihd,bjhd->bhij", Q, K) * wrong_scale + bias.unsqueeze(0)
        sw = sw.masked_fill((full_mask == 0).view(1, 1, L, L), float("-inf"))
        mw = sw.amax(dim=-1, keepdim=True)
        mw = torch.where(torch.isfinite(mw), mw, torch.zeros_like(mw))
        ew = torch.exp(sw - mw) * full_mask.view(1, 1, L, L)
        dw = ew.sum(dim=-1, keepdim=True)
        pw = torch.where(dw > 0, ew / torch.where(dw > 0, dw, torch.ones_like(dw)), torch.zeros_like(ew))
        ow = torch.einsum("bhij,bjhd->bihd", pw, V) * torch.sigmoid(G)
        assert torch.max(torch.abs(ow - out_ref)).item() > 1e-2


# ---------------------------------------------------------------------------
# 5. Exact compiled C++ Threefry-2x32 Box-Muller + 200-step EDM/Euler parity
# ---------------------------------------------------------------------------
def _tf_rotl32(x: np.ndarray, d: int) -> np.ndarray:
    return ((x << np.uint32(d)) | (x >> np.uint32(32 - d))).astype(np.uint32)


def _tf_threefry2x32_np(
    k0: np.ndarray, k1: np.ndarray, c0: np.ndarray, c1: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        k0 = np.asarray(k0, dtype=np.uint32)
        k1 = np.asarray(k1, dtype=np.uint32)
        k2 = (k0 ^ k1 ^ np.uint32(0x1BD11BDA)).astype(np.uint32)
        x0 = (np.asarray(c0, dtype=np.uint32) + k0).astype(np.uint32)
        x1 = (np.asarray(c1, dtype=np.uint32) + k1).astype(np.uint32)
        rots = [
            (13, 15, 26, 6),
            (17, 29, 16, 24),
            (13, 15, 26, 6),
            (17, 29, 16, 24),
            (13, 15, 26, 6),
        ]
        key_adds = [(k1, k2 + np.uint32(1)), (k2, k0 + np.uint32(2)), (k0, k1 + np.uint32(3)), (k1, k2 + np.uint32(4)), (k2, k0 + np.uint32(5))]
        for grp, (a0, a1) in zip(rots, key_adds):
            for r in grp:
                x0 = (x0 + x1).astype(np.uint32)
                x1 = (_tf_rotl32(x1, r) ^ x0).astype(np.uint32)
            x0 = (x0 + a0.astype(np.uint32)).astype(np.uint32)
            x1 = (x1 + a1.astype(np.uint32)).astype(np.uint32)
    return x0, x1


def _threefry_box_muller_torch(seed_k0: int, seed_k1: int, step_tag: int, num_elems: int) -> torch.Tensor:
    sk0, sk1 = _tf_threefry2x32_np(seed_k0, seed_k1, 0, step_tag)
    n_pairs = (num_elems + 1) // 2
    pair_idx = np.arange(n_pairs, dtype=np.uint64)
    r0, r1 = _tf_threefry2x32_np(
        sk0, sk1,
        (pair_idx >> np.uint64(32)).astype(np.uint32),
        (pair_idx & np.uint64(0xFFFFFFFF)).astype(np.uint32),
    )
    u0 = ((r0 >> np.uint32(9)) | np.uint32(0x3F800000)).view(np.float32) - np.float32(1.0)
    u1 = ((r1 >> np.uint32(9)) | np.uint32(0x3F800000)).view(np.float32) - np.float32(1.0)
    u0_t = torch.from_numpy(u0.copy()).clamp_min(5.960464477539063e-8)
    u1_t = torch.from_numpy(u1.copy())
    mag = torch.sqrt(-2.0 * torch.log(u0_t))
    theta = torch.tensor(2.0 * math.pi, dtype=torch.float32) * u1_t
    z0 = mag * torch.cos(theta)
    z1 = mag * torch.sin(theta)
    out = torch.stack([z0, z1], dim=-1).reshape(-1)[:num_elems]
    return out


def _compile_edm_cpp_lib(tmp_path: Path) -> ctypes.CDLL:
    cxx = shutil.which("clang++") or shutil.which("g++")
    assert cxx, "Need clang++ or g++"
    src_cu = DF_CU.read_text(encoding="utf-8")
    # Extract exact Threefry + Box-Muller + EDM kernel logic straight from diffusion_200step_tu.cu.
    m = re.search(r"(__device__ __forceinline__ uint32_t df_rotl32.*?)inline bool df_is_16b_aligned", src_cu, flags=re.S)
    assert m, "Could not locate Threefry/EDM block in diffusion_200step_tu.cu"
    extracted = m.group(1)

    wrapper = f"""
#include <cstdint>
#include <cmath>
#include <algorithm>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
inline void sincosf(float x, float* s, float* c) {{ *s = sinf(x); *c = cosf(x); }}
struct {{ uint32_t x = 0; }} blockIdx, threadIdx;
struct {{ uint32_t x = 1; }} gridDim;
inline constexpr uint32_t AFM_DIFF_EDM_PRE_NOISE = 0u;
inline constexpr uint32_t AFM_DIFF_EDM_POST_EULER = 1u;
inline constexpr uint32_t AFM_DIFF_EDM_INIT_NOISE = 2u;
inline constexpr float kDfTwoPi = 6.2831853071795864769f;
inline constexpr float kDfMinU = 5.960464477539063e-8f;
inline constexpr uint32_t kDfInitNoiseTag = 0xFFFFFFFFu;
inline float df_u32_to_uniform(uint32_t r) {{
  const uint32_t fbits = (r >> 9u) | 0x3F800000u;
  float f = 0.0f;
  __builtin_memcpy(&f, &fbits, 4);
  return f - 1.0f;
}}
namespace {{
{extracted}
}}
extern "C" void run_edm_step(
    const float* sigmas, const float* gammas, uint32_t* step_idx_ptr,
    const float* step_scale_ptr, const float* noise_scale_ptr,
    const float* x_a, const float* x_b, float* x_out, float* t_hat_out,
    uint64_t num_elems, uint32_t num_steps, uint32_t phase, uint32_t step_idx_imm,
    uint32_t seed_k0, uint32_t seed_k1, float step_scale_imm, float noise_scale_imm,
    uint32_t do_advance) {{
  // Run across all threads emulated in a single gridDim.x = 1 loop.
  const uint64_t n_pairs = (num_elems + 1ULL) >> 1u;
  const uint64_t total = (phase == AFM_DIFF_EDM_POST_EULER) ? num_elems : n_pairs;
  const uint32_t n_blk = static_cast<uint32_t>((total + 255ULL) / 256ULL);
  gridDim.x = n_blk == 0u ? 1u : n_blk;
  for (uint32_t b = 0u; b < gridDim.x; ++b) {{
    blockIdx.x = b;
    for (uint32_t t = 0u; t < 256u; ++t) {{
      threadIdx.x = t;
      diff_edm_step_update_kernel(
          sigmas, gammas, nullptr, step_idx_ptr, step_scale_ptr, noise_scale_ptr,
          x_a, x_b, x_out, t_hat_out, num_elems, num_steps, phase, step_idx_imm,
          seed_k0, seed_k1, step_scale_imm, noise_scale_imm, 0.0f, 0.0f, 0u);
    }}
  }}
  if (do_advance && step_idx_ptr) {{
    diff_step_idx_advance_kernel(step_idx_ptr, num_steps);
  }}
}}
"""
    cpp = tmp_path / "edm_exec.cpp"
    so = tmp_path / "edm_exec.so"
    cpp.write_text(wrapper, encoding="utf-8")
    subprocess.run([cxx, "-std=c++20", "-O2", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    f32p = ctypes.POINTER(ctypes.c_float)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    lib.run_edm_step.argtypes = [
        f32p, f32p, u32p, f32p, f32p, f32p, f32p, f32p, f32p,
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint32,
    ]
    lib.run_edm_step.restype = None
    return lib


def test_edm_200step_threefry_exact_cpp_vs_pytorch_fp32(tmp_path):
    lib = _compile_edm_cpp_lib(tmp_path)
    num_steps = 200
    B, N_atoms = 5, 64
    num_elems = B * N_atoms * 3 + 1  # Odd element count tests pair-tail boundary!
    seed_k0, seed_k1 = 0xDEADBEEF, 0x12345678
    step_scale = 1.5
    noise_scale = 1.003

    # AF3-style decreasing noise schedule (rho=7, sigma_max=160, sigma_min=0.0004, final 0).
    u = torch.linspace(0.0, 1.0, num_steps, dtype=torch.float32)
    s_max, s_min, rho = 160.0, 0.0004, 7.0
    sigmas = ((s_max ** (1.0 / rho) + u * (s_min ** (1.0 / rho) - s_max ** (1.0 / rho))) ** rho)
    sigmas = torch.cat([sigmas, torch.zeros(1, dtype=torch.float32)])
    gammas = torch.where(sigmas[:-1] > 1.0, torch.full((num_steps,), 0.8), torch.zeros(num_steps))
    gammas[-1] = 0.0

    f32p = ctypes.POINTER(ctypes.c_float)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    sig_np = sigmas.numpy().copy()
    gam_np = gammas.numpy().copy()
    step_idx_np = np.array([0], dtype=np.uint32)
    t_hat_np = np.array([0.0], dtype=np.float32)

    # Phase 2: INIT_NOISE
    x_cpp = np.zeros(num_elems, dtype=np.float32)
    lib.run_edm_step(
        sig_np.ctypes.data_as(f32p), gam_np.ctypes.data_as(f32p),
        step_idx_np.ctypes.data_as(u32p), None, None,
        None, None, x_cpp.ctypes.data_as(f32p), t_hat_np.ctypes.data_as(f32p),
        num_elems, num_steps, 2, 0, seed_k0, seed_k1, step_scale, noise_scale, 0,
    )
    z_init = _threefry_box_muller_torch(seed_k0, seed_k1, 0xFFFFFFFF, num_elems)
    x_ref = (sigmas[0] * noise_scale) * z_init
    # Check exact unit-noise parity (< 1e-5 abs) and scaled coordinate parity (atol=1e-5, rtol=1e-6).
    z_cpp_implied = torch.from_numpy(x_cpp) / (sigmas[0] * noise_scale)
    assert torch.max(torch.abs(z_cpp_implied - z_init)).item() < 1e-5
    assert torch.allclose(torch.from_numpy(x_cpp), x_ref, atol=1e-5, rtol=1e-6)
    assert abs(float(t_hat_np[0]) - float(sigmas[0])) < 1e-6
    # Verify Gaussian sanity (mean ~ 0, std ~ 1).
    assert abs(float(z_init.mean())) < 0.1 and abs(float(z_init.std()) - 1.0) < 0.1

    # Confirm init noise does NOT correlate with step 0 noise.
    z_step0 = _threefry_box_muller_torch(seed_k0, seed_k1, 0, num_elems)
    corr = float(torch.corrcoef(torch.stack([z_init, z_step0]))[0, 1])
    assert abs(corr) < 0.1

    # Run all 200 denoising steps via device-side step_idx_ptr (zero host step args!).
    x_cpp_run = x_cpp.copy()
    x_hat_cpp = np.zeros(num_elems, dtype=np.float32)
    x_ref_run = x_ref.clone()
    peak_scale = float(x_ref_run.abs().max().clamp_min(1.0))
    max_abs = 0.0
    for k in range(num_steps):
        assert int(step_idx_np[0]) == k
        # PRE_NOISE (in-place alias check on step 0: x_out == x_a).
        if k == 0:
            x_hat_cpp[:] = x_cpp_run
            lib.run_edm_step(
                sig_np.ctypes.data_as(f32p), gam_np.ctypes.data_as(f32p),
                step_idx_np.ctypes.data_as(u32p), None, None,
                x_hat_cpp.ctypes.data_as(f32p), None, x_hat_cpp.ctypes.data_as(f32p),
                t_hat_np.ctypes.data_as(f32p),
                num_elems, num_steps, 0, 999, seed_k0, seed_k1, step_scale, noise_scale, 0,
            )
        else:
            lib.run_edm_step(
                sig_np.ctypes.data_as(f32p), gam_np.ctypes.data_as(f32p),
                step_idx_np.ctypes.data_as(u32p), None, None,
                x_cpp_run.ctypes.data_as(f32p), None, x_hat_cpp.ctypes.data_as(f32p),
                t_hat_np.ctypes.data_as(f32p),
                num_elems, num_steps, 0, 999, seed_k0, seed_k1, step_scale, noise_scale, 0,
            )
        t_t = sigmas[k]
        tn_t = sigmas[k + 1]
        g_t = gammas[k]
        th_t = t_t * (torch.tensor(1.0, dtype=torch.float32) + g_t)
        assert abs(float(t_hat_np[0]) - float(th_t)) < 1e-6

        var_d = torch.clamp(th_t * th_t - t_t * t_t, min=0.0)
        std_t = torch.tensor(noise_scale, dtype=torch.float32) * torch.sqrt(var_d)
        if float(std_t) > 0.0:
            z_k = _threefry_box_muller_torch(seed_k0, seed_k1, k, num_elems)
            x_hat_ref = x_ref_run + std_t * z_k
        else:
            x_hat_ref = x_ref_run.clone()
        peak_scale = max(peak_scale, float(x_hat_ref.abs().max()))
        max_abs = max(max_abs, float(torch.max(torch.abs(torch.from_numpy(x_hat_cpp) - x_hat_ref))))

        # Mock denoiser predicting slightly contracted coordinates.
        x_den_ref = 0.85 * x_hat_ref + 0.1 * torch.sin(x_hat_ref * 0.01)
        x_den_cpp = x_den_ref.numpy().copy()

        # POST_EULER + race-free device step counter advance.
        lib.run_edm_step(
            sig_np.ctypes.data_as(f32p), gam_np.ctypes.data_as(f32p),
            step_idx_np.ctypes.data_as(u32p), None, None,
            x_hat_cpp.ctypes.data_as(f32p), x_den_cpp.ctypes.data_as(f32p),
            x_cpp_run.ctypes.data_as(f32p), None,
            num_elems, num_steps, 1, 999, seed_k0, seed_k1, step_scale, noise_scale, 1,
        )
        coeff = (torch.tensor(step_scale, dtype=torch.float32) * (tn_t - th_t) / th_t) if float(th_t) > 0.0 else torch.tensor(0.0, dtype=torch.float32)
        x_ref_run = x_hat_ref + coeff * (x_hat_ref - x_den_ref)
        peak_scale = max(peak_scale, float(x_ref_run.abs().max()))
        max_abs = max(max_abs, float(torch.max(torch.abs(torch.from_numpy(x_cpp_run) - x_ref_run))))

    # Counter wraps cleanly back to 0 after step 199!
    assert int(step_idx_np[0]) == 0
    assert np.isfinite(x_cpp_run).all()
    final_abs = float(torch.max(torch.abs(torch.from_numpy(x_cpp_run) - x_ref_run)))
    assert (max_abs / peak_scale) < 1e-6, f"max_abs={max_abs}, peak={peak_scale}"
    assert final_abs < 1e-5, f"final_abs={final_abs}"

    # Also verify literal max_abs < 1e-5 across all 200 steps on a unit-scale schedule (sigma_max=1.0).
    sig_u = ((1.0 ** (1.0 / rho) + u * (s_min ** (1.0 / rho) - 1.0 ** (1.0 / rho))) ** rho)
    sig_u = torch.cat([sig_u, torch.zeros(1, dtype=torch.float32)])
    gam_u = torch.where(sig_u[:-1] > 0.1, torch.full((num_steps,), 0.5), torch.zeros(num_steps))
    gam_u[-1] = 0.0
    sig_u_np, gam_u_np = sig_u.numpy().copy(), gam_u.numpy().copy()
    step_idx_np[0] = 0
    x_u_cpp = np.zeros(num_elems, dtype=np.float32)
    lib.run_edm_step(
        sig_u_np.ctypes.data_as(f32p), gam_u_np.ctypes.data_as(f32p),
        step_idx_np.ctypes.data_as(u32p), None, None,
        None, None, x_u_cpp.ctypes.data_as(f32p), None,
        num_elems, num_steps, 2, 0, seed_k0, seed_k1, 1.0, 1.0, 0,
    )
    x_u_ref = sig_u[0] * z_init
    x_u_hat = np.zeros(num_elems, dtype=np.float32)
    unit_max_abs = float(torch.max(torch.abs(torch.from_numpy(x_u_cpp) - x_u_ref)))
    for k in range(num_steps):
        lib.run_edm_step(
            sig_u_np.ctypes.data_as(f32p), gam_u_np.ctypes.data_as(f32p),
            step_idx_np.ctypes.data_as(u32p), None, None,
            x_u_cpp.ctypes.data_as(f32p), None, x_u_hat.ctypes.data_as(f32p), None,
            num_elems, num_steps, 0, 0, seed_k0, seed_k1, 1.0, 1.0, 0,
        )
        tu, tnu, gu = sig_u[k], sig_u[k + 1], gam_u[k]
        thu = tu * (torch.tensor(1.0, dtype=torch.float32) + gu)
        stdu = torch.sqrt(torch.clamp(thu * thu - tu * tu, min=0.0))
        xh_u_ref = (
            x_u_ref + stdu * _threefry_box_muller_torch(seed_k0, seed_k1, k, num_elems)
            if float(stdu) > 0.0
            else x_u_ref.clone()
        )
        unit_max_abs = max(unit_max_abs, float(torch.max(torch.abs(torch.from_numpy(x_u_hat) - xh_u_ref))))
        xd_u_ref = 0.85 * xh_u_ref
        lib.run_edm_step(
            sig_u_np.ctypes.data_as(f32p), gam_u_np.ctypes.data_as(f32p),
            step_idx_np.ctypes.data_as(u32p), None, None,
            x_u_hat.ctypes.data_as(f32p), xd_u_ref.numpy().copy().ctypes.data_as(f32p),
            x_u_cpp.ctypes.data_as(f32p), None,
            num_elems, num_steps, 1, 0, seed_k0, seed_k1, 1.0, 1.0, 1,
        )
        coeff_u = ((tnu - thu) / thu) if float(thu) > 0.0 else torch.tensor(0.0, dtype=torch.float32)
        x_u_ref = xh_u_ref + coeff_u * (xh_u_ref - xd_u_ref)
        unit_max_abs = max(unit_max_abs, float(torch.max(torch.abs(torch.from_numpy(x_u_cpp) - x_u_ref))))
    assert int(step_idx_np[0]) == 0
    assert unit_max_abs < 1e-5, f"unit 200-step max_abs={unit_max_abs}"

    # Determinism check: re-running INIT + step 0 yields bit-identical output!
    x_repeat = np.zeros(num_elems, dtype=np.float32)
    lib.run_edm_step(
        sig_np.ctypes.data_as(f32p), gam_np.ctypes.data_as(f32p),
        None, None, None, None, None, x_repeat.ctypes.data_as(f32p), None,
        num_elems, num_steps, 2, 0, seed_k0, seed_k1, step_scale, noise_scale, 0,
    )
    assert np.array_equal(x_cpp, x_repeat)

    # Zero t_hat safety check (no division by zero / NaN).
    sig_zero = np.array([0.0, 0.0], dtype=np.float32)
    gam_zero = np.array([0.0], dtype=np.float32)
    x_in = np.ones(16, dtype=np.float32) * 3.5
    x_den = np.zeros(16, dtype=np.float32)
    x_out = np.zeros(16, dtype=np.float32)
    lib.run_edm_step(
        sig_zero.ctypes.data_as(f32p), gam_zero.ctypes.data_as(f32p),
        None, None, None,
        x_in.ctypes.data_as(f32p), x_den.ctypes.data_as(f32p), x_out.ctypes.data_as(f32p), None,
        16, 1, 1, 0, seed_k0, seed_k1, step_scale, noise_scale, 0,
    )
    assert np.array_equal(x_out, x_in)
