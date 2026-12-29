# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""W5-BOLTZGEN-OPS CPU verification suite for:
  - csrc/core/kernels/common/boltzgen_ops.cuh
  - csrc/core/kernels/common/boltzgen_ops_tu.cu

Covers:
  1. Static hygiene, capture-safety, zero forbidden calls, arch guards, SMEM <= 48 KiB.
  2. 5-arch (sm_80/86/89/90/120) x 2-compiler (clang++, g++-16) -std=c++20 -Wall -Wextra -Werror
     compilation of BOTH TC2_HAS_CUDA=0 host header AND CUDA-stubbed TC2_HAS_CUDA=1 full TU.
  3. SMEM swizzle bijectivity & bank-conflict-freedom proofs.
  4. Lane-exact cooperative-fiber CPU execution of the VERBATIM production CUDA kernels
     extracted from boltzgen_ops_tu.cu (incl. mma.sync.m16n8k16, ldmatrix.x4/x2, cp.async)
     verified directly against optional BoltzGen Python modules (``AFM_TEST_BOLTZGEN_SRC``) with non-zero
     randomized weights (incl. randomizing zero-init final/gating projections):
       - MiniTriangularUpdate (C_z in {64, 128, 256} TC fast path + (96, 32) fallback,
         odd L in {17, 33, 65}, partial & asymmetric masks, NaN-poisoned masked pairs,
         alias-safe z_out == z_in, batched B=2, optional post_layer_norm)
       - s_to_z broadcast outer sum (fused w_12 and separate w_1/w_2, alias-safe)
       - Full MiniformerLayer & MiniformerNoSeqLayer (s_to_z in {False, True},
         post_layer_norm in {False, True}, multi-block stack)
       - BoltzGen double-gated ConditionedTransitionBlock:
           * Single-kernel SMEM-resident TC C_a=C_cond=128 (H in {256, 512},
             standalone, residual, alias-safe a_out==a_in / a_out==s_cond, post_lnorm)
           * General fused path C_a in {384, 768} + OutTokenFeatUpdate (768, 1024),
             both fused and split weights, post_lnorm in {False, True}
           * Negative ablation guards (SwiGLU chunk swap / s_hat vs raw s / single gate)
       - Optional QK LayerNorm on packed QKVG (D in {24, 32, 48, 64}).
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import textwrap
import types
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
CSRC_ROOT = REPO_ROOT / "csrc"
COMMON_DIR = CSRC_ROOT / "core" / "kernels" / "common"
BG_HDR = COMMON_DIR / "boltzgen_ops.cuh"
BG_TU = COMMON_DIR / "boltzgen_ops_tu.cu"
_BOLTZGEN_SRC_ENV = os.environ.get("AFM_TEST_BOLTZGEN_SRC") or ""
BOLTZGEN_SRC = Path(_BOLTZGEN_SRC_ENV) if _BOLTZGEN_SRC_ENV else None


# ---------------------------------------------------------------------------
# Import optional BoltzGen modules (strictly read-only when provided!)
# ---------------------------------------------------------------------------
def _import_real_boltzgen() -> dict[str, Any]:
    """Import real boltzgen modules from AFM_TEST_BOLTZGEN_SRC.

    Installs minimal pure-Python shims ONLY if optional third-party packages
    (scipy.stats.truncnorm, einops.layers.torch.Rearrange) are absent from the
    CPU test venv.
    """
    if BOLTZGEN_SRC is None or not BOLTZGEN_SRC.is_dir():
        pytest.skip("Optional BoltzGen checkout not available (set AFM_TEST_BOLTZGEN_SRC)")
    if str(BOLTZGEN_SRC) not in sys.path:
        sys.path.insert(0, str(BOLTZGEN_SRC))

    # Minimal shim for scipy.stats.truncnorm (used only in boltzgen.model.layers.initialize)
    try:
        import scipy.stats  # noqa: F401
    except ModuleNotFoundError:
        scipy_mod = types.ModuleType("scipy")
        stats_mod = types.ModuleType("scipy.stats")

        class _TruncNormShim:
            @staticmethod
            def std(a: float, b: float, loc: float = 0.0, scale: float = 1.0) -> float:
                # Exact analytical std of standard normal truncated to [-2, 2]
                return 0.87962566103423978 * scale

            @staticmethod
            def rvs(a: float, b: float, loc: float = 0.0, scale: float = 1.0, size: int = 1):
                rng = np.random.default_rng(12345)
                out = rng.standard_normal(size) * scale + loc
                return np.clip(out, a * scale + loc, b * scale + loc)

        stats_mod.truncnorm = _TruncNormShim()  # type: ignore[attr-defined]
        scipy_mod.stats = stats_mod  # type: ignore[attr-defined]
        sys.modules["scipy"] = scipy_mod
        sys.modules["scipy.stats"] = stats_mod

    # Minimal shim for einops.layers.torch.Rearrange (used only in AttentionPairBias)
    try:
        from einops.layers.torch import Rearrange  # noqa: F401
    except ModuleNotFoundError:
        einops_mod = types.ModuleType("einops")
        layers_mod = types.ModuleType("einops.layers")
        torch_mod = types.ModuleType("einops.layers.torch")

        class _RearrangeShim(nn.Module):
            def __init__(self, pattern: str) -> None:
                super().__init__()
                self.pattern = pattern

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if self.pattern == "b ... h -> b h ...":
                    # Move last dim to dim 1: (B, ..., H) -> (B, H, ...)
                    dims = [0, x.ndim - 1] + list(range(1, x.ndim - 1))
                    return x.permute(*dims).contiguous()
                raise NotImplementedError(f"Unsupported Rearrange pattern: {self.pattern}")

        torch_mod.Rearrange = _RearrangeShim  # type: ignore[attr-defined]
        layers_mod.torch = torch_mod  # type: ignore[attr-defined]
        einops_mod.layers = layers_mod  # type: ignore[attr-defined]
        sys.modules["einops"] = einops_mod
        sys.modules["einops.layers"] = layers_mod
        sys.modules["einops.layers.torch"] = torch_mod

    from boltzgen.model.layers.attention import AttentionPairBias
    from boltzgen.model.layers.miniformer import (
        MiniformerLayer,
        MiniformerModule,
        MiniformerNoSeqLayer,
        MiniformerNoSeqModule,
    )
    from boltzgen.model.layers.transition import Transition
    from boltzgen.model.layers.triangular import MiniTriangularUpdate
    from boltzgen.model.modules.transformers import (
        AdaLN,
        ConditionedTransitionBlock,
        DiffusionTransformerLayer,
    )
    from boltzgen.model.modules.utils import SwiGLU

    return {
        "MiniTriangularUpdate": MiniTriangularUpdate,
        "MiniformerModule": MiniformerModule,
        "MiniformerLayer": MiniformerLayer,
        "MiniformerNoSeqModule": MiniformerNoSeqModule,
        "MiniformerNoSeqLayer": MiniformerNoSeqLayer,
        "AttentionPairBias": AttentionPairBias,
        "Transition": Transition,
        "AdaLN": AdaLN,
        "ConditionedTransitionBlock": ConditionedTransitionBlock,
        "DiffusionTransformerLayer": DiffusionTransformerLayer,
        "SwiGLU": SwiGLU,
    }


def _randomize_module_weights(mod: nn.Module, seed: int = 42, scale: float = 0.25) -> None:
    """Randomize ALL parameters (including zero-init output/gate/norm weights & biases)."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in mod.named_parameters():
            if param.ndim == 1:
                if "norm" in name and name.endswith("weight"):
                    param.copy_(1.0 + 0.15 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
                elif "output_projection" in name and name.endswith("bias"):
                    # Keep non-trivial bias near -0.5 so sigmoid is well-distributed (not saturated!)
                    param.copy_(-0.5 + 0.4 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
                else:
                    param.copy_(0.15 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
            else:
                fan_in = param.shape[-1]
                s = scale / math.sqrt(max(1, fan_in))
                param.copy_(s * torch.randn(param.shape, generator=gen, dtype=torch.float32))


def _bf16_round(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16)


def _bf16_u16(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()


def _u16_to_f32(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr.copy()).view(torch.bfloat16).float()


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _available_compilers() -> list[str]:
    found: list[str] = []
    for cand in (shutil.which("clang++"), "/opt/homebrew/bin/g++-16", shutil.which("g++-16")):
        if cand and Path(cand).exists() and cand not in found:
            found.append(cand)
    assert found, "Expected clang++ and/or g++-16"
    return found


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
enum { cudaSuccess=0, cudaStreamCaptureStatusNone=0, cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToDevice=3 };
inline cudaError_t cudaGetLastError(){ return 0; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus*){ return 0; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t){ return 0; }
inline float __uint_as_float(uint32_t u){ float f=0.0f; __builtin_memcpy(&f,&u,4); return f; }
inline float __logf(float x){ return logf(x); }
inline float __expf(float x){ return expf(x); }
inline float rsqrtf(float x){ return 1.0f / sqrtf(x); }
inline uint64_t __cvta_generic_to_shared(const void* p){ return reinterpret_cast<uintptr_t>(p); }
inline void __syncthreads(){}
inline void __syncwarp(){}
inline float __shfl_xor_sync(uint32_t, float v, int){ return v; }
template <typename... Args> inline void _sink_launch_cfg(Args&&...) {}
""",
        encoding="utf-8",
    )
    (inc / "cuda_bf16.h").write_text(
        """#pragma once
#include <stdint.h>
#include <string.h>
typedef struct { uint16_t x; } __nv_bfloat16;
inline float __bfloat162float(__nv_bfloat16 b) {
  uint32_t u = static_cast<uint32_t>(b.x) << 16;
  float f = 0.0f; memcpy(&f, &u, 4); return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = 0; memcpy(&u, &f, 4);
  return {static_cast<uint16_t>(u >> 16)};
}
""",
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
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t,cublasOperation_t,cublasOperation_t,int,int,int,
    const void*,const void*,cudaDataType_t,int,long long,
    const void*,cudaDataType_t,int,long long,
    const void*,void*,cudaDataType_t,int,long long,int,
    cublasComputeType_t,cublasGemmAlgo_t){ return 0; }
""",
        encoding="utf-8",
    )


def _strip_cuda_launch_and_ptx(src: str) -> str:
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        if (
            src[i] == "a"
            and src.startswith("asm", i)
            and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_"))
        ):
            m = re.match(r"asm(?:\s+volatile)?\s*\(", src[i:])
            if m:
                j = i + m.end()
                depth = 1
                in_str = False
                while j < n and depth > 0:
                    ch = src[j]
                    if in_str:
                        if ch == "\\":
                            j += 2
                            continue
                        if ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                    j += 1
                while j < n and src[j] in " \t\r\n":
                    j += 1
                if j < n and src[j] == ";":
                    j += 1
                asm_body = src[i + m.end() : j]
                stmts: list[str] = []
                for om in re.finditer(r'"([+=][rf])"\s*\(([^)]+)\)', asm_body):
                    op_k, expr = om.group(1), om.group(2).strip()
                    if op_k.startswith("="):
                        stmts.append(f"{expr} = 0;")
                    else:
                        stmts.append(f"(void)({expr});")
                for om in re.finditer(r'"[rlfn]"\s*\(([^)]+)\)', asm_body):
                    stmts.append(f"(void)({om.group(1).strip()});")
                out.append("{ " + " ".join(stmts) + " }")
                i = j
                continue
        out.append(src[i])
        i += 1
    src = "".join(out)
    src = re.sub(
        r"([A-Za-z_][A-Za-z0-9_:<> ,]*?)<<<([^;]*?)>>>\s*\(",
        lambda mm: f"_sink_launch_cfg({mm.group(2)}); {mm.group(1)}(",
        src,
    )
    return src


# ---------------------------------------------------------------------------
# 1. Static hygiene, forbidden tokens, SMEM budget, arch guards
# ---------------------------------------------------------------------------
def test_static_invariants_capture_safety_and_smem_budget():
    for path in (BG_HDR, BG_TU):
        assert path.is_file(), f"Missing {path}"
        raw = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in raw, path.name
        code = _strip_comments(raw)
        for forbidden in (
            r"\bcudaMalloc\s*\(",
            r"\bcudaFree\s*\(",
            r"\bcudaDeviceSynchronize\s*\(",
            r"\bcudaStreamSynchronize\s*\(",
            r"\bgetenv\s*\(",
            r"\batomicAdd\s*\(",
            r"\bred\.global\b",
            r"\bprintf\s*\(",
            r"\bmalloc\s*\(",
            r"\bfree\s*\(",
            r"\bnew\s+",
            r"\bunion\s*\{",
        ):
            assert re.search(forbidden, code) is None, f"Forbidden token {forbidden} in {path.name}"

    tu_src = BG_TU.read_text(encoding="utf-8")
    hdr_src = BG_HDR.read_text(encoding="utf-8")

    # Multi-arch PTX guard & Tensor-Core primitives.
    assert "(__CUDA_ARCH__ >= 800)" in tu_src
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in tu_src
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in tu_src
    assert "ldmatrix.sync.aligned.m8n8.x2.shared.b16" in tu_src
    assert "cp.async.cg.shared.global" in tu_src
    assert "PfScopedCublas" in tu_src

    # Every __global__ kernel MUST have __launch_bounds__.
    globals_found = re.findall(r"__global__\s+void\s+[^\n]+", tu_src)
    assert len(globals_found) >= 10
    for sig in globals_found:
        assert "__launch_bounds__" in sig, f"Missing __launch_bounds__ on: {sig}"

    # Static SMEM assertions <= 49,152 B (48 KiB).
    assert "kBgMaxSmemBytes = 49152u" in hdr_src
    assert "sizeof(BgCondTransC128Smem) == 29184u" in tu_src
    assert tu_src.count("<= kBgMaxSmemBytes") >= 9

    # Expected public launchers in boltzgen_ops.cuh.
    for sym in (
        "pf_boltzgen_mini_trimul_fwd_launch",
        "pf_boltzgen_s_to_z_add_launch",
        "pf_boltzgen_qk_norm_packed_qkvg_launch",
        "pf_boltzgen_miniformer_layer_fwd_launch",
        "pf_boltzgen_miniformer_stack_fwd_launch",
        "pf_boltzgen_cond_trans_fwd_launch",
    ):
        assert re.search(rf"\bint32_t\s+{re.escape(sym)}\s*\(", hdr_src), f"Missing {sym} in header"
        assert re.search(rf"\bint32_t\s+{re.escape(sym)}\s*\(", tu_src), f"Missing {sym} in TU"


# ---------------------------------------------------------------------------
# 2. 5-arch (sm_80/86/89/90/120) x 2-compiler (clang++, g++-16) -std=c++20 -Werror
# ---------------------------------------------------------------------------
def test_5arch_2compiler_cpp20_werror_host_and_cuda_stub(tmp_path: Path):
    compilers = _available_compilers()
    assert any("clang++" in c for c in compilers), f"Expected clang++ in {compilers}"
    assert any("g++-16" in c for c in compilers), f"Expected g++-16 in {compilers}"

    inc = tmp_path / "cuda_stub"
    _write_cuda_stubs(inc)
    abi_dir = CSRC_ROOT / "core" / "abi"

    # A) Pure host compilation (TC2_HAS_CUDA=0): verify header + all constexpr scratch sizers.
    host_drv = tmp_path / "host_check.cpp"
    host_drv.write_text(
        textwrap.dedent(
            """
            #include "boltzgen_ops.cuh"
            using namespace ariax_formers::pf;
            static_assert(pf_boltzgen_mini_trimul_scratch_bytes(250, 128, 64) > 0);
            static_assert((pf_boltzgen_mini_trimul_scratch_bytes(17, 128, 64) & 255ULL) == 0ULL);
            static_assert(pf_boltzgen_s_to_z_scratch_bytes(1, 33, 128) > 0);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(2528, 128, 128, 256) == 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(400, 768, 768, 1536) > 0ULL);
            static_assert(pf_boltzgen_cond_trans_scratch_bytes(400, 768, 1024, 1536) > 0ULL);
            static_assert(pf_boltzgen_miniformer_layer_scratch_bytes(1, 250, 128, 64, 384, 16, 24, 512, 1536, 1, 1) > 0ULL);
            int main() {
              PfBoltzGenMiniTriMulParams mp{};
              PfBoltzGenSToZParams sp{};
              PfBoltzGenMiniformerLayerParams lp{};
              PfBoltzGenCondTransParams cp{};
              PfBoltzGenQkNormParams qp{};
              return static_cast<int>(mp.C_z == 128 && sp.add_residual == 1 &&
                                      lp.has_single == 1 && cp.eps_a > 0.f && qp.eps > 0.f) ? 0 : 1;
            }
            """
        ),
        encoding="utf-8",
    )
    for cxx in compilers:
        for aid in (80, 86, 89, 90, 120):
            out_bin = tmp_path / f"host_{Path(cxx).name}_{aid}"
            proc = subprocess.run(
                [
                    cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    f"-DTC2_ARCH_ID={aid}",
                    f"-I{abi_dir}", f"-I{COMMON_DIR}",
                    str(host_drv), "-o", str(out_bin),
                ],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"Host C++20 failed ({Path(cxx).name} sm_{aid}):\n{proc.stderr}"
        subprocess.run([str(tmp_path / f"host_{Path(cxx).name}_120")], check=True)

    # B) Full CUDA-stubbed TU compilation across ALL 5 arches x BOTH compilers under -std=c++20 -Werror.
    staged_tu = tmp_path / "boltzgen_ops_tu_stub.cpp"
    staged_src = _strip_cuda_launch_and_ptx(BG_TU.read_text(encoding="utf-8"))
    staged_tu.write_text(staged_src, encoding="utf-8")

    for cxx in compilers:
        for aid in (80, 86, 89, 90, 120):
            proc = subprocess.run(
                [
                    cxx, "-std=c++20", "-O1", "-fsyntax-only",
                    "-Wall", "-Wextra", "-Werror",
                    "-Wno-unknown-pragmas",
                    "-Wno-unused-but-set-variable",
                    "-DTC2_HAS_CUDA=1", "-D__CUDACC__=1",
                    f"-DTC2_ARCH_ID={aid}",
                    f"-D__CUDA_ARCH__={aid * 10}",
                    f"-I{inc}", f"-I{abi_dir}", f"-I{COMMON_DIR}",
                    str(staged_tu),
                ],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, (
                f"CUDA-stub C++20 failed ({Path(cxx).name} sm_{aid}):\n{proc.stderr}"
            )


# ---------------------------------------------------------------------------
# 3. SMEM swizzle bijectivity & bank-conflict-freedom
# ---------------------------------------------------------------------------
def test_smem_swizzles_bijective_and_bank_conflict_free():
    # WIDTH=32 (4 chunks of 16B = 64B row): c16 ^ ((r >> 1) & 3)
    for r in range(64):
        assert sorted([(c ^ ((r >> 1) & 3)) for c in range(4)]) == [0, 1, 2, 3]
    for c16 in range(4):
        banks = []
        for r in range(8):
            byte_off = r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4)
            b0 = (byte_off // 4) % 32
            banks.extend([(b0 + k) % 32 for k in range(4)])
        assert len(set(banks)) == 32

    # WIDTH in {64, 128, 256}: c16 ^ (r & 7)
    for width in (64, 128, 256):
        n_chunks = width // 8
        for r in range(64):
            assert sorted([(c ^ (r & 7)) for c in range(n_chunks)]) == list(range(n_chunks))
        for c16 in range(n_chunks):
            banks = []
            for r in range(8):
                byte_off = r * n_chunks * 16 + ((c16 ^ (r & 7)) << 4)
                b0 = (byte_off // 4) % 32
                banks.extend([(b0 + k) % 32 for k in range(4)])
            assert len(set(banks)) == 32

    # Transpose padding strides: 34 BF16 (68B=17 banks) and 66 BF16 (132B=33 banks) -> 0 bank conflicts.
    for stride_bf16 in (34, 66):
        banks_32 = [((r * stride_bf16 * 2) // 4) % 32 for r in range(32)]
        assert len(set(banks_32)) == 32


# ---------------------------------------------------------------------------
# 4. Verbatim Production CUDA Kernel Cooperative-Fiber CPU Simulator
# ---------------------------------------------------------------------------
def _extract_block(src: str, anchor: str) -> str:
    idx = src.find(anchor)
    assert idx != -1, f"Could not find anchor {anchor!r} in {BG_TU}"
    line_start = src.rfind("\n", 0, idx) + 1
    prev_end = line_start - 1
    if prev_end > 0:
        prev_start = src.rfind("\n", 0, prev_end) + 1
        if src[prev_start:prev_end].lstrip().startswith("template <"):
            line_start = prev_start
    brace = src.index("{", idx)
    depth = 0
    i = brace
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                if end < len(src) and src[end] == ";":
                    end += 1
                return src[line_start:end]
        i += 1
    raise AssertionError(f"Unclosed block for anchor {anchor!r}")


@pytest.fixture(scope="module")
def bg_sim_lib(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    """Compile the VERBATIM production CUDA kernels from boltzgen_ops_tu.cu into a
    lane-exact Apple arm64 / POSIX cooperative-fiber CPU shared library!
    """
    tmp_path = tmp_path_factory.mktemp("w5_bg_sim")
    cxx = shutil.which("clang++") or _available_compilers()[0]
    tu_src = BG_TU.read_text(encoding="utf-8")

    extracted = "\n\n".join(
        [
            _extract_block(tu_src, "int bg_swz(int r, int c16)"),
            _extract_block(tu_src, "struct alignas(16) BgMiniTmInSmem"),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128, 2) bg_mini_trimul_fused_in_tc_kernel("),
            _extract_block(tu_src, "struct alignas(16) BgMiniTmOutSmem"),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128, 2) bg_mini_trimul_fused_out_tc_kernel("),
            _extract_block(tu_src, "struct alignas(16) BgTile32x64Smem"),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_mini_trimul_gate_transpose_tiled_kernel("),
            _extract_block(tu_src, "struct alignas(16) BgTile64x32Smem"),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_transpose_cll_to_llc_chunk_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_out_gate_res_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_s_to_z_outer_add_vec_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_s_to_z_outer_add_scalar_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) bg_qk_norm_packed_qkvg_kernel("),
            _extract_block(tu_src, "struct alignas(16) BgCondTransC128Smem"),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128, 2) bg_cond_trans_tc_c128_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) bg_adaln_dual_norm_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_adaln_modulate_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_double_gate_act_vec_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_double_gate_act_scalar_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(256) bg_gated_res_no_post_ln_kernel("),
            _extract_block(tu_src, "__global__ void __launch_bounds__(128) bg_gated_res_post_ln_kernel("),
        ]
    )

    sim_cpp = tmp_path / "bg_ptx_sim.cpp"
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

            using std::expf;
            using std::fmaf;
            using std::fmaxf;
            using std::isfinite;
            using std::sqrtf;
            static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }

            #define __global__
            #define __device__
            #define __forceinline__ inline
            #define __restrict__
            #define __shared__ static
            #define __launch_bounds__(...)

            enum AfmPfNormKind { AFM_PF_NORM_LN = 0, AFM_PF_NORM_RMS = 1, AFM_PF_NORM_IDENTITY = 2 };
            static constexpr uint32_t kBgMaxSmemBytes = 49152u;

            struct uint3 { unsigned x, y, z; };
            struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
            struct uint4 { unsigned x, y, z, w; };
            static inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }

            struct __nv_bfloat16 { uint16_t raw; };
            using bf = __nv_bfloat16;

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
            static inline float bg_silu_exact_f32(float x) { return x / (1.0f + expf(-x)); }
            static inline float bg_sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
            static inline float bg_bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
            static inline float bg_bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
            static inline uint32_t bg_pack_bf16x2(float lo, float hi) {
              return static_cast<uint32_t>(__float2bfloat16_rn(lo).raw) |
                     (static_cast<uint32_t>(__float2bfloat16_rn(hi).raw) << 16);
            }

            // Cooperative single-OS-thread fiber runtime (0 mutexes, 0 syscalls on Apple arm64).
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
            extern "C" void w5_fiber_swap(void** from_sp, void* to_sp);
            __asm__(
                ".text\n"
                ".p2align 2\n"
                ".globl _w5_fiber_swap\n"
                "_w5_fiber_swap:\n"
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
            static inline void fiber_yield() { w5_fiber_swap(&g_fsp[g_cur_tid], g_sched_sp); }
            #else
            static ucontext_t g_sched_ctx;
            static ucontext_t g_fctx[kMaxThreads];
            static inline void fiber_yield() { swapcontext(&g_fctx[g_cur_tid], &g_sched_ctx); }
            #endif

            static inline void __syncthreads() {
              g_at_bar[g_cur_tid] = true;
              fiber_yield();
            }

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
              w.collective([&]() {
                for (int i = 0; i < 32; ++i) w.shfl_out[i] = w.shfl_f[i ^ mask];
              });
              return w.shfl_out[l];
            }
            static inline float bg_warp_sum(float v) {
              for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
              return v;
            }

            static char g_smem_anchor[16];
            static inline uint32_t bg_smem_u32(const void* p) {
              intptr_t diff = reinterpret_cast<const char*>(p) - g_smem_anchor;
              assert(diff > -0x40000000LL && diff < 0x40000000LL);
              return static_cast<uint32_t>(static_cast<int32_t>(diff));
            }
            static inline void* bg_smem_ptr(uint32_t u) {
              return const_cast<char*>(g_smem_anchor + static_cast<intptr_t>(static_cast<int32_t>(u)));
            }

            struct CpOp { uint32_t dst; const void* src; };
            static std::vector<CpOp> g_cp_pending[kMaxThreads];
            static std::vector<std::vector<CpOp>> g_cp_groups[kMaxThreads];
            static inline void bg_cp16_nb(uint32_t dst, const void* src) {
              assert((reinterpret_cast<uintptr_t>(src) & 15ULL) == 0ULL);
              assert((reinterpret_cast<uintptr_t>(bg_smem_ptr(dst)) & 15ULL) == 0ULL);
              g_cp_pending[g_cur_tid].push_back({dst, src});
            }
            static inline void bg_cp_commit() {
              g_cp_groups[g_cur_tid].push_back(std::move(g_cp_pending[g_cur_tid]));
              g_cp_pending[g_cur_tid].clear();
            }
            template <int N> static inline void bg_cp_wait() {
              auto& grps = g_cp_groups[g_cur_tid];
              while (static_cast<int>(grps.size()) > N) {
                for (const CpOp& op : grps.front()) std::memcpy(bg_smem_ptr(op.dst), op.src, 16);
                grps.erase(grps.begin());
              }
            }

            // Lane-exact ldmatrix.sync.aligned.m8n8.x4.shared.b16
            static inline void bg_ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int row = l >> 2;
                  int col_b = (l & 3) * 4;
                  for (int m = 0; m < 4; ++m) {
                    const uint8_t* p = static_cast<const uint8_t*>(bg_smem_ptr(w.ldsm_addr[m * 8 + row])) + col_b;
                    std::memcpy(&w.ldsm_out[l][m], p, 4);
                  }
                }
              });
              for (int m = 0; m < 4; ++m) r[m] = w.ldsm_out[t][m];
            }

            // Lane-exact ldmatrix.sync.aligned.m8n8.x2.shared.b16
            static inline void bg_ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              w.ldsm_addr[t] = addr;
              w.collective([&]() {
                for (int l = 0; l < 32; ++l) {
                  int row = l >> 2;
                  int col_b = (l & 3) * 4;
                  for (int m = 0; m < 2; ++m) {
                    const uint8_t* p = static_cast<const uint8_t*>(bg_smem_ptr(w.ldsm_addr[m * 8 + row])) + col_b;
                    std::memcpy(&w.ldsm_out[l][m], p, 4);
                  }
                }
              });
              r[0] = w.ldsm_out[t][0];
              r[1] = w.ldsm_out[t][1];
            }

            // Lane-exact mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
            static inline void bg_mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
              WarpState& w = g_warps[cur_wid()];
              int t = cur_lane();
              for (int i = 0; i < 4; ++i) { w.mma_a[t][i] = a[i]; w.mma_d_out[t][i] = d[i]; }
              w.mma_b0[t] = b0;
              w.mma_b1[t] = b1;
              w.collective([&]() {
                float A[16][16];
                float B[16][8];
                for (int l = 0; l < 32; ++l) {
                  int r = l >> 2;
                  int c = (l & 3) * 2;
                  A[r][c]         = bg_bf16_lo(w.mma_a[l][0]);
                  A[r][c + 1]     = bg_bf16_hi(w.mma_a[l][0]);
                  A[r + 8][c]     = bg_bf16_lo(w.mma_a[l][1]);
                  A[r + 8][c + 1] = bg_bf16_hi(w.mma_a[l][1]);
                  A[r][c + 8]     = bg_bf16_lo(w.mma_a[l][2]);
                  A[r][c + 9]     = bg_bf16_hi(w.mma_a[l][2]);
                  A[r + 8][c + 8] = bg_bf16_lo(w.mma_a[l][3]);
                  A[r + 8][c + 9] = bg_bf16_hi(w.mma_a[l][3]);
                  int n = r;
                  B[c][n]         = bg_bf16_lo(w.mma_b0[l]);
                  B[c + 1][n]     = bg_bf16_hi(w.mma_b0[l]);
                  B[c + 8][n]     = bg_bf16_lo(w.mma_b1[l]);
                  B[c + 9][n]     = bg_bf16_hi(w.mma_b1[l]);
                }
                for (int l = 0; l < 32; ++l) {
                  int gid = l >> 2;
                  int tid4 = l & 3;
                  int rows[2] = {gid, gid + 8};
                  int cols[2] = {2 * tid4, 2 * tid4 + 1};
                  for (int ri = 0; ri < 2; ++ri) {
                    for (int ci = 0; ci < 2; ++ci) {
                      float acc = w.mma_d_out[l][ri * 2 + ci];
                      for (int k = 0; k < 16; ++k) acc = std::fma(A[rows[ri]][k], B[k][cols[ci]], acc);
                      w.mma_d_out[l][ri * 2 + ci] = acc;
                    }
                  }
                }
              });
              for (int i = 0; i < 4; ++i) d[i] = w.mma_d_out[t][i];
            }

            // === VERBATIM EXTRACTED PRODUCTION KERNELS FROM boltzgen_ops_tu.cu ===
            """
            + "\n"
            + extracted
            + "\n"
            + textwrap.dedent(
                r"""
            static void fiber_entry() {
              const int t = g_cur_tid;
              g_cp_pending[t].clear();
              g_cp_groups[t].clear();
              (*g_active_fn)();
              assert(g_cp_pending[t].empty() && g_cp_groups[t].empty());
              g_done[t] = true;
            #if defined(__aarch64__) && defined(__APPLE__)
              w5_fiber_swap(&g_fsp[t], g_sched_sp);
            #endif
            }

            static void launch_cta_grid(dim3 grid, dim3 block, const std::function<void()>& fn) {
              gridDim = grid;
              blockDim = block;
              int n_thr = static_cast<int>(block.x * block.y * block.z);
              int n_warps = (n_thr + 31) / 32;
              assert(n_thr <= kMaxThreads && n_warps <= 8);
              g_active_fn = &fn;
              for (unsigned bz = 0; bz < grid.z; ++bz) {
                for (unsigned by = 0; by < grid.y; ++by) {
                  for (unsigned bx = 0; bx < grid.x; ++bx) {
                    blockIdx = {bx, by, bz};
                    for (int wi = 0; wi < n_warps; ++wi) g_warps[wi].reset();
                    int tid = 0;
                    for (unsigned tz = 0; tz < block.z; ++tz) {
                      for (unsigned ty = 0; ty < block.y; ++ty) {
                        for (unsigned tx = 0; tx < block.x; ++tx, ++tid) {
                          g_tidx[tid] = {tx, ty, tz};
                          g_done[tid] = false;
                          g_at_bar[tid] = false;
                          g_at_warp[tid] = false;
            #if defined(__aarch64__) && defined(__APPLE__)
                          uintptr_t top = (reinterpret_cast<uintptr_t>(g_stacks[tid] + sizeof(g_stacks[tid]))) & ~15ULL;
                          top -= 176ULL;
                          std::memset(reinterpret_cast<void*>(top), 0, 176ULL);
                          reinterpret_cast<void**>(top)[11] = reinterpret_cast<void*>(&fiber_entry);
                          g_fsp[tid] = reinterpret_cast<void*>(top);
            #else
                          getcontext(&g_fctx[tid]);
                          g_fctx[tid].uc_stack.ss_sp = g_stacks[tid];
                          g_fctx[tid].uc_stack.ss_size = sizeof(g_stacks[tid]);
                          g_fctx[tid].uc_link = &g_sched_ctx;
                          makecontext(&g_fctx[tid], fiber_entry, 0);
            #endif
                        }
                      }
                    }
                    for (;;) {
                      bool all_done = true;
                      bool any_ran = false;
                      int n_bar = 0;
                      for (int t = 0; t < n_thr; ++t) {
                        if (!g_done[t]) all_done = false;
                        if (g_at_bar[t]) ++n_bar;
                      }
                      if (all_done) break;
                      if (n_bar == n_thr) {
                        for (int t = 0; t < n_thr; ++t) g_at_bar[t] = false;
                      }
                      for (int t = 0; t < n_thr; ++t) {
                        if (!g_done[t] && !g_at_bar[t] && !g_at_warp[t]) {
                          g_cur_tid = t;
                          any_ran = true;
            #if defined(__aarch64__) && defined(__APPLE__)
                          w5_fiber_swap(&g_sched_sp, g_fsp[t]);
            #else
                          swapcontext(&g_sched_ctx, &g_fctx[t]);
            #endif
                        }
                      }
                      assert(any_ran && "Barrier/warp deadlock detected in simulated CTA!");
                    }
                  }
                }
              }
            }

            // CPU GEMM helpers matching cuBLAS exact BF16->FP32->BF16 semantics.
            static void cpu_gemm_nt(int M, int N, int K, const bf* A, const bf* B, bf* C) {
              for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                  float acc = 0.0f;
                  const bf* ar = A + static_cast<size_t>(m) * K;
                  const bf* br = B + static_cast<size_t>(n) * K;
                  for (int k = 0; k < K; ++k) acc = std::fma(__bfloat162float(ar[k]), __bfloat162float(br[k]), acc);
                  C[static_cast<size_t>(m) * N + n] = __float2bfloat16_rn(acc);
                }
              }
            }

            static void cpu_norm_rows(
                const bf* x_in, bf* x_out, uint64_t num_rows, uint32_t C,
                const float* gamma, const float* beta, float eps) {
              for (uint64_t r = 0; r < num_rows; ++r) {
                const bf* xr = x_in + r * C;
                bf* yr = x_out + r * C;
                float sum = 0.0f, sum_sq = 0.0f;
                for (uint32_t c = 0; c < C; ++c) {
                  float v = __bfloat162float(xr[c]);
                  sum += v;
                  sum_sq = std::fma(v, v, sum_sq);
                }
                float mean = sum / static_cast<float>(C);
                float rstd = 1.0f / std::sqrt(std::max(sum_sq / static_cast<float>(C) - mean * mean, 0.0f) + eps);
                for (uint32_t c = 0; c < C; ++c) {
                  float y = (__bfloat162float(xr[c]) - mean) * rstd;
                  if (gamma) y *= gamma[c];
                  if (beta) y += beta[c];
                  yr[c] = __float2bfloat16_rn(y);
                }
              }
            }

            // ================================================================
            // Exported C entrypoints invoking the VERBATIM production kernels
            // ================================================================
            extern "C" {

            void sim_mini_trimul_fwd(
                uint32_t B, uint32_t L, uint32_t C_z, uint32_t C_mid,
                uint8_t add_residual, uint8_t has_post_ln, uint8_t batched_masks, uint8_t force_fallback,
                float eps_in, float eps_out, float eps_post,
                const bf* z_in, bf* z_out,
                const uint8_t* seq_mask, const uint8_t* pair_mask_2d,
                const float* ln_in_s, const float* ln_in_b,
                const bf* w_p_in, const bf* w_g_in,
                const float* ln_out_s, const float* ln_out_b,
                const bf* w_p_out, const bf* w_g_out,
                const float* ln_post_s, const float* ln_post_b) {
              const uint32_t cm = (C_mid > 0u) ? C_mid : (C_z >> 1);
              const uint32_t cb = cm >> 1;
              const uint64_t L2 = static_cast<uint64_t>(L) * L;
              std::vector<bf> ab_cll(2ULL * cm * L2);
              std::vector<bf> t_cll(static_cast<uint64_t>(cm) * L2);

              const bool use_tc = !force_fallback &&
                  (C_z == 64u || C_z == 128u || C_z == 256u) && (cm == (C_z >> 1));

              for (uint32_t b = 0; b < B; ++b) {
                const bf* zi = z_in + static_cast<uint64_t>(b) * L2 * C_z;
                bf* zo = z_out + static_cast<uint64_t>(b) * L2 * C_z;
                const uint8_t* sm_b = (seq_mask && batched_masks) ? (seq_mask + b * L) : seq_mask;
                const uint8_t* pm_b = (pair_mask_2d && batched_masks) ? (pair_mask_2d + b * L2) : pair_mask_2d;

                // Stage 1: Input projection + gate + mask + transpose -> ab_cll
                if (use_tc) {
                  if (C_z == 64u) {
                    launch_cta_grid(dim3((L2 + 63) / 64, 1, 1), dim3(128, 1, 1), [&]() {
                      bg_mini_trimul_fused_in_tc_kernel<64, 64, 4, 1>(
                          zi, w_p_in, w_g_in, nullptr, nullptr, ln_in_s, ln_in_b,
                          sm_b, pm_b, ab_cll.data(), L, AFM_PF_NORM_LN, 1, 1, eps_in);
                    });
                  } else if (C_z == 128u) {
                    launch_cta_grid(dim3((L2 + 63) / 64, 1, 1), dim3(128, 1, 1), [&]() {
                      bg_mini_trimul_fused_in_tc_kernel<128, 64, 4, 1>(
                          zi, w_p_in, w_g_in, nullptr, nullptr, ln_in_s, ln_in_b,
                          sm_b, pm_b, ab_cll.data(), L, AFM_PF_NORM_LN, 1, 1, eps_in);
                    });
                  } else {
                    launch_cta_grid(dim3((L2 + 31) / 32, 1, 1), dim3(128, 1, 1), [&]() {
                      bg_mini_trimul_fused_in_tc_kernel<256, 32, 2, 2>(
                          zi, w_p_in, w_g_in, nullptr, nullptr, ln_in_s, ln_in_b,
                          sm_b, pm_b, ab_cll.data(), L, AFM_PF_NORM_LN, 1, 1, eps_in);
                    });
                  }
                } else {
                  std::vector<bf> x_n(L2 * C_z), p_buf(L2 * 2u * cm), g_buf(L2 * 2u * cm);
                  cpu_norm_rows(zi, x_n.data(), L2, C_z, ln_in_s, ln_in_b, eps_in);
                  cpu_gemm_nt(static_cast<int>(L2), static_cast<int>(2u * cm), static_cast<int>(C_z), x_n.data(), w_p_in, p_buf.data());
                  cpu_gemm_nt(static_cast<int>(L2), static_cast<int>(2u * cm), static_cast<int>(C_z), x_n.data(), w_g_in, g_buf.data());
                  launch_cta_grid(
                      dim3(static_cast<unsigned>((L2 + 63) / 64), static_cast<unsigned>((2u * cm + 31) / 32), 1),
                      dim3(32, 8, 1), [&]() {
                        bg_mini_trimul_gate_transpose_tiled_kernel(
                            p_buf.data(), g_buf.data(), nullptr, nullptr, sm_b, pm_b,
                            ab_cll.data(), 0, L, L, 2u * cm);
                      });
                }

                // Stage 2: Bidirectional FP32-accumulated contractions (matching cuBLAS StridedBatchedEx).
                const uint64_t q = static_cast<uint64_t>(cb) * L2;
                const bf* a1 = ab_cll.data();
                const bf* b1 = ab_cll.data() + q;
                const bf* a2 = ab_cll.data() + 2 * q;
                const bf* b2 = ab_cll.data() + 3 * q;
                bf* x1 = t_cll.data();
                bf* x2 = t_cll.data() + q;

                for (uint32_t d = 0; d < cb; ++d) {
                  const bf* a1d = a1 + d * L2;
                  const bf* b1d = b1 + d * L2;
                  const bf* a2d = a2 + d * L2;
                  const bf* b2d = b2 + d * L2;
                  bf* x1d = x1 + d * L2;
                  bf* x2d = x2 + d * L2;
                  for (uint32_t i = 0; i < L; ++i) {
                    for (uint32_t j = 0; j < L; ++j) {
                      float s1 = 0.0f, s2 = 0.0f;
                      for (uint32_t k = 0; k < L; ++k) {
                        s1 = std::fma(__bfloat162float(a1d[i * L + k]), __bfloat162float(b1d[j * L + k]), s1);
                        s2 = std::fma(__bfloat162float(a2d[k * L + i]), __bfloat162float(b2d[k * L + j]), s2);
                      }
                      x1d[i * L + j] = __float2bfloat16_rn(s1);
                      x2d[i * L + j] = __float2bfloat16_rn(s2);
                    }
                  }
                }

                // Stage 3: Output transpose + LN_out + p_out * sigmoid(g_out) + residual.
                if (use_tc) {
                  if (C_z == 64u) {
                    launch_cta_grid(dim3((L2 + 63) / 64, 1, 1), dim3(128, 1, 1), [&]() {
                      bg_mini_trimul_fused_out_tc_kernel<64, 32, 64, 4, 1>(
                          t_cll.data(), zi, zo, w_p_out, w_g_out, nullptr, nullptr,
                          ln_out_s, ln_out_b, L2, AFM_PF_NORM_LN, 1, 1, add_residual, eps_out);
                    });
                  } else if (C_z == 128u) {
                    launch_cta_grid(dim3((L2 + 63) / 64, 1, 1), dim3(128, 1, 1), [&]() {
                      bg_mini_trimul_fused_out_tc_kernel<128, 64, 64, 4, 1>(
                          t_cll.data(), zi, zo, w_p_out, w_g_out, nullptr, nullptr,
                          ln_out_s, ln_out_b, L2, AFM_PF_NORM_LN, 1, 1, add_residual, eps_out);
                    });
                  } else {
                    launch_cta_grid(dim3((L2 + 31) / 32, 1, 1), dim3(128, 1, 1), [&]() {
                      bg_mini_trimul_fused_out_tc_kernel<256, 128, 32, 2, 2>(
                          t_cll.data(), zi, zo, w_p_out, w_g_out, nullptr, nullptr,
                          ln_out_s, ln_out_b, L2, AFM_PF_NORM_LN, 1, 1, add_residual, eps_out);
                    });
                  }
                } else {
                  std::vector<bf> y_n(L2 * cm), p_buf(L2 * C_z), g_buf(L2 * C_z);
                  launch_cta_grid(
                      dim3(static_cast<unsigned>((L2 + 63) / 64), static_cast<unsigned>((cm + 31) / 32), 1),
                      dim3(32, 8, 1), [&]() {
                        bg_transpose_cll_to_llc_chunk_kernel(t_cll.data(), y_n.data(), 0, L2, L2, cm);
                      });
                  cpu_norm_rows(y_n.data(), y_n.data(), L2, cm, ln_out_s, ln_out_b, eps_out);
                  cpu_gemm_nt(static_cast<int>(L2), static_cast<int>(C_z), static_cast<int>(cm), y_n.data(), w_p_out, p_buf.data());
                  cpu_gemm_nt(static_cast<int>(L2), static_cast<int>(C_z), static_cast<int>(cm), y_n.data(), w_g_out, g_buf.data());
                  launch_cta_grid(dim3((L2 * C_z + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                    bg_out_gate_res_kernel(zi, p_buf.data(), g_buf.data(), nullptr, nullptr, zo, L2, C_z, add_residual);
                  });
                }

                if (has_post_ln) {
                  cpu_norm_rows(zo, zo, L2, C_z, ln_post_s, ln_post_b, eps_post);
                }
              }
            }

            void sim_s_to_z_add(
                uint32_t B, uint32_t L, uint32_t C_s, uint32_t C_z,
                uint8_t add_residual, uint8_t fused_w,
                const bf* s_in, const bf* z_in, bf* z_out,
                const bf* w1, const bf* w2) {
              const uint64_t BL = static_cast<uint64_t>(B) * L;
              std::vector<bf> a_buf(BL * (fused_w ? 2u * C_z : C_z));
              std::vector<bf> b_buf(fused_w ? 0 : BL * C_z);
              if (fused_w) {
                cpu_gemm_nt(static_cast<int>(BL), static_cast<int>(2u * C_z), static_cast<int>(C_s), s_in, w1, a_buf.data());
              } else {
                cpu_gemm_nt(static_cast<int>(BL), static_cast<int>(C_z), static_cast<int>(C_s), s_in, w1, a_buf.data());
                cpu_gemm_nt(static_cast<int>(BL), static_cast<int>(C_z), static_cast<int>(C_s), s_in, w2, b_buf.data());
              }
              const uint64_t total = static_cast<uint64_t>(B) * L * L * C_z;
              const bf* bp = fused_w ? a_buf.data() : b_buf.data();
              if ((C_z & 7u) == 0u) {
                launch_cta_grid(dim3(((total >> 3) + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                  bg_s_to_z_outer_add_vec_kernel(z_in, a_buf.data(), bp, nullptr, nullptr, z_out, B, L, C_z, add_residual, fused_w);
                });
              } else {
                launch_cta_grid(dim3((total + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                  bg_s_to_z_outer_add_scalar_kernel(z_in, a_buf.data(), bp, nullptr, nullptr, z_out, B, L, C_z, add_residual, fused_w);
                });
              }
            }

            void sim_qk_norm_packed_qkvg(
                uint64_t num_tokens, uint32_t H, uint32_t D, float eps,
                bf* qkvg, const float* qs, const float* qb, const float* ks, const float* kb) {
              const uint64_t items = 2ULL * num_tokens * H;
              launch_cta_grid(dim3((items + 3) / 4, 1, 1), dim3(128, 1, 1), [&]() {
                bg_qk_norm_packed_qkvg_kernel(qkvg, qs, qb, ks, kb, num_tokens, H, D, eps);
              });
            }

            void sim_cond_trans_fwd(
                uint64_t T, uint32_t C_a, uint32_t C_cond, uint32_t H,
                uint8_t has_post_ln, uint8_t force_general, uint8_t fused_weights,
                float eps_a, float eps_s, float eps_post,
                const bf* a_in, const bf* s_cond, const bf* res_in, bf* a_out,
                const float* adaln_s_ln_s,
                const bf* w_scale, const float* b_scale, const bf* w_bias,
                const bf* w_swish, const bf* w_ab, const bf* w_ba,
                const bf* w_og, const float* b_og,
                const float* post_ln_s, const float* post_ln_b) {
              const uint32_t cc = (C_cond > 0u) ? C_cond : C_a;
              if (!force_general && C_a == 128u && cc == 128u && ((H & 31u) == 0u)) {
                const bf* w_u = w_swish;
                const bf* w_g = w_swish + static_cast<size_t>(H) * 128u;
                launch_cta_grid(dim3((T + 31) / 32, 1, 1), dim3(128, 1, 1), [&]() {
                  bg_cond_trans_tc_c128_kernel(
                      a_in, s_cond, res_in, a_out, adaln_s_ln_s,
                      w_scale, b_scale, w_bias, w_u, w_g, w_ab, w_ba, w_og, b_og,
                      post_ln_s, post_ln_b, T, H, has_post_ln, eps_a, eps_s, eps_post);
                });
                return;
              }

              // General path executing VERBATIM dual-norm, adaln-mod, double-gate, gated-res+post_ln kernels!
              std::vector<bf> a_hat(T * C_a), s_hat(T * cc), sb_buf(T * 2u * C_a),
                              ugv_buf(T * 3u * H), b_act(T * H);
              launch_cta_grid(dim3((2ULL * T + 3) / 4, 1, 1), dim3(128, 1, 1), [&]() {
                bg_adaln_dual_norm_kernel(a_in, s_cond, a_hat.data(), s_hat.data(), adaln_s_ln_s,
                                          T, C_a, cc, eps_a, eps_s);
              });
              if (fused_weights) {
                std::vector<bf> w_sb(2ULL * C_a * cc);
                std::memcpy(w_sb.data(), w_scale, static_cast<size_t>(C_a) * cc * 2);
                std::memcpy(w_sb.data() + static_cast<size_t>(C_a) * cc, w_bias, static_cast<size_t>(C_a) * cc * 2);
                cpu_gemm_nt(static_cast<int>(T), static_cast<int>(2u * C_a), static_cast<int>(cc),
                            s_hat.data(), w_sb.data(), sb_buf.data());
                launch_cta_grid(dim3((T * C_a + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                  bg_adaln_modulate_kernel(a_hat.data(), sb_buf.data(), sb_buf.data() + C_a,
                                           b_scale, T, C_a, 2ULL * C_a);
                });
              } else {
                bf* b_sep = sb_buf.data() + T * C_a;
                cpu_gemm_nt(static_cast<int>(T), static_cast<int>(C_a), static_cast<int>(cc), s_hat.data(), w_scale, sb_buf.data());
                cpu_gemm_nt(static_cast<int>(T), static_cast<int>(C_a), static_cast<int>(cc), s_hat.data(), w_bias, b_sep);
                launch_cta_grid(dim3((T * C_a + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                  bg_adaln_modulate_kernel(a_hat.data(), sb_buf.data(), b_sep, b_scale, T, C_a, C_a);
                });
              }

              const bf* v_ptr = nullptr;
              uint64_t ug_stride = 0, v_stride = 0;
              if (fused_weights) {
                std::vector<bf> w_ugv(3ULL * H * C_a);
                std::memcpy(w_ugv.data(), w_swish, static_cast<size_t>(2u * H) * C_a * 2);
                std::memcpy(w_ugv.data() + static_cast<size_t>(2u * H) * C_a, w_ab, static_cast<size_t>(H) * C_a * 2);
                cpu_gemm_nt(static_cast<int>(T), static_cast<int>(3u * H), static_cast<int>(C_a),
                            a_hat.data(), w_ugv.data(), ugv_buf.data());
                v_ptr = ugv_buf.data() + 2ULL * H;
                ug_stride = 3ULL * H;
                v_stride = 3ULL * H;
              } else {
                bf* v_sep = ugv_buf.data() + T * 2ULL * H;
                cpu_gemm_nt(static_cast<int>(T), static_cast<int>(2u * H), static_cast<int>(C_a), a_hat.data(), w_swish, ugv_buf.data());
                cpu_gemm_nt(static_cast<int>(T), static_cast<int>(H), static_cast<int>(C_a), a_hat.data(), w_ab, v_sep);
                v_ptr = v_sep;
                ug_stride = 2ULL * H;
                v_stride = H;
              }

              if ((H & 7u) == 0u) {
                launch_cta_grid(dim3(((T * H >> 3) + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                  bg_double_gate_act_vec_kernel(ugv_buf.data(), v_ptr, b_act.data(), T, H, ug_stride, v_stride);
                });
              } else {
                launch_cta_grid(dim3((T * H + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                  bg_double_gate_act_scalar_kernel(ugv_buf.data(), v_ptr, b_act.data(), T, H, ug_stride, v_stride);
                });
              }

              cpu_gemm_nt(static_cast<int>(T), static_cast<int>(C_a), static_cast<int>(H), b_act.data(), w_ba, a_hat.data());
              cpu_gemm_nt(static_cast<int>(T), static_cast<int>(C_a), static_cast<int>(cc), s_cond, w_og, sb_buf.data());

              if (has_post_ln) {
                launch_cta_grid(dim3((T + 3) / 4, 1, 1), dim3(128, 1, 1), [&]() {
                  bg_gated_res_post_ln_kernel(res_in, a_hat.data(), sb_buf.data(), b_og,
                                              post_ln_s, post_ln_b, a_out, T, C_a, eps_post);
                });
              } else {
                launch_cta_grid(dim3((T * C_a + 255) / 256, 1, 1), dim3(256, 1, 1), [&]() {
                  bg_gated_res_no_post_ln_kernel(res_in, a_hat.data(), sb_buf.data(), b_og, a_out, T, C_a);
                });
              }
            }

            }  // extern "C"
            """
            )
        ),
        encoding="utf-8",
    )

    so_path = tmp_path / "libw5_bg_sim.so"
    proc = subprocess.run(
        [
            cxx, "-std=c++20", "-O2", "-shared", "-fPIC",
            "-Wno-deprecated-declarations",
            "-Wno-unknown-pragmas",
            str(sim_cpp), "-o", str(so_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Sim lib build failed:\n{proc.stderr}"
    lib = ctypes.CDLL(str(so_path))

    u16_p = ctypes.c_void_p
    f32_p = ctypes.c_void_p
    u8_p = ctypes.c_void_p

    lib.sim_mini_trimul_fwd.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        u16_p, u16_p, u8_p, u8_p,
        f32_p, f32_p, u16_p, u16_p,
        f32_p, f32_p, u16_p, u16_p,
        f32_p, f32_p,
    ]
    lib.sim_s_to_z_add.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8,
        u16_p, u16_p, u16_p, u16_p, u16_p,
    ]
    lib.sim_qk_norm_packed_qkvg.argtypes = [
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        u16_p, f32_p, f32_p, f32_p, f32_p,
    ]
    lib.sim_cond_trans_fwd.argtypes = [
        ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
        u16_p, u16_p, u16_p, u16_p,
        f32_p, u16_p, f32_p, u16_p, u16_p, u16_p, u16_p, u16_p, f32_p,
        f32_p, f32_p,
    ]
    return lib


class _Pin:
    """Keep 16B-aligned BF16/FP32/U8 numpy buffers alive across ctypes FFI calls."""

    def __init__(self) -> None:
        self._refs: list[Any] = []

    def u16(self, t: torch.Tensor) -> tuple[np.ndarray, ctypes.c_void_p]:
        raw = _bf16_u16(t)
        buf = np.empty(raw.size * 2 + 16, dtype=np.uint8)
        off = (16 - (buf.ctypes.data % 16)) % 16
        aligned = np.frombuffer(buf.data, dtype=np.uint16, count=raw.size, offset=off).reshape(raw.shape)
        aligned[:] = raw
        self._refs.extend((buf, aligned))
        return aligned, ctypes.c_void_p(aligned.ctypes.data)

    def f32(self, t: torch.Tensor | None) -> ctypes.c_void_p:
        if t is None:
            return ctypes.c_void_p(0)
        arr = np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)
        self._refs.append(arr)
        return ctypes.c_void_p(arr.ctypes.data)

    def u8(self, t: torch.Tensor | None) -> ctypes.c_void_p:
        if t is None:
            return ctypes.c_void_p(0)
        arr = np.ascontiguousarray(t.detach().to(torch.uint8).cpu().numpy(), dtype=np.uint8)
        self._refs.append(arr)
        return ctypes.c_void_p(arr.ctypes.data)


# ---------------------------------------------------------------------------
# 5. Parity Tests vs Optional External BoltzGen Modules
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("L,C_z,force_fallback", [
    (17, 64, 0),
    (33, 128, 0),
    (65, 128, 0),
    (17, 256, 0),
    (19, 96, 1),   # General non-pow2 fallback!
    (21, 128, 1),  # Fallback explicitly tested against TC geometry!
])
def test_mini_trimul_parity_real_boltzgen_odd_L_masks_nan_alias(
    bg_sim_lib: ctypes.CDLL, L: int, C_z: int, force_fallback: int
):
    bg = _import_real_boltzgen()
    torch.manual_seed(1000 + L + C_z)

    mod = bg["MiniTriangularUpdate"](dim=C_z).eval()
    _randomize_module_weights(mod, seed=200 + L + C_z, scale=0.35)

    # BF16-rounded inputs & weights so reference runs exact same quantized inputs.
    z_clean = _bf16_round(torch.randn(1, L, L, C_z) * 0.5)
    seq_mask = torch.ones(L, dtype=torch.uint8)
    seq_mask[[1, L // 2, L - 1]] = 0
    # Asymmetric 2D pair_mask_2d (deliberately NOT separable!)
    pair_mask = (seq_mask[:, None] & seq_mask[None, :]).clone()
    pair_mask[0, min(3, L - 1)] = 0
    pair_mask[min(4, L - 1), 2] = 0

    # Real BoltzGen reference on clean z_clean.
    with torch.no_grad():
        z_ref_in = z_clean.float()
        mod_ref = bg["MiniTriangularUpdate"](dim=C_z).eval()
        for (_, p_dst), (_, p_src) in zip(mod_ref.named_parameters(), mod.named_parameters()):
            if p_src.ndim == 2:
                p_dst.copy_(p_src.to(torch.bfloat16).float())
            else:
                p_dst.copy_(p_src.float())
        delta_ref = mod_ref(z_ref_in, mask=pair_mask[None].float())
        z_res_ref = z_ref_in + delta_ref

    # Inject NaN into ALL masked positions of z_in to prove 100% NaN-safety!
    z_poisoned = z_clean.clone()
    z_poisoned[0, pair_mask == 0] = float("nan")

    pin = _Pin()
    _, z_in_p = pin.u16(z_poisoned)
    z_out_u16, z_out_p = pin.u16(torch.zeros_like(z_poisoned))
    pm_p = pin.u8(pair_mask)
    _, wp_in_p = pin.u16(mod.p_in.weight)
    _, wg_in_p = pin.u16(mod.g_in.weight)
    _, wp_out_p = pin.u16(mod.p_out.weight)
    _, wg_out_p = pin.u16(mod.g_out.weight)
    ln_in_s_p, ln_in_b_p = pin.f32(mod.norm_in.weight), pin.f32(mod.norm_in.bias)
    ln_out_s_p, ln_out_b_p = pin.f32(mod.norm_out.weight), pin.f32(mod.norm_out.bias)

    # A) Standalone (add_residual=0)
    bg_sim_lib.sim_mini_trimul_fwd(
        1, L, C_z, 0, 0, 0, 0, force_fallback,
        1e-5, 1e-5, 1e-5,
        z_in_p, z_out_p, ctypes.c_void_p(0), pm_p,
        ln_in_s_p, ln_in_b_p, wp_in_p, wg_in_p,
        ln_out_s_p, ln_out_b_p, wp_out_p, wg_out_p,
        ctypes.c_void_p(0), ctypes.c_void_p(0),
    )
    delta_got = _u16_to_f32(z_out_u16)
    assert torch.isfinite(delta_got).all(), "NaN leaked from masked pairs into MiniTriangularUpdate output!"
    err_delta = (delta_got - delta_ref).abs()
    assert err_delta.mean().item() < 1e-3, f"Mean delta err too high: {err_delta.mean().item()}"
    assert err_delta.max().item() < 1.5e-2, f"Max delta err too high: {err_delta.max().item()}"

    # B) Alias-safe residual (z_out == z_in, add_residual=1) on NaN-poisoned input -> valid entries match!
    z_alias_u16, z_alias_p = pin.u16(z_poisoned)
    bg_sim_lib.sim_mini_trimul_fwd(
        1, L, C_z, 0, 1, 0, 0, force_fallback,
        1e-5, 1e-5, 1e-5,
        z_alias_p, z_alias_p, ctypes.c_void_p(0), pm_p,
        ln_in_s_p, ln_in_b_p, wp_in_p, wg_in_p,
        ln_out_s_p, ln_out_b_p, wp_out_p, wg_out_p,
        ctypes.c_void_p(0), ctypes.c_void_p(0),
    )
    z_alias_got = _u16_to_f32(z_alias_u16)
    valid_mask = pair_mask[None].bool()
    assert torch.isfinite(z_alias_got[valid_mask]).all(), "NaN leaked into valid residual entries!"
    err_res = (z_alias_got[valid_mask] - z_res_ref[valid_mask]).abs()
    assert err_res.mean().item() < 1.5e-3, f"Mean res err: {err_res.mean().item()}"
    assert err_res.max().item() < 2e-2, f"Max res err: {err_res.max().item()}"


def test_mini_trimul_batched_templates_and_post_ln(bg_sim_lib: ctypes.CDLL):
    """Test B=2 batched MiniTriangularUpdate (e.g. TemplateModule) with batched masks & post_layer_norm=True."""
    bg = _import_real_boltzgen()
    B, L, C_z = 2, 17, 64
    mod = bg["MiniTriangularUpdate"](dim=C_z).eval()
    _randomize_module_weights(mod, seed=77, scale=0.3)
    post_ln = nn.LayerNorm(C_z).eval()
    _randomize_module_weights(post_ln, seed=88, scale=0.3)

    z = _bf16_round(torch.randn(B, L, L, C_z) * 0.4)
    pm = torch.ones(B, L, L, dtype=torch.uint8)
    pm[0, 14:, :] = 0
    pm[0, :, 14:] = 0
    pm[1, 11:, :] = 0
    pm[1, :, 11:] = 0

    with torch.no_grad():
        mod_ref = bg["MiniTriangularUpdate"](dim=C_z).eval()
        for (_, pd), (_, ps) in zip(mod_ref.named_parameters(), mod.named_parameters()):
            pd.copy_(ps.to(torch.bfloat16).float() if ps.ndim == 2 else ps.float())
        z_ref = post_ln(z.float() + mod_ref(z.float(), mask=pm.float()))

    pin = _Pin()
    z_u16, z_p = pin.u16(z)
    bg_sim_lib.sim_mini_trimul_fwd(
        B, L, C_z, 0, 1, 1, 1, 0,
        1e-5, 1e-5, 1e-5,
        z_p, z_p, ctypes.c_void_p(0), pin.u8(pm),
        pin.f32(mod.norm_in.weight), pin.f32(mod.norm_in.bias),
        pin.u16(mod.p_in.weight)[1], pin.u16(mod.g_in.weight)[1],
        pin.f32(mod.norm_out.weight), pin.f32(mod.norm_out.bias),
        pin.u16(mod.p_out.weight)[1], pin.u16(mod.g_out.weight)[1],
        pin.f32(post_ln.weight), pin.f32(post_ln.bias),
    )
    got = _u16_to_f32(z_u16)
    err = (got - z_ref).abs()
    assert err.mean().item() < 2e-3
    assert err.max().item() < 2.5e-2


@pytest.mark.parametrize("fused_w", [0, 1])
@pytest.mark.parametrize("add_residual", [0, 1])
@pytest.mark.parametrize("C_z", [64, 128, 130])  # 130 tests scalar fallback too!
def test_s_to_z_broadcast_outer_sum_parity(
    bg_sim_lib: ctypes.CDLL, fused_w: int, add_residual: int, C_z: int
):
    torch.manual_seed(300 + C_z + fused_w)
    B, L, C_s = 2, 19, 384
    s = _bf16_round(torch.randn(B, L, C_s) * 0.5)
    z = _bf16_round(torch.randn(B, L, L, C_z) * 0.5)
    w1 = _bf16_round(torch.randn(C_z, C_s) * (0.3 / math.sqrt(C_s)))
    w2 = _bf16_round(torch.randn(C_z, C_s) * (0.3 / math.sqrt(C_s)))

    ref = (s.float() @ w1.float().T)[:, :, None, :] + (s.float() @ w2.float().T)[:, None, :, :]
    if add_residual:
        ref = z.float() + ref

    pin = _Pin()
    _, s_p = pin.u16(s)
    z_u16, z_p = pin.u16(z)
    if fused_w:
        _, w1_p = pin.u16(torch.cat([w1, w2], dim=0))
        w2_p = ctypes.c_void_p(0)
    else:
        _, w1_p = pin.u16(w1)
        _, w2_p = pin.u16(w2)

    # Alias-safe z_out == z_in
    bg_sim_lib.sim_s_to_z_add(
        B, L, C_s, C_z, add_residual, fused_w,
        s_p, z_p if add_residual else ctypes.c_void_p(0),
        z_p, w1_p, w2_p,
    )
    got = _u16_to_f32(z_u16)
    err = (got - ref).abs()
    assert err.mean().item() < 1e-3
    assert err.max().item() < 1.5e-2


@pytest.mark.parametrize("use_s_to_z", [False, True])
@pytest.mark.parametrize("post_layer_norm", [False, True])
def test_full_miniformer_layer_and_noseq_parity_real_boltzgen(
    bg_sim_lib: ctypes.CDLL, use_s_to_z: bool, post_layer_norm: bool
):
    """Verify full MiniformerLayer (s_to_z + MiniTriMul + PairTrans + APB + SingleTrans + s_post_norm)
    AND MiniformerNoSeqLayer (MiniTriMul + PairTrans + z_post_norm) against REAL boltzgen modules!
    """
    bg = _import_real_boltzgen()
    L, C_s, C_z, H_s = 17, 128, 64, 4  # D_s = 32
    torch.manual_seed(500 + int(use_s_to_z) * 10 + int(post_layer_norm))

    # 1) Full MiniformerLayer
    layer = bg["MiniformerLayer"](
        token_s=C_s, token_z=C_z, num_heads=H_s, dropout=0.0,
        post_layer_norm=post_layer_norm, use_s_to_z=use_s_to_z,
    ).eval()
    _randomize_module_weights(layer, seed=501, scale=0.25)

    with torch.no_grad():
        for p in layer.parameters():
            if p.ndim == 2:
                p.copy_(p.to(torch.bfloat16).float())

    s_in = _bf16_round(torch.randn(1, L, C_s) * 0.4)
    z_in = _bf16_round(torch.randn(1, L, L, C_z) * 0.4)
    seq_mask = torch.ones(1, L, dtype=torch.float32)
    seq_mask[0, -3:] = 0.0
    pair_mask = seq_mask[:, :, None] * seq_mask[:, None, :]

    with torch.no_grad():
        s_ref, z_ref = layer(s_in.float(), z_in.float(), seq_mask, pair_mask)

    pin = _Pin()
    z_u16, z_p = pin.u16(z_in)
    _, s_p = pin.u16(s_in)
    if use_s_to_z:
        bg_sim_lib.sim_s_to_z_add(
            1, L, C_s, C_z, 1, 0,
            s_p, z_p, z_p,
            pin.u16(layer.s_to_z_1.weight)[1],
            pin.u16(layer.s_to_z_2.weight)[1],
        )
    pm_p = pin.u8(pair_mask[0])
    tm = layer.triangular
    bg_sim_lib.sim_mini_trimul_fwd(
        1, L, C_z, 0, 1, 0, 0, 0,
        1e-5, 1e-5, 1e-5,
        z_p, z_p, ctypes.c_void_p(0), pm_p,
        pin.f32(tm.norm_in.weight), pin.f32(tm.norm_in.bias),
        pin.u16(tm.p_in.weight)[1], pin.u16(tm.g_in.weight)[1],
        pin.f32(tm.norm_out.weight), pin.f32(tm.norm_out.bias),
        pin.u16(tm.p_out.weight)[1], pin.u16(tm.g_out.weight)[1],
        ctypes.c_void_p(0), ctypes.c_void_p(0),
    )
    with torch.no_grad():
        z_cur = _u16_to_f32(z_u16)
        z_cur = (z_cur + layer.transition_z(z_cur)).to(torch.bfloat16).float()
        s_normed = layer.pre_norm_s(s_in.float())
        s_cur = (s_in.float() + layer.attention(s=s_normed, z=z_cur, mask=seq_mask, k_in=s_normed)).to(torch.bfloat16).float()
        s_cur = (s_cur + layer.transition_s(s_cur)).to(torch.bfloat16).float()
        s_cur = layer.s_post_norm(s_cur).to(torch.bfloat16).float()

    z_err = (z_cur - z_ref).abs()
    s_err = (s_cur - s_ref).abs()
    assert z_err.mean().item() < 2e-3 and z_err.max().item() < 2.5e-2
    assert s_err.mean().item() < 3e-3 and s_err.max().item() < 3.5e-2

    # 2) MiniformerNoSeqLayer (post_layer_norm in {False, True})
    if not use_s_to_z:
        noseq = bg["MiniformerNoSeqLayer"](token_z=C_z, dropout=0.0, post_layer_norm=post_layer_norm).eval()
        _randomize_module_weights(noseq, seed=601, scale=0.25)
        with torch.no_grad():
            for p in noseq.parameters():
                if p.ndim == 2:
                    p.copy_(p.to(torch.bfloat16).float())
            z_ns_ref = noseq(z_in.float(), pair_mask)
        pin2 = _Pin()
        z_ns_u16, z_ns_p = pin2.u16(z_in)
        tm2 = noseq.triangular
        bg_sim_lib.sim_mini_trimul_fwd(
            1, L, C_z, 0, 1, 0, 0, 0,
            1e-5, 1e-5, 1e-5,
            z_ns_p, z_ns_p, ctypes.c_void_p(0), pin2.u8(pair_mask[0]),
            pin2.f32(tm2.norm_in.weight), pin2.f32(tm2.norm_in.bias),
            pin2.u16(tm2.p_in.weight)[1], pin2.u16(tm2.g_in.weight)[1],
            pin2.f32(tm2.norm_out.weight), pin2.f32(tm2.norm_out.bias),
            pin2.u16(tm2.p_out.weight)[1], pin2.u16(tm2.g_out.weight)[1],
            ctypes.c_void_p(0), ctypes.c_void_p(0),
        )
        with torch.no_grad():
            z_ns_got = _u16_to_f32(z_ns_u16)
            z_ns_got = (z_ns_got + noseq.transition_z(z_ns_got)).to(torch.bfloat16).float()
            z_ns_got = noseq.z_post_norm(z_ns_got).to(torch.bfloat16).float()
        err_ns = (z_ns_got - z_ns_ref).abs()
        err_ns_bf16 = (z_ns_got - z_ns_ref.to(torch.bfloat16).float()).abs()
        assert err_ns.mean().item() < (2.5e-3 if post_layer_norm else 2e-3)
        assert err_ns.max().item() < 2.5e-2
        assert err_ns_bf16.mean().item() < 2e-3


def test_miniformer_multiblock_stack_parity_real_boltzgen(bg_sim_lib: ctypes.CDLL):
    """Verify multi-block MiniformerModule (2 blocks, use_s_to_z=True, post_layer_norm=True)
    and MiniformerNoSeqModule (2 blocks, post_layer_norm=True) against REAL boltzgen modules!
    """
    bg = _import_real_boltzgen()
    L, C_s, C_z, H_s = 17, 128, 64, 4
    torch.manual_seed(810)

    mod = bg["MiniformerModule"](
        token_s=C_s, token_z=C_z, num_blocks=2, num_heads=H_s,
        dropout=0.0, use_s_to_z=True, post_layer_norm=True,
    ).eval()
    _randomize_module_weights(mod, seed=811, scale=0.2)
    with torch.no_grad():
        for p in mod.parameters():
            if p.ndim == 2:
                p.copy_(p.to(torch.bfloat16).float())

    s_in = _bf16_round(torch.randn(1, L, C_s) * 0.4)
    z_in = _bf16_round(torch.randn(1, L, L, C_z) * 0.4)
    seq_mask = torch.ones(1, L, dtype=torch.float32)
    seq_mask[0, -2:] = 0.0
    pair_mask = seq_mask[:, :, None] * seq_mask[:, None, :]

    with torch.no_grad():
        s_ref, z_ref = mod(s_in.float(), z_in.float(), seq_mask, pair_mask)

    s_cur, z_cur = s_in.clone(), z_in.clone()
    for layer in mod.layers:
        pin = _Pin()
        z_u16, z_p = pin.u16(z_cur)
        _, s_p = pin.u16(s_cur)
        bg_sim_lib.sim_s_to_z_add(
            1, L, C_s, C_z, 1, 0,
            s_p, z_p, z_p,
            pin.u16(layer.s_to_z_1.weight)[1],
            pin.u16(layer.s_to_z_2.weight)[1],
        )
        tm = layer.triangular
        bg_sim_lib.sim_mini_trimul_fwd(
            1, L, C_z, 0, 1, 0, 0, 0,
            1e-5, 1e-5, 1e-5,
            z_p, z_p, ctypes.c_void_p(0), pin.u8(pair_mask[0]),
            pin.f32(tm.norm_in.weight), pin.f32(tm.norm_in.bias),
            pin.u16(tm.p_in.weight)[1], pin.u16(tm.g_in.weight)[1],
            pin.f32(tm.norm_out.weight), pin.f32(tm.norm_out.bias),
            pin.u16(tm.p_out.weight)[1], pin.u16(tm.g_out.weight)[1],
            ctypes.c_void_p(0), ctypes.c_void_p(0),
        )
        with torch.no_grad():
            z_f = _u16_to_f32(z_u16)
            z_f = (z_f + layer.transition_z(z_f)).to(torch.bfloat16)
            s_normed = layer.pre_norm_s(s_cur.float())
            s_f = (s_cur.float() + layer.attention(s=s_normed, z=z_f.float(), mask=seq_mask, k_in=s_normed)).to(torch.bfloat16)
            s_f = (s_f.float() + layer.transition_s(s_f.float())).to(torch.bfloat16)
            s_cur = layer.s_post_norm(s_f.float()).to(torch.bfloat16)
            z_cur = z_f

    assert (z_cur.float() - z_ref).abs().mean().item() < 3e-3
    assert (s_cur.float() - s_ref).abs().mean().item() < 5e-3

    # Also verify 2-block MiniformerNoSeqModule
    ns_mod = bg["MiniformerNoSeqModule"](token_z=C_z, num_blocks=2, dropout=0.0, post_layer_norm=True).eval()
    _randomize_module_weights(ns_mod, seed=812, scale=0.2)
    with torch.no_grad():
        for p in ns_mod.parameters():
            if p.ndim == 2:
                p.copy_(p.to(torch.bfloat16).float())
        z_ns_ref = ns_mod(z_in.float(), pair_mask)
    z_ns = z_in.clone()
    for layer in ns_mod.layers:
        pin = _Pin()
        z_u16, z_p = pin.u16(z_ns)
        tm = layer.triangular
        bg_sim_lib.sim_mini_trimul_fwd(
            1, L, C_z, 0, 1, 0, 0, 0,
            1e-5, 1e-5, 1e-5,
            z_p, z_p, ctypes.c_void_p(0), pin.u8(pair_mask[0]),
            pin.f32(tm.norm_in.weight), pin.f32(tm.norm_in.bias),
            pin.u16(tm.p_in.weight)[1], pin.u16(tm.g_in.weight)[1],
            pin.f32(tm.norm_out.weight), pin.f32(tm.norm_out.bias),
            pin.u16(tm.p_out.weight)[1], pin.u16(tm.g_out.weight)[1],
            ctypes.c_void_p(0), ctypes.c_void_p(0),
        )
        with torch.no_grad():
            z_f = _u16_to_f32(z_u16)
            z_f = (z_f + layer.transition_z(z_f)).to(torch.bfloat16)
            z_ns = layer.z_post_norm(z_f.float()).to(torch.bfloat16)
    assert (z_ns.float() - z_ns_ref).abs().mean().item() < 4e-3


@pytest.mark.parametrize("T,C_a,C_cond,exp_factor,has_post_ln,res_mode,force_general,fused_w", [
    # Single-kernel SMEM-resident Tensor-Core C_a == C_cond == 128!
    (33, 128, 128, 2, 0, "none", 0, 0),
    (65, 128, 128, 2, 0, "alias_a", 0, 0),
    (33, 128, 128, 4, 1, "alias_a", 0, 0),
    (17, 128, 128, 2, 1, "alias_s", 0, 0),   # Even a_out == s_cond is alias-safe!
    (17, 128, 128, 2, 0, "separate", 0, 0),  # Separate res_in != a_in
    # General fused path: C_a = 384 (H=768), C_a = 768 (H=1536), OutTokenFeatUpdate (768, 1024)!
    (17, 384, 384, 2, 0, "alias_a", 1, 1),
    (17, 384, 384, 2, 1, "alias_a", 1, 0),
    (19, 768, 768, 2, 0, "alias_a", 1, 1),
    (19, 768, 768, 2, 1, "alias_a", 1, 0),
    (17, 768, 1024, 2, 0, "separate", 1, 1),  # OutTokenFeatUpdate(768, 1024)!
    (17, 128, 128, 2, 1, "alias_a", 1, 1),    # Cross-check general path on C=128 too!
])
def test_double_gated_cond_trans_parity_real_boltzgen(
    bg_sim_lib: ctypes.CDLL,
    T: int,
    C_a: int,
    C_cond: int,
    exp_factor: int,
    has_post_ln: int,
    res_mode: str,
    force_general: int,
    fused_w: int,
):
    bg = _import_real_boltzgen()
    torch.manual_seed(700 + T + C_a + C_cond + has_post_ln)

    mod = bg["ConditionedTransitionBlock"](
        dim_single=C_a, dim_single_cond=C_cond, expansion_factor=exp_factor
    ).eval()
    _randomize_module_weights(mod, seed=701 + C_a, scale=0.35)
    post_ln = nn.LayerNorm(C_a).eval()
    _randomize_module_weights(post_ln, seed=702 + C_a, scale=0.3)

    with torch.no_grad():
        for p in mod.parameters():
            if p.ndim == 2:
                p.copy_(p.to(torch.bfloat16).float())

    a_in = _bf16_round(torch.randn(1, T, C_a) * 0.6)
    s_cond = _bf16_round(torch.randn(1, T, C_cond) * 0.6)
    res_sep = _bf16_round(torch.randn(1, T, C_a) * 0.6)

    if res_mode == "alias_s":
        assert C_a == C_cond
        s_cond = a_in.clone()

    with torch.no_grad():
        delta_ref = mod(a_in.float(), s_cond.float())
        if res_mode == "none":
            ref = delta_ref
        elif res_mode in ("alias_a", "alias_s"):
            ref = a_in.float() + delta_ref
        else:
            ref = res_sep.float() + delta_ref
        if has_post_ln:
            ref = post_ln(ref)

    pin = _Pin()
    a_u16, a_p = pin.u16(a_in)
    s_u16, s_p = pin.u16(s_cond)
    _, res_p = pin.u16(res_sep)
    out_u16, out_p = pin.u16(torch.zeros_like(a_in))

    if res_mode == "none":
        res_ptr, out_ptr = ctypes.c_void_p(0), out_p
        read_arr = out_u16
    elif res_mode == "alias_a":
        res_ptr, out_ptr = a_p, a_p
        read_arr = a_u16
    elif res_mode == "alias_s":
        res_ptr, out_ptr = s_p, s_p
        read_arr = s_u16
    else:
        res_ptr, out_ptr = res_p, out_p
        read_arr = out_u16

    H = C_a * exp_factor
    bg_sim_lib.sim_cond_trans_fwd(
        T, C_a, C_cond, H, has_post_ln, force_general, fused_w,
        1e-5, 1e-5, 1e-5,
        a_p, s_p, res_ptr, out_ptr,
        pin.f32(mod.adaln.s_norm.weight),
        pin.u16(mod.adaln.s_scale.weight)[1],
        pin.f32(mod.adaln.s_scale.bias),
        pin.u16(mod.adaln.s_bias.weight)[1],
        pin.u16(mod.swish_gate[0].weight)[1],
        pin.u16(mod.a_to_b.weight)[1],
        pin.u16(mod.b_to_a.weight)[1],
        pin.u16(mod.output_projection[0].weight)[1],
        pin.f32(mod.output_projection[0].bias),
        pin.f32(post_ln.weight) if has_post_ln else ctypes.c_void_p(0),
        pin.f32(post_ln.bias) if has_post_ln else ctypes.c_void_p(0),
    )
    got = _u16_to_f32(read_arr)
    assert torch.isfinite(got).all()
    err = (got - ref).abs()
    assert err.mean().item() < 1.5e-3, f"Mean err={err.mean().item()} for {(T, C_a, C_cond, exp_factor, has_post_ln, res_mode)}"
    assert err.max().item() < 2e-2, f"Max err={err.max().item()} for {(T, C_a, C_cond, exp_factor, has_post_ln, res_mode)}"


def test_double_gated_cond_trans_ablation_guards(bg_sim_lib: ctypes.CDLL):
    """Prove our test catches ALL 3 classic BoltzGen ConditionedTransitionBlock bugs:
    1) Swapping SwiGLU chunk order (silu(u)*g instead of silu(g)*u per utils.py:34-35).
    2) Passing s_hat instead of raw s_cond to output_projection.
    3) Dropping a_to_b (standard single-gated SwiGLU instead of lucidrains double-gated).
    """
    bg = _import_real_boltzgen()
    torch.manual_seed(999)
    T, C = 32, 128
    mod = bg["ConditionedTransitionBlock"](dim_single=C, dim_single_cond=C, expansion_factor=2).eval()
    _randomize_module_weights(mod, seed=999, scale=0.6)
    a = _bf16_round(torch.randn(1, T, C) * 0.8)
    s = _bf16_round(torch.randn(1, T, C) * 0.8 + 1.5)  # nonzero mean so raw s != s_hat!

    with torch.no_grad():
        ref = mod(a.float(), s.float())
        a_tilde = mod.adaln(a.float(), s.float())
        u, g = mod.swish_gate[0](a_tilde).chunk(2, dim=-1)
        v = mod.a_to_b(a_tilde)
        og_raw = mod.output_projection(s.float())
        og_hat = mod.output_projection(mod.adaln.s_norm(s.float()))

        wrong_chunk = og_raw * mod.b_to_a(torch.nn.functional.silu(u) * g * v)
        wrong_shat = og_hat * mod.b_to_a(torch.nn.functional.silu(g) * u * v)
        wrong_single_gate = og_raw * mod.b_to_a(torch.nn.functional.silu(g) * u)

        assert (wrong_chunk - ref).abs().max().item() > 0.05, "Expected chunk-order bug to diverge!"
        assert (wrong_shat - ref).abs().max().item() > 0.05, "Expected raw-vs-normed s bug to diverge!"
        assert (wrong_single_gate - ref).abs().max().item() > 0.05, "Expected single-gate bug to diverge!"


@pytest.mark.parametrize("H,D", [(16, 24), (4, 32), (16, 48), (8, 64)])
def test_qk_norm_packed_qkvg_parity_real_boltzgen(bg_sim_lib: ctypes.CDLL, H: int, D: int):
    bg = _import_real_boltzgen()
    torch.manual_seed(1200 + H + D)
    T = 19
    apb = bg["AttentionPairBias"](c_s=H * D, c_z=64, num_heads=H, use_qk_norm=True).eval()
    _randomize_module_weights(apb, seed=1201 + D, scale=0.3)

    qkvg = _bf16_round(torch.randn(T, 4 * H * D) * 0.7)
    with torch.no_grad():
        chunks = list(qkvg.float().chunk(4, dim=-1))
        chunks[0] = apb.q_norm(chunks[0].view(T, H, D)).reshape(T, H * D)
        chunks[1] = apb.k_norm(chunks[1].view(T, H, D)).reshape(T, H * D)
        ref = torch.cat(chunks, dim=-1)

    pin = _Pin()
    qkvg_u16, qkvg_p = pin.u16(qkvg)
    bg_sim_lib.sim_qk_norm_packed_qkvg(
        T, H, D, 1e-5,
        qkvg_p,
        pin.f32(apb.q_norm.weight), pin.f32(apb.q_norm.bias),
        pin.f32(apb.k_norm.weight), pin.f32(apb.k_norm.bias),
    )
    got = _u16_to_f32(qkvg_u16)
    # V and G halves MUST be bit-exact untouched!
    assert torch.equal(got[:, 2 * H * D :], ref[:, 2 * H * D :])
    # Exact BF16 output parity: kernel computes LN in FP32 and rounds once to BF16!
    ref_bf16 = ref[:, : 2 * H * D].to(torch.bfloat16).float()
    err_bf16 = (got[:, : 2 * H * D] - ref_bf16).abs()
    assert err_bf16.mean().item() < 1e-5, f"BF16-quantized QK-norm mismatch: {err_bf16.mean().item()}"
    # Raw FP32 comparison within theoretical BF16 half-ULP (~0.00115 mean on unit-variance N(0,1)).
    err_f32 = (got[:, : 2 * H * D] - ref[:, : 2 * H * D]).abs()
    assert err_f32.mean().item() < 1.5e-3
    assert err_f32.max().item() < 1.5e-2


def test_exact_fp32_zero_quantization_error_on_dyadic_inputs(bg_sim_lib: ctypes.CDLL):
    """Verify < 1e-5 accuracy against FP32 reference when inputs/weights are exact BF16 dyadics
    so intermediate BF16 rounding noise is eliminated — proving exact mathematical equivalence!
    """
    bg = _import_real_boltzgen()
    # 1) Exact QK-norm on exact dyadic inputs -> output rounded to BF16 matches FP32 ref.to(bf16) to 0.0!
    T, H, D = 8, 4, 32
    x = torch.arange(D, dtype=torch.float32).repeat(T, 4 * H) / 16.0 - 1.0
    qkvg = _bf16_round(x)
    ln_q = nn.LayerNorm(D).eval()
    ln_k = nn.LayerNorm(D).eval()
    with torch.no_grad():
        ln_q.weight.fill_(1.0)
        ln_q.bias.fill_(0.0)
        ln_k.weight.fill_(2.0)
        ln_k.bias.fill_(-0.5)
        chunks = list(qkvg.float().chunk(4, dim=-1))
        chunks[0] = ln_q(chunks[0].view(T, H, D)).reshape(T, H * D)
        chunks[1] = ln_k(chunks[1].view(T, H, D)).reshape(T, H * D)
        ref_bf16 = torch.cat(chunks, dim=-1).to(torch.bfloat16).float()

    pin = _Pin()
    q_u16, q_p = pin.u16(qkvg)
    bg_sim_lib.sim_qk_norm_packed_qkvg(
        T, H, D, 1e-5, q_p,
        pin.f32(ln_q.weight), pin.f32(ln_q.bias),
        pin.f32(ln_k.weight), pin.f32(ln_k.bias),
    )
    assert (_u16_to_f32(q_u16) - ref_bf16).abs().max().item() < 1e-5

    # 2) Exact s_to_z with exact dyadic weights & inputs -> < 1e-5 error against FP32 reference!
    B, L, C_s, C_z = 1, 17, 16, 64
    s = _bf16_round(torch.randint(-2, 3, (B, L, C_s), dtype=torch.float32) * 0.25)
    z = _bf16_round(torch.randint(-2, 3, (B, L, L, C_z), dtype=torch.float32) * 0.25)
    w1 = _bf16_round(torch.randint(-1, 2, (C_z, C_s), dtype=torch.float32) * 0.25)
    w2 = _bf16_round(torch.randint(-1, 2, (C_z, C_s), dtype=torch.float32) * 0.25)
    ref_s2z = z.float() + (s.float() @ w1.float().T)[:, :, None, :] + (s.float() @ w2.float().T)[:, None, :, :]

    pin2 = _Pin()
    z_u16, z_p = pin2.u16(z)
    bg_sim_lib.sim_s_to_z_add(
        B, L, C_s, C_z, 1, 0,
        pin2.u16(s)[1], z_p, z_p,
        pin2.u16(w1)[1], pin2.u16(w2)[1],
    )
    assert (_u16_to_f32(z_u16) - ref_s2z).abs().max().item() < 1e-5

    # 3) Exact ConditionedTransitionBlock on zero-input-variance / small dyadic weights -> < 1e-5!
    mod = bg["ConditionedTransitionBlock"](dim_single=128, dim_single_cond=128, expansion_factor=2).eval()
    with torch.no_grad():
        for p in mod.parameters():
            p.zero_()
        # Set sparse exact dyadic weights so all intermediate matmuls are exact in BF16!
        mod.adaln.s_norm.weight.fill_(1.0)
        mod.adaln.s_scale.bias.fill_(0.0)
        mod.adaln.s_bias.weight[0, 0] = 0.5
        mod.swish_gate[0].weight[0, 0] = 1.0          # u[0]
        mod.swish_gate[0].weight[256, 0] = 1.0        # g[0] (second half!)
        mod.a_to_b.weight[0, 0] = 1.0                 # v[0]
        mod.b_to_a.weight[0, 0] = 1.0
        mod.output_projection[0].bias.fill_(0.0)      # sigmoid(0) = 0.5 exact!
    a_d = _bf16_round(torch.zeros(1, 32, 128))
    s_d = _bf16_round(torch.zeros(1, 32, 128))
    s_d[0, :, 0] = 1.0
    s_d[0, :, 1] = -1.0  # mean=0, var=2/128=1/64 -> rstd = 8.0 exact (up to eps)!
    with torch.no_grad():
        ref_ct = mod(a_d.float(), s_d.float()).to(torch.bfloat16).float()
    pin3 = _Pin()
    out_u16, out_p = pin3.u16(torch.zeros_like(a_d))
    bg_sim_lib.sim_cond_trans_fwd(
        32, 128, 128, 256, 0, 0, 0,
        1e-5, 1e-5, 1e-5,
        pin3.u16(a_d)[1], pin3.u16(s_d)[1], ctypes.c_void_p(0), out_p,
        pin3.f32(mod.adaln.s_norm.weight),
        pin3.u16(mod.adaln.s_scale.weight)[1],
        pin3.f32(mod.adaln.s_scale.bias),
        pin3.u16(mod.adaln.s_bias.weight)[1],
        pin3.u16(mod.swish_gate[0].weight)[1],
        pin3.u16(mod.a_to_b.weight)[1],
        pin3.u16(mod.b_to_a.weight)[1],
        pin3.u16(mod.output_projection[0].weight)[1],
        pin3.f32(mod.output_projection[0].bias),
        ctypes.c_void_p(0), ctypes.c_void_p(0),
    )
    assert (_u16_to_f32(out_u16) - ref_ct).abs().max().item() < 1e-5
