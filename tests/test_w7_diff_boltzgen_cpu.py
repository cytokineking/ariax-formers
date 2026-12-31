# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for Worker W7-E:
  1. BoltzGen CondTrans contiguous weight-slab packing, view survival after
     .contiguous(), version/load_state_dict cache invalidation, and C>=512 opt-in guard.
  2. Diffusion 24xC768 long-L 2-stage double-buffered BQ=32 BK=32 D=48 B=5 kernel
     contracts, SMEM sizes, dispatch boundaries, and backward-compatible signatures.
  3. Broadcast s_cond (cond_L) indexing & grouped 2-site conditioning contracts
     (including chunked t0 offsets and distinct per-site LayerNorm scales).
  4. Static capture-safety / -Werror host-syntax checks across owned C++/CUDA files.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest
from _cuda_mock_helpers import write_mock_cublaslt_header
import torch
import torch.nn as nn

from ariax_formers.plugins import boltzgen as bg_plugin
from ariax_formers.torch.weight_cache import TorchTensorDictCache

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNED_FILES = (
    REPO_ROOT / "csrc/core/kernels/common/diffusion_200step.cuh",
    REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu",
    REPO_ROOT / "csrc/core/kernels/common/pair_swiglu.cuh",
    REPO_ROOT / "csrc/core/kernels/common/pair_swiglu_tu.cu",
    REPO_ROOT / "csrc/core/kernels/common/boltzgen_ops.cuh",
    REPO_ROOT / "csrc/core/kernels/common/boltzgen_ops_tu.cu",
    REPO_ROOT / "python/ariax_formers/plugins/boltzgen.py",
)


class _SwiGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, g = x.chunk(2, dim=-1)
        return u * torch.nn.functional.silu(g)


class _AdaLN(nn.Module):
    def __init__(self, c_a: int, c_cond: int, eps_a: float = 1e-5, eps_s: float = 1e-5) -> None:
        super().__init__()
        self.a_norm = nn.LayerNorm(c_a, eps=eps_a, elementwise_affine=False)
        self.s_norm = nn.LayerNorm(c_cond, eps=eps_s, bias=False)
        self.s_scale = nn.Linear(c_cond, c_a, bias=True)
        self.s_bias = nn.Linear(c_cond, c_a, bias=False)

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.s_scale(self.s_norm(s))) * self.a_norm(a) + self.s_bias(self.s_norm(s))


class ConditionedTransitionBlock(nn.Module):
    def __init__(self, c_a: int, c_cond: int | None = None, expansion: int = 2) -> None:
        super().__init__()
        cc = c_a if c_cond is None else c_cond
        h = c_a * expansion
        self.adaln = _AdaLN(c_a, cc)
        self.swish_gate = nn.Sequential(nn.Linear(c_a, 2 * h, bias=False), _SwiGLU())
        self.a_to_b = nn.Linear(c_a, h, bias=False)
        self.b_to_a = nn.Linear(h, c_a, bias=False)
        self.output_projection = nn.Sequential(nn.Linear(c_a, c_a, bias=True), nn.Sigmoid())
        if cc != c_a:
            self.output_projection = nn.Sequential(nn.Linear(cc, c_a, bias=True), nn.Sigmoid())

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        a_mod = self.adaln(a, s)
        b = self.swish_gate(a_mod) * self.a_to_b(a_mod)
        return self.output_projection(s) * self.b_to_a(b)


@pytest.mark.parametrize("c_a,c_cond,h", [(128, 128, 256), (768, 768, 1536), (768, 1024, 1536)])
def test_cond_trans_contiguous_slab_packing_and_views(c_a: int, c_cond: int, h: int) -> None:
    torch.manual_seed(0)
    mod = ConditionedTransitionBlock(c_a, c_cond, expansion=h // c_a).eval()
    cache = TorchTensorDictCache()

    wt = bg_plugin._extract_boltzgen_cond_trans_tensors(
        mod, proj_dtype=torch.bfloat16, cache=cache
    )
    assert wt["scale_bias_w"] is not None
    assert wt["ffn_up_gate_w"] is not None
    assert wt["scale_bias_w"].shape == (2 * c_a, c_cond)
    assert wt["ffn_up_gate_w"].shape == (3 * h, c_a)
    assert wt["scale_bias_w"].is_contiguous()
    assert wt["ffn_up_gate_w"].is_contiguous()

    # Slice views MUST stay contiguous with exact adjacent pointer layout even after .contiguous().
    sw = wt["adaln_scale_w"].contiguous()
    bw = wt["adaln_bias_w"].contiguous()
    assert sw.data_ptr() == wt["scale_bias_w"].data_ptr()
    assert bw.data_ptr() == sw.data_ptr() + sw.numel() * sw.element_size()

    uw = wt["w_swish"].contiguous()
    abw = wt["w_ab"].contiguous()
    assert uw.data_ptr() == wt["ffn_up_gate_w"].data_ptr()
    assert abw.data_ptr() == uw.data_ptr() + uw.numel() * uw.element_size()

    # Bitwise BF16 parity against raw module parameters.
    assert torch.equal(sw, mod.adaln.s_scale.weight.detach().to(torch.bfloat16))
    assert torch.equal(bw, mod.adaln.s_bias.weight.detach().to(torch.bfloat16))
    assert torch.equal(uw, mod.swish_gate[0].weight.detach().to(torch.bfloat16))
    assert torch.equal(abw, mod.a_to_b.weight.detach().to(torch.bfloat16))


def test_cond_trans_cache_hit_and_version_invalidation() -> None:
    torch.manual_seed(1)
    mod = ConditionedTransitionBlock(768, 768).eval()
    cache = TorchTensorDictCache()

    wt1 = bg_plugin._extract_boltzgen_cond_trans_tensors(
        mod, proj_dtype=torch.bfloat16, cache=cache
    )
    wt2 = bg_plugin._extract_boltzgen_cond_trans_tensors(
        mod, proj_dtype=torch.bfloat16, cache=cache
    )
    assert cache.misses == 1
    assert cache.hits == 1
    assert wt1 is wt2
    assert wt1["scale_bias_w"].data_ptr() == wt2["scale_bias_w"].data_ptr()
    assert wt1["ffn_up_gate_w"].data_ptr() == wt2["ffn_up_gate_w"].data_ptr()

    # In-place parameter mutation bumps _version and invalidates the cached slab.
    with torch.no_grad():
        mod.adaln.s_scale.weight.add_(0.25)
    wt3 = bg_plugin._extract_boltzgen_cond_trans_tensors(
        mod, proj_dtype=torch.bfloat16, cache=cache
    )
    assert cache.misses == 2
    assert torch.equal(wt3["adaln_scale_w"], mod.adaln.s_scale.weight.detach().to(torch.bfloat16))
    assert not torch.equal(wt3["adaln_scale_w"], wt1["adaln_scale_w"])

    # load_state_dict() post-hook invalidates cached slab immediately.
    state = {k: v.clone() for k, v in mod.state_dict().items()}
    state["a_to_b.weight"].add_(0.5)
    mod.load_state_dict(state)
    wt4 = bg_plugin._extract_boltzgen_cond_trans_tensors(
        mod, proj_dtype=torch.bfloat16, cache=cache
    )
    assert cache.misses == 3
    assert cache.invalidations >= 1
    assert wt4["w_ab"].data_ptr() == wt4["w_swish"].data_ptr() + wt4["w_swish"].numel() * wt4["w_swish"].element_size()
    assert torch.equal(wt4["w_ab"], mod.a_to_b.weight.detach().to(torch.bfloat16))


def test_cond_trans_mixed_dtype_and_inference_mode_safety() -> None:
    torch.manual_seed(2)
    mod = ConditionedTransitionBlock(128, 128).eval()
    with torch.no_grad():
        mod.adaln.s_bias.weight.data = mod.adaln.s_bias.weight.data.to(torch.bfloat16)
    cache = TorchTensorDictCache()

    wt = bg_plugin._extract_boltzgen_cond_trans_tensors(mod, proj_dtype=None, cache=cache)
    assert wt["scale_bias_w"] is None
    assert wt["adaln_scale_w"].dtype == torch.float32
    assert wt["adaln_bias_w"].dtype == torch.bfloat16
    assert wt["ffn_up_gate_w"] is not None

    # Normal nn.Module parameters used under torch.inference_mode() must remain cacheable & contiguous.
    mod2 = ConditionedTransitionBlock(128, 128).eval()
    cache2 = TorchTensorDictCache()
    with torch.inference_mode():
        wta = bg_plugin._extract_boltzgen_cond_trans_tensors(mod2, proj_dtype=torch.bfloat16, cache=cache2)
        wtb = bg_plugin._extract_boltzgen_cond_trans_tensors(mod2, proj_dtype=torch.bfloat16, cache=cache2)
    assert cache2.misses == 1
    assert cache2.hits == 1
    assert not wta["scale_bias_w"].is_inference()
    assert wta["adaln_bias_w"].data_ptr() == wtb["adaln_scale_w"].data_ptr() + wtb["adaln_scale_w"].numel() * 2


def test_cond_trans_wide_opt_in_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    # Wave 11: wide ConditionedTransitionBlock (C>=512) defaults ON; explicit =0 opts out.
    monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_WIDE", raising=False)
    monkeypatch.delenv("AFM_BG_COND_TRANS_WIDE", raising=False)

    mod_c768_on = ConditionedTransitionBlock(768, 768).eval()
    res_def = bg_plugin.patch_boltzgen_cond_trans(mod_c768_on)
    try:
        assert res_def.active
    finally:
        bg_plugin.unpatch_module(mod_c768_on)

    # C=128 remains enabled by default.
    mod_c128 = ConditionedTransitionBlock(128, 128).eval()
    res_128 = bg_plugin.patch_boltzgen_cond_trans(mod_c128)
    try:
        assert res_128.active
    finally:
        bg_plugin.unpatch_module(mod_c128)

    for env_name in ("AFM_BOLTZGEN_COND_TRANS_WIDE", "AFM_BG_COND_TRANS_WIDE"):
        monkeypatch.delenv("AFM_BOLTZGEN_COND_TRANS_WIDE", raising=False)
        monkeypatch.delenv("AFM_BG_COND_TRANS_WIDE", raising=False)
        monkeypatch.setenv(env_name, "0")
        mod_off = ConditionedTransitionBlock(768, 768).eval()
        orig_fwd = mod_off.forward
        res_off = bg_plugin.patch_boltzgen_cond_trans(mod_off)
        assert not res_off.active
        assert res_off.reason == "cond_trans_wide_disabled_by_default"
        assert mod_off.forward == orig_fwd
        monkeypatch.setenv(env_name, "1")
        mod_w = ConditionedTransitionBlock(768, 768).eval()
        res_on = bg_plugin.patch_boltzgen_cond_trans(mod_w)
        try:
            assert res_on.active
        finally:
            bg_plugin.unpatch_module(mod_w)


@pytest.mark.parametrize("B,L,chunk", [(5, 250, 250), (5, 400, 300), (5, 513, 300), (5, 1400, 2048)])
def test_scond_broadcast_b_indexing_matches_expanded(B: int, L: int, chunk: int) -> None:
    torch.manual_seed(3)
    C = 768
    a_in = torch.randn((B * L, C), dtype=torch.bfloat16)
    s_cond_1 = torch.randn((L, C), dtype=torch.bfloat16)
    s_cond_b = s_cond_1.repeat(B, 1)

    g_w = torch.randn((C, C), dtype=torch.bfloat16) * 0.02
    b_w = torch.randn((C, C), dtype=torch.bfloat16) * 0.02
    og_w = torch.randn((C, C), dtype=torch.bfloat16) * 0.02
    g_b = torch.randn((C,), dtype=torch.float32) * 0.05
    og_b = torch.randn((C,), dtype=torch.float32) * 0.05
    s_ln_s = torch.randn((C,), dtype=torch.float32).abs() + 0.5

    def _ln(x: torch.Tensor, gamma: torch.Tensor | None = None, eps: float = 1e-5) -> torch.Tensor:
        xf = x.float()
        mu = xf.mean(dim=-1, keepdim=True)
        var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + eps)
        if gamma is not None:
            y = y * gamma
        return y.to(torch.bfloat16)

    # Expanded reference [B*L, C].
    s_hat_b = _ln(s_cond_b, s_ln_s)
    g_b_full = (s_hat_b.float() @ g_w.float().T).to(torch.bfloat16)
    b_b_full = (s_hat_b.float() @ b_w.float().T).to(torch.bfloat16)
    og_b_full = (s_cond_b.float() @ og_w.float().T).to(torch.bfloat16)
    a_n_ref = (
        torch.sigmoid(g_b_full.float() + g_b) * _ln(a_in).float() + b_b_full.float()
    ).to(torch.bfloat16)
    y_ref = (
        a_in.float() + torch.sigmoid(og_b_full.float() + og_b) * a_n_ref.float()
    ).to(torch.bfloat16)

    # Broadcast [L, C] with chunked (t0 + tok) % L indexing matching pair_swiglu_tu.cu!
    s_hat_1 = _ln(s_cond_1, s_ln_s)
    g_1 = (s_hat_1.float() @ g_w.float().T).to(torch.bfloat16)
    b_1 = (s_hat_1.float() @ b_w.float().T).to(torch.bfloat16)
    og_1 = (s_cond_1.float() @ og_w.float().T).to(torch.bfloat16)

    y_bcast = torch.empty_like(a_in)
    for t0 in range(0, B * L, chunk):
        t_len = min(chunk, B * L - t0)
        cond_off = t0 % L
        idx = (torch.arange(t_len) + cond_off) % L
        a_n_c = (
            torch.sigmoid(g_1[idx].float() + g_b) * _ln(a_in[t0 : t0 + t_len]).float()
            + b_1[idx].float()
        ).to(torch.bfloat16)
        y_bcast[t0 : t0 + t_len] = (
            a_in[t0 : t0 + t_len].float()
            + torch.sigmoid(og_1[idx].float() + og_b) * a_n_c.float()
        ).to(torch.bfloat16)

    assert torch.equal(y_bcast, y_ref)


def test_license_capture_safety_and_static_contracts() -> None:
    forbidden_cuda = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaStreamSynchronize|getenv)\s*\("
    )
    for path in OWNED_FILES:
        text = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.2" in text, f"Missing SPDX license in {path}"
        if path.suffix in (".cuh", ".cu"):
            code_only = re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)
            if path.name == "diffusion_200step_tu.cu":
                m_env = re.search(r"inline bool df_tile_cache_env_enabled_once\(\) noexcept \{.*?\n\}", code_only, flags=re.S)
                assert m_env and "if (capturing) return true;" in code_only
                code_only = code_only.replace(m_env.group(0), "")
            hits = forbidden_cuda.findall(code_only)
            assert not hits, f"Forbidden call(s) {hits} in {path}"

    diff_cuh = (REPO_ROOT / "csrc/core/kernels/common/diffusion_200step.cuh").read_text(encoding="utf-8")
    diff_cu = (REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu").read_text(encoding="utf-8")
    ps_cuh = (REPO_ROOT / "csrc/core/kernels/common/pair_swiglu.cuh").read_text(encoding="utf-8")
    ps_cu = (REPO_ROOT / "csrc/core/kernels/common/pair_swiglu_tu.cu").read_text(encoding="utf-8")
    bg_cu = (REPO_ROOT / "csrc/core/kernels/common/boltzgen_ops_tu.cu").read_text(encoding="utf-8")

    # Backward-compatible public launcher signatures remain intact.
    for sig in (
        "int32_t pf_diff_multisample_apb_attn_launch(",
        "int32_t pf_diff_multisample_apb_attn_v2_launch(",
        "int32_t pf_diff_multisample_apb_attn_d48_bq32_db_launch(",
    ):
        assert sig in diff_cuh
    for sig in (
        "int32_t pf_gated_residual_launch(",
        "int32_t pf_gated_residual_v2_launch(",
        "int32_t pf_diff_adaln_cond_direct_launch(",
        "int32_t pf_diff_adaln_cond_direct_2site_launch(",
        "int32_t pf_diff_adaln_norm_modulate_launch(",
        "int32_t pf_diff_adaln_norm_modulate_v2_launch(",
        "int32_t pf_diff_outproj_gated_res_launch(",
        "int32_t pf_diff_outproj_gated_res_v2_launch(",
        "int32_t pf_diff_adaln_swiglu_cublas_launch(",
        "int32_t pf_diff_adaln_swiglu_cublas_v2_launch(",
    ):
        assert sig in ps_cuh

    # Anti-patterns: B==1 d48<1u> and 360<=L<=512 bq32_b5_10w untouched; no FP8/MXFP8 in diffusion attn.
    assert "diff_multisample_apb_attn_d48_kernel<1u, true>" in diff_cu
    assert "diff_multisample_apb_attn_d48_kernel<1u, false>" in diff_cu
    assert "return (B >= 5u) && (L >= 360u && L <= 512u) &&" in diff_cu
    assert "MXFP8" not in diff_cuh and "mxfp8" not in diff_cu

    # Grouped 2-site helper never assumes equal LayerNorm scales and uses raw s_cond for both og_w.
    assert "if (s_ln_scale_1 != s_ln_scale_0 || eps_1 != eps_0)" in ps_cu
    assert "Mi, C, num_tokens, C_s, s_cond, og_w_0, og_w_1, og_out_0, og_out_1" in ps_cu

    # BoltzGen CondTrans wide fused downproj+gated-res TC kernel + vectorized kernels present.
    assert "bg_downproj_gated_res_tc_kernel" in bg_cu
    assert "bg_adaln_dual_norm_vec_kernel" in bg_cu
    assert "bg_adaln_modulate_vec_kernel" in bg_cu
    assert "bg_gated_res_no_post_ln_vec_kernel" in bg_cu


def test_cpp_headers_and_constexpr_contracts_werror() -> None:
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No host C++ compiler available")

    src = r"""
#include <cstdint>
#include "diffusion_200step.cuh"
#include "pair_swiglu.cuh"
#include "boltzgen_ops.cuh"

using namespace ariax_formers::pf;

static_assert(kDiffD48Bq32B5DbMinL == 513u, "long-L threshold must be > 512");
static_assert(kDiffD48SmemBytesBq32B5DbBf16 == 65536u, "BF16 db SMEM must be 64 KiB");
static_assert(kDiffD48SmemBytesBq32B5DbE4m3 == 63488u, "E4M3 db SMEM must be 62 KiB");
static_assert(pf_diff_d48_bq32_b5_db_smem_bytes(false) == 65536u);
static_assert(pf_diff_d48_bq32_b5_db_smem_bytes(true) == 63488u);
static_assert(!pf_diff_use_d48_bq32_b5_db_long_l(1u, 1400u), "B=1 must not route to db B=5");
static_assert(!pf_diff_use_d48_bq32_b5_db_long_l(4u, 1400u), "B=4 must not route to db B=5");
static_assert(!pf_diff_use_d48_bq32_b5_db_long_l(5u, 384u), "L=384 must stay on static bq32_b5_10w");
static_assert(!pf_diff_use_d48_bq32_b5_db_long_l(5u, 512u), "L=512 must stay on static bq32_b5_10w");
static_assert(pf_diff_use_d48_bq32_b5_db_long_l(5u, 513u), "L>512 B=5 must route to db");
static_assert(pf_diff_use_d48_bq32_b5_db_long_l(5u, 1400u), "L=1400 B=5 must route to db");
static_assert(pf_diff_use_d48_bq32_b5_db_long_l(32u, 800u), "L=800 B=32 must route to db");
int main() { return 0; }
"""
    with tempfile.TemporaryDirectory() as tmp:
        cpp = Path(tmp) / "check_w7e.cpp"
        exe = Path(tmp) / "check_w7e"
        cpp.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [
                cxx,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(REPO_ROOT / "csrc/core/kernels/common"),
                str(cpp),
                "-o",
                str(exe),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Host -Werror compile failed:\n{proc.stderr}\n{proc.stdout}"
        assert subprocess.run([str(exe)], check=False).returncode == 0


def test_cuda_tus_syntax_typecheck_mock_headers_werror() -> None:
    """Compile all 3 modified .cu TUs under clang++ -std=c++20 -Wall -Wextra -Werror
    with a minimal CUDA/cuBLAS mock header shim to catch type, overload, signature,
    unused-parameter, or static_assert bugs when nvcc is not installed locally.
    """
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        pytest.skip("No host C++ compiler available")

    cuda_runtime_h = r"""
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __restrict__
#define __shared__
#define __align__(n) alignas(n)
#define __launch_bounds__(...)
inline size_t __cvta_generic_to_shared(const void*) { return 0; }
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint2 { unsigned int x, y; };
struct uint3 { unsigned int x, y, z; };
struct uint4 { unsigned int x, y, z, w; };
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a, b, c, d}; }
extern uint3 blockIdx, threadIdx;
extern dim3 gridDim, blockDim;
struct CUstream_st;
using cudaStream_t = CUstream_st*;
enum cudaError_t { cudaSuccess = 0, cudaErrorUnknown = 1 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaFuncAttribute { cudaFuncAttributeMaxDynamicSharedMemorySize = 8 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 188; return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F, cudaFuncAttribute, int) { return cudaSuccess; }
inline void __syncthreads() {}
inline void __syncwarp(unsigned = 0xffffffffu) {}
inline unsigned __ballot_sync(unsigned, int) { return 0xffffffffu; }
template <typename T> inline T __shfl_xor_sync(unsigned, T v, int) { return v; }
template <typename T> inline T __shfl_down_sync(unsigned, T v, int) { return v; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
"""
    cuda_bf16_h = r"""
#pragma once
#include <cstdint>
#include <cstring>
struct __nv_bfloat16 { uint16_t raw; };
inline float __bfloat162float(__nv_bfloat16 v) {
  uint32_t b = static_cast<uint32_t>(v.raw) << 16;
  float f; std::memcpy(&f, &b, 4); return f;
}
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t b; std::memcpy(&b, &f, 4);
  return {static_cast<uint16_t>(b >> 16)};
}
"""
    cublas_v2_h = r"""
#pragma once
#include "cuda_runtime.h"
struct cublasContext;
using cublasHandle_t = cublasContext*;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType { CUDA_R_16BF = 14, CUDA_R_32F = 0 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68, CUBLAS_COMPUTE_32F_PEDANTIC = 73 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType, int, const void*, cudaDataType, int,
    const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t) {
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
    const void*, const void*, cudaDataType, int, long long,
    const void*, cudaDataType, int, long long,
    const void*, void*, cudaDataType, int, long long,
    int, cublasComputeType_t, cublasGemmAlgo_t) {
  return CUBLAS_STATUS_SUCCESS;
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        (tmp_p / "cuda_runtime.h").write_text(cuda_runtime_h, encoding="utf-8")
        (tmp_p / "cuda_bf16.h").write_text(cuda_bf16_h, encoding="utf-8")
        (tmp_p / "cublas_v2.h").write_text(cublas_v2_h, encoding="utf-8")
        write_mock_cublaslt_header(tmp_p)

        for tu_name in ("diffusion_200step_tu.cu", "pair_swiglu_tu.cu", "boltzgen_ops_tu.cu"):
            tu_path = REPO_ROOT / "csrc/core/kernels/common" / tu_name
            # Rewrite kernel<<<grid, block, smem, stream>>>(args) into void-cast checks + call
            # so launch-config expressions and stream remain typechecked under host clang++.
            src = tu_path.read_text(encoding="utf-8")
            src_host = re.sub(
                r"(\b[A-Za-z_]\w*(?:<[^;]*?>)?)\s*<<<(.+?)>>>\s*\(",
                lambda m: (
                    "".join(f"(void)({p.strip()}); " for p in m.group(2).split(",") if p.strip())
                    + f"{m.group(1)}("
                ),
                src,
                flags=re.DOTALL,
            )
            stub_cpp = tmp_p / f"{tu_name}.cpp"
            stub_cpp.write_text(src_host, encoding="utf-8")
            proc = subprocess.run(
                [
                    cxx,
                    "-std=c++20",
                    "-DTC2_HAS_CUDA=1",
                    "-D__CUDACC__=1",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unused-function",
                    "-fsyntax-only",
                    "-I",
                    str(tmp_p),
                    "-I",
                    str(REPO_ROOT / "csrc/core/kernels/common"),
                    str(stub_cpp),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"{tu_name} -Werror mock-CUDA typecheck failed:\n{proc.stderr}"
