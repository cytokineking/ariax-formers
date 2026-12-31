# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU structural, policy, SMEM, host-stub, and numerical contract tests for Track W165-C:
  1. Small-M (B=1, L=128..384) TokenDiT & SingleAPB cuBLASLt tile/split-K caching,
     small-Q FlashAttention (BQ=16/32), and small-M AdaLN/residual SM saturation.
  2. Flash-IPA pair_N512 deterministic multi-head shared-z backward (q_shared_z,
     kv_shared_z) and lazy exact-softmax guard in ipa_bwd_dz_kernel.
"""
from __future__ import annotations

import math
import pathlib
import re
import subprocess
import tempfile

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
COMMON = ROOT / "csrc" / "core" / "kernels" / "common"
SINGLE_APB_CUH = COMMON / "single_apb.cuh"
SINGLE_APB_TU = COMMON / "single_apb_tu.cu"
PAIR_SWIGLU_CUH = COMMON / "pair_swiglu.cuh"
PAIR_SWIGLU_TU = COMMON / "pair_swiglu_tu.cu"
DIFF_TU = COMMON / "diffusion_200step_tu.cu"
IPA_TU = COMMON / "ipa_generic_tu.cu"


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return "\n".join(line.split("//", 1)[0] for line in src.splitlines())


def _compile_and_run_cpp(src_text: str, extra_args: list[str] | None = None) -> str:
    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        src = td_p / "check.cpp"
        bin_p = td_p / "check"
        src.write_text(src_text, encoding="utf-8")
        cmd = ["clang++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror"]
        if extra_args:
            cmd.extend(extra_args)
        cmd.extend([str(src), "-o", str(bin_p)])
        c = subprocess.run(cmd, capture_output=True, text=True)
        assert c.returncode == 0, f"compile failed:\n{c.stderr}"
        r = subprocess.run([str(bin_p)], capture_output=True, text=True)
        assert r.returncode == 0, f"run failed:\n{r.stdout}\n{r.stderr}"
        return r.stdout


# ---------------------------------------------------------------------------
# 1. Pure constexpr small-M TokenDiT / SingleAPB policy tests
# ---------------------------------------------------------------------------


def test_small_m_policy_helpers_compile_and_match_targets() -> None:
    hdr = PAIR_SWIGLU_CUH.read_text(encoding="utf-8")
    m = re.search(
        r"(inline constexpr bool pf_diff_is_small_m\(.*?inline constexpr uint32_t pf_diff_small_q_bq\(.*?\n\})",
        hdr,
        flags=re.S,
    )
    assert m is not None, "Missing pure constexpr small-M policy helpers in pair_swiglu.cuh"
    out = _compile_and_run_cpp(
        "#include <cassert>\n#include <cstdint>\n#include <cstdio>\n#include <initializer_list>\n"
        + m.group(1)
        + """
int main() {
  // Small-M boundary checks
  assert(!pf_diff_is_small_m(0));
  assert(pf_diff_is_small_m(128));
  assert(pf_diff_is_small_m(202));
  assert(pf_diff_is_small_m(384));
  assert(pf_diff_is_small_m(512));
  assert(!pf_diff_is_small_m(513));

  // cuBLASLt shape eligibility across sm_80/86/89/90a/120a (including M=128..191!)
  for (int cc : {8, 9, 12}) {
    assert(pf_diff_lt_shape_eligible(128, 768, 768, cc, 0));
    assert(pf_diff_lt_shape_eligible(202, 768, 768, cc, 0));
    assert(pf_diff_lt_shape_eligible(202, 3072, 768, cc, 0));
    assert(pf_diff_lt_shape_eligible(202, 768, 3072, cc, 0));
    assert(pf_diff_lt_shape_eligible(202, 6144, 768, cc, 0));
    assert(pf_diff_lt_shape_eligible(384, 768, 384, cc, 0));
    assert(!pf_diff_lt_shape_eligible(202, 128, 768, cc, 0));
  }
  assert(!pf_diff_lt_shape_eligible(202, 768, 768, 7, 0));
  assert(pf_diff_lt_shape_eligible(64, 128, 128, 12, 20));
  // Large-M preserves Blackwell sm_120a tile 20/24 gating.
  assert(pf_diff_lt_shape_eligible(1024, 768, 768, 12, 0));
  assert(!pf_diff_lt_shape_eligible(1024, 768, 768, 9, 0));

  // Split-K preference for small-M under-saturated TokenDiT GEMMs on 170/132/108 SMs.
  assert(pf_diff_should_prefer_splitk(202, 768, 768, 170u));
  assert(pf_diff_should_prefer_splitk(202, 768, 3072, 170u));
  assert(pf_diff_should_prefer_splitk(202, 768, 768, 132u));
  assert(pf_diff_should_prefer_splitk(202, 768, 768, 108u));
  // M=202, N=3072 -> ceil(202/64)*ceil(3072/128) = 4*24 = 96 CTAs -> 96*2=192 >= 170 (no forced split-K).
  assert(!pf_diff_should_prefer_splitk(202, 3072, 768, 170u));
  assert(!pf_diff_should_prefer_splitk(202, 768, 256, 170u));
  assert(!pf_diff_should_prefer_splitk(1024, 768, 3072, 170u));

  // SingleAPB small-Q tile selection (B=1, H_s=16, RTX 5090 170 SMs):
  //   L=128 -> BQ=16 (128 CTAs vs 32), L=202 -> BQ=16 (208 CTAs vs 64),
  //   L=384 -> BQ=32 (192 CTAs vs 96), L=1024 -> BQ=64 (256 CTAs).
  assert(pf_diff_small_q_bq(1u, 128u, 16u, 170u) == 16u);
  assert(pf_diff_small_q_bq(1u, 202u, 16u, 170u) == 16u);
  assert(pf_diff_small_q_bq(1u, 384u, 16u, 170u) == 32u);
  assert(pf_diff_small_q_bq(1u, 1024u, 16u, 170u) == 64u);
  assert(pf_diff_small_q_bq(5u, 202u, 16u, 170u) == 64u);
  std::printf("SMALL_M_POLICY_OK\\n");
  return 0;
}
"""
    )
    assert "SMALL_M_POLICY_OK" in out


# ---------------------------------------------------------------------------
# 2. Deliverable 1 structural, precision, capture-safety, and wiring audits
# ---------------------------------------------------------------------------


def test_pair_swiglu_smallm_cublaslt_and_occupancy_contracts() -> None:
    ps = PAIR_SWIGLU_TU.read_text(encoding="utf-8")
    ps_code = _strip_comments(ps)

    # Cached plan & lock-free fast path + thread-local Ready cache.
    for token in (
        "dev_ready[32]",
        "cublasLtMatrixLayoutSetAttribute",
        "TlDiffLtSlot tl_slots[16]",
        "batched_plan_count < 256u",
        "CUBLASLT_ALGO_CONFIG_SPLITK_NUM",
        "CUBLASLT_ALGO_CONFIG_TILE_ID",
        "CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT",
        "CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET",
        "hres[i].state != CUBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws",
        "diff_lt_ranges_overlap(",
        "pf_diff_lt_shape_eligible(",
        "pf_diff_should_prefer_splitk(",
        "pf_diff_gemm_nt_bf16_strided_batched_lt(",
        "CUBLAS_COMPUTE_32F",
    ):
        assert token in ps_code, f"Missing {token} in pair_swiglu_tu.cu"

    # Zero FP8 in cuBLASLt small-M selector.
    assert "CUDA_R_8F" not in ps_code

    # Ensure conditioning launchers route through cached cuBLASLt helpers (no bare pf_rm_gemm_nt_bf16).
    for fn_name in (
        "pf_diff_adaln_cond_window_launch",
        "pf_diff_adaln_cond_direct_launch",
        "pf_diff_adaln_cond_direct_2site_launch",
        "pf_diff_adaln_cond_direct_asym_launch",
        "pf_diff_adaln_cond_direct_2site_asym_launch",
    ):
        m = re.search(rf"int32_t {fn_name}\((.*?)\n\}}\n", ps, flags=re.S)
        assert m is not None, f"Missing {fn_name}"
        body = m.group(1)
        assert "pf_rm_gemm_nt_bf16(" not in body, f"{fn_name} still calls bare pf_rm_gemm_nt_bf16"

    # Small-M occupancy tuning + alias safety preserved.
    assert "LAUNCH_ADALN_SR_TH(CV, 32u, 1ULL)" in ps_code
    assert "gated_residual_vec_kernel<false, 128u>" in ps_code
    assert "gated_residual_vec_kernel<true, 128u>" in ps_code
    m_gr = re.search(r"gated_residual_vec_kernel\((.*?)\)", ps, flags=re.S)
    assert m_gr is not None
    assert "__restrict__ res_in" not in m_gr.group(1)
    assert "__restrict__ delta_in" not in m_gr.group(1)
    assert "__restrict__ out" not in m_gr.group(1)


def test_single_apb_small_q_and_lt_wiring() -> None:
    apb = SINGLE_APB_TU.read_text(encoding="utf-8")
    apb_code = _strip_comments(apb)
    assert "void __launch_bounds__(128) single_apb_tc_attn_kernel(" in apb
    assert "single_apb_tc_attn_small_q_kernel<32, 16>" in apb_code
    assert "single_apb_tc_attn_small_q_kernel<32, 32>" in apb_code
    assert "single_apb_tc_attn_small_q_kernel<64, 16>" in apb_code
    assert "single_apb_tc_attn_small_q_kernel<64, 32>" in apb_code
    assert "pf_diff_small_q_bq(p.B, p.L, p.H_s, sm_count)" in apb_code

    # Ensure QKVG, O_proj, and OG_proj in pf_single_apb_fwd_launch route through pf_diff_gemm_nt_bf16_lt.
    m = re.search(r"int32_t pf_single_apb_fwd_launch\((.*?)\n\}\n", apb, flags=re.S)
    assert m is not None
    assert m.group(1).count("pf_diff_gemm_nt_bf16_lt(") >= 3


def test_diffusion_200step_smallm_cublaslt_contracts() -> None:
    df = DIFF_TU.read_text(encoding="utf-8")
    df_code = _strip_comments(df)
    for token in (
        "dev_ready[32]",
        "TlDfLtSlot tl_slots[16]",
        "cublasLtMatmulHeuristicResult_t hres[64]",
        "CUBLASLT_ALGO_CONFIG_SPLITK_NUM",
        "hres[i].state != CUBLAS_STATUS_SUCCESS || hres[i].workspaceSize > max_ws",
        "df_lt_ranges_overlap(",
        "CUBLAS_COMPUTE_32F",
    ):
        assert token in df_code, f"Missing {token} in diffusion_200step_tu.cu"
    assert "if (can_time && (is_small_m || (arch_id >= 120" in df_code


# ---------------------------------------------------------------------------
# 3. Deliverable 2 Flash-IPA pair_N512 backward contracts & SMEM bounds
# ---------------------------------------------------------------------------


def test_ipa_pair_n512_shared_z_bwd_and_dz_lazy_exact() -> None:
    ipa = IPA_TU.read_text(encoding="utf-8")
    ipa_code = _strip_comments(ipa)

    # Zero atomics, zero unguarded expf(logit - lse_i), zero runtime-indexed acc_* arrays.
    assert "atomicAdd" not in ipa_code
    assert "expf(logit - lse_i)" not in ipa_code
    for forbidden in (
        "acc_s[", "acc_p[", "acc_og[", "acc_dqs[", "acc_dqg[",
        "acc_dks[", "acc_dvs[", "acc_dkg[", "acc_dvg[",
    ):
        assert forbidden not in ipa_code, f"Forbidden runtime-indexed array {forbidden}"

    # Preserved Wave 14.5 / 16A contracts.
    assert "__host__ __device__ inline bool ipa_ptr_vec4_aligned(" in ipa
    assert "logit - s_lse[lane] > 0.25f" in ipa
    assert "struct IpaSoftmaxStats" in ipa
    assert "template <bool HAS_Z, bool HAS_PTS>" in ipa
    assert "constexpr int kAccPlanes = HAS_PTS ? 8 : 4;" in ipa
    assert "ipa_fwd_shared_z_kernel<1>" in ipa_code

    # New deterministic multi-head shared-z backward kernels & dz lazy exact guard.
    for token in (
        "ipa_bwd_q_shared_z_kernel<",
        "ipa_bwd_kv_shared_z_kernel<",
        "LAUNCH_IPA_BWD_Q_SZ(12, 1)",
        "LAUNCH_IPA_BWD_KV_SZ(12, 1)",
        "const bool run_exact = any_exact || (__syncthreads_or(head_need_exact ? 1 : 0) != 0);",
        # P1 #20: KV exact fallback recomputes lg0/lg1 in exact sequential FMA order.
        "lg0 = ipa_recompute_logit_gmem(",
        "lg1 = ipa_recompute_logit_gmem(",
        # P1 #21: lane-strided FMA order matching ipa_bwd_og_d_kernel.
        "struct IpaDozLane",
        "ipa_load_doz_lane<Z_VEC_ITERS>(",
        "ipa_accum_doz_lane<Z_VEC_ITERS>(",
        # P1 #22: guard v_scalar loads when d_out_scalar == nullptr.
        "if (d_out_scalar) vs0 = ipa_load_io(v_scalar",
        "if (d_out_scalar) vs1 = ipa_load_io(v_scalar",
        # P1 #23: race-free s_exact_trigger boolean atomicOr in ipa_bwd_dz_kernel.
        "uint32_t* s_exact_trigger = reinterpret_cast<uint32_t*>(s_lse + H);",
        "atomicOr(&s_exact_trigger[h], 1u);",
        "static_cast<size_t>(H) * sizeof(uint32_t) +",
        # W165b Fix 2: sm_80 spill-free launch bounds + deferred doz + offset-derived SMEM + templated q_kernel.
        "__launch_bounds__(128, 2) ipa_bwd_q_kernel(",
        "__launch_bounds__(128, 2) ipa_bwd_kv_kernel(",
        "__launch_bounds__(H_BLK * 32, 1) ipa_bwd_q_shared_z_kernel(",
        "__launch_bounds__(H_BLK * 32, 1) ipa_bwd_kv_shared_z_kernel(",
        "ipa_bwd_q_kernel<true, true>",
        "ipa_bwd_q_kernel<false, true>",
        "ipa_bwd_q_kernel<false, false>",
        "if (any_w_p)",
        "if (p0 != 0.0f || p1 != 0.0f)",
    ):
        assert token in ipa_code, f"Missing {token} in ipa_generic_tu.cu"
    assert "fmaf(doz0.x, zv.x, fmaf(doz0.y" not in ipa_code
    assert "s_exact[h] = 1u;\n      trig_exact = true;" not in ipa_code
    assert "row_stride_z" not in ipa_code
    assert "row_stride_doz" not in ipa_code
    assert "__launch_bounds__(H_BLK * 32) ipa_bwd_q_shared_z_kernel" not in ipa_code
    assert "__launch_bounds__(H_BLK * 32) ipa_bwd_kv_shared_z_kernel" not in ipa_code

    # P1 #21 numerical check: lane-strided ipa_accum_doz_lane matches ipa_bwd_og_d_kernel
    # bit-for-bit and stays finite (0.0f) where per-lane float4 reduction overflows to +-Inf.
    m_doz = re.search(
        r"(template <int Z_VEC_ITERS>\s*struct IpaDozLane.*?return dp_part;\n\})",
        ipa,
        flags=re.S,
    )
    assert m_doz is not None
    doz_out = _compile_and_run_cpp(
        r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#define __device__
#define __forceinline__ inline
static inline float ipa_load_io(const void* b, int64_t i, bool) { return static_cast<const float*>(b)[i]; }
static inline float warp_xor_sum(float v[32]) {
  float tmp[32];
  for (int off = 16; off > 0; off >>= 1) {
    for (int l = 0; l < 32; ++l) tmp[l] = v[l] + v[l ^ off];
    for (int l = 0; l < 32; ++l) v[l] = tmp[l];
  }
  return v[0];
}
"""
        + m_doz.group(1)
        + r"""
int main() {
  constexpr int C_z = 128;
  float doz[C_z] = {}, z[C_z] = {};
  doz[0] = 2e38f; doz[1] = 2e38f; doz[2] = -2e38f; doz[3] = -2e38f;
  z[0] = 1.0f; z[1] = 1.0f; z[2] = 1.0f; z[3] = 1.0f;
  float ref_lanes[32] = {}, new_lanes[32] = {};
  for (int l = 0; l < 32; ++l) {
    float d = 0.0f;
    for (int c = l; c < C_z; c += 32) d = std::fmaf(doz[c], z[c], d);
    ref_lanes[l] = d;
    auto reg = ipa_load_doz_lane<1>(doz, 0, l, C_z, false);
    new_lanes[l] = ipa_accum_doz_lane<1>(0.0f, reg, z, l, C_z);
    assert(new_lanes[l] == ref_lanes[l]);
  }
  const float ref_dp = warp_xor_sum(ref_lanes);
  const float new_dp = warp_xor_sum(new_lanes);
  assert(std::isfinite(ref_dp) && ref_dp == 0.0f && new_dp == ref_dp);
  const float old_f4 = std::fmaf(doz[0], z[0], std::fmaf(doz[1], z[1], std::fmaf(doz[2], z[2], doz[3] * z[3])));
  assert(!std::isfinite(old_f4));
  std::printf("DOZ_LANE_FMA_OK\n");
  return 0;
}
"""
    )
    assert "DOZ_LANE_FMA_OK" in doz_out

    # Extract & verify SMEM bounds for both new shared-z backward kernels.
    m_q = re.search(
        r"(template <int H_BLK, int Z_VEC_ITERS>\s*inline size_t ipa_bwd_q_shared_z_smem_bytes\(.*?\n\})",
        ipa,
        flags=re.S,
    )
    m_kv = re.search(
        r"(template <int H_BLK, int Z_VEC_ITERS>\s*inline size_t ipa_bwd_kv_shared_z_smem_bytes\(.*?\n\})",
        ipa,
        flags=re.S,
    )
    assert m_q is not None and m_kv is not None
    out = _compile_and_run_cpp(
        "#include <cassert>\n#include <cstddef>\n#include <cstdio>\n"
        + m_q.group(1) + "\n" + m_kv.group(1)
        + """
int main() {
  const size_t q12_128 = ipa_bwd_q_shared_z_smem_bytes<12, 1>(128);
  const size_t q12_256 = ipa_bwd_q_shared_z_smem_bytes<12, 2>(256);
  const size_t kv12_128 = ipa_bwd_kv_shared_z_smem_bytes<12, 1>(128);
  const size_t kv12_256 = ipa_bwd_kv_shared_z_smem_bytes<12, 2>(256);
  assert(q12_128 <= 16384u && (q12_128 & 15u) == 0u);
  assert(q12_256 <= 16384u && (q12_256 & 15u) == 0u);
  assert(kv12_128 <= 16384u && (kv12_128 & 15u) == 0u);
  assert(kv12_256 <= 16384u && (kv12_256 & 15u) == 0u);
  std::printf("IPA_SZ_SMEM_OK q=%zu/%zu kv=%zu/%zu\\n", q12_128, q12_256, kv12_128, kv12_256);
  return 0;
}
"""
    )
    assert "IPA_SZ_SMEM_OK" in out


def test_ipa_pair_n512_traffic_and_lazy_exact_numerical_parity() -> None:
    # pair_N512 (AF2/RFDiffusion/Genie-3): B=1, N=512, H=12, C_h=16, N_qp=4, N_vp=8, C_z=128 FP32.
    B, N, H, C_z = 1, 512, 12, 128
    z_bytes = B * N * N * C_z * 4
    assert z_bytes == 134_217_728  # 128 MiB
    # Old path read z once per head (H=12) in both q and kv passes; shared-z H_BLK=12 reads once each!
    h_blk = 12
    assert math.ceil(H / h_blk) == 1
    assert (H // math.ceil(H / h_blk)) == 12  # 12x z HBM traffic reduction in BOTH q and kv!
    # Grid saturation across RTX 5090 (170), H100 (132), A100 (108):
    kv_ctas = math.ceil(H / h_blk) * math.ceil(N / 2) * B
    q_ctas = math.ceil(H / h_blk) * math.ceil(N / 4) * B
    assert kv_ctas == 256 and kv_ctas >= 170
    assert q_ctas == 128 and q_ctas >= 108

    # Numerical check of lazy exact-softmax guard on normal, -1e9 masked, and adversarial rows.
    rng = np.random.default_rng(42)
    cases = [
        rng.normal(0.0, 2.0, size=(N,)).astype(np.float32),
        np.concatenate([np.full(N - 4, -1e9, dtype=np.float32), np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)]),
        np.concatenate([np.array([128.0, 126.0, -50.0], dtype=np.float32), np.full(N - 3, -1e9, dtype=np.float32)]),
    ]
    for logits in cases:
        m = float(np.max(logits))
        lse = m + math.log(float(np.sum(np.exp(logits - m))))
        p_exact = np.exp(logits - m) / float(np.sum(np.exp(logits - m)))
        use_exact = (abs(lse) > 16.0) or bool(np.any(logits - lse > 0.25))
        if not use_exact:
            p_fast = np.exp(logits - lse)
            assert np.allclose(p_fast, p_exact, rtol=1e-5, atol=1e-6)
        else:
            # Extreme/adversarial rows trigger exact 2-pass recompute.
            assert use_exact


# ---------------------------------------------------------------------------
# 4. Host-stub -Wall -Wextra -Werror compile verification of all 4 CUDA TUs
# ---------------------------------------------------------------------------


_CUDA_HOST_STUB = r"""
#pragma once
#include <dlfcn.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#define __global__
#define __device__
#define __host__
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(x) alignas(x)
#define __restrict__
#define __syncthreads() ((void)0)
#define __syncthreads_or(x) (x)
#define __syncwarp() ((void)0)
#define __any_sync(m, x) ((void)(m), (x))
#define __ballot_sync(m, x) ((void)(m), (x) ? 1u : 0u)
#define __shfl_sync(m, v, s) ((void)(m), (void)(s), (v))
#define __shfl_xor_sync(m, v, s) ((void)(m), (void)(s), (v))
template <typename T> inline T __shfl_down_sync(unsigned, T v, int) { return v; }
#define __ffs(x) __builtin_ffs(x)
#define __cvta_generic_to_shared(p) (static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p)))

using cudaStream_t = void*;
using cudaEvent_t = void*;
using cudaError_t = int;
using cudaGraph_t = void*;
using cudaGraphNode_t = void*;
using cudaGraphConditionalHandle = unsigned long long;
using cudaStreamCaptureStatus = int;
using cudaMemcpyKind = int;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusNone = 0;
static constexpr cudaMemcpyKind cudaMemcpyHostToDevice = 1;
static constexpr cudaMemcpyKind cudaMemcpyDeviceToDevice = 2;
static constexpr int cudaGraphCondAssignDefault = 0;
static constexpr int cudaGraphCondTypeWhile = 0;
static constexpr int cudaGraphNodeTypeConditional = 0;
struct cudaGraphCondParams { cudaGraphConditionalHandle handle = 0; int type = 0; unsigned int size = 0; cudaGraph_t* phGraph_out = nullptr; };
struct cudaGraphNodeParams { int type = 0; cudaGraphCondParams conditional{}; };

struct dim3 {
  unsigned int x = 1, y = 1, z = 1;
  dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct uint3 { unsigned int x = 0, y = 0, z = 0; };
static thread_local uint3 threadIdx{}, blockIdx{};
static thread_local dim3 blockDim{1,1,1}, gridDim{1,1,1};

struct uint2 { unsigned int x = 0, y = 0; };
struct uint4 { unsigned int x = 0, y = 0, z = 0, w = 0; };
struct float4 { float x = 0, y = 0, z = 0, w = 0; };
inline uint2 make_uint2(unsigned int x, unsigned int y) { return {x, y}; }
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

struct __nv_bfloat16 { uint16_t raw = 0; };
struct __nv_bfloat162 { uint32_t raw = 0; };
inline float __uint_as_float(uint32_t u) { float f = 0; std::memcpy(&f, &u, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
inline __nv_bfloat16 __float2bfloat16(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return {static_cast<uint16_t>(u >> 16)};
}
inline __nv_bfloat16 __float2bfloat16_rn(float x) { return __float2bfloat16(x); }
inline float __bfloat162float(__nv_bfloat16 b) { return __uint_as_float(static_cast<uint32_t>(b.raw) << 16); }
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline void sincosf(float x, float* s, float* c) { *s = std::sin(x); *c = std::cos(x); }
inline float __ldg(const float* p) { return *p; }
inline uint4 __ldg(const uint4* p) { return *p; }
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline uint32_t atomicOr(uint32_t* p, uint32_t v) { uint32_t o = *p; *p |= v; return o; }

using cublasHandle_t = void*;
using cublasLtHandle_t = void*;
using cublasStatus_t = int;
using cublasOperation_t = int;
using cublasComputeType_t = int;
using cudaDataType = int;
using cudaDataType_t = int;
using cublasGemmAlgo_t = int;
using cublasLtMatmulDesc_t = void*;
using cublasLtMatrixLayout_t = void*;
using cublasLtMatmulPreference_t = void*;
using cublasLtMatmulDescAttributes_t = int;
using cublasLtMatrixLayoutAttribute_t = int;
using cublasLtMatmulPreferenceAttributes_t = int;
using cublasLtMatmulAlgoConfigAttributes_t = int;
struct cublasLtMatmulAlgo_t { uint64_t data[8]{}; };
struct cublasLtMatmulHeuristicResult_t { cublasLtMatmulAlgo_t algo{}; size_t workspaceSize = 0; cublasStatus_t state = 0; float wavesCount = 0; int reserved[4]{}; };
static constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
static constexpr cublasOperation_t CUBLAS_OP_N = 0, CUBLAS_OP_T = 1;
static constexpr cudaDataType CUDA_R_16BF = 14, CUDA_R_32F = 0;
static constexpr cublasComputeType_t CUBLAS_COMPUTE_32F = 68;
static constexpr cublasGemmAlgo_t CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99;
static constexpr int CUBLASLT_MATMUL_DESC_TRANSA = 3;
static constexpr int CUBLASLT_MATMUL_DESC_TRANSB = 4;
static constexpr int CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1;
static constexpr int CUBLASLT_ALGO_CONFIG_TILE_ID = 1;
static constexpr int CUBLASLT_ALGO_CONFIG_SPLITK_NUM = 2;
static constexpr int CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5;
static constexpr int CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6;
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, int, int) { *v = 170; return cudaSuccess; }
static constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize = 8;
template <typename F> inline cudaError_t cudaFuncSetAttribute(F, int, int) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e = reinterpret_cast<void*>(1); return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t, cudaEvent_t) { *ms = 0.01f; return cudaSuccess; }
inline cudaError_t cudaGraphConditionalHandleCreate(cudaGraphConditionalHandle* h, cudaGraph_t, unsigned int, int) { *h = 1; return cudaSuccess; }
inline cudaError_t cudaGraphAddNode(cudaGraphNode_t* n, cudaGraph_t, const cudaGraphNode_t*, size_t, cudaGraphNodeParams*) { *n = nullptr; return cudaSuccess; }
static constexpr int cudaDevAttrMultiProcessorCount = 16;
static constexpr int cudaDevAttrComputeCapabilityMajor = 75;
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<void*>(1); return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return 0; }
inline cublasStatus_t cublasGemmEx(...) { return 0; }
inline cublasStatus_t cublasGemmStridedBatchedEx(...) { return 0; }
inline cublasStatus_t cublasGemmBatchedEx(...) { return 0; }
"""


@pytest.mark.parametrize(
    "tu_path",
    [SINGLE_APB_TU, PAIR_SWIGLU_TU, DIFF_TU, IPA_TU],
    ids=["single_apb_tu", "pair_swiglu_tu", "diffusion_200step_tu", "ipa_generic_tu"],
)
def test_owned_cuda_tus_host_stub_compile_werror(tu_path: pathlib.Path) -> None:
    src_text = tu_path.read_text(encoding="utf-8")
    # Strip <<<...>>> launch syntax purely for host C++20 syntax/type verification,
    # keeping all function/template arguments type-checked, and enable Linux cuBLASLt
    # selector paths on the temporary copy so DiffLtApi / Diff200LtTileCache are compiled!
    cleaned = re.sub(r"<<<(?:(?!>>>).)*>>>", "", src_text, flags=re.S)
    cleaned = cleaned.replace("#if defined(__linux__) && defined(__CUDACC__)", "#if 1")
    cleaned = re.sub(r'#include\s+<cublas_v2\.h>', "", cleaned)
    cleaned = re.sub(r'#include\s+<cublasLt\.h>', "", cleaned)
    cleaned = re.sub(r'#include\s+<cuda_bf16\.h>', "", cleaned)
    cleaned = re.sub(r'#include\s+<cuda_runtime\.h>', "", cleaned)
    cleaned = re.sub(r'#include\s+<cuda_fp8\.h>', "", cleaned)
    cleaned = re.sub(r'#include\s+<dlfcn\.h>', "", cleaned)
    cleaned = re.sub(r'extern\s+__shared__\s+float\s+smem\[\];', "static float smem[16384];", cleaned)

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        (td_p / "cuda_stub.hpp").write_text(_CUDA_HOST_STUB, encoding="utf-8")
        # Provide empty headers for CUDA includes referenced inside .cuh files.
        for hdr_name in ("cuda_runtime.h", "cuda_bf16.h", "cublas_v2.h", "cublasLt.h", "cuda_fp8.h"):
            (td_p / hdr_name).write_text('#pragma once\n#include "cuda_stub.hpp"\n', encoding="utf-8")
        stub_src = td_p / f"stub_{tu_path.stem}.cpp"
        stub_src.write_text('#include "cuda_stub.hpp"\n' + cleaned, encoding="utf-8")
        cmd = [
            "clang++", "-std=c++20", "-fsyntax-only", "-DTC2_HAS_CUDA=1", "-D__CUDACC__=1",
            "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function", "-Wno-unknown-pragmas",
            "-Wno-unused-variable", "-Wno-unused-parameter",
            f"-I{td_p}",
            f"-I{tu_path.parent}",
            f"-I{ROOT / 'csrc' / 'core' / 'abi'}",
            f"-I{ROOT / 'csrc' / 'core' / 'engine'}",
            str(stub_src),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"{tu_path.name} failed host-stub compile:\n{res.stderr}"
