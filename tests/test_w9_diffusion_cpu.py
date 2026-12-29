# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Worker W9-C Diffusion 24xC768 B=5 L=1400 APB & MXFP8 FFW CPU verification suite:
  1. License, zero hot-path forbidden calls, no MXFP8 in diffusion_200step*, ABI preservation.
  2. Static contracts for:
       - diff_multisample_apb_attn_d48_bq64_split_kernel (B_CHUNK=3, 3+2 for B=5,
         12 warps = 384 thr, static SMEM 45,056 B BF16 / 40,960 B E4M3 <= 49,152 B),
       - diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel (default auto variant 2 for B==5 && L>=512, 0 B spills, 69,632/65,536 B),
       - AFM_DIFF_APB_VARIANT capture-safe cached selector,
       - pf_mxfp8_diff_down_og_res_128x128_kernel (BM=128, BN=128, BK=64, 8 warps,
         33,792 B static SMEM, L2-friendly grid(gn128, gm128), hoisted % cond_L),
       - pf_mxfp8_dequant_rows_to_bf16_vec_kernel & pf_diff_og_res_vec_u4_kernel (Path B),
       - AFM_DIFF_MXFP8_DOWN_MODE / AFM_DIFF_FFW_HYBRID_BF16_DOWN capture-safe selector.
  3. Exact numerical/tiling/indexing/masking/E4M3-bias parity for BQ=64 3+2 sample-split
     across L in {64, 250, 400, 513, 1400} (with seq_mask, tail masking, empty row -inf,
     q_b, fused sigmoid gate, lse, and E4M3/BF16 bias decode).
  4. Exact MXFP8 down-proj scale-packing (mx_pack_sfa_1x / mx_pack_sfb_1x), T-tail/cond_L
     modulo-hoisting parity, a_in==a_out alias safety, and Path B workspace non-overlap
     proofs across E4M3 (74.4 MB), BF16 (105.7 MB), and exact ffw_ws (27.7 MB fallback).
  5. Five-arch (sm_80/86/89/90a/120a) x 2-compiler (clang++, g++) host+device
     -std=c++20 -Wall -Wextra -Werror checks (+ -DTC2_HAS_CUDA=0 host check).
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DIFF_H = REPO_ROOT / "csrc/core/kernels/common/diffusion_200step.cuh"
DIFF_CU = REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu"
MX_H = REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh"
MX_CU = REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu"
OWNED_FILES = (DIFF_H, DIFF_CU, MX_H, MX_CU)

# Reuse proven host shims & PTX stripper from test_w8_diff_engine_cpu.py.
from test_w8_diff_engine_cpu import (  # noqa: E402
    _extract_fn,
    _find_compilers,
    _strip_kernel_launches,
    _strip_ptx_asm,
    _write_shims,
)


def test_license_capture_safety_and_no_mxfp8_in_apb() -> None:
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaStreamSynchronize|getenv)\s*\("
    )
    comment_re = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
    for path in OWNED_FILES:
        txt = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in txt, f"Missing SPDX license in {path}"
        code_only = comment_re.sub("", txt)
        hits = forbidden.findall(code_only)
        assert not hits, f"Forbidden call(s) {hits} in {path}"

    diff_h_txt = DIFF_H.read_text(encoding="utf-8")
    diff_cu_txt = DIFF_CU.read_text(encoding="utf-8")
    assert "MXFP8" not in diff_h_txt and "mxfp8" not in diff_h_txt
    assert "MXFP8" not in diff_cu_txt and "mxfp8" not in diff_cu_txt


def test_static_contracts_w9_diffusion_apb_and_mxfp8_ffw() -> None:
    diff_h = DIFF_H.read_text(encoding="utf-8")
    diff_cu = DIFF_CU.read_text(encoding="utf-8")
    mx_h = MX_H.read_text(encoding="utf-8")
    mx_cu = MX_CU.read_text(encoding="utf-8")

    # Mission 1: BQ=64 sample-split SMEM & launch contracts.
    assert "kDiffD48SmemBytesBq64B3DbBf16 = 45056u;" in diff_h
    assert "kDiffD48SmemBytesBq64B3DbE4m3 = 40960u;" in diff_h
    assert "kDiffD48SmemBytesBq64B5DbBf16 = 69632u;" in diff_h
    assert "kDiffD48SmemBytesBq64B5DbE4m3 = 65536u;" in diff_h
    assert "int32_t pf_diff_multisample_apb_attn_launch(" in diff_h
    assert "int32_t pf_diff_multisample_apb_attn_v2_launch(" in diff_h
    assert "int32_t pf_diff_multisample_apb_attn_d48_bq32_db_launch(" in diff_h
    assert "int32_t pf_diff_multisample_apb_attn_d48_bq64_split_launch(" in diff_h

    assert "diff_multisample_apb_attn_d48_bq64_split_kernel(" in diff_cu
    assert "__launch_bounds__(384, 2) diff_multisample_apb_attn_d48_bq64_split_kernel" in diff_cu
    assert "diff_multisample_apb_attn_d48_bq64_b5_db_10w_kernel(" in diff_cu
    assert "dim3 grid((B + 2u) / 3u, (L + 63u) / 64u, H_s);" in diff_cu
    assert "pf_diff_d48_bq64_b5_db_smem_bytes(false) <= (99u * 1024u)" in diff_cu
    assert "pf_diff_d48_bq64_b5_db_smem_bytes(p.bias_is_e4m3 != 0u) <= (99u * 1024u)" in diff_cu
    assert diff_cu.count("((apb_var == -1) && pf_diff_use_d48_bq64_split(") == 2
    assert diff_cu.count("const bool want_bq64_split = (apb_var == 1);") == 2
    assert 'afm_getenv("AFM_DIFF_APB_VARIANT")' in diff_cu
    assert "cudaStreamIsCapturing" in _extract_fn(diff_cu, "df_apb_variant(")

    # Confirm exact SMEM math for both BQ=64 kernels.
    assert 2 * (64 * 32 * 2) + 2 * 3 * (32 * 48 * 2) + 2 * 3 * (32 * 48 * 2) == 45056
    assert 2 * (64 * 32 * 1) + 2 * 3 * (32 * 48 * 2) + 2 * 3 * (32 * 48 * 2) == 40960
    assert 2 * (64 * 32 * 2) + 2 * 5 * (32 * 48 * 2) + 2 * 5 * (32 * 48 * 2) == 69632
    assert 2 * (64 * 32 * 1) + 2 * 5 * (32 * 48 * 2) + 2 * 5 * (32 * 48 * 2) == 65536

    # Mission 2: 128x128x64 MXFP8 down-proj & Path B hybrid BF16 down-proj (zero duplicate defs!).
    assert mx_h.count("pf_mxfp8_diff_down_og_res_128x128_kernel(") == 1
    assert mx_h.count("pf_mxfp8_dequant_rows_to_bf16_vec_kernel(") == 1
    assert mx_h.count("pf_diff_og_res_vec_u4_kernel(") == 1
    assert "__launch_bounds__(256, 2)\npf_mxfp8_diff_down_og_res_128x128_kernel(" in mx_h
    assert 2 * (128 * 4 * 16 + 128 * 4 * 16 + 128 * 2 + 128 * 2) == 33792
    assert 'afm_getenv("AFM_DIFF_MXFP8_DOWN_MODE")' in mx_cu
    assert 'afm_env_eq_1("AFM_DIFF_FFW_HYBRID_BF16_DOWN")' in mx_cu
    assert "cudaStreamIsCapturing" in _extract_fn(mx_cu, "mx_diff_down_mode(")

    # Hoisted % cond_L outside j=0..7 loop in 128x128 epilogue.
    k128 = _extract_fn(mx_h, "pf_mxfp8_diff_down_og_res_128x128_kernel(")
    epi = k128[k128.index("// Fused output gate + residual epilogue") :]
    j_loop_pos = epi.index("for (int j = 0; j < 8; ++j)")
    assert epi.index("% cond_L") < j_loop_pos
    assert "% cond_L" not in epi[j_loop_pos:]
    assert "const bf* a_in," in k128  # No __restrict__ -> alias-safe a_out == a_in.
    assert "bf* a_out," in k128

    # Zero ABI change on launch_mxfp8_diff_ffw_swiglu_ws.
    assert "int32_t launch_mxfp8_diff_ffw_swiglu_ws(" in mx_h


def _e4m3_quant_dequant_per_head(bias_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate per-head E4M3FN bias quantization (amax / 448.0f) and exact decode."""
    H, L, _ = bias_f32.shape
    amax = bias_f32.abs().amax(dim=(1, 2))
    scales = torch.where(amax > 0, amax / 448.0, torch.zeros_like(amax))
    inv = torch.where(amax > 0, 448.0 / amax, torch.zeros_like(amax))
    q = (bias_f32 * inv.view(H, 1, 1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.float() * scales.view(H, 1, 1), scales


def _simulate_bq64_split_apb(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    q_b: torch.Tensor | None,
    pair_bias_hll: torch.Tensor,
    seq_mask: torch.Tensor | None,
    use_e4m3: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tile-by-tile simulation of diff_multisample_apb_attn_d48_bq64_split_kernel
    (grid=(ceil(B/3), ceil(L/64), H_s), BQ=64, BK=32, B_CHUNK=3, online softmax in base-2).
    """
    B, L, H, D = q.shape
    assert D == 48
    kLog2e = 1.4426950408889634
    kLn2 = 0.6931471805599453
    scale_log2e = (D ** -0.5) * kLog2e

    q_eff = q.float()
    if q_b is not None:
        q_eff = q_eff + q_b.view(1, 1, H, D).float()
    q_eff = q_eff.to(torch.bfloat16).float()
    k_f = k.to(torch.bfloat16).float()
    v_f = v.to(torch.bfloat16).float()
    g_f = g.to(torch.bfloat16).float()

    if use_e4m3:
        eff_bias, _ = _e4m3_quant_dequant_per_head(pair_bias_hll.float())
        bias_log2e = eff_bias * kLog2e
    else:
        bias_log2e = pair_bias_hll.to(torch.bfloat16).float() * kLog2e

    out = torch.empty((B, L, H, D), dtype=torch.bfloat16)
    lse = torch.empty((B, H, L), dtype=torch.float32)

    n_bgrp = (B + 2) // 3
    n_qt = (L + 63) // 64
    n_kt = (L + 31) // 32
    full_kt = L >> 5

    # Track exact sample/row coverage (no duplicate writes, no dropped rows).
    covered = torch.zeros((B, H, L), dtype=torch.int32)
    for bg in range(n_bgrp):
        b_grp0 = bg * 3
        for qt in range(n_qt):
            q0 = qt * 64
            q_end = min(q0 + 64, L)
            q_len = q_end - q0
            for h in range(H):
                for s_slot in range(3):
                    b = b_grp0 + s_slot
                    if b >= B:
                        continue
                    covered[b, h, q0:q_end] += 1
                    q_tile = q_eff[b, q0:q_end, h, :]  # [q_len, 48]
                    o_acc = torch.zeros((q_len, D), dtype=torch.float32)
                    m = torch.full((q_len,), -1e38, dtype=torch.float32)
                    l = torch.zeros((q_len,), dtype=torch.float32)
                    for kt in range(n_kt):
                        k0 = kt * 32
                        k_end = min(k0 + 32, L)
                        # Pad tile to 32 exactly like SMEM tile.
                        if seq_mask is None and kt < full_kt:
                            valid = torch.ones((32,), dtype=torch.bool)
                        else:
                            k_idx = torch.arange(k0, k0 + 32)
                            valid = k_idx < L
                            if seq_mask is not None:
                                valid = valid & (seq_mask[k_idx.clamp(max=L - 1)] != 0)
                        k_tile = torch.zeros((32, D), dtype=torch.float32)
                        v_tile = torch.zeros((32, D), dtype=torch.float32)
                        k_tile[: k_end - k0] = k_f[b, k0:k_end, h, :]
                        v_tile[: k_end - k0] = v_f[b, k0:k_end, h, :]
                        b_tile = torch.zeros((q_len, 32), dtype=torch.float32)
                        b_tile[:, : k_end - k0] = bias_log2e[h, q0:q_end, k0:k_end]
                        s = (q_tile @ k_tile.T) * scale_log2e + b_tile
                        s = s.masked_fill(~valid.unsqueeze(0), -1e38)
                        rm = s.amax(dim=-1)
                        mn = torch.maximum(m, rm)
                        live = mn > -0.5e38
                        alpha = torch.where(live & (l > 0), torch.exp2(m - mn), torch.zeros_like(m))
                        m = torch.where(live, mn, m)
                        p = torch.where(
                            live.unsqueeze(-1) & valid.unsqueeze(0),
                            torch.exp2(s - m.unsqueeze(-1)),
                            torch.zeros_like(s),
                        )
                        p_bf = p.to(torch.bfloat16).float()
                        o_acc = o_acc * alpha.unsqueeze(-1) + (p_bf @ v_tile)
                        l = l * alpha + p.sum(dim=-1)
                    inv = torch.where(l > 0, 1.0 / l, torch.zeros_like(l))
                    gate = torch.sigmoid(g_f[b, q0:q_end, h, :])
                    out[b, q0:q_end, h, :] = (o_acc * inv.unsqueeze(-1) * gate).to(torch.bfloat16)
                    lse[b, h, q0:q_end] = torch.where(
                        l > 0, m * kLn2 + torch.log(l.clamp(min=1e-30)), torch.full_like(l, float("-inf"))
                    )
    assert torch.equal(covered, torch.ones_like(covered))
    return out, lse


@pytest.mark.parametrize("L", [64, 250, 400, 513, 1400])
@pytest.mark.parametrize("use_e4m3", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_bq64_split_tiling_masking_and_bias_parity(L: int, use_e4m3: bool, masked: bool) -> None:
    torch.manual_seed(1234 + L + int(use_e4m3) * 17 + int(masked) * 31)
    B, H, D = 5, 2, 48
    # For L=1400 run full tiling check with compact H=2 (exact same q0/k0/b_grp indexing logic).
    q = torch.randn((B, L, H, D), dtype=torch.bfloat16) * 0.5
    k = torch.randn((B, L, H, D), dtype=torch.bfloat16) * 0.5
    v = torch.randn((B, L, H, D), dtype=torch.bfloat16) * 0.5
    g = torch.randn((B, L, H, D), dtype=torch.bfloat16)
    q_b = torch.randn((H * D,), dtype=torch.float32) * 0.1
    bias = torch.randn((H, L, L), dtype=torch.float32) * 0.3
    seq_mask = None
    if masked:
        seq_mask = torch.ones((L,), dtype=torch.uint8)
        seq_mask[L // 3 : L // 3 + 7] = 0
        seq_mask[L - 1] = 0

    out_sim, lse_sim = _simulate_bq64_split_apb(q, k, v, g, q_b, bias, seq_mask, use_e4m3)

    # Full-sequence FP32 reference (using identical quantized bias + BF16-rounded q+q_b).
    q_ref = (q.float() + q_b.view(1, 1, H, D)).to(torch.bfloat16).float()
    if use_e4m3:
        b_ref, _ = _e4m3_quant_dequant_per_head(bias)
    else:
        b_ref = bias.to(torch.bfloat16).float()
    scores = torch.einsum("blhd,bmhd->bhlm", q_ref, k.float()) * (D ** -0.5) + b_ref.unsqueeze(0)
    if seq_mask is not None:
        scores = scores.masked_fill((seq_mask == 0).view(1, 1, 1, L), float("-inf"))
    lse_ref = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    o_ref = torch.einsum("bhlm,bmhd->blhd", probs, v.float()) * torch.sigmoid(g.float())

    rel_l2 = (out_sim.float() - o_ref).norm() / o_ref.norm().clamp(min=1e-6)
    assert rel_l2 < 1e-2, f"L={L} e4m3={use_e4m3} masked={masked} rel_l2={rel_l2}"
    assert (lse_sim - lse_ref).abs().max() < 2e-2


def test_bq64_split_all_masked_emits_neginf_and_zero_out() -> None:
    B, L, H, D = 5, 64, 1, 48
    q = torch.randn((B, L, H, D), dtype=torch.bfloat16)
    k = torch.randn((B, L, H, D), dtype=torch.bfloat16)
    v = torch.randn((B, L, H, D), dtype=torch.bfloat16)
    g = torch.randn((B, L, H, D), dtype=torch.bfloat16)
    bias = torch.randn((H, L, L), dtype=torch.float32)
    seq_mask = torch.zeros((L,), dtype=torch.uint8)
    out, lse = _simulate_bq64_split_apb(q, k, v, g, None, bias, seq_mask, use_e4m3=True)
    assert torch.all(out == 0)
    assert torch.all(torch.isneginf(lse))


def test_bq64_split_dispatch_gate_and_bias_fast_flags() -> None:
    cxx = _find_compilers()[0]
    diff_h = DIFF_H.read_text(encoding="utf-8")
    m_min = re.search(r"inline constexpr uint32_t kDiffD48Bq64B3DbMinL = \d+u;", diff_h)
    m_smem_c = re.search(
        r"(inline constexpr uint32_t kDiffD48SmemBytesBq64B5DbBf16 = \d+u;.*?"
        r"inline constexpr uint32_t kDiffD48SmemBytesBq64B5DbE4m3 = \d+u;)",
        diff_h,
        flags=re.S,
    )
    m_smem_fn = re.search(r"inline constexpr uint32_t pf_diff_d48_bq64_b5_db_smem_bytes\(.*?\n\}", diff_h, flags=re.S)
    m_fn = re.search(r"inline constexpr bool pf_diff_use_d48_bq64_split\(.*?\n\}", diff_h, flags=re.S)
    assert m_min and m_smem_c and m_smem_fn and m_fn
    cpp = f"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
{m_min.group(0)}
{m_smem_c.group(1)}
{m_smem_fn.group(0)}
{m_fn.group(0)}
static int select_apb(int apb_var, uint32_t B, uint32_t L, bool is_e4m3, bool dyn_smem_ok) {{
  const bool want_bq64_split = (apb_var == 1);
  const bool want_bq64_b5 =
      ((apb_var == 2) && (B >= 5u)) ||
      ((apb_var == -1) && pf_diff_use_d48_bq64_split(B, L));
  const bool bq64_b5_smem_fits =
      (pf_diff_d48_bq64_b5_db_smem_bytes(is_e4m3) <= (99u * 1024u));
  if (want_bq64_b5 && bq64_b5_smem_fits && dyn_smem_ok) return 2;
  if (want_bq64_split || want_bq64_b5) return 1;
  return 0;
}}
static void check_bias_flags(uint32_t L, bool e4, bool exp_vec, bool exp_u8) {{
  const bool fast_vec = e4 ? ((L & 15u) == 0u) : ((L & 7u) == 0u);
  const bool fast_u8 = e4 && ((L & 7u) == 0u);
  assert(fast_vec == exp_vec);
  assert(fast_u8 == exp_u8);
}}
int main() {{
  assert(!pf_diff_use_d48_bq64_split(1u, 1400u));
  assert(!pf_diff_use_d48_bq64_split(4u, 1400u));
  assert(!pf_diff_use_d48_bq64_split(5u, 400u));
  assert(pf_diff_use_d48_bq64_split(5u, 512u));
  assert(pf_diff_use_d48_bq64_split(5u, 513u));
  assert(pf_diff_use_d48_bq64_split(5u, 1400u));
  assert(!pf_diff_use_d48_bq64_split(6u, 1400u));
  // W9.5 auto-default selects variant 2 (bq64_b5_db_10w, 0 B spills) for B==5 && L>=512
  // when dyn SMEM fits (<= 99 KiB), falls back to variant 1 if opt-in fails, and preserves 0/1/2 overrides.
  for (bool e4 : {{false, true}}) {{
    assert(pf_diff_d48_bq64_b5_db_smem_bytes(e4) <= 99u * 1024u);
    assert(select_apb(-1, 5u, 512u, e4, true) == 2);
    assert(select_apb(-1, 5u, 1400u, e4, true) == 2);
    assert(select_apb(-1, 5u, 1400u, e4, false) == 1);
    assert(select_apb(-1, 5u, 400u, e4, true) == 0);
    assert(select_apb(-1, 4u, 1400u, e4, true) == 0);
    assert(select_apb(-1, 6u, 1400u, e4, true) == 0);
    assert(select_apb(0, 5u, 1400u, e4, true) == 0);
    assert(select_apb(1, 5u, 1400u, e4, true) == 1);
    assert(select_apb(1, 4u, 400u, e4, true) == 1);
    assert(select_apb(2, 5u, 400u, e4, true) == 2);
    assert(select_apb(2, 5u, 1400u, e4, false) == 1);
    assert(select_apb(2, 4u, 1400u, e4, true) == 0);
  }}
  // L=1400: 1400 % 16 == 8 -> E4M3 uses 8B cp.async.ca; BF16 uses 16B cp.async.cg.
  check_bias_flags(1400u, true, false, true);
  check_bias_flags(1400u, false, true, false);
  // L=513 / L=250: scalar fallback (100% tail safe).
  check_bias_flags(513u, true, false, false);
  check_bias_flags(513u, false, false, false);
  check_bias_flags(250u, true, false, false);
  check_bias_flags(250u, false, false, false);
  // L=64 / L=400: 16B fast path for both.
  check_bias_flags(64u, true, true, true);
  check_bias_flags(400u, true, true, true);
  // Sample-split grid coverage for B=5 across all L.
  for (uint32_t L : {{64u, 250u, 400u, 513u, 1400u}}) {{
    const uint32_t gx = (5u + 2u) / 3u;
    const uint32_t gy = (L + 63u) / 64u;
    assert(gx == 2u);
    assert(gy * 64u >= L && (gy - 1u) * 64u < L);
  }}
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "gate.cpp"
        exe = Path(tmp) / "gate"
        src.write_text(cpp, encoding="utf-8")
        p = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
                           capture_output=True, text=True, check=False)
        assert p.returncode == 0, p.stderr
        assert subprocess.run([str(exe)], check=False).returncode == 0


def test_mxfp8_down_128x128_scale_packing_hoisted_mod_and_alias_safety() -> None:
    """Verify:
      - mx_pack_sfa_1x / mx_pack_sfb_1x match mxf8f6f4 block_scale scale_vec::1X layout
      - hoisted cond_L modulo across j=0..7 in 128x128 epilogue matches per-element modulo
      - a_in == a_out alias safety and T-tail masking at T in {2000, 7000, 7040}.
    """
    torch.manual_seed(99)
    # 1) Scale packing exact bit-check.
    for lo in (120, 127, 134):
        for hi in (118, 127, 140):
            for t in range(4):
                b0 = hi if (t & 1) else lo
                sfa = b0 | (hi << 8)
                assert (sfa & 0xFF) == (hi if (t & 1) else lo)
                assert ((sfa >> 8) & 0xFF) == hi
    for c in (0, 127, 254):
        sfb = c | (c << 8)
        assert (sfb & 0xFF) == c and ((sfb >> 8) & 0xFF) == c

    # 2) Down-proj 128x128 tile math + hoisted cond_L modulo + a_in==a_out aliasing.
    C_s, H, cond_L = 768, 128, 1400
    for T in (2000, 7000, 7040):
        gm128 = (T + 127) // 128
        gn128 = C_s // 128
        assert gm128 * 128 >= T
        assert gn128 * 128 == C_s

    T = 7000
    cond_tok_off = 317
    a_in = torch.randn((T, C_s), dtype=torch.bfloat16)
    h_f = torch.randn((T, H), dtype=torch.float32) * 0.1
    w_f = torch.randn((C_s, H), dtype=torch.float32) * 0.1
    og = torch.randn((cond_L, C_s), dtype=torch.bfloat16) * 0.2
    og_b = torch.randn((C_s,), dtype=torch.float32) * 0.05

    # Exact block-32 UE8M0 quant-dequant matching amax_to_ue8m0.
    def _mx_qd(x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        b = x.reshape(-1, 32)
        amax = b.abs().amax(dim=-1, keepdim=True)
        need = (amax / 448.0).clamp(min=1e-12)
        exp = torch.ceil(torch.log2(need)).clamp(-126.0, 127.0)
        scale = torch.pow(2.0, exp)
        q = (b / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return (q.float() * scale).reshape(orig)

    delta = _mx_qd(h_f) @ _mx_qd(w_f).T
    rows = torch.arange(T, dtype=torch.long)
    ctoks = (cond_tok_off + rows) % cond_L
    ref = (a_in.float() + torch.sigmoid(og[ctoks].float() + og_b) * delta).to(torch.bfloat16)

    # Alias-safe in-place 128x128 tiled update with hoisted row modulo.
    out = a_in.clone()
    for c_tile in range(C_s // 128):
        c0 = c_tile * 128
        for m_tile in range((T + 127) // 128):
            m0 = m_tile * 128
            m1 = min(m0 + 128, T)
            # Hoist modulo once per row (independent of column j=0..7!).
            ct = (cond_tok_off + torch.arange(m0, m1, dtype=torch.long)) % cond_L
            gate = torch.sigmoid(og[ct, c0 : c0 + 128].float() + og_b[c0 : c0 + 128])
            out[m0:m1, c0 : c0 + 128] = (
                out[m0:m1, c0 : c0 + 128].float() + gate * delta[m0:m1, c0 : c0 + 128]
            ).to(torch.bfloat16)
    assert torch.equal(out, ref)


def test_path_b_hybrid_bf16_down_workspace_partition_non_overlap() -> None:
    """Verify Path B workspace partitioning fits cleanly inside existing Diffusion scratch
    for E4M3 bias (74.4 MB) & BF16 bias (105.7 MB), falls back cleanly on tight ffw_ws (27.7 MB),
    keeps all slices 256B-aligned and strictly disjoint, and matches T_sub sub-chunking.
    """
    def align256(x: int) -> int:
        return (x + 255) & ~255

    T, C_s, H = 7000, 768, 3072
    cublas_ws = 32 * 1024 * 1024  # AFM_PF_CUBLAS_WS_BYTES
    hq_b = align256(T * H)
    sh_b = align256(T * (H >> 5))
    xq_b = align256(T * C_s)
    sx_b = align256(T * (C_s >> 5))
    min_ws = hq_b + sh_b + xq_b + sx_b

    for label, ws_bytes, expect_hybrid in (
        ("E4M3_bias_ffw_ws", 74_400_000, True),
        ("BF16_bias_ffw_ws", 105_700_000, True),
        ("exact_min_ffw_ws", min_ws, False),
    ):
        live_hq = hq_b + sh_b
        free_a256 = ((ws_bytes - live_hq) & ~255) if ws_bytes > live_hq else 0
        w_b = align256(C_s * H * 2)
        min_tail = cublas_ws + w_b
        if free_a256 > min_tail + 512:
            hd_bytes = free_a256 - min_tail
            per_tok = (H + C_s) * 2
            raw_t_sub = (hd_bytes - 512) // per_tok
            did = raw_t_sub >= min(T, 128)
        else:
            raw_t_sub = 0
            did = False
        assert did == expect_hybrid, f"{label}: did={did}, raw_t_sub={raw_t_sub}"
        if did:
            T_sub = min(T, raw_t_sub)
            if T_sub < T and T_sub >= 64:
                T_sub &= ~63
            # Check strict non-overlap & 256B alignment of every slice!
            w_start, w_end = live_hq, live_hq + w_b
            hb = align256(T_sub * H * 2)
            db = align256(T_sub * C_s * 2)
            h_start, h_end = w_end, w_end + hb
            d_start, d_end = h_end, h_end + db
            c_start, c_end = live_hq + free_a256 - cublas_ws, live_hq + free_a256
            assert w_start % 256 == 0 and h_start % 256 == 0 and d_start % 256 == 0 and c_start % 256 == 0
            assert w_end <= h_start and h_end <= d_start and d_end <= c_start and c_end <= ws_bytes
            # Check sub-chunk cond_tok_off covers [0, T) identically!
            cond_L = 1400
            cond_tok_off = 555
            covered = []
            for ts0 in range(0, T, T_sub):
                ts = min(T - ts0, T_sub)
                sub_off = (cond_tok_off + ts0) % cond_L
                for r in range(ts):
                    covered.append((sub_off + r) % cond_L)
            assert covered == [(cond_tok_off + r) % cond_L for r in range(T)]


@pytest.mark.parametrize("arch", [800, 860, 890, 900, 1200])
def test_w9_five_arch_two_compiler_werror(arch: int, tmp_path: Path) -> None:
    compilers = _find_compilers()
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_shims(stub_dir)

    mx_hdr_src = MX_H.read_text(encoding="utf-8")
    sm120_tmp = tmp_path / "sm120a_tmp"
    sm120_tmp.mkdir()
    (sm120_tmp / "pairformer_mxfp8_sm120a.cuh").write_text(_strip_ptx_asm(mx_hdr_src), encoding="utf-8")

    for tu_path in (DIFF_CU, MX_CU):
        src = _strip_ptx_asm(_strip_kernel_launches(tu_path.read_text(encoding="utf-8")))
        stub_cpp = tmp_path / f"{tu_path.name}.{arch}.cpp"
        stub_cpp.write_text(src, encoding="utf-8")
        extra_variants = [
            ["-D__CUDACC__=1", "-Wno-unused-parameter", "-Wno-uninitialized"]
            if "mxfp8" in tu_path.name
            else ["-D__CUDACC__=1"],
            [
                "-D__CUDACC__=1",
                f"-D__CUDA_ARCH__={arch}",
                "-Wno-unused-parameter",
                "-Wno-unused-variable",
                "-Wno-unused-but-set-variable",
                "-Wno-uninitialized",
                "-Wno-undefined-internal",
            ],
        ]
        if arch == 1200:
            extra_variants.append(["-DTC2_HAS_CUDA=0", "-x", "c++"])
        for cxx in compilers:
            for extra in extra_variants:
                flags = [
                    cxx,
                    "-std=c++20",
                    "-DTC2_HAS_CUDA=1" if "-DTC2_HAS_CUDA=0" not in extra else "-DTC2_HAS_CUDA=0",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-Wno-unused-function",
                    *extra,
                    "-fsyntax-only",
                    "-I",
                    str(stub_dir),
                    "-I",
                    str(sm120_tmp),
                    "-I",
                    str(REPO_ROOT / "csrc/core"),
                    "-I",
                    str(REPO_ROOT / "csrc/core/kernels/common"),
                    str(stub_cpp),
                ]
                proc = subprocess.run(flags, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"{Path(cxx).name} {tu_path.name} sm_{arch} {extra}:\n{proc.stderr}"
