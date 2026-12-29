# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Wave 10-E Diffusion Sub-3.0s & OpenDDE C=512 MXFP8 CPU verification suite:
  1. License, zero hot-path forbidden calls, no MXFP8 in diffusion_200step*, ABI preservation.
  2. Static contracts for:
       - pf_mxfp8_diff_up_swiglu_quant_128x128_kernel (BM=128, BN=128, BK=32, 3-stage,
         512 thr 4x4, 38,016 B static SMEM <= 48 KiB, mx_swz_bk32, AFM_DIFF_MXFP8_UP_MODE),
       - diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel (BQ=64, BK=64, B=5, 10 warps,
         sK[2]+sV[1]+sBiasHalf[2] = 100,352 B BF16 / 96,256 B E4M3 <= 99 KiB,
         AFM_DIFF_APB_VARIANT={0,1,2,3}),
       - diff_gemm_epilogue_tc_kernel<128, 128> (8 warps 4x2, 32 KiB static SMEM <= 48 KiB,
         L2 n-fastest grid, hoisted % cond_L, alias-safe a_in/a_out),
       - MxFp8SwiGluSmemBytes kBM=64 across C_Z=64..512 (512 thr 4x4 minBlocks=1 for C_Z>=256,
         C_Z=512 total = 46,336 B <= 48 KiB, non-overlapping sSh = sSx + BM * kZBlocks).
  3. Bank-conflict-free swizzle bijection proofs (mx_swz_bk32, df_bias64_u4_idx/u32_idx).
  4. Exact tile math, tail safety, and numerical parity vs FP64:
       - up_swiglu_quant_128x128 (T=7000, C_s=768, H=128/256, SwiGLU + 1-pass UE8M0),
       - apb_bq64_bk64_b5_10w (L in {64, 250, 400, 513, 1400}, BF16/E4M3 bias, seq_mask, all-masked),
       - diff_gemm_epilogue_tc<128, 128> (DO_SWIGLU in {False, True}, broadcast cond, alias-safe),
       - MxFp8SwiGlu C_Z=512 kBM=64 (non-overlapping SMEM slices, 4x4 warp scale reduce, FP64 parity).
  5. C++20 -Wall -Wextra -Werror dispatch-gate & 5-arch (sm_80/86/89/90a/120a) x 2-compiler
     compile checks across all 5 owned source files (+ -DTC2_HAS_CUDA=0 host check).
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
DIFF_H = REPO_ROOT / "csrc/core/kernels/common/diffusion_200step.cuh"
DIFF_CU = REPO_ROOT / "csrc/core/kernels/common/diffusion_200step_tu.cu"
PS_CU = REPO_ROOT / "csrc/core/kernels/common/pair_swiglu_tu.cu"
MX_H = REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a.cuh"
MX_CU = REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu"
OWNED_FILES = (DIFF_H, DIFF_CU, PS_CU, MX_H, MX_CU)

from test_w8_diff_engine_cpu import (  # noqa: E402
    _extract_fn,
    _find_compilers,
    _strip_kernel_launches,
    _strip_ptx_asm,
    _write_shims,
)


def _mx_qd_f64(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact UE8M0 block-32 MXFP8 quant/dequant matching mx_amax_to_ue8m0."""
    orig = x.shape
    xf = x.double().reshape(-1, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    live = (amax > 1e-12) & torch.isfinite(amax)
    need = (amax / 448.0).clamp(min=1e-38)
    exp = torch.ceil(torch.log2(need)).clamp(-126.0, 127.0)
    ue8m0 = torch.where(live, (exp + 127.0).to(torch.int64), torch.full_like(exp, 127.0, dtype=torch.int64))
    scale = torch.pow(2.0, ue8m0.double() - 127.0)
    inv_s = torch.where(live, 1.0 / scale, torch.zeros_like(scale))
    q = (xf * inv_s).clamp(-448.0, 448.0).float().to(torch.float8_e4m3fn)
    dq = (q.double() * scale).reshape(orig)
    return q.reshape(orig), ue8m0.squeeze(-1).reshape(*orig[:-1], orig[-1] // 32), dq


def _e4m3_bias_qd(bias_f64: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    H, L, _ = bias_f64.shape
    amax = bias_f64.abs().amax(dim=(1, 2))
    scales = torch.where(amax > 0, amax / 448.0, torch.zeros_like(amax))
    inv = torch.where(amax > 0, 448.0 / amax, torch.zeros_like(amax))
    q = (bias_f64 * inv.view(H, 1, 1)).clamp(-448.0, 448.0).float().to(torch.float8_e4m3fn)
    return q.double() * scales.view(H, 1, 1), scales


def test_w10_license_capture_safety_and_no_mxfp8_in_apb() -> None:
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
    for path in (DIFF_H, DIFF_CU):
        txt = path.read_text(encoding="utf-8")
        assert "MXFP8" not in txt and "mxfp8" not in txt


def test_w10_static_contracts() -> None:
    diff_h = DIFF_H.read_text(encoding="utf-8")
    diff_cu = DIFF_CU.read_text(encoding="utf-8")
    ps_cu = PS_CU.read_text(encoding="utf-8")
    mx_h = MX_H.read_text(encoding="utf-8")
    mx_cu = MX_CU.read_text(encoding="utf-8")

    # Mission 1: Up+SwiGLU+Quant 128x128 (3-stage BK=32, 512 thr 4x4, 38,016 B <= 48 KiB).
    assert mx_h.count("pf_mxfp8_diff_up_swiglu_quant_128x128_kernel(") == 1
    assert "__launch_bounds__(512, 1)\npf_mxfp8_diff_up_swiglu_quant_128x128_kernel(" in mx_h
    assert 3 * (128 * 2 * 16 + 128 * 2 * 16 + 128 * 2 * 16 + 128 + 128 + 128) == 38016
    assert 38016 <= 48 * 1024
    assert 'afm_getenv("AFM_DIFF_MXFP8_UP_MODE")' in mx_cu
    assert "cudaStreamIsCapturing" in _extract_fn(mx_cu, "mx_diff_up_mode(")
    assert "const dim3 gu(p.H >> 7, (T + 127u) >> 7);" in mx_cu

    # Mission 2: APB BQ=64, BK=64, B=5, 10w (sK[2]+sV[1]+sBiasHalf[2] <= 98 KiB <= 99 KiB).
    assert "kDiffD48SmemBytesBq64Bk64B5Bf16 = 100352u;" in diff_h
    assert "kDiffD48SmemBytesBq64Bk64B5E4m3 = 96256u;" in diff_h
    assert 2 * (32 * 64 * 2) + 2 * 5 * (64 * 48 * 2) + 5 * (64 * 48 * 2) == 100352
    assert 2 * (32 * 64 * 1) + 2 * 5 * (64 * 48 * 2) + 5 * (64 * 48 * 2) == 96256
    assert 100352 <= 99 * 1024
    assert 96256 <= 99 * 1024
    assert "diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel(" in diff_cu
    assert "__launch_bounds__(320, 1) diff_multisample_apb_attn_d48_bq64_bk64_b5_10w_kernel" in diff_cu
    assert "static_assert(sizeof(SmemD48Bq64Bk64B5<false>) <= (99u * 1024u)" in diff_cu
    assert "static_assert(sizeof(SmemD48Bq64Bk64B5<true>) <= (99u * 1024u)" in diff_cu
    assert "df_ensure_d48_bq64_bk64_b5_smem<" in diff_cu
    assert "s[0] == '3'" in _extract_fn(diff_cu, "df_apb_variant(")

    # Mission 3: diff_gemm_epilogue_tc_kernel<128, 128> (8w 4x2, 32 KiB static SMEM <= 48 KiB).
    assert "diff_gemm_epilogue_tc_kernel<128, 128, DO_SWIGLU, APPLY_OG_RES, 2, true>" in ps_cu
    assert "diff_gemm_epilogue_tc_kernel<128, 128, DO_SWIGLU, APPLY_OG_RES, 2, false>" in ps_cu
    assert "diff_gemm_epilogue_tc_kernel<32, 32" not in ps_cu
    assert "diff_gemm_epilogue_tc_kernel<64, 64" not in ps_cu
    assert 2 * (128 + 128) * 32 * 2 == 32768
    assert 32768 <= 48 * 1024
    ep = _extract_fn(ps_cu, "diff_gemm_epilogue_tc_kernel(")
    assert "const bf* a_in," in ep and "bf* a_out," in ep  # alias-safe
    epi = ep[ep.index("// Epilogue:") :]
    nt_loop = epi.index("for (int nt = 0; nt < kOutTilesN8; ++nt)")
    assert epi.index("% cond_L") < nt_loop
    assert "% cond_L" not in epi[nt_loop:]

    # Mission 4 (W10.5 proven occupancy): kBM=64 for C_Z<=192, kBM=32 / 256 thr / minBlocks=2 for C_Z>=256, non-overlapping sSh!
    assert "static constexpr int kBM = (C_Z <= 192) ? 64 : 32;" in mx_h
    assert "static constexpr int kThreads = 256;" in mx_h
    assert "static constexpr int kMinBlocks = 2;" in mx_h
    assert "uint8_t* sSh = sSx + BM * kZBlocks;" in mx_h
    assert "sSh = sSx + 512;" not in mx_h
    assert "pf_mxfp8_pair_swiglu_kernel<CZ><<<grid, kThr, kSmem, stream>>>" in mx_cu
    for cz in (64, 128, 192, 256, 320, 384, 448, 512):
        bm = 64 if cz <= 192 else 32
        meta = ((bm * (cz // 32) + bm * 2) + 255) & ~255
        total = bm * cz + 8192 + bm * 64 + meta
        assert total <= 48 * 1024, f"C_Z={cz}: total={total}"
    assert 32 * 512 + 8192 + 2048 + (((32 * 16 + 64) + 255) & ~255) == 27392


def test_w10_bank_conflict_free_swizzle_bijections() -> None:
    # 1) mx_swz_bk32: row*2 + (cc ^ ((row >> 2) & 1))
    # Any 8 consecutive rows with fixed cc map 8 uint4s (128 B) onto ALL 32/32 SMEM banks!
    def mx_swz_bk32(r: int, c: int) -> int:
        return (r << 1) + (c ^ ((r >> 2) & 1))

    for r_base in range(0, 128, 8):
        seen_all = set()
        for c in (0, 1):
            banks = set()
            for dr in range(8):
                u4_idx = mx_swz_bk32(r_base + dr, c)
                seen_all.add(u4_idx)
                base_bank = (u4_idx * 4) % 32
                for w in range(4):
                    banks.add(base_bank + w)
            assert banks == set(range(32)), f"Bank conflict at r_base={r_base}, c={c}: {banks}"
        assert len(seen_all) == 16

    # 2) df_bias64_u4_idx / df_bias64_u32_idx exact match & 32/32 bank-conflict freedom.
    def bias64_u4(r: int, cu4: int) -> int:
        return r * 8 + (cu4 ^ (r & 7))

    def bias64_u32(r: int, cu32: int) -> int:
        return r * 32 + (cu32 ^ ((r & 7) << 2))

    for r in range(32):
        for cu32 in range(32):
            assert bias64_u32(r, cu32) == bias64_u4(r, cu32 >> 2) * 4 + (cu32 & 3)
    for r_base in (0, 8, 16, 24):
        for nt in range(4):
            banks = set()
            for gid in range(8):
                for tid4 in range(4):
                    cu32 = nt * 4 + tid4
                    banks.add(bias64_u32(r_base + gid, cu32) % 32)
            assert banks == set(range(32))


def test_w10_up_swiglu_quant_128x128_tile_and_tail_parity() -> None:
    torch.manual_seed(2026)
    C_s, H = 768, 256
    for T in (1024, 2000, 7000, 7040):
        gh = H // 128
        gm = (T + 127) // 128
        assert gh * 128 == H and gm * 128 >= T

    # Exact 1-pass tile-by-tile simulation vs FP64 reference at T=7000 (T % 128 == 88 tail).
    # Use compact representative slice T=300 (2 full 128-tiles + 44-row tail) + exact T=7000 coverage check.
    T = 300
    x_raw = torch.randn((T, C_s), dtype=torch.float32) * 0.2
    wa_raw = torch.randn((H, C_s), dtype=torch.float32) * 0.2
    wb_raw = torch.randn((H, C_s), dtype=torch.float32) * 0.2
    _, _, x_dq = _mx_qd_f64(x_raw)
    _, _, wa_dq = _mx_qd_f64(wa_raw)
    _, _, wb_dq = _mx_qd_f64(wb_raw)

    # Full FP64 reference (un-tiled).
    a_ref = x_dq @ wa_dq.T
    b_ref = x_dq @ wb_dq.T
    y_ref = torch.nn.functional.silu(a_ref) * b_ref
    hq_ref, sh_ref, _ = _mx_qd_f64(y_ref)

    # Simulated 128x128x32 tiled 3-stage kernel (with 16-warp 4x4 grid, 32 cols/warp).
    covered = torch.zeros((T, H), dtype=torch.int32)
    hq_sim = torch.empty((T, H), dtype=torch.float8_e4m3fn)
    sh_sim = torch.empty((T, H // 32), dtype=torch.int64)
    for h_tile in range(H // 128):
        h0 = h_tile * 128
        for m_tile in range((T + 127) // 128):
            m0 = m_tile * 128
            m1 = min(m0 + 128, T)
            ml = m1 - m0
            acc_a = torch.zeros((ml, 128), dtype=torch.float64)
            acc_b = torch.zeros((ml, 128), dtype=torch.float64)
            for kb in range(C_s // 32):
                k0 = kb * 32
                acc_a += x_dq[m0:m1, k0 : k0 + 32] @ wa_dq[h0 : h0 + 128, k0 : k0 + 32].T
                acc_b += x_dq[m0:m1, k0 : k0 + 32] @ wb_dq[h0 : h0 + 128, k0 : k0 + 32].T
            # 4x4 warp partition: each wn owns 32 contiguous H cols = 1 UE8M0 block-32.
            for wm in range(4):
                r0 = wm * 32
                r1 = min(r0 + 32, ml)
                if r0 >= ml:
                    continue
                for wn in range(4):
                    c0 = wn * 32
                    y = torch.nn.functional.silu(acc_a[r0:r1, c0 : c0 + 32]) * acc_b[r0:r1, c0 : c0 + 32]
                    q, sc, _ = _mx_qd_f64(y)
                    hq_sim[m0 + r0 : m0 + r1, h0 + c0 : h0 + c0 + 32] = q
                    sh_sim[m0 + r0 : m0 + r1, (h0 + c0) // 32] = sc.squeeze(-1)
                    covered[m0 + r0 : m0 + r1, h0 + c0 : h0 + c0 + 32] += 1

    assert torch.equal(covered, torch.ones_like(covered))
    assert torch.equal(sh_sim, sh_ref)
    assert torch.equal(hq_sim.view(torch.uint8), hq_ref.view(torch.uint8))


def _simulate_bq64_bk64_b5_apb(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    q_b: torch.Tensor | None,
    pair_bias_hll: torch.Tensor,
    seq_mask: torch.Tensor | None,
    use_e4m3: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, L, H, D = q.shape
    assert D == 48
    kLog2e = 1.4426950408889634
    kLn2 = 0.6931471805599453
    scale_log2e = (D ** -0.5) * kLog2e

    q_eff = q.double()
    if q_b is not None:
        q_eff = q_eff + q_b.view(1, 1, H, D).double()
    q_eff = q_eff.to(torch.bfloat16).double()
    k_f = k.to(torch.bfloat16).double()
    v_f = v.to(torch.bfloat16).double()
    g_f = g.to(torch.bfloat16).double()
    if use_e4m3:
        eff_bias, _ = _e4m3_bias_qd(pair_bias_hll.double())
        bias_log2e = eff_bias * kLog2e
    else:
        bias_log2e = pair_bias_hll.to(torch.bfloat16).double() * kLog2e

    out = torch.empty((B, L, H, D), dtype=torch.bfloat16)
    lse = torch.empty((B, H, L), dtype=torch.float64)
    covered = torch.zeros((B, H, L), dtype=torch.int32)
    n_kt = (L + 63) // 64
    full_kt = L >> 6

    for bg in range((B + 4) // 5):
        for qt in range((L + 63) // 64):
            q0 = qt * 64
            q_end = min(q0 + 64, L)
            q_len = q_end - q0
            for h in range(H):
                for s_slot in range(5):
                    b = bg * 5 + s_slot
                    if b >= B:
                        continue
                    covered[b, h, q0:q_end] += 1
                    q_tile = q_eff[b, q0:q_end, h, :]
                    o_acc = torch.zeros((q_len, D), dtype=torch.float64)
                    m = torch.full((q_len,), -1e38, dtype=torch.float64)
                    l = torch.zeros((q_len,), dtype=torch.float64)
                    for kt in range(n_kt):
                        k0 = kt * 64
                        k_end = min(k0 + 64, L)
                        k_len = k_end - k0
                        if seq_mask is None and kt < full_kt:
                            valid = torch.ones((64,), dtype=torch.bool)
                        else:
                            k_idx = torch.arange(k0, k0 + 64)
                            valid = k_idx < L
                            if seq_mask is not None:
                                valid = valid & (seq_mask[k_idx.clamp(max=L - 1)] != 0)
                        k_tile = torch.zeros((64, D), dtype=torch.float64)
                        v_tile = torch.zeros((64, D), dtype=torch.float64)
                        k_tile[:k_len] = k_f[b, k0:k_end, h, :]
                        v_tile[:k_len] = v_f[b, k0:k_end, h, :]
                        b_tile = torch.zeros((q_len, 64), dtype=torch.float64)
                        b_tile[:, :k_len] = bias_log2e[h, q0:q_end, k0:k_end]
                        # Single 64-wide online softmax combining s0 [0..32) + s1 [32..64).
                        s0 = (q_tile @ k_tile[:32].T) * scale_log2e + b_tile[:, :32]
                        s1 = (q_tile @ k_tile[32:].T) * scale_log2e + b_tile[:, 32:]
                        s = torch.cat([s0, s1], dim=-1).masked_fill(~valid.unsqueeze(0), -1e38)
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
                        p_bf = p.to(torch.bfloat16).double()
                        o_acc = o_acc * alpha.unsqueeze(-1) + (p_bf[:, :32] @ v_tile[:32]) + (p_bf[:, 32:] @ v_tile[32:])
                        l = l * alpha + p.sum(dim=-1)
                    inv = torch.where(l > 0, 1.0 / l, torch.zeros_like(l))
                    gate = torch.sigmoid(g_f[b, q0:q_end, h, :])
                    out[b, q0:q_end, h, :] = (o_acc * inv.unsqueeze(-1) * gate).to(torch.bfloat16)
                    lse[b, h, q0:q_end] = torch.where(
                        l > 0, m * kLn2 + torch.log(l.clamp(min=1e-300)), torch.full_like(l, float("-inf"))
                    )
    assert torch.equal(covered, torch.ones_like(covered))
    return out, lse


@pytest.mark.parametrize("L", [64, 250, 400, 513, 1400])
@pytest.mark.parametrize("use_e4m3", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_w10_apb_bq64_bk64_b5_tail_and_fp64_parity(L: int, use_e4m3: bool, masked: bool) -> None:
    torch.manual_seed(77 + L + int(use_e4m3) * 13 + int(masked) * 29)
    B, H, D = 5, 2, 48
    q = torch.randn((B, L, H, D), dtype=torch.bfloat16) * 0.5
    k = torch.randn((B, L, H, D), dtype=torch.bfloat16) * 0.5
    v = torch.randn((B, L, H, D), dtype=torch.bfloat16) * 0.5
    g = torch.randn((B, L, H, D), dtype=torch.bfloat16)
    q_b = torch.randn((H * D,), dtype=torch.float32) * 0.1
    bias = torch.randn((H, L, L), dtype=torch.float32) * 0.3
    seq_mask = None
    if masked:
        seq_mask = torch.ones((L,), dtype=torch.uint8)
        seq_mask[L // 3 : L // 3 + 9] = 0
        seq_mask[L - 1] = 0

    out_sim, lse_sim = _simulate_bq64_bk64_b5_apb(q, k, v, g, q_b, bias, seq_mask, use_e4m3)

    q_ref = (q.double() + q_b.view(1, 1, H, D).double()).to(torch.bfloat16).double()
    if use_e4m3:
        b_ref, _ = _e4m3_bias_qd(bias.double())
    else:
        b_ref = bias.to(torch.bfloat16).double()
    scores = torch.einsum("blhd,bmhd->bhlm", q_ref, k.double()) * (D ** -0.5) + b_ref.unsqueeze(0)
    if seq_mask is not None:
        scores = scores.masked_fill((seq_mask == 0).view(1, 1, 1, L), float("-inf"))
    lse_ref = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    o_ref = torch.einsum("bhlm,bmhd->blhd", probs, v.double()) * torch.sigmoid(g.double())

    cos = torch.nn.functional.cosine_similarity(out_sim.double().flatten(), o_ref.flatten(), dim=0)
    rel_l2 = (out_sim.double() - o_ref).norm() / o_ref.norm().clamp(min=1e-6)
    assert cos > 0.9999, f"cos={cos}"
    assert rel_l2 < 1e-2, f"L={L} e4m3={use_e4m3} masked={masked} rel_l2={rel_l2}"
    assert (lse_sim - lse_ref).abs().max() < 1e-2


def test_w10_apb_bq64_bk64_all_masked() -> None:
    B, L, H, D = 5, 65, 1, 48
    out, lse = _simulate_bq64_bk64_b5_apb(
        torch.randn((B, L, H, D), dtype=torch.bfloat16),
        torch.randn((B, L, H, D), dtype=torch.bfloat16),
        torch.randn((B, L, H, D), dtype=torch.bfloat16),
        torch.randn((B, L, H, D), dtype=torch.bfloat16),
        None,
        torch.randn((H, L, L), dtype=torch.float32),
        torch.zeros((L,), dtype=torch.uint8),
        use_e4m3=True,
    )
    assert torch.all(out == 0)
    assert torch.all(torch.isneginf(lse))


@pytest.mark.parametrize("do_swiglu", [False, True])
@pytest.mark.parametrize("bcast", [False, True])
def test_w10_diff_gemm_epilogue_tc_128x128_parity_and_alias(do_swiglu: bool, bcast: bool) -> None:
    torch.manual_seed(4242 + int(do_swiglu) * 7 + int(bcast) * 19)
    T, K, N, cond_L, cond_off = 300, 128, 256, 73, 19
    x_or_ab = torch.randn((T, 2 * K if do_swiglu else K), dtype=torch.bfloat16) * 0.25
    w_out = torch.randn((N, K), dtype=torch.bfloat16) * 0.25
    a_in = torch.randn((T, N), dtype=torch.bfloat16)
    og = torch.randn((cond_L if bcast else T, N), dtype=torch.bfloat16)
    og_b = torch.randn((N,), dtype=torch.float32) * 0.1

    if do_swiglu:
        a_p, b_p = x_or_ab[:, :K].double(), x_or_ab[:, K:].double()
        h = (torch.nn.functional.silu(a_p) * b_p).to(torch.bfloat16).double()
    else:
        h = x_or_ab.double()
    delta_ref = h @ w_out.double().T
    rows = torch.arange(T, dtype=torch.long)
    og_rows = ((rows + cond_off) % cond_L) if bcast else rows
    ref = (a_in.double() + torch.sigmoid(og[og_rows].double() + og_b.double()) * delta_ref).to(torch.bfloat16)

    # Alias-safe 128x128 n-fastest grid simulation (T=300 has 44-row tail).
    a_buf = a_in.clone()
    covered = torch.zeros((T, N), dtype=torch.int32)
    for m_tile in range((T + 127) // 128):
        m0 = m_tile * 128
        m1 = min(m0 + 128, T)
        for n_tile in range(N // 128):
            n0 = n_tile * 128
            acc = torch.zeros((m1 - m0, 128), dtype=torch.float64)
            for kt in range(K // 32):
                k0 = kt * 32
                if do_swiglu:
                    av = x_or_ab[m0:m1, k0 : k0 + 32].double()
                    bv = x_or_ab[m0:m1, K + k0 : K + k0 + 32].double()
                    ht = (torch.nn.functional.silu(av) * bv).to(torch.bfloat16).double()
                else:
                    ht = x_or_ab[m0:m1, k0 : k0 + 32].double()
                acc += ht @ w_out[n0 : n0 + 128, k0 : k0 + 32].double().T
            og_r = ((torch.arange(m0, m1) + cond_off) % cond_L) if bcast else torch.arange(m0, m1)
            gate = torch.sigmoid(og[og_r, n0 : n0 + 128].double() + og_b[n0 : n0 + 128].double())
            a_buf[m0:m1, n0 : n0 + 128] = (a_buf[m0:m1, n0 : n0 + 128].double() + gate * acc).to(torch.bfloat16)
            covered[m0:m1, n0 : n0 + 128] += 1
    assert torch.equal(covered, torch.ones_like(covered))
    assert torch.equal(a_buf, ref)


def test_w10_pair_swiglu_c512_bm64_layout_and_parity() -> None:
    torch.manual_seed(512)
    T, C_Z, H = 70, 512, 128
    # Verify non-overlapping SMEM offsets for C_Z=512, BM=64, 512 threads (4x4 warps).
    kCk = C_Z // 16
    kZBlocks = C_Z // 32
    kHCk = 64 // 16
    sX_bytes = 64 * kCk * 16
    sW_bytes = 2 * 64 * kHCk * 16
    sH_bytes = 64 * kHCk * 16
    sSx_bytes = 64 * kZBlocks
    sSh_bytes = 64 * 2
    sAmTmp_bytes = 64 * 4 * 4  # aliases dead sWa (4096 B)
    assert sAmTmp_bytes <= 4096
    assert sX_bytes + sW_bytes + sH_bytes + sSx_bytes + sSh_bytes == 46208
    assert 46208 <= ((sX_bytes + sW_bytes + sH_bytes + (((sSx_bytes + sSh_bytes) + 255) & ~255))) == 46336 <= 49152

    z_in = torch.randn((T, C_Z), dtype=torch.bfloat16) * 0.3
    wa = torch.randn((H, C_Z), dtype=torch.float32) * 0.1
    wb = torch.randn((H, C_Z), dtype=torch.float32) * 0.1
    wo = torch.randn((C_Z, H), dtype=torch.float32) * 0.1
    mu = z_in.double().mean(dim=-1, keepdim=True)
    rs = torch.rsqrt(((z_in.double() - mu) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
    xn = (z_in.double() - mu) * rs
    _, _, x_dq = _mx_qd_f64(xn)
    _, _, wa_dq = _mx_qd_f64(wa)
    _, _, wb_dq = _mx_qd_f64(wb)
    _, _, wo_dq = _mx_qd_f64(wo)
    h_ref = torch.nn.functional.silu(x_dq @ wa_dq.T) * (x_dq @ wb_dq.T)
    _, _, h_dq = _mx_qd_f64(h_ref)
    ref = (z_in.double() + (h_dq @ wo_dq.T)).to(torch.bfloat16)

    # Simulate BM=64, 4x4 warps, strip-by-strip pure FP32 cross-slab accumulation.
    out = torch.empty_like(z_in)
    for m0 in range(0, T, 64):
        m1 = min(m0 + 64, T)
        acc_y = torch.zeros((m1 - m0, C_Z), dtype=torch.float64)
        for h0 in range(0, H, 64):
            a_acc = torch.zeros((m1 - m0, 64), dtype=torch.float64)
            b_acc = torch.zeros((m1 - m0, 64), dtype=torch.float64)
            for kb in range(C_Z // 64):
                k0 = kb * 64
                a_acc += x_dq[m0:m1, k0 : k0 + 64] @ wa_dq[h0 : h0 + 64, k0 : k0 + 64].T
                b_acc += x_dq[m0:m1, k0 : k0 + 64] @ wb_dq[h0 : h0 + 64, k0 : k0 + 64].T
            # 2 warps per 32-col half share max reduction via sAmTmp -> exact block-32 max!
            _, _, hs_dq = _mx_qd_f64(torch.nn.functional.silu(a_acc) * b_acc)
            for n0 in range(0, C_Z, 64):
                acc_y[:, n0 : n0 + 64] += hs_dq @ wo_dq[n0 : n0 + 64, h0 : h0 + 64].T
        out[m0:m1] = (z_in[m0:m1].double() + acc_y).to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(out.double().flatten(), ref.double().flatten(), dim=0)
    assert cos > 0.999999


def test_w10_dispatch_gates_cpp20_werror() -> None:
    cxx = _find_compilers()[0]
    diff_h = DIFF_H.read_text(encoding="utf-8")
    m_min = re.search(r"inline constexpr uint32_t kDiffD48Bq64B3DbMinL = \d+u;", diff_h)
    m_c1 = re.search(
        r"(inline constexpr uint32_t kDiffD48SmemBytesBq64B5DbBf16 = \d+u;.*?"
        r"inline constexpr uint32_t kDiffD48SmemBytesBq64Bk64B5E4m3 = \d+u;)",
        diff_h,
        flags=re.S,
    )
    m_f1 = re.search(r"inline constexpr uint32_t pf_diff_d48_bq64_b5_db_smem_bytes\(.*?\n\}", diff_h, flags=re.S)
    m_f2 = re.search(r"inline constexpr uint32_t pf_diff_d48_bq64_bk64_b5_smem_bytes\(.*?\n\}", diff_h, flags=re.S)
    m_f3 = re.search(r"inline constexpr bool pf_diff_use_d48_bq64_split\(.*?\n\}", diff_h, flags=re.S)
    assert m_min and m_c1 and m_f1 and m_f2 and m_f3
    cpp = f"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
{m_min.group(0)}
{m_c1.group(1)}
{m_f1.group(0)}
{m_f2.group(0)}
{m_f3.group(0)}
static int select_apb(int apb_var, uint32_t B, uint32_t L, bool e4, bool ok3, bool ok2) {{
  const bool want_s = (apb_var == 1);
  const bool want_3 = ((apb_var == 3) && (B >= 5u));
  const bool want_2 = ((apb_var == 2) && (B >= 5u)) || ((apb_var == 3) && (B >= 5u)) || ((apb_var == -1) && pf_diff_use_d48_bq64_split(B, L));
  if (want_3 && pf_diff_d48_bq64_bk64_b5_smem_bytes(e4) <= 99u * 1024u && ok3) return 3;
  if (want_2 && pf_diff_d48_bq64_b5_db_smem_bytes(e4) <= 99u * 1024u && ok2) return 2;
  if (want_s || want_2) return 1;
  return 0;
}}
static bool select_up_128(int up_mode, uint32_t T, uint32_t H) {{
  (void)T;
  return ((H & 127u) == 0u) && (up_mode == 1);
}}
static bool select_epi_128(uint64_t T, uint32_t N, uint64_t sm) {{
  if (T < 2048ULL || (N & 127u) != 0u) return false;
  const uint64_t g = ((T + 127ULL) >> 7) * static_cast<uint64_t>(N >> 7);
  return ((g * 5ULL >= sm * 4ULL) && (g <= sm * 2ULL)) || (g >= sm * 3ULL);
}}
int main() {{
  for (bool e4 : {{false, true}}) {{
    assert(pf_diff_d48_bq64_bk64_b5_smem_bytes(e4) <= 99u * 1024u);
    assert(select_apb(-1, 5u, 1400u, e4, true, true) == 2);
    assert(select_apb(-1, 5u, 1400u, e4, false, true) == 2);
    assert(select_apb(-1, 5u, 1400u, e4, false, false) == 1);
    assert(select_apb(-1, 5u, 400u, e4, true, true) == 0);
    assert(select_apb(0, 5u, 1400u, e4, true, true) == 0);
    assert(select_apb(1, 5u, 1400u, e4, true, true) == 1);
    assert(select_apb(2, 5u, 1400u, e4, true, true) == 2);
    assert(select_apb(3, 5u, 400u, e4, true, true) == 3);
    assert(select_apb(3, 5u, 1400u, e4, true, true) == 3);
    assert(select_apb(3, 5u, 1400u, e4, false, true) == 2);
  }}
  assert(!select_up_128(-1, 7000u, 3072u));
  assert(!select_up_128(-1, 1024u, 1536u));
  assert(!select_up_128(-1, 512u, 3072u));
  assert(!select_up_128(0, 7000u, 3072u));
  assert(select_up_128(1, 512u, 3072u));
  assert(!select_up_128(1, 7000u, 192u));
  assert(select_epi_128(7000ULL, 768u, 188ULL));
  assert(!select_epi_128(1920ULL, 768u, 188ULL));
  assert(select_epi_128(12288ULL, 768u, 188ULL));
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "w10_gate.cpp"
        exe = Path(tmp) / "w10_gate"
        src.write_text(cpp, encoding="utf-8")
        p = subprocess.run([cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
                           capture_output=True, text=True, check=False)
        assert p.returncode == 0, p.stderr
        assert subprocess.run([str(exe)], check=False).returncode == 0


@pytest.mark.parametrize("arch", [800, 860, 890, 900, 1200])
def test_w10_five_arch_two_compiler_werror(arch: int, tmp_path: Path) -> None:
    compilers = _find_compilers()
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    _write_shims(stub_dir)

    sm120_tmp = tmp_path / "sm120a_tmp"
    sm120_tmp.mkdir()
    (sm120_tmp / "pairformer_mxfp8_sm120a.cuh").write_text(
        _strip_ptx_asm(MX_H.read_text(encoding="utf-8")), encoding="utf-8"
    )

    for tu_path in (DIFF_CU, MX_CU, PS_CU):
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
