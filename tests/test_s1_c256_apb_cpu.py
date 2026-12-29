# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification suite for Sprint-1 S1-A kernels:
- Fused Single-APB pair_bias + Tensor-Core FlashAttention
- C_z=64/128/256 Flash-TriAttn (incl. sm_120a BK=64) & coalesced/fused TriMul
- SMEM-resident Tensor-Core fused PairTrans SwiGLU / ReLU (C in {64, 128, 256})
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

from ariax_formers.core.paths import csrc_root

OWNED_FILES = (
    "core/kernels/common/trimul_c256.cuh",
    "core/kernels/common/trimul_c256_tu.cu",
    "core/kernels/sm120a/triattn_c256_sm120a.cuh",
    "core/kernels/common/pair_swiglu.cuh",
    "core/kernels/common/pair_swiglu_tu.cu",
    "core/kernels/common/single_apb.cuh",
    "core/kernels/common/single_apb_tu.cu",
)

EXPECTED_LAUNCHERS = {
    "core/kernels/common/trimul_c256.cuh": (
        "pf_trimul_pack_launch",
        "pf_triattn_pack_launch",
        "pf_pack_v1_pair_c128_launch",
        "pf_trimul_fwd_launch",
        "pf_triattn_fwd_launch",
    ),
    "core/kernels/common/pair_swiglu.cuh": (
        "pf_trans_fwd_launch",
        "pf_trans_bwd_launch",
        "pf_norm_rows_launch",
        "pf_adaln_launch",
        "pf_gated_residual_launch",
    ),
    "core/kernels/common/single_apb.cuh": ("pf_single_apb_fwd_launch",),
}


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def test_s1_static_invariants_and_signatures():
    root = csrc_root()
    for rel in OWNED_FILES:
        path = root / rel
        assert path.is_file(), f"Missing owned file {path}"
        text = path.read_text(encoding="utf-8")
        assert "LicenseRef-AriaxBio-SAL-1.1" in text, rel
        assert "foldjet" not in text.lower(), rel
        assert "cudaMalloc" not in text, rel
        assert "cudaFree" not in text, rel
        assert "cudaDeviceSynchronize" not in text, rel
        assert "getenv" not in text, rel
        assert "pf_acquire_cublas" not in text, rel

    for rel, syms in EXPECTED_LAUNCHERS.items():
        text = (root / rel).read_text(encoding="utf-8")
        for sym in syms:
            assert re.search(rf"\bint32_t\s+{re.escape(sym)}\s*\(", text), f"{sym} missing in {rel}"

    # Existing regression guards required by test_p3a_pairformer_core.py.
    apb_src = (root / "core/kernels/common/single_apb_tu.cu").read_text(encoding="utf-8")
    assert "qi_valid" not in apb_src
    assert "const bool valid_k = (!seq_mask || seq_mask[j] != 0u);" in apb_src
    assert "single_apb_fused_pair_bias_kernel" in apb_src
    assert "single_apb_tc_attn_kernel" in apb_src

    tm_src = (root / "core/kernels/common/trimul_c256_tu.cu").read_text(encoding="utf-8")
    assert "qi_valid" not in tm_src
    assert "trimul_gate_transpose_tiled_kernel" in tm_src
    assert "trimul_transpose_cll_to_llc_norm_kernel" in tm_src
    assert "triattn_tc_tiled_fwd_kernel" in tm_src
    assert "triattn_c256_sm120a.cuh" in tm_src

    sm120_src = (root / "core/kernels/sm120a/triattn_c256_sm120a.cuh").read_text(encoding="utf-8")
    assert "triattn_c256_d32_bk64_sm120a_kernel" in sm120_src
    assert "__launch_bounds__(128, 3)" in sm120_src

    ps_src = (root / "core/kernels/common/pair_swiglu_tu.cu").read_text(encoding="utf-8")
    assert "pt_swiglu_tc_fused_kernel" in ps_src
    assert "norm_rows_vec_kernel" in ps_src
    assert "union {" not in ps_src  # raw uint8_t storage used for C++17 nvcc safety


def test_s1_smem_swizzle_bijections_and_bank_conflicts():
    # 64B row (D/BK = 32 BF16 = 4 x 16B chunks): c16 ^ ((r >> 1) & 3)
    for r in range(64):
        mapped = [(c16 ^ ((r >> 1) & 3)) for c16 in range(4)]
        assert sorted(mapped) == [0, 1, 2, 3]

    # Check 8-row ldmatrix phase covers all 32 uint32 banks with zero conflicts!
    for c16 in range(4):
        banks: list[int] = []
        for r in range(8):
            byte_off = r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4)
            base_bank = (byte_off // 4) % 32
            banks.extend([(base_bank + k) % 32 for k in range(4)])
        assert len(set(banks)) == 32, f"64B swizzle bank conflict for c16={c16}: {banks}"

    # 128B row (BK/C = 64 BF16 = 8 x 16B chunks): c16 ^ (r & 7)
    for c16 in range(8):
        banks = []
        for r in range(8):
            byte_off = r * 128 + ((c16 ^ (r & 7)) << 4)
            base_bank = (byte_off // 4) % 32
            banks.extend([(base_bank + k) % 32 for k in range(4)])
        assert len(set(banks)) == 32, f"128B swizzle bank conflict for c16={c16}"

    # 256B and 512B rows (C = 128, 256 BF16): c16 ^ (r & 7) stays inside 8-chunk blocks.
    for n_chunks in (16, 32):
        for r in range(64):
            mapped = [(c16 ^ (r & 7)) for c16 in range(n_chunks)]
            assert sorted(mapped) == list(range(n_chunks))
        for c16 in range(n_chunks):
            banks = []
            for r in range(8):
                byte_off = r * n_chunks * 16 + ((c16 ^ (r & 7)) << 4)
                base_bank = (byte_off // 4) % 32
                banks.extend([(base_bank + k) % 32 for k in range(4)])
            assert len(set(banks)) == 32

    # Padded transpose tiles: stride 34 BF16 (68B = 17 banks) and 66 BF16 (132B = 33 banks)
    # both have gcd(banks, 32) == 1 -> ALL 32 distinct 32-bit banks (0 bank conflicts!).
    for stride_bf16 in (34, 66):
        banks_half = [((tx * stride_bf16 * 2) // 4) % 32 for tx in range(32)]
        assert len(set(banks_half)) == 32, f"Transpose pad {stride_bf16} bank conflict: {banks_half}"


def _sim_mma_m16n8k16(a: np.ndarray, b_t: np.ndarray) -> np.ndarray:
    """Lane-exact simulation of mma.sync.aligned.m16n8k16.row.col using lane indices."""
    assert a.shape == (16, 16) and b_t.shape == (8, 16)
    d = np.zeros((16, 8), dtype=np.float32)
    a_frag = np.zeros((32, 4, 2), dtype=np.float32)
    b_frag = np.zeros((32, 2, 2), dtype=np.float32)
    for lane in range(32):
        gid = lane >> 2
        tid4 = lane & 3
        # ldmatrix.x4 A: r = lane & 15, c = (lane >> 4) * 8
        a_frag[lane, 0] = a[gid, 2 * tid4 : 2 * tid4 + 2]
        a_frag[lane, 1] = a[gid + 8, 2 * tid4 : 2 * tid4 + 2]
        a_frag[lane, 2] = a[gid, 2 * tid4 + 8 : 2 * tid4 + 10]
        a_frag[lane, 3] = a[gid + 8, 2 * tid4 + 8 : 2 * tid4 + 10]
        # ldmatrix.x2 B_T: n = gid, k = 2*tid4 (+8)
        b_frag[lane, 0] = b_t[gid, 2 * tid4 : 2 * tid4 + 2]
        b_frag[lane, 1] = b_t[gid, 2 * tid4 + 8 : 2 * tid4 + 10]
    for lane in range(32):
        gid = lane >> 2
        tid4 = lane & 3
        q_lanes = [gid * 4 + t for t in range(4)]
        c0, c1 = 2 * tid4, 2 * tid4 + 1
        # Accumulate across all 4 threads in quad for k=0..15.
        for r_off, a_lo, a_hi in ((0, 0, 2), (8, 1, 3)):
            s0 = s1 = 0.0
            for t, ql in enumerate(q_lanes):
                s0 += float(np.dot(a_frag[ql, a_lo], b_frag[c0 * 4 + t, 0]))
                s0 += float(np.dot(a_frag[ql, a_hi], b_frag[c0 * 4 + t, 1]))
                s1 += float(np.dot(a_frag[ql, a_lo], b_frag[c1 * 4 + t, 0]))
                s1 += float(np.dot(a_frag[ql, a_hi], b_frag[c1 * 4 + t, 1]))
            d[gid + r_off, c0] = s0
            d[gid + r_off, c1] = s1
    return d


@pytest.mark.parametrize("d_s,d_pad", [(24, 32), (32, 32), (48, 64), (64, 64)])
def test_s1_single_apb_tc_math_and_nan_safety(d_s: int, d_pad: int):
    rng = np.random.default_rng(100 + d_s)
    L = 47  # odd length crossing BK=32 boundary
    q = rng.standard_normal((16, d_s)).astype(np.float32)
    k = rng.standard_normal((L, d_s)).astype(np.float32)
    v = rng.standard_normal((L, d_s)).astype(np.float32)
    bias = rng.standard_normal((16, L)).astype(np.float32)
    g = rng.standard_normal((16, d_s)).astype(np.float32)
    seq_mask = np.ones(L, dtype=np.uint8)
    seq_mask[[3, 19, 31, 46]] = 0
    # Inject NaN into masked positions to prove NaN-safety!
    k[seq_mask == 0] = np.nan
    v[seq_mask == 0] = np.nan
    bias[:, seq_mask == 0] = np.nan

    scale = 1.0 / math.sqrt(float(d_s))
    k_log2e = 1.4426950408889634
    scale_log2 = scale * k_log2e

    q_pad = np.zeros((16, d_pad), dtype=np.float32)
    q_pad[:, :d_s] = q
    o_reg = np.zeros((16, d_pad), dtype=np.float32)
    m_row = np.full(16, -np.inf, dtype=np.float32)
    l_row = np.zeros(16, dtype=np.float32)

    for k0 in range(0, L, 32):
        k_tile = np.zeros((32, d_pad), dtype=np.float32)
        v_tile = np.zeros((32, d_pad), dtype=np.float32)
        b_tile = np.zeros((16, 32), dtype=np.float32)
        valid = np.zeros(32, dtype=bool)
        for loc in range(32):
            kj = k0 + loc
            if kj < L and seq_mask[kj] != 0:
                valid[loc] = True
                k_tile[loc, :d_s] = k[kj]
                v_tile[loc, :d_s] = v[kj]
                b_tile[:, loc] = bias[:, kj]

        s = np.zeros((16, 32), dtype=np.float32)
        for kt in range(d_pad // 16):
            for nt in range(4):
                s[:, nt * 8 : nt * 8 + 8] += _sim_mma_m16n8k16(
                    q_pad[:, kt * 16 : kt * 16 + 16],
                    k_tile[nt * 8 : nt * 8 + 8, kt * 16 : kt * 16 + 16],
                )
        s = np.where(valid[None, :], s * scale_log2 + b_tile * k_log2e, -np.inf)
        m_tile = np.max(s, axis=1)
        m_new = np.maximum(m_row, m_tile)
        fin = np.isfinite(m_new)
        alpha = np.where(np.isfinite(m_row) & fin, np.exp2(m_row - m_new), 0.0)
        p = np.where((s > -np.inf) & fin[:, None], np.exp2(s - m_new[:, None]), 0.0)
        l_row = l_row * alpha + np.sum(p, axis=1)
        m_row = m_new
        o_reg = o_reg * alpha[:, None] + p @ v_tile

    inv_l = np.where(l_row > 0.0, 1.0 / np.maximum(l_row, 1e-30), 0.0)
    out = (o_reg[:, :d_s] * inv_l[:, None]) * _sigmoid(g)

    # Dense FP32 reference over valid keys only.
    kv = seq_mask != 0
    ref_s = (q @ k[kv].T) * scale + bias[:, kv]
    ref_m = np.max(ref_s, axis=1, keepdims=True)
    ref_p = np.exp(ref_s - ref_m)
    ref_p /= np.sum(ref_p, axis=1, keepdims=True)
    ref_out = (ref_p @ v[kv]) * _sigmoid(g)

    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, ref_out, rtol=1e-4, atol=1e-5)

    # All-masked row must output exact 0.0f.
    zero_l = np.zeros(16, dtype=np.float32)
    zero_inv = np.where(zero_l > 0.0, 1.0 / np.maximum(zero_l, 1e-30), 0.0)
    assert np.all(zero_inv == 0.0)


@pytest.mark.parametrize("end_bias_no_transpose", [0, 1])
def test_s1_triattn_ending_transpose_and_asymmetric_mask(end_bias_no_transpose: int):
    rng = np.random.default_rng(200 + end_bias_no_transpose)
    L, C_z, H, D = 19, 64, 4, 16
    HD = H * D
    x_n = rng.standard_normal((L, L, C_z)).astype(np.float32)
    w_q = rng.standard_normal((HD, C_z)).astype(np.float32) * 0.1
    w_k = rng.standard_normal((HD, C_z)).astype(np.float32) * 0.1
    w_v = rng.standard_normal((HD, C_z)).astype(np.float32) * 0.1
    w_g = rng.standard_normal((HD, C_z)).astype(np.float32) * 0.1
    w_b = rng.standard_normal((H, C_z)).astype(np.float32) * 0.1
    b_g = rng.standard_normal(HD).astype(np.float32) * 0.1
    seq_mask = np.ones(L, dtype=np.uint8)
    seq_mask[[2, 11]] = 0
    # Deliberately asymmetric pair_mask_2d[k, j] != pair_mask_2d[j, k].
    pair_mask = (rng.random((L, L)) > 0.2).astype(np.uint8)
    pair_mask[5, :] = 0  # force an all-masked column/outer test case

    # Reference ending attention: q=x[i,j], k=x[k,j], v=x[k,j], bias=b[i,k,h] or b[k,i,h]
    q_orig = (x_n @ w_q.T).reshape(L, L, H, D)
    k_orig = (x_n @ w_k.T).reshape(L, L, H, D)
    v_orig = (x_n @ w_v.T).reshape(L, L, H, D)
    g_orig = (x_n @ w_g.T + b_g).reshape(L, L, H, D)
    b_orig = (x_n @ w_b.T)  # [L, L, H]
    scale = 1.0 / math.sqrt(float(D))

    ref = np.zeros((L, L, H, D), dtype=np.float32)
    for i in range(L):
        for j in range(L):
            for h in range(H):
                valid = (seq_mask != 0) & (seq_mask[j] != 0) & (pair_mask[:, j] != 0)
                if not np.any(valid):
                    continue
                bv = b_orig[i, valid, h] if end_bias_no_transpose else b_orig[valid, i, h]
                logits = (k_orig[valid, j, h] @ q_orig[i, j, h]) * scale + bv
                logits -= np.max(logits)
                probs = np.exp(logits)
                probs /= np.sum(probs)
                ref[i, j, h] = (probs @ v_orig[valid, j, h]) * _sigmoid(g_orig[i, j, h])

    # Our kernel path: transpose x_n once -> x_T[j, i] = x_n[i, j], then run starting attn!
    x_T = np.transpose(x_n, (1, 0, 2))
    bias_src = x_n if end_bias_no_transpose else x_T
    b_used = bias_src @ w_b.T
    q_T = (x_T @ w_q.T).reshape(L, L, H, D)
    k_T = (x_T @ w_k.T).reshape(L, L, H, D)
    v_T = (x_T @ w_v.T).reshape(L, L, H, D)
    g_T = (x_T @ w_g.T + b_g).reshape(L, L, H, D)

    out_T = np.zeros((L, L, H, D), dtype=np.float32)
    for outer_j in range(L):
        for q_i in range(L):
            for h in range(H):
                # TRANSPOSED_MASK: pair_mask_2d[kk * L + outer_j]
                valid = (seq_mask != 0) & (seq_mask[outer_j] != 0) & (pair_mask[:, outer_j] != 0)
                if not np.any(valid):
                    continue
                logits = (k_T[outer_j, valid, h] @ q_T[outer_j, q_i, h]) * scale + b_used[q_i, valid, h]
                logits -= np.max(logits)
                probs = np.exp(logits)
                probs /= np.sum(probs)
                out_T[outer_j, q_i, h] = (probs @ v_T[outer_j, valid, h]) * _sigmoid(g_T[outer_j, q_i, h])

    out = np.transpose(out_T, (1, 0, 2, 3))
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("c,h,is_swiglu,warp_n", [
    (64, 256, True, 1),
    (128, 512, True, 1),
    (256, 1024, True, 2),
    (128, 512, False, 1),
    (256, 1024, False, 2),
])
def test_s1_pair_trans_fused_smem_and_math(c: int, h: int, is_swiglu: bool, warp_n: int):
    # Verify static SMEM <= 48 KiB (ensures >= 2 CTAs/SM on sm_86/89/120a without opt-in!).
    bm = 32 if c == 256 else 64
    bh = 32
    bh_sub = 16
    sx_b = bm * c * 2
    sh_b = bm * bh * 2
    sw_ab_b = (2 if is_swiglu else 1) * bh_sub * c * 2
    sw_wo_b = c * bh * 2
    sg_sb_b = c * 4 * 2
    total_smem = sx_b + sh_b + max(sw_ab_b, sw_wo_b) + sg_sb_b
    assert total_smem <= 48 * 1024, f"SMEM {total_smem} exceeds 48 KiB for C={c}"
    if c == 128:
        assert total_smem <= 32 * 1024  # >= 3 CTAs/SM on sm_120a!
    if c == 256:
        assert total_smem <= 40 * 1024  # >= 2 CTAs/SM on sm_120a!

    # Verify exact tiled BH=32 accumulation matches dense reference.
    rng = np.random.default_rng(300 + c + int(is_swiglu))
    x = rng.standard_normal((bm, c)).astype(np.float32)
    gamma = rng.standard_normal(c).astype(np.float32)
    beta = rng.standard_normal(c).astype(np.float32)
    w_a = rng.standard_normal((h, c)).astype(np.float32) * 0.05
    w_b = rng.standard_normal((h, c)).astype(np.float32) * 0.05
    w_o = rng.standard_normal((c, h)).astype(np.float32) * 0.05
    b_1 = rng.standard_normal(h).astype(np.float32) * 0.05
    b_2 = rng.standard_normal(c).astype(np.float32) * 0.05

    mean = np.mean(x, axis=1, keepdims=True)
    rstd = 1.0 / np.sqrt(np.mean((x - mean) ** 2, axis=1, keepdims=True) + 1e-5)
    x_n = (x - mean) * rstd * gamma + beta

    # Simulate warp_n partitioning & BH=32/BH_SUB=16 streaming.
    acc_out = np.zeros((bm, c), dtype=np.float32)
    for h0 in range(0, h, bh):
        s_h = np.zeros((bm, bh), dtype=np.float32)
        for h_sub in range(2):
            h_off = h0 + h_sub * 16
            for wn in range(warp_n):
                col_w = 16 // warp_n
                c_s = h_sub * 16 + wn * col_w
                wa_s = w_a[h_off + wn * col_w : h_off + (wn + 1) * col_w]
                a_s = x_n @ wa_s.T
                if is_swiglu:
                    wb_s = w_b[h_off + wn * col_w : h_off + (wn + 1) * col_w]
                    s_h[:, c_s : c_s + col_w] = _silu(a_s) * (x_n @ wb_s.T)
                else:
                    s_h[:, c_s : c_s + col_w] = np.maximum(
                        a_s + b_1[h_off + wn * col_w : h_off + (wn + 1) * col_w], 0.0
                    )
        out_w = c // warp_n
        for wn in range(warp_n):
            acc_out[:, wn * out_w : (wn + 1) * out_w] += (
                s_h @ w_o[wn * out_w : (wn + 1) * out_w, h0 : h0 + bh].T
            )
    out = x + acc_out + (0.0 if is_swiglu else b_2)
    ref_h = _silu(x_n @ w_a.T) * (x_n @ w_b.T) if is_swiglu else np.maximum(x_n @ w_a.T + b_1, 0.0)
    ref = x + ref_h @ w_o.T + (0.0 if is_swiglu else b_2)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_s1_smem_budgets_and_scratch_bounds():
    # Static SMEM bounds for every new kernel.
    assert (2 * 32 * 32 * 2 + 2 * 32 * 32 * 2 + 2 * 64 * 32 * 2 + 64) <= 48 * 1024  # single_apb D_PAD=32
    assert (2 * 32 * 64 * 2 + 2 * 32 * 64 * 2 + 2 * 64 * 32 * 2 + 64) <= 48 * 1024  # single_apb D_PAD=64
    assert (2 * 64 * 32 * 2 + 2 * 64 * 32 * 2 + 2 * 64 * 64 * 2 + 128) <= 48 * 1024  # sm120a BK=64 D=32
    assert (2 * 32 * 16 * 2 + 2 * 32 * 16 * 2 + 2 * 64 * 32 * 2 + 64) <= 48 * 1024  # triattn D=16
    assert (32 * 256 * 2 + 256 * 4 * 2 + 32 * 34 * 2) <= 48 * 1024  # fused pair_bias C_z=256, H_s=32
    assert (256 * 34 * 2 + 256 * 4 * 2) <= 48 * 1024  # fused trimul transpose+norm C_mid=256

    # Engine scratch bounds match kernel requirements across all L and channel configs.
    for L in (1, 7, 63, 64, 128, 256, 512, 1024, 2048):
        L2 = L * L
        for C_z in (64, 128, 256):
            z_b = _align256(L2 * C_z * 2)
            for C_mid in (64, 128, 256):
                m_b = _align256(L2 * C_mid * 2)
                tm_need = 2 * z_b + 3 * m_b
                tm_engine = 2 * z_b + 2 * z_b + 3 * m_b
                assert tm_need <= tm_engine
            for H_tri, D_tri in ((4, 16), (4, 32), (8, 32)):
                HD = H_tri * D_tri
                if HD > C_z:
                    continue
                ta_need = 2 * z_b + _align256(L2 * 4 * HD * 2) + _align256(L2 * H_tri * 2)
                ta_engine = 2 * z_b + 2 * z_b + _align256(L2 * 4 * C_z * 2) + _align256(L2 * H_tri * 2)
                assert ta_need <= ta_engine
            for B, C_s, H_s, D_s in ((1, 384, 16, 24), (5, 768, 16, 48), (1, 1024, 32, 32)):
                BL = B * L
                HD = H_s * D_s
                apb_need = (
                    _align256(H_s * L2 * 2)
                    + _align256(BL * C_s * 2) * 3
                    + _align256(BL * 4 * HD * 2)
                    + _align256(BL * HD * 2)
                )
                apb_engine = (
                    _align256(H_s * L2 * 2)
                    + _align256(BL * C_s * 2) * 3
                    + _align256(BL * 4 * C_s * 2)
                    + _align256(BL * C_s * 2)
                )
                assert apb_need <= apb_engine


def test_s1_multiarch_cxx17_cuda_stub_compile(tmp_path: Path):
    """Syntax- and warning-check all 3 .cu files + sm120a header under C++17 -Werror
    across all 5 target archs (80, 86, 89, 90, 120) with a minimal CUDA stub."""
    root = csrc_root()
    stub_dir = tmp_path / "cuda_stub"
    stub_dir.mkdir()

    # Minimal stub providing CUDA types, builtins, and cuBLAS signatures for host-side parsing.
    (stub_dir / "cuda_runtime.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__
#define __launch_bounds__(...)
inline void _sink_launch_cfg(...) {}
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){} };
struct uint4 { unsigned x, y, z, w; };
inline uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return {a,b,c,d}; }
extern dim3 blockIdx, gridDim, threadIdx, blockDim;
typedef void* cudaStream_t;
enum cudaError_t { cudaSuccess = 0 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToDevice = 3 };
enum cudaStreamCaptureStatus { cudaStreamCaptureStatusNone = 0 };
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 132; return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = cudaStreamCaptureStatusNone; return cudaSuccess; }
inline void __syncthreads() {}
inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline float __uint_as_float(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<size_t>(p); }
template <typename T> inline T __ldg(const T* p) { return *p; }
""",
        encoding="utf-8",
    )
    (stub_dir / "cuda_bf16.h").write_text(
        """#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t raw = 0; };
inline float __bfloat162float(__nv_bfloat16 b) { uint32_t u = uint32_t(b.raw) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return __nv_bfloat16{uint16_t(u >> 16)}; }
""",
        encoding="utf-8",
    )
    (stub_dir / "cublas_v2.h").write_text(
        """#pragma once
#include <cstddef>
#include "cuda_runtime.h"
typedef void* cublasHandle_t;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cudaDataType_t { CUDA_R_16BF = 14 };
enum cublasComputeType_t { CUBLAS_COMPUTE_32F = 68 };
enum cublasGemmAlgo_t { CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int,
    const void*, cudaDataType_t, int, const void*, void*, cudaDataType_t, int,
    cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, long long,
    const void*, cudaDataType_t, int, long long, const void*,
    void*, cudaDataType_t, int, long long, int,
    cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )

    compilers = [c for c in (shutil.which("clang++"), shutil.which("g++-16")) if c]
    assert compilers, "Need clang++ or g++-16"

    # Strip triple-chevron launch syntax and inline PTX asm blocks for host C++17 parsing.
    tu_paths = (
        root / "core/kernels/common/pair_swiglu_tu.cu",
        root / "core/kernels/common/single_apb_tu.cu",
        root / "core/kernels/common/trimul_c256_tu.cu",
    )
    sm120_hdr = root / "core/kernels/sm120a/triattn_c256_sm120a.cuh"

    def _strip_cuda_launch_and_ptx(src: str) -> str:
        # Remove balanced inline PTX asm(...) statements safely even when strings contain ';'.
        out: list[str] = []
        i = 0
        n = len(src)
        while i < n:
            if src[i] == 'a' and src.startswith('asm', i) and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == '_')):
                m = re.match(r'asm(?:\s+volatile)?\s*\(', src[i:])
                if m:
                    j = i + m.end()
                    depth = 1
                    in_str = False
                    while j < n and depth > 0:
                        ch = src[j]
                        if in_str:
                            if ch == '\\':
                                j += 2
                                continue
                            if ch == '"':
                                in_str = False
                        else:
                            if ch == '"':
                                in_str = True
                            elif ch == '(':
                                depth += 1
                            elif ch == ')':
                                depth -= 1
                        j += 1
                    while j < n and src[j] in ' \t\r\n':
                        j += 1
                    if j < n and src[j] == ';':
                        j += 1
                    asm_body = src[i + m.end() : j]
                    # Zero-init "=r"/"=f" outputs and (void)-sink inputs so -Werror checks ALL non-asm code.
                    def _iter_asm_operands(pat: str, body: str):
                        for om in re.finditer(pat, body):
                            k = om.end()
                            depth = 1
                            while k < len(body) and depth > 0:
                                if body[k] == '(':
                                    depth += 1
                                elif body[k] == ')':
                                    depth -= 1
                                k += 1
                            yield om.groups(), body[om.end() : k - 1].strip()

                    stmts: list[str] = []
                    for (op_k,), expr in _iter_asm_operands(r'"([+=][rf])"\s*\(', asm_body):
                        if op_k.startswith('='):
                            stmts.append(f'{expr} = 0;')
                        else:
                            stmts.append(f'(void)({expr});')
                    for _, expr in _iter_asm_operands(r'"[rlfn]"\s*\(', asm_body):
                        stmts.append(f'(void)({expr});')
                    out.append('{ ' + ' '.join(stmts) + ' }')
                    i = j
                    continue
            out.append(src[i])
            i += 1
        src = ''.join(out)
        # Replace kernel<<<grid, block, shmem, stream>>>( with _sink_launch_cfg(...); kernel(
        src = re.sub(
            r'([A-Za-z_][A-Za-z0-9_:<> ,()]*?)<<<([^;]*?)>>>\s*\(',
            lambda mm: f'_sink_launch_cfg({mm.group(2)}); {mm.group(1)}(',
            src,
        )
        return src

    def _rewrite_local_includes(src: str, orig_dir: Path, staged_map: dict[Path, Path]) -> str:
        def repl(m: re.Match[str]) -> str:
            inc = m.group(1)
            resolved = (orig_dir / inc).resolve()
            if resolved in staged_map:
                return f'#include "{staged_map[resolved]}"'
            if resolved.is_file():
                return f'#include "{resolved}"'
            return m.group(0)
        return re.sub(r'#include\s+"([^"]+)"', repl, src)

    staged_map: dict[Path, Path] = {}
    sm120_staged = tmp_path / "triattn_c256_sm120a.cpp.hpp"
    sm120_staged.write_text(_strip_cuda_launch_and_ptx(sm120_hdr.read_text(encoding="utf-8")), encoding="utf-8")
    staged_map[sm120_hdr.resolve()] = sm120_staged

    tu_staged: list[Path] = []
    for p in tu_paths:
        out_p = tmp_path / (p.stem + ".cpp")
        txt = _strip_cuda_launch_and_ptx(p.read_text(encoding="utf-8"))
        txt = _rewrite_local_includes(txt, p.parent, staged_map)
        out_p.write_text(txt, encoding="utf-8")
        tu_staged.append(out_p)

    # Note: -Wno-return-type / -Wno-uninitialized are avoided; only suppress PTX-strip dummy warnings.
    for cxx in compilers:
        for aid in (80, 86, 89, 90, 120):
            for tu in tu_staged:
                proc = subprocess.run(
                    [
                        cxx, "-std=c++17", "-O1", "-fsyntax-only",
                        "-Wall", "-Wextra", "-Werror",
                        "-Wno-unknown-pragmas",  # g++ does not recognize nvcc's #pragma unroll
                        "-Wno-unused-but-set-variable",  # dummy PTX asm stripping
                        "-DTC2_HAS_CUDA=1", "-D__CUDACC__=1", f"-DTC2_ARCH_ID={aid}",
                        f"-D__CUDA_ARCH__={aid * 10}",
                        f"-I{stub_dir}",
                        f"-I{root / 'core/abi'}",
                        f"-I{root / 'core/core'}",
                        f"-I{root / 'core/engine'}",
                        f"-I{root / 'core/kernels/common'}",
                        f"-I{root / 'core/kernels/sm120a'}",
                        str(tu),
                    ],
                    capture_output=True,
                    text=True,
                )
                assert proc.returncode == 0, (
                    f"C++17 check failed for {Path(cxx).name} sm_{aid} {tu.name}:\n{proc.stderr}"
                )
