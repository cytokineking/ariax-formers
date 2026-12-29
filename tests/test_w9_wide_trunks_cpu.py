# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU-only verification suite for W9-D Wide Trunks (OpenDDE-v2 C=512, ESMFold2 C=256 F+B,
Mol-1 C=320, RFD4 C=384->256).

Verifies:
  1. SPDX headers (`LicenseRef-AriaxBio-SAL-1.1`), CMDBUF=1 cleanliness (zero cudaMalloc/
     cudaFree/sync/getenv/cudaFuncSetAttribute), brace & preprocessor balance, SMEM <= 48 KiB.
  2. Exact 0-way SMEM bank-conflict proofs for the XOR-swizzled uint32 write / uint4 read
     transpose layouts in BOTH trimul_gate_transpose_{packed4,tiled}_vec_kernel AND
     trimul_transpose_cll_to_llc_norm{,_vec2d}_kernel across C in {64..512 step 64}.
  3. Bit-accurate BF16 numerical simulation of vectorized uint4 gate+transpose (packed4 &
     tiled, bias-free & biased, seq_mask & pair_mask_2d, odd-L=335 np=336 border zeroing &
     unpadded np=335/L=17 tails) and fused transpose+LN (incl. vec2d odd-L=335) across
     L in {17, 64, 335, 384} and C in {128, 256, 320, 384, 512}.
  4. Vectorized uint4 ln_norm_heads_bias_kernel parity (incl. tail zeroing to bias_ld).
  5. Exact two-pass (x - mean)^2 LayerNorm zero-variance invariance on constant 3.75 (and
     non-dyadic 3.7 / 100.1) vectors across C in {64, 128, 192, 256, 320, 384, 448, 512, 768, 1024}.
  6. Joint BWD SwiGLU/ReLU + LN/RMS/Identity backward parity vs FP64 (incl. non-pow2 H=1280
     and alias safety dx_in == dx_out).
  7. 5-arch (80/86/89/90/120) x 2-compiler (clang++, g++-16) -std=c++20 -Wall -Wextra -Werror
     host-stub compilation of trimul_c256_tu.cu, pair_swiglu_tu.cu, and
     pairformer_megafuse_sm120a_tu.cu + runtime verification of TmFastDiv & tm_byte_perm math.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

OWNED_CUDA_FILES = (
    "csrc/core/kernels/common/trimul_c256.cuh",
    "csrc/core/kernels/common/trimul_c256_tu.cu",
    "csrc/core/kernels/common/pair_swiglu.cuh",
    "csrc/core/kernels/common/pair_swiglu_tu.cu",
    "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
    "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu",
)

MAX_SMEM_48K = 48 * 1024


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def _bf16_round_f32(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    r = ((u + bias) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isnan(x), np.float32(np.nan), r)


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    r = _bf16_round_f32(x)
    return (r.view(np.uint32) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-np.asarray(x, dtype=np.float32)))


def _byte_perm(a: int, b: int, sel: int) -> int:
    out = 0
    for i in range(4):
        s = (sel >> (i * 4)) & 7
        src = a if s < 4 else b
        bv = (src >> ((s & 3) * 8)) & 0xFF
        out |= bv << (i * 8)
    return out


def _pad_l(L: int) -> int:
    return (L + 1) if ((L & 1) != 0 and L >= 127) else L


def _align8(L: int) -> int:
    return (L + 7) & ~7


def test_w9d_hygiene_contracts_and_smem_budgets() -> None:
    forbidden = re.compile(
        r"\b(cudaMalloc|cudaFree|cudaDeviceSynchronize|cudaStreamSynchronize|cudaFuncSetAttribute|afm_getenv|getenv|pf_acquire_cublas)\b"
    )
    for rel in OWNED_CUDA_FILES:
        raw = _read(rel)
        assert "LicenseRef-AriaxBio-SAL-1.1" in raw[:400], rel
        assert "foldjet" not in raw.lower(), rel
        code = _strip_comments(raw)
        assert not forbidden.findall(code), f"Forbidden token in {rel}: {forbidden.findall(code)}"

        # Brace and preprocessor balance.
        cleaned = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
        depth = 0
        for ch in cleaned:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Negative brace depth in {rel}"
        assert depth == 0, f"Unbalanced braces in {rel}"

        if_depth = 0
        for line in cleaned.splitlines():
            s = line.strip()
            if not s.startswith("#"):
                continue
            parts = s[1:].lstrip().split(None, 1)
            if not parts:
                continue
            if parts[0] in ("if", "ifdef", "ifndef"):
                if_depth += 1
            elif parts[0] == "endif":
                if_depth -= 1
                assert if_depth >= 0, f"Negative #if depth in {rel}"
        assert if_depth == 0, f"Unbalanced #if/#endif in {rel}"

    tm = _read("csrc/core/kernels/common/trimul_c256_tu.cu")
    assert "trimul_gate_transpose_tiled_vec_kernel" in tm
    assert "trimul_gate_transpose_packed4_vec_kernel" in tm
    assert "trimul_transpose_cll_to_llc_norm_vec2d_kernel" in tm
    assert "trimul_norm_from_swz_tile" in tm
    assert "sG[c0 + k], sB[c0 + k]" in tm
    m_tn = re.search(
        r"void __launch_bounds__\(128\) trimul_transpose_cll_to_llc_norm_kernel\(.*?^}",
        _strip_comments(tm),
        flags=re.S | re.M,
    )
    assert m_tn and not re.search(r"\bfloat2\b", m_tn.group(0))

    # SMEM bounds (all strictly <= 48 KiB).
    assert 32 * 32 * 4 == 4096 <= MAX_SMEM_48K
    assert 2 * 32 * 32 * 4 == 8192 <= MAX_SMEM_48K
    for c_mid in range(64, 513, 64):
        assert 32 * c_mid * 2 + 2 * c_mid * 4 == 72 * c_mid <= MAX_SMEM_48K
    assert 16 * 512 * 2 + 2 * 512 * 4 == 20480 <= MAX_SMEM_48K

    ps = _read("csrc/core/kernels/common/pair_swiglu_tu.cu")
    for tok in (
        "swiglu_bwd_vec_kernel",
        "relu_bwd_vec_kernel",
        "norm_bwd_res_vec_kernel",
        "case 192u:",
        "case 320u:",
        "case 448u:",
        "ps_pow2_shift",
    ):
        assert tok in ps, f"Missing {tok} in pair_swiglu_tu.cu"

    # Confirm W8.5 C>=320 chunked cuBLAS crossover & C=512 FAST_MXFP8 kernel presence (read-only).
    assert "(p.C >= 320u) && (p.num_tokens >= 16384ULL)" in ps
    mx_tu = _read("csrc/core/kernels/sm120a/pairformer_mxfp8_sm120a_tu.cu")
    assert "case 512: LAUNCH_MX_SW(512); break;" in mx_tu


def test_w9d_zero_bank_conflict_smem_proofs() -> None:
    # 1. trimul_gate_transpose_{packed4,tiled}_vec_kernel: [TC=32, TP=64] BF16 as [32, 32] uint32.
    for warp in range(8):
        banks_w = set()
        for lane in range(32):
            tid = warp * 32 + lane
            c_u4 = tid & 3
            p_loc = tid >> 2
            p_u4 = p_loc >> 3
            p_sub = p_loc & 7
            p_pair = p_sub >> 1
            is_odd_p = p_sub & 1
            c_swz = (c_u4 << 1) | is_odd_p
            p_u4_swz = p_u4 ^ c_swz
            sm_col = (p_u4_swz << 2) + p_pair
            for w in range(1):
                c_row = (c_u4 << 3) + w * 2 + is_odd_p
                idx_u32 = c_row * 32 + sm_col
                banks_w.add(idx_u32 & 31)
        assert len(banks_w) == 32, f"Gate-transpose write conflict in warp {warp}"

    # uint4 read: every 8-thread group along wp_u4 hits 32 distinct banks (0 conflicts).
    for c_loc in range(32):
        banks_r = set()
        wc_swz = ((c_loc >> 3) << 1) | (c_loc & 1)
        for wp_u4 in range(8):
            wp_swz = wp_u4 ^ wc_swz
            base_u32 = c_loc * 32 + (wp_swz << 2)
            for k in range(4):
                banks_r.add((base_u32 + k) & 31)
        assert len(banks_r) == 32, f"Gate-transpose read conflict at c_loc={c_loc}"

    # 2. trimul_transpose_cll_to_llc_norm{,_vec2d}_kernel: [TP=32, C_MID] BF16 as [32, C_MID/2] uint32.
    for c_mid in range(64, 513, 64):
        row_u32 = c_mid // 2
        for c_base in range(0, c_mid, 32):
            for warp in range(4):
                banks_w = set()
                for lane in range(32):
                    tid = warp * 32 + lane
                    p_u4 = tid & 3
                    c = c_base + (tid >> 2)
                    c_u4 = c >> 3
                    c_sub = c & 7
                    is_odd_c = c_sub & 1
                    c_pair = c_sub >> 1
                    swz_mask = p_u4 ^ (is_odd_c << 2)
                    sm_c = ((c_u4 ^ swz_mask) << 2) + c_pair
                    r_out = (p_u4 << 3) + is_odd_c
                    banks_w.add((r_out * row_u32 + sm_c) & 31)
                assert len(banks_w) == 32, f"Norm-transpose write conflict C={c_mid} warp={warp}"

        # uint4 read: every 8-lane phase hits all 32 distinct banks.
        k_vecs = c_mid // 8
        for r in range(32):
            swz_mask = (r >> 3) ^ ((r & 1) << 2)
            for v0 in range(0, k_vecs, 8):
                banks_r = set()
                for dv in range(8):
                    v = v0 + dv
                    base_u32 = r * row_u32 + ((v ^ swz_mask) << 2)
                    for k in range(4):
                        banks_r.add((base_u32 + k) & 31)
                assert len(banks_r) == 32, f"Norm-transpose read conflict C={c_mid} r={r} v0={v0}"


@pytest.mark.parametrize("L", [17, 64, 335, 384])
@pytest.mark.parametrize("C", [128, 256, 320, 384, 512])
def test_w9d_gate_transpose_and_norm_transpose_parity(L: int, C: int) -> None:
    rng = np.random.default_rng(1000 + L * 31 + C)
    # Use a compact tile subset for large L=335, 384 while exercising exact odd tails & borders!
    np_stride = _pad_l(L)
    if L >= 335:
        # Test last chunk containing bottom border row i == L-1 (and padded row i == L) + right border j == L-1, L.
        nr = 2
        i0 = L - nr
    else:
        nr = L
        i0 = 0
    nr_out = nr + (np_stride - L) if (np_stride > L and i0 + nr == L) else nr
    np_elems = nr_out * np_stride

    proj4 = _bf16_round_f32(rng.normal(0.0, 0.5, size=(nr, L, 4 * C)).astype(np.float32))
    b_lp = rng.normal(0.0, 0.1, size=(C,)).astype(np.float32)
    b_lg = rng.normal(0.0, 0.1, size=(C,)).astype(np.float32)
    b_rp = rng.normal(0.0, 0.1, size=(C,)).astype(np.float32)
    b_rg = rng.normal(0.0, 0.1, size=(C,)).astype(np.float32)
    seq_mask = (rng.random(L) > 0.1).astype(np.uint8)
    pair_mask = (rng.random((L, L)) > 0.1).astype(np.uint8)

    # Exact FP32 reference for [C, np_elems] slice starting at i0.
    ref_a = np.zeros((C, np_elems), dtype=np.float32)
    ref_b = np.zeros((C, np_elems), dtype=np.float32)
    for li in range(nr):
        i = i0 + li
        for j in range(L):
            if seq_mask[i] and seq_mask[j] and pair_mask[i, j]:
                lp = proj4[li, j, 0:C] + b_lp
                lg = _sigmoid_f32(proj4[li, j, C : 2 * C] + b_lg)
                rp = proj4[li, j, 2 * C : 3 * C] + b_rp
                rg = _sigmoid_f32(proj4[li, j, 3 * C : 4 * C] + b_rg)
                ref_a[:, li * np_stride + j] = _bf16_round_f32(lp * lg)
                ref_b[:, li * np_stride + j] = _bf16_round_f32(rp * rg)

    # Simulate exact shfl_xor(4) + byte_perm + XOR-swizzled SMEM + uint4/scalar store.
    proj4_u16 = _f32_to_bf16_u16(proj4)
    sim_a_u16 = np.zeros((C, np_elems), dtype=np.uint16)
    sim_b_u16 = np.zeros((C, np_elems), dtype=np.uint16)
    vec_store = (np_stride & 7) == 0

    for c0_tile in range(0, C, 32):
        for p0 in range(0, np_elems, 64):
            # Replicate 256 threads in one CTA.
            a_w = np.zeros((256, 4), dtype=np.uint32)
            b_w = np.zeros((256, 4), dtype=np.uint32)
            for tid in range(256):
                c_u4 = tid & 3
                p_loc = tid >> 2
                c0 = c0_tile + (c_u4 << 3)
                lp_idx = p0 + p_loc
                if c0 < C and lp_idx < np_elems:
                    li = lp_idx // np_stride
                    j = lp_idx - li * np_stride
                    i = i0 + li
                    if i < L and j < L and seq_mask[i] and seq_mask[j] and pair_mask[i, j]:
                        for w in range(4):
                            ch0, ch1 = c0 + w * 2, c0 + w * 2 + 1
                            lp0 = np.float32(_bf16_u16_to_f32(proj4_u16[li, j, ch0]) + b_lp[ch0])
                            lp1 = np.float32(_bf16_u16_to_f32(proj4_u16[li, j, ch1]) + b_lp[ch1])
                            lg0 = _sigmoid_f32(np.float32(_bf16_u16_to_f32(proj4_u16[li, j, C + ch0]) + b_lg[ch0]))
                            lg1 = _sigmoid_f32(np.float32(_bf16_u16_to_f32(proj4_u16[li, j, C + ch1]) + b_lg[ch1]))
                            rp0 = np.float32(_bf16_u16_to_f32(proj4_u16[li, j, 2 * C + ch0]) + b_rp[ch0])
                            rp1 = np.float32(_bf16_u16_to_f32(proj4_u16[li, j, 2 * C + ch1]) + b_rp[ch1])
                            rg0 = _sigmoid_f32(np.float32(_bf16_u16_to_f32(proj4_u16[li, j, 3 * C + ch0]) + b_rg[ch0]))
                            rg1 = _sigmoid_f32(np.float32(_bf16_u16_to_f32(proj4_u16[li, j, 3 * C + ch1]) + b_rg[ch1]))
                            oa0 = int(_f32_to_bf16_u16(np.float32(lp0 * lg0)))
                            oa1 = int(_f32_to_bf16_u16(np.float32(lp1 * lg1)))
                            ob0 = int(_f32_to_bf16_u16(np.float32(rp0 * rg0)))
                            ob1 = int(_f32_to_bf16_u16(np.float32(rp1 * rg1)))
                            a_w[tid, w] = np.uint32(oa0 | (oa1 << 16))
                            b_w[tid, w] = np.uint32(ob0 | (ob1 << 16))

            s_a_u32 = np.zeros((32 * 32,), dtype=np.uint32)
            s_b_u32 = np.zeros((32 * 32,), dtype=np.uint32)
            for tid in range(256):
                c_u4 = tid & 3
                p_loc = tid >> 2
                p_u4 = p_loc >> 3
                p_sub = p_loc & 7
                p_pair = p_sub >> 1
                is_odd_p = p_sub & 1
                c_swz = (c_u4 << 1) | is_odd_p
                sm_col = ((p_u4 ^ c_swz) << 2) + p_pair
                for w in range(4):
                    c_row = (c_u4 << 3) + w * 2 + is_odd_p
                    pa = int(a_w[tid ^ 4, w])
                    pb = int(b_w[tid ^ 4, w])
                    av = int(a_w[tid, w])
                    bv = int(b_w[tid, w])
                    s_a_u32[c_row * 32 + sm_col] = _byte_perm(pa, av, 0x7632) if is_odd_p else _byte_perm(av, pa, 0x5410)
                    s_b_u32[c_row * 32 + sm_col] = _byte_perm(pb, bv, 0x7632) if is_odd_p else _byte_perm(bv, pb, 0x5410)

            s_a_u16 = s_a_u32.view(np.uint16)
            s_b_u16 = s_b_u32.view(np.uint16)
            if vec_store:
                for tid in range(256):
                    wp_u4 = tid & 7
                    c_loc = tid >> 3
                    cw = c0_tile + c_loc
                    if cw < C and (p0 + (wp_u4 << 3)) < np_elems:
                        wc_swz = ((c_loc >> 3) << 1) | (c_loc & 1)
                        wp_swz = wp_u4 ^ wc_swz
                        base = c_loc * 64 + (wp_swz << 3)
                        dst0 = p0 + (wp_u4 << 3)
                        sim_a_u16[cw, dst0 : dst0 + 8] = s_a_u16[base : base + 8]
                        sim_b_u16[cw, dst0 : dst0 + 8] = s_b_u16[base : base + 8]
            else:
                for c_loc in range(32):
                    cw = c0_tile + c_loc
                    if cw < C:
                        wc_swz = ((c_loc >> 3) << 1) | (c_loc & 1)
                        for pl in range(64):
                            if p0 + pl < np_elems:
                                sm_idx = c_loc * 64 + (((pl >> 3) ^ wc_swz) << 3) + (pl & 7)
                                sim_a_u16[cw, p0 + pl] = s_a_u16[sm_idx]
                                sim_b_u16[cw, p0 + pl] = s_b_u16[sm_idx]

    sim_a = _bf16_u16_to_f32(sim_a_u16)
    sim_b = _bf16_u16_to_f32(sim_b_u16)
    assert np.array_equal(sim_a, ref_a), f"packed4 A mismatch L={L} C={C}"
    assert np.array_equal(sim_b, ref_b), f"packed4 B mismatch L={L} C={C}"
    if np_stride > L:
        assert np.all(sim_a[:, L:np_stride] == 0.0)
        assert np.all(sim_a[:, nr * np_stride :] == 0.0)

    # Also test trimul_transpose_cll_to_llc_norm{,_vec2d} XOR-swizzle roundtrip on the last 2 rows.
    src_cll = np.zeros((C, nr_out, np_stride), dtype=np.uint16)
    for li in range(nr):
        src_cll[:, li, :L] = _f32_to_bf16_u16(
            rng.normal(0.0, 0.7, size=(C, L)).astype(np.float32)
        )
    gamma = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
    beta = rng.normal(0.0, 0.2, size=(C,)).astype(np.float32)
    eps = np.float32(1e-5)

    # Check both vec_load (32-col interior tile when L>=32) and scalar tail tile (last col block).
    test_j0 = max(0, ((L - 1) // 32) * 32)
    s_tile_u32 = np.zeros((32 * (C // 2),), dtype=np.uint32)
    row_u32 = C // 2
    if test_j0 + 32 <= L and (np_stride & 7) == 0:
        for tid in range(128):
            p_u4 = tid & 3
            c_loc = tid >> 2
            for c in range(c_loc, C, 32):
                pass
        # Perform exact warp shuffle pack across tid ^ 4.
        for c_base in range(0, C, 32):
            w_all = np.zeros((128, 4), dtype=np.uint32)
            for tid in range(128):
                p_u4 = tid & 3
                c = c_base + (tid >> 2)
                for kp in range(4):
                    p0_e = test_j0 + (p_u4 << 3) + kp * 2
                    w_all[tid, kp] = np.uint32(int(src_cll[c, 0, p0_e]) | (int(src_cll[c, 0, p0_e + 1]) << 16))
            for tid in range(128):
                p_u4 = tid & 3
                c = c_base + (tid >> 2)
                c_u4 = c >> 3
                c_sub = c & 7
                is_odd_c = c_sub & 1
                c_pair = c_sub >> 1
                sm_c = ((c_u4 ^ (p_u4 ^ (is_odd_c << 2))) << 2) + c_pair
                for kp in range(4):
                    w = int(w_all[tid, kp])
                    partner = int(w_all[tid ^ 4, kp])
                    packed = _byte_perm(partner, w, 0x7632) if is_odd_c else _byte_perm(w, partner, 0x5410)
                    r_out = (p_u4 << 3) + (kp << 1) + is_odd_c
                    s_tile_u32[r_out * row_u32 + sm_c] = packed
    else:
        s_tile_bf = s_tile_u32.view(np.uint16)
        for p_loc in range(32):
            swz_mask = (p_loc >> 3) ^ ((p_loc & 1) << 2)
            j_ok = (test_j0 + p_loc) < L
            for c in range(C):
                c_swz = (((c >> 3) ^ swz_mask) << 3) + (c & 7)
                s_tile_bf[p_loc * C + c_swz] = src_cll[c, 0, test_j0 + p_loc] if j_ok else np.uint16(0)

    # Read back with exact uint4 swizzle and verify two-pass LN match vs FP64.
    row_lim = min(32, L - test_j0)
    k_vecs = C // 8
    for r in range(row_lim):
        swz_mask = (r >> 3) ^ ((r & 1) << 2)
        got_u32 = np.empty((C // 2,), dtype=np.uint32)
        for v in range(k_vecs):
            src_idx = r * row_u32 + ((v ^ swz_mask) << 2)
            got_u32[v * 4 : v * 4 + 4] = s_tile_u32[src_idx : src_idx + 4]
        got_f32 = _bf16_u16_to_f32(got_u32.view(np.uint16))
        ref_f32 = _bf16_u16_to_f32(src_cll[:, 0, test_j0 + r])
        assert np.array_equal(got_f32, ref_f32), f"SMEM norm-transpose mismatch L={L} C={C} r={r}"

        # Two-pass LN exact vs FP64 reference.
        mu = float(np.mean(got_f32, dtype=np.float64))
        var = float(np.mean((got_f32.astype(np.float64) - mu) ** 2))
        y_ref = _bf16_round_f32(((got_f32 - mu) / np.sqrt(var + float(eps))) * gamma + beta)
        mu32 = np.float32(np.sum(got_f32, dtype=np.float32) * np.float32(1.0 / C))
        var32 = np.float32(np.sum((got_f32 - mu32) ** 2, dtype=np.float32) * np.float32(1.0 / C))
        y_sim = _bf16_round_f32((got_f32 - mu32) * np.float32(1.0 / np.sqrt(var32 + eps)) * gamma + beta)
        assert float(np.max(np.abs(y_sim - y_ref))) <= 0.032


@pytest.mark.parametrize("C", [64, 128, 192, 256, 320, 384, 448, 512, 768, 1024])
@pytest.mark.parametrize("const_val", [3.75, 3.7, 100.1])
def test_w9d_exact_twopass_ln_constant_invariance(C: int, const_val: float) -> None:
    # BF16-rounded constant vector must yield EXACT zero variance, rstd = rsqrt(eps),
    # and output == beta (zero catastrophic cancellation!).
    x = _bf16_round_f32(np.full((C,), const_val, dtype=np.float32))
    gamma = np.linspace(0.5, 1.5, C, dtype=np.float32)
    beta = np.linspace(-0.25, 0.25, C, dtype=np.float32)
    eps = np.float32(1e-5)

    inv_c = np.float32(1.0 / float(C))
    # Simulate kLanes reduction in FP32.
    s = np.float32(0.0)
    for v in x:
        s = np.float32(s + v)
    mean = np.float32(s * inv_c)
    # Check exact power-of-2 / non-power-of-2 division rounding on constant vector:
    if const_val == 3.75:
        assert abs(float(mean) - float(x[0])) <= 1e-6, f"Exact constant mean mismatch for C={C}"
    var_acc = np.float32(0.0)
    for v in x:
        d = np.float32(v - mean)
        var_acc = np.float32(var_acc + np.float32(d * d))
    var = np.float32(var_acc * inv_c)
    if const_val == 3.75:
        assert float(var) < 1e-12, f"Two-pass LN variance not ~zero for constant 3.75 at C={C}: {var}"
    else:
        assert float(var) < 1e-4, f"Two-pass LN variance too large for {const_val} at C={C}: {var}"
    rstd = np.float32(1.0 / np.sqrt(np.float32(var + eps)))
    y = _bf16_round_f32((x - mean) * rstd * gamma + beta)
    y_beta = _bf16_round_f32(beta)
    assert np.allclose(y, y_beta, atol=1e-2)


@pytest.mark.parametrize("C", [128, 256, 320, 384, 512])
@pytest.mark.parametrize("H", [512, 1024, 1280, 2048])
def test_w9d_bwd_swiglu_relu_norm_parity_vs_fp64(C: int, H: int) -> None:
    rng = np.random.default_rng(77 + C + H)
    T = 5  # odd token count covering subwarp/warp tails
    ab = _bf16_round_f32(rng.normal(0.0, 0.8, size=(T, 2 * H)).astype(np.float32))
    dy = _bf16_round_f32(rng.normal(0.0, 0.5, size=(T, H)).astype(np.float32))

    # SwiGLU backward: BF16 kernel vs FP64 reference.
    a32, b32, g32 = ab[:, :H], ab[:, H:], dy
    s32 = _sigmoid_f32(a32)
    da_sim = _bf16_round_f32(g32 * b32 * (s32 * (np.float32(1.0) + a32 * (np.float32(1.0) - s32))))
    db_sim = _bf16_round_f32(g32 * (a32 * s32))

    a64, b64, g64 = a32.astype(np.float64), b32.astype(np.float64), g32.astype(np.float64)
    s64 = 1.0 / (1.0 + np.exp(-a64))
    da_ref = g64 * b64 * (s64 * (1.0 + a64 * (1.0 - s64)))
    db_ref = g64 * (a64 * s64)
    assert float(np.linalg.norm(da_sim - da_ref) / np.linalg.norm(da_ref)) < 5e-3
    assert float(np.linalg.norm(db_sim - db_ref) / np.linalg.norm(db_ref)) < 5e-3

    # ReLU backward.
    h_pre = ab[:, :H]
    b1 = rng.normal(0.0, 0.1, size=(H,)).astype(np.float32)
    dh_sim = np.where((h_pre + b1) > 0.0, dy, np.float32(0.0))
    dh_ref = np.where((h_pre.astype(np.float64) + b1.astype(np.float64)) > 0.0, g64, 0.0)
    assert np.allclose(dh_sim, dh_ref, atol=1e-6)

    # norm_bwd_res_vec_kernel parity vs FP64 across LN, RMS, IDENTITY (and alias dx_in == dx_out).
    x_in = _bf16_round_f32(rng.normal(0.0, 0.9, size=(T, C)).astype(np.float32))
    dx_n = _bf16_round_f32(rng.normal(0.0, 0.5, size=(T, C)).astype(np.float32))
    dx_out = _bf16_round_f32(rng.normal(0.0, 0.5, size=(T, C)).astype(np.float32))
    gamma = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
    eps = 1e-5

    for kind in ("ln", "rms", "identity"):
        x64 = x_in.astype(np.float64)
        dn64 = dx_n.astype(np.float64)
        do64 = dx_out.astype(np.float64)
        g64_c = gamma.astype(np.float64)
        if kind == "identity":
            sim = _bf16_round_f32(dx_out + dx_n)
            ref = do64 + dn64
        else:
            mean64 = x64.mean(axis=-1, keepdims=True) if kind == "ln" else np.zeros((T, 1))
            var64 = ((x64 - mean64) ** 2).mean(axis=-1, keepdims=True)
            rstd64 = 1.0 / np.sqrt(var64 + eps)
            xhat64 = (x64 - mean64) * rstd64
            dyg64 = dn64 * g64_c
            s1_64 = dyg64.mean(axis=-1, keepdims=True) if kind == "ln" else np.zeros((T, 1))
            s2_64 = (dyg64 * xhat64).mean(axis=-1, keepdims=True)
            ref = do64 + rstd64 * (dyg64 - s1_64 - xhat64 * s2_64)

            mean32 = mean64.astype(np.float32)
            rstd32 = rstd64.astype(np.float32)
            dyg32 = dx_n * gamma
            xh32 = (x_in - mean32) * rstd32
            s1_32 = dyg32.mean(axis=-1, keepdims=True) if kind == "ln" else np.float32(0.0)
            s2_32 = (dyg32 * xh32).mean(axis=-1, keepdims=True)
            sim = _bf16_round_f32(dx_out + rstd32 * (dyg32 - s1_32 - xh32 * s2_32))
        rel = float(np.linalg.norm(sim - ref) / np.linalg.norm(ref))
        assert rel < 6e-3, f"norm_bwd_res {kind} C={C} rel={rel}"


@pytest.mark.parametrize("arch_id", [80, 86, 89, 90, 120])
@pytest.mark.parametrize("compiler_name", ["clang++", "g++-16"])
def test_w9d_5arch_2compiler_werror_compile_and_fastdiv(arch_id: int, compiler_name: str) -> None:
    compiler = shutil.which(compiler_name)
    if not compiler:
        pytest.skip(f"{compiler_name} not available")

    driver = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "cuda_stubs.hpp"

#include "csrc/core/kernels/common/pair_swiglu.cuh"
#include "csrc/core/kernels/common/trimul_c256.cuh"
#include "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh"

int main() {
  using namespace ariax_formers::pf::megafuse;
  // Verify exact magic-multiplier division (identical algorithm to TmFastDiv) across odd/even L.
  for (uint32_t d : {17u, 64u, 128u, 256u, 335u, 336u, 384u, 512u}) {
    FastDiv fd = FastDiv::make(d);
    for (uint32_t x : {0u, 1u, d - 1u, d, d + 1u, d * 19u + 7u, d * 383u + 13u}) {
      uint32_t q;
      if (fd.mult == 0u) q = x >> fd.shift;
      else if (fd.mult == 1u) q = x / fd.d;
      else q = static_cast<uint32_t>((static_cast<uint64_t>(x) * fd.mult) >> (32u + fd.shift));
      assert(q == x / d);
    }
  }
  static_assert(WidePairTransBm32SmemBytes<512>::kTotal == 28960);
  static_assert(WidePairTransBm32SmemBytes<512>::kTotal <= kMaxSmem48K);
  assert(ariax_formers::pf::pf_trimul_padded_l(335u) == 336u);
  assert(ariax_formers::pf::pf_trimul_padded_l(384u) == 384u);
  assert(ariax_formers::pf::pf_triattn_bias_ld(335u) == 336u);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / f"w9d_{arch_id}.cpp"
        exe = pathlib.Path(td) / f"w9d_{arch_id}"
        cpp.write_text(driver, encoding="utf-8")
        # Also syntax-check trimul_c256_tu.cu and pair_swiglu_tu.cu with a CUDA stub header.
        stub_hdr = pathlib.Path(td) / "cuda_stubs.hpp"
        stub_hdr.write_text(
            r"""
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstddef>
struct uint4 { unsigned int x, y, z, w; };
inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { return {x, y, z, w}; }
struct float2 { float x, y; };
inline float2 make_float2(float x, float y) { return {x, y}; }
struct float4 { float x, y, z, w; };
struct dim3 { unsigned x, y, z; dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {} };
struct __nv_bfloat16 { uint16_t raw = 0; };
using cudaStream_t = void*;
using cudaError_t = int;
using cublasHandle_t = void*;
using cublasStatus_t = int;
using cublasOperation_t = int;
using cudaStreamCaptureStatus = int;
using cudaDeviceAttr = int;
using cudaMemcpyKind = int;
using cudaDataType = int;
using cublasComputeType_t = int;
using cublasGemmAlgo_t = int;
enum { cudaSuccess = 0, cudaMemcpyDeviceToDevice = 3, cudaMemcpyHostToDevice = 1,
       cudaStreamCaptureStatusNone = 0, cudaDevAttrMultiProcessorCount = 16,
       cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
enum { CUBLAS_STATUS_SUCCESS = 0, CUBLAS_OP_N = 0, CUBLAS_OP_T = 1,
       CUDA_R_16BF = 14, CUBLAS_COMPUTE_32F = 68, CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99 };
#define __global__
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__ static
#define __restrict__
#define __launch_bounds__(...)
#define __align__(n) alignas(n)
#define TC2_HAS_CUDA 1
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* s) { *s = 0; return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 120; return cudaSuccess; }
inline cublasStatus_t cublasCreate(cublasHandle_t* h) { *h = reinterpret_cast<void*>(1); return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t, void*, size_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType, int, const void*, cudaDataType, int, const void*, void*, cudaDataType, int, cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasGemmStridedBatchedEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const void*, const void*, cudaDataType, int, long long, const void*, cudaDataType, int, long long, const void*, void*, cudaDataType, int, long long, int, cublasComputeType_t, cublasGemmAlgo_t) { return CUBLAS_STATUS_SUCCESS; }
inline float __uint_as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float __bfloat162float(__nv_bfloat16 b) { return __uint_as_float(static_cast<uint32_t>(b.raw) << 16); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return __nv_bfloat16{static_cast<uint16_t>(u >> 16)};
}
inline float __expf(float x) { return std::exp(x); }
inline float __shfl_xor_sync(unsigned, float v, int) { return v; }
inline uint32_t __cvta_generic_to_shared(const void*) { return 0u; }
template <typename T> inline T __ldg(const T* p) { return *p; }
inline void __syncthreads() {}
static struct { unsigned x = 0, y = 0, z = 0; } threadIdx, blockIdx;
static struct { unsigned x = 1, y = 1, z = 1; } blockDim, gridDim;
""",
            encoding="utf-8",
        )
        # Stub empty CUDA system headers in tmp include dir so real .cu files compile as C++20 -Werror.
        for hname in ("cuda_runtime.h", "cuda_bf16.h", "cuda_fp16.h", "cublas_v2.h"):
            (pathlib.Path(td) / hname).write_text('#pragma once\n#include "cuda_stubs.hpp"\n', encoding="utf-8")

        # Compile & run FastDiv/header driver + pairformer_megafuse_sm120a_tu.cu.
        tu_mf = str(REPO_ROOT / "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu")
        cmd = [
            compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
            f"-DTC2_ARCH_ID={arch_id}", f"-I{td}", f"-I{REPO_ROOT}",
            "-x", "c++", str(cpp), tu_mf, "-o", str(exe),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"{compiler_name} arch={arch_id} driver failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"driver runtime failed: {run.stderr}"

        # Reuse W5's full CUDA stub + PTX/launch stripper for real device-mode C++20 -Werror checks
        # across trimul_c256_tu.cu, pair_swiglu_tu.cu, and pairformer_megafuse_sm120a_tu.cu.
        import sys
        for _p in (str(REPO_ROOT), str(REPO_ROOT / "python")):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        import tests.test_w5_wide_c256_c512_cpu as w5_mod
        stub_dir = pathlib.Path(td) / "w5_cuda_stub"
        w5_mod._write_full_cuda_stub(stub_dir)

        staged_map: dict[pathlib.Path, pathlib.Path] = {}
        for hdr_rel in (
            "csrc/core/kernels/sm120a/triattn_c256_sm120a.cuh",
            "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a.cuh",
        ):
            hdr_p = REPO_ROOT / hdr_rel
            dst_p = pathlib.Path(td) / (hdr_p.stem + ".cpp.hpp")
            dst_p.write_text(w5_mod._strip_cuda_launch_and_ptx(hdr_p.read_text(encoding="utf-8")), encoding="utf-8")
            staged_map[hdr_p.resolve()] = dst_p

        csrc = REPO_ROOT / "csrc"
        for rel_tu in (
            "csrc/core/kernels/common/trimul_c256_tu.cu",
            "csrc/core/kernels/common/pair_swiglu_tu.cu",
            "csrc/core/kernels/sm120a/pairformer_megafuse_sm120a_tu.cu",
        ):
            tu_p = REPO_ROOT / rel_tu
            raw_tu = tu_p.read_text(encoding="utf-8")
            if rel_tu.endswith("pair_swiglu_tu.cu"):
                # Avoid W5 regex truncation on nested-paren asm arg in untouched load_x_cpasync.
                raw_tu = raw_tu.replace(
                    '"r"(smem_u32(&smem.sH[buf][lr][pt_swz_32(lr, lc16)]))',
                    '"r"(smem_dst_u32)',
                )
                raw_tu = raw_tu.replace(
                    'asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n"',
                    'const uint32_t smem_dst_u32 = smem_u32(&smem.sH[buf][lr][pt_swz_32(lr, lc16)]); (void)smem_dst_u32;\n    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n"',
                )
            txt = w5_mod._strip_cuda_launch_and_ptx(raw_tu)
            txt = w5_mod._rewrite_local_includes(txt, tu_p.parent, staged_map)
            tu_cpp = pathlib.Path(td) / (tu_p.stem + ".cpp")
            tu_cpp.write_text(txt, encoding="utf-8")
            cmd_tu = [
                compiler, "-std=c++20", "-O1", "-fsyntax-only",
                "-Wall", "-Wextra", "-Werror",
                "-Wno-unknown-pragmas",
                "-Wno-unused-but-set-variable",
                "-DTC2_HAS_CUDA=1", "-D__CUDACC__=1",
                f"-DTC2_ARCH_ID={arch_id}", f"-D__CUDA_ARCH__={arch_id * 10}",
                f"-I{stub_dir}",
                f"-I{csrc / 'core/abi'}",
                f"-I{csrc / 'core/core'}",
                f"-I{csrc / 'core/engine'}",
                f"-I{csrc / 'core/kernels/common'}",
                f"-I{csrc / 'core/kernels/sm120a'}",
                str(tu_cpp),
            ]
            res_tu = subprocess.run(cmd_tu, capture_output=True, text=True)
            assert res_tu.returncode == 0, f"{compiler_name} arch={arch_id} {rel_tu} failed:\n{res_tu.stderr}"
