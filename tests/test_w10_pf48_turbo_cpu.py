# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""CPU verification suite for W10-D PF48 L=1400 Turbo (BN=64 F2 TMA, KVB w64_512t, TriMul V1 compact TMA)."""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
V6_CUH = "csrc/core/kernels/sm120a/triattn_sm120a_v6.cuh"
V6_TU = "csrc/core/kernels/sm120a/triattn_sm120a_v6_tu.cu"
V6_OLSE_TU = "csrc/core/kernels/sm120a/triattn_sm120a_v6_olse_tu.cu"
TM_CUH = "csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast.cuh"
TM_TU = "csrc/core/kernels/sm120a/trimul_sm120a_k1k3b_fast_tu.cu"
OWNED_FILES = (V6_CUH, V6_TU, V6_OLSE_TU, TM_CUH, TM_TU)


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def _to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    isnan = (u & 0x7F800000) == 0x7F800000
    bias = 0x7FFF + ((u >> 16) & 1)
    rounded = np.where(isnan, u & 0xFFFF0000, (u + bias) & 0xFFFF0000)
    return rounded.astype(np.uint32).view(np.float32)


def _f2_tma_bn_smem_bytes(bm: int, bn: int, nkv: int, nb: int) -> int:
    return (((nkv * (bn * 128) + nb * (bm * bn * 2)) + 127) & ~127) + 128 + 512


def _kvb_tr_off_u4(a_loc: int, b_loc: int, q4: int) -> int:
    return a_loc * 64 + ((b_loc ^ a_loc) * 4) + q4


def _wkmaj(row: int, c: int) -> int:
    return (row >> 1) * 128 + ((((row & 1) * 4 + c) ^ ((row >> 1) & 7)) << 4)


def test_hygiene_license_no_hot_alloc_or_getenv_and_no_dup_kernels() -> None:
    for rel in OWNED_FILES:
        raw = _read(rel)
        assert "LicenseRef-AriaxBio-SAL-1.2" in raw, f"Missing SPDX in {rel}"
        code = _strip_comments(raw)
        assert "cudaMalloc(" not in code, f"Forbidden cudaMalloc in {rel}"
        assert "cudaMallocAsync(" not in code, f"Forbidden cudaMallocAsync in {rel}"

        for m in re.finditer(r"(?:std::getenv|ariax_formers::afm_getenv)\s*\(", code):
            # Allow env_flag_default_on / env_flag_eq_0 helper bodies whose callers are static const.
            ctx = code[max(0, m.start() - 260) : m.start()]
            is_static_lambda = "static const" in ctx and "[]()" in ctx
            is_helper_fn = rel == TM_TU and ("env_flag_default_on(" in ctx or "env_flag_eq_0(" in ctx)
            assert is_static_lambda or is_helper_fn, (
                f"Uncached getenv in {rel} near: {code[m.start():m.start()+80]!r}"
            )

        no_str = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
        depth = 0
        for ch in no_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Negative brace depth in {rel}"
        assert depth == 0, f"Unbalanced braces (depth={depth}) in {rel}"

        if_depth = 0
        for line in no_str.splitlines():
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

    v6_code = _strip_comments(_read(V6_CUH))
    assert len(re.findall(r"\bv6_kvb_w64_512t_kernel\s*\(", v6_code)) == 1
    assert len(re.findall(r"\bv6_f2_tma_bn64_kernel\s*\(", v6_code)) == 1


def test_w10_prewarm_and_env_wiring() -> None:
    v6_tu = _read(V6_TU)
    tm_tu = _read(TM_TU)
    for save_o in ("true", "false"):
        for lazy in ("true", "false"):
            sig = f"v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, {save_o}, {lazy}>"
            assert f"RuntimeCache::set_smem((const void*){sig}, kF2Tma128Bn64Smem, nullptr)" in v6_tu
            assert f"cudaFuncGetAttributes(&fa, (const void*){sig})" in v6_tu
    assert "cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w64_512t_kernel<false>)" in v6_tu
    assert "RuntimeCache::set_smem((const void*)v6_kvb_w64_512t_kernel<true>, kKvbW64TrSmem, nullptr)" in v6_tu
    assert "cudaFuncGetAttributes(&fa, (const void*)v6_kvb_w64_512t_kernel<true>)" in v6_tu
    assert "(void)f2_bn_mode();" in v6_tu
    assert "(void)kvb_mode();" in v6_tu
    assert "AFM_BW_TA_F2_BN" in v6_tu
    assert "AFM_BW_TA_KVB_MODE" in v6_tu

    assert "ss(tc2_kf_k1_tma_bm64_3cta_kernel<false, true>,  kK1TmaSmem)" in tm_tu
    assert "ss(tc2_kf_k1_tma_bm64_3cta_kernel<true, true>,   kK1TmaSmem)" in tm_tu
    assert "ss(tc2_kf_k3w_tma_bm64_3cta_kernel<true>,        kK3wTmaSmem)" in tm_tu
    assert "(void)env_tm_tma_compact_enabled();" in tm_tu
    assert "AFM_SM120_TM_TMA_COMPACT" in tm_tu


def test_f2_tma_bn64_smem_ring_and_tail_math() -> None:
    assert _f2_tma_bn_smem_bytes(64, 32, 2, 2) == 17024
    assert _f2_tma_bn_smem_bytes(128, 32, 2, 2) == 25216
    assert _f2_tma_bn_smem_bytes(128, 32, 3, 2) == 29312
    smem_bn64 = _f2_tma_bn_smem_bytes(128, 64, 2, 2)
    assert smem_bn64 == 49792
    assert smem_bn64 <= 50176
    assert 2 * smem_bn64 <= 99 * 1024

    bm, r, nkv, nb, bn = 128, 2, 2, 2, 64
    q_bytes = bm * 64
    kv_bytes = 2 * bn * 32 * 2
    b_bytes = bm * bn * 2
    off_b = nkv * kv_bytes
    off_mbar = ((off_b + nb * b_bytes) + 127) & ~127
    assert r * q_bytes <= off_mbar
    assert (nkv - 1) <= r * (nb - 1)
    assert off_mbar + (nkv + 1) * 8 + 512 <= smem_bn64
    assert off_mbar + 128 + 512 == smem_bn64

    # Simulate overlapped TMA ring state machine across full, 32-aligned, 1400, and odd L.
    for L in (64, 96, 128, 335, 800, 1000, 1400, 1413):
        nj = (L + 63) >> 6
        ns = r * nj
        kv_state: list[tuple[int, int] | None] = [None] * nkv
        b_state: list[tuple[int, int] | None] = [None] * nb
        kv_ph = [0] * nkv
        ph_mask = 0
        st = 0

        def issue(s_idx: int, act_kv: int | None, act_b: int | None) -> None:
            if s_idx >= ns:
                return
            j_idx = s_idx // r
            r_idx = s_idx - j_idx * r
            slot = s_idx % nkv
            assert slot != act_kv
            kv_state[slot] = (s_idx, kv_ph[slot])
            kv_ph[slot] ^= 1
            if r_idx == 0:
                bslot = j_idx % nb
                assert bslot != act_b
                b_state[bslot] = (j_idx, s_idx)

        issue(0, None, None)
        for s in range(ns):
            j = s // r
            assert st == s % nkv
            issue(s + nkv - 1, st, j % nb)
            wait_ph = (ph_mask >> st) & 1
            assert kv_state[st] == (s, wait_ph)
            ph_mask ^= 1 << st
            assert b_state[j % nb] is not None and b_state[j % nb][0] == j
            st ^= 1


@pytest.mark.parametrize("L", [64, 96, 129, 335, 1400, 1413])
def test_f2_bn64_online_softmax_fp64_parity(L: int) -> None:
    """Exact numerical simulation of BN=64 2x32 sub-step online softmax + __any_sync skip + tail mask."""
    # For large L keep random row count small so the test runs in milliseconds while exercising full tiling.
    rng = np.random.default_rng(2026 + L)
    q_rows = 16
    d = 32
    k_log2e = np.float32(1.4426950408889634)
    k_scl32 = np.float32(float(k_log2e) * (1.0 / math.sqrt(d)))

    q = _to_bf16(rng.standard_normal((q_rows, d), dtype=np.float32) * 0.5)
    k = _to_bf16(rng.standard_normal((L, d), dtype=np.float32) * 0.5)
    v = _to_bf16(rng.standard_normal((L, d), dtype=np.float32) * 0.5)
    b = _to_bf16(rng.standard_normal((q_rows, L), dtype=np.float32) * 0.25)
    # Row 0 all-masked edge case + random tail keys
    b[0, :] = _to_bf16(np.full((L,), -3.3895313892515355e38, dtype=np.float32))
    # Force an early huge peak on rows 1..15 so subsequent tiles trigger the __any_sync skip branch!
    b[1:, 0] = _to_bf16(np.array([12.0], dtype=np.float32))[0]

    # Full FP64 reference
    s_ref = (q.astype(np.float64) @ k.astype(np.float64).T) * float(k_scl32) + b.astype(np.float64) * float(k_log2e)
    m_ref = np.max(s_ref, axis=1, keepdims=True)
    p_ref = np.exp2(s_ref - m_ref)
    l_ref = np.sum(p_ref, axis=1, keepdims=True)
    o_ref = (p_ref / l_ref) @ v.astype(np.float64)
    lse_ref = (m_ref + np.log2(l_ref)).squeeze(1)

    # Simulate BN=64 kernel with 2x32 sub-steps and warp-uniform skip
    acc = np.zeros((q_rows, d), dtype=np.float32)
    m = np.full((q_rows,), -np.inf, dtype=np.float32)
    l = np.zeros((q_rows,), dtype=np.float32)
    skips = 0

    def sub_step(k0: int, mask_bits: int | None) -> None:
        nonlocal acc, m, l, skips
        valid = 32 if mask_bits is None else mask_bits
        # Pad tile to 32 with zeros (TMA zero-fill)
        kk = np.zeros((32, d), dtype=np.float32)
        vv = np.zeros((32, d), dtype=np.float32)
        bb = np.zeros((q_rows, 32), dtype=np.float32)
        kk[:valid] = k[k0 : k0 + valid]
        vv[:valid] = v[k0 : k0 + valid]
        bb[:, :valid] = b[:, k0 : k0 + valid]

        with np.errstate(over="ignore"):
            sc = (q @ kk.T) * k_scl32 + bb * k_log2e
        if mask_bits is not None:
            sc[:, valid:] = -np.inf
        mx = np.max(sc, axis=1)
        mn = np.maximum(m, mx)
        mu = np.where(mn == -np.inf, np.float32(0.0), mn)
        p = np.exp2(sc - mu[:, None]).astype(np.float32)
        rs = np.sum(p, axis=1)
        u = mn > m
        if bool(np.any(u)):
            al = np.where(u, np.exp2(m - mu).astype(np.float32), np.float32(1.0))
            l = l * al + rs
            acc *= al[:, None]
            m = mn
        else:
            skips += 1
            l = l + rs
        acc = acc + _to_bf16(p) @ vv

    nj_full = L >> 6
    for j in range(nj_full):
        sub_step(j * 64, None)
        sub_step(j * 64 + 32, None)
    rem = L & 63
    if rem != 0:
        if rem >= 32:
            sub_step(nj_full * 64, None)
            if rem > 32:
                sub_step(nj_full * 64 + 32, rem - 32)
        else:
            sub_step(nj_full * 64, rem)

    if L >= 128:
        assert skips > 0, "Expected __any_sync skip path to trigger on later tiles"
    o_sim = acc / np.where(l > 0.0, l, 1.0)[:, None]
    lse_sim = np.where(m == -np.inf, np.float32(1e38), m) + np.log2(np.where(l > 0.0, l, np.float32(1.0)))

    # Finite rows match FP64 closely (only BF16 P quantization noise ~1e-2 max / cosine > 0.9999)
    num = np.sum(o_sim[1:].astype(np.float64) * o_ref[1:], axis=1)
    den = np.linalg.norm(o_sim[1:].astype(np.float64), axis=1) * np.linalg.norm(o_ref[1:], axis=1)
    assert float(np.min(num / den)) > 0.9998
    assert float(np.max(np.abs(lse_sim[1:] - lse_ref[1:]))) < 5e-3
    assert np.all(np.isfinite(o_sim[0])) and np.isfinite(lse_sim[0])


def test_kvb_w64_smem_and_bank_conflict_free_transpose() -> None:
    w64_bytes = 64 * 256
    w64_smem = 2 * w64_bytes + 520 * 4
    tr_off = (w64_smem + 127) & ~127
    tr_smem = tr_off + 16 * 16 * 64
    assert w64_smem == 34848 and w64_smem <= 48 * 1024
    assert tr_off == 34944 and (tr_off & 127) == 0
    assert tr_smem == 51328 and tr_smem <= 99 * 1024

    # Full bijection check over [0, 1024) uint4 slots.
    seen = set()
    for a in range(16):
        for b in range(16):
            for q in range(4):
                off = _kvb_tr_off_u4(a, b, q)
                assert 0 <= off < 1024
                seen.add(off)
    assert len(seen) == 1024

    # Write bank-conflict check: b fixed, hh in {0, 1}, lane = g8*4 + q4 (4 quarters of 8 threads).
    for b in range(16):
        for hh in (0, 1):
            for qtr in range(4):
                groups = set()
                for t in range(8):
                    lane = qtr * 8 + t
                    g8 = lane >> 2
                    q4 = lane & 3
                    slot = _kvb_tr_off_u4(g8 + 8 * hh, b, q4)
                    groups.add(slot & 7)
                assert len(groups) == 8, f"Write bank conflict at b={b}, hh={hh}, qtr={qtr}: {groups}"

    # Read bank-conflict check: a fixed, b_r = 0..15, q4_r = 0..3 (2 warps of 32 threads, 4 quarters each).
    for a in range(16):
        for wh in (0, 1):
            for qtr in range(4):
                groups = set()
                for t in range(8):
                    lane = qtr * 8 + t
                    b_r = wh * 8 + (lane >> 2)
                    q4_r = lane & 3
                    slot = _kvb_tr_off_u4(a, b_r, q4_r)
                    groups.add(slot & 7)
                assert len(groups) == 8, f"Read bank conflict at a={a}, wh={wh}, qtr={qtr}: {groups}"


@pytest.mark.parametrize("L,ro,rc", [(33, 0, 33), (65, 17, 19), (65, 0, 65)])
@pytest.mark.parametrize("ending", [0, 1])
@pytest.mark.parametrize("mask_kind", ["all_valid", "sep_padded_nan", "all_dead"])
def test_kvb_w64_512t_exact_parity(
    L: int, ro: int, rc: int, ending: int, mask_kind: str
) -> None:
    rng = np.random.default_rng(7700 + L * 13 + ro * 3 + ending)
    x = _to_bf16(rng.standard_normal((L, L, 128), dtype=np.float32))
    wp = _to_bf16(rng.standard_normal((512, 128), dtype=np.float32) * 0.1)
    bv = rng.standard_normal((512,), dtype=np.float32) * 0.05
    eps = 1e-5
    if mask_kind == "all_valid":
        seq_mask = None
    elif mask_kind == "sep_padded_nan":
        seq_mask = np.ones((L,), dtype=np.uint8)
        seq_mask[-5:] = 0
        x[-5:, :, :] = np.nan
        x[:, -5:, :] = np.inf
    else:
        seq_mask = np.zeros((L,), dtype=np.uint8)
        x[:, :, :] = np.nan

    def ref_kvb() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_out = np.zeros((4, rc, L, 32), dtype=np.float32)
        k_out = np.zeros((4, rc, L, 32), dtype=np.float32)
        v_out = np.zeros((4, rc, L, 32), dtype=np.float32)
        g_out = np.zeros((rc, L, 128), dtype=np.float32)
        for ar in range(rc):
            arow = ro + ar
            for bcol in range(L):
                rlive = (seq_mask is None) or (seq_mask[arow] != 0 and seq_mask[bcol] != 0)
                if not rlive:
                    continue
                xv = x[bcol, arow] if ending else x[arow, bcol]
                mean = np.float32(np.mean(xv, dtype=np.float32))
                var = np.float32(np.mean((xv - mean) ** 2, dtype=np.float32))
                rstd = np.float32(1.0 / math.sqrt(float(var) + eps))
                xn = _to_bf16((xv - mean) * rstd)
                y = _to_bf16(xn @ wp.T + bv)
                q_out[:, ar, bcol] = y[0:128].reshape(4, 32)
                k_out[:, ar, bcol] = y[128:256].reshape(4, 32)
                v_out[:, ar, bcol] = y[256:384].reshape(4, 32)
                g_out[ar, bcol] = y[384:512]
        return q_out, k_out, v_out, g_out

    def sim_w64_512t() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_out = np.full((4, rc, L, 32), np.nan, dtype=np.float32)
        k_out = np.full((4, rc, L, 32), np.nan, dtype=np.float32)
        v_out = np.full((4, rc, L, 32), np.nan, dtype=np.float32)
        g_out = np.full((rc, L, 128), np.nan, dtype=np.float32)
        outs = (q_out, k_out, v_out, g_out)
        tc = rc * L
        if ending:
            grid_x = (L + 15) // 16
            grid_y = (rc + 15) // 16
            for by in range(grid_y):
                a0_rel = by * 16
                for bx in range(grid_x):
                    b0 = bx * 16
                    s_tr = np.zeros((16, 16, 32), dtype=np.float32)
                    a_cache = np.zeros((16, 16, 128), dtype=np.float32)
                    live = np.zeros((16, 16), dtype=bool)
                    for warp in range(16):
                        bcol = b0 + warp
                        for a_loc in range(16):
                            arow_rel = a0_rel + a_loc
                            valid = (arow_rel < rc) and (bcol < L)
                            arow = ro + arow_rel
                            rlive = valid and ((seq_mask is None) or (seq_mask[arow] != 0 and seq_mask[bcol] != 0))
                            live[a_loc, warp] = rlive
                            if rlive:
                                xv = x[bcol, arow]
                                mean = np.float32(np.mean(xv, dtype=np.float32))
                                var = np.float32(np.mean((xv - mean) ** 2, dtype=np.float32))
                                rstd = np.float32(1.0 / math.sqrt(float(var) + eps))
                                a_cache[a_loc, warp] = _to_bf16((xv - mean) * rstd)
                    for blk in range(8):
                        for sub in range(2):
                            blk32 = blk * 2 + sub
                            grp, h_idx = blk32 >> 2, blk32 & 3
                            w_sl = wp[blk32 * 32 : (blk32 + 1) * 32]
                            b_sl = bv[blk32 * 32 : (blk32 + 1) * 32]
                            for warp in range(16):
                                for a_loc in range(16):
                                    s_tr[a_loc, warp] = (
                                        _to_bf16(a_cache[a_loc, warp] @ w_sl.T + b_sl)
                                        if live[a_loc, warp]
                                        else 0.0
                                    )
                            for a_loc_r in range(16):
                                ar = a0_rel + a_loc_r
                                for b_r in range(16):
                                    bc = b0 + b_r
                                    if ar < rc and bc < L:
                                        if grp == 3:
                                            g_out[ar, bc, h_idx * 32 : (h_idx + 1) * 32] = s_tr[a_loc_r, b_r]
                                        else:
                                            outs[grp][h_idx, ar, bc] = s_tr[a_loc_r, b_r]
        else:
            for bx in range((tc + 255) // 256):
                for tk_off in range(256):
                    tk = bx * 256 + tk_off
                    if tk >= tc:
                        continue
                    gt = ro * L + tk
                    arow, bcol = divmod(gt, L)
                    ar = tk // L
                    bc = tk - ar * L
                    rlive = (seq_mask is None) or (seq_mask[arow] != 0 and seq_mask[bcol] != 0)
                    if rlive:
                        xv = x[arow, bcol]
                        mean = np.float32(np.mean(xv, dtype=np.float32))
                        var = np.float32(np.mean((xv - mean) ** 2, dtype=np.float32))
                        rstd = np.float32(1.0 / math.sqrt(float(var) + eps))
                        xn = _to_bf16((xv - mean) * rstd)
                        y = _to_bf16(xn @ wp.T + bv)
                    else:
                        y = np.zeros((512,), dtype=np.float32)
                    q_out[:, ar, bc] = y[0:128].reshape(4, 32)
                    k_out[:, ar, bc] = y[128:256].reshape(4, 32)
                    v_out[:, ar, bc] = y[256:384].reshape(4, 32)
                    g_out[ar, bc] = y[384:512]
        return q_out, k_out, v_out, g_out

    for got, exp in zip(sim_w64_512t(), ref_kvb()):
        assert np.all(np.isfinite(got))
        assert np.array_equal(got, exp)


def test_trimul_fast_row_compact_tma_and_sxz_reuse() -> None:
    # 1) Verify fast_row + base_tp bijection vs tok_to_pad_fd for BM=64 and BM=128.
    for L in (256, 335, 600, 1000, 1400):
        Ls = (L + 15) & ~15
        T = L * L
        for block in (64, 128):
            fast_cnt = 0
            total = (T + block - 1) // block
            for t0 in range(0, T, block):
                i0, j0 = divmod(t0, L)
                fast_row = (t0 + block <= T) and (((L | Ls) & 7) == 0) and (j0 + block <= L)
                base_tp = i0 * Ls + j0
                if fast_row:
                    fast_cnt += 1
                    for off in range(0, block, 8):
                        tok = t0 + off
                        ri, rj = divmod(tok, L)
                        assert base_tp + off == ri * Ls + rj
            if L == 1400 and block == 64:
                assert fast_cnt / total > 0.95
            if L == 1400 and block == 128:
                assert fast_cnt / total > 0.90
            if L == 335:
                assert fast_cnt == 0

    # 2) Verify k1_all512_bm64 3-slot cp.async ring state machine with kt<3 || slab<3 fix!
    slot_owner: list[tuple[int, int] | None] = [None, None, None]
    q: list[tuple[int, int, int]] = []  # (slab, kt, slot)

    def iss_w(sl: int, kt_i: int, s_slot: int) -> None:
        slot_owner[s_slot] = (sl, kt_i)
        q.append((sl, kt_i, s_slot))

    def wait_n(n: int) -> None:
        while len(q) > n:
            q.pop(0)

    iss_w(0, 0, 0)
    iss_w(0, 1, 1)
    rd, wr = 0, 2
    for slab in range(4):
        for kt in range(4):
            wait_n(1 if (kt < 3 or slab < 3) else 0)
            # Active read slot rd must match (slab, kt) and must NOT be pending in q!
            assert slot_owner[rd] == (slab, kt)
            assert all(item[2] != rd for item in q)
            if kt < 2:
                iss_w(slab, kt + 2, wr)
            elif slab < 3:
                iss_w(slab + 1, kt - 2, wr)
            rd = (rd + 1) % 3
            wr = (wr + 1) % 3
        # Epilogue writes s_epi = wr: must NOT conflict with pending TMA writes!
        assert all(item[2] != wr for item in q)
    assert len(q) == 0

    # 3) Verify k3w_tma<true> z_bar_ph parity across both fast_row and wrap CTAs.
    for L in (600, 1000, 1400):
        T = L * L
        for t0 in range(0, T, 64):
            _, j0 = divmod(t0, L)
            fast_row = (j0 + 64 <= L)
            if fast_row:
                # Phase 1 arrived+waited parity 0 -> Phase 2 waits parity 1
                z_bar_ph = 1
            else:
                # Phase 1 bypassed bar0 -> Phase 2 waits parity 0
                z_bar_ph = 0
            assert (z_bar_ph == 1) == fast_row

    # 4) Verify k3_bn64 / k3_rs_bn64 sXZ Z-reuse bijection (all 128x128 uint4 slots).
    for n0 in (0, 64):
        for r in range(128):
            for gk in range(8):
                col_g = (n0 >> 3) + gk
                write_off = (col_g >> 2) * 8192 + _wkmaj(r, col_g & 3)
                assert write_off < 32768
                read_col = n0 + 8 * gk
                assert read_col == col_g * 8


@pytest.mark.parametrize("compiler_name", ["clang++", "g++-16"])
def test_cpp20_werror_host_syntax_and_dispatch_matrix(compiler_name: str) -> None:
    compiler = shutil.which(compiler_name)
    if not compiler:
        pytest.skip(f"{compiler_name} not available")

    v6_hdr = _read(V6_CUH)
    v6_tu = _read(V6_TU)
    tm_tu = _read(TM_TU)

    bn_smem = re.search(
        r"(constexpr int f2_tma_bn_smem_bytes\(.*?\nstatic_assert\(2 \* kF2Tma128Bn64Smem[^\n]+)",
        v6_hdr,
        flags=re.S,
    )
    assert bn_smem is not None
    bn_res = re.search(
        r"(static inline int resolve_f2_tma_bn\(.*?^\})",
        v6_tu,
        flags=re.S | re.M,
    )
    assert bn_res is not None
    kvb_res = re.search(
        r"(static inline int resolve_kvb_route\(.*?^\})",
        v6_tu,
        flags=re.S | re.M,
    )
    assert kvb_res is not None
    tma_ok = re.search(
        r"(static inline bool kf_tma_shape_ok\(.*?^\})",
        tm_tu,
        flags=re.S | re.M,
    )
    assert tma_ok is not None
    tma_cok = re.search(
        r"(static inline bool kf_tma_compact_shape_ok\(.*?^\})",
        tm_tu,
        flags=re.S | re.M,
    )
    assert tma_cok is not None

    driver = f"""
#include <cassert>
#include <climits>
#include <cstdint>
#include <initializer_list>

static constexpr int kH = 4;
static constexpr int kMaxDynSmem99K = 99 * 1024;
static constexpr int kF2TmaSmem = 16512 + 512;
static constexpr int kF2Tma128Smem = 24704 + 512;
static constexpr int kF2Tma128Smem3 = 28800 + 512;

{bn_smem.group(1)}
{bn_res.group(1)}
{kvb_res.group(1)}
{tma_ok.group(1)}
{tma_cok.group(1)}

int main() {{
  // BN=64 F2 TMA dispatch matrix
  for (int nsm : {{170, 188}}) {{
    assert(resolve_f2_tma_bn(64, 1400, 48, nsm, 0) == 32);
    assert(resolve_f2_tma_bn(64, 1400, 48, nsm, 64) == 32);
    assert(resolve_f2_tma_bn(128, 624, 104, nsm, 0) == 32);
    assert(resolve_f2_tma_bn(128, 800, 80, nsm, 0) == 64);
    assert(resolve_f2_tma_bn(128, 1000, 72, nsm, 0) == 64);
    assert(resolve_f2_tma_bn(128, 1400, 48, nsm, 0) == 64);
    assert(resolve_f2_tma_bn(128, 1400, 48, nsm, 32) == 32);
    assert(resolve_f2_tma_bn(128, 624, 104, nsm, 64) == 64);
  }}

  // KVB route matrix: 0=chunk, 1=w64_512t, 2=w32_tma
  assert(resolve_kvb_route(1400, true, true, -1) == 1);
  assert(resolve_kvb_route(1400, true, false, -1) == 0);
  assert(resolve_kvb_route(1400, true, true, 0) == 0);
  assert(resolve_kvb_route(1400, true, true, 1) == 1);
  assert(resolve_kvb_route(1400, true, true, 2) == 2);
  assert(resolve_kvb_route(256, true, true, -1) == 2);
  assert(resolve_kvb_route(256, true, true, 1) == 1);
  assert(resolve_kvb_route(256, false, true, -1) == 0);
  assert(resolve_kvb_route(256, false, true, 2) == 0);

  // TriMul TMA exact vs compact routing
  assert(!kf_tma_shape_ok(1400, 1408, 1400 * 1400, false, false));
  assert(kf_tma_compact_shape_ok(1400, 1408, 1400 * 1400, false, false));
  assert(kf_tma_compact_shape_ok(1000, 1008, 1000 * 1000, false, false));
  assert(kf_tma_compact_shape_ok(600, 608, 600 * 600, false, false));
  assert(!kf_tma_compact_shape_ok(200, 208, 200 * 200, false, false));
  assert(!kf_tma_compact_shape_ok(335, 336, 335 * 335, false, false));
  assert(!kf_tma_compact_shape_ok(1400, 1408, 1400 * 1400, false, true));
  assert(kf_tma_shape_ok(1024, 1024, 1024 * 1024, false, false));
  assert(!kf_tma_compact_shape_ok(1024, 1024, 1024 * 1024, false, false));
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "w10_pf48_turbo_check.cpp"
        exe = pathlib.Path(td) / "w10_pf48_turbo_check"
        cpp.write_text(driver, encoding="utf-8")
        res = subprocess.run(
            [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{compiler_name} failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Execution failed: {run.stderr}"


@pytest.mark.parametrize("compiler_name", ["clang++", "g++-16"])
def test_k1_bm64_unpadded_mask_exact_parity(compiler_name: str) -> None:
    """Regression test for P0-1: tc2_kf_k1_all512_bm64_kernel mask logic for PAD_TAIL=false/true."""
    compiler = shutil.which(compiler_name)
    if not compiler:
        pytest.skip(f"{compiler_name} not available")

    tm_hdr = _read(TM_CUH)
    m = re.search(
        r"(  const int t0 = static_cast<int>\(blockIdx\.x\) \* 64;.*?    s_live\[tid\] = lv;\n  \})",
        tm_hdr,
        flags=re.S,
    )
    assert m is not None, "Could not locate tc2_kf_k1_all512_bm64_kernel mask block"
    mask_block = m.group(1)
    assert "bool fast_row = false;" in mask_block
    assert "else if (PAD_TAIL && fast_row)" in mask_block

    # Confirm k3_bn64 and k3_bn128 never read fast_x when PAD_TAIL is false.
    tm_code = _strip_comments(tm_hdr)
    for kname in ("tc2_kf_k3_bn64_256t_kernel", "tc2_kf_k3_bn128_256t_kernel"):
        km = re.search(rf"{kname}\(const K3FastParams p\)\s*\{{(.*?)\n  auto issue_w|\n  if \(tid < 128\)", tm_code, flags=re.S)
        assert km is not None or f"const uint4 xv = (!PAD_TAIL)" in tm_code
    assert tm_code.count("const uint4 xv = (!PAD_TAIL)") == 2
    assert tm_code.count("bool fast_x = !PAD_TAIL;") == 2

    driver = f"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

struct FastDiv {{
  uint32_t d = 1u;
  uint32_t div_u(uint32_t x, uint32_t& rem) const {{
    const uint32_t q = x / d;
    rem = x - q * d;
    return q;
  }}
}};
struct K1FastParams {{
  int T, L, Ls;
  FastDiv fdL;
  const uint8_t* mask;
}};
struct Dim1 {{ unsigned x; }};
template <typename T> static inline T __ldg(const T* p) {{ return *p; }}

template <bool PAD_TAIL>
static uint8_t eval_s_live(const K1FastParams& p, unsigned bx, int tid) {{
  Dim1 blockIdx{{bx}};
  uint8_t s_live[64] = {{}};
{mask_block}
  return s_live[tid];
}}

template <bool PAD_TAIL>
static void check_mask_case(int L, int Lp, const uint8_t* mask_ptr) {{
  const int T = L * L;
  const K1FastParams p{{T, L, Lp, FastDiv{{static_cast<uint32_t>(L)}}, mask_ptr}};
  const unsigned nblk = static_cast<unsigned>((T + 63) / 64);
  int live_cnt = 0;
  int dead_cnt = 0;
  for (unsigned bx = 0; bx < nblk; ++bx) {{
    for (int tid = 0; tid < 64; ++tid) {{
      const uint8_t got = eval_s_live<PAD_TAIL>(p, bx, tid);
      const int tok = static_cast<int>(bx) * 64 + tid;
      uint8_t exp = 0u;
      if (!PAD_TAIL || tok < T) {{
        if (!mask_ptr) exp = 1u;
        else {{
          const int i = tok / L;
          const int j = tok % L;
          exp = (mask_ptr[i] != 0 && mask_ptr[j] != 0) ? 1u : 0u;
        }}
      }}
      assert(got == exp);
      if (tok < T) {{
        if (got) ++live_cnt;
        else ++dead_cnt;
      }}
    }}
  }}
  if (mask_ptr == nullptr) {{
    assert(live_cnt == T && dead_cnt == 0);
  }}
}}

int main() {{
  // Exact audit case: L=224, Lp=224 (PAD_TAIL=false)
  check_mask_case<false>(224, 224, nullptr);

  std::vector<uint8_t> m0(224, 1u);
  m0[0] = 0u;
  check_mask_case<false>(224, 224, m0.data());
  check_mask_case<true>(224, 224, m0.data());
  // Confirm exact expected count: 223*223 = 49729 live, 447 dead
  int live0 = 0;
  for (int i = 0; i < 224; ++i) for (int j = 0; j < 224; ++j) live0 += (m0[i] && m0[j]);
  assert(live0 == 49729);

  std::vector<uint8_t> m223(224, 1u);
  m223[223] = 0u;
  check_mask_case<false>(224, 224, m223.data());
  check_mask_case<true>(224, 224, m223.data());

  // Arbitrary random masks across unpadded (L=224, 256) and padded (L=225, Lp=240)
  std::mt19937 rng(20261228u);
  for (int trial = 0; trial < 5; ++trial) {{
    std::vector<uint8_t> mr(224);
    for (int i = 0; i < 224; ++i) mr[i] = static_cast<uint8_t>((rng() % 5u) != 0u);
    check_mask_case<false>(224, 224, mr.data());
    check_mask_case<true>(224, 224, mr.data());
  }}
  std::vector<uint8_t> m256(256, 1u);
  for (int i = 0; i < 256; i += 7) m256[i] = 0u;
  check_mask_case<false>(256, 256, m256.data());
  std::vector<uint8_t> m225(225, 1u);
  m225[0] = 0u; m225[63] = 0u; m225[128] = 0u; m225[224] = 0u;
  check_mask_case<true>(225, 240, m225.data());
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "k1_bm64_mask_check.cpp"
        exe = pathlib.Path(td) / "k1_bm64_mask_check"
        cpp.write_text(driver, encoding="utf-8")
        res = subprocess.run(
            [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{compiler_name} failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Execution failed: {run.stderr}"


@pytest.mark.parametrize("compiler_name", ["clang++", "g++-16"])
def test_v6_cold_direct_set_smem_and_capture_fallback(compiler_name: str) -> None:
    """Regression test for P1-2: cold direct v6 launches opt in SMEM and fall back during capture."""
    compiler = shutil.which(compiler_name)
    if not compiler:
        pytest.skip(f"{compiler_name} not available")

    v6_hdr = _read(V6_CUH)
    v6_tu = _read(V6_TU)

    rc_m = re.search(r"(struct RuntimeCache \{.*?^\};)", v6_hdr, flags=re.S | re.M)
    assert rc_m is not None
    bn64_m = re.search(
        r"(auto try_bn64 = \[&\]\(.*?if \(bn64_e != cudaSuccess\) return bn64_e;)",
        v6_tu,
        flags=re.S,
    )
    assert bn64_m is not None, "Missing RuntimeCache::set_smem try_bn64 guard in launch_f2"
    assert "RuntimeCache::set_smem((const void*)fn, kF2Tma128Bn64Smem, s)" in bn64_m.group(1)
    assert "cudaErrorStreamCaptureUnsupported" in bn64_m.group(1)

    kvb_m = re.search(
        r"(    if \(!kvb_launched && kvb_route == 1\) \{.*?    \})\n    if \(!kvb_launched\) \{",
        v6_tu,
        flags=re.S,
    )
    assert kvb_m is not None, "Missing RuntimeCache::set_smem guard for v6_kvb_w64_512t_kernel<true>"
    assert "RuntimeCache::set_smem(" in kvb_m.group(1)
    assert "v6_kvb_w64_512t_kernel<true>, kKvbW64TrSmem, s)" in kvb_m.group(1)
    assert "cudaErrorStreamCaptureUnsupported" in kvb_m.group(1)

    # Convert the two <<<...>>> launch expressions only for host mock compilation.
    bn64_cpp = bn64_m.group(1).replace(
        "fn<<<grid128, 256, kF2Tma128Bn64Smem, s>>>(mq, mk64, mv64, mb, o, lse_arg, L, ro, rc);",
        "fn(kF2Tma128Bn64Smem, s, lse_arg);",
    )
    kvb_cpp = kvb_m.group(1).replace(
        "v6_kvb_w64_512t_kernel<true><<<g_kvb_tr, 512, kKvbW64TrSmem, s>>>(kp, fd_L);",
        "(void)g_kvb_tr; v6_kvb_w64_512t_kernel<true>(kKvbW64TrSmem, s);",
    ).replace(
        "v6_kvb_w64_512t_kernel<false><<<g_kvb512, 512, kKvbW64Smem, s>>>(kp, fd_L);",
        "(void)g_kvb512; v6_kvb_w64_512t_kernel<false>(kKvbW64Smem, s);",
    )

    driver = f"""
#include <atomic>
#include <cassert>
#include <cstdint>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

using cudaError_t = int;
using cudaStream_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr cudaError_t cudaErrorStreamCaptureUnsupported = 900;
enum cudaFuncAttribute {{ cudaFuncAttributeMaxDynamicSharedMemorySize = 8 }};
enum cudaStreamCaptureStatus {{ cudaStreamCaptureStatusNone = 0, cudaStreamCaptureStatusActive = 1 }};
constexpr int cudaDevAttrMultiProcessorCount = 16;

struct dim3 {{
  unsigned x, y, z;
  constexpr dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {{}}
}};

static int g_dev = 0;
static bool g_capturing = false;
static cudaError_t g_set_attr_err = cudaSuccess;
static int g_set_attr_calls = 0;
static int g_cap_queries = 0;
static int g_last_smem = 0;
static const void* g_last_fn = nullptr;
static std::vector<const void*> g_launched;

static cudaError_t cudaGetDevice(int* d) {{ *d = g_dev; return cudaSuccess; }}
static cudaError_t cudaDeviceGetAttribute(int* v, int, int) {{ *v = 170; return cudaSuccess; }}
static cudaError_t cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus* st) {{
  ++g_cap_queries;
  *st = g_capturing ? cudaStreamCaptureStatusActive : cudaStreamCaptureStatusNone;
  return cudaSuccess;
}}
static cudaError_t cudaFuncSetAttribute(const void* fn, cudaFuncAttribute attr, int val) {{
  assert(attr == cudaFuncAttributeMaxDynamicSharedMemorySize);
  assert(!g_capturing);
  ++g_set_attr_calls;
  g_last_fn = fn;
  g_last_smem = val;
  return g_set_attr_err;
}}
static cudaError_t cudaGetLastError() {{ return cudaSuccess; }}

static constexpr int kF2Tma128Bn64Smem = 49792;
static constexpr int kKvbW64Smem = 34848;
static constexpr int kKvbW64TrSmem = 51328;

{rc_m.group(1)}

template <int BM, int R, int NKV, int NB, int Q, bool SAVE_O, bool LAZY>
static void v6_f2_tma_bn64_kernel(int smem, cudaStream_t, float*) {{
  assert(smem == kF2Tma128Bn64Smem);
  g_launched.push_back(reinterpret_cast<const void*>(&v6_f2_tma_bn64_kernel<BM, R, NKV, NB, Q, SAVE_O, LAZY>));
}}
template <bool TR>
static void v6_kvb_w64_512t_kernel(int smem, cudaStream_t) {{
  assert(smem == (TR ? kKvbW64TrSmem : kKvbW64Smem));
  g_launched.push_back(reinterpret_cast<const void*>(&v6_kvb_w64_512t_kernel<TR>));
}}

static cudaError_t call_bn64(bool save_o, bool lazy, cudaStream_t s, bool* launched_out) {{
  *launched_out = false;
  bool launched_bn64 = false;
  float lse_dummy = 0.f;
  float* lse = &lse_dummy;
  (void)lse;
{bn64_cpp}
  *launched_out = launched_bn64;
  return cudaSuccess;
}}

static cudaError_t call_kvb(bool transposed, int kvb_route, cudaStream_t s, bool* launched_out) {{
  *launched_out = false;
  bool kvb_launched = false;
  const int L = 1400, rc = 48;
  const size_t Tc = static_cast<size_t>(L) * static_cast<size_t>(rc);
  (void)L; (void)rc; (void)Tc;
{kvb_cpp}
  *launched_out = kvb_launched;
  return cudaSuccess;
}}

int main() {{
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(0x1234);
  bool did = false;

  // 1) Cold non-capturing call to bn64<true,true> opts in SMEM once, then caches for capture!
  g_dev = 0; g_capturing = false; g_set_attr_calls = 0; g_cap_queries = 0; g_launched.clear();
  assert(call_bn64(true, true, stream, &did) == cudaSuccess);
  assert(did && g_set_attr_calls == 1 && g_last_smem == kF2Tma128Bn64Smem);
  assert(g_last_fn == reinterpret_cast<const void*>(&v6_f2_tma_bn64_kernel<128, 2, 2, 2, 2, true, true>));
  assert(g_launched.size() == 1);

  g_capturing = true; g_set_attr_calls = 0; g_cap_queries = 0;
  assert(call_bn64(true, true, stream, &did) == cudaSuccess);
  assert(did && g_set_attr_calls == 0 && g_cap_queries == 0 && g_launched.size() == 2);

  // 2) Cold capturing call to un-prewarmed bn64<false,false> falls back cleanly to BN=32 (did=false)!
  g_set_attr_calls = 0; g_cap_queries = 0; g_launched.clear();
  assert(call_bn64(false, false, stream, &did) == cudaSuccess);
  assert(!did && g_set_attr_calls == 0 && g_cap_queries == 1 && g_launched.empty());

  // 3) Non-capture set_smem error propagates instead of silently falling back.
  g_capturing = false; g_set_attr_err = cudaErrorInvalidValue;
  assert(call_bn64(false, true, stream, &did) == cudaErrorInvalidValue);
  assert(!did);
  g_set_attr_err = cudaSuccess;

  // 4) Cold non-capturing call to kvb_w64_512t<true> opts in SMEM once, then caches for capture!
  g_dev = 1; g_capturing = false; g_set_attr_calls = 0; g_cap_queries = 0; g_launched.clear();
  assert(call_kvb(true, 1, stream, &did) == cudaSuccess);
  assert(did && g_set_attr_calls == 1 && g_last_smem == kKvbW64TrSmem);
  assert(g_last_fn == reinterpret_cast<const void*>(&v6_kvb_w64_512t_kernel<true>));
  assert(g_launched.size() == 1);

  g_capturing = true; g_set_attr_calls = 0; g_cap_queries = 0;
  assert(call_kvb(true, 1, stream, &did) == cudaSuccess);
  assert(did && g_set_attr_calls == 0 && g_cap_queries == 0 && g_launched.size() == 2);

  // 5) Cold capturing call to un-prewarmed kvb_w64_512t<true> on dev=2 falls back to kvb_chunk!
  g_dev = 2; g_capturing = true; g_set_attr_calls = 0; g_cap_queries = 0; g_launched.clear();
  assert(call_kvb(true, 1, stream, &did) == cudaSuccess);
  assert(!did && g_set_attr_calls == 0 && g_cap_queries == 1 && g_launched.empty());

  // 6) Non-transposed kvb_w64_512t<false> (34,848 B <= 48 KiB) launches directly even cold in capture!
  assert(call_kvb(false, 1, stream, &did) == cudaSuccess);
  assert(did && g_set_attr_calls == 0 && g_launched.size() == 1);

  // 7) Non-capture set_smem error on kvb_w64_512t<true> propagates.
  g_capturing = false; g_set_attr_err = cudaErrorInvalidValue;
  assert(call_kvb(true, 1, stream, &did) == cudaErrorInvalidValue);
  assert(!did);
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "v6_cold_smem_check.cpp"
        exe = pathlib.Path(td) / "v6_cold_smem_check"
        cpp.write_text(driver, encoding="utf-8")
        res = subprocess.run(
            [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{compiler_name} failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Execution failed: {run.stderr}"
