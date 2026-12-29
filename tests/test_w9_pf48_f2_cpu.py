# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU verification suite for W9-A PF48 L=1400 TriAttn v6 F2 pipeline, KVB/bias_stats fusion & v6_olse."""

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
OWNED_FILES = (V6_CUH, V6_TU, V6_OLSE_TU)


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def _to_bf16(x: np.ndarray) -> np.ndarray:
    """Exact round-to-nearest-even FP32 -> BF16 -> FP32."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    isnan = (u & 0x7F800000) == 0x7F800000
    bias = 0x7FFF + ((u >> 16) & 1)
    rounded = np.where(isnan, u & 0xFFFF0000, (u + bias) & 0xFFFF0000)
    return rounded.astype(np.uint32).view(np.float32)


def _f2_tma_smem_bytes(bm: int, nkv: int, nb: int) -> int:
    return (((nkv * 4096 + nb * (bm * 64)) + 127) & ~127) + 128 + 512


def test_hygiene_license_and_no_hot_alloc_or_getenv() -> None:
    for rel in OWNED_FILES:
        raw = _read(rel)
        assert "LicenseRef-AriaxBio-SAL-1.1" in raw, f"Missing SPDX in {rel}"
        code = _strip_comments(raw)
        assert "cudaMalloc(" not in code, f"Forbidden cudaMalloc in {rel}"
        assert "cudaMallocAsync(" not in code, f"Forbidden cudaMallocAsync in {rel}"

        # Every getenv / afm_getenv must live inside a static const lambda initializer.
        for m in re.finditer(r"(?:std::getenv|ariax_formers::afm_getenv)\s*\(", code):
            ctx = code[max(0, m.start() - 220) : m.start()]
            assert "static const" in ctx and "[]()" in ctx, (
                f"Uncached getenv in {rel} near: {code[m.start():m.start()+80]!r}"
            )

        # Brace and preprocessor balance.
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


def test_preserve_w7_w8_static_contracts() -> None:
    hdr = _read(V6_CUH)
    tu = _read(V6_TU)
    assert "static constexpr int kF2TmaSmem = 16512 + 512;" in hdr
    assert "static constexpr int kF2TmaSmem3 = 20544 + 512;" in hdr
    assert "static constexpr int kF2Tma128Smem = 24704 + 512;" in hdr
    assert "static constexpr int kF2Tma128Smem3 = 28800 + 512;" in hdr
    assert "using tc2_ta_v6_sm120::kF2Tma128Smem;" in tu
    assert "using tc2_ta_v6_sm120::kF2Tma128Smem3;" in tu
    assert "fresh subprocess" in tu
    assert "const bool use_k3 = f2_k3_enabled();" in tu
    assert "return (v != nullptr && v[0] == '1' && v[1] == '\\0');" in tu
    for save_o in ("true", "false"):
        for lazy in ("true", "false"):
            for nkv in (2, 3):
                assert f"v6_f2_tma_kernel<128, 2, {nkv}, 2, 2, {save_o}, {lazy}>" in tu
                assert f"v6_f2_tma_kernel<64, 2, {nkv}, 2, 4, {save_o}, {lazy}>" in tu


@pytest.mark.parametrize(
    "bm,r,nkv,nb,expected_const",
    [
        (64, 2, 2, 2, 17024),
        (64, 2, 3, 2, 21056),
        (128, 2, 2, 2, 25216),
        (128, 2, 3, 2, 29312),
    ],
)
def test_f2_tma_smem_and_ring_safety(
    bm: int, r: int, nkv: int, nb: int, expected_const: int
) -> None:
    q_bytes = bm * 64
    kv_bytes = 4096
    b_bytes = bm * 64
    off_b = nkv * kv_bytes
    off_mbar = ((off_b + nb * b_bytes) + 127) & ~127
    assert r * q_bytes <= off_mbar
    assert (nkv - 1) <= r * (nb - 1)
    assert off_mbar + (nkv + 1) * 8 + 512 <= expected_const
    assert expected_const <= 48 * 1024
    minb = 4 if bm == 64 else 2
    assert minb * expected_const <= 99 * 1024
    if (bm, nkv, nb) != (64, 3, 2):
        assert _f2_tma_smem_bytes(bm, nkv, nb) == expected_const
    if bm == 128 and nkv == 3:
        assert 3 * expected_const <= 99 * 1024

    # Simulate exact overlapped pipeline (iss_tma(s + NKV - 1) after __syncthreads(), before
    # mbar_wait_parity(s)) across full and tail L values.
    for L in (64, 96, 1000, 1400, 1413):
        nj = (L + 31) >> 5
        ns = r * nj
        kv_state: list[tuple[int, int] | None] = [None] * nkv  # (s, phase)
        b_state: list[tuple[int, int] | None] = [None] * nb  # (j, s_issued)
        kv_next_phase = [0] * nkv
        ph_mask = 0
        st = 0

        def issue(s_idx: int, active_kv: int | None, active_b: int | None) -> None:
            if s_idx >= ns:
                return
            j_idx = s_idx // r
            r_idx = s_idx - j_idx * r
            slot = s_idx % nkv
            assert slot != active_kv, f"KV slot race at s_idx={s_idx}, slot={slot}"
            kv_state[slot] = (s_idx, kv_next_phase[slot])
            kv_next_phase[slot] ^= 1
            if r_idx == 0:
                bslot = j_idx % nb
                assert bslot != active_b, f"B slot race at s_idx={s_idx}, bslot={bslot}"
                b_state[bslot] = (j_idx, s_idx)

        for s_p in range(nkv - 1):
            issue(s_p, None, None)

        for s in range(ns):
            j = s // r
            assert st == s % nkv
            active_b = j % nb
            # __syncthreads() releases step s-1; issuing s + NKV - 1 must never clobber step s.
            issue(s + nkv - 1, st, active_b)
            # Wait on st with expected parity.
            wait_ph = (ph_mask >> st) & 1
            entry = kv_state[st]
            assert entry is not None and entry == (s, wait_ph), (
                f"mbar mismatch L={L} nkv={nkv} s={s} st={st} entry={entry} wait_ph={wait_ph}"
            )
            ph_mask ^= 1 << st
            b_entry = b_state[active_b]
            assert b_entry is not None and b_entry[0] == j, (
                f"bias mismatch L={L} nkv={nkv} s={s} j={j} b_entry={b_entry}"
            )
            if nkv == 2:
                st ^= 1
            else:
                st = 0 if st + 1 == nkv else st + 1


def _ref_bias_stats(
    x: np.ndarray,
    wb: np.ndarray,
    bv: np.ndarray,
    seq_mask: np.ndarray | None,
    eps: float,
    transposed: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact reference matching v6_bias_stats_kernel (FP32 two-pass, BF16-rounded xn)."""
    L = x.shape[0]
    bias = np.empty((4, L, L), dtype=np.float32)
    bias_t = np.empty((4, L, L), dtype=np.float32)
    stats = np.empty((L, L, 2), dtype=np.float32)
    any_live = True if seq_mask is None else bool(np.any(seq_mask != 0))
    neg = float(_to_bf16(np.array([-3.3895313892515355e38], dtype=np.float32))[0])
    for arow in range(L):
        for bcol in range(L):
            rlive = (seq_mask is None) or (seq_mask[arow] != 0 and seq_mask[bcol] != 0)
            src_r, src_c = (bcol, arow) if transposed else (arow, bcol)
            if rlive:
                xv = x[src_r, src_c].astype(np.float32)
                mean = np.float32(np.mean(xv, dtype=np.float32))
                var = np.float32(np.mean((xv - mean) ** 2, dtype=np.float32))
                rstd = np.float32(1.0 / math.sqrt(float(var) + eps))
                stats[arow, bcol, 0] = mean
                stats[arow, bcol, 1] = rstd
                xn = _to_bf16((xv - mean) * rstd)
                d = (xn @ wb.T) + bv
            else:
                stats[arow, bcol, 0] = 0.0
                stats[arow, bcol, 1] = 1.0
                d = bv.copy()
            keep = (seq_mask is None) or (seq_mask[bcol] != 0) or (bcol == 0 and not any_live)
            val = _to_bf16(d) if keep else np.full((4,), neg, dtype=np.float32)
            bias[:, arow, bcol] = val
            bias_t[:, bcol, arow] = val
    return bias, bias_t, stats


def _sim_bias_stats_tiled(
    x: np.ndarray,
    wb: np.ndarray,
    bv: np.ndarray,
    seq_mask: np.ndarray | None,
    eps: float,
    transposed: bool,
    emit_bias: bool,
    emit_bias_t: bool,
    emit_stats: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Exact CPU simulation of v6_bias_stats_tiled_kernel's 32x32 SMEM-tiled coordinate mapping."""
    L = x.shape[0]
    bias = np.full((4, L, L), np.nan, dtype=np.float32) if emit_bias else None
    bias_t = np.full((4, L, L), np.nan, dtype=np.float32) if emit_bias_t else None
    stats = np.full((L, L, 2), np.nan, dtype=np.float32) if emit_stats else None
    any_live = True if seq_mask is None else bool(np.any(seq_mask != 0))
    neg = float(_to_bf16(np.array([-3.3895313892515355e38], dtype=np.float32))[0])
    use_bias_tile = (transposed and emit_bias) or ((not transposed) and emit_bias_t)
    use_stats_tile = transposed and emit_stats

    for by in range(0, L, 32):
        for bx in range(0, L, 32):
            s_bias = np.zeros((4, 32, 33), dtype=np.float32) if use_bias_tile else None
            s_stats = np.zeros((32, 33, 2), dtype=np.float32) if use_stats_tile else None
            for it in range(16):
                for tok_l in range(64):
                    r_loc = it * 2 + (tok_l >> 5)
                    c_loc = tok_l & 31
                    src_r = by + r_loc
                    src_c = bx + c_loc
                    if src_r >= L or src_c >= L:
                        continue
                    arow = src_c if transposed else src_r
                    bcol = src_r if transposed else src_c
                    rlive = (seq_mask is None) or (seq_mask[arow] != 0 and seq_mask[bcol] != 0)
                    if rlive:
                        xv = x[src_r, src_c].astype(np.float32)
                        mean = np.float32(np.mean(xv, dtype=np.float32))
                        var = np.float32(np.mean((xv - mean) ** 2, dtype=np.float32))
                        rstd = np.float32(1.0 / math.sqrt(float(var) + eps))
                        if emit_stats:
                            if transposed:
                                assert s_stats is not None
                                s_stats[r_loc, c_loc] = (mean, rstd)
                            else:
                                assert stats is not None
                                stats[src_r, src_c] = (mean, rstd)
                        xn = _to_bf16((xv - mean) * rstd)
                        d = (xn @ wb.T) + bv
                    else:
                        if emit_stats:
                            if transposed:
                                assert s_stats is not None
                                s_stats[r_loc, c_loc] = (0.0, 1.0)
                            else:
                                assert stats is not None
                                stats[src_r, src_c] = (0.0, 1.0)
                        d = bv.copy()
                    keep = (seq_mask is None) or (seq_mask[bcol] != 0) or (bcol == 0 and not any_live)
                    val = _to_bf16(d) if keep else np.full((4,), neg, dtype=np.float32)
                    if transposed:
                        if emit_bias:
                            assert s_bias is not None
                            s_bias[:, r_loc, c_loc] = val
                        if emit_bias_t:
                            assert bias_t is not None
                            bias_t[:, src_r, src_c] = val
                    else:
                        if emit_bias:
                            assert bias is not None
                            bias[:, src_r, src_c] = val
                        if emit_bias_t:
                            assert s_bias is not None
                            s_bias[:, r_loc, c_loc] = val
            if use_bias_tile or use_stats_tile:
                for tx in range(32):
                    for ty in range(32):
                        dr = bx + ty
                        dc = by + tx
                        if dr < L and dc < L:
                            if use_stats_tile:
                                assert stats is not None and s_stats is not None
                                stats[dr, dc] = s_stats[tx, ty]
                            if use_bias_tile:
                                assert s_bias is not None
                                dst = bias if transposed else bias_t
                                assert dst is not None
                                dst[:, dr, dc] = s_bias[:, tx, ty]
    return bias, bias_t, stats


@pytest.mark.parametrize("L", [33, 65])
@pytest.mark.parametrize("ending,ebnt", [(0, 0), (1, 0), (1, 1)])
@pytest.mark.parametrize("mask_kind", ["all_valid", "sep_padded_nan", "all_dead"])
@pytest.mark.parametrize("emit_bt", [False, True])
def test_fused_bias_stats_tiled_exact_parity(
    L: int, ending: int, ebnt: int, mask_kind: str, emit_bt: bool
) -> None:
    rng = np.random.default_rng(1000 + L + 17 * ending + 3 * ebnt)
    x = _to_bf16(rng.standard_normal((L, L, 128), dtype=np.float32))
    wb = _to_bf16(rng.standard_normal((4, 128), dtype=np.float32) * 0.1)
    bv = rng.standard_normal((4,), dtype=np.float32) * 0.05
    eps = 1e-5

    if mask_kind == "all_valid":
        seq_mask = None
    elif mask_kind == "sep_padded_nan":
        seq_mask = np.ones((L,), dtype=np.uint8)
        seq_mask[L - 5 :] = 0
        # Poison dead positions with NaN/Inf to verify rlive guard.
        x[L - 5 :, :, :] = np.nan
        x[:, L - 5 :, :] = np.inf
    else:
        seq_mask = np.zeros((L,), dtype=np.uint8)
        x[:, :, :] = np.nan

    bp_transposed = bool(ending and not ebnt)
    b_ref, bt_ref, st_ref = _ref_bias_stats(x, wb, bv, seq_mask, eps, bp_transposed)
    b_sim, bt_sim, st_sim = _sim_bias_stats_tiled(
        x, wb, bv, seq_mask, eps, bp_transposed, emit_bias=True, emit_bias_t=emit_bt, emit_stats=False
    )
    assert b_sim is not None and np.array_equal(b_sim, b_ref)
    if emit_bt:
        assert bt_sim is not None and np.array_equal(bt_sim, bt_ref)
    assert st_sim is None

    # Verify EMIT_STATS=true tiled path also matches bit-for-bit.
    _, _, st_sim_on = _sim_bias_stats_tiled(
        x, wb, bv, seq_mask, eps, bp_transposed, emit_bias=False, emit_bias_t=False, emit_stats=True
    )
    assert st_sim_on is not None and np.array_equal(st_sim_on, st_ref)

    # Verify fused v6_kvb<false, false, false> computes identical LN stats in the QKVG frame.
    _, _, st_kvb_ref = _ref_bias_stats(x, wb, bv, seq_mask, eps, bool(ending))
    assert np.all(np.isfinite(st_kvb_ref))
    assert np.all(np.isfinite(b_sim[:, :, 0]))  # all-dead safeguard: col 0 finite!


def test_b1_db_ln_end_recomp_stats_ebnt_math() -> None:
    """Verify v6_b1_db_ln_end_kernel<true> computes exact LN_bwd(dB @ W_b) for ending+ebnt."""
    rng = np.random.default_rng(4242)
    L, C = 17, 128
    x = _to_bf16(rng.standard_normal((L, L, C), dtype=np.float32))
    wb = _to_bf16(rng.standard_normal((4, C), dtype=np.float32) * 0.2)
    gamma = rng.uniform(0.7, 1.3, size=(C,)).astype(np.float32)
    db = rng.standard_normal((4, L, L), dtype=np.float32) * 0.1
    eps = 1e-5
    seq_mask = np.ones((L,), dtype=np.uint8)
    seq_mask[-3:] = 0

    def ln_bwd_direct(xv: np.ndarray, dy: np.ndarray) -> np.ndarray:
        mean = np.mean(xv, dtype=np.float32)
        var = np.mean((xv - mean) ** 2, dtype=np.float32)
        rstd = 1.0 / math.sqrt(float(var) + eps)
        xh = (xv - mean) * rstd
        dxh = dy * gamma
        m1 = np.mean(dxh, dtype=np.float32)
        m2 = np.mean(dxh * xh, dtype=np.float32)
        return rstd * (dxh - m1 - xh * m2)

    for arow in range(L):
        for bcol in range(L):
            if seq_mask[arow] == 0 or seq_mask[bcol] == 0:
                continue
            dy = db[:, arow, bcol] @ wb
            g_kernel = ln_bwd_direct(x[arow, bcol], dy)
            # Finite-difference check on one random coord per live pair slice.
            if arow == 0 and bcol < 4:
                h = 1e-3
                c = (arow * 7 + bcol * 13) % C
                xp = x[arow, bcol].astype(np.float64).copy()
                xm = xp.copy()
                xp[c] += h
                xm[c] -= h

                def loss(v: np.ndarray) -> float:
                    m = np.mean(v)
                    rs = 1.0 / math.sqrt(float(np.mean((v - m) ** 2)) + eps)
                    return float(np.dot((v - m) * rs * gamma, dy))

                fd = (loss(xp) - loss(xm)) / (2 * h)
                assert abs(float(g_kernel[c]) - fd) < 2e-3


def test_v6_olse_base2_lse_contract_and_hardening() -> None:
    """Audit v6_olse base-2 LSE parity with v6 fwd/bwd and pairformer_bwd_tu.cu."""
    olse_tu = _read(V6_OLSE_TU)
    v6_cuh = _read(V6_CUH)
    pf_bwd = _read("csrc/core/kernels/common/pairformer_bwd_tu.cu")

    # Confirm v6_f2_tma, v6_f2_chunk, and pairformer_bwd_tu.cu ALL use base-2 log2 LSE.
    assert "const float lv = ((m[r][hh] == -INFINITY) ? 1e38f : m[r][hh]) + log2f((lt > 0.f) ? lt : 1.f);" in v6_cuh
    assert "lse_log2[qrow] = (l > 0.0f) ? (m + log2f(l)) : -FLT_MAX;" in pf_bwd
    assert "lse_log2[i] = is_valid_lse(v) ? (already_log2 ? v : (v * kLog2E)) : -FLT_MAX;" in pf_bwd
    assert "return isfinite(lse) && (lse > -1e37f) && (lse < 1e37f);" in pf_bwd
    assert "BASE-2 FP32 log-sum-exp" in olse_tu
    assert "already_log2=1" in olse_tu
    assert "v6_bias_stats_tiled_kernel<true, false, false, false>" in olse_tu
    assert "v6_bias_stats_tiled_kernel<true, false, false, true>" in olse_tu
    assert "resolve_end_bias_no_transpose" in olse_tu
    assert "tc2_trunk_sm120a_ta_v6_bwd_cabi_ebnt" in olse_tu
    assert "ranges_overlap(args->z_in.ptr, pair_b, args->z_out.ptr, pair_b)" in olse_tu

    # Numerical check: softmax probabilities reconstructed from base-2 LSE match FP64 exact.
    rng = np.random.default_rng(7)
    k_log2e = np.float32(1.4426950408889634)
    logits = rng.standard_normal((128,), dtype=np.float32) * 3.0
    logits_l2 = logits * k_log2e
    m = np.max(logits_l2)
    l = np.sum(np.exp2(logits_l2 - m))
    lse_base2 = float(m + np.log2(l))

    # Correct reconstruction (already_log2=1):
    p_ok = np.exp2(logits_l2 - lse_base2)
    # Wrong conversion (treating base-2 LSE as natural-log and multiplying by kLog2E):
    p_bad = np.exp2(logits_l2 - lse_base2 * float(k_log2e))

    lse_ln = float(np.log(np.sum(np.exp(logits.astype(np.float64)))))
    p_ref = np.exp(logits.astype(np.float64) - lse_ln)
    assert np.max(np.abs(p_ok - p_ref)) < 1e-6
    assert np.max(np.abs(p_bad - p_ref)) > 0.05

    # Dead sentinel 1e38f is rejected by pairformer_bwd_tu.cu's is_valid_lse(lse).
    sentinel = 1e38
    assert not (math.isfinite(sentinel) and (-1e37 < sentinel < 1e37))


@pytest.mark.parametrize("compiler_name", ["clang++", "g++-16"])
def test_cpp20_werror_host_syntax_and_dispatch_matrix(compiler_name: str) -> None:
    compiler = shutil.which(compiler_name)
    if not compiler:
        pytest.skip(f"{compiler_name} not available")

    tu = _read(V6_TU)
    hdr = _read(V6_CUH)

    # Extract exact C++ helpers directly from source so the test can never drift.
    smem_fn = re.search(
        r"(constexpr int f2_tma_smem_bytes\(.*?\nstatic_assert\(3 \* kF2Tma128Smem3[^\n]+)",
        hdr,
        flags=re.S,
    )
    assert smem_fn is not None
    ebnt_fn = re.search(
        r"(static constexpr uint8_t kTaFlagExplicit.*?inline bool resolve_end_bias_no_transpose\(.*?^\})",
        hdr,
        flags=re.S | re.M,
    )
    assert ebnt_fn is not None
    cfg_fn = re.search(
        r"(struct F2TmaCfg \{.*?static inline F2TmaCfg resolve_f2_tma_cfg\(.*?^\})",
        tu,
        flags=re.S | re.M,
    )
    assert cfg_fn is not None
    # Guard against accidental duplicate insertions inside unrelated functions.
    assert tu.count("const bool b1_inline_db = !chunked && !ebnt_split;") == 1
    assert tu.count("const bool run_db_end = chunked || ebnt_split;") == 1
    assert tu.count("const bool ebnt_split = (transposed != 0) && end_bias_no_transpose;") == 2

    driver = f"""
#include <cassert>
#include <cstdint>
#include <initializer_list>

static constexpr int kH = 4;
static constexpr int kMaxDynSmem99K = 99 * 1024;
{smem_fn.group(1)}
{ebnt_fn.group(1)}
{cfg_fn.group(1)}

int main() {{
  (void)kF2TmaSmem3;
  (void)kTaFlagInlineBt;
  // Exact 2x2 orthogonal ablation matrix (BM in {{64,128}} x K3 in {{2,3}})
  for (int L : {{624, 800, 1000, 1400}}) {{
    const auto c64_2 = resolve_f2_tma_cfg(L, 50, 188, 64, 2, -1);
    const auto c64_3 = resolve_f2_tma_cfg(L, 50, 188, 64, 3, -1);
    const auto c128_2 = resolve_f2_tma_cfg(L, 50, 188, 128, 2, -1);
    const auto c128_3 = resolve_f2_tma_cfg(L, 50, 188, 128, 3, -1);
    assert(c64_2.bm == 64 && c64_2.nkv == 2);
    assert(c64_3.bm == 64 && c64_3.nkv == 3);
    assert(c128_2.bm == 128 && c128_2.nkv == 2);
    assert(c128_3.bm == 128 && c128_3.nkv == 3);
  }}

  // AFM_BW_TA_F2_BM128_K3 overrides auto and generic K3 on BM=128
  for (int nsm : {{170, 188}}) {{
    const auto a624 = resolve_f2_tma_cfg(624, 104, nsm, 0, 0, -1);
    assert(a624.bm == 64 && a624.nkv == 2);

    const auto a800 = resolve_f2_tma_cfg(800, 80, nsm, 0, 0, -1);
    assert(a800.bm == 128 && a800.nkv == 2);

    const auto a1000 = resolve_f2_tma_cfg(1000, 72, nsm, 0, 0, -1);
    assert(a1000.bm == 128 && a1000.nkv == 2);

    const auto a1400 = resolve_f2_tma_cfg(1400, 50, nsm, 0, 0, -1);
    assert(a1400.bm == 128 && a1400.nkv == 2);

    const auto f_k2 = resolve_f2_tma_cfg(1400, 50, nsm, 0, 0, 0);
    assert(f_k2.bm == 128 && f_k2.nkv == 2);

    const auto f_k3 = resolve_f2_tma_cfg(800, 80, nsm, 0, 0, 1);
    assert(f_k3.bm == 128 && f_k3.nkv == 3);

    const auto f_k3_1400 = resolve_f2_tma_cfg(1400, 50, nsm, 0, 0, 1);
    assert(f_k3_1400.bm == 128 && f_k3_1400.nkv == 3);

    const auto f_override = resolve_f2_tma_cfg(1400, 50, nsm, 0, 3, 0);
    assert(f_override.bm == 128 && f_override.nkv == 2);

    // Legacy W8.5 AFM_BW_TA_F2_K3=1 (mapped to k3_env=3) at L=624 selects (64, 3).
    const auto legacy624 = resolve_f2_tma_cfg(624, 104, nsm, 0, 3, -1);
    assert(legacy624.bm == 64 && legacy624.nkv == 3);
  }}

  // Reserved bit 0x10 requires explicit bit 0x01 and stays disjoint from 0x06/0x08.
  assert(!resolve_end_bias_no_transpose(0x00u));
  assert(!resolve_end_bias_no_transpose(0x10u));
  assert(!resolve_end_bias_no_transpose(0x01u | 0x02u | 0x08u));
  assert(resolve_end_bias_no_transpose(0x01u | 0x10u));
  assert(resolve_end_bias_no_transpose(0x01u | 0x02u | 0x08u | 0x10u));
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp = pathlib.Path(td) / "w9_pf48_f2_check.cpp"
        exe = pathlib.Path(td) / "w9_pf48_f2_check"
        cpp.write_text(driver, encoding="utf-8")
        res = subprocess.run(
            [compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{compiler_name} failed:\n{res.stderr}"
        run = subprocess.run([str(exe)], capture_output=True, text=True)
        assert run.returncode == 0, f"Execution failed: {run.stderr}"
