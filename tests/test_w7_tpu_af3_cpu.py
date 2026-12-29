# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
# Governed by the Ariax Bio Source-Available License 1.1 (see LICENSE).

"""CPU & JAX interpret verification for Wave 7 TPU v6e AF3 Pairformer ops and VJP routing."""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from ariax_formers.tpu import _pallas_tpu, _pallas_transition_tpu, _pallas_trimul_mosaic, _tpu_tuning, backend as tpu_backend


def _cos_sim(a: Any, b: Any) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


# ---------------------------------------------------------------------------
# 1. pallas_pair_swiglu_bf16 forward & VJP parity (bias-free & biased LN)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_ln_offset", [False, True])
@pytest.mark.parametrize("with_biases", [False, True])
@pytest.mark.parametrize("residual_add", [True, False])
def test_pair_swiglu_fwd_and_vjp_parity_interpret(
    with_ln_offset: bool,
    with_biases: bool,
    residual_add: bool,
) -> None:
    rng = np.random.default_rng(17 + int(with_ln_offset) + 2 * int(with_biases) + 4 * int(residual_add))
    n, c, h = 16, 32, 64
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.4, jnp.bfloat16)
    s = jnp.asarray(rng.standard_normal((c,)) * 0.2 + 1.0, jnp.float32)
    o = jnp.asarray(rng.standard_normal((c,)) * 0.1, jnp.float32) if with_ln_offset else None
    w_a = jnp.asarray(rng.standard_normal((c, h)) * (1.0 / np.sqrt(c)), jnp.bfloat16)
    w_b = jnp.asarray(rng.standard_normal((c, h)) * (1.0 / np.sqrt(c)), jnp.bfloat16)
    w_out = jnp.asarray(rng.standard_normal((h, c)) * (1.0 / np.sqrt(h)), jnp.bfloat16)
    b_a = jnp.asarray(rng.standard_normal((h,)) * 0.05, jnp.float32) if with_biases else None
    b_b = jnp.asarray(rng.standard_normal((h,)) * 0.05, jnp.float32) if with_biases else None
    b_out = jnp.asarray(rng.standard_normal((c,)) * 0.05, jnp.float32) if with_biases else None
    cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.25, jnp.bfloat16)

    def _pl_fn(xi, si, wai, wbi, woi, oi, bai, bbi, boi):
        return _pallas_transition_tpu.pallas_pair_swiglu_bf16(
            xi, si, wai, wbi, woi,
            ln_offset=oi, b_a=bai, b_b=bbi, b_out=boi,
            residual_add=residual_add, m_tile=128, bi=8, interpret=True,
        )

    def _rf_fn(xi, si, wai, wbi, woi, oi, bai, bbi, boi):
        return _pallas_transition_tpu.reference_pair_swiglu(
            xi, si, wai, wbi, woi,
            ln_offset=oi, b_a=bai, b_b=bbi, b_out=boi,
            residual_add=residual_add,
        )

    y_pl = _pl_fn(x, s, w_a, w_b, w_out, o, b_a, b_b, b_out)
    y_rf = _rf_fn(x, s, w_a, w_b, w_out, o, b_a, b_b, b_out)
    assert y_pl.dtype == jnp.bfloat16
    assert np.all(np.isfinite(np.asarray(y_pl, dtype=np.float32)))
    assert _cos_sim(y_pl, y_rf) > 0.9999
    assert float(np.max(np.abs(np.asarray(y_pl, jnp.float32) - np.asarray(y_rf, jnp.float32)))) < 3e-2

    # Design mode (argnums=0): zero parameter-grad einsums emitted in jaxpr!
    def _loss_x(xi):
        return jnp.sum(_pl_fn(xi, s, w_a, w_b, w_out, o, b_a, b_b, b_out).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_x_ref(xi):
        return jnp.sum(_rf_fn(xi, s, w_a, w_b, w_out, o, b_a, b_b, b_out).astype(jnp.float32) * cot.astype(jnp.float32))

    jaxpr_x = jax.make_jaxpr(jax.grad(_loss_x))(x)
    outer_prims = [e.primitive.name for e in jaxpr_x.jaxpr.eqns]
    assert outer_prims.count("pallas_call") == 1 or "custom_vjp_call" in outer_prims
    assert "dot_general" not in outer_prims, f"Unexpected outer dW dot_general in argnums=0 jaxpr: {outer_prims}"
    # Confirm ZERO outer dot_general inside custom_vjp_call_jaxpr.eqns either:
    inner_jaxprs = [e.params.get("call_jaxpr") for e in jaxpr_x.jaxpr.eqns if e.primitive.name == "custom_vjp_call"]
    assert "pallas_call" in str(jaxpr_x)
    for cj in inner_jaxprs:
        if cj is not None:
            assert all(ie.primitive.name != "dot_general" for ie in cj.jaxpr.eqns)
    # Count pallas_call eqns in top-level jaxpr: exactly 1 fwd (in custom_vjp) + 1 bwd_dx (no param grads).
    assert "afm_tpu_pairswiglu_fwd" in str(jaxpr_x)
    assert "afm_tpu_pairswiglu_bwd_dx" in str(jaxpr_x)
    assert sum(1 for e in jaxpr_x.jaxpr.eqns if e.primitive.name == "dot_general") == 0

    dx_pl = jax.jit(jax.grad(_loss_x))(x)
    dx_rf = jax.jit(jax.grad(_loss_x_ref))(x)
    assert np.all(np.isfinite(np.asarray(dx_pl, dtype=np.float32)))
    assert _cos_sim(dx_pl, dx_rf) > 0.999

    # Full-param mode (argnums=all): exact grads for x, ln_scale, w_a, w_b, w_out (+ optional offset/biases)
    def _loss_all(xi, si, wai, wbi, woi, oi, bai, bbi, boi):
        return jnp.sum(_pl_fn(xi, si, wai, wbi, woi, oi, bai, bbi, boi).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_all_ref(xi, si, wai, wbi, woi, oi, bai, bbi, boi):
        return jnp.sum(_rf_fn(xi, si, wai, wbi, woi, oi, bai, bbi, boi).astype(jnp.float32) * cot.astype(jnp.float32))

    arg_list = [x, s, w_a, w_b, w_out]
    idxs = [0, 1, 2, 3, 4]
    if with_ln_offset:
        idxs.append(5)
    if with_biases:
        idxs.extend([6, 7, 8])

    g_pl = jax.grad(_loss_all, argnums=tuple(idxs))(x, s, w_a, w_b, w_out, o, b_a, b_b, b_out)
    g_rf = jax.grad(_loss_all_ref, argnums=tuple(idxs))(x, s, w_a, w_b, w_out, o, b_a, b_b, b_out)
    for idx_i, gp, gr in zip(idxs, g_pl, g_rf):
        assert np.all(np.isfinite(np.asarray(gp, dtype=np.float32))), f"non-finite grad arg {idx_i}"
        assert _cos_sim(gp, gr) > 0.995, f"grad mismatch on arg {idx_i}: cos={_cos_sim(gp, gr)}"
    del arg_list


def test_pair_swiglu_symbolic_zero_cotangent_and_drop_scale() -> None:
    rng = np.random.default_rng(101)
    n, c, h = 16, 32, 64
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.3, jnp.bfloat16)
    s = jnp.asarray(rng.standard_normal((c,)) * 0.1 + 1.0, jnp.float32)
    w_a = jnp.asarray(rng.standard_normal((c, h)) * 0.1, jnp.bfloat16)
    w_b = jnp.asarray(rng.standard_normal((c, h)) * 0.1, jnp.bfloat16)
    w_out = jnp.asarray(rng.standard_normal((h, c)) * 0.1, jnp.bfloat16)
    ds = jnp.asarray(rng.uniform(0.5, 1.5, (n, n)), jnp.float32)

    # Zero cotangent via unused output triggers JAX's internal SymbolicZero path inside _bwd.
    def _unused_out(xi, si, wa, wb, wo):
        _ = _pallas_transition_tpu.pallas_pair_swiglu_bf16(
            xi, si, wa, wb, wo, drop_scale=ds, m_tile=64, bi=8, interpret=True
        )
        return jnp.sum(xi.astype(jnp.float32) * 0.0)

    jp_zero = str(jax.make_jaxpr(jax.grad(_unused_out, argnums=(0, 1, 2, 3, 4)))(x, s, w_a, w_b, w_out))
    assert "afm_tpu_pairswiglu_bwd_dx" not in jp_zero, "SymbolicZero cotangent should skip bwd kernel"
    gs = jax.grad(_unused_out, argnums=(0, 1, 2, 3, 4))(x, s, w_a, w_b, w_out)
    for g in gs:
        assert np.all(np.asarray(g, dtype=np.float32) == 0.0)

    # Active gradient with drop_scale matches reference closely.
    cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.2, jnp.bfloat16)
    g_pl = jax.grad(
        lambda xi: jnp.sum(
            _pallas_transition_tpu.pallas_pair_swiglu_bf16(
                xi, s, w_a, w_b, w_out, drop_scale=ds, m_tile=64, bi=8, interpret=True
            ).astype(jnp.float32)
            * cot.astype(jnp.float32)
        )
    )(x)
    g_rf = jax.grad(
        lambda xi: jnp.sum(
            _pallas_transition_tpu.reference_pair_swiglu(
                xi, s, w_a, w_b, w_out, drop_scale=ds
            ).astype(jnp.float32)
            * cot.astype(jnp.float32)
        )
    )(x)
    assert _cos_sim(g_pl, g_rf) > 0.999


def test_pair_swiglu_multi_chunk_matches_single_chunk() -> None:
    rng = np.random.default_rng(42)
    n, c, h = 16, 32, 64
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.3, jnp.bfloat16)
    s = jnp.asarray(rng.standard_normal((c,)) * 0.1 + 1.0, jnp.float32)
    w_a = jnp.asarray(rng.standard_normal((c, h)) * 0.1, jnp.bfloat16)
    w_b = jnp.asarray(rng.standard_normal((c, h)) * 0.1, jnp.bfloat16)
    w_out = jnp.asarray(rng.standard_normal((h, c)) * 0.1, jnp.bfloat16)

    y_1 = _pallas_transition_tpu.pallas_pair_swiglu_bf16(
        x, s, w_a, w_b, w_out, bi=16, m_tile=256, interpret=True
    )
    y_multi = _pallas_transition_tpu.pallas_pair_swiglu_bf16(
        x, s, w_a, w_b, w_out, bi=16, m_tile=32, interpret=True
    )
    np.testing.assert_allclose(
        np.asarray(y_1, jnp.float32), np.asarray(y_multi, jnp.float32), atol=1e-3, rtol=1e-3
    )


# ---------------------------------------------------------------------------
# 2. T3_shape_gates argnums=0 vs argnums=all VJP routing logic
# ---------------------------------------------------------------------------


def test_t3_tuning_thresholds_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AFM_TPU_TRIATTN_FULL_PARAM_MIN_N", raising=False)
    monkeypatch.delenv("AFM_TPU_TRIMUL_FULL_PARAM_XLA_MAX_N", raising=False)

    assert _tpu_tuning.recommended_triattn_full_param_min_n(chip_version="v6e", mxu_column_size=256) == 384
    assert _tpu_tuning.recommended_triattn_full_param_min_n(chip_version="v5e", mxu_column_size=128) == 0
    assert _tpu_tuning.recommended_trimul_full_param_xla_max_n(chip_version="v6e", mxu_column_size=256) == 384
    assert _tpu_tuning.recommended_trimul_full_param_xla_max_n(chip_version="v5e", mxu_column_size=128) == 0

    monkeypatch.setenv("AFM_TPU_TRIATTN_FULL_PARAM_MIN_N", "512")
    monkeypatch.setenv("AFM_TPU_TRIMUL_FULL_PARAM_XLA_MAX_N", "256")
    assert _tpu_tuning.recommended_triattn_full_param_min_n(chip_version="v6e", mxu_column_size=256) == 512
    assert _tpu_tuning.recommended_trimul_full_param_xla_max_n(chip_version="v6e", mxu_column_size=256) == 256


def test_triattn_fused_v2_vjp_routing_argnums0_vs_all() -> None:
    """Verify TriAttn full-param dW routes to single-pass XLA below min_n, keeping Pallas for argnums=0 and >=min_n."""
    rng = np.random.default_rng(7)
    n, c, h, d = 8, 128, 4, 32
    x_ln = jnp.asarray(rng.standard_normal((n, n, c)) * 0.2, jnp.bfloat16)
    tb = jnp.asarray(rng.standard_normal((h, n, n)) * 0.1, jnp.bfloat16)
    sm = jnp.ones((n, n), jnp.float32)
    wq = jnp.asarray(rng.standard_normal((c, h, d)) * 0.08, jnp.bfloat16)
    wk = jnp.asarray(rng.standard_normal((c, h, d)) * 0.08, jnp.bfloat16)
    wv = jnp.asarray(rng.standard_normal((c, h, d)) * 0.08, jnp.bfloat16)
    wg = jnp.asarray(rng.standard_normal((c, h, d)) * 0.08, jnp.bfloat16)
    wo = jnp.asarray(rng.standard_normal((h, d, c)) * 0.08, jnp.bfloat16)
    bo = jnp.asarray(rng.standard_normal((c,)) * 0.02, jnp.float32)
    bg = jnp.asarray(rng.standard_normal((h, d)) * 0.02, jnp.float32)
    xr = jnp.zeros((1,), jnp.bfloat16)
    ds = jnp.zeros((1,), jnp.float32)
    cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.2, jnp.bfloat16)

    op_routed = _pallas_tpu._make_triattn_fused_v2_op(
        d ** -0.5, 96 * 1024 * 1024, jnp.bfloat16, c, h, d, n,
        4, 4, False, False, False, "auto", True, False, "none", False, jnp.bfloat16,
        "h_outer", 1, None, 384,  # full_param_min_n=384 > n=8 -> route full-param dW to XLA
    )
    op_pallas = _pallas_tpu._make_triattn_fused_v2_op(
        d ** -0.5, 96 * 1024 * 1024, jnp.bfloat16, c, h, d, n,
        4, 4, False, False, False, "auto", True, False, "none", False, jnp.bfloat16,
        "h_outer", 1, None, 0,  # full_param_min_n=0 -> keep Pallas even for argnums=all
    )

    def _loss_routed(xl, b, wq_, wk_, wv_, wg_, wo_, bo_, bg_):
        return jnp.sum(op_routed(xl, b, sm, wq_, wk_, wv_, wg_, wo_, bo_, bg_, xr, ds).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_pallas(xl, b, wq_, wk_, wv_, wg_, wo_, bo_, bg_):
        return jnp.sum(op_pallas(xl, b, sm, wq_, wk_, wv_, wg_, wo_, bo_, bg_, xr, ds).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_ref(xl, b, wq_, wk_, wv_, wg_, wo_, bo_, bg_):
        return jnp.sum(
            _pallas_tpu.reference_triattn_fused_v2(
                xl, b, sm, wq_, wk_, wv_, wg_, wo_, bo_, b_g=bg_, residual_add=False, scale=d ** -0.5
            ).astype(jnp.float32)
            * cot.astype(jnp.float32)
        )

    # argnums=0 stays on Pallas Mosaic even when full_param_min_n=384.
    jp_design = str(jax.make_jaxpr(jax.grad(_loss_routed, argnums=0))(x_ln, tb, wq, wk, wv, wg, wo, bo, bg))
    assert "pallas_call" in jp_design

    # argnums=all routes cleanly to single-pass XLA (ZERO pallas_call in jaxpr!) and matches ref exactly.
    jp_all = str(jax.make_jaxpr(jax.grad(_loss_routed, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8)))(x_ln, tb, wq, wk, wv, wg, wo, bo, bg))
    assert "pallas_call" not in jp_all, f"Expected XLA route with zero pallas_call for argnums=all:\n{jp_all[:800]}"

    grads_routed = jax.grad(_loss_routed, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8))(x_ln, tb, wq, wk, wv, wg, wo, bo, bg)
    grads_ref = jax.grad(_loss_ref, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8))(x_ln, tb, wq, wk, wv, wg, wo, bo, bg)
    for idx_i, (gr, gf) in enumerate(zip(grads_routed, grads_ref)):
        assert np.all(np.isfinite(np.asarray(gr, jnp.float32)))
        assert _cos_sim(gr, gf) > 0.9999, f"TriAttn XLA-routed grad mismatch arg {idx_i}"

    # When full_param_min_n=0 (e.g., L>=384 on v6e), Pallas remains active for argnums=all.
    jp_all_pallas = str(jax.make_jaxpr(jax.grad(_loss_pallas, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8)))(x_ln, tb, wq, wk, wv, wg, wo, bo, bg))
    assert "pallas_call" in jp_all_pallas


def test_trimul_3stage_vjp_routing_argnums0_vs_all() -> None:
    """Verify TriMul 3-Stage keeps Pallas for argnums=0 and routes full-param dW cleanly at L<=384 and skips dup s3_bwd/s1_bwd above."""
    rng = np.random.default_rng(13)
    n, c = 16, 128
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.2, jnp.bfloat16)
    w_pg4 = jnp.asarray(rng.standard_normal((c, 4 * c)) * 0.05, jnp.bfloat16)
    b_pg4 = jnp.asarray(rng.standard_normal((4 * c,)) * 0.02, jnp.float32)
    lis = jnp.asarray(rng.standard_normal((c,)) * 0.1 + 1.0, jnp.float32)
    lio = jnp.asarray(rng.standard_normal((c,)) * 0.05, jnp.float32)
    lcs = jnp.asarray(rng.standard_normal((c,)) * 0.1 + 1.0, jnp.float32)
    lco = jnp.asarray(rng.standard_normal((c,)) * 0.05, jnp.float32)
    wo = jnp.asarray(rng.standard_normal((c, c)) * 0.05, jnp.bfloat16)
    bo = jnp.asarray(rng.standard_normal((c,)) * 0.02, jnp.float32)
    wg = jnp.asarray(rng.standard_normal((c, c)) * 0.05, jnp.bfloat16)
    bg = jnp.asarray(rng.standard_normal((c,)) * 0.02, jnp.float32)
    mk = jnp.ones((n, n), jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.15, jnp.bfloat16)

    def _call(max_n, xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_):
        return _pallas_trimul_mosaic.pallas_trimul_3stage(
            xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_,
            pair_mask=mk, residual_add=True, interpret=True, bi_fwd=8, bi_bwd=8,
            full_param_xla_max_n=max_n,
        )

    def _loss_xla_route(xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_):
        return jnp.sum(_call(384, xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_pallas_high(xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_):
        return jnp.sum(_call(0, xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_).astype(jnp.float32) * cot.astype(jnp.float32))

    # argnums=0 keeps Pallas Mosaic (both fwd and bwd) even when max_n=384.
    jp_design = str(jax.make_jaxpr(jax.grad(_loss_xla_route, argnums=0))(x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg))
    assert "pallas_call" in jp_design
    assert jp_design.count("pallas_call") >= 4  # s1_fwd, s3_fwd, s3_bwd, s1_bwd

    # argnums=all with n=16 <= max_n=384 routes cleanly to single-pass XLA (0 pallas_call!).
    jp_all_xla = str(jax.make_jaxpr(jax.grad(_loss_xla_route, argnums=tuple(range(11))))(x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg))
    assert "pallas_call" not in jp_all_xla

    # argnums=all with n=16 > max_n=0 keeps Pallas fwd (2 calls) but drops redundant s3_bwd/s1_bwd (2 calls, not 4)!
    jp_all_high = str(jax.make_jaxpr(jax.grad(_loss_pallas_high, argnums=tuple(range(11))))(x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg))
    assert jp_all_high.count("tc2_trimul_s3_bwd") == 0
    assert jp_all_high.count("tc2_trimul_s1_bwd") == 0

    g_xla = jax.grad(_loss_xla_route, argnums=tuple(range(11)))(x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg)
    g_high = jax.grad(_loss_pallas_high, argnums=tuple(range(11)))(x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg)
    for idx_i, (gx, gh) in enumerate(zip(g_xla, g_high)):
        assert np.all(np.isfinite(np.asarray(gx, jnp.float32)))
        assert np.all(np.isfinite(np.asarray(gh, jnp.float32)))
        assert _cos_sim(gx, gh) > 0.999, f"TriMul routed vs high-N grad mismatch arg {idx_i}: cos={_cos_sim(gx, gh)}"

    # Design dx also agrees tightly with full-param dx.
    dx_design = jax.grad(_loss_xla_route, argnums=0)(x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg)
    assert _cos_sim(dx_design, g_xla[0]) > 0.999

    # W8 regression: XLA-routed argnums=all uses fused [N,N,C] dot(x_ln, w_pg4) + einsum
    # matching _ref_trimul with zero [N,N,C]<->[C,N,N] layout transposes.
    for eq in ("ikc,jkc->ijc", "kjc,kic->ijc"):
        def _loss_xla_eq(xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_, _eq=eq):
            return jnp.sum(
                _pallas_trimul_mosaic.pallas_trimul_3stage(
                    xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_,
                    pair_mask=mk, equation=_eq, residual_add=True, interpret=True,
                    bi_fwd=8, bi_bwd=8, full_param_xla_max_n=384,
                ).astype(jnp.float32) * cot.astype(jnp.float32)
            )

        def _loss_ref_eq(xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_, _eq=eq):
            return jnp.sum(
                _pallas_trimul_mosaic._ref_trimul(
                    xi, wpg_, bpg_, lis_, lio_, lcs_, lco_, wo_, bo_, wg_, bg_,
                    pair_mask=mk, drop_scale=None, equation=_eq, residual_add=True,
                    eps=1e-5, fast_var=False,
                ).astype(jnp.float32) * cot.astype(jnp.float32)
            )

        jp_eq = jax.make_jaxpr(jax.grad(_loss_xla_eq, argnums=tuple(range(11))))(
            x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg
        )
        jp_ref = jax.make_jaxpr(jax.grad(_loss_ref_eq, argnums=tuple(range(11))))(
            x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg
        )
        jp_eq_s = str(jp_eq)
        jp_ref_s = str(jp_ref)
        assert "pallas_call" not in jp_eq_s
        assert jp_eq_s.count("permutation=(2, 0, 1)") == jp_ref_s.count("permutation=(2, 0, 1)")
        assert jp_eq_s.count("permutation=(1, 2, 0)") == jp_ref_s.count("permutation=(1, 2, 0)")
        assert jp_eq_s.count("dot_general") == jp_ref_s.count("dot_general")

        g_routed_eq = jax.grad(_loss_xla_eq, argnums=tuple(range(11)))(
            x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg
        )
        g_ref_eq = jax.grad(_loss_ref_eq, argnums=tuple(range(11)))(
            x, w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg
        )
        for idx_i, (gx, gr) in enumerate(zip(g_routed_eq, g_ref_eq)):
            assert np.all(np.isfinite(np.asarray(gx, jnp.float32)))
            assert _cos_sim(gx, gr) > 0.99999, f"XLA-routed vs _ref_trimul mismatch eq={eq} arg={idx_i}: cos={_cos_sim(gx, gr)}"


def test_t2_c64_policy_explicit_env_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm resolve_tpu_runtime_policy honors AFM/TC2/BC2 C64 env flags with explicit env dicts."""
    from ariax_formers.tpu import _accel_tpu

    monkeypatch.setenv("AFM_TPU_TRIATTN_FUSED_V2_C64", "0")
    assert _accel_tpu.resolve_tpu_runtime_policy(env={"AFM_TPU_TRIATTN_FUSED_V2_C64": "1"}).tpu_triattn_fused_v2_c64 is True
    assert _accel_tpu.resolve_tpu_runtime_policy(
        env={"AFM_TPU_TRIATTN_FUSED_V2_C64": "1", "BC2_TPU_TRIATTN_FUSED_V2_C64": "0"}
    ).tpu_triattn_fused_v2_c64 is True
    assert _accel_tpu.resolve_tpu_runtime_policy(env={"BC2_TPU_TRIATTN_FUSED_V2_C64": "1"}).tpu_triattn_fused_v2_c64 is True
    monkeypatch.setenv("AFM_TPU_TRIATTN_FUSED_V2_C64", "1")
    assert _accel_tpu.resolve_tpu_runtime_policy(env={"AFM_TPU_TRIATTN_FUSED_V2_C64": "0"}).tpu_triattn_fused_v2_c64 is False
    assert _accel_tpu.resolve_tpu_runtime_policy(env={}).tpu_triattn_fused_v2_c64 is False


# ---------------------------------------------------------------------------
# 3. TpuAf2Backend.get_af3_ops() dispatch, counters, and fail-open gates
# ---------------------------------------------------------------------------


def _make_af3_pairformer_block(rng: np.random.Generator, c_z: int, h_tri: int, d_tri: int, h_trans: int) -> dict[str, dict[str, Any]]:
    hd = h_tri * d_tri
    def _w(out_d, in_d, scale=0.05):
        return jnp.asarray(rng.standard_normal((out_d, in_d)) * scale, jnp.bfloat16)
    def _ones(d):
        return jnp.ones((d,), jnp.float32)
    return {
        "tm_out": {
            "ln_in_scale": _ones(c_z), "ln_out_scale": _ones(c_z),
            "left_p_w": _w(c_z, c_z), "left_g_w": _w(c_z, c_z),
            "right_p_w": _w(c_z, c_z), "right_g_w": _w(c_z, c_z),
            "out_p_w": _w(c_z, c_z), "out_g_w": _w(c_z, c_z),
        },
        "tm_in": {
            "ln_in_scale": _ones(c_z), "ln_out_scale": _ones(c_z),
            "left_p_w": _w(c_z, c_z), "left_g_w": _w(c_z, c_z),
            "right_p_w": _w(c_z, c_z), "right_g_w": _w(c_z, c_z),
            "out_p_w": _w(c_z, c_z), "out_g_w": _w(c_z, c_z),
        },
        "ta_start": {
            "ln_scale": _ones(c_z), "q_w": _w(hd, c_z), "k_w": _w(hd, c_z),
            "v_w": _w(hd, c_z), "g_w": _w(hd, c_z), "b_w": _w(h_tri, c_z),
            "o_w": _w(c_z, hd),
        },
        "ta_end": {
            "ln_scale": _ones(c_z), "q_w": _w(hd, c_z), "k_w": _w(hd, c_z),
            "v_w": _w(hd, c_z), "g_w": _w(hd, c_z), "b_w": _w(h_tri, c_z),
            "o_w": _w(c_z, hd),
        },
        "pair_trans": {
            "ln_scale": _ones(c_z),
            "w_a": _w(h_trans, c_z), "w_b": _w(h_trans, c_z), "w_out": _w(c_z, h_trans),
        },
    }


def test_tpu_af3_ops_env_gate_and_lazy_import(monkeypatch: pytest.MonkeyPatch) -> None:
    b = tpu_backend.get_tpu_af2_backend()
    assert b.supports_af3_ops is True

    monkeypatch.delenv("AFM_TPU_AF3_OPS", raising=False)
    ops = b.get_af3_ops()
    assert set(ops) == {"PairformerStack", "PairformerIteration", "MsaModule", "DiffusionTransformer", "dispatch"}

    monkeypatch.setenv("AFM_TPU_AF3_OPS", "0")
    assert b.get_af3_ops() == {}
    monkeypatch.delenv("AFM_TPU_AF3_OPS", raising=False)

    # Zero eager JAX import inside subprocess.
    code = (
        "import sys, traceback\n"
        "bad = []\n"
        "class _W:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in ('jax', 'haiku'):\n"
        "            for fr in traceback.extract_stack():\n"
        "                if '/ariax_formers/tpu/' in fr.filename:\n"
        "                    bad.append((name, fr.filename, fr.lineno))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _W())\n"
        "from ariax_formers.tpu import get_tpu_af2_backend\n"
        "b = get_tpu_af2_backend()\n"
        "assert b.supports_af3_ops is True\n"
        "ops = b.get_af3_ops()\n"
        "assert 'PairformerStack' in ops and 'dispatch' in ops\n"
        "assert not bad, bad\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(os.path.join(os.path.dirname(os.path.dirname(__file__)), "python"))
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"


def test_tpu_af3_dispatch_counters_and_fail_open(monkeypatch: pytest.MonkeyPatch) -> None:
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.tpu import _accel_tpu, _pallas_tpu_ops

    b = tpu_backend.get_tpu_af2_backend()
    b.reset_af3_dispatch_stats()
    ops = b.get_af3_ops()

    rng = np.random.default_rng(2026)
    c_z, h_tri, d_tri, h_trans = 128, 4, 32, 512
    blk = _make_af3_pairformer_block(rng, c_z, h_tri, d_tri, h_trans)
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "C_z": c_z,
        "C_z_mid": c_z,
        "trans_factor": 4,
    }
    inst = SimpleNamespace(_afm_blocks=[blk], _afm_cfg=cfg)

    # Non-TPU host declines cleanly.
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: False)
    z256 = jnp.asarray(rng.standard_normal((256, 256, c_z)) * 0.1, jnp.bfloat16)
    assert ops["PairformerStack"]("PairformerStack", inst, None, z256) is None
    assert b.get_af3_dispatch_stats()["declined"] == 1

    # Enable fake TPU backend + lightweight kernel stubs verifying exact dispatch gates & counters.
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (128 * 1024 * 1024, 256, "v6e"))
    monkeypatch.setattr(_pallas_tpu, "can_use_triattn_fused_v2", lambda *a, **kw: True)
    monkeypatch.setattr(_pallas_trimul_mosaic, "can_use_pallas_trimul_mosaic", lambda *a, **kw: True)
    monkeypatch.setattr(
        _pallas_trimul_mosaic,
        "pallas_trimul_3stage",
        lambda z, *a, **kw: z,
    )
    monkeypatch.setattr(
        _pallas_tpu,
        "pallas_triattn_fused_v2",
        lambda x_ln, bias, pm, wq, wk, wv, wg, wo, bo, **kw: kw["x_res"] if kw.get("residual_add", True) and kw.get("x_res") is not None else x_ln,
    )
    monkeypatch.setattr(
        _pallas_transition_tpu,
        "pallas_pair_swiglu_bf16",
        lambda z, *a, **kw: z,
    )
    monkeypatch.setattr(
        _pallas_tpu_ops,
        "pallas_opm_epilogue_bf16",
        lambda left, right, wo, bo, inv_norm, **kw: kw["x_res"],
    )

    # is_training=True MUST decline cleanly.
    assert ops["PairformerStack"]("PairformerStack", inst, None, z256, is_training=True) is None
    # Unsupported class DiffusionTransformer MUST decline cleanly.
    assert ops["DiffusionTransformer"]("DiffusionTransformer", inst, None, z256) is None
    # Small shape L=32 MUST decline cleanly (below all gates).
    z32 = jnp.asarray(rng.standard_normal((32, 32, c_z)) * 0.1, jnp.bfloat16)
    assert ops["PairformerStack"]("PairformerStack", inst, None, z32) is None

    # L=256, C=128 hits TriMul (2), TriAttn (2), PairTransition SwiGLU (1).
    b.reset_af3_dispatch_stats()
    out_s, out_z = ops["PairformerStack"]("PairformerStack", inst, None, z256)
    assert out_s is None and out_z.shape == (256, 256, c_z)
    stats = b.get_af3_dispatch_stats()
    assert stats == {"triattn": 2, "trimul": 2, "pair_transition_swiglu": 1, "opm": 0, "declined": 0}

    # L=128, C=128 hits SwiGLU (1) only; TriAttn (<256) and TriMul (<256) fall back to XLA.
    b.reset_af3_dispatch_stats()
    z128 = jnp.asarray(rng.standard_normal((128, 128, c_z)) * 0.1, jnp.bfloat16)
    out_s128, out_z128 = ops["PairformerIteration"]("PairformerIteration", inst, None, z128)
    assert out_s128 is None and out_z128.shape == (128, 128, c_z)
    assert b.get_af3_dispatch_stats() == {
        "triattn": 0, "trimul": 0, "pair_transition_swiglu": 1, "opm": 0, "declined": 0
    }

    # MsaModule with S=8, L=256, C=128 hits OPM (1) + TriMul (2) + TriAttn (2) + SwiGLU (1).
    c_m, c_opm, h_m, d_m = 64, 32, 8, 8
    msa_blk = dict(blk)
    msa_blk["msa_opm"] = {
        "ln_scale": jnp.ones((c_m,), jnp.float32),
        "left_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16),
        "right_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16),
        "out_w": jnp.asarray(rng.standard_normal((c_z, c_opm * c_opm)) * 0.02, jnp.bfloat16),
    }
    msa_blk["msa_pwa"] = {
        "ln_m_scale": jnp.ones((c_m,), jnp.float32),
        "ln_z_scale": jnp.ones((c_z,), jnp.float32),
        "z_proj_w": jnp.asarray(rng.standard_normal((h_m, c_z)) * 0.05, jnp.bfloat16),
        "v_w": jnp.asarray(rng.standard_normal((h_m * d_m, c_m)) * 0.05, jnp.bfloat16),
        "g_w": jnp.asarray(rng.standard_normal((h_m * d_m, c_m)) * 0.05, jnp.bfloat16),
        "o_w": jnp.asarray(rng.standard_normal((c_m, h_m * d_m)) * 0.05, jnp.bfloat16),
        "o_b": jnp.zeros((c_m,), jnp.float32),
    }
    msa_blk["msa_trans"] = {
        "ln_scale": jnp.ones((c_m,), jnp.float32),
        "w_a": jnp.asarray(rng.standard_normal((256, c_m)) * 0.05, jnp.bfloat16),
        "w_b": jnp.asarray(rng.standard_normal((256, c_m)) * 0.05, jnp.bfloat16),
        "w_out": jnp.asarray(rng.standard_normal((c_m, 256)) * 0.05, jnp.bfloat16),
    }
    msa_cfg = dict(cfg, model_kind=pf_ops.AFM_PF_MODEL_MSA_PAIRFORMER, C_m=c_m, H_m=h_m, D_m=d_m)
    msa_inst = SimpleNamespace(_afm_blocks=[msa_blk], _afm_cfg=msa_cfg)

    b.reset_af3_dispatch_stats()
    m8 = jnp.asarray(rng.standard_normal((8, 256, c_m)) * 0.1, jnp.bfloat16)
    m_out, z_out = ops["MsaModule"]("MsaModule", msa_inst, m8, z256)
    assert m_out.shape == m8.shape and z_out.shape == z256.shape
    assert b.get_af3_dispatch_stats() == {
        "triattn": 2, "trimul": 2, "pair_transition_swiglu": 1, "opm": 1, "declined": 0
    }

    # MsaModule with S=32, L=32 declines completely (zero ops eligible).
    b.reset_af3_dispatch_stats()
    m32 = jnp.asarray(rng.standard_normal((32, 32, c_m)) * 0.1, jnp.bfloat16)
    assert ops["MsaModule"]("MsaModule", msa_inst, m32, z32) is None
    assert b.get_af3_dispatch_stats()["declined"] == 1


def test_af3_dispatch_helpers_numerical_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact numerical parity (weight transpose, norm offset, bias order) of AF3 dispatch helpers vs pairformer_ops refs."""
    from ariax_formers.jax import pairformer_ops as pf_ops
    from ariax_formers.tpu import _pallas_tpu_ops

    rng = np.random.default_rng(77)
    l_dim, c_z, h_tri, d_tri, h_trans = 16, 128, 4, 32, 512
    blk = _make_af3_pairformer_block(rng, c_z, h_tri, d_tri, h_trans)
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    eff_2d = jnp.ones((l_dim, l_dim), jnp.uint8)
    # Use a real mask with a few masked residues to verify mask parity too.
    eff_2d = eff_2d.at[-2:, :].set(0).at[:, -2:].set(0)

    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIMUL_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIATTN_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_PAIR_SWIGLU_MIN_N", 16)
    monkeypatch.setattr(_pallas_tpu, "can_use_triattn_fused_v2", lambda *a, **kw: True)
    monkeypatch.setattr(_pallas_trimul_mosaic, "can_use_pallas_trimul_mosaic", lambda *a, **kw: True)

    # 1. TriMul outgoing + incoming (with swap_ab=False and swap_ab=True)
    for swap_ab in (False, True):
        op_flags = pf_ops.AFM_PF_OP_TRANS_SWIGLU | (pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB if swap_ab else 0)
        cfg = {
            "model_kind": pf_ops.AFM_PF_MODEL_AF3,
            "op_flags": op_flags,
            "norm_kind": pf_ops.AFM_PF_NORM_LN,
            "norm_has_offset": False,
            "ln_eps_f32": 1e-5,
            "attn_mask_bias": -1e9,
            "H_tri": h_tri,
            "D_tri": d_tri,
            "C_z": c_z,
            "C_z_mid": c_z,
            "trans_factor": 4,
        }
        for outgoing, key in ((True, "tm_out"), (False, "tm_in")):
            y_ref = (z.astype(jnp.float32) + pf_ops._trimul_jax(jax, jnp, z, eff_2d, blk[key], cfg, outgoing=outgoing)).astype(jnp.bfloat16)
            orig_tm = _pallas_trimul_mosaic.pallas_trimul_3stage
            monkeypatch.setattr(
                _pallas_trimul_mosaic,
                "pallas_trimul_3stage",
                lambda *a, _orig=orig_tm, **kw: _orig(*a, bi_fwd=8, bi_bwd=8, interpret=True, **kw),
            )
            y_tpu, hit = tpu_backend._af3_dispatch_trimul_block(
                jnp, jax, pf_ops, _pallas_trimul_mosaic, z, eff_2d, blk[key], cfg,
                outgoing=outgoing, c_z=c_z, l_dim=l_dim, is_v6e=True,
            )
            assert hit is True
            assert _cos_sim(y_tpu, y_ref) > 0.9999, f"TriMul mismatch outgoing={outgoing} swap_ab={swap_ab}"
            monkeypatch.setattr(_pallas_trimul_mosaic, "pallas_trimul_3stage", orig_tm)

    # 2. TriAttn starting + ending (with no_tr=False and no_tr=True)
    # Partially masked (every row still has valid keys) dispatches to Pallas;
    # fully-masked dead rows fall back to _triattn_jax to preserve additive softmax semantics.
    eff_2d_partial = jnp.ones((l_dim, l_dim), jnp.uint8).at[:, -2:].set(0)
    for no_tr in (False, True):
        op_flags = pf_ops.AFM_PF_OP_TRANS_SWIGLU | (pf_ops.AFM_PF_OP_TRIATTN_END_BIAS_NO_TRANSPOSE if no_tr else 0)
        cfg = {
            "model_kind": pf_ops.AFM_PF_MODEL_AF3,
            "op_flags": op_flags,
            "norm_kind": pf_ops.AFM_PF_NORM_LN,
            "norm_has_offset": False,
            "ln_eps_f32": 1e-5,
            "attn_mask_bias": -1e9,
            "H_tri": h_tri,
            "D_tri": d_tri,
            "C_z": c_z,
            "C_z_mid": c_z,
            "trans_factor": 4,
        }
        for ending, key in ((False, "ta_start"), (True, "ta_end")):
            pm_partial = jnp.swapaxes(eff_2d_partial, 0, 1) if ending else eff_2d_partial
            y_ref = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, pm_partial, blk[key], cfg, ending=ending)).astype(jnp.bfloat16)
            # Eigen CPU DotThunk rejects BF16xBF16->F32 outside pallas_call; run the bias einsum in FP32 on CPU only.
            orig_einsum = jnp.einsum
            monkeypatch.setattr(
                jnp,
                "einsum",
                lambda eq_s, *ops, _orig=orig_einsum, **kw: _orig(
                    eq_s, *(o.astype(jnp.float32) if getattr(o, "dtype", None) == jnp.bfloat16 else o for o in ops), **kw
                ),
            )
            y_tpu, hit = tpu_backend._af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, pm_partial, blk[key], cfg,
                ending=ending, c_z=c_z, l_dim=l_dim,
            )
            monkeypatch.setattr(jnp, "einsum", orig_einsum)
            assert hit is True
            assert _cos_sim(y_tpu, y_ref) > 0.9999, f"TriAttn valid mismatch ending={ending} no_tr={no_tr}"

            # With fully-masked dead rows, dispatch MUST route to _triattn_jax (hit is False) and match all rows.
            y_dead_ref = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, eff_2d, blk[key], cfg, ending=ending)).astype(jnp.bfloat16)
            y_dead_tpu, hit_dead = tpu_backend._af3_dispatch_triattn_block(
                jnp, jax, pf_ops, _pallas_tpu, z, eff_2d, blk[key], cfg,
                ending=ending, c_z=c_z, l_dim=l_dim,
            )
            assert hit_dead is False
            np.testing.assert_allclose(
                np.asarray(y_dead_tpu, jnp.float32),
                np.asarray(y_dead_ref, jnp.float32),
                atol=0.0,
            )

    # 3. PairTransition SwiGLU (bias-free AF3)
    cfg_sw = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
    }
    y_sw_ref = (z.astype(jnp.float32) + pf_ops._transition_jax(jax, jnp, z, blk["pair_trans"], cfg_sw)).astype(jnp.bfloat16)
    y_sw_tpu, hit_sw = tpu_backend._af3_dispatch_pair_transition(
        jnp, jax, pf_ops, _pallas_transition_tpu, z, blk["pair_trans"], cfg_sw, l_dim=l_dim,
    )
    assert hit_sw is True
    assert _cos_sim(y_sw_tpu, y_sw_ref) > 0.9999

    # 4. OPM (S=4, bias_after_mean=True, both bias-free AF3 and biased out_b)
    c_m, c_opm = 64, 32
    m = jnp.asarray(rng.standard_normal((4, l_dim, c_m)) * 0.2, jnp.bfloat16)
    mm = jnp.ones((4, l_dim), jnp.uint8).at[3, -1].set(0)
    for has_out_b in (False, True):
        opm_w = {
            "ln_scale": jnp.ones((c_m,), jnp.float32),
            "left_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16),
            "right_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16),
            "out_w": jnp.asarray(rng.standard_normal((c_z, c_opm * c_opm)) * 0.02, jnp.bfloat16),
        }
        if has_out_b:
            opm_w["out_b"] = jnp.asarray(rng.standard_normal((c_z,)) * 0.05, jnp.float32)
        opm_cfg = {
            "op_flags": pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN | (pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS if has_out_b else 0),
            "norm_kind": pf_ops.AFM_PF_NORM_LN,
            "norm_has_offset": False,
            "ln_eps_f32": 1e-5,
            "opm_eps": 1e-3,
        }
        y_opm_ref = (z.astype(jnp.float32) + pf_ops._opm_jax(jnp, m, mm, None, opm_w, opm_cfg)).astype(jnp.bfloat16)
        y_opm_tpu, hit_opm = tpu_backend._af3_dispatch_opm(
            jnp, pf_ops, _pallas_tpu_ops, m, z, mm, None, None, opm_w, opm_cfg, n_msa=4
        )
        assert hit_opm is True
        assert _cos_sim(y_opm_tpu, y_opm_ref) > 0.9999, f"OPM mismatch has_out_b={has_out_b}"


def test_af3_triattn_regression13_fully_masked_and_custom_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Finding #13: fully-masked key rows & custom attn_mask_bias must match _triattn_jax (never hard-zeroed)."""
    from ariax_formers.jax import pairformer_ops as pf_ops

    l_dim, c_z, h_tri, d_tri = 16, 128, 4, 32
    hd = h_tri * d_tri
    # Exact trigger: Q=K=bias=0, V=const (via layer-normalized input with constant output),
    # gate=0 (sigmoid=0.5), o_w=identity-like so dead row yields 0.5 * V != 0.
    z = jnp.zeros((l_dim, l_dim, c_z), dtype=jnp.bfloat16)
    z = z.at[:, :, 0].set(1.0).at[:, :, 1].set(-1.0)
    w_ta = {
        "ln_scale": jnp.ones((c_z,), jnp.float32),
        "q_w": jnp.zeros((hd, c_z), jnp.bfloat16),
        "k_w": jnp.zeros((hd, c_z), jnp.bfloat16),
        "v_w": jnp.ones((hd, c_z), jnp.bfloat16) * 0.0,
        "g_w": jnp.zeros((hd, c_z), jnp.bfloat16),
        "b_w": jnp.zeros((h_tri, c_z), jnp.bfloat16),
        "o_w": jnp.eye(c_z, hd, dtype=jnp.bfloat16),
    }
    # Make v_w select the normalized non-zero channel 0 across all heads so V is a positive constant.
    w_ta["v_w"] = w_ta["v_w"].at[:, 0].set(1.0)

    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIATTN_MIN_N", 16)
    monkeypatch.setattr(_pallas_tpu, "can_use_triattn_fused_v2", lambda *a, **kw: True)
    fused_calls = 0

    def _stub_fused(*a: Any, **kw: Any) -> Any:
        nonlocal fused_calls
        fused_calls += 1
        return kw["x_res"]

    monkeypatch.setattr(_pallas_tpu, "pallas_triattn_fused_v2", _stub_fused)

    cfg_default = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "C_z": c_z,
        "C_z_mid": c_z,
    }

    # 1) Fully-masked key row (row 0 all zeros): reference yields 0.5 * V (non-zero delta), fused would yield 0.
    dead_mask = jnp.ones((l_dim, l_dim), jnp.uint8).at[0, :].set(0)
    y_ref = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, dead_mask, w_ta, cfg_default, ending=False)).astype(jnp.bfloat16)
    y_out, hit = tpu_backend._af3_dispatch_triattn_block(
        jnp, jax, pf_ops, _pallas_tpu, z, dead_mask, w_ta, cfg_default,
        ending=False, c_z=c_z, l_dim=l_dim,
    )
    assert hit is False and fused_calls == 0
    assert float(jnp.max(jnp.abs(y_ref[0].astype(jnp.float32) - z[0].astype(jnp.float32)))) > 0.1
    np.testing.assert_allclose(np.asarray(y_out, jnp.float32), np.asarray(y_ref, jnp.float32), atol=0.0)

    # 2) Custom finite attn_mask_bias=-1.0 with partially masked row -> routes to reference!
    partial_mask = jnp.ones((l_dim, l_dim), jnp.uint8).at[:, -4:].set(0)
    cfg_custom = dict(cfg_default, attn_mask_bias=-1.0)
    y_custom_ref = (z.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, z, partial_mask, w_ta, cfg_custom, ending=False)).astype(jnp.bfloat16)
    y_custom_out, hit_custom = tpu_backend._af3_dispatch_triattn_block(
        jnp, jax, pf_ops, _pallas_tpu, z, partial_mask, w_ta, cfg_custom,
        ending=False, c_z=c_z, l_dim=l_dim,
    )
    assert hit_custom is False and fused_calls == 0
    np.testing.assert_allclose(np.asarray(y_custom_out, jnp.float32), np.asarray(y_custom_ref, jnp.float32), atol=0.0)

    # 3) Traced mask inside jax.jit without mask_all_valid -> no TracerBoolConversionError, routes to reference!
    @jax.jit
    def _jit_masked(zi: Any, mi: Any) -> Any:
        out, h = tpu_backend._af3_dispatch_triattn_block(
            jnp, jax, pf_ops, _pallas_tpu, zi, mi, w_ta, cfg_default,
            ending=False, c_z=c_z, l_dim=l_dim,
        )
        assert h is False
        return out

    y_jit = _jit_masked(z, dead_mask)
    assert fused_calls == 0
    np.testing.assert_allclose(np.asarray(y_jit, jnp.float32), np.asarray(y_ref, jnp.float32), atol=0.0)

    # 4) eff_2d=None (or mask_all_valid=True) inside jax.jit -> dispatches to fused Pallas!
    @jax.jit
    def _jit_unmasked(zi: Any) -> Any:
        out, h = tpu_backend._af3_dispatch_triattn_block(
            jnp, jax, pf_ops, _pallas_tpu, zi, None, w_ta, cfg_default,
            ending=False, c_z=c_z, l_dim=l_dim, mask_all_valid=True,
        )
        assert h is True
        return out

    _ = _jit_unmasked(z)
    assert fused_calls == 1
