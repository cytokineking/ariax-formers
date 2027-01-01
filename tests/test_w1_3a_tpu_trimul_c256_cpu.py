# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Offline CPU/JAX interpret-mode verification for TPU C_z=256 Pallas Mosaic TriMul."""
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from ariax_formers.jax import pairformer_ops as pf_ops
from ariax_formers.tpu import (
    _pallas_transition_tpu,
    _pallas_trimul_mosaic as tm,
    backend as tpu_backend,
)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    return float(np.linalg.norm(af - bf) / max(float(np.linalg.norm(bf)), 1e-12))


def _make_trimul_inputs(
    seed: int,
    n: int,
    c: int,
    dtype: jnp.dtype,
    *,
    with_bias: bool,
    padded: bool,
):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.35, dtype)
    w_pg4 = jnp.asarray(rng.standard_normal((c, 4 * c)) * 0.06, dtype)
    if with_bias:
        b_pg4 = jnp.asarray(rng.standard_normal((4 * c,)) * 0.12, jnp.float32)
        bo = jnp.asarray(rng.standard_normal((c,)) * 0.08, jnp.float32)
        bg = jnp.asarray(rng.standard_normal((c,)) * 0.12 + 0.4, jnp.float32)
    else:
        b_pg4 = jnp.zeros((4 * c,), jnp.float32)
        bo = jnp.zeros((c,), jnp.float32)
        bg = jnp.zeros((c,), jnp.float32)
    lis = jnp.asarray(1.0 + 0.1 * rng.standard_normal((c,)), jnp.float32)
    lio = jnp.asarray(0.08 * rng.standard_normal((c,)), jnp.float32)
    lcs = jnp.asarray(1.0 + 0.1 * rng.standard_normal((c,)), jnp.float32)
    lco = jnp.asarray(-0.07 * rng.standard_normal((c,)), jnp.float32)
    wo = jnp.asarray(rng.standard_normal((c, c)) * 0.06, dtype)
    wg = jnp.asarray(rng.standard_normal((c, c)) * 0.06, dtype)
    if padded:
        n_valid = n - 4
        mask_np = np.zeros((n, n), dtype=np.float32)
        mask_np[:n_valid, :n_valid] = 1.0
        pair_mask = jnp.asarray(mask_np, dtype)
        cot_np = rng.standard_normal((n, n, c)) * 0.3
        cot_np[n_valid:, :, :] = 0.0
        cot_np[:, n_valid:, :] = 0.0
        cot = jnp.asarray(cot_np, dtype)
    else:
        pair_mask = None
        cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.3, dtype)
    params = (w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg)
    return x, params, pair_mask, cot


def _make_swiglu_inputs(seed: int, n: int, c: int, h: int):
    rng = np.random.default_rng(seed)
    x = jnp.asarray(rng.standard_normal((n, n, c)) * 0.35, jnp.bfloat16)
    ln_s = jnp.asarray(1.0 + 0.1 * rng.standard_normal((c,)), jnp.float32)
    ln_o = jnp.asarray(0.05 * rng.standard_normal((c,)), jnp.float32)
    w_a = jnp.asarray(rng.standard_normal((c, h)) * 0.04, jnp.bfloat16)
    w_b = jnp.asarray(rng.standard_normal((c, h)) * 0.04, jnp.bfloat16)
    w_out = jnp.asarray(rng.standard_normal((h, c)) * 0.04, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.25, jnp.bfloat16)
    return x, (ln_s, ln_o, w_a, w_b, w_out), cot


def test_c256_vmem_guards_and_helper_shapes() -> None:
    assert tm.TRIMUL_MOSAIC_CHANNELS == 128
    assert tm.TRIMUL_MOSAIC_ALLOWED_CHANNELS == frozenset({64, 128, 256})
    assert tm._c_pad_mxu(256) == 256

    w_pg4 = jnp.zeros((256, 1024), jnp.bfloat16)
    w_a, w_b = tm._split_w_pg4(w_pg4, jnp.bfloat16)
    assert w_a.shape == (256, 512)
    assert w_b.shape == (256, 512)
    z256 = jnp.zeros((256,), jnp.float32)
    vec = tm._pack_vec(z256, z256, z256, z256, z256, z256)
    assert vec.shape == (8, 256) and vec.dtype == jnp.float32

    v6e_vmem = 128 * 1024 * 1024
    v5p_vmem = 64 * 1024 * 1024

    for n_ok in (256, 512, 768):
        x = jnp.zeros((n_ok, n_ok, 256), jnp.bfloat16)
        assert tm.can_use_pallas_trimul_mosaic(
            x, variant="3stage", vmem_bytes=v6e_vmem, num_cores=1, interpret=True
        ) is True
        assert tm.can_use_pallas_trimul_mosaic(
            x, variant="monolithic", vmem_bytes=v6e_vmem, num_cores=1, interpret=True
        ) is False

    x_1024 = jnp.zeros((1024, 1024, 256), jnp.bfloat16)
    assert tm.can_use_pallas_trimul_mosaic(
        x_1024, variant="3stage", vmem_bytes=v6e_vmem, num_cores=1, interpret=True
    ) is False

    for n_ok in (256, 384):
        x = jnp.zeros((n_ok, n_ok, 256), jnp.bfloat16)
        assert tm.can_use_pallas_trimul_mosaic(
            x, variant="3stage", vmem_bytes=v5p_vmem, num_cores=2, interpret=True
        ) is True
        assert tm.can_use_pallas_trimul_mosaic(
            x, variant="monolithic", vmem_bytes=v5p_vmem, num_cores=2, interpret=True
        ) is False

    x_512 = jnp.zeros((512, 512, 256), jnp.bfloat16)
    assert tm.can_use_pallas_trimul_mosaic(
        x_512, variant="3stage", vmem_bytes=v5p_vmem, num_cores=2, interpret=True
    ) is False

    # Stage 2 Mosaic remains strictly gated to C == 128.
    for n_s2 in (512, 640, 768):
        assert tm.pallas_trimul_s2_is_eligible(
            n_s2, 256, "ikc,jkc->ijc", chip_version="v6e", vmem_bytes=v6e_vmem
        ) == (False, False)


@pytest.mark.parametrize("equation", ["ikc,jkc->ijc", "kic,kjc->ijc", "kjc,kic->ijc"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_c256_trimul_3stage_fwd_bwd_parity(
    equation: str,
    dtype: jnp.dtype,
    with_bias: bool,
    padded: bool,
) -> None:
    n, c = 16, 256
    x, params, pair_mask, cot = _make_trimul_inputs(
        seed=17 + len(equation) + int(with_bias) * 3 + int(padded) * 7,
        n=n,
        c=c,
        dtype=dtype,
        with_bias=with_bias,
        padded=padded,
    )

    def _loss_pl(xx):
        y = tm.pallas_trimul_3stage(
            xx, *params,
            pair_mask=pair_mask,
            equation=equation,
            residual_add=True,
            interpret=True,
        )
        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

    def _loss_rf(xx):
        y = tm._ref_trimul(
            xx, *params,
            pair_mask=pair_mask,
            drop_scale=None,
            equation=equation,
            residual_add=True,
            eps=1e-5,
            fast_var=False,
        )
        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

    tpu_backend.reset_trimul_mosaic_stats()
    (_, y_pl), dz_pl = jax.jit(jax.value_and_grad(_loss_pl, argnums=0, has_aux=True))(x)
    stats = tpu_backend.get_trimul_mosaic_stats()
    (_, y_rf), dz_rf = jax.jit(jax.value_and_grad(_loss_rf, argnums=0, has_aux=True))(x)

    assert stats["stage13_mosaic_calls"] >= 1
    assert stats["stage13_mosaic_c256_calls"] >= 1
    assert stats["stage2_xla_calls"] >= 1
    assert stats["stage2_mosaic_calls"] == 0
    assert stats["bwd_act_mosaic_calls"] >= 1
    assert stats["bwd_xla_route_calls"] == 0

    y_pl_np = np.asarray(y_pl, dtype=np.float32)
    y_rf_np = np.asarray(y_rf, dtype=np.float32)
    dz_pl_np = np.asarray(dz_pl, dtype=np.float32)
    dz_rf_np = np.asarray(dz_rf, dtype=np.float32)

    assert np.all(np.isfinite(y_pl_np))
    assert np.all(np.isfinite(dz_pl_np))
    assert _cos_sim(y_pl_np, y_rf_np) >= 0.9999
    assert _cos_sim(dz_pl_np, dz_rf_np) >= 0.9995

    if dtype == jnp.bfloat16:
        assert _rel_l2(y_pl_np, y_rf_np) <= 1e-2
        assert _rel_l2(dz_pl_np, dz_rf_np) <= 2.5e-2
        assert float(np.max(np.abs(y_pl_np - y_rf_np))) <= 5e-2
        assert float(np.max(np.abs(dz_pl_np - dz_rf_np))) <= 5e-2
    else:
        assert _rel_l2(y_pl_np, y_rf_np) <= 1e-5
        assert _rel_l2(dz_pl_np, dz_rf_np) <= 1e-5
        assert float(np.max(np.abs(y_pl_np - y_rf_np))) <= 1e-4
        assert float(np.max(np.abs(dz_pl_np - dz_rf_np))) <= 1e-4

    if padded:
        n_valid = n - 4
        assert float(np.max(np.abs(dz_pl_np[n_valid:, :, :]))) == 0.0
        assert float(np.max(np.abs(dz_pl_np[:, n_valid:, :]))) == 0.0


def test_c256_trimul_3stage_n32_multitile_bf16() -> None:
    n, c = 32, 256
    x, params, pair_mask, cot = _make_trimul_inputs(
        seed=99, n=n, c=c, dtype=jnp.bfloat16, with_bias=True, padded=True
    )

    def _loss_pl(xx):
        y = tm.pallas_trimul_3stage(
            xx, *params,
            pair_mask=pair_mask,
            equation="ikc,jkc->ijc",
            residual_add=True,
            interpret=True,
        )
        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

    def _loss_rf(xx):
        y = tm._ref_trimul(
            xx, *params,
            pair_mask=pair_mask,
            drop_scale=None,
            equation="ikc,jkc->ijc",
            residual_add=True,
            eps=1e-5,
            fast_var=False,
        )
        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

    tm.reset_trimul_mosaic_stats()
    (_, y_pl), dz_pl = jax.jit(jax.value_and_grad(_loss_pl, argnums=0, has_aux=True))(x)
    stats = tm.get_trimul_mosaic_stats()
    (_, y_rf), dz_rf = jax.jit(jax.value_and_grad(_loss_rf, argnums=0, has_aux=True))(x)

    assert stats["stage13_mosaic_c256_calls"] >= 1
    assert stats["bwd_act_mosaic_calls"] >= 1
    assert stats["stage2_xla_calls"] >= 1
    assert stats["bwd_xla_route_calls"] == 0
    assert _cos_sim(np.asarray(y_pl, np.float32), np.asarray(y_rf, np.float32)) >= 0.9999
    assert _cos_sim(np.asarray(dz_pl, np.float32), np.asarray(dz_rf, np.float32)) >= 0.9995
    dz_pl_np = np.asarray(dz_pl, np.float32)
    assert float(np.max(np.abs(dz_pl_np[n - 4 :, :, :]))) == 0.0
    assert float(np.max(np.abs(dz_pl_np[:, n - 4 :, :]))) == 0.0


def test_c256_h1024_pair_swiglu_and_2block_esmfold2_trunk_parity() -> None:
    n, c, h = 16, 256, 1024
    x, (ln_s, ln_o, w_a, w_b, w_out), cot = _make_swiglu_inputs(seed=201, n=n, c=c, h=h)

    def _sw_pl(xx):
        y = _pallas_transition_tpu.pallas_pair_swiglu_bf16(
            xx, ln_s, w_a, w_b, w_out,
            ln_offset=ln_o, residual_add=True, interpret=True,
        )
        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

    def _sw_rf(xx):
        y = _pallas_transition_tpu.reference_pair_swiglu(
            xx, ln_s, w_a, w_b, w_out,
            ln_offset=ln_o, residual_add=True,
        )
        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32)), y

    (_, y_sw_pl), dx_sw_pl = jax.jit(jax.value_and_grad(_sw_pl, argnums=0, has_aux=True))(x)
    (_, y_sw_rf), dx_sw_rf = jax.jit(jax.value_and_grad(_sw_rf, argnums=0, has_aux=True))(x)

    assert np.all(np.isfinite(np.asarray(y_sw_pl, np.float32)))
    assert np.all(np.isfinite(np.asarray(dx_sw_pl, np.float32)))
    assert _cos_sim(np.asarray(y_sw_pl, np.float32), np.asarray(y_sw_rf, np.float32)) >= 0.9999
    assert _cos_sim(np.asarray(dx_sw_pl, np.float32), np.asarray(dx_sw_rf, np.float32)) >= 0.9995
    assert _rel_l2(np.asarray(y_sw_pl, np.float32), np.asarray(y_sw_rf, np.float32)) <= 1e-2
    assert _rel_l2(np.asarray(dx_sw_pl, np.float32), np.asarray(dx_sw_rf, np.float32)) <= 2e-2

    # Mini 2-block ESMFold2-style (tm_out -> tm_in -> pair_swiglu) trunk stack at C=256, H=1024.
    blocks = []
    for bi in range(2):
        _, tm_out_p, _, _ = _make_trimul_inputs(300 + bi * 10, n, c, jnp.bfloat16, with_bias=False, padded=False)
        _, tm_in_p, _, _ = _make_trimul_inputs(305 + bi * 10, n, c, jnp.bfloat16, with_bias=False, padded=False)
        _, sw_p, _ = _make_swiglu_inputs(309 + bi * 10, n, c, h)
        blocks.append((tm_out_p, tm_in_p, sw_p))

    mask_np = np.zeros((n, n), dtype=np.float32)
    mask_np[: n - 4, : n - 4] = 1.0
    pair_mask = jnp.asarray(mask_np, jnp.bfloat16)
    cot_np = np.asarray(cot, dtype=np.float32)
    cot_np[n - 4 :, :, :] = 0.0
    cot_np[:, n - 4 :, :] = 0.0
    cot_masked = jnp.asarray(cot_np, jnp.bfloat16)

    def _trunk_pl(xx):
        z = xx
        for tm_out_p, tm_in_p, (s_lns, s_lno, s_wa, s_wb, s_wo) in blocks:
            z = tm.pallas_trimul_3stage(
                z, *tm_out_p, pair_mask=pair_mask, equation="ikc,jkc->ijc",
                residual_add=True, interpret=True,
            )
            z = tm.pallas_trimul_3stage(
                z, *tm_in_p, pair_mask=pair_mask, equation="kic,kjc->ijc",
                residual_add=True, interpret=True,
            )
            z = _pallas_transition_tpu.pallas_pair_swiglu_bf16(
                z, s_lns, s_wa, s_wb, s_wo,
                ln_offset=s_lno, residual_add=True, interpret=True,
            )
        return jnp.sum(z.astype(jnp.float32) * cot_masked.astype(jnp.float32)), z

    def _trunk_rf(xx):
        z = xx
        for tm_out_p, tm_in_p, (s_lns, s_lno, s_wa, s_wb, s_wo) in blocks:
            z = tm._ref_trimul(
                z, *tm_out_p, pair_mask=pair_mask, drop_scale=None,
                equation="ikc,jkc->ijc", residual_add=True, eps=1e-5, fast_var=False,
            )
            z = tm._ref_trimul(
                z, *tm_in_p, pair_mask=pair_mask, drop_scale=None,
                equation="kic,kjc->ijc", residual_add=True, eps=1e-5, fast_var=False,
            )
            z = _pallas_transition_tpu.reference_pair_swiglu(
                z, s_lns, s_wa, s_wb, s_wo,
                ln_offset=s_lno, residual_add=True,
            )
        return jnp.sum(z.astype(jnp.float32) * cot_masked.astype(jnp.float32)), z

    tm.reset_trimul_mosaic_stats()
    (_, z_pl), dz_pl = jax.jit(jax.value_and_grad(_trunk_pl, argnums=0, has_aux=True))(x)
    stats = tm.get_trimul_mosaic_stats()
    (_, z_rf), dz_rf = jax.jit(jax.value_and_grad(_trunk_rf, argnums=0, has_aux=True))(x)

    assert stats["stage13_mosaic_calls"] == 4
    assert stats["stage13_mosaic_c256_calls"] == 4
    assert stats["stage2_xla_calls"] == 4
    assert stats["stage2_mosaic_calls"] == 0
    assert stats["bwd_act_mosaic_calls"] == 4
    assert stats["bwd_xla_route_calls"] == 0

    assert np.all(np.isfinite(np.asarray(z_pl, np.float32)))
    assert np.all(np.isfinite(np.asarray(dz_pl, np.float32)))
    assert _cos_sim(np.asarray(z_pl, np.float32), np.asarray(z_rf, np.float32)) >= 0.9999
    assert _cos_sim(np.asarray(dz_pl, np.float32), np.asarray(dz_rf, np.float32)) >= 0.9995
    dz_pl_np = np.asarray(dz_pl, np.float32)
    assert float(np.max(np.abs(dz_pl_np[n - 4 :, :, :]))) == 0.0
    assert float(np.max(np.abs(dz_pl_np[:, n - 4 :, :]))) == 0.0


def test_backend_af3_dispatch_trimul_block_c256_and_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n, c = 16, 256
    x, (w_pg4, b_pg4, lis, lio, lcs, lco, wo, bo, wg, bg), pair_mask, _ = _make_trimul_inputs(
        seed=404, n=n, c=c, dtype=jnp.bfloat16, with_bias=True, padded=True
    )
    w = {
        "ln_in_scale": lis,
        "ln_in_offset": lio,
        "left_p_w": w_pg4[:, :c].T,
        "right_p_w": w_pg4[:, c : 2 * c].T,
        "left_g_w": w_pg4[:, 2 * c : 3 * c].T,
        "right_g_w": w_pg4[:, 3 * c :].T,
        "left_p_b": b_pg4[:c],
        "right_p_b": b_pg4[c : 2 * c],
        "left_g_b": b_pg4[2 * c : 3 * c],
        "right_g_b": b_pg4[3 * c :],
        "ln_out_scale": lcs,
        "ln_out_offset": lco,
        "out_p_w": wo.T,
        "out_p_b": bo,
        "out_g_w": wg.T,
        "out_g_b": bg,
    }
    cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRIMUL_HAS_BIAS | pf_ops.AFM_PF_OP_SKIP_TRIATTN | pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "ln_eps_f32": 1e-5,
        "norm_has_offset": True,
        "C_z_mid": c,
    }

    orig_can_use = tm.can_use_pallas_trimul_mosaic
    orig_3stage = tm.pallas_trimul_3stage
    monkeypatch.setattr(
        tm,
        "can_use_pallas_trimul_mosaic",
        lambda *a, **kw: orig_can_use(*a, interpret=True, **kw),
    )
    monkeypatch.setattr(
        tm,
        "pallas_trimul_3stage",
        lambda *a, **kw: orig_3stage(*a, interpret=True, **kw),
    )

    tpu_backend.reset_trimul_mosaic_stats()
    out, hit = tpu_backend._af3_dispatch_trimul_block(
        jnp, jax, pf_ops, tm, x, pair_mask, w, cfg,
        outgoing=True, c_z=c, l_dim=n, is_v6e=False,
    )
    assert hit is True
    assert out.shape == (n, n, c) and out.dtype == jnp.bfloat16
    stats = tpu_backend.get_trimul_mosaic_stats()
    assert stats["stage13_mosaic_c256_calls"] == 1
    assert stats["stage2_xla_calls"] == 1

    # Verify _record_af3_scan_stats counts C_z=256 TriMul blocks without declining.
    tpu_backend.reset_af3_dispatch_stats()
    tpu_backend._record_af3_scan_stats(
        jax, jnp, pf_ops, None, tm,
        n_blk=2, z_in=x, eff_2d=pair_mask, eff_cfg=cfg,
        l_dim=n, c_z=c,
        will_opm=False, will_tm=True, will_ta=False, will_sw=True,
        mask_all_valid=False,
    )
    af3_stats = tpu_backend.get_af3_dispatch_stats()
    assert af3_stats["trimul"] == 4
    assert af3_stats["pair_transition_swiglu"] == 2
    assert af3_stats["declined"] == 0
