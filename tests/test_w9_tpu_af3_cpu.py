# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""CPU & Pallas interpret verification for W9-F TPU AF3 zero-transpose triattn_end & 48-block scan."""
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

from ariax_formers.jax import pairformer_ops as pf_ops
from ariax_formers.tpu import (
    _accel_tpu,
    _af3_pallas,
    _pallas_tpu,
    _pallas_transition_tpu,
    _pallas_trimul_mosaic,
    _tpu_remat,
    _tpu_tuning,
    backend as tpu_backend,
)


def _cos_sim(a: Any, b: Any) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    if denom == 0.0:
        return 1.0 if np.allclose(af, bf) else 0.0
    return float(np.dot(af, bf) / denom)


def _make_triattn_end_weights(
    rng: np.random.Generator,
    c_z: int = 128,
    h_tri: int = 4,
    d_tri: int = 32,
    *,
    with_ln_offset: bool = False,
    with_biases: bool = False,
) -> dict[str, Any]:
    scale_c = 1.0 / np.sqrt(c_z)
    scale_hd = 1.0 / np.sqrt(h_tri * d_tri)
    return {
        "ln_scale": jnp.asarray(rng.standard_normal((c_z,)) * 0.15 + 1.0, jnp.float32),
        "ln_offset": (
            jnp.asarray(rng.standard_normal((c_z,)) * 0.05, jnp.float32)
            if with_ln_offset
            else None
        ),
        "w_bias": jnp.asarray(rng.standard_normal((c_z, h_tri)) * scale_c, jnp.bfloat16),
        "w_q": jnp.asarray(rng.standard_normal((c_z, h_tri, d_tri)) * scale_c, jnp.bfloat16),
        "w_k": jnp.asarray(rng.standard_normal((c_z, h_tri, d_tri)) * scale_c, jnp.bfloat16),
        "w_v": jnp.asarray(rng.standard_normal((c_z, h_tri, d_tri)) * scale_c, jnp.bfloat16),
        "w_g": jnp.asarray(rng.standard_normal((c_z, h_tri, d_tri)) * scale_c, jnp.bfloat16),
        "b_g": (
            jnp.asarray(rng.standard_normal((h_tri, d_tri)) * 0.05, jnp.float32)
            if with_biases
            else None
        ),
        "w_o": jnp.asarray(rng.standard_normal((h_tri, d_tri, c_z)) * scale_hd, jnp.bfloat16),
        "b_o": (
            jnp.asarray(rng.standard_normal((c_z,)) * 0.05, jnp.float32)
            if with_biases
            else None
        ),
    }


def _make_af3_block(
    rng: np.random.Generator,
    c_z: int = 128,
    h_tri: int = 4,
    d_tri: int = 32,
    h_trans: int = 256,
    *,
    c_s: int | None = None,
    h_s: int = 4,
    d_s: int = 16,
    h_s_trans: int = 128,
) -> dict[str, Any]:
    def _w(o: int, i: int) -> Any:
        return jnp.asarray(rng.standard_normal((o, i)) * (0.4 / np.sqrt(i)), jnp.bfloat16)

    def _ones(d: int) -> Any:
        return jnp.asarray(np.ones((d,), dtype=np.float32) + rng.standard_normal((d,)) * 0.05, jnp.float32)

    hd = h_tri * d_tri
    blk: dict[str, Any] = {
        "tm_out": {
            "ln_in_scale": _ones(c_z),
            "ln_out_scale": _ones(c_z),
            "left_p_w": _w(c_z, c_z),
            "left_g_w": _w(c_z, c_z),
            "right_p_w": _w(c_z, c_z),
            "right_g_w": _w(c_z, c_z),
            "out_p_w": _w(c_z, c_z),
            "out_g_w": _w(c_z, c_z),
        },
        "tm_in": {
            "ln_in_scale": _ones(c_z),
            "ln_out_scale": _ones(c_z),
            "left_p_w": _w(c_z, c_z),
            "left_g_w": _w(c_z, c_z),
            "right_p_w": _w(c_z, c_z),
            "right_g_w": _w(c_z, c_z),
            "out_p_w": _w(c_z, c_z),
            "out_g_w": _w(c_z, c_z),
        },
        "ta_start": {
            "ln_scale": _ones(c_z),
            "q_w": _w(hd, c_z),
            "k_w": _w(hd, c_z),
            "v_w": _w(hd, c_z),
            "g_w": _w(hd, c_z),
            "b_w": _w(h_tri, c_z),
            "o_w": _w(c_z, hd),
        },
        "ta_end": {
            "ln_scale": _ones(c_z),
            "q_w": _w(hd, c_z),
            "k_w": _w(hd, c_z),
            "v_w": _w(hd, c_z),
            "g_w": _w(hd, c_z),
            "b_w": _w(h_tri, c_z),
            "o_w": _w(c_z, hd),
        },
        "pair_trans": {
            "ln_scale": _ones(c_z),
            "w_a": _w(h_trans, c_z),
            "w_b": _w(h_trans, c_z),
            "w_out": _w(c_z, h_trans),
        },
    }
    if c_s is not None:
        hds = h_s * d_s
        blk["single_apb"] = {
            "ln_s_scale": _ones(c_s),
            "ln_z_scale": _ones(c_z),
            "z_proj_w": _w(h_s, c_z),
            "q_w": _w(hds, c_s),
            "k_w": _w(hds, c_s),
            "v_w": _w(hds, c_s),
            "g_w": _w(hds, c_s),
            "o_w": _w(c_s, hds),
        }
        blk["single_trans"] = {
            "ln_scale": _ones(c_s),
            "w_a": _w(h_s_trans, c_s),
            "w_b": _w(h_s_trans, c_s),
            "w_out": _w(c_s, h_s_trans),
        }
    return blk


# ---------------------------------------------------------------------------
# 1. Lazy import hygiene, backend API keys, and env toggles
# ---------------------------------------------------------------------------


def test_zero_eager_jax_import_and_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    code = (
        "import sys, traceback\n"
        "bad = []\n"
        "class _W:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name.split('.')[0] in ('jax', 'haiku'):\n"
        "            for fr in traceback.extract_stack():\n"
        "                if '/ariax_formers/' in fr.filename:\n"
        "                    bad.append((name, fr.filename, fr.lineno))\n"
        "        return None\n"
        "sys.meta_path.insert(0, _W())\n"
        "import ariax_formers\n"
        "from ariax_formers.tpu import get_tpu_af2_backend, _af3_pallas\n"
        "b = get_tpu_af2_backend()\n"
        "ops = b.get_af3_ops()\n"
        "sub = b.get_af3_sublayer_ops()\n"
        "assert _af3_pallas.af3_zero_transpose_end_enabled() is True\n"
        "assert set(ops) == {'PairformerStack', 'PairformerIteration', 'MsaModule', 'DiffusionTransformer', 'dispatch'}\n"
        "assert set(sub) == {\n"
        "    'triattn_start', 'triattn_end', 'trimul_out', 'trimul_in',\n"
        "    'pair_transition', 'single_transition', 'msa_opm', 'pairformer_scan',\n"
        "    'msa_module_scan', 'diffusion_transformer_scan'\n"
        "}\n"
        "assert all(callable(v) for v in sub.values())\n"
        "assert not bad, bad\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(os.path.dirname(os.path.dirname(__file__)), "python")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"

    b = tpu_backend.get_tpu_af2_backend()
    monkeypatch.delenv("AFM_TPU_AF3_OPS", raising=False)
    monkeypatch.delenv("AFM_TPU_AF3_ZERO_TRANSPOSE_END", raising=False)
    assert _af3_pallas.af3_zero_transpose_end_enabled() is True
    assert b.describe_hardware()["capabilities"]["af3_zero_transpose_triattn_end"] is True
    assert b.describe_hardware()["capabilities"]["af3_pairformer_scan"] is True

    monkeypatch.setenv("AFM_TPU_AF3_ZERO_TRANSPOSE_END", "0")
    assert _af3_pallas.af3_zero_transpose_end_enabled() is False
    assert b.describe_hardware()["capabilities"]["af3_zero_transpose_triattn_end"] is False

    monkeypatch.setenv("AFM_TPU_AF3_OPS", "0")
    assert b.get_af3_ops() == {}
    assert b.get_af3_sublayer_ops() == {}


# ---------------------------------------------------------------------------
# 2. VMEM-tiled transpose and fused transpose+add kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bi,bj", [(16, 16), (16, 8), (8, 16)])
def test_pallas_transpose_and_transpose_add_parity(bi: int, bj: int) -> None:
    rng = np.random.default_rng(11 + bi + 3 * bj)
    n, c = 32, 128
    dt = jnp.asarray(rng.standard_normal((n, n, c)) * 0.4, jnp.bfloat16)
    z = jnp.asarray(rng.standard_normal((n, n, c)) * 0.4, jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal((n, n, c)) * 0.3, jnp.bfloat16)

    y_tr = _af3_pallas.pallas_transpose_bf16(dt, bi=bi, bj=bj, interpret=True)
    y_tr_ref = jnp.swapaxes(dt, 0, 1)
    np.testing.assert_allclose(np.asarray(y_tr, jnp.float32), np.asarray(y_tr_ref, jnp.float32), atol=0.0)

    y_add = _af3_pallas.pallas_transpose_add_bf16(dt, z, bi=bi, bj=bj, interpret=True)
    y_add_ref = (jnp.swapaxes(dt, 0, 1).astype(jnp.float32) + z.astype(jnp.float32)).astype(jnp.bfloat16)
    np.testing.assert_allclose(np.asarray(y_add, jnp.float32), np.asarray(y_add_ref, jnp.float32), atol=0.0)

    # Grad wrt both inputs matches reference exactly & emits zero-copy dz.
    def _loss_pl(d_i: Any, z_i: Any) -> Any:
        return jnp.sum(_af3_pallas.pallas_transpose_add_bf16(d_i, z_i, bi=bi, bj=bj, interpret=True).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_rf(d_i: Any, z_i: Any) -> Any:
        y = (jnp.swapaxes(d_i, 0, 1).astype(jnp.float32) + z_i.astype(jnp.float32)).astype(jnp.bfloat16)
        return jnp.sum(y.astype(jnp.float32) * cot.astype(jnp.float32))

    jp = str(jax.make_jaxpr(jax.grad(_loss_pl, argnums=(0, 1)))(dt, z))
    assert "afm_tpu_af3_tr_add" in jp
    assert "afm_tpu_af3_tr_n" in jp
    g_pl = jax.grad(_loss_pl, argnums=(0, 1))(dt, z)
    g_rf = jax.grad(_loss_rf, argnums=(0, 1))(dt, z)
    for gp, gr in zip(g_pl, g_rf):
        assert _cos_sim(gp, gr) > 0.9999

    # SymbolicZero cotangent skips backward transpose kernel.
    def _unused(d_i: Any, z_i: Any) -> Any:
        _ = _af3_pallas.pallas_transpose_add_bf16(d_i, z_i, bi=bi, bj=bj, interpret=True)
        return jnp.sum(z_i.astype(jnp.float32) * 0.0)

    jp_zero = str(jax.make_jaxpr(jax.grad(_unused, argnums=(0, 1)))(dt, z))
    assert "afm_tpu_af3_tr_n" not in jp_zero


# ---------------------------------------------------------------------------
# 3. Zero-transpose pallas_af3_triattn_end_bf16 parity & custom_vjp routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("l_dim", [32, 64, 128])
@pytest.mark.parametrize("end_bias_no_transpose", [False, True])
def test_pallas_af3_triattn_end_lengths_and_bias_orientations(
    l_dim: int,
    end_bias_no_transpose: bool,
) -> None:
    rng = np.random.default_rng(100 + l_dim + int(end_bias_no_transpose))
    c_z, h_tri, d_tri = 128, 4, 32
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.25, jnp.bfloat16)
    pm = jnp.ones((l_dim, l_dim), jnp.uint8).at[-2:, :].set(0)
    w = _make_triattn_end_weights(rng, c_z, h_tri, d_tri, with_ln_offset=False, with_biases=False)
    cot = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)

    def _pl(zi: Any) -> Any:
        return _af3_pallas.pallas_af3_triattn_end_bf16(
            zi, pm, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
            ln_offset=w["ln_offset"], b_g=w["b_g"], b_o=w["b_o"],
            end_bias_no_transpose=end_bias_no_transpose,
            residual_add=True, use_zero_transpose=True, interpret=True,
        )

    def _rf(zi: Any) -> Any:
        return _af3_pallas.reference_af3_triattn_end_bf16(
            zi, pm, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
            ln_offset=w["ln_offset"], b_g=w["b_g"], b_o=w["b_o"],
            end_bias_no_transpose=end_bias_no_transpose,
            residual_add=True,
        )

    y_pl = _pl(z)
    y_rf = _rf(z)
    assert y_pl.dtype == jnp.bfloat16
    assert np.all(np.isfinite(np.asarray(y_pl, jnp.float32)))
    assert _cos_sim(y_pl, y_rf) > 0.9999

    # arg0 design gradient stays on zero-transpose Pallas interpret kernels & DCEs param grads.
    def _loss_pl(zi: Any) -> Any:
        return jnp.sum(_pl(zi).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_rf(zi: Any) -> Any:
        return jnp.sum(_rf(zi).astype(jnp.float32) * cot.astype(jnp.float32))

    jp_x = str(jax.make_jaxpr(jax.grad(_loss_pl, argnums=0))(z))
    assert "tc2_tpu_ln_proj_bias_tr_fwd" in jp_x
    assert "tc2_tpu_ln_proj_bias_tr_bwd_dx" in jp_x
    assert "afm_tpu_af3_tr_add" in jp_x
    assert "afm_tpu_af3_tr_n" in jp_x

    dz_pl = jax.jit(jax.grad(_loss_pl, argnums=0))(z)
    dz_rf = jax.jit(jax.grad(_loss_rf, argnums=0))(z)
    assert np.all(np.isfinite(np.asarray(dz_pl, jnp.float32)))
    assert _cos_sim(dz_pl, dz_rf) > 0.9999


@pytest.mark.parametrize("with_ln_offset", [False, True])
@pytest.mark.parametrize("with_biases", [False, True])
@pytest.mark.parametrize("residual_add", [True, False])
@pytest.mark.parametrize("full_param_min_n", [0, 768])
def test_pallas_af3_triattn_end_full_param_grads_and_routing(
    with_ln_offset: bool,
    with_biases: bool,
    residual_add: bool,
    full_param_min_n: int,
) -> None:
    rng = np.random.default_rng(
        200 + int(with_ln_offset) + 2 * int(with_biases) + 4 * int(residual_add) + 8 * (full_param_min_n > 0)
    )
    l_dim, c_z, h_tri, d_tri = 32, 128, 4, 32
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.25, jnp.bfloat16)
    pm = jnp.ones((l_dim, l_dim), jnp.bool_).at[-1:, :].set(False)
    w = _make_triattn_end_weights(rng, c_z, h_tri, d_tri, with_ln_offset=with_ln_offset, with_biases=with_biases)
    cot = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)

    def _pl(zi: Any, lns: Any, wb: Any, wq: Any, wk: Any, wv: Any, wg: Any, wo: Any, lno: Any, bg: Any, bo: Any) -> Any:
        return _af3_pallas.pallas_af3_triattn_end_bf16(
            zi, pm, lns, wb, wq, wk, wv, wg, wo,
            ln_offset=lno, b_g=bg, b_o=bo,
            residual_add=residual_add,
            use_zero_transpose=True,
            full_param_min_n=full_param_min_n,
            interpret=True,
        )

    def _rf(zi: Any, lns: Any, wb: Any, wq: Any, wk: Any, wv: Any, wg: Any, wo: Any, lno: Any, bg: Any, bo: Any) -> Any:
        return _af3_pallas.reference_af3_triattn_end_bf16(
            zi, pm, lns, wb, wq, wk, wv, wg, wo,
            ln_offset=lno, b_g=bg, b_o=bo,
            residual_add=residual_add,
        )

    args = (
        z, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
        w["ln_offset"], w["b_g"], w["b_o"],
    )
    idxs = [0, 1, 2, 3, 4, 5, 6, 7]
    if with_ln_offset:
        idxs.append(8)
    if with_biases:
        idxs.extend([9, 10])

    def _loss_pl(*a: Any) -> Any:
        return jnp.sum(_pl(*a).astype(jnp.float32) * cot.astype(jnp.float32))

    def _loss_rf(*a: Any) -> Any:
        return jnp.sum(_rf(*a).astype(jnp.float32) * cot.astype(jnp.float32))

    jp_all = str(jax.make_jaxpr(jax.grad(_loss_pl, argnums=tuple(idxs)))(*args))
    if full_param_min_n > l_dim:
        # Single-pass XLA route below crossover: ZERO pallas_call in jaxpr!
        assert "pallas_call" not in jp_all
    else:
        assert "tc2_tpu_ln_proj_bias_tr_fwd" in jp_all

    g_pl = jax.grad(_loss_pl, argnums=tuple(idxs))(*args)
    g_rf = jax.grad(_loss_rf, argnums=tuple(idxs))(*args)
    for slot, gp, gr in zip(idxs, g_pl, g_rf):
        assert np.all(np.isfinite(np.asarray(gp, jnp.float32))), f"non-finite grad slot {slot}"
        assert _cos_sim(gp, gr) > 0.999, f"grad mismatch slot {slot}: cos={_cos_sim(gp, gr)}"


def test_af3_triattn_end_full_param_min_n_default_and_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """W9.5: v6e+ defaults full_param_min_n to 768 (L<=640 argnums=all -> chunked XLA VJP), preserving arg0 Pallas and overrides."""
    monkeypatch.delenv("AFM_TPU_TRIATTN_FULL_PARAM_MIN_N", raising=False)
    monkeypatch.delenv("TC2_TPU_TRIATTN_FULL_PARAM_MIN_N", raising=False)
    monkeypatch.delenv("BC2_TPU_TRIATTN_FULL_PARAM_MIN_N", raising=False)

    assert _af3_pallas.resolve_af3_triattn_end_full_param_min_n(chip_version="v6e", mxu_column_size=256) == 768
    assert _af3_pallas.resolve_af3_triattn_end_full_param_min_n(chip_version="v5e", mxu_column_size=128) == 0
    assert _af3_pallas.resolve_af3_triattn_end_full_param_min_n(
        chip_version="v6e", mxu_column_size=256, env={"AFM_TPU_TRIATTN_FULL_PARAM_MIN_N": "384"}
    ) == 384
    assert _af3_pallas.resolve_af3_triattn_end_full_param_min_n(
        chip_version="v6e", mxu_column_size=256, env={"AFM_TPU_TRIATTN_FULL_PARAM_MIN_N": "0"}
    ) == 0
    # Unchanged TC2-synced _tpu_tuning helper stays at 384.
    assert _tpu_tuning.recommended_triattn_full_param_min_n(chip_version="v6e", mxu_column_size=256) == 384

    # Verify pallas_af3_triattn_end_bf16 with full_param_min_n=None uses the 768 v6e default:
    # argnums=0 stays on Pallas; argnums=all routes to XLA when unset, or Pallas when env=0.
    rng = np.random.default_rng(305)
    l_dim, c_z, h_tri, d_tri = 32, 128, 4, 32
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.25, jnp.bfloat16)
    w = _make_triattn_end_weights(rng, c_z, h_tri, d_tri)
    cot = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    monkeypatch.setattr(_af3_pallas, "_hw_info", lambda: (128.0, 256, "v6e", False))

    def _loss(zi: Any, lns: Any, wb: Any, wq: Any, wk: Any, wv: Any, wg: Any, wo: Any) -> Any:
        return jnp.sum(
            _af3_pallas.pallas_af3_triattn_end_bf16(
                zi, None, lns, wb, wq, wk, wv, wg, wo,
                use_zero_transpose=True, full_param_min_n=None, interpret=True,
            ).astype(jnp.float32)
            * cot.astype(jnp.float32)
        )

    args = (z, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"])
    jp_arg0 = str(jax.make_jaxpr(jax.grad(_loss, argnums=0))(*args))
    assert "tc2_tpu_ln_proj_bias_tr_fwd" in jp_arg0
    jp_all = str(jax.make_jaxpr(jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7)))(*args))
    assert "pallas_call" not in jp_all

    monkeypatch.setenv("AFM_TPU_TRIATTN_FULL_PARAM_MIN_N", "0")
    jp_all_ov = str(jax.make_jaxpr(jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7)))(*args))
    assert "tc2_tpu_ln_proj_bias_tr_fwd" in jp_all_ov


def test_pallas_af3_triattn_end_legacy_toggle_symbolic_zero_and_remat(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(303)
    l_dim, c_z, h_tri, d_tri = 32, 128, 4, 32
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.25, jnp.bfloat16)
    w = _make_triattn_end_weights(rng, c_z, h_tri, d_tri)
    cot = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)

    # Zero-transpose vs legacy swapaxes parity (Eigen CPU DotThunk needs F32 einsum only in legacy path).
    orig_einsum = jnp.einsum
    monkeypatch.setattr(
        jnp,
        "einsum",
        lambda eq_s, *ops, _orig=orig_einsum, **kw: _orig(
            eq_s, *(o.astype(jnp.float32) if getattr(o, "dtype", None) == jnp.bfloat16 else o for o in ops), **kw
        ),
    )
    monkeypatch.setenv("AFM_TPU_AF3_ZERO_TRANSPOSE_END", "0")
    y_legacy = _af3_pallas.pallas_af3_triattn_end_bf16(
        z, None, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
    )
    monkeypatch.setenv("AFM_TPU_AF3_ZERO_TRANSPOSE_END", "1")
    y_zt = _af3_pallas.pallas_af3_triattn_end_bf16(
        z, None, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
        interpret=True,
    )
    monkeypatch.setattr(jnp, "einsum", orig_einsum)
    assert _cos_sim(y_zt, y_legacy) > 0.9999

    # SymbolicZero cotangent skips backward kernels completely.
    def _unused(zi: Any) -> Any:
        _ = _af3_pallas.pallas_af3_triattn_end_bf16(
            zi, None, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
            interpret=True,
        )
        return jnp.sum(zi.astype(jnp.float32) * 0.0)

    jp_zero = str(jax.make_jaxpr(jax.grad(_unused, argnums=0))(z))
    assert "tc2_tpu_ln_proj_bias_tr_bwd_dx" not in jp_zero
    assert np.all(np.asarray(jax.grad(_unused, argnums=0)(z), jnp.float32) == 0.0)

    # Selective remat (save_tri_stat_msa) preserves tpu_triattn_out and produces exact arg0 grad.
    def _ckpt_block(zi: Any) -> Any:
        return _af3_pallas.pallas_af3_triattn_end_bf16(
            zi, None, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
            interpret=True,
        )

    fn_remat = jax.checkpoint(_ckpt_block, policy=_tpu_remat.tpu_policy_save_tri_stat_msa)
    loss_remat = lambda zi: jnp.sum(fn_remat(zi).astype(jnp.float32) * cot.astype(jnp.float32))
    loss_ref = lambda zi: jnp.sum(
        _af3_pallas.reference_af3_triattn_end_bf16(
            zi, None, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
        ).astype(jnp.float32)
        * cot.astype(jnp.float32)
    )
    jp_remat = str(jax.make_jaxpr(jax.grad(loss_remat))(z))
    assert "tpu_triattn_out" in jp_remat
    assert _cos_sim(jax.grad(loss_remat)(z), jax.grad(loss_ref)(z)) > 0.9999


# ---------------------------------------------------------------------------
# 4. single_transition & msa_opm helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("s_shape", [(32, 384), (2, 16, 384)])
def test_af3_single_transition_parity(s_shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(404 + len(s_shape))
    c_s, h_s = 384, 1536
    s = jnp.asarray(rng.standard_normal(s_shape) * 0.25, jnp.bfloat16)
    ln_s = jnp.asarray(rng.standard_normal((c_s,)) * 0.1 + 1.0, jnp.float32)
    w_a = jnp.asarray(rng.standard_normal((h_s, c_s)) * (0.5 / np.sqrt(c_s)), jnp.bfloat16)
    w_b = jnp.asarray(rng.standard_normal((h_s, c_s)) * (0.5 / np.sqrt(c_s)), jnp.bfloat16)
    w_out = jnp.asarray(rng.standard_normal((c_s, h_s)) * (0.5 / np.sqrt(h_s)), jnp.bfloat16)
    cot = jnp.asarray(rng.standard_normal(s_shape) * 0.2, jnp.bfloat16)

    cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
    }
    w_dict = {"ln_scale": ln_s, "w_a": w_a, "w_b": w_b, "w_out": w_out}

    y_ref = (s.astype(jnp.float32) + pf_ops._transition_jax(jax, jnp, s, w_dict, cfg)).astype(jnp.bfloat16)
    y_tpu = _af3_pallas.af3_single_transition_bf16(s, ln_s, w_a.T, w_b.T, w_out.T, residual_add=True)
    assert y_tpu.dtype == jnp.bfloat16
    assert _cos_sim(y_tpu, y_ref) > 0.9999

    gs_tpu = jax.grad(
        lambda si, lni, wa, wb, wo: jnp.sum(
            _af3_pallas.af3_single_transition_bf16(si, lni, wa, wb, wo).astype(jnp.float32) * cot.astype(jnp.float32)
        ),
        argnums=(0, 1, 2, 3, 4),
    )(s, ln_s, w_a.T, w_b.T, w_out.T)
    gs_ref = jax.grad(
        lambda si, lni, wa, wb, wo: jnp.sum(
            (si.astype(jnp.float32) + pf_ops._transition_jax(jax, jnp, si, {"ln_scale": lni, "w_a": wa.T, "w_b": wb.T, "w_out": wo.T}, cfg)).astype(jnp.bfloat16).astype(jnp.float32)
            * cot.astype(jnp.float32)
        ),
        argnums=(0, 1, 2, 3, 4),
    )(s, ln_s, w_a.T, w_b.T, w_out.T)
    for gp, gr in zip(gs_tpu, gs_ref):
        assert _cos_sim(gp, gr) > 0.999


@pytest.mark.parametrize("bias_after_mean", [True, False])
def test_af3_msa_opm_parity(bias_after_mean: bool) -> None:
    rng = np.random.default_rng(505 + int(bias_after_mean))
    n_msa, l_dim, c_m, c_opm, c_z = 4, 16, 64, 32, 128
    m = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.bfloat16)
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    mm = jnp.ones((n_msa, l_dim), jnp.uint8).at[3, -1].set(0)
    sw = jnp.asarray(rng.uniform(0.5, 1.5, (n_msa,)), jnp.float32)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-1].set(0)
    ln_s = jnp.ones((c_m,), jnp.float32)
    left_w = jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16)
    right_w = jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16)
    out_w = jnp.asarray(rng.standard_normal((c_z, c_opm * c_opm)) * 0.02, jnp.bfloat16)
    out_b = jnp.asarray(rng.standard_normal((c_z,)) * 0.05, jnp.float32)

    cfg = {
        "op_flags": (pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN if bias_after_mean else 0) | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "opm_eps": 1e-3,
    }
    w_dict = {"ln_scale": ln_s, "left_w": left_w, "right_w": right_w, "out_w": out_w, "out_b": out_b}
    z_valid = (sm[:, None] > 0) & (sm[None, :] > 0)
    z_clean = jnp.where(z_valid[:, :, None], z, jnp.zeros((), dtype=z.dtype))
    y_ref = (z_clean.astype(jnp.float32) + pf_ops._opm_jax(jnp, m, mm, sw, w_dict, cfg, seq_mask=sm)).astype(jnp.bfloat16)
    y_tpu = _af3_pallas.af3_msa_opm_bf16(
        m, z, ln_s, left_w.T, right_w.T, out_w.T,
        out_b=out_b, msa_mask=mm, seq_weights=sw, seq_mask=sm,
        bias_after_mean=bias_after_mean, interpret=True,
    )
    assert _cos_sim(y_tpu[:-1, :-1], y_ref[:-1, :-1]) > 0.9999
    assert _cos_sim(y_tpu, y_ref) > 0.9999


# ---------------------------------------------------------------------------
# 5. SKU-aware remat policy & 4-block / 48-block lax.scan AF3 Pairformer
# ---------------------------------------------------------------------------


def test_af3_48block_remat_policy_and_hbm_budget() -> None:
    # v6e-1 (31.24 GiB usable): 48-block L=384..640 must fit comfortably inside 32 GiB!
    for l_dim in (384, 512, 640):
        pol = _af3_pallas.resolve_af3_pairformer_remat_policy(l_dim, num_blocks=48, chip_version="v6e")
        assert pol == "save_tri_stat_msa"
        est_gib = _af3_pallas.estimate_af3_pairformer_scan_hbm_gib(48, l_dim, policy=pol, has_single=True)
        assert est_gib < 20.0, f"v6e 48-block L={l_dim} est={est_gib:.2f} GiB too high"

    assert _af3_pallas.resolve_af3_pairformer_remat_policy(768, num_blocks=48, chip_version="v6e") == "save_tri_stride2_msa"
    assert _af3_pallas.resolve_af3_pairformer_remat_policy(960, num_blocks=48, chip_version="v6e") == "block"
    assert _af3_pallas.resolve_af3_pairformer_remat_policy(384, num_blocks=48, chip_version="v5e") == "save_tri_stat_msa"
    assert _af3_pallas.resolve_af3_pairformer_remat_policy(512, num_blocks=48, chip_version="v5e") == "block"
    assert _af3_pallas.resolve_af3_pairformer_remat_policy(512, num_blocks=48, chip_version="v5p") == "save_tri_s123_msa"
    assert _af3_pallas.resolve_af3_pairformer_remat_policy(640, num_blocks=48, chip_version="v5p") == "save_tri_s3_z_msa"
    assert _af3_pallas.resolve_af3_pairformer_remat_policy(512, num_blocks=48, chip_version="v6e", is_inference=True) == "none"


@pytest.mark.parametrize("policy", ["save_tri_stat_msa", "save_tri_stride2_msa", "block"])
def test_af3_pairformer_scan_4block_pallas_vs_ref_fwd_and_arg0_grad(
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
) -> None:
    rng = np.random.default_rng(606)
    l_dim, c_z, h_tri, d_tri, h_trans = 16, 128, 4, 32, 256
    c_s, h_s, d_s, h_s_trans = 64, 4, 16, 128
    n_blk = 4
    blocks = [
        _make_af3_block(rng, c_z, h_tri, d_tri, h_trans, c_s=c_s, h_s=h_s, d_s=d_s, h_s_trans=h_s_trans)
        for _ in range(n_blk)
    ]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    s = jnp.asarray(rng.standard_normal((l_dim, c_s)) * 0.2, jnp.bfloat16)
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cot_s = jnp.asarray(rng.standard_normal((l_dim, c_s)) * 0.2, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_SINGLE_APB | pf_ops.AFM_PF_OP_MASK_ALL_VALID,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "C_z": c_z,
        "C_z_mid": c_z,
        "H_s": h_s,
        "D_s": d_s,
        "C_s": c_s,
        "trans_factor": 2,
    }

    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIMUL_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIATTN_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_PAIR_SWIGLU_MIN_N", 16)
    monkeypatch.setattr(_pallas_tpu, "can_use_triattn_fused_v2", lambda *a, **kw: True)
    monkeypatch.setattr(_pallas_trimul_mosaic, "can_use_pallas_trimul_mosaic", lambda *a, **kw: True)
    orig_tm = _pallas_trimul_mosaic.pallas_trimul_3stage
    monkeypatch.setattr(
        _pallas_trimul_mosaic,
        "pallas_trimul_3stage",
        lambda *a, _orig=orig_tm, **kw: _orig(*a, bi_fwd=8, bi_bwd=8, interpret=True, **kw),
    )

    def _run_pl(si: Any, zi: Any) -> tuple[Any, Any]:
        return _af3_pallas.af3_pairformer_scan_tpu(
            si, zi, stacked, cfg,
            remat_policy=policy, chip_version="v6e",
            use_zero_transpose_end=True, use_pallas=True, interpret=True,
        )

    def _run_rf(si: Any, zi: Any) -> tuple[Any, Any]:
        return _af3_pallas.af3_pairformer_scan_tpu(
            si, zi, stacked, cfg,
            remat_policy="none", use_pallas=False,
        )

    s_pl, z_pl = _run_pl(s, z)
    s_rf, z_rf = _run_rf(s, z)
    assert s_pl is not None and s_rf is not None
    assert _cos_sim(s_pl, s_rf) > 0.9995
    assert _cos_sim(z_pl, z_rf) > 0.9995

    def _loss_pl(si: Any, zi: Any) -> Any:
        so, zo = _run_pl(si, zi)
        return jnp.sum(so.astype(jnp.float32) * cot_s.astype(jnp.float32)) + jnp.sum(zo.astype(jnp.float32) * cot_z.astype(jnp.float32))

    def _loss_rf(si: Any, zi: Any) -> Any:
        so, zo = _run_rf(si, zi)
        return jnp.sum(so.astype(jnp.float32) * cot_s.astype(jnp.float32)) + jnp.sum(zo.astype(jnp.float32) * cot_z.astype(jnp.float32))

    gs_pl, gz_pl = jax.grad(_loss_pl, argnums=(0, 1))(s, z)
    gs_rf, gz_rf = jax.grad(_loss_rf, argnums=(0, 1))(s, z)
    assert np.all(np.isfinite(np.asarray(gs_pl, jnp.float32)))
    assert np.all(np.isfinite(np.asarray(gz_pl, jnp.float32)))
    assert _cos_sim(gs_pl, gs_rf) > 0.999
    assert _cos_sim(gz_pl, gz_rf) > 0.995


def test_af3_pairformer_scan_48block_fwd_and_arg0_grad_vs_unrolled_ref() -> None:
    """Full 48-block lax.scan + auto remat matches reference unrolled stack (fwd + arg0 z grad)."""
    rng = np.random.default_rng(707)
    l_dim, c_z, h_tri, d_tri, h_trans = 8, 32, 4, 8, 64
    n_blk = 48
    blocks = [_make_af3_block(rng, c_z, h_tri, d_tri, h_trans) for _ in range(n_blk)]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.1, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_MASK_ALL_VALID,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "C_z": c_z,
        "C_z_mid": c_z,
        "trans_factor": 2,
    }
    pm = jnp.ones((l_dim, l_dim), jnp.uint8)

    def _scan_fn(zi: Any) -> Any:
        _, zo = _af3_pallas.af3_pairformer_scan_tpu(
            None, zi, stacked, cfg,
            remat_policy="auto", chip_version="v6e", use_pallas=False,
        )
        return zo

    def _ref_loop_fn(zi: Any) -> Any:
        cur = zi
        for bw in blocks:
            cur = (cur.astype(jnp.float32) + pf_ops._trimul_jax(jax, jnp, cur, pm, bw["tm_out"], cfg, outgoing=True)).astype(cur.dtype)
            cur = (cur.astype(jnp.float32) + pf_ops._trimul_jax(jax, jnp, cur, pm, bw["tm_in"], cfg, outgoing=False)).astype(cur.dtype)
            cur = (cur.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, cur, pm, bw["ta_start"], cfg, ending=False)).astype(cur.dtype)
            cur = (cur.astype(jnp.float32) + pf_ops._triattn_jax(jax, jnp, cur, pm, bw["ta_end"], cfg, ending=True)).astype(cur.dtype)
            cur = (cur.astype(jnp.float32) + pf_ops._transition_jax(jax, jnp, cur, bw["pair_trans"], cfg)).astype(cur.dtype)
        return cur

    # Confirm jax.jit compiles a compact lax.scan rather than 48x unrolled ops.
    jp_scan = str(jax.make_jaxpr(_scan_fn)(z))
    assert "scan[" in jp_scan

    z_scan = jax.jit(_scan_fn)(z)
    z_ref = jax.jit(_ref_loop_fn)(z)
    assert np.all(np.isfinite(np.asarray(z_scan, jnp.float32)))
    assert _cos_sim(z_scan, z_ref) > 0.99999

    gz_scan = jax.jit(jax.grad(lambda zi: jnp.sum(_scan_fn(zi).astype(jnp.float32) * cot_z.astype(jnp.float32))))(z)
    gz_ref = jax.jit(jax.grad(lambda zi: jnp.sum(_ref_loop_fn(zi).astype(jnp.float32) * cot_z.astype(jnp.float32))))(z)
    assert np.all(np.isfinite(np.asarray(gz_scan, jnp.float32)))
    assert _cos_sim(gz_scan, gz_ref) > 0.995
    # Verify exact mathematical parity without 240x BF16 truncation drift.
    z_f32 = z.astype(jnp.float32)
    gz_scan_f32 = jax.jit(jax.grad(lambda zi: jnp.sum(_scan_fn(zi).astype(jnp.float32) * cot_z.astype(jnp.float32))))(z_f32)
    gz_ref_f32 = jax.jit(jax.grad(lambda zi: jnp.sum(_ref_loop_fn(zi).astype(jnp.float32) * cot_z.astype(jnp.float32))))(z_f32)
    assert _cos_sim(gz_scan_f32, gz_ref_f32) > 0.999999

    # FP32 exactness check (zero BF16 carry rounding noise across 48 blocks).
    z_f32 = z.astype(jnp.float32)
    z_scan_f32 = jax.jit(_scan_fn)(z_f32)
    z_ref_f32 = jax.jit(_ref_loop_fn)(z_f32)
    assert _cos_sim(z_scan_f32, z_ref_f32) > 0.999999
    gz_scan_f32 = jax.jit(jax.grad(lambda zi: jnp.sum(_scan_fn(zi) * cot_z.astype(jnp.float32))))(z_f32)
    gz_ref_f32 = jax.jit(jax.grad(lambda zi: jnp.sum(_ref_loop_fn(zi) * cot_z.astype(jnp.float32))))(z_f32)
    assert _cos_sim(gz_scan_f32, gz_ref_f32) > 0.999999


def test_tpu_af3_dispatch_uses_scan_for_multi_block_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(808)
    c_z, h_tri, d_tri, h_trans = 128, 4, 32, 256
    blocks = [_make_af3_block(rng, c_z, h_tri, d_tri, h_trans) for _ in range(3)]
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_MASK_ALL_VALID,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "C_z": c_z,
        "C_z_mid": c_z,
        "trans_factor": 2,
    }
    inst = SimpleNamespace(_afm_blocks=blocks, _afm_cfg=cfg)
    z256 = jnp.asarray(rng.standard_normal((256, 256, c_z)) * 0.1, jnp.bfloat16)

    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (128 * 1024 * 1024, 256, "v6e"))
    scan_calls = 0

    def _stub_scan(s_in: Any, z_in: Any, stacked: Any, c: Any, **kw: Any) -> tuple[Any, Any]:
        nonlocal scan_calls
        scan_calls += 1
        assert int(jax.tree_util.tree_leaves(stacked)[0].shape[0]) == 3
        return s_in, z_in

    monkeypatch.setattr(_af3_pallas, "af3_pairformer_scan_tpu", _stub_scan)
    b = tpu_backend.get_tpu_af2_backend()
    b.reset_af3_dispatch_stats()
    s_out, z_out = b.get_af3_ops()["PairformerStack"]("PairformerStack", inst, None, z256)
    assert scan_calls == 1
    assert s_out is None and z_out.shape == z256.shape
    assert b.get_af3_dispatch_stats() == {
        "triattn": 6,
        "trimul": 6,
        "pair_transition_swiglu": 3,
        "opm": 0,
        "declined": 0,
    }


# ---------------------------------------------------------------------------
# 6. Pre-GPU audit regression tests (P0 masked lax.scan, P1 NaN-safe OPM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mask_kind", ["closed_padded", "closed_asymmetric", "closed_ones"])
def test_af3_pairformer_scan_jit_closed_over_concrete_mask(
    monkeypatch: pytest.MonkeyPatch,
    mask_kind: str,
) -> None:
    """[P0] jax.jit + lax.scan with concrete closed-over pair_mask must never raise TracerBoolConversionError."""
    rng = np.random.default_rng(901)
    l_dim, c_z, h_tri, d_tri, h_trans = 16, 128, 4, 32, 256
    blocks = [_make_af3_block(rng, c_z, h_tri, d_tri, h_trans) for _ in range(2)]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    # Intentionally omit AFM_PF_OP_MASK_ALL_VALID so the mask check path is exercised.
    cfg = {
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
        "trans_factor": 2,
    }
    if mask_kind == "closed_padded":
        sm = jnp.ones((l_dim,), jnp.uint8).at[-2:].set(0)
        pm = sm[:, None] * sm[None, :]
    elif mask_kind == "closed_asymmetric":
        # Dead rows for ending=False, zero dead columns for ending=True.
        pm = jnp.ones((l_dim, l_dim), jnp.uint8).at[-2:, :].set(0)
    else:
        pm = jnp.ones((l_dim, l_dim), jnp.uint8)

    # Confirm helper detects trace context even on a concrete closed-over array.
    assert tpu_backend._static_mask_is_all_valid(jax, jnp, pm) is (mask_kind == "closed_ones")
    seen_inside_jit: list[bool | None] = []

    def _probe_jit(_: Any) -> Any:
        seen_inside_jit.append(tpu_backend._static_mask_is_all_valid(jax, jnp, pm))
        return jnp.zeros((), jnp.float32)

    jax.jit(_probe_jit)(z)
    assert seen_inside_jit == [None]

    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIMUL_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIATTN_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_PAIR_SWIGLU_MIN_N", 16)
    monkeypatch.setattr(_pallas_tpu, "can_use_triattn_fused_v2", lambda *a, **kw: True)
    monkeypatch.setattr(_pallas_trimul_mosaic, "can_use_pallas_trimul_mosaic", lambda *a, **kw: True)
    orig_tm = _pallas_trimul_mosaic.pallas_trimul_3stage
    monkeypatch.setattr(
        _pallas_trimul_mosaic,
        "pallas_trimul_3stage",
        lambda *a, _orig=orig_tm, **kw: _orig(*a, bi_fwd=8, bi_bwd=8, interpret=True, **kw),
    )

    def _run_pl(zi: Any) -> Any:
        _, zo = _af3_pallas.af3_pairformer_scan_tpu(
            None, zi, stacked, cfg,
            pair_mask=pm, remat_policy="block", chip_version="v6e",
            use_zero_transpose_end=True, use_pallas=True, interpret=True,
        )
        return zo

    def _run_rf(zi: Any) -> Any:
        _, zo = _af3_pallas.af3_pairformer_scan_tpu(
            None, zi, stacked, cfg,
            pair_mask=pm, remat_policy="none", use_pallas=False,
        )
        return zo

    z_pl = jax.jit(_run_pl)(z)
    z_rf = jax.jit(_run_rf)(z)
    assert np.all(np.isfinite(np.asarray(z_pl, jnp.float32)))
    assert _cos_sim(z_pl, z_rf) > 0.9995

    gz_pl = jax.jit(jax.grad(lambda zi: jnp.sum(_run_pl(zi).astype(jnp.float32) * cot_z.astype(jnp.float32))))(z)
    gz_rf = jax.jit(jax.grad(lambda zi: jnp.sum(_run_rf(zi).astype(jnp.float32) * cot_z.astype(jnp.float32))))(z)
    assert np.all(np.isfinite(np.asarray(gz_pl, jnp.float32)))
    assert _cos_sim(gz_pl, gz_rf) > 0.995

    # Eager call (outside outer jax.jit) resolves orientation-specific mask eligibility before lax.scan.
    seen_orient: list[tuple[bool, bool | None, bool | None]] = []
    orig_disp = tpu_backend._af3_dispatch_triattn_block

    def _spy_disp(*a: Any, **kw: Any) -> tuple[Any, bool]:
        seen_orient.append((bool(kw["ending"]), kw.get("mask_all_valid"), kw.get("mask_semantics_ok")))
        return orig_disp(*a, **kw)

    monkeypatch.setattr(tpu_backend, "_af3_dispatch_triattn_block", _spy_disp)
    z_eager = _run_pl(z)
    assert _cos_sim(z_eager, z_rf) > 0.9995
    if mask_kind == "closed_asymmetric":
        assert seen_orient == [(False, False, False), (True, False, True)]
    elif mask_kind == "closed_padded":
        assert seen_orient == [(False, False, False), (True, False, False)]
    else:
        assert seen_orient == [(False, True, True), (True, True, True)]


def test_af3_pairformer_scan_jit_traced_dynamic_pair_mask_fwd_and_arg0_grad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P0] jax.jit + lax.scan with traced dynamic pair_mask argument matches reference XLA (fwd + arg0 grad)."""
    rng = np.random.default_rng(902)
    l_dim, c_z, h_tri, d_tri, h_trans = 16, 128, 4, 32, 256
    blocks = [_make_af3_block(rng, c_z, h_tri, d_tri, h_trans) for _ in range(2)]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cfg = {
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
        "trans_factor": 2,
    }
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIMUL_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_TRIATTN_MIN_N", 16)
    monkeypatch.setattr(_tpu_tuning, "TPU_V6E_AF3_PAIR_SWIGLU_MIN_N", 16)
    monkeypatch.setattr(_pallas_tpu, "can_use_triattn_fused_v2", lambda *a, **kw: True)
    monkeypatch.setattr(_pallas_trimul_mosaic, "can_use_pallas_trimul_mosaic", lambda *a, **kw: True)
    orig_tm = _pallas_trimul_mosaic.pallas_trimul_3stage
    monkeypatch.setattr(
        _pallas_trimul_mosaic,
        "pallas_trimul_3stage",
        lambda *a, _orig=orig_tm, **kw: _orig(*a, bi_fwd=8, bi_bwd=8, interpret=True, **kw),
    )

    def _run_pl(zi: Any, pmi: Any) -> Any:
        _, zo = _af3_pallas.af3_pairformer_scan_tpu(
            None, zi, stacked, cfg,
            pair_mask=pmi, remat_policy="block", chip_version="v6e",
            use_zero_transpose_end=True, use_pallas=True, interpret=True,
        )
        return zo

    def _run_rf(zi: Any, pmi: Any) -> Any:
        _, zo = _af3_pallas.af3_pairformer_scan_tpu(
            None, zi, stacked, cfg,
            pair_mask=pmi, remat_policy="none", use_pallas=False,
        )
        return zo

    fn_pl = jax.jit(_run_pl)
    fn_rf = jax.jit(_run_rf)
    g_pl = jax.jit(jax.grad(lambda zi, pmi: jnp.sum(_run_pl(zi, pmi).astype(jnp.float32) * cot_z.astype(jnp.float32)), argnums=0))
    g_rf = jax.jit(jax.grad(lambda zi, pmi: jnp.sum(_run_rf(zi, pmi).astype(jnp.float32) * cot_z.astype(jnp.float32)), argnums=0))

    sm_pad = jnp.ones((l_dim,), jnp.uint8).at[-3:].set(0)
    for pm in (sm_pad[:, None] * sm_pad[None, :], jnp.ones((l_dim, l_dim), jnp.uint8)):
        y_pl = fn_pl(z, pm)
        y_rf = fn_rf(z, pm)
        assert np.all(np.isfinite(np.asarray(y_pl, jnp.float32)))
        assert _cos_sim(y_pl, y_rf) > 0.9995

        dz_pl = g_pl(z, pm)
        dz_rf = g_rf(z, pm)
        assert np.all(np.isfinite(np.asarray(dz_pl, jnp.float32)))
        assert _cos_sim(dz_pl, dz_rf) > 0.995

    # Also verify direct pallas_af3_triattn_end_bf16 with traced pair_mask and mask_all_valid=None.
    w = _make_triattn_end_weights(rng, c_z, h_tri, d_tri)
    end_pl = jax.jit(
        lambda zi, pmi: _af3_pallas.pallas_af3_triattn_end_bf16(
            zi, pmi, w["ln_scale"], w["w_bias"], w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
            mask_all_valid=None, interpret=True,
        )
    )(z, sm_pad[:, None] * sm_pad[None, :])
    end_rf = _af3_pallas.reference_af3_triattn_end_bf16(
        z, sm_pad[:, None] * sm_pad[None, :], w["ln_scale"], w["w_bias"],
        w["w_q"], w["w_k"], w["w_v"], w["w_g"], w["w_o"],
    )
    assert np.all(np.isfinite(np.asarray(end_pl, jnp.float32)))
    assert _cos_sim(end_pl, end_rf) > 0.9999


@pytest.mark.parametrize("mask_mode", ["msa_mask", "seq_weights_zero"])
@pytest.mark.parametrize("bias_after_mean", [True, False])
def test_af3_msa_opm_nan_padded_row_finite_fwd_and_bwd(
    mask_mode: str,
    bias_after_mean: bool,
) -> None:
    """[P1] Fully-masked NaN MSA row must never poison af3_msa_opm_bf16 forward or backward gradients."""
    rng = np.random.default_rng(910 + int(bias_after_mean) + (10 if mask_mode == "seq_weights_zero" else 0))
    n_msa, l_dim, c_m, c_opm, c_z = 2, 16, 64, 32, 128
    m_valid_row = jnp.asarray(rng.standard_normal((1, l_dim, c_m)) * 0.2, jnp.bfloat16)
    m_nan_row = jnp.full((1, l_dim, c_m), jnp.nan, dtype=jnp.bfloat16)
    m_nan = jnp.concatenate([m_valid_row, m_nan_row], axis=0)
    m_clean = jnp.concatenate([m_valid_row, jnp.zeros((1, l_dim, c_m), dtype=jnp.bfloat16)], axis=0)

    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    ln_s = jnp.asarray(rng.standard_normal((c_m,)) * 0.1 + 1.0, jnp.float32)
    ln_o = jnp.asarray(rng.standard_normal((c_m,)) * 0.05, jnp.float32)
    left_w = jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16)
    right_w = jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.05, jnp.bfloat16)
    out_w = jnp.asarray(rng.standard_normal((c_z, c_opm * c_opm)) * 0.02, jnp.bfloat16)
    out_b = jnp.asarray(rng.standard_normal((c_z,)) * 0.05, jnp.float32)

    if mask_mode == "msa_mask":
        mm = jnp.array([[1] * l_dim, [0] * l_dim], dtype=jnp.uint8)
        sw = jnp.array([1.2, 0.0], dtype=jnp.float32)
    else:
        mm = None
        sw = jnp.array([1.2, 0.0], dtype=jnp.float32)

    def _opm_call(mi: Any, lns: Any, lno: Any, lw: Any, rw: Any, ow: Any, ob: Any, swi: Any) -> Any:
        return _af3_pallas.af3_msa_opm_bf16(
            mi, z, lns, lw, rw, ow,
            ln_offset=lno, out_b=ob, msa_mask=mm, seq_weights=swi,
            bias_after_mean=bias_after_mean, interpret=True,
        )

    y_nan = _opm_call(m_nan, ln_s, ln_o, left_w.T, right_w.T, out_w.T, out_b, sw)
    y_clean = _opm_call(m_clean, ln_s, ln_o, left_w.T, right_w.T, out_w.T, out_b, sw)
    assert np.all(np.isfinite(np.asarray(y_nan, jnp.float32)))
    np.testing.assert_allclose(np.asarray(y_nan, jnp.float32), np.asarray(y_clean, jnp.float32), atol=0.0)

    # Compare against pure valid-only reference (row 0 only, never touching row 1).
    cfg = {
        "op_flags": (pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN if bias_after_mean else 0) | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": True,
        "ln_eps_f32": 1e-5,
        "opm_eps": 1e-3,
    }
    w_dict = {"ln_scale": ln_s, "ln_offset": ln_o, "left_w": left_w, "right_w": right_w, "out_w": out_w, "out_b": out_b}
    y_ref = (z.astype(jnp.float32) + pf_ops._opm_jax(jnp, m_valid_row, None, sw[:1], w_dict, cfg)).astype(jnp.bfloat16)
    assert _cos_sim(y_nan, y_ref) > 0.9999

    def _loss(mi: Any, lns: Any, lno: Any, lw: Any, rw: Any, ow: Any, ob: Any, swi: Any) -> Any:
        return jnp.sum(_opm_call(mi, lns, lno, lw, rw, ow, ob, swi).astype(jnp.float32) * cot_z.astype(jnp.float32))

    # Full grads including seq_weights (checks double-where sqrt derivative at sw==0).
    args_nan = (m_nan, ln_s, ln_o, left_w.T, right_w.T, out_w.T, out_b, sw)
    args_clean = (m_clean, ln_s, ln_o, left_w.T, right_w.T, out_w.T, out_b, sw)
    g_nan = jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(*args_nan)
    g_clean = jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(*args_clean)
    for slot, (gn, gc) in enumerate(zip(g_nan, g_clean)):
        gn_f = np.asarray(gn, jnp.float32)
        gc_f = np.asarray(gc, jnp.float32)
        assert np.all(np.isfinite(gn_f)), f"non-finite grad slot {slot}"
        np.testing.assert_allclose(gn_f, gc_f, atol=0.0)
    # Masked row gradient wrt m and seq_weights must be exact zero.
    assert np.all(np.asarray(g_nan[0][1], jnp.float32) == 0.0)
    assert float(np.asarray(g_nan[7][1], jnp.float32)) == 0.0

    # Also verify grad wrt m matches valid-only reference on row 0.
    def _loss_ref(m0: Any) -> Any:
        y = (z.astype(jnp.float32) + pf_ops._opm_jax(jnp, m0, None, sw[:1], w_dict, cfg)).astype(jnp.bfloat16)
        return jnp.sum(y.astype(jnp.float32) * cot_z.astype(jnp.float32))

    gm0_ref = jax.grad(_loss_ref)(m_valid_row)
    assert _cos_sim(g_nan[0][:1], gm0_ref) > 0.999

