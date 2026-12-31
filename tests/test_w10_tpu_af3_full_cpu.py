# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""CPU & Pallas interpret verification for W10-F Cloud TPU v6e-1 Full AF3 Stack.

Covers:
  1. Lazy import hygiene, API key sets, and capability diagnostics.
  2. 48-block lax.scan AF3 Pairformer extended to L=768, 896, 1024 inside v6e-1
     31.24 GiB usable HBM (+ wide c_z HBM guard, save_tri_stat_msa stride-2 fix,
     odd block count safety, and jit+scan parity).
  3. Full 4-block af3_msa_module_scan_tpu (OPM + PWA + MSATrans + Pair Stack) in
     both AF3 (opm_after_pwa=False) and Boltz-2 (opm_after_pwa=True) orderings,
     skip_last_m, chunked PWA, NaN-safe masked rows, Pallas interpret parity
     (fwd + arg0 grad), and TpuAf2Backend MsaModule wiring.
  4. Full 24-block af3_diffusion_transformer_scan_tpu (B=1/5, s_cond [1|B,L,C_s],
     precomputed shared/per-block bias and raw z_in, AdaLN + APB + AdaLN-SwiGLU,
     masked NaN safety, fwd + arg0 grad) and TpuAf2Backend DiffusionTransformer
     wiring + fail-open gates.
  5. pairformer_ops._opm_jax seq_weights broadcast fix (no reshape((-1, 1, 1))
     or degenerate 1-dim broadcast; explicit einsum; exact FP32 parity & finite
     grads at seq_weights == 0).
"""
from __future__ import annotations

import inspect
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


def _w(rng: np.random.Generator, o: int, i: int, scale: float = 0.4) -> Any:
    return jnp.asarray(rng.standard_normal((o, i)) * (scale / np.sqrt(i)), jnp.bfloat16)


def _ones(rng: np.random.Generator, d: int, jitter: float = 0.05) -> Any:
    return jnp.asarray(np.ones((d,), dtype=np.float32) + rng.standard_normal((d,)) * jitter, jnp.float32)


def _bias(rng: np.random.Generator, d: int, scale: float = 0.05) -> Any:
    return jnp.asarray(rng.standard_normal((d,)) * scale, jnp.float32)


def _make_pair_block(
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
    hd = h_tri * d_tri
    blk: dict[str, Any] = {
        "tm_out": {
            "ln_in_scale": _ones(rng, c_z),
            "ln_out_scale": _ones(rng, c_z),
            "left_p_w": _w(rng, c_z, c_z),
            "left_g_w": _w(rng, c_z, c_z),
            "right_p_w": _w(rng, c_z, c_z),
            "right_g_w": _w(rng, c_z, c_z),
            "out_p_w": _w(rng, c_z, c_z),
            "out_g_w": _w(rng, c_z, c_z),
        },
        "tm_in": {
            "ln_in_scale": _ones(rng, c_z),
            "ln_out_scale": _ones(rng, c_z),
            "left_p_w": _w(rng, c_z, c_z),
            "left_g_w": _w(rng, c_z, c_z),
            "right_p_w": _w(rng, c_z, c_z),
            "right_g_w": _w(rng, c_z, c_z),
            "out_p_w": _w(rng, c_z, c_z),
            "out_g_w": _w(rng, c_z, c_z),
        },
        "ta_start": {
            "ln_scale": _ones(rng, c_z),
            "q_w": _w(rng, hd, c_z),
            "k_w": _w(rng, hd, c_z),
            "v_w": _w(rng, hd, c_z),
            "g_w": _w(rng, hd, c_z),
            "b_w": _w(rng, h_tri, c_z),
            "o_w": _w(rng, c_z, hd),
        },
        "ta_end": {
            "ln_scale": _ones(rng, c_z),
            "q_w": _w(rng, hd, c_z),
            "k_w": _w(rng, hd, c_z),
            "v_w": _w(rng, hd, c_z),
            "g_w": _w(rng, hd, c_z),
            "b_w": _w(rng, h_tri, c_z),
            "o_w": _w(rng, c_z, hd),
        },
        "pair_trans": {
            "ln_scale": _ones(rng, c_z),
            "w_a": _w(rng, h_trans, c_z),
            "w_b": _w(rng, h_trans, c_z),
            "w_out": _w(rng, c_z, h_trans),
        },
    }
    if c_s is not None:
        hds = h_s * d_s
        blk["single_apb"] = {
            "ln_s_scale": _ones(rng, c_s),
            "ln_z_scale": _ones(rng, c_z),
            "z_proj_w": _w(rng, h_s, c_z),
            "q_w": _w(rng, hds, c_s),
            "k_w": _w(rng, hds, c_s),
            "v_w": _w(rng, hds, c_s),
            "g_w": _w(rng, hds, c_s),
            "o_w": _w(rng, c_s, hds),
        }
        blk["single_trans"] = {
            "ln_scale": _ones(rng, c_s),
            "w_a": _w(rng, h_s_trans, c_s),
            "w_b": _w(rng, h_s_trans, c_s),
            "w_out": _w(rng, c_s, h_s_trans),
        }
    return blk


def _make_msa_block(
    rng: np.random.Generator,
    c_m: int = 64,
    c_z: int = 128,
    c_opm: int = 32,
    h_m: int = 4,
    d_m: int = 16,
    h_m_trans: int = 128,
    h_tri: int = 4,
    d_tri: int = 32,
    h_trans: int = 256,
    *,
    with_ln_offset: bool = False,
    with_out_bias: bool = True,
) -> dict[str, Any]:
    blk = _make_pair_block(rng, c_z=c_z, h_tri=h_tri, d_tri=d_tri, h_trans=h_trans)
    hdm = h_m * d_m
    opm: dict[str, Any] = {
        "ln_scale": _ones(rng, c_m),
        "left_w": _w(rng, c_opm, c_m, scale=0.35),
        "right_w": _w(rng, c_opm, c_m, scale=0.35),
        "out_w": _w(rng, c_z, c_opm * c_opm, scale=0.35),
    }
    pwa: dict[str, Any] = {
        "ln_m_scale": _ones(rng, c_m),
        "ln_z_scale": _ones(rng, c_z),
        "z_proj_w": _w(rng, h_m, c_z, scale=0.35),
        "v_w": _w(rng, hdm, c_m, scale=0.35),
        "g_w": _w(rng, hdm, c_m, scale=0.35),
        "o_w": _w(rng, c_m, hdm, scale=0.35),
        "o_b": _bias(rng, c_m, scale=0.03),
    }
    msa_tr: dict[str, Any] = {
        "ln_scale": _ones(rng, c_m),
        "w_a": _w(rng, h_m_trans, c_m, scale=0.35),
        "w_b": _w(rng, h_m_trans, c_m, scale=0.35),
        "w_out": _w(rng, c_m, h_m_trans, scale=0.35),
    }
    if with_out_bias:
        opm["out_b"] = _bias(rng, c_z, scale=0.03)
    if with_ln_offset:
        opm["ln_offset"] = _bias(rng, c_m)
        pwa["ln_m_offset"] = _bias(rng, c_m)
        pwa["ln_z_offset"] = _bias(rng, c_z)
        msa_tr["ln_offset"] = _bias(rng, c_m)
        for k in ("tm_out", "tm_in"):
            blk[k]["ln_in_offset"] = _bias(rng, c_z)
            blk[k]["ln_out_offset"] = _bias(rng, c_z)
        for k in ("ta_start", "ta_end", "pair_trans"):
            blk[k]["ln_offset"] = _bias(rng, c_z)
    blk["msa_opm"] = opm
    blk["msa_pwa"] = pwa
    blk["msa_trans"] = msa_tr
    return blk


def _make_diffusion_block(
    rng: np.random.Generator,
    c_s: int = 64,
    c_z: int = 32,
    h_s: int = 4,
    d_s: int = 16,
    h_trans: int = 128,
    *,
    precomputed_bias: bool = True,
    with_q_go_bias: bool = True,
    with_ln_offset: bool = False,
) -> dict[str, Any]:
    hds = h_s * d_s
    apb: dict[str, Any] = {
        "q_w": _w(rng, hds, c_s, scale=0.3),
        "k_w": _w(rng, hds, c_s, scale=0.3),
        "v_w": _w(rng, hds, c_s, scale=0.3),
        "g_w": _w(rng, hds, c_s, scale=0.3),
        "o_w": _w(rng, c_s, hds, scale=0.3),
        "adaln_s_ln_scale": _ones(rng, c_s),
        "adaln_gamma_w": _w(rng, c_s, c_s, scale=0.3),
        "adaln_gamma_b": _bias(rng, c_s, scale=0.05),
        "adaln_beta_w": _w(rng, c_s, c_s, scale=0.3),
        "og_w": _w(rng, c_s, c_s, scale=0.3),
        "og_b": _bias(rng, c_s, scale=0.05),
    }
    if with_q_go_bias:
        apb["q_b"] = _bias(rng, hds, scale=0.03)
        apb["g_b"] = _bias(rng, hds, scale=0.03)
        apb["o_b"] = _bias(rng, c_s, scale=0.03)
    if not precomputed_bias:
        apb["ln_z_scale"] = _ones(rng, c_z)
        apb["z_proj_w"] = _w(rng, h_s, c_z, scale=0.3)
        if with_ln_offset:
            apb["ln_z_offset"] = _bias(rng, c_z)
    tr: dict[str, Any] = {
        "w_a": _w(rng, h_trans, c_s, scale=0.3),
        "w_b": _w(rng, h_trans, c_s, scale=0.3),
        "w_out": _w(rng, c_s, h_trans, scale=0.3),
        "adaln_s_ln_scale": _ones(rng, c_s),
        "adaln_gamma_w": _w(rng, c_s, c_s, scale=0.3),
        "adaln_gamma_b": _bias(rng, c_s, scale=0.05),
        "adaln_beta_w": _w(rng, c_s, c_s, scale=0.3),
        "og_w": _w(rng, c_s, c_s, scale=0.3),
        "og_b": _bias(rng, c_s, scale=0.05),
    }
    return {"single_apb": apb, "single_trans": tr}


# ---------------------------------------------------------------------------
# 1. Zero eager JAX import & exact API contract
# ---------------------------------------------------------------------------


def test_w10_zero_eager_jax_import_and_api_keys() -> None:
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
        "from ariax_formers.tpu import get_tpu_af2_backend\n"
        "b = get_tpu_af2_backend()\n"
        "ops = b.get_af3_ops()\n"
        "sub = b.get_af3_sublayer_ops()\n"
        "assert set(ops) == {'PairformerStack', 'PairformerIteration', 'MsaModule', 'DiffusionTransformer', 'dispatch'}\n"
        "assert set(sub) == {\n"
        "    'triattn_start', 'triattn_end', 'trimul_out', 'trimul_in',\n"
        "    'pair_transition', 'single_transition', 'msa_opm', 'pairformer_scan',\n"
        "    'msa_module_scan', 'diffusion_transformer_scan',\n"
        "}\n"
        "assert set(b.get_af3_dispatch_stats()) == {'triattn', 'trimul', 'pair_transition_swiglu', 'opm', 'declined'}\n"
        "assert not bad, bad\n"
        "print('OK')\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(os.path.dirname(os.path.dirname(__file__)), "python")
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "OK"
    caps = tpu_backend.get_tpu_af2_backend().describe_hardware()["capabilities"]
    assert caps["af3_msa_module_scan"] is True
    assert caps["af3_diffusion_transformer_scan"] is True


# ---------------------------------------------------------------------------
# 2. Mission 1: 48-block lax.scan AF3 Pairformer for L=768, 896, 1024 on v6e-1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("l_dim", "expected_pol", "max_est_gib"),
    [
        (768, "save_tri_stride2_msa", 16.0),
        (832, "save_tri_stride2_msa", 19.0),
        (896, "block", 11.0),
        (1024, "block", 13.0),
    ],
)
def test_pairformer_48block_v6e_l768_to_l1024_policy_and_hbm(
    l_dim: int,
    expected_pol: str,
    max_est_gib: float,
) -> None:
    pol = _af3_pallas.resolve_af3_pairformer_remat_policy(
        l_dim, num_blocks=48, c_z=128, chip_version="v6e"
    )
    assert pol == expected_pol
    est = _af3_pallas.estimate_af3_pairformer_scan_hbm_gib(
        48, l_dim, c_z=128, h_tri=4, policy=pol, has_single=True, c_s=384
    )
    assert est < 31.24, f"L={l_dim} exceeds v6e-1 usable HBM: {est:.2f} GiB"
    assert est < max_est_gib, f"L={l_dim} est={est:.2f} GiB > {max_est_gib:.2f}"

    # Wide c_z=256 steps down to 'block' automatically on v6e-1 at L=768.
    pol_wide = _af3_pallas.resolve_af3_pairformer_remat_policy(
        768, num_blocks=48, c_z=256, chip_version="v6e"
    )
    assert pol_wide == "block"


def test_pairformer_scan_stride2_uses_stat_msa_and_handles_odd_blocks() -> None:
    rng = np.random.default_rng(1001)
    l_dim, c_z, h_tri, d_tri, h_trans = 8, 32, 4, 8, 64
    c_s, h_s, d_s, h_s_trans = 32, 4, 8, 64
    blocks = [
        _make_pair_block(rng, c_z, h_tri, d_tri, h_trans, c_s=c_s, h_s=h_s, d_s=d_s, h_s_trans=h_s_trans)
        for _ in range(3)
    ]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    s = jnp.asarray(rng.standard_normal((l_dim, c_s)) * 0.1, jnp.bfloat16)
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.1, jnp.bfloat16)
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

    def _run_s2(si: Any, zi: Any) -> tuple[Any, Any]:
        return _af3_pallas.af3_pairformer_scan_tpu(
            si, zi, stacked, cfg, remat_policy="save_tri_stride2_msa", use_pallas=False
        )

    def _run_ref(si: Any, zi: Any) -> tuple[Any, Any]:
        return _af3_pallas.af3_pairformer_scan_tpu(
            si, zi, stacked, cfg, remat_policy="none", use_pallas=False
        )

    # Confirm save_tri_stride2_msa uses save_tri_stat_msa predicate on even blocks.
    seen_pols: list[Any] = []
    orig_ckpt = jax.checkpoint

    def _spy_ckpt(fn: Any, *a: Any, **kw: Any) -> Any:
        seen_pols.append(kw.get("policy"))
        return orig_ckpt(fn, *a, **kw)

    orig_attr = jax.checkpoint
    jax.checkpoint = _spy_ckpt  # type: ignore[assignment]
    try:
        s_s2, z_s2 = jax.jit(_run_s2)(s, z)
    finally:
        jax.checkpoint = orig_attr  # type: ignore[assignment]
    assert seen_pols == [_tpu_remat._SINGLE_BLOCK_POLICIES["save_tri_stat_msa"], None]

    s_rf, z_rf = jax.jit(_run_ref)(s, z)
    assert _cos_sim(s_s2, s_rf) > 0.9999
    assert _cos_sim(z_s2, z_rf) > 0.9999

    def _loss(fn: Any, si: Any, zi: Any) -> Any:
        so, zo = fn(si, zi)
        return jnp.sum(so.astype(jnp.float32) * cot_s.astype(jnp.float32)) + jnp.sum(
            zo.astype(jnp.float32) * cot_z.astype(jnp.float32)
        )

    gs_s2, gz_s2 = jax.jit(jax.grad(lambda si, zi: _loss(_run_s2, si, zi), argnums=(0, 1)))(s, z)
    gs_rf, gz_rf = jax.jit(jax.grad(lambda si, zi: _loss(_run_ref, si, zi), argnums=(0, 1)))(s, z)
    assert _cos_sim(gs_s2, gs_rf) >= 0.9999
    assert _cos_sim(gz_s2, gz_rf) >= 0.995


# ---------------------------------------------------------------------------
# 3. Mission 2: Full 4-block af3_msa_module_scan_tpu (AF3 & Boltz-2 orders)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [None, 2])
@pytest.mark.parametrize("with_nan_row", [False, True])
def test_af3_msa_pwa_and_transition_parity_and_nan_safety(
    chunk_size: int | None,
    with_nan_row: bool,
) -> None:
    rng = np.random.default_rng(2002 + (chunk_size or 0) + int(with_nan_row) * 7)
    n_msa, l_dim, c_m, c_z, h_m, d_m, h_m_trans = 5, 12, 32, 32, 4, 8, 64
    bw = _make_msa_block(rng, c_m=c_m, c_z=c_z, h_m=h_m, d_m=d_m, h_m_trans=h_m_trans)
    m_clean = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.bfloat16)
    z_clean = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-1].set(0)
    pm = sm[:, None] * sm[None, :]
    if with_nan_row:
        mm = jnp.ones((n_msa, l_dim), jnp.uint8).at[-1, :].set(0)
        m_in = m_clean.at[-1, :, :].set(jnp.nan)
        z_in = z_clean.at[:, -1, :].set(jnp.nan)
    else:
        mm = None
        m_in = m_clean
        z_in = z_clean
    cot_m = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.bfloat16)
    cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_m": h_m,
        "D_m": d_m,
    }
    pw = bw["msa_pwa"]
    tw = bw["msa_trans"]

    def _pwa(mi: Any, zi: Any) -> Any:
        return _af3_pallas.af3_msa_pair_weighted_averaging_bf16(
            mi, zi, pw["ln_m_scale"], pw["ln_z_scale"],
            pw["z_proj_w"].T, pw["v_w"].T, pw["g_w"].T, pw["o_w"].T,
            o_b=pw["o_b"], seq_mask=sm, pair_mask=pm, msa_mask=mm,
            h_m=h_m, d_m=d_m, residual_add=True, chunk_size=chunk_size,
        )

    def _tr(mi: Any) -> Any:
        return _af3_pallas.af3_msa_transition_bf16(
            mi, tw["ln_scale"], tw["w_a"].T, tw["w_b"].T, tw["w_out"].T,
            msa_mask=mm, seq_mask=sm, residual_add=True,
        )

    y_pwa = jax.jit(_pwa)(m_in, z_in)
    y_tr = jax.jit(_tr)(m_in)
    assert np.all(np.isfinite(np.asarray(y_pwa[: n_msa - 1], jnp.float32)))
    assert np.all(np.isfinite(np.asarray(y_tr[: n_msa - 1], jnp.float32)))

    if with_nan_row:
        gm_p, gz_p = jax.jit(
            jax.grad(lambda mi, zi: jnp.sum(jnp.where(mm[:, :, None] > 0, _pwa(mi, zi), 0.0).astype(jnp.float32) * cot_m.astype(jnp.float32)), argnums=(0, 1))
        )(m_in, z_in)
        assert np.all(np.isfinite(np.asarray(gm_p, jnp.float32)))
        assert np.all(np.isfinite(np.asarray(gz_p, jnp.float32)))
        assert np.all(np.asarray(gm_p[-1], jnp.float32) == 0.0)
        assert np.all(np.asarray(gz_p[:, -1], jnp.float32) == 0.0)
        gm_t = jax.jit(
            jax.grad(lambda mi: jnp.sum(jnp.where(mm[:, :, None] > 0, _tr(mi), 0.0).astype(jnp.float32) * cot_m.astype(jnp.float32)))
        )(m_in)
        assert np.all(np.isfinite(np.asarray(gm_t, jnp.float32)))
        assert np.all(np.asarray(gm_t[-1], jnp.float32) == 0.0)
    else:
        y_pwa_ref = (m_clean.astype(jnp.float32) + pf_ops._msa_pwa_jax(jax, jnp, m_clean, z_clean, sm, pw, cfg, pair_mask=pm)).astype(jnp.bfloat16)
        assert _cos_sim(y_pwa[:, :-1], y_pwa_ref[:, :-1]) > 0.9999
        y_tr_ref = (m_clean.astype(jnp.float32) + pf_ops._transition_jax(jax, jnp, m_clean, tw, cfg)).astype(jnp.bfloat16)
        assert _cos_sim(y_tr[:, :-1], y_tr_ref[:, :-1]) > 0.9999


@pytest.mark.parametrize("opm_after_pwa", [False, True])
@pytest.mark.parametrize("skip_last_m", [False, True])
def test_af3_msa_module_scan_4block_pallas_vs_ref_fwd_and_arg0_grad(
    monkeypatch: pytest.MonkeyPatch,
    opm_after_pwa: bool,
    skip_last_m: bool,
) -> None:
    rng = np.random.default_rng(3003 + int(opm_after_pwa) * 11 + int(skip_last_m) * 17)
    n_msa, l_dim, c_m, c_z, c_opm = 2, 16, 64, 128, 32
    h_m, d_m, h_m_trans = 4, 16, 128
    h_tri, d_tri, h_trans = 4, 32, 256
    n_blk = 4
    blocks = [
        _make_msa_block(
            rng, c_m=c_m, c_z=c_z, c_opm=c_opm, h_m=h_m, d_m=d_m, h_m_trans=h_m_trans,
            h_tri=h_tri, d_tri=d_tri, h_trans=h_trans,
        )
        for _ in range(n_blk)
    ]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    m_in = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.15, jnp.bfloat16)
    z_in = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.15, jnp.bfloat16)
    cot_m = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    sw = jnp.array([1.2, 0.7], dtype=jnp.float32)

    flags = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_MASK_ALL_VALID
        | pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN
        | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS
    )
    if opm_after_pwa:
        flags |= pf_ops.AFM_PF_OP_MSA_OPM_AFTER_PWA
    if skip_last_m:
        flags |= pf_ops.AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_BOLTZ2 if opm_after_pwa else pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": flags,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "opm_eps": 1e-3,
        "attn_mask_bias": -1e9,
        "num_blocks": n_blk,
        "L": l_dim,
        "N_msa": n_msa,
        "C_m": c_m,
        "C_z": c_z,
        "C_z_mid": c_z,
        "H_m": h_m,
        "D_m": d_m,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "trans_factor": 2,
    }
    slab = pf_ops.pack_pairformer_slab_jax(blocks, cfg, use_native=False)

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

    def _run_pl(mi: Any, zi: Any) -> tuple[Any, Any]:
        return _af3_pallas.af3_msa_module_scan_tpu(
            mi, zi, stacked, cfg,
            seq_weights=sw, remat_policy="block", chip_version="v6e",
            use_zero_transpose_end=True, use_pallas=True, interpret=True,
        )

    def _run_ref(mi: Any, zi: Any) -> tuple[Any, Any]:
        return pf_ops.msa_module_fwd_jax(mi, zi, slab, seq_weights=sw, use_ffi=False)

    jp = str(jax.make_jaxpr(_run_pl)(m_in, z_in))
    assert "scan[" in jp

    m_pl, z_pl = jax.jit(_run_pl)(m_in, z_in)
    m_rf, z_rf = jax.jit(_run_ref)(m_in, z_in)
    assert np.all(np.isfinite(np.asarray(m_pl, jnp.float32)))
    assert np.all(np.isfinite(np.asarray(z_pl, jnp.float32)))
    assert _cos_sim(m_pl, m_rf) > 0.9995
    assert _cos_sim(z_pl, z_rf) > 0.9995

    def _loss(fn: Any, mi: Any, zi: Any) -> Any:
        mo, zo = fn(mi, zi)
        return jnp.sum(mo.astype(jnp.float32) * cot_m.astype(jnp.float32)) + jnp.sum(
            zo.astype(jnp.float32) * cot_z.astype(jnp.float32)
        )

    gm_pl, gz_pl = jax.jit(jax.grad(lambda mi, zi: _loss(_run_pl, mi, zi), argnums=(0, 1)))(m_in, z_in)
    gm_rf, gz_rf = jax.jit(jax.grad(lambda mi, zi: _loss(_run_ref, mi, zi), argnums=(0, 1)))(m_in, z_in)
    assert np.all(np.isfinite(np.asarray(gm_pl, jnp.float32)))
    assert np.all(np.isfinite(np.asarray(gz_pl, jnp.float32)))
    assert _cos_sim(gm_pl, gm_rf) > 0.999
    assert _cos_sim(gz_pl, gz_rf) > 0.995


def test_af3_msa_module_scan_nan_padded_msa_row_and_backend_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(3099)
    n_msa, l_dim, c_m, c_z, c_opm = 2, 16, 32, 32, 32
    h_m, d_m, h_m_trans = 4, 8, 64
    h_tri, d_tri, h_trans = 4, 8, 64
    blocks = [
        _make_msa_block(
            rng, c_m=c_m, c_z=c_z, c_opm=c_opm, h_m=h_m, d_m=d_m, h_m_trans=h_m_trans,
            h_tri=h_tri, d_tri=d_tri, h_trans=h_trans,
        )
        for _ in range(4)
    ]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    m_valid = jnp.asarray(rng.standard_normal((1, l_dim, c_m)) * 0.15, jnp.bfloat16)
    m_nan = jnp.concatenate([m_valid, jnp.full((1, l_dim, c_m), jnp.nan, jnp.bfloat16)], axis=0)
    z_in = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.15, jnp.bfloat16)
    mm = jnp.array([[1] * l_dim, [0] * l_dim], dtype=jnp.uint8)
    sw = jnp.array([1.1, 0.0], dtype=jnp.float32)
    cot_m = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "opm_eps": 1e-3,
        "attn_mask_bias": -1e9,
        "H_m": h_m,
        "D_m": d_m,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "C_m": c_m,
        "C_z": c_z,
        "C_z_mid": c_z,
        "trans_factor": 2,
    }

    def _run(mi: Any, zi: Any, swi: Any) -> tuple[Any, Any]:
        return _af3_pallas.af3_msa_module_scan_tpu(
            mi, zi, stacked, cfg, msa_mask=mm, seq_weights=swi,
            remat_policy="block", use_pallas=True, interpret=True,
        )

    m_out, z_out = jax.jit(_run)(m_nan, z_in, sw)
    assert np.all(np.isfinite(np.asarray(m_out[:1], jnp.float32)))
    assert np.all(np.isfinite(np.asarray(z_out, jnp.float32)))

    def _loss(mi: Any, zi: Any, swi: Any) -> Any:
        mo, zo = _run(mi, zi, swi)
        mo_valid = jnp.where(mm[:, :, None] > 0, mo, 0.0)
        return jnp.sum(mo_valid.astype(jnp.float32) * cot_m.astype(jnp.float32)) + jnp.sum(
            zo.astype(jnp.float32) * cot_z.astype(jnp.float32)
        )

    gm, gz, gsw = jax.jit(jax.grad(_loss, argnums=(0, 1, 2)))(m_nan, z_in, sw)
    assert np.all(np.isfinite(np.asarray(gm, jnp.float32)))
    assert np.all(np.isfinite(np.asarray(gz, jnp.float32)))
    assert np.all(np.isfinite(np.asarray(gsw, jnp.float32)))
    assert np.all(np.asarray(gm[1], jnp.float32) == 0.0)
    assert float(np.asarray(gsw[1], jnp.float32)) == 0.0

    # Verify TpuAf2Backend.get_af3_ops()["MsaModule"] dispatches 4-block stacks to scan.
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (128 * 1024 * 1024, 256, "v6e"))
    big_blocks = [_make_msa_block(rng, c_m=64, c_z=128, c_opm=32, h_m=4, d_m=16, h_m_trans=128, h_tri=4, d_tri=32, h_trans=256) for _ in range(4)]
    big_cfg = dict(cfg, C_m=64, C_z=128, C_z_mid=128, H_m=4, D_m=16, H_tri=4, D_tri=32)
    inst = SimpleNamespace(_afm_blocks=big_blocks, _afm_cfg=big_cfg)
    m4 = jnp.asarray(rng.standard_normal((4, 256, 64)) * 0.1, jnp.bfloat16)
    z256 = jnp.asarray(rng.standard_normal((256, 256, 128)) * 0.1, jnp.bfloat16)
    scan_calls = 0

    def _stub_msa_scan(mi: Any, zi: Any, st: Any, c: Any, **kw: Any) -> tuple[Any, Any]:
        nonlocal scan_calls
        scan_calls += 1
        assert int(jax.tree_util.tree_leaves(st)[0].shape[0]) == 4
        return mi, zi

    monkeypatch.setattr(_af3_pallas, "af3_msa_module_scan_tpu", _stub_msa_scan)
    b = tpu_backend.get_tpu_af2_backend()
    b.reset_af3_dispatch_stats()
    mo_d, zo_d = b.get_af3_ops()["MsaModule"]("MsaModule", inst, m4, z256)
    assert scan_calls == 1
    assert mo_d.shape == m4.shape and zo_d.shape == z256.shape
    assert b.get_af3_dispatch_stats() == {
        "triattn": 8,
        "trimul": 8,
        "pair_transition_swiglu": 4,
        "opm": 4,
        "declined": 0,
    }


# ---------------------------------------------------------------------------
# 4. Mission 3: Full 24-block af3_diffusion_transformer_scan_tpu
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("b_sz", "sc_b", "precomp", "per_blk"),
    [
        (1, 1, True, False),
        (5, 1, True, False),
        (5, 5, True, False),
        (5, 1, True, True),
        (5, 1, False, False),
    ],
)
def test_af3_diffusion_transformer_24block_scan_fwd_and_arg0_grad(
    b_sz: int,
    sc_b: int,
    precomp: bool,
    per_blk: bool,
) -> None:
    rng = np.random.default_rng(4004 + b_sz * 13 + sc_b * 7 + int(precomp) * 3 + int(per_blk))
    n_blk, l_dim, c_s, c_z, h_s, d_s, h_trans = 24, 16, 64, 32, 4, 16, 128
    blocks = [
        _make_diffusion_block(rng, c_s=c_s, c_z=c_z, h_s=h_s, d_s=d_s, h_trans=h_trans, precomputed_bias=precomp)
        for _ in range(n_blk)
    ]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    a_in = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.15, jnp.bfloat16)
    s_cond = jnp.asarray(rng.standard_normal((sc_b, l_dim, c_s)) * 0.15, jnp.bfloat16)
    cot_a = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.2, jnp.bfloat16)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-2:].set(0)
    pm = sm[:, None] * sm[None, :]
    if precomp:
        z_in = None
        bias_shape = (n_blk, h_s, l_dim, l_dim) if per_blk else (h_s, l_dim, l_dim)
        pair_bias = jnp.asarray(rng.standard_normal(bias_shape) * 0.15, jnp.bfloat16)
    else:
        z_in = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.15, jnp.bfloat16)
        pair_bias = None

    flags = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_SINGLE_ADALN
        | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_GO_BIAS
    )
    if precomp:
        flags |= pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
    if per_blk:
        flags |= pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": flags,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "num_blocks": n_blk,
        "B_samples": b_sz,
        "L": l_dim,
        "C_s": c_s,
        "C_z": c_z,
        "H_s": h_s,
        "D_s": d_s,
        "trans_factor": 2,
    }
    slab = pf_ops.pack_pairformer_slab_jax(blocks, cfg, use_native=False)

    def _run_scan(ai: Any) -> Any:
        return _af3_pallas.af3_diffusion_transformer_scan_tpu(
            ai, s_cond, stacked, cfg,
            z_in=z_in, pair_bias_in=pair_bias, seq_mask=sm, pair_mask=pm,
            remat_policy="block",
        )

    def _run_ref(ai: Any) -> Any:
        return pf_ops.diff_transformer_fwd_jax(
            ai, s_cond, slab,
            z_in=z_in, pair_bias_in=pair_bias, seq_mask=sm, pair_mask=pm,
            use_ffi=False,
        )

    jp = str(jax.make_jaxpr(_run_scan)(a_in))
    assert "scan[" in jp

    a_sc = jax.jit(_run_scan)(a_in)
    a_rf = jax.jit(_run_ref)(a_in)
    assert np.all(np.isfinite(np.asarray(a_sc, jnp.float32)))
    assert _cos_sim(a_sc[:, :-2], a_rf[:, :-2]) > 0.99999

    da_sc = jax.jit(jax.grad(lambda ai: jnp.sum(_run_scan(ai)[:, :-2].astype(jnp.float32) * cot_a[:, :-2].astype(jnp.float32))))(a_in)
    da_rf = jax.jit(jax.grad(lambda ai: jnp.sum(_run_ref(ai)[:, :-2].astype(jnp.float32) * cot_a[:, :-2].astype(jnp.float32))))(a_in)
    assert np.all(np.isfinite(np.asarray(da_sc, jnp.float32)))
    assert _cos_sim(da_sc[:, :-2], da_rf[:, :-2]) > 0.9999


def test_af3_diffusion_masked_nan_safety_and_backend_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(4099)
    n_blk, b_sz, l_dim, c_s, h_s, d_s, h_trans = 4, 3, 12, 64, 4, 16, 128
    blocks = [_make_diffusion_block(rng, c_s=c_s, h_s=h_s, d_s=d_s, h_trans=h_trans) for _ in range(n_blk)]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    a_nan = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.15, jnp.bfloat16).at[:, -1, :].set(jnp.nan)
    sc_nan = jnp.asarray(rng.standard_normal((1, l_dim, c_s)) * 0.15, jnp.bfloat16).at[:, -1, :].set(jnp.nan)
    pair_bias = jnp.asarray(rng.standard_normal((h_s, l_dim, l_dim)) * 0.15, jnp.bfloat16)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-1].set(0)
    cot_a = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.2, jnp.bfloat16)
    base_flags = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_SINGLE_ADALN
        | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_GO_BIAS
    )
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": base_flags,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_s": h_s,
        "D_s": d_s,
        "C_s": c_s,
        "trans_factor": 2,
    }

    def _run(ai: Any, sci: Any) -> Any:
        return _af3_pallas.af3_diffusion_transformer_scan_tpu(
            ai, sci, stacked, cfg, pair_bias_in=pair_bias, seq_mask=sm, remat_policy="block"
        )

    out = jax.jit(_run)(a_nan, sc_nan)
    assert np.all(np.isfinite(np.asarray(out[:, :-1], jnp.float32)))
    ga, gsc = jax.jit(
        jax.grad(lambda ai, sci: jnp.sum(_run(ai, sci)[:, :-1].astype(jnp.float32) * cot_a[:, :-1].astype(jnp.float32)), argnums=(0, 1))
    )(a_nan, sc_nan)
    assert np.all(np.isfinite(np.asarray(ga, jnp.float32)))
    assert np.all(np.isfinite(np.asarray(gsc, jnp.float32)))
    assert np.all(np.asarray(ga[:, -1], jnp.float32) == 0.0)
    assert np.all(np.asarray(gsc[:, -1], jnp.float32) == 0.0)

    # TpuAf2Backend.get_af3_ops()["DiffusionTransformer"] wiring & fail-open gates.
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (128 * 1024 * 1024, 256, "v6e"))
    b = tpu_backend.get_tpu_af2_backend()
    ops = b.get_af3_ops()
    a_ok = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.15, jnp.bfloat16)
    sc_ok = jnp.asarray(rng.standard_normal((1, l_dim, c_s)) * 0.15, jnp.bfloat16)
    inst_ok = SimpleNamespace(_afm_blocks=blocks, _afm_cfg=cfg)

    b.reset_af3_dispatch_stats()
    y_d = ops["DiffusionTransformer"]("DiffusionTransformer", inst_ok, a_ok, sc_ok, pair_bias_in=pair_bias, seq_mask=sm)
    y_ok_ref = _run(a_ok, sc_ok)
    assert y_d is not None and y_d.shape == a_ok.shape
    assert _cos_sim(y_d[:, :-1], y_ok_ref[:, :-1]) > 0.99999
    assert b.get_af3_dispatch_stats()["declined"] == 0

    # Fail-open checks:
    bad_cases = [
        (SimpleNamespace(_afm_blocks=blocks, _afm_cfg=dict(cfg, op_flags=base_flags | pf_ops.AFM_PF_OP_BOLTZGEN_DOUBLE_GATE)), a_ok, sc_ok, {"pair_bias_in": pair_bias}),
        (SimpleNamespace(_afm_blocks=blocks, _afm_cfg=dict(cfg, op_flags=base_flags | pf_ops.AFM_PF_OP_DIFF_WINDOWED_COND)), a_ok, sc_ok, {"pair_bias_in": pair_bias}),
        (SimpleNamespace(_afm_blocks=blocks, _afm_cfg=dict(cfg, op_flags=base_flags & ~pf_ops.AFM_PF_OP_SINGLE_ADALN)), a_ok, sc_ok, {"pair_bias_in": pair_bias}),
        (SimpleNamespace(_afm_blocks=blocks, _afm_cfg=dict(cfg, norm_kind=pf_ops.AFM_PF_NORM_RMS)), a_ok, sc_ok, {"pair_bias_in": pair_bias}),
        (inst_ok, a_ok, sc_ok, {"pair_bias_in": pair_bias, "is_training": True}),
        (inst_ok, None, sc_ok, {"pair_bias_in": pair_bias}),
        (inst_ok, a_ok.astype(jnp.float32), sc_ok, {"pair_bias_in": pair_bias}),
        (inst_ok, a_ok, sc_ok, {}),
        (inst_ok, a_ok, jnp.zeros((2, l_dim, c_s), jnp.bfloat16), {"pair_bias_in": pair_bias}),
    ]
    for bad_inst, bad_a, bad_sc, bad_kw in bad_cases:
        assert ops["DiffusionTransformer"]("DiffusionTransformer", bad_inst, bad_a, bad_sc, **bad_kw) is None


# ---------------------------------------------------------------------------
# 5. Mission 4: _opm_jax seq_weights broadcast fix (libtpu 0.0.48.1 SIGILL)
# ---------------------------------------------------------------------------


def test_opm_jax_seq_weights_no_broadcast_reshape_and_exact_parity() -> None:
    src_code = "\n".join(
        line.split("#", 1)[0] for line in inspect.getsource(pf_ops._opm_jax).splitlines()
    )
    assert "reshape((-1, 1, 1))" not in src_code
    assert "seq_weights[:, None]" not in src_code
    assert "mm_lr[:, :, None]" not in src_code
    assert 'einsum("s,slc->slc"' in src_code

    rng = np.random.default_rng(5005)
    n_msa, l_dim, c_m, c_opm, c_z = 4, 8, 16, 8, 12
    m = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.3, jnp.float32)
    mm = jnp.ones((n_msa, l_dim), jnp.uint8).at[2, 3].set(0)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-1].set(0)
    sw = jnp.array([1.5, 0.0, 0.8, -0.5], dtype=jnp.float32)
    w = {
        "ln_scale": _ones(rng, c_m),
        "ln_offset": _bias(rng, c_m),
        "left_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.1, jnp.float32),
        "right_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.1, jnp.float32),
        "left_b": _bias(rng, c_opm),
        "right_b": _bias(rng, c_opm),
        "out_w": jnp.asarray(rng.standard_normal((c_z, c_opm * c_opm)) * 0.05, jnp.float32),
        "out_b": _bias(rng, c_z),
    }

    for bias_after_mean in (True, False):
        cfg = {
            "op_flags": (
                (pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN if bias_after_mean else 0)
                | pf_ops.AFM_PF_OP_OPM_HAS_LR_BIAS
                | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS
            ),
            "norm_kind": pf_ops.AFM_PF_NORM_LN,
            "norm_has_offset": True,
            "ln_eps_f32": 1e-5,
            "opm_eps": 1e-3,
        }

        def _ref_opm(mi: Any, swi: Any) -> Any:
            mm_b = (mm > 0).astype(jnp.float32) * (sm[None, :] > 0).astype(jnp.float32)
            sw_2d = swi[:, None].astype(jnp.float32)
            sw_pos = jnp.isfinite(sw_2d) & (sw_2d > 0.0)
            mm_v = (mm_b > 0) & sw_pos
            m_safe = jnp.where(mm_v[:, :, None], mi, 0.0)
            h = pf_ops._apply_norm_jax(jnp, m_safe, w["ln_scale"], w["ln_offset"], pf_ops.AFM_PF_NORM_LN, 1e-5)
            sw_safe = jnp.where(sw_pos, sw_2d, 0.0)
            mm_lr = jnp.where(mm_v, jnp.sqrt(jnp.where(sw_pos, sw_2d, 1.0)), 0.0)
            mm_d = jnp.where(mm_v, sw_safe, 0.0)
            left = pf_ops._linear_jax(jnp, h, w["left_w"], w["left_b"]) * mm_lr[:, :, None]
            right = pf_ops._linear_jax(jnp, h, w["right_w"], w["right_b"]) * mm_lr[:, :, None]
            denom = 1e-3 + jnp.einsum("si,sj->ij", mm_d, mm_v.astype(jnp.float32))
            outer = jnp.einsum("sia,sjb->ijab", left, right).reshape(l_dim, l_dim, c_opm * c_opm)
            if bias_after_mean:
                return pf_ops._linear_jax(jnp, outer / denom[:, :, None], w["out_w"], w["out_b"])
            return pf_ops._linear_jax(jnp, outer, w["out_w"], w["out_b"]) / denom[:, :, None]

        y_new = jax.jit(lambda mi, swi: pf_ops._opm_jax(jnp, mi, mm, swi, w, cfg, seq_mask=sm))(m, sw)
        y_ref = jax.jit(_ref_opm)(m, sw)
        np.testing.assert_allclose(np.asarray(y_new), np.asarray(y_ref), rtol=1e-5, atol=1e-6)

        cot = jnp.asarray(rng.standard_normal(y_ref.shape) * 0.2, jnp.float32)
        gm, gsw = jax.jit(
            jax.grad(lambda mi, swi: jnp.sum(pf_ops._opm_jax(jnp, mi, mm, swi, w, cfg, seq_mask=sm) * cot), argnums=(0, 1))
        )(m, sw)
        assert np.all(np.isfinite(np.asarray(gm)))
        assert np.all(np.isfinite(np.asarray(gsw)))
        assert np.all(np.asarray(gm[1]) == 0.0)
        assert np.all(np.asarray(gm[3]) == 0.0)
        assert float(np.asarray(gsw[1])) == 0.0
        assert float(np.asarray(gsw[3])) == 0.0


# ---------------------------------------------------------------------------
# 6. Pre-GPU audit regression tests (W10-Fix-TPU)
# ---------------------------------------------------------------------------


def test_diffusion_heterogeneous_multiblock_never_drops_blocks_and_validates_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P0] Heterogeneous DiffusionTransformer must run every block 0..N-1 (never drop 1..N-1)."""
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (128 * 1024 * 1024, 256, "v6e"))
    rng = np.random.default_rng(6001)
    b_sz, l_dim, c_s, c_z, h_s, d_s = 2, 12, 64, 32, 4, 16
    blk0 = _make_diffusion_block(rng, c_s=c_s, c_z=c_z, h_s=h_s, d_s=d_s, h_trans=128)
    blk1 = _make_diffusion_block(rng, c_s=c_s, c_z=c_z, h_s=h_s, d_s=d_s, h_trans=192)
    blk2 = _make_diffusion_block(rng, c_s=c_s, c_z=c_z, h_s=h_s, d_s=d_s, h_trans=96)
    blocks = [blk0, blk1, blk2]
    assert not tpu_backend._af3_blocks_scan_compatible(jax, blocks)

    a_in = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.15, jnp.bfloat16)
    s_cond = jnp.asarray(rng.standard_normal((1, l_dim, c_s)) * 0.15, jnp.bfloat16)
    bias_per_blk = jnp.asarray(rng.standard_normal((3, h_s, l_dim, l_dim)) * 0.15, jnp.bfloat16)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-1].set(0)
    flags = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_SINGLE_ADALN
        | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_GO_BIAS
    )
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": flags,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_s": h_s,
        "D_s": d_s,
        "C_s": c_s,
        "trans_factor": 2,
    }
    b = tpu_backend.get_tpu_af2_backend()
    ops = b.get_af3_ops()

    inst = SimpleNamespace(_afm_blocks=blocks, _afm_cfg=cfg)
    y_disp = ops["DiffusionTransformer"](
        "DiffusionTransformer", inst, a_in, s_cond, pair_bias_in=bias_per_blk, seq_mask=sm
    )
    # Manual sequential FP32-carry reference across all 3 blocks with per-block bias.
    a_ref = a_in.astype(jnp.float32)
    for idx, blk in enumerate(blocks):
        a_ref = _af3_pallas.af3_diffusion_block_tpu(
            a_ref, s_cond, blk, cfg, pair_bias_in=bias_per_blk[idx], seq_mask=sm
        )
    a_ref = a_ref.astype(a_in.dtype)
    a_blk0_only = _af3_pallas.af3_diffusion_block_tpu(
        a_in, s_cond, blk0, cfg, pair_bias_in=bias_per_blk[0], seq_mask=sm
    )
    assert y_disp is not None
    np.testing.assert_allclose(np.asarray(y_disp, jnp.float32), np.asarray(a_ref, jnp.float32), atol=0.0)
    assert not np.allclose(np.asarray(y_disp, jnp.float32), np.asarray(a_blk0_only, jnp.float32), atol=1e-3)

    # Single-block dispatch works for len(blocks)==1 with per-block bias slice [0].
    inst_1 = SimpleNamespace(_afm_blocks=[blk0], _afm_cfg=cfg)
    y_1 = ops["DiffusionTransformer"](
        "DiffusionTransformer", inst_1, a_in, s_cond, pair_bias_in=bias_per_blk[:1], seq_mask=sm
    )
    np.testing.assert_allclose(np.asarray(y_1, jnp.float32), np.asarray(a_blk0_only, jnp.float32), atol=0.0)

    # Validation checks EVERY block, not just block 0.
    bad_blk1 = {"single_apb": dict(blk1["single_apb"]), "single_trans": {}}
    inst_bad = SimpleNamespace(_afm_blocks=[blk0, bad_blk1], _afm_cfg=cfg)
    b.reset_af3_dispatch_stats()
    assert (
        ops["DiffusionTransformer"](
            "DiffusionTransformer", inst_bad, a_in, s_cond, pair_bias_in=bias_per_blk[:2], seq_mask=sm
        )
        is None
    )
    assert b.get_af3_dispatch_stats()["declined"] == 1

    # Also validate ln_z_scale / z_proj_w on block 1 when precomputed bias is disabled.
    cfg_raw = dict(cfg, op_flags=flags & ~(pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS | pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS))
    r0 = _make_diffusion_block(rng, c_s=c_s, c_z=c_z, h_s=h_s, d_s=d_s, h_trans=128, precomputed_bias=False)
    r1_bad = _make_diffusion_block(rng, c_s=c_s, c_z=c_z, h_s=h_s, d_s=d_s, h_trans=128, precomputed_bias=True)
    z_in = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.1, jnp.bfloat16)
    assert (
        ops["DiffusionTransformer"](
            "DiffusionTransformer", SimpleNamespace(_afm_blocks=[r0, r1_bad], _afm_cfg=cfg_raw), a_in, s_cond, z_in=z_in
        )
        is None
    )


@pytest.mark.parametrize("b_sz", [1, 5])
def test_diffusion_24block_nan_padded_bias_and_empty_row_value_and_grad(b_sz: int) -> None:
    """[P0] 24-block diffusion B=1/5 with NaNs in padded bias/activations/empty rows matches clean run."""
    rng = np.random.default_rng(6010 + b_sz)
    n_blk, l_dim, c_s, h_s, d_s, h_trans = 24, 12, 64, 4, 16, 128
    blocks = [_make_diffusion_block(rng, c_s=c_s, h_s=h_s, d_s=d_s, h_trans=h_trans) for _ in range(n_blk)]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)

    a_clean = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.15, jnp.bfloat16)
    sc_clean = jnp.asarray(rng.standard_normal((1, l_dim, c_s)) * 0.15, jnp.bfloat16)
    pb_clean = jnp.asarray(rng.standard_normal((n_blk, h_s, l_dim, l_dim)) * 0.15, jnp.bfloat16)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-2:].set(0)
    # Include an empty attention row on valid token 0 as well as padded tokens -2:.
    pm = (sm[:, None] * sm[None, :]).at[0, :].set(0)
    a_clean = a_clean.at[:, -2:, :].set(0.0)
    sc_clean = sc_clean.at[:, -2:, :].set(0.0)
    pb_clean = pb_clean.at[:, :, -2:, :].set(0.0).at[:, :, :, -2:].set(0.0).at[:, :, 0, :].set(0.0)

    a_nan = a_clean.at[:, -2:, :].set(jnp.nan)
    sc_nan = sc_clean.at[:, -2:, :].set(jnp.nan)
    pb_nan = pb_clean.at[:, :, -2:, :].set(jnp.nan).at[:, :, :, -2:].set(jnp.nan).at[:, :, 0, :].set(jnp.nan)
    cot = jnp.asarray(rng.standard_normal((b_sz, l_dim, c_s)) * 0.2, jnp.bfloat16)
    flags = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_SINGLE_ADALN
        | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
        | pf_ops.AFM_PF_OP_SINGLE_GO_BIAS
    )
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": flags,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_s": h_s,
        "D_s": d_s,
        "C_s": c_s,
        "trans_factor": 2,
    }

    for use_pallas in (True, False):
        def _loss(ai: Any, sci: Any, pbi: Any, wi: Any) -> Any:
            yo = _af3_pallas.af3_diffusion_transformer_scan_tpu(
                ai, sci, wi, cfg,
                pair_bias_in=pbi, seq_mask=sm, pair_mask=pm,
                remat_policy="block", use_pallas=use_pallas,
            )
            return jnp.sum(yo.astype(jnp.float32) * cot.astype(jnp.float32))

        vg = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3)))
        val_n, (ga_n, gsc_n, gpb_n, gw_n) = vg(a_nan, sc_nan, pb_nan, stacked)
        val_c, (ga_c, gsc_c, gpb_c, gw_c) = vg(a_clean, sc_clean, pb_clean, stacked)
        assert np.isfinite(float(val_n))
        np.testing.assert_allclose(float(val_n), float(val_c), atol=0.0)
        for gn, gc in ((ga_n, ga_c), (gsc_n, gsc_c), (gpb_n, gpb_c)):
            assert np.all(np.isfinite(np.asarray(gn, jnp.float32)))
            np.testing.assert_allclose(np.asarray(gn, jnp.float32), np.asarray(gc, jnp.float32), atol=0.0)
        for ln, lc in zip(jax.tree_util.tree_leaves(gw_n), jax.tree_util.tree_leaves(gw_c)):
            assert np.all(np.isfinite(np.asarray(ln, jnp.float32)))
            np.testing.assert_allclose(np.asarray(ln, jnp.float32), np.asarray(lc, jnp.float32), atol=0.0)
        assert np.all(np.asarray(ga_n[:, -2:], jnp.float32) == 0.0)
        assert np.all(np.asarray(gsc_n[:, -2:], jnp.float32) == 0.0)
        assert np.all(np.asarray(gpb_n[:, :, -2:, :], jnp.float32) == 0.0)
        assert np.all(np.asarray(gpb_n[:, :, :, -2:], jnp.float32) == 0.0)
        assert np.all(np.asarray(gpb_n[:, :, 0, :], jnp.float32) == 0.0)


@pytest.mark.parametrize("use_pallas", [True, False])
def test_msa_4block_nan_padded_pairs_value_and_grad_matches_clean(use_pallas: bool) -> None:
    """[P0] 4-block MSA with NaNs in padded pairs & MSA rows produces finite outputs/grads matching clean run."""
    rng = np.random.default_rng(6020 + int(use_pallas))
    n_msa, l_dim, c_m, c_z, c_opm = 3, 16, 32, 32, 16
    h_m, d_m, h_m_trans = 4, 8, 64
    h_tri, d_tri, h_trans = 4, 8, 64
    blocks = [
        _make_msa_block(
            rng, c_m=c_m, c_z=c_z, c_opm=c_opm, h_m=h_m, d_m=d_m, h_m_trans=h_m_trans,
            h_tri=h_tri, d_tri=d_tri, h_trans=h_trans,
        )
        for _ in range(4)
    ]
    stacked = _af3_pallas.stack_af3_block_weights(blocks)
    sm = jnp.ones((l_dim,), jnp.uint8).at[-2:].set(0)
    pm = (sm[:, None] * sm[None, :]).at[1, 2].set(0)
    mm = jnp.ones((n_msa, l_dim), jnp.uint8).at[-1, :].set(0).at[:, -2:].set(0)
    sw = jnp.array([1.2, 0.7, 0.0], dtype=jnp.float32)

    m_clean = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.12, jnp.bfloat16)
    z_clean = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.12, jnp.bfloat16)
    m_clean = jnp.where(mm[:, :, None] > 0, m_clean, 0.0)
    z_clean = jnp.where(pm[:, :, None] > 0, z_clean, 0.0)
    m_nan = jnp.where(mm[:, :, None] > 0, m_clean, jnp.nan)
    z_nan = jnp.where(pm[:, :, None] > 0, z_clean, jnp.nan)
    cot_m = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.bfloat16)
    cot_z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.bfloat16)

    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU | pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "opm_eps": 1e-3,
        "attn_mask_bias": -1e9,
        "H_m": h_m,
        "D_m": d_m,
        "H_tri": h_tri,
        "D_tri": d_tri,
        "C_m": c_m,
        "C_z": c_z,
        "C_z_mid": c_z,
        "trans_factor": 2,
    }

    def _loss(mi: Any, zi: Any, swi: Any, wi: Any) -> Any:
        mo, zo = _af3_pallas.af3_msa_module_scan_tpu(
            mi, zi, wi, cfg,
            seq_mask=sm, msa_mask=mm, pair_mask=pm, seq_weights=swi,
            remat_policy="block", use_pallas=use_pallas, interpret=True,
        )
        return jnp.sum(mo.astype(jnp.float32) * cot_m.astype(jnp.float32)) + jnp.sum(
            zo.astype(jnp.float32) * cot_z.astype(jnp.float32)
        )

    vg = jax.jit(jax.value_and_grad(_loss, argnums=(0, 1, 2, 3)))
    val_n, (gm_n, gz_n, gsw_n, gw_n) = vg(m_nan, z_nan, sw, stacked)
    val_c, (gm_c, gz_c, gsw_c, gw_c) = vg(m_clean, z_clean, sw, stacked)
    assert np.isfinite(float(val_n))
    np.testing.assert_allclose(float(val_n), float(val_c), atol=0.0)
    for gn, gc in ((gm_n, gm_c), (gz_n, gz_c), (gsw_n, gsw_c)):
        assert np.all(np.isfinite(np.asarray(gn, jnp.float32)))
        np.testing.assert_allclose(np.asarray(gn, jnp.float32), np.asarray(gc, jnp.float32), atol=0.0)
    for ln, lc in zip(jax.tree_util.tree_leaves(gw_n), jax.tree_util.tree_leaves(gw_c)):
        assert np.all(np.isfinite(np.asarray(ln, jnp.float32)))
        np.testing.assert_allclose(np.asarray(ln, jnp.float32), np.asarray(lc, jnp.float32), atol=0.0)
    assert np.all(np.asarray(gz_n[-2:, :], jnp.float32) == 0.0)
    assert np.all(np.asarray(gz_n[:, -2:], jnp.float32) == 0.0)
    assert float(np.asarray(gz_n[1, 2, 0], jnp.float32)) == 0.0
    assert np.all(np.asarray(gm_n[-1], jnp.float32) == 0.0)
    assert float(np.asarray(gsw_n[-1], jnp.float32)) == 0.0

    # Also verify direct _trimul_jax with NaNs in masked pairs.
    tm_w = blocks[0]["tm_out"]
    tm_vg = jax.jit(jax.value_and_grad(lambda zi: jnp.sum(pf_ops._trimul_jax(jax, jnp, zi, pm, tm_w, cfg, outgoing=True) * cot_z.astype(jnp.float32))))
    tv_n, tgz_n = tm_vg(z_nan)
    tv_c, tgz_c = tm_vg(z_clean)
    assert np.isfinite(float(tv_n))
    np.testing.assert_allclose(float(tv_n), float(tv_c), atol=0.0)
    assert np.all(np.isfinite(np.asarray(tgz_n)))
    np.testing.assert_allclose(np.asarray(tgz_n), np.asarray(tgz_c), atol=0.0)


@pytest.mark.parametrize("excluded_weight", [0.0, -0.5, float("nan")])
def test_opm_excluded_seq_weights_exact_zero_grad_and_no_singleton_broadcasts(
    excluded_weight: float,
) -> None:
    """[P1/P2] _opm_jax, _af3_dispatch_opm, and af3_msa_opm_bf16 exclude <=0/NaN rows & avoid singleton broadcasts."""
    for fn in (pf_ops._opm_jax, _af3_pallas.af3_msa_opm_bf16, tpu_backend._af3_dispatch_opm):
        src_code = "\n".join(
            line.split("#", 1)[0] for line in inspect.getsource(fn).splitlines()
        )
        assert "[:, None]" not in src_code, fn.__name__
        assert "[None, :]" not in src_code, fn.__name__
        assert "[:, :, None]" not in src_code, fn.__name__
        assert "reshape((-1, 1, 1))" not in src_code, fn.__name__

    rng = np.random.default_rng(6030)
    l_dim, c_m, c_opm, c_z = 8, 16, 8, 12
    m0 = jnp.asarray(rng.standard_normal((1, l_dim, c_m)) * 0.25, jnp.float32)
    m_two = jnp.concatenate([m0, jnp.full((1, l_dim, c_m), jnp.nan, jnp.float32)], axis=0)
    sw_two = jnp.array([1.0, excluded_weight], dtype=jnp.float32)
    sw_one = jnp.array([1.0], dtype=jnp.float32)
    w = {
        "ln_scale": _ones(rng, c_m),
        "ln_offset": _bias(rng, c_m),
        "left_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.1, jnp.float32),
        "right_w": jnp.asarray(rng.standard_normal((c_opm, c_m)) * 0.1, jnp.float32),
        "out_w": jnp.asarray(rng.standard_normal((c_z, c_opm * c_opm)) * 0.05, jnp.float32),
        "out_b": _bias(rng, c_z),
    }
    cfg = {
        "op_flags": pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": True,
        "ln_eps_f32": 1e-5,
        "opm_eps": 1e-3,
    }
    cot = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.float32)

    y_two = jax.jit(lambda mi, swi: pf_ops._opm_jax(jnp, mi, None, swi, w, cfg))(m_two, sw_two)
    y_one = jax.jit(lambda mi, swi: pf_ops._opm_jax(jnp, mi, None, swi, w, cfg))(m0, sw_one)
    np.testing.assert_allclose(np.asarray(y_two), np.asarray(y_one), rtol=1e-6, atol=1e-6)

    gm, gsw = jax.jit(
        jax.grad(lambda mi, swi: jnp.sum(pf_ops._opm_jax(jnp, mi, None, swi, w, cfg) * cot), argnums=(0, 1))
    )(m_two, sw_two)
    assert np.all(np.isfinite(np.asarray(gm)))
    assert np.all(np.isfinite(np.asarray(gsw)))
    assert np.all(np.asarray(gm[1]) == 0.0)
    assert float(np.asarray(gsw[1])) == 0.0

    # Verify _af3_dispatch_opm matches _opm_jax on excluded row as well.
    from ariax_formers.tpu import _pallas_tpu_ops

    z0 = jnp.zeros((l_dim, l_dim, c_z), jnp.bfloat16)
    yd, gsw_d = jax.jit(
        jax.value_and_grad(
            lambda swi: jnp.sum(
                tpu_backend._af3_dispatch_opm(
                    jnp, pf_ops, _pallas_tpu_ops, m_two.astype(jnp.bfloat16), z0,
                    None, swi, None, w, cfg, n_msa=2,
                )[0].astype(jnp.float32) * cot
            )
        )
    )(sw_two)
    assert np.isfinite(float(yd))
    assert np.isfinite(float(gsw_d[0]))
    assert float(np.asarray(gsw_d[1])) == 0.0


@pytest.mark.parametrize("chunk_size", [None, 2])
def test_af3_msa_pwa_global_col_mask_and_gate_bias_parity(chunk_size: int | None) -> None:
    """[P1] PWA masks globally absent MSA columns before softmax and supports learned gate bias g_b."""
    rng = np.random.default_rng(6040 + (chunk_size or 0))
    n_msa, l_dim, c_m, c_z, h_m, d_m = 4, 10, 32, 24, 4, 8
    bw = _make_msa_block(rng, c_m=c_m, c_z=c_z, h_m=h_m, d_m=d_m)
    pw = bw["msa_pwa"]
    pw["g_b"] = _bias(rng, h_m * d_m, scale=0.4)

    # Columns 3 and 7 are globally absent across ALL MSA rows, while seq_mask stays 1!
    mm = jnp.ones((n_msa, l_dim), jnp.uint8).at[:, 3].set(0).at[:, 7].set(0).at[2, 1].set(0)
    sm = jnp.ones((l_dim,), jnp.uint8)
    m_clean = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.float32)
    z_clean = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.2, jnp.float32)
    m_nan = jnp.where(mm[:, :, None] > 0, m_clean, jnp.nan)
    col_keep = jnp.any(mm > 0, axis=0)
    z_nan = jnp.where((col_keep[:, None] & col_keep[None, :])[:, :, None], z_clean, jnp.nan)
    cot = jnp.asarray(rng.standard_normal((n_msa, l_dim, c_m)) * 0.2, jnp.float32)
    cfg = {
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_m": h_m,
        "D_m": d_m,
    }

    # Explicit valid-columns-only manual reference (never sees cols 3 or 7!).
    keep_idx = np.where(np.asarray(col_keep))[0]
    m_sub = m_clean[:, keep_idx, :]
    z_sub = z_clean[keep_idx][:, keep_idx, :]
    mm_sub = mm[:, keep_idx]
    mn_sub = pf_ops._apply_norm_jax(jnp, jnp.where(mm_sub[:, :, None] > 0, m_sub, 0.0), pw["ln_m_scale"], None, pf_ops.AFM_PF_NORM_LN, 1e-5)
    zn_sub = pf_ops._apply_norm_jax(jnp, z_sub, pw["ln_z_scale"], None, pf_ops.AFM_PF_NORM_LN, 1e-5)
    b_sub = jnp.transpose(pf_ops._linear_jax(jnp, zn_sub, pw["z_proj_w"]), (2, 0, 1))
    attn_sub = jax.nn.softmax(b_sub, axis=-1)
    v_sub = jnp.where(mm_sub[:, :, None] > 0, pf_ops._linear_jax(jnp, mn_sub, pw["v_w"]), 0.0).reshape(n_msa, len(keep_idx), h_m, d_m)
    g_sub = jnp.where(mm_sub[:, :, None] > 0, jax.nn.sigmoid(pf_ops._linear_jax(jnp, mn_sub, pw["g_w"], pw["g_b"])), 0.0).reshape(n_msa, len(keep_idx), h_m, d_m)
    ctx_sub = jnp.einsum("hij,sjhd->sihd", attn_sub, v_sub) * g_sub
    out_sub = jnp.where(mm_sub[:, :, None] > 0, pf_ops._linear_jax(jnp, ctx_sub.reshape(n_msa, len(keep_idx), h_m * d_m), pw["o_w"], pw["o_b"]), 0.0)

    def _pwa_tpu(mi: Any, zi: Any) -> Any:
        return _af3_pallas.af3_msa_pair_weighted_averaging_bf16(
            mi, zi, pw["ln_m_scale"], pw["ln_z_scale"],
            pw["z_proj_w"].T, pw["v_w"].T, pw["g_w"].T, pw["o_w"].T,
            g_b=pw["g_b"], o_b=pw["o_b"], seq_mask=sm, msa_mask=mm,
            h_m=h_m, d_m=d_m, residual_add=False, chunk_size=chunk_size,
        )

    def _pwa_ref(mi: Any, zi: Any) -> Any:
        return pf_ops._msa_pwa_jax(jax, jnp, mi, zi, sm, pw, cfg, msa_mask=mm)

    y_tpu = jax.jit(_pwa_tpu)(m_nan, z_nan)
    y_ref = jax.jit(_pwa_ref)(m_nan, z_nan)
    np.testing.assert_allclose(np.asarray(y_tpu)[:, keep_idx, :], np.asarray(out_sub), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(y_ref)[:, keep_idx, :], np.asarray(out_sub), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(y_tpu), np.asarray(y_ref), rtol=1e-5, atol=1e-5)

    # Confirm g_b materially changes output compared to g_b=None.
    y_no_gb = _af3_pallas.af3_msa_pair_weighted_averaging_bf16(
        m_nan, z_nan, pw["ln_m_scale"], pw["ln_z_scale"],
        pw["z_proj_w"].T, pw["v_w"].T, pw["g_w"].T, pw["o_w"].T,
        g_b=None, o_b=pw["o_b"], seq_mask=sm, msa_mask=mm,
        h_m=h_m, d_m=d_m, residual_add=False, chunk_size=chunk_size,
    )
    assert not np.allclose(np.asarray(y_tpu)[:, keep_idx, :], np.asarray(y_no_gb)[:, keep_idx, :], atol=1e-4)

    # Exact arg0 gradient parity & strict zero gradient on globally absent columns.
    gm_tpu, gz_tpu = jax.jit(jax.grad(lambda mi, zi: jnp.sum(_pwa_tpu(mi, zi) * cot), argnums=(0, 1)))(m_nan, z_nan)
    gm_ref, gz_ref = jax.jit(jax.grad(lambda mi, zi: jnp.sum(_pwa_ref(mi, zi) * cot), argnums=(0, 1)))(m_nan, z_nan)
    assert np.all(np.isfinite(np.asarray(gm_tpu))) and np.all(np.isfinite(np.asarray(gz_tpu)))
    np.testing.assert_allclose(np.asarray(gm_tpu), np.asarray(gm_ref), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gz_tpu), np.asarray(gz_ref), rtol=1e-5, atol=1e-5)
    assert np.all(np.asarray(gm_tpu[:, [3, 7], :]) == 0.0)
    assert np.all(np.asarray(gz_tpu[[3, 7], :, :]) == 0.0)
    assert np.all(np.asarray(gz_tpu[:, [3, 7], :]) == 0.0)


def test_backend_scan_defaults_enable_remat_traced_is_training_and_accurate_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[P1/P2] Backend scans default is_inference=False, decline traced is_training, and record declined on TriAttn fallback."""
    monkeypatch.setattr(_accel_tpu, "is_tpu_backend", lambda: True)
    monkeypatch.setattr(_pallas_tpu, "_get_tpu_hw", lambda: (128 * 1024 * 1024, 256, "v6e"))
    rng = np.random.default_rng(6050)
    b = tpu_backend.get_tpu_af2_backend()
    ops = b.get_af3_ops()

    # 1) Default is_inference=False passed to all 3 backend scan routes.
    seen_inf: dict[str, Any] = {}
    pf_blocks = [_make_pair_block(rng, c_z=128, h_tri=4, d_tri=32, h_trans=256) for _ in range(2)]
    pf_cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": pf_ops.AFM_PF_OP_TRANS_SWIGLU,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_tri": 4, "D_tri": 32, "C_z": 128, "C_z_mid": 128, "trans_factor": 2,
    }
    msa_blocks = [_make_msa_block(rng, c_m=64, c_z=128, c_opm=32, h_m=4, d_m=16, h_m_trans=128, h_tri=4, d_tri=32, h_trans=256) for _ in range(2)]
    msa_cfg = dict(pf_cfg, C_m=64, H_m=4, D_m=16)
    diff_blocks = [_make_diffusion_block(rng, c_s=64, h_s=4, d_s=16, h_trans=128) for _ in range(24)]
    diff_cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": (
            pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_ADALN
            | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
            | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
            | pf_ops.AFM_PF_OP_SINGLE_GO_BIAS
        ),
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_s": 4, "D_s": 16, "C_s": 64, "trans_factor": 2,
    }

    monkeypatch.setattr(
        _af3_pallas,
        "af3_pairformer_scan_tpu",
        lambda si, zi, st, c, **kw: (seen_inf.__setitem__("pf", kw.get("is_inference")), (si, zi))[1],
    )
    monkeypatch.setattr(
        _af3_pallas,
        "af3_msa_module_scan_tpu",
        lambda mi, zi, st, c, **kw: (seen_inf.__setitem__("msa", kw.get("is_inference")), (mi, zi))[1],
    )
    monkeypatch.setattr(
        _af3_pallas,
        "af3_diffusion_transformer_scan_tpu",
        lambda ai, sci, st, c, **kw: (seen_inf.__setitem__("diff", kw.get("is_inference")), ai)[1],
    )

    z256 = jnp.zeros((256, 256, 128), jnp.bfloat16)
    m4 = jnp.zeros((4, 256, 64), jnp.bfloat16)
    a1 = jnp.zeros((1, 16, 64), jnp.bfloat16)
    sc1 = jnp.zeros((1, 16, 64), jnp.bfloat16)
    pb1 = jnp.zeros((4, 16, 16), jnp.bfloat16)

    ops["PairformerStack"]("PairformerStack", SimpleNamespace(_afm_blocks=pf_blocks, _afm_cfg=pf_cfg), None, z256)
    ops["MsaModule"]("MsaModule", SimpleNamespace(_afm_blocks=msa_blocks, _afm_cfg=msa_cfg), m4, z256)
    ops["DiffusionTransformer"]("DiffusionTransformer", SimpleNamespace(_afm_blocks=diff_blocks, _afm_cfg=diff_cfg), a1, sc1, pair_bias_in=pb1)
    assert seen_inf == {"pf": False, "msa": False, "diff": False}

    # 2) Accurate dispatch stats when TriAttn falls back (traced dynamic pair_mask & dead row mask).
    b.reset_af3_dispatch_stats()

    @jax.jit
    def _jit_traced_mask(zi: Any, pmi: Any) -> Any:
        res = ops["PairformerStack"](
            "PairformerStack",
            SimpleNamespace(_afm_blocks=pf_blocks, _afm_cfg=pf_cfg),
            None, zi, pair_mask=pmi,
        )
        assert res is not None
        return res[1]

    _jit_traced_mask(z256, jnp.ones((256, 256), jnp.uint8))
    assert b.get_af3_dispatch_stats() == {
        "triattn": 0,
        "trimul": 4,
        "pair_transition_swiglu": 2,
        "opm": 0,
        "declined": 4,
    }

    b.reset_af3_dispatch_stats()
    dead_pm = jnp.ones((256, 256), jnp.uint8).at[0, :].set(0)
    ops["MsaModule"](
        "MsaModule",
        SimpleNamespace(_afm_blocks=msa_blocks, _afm_cfg=msa_cfg),
        m4, z256, pair_mask=dead_pm,
    )
    # start orientation has dead row -> declined (2), end orientation valid -> triattn (2).
    assert b.get_af3_dispatch_stats() == {
        "triattn": 2,
        "trimul": 4,
        "pair_transition_swiglu": 2,
        "opm": 2,
        "declined": 2,
    }

    # 3) Traced dynamic is_training / is_inference inside jax.jit declines cleanly (no TracerBoolConversionError).
    b.reset_af3_dispatch_stats()

    @jax.jit
    def _jit_traced_is_training(zi: Any, flag: Any) -> None:
        assert (
            ops["PairformerStack"](
                "PairformerStack",
                SimpleNamespace(_afm_blocks=pf_blocks, _afm_cfg=pf_cfg),
                None, zi, is_training=flag,
            )
            is None
        )
        assert (
            ops["DiffusionTransformer"](
                "DiffusionTransformer",
                SimpleNamespace(_afm_blocks=diff_blocks, _afm_cfg=diff_cfg),
                a1, sc1, pair_bias_in=pb1, is_training=flag,
            )
            is None
        )
        assert (
            ops["MsaModule"](
                "MsaModule",
                SimpleNamespace(_afm_blocks=msa_blocks, _afm_cfg=msa_cfg),
                m4, zi, is_inference=flag,
            )
            is None
        )

    _jit_traced_is_training(z256, jnp.array(False))
    assert b.get_af3_dispatch_stats()["declined"] == 3
    assert (
        ops["PairformerStack"](
            "PairformerStack",
            SimpleNamespace(_afm_blocks=pf_blocks, _afm_cfg=pf_cfg),
            None, z256, is_training=1,
        )
        is None
    )


def test_triattn_jax_large_l_chunks_with_scan_and_checkpoint() -> None:
    """[P2] _triattn_jax chunks outer rows with lax.scan + checkpoint for L > 128."""
    rng = np.random.default_rng(6060)
    l_dim, c_z, h_tri, d_tri = 136, 16, 2, 8
    hd = h_tri * d_tri
    w = _make_pair_block(rng, c_z=c_z, h_tri=h_tri, d_tri=d_tri, h_trans=32)["ta_start"]
    z = jnp.asarray(rng.standard_normal((l_dim, l_dim, c_z)) * 0.1, jnp.float32)
    pm = jnp.ones((l_dim, l_dim), jnp.uint8).at[-1, :].set(0).at[:, -1].set(0)
    cfg = {
        "op_flags": 0,
        "norm_kind": pf_ops.AFM_PF_NORM_LN,
        "norm_has_offset": False,
        "ln_eps_f32": 1e-5,
        "attn_mask_bias": -1e9,
        "H_tri": h_tri,
        "D_tri": d_tri,
    }
    jp = str(jax.make_jaxpr(lambda zi: pf_ops._triattn_jax(jax, jnp, zi, pm, w, cfg, ending=False))(z))
    assert "scan[" in jp
    assert "remat" in jp or "checkpoint" in jp

    # Compare against unchunked direct formula on valid slice.
    h = pf_ops._apply_norm_jax(jnp, z, w["ln_scale"], None, pf_ops.AFM_PF_NORM_LN, 1e-5)
    q = pf_ops._linear_jax(jnp, h, w["q_w"]).reshape(l_dim, l_dim, h_tri, d_tri)
    k = pf_ops._linear_jax(jnp, h, w["k_w"]).reshape(l_dim, l_dim, h_tri, d_tri)
    v = pf_ops._linear_jax(jnp, h, w["v_w"]).reshape(l_dim, l_dim, h_tri, d_tri)
    g = jax.nn.sigmoid(pf_ops._linear_jax(jnp, h, w["g_w"])).reshape(l_dim, l_dim, h_tri, d_tri)
    b_h = jnp.transpose(pf_ops._linear_jax(jnp, h, w["b_w"]), (2, 0, 1))
    # Verify chunked output agrees on rows 0..3 against manual dense rows 0..3.
    logits_r = jnp.einsum("ijhd,ikhd->ihjk", q[:4], k[:4]) * (1.0 / np.sqrt(d_tri)) + b_h[None]
    logits_r = logits_r + (1.0 - (pm[:4] > 0).astype(jnp.float32)[:, None, None, :]) * (-1e9)
    ctx_r = jnp.einsum("ihjk,ikhd->ijhd", jax.nn.softmax(logits_r, axis=-1), v[:4]) * g[:4]
    y_r = pf_ops._linear_jax(jnp, ctx_r.reshape(4, l_dim, hd), w["o_w"])
    y_chunked = jax.jit(lambda zi: pf_ops._triattn_jax(jax, jnp, zi, pm, w, cfg, ending=False))(z)
    np.testing.assert_allclose(np.asarray(y_chunked[:4]), np.asarray(y_r), rtol=1e-5, atol=1e-5)
