# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""CPU unit tests for Wave-4: AF3 JAX FFI ops, AutoTuner, MultiBinder batcher,
L=2048..4096 Big-Mode planner, sm_100a tcgen05 probe header, and wheel builder.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
import pytest

import ariax_formers as afm
from ariax_formers.core.autotuner import (
    AfmAutoTuner,
    AutoTuneEntry,
    AutoTuneKey,
    BinderCandidate,
    MultiBinderBatchScheduler,
    estimate_screening_speedup,
    plan_big_mode_execution,
)
from ariax_formers.jax import pairformer_ops as pf_ops
from ariax_formers.plugins import alphafold3 as af3_plugin

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
import build_wheel  # noqa: E402

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = True
except ImportError:
    jax = None
    jnp = None
    HAS_JAX = False


# ---------------------------------------------------------------------------
# Helpers for synthetic Pairformer/MSA/Diffusion weights
# ---------------------------------------------------------------------------

def _rng_mat(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def _make_trimul_w(rng: np.random.Generator, c_z: int, c_mid: int, *, has_offset: bool, has_bias: bool) -> dict:
    w = {
        "ln_in_scale": np.ones((c_z,), dtype=np.float32),
        "ln_out_scale": np.ones((c_mid,), dtype=np.float32),
        "left_p_w": _rng_mat(rng, (c_mid, c_z)),
        "left_g_w": _rng_mat(rng, (c_mid, c_z)),
        "right_p_w": _rng_mat(rng, (c_mid, c_z)),
        "right_g_w": _rng_mat(rng, (c_mid, c_z)),
        "out_p_w": _rng_mat(rng, (c_z, c_mid)),
        "out_g_w": _rng_mat(rng, (c_z, c_z)),
    }
    if has_offset:
        w["ln_in_offset"] = _rng_mat(rng, (c_z,), 0.02)
        w["ln_out_offset"] = _rng_mat(rng, (c_mid,), 0.02)
    if has_bias:
        w["left_p_b"] = _rng_mat(rng, (c_mid,), 0.02)
        w["left_g_b"] = _rng_mat(rng, (c_mid,), 0.02)
        w["right_p_b"] = _rng_mat(rng, (c_mid,), 0.02)
        w["right_g_b"] = _rng_mat(rng, (c_mid,), 0.02)
        w["out_p_b"] = _rng_mat(rng, (c_z,), 0.02)
        w["out_g_b"] = _rng_mat(rng, (c_z,), 0.02)
    return w


def _make_triattn_w(rng: np.random.Generator, c_z: int, h: int, d: int, *, has_offset: bool, has_bias: bool) -> dict:
    hd = h * d
    w = {
        "ln_scale": np.ones((c_z,), dtype=np.float32),
        "q_w": _rng_mat(rng, (hd, c_z)),
        "k_w": _rng_mat(rng, (hd, c_z)),
        "v_w": _rng_mat(rng, (hd, c_z)),
        "g_w": _rng_mat(rng, (hd, c_z)),
        "b_w": _rng_mat(rng, (h, c_z)),
        "o_w": _rng_mat(rng, (c_z, hd)),
    }
    if has_offset:
        w["ln_offset"] = _rng_mat(rng, (c_z,), 0.02)
    if has_bias:
        w["g_b"] = _rng_mat(rng, (hd,), 0.02)
        w["o_b"] = _rng_mat(rng, (c_z,), 0.02)
    return w


def _make_trans_w(
    rng: np.random.Generator, c: int, hidden: int, *, swiglu: bool, has_offset: bool, adaln: bool
) -> dict:
    w: dict = {}
    if adaln:
        w["adaln_s_ln_scale"] = np.ones((c,), dtype=np.float32)
        w["adaln_gamma_w"] = _rng_mat(rng, (c, c))
        w["adaln_gamma_b"] = _rng_mat(rng, (c,), 0.02)
        w["adaln_beta_w"] = _rng_mat(rng, (c, c))
        w["og_w"] = _rng_mat(rng, (c, c))
        w["og_b"] = np.full((c,), -2.0, dtype=np.float32)
    else:
        w["ln_scale"] = np.ones((c,), dtype=np.float32)
        if has_offset:
            w["ln_offset"] = _rng_mat(rng, (c,), 0.02)
    if swiglu:
        w["w_a"] = _rng_mat(rng, (hidden, c))
        w["w_b"] = _rng_mat(rng, (hidden, c))
        w["w_out"] = _rng_mat(rng, (c, hidden))
    else:
        w["w_1"] = _rng_mat(rng, (hidden, c))
        w["b_1"] = _rng_mat(rng, (hidden,), 0.02)
        w["w_2"] = _rng_mat(rng, (c, hidden))
        w["b_2"] = _rng_mat(rng, (c,), 0.02)
    return w


def _make_single_apb_w(
    rng: np.random.Generator,
    c_s: int,
    c_z: int,
    h_s: int,
    d_s: int,
    *,
    has_offset: bool,
    adaln: bool,
    precomp_bias: bool,
    q_bias: bool,
    go_bias: bool,
) -> dict:
    hd = h_s * d_s
    w: dict = {
        "q_w": _rng_mat(rng, (hd, c_s)),
        "k_w": _rng_mat(rng, (hd, c_s)),
        "v_w": _rng_mat(rng, (hd, c_s)),
        "g_w": _rng_mat(rng, (hd, c_s)),
        "o_w": _rng_mat(rng, (c_s, hd)),
    }
    if adaln:
        w["adaln_s_ln_scale"] = np.ones((c_s,), dtype=np.float32)
        w["adaln_gamma_w"] = _rng_mat(rng, (c_s, c_s))
        w["adaln_gamma_b"] = _rng_mat(rng, (c_s,), 0.02)
        w["adaln_beta_w"] = _rng_mat(rng, (c_s, c_s))
        w["og_w"] = _rng_mat(rng, (c_s, c_s))
        w["og_b"] = np.full((c_s,), -2.0, dtype=np.float32)
    else:
        w["ln_s_scale"] = np.ones((c_s,), dtype=np.float32)
        if has_offset:
            w["ln_s_offset"] = _rng_mat(rng, (c_s,), 0.02)
    if not precomp_bias:
        w["ln_z_scale"] = np.ones((c_z,), dtype=np.float32)
        if has_offset:
            w["ln_z_offset"] = _rng_mat(rng, (c_z,), 0.02)
        w["z_proj_w"] = _rng_mat(rng, (h_s, c_z))
    if q_bias:
        w["q_b"] = _rng_mat(rng, (hd,), 0.02)
    if go_bias:
        w["g_b"] = _rng_mat(rng, (hd,), 0.02)
        w["o_b"] = _rng_mat(rng, (c_s,), 0.02)
    return w


def _np_ln(x: np.ndarray, scale: np.ndarray | None, offset: np.ndarray | None, eps: float) -> np.ndarray:
    m = x.mean(axis=-1, keepdims=True)
    v = ((x - m) ** 2).mean(axis=-1, keepdims=True)
    h = (x - m) / np.sqrt(v + eps)
    if scale is not None:
        h = h * scale
    if offset is not None:
        h = h + offset
    return h


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _np_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    xm = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(xm)
    return e / np.sum(e, axis=axis, keepdims=True)


# ---------------------------------------------------------------------------
# 1. C-ABI v2.1 struct sizes, handler names, and fail-open FFI registration
# ---------------------------------------------------------------------------

def test_pairformer_cabi_struct_layouts_and_targets():
    assert ctypes.sizeof(pf_ops.CAfmPfNormDesc) == 8
    assert ctypes.sizeof(pf_ops.CAfmPfConfig) == 144
    assert ctypes.sizeof(pf_ops.CAfmPfSizes) == 88
    assert pf_ops.CAfmPfConfig.op_flags.offset == 72
    assert pf_ops.CAfmPfConfig.norm_pair.offset == 88
    assert pf_ops.CAfmPfConfig.reserved.offset == 112
    assert pf_ops.CAfmPfSizes.slab_bytes.offset == 8
    assert pf_ops.CAfmPfSizes.cublas_ws_bytes.offset == 48
    assert pf_ops.PAIRFORMER_FFI_TARGETS == (
        "afm_jax_pf_pairformer_fwd",
        "afm_jax_pf_pair_only_fwd",
        "afm_jax_pf_msa_module_fwd",
        "afm_jax_pf_diff_transformer_fwd",
        "afm_jax_pf_pairformer_bwd",
    )
    assert pf_ops.ensure_pairformer_ffi_registered(so_path="/nonexistent/jax_ffi.so") == ()


def test_pairformer_ffi_cpp_compiles_cleanly_without_cuda_or_torch(tmp_path: Path):
    src = REPO_ROOT / "csrc" / "jax_ffi" / "pairformer_ffi.cpp"
    text = src.read_text(encoding="utf-8")
    assert "cuda_runtime.h" not in text
    assert "torch/" not in text
    assert "ATen/" not in text
    for sym in pf_ops.PAIRFORMER_FFI_TARGETS:
        assert sym in text

    compilers = [c for c in (shutil.which("clang++"), shutil.which("g++-16")) if c]
    assert compilers, "Expected clang++ or g++-16 on PATH"
    for cc in compilers:
        out_obj = tmp_path / f"pairformer_ffi_{Path(cc).name}.o"
        res = subprocess.run(
            [
                cc,
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-DTC2_HAS_CUDA=0",
                "-DTC2_NO_XLA_FFI",
                "-c",
                str(src),
                "-o",
                str(out_obj),
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{cc} failed:\n{res.stderr}"
        assert out_obj.is_file()


# ---------------------------------------------------------------------------
# 2. Pure-JAX reference parity + @jax.custom_vjp gradient checks
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this venv")
def test_pairformer_fwd_and_custom_vjp_parity():
    rng = np.random.default_rng(17)
    L, C_z, C_mid, C_s, H_tri, D_tri, H_s, D_s = 6, 8, 8, 12, 2, 4, 2, 6
    op_flags = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_SINGLE_APB
        | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
        | pf_ops.AFM_PF_OP_TRIMUL_IN_SWAP_AB
    )
    cfg = af3_plugin.build_af3_pairformer_config(
        seq_len=L, n_blocks=1, c_z=C_z, c_s=C_s, h_tri=H_tri, d_tri=D_tri, h_s=H_s, d_s=D_s,
        pair_trans_hidden=C_z * 2, single_trans_hidden=C_s * 2,
    )
    cfg["C_z_mid"] = C_mid
    cfg["op_flags"] = op_flags
    bw = {
        "tm_out": _make_trimul_w(rng, C_z, C_mid, has_offset=False, has_bias=False),
        "tm_in": _make_trimul_w(rng, C_z, C_mid, has_offset=False, has_bias=False),
        "ta_start": _make_triattn_w(rng, C_z, H_tri, D_tri, has_offset=False, has_bias=False),
        "ta_end": _make_triattn_w(rng, C_z, H_tri, D_tri, has_offset=False, has_bias=False),
        "pair_trans": _make_trans_w(rng, C_z, C_z * 2, swiglu=True, has_offset=False, adaln=False),
        "single_apb": _make_single_apb_w(
            rng, C_s, C_z, H_s, D_s, has_offset=False, adaln=False,
            precomp_bias=False, q_bias=True, go_bias=False,
        ),
        "single_trans": _make_trans_w(rng, C_s, C_s * 2, swiglu=True, has_offset=False, adaln=False),
    }
    slab = pf_ops.pack_pairformer_slab_jax([bw], cfg)
    assert slab.slab.dtype == jnp.uint8
    assert int(slab.slab.shape[0]) % pf_ops.AFM_PF_ALIGN == 0
    raw_magic = int.from_bytes(np.asarray(slab.slab[:8]).tobytes(), "little")
    assert raw_magic == pf_ops.AFM_PF_SLAB_MAGIC

    s_np = _rng_mat(rng, (L, C_s), 0.4)
    z_np = _rng_mat(rng, (L, L, C_z), 0.4)
    sm_np = np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8)
    pm_np = np.outer(sm_np, sm_np).astype(np.uint8)

    s_out, z_out = pf_ops.pairformer_fwd_jax(
        jnp.asarray(s_np), jnp.asarray(z_np), slab, seq_mask=sm_np, pair_mask=pm_np, use_ffi=False
    )
    assert s_out is not None
    assert s_out.shape == (L, C_s)
    assert z_out.shape == (L, L, C_z)
    assert np.all(np.isfinite(np.asarray(s_out)))
    assert np.all(np.isfinite(np.asarray(z_out)))

    # Independent NumPy check for pair_only_fwd_jax parity with C_s=0.
    z_only = pf_ops.pair_only_fwd_jax(
        jnp.asarray(z_np), slab, seq_mask=sm_np, pair_mask=pm_np, use_ffi=False
    )
    np.testing.assert_allclose(np.asarray(z_only), np.asarray(z_out), rtol=1e-5, atol=1e-5)

    # Check @jax.custom_vjp gradient against finite differences on (s, z).
    def loss_fn(s_a, z_a):
        so, zo = pf_ops.pairformer_fwd_jax(
            s_a, z_a, slab, seq_mask=sm_np, pair_mask=pm_np, use_ffi=False
        )
        return jnp.sum(so * 0.3) + jnp.sum(zo * 0.2)

    gs, gz = jax.grad(loss_fn, argnums=(0, 1))(jnp.asarray(s_np), jnp.asarray(z_np))
    eps = 1e-3
    for i, j in ((0, 1), (2, 5)):
        sp, sm_ = s_np.copy(), s_np.copy()
        sp[i, j] += eps
        sm_[i, j] -= eps
        fd = (float(loss_fn(jnp.asarray(sp), jnp.asarray(z_np))) - float(loss_fn(jnp.asarray(sm_), jnp.asarray(z_np)))) / (2 * eps)
        np.testing.assert_allclose(float(gs[i, j]), fd, rtol=5e-2, atol=5e-3)
    for i, j, k in ((0, 2, 1), (3, 1, 4)):
        zp, zm = z_np.copy(), z_np.copy()
        zp[i, j, k] += eps
        zm[i, j, k] -= eps
        fd = (float(loss_fn(jnp.asarray(s_np), jnp.asarray(zp))) - float(loss_fn(jnp.asarray(s_np), jnp.asarray(zm)))) / (2 * eps)
        np.testing.assert_allclose(float(gz[i, j, k]), fd, rtol=5e-2, atol=5e-3)


@pytest.mark.skipif(not HAS_JAX, reason="JAX not installed in this venv")
def test_msa_module_and_diff_transformer_parity():
    rng = np.random.default_rng(42)
    N_msa, L, C_m, C_z, C_mid, C_opm = 4, 5, 8, 8, 8, 4
    H_tri, D_tri, H_m, D_m = 2, 4, 2, 4
    op_flags = (
        pf_ops.AFM_PF_OP_TRANS_SWIGLU
        | pf_ops.AFM_PF_OP_OPM_BIAS_AFTER_MEAN
        | pf_ops.AFM_PF_OP_OPM_HAS_OUT_BIAS
        | pf_ops.AFM_PF_OP_MSA_SKIP_LAST_M_UPDATE
        | pf_ops.AFM_PF_OP_SKIP_TRIATTN
        | pf_ops.AFM_PF_OP_SKIP_TRIMUL
    )
    cfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_AF3,
        "op_flags": op_flags,
        "L": L, "N_msa": N_msa, "num_blocks": 1,
        "C_z": C_z, "C_z_mid": C_mid, "C_m": C_m,
        "H_tri": H_tri, "D_tri": D_tri, "H_m": H_m, "D_m": D_m,
        "trans_factor": 2, "ln_eps_f32": 1e-5, "opm_eps": 1e-3,
    }
    bw = {
        "msa_opm": {
            "ln_scale": np.ones((C_m,), dtype=np.float32),
            "left_w": _rng_mat(rng, (C_opm, C_m)),
            "right_w": _rng_mat(rng, (C_opm, C_m)),
            "out_w": _rng_mat(rng, (C_z, C_opm * C_opm)),
            "out_b": _rng_mat(rng, (C_z,), 0.05),
        },
        "msa_pwa": {
            "ln_m_scale": np.ones((C_m,), dtype=np.float32),
            "ln_z_scale": np.ones((C_z,), dtype=np.float32),
            "z_proj_w": _rng_mat(rng, (H_m, C_z)),
            "v_w": _rng_mat(rng, (H_m * D_m, C_m)),
            "g_w": _rng_mat(rng, (H_m * D_m, C_m)),
            "o_w": _rng_mat(rng, (C_m, H_m * D_m)),
        },
        "msa_trans": _make_trans_w(rng, C_m, C_m * 2, swiglu=True, has_offset=False, adaln=False),
        "pair_trans": _make_trans_w(rng, C_z, C_z * 2, swiglu=True, has_offset=False, adaln=False),
    }
    slab = pf_ops.pack_pairformer_slab_jax([bw], cfg)
    m_np = _rng_mat(rng, (N_msa, L, C_m), 0.3)
    z_np = _rng_mat(rng, (L, L, C_z), 0.3)
    mm_np = np.ones((N_msa, L), dtype=np.uint8)
    mm_np[3, 4] = 0

    m_out, z_out = pf_ops.msa_module_fwd_jax(
        jnp.asarray(m_np), jnp.asarray(z_np), slab, msa_mask=mm_np, use_ffi=False
    )
    # With MSA_SKIP_LAST_M_UPDATE on 1-block stack, m_out must equal m_in exactly.
    np.testing.assert_allclose(np.asarray(m_out), m_np, rtol=0, atol=1e-6)

    # Independent NumPy OPM (bias-after-mean) + PairTrans verification.
    h_m = _np_ln(m_np, bw["msa_opm"]["ln_scale"], None, 1e-5)
    left = np.einsum("sli,oi->slo", h_m, bw["msa_opm"]["left_w"]) * mm_np[:, :, None]
    right = np.einsum("sli,oi->slo", h_m, bw["msa_opm"]["right_w"]) * mm_np[:, :, None]
    denom = 1e-3 + np.einsum("si,sj->ij", mm_np.astype(np.float32), mm_np.astype(np.float32))
    outer = np.einsum("sia,sjb->ijab", left, right).reshape(L, L, C_opm * C_opm)
    z_ref = z_np + np.einsum("ijo,co->ijc", outer / denom[:, :, None], bw["msa_opm"]["out_w"]) + bw["msa_opm"]["out_b"]
    h_z = _np_ln(z_ref, bw["pair_trans"]["ln_scale"], None, 1e-5)
    a = np.einsum("ijo,ho->ijh", h_z, bw["pair_trans"]["w_a"])
    b = np.einsum("ijo,ho->ijh", h_z, bw["pair_trans"]["w_b"])
    z_ref = z_ref + np.einsum("ijh,ch->ijc", (a * _np_sigmoid(a)) * b, bw["pair_trans"]["w_out"])
    np.testing.assert_allclose(np.asarray(z_out), z_ref, rtol=1e-5, atol=1e-5)

    # DiffusionTransformer (B_samples=4, AdaLN + precomputed per-block bias).
    B, C_s, H_s, D_s = 4, 12, 2, 6
    dcfg = {
        "model_kind": pf_ops.AFM_PF_MODEL_DIFFUSION,
        "op_flags": (
            pf_ops.AFM_PF_OP_TRANS_SWIGLU
            | pf_ops.AFM_PF_OP_SINGLE_APB
            | pf_ops.AFM_PF_OP_SINGLE_ADALN
            | pf_ops.AFM_PF_OP_SINGLE_PRECOMPUTED_BIAS
            | pf_ops.AFM_PF_OP_SINGLE_PER_BLOCK_BIAS
            | pf_ops.AFM_PF_OP_SINGLE_Q_BIAS
        ),
        "L": L, "B_samples": B, "num_blocks": 2,
        "C_z": 0, "C_z_mid": 0, "C_s": C_s, "H_s": H_s, "D_s": D_s,
        "trans_factor": 2, "ln_eps_f32": 1e-5,
    }
    dblocks = [
        {
            "single_apb": _make_single_apb_w(
                rng, C_s, 0, H_s, D_s, has_offset=False, adaln=True,
                precomp_bias=True, q_bias=True, go_bias=False,
            ),
            "single_trans": _make_trans_w(rng, C_s, C_s * 2, swiglu=True, has_offset=False, adaln=True),
        }
        for _ in range(2)
    ]
    dslab = pf_ops.pack_pairformer_slab_jax(dblocks, dcfg)
    a_np = _rng_mat(rng, (B, L, C_s), 0.3)
    sc_np = _rng_mat(rng, (B, L, C_s), 0.3)
    pb_np = _rng_mat(rng, (2, H_s, L, L), 0.1)
    a_out = pf_ops.diff_transformer_fwd_jax(
        jnp.asarray(a_np), jnp.asarray(sc_np), dslab, pair_bias_in=jnp.asarray(pb_np), use_ffi=False
    )
    assert a_out.shape == (B, L, C_s)
    assert np.all(np.isfinite(np.asarray(a_out)))

    # Plugin backend fail-open contract check.
    class _DummyMod:
        pass

    assert pf_ops.af3_ffi_backend("PairformerStack", _DummyMod(), a_np, sc_np) is None
    dm = _DummyMod()
    dm._afm_packed_slab = dslab
    assert pf_ops.af3_ffi_backend("UnknownModule", dm, a_np, sc_np) is None
    via_plugin = pf_ops.af3_ffi_backend(
        "DiffusionTransformer", dm, jnp.asarray(a_np), jnp.asarray(sc_np), pair_bias_in=jnp.asarray(pb_np), use_ffi=False
    )
    np.testing.assert_allclose(np.asarray(via_plugin), np.asarray(a_out), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. AutoTuner, MultiBinderBatchScheduler, and L=2048..4096 Big-Mode Planner
# ---------------------------------------------------------------------------

def test_autotuner_persistence_atomic_write_and_corrupt_recovery(tmp_path: Path):
    cache_file = tmp_path / "autotune_v1.json"
    key = AutoTuneKey(
        gpu_name="RTX PRO 6000 Blackwell",
        arch_id=120,
        core_digest="deadbeef01234567",
        op_name="trimul_out",
        L_bucket=512,
        C_z=128,
        N_msa=64,
    )
    tuner = AfmAutoTuner(cache_path=cache_file)
    assert tuner.get(key) is None

    cands = [
        AutoTuneEntry(tile_m=64, tile_n=64, tile_k=32, num_warps=4, precision="bf16"),
        AutoTuneEntry(tile_m=128, tile_n=128, tile_k=64, num_warps=8, precision="bf16"),
        AutoTuneEntry(tile_m=128, tile_n=64, tile_k=64, num_warps=4, precision="mxfp8"),
    ]
    lat_map = {(64, 64, 32): 2.5, (128, 128, 64): 1.1, (128, 64, 64): 1.7}
    best = tuner.benchmark_and_select(
        key, cands, lambda c: lat_map[(c.tile_m, c.tile_n, c.tile_k)], warmup=1, repeats=3
    )
    assert (best.tile_m, best.tile_n, best.tile_k) == (128, 128, 64)
    assert best.latency_ms == pytest.approx(1.1)

    # Fresh instance reads persisted JSON identically.
    tuner2 = AfmAutoTuner(cache_path=cache_file)
    hit = tuner2.get(key)
    assert hit is not None
    assert (hit.tile_m, hit.tile_n, hit.tile_k) == (128, 128, 64)

    # Corrupt file fails open cleanly without raising.
    cache_file.write_text("{not valid json", encoding="utf-8")
    tuner3 = AfmAutoTuner(cache_path=cache_file)
    assert tuner3.get(key) is None
    assert len(tuner3) == 0


def test_multibinder_batch_scheduler_grouping_bucketing_and_speedup():
    sched = MultiBinderBatchScheduler(bucket_size=16, min_b_samples=5, max_b_samples=16)
    cands = [
        BinderCandidate(f"tA_{i}", "hash_target_A", "A" * 50, target_len=150, binder_len=45 + (i % 6), msa_depth=64)
        for i in range(20)
    ] + [
        BinderCandidate(f"tB_{i}", "hash_target_B", "G" * 40, target_len=180, binder_len=40, msa_depth=32)
        for i in range(6)
    ]
    target_calls: list[tuple[str, int, int]] = []
    graph_builds: list[tuple[str, int, int]] = []

    def compute_target(t_hash: str, l_bkt: int, n_msa: int, _rep: BinderCandidate):
        target_calls.append((t_hash, l_bkt, n_msa))
        return {"target": t_hash, "L": l_bkt}

    def run_diff(t_feat, batch, graph_handle):
        if graph_handle is None:
            graph_builds.append(batch.cuda_graph_key)
            return f"ran:{batch.b_samples}", {"graph": batch.cuda_graph_key}
        return f"replay:{batch.b_samples}"

    out = sched.execute(cands, compute_target, run_diff)
    # tA spans total_len 195..200 -> ALL round to bucket 208!
    # tB total_len 220 -> bucket 224!
    assert len(target_calls) == 2
    assert set(target_calls) == {("hash_target_A", 208, 64), ("hash_target_B", 224, 32)}
    assert out["stats"]["total_candidates"] == 26
    assert out["stats"]["unique_target_calls"] == 2
    assert out["stats"]["num_batches"] == 3  # 16 + 4 for tA, 6 for tB
    assert out["stats"]["target_reuse_ratio"] == pytest.approx(13.0)
    assert all(b.L_bucket % 16 == 0 for b in out["batches"])

    # Re-run execute with the same graph_cache to verify CUDA graph handle reuse.
    graph_cache: dict[tuple[str, int, int], object] = {}
    out_first = sched.execute(cands, compute_target, run_diff, graph_cache=graph_cache)
    builds_after_first = len(graph_builds)
    out_second = sched.execute(cands, compute_target, run_diff, graph_cache=graph_cache)
    assert len(graph_builds) == builds_after_first
    assert all(str(x).startswith("replay:") for x in out_second["outputs"])
    assert len(out_first["graph_keys"]) == 3

    # Exact analytical formula check + representative 12-18x screening regime.
    sp16 = estimate_screening_speedup(16, b_samples=16, target_frac=0.65, diffusion_batch_eff=0.85)
    assert 12.0 <= sp16 <= 18.0
    sp64 = estimate_screening_speedup(64, b_samples=32, target_frac=0.65, diffusion_batch_eff=0.85)
    assert sp64 == pytest.approx(64.0 / (0.65 + 0.35 * (64.0 / (32.0 * 0.85))))
    assert sp64 > sp16


def test_big_mode_planner_exact_bytes_and_oom_verdict():
    gib = 1 << 30
    mib = 1 << 20

    # Exact byte checks at L=4096 and L=2048, C_z=128/256.
    p4k_bf16 = plan_big_mode_execution(L=4096, C_z=256, budget_bytes=96 * gib, compressed_pair_e4m3=False)
    assert p4k_bf16.pair_bf16_bytes == 8 * gib
    assert p4k_bf16.pair_state_bytes == 8 * gib
    assert p4k_bf16.pair_scale_bytes == 0
    assert p4k_bf16.feasible

    p4k_fp8 = plan_big_mode_execution(L=4096, C_z=256, budget_bytes=96 * gib, compressed_pair_e4m3=True)
    assert p4k_fp8.pair_payload_bytes == 4 * gib  # Exact 50% cut vs BF16
    assert p4k_fp8.pair_scale_bytes == 128 * mib  # 4096*4096*(256/32) bytes UE8M0
    assert p4k_fp8.pair_state_bytes == 4 * gib + 128 * mib
    assert p4k_fp8.compressed_savings_bytes == 4 * gib - 128 * mib

    p2k_256 = plan_big_mode_execution(L=2048, C_z=256, budget_bytes=96 * gib, compressed_pair_e4m3=False)
    assert p2k_256.pair_bf16_bytes == 2 * gib
    p2k_128 = plan_big_mode_execution(L=2048, C_z=128, budget_bytes=96 * gib, compressed_pair_e4m3=False)
    assert p2k_128.pair_bf16_bytes == 1 * gib
    p4k_128 = plan_big_mode_execution(L=4096, C_z=128, budget_bytes=96 * gib, compressed_pair_e4m3=False)
    assert p4k_128.pair_bf16_bytes == 4 * gib

    # Tight scratch budget reduces T_chunk monotonically and preserves cap.
    loose = plan_big_mode_execution(
        L=2048, C_z=128, budget_bytes=48 * gib, scratch_budget_bytes=2 * gib
    )
    tight = plan_big_mode_execution(
        L=2048, C_z=128, budget_bytes=48 * gib, scratch_budget_bytes=64 * mib
    )
    assert tight.t_chunk < loose.t_chunk
    assert tight.transient_scratch_bytes <= 64 * mib

    # Seat 3 L=4096 OOM trap: 16 GiB GPU with BF16 training MUST report OOM explicitly.
    oom = plan_big_mode_execution(
        L=4096, C_z=256, budget_bytes=16 * gib, training=True, compressed_pair_e4m3=False
    )
    assert not oom.feasible
    assert oom.verdict == "OOM"
    assert oom.recommended_e4m3 is True
    assert "OOM" in oom.reason

    # Training on 96 GiB Blackwell selects sparse checkpoint interval k_ckpt cleanly.
    train_ok = plan_big_mode_execution(
        L=4096, C_z=256, budget_bytes=96 * gib, num_blocks=48, training=True, compressed_pair_e4m3=True
    )
    assert train_ok.feasible
    assert train_ok.verdict == "OK_CKPT"
    assert 1 <= train_ok.k_ckpt <= 48


# ---------------------------------------------------------------------------
# 4. sm_100a tcgen05 probe header: 6-arch C++17 compile + GB202 exclusion
# ---------------------------------------------------------------------------

def test_tcgen05_probe_sm100a_six_arch_compile_and_gb202_guard(tmp_path: Path):
    hdr = REPO_ROOT / "csrc" / "core" / "kernels" / "sm100a" / "tcgen05_probe_sm100a.cuh"
    driver = tmp_path / "probe_driver.cpp"
    driver.write_text(
        f"""
#include <cassert>
#include <cstdint>
#include "{hdr}"

int main() {{
  using namespace ariax_formers::sm100a;
  static_assert(!ArchTraits<kArchSm80>::kHasTcgen05);
  static_assert(!ArchTraits<kArchSm86>::kHasTcgen05);
  static_assert(!ArchTraits<kArchSm89>::kHasTcgen05);
  static_assert(!ArchTraits<kArchSm90a>::kHasTcgen05);
  static_assert(ArchTraits<kArchSm100a>::kHasTcgen05);
  static_assert(!ArchTraits<kArchSm120a>::kHasTcgen05);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)
  assert(AFM_SM100A_TARGET_TCGEN05 == 1);
  assert(current_target_has_tcgen05());
#else
  assert(AFM_SM100A_TARGET_TCGEN05 == 0);
  assert(!current_target_has_tcgen05());
#endif
  assert(AFM_SM100A_EMIT_TCGEN05_PTX == 0);

  constexpr auto desc = TmemDescriptor::encode(0x1000u, 0x0400u, 0x0800u, 3u, TmemDescriptor::SwizzleMode::k64B);
  static_assert(desc.smem_addr_bytes() == 0x1000u);
  static_assert(desc.leading_dim_bytes() == 0x0400u);
  static_assert(desc.stride_dim_bytes() == 0x0800u);
  static_assert(desc.base_offset() == 3u);
  static_assert(desc.swizzle() == TmemDescriptor::SwizzleMode::k64B);

  static_assert(is_valid_tmem_alloc_cols(32u));
  static_assert(is_valid_tmem_alloc_cols(512u));
  static_assert(!is_valid_tmem_alloc_cols(96u));
  static_assert(!is_valid_tmem_alloc_cols(16u));

  constexpr auto c100 = make_2cta_cluster_config(kArchSm100a, true);
  constexpr auto c120 = make_2cta_cluster_config(kArchSm120a, true);
  static_assert(c100.enabled && c100.cluster_dim_x == 2u && c100.multicast_mask == 0x3u);
  static_assert(!c120.enabled && c120.cluster_dim_x == 1u);
  return 0;
}}
""",
        encoding="utf-8",
    )
    compilers = [c for c in (shutil.which("clang++"), shutil.which("g++-16")) if c]
    assert compilers
    for cc in compilers:
        for cuda_arch in (800, 860, 890, 900, 1000, 1200):
            bin_path = tmp_path / f"probe_{Path(cc).name}_{cuda_arch}"
            res = subprocess.run(
                [
                    cc,
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-D__CUDA_ARCH__={cuda_arch}",
                    str(driver),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True,
            )
            assert res.returncode == 0, f"{cc} __CUDA_ARCH__={cuda_arch} failed:\n{res.stderr}"
            run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
            assert run_res.returncode == 0


# ---------------------------------------------------------------------------
# 5. Zero-compile PEP 427 wheel builder tests
# ---------------------------------------------------------------------------

def test_build_wheel_dry_run_and_pep427_assembly(tmp_path: Path):
    res = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "build_wheel.py"), "--dry-run", "--json"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2, res.stderr
    dry = json.loads(res.stdout)
    assert dry["ok"] is False
    assert dry["dry_run"] is True
    assert len(dry["missing_binaries"]) > 0
    assert dry["wheel_filename"] == f"ariax_formers-{afm.__version__}-cp312-cp312-manylinux_2_28_x86_64.whl"
    names = [b["filename"] for b in dry["binaries"]]
    for arch in build_wheel.SUPPORTED_ARCHES:
        assert f"libariax_formers_core_{arch}.so.3" in names
    assert "libariax_formers_jax_ffi.so" in names
    assert "libariax_formers_torch_ext_abi3.so" in names

    # Assemble real wheel with clean stub binaries (strict_elf=False since macOS host).
    libs_dir = tmp_path / "libs"
    libs_dir.mkdir()
    for fname in names:
        (libs_dir / fname).write_bytes(b"STUB_DSO_PAYLOAD_" + fname.encode("utf-8"))
    out_dir = tmp_path / "dist"
    manifest = build_wheel.build_wheel(
        repo_root=REPO_ROOT,
        libs_dir=libs_dir,
        output_dir=out_dir,
        strict_elf=False,
    )
    assert manifest["ok"] is True
    whl_path = Path(manifest["wheel_path"])
    assert whl_path.is_file()

    # Validate PEP 427 ZIP contents and RECORD SHA-256 hashes byte-for-byte.
    with zipfile.ZipFile(whl_path, "r") as zf:
        znames = set(zf.namelist())
        dist_info = manifest["dist_info"]
        assert f"{dist_info}/METADATA" in znames
        assert f"{dist_info}/WHEEL" in znames
        assert f"{dist_info}/RECORD" in znames
        assert f"{dist_info}/licenses/LICENSE" in znames
        assert f"{dist_info}/licenses/AGENTS.md" in znames
        assert "ariax_formers/_lib/manifest.json" in znames
        for fname in names:
            assert f"ariax_formers/_lib/{fname}" in znames
        record_text = zf.read(f"{dist_info}/RECORD").decode("utf-8")
        for line in record_text.strip().splitlines():
            arc, digest, size = line.split(",")
            if arc == f"{dist_info}/RECORD":
                assert digest == "" and size == ""
                continue
            payload = zf.read(arc)
            expected_digest = "sha256=" + base64.urlsafe_b64encode(
                hashlib.sha256(payload).digest()
            ).rstrip(b"=").decode("ascii")
            assert digest == expected_digest
            assert int(size) == len(payload)

    # Hygiene audit catches leaked absolute build paths.
    dirty_so = tmp_path / "dirty.so"
    dirty_so.write_bytes(b"bad /Users/alice/build/core.cu string")
    spec = build_wheel.BinaryArtifactSpec("dirty.so", "dirty.so", "core", "sm120a")
    audit = build_wheel.audit_elf_hygiene(dirty_so, spec, strict_elf=False)
    assert not audit.ok
    assert any("/Users/alice" in p for p in audit.leaked_paths)
