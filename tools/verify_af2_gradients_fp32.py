# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Deterministic FP32 Evoformer oracle, per-sublayer localizer, and AFM_FP8 guard verifier.

Supports:
  1. Pure-NumPy exact FP32 forward + analytical VJP oracle for all 9 AF2 Evoformer
     sublayers (multimer ``opm_first=1`` fused projections/norms and monomer ``opm_first=0``
     unfused projections/norms), verified against central finite differences on CPU without JAX.
  2. Real DeepMind ``params_model_1_multimer_v3.npz`` and ``params_model_1_ptm.npz`` loading
     with ``--weights-dir`` auto-discovery.
  3. On CUDA/JAX hosts, full parity & timing harness comparing ``ariax-formers`` native BF16,
     ``HybB+`` MXFP8 activation tape, ``AFM_FP8=1`` guarded F+B (and nosave inference),
     optional ``AFM_FP8_BWD_UNSAFE=1``, and Deep-MSA ``S=128`` / ``S=129`` pass-0 parity
     against the exact-math FP32 oracle (plus optional DeepMind Haiku ``EvoformerIteration``
     cross-check to 1e-5 on ``nb=1`` when ``alphafold`` + ``haiku`` are installed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

EVO_SCOPE = "alphafold/alphafold_iteration/evoformer/evoformer_iteration"
DEFAULT_EPS = 1e-5
OPM_EPS = 1e-3
LOGIT_CLIP = 1e8
MASK_BIAS = -1e9

SUBLAYER_NAMES = (
    "opm",
    "msa_row",
    "msa_col",
    "msa_trans",
    "tm_out",
    "tm_in",
    "ta_start",
    "ta_end",
    "pair_trans",
)

DEFAULT_WEIGHT_SEARCH_DIRS = (
    Path.home() / ".cache" / "alphafold" / "params",
    Path.home() / ".cache" / "alphafold",
    Path.home() / ".cache" / "colabfold" / "params",
    Path.home() / ".cache" / "colabfold",
    Path("/workspace/params"),
    Path("/params"),
)


_ORACLE_DTYPE: Any = np.float32


@contextmanager
def _use_oracle_dtype(dtype: Any):
    global _ORACLE_DTYPE
    prev = _ORACLE_DTYPE
    _ORACLE_DTYPE = dtype
    try:
        yield
    finally:
        _ORACLE_DTYPE = prev


def _f32(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=_ORACLE_DTYPE)


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    xc = np.clip(_f32(x), -80.0, 80.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(_ORACLE_DTYPE)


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


def _rel_l2(a: np.ndarray, ref: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    rf = np.asarray(ref, dtype=np.float64).ravel()
    nr = float(np.linalg.norm(rf))
    nd = float(np.linalg.norm(af - rf))
    if nr == 0.0:
        return nd
    return nd / nr


def compare_arrays(got: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    g = np.asarray(got, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    nonfinite = int(np.sum(~np.isfinite(g)))
    diff = np.abs(g - r)
    return {
        "cos_sim": _cos_sim(g, r),
        "rel_l2": _rel_l2(g, r),
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "non_finite": nonfinite,
        "norm_got": float(np.linalg.norm(g.astype(np.float64))),
        "norm_ref": float(np.linalg.norm(r.astype(np.float64))),
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Exact FP32 LayerNorm & Sublayer Forward/VJP Reference
# ---------------------------------------------------------------------------

def _ln_fwd(
    x: np.ndarray, scale: np.ndarray, offset: np.ndarray, eps: float = DEFAULT_EPS
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    xf = _f32(x)
    sc = _f32(scale)
    of = _f32(offset)
    mean = np.mean(xf, axis=-1, keepdims=True)
    xc = xf - mean
    var = np.mean(xc * xc, axis=-1, keepdims=True)
    rstd = (1.0 / np.sqrt(var + _ORACLE_DTYPE(eps))).astype(_ORACLE_DTYPE)
    xh = xc * rstd
    y = xh * sc + of
    return y.astype(_ORACLE_DTYPE), {"xh": xh, "rstd": rstd, "sc": sc}


def _ln_bwd(dy: np.ndarray, cache: Mapping[str, np.ndarray]) -> np.ndarray:
    dyf = _f32(dy)
    xh = cache["xh"]
    rstd = cache["rstd"]
    sc = cache["sc"]
    gs = dyf * sc
    c1 = np.mean(gs, axis=-1, keepdims=True)
    c2 = np.mean(gs * xh, axis=-1, keepdims=True)
    return (rstd * (gs - c1 - xh * c2)).astype(_ORACLE_DTYPE)


def _softmax_last(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(_ORACLE_DTYPE)


def _softmax_bwd(dp: np.ndarray, p: np.ndarray) -> np.ndarray:
    dot = np.sum(dp * p, axis=-1, keepdims=True)
    return (p * (dp - dot)).astype(_ORACLE_DTYPE)


def opm_fwd_bwd_fp32(
    m_in: np.ndarray,
    z_in: np.ndarray,
    w: Mapping[str, np.ndarray],
    seq_mask: np.ndarray,
    msa_mask: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    opm_eps: float = OPM_EPS,
    dz_out: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    m = _f32(m_in)
    z = _f32(z_in)
    sm = _f32(seq_mask) > 0.5
    mm = (_f32(msa_mask) > 0.5) & sm[None, :]
    pair_ok = sm[:, None] & sm[None, :]
    S, L, _ = m.shape

    m_safe = np.where(mm[:, :, None], m, 0.0)
    mn, ln_c = _ln_fwd(m_safe, w["ln_scale"], w["ln_offset"], eps)
    wl = _f32(w["left_w"])
    wr = _f32(w["right_w"])
    bl = _f32(w["left_b"])
    br = _f32(w["right_b"])
    wo = _f32(w["out_w"])  # [32, 32, 128]
    bo = _f32(w["out_b"])

    left = np.where(mm[:, :, None], mn @ wl + bl, 0.0)
    right = np.where(mm[:, :, None], mn @ wr + br, 0.0)
    outer = np.einsum("sia,sjb->ijab", left, right, optimize=True).astype(_ORACLE_DTYPE)
    outer = np.where(pair_ok[:, :, None, None], outer, 0.0)
    norm = np.einsum("si,sj->ij", mm.astype(_ORACLE_DTYPE), mm.astype(_ORACLE_DTYPE)).astype(_ORACLE_DTYPE)
    inv_n = np.where(pair_ok, 1.0 / (_ORACLE_DTYPE(opm_eps) + norm), 0.0).astype(_ORACLE_DTYPE)
    proj = np.einsum("ijab,abc->ijc", outer, wo, optimize=True).astype(_ORACLE_DTYPE)
    upd = (proj + bo) * inv_n[:, :, None]
    z_out = np.where(pair_ok[:, :, None], z + upd, 0.0).astype(_ORACLE_DTYPE)

    if dz_out is None:
        return z_out, None
    dz = np.where(pair_ok[:, :, None], _f32(dz_out), 0.0).astype(_ORACLE_DTYPE)
    dz_in = dz.copy()
    dproj = dz * inv_n[:, :, None]
    douter = np.einsum("ijc,abc->ijab", dproj, wo, optimize=True).astype(_ORACLE_DTYPE)
    douter = np.where(pair_ok[:, :, None, None], douter, 0.0)
    dleft = np.einsum("ijab,sjb->sia", douter, right, optimize=True).astype(_ORACLE_DTYPE)
    dright = np.einsum("ijab,sia->sjb", douter, left, optimize=True).astype(_ORACLE_DTYPE)
    dleft = np.where(mm[:, :, None], dleft, 0.0)
    dright = np.where(mm[:, :, None], dright, 0.0)
    dmn = dleft @ wl.T + dright @ wr.T
    dm_in = np.where(mm[:, :, None], _ln_bwd(dmn, ln_c), 0.0).astype(_ORACLE_DTYPE)
    return z_out, (dm_in, dz_in)


def _msa_attn_fwd_bwd_core(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    g_raw: np.ndarray,
    gating_b: np.ndarray,
    bias_hl: np.ndarray | None,
    phys_mask: np.ndarray,
    live_mask: np.ndarray,
    *,
    do_gated: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None]:
    """Batched exact FP32 gated multi-head attention over axis -2 (rows B, queries Q, keys K).

    Shapes:
      q, k, v, g_raw: [B, H, Q, D] (with Q == K)
      gating_b:       [H, D]
      bias_hl:        [H, Q, Q] or None
      phys_mask:      [B, Q] bool
      live_mask:      [B, Q] bool (subset of phys_mask)
    """
    B, H, Q, D = q.shape
    scale = _ORACLE_DTYPE(1.0 / np.sqrt(float(D)))
    gb = _f32(gating_b)[None, :, None, :]
    g_sig = _sigmoid_f32(g_raw + gb)

    out_attn = np.zeros_like(v, dtype=_ORACLE_DTYPE)
    p_all = np.zeros((B, H, Q, Q), dtype=_ORACLE_DTYPE)
    unclip_all = np.zeros((B, H, Q, Q), dtype=bool)
    mode_uniform = np.zeros((B,), dtype=bool)
    n_phys_arr = np.maximum(np.sum(phys_mask, axis=-1), 1).astype(_ORACLE_DTYPE)

    for b in range(B):
        n_phys = int(np.sum(phys_mask[b]))
        n_live = int(np.sum(live_mask[b]))
        if n_phys == 0:
            continue
        if n_live == 0:
            mode_uniform[b] = True
            pu = _ORACLE_DTYPE(1.0 / float(n_phys))
            p_row = np.where(phys_mask[b], pu, _ORACLE_DTYPE(0.0))
            p_all[b] = p_row[None, None, :]
            v_san = np.where(phys_mask[b][None, :, None], v[b], _ORACLE_DTYPE(0.0))
            out_attn[b] = np.einsum("hk,hkd->hd", p_all[b, :, 0, :], v_san)[:, None, :]
            continue
        raw_logits = np.einsum("hqd,hkd->hqk", q[b], k[b], optimize=True).astype(_ORACLE_DTYPE) * scale
        if bias_hl is not None:
            raw_logits = raw_logits + bias_hl
        mb = np.where(live_mask[b], _ORACLE_DTYPE(0.0), _ORACLE_DTYPE(MASK_BIAS))[None, None, :]
        raw_m = raw_logits + mb
        unclip = (raw_m >= -LOGIT_CLIP) & (raw_m <= LOGIT_CLIP) & phys_mask[b][None, None, :]
        clipped = np.clip(raw_m, -LOGIT_CLIP, LOGIT_CLIP)
        clipped = np.where(phys_mask[b][None, None, :], clipped, _ORACLE_DTYPE(-1e30))
        p = _softmax_last(clipped)
        p = np.where(phys_mask[b][None, None, :], p, _ORACLE_DTYPE(0.0))
        p_all[b] = p
        unclip_all[b] = unclip
        v_live = np.where(live_mask[b][None, :, None], v[b], _ORACLE_DTYPE(0.0))
        out_attn[b] = np.einsum("hqk,hkd->hqd", p, v_live, optimize=True).astype(_ORACLE_DTYPE)

    out_gated = np.where(phys_mask[:, None, :, None], out_attn * g_sig, _ORACLE_DTYPE(0.0)).astype(_ORACLE_DTYPE)
    if do_gated is None:
        return out_gated, None

    dog = np.where(phys_mask[:, None, :, None], _f32(do_gated), _ORACLE_DTYPE(0.0)).astype(_ORACLE_DTYPE)
    d_wa = dog * g_sig
    dg_raw = (dog * out_attn * g_sig * (1.0 - g_sig)).astype(_ORACLE_DTYPE)
    dq = np.zeros_like(q, dtype=_ORACLE_DTYPE)
    dk = np.zeros_like(k, dtype=_ORACLE_DTYPE)
    dv = np.zeros_like(v, dtype=_ORACLE_DTYPE)
    dbias = np.zeros((H, Q, Q), dtype=_ORACLE_DTYPE) if bias_hl is not None else None

    for b in range(B):
        n_phys = int(np.sum(phys_mask[b]))
        if n_phys == 0:
            continue
        if mode_uniform[b]:
            dv[b] = np.where(
                phys_mask[b][None, :, None],
                np.sum(d_wa[b], axis=-2, keepdims=True) / n_phys_arr[b],
                _ORACLE_DTYPE(0.0),
            )
            continue
        v_live = np.where(live_mask[b][None, :, None], v[b], _ORACLE_DTYPE(0.0))
        p = p_all[b]
        dv[b] = np.where(
            live_mask[b][None, :, None],
            np.einsum("hqk,hqd->hkd", p, d_wa[b], optimize=True).astype(_ORACLE_DTYPE),
            _ORACLE_DTYPE(0.0),
        )
        dp = np.einsum("hqd,hkd->hqk", d_wa[b], v_live, optimize=True).astype(_ORACLE_DTYPE)
        ds = _softmax_bwd(dp, p)
        ds = np.where(unclip_all[b], ds, _ORACLE_DTYPE(0.0))
        if dbias is not None:
            dbias += ds
        dq[b] = np.einsum("hqk,hkd->hqd", ds, k[b], optimize=True).astype(_ORACLE_DTYPE) * scale
        dk[b] = np.einsum("hqk,hqd->hkd", ds, q[b], optimize=True).astype(_ORACLE_DTYPE) * scale
        dq[b] = np.where(phys_mask[b][None, :, None], dq[b], _ORACLE_DTYPE(0.0))
        dk[b] = np.where(live_mask[b][None, :, None], dk[b], _ORACLE_DTYPE(0.0))

    return out_gated, (dq, dk, dv, dg_raw, dbias)


def msa_row_fwd_bwd_fp32(
    m_in: np.ndarray,
    z_in: np.ndarray,
    w: Mapping[str, np.ndarray],
    seq_mask: np.ndarray,
    msa_mask: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    dm_out: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray] | None]:
    m = _f32(m_in)
    z = _f32(z_in)
    sm = _f32(seq_mask) > 0.5
    mm = (_f32(msa_mask) > 0.5) & sm[None, :]
    pair_ok = sm[:, None] & sm[None, :]
    S, L, C = m.shape
    H, D = 8, 32

    m_safe = np.where(sm[None, :, None], m, 0.0)
    mn, ln_m_c = _ln_fwd(m_safe, w["ln_m_scale"], w["ln_m_offset"], eps)
    z_safe = np.where(pair_ok[:, :, None], z, 0.0)
    zn, ln_z_c = _ln_fwd(z_safe, w["ln_z_scale"], w["ln_z_offset"], eps)
    w_f2d = _f32(w["feat_2d"])  # [128, 8]
    bias = np.einsum("ijc,ch->hij", zn, w_f2d, optimize=True).astype(_ORACLE_DTYPE)
    bias = np.where(pair_ok[None, :, :], bias, 0.0)

    qkvg = _f32(w["qkvg"])  # [4, 256, 256]
    q = (mn @ qkvg[0]).reshape(S, L, H, D).transpose(0, 2, 1, 3)
    k = (mn @ qkvg[1]).reshape(S, L, H, D).transpose(0, 2, 1, 3)
    v = (mn @ qkvg[2]).reshape(S, L, H, D).transpose(0, 2, 1, 3)
    g = (mn @ qkvg[3]).reshape(S, L, H, D).transpose(0, 2, 1, 3)
    gb = _f32(w["gb"]).reshape(H, D)
    wo = _f32(w["wo"])  # [256, 256]
    bo = _f32(w["bo"])  # [256]
    phys = np.broadcast_to(sm[None, :], (S, L)).copy()

    og, _ = _msa_attn_fwd_bwd_core(q, k, v, g, gb, bias, phys, mm)
    og_flat = og.transpose(0, 2, 1, 3).reshape(S, L, C)
    upd = og_flat @ wo + bo
    m_out = np.where(sm[None, :, None], m_safe + upd, 0.0).astype(_ORACLE_DTYPE)

    if dm_out is None:
        return m_out, None
    dm = np.where(sm[None, :, None], _f32(dm_out), 0.0).astype(_ORACLE_DTYPE)
    dog_flat = dm @ wo.T
    dog = dog_flat.reshape(S, L, H, D).transpose(0, 2, 1, 3)
    _, grads = _msa_attn_fwd_bwd_core(q, k, v, g, gb, bias, phys, mm, do_gated=dog)
    assert grads is not None
    dq, dk, dv, dg, dbias = grads
    assert dbias is not None
    dq_f = dq.transpose(0, 2, 1, 3).reshape(S, L, C)
    dk_f = dk.transpose(0, 2, 1, 3).reshape(S, L, C)
    dv_f = dv.transpose(0, 2, 1, 3).reshape(S, L, C)
    dg_f = dg.transpose(0, 2, 1, 3).reshape(S, L, C)
    dmn = dq_f @ qkvg[0].T + dk_f @ qkvg[1].T + dv_f @ qkvg[2].T + dg_f @ qkvg[3].T
    dm_in = np.where(sm[None, :, None], dm + _ln_bwd(dmn, ln_m_c), 0.0).astype(_ORACLE_DTYPE)
    dzn = np.einsum("hij,ch->ijc", np.where(pair_ok[None, :, :], dbias, 0.0), w_f2d, optimize=True).astype(_ORACLE_DTYPE)
    dz_in = np.where(pair_ok[:, :, None], _ln_bwd(dzn, ln_z_c), 0.0).astype(_ORACLE_DTYPE)
    return m_out, (dm_in, dz_in)


def msa_col_fwd_bwd_fp32(
    m_in: np.ndarray,
    w: Mapping[str, np.ndarray],
    seq_mask: np.ndarray,
    msa_mask: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    dm_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    m = _f32(m_in)
    sm = _f32(seq_mask) > 0.5
    mm = (_f32(msa_mask) > 0.5) & sm[None, :]
    S, L, C = m.shape
    H, D = 8, 32

    m_safe = np.where(sm[None, :, None], m, 0.0)
    mn, ln_m_c = _ln_fwd(m_safe, w["ln_m_scale"], w["ln_m_offset"], eps)
    qkvg = _f32(w["qkvg"])
    q = (mn @ qkvg[0]).reshape(S, L, H, D).transpose(1, 2, 0, 3)  # [L, H, S, D]
    k = (mn @ qkvg[1]).reshape(S, L, H, D).transpose(1, 2, 0, 3)
    v = (mn @ qkvg[2]).reshape(S, L, H, D).transpose(1, 2, 0, 3)
    g = (mn @ qkvg[3]).reshape(S, L, H, D).transpose(1, 2, 0, 3)
    gb = _f32(w["gb"]).reshape(H, D)
    wo = _f32(w["wo"])
    bo = _f32(w["bo"])

    phys = np.broadcast_to(sm[:, None], (L, S)).copy()
    live = mm.T.copy()  # [L, S]
    og, _ = _msa_attn_fwd_bwd_core(q, k, v, g, gb, None, phys, live)
    og_flat = og.transpose(2, 0, 1, 3).reshape(S, L, C)
    upd = og_flat @ wo + bo
    m_out = np.where(sm[None, :, None], m_safe + upd, 0.0).astype(_ORACLE_DTYPE)

    if dm_out is None:
        return m_out, None
    dm = np.where(sm[None, :, None], _f32(dm_out), 0.0).astype(_ORACLE_DTYPE)
    dog = (dm @ wo.T).reshape(S, L, H, D).transpose(1, 2, 0, 3)
    _, grads = _msa_attn_fwd_bwd_core(q, k, v, g, gb, None, phys, live, do_gated=dog)
    assert grads is not None
    dq, dk, dv, dg, _ = grads
    dq_f = dq.transpose(2, 0, 1, 3).reshape(S, L, C)
    dk_f = dk.transpose(2, 0, 1, 3).reshape(S, L, C)
    dv_f = dv.transpose(2, 0, 1, 3).reshape(S, L, C)
    dg_f = dg.transpose(2, 0, 1, 3).reshape(S, L, C)
    dmn = dq_f @ qkvg[0].T + dk_f @ qkvg[1].T + dv_f @ qkvg[2].T + dg_f @ qkvg[3].T
    dm_in = np.where(sm[None, :, None], dm + _ln_bwd(dmn, ln_m_c), 0.0).astype(_ORACLE_DTYPE)
    return m_out, dm_in


def transition_fwd_bwd_fp32(
    x_in: np.ndarray,
    w: Mapping[str, np.ndarray],
    valid_mask: np.ndarray,
    *,
    eps: float = DEFAULT_EPS,
    dy_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    x = _f32(x_in)
    vm = np.asarray(valid_mask, dtype=bool)[..., None]
    x_safe = np.where(vm, x, 0.0)
    xn, ln_c = _ln_fwd(x_safe, w["ln_scale"], w["ln_offset"], eps)
    w1, b1 = _f32(w["w1"]), _f32(w["b1"])
    w2, b2 = _f32(w["w2"]), _f32(w["b2"])
    pre = xn @ w1 + b1
    h = np.maximum(pre, 0.0)
    upd = h @ w2 + b2
    y_out = np.where(vm, x_safe + upd, 0.0).astype(_ORACLE_DTYPE)
    if dy_out is None:
        return y_out, None
    dy = np.where(vm, _f32(dy_out), 0.0).astype(_ORACLE_DTYPE)
    dh = dy @ w2.T
    dpre = np.where(pre > 0.0, dh, 0.0).astype(_ORACLE_DTYPE)
    dxn = dpre @ w1.T
    dx_in = np.where(vm, dy + _ln_bwd(dxn, ln_c), 0.0).astype(_ORACLE_DTYPE)
    return y_out, dx_in


def trimul_fwd_bwd_fp32(
    z_in: np.ndarray,
    w: Mapping[str, np.ndarray],
    seq_mask: np.ndarray,
    *,
    outgoing: bool,
    eps_in: float = DEFAULT_EPS,
    eps_out: float = DEFAULT_EPS,
    dz_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact FP32 TriangleMultiplication supporting stacked [out, in] weights."""
    z = _f32(z_in)
    sm = _f32(seq_mask) > 0.5
    pair_ok = sm[:, None] & sm[None, :]
    z_safe = np.where(pair_ok[:, :, None], z, 0.0)
    ln_in, ln_in_c = _ln_fwd(z_safe, w["ln_in_scale"], w["ln_in_offset"], eps_in)
    ln_in = np.where(pair_ok[:, :, None], ln_in, 0.0)

    # Stacked format uses [out, in] matching trunk_ops._extract_full_stacked_from_scope!
    wp = _f32(w["w_proj"])   # [256, 128]
    bp = _f32(w["b_proj"])   # [256]
    wg = _f32(w["w_gate"])   # [256, 128]
    bg = _f32(w["b_gate"])   # [256]
    wo = _f32(w["w_out"])    # [128, 128]
    bo = _f32(w["b_out"])    # [128]
    wgo = _f32(w["w_gout"])  # [128, 128]
    bgo = _f32(w["b_gout"])  # [128]

    proj = ln_in @ wp.T + bp
    gate_pre = ln_in @ wg.T + bg
    gate = _sigmoid_f32(gate_pre)
    pg = np.where(pair_ok[:, :, None], proj * gate, 0.0)
    a, b = pg[..., :128], pg[..., 128:]
    if outgoing:
        tri = np.einsum("ikc,jkc->ijc", a, b, optimize=True).astype(_ORACLE_DTYPE)
    else:
        # DeepMind AF2 incoming edges equation (modules.py:1539): 'kjc,kic->ijc'
        # with a = left_proj_act and b = right_proj_act (unswapped).
        tri = np.einsum("kjc,kic->ijc", a, b, optimize=True).astype(_ORACLE_DTYPE)
    tri = np.where(pair_ok[:, :, None], tri, 0.0)
    tri_n, ln_out_c = _ln_fwd(tri, w["ln_out_scale"], w["ln_out_offset"], eps_out)
    out_p = tri_n @ wo.T + bo
    gout_pre = ln_in @ wgo.T + bgo
    gout = _sigmoid_f32(gout_pre)
    z_out = np.where(pair_ok[:, :, None], z_safe + out_p * gout, 0.0).astype(_ORACLE_DTYPE)

    if dz_out is None:
        return z_out, None
    dz = np.where(pair_ok[:, :, None], _f32(dz_out), 0.0).astype(_ORACLE_DTYPE)
    dout_p = dz * gout
    dgout_pre = dz * out_p * gout * (1.0 - gout)
    dtri_n = dout_p @ wo
    dtri = np.where(pair_ok[:, :, None], _ln_bwd(dtri_n, ln_out_c), 0.0).astype(_ORACLE_DTYPE)
    if outgoing:
        da = np.einsum("ijc,jkc->ikc", dtri, b, optimize=True).astype(_ORACLE_DTYPE)
        db = np.einsum("ijc,ikc->jkc", dtri, a, optimize=True).astype(_ORACLE_DTYPE)
    else:
        da = np.einsum("ijc,kic->kjc", dtri, b, optimize=True).astype(_ORACLE_DTYPE)
        db = np.einsum("ijc,kjc->kic", dtri, a, optimize=True).astype(_ORACLE_DTYPE)
    dpg = np.where(pair_ok[:, :, None], np.concatenate([da, db], axis=-1), 0.0)
    dproj = dpg * gate
    dgate_pre = dpg * proj * gate * (1.0 - gate)
    dln_in = dproj @ wp + dgate_pre @ wg + dgout_pre @ wgo
    dz_in = np.where(pair_ok[:, :, None], dz + _ln_bwd(dln_in, ln_in_c), 0.0).astype(_ORACLE_DTYPE)
    return z_out, dz_in


def triattn_fwd_bwd_fp32(
    z_in: np.ndarray,
    w: Mapping[str, np.ndarray],
    seq_mask: np.ndarray,
    *,
    ending: bool,
    eps: float = DEFAULT_EPS,
    dz_out: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact FP32 TriangleAttention supporting stacked [out, in] weights."""
    z = _f32(z_in)
    sm = _f32(seq_mask) > 0.5
    z_work = np.transpose(z, (1, 0, 2)) if ending else z
    pair_ok = sm[:, None] & sm[None, :]
    z_safe = np.where(pair_ok[:, :, None], z_work, 0.0)
    L, _, C = z_safe.shape
    H, D = 4, 32

    zn, ln_c = _ln_fwd(z_safe, w["ln_scale"], w["ln_offset"], eps)
    wq = _f32(w["wq"])   # [128, 128] [out, in]
    wk = _f32(w["wk"])
    wv = _f32(w["wv"])
    wg = _f32(w["wg"])
    wb = _f32(w["wb"])   # [4, 128] [out, in]
    gb = _f32(w["gb"]).reshape(H, D)
    wo = _f32(w["wo"])   # [128, 128] [out, in]
    bo = _f32(w["bo"])   # [128]

    q = (zn @ wq.T).reshape(L, L, H, D).transpose(0, 2, 1, 3)
    k = (zn @ wk.T).reshape(L, L, H, D).transpose(0, 2, 1, 3)
    v = (zn @ wv.T).reshape(L, L, H, D).transpose(0, 2, 1, 3)
    g = (zn @ wg.T).reshape(L, L, H, D).transpose(0, 2, 1, 3)
    bias = np.einsum("ijc,hc->hij", zn, wb, optimize=True).astype(_ORACLE_DTYPE)
    bias = np.where(pair_ok[None, :, :], bias, 0.0)

    phys = np.broadcast_to(sm[None, :], (L, L)).copy()
    live = np.where(sm[:, None], sm[None, :], False)
    og, _ = _msa_attn_fwd_bwd_core(q, k, v, g, gb, bias, phys, live)
    og_flat = og.transpose(0, 2, 1, 3).reshape(L, L, C)
    upd = og_flat @ wo.T + bo
    y_work = np.where(pair_ok[:, :, None], z_safe + upd, 0.0).astype(_ORACLE_DTYPE)
    z_out = np.transpose(y_work, (1, 0, 2)) if ending else y_work

    if dz_out is None:
        return z_out, None
    dy = np.transpose(_f32(dz_out), (1, 0, 2)) if ending else _f32(dz_out)
    dy = np.where(pair_ok[:, :, None], dy, 0.0)
    dog_flat = dy @ wo
    dog = dog_flat.reshape(L, L, H, D).transpose(0, 2, 1, 3)
    _, grads = _msa_attn_fwd_bwd_core(q, k, v, g, gb, bias, phys, live, do_gated=dog)
    assert grads is not None
    dq, dk, dv, dg, dbias = grads
    assert dbias is not None
    dq_f = dq.transpose(0, 2, 1, 3).reshape(L, L, C)
    dk_f = dk.transpose(0, 2, 1, 3).reshape(L, L, C)
    dv_f = dv.transpose(0, 2, 1, 3).reshape(L, L, C)
    dg_f = dg.transpose(0, 2, 1, 3).reshape(L, L, C)
    dzn = dq_f @ wq + dk_f @ wk + dv_f @ wv + dg_f @ wg
    dzn = dzn + np.einsum("hij,hc->ijc", np.where(pair_ok[None, :, :], dbias, 0.0), wb, optimize=True).astype(_ORACLE_DTYPE)
    dz_work = np.where(pair_ok[:, :, None], dy + _ln_bwd(dzn, ln_c), 0.0).astype(_ORACLE_DTYPE)
    dz_in = np.transpose(dz_work, (1, 0, 2)) if ending else dz_work
    return z_out, dz_in


def evoformer_block_fwd_bwd_fp32(
    m_in: np.ndarray,
    z_in: np.ndarray,
    blk: Mapping[str, Mapping[str, np.ndarray]],
    seq_mask: np.ndarray,
    msa_mask: np.ndarray,
    *,
    opm_first: bool,
    eps: float = DEFAULT_EPS,
    dm_out: np.ndarray | None = None,
    dz_out: np.ndarray | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    sm = _f32(seq_mask) > 0.5
    pair_ok = sm[:, None] & sm[None, :]
    m0, z0 = _f32(m_in), _f32(z_in)
    if opm_first:
        z1, _ = opm_fwd_bwd_fp32(m0, z0, blk["opm"], seq_mask, msa_mask, eps=eps)
        m1, _ = msa_row_fwd_bwd_fp32(m0, z1, blk["msa_row"], seq_mask, msa_mask, eps=eps)
        m2, _ = msa_col_fwd_bwd_fp32(m1, blk["msa_col"], seq_mask, msa_mask, eps=eps)
        m3, _ = transition_fwd_bwd_fp32(m2, blk["msa_trans"], np.broadcast_to(sm[None, :], m0.shape[:2]), eps=eps)
    else:
        m1, _ = msa_row_fwd_bwd_fp32(m0, z0, blk["msa_row"], seq_mask, msa_mask, eps=eps)
        m2, _ = msa_col_fwd_bwd_fp32(m1, blk["msa_col"], seq_mask, msa_mask, eps=eps)
        m3, _ = transition_fwd_bwd_fp32(m2, blk["msa_trans"], np.broadcast_to(sm[None, :], m0.shape[:2]), eps=eps)
        z1, _ = opm_fwd_bwd_fp32(m3, z0, blk["opm"], seq_mask, msa_mask, eps=eps)

    z2, _ = trimul_fwd_bwd_fp32(z1, blk["tm_out"], seq_mask, outgoing=True, eps_in=eps, eps_out=eps)
    z3, _ = trimul_fwd_bwd_fp32(z2, blk["tm_in"], seq_mask, outgoing=False, eps_in=eps, eps_out=eps)
    z4, _ = triattn_fwd_bwd_fp32(z3, blk["ta_start"], seq_mask, ending=False, eps=eps)
    z5, _ = triattn_fwd_bwd_fp32(z4, blk["ta_end"], seq_mask, ending=True, eps=eps)
    z6, _ = transition_fwd_bwd_fp32(z5, blk["pair_trans"], pair_ok, eps=eps)

    if dm_out is None or dz_out is None:
        return (m3, z6), None

    _, dz5 = transition_fwd_bwd_fp32(z5, blk["pair_trans"], pair_ok, eps=eps, dy_out=dz_out)
    assert dz5 is not None
    _, dz4 = triattn_fwd_bwd_fp32(z4, blk["ta_end"], seq_mask, ending=True, eps=eps, dz_out=dz5)
    assert dz4 is not None
    _, dz3 = triattn_fwd_bwd_fp32(z3, blk["ta_start"], seq_mask, ending=False, eps=eps, dz_out=dz4)
    assert dz3 is not None
    _, dz2 = trimul_fwd_bwd_fp32(z2, blk["tm_in"], seq_mask, outgoing=False, eps_in=eps, eps_out=eps, dz_out=dz3)
    assert dz2 is not None
    _, dz1 = trimul_fwd_bwd_fp32(z1, blk["tm_out"], seq_mask, outgoing=True, eps_in=eps, eps_out=eps, dz_out=dz2)
    assert dz1 is not None

    msa_valid = np.broadcast_to(sm[None, :], m0.shape[:2])
    if opm_first:
        _, dm2 = transition_fwd_bwd_fp32(m2, blk["msa_trans"], msa_valid, eps=eps, dy_out=dm_out)
        assert dm2 is not None
        _, dm1 = msa_col_fwd_bwd_fp32(m1, blk["msa_col"], seq_mask, msa_mask, eps=eps, dm_out=dm2)
        assert dm1 is not None
        _, mr_grads = msa_row_fwd_bwd_fp32(m0, z1, blk["msa_row"], seq_mask, msa_mask, eps=eps, dm_out=dm1)
        assert mr_grads is not None
        dm0_mr, dz1_mr = mr_grads
        _, opm_grads = opm_fwd_bwd_fp32(m0, z0, blk["opm"], seq_mask, msa_mask, eps=eps, dz_out=dz1 + dz1_mr)
        assert opm_grads is not None
        dm0_opm, dz0 = opm_grads
        dm0 = (dm0_mr + dm0_opm).astype(_ORACLE_DTYPE)
    else:
        _, opm_grads = opm_fwd_bwd_fp32(m3, z0, blk["opm"], seq_mask, msa_mask, eps=eps, dz_out=dz1)
        assert opm_grads is not None
        dm3_opm, dz0_opm = opm_grads
        _, dm2 = transition_fwd_bwd_fp32(m2, blk["msa_trans"], msa_valid, eps=eps, dy_out=_f32(dm_out) + dm3_opm)
        assert dm2 is not None
        _, dm1 = msa_col_fwd_bwd_fp32(m1, blk["msa_col"], seq_mask, msa_mask, eps=eps, dm_out=dm2)
        assert dm1 is not None
        _, mr_grads = msa_row_fwd_bwd_fp32(m0, z0, blk["msa_row"], seq_mask, msa_mask, eps=eps, dm_out=dm1)
        assert mr_grads is not None
        dm0, dz0_mr = mr_grads
        dz0 = (dz0_opm + dz0_mr).astype(_ORACLE_DTYPE)

    return (m3, z6), (dm0, dz0)


def evoformer_stack_fwd_bwd_fp32(
    m_in: np.ndarray,
    z_in: np.ndarray,
    blocks: list[Mapping[str, Mapping[str, np.ndarray]]],
    seq_mask: np.ndarray,
    msa_mask: np.ndarray,
    *,
    opm_first: bool,
    eps: float = DEFAULT_EPS,
    dm_out: np.ndarray | None = None,
    dz_out: np.ndarray | None = None,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray] | None]:
    cur_m, cur_z = _f32(m_in), _f32(z_in)
    saved: list[tuple[np.ndarray, np.ndarray]] = []
    for blk in blocks:
        saved.append((cur_m, cur_z))
        (cur_m, cur_z), _ = evoformer_block_fwd_bwd_fp32(
            cur_m, cur_z, blk, seq_mask, msa_mask, opm_first=opm_first, eps=eps
        )
    if dm_out is None or dz_out is None:
        return (cur_m, cur_z), None
    g_m, g_z = _f32(dm_out), _f32(dz_out)
    for blk, (m_b, z_b) in zip(reversed(blocks), reversed(saved), strict=True):
        _, grads = evoformer_block_fwd_bwd_fp32(
            m_b, z_b, blk, seq_mask, msa_mask, opm_first=opm_first, eps=eps, dm_out=g_m, dz_out=g_z
        )
        assert grads is not None
        g_m, g_z = grads
    return (cur_m, cur_z), (g_m, g_z)


# ---------------------------------------------------------------------------
# Weight Extraction & Synthetic Random Block Generator
# ---------------------------------------------------------------------------

def make_synthetic_block(seed: int = 0, *, scale: float = 0.05) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)

    def _w(shape: tuple[int, ...], s: float = scale) -> np.ndarray:
        return (rng.standard_normal(shape) * s).astype(np.float32)

    def _ln(c: int) -> tuple[np.ndarray, np.ndarray]:
        return (1.0 + 0.05 * rng.standard_normal((c,))).astype(np.float32), (0.02 * rng.standard_normal((c,))).astype(np.float32)

    def _tm() -> dict[str, np.ndarray]:
        lis, lio = _ln(128)
        los, loo = _ln(128)
        return {
            "ln_in_scale": lis, "ln_in_offset": lio,
            "ln_out_scale": los, "ln_out_offset": loo,
            "w_proj": _w((256, 128)), "b_proj": _w((256,), 0.01),
            "w_gate": _w((256, 128)), "b_gate": _w((256,), 0.01),
            "w_out": _w((128, 128)), "b_out": _w((128,), 0.01),
            "w_gout": _w((128, 128)), "b_gout": _w((128,), 0.01),
        }

    def _ta() -> dict[str, np.ndarray]:
        ls, lo = _ln(128)
        return {
            "ln_scale": ls, "ln_offset": lo,
            "wq": _w((128, 128)), "wk": _w((128, 128)),
            "wv": _w((128, 128)), "wg": _w((128, 128)),
            "wb": _w((4, 128)), "gb": _w((128,), 0.05),
            "wo": _w((128, 128)), "bo": _w((128,), 0.01),
        }

    def _tr(c: int) -> dict[str, np.ndarray]:
        ls, lo = _ln(c)
        return {
            "ln_scale": ls, "ln_offset": lo,
            "w1": _w((c, 4 * c)), "b1": _w((4 * c,), 0.01),
            "w2": _w((4 * c, c)), "b2": _w((c,), 0.01),
        }

    os_, oo_ = _ln(256)
    ms_, mo_ = _ln(256)
    zs_, zo_ = _ln(128)
    cs_, co_ = _ln(256)
    return {
        "opm": {
            "ln_scale": os_, "ln_offset": oo_,
            "left_w": _w((256, 32)), "right_w": _w((256, 32)),
            "left_b": _w((32,), 0.01), "right_b": _w((32,), 0.01),
            "out_w": _w((32, 32, 128), scale * 0.5), "out_b": _w((128,), 0.01),
        },
        "msa_row": {
            "ln_m_scale": ms_, "ln_m_offset": mo_,
            "ln_z_scale": zs_, "ln_z_offset": zo_,
            "qkvg": _w((4, 256, 256)), "feat_2d": _w((128, 8)),
            "gb": _w((256,), 0.05), "wo": _w((256, 256)), "bo": _w((256,), 0.01),
        },
        "msa_col": {
            "ln_m_scale": cs_, "ln_m_offset": co_,
            "qkvg": _w((4, 256, 256)), "gb": _w((256,), 0.05),
            "wo": _w((256, 256)), "bo": _w((256,), 0.01),
        },
        "msa_trans": _tr(256),
        "tm_out": _tm(),
        "tm_in": _tm(),
        "ta_start": _ta(),
        "ta_end": _ta(),
        "pair_trans": _tr(128),
    }


def _nested_params_from_npz(path: Path) -> dict[str, dict[str, np.ndarray]]:
    data = np.load(str(path), allow_pickle=False)
    nested: dict[str, dict[str, np.ndarray]] = {}
    for k in data.files:
        if "//" in k:
            mod, pname = k.rsplit("//", 1)
        elif "/" in k:
            mod, pname = k.rsplit("/", 1)
        else:
            continue
        nested.setdefault(mod, {})[pname] = np.asarray(data[k])
    return nested


def _is_multimer_params(params: Mapping[str, Mapping[str, Any]]) -> bool:
    return f"{EVO_SCOPE}/triangle_multiplication_outgoing/projection" in params


def extract_evo_blocks_from_params(
    params: Mapping[str, Mapping[str, Any]],
    num_blocks: int,
) -> tuple[list[dict[str, dict[str, np.ndarray]]], bool]:
    """Convert Haiku nested AF2 params dict into per-block FP32 dicts + ``opm_first`` flag."""
    opm_first = _is_multimer_params(params)

    def _get(rel: str) -> Mapping[str, Any] | None:
        return params.get(f"{EVO_SCOPE}/{rel}")

    def _tm_blk(name: str, bi: int) -> dict[str, np.ndarray]:
        p_proj = _get(f"{name}/projection")
        if p_proj is not None:
            ln_i = _get(f"{name}/left_norm_input")
            ln_o = _get(f"{name}/center_norm")
            gate = _get(f"{name}/gate")
            assert ln_i is not None and ln_o is not None and gate is not None
            wp = _f32(p_proj["weights"][bi]).T
            bp = _f32(p_proj["bias"][bi])
            wg = _f32(gate["weights"][bi]).T
            bg = _f32(gate["bias"][bi])
        else:
            ln_i = _get(f"{name}/layer_norm_input")
            ln_o = _get(f"{name}/center_layer_norm")
            lp = _get(f"{name}/left_projection")
            rp = _get(f"{name}/right_projection")
            lg = _get(f"{name}/left_gate")
            rg = _get(f"{name}/right_gate")
            assert all(x is not None for x in (ln_i, ln_o, lp, rp, lg, rg))
            wp = np.concatenate([_f32(lp["weights"][bi]), _f32(rp["weights"][bi])], axis=-1).T
            bp = np.concatenate([_f32(lp["bias"][bi]), _f32(rp["bias"][bi])], axis=-1)
            wg = np.concatenate([_f32(lg["weights"][bi]), _f32(rg["weights"][bi])], axis=-1).T
            bg = np.concatenate([_f32(lg["bias"][bi]), _f32(rg["bias"][bi])], axis=-1)
        op = _get(f"{name}/output_projection")
        gl = _get(f"{name}/gating_linear")
        assert op is not None and gl is not None and ln_i is not None and ln_o is not None
        return {
            "ln_in_scale": _f32(ln_i["scale"][bi]),
            "ln_in_offset": _f32(ln_i["offset"][bi]),
            "ln_out_scale": _f32(ln_o["scale"][bi]),
            "ln_out_offset": _f32(ln_o["offset"][bi]),
            "w_proj": wp, "b_proj": bp,
            "w_gate": wg, "b_gate": bg,
            "w_out": _f32(op["weights"][bi]).T, "b_out": _f32(op["bias"][bi]),
            "w_gout": _f32(gl["weights"][bi]).T, "b_gout": _f32(gl["bias"][bi]),
        }

    def _ta_blk(name: str, bi: int) -> dict[str, np.ndarray]:
        attn = _get(f"{name}/attention")
        qn = _get(f"{name}/query_norm")
        root = _get(name)
        assert attn is not None and qn is not None and root is not None
        return {
            "ln_scale": _f32(qn["scale"][bi]),
            "ln_offset": _f32(qn["offset"][bi]),
            "wq": _f32(attn["query_w"][bi]).reshape(128, 128).T,
            "wk": _f32(attn["key_w"][bi]).reshape(128, 128).T,
            "wv": _f32(attn["value_w"][bi]).reshape(128, 128).T,
            "wg": _f32(attn["gating_w"][bi]).reshape(128, 128).T,
            "wb": _f32(root["feat_2d_weights"][bi]).T,
            "gb": _f32(attn["gating_b"][bi]).reshape(128),
            "wo": _f32(attn["output_w"][bi]).reshape(128, 128).T,
            "bo": _f32(attn["output_b"][bi]),
        }

    def _tr_blk(name: str, bi: int) -> dict[str, np.ndarray]:
        ln = _get(f"{name}/input_layer_norm")
        t1 = _get(f"{name}/transition1")
        t2 = _get(f"{name}/transition2")
        assert ln is not None and t1 is not None and t2 is not None
        return {
            "ln_scale": _f32(ln["scale"][bi]), "ln_offset": _f32(ln["offset"][bi]),
            "w1": _f32(t1["weights"][bi]), "b1": _f32(t1["bias"][bi]),
            "w2": _f32(t2["weights"][bi]), "b2": _f32(t2["bias"][bi]),
        }

    opm_ln = _get("outer_product_mean/layer_norm_input")
    opm_lp = _get("outer_product_mean/left_projection")
    opm_rp = _get("outer_product_mean/right_projection")
    opm_root = _get("outer_product_mean")
    mr_ln_m = _get("msa_row_attention_with_pair_bias/query_norm")
    mr_ln_z = _get("msa_row_attention_with_pair_bias/feat_2d_norm")
    mr_root = _get("msa_row_attention_with_pair_bias")
    mr_attn = _get("msa_row_attention_with_pair_bias/attention")
    mc_ln_m = _get("msa_column_attention/query_norm")
    mc_attn = _get("msa_column_attention/attention")
    assert all(
        x is not None
        for x in (opm_ln, opm_lp, opm_rp, opm_root, mr_ln_m, mr_ln_z, mr_root, mr_attn, mc_ln_m, mc_attn)
    )

    blocks: list[dict[str, dict[str, np.ndarray]]] = []
    for bi in range(int(num_blocks)):
        blocks.append({
            "opm": {
                "ln_scale": _f32(opm_ln["scale"][bi]), "ln_offset": _f32(opm_ln["offset"][bi]),
                "left_w": _f32(opm_lp["weights"][bi]), "right_w": _f32(opm_rp["weights"][bi]),
                "left_b": _f32(opm_lp["bias"][bi]), "right_b": _f32(opm_rp["bias"][bi]),
                "out_w": _f32(opm_root["output_w"][bi]), "out_b": _f32(opm_root["output_b"][bi]),
            },
            "msa_row": {
                "ln_m_scale": _f32(mr_ln_m["scale"][bi]), "ln_m_offset": _f32(mr_ln_m["offset"][bi]),
                "ln_z_scale": _f32(mr_ln_z["scale"][bi]), "ln_z_offset": _f32(mr_ln_z["offset"][bi]),
                "qkvg": np.stack([
                    _f32(mr_attn["query_w"][bi]).reshape(256, 256),
                    _f32(mr_attn["key_w"][bi]).reshape(256, 256),
                    _f32(mr_attn["value_w"][bi]).reshape(256, 256),
                    _f32(mr_attn["gating_w"][bi]).reshape(256, 256),
                ], axis=0),
                "feat_2d": _f32(mr_root["feat_2d_weights"][bi]),
                "gb": _f32(mr_attn["gating_b"][bi]).reshape(256),
                "wo": _f32(mr_attn["output_w"][bi]).reshape(256, 256),
                "bo": _f32(mr_attn["output_b"][bi]),
            },
            "msa_col": {
                "ln_m_scale": _f32(mc_ln_m["scale"][bi]), "ln_m_offset": _f32(mc_ln_m["offset"][bi]),
                "qkvg": np.stack([
                    _f32(mc_attn["query_w"][bi]).reshape(256, 256),
                    _f32(mc_attn["key_w"][bi]).reshape(256, 256),
                    _f32(mc_attn["value_w"][bi]).reshape(256, 256),
                    _f32(mc_attn["gating_w"][bi]).reshape(256, 256),
                ], axis=0),
                "gb": _f32(mc_attn["gating_b"][bi]).reshape(256),
                "wo": _f32(mc_attn["output_w"][bi]).reshape(256, 256),
                "bo": _f32(mc_attn["output_b"][bi]),
            },
            "msa_trans": _tr_blk("msa_transition", bi),
            "tm_out": _tm_blk("triangle_multiplication_outgoing", bi),
            "tm_in": _tm_blk("triangle_multiplication_incoming", bi),
            "ta_start": _ta_blk("triangle_attention_starting_node", bi),
            "ta_end": _ta_blk("triangle_attention_ending_node", bi),
            "pair_trans": _tr_blk("pair_transition", bi),
        })
    return blocks, opm_first


def discover_weight_file(filename: str, weights_dir: str | None = None) -> Path | None:
    candidates: list[Path] = []
    if weights_dir:
        candidates.append(Path(weights_dir))
    for env_key in ("AF2_WEIGHTS_DIR", "COLABFOLD_PARAMS_DIR", "ALPHAFOLD_PARAMS_DIR"):
        ev = os.environ.get(env_key)
        if ev:
            candidates.append(Path(ev))
    candidates.extend(DEFAULT_WEIGHT_SEARCH_DIRS)
    for d in candidates:
        p = d / filename
        if p.is_file():
            return p
    return None


def finite_diff_check_sublayer(
    name: str,
    fwd_fn: Callable[[np.ndarray], np.ndarray],
    analytic_vjp_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    cotangent: np.ndarray,
    *,
    seed: int = 123,
    fd_eps: float = 1e-5,
) -> dict[str, float]:
    """Central finite-difference directional derivative check in FP64 against the exact FP32 VJP."""
    rng = np.random.default_rng(seed)
    dx = rng.standard_normal(x.shape).astype(np.float64)
    dx_norm = float(np.linalg.norm(dx))
    if dx_norm > 0.0:
        dx = dx / dx_norm
    grad = analytic_vjp_fn(cotangent)
    dir_ana = float(np.sum(grad.astype(np.float64) * dx))
    x64 = x.astype(np.float64)
    cot64 = cotangent.astype(np.float64)
    with _use_oracle_dtype(np.float64):
        y_pos = fwd_fn(x64 + fd_eps * dx)
        y_neg = fwd_fn(x64 - fd_eps * dx)
    l_pos = float(np.sum(y_pos.astype(np.float64) * cot64))
    l_neg = float(np.sum(y_neg.astype(np.float64) * cot64))
    dir_fd = (l_pos - l_neg) / (2.0 * fd_eps)
    denom = max(abs(dir_fd), abs(dir_ana), 1e-6)
    return {
        "sublayer": name,
        "analytic": dir_ana,
        "finite_diff": dir_fd,
        "abs_err": abs(dir_ana - dir_fd),
        "rel_err": abs(dir_ana - dir_fd) / denom,
    }


def run_cpu_selftest(length: int = 16, n_msa: int = 3, pad_tail: int = 3) -> dict[str, Any]:
    """Self-verify all 9 pure-NumPy FP32 sublayers + full block VJP via central finite diffs."""
    rng = np.random.default_rng(42)
    m = (rng.standard_normal((n_msa, length, 256)) * 0.5).astype(np.float32)
    z = (rng.standard_normal((length, length, 128)) * 0.5).astype(np.float32)
    seq_mask = np.ones((length,), dtype=np.float32)
    if pad_tail > 0:
        seq_mask[length - pad_tail :] = 0.0
    msa_mask = np.broadcast_to(seq_mask[None, :], (n_msa, length)).copy()
    if n_msa >= 3 and length > pad_tail + 2:
        msa_mask[n_msa - 1, 1] = 0.0  # exercise logical MSA hole too
    dm = (rng.standard_normal(m.shape) * 0.3).astype(np.float32)
    dz = (rng.standard_normal(z.shape) * 0.3).astype(np.float32)
    blk = make_synthetic_block(seed=7)
    sm_b = seq_mask > 0.5
    pair_ok = sm_b[:, None] & sm_b[None, :]
    msa_ok = np.broadcast_to(sm_b[None, :], (n_msa, length))

    checks: list[dict[str, Any]] = []
    checks.append(finite_diff_check_sublayer(
        "opm_wrt_m",
        lambda x: opm_fwd_bwd_fp32(x, z, blk["opm"], seq_mask, msa_mask)[0],
        lambda g: opm_fwd_bwd_fp32(m, z, blk["opm"], seq_mask, msa_mask, dz_out=g)[1][0],
        m, dz,
    ))
    checks.append(finite_diff_check_sublayer(
        "opm_wrt_z",
        lambda x: opm_fwd_bwd_fp32(m, x, blk["opm"], seq_mask, msa_mask)[0],
        lambda g: opm_fwd_bwd_fp32(m, z, blk["opm"], seq_mask, msa_mask, dz_out=g)[1][1],
        z, dz,
    ))
    checks.append(finite_diff_check_sublayer(
        "msa_row_wrt_m",
        lambda x: msa_row_fwd_bwd_fp32(x, z, blk["msa_row"], seq_mask, msa_mask)[0],
        lambda g: msa_row_fwd_bwd_fp32(m, z, blk["msa_row"], seq_mask, msa_mask, dm_out=g)[1][0],
        m, dm,
    ))
    checks.append(finite_diff_check_sublayer(
        "msa_row_wrt_z",
        lambda x: msa_row_fwd_bwd_fp32(m, x, blk["msa_row"], seq_mask, msa_mask)[0],
        lambda g: msa_row_fwd_bwd_fp32(m, z, blk["msa_row"], seq_mask, msa_mask, dm_out=g)[1][1],
        z, dm,
    ))
    checks.append(finite_diff_check_sublayer(
        "msa_col_wrt_m",
        lambda x: msa_col_fwd_bwd_fp32(x, blk["msa_col"], seq_mask, msa_mask)[0],
        lambda g: msa_col_fwd_bwd_fp32(m, blk["msa_col"], seq_mask, msa_mask, dm_out=g)[1],
        m, dm,
    ))
    checks.append(finite_diff_check_sublayer(
        "msa_trans_wrt_m",
        lambda x: transition_fwd_bwd_fp32(x, blk["msa_trans"], msa_ok)[0],
        lambda g: transition_fwd_bwd_fp32(m, blk["msa_trans"], msa_ok, dy_out=g)[1],
        m, dm,
    ))
    checks.append(finite_diff_check_sublayer(
        "tm_out_wrt_z",
        lambda x: trimul_fwd_bwd_fp32(x, blk["tm_out"], seq_mask, outgoing=True)[0],
        lambda g: trimul_fwd_bwd_fp32(z, blk["tm_out"], seq_mask, outgoing=True, dz_out=g)[1],
        z, dz,
    ))
    checks.append(finite_diff_check_sublayer(
        "tm_in_wrt_z",
        lambda x: trimul_fwd_bwd_fp32(x, blk["tm_in"], seq_mask, outgoing=False)[0],
        lambda g: trimul_fwd_bwd_fp32(z, blk["tm_in"], seq_mask, outgoing=False, dz_out=g)[1],
        z, dz,
    ))
    checks.append(finite_diff_check_sublayer(
        "ta_start_wrt_z",
        lambda x: triattn_fwd_bwd_fp32(x, blk["ta_start"], seq_mask, ending=False)[0],
        lambda g: triattn_fwd_bwd_fp32(z, blk["ta_start"], seq_mask, ending=False, dz_out=g)[1],
        z, dz,
    ))
    checks.append(finite_diff_check_sublayer(
        "ta_end_wrt_z",
        lambda x: triattn_fwd_bwd_fp32(x, blk["ta_end"], seq_mask, ending=True)[0],
        lambda g: triattn_fwd_bwd_fp32(z, blk["ta_end"], seq_mask, ending=True, dz_out=g)[1],
        z, dz,
    ))
    checks.append(finite_diff_check_sublayer(
        "pair_trans_wrt_z",
        lambda x: transition_fwd_bwd_fp32(x, blk["pair_trans"], pair_ok)[0],
        lambda g: transition_fwd_bwd_fp32(z, blk["pair_trans"], pair_ok, dy_out=g)[1],
        z, dz,
    ))

    for opm_first in (True, False):
        tag = "multimer" if opm_first else "monomer"
        checks.append(finite_diff_check_sublayer(
            f"full_block_{tag}_wrt_m",
            lambda x, of=opm_first: evoformer_block_fwd_bwd_fp32(x, z, blk, seq_mask, msa_mask, opm_first=of)[0][0],
            lambda g, of=opm_first: evoformer_block_fwd_bwd_fp32(
                m, z, blk, seq_mask, msa_mask, opm_first=of, dm_out=g, dz_out=np.zeros_like(z)
            )[1][0],
            m, dm,
        ))
        checks.append(finite_diff_check_sublayer(
            f"full_block_{tag}_wrt_z",
            lambda x, of=opm_first: evoformer_block_fwd_bwd_fp32(m, x, blk, seq_mask, msa_mask, opm_first=of)[0][1],
            lambda g, of=opm_first: evoformer_block_fwd_bwd_fp32(
                m, z, blk, seq_mask, msa_mask, opm_first=of, dm_out=np.zeros_like(m), dz_out=g
            )[1][1],
            z, dz,
        ))
    return {"length": length, "n_msa": n_msa, "pad_tail": pad_tail, "checks": checks}


# ---------------------------------------------------------------------------
# GPU / JAX Parity & Guard Verification Harness
# ---------------------------------------------------------------------------

def _configure_env(overrides: Mapping[str, str | None]) -> dict[str, str | None]:
    prev = {k: os.environ.get(k) for k in overrides}
    for k, v in overrides.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return prev


def _restore_env(prev: Mapping[str, str | None]) -> None:
    for k, v in prev.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _maybe_crosscheck_haiku_nb1(
    params_nested: Mapping[str, Mapping[str, Any]],
    m_np: np.ndarray,
    z_np: np.ndarray,
    sm_np: np.ndarray,
    mm_np: np.ndarray,
    fp32_out: tuple[np.ndarray, np.ndarray],
    opm_first: bool,
) -> dict[str, Any]:
    """Optional DeepMind Haiku EvoformerIteration check (targets <= 1e-5 on nb=1)."""
    try:
        import inspect
        import haiku as hk  # type: ignore
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore
        from alphafold.model import config as af_cfg  # type: ignore
        from alphafold.model import modules as mod_s  # type: ignore
        cfg_name = "model_1_multimer_v3" if opm_first else "model_1_ptm"
        cfg = af_cfg.model_config(cfg_name)
        evo_cfg = cfg.model.embeddings_and_evoformer.evoformer
        gc = cfg.model.global_config
        cls = mod_s.EvoformerIteration
    except Exception as exc:
        return {"skipped": True, "reason": f"haiku/alphafold unavailable: {type(exc).__name__}: {exc}"}

    call_params = inspect.signature(cls.__call__).parameters
    train_kw = {"use_dropout": False} if "use_dropout" in call_params else {"is_training": False}

    def _fn(m_a, z_a, mm_a, sm_a):
        pm = sm_a[:, None] * sm_a[None, :]
        mod = cls(evo_cfg, gc, is_extra_msa=False)
        return mod({"msa": m_a, "pair": z_a}, {"msa": mm_a, "pair": pm}, **train_kw)

    t_fn = hk.transform(_fn)
    sub_p = {}
    for k, v in params_nested.items():
        if k.startswith(EVO_SCOPE):
            rel = "evoformer_iteration" + k[len(EVO_SCOPE) :]
            sub_p[rel] = {pn: jnp.asarray(pv[0], jnp.float32) for pn, pv in v.items()}
    rng = jax.random.PRNGKey(0)
    with jax.default_matmul_precision("highest"):
        out = t_fn.apply(sub_p, rng, jnp.asarray(m_np), jnp.asarray(z_np), jnp.asarray(mm_np), jnp.asarray(sm_np))
    m_hk = np.asarray(out["msa"], dtype=np.float32)
    z_hk = np.asarray(out["pair"], dtype=np.float32)
    return {
        "skipped": False,
        "m": compare_arrays(fp32_out[0], m_hk),
        "z": compare_arrays(fp32_out[1], z_hk),
    }


def _slice_block_params(params: Mapping[str, Mapping[str, np.ndarray]], nb: int) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for k, v in params.items():
        if k.startswith(EVO_SCOPE):
            out[k] = {pn: np.asarray(pv[:nb]) for pn, pv in v.items()}
    return out


def _run_gpu_suite(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("XLA_FLAGS", "--xla_gpu_deterministic_ops=true")
    try:
        import jax  # type: ignore
        import jax.numpy as jnp  # type: ignore
        from ariax_formers.jax import trunk_ops  # type: ignore
    except Exception as exc:
        raise RuntimeError(f"GPU mode requires JAX + ariax_formers CUDA build: {type(exc).__name__}: {exc}") from exc

    if jax.default_backend() != "gpu":
        raise RuntimeError(f"GPU mode requires CUDA backend, got {jax.default_backend()!r}")

    modes = (
        ["bf16", "hybb_tape", "mxfp8_guarded"]
        if args.mode == "all"
        else [m.strip() for m in args.mode.split(",") if m.strip()]
    )
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    block_counts = [int(x) for x in args.blocks.split(",") if x.strip()]
    deep_msa_s_list = [int(x) for x in args.deep_msa_s.split(",") if x.strip()]

    mode_envs: dict[str, dict[str, str | None]] = {
        "bf16": {"AFM_FP8": "0", "AFM_FP8_TAPE": "0", "AFM_FP8_TM": None, "AFM_FP8_BWD_UNSAFE": "0"},
        "hybb_tape": {"AFM_FP8": "0", "AFM_FP8_TAPE": "1", "AFM_FP8_TM": None, "AFM_FP8_BWD_UNSAFE": "0"},
        "mxfp8_guarded": {"AFM_FP8": "1", "AFM_FP8_TAPE": "1", "AFM_FP8_TM": "1", "AFM_FP8_BWD_UNSAFE": "0"},
        "mxfp8_unsafe": {"AFM_FP8": "1", "AFM_FP8_TAPE": "1", "AFM_FP8_TM": "1", "AFM_FP8_BWD_UNSAFE": "1"},
    }

    report: dict[str, Any] = {"backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()], "models": {}}
    model_specs = (
        ("multimer_v3", "params_model_1_multimer_v3.npz", True),
        ("monomer_ptm", "params_model_1_ptm.npz", False),
    )

    for model_name, filename, expected_opm_first in model_specs:
        wpath = discover_weight_file(filename, args.weights_dir)
        if wpath is None:
            report["models"][model_name] = {"skipped": True, "reason": f"{filename} not found"}
            continue
        params_nested = _nested_params_from_npz(wpath)
        all_blocks, opm_first = extract_evo_blocks_from_params(params_nested, max(block_counts))
        assert opm_first == expected_opm_first, f"{model_name}: opm_first={opm_first} != {expected_opm_first}"
        m_report: dict[str, Any] = {"weights": str(wpath), "opm_first": opm_first, "sublayer_nb1": {}, "stacks": {}, "deep_msa": {}}

        # 1) nb=1 per-sublayer isolation + optional Haiku cross-check
        rng = np.random.default_rng(100)
        l_sub, s_sub = 32, 3
        m_sub = (rng.standard_normal((s_sub, l_sub, 256)) * 0.5).astype(np.float32)
        z_sub = (rng.standard_normal((l_sub, l_sub, 128)) * 0.5).astype(np.float32)
        sm_sub = np.ones((l_sub,), dtype=np.float32)
        mm_sub = np.ones((s_sub, l_sub), dtype=np.float32)
        dm_sub = (rng.standard_normal(m_sub.shape) * 0.25).astype(np.float32)
        dz_sub = (rng.standard_normal(z_sub.shape) * 0.25).astype(np.float32)
        fp32_nb1_out, fp32_nb1_grad = evoformer_block_fwd_bwd_fp32(
            m_sub, z_sub, all_blocks[0], sm_sub, mm_sub, opm_first=opm_first, dm_out=dm_sub, dz_out=dz_sub
        )
        m_report["sublayer_nb1"]["haiku_crosscheck"] = _maybe_crosscheck_haiku_nb1(
            params_nested, m_sub, z_sub, sm_sub, mm_sub, fp32_nb1_out, opm_first
        )
        m_report["sublayer_nb1"]["finite_diff_self"] = run_cpu_selftest(length=16, n_msa=s_sub, pad_tail=2)

        # 2) Stack checks across nb in block_counts and L in lengths
        for nb in block_counts:
            sub_params = _slice_block_params(params_nested, nb)
            blocks_nb = all_blocks[:nb]
            m_report["stacks"][f"nb{nb}"] = {}
            for L in lengths:
                rng_l = np.random.default_rng(1000 + nb * 31 + L)
                S = 2 if opm_first else 3
                m0 = (rng_l.standard_normal((S, L, 256)) * 0.5).astype(np.float32)
                z0 = (rng_l.standard_normal((L, L, 128)) * 0.5).astype(np.float32)
                sm = np.ones((L,), dtype=np.float32)
                mm = np.ones((S, L), dtype=np.float32)
                dm_cot = (rng_l.standard_normal(m0.shape) * 0.1).astype(np.float32)
                dz_cot = (rng_l.standard_normal(z0.shape) * 0.1).astype(np.float32)

                ref_out, ref_grad = evoformer_stack_fwd_bwd_fp32(
                    m0, z0, blocks_nb, sm, mm, opm_first=opm_first, dm_out=dm_cot, dz_out=dz_cot
                )
                assert ref_grad is not None
                cell: dict[str, Any] = {}
                bf16_ref: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

                for mode in modes:
                    prev_env = _configure_env(mode_envs[mode])
                    try:
                        jnp_m = jnp.asarray(m0, jnp.bfloat16)
                        jnp_z = jnp.asarray(z0, jnp.bfloat16)
                        jnp_sm = jnp.asarray(sm, jnp.uint8)
                        jnp_mm = jnp.asarray(mm, jnp.uint8)
                        jnp_dm = jnp.asarray(dm_cot, jnp.bfloat16)
                        jnp_dz = jnp.asarray(dz_cot, jnp.bfloat16)
                        slab = trunk_ops.pack_model_evoformer_slab(sub_params, num_blocks=nb)

                        def _call(ma, za):
                            return trunk_ops.trunk_evoformer_stack(
                                ma, za, jnp_sm, jnp_mm, slab,
                                num_blocks=nb, opm_first=opm_first, use_dropout=False,
                            )

                        def _vjp_fn(ma, za):
                            out, pb = jax.vjp(_call, ma, za)
                            gm, gz = pb((jnp_dm, jnp_dz))
                            return out, (gm, gz)

                        # Warmup + repeat determinism check
                        (mo1, zo1), (gm1, gz1) = jax.jit(_vjp_fn)(jnp_m, jnp_z)
                        jax.block_until_ready((mo1, zo1, gm1, gz1))
                        t0 = time.perf_counter()
                        (mo2, zo2), (gm2, gz2) = jax.jit(_vjp_fn)(jnp_m, jnp_z)
                        jax.block_until_ready((mo2, zo2, gm2, gz2))
                        dt_ms = (time.perf_counter() - t0) * 1e3

                        mo_np = np.asarray(mo2.astype(jnp.float32))
                        zo_np = np.asarray(zo2.astype(jnp.float32))
                        gm_np = np.asarray(gm2.astype(jnp.float32))
                        gz_np = np.asarray(gz2.astype(jnp.float32))

                        entry: dict[str, Any] = {
                            "fwd_bwd_ms": round(dt_ms, 3),
                            "vs_fp32": {
                                "m": compare_arrays(mo_np, ref_out[0]),
                                "z": compare_arrays(zo_np, ref_out[1]),
                                "dm": compare_arrays(gm_np, ref_grad[0]),
                                "dz": compare_arrays(gz_np, ref_grad[1]),
                            },
                            "repeat_diff": {
                                "m_max_abs": float(np.max(np.abs(mo_np - np.asarray(mo1.astype(jnp.float32))))),
                                "z_max_abs": float(np.max(np.abs(zo_np - np.asarray(zo1.astype(jnp.float32))))),
                                "dm_rel_l2": _rel_l2(gm_np, np.asarray(gm1.astype(jnp.float32))),
                                "dz_rel_l2": _rel_l2(gz_np, np.asarray(gz1.astype(jnp.float32))),
                            },
                        }
                        if mode == "bf16":
                            bf16_ref = (mo_np, zo_np, gm_np, gz_np)
                        elif bf16_ref is not None:
                            entry["vs_bf16"] = {
                                "m": compare_arrays(mo_np, bf16_ref[0]),
                                "z": compare_arrays(zo_np, bf16_ref[1]),
                                "dm": compare_arrays(gm_np, bf16_ref[2]),
                                "dz": compare_arrays(gz_np, bf16_ref[3]),
                            }
                        if mode == "mxfp8_guarded" and bf16_ref is not None:
                            # Confirm F+B guard matches BF16 while nosave fwd still accepts AFM_FP8=1!
                            mo_ns, zo_ns = jax.jit(_call)(jnp_m, jnp_z)
                            jax.block_until_ready((mo_ns, zo_ns))
                            entry["nosave_vs_bf16"] = {
                                "m": compare_arrays(np.asarray(mo_ns.astype(jnp.float32)), bf16_ref[0]),
                                "z": compare_arrays(np.asarray(zo_ns.astype(jnp.float32)), bf16_ref[1]),
                            }
                        cell[mode] = entry
                    finally:
                        _restore_env(prev_env)
                m_report["stacks"][f"nb{nb}"][f"L{L}"] = cell

        # 3) Deep-MSA S=128 / S=129 multimer pass-0 exact parity vs FP32 reference
        if opm_first and deep_msa_s_list:
            nb_d = min(48, max(block_counts))
            sub_params_d = _slice_block_params(params_nested, nb_d)
            blocks_d = all_blocks[:nb_d]
            L_d = 457 if 457 in lengths else lengths[-1]
            for S_d in deep_msa_s_list:
                rng_d = np.random.default_rng(7000 + S_d)
                m_d = (rng_d.standard_normal((S_d, L_d, 256)) * 0.5).astype(np.float32)
                z_d = (rng_d.standard_normal((L_d, L_d, 128)) * 0.5).astype(np.float32)
                sm_d = np.ones((L_d,), dtype=np.float32)
                mm_d = np.ones((S_d, L_d), dtype=np.float32)
                (ref_md, ref_zd), _ = evoformer_stack_fwd_bwd_fp32(
                    m_d, z_d, blocks_d, sm_d, mm_d, opm_first=True
                )
                prev_env = _configure_env({"AFM_FP8": "0", "AFM_FP8_TAPE": "0", "AFM_DEEP_MSA_T0": "1"})
                try:
                    slab_d = trunk_ops.pack_model_evoformer_slab(sub_params_d, num_blocks=nb_d)
                    mo_d, zo_d = trunk_ops.trunk_evoformer_stack(
                        jnp.asarray(m_d, jnp.bfloat16), jnp.asarray(z_d, jnp.bfloat16),
                        jnp.asarray(sm_d, jnp.uint8), jnp.asarray(mm_d, jnp.uint8),
                        slab_d, num_blocks=nb_d, opm_first=True, use_dropout=False,
                        preset=0,
                    )
                    jax.block_until_ready((mo_d, zo_d))
                    m_report["deep_msa"][f"S{S_d}_L{L_d}_nb{nb_d}"] = {
                        "m": compare_arrays(np.asarray(mo_d.astype(jnp.float32)), ref_md),
                        "z": compare_arrays(np.asarray(zo_d.astype(jnp.float32)), ref_zd),
                    }
                finally:
                    _restore_env(prev_env)

        report["models"][model_name] = m_report
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify AF2 Evoformer gradients against exact FP32 oracle.")
    p.add_argument("--weights-dir", default=None, help="Directory holding params_model_1_{multimer_v3,ptm}.npz")
    p.add_argument("--mode", default="all", help="bf16 | hybb_tape | mxfp8_guarded | mxfp8_unsafe | all")
    p.add_argument("--lengths", default="256,384,457", help="Comma-separated residue lengths")
    p.add_argument("--blocks", default="1,4,48", help="Comma-separated block counts")
    p.add_argument("--deep-msa-s", default="128,129", help="Comma-separated deep-MSA depths for pass-0 check")
    p.add_argument("--cpu-selftest", action="store_true", help="Run pure-NumPy FP32 finite-difference self-test")
    p.add_argument("--out-json", default=None, help="Optional JSON output path")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cpu_selftest:
        res = run_cpu_selftest()
        worst = max(c["rel_err"] for c in res["checks"])
        res["max_rel_err"] = worst
        res["status"] = "pass" if worst < 5e-3 else "fail"
        txt = json.dumps(res, indent=2)
        if args.out_json:
            Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if res["status"] == "pass" else 1

    res = _run_gpu_suite(args)
    txt = json.dumps(res, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
