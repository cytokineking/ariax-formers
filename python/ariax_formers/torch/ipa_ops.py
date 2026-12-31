# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Tier-1 PyTorch API for Invariant Point Attention (IPA).

Matches the Wave 14 Track W14-A native tensor contracts:
  - ``ipa_fwd(...)`` -> ``(out_scalar, out_pts_local, out_pts_norm, out_pair)``
  - ``invariant_point_attention(...)`` -> full ``F+B`` autograd Function
  - ``is_native_ipa_available() -> bool``

Design invariants:
  - ZERO eager ``import torch``, ``import jax``, or ``import numpy`` at module load.
  - ZERO CUDA initialization during availability checks (inspects ``sys.modules``
    and ``torch.ops.ariax_formers`` lazily only when already imported).
  - Strict IEEE-FP32 (or FP64 for gradcheck) cancellation-free distance computation
    in the PyTorch reference fallback, with exact analytic backward gradients.
"""
from __future__ import annotations

import math
import sys
from typing import Any

# Chunk threshold (float elements) for squared distance diffs in CPU/fallback mode.
_MAX_DIST_CHUNK_ELEMS = 32 * 1024 * 1024


def _require_torch() -> Any:
    import torch

    return torch


def _get_native_op(name: str) -> Any | None:
    """Return ``torch.ops.ariax_formers.<name>`` if loaded, without importing torch or CUDA init."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    ops_root = getattr(torch, "ops", None)
    ns = getattr(ops_root, "ariax_formers", None) if ops_root is not None else None
    if ns is None:
        return None
    try:
        op = getattr(ns, name, None)
    except (AttributeError, RuntimeError):
        return None
    if op is None or not callable(op):
        return None
    overloads = getattr(op, "overloads", None)
    if callable(overloads):
        try:
            if not list(overloads()):
                return None
        except Exception:
            return None
    return op


def is_native_ipa_available() -> bool:
    """Return True if native ``ariax_formers`` IPA forward and backward ops are registered.

    Strictly lazy: never imports ``torch`` and never probes ``torch.cuda``.
    """
    return _get_native_op("ipa_fwd") is not None and _get_native_op("ipa_bwd") is not None


def _default_scales(
    *,
    head_dim: int,
    num_qk_pts: int,
    has_pair_bias: bool,
    logit_scale_scalar: float | None,
    logit_scale_point: float | None,
    logit_scale_pair: float | None,
) -> tuple[float, float, float]:
    w_l = math.sqrt(1.0 / 3.0) if has_pair_bias else math.sqrt(1.0 / 2.0)
    s_scalar = (
        float(logit_scale_scalar)
        if logit_scale_scalar is not None
        else (w_l / math.sqrt(float(head_dim)) if head_dim > 0 else 0.0)
    )
    s_point = (
        float(logit_scale_point)
        if logit_scale_point is not None
        else (w_l * math.sqrt(2.0 / (9.0 * float(num_qk_pts))) if num_qk_pts > 0 else 0.0)
    )
    s_pair = float(logit_scale_pair) if logit_scale_pair is not None else (w_l if has_pair_bias else 0.0)
    return s_scalar, s_point, s_pair


def _compute_dtype(torch: Any, *tensors: Any) -> Any:
    for t in tensors:
        if t is not None and t.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _mask_pos_bool(torch: Any, mask: Any) -> Any:
    if mask.dtype == torch.bool:
        return mask
    if mask.is_floating_point():
        return torch.isfinite(mask) & (mask > 0)
    return mask > 0


def _normalize_mask_bool(
    torch: Any,
    mask: Any,
    lead: tuple[int, ...],
    seq_len: int,
    batch_flat: int,
) -> Any | None:
    """Convert 1D ``(*lead, N)`` or 2D ``(*lead, N, N)`` mask into ``(B, N, N, 1)`` bool."""
    if mask is None:
        return None
    if mask.ndim == len(lead) + 1:
        if tuple(mask.shape) != (*lead, seq_len):
            raise ValueError(f"Expected 1D mask shape {(*lead, seq_len)}, got {tuple(mask.shape)}")
        m1 = _mask_pos_bool(torch, mask).reshape(batch_flat, seq_len)
        return (m1.unsqueeze(2) & m1.unsqueeze(1)).unsqueeze(-1)
    if mask.ndim == len(lead) + 2:
        if tuple(mask.shape) != (*lead, seq_len, seq_len):
            raise ValueError(
                f"Expected 2D mask shape {(*lead, seq_len, seq_len)}, got {tuple(mask.shape)}"
            )
        return _mask_pos_bool(torch, mask).reshape(batch_flat, seq_len, seq_len, 1)
    raise ValueError(
        f"Expected mask with ndim {len(lead) + 1} or {len(lead) + 2}, got shape {tuple(mask.shape)}"
    )


def _validate_and_flatten(
    torch: Any,
    q_scalar: Any,
    k_scalar: Any,
    v_scalar: Any,
    q_pts: Any,
    k_pts: Any,
    v_pts: Any,
    rot: Any,
    trans: Any,
    head_weights: Any,
    pair_bias: Any | None,
    z: Any | None,
    mask: Any | None,
) -> dict[str, Any]:
    if q_scalar.ndim < 3:
        raise ValueError(f"q_scalar must have shape (*lead, N, H, C_h), got {tuple(q_scalar.shape)}")
    lead = tuple(q_scalar.shape[:-3])
    n, h, c_h = (int(q_scalar.shape[-3]), int(q_scalar.shape[-2]), int(q_scalar.shape[-1]))
    if tuple(k_scalar.shape) != (*lead, n, h, c_h):
        raise ValueError(f"k_scalar shape mismatch: expected {(*lead, n, h, c_h)}, got {tuple(k_scalar.shape)}")
    if v_scalar.ndim != len(lead) + 3 or tuple(v_scalar.shape[:-1]) != (*lead, n, h):
        raise ValueError(f"v_scalar shape mismatch: expected {(*lead, n, h, '*')}, got {tuple(v_scalar.shape)}")
    c_v = int(v_scalar.shape[-1])

    if q_pts.ndim != len(lead) + 4 or tuple(q_pts.shape[:-2]) != (*lead, n, h) or int(q_pts.shape[-1]) != 3:
        raise ValueError(f"q_pts must have shape {(*lead, n, h, 'N_qp', 3)}, got {tuple(q_pts.shape)}")
    n_qp = int(q_pts.shape[-2])
    if tuple(k_pts.shape) != (*lead, n, h, n_qp, 3):
        raise ValueError(f"k_pts shape mismatch: expected {(*lead, n, h, n_qp, 3)}, got {tuple(k_pts.shape)}")

    if v_pts.ndim != len(lead) + 4 or tuple(v_pts.shape[:-2]) != (*lead, n, h) or int(v_pts.shape[-1]) != 3:
        raise ValueError(f"v_pts must have shape {(*lead, n, h, 'N_vp', 3)}, got {tuple(v_pts.shape)}")
    n_vp = int(v_pts.shape[-2])

    if tuple(rot.shape) != (*lead, n, 3, 3):
        raise ValueError(f"rot shape mismatch: expected {(*lead, n, 3, 3)}, got {tuple(rot.shape)}")
    if tuple(trans.shape) != (*lead, n, 3):
        raise ValueError(f"trans shape mismatch: expected {(*lead, n, 3)}, got {tuple(trans.shape)}")
    if int(head_weights.numel()) != h:
        raise ValueError(f"head_weights must have {h} elements, got shape {tuple(head_weights.shape)}")

    if pair_bias is not None and tuple(pair_bias.shape) != (*lead, n, n, h):
        raise ValueError(f"pair_bias shape mismatch: expected {(*lead, n, n, h)}, got {tuple(pair_bias.shape)}")

    z_eff = None
    c_z = 0
    if z is not None:
        if z.ndim != len(lead) + 3 or tuple(z.shape[:-1]) != (*lead, n, n):
            raise ValueError(f"z shape mismatch: expected {(*lead, n, n, 'C_z')}, got {tuple(z.shape)}")
        c_z = int(z.shape[-1])
        if c_z > 0:
            z_eff = z

    b_flat = math.prod(lead) if lead else 1
    mask_bool = _normalize_mask_bool(torch, mask, lead, n, b_flat)

    return {
        "lead": lead,
        "b": b_flat,
        "n": n,
        "h": h,
        "c_h": c_h,
        "c_v": c_v,
        "n_qp": n_qp,
        "n_vp": n_vp,
        "c_z": c_z,
        "z_eff": z_eff,
        "mask_bool": mask_bool,
    }


def _apply_rigid(torch: Any, rot: Any, trans: Any, pts: Any) -> Any:
    # rot: (B, N, 3, 3), trans: (B, N, 3), pts: (B, N, H, P, 3)
    with torch.amp.autocast(device_type=rot.device.type, enabled=False):
        return torch.einsum("bide,bihpe->bihpd", rot, pts) + trans.unsqueeze(2).unsqueeze(2)


def _apply_rigid_inv(torch: Any, rot: Any, trans: Any, pts_global: Any) -> Any:
    # R^T (pts_global - t)
    with torch.amp.autocast(device_type=rot.device.type, enabled=False):
        delta = pts_global - trans.unsqueeze(2).unsqueeze(2)
        return torch.einsum("bide,bihpd->bihpe", rot, delta)


def _sq_point_dist_matrix(torch: Any, q_g: Any, k_g: Any, pair_mask: Any | None = None) -> Any:
    """Exact cancellation-free ``sum_p ||q_g[i,h,p] - k_g[j,h,p]||^2`` -> ``(B, N, N, H)``."""
    b, n, h, n_qp, _ = q_g.shape
    if n_qp == 0 or n == 0:
        return q_g.new_zeros((b, n, n, h))
    zero = q_g.new_zeros(())
    total_elems = b * n * n * h * n_qp * 3
    if total_elems <= _MAX_DIST_CHUNK_ELEMS:
        diff = q_g.unsqueeze(2) - k_g.unsqueeze(1)  # (B, N, N, H, P, 3)
        if pair_mask is not None:
            diff = torch.where(pair_mask.unsqueeze(-1).unsqueeze(-1), diff, zero)
        return (diff * diff).sum(dim=(-1, -2))
    # Bounded-memory row chunking with identical arithmetic.
    per_row = max(1, b * n * h * n_qp * 3)
    chunk = max(1, _MAX_DIST_CHUNK_ELEMS // per_row)
    out_chunks = []
    for i0 in range(0, n, chunk):
        i1 = min(n, i0 + chunk)
        diff = q_g[:, i0:i1].unsqueeze(2) - k_g.unsqueeze(1)
        if pair_mask is not None:
            diff = torch.where(pair_mask[:, i0:i1].unsqueeze(-1).unsqueeze(-1), diff, zero)
        out_chunks.append((diff * diff).sum(dim=(-1, -2)))
    return torch.cat(out_chunks, dim=1)


def _ipa_ref_fwd_core(
    torch: Any,
    q_s: Any,
    k_s: Any,
    v_s: Any,
    q_pts: Any,
    k_pts: Any,
    v_pts: Any,
    rot: Any,
    trans: Any,
    head_weights: Any,
    pair_bias: Any | None,
    z_eff: Any | None,
    mask_bool: Any | None,
    *,
    s_scalar: float,
    s_point: float,
    s_pair: float,
    raw_head_weights: bool,
    eps: float,
) -> tuple[Any, Any, Any, Any | None, dict[str, Any]]:
    f_nn = torch.nn.functional
    b, n, h, _ = q_s.shape
    n_vp = int(v_pts.shape[-2])
    zero = q_s.new_zeros(())

    w_h = f_nn.softplus(head_weights) if raw_head_weights else head_weights
    w_h_view = w_h.view(1, 1, 1, h)

    # Zero excluded/masked q/k/v scalars, points, frames, and pair_bias BEFORE contractions
    # so masked NaNs never poison live outputs or backward gradients via 0 * NaN.
    if mask_bool is not None:
        node_valid_q = mask_bool.any(dim=2)  # (B, N, 1)
        node_valid_k = mask_bool.any(dim=1)  # (B, N, 1)
        q_s_safe = torch.where(node_valid_q.unsqueeze(-1), q_s, zero)
        k_s_safe = torch.where(node_valid_k.unsqueeze(-1), k_s, zero)
        v_s_safe = torch.where(node_valid_k.unsqueeze(-1), v_s, zero)
        q_p_safe = torch.where(node_valid_q.unsqueeze(-1).unsqueeze(-1), q_pts, zero)
        k_p_safe = torch.where(node_valid_k.unsqueeze(-1).unsqueeze(-1), k_pts, zero)
        v_p_safe = torch.where(node_valid_k.unsqueeze(-1).unsqueeze(-1), v_pts, zero)
        rot_q = torch.where(node_valid_q.unsqueeze(-1), rot, zero)
        trans_q = torch.where(node_valid_q, trans, zero)
        rot_k = torch.where(node_valid_k.unsqueeze(-1), rot, zero)
        trans_k = torch.where(node_valid_k, trans, zero)
        pb_safe = torch.where(mask_bool, pair_bias, zero) if pair_bias is not None else None
        z_safe = torch.where(mask_bool, z_eff, zero) if z_eff is not None else None
    else:
        q_s_safe, k_s_safe, v_s_safe = q_s, k_s, v_s
        q_p_safe, k_p_safe, v_p_safe = q_pts, k_pts, v_pts
        rot_q, trans_q, rot_k, trans_k = rot, trans, rot, trans
        pb_safe = pair_bias
        z_safe = z_eff

    # Scalar logits: (B, N, N, H)
    logits = s_scalar * torch.einsum("bihc,bjhc->bijh", q_s_safe, k_s_safe)

    # Global points & cancellation-free squared distance logits.
    q_g = _apply_rigid(torch, rot_q, trans_q, q_p_safe)
    k_g = _apply_rigid(torch, rot_k, trans_k, k_p_safe)
    v_g = _apply_rigid(torch, rot_k, trans_k, v_p_safe)

    sq_dist = _sq_point_dist_matrix(torch, q_g, k_g, mask_bool)
    if s_point != 0.0 and int(q_pts.shape[-2]) > 0:
        logits = logits - (0.5 * s_point) * w_h_view * sq_dist

    if pb_safe is not None and s_pair != 0.0:
        logits = logits + s_pair * pb_safe

    # Per-head safe softmax along key dim j=2 (all-masked or all -inf rows yield exact 0.0, zero NaNs).
    valid_logits = torch.isfinite(logits) if mask_bool is None else (mask_bool & torch.isfinite(logits))
    row_valid = valid_logits.any(dim=2, keepdim=True)  # (B, N, 1, H)
    neg_inf = logits.new_full((), float("-inf"))
    safe_logits = torch.where(valid_logits, logits, neg_inf)
    safe_logits = torch.where(row_valid, safe_logits, zero)
    attn = torch.softmax(safe_logits, dim=2)
    attn = torch.where(valid_logits & row_valid, attn, zero)

    out_scalar = torch.einsum("bijh,bjhc->bihc", attn, v_s_safe)
    with torch.amp.autocast(device_type=rot.device.type, enabled=False):
        out_pts_g = torch.einsum("bijh,bjhpd->bihpd", attn, v_g)
    out_pts_local = _apply_rigid_inv(torch, rot_q, trans_q, out_pts_g)
    row_valid_q = row_valid.squeeze(2)  # (B, N, H)
    out_pts_local = torch.where(
        row_valid_q.unsqueeze(-1).unsqueeze(-1), out_pts_local, zero
    )
    sq_norm = (out_pts_local * out_pts_local).sum(dim=-1)
    out_pts_norm = torch.sqrt(sq_norm + float(eps)) if n_vp > 0 else out_pts_local.new_zeros((b, n, h, 0))
    if n_vp > 0:
        out_pts_norm = torch.where(row_valid_q.unsqueeze(-1), out_pts_norm, zero)

    out_pair = torch.einsum("bijh,bijc->bihc", attn, z_safe) if z_safe is not None else None

    cache = {
        "w_h": w_h,
        "q_s_safe": q_s_safe,
        "k_s_safe": k_s_safe,
        "q_p_safe": q_p_safe,
        "k_p_safe": k_p_safe,
        "v_p_safe": v_p_safe,
        "rot_q": rot_q,
        "trans_q": trans_q,
        "rot_k": rot_k,
        "q_g": q_g,
        "k_g": k_g,
        "v_g": v_g,
        "sq_dist": sq_dist,
        "valid_logits": valid_logits,
        "attn": attn,
        "out_pts_g": out_pts_g,
        "out_pts_local": out_pts_local,
        "out_pts_norm": out_pts_norm,
    }
    return out_scalar, out_pts_local, out_pts_norm, out_pair, cache


def _ipa_ref_bwd_core(
    torch: Any,
    grad_out_scalar: Any | None,
    grad_out_pts_local: Any | None,
    grad_out_pts_norm: Any | None,
    grad_out_pair: Any | None,
    q_s: Any,
    k_s: Any,
    v_s: Any,
    q_pts: Any,
    k_pts: Any,
    v_pts: Any,
    rot: Any,
    trans: Any,
    head_weights: Any,
    z_eff: Any | None,
    mask_bool: Any | None,
    cache: dict[str, Any],
    *,
    has_pair_bias: bool,
    s_scalar: float,
    s_point: float,
    s_pair: float,
    raw_head_weights: bool,
    eps: float,
    needs_grad: tuple[bool, ...],
) -> tuple[Any, ...]:
    b, n, h, _ = q_s.shape
    zero = q_s.new_zeros(())
    w_h = cache["w_h"]
    q_s_safe = cache.get("q_s_safe", q_s)
    k_s_safe = cache.get("k_s_safe", k_s)
    q_p_safe = cache.get("q_p_safe", q_pts)
    k_p_safe = cache.get("k_p_safe", k_pts)
    v_p_safe = cache.get("v_p_safe", v_pts)
    rot_q = cache.get("rot_q", rot)
    trans_q = cache.get("trans_q", trans)
    rot_k = cache.get("rot_k", rot)
    q_g = cache["q_g"]
    k_g = cache["k_g"]
    v_g = cache["v_g"]
    sq_dist = cache["sq_dist"]
    valid_logits = cache.get("valid_logits")
    attn = cache["attn"]
    out_pts_g = cache["out_pts_g"]
    out_pts_local = cache["out_pts_local"]
    out_pts_norm = cache["out_pts_norm"]

    if valid_logits is not None:
        row_valid = valid_logits.any(dim=2, keepdim=True)  # (B, N, 1, H)
        row_valid_q = row_valid.squeeze(2)  # (B, N, H)
    elif mask_bool is not None:
        row_valid = mask_bool.any(dim=2, keepdim=True)
        row_valid_q = row_valid.squeeze(2)
        valid_logits = mask_bool
    else:
        row_valid = None
        row_valid_q = None

    g_scalar = grad_out_scalar if grad_out_scalar is not None else torch.zeros_like(v_s)
    if row_valid_q is not None:
        g_scalar = torch.where(row_valid_q.unsqueeze(-1), g_scalar, zero)
    g_pts_local = (
        grad_out_pts_local.clone()
        if grad_out_pts_local is not None
        else torch.zeros_like(out_pts_local)
    )
    if grad_out_pts_norm is not None and int(out_pts_local.shape[-2]) > 0:
        gpn_eff = (
            torch.where(row_valid_q.unsqueeze(-1), grad_out_pts_norm, zero)
            if row_valid_q is not None
            else grad_out_pts_norm
        )
        if eps > 0.0:
            inv_norm = torch.where(
                out_pts_norm.unsqueeze(-1) > 0,
                1.0 / out_pts_norm.unsqueeze(-1).clamp_min(math.sqrt(eps)),
                zero,
            )
        else:
            safe_norm = torch.where(
                out_pts_norm.unsqueeze(-1) > 0,
                out_pts_norm.unsqueeze(-1),
                out_pts_norm.new_ones(()),
            )
            inv_norm = torch.where(out_pts_norm.unsqueeze(-1) > 0, 1.0 / safe_norm, zero)
        g_pts_local = g_pts_local + gpn_eff.unsqueeze(-1) * out_pts_local * inv_norm
    if row_valid_q is not None:
        g_pts_local = torch.where(
            row_valid_q.unsqueeze(-1).unsqueeze(-1), g_pts_local, zero
        )

    # Pull g_pts_local back through R_i^T (out_pts_g - t_i).
    g_pts_g = torch.einsum("bide,bihpe->bihpd", rot_q, g_pts_local)
    delta_out = out_pts_g - trans_q.unsqueeze(2).unsqueeze(2)
    g_rot = torch.einsum("bihpd,bihpe->bide", delta_out, g_pts_local)
    g_trans = -g_pts_g.sum(dim=(2, 3))

    # Attention & value grads (zero excluded values/pair features before dot products).
    if mask_bool is not None:
        key_valid = mask_bool.any(dim=1)  # (B, N, 1)
        v_s_safe = torch.where(key_valid.unsqueeze(-1), v_s, zero)
        v_g_safe = torch.where(key_valid.unsqueeze(-1).unsqueeze(-1), v_g, zero)
        z_safe = torch.where(mask_bool, z_eff, zero) if z_eff is not None else None
    else:
        v_s_safe = v_s
        v_g_safe = v_g
        z_safe = z_eff
    g_attn = torch.einsum("bihc,bjhc->bijh", g_scalar, v_s_safe) + torch.einsum("bihpd,bjhpd->bijh", g_pts_g, v_g_safe)
    g_v_s = torch.einsum("bijh,bihc->bjhc", attn, g_scalar) if needs_grad[2] else None
    g_v_g = torch.einsum("bijh,bihpd->bjhpd", attn, g_pts_g)

    g_z = None
    if z_safe is not None:
        g_pair = grad_out_pair if grad_out_pair is not None else attn.new_zeros((b, n, h, z_safe.shape[-1]))
        if row_valid_q is not None:
            g_pair = torch.where(row_valid_q.unsqueeze(-1), g_pair, zero)
        g_attn = g_attn + torch.einsum("bihc,bijc->bijh", g_pair, z_safe)
        if needs_grad[10]:
            g_z = torch.einsum("bijh,bihc->bijc", attn, g_pair)

    # Softmax backward along dim=2 (exact zero on masked / non-finite / all-masked rows).
    dot = (attn * g_attn).sum(dim=2, keepdim=True)
    g_logits = attn * (g_attn - dot)
    if valid_logits is not None and row_valid is not None:
        g_logits = torch.where(valid_logits & row_valid, g_logits, zero)

    g_pair_bias = (s_pair * g_logits) if (has_pair_bias and needs_grad[9]) else None
    k_s_fin = torch.where(torch.isfinite(k_s_safe), k_s_safe, zero) if needs_grad[0] else None
    q_s_fin = torch.where(torch.isfinite(q_s_safe), q_s_safe, zero) if needs_grad[1] else None
    g_q_s = (s_scalar * torch.einsum("bijh,bjhc->bihc", g_logits, k_s_fin)) if needs_grad[0] else None
    g_k_s = (s_scalar * torch.einsum("bijh,bihc->bjhc", g_logits, q_s_fin)) if needs_grad[1] else None

    g_hw = None
    n_qp = int(q_pts.shape[-2])
    if s_point != 0.0 and n_qp > 0:
        if needs_grad[8]:
            sq_safe = torch.where(valid_logits, sq_dist, zero) if valid_logits is not None else sq_dist
            g_wh = -0.5 * s_point * (g_logits * sq_safe).sum(dim=(0, 1, 2))
            g_hw = g_wh * torch.sigmoid(head_weights) if raw_head_weights else g_wh
        coeff = (-s_point) * w_h.view(1, 1, 1, h) * g_logits  # (B, N, N, H)
        total_elems = b * n * n * h * n_qp * 3
        if total_elems <= _MAX_DIST_CHUNK_ELEMS:
            diff = q_g.unsqueeze(2) - k_g.unsqueeze(1)
            if valid_logits is not None:
                diff = torch.where(valid_logits.unsqueeze(-1).unsqueeze(-1), diff, zero)
            scaled_diff = coeff.unsqueeze(-1).unsqueeze(-1) * diff
            g_q_g = scaled_diff.sum(dim=2)
            g_k_g = -scaled_diff.sum(dim=1)
        else:
            per_row = max(1, b * n * h * n_qp * 3)
            chunk = max(1, _MAX_DIST_CHUNK_ELEMS // per_row)
            g_q_chunks = []
            g_k_g = torch.zeros_like(k_g)
            for i0 in range(0, n, chunk):
                i1 = min(n, i0 + chunk)
                diff = q_g[:, i0:i1].unsqueeze(2) - k_g.unsqueeze(1)
                if valid_logits is not None:
                    diff = torch.where(valid_logits[:, i0:i1].unsqueeze(-1).unsqueeze(-1), diff, zero)
                scaled_diff = coeff[:, i0:i1].unsqueeze(-1).unsqueeze(-1) * diff
                g_q_chunks.append(scaled_diff.sum(dim=2))
                g_k_g = g_k_g - scaled_diff.sum(dim=1)
            g_q_g = torch.cat(g_q_chunks, dim=1)
    else:
        if needs_grad[8]:
            g_hw = torch.zeros_like(head_weights)
        g_q_g = torch.zeros_like(q_g)
        g_k_g = torch.zeros_like(k_g)

    # Pull q_g, k_g, v_g grads back through R x_local + t.
    g_q_pts = torch.einsum("bide,bihpd->bihpe", rot_q, g_q_g) if needs_grad[3] else None
    g_k_pts = torch.einsum("bide,bihpd->bihpe", rot_k, g_k_g) if needs_grad[4] else None
    g_v_pts = torch.einsum("bide,bihpd->bihpe", rot_k, g_v_g) if needs_grad[5] else None

    if needs_grad[6]:
        g_rot = (
            g_rot
            + torch.einsum("bihpd,bihpe->bide", g_q_g, q_p_safe)
            + torch.einsum("bihpd,bihpe->bide", g_k_g, k_p_safe)
            + torch.einsum("bihpd,bihpe->bide", g_v_g, v_p_safe)
        )
    else:
        g_rot = None
    if needs_grad[7]:
        g_trans = (
            g_trans
            + g_q_g.sum(dim=(2, 3))
            + g_k_g.sum(dim=(2, 3))
            + g_v_g.sum(dim=(2, 3))
        )
    else:
        g_trans = None

    return (
        g_q_s,
        g_k_s,
        g_v_s,
        g_q_pts,
        g_k_pts,
        g_v_pts,
        g_rot,
        g_trans,
        g_hw,
        g_pair_bias,
        g_z,
    )


def _try_native_ipa_fwd(
    q_scalar: Any,
    k_scalar: Any,
    v_scalar: Any,
    q_pts: Any,
    k_pts: Any,
    v_pts: Any,
    rot: Any,
    trans: Any,
    head_weights: Any,
    pair_bias: Any | None,
    z: Any | None,
    mask: Any | None,
    *,
    logit_scale_scalar: float,
    logit_scale_point: float,
    logit_scale_pair: float,
    raw_head_weights: bool,
    eps: float,
    allow_mps: bool = True,
    write_lse: bool = False,
) -> Any | None:
    if (
        float(logit_scale_scalar) == 0.0
        and float(logit_scale_point) == 0.0
        and float(logit_scale_pair) == 0.0
    ):
        return None
    dev = q_scalar.device
    all_tensors = (
        q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts,
        rot, trans, head_weights, pair_bias, z, mask,
    )
    torch = _require_torch()
    if dev.type == "mps":
        if not allow_mps:
            return None
        s_dt = q_scalar.dtype
        if s_dt not in (torch.float32, torch.bfloat16):
            return None
        for t in all_tensors:
            if t is not None and (t.device.type != "mps" or t.device != dev):
                return None
        for t in (q_scalar, k_scalar, v_scalar, pair_bias, z):
            if t is not None and t.dtype != s_dt:
                return None
        for t in (q_pts, k_pts, v_pts, rot, trans, head_weights):
            if t is not None and t.dtype != torch.float32:
                return None
        if q_scalar.ndim < 3 or v_scalar.ndim < 3 or q_pts.ndim < 4 or v_pts.ndim < 4:
            return None
        lead = tuple(int(d) for d in q_scalar.shape[:-3])
        lead_ndim = len(lead)
        n = int(q_scalar.shape[-3])
        h = int(q_scalar.shape[-2])
        c_h = int(q_scalar.shape[-1])
        c_v = int(v_scalar.shape[-1])
        n_qp = int(q_pts.shape[-2])
        n_vp = int(v_pts.shape[-2])
        c_z = int(z.shape[-1]) if z is not None else 0
        b_flat = math.prod(lead) if lead else 1
        if b_flat <= 0 or b_flat > 65535 or n <= 0 or n > 4096:
            return None
        if not (
            1 <= h <= 32
            and 1 <= c_h <= 64
            and c_v == c_h
            and 0 <= n_qp <= 16
            and 0 <= n_vp <= 16
            and 0 <= c_z <= 256
        ):
            return None
        if mask is not None and mask.ndim != len(lead) + 1:
            return None
        lead_checks = (
            (q_scalar, 3), (k_scalar, 3), (v_scalar, 3),
            (q_pts, 4), (k_pts, 4), (v_pts, 4),
            (rot, 3), (trans, 2),
            (pair_bias, 3), (z, 3), (mask, 1),
        )
        for t, tail_ndim in lead_checks:
            if t is not None and (
                t.ndim != lead_ndim + tail_ndim
                or tuple(int(d) for d in t.shape[:lead_ndim]) != lead
            ):
                return None
        try:
            from ariax_formers.core import backends as _afm_backends
            from ariax_formers.metal import _mps_dispatch
        except Exception:
            return None
        afm_backend = _afm_backends.configured_backend()
        if afm_backend in ("cuda", "tpu", "cpu"):
            return None
        if not _mps_dispatch.is_mps_native_available(
            auto_build=True,
            require_experimental_flag=(afm_backend == "auto"),
        ):
            return None
        ext = _mps_dispatch._get_ext(require=False, auto_build=False)
        if ext is None or not hasattr(ext, "ipa_fwd_v2"):
            return None
        if write_lse and not hasattr(ext, "ipa_bwd_v2"):
            return None

        def _flat(t: Any | None) -> Any | None:
            if t is None:
                return None
            tc = t.contiguous()
            if lead_ndim == 1:
                return tc
            return tc.reshape(b_flat, *tc.shape[lead_ndim:])

        def _unflat(t: Any | None) -> Any | None:
            if t is None or lead_ndim == 1 or not isinstance(t, torch.Tensor):
                return t
            if t.ndim >= 1 and int(t.shape[0]) == b_flat:
                return t.reshape(*lead, *t.shape[1:])
            return t

        mask_f = (
            _mask_pos_bool(torch, _flat(mask)).to(torch.float32)
            if mask is not None
            else None
        )
        flags = 0
        if s_dt == torch.bfloat16:
            flags |= _mps_dispatch.IPA_V2_FLAG_BF16_IO
        if pair_bias is not None:
            flags |= _mps_dispatch.IPA_V2_FLAG_HAS_PAIR_BIAS
        if z is not None and c_z > 0:
            flags |= _mps_dispatch.IPA_V2_FLAG_HAS_PAIR_VAL
        if mask_f is not None:
            flags |= _mps_dispatch.IPA_V2_FLAG_HAS_MASK
        if raw_head_weights:
            flags |= _mps_dispatch.IPA_V2_FLAG_RAW_HEAD_W
        try:
            res = _mps_dispatch.ipa_fwd_v2_native(
                _flat(q_scalar),
                _flat(k_scalar),
                _flat(v_scalar),
                q_pts=_flat(q_pts) if n_qp > 0 else None,
                k_pts=_flat(k_pts) if n_qp > 0 else None,
                v_pts=_flat(v_pts) if n_vp > 0 else None,
                rot=_flat(rot) if (n_qp > 0 or n_vp > 0) else None,
                trans=_flat(trans) if (n_qp > 0 or n_vp > 0) else None,
                head_w=head_weights.contiguous() if n_qp > 0 else None,
                pair_bias=_flat(pair_bias),
                z=_flat(z) if c_z > 0 else None,
                mask=mask_f,
                flags=flags,
                s_sc=float(logit_scale_scalar),
                s_pt=float(logit_scale_point),
                s_pr=float(logit_scale_pair),
                eps=float(eps),
                write_lse=bool(write_lse),
            )
            if isinstance(res, (tuple, list)) and len(res) >= 5:
                out_s = _unflat(res[0])
                out_pl = _unflat(res[1])
                out_pn = _unflat(res[2])
                out_p = _unflat(res[3]) if (z is not None and c_z > 0) else None
                lse = res[4]
                return ("mps_v2", flags, mask_f, out_s, out_pl, out_pn, out_p, lse)
            return None
        except Exception:
            return None
    if not q_scalar.is_cuda:
        return None
    op = _get_native_op("ipa_fwd")
    if op is None:
        return None
    for t in all_tensors[1:]:
        if t is not None and (not t.is_cuda or t.device != dev):
            return None
    if q_scalar.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        return None
    try:
        return op(
            q_scalar.contiguous(),
            k_scalar.contiguous(),
            v_scalar.contiguous(),
            q_pts.contiguous(),
            k_pts.contiguous(),
            v_pts.contiguous(),
            rot.contiguous(),
            trans.contiguous(),
            head_weights.contiguous(),
            pair_bias.contiguous() if pair_bias is not None else None,
            z.contiguous() if z is not None else None,
            mask.contiguous() if mask is not None else None,
            float(logit_scale_scalar),
            float(logit_scale_point),
            float(logit_scale_pair),
            bool(raw_head_weights),
            float(eps),
        )
    except (NotImplementedError, TypeError):
        return None


def _get_ipa_autograd_fn() -> type:
    """Lazily construct the ``torch.autograd.Function`` subclass (zero eager torch import)."""
    cached = getattr(_get_ipa_autograd_fn, "_cls", None)
    if cached is not None:
        return cached
    torch = _require_torch()

    class _InvariantPointAttentionFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q_scalar: Any,
            k_scalar: Any,
            v_scalar: Any,
            q_pts: Any,
            k_pts: Any,
            v_pts: Any,
            rot: Any,
            trans: Any,
            head_weights: Any,
            pair_bias: Any | None,
            z: Any | None,
            mask: Any | None,
            logit_scale_scalar: float | None,
            logit_scale_point: float | None,
            logit_scale_pair: float | None,
            raw_head_weights: bool,
            eps: float,
        ) -> tuple[Any, Any, Any, Any | None]:
            meta = _validate_and_flatten(
                torch,
                q_scalar,
                k_scalar,
                v_scalar,
                q_pts,
                k_pts,
                v_pts,
                rot,
                trans,
                head_weights,
                pair_bias,
                z,
                mask,
            )
            s_scalar, s_point, s_pair = _default_scales(
                head_dim=meta["c_h"],
                num_qk_pts=meta["n_qp"],
                has_pair_bias=(pair_bias is not None),
                logit_scale_scalar=logit_scale_scalar,
                logit_scale_point=logit_scale_point,
                logit_scale_pair=logit_scale_pair,
            )
            out_dtype = q_scalar.dtype
            lead = meta["lead"]
            b, n, h = meta["b"], meta["n"], meta["h"]
            c_h, c_v, n_qp, n_vp, c_z = meta["c_h"], meta["c_v"], meta["n_qp"], meta["n_vp"], meta["c_z"]
            z_eff = meta["z_eff"]
            mask_bool = meta["mask_bool"]

            ctx.s_scalar = s_scalar
            ctx.s_point = s_point
            ctx.s_pair = s_pair
            ctx.raw_head_weights = bool(raw_head_weights)
            ctx.eps = float(eps)
            ctx.lead = lead
            ctx.orig_dtypes = (
                q_scalar.dtype,
                k_scalar.dtype,
                v_scalar.dtype,
                q_pts.dtype,
                k_pts.dtype,
                v_pts.dtype,
                rot.dtype,
                trans.dtype,
                head_weights.dtype,
                pair_bias.dtype if pair_bias is not None else None,
                z_eff.dtype if z_eff is not None else None,
            )
            ctx.hw_shape = tuple(head_weights.shape)
            ctx.has_pair_bias = pair_bias is not None
            ctx.has_z = z_eff is not None
            ctx.has_mask = mask is not None
            ctx.used_native = False
            ctx.used_mps_v2 = False

            if n == 0:
                out_s = q_scalar.new_zeros((*lead, 0, h, c_v))
                out_pl = q_pts.new_zeros((*lead, 0, h, n_vp, 3))
                out_pn = q_pts.new_zeros((*lead, 0, h, n_vp))
                out_p = z_eff.new_zeros((*lead, 0, h, c_z)) if z_eff is not None else None
                ctx.is_empty = True
                ctx.save_for_backward(
                    q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
                )
                return out_s, out_pl, out_pn, out_p
            ctx.is_empty = False

            needs_any_grad = any(bool(g) for g in getattr(ctx, "needs_input_grad", ()))
            native_res = _try_native_ipa_fwd(
                q_scalar,
                k_scalar,
                v_scalar,
                q_pts,
                k_pts,
                v_pts,
                rot,
                trans,
                head_weights,
                pair_bias,
                z_eff,
                mask,
                logit_scale_scalar=s_scalar,
                logit_scale_point=s_point,
                logit_scale_pair=s_pair,
                raw_head_weights=bool(raw_head_weights),
                eps=float(eps),
                allow_mps=True,
                write_lse=needs_any_grad,
            )
            if (
                isinstance(native_res, tuple)
                and len(native_res) == 8
                and native_res[0] == "mps_v2"
            ):
                _, mps_flags, mask_f, out_s, out_pl, out_pn, out_p, lse = native_res
                if n_vp == 0:
                    ctx.mark_non_differentiable(out_pl, out_pn)
                if needs_any_grad:
                    ctx.used_mps_v2 = True
                    ctx.mps_flags = int(mps_flags)
                    ctx.b_flat = b
                    ctx.lead_ndim = len(lead)
                    ctx.shapes = (
                        tuple(q_scalar.shape),
                        tuple(k_scalar.shape),
                        tuple(v_scalar.shape),
                        tuple(q_pts.shape),
                        tuple(k_pts.shape),
                        tuple(v_pts.shape),
                        tuple(rot.shape),
                        tuple(trans.shape),
                        tuple(head_weights.shape),
                        tuple(pair_bias.shape) if pair_bias is not None else None,
                        tuple(z_eff.shape) if z_eff is not None else None,
                    )
                    ctx.save_for_backward(
                        q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts,
                        rot, trans, head_weights, pair_bias, z_eff, mask_f,
                        out_s, out_pl, out_pn, lse,
                    )
                return out_s, out_pl, out_pn, out_p
            if native_res is not None and _get_native_op("ipa_bwd") is not None:
                if isinstance(native_res, (tuple, list)) and len(native_res) >= 4:
                    out_s, out_pl, out_pn, out_p = native_res[0], native_res[1], native_res[2], native_res[3]
                    extra = tuple(native_res[4:])
                    ctx.used_native = True
                    ctx.extra_len = len(extra)
                    ctx.save_for_backward(
                        q_scalar,
                        k_scalar,
                        v_scalar,
                        q_pts,
                        k_pts,
                        v_pts,
                        rot,
                        trans,
                        head_weights,
                        pair_bias,
                        z_eff,
                        mask,
                        out_s,
                        out_pl,
                        out_pn,
                        *extra,
                    )
                    return out_s, out_pl, out_pn, out_p

            cdtype = _compute_dtype(
                torch, q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
            )
            q_s_c = q_scalar.to(cdtype).reshape(b, n, h, c_h)
            k_s_c = k_scalar.to(cdtype).reshape(b, n, h, c_h)
            v_s_c = v_scalar.to(cdtype).reshape(b, n, h, c_v)
            q_p_c = q_pts.to(cdtype).reshape(b, n, h, n_qp, 3)
            k_p_c = k_pts.to(cdtype).reshape(b, n, h, n_qp, 3)
            v_p_c = v_pts.to(cdtype).reshape(b, n, h, n_vp, 3)
            rot_c = rot.to(cdtype).reshape(b, n, 3, 3)
            trans_c = trans.to(cdtype).reshape(b, n, 3)
            hw_c = head_weights.to(cdtype).reshape(h)
            pb_c = pair_bias.to(cdtype).reshape(b, n, n, h) if pair_bias is not None else None
            z_c = z_eff.to(cdtype).reshape(b, n, n, c_z) if z_eff is not None else None

            out_s, out_pl, out_pn, out_p, cache = _ipa_ref_fwd_core(
                torch,
                q_s_c,
                k_s_c,
                v_s_c,
                q_p_c,
                k_p_c,
                v_p_c,
                rot_c,
                trans_c,
                hw_c,
                pb_c,
                z_c,
                mask_bool,
                s_scalar=s_scalar,
                s_point=s_point,
                s_pair=s_pair,
                raw_head_weights=bool(raw_head_weights),
                eps=float(eps),
            )
            ctx.compute_dtype = cdtype
            ctx.save_for_backward(
                cache["q_s_safe"],
                cache["k_s_safe"],
                v_s_c,
                cache["q_p_safe"],
                cache["k_p_safe"],
                cache["v_p_safe"],
                cache["rot_q"],
                cache["trans_q"],
                cache["rot_k"],
                hw_c,
                z_c,
                mask_bool,
                cache["w_h"],
                cache["q_g"],
                cache["k_g"],
                cache["v_g"],
                cache["sq_dist"],
                cache["valid_logits"],
                cache["attn"],
                cache["out_pts_g"],
                cache["out_pts_local"],
                cache["out_pts_norm"],
            )
            ctx.shapes = (
                tuple(q_scalar.shape),
                tuple(k_scalar.shape),
                tuple(v_scalar.shape),
                tuple(q_pts.shape),
                tuple(k_pts.shape),
                tuple(v_pts.shape),
                tuple(rot.shape),
                tuple(trans.shape),
                tuple(head_weights.shape),
                tuple(pair_bias.shape) if pair_bias is not None else None,
                tuple(z_eff.shape) if z_eff is not None else None,
            )
            out_s_t = out_s.reshape(*lead, n, h, c_v).to(out_dtype)
            out_pl_t = out_pl.reshape(*lead, n, h, n_vp, 3).to(q_pts.dtype)
            out_pn_t = out_pn.reshape(*lead, n, h, n_vp).to(q_pts.dtype)
            out_p_t = out_p.reshape(*lead, n, h, c_z).to(z_eff.dtype) if out_p is not None else None
            return out_s_t, out_pl_t, out_pn_t, out_p_t

        @staticmethod
        def backward(
            ctx: Any,
            grad_out_scalar: Any | None,
            grad_out_pts_local: Any | None,
            grad_out_pts_norm: Any | None,
            grad_out_pair: Any | None,
        ) -> tuple[Any, ...]:
            if ctx.is_empty:
                saved = ctx.saved_tensors
                grads = [
                    (torch.zeros_like(t) if (t is not None and ctx.needs_input_grad[i]) else None)
                    for i, t in enumerate(saved)
                ]
                return (*grads, None, None, None, None, None, None)

            if ctx.used_mps_v2:
                from ariax_formers.metal import _mps_dispatch

                (
                    q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw, pb, z_eff, mask_f,
                    out_s, out_pl, out_pn, lse,
                ) = ctx.saved_tensors
                need_mask = 0
                for i in range(11):
                    if ctx.needs_input_grad[i]:
                        need_mask |= 1 << i
                if need_mask == 0:
                    return (None,) * 17
                b_flat = ctx.b_flat
                lead_ndim = ctx.lead_ndim
                n_qp = int(q_p.shape[-2])
                n_vp = int(v_p.shape[-2])
                c_z = int(z_eff.shape[-1]) if z_eff is not None else 0
                s_dt = q_s.dtype

                def _flat_b(t: Any | None, dt: Any | None = None) -> Any | None:
                    if t is None:
                        return None
                    tc = t.detach()
                    if dt is not None and tc.dtype != dt:
                        tc = tc.to(dt)
                    tc = tc.contiguous()
                    return tc if lead_ndim == 1 else tc.reshape(b_flat, *tc.shape[lead_ndim:])

                raw_g = _mps_dispatch.ipa_bwd_v2_native(
                    _flat_b(q_s),
                    _flat_b(k_s),
                    _flat_b(v_s),
                    lse.detach(),
                    q_pts=_flat_b(q_p) if n_qp > 0 else None,
                    k_pts=_flat_b(k_p) if n_qp > 0 else None,
                    v_pts=_flat_b(v_p) if n_vp > 0 else None,
                    rot=_flat_b(rot) if (n_qp > 0 or n_vp > 0) else None,
                    trans=_flat_b(trans) if (n_qp > 0 or n_vp > 0) else None,
                    head_w=hw.detach().contiguous() if n_qp > 0 else None,
                    pair_bias=_flat_b(pb),
                    z=_flat_b(z_eff) if c_z > 0 else None,
                    mask=mask_f,
                    out_s=_flat_b(out_s),
                    out_pts_l=_flat_b(out_pl) if n_vp > 0 else None,
                    out_pts_n=_flat_b(out_pn) if n_vp > 0 else None,
                    d_out_s=_flat_b(grad_out_scalar, s_dt),
                    d_out_pts_l=_flat_b(grad_out_pts_local, torch.float32) if n_vp > 0 else None,
                    d_out_pts_n=_flat_b(grad_out_pts_norm, torch.float32) if n_vp > 0 else None,
                    d_out_z=_flat_b(grad_out_pair, s_dt) if c_z > 0 else None,
                    flags=ctx.mps_flags,
                    s_sc=float(ctx.s_scalar),
                    s_pt=float(ctx.s_point),
                    s_pr=float(ctx.s_pair),
                    eps=float(ctx.eps),
                    need_mask=need_mask,
                )
                out_g: list[Any] = []
                for i, orig_sh in enumerate(ctx.shapes):
                    g = raw_g[i]
                    if (need_mask & (1 << i)) == 0 or g is None or int(g.numel()) == 0 or orig_sh is None:
                        out_g.append(None)
                    else:
                        out_g.append(g.reshape(orig_sh))
                return (*out_g, None, None, None, None, None, None)

            if ctx.used_native:
                bwd_op = _get_native_op("ipa_bwd")
                if bwd_op is None:
                    raise RuntimeError("Native aria_formers::ipa_bwd disappeared after native forward")
                saved = ctx.saved_tensors
                (
                    q_s, k_s, v_s, q_p, k_p, v_p, rot, trans, hw, pb, z_eff, mask,
                    out_s, out_pl, out_pn,
                ) = saved[:15]
                extra = saved[15:]
                bwd_grads = bwd_op(
                    grad_out_scalar.contiguous() if grad_out_scalar is not None else None,
                    grad_out_pts_local.contiguous() if grad_out_pts_local is not None else None,
                    grad_out_pts_norm.contiguous() if grad_out_pts_norm is not None else None,
                    grad_out_pair.contiguous() if grad_out_pair is not None else None,
                    q_s.contiguous(),
                    k_s.contiguous(),
                    v_s.contiguous(),
                    q_p.contiguous(),
                    k_p.contiguous(),
                    v_p.contiguous(),
                    rot.contiguous(),
                    trans.contiguous(),
                    hw.contiguous(),
                    pb.contiguous() if pb is not None else None,
                    z_eff.contiguous() if z_eff is not None else None,
                    mask.contiguous() if mask is not None else None,
                    out_s,
                    out_pl,
                    out_pn,
                    *extra,
                    float(ctx.s_scalar),
                    float(ctx.s_point),
                    float(ctx.s_pair),
                    bool(ctx.raw_head_weights),
                    float(ctx.eps),
                )
                return (*tuple(bwd_grads[:11]), None, None, None, None, None, None)

            (
                q_s_safe,
                k_s_safe,
                v_s_c,
                q_p_safe,
                k_p_safe,
                v_p_safe,
                rot_q,
                trans_q,
                rot_k,
                hw_c,
                z_c,
                mask_bool,
                w_h,
                q_g,
                k_g,
                v_g,
                sq_dist,
                valid_logits,
                attn,
                out_pts_g,
                out_pts_local,
                out_pts_norm,
            ) = ctx.saved_tensors
            b, n, h, _ = q_s_safe.shape
            n_vp = int(v_p_safe.shape[-2])
            c_v = int(v_s_c.shape[-1])
            cdtype = ctx.compute_dtype

            gs = grad_out_scalar.to(cdtype).reshape(b, n, h, c_v) if grad_out_scalar is not None else None
            gpl = grad_out_pts_local.to(cdtype).reshape(b, n, h, n_vp, 3) if grad_out_pts_local is not None else None
            gpn = grad_out_pts_norm.to(cdtype).reshape(b, n, h, n_vp) if grad_out_pts_norm is not None else None
            gp = (
                grad_out_pair.to(cdtype).reshape(b, n, h, z_c.shape[-1])
                if (grad_out_pair is not None and z_c is not None)
                else None
            )
            cache = {
                "w_h": w_h,
                "q_s_safe": q_s_safe,
                "k_s_safe": k_s_safe,
                "q_p_safe": q_p_safe,
                "k_p_safe": k_p_safe,
                "v_p_safe": v_p_safe,
                "rot_q": rot_q,
                "trans_q": trans_q,
                "rot_k": rot_k,
                "q_g": q_g,
                "k_g": k_g,
                "v_g": v_g,
                "sq_dist": sq_dist,
                "valid_logits": valid_logits,
                "attn": attn,
                "out_pts_g": out_pts_g,
                "out_pts_local": out_pts_local,
                "out_pts_norm": out_pts_norm,
            }
            raw_grads = _ipa_ref_bwd_core(
                torch,
                gs,
                gpl,
                gpn,
                gp,
                q_s_safe,
                k_s_safe,
                v_s_c,
                q_p_safe,
                k_p_safe,
                v_p_safe,
                rot_q,
                trans_q,
                hw_c,
                z_c,
                mask_bool,
                cache,
                has_pair_bias=ctx.has_pair_bias,
                s_scalar=ctx.s_scalar,
                s_point=ctx.s_point,
                s_pair=ctx.s_pair,
                raw_head_weights=ctx.raw_head_weights,
                eps=ctx.eps,
                needs_grad=tuple(bool(x) for x in ctx.needs_input_grad[:11]),
            )
            out_grads: list[Any] = []
            for g, orig_dt, orig_sh in zip(raw_grads, ctx.orig_dtypes, ctx.shapes):
                if g is None or orig_dt is None or orig_sh is None:
                    out_grads.append(None)
                else:
                    out_grads.append(g.reshape(orig_sh).to(orig_dt))
            # Append None for mask and 5 non-tensor args.
            return (*out_grads, None, None, None, None, None, None)

    _get_ipa_autograd_fn._cls = _InvariantPointAttentionFn  # type: ignore[attr-defined]
    return _InvariantPointAttentionFn


def ipa_fwd(
    q_scalar: Any,
    k_scalar: Any,
    v_scalar: Any,
    q_pts: Any,
    k_pts: Any,
    v_pts: Any,
    rot: Any,
    trans: Any,
    head_weights: Any,
    *,
    pair_bias: Any | None = None,
    z: Any | None = None,
    mask: Any | None = None,
    logit_scale_scalar: float | None = None,
    logit_scale_point: float | None = None,
    logit_scale_pair: float | None = None,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> tuple[Any, Any, Any, Any | None]:
    """Forward Invariant Point Attention returning ``(out_scalar, out_pts_local, out_pts_norm, out_pair)``.

    Feature-detects ``torch.ops.ariax_formers.ipa_fwd`` on CUDA and falls back to
    an exact strict-IEEE-FP32 (or FP64) PyTorch reference implementation otherwise.
    """
    torch = _require_torch()
    meta = _validate_and_flatten(
        torch,
        q_scalar,
        k_scalar,
        v_scalar,
        q_pts,
        k_pts,
        v_pts,
        rot,
        trans,
        head_weights,
        pair_bias,
        z,
        mask,
    )
    s_scalar, s_point, s_pair = _default_scales(
        head_dim=meta["c_h"],
        num_qk_pts=meta["n_qp"],
        has_pair_bias=(pair_bias is not None),
        logit_scale_scalar=logit_scale_scalar,
        logit_scale_point=logit_scale_point,
        logit_scale_pair=logit_scale_pair,
    )
    z_eff = meta["z_eff"]
    lead = meta["lead"]
    b, n, h = meta["b"], meta["n"], meta["h"]
    c_h, c_v, n_qp, n_vp, c_z = meta["c_h"], meta["c_v"], meta["n_qp"], meta["n_vp"], meta["c_z"]

    if n == 0:
        out_s = q_scalar.new_zeros((*lead, 0, h, c_v))
        out_pl = q_pts.new_zeros((*lead, 0, h, n_vp, 3))
        out_pn = q_pts.new_zeros((*lead, 0, h, n_vp))
        out_p = z_eff.new_zeros((*lead, 0, h, c_z)) if z_eff is not None else None
        return out_s, out_pl, out_pn, out_p

    any_req_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z)
    )
    native_res = _try_native_ipa_fwd(
        q_scalar,
        k_scalar,
        v_scalar,
        q_pts,
        k_pts,
        v_pts,
        rot,
        trans,
        head_weights,
        pair_bias,
        z_eff,
        mask,
        logit_scale_scalar=s_scalar,
        logit_scale_point=s_point,
        logit_scale_pair=s_pair,
        raw_head_weights=bool(raw_head_weights),
        eps=float(eps),
        allow_mps=not any_req_grad,
    )
    if isinstance(native_res, tuple) and len(native_res) == 8 and native_res[0] == "mps_v2":
        return native_res[3], native_res[4], native_res[5], native_res[6]
    if native_res is not None and isinstance(native_res, (tuple, list)) and len(native_res) >= 4:
        return native_res[0], native_res[1], native_res[2], native_res[3]

    out_dtype = q_scalar.dtype
    cdtype = _compute_dtype(
        torch, q_scalar, k_scalar, v_scalar, q_pts, k_pts, v_pts, rot, trans, head_weights, pair_bias, z_eff
    )
    out_s, out_pl, out_pn, out_p, _ = _ipa_ref_fwd_core(
        torch,
        q_scalar.to(cdtype).reshape(b, n, h, c_h),
        k_scalar.to(cdtype).reshape(b, n, h, c_h),
        v_scalar.to(cdtype).reshape(b, n, h, c_v),
        q_pts.to(cdtype).reshape(b, n, h, n_qp, 3),
        k_pts.to(cdtype).reshape(b, n, h, n_qp, 3),
        v_pts.to(cdtype).reshape(b, n, h, n_vp, 3),
        rot.to(cdtype).reshape(b, n, 3, 3),
        trans.to(cdtype).reshape(b, n, 3),
        head_weights.to(cdtype).reshape(h),
        pair_bias.to(cdtype).reshape(b, n, n, h) if pair_bias is not None else None,
        z_eff.to(cdtype).reshape(b, n, n, c_z) if z_eff is not None else None,
        meta["mask_bool"],
        s_scalar=s_scalar,
        s_point=s_point,
        s_pair=s_pair,
        raw_head_weights=bool(raw_head_weights),
        eps=float(eps),
    )
    return (
        out_s.reshape(*lead, n, h, c_v).to(out_dtype),
        out_pl.reshape(*lead, n, h, n_vp, 3).to(q_pts.dtype),
        out_pn.reshape(*lead, n, h, n_vp).to(q_pts.dtype),
        out_p.reshape(*lead, n, h, c_z).to(z_eff.dtype) if out_p is not None else None,
    )


def invariant_point_attention(
    q_scalar: Any,
    k_scalar: Any,
    v_scalar: Any,
    q_pts: Any,
    k_pts: Any,
    v_pts: Any,
    rot: Any,
    trans: Any,
    head_weights: Any,
    *,
    pair_bias: Any | None = None,
    z: Any | None = None,
    mask: Any | None = None,
    logit_scale_scalar: float | None = None,
    logit_scale_point: float | None = None,
    logit_scale_pair: float | None = None,
    raw_head_weights: bool = False,
    eps: float = 1e-8,
) -> tuple[Any, Any, Any, Any | None]:
    """Differentiable Invariant Point Attention (full ``F+B`` autograd).

    Uses ``torch.ops.ariax_formers.ipa_fwd`` / ``ipa_bwd`` when loaded on CUDA,
    falling back seamlessly to the exact analytic PyTorch implementation.
    """
    fn = _get_ipa_autograd_fn()
    return fn.apply(
        q_scalar,
        k_scalar,
        v_scalar,
        q_pts,
        k_pts,
        v_pts,
        rot,
        trans,
        head_weights,
        pair_bias,
        z,
        mask,
        logit_scale_scalar,
        logit_scale_point,
        logit_scale_pair,
        bool(raw_head_weights),
        float(eps),
    )


__all__ = [
    "invariant_point_attention",
    "ipa_fwd",
    "is_native_ipa_available",
]
