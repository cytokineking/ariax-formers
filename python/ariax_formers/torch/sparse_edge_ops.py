# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Tier-1 PyTorch API for sparse kNN graph construction, attention, and message reduction.

Matches the Wave 14 Track W14-B native tensor contracts:
  - ``edge_knn_build(...)`` -> ``(nbr_idx, nbr_dist, nbr_mask, rbf, unit_vec)``
  - ``edge_attention(...)`` -> full ``F+B`` autograd Function
  - ``edge_message_reduce(...)`` -> full ``F+B`` autograd Function (``sum``/``mean``/``max``)
  - ``is_native_sparse_edge_available() -> bool``

Design invariants:
  - ZERO eager ``import torch``, ``import jax``, or ``import numpy`` at module load.
  - ZERO CUDA initialization during availability checks.
  - Exact FP32-softmax / FP64-gradcheck-ready reference fallbacks with NaN-coord,
    out-of-bounds index, and all-masked row safety.
"""
from __future__ import annotations

import math
import sys
from typing import Any

_VALID_REDUCE_OPS = frozenset({"sum", "mean", "max"})
_NATIVE_SPARSE_OPS = (
    "edge_knn_build",
    "edge_attn_fwd",
    "edge_attn_bwd",
    "edge_message_reduce_fwd",
    "edge_message_reduce_bwd",
)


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


def is_native_sparse_edge_available() -> bool:
    """Return True if all native ``ariax_formers`` sparse-edge ops are registered.

    Strictly lazy: never imports ``torch`` and never probes ``torch.cuda``.
    """
    return all(_get_native_op(name) is not None for name in _NATIVE_SPARSE_OPS)


def _mask_pos_bool(torch: Any, mask: Any) -> Any:
    if mask.dtype == torch.bool:
        return mask
    if mask.is_floating_point():
        return torch.isfinite(mask) & (mask > 0)
    return mask > 0


def _compute_dtype(torch: Any, *tensors: Any) -> Any:
    for t in tensors:
        if t is not None and t.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _same_cuda_device(*tensors: Any) -> bool:
    first = None
    for t in tensors:
        if t is None:
            continue
        if not t.is_cuda:
            return False
        if first is None:
            first = t.device
        elif t.device != first:
            return False
    return first is not None


def _same_mps_device(*tensors: Any) -> bool:
    first = None
    for t in tensors:
        if t is None:
            continue
        if t.device.type != "mps":
            return False
        if first is None:
            first = t.device
        elif t.device != first:
            return False
    return first is not None


def _get_mps_sparse_ext(op_names: tuple[str, ...]) -> tuple[Any | None, Any | None]:
    """Lazily return ``(ext, _mps_dispatch)`` if MPS sparse ops are enabled & registered."""
    try:
        from ariax_formers.core import backends as afm_backends
        from ariax_formers.metal import _mps_dispatch

        backend = afm_backends.configured_backend()
        if backend in ("cuda", "tpu", "cpu"):
            return None, None
        if not _mps_dispatch.is_mps_native_available(
            auto_build=True,
            require_experimental_flag=(backend == "auto"),
        ):
            return None, None
        ext = _mps_dispatch._get_ext(require=False, auto_build=False)
        if ext is None or not all(hasattr(ext, n) for n in op_names):
            return None, None
        return ext, _mps_dispatch
    except Exception:
        return None, None


def _safe_idx_to_i32(torch: Any, nbr_idx: Any, n_k: int) -> Any:
    """Convert int64/int32 neighbor indices to int32 mapping OOB entries to -1 safely."""
    if nbr_idx.dtype == torch.int32:
        return nbr_idx.contiguous()
    idx_l = nbr_idx.to(torch.int64)
    invalid = (idx_l < 0) | (idx_l >= int(n_k))
    safe = torch.where(invalid, torch.full_like(idx_l, -1), idx_l)
    return safe.to(torch.int32).contiguous()


# ---------------------------------------------------------------------------
# edge_knn_build
# ---------------------------------------------------------------------------


def edge_knn_build(
    coords_q: Any,
    coords_k: Any | None = None,
    *,
    mask_q: Any | None = None,
    mask_k: Any | None = None,
    k: int = 48,
    exclude_self: bool = True,
    num_rbf: int = 16,
    rbf_min: float = 2.0,
    rbf_max: float = 22.0,
    rbf_sigma: float = 0.0,
    compute_unit_vec: bool = False,
    eps: float = 1e-6,
) -> tuple[Any, Any, Any, Any | None, Any | None]:
    """Build k-nearest-neighbor indices, distances, mask, optional RBFs, and unit vectors.

    Supports self-kNN (``coords_k is None``) and cross-kNN (``coords_q`` shape
    ``(*lead, N_q, 3)``, ``coords_k`` shape ``(*lead, N_k, 3)``). Non-finite
    coordinates (NaN/Inf) are masked out safely without corrupting valid neighbors.
    """
    torch = _require_torch()
    if coords_q.ndim < 2 or int(coords_q.shape[-1]) != 3:
        raise ValueError(f"coords_q must have shape (*lead, N_q, 3), got {tuple(coords_q.shape)}")
    k_int = int(k)
    if k_int < 0:
        raise ValueError(f"k must be >= 0, got {k_int}")
    num_rbf_int = int(num_rbf)
    if num_rbf_int < 0:
        raise ValueError(f"num_rbf must be >= 0, got {num_rbf_int}")

    is_self = coords_k is None
    ck = coords_q if is_self else coords_k
    if ck.ndim != coords_q.ndim or int(ck.shape[-1]) != 3 or tuple(ck.shape[:-2]) != tuple(coords_q.shape[:-2]):
        raise ValueError(
            f"coords_k must have shape (*lead, N_k, 3) matching coords_q lead {tuple(coords_q.shape[:-2])}, "
            f"got {tuple(ck.shape)}"
        )

    lead = tuple(coords_q.shape[:-2])
    n_q = int(coords_q.shape[-2])
    n_k = int(ck.shape[-2])
    mk = mask_q if (mask_k is None and is_self) else mask_k

    if mask_q is not None and tuple(mask_q.shape) != (*lead, n_q):
        raise ValueError(f"mask_q shape mismatch: expected {(*lead, n_q)}, got {tuple(mask_q.shape)}")
    if mk is not None and tuple(mk.shape) != (*lead, n_k):
        raise ValueError(f"mask_k shape mismatch: expected {(*lead, n_k)}, got {tuple(mk.shape)}")

    # Native CUDA fast path (skip when autograd needs gradients on coordinates).
    needs_grad = torch.is_grad_enabled() and (
        bool(getattr(coords_q, "requires_grad", False))
        or (coords_k is not None and bool(getattr(coords_k, "requires_grad", False)))
    )
    if (
        not needs_grad
        and _same_cuda_device(coords_q, coords_k, mask_q, mask_k)
        and coords_q.dtype in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        )
    ):
        op = _get_native_op("edge_knn_build")
        if op is not None:
            try:
                res = op(
                    coords_q.contiguous(),
                    coords_k.contiguous() if coords_k is not None else None,
                    mask_q.contiguous() if mask_q is not None else None,
                    mask_k.contiguous() if mask_k is not None else None,
                    k_int,
                    bool(exclude_self and is_self),
                    num_rbf_int,
                    float(rbf_min),
                    float(rbf_max),
                    float(rbf_sigma),
                    bool(compute_unit_vec),
                    float(eps),
                )
                if isinstance(res, (tuple, list)) and len(res) >= 5:
                    return res[0], res[1], res[2], res[3], res[4]
            except (NotImplementedError, TypeError):
                pass

    b_flat = math.prod(lead) if lead else 1
    out_dtype = coords_q.dtype
    cdtype = _compute_dtype(torch, coords_q, ck)
    dev = coords_q.device

    max_i32 = (1 << 31) - 2
    if (
        not needs_grad
        and _same_mps_device(coords_q, ck, mask_q, mk)
        and coords_q.dtype == torch.float32
        and ck.dtype == torch.float32
        and n_q > 0
        and n_k > 0
        and 1 <= k_int <= 64
        and 0 <= num_rbf_int <= 64
        and n_q <= max_i32
        and n_k <= max_i32
    ):
        ext, md = _get_mps_sparse_ext(("edge_knn_build",))
        if ext is not None and md is not None:
            try:
                flags = 0
                if exclude_self and is_self:
                    flags |= md.EDGE_KNN_FLAG_EXCLUDE_SELF
                if num_rbf_int > 0:
                    flags |= md.EDGE_KNN_FLAG_COMPUTE_RBF
                if compute_unit_vec:
                    flags |= md.EDGE_KNN_FLAG_COMPUTE_UNIT
                mq_f = (
                    _mask_pos_bool(torch, mask_q).to(torch.float32).reshape(b_flat, n_q).contiguous()
                    if mask_q is not None
                    else None
                )
                mk_f = (
                    _mask_pos_bool(torch, mk).to(torch.float32).reshape(b_flat, n_k).contiguous()
                    if mk is not None
                    else None
                )
                ni, nd, nm, rbf_t, uv_t = md.edge_knn_build(
                    coords_q.reshape(b_flat, n_q, 3).contiguous(),
                    ck.reshape(b_flat, n_k, 3).contiguous(),
                    mask_q=mq_f,
                    mask_k=mk_f,
                    K=k_int,
                    num_rbf=num_rbf_int,
                    rbf_min=float(rbf_min),
                    rbf_max=float(rbf_max),
                    rbf_sigma=float(rbf_sigma),
                    eps=float(eps),
                    flags=flags,
                )
                return (
                    ni.to(torch.int64).reshape(*lead, n_q, k_int),
                    nd.reshape(*lead, n_q, k_int),
                    (nm > 0).reshape(*lead, n_q, k_int),
                    rbf_t.reshape(*lead, n_q, k_int, num_rbf_int) if num_rbf_int > 0 else None,
                    uv_t.reshape(*lead, n_q, k_int, 3) if compute_unit_vec else None,
                )
            except Exception:
                pass

    if n_q == 0 or n_k == 0 or k_int == 0:
        nbr_idx = torch.zeros((*lead, n_q, k_int), dtype=torch.int64, device=dev)
        nbr_dist = torch.zeros((*lead, n_q, k_int), dtype=out_dtype, device=dev)
        nbr_mask = torch.zeros((*lead, n_q, k_int), dtype=torch.bool, device=dev)
        rbf = (
            torch.zeros((*lead, n_q, k_int, num_rbf_int), dtype=out_dtype, device=dev)
            if num_rbf_int > 0
            else None
        )
        uvec = (
            torch.zeros((*lead, n_q, k_int, 3), dtype=out_dtype, device=dev)
            if compute_unit_vec
            else None
        )
        return nbr_idx, nbr_dist, nbr_mask, rbf, uvec

    q_f = coords_q.to(cdtype).reshape(b_flat, n_q, 3)
    k_f = ck.to(cdtype).reshape(b_flat, n_k, 3)

    finite_q = torch.isfinite(q_f).all(dim=-1)
    finite_k = torch.isfinite(k_f).all(dim=-1)
    valid_q = finite_q if mask_q is None else (finite_q & _mask_pos_bool(torch, mask_q.reshape(b_flat, n_q)))
    valid_k = finite_k if mk is None else (finite_k & _mask_pos_bool(torch, mk.reshape(b_flat, n_k)))

    zero_pt = q_f.new_zeros(())
    q_safe = torch.where(finite_q.unsqueeze(-1), q_f, zero_pt)
    k_safe = torch.where(finite_k.unsqueeze(-1), k_f, zero_pt)

    diff = q_safe.unsqueeze(2) - k_safe.unsqueeze(1)  # (B, N_q, N_k, 3)
    dist_sq = (diff * diff).sum(dim=-1)

    pair_valid = valid_q.unsqueeze(2) & valid_k.unsqueeze(1)
    if is_self and exclude_self:
        diag = torch.eye(n_q, dtype=torch.bool, device=dev).unsqueeze(0)
        pair_valid = pair_valid & (~diag)

    pos_inf = dist_sq.new_full((), float("inf"))
    sort_dist_sq = torch.where(pair_valid, dist_sq, pos_inf)

    k_eff = min(k_int, n_k)
    top_vals, top_idx = torch.topk(sort_dist_sq, k=k_eff, dim=-1, largest=False, sorted=True)
    top_valid = torch.isfinite(top_vals)

    eps_f = float(eps)
    safe_idx = torch.where(top_valid, top_idx, torch.zeros_like(top_idx))
    safe_dist_sq = torch.where(top_valid, top_vals.clamp_min(0.0), dist_sq.new_zeros(()))
    top_dist = torch.where(
        top_valid,
        torch.sqrt(safe_dist_sq + eps_f),
        dist_sq.new_zeros(()),
    )

    if k_eff < k_int:
        pad = k_int - k_eff
        nbr_idx = torch.cat(
            [safe_idx, torch.zeros((b_flat, n_q, pad), dtype=torch.int64, device=dev)], dim=-1
        )
        nbr_dist = torch.cat(
            [top_dist, torch.zeros((b_flat, n_q, pad), dtype=cdtype, device=dev)], dim=-1
        )
        nbr_mask = torch.cat(
            [top_valid, torch.zeros((b_flat, n_q, pad), dtype=torch.bool, device=dev)], dim=-1
        )
    else:
        nbr_idx = safe_idx
        nbr_dist = top_dist
        nbr_mask = top_valid

    rbf_out = None
    if num_rbf_int > 0:
        centers = torch.linspace(float(rbf_min), float(rbf_max), num_rbf_int, dtype=cdtype, device=dev)
        sigma = (
            float(rbf_sigma)
            if float(rbf_sigma) > 0.0
            else (float(rbf_max) - float(rbf_min)) / float(num_rbf_int)
        )
        sigma = max(sigma, 1e-12)
        rbf_raw = torch.exp(-(((nbr_dist.unsqueeze(-1) - centers) / sigma) ** 2))
        rbf_out = torch.where(nbr_mask.unsqueeze(-1), rbf_raw, rbf_raw.new_zeros(()))
        rbf_out = rbf_out.reshape(*lead, n_q, k_int, num_rbf_int).to(out_dtype)

    uvec_out = None
    if compute_unit_vec:
        gather_idx = nbr_idx.unsqueeze(-1).expand(b_flat, n_q, k_int, 3)
        k_nbr = torch.gather(k_safe.unsqueeze(1).expand(b_flat, n_q, n_k, 3), dim=2, index=gather_idx)
        vec = k_nbr - q_safe.unsqueeze(2)
        denom = nbr_dist.unsqueeze(-1).clamp_min(max(eps_f, 1e-12))
        uvec_raw = vec / denom
        uvec_out = torch.where(nbr_mask.unsqueeze(-1), uvec_raw, uvec_raw.new_zeros(()))
        uvec_out = uvec_out.reshape(*lead, n_q, k_int, 3).to(out_dtype)

    return (
        nbr_idx.reshape(*lead, n_q, k_int),
        nbr_dist.reshape(*lead, n_q, k_int).to(out_dtype),
        nbr_mask.reshape(*lead, n_q, k_int),
        rbf_out,
        uvec_out,
    )


# ---------------------------------------------------------------------------
# edge_attention
# ---------------------------------------------------------------------------


def _gather_nodes_for_edges(torch: Any, nodes: Any, safe_idx: Any) -> Any:
    """Gather ``nodes: (B, N_k, ...)`` at ``safe_idx: (B, N_q, K)`` -> ``(B, N_q, K, ...)``."""
    b, n_k = int(nodes.shape[0]), int(nodes.shape[1])
    _, n_q, k = safe_idx.shape
    tail = tuple(nodes.shape[2:])
    c_flat = math.prod(tail)
    flat_nodes = nodes.reshape(b, n_k, c_flat)
    flat_idx = safe_idx.reshape(b, n_q * k, 1).expand(b, n_q * k, c_flat)
    gathered = torch.gather(flat_nodes, dim=1, index=flat_idx)
    return gathered.reshape(b, n_q, k, *tail)


def _scatter_add_from_edges(torch: Any, edge_grad: Any, safe_idx: Any, n_k: int) -> Any:
    """Inverse of ``_gather_nodes_for_edges``."""
    b, n_q, k = safe_idx.shape
    tail = tuple(edge_grad.shape[3:])
    c_flat = math.prod(tail)
    flat_eg = edge_grad.reshape(b, n_q * k, c_flat)
    out = edge_grad.new_zeros((b, n_k, c_flat))
    flat_idx = safe_idx.reshape(b, n_q * k, 1).expand(b, n_q * k, c_flat)
    out.scatter_add_(dim=1, index=flat_idx, src=flat_eg)
    return out.reshape(b, n_k, *tail)


def _validate_edge_attn(
    q: Any,
    k: Any,
    v: Any,
    nbr_idx: Any,
    edge_bias: Any | None,
    nbr_mask: Any | None,
) -> tuple[tuple[int, ...], int, int, int, int, int, int, int]:
    if q.ndim < 3:
        raise ValueError(f"q must have shape (*lead, N_q, H, D), got {tuple(q.shape)}")
    lead = tuple(q.shape[:-3])
    n_q, h, d = int(q.shape[-3]), int(q.shape[-2]), int(q.shape[-1])
    if k.ndim != len(lead) + 3 or tuple(k.shape[:-3]) != lead or tuple(k.shape[-2:]) != (h, d):
        raise ValueError(f"k shape mismatch: expected {(*lead, 'N_k', h, d)}, got {tuple(k.shape)}")
    n_k = int(k.shape[-3])
    if v.ndim != len(lead) + 3 or tuple(v.shape[:-1]) != (*lead, n_k, h):
        raise ValueError(f"v shape mismatch: expected {(*lead, n_k, h, 'D_v')}, got {tuple(v.shape)}")
    d_v = int(v.shape[-1])
    if nbr_idx.ndim != len(lead) + 2 or tuple(nbr_idx.shape[:-1]) != (*lead, n_q):
        raise ValueError(f"nbr_idx shape mismatch: expected {(*lead, n_q, 'K')}, got {tuple(nbr_idx.shape)}")
    k_nbr = int(nbr_idx.shape[-1])
    if edge_bias is not None and tuple(edge_bias.shape) != (*lead, n_q, k_nbr, h):
        raise ValueError(
            f"edge_bias shape mismatch: expected {(*lead, n_q, k_nbr, h)}, got {tuple(edge_bias.shape)}"
        )
    if nbr_mask is not None and tuple(nbr_mask.shape) != (*lead, n_q, k_nbr):
        raise ValueError(f"nbr_mask shape mismatch: expected {(*lead, n_q, k_nbr)}, got {tuple(nbr_mask.shape)}")
    b_flat = math.prod(lead) if lead else 1
    return lead, b_flat, n_q, n_k, k_nbr, h, d, d_v


def _get_edge_attn_fn() -> type:
    cached = getattr(_get_edge_attn_fn, "_cls", None)
    if cached is not None:
        return cached
    torch = _require_torch()

    class _EdgeAttentionFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: Any,
            k: Any,
            v: Any,
            nbr_idx: Any,
            edge_bias: Any | None,
            nbr_mask: Any | None,
            scale: float | None,
        ) -> Any:
            lead, b, n_q, n_k, k_nbr, h, d, d_v = _validate_edge_attn(q, k, v, nbr_idx, edge_bias, nbr_mask)
            scale_f = float(scale) if scale is not None else (1.0 / math.sqrt(float(d)) if d > 0 else 0.0)
            ctx.scale = scale_f
            ctx.used_native = False
            ctx.used_mps = False
            ctx.is_empty = (n_q == 0 or n_k == 0 or k_nbr == 0)
            ctx.has_bias = edge_bias is not None
            ctx.has_mask = nbr_mask is not None
            ctx.orig_shapes = (
                tuple(q.shape),
                tuple(k.shape),
                tuple(v.shape),
                tuple(edge_bias.shape) if edge_bias is not None else None,
            )
            ctx.orig_dtypes = (
                q.dtype,
                k.dtype,
                v.dtype,
                edge_bias.dtype if edge_bias is not None else None,
            )
            ctx.n_k = n_k

            if ctx.is_empty:
                ctx.save_for_backward(q, k, v, nbr_idx, edge_bias, nbr_mask)
                return q.new_zeros((*lead, n_q, h, d_v))

            if (
                scale_f > 0.0
                and _same_cuda_device(q, k, v, nbr_idx, edge_bias, nbr_mask)
                and q.dtype in (
                    torch.float32,
                    torch.bfloat16,
                    torch.float16,
                )
            ):
                fwd_op = _get_native_op("edge_attn_fwd")
                bwd_op = _get_native_op("edge_attn_bwd")
                if fwd_op is not None and bwd_op is not None:
                    try:
                        res = fwd_op(
                            q.contiguous(),
                            k.contiguous(),
                            v.contiguous(),
                            nbr_idx.contiguous(),
                            edge_bias.contiguous() if edge_bias is not None else None,
                            nbr_mask.contiguous() if nbr_mask is not None else None,
                            scale_f,
                        )
                        if isinstance(res, (tuple, list)):
                            out, extra = res[0], tuple(res[1:])
                        else:
                            out, extra = res, ()
                        ctx.used_native = True
                        ctx.save_for_backward(q, k, v, nbr_idx, edge_bias, nbr_mask, out, *extra)
                        return out
                    except (NotImplementedError, TypeError):
                        pass

            max_i32 = (1 << 31) - 2
            if (
                scale_f > 0.0
                and d == d_v
                and 1 <= k_nbr <= 64
                and 1 <= h <= 32
                and 1 <= d <= 64
                and n_k <= max_i32
                and _same_mps_device(q, k, v, nbr_idx, edge_bias, nbr_mask)
                and q.dtype in (torch.float32, torch.bfloat16)
                and k.dtype == q.dtype
                and v.dtype == q.dtype
                and (edge_bias is None or edge_bias.dtype == q.dtype)
            ):
                ext, md = _get_mps_sparse_ext(("edge_attn_fwd", "edge_attn_bwd"))
                if ext is not None and md is not None:
                    try:
                        flags = 0
                        if q.dtype == torch.bfloat16:
                            flags |= md.EDGE_FLAG_BF16_IO
                        if edge_bias is not None:
                            flags |= md.EDGE_FLAG_HAS_EDGE_BIAS
                        if nbr_mask is not None:
                            flags |= md.EDGE_FLAG_HAS_MASK
                        idx_i32 = _safe_idx_to_i32(torch, nbr_idx, n_k).reshape(b, n_q, k_nbr)
                        nm_f = (
                            _mask_pos_bool(torch, nbr_mask).to(torch.float32).reshape(b, n_q, k_nbr).contiguous()
                            if nbr_mask is not None
                            else None
                        )
                        qf = q.detach().reshape(b, n_q, h, d).contiguous()
                        kf = k.detach().reshape(b, n_k, h, d).contiguous()
                        vf = v.detach().reshape(b, n_k, h, d).contiguous()
                        ebf = edge_bias.detach().reshape(b, n_q, k_nbr, h).contiguous() if edge_bias is not None else None
                        out, lse = ext.edge_attn_fwd(qf, kf, vf, idx_i32, ebf, nm_f, scale_f, flags)
                        ctx.used_mps = True
                        ctx.mps_flags = int(flags)
                        ctx.save_for_backward(qf, kf, vf, idx_i32, ebf, nm_f, out, lse)
                        return out.reshape(*lead, n_q, h, d)
                    except Exception:
                        pass

            cdtype = _compute_dtype(torch, q, k, v, edge_bias)
            q_c = q.to(cdtype).reshape(b, n_q, h, d)
            k_c = k.to(cdtype).reshape(b, n_k, h, d)
            v_c = v.to(cdtype).reshape(b, n_k, h, d_v)
            idx_l = nbr_idx.to(torch.int64).reshape(b, n_q, k_nbr)
            idx_valid = (idx_l >= 0) & (idx_l < n_k)
            safe_idx = idx_l.clamp(0, n_k - 1)

            valid = idx_valid
            if nbr_mask is not None:
                valid = valid & _mask_pos_bool(torch, nbr_mask.reshape(b, n_q, k_nbr))
            valid_4d = valid.unsqueeze(-1)  # (B, N_q, K, 1)

            zero_kv = k_c.new_zeros(())
            k_nbr_t = torch.where(
                valid_4d.unsqueeze(-1), _gather_nodes_for_edges(torch, k_c, safe_idx), zero_kv
            )  # (B, N_q, K, H, D)
            v_nbr_t = _gather_nodes_for_edges(torch, v_c, safe_idx)  # (B, N_q, K, H, D_v)
            logits = scale_f * (q_c.unsqueeze(2) * k_nbr_t).sum(dim=-1)  # (B, N_q, K, H)
            if edge_bias is not None:
                logits = logits + edge_bias.to(cdtype).reshape(b, n_q, k_nbr, h)

            valid_logits = valid_4d & torch.isfinite(logits)
            valid_e = valid_logits.unsqueeze(-1)
            k_nbr_t = torch.where(valid_e, k_nbr_t, zero_kv)
            v_nbr_t = torch.where(valid_e, v_nbr_t, v_c.new_zeros(()))
            row_valid = valid_logits.any(dim=2, keepdim=True)
            neg_inf = logits.new_full((), float("-inf"))
            zero = logits.new_zeros(())
            safe_logits = torch.where(valid_logits, logits, neg_inf)
            safe_logits = torch.where(row_valid, safe_logits, zero)
            attn = torch.softmax(safe_logits, dim=2)
            attn = torch.where(valid_logits & row_valid, attn, zero)

            out = (attn.unsqueeze(-1) * v_nbr_t).sum(dim=2)  # (B, N_q, H, D_v)

            ctx.compute_dtype = cdtype
            ctx.save_for_backward(q_c, k_c, v_c, safe_idx, valid_logits, attn, k_nbr_t, v_nbr_t)
            return out.reshape(*lead, n_q, h, d_v).to(q.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None) -> tuple[Any, ...]:
            if ctx.is_empty or grad_out is None:
                saved = ctx.saved_tensors
                return (
                    torch.zeros_like(saved[0]) if ctx.needs_input_grad[0] else None,
                    torch.zeros_like(saved[1]) if ctx.needs_input_grad[1] else None,
                    torch.zeros_like(saved[2]) if ctx.needs_input_grad[2] else None,
                    None,
                    torch.zeros_like(saved[4]) if (ctx.has_bias and ctx.needs_input_grad[4]) else None,
                    None,
                    None,
                )

            if ctx.used_mps:
                ext, _md = _get_mps_sparse_ext(("edge_attn_bwd",))
                if ext is None:
                    raise RuntimeError("Native ariax_formers_mps.edge_attn_bwd disappeared after forward")
                qf, kf, vf, idx_i32, ebf, nm_f, out, lse = ctx.saved_tensors
                b, n_q, h, d = qf.shape
                d_out = grad_out.detach().to(qf.dtype).reshape(b, n_q, h, d).contiguous()
                need_db = bool(ctx.has_bias and ctx.needs_input_grad[4])
                dq, dk, dv, db = ext.edge_attn_bwd(
                    qf, kf, vf, idx_i32, ebf, nm_f, out, lse, d_out,
                    float(ctx.scale), int(ctx.mps_flags), need_db,
                )
                s_q, s_k, s_v, s_b = ctx.orig_shapes
                return (
                    dq.reshape(s_q) if ctx.needs_input_grad[0] else None,
                    dk.reshape(s_k) if ctx.needs_input_grad[1] else None,
                    dv.reshape(s_v) if ctx.needs_input_grad[2] else None,
                    None,
                    db.reshape(s_b) if (need_db and int(db.numel()) > 0 and s_b is not None) else None,
                    None,
                    None,
                )

            if ctx.used_native:
                bwd_op = _get_native_op("edge_attn_bwd")
                if bwd_op is None:
                    raise RuntimeError("Native ariax_formers::edge_attn_bwd disappeared after native forward")
                saved = ctx.saved_tensors
                q, k, v, nbr_idx, edge_bias, nbr_mask, out = saved[:7]
                extra = saved[7:]
                grads = bwd_op(
                    grad_out.contiguous(),
                    q.contiguous(),
                    k.contiguous(),
                    v.contiguous(),
                    nbr_idx.contiguous(),
                    edge_bias.contiguous() if edge_bias is not None else None,
                    nbr_mask.contiguous() if nbr_mask is not None else None,
                    out,
                    *extra,
                    float(ctx.scale),
                )
                return (
                    grads[0],
                    grads[1],
                    grads[2],
                    None,
                    grads[3] if len(grads) > 3 else None,
                    None,
                    None,
                )

            q_c, k_c, v_c, safe_idx, valid_logits, attn, k_nbr_t, v_nbr_t = ctx.saved_tensors
            b, n_q, h, d = q_c.shape
            d_v = int(v_c.shape[-1])
            cdtype = ctx.compute_dtype
            scale_f = ctx.scale

            valid_e = valid_logits.unsqueeze(-1)
            zero = q_c.new_zeros(())
            k_safe = torch.where(valid_e, k_nbr_t, zero)
            v_safe = torch.where(valid_e, v_nbr_t, zero)
            go = grad_out.to(cdtype).reshape(b, n_q, h, d_v)
            g_attn = (go.unsqueeze(2) * v_safe).sum(dim=-1)  # (B, N_q, K, H)
            g_v_nbr = torch.where(valid_e, attn.unsqueeze(-1) * go.unsqueeze(2), zero)  # (B, N_q, K, H, D_v)
            g_v = _scatter_add_from_edges(torch, g_v_nbr, safe_idx, ctx.n_k) if ctx.needs_input_grad[2] else None

            dot = (attn * g_attn).sum(dim=2, keepdim=True)
            g_logits = attn * (g_attn - dot)
            row_valid = valid_logits.any(dim=2, keepdim=True)
            g_logits = torch.where(valid_logits & row_valid, g_logits, zero)

            g_bias = g_logits if (ctx.has_bias and ctx.needs_input_grad[4]) else None
            g_scores = scale_f * g_logits.unsqueeze(-1)  # (B, N_q, K, H, 1)
            g_q = (g_scores * k_safe).sum(dim=2) if ctx.needs_input_grad[0] else None
            g_k_edge = torch.where(valid_e, g_scores * q_c.unsqueeze(2), zero)
            g_k = (
                _scatter_add_from_edges(torch, g_k_edge, safe_idx, ctx.n_k)
                if ctx.needs_input_grad[1]
                else None
            )

            s_q, s_k, s_v, s_b = ctx.orig_shapes
            d_q, d_k, d_v_dt, d_b = ctx.orig_dtypes
            return (
                g_q.reshape(s_q).to(d_q) if g_q is not None else None,
                g_k.reshape(s_k).to(d_k) if g_k is not None else None,
                g_v.reshape(s_v).to(d_v_dt) if g_v is not None else None,
                None,
                g_bias.reshape(s_b).to(d_b) if (g_bias is not None and s_b is not None and d_b is not None) else None,
                None,
                None,
            )

    _get_edge_attn_fn._cls = _EdgeAttentionFn  # type: ignore[attr-defined]
    return _EdgeAttentionFn


def edge_attention(
    q: Any,
    k: Any,
    v: Any,
    nbr_idx: Any,
    *,
    edge_bias: Any | None = None,
    nbr_mask: Any | None = None,
    scale: float | None = None,
) -> Any:
    """Differentiable sparse kNN multi-head attention (full ``F+B`` autograd).

    Handles optional ``edge_bias``, optional ``nbr_mask``, out-of-bounds sentinel
    indices, and all-masked query rows (producing exact ``0.0`` with zero NaNs).
    """
    fn = _get_edge_attn_fn()
    return fn.apply(q, k, v, nbr_idx, edge_bias, nbr_mask, scale)


# ---------------------------------------------------------------------------
# edge_message_reduce
# ---------------------------------------------------------------------------


def _validate_edge_reduce(
    src_nodes: Any,
    nbr_idx: Any,
    edge_feat: Any | None,
    gate: Any | None,
    nbr_mask: Any | None,
    reduce_op: str,
) -> tuple[tuple[int, ...], int, int, int, int, int]:
    if reduce_op not in _VALID_REDUCE_OPS:
        raise ValueError(f"Unsupported reduce_op={reduce_op!r}; expected one of {sorted(_VALID_REDUCE_OPS)}")
    if src_nodes.ndim < 2:
        raise ValueError(f"src_nodes must have shape (*lead, N_k, C), got {tuple(src_nodes.shape)}")
    lead = tuple(src_nodes.shape[:-2])
    n_k, c = int(src_nodes.shape[-2]), int(src_nodes.shape[-1])
    if nbr_idx.ndim != len(lead) + 2 or tuple(nbr_idx.shape[:-2]) != lead:
        raise ValueError(f"nbr_idx shape mismatch: expected {(*lead, 'N_q', 'K')}, got {tuple(nbr_idx.shape)}")
    n_q, k_nbr = int(nbr_idx.shape[-2]), int(nbr_idx.shape[-1])
    if edge_feat is not None and tuple(edge_feat.shape) != (*lead, n_q, k_nbr, c):
        raise ValueError(
            f"edge_feat shape mismatch: expected {(*lead, n_q, k_nbr, c)}, got {tuple(edge_feat.shape)}"
        )
    if gate is not None:
        valid_gate_shapes = (
            (*lead, n_q, k_nbr, c),
            (*lead, n_q, k_nbr, 1),
            (*lead, n_q, k_nbr),
        )
        if tuple(gate.shape) not in valid_gate_shapes:
            raise ValueError(
                f"gate shape mismatch: expected one of {valid_gate_shapes}, got {tuple(gate.shape)}"
            )
    if nbr_mask is not None and tuple(nbr_mask.shape) != (*lead, n_q, k_nbr):
        raise ValueError(f"nbr_mask shape mismatch: expected {(*lead, n_q, k_nbr)}, got {tuple(nbr_mask.shape)}")
    b_flat = math.prod(lead) if lead else 1
    return lead, b_flat, n_q, n_k, k_nbr, c


def _get_edge_reduce_fn() -> type:
    cached = getattr(_get_edge_reduce_fn, "_cls", None)
    if cached is not None:
        return cached
    torch = _require_torch()

    class _EdgeMessageReduceFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            src_nodes: Any,
            nbr_idx: Any,
            edge_feat: Any | None,
            gate: Any | None,
            gate_sigmoid: bool,
            nbr_mask: Any | None,
            reduce_op: str,
        ) -> Any:
            lead, b, n_q, n_k, k_nbr, c = _validate_edge_reduce(
                src_nodes, nbr_idx, edge_feat, gate, nbr_mask, reduce_op
            )
            ctx.reduce_op = reduce_op
            ctx.gate_sigmoid = bool(gate_sigmoid)
            ctx.used_native = False
            ctx.used_mps = False
            ctx.is_empty = (n_q == 0 or n_k == 0 or k_nbr == 0)
            ctx.has_edge_feat = edge_feat is not None
            ctx.has_gate = gate is not None
            ctx.n_k = n_k
            ctx.orig_shapes = (
                tuple(src_nodes.shape),
                tuple(edge_feat.shape) if edge_feat is not None else None,
                tuple(gate.shape) if gate is not None else None,
            )
            ctx.orig_dtypes = (
                src_nodes.dtype,
                edge_feat.dtype if edge_feat is not None else None,
                gate.dtype if gate is not None else None,
            )

            if ctx.is_empty:
                ctx.save_for_backward(src_nodes, nbr_idx, edge_feat, gate, nbr_mask)
                return src_nodes.new_zeros((*lead, n_q, c))

            if _same_cuda_device(src_nodes, nbr_idx, edge_feat, gate, nbr_mask) and src_nodes.dtype in (
                torch.float32,
                torch.bfloat16,
                torch.float16,
            ):
                fwd_op = _get_native_op("edge_message_reduce_fwd")
                bwd_op = _get_native_op("edge_message_reduce_bwd")
                if fwd_op is not None and bwd_op is not None:
                    try:
                        res = fwd_op(
                            src_nodes.contiguous(),
                            nbr_idx.contiguous(),
                            edge_feat.contiguous() if edge_feat is not None else None,
                            gate.contiguous() if gate is not None else None,
                            bool(gate_sigmoid),
                            nbr_mask.contiguous() if nbr_mask is not None else None,
                            reduce_op,
                        )
                        if isinstance(res, (tuple, list)):
                            out, extra = res[0], tuple(res[1:])
                        else:
                            out, extra = res, ()
                        ctx.used_native = True
                        ctx.save_for_backward(src_nodes, nbr_idx, edge_feat, gate, nbr_mask, out, *extra)
                        return out
                    except (NotImplementedError, TypeError):
                        pass

            max_i32 = (1 << 31) - 2
            gate_full = gate is None or tuple(gate.shape) == (*lead, n_q, k_nbr, c)
            if (
                gate_full
                and 1 <= k_nbr <= 64
                and 1 <= c <= 512
                and n_k <= max_i32
                and _same_mps_device(src_nodes, nbr_idx, edge_feat, gate, nbr_mask)
                and src_nodes.dtype in (torch.float32, torch.bfloat16)
                and (edge_feat is None or edge_feat.dtype == src_nodes.dtype)
                and (gate is None or gate.dtype == src_nodes.dtype)
            ):
                ext, md = _get_mps_sparse_ext(("edge_reduce_fwd", "edge_reduce_bwd"))
                if ext is not None and md is not None:
                    try:
                        op_map = {"sum": md.EDGE_REDUCE_SUM, "mean": md.EDGE_REDUCE_MEAN, "max": md.EDGE_REDUCE_MAX}
                        op_code = int(op_map[reduce_op])
                        flags = 0
                        if src_nodes.dtype == torch.bfloat16:
                            flags |= md.EDGE_FLAG_BF16_IO
                        if edge_feat is not None:
                            flags |= md.EDGE_FLAG_HAS_EDGE_FEAT
                        if gate is not None:
                            flags |= md.EDGE_FLAG_HAS_GATE
                            if gate_sigmoid:
                                flags |= md.EDGE_FLAG_GATE_SIGMOID
                        if nbr_mask is not None:
                            flags |= md.EDGE_FLAG_HAS_MASK
                        idx_i32 = _safe_idx_to_i32(torch, nbr_idx, n_k).reshape(b, n_q, k_nbr)
                        nm_f = None
                        if nbr_mask is not None:
                            nm_raw = nbr_mask.detach().reshape(b, n_q, k_nbr)
                            if nm_raw.dtype == torch.bool:
                                nm_f = nm_raw.to(torch.float32).contiguous()
                            else:
                                nm_c = nm_raw.to(torch.float32)
                                nm_pos = torch.isfinite(nm_c) & (nm_c > 0)
                                nm_f = torch.where(nm_pos, nm_c, torch.zeros_like(nm_c)).contiguous()
                        src_f = src_nodes.detach().reshape(b, n_k, c).contiguous()
                        ef_f = edge_feat.detach().reshape(b, n_q, k_nbr, c).contiguous() if edge_feat is not None else None
                        gt_f = gate.detach().reshape(b, n_q, k_nbr, c).contiguous() if gate is not None else None
                        out, am = ext.edge_reduce_fwd(src_f, idx_i32, ef_f, gt_f, nm_f, op_code, flags)
                        am_saved = am if (op_code == int(md.EDGE_REDUCE_MAX) and int(am.numel()) > 0) else None
                        ctx.used_mps = True
                        ctx.mps_flags = int(flags)
                        ctx.mps_op_code = op_code
                        ctx.save_for_backward(src_f, idx_i32, ef_f, gt_f, nm_f, am_saved)
                        return out.reshape(*lead, n_q, c)
                    except Exception:
                        pass

            cdtype = _compute_dtype(torch, src_nodes, edge_feat, gate)
            src_c = src_nodes.to(cdtype).reshape(b, n_k, c)
            idx_l = nbr_idx.to(torch.int64).reshape(b, n_q, k_nbr)
            idx_valid = (idx_l >= 0) & (idx_l < n_k)
            safe_idx = idx_l.clamp(0, n_k - 1)

            if nbr_mask is not None:
                nm_raw = nbr_mask.reshape(b, n_q, k_nbr)
                if nm_raw.dtype == torch.bool:
                    nm_pos = nm_raw
                    nm_w = nm_raw.to(cdtype)
                else:
                    nm_c = nm_raw.to(cdtype)
                    nm_pos = torch.isfinite(nm_c) & (nm_c > 0)
                    nm_w = torch.where(nm_pos, nm_c, nm_c.new_zeros(()))
                valid = idx_valid & nm_pos
                eff_w = torch.where(valid, nm_w, nm_w.new_zeros(()))
            else:
                valid = idx_valid
                eff_w = valid.to(cdtype)
            valid_4d = valid.unsqueeze(-1)  # (B, N_q, K, 1)

            zero = src_c.new_zeros(())
            base_msg = _gather_nodes_for_edges(torch, src_c, safe_idx)  # (B, N_q, K, C)
            if edge_feat is not None:
                base_msg = base_msg + edge_feat.to(cdtype).reshape(b, n_q, k_nbr, c)
            base_msg = torch.where(valid_4d, base_msg, zero)

            g_eff = None
            if gate is not None:
                g_c = gate.to(cdtype)
                g_view = (
                    g_c.reshape(b, n_q, k_nbr, 1)
                    if gate.ndim == len(lead) + 2
                    else g_c.reshape(b, n_q, k_nbr, int(gate.shape[-1]))
                )
                g_safe = torch.where(valid_4d, g_view, zero)
                g_eff = torch.where(valid_4d, torch.sigmoid(g_safe) if gate_sigmoid else g_safe, zero)
                msg = torch.where(valid_4d, g_eff * base_msg, zero)
            else:
                msg = base_msg

            row_valid = valid_4d.any(dim=2)  # (B, N_q, 1)
            if reduce_op == "sum":
                masked_msg = torch.where(valid_4d, msg, zero)
                out = masked_msg.sum(dim=2)
                aux = None
            elif reduce_op == "mean":
                masked_msg = torch.where(valid_4d, msg, zero)
                w_sum = eff_w.sum(dim=2).unsqueeze(-1)
                out = masked_msg.sum(dim=2) / w_sum.clamp_min(1.0)
                aux = w_sum
            else:  # "max" (lowest-slot winner matching CUDA ABI)
                neg_inf = msg.new_full((), float("-inf"))
                masked_msg = torch.where(valid_4d, msg, neg_inf)
                max_val, win = masked_msg.max(dim=2)
                out = torch.where(row_valid, max_val, zero)
                aux = torch.where(row_valid, win, torch.full_like(win, -1))

            ctx.compute_dtype = cdtype
            ctx.save_for_backward(safe_idx, valid_4d, base_msg, g_eff, aux)
            return out.reshape(*lead, n_q, c).to(src_nodes.dtype)

        @staticmethod
        def backward(ctx: Any, grad_out: Any | None) -> tuple[Any, ...]:
            if ctx.is_empty or grad_out is None:
                saved = ctx.saved_tensors
                return (
                    torch.zeros_like(saved[0]) if ctx.needs_input_grad[0] else None,
                    None,
                    torch.zeros_like(saved[2]) if (ctx.has_edge_feat and ctx.needs_input_grad[2]) else None,
                    torch.zeros_like(saved[3]) if (ctx.has_gate and ctx.needs_input_grad[3]) else None,
                    None,
                    None,
                    None,
                )

            if ctx.used_mps:
                ext, _md = _get_mps_sparse_ext(("edge_reduce_bwd",))
                if ext is None:
                    raise RuntimeError("Native ariax_formers_mps.edge_reduce_bwd disappeared after forward")
                src_f, idx_i32, ef_f, gt_f, nm_f, am_saved = ctx.saved_tensors
                b, n_q, _ = idx_i32.shape
                c = int(src_f.shape[-1])
                d_out = grad_out.detach().to(src_f.dtype).reshape(b, n_q, c).contiguous()
                need_de = bool(ctx.has_edge_feat and ctx.needs_input_grad[2])
                need_dg = bool(ctx.has_gate and ctx.needs_input_grad[3])
                dsrc, dedge, dgate = ext.edge_reduce_bwd(
                    src_f, idx_i32, ef_f, gt_f, nm_f, am_saved, d_out,
                    int(ctx.mps_op_code), int(ctx.mps_flags), need_de, need_dg,
                )
                s_src, s_e, s_g = ctx.orig_shapes
                return (
                    dsrc.reshape(s_src) if ctx.needs_input_grad[0] else None,
                    None,
                    dedge.reshape(s_e) if (need_de and int(dedge.numel()) > 0 and s_e is not None) else None,
                    dgate.reshape(s_g) if (need_dg and int(dgate.numel()) > 0 and s_g is not None) else None,
                    None,
                    None,
                    None,
                )

            if ctx.used_native:
                bwd_op = _get_native_op("edge_message_reduce_bwd")
                if bwd_op is None:
                    raise RuntimeError(
                        "Native ariax_formers::edge_message_reduce_bwd disappeared after native forward"
                    )
                saved = ctx.saved_tensors
                src_nodes, nbr_idx, edge_feat, gate, nbr_mask, out = saved[:6]
                extra = saved[6:]
                grads = bwd_op(
                    grad_out.contiguous(),
                    src_nodes.contiguous(),
                    nbr_idx.contiguous(),
                    edge_feat.contiguous() if edge_feat is not None else None,
                    gate.contiguous() if gate is not None else None,
                    bool(ctx.gate_sigmoid),
                    nbr_mask.contiguous() if nbr_mask is not None else None,
                    ctx.reduce_op,
                    out,
                    *extra,
                )
                return (
                    grads[0],
                    None,
                    grads[1] if len(grads) > 1 else None,
                    grads[2] if len(grads) > 2 else None,
                    None,
                    None,
                    None,
                )

            safe_idx, valid_4d, base_msg, g_eff, aux = ctx.saved_tensors
            b, n_q, k_nbr, c = base_msg.shape
            cdtype = ctx.compute_dtype
            go = grad_out.to(cdtype).reshape(b, n_q, c)
            zero = base_msg.new_zeros(())
            base_safe = torch.where(valid_4d, base_msg, zero)

            if ctx.reduce_op == "sum":
                g_msg = torch.where(valid_4d, go.unsqueeze(2), zero)
            elif ctx.reduce_op == "mean":
                scaled = go / aux.clamp_min(1.0)
                g_msg = torch.where(valid_4d, scaled.unsqueeze(2), zero)
            else:  # "max" (lowest-slot argmax matching CUDA ABI)
                win_eff = aux
                slot_ids = torch.arange(k_nbr, device=base_msg.device, dtype=torch.int64).view(1, 1, k_nbr, 1)
                is_winner = (win_eff >= 0).unsqueeze(2) & (slot_ids == win_eff.clamp_min(0).unsqueeze(2)) & valid_4d
                g_msg = torch.where(is_winner, go.unsqueeze(2), zero)

            g_gate = None
            if ctx.has_gate and g_eff is not None:
                g_eff_safe = torch.where(valid_4d, g_eff, zero)
                if ctx.needs_input_grad[3]:
                    g_g_eff = torch.where(valid_4d, g_msg * base_safe, zero)
                    if int(g_eff_safe.shape[-1]) == 1 and c != 1:
                        g_g_eff = g_g_eff.sum(dim=-1, keepdim=True)
                    g_gate = torch.where(
                        valid_4d,
                        g_g_eff * g_eff_safe * (1.0 - g_eff_safe) if ctx.gate_sigmoid else g_g_eff,
                        zero,
                    )
                g_base = torch.where(valid_4d, g_msg * g_eff_safe, zero)
            else:
                g_base = torch.where(valid_4d, g_msg, zero)

            g_src = _scatter_add_from_edges(torch, g_base, safe_idx, ctx.n_k) if ctx.needs_input_grad[0] else None
            g_edge = g_base if (ctx.has_edge_feat and ctx.needs_input_grad[2]) else None

            s_src, s_e, s_g = ctx.orig_shapes
            d_src, d_e, d_g = ctx.orig_dtypes
            return (
                g_src.reshape(s_src).to(d_src) if g_src is not None else None,
                None,
                g_edge.reshape(s_e).to(d_e) if (g_edge is not None and s_e is not None and d_e is not None) else None,
                g_gate.reshape(s_g).to(d_g) if (g_gate is not None and s_g is not None and d_g is not None) else None,
                None,
                None,
                None,
            )

    _get_edge_reduce_fn._cls = _EdgeMessageReduceFn  # type: ignore[attr-defined]
    return _EdgeMessageReduceFn


def edge_message_reduce(
    src_nodes: Any,
    nbr_idx: Any,
    *,
    edge_feat: Any | None = None,
    gate: Any | None = None,
    gate_sigmoid: bool = False,
    nbr_mask: Any | None = None,
    reduce_op: str = "sum",
) -> Any:
    """Differentiable neighbor gather-message-reduce (``sum``, ``mean``, or ``max``).

    Computes ``reduce_{k in nbr_idx[i]} (gate_eff[i, k] * (src_nodes[nbr_idx[i, k]] + edge_feat[i, k]))``
    with exact analytic backward gradients and all-masked row safety (outputs ``0.0``).
    """
    fn = _get_edge_reduce_fn()
    return fn.apply(src_nodes, nbr_idx, edge_feat, gate, bool(gate_sigmoid), nbr_mask, str(reduce_op))


__all__ = [
    "edge_attention",
    "edge_knn_build",
    "edge_message_reduce",
    "is_native_sparse_edge_available",
]
