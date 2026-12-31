# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Clean Layer-2 neural-network module adapter for sparse-edge & kNN models.

Accelerates sparse kNN graph construction, attention, and message reduction
strictly at the ``nn.Module`` boundary (without Layer-3 pipeline patches):
  - **LigandMPNN** full-atom context graph (``ProteinFeaturesLigand`` cross-kNN
    & ``_dist``, ``EncLayer``, ``DecLayer``).
  - **Sparse kNN Attention** blocks (RF3/RFD3 sparse atom attention, ProMera-2,
    RFD4-Proteina, AntiFold GVP/EdgeAttn) routing cleanly to ``edge_attention``.

Design invariants:
  - ZERO eager ``import torch``, ``import jax``, or ``import numpy`` at module load.
  - Honors ``__ariax_formers_explicit_api__ = 1``, ``native_trunk_enabled()``, and
    ``check_plugin_backend_eligibility()``.
  - Fails open cleanly before touching upstream state on any unsupported arg,
    shape, dtype, or pre-dispatch error, and never double-executes upstream.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import sys
import threading
from typing import Any

from ariax_formers.core.contract import record_decline, record_dispatch
from ariax_formers.core.env import native_trunk_enabled, package_uses_explicit_api
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    patch_instance_method,
    unpatch_all_instance_methods,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    check_plugin_backend_eligibility,
)
from ariax_formers.torch.sparse_edge_ops import (
    edge_attention,
    edge_knn_build,
    edge_message_reduce,
)

_STATE_LOCK = threading.RLock()
_VALID_DIALECTS = frozenset(
    {
        "auto",
        "ligandmpnn_features",
        "ligandmpnn_enc",
        "ligandmpnn_dec",
        "sparse_knn_attn",
    }
)

_TARGET_CLASSES: tuple[tuple[str, str, str], ...] = (
    ("LigandMPNN.model_utils", "ProteinFeaturesLigand", "ligandmpnn_features"),
    ("LigandMPNN.model_utils", "EncLayer", "ligandmpnn_enc"),
    ("LigandMPNN.model_utils", "DecLayer", "ligandmpnn_dec"),
    ("protein_mpnn_utils", "EncLayer", "ligandmpnn_enc"),
    ("protein_mpnn_utils", "DecLayer", "ligandmpnn_dec"),
    ("pxdbench.tools.protmpnn.protein_mpnn_utils", "EncLayer", "ligandmpnn_enc"),
    ("pxdbench.tools.protmpnn.protein_mpnn_utils", "DecLayer", "ligandmpnn_dec"),
    ("rfantibody.proteinmpnn.model.protein_mpnn_utils", "EncLayer", "ligandmpnn_enc"),
    ("rfantibody.proteinmpnn.model.protein_mpnn_utils", "DecLayer", "ligandmpnn_dec"),
    ("protpardelle.integrations.protein_mpnn", "EncLayer", "ligandmpnn_enc"),
    ("protpardelle.integrations.protein_mpnn", "DecLayer", "ligandmpnn_dec"),
)

_ENC_REQUIRED = ("W1", "W2", "W3", "W11", "W12", "W13", "norm1", "norm2", "norm3", "dense", "act", "scale")
_DEC_REQUIRED = ("W1", "W2", "W3", "norm1", "norm2", "dense", "act", "scale")


def _has_all(obj: Any, names: tuple[str, ...]) -> bool:
    return all(hasattr(obj, n) for n in names)


def _explicit_api_opted_out(target: Any) -> bool:
    cls = target if isinstance(target, type) else type(target)
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls_mod and package_uses_explicit_api(cls_mod):
        return True
    return False


def _linear_in_features(layer: Any) -> int | None:
    if layer is None:
        return None
    in_f = getattr(layer, "in_features", None)
    if isinstance(in_f, int):
        return in_f
    w = getattr(layer, "weight", None)
    if w is not None and getattr(w, "ndim", 0) == 2:
        return int(w.shape[1])
    return None


def _linear_out_features(layer: Any) -> int | None:
    if layer is None:
        return None
    out_f = getattr(layer, "out_features", None)
    if isinstance(out_f, int):
        return out_f
    w = getattr(layer, "weight", None)
    if w is not None and getattr(w, "ndim", 0) == 2:
        return int(w.shape[0])
    return None


def _is_bare_sparse_attn_sig(mod_or_cls: Any) -> bool:
    fwd = getattr(mod_or_cls, "forward", None)
    if not callable(fwd):
        return False
    try:
        params = list(inspect.signature(fwd).parameters.keys())
    except (TypeError, ValueError):
        return False
    if params and params[0] == "self":
        params = params[1:]
    return params[:4] == ["q", "k", "v", "nbr_idx"]


def detect_sparse_dialect(mod_or_cls: Any) -> str | None:
    """Structurally detect a supported sparse-edge module dialect."""
    if _has_all(mod_or_cls, _ENC_REQUIRED):
        return "ligandmpnn_enc"
    if _has_all(mod_or_cls, _DEC_REQUIRED):
        return "ligandmpnn_dec"
    if hasattr(mod_or_cls, "_dist") and hasattr(mod_or_cls, "top_k") and hasattr(mod_or_cls, "num_rbf"):
        return "ligandmpnn_features"
    if _has_all(mod_or_cls, ("q_proj", "k_proj", "v_proj", "out_proj")) and (
        hasattr(mod_or_cls, "num_heads") or hasattr(mod_or_cls, "n_heads") or hasattr(mod_or_cls, "no_heads")
    ):
        return "sparse_knn_attn"
    if _is_bare_sparse_attn_sig(mod_or_cls):
        return "sparse_knn_attn"
    return None


def compute_protein_ligand_knn(
    coords_prot: Any,
    coords_lig: Any,
    *,
    mask_prot: Any | None = None,
    mask_lig: Any | None = None,
    k: int = 25,
    num_rbf: int = 16,
    rbf_min: float = 2.0,
    rbf_max: float = 22.0,
    rbf_sigma: float = 0.0,
    compute_unit_vec: bool = False,
    eps: float = 1e-6,
) -> tuple[Any, Any, Any, Any | None, Any | None]:
    """Build protein-to-ligand cross-kNN graph and optional RBF/unit-vector features."""
    return edge_knn_build(
        coords_prot,
        coords_lig,
        mask_q=mask_prot,
        mask_k=mask_lig,
        k=k,
        exclude_self=False,
        num_rbf=num_rbf,
        rbf_min=rbf_min,
        rbf_max=rbf_max,
        rbf_sigma=rbf_sigma,
        compute_unit_vec=compute_unit_vec,
        eps=eps,
    )


# ---------------------------------------------------------------------------
# LigandMPNN ProteinFeaturesLigand (_dist & cross_knn)
# ---------------------------------------------------------------------------


def _make_dist_wrapper(orig_fn: Any) -> Any:
    def _dist_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        use_native = False
        x = mask = None
        eps = 1e-6
        top_k = None
        try:
            if native_trunk_enabled() and not _explicit_api_opted_out(self):
                allowed = frozenset({"X", "mask", "eps"})
                if set(kwargs.keys()).issubset(allowed) and len(args) <= 3:
                    x = args[0] if len(args) >= 1 else kwargs.get("X")
                    mask = args[1] if len(args) >= 2 else kwargs.get("mask")
                    eps = float(args[2] if len(args) >= 3 else kwargs.get("eps", 1e-6))
                    top_k = getattr(self, "top_k", None)
                    if (
                        x is not None
                        and mask is not None
                        and isinstance(top_k, int)
                        and top_k > 0
                        and x.ndim == 3
                        and int(x.shape[-1]) == 3
                        and mask.shape == x.shape[:2]
                        and x.is_floating_point()
                        and top_k <= int(x.shape[1])
                    ):
                        import torch

                        capturing = (
                            bool(getattr(x, "is_cuda", False))
                            and bool(torch.cuda.is_current_stream_capturing())
                        )
                        if not capturing:
                            use_native = True
        except Exception:
            use_native = False
        if not use_native:
            record_decline("sparse_models", "ligandmpnn_dist", "ineligible")
            return orig_fn(self, *args, **kwargs)

        nbr_idx, nbr_dist, nbr_mask, _rbf, _uvec = edge_knn_build(
            x,
            None,
            mask_q=mask,
            mask_k=mask,
            k=top_k,
            exclude_self=False,
            num_rbf=0,
            compute_unit_vec=False,
            eps=eps,
        )
        # Preserve exact upstream LigandMPNN _dist(X, mask) padded-residue semantics
        # with ZERO GPU->CPU .item() syncs:
        #   - Valid rows fill masked neighbor slots with d_max and masked column indices.
        #   - Masked query rows return zero distances and ascending indices 0..top_k-1.
        import torch

        b_sz, n_res = int(x.shape[0]), int(x.shape[1])
        mask_bool = (
            mask.to(torch.bool)
            if mask.dtype == torch.bool
            else ((torch.isfinite(mask) & (mask > 0)) if mask.is_floating_point() else (mask > 0))
        )
        inv_order = torch.argsort(mask_bool.to(torch.int8), dim=-1, stable=True).to(dtype=nbr_idx.dtype)
        nbr_mask_bool = (
            nbr_mask.to(torch.bool)
            if nbr_mask.dtype == torch.bool
            else ((torch.isfinite(nbr_mask) & (nbr_mask > 0)) if nbr_mask.is_floating_point() else (nbr_mask > 0))
        )
        inv_slot = ((~nbr_mask_bool).to(torch.int64).cumsum(dim=-1) - 1).clamp_(0, max(n_res - 1, 0))
        inv_idx = torch.gather(inv_order.unsqueeze(1).expand(b_sz, n_res, n_res), dim=-1, index=inv_slot)
        d_max = nbr_dist.masked_fill(~nbr_mask_bool, 0).max(dim=-1, keepdim=True).values
        d_filled = torch.where(nbr_mask_bool, nbr_dist, d_max.expand_as(nbr_dist))
        idx_filled = torch.where(nbr_mask_bool, nbr_idx, inv_idx)

        row_valid = mask_bool.unsqueeze(-1)
        zero_d = torch.zeros_like(nbr_dist)
        zero_row_idx = torch.arange(top_k, device=x.device, dtype=nbr_idx.dtype).view(1, 1, top_k).expand(b_sz, n_res, top_k)
        nbr_dist = torch.where(row_valid, d_filled, zero_d)
        nbr_idx = torch.where(row_valid, idx_filled, zero_row_idx)
        record_dispatch("sparse_models", "ligandmpnn_dist", x.device.type)
        return nbr_dist, nbr_idx

    try:
        functools.update_wrapper(_dist_wrapped, orig_fn)
    except Exception:
        pass
    _dist_wrapped.__afm_sparse_orig__ = orig_fn  # type: ignore[attr-defined]
    return _dist_wrapped


def _make_cross_knn_wrapper(orig_fn: Any) -> Any:
    def _cross_knn_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        plan: tuple[Any, ...] | None = None
        try:
            if native_trunk_enabled() and not _explicit_api_opted_out(self):
                allowed = frozenset(
                    {"coords_q", "coords_k", "mask_q", "mask_k", "k", "num_rbf", "rbf_min", "rbf_max", "eps"}
                )
                if set(kwargs.keys()).issubset(allowed) and len(args) <= 4:
                    coords_q = args[0] if len(args) >= 1 else kwargs.get("coords_q")
                    coords_k = args[1] if len(args) >= 2 else kwargs.get("coords_k")
                    mask_q = args[2] if len(args) >= 3 else kwargs.get("mask_q")
                    mask_k = args[3] if len(args) >= 4 else kwargs.get("mask_k")
                    if (
                        coords_q is not None
                        and coords_k is not None
                        and hasattr(coords_q, "shape")
                        and hasattr(coords_k, "shape")
                        and coords_q.ndim >= 2
                        and coords_k.ndim == coords_q.ndim
                        and int(coords_q.shape[-1]) == 3
                        and int(coords_k.shape[-1]) == 3
                        and tuple(coords_q.shape[:-2]) == tuple(coords_k.shape[:-2])
                        and coords_q.is_floating_point()
                        and coords_k.is_floating_point()
                        and coords_q.device == coords_k.device
                    ):
                        k = int(kwargs.get("k", getattr(self, "top_k", getattr(self, "atom_context_num", 25))))
                        num_rbf = int(kwargs.get("num_rbf", getattr(self, "num_rbf", 16)))
                        rbf_min = float(kwargs.get("rbf_min", getattr(self, "rbf_min", 2.0)))
                        rbf_max = float(kwargs.get("rbf_max", getattr(self, "rbf_max", 22.0)))
                        eps = float(kwargs.get("eps", 1e-6))
                        if k >= 0 and num_rbf >= 0:
                            plan = (coords_q, coords_k, mask_q, mask_k, k, num_rbf, rbf_min, rbf_max, eps)
        except Exception:
            plan = None
        if plan is None:
            record_decline("sparse_models", "ligandmpnn_cross_knn", "ineligible")
            return orig_fn(self, *args, **kwargs)
        coords_q, coords_k, mask_q, mask_k, k, num_rbf, rbf_min, rbf_max, eps = plan
        out = edge_knn_build(
            coords_q,
            coords_k,
            mask_q=mask_q,
            mask_k=mask_k,
            k=k,
            exclude_self=False,
            num_rbf=num_rbf,
            rbf_min=rbf_min,
            rbf_max=rbf_max,
            compute_unit_vec=False,
            eps=eps,
        )
        record_dispatch("sparse_models", "ligandmpnn_cross_knn", coords_q.device.type)
        return out

    try:
        functools.update_wrapper(_cross_knn_wrapped, orig_fn)
    except Exception:
        pass
    _cross_knn_wrapped.__afm_sparse_orig__ = orig_fn  # type: ignore[attr-defined]
    return _cross_knn_wrapped


# ---------------------------------------------------------------------------
# LigandMPNN EncLayer / DecLayer (via edge_message_reduce)
# ---------------------------------------------------------------------------


def _gather_edges(torch: Any, nodes: Any, e_idx: Any) -> Any:
    b, n_k, c = nodes.shape
    _, n_q, k = e_idx.shape
    idx = e_idx.to(torch.int64).clamp(0, max(n_k - 1, 0)).reshape(b, n_q * k, 1).expand(b, n_q * k, c)
    return torch.gather(nodes, dim=1, index=idx).reshape(b, n_q, k, c)


def _split_w_linear(torch: Any, linear: Any, h_v: Any, h_e: Any, e_idx: Any | None) -> Any:
    """Compute ``linear(cat([h_v_i, h_e, h_v_j]))`` without materializing the edge concat."""
    f_nn = torch.nn.functional
    c = int(h_v.shape[-1])
    c_e = int(h_e.shape[-1])
    w = linear.weight
    bias = linear.bias
    in_f = int(w.shape[1])
    if in_f == 2 * c + c_e and e_idx is not None:
        w_i, w_e, w_j = w[:, :c], w[:, c : c + c_e], w[:, c + c_e :]
        part_i = f_nn.linear(h_v, w_i).unsqueeze(2)
        part_e = f_nn.linear(h_e, w_e, bias)
        part_j = _gather_edges(torch, f_nn.linear(h_v, w_j), e_idx)
        return part_i + part_e + part_j
    if in_f == c + c_e:
        w_i, w_e = w[:, :c], w[:, c:]
        return f_nn.linear(h_v, w_i).unsqueeze(2) + f_nn.linear(h_e, w_e, bias)
    raise ValueError(f"Unsupported linear input width {in_f} for hidden dim {c}, edge dim {c_e}")


def _is_rank3_int_tensor(t: Any) -> bool:
    import torch

    return (
        t is not None
        and hasattr(t, "dtype")
        and hasattr(t, "ndim")
        and int(t.ndim) == 3
        and t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)
    )


def _prepare_mpnn_layer(
    mod: Any,
    *,
    is_enc: bool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any] | None:
    if not native_trunk_enabled() or _explicit_api_opted_out(mod):
        return None
    if hasattr(mod, "time_block") or hasattr(mod, "time_block1") or hasattr(mod, "time_block2"):
        return None
    allowed = frozenset({"h_V", "h_E", "E_idx", "mask_V", "mask_attend"})
    if not set(kwargs.keys()).issubset(allowed):
        return None
    if is_enc:
        if len(args) > 5:
            return None
        names = ("h_V", "h_E", "E_idx", "mask_V", "mask_attend")
        bound: dict[str, Any] = {}
        for name, val in zip(names, args):
            bound[name] = val
        for k, v in kwargs.items():
            if k in bound:
                return None
            bound[k] = v
    else:
        if len(args) > 4:
            return None
        # Support both (h_V, h_E, mask_V, mask_attend) and (h_V, h_E, E_idx, mask_V, mask_attend).
        if len(args) >= 3 and _is_rank3_int_tensor(args[2]):
            names = ("h_V", "h_E", "E_idx", "mask_V", "mask_attend")
        else:
            names = ("h_V", "h_E", "mask_V", "mask_attend")
        bound = {}
        for name, val in zip(names, args):
            bound[name] = val
        for k, v in kwargs.items():
            if k in bound:
                return None
            bound[k] = v

    h_v = bound.get("h_V")
    h_e = bound.get("h_E")
    e_idx = bound.get("E_idx")
    mask_v = bound.get("mask_V")
    mask_attend = bound.get("mask_attend")
    if h_v is None or h_e is None:
        return None
    if not (hasattr(h_v, "shape") and hasattr(h_e, "shape")):
        return None
    if h_v.ndim != 3 or h_e.ndim != 4:
        return None
    b, n, c = int(h_v.shape[0]), int(h_v.shape[1]), int(h_v.shape[2])
    c_e = int(h_e.shape[3])
    if c <= 0 or c_e <= 0 or int(h_e.shape[0]) != b or int(h_e.shape[1]) != n:
        return None
    if is_enc and c_e != c:
        return None
    k_nbr = int(h_e.shape[2])
    if not (h_v.is_floating_point() and h_e.is_floating_point()) or h_v.device != h_e.device:
        return None

    if e_idx is not None and (
        not _is_rank3_int_tensor(e_idx) or tuple(e_idx.shape) != (b, n, k_nbr) or e_idx.device != h_v.device
    ):
        return None

    w1_weight = getattr(mod.W1, "weight", None)
    if w1_weight is None or getattr(w1_weight, "ndim", 0) != 2:
        return None
    w1_in = int(w1_weight.shape[1])
    if is_enc:
        if w1_in != 3 * c or e_idx is None:
            return None
    elif w1_in == 2 * c + c_e and e_idx is not None:
        pass
    elif w1_in == c + c_e:
        pass
    else:
        return None

    if _linear_out_features(mod.W3) != c:
        return None
    if is_enc:
        w11_weight = getattr(mod.W11, "weight", None)
        if w11_weight is None or getattr(w11_weight, "ndim", 0) != 2 or int(w11_weight.shape[1]) != 3 * c:
            return None
        if _linear_out_features(mod.W13) != c:
            return None
    if mask_v is not None and (tuple(mask_v.shape) != (b, n) or mask_v.device != h_v.device):
        return None
    if mask_attend is not None and (tuple(mask_attend.shape) != (b, n, k_nbr) or mask_attend.device != h_v.device):
        return None

    return {
        "h_V": h_v,
        "h_E": h_e,
        "E_idx": e_idx,
        "mask_V": mask_v,
        "mask_attend": mask_attend,
        "is_enc": is_enc,
    }


def _run_mpnn_layer(mod: Any, plan: dict[str, Any]) -> Any:
    import torch

    h_v = plan["h_V"]
    h_e = plan["h_E"]
    e_idx = plan["E_idx"]
    mask_v = plan["mask_V"]
    mask_attend = plan["mask_attend"]
    is_enc = plan["is_enc"]

    ma_ok = None
    if mask_attend is not None:
        if mask_attend.dtype == torch.bool:
            ma_ok = mask_attend.unsqueeze(-1)
        elif mask_attend.is_floating_point():
            ma_ok = (torch.isfinite(mask_attend) & (mask_attend > 0)).unsqueeze(-1)
        else:
            ma_ok = (mask_attend > 0).unsqueeze(-1)
    if not is_enc and ma_ok is not None:
        h_e = torch.where(ma_ok, h_e, h_e.new_zeros(()))

    h_1 = _split_w_linear(torch, mod.W1, h_v, h_e, e_idx)
    h_msg = mod.W3(mod.act(mod.W2(mod.act(h_1))))

    if e_idx is not None:
        # Reduce neighbor messages cleanly through Tier-1 edge_message_reduce (zero-src + edge_feat).
        zeros_src = h_v.new_zeros(h_v.shape)
        dh = edge_message_reduce(
            zeros_src,
            e_idx,
            edge_feat=h_msg,
            nbr_mask=mask_attend,
            reduce_op="sum",
        ) / float(mod.scale)
    else:
        if ma_ok is not None:
            h_msg = torch.where(ma_ok, h_msg, h_msg.new_zeros(()))
        dh = h_msg.sum(dim=-2) / float(mod.scale)

    drop1 = getattr(mod, "dropout1", None)
    if callable(drop1):
        dh = drop1(dh)
    h_v = mod.norm1(h_v + dh)

    dh_ff = mod.dense(h_v)
    drop2 = getattr(mod, "dropout2", None)
    if callable(drop2):
        dh_ff = drop2(dh_ff)
    h_v = mod.norm2(h_v + dh_ff)
    if mask_v is not None:
        h_v = mask_v.unsqueeze(-1).to(h_v.dtype) * h_v

    if not is_enc:
        return h_v

    h_11 = _split_w_linear(torch, mod.W11, h_v, h_e, e_idx)
    h_e_msg = mod.W13(mod.act(mod.W12(mod.act(h_11))))
    drop3 = getattr(mod, "dropout3", None)
    if callable(drop3):
        h_e_msg = drop3(h_e_msg)
    h_e = mod.norm3(h_e + h_e_msg)
    return h_v, h_e


def _make_mpnn_layer_wrapper(orig_fn: Any, *, is_enc: bool) -> Any:
    def _mpnn_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            plan = _prepare_mpnn_layer(self, is_enc=is_enc, args=args, kwargs=kwargs)
        except Exception:
            plan = None
        op_name = "mpnn_enc" if is_enc else "mpnn_dec"
        if plan is None:
            record_decline("sparse_models", op_name, "ineligible")
            return orig_fn(self, *args, **kwargs)
        out = _run_mpnn_layer(self, plan)
        record_dispatch("sparse_models", op_name, plan["h_V"].device.type)
        return out

    try:
        functools.update_wrapper(_mpnn_wrapped, orig_fn)
    except Exception:
        pass
    _mpnn_wrapped.__afm_sparse_orig__ = orig_fn  # type: ignore[attr-defined]
    return _mpnn_wrapped


# ---------------------------------------------------------------------------
# Sparse kNN Attention Blocks (RF3 / RFD3 / ProMera-2 / RFD4-Proteina / AntiFold)
# ---------------------------------------------------------------------------


def _prepare_sparse_attn(mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | None:
    if not native_trunk_enabled() or _explicit_api_opted_out(mod):
        return None
    has_projs = _has_all(mod, ("q_proj", "k_proj", "v_proj", "out_proj"))
    if has_projs:
        allowed = frozenset({"x", "nbr_idx", "edge_bias", "nbr_mask"})
        if not set(kwargs.keys()).issubset(allowed) or len(args) > 4:
            return None
        names = ("x", "nbr_idx", "edge_bias", "nbr_mask")
        bound: dict[str, Any] = {}
        for name, val in zip(names, args):
            bound[name] = val
        for k, v in kwargs.items():
            if k in bound:
                return None
            bound[k] = v
        x = bound.get("x")
        nbr_idx = bound.get("nbr_idx")
        edge_bias = bound.get("edge_bias")
        nbr_mask = bound.get("nbr_mask")
        if x is None or nbr_idx is None:
            return None
        if not (hasattr(x, "shape") and x.ndim >= 2 and x.is_floating_point()):
            return None
        if not (hasattr(nbr_idx, "shape") and nbr_idx.ndim == x.ndim and nbr_idx.device == x.device):
            return None
        lead = tuple(x.shape[:-2])
        n = int(x.shape[-2])
        k_nbr = int(nbr_idx.shape[-1])
        if tuple(nbr_idx.shape[:-1]) != (*lead, n):
            return None
        h = getattr(mod, "num_heads", getattr(mod, "n_heads", getattr(mod, "no_heads", None)))
        q_out = _linear_out_features(mod.q_proj)
        v_out = _linear_out_features(mod.v_proj)
        if not isinstance(h, int) or h < 1 or q_out is None or v_out is None:
            return None
        if q_out % h != 0 or v_out % h != 0:
            return None
        if _linear_out_features(mod.k_proj) != q_out or _linear_in_features(mod.out_proj) != v_out:
            return None
        if edge_bias is not None and (tuple(edge_bias.shape) != (*lead, n, k_nbr, h) or edge_bias.device != x.device):
            return None
        if nbr_mask is not None and (tuple(nbr_mask.shape) != (*lead, n, k_nbr) or nbr_mask.device != x.device):
            return None
        return {
            "mode": "proj",
            "x": x,
            "nbr_idx": nbr_idx,
            "edge_bias": edge_bias,
            "nbr_mask": nbr_mask,
            "h": h,
            "d": q_out // h,
            "d_v": v_out // h,
            "scale": getattr(mod, "scale", None),
        }

    # Bare pre-projected (q, k, v, nbr_idx, edge_bias=None, nbr_mask=None).
    allowed = frozenset({"q", "k", "v", "nbr_idx", "edge_bias", "nbr_mask"})
    if not set(kwargs.keys()).issubset(allowed) or len(args) > 6:
        return None
    names = ("q", "k", "v", "nbr_idx", "edge_bias", "nbr_mask")
    bound = {}
    for name, val in zip(names, args):
        bound[name] = val
    for k, v in kwargs.items():
        if k in bound:
            return None
        bound[k] = v
    q = bound.get("q")
    k = bound.get("k")
    v = bound.get("v")
    nbr_idx = bound.get("nbr_idx")
    edge_bias = bound.get("edge_bias")
    nbr_mask = bound.get("nbr_mask")
    if q is None or k is None or v is None or nbr_idx is None:
        return None
    if not (hasattr(q, "shape") and q.ndim >= 3 and q.is_floating_point()):
        return None
    if q.device != k.device or q.device != v.device or q.device != nbr_idx.device:
        return None
    lead = tuple(q.shape[:-3])
    n_q, h, d = int(q.shape[-3]), int(q.shape[-2]), int(q.shape[-1])
    if k.ndim != len(lead) + 3 or tuple(k.shape[:-3]) != lead or tuple(k.shape[-2:]) != (h, d):
        return None
    n_k = int(k.shape[-3])
    if v.ndim != len(lead) + 3 or tuple(v.shape[:-1]) != (*lead, n_k, h):
        return None
    if nbr_idx.ndim != len(lead) + 2 or tuple(nbr_idx.shape[:-1]) != (*lead, n_q):
        return None
    k_nbr = int(nbr_idx.shape[-1])
    if edge_bias is not None and (tuple(edge_bias.shape) != (*lead, n_q, k_nbr, h) or edge_bias.device != q.device):
        return None
    if nbr_mask is not None and (tuple(nbr_mask.shape) != (*lead, n_q, k_nbr) or nbr_mask.device != q.device):
        return None
    return {
        "mode": "bare",
        "q": q,
        "k": k,
        "v": v,
        "nbr_idx": nbr_idx,
        "edge_bias": edge_bias,
        "nbr_mask": nbr_mask,
        "scale": getattr(mod, "scale", None),
    }


def _run_sparse_attn(mod: Any, plan: dict[str, Any]) -> Any:
    if plan["mode"] == "bare":
        return edge_attention(
            plan["q"],
            plan["k"],
            plan["v"],
            plan["nbr_idx"],
            edge_bias=plan["edge_bias"],
            nbr_mask=plan["nbr_mask"],
            scale=plan["scale"],
        )
    x = plan["x"]
    lead = tuple(x.shape[:-2])
    n = int(x.shape[-2])
    h = plan["h"]
    d = plan["d"]
    d_v = plan["d_v"]
    q = mod.q_proj(x).reshape(*lead, n, h, d)
    k = mod.k_proj(x).reshape(*lead, n, h, d)
    v = mod.v_proj(x).reshape(*lead, n, h, d_v)
    out = edge_attention(
        q,
        k,
        v,
        plan["nbr_idx"],
        edge_bias=plan["edge_bias"],
        nbr_mask=plan["nbr_mask"],
        scale=plan["scale"],
    )
    return mod.out_proj(out.reshape(*lead, n, h * d_v))


def _make_sparse_attn_wrapper(orig_fn: Any) -> Any:
    def _sparse_attn_wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            plan = _prepare_sparse_attn(self, args, kwargs)
        except Exception:
            plan = None
        if plan is None:
            record_decline("sparse_models", "sparse_knn_attn", "ineligible")
            return orig_fn(self, *args, **kwargs)
        out = _run_sparse_attn(self, plan)
        ref_t = plan["q"] if plan["mode"] == "bare" else plan["x"]
        record_dispatch("sparse_models", "sparse_knn_attn", ref_t.device.type)
        return out

    try:
        functools.update_wrapper(_sparse_attn_wrapped, orig_fn)
    except Exception:
        pass
    _sparse_attn_wrapped.__afm_sparse_orig__ = orig_fn  # type: ignore[attr-defined]
    return _sparse_attn_wrapped


# ---------------------------------------------------------------------------
# Public patch/unpatch API & Plugin
# ---------------------------------------------------------------------------


def _install_attr_patch(
    mod_or_cls: Any,
    attr: str,
    factory: Any,
    *,
    plugin_name: str,
    strict: bool,
) -> tuple[bool, str, str]:
    is_cls = isinstance(mod_or_cls, type)
    if is_cls:
        sym = f"{mod_or_cls.__module__}.{mod_or_cls.__qualname__}.{attr}"
        cur_owner = PATCH_MANAGER.get_owner(mod_or_cls, attr)
        if cur_owner == plugin_name:
            return True, "already_patched", sym
        if cur_owner is not None:
            return False, "already_owned", sym
        PATCH_MANAGER.patch_attr_with(
            mod_or_cls,
            attr,
            factory,
            owner_plugin=plugin_name,
            allow_same_owner=True,
        )
        return True, "patched", sym

    sym = f"{type(mod_or_cls).__module__}.{type(mod_or_cls).__qualname__}<id={id(mod_or_cls)}>.{attr}"
    installed = patch_instance_method(
        mod_or_cls,
        attr,
        factory,
        owner_plugin=plugin_name,
        strict=strict,
    )
    return True, ("patched" if installed else "already_patched"), sym


def patch_sparse_module(
    mod_or_cls: Any,
    dialect: str = "auto",
    *,
    plugin_name: str = "sparse_models",
    strict: bool = False,
) -> PatchResult:
    """Reversibly patch a LigandMPNN or sparse kNN attention class/instance."""
    if dialect not in _VALID_DIALECTS:
        raise ValueError(f"Unsupported sparse dialect={dialect!r}; expected one of {sorted(_VALID_DIALECTS)}")
    if not native_trunk_enabled():
        return PatchResult(plugin_name, active=False, reason="disabled_by_env")
    inelig = check_plugin_backend_eligibility(plugin_name, strict=strict)
    if inelig is not None:
        return inelig
    if _explicit_api_opted_out(mod_or_cls):
        return PatchResult(plugin_name, active=False, reason="explicit_api")

    eff_dialect = detect_sparse_dialect(mod_or_cls) if dialect == "auto" else dialect
    if eff_dialect is None:
        return PatchResult(plugin_name, active=False, reason="unsupported_sparse_module")

    patched_syms: list[str] = []
    with _STATE_LOCK:
        if eff_dialect == "ligandmpnn_features":
            if hasattr(mod_or_cls, "_dist"):
                ok, _reason, sym = _install_attr_patch(
                    mod_or_cls, "_dist", _make_dist_wrapper, plugin_name=plugin_name, strict=strict
                )
                if ok:
                    patched_syms.append(sym)
            if hasattr(mod_or_cls, "cross_knn"):
                ok, _reason, sym = _install_attr_patch(
                    mod_or_cls, "cross_knn", _make_cross_knn_wrapper, plugin_name=plugin_name, strict=strict
                )
                if ok:
                    patched_syms.append(sym)
        elif eff_dialect in ("ligandmpnn_enc", "ligandmpnn_dec"):
            is_enc = eff_dialect == "ligandmpnn_enc"
            ok, _reason, sym = _install_attr_patch(
                mod_or_cls,
                "forward",
                lambda orig: _make_mpnn_layer_wrapper(orig, is_enc=is_enc),
                plugin_name=plugin_name,
                strict=strict,
            )
            if ok:
                patched_syms.append(sym)
        elif eff_dialect == "sparse_knn_attn":
            ok, _reason, sym = _install_attr_patch(
                mod_or_cls,
                "forward",
                _make_sparse_attn_wrapper,
                plugin_name=plugin_name,
                strict=strict,
            )
            if ok:
                patched_syms.append(sym)

    if patched_syms:
        return PatchResult(plugin_name, active=True, reason="patched", patched_symbols=tuple(patched_syms))
    return PatchResult(plugin_name, active=False, reason="no_patchable_methods")


def unpatch_sparse_module(mod_or_cls: Any, *, plugin_name: str = "sparse_models") -> PatchResult:
    """Restore patched methods on a sparse-edge class or instance."""
    with _STATE_LOCK:
        for attr in ("forward", "_dist", "cross_knn"):
            if isinstance(mod_or_cls, type):
                PATCH_MANAGER.unpatch_attr(mod_or_cls, attr, owner_plugin=plugin_name)
            else:
                unpatch_instance_method(mod_or_cls, attr, plugin_name)
    return PatchResult(plugin_name, active=False, reason="unpatched")


class SparseModelsPlugin(UpstreamPlugin):
    """Reversible Layer-2 zero-patch plugin for sparse-edge & kNN models."""

    name = "sparse_models"
    layer = 2
    # MPNN modules keep auto-trigger ownership exclusively with the fused `mpnn`
    # Layer-2 plugin; explicit patch_sparse_models() still scans all entries in
    # _TARGET_CLASSES.
    trigger_modules = ()

    def patch(self, *, strict: bool = False, allow_import: bool = False) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig

        patched: list[str] = []
        saw_explicit_api = False

        with PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name, dialect in _TARGET_CLASSES:
                if package_uses_explicit_api(mod_name):
                    saw_explicit_api = True
                    continue
                mod = sys.modules.get(mod_name)
                if mod is None:
                    if not allow_import or mod_name in sys.modules:
                        continue
                    try:
                        mod = importlib.import_module(mod_name)
                    except Exception:
                        continue
                cls = getattr(mod, cls_name, None)
                if not isinstance(cls, type):
                    continue
                if _explicit_api_opted_out(cls):
                    saw_explicit_api = True
                    continue
                res = patch_sparse_module(cls, dialect=dialect, plugin_name=self.name, strict=strict)
                if res.active:
                    patched.extend(res.patched_symbols)

        if patched:
            self._patched_symbols = sorted(set(self._patched_symbols) | set(patched))
            self._active = True
            return PatchResult(
                self.name,
                active=True,
                reason="patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        if self._active:
            return PatchResult(
                self.name,
                active=True,
                reason="already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        if saw_explicit_api:
            return PatchResult(self.name, active=False, reason="explicit_api")
        reason = "sparse_upstream_not_installed"
        if strict:
            raise RuntimeError(f"sparse_models plugin unavailable: {reason}")
        return PatchResult(self.name, active=False, reason=reason)

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            unpatch_all_instance_methods(self.name)
            PATCH_MANAGER.unpatch_plugin(self.name)
            self._patched_symbols.clear()
            self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


# Deliberately do NOT auto-call register_plugin() at import time; Track W14-I wires
# registration and sitecustomize triggers together so existing registry parity holds.
PLUGIN = SparseModelsPlugin()


def patch_sparse_models(*, strict: bool = False, allow_import: bool = False) -> PatchResult:
    """Install reversible zero-patch Layer-2 hooks for sparse-edge model modules."""
    return PLUGIN.patch(strict=strict, allow_import=allow_import)


def unpatch_sparse_models() -> PatchResult:
    """Restore all patched sparse-edge model classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "PLUGIN",
    "SparseModelsPlugin",
    "compute_protein_ligand_knn",
    "detect_sparse_dialect",
    "patch_sparse_models",
    "patch_sparse_module",
    "unpatch_sparse_models",
    "unpatch_sparse_module",
]
