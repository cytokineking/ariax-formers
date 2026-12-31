# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Clean Layer-2 neural-network module adapter for Invariant Point Attention (IPA) models.

Accelerates the O(N^2) 3D frame-attention core strictly at the ``nn.Module``
boundary while keeping every upstream module's own input/output linear
projections intact (preserving upstream linear weights without weight-slab rewrites or Layer-3 pipeline patches).

Supported structural dialects:
  - ``"openfold"``: OpenFold / Frame2Seq / Genie-3
    (``linear_q``, ``linear_kv``, ``linear_q_points``, ``linear_kv_points``,
    ``linear_b``, ``head_weights``, ``linear_out``).
  - ``"bioemu"``: BioEmu ``SAAttention`` / pair-free IPA
    (``linear_q``, ``linear_k``, ``linear_v``, ``linear_q_points``,
    ``linear_k_points``, ``linear_v_points``, ``head_weights``, ``linear_out``).
  - ``"igfold"``: IgFold IPA
    (``to_q``/``to_kv`` or ``q_proj``/``k_proj``/``v_proj``, point projections,
    ``point_weights``, ``to_out``/``out_proj``/``linear_out``).
  - ``"igfold_lucidrains"``: upstream IgFold ``IPABlock.InvariantPointAttention``
    (``to_scalar_q``/``k``/``v``, ``to_point_q``/``k``/``v``, ``point_weights``,
    optional ``to_pairwise_attn_bias`` Sequential(Linear, Rearrange), ``to_out``;
    right-multiplied rotations and interleaved point output layout).

Design invariants:
  - ZERO eager ``import torch``, ``import jax``, or ``import numpy`` at module load.
  - Honors ``__ariax_formers_explicit_api__ = 1``, ``native_trunk_enabled()``, and
    ``check_plugin_backend_eligibility()``.
  - Fails open cleanly before touching upstream state on any unsupported arg,
    shape, dtype, frame representation, or pre-dispatch error, and never
    double-executes upstream if upstream raises.
"""
from __future__ import annotations

import functools
import inspect
import importlib
import math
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

_STATE_LOCK = threading.RLock()

_MAX_HEADS = 64
_MAX_HEAD_DIM = 256
_MAX_POINTS = 64
_MAX_PAIR_DIM = 512

_VALID_DIALECTS = frozenset({"auto", "openfold", "bioemu", "igfold", "igfold_lucidrains"})
_VALID_PTS_LAYOUTS = frozenset({"auto", "split_xyz", "interleaved"})

_TARGET_CLASSES: tuple[tuple[str, str, str], ...] = (
    ("openfold.model.structure_module", "InvariantPointAttention", "openfold"),
    ("genie.model.modules.invariant_point_attention", "InvariantPointAttention", "openfold"),
    ("genie3.generation.model.module.invariant_point_attention", "InvariantPointAttention", "openfold"),
    ("bioemu.structure_module", "SAAttention", "bioemu"),
    ("ImmuneBuilder.models", "InvariantPointAttention", "openfold"),
    ("igfold.model.components.IPABlock", "InvariantPointAttention", "igfold"),
    ("frame2seq.openfold.model.structure_module", "InvariantPointAttention", "openfold"),
)

_OPENFOLD_REQUIRED = (
    "linear_q",
    "linear_kv",
    "linear_q_points",
    "linear_kv_points",
    "head_weights",
    "linear_out",
)
_BIOEMU_REQUIRED = (
    "linear_q",
    "linear_k",
    "linear_v",
    "linear_q_points",
    "linear_k_points",
    "linear_v_points",
    "head_weights",
    "linear_out",
)
_IGFOLD_KV_REQUIRED = ("to_q", "to_kv", "to_q_points", "to_kv_points", "point_weights")
_IGFOLD_SPLIT_REQUIRED = ("q_proj", "k_proj", "v_proj", "q_points", "k_points", "v_points", "point_weights")
_IGFOLD_LUCIDRAINS_LINEARS = (
    "to_scalar_q",
    "to_scalar_k",
    "to_scalar_v",
    "to_point_q",
    "to_point_k",
    "to_point_v",
    "to_out",
)
_IGFOLD_LUCIDRAINS_REQUIRED = (*_IGFOLD_LUCIDRAINS_LINEARS, "point_weights")
_IGFOLD_PAIR_BIAS_PATTERN = "b ... h -> (b h) ..."
_HOOK_DICT_ATTRS = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_full_backward_hooks",
    "_full_backward_pre_hooks",
)


def _has_live_hooks(sub: Any) -> bool:
    """Return True if *sub* or any descendant module has live forward/backward hooks."""
    if sub is None:
        return False
    modules_fn = getattr(sub, "modules", None)
    if callable(modules_fn):
        try:
            items = [sub, *modules_fn()]
        except Exception:
            return True
    else:
        items = [sub]
    seen: set[int] = set()
    for m in items:
        mid = id(m)
        if mid in seen:
            continue
        seen.add(mid)
        for attr in _HOOK_DICT_ATTRS:
            hooks = getattr(m, attr, None)
            if hooks:
                return True
    return False


def _has_low_precision_param(layer: Any, low_dtypes: tuple[Any, ...]) -> bool:
    if layer is None:
        return False
    for attr in ("weight", "bias"):
        param = getattr(layer, attr, None)
        if param is not None and getattr(param, "dtype", None) in low_dtypes:
            return True
    return False


def _is_non_fp32_autocast_active(torch: Any, dev_type: str) -> bool:
    """Return True if PyTorch autocast is active on *dev_type* with a non-FP32 dtype."""
    is_ac = False
    if hasattr(torch, "is_autocast_enabled"):
        try:
            is_ac = bool(torch.is_autocast_enabled(dev_type))
        except TypeError:
            if dev_type == "cuda":
                is_ac = bool(torch.is_autocast_enabled())
            elif dev_type == "cpu" and hasattr(torch, "is_autocast_cpu_enabled"):
                is_ac = bool(torch.is_autocast_cpu_enabled())
    if not is_ac:
        return False
    ac_dtype: Any = None
    if hasattr(torch, "get_autocast_dtype"):
        try:
            ac_dtype = torch.get_autocast_dtype(dev_type)
        except (TypeError, RuntimeError):
            ac_dtype = None
    elif dev_type == "cuda" and hasattr(torch, "get_autocast_gpu_dtype"):
        ac_dtype = torch.get_autocast_gpu_dtype()
    elif dev_type == "cpu" and hasattr(torch, "get_autocast_cpu_dtype"):
        ac_dtype = torch.get_autocast_cpu_dtype()
    return ac_dtype != torch.float32


def _has_all(obj: Any, names: tuple[str, ...]) -> bool:
    return all(hasattr(obj, n) for n in names)


def _accepts_single_arg(layer: Any) -> bool:
    if not callable(layer):
        return False
    target = getattr(layer, "forward", layer)
    try:
        sig = inspect.signature(target)
    except (TypeError, ValueError):
        return True
    try:
        sig.bind(object())
        return True
    except TypeError:
        return False


def _is_openfold_point_projection(layer: Any) -> bool:
    """True only for verified 2-arg OpenFold ``PointProjection(activations, rigids)`` modules."""
    inner = getattr(layer, "linear", None)
    if not callable(inner):
        return False
    if type(layer).__name__ not in ("PointProjection", "PointProjectionMultimer"):
        return False
    children_fn = getattr(layer, "children", None)
    if callable(children_fn):
        try:
            children = list(children_fn())
            if children and children != [inner]:
                return False
        except Exception:
            return False
    target = getattr(layer, "forward", layer)
    try:
        sig = inspect.signature(target)
        sig.bind(object(), object())
    except (TypeError, ValueError):
        return False
    return True


def _eval_point_proj(layer: Any, s: Any, dialect: str) -> Any:
    if dialect == "openfold" and _is_openfold_point_projection(layer):
        return layer.linear(s)
    return layer(s)


def _linear_out_features(layer: Any) -> int | None:
    if layer is None:
        return None
    out_f = getattr(layer, "out_features", None)
    if isinstance(out_f, int):
        return out_f
    inner = getattr(layer, "linear", None)
    if inner is not None:
        inner_out = getattr(inner, "out_features", None)
        if isinstance(inner_out, int):
            return inner_out
    w = getattr(layer, "weight", None)
    if w is not None and getattr(w, "ndim", 0) == 2:
        return int(w.shape[0])
    return None


def _linear_in_features(layer: Any) -> int | None:
    if layer is None:
        return None
    in_f = getattr(layer, "in_features", None)
    if isinstance(in_f, int):
        return in_f
    inner = getattr(layer, "linear", None)
    if inner is not None:
        inner_in = getattr(inner, "in_features", None)
        if isinstance(inner_in, int):
            return inner_in
    w = getattr(layer, "weight", None)
    if w is not None and getattr(w, "ndim", 0) == 2:
        return int(w.shape[1])
    return None


def _get_out_layer(mod: Any) -> Any | None:
    for name in ("linear_out", "to_out", "out_proj"):
        layer = getattr(mod, name, None)
        if callable(layer):
            return layer
    return None


def _get_pair_bias_layer(mod: Any) -> Any | None:
    for name in ("linear_b", "to_pair_bias", "pair_bias_proj"):
        layer = getattr(mod, name, None)
        if callable(layer):
            return layer
    return None


def _get_head_weights(mod: Any) -> Any | None:
    for name in ("head_weights", "point_weights"):
        hw = getattr(mod, name, None)
        if hw is not None and hasattr(hw, "numel"):
            return hw
    return None


def _is_multimer_ipa(mod_or_cls: Any) -> bool:
    cls_name = mod_or_cls.__name__ if isinstance(mod_or_cls, type) else type(mod_or_cls).__name__
    return cls_name == "InvariantPointAttentionMultimer" or bool(getattr(mod_or_cls, "is_multimer", False))


def _sig_has_param(fn: Any, param_name: str) -> bool:
    if fn is None:
        return False
    try:
        return param_name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _is_frame2seq_ipa(
    mod: Any,
    *,
    orig_fn: Any = None,
    has_attn_drop_param: bool = False,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> bool:
    cls = mod if isinstance(mod, type) else type(mod)
    mod_name = getattr(cls, "__module__", "") or ""
    if mod_name == "frame2seq" or mod_name.startswith("frame2seq."):
        return True
    if has_attn_drop_param:
        return True
    if orig_fn is not None and _sig_has_param(orig_fn, "attn_drop_rate"):
        return True
    if kwargs is not None and "attn_drop_rate" in kwargs:
        return True
    if len(args) >= 8:
        return True
    return False


def _is_finite_real(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_linear_like(layer: Any) -> bool:
    if not _accepts_single_arg(layer):
        return False
    in_f = getattr(layer, "in_features", None)
    out_f = getattr(layer, "out_features", None)
    if not (
        isinstance(in_f, int)
        and not isinstance(in_f, bool)
        and isinstance(out_f, int)
        and not isinstance(out_f, bool)
    ):
        return False
    children_fn = getattr(layer, "children", None)
    if callable(children_fn):
        try:
            if list(children_fn()):
                return False
        except Exception:
            return False
    return True


def _extract_igfold_pair_bias_linear(layer: Any) -> Any | None:
    if layer is None or not callable(layer):
        return None
    if type(layer).__name__ != "Sequential":
        return None
    children_fn = getattr(layer, "children", None)
    if not callable(children_fn):
        return None
    try:
        children = list(children_fn())
    except Exception:
        return None
    if len(children) != 2:
        return None
    lin, rearr = children[0], children[1]
    if not _is_linear_like(lin):
        return None
    if type(rearr).__name__ != "Rearrange":
        return None
    rearr_children_fn = getattr(rearr, "children", None)
    if callable(rearr_children_fn):
        try:
            if list(rearr_children_fn()):
                return None
        except Exception:
            return None
    pattern = getattr(rearr, "pattern", None)
    if not isinstance(pattern, str) or " ".join(pattern.split()) != _IGFOLD_PAIR_BIAS_PATTERN:
        return None
    if getattr(rearr, "axes_lengths", None):
        return None
    return lin


def _is_igfold_lucidrains(mod_or_cls: Any) -> bool:
    if not _has_all(mod_or_cls, _IGFOLD_LUCIDRAINS_REQUIRED):
        return False
    heads = getattr(mod_or_cls, "heads", None)
    if not isinstance(heads, int) or isinstance(heads, bool) or heads < 1 or heads > _MAX_HEADS:
        return False
    req_pair = getattr(mod_or_cls, "require_pairwise_repr", None)
    if not isinstance(req_pair, bool):
        return False
    pw = getattr(mod_or_cls, "point_weights", None)
    if pw is None or not callable(getattr(pw, "numel", None)):
        return False
    try:
        if int(pw.numel()) != heads:
            return False
    except Exception:
        return False
    for name in _IGFOLD_LUCIDRAINS_LINEARS:
        if not _is_linear_like(getattr(mod_or_cls, name, None)):
            return False
    if not _is_finite_real(getattr(mod_or_cls, "scalar_attn_logits_scale", None)):
        return False
    if not _is_finite_real(getattr(mod_or_cls, "point_attn_logits_scale", None)):
        return False
    eps = getattr(mod_or_cls, "eps", 1e-8)
    if not _is_finite_real(eps) or float(eps) < 0.0:
        return False
    if req_pair:
        if not _is_finite_real(getattr(mod_or_cls, "pairwise_attn_logits_scale", None)):
            return False
        pb_lin = _extract_igfold_pair_bias_linear(getattr(mod_or_cls, "to_pairwise_attn_bias", None))
        if pb_lin is None or _linear_out_features(pb_lin) != heads:
            return False
    else:
        if getattr(mod_or_cls, "to_pairwise_attn_bias", None) is not None:
            return False
    return True


def _is_cuda_stream_capturing(tensor: Any) -> bool:
    if getattr(tensor, "device", None) is None or tensor.device.type != "cuda":
        return False
    import torch

    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return True


def _is_all_valid_mask(mask: Any) -> bool:
    import torch

    if _is_cuda_stream_capturing(mask):
        return False
    if mask.dtype == torch.bool:
        mask_bool = mask
    elif mask.is_floating_point():
        mask_bool = torch.isfinite(mask) & (mask > 0)
    else:
        mask_bool = mask > 0
    return bool(mask_bool.all())


def _is_zero_drop_rate(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return float(val) == 0.0
    return False


def detect_ipa_dialect(mod_or_cls: Any) -> str | None:
    """Structurally detect an upstream IPA dialect (``openfold`` | ``bioemu`` | ``igfold`` | ``igfold_lucidrains``)."""
    if not hasattr(mod_or_cls, "forward"):
        return None
    if _is_multimer_ipa(mod_or_cls):
        return None
    if _has_all(mod_or_cls, _BIOEMU_REQUIRED):
        return "bioemu"
    if _has_all(mod_or_cls, _OPENFOLD_REQUIRED):
        return "openfold"
    if _is_igfold_lucidrains(mod_or_cls):
        return "igfold_lucidrains"
    if _has_all(mod_or_cls, _IGFOLD_KV_REQUIRED) and _get_out_layer(mod_or_cls) is not None:
        return "igfold"
    if _has_all(mod_or_cls, _IGFOLD_SPLIT_REQUIRED) and _get_out_layer(mod_or_cls) is not None:
        return "igfold"
    return None


def _explicit_api_opted_out(target: Any) -> bool:
    cls = target if isinstance(target, type) else type(target)
    cls_mod = getattr(cls, "__module__", "") or ""
    if cls_mod and package_uses_explicit_api(cls_mod):
        return True
    return False


def _extract_rigid_frames(r: Any) -> tuple[Any, Any] | None:
    """Extract ``(rot_mats, trans)`` from an OpenFold ``Rigid`` or ``(rot, trans)`` tuple."""
    if r is None:
        return None
    if isinstance(r, (tuple, list)) and len(r) == 2:
        rot, trans = r[0], r[1]
    elif hasattr(r, "get_rots") and hasattr(r, "get_trans"):
        rots_obj = r.get_rots()
        rot = rots_obj.get_rot_mats() if hasattr(rots_obj, "get_rot_mats") else rots_obj
        trans = r.get_trans()
    elif hasattr(r, "rots") and hasattr(r, "trans"):
        rots_obj = r.rots
        rot = rots_obj.get_rot_mats() if hasattr(rots_obj, "get_rot_mats") else rots_obj
        trans = r.trans
    else:
        return None
    if not (hasattr(rot, "shape") and hasattr(trans, "shape")):
        return None
    if rot.ndim < 3 or trans.ndim < 2:
        return None
    if tuple(rot.shape[-2:]) != (3, 3) or int(trans.shape[-1]) != 3:
        return None
    if tuple(rot.shape[:-2]) != tuple(trans.shape[:-1]):
        return None
    return rot, trans


def _parse_igfold_lucidrains_call(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any | None, Any, Any, Any | None, Any | None] | None:
    allowed_kw = frozenset(
        {"single_repr", "pairwise_repr", "rotations", "translations", "mask", "key_padding_mask"}
    )
    if not set(kwargs.keys()).issubset(allowed_kw):
        return None
    if len(args) > 2:
        return None
    if len(args) >= 1:
        if "single_repr" in kwargs:
            return None
        single_repr = args[0]
    else:
        single_repr = kwargs.get("single_repr")
    if len(args) >= 2:
        if "pairwise_repr" in kwargs:
            return None
        pairwise_repr = args[1]
    else:
        pairwise_repr = kwargs.get("pairwise_repr")
    rotations = kwargs.get("rotations")
    translations = kwargs.get("translations")
    mask = kwargs.get("mask")
    key_padding_mask = kwargs.get("key_padding_mask")
    if single_repr is None or rotations is None or translations is None:
        return None
    return single_repr, pairwise_repr, rotations, translations, mask, key_padding_mask


def _parse_ipa_call(
    dialect: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any | None, Any, Any | None] | None:
    """Strictly parse ``(s, z, r, mask)``; return ``None`` on any unknown kwarg or arity."""
    if dialect == "igfold_lucidrains":
        parsed_ig = _parse_igfold_lucidrains_call(args, kwargs)
        if parsed_ig is None:
            return None
        single_repr, pairwise_repr, rotations, translations, mask, key_padding_mask = parsed_ig
        eff_mask = mask if mask is not None else key_padding_mask
        return single_repr, pairwise_repr, (rotations, translations), eff_mask
    base_kw = {"s", "x", "z", "pairwise_repr", "r", "t", "frames", "rigids", "mask", "inplace_safe", "_offload_inference"}
    if dialect == "openfold":
        allowed_kw = frozenset(base_kw | {"_z_reference_list", "attn_drop_rate"})
    else:
        allowed_kw = frozenset(base_kw)
    if not set(kwargs.keys()).issubset(allowed_kw):
        return None
    if kwargs.get("_offload_inference", False):
        return None
    if dialect == "openfold":
        if kwargs.get("_z_reference_list", None) is not None:
            return None
        if "attn_drop_rate" in kwargs and not _is_zero_drop_rate(kwargs["attn_drop_rate"]):
            return None

    frame_keys = [k for k in ("r", "t", "frames", "rigids") if k in kwargs]
    if len(frame_keys) > 1:
        return None
    s_keys = [k for k in ("s", "x") if k in kwargs]
    if len(s_keys) > 1:
        return None
    z_keys = [k for k in ("z", "pairwise_repr") if k in kwargs]
    if len(z_keys) > 1:
        return None

    s = kwargs[s_keys[0]] if s_keys else None
    z = kwargs[z_keys[0]] if z_keys else None
    r = kwargs[frame_keys[0]] if frame_keys else None
    mask = kwargs.get("mask")

    if dialect == "openfold":
        if len(args) > 8:
            return None
        if len(args) >= 1:
            if s is not None:
                return None
            s = args[0]
        if len(args) >= 2:
            if z is not None:
                return None
            z = args[1]
        if len(args) >= 3:
            if r is not None:
                return None
            r = args[2]
        if len(args) >= 4:
            if mask is not None:
                return None
            mask = args[3]
        if len(args) >= 5 and "inplace_safe" in kwargs:
            return None
        if len(args) >= 6:
            if "_offload_inference" in kwargs or args[5]:
                return None  # duplicate or _offload_inference=True
        if len(args) >= 7:
            if "_z_reference_list" in kwargs or args[6] is not None:
                return None  # duplicate or non-None _z_reference_list
        if len(args) >= 8:
            if "attn_drop_rate" in kwargs or not _is_zero_drop_rate(args[7]):
                return None  # duplicate or nonzero attn_drop_rate
    else:
        # bioemu / igfold: (s, r, mask=None) or (s, z, r, mask=None)
        if len(args) > 4:
            return None
        if len(args) == 2:
            if s is not None or r is not None:
                return None
            s, r = args[0], args[1]
        elif len(args) == 3:
            # Disambiguate (s, r, mask) vs (s, z, r) structurally by frame check on args[1].
            if _extract_rigid_frames(args[1]) is not None:
                if s is not None or r is not None or mask is not None:
                    return None
                s, r, mask = args[0], args[1], args[2]
            else:
                if s is not None or z is not None or r is not None:
                    return None
                s, z, r = args[0], args[1], args[2]
        elif len(args) == 4:
            if s is not None or z is not None or r is not None or mask is not None:
                return None
            s, z, r, mask = args[0], args[1], args[2], args[3]
        elif len(args) == 1:
            if s is not None:
                return None
            s = args[0]

    if s is None or r is None:
        return None
    if dialect == "bioemu" and z is not None:
        return None
    return s, z, r, mask


def _resolve_dims(mod: Any, dialect: str, s: Any, z: Any | None) -> dict[str, Any] | None:
    hw = _get_head_weights(mod)
    if hw is None:
        return None
    h = getattr(mod, "no_heads", None)
    if h is None:
        h = getattr(mod, "num_heads", None)
    if h is None:
        h = getattr(mod, "n_heads", None)
    if h is None:
        h = int(hw.numel())
    if not isinstance(h, int) or h < 1 or h > _MAX_HEADS or int(hw.numel()) != h:
        return None

    out_layer = _get_out_layer(mod)
    out_in = _linear_in_features(out_layer)
    if out_in is None:
        return None

    if dialect == "openfold":
        q_layer = mod.linear_q
        kv_layer = mod.linear_kv
        qp_layer = mod.linear_q_points
        kvp_layer = mod.linear_kv_points
    elif dialect == "bioemu":
        q_layer = mod.linear_q
        kv_layer = None
        qp_layer = mod.linear_q_points
        kvp_layer = None
    else:  # igfold
        if hasattr(mod, "to_q") and hasattr(mod, "to_kv"):
            q_layer = mod.to_q
            kv_layer = mod.to_kv
            qp_layer = mod.to_q_points
            kvp_layer = mod.to_kv_points
        else:
            q_layer = mod.q_proj
            kv_layer = None
            qp_layer = mod.q_points
            kvp_layer = None

    q_out = _linear_out_features(q_layer)
    if q_out is None or q_out % h != 0:
        return None
    c_h = getattr(mod, "c_hidden", None) or getattr(mod, "head_dim", None) or getattr(mod, "c_ipa", None)
    if c_h is None:
        c_h = q_out // h
    if not isinstance(c_h, int) or c_h < 1 or c_h > _MAX_HEAD_DIM or q_out != h * c_h:
        return None

    if kv_layer is not None:
        kv_out = _linear_out_features(kv_layer)
        if kv_out != 2 * h * c_h:
            return None

    if not (_accepts_single_arg(qp_layer) or (dialect == "openfold" and _is_openfold_point_projection(qp_layer))):
        return None
    qp_out = _linear_out_features(qp_layer)
    if qp_out is None or qp_out % (3 * h) != 0:
        return None
    n_qp = (
        getattr(mod, "no_qk_points", None)
        or getattr(mod, "num_qk_points", None)
        or getattr(mod, "n_query_points", None)
        or getattr(mod, "num_query_points", None)
        or getattr(mod, "no_q_points", None)
    )
    if n_qp is None:
        n_qp = qp_out // (3 * h)
    if not isinstance(n_qp, int) or n_qp < 1 or n_qp > _MAX_POINTS or qp_out != 3 * h * n_qp:
        return None

    if kvp_layer is not None:
        if not (_accepts_single_arg(kvp_layer) or (dialect == "openfold" and _is_openfold_point_projection(kvp_layer))):
            return None
        kvp_out = _linear_out_features(kvp_layer)
        if kvp_out is None or kvp_out % (3 * h) != 0:
            return None
        total_p = kvp_out // (3 * h)
        n_vp = (
            getattr(mod, "no_v_points", None)
            or getattr(mod, "num_v_points", None)
            or getattr(mod, "n_value_points", None)
            or getattr(mod, "num_value_points", None)
        )
        if n_vp is None:
            n_vp = total_p - n_qp
        if not isinstance(n_vp, int) or n_vp < 1 or n_vp > _MAX_POINTS or (n_qp + n_vp) != total_p:
            return None
    else:
        kp_layer = mod.linear_k_points if dialect == "bioemu" else mod.k_points
        vp_layer = mod.linear_v_points if dialect == "bioemu" else mod.v_points
        if not (_accepts_single_arg(kp_layer) and _accepts_single_arg(vp_layer)):
            return None
        if _linear_out_features(kp_layer) != 3 * h * n_qp:
            return None
        vp_out = _linear_out_features(vp_layer)
        if vp_out is None or vp_out % (3 * h) != 0:
            return None
        n_vp = vp_out // (3 * h)
        if n_vp < 1 or n_vp > _MAX_POINTS:
            return None

    c_z = 0
    pair_bias_layer = _get_pair_bias_layer(mod)
    if z is not None:
        if pair_bias_layer is None:
            return None
        if z.ndim != s.ndim + 1:
            return None
        c_z = int(z.shape[-1])
        if c_z < 0 or c_z > _MAX_PAIR_DIM:
            return None
        if _linear_out_features(pair_bias_layer) != h:
            return None
    elif pair_bias_layer is not None and dialect == "openfold":
        # OpenFold IPA requires z when linear_b is present unless linear_out excludes o_pair.
        if out_in != h * (c_h + 4 * n_vp):
            return None

    expected_out_in = h * (c_h + 4 * n_vp + c_z)
    if out_in != expected_out_in:
        return None

    return {
        "h": h,
        "c_h": c_h,
        "n_qp": n_qp,
        "n_vp": n_vp,
        "c_z": c_z,
        "hw": hw,
        "out_layer": out_layer,
        "pair_bias_layer": pair_bias_layer,
    }


def _prepare_igfold_lucidrains_dispatch(
    mod: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    decline_out: list[str] | None = None,
) -> dict[str, Any] | None:
    if not _is_igfold_lucidrains(mod):
        return None
    parsed = _parse_igfold_lucidrains_call(args, kwargs)
    if parsed is None:
        return None
    single_repr, pairwise_repr, rotations, translations, mask, key_padding_mask = parsed
    require_pairwise_repr = bool(mod.require_pairwise_repr)
    if require_pairwise_repr and pairwise_repr is None:
        return None
    if not require_pairwise_repr and pairwise_repr is not None:
        return None

    if not (hasattr(single_repr, "shape") and hasattr(single_repr, "dtype") and hasattr(single_repr, "device")):
        return None
    if single_repr.ndim != 3 or not single_repr.is_floating_point():
        return None
    b, n, dim = (int(single_repr.shape[0]), int(single_repr.shape[1]), int(single_repr.shape[2]))

    if not (hasattr(rotations, "shape") and hasattr(rotations, "is_floating_point") and rotations.is_floating_point()):
        return None
    if not (
        hasattr(translations, "shape") and hasattr(translations, "is_floating_point") and translations.is_floating_point()
    ):
        return None
    if tuple(rotations.shape) != (b, n, 3, 3) or tuple(translations.shape) != (b, n, 3):
        return None
    if rotations.device != single_repr.device or translations.device != single_repr.device:
        return None

    if pairwise_repr is not None:
        if not (
            hasattr(pairwise_repr, "shape")
            and hasattr(pairwise_repr, "is_floating_point")
            and pairwise_repr.is_floating_point()
        ):
            return None
        if tuple(pairwise_repr.shape[:-1]) != (b, n, n) or pairwise_repr.device != single_repr.device:
            return None

    import torch

    # Upstream IgFold transforms points (p @ R + t) in native input dtype, so BF16/FP16
    # rounding (e.g. 256 + 1 -> 256) diverges from FP32-promoted ipa_ops geometry.
    low_dtypes = (torch.bfloat16, torch.float16)
    if (
        single_repr.dtype in low_dtypes
        or rotations.dtype in low_dtypes
        or translations.dtype in low_dtypes
        or (pairwise_repr is not None and pairwise_repr.dtype in low_dtypes)
        or _is_non_fp32_autocast_active(torch, single_repr.device.type)
        or getattr(mod.point_weights, "dtype", None) in low_dtypes
        or any(_has_low_precision_param(getattr(mod, name, None), low_dtypes) for name in _IGFOLD_LUCIDRAINS_LINEARS)
    ):
        if decline_out is not None:
            decline_out.append("igfold_low_precision_geometry_unsupported")
        return None

    eff_mask: Any | None = None

    if mask is not None:
        if not hasattr(mask, "shape") or getattr(mask, "dtype", None) != torch.bool:
            return None
        if tuple(mask.shape) != (b, n) or mask.device != single_repr.device:
            return None
        if _is_cuda_stream_capturing(mask):
            if decline_out is not None:
                decline_out.append("cuda_graph_capture")
            return None
        if not bool(mask.all()):
            if decline_out is not None:
                decline_out.append("igfold_padded_mask_uniform_row_mismatch")
            return None

    if key_padding_mask is not None:
        if not hasattr(key_padding_mask, "shape") or getattr(key_padding_mask, "dtype", None) != torch.bool:
            return None
        if tuple(key_padding_mask.shape) != (b, n) or key_padding_mask.device != single_repr.device:
            return None
        if _is_cuda_stream_capturing(key_padding_mask):
            if decline_out is not None:
                decline_out.append("cuda_graph_capture")
            return None
        if not bool(key_padding_mask.any(dim=-1).all()):
            if decline_out is not None:
                decline_out.append("igfold_empty_key_padding_mask")
            return None
        eff_mask = key_padding_mask.unsqueeze(-2).expand(b, n, n)

    h = mod.heads
    hw = mod.point_weights
    for name in ("to_scalar_q", "to_scalar_k", "to_scalar_v", "to_point_q", "to_point_k", "to_point_v"):
        if _linear_in_features(getattr(mod, name)) != dim:
            return None

    q_out = _linear_out_features(mod.to_scalar_q)
    k_out = _linear_out_features(mod.to_scalar_k)
    v_out = _linear_out_features(mod.to_scalar_v)
    if q_out is None or k_out is None or v_out is None or q_out != k_out or q_out % h != 0 or v_out % h != 0:
        return None
    c_h = q_out // h
    c_v = v_out // h
    if c_h < 1 or c_h > _MAX_HEAD_DIM or c_v < 1 or c_v > _MAX_HEAD_DIM:
        return None

    qp_out = _linear_out_features(mod.to_point_q)
    kp_out = _linear_out_features(mod.to_point_k)
    vp_out = _linear_out_features(mod.to_point_v)
    if (
        qp_out is None
        or kp_out is None
        or vp_out is None
        or qp_out != kp_out
        or qp_out % (3 * h) != 0
        or vp_out % (3 * h) != 0
    ):
        return None
    n_qp = qp_out // (3 * h)
    n_vp = vp_out // (3 * h)
    if n_qp < 1 or n_qp > _MAX_POINTS or n_vp < 1 or n_vp > _MAX_POINTS:
        return None

    if require_pairwise_repr:
        pair_bias_layer = _extract_igfold_pair_bias_linear(mod.to_pairwise_attn_bias)
        if pair_bias_layer is None:
            return None
        if _has_low_precision_param(pair_bias_layer, low_dtypes):
            if decline_out is not None:
                decline_out.append("igfold_low_precision_geometry_unsupported")
            return None
        if _has_live_hooks(mod.to_pairwise_attn_bias):
            if decline_out is not None:
                decline_out.append("igfold_live_pair_bias_hooks")
            return None
        c_z = int(pairwise_repr.shape[-1])
        if c_z < 0 or c_z > _MAX_PAIR_DIM:
            return None
        if _linear_in_features(pair_bias_layer) != c_z or _linear_out_features(pair_bias_layer) != h:
            return None
        scale_b: float | None = float(mod.pairwise_attn_logits_scale)
    else:
        pair_bias_layer = None
        c_z = 0
        scale_b = None

    if _linear_in_features(mod.to_out) != h * (c_v + 4 * n_vp + c_z):
        return None

    return {
        "dialect": "igfold_lucidrains",
        "pts_layout": "interleaved",
        "raw_head_weights": True,
        "s": single_repr,
        "z": pairwise_repr,
        "rot": rotations,
        "trans": translations,
        "mask": eff_mask,
        "h": h,
        "c_h": c_h,
        "c_v": c_v,
        "n_qp": n_qp,
        "n_vp": n_vp,
        "c_z": c_z,
        "hw": hw,
        "out_layer": mod.to_out,
        "pair_bias_layer": pair_bias_layer,
        "eps": float(getattr(mod, "eps", 1e-8)),
        "scale_s": float(mod.scalar_attn_logits_scale),
        "scale_p": float(mod.point_attn_logits_scale),
        "scale_b": scale_b,
    }


def _prepare_ipa_dispatch(
    mod: Any,
    dialect: str,
    pts_layout: str,
    raw_head_weights: bool,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    orig_fn: Any = None,
    has_attn_drop_param: bool = False,
    decline_out: list[str] | None = None,
) -> dict[str, Any] | None:
    if not native_trunk_enabled() or _explicit_api_opted_out(mod):
        return None
    if _is_multimer_ipa(mod):
        return None
    if dialect == "auto":
        eff_dialect = detect_ipa_dialect(mod)
    elif dialect == "igfold" and _is_igfold_lucidrains(mod):
        eff_dialect = "igfold_lucidrains"
    else:
        eff_dialect = dialect
    if eff_dialect == "igfold_lucidrains":
        return _prepare_igfold_lucidrains_dispatch(mod, args, kwargs, decline_out=decline_out)
    if eff_dialect not in ("openfold", "bioemu", "igfold"):
        return None
    parsed = _parse_ipa_call(eff_dialect, args, kwargs)
    if parsed is None:
        return None
    s, z, r, mask = parsed
    if not (hasattr(s, "shape") and hasattr(s, "dtype") and hasattr(s, "device")):
        return None
    if s.ndim < 2 or not s.is_floating_point():
        return None
    frames = _extract_rigid_frames(r)
    if frames is None:
        return None
    rot, trans = frames
    if not (hasattr(rot, "is_floating_point") and rot.is_floating_point()):
        return None
    if tuple(rot.shape[:-2]) != tuple(s.shape[:-1]):
        return None
    if rot.device != s.device or trans.device != s.device:
        return None
    if z is not None:
        if not (hasattr(z, "shape") and hasattr(z, "is_floating_point") and z.is_floating_point()):
            return None
        lead = tuple(s.shape[:-2])
        n = int(s.shape[-2])
        if tuple(z.shape[:-1]) != (*lead, n, n) or z.device != s.device:
            return None
    if mask is not None:
        if not hasattr(mask, "shape") or mask.device != s.device:
            return None
        lead = tuple(s.shape[:-2])
        n = int(s.shape[-2])
        if tuple(mask.shape) not in ((*lead, n), (*lead, n, n)):
            return None
        if eff_dialect == "openfold" and _is_frame2seq_ipa(
            mod,
            orig_fn=orig_fn,
            has_attn_drop_param=has_attn_drop_param,
            args=args,
            kwargs=kwargs,
        ):
            # Frame2Seq IPA uses finite additive masking (inf * (square_mask - 1), inf=1e5)
            # and feeds padded rows directly into LayerNorm/Transition/edge_transition,
            # whereas native IPA zeroes fully masked attention rows.
            if not _is_all_valid_mask(mask):
                if decline_out is not None:
                    decline_out.append("padded_mask_finite_inf_mismatch")
                return None

    dims = _resolve_dims(mod, eff_dialect, s, z)
    if dims is None:
        return None

    if pts_layout == "auto":
        if getattr(mod, "split_xyz", False) or eff_dialect == "openfold":
            eff_layout = "split_xyz"
        else:
            eff_layout = "interleaved"
    else:
        eff_layout = pts_layout

    return {
        "dialect": eff_dialect,
        "pts_layout": eff_layout,
        "raw_head_weights": raw_head_weights,
        "s": s,
        "z": z,
        "rot": rot,
        "trans": trans,
        "mask": mask,
        **dims,
    }


def _unpack_pts(torch: Any, raw: Any, lead: tuple[int, ...], n: int, h: int, p_count: int, layout: str) -> Any:
    if raw.ndim == len(lead) + 4 and tuple(raw.shape) == (*lead, n, h, p_count, 3):
        return raw
    if raw.ndim == len(lead) + 3 and tuple(raw.shape) == (*lead, n, h * p_count, 3):
        return raw.reshape(*lead, n, h, p_count, 3)
    if layout == "split_xyz":
        chunks = torch.split(raw, int(raw.shape[-1]) // 3, dim=-1)
        return torch.stack(chunks, dim=-1).reshape(*lead, n, h, p_count, 3)
    return raw.reshape(*lead, n, h, p_count, 3)


def _run_ipa_plan(mod: Any, plan: dict[str, Any]) -> Any:
    import torch
    from ariax_formers.torch.ipa_ops import invariant_point_attention

    dialect = plan["dialect"]
    layout = plan["pts_layout"]
    s = plan["s"]
    z = plan["z"]
    rot = plan["rot"]
    trans = plan["trans"]
    mask = plan["mask"]
    h = plan["h"]
    c_h = plan["c_h"]
    c_v = plan.get("c_v", c_h)
    n_qp = plan["n_qp"]
    n_vp = plan["n_vp"]
    hw = plan["hw"]
    out_layer = plan["out_layer"]
    pair_bias_layer = plan["pair_bias_layer"]
    lead = tuple(s.shape[:-2])
    n = int(s.shape[-2])

    if dialect == "openfold":
        q_s = mod.linear_q(s).reshape(*lead, n, h, c_h)
        kv_s = mod.linear_kv(s).reshape(*lead, n, h, 2 * c_h)
        k_s, v_s = torch.split(kv_s, c_h, dim=-1)
        q_pts = _unpack_pts(torch, _eval_point_proj(mod.linear_q_points, s, dialect), lead, n, h, n_qp, layout)
        kv_pts = _unpack_pts(torch, _eval_point_proj(mod.linear_kv_points, s, dialect), lead, n, h, n_qp + n_vp, layout)
        k_pts, v_pts = torch.split(kv_pts, [n_qp, n_vp], dim=-2)
    elif dialect == "bioemu":
        q_s = mod.linear_q(s).reshape(*lead, n, h, c_h)
        k_s = mod.linear_k(s).reshape(*lead, n, h, c_h)
        v_s = mod.linear_v(s).reshape(*lead, n, h, c_h)
        q_pts = _unpack_pts(torch, mod.linear_q_points(s), lead, n, h, n_qp, layout)
        k_pts = _unpack_pts(torch, mod.linear_k_points(s), lead, n, h, n_qp, layout)
        v_pts = _unpack_pts(torch, mod.linear_v_points(s), lead, n, h, n_vp, layout)
    elif dialect == "igfold_lucidrains":
        q_s = mod.to_scalar_q(s).reshape(*lead, n, h, c_h)
        k_s = mod.to_scalar_k(s).reshape(*lead, n, h, c_h)
        v_s = mod.to_scalar_v(s).reshape(*lead, n, h, c_v)
        q_pts = mod.to_point_q(s).reshape(*lead, n, h, n_qp, 3)
        k_pts = mod.to_point_k(s).reshape(*lead, n, h, n_qp, 3)
        v_pts = mod.to_point_v(s).reshape(*lead, n, h, n_vp, 3)
        # IgFold right-multiplies points (p @ R + t); ipa_ops left-multiplies (R @ p + t).
        rot = rot.transpose(-1, -2)
    else:  # igfold
        if hasattr(mod, "to_q") and hasattr(mod, "to_kv"):
            q_s = mod.to_q(s).reshape(*lead, n, h, c_h)
            kv_s = mod.to_kv(s).reshape(*lead, n, h, 2 * c_h)
            k_s, v_s = torch.split(kv_s, c_h, dim=-1)
            q_pts = _unpack_pts(torch, mod.to_q_points(s), lead, n, h, n_qp, layout)
            kv_pts = _unpack_pts(torch, mod.to_kv_points(s), lead, n, h, n_qp + n_vp, layout)
            k_pts, v_pts = torch.split(kv_pts, [n_qp, n_vp], dim=-2)
        else:
            q_s = mod.q_proj(s).reshape(*lead, n, h, c_h)
            k_s = mod.k_proj(s).reshape(*lead, n, h, c_h)
            v_s = mod.v_proj(s).reshape(*lead, n, h, c_h)
            q_pts = _unpack_pts(torch, mod.q_points(s), lead, n, h, n_qp, layout)
            k_pts = _unpack_pts(torch, mod.k_points(s), lead, n, h, n_qp, layout)
            v_pts = _unpack_pts(torch, mod.v_points(s), lead, n, h, n_vp, layout)

    pair_bias = pair_bias_layer(z) if (z is not None and pair_bias_layer is not None) else None
    # Keep geometry & head weights in strict IEEE-FP32 (prevents BF16/FP16 autocast from
    # bypassing the native Flash-IPA kernel and triggering double backward recomputation).
    if q_pts.dtype in (torch.bfloat16, torch.float16):
        q_pts = q_pts.to(torch.float32)
    if k_pts.dtype in (torch.bfloat16, torch.float16):
        k_pts = k_pts.to(torch.float32)
    if v_pts.dtype in (torch.bfloat16, torch.float16):
        v_pts = v_pts.to(torch.float32)
    if rot.dtype in (torch.bfloat16, torch.float16):
        rot = rot.to(torch.float32)
    if trans.dtype in (torch.bfloat16, torch.float16):
        trans = trans.to(torch.float32)
    if hw.dtype in (torch.bfloat16, torch.float16):
        hw = hw.to(torch.float32)
    if q_s.dtype == torch.bfloat16:
        if z is not None and z.dtype == torch.float32:
            z = z.to(torch.bfloat16)
        if pair_bias is not None and pair_bias.dtype == torch.float32:
            pair_bias = pair_bias.to(torch.bfloat16)
    if dialect == "igfold_lucidrains":
        eps = plan["eps"]
        scale_s = plan["scale_s"]
        scale_p = plan["scale_p"]
        scale_b = plan["scale_b"]
    else:
        eps = float(getattr(mod, "eps", 1e-8))
        scale_s = getattr(mod, "logit_scale_scalar", None)
        scale_p = getattr(mod, "logit_scale_point", None)
        scale_b = getattr(mod, "logit_scale_pair", None)

    out_s, out_pl, out_pn, out_p = invariant_point_attention(
        q_s,
        k_s,
        v_s,
        q_pts,
        k_pts,
        v_pts,
        rot,
        trans,
        hw,
        pair_bias=pair_bias,
        z=z,
        mask=mask,
        logit_scale_scalar=scale_s,
        logit_scale_point=scale_p,
        logit_scale_pair=scale_b,
        raw_head_weights=bool(plan["raw_head_weights"]),
        eps=eps,
    )

    o_flat = out_s.flatten(-2)
    pt_norm_flat = out_pn.flatten(-2)
    if dialect == "igfold_lucidrains":
        parts = [o_flat, out_pl.reshape(*lead, n, h * n_vp * 3), pt_norm_flat]
    else:
        pt_xyz = [x.flatten(-2) for x in torch.unbind(out_pl, dim=-1)]
        parts = [o_flat, *pt_xyz, pt_norm_flat]
    if out_p is not None:
        parts.append(out_p.flatten(-2))
    concat = torch.cat(parts, dim=-1).to(dtype=s.dtype)
    return out_layer(concat)


def _make_ipa_forward_wrapper(
    orig_fn: Any,
    *,
    dialect: str,
    pts_layout: str,
    raw_head_weights: bool,
) -> Any:
    has_attn_drop_param = _sig_has_param(orig_fn, "attn_drop_rate")

    def _ipa_wrapped_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        decline_reasons: list[str] = []
        try:
            plan = _prepare_ipa_dispatch(
                self,
                dialect,
                pts_layout,
                raw_head_weights,
                args,
                kwargs,
                orig_fn=orig_fn,
                has_attn_drop_param=has_attn_drop_param,
                decline_out=decline_reasons,
            )
        except Exception:
            plan = None
        if plan is None:
            record_decline("ipa_models", "ipa_fwd", decline_reasons[0] if decline_reasons else "ineligible")
            return orig_fn(self, *args, **kwargs)
        out = _run_ipa_plan(self, plan)
        record_dispatch("ipa_models", "ipa_fwd", plan["s"].device.type)
        return out

    try:
        functools.update_wrapper(_ipa_wrapped_forward, orig_fn)
    except Exception:
        pass
    _ipa_wrapped_forward.__afm_ipa_orig__ = orig_fn  # type: ignore[attr-defined]
    return _ipa_wrapped_forward


def patch_ipa_module(
    mod_or_cls: Any,
    dialect: str = "auto",
    *,
    pts_layout: str = "auto",
    raw_head_weights: bool = True,
    plugin_name: str = "ipa_models",
    strict: bool = False,
) -> PatchResult:
    """Reversibly patch an IPA class or ``nn.Module`` instance at its module boundary."""
    if dialect not in _VALID_DIALECTS:
        raise ValueError(f"Unsupported IPA dialect={dialect!r}; expected one of {sorted(_VALID_DIALECTS)}")
    if pts_layout not in _VALID_PTS_LAYOUTS:
        raise ValueError(f"Unsupported pts_layout={pts_layout!r}; expected one of {sorted(_VALID_PTS_LAYOUTS)}")
    if not native_trunk_enabled():
        return PatchResult(plugin_name, active=False, reason="disabled_by_env")
    inelig = check_plugin_backend_eligibility(plugin_name, strict=strict)
    if inelig is not None:
        return inelig
    if _explicit_api_opted_out(mod_or_cls):
        return PatchResult(plugin_name, active=False, reason="explicit_api")
    if _is_multimer_ipa(mod_or_cls):
        return PatchResult(plugin_name, active=False, reason="unsupported_ipa_module")

    detected = detect_ipa_dialect(mod_or_cls) if dialect == "auto" else dialect
    # Class objects might declare Linear layers in __init__ rather than on the class itself.
    is_cls = isinstance(mod_or_cls, type)
    if detected is None and not is_cls:
        return PatchResult(plugin_name, active=False, reason="unsupported_ipa_module")
    eff_dialect = dialect if is_cls else (detected or dialect)
    if not hasattr(mod_or_cls, "forward"):
        return PatchResult(plugin_name, active=False, reason="missing_forward")

    def _factory(orig_fn: Any) -> Any:
        return _make_ipa_forward_wrapper(
            orig_fn,
            dialect=eff_dialect,
            pts_layout=pts_layout,
            raw_head_weights=raw_head_weights,
        )

    with _STATE_LOCK:
        if is_cls:
            sym = f"{mod_or_cls.__module__}.{mod_or_cls.__qualname__}.forward"
            cur_owner = PATCH_MANAGER.get_owner(mod_or_cls, "forward")
            if cur_owner == plugin_name:
                return PatchResult(plugin_name, active=True, reason="already_patched", patched_symbols=(sym,))
            if cur_owner is not None:
                return PatchResult(plugin_name, active=False, reason="already_owned")
            PATCH_MANAGER.patch_attr_with(
                mod_or_cls,
                "forward",
                _factory,
                owner_plugin=plugin_name,
                allow_same_owner=True,
            )
            return PatchResult(plugin_name, active=True, reason="patched", patched_symbols=(sym,))

        sym = f"{type(mod_or_cls).__module__}.{type(mod_or_cls).__qualname__}<id={id(mod_or_cls)}>.forward"
        installed = patch_instance_method(
            mod_or_cls,
            "forward",
            _factory,
            owner_plugin=plugin_name,
            strict=strict,
        )
        return PatchResult(
            plugin_name,
            active=True,
            reason="patched" if installed else "already_patched",
            patched_symbols=(sym,),
        )


def unpatch_ipa_module(mod_or_cls: Any, *, plugin_name: str = "ipa_models") -> PatchResult:
    """Restore the original ``forward`` on a patched IPA class or instance."""
    with _STATE_LOCK:
        if isinstance(mod_or_cls, type):
            PATCH_MANAGER.unpatch_attr(mod_or_cls, "forward", owner_plugin=plugin_name)
        else:
            unpatch_instance_method(mod_or_cls, "forward", plugin_name)
    return PatchResult(plugin_name, active=False, reason="unpatched")


class IpaModelsPlugin(UpstreamPlugin):
    """Reversible Layer-2 zero-patch plugin for ecosystem IPA modules."""

    name = "ipa_models"
    layer = 2
    trigger_modules = tuple(dict.fromkeys(m for m, _, _ in _TARGET_CLASSES))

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
                if not isinstance(cls, type) or not hasattr(cls, "forward"):
                    continue
                if _explicit_api_opted_out(cls):
                    saw_explicit_api = True
                    continue
                res = patch_ipa_module(cls, dialect=dialect, plugin_name=self.name, strict=strict)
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
        reason = "ipa_upstream_not_installed"
        if strict:
            raise RuntimeError(f"ipa_models plugin unavailable: {reason}")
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
PLUGIN = IpaModelsPlugin()


def patch_ipa_models(*, strict: bool = False, allow_import: bool = False) -> PatchResult:
    """Install reversible zero-patch Layer-2 hooks for IPA model modules."""
    return PLUGIN.patch(strict=strict, allow_import=allow_import)


def unpatch_ipa_models() -> PatchResult:
    """Restore all patched IPA model classes and instances."""
    return PLUGIN.unpatch()


__all__ = [
    "IpaModelsPlugin",
    "PLUGIN",
    "detect_ipa_dialect",
    "patch_ipa_models",
    "patch_ipa_module",
    "unpatch_ipa_models",
    "unpatch_ipa_module",
]
