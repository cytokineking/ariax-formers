# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Zero-patch PyTorch plugin for **BoltzGen** (PairformerModule, PairformerNoSeqModule).

Respects every verified BoltzGen architectural quirk from source inspection:
  1. Checks ``isinstance(layer.s_post_norm, nn.Identity)`` on EVERY layer: if
     ``post_layer_norm=True`` or ``s_post_norm`` is non-Identity, fails open
     cleanly (``"s_post_norm_not_identity"``).
  2. NEVER patches ``MiniTriangularUpdate``, ``MiniformerModule``, or
     ``MiniformerNoSeqModule`` as standard TriMul.
  3. NEVER patches BoltzGen's double-gated lucidrains
     ``ConditionedTransitionBlock`` (``SwiGLU(Linear(d, 2*inner)(a)) * a_to_b(a)``)
     as standard SwiGLU — detects and fails open safely!
  4. Supports both the real BoltzGen attribute layout (fused ``p_in``/``g_in``,
     ``p_out``/``g_out``, ``ta.linear`` + ``ta.mha.linear_*``,
     ``apb.proj_z`` Sequential + ``layer.pre_norm_s``) and canonical mock
     layouts.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import importlib
import logging
import os
import threading
import types
from typing import Any
import weakref

from ariax_formers.core.contract import (
    CallContract,
    any_value,
    bind_strict_reason,
    is_verify_declined,
    maybe_verify_output,
    one_of,
    record_decline,
    record_dispatch,
    sanitize_verify_kwargs,
)
from ariax_formers.core.env import native_trunk_enabled
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    is_instance_method_patched,
    patch_instance_method,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    check_plugin_backend_eligibility,
    register_plugin,
)
from ariax_formers.plugins.boltz2 import (
    _APB_ATTRS,
    _TA_END_ATTRS,
    _TA_START_ATTRS,
    _TM_IN_ATTRS,
    _TM_OUT_ATTRS,
    _TS_ATTRS,
    _TZ_ATTRS,
    _attach_weak_wrapped,
    _autograd_active,
    _bf16_denoiser_enabled,
    _bind_contract_or_varargs,
    _can_accelerate_module,
    _capture_orig_forward,
    _capture_orig_kind,
    _check_block_unsupported_flags,
    _get_layers,
    _get_linear,
    _get_norm,
    _get_orig_sig_target,
    _get_sub,
    _get_workspace,
    _module_has_live_descendant_hooks,
    _infer_norm_eps,
    _infer_trans_factor,
    _invoke_orig_attr,
    _is_capturing_uncached,
    _is_pair_mask_supported_for_native,
    _is_stream_capturing_device,
    _is_swiglu_transition,
    _patch_weighted_rigid_align_symbols,
    _prepare_cuda_bf16_inputs,
    _put_linear,
    _put_norm,
    _resolve_cuda_arch_for_device,
    _resolve_op_mask_flags_and_class,
    _resolve_torch_plugin_precision_mode,
    _restore_orig_forward,
    _restore_tensor_dtype,
    _supported_batch_and_masks,
    _tag_all_valid_mask,
    _validate_trans_factor,
    detect_atom_transformer_module,
    detect_diffusion_transformer_module,
    patch_atom_transformer_module,
    patch_diffusion_transformer_module,
)

logger = logging.getLogger("ariax_formers.plugins.boltzgen")

_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_STATE_LOCK = threading.RLock()
_NON_INF_WS_LOCK = threading.RLock()
_NON_INF_WS_CACHE: dict[tuple[Any, ...], Any] = {}


def _is_upstream_boltzgen_miniformer(orig_fn: Any) -> bool:
    """Return True when *orig_fn* comes from upstream ``boltzgen.*``.

    Upstream ``boltzgen/model/layers/dropout.py:92-95`` multiplies by
    ``1.0 / (1.0 - dropout)`` (always FP32) and ``miniformer.py:123-129``
    explicitly promotes ``s`` to FP32 under ``autocast(enabled=False)``.
    """
    target = orig_fn.__func__ if isinstance(orig_fn, types.MethodType) else orig_fn
    target_mod = str(getattr(target, "__module__", "") or "")
    return target_mod.startswith("boltzgen.")


def _miniformer_expected_out_dtypes(
    orig_fn: Any,
    has_single: bool,
    s: Any,
    z: Any,
) -> tuple[Any, Any]:
    """Return ``(expected_s_dtype, expected_z_dtype)`` matching *orig_fn*."""
    import torch

    s_dtype = s.dtype if (has_single and s is not None) else z.dtype
    z_dtype = z.dtype
    if _is_upstream_boltzgen_miniformer(orig_fn):
        if z_dtype in (torch.float16, torch.bfloat16, torch.float32):
            z_dtype = torch.float32
        if has_single and s_dtype in (torch.float16, torch.bfloat16, torch.float32):
            s_dtype = torch.float32
    if not has_single or s is None:
        s_dtype = z_dtype
    return s_dtype, z_dtype


def _make_non_retaining_forward_ref(mod: Any, orig: Any) -> Any:
    """Return a zero-argument getter for *orig* without holding a strong ref to *mod*."""
    if isinstance(orig, types.MethodType) and orig.__self__ is mod:
        return weakref.WeakMethod(orig)
    return lambda _fn=orig: _fn


def _wraps_non_retaining(orig: Any) -> Any:
    """Like ``functools.wraps`` without setting ``__wrapped__`` to a bound method."""
    target = orig.__func__ if isinstance(orig, types.MethodType) else orig
    return functools.wraps(target)


_BG_WS_CLEAR_HOOK_REGISTERED = False


def clear_boltzgen_workspaces() -> int:
    """Release cached non-inference per-stream workspaces for BoltzGen."""
    with _NON_INF_WS_LOCK:
        removed = len(_NON_INF_WS_CACHE)
        _NON_INF_WS_CACHE.clear()
        return removed


def _register_bg_ws_clear_hook() -> None:
    global _BG_WS_CLEAR_HOOK_REGISTERED
    if _BG_WS_CLEAR_HOOK_REGISTERED:
        return
    try:
        from ariax_formers.torch import diffusion_graph as _dg

        reg = getattr(_dg, "register_graph_clear_hook", None)
        if callable(reg):
            reg(clear_boltzgen_workspaces)
            _BG_WS_CLEAR_HOOK_REGISTERED = True
    except Exception:
        pass


def _get_non_inference_workspace(device: Any) -> Any:
    import torch

    _register_bg_ws_clear_hook()
    dev = torch.device(device)
    with torch.inference_mode(False), torch.no_grad():
        ws = _get_workspace(dev)
        is_inf = False
        is_inf_fn = getattr(ws, "is_inference", None)
        if callable(is_inf_fn):
            try:
                is_inf = bool(is_inf_fn())
            except RuntimeError:
                is_inf = True
        if not is_inf:
            return ws
        # Persist the non-inference replacement so PfScopedCublas never caches
        # a raw void* pointing at an ephemeral clone freed on return.
        if dev.type == "cuda" and torch.cuda.is_available():
            dev_idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
            # Never share a cached replacement workspace across independent CUDA
            # graphs captured on the same stream (concurrent replay on separate
            # streams would race on the shared cuBLAS workspace).
            is_cap_fn = getattr(torch.cuda, "is_current_stream_capturing", None)
            if callable(is_cap_fn):
                try:
                    if bool(is_cap_fn()):
                        return ws.detach().clone()
                except RuntimeError:
                    pass
            stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream)
            key: tuple[Any, ...] = (dev_idx, stream_id)
        else:
            key = (str(dev), 0)
        with _NON_INF_WS_LOCK:
            cached = _NON_INF_WS_CACHE.get(key)
            if cached is None or cached.device != dev or cached.numel() < ws.numel():
                cached = ws.detach().clone()
                _NON_INF_WS_CACHE[key] = cached
            return cached


_EMPTY_TENSOR_LOCK = threading.RLock()
_EMPTY_TENSOR_CACHE: dict[tuple[Any, Any], Any] = {}

_BENIGN_BOLTZGEN_KWARGS: frozenset[str] = frozenset(
    {
        "use_kernels",
        "chunk_size",
        "chunk_size_tri_attn",
        "use_cuequiv_mul",
        "use_cuequiv_attn",
        "use_triton_kernel",
        "use_deepspeed_evo_attention",
        "inplace_safe",
    }
)
_MINIFORMER_ALLOWED_KWARGS: frozenset[str] = frozenset(
    {"s", "z", "mask", "pair_mask"} | _BENIGN_BOLTZGEN_KWARGS
)

_BG_NOOP_PARAMS: dict[str, Any] = {
    "use_kernels": one_of(False, True, None),
    "chunk_size": any_value,
    "chunk_size_tri_attn": any_value,
    "use_cuequiv_mul": one_of(False, True, None),
    "use_cuequiv_attn": one_of(False, True, None),
    "use_triton_kernel": one_of(False, True, None),
    "inplace_safe": one_of(False, True, None),
}
_BG_DEFAULT_ONLY_PARAMS: dict[str, Any] = {
    "use_deepspeed_evo_attention": one_of(False, None),
    "use_lma": one_of(False, None),
}

_BG_PAIRFORMER_CONTRACT = CallContract(
    name="boltzgen.PairformerModule.forward",
    accepted_params={
        "s": ("s",),
        "z": ("z",),
        "seq_mask": ("mask", "seq_mask"),
        "pair_mask": ("pair_mask",),
    },
    noop_params=_BG_NOOP_PARAMS,
    default_only_params=_BG_DEFAULT_ONLY_PARAMS,
    max_positional=5,
)

_BG_PAIRFORMER_NOSEQ_CONTRACT = CallContract(
    name="boltzgen.PairformerNoSeqModule.forward",
    accepted_params={
        "z": ("z",),
        "pair_mask": ("pair_mask",),
    },
    noop_params=_BG_NOOP_PARAMS,
    default_only_params=_BG_DEFAULT_ONLY_PARAMS,
    max_positional=3,
)

_BG_MINI_TRIMUL_CONTRACT = CallContract(
    name="boltzgen.MiniTriangularUpdate.forward",
    accepted_params={
        "x": ("x", "z"),
        "mask": ("mask", "pair_mask"),
    },
    noop_params=_BG_NOOP_PARAMS,
    default_only_params=_BG_DEFAULT_ONLY_PARAMS,
    max_positional=2,
)

_BG_COND_TRANS_CONTRACT = CallContract(
    name="boltzgen.ConditionedTransitionBlock.forward",
    accepted_params={
        "a": ("a",),
        "s": ("s",),
    },
    noop_params=_BG_NOOP_PARAMS,
    default_only_params=_BG_DEFAULT_ONLY_PARAMS,
    max_positional=2,
)

_BG_MINIFORMER_CONTRACT = CallContract(
    name="boltzgen.MiniformerModule.forward",
    accepted_params={
        "s": ("s",),
        "z": ("z",),
        "mask": ("mask", "seq_mask"),
        "pair_mask": ("pair_mask",),
    },
    noop_params=_BG_NOOP_PARAMS,
    default_only_params=_BG_DEFAULT_ONLY_PARAMS,
    max_positional=4,
)

_BG_MINIFORMER_NOSEQ_CONTRACT = CallContract(
    name="boltzgen.MiniformerNoSeqModule.forward",
    accepted_params={
        "z": ("z",),
        "pair_mask": ("pair_mask",),
    },
    noop_params=_BG_NOOP_PARAMS,
    default_only_params=_BG_DEFAULT_ONLY_PARAMS,
    max_positional=2,
)


def _has_disallowed_boltzgen_kwargs(
    kwargs: dict[str, Any],
    allowed: frozenset[str] = _BENIGN_BOLTZGEN_KWARGS,
) -> list[str]:
    if not kwargs:
        return []
    return sorted(k for k in kwargs if k not in allowed)


def _get_empty_tensor(device: Any, dtype: Any) -> Any:
    """Return a cached zero-element non-inference tensor for ``(device, dtype)``."""
    import torch
    from ariax_formers.torch.weight_cache import is_in_graph_capture

    key = (device, dtype)
    cached = _EMPTY_TENSOR_CACHE.get(key)
    if cached is not None:
        return cached
    if is_in_graph_capture():
        with torch.inference_mode(False), torch.no_grad():
            return torch.empty((0,), dtype=dtype, device=device)
    with _EMPTY_TENSOR_LOCK:
        cached = _EMPTY_TENSOR_CACHE.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            t = torch.empty((0,), dtype=dtype, device=device)
        _EMPTY_TENSOR_CACHE[key] = t
        return t


def _mask_to_u8(mask: Any, empty_u8: Any) -> Any:
    import torch

    if not isinstance(mask, torch.Tensor):
        return empty_u8
    if mask.dtype == torch.uint8:
        return mask
    if mask.is_floating_point():
        return (mask > 0.5).to(dtype=torch.uint8)
    return (mask != 0).to(dtype=torch.uint8)

_REJECTED_MINIFORMER_NAMES = frozenset(
    {
        "MiniTriangularUpdate",
        "MiniformerModule",
        "MiniformerNoSeqModule",
        "MiniformerLayer",
        "MiniformerNoSeqLayer",
    }
)


def _is_double_gated_transition(mod: Any) -> bool:
    """Detect BoltzGen's lucidrains double-gated ``ConditionedTransitionBlock``.

    Matches ``b = self.swish_gate(a) * self.a_to_b(a)`` where ``swish_gate`` is
    a ``Sequential(Linear(d, 2*inner), SwiGLU())`` (or any module carrying both
    ``swish_gate`` and ``a_to_b``).
    """
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return False
    has_swish_gate = hasattr(mod, "swish_gate")
    has_a_to_b = isinstance(getattr(mod, "a_to_b", None), nn.Linear)
    if has_swish_gate and has_a_to_b:
        return True
    if type(mod).__name__ == "ConditionedTransitionBlock":
        sw = getattr(mod, "swish_gate", None)
        if isinstance(sw, nn.Sequential) and any("swiglu" in type(s).__name__.lower() for s in sw):
            return True
    return False


def _is_miniformer_or_mini_trimul(mod: Any) -> bool:
    """Detect ``MiniTriangularUpdate`` / ``MiniformerModule`` / ``MiniformerNoSeqModule``."""
    import torch.nn as nn

    cls_name = type(mod).__name__
    if cls_name in _REJECTED_MINIFORMER_NAMES:
        return True
    if hasattr(mod, "triangular") and isinstance(getattr(mod, "triangular"), nn.Module):
        return True
    p_in = getattr(mod, "p_in", None)
    norm_out = getattr(mod, "norm_out", None)
    if isinstance(p_in, nn.Linear) and isinstance(norm_out, nn.Module):
        # Standard BoltzGen TriMul uses p_in: dim -> 2*dim and norm_out: dim;
        # MiniTriangularUpdate uses p_in: dim -> dim and norm_out: dim // 2.
        if int(p_in.out_features) == int(p_in.in_features):
            return True
        if hasattr(norm_out, "normalized_shape") and tuple(norm_out.normalized_shape) == (int(p_in.in_features) // 2,):
            return True
    return False


def _get_trimul_out_lin(tm: Any) -> Any | None:
    return _get_linear(tm, ("p_out", "proj_out", "linear_z", "o"))


def _get_triattn_q(ta: Any) -> Any | None:
    mha = getattr(ta, "mha", None)
    if mha is not None:
        q = _get_linear(mha, ("linear_q", "proj_q", "q"))
        if q is not None:
            return q
    return _get_linear(ta, ("linear_q", "proj_q", "q"))


def _get_triattn_b(ta: Any) -> Any | None:
    return _get_linear(ta, ("linear", "linear_b", "proj_z", "b"))


def _get_apb_z_parts(apb: Any) -> tuple[Any | None, Any | None]:
    """Return ``(norm_z, linear_z)`` handling BoltzGen's ``nn.Sequential(LayerNorm, Linear, Rearrange)``."""
    import torch.nn as nn

    ln_z = _get_norm(apb, ("norm_z", "layer_norm_z", "ln_z"))
    lin_z = _get_linear(apb, ("proj_z", "linear_z", "z"))
    if lin_z is None:
        seq = getattr(apb, "proj_z", None)
        if isinstance(seq, nn.Sequential):
            for child in seq:
                if ln_z is None and isinstance(child, nn.Module) and hasattr(child, "weight") and not isinstance(child, nn.Linear):
                    ln_z = child
                elif lin_z is None and isinstance(child, nn.Linear):
                    lin_z = child
    return ln_z, lin_z


def _extract_bg_trimul(dst: dict[str, Any], prefix: str, tm: Any) -> None:
    _put_norm(dst, f"{prefix}.ln_in", _get_norm(tm, ("norm_in", "layer_norm_in", "ln_in")))
    _put_norm(dst, f"{prefix}.ln_out", _get_norm(tm, ("norm_out", "layer_norm_out", "ln_out")))
    pa = _get_linear(tm, ("proj_a_in", "linear_a_p", "a_proj", "pa"))
    pb = _get_linear(tm, ("proj_b_in", "linear_b_p", "b_proj", "pb"))
    ga = _get_linear(tm, ("proj_a_gate", "linear_a_g", "a_gate", "ga"))
    gb = _get_linear(tm, ("proj_b_gate", "linear_b_g", "b_gate", "gb"))
    if pa is None or pb is None:
        p_in = _get_linear(tm, ("p_in", "proj_p", "linear_ab_p"))
        if p_in is None:
            raise ValueError(f"Unsupported BoltzGen TriMul p_in layout on {type(tm).__name__}")
        wa, wb = p_in.weight.chunk(2, dim=0)
        dst[f"{prefix}.pa.w"], dst[f"{prefix}.pb.w"] = wa, wb
        if p_in.bias is not None:
            ba, bb = p_in.bias.chunk(2, dim=0)
            dst[f"{prefix}.pa.b"], dst[f"{prefix}.pb.b"] = ba, bb
    else:
        _put_linear(dst, f"{prefix}.pa", pa)
        _put_linear(dst, f"{prefix}.pb", pb)

    if ga is None or gb is None:
        g_in = _get_linear(tm, ("g_in", "proj_g", "linear_ab_g"))
        if g_in is None:
            raise ValueError(f"Unsupported BoltzGen TriMul g_in layout on {type(tm).__name__}")
        wa, wb = g_in.weight.chunk(2, dim=0)
        dst[f"{prefix}.ga.w"], dst[f"{prefix}.gb.w"] = wa, wb
        if g_in.bias is not None:
            ba, bb = g_in.bias.chunk(2, dim=0)
            dst[f"{prefix}.ga.b"], dst[f"{prefix}.gb.b"] = ba, bb
    else:
        _put_linear(dst, f"{prefix}.ga", ga)
        _put_linear(dst, f"{prefix}.gb", gb)

    _put_linear(dst, f"{prefix}.o", _get_trimul_out_lin(tm))
    _put_linear(dst, f"{prefix}.go", _get_linear(tm, ("g_out", "proj_out_gate", "linear_g", "go")))


def _extract_bg_triattn(dst: dict[str, Any], prefix: str, ta: Any) -> None:
    _put_norm(dst, f"{prefix}.ln", _get_norm(ta, ("layer_norm", "norm", "ln")))
    src = getattr(ta, "mha", None) if getattr(ta, "mha", None) is not None else ta
    _put_linear(dst, f"{prefix}.q", _get_linear(src, ("linear_q", "proj_q", "q")))
    _put_linear(dst, f"{prefix}.k", _get_linear(src, ("linear_k", "proj_k", "k")))
    _put_linear(dst, f"{prefix}.v", _get_linear(src, ("linear_v", "proj_v", "v")))
    _put_linear(dst, f"{prefix}.g", _get_linear(src, ("linear_g", "proj_g", "g")))
    _put_linear(dst, f"{prefix}.b", _get_triattn_b(ta))
    _put_linear(dst, f"{prefix}.o", _get_linear(src, ("linear_o", "proj_o", "o")))


def _extract_bg_apb(dst: dict[str, Any], prefix: str, apb: Any, blk: Any) -> None:
    ln_s = _get_norm(apb, ("norm_s", "layer_norm_s", "ln_s", "norm"))
    if ln_s is None:
        ln_s = _get_norm(blk, ("pre_norm_s", "norm_s", "ln_s"))
    ln_z, lin_z = _get_apb_z_parts(apb)
    _put_norm(dst, f"{prefix}.ln_s", ln_s)
    _put_norm(dst, f"{prefix}.ln_z", ln_z)
    _put_linear(dst, f"{prefix}.q", _get_linear(apb, ("proj_q", "linear_q", "q")))
    _put_linear(dst, f"{prefix}.k", _get_linear(apb, ("proj_k", "linear_k", "k")))
    _put_linear(dst, f"{prefix}.v", _get_linear(apb, ("proj_v", "linear_v", "v")))
    _put_linear(dst, f"{prefix}.g", _get_linear(apb, ("proj_g", "linear_g", "g")))
    _put_linear(dst, f"{prefix}.z", lin_z)
    _put_linear(dst, f"{prefix}.o", _get_linear(apb, ("proj_o", "linear_o", "o")))


def _extract_bg_transition(dst: dict[str, Any], prefix: str, tr: Any) -> None:
    _put_norm(dst, f"{prefix}.ln", _get_norm(tr, ("norm", "layer_norm", "ln")))
    wa = _get_linear(tr, ("fc1", "w_a", "linear_a", "proj_a", "a"))
    wb = _get_linear(tr, ("fc2", "w_b", "linear_b", "proj_b", "b"))
    wo = _get_linear(tr, ("fc3", "w_out", "linear_o", "proj_out", "o"))
    if wa is not None and wb is not None and wo is not None:
        _put_linear(dst, f"{prefix}.a", wa)
        _put_linear(dst, f"{prefix}.b", wb)
        _put_linear(dst, f"{prefix}.o", wo)
        return
    fused = _get_linear(tr, ("proj_ab", "fc_in", "w_in"))
    if fused is not None and wo is not None:
        w1, w2 = fused.weight.chunk(2, dim=0)
        dst[f"{prefix}.a.w"], dst[f"{prefix}.b.w"] = w1, w2
        if fused.bias is not None:
            b1, b2 = fused.bias.chunk(2, dim=0)
            dst[f"{prefix}.a.b"], dst[f"{prefix}.b.b"] = b1, b2
        _put_linear(dst, f"{prefix}.o", wo)
        return
    raise ValueError(f"Unsupported BoltzGen transition layout: {type(tr).__name__}")


def _any_nonzero_bias(tensors: list[Any]) -> bool:
    for lin in tensors:
        if lin is not None and getattr(lin, "bias", None) is not None:
            b = lin.bias.detach()
            if getattr(b, "is_meta", False) or bool((b != 0).any().item()):
                return True
    return False


def _detect_bg_bias_flags(layers: Any, *, has_apb: bool) -> int:
    from ariax_formers.torch.ops import OpFlag

    flags = 0
    for blk in layers:
        for attrs in (_TM_OUT_ATTRS, _TM_IN_ATTRS):
            tm = _get_sub(blk, attrs)
            if tm is not None:
                lins = [
                    _get_linear(tm, (n,))
                    for n in (
                        "p_in", "g_in", "p_out", "g_out",
                        "proj_a_in", "proj_a_gate", "proj_b_in", "proj_b_gate",
                        "proj_out", "proj_out_gate", "pa", "pb", "ga", "gb", "o", "go",
                    )
                ]
                if _any_nonzero_bias(lins):
                    flags |= int(OpFlag.TRIMUL_HAS_BIAS)
        for attrs in (_TA_START_ATTRS, _TA_END_ATTRS):
            ta = _get_sub(blk, attrs)
            if ta is not None:
                src = getattr(ta, "mha", None) or ta
                if _any_nonzero_bias([_get_linear(src, ("linear_g", "proj_g", "g")), _get_linear(src, ("linear_o", "proj_o", "o"))]):
                    flags |= int(OpFlag.TRIATTN_HAS_BIAS)
        if has_apb:
            apb = _get_sub(blk, _APB_ATTRS)
            if apb is not None:
                if _any_nonzero_bias([_get_linear(apb, ("proj_g", "linear_g", "g")), _get_linear(apb, ("proj_o", "linear_o", "o"))]):
                    flags |= int(OpFlag.SINGLE_GO_BIAS)
    return flags


def check_boltzgen_compatibility(mod: Any) -> tuple[bool, str]:
    """Return ``(compatible, reason)`` checking all verified BoltzGen quirks across ALL blocks."""
    import torch.nn as nn

    if _is_miniformer_or_mini_trimul(mod):
        return False, "miniformer_or_mini_trimul_unsupported"

    # Reject DiffusionTransformer / modules carrying double-gated ConditionedTransitionBlock.
    if _is_double_gated_transition(mod):
        return False, "boltzgen_double_gated_transition_unsupported"

    layers = _get_layers(mod)
    if layers is None:
        return False, "missing_layers"

    for blk in layers:
        if _is_miniformer_or_mini_trimul(blk):
            return False, "miniformer_or_mini_trimul_unsupported"
        tr = _get_sub(blk, ("transition",))
        if tr is not None and _is_double_gated_transition(tr):
            return False, "boltzgen_double_gated_transition_unsupported"
        # Check s_post_norm / z_post_norm / post_layer_norm on every layer!
        if getattr(blk, "post_layer_norm", False):
            return False, "s_post_norm_not_identity"
        s_post_norm = getattr(blk, "s_post_norm", None)
        if s_post_norm is not None and not isinstance(s_post_norm, nn.Identity):
            return False, "s_post_norm_not_identity"
        z_post_norm = getattr(blk, "z_post_norm", None)
        if z_post_norm is not None and not isinstance(z_post_norm, nn.Identity):
            return False, "z_post_norm_not_identity"

    if getattr(mod, "post_layer_norm", False):
        return False, "s_post_norm_not_identity"

    blk0 = layers[0]
    tm_out0 = _get_sub(blk0, _TM_OUT_ATTRS)
    tm_in0 = _get_sub(blk0, _TM_IN_ATTRS)
    ta_start0 = _get_sub(blk0, _TA_START_ATTRS)
    ta_end0 = _get_sub(blk0, _TA_END_ATTRS)
    tz0 = _get_sub(blk0, _TZ_ATTRS)
    if not (tm_out0 and tm_in0 and ta_start0 and ta_end0 and tz0):
        return False, "missing_pairformer_submodules"
    apb0 = _get_sub(blk0, _APB_ATTRS)
    ts0 = _get_sub(blk0, _TS_ATTRS)
    has_single0 = apb0 is not None or ts0 is not None

    flags_ok, flags_reason = _check_block_unsupported_flags(mod, layers, is_pairformer=has_single0)
    if not flags_ok:
        return False, ("apb_qk_norm_unsupported" if flags_reason == "qk_norm_unsupported" else flags_reason)

    o_lin0 = _get_trimul_out_lin(tm_out0)
    ta_b0 = _get_triattn_b(ta_start0)
    ta_q0 = _get_triattn_q(ta_start0)
    if o_lin0 is None or ta_b0 is None or ta_q0 is None:
        return False, "missing_pairformer_submodules"
    c_z0 = int(o_lin0.out_features)
    c_z_mid0 = int(o_lin0.in_features)
    h_tri0 = int(ta_b0.out_features)
    hd_tri0 = int(ta_q0.out_features)
    norm_in0 = _get_norm(tm_out0, ("norm_in", "layer_norm_in", "ln_in"))
    has_off0 = True if norm_in0 is None else getattr(norm_in0, "bias", None) is not None
    eps0 = _infer_norm_eps(norm_in0 if norm_in0 is not None else tm_out0, 1e-5)

    for blk in layers:
        tm_out = _get_sub(blk, _TM_OUT_ATTRS)
        tm_in = _get_sub(blk, _TM_IN_ATTRS)
        ta_start = _get_sub(blk, _TA_START_ATTRS)
        ta_end = _get_sub(blk, _TA_END_ATTRS)
        tz = _get_sub(blk, _TZ_ATTRS)
        if not (tm_out and tm_in and ta_start and ta_end and tz):
            return False, "missing_pairformer_submodules"
        if _is_miniformer_or_mini_trimul(tm_out) or _is_miniformer_or_mini_trimul(tm_in):
            return False, "miniformer_or_mini_trimul_unsupported"
        if not _is_swiglu_transition(tz):
            return False, "pair_transition_not_swiglu"
        bo = _get_trimul_out_lin(tm_out)
        bb = _get_triattn_b(ta_start)
        bq = _get_triattn_q(ta_start)
        if bo is None or bb is None or bq is None:
            return False, "missing_pairformer_submodules"
        bn = _get_norm(tm_out, ("norm_in", "layer_norm_in", "ln_in"))
        b_off = True if bn is None else getattr(bn, "bias", None) is not None
        b_eps = _infer_norm_eps(bn if bn is not None else tm_out, 1e-5)
        if (
            int(bo.out_features) != c_z0
            or int(bo.in_features) != c_z_mid0
            or int(bb.out_features) != h_tri0
            or int(bq.out_features) != hd_tri0
            or b_off != has_off0
            or b_eps != eps0
        ):
            return False, "heterogeneous_block_dims"
        apb = _get_sub(blk, _APB_ATTRS)
        ts = _get_sub(blk, _TS_ATTRS)
        if (apb is not None or ts is not None) != has_single0:
            return False, "heterogeneous_single_track"
        if has_single0:
            if apb is None or ts is None:
                return False, "incomplete_single_track"
            if _is_double_gated_transition(ts):
                return False, "boltzgen_double_gated_transition_unsupported"
            if not _is_swiglu_transition(ts):
                return False, "single_transition_not_swiglu"
            if getattr(apb, "use_qk_norm", False):
                return False, "apb_qk_norm_unsupported"
    return True, "ok"


@dataclass(frozen=True)
class BoltzGenModuleSpec:
    """Detected structural spec for a BoltzGen Pairformer module."""

    kind: str  # "pairformer" | "pairformer_noseq"
    n_blocks: int
    c_z: int
    c_z_mid: int
    c_s: int
    h_tri: int
    d_tri: int
    h_s: int
    d_s: int
    pair_trans_hidden: int
    single_trans_hidden: int
    trans_factor: int
    op_flags: int
    norm_has_offset: bool
    eps_norm: float
    attn_mask_bias: float


def detect_boltzgen_diffusion_module(mod: Any) -> tuple[bool, str]:
    """Check whether a BoltzGen ``DiffusionTransformer`` is safe to patch.

    Supports verified real BoltzGen ``DiffusionTransformer`` stacks (including
    double-gated ``ConditionedTransitionBlock``, optional ``qk_norm``, and
    optional ``post_layer_norm``) while continuing to reject incomplete or
    malformed double-gated modules safely.
    """
    spec = detect_diffusion_transformer_module(mod, attn_mask_bias=-1e6)
    if spec is not None:
        return True, "ok_double_gated" if spec.is_double_gated else "ok"
    if _is_double_gated_transition(mod):
        return False, "boltzgen_double_gated_transition_unsupported"
    layers = _get_layers(mod)
    if layers is None:
        return False, "missing_layers"
    for blk in layers:
        for attr in ("transition", "conditioned_transition", "ff"):
            sub = getattr(blk, attr, None)
            if sub is not None and _is_double_gated_transition(sub):
                return False, "boltzgen_double_gated_transition_unsupported"
    return False, "diffusion_transformer_layout_unsupported"


def detect_boltzgen_module(mod: Any) -> BoltzGenModuleSpec | None:
    """Detect compatible BoltzGen ``PairformerModule`` or ``PairformerNoSeqModule``."""
    from ariax_formers.torch.ops import OpFlag

    ok, _ = check_boltzgen_compatibility(mod)
    if not ok:
        return None
    layers = _get_layers(mod)
    assert layers is not None
    blk = layers[0]
    tm_out = _get_sub(blk, _TM_OUT_ATTRS)
    ta_start = _get_sub(blk, _TA_START_ATTRS)
    tz = _get_sub(blk, _TZ_ATTRS)
    assert tm_out is not None and ta_start is not None and tz is not None

    o_lin = _get_trimul_out_lin(tm_out)
    ta_b = _get_triattn_b(ta_start)
    ta_q = _get_triattn_q(ta_start)
    tz_a = _get_linear(tz, ("fc1", "w_a", "linear_a", "proj_a", "a"))
    tz_f = _get_linear(tz, ("proj_ab", "fc_in", "w_in"))
    if o_lin is None or ta_b is None or ta_q is None:
        return None

    c_z = int(o_lin.out_features)
    c_z_mid = int(o_lin.in_features)
    h_tri = int(ta_b.out_features)
    d_tri = int(ta_q.out_features) // max(1, h_tri)
    pt_hidden = int(tz_a.out_features) if tz_a is not None else (int(tz_f.out_features) // 2 if tz_f else 0)
    if h_tri <= 0 or d_tri <= 0 or int(ta_q.out_features) != h_tri * d_tri or pt_hidden <= 0:
        return None
    tf = _infer_trans_factor(pt_hidden, c_z)
    if tf is None:
        return None

    norm_in = _get_norm(tm_out, ("norm_in", "layer_norm_in", "ln_in"))
    has_off = True if norm_in is None else getattr(norm_in, "bias", None) is not None
    eps = _infer_norm_eps(norm_in if norm_in is not None else tm_out, 1e-5)

    apb = _get_sub(blk, _APB_ATTRS)
    ts = _get_sub(blk, _TS_ATTRS)
    if apb is not None or ts is not None:
        if apb is None or ts is None or not _is_swiglu_transition(ts):
            return None
        if _is_double_gated_transition(ts):
            return None
        apb_q = _get_linear(apb, ("proj_q", "linear_q", "q"))
        _, apb_z_lin = _get_apb_z_parts(apb)
        ts_a = _get_linear(ts, ("fc1", "w_a", "linear_a", "proj_a", "a"))
        ts_f = _get_linear(ts, ("proj_ab", "fc_in", "w_in"))
        if apb_q is None or apb_z_lin is None:
            return None
        c_s = int(apb_q.in_features)
        h_s = int(apb_z_lin.out_features)
        d_s = int(apb_q.out_features) // max(1, h_s)
        st_hidden = int(ts_a.out_features) if ts_a is not None else (int(ts_f.out_features) // 2 if ts_f else 0)
        if h_s <= 0 or d_s <= 0 or int(apb_q.out_features) != h_s * d_s:
            return None
        if _validate_trans_factor(c_s, st_hidden, tf) is None:
            return None
        q_has_bias = apb_q.bias is not None
        for b_i in layers[1:]:
            b_apb = _get_sub(b_i, _APB_ATTRS)
            b_ts = _get_sub(b_i, _TS_ATTRS)
            if b_apb is None or b_ts is None:
                return None
            bq = _get_linear(b_apb, ("proj_q", "linear_q", "q"))
            _, bz = _get_apb_z_parts(b_apb)
            bts_a = _get_linear(b_ts, ("fc1", "w_a", "linear_a", "proj_a", "a"))
            bts_f = _get_linear(b_ts, ("proj_ab", "fc_in", "w_in"))
            bst_h = int(bts_a.out_features) if bts_a is not None else (int(bts_f.out_features) // 2 if bts_f else 0)
            if (
                bq is None
                or bz is None
                or int(bq.in_features) != c_s
                or int(bz.out_features) != h_s
                or int(bq.out_features) != h_s * d_s
                or (bq.bias is not None) != q_has_bias
                or bst_h != st_hidden
            ):
                return None
        flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
        if q_has_bias:
            flags |= int(OpFlag.SINGLE_Q_BIAS)
        flags |= _detect_bg_bias_flags(layers, has_apb=True)
        return BoltzGenModuleSpec(
            kind="pairformer",
            n_blocks=len(layers),
            c_z=c_z,
            c_z_mid=c_z_mid,
            c_s=c_s,
            h_tri=h_tri,
            d_tri=d_tri,
            h_s=h_s,
            d_s=d_s,
            pair_trans_hidden=pt_hidden,
            single_trans_hidden=st_hidden,
            trans_factor=tf,
            op_flags=flags,
            norm_has_offset=has_off,
            eps_norm=eps,
            attn_mask_bias=-1e6,
        )

    flags = int(OpFlag.TRANS_SWIGLU) | _detect_bg_bias_flags(layers, has_apb=False)
    return BoltzGenModuleSpec(
        kind="pairformer_noseq",
        n_blocks=len(layers),
        c_z=c_z,
        c_z_mid=c_z_mid,
        c_s=0,
        h_tri=h_tri,
        d_tri=d_tri,
        h_s=0,
        d_s=0,
        pair_trans_hidden=pt_hidden,
        single_trans_hidden=0,
        trans_factor=tf,
        op_flags=flags,
        norm_has_offset=has_off,
        eps_norm=eps,
        attn_mask_bias=-1e9,
    )


def _extract_boltzgen_tensors(mod: Any, spec: BoltzGenModuleSpec) -> dict[str, Any]:
    layers = _get_layers(mod)
    assert layers is not None
    tensors: dict[str, Any] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        _extract_bg_trimul(tensors, f"{p}.tm_out", _get_sub(blk, _TM_OUT_ATTRS))
        _extract_bg_trimul(tensors, f"{p}.tm_in", _get_sub(blk, _TM_IN_ATTRS))
        _extract_bg_triattn(tensors, f"{p}.ta_start", _get_sub(blk, _TA_START_ATTRS))
        _extract_bg_triattn(tensors, f"{p}.ta_end", _get_sub(blk, _TA_END_ATTRS))
        _extract_bg_transition(tensors, f"{p}.tz", _get_sub(blk, _TZ_ATTRS))
        if spec.kind == "pairformer":
            _extract_bg_apb(tensors, f"{p}.apb", _get_sub(blk, _APB_ATTRS), blk)
            _extract_bg_transition(tensors, f"{p}.ts", _get_sub(blk, _TS_ATTRS))
    return tensors


def patch_module(
    mod: Any,
    *,
    strict: bool = False,
    cache: Any | None = None,
) -> PatchResult:
    """Attach a deepcopy-safe, reversible zero-patch wrapper onto a compatible BoltzGen module."""
    import torch
    from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    if is_instance_method_patched(mod, "forward", owner_plugin="boltzgen"):
        return PatchResult(
            "boltzgen",
            active=True,
            reason="already_patched",
            patched_symbols=(f"{type(mod).__name__}.forward",),
        )

    ok, reason = check_boltzgen_compatibility(mod)
    if not ok:
        if strict:
            raise ValueError(f"BoltzGen module {type(mod).__name__} rejected: {reason}")
        return PatchResult("boltzgen", active=False, reason=reason)

    spec = detect_boltzgen_module(mod)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match BoltzGen Pairformer signature")
        return PatchResult("boltzgen", active=False, reason="structural_signature_mismatch")

    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)

            def _decline(op_name: str, dec_reason: str) -> Any:
                record_decline("boltzgen", op_name, dec_reason)
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if spec.kind == "pairformer":
                op_name = "pairformer_fwd"
                if is_verify_declined("boltzgen", op_name, self_mod):
                    return _decline(op_name, "verify_mismatch_cached")
                bound, bind_reason = bind_strict_reason(
                    bind_fn, bind_inst, args, kwargs, contract=_BG_PAIRFORMER_CONTRACT
                )
                if bound is None:
                    return _decline(op_name, f"contract:{bind_reason}")
                s = bound.values.get("s")
                z = bound.values.get("z")
                seq_mask = bound.values.get("seq_mask")
                pair_mask = bound.values.get("pair_mask")
                if not all(isinstance(x, torch.Tensor) for x in (s, z, pair_mask)):
                    return _decline(op_name, "non_tensor_inputs")
                sm_was_none = seq_mask is None
                if seq_mask is None:
                    seq_mask = _tag_all_valid_mask(torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device))
                elif not isinstance(seq_mask, torch.Tensor):
                    return _decline(op_name, "non_tensor_seq_mask")
                if not _supported_batch_and_masks(z, s=s, seq_mask=seq_mask, pair_mask=pair_mask):
                    return _decline(op_name, "unsupported_batch_or_mask_shape")
                if _autograd_active(torch) and (seq_mask.requires_grad or pair_mask.requires_grad):
                    return _decline(op_name, "mask_requires_grad")
                can_acc, acc_reason = _can_accelerate_module(self_mod, s, z, seq_mask, pair_mask)
                if not can_acc:
                    return _decline(op_name, acc_reason)
                # Real BoltzGen runs s in FP32 and z in BF16; cast s FP32->BF16 and restore output dtypes.
                dtype_ok, (s_in, z_in), (orig_s_dt, orig_z_dt), dt_reason = _prepare_cuda_bf16_inputs(
                    (s, z),
                    allow_cast_fp32=False,
                    allow_mixed_s_fp32_z_bf16=True,
                )
                if not dtype_ok:
                    return _decline(op_name, dt_reason)
                eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                if eff_arch is None:
                    return _decline(op_name, "unsupported_cuda_arch")
                mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                    pair_mask=pair_mask,
                    seq_mask=seq_mask,
                    pair_mask_was_none=False,
                    seq_mask_was_none=sm_was_none,
                    has_seq_mask=True,
                    allow_uncached_inference_scan=True,
                )
                if not _is_pair_mask_supported_for_native(mask_class):
                    return _decline(op_name, f"mask:{mask_class}")
                call_flags = spec.op_flags | mask_flags
                if mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                    call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
                prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
                params = list(self_mod.parameters())
                blocked, cap_reason = _is_capturing_uncached(
                    self_mod,
                    params,
                    device=z_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(ModelKind.BOLTZGEN),
                    op_flags=spec.op_flags,
                    cache=active_cache,
                )
                if blocked:
                    return _decline(op_name, cap_reason)
                try:
                    entry = active_cache.get_or_build(
                        self_mod,
                        params,
                        device=z_in.device,
                        arch_id=eff_arch,
                        precision_policy=prec_pol,
                        model_kind=int(ModelKind.BOLTZGEN),
                        op_flags=spec.op_flags,
                        builder=lambda: pack_pairformer_slab(
                            _extract_boltzgen_tensors(self_mod, spec),
                            device=z_in.device,
                            model_kind=int(ModelKind.BOLTZGEN),
                            op_flags=spec.op_flags,
                            n_blocks=spec.n_blocks,
                            c_z=spec.c_z,
                            c_z_mid=spec.c_z_mid,
                            c_s=spec.c_s,
                            c_m=0,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            h_s=spec.h_s,
                            d_s=spec.d_s,
                            h_m=0,
                            d_m=0,
                            trans_factor=spec.trans_factor,
                            eps_norm=spec.eps_norm,
                            norm_has_offset=spec.norm_has_offset,
                            arch_id=eff_arch,
                            attn_mask_bias=spec.attn_mask_bias,
                        ),
                    )
                    ws = _get_non_inference_workspace(z_in.device)
                    s_out, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                        s_in, z_in, seq_mask, pair_mask, entry.slab, ws,
                        int(ModelKind.BOLTZGEN), call_flags, spec.n_blocks, spec.c_z_mid,
                        spec.h_tri, spec.d_tri, spec.h_s, spec.d_s,
                        spec.pair_trans_hidden, spec.single_trans_hidden,
                        spec.eps_norm, spec.attn_mask_bias, spec.norm_has_offset, False,
                    )
                    s_out = _restore_tensor_dtype(s_out, orig_s_dt)
                    z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                except Exception as exc:
                    logger.debug("boltzgen %s native dispatch failed, falling back: %s", op_name, exc)
                    return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
                out = maybe_verify_output(
                    "boltzgen",
                    op_name,
                    self_mod,
                    lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                    (s_out, z_out),
                )
                if not is_verify_declined("boltzgen", op_name, self_mod):
                    record_dispatch("boltzgen", op_name, "cuda" if z_in.is_cuda else "cpu")
                return out

            op_name = "pair_only_fwd"
            if is_verify_declined("boltzgen", op_name, self_mod):
                return _decline(op_name, "verify_mismatch_cached")
            bound, bind_reason = bind_strict_reason(
                bind_fn, bind_inst, args, kwargs, contract=_BG_PAIRFORMER_NOSEQ_CONTRACT
            )
            if bound is None:
                return _decline(op_name, f"contract:{bind_reason}")
            z = bound.values.get("z")
            pair_mask = bound.values.get("pair_mask")
            if not (isinstance(z, torch.Tensor) and isinstance(pair_mask, torch.Tensor)):
                return _decline(op_name, "non_tensor_inputs")
            if not _supported_batch_and_masks(z, pair_mask=pair_mask):
                return _decline(op_name, "unsupported_batch_or_mask_shape")
            if _autograd_active(torch) and pair_mask.requires_grad:
                return _decline(op_name, "mask_requires_grad")
            can_acc, acc_reason = _can_accelerate_module(self_mod, z, pair_mask)
            if not can_acc:
                return _decline(op_name, acc_reason)
            dtype_ok, (z_in,), (orig_z_dt,), dt_reason = _prepare_cuda_bf16_inputs(
                (z,), allow_cast_fp32=False
            )
            if not dtype_ok:
                return _decline(op_name, dt_reason)
            eff_arch = _resolve_cuda_arch_for_device(z_in.device)
            if eff_arch is None:
                return _decline(op_name, "unsupported_cuda_arch")
            mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                pair_mask=pair_mask,
                pair_mask_was_none=False,
                has_seq_mask=False,
                allow_separable_padded=False,
                allow_uncached_inference_scan=True,
            )
            if not _is_pair_mask_supported_for_native(mask_class):
                return _decline(op_name, f"mask:{mask_class}")
            call_flags = spec.op_flags | mask_flags
            if mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
            prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
            params = list(self_mod.parameters())
            blocked, cap_reason = _is_capturing_uncached(
                self_mod,
                params,
                device=z_in.device,
                arch_id=eff_arch,
                precision_policy=prec_pol,
                model_kind=int(ModelKind.BOLTZGEN),
                op_flags=spec.op_flags,
                cache=active_cache,
            )
            if blocked:
                return _decline(op_name, cap_reason)
            try:
                entry = active_cache.get_or_build(
                    self_mod,
                    params,
                    device=z_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(ModelKind.BOLTZGEN),
                    op_flags=spec.op_flags,
                    builder=lambda: pack_pairformer_slab(
                        _extract_boltzgen_tensors(self_mod, spec),
                        device=z_in.device,
                        model_kind=int(ModelKind.BOLTZGEN),
                        op_flags=spec.op_flags,
                        n_blocks=spec.n_blocks,
                        c_z=spec.c_z,
                        c_z_mid=spec.c_z_mid,
                        c_s=0,
                        c_m=0,
                        h_tri=spec.h_tri,
                        d_tri=spec.d_tri,
                        h_s=0,
                        d_s=0,
                        h_m=0,
                        d_m=0,
                        trans_factor=spec.trans_factor,
                        eps_norm=spec.eps_norm,
                        norm_has_offset=spec.norm_has_offset,
                        arch_id=eff_arch,
                        attn_mask_bias=spec.attn_mask_bias,
                    ),
                )
                ws = _get_non_inference_workspace(z_in.device)
                z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
                    z_in, pair_mask, entry.slab, ws,
                    int(ModelKind.BOLTZGEN), call_flags, spec.n_blocks, spec.c_z_mid,
                    spec.h_tri, spec.d_tri, spec.pair_trans_hidden,
                    spec.eps_norm, spec.norm_has_offset, False,
                )
                z_out = _restore_tensor_dtype(z_out, orig_z_dt)
            except Exception as exc:
                logger.debug("boltzgen %s native dispatch failed, falling back: %s", op_name, exc)
                return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
            out = maybe_verify_output(
                "boltzgen",
                op_name,
                self_mod,
                lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                z_out,
            )
            if not is_verify_declined("boltzgen", op_name, self_mod):
                record_dispatch("boltzgen", op_name, "cuda" if z_in.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not is_instance_method_patched(mod, "forward", owner_plugin="boltzgen"):
        unpatch_instance_method(mod, "forward", "boltzgen")
    installed = patch_instance_method(
        mod, "forward", _wrapper_factory, owner_plugin="boltzgen", strict=strict
    )
    if not installed:
        return PatchResult("boltzgen", active=False, reason="patch_ownership_conflict")
    if captured_orig:
        _attach_weak_wrapped(mod, "forward", captured_orig[0], orig_kind)
    _ORIGINAL_INST_FORWARDS[mod] = orig_token
    return PatchResult(
        "boltzgen",
        active=True,
        reason=f"patched_{spec.kind}",
        patched_symbols=(f"{type(mod).__name__}.forward",),
    )


def unpatch_module(mod: Any) -> PatchResult:
    """Restore original ``forward`` on a patched BoltzGen module instance."""
    removed_pm = unpatch_instance_method(mod, "forward", "boltzgen")
    saved = _ORIGINAL_INST_FORWARDS.pop(mod, None)
    if not removed_pm and saved is None:
        return PatchResult("boltzgen", active=False, reason="not_patched")
    if not removed_pm and saved is not None:
        _restore_orig_forward(mod, saved)
    try:
        from ariax_formers.torch.weight_cache import (
            GLOBAL_BOLTZGEN_TENSOR_CACHE,
            GLOBAL_TORCH_SLAB_CACHE,
        )

        GLOBAL_TORCH_SLAB_CACHE.invalidate(mod)
        GLOBAL_BOLTZGEN_TENSOR_CACHE.evict_module(mod, remove_hook=True)
    except ImportError:
        pass
    return PatchResult("boltzgen", active=False, reason="unpatched")


class BoltzGenPlugin(UpstreamPlugin):
    """Reversible zero-patch plugin for BoltzGen Pairformer modules."""

    name = "boltzgen"
    trigger_modules = (
        "boltzgen.model.layers.pairformer",
        "boltzgen.model.layers.miniformer",
        "boltzgen.model.layers.triangular",
        "boltzgen.model.layers.transition",
        "boltzgen.model.modules.transformers",
        "boltzgen.model.modules.encoders",
        "boltzgen.model.loss.diffusion",
    )

    def __init__(self) -> None:
        super().__init__()

    def patch(self, *, strict: bool = False) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig
        already_active = self._active

        patched: list[str] = []
        seen_classes: set[int] = set()
        found_any = False

        with PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in (
                ("boltzgen.model.layers.pairformer", "PairformerModule"),
                ("boltzgen.model.layers.pairformer", "PairformerNoSeqModule"),
            ):
                try:
                    mod = importlib.import_module(mod_name)
                except (ImportError, ModuleNotFoundError):
                    continue
                cls = getattr(mod, cls_name, None)
                if not isinstance(cls, type) or not hasattr(cls, "forward"):
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_wrapper(orig_fn: Any) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        if detect_boltzgen_module(inst) is not None and not is_instance_method_patched(inst, "forward"):
                            res = patch_module(inst)
                            if res.active:
                                with _STATE_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
                        return orig_fn(inst, *args, **kwargs)

                    return _cls_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

            # Auto-hook certified BoltzGen specialized ops (Miniformer, MiniTriMul, CondTrans).
            for mod_name, cls_name, detect_fn, patch_fn in (
                ("boltzgen.model.layers.miniformer", "MiniformerModule", detect_boltzgen_miniformer_module, patch_boltzgen_miniformer),
                ("boltzgen.model.layers.miniformer", "MiniformerNoSeqModule", detect_boltzgen_miniformer_module, patch_boltzgen_miniformer),
                ("boltzgen.model.layers.miniformer", "MiniTriangularUpdate", detect_boltzgen_mini_trimul_module, patch_boltzgen_mini_trimul),
                ("boltzgen.model.layers.triangular", "MiniTriangularUpdate", detect_boltzgen_mini_trimul_module, patch_boltzgen_mini_trimul),
                ("boltzgen.model.layers.transition", "ConditionedTransitionBlock", detect_boltzgen_cond_trans_module, patch_boltzgen_cond_trans),
                ("boltzgen.model.modules.transformers", "ConditionedTransitionBlock", detect_boltzgen_cond_trans_module, patch_boltzgen_cond_trans),
            ):
                try:
                    mod = importlib.import_module(mod_name)
                except (ImportError, ModuleNotFoundError):
                    continue
                cls = getattr(mod, cls_name, None)
                if not isinstance(cls, type) or not hasattr(cls, "forward"):
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_bg_op_wrapper(orig_fn: Any, _det: Any = detect_fn, _pat: Any = patch_fn) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_bg_op_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        if not is_instance_method_patched(inst, "forward") and _det(inst):
                            res = _pat(inst)
                            if res.active:
                                with _STATE_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
                        return orig_fn(inst, *args, **kwargs)

                    return _cls_bg_op_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_bg_op_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

            # Auto-hook BoltzGen DiffusionTransformer (double-gate + optional QK-norm / post-LN).
            try:
                tr_mod = importlib.import_module("boltzgen.model.modules.transformers")
                dt_cls = getattr(tr_mod, "DiffusionTransformer", None)
                if isinstance(dt_cls, type) and hasattr(dt_cls, "forward"):
                    found_any = True
                    cur_owner = PATCH_MANAGER.get_owner(dt_cls, "forward")
                    if cur_owner is None:
                        def _make_dt_wrapper(orig_dt: Any) -> Any:
                            @functools.wraps(orig_dt)
                            def _dt_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                                if (
                                    detect_diffusion_transformer_module(inst, attn_mask_bias=-1e6) is not None
                                    and not is_instance_method_patched(inst, "forward")
                                ):
                                    res = patch_diffusion_transformer_module(
                                        inst,
                                        plugin_name=self.name,
                                        orig_registry=_ORIGINAL_INST_FORWARDS,
                                        attn_mask_bias=-1e6,
                                    )
                                    if res.active:
                                        with _STATE_LOCK:
                                            _AUTO_PATCHED_INSTANCES.add(inst)
                                        return inst.forward(*args, **kwargs)
                                return orig_dt(inst, *args, **kwargs)

                            return _dt_forward

                        PATCH_MANAGER.patch_attr_with(
                            dt_cls,
                            "forward",
                            _make_dt_wrapper,
                            owner_plugin=self.name,
                            allow_same_owner=True,
                        )
                        sym = "boltzgen.model.modules.transformers.DiffusionTransformer.forward"
                        if sym not in self._patched_symbols:
                            self._patched_symbols.append(sym)
                        patched.append(sym)
            except (ImportError, ModuleNotFoundError):
                pass

            # Auto-hook BoltzGen 32x128 AtomTransformer stacks.
            for mod_name, cls_name in (
                ("boltzgen.model.modules.encoders", "AtomTransformer"),
                ("boltzgen.model.modules.transformers", "AtomTransformer"),
            ):
                try:
                    mod = importlib.import_module(mod_name)
                except (ImportError, ModuleNotFoundError):
                    continue
                cls = getattr(mod, cls_name, None)
                if not isinstance(cls, type) or not hasattr(cls, "forward"):
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_bg_atom_wrapper(orig_fn: Any) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_bg_atom_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        if (
                            detect_atom_transformer_module(inst, default_kv_mode="none", attn_mask_bias=-1e6) is not None
                            and not is_instance_method_patched(inst, "forward")
                        ):
                            res = patch_atom_transformer_module(
                                inst,
                                plugin_name=self.name,
                                orig_registry=_ORIGINAL_INST_FORWARDS,
                                default_kv_mode="none",
                                attn_mask_bias=-1e6,
                            )
                            if res.active:
                                with _STATE_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
                        return orig_fn(inst, *args, **kwargs)

                    return _cls_bg_atom_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_bg_atom_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

            kabsch_added = _patch_weighted_rigid_align_symbols(
                self.name,
                (("boltzgen.model.loss.diffusion", "weighted_rigid_align"),),
                self._patched_symbols,
            )
            if kabsch_added:
                found_any = True
                patched.extend(kabsch_added)

        if not found_any and not already_active:
            reason = "boltzgen_not_installed"
            if strict:
                raise RuntimeError(f"BoltzGen plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)
        self._active = True
        if already_active:
            return PatchResult(
                self.name,
                active=True,
                reason="patched" if patched else "already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        return PatchResult(self.name, active=True, reason="patched", patched_symbols=tuple(patched))

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            insts = list(_AUTO_PATCHED_INSTANCES)
            _AUTO_PATCHED_INSTANCES.clear()
        for inst in insts:
            unpatch_module(inst)
        try:
            from ariax_formers.plugins import boltz2 as _b2

            for inst in insts:
                _b2._reset_diff_graph_runner(inst)
        except Exception:
            pass
        clear_boltzgen_workspaces()
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(BoltzGenPlugin())


def patch_boltzgen(*, strict: bool = False) -> PatchResult:
    """Install reversible zero-patch plugin for BoltzGen."""
    return PLUGIN.patch(strict=strict)


def unpatch_boltzgen() -> PatchResult:
    """Remove BoltzGen zero-patch hooks and restore original methods."""
    return PLUGIN.unpatch()


def _is_exact_boltzgen_cond_trans(mod: Any) -> bool:
    """Strictly match real BoltzGen ``ConditionedTransitionBlock`` (W5-BOLTZGEN-OPS).

    Requires ALL verified real submodules so incomplete/renamed mocks remain
    rejected safely with ``boltzgen_double_gated_transition_unsupported``:
      - ``adaln.{a_norm, s_norm, s_scale, s_bias}``
      - ``swish_gate`` = Sequential(Linear, SwiGLU)
      - ``a_to_b`` Linear, ``b_to_a`` Linear
      - ``output_projection`` = Sequential(Linear, Sigmoid)
    """
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return False
    adaln = getattr(mod, "adaln", None)
    if not isinstance(adaln, nn.Module):
        return False
    if not (
        isinstance(getattr(adaln, "a_norm", None), nn.LayerNorm)
        and isinstance(getattr(adaln, "s_norm", None), nn.LayerNorm)
        and isinstance(getattr(adaln, "s_scale", None), nn.Linear)
        and isinstance(getattr(adaln, "s_bias", None), nn.Linear)
    ):
        return False
    sw = getattr(mod, "swish_gate", None)
    op = getattr(mod, "output_projection", None)
    if not (
        isinstance(sw, nn.Sequential) and len(sw) >= 2 and isinstance(sw[0], nn.Linear)
        and "swiglu" in type(sw[1]).__name__.lower()
        and isinstance(getattr(mod, "a_to_b", None), nn.Linear)
        and isinstance(getattr(mod, "b_to_a", None), nn.Linear)
        and isinstance(op, nn.Sequential) and len(op) >= 2
        and isinstance(op[0], nn.Linear) and isinstance(op[1], nn.Sigmoid)
    ):
        return False
    c_a = int(mod.a_to_b.in_features)
    inner = int(mod.a_to_b.out_features)
    c_cond = int(adaln.s_scale.in_features)
    if (
        int(sw[0].in_features) != c_a
        or int(sw[0].out_features) != 2 * inner
        or int(mod.b_to_a.in_features) != inner
        or int(mod.b_to_a.out_features) != c_a
        or int(adaln.s_scale.out_features) != c_a
        or int(adaln.s_bias.in_features) != c_cond
        or int(adaln.s_bias.out_features) != c_a
        or int(op[0].in_features) != c_cond
        or int(op[0].out_features) != c_a
        or adaln.s_scale.bias is None
        or op[0].bias is None
    ):
        return False
    return True


def _is_exact_boltzgen_mini_trimul(mod: Any) -> bool:
    """Strictly match real BoltzGen ``MiniTriangularUpdate``."""
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return False
    norm_in = getattr(mod, "norm_in", None)
    norm_out = getattr(mod, "norm_out", None)
    p_in = getattr(mod, "p_in", None)
    g_in = getattr(mod, "g_in", None)
    p_out = getattr(mod, "p_out", None)
    g_out = getattr(mod, "g_out", None)
    if not (
        isinstance(norm_in, nn.LayerNorm)
        and isinstance(norm_out, nn.LayerNorm)
        and isinstance(p_in, nn.Linear)
        and isinstance(g_in, nn.Linear)
        and isinstance(p_out, nn.Linear)
        and isinstance(g_out, nn.Linear)
    ):
        return False
    dim = int(p_in.in_features)
    if dim < 4 or (dim % 4) != 0:
        return False
    if (
        int(p_in.out_features) != dim
        or int(g_in.in_features) != dim
        or int(g_in.out_features) != dim
        or tuple(norm_in.normalized_shape) != (dim,)
        or tuple(norm_out.normalized_shape) != (dim // 2,)
        or int(p_out.in_features) != dim // 2
        or int(p_out.out_features) != dim
        or int(g_out.in_features) != dim // 2
        or int(g_out.out_features) != dim
        or p_in.bias is not None
        or g_in.bias is not None
        or p_out.bias is not None
        or g_out.bias is not None
    ):
        return False
    return True


def _is_exact_boltzgen_miniformer(mod: Any) -> bool:
    """Strictly match real BoltzGen ``MiniformerModule`` or ``MiniformerNoSeqModule``."""
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return False
    layers = getattr(mod, "layers", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        return False
    cls_name = type(mod).__name__
    if cls_name not in ("MiniformerModule", "MiniformerNoSeqModule"):
        return False
    for layer in layers:
        tm = getattr(layer, "triangular", None)
        tz = getattr(layer, "transition_z", None)
        if not (_is_exact_boltzgen_mini_trimul(tm) and isinstance(tz, nn.Module)):
            return False
        if cls_name == "MiniformerModule":
            attn = getattr(layer, "attention", None)
            if not (
                isinstance(getattr(layer, "pre_norm_s", None), nn.LayerNorm)
                and isinstance(attn, nn.Module)
                and isinstance(getattr(layer, "transition_s", None), nn.Module)
                and isinstance(getattr(layer, "s_post_norm", None), nn.Module)
            ):
                return False
            # Reject QK-normalized attention until QK-norm weights are extracted & applied.
            if (
                bool(getattr(attn, "use_qk_norm", False))
                or getattr(attn, "q_norm", None) is not None
                or getattr(attn, "k_norm", None) is not None
            ):
                return False
        else:
            if not isinstance(getattr(layer, "z_post_norm", None), nn.Module):
                return False
    return True


def _pack_proj(t: Any, proj_dtype: Any) -> Any:
    d = t.detach()
    if proj_dtype is not None and d.dtype != proj_dtype:
        d = d.to(dtype=proj_dtype)
    return d.contiguous()


def _pack_f32(t: Any) -> Any:
    return t.detach().float().contiguous()


def _boltzgen_mini_trimul_raw_params(mod: Any) -> tuple[Any, ...]:
    return (
        mod.norm_in.weight,
        mod.norm_in.bias,
        mod.p_in.weight,
        mod.g_in.weight,
        mod.norm_out.weight,
        mod.norm_out.bias,
        mod.p_out.weight,
        mod.g_out.weight,
    )


def _boltzgen_cond_trans_raw_params(mod: Any) -> tuple[Any, ...]:
    return (
        mod.adaln.s_norm.weight,
        mod.adaln.s_scale.weight,
        mod.adaln.s_scale.bias,
        mod.adaln.s_bias.weight,
        mod.swish_gate[0].weight,
        mod.a_to_b.weight,
        mod.b_to_a.weight,
        mod.output_projection[0].weight,
        mod.output_projection[0].bias,
    )


def _extract_boltzgen_mini_trimul_tensors(
    mod: Any,
    *,
    proj_dtype: Any = None,
    cache: Any | None = None,
) -> dict[str, Any]:
    from ariax_formers.torch.weight_cache import GLOBAL_BOLTZGEN_TENSOR_CACHE

    active_cache = GLOBAL_BOLTZGEN_TENSOR_CACHE if cache is None else cache
    raw_params = _boltzgen_mini_trimul_raw_params(mod)
    c_mid = int(mod.p_out.in_features)
    eps_in = float(getattr(mod.norm_in, "eps", 1e-5))
    eps_out = float(getattr(mod.norm_out, "eps", 1e-5))
    key_extra = (proj_dtype, raw_params[0].device, c_mid, eps_in, eps_out)

    def _build() -> dict[str, Any]:
        return {
            "ln_in_s": _pack_f32(raw_params[0]),
            "ln_in_b": _pack_f32(raw_params[1]) if raw_params[1] is not None else None,
            "w_p_in": _pack_proj(raw_params[2], proj_dtype),
            "w_g_in": _pack_proj(raw_params[3], proj_dtype),
            "ln_out_s": _pack_f32(raw_params[4]),
            "ln_out_b": _pack_f32(raw_params[5]) if raw_params[5] is not None else None,
            "w_p_out": _pack_proj(raw_params[6], proj_dtype),
            "w_g_out": _pack_proj(raw_params[7], proj_dtype),
            "c_mid": c_mid,
            "eps_in": eps_in,
            "eps_out": eps_out,
        }

    return active_cache.get_or_build(mod, raw_params, key_extra, _build)


def _boltzgen_cond_trans_wide_enabled() -> bool:
    """Wide ConditionedTransitionBlock (C>=512) is enabled by default (opt-out via =0)."""
    for var in ("AFM_BOLTZGEN_COND_TRANS_WIDE", "AFM_BG_COND_TRANS_WIDE"):
        raw = os.environ.get(var)
        if raw is not None and raw.strip() != "":
            return raw.strip().lower() in ("1", "true", "yes", "on")
    return True


def _boltzgen_cast_single_bf16_enabled() -> bool:
    """Opt-in only: cast FP32 single residual stream to BF16 when z is BF16 in Miniformer."""
    return os.environ.get("AFM_BOLTZGEN_CAST_SINGLE_BF16", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _module_has_trainable_params(mod: Any) -> bool:
    return any(p.requires_grad for p in mod.parameters())


def _any_tensor_requires_grad(*tensors: Any) -> bool:
    import torch

    return any(isinstance(t, torch.Tensor) and t.requires_grad for t in tensors)


def _extract_boltzgen_cond_trans_tensors(
    mod: Any,
    *,
    proj_dtype: Any = None,
    cache: Any | None = None,
) -> dict[str, Any]:
    import torch
    from ariax_formers.torch.weight_cache import GLOBAL_BOLTZGEN_TENSOR_CACHE

    active_cache = GLOBAL_BOLTZGEN_TENSOR_CACHE if cache is None else cache
    raw_params = _boltzgen_cond_trans_raw_params(mod)
    eps_a = float(getattr(mod.adaln.a_norm, "eps", 1e-5))
    eps_s = float(getattr(mod.adaln.s_norm, "eps", 1e-5))
    key_extra = (proj_dtype, raw_params[0].device, eps_a, eps_s)

    def _build() -> dict[str, Any]:
        scale_w = _pack_proj(raw_params[1], proj_dtype)
        bias_w = _pack_proj(raw_params[3], proj_dtype)
        c_a = int(scale_w.shape[0])
        if scale_w.dtype == bias_w.dtype and scale_w.shape[1] == bias_w.shape[1]:
            scale_bias_w = torch.cat((scale_w, bias_w), dim=0).contiguous()
            adaln_scale_w = scale_bias_w[:c_a]
            adaln_bias_w = scale_bias_w[c_a:]
        else:
            scale_bias_w = None
            adaln_scale_w = scale_w
            adaln_bias_w = bias_w

        swish_w = _pack_proj(raw_params[4], proj_dtype)
        ab_w = _pack_proj(raw_params[5], proj_dtype)
        n_swish = int(swish_w.shape[0])
        if swish_w.dtype == ab_w.dtype and swish_w.shape[1] == ab_w.shape[1]:
            ffn_up_gate_w = torch.cat((swish_w, ab_w), dim=0).contiguous()
            w_swish = ffn_up_gate_w[:n_swish]
            w_ab = ffn_up_gate_w[n_swish:]
        else:
            ffn_up_gate_w = None
            w_swish = swish_w
            w_ab = ab_w

        return {
            "adaln_s_ln_s": _pack_f32(raw_params[0]),
            "scale_bias_w": scale_bias_w,
            "adaln_scale_w": adaln_scale_w,
            "adaln_scale_b": _pack_f32(raw_params[2]),
            "adaln_bias_w": adaln_bias_w,
            "ffn_up_gate_w": ffn_up_gate_w,
            "w_swish": w_swish,
            "w_ab": w_ab,
            "w_ba": _pack_proj(raw_params[6], proj_dtype),
            "og_w": _pack_proj(raw_params[7], proj_dtype),
            "og_b": _pack_f32(raw_params[8]),
            "eps_a": eps_a,
            "eps_s": eps_s,
        }

    return active_cache.get_or_build(mod, raw_params, key_extra, _build)


def _extract_boltzgen_miniformer_spec_and_layers(
    mod: Any, *, proj_dtype: Any = None
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    import torch
    import torch.nn as nn

    has_single = type(mod).__name__ == "MiniformerModule"
    out_layers: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"has_single": has_single, "num_blocks": len(mod.layers)}
    with torch.inference_mode(False), torch.no_grad():
        for idx, layer in enumerate(mod.layers):
            tm = layer.triangular
            tz = layer.transition_z
            ld: dict[str, Any] = {
                "tm_ln_in_s": _pack_f32(tm.norm_in.weight),
                "tm_ln_in_b": _pack_f32(tm.norm_in.bias) if tm.norm_in.bias is not None else None,
                "tm_w_p_in": _pack_proj(tm.p_in.weight, proj_dtype),
                "tm_w_g_in": _pack_proj(tm.g_in.weight, proj_dtype),
                "tm_ln_out_s": _pack_f32(tm.norm_out.weight),
                "tm_ln_out_b": _pack_f32(tm.norm_out.bias) if tm.norm_out.bias is not None else None,
                "tm_w_p_out": _pack_proj(tm.p_out.weight, proj_dtype),
                "tm_w_g_out": _pack_proj(tm.g_out.weight, proj_dtype),
            }
            # Transition z (SwiGLU: fc1 [2*H, C], fc2 [C, H] or ReLU)
            tz_norm = getattr(tz, "norm", None)
            tz_fc1 = getattr(tz, "fc1", None)
            tz_fc2 = getattr(tz, "fc2", None)
            tz_fc3 = getattr(tz, "fc3", None)
            if tz_norm is not None:
                ld["tz_ln_s"] = _pack_f32(tz_norm.weight)
                ld["tz_ln_b"] = _pack_f32(tz_norm.bias) if tz_norm.bias is not None else None
            is_swiglu = tz_fc3 is not None
            if is_swiglu and tz_fc1 is not None and tz_fc2 is not None:
                ld["tz_w_ab"] = _pack_proj(torch.cat((tz_fc1.weight.detach(), tz_fc2.weight.detach()), dim=0), proj_dtype)
                ld["tz_w_out"] = _pack_proj(tz_fc3.weight, proj_dtype)
                h_z = int(tz_fc1.out_features)
            elif tz_fc1 is not None and tz_fc2 is not None:
                ld["tz_w_ab"] = _pack_proj(tz_fc1.weight, proj_dtype)
                ld["tz_w_out"] = _pack_proj(tz_fc2.weight, proj_dtype)
                h_z = int(tz_fc1.out_features)
            else:
                h_z = 0
            if has_single:
                s2z1 = getattr(layer, "s_to_z_1", None)
                s2z2 = getattr(layer, "s_to_z_2", None)
                has_s2z = isinstance(s2z1, nn.Linear) and isinstance(s2z2, nn.Linear)
                if has_s2z:
                    ld["s2z_w1"] = _pack_proj(s2z1.weight, proj_dtype)
                    ld["s2z_w2"] = _pack_proj(s2z2.weight, proj_dtype)
                attn = layer.attention
                if (
                    bool(getattr(attn, "use_qk_norm", False))
                    or getattr(attn, "q_norm", None) is not None
                    or getattr(attn, "k_norm", None) is not None
                ):
                    raise ValueError("Miniformer attention with use_qk_norm=True is not supported")
                proj_z = attn.proj_z
                z_ln = proj_z[0] if isinstance(proj_z, nn.Sequential) else None
                z_lin = proj_z[1] if isinstance(proj_z, nn.Sequential) else proj_z
                ld["apb_ln_s_s"] = _pack_f32(layer.pre_norm_s.weight)
                ld["apb_ln_s_b"] = _pack_f32(layer.pre_norm_s.bias) if layer.pre_norm_s.bias is not None else None
                if z_ln is not None:
                    ld["apb_ln_z_s"] = _pack_f32(z_ln.weight)
                    ld["apb_ln_z_b"] = _pack_f32(z_ln.bias) if z_ln.bias is not None else None
                ld["apb_z_proj_w"] = _pack_proj(z_lin.weight, proj_dtype)
                ld["apb_w_qkvg"] = _pack_proj(
                    torch.cat(
                        (attn.proj_q.weight.detach(), attn.proj_k.weight.detach(),
                         attn.proj_v.weight.detach(), attn.proj_g.weight.detach()),
                        dim=0,
                    ),
                    proj_dtype,
                )
                ld["apb_o_w"] = _pack_proj(attn.proj_o.weight, proj_dtype)
                has_q_bias = attn.proj_q.bias is not None
                has_go_bias = attn.proj_g.bias is not None or attn.proj_o.bias is not None
                if has_q_bias:
                    ld["apb_q_b"] = _pack_f32(attn.proj_q.bias)
                if attn.proj_g.bias is not None:
                    ld["apb_g_b"] = _pack_f32(attn.proj_g.bias)
                if attn.proj_o.bias is not None:
                    ld["apb_o_b"] = _pack_f32(attn.proj_o.bias)
                ts = layer.transition_s
                ts_norm = getattr(ts, "norm", None)
                ts_fc1 = getattr(ts, "fc1", None)
                ts_fc2 = getattr(ts, "fc2", None)
                ts_fc3 = getattr(ts, "fc3", None)
                if ts_norm is not None:
                    ld["ts_ln_s"] = _pack_f32(ts_norm.weight)
                    ld["ts_ln_b"] = _pack_f32(ts_norm.bias) if ts_norm.bias is not None else None
                if ts_fc3 is not None and ts_fc1 is not None and ts_fc2 is not None:
                    ld["ts_w_ab"] = _pack_proj(torch.cat((ts_fc1.weight.detach(), ts_fc2.weight.detach()), dim=0), proj_dtype)
                    ld["ts_w_out"] = _pack_proj(ts_fc3.weight, proj_dtype)
                    h_s_tr = int(ts_fc1.out_features)
                elif ts_fc1 is not None and ts_fc2 is not None:
                    ld["ts_w_ab"] = _pack_proj(ts_fc1.weight, proj_dtype)
                    ld["ts_w_out"] = _pack_proj(ts_fc2.weight, proj_dtype)
                    h_s_tr = int(ts_fc1.out_features)
                else:
                    h_s_tr = 0
                s_post = layer.s_post_norm
                has_s_post = isinstance(s_post, nn.LayerNorm)
                if has_s_post:
                    ld["s_post_ln_s"] = _pack_f32(s_post.weight)
                    ld["s_post_ln_b"] = _pack_f32(s_post.bias) if s_post.bias is not None else None
                if idx == 0:
                    c_s = int(attn.proj_q.in_features)
                    h_s = int(getattr(attn, "num_heads", z_lin.out_features))
                    meta.update({
                        "c_z": int(tm.p_in.in_features),
                        "c_mid": int(tm.p_out.in_features),
                        "c_s": c_s,
                        "h_s": h_s,
                        "d_s": c_s // h_s,
                        "h_z_trans": h_z,
                        "h_s_trans": h_s_tr,
                        "has_s_to_z": has_s2z,
                        "has_s_post_norm": has_s_post,
                        "has_z_post_norm": False,
                        "is_swiglu": is_swiglu,
                        "has_q_bias": has_q_bias,
                        "has_go_bias": has_go_bias,
                        "eps": float(getattr(tm.norm_in, "eps", 1e-5)),
                    })
            else:
                z_post = layer.z_post_norm
                has_z_post = isinstance(z_post, nn.LayerNorm)
                if has_z_post:
                    ld["z_post_ln_s"] = _pack_f32(z_post.weight)
                    ld["z_post_ln_b"] = _pack_f32(z_post.bias) if z_post.bias is not None else None
                if idx == 0:
                    meta.update({
                        "c_z": int(tm.p_in.in_features),
                        "c_mid": int(tm.p_out.in_features),
                        "c_s": 0,
                        "h_s": 0,
                        "d_s": 0,
                        "h_z_trans": h_z,
                        "h_s_trans": 0,
                        "has_s_to_z": False,
                        "has_s_post_norm": False,
                        "has_z_post_norm": has_z_post,
                        "is_swiglu": is_swiglu,
                        "has_q_bias": False,
                        "has_go_bias": False,
                        "eps": float(getattr(tm.norm_in, "eps", 1e-5)),
                    })
            out_layers.append(ld)
    return meta, out_layers


def detect_boltzgen_mini_trimul_module(mod: Any) -> bool:
    return _is_exact_boltzgen_mini_trimul(mod)


def detect_boltzgen_miniformer_module(mod: Any) -> bool:
    return _is_exact_boltzgen_miniformer(mod)


def detect_boltzgen_cond_trans_module(mod: Any) -> bool:
    return _is_exact_boltzgen_cond_trans(mod)


def patch_boltzgen_mini_trimul(mod: Any) -> PatchResult:
    if not _is_exact_boltzgen_mini_trimul(mod):
        return PatchResult("boltzgen", active=False, reason="miniformer_or_mini_trimul_unsupported")
    if is_instance_method_patched(mod, "forward", owner_plugin="boltzgen"):
        return PatchResult("boltzgen", active=True, reason="already_patched")
    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            import torch
            from ariax_formers.torch import ops as torch_ops

            op_name = "boltzgen_mini_trimul_fwd"

            def _decline(dec_reason: str) -> Any:
                record_decline("boltzgen", op_name, dec_reason)
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if not native_trunk_enabled() or self_mod.training:
                return _decline("disabled_or_training")
            if is_verify_declined("boltzgen", op_name, self_mod):
                return _decline("verify_mismatch_cached")
            if _module_has_live_descendant_hooks(self_mod):
                return _decline("descendant_hook")
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)
            bound, bind_reason = bind_strict_reason(
                bind_fn, bind_inst, args, kwargs, contract=_BG_MINI_TRIMUL_CONTRACT
            )
            if bound is None:
                return _decline(f"contract:{bind_reason}")
            x = bound.values.get("x")
            mask = bound.values.get("mask")
            if not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[1] != x.shape[2]:
                return _decline("unsupported_input")
            if _autograd_active(torch) and (
                _any_tensor_requires_grad(x, mask) or _module_has_trainable_params(self_mod)
            ):
                return _decline("requires_grad")
            if x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                return _decline("unsupported_dtype")
            dtype_ok, (x_in,), (orig_x_dt,), dt_reason = _prepare_cuda_bf16_inputs((x,), allow_cast_fp32=False)
            if not dtype_ok:
                return _decline(dt_reason)
            if _resolve_cuda_arch_for_device(x_in.device) is None:
                return _decline("unsupported_cuda_arch")
            if _is_stream_capturing_device(x_in.device):
                return _decline("cuda_graph_capture")
            proj_dtype = torch.bfloat16 if (x_in.is_cuda and x_in.dtype == torch.bfloat16) else None
            try:
                wt = _extract_boltzgen_mini_trimul_tensors(self_mod, proj_dtype=proj_dtype)
                empty_f = _get_empty_tensor(x_in.device, torch.float32)
                empty_u8 = _get_empty_tensor(x_in.device, torch.uint8)
                pm = _mask_to_u8(mask, empty_u8)
                ws = _get_non_inference_workspace(x_in.device)
                out = torch_ops.boltzgen_mini_trimul_fwd(
                    x_in, wt["ln_in_s"], wt["ln_in_b"] if wt["ln_in_b"] is not None else empty_f,
                    wt["w_p_in"], wt["w_g_in"], wt["ln_out_s"],
                    wt["ln_out_b"] if wt["ln_out_b"] is not None else empty_f,
                    wt["w_p_out"], wt["w_g_out"], empty_u8, pm, ws,
                    wt["c_mid"], False, wt["eps_in"], wt["eps_out"],
                )
                out = _restore_tensor_dtype(out, orig_x_dt)
            except Exception as exc:
                logger.debug("boltzgen %s native dispatch failed, falling back: %s", op_name, exc)
                return _decline(f"dispatch_error:{type(exc).__name__}")
            out = maybe_verify_output(
                "boltzgen",
                op_name,
                self_mod,
                lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                out,
            )
            if not is_verify_declined("boltzgen", op_name, self_mod):
                record_dispatch("boltzgen", op_name, "cuda" if x_in.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not patch_instance_method(mod, "forward", _wrapper_factory, owner_plugin="boltzgen", strict=False):
        return PatchResult("boltzgen", active=False, reason="patch_ownership_conflict")
    _ORIGINAL_INST_FORWARDS[mod] = orig_token
    return PatchResult("boltzgen", active=True, reason="patched_boltzgen_mini_trimul", patched_symbols=(f"{type(mod).__name__}.forward",))


def _get_boltzgen_cond_trans_f32_op(torch_mod: Any, torch_ops: Any) -> Any | None:
    """Resolve Track A+I FP32 ``boltzgen_cond_trans_fwd_f32`` op when available."""
    ns = getattr(getattr(torch_mod, "ops", None), "ariax_formers", None)
    for obj, attr in (
        (torch_ops, "boltzgen_cond_trans_fwd_f32"),
        (ns, "boltzgen_cond_trans_fwd_f32"),
        (torch_ops, "afm_torch_boltzgen_cond_trans_fwd_f32"),
    ):
        fn = getattr(obj, attr, None)
        if callable(fn):
            return fn
    return None


def _boltzgen_cond_trans_cast_fp32_enabled() -> bool:
    """FP32->BF16 cast policy for BoltzGen ConditionedTransitionBlock on CUDA.

    Defaults to ``True`` (aligned with ``bf16_denoiser_enabled()``, opt-out via
    ``AFM_DIFF_STRICT_FP32=1`` or explicit ``AFM_BOLTZGEN_COND_TRANS_CAST_FP32=0``).
    """
    raw = os.environ.get("AFM_BOLTZGEN_COND_TRANS_CAST_FP32")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return _bf16_denoiser_enabled()


def patch_boltzgen_cond_trans(mod: Any) -> PatchResult:
    if not _is_exact_boltzgen_cond_trans(mod):
        return PatchResult("boltzgen", active=False, reason="boltzgen_double_gated_transition_unsupported")
    if int(mod.a_to_b.in_features) >= 512 and not _boltzgen_cond_trans_wide_enabled():
        return PatchResult("boltzgen", active=False, reason="cond_trans_wide_disabled_by_default")
    if is_instance_method_patched(mod, "forward", owner_plugin="boltzgen"):
        return PatchResult("boltzgen", active=True, reason="already_patched")
    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            import torch
            from ariax_formers.torch import ops as torch_ops

            op_name = "boltzgen_cond_trans_fwd"

            def _decline(dec_reason: str) -> Any:
                record_decline("boltzgen", op_name, dec_reason)
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if not native_trunk_enabled() or self_mod.training:
                return _decline("disabled_or_training")
            if is_verify_declined("boltzgen", op_name, self_mod):
                return _decline("verify_mismatch_cached")
            if _module_has_live_descendant_hooks(self_mod):
                return _decline("descendant_hook")
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)
            bound, bind_reason = bind_strict_reason(
                bind_fn, bind_inst, args, kwargs, contract=_BG_COND_TRANS_CONTRACT
            )
            if bound is None:
                return _decline(f"contract:{bind_reason}")
            a = bound.values.get("a")
            s = bound.values.get("s")
            if not isinstance(a, torch.Tensor) or not isinstance(s, torch.Tensor):
                return _decline("non_tensor_inputs")
            if _autograd_active(torch) and (
                _any_tensor_requires_grad(a, s) or _module_has_trainable_params(self_mod)
            ):
                return _decline("requires_grad")
            if a.dtype not in (torch.float32, torch.bfloat16, torch.float16) or s.dtype != a.dtype:
                return _decline("unsupported_dtype")
            raw_cast_env = os.environ.get("AFM_BOLTZGEN_COND_TRANS_CAST_FP32")
            cast_env_explicit = raw_cast_env is not None and raw_cast_env.strip() != ""
            cast_fp32_enabled = _boltzgen_cond_trans_cast_fp32_enabled()
            strict_fp32_req = (a.dtype == torch.float32) and not cast_fp32_enabled
            prefer_native_f32 = (a.dtype == torch.float32) and (
                strict_fp32_req
                or (
                    not cast_env_explicit
                    and _resolve_torch_plugin_precision_mode(None) == "exact"
                )
            )
            f32_op = _get_boltzgen_cond_trans_f32_op(torch, torch_ops) if prefer_native_f32 else None
            use_f32_native = bool(prefer_native_f32 and f32_op is not None)
            if use_f32_native:
                a_in, s_in = a, s
                orig_a_dt = a.dtype
            else:
                dtype_ok, (a_in, s_in), (orig_a_dt, _orig_s_dt), dt_reason = _prepare_cuda_bf16_inputs(
                    (a, s), allow_cast_fp32=cast_fp32_enabled
                )
                if not dtype_ok:
                    return _decline(dt_reason)
            if _resolve_cuda_arch_for_device(a_in.device) is None:
                return _decline("unsupported_cuda_arch")
            if a_in.ndim >= 2 and s_in.shape == a_in.shape:
                s_exp = s_in
            else:
                s_exp = torch_ops._expand_bg_cond_to_tokens(a_in, s_in)
                if s_exp is None:
                    return _decline("cond_shape_mismatch")
            if use_f32_native:
                proj_dtype: Any = torch.float32
            elif a_in.is_cuda and a_in.dtype == torch.bfloat16:
                proj_dtype = torch.bfloat16
            else:
                proj_dtype = None
            try:
                ws = _get_non_inference_workspace(a_in.device)
                # Only decline during CUDA Graph capture if no static workspace is available.
                if _is_stream_capturing_device(a_in.device) and (
                    not isinstance(ws, torch.Tensor)
                    or ws.numel() == 0
                    or (callable(getattr(ws, "is_inference", None)) and ws.is_inference())
                ):
                    return _decline("cuda_graph_capture_no_workspace")
                wt = _extract_boltzgen_cond_trans_tensors(self_mod, proj_dtype=proj_dtype)
                empty = _get_empty_tensor(a_in.device, a_in.dtype)
                empty_f = _get_empty_tensor(a_in.device, torch.float32)
                active_op = f32_op if use_f32_native else torch_ops.boltzgen_cond_trans_fwd
                active_op_name = "boltzgen_cond_trans_fwd_f32" if use_f32_native else op_name
                out = active_op(
                    a_in, s_exp, wt["adaln_s_ln_s"], wt["adaln_scale_w"], wt["adaln_scale_b"],
                    wt["adaln_bias_w"], wt["w_swish"], wt["w_ab"], wt["w_ba"],
                    wt["og_w"], wt["og_b"], empty, empty_f, empty_f, ws,
                    wt["eps_a"], wt["eps_s"], 1e-5,
                )
                out = _restore_tensor_dtype(out, orig_a_dt)
            except Exception as exc:
                logger.debug("boltzgen %s native dispatch failed, falling back: %s", op_name, exc)
                return _decline(f"dispatch_error:{type(exc).__name__}")
            out = maybe_verify_output(
                "boltzgen",
                op_name,
                self_mod,
                lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                out,
            )
            if not is_verify_declined("boltzgen", op_name, self_mod):
                record_dispatch("boltzgen", active_op_name, "cuda" if a_in.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not patch_instance_method(mod, "forward", _wrapper_factory, owner_plugin="boltzgen", strict=False):
        return PatchResult("boltzgen", active=False, reason="patch_ownership_conflict")
    _ORIGINAL_INST_FORWARDS[mod] = orig_token
    return PatchResult("boltzgen", active=True, reason="patched_boltzgen_cond_trans", patched_symbols=(f"{type(mod).__name__}.forward",))


def patch_boltzgen_miniformer(mod: Any) -> PatchResult:
    if not _is_exact_boltzgen_miniformer(mod):
        return PatchResult("boltzgen", active=False, reason="miniformer_or_mini_trimul_unsupported")
    if is_instance_method_patched(mod, "forward", owner_plugin="boltzgen"):
        return PatchResult("boltzgen", active=True, reason="already_patched")
    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            import torch
            from ariax_formers.torch import ops as torch_ops

            op_name = "boltzgen_miniformer_fwd"

            def _decline(dec_reason: str) -> Any:
                record_decline("boltzgen", op_name, dec_reason)
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if not native_trunk_enabled() or self_mod.training:
                return _decline("disabled_or_training")
            if is_verify_declined("boltzgen", op_name, self_mod):
                return _decline("verify_mismatch_cached")
            if _module_has_live_descendant_hooks(self_mod):
                return _decline("descendant_hook")
            has_single = type(self_mod).__name__ == "MiniformerModule"
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)
            contract = _BG_MINIFORMER_CONTRACT if has_single else _BG_MINIFORMER_NOSEQ_CONTRACT
            bound, bind_reason = bind_strict_reason(bind_fn, bind_inst, args, kwargs, contract=contract)
            if bound is None:
                return _decline(f"contract:{bind_reason}")
            s = bound.values.get("s") if has_single else None
            z = bound.values.get("z")
            sm = bound.values.get("mask") if has_single else None
            pm = bound.values.get("pair_mask")
            if (
                not isinstance(z, torch.Tensor)
                or z.ndim != 4
                or z.shape[1] != z.shape[2]
                or z.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            ):
                return _decline("unsupported_z")
            if _autograd_active(torch) and (
                _any_tensor_requires_grad(s, z, sm, pm) or _module_has_trainable_params(self_mod)
            ):
                return _decline("requires_grad")
            s_in = s
            if has_single:
                if not isinstance(s, torch.Tensor) or s.ndim != 3:
                    return _decline("unsupported_s")
                if s.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                    return _decline("unsupported_s_dtype")
                # Upstream BoltzGen intentionally keeps the single residual path in FP32 when z is BF16;
                # fail open by default to preserve FP32 precision unless explicitly opted in.
                if z.dtype != s.dtype:
                    if (
                        z.dtype == torch.bfloat16
                        and s.dtype == torch.float32
                        and _boltzgen_cast_single_bf16_enabled()
                    ):
                        s_in = s.to(dtype=torch.bfloat16)
                    else:
                        return _decline("mixed_s_z_dtype")
                elif z.is_cuda and s.dtype != torch.bfloat16:
                    return _decline("cuda_dtype_not_bf16")
            elif z.is_cuda and z.dtype != torch.bfloat16:
                return _decline("cuda_dtype_not_bf16")
            if _resolve_cuda_arch_for_device(z.device) is None:
                return _decline("unsupported_cuda_arch")
            if _is_stream_capturing_device(z.device):
                return _decline("cuda_graph_capture")
            proj_dtype = torch.bfloat16 if (z.is_cuda and z.dtype == torch.bfloat16) else None
            try:
                meta, layers_d = _extract_boltzgen_miniformer_spec_and_layers(self_mod, proj_dtype=proj_dtype)
                empty_u8 = _get_empty_tensor(z.device, torch.uint8)
                empty_s = _get_empty_tensor(z.device, z.dtype)
                sm_t = _mask_to_u8(sm, empty_u8)
                pm_t = _mask_to_u8(pm, empty_u8)
                ws = _get_non_inference_workspace(z.device)
                s_out, z_out = torch_ops.boltzgen_miniformer_fwd(
                    s_in if s_in is not None else empty_s, z, layers_d, sm_t, pm_t, ws,
                    c_mid=meta["c_mid"], h_s=meta["h_s"], d_s=meta["d_s"],
                    h_z_trans=meta["h_z_trans"], h_s_trans=meta["h_s_trans"],
                    has_single=has_single, has_s_to_z=meta["has_s_to_z"],
                    has_s_post_norm=meta["has_s_post_norm"], has_z_post_norm=meta["has_z_post_norm"],
                    is_swiglu=meta["is_swiglu"], has_q_bias=meta["has_q_bias"],
                    has_go_bias=meta["has_go_bias"], eps=meta["eps"],
                )
                exp_s_dtype, exp_z_dtype = _miniformer_expected_out_dtypes(bind_fn, has_single, s, z)
                if z_out.dtype != exp_z_dtype:
                    z_out = z_out.to(dtype=exp_z_dtype)
                if has_single and s_out.dtype != exp_s_dtype:
                    s_out = s_out.to(dtype=exp_s_dtype)
            except Exception as exc:
                logger.debug("boltzgen %s native dispatch failed, falling back: %s", op_name, exc)
                return _decline(f"dispatch_error:{type(exc).__name__}")
            cand_out = (s_out, z_out) if has_single else z_out
            out = maybe_verify_output(
                "boltzgen",
                op_name,
                self_mod,
                lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                cand_out,
            )
            if not is_verify_declined("boltzgen", op_name, self_mod):
                record_dispatch("boltzgen", op_name, "cuda" if z.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not patch_instance_method(mod, "forward", _wrapper_factory, owner_plugin="boltzgen", strict=False):
        return PatchResult("boltzgen", active=False, reason="patch_ownership_conflict")
    _ORIGINAL_INST_FORWARDS[mod] = orig_token
    return PatchResult("boltzgen", active=True, reason="patched_boltzgen_miniformer", patched_symbols=(f"{type(mod).__name__}.forward",))


__all__ = [
    "BoltzGenModuleSpec",
    "BoltzGenPlugin",
    "check_boltzgen_compatibility",
    "detect_boltzgen_cond_trans_module",
    "detect_boltzgen_diffusion_module",
    "detect_boltzgen_mini_trimul_module",
    "detect_boltzgen_miniformer_module",
    "detect_boltzgen_module",
    "patch_boltzgen",
    "patch_boltzgen_cond_trans",
    "patch_boltzgen_mini_trimul",
    "patch_boltzgen_miniformer",
    "patch_module",
    "unpatch_boltzgen",
    "unpatch_module",
]
