# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch PyTorch plugin for **Boltz-2** (PairformerModule, PairformerNoSeqModule, MSAModule).

Structural discovery inspects submodule layout and parameter shapes (NOT class
names alone), supports the canonical 64-block Pairformer (``C_z=128, C_s=384``,
SwiGLU, 2D ``pair_mask``, ``attn_mask_bias=-1e6``), the ``C_s=0`` affinity
``PairformerNoSeqModule``, and the 4-block ``MSAModule`` (``C_m=64, C_z=128``).
Preserves ``state_dict()`` and parameter identity verbatim, and fails open
whenever ``module.training`` or (with autograd enabled) any parameter/input
``requires_grad`` is True.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import functools
import inspect
import logging
import os
import re
import sys
import threading
import types
from typing import Any, Mapping, Sequence
import warnings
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
from ariax_formers.core.env import (
    get_env_str,
    hoist_inference_tensors_enabled,
    native_trunk_enabled,
)
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    current_patch_source,
    higher_patch_source,
    is_instance_method_patched,
    patch_instance_method,
    patch_source_scope,
    unpatch_instance_method,
)
from ariax_formers.plugins import (
    PatchResult,
    UpstreamPlugin,
    register_plugin,
    should_skip_candidate_module,
)
from ariax_formers.plugins._patch_helpers import (
    begin_plugin_config_upgrade,
    can_fallback_restore_forward,
    finalize_plugin_provenance,
    guarded_plugin_patch,
    promote_autopth_instance,
    refresh_lazy_plugin_instances,
    resolve_candidate_class,
    should_skip_lazy_autopatch,
)

logger = logging.getLogger("ariax_formers.plugins.boltz2")

_LAYER_LIST_ATTRS = ("layers", "blocks")
_TM_OUT_ATTRS = ("tri_mul_out", "triangle_multiplication_outgoing", "tri_mul_outgoing")
_TM_IN_ATTRS = ("tri_mul_in", "triangle_multiplication_incoming", "tri_mul_incoming")
_TA_START_ATTRS = ("tri_att_start", "triangle_attention_starting_node", "tri_attn_start")
_TA_END_ATTRS = ("tri_att_end", "triangle_attention_ending_node", "tri_attn_end")
_TZ_ATTRS = ("transition_z", "pair_transition", "z_transition", "pair_trans")
_APB_ATTRS = ("attention", "attention_pair_bias", "attn_pair_bias", "single_attention")
_TS_ATTRS = ("transition_s", "single_transition", "single_trans")
_OPM_ATTRS = ("outer_product_mean", "outer_product_mean_msa", "opm")
_PWA_ATTRS = ("pair_weighted_averaging", "msa_pair_weighted_averaging", "msa_att_row", "pwa")
_TM_ATTRS = ("msa_transition", "transition_m")

_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_WS_LOCK = threading.RLock()
_WS_CACHE: dict[tuple[Any, ...], Any] = {}
_WS_CLEAR_HOOK_REGISTERED = False


def _capture_orig_forward(mod: Any) -> tuple[str, Any]:
    """Capture original ``forward`` without holding a strong reference to *mod*."""
    inst_dict = getattr(mod, "__dict__", None)
    if isinstance(inst_dict, dict) and "forward" in inst_dict:
        raw_attr = inst_dict["forward"]
        if isinstance(raw_attr, types.MethodType) and raw_attr.__self__ is mod:
            return ("bound_method", raw_attr.__func__)
        return ("attr", raw_attr)
    return ("del", None)


def _restore_orig_forward(mod: Any, saved: Any) -> None:
    """Restore ``forward`` from a non-retaining token produced by ``_capture_orig_forward``."""
    if isinstance(saved, tuple) and len(saved) == 2:
        kind, payload = saved
        if kind == "del":
            inst_dict = getattr(mod, "__dict__", None)
            if isinstance(inst_dict, dict):
                inst_dict.pop("forward", None)
            return
        if kind == "bound_method":
            mod.forward = types.MethodType(payload, mod)  # type: ignore[method-assign]
            return
        if kind == "attr":
            mod.forward = payload  # type: ignore[method-assign]
            return
    mod.forward = saved  # type: ignore[method-assign]


def _capture_orig_kind(mod: Any, attr: str = "forward") -> str:
    """Classify ``mod.<attr>`` before calling ``patch_instance_method``."""
    inst_dict = getattr(mod, "__dict__", None)
    if isinstance(inst_dict, dict) and attr in inst_dict:
        raw_attr = inst_dict[attr]
        if isinstance(raw_attr, types.MethodType) and raw_attr.__self__ is mod:
            return "bound_self_method"
        return "instance_attr"
    cls = type(mod)
    for base in cls.__mro__:
        if attr in base.__dict__:
            if isinstance(base.__dict__[attr], (classmethod, staticmethod)):
                return "class_descriptor"
            return "class_function"
    return "class_function"


def _get_orig_sig_target(orig_attr: Any, orig_kind: str, inst: Any) -> tuple[Any, Any]:
    """Return ``(callable_for_bind, inst_or_none)`` matching *orig_kind*."""
    if orig_kind in ("class_function", "bound_self_method"):
        return orig_attr, inst
    if orig_kind == "class_descriptor":
        return orig_attr.__get__(inst, type(inst)), None
    return orig_attr, None


def _invoke_orig_attr(
    orig_attr: Any,
    orig_kind: str,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
) -> Any:
    """Invoke the raw unbound/descriptor/instance original attribute on *inst*."""
    if orig_kind in ("class_function", "bound_self_method"):
        return orig_attr(inst, *args, **kwargs)
    if orig_kind == "class_descriptor":
        return orig_attr.__get__(inst, type(inst))(*args, **kwargs)
    return orig_attr(*args, **kwargs)


class _WeakOrigCaller:
    """Non-retaining ``__wrapped__`` proxy for ``_BoundInstancePatch`` instances."""

    def __init__(self, owner: Any, orig_attr: Any, orig_kind: str) -> None:
        self._owner_ref = weakref.ref(owner)
        self._orig_attr = orig_attr
        self._orig_kind = orig_kind

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        owner = self._owner_ref()
        if owner is None:
            raise ReferenceError("Patched instance has been garbage-collected.")
        return _invoke_orig_attr(self._orig_attr, self._orig_kind, owner, args, kwargs)


def _attach_weak_wrapped(mod: Any, attr: str, orig_attr: Any, orig_kind: str) -> None:
    """Attach a GC-safe ``__wrapped__`` proxy onto the installed ``_BoundInstancePatch``."""
    try:
        mod_dict = object.__getattribute__(mod, "__dict__")
        patch_obj = mod_dict.get(attr)
        if patch_obj is not None:
            patch_obj.__wrapped__ = _WeakOrigCaller(mod, orig_attr, orig_kind)
    except Exception:
        pass


def _bind_contract_or_varargs(
    bind_fn: Any,
    bind_inst: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    contract: CallContract,
) -> tuple[dict[str, Any] | None, str]:
    """Bind strictly via ``CallContract``; also support pure ``(*args, **kwargs)`` forward shims."""
    from ariax_formers.core.contract import _get_signature, _safe_matches

    bound, reason = bind_strict_reason(bind_fn, bind_inst, args, kwargs, contract=contract)
    if bound is not None:
        return bound.values, "ok"
    if not reason.startswith("extra_varargs:"):
        return None, reason
    sig = _get_signature(bind_fn)
    if sig is None:
        return None, reason
    params = list(sig.parameters.values())
    start_idx = 1 if (bind_inst is not None and params and params[0].kind in (
        inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
    )) else 0
    rem = params[start_idx:]
    if not rem or rem[0].kind != inspect.Parameter.VAR_POSITIONAL:
        return None, reason
    if any(p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in rem):
        return None, reason
    if contract.max_positional is not None and len(args) > contract.max_positional:
        return None, "too_many_positional_args"
    keys_order = list(contract.accepted_params.keys())
    if len(args) > len(keys_order):
        return None, "too_many_positional_args"
    values: dict[str, Any] = {}
    explicit: set[str] = set()
    for key, val in zip(keys_order, args):
        values[key] = val
        explicit.add(key)
    alias_map = contract._alias_to_canonical
    for ek, ev in kwargs.items():
        if ek in alias_map:
            canon = alias_map[ek]
            if canon in explicit:
                return None, f"duplicate_alias:{canon}"
            values[canon] = ev
            explicit.add(canon)
        elif ek in contract.noop_params:
            if not _safe_matches(ev, contract.noop_params[ek]):
                return None, f"disallowed_noop_kwarg:{ek}"
        elif ek in contract.default_only_params:
            if not _safe_matches(ev, contract.default_only_params[ek]):
                return None, f"non_default_kwarg:{ek}"
        else:
            return None, f"unknown_kwarg:{ek}"
    return values, "ok"


def _resolve_cuda_arch_for_device(device: Any) -> int | None:
    """Return ``0`` for CPU, supported SM arch ID for CUDA, or ``None`` if unsupported."""
    dev_type = getattr(device, "type", None)
    if dev_type == "cpu":
        return 0
    if dev_type != "cuda":
        return None
    from ariax_formers.torch.build import detect_cuda_arch_id

    try:
        arch = detect_cuda_arch_id(device)
    except Exception:
        return None
    return None if arch is None else int(arch)


def _is_cuda_bf16_autocast_active() -> bool:
    """Return True iff PyTorch CUDA BF16 autocast is currently enabled."""
    torch = _require_torch()
    try:
        is_enabled = getattr(torch, "is_autocast_enabled", None)
        if not callable(is_enabled):
            return False
        try:
            active = bool(is_enabled("cuda"))
        except TypeError:
            active = bool(is_enabled())
        if not active:
            return False
        get_dt = getattr(torch, "get_autocast_dtype", None)
        if callable(get_dt):
            try:
                return get_dt("cuda") == torch.bfloat16
            except TypeError:
                pass
        get_gpu_dt = getattr(torch, "get_autocast_gpu_dtype", None)
        if callable(get_gpu_dt):
            return get_gpu_dt() == torch.bfloat16
    except Exception:
        return False
    return False


def _prepare_cuda_bf16_inputs(
    tensors: tuple[Any, ...],
    *,
    allow_cast_fp32: bool = False,
    allow_mixed_s_fp32_z_bf16: bool = False,
) -> tuple[bool, tuple[Any, ...], tuple[Any, ...], str]:
    """Validate CUDA activation dtypes and optionally cast FP32 -> BF16 for native dispatch.

    Returns ``(ok, cast_tensors, orig_dtypes, reason)``. Rejects FP16 and
    non-floating dtypes on CUDA cleanly; never passes FP32/FP16 to C++
    ``check_cuda_bf16``.
    """
    torch = _require_torch()
    orig_dtypes = tuple((t.dtype if t is not None else None) for t in tensors)
    is_cuda = any(t is not None and t.is_cuda for t in tensors)
    if not is_cuda:
        return True, tensors, orig_dtypes, "ok"
    for t in tensors:
        if t is None:
            continue
        if t.dtype == torch.float16:
            return False, tensors, orig_dtypes, "cuda_fp16_unsupported"
        if t.dtype not in (torch.bfloat16, torch.float32):
            return False, tensors, orig_dtypes, f"cuda_dtype_unsupported:{t.dtype}"
    if all(t is None or t.dtype == torch.bfloat16 for t in tensors):
        return True, tensors, orig_dtypes, "ok"
    # Special BoltzGen Pairformer regime: s in FP32, z in BF16.
    if (
        allow_mixed_s_fp32_z_bf16
        and len(tensors) == 2
        and tensors[0] is not None
        and tensors[1] is not None
        and tensors[0].dtype == torch.float32
        and tensors[1].dtype == torch.bfloat16
    ):
        return True, (tensors[0].to(dtype=torch.bfloat16), tensors[1]), orig_dtypes, "ok"
    if allow_cast_fp32 or _is_cuda_bf16_autocast_active():
        cast_ts = tuple(
            (t.to(dtype=torch.bfloat16) if (t is not None and t.dtype == torch.float32) else t)
            for t in tensors
        )
        return True, cast_ts, orig_dtypes, "ok"
    return False, tensors, orig_dtypes, "cuda_dtype_not_bf16"


def _restore_tensor_dtype(t: Any, orig_dtype: Any) -> Any:
    if orig_dtype is not None and t is not None and t.dtype != orig_dtype:
        return t.to(dtype=orig_dtype)
    return t


def _is_stream_capturing_device(device: Any) -> bool:
    if getattr(device, "type", None) != "cuda":
        return False
    try:
        from ariax_formers.torch.weight_cache import is_in_graph_capture

        if is_in_graph_capture():
            return True
    except Exception:
        pass
    try:
        torch = _require_torch()
        fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        if callable(fn):
            return bool(fn())
    except Exception:
        return False
    return False


def _is_torch_compiling() -> bool:
    try:
        torch = _require_torch()
        comp = getattr(torch, "compiler", None)
        is_comp = getattr(comp, "is_compiling", None)
        if callable(is_comp):
            return bool(is_comp())
    except Exception:
        return False
    return False


def _is_capturing_uncached(
    mod: Any,
    params: Any,
    *,
    device: Any,
    arch_id: int,
    precision_policy: str,
    model_kind: int,
    op_flags: int,
    cache: Any,
) -> tuple[bool, str]:
    """Return ``(blocked, reason)`` if graph capture or compile would miss the slab cache."""
    capturing = _is_stream_capturing_device(device)
    compiling = _is_torch_compiling()
    if not capturing and not compiling:
        return False, "ok"
    get_fn = getattr(cache, "get", None)
    if callable(get_fn):
        try:
            hit = get_fn(
                mod,
                params,
                device=device,
                arch_id=arch_id,
                precision_policy=precision_policy,
                model_kind=model_kind,
                op_flags=op_flags,
            )
            if hit is not None:
                return False, "ok"
        except Exception:
            pass
    return True, ("cuda_graph_capture_uncached" if capturing else "torch_compile_uncached")


_SWIGLU_CHUNK_RE = re.compile(
    r"\b([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*=\s*[^\n]*\.chunk\(\s*2\b"
)
_SWIGLU_SILU_RE = re.compile(r"\b(?:silu|swish)\s*\(\s*([A-Za-z_]\w*)\s*\)")


def _detect_swiglu_fused_order(tr: Any) -> str:
    """Return ``'gate_first'``, ``'value_first'``, or ``'ambiguous'`` for fused chunk-2 SwiGLU."""
    for target in (tr, _get_sub(tr, ("ffn",)), _get_sub(tr, ("swiglu",)), _get_sub(tr, ("activation",))):
        if target is None:
            continue
        explicit = getattr(target, "_swiglu_order", getattr(target, "swiglu_order", None))
        if explicit in ("gate_first", "value_first"):
            return str(explicit)
        if explicit == "lucidrains":
            return "value_first"
    for target in (_get_sub(tr, ("swiglu",)), _get_sub(tr, ("activation",)), _get_sub(tr, ("ffn",)), tr):
        if target is None:
            continue
        t_mod = str(getattr(type(target), "__module__", "") or "")
        t_name = str(type(target).__name__)
        if t_mod.startswith("boltzgen.") and t_name == "SwiGLU":
            return "value_first"
        fn = getattr(target, "forward", None)
        if fn is None:
            continue
        try:
            src = inspect.getsource(fn)
        except (OSError, TypeError):
            continue
        code = "\n".join(
            line.split("#", 1)[0]
            for line in src.splitlines()
            if not line.lstrip().startswith("#")
        )
        m_chunk = _SWIGLU_CHUNK_RE.search(code)
        if m_chunk is None:
            continue
        v1, v2 = m_chunk.group(1), m_chunk.group(2)
        silu_vars = set(_SWIGLU_SILU_RE.findall(code))
        hit1 = v1 in silu_vars
        hit2 = v2 in silu_vars
        if hit1 and not hit2:
            return "gate_first"
        if hit2 and not hit1:
            return "value_first"
        return "ambiguous"
    return "gate_first"


def _sub_has_qk_norm(sub: Any) -> bool:
    if sub is None:
        return False
    for target in (sub, getattr(sub, "mha", None), getattr(sub, "attention", None)):
        if target is None:
            continue
        if (
            bool(getattr(target, "use_qk_norm", False))
            or getattr(target, "q_norm", None) is not None
            or getattr(target, "k_norm", None) is not None
        ):
            return True
    return False


def _check_block_unsupported_flags(
    mod: Any,
    layers: Any,
    *,
    is_pairformer: bool = False,
) -> tuple[bool, str]:
    """Reject post_layer_norm, non-Identity post-norms, QK-norm, and no_update_s across ALL blocks."""
    import torch.nn as nn

    if bool(getattr(mod, "post_layer_norm", False)):
        return False, "post_layer_norm_unsupported"
    for blk in layers:
        if bool(getattr(blk, "post_layer_norm", False)):
            return False, "post_layer_norm_unsupported"
        s_pn = getattr(blk, "s_post_norm", None)
        if s_pn is not None and not isinstance(s_pn, nn.Identity):
            return False, "s_post_norm_not_identity"
        z_pn = getattr(blk, "z_post_norm", None)
        if z_pn is not None and not isinstance(z_pn, nn.Identity):
            return False, "z_post_norm_not_identity"
        if is_pairformer and bool(getattr(blk, "no_update_s", False)):
            return False, "no_update_s_unsupported"
        for attrs in (_TA_START_ATTRS, _TA_END_ATTRS, _APB_ATTRS, _PWA_ATTRS):
            if _sub_has_qk_norm(_get_blk_sub(blk, attrs)):
                return False, "qk_norm_unsupported"
    return True, "ok"


_BOLTZ2_PAIRFORMER_CONTRACT = CallContract(
    name="boltz2.PairformerModule.forward",
    accepted_params={
        "s": ("s",),
        "z": ("z",),
        "seq_mask": ("mask", "seq_mask"),
        "pair_mask": ("pair_mask",),
    },
    noop_params={
        "use_kernels": one_of(False, True, None),
        "chunk_size": any_value,
        "chunk_size_tri_attn": any_value,
        "use_cuequiv_mul": one_of(False, True, None),
        "use_cuequiv_attn": one_of(False, True, None),
        "use_triton_kernel": one_of(False, True, None),
        "inplace_safe": one_of(False, True, None),
    },
    default_only_params={
        "use_deepspeed_evo_attention": one_of(False, None),
        "use_lma": one_of(False, None),
        "use_flash_attn": one_of(False, None),
    },
    max_positional=6,
)

_BOLTZ2_PAIRFORMER_NOSEQ_CONTRACT = CallContract(
    name="boltz2.PairformerNoSeqModule.forward",
    accepted_params={
        "z": ("z",),
        "pair_mask": ("pair_mask",),
    },
    noop_params={
        "use_kernels": one_of(False, True, None),
        "chunk_size": any_value,
        "chunk_size_tri_attn": any_value,
        "use_cuequiv_mul": one_of(False, True, None),
        "use_cuequiv_attn": one_of(False, True, None),
        "use_triton_kernel": one_of(False, True, None),
        "inplace_safe": one_of(False, True, None),
    },
    default_only_params={
        "use_deepspeed_evo_attention": one_of(False, None),
        "use_lma": one_of(False, None),
        "use_flash_attn": one_of(False, None),
    },
    max_positional=4,
)

_BOLTZ2_MSA_DICT_CONTRACT = CallContract(
    name="boltz2.MSAModule.forward[dict]",
    accepted_params={
        "z": ("z",),
        "emb": ("emb",),
        "feats": ("feats",),
    },
    noop_params={
        "use_kernels": one_of(False, True, None),
        "chunk_size": any_value,
        "inplace_safe": one_of(False, True, None),
        "use_cuequiv_mul": one_of(False, True, None),
        "use_cuequiv_attn": one_of(False, True, None),
        "use_triton_kernel": one_of(False, True, None),
    },
    default_only_params={
        "use_deepspeed_evo_attention": one_of(False, None),
        "use_lma": one_of(False, None),
        "use_flash_attn": one_of(False, None),
    },
    max_positional=5,
)

_BOLTZ2_MSA_DIRECT_CONTRACT = CallContract(
    name="boltz2.MSAModule.forward[direct]",
    accepted_params={
        "z": ("z",),
        "m": ("m",),
        "msa_mask": ("msa_mask",),
        "pair_mask": ("pair_mask",),
    },
    noop_params={
        "use_kernels": one_of(False, True, None),
        "chunk_size": any_value,
        "inplace_safe": one_of(False, True, None),
    },
    default_only_params={
        "use_deepspeed_evo_attention": one_of(False, None),
        "use_lma": one_of(False, None),
        "use_flash_attn": one_of(False, None),
    },
    max_positional=4,
)

_DIFF_TRANSFORMER_CONTRACT = CallContract(
    name="DiffusionTransformer.forward",
    accepted_params={
        "a": ("a", "x"),
        "s_cond": ("s_cond", "s"),
        "z_bias": ("z_bias", "z", "pair_bias", "bias", "attention_biases"),
        "seq_mask": ("seq_mask", "mask", "si_mask"),
        "extra_attn_bias": ("extra_attn_bias", "structural_pair_attn_bias"),
    },
    noop_params={
        "inplace_safe": one_of(False, True, None),
        "chunk_size": any_value,
        "use_kernels": one_of(False, True, None),
        "use_cuequiv_attn": one_of(False, True, None),
        "enable_efficient_fusion": one_of(False, True, None),
    },
    default_only_params={
        "to_keys": None,
        "multiplicity": lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
        "model_cache": lambda v: v is None or isinstance(v, Mapping),
        "conditioning_cache": None,
        "pair_bias_cache": None,
        "n_queries": None,
        "n_keys": None,
        "n_query": None,
        "n_key": None,
        "_mask_trans": one_of(True, None),
        "use_uniform_bias": one_of(False, None),
        "use_deepspeed_evo_attention": one_of(False, None),
        "use_lma": one_of(False, None),
        "use_cross_attention": one_of(False, None),
    },
    max_positional=4,
)

_ATOM_TRANSFORMER_CONTRACT = CallContract(
    name="AtomTransformer.forward",
    accepted_params={
        "a": ("q", "a", "x", "q_l"),
        "s_cond": ("c", "s_cond", "s", "c_l"),
        "z_bias": ("p", "z_bias", "bias", "atom_pair_bias", "p_lm"),
        "atom_mask": ("mask", "atom_mask"),
        "to_keys": ("to_keys",),
    },
    noop_params={
        "inplace_safe": one_of(False, True, None),
        "chunk_size": any_value,
        "use_kernels": one_of(False, True, None),
        "use_cuequiv_attn": one_of(False, True, None),
        "use_cuequivariance_attention": one_of(False, True, None),
        "use_memory_efficient_kernel": one_of(False, True, None),
        "use_triton": one_of(False, True, None),
        "use_trifast": one_of(False, True, None),
        "triangle_attention": one_of("torch", "cuequivariance", "triattention", None),
        "enable_efficient_fusion": one_of(False, True, None),
        "n_queries": one_of(None, 32),
        "n_keys": one_of(None, 128),
        "n_query": one_of(None, 32),
        "n_key": one_of(None, 128),
    },
    default_only_params={
        "multiplicity": lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
        "model_cache": lambda v: v is None or isinstance(v, Mapping),
        "conditioning_cache": None,
        "use_deepspeed_evo_attention": one_of(False, None),
        "use_lma": one_of(False, None),
    },
    max_positional=5,
)


def _require_torch() -> Any:
    import torch
    return torch


def _get_sub(mod: Any, names: tuple[str, ...]) -> Any | None:
    import torch.nn as nn

    for n in names:
        sub = getattr(mod, n, None)
        if isinstance(sub, nn.Module):
            return sub
    return None


def _get_blk_sub(
    blk: Any,
    names: tuple[str, ...],
    nested_containers: tuple[str, ...] = ("msa_stack", "pair_stack", "pairformer_layer"),
) -> Any | None:
    sub = _get_sub(blk, names)
    if sub is not None:
        return sub
    for cname in nested_containers:
        container = _get_sub(blk, (cname,))
        if container is not None:
            sub = _get_sub(container, names)
            if sub is not None:
                return sub
    return None


def _unwrap_trimul_engine(tm: Any) -> Any:
    import torch.nn as nn

    inner = getattr(tm, "_engine", None)
    if isinstance(inner, nn.Module):
        return inner
    return tm


def _get_layers(mod: Any) -> Any | None:
    import torch.nn as nn

    for attr in _LAYER_LIST_ATTRS:
        sub = getattr(mod, attr, None)
        if isinstance(sub, nn.ModuleList) and len(sub) > 0:
            return sub
    return None


def _get_linear(mod: Any, names: tuple[str, ...]) -> Any | None:
    import torch.nn as nn

    for n in names:
        sub = getattr(mod, n, None)
        if isinstance(sub, nn.Linear):
            return sub
    return None


def _get_norm(mod: Any, names: tuple[str, ...]) -> Any | None:
    import torch.nn as nn

    for n in names:
        sub = getattr(mod, n, None)
        if isinstance(sub, nn.Module) and hasattr(sub, "weight"):
            return sub
    return None


def _put_linear(dst: dict[str, torch.Tensor], key: str, lin: nn.Linear | None) -> None:
    if lin is None:
        return
    dst[f"{key}.w"] = lin.weight
    if lin.bias is not None:
        dst[f"{key}.b"] = lin.bias


def _is_verified_layernorm(norm: Any) -> bool:
    import torch.nn as nn

    if not isinstance(norm, nn.LayerNorm):
        return False
    rms_cls = getattr(nn, "RMSNorm", None)
    if rms_cls is not None and isinstance(norm, rms_cls):
        return False
    return "rmsnorm" not in type(norm).__name__.lower()


def _put_norm(
    dst: dict[str, Any],
    key: str,
    norm: Any | None,
    *,
    synthesize_unit_weight: bool = False,
    fallback_dim: int = 0,
    fallback_device: Any = None,
) -> None:
    if norm is None:
        return
    torch = _require_torch()
    w = getattr(norm, "weight", None)
    b = getattr(norm, "bias", None)
    if isinstance(w, torch.Tensor):
        dst[f"{key}.w"] = w
    elif synthesize_unit_weight and w is None and _is_verified_layernorm(norm):
        ns = getattr(norm, "normalized_shape", None)
        dim = int(ns[-1]) if (ns and int(ns[-1]) > 0) else int(fallback_dim)
        if dim > 0:
            dev = b.device if isinstance(b, torch.Tensor) else fallback_device
            dst[f"{key}.w"] = torch.ones((dim,), dtype=torch.float32, device=dev)
    if isinstance(b, torch.Tensor):
        dst[f"{key}.b"] = b


def _extract_trimul(dst: dict[str, torch.Tensor], prefix: str, tm: nn.Module) -> None:
    tm = _unwrap_trimul_engine(tm)
    _put_norm(dst, f"{prefix}.ln_in", _get_norm(tm, ("norm_in", "layer_norm_in", "ln_in", "norm_start")))
    _put_norm(dst, f"{prefix}.ln_out", _get_norm(tm, ("norm_out", "layer_norm_out", "ln_out", "norm_mix")))
    bundle = _get_linear(tm, ("proj_bundle",))
    if bundle is not None:
        # Verified ESMFold2 TriangleMultiplicativeBlock layout: [left_p; right_p; left_g; right_g].
        w_pa, w_pb, w_ga, w_gb = bundle.weight.chunk(4, dim=0)
        dst[f"{prefix}.pa.w"], dst[f"{prefix}.pb.w"] = w_pa, w_pb
        dst[f"{prefix}.ga.w"], dst[f"{prefix}.gb.w"] = w_ga, w_gb
        if bundle.bias is not None:
            b_pa, b_pb, b_ga, b_gb = bundle.bias.chunk(4, dim=0)
            dst[f"{prefix}.pa.b"], dst[f"{prefix}.pb.b"] = b_pa, b_pb
            dst[f"{prefix}.ga.b"], dst[f"{prefix}.gb.b"] = b_ga, b_gb
    else:
        pa = _get_linear(tm, ("proj_a_in", "linear_a_p", "a_proj", "pa"))
        pb = _get_linear(tm, ("proj_b_in", "linear_b_p", "b_proj", "pb"))
        ga = _get_linear(tm, ("proj_a_gate", "linear_a_g", "a_gate", "ga"))
        gb = _get_linear(tm, ("proj_b_gate", "linear_b_g", "b_gate", "gb"))
        if pa is None or pb is None:
            p_in = _get_linear(tm, ("proj_p", "p_in", "linear_ab_p"))
            if p_in is not None:
                wa, wb = p_in.weight.chunk(2, dim=0)
                dst[f"{prefix}.pa.w"], dst[f"{prefix}.pb.w"] = wa, wb
                if p_in.bias is not None:
                    ba, bb = p_in.bias.chunk(2, dim=0)
                    dst[f"{prefix}.pa.b"], dst[f"{prefix}.pb.b"] = ba, bb
        else:
            _put_linear(dst, f"{prefix}.pa", pa)
            _put_linear(dst, f"{prefix}.pb", pb)
        if ga is None or gb is None:
            g_in = _get_linear(tm, ("proj_g", "g_in", "linear_ab_g"))
            if g_in is not None:
                wa, wb = g_in.weight.chunk(2, dim=0)
                dst[f"{prefix}.ga.w"], dst[f"{prefix}.gb.w"] = wa, wb
                if g_in.bias is not None:
                    ba, bb = g_in.bias.chunk(2, dim=0)
                    dst[f"{prefix}.ga.b"], dst[f"{prefix}.gb.b"] = ba, bb
        else:
            _put_linear(dst, f"{prefix}.ga", ga)
            _put_linear(dst, f"{prefix}.gb", gb)
    _put_linear(dst, f"{prefix}.o", _get_linear(tm, ("proj_out", "linear_z", "proj_emit", "p_out", "o")))
    _put_linear(dst, f"{prefix}.go", _get_linear(tm, ("proj_out_gate", "linear_g", "proj_gate", "g_out", "go")))


def _get_linear_with_sub(mod: Any, names: tuple[str, ...], sub_attrs: tuple[str, ...] = ()) -> Any | None:
    lin = _get_linear(mod, names)
    if lin is not None:
        return lin
    for s_attr in sub_attrs:
        sub = _get_sub(mod, (s_attr,))
        if sub is not None:
            lin = _get_linear(sub, names)
            if lin is not None:
                return lin
    return None


def _extract_triattn(dst: dict[str, torch.Tensor], prefix: str, ta: nn.Module) -> None:
    _put_norm(dst, f"{prefix}.ln", _get_norm(ta, ("layer_norm", "norm", "ln")))
    _put_linear(dst, f"{prefix}.q", _get_linear_with_sub(ta, ("linear_q", "proj_q", "q"), ("mha",)))
    _put_linear(dst, f"{prefix}.k", _get_linear_with_sub(ta, ("linear_k", "proj_k", "k"), ("mha",)))
    _put_linear(dst, f"{prefix}.v", _get_linear_with_sub(ta, ("linear_v", "proj_v", "v"), ("mha",)))
    _put_linear(dst, f"{prefix}.g", _get_linear_with_sub(ta, ("linear_g", "proj_g", "g"), ("mha",)))
    _put_linear(dst, f"{prefix}.b", _get_linear(ta, ("linear_b", "proj_z", "b", "linear", "linear_z")))
    _put_linear(dst, f"{prefix}.o", _get_linear_with_sub(ta, ("linear_o", "proj_o", "o"), ("mha",)))


def _disambiguate_swiglu_triple(l1: Any, l2: Any, l3: Any) -> tuple[Any, Any, Any]:
    """Return ``(gate_a, val_b, down_o)`` from three linear layers using shape layout."""
    # Standard OpenFold3 / SwiGLU (linear_1=gate, linear_2=value, linear_3=down).
    if (
        int(l1.in_features) == int(l2.in_features) == int(l3.out_features)
        and int(l1.out_features) == int(l2.out_features) == int(l3.in_features)
    ):
        return l1, l2, l3
    # Llama convention (w1=gate, w3=value, w2=down).
    if (
        int(l1.in_features) == int(l3.in_features) == int(l2.out_features)
        and int(l1.out_features) == int(l3.out_features) == int(l2.in_features)
    ):
        return l1, l3, l2
    return l1, l2, l3


def _resolve_transition_linears(tr: nn.Module) -> tuple[str, dict[str, Any]] | None:
    """Classify a transition module into ``swiglu_3``, ``swiglu_fused``, or ``relu_2``.

    Explicitly checks 3-linear SwiGLU layouts (including Protenix
    ``linear_no_bias_a/b/`` and OpenFold3 ``linear_1/linear_2/linear_3``) and
    fused chunk-2 SwiGLU (including Boltz-2 ``fc1/fc2``) BEFORE falling back to
    2-layer ReLU (``w1/w2`` or ``linear_1/linear_2``).
    """
    # 1. Nested upstream SwiGLU blocks:
    #    - ESMFold2: pair_transition.ffn.{w12 (chunk 2), w3}
    #    - OpenFold3: transition.swiglu.{linear_a, linear_b} + linear_out
    ffn = _get_sub(tr, ("ffn",))
    if ffn is not None:
        w12 = _get_linear(ffn, ("w12", "fc12", "proj_ab", "fc_in", "w_in"))
        w3 = _get_linear(ffn, ("w3", "w_out", "linear_out", "fc3", "o"))
        if (
            w12 is not None
            and w3 is not None
            and int(w12.out_features) == 2 * int(w3.in_features)
            and int(w12.in_features) == int(w3.out_features)
        ):
            return "swiglu_fused", {"fused": w12, "o": w3}
    swiglu_sub = _get_sub(tr, ("swiglu",))
    if swiglu_sub is not None:
        sa = _get_linear(swiglu_sub, ("linear_a", "w_a", "proj_a", "a", "linear_no_bias_a"))
        sb = _get_linear(swiglu_sub, ("linear_b", "w_b", "proj_b", "b", "linear_no_bias_b"))
        so = _get_linear_with_sub(tr, ("linear_out", "linear_o", "w_out", "proj_out", "o", "linear_no_bias"), ("swiglu",))
        if sa is not None and sb is not None and so is not None:
            return "swiglu_3", {"a": sa, "b": sb, "o": so}

    # 2. Named 3-linear SwiGLU layouts (unambiguous gate/value/down roles).
    wa = _get_linear(tr, ("linear_no_bias_a", "linear_nobias_a1", "w_a", "linear_a", "proj_a", "a"))
    wb = _get_linear(tr, ("linear_no_bias_b", "linear_nobias_a2", "w_b", "linear_b", "proj_b", "b"))
    wo = _get_linear(tr, ("linear_no_bias", "linear_nobias_b", "w_out", "linear_o", "proj_out", "o", "fc3", "linear_3", "w3"))
    if wa is not None and wb is not None and wo is not None and wa is not wb and wb is not wo and wa is not wo:
        return "swiglu_3", {"a": wa, "b": wb, "o": wo}

    # 2. Indexed 3-linear SwiGLU layouts (must run BEFORE 2-layer ReLU fallback!).
    for n1, n2, n3 in (
        ("linear_1", "linear_2", "linear_3"),
        ("fc1", "fc2", "fc3"),
        ("w1", "w2", "w3"),
    ):
        l1 = _get_linear(tr, (n1,))
        l2 = _get_linear(tr, (n2,))
        l3 = _get_linear(tr, (n3,))
        if l1 is not None and l2 is not None and l3 is not None:
            ga, vb, dn = _disambiguate_swiglu_triple(l1, l2, l3)
            return "swiglu_3", {"a": ga, "b": vb, "o": dn}

    # 3. Fused 2-linear chunk-2 SwiGLU (including Boltz-2 fc1 -> 2*H, fc2 -> H and ProMera2 fc12).
    for fused_names, out_names in (
        (("proj_ab", "fc_in", "w_in", "fc12"), ("fc3", "w_out", "linear_o", "proj_out", "o", "fc2", "w2", "linear_2")),
        (("fc1", "w1", "linear_1"), ("fc2", "w2", "linear_2", "fc3", "w_out", "linear_o", "proj_out", "o")),
    ):
        fused = _get_linear(tr, fused_names)
        out = _get_linear(tr, out_names)
        if (
            fused is not None
            and out is not None
            and fused is not out
            and int(fused.out_features) == 2 * int(out.in_features)
            and int(fused.in_features) == int(out.out_features)
        ):
            return "swiglu_fused", {"fused": fused, "o": out}

    # 4. 2-layer ReLU fallback (only when NO 3rd linear / fused chunk-2 SwiGLU exists).
    w1 = _get_linear(tr, ("w1", "linear_1"))
    w2 = _get_linear(tr, ("w2", "linear_2"))
    if w1 is not None and w2 is not None and int(w1.out_features) == int(w2.in_features):
        return "relu_2", {"w1": w1, "w2": w2}
    return None


def _transition_hidden_dim(tr: nn.Module) -> int | None:
    resolved = _resolve_transition_linears(tr)
    if resolved is None:
        return None
    kind, parts = resolved
    if kind == "swiglu_3":
        return int(parts["a"].out_features)
    if kind == "swiglu_fused":
        return int(parts["fused"].out_features) // 2
    return int(parts["w1"].out_features)


def _is_swiglu_transition(tr: nn.Module) -> bool:
    resolved = _resolve_transition_linears(tr)
    if resolved is None or resolved[0] not in ("swiglu_3", "swiglu_fused"):
        return False
    if resolved[0] == "swiglu_fused" and _detect_swiglu_fused_order(tr) == "ambiguous":
        return False
    return True


def _extract_transition(dst: dict[str, torch.Tensor], prefix: str, tr: nn.Module) -> bool:
    _put_norm(dst, f"{prefix}.ln", _get_norm(tr, ("norm", "layer_norm", "ln", "layernorm1", "layer_norm_1", "norm1")))
    resolved = _resolve_transition_linears(tr)
    if resolved is None:
        raise ValueError(f"Unsupported transition module layout: {type(tr).__name__}")
    kind, parts = resolved
    if kind == "swiglu_3":
        _put_linear(dst, f"{prefix}.a", parts["a"])
        _put_linear(dst, f"{prefix}.b", parts["b"])
        _put_linear(dst, f"{prefix}.o", parts["o"])
        return True
    if kind == "swiglu_fused":
        order = _detect_swiglu_fused_order(tr)
        if order == "ambiguous":
            raise ValueError(f"Ambiguous fused SwiGLU chunk order on {type(tr).__name__}")
        fused = parts["fused"]
        w1, w2 = fused.weight.chunk(2, dim=0)
        if order == "value_first":
            dst[f"{prefix}.a.w"], dst[f"{prefix}.b.w"] = w2, w1
        else:
            dst[f"{prefix}.a.w"], dst[f"{prefix}.b.w"] = w1, w2
        if fused.bias is not None:
            b1, b2 = fused.bias.chunk(2, dim=0)
            if order == "value_first":
                dst[f"{prefix}.a.b"], dst[f"{prefix}.b.b"] = b2, b1
            else:
                dst[f"{prefix}.a.b"], dst[f"{prefix}.b.b"] = b1, b2
        _put_linear(dst, f"{prefix}.o", parts["o"])
        return True
    _put_linear(dst, f"{prefix}.w1", parts["w1"])
    _put_linear(dst, f"{prefix}.w2", parts["w2"])
    return False


def _get_apb_z_norm_and_linear(
    apb: Any,
    names: tuple[str, ...] = ("proj_z", "linear_z", "linear_nobias_z", "z"),
) -> tuple[Any | None, Any | None]:
    """Extract ``(norm_z, lin_z)`` handling Boltz-2 ``nn.Sequential(LayerNorm, Linear, ...)``."""
    import torch.nn as nn

    lin = _get_linear(apb, names)
    norm = _get_norm(apb, ("norm_z", "layer_norm_z", "ln_z", "layernorm_z"))
    if lin is not None:
        return norm, lin
    for n in names:
        sub = getattr(apb, n, None)
        if isinstance(sub, nn.Sequential):
            seq_norm = norm
            seq_lin = None
            for child in sub:
                if seq_norm is None and isinstance(child, nn.Module) and hasattr(child, "weight") and not isinstance(child, nn.Linear):
                    seq_norm = child
                elif seq_lin is None and isinstance(child, nn.Linear):
                    seq_lin = child
            if seq_lin is not None:
                return seq_norm, seq_lin
    return norm, None


def _extract_apb(dst: dict[str, torch.Tensor], prefix: str, apb: nn.Module, *, blk: Any | None = None) -> None:
    ln_s = _get_norm(apb, ("norm_s", "layer_norm_s", "ln_s", "layernorm_a", "layer_norm_a", "norm"))
    if ln_s is None and blk is not None:
        ln_s = _get_norm(blk, ("pre_norm_s",))
    ln_z, lin_z = _get_apb_z_norm_and_linear(apb)
    _put_norm(dst, f"{prefix}.ln_s", ln_s)
    _put_norm(dst, f"{prefix}.ln_z", ln_z)
    _put_linear(dst, f"{prefix}.q", _get_linear_with_sub(apb, ("proj_q", "linear_q", "q"), ("attention", "mha")))
    _put_linear(dst, f"{prefix}.k", _get_linear_with_sub(apb, ("proj_k", "linear_k", "k"), ("attention", "mha")))
    _put_linear(dst, f"{prefix}.v", _get_linear_with_sub(apb, ("proj_v", "linear_v", "v"), ("attention", "mha")))
    _put_linear(dst, f"{prefix}.g", _get_linear_with_sub(apb, ("proj_g", "linear_g", "g"), ("attention", "mha")))
    _put_linear(dst, f"{prefix}.z", lin_z)
    _put_linear(dst, f"{prefix}.o", _get_linear_with_sub(apb, ("proj_o", "linear_o", "o"), ("attention", "mha")))


def _extract_opm(dst: dict[str, torch.Tensor], prefix: str, opm: nn.Module) -> None:
    _put_norm(dst, f"{prefix}.ln", _get_norm(opm, ("norm", "layer_norm", "ln")))
    _put_linear(dst, f"{prefix}.a", _get_linear(opm, ("proj_a", "linear_a", "linear_1", "a")))
    _put_linear(dst, f"{prefix}.b", _get_linear(opm, ("proj_b", "linear_b", "linear_2", "b")))
    _put_linear(dst, f"{prefix}.o", _get_linear(opm, ("proj_o", "linear_o", "linear_out", "o")))


def _extract_pwa(dst: dict[str, torch.Tensor], prefix: str, pwa: nn.Module) -> None:
    _put_norm(dst, f"{prefix}.ln_m", _get_norm(pwa, ("norm_m", "layer_norm_m", "ln_m", "layernorm_m")))
    _put_norm(dst, f"{prefix}.ln_z", _get_norm(pwa, ("norm_z", "layer_norm_z", "ln_z", "layernorm_z")))
    _put_linear(dst, f"{prefix}.b", _get_linear(pwa, ("proj_z", "linear_b", "linear_no_bias_z", "b")))
    _put_linear(dst, f"{prefix}.v", _get_linear(pwa, ("proj_v", "proj_m", "linear_v", "linear_no_bias_mv", "v")))
    _put_linear(dst, f"{prefix}.g", _get_linear(pwa, ("proj_g", "linear_g", "linear_no_bias_mg", "g")))
    _put_linear(dst, f"{prefix}.o", _get_linear(pwa, ("proj_o", "linear_o", "linear_no_bias_out", "o")))


def _infer_heads(mod: nn.Module, total_dim: int, default_h: int) -> tuple[int, int]:
    for attr in ("num_heads", "n_heads", "no_heads", "h"):
        val = getattr(mod, attr, None)
        if isinstance(val, int) and val > 0 and total_dim % val == 0:
            return val, total_dim // val
    if total_dim % default_h == 0:
        return default_h, total_dim // default_h
    return 1, total_dim


def clear_boltz2_workspaces() -> int:
    """Release cached per-stream cuBLAS workspaces for Boltz-2."""
    with _WS_LOCK:
        removed = len(_WS_CACHE)
        _WS_CACHE.clear()
        return removed


def _register_ws_clear_hook() -> None:
    global _WS_CLEAR_HOOK_REGISTERED
    if _WS_CLEAR_HOOK_REGISTERED:
        return
    try:
        from ariax_formers.torch import diffusion_graph as _dg

        reg = getattr(_dg, "register_graph_clear_hook", None)
        if callable(reg):
            reg(clear_boltz2_workspaces)
            _WS_CLEAR_HOOK_REGISTERED = True
    except Exception:
        pass


def _get_workspace(device: Any) -> Any:
    torch = _require_torch()
    from ariax_formers.torch.graphs import DEFAULT_CUBLAS_WS_BYTES, allocate_cublas_workspace

    _register_ws_clear_hook()
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        dev_idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
        stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream)
        key: tuple[Any, ...] = (dev_idx, stream_id)
        nbytes = DEFAULT_CUBLAS_WS_BYTES
    else:
        key = (str(dev), 0)
        nbytes = 256
    with _WS_LOCK:
        ws = _WS_CACHE.get(key)
        if ws is None or ws.device != dev:
            ws = allocate_cublas_workspace(dev, nbytes=nbytes)
            _WS_CACHE[key] = ws
        return ws


_MASK_PROV_LOCK = threading.Lock()
_MASK_PROV_MAX_ENTRIES = 1024
_MASK_PROV_CACHE: OrderedDict[tuple[Any, ...], tuple[str, Any]] = OrderedDict()
_MASK_PROV_STATS: dict[str, int] = {
    "hits": 0,
    "misses": 0,
    "skips_capture": 0,
    "scans": 0,
}


def clear_mask_provenance_cache() -> None:
    """Clear the bounded LRU mask provenance cache and reset hit/miss counters."""
    with _MASK_PROV_LOCK:
        _MASK_PROV_CACHE.clear()
        for k in _MASK_PROV_STATS:
            _MASK_PROV_STATS[k] = 0


def get_mask_provenance_cache_stats() -> dict[str, int]:
    """Return a snapshot of mask provenance cache counters."""
    with _MASK_PROV_LOCK:
        out = dict(_MASK_PROV_STATS)
        out["size"] = len(_MASK_PROV_CACHE)
        return out


def _is_tensor_stream_capturing(t: Any) -> bool:
    dev = getattr(t, "device", None)
    if dev is None or getattr(dev, "type", None) != "cuda":
        return False
    try:
        import torch

        fn = getattr(torch.cuda, "is_current_stream_capturing", None)
        if callable(fn):
            return bool(fn())
    except Exception:
        return False
    return False


def _mask_tensor_version_token(t: Any) -> int | None:
    is_inf = False
    is_inf_fn = getattr(t, "is_inference", None)
    if callable(is_inf_fn):
        try:
            is_inf = bool(is_inf_fn())
        except RuntimeError:
            is_inf = True
    if is_inf:
        return None
    try:
        ver = int(t._version)
    except Exception:
        return None
    return ver if ver >= 0 else None


def _mask_tensor_ref(t: Any) -> Any:
    try:
        return weakref.ref(t)
    except TypeError:
        return None


def _bind_separable_mask_tag(pair_mask: Any, seq_mask: Any) -> None:
    """Tag *pair_mask* as separable and bind provenance to originating *seq_mask* + versions."""
    pair_mask._afm_mask_kind = "separable_padded"  # type: ignore[attr-defined]
    pair_mask._afm_mask_seq_ref = _mask_tensor_ref(seq_mask)  # type: ignore[attr-defined]
    pair_mask._afm_mask_seq_version = _mask_tensor_version_token(seq_mask)  # type: ignore[attr-defined]
    pair_mask._afm_mask_pair_version = _mask_tensor_version_token(pair_mask)  # type: ignore[attr-defined]


def _is_separable_tag_bound_to(pair_mask: Any, seq_mask: Any) -> bool:
    """Return True iff *pair_mask*'s separable tag is validly bound to *seq_mask* and its version."""
    if seq_mask is None:
        return False
    seq_ref = getattr(pair_mask, "_afm_mask_seq_ref", None)
    seq_ver = getattr(pair_mask, "_afm_mask_seq_version", None)
    if seq_ref is None or seq_ver is None or int(seq_ver) < 0:
        return False
    cur_seq_ver = _mask_tensor_version_token(seq_mask)
    if cur_seq_ver is None or cur_seq_ver != int(seq_ver):
        return False
    pair_ver = getattr(pair_mask, "_afm_mask_pair_version", None)
    if pair_ver is not None:
        cur_pair_ver = _mask_tensor_version_token(pair_mask)
        if cur_pair_ver is None or cur_pair_ver != int(pair_ver):
            return False
    try:
        return seq_ref() is seq_mask
    except TypeError:
        return False


def _mask_tensor_to_bool(t: Any) -> Any:
    import torch

    if t.dtype == torch.bool:
        return t
    if t.is_floating_point():
        return t > 0.5
    return t == 1


def _mask_tensor_to_binary_bool(t: Any) -> Any | None:
    """Return a bool mask iff every element of *t* is strictly binary ``{0, 1}``."""
    import torch

    if t.dtype == torch.bool:
        return t
    if t.is_floating_point():
        is_bin = bool(((t == 0.0) | (t == 1.0)).all().item())
        return (t == 1.0) if is_bin else None
    is_bin = bool(((t == 0) | (t == 1)).all().item())
    return (t == 1) if is_bin else None


def _mask_binding_token(t: Any) -> tuple[int, int, int] | None:
    ver = _mask_tensor_version_token(t)
    if ver is None or ver < 0:
        return None
    try:
        ptr = int(t.data_ptr())
    except Exception:
        return None
    return (id(t), ptr, ver)


def _tag_all_valid_mask(t: Any) -> Any:
    """Attach an ``'all_valid'`` provenance tag bound to ``(id, data_ptr, _version)``."""
    t._afm_mask_kind = "all_valid"  # type: ignore[attr-defined]
    t._afm_mask_binding = _mask_binding_token(t)  # type: ignore[attr-defined]
    return t


def _get_bound_mask_tag(t: Any) -> str | None:
    """Return normalized ``_afm_mask_kind`` tag if its tensor binding is still valid."""
    tag = _normalize_mask_tag(getattr(t, "_afm_mask_kind", None))
    if tag is None:
        return None
    if tag == "all_valid":
        binding = getattr(t, "_afm_mask_binding", None)
        cur_tok = _mask_binding_token(t)
        if binding is not None:
            return "all_valid" if (cur_tok is not None and cur_tok == binding) else None
        # Unbound raw tag: trust only on unmutated version-0 tensors (never after in-place edits).
        if cur_tok is None or cur_tok[2] != 0:
            return None
    return tag


def _mask_key_tuple(t: Any) -> tuple[Any, ...] | None:
    ver = _mask_tensor_version_token(t)
    if ver is None or ver < 0:
        return None
    return (
        int(t.data_ptr()),
        ver,
        tuple(int(d) for d in t.shape),
        tuple(int(s) for s in t.stride()),
        str(t.dtype),
        str(t.device),
    )


def _normalize_mask_tag(tag: Any) -> str | None:
    if not isinstance(tag, str):
        return None
    if tag == "separable":
        return "separable_padded"
    return tag


def _classify_single_mask_all_valid(t: Any) -> str | None:
    """Classify a single mask tensor as ``'all_valid'``, ``'opaque'``, or ``'non_binary'``."""
    tag = _get_bound_mask_tag(t)
    if tag is not None:
        return tag
    # Check CUDA graph capture BEFORE any data-dependent cache lookup.
    if _is_tensor_stream_capturing(t):
        with _MASK_PROV_LOCK:
            _MASK_PROV_STATS["skips_capture"] += 1
        return None
    key_t = _mask_key_tuple(t)
    if key_t is None:
        return None
    key = ("single", key_t)
    with _MASK_PROV_LOCK:
        cached = _MASK_PROV_CACHE.get(key)
        if cached is not None:
            kind_c, ref_c = cached
            if ref_c is not None and ref_c() is t:
                _MASK_PROV_CACHE.move_to_end(key)
                _MASK_PROV_STATS["hits"] += 1
                return kind_c
            _MASK_PROV_CACHE.pop(key, None)
    with _MASK_PROV_LOCK:
        _MASK_PROV_STATS["misses"] += 1
        _MASK_PROV_STATS["scans"] += 1
    try:
        t_bool = _mask_tensor_to_binary_bool(t)
        if t_bool is None:
            res = "non_binary"
        else:
            res = "all_valid" if bool(t_bool.all().item()) else "opaque"
    except Exception:
        return None
    ref_obj = _mask_tensor_ref(t)
    if ref_obj is not None:
        with _MASK_PROV_LOCK:
            _MASK_PROV_CACHE[key] = (res, ref_obj)
            _MASK_PROV_CACHE.move_to_end(key)
            while len(_MASK_PROV_CACHE) > _MASK_PROV_MAX_ENTRIES:
                _MASK_PROV_CACHE.popitem(last=False)
    return res


def classify_pair_mask_provenance(
    pair_mask: Any,
    seq_mask: Any = None,
) -> str | None:
    """Classify *pair_mask* (optionally paired with *seq_mask*) into provenance kind.

    Returns ``"all_valid"``, ``"separable_padded"``, ``"separable_2d"``,
    ``"opaque"``, ``"non_binary"``, or ``None`` (when skipped inside CUDA graph
    capture or on unclassifiable/versionless tensors).
    """
    import torch

    if pair_mask is None:
        return "all_valid"
    tag = _get_bound_mask_tag(pair_mask)
    if tag == "all_valid":
        return "all_valid"
    if tag == "opaque":
        return "opaque"
    if tag == "non_binary":
        return "non_binary"
    if tag == "separable_padded" and _is_separable_tag_bound_to(pair_mask, seq_mask):
        return "separable_padded"
    if not isinstance(pair_mask, torch.Tensor) or pair_mask.numel() == 0:
        return None
    # Check CUDA graph capture BEFORE any data-dependent cache lookup.
    if _is_tensor_stream_capturing(pair_mask) or (
        seq_mask is not None and _is_tensor_stream_capturing(seq_mask)
    ):
        with _MASK_PROV_LOCK:
            _MASK_PROV_STATS["skips_capture"] += 1
        return None
    pm_key = _mask_key_tuple(pair_mask)
    if pm_key is None:
        return None
    sm_key: tuple[Any, ...] | None = None
    sm_ref: Any = None
    if seq_mask is not None and isinstance(seq_mask, torch.Tensor) and seq_mask.numel() > 0:
        sm_key = _mask_key_tuple(seq_mask)
        if sm_key is None:
            return None
        sm_ref = _mask_tensor_ref(seq_mask)
        if sm_ref is None:
            return None
    cache_key = ("pair", pm_key, sm_key)
    with _MASK_PROV_LOCK:
        cached = _MASK_PROV_CACHE.get(cache_key)
        if cached is not None:
            kind_c, refs_c = cached
            pm_r, sm_r = refs_c
            pm_ok = pm_r is not None and pm_r() is pair_mask
            sm_ok = (sm_r is None) if sm_key is None else (sm_r is not None and sm_r() is seq_mask)
            if pm_ok and sm_ok:
                _MASK_PROV_CACHE.move_to_end(cache_key)
                _MASK_PROV_STATS["hits"] += 1
                return kind_c
            _MASK_PROV_CACHE.pop(cache_key, None)

    with _MASK_PROV_LOCK:
        _MASK_PROV_STATS["misses"] += 1
        _MASK_PROV_STATS["scans"] += 1
    try:
        p_bool = _mask_tensor_to_binary_bool(pair_mask)
        if p_bool is None:
            res = "non_binary"
        elif bool(p_bool.all().item()):
            res = "all_valid"
        elif (
            seq_mask is not None
            and isinstance(seq_mask, torch.Tensor)
            and seq_mask.numel() > 0
            and p_bool.ndim >= 2
            and seq_mask.ndim == p_bool.ndim - 1
            and tuple(int(d) for d in seq_mask.shape[:-1]) == tuple(int(d) for d in p_bool.shape[:-2])
            and int(seq_mask.shape[-1]) == int(p_bool.shape[-1])
            and int(p_bool.shape[-2]) == int(p_bool.shape[-1])
        ):
            s_bool = _mask_tensor_to_binary_bool(seq_mask)
            if s_bool is None:
                res = "non_binary"
            else:
                expected = s_bool.unsqueeze(-1) & s_bool.unsqueeze(-2)
                res = "separable_padded" if bool((p_bool == expected).all().item()) else "opaque"
        elif (
            seq_mask is None
            and p_bool.ndim >= 2
            and int(p_bool.shape[-2]) == int(p_bool.shape[-1])
        ):
            d_bool = p_bool.diagonal(dim1=-2, dim2=-1)
            expected = d_bool.unsqueeze(-1) & d_bool.unsqueeze(-2)
            res = "separable_2d" if bool((p_bool == expected).all().item()) else "opaque"
        else:
            res = "opaque"
    except Exception:
        return None

    pm_ref = _mask_tensor_ref(pair_mask)
    if pm_ref is not None and (sm_key is None or sm_ref is not None):
        with _MASK_PROV_LOCK:
            _MASK_PROV_CACHE[cache_key] = (res, (pm_ref, sm_ref))
            _MASK_PROV_CACHE.move_to_end(cache_key)
            while len(_MASK_PROV_CACHE) > _MASK_PROV_MAX_ENTRIES:
                _MASK_PROV_CACHE.popitem(last=False)
    return res


def _is_pair_mask_supported_for_native(mask_class: str) -> bool:
    """Return True iff *mask_class* is safe for native Pairformer dispatch."""
    return mask_class in ("all_valid", "separable_padded", "separable_2d")


def _is_combined_all_valid_mask_flags(mask_flags: int, mask_class: str) -> bool:
    """Return True iff pair, seq, and MSA masks are ALL proven all-valid."""
    from ariax_formers.torch.ops import OpFlag

    if mask_class != "all_valid":
        return False
    bit_all_valid = int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17))
    return bool(mask_flags & bit_all_valid)


def _has_fully_masked_attention_row(pair_mask: Any, seq_mask: Any = None) -> bool:
    """Return True if any attention key row is fully masked (or cannot be scanned)."""
    if _is_tensor_stream_capturing(pair_mask) or (
        seq_mask is not None and _is_tensor_stream_capturing(seq_mask)
    ):
        return True
    try:
        pm_b = _mask_tensor_to_binary_bool(pair_mask)
        if pm_b is None or not bool(pm_b.any(dim=-1).all().item()):
            return True
        if seq_mask is not None:
            sm_b = _mask_tensor_to_binary_bool(seq_mask)
            if sm_b is None or not bool(sm_b.any(dim=-1).all().item()):
                return True
        return False
    except Exception:
        return True


def _scan_single_mask_uncached(t: Any) -> str | None:
    if _is_tensor_stream_capturing(t):
        return None
    try:
        t_bool = _mask_tensor_to_binary_bool(t)
        if t_bool is None:
            return "non_binary"
        return "all_valid" if bool(t_bool.all().item()) else "opaque"
    except Exception:
        return None


def _scan_pair_mask_uncached(pair_mask: Any, seq_mask: Any = None) -> str | None:
    import torch

    if not isinstance(pair_mask, torch.Tensor) or pair_mask.numel() == 0:
        return None
    if _is_tensor_stream_capturing(pair_mask) or (
        seq_mask is not None and _is_tensor_stream_capturing(seq_mask)
    ):
        return None
    try:
        p_bool = _mask_tensor_to_binary_bool(pair_mask)
        if p_bool is None:
            return "non_binary"
        if bool(p_bool.all().item()):
            return "all_valid"
        if (
            seq_mask is not None
            and isinstance(seq_mask, torch.Tensor)
            and seq_mask.numel() > 0
            and p_bool.ndim >= 2
            and seq_mask.ndim == p_bool.ndim - 1
            and tuple(int(d) for d in seq_mask.shape[:-1]) == tuple(int(d) for d in p_bool.shape[:-2])
            and int(seq_mask.shape[-1]) == int(p_bool.shape[-1])
            and int(p_bool.shape[-2]) == int(p_bool.shape[-1])
        ):
            s_bool = _mask_tensor_to_binary_bool(seq_mask)
            if s_bool is None:
                return "non_binary"
            expected = s_bool.unsqueeze(-1) & s_bool.unsqueeze(-2)
            return "separable_padded" if bool((p_bool == expected).all().item()) else "opaque"
        if (
            seq_mask is None
            and p_bool.ndim >= 2
            and int(p_bool.shape[-2]) == int(p_bool.shape[-1])
        ):
            d_bool = p_bool.diagonal(dim1=-2, dim2=-1)
            expected = d_bool.unsqueeze(-1) & d_bool.unsqueeze(-2)
            return "separable_2d" if bool((p_bool == expected).all().item()) else "opaque"
        return "opaque"
    except Exception:
        return None


def _resolve_op_mask_flags_and_class(
    *,
    pair_mask: Any,
    seq_mask: Any = None,
    msa_mask: Any = None,
    pair_mask_was_none: bool = False,
    seq_mask_was_none: bool = False,
    msa_mask_was_none: bool = False,
    assume_all_valid_mask: bool = False,
    has_seq_mask: bool = False,
    has_msa_mask: bool = False,
    allow_separable_padded: bool | None = None,
    allow_uncached_inference_scan: bool = False,
) -> tuple[int, str]:
    """Return ``(op_mask_flags, pair_mask_class)`` with zero sync on cache hit.

    ``pair_mask_class`` is one of:
      - ``"all_valid"``: proven all-ones (or ``None``) pair mask (and for
        pairformer with ``seq_mask``, all-ones ``seq_mask``).
      - ``"separable_padded"``: proven outer-product padding mask bound to a
        transported ``seq_mask``.
      - ``"non_separable"``: arbitrary 2D hole/asymmetric/block mask, or a
        padded/mismatched pair mask without a matching transportable ``seq_mask``.
      - ``"unknown"``: unclassifiable (e.g., untagged tensor inside CUDA graph
        capture or versionless ``inference_mode`` tensor).
    """
    from ariax_formers.torch.ops import OpFlag

    has_flag_attr = hasattr(OpFlag, "MASK_ALL_VALID")
    bit_all_valid = int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17))
    bit_sep_padded = int(getattr(OpFlag, "MASK_SEPARABLE_PADDED", 1 << 18))

    if assume_all_valid_mask:
        return (bit_all_valid if has_flag_attr else 0), "all_valid"

    def _raw_tag(t: Any, was_none: bool) -> str | None:
        if was_none or t is None:
            return "all_valid"
        return _get_bound_mask_tag(t)

    sm_for_sep = seq_mask if (has_seq_mask and not seq_mask_was_none) else None
    pk = _raw_tag(pair_mask, pair_mask_was_none)
    pm_sep_bound = (
        not pair_mask_was_none
        and pair_mask is not None
        and pk == "separable_padded"
        and _is_separable_tag_bound_to(pair_mask, sm_for_sep)
    )
    if pk == "separable_padded" and not pm_sep_bound:
        pk = None
    sk = _raw_tag(seq_mask, seq_mask_was_none) if has_seq_mask else "all_valid"
    mk = _raw_tag(msa_mask, msa_mask_was_none) if has_msa_mask else "all_valid"

    if pk is None:
        pk = classify_pair_mask_provenance(pair_mask, sm_for_sep)
        if pk is None and allow_uncached_inference_scan:
            pk = _scan_pair_mask_uncached(pair_mask, sm_for_sep)
    if has_seq_mask and sk is None:
        if pm_sep_bound:
            sk = "separable_padded"
        else:
            sk = _classify_single_mask_all_valid(seq_mask)
            if sk is None and allow_uncached_inference_scan:
                sk = _scan_single_mask_uncached(seq_mask)
            if sk == "opaque" and pk == "separable_padded":
                # Verify pair_mask truly matches outer product of this untagged seq_mask.
                sm_tag_chk = classify_pair_mask_provenance(pair_mask, seq_mask)
                if sm_tag_chk is None and allow_uncached_inference_scan:
                    sm_tag_chk = _scan_pair_mask_uncached(pair_mask, seq_mask)
                if sm_tag_chk != "separable_padded":
                    pk = sm_tag_chk
                else:
                    sk = "separable_padded"
    elif has_seq_mask and sk == "separable_padded" and pk == "separable_padded" and not pm_sep_bound:
        pk = classify_pair_mask_provenance(pair_mask, sm_for_sep)
        if pk is None and allow_uncached_inference_scan:
            pk = _scan_pair_mask_uncached(pair_mask, sm_for_sep)
    if has_msa_mask and mk is None:
        mk = _classify_single_mask_all_valid(msa_mask)
        if mk is None and allow_uncached_inference_scan:
            mk = _scan_single_mask_uncached(msa_mask)

    if pk == "non_binary" or (has_seq_mask and sk == "non_binary") or (has_msa_mask and mk == "non_binary"):
        return 0, "non_binary"
    if pk == "all_valid" and sk == "all_valid" and mk == "all_valid":
        return (bit_all_valid if has_flag_attr else 0), "all_valid"
    eff_allow_sep = has_seq_mask if allow_separable_padded is None else bool(allow_separable_padded)
    if (
        eff_allow_sep
        and has_seq_mask
        and not has_msa_mask
        and not seq_mask_was_none
        and seq_mask is not None
        and pk == "separable_padded"
        and sk == "separable_padded"
    ):
        return (bit_sep_padded if has_flag_attr else 0), "separable_padded"
    if pk == "all_valid":
        if has_msa_mask:
            return 0, "all_valid"
        if has_seq_mask and sk == "opaque":
            return 0, "non_separable"
        if has_seq_mask and sk is None:
            return 0, "unknown"
        return 0, "all_valid"
    if pk == "separable_2d":
        return 0, "separable_2d"
    if pk == "separable_padded" and (not has_seq_mask or sk == "separable_padded"):
        return 0, "separable_2d"
    if pk is None:
        return 0, "unknown"
    return 0, "non_separable"


def _resolve_op_mask_flags(
    *,
    pair_mask: Any,
    seq_mask: Any = None,
    msa_mask: Any = None,
    pair_mask_was_none: bool = False,
    seq_mask_was_none: bool = False,
    msa_mask_was_none: bool = False,
    assume_all_valid_mask: bool = False,
    has_seq_mask: bool = False,
    has_msa_mask: bool = False,
    allow_separable_padded: bool | None = None,
) -> int:
    """Return static ``OpFlag`` mask provenance bits with zero sync on cache hit.

    Trusts attached ``_afm_mask_kind`` tags (``"all_valid"``, and
    ``"separable_padded"``/``"separable"`` ONLY when bound to the exact
    ``seq_mask`` object and version) with 0 GPU ops. For untagged or unbound
    tensors outside CUDA graph capture, evaluates provenance once and caches by
    ``(data_ptr, _version, shape, stride, dtype, device, seq_mask_key)`` with
    strict object identity. Never caches versionless inference tensors, never
    uses cache during CUDA graph capture, and never drops arbitrary
    non-separable 2D masks (holes, asymmetric masks, packed batches).
    """
    flags, _cls = _resolve_op_mask_flags_and_class(
        pair_mask=pair_mask,
        seq_mask=seq_mask,
        msa_mask=msa_mask,
        pair_mask_was_none=pair_mask_was_none,
        seq_mask_was_none=seq_mask_was_none,
        msa_mask_was_none=msa_mask_was_none,
        assume_all_valid_mask=assume_all_valid_mask,
        has_seq_mask=has_seq_mask,
        has_msa_mask=has_msa_mask,
        allow_separable_padded=allow_separable_padded,
    )
    return flags


def _supported_batch_and_masks(
    z: Any,
    *,
    s: Any = None,
    m: Any = None,
    seq_mask: Any = None,
    pair_mask: Any = None,
    msa_mask: Any = None,
) -> bool:
    if z.ndim not in (3, 4):
        return False
    if z.ndim == 4 and int(z.shape[0]) != 1:
        return False
    seq_len = int(z.shape[-2])
    if seq_len <= 0 or int(z.shape[-3]) != seq_len:
        return False
    if s is not None:
        if s.ndim not in (2, 3) or (s.ndim == 3 and int(s.shape[0]) != 1) or int(s.shape[-2]) != seq_len:
            return False
    if m is not None:
        if m.ndim not in (3, 4) or (m.ndim == 4 and int(m.shape[0]) != 1) or int(m.shape[-2]) != seq_len:
            return False
    if seq_mask is not None:
        if (
            seq_mask.ndim not in (1, 2)
            or (seq_mask.ndim == 2 and int(seq_mask.shape[0]) != 1)
            or int(seq_mask.shape[-1]) != seq_len
        ):
            return False
    if pair_mask is not None:
        if (
            pair_mask.ndim not in (2, 3)
            or (pair_mask.ndim == 3 and int(pair_mask.shape[0]) != 1)
            or int(pair_mask.shape[-2]) != seq_len
            or int(pair_mask.shape[-1]) != seq_len
        ):
            return False
    if msa_mask is not None:
        if (
            msa_mask.ndim not in (2, 3)
            or (msa_mask.ndim == 3 and int(msa_mask.shape[0]) != 1)
            or int(msa_mask.shape[-1]) != seq_len
        ):
            return False
        n_msa = int(m.shape[-3]) if m is not None else int(msa_mask.shape[-2])
        if int(msa_mask.shape[-2]) != n_msa:
            return False
    return True


_PRECISION_MODE_ATTRS: dict[str, str | None] = {
    "exact": None,
    "fast_mxfp8": "FAST_MXFP8",
    "fast_fp8_f16": "FAST_FP8_F16",
    "comp_storage": "COMP_HBM_STORAGE",
}

_AFM_PRECISION_TO_TORCH_MODE: dict[str, str] = {
    "exact": "exact",
    "fast": "fast_mxfp8",
    "big": "comp_storage",
}


def _resolve_torch_plugin_precision_mode(precision_mode: str | None, *, strict: bool = False) -> str:
    """Translate ``AFM_PRECISION`` when *precision_mode* is omitted (``None``)."""
    if precision_mode is not None:
        if precision_mode not in _PRECISION_MODE_ATTRS:
            valid = ", ".join(sorted(_PRECISION_MODE_ATTRS))
            raise ValueError(f"Unsupported precision_mode {precision_mode!r}; expected one of: {valid}")
        return precision_mode
    raw_env = get_env_str("AFM_PRECISION", default=None)
    if raw_env is not None:
        norm = raw_env.strip().lower()
        mapped_env = _AFM_PRECISION_TO_TORCH_MODE.get(norm)
        if mapped_env is None:
            if strict:
                raise ValueError(f"Unsupported AFM_PRECISION={raw_env!r} for Torch pairformer plugin")
            warnings.warn(
                f"Unsupported AFM_PRECISION={raw_env!r} for Torch pairformer plugin; falling back to 'exact'.",
                UserWarning,
                stacklevel=2,
            )
            return "exact"
        return mapped_env
    from ariax_formers.core import backends as afm_backends

    afm_prec = afm_backends.configured_precision()
    mapped = _AFM_PRECISION_TO_TORCH_MODE.get(afm_prec)
    if mapped is None:
        if strict:
            raise ValueError(f"Unsupported AFM_PRECISION={afm_prec!r} for Torch pairformer plugin")
        warnings.warn(
            f"Unsupported AFM_PRECISION={afm_prec!r} for Torch pairformer plugin; falling back to 'exact'.",
            UserWarning,
            stacklevel=2,
        )
        return "exact"
    return mapped


def _resolve_precision_mode_flags(precision_mode: str = "exact", *, strict: bool = True) -> int:
    """Validate and map *precision_mode* onto optional ``OpFlag`` bits (safe pre-merge)."""
    from ariax_formers.torch.ops import OpFlag

    if precision_mode not in _PRECISION_MODE_ATTRS:
        valid = ", ".join(sorted(_PRECISION_MODE_ATTRS))
        if strict:
            raise ValueError(f"Unsupported precision_mode {precision_mode!r}; expected one of: {valid}")
        warnings.warn(
            f"Unsupported precision_mode {precision_mode!r}; falling back to 'exact'.",
            UserWarning,
            stacklevel=2,
        )
        return 0
    attr = _PRECISION_MODE_ATTRS[precision_mode]
    if attr is None:
        return 0
    bit = getattr(OpFlag, attr, None)
    return int(bit) if bit is not None else 0


def _prec_forbids_frozen_bwd(prec_flags: int) -> bool:
    """Return True when quantized forward flags lack a matching native backward (P1-10)."""
    from ariax_formers.torch.ops import OpFlag

    forbid = int(getattr(OpFlag, "FAST_MXFP8", 0)) | int(getattr(OpFlag, "FAST_FP8_F16", 0))
    return bool(int(prec_flags) & forbid)


_LIVE_HOOK_DICT_ATTRS: tuple[str, ...] = (
    "_forward_pre_hooks",
    "_forward_hooks",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_full_backward_pre_hooks",
    "_full_backward_hooks",
)


def _module_has_live_descendant_hooks(mod: Any) -> bool:
    """Return True if any descendant submodule of *mod* has a live PyTorch hook.

    Skips root *mod* itself because root-level hooks still fire normally around
    the patched ``mod.forward`` wrapper.
    """
    modules_fn = getattr(mod, "modules", None)
    if not callable(modules_fn):
        return False
    for m in modules_fn():
        if m is mod:
            continue
        d = getattr(m, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for attr in _LIVE_HOOK_DICT_ATTRS:
            if d.get(attr):
                return True
    return False


def _autograd_active(torch_mod: Any | None = None) -> bool:
    """Return True iff PyTorch autograd is actively recording (neither no_grad nor inference_mode)."""
    t = _require_torch() if torch_mod is None else torch_mod
    return bool(t.is_grad_enabled() and not t.is_inference_mode_enabled())


def _can_accelerate_module(
    mod: nn.Module,
    *tensors: torch.Tensor,
    allow_frozen_input_grad: bool = False,
) -> tuple[bool, str]:
    torch = _require_torch()
    if not native_trunk_enabled():
        return False, "disabled_by_env"
    if mod.training:
        return False, "training_mode"
    if _module_has_live_descendant_hooks(mod):
        return False, "descendant_hook"
    if _autograd_active(torch):
        for p in mod.parameters():
            if p.requires_grad:
                return False, "param_requires_grad"
        any_req_grad = any(t is not None and t.requires_grad for t in tensors)
        if any_req_grad and not allow_frozen_input_grad:
            return False, "input_requires_grad"
    return True, ""


def _infer_norm_eps(mod: nn.Module, default: float = 1e-5) -> float:
    eps = getattr(mod, "eps", None)
    if isinstance(eps, (float, int)):
        return float(eps)
    return float(default)


def _norm_has_offset(mod: nn.Module) -> bool:
    mod = _unwrap_trimul_engine(mod)
    ln = _get_norm(mod, ("norm_in", "layer_norm_in", "ln_in", "norm_start", "layer_norm", "norm", "ln"))
    if ln is None:
        return True
    return getattr(ln, "bias", None) is not None


def _has_bias_param(mod: Any, lin_names: tuple[str, ...], sub_attrs: tuple[str, ...] = ()) -> bool:
    """Return True if any named linear submodule structurally defines a ``bias`` parameter."""
    targets = [mod]
    for s_attr in sub_attrs:
        sub = _get_sub(mod, (s_attr,))
        if sub is not None:
            targets.append(sub)
    for tgt in targets:
        for n in lin_names:
            lin = _get_linear(tgt, (n,))
            if lin is not None and getattr(lin, "bias", None) is not None:
                return True
    return False


_TRIMUL_BIAS_ATTRS = (
    "proj_a_in", "linear_a_p", "a_proj", "pa",
    "proj_a_gate", "linear_a_g", "a_gate", "ga",
    "proj_b_in", "linear_b_p", "b_proj", "pb",
    "proj_b_gate", "linear_b_g", "b_gate", "gb",
    "proj_p", "p_in", "linear_ab_p",
    "proj_g", "g_in", "linear_ab_g",
    "proj_bundle",
    "proj_out", "linear_z", "proj_emit", "p_out", "o",
    "proj_out_gate", "linear_g", "proj_gate", "g_out", "go",
)
_TRIATTN_BIAS_ATTRS = ("linear_g", "proj_g", "g", "linear_o", "proj_o", "o")
_OPM_LR_BIAS_ATTRS = ("proj_a", "linear_a", "linear_1", "a", "proj_b", "linear_b", "linear_2", "b")
_OPM_OUT_BIAS_ATTRS = ("proj_o", "linear_o", "linear_out", "o")
_APB_GO_BIAS_ATTRS = ("proj_g", "linear_g", "g", "proj_o", "linear_o", "o")


def _detect_bias_flags(
    layers: Any,
    *,
    has_tm: bool = True,
    has_ta: bool = True,
    has_opm: bool = False,
    has_apb: bool = False,
) -> int:
    from ariax_formers.torch.ops import OpFlag

    flags = 0
    for blk in layers:
        if has_tm:
            for attrs in (_TM_OUT_ATTRS, _TM_IN_ATTRS):
                tm = _get_blk_sub(blk, attrs)
                if tm is not None and _has_bias_param(tm, _TRIMUL_BIAS_ATTRS, ("_engine",)):
                    flags |= int(OpFlag.TRIMUL_HAS_BIAS)
        if has_ta:
            for attrs in (_TA_START_ATTRS, _TA_END_ATTRS):
                ta = _get_blk_sub(blk, attrs)
                if ta is not None and _has_bias_param(ta, _TRIATTN_BIAS_ATTRS, ("mha",)):
                    flags |= int(OpFlag.TRIATTN_HAS_BIAS)
        if has_opm:
            opm = _get_blk_sub(blk, _OPM_ATTRS)
            if opm is not None:
                if _has_bias_param(opm, _OPM_LR_BIAS_ATTRS):
                    flags |= int(OpFlag.OPM_HAS_LR_BIAS)
                if _has_bias_param(opm, _OPM_OUT_BIAS_ATTRS):
                    flags |= int(OpFlag.OPM_HAS_OUT_BIAS)
        if has_apb:
            apb = _get_blk_sub(blk, _APB_ATTRS)
            if apb is not None and _has_bias_param(apb, _APB_GO_BIAS_ATTRS, ("attention", "mha")):
                flags |= int(OpFlag.SINGLE_GO_BIAS)
    return flags


def _infer_trans_factor(pt_hidden: int, c_z: int) -> int | None:
    if c_z > 0 and pt_hidden > 0 and (pt_hidden % c_z) == 0:
        tf = pt_hidden // c_z
        if tf in (2, 4):
            return tf
    return None


def _validate_trans_factor(c: int, hidden: int, expected: int | None = None) -> int | None:
    tf = _infer_trans_factor(hidden, c)
    if tf is None:
        return None
    if expected is not None and tf != expected:
        return None
    return tf


@dataclass(frozen=True)
class Boltz2ModuleSpec:
    """Detected structural specification for a Boltz-2 trunk/MSA module."""

    kind: str  # "pairformer" | "pairformer_noseq" | "msa"
    n_blocks: int
    c_z: int
    c_z_mid: int
    c_s: int
    c_m: int
    c_opm: int
    h_tri: int
    d_tri: int
    h_s: int
    d_s: int
    h_msa: int
    d_msa: int
    pair_trans_hidden: int
    single_trans_hidden: int
    msa_trans_hidden: int
    trans_factor: int
    op_flags: int
    norm_has_offset: bool
    eps_norm: float
    is_canonical_depth: bool


def detect_boltz2_module(mod: Any) -> Boltz2ModuleSpec | None:
    """Detect Boltz-2 Pairformer, PairformerNoSeq, or MSAModule by structure & shapes."""
    from ariax_formers.torch.ops import OpFlag

    layers = _get_layers(mod)
    if layers is None:
        return None
    blk = layers[0]
    tm_out = _get_blk_sub(blk, _TM_OUT_ATTRS)
    tm_in = _get_blk_sub(blk, _TM_IN_ATTRS)
    ta_start = _get_blk_sub(blk, _TA_START_ATTRS)
    ta_end = _get_blk_sub(blk, _TA_END_ATTRS)
    tz = _get_blk_sub(blk, _TZ_ATTRS)
    if not (tm_out and tm_in and ta_start and ta_end and tz):
        return None
    if not _is_swiglu_transition(tz):
        return None

    o_lin = _get_linear(_unwrap_trimul_engine(tm_out), ("proj_out", "linear_z", "proj_emit", "p_out", "o"))
    ta_b = _get_linear(ta_start, ("linear_b", "proj_z", "b", "linear", "linear_z"))
    ta_q = _get_linear_with_sub(ta_start, ("linear_q", "proj_q", "q"), ("mha",))
    if o_lin is None or ta_b is None or ta_q is None:
        return None

    c_z = int(o_lin.out_features)
    c_z_mid = int(o_lin.in_features)
    h_tri = int(ta_b.out_features)
    d_tri = int(ta_q.out_features) // max(1, h_tri)
    pt_hidden = _transition_hidden_dim(tz)
    if pt_hidden is None or pt_hidden <= 0:
        return None

    tf = _infer_trans_factor(pt_hidden, c_z)
    if tf is None or h_tri <= 0 or (int(ta_q.out_features) != h_tri * d_tri) or d_tri <= 0:
        return None
    has_off = _norm_has_offset(tm_out)
    eps = _infer_norm_eps(tm_out, 1e-5)
    n_blocks = len(layers)

    opm = _get_blk_sub(blk, _OPM_ATTRS)
    pwa = _get_blk_sub(blk, _PWA_ATTRS)
    apb = _get_blk_sub(blk, _APB_ATTRS)
    ts = _get_blk_sub(blk, _TS_ATTRS)

    flags_ok, _ = _check_block_unsupported_flags(
        mod,
        layers,
        is_pairformer=(opm is None and pwa is None and (apb is not None or ts is not None)),
    )
    if not flags_ok:
        return None

    # Validate pair stack uniformity across ALL blocks before accepting.
    for i, b_i in enumerate(layers):
        b_tmo = _get_blk_sub(b_i, _TM_OUT_ATTRS)
        b_tmi = _get_blk_sub(b_i, _TM_IN_ATTRS)
        b_tas = _get_blk_sub(b_i, _TA_START_ATTRS)
        b_tae = _get_blk_sub(b_i, _TA_END_ATTRS)
        b_tz = _get_blk_sub(b_i, _TZ_ATTRS)
        if not (b_tmo and b_tmi and b_tas and b_tae and b_tz):
            return None
        if not _is_swiglu_transition(b_tz):
            return None
        if i == 0:
            continue
        bo = _get_linear(_unwrap_trimul_engine(b_tmo), ("proj_out", "linear_z", "proj_emit", "p_out", "o"))
        bb = _get_linear(b_tas, ("linear_b", "proj_z", "b", "linear", "linear_z"))
        bq = _get_linear_with_sub(b_tas, ("linear_q", "proj_q", "q"), ("mha",))
        if bo is None or bb is None or bq is None:
            return None
        if (
            int(bo.out_features) != c_z
            or int(bo.in_features) != c_z_mid
            or int(bb.out_features) != h_tri
            or int(bq.out_features) != h_tri * d_tri
            or _transition_hidden_dim(b_tz) != pt_hidden
            or _norm_has_offset(b_tmo) != has_off
            or _infer_norm_eps(b_tmo, 1e-5) != eps
        ):
            return None

    if opm is not None or pwa is not None:
        if opm is None or pwa is None:
            return None
        # Real Boltz-1 trunk.MSAModule, Boltz-2 trunkv2.MSAModule, and BoltzGen
        # trunk.MSAModule all run PWA -> MSATrans -> OPM -> PairStack
        # (opposite of AF3/Protenix OPM -> PWA) via OpFlag.MSA_OPM_AFTER_PWA.
        mod_module = str(getattr(type(mod), "__module__", "") or "")
        is_boltz_or_bg_trunk = (
            (mod_module.startswith("boltz.") or mod_module.startswith("boltzgen."))
            and (
                mod_module.endswith(".trunk")
                or ".trunk." in mod_module
                or mod_module.endswith(".trunkv2")
                or ".trunkv2." in mod_module
            )
        )
        is_opm_after_pwa = (
            is_boltz_or_bg_trunk
            or mod_module.endswith(".trunkv2")
            or ".trunkv2." in mod_module
            or bool(getattr(mod, "_opm_after_pwa", False))
            or bool(getattr(mod, "opm_after_pwa", False))
            or getattr(mod, "msa_order", None) == "pwa_first"
        )
        msa_opm_after_pwa_flag = getattr(OpFlag, "MSA_OPM_AFTER_PWA", None)
        if is_opm_after_pwa and msa_opm_after_pwa_flag is None:
            return None
        opm_a = _get_linear(opm, ("proj_a", "linear_a", "a"))
        opm_b = _get_linear(opm, ("proj_b", "linear_b", "b"))
        opm_o = _get_linear(opm, ("proj_o", "linear_o", "o"))
        pwa_v = _get_linear(pwa, ("proj_v", "proj_m", "linear_v", "v"))
        pwa_b = _get_linear(pwa, ("proj_z", "linear_b", "b"))
        if opm_a is None or opm_b is None or opm_o is None or pwa_v is None or pwa_b is None:
            return None
        c_m = int(opm_a.in_features)
        c_opm = int(opm_a.out_features)
        if c_opm <= 0 or int(opm_b.out_features) != c_opm or int(opm_o.in_features) != c_opm * c_opm:
            return None
        h_msa = int(pwa_b.out_features)
        d_msa = int(pwa_v.out_features) // max(1, h_msa)
        if h_msa <= 0 or d_msa <= 0 or int(pwa_v.out_features) != h_msa * d_msa:
            return None
        tm = _get_blk_sub(blk, _TM_ATTRS)
        mt_hidden = 0
        if tm is not None:
            if not _is_swiglu_transition(tm):
                return None
            mt_h = _transition_hidden_dim(tm)
            mt_hidden = int(mt_h) if mt_h is not None else 0
            if _validate_trans_factor(c_m, mt_hidden, tf) is None:
                return None
        for i, b_i in enumerate(layers[1:], start=1):
            b_opm = _get_blk_sub(b_i, _OPM_ATTRS)
            b_pwa = _get_blk_sub(b_i, _PWA_ATTRS)
            b_tm = _get_blk_sub(b_i, _TM_ATTRS)
            if b_opm is None:
                return None
            boa = _get_linear(b_opm, ("proj_a", "linear_a", "a"))
            bob = _get_linear(b_opm, ("proj_b", "linear_b", "b"))
            boo = _get_linear(b_opm, ("proj_o", "linear_o", "o"))
            if (
                boa is None
                or bob is None
                or boo is None
                or int(boa.in_features) != c_m
                or int(boa.out_features) != c_opm
                or int(bob.out_features) != c_opm
                or int(boo.in_features) != c_opm * c_opm
            ):
                return None
            if i == n_blocks - 1 and b_pwa is None and b_tm is None:
                continue
            if b_pwa is None:
                return None
            bpv = _get_linear(b_pwa, ("proj_v", "proj_m", "linear_v", "v"))
            bpb = _get_linear(b_pwa, ("proj_z", "linear_b", "b"))
            if bpv is None or bpb is None or int(bpb.out_features) != h_msa or int(bpv.out_features) != h_msa * d_msa:
                return None
            if tm is not None:
                if b_tm is None or not _is_swiglu_transition(b_tm) or _transition_hidden_dim(b_tm) != mt_hidden:
                    return None
            elif b_tm is not None:
                return None
        flags = int(OpFlag.TRANS_SWIGLU | OpFlag.OPM_BIAS_AFTER_MEAN)
        if is_opm_after_pwa and msa_opm_after_pwa_flag is not None:
            flags |= int(msa_opm_after_pwa_flag)
        last_blk = layers[-1]
        if _get_blk_sub(last_blk, _PWA_ATTRS) is None and _get_blk_sub(last_blk, _TM_ATTRS) is None:
            flags |= int(OpFlag.MSA_SKIP_LAST_M_UPDATE)
        flags |= _detect_bias_flags(layers, has_tm=True, has_ta=True, has_opm=True, has_apb=False)
        return Boltz2ModuleSpec(
            kind="msa",
            n_blocks=n_blocks,
            c_z=c_z,
            c_z_mid=c_z_mid,
            c_s=0,
            c_m=c_m,
            c_opm=c_opm,
            h_tri=h_tri,
            d_tri=d_tri,
            h_s=0,
            d_s=0,
            h_msa=h_msa,
            d_msa=d_msa,
            pair_trans_hidden=pt_hidden,
            single_trans_hidden=0,
            msa_trans_hidden=mt_hidden,
            trans_factor=tf,
            op_flags=flags,
            norm_has_offset=has_off,
            eps_norm=eps,
            is_canonical_depth=(n_blocks == 4),
        )

    # Refuse to silently downgrade a single+pair stack into pair_only!
    if apb is not None or ts is not None:
        if apb is None or ts is None or not _is_swiglu_transition(ts):
            return None
        apb_q = _get_linear_with_sub(apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
        _, apb_z = _get_apb_z_norm_and_linear(apb)
        if apb_q is None or apb_z is None:
            return None
        c_s = int(apb_q.in_features)
        h_s = int(apb_z.out_features)
        d_s = int(apb_q.out_features) // max(1, h_s)
        if h_s <= 0 or d_s <= 0 or int(apb_q.out_features) != h_s * d_s:
            return None
        st_h = _transition_hidden_dim(ts)
        st_hidden = int(st_h) if st_h is not None else 0
        if _validate_trans_factor(c_s, st_hidden, tf) is None:
            return None
        q_has_bias = apb_q.bias is not None
        for b_i in layers[1:]:
            b_apb = _get_blk_sub(b_i, _APB_ATTRS)
            b_ts = _get_blk_sub(b_i, _TS_ATTRS)
            if b_apb is None or b_ts is None or not _is_swiglu_transition(b_ts):
                return None
            bq = _get_linear_with_sub(b_apb, ("proj_q", "linear_q", "q"), ("attention", "mha"))
            _, bz = _get_apb_z_norm_and_linear(b_apb)
            if (
                bq is None
                or bz is None
                or int(bq.in_features) != c_s
                or int(bz.out_features) != h_s
                or int(bq.out_features) != h_s * d_s
                or (bq.bias is not None) != q_has_bias
                or _transition_hidden_dim(b_ts) != st_hidden
            ):
                return None
        flags = int(OpFlag.TRANS_SWIGLU | OpFlag.SINGLE_APB)
        if q_has_bias:
            flags |= int(OpFlag.SINGLE_Q_BIAS)
        flags |= _detect_bias_flags(layers, has_tm=True, has_ta=True, has_opm=False, has_apb=True)
        return Boltz2ModuleSpec(
            kind="pairformer",
            n_blocks=n_blocks,
            c_z=c_z,
            c_z_mid=c_z_mid,
            c_s=c_s,
            c_m=0,
            c_opm=0,
            h_tri=h_tri,
            d_tri=d_tri,
            h_s=h_s,
            d_s=d_s,
            h_msa=0,
            d_msa=0,
            pair_trans_hidden=pt_hidden,
            single_trans_hidden=st_hidden,
            msa_trans_hidden=0,
            trans_factor=tf,
            op_flags=flags,
            norm_has_offset=has_off,
            eps_norm=eps,
            is_canonical_depth=(n_blocks == 64),
        )

    # Confirm NO block carries single or MSA submodules before classifying as pairformer_noseq.
    for b_i in layers[1:]:
        if (
            _get_blk_sub(b_i, _APB_ATTRS) is not None
            or _get_blk_sub(b_i, _TS_ATTRS) is not None
            or _get_blk_sub(b_i, _OPM_ATTRS) is not None
            or _get_blk_sub(b_i, _PWA_ATTRS) is not None
        ):
            return None

    # No single track -> Boltz-2 PairformerNoSeqModule (e.g. affinity head).
    flags = int(OpFlag.TRANS_SWIGLU) | _detect_bias_flags(layers, has_tm=True, has_ta=True)
    return Boltz2ModuleSpec(
        kind="pairformer_noseq",
        n_blocks=n_blocks,
        c_z=c_z,
        c_z_mid=c_z_mid,
        c_s=0,
        c_m=0,
        c_opm=0,
        h_tri=h_tri,
        d_tri=d_tri,
        h_s=0,
        d_s=0,
        h_msa=0,
        d_msa=0,
        pair_trans_hidden=pt_hidden,
        single_trans_hidden=0,
        msa_trans_hidden=0,
        trans_factor=tf,
        op_flags=flags,
        norm_has_offset=has_off,
        eps_norm=eps,
        is_canonical_depth=(n_blocks in (4, 64)),
    )


def _extract_boltz2_tensors(mod: nn.Module, spec: Boltz2ModuleSpec) -> dict[str, torch.Tensor]:
    layers = _get_layers(mod)
    assert layers is not None
    tensors: dict[str, torch.Tensor] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        if spec.kind == "msa":
            opm = _get_blk_sub(blk, _OPM_ATTRS)
            pwa = _get_blk_sub(blk, _PWA_ATTRS)
            tm = _get_blk_sub(blk, _TM_ATTRS)
            assert opm is not None
            _extract_opm(tensors, f"{p}.opm", opm)
            if pwa is not None:
                _extract_pwa(tensors, f"{p}.pwa", pwa)
            if tm is not None:
                _extract_transition(tensors, f"{p}.tm", tm)
        _extract_trimul(tensors, f"{p}.tm_out", _get_blk_sub(blk, _TM_OUT_ATTRS))  # type: ignore[arg-type]
        _extract_trimul(tensors, f"{p}.tm_in", _get_blk_sub(blk, _TM_IN_ATTRS))  # type: ignore[arg-type]
        _extract_triattn(tensors, f"{p}.ta_start", _get_blk_sub(blk, _TA_START_ATTRS))  # type: ignore[arg-type]
        _extract_triattn(tensors, f"{p}.ta_end", _get_blk_sub(blk, _TA_END_ATTRS))  # type: ignore[arg-type]
        _extract_transition(tensors, f"{p}.tz", _get_blk_sub(blk, _TZ_ATTRS))  # type: ignore[arg-type]
        if spec.kind == "pairformer":
            _extract_apb(tensors, f"{p}.apb", _get_blk_sub(blk, _APB_ATTRS), blk=blk)  # type: ignore[arg-type]
            _extract_transition(tensors, f"{p}.ts", _get_blk_sub(blk, _TS_ATTRS))  # type: ignore[arg-type]
    return tensors


def _get_boltz2_slab(
    mod: Any,
    spec: Boltz2ModuleSpec,
    device: Any,
    cache: Any | None = None,
    *,
    op_flags: int | None = None,
    allow_inference_cache: bool = False,
    arch_id: int | None = None,
) -> Any | None:
    from ariax_formers.torch.ops import ModelKind, pack_pairformer_slab
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    eff_arch = _resolve_cuda_arch_for_device(device) if arch_id is None else int(arch_id)
    if eff_arch is None:
        return None
    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    params = list(mod.parameters())
    model_kind = int(ModelKind.MSA_PAIRFORMER if spec.kind == "msa" else ModelKind.BOLTZ2)
    slab_op_flags = spec.op_flags if op_flags is None else int(op_flags)
    prec_pol = "bf16_ref" if device.type == "cpu" else "bf16"
    blocked, _ = _is_capturing_uncached(
        mod,
        params,
        device=device,
        arch_id=eff_arch,
        precision_policy=prec_pol,
        model_kind=model_kind,
        op_flags=slab_op_flags,
        cache=active_cache,
    )
    if blocked:
        return None
    entry = active_cache.get_or_build(
        mod,
        params,
        device=device,
        arch_id=eff_arch,
        precision_policy=prec_pol,
        model_kind=model_kind,
        op_flags=slab_op_flags,
        allow_inference_cache=bool(allow_inference_cache),
        builder=lambda: pack_pairformer_slab(
            _extract_boltz2_tensors(mod, spec),
            device=device,
            model_kind=model_kind,
            op_flags=slab_op_flags,
            n_blocks=spec.n_blocks,
            c_z=spec.c_z,
            c_z_mid=spec.c_z_mid,
            c_s=spec.c_s,
            c_m=spec.c_m,
            h_tri=spec.h_tri,
            d_tri=spec.d_tri,
            h_s=spec.h_s,
            d_s=spec.d_s,
            h_m=spec.h_msa,
            d_m=spec.d_msa,
            trans_factor=spec.trans_factor,
            eps_norm=spec.eps_norm,
            norm_has_offset=spec.norm_has_offset,
            arch_id=eff_arch,
            c_opm=spec.c_opm if spec.kind == "msa" else 0,
            attn_mask_bias=-1e6,
        ),
    )
    return entry.slab


_BOLTZ2_MSA_DICT_ALLOWED_KWARGS: frozenset[str] = frozenset(
    {"z", "emb", "feats", "use_kernels", "chunk_size", "inplace_safe"}
)


def _prepare_dict_msa_inputs(
    mod: Any,
    feats: Mapping[str, Any],
    z: Any,
    emb: Any,
    *,
    msa_proj_names: tuple[str, ...],
    s_proj_names: tuple[str, ...],
    subsample_flag_attr: str = "subsample_msa",
    subsample_size_attr: str = "num_subsampled_msa",
) -> tuple[Any, Any, Any, bool, bool] | None:
    """Run upstream linear input embedding on a dict-input ``MSAModule`` call.

    Returns ``(m, msa_mask, pair_mask, mm_was_none, pm_was_none)`` or ``None``
    when the input dictionary, projection layout, or subsampling config should
    fail open to the unmodified upstream ``forward``.
    """
    torch = _require_torch()
    import torch.nn as nn
    import torch.nn.functional as F

    msa_proj = _get_linear(mod, msa_proj_names)
    if msa_proj is None:
        return None
    s_proj = _get_linear(mod, s_proj_names) if emb is not None else None
    if emb is not None and not isinstance(emb, torch.Tensor):
        return None
    if emb is not None and s_proj is None:
        return None

    msa = feats.get("msa")
    if not isinstance(msa, torch.Tensor) or msa.ndim not in (2, 3, 4):
        return None
    is_int_msa_shape = msa.dtype in (
        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
    )
    if not is_int_msa_shape and msa.ndim < 3:
        return None
    n_msa = int(msa.shape[-2]) if msa.ndim in (2, 3) and is_int_msa_shape else int(msa.shape[-3])
    if n_msa <= 0:
        return None
    if bool(getattr(mod, subsample_flag_attr, False)) and n_msa > 1:
        # Fail open when subsampling can reorder/drop rows (n_msa > 1) so upstream
        # randperm/RNG and row order match identically; n_msa == 1 is an exact no-op.
        return None

    in_dim = int(msa_proj.in_features)
    has_del = feats.get("has_deletion")
    del_val = feats.get("deletion_value")
    msa_paired = feats.get("msa_paired")
    extra_parts: list[Any] = []
    if isinstance(has_del, torch.Tensor):
        extra_parts.append(has_del.unsqueeze(-1) if has_del.ndim == z.ndim - 1 else has_del)
    if isinstance(del_val, torch.Tensor):
        extra_parts.append(del_val.unsqueeze(-1) if del_val.ndim == z.ndim - 1 else del_val)
    extra_dim = sum(int(t.shape[-1]) for t in extra_parts)

    use_paired = bool(getattr(mod, "use_paired_feature", False))
    paired_part = None
    if isinstance(msa_paired, torch.Tensor):
        cand_paired = msa_paired.unsqueeze(-1) if msa_paired.ndim == z.ndim - 1 else msa_paired
        if use_paired:
            paired_part = cand_paired
            extra_dim += int(cand_paired.shape[-1])

    is_int_msa = not msa.is_floating_point() and msa.dtype != torch.bool
    if is_int_msa:
        if msa.ndim != z.ndim - 1:
            return None
        num_tokens = in_dim - extra_dim
        if num_tokens <= 0 and paired_part is None and isinstance(msa_paired, torch.Tensor):
            return None
        if num_tokens <= 0:
            return None
        if n_msa > 4096 or (n_msa * int(z.shape[-2]) * num_tokens) > (1 << 25):
            return None
        msa_feat = F.one_hot(msa.to(dtype=torch.long), num_classes=num_tokens).to(dtype=msa_proj.weight.dtype)
    else:
        if msa.ndim != z.ndim:
            return None
        cur_dim = int(msa.shape[-1]) + extra_dim
        if cur_dim != in_dim and paired_part is None and isinstance(msa_paired, torch.Tensor):
            cand_paired = msa_paired.unsqueeze(-1) if msa_paired.ndim == z.ndim - 1 else msa_paired
            if cur_dim + int(cand_paired.shape[-1]) == in_dim:
                paired_part = cand_paired
                cur_dim += int(cand_paired.shape[-1])
        if cur_dim != in_dim:
            return None
        msa_feat = msa.to(dtype=msa_proj.weight.dtype)

    if paired_part is None and not use_paired and isinstance(msa_paired, torch.Tensor) and is_int_msa:
        # Leave num_tokens as inferred unless caller explicitly requested paired features.
        pass
    parts = [msa_feat] + [t.to(dtype=msa_proj.weight.dtype) for t in extra_parts]
    if paired_part is not None:
        parts.append(paired_part.to(dtype=msa_proj.weight.dtype))
    feat_cat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
    if int(feat_cat.shape[-1]) != in_dim:
        return None
    if feat_cat.shape[:-1] != (
        (*z.shape[:-3], n_msa, int(z.shape[-2]))
    ):
        return None

    m = msa_proj(feat_cat)
    if emb is not None and isinstance(s_proj, nn.Linear):
        if int(emb.shape[-1]) != int(s_proj.in_features):
            return None
        if tuple(emb.shape[:-1]) != tuple((*z.shape[:-3], int(z.shape[-2]))):
            return None
        m = m + s_proj(emb.to(dtype=s_proj.weight.dtype)).unsqueeze(-3)
    if m.dtype != z.dtype:
        m = m.to(dtype=z.dtype)

    raw_mm = feats.get("msa_mask")
    mm_was_none = raw_mm is None
    if raw_mm is None:
        msa_mask = _tag_all_valid_mask(torch.ones(m.shape[:-1], dtype=z.dtype, device=z.device))
    elif isinstance(raw_mm, torch.Tensor):
        msa_mask = raw_mm.to(dtype=z.dtype) if raw_mm.dtype == torch.bool else raw_mm
    else:
        return None

    raw_pm = feats.get("pair_mask")
    pm_was_none = False
    if isinstance(raw_pm, torch.Tensor):
        pair_mask = raw_pm.to(dtype=z.dtype) if raw_pm.dtype == torch.bool else raw_pm
    elif isinstance(feats.get("token_pad_mask"), torch.Tensor):
        tp = feats["token_pad_mask"]
        tp_f = tp.to(dtype=z.dtype) if tp.dtype == torch.bool else tp
        pair_mask = tp_f.unsqueeze(-1) * tp_f.unsqueeze(-2)
    elif raw_pm is None:
        pm_was_none = True
        pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
    else:
        return None
    if _autograd_active(torch) and (msa_mask.requires_grad or pair_mask.requires_grad):
        return None
    return m, msa_mask, pair_mask, mm_was_none, pm_was_none


# ---------------------------------------------------------------------------
# Wave 11 lazy cross-track diffusion helpers (safe pre- and post-merge)
# ---------------------------------------------------------------------------

_DIFF_OPFLAG_FALLBACK_BITS: dict[str, int] = {
    "DIFF_QK_NORM": 32,
    "DIFF_POST_LNORM": 33,
    "ATOM_KV_CHAINED": 34,
    "ATOM_KV_PARALLEL": 35,
    "ATOM_SWA_ROPE": 36,
    "DIFF_SWIGLU_SWAP_AB": 37,
}


def _op_flag_bit(name: str, fallback_bit: int | None = None) -> int:
    try:
        from ariax_formers.torch.ops import OpFlag

        flag = getattr(OpFlag, name, None)
        if flag is not None:
            return int(flag)
    except Exception:
        pass
    bit = _DIFF_OPFLAG_FALLBACK_BITS[name] if fallback_bit is None else fallback_bit
    return 1 << int(bit)


def _bf16_denoiser_enabled() -> bool:
    """Return True unless ``AFM_DIFF_STRICT_FP32=1`` opts out of BF16 denoiser compute."""
    try:
        from ariax_formers.torch.diffusion_adapters import bf16_denoiser_enabled

        return bool(bf16_denoiser_enabled())
    except ImportError:
        raw = os.environ.get("AFM_DIFF_STRICT_FP32", "").strip().lower()
        return raw not in ("1", "true", "yes", "on")


def _tensor_cache_sig(t: Any) -> tuple[Any, ...] | None:
    if t is None:
        return None
    try:
        ver = int(getattr(t, "_version"))
    except Exception:
        return None
    return (
        int(t.data_ptr()),
        ver,
        tuple(int(d) for d in t.shape),
        str(t.dtype),
        str(t.device),
        tuple(int(s) for s in t.stride()),
        int(t.storage_offset()),
    )


def _repack_boltz2_packed_bias(packed_z: Any, n_blocks: int, h_s: int) -> Any:
    """Repack Boltz-2/BoltzGen ``[1, L, L, depth*H]`` bias into contiguous ``[depth, H, L, L]``."""
    try:
        from ariax_formers.torch.diffusion_adapters import repack_boltz2_packed_bias

        return repack_boltz2_packed_bias(packed_z, int(n_blocks), int(h_s))
    except ImportError:
        pass
    nb = int(n_blocks)
    hs = int(h_s)
    if packed_z.ndim == 4:
        b, l1, l2, ch = (int(d) for d in packed_z.shape)
        if b == 1:
            base = packed_z[0]
        elif packed_z.stride(0) == 0:
            base = packed_z[0]
        else:
            raise ValueError(f"Unsupported non-broadcast packed bias batch {b}")
    elif packed_z.ndim == 3:
        l1, l2, ch = (int(d) for d in packed_z.shape)
        base = packed_z
    else:
        raise ValueError(f"Expected 3D/4D packed bias, got shape {tuple(packed_z.shape)}")
    if ch != nb * hs:
        raise ValueError(f"Expected trailing bias dim {nb * hs}, got {ch}")
    return base.reshape(l1, l2, nb, hs).permute(2, 3, 0, 1).contiguous()


def _repack_atom_packed_bias(
    packed_p: Any,
    n_blocks: int,
    h_s: int,
    w_q: int = 32,
    w_k: int = 128,
) -> Any:
    """Repack Boltz-2/BoltzGen ``[1, W, 32, 128, depth*H]`` into ``[depth, W, H, 32, 128]``."""
    nb = int(n_blocks)
    hs = int(h_s)
    if packed_p.ndim == 5:
        b = int(packed_p.shape[0])
        if b != 1 and packed_p.stride(0) != 0:
            raise ValueError(f"Unsupported non-broadcast atom packed bias batch {b}")
        base = packed_p[0]
    elif packed_p.ndim == 4:
        base = packed_p
    else:
        raise ValueError(f"Expected 4D/5D atom packed bias, got shape {tuple(packed_p.shape)}")
    w_win, q_dim, k_dim, ch = (int(d) for d in base.shape)
    if q_dim != int(w_q) or k_dim != int(w_k) or ch != nb * hs:
        raise ValueError(
            f"Expected atom packed bias (*, {w_q}, {w_k}, {nb * hs}), got {tuple(base.shape)}"
        )
    return base.reshape(w_win, q_dim, k_dim, nb, hs).permute(3, 0, 4, 1, 2).contiguous()


class _FallbackPairBiasHoistCache:
    """Zero-``.item()`` bounded LRU cache for hoisted per-fold pair biases."""

    def __init__(self, max_entries: int = 8) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get_or_build(self, key: tuple[Any, ...], builder: Callable[[], Any]) -> Any:
        with self._lock:
            val = self._entries.get(key)
            if val is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return val
        val = builder()
        with self._lock:
            self._entries[key] = val
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
            self.misses += 1
        return val

    def get_or_compute(
        self,
        owner: Any | None,
        cache_key: str,
        z: Any,
        compute_fn: Callable[[], Any],
        **_kwargs: Any,
    ) -> Any:
        _ = (owner, cache_key, z)
        return compute_fn()

    def reset(self, owner: Any | None = None) -> None:
        _ = owner
        self.clear()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_PAIR_BIAS_CACHE_LOCK = threading.RLock()
_GLOBAL_PAIR_BIAS_CACHE: Any | None = None

_DIFF_RUNNER_LOCK = threading.RLock()
_DIFF_GRAPH_RUNNERS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_PRECOND_DIFF_GRAPH_RUNNERS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_RECEIVER_DIAG_LOCK = threading.RLock()
_RECEIVER_DIAG_COUNTS: dict[tuple[str, str, str], int] = {}
_RECEIVER_DIAG_LOGGED: set[tuple[str, str, str]] = set()
_RECEIVER_DIAG_DETAILS: dict[tuple[str, str, str], dict[str, Any]] = {}


def _boltz2_verbose_enabled() -> bool:
    raw = os.environ.get("AFM_VERBOSE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _summarize_receiver_call(
    inst: Any | None,
    orig_fn: Any | None,
    args: Sequence[Any],
    kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Capture lightweight eligibility details (training, requires_grad, dtype, alias, signature)."""
    dtypes: list[str] = []
    req_grad = False
    ptrs: dict[int, int] = {}
    has_alias = False
    for val in (*args, *((kwargs or {}).values())):
        data_ptr_fn = getattr(val, "data_ptr", None)
        if callable(data_ptr_fn) and hasattr(val, "dtype"):
            dt = str(val.dtype)
            if dt not in dtypes and len(dtypes) < 4:
                dtypes.append(dt)
            if bool(getattr(val, "requires_grad", False)):
                req_grad = True
            try:
                p = int(data_ptr_fn())
                if p != 0:
                    ptrs[p] = ptrs.get(p, 0) + 1
                    if ptrs[p] > 1:
                        has_alias = True
            except Exception:
                pass
    sig_str = ""
    if callable(orig_fn):
        try:
            import inspect

            sig_str = str(inspect.signature(orig_fn))
        except (TypeError, ValueError):
            sig_str = "<uninspectable>"
    return {
        "module_type": type(inst).__name__ if inst is not None else "",
        "training": bool(getattr(inst, "training", False)) if inst is not None else False,
        "requires_grad": req_grad,
        "dtypes": tuple(dtypes),
        "alias": has_alias,
        "signature": sig_str,
    }


def _record_receiver_decline(
    plugin_name: str,
    op_name: str,
    reason: str,
    *,
    inst: Any | None = None,
    orig_fn: Any | None = None,
    args: Sequence[Any] = (),
    kwargs: Mapping[str, Any] | None = None,
) -> None:
    """Record structured receiver/eligibility decline diagnostics (deduped log under AFM_VERBOSE=1)."""
    key = (str(plugin_name), str(op_name), str(reason))
    should_log = False
    details: dict[str, Any] | None = None
    with _RECEIVER_DIAG_LOCK:
        _RECEIVER_DIAG_COUNTS[key] = _RECEIVER_DIAG_COUNTS.get(key, 0) + 1
        if key not in _RECEIVER_DIAG_DETAILS:
            details = _summarize_receiver_call(inst, orig_fn, args, kwargs)
            _RECEIVER_DIAG_DETAILS[key] = details
        if _boltz2_verbose_enabled() and key not in _RECEIVER_DIAG_LOGGED:
            _RECEIVER_DIAG_LOGGED.add(key)
            should_log = True
            if details is None:
                details = _RECEIVER_DIAG_DETAILS.get(key)
    if should_log and details is not None:
        print(
            f"[ariax-formers:{plugin_name}] receiver={op_name} "
            f"module={details['module_type']} decline={reason} "
            f"training={details['training']} requires_grad={details['requires_grad']} "
            f"dtype={','.join(details['dtypes']) or 'none'} alias={details['alias']} "
            f"sig={details['signature']}",
            file=sys.stderr,
            flush=True,
        )


def get_boltz2_receiver_diagnostics() -> dict[str, Any]:
    """Return a snapshot copy of structured Boltz-2 receiver/decline diagnostics."""
    with _RECEIVER_DIAG_LOCK:
        return {
            "counts": {f"{p}:{o}:{r}": c for (p, o, r), c in sorted(_RECEIVER_DIAG_COUNTS.items())},
            "details": {f"{p}:{o}:{r}": dict(d) for (p, o, r), d in sorted(_RECEIVER_DIAG_DETAILS.items())},
        }


def reset_boltz2_receiver_diagnostics() -> None:
    """Clear recorded Boltz-2 receiver/decline diagnostics."""
    with _RECEIVER_DIAG_LOCK:
        _RECEIVER_DIAG_COUNTS.clear()
        _RECEIVER_DIAG_LOGGED.clear()
        _RECEIVER_DIAG_DETAILS.clear()


def _enter_boltz2_hoist_scope(
    inst: Any,
    fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    trusted_passthrough: bool | None = True,
) -> Any:
    """Enter a parent-scope pair-bias hoist context on ``AtomDiffusion`` calls (lazy import)."""
    import contextlib

    try:
        from ariax_formers.torch.diffusion_graph import (
            hoist_scope_context,
            resolve_parent_hoist_inputs,
        )

        z_pair, extra_bias = resolve_parent_hoist_inputs(fn, inst, args, kwargs)
        if z_pair is None:
            return contextlib.nullcontext()
        return hoist_scope_context(
            z_pair,
            parent_module=inst,
            extra_bias=extra_bias,
            trusted_passthrough=trusted_passthrough,
        )
    except Exception:
        return contextlib.nullcontext()


def _get_diff_graph_runner(inst: Any, *, capture_backend: Any = None) -> Any | None:
    """Return per-instance ``DiffusionGraphRunner`` when enabled via ``AFM_DIFFUSION_GRAPH``."""
    try:
        from ariax_formers.torch.diffusion_graph import DiffusionGraphRunner, diffusion_graph_enabled
    except ImportError:
        return None
    if not diffusion_graph_enabled():
        return None
    with _DIFF_RUNNER_LOCK:
        existing = _DIFF_GRAPH_RUNNERS.get(inst)
        if existing is not None:
            return existing
    try:
        runner = DiffusionGraphRunner(owner=inst, capture_backend=capture_backend)
    except TypeError:
        return None
    with _DIFF_RUNNER_LOCK:
        _DIFF_GRAPH_RUNNERS[inst] = runner
    return runner


def _get_precond_diff_graph_runner(
    inst: Any, *, capture_backend: Any = None, warmup_iters: int = 1
) -> Any | None:
    """Return dedicated ``DiffusionGraphRunner`` for ``AtomDiffusion.preconditioned_network_forward``."""
    try:
        from ariax_formers.torch.diffusion_graph import DiffusionGraphRunner, diffusion_graph_enabled
    except ImportError:
        return None
    if not diffusion_graph_enabled():
        return None
    with _DIFF_RUNNER_LOCK:
        existing = _PRECOND_DIFF_GRAPH_RUNNERS.get(inst)
        if existing is not None:
            return existing
    try:
        runner = DiffusionGraphRunner(
            owner=inst,
            warmup_iters=max(1, int(warmup_iters)),
            capture_backend=capture_backend,
        )
    except TypeError:
        return None
    with _DIFF_RUNNER_LOCK:
        _PRECOND_DIFF_GRAPH_RUNNERS[inst] = runner
    return runner


def _mark_diff_rollout(inst: Any) -> int:
    """Bump sample rollout generation on *inst* and its attached diffusion graph runners."""
    with _DIFF_RUNNER_LOCK:
        try:
            next_gen = int(getattr(inst, "_afm_sample_gen", 0)) + 1
        except (TypeError, ValueError):
            next_gen = 1
        try:
            setattr(inst, "_afm_sample_gen", next_gen)
        except (AttributeError, TypeError):
            pass
        runners = (
            _DIFF_GRAPH_RUNNERS.get(inst),
            _PRECOND_DIFF_GRAPH_RUNNERS.get(inst),
        )
    for runner in runners:
        if runner is not None:
            mark_fn = getattr(runner, "mark_new_rollout", None)
            if callable(mark_fn):
                mark_fn()
    return next_gen


@contextlib.contextmanager
def _diff_rollout_scope(inst: Any) -> Any:
    """Mark a new ``sample()`` rollout and enable rollout fast-path replays on steps 1..N."""
    _mark_diff_rollout(inst)
    with _DIFF_RUNNER_LOCK:
        runners = tuple(
            r
            for r in (_DIFF_GRAPH_RUNNERS.get(inst), _PRECOND_DIFF_GRAPH_RUNNERS.get(inst))
            if r is not None
        )
    entered: list[Any] = []
    for runner in runners:
        begin_fn = getattr(runner, "begin_sample_rollout", None)
        if callable(begin_fn):
            begin_fn()
            entered.append(runner)
    try:
        yield
    finally:
        for runner in entered:
            end_fn = getattr(runner, "end_sample_rollout", None)
            if callable(end_fn):
                end_fn()


def _record_capture_mask_oracle(
    mod: Any, seq_mask: Any, sm_cls: str, all_same: bool | None = None
) -> None:
    try:
        from ariax_formers.torch.diffusion_graph import record_capture_mask_classification

        record_capture_mask_classification(
            id(mod), tuple(int(d) for d in seq_mask.shape), seq_mask.dtype, sm_cls, all_same
        )
    except Exception:
        pass


def _lookup_capture_mask_oracle(mod: Any, seq_mask: Any) -> tuple[str, bool | None] | None:
    try:
        from ariax_formers.torch.diffusion_graph import lookup_capture_mask_classification

        return lookup_capture_mask_classification(
            id(mod), tuple(int(d) for d in seq_mask.shape), seq_mask.dtype
        )
    except Exception:
        return None


def _reset_diff_graph_runner(inst: Any) -> None:
    with _DIFF_RUNNER_LOCK:
        runners = [
            _DIFF_GRAPH_RUNNERS.pop(inst, None),
            _PRECOND_DIFF_GRAPH_RUNNERS.pop(inst, None),
        ]
    for runner in runners:
        if runner is not None:
            try:
                runner.reset()
            except Exception:
                pass


def get_diff_graph_stats(inst: Any | None = None) -> dict[str, dict[str, int]]:
    """Return ``DiffusionGraphRunner.stats()`` for ``forward`` and ``preconditioned_network_forward``."""
    with _DIFF_RUNNER_LOCK:
        if inst is not None:
            out: dict[str, dict[str, int]] = {}
            fwd_r = _DIFF_GRAPH_RUNNERS.get(inst)
            if fwd_r is not None:
                out["forward"] = fwd_r.stats()
            pc_r = _PRECOND_DIFF_GRAPH_RUNNERS.get(inst)
            if pc_r is not None:
                out["preconditioned_network_forward"] = pc_r.stats()
            return out
        fwd_list = list(_DIFF_GRAPH_RUNNERS.values())
        pc_list = list(_PRECOND_DIFF_GRAPH_RUNNERS.values())

    def _agg(rs: list[Any]) -> dict[str, int]:
        acc: dict[str, int] = {}
        for r in rs:
            for k, v in r.stats().items():
                if isinstance(v, int):
                    acc[k] = acc.get(k, 0) + v
        return acc

    res: dict[str, dict[str, int]] = {}
    if fwd_list:
        res["forward"] = _agg(fwd_list)
    if pc_list:
        res["preconditioned_network_forward"] = _agg(pc_list)
    return res


def _get_pair_bias_hoist_cache() -> Any:
    """Return Track C ``PairBiasHoistCache`` singleton when merged, else inline fallback."""
    global _GLOBAL_PAIR_BIAS_CACHE
    with _PAIR_BIAS_CACHE_LOCK:
        if _GLOBAL_PAIR_BIAS_CACHE is not None:
            return _GLOBAL_PAIR_BIAS_CACHE
        try:
            from ariax_formers.torch.diffusion_graph import PairBiasHoistCache

            _GLOBAL_PAIR_BIAS_CACHE = PairBiasHoistCache()
        except ImportError:
            _GLOBAL_PAIR_BIAS_CACHE = _FallbackPairBiasHoistCache()
        return _GLOBAL_PAIR_BIAS_CACHE


def _hoist_cache_get_or_compute(
    cache: Any,
    owner: Any | None,
    cache_key: str,
    z: Any,
    compute_fn: Any,
    *,
    extra_attn_bias: Any = None,
    seq_mask: Any = None,
    slab: Any = None,
    extra_sources: Any = None,
    use_e4m3: bool = False,
    n_blocks: int = 0,
    h_s: int = 0,
    generation: Any = None,
    allow_inference: bool = False,
    source_layout: int | None = None,
    allow_parent_scope: bool | None = None,
) -> Any:
    """Route bias hoisting through owner-aware ``PairBiasHoistCache.get_or_compute``."""
    fn = getattr(cache, "get_or_compute", None)
    if callable(fn):
        kw: dict[str, Any] = dict(
            extra_attn_bias=extra_attn_bias,
            seq_mask=seq_mask,
            slab=slab,
            extra_sources=extra_sources,
            use_e4m3=use_e4m3,
            n_blocks=n_blocks,
            h_s=h_s,
            generation=generation,
        )
        if allow_parent_scope is not None:
            kw["allow_parent_scope"] = allow_parent_scope
        if allow_inference or source_layout is not None:
            try:
                return fn(
                    owner,
                    cache_key,
                    z,
                    compute_fn,
                    allow_inference=allow_inference,
                    source_layout=source_layout,
                    **kw,
                )
            except TypeError:
                pass
        try:
            return fn(
                owner,
                cache_key,
                z,
                compute_fn,
                **kw,
            )
        except TypeError:
            kw.pop("allow_parent_scope", None)
            return fn(
                owner,
                cache_key,
                z,
                compute_fn,
                **kw,
            )
    return compute_fn()


def _hoist_cache_lookup(cache: Any, key: tuple[Any, ...], builder: Any) -> Any:
    get_or_build = getattr(cache, "get_or_build", None)
    if callable(get_or_build):
        return get_or_build(key, builder)
    return builder()


_RAW_APB_PAIR_SUFFIXES: tuple[str, ...] = (
    ".apb.ln_z.w",
    ".apb.ln_z.b",
    ".apb.ln_z_scale",
    ".apb.ln_z_offset",
    ".apb.z.w",
    ".apb.z.b",
    ".apb.z_proj_w",
    ".apb.z_proj_b",
    ".single_apb.ln_z.w",
    ".single_apb.ln_z.b",
    ".single_apb.ln_z_scale",
    ".single_apb.ln_z_offset",
    ".single_apb.z.w",
    ".single_apb.z.b",
    ".single_apb.z_proj_w",
    ".single_apb.z_proj_b",
)

_DIFF_PROJ_SLAB_LOCK = threading.RLock()
_DIFF_PROJ_SLAB_CACHE: weakref.WeakKeyDictionary[Any, OrderedDict[tuple[Any, ...], tuple[Any, int]]] = (
    weakref.WeakKeyDictionary()
)


def _strip_raw_apb_pair_weights(weights: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of *weights* omitting raw APB pair norm/projection tensors.

    Required when packing a ``c_z=0`` ``SINGLE_PRECOMPUTED_BIAS`` slab (e.g. OpenDDE-v2
    and Protenix-v2 ``AtomTransformer`` after projecting raw pair features once per fold).
    """
    return {
        k: v
        for k, v in weights.items()
        if not k.endswith(_RAW_APB_PAIR_SUFFIXES)
    }


def _get_or_build_stripped_diff_precomp_slab(
    owner: Any,
    params: Sequence[Any],
    weights_fn: Callable[[], Mapping[str, Any]],
    *,
    cache: Any,
    pack_fn: Callable[..., Any],
    pack_kwargs: Mapping[str, Any],
    device: Any,
    arch_id: int,
    precision_policy: str,
    model_kind: int,
    precomp_slab_flags: int,
    allow_inference_cache: bool = False,
    capturing: bool = False,
) -> Any | None:
    """Return cached/built stripped ``c_z=0`` slab for hoisted raw-Z diffusion calls."""
    if capturing:
        return cache.get(
            owner,
            params,
            device=device,
            arch_id=arch_id,
            precision_policy=precision_policy,
            model_kind=model_kind,
            op_flags=int(precomp_slab_flags),
        )
    stripped_kw = dict(pack_kwargs)
    stripped_kw["op_flags"] = int(precomp_slab_flags)
    stripped_kw["c_z"] = 0
    return cache.get_or_build(
        owner,
        params,
        device=device,
        arch_id=arch_id,
        precision_policy=precision_policy,
        model_kind=model_kind,
        op_flags=int(precomp_slab_flags),
        allow_inference_cache=bool(allow_inference_cache),
        builder=lambda: pack_fn(_strip_raw_apb_pair_weights(weights_fn()), **stripped_kw),
    )


def _project_raw_atom_pair_bias_from_tensors(
    weights: Mapping[str, Any],
    pb_in: Any,
    *,
    n_blocks: int,
    c_z: int,
    w_q: int = 32,
    w_k: int = 128,
    eps_norm: float = 1e-5,
) -> Any | None:
    """Project raw atom pair features ``[1|bcast, W, w_q, w_k, C_z]`` to ``[T, W, H, w_q, w_k]``."""
    torch = _require_torch()
    if not isinstance(pb_in, torch.Tensor):
        return None
    if pb_in.ndim == 5 and (int(pb_in.shape[0]) == 1 or pb_in.stride(0) == 0):
        zp = pb_in[0]
    elif pb_in.ndim == 4:
        zp = pb_in
    else:
        return None
    wq = int(w_q or 32)
    wk = int(w_k or 128)
    cz = int(c_z)
    if cz <= 0 or tuple(int(d) for d in zp.shape[1:]) != (wq, wk, cz):
        return None
    try:
        from ariax_formers.torch import ops as torch_ops

        zp_f = zp.float()
        per_blk: list[Any] = []
        for i in range(int(n_blocks)):
            p = f"b{i}"
            zw = weights.get(f"{p}.apb.z.w")
            if zw is None:
                return None
            zb = weights.get(f"{p}.apb.z.b")
            ln_w = weights.get(f"{p}.apb.ln_z.w")
            ln_b = weights.get(f"{p}.apb.ln_z.b")
            zn = torch_ops._norm_f32(
                zp_f, ln_w, ln_b, eps=float(eps_norm), has_offset=(ln_b is not None)
            )
            per_blk.append(torch_ops._linear_f32(zn, zw, zb).permute(0, 3, 1, 2))
        return torch.stack(per_blk, dim=0).to(dtype=pb_in.dtype).contiguous()
    except Exception:
        return None


def _normalize_extra_attn_bias_for_precompute(
    extra_attn_bias: Any,
    *,
    n_blocks: int,
    h_s: int,
    seq_len: int,
) -> tuple[Any | None, Any | None]:
    """Split ``extra_attn_bias`` into ``(kernel_2d_bias, post_fold_bias)``.

    The native ``afm_pf_diff_precompute_biases_v2`` kernel fuses 2D ``[L, L]`` biases
    directly; singleton batch/head wrappers (``[1, L, L]``, ``[1, 1, L, L]``, ``[L, L, 1]``)
    are squeezed losslessly to ``[L, L]``. Multi-head / per-block biases (``[H, L, L]``,
    ``[1, H, L, L]``, ``[T, H, L, L]``) are deferred to ``_fold_extra_attn_bias`` on the
    hoisted ``[T, H, L, L]`` output.
    """
    if extra_attn_bias is None:
        return None, None
    torch = _require_torch()
    if not isinstance(extra_attn_bias, torch.Tensor):
        return None, extra_attn_bias
    eb = extra_attn_bias
    sh = tuple(int(d) for d in eb.shape)
    sl = int(seq_len)
    if eb.ndim == 2 and sh == (sl, sl):
        return eb.contiguous(), None
    if eb.ndim == 3 and sh == (1, sl, sl):
        return eb[0].contiguous(), None
    if eb.ndim == 3 and sh == (sl, sl, 1):
        return eb[..., 0].contiguous(), None
    if eb.ndim == 4 and sh == (1, 1, sl, sl):
        return eb[0, 0].contiguous(), None
    if eb.ndim == 4 and sh[0] > 1 and sh[1:] == (1, sl, sl) and eb.stride(0) == 0:
        return eb[0, 0].contiguous(), None
    if eb.ndim == 5 and sh == (1, 1, 1, sl, sl):
        return eb[0, 0, 0].contiguous(), None
    # Multi-head / per-block extra bias: fold after precompute kernel.
    if eb.ndim == 3 and sh[0] in (1, int(h_s)) and sh[1:] == (sl, sl):
        return None, eb
    if eb.ndim == 4 and sh[0] in (1, int(n_blocks)) and sh[1] in (1, int(h_s)) and sh[2:] == (sl, sl):
        return None, eb
    if eb.ndim == 4 and sh[0] > 1 and sh[1] in (1, int(h_s)) and sh[2:] == (sl, sl) and eb.stride(0) == 0:
        return None, eb[:1]
    if eb.ndim == 5 and sh[0] == 1 and sh[1] in (1, int(n_blocks)) and sh[2] in (1, int(h_s)) and sh[3:] == (sl, sl):
        return None, eb[0]
    return None, eb


def _collect_diff_param_snapshot(owner: Any) -> tuple[tuple[Any, ...], tuple[tuple[int, int, int | None, bool], ...]]:
    """Collect ``(param_tuple, token_tuple)`` for lightweight single-pass epoch validation."""
    params: list[Any] = []
    tokens: list[tuple[int, int, int | None, bool]] = []
    try:
        from ariax_formers.torch.weight_cache import _safe_version

        for iter_name in ("parameters", "buffers"):
            iter_fn = getattr(owner, iter_name, None)
            if callable(iter_fn):
                for p_t in iter_fn():
                    if iter_name == "parameters":
                        params.append(p_t)
                    is_inf, ver = _safe_version(p_t)
                    tokens.append((
                        id(p_t),
                        int(p_t.data_ptr()),
                        None if (is_inf or ver is None) else int(ver),
                        bool(is_inf),
                    ))
    except Exception:
        pass
    return tuple(params), tuple(tokens)


def _diff_param_snapshot_valid(
    owner: Any,
    snap_epoch: int,
    snap_tensors: tuple[Any, ...],
    snap_tokens: tuple[tuple[int, int, int | None, bool], ...],
) -> bool:
    """Verify module epoch + freshly collected parameter/buffer tokens against snapshot.

    Rejects versionless (``is_inference()`` or ``_version is None``) snapshots so
    mutated inference-mode weights are never served stale.
    """
    del snap_tensors
    try:
        from ariax_formers.torch.weight_cache import _module_weight_epoch

        if _module_weight_epoch(owner) != snap_epoch:
            return False
        if not snap_tokens:
            return False
        for tok in snap_tokens:
            if tok[3] or tok[2] is None:
                return False
        _cur_params, cur_tokens = _collect_diff_param_snapshot(owner)
        if not cur_tokens or cur_tokens != snap_tokens:
            return False
        return True
    except Exception:
        return False


def _get_or_build_diff_bias_proj_slab_v2(
    owner: Any,
    weights_fn: Callable[[], Mapping[str, Any]],
    *,
    n_blocks: int,
    c_z: int,
    h_s: int,
    norm_kind: int = 0,
    eps_norm: float = 1e-5,
    device: Any,
    arch_id: int = 0,
    param_tokens: tuple[tuple[int, int, int | None, bool], ...] | None = None,
    epoch: int | None = None,
) -> tuple[Any, int] | None:
    """Build and cache an immutable non-inference ``bias_projection_pack_v2`` slab for raw-Z hoisting."""
    try:
        torch = _require_torch()
        from ariax_formers.torch import ops as torch_ops
        from ariax_formers.torch.weight_cache import (
            _ensure_non_inference_slab,
            _module_weight_epoch,
            is_in_graph_capture,
        )
    except Exception:
        return None
    pack_fn = getattr(torch_ops, "bias_projection_pack_v2", None)
    if not callable(pack_fn):
        return None
    nb = int(n_blocks)
    cz = int(c_z)
    hs = int(h_s)
    if nb <= 0 or cz <= 0 or hs <= 0:
        return None
    if epoch is None:
        try:
            epoch = _module_weight_epoch(owner)
        except Exception:
            epoch = 0
    if param_tokens is None:
        _pt_tensors, param_tokens = _collect_diff_param_snapshot(owner)
    tokens_cacheable = bool(param_tokens) and all(
        (not tok[3]) and (tok[2] is not None) for tok in param_tokens
    )
    key = (
        str(device),
        int(arch_id),
        nb,
        cz,
        hs,
        int(norm_kind),
        float(eps_norm),
        int(epoch),
        param_tokens,
    )
    if tokens_cacheable:
        with _DIFF_PROJ_SLAB_LOCK:
            per_owner = _DIFF_PROJ_SLAB_CACHE.get(owner)
            if per_owner is not None and key in per_owner:
                per_owner.move_to_end(key)
                return per_owner[key]
    if is_in_graph_capture():
        return None
    try:
        with torch.inference_mode(False), torch.no_grad():
            weights = weights_fn()
            w_list: list[dict[str, Any]] = []
            ref_flags: int | None = None
            eff_nk = int(norm_kind)
            for i in range(nb):
                p = f"b{i}"
                zw = weights.get(f"{p}.apb.z.w")
                if zw is None:
                    return None
                zb = weights.get(f"{p}.apb.z.b")
                lns = weights.get(f"{p}.apb.ln_z.w")
                lnb = weights.get(f"{p}.apb.ln_z.b")
                f_i = 0
                entry_d: dict[str, Any] = {"z_proj_w": zw.detach()}
                if eff_nk != 2 and lns is not None:
                    entry_d["ln_z_s"] = lns.detach()
                    f_i |= 1  # AFM_PF_ZP_SCALE
                if eff_nk != 2 and lnb is not None:
                    entry_d["ln_z_b"] = lnb.detach()
                    f_i |= 2  # AFM_PF_ZP_OFFSET
                if zb is not None:
                    entry_d["z_proj_b"] = zb.detach()
                    f_i |= 4  # AFM_PF_ZP_PROJ_BIAS
                if ref_flags is None:
                    ref_flags = f_i
                elif f_i != ref_flags:
                    return None
                w_list.append(entry_d)
            eff_flags = 0 if ref_flags is None else int(ref_flags)
            proj_slab = pack_fn(
                w_list,
                num_blocks=nb,
                c_z=cz,
                h_s=hs,
                norm_kind=eff_nk,
                flags=eff_flags,
                eps=float(eps_norm),
                generation=0,
                device=device,
            )
            proj_slab = _ensure_non_inference_slab(proj_slab)
    except Exception:
        return None
    res = (proj_slab, eff_flags)
    if tokens_cacheable:
        with _DIFF_PROJ_SLAB_LOCK:
            per_owner = _DIFF_PROJ_SLAB_CACHE.get(owner)
            if per_owner is None:
                per_owner = OrderedDict()
                _DIFF_PROJ_SLAB_CACHE[owner] = per_owner
            per_owner[key] = res
            per_owner.move_to_end(key)
            while len(per_owner) > 4:
                per_owner.popitem(last=False)
    return res


def _fold_extra_attn_bias(bias: Any, extra_attn_bias: Any) -> Any | None:
    """Broadcast-add ``extra_attn_bias`` onto *bias*, returning ``None`` on shape mismatch."""
    if extra_attn_bias is None:
        return bias
    torch = _require_torch()
    if not isinstance(bias, torch.Tensor) or not isinstance(extra_attn_bias, torch.Tensor):
        return None
    eb = extra_attn_bias
    try:
        if bias.ndim == 4:
            # Canonical [D, H, L, L]
            while eb.ndim > 4 and int(eb.shape[0]) == 1:
                eb = eb[0]
            while eb.ndim < 4:
                eb = eb.unsqueeze(0)
            if eb.ndim != 4:
                return None
            if tuple(int(d) for d in eb.shape[-2:]) != tuple(int(d) for d in bias.shape[-2:]):
                return None
            for idx in (0, 1):
                if int(eb.shape[idx]) not in (1, int(bias.shape[idx])):
                    return None
            return (bias + eb.to(device=bias.device, dtype=bias.dtype)).contiguous()
        if bias.ndim == 3:
            # Shared 3D [H, L, L] (when shape[-2] == shape[-1]) or non-packed [L, L, H]
            if int(bias.shape[-2]) == int(bias.shape[-1]) and int(bias.shape[0]) != int(bias.shape[1]):
                h_dim, sl = int(bias.shape[0]), int(bias.shape[1])
                if eb.ndim == 4 and int(eb.shape[0]) == 1 and tuple(int(d) for d in eb.shape[2:]) == (sl, sl) and int(eb.shape[1]) in (1, h_dim):
                    eb = eb[0]
                elif eb.ndim == 2 and tuple(int(d) for d in eb.shape) == (sl, sl):
                    eb = eb.unsqueeze(0)
                elif eb.ndim == 3 and int(eb.shape[0]) in (1, h_dim) and tuple(int(d) for d in eb.shape[1:]) == (sl, sl):
                    pass
                else:
                    return None
                return (bias + eb.to(device=bias.device, dtype=bias.dtype)).contiguous()
            if eb.ndim == 2 and tuple(int(d) for d in eb.shape) == tuple(int(d) for d in bias.shape[:2]):
                eb = eb.unsqueeze(-1)
            elif eb.ndim == 3 and tuple(int(d) for d in eb.shape[:2]) == tuple(int(d) for d in bias.shape[:2]):
                if int(eb.shape[2]) not in (1, int(bias.shape[2])):
                    return None
            elif eb.ndim == 3 and int(eb.shape[0]) == 1 and tuple(int(d) for d in eb.shape[1:]) == tuple(int(d) for d in bias.shape[:2]):
                eb = eb[0].unsqueeze(-1)
            elif eb.ndim == 4 and int(eb.shape[0]) == 1 and int(eb.shape[1]) in (1, int(bias.shape[2])) and tuple(int(d) for d in eb.shape[2:]) == tuple(int(d) for d in bias.shape[:2]):
                eb = eb[0].permute(1, 2, 0)
            else:
                return None
            return (bias + eb.to(device=bias.device, dtype=bias.dtype)).contiguous()
    except Exception:
        return None
    return None


def _has_diff_precompute_op() -> bool:
    try:
        from ariax_formers.torch import ops as torch_ops

        if callable(getattr(torch_ops, "diff_precompute_biases_v2", None)):
            return True
        if callable(getattr(torch_ops, "diff_precompute_biases", None)):
            return True
        torch = _require_torch()
        ns = getattr(getattr(torch, "ops", None), "ariax_formers", None)
        return callable(getattr(ns, "diff_precompute_biases_v2", None)) or callable(
            getattr(ns, "diff_precompute_biases", None)
        )
    except Exception:
        return False


def _try_diff_precompute_biases(
    z: Any,
    weight_slab: Any,
    cublas_ws: Any,
    *,
    model_kind: int,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    eps_norm: float = 1e-5,
    use_e4m3: bool = False,
    extra_attn_bias: Any = None,
    seq_mask: Any = None,
    pair_mask: Any = None,
    projection_slab: Any = None,
    source_layout: int | None = None,
    z_channels: int = 0,
    proj_flags: int = 5,
    norm_kind: int = 0,
    mask_bias: float | None = None,
) -> Any | None:
    try:
        from ariax_formers.torch import ops as torch_ops

        seq_len = (
            int(z.shape[2])
            if (source_layout == 2 and z.ndim == 4)
            else (int(z.shape[1]) if z.ndim == 4 else int(z.shape[0]))
        )
        eb_2d, eb_post = _normalize_extra_attn_bias_for_precompute(
            extra_attn_bias,
            n_blocks=int(n_blocks),
            h_s=int(h_s),
            seq_len=seq_len,
        )
        fn_v2 = getattr(torch_ops, "diff_precompute_biases_v2", None)
        fn_v1 = getattr(torch_ops, "diff_precompute_biases", None)
        use_v2 = callable(fn_v2) and (
            projection_slab is not None or source_layout in (1, 2)
        )
        if use_v2:
            eff_slab = projection_slab if projection_slab is not None else weight_slab
            out = fn_v2(
                z,
                eff_slab,
                cublas_ws,
                model_kind=model_kind,
                op_flags=op_flags,
                n_blocks=n_blocks,
                h_s=h_s,
                eps_norm=eps_norm,
                use_e4m3=use_e4m3,
                extra_attn_bias=eb_2d,
                seq_mask=seq_mask,
                pair_mask=pair_mask,
                source_layout=source_layout,
                z_channels=z_channels,
                proj_flags=proj_flags,
                norm_kind=norm_kind,
                mask_bias=mask_bias,
            )
        elif callable(fn_v1):
            out = fn_v1(
                z,
                weight_slab,
                cublas_ws,
                model_kind=model_kind,
                op_flags=op_flags,
                n_blocks=n_blocks,
                h_s=h_s,
                eps_norm=eps_norm,
                use_e4m3=use_e4m3,
                extra_attn_bias=eb_2d,
                seq_mask=seq_mask,
            )
        elif callable(fn_v2):
            out = fn_v2(
                z,
                weight_slab,
                cublas_ws,
                model_kind=model_kind,
                op_flags=op_flags,
                n_blocks=n_blocks,
                h_s=h_s,
                eps_norm=eps_norm,
                use_e4m3=use_e4m3,
                extra_attn_bias=eb_2d,
                seq_mask=seq_mask,
            )
        else:
            return None
        if eb_post is None:
            return out
        if isinstance(out, tuple):
            folded = _fold_extra_attn_bias(out[0], eb_post)
            if folded is None:
                return None
            return (folded, *out[1:])
        return _fold_extra_attn_bias(out, eb_post)
    except Exception:
        return None


def _try_atom_transformer_fwd(
    a: Any,
    s_cond: Any,
    pair_bias_or_z: Any,
    atom_mask: Any,
    weight_slab: Any,
    cublas_ws: Any,
    *,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    w_q: int = 32,
    w_k: int = 128,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    attn_mask_bias: float = -1e9,
) -> Any | None:
    try:
        from ariax_formers.torch import ops as torch_ops

        fn = getattr(torch_ops, "atom_transformer_fwd", None)
        if not callable(fn):
            return None
        return fn(
            a,
            s_cond,
            pair_bias_or_z,
            atom_mask,
            weight_slab,
            cublas_ws,
            op_flags=op_flags,
            n_blocks=n_blocks,
            h_s=h_s,
            d_s=d_s,
            w_q=w_q,
            w_k=w_k,
            single_trans_hidden=single_trans_hidden,
            eps_norm=eps_norm,
            attn_mask_bias=attn_mask_bias,
        )
    except Exception:
        return None


def _try_atom_swa_transformer_fwd(
    a: Any,
    mod_6way: Any,
    rope_cos: Any,
    rope_sin: Any,
    atom_mask: Any,
    weight_slab: Any,
    cublas_ws: Any,
    *,
    op_flags: int,
    n_blocks: int,
    h_s: int,
    d_s: int,
    half_window: int = 64,
    single_trans_hidden: int = 0,
    eps_norm: float = 1e-5,
    has_gate: bool = False,
) -> Any | None:
    try:
        from ariax_formers.torch import ops as torch_ops

        fn = getattr(torch_ops, "atom_swa_transformer_fwd", None)
        if not callable(fn):
            return None
        return fn(
            a,
            mod_6way,
            rope_cos,
            rope_sin,
            atom_mask,
            weight_slab,
            cublas_ws,
            op_flags=op_flags,
            n_blocks=n_blocks,
            h_s=h_s,
            d_s=d_s,
            half_window=half_window,
            single_trans_hidden=single_trans_hidden,
            eps_norm=eps_norm,
            has_gate=bool(has_gate),
        )
    except Exception:
        return None


def _try_kabsch_align_fwd(x_src: Any, x_tgt: Any, weights: Any) -> Any | None:
    """Invoke sync-free ``kabsch_align_fwd`` when available and safe (returns ``None`` to fail open)."""
    if not native_trunk_enabled():
        return None
    torch = _require_torch()
    if not all(isinstance(t, torch.Tensor) for t in (x_src, x_tgt, weights)):
        return None
    # Strictly require ALL tensors to reside on the exact same device.
    if x_src.device != x_tgt.device or x_src.device != weights.device:
        return None
    if x_src.ndim not in (2, 3) or int(x_src.shape[-1]) != 3 or tuple(x_tgt.shape) != tuple(x_src.shape):
        return None
    if x_src.numel() == 0:
        return None
    bsz = 1 if x_src.ndim == 2 else int(x_src.shape[0])
    n_pts = int(x_src.shape[-2])
    if weights.ndim == 1:
        if int(weights.shape[0]) != n_pts:
            return None
    elif weights.ndim == 2:
        if int(weights.shape[0]) not in (1, bsz) or int(weights.shape[1]) != n_pts:
            return None
    else:
        return None
    if _autograd_active(torch) and any(t.requires_grad for t in (x_src, x_tgt, weights)):
        return None
    if x_src.is_cuda:
        if (
            x_src.dtype != torch.float32
            or x_tgt.dtype != torch.float32
            or weights.dtype != torch.float32
            or not x_src.is_contiguous()
            or not x_tgt.is_contiguous()
            or not weights.is_contiguous()
        ):
            return None
    else:
        if (
            x_src.dtype != torch.float32
            or x_tgt.dtype != torch.float32
            or not (weights.is_floating_point() or weights.dtype == torch.bool)
        ):
            return None
        # Zero CUDA sync cost on CPU: match upstream FP64 SVD on non-finite / negative weights.
        w_f = weights.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(w_f).all().item()) or bool((w_f < 0.0).any().item()):
            return None
        if not (
            bool(torch.isfinite(x_src.detach()).all().item())
            and bool(torch.isfinite(x_tgt.detach()).all().item())
        ):
            return None
    try:
        from ariax_formers.torch import ops as torch_ops

        fn = getattr(torch_ops, "kabsch_align_fwd", None)
        if not callable(fn):
            return None
        return fn(x_src, x_tgt, weights)
    except Exception:
        return None


def _has_diff_edm_v2_ops() -> bool:
    """Return ``True`` when optional Track W13-A ``diff_edm_pre_v2`` / ``diff_edm_post_v2`` ops exist."""
    try:
        from ariax_formers.torch import ops as torch_ops

        if callable(getattr(torch_ops, "diff_edm_pre_v2", None)) and callable(
            getattr(torch_ops, "diff_edm_post_v2", None)
        ):
            return True
        torch = _require_torch()
        ns = getattr(getattr(torch, "ops", None), "ariax_formers", None)
        return callable(getattr(ns, "diff_edm_pre_v2", None)) and callable(
            getattr(ns, "diff_edm_post_v2", None)
        )
    except Exception:
        return False


def _try_diff_edm_pre_v2(*args: Any, **kwargs: Any) -> Any | None:
    """Invoke optional ``torch.ops.ariax_formers.diff_edm_pre_v2`` if available (else ``None``)."""
    if not native_trunk_enabled():
        return None
    torch = _require_torch()
    if _autograd_active(torch):
        return None
    try:
        from ariax_formers.torch import ops as torch_ops

        fn = getattr(torch_ops, "diff_edm_pre_v2", None)
        if not callable(fn):
            ns = getattr(getattr(torch, "ops", None), "ariax_formers", None)
            fn = getattr(ns, "diff_edm_pre_v2", None)
        if not callable(fn):
            return None
        return fn(*args, **kwargs)
    except Exception:
        return None


def _try_diff_edm_post_v2(*args: Any, **kwargs: Any) -> Any | None:
    """Invoke optional ``torch.ops.ariax_formers.diff_edm_post_v2`` if available (else ``None``)."""
    if not native_trunk_enabled():
        return None
    torch = _require_torch()
    if _autograd_active(torch):
        return None
    try:
        from ariax_formers.torch import ops as torch_ops

        fn = getattr(torch_ops, "diff_edm_post_v2", None)
        if not callable(fn):
            ns = getattr(getattr(torch, "ops", None), "ariax_formers", None)
            fn = getattr(ns, "diff_edm_post_v2", None)
        if not callable(fn):
            return None
        return fn(*args, **kwargs)
    except Exception:
        return None


_ATOM_DIFF_DYNAMIC_KWARGS: frozenset[str] = frozenset({
    "r_noisy",
    "x_noisy",
    "noised_atom_coords",
    "times",
    "sigma",
    "t_hat",
    "t_hat_noise_level",
    "timestep",
    "step_idx",
})


def _contains_versionless_tensor(val: Any, torch: Any, _seen: set[int] | None = None) -> bool:
    if isinstance(val, torch.Tensor):
        try:
            from ariax_formers.torch.diffusion_graph import _safe_version

            is_inf, ver = _safe_version(val)
            return bool(is_inf or ver is None)
        except Exception:
            return bool(val.is_inference() or getattr(val, "_version", None) is None)
    if isinstance(val, functools.partial):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            return any(_contains_versionless_tensor(x, torch, seen) for x in val.args) or any(
                _contains_versionless_tensor(v, torch, seen) for v in val.keywords.values()
            )
        finally:
            seen.remove(oid)
    if isinstance(val, (tuple, list, dict)):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            items = val.values() if isinstance(val, dict) else val
            return any(_contains_versionless_tensor(x, torch, seen) for x in items)
        finally:
            seen.remove(oid)
    return False


def _contains_tensor(val: Any, torch: Any, _seen: set[int] | None = None) -> bool:
    if isinstance(val, torch.Tensor):
        return True
    if isinstance(val, functools.partial):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            return any(_contains_tensor(x, torch, seen) for x in val.args) or any(
                _contains_tensor(v, torch, seen) for v in val.keywords.values()
            )
        finally:
            seen.remove(oid)
    if isinstance(val, (tuple, list, dict)):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            items = val.values() if isinstance(val, dict) else val
            return any(_contains_tensor(x, torch, seen) for x in items)
        finally:
            seen.remove(oid)
    return False


def _has_mismatched_device_tensor(val: Any, target_device: Any, torch: Any, _seen: set[int] | None = None) -> bool:
    if isinstance(val, torch.Tensor):
        return val.device != target_device
    if isinstance(val, functools.partial):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            return any(_has_mismatched_device_tensor(x, target_device, torch, seen) for x in val.args) or any(
                _has_mismatched_device_tensor(v, target_device, torch, seen) for v in val.keywords.values()
            )
        finally:
            seen.remove(oid)
    if isinstance(val, (tuple, list, dict)):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return True
        seen.add(oid)
        try:
            items = val.values() if isinstance(val, dict) else val
            return any(_has_mismatched_device_tensor(x, target_device, torch, seen) for x in items)
        finally:
            seen.remove(oid)
    return False


def _has_live_precond_hooks(mod: Any) -> bool:
    """Return True if *mod* has live forward/pre-forward hooks or any descendant has live hooks."""
    d = getattr(mod, "__dict__", None)
    if isinstance(d, dict) and (d.get("_forward_pre_hooks") or d.get("_forward_hooks")):
        return True
    return _module_has_live_descendant_hooks(mod)


_SAFE_DICT_KEY_TYPES = (str, int, float, bool, type(None), tuple)


class _OpaqueMetadataRead(Exception):
    """Raised when a graph-captured step accesses an omitted opaque non-tensor metadata key."""


class _ReadTrackingOverlay(dict):
    """Lightweight dict overlay trapping reads of omitted non-tensor metadata keys."""

    def __init__(
        self,
        base: Mapping[Any, Any],
        opaque_keys: frozenset[Any],
        read_log: list[Any],
    ) -> None:
        super().__init__(base)
        self._opaque_keys = opaque_keys
        self._read_log = read_log

    def _mark_opaque(self, key: Any) -> None:
        self._read_log.append(key)

    def _trap(self, key: Any) -> Any:
        self._mark_opaque(key)
        raise _OpaqueMetadataRead(f"opaque metadata key read: {key!r}")

    def _trap_enumerate(self) -> Any:
        return self._trap("<enumerate>")

    def __getitem__(self, key: Any) -> Any:
        if key in self._opaque_keys:
            self._trap(key)
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        if key in self._opaque_keys:
            self._trap(key)
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        if key in self._opaque_keys:
            return True
        return super().__contains__(key)

    def __bool__(self) -> bool:
        return bool(self._opaque_keys) or (dict.__len__(self) > 0)

    def __iter__(self) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__iter__()

    def __reversed__(self) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__reversed__()

    def __len__(self) -> int:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__len__()

    def keys(self) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().keys()

    def items(self) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().items()

    def values(self) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().values()

    def copy(self) -> dict[Any, Any]:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().copy()

    def __eq__(self, other: object) -> bool:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__ne__(other)

    def pop(self, key: Any, *default: Any) -> Any:
        if key in self._opaque_keys:
            self._trap(key)
        if self._opaque_keys:
            self._trap_enumerate()
        return super().pop(key, *default)

    def popitem(self) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().popitem()

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key in self._opaque_keys:
            self._trap(key)
        if self._opaque_keys:
            self._trap_enumerate()
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        if self._opaque_keys:
            self._trap_enumerate()
        super().update(*args, **kwargs)

    def clear(self) -> None:
        if self._opaque_keys:
            self._trap_enumerate()
        super().clear()

    def __or__(self, other: Any) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__or__(other)

    def __ror__(self, other: Any) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__ror__(other)

    def __ior__(self, other: Any) -> Any:
        if self._opaque_keys:
            self._trap_enumerate()
        return super().__ior__(other)


def _is_graph_safe_scalar(val: Any) -> bool:
    return val is None or isinstance(val, (bool, int, float, str, bytes))


def _classify_graph_leaf(
    val: Any,
    torch: Any,
    _seen: set[int] | None = None,
) -> tuple[bool, bool]:
    """Return ``(has_tensor, is_graph_safe)`` for a tree leaf or container."""
    if _is_graph_safe_scalar(val):
        return False, True
    if isinstance(val, torch.Tensor):
        return True, True
    if isinstance(val, functools.partial):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return False, False
        seen.add(oid)
        try:
            has_a, ok_a = _classify_graph_leaf(val.args, torch, seen)
            has_k, ok_k = _classify_graph_leaf(val.keywords or {}, torch, seen)
            if ok_a and ok_k:
                # Preserve tensor presence so functools.partial with captured tensors
                # (e.g. Boltz 2.2.1 diffusion_conditioning["to_keys"]) routes into
                # semi_part / dyn_part where DiffusionGraphRunner natively owns and
                # syncs its tensor leaves across rollouts without forcing re-capture.
                return bool(has_a or has_k), True
            return False, False
        finally:
            seen.remove(oid)
    if callable(val) and not isinstance(val, torch.nn.Module):
        return False, True
    if isinstance(val, (list, tuple, dict)):
        seen = set() if _seen is None else _seen
        oid = id(val)
        if oid in seen:
            return False, False
        seen.add(oid)
        has_t = False
        try:
            if isinstance(val, dict):
                for dk, dv in val.items():
                    if not isinstance(dk, _SAFE_DICT_KEY_TYPES):
                        return False, False
                    ct, cok = _classify_graph_leaf(dv, torch, seen)
                    if not cok:
                        return False, False
                    has_t = has_t or ct
            else:
                for item in val:
                    ct, cok = _classify_graph_leaf(item, torch, seen)
                    if not cok:
                        return False, False
                    has_t = has_t or ct
        finally:
            seen.remove(oid)
        return has_t, True
    return False, False


def _split_mixed_mapping_for_graph(
    mapping: Mapping[Any, Any],
    torch: Any,
) -> tuple[dict[Any, Any], dict[Any, Any], frozenset[Any]]:
    """Split a mixed mapping into ``(semi_tensors, safe_static, opaque_keys)``."""
    semi_part: dict[Any, Any] = {}
    static_part: dict[Any, Any] = {}
    opaque_keys: set[Any] = set()
    for mk, mv in mapping.items():
        if not isinstance(mk, _SAFE_DICT_KEY_TYPES):
            opaque_keys.add(mk)
            continue
        has_t, is_safe = _classify_graph_leaf(mv, torch)
        if not is_safe:
            opaque_keys.add(mk)
        elif has_t:
            semi_part[mk] = mv
        else:
            static_part[mk] = mv
    return semi_part, static_part, frozenset(opaque_keys)


def _partition_atom_diffusion_inputs(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    opaque_out: dict[str, frozenset[Any]] | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any], dict[str, Any]]:
    torch = _require_torch()
    dyn_kw: dict[str, Any] = {}
    static_kw: dict[str, Any] = {}
    for k, v in kwargs.items():
        if (
            opaque_out is not None
            and isinstance(v, dict)
            and k in ("feats", "network_condition_kwargs", "input_feature_dict")
        ):
            semi_p, static_p, op_keys = _split_mixed_mapping_for_graph(v, torch)
            if op_keys:
                opaque_out[k] = op_keys
                static_kw[f"__mixed_static__{k}"] = static_p
                static_kw[f"__mixed_opaque__{k}"] = tuple(sorted(str(x) for x in op_keys))
                if semi_p:
                    dyn_kw[f"__mixed_semi__{k}"] = semi_p
                continue
        if k in _ATOM_DIFF_DYNAMIC_KWARGS or _contains_versionless_tensor(v, torch):
            dyn_kw[k] = v
        else:
            static_kw[k] = v
    return args, dyn_kw, static_kw


def _reconstruct_mixed_kwargs(
    all_kw: Mapping[str, Any],
    opaque_map: Mapping[str, frozenset[Any]],
    read_log: list[Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    mixed_semi: dict[str, dict[Any, Any]] = {}
    mixed_static: dict[str, dict[Any, Any]] = {}
    for k, v in all_kw.items():
        if k.startswith("__mixed_semi__"):
            mixed_semi[k[len("__mixed_semi__") :]] = dict(v)
        elif k.startswith("__mixed_static__"):
            mixed_static[k[len("__mixed_static__") :]] = dict(v)
        elif k.startswith("__mixed_opaque__"):
            continue
        else:
            out[k] = v
    for orig_k, op_keys in opaque_map.items():
        merged: dict[Any, Any] = {}
        merged.update(mixed_static.get(orig_k, {}))
        merged.update(mixed_semi.get(orig_k, {}))
        out[orig_k] = _ReadTrackingOverlay(merged, op_keys, read_log)
    return out


def _promote_sigma_scalar(sigma: Any, ref_tensor: Any, torch: Any) -> Any:
    """Promote scalar ``float``/``int`` or 0-D/1-elem cross-device ``sigma`` onto ``ref_tensor.device``."""
    if isinstance(sigma, (float, int)) and not isinstance(sigma, bool):
        sigma_dt = (
            torch.float32
            if ref_tensor.dtype in (torch.float16, torch.bfloat16)
            else (ref_tensor.dtype if ref_tensor.is_floating_point() else torch.float32)
        )
        sigma_shape = (int(ref_tensor.shape[0]),) if ref_tensor.ndim >= 2 else (1,)
        return torch.full(sigma_shape, float(sigma), dtype=sigma_dt, device=ref_tensor.device)
    if isinstance(sigma, torch.Tensor) and sigma.device != ref_tensor.device and int(sigma.numel()) <= 1:
        return sigma.detach().to(device=ref_tensor.device)
    return sigma


def _partition_preconditioned_inputs(
    bind_fn: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    torch: Any,
    *,
    opaque_out: dict[str, frozenset[Any]] | None = None,
) -> tuple[
    tuple[Any, ...],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    list[tuple[str, bool]],
    bool,
] | None:
    """Partition ``preconditioned_network_forward`` inputs into dynamic, semi-static, and static.

    Returns ``(dyn_args, dyn_kw, semi_kw, static_kw, pos_order, has_nc)`` or ``None``
    when the call should fail open to eager execution (e.g., ``training=True`` or
    missing tensor ``noised_atom_coords``).
    """
    sig = None
    try:
        from ariax_formers.torch.diffusion_graph import _get_cached_sig

        sig = _get_cached_sig(bind_fn)
    except Exception:
        sig = None
    if sig is None:
        try:
            sig = inspect.signature(bind_fn)
        except (TypeError, ValueError):
            sig = None

    if sig is not None:
        params = list(sig.parameters.values())
        wants_self = bool(
            not isinstance(bind_fn, types.MethodType)
            and not (isinstance(bind_fn, functools.partial) and bind_fn.args and bind_fn.args[0] is inst)
            and params
            and params[0].kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and params[0].name in ("self", "cls")
        )
        try:
            bound = sig.bind_partial(inst, *args, **kwargs) if wants_self else sig.bind_partial(*args, **kwargs)
        except TypeError:
            return None
        items: dict[str, Any] = dict(bound.arguments)
        if wants_self and params:
            items.pop(params[0].name, None)
        if any(
            p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) and p.name in items
            for p in params
        ):
            return None
        pos_only_names = [p.name for p in params if p.kind == inspect.Parameter.POSITIONAL_ONLY and (not wants_self or p.name != params[0].name)]
    else:
        return None

    if bool(items.get("training", False)):
        return None

    coords_key = "noised_atom_coords" if "noised_atom_coords" in items else None
    sigma_key = "sigma" if "sigma" in items else None
    if coords_key is None or not isinstance(items.get(coords_key), torch.Tensor):
        return None
    coords_t = items[coords_key]

    dyn_args: list[Any] = []
    dyn_kw: dict[str, Any] = {}
    semi_kw: dict[str, Any] = {}
    static_kw: dict[str, Any] = {}
    pos_order: list[tuple[str, bool]] = []
    has_nc = "network_condition_kwargs" in items and isinstance(items["network_condition_kwargs"], Mapping)

    if sigma_key is not None:
        items[sigma_key] = _promote_sigma_scalar(items[sigma_key], coords_t, torch)

    for name, val in items.items():
        if name == "network_condition_kwargs" and has_nc:
            nc_semi: dict[str, Any] = {}
            nc_static: dict[str, Any] = {}
            for nk, nv in val.items():
                if opaque_out is not None and isinstance(nv, dict):
                    sub_semi, sub_static, sub_op = _split_mixed_mapping_for_graph(nv, torch)
                    if sub_op:
                        opaque_out[f"nc:{nk}"] = sub_op
                        if sub_semi:
                            nc_semi[f"__mixed_semi__{nk}"] = sub_semi
                        nc_static[f"__mixed_static__{nk}"] = sub_static
                        nc_static[f"__mixed_opaque__{nk}"] = tuple(sorted(str(x) for x in sub_op))
                        continue
                if _contains_tensor(nv, torch):
                    nc_semi[nk] = nv
                else:
                    nc_static[nk] = nv
            if nc_semi:
                semi_kw["__nc_semi__"] = nc_semi
            if nc_static:
                static_kw["__nc_static__"] = nc_static
            if name in pos_only_names:
                pos_order.append((name, True))
            continue
        if name == coords_key or name == sigma_key:
            if name in pos_only_names:
                dyn_args.append(val)
                pos_order.append((name, True))
            elif isinstance(val, torch.Tensor):
                dyn_kw[name] = val
            else:
                static_kw[name] = val
            continue
        if opaque_out is not None and isinstance(val, dict):
            sub_semi, sub_static, sub_op = _split_mixed_mapping_for_graph(val, torch)
            if sub_op:
                opaque_out[name] = sub_op
                if sub_semi:
                    semi_kw[f"__mixed_semi__{name}"] = sub_semi
                static_kw[f"__mixed_static__{name}"] = sub_static
                static_kw[f"__mixed_opaque__{name}"] = tuple(sorted(str(x) for x in sub_op))
                if name in pos_only_names:
                    pos_order.append((name, True))
                continue
        if _contains_tensor(val, torch):
            semi_kw[name] = val
        else:
            static_kw[name] = val
        if name in pos_only_names:
            pos_order.append((name, True))

    if coords_t.device.type == "cuda" and (
        _has_mismatched_device_tensor(dyn_args, coords_t.device, torch)
        or _has_mismatched_device_tensor(dyn_kw, coords_t.device, torch)
    ):
        return None

    return tuple(dyn_args), dyn_kw, semi_kw, static_kw, pos_order, has_nc


def _build_precond_call(
    d_args: tuple[Any, ...],
    all_kw: dict[str, Any],
    pos_order: list[tuple[str, bool]],
    has_nc: bool,
    *,
    opaque_map: Mapping[str, frozenset[Any]] | None = None,
    read_log: list[Any] | None = None,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Reconstruct ``(args, kwargs)`` for ``preconditioned_network_forward`` from partitioned buffers."""
    op_map = opaque_map or {}
    rlog = read_log if read_log is not None else []
    top_op = {k: v for k, v in op_map.items() if not k.startswith("nc:")}
    nc_op = {k[3:]: v for k, v in op_map.items() if k.startswith("nc:")}
    raw_top = {
        k: v for k, v in all_kw.items() if k not in ("__nc_semi__", "__nc_static__")
    }
    call_kw: dict[str, Any] = _reconstruct_mixed_kwargs(raw_top, top_op, rlog) if top_op else raw_top
    if has_nc:
        nc_merged: dict[str, Any] = {}
        nc_st = all_kw.get("__nc_static__")
        if isinstance(nc_st, Mapping):
            nc_merged.update(nc_st)
        nc_sm = all_kw.get("__nc_semi__")
        if isinstance(nc_sm, Mapping):
            nc_merged.update(nc_sm)
        if nc_op:
            nc_merged = _reconstruct_mixed_kwargs(nc_merged, nc_op, rlog)
        call_kw["network_condition_kwargs"] = nc_merged
    if not pos_order:
        return d_args, call_kw
    call_args: list[Any] = []
    pos_idx = 0
    for pname, _is_pos in pos_order:
        if pname in call_kw:
            call_args.append(call_kw.pop(pname))
        elif pos_idx < len(d_args):
            call_args.append(d_args[pos_idx])
            pos_idx += 1
    while pos_idx < len(d_args):
        call_args.append(d_args[pos_idx])
        pos_idx += 1
    return tuple(call_args), call_kw


def patch_atom_diffusion_module(
    mod: Any,
    *,
    plugin_name: str = "boltz2",
    orig_registry: weakref.WeakKeyDictionary[Any, Any] | None = None,
    strict: bool = False,
    capture_backend: Any = None,
) -> PatchResult:
    """Wrap a Layer-2 ``AtomDiffusion`` module with outer whole-step ``DiffusionGraphRunner``.

    Captures the complete denoising step (``[pre -> score_network -> post]``, never a
    single inner op) on both ``forward`` and ``preconditioned_network_forward``
    (with dedicated runners so they never collide) and optionally delegates pre/post
    EDM math when ``diff_edm_pre_v2`` / ``diff_edm_post_v2`` are available on
    ``torch.ops.ariax_formers``.
    """
    torch = _require_torch()
    fwd_already_ours = is_instance_method_patched(mod, "forward", owner_plugin=plugin_name)
    precond_callable = callable(getattr(mod, "preconditioned_network_forward", None))
    precond_already_ours = is_instance_method_patched(
        mod, "preconditioned_network_forward", owner_plugin=plugin_name
    )
    if fwd_already_ours and (not precond_callable or precond_already_ours):
        syms = [f"{type(mod).__name__}.forward"]
        if precond_already_ours:
            syms.append(f"{type(mod).__name__}.preconditioned_network_forward")
        if is_instance_method_patched(mod, "sample", owner_plugin=plugin_name):
            syms.append(f"{type(mod).__name__}.sample")
        return PatchResult(
            plugin_name,
            active=True,
            reason="already_patched",
            patched_symbols=tuple(syms),
        )
    if not fwd_already_ours and is_instance_method_patched(mod, "forward"):
        return PatchResult(plugin_name, active=False, reason="already_owned_by_other_plugin")
    runner = _get_diff_graph_runner(mod, capture_backend=capture_backend)
    if runner is None:
        return PatchResult(plugin_name, active=False, reason="diffusion_graph_disabled")

    patched_syms: list[str] = []
    installed = fwd_already_ours
    if not fwd_already_ours:
        orig_token = _capture_orig_forward(mod)
        orig_kind = _capture_orig_kind(mod, "forward")

        def _wrapper_factory(orig_attr: Any) -> Any:
            target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

            def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
                if (
                    not native_trunk_enabled()
                    or getattr(self_mod, "training", False)
                    or _autograd_active(torch)
                ):
                    return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)
                active_runner = _get_diff_graph_runner(self_mod, capture_backend=capture_backend)
                bind_fn, _ = _get_orig_sig_target(orig_attr, orig_kind, self_mod)
                if active_runner is None:
                    with _enter_boltz2_hoist_scope(self_mod, bind_fn, args, kwargs):
                        return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)
                try:
                    from ariax_formers.torch.weight_cache import _module_weight_epoch

                    epoch_key: tuple[Any, ...] = (id(self_mod), _module_weight_epoch(self_mod))
                except Exception:
                    epoch_key = (id(self_mod), 0)
                opaque_map: dict[str, frozenset[Any]] = {}
                dyn_args, dyn_kw, static_kw = _partition_atom_diffusion_inputs(
                    args, kwargs, opaque_out=opaque_map
                )
                read_log: list[Any] = []

                def _atom_diff_step(*da: Any, **dk: Any) -> Any:
                    eff_kw = _reconstruct_mixed_kwargs(dk, opaque_map, read_log) if opaque_map else dk
                    return _invoke_orig_attr(orig_attr, orig_kind, self_mod, da, eff_kw)

                with _enter_boltz2_hoist_scope(self_mod, bind_fn, args, kwargs):
                    try:
                        step_out = active_runner.run_step(
                            _atom_diff_step,
                            dyn_args,
                            dynamic_kwargs=dyn_kw,
                            static_kwargs=static_kw,
                            epoch_key=epoch_key,
                            clone_output=True,
                            weight_module=self_mod,
                        )
                    except _OpaqueMetadataRead:
                        return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)
                    if read_log:
                        return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)
                    return step_out

            if callable(target_for_meta):
                try:
                    functools.update_wrapper(_wrapped, target_for_meta)
                except Exception:
                    pass
            return _wrapped

        installed = patch_instance_method(
            mod, "forward", _wrapper_factory, owner_plugin=plugin_name, strict=strict
        )
        if installed:
            if orig_registry is not None:
                orig_registry[mod] = orig_token
            patched_syms.append(f"{type(mod).__name__}.forward")

    if installed and callable(getattr(mod, "sample", None)) and not is_instance_method_patched(mod, "sample"):
        def _sample_wrapper_factory(orig_sample_attr: Any) -> Any:
            s_kind = _capture_orig_kind(mod, "sample")
            s_meta = orig_sample_attr.__func__ if isinstance(orig_sample_attr, types.MethodType) else orig_sample_attr

            def _wrapped_sample(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
                with _diff_rollout_scope(self_mod):
                    if (
                        not native_trunk_enabled()
                        or getattr(self_mod, "training", False)
                        or _autograd_active(torch)
                    ):
                        return _invoke_orig_attr(orig_sample_attr, s_kind, self_mod, args, kwargs)
                    s_bind_fn, _ = _get_orig_sig_target(orig_sample_attr, s_kind, self_mod)
                    with _enter_boltz2_hoist_scope(self_mod, s_bind_fn, args, kwargs):
                        return _invoke_orig_attr(orig_sample_attr, s_kind, self_mod, args, kwargs)

            if callable(s_meta):
                try:
                    functools.update_wrapper(_wrapped_sample, s_meta)
                except Exception:
                    pass
            return _wrapped_sample

        if patch_instance_method(mod, "sample", _sample_wrapper_factory, owner_plugin=plugin_name, strict=False):
            patched_syms.append(f"{type(mod).__name__}.sample")

    if installed and precond_callable and not is_instance_method_patched(mod, "preconditioned_network_forward"):
        precond_runner = _get_precond_diff_graph_runner(
            mod, capture_backend=capture_backend, warmup_iters=1
        )
        if precond_runner is not None:
            p_kind = _capture_orig_kind(mod, "preconditioned_network_forward")

            def _precond_wrapper_factory(orig_p_attr: Any) -> Any:
                p_meta = orig_p_attr.__func__ if isinstance(orig_p_attr, types.MethodType) else orig_p_attr

                def _wrapped_precond(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
                    if (
                        not native_trunk_enabled()
                        or getattr(self_mod, "training", False)
                        or _autograd_active(torch)
                        or bool(kwargs.get("training", False))
                    ):
                        return _invoke_orig_attr(orig_p_attr, p_kind, self_mod, args, kwargs)
                    p_runner = _get_precond_diff_graph_runner(
                        self_mod, capture_backend=capture_backend, warmup_iters=1
                    )
                    p_bind_fn, _ = _get_orig_sig_target(orig_p_attr, p_kind, self_mod)
                    if p_runner is None or _has_live_precond_hooks(self_mod):
                        with _enter_boltz2_hoist_scope(self_mod, p_bind_fn, args, kwargs):
                            return _invoke_orig_attr(orig_p_attr, p_kind, self_mod, args, kwargs)
                    opaque_map: dict[str, frozenset[Any]] = {}
                    part = _partition_preconditioned_inputs(
                        p_bind_fn, self_mod, args, kwargs, torch, opaque_out=opaque_map
                    )
                    if part is None:
                        with _enter_boltz2_hoist_scope(self_mod, p_bind_fn, args, kwargs):
                            return _invoke_orig_attr(orig_p_attr, p_kind, self_mod, args, kwargs)
                    dyn_args, dyn_kw, semi_kw, static_kw, pos_order, has_nc = part
                    try:
                        from ariax_formers.torch.weight_cache import _module_weight_epoch

                        epoch_key: tuple[Any, ...] = (id(self_mod), _module_weight_epoch(self_mod))
                    except Exception:
                        epoch_key = (id(self_mod), 0)

                    read_log: list[Any] = []

                    def _precond_step(*d_args: Any, **all_kw: Any) -> Any:
                        call_args, call_kwargs = _build_precond_call(
                            d_args,
                            all_kw,
                            pos_order,
                            has_nc,
                            opaque_map=opaque_map,
                            read_log=read_log,
                        )
                        with _enter_boltz2_hoist_scope(self_mod, p_bind_fn, call_args, call_kwargs):
                            return _invoke_orig_attr(orig_p_attr, p_kind, self_mod, call_args, call_kwargs)

                    try:
                        step_out = p_runner.run_step(
                            _precond_step,
                            dyn_args,
                            dynamic_kwargs=dyn_kw,
                            semi_static_kwargs=semi_kw,
                            static_kwargs=static_kw,
                            epoch_key=epoch_key,
                            clone_output=True,
                            allow_inference_semi_static=hoist_inference_tensors_enabled(),
                            weight_module=self_mod,
                        )
                    except _OpaqueMetadataRead:
                        with _enter_boltz2_hoist_scope(self_mod, p_bind_fn, args, kwargs):
                            return _invoke_orig_attr(orig_p_attr, p_kind, self_mod, args, kwargs)
                    if read_log:
                        with _enter_boltz2_hoist_scope(self_mod, p_bind_fn, args, kwargs):
                            return _invoke_orig_attr(orig_p_attr, p_kind, self_mod, args, kwargs)
                    return step_out

                if callable(p_meta):
                    try:
                        functools.update_wrapper(_wrapped_precond, p_meta)
                    except Exception:
                        pass
                return _wrapped_precond

            if patch_instance_method(
                mod,
                "preconditioned_network_forward",
                _precond_wrapper_factory,
                owner_plugin=plugin_name,
                strict=False,
            ):
                patched_syms.append(f"{type(mod).__name__}.preconditioned_network_forward")

    if not installed:
        return PatchResult(plugin_name, active=False, reason="patch_ownership_conflict")
    if not patched_syms:
        patched_syms.append(f"{type(mod).__name__}.forward")
    return PatchResult(
        plugin_name,
        active=True,
        reason="patched_atom_diffusion_graph",
        patched_symbols=tuple(patched_syms),
    )


def _try_diff_edm_step_update(
    x: Any,
    x_denoised: Any,
    noise: Any,
    sigma_sched: Any,
    step_idx: Any,
    *,
    gamma0: float = 0.8,
    gamma_min: float = 1.0,
    noise_scale: float = 1.003,
    step_scale: float = 1.5,
) -> Any | None:
    if not native_trunk_enabled():
        return None
    torch = _require_torch()
    if _autograd_active(torch):
        return None
    try:
        from ariax_formers.torch import ops as torch_ops

        fn = getattr(torch_ops, "diff_edm_step_update", None)
        if not callable(fn):
            return None
        return fn(
            x,
            x_denoised,
            noise,
            sigma_sched,
            step_idx,
            gamma0=gamma0,
            gamma_min=gamma_min,
            noise_scale=noise_scale,
            step_scale=step_scale,
        )
    except Exception:
        return None


def _ops_accepts_kwarg(fn: Any, kw: str) -> bool:
    try:
        return kw in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _model_cache_has_precomputed_bias(model_cache: Any) -> bool:
    if not isinstance(model_cache, Mapping) or not model_cache:
        return False
    torch = _require_torch()
    for k, v in model_cache.items():
        if isinstance(v, torch.Tensor) and ("bias" in str(k).lower() or "token_trans" in str(k).lower()):
            return True
    return False


def _extract_qk_norm_pair(attn: Any) -> tuple[Any, Any] | None:
    for target in (attn, getattr(attn, "mha", None), getattr(attn, "attention", None)):
        if target is None:
            continue
        qn = getattr(target, "q_norm", None)
        kn = getattr(target, "k_norm", None)
        if qn is not None and kn is not None:
            return qn, kn
    return None


def _extract_post_lnorm(blk: Any) -> Any | None:
    import torch.nn as nn

    for attr in ("post_lnorm", "s_post_norm", "post_norm"):
        sub = getattr(blk, attr, None)
        if sub is None or isinstance(sub, nn.Identity):
            continue
        if isinstance(sub, nn.Module) and hasattr(sub, "weight"):
            return sub
    return None


def _is_exact_double_gated_cond_trans_block(trans: Any, c_s: int) -> int | None:
    """Validate Boltz-2/BoltzGen double-gated ``ConditionedTransitionBlock``; return inner dim."""
    import torch.nn as nn

    if not isinstance(trans, nn.Module):
        return None
    sw = getattr(trans, "swish_gate", None)
    a_to_b = getattr(trans, "a_to_b", None)
    b_to_a = getattr(trans, "b_to_a", None)
    if not (
        isinstance(sw, nn.Sequential)
        and len(sw) >= 2
        and isinstance(sw[0], nn.Linear)
        and "swiglu" in type(sw[1]).__name__.lower()
        and isinstance(a_to_b, nn.Linear)
        and isinstance(b_to_a, nn.Linear)
    ):
        return None
    inner = int(a_to_b.out_features)
    if (
        inner <= 0
        or int(a_to_b.in_features) != c_s
        or int(sw[0].in_features) != c_s
        or int(sw[0].out_features) != 2 * inner
        or int(b_to_a.in_features) != inner
        or int(b_to_a.out_features) != c_s
        or sw[0].bias is not None
        or a_to_b.bias is not None
        or b_to_a.bias is not None
    ):
        return None
    return inner


def _bind_supported_alignment_call(
    orig_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, Any, Any, Any, bool | None] | None:
    """Bind standard 3- or 4-arg ``weighted_rigid_align`` calls without dropping extra args.

    Returns ``(pred_coords, true_coords, weights, mask, stop_gradient)``,
    distinguishing Protenix/OpenDDE's boolean ``stop_gradient`` parameter from
    Boltz-2/BoltzGen/ESMFold2's tensor ``mask`` parameter.
    """
    from ariax_formers.core.contract import _get_signature

    sig = _get_signature(orig_fn)
    if not kwargs and len(args) in (3, 4):
        if sig is not None:
            params = list(sig.parameters.values())
            if (
                len(params) >= 4
                and params[3].name == "stop_gradient"
                and params[3].kind not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
            ):
                if len(params) > 4:
                    return None
                if len(args) == 4 and params[3].kind not in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    return None
                sg = args[3] if len(args) == 4 else params[3].default
                if not isinstance(sg, bool):
                    return None
                return args[0], args[1], args[2], None, sg
        return args[0], args[1], args[2], (args[3] if len(args) == 4 else None), None
    if sig is None:
        return None
    try:
        bound = sig.bind(*args, **kwargs)
    except (TypeError, ValueError):
        return None
    items = list(bound.arguments.items())
    if len(items) < 3 or len(items) > 4:
        return None
    # Verify no unexpected keyword names or variadic extras sneak in.
    for param_name, _val in items:
        param = sig.parameters.get(param_name)
        if param is not None and param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            return None
    params = list(sig.parameters.values())
    if len(params) < 3:
        return None
    if any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params[:3]):
        return None
    if len(items) == 4 and (len(params) < 4 or items[3][0] != params[3].name):
        return None
    p0, p1, p2 = (bound.arguments[p.name] for p in params[:3])
    p3 = params[3] if len(params) >= 4 else None
    if (
        p3 is not None
        and p3.name == "stop_gradient"
        and p3.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ):
        sg = bound.arguments.get("stop_gradient", p3.default)
        if not isinstance(sg, bool):
            return None
        return p0, p1, p2, None, sg
    mask = bound.arguments.get(p3.name, None) if (len(items) == 4 and p3 is not None) else None
    return p0, p1, p2, mask, None


def _wrap_weighted_rigid_align(orig_fn: Any, plugin_name: str) -> Any:
    """Use native Horn alignment on MPS and Kabsch on CUDA or CPU when eligible."""
    @functools.wraps(orig_fn)
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        def _decline(reason: str) -> Any:
            record_decline(plugin_name, "kabsch_align_fwd", reason)
            return orig_fn(*args, **kwargs)

        if not native_trunk_enabled():
            return _decline("disabled_by_env")
        bound = _bind_supported_alignment_call(orig_fn, args, kwargs)
        if bound is None:
            return _decline("unsupported_signature")
        pred_coords, true_coords, weights, mask, stop_gradient = bound
        torch = _require_torch()
        if not all(isinstance(t, torch.Tensor) for t in (pred_coords, true_coords, weights)):
            return _decline("non_tensor_inputs")
        if mask is not None and not isinstance(mask, torch.Tensor):
            return _decline("non_tensor_mask")
        # Require ALL tensors (including optional mask) on the exact same device.
        if (
            pred_coords.device != true_coords.device
            or pred_coords.device != weights.device
            or (mask is not None and mask.device != pred_coords.device)
        ):
            return _decline("device_mismatch")
        # Restrict native alignment to FP32 so FP64/other-dtype callers never lose precision.
        if (
            pred_coords.dtype != torch.float32
            or true_coords.dtype != torch.float32
            or weights.dtype != torch.float32
            or (mask is not None and mask.dtype not in (torch.float32, torch.bool))
        ):
            return _decline("unsupported_dtype")
        # Protenix/OpenDDE stop_gradient=True executes under torch.no_grad() and detaches output;
        # stop_gradient=False (and tensor-mask callers) decline when autograd records any input.
        if stop_gradient is not True and _autograd_active(torch) and any(
            isinstance(t, torch.Tensor) and t.requires_grad
            for t in (pred_coords, true_coords, weights, mask)
        ):
            return _decline("autograd_active")

        is_mps = pred_coords.device.type == "mps"

        def _run_native() -> tuple[Any | None, str]:
            if mask is not None and (
                tuple(mask.shape) != tuple(weights.shape) and mask.shape != pred_coords.shape[:-1]
            ):
                return None, "mask_shape_mismatch"
            sq_2d = False
            src_m = pred_coords
            dst_m = true_coords
            mps_dispatch_mod = None
            if is_mps:
                # Gate MPS routing opt-in, geometry, and native symbol availability BEFORE
                # any eff_w materialization or GPU->CPU FP64 weight validation sync.
                try:
                    from ariax_formers.core import backends as afm_backends
                    from ariax_formers.core import env as afm_env
                    from ariax_formers.metal import _mps_dispatch

                    sq_2d = pred_coords.ndim == 2
                    src_m = pred_coords.unsqueeze(0) if sq_2d else pred_coords
                    dst_m = true_coords.unsqueeze(0) if sq_2d else true_coords
                    w_shape_base = (
                        tuple(weights.shape)
                        if mask is None
                        else tuple(torch.broadcast_shapes(tuple(weights.shape), tuple(mask.shape)))
                    )
                    w_shape_m = (1, *w_shape_base) if len(w_shape_base) == 1 else w_shape_base
                    if (
                        src_m.ndim != 3 or src_m.shape[-1] != 3 or src_m.shape[1] == 0
                        or not 1 <= src_m.shape[0] <= 65535
                        or dst_m.shape != src_m.shape or w_shape_m != src_m.shape[:2]
                    ):
                        return None, "mps_horn_ineligible"
                    afm_backend = afm_backends.configured_backend()
                    mps_auto_build = not afm_env.mps_explicitly_disabled() and (
                        afm_backend == "metal" or afm_env.mps_enabled()
                    )
                    if not afm_backends.is_mps_torch_routing_enabled(
                        auto_build=mps_auto_build
                    ):
                        return None, "mps_horn_ineligible"
                    # Avoid counting the dispatcher's reference fallback as a native hit.
                    ext = _mps_dispatch._get_ext(require=False, auto_build=False)
                    if not hasattr(ext, "horn_align_fwd"):
                        return None, "mps_horn_ineligible"
                    mps_dispatch_mod = _mps_dispatch
                except Exception:
                    return None, "mps_horn_ineligible"
            if mask is not None:
                if weights.is_cuda:
                    if mask.dtype != torch.float32:
                        return None, "unsupported_dtype"
                    eff_w = (weights * mask).contiguous()
                else:
                    eff_w = weights.float() * mask.float()
            elif weights.is_cuda:
                eff_w = weights
            else:
                eff_w = weights.float()
            # OpenDDE clamps weighted_n_atoms.clamp(min=1e-10) and only returns pred_coords
            # unchanged at sum(w) == 0. Protenix divides by sum(w) with no clamp or zero-weight
            # guard (so sum(w) == 0 gives NaN and 0 < sum(w) <= 1e-12 is not identity).
            # Guard both incompatible ranges before dispatch, declining during CUDA graph capture.
            if plugin_name in ("opendde", "protenix"):
                if eff_w.is_cuda and _is_stream_capturing_device(eff_w.device):
                    return None, "small_weight_check_during_capture"
                # MPS lacks FP64. Check a detached CPU copy and keep eff_w on device for Horn.
                check_w = eff_w.detach().cpu() if is_mps else eff_w.detach()
                w64 = check_w.to(dtype=torch.float64)
                w_sum = w64.sum(dim=-1)
                if plugin_name == "opendde":
                    small_bad = ((w_sum > 0.0) & (w_sum <= 1e-6)).any()
                else:
                    small_bad = (w_sum <= 1e-6).any()
                if eff_w.is_cuda or is_mps:
                    invalid_bad = (~torch.isfinite(w64)).any() | (w64 < 0.0).any()
                    code = int(
                        (small_bad.to(dtype=torch.int32) + 2 * invalid_bad.to(dtype=torch.int32)).item()
                    )
                    if code & 1:
                        return None, "small_weight_range"
                    if code & 2:
                        return None, "unsupported_weight_values"
                elif bool(small_bad.item()):
                    return None, "small_weight_range"
            if is_mps:
                try:
                    assert mps_dispatch_mod is not None
                    w_m = eff_w.unsqueeze(0) if eff_w.ndim == 1 else eff_w
                    al_m, _, _ = mps_dispatch_mod.horn_align_fwd(src_m, dst_m, weights=w_m)
                    if al_m is not None:
                        return (al_m.squeeze(0) if sq_2d else al_m), "ok"
                except Exception:
                    pass
                return None, "mps_horn_ineligible"
            res = _try_kabsch_align_fwd(pred_coords, true_coords, eff_w)
            if res is None:
                return None, "kabsch_ineligible"
            return res, "ok"

        if stop_gradient is True:
            with torch.no_grad():
                aligned, decline_reason = _run_native()
            if aligned is not None:
                aligned = aligned.detach()
        else:
            aligned, decline_reason = _run_native()
        if aligned is not None:
            if is_mps:
                record_dispatch(plugin_name, "horn_align_fwd", "mps")
            else:
                record_dispatch(plugin_name, "kabsch_align_fwd", "cuda" if aligned.is_cuda else "cpu")
            return aligned
        return _decline(decline_reason)

    return _wrapped


def _patch_weighted_rigid_align_symbols(
    plugin_name: str,
    targets: tuple[tuple[str, str], ...],
    patched_symbols: list[str],
    *,
    import_fn: Any = None,
) -> list[str]:
    import importlib

    imp = importlib.import_module if import_fn is None else import_fn
    added: list[str] = []
    for mod_name, fn_name in targets:
        if should_skip_candidate_module(mod_name):
            continue
        try:
            mod = imp(mod_name)
        except (ImportError, ModuleNotFoundError):
            continue
        if should_skip_candidate_module(mod_name) or bool(
            getattr(mod, "__ariax_formers_explicit_api__", False)
        ):
            continue
        orig_fn = getattr(mod, fn_name, None)
        if not callable(orig_fn):
            continue
        cur_owner = PATCH_MANAGER.get_owner(mod, fn_name)
        if cur_owner is not None:
            continue
        PATCH_MANAGER.patch_attr_with(
            mod,
            fn_name,
            lambda _o, _pn=plugin_name: _wrap_weighted_rigid_align(_o, _pn),
            owner_plugin=plugin_name,
            allow_same_owner=True,
        )
        sym = f"{mod_name}.{fn_name}"
        if sym not in patched_symbols:
            patched_symbols.append(sym)
        added.append(sym)
    return added


# ---------------------------------------------------------------------------
# Shared DiffusionTransformer detection & forward-only hook
# ---------------------------------------------------------------------------

_DIFF_LAYER_ATTRS = ("layers", "blocks")
_DIFF_ATTN_ATTRS = ("attention", "attention_pair_bias", "pair_bias_attn", "self_attn", "attn")
_DIFF_TRANS_ATTRS = ("transition", "transition_s", "conditioned_transition", "conditioned_transition_block", "ff")
_DIFF_ADALN_ATTRS = ("adaln", "a_ada_ln", "c_ada_ln", "condition_norm", "norm_a", "ada_ln", "layernorm_a", "layer_norm_a", "layer_norm")
_DIFF_OG_ATTRS = ("og", "proj_og", "linear_og", "output_gate", "linear_g_out", "g_out", "output_projection", "output_projection_linear", "linear_a_last", "linear_s", "linear_ada_out")
_DIFF_TRANS_OG_ATTRS = _DIFF_OG_ATTRS + ("linear_g",)
_DIFF_LN_S_ATTRS = ("ln_s", "norm_s", "layer_norm_s", "layernorm_s", "s_norm", "norm")
_DIFF_GAMMA_ATTRS = ("gamma", "proj_gamma", "linear_s", "s_scale", "linear_scale")
_DIFF_BETA_ATTRS = ("beta", "proj_beta", "linear_s_nobias", "s_bias", "linear_no_bias_s", "linear_nobias_s", "linear_bias")
_DIFF_Q_ATTRS = ("proj_q", "linear_q", "q", "q_proj", "linear_no_bias_q")
_DIFF_K_ATTRS = ("proj_k", "linear_k", "k", "k_proj", "linear_no_bias_k")
_DIFF_V_ATTRS = ("proj_v", "linear_v", "v", "v_proj", "linear_no_bias_v")
_DIFF_G_ATTRS = ("proj_g", "linear_g", "g", "g_proj", "linear_no_bias_g")
_DIFF_O_ATTRS = ("proj_o", "linear_o", "o", "o_proj", "linear_no_bias")
_DIFF_Z_ATTRS = ("proj_z", "linear_z", "linear_nobias_z", "z", "b_proj", "linear_no_bias_z", "proj_b", "linear_b")
_DIFF_LN_Z_ATTRS = ("norm_z", "layer_norm_z", "ln_z", "layernorm_z")
_DIFF_MHA_SUB_ATTRS = ("attention", "mha")


def _get_og_linear(mod: Any, names: tuple[str, ...] = _DIFF_OG_ATTRS) -> Any | None:
    import torch.nn as nn

    lin = _get_linear(mod, names)
    if lin is not None:
        return lin
    for n in names:
        sub = getattr(mod, n, None)
        if isinstance(sub, nn.Sequential) and len(sub) >= 1 and isinstance(sub[0], nn.Linear):
            if len(sub) == 1 or isinstance(sub[1], nn.Sigmoid):
                return sub[0]
    return None


def _is_double_gated_cond_trans(mod: Any) -> bool:
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return False
    if hasattr(mod, "swish_gate") and isinstance(getattr(mod, "a_to_b", None), nn.Linear):
        return True
    sw = getattr(mod, "swish_gate", None)
    if isinstance(sw, nn.Sequential) and any("swiglu" in type(s).__name__.lower() for s in sw):
        return True
    return False


@dataclass(frozen=True)
class DiffusionTransformerSpec:
    """Detected structural spec for a Boltz-2 / BoltzGen / Protenix / OpenDDE / OpenFold3 ``DiffusionTransformer``."""

    n_blocks: int
    c_s: int
    c_z: int
    h_s: int
    d_s: int
    single_trans_hidden: int
    trans_factor: int
    eps_norm: float
    precomputed_bias: bool
    attn_mask_bias: float = -1e9
    has_q_bias: bool = False
    has_go_bias: bool = False
    c_s_cond: int = 0
    is_double_gated: bool = False
    has_qk_norm: bool = False
    has_post_lnorm: bool = False
    layer_owned_adaln: bool = False
    has_stacked_ln_z: bool = False

    def __post_init__(self) -> None:
        if self.c_s_cond <= 0:
            object.__setattr__(self, "c_s_cond", int(self.c_s))


@dataclass(frozen=True)
class AtomTransformerSpec:
    """Detected structural spec for an AF3-lineage ``32x128`` windowed ``AtomTransformer``."""

    n_blocks: int
    c_s: int
    c_s_cond: int
    c_z: int
    h_s: int
    d_s: int
    w_q: int
    w_k: int
    single_trans_hidden: int
    trans_factor: int
    eps_norm: float
    precomputed_bias: bool
    kv_mode: str = "none"  # "none" | "chained" | "parallel"
    is_double_gated: bool = False
    has_q_bias: bool = False
    has_go_bias: bool = False
    has_qk_norm: bool = False
    has_post_lnorm: bool = False
    attn_mask_bias: float = -1e9


def _get_adaln_sub(mod: Any, names: tuple[str, ...] = _DIFF_ADALN_ATTRS) -> Any | None:
    """Return an AdaLN-like submodule (must own a conditioning norm child) so plain LayerNorms never shadow it."""
    import torch.nn as nn

    for n in names:
        sub = getattr(mod, n, None)
        if isinstance(sub, nn.Module) and _get_norm(sub, _DIFF_LN_S_ATTRS) is not None:
            return sub
    return None


def _resolve_diff_adaln_gamma_beta(ad: Any) -> tuple[Any | None, Any | None]:
    """Resolve ``(gamma, beta)`` without colliding OpenFold3's ``(linear_g, linear_s)`` with Protenix/OpenDDE's ``linear_s``."""
    lin_g = _get_linear(ad, ("linear_g",))
    lin_s = _get_linear(ad, ("linear_s",))
    if lin_g is not None and lin_s is not None:
        return lin_g, lin_s
    return _get_linear(ad, _DIFF_GAMMA_ATTRS), _get_linear(ad, _DIFF_BETA_ATTRS)


def _resolve_diff_adaln_and_og(blk: Any, attn: Any) -> tuple[Any | None, Any | None, bool]:
    """Return ``(adaln, og_linear, is_layer_owned)`` supporting Boltz-2 layer-owned layouts."""
    a_adaln = _get_adaln_sub(attn, _DIFF_ADALN_ATTRS)
    layer_owned = False
    if a_adaln is None:
        a_adaln = _get_adaln_sub(blk, _DIFF_ADALN_ATTRS)
        layer_owned = a_adaln is not None
    a_og = _get_og_linear(attn)
    if a_og is None:
        a_og = _get_og_linear(blk)
        if a_og is not None:
            layer_owned = True
    return a_adaln, a_og, layer_owned


def _validate_adaln_site(
    ad: Any,
    og: Any,
    *,
    c_s: int,
    c_s_cond: int,
) -> tuple[bool, int]:
    """Validate AdaLN norm & projections for possibly asymmetric ``(c_s_cond -> c_s)``."""
    a_norm = _get_sub(ad, ("a_norm", "norm_a", "ln_a", "layernorm_a", "layer_norm_a"))
    if a_norm is not None and (
        getattr(a_norm, "weight", None) is not None or _is_nonzero_bias(getattr(a_norm, "bias", None))
    ):
        return False, 0
    ln_s = _get_norm(ad, _DIFF_LN_S_ATTRS)
    gamma, beta = _resolve_diff_adaln_gamma_beta(ad)
    if ln_s is None or gamma is None or beta is None or og is None:
        return False, 0
    if _is_nonzero_bias(getattr(ln_s, "bias", None)) or beta.bias is not None:
        return False, 0
    ln_s_w = getattr(ln_s, "weight", None)
    if ln_s_w is None and not _is_verified_layernorm(ln_s):
        return False, 0
    ln_s_ns = getattr(ln_s, "normalized_shape", None)
    ln_s_dim = (
        int(ln_s_w.numel())
        if ln_s_w is not None
        else (int(ln_s_ns[-1]) if ln_s_ns else c_s_cond)
    )
    eff_cond = ln_s_dim if c_s_cond <= 0 else c_s_cond
    if (
        eff_cond <= 0
        or ln_s_dim != eff_cond
        or int(gamma.in_features) != eff_cond
        or int(gamma.out_features) != c_s
        or int(beta.in_features) != eff_cond
        or int(beta.out_features) != c_s
        or int(og.in_features) != eff_cond
        or int(og.out_features) != c_s
    ):
        return False, 0
    return True, eff_cond


def detect_diffusion_transformer_module(
    mod: Any,
    *,
    attn_mask_bias: float = -1e9,
) -> DiffusionTransformerSpec | None:
    """Detect SwiGLU / double-gated AdaLN ``DiffusionTransformer`` across ALL blocks."""
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return None
    if bool(getattr(mod, "use_cross_attention", False)) or bool(getattr(mod, "cross_attention_mode", False)):
        return None
    layers = _get_layers(mod)
    if layers is None:
        return None
    blk0 = layers[0]
    attn0 = _get_sub(blk0, _DIFF_ATTN_ATTRS)
    trans0 = _get_sub(blk0, _DIFF_TRANS_ATTRS)
    if attn0 is None or trans0 is None:
        return None

    q_lin0 = _get_linear_with_sub(attn0, _DIFF_Q_ATTRS, _DIFF_MHA_SUB_ATTRS)
    k_lin0 = _get_linear_with_sub(attn0, _DIFF_K_ATTRS, _DIFF_MHA_SUB_ATTRS)
    v_lin0 = _get_linear_with_sub(attn0, _DIFF_V_ATTRS, _DIFF_MHA_SUB_ATTRS)
    g_lin0 = _get_linear_with_sub(attn0, _DIFF_G_ATTRS, _DIFF_MHA_SUB_ATTRS)
    o_lin0 = _get_linear_with_sub(attn0, _DIFF_O_ATTRS, _DIFF_MHA_SUB_ATTRS)
    if None in (q_lin0, k_lin0, v_lin0, g_lin0, o_lin0):
        return None
    assert q_lin0 is not None and o_lin0 is not None
    _, z_lin0 = _get_apb_z_norm_and_linear(attn0, _DIFF_Z_ATTRS)
    c_s = int(q_lin0.in_features)
    hd = int(q_lin0.out_features)
    if c_s <= 0 or hd <= 0 or int(o_lin0.in_features) != hd or int(o_lin0.out_features) != c_s:
        return None
    h_s = 0
    for h_obj in (attn0, getattr(attn0, "attention", None), getattr(attn0, "mha", None)):
        if h_obj is None:
            continue
        h_cand = int(getattr(h_obj, "num_heads", getattr(h_obj, "n_heads", getattr(h_obj, "no_heads", 0))) or 0)
        if h_cand > 0:
            h_s = h_cand
            break
    if h_s <= 0 and z_lin0 is not None:
        h_s = int(z_lin0.out_features)
    if h_s <= 0 or (hd % h_s) != 0:
        return None
    d_s = hd // h_s
    c_z = int(z_lin0.in_features) if z_lin0 is not None else 0
    precomp = z_lin0 is None
    is_dbl0 = _is_double_gated_cond_trans(trans0)
    if is_dbl0:
        st_h0 = _is_exact_double_gated_cond_trans_block(trans0, c_s)
    else:
        st_h0 = _transition_hidden_dim(trans0)
    if st_h0 is None or st_h0 <= 0:
        return None
    tf = _infer_trans_factor(int(st_h0), c_s)
    if tf is None:
        return None
    a_adaln0, a_og0, layer_owned0 = _resolve_diff_adaln_and_og(blk0, attn0)
    if a_adaln0 is None or a_og0 is None:
        return None
    ok_ad0, c_s_cond = _validate_adaln_site(a_adaln0, a_og0, c_s=c_s, c_s_cond=0)
    if not ok_ad0:
        return None
    ln_s0 = _get_norm(a_adaln0, _DIFF_LN_S_ATTRS)
    eps = _infer_norm_eps(ln_s0 if ln_s0 is not None else mod, 1e-5)
    has_q_bias0 = q_lin0.bias is not None
    has_go_bias0 = (g_lin0.bias is not None) or (o_lin0.bias is not None)
    has_qk_norm0 = _extract_qk_norm_pair(attn0) is not None
    if _sub_has_qk_norm(attn0) and not has_qk_norm0:
        return None
    has_post_ln0 = _extract_post_lnorm(blk0) is not None
    has_stacked_ln_z = _get_norm(mod, _DIFF_LN_Z_ATTRS) is not None

    # Validate EVERY block for structural homogeneity and reject cross-attention / local windows / malformed projections.
    for blk in layers:
        if bool(getattr(blk, "use_cross_attention", False)) or bool(getattr(blk, "cross_attention_mode", False)):
            return None
        attn = _get_sub(blk, _DIFF_ATTN_ATTRS)
        trans = _get_sub(blk, _DIFF_TRANS_ATTRS)
        if attn is None or trans is None:
            return None
        if _is_double_gated_cond_trans(trans) != is_dbl0:
            return None
        if (
            bool(getattr(attn, "use_cross_attention", False))
            or bool(getattr(attn, "cross_attention_mode", False))
            or getattr(attn, "n_query", None) is not None
            or getattr(attn, "n_queries", None) is not None
            or getattr(attn, "n_key", None) is not None
            or getattr(attn, "n_keys", None) is not None
            or getattr(blk, "n_query", None) is not None
            or getattr(blk, "n_queries", None) is not None
            or getattr(blk, "n_key", None) is not None
            or getattr(blk, "n_keys", None) is not None
        ):
            return None
        qk_pair = _extract_qk_norm_pair(attn)
        if (qk_pair is not None) != has_qk_norm0:
            return None
        if _sub_has_qk_norm(attn) and qk_pair is None:
            return None
        post_ln = _extract_post_lnorm(blk)
        if (post_ln is not None) != has_post_ln0:
            return None
        if is_dbl0:
            if _is_exact_double_gated_cond_trans_block(trans, c_s) != int(st_h0):
                return None
        else:
            if not _is_swiglu_transition(trans):
                return None
            tr_res = _resolve_transition_linears(trans)
            if tr_res is None:
                return None
            _tr_kind, tr_parts = tr_res
            if any(getattr(tr_lin, "bias", None) is not None for tr_lin in tr_parts.values()):
                return None
            if _transition_hidden_dim(trans) != int(st_h0):
                return None
        q_lin = _get_linear_with_sub(attn, _DIFF_Q_ATTRS, _DIFF_MHA_SUB_ATTRS)
        k_lin = _get_linear_with_sub(attn, _DIFF_K_ATTRS, _DIFF_MHA_SUB_ATTRS)
        v_lin = _get_linear_with_sub(attn, _DIFF_V_ATTRS, _DIFF_MHA_SUB_ATTRS)
        g_lin = _get_linear_with_sub(attn, _DIFF_G_ATTRS, _DIFF_MHA_SUB_ATTRS)
        o_lin = _get_linear_with_sub(attn, _DIFF_O_ATTRS, _DIFF_MHA_SUB_ATTRS)
        if None in (q_lin, k_lin, v_lin, g_lin, o_lin):
            return None
        assert q_lin is not None and k_lin is not None and v_lin is not None and g_lin is not None and o_lin is not None
        if k_lin.bias is not None or v_lin.bias is not None:
            return None
        if (q_lin.bias is not None) != has_q_bias0:
            return None
        if ((g_lin.bias is not None) or (o_lin.bias is not None)) != has_go_bias0:
            return None
        ln_z, z_lin = _get_apb_z_norm_and_linear(attn, _DIFF_Z_ATTRS)
        if (
            int(q_lin.in_features) != c_s
            or int(q_lin.out_features) != hd
            or int(o_lin.in_features) != hd
            or int(o_lin.out_features) != c_s
            or (z_lin is None) != precomp
            or (z_lin is not None and (int(z_lin.in_features) != c_z or int(z_lin.out_features) != h_s))
        ):
            return None
        if not precomp:
            assert z_lin is not None
            if z_lin.bias is not None:
                return None
            if ln_z is not None and _is_nonzero_bias(getattr(ln_z, "bias", None)):
                return None
            if ln_z is not None and getattr(ln_z, "weight", None) is None and not _is_verified_layernorm(ln_z):
                return None
        a_adaln, a_og, _ = _resolve_diff_adaln_and_og(blk, attn)
        t_adaln = _get_adaln_sub(trans, _DIFF_ADALN_ATTRS)
        t_og = _get_og_linear(trans, _DIFF_TRANS_OG_ATTRS)
        if a_adaln is None or t_adaln is None or a_og is None or t_og is None:
            return None
        for ad, og in ((a_adaln, a_og), (t_adaln, t_og)):
            ok_ad, _ = _validate_adaln_site(ad, og, c_s=c_s, c_s_cond=c_s_cond)
            if not ok_ad:
                return None
        ln_sb = _get_norm(a_adaln, _DIFF_LN_S_ATTRS)
        if ln_sb is not None and _infer_norm_eps(ln_sb, 1e-5) != eps:
            return None

    return DiffusionTransformerSpec(
        n_blocks=len(layers),
        c_s=c_s,
        c_z=c_z,
        h_s=h_s,
        d_s=d_s,
        single_trans_hidden=int(st_h0),
        trans_factor=int(tf),
        eps_norm=eps,
        precomputed_bias=precomp,
        attn_mask_bias=float(attn_mask_bias),
        has_q_bias=has_q_bias0,
        has_go_bias=has_go_bias0,
        c_s_cond=c_s_cond,
        is_double_gated=is_dbl0,
        has_qk_norm=has_qk_norm0,
        has_post_lnorm=has_post_ln0,
        layer_owned_adaln=layer_owned0,
        has_stacked_ln_z=has_stacked_ln_z,
    )


def _extract_diff_adaln(
    dst: dict[str, Any],
    prefix: str,
    adaln: Any,
    *,
    synthesize_parameterless_ln: bool = False,
) -> None:
    gamma, beta = _resolve_diff_adaln_gamma_beta(adaln)
    fb_dim = int(gamma.in_features) if gamma is not None else 0
    fb_dev = gamma.weight.device if gamma is not None else None
    _put_norm(
        dst,
        f"{prefix}.ln_s",
        _get_norm(adaln, _DIFF_LN_S_ATTRS),
        synthesize_unit_weight=synthesize_parameterless_ln,
        fallback_dim=fb_dim,
        fallback_device=fb_dev,
    )
    _put_linear(dst, f"{prefix}.gamma", gamma)
    _put_linear(dst, f"{prefix}.beta", beta)


def _extract_diff_transformer_tensors(
    mod: Any,
    spec: DiffusionTransformerSpec,
    *,
    synthesize_parameterless_ln: bool = False,
) -> dict[str, Any]:
    layers = _get_layers(mod)
    assert layers is not None
    out: dict[str, Any] = {}
    stack_ln_z = _get_norm(mod, _DIFF_LN_Z_ATTRS) if spec.has_stacked_ln_z else None
    for i, blk in enumerate(layers):
        p = f"b{i}"
        attn = _get_sub(blk, _DIFF_ATTN_ATTRS)
        trans = _get_sub(blk, _DIFF_TRANS_ATTRS)
        assert attn is not None and trans is not None
        if not spec.precomputed_bias:
            ln_z, z_lin = _get_apb_z_norm_and_linear(attn, _DIFF_Z_ATTRS)
            _put_norm(
                out,
                f"{p}.apb.ln_z",
                ln_z if ln_z is not None else stack_ln_z,
                synthesize_unit_weight=synthesize_parameterless_ln,
                fallback_dim=spec.c_z,
                fallback_device=z_lin.weight.device if z_lin is not None else None,
            )
            _put_linear(out, f"{p}.apb.z", z_lin)
        _put_linear(out, f"{p}.apb.q", _get_linear_with_sub(attn, _DIFF_Q_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.k", _get_linear_with_sub(attn, _DIFF_K_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.v", _get_linear_with_sub(attn, _DIFF_V_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.g", _get_linear_with_sub(attn, _DIFF_G_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.o", _get_linear_with_sub(attn, _DIFF_O_ATTRS, _DIFF_MHA_SUB_ATTRS))
        qk_pair = _extract_qk_norm_pair(attn)
        if qk_pair is not None:
            _put_norm(out, f"{p}.apb.q_norm", qk_pair[0])
            _put_norm(out, f"{p}.apb.k_norm", qk_pair[1])
        a_adaln, a_og, _ = _resolve_diff_adaln_and_og(blk, attn)
        assert a_adaln is not None and a_og is not None
        _put_linear(out, f"{p}.apb.og", a_og)
        _extract_diff_adaln(
            out,
            f"{p}.apb.adaln",
            a_adaln,
            synthesize_parameterless_ln=synthesize_parameterless_ln,
        )

        if spec.is_double_gated:
            out[f"{p}.ct.swish.w"] = trans.swish_gate[0].weight
            out[f"{p}.ct.ab.w"] = trans.a_to_b.weight
            out[f"{p}.ct.ba.w"] = trans.b_to_a.weight
        else:
            _extract_transition(out, f"{p}.ct", trans)
        _put_linear(out, f"{p}.ct.og", _get_og_linear(trans, _DIFF_TRANS_OG_ATTRS))
        t_adaln = _get_adaln_sub(trans, _DIFF_ADALN_ATTRS)
        assert t_adaln is not None
        _extract_diff_adaln(
            out,
            f"{p}.ct.adaln",
            t_adaln,
            synthesize_parameterless_ln=synthesize_parameterless_ln,
        )
        post_ln = _extract_post_lnorm(blk)
        if post_ln is not None:
            _put_norm(out, f"{p}.ct.post_ln", post_ln)
    return out


def _resolve_diff_pair_norm_kind(
    mod: Any,
    spec: DiffusionTransformerSpec,
    *,
    is_cuda: bool,
) -> int:
    """Return ``AfmPfNormKind`` for raw-Z bias projection (avoid double-LN when ``ln_z`` is absent).

    When ``enable_efficient_fusion=True`` in Protenix/OpenDDE:
      - If upstream passes parameter-free normalized ``z`` (mean=0, var=1) while per-block
        ``ln_z.weight`` remains on the block, ``norm_kind=0`` (LN with ``ln_z.weight``) is
        idempotent up to ``eps`` (~5e-6).
      - If neither the stack nor any block owns an ``ln_z`` norm submodule (upstream already
        applied full LN / folded scale), return ``AFM_PF_NORM_IDENTITY = 2`` on CUDA so we
        do NOT apply LayerNorm a second time. (CPU ref ``ops.py:4609`` uses ``==3`` until
        Track B aligns it, so keep ``0`` on CPU.)
    """
    if not is_cuda or spec.has_stacked_ln_z:
        return 0
    layers = _get_layers(mod)
    if not layers:
        return 0
    any_ln_z = False
    for blk in layers:
        attn = _get_sub(blk, _DIFF_ATTN_ATTRS)
        if attn is None:
            return 0
        ln_z, _ = _get_apb_z_norm_and_linear(attn, _DIFF_Z_ATTRS)
        if ln_z is not None:
            any_ln_z = True
            break
    return 0 if any_ln_z else 2


def _normalize_diff_precomputed_bias(
    mod: Any,
    z_bias_in: Any,
    spec: DiffusionTransformerSpec,
    seq_len: int,
    *,
    extra_attn_bias: Any = None,
    orig_z_bias: Any = None,
    orig_extra_attn_bias: Any = None,
    target_dtype: Any = None,
    allow_fp32_cast: bool = False,
    allow_inference: bool | None = None,
) -> tuple[Any | None, int, str]:
    """Normalize precomputed bias (``[D,H,L,L]``, packed ``[1,L,L,D*H]``, or ``list[Tensor]``).

    Keys ``PairBiasHoistCache`` on the persistent original caller tensor(s) BEFORE any
    FP32->BF16 cast, unpack, or list stacking; performs conversions strictly on cache miss.
    When *allow_inference* is ``None``, defaults to ``hoist_inference_tensors_enabled()``
    (read-only diffusion conditioning assumed immutable within a rollout; disable via
    ``AFM_HOIST_INFERENCE_TENSORS=0``).
    """
    torch = _require_torch()
    from ariax_formers.torch.ops import ModelKind, OpFlag

    if allow_inference is None:
        allow_inference = hoist_inference_tensors_enabled()

    cache = _get_pair_bias_hoist_cache()
    key_z_raw = z_bias_in if orig_z_bias is None else orig_z_bias
    key_eb_raw = extra_attn_bias if orig_extra_attn_bias is None else orig_extra_attn_bias

    def _cast_dt(t: Any) -> Any:
        if (
            target_dtype is not None
            and isinstance(t, torch.Tensor)
            and t.dtype != target_dtype
            and (allow_fp32_cast or t.dtype != torch.float32)
        ):
            return t.to(dtype=target_dtype)
        return t

    if isinstance(z_bias_in, (list, tuple)):
        if len(z_bias_in) != spec.n_blocks or not all(isinstance(t, torch.Tensor) for t in z_bias_in):
            return None, 0, "per_block_bias_list_mismatch"
        norm_items = [t[0] if (t.ndim == 4 and int(t.shape[0]) == 1) else t for t in z_bias_in]
        ref_shape = tuple(int(d) for d in norm_items[0].shape)
        ref_dtype = norm_items[0].dtype
        ref_device = norm_items[0].device
        if len(ref_shape) not in (3, 4) or any(
            tuple(int(d) for d in t.shape) != ref_shape or t.dtype != ref_dtype or t.device != ref_device
            for t in norm_items[1:]
        ):
            return None, 0, "mps_unsupported_bias_format"
        key_list = key_z_raw if isinstance(key_z_raw, (list, tuple)) and len(key_z_raw) == spec.n_blocks else z_bias_in

        def _build_list() -> Any:
            stacked = torch.stack(
                [_cast_dt(t) for t in norm_items],
                dim=0,
            ).contiguous()
            eb_c = _cast_dt(extra_attn_bias) if extra_attn_bias is not None else None
            return _fold_extra_attn_bias(stacked, eb_c)

        out_list = _hoist_cache_get_or_compute(
            cache,
            mod,
            f"list_bias:{seq_len}:{target_dtype}",
            key_list[0],
            _build_list,
            extra_attn_bias=key_eb_raw,
            extra_sources=tuple(key_list[1:]),
            n_blocks=spec.n_blocks,
            h_s=spec.h_s,
            allow_inference=allow_inference,
            source_layout=2,
        )
        if out_list is None:
            return None, 0, "extra_attn_bias_shape_mismatch"
        return out_list, int(OpFlag.SINGLE_PER_BLOCK_BIAS), "ok"

    if not isinstance(z_bias_in, torch.Tensor):
        return None, 0, "non_tensor_z_bias"
    if z_bias_in.ndim == 3:
        if (
            int(z_bias_in.shape[0]) == seq_len
            and int(z_bias_in.shape[1]) == seq_len
            and int(z_bias_in.shape[2]) == spec.n_blocks * spec.h_s
        ):
            def _build3() -> Any:
                zc = _cast_dt(z_bias_in)
                eb_c = _cast_dt(extra_attn_bias) if extra_attn_bias is not None else None
                if (
                    zc.is_cuda
                    and zc.dtype == torch.bfloat16
                    and _has_diff_precompute_op()
                ):
                    hoisted = _try_diff_precompute_biases(
                        zc,
                        None,
                        None,
                        model_kind=int(ModelKind.DIFFUSION),
                        op_flags=int(OpFlag.SINGLE_PRECOMPUTED_BIAS),
                        n_blocks=spec.n_blocks,
                        h_s=spec.h_s,
                        eps_norm=spec.eps_norm,
                        use_e4m3=False,
                        extra_attn_bias=eb_c,
                        projection_slab=None,
                        source_layout=1,
                        z_channels=0,
                        proj_flags=0,
                        norm_kind=0,
                        mask_bias=spec.attn_mask_bias,
                    )
                    if hoisted is not None:
                        return hoisted[0] if isinstance(hoisted, tuple) else hoisted
                out = _repack_boltz2_packed_bias(zc, spec.n_blocks, spec.h_s)
                return _fold_extra_attn_bias(out, eb_c)

            out3 = _hoist_cache_get_or_compute(
                cache,
                mod,
                f"packed3d:{seq_len}:{target_dtype}",
                key_z_raw,
                _build3,
                extra_attn_bias=key_eb_raw,
                n_blocks=spec.n_blocks,
                h_s=spec.h_s,
                allow_inference=allow_inference,
                source_layout=1,
            )
            if out3 is None:
                return None, 0, "extra_attn_bias_shape_mismatch"
            return out3, int(OpFlag.SINGLE_PER_BLOCK_BIAS), "ok"
        if extra_attn_bias is not None:
            folded3 = _fold_extra_attn_bias(_cast_dt(z_bias_in), _cast_dt(extra_attn_bias))
            if folded3 is None:
                return None, 0, "extra_attn_bias_shape_mismatch"
            return folded3, 0, "ok"
        return _cast_dt(z_bias_in), 0, "ok"
    if z_bias_in.ndim == 4:
        s0, s1, s2, s3 = (int(d) for d in z_bias_in.shape)
        if s0 == spec.n_blocks and s1 == spec.h_s and s2 == seq_len and s3 == seq_len:
            if extra_attn_bias is not None:
                out_ext = _hoist_cache_get_or_compute(
                    cache,
                    mod,
                    f"dhl_extra:{seq_len}:{target_dtype}",
                    key_z_raw,
                    lambda: _fold_extra_attn_bias(_cast_dt(z_bias_in), _cast_dt(extra_attn_bias)),
                    extra_attn_bias=key_eb_raw,
                    n_blocks=spec.n_blocks,
                    h_s=spec.h_s,
                    allow_inference=allow_inference,
                    source_layout=2,
                )
                if out_ext is None:
                    return None, 0, "extra_attn_bias_shape_mismatch"
                return out_ext, int(OpFlag.SINGLE_PER_BLOCK_BIAS), "ok"
            return _cast_dt(z_bias_in), int(OpFlag.SINGLE_PER_BLOCK_BIAS), "ok"
        if (
            (s0 == 1 or z_bias_in.stride(0) == 0)
            and s1 == seq_len
            and s2 == seq_len
            and s3 == spec.n_blocks * spec.h_s
        ):
            def _build4() -> Any:
                zc = _cast_dt(z_bias_in)
                eb_c = _cast_dt(extra_attn_bias) if extra_attn_bias is not None else None
                if (
                    zc.is_cuda
                    and zc.dtype == torch.bfloat16
                    and _has_diff_precompute_op()
                ):
                    z_arg4 = zc[:1] if s0 != 1 else zc
                    hoisted = _try_diff_precompute_biases(
                        z_arg4,
                        None,
                        None,
                        model_kind=int(ModelKind.DIFFUSION),
                        op_flags=int(OpFlag.SINGLE_PRECOMPUTED_BIAS),
                        n_blocks=spec.n_blocks,
                        h_s=spec.h_s,
                        eps_norm=spec.eps_norm,
                        use_e4m3=False,
                        extra_attn_bias=eb_c,
                        projection_slab=None,
                        source_layout=1,
                        z_channels=0,
                        proj_flags=0,
                        norm_kind=0,
                        mask_bias=spec.attn_mask_bias,
                    )
                    if hoisted is not None:
                        return hoisted[0] if isinstance(hoisted, tuple) else hoisted
                out = _repack_boltz2_packed_bias(zc, spec.n_blocks, spec.h_s)
                return _fold_extra_attn_bias(out, eb_c)

            out4 = _hoist_cache_get_or_compute(
                cache,
                mod,
                f"packed4d:{seq_len}:{target_dtype}",
                key_z_raw,
                _build4,
                extra_attn_bias=key_eb_raw,
                n_blocks=spec.n_blocks,
                h_s=spec.h_s,
                allow_inference=allow_inference,
                source_layout=1,
            )
            if out4 is None:
                return None, 0, "extra_attn_bias_shape_mismatch"
            return out4, int(OpFlag.SINGLE_PER_BLOCK_BIAS), "ok"
        return None, 0, "per_block_bias_mismatch"
    return None, 0, "unsupported_z_bias_shape"


def _diff_ops_supports_spec(ops_mod: Any, spec: DiffusionTransformerSpec, *, is_cuda: bool) -> tuple[bool, str]:
    """Fail open cleanly pre-merge when ``ops.py`` lacks a Wave 11 feature required by *spec*."""
    op_flag_cls = getattr(ops_mod, "OpFlag", None)
    if spec.has_qk_norm and getattr(op_flag_cls, "DIFF_QK_NORM", None) is None:
        return False, "diff_qk_norm_op_unavailable"
    if spec.has_post_lnorm and getattr(op_flag_cls, "DIFF_POST_LNORM", None) is None:
        return False, "diff_post_lnorm_op_unavailable"
    if spec.is_double_gated:
        tkm = getattr(ops_mod, "_TRANS_KEY_MAP", {})
        has_dg = (
            hasattr(ops_mod, "diff_precompute_biases")
            or ("w_swish.w" in tkm)
            or ("swish.w" in tkm)
        )
        if not has_dg:
            return False, "boltzgen_double_gated_transition_unsupported"
    if is_cuda and spec.c_s_cond != spec.c_s:
        if not _ops_accepts_kwarg(getattr(ops_mod, "pack_pairformer_slab", None), "c_s_cond"):
            return False, "diffusion_adaln_dim_mismatch"
    return True, "ok"


def patch_diffusion_transformer_module(
    mod: Any,
    *,
    plugin_name: str,
    orig_registry: weakref.WeakKeyDictionary[Any, Any],
    strict: bool = False,
    cache: Any | None = None,
    attn_mask_bias: float = -1e9,
    allow_inference_cache: bool = False,
) -> PatchResult:
    """Attach a deepcopy-safe, reversible forward-only wrapper onto a ``DiffusionTransformer``."""
    torch = _require_torch()
    from ariax_formers.torch import ops as torch_ops
    from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    if is_instance_method_patched(mod, "forward", owner_plugin=plugin_name):
        if not promote_autopth_instance(mod, plugin_name, auto_instances=_AUTO_PATCHED_INSTANCES, lock=_WS_LOCK):
            return PatchResult(plugin_name, active=True, reason="already_patched", patched_symbols=(f"{type(mod).__name__}.forward",))
        orig_registry.pop(mod, None)
    if is_instance_method_patched(mod, "forward"):
        return PatchResult(plugin_name, active=False, reason="already_owned_by_other_plugin")
    spec = detect_diffusion_transformer_module(mod, attn_mask_bias=attn_mask_bias)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match supported DiffusionTransformer signature")
        return PatchResult(plugin_name, active=False, reason="diffusion_transformer_unsupported")

    _frozen_diff_bundles: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            op_name = "diff_transformer_fwd"

            def _decline(reason: str) -> Any:
                record_decline(plugin_name, op_name, reason)
                _record_receiver_decline(
                    plugin_name,
                    op_name,
                    reason,
                    inst=self_mod,
                    orig_fn=target_for_meta,
                    args=args,
                    kwargs=kwargs,
                )
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if not native_trunk_enabled():
                return _decline("disabled_by_env")
            if self_mod.training:
                return _decline("training_mode")

            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)
            bound_vals, bind_reason = _bind_contract_or_varargs(
                bind_fn, bind_inst, args, kwargs, contract=_DIFF_TRANSFORMER_CONTRACT
            )
            if bound_vals is None:
                return _decline(f"contract:{bind_reason}")

            model_cache = kwargs.get("model_cache")
            if model_cache is not None and not _model_cache_has_precomputed_bias(model_cache):
                return _decline("model_cache_missing_precomputed_bias")

            a = bound_vals.get("a")
            s_cond = bound_vals.get("s_cond")
            z_bias = bound_vals.get("z_bias")
            seq_mask = bound_vals.get("seq_mask")
            extra_attn_bias = bound_vals.get("extra_attn_bias")
            if not (isinstance(a, torch.Tensor) and isinstance(s_cond, torch.Tensor)):
                return _decline("non_tensor_inputs")
            is_bias_list = isinstance(z_bias, (list, tuple)) and spec.precomputed_bias
            if not (isinstance(z_bias, torch.Tensor) or is_bias_list):
                return _decline("non_tensor_inputs")
            if is_verify_declined(plugin_name, op_name, self_mod):
                return _decline("verify_mismatch_cached")
            if a.ndim not in (2, 3) or int(a.shape[-1]) != spec.c_s:
                return _decline("unsupported_shape")
            if int(s_cond.shape[-1]) != spec.c_s_cond:
                return _decline("s_cond_dim_mismatch")
            mult = int(kwargs.get("multiplicity", 1) or 1)
            b_samples = int(a.shape[0]) if a.ndim == 3 else 1
            if mult > 1 and (a.ndim != 3 or (b_samples % mult) != 0):
                return _decline("multiplicity_batch_mismatch")
            z_check_tensors = tuple(z_bias) if is_bias_list else (z_bias,)
            if any(isinstance(t, torch.Tensor) and t.dtype == torch.float16 for t in (a, s_cond, *z_check_tensors)):
                return _decline("fp16_unsupported")
            if extra_attn_bias is not None and (
                not isinstance(extra_attn_bias, torch.Tensor)
                or extra_attn_bias.dtype == torch.float16
                or (_autograd_active(torch) and extra_attn_bias.requires_grad)
            ):
                return _decline("invalid_extra_attn_bias")
            ok_acc, acc_reason = _can_accelerate_module(self_mod, a, s_cond, *z_check_tensors)
            if not ok_acc:
                return _decline(acc_reason)
            if seq_mask is not None and (
                not isinstance(seq_mask, torch.Tensor)
                or (_autograd_active(torch) and seq_mask.requires_grad)
            ):
                return _decline("invalid_seq_mask")

            ops_ok, ops_reason = _diff_ops_supports_spec(torch_ops, spec, is_cuda=bool(a.is_cuda))
            if not ops_ok:
                return _decline(ops_reason)

            allow_fp32_cast = _bf16_denoiser_enabled()
            # Keep original persistent z_bias / extra_attn_bias un-cast and un-permuted for cache keying.
            dtype_ok, (a_in, s_cond_in), (orig_a_dtype, _), dtype_reason = _prepare_cuda_bf16_inputs(
                (a, s_cond), allow_cast_fp32=allow_fp32_cast
            )
            if not dtype_ok:
                return _decline(dtype_reason)
            for zt in z_check_tensors:
                if a_in.is_cuda:
                    if zt.dtype == torch.bfloat16:
                        continue
                    if allow_fp32_cast and zt.dtype == torch.float32:
                        continue
                    return _decline(f"unsupported_dtype:{zt.dtype}")
                if zt.dtype not in (torch.float32, torch.bfloat16):
                    return _decline(f"unsupported_dtype:{zt.dtype}")
            if extra_attn_bias is not None and a_in.is_cuda:
                if extra_attn_bias.dtype != torch.bfloat16 and not (allow_fp32_cast and extra_attn_bias.dtype == torch.float32):
                    return _decline(f"unsupported_dtype:{extra_attn_bias.dtype}")

            def _cast_z_for_op(t: Any) -> Any:
                if a_in.is_cuda and t.dtype == torch.float32 and allow_fp32_cast:
                    return t.to(dtype=torch.bfloat16)
                return t

            orig_z_bias = z_bias
            orig_extra_bias = extra_attn_bias
            z_bias_in: Any = z_bias

            seq_len = int(a_in.shape[-2])
            if seq_len <= 0:
                return _decline("empty_seq")

            sm_was_none = seq_mask is None
            if seq_mask is None:
                seq_mask_in = _tag_all_valid_mask(torch.ones((seq_len,), dtype=a_in.dtype, device=a_in.device))
                sm_cls: str | None = "all_valid"
            else:
                if seq_mask.ndim not in (1, 2) or int(seq_mask.shape[-1]) != seq_len:
                    return _decline("unsupported_seq_mask_shape")
                if seq_mask.dtype == torch.bool:
                    seq_mask_in = seq_mask.to(dtype=a_in.dtype)
                    if getattr(seq_mask, "_afm_mask_kind", None) == "all_valid" and _get_bound_mask_tag(seq_mask) == "all_valid":
                        _tag_all_valid_mask(seq_mask_in)
                else:
                    seq_mask_in = seq_mask
                orig_sm_shape_ref = seq_mask_in
                sm_cls = _classify_single_mask_all_valid(seq_mask_in)
                oracle_all_same: bool | None = None
                capturing_now = _is_stream_capturing_device(a_in.device)
                # Inference tensors have no version counter for the mask cache.
                # Scan only while recording, never during capture or ordinary eager calls.
                if sm_cls is None and not capturing_now and torch.is_inference(seq_mask_in):
                    from ariax_formers.torch.diffusion_graph import is_recording_capture_masks

                    if is_recording_capture_masks():
                        sm_cls = _scan_single_mask_uncached(seq_mask_in)
                if sm_cls == "non_binary":
                    if not capturing_now:
                        _record_capture_mask_oracle(
                            self_mod, orig_sm_shape_ref, sm_cls, None
                        )
                    return _decline("non_binary_seq_mask")
                if sm_cls is None and not capturing_now:
                    _record_capture_mask_oracle(
                        self_mod, orig_sm_shape_ref, "ambiguous", None
                    )
                if sm_cls is None and capturing_now:
                    oracle_hit = _lookup_capture_mask_oracle(self_mod, seq_mask_in)
                    if oracle_hit is not None:
                        sm_cls, oracle_all_same = oracle_hit
                    else:
                        return _decline("unclassified_mask_during_capture")
                if sm_cls == "non_binary":
                    return _decline("non_binary_seq_mask")
                if seq_mask_in.ndim == 2 and int(seq_mask_in.shape[0]) != 1:
                    if int(seq_mask_in.shape[0]) != b_samples:
                        return _decline("seq_mask_batch_mismatch")
                    if sm_cls == "all_valid":
                        seq_mask_in = _tag_all_valid_mask(
                            torch.ones((seq_len,), dtype=a_in.dtype, device=a_in.device)
                        )
                        oracle_all_same = True
                    else:
                        if capturing_now:
                            if oracle_all_same is None:
                                oracle_hit = _lookup_capture_mask_oracle(self_mod, seq_mask_in)
                                if oracle_hit is not None:
                                    _, oracle_all_same = oracle_hit
                            if oracle_all_same is None:
                                return _decline("multi_sample_mask_during_capture")
                            all_same = bool(oracle_all_same)
                        else:
                            try:
                                all_same = bool((seq_mask_in == seq_mask_in[:1]).all().item())
                            except Exception:
                                return _decline("seq_mask_compare_failed")
                            oracle_all_same = all_same
                        if not all_same:
                            if not capturing_now:
                                _record_capture_mask_oracle(
                                    self_mod, orig_sm_shape_ref, sm_cls, False
                                )
                            return _decline("multi_sample_heterogeneous_seq_mask")
                        seq_mask_in = seq_mask_in[:1].contiguous()
                if sm_cls is not None and not capturing_now:
                    _record_capture_mask_oracle(
                        self_mod, orig_sm_shape_ref, sm_cls, oracle_all_same
                    )

            # OpenFold3 DiffusionTransformer masks ConditionedTransition output when
            # _mask_trans=True (openfold3/core/model/layers/diffusion_transformer.py:187-195,
            # transition.py:337). Ariax's diff_transformer_fwd does not mask the transition
            # residual, so decline whenever _mask_trans=True is active with a padded mask.
            if not (sm_was_none or sm_cls == "all_valid"):
                from ariax_formers.core.contract import _get_signature

                bind_sig = _get_signature(bind_fn)
                mask_trans_val = (
                    kwargs["_mask_trans"]
                    if "_mask_trans" in kwargs
                    else (
                        bind_sig.parameters["_mask_trans"].default
                        if (bind_sig is not None and "_mask_trans" in bind_sig.parameters)
                        else None
                    )
                )
                if mask_trans_val is True:
                    return _decline("masked_transition_unsupported")

            op_flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
            if spec.is_double_gated:
                op_flags |= int(OpFlag.BOLTZGEN_DOUBLE_GATE)
            if spec.has_q_bias:
                op_flags |= int(OpFlag.SINGLE_Q_BIAS)
            if spec.has_go_bias:
                op_flags |= int(OpFlag.SINGLE_GO_BIAS)
            if spec.has_qk_norm:
                op_flags |= _op_flag_bit("DIFF_QK_NORM")
            if spec.has_post_lnorm:
                op_flags |= _op_flag_bit("DIFF_POST_LNORM")

            eff_fusion = bool(kwargs.get("enable_efficient_fusion", False))
            if spec.precomputed_bias:
                op_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
                z_bias_src = orig_z_bias
                if (
                    a_in.device.type == "mps"
                    and isinstance(orig_z_bias, torch.Tensor)
                    and orig_z_bias.ndim == 3
                ):
                    z3_sh = tuple(int(d) for d in orig_z_bias.shape)
                    if z3_sh == (spec.h_s, seq_len, seq_len):
                        if z3_sh == (seq_len, seq_len, spec.n_blocks * spec.h_s):
                            return _decline("mps_unsupported_bias_format")
                        z_bias_src = orig_z_bias.unsqueeze(0).expand(spec.n_blocks, -1, -1, -1)
                z_bias_norm, extra_bias_flags, bias_reason = _normalize_diff_precomputed_bias(
                    self_mod,
                    z_bias_src,
                    spec,
                    seq_len,
                    extra_attn_bias=orig_extra_bias,
                    orig_z_bias=orig_z_bias,
                    orig_extra_attn_bias=orig_extra_bias,
                    target_dtype=a_in.dtype,
                    allow_fp32_cast=allow_fp32_cast,
                    allow_inference=hoist_inference_tensors_enabled(),
                )
                if z_bias_norm is None:
                    return _decline(bias_reason)
                op_flags |= extra_bias_flags
                z_bias_in = z_bias_norm
            else:
                # Validate shape on original z_bias without allocating cast/permute temporaries.
                z_sh = tuple(int(d) for d in orig_z_bias.shape)
                ok_z3 = orig_z_bias.ndim == 3 and z_sh == (seq_len, seq_len, spec.c_z)
                ok_z4 = orig_z_bias.ndim == 4 and z_sh == (1, seq_len, seq_len, spec.c_z)
                ok_z4_bcast = (
                    orig_z_bias.ndim == 4
                    and z_sh[0] == b_samples
                    and z_sh[1:] == (seq_len, seq_len, spec.c_z)
                    and orig_z_bias.stride(0) == 0
                )
                ok_cf3 = eff_fusion and orig_z_bias.ndim == 3 and z_sh == (spec.c_z, seq_len, seq_len)
                ok_cf4 = (
                    eff_fusion
                    and orig_z_bias.ndim == 4
                    and (z_sh[0] == 1 or (z_sh[0] == b_samples and orig_z_bias.stride(0) == 0))
                    and z_sh[1:] == (spec.c_z, seq_len, seq_len)
                )
                if not (ok_z3 or ok_z4 or ok_z4_bcast or ok_cf3 or ok_cf4):
                    return _decline("unsupported_z_bias_shape")

            def _materialize_raw_z() -> Any:
                zc = _cast_z_for_op(orig_z_bias)
                if eff_fusion:
                    if zc.ndim == 3 and tuple(int(d) for d in zc.shape) == (spec.c_z, seq_len, seq_len):
                        return zc.permute(1, 2, 0).contiguous()
                    if (
                        zc.ndim == 4
                        and (int(zc.shape[0]) == 1 or (int(zc.shape[0]) == b_samples and zc.stride(0) == 0))
                        and tuple(int(d) for d in zc.shape[1:]) == (spec.c_z, seq_len, seq_len)
                    ):
                        return zc[:1].permute(0, 2, 3, 1).contiguous()
                if (
                    zc.ndim == 4
                    and int(zc.shape[0]) == b_samples
                    and int(zc.shape[0]) != 1
                    and tuple(int(d) for d in zc.shape[1:]) == (seq_len, seq_len, spec.c_z)
                    and zc.stride(0) == 0
                ):
                    return zc[:1].contiguous()
                return zc

            def _materialize_extra_bias() -> Any:
                if orig_extra_bias is None:
                    return None
                return orig_extra_bias.to(dtype=a_in.dtype) if orig_extra_bias.dtype != a_in.dtype else orig_extra_bias
            if sm_was_none or sm_cls == "all_valid":
                op_flags |= int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17))

            is_scond_bcast = a_in.ndim == 3 and (
                (s_cond_in.ndim == 2 and tuple(int(d) for d in s_cond_in.shape) == (seq_len, spec.c_s_cond))
                or (
                    s_cond_in.ndim == 3
                    and int(s_cond_in.shape[0]) == 1
                    and int(a_in.shape[0]) != 1
                    and tuple(int(d) for d in s_cond_in.shape[1:]) == (seq_len, spec.c_s_cond)
                )
            )
            s_cond_arg = s_cond_in
            if is_scond_bcast:
                has_go_bias = bool(op_flags & int(OpFlag.SINGLE_GO_BIAS)) or any(
                    getattr(_get_linear_with_sub(_get_sub(blk, _DIFF_ATTN_ATTRS), attrs, _DIFF_MHA_SUB_ATTRS), "bias", None) is not None
                    for blk in (_get_layers(self_mod) or ())
                    for attrs in (_DIFF_G_ATTRS, _DIFF_O_ATTRS)
                )
                single_trans_fp32 = bool(op_flags & int(getattr(OpFlag, "SINGLE_TRANS_FP32", 0)))
                comp_hbm_storage = bool(op_flags & int(getattr(OpFlag, "COMP_HBM_STORAGE", 0)))
                bcast_ok = (
                    (not has_go_bias)
                    and (not single_trans_fp32)
                    and ((spec.c_s & 7) == 0)
                    and ((spec.c_s_cond & 7) == 0)
                    and ((spec.single_trans_hidden & 7) == 0)
                    and (spec.c_s_cond == spec.c_s or _ops_accepts_kwarg(pack_pairformer_slab, "c_s_cond"))
                    and (spec.precomputed_bias or (comp_hbm_storage and spec.c_z > 0))
                )
                if bcast_ok:
                    op_flags |= int(OpFlag.DIFF_SCOND_BROADCAST_B)
                else:
                    s_base = s_cond_in.unsqueeze(0) if s_cond_in.ndim == 2 else s_cond_in
                    s_cond_arg = s_base.expand(b_samples, -1, -1).contiguous()
            elif tuple(int(d) for d in s_cond_in.shape[:-1]) != tuple(int(d) for d in a_in.shape[:-1]):
                return _decline("s_cond_shape_mismatch")

            if a_in.device.type == "mps":
                if (
                    self_mod.training
                    or _autograd_active(torch)
                    or (bool(torch.is_grad_enabled()) and (a_in.requires_grad or s_cond_arg.requires_grad))
                ):
                    return _decline("mps_training_or_grad_disabled")
                if spec.is_double_gated or spec.has_qk_norm or spec.has_post_lnorm or orig_extra_bias is not None:
                    return _decline("mps_diff_variant_unsupported")
                if a_in.dtype != s_cond_arg.dtype or a_in.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    return _decline("mps_dtype_mismatch")
                mps_decline_reason: str | None = None
                mps_out: Any = None
                a_sq_m = a_in.ndim == 2
                try:
                    from ariax_formers.metal import _mps_dispatch

                    a_m = a_in.unsqueeze(0) if a_sq_m else a_in
                    s_m = s_cond_arg.unsqueeze(0) if s_cond_arg.ndim == 2 else s_cond_arg
                    z_raw_m = None
                    hbias_m = None
                    if not spec.precomputed_bias:
                        z_raw_m = _materialize_raw_z()
                    elif not isinstance(z_bias_in, torch.Tensor):
                        mps_decline_reason = "mps_unsupported_bias_format"
                    else:
                        hbias_m = z_bias_in
                        h_sh = tuple(int(d) for d in hbias_m.shape)
                        bsz_m = int(a_m.shape[0])
                        if h_sh == (spec.h_s, seq_len, seq_len):
                            hbias_m = hbias_m.unsqueeze(0).expand(
                                spec.n_blocks, -1, -1, -1
                            ).contiguous()
                            h_sh = tuple(int(d) for d in hbias_m.shape)
                        elif (
                            isinstance(orig_z_bias, (list, tuple))
                            and len(orig_z_bias) == spec.n_blocks
                            and h_sh == (spec.n_blocks, bsz_m, spec.h_s, seq_len, seq_len)
                            and all(
                                isinstance(t, torch.Tensor)
                                and t.ndim == 4
                                and tuple(int(d) for d in t.shape) == (bsz_m, spec.h_s, seq_len, seq_len)
                                for t in orig_z_bias
                            )
                        ):
                            hbias_m = hbias_m.permute(1, 0, 2, 3, 4).contiguous()
                            h_sh = tuple(int(d) for d in hbias_m.shape)
                        if h_sh not in (
                            (spec.n_blocks, spec.h_s, seq_len, seq_len),
                            (bsz_m, spec.n_blocks, spec.h_s, seq_len, seq_len),
                        ):
                            mps_decline_reason = "mps_unsupported_bias_format"
                        elif hbias_m.device != a_m.device or hbias_m.dtype != a_m.dtype:
                            mps_decline_reason = "mps_unsupported_bias_format"
                        else:
                            hbias_m = hbias_m.contiguous()
                    if mps_decline_reason is None:
                        layers_m = _get_layers(self_mod)
                        stack_ln_z_m = _get_norm(self_mod, _DIFF_LN_Z_ATTRS) if spec.has_stacked_ln_z else None
                        for blk_m in (layers_m or ()):
                            attn_m = _get_sub(blk_m, _DIFF_ATTN_ATTRS)
                            trans_m = _get_sub(blk_m, _DIFF_TRANS_ATTRS)
                            if attn_m is None or trans_m is None:
                                mps_decline_reason = "mps_unsupported_norm"
                                break
                            if not spec.precomputed_bias:
                                ln_z_m, _ = _get_apb_z_norm_and_linear(attn_m, _DIFF_Z_ATTRS)
                                eff_ln_z_m = ln_z_m if ln_z_m is not None else stack_ln_z_m
                                if (
                                    eff_ln_z_m is not None
                                    and getattr(eff_ln_z_m, "weight", None) is None
                                    and not _is_verified_layernorm(eff_ln_z_m)
                                ):
                                    mps_decline_reason = "mps_unsupported_norm"
                                    break
                            a_ad_m, _a_og_m, _ = _resolve_diff_adaln_and_og(blk_m, attn_m)
                            t_ad_m = _get_adaln_sub(trans_m, _DIFF_ADALN_ATTRS)
                            for ad_m in (a_ad_m, t_ad_m):
                                ln_s_m = _get_norm(ad_m, _DIFF_LN_S_ATTRS) if ad_m is not None else None
                                if (
                                    ln_s_m is not None
                                    and getattr(ln_s_m, "weight", None) is None
                                    and not _is_verified_layernorm(ln_s_m)
                                ):
                                    mps_decline_reason = "mps_unsupported_norm"
                                    break
                            if mps_decline_reason is not None:
                                break
                    if mps_decline_reason is None:
                        sm_m = None if sm_was_none else seq_mask_in
                        if isinstance(sm_m, torch.Tensor) and sm_m.dtype != torch.float32:
                            sm_m = sm_m.to(dtype=torch.float32)
                        mps_out = _mps_dispatch.dispatch_plugin_diff_transformer(
                            self_mod,
                            a_m,
                            s_m,
                            weights=_extract_diff_transformer_tensors(
                                self_mod, spec, synthesize_parameterless_ln=True
                            ),
                            n_blocks=spec.n_blocks,
                            n_heads=spec.h_s,
                            head_dim=spec.d_s,
                            z=z_raw_m,
                            hoisted_bias=hbias_m,
                            seq_mask=sm_m,
                            is_double_gated=spec.is_double_gated,
                            has_qk_norm=spec.has_qk_norm,
                            has_post_lnorm=spec.has_post_lnorm,
                            eps=spec.eps_norm,
                        )
                except Exception:
                    mps_out = None
                if mps_decline_reason is not None:
                    return _decline(mps_decline_reason)
                if mps_out is None:
                    return _decline("mps_unsupported")
                out_m = mps_out.squeeze(0) if a_sq_m else mps_out
                out_m = _restore_tensor_dtype(out_m, orig_a_dtype)
                out_m = maybe_verify_output(
                    plugin_name,
                    op_name,
                    self_mod,
                    lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                    out_m,
                )
                if not is_verify_declined(plugin_name, op_name, self_mod):
                    record_dispatch(plugin_name, op_name, "mps")
                return out_m

            eff_arch = _resolve_cuda_arch_for_device(a_in.device)
            if eff_arch is None:
                return _decline("unsupported_cuda_arch")

            slab_flags = op_flags & ~(
                int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17))
                | int(OpFlag.DIFF_SCOND_BROADCAST_B)
            )
            prec_pol = "bf16_ref" if a_in.device.type == "cpu" else "bf16"
            from ariax_formers.torch.weight_cache import _module_weight_epoch

            cur_mod_epoch = _module_weight_epoch(self_mod)
            f_bundle = _frozen_diff_bundles.get(self_mod)
            bundle_key = (str(a_in.device), int(eff_arch), prec_pol, int(slab_flags))
            if (
                f_bundle is not None
                and f_bundle["key"] == bundle_key
                and _diff_param_snapshot_valid(
                    self_mod, f_bundle["epoch"], f_bundle["params"], f_bundle["tokens"]
                )
            ):
                params: Any = f_bundle["params"]
                param_tokens = f_bundle["tokens"]
            else:
                params, param_tokens = _collect_diff_param_snapshot(self_mod)
                f_bundle = {
                    "key": bundle_key,
                    "epoch": cur_mod_epoch,
                    "params": params,
                    "tokens": param_tokens,
                    "raw_entry": None,
                    "proj_info": None,
                    "stripped_entry": None,
                }
                _frozen_diff_bundles[self_mod] = f_bundle

            try:
                pack_kwargs: dict[str, Any] = dict(
                    device=a_in.device,
                    model_kind=int(ModelKind.DIFFUSION),
                    op_flags=slab_flags,
                    n_blocks=spec.n_blocks,
                    c_z=spec.c_z,
                    c_z_mid=0,
                    c_s=spec.c_s,
                    c_m=0,
                    h_tri=0,
                    d_tri=0,
                    h_s=spec.h_s,
                    d_s=spec.d_s,
                    h_m=0,
                    d_m=0,
                    trans_factor=spec.trans_factor,
                    eps_norm=spec.eps_norm,
                    norm_has_offset=False,
                    arch_id=eff_arch,
                    b_samples=b_samples,
                    seq_len_hint=seq_len,
                    attn_mask_bias=spec.attn_mask_bias,
                )
                if _ops_accepts_kwarg(pack_pairformer_slab, "c_s_cond"):
                    pack_kwargs["c_s_cond"] = spec.c_s_cond
                ws = _get_workspace(a_in.device)
                z_arg: Any = None
                call_flags = op_flags
                dispatch_slab: Any = None
                want_raw_hoist = (not spec.precomputed_bias) and _has_diff_precompute_op()
                eff_norm_kind = _resolve_diff_pair_norm_kind(self_mod, spec, is_cuda=bool(a_in.is_cuda))

                # Fast path: when hoisting raw Z on CUDA, build ONLY proj_slab_v2 + stripped c_z=0 slab
                # (eliminates ~430 MB dead raw-Z slab bloat!).
                if want_raw_hoist and a_in.is_cuda:
                    hoist_cache = _get_pair_bias_hoist_cache()
                    proj_info = f_bundle["proj_info"]
                    if proj_info is None:
                        proj_info = _get_or_build_diff_bias_proj_slab_v2(
                            self_mod,
                            lambda: _extract_diff_transformer_tensors(self_mod, spec),
                            n_blocks=spec.n_blocks,
                            c_z=spec.c_z,
                            h_s=spec.h_s,
                            norm_kind=eff_norm_kind,
                            eps_norm=spec.eps_norm,
                            device=a_in.device,
                            arch_id=eff_arch,
                            param_tokens=param_tokens,
                            epoch=cur_mod_epoch,
                        )
                        if proj_info is not None:
                            f_bundle["proj_info"] = proj_info
                    if proj_info is not None:
                        proj_slab_v2, proj_flags_v2 = proj_info

                        def _compute_hoisted_raw() -> Any:
                            return _try_diff_precompute_biases(
                                _materialize_raw_z(),
                                None,
                                ws,
                                model_kind=int(ModelKind.DIFFUSION),
                                op_flags=slab_flags,
                                n_blocks=spec.n_blocks,
                                h_s=spec.h_s,
                                eps_norm=spec.eps_norm,
                                use_e4m3=False,
                                extra_attn_bias=_materialize_extra_bias(),
                                projection_slab=proj_slab_v2,
                                source_layout=0,
                                z_channels=spec.c_z,
                                proj_flags=proj_flags_v2,
                                norm_kind=eff_norm_kind,
                                mask_bias=spec.attn_mask_bias,
                            )

                        hoisted = _hoist_cache_get_or_compute(
                            hoist_cache,
                            self_mod,
                            f"diff_precomp:{int(slab_flags)}:{spec.eps_norm}:{eff_norm_kind}",
                            orig_z_bias,
                            _compute_hoisted_raw,
                            extra_attn_bias=orig_extra_bias,
                            slab=proj_slab_v2,
                            use_e4m3=False,
                            n_blocks=spec.n_blocks,
                            h_s=spec.h_s,
                            allow_inference=hoist_inference_tensors_enabled(),
                            source_layout=0,
                        )
                        if hoisted is not None:
                            precomp_slab_flags = int(slab_flags) | int(
                                OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS
                            )
                            stripped_entry = f_bundle["stripped_entry"]
                            if stripped_entry is None:
                                blocked_p, _ = _is_capturing_uncached(
                                    self_mod,
                                    params,
                                    device=a_in.device,
                                    arch_id=eff_arch,
                                    precision_policy=prec_pol,
                                    model_kind=int(ModelKind.DIFFUSION),
                                    op_flags=precomp_slab_flags,
                                    cache=active_cache,
                                )
                                stripped_entry = _get_or_build_stripped_diff_precomp_slab(
                                    self_mod,
                                    params,
                                    lambda: _extract_diff_transformer_tensors(self_mod, spec),
                                    cache=active_cache,
                                    pack_fn=pack_pairformer_slab,
                                    pack_kwargs=pack_kwargs,
                                    device=a_in.device,
                                    arch_id=eff_arch,
                                    precision_policy=prec_pol,
                                    model_kind=int(ModelKind.DIFFUSION),
                                    precomp_slab_flags=precomp_slab_flags,
                                    allow_inference_cache=bool(allow_inference_cache),
                                    capturing=bool(blocked_p),
                                )
                                if stripped_entry is not None and not blocked_p:
                                    f_bundle["stripped_entry"] = stripped_entry
                            if stripped_entry is not None:
                                z_arg = hoisted[0] if isinstance(hoisted, tuple) else hoisted
                                call_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
                                dispatch_slab = stripped_entry.slab
                            elif orig_extra_bias is not None:
                                return _decline("extra_attn_bias_stripped_slab_failed")
                        elif orig_extra_bias is not None:
                            return _decline("extra_attn_bias_precompute_failed")

                if dispatch_slab is None:
                    entry = f_bundle["raw_entry"]
                    if entry is None:
                        blocked, cap_reason = _is_capturing_uncached(
                            self_mod,
                            params,
                            device=a_in.device,
                            arch_id=eff_arch,
                            precision_policy=prec_pol,
                            model_kind=int(ModelKind.DIFFUSION),
                            op_flags=slab_flags,
                            cache=active_cache,
                        )
                        if blocked:
                            return _decline(cap_reason)
                        entry = active_cache.get_or_build(
                            self_mod,
                            params,
                            device=a_in.device,
                            arch_id=eff_arch,
                            precision_policy=prec_pol,
                            model_kind=int(ModelKind.DIFFUSION),
                            op_flags=slab_flags,
                            allow_inference_cache=bool(allow_inference_cache),
                            builder=lambda: pack_pairformer_slab(
                                _extract_diff_transformer_tensors(self_mod, spec),
                                **pack_kwargs,
                            ),
                        )
                        f_bundle["raw_entry"] = entry
                    dispatch_slab = entry.slab
                    if spec.precomputed_bias:
                        z_arg = z_bias_in
                    else:
                        if want_raw_hoist:
                            hoist_cache = _get_pair_bias_hoist_cache()
                            hoisted = _hoist_cache_get_or_compute(
                                hoist_cache,
                                self_mod,
                                f"diff_precomp:{int(slab_flags)}:{spec.eps_norm}:v1",
                                orig_z_bias,
                                lambda: _try_diff_precompute_biases(
                                    _materialize_raw_z(),
                                    entry.slab,
                                    ws,
                                    model_kind=int(ModelKind.DIFFUSION),
                                    op_flags=slab_flags,
                                    n_blocks=spec.n_blocks,
                                    h_s=spec.h_s,
                                    eps_norm=spec.eps_norm,
                                    use_e4m3=False,
                                    extra_attn_bias=_materialize_extra_bias(),
                                    projection_slab=None,
                                    source_layout=None,
                                    z_channels=0,
                                    proj_flags=5,
                                    norm_kind=eff_norm_kind,
                                    mask_bias=spec.attn_mask_bias,
                                ),
                                extra_attn_bias=orig_extra_bias,
                                slab=entry.slab,
                                use_e4m3=False,
                                n_blocks=spec.n_blocks,
                                h_s=spec.h_s,
                                allow_inference=hoist_inference_tensors_enabled(),
                                source_layout=0,
                            )
                            if hoisted is not None:
                                precomp_slab_flags = int(slab_flags) | int(
                                    OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS
                                )
                                stripped_entry = f_bundle["stripped_entry"]
                                if stripped_entry is None:
                                    blocked_p, _ = _is_capturing_uncached(
                                        self_mod,
                                        params,
                                        device=a_in.device,
                                        arch_id=eff_arch,
                                        precision_policy=prec_pol,
                                        model_kind=int(ModelKind.DIFFUSION),
                                        op_flags=precomp_slab_flags,
                                        cache=active_cache,
                                    )
                                    stripped_entry = _get_or_build_stripped_diff_precomp_slab(
                                        self_mod,
                                        params,
                                        lambda: _extract_diff_transformer_tensors(self_mod, spec),
                                        cache=active_cache,
                                        pack_fn=pack_pairformer_slab,
                                        pack_kwargs=pack_kwargs,
                                        device=a_in.device,
                                        arch_id=eff_arch,
                                        precision_policy=prec_pol,
                                        model_kind=int(ModelKind.DIFFUSION),
                                        precomp_slab_flags=precomp_slab_flags,
                                        allow_inference_cache=bool(allow_inference_cache),
                                        capturing=bool(blocked_p),
                                    )
                                    if stripped_entry is not None and not blocked_p:
                                        f_bundle["stripped_entry"] = stripped_entry
                                if stripped_entry is not None:
                                    z_arg = hoisted[0] if isinstance(hoisted, tuple) else hoisted
                                    call_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
                                    dispatch_slab = stripped_entry.slab
                                elif orig_extra_bias is not None:
                                    return _decline("extra_attn_bias_stripped_slab_failed")
                            elif orig_extra_bias is not None:
                                return _decline("extra_attn_bias_precompute_failed")
                        elif orig_extra_bias is not None:
                            return _decline("extra_attn_bias_requires_precompute_op")
                        if z_arg is None:
                            z_arg = _materialize_raw_z()
                        if (
                            not (call_flags & int(OpFlag.SINGLE_PRECOMPUTED_BIAS))
                            and not a_in.is_cuda
                            and a_in.ndim == 3
                            and z_arg.ndim == 3
                        ):
                            z_arg = z_arg.unsqueeze(0).expand(int(a_in.shape[0]), -1, -1, -1).contiguous()
                a_out, _ = torch.ops.ariax_formers.diff_transformer_fwd(
                    a_in,
                    s_cond_arg,
                    z_arg,
                    seq_mask_in,
                    dispatch_slab,
                    ws,
                    int(ModelKind.DIFFUSION),
                    call_flags,
                    spec.n_blocks,
                    spec.h_s,
                    spec.d_s,
                    spec.single_trans_hidden,
                    spec.eps_norm,
                    spec.attn_mask_bias,
                    False,
                )
                a_out = _restore_tensor_dtype(a_out, orig_a_dtype)
            except Exception as exc:
                logger.debug("%s %s native dispatch failed, falling back: %s", plugin_name, op_name, exc)
                return _decline(f"dispatch_error:{type(exc).__name__}")
            out = maybe_verify_output(
                plugin_name,
                op_name,
                self_mod,
                lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                a_out,
            )
            if not is_verify_declined(plugin_name, op_name, self_mod):
                record_dispatch(plugin_name, op_name, "cuda" if a_in.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not is_instance_method_patched(mod, "forward", owner_plugin=plugin_name):
        unpatch_instance_method(mod, "forward", plugin_name)
    installed = patch_instance_method(
        mod, "forward", _wrapper_factory, owner_plugin=plugin_name, strict=strict
    )
    if not installed:
        return PatchResult(plugin_name, active=False, reason="patch_ownership_conflict")
    if captured_orig:
        _attach_weak_wrapped(mod, "forward", captured_orig[0], orig_kind)
    orig_registry[mod] = orig_token
    return PatchResult(
        plugin_name,
        active=True,
        reason="patched_diffusion_transformer",
        patched_symbols=(f"{type(mod).__name__}.forward",),
    )


def detect_atom_transformer_module(
    mod: Any,
    *,
    default_kv_mode: str = "none",
    attn_mask_bias: float = -1e9,
) -> AtomTransformerSpec | None:
    """Detect AF3-lineage ``32x128`` windowed ``AtomTransformer`` (self, chained, or parallel KV)."""
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return None
    inner = getattr(mod, "diffusion_transformer", None)
    stack = inner if isinstance(inner, nn.Module) and _get_layers(inner) is not None else mod
    layers = _get_layers(stack)
    if layers is None:
        return None
    blk0 = layers[0]
    attn0 = _get_sub(blk0, _DIFF_ATTN_ATTRS)
    trans0 = _get_sub(blk0, _DIFF_TRANS_ATTRS)
    if attn0 is None or trans0 is None:
        return None

    w_q = int(
        getattr(mod, "n_queries", None)
        or getattr(mod, "n_query", None)
        or getattr(mod, "atoms_per_window_queries", None)
        or getattr(blk0, "n_queries", None)
        or getattr(blk0, "n_query", None)
        or getattr(attn0, "n_queries", None)
        or getattr(attn0, "n_query", None)
        or 32
    )
    w_k = int(
        getattr(mod, "n_keys", None)
        or getattr(mod, "n_key", None)
        or getattr(mod, "atoms_per_window_keys", None)
        or getattr(blk0, "n_keys", None)
        or getattr(blk0, "n_key", None)
        or getattr(attn0, "n_keys", None)
        or getattr(attn0, "n_key", None)
        or 128
    )
    if w_q != 32 or w_k != 128:
        return None

    q_lin0 = _get_linear_with_sub(attn0, _DIFF_Q_ATTRS, _DIFF_MHA_SUB_ATTRS)
    k_lin0 = _get_linear_with_sub(attn0, _DIFF_K_ATTRS, _DIFF_MHA_SUB_ATTRS)
    v_lin0 = _get_linear_with_sub(attn0, _DIFF_V_ATTRS, _DIFF_MHA_SUB_ATTRS)
    g_lin0 = _get_linear_with_sub(attn0, _DIFF_G_ATTRS, _DIFF_MHA_SUB_ATTRS)
    o_lin0 = _get_linear_with_sub(attn0, _DIFF_O_ATTRS, _DIFF_MHA_SUB_ATTRS)
    if None in (q_lin0, k_lin0, v_lin0, g_lin0, o_lin0):
        return None
    assert q_lin0 is not None and o_lin0 is not None
    c_s = int(q_lin0.in_features)
    hd = int(q_lin0.out_features)
    if c_s <= 0 or hd <= 0 or int(o_lin0.in_features) != hd or int(o_lin0.out_features) != c_s:
        return None
    _, z_lin0 = _get_apb_z_norm_and_linear(attn0, _DIFF_Z_ATTRS)
    h_s = 0
    for h_obj in (attn0, getattr(attn0, "attention", None), getattr(attn0, "mha", None)):
        if h_obj is None:
            continue
        h_cand = int(getattr(h_obj, "num_heads", getattr(h_obj, "n_heads", getattr(h_obj, "no_heads", 0))) or 0)
        if h_cand > 0:
            h_s = h_cand
            break
    if h_s <= 0 and z_lin0 is not None:
        h_s = int(z_lin0.out_features)
    if h_s <= 0 or (hd % h_s) != 0:
        return None
    d_s = hd // h_s
    c_z = int(z_lin0.in_features) if z_lin0 is not None else 0
    precomp = z_lin0 is None

    has_kv_chained = _get_sub(attn0, ("layernorm_kv", "adaln_kv")) is not None
    has_kv_parallel = (
        _get_sub(attn0, ("layer_norm_a_q",)) is not None
        and _get_sub(attn0, ("layer_norm_a_k",)) is not None
    )
    if has_kv_parallel:
        kv_mode = "parallel"
    elif has_kv_chained:
        kv_mode = "chained"
    elif bool(getattr(mod, "cross_attention_mode", False)) or bool(getattr(attn0, "cross_attention_mode", False)):
        kv_mode = "chained" if default_kv_mode == "none" else default_kv_mode
    elif bool(getattr(mod, "use_cross_attention", False)) or bool(getattr(attn0, "use_cross_attention", False)):
        kv_mode = "parallel" if default_kv_mode == "none" else default_kv_mode
    else:
        kv_mode = default_kv_mode

    is_dbl0 = _is_double_gated_cond_trans(trans0)
    st_h0 = _is_exact_double_gated_cond_trans_block(trans0, c_s) if is_dbl0 else _transition_hidden_dim(trans0)
    if st_h0 is None or st_h0 <= 0:
        return None
    tf = _infer_trans_factor(int(st_h0), c_s)
    if tf is None:
        return None

    a_adaln0, a_og0, _ = _resolve_diff_adaln_and_og(blk0, attn0)
    if a_adaln0 is None:
        a_adaln0 = _get_sub(attn0, ("layer_norm_a_q", "layernorm_a"))
    if a_adaln0 is None or a_og0 is None:
        return None
    ok_ad0, c_s_cond = _validate_adaln_site(a_adaln0, a_og0, c_s=c_s, c_s_cond=0)
    if not ok_ad0:
        return None
    ln_s0 = _get_norm(a_adaln0, _DIFF_LN_S_ATTRS)
    eps = _infer_norm_eps(ln_s0 if ln_s0 is not None else mod, 1e-5)

    return AtomTransformerSpec(
        n_blocks=len(layers),
        c_s=c_s,
        c_s_cond=c_s_cond,
        c_z=c_z,
        h_s=h_s,
        d_s=d_s,
        w_q=w_q,
        w_k=w_k,
        single_trans_hidden=int(st_h0),
        trans_factor=int(tf),
        eps_norm=eps,
        precomputed_bias=precomp,
        kv_mode=kv_mode,
        is_double_gated=is_dbl0,
        has_q_bias=q_lin0.bias is not None,
        has_go_bias=(g_lin0.bias is not None) or (o_lin0.bias is not None),
        has_qk_norm=_extract_qk_norm_pair(attn0) is not None,
        has_post_lnorm=_extract_post_lnorm(blk0) is not None,
        attn_mask_bias=float(attn_mask_bias),
    )


def _extract_atom_transformer_tensors(mod: Any, spec: AtomTransformerSpec) -> dict[str, Any]:
    inner = getattr(mod, "diffusion_transformer", None)
    stack = inner if (inner is not None and _get_layers(inner) is not None) else mod
    layers = _get_layers(stack)
    assert layers is not None
    out: dict[str, Any] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        attn = _get_sub(blk, _DIFF_ATTN_ATTRS)
        trans = _get_sub(blk, _DIFF_TRANS_ATTRS)
        assert attn is not None and trans is not None
        if not spec.precomputed_bias:
            ln_z, z_lin = _get_apb_z_norm_and_linear(attn, _DIFF_Z_ATTRS)
            _put_norm(out, f"{p}.apb.ln_z", ln_z)
            _put_linear(out, f"{p}.apb.z", z_lin)
        _put_linear(out, f"{p}.apb.q", _get_linear_with_sub(attn, _DIFF_Q_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.k", _get_linear_with_sub(attn, _DIFF_K_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.v", _get_linear_with_sub(attn, _DIFF_V_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.g", _get_linear_with_sub(attn, _DIFF_G_ATTRS, _DIFF_MHA_SUB_ATTRS))
        _put_linear(out, f"{p}.apb.o", _get_linear_with_sub(attn, _DIFF_O_ATTRS, _DIFF_MHA_SUB_ATTRS))
        a_adaln, a_og, _ = _resolve_diff_adaln_and_og(blk, attn)
        if a_adaln is None:
            a_adaln = _get_sub(attn, ("layer_norm_a_q", "layernorm_a"))
        if a_adaln is not None:
            _extract_diff_adaln(out, f"{p}.apb.adaln", a_adaln)
        if a_og is not None:
            _put_linear(out, f"{p}.apb.og", a_og)
        kv_adaln = _get_sub(attn, ("layernorm_kv", "adaln_kv", "layer_norm_a_k"))
        if kv_adaln is not None:
            _extract_diff_adaln(out, f"{p}.apb.adaln_kv", kv_adaln)
        qk_pair = _extract_qk_norm_pair(attn)
        if qk_pair is not None:
            _put_norm(out, f"{p}.apb.q_norm", qk_pair[0])
            _put_norm(out, f"{p}.apb.k_norm", qk_pair[1])
        if spec.is_double_gated:
            out[f"{p}.ct.swish.w"] = trans.swish_gate[0].weight
            out[f"{p}.ct.ab.w"] = trans.a_to_b.weight
            out[f"{p}.ct.ba.w"] = trans.b_to_a.weight
        else:
            _extract_transition(out, f"{p}.ct", trans)
        _put_linear(out, f"{p}.ct.og", _get_og_linear(trans, _DIFF_TRANS_OG_ATTRS))
        t_adaln = _get_adaln_sub(trans, _DIFF_ADALN_ATTRS)
        if t_adaln is not None:
            _extract_diff_adaln(out, f"{p}.ct.adaln", t_adaln)
        post_ln = _extract_post_lnorm(blk)
        if post_ln is not None:
            _put_norm(out, f"{p}.ct.post_ln", post_ln)
    return out


def patch_atom_transformer_module(
    mod: Any,
    *,
    plugin_name: str,
    orig_registry: weakref.WeakKeyDictionary[Any, Any],
    default_kv_mode: str = "none",
    strict: bool = False,
    cache: Any | None = None,
    attn_mask_bias: float = -1e9,
    allow_inference_cache: bool = False,
) -> PatchResult:
    """Attach a reversible wrapper dispatching ``32x128`` ``AtomTransformer`` to ``atom_transformer_fwd``."""
    torch = _require_torch()
    from ariax_formers.torch import ops as torch_ops
    from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    if is_instance_method_patched(mod, "forward", owner_plugin=plugin_name):
        if not promote_autopth_instance(mod, plugin_name, auto_instances=_AUTO_PATCHED_INSTANCES, lock=_WS_LOCK):
            return PatchResult(plugin_name, active=True, reason="already_patched", patched_symbols=(f"{type(mod).__name__}.forward",))
        orig_registry.pop(mod, None)
    if is_instance_method_patched(mod, "forward"):
        return PatchResult(plugin_name, active=False, reason="already_owned_by_other_plugin")
    spec = detect_atom_transformer_module(mod, default_kv_mode=default_kv_mode, attn_mask_bias=attn_mask_bias)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match supported AtomTransformer signature")
        return PatchResult(plugin_name, active=False, reason="atom_transformer_unsupported")

    _frozen_diff_bundles: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            op_name = "atom_transformer_fwd"

            def _decline(reason: str) -> Any:
                record_decline(plugin_name, op_name, reason)
                _record_receiver_decline(
                    plugin_name,
                    op_name,
                    reason,
                    inst=self_mod,
                    orig_fn=target_for_meta,
                    args=args,
                    kwargs=kwargs,
                )
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if not native_trunk_enabled() or self_mod.training:
                return _decline("disabled_or_training")
            if not callable(getattr(torch_ops, "atom_transformer_fwd", None)):
                return _decline("atom_transformer_op_unavailable")
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)
            bound_vals, bind_reason = _bind_contract_or_varargs(
                bind_fn, bind_inst, args, kwargs, contract=_ATOM_TRANSFORMER_CONTRACT
            )
            if bound_vals is None:
                return _decline(f"contract:{bind_reason}")
            a = bound_vals.get("a")
            s_cond = bound_vals.get("s_cond")
            z_bias = bound_vals.get("z_bias")
            atom_mask = bound_vals.get("atom_mask")
            if not all(isinstance(t, torch.Tensor) for t in (a, s_cond, z_bias)):
                return _decline("non_tensor_inputs")
            ok_acc, acc_reason = _can_accelerate_module(self_mod, a, s_cond, z_bias)
            if not ok_acc:
                return _decline(acc_reason)
            dtype_ok, (a_in, s_in, z_in), orig_dtypes, dt_reason = _prepare_cuda_bf16_inputs(
                (a, s_cond, z_bias), allow_cast_fp32=_bf16_denoiser_enabled()
            )
            if not dtype_ok:
                return _decline(dt_reason)
            orig_a_dt = orig_dtypes[0]
            op_flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
            if spec.is_double_gated:
                op_flags |= int(OpFlag.BOLTZGEN_DOUBLE_GATE)
            if spec.has_q_bias:
                op_flags |= int(OpFlag.SINGLE_Q_BIAS)
            if spec.has_go_bias:
                op_flags |= int(OpFlag.SINGLE_GO_BIAS)
            if spec.has_qk_norm:
                op_flags |= _op_flag_bit("DIFF_QK_NORM")
            if spec.has_post_lnorm:
                op_flags |= _op_flag_bit("DIFF_POST_LNORM")
            if spec.kv_mode == "chained":
                op_flags |= _op_flag_bit("ATOM_KV_CHAINED")
            elif spec.kv_mode == "parallel":
                op_flags |= _op_flag_bit("ATOM_KV_PARALLEL")
            raw_atom_bias = not spec.precomputed_bias
            if spec.precomputed_bias:
                op_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
            slab_flags = (
                (op_flags | int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS))
                if raw_atom_bias
                else op_flags
            )
            slab_c_z = 0 if raw_atom_bias else spec.c_z
            if spec.precomputed_bias:
                if z_in.ndim in (4, 5) and int(z_in.shape[-1]) == spec.n_blocks * spec.h_s:
                    hcache = _get_pair_bias_hoist_cache()
                    z_in = _hoist_cache_get_or_compute(
                        hcache,
                        self_mod,
                        f"atom_packed:{spec.w_q}:{spec.w_k}",
                        z_bias,
                        lambda: _repack_atom_packed_bias(z_in, spec.n_blocks, spec.h_s, spec.w_q, spec.w_k),
                        n_blocks=spec.n_blocks,
                        h_s=spec.h_s,
                        allow_inference=hoist_inference_tensors_enabled(),
                        source_layout=1,
                        allow_parent_scope=False,
                    )

            eff_arch = _resolve_cuda_arch_for_device(a_in.device)
            if eff_arch is None:
                return _decline("unsupported_cuda_arch")
            prec_pol = "bf16_ref" if a_in.device.type == "cpu" else "bf16"
            params = list(self_mod.parameters())
            try:
                pack_kwargs: dict[str, Any] = dict(
                    device=a_in.device,
                    model_kind=int(ModelKind.DIFFUSION),
                    op_flags=slab_flags,
                    n_blocks=spec.n_blocks,
                    c_z=slab_c_z,
                    c_z_mid=0,
                    c_s=spec.c_s,
                    c_m=0,
                    h_tri=0,
                    d_tri=0,
                    h_s=spec.h_s,
                    d_s=spec.d_s,
                    h_m=0,
                    d_m=0,
                    trans_factor=spec.trans_factor,
                    eps_norm=spec.eps_norm,
                    norm_has_offset=False,
                    arch_id=eff_arch,
                    attn_mask_bias=spec.attn_mask_bias,
                )
                if _ops_accepts_kwarg(pack_pairformer_slab, "c_s_cond"):
                    pack_kwargs["c_s_cond"] = spec.c_s_cond
                blocked_a, _ = _is_capturing_uncached(
                    self_mod,
                    params,
                    device=a_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(ModelKind.DIFFUSION),
                    op_flags=slab_flags,
                    cache=active_cache,
                )
                if blocked_a:
                    return _decline("slab_unavailable_or_capturing")
                entry = active_cache.get_or_build(
                    self_mod,
                    params,
                    device=a_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=int(ModelKind.DIFFUSION),
                    op_flags=slab_flags,
                    allow_inference_cache=bool(allow_inference_cache),
                    builder=lambda: pack_pairformer_slab(
                        _strip_raw_apb_pair_weights(_extract_atom_transformer_tensors(self_mod, spec))
                        if raw_atom_bias
                        else _extract_atom_transformer_tensors(self_mod, spec),
                        **pack_kwargs,
                    ),
                )
                if raw_atom_bias:
                    hcache = _get_pair_bias_hoist_cache()
                    hoisted_pb = _hoist_cache_get_or_compute(
                        hcache,
                        self_mod,
                        f"atom_raw_precomp:{spec.n_blocks}:{spec.h_s}:{spec.w_q}:{spec.w_k}:{spec.eps_norm}",
                        z_bias,
                        lambda: _project_raw_atom_pair_bias_from_tensors(
                            _extract_atom_transformer_tensors(self_mod, spec),
                            z_in,
                            n_blocks=spec.n_blocks,
                            c_z=spec.c_z,
                            w_q=spec.w_q,
                            w_k=spec.w_k,
                            eps_norm=spec.eps_norm,
                        ),
                        slab=entry.slab,
                        use_e4m3=False,
                        n_blocks=spec.n_blocks,
                        h_s=spec.h_s,
                        allow_inference=hoist_inference_tensors_enabled(),
                        source_layout=0,
                        allow_parent_scope=False,
                    )
                    if hoisted_pb is None:
                        return _decline("atom_raw_pair_bias_projection_failed")
                    z_in = hoisted_pb[0] if isinstance(hoisted_pb, tuple) else hoisted_pb
                ws = _get_workspace(a_in.device)
                a_squeezed = a_in.ndim == 2
                s_arg = s_in
                mask_arg = (
                    atom_mask
                    if isinstance(atom_mask, torch.Tensor)
                    else torch.ones(a_in.shape[:-1], dtype=torch.uint8, device=a_in.device)
                )
                if a_squeezed:
                    a_in = a_in.unsqueeze(0)
                    if s_arg.ndim == 2:
                        s_arg = s_arg.unsqueeze(0)
                    if mask_arg.ndim == 1:
                        mask_arg = mask_arg.unsqueeze(0)
                res = _try_atom_transformer_fwd(
                    a_in,
                    s_arg,
                    z_in,
                    mask_arg,
                    entry.slab,
                    ws,
                    op_flags=slab_flags,
                    n_blocks=spec.n_blocks,
                    h_s=spec.h_s,
                    d_s=spec.d_s,
                    w_q=spec.w_q,
                    w_k=spec.w_k,
                    single_trans_hidden=spec.single_trans_hidden,
                    eps_norm=spec.eps_norm,
                    attn_mask_bias=spec.attn_mask_bias,
                )
                if res is None:
                    return _decline("atom_transformer_dispatch_failed")
                out_t = res[0] if isinstance(res, tuple) else res
                if a_squeezed and isinstance(out_t, torch.Tensor) and out_t.ndim == 3 and int(out_t.shape[0]) == 1:
                    out_t = out_t.squeeze(0)
                out_t = _restore_tensor_dtype(out_t, orig_a_dt)
            except Exception as exc:
                logger.debug("%s %s dispatch failed: %s", plugin_name, op_name, exc)
                return _decline(f"dispatch_error:{type(exc).__name__}")
            record_dispatch(plugin_name, op_name, "cuda" if a_in.is_cuda else "cpu")
            return out_t

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not is_instance_method_patched(mod, "forward", owner_plugin=plugin_name):
        unpatch_instance_method(mod, "forward", plugin_name)
    installed = patch_instance_method(
        mod, "forward", _wrapper_factory, owner_plugin=plugin_name, strict=strict
    )
    if not installed:
        return PatchResult(plugin_name, active=False, reason="patch_ownership_conflict")
    if captured_orig:
        _attach_weak_wrapped(mod, "forward", captured_orig[0], orig_kind)
    orig_registry[mod] = orig_token
    return PatchResult(
        plugin_name,
        active=True,
        reason="patched_atom_transformer",
        patched_symbols=(f"{type(mod).__name__}.forward",),
    )


def _is_boltz_fp32_seq_pairformer(mod: Any, blk0: Any) -> bool:
    """Return True for upstream Boltz ``PairformerLayer`` running sequence stack in FP32."""
    mod_m = str(getattr(type(mod), "__module__", "") or "")
    blk_m = str(getattr(type(blk0), "__module__", "") or "")
    if mod_m.startswith("boltz.") or blk_m.startswith("boltz."):
        if _get_norm(blk0, ("pre_norm_s",)) is not None:
            attn = _get_blk_sub(blk0, _APB_ATTRS)
            if attn is not None and _get_norm(attn, ("norm_s", "layer_norm_s", "ln_s")) is None:
                return True
    return False


def _is_nonzero_bias(bias: Any) -> bool:
    """Return True if *bias* is non-None and non-zero (or meta/uninspectable)."""
    if bias is None:
        return False
    if bool(getattr(bias, "is_meta", False)):
        return True
    try:
        return bool(bias.detach().any().item())
    except Exception:
        return True


def _single_track_compatible_for_fused_fp32(layers: Sequence[Any], spec: Boltz2ModuleSpec) -> bool:
    """Zero-sync compatibility gate for fused ``SINGLE_SEQ_FP32`` pairformer dispatch."""
    want_off = bool(spec.norm_has_offset)
    want_eps = float(spec.eps_norm)
    for blk in layers:
        pre_norm_s = _get_norm(blk, ("pre_norm_s",))
        if pre_norm_s is None:
            return False
        if (getattr(pre_norm_s, "bias", None) is not None) != want_off:
            return False
        pn_eps = getattr(pre_norm_s, "eps", None)
        if pn_eps is None or abs(float(pn_eps) - want_eps) > 1e-12:
            return False

        apb = _get_blk_sub(blk, _APB_ATTRS)
        if apb is None:
            return False
        proj_v = _get_linear_with_sub(apb, ("proj_v", "linear_v", "v"), ("attention", "mha"))
        if proj_v is not None and getattr(proj_v, "bias", None) is not None:
            return False
        proj_k = _get_linear_with_sub(apb, ("proj_k", "linear_k", "k"), ("attention", "mha"))
        if proj_k is not None and getattr(proj_k, "bias", None) is not None:
            return False
        _, proj_z = _get_apb_z_norm_and_linear(apb)
        if proj_z is not None and getattr(proj_z, "bias", None) is not None:
            return False

        ts = _get_blk_sub(blk, _TS_ATTRS)
        if ts is None:
            return False
        ts_ln = _get_norm(ts, ("norm", "layer_norm", "ln", "layernorm1", "layer_norm_1", "norm1"))
        if ts_ln is None:
            return False
        if (getattr(ts_ln, "bias", None) is not None) != want_off:
            return False
        ts_eps = getattr(ts_ln, "eps", None)
        if ts_eps is None or abs(float(ts_eps) - want_eps) > 1e-12:
            return False
        resolved = _resolve_transition_linears(ts)
        if resolved is None:
            return False
        _, parts = resolved
        if any(getattr(lin, "bias", None) is not None for lin in parts.values()):
            return False
    return True


def _has_live_single_track_hooks(layers: Sequence[Any]) -> bool:
    """Return True if any block's single-track submodules hold live PyTorch hooks."""
    for blk in layers:
        for sub in (
            _get_norm(blk, ("pre_norm_s",)),
            _get_blk_sub(blk, _APB_ATTRS),
            _get_blk_sub(blk, _TS_ATTRS),
        ):
            if sub is None:
                continue
            d = getattr(sub, "__dict__", None)
            if isinstance(d, dict) and any(d.get(attr) for attr in _LIVE_HOOK_DICT_ATTRS):
                return True
            if _module_has_live_descendant_hooks(sub):
                return True
    return False


def _is_cuda_stream_capturing_safe(device: Any) -> bool:
    if getattr(device, "type", None) != "cuda":
        return False
    try:
        torch = _require_torch()
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _boltz2_fp32_seq_enabled() -> bool:
    """Exact FP32 sequence stack mode for upstream Boltz-2 PairformerModule.

    Enabled by default (opt-out via ``AFM_BOLTZ2_FP32_SEQ=0``) because upstream
    Boltz-2 disables autocast around its O(L) sequence stack; keeping it in FP32
    cuts ``s_out`` max error ~20x for <14% Pairformer overhead.
    """
    return (get_env_str("AFM_BOLTZ2_FP32_SEQ") or "1").strip().lower() in ("1", "true", "yes", "on")


def _extract_boltz2_pair_block_tensors(blk: Any) -> dict[str, Any]:
    """Extract pair-only weights for a single Boltz-2 Pairformer block."""
    tensors: dict[str, Any] = {}
    _extract_trimul(tensors, "b0.tm_out", _get_blk_sub(blk, _TM_OUT_ATTRS))  # type: ignore[arg-type]
    _extract_trimul(tensors, "b0.tm_in", _get_blk_sub(blk, _TM_IN_ATTRS))  # type: ignore[arg-type]
    _extract_triattn(tensors, "b0.ta_start", _get_blk_sub(blk, _TA_START_ATTRS))  # type: ignore[arg-type]
    _extract_triattn(tensors, "b0.ta_end", _get_blk_sub(blk, _TA_END_ATTRS))  # type: ignore[arg-type]
    _extract_transition(tensors, "b0.tz", _get_blk_sub(blk, _TZ_ATTRS))  # type: ignore[arg-type]
    return tensors


def _attn_accepts_k_in(attn_mod: Any) -> bool:
    """Return True if ``attn_mod.forward`` explicitly declares a ``k_in`` parameter."""
    fn = getattr(attn_mod, "forward", None)
    if not callable(fn):
        return False
    try:
        return "k_in" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def patch_module(
    mod: Any,
    *,
    strict: bool = False,
    cache: Any | None = None,
    assume_all_valid_mask: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str = "exact",
    allow_inference_cache: bool = False,
    vram_tape_budget_gb: float | str = "auto",
) -> PatchResult:
    """Attach a deepcopy-safe, reversible zero-patch wrapper onto a Boltz-2 module instance."""
    torch = _require_torch()
    from ariax_formers.torch.ops import ModelKind, OpFlag, resolve_pf_vram_budget_bytes
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    prec_flags = _resolve_precision_mode_flags(precision_mode, strict=True)
    eff_enable_frozen_bwd = bool(enable_frozen_bwd) and not _prec_forbids_frozen_bwd(prec_flags)
    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    if is_instance_method_patched(mod, "forward", owner_plugin="boltz2") and not promote_autopth_instance(
        mod, "boltz2", auto_instances=_AUTO_PATCHED_INSTANCES, lock=_WS_LOCK, unpatch_fn=unpatch_module
    ):
        return PatchResult("boltz2", active=True, reason="already_patched", patched_symbols=(f"{type(mod).__name__}.forward",))
    spec = detect_boltz2_module(mod)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match Boltz-2 structural signature")
        return PatchResult("boltz2", active=False, reason="structural_signature_mismatch")
    slab_op_flags = spec.op_flags | prec_flags

    _frozen_diff_bundles: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)

            def _decline(op_name: str, reason: str) -> Any:
                record_decline("boltz2", op_name, reason)
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if spec.kind == "pairformer":
                op_name = "pairformer_fwd"
                if is_verify_declined("boltz2", op_name, self_mod):
                    return _decline(op_name, "verify_mismatch_cached")
                bound_vals, bind_reason = _bind_contract_or_varargs(
                    bind_fn, bind_inst, args, kwargs, contract=_BOLTZ2_PAIRFORMER_CONTRACT
                )
                if bound_vals is None:
                    return _decline(op_name, f"contract:{bind_reason}")
                s = bound_vals.get("s")
                z = bound_vals.get("z")
                seq_mask = bound_vals.get("seq_mask")
                pair_mask = bound_vals.get("pair_mask")
                if not (isinstance(s, torch.Tensor) and isinstance(z, torch.Tensor)):
                    return _decline(op_name, "non_tensor_inputs")
                if (seq_mask is not None and not isinstance(seq_mask, torch.Tensor)) or (
                    pair_mask is not None and not isinstance(pair_mask, torch.Tensor)
                ):
                    return _decline(op_name, "non_tensor_masks")
                sm_was_none = seq_mask is None
                pm_was_none = pair_mask is None
                if seq_mask is None:
                    seq_mask = _tag_all_valid_mask(torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device))
                if pair_mask is None:
                    pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
                if not _supported_batch_and_masks(z, s=s, seq_mask=seq_mask, pair_mask=pair_mask):
                    return _decline(op_name, "unsupported_batch_or_mask_shape")
                if _autograd_active(torch) and (seq_mask.requires_grad or pair_mask.requires_grad):
                    return _decline(op_name, "mask_requires_grad")
                ok, acc_reason = _can_accelerate_module(self_mod, s, z, allow_frozen_input_grad=eff_enable_frozen_bwd)
                if not ok:
                    return _decline(op_name, acc_reason)
                dtype_ok, (s_in, z_in), (orig_s_dt, orig_z_dt), dt_reason = _prepare_cuda_bf16_inputs(
                    (s, z), allow_cast_fp32=False
                )
                if not dtype_ok:
                    return _decline(op_name, dt_reason)
                if z_in.device.type == "mps":
                    if (
                        self_mod.training
                        or _autograd_active(torch)
                        or (bool(torch.is_grad_enabled()) and (z_in.requires_grad or s_in.requires_grad))
                    ):
                        return _decline(op_name, "mps_training_or_grad_disabled")
                    layers_pf_m = _get_layers(self_mod)
                    blk0_m = layers_pf_m[0] if layers_pf_m is not None else None
                    is_fp32_seq_m = blk0_m is not None and _is_boltz_fp32_seq_pairformer(self_mod, blk0_m)
                    if (
                        (is_fp32_seq_m and z_in.dtype in (torch.bfloat16, torch.float16))
                        or (s_in.dtype == torch.float32 and z_in.dtype in (torch.bfloat16, torch.float16))
                        or (s_in.dtype != z_in.dtype)
                    ):
                        return _decline(op_name, "mps_fp32_seq_unsupported")
                    _mps_mask_flags, mps_mask_class = _resolve_op_mask_flags_and_class(
                        pair_mask=pair_mask,
                        seq_mask=seq_mask,
                        pair_mask_was_none=pm_was_none,
                        seq_mask_was_none=sm_was_none,
                        assume_all_valid_mask=assume_all_valid_mask,
                        has_seq_mask=True,
                        allow_uncached_inference_scan=True,
                    )
                    if not _is_pair_mask_supported_for_native(mps_mask_class):
                        return _decline(op_name, f"mask:{mps_mask_class}")
                    if mps_mask_class != "all_valid" and _has_fully_masked_attention_row(
                        pair_mask, None if sm_was_none else seq_mask
                    ):
                        return _decline(op_name, "mask:fully_masked_row")
                    try:
                        from ariax_formers.metal import _mps_dispatch

                        mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                            "pairformer",
                            self_mod,
                            {"s": s_in, "z": z_in, "pair_mask": pair_mask, "seq_mask": seq_mask},
                            weights=_extract_boltz2_tensors(self_mod, spec),
                            n_blocks=spec.n_blocks,
                            op_flags=slab_op_flags,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            h_s=spec.h_s,
                            d_s=spec.d_s,
                            eps=spec.eps_norm,
                            norm_has_offset=spec.norm_has_offset,
                            attn_mask_bias=-1e6,
                        )
                    except Exception:
                        mps_res = None
                    if mps_res is None:
                        return _decline(op_name, "mps_unsupported")
                    s_out_m, z_out_m = mps_res
                    s_out_m = _restore_tensor_dtype(s_out_m, orig_s_dt)
                    z_out_m = _restore_tensor_dtype(z_out_m, orig_z_dt)
                    out_m = maybe_verify_output(
                        "boltz2",
                        op_name,
                        self_mod,
                        lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                        (s_out_m, z_out_m),
                    )
                    if not is_verify_declined("boltz2", op_name, self_mod):
                        record_dispatch("boltz2", op_name, "mps")
                    return out_m
                eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                if eff_arch is None:
                    return _decline(op_name, "unsupported_cuda_arch")
                save_for_bwd = bool(
                    eff_enable_frozen_bwd
                    and torch.is_grad_enabled()
                    and not torch.is_inference_mode_enabled()
                    and (z_in.requires_grad or s_in.requires_grad)
                )
                mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                    pair_mask=pair_mask,
                    seq_mask=seq_mask,
                    pair_mask_was_none=pm_was_none,
                    seq_mask_was_none=sm_was_none,
                    assume_all_valid_mask=assume_all_valid_mask,
                    has_seq_mask=True,
                    allow_uncached_inference_scan=True,
                )
                if not _is_pair_mask_supported_for_native(mask_class):
                    return _decline(op_name, f"mask:{mask_class}")
                call_flags = slab_op_flags | mask_flags
                if mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                    call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
                try:
                    layers_pf = _get_layers(self_mod)
                    blk0_pf = layers_pf[0] if layers_pf is not None else None
                    is_boltz_fp32_seq = blk0_pf is not None and _is_boltz_fp32_seq_pairformer(self_mod, blk0_pf)
                    use_fp32_seq = (
                        _boltz2_fp32_seq_enabled()
                        and not save_for_bwd
                        and layers_pf is not None
                        and all(
                            _get_norm(b, ("pre_norm_s",)) is not None
                            and _get_blk_sub(b, _APB_ATTRS) is not None
                            and _get_blk_sub(b, _TS_ATTRS) is not None
                            for b in layers_pf
                        )
                    )
                    single_seq_fp32_flag = int(getattr(OpFlag, "SINGLE_SEQ_FP32", 0))
                    use_fused_fp32_seq = (
                        use_fp32_seq
                        and single_seq_fp32_flag != 0
                        and z_in.device.type == "cuda"
                        and layers_pf is not None
                        and all(
                            getattr(b, "s_post_norm", None) is None
                            or isinstance(getattr(b, "s_post_norm", None), torch.nn.Identity)
                            for b in layers_pf
                        )
                        and not _has_live_single_track_hooks(layers_pf)
                        and _single_track_compatible_for_fused_fp32(layers_pf, spec)
                    )
                    fused_fp32_done = False
                    if use_fused_fp32_seq:
                        fused_slab_flags = slab_op_flags | single_seq_fp32_flag
                        fused_call_flags = call_flags | single_seq_fp32_flag
                        s_in_fp32 = s.float().contiguous()
                        try:
                            slab = _get_boltz2_slab(
                                self_mod,
                                spec,
                                z_in.device,
                                active_cache,
                                op_flags=fused_slab_flags,
                                allow_inference_cache=allow_inference_cache,
                                arch_id=eff_arch,
                            )
                            if slab is None:
                                return _decline(op_name, "slab_unavailable_or_capturing")
                            ws = _get_workspace(z_in.device)
                            s_out, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                                s_in_fp32, z_in, seq_mask, pair_mask, slab, ws,
                                int(ModelKind.BOLTZ2), fused_call_flags, spec.n_blocks, spec.c_z_mid,
                                spec.h_tri, spec.d_tri, spec.h_s, spec.d_s,
                                spec.pair_trans_hidden, spec.single_trans_hidden,
                                spec.eps_norm, -1e6, spec.norm_has_offset, False, 0,
                            )
                            s_out = (
                                s_out.float()
                                if (is_boltz_fp32_seq and orig_s_dt in (torch.bfloat16, torch.float16))
                                else _restore_tensor_dtype(s_out, orig_s_dt)
                            )
                            z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                            fused_fp32_done = True
                        except (NotImplementedError, ValueError, RuntimeError) as fused_exc:
                            fmsg = str(fused_exc).lower()
                            is_unsupported = isinstance(fused_exc, (NotImplementedError, ValueError)) or (
                                "unsupported" in fmsg
                                or "not supported" in fmsg
                                or "single_seq_fp32" in fmsg
                            )
                            if not is_unsupported or _is_cuda_stream_capturing_safe(z_in.device):
                                raise
                            logger.debug(
                                "boltz2 fused SINGLE_SEQ_FP32 pairformer_fwd unsupported, falling back to pair_only_fwd loop: %s",
                                fused_exc,
                            )
                    if not fused_fp32_done and use_fp32_seq:
                        from ariax_formers.torch.ops import pack_pairformer_slab

                        po_mask_flags, po_mask_class = _resolve_op_mask_flags_and_class(
                            pair_mask=pair_mask,
                            pair_mask_was_none=pm_was_none,
                            assume_all_valid_mask=assume_all_valid_mask,
                            allow_separable_padded=False,
                            allow_uncached_inference_scan=True,
                        )
                        if not _is_pair_mask_supported_for_native(po_mask_class):
                            return _decline(op_name, f"mask:{po_mask_class}")
                        po_slab_flags = slab_op_flags & ~int(
                            OpFlag.SINGLE_APB | OpFlag.SINGLE_Q_BIAS | OpFlag.SINGLE_GO_BIAS
                        )
                        po_call_flags = po_slab_flags | po_mask_flags
                        if po_mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                            po_call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
                        prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
                        ws = _get_workspace(z_in.device)
                        z_cur = z_in
                        s_cur = s.float()
                        assert layers_pf is not None
                        # Pre-check capture safety across all blocks before launching block 0.
                        for blk_i in layers_pf:
                            b_params = list(blk_i.parameters())
                            blocked_b, _ = _is_capturing_uncached(
                                blk_i,
                                b_params,
                                device=z_in.device,
                                arch_id=eff_arch,
                                precision_policy=prec_pol,
                                model_kind=int(ModelKind.BOLTZ2),
                                op_flags=po_slab_flags,
                                cache=active_cache,
                            )
                            if blocked_b:
                                return _decline(op_name, "slab_unavailable_or_capturing")
                        for blk_i in layers_pf:
                            b_params = list(blk_i.parameters())
                            po_entry = active_cache.get_or_build(
                                blk_i,
                                b_params,
                                device=z_in.device,
                                arch_id=eff_arch,
                                precision_policy=prec_pol,
                                model_kind=int(ModelKind.BOLTZ2),
                                op_flags=po_slab_flags,
                                allow_inference_cache=bool(allow_inference_cache),
                                builder=lambda _b=blk_i: pack_pairformer_slab(
                                    _extract_boltz2_pair_block_tensors(_b),
                                    device=z_in.device,
                                    model_kind=int(ModelKind.BOLTZ2),
                                    op_flags=po_slab_flags,
                                    n_blocks=1,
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
                                    c_opm=0,
                                    attn_mask_bias=-1e6,
                                ),
                            )
                            z_cur, _ = torch.ops.ariax_formers.pair_only_fwd(
                                z_cur, pair_mask, po_entry.slab, ws,
                                int(ModelKind.BOLTZ2), po_call_flags, 1, spec.c_z_mid,
                                spec.h_tri, spec.d_tri, spec.pair_trans_hidden,
                                spec.eps_norm, spec.norm_has_offset, False,
                            )
                            with torch.autocast(device_type=z_cur.device.type, enabled=False):
                                pre_norm_s = _get_norm(blk_i, ("pre_norm_s",))
                                attn_i = _get_blk_sub(blk_i, _APB_ATTRS)
                                ts_i = _get_blk_sub(blk_i, _TS_ATTRS)
                                assert pre_norm_s is not None and attn_i is not None and ts_i is not None
                                s_normed = pre_norm_s(s_cur.float())
                                if _attn_accepts_k_in(attn_i):
                                    s_cur = s_cur.float() + attn_i(
                                        s=s_normed, z=z_cur.float(), mask=seq_mask.float(), k_in=s_normed
                                    )
                                else:
                                    s_cur = s_cur.float() + attn_i(
                                        s=s_normed, z=z_cur.float(), mask=seq_mask.float()
                                    )
                                s_cur = s_cur + ts_i(s_cur)
                                s_pn_i = getattr(blk_i, "s_post_norm", None)
                                if s_pn_i is not None:
                                    s_cur = s_pn_i(s_cur)
                        s_out = (
                            s_cur.float()
                            if (is_boltz_fp32_seq and orig_s_dt in (torch.bfloat16, torch.float16))
                            else _restore_tensor_dtype(s_cur, orig_s_dt)
                        )
                        z_out = _restore_tensor_dtype(z_cur, orig_z_dt)
                    elif not fused_fp32_done:
                        slab = _get_boltz2_slab(
                            self_mod,
                            spec,
                            z_in.device,
                            active_cache,
                            op_flags=slab_op_flags,
                            allow_inference_cache=allow_inference_cache,
                            arch_id=eff_arch,
                        )
                        if slab is None:
                            return _decline(op_name, "slab_unavailable_or_capturing")
                        ws = _get_workspace(z_in.device)
                        budget_b = (
                            resolve_pf_vram_budget_bytes(
                                vram_tape_budget_gb,
                                z_in.device,
                                num_blocks=spec.n_blocks,
                                seq_len=int(z_in.shape[-2]),
                                c_z=spec.c_z,
                                c_s=spec.c_s,
                                has_single=bool(call_flags & int(OpFlag.SINGLE_APB)),
                            )
                            if save_for_bwd
                            else 0
                        )
                        s_out, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                            s_in, z_in, seq_mask, pair_mask, slab, ws,
                            int(ModelKind.BOLTZ2), call_flags, spec.n_blocks, spec.c_z_mid,
                            spec.h_tri, spec.d_tri, spec.h_s, spec.d_s,
                            spec.pair_trans_hidden, spec.single_trans_hidden,
                            spec.eps_norm, -1e6, spec.norm_has_offset, save_for_bwd, budget_b,
                        )
                        # Upstream Boltz PairformerLayer executes its sequence stack under
                        # autocast(enabled=False) and always returns s in float32.
                        if is_boltz_fp32_seq and orig_s_dt in (torch.bfloat16, torch.float16):
                            s_out = s_out.to(dtype=torch.float32)
                        else:
                            s_out = _restore_tensor_dtype(s_out, orig_s_dt)
                        z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                except Exception as exc:
                    logger.debug("boltz2 %s native dispatch failed, falling back: %s", op_name, exc)
                    return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
                out = maybe_verify_output(
                    "boltz2",
                    op_name,
                    self_mod,
                    lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                    (s_out, z_out),
                )
                if not is_verify_declined("boltz2", op_name, self_mod):
                    record_dispatch("boltz2", op_name, "cuda" if z_in.is_cuda else "cpu")
                return out

            if spec.kind == "pairformer_noseq":
                op_name = "pair_only_fwd"
                if is_verify_declined("boltz2", op_name, self_mod):
                    return _decline(op_name, "verify_mismatch_cached")
                bound_vals, bind_reason = _bind_contract_or_varargs(
                    bind_fn, bind_inst, args, kwargs, contract=_BOLTZ2_PAIRFORMER_NOSEQ_CONTRACT
                )
                if bound_vals is None:
                    return _decline(op_name, f"contract:{bind_reason}")
                z = bound_vals.get("z")
                pair_mask = bound_vals.get("pair_mask")
                if not isinstance(z, torch.Tensor) or (pair_mask is not None and not isinstance(pair_mask, torch.Tensor)):
                    return _decline(op_name, "non_tensor_inputs")
                pm_was_none = pair_mask is None
                if pair_mask is None:
                    pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
                if not _supported_batch_and_masks(z, pair_mask=pair_mask):
                    return _decline(op_name, "unsupported_batch_or_mask_shape")
                if _autograd_active(torch) and pair_mask.requires_grad:
                    return _decline(op_name, "mask_requires_grad")
                ok, acc_reason = _can_accelerate_module(self_mod, z, allow_frozen_input_grad=eff_enable_frozen_bwd)
                if not ok:
                    return _decline(op_name, acc_reason)
                dtype_ok, (z_in,), (orig_z_dt,), dt_reason = _prepare_cuda_bf16_inputs(
                    (z,), allow_cast_fp32=False
                )
                if not dtype_ok:
                    return _decline(op_name, dt_reason)
                if z_in.device.type == "mps":
                    if (
                        self_mod.training
                        or _autograd_active(torch)
                        or (bool(torch.is_grad_enabled()) and z_in.requires_grad)
                    ):
                        return _decline(op_name, "mps_training_or_grad_disabled")
                    _mps_mask_flags, mps_mask_class = _resolve_op_mask_flags_and_class(
                        pair_mask=pair_mask,
                        pair_mask_was_none=pm_was_none,
                        assume_all_valid_mask=assume_all_valid_mask,
                        allow_separable_padded=False,
                        allow_uncached_inference_scan=True,
                    )
                    if not _is_pair_mask_supported_for_native(mps_mask_class):
                        return _decline(op_name, f"mask:{mps_mask_class}")
                    if mps_mask_class != "all_valid" and _has_fully_masked_attention_row(pair_mask):
                        return _decline(op_name, "mask:fully_masked_row")
                    try:
                        from ariax_formers.metal import _mps_dispatch

                        mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                            "pair_only",
                            self_mod,
                            {"z": z_in, "pair_mask": pair_mask},
                            weights=_extract_boltz2_tensors(self_mod, spec),
                            n_blocks=spec.n_blocks,
                            op_flags=slab_op_flags,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            eps=spec.eps_norm,
                            norm_has_offset=spec.norm_has_offset,
                            attn_mask_bias=-1e6,
                        )
                    except Exception:
                        mps_res = None
                    if mps_res is None:
                        return _decline(op_name, "mps_unsupported")
                    z_out_m = _restore_tensor_dtype(mps_res, orig_z_dt)
                    out_m = maybe_verify_output(
                        "boltz2",
                        op_name,
                        self_mod,
                        lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                        z_out_m,
                    )
                    if not is_verify_declined("boltz2", op_name, self_mod):
                        record_dispatch("boltz2", op_name, "mps")
                    return out_m
                eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                if eff_arch is None:
                    return _decline(op_name, "unsupported_cuda_arch")
                save_for_bwd = bool(
                    eff_enable_frozen_bwd
                    and torch.is_grad_enabled()
                    and not torch.is_inference_mode_enabled()
                    and z_in.requires_grad
                )
                mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                    pair_mask=pair_mask,
                    pair_mask_was_none=pm_was_none,
                    assume_all_valid_mask=assume_all_valid_mask,
                    allow_separable_padded=False,
                    allow_uncached_inference_scan=True,
                )
                if not _is_pair_mask_supported_for_native(mask_class):
                    return _decline(op_name, f"mask:{mask_class}")
                call_flags = slab_op_flags | mask_flags
                if mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                    call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
                try:
                    slab = _get_boltz2_slab(
                        self_mod,
                        spec,
                        z_in.device,
                        active_cache,
                        op_flags=slab_op_flags,
                        allow_inference_cache=allow_inference_cache,
                        arch_id=eff_arch,
                    )
                    if slab is None:
                        return _decline(op_name, "slab_unavailable_or_capturing")
                    ws = _get_workspace(z_in.device)
                    if save_for_bwd:
                        budget_b = resolve_pf_vram_budget_bytes(
                            vram_tape_budget_gb,
                            z_in.device,
                            num_blocks=spec.n_blocks,
                            seq_len=int(z_in.shape[-2]),
                            c_z=spec.c_z,
                            c_s=0,
                            has_single=False,
                        )
                        empty_s_dtype = torch.bfloat16 if z_in.dtype == torch.float32 else z_in.dtype
                        empty_s = torch.empty((0,), dtype=empty_s_dtype, device=z_in.device)
                        empty_sm = torch.empty((0,), dtype=z_in.dtype, device=z_in.device)
                        _, z_out, _ = torch.ops.ariax_formers.pairformer_fwd(
                            empty_s, z_in, empty_sm, pair_mask, slab, ws,
                            int(ModelKind.BOLTZ2), call_flags & ~int(OpFlag.SINGLE_APB),
                            spec.n_blocks, spec.c_z_mid,
                            spec.h_tri, spec.d_tri, 0, 0,
                            spec.pair_trans_hidden, 0,
                            spec.eps_norm, -1e6, spec.norm_has_offset, True, budget_b,
                        )
                    else:
                        z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
                            z_in, pair_mask, slab, ws,
                            int(ModelKind.BOLTZ2), call_flags, spec.n_blocks, spec.c_z_mid,
                            spec.h_tri, spec.d_tri, spec.pair_trans_hidden,
                            spec.eps_norm, spec.norm_has_offset, False,
                        )
                    z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                except Exception as exc:
                    logger.debug("boltz2 %s native dispatch failed, falling back: %s", op_name, exc)
                    return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
                out = maybe_verify_output(
                    "boltz2",
                    op_name,
                    self_mod,
                    lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                    z_out,
                )
                if not is_verify_declined("boltz2", op_name, self_mod):
                    record_dispatch("boltz2", op_name, "cuda" if z_in.is_cuda else "cpu")
                return out

            # MSAModule: direct tensor signature (z, m, msa_mask, pair_mask) -> (z_out, m_out)
            # OR real Boltz-2 trunkv2 dict-input signature (z, emb, feats, use_kernels=False) -> z_out.
            op_name = "msa_module_fwd"
            if is_verify_declined("boltz2", op_name, self_mod):
                return _decline(op_name, "verify_mismatch_cached")
            arg2_probe = args[2] if len(args) > 2 else kwargs.get("msa_mask", kwargs.get("feats"))
            dict_call = isinstance(arg2_probe, Mapping)
            if dict_call:
                bound_vals, bind_reason = _bind_contract_or_varargs(
                    bind_fn, bind_inst, args, kwargs, contract=_BOLTZ2_MSA_DICT_CONTRACT
                )
                if bound_vals is None:
                    return _decline(op_name, f"contract:{bind_reason}")
                z = bound_vals.get("z")
                emb = bound_vals.get("emb")
                feats = bound_vals.get("feats")
                if not isinstance(z, torch.Tensor) or not isinstance(feats, Mapping):
                    return _decline(op_name, "non_tensor_inputs")
                if self_mod.training:
                    return _decline(op_name, "training_or_trainable")
                if _autograd_active(torch):
                    if any(p.requires_grad for p in self_mod.parameters()):
                        return _decline(op_name, "param_requires_grad")
                    if z.requires_grad or (isinstance(emb, torch.Tensor) and emb.requires_grad):
                        return _decline(op_name, "input_requires_grad")
                if bool(getattr(self_mod, "subsample_msa", False)):
                    msa_feat_chk = feats.get("msa")
                    n_msa_chk = 2
                    if isinstance(msa_feat_chk, torch.Tensor) and msa_feat_chk.ndim in (2, 3, 4):
                        is_int_chk = msa_feat_chk.dtype in (
                            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
                        )
                        if is_int_chk and msa_feat_chk.ndim in (2, 3):
                            n_msa_chk = int(msa_feat_chk.shape[-2])
                        elif msa_feat_chk.ndim >= 3:
                            n_msa_chk = int(msa_feat_chk.shape[-3])
                    if n_msa_chk > 1:
                        return _decline(op_name, "subsample_msa_enabled")
                prep = _prepare_dict_msa_inputs(
                    self_mod,
                    feats,
                    z,
                    emb,
                    msa_proj_names=("msa_proj", "linear_no_bias_m"),
                    s_proj_names=("s_proj", "linear_no_bias_s"),
                    subsample_flag_attr="subsample_msa",
                    subsample_size_attr="num_subsampled_msa",
                )
                if prep is None:
                    return _decline(op_name, "msa_dict_prep_declined")
                m, msa_mask, pair_mask, mm_was_none, pm_was_none = prep
            else:
                bound_vals, bind_reason = _bind_contract_or_varargs(
                    bind_fn, bind_inst, args, kwargs, contract=_BOLTZ2_MSA_DIRECT_CONTRACT
                )
                if bound_vals is None:
                    return _decline(op_name, f"contract:{bind_reason}")
                z = bound_vals.get("z")
                m = bound_vals.get("m")
                msa_mask = bound_vals.get("msa_mask")
                pair_mask = bound_vals.get("pair_mask")
                if not (isinstance(z, torch.Tensor) and isinstance(m, torch.Tensor)):
                    return _decline(op_name, "non_tensor_inputs")
                if (msa_mask is not None and not isinstance(msa_mask, torch.Tensor)) or (
                    pair_mask is not None and not isinstance(pair_mask, torch.Tensor)
                ):
                    return _decline(op_name, "non_tensor_masks")
                mm_was_none = msa_mask is None
                pm_was_none = pair_mask is None
                if msa_mask is None:
                    msa_mask = _tag_all_valid_mask(torch.ones(m.shape[:-1], dtype=m.dtype, device=m.device))
                if pair_mask is None:
                    pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
            if not _supported_batch_and_masks(z, m=m, msa_mask=msa_mask, pair_mask=pair_mask):
                return _decline(op_name, "unsupported_batch_or_mask_shape")
            if z.is_cuda and spec.c_opm != 32:
                return _decline(op_name, "cuda_opm_dim_unsupported")
            ok, acc_reason = _can_accelerate_module(self_mod, z, m, msa_mask, pair_mask)
            if not ok:
                return _decline(op_name, acc_reason)
            dtype_ok, (m_in, z_in), (orig_m_dt, orig_z_dt), dt_reason = _prepare_cuda_bf16_inputs(
                (m, z), allow_cast_fp32=False
            )
            if not dtype_ok:
                return _decline(op_name, dt_reason)
            if z_in.device.type == "mps":
                if (
                    self_mod.training
                    or _autograd_active(torch)
                    or (bool(torch.is_grad_enabled()) and (z_in.requires_grad or m_in.requires_grad))
                ):
                    return _decline(op_name, "mps_training_or_grad_disabled")
                if m_in.dtype != z_in.dtype or z_in.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    return _decline(op_name, "mps_dtype_mismatch")
                _mps_mask_flags, mps_mask_class = _resolve_op_mask_flags_and_class(
                    pair_mask=pair_mask,
                    msa_mask=msa_mask,
                    pair_mask_was_none=pm_was_none,
                    msa_mask_was_none=mm_was_none,
                    assume_all_valid_mask=assume_all_valid_mask,
                    has_msa_mask=True,
                    allow_separable_padded=False,
                    allow_uncached_inference_scan=True,
                )
                if not _is_combined_all_valid_mask_flags(_mps_mask_flags, mps_mask_class):
                    return _decline(
                        op_name,
                        f"mask:{mps_mask_class if mps_mask_class != 'all_valid' else 'msa_not_all_valid'}",
                    )
                try:
                    from ariax_formers.metal import _mps_dispatch

                    is_swiglu_m = bool(slab_op_flags & int(getattr(OpFlag, "TRANS_SWIGLU", 0)))
                    mps_res = _mps_dispatch.dispatch_plugin_msa_stack(
                        self_mod,
                        m_in,
                        z_in,
                        weights=_extract_boltz2_tensors(self_mod, spec),
                        n_blocks=spec.n_blocks,
                        h_pwa=spec.h_msa,
                        d_pwa=spec.d_msa,
                        h_tri=spec.h_tri,
                        d_tri=spec.d_tri,
                        msa_mask=None if mm_was_none else msa_mask,
                        pair_mask=None if pm_was_none else pair_mask,
                        opm_after_pwa=bool(slab_op_flags & int(getattr(OpFlag, "MSA_OPM_AFTER_PWA", 0))),
                        skip_last_msa=bool(slab_op_flags & int(getattr(OpFlag, "MSA_SKIP_LAST_M_UPDATE", 0))),
                        opm_bias_after_mean=bool(slab_op_flags & int(getattr(OpFlag, "OPM_BIAS_AFTER_MEAN", 0))),
                        pair_is_relu=not is_swiglu_m,
                        msa_is_relu=not is_swiglu_m,
                        norm_has_offset=spec.norm_has_offset,
                        eps=spec.eps_norm,
                        opm_eps=1e-3,
                    )
                except Exception:
                    mps_res = None
                if mps_res is None:
                    return _decline(op_name, "mps_unsupported")
                m_out_m, z_out_m = mps_res
                z_out_m = _restore_tensor_dtype(z_out_m, orig_z_dt)
                m_out_m = _restore_tensor_dtype(m_out_m, orig_m_dt)
                cand_out_m = z_out_m if dict_call else (z_out_m, m_out_m)
                out_m = maybe_verify_output(
                    "boltz2",
                    op_name,
                    self_mod,
                    lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                    cand_out_m,
                )
                if not is_verify_declined("boltz2", op_name, self_mod):
                    record_dispatch("boltz2", op_name, "mps")
                return out_m
            eff_arch = _resolve_cuda_arch_for_device(z_in.device)
            if eff_arch is None:
                return _decline(op_name, "unsupported_cuda_arch")
            mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                pair_mask=pair_mask,
                msa_mask=msa_mask,
                pair_mask_was_none=pm_was_none,
                msa_mask_was_none=mm_was_none,
                assume_all_valid_mask=assume_all_valid_mask,
                has_msa_mask=True,
                allow_separable_padded=False,
                allow_uncached_inference_scan=True,
            )
            if not _is_pair_mask_supported_for_native(mask_class):
                return _decline(op_name, f"mask:{mask_class}")
            call_flags = slab_op_flags | mask_flags
            if mask_flags != int(getattr(OpFlag, "MASK_ALL_VALID", 1 << 17)):
                call_flags |= int(getattr(OpFlag, "MASK_PRESERVE_INVALID_RESIDUAL", 1 << 19))
            msa_mask_arg = msa_mask
            if z_in.is_cuda and (
                mm_was_none or _classify_single_mask_all_valid(msa_mask) == "all_valid"
            ):
                msa_mask_arg = torch.empty((0,), dtype=torch.uint8, device=z_in.device)
            try:
                slab = _get_boltz2_slab(
                    self_mod,
                    spec,
                    z_in.device,
                    active_cache,
                    op_flags=slab_op_flags,
                    allow_inference_cache=allow_inference_cache,
                    arch_id=eff_arch,
                )
                if slab is None:
                    return _decline(op_name, "slab_unavailable_or_capturing")
                ws = _get_workspace(z_in.device)
                m_out, z_out, _ = torch.ops.ariax_formers.msa_module_fwd(
                    m_in, z_in, msa_mask_arg, pair_mask, slab, ws,
                    int(ModelKind.MSA_PAIRFORMER), call_flags, spec.n_blocks, spec.c_z_mid,
                    spec.c_opm, spec.h_tri, spec.d_tri, spec.h_msa, spec.d_msa,
                    spec.pair_trans_hidden, spec.msa_trans_hidden,
                    spec.eps_norm, 1e-3, spec.norm_has_offset, False,
                )
                z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                m_out = _restore_tensor_dtype(m_out, orig_m_dt)
            except Exception as exc:
                logger.debug("boltz2 %s native dispatch failed, falling back: %s", op_name, exc)
                return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
            cand_out = z_out if dict_call else (z_out, m_out)
            out = maybe_verify_output(
                "boltz2",
                op_name,
                self_mod,
                lambda: _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)),
                cand_out,
            )
            if not is_verify_declined("boltz2", op_name, self_mod):
                record_dispatch("boltz2", op_name, "cuda" if z_in.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not is_instance_method_patched(mod, "forward", owner_plugin="boltz2"):
        unpatch_instance_method(mod, "forward", "boltz2")
    installed = patch_instance_method(
        mod, "forward", _wrapper_factory, owner_plugin="boltz2", strict=strict
    )
    if not installed:
        return PatchResult("boltz2", active=False, reason="patch_ownership_conflict")
    if captured_orig:
        _attach_weak_wrapped(mod, "forward", captured_orig[0], orig_kind)
    _ORIGINAL_INST_FORWARDS[mod] = orig_token
    return PatchResult("boltz2", active=True, reason=f"patched_{spec.kind}", patched_symbols=(f"{type(mod).__name__}.forward",))


def unpatch_module(mod: Any) -> PatchResult:
    """Restore original ``forward``, ``sample``, and ``preconditioned_network_forward`` on *mod*."""
    removed_fwd = unpatch_instance_method(mod, "forward", "boltz2")
    removed_sample = unpatch_instance_method(mod, "sample", "boltz2")
    removed_precond = unpatch_instance_method(mod, "preconditioned_network_forward", "boltz2")
    removed_pm = bool(removed_fwd or removed_sample or removed_precond)
    orig = _ORIGINAL_INST_FORWARDS.pop(mod, None)
    if not removed_pm and orig is None:
        return PatchResult("boltz2", active=False, reason="not_patched")
    fwd_still_patched = is_instance_method_patched(mod, "forward")
    if (
        not removed_fwd
        and orig is not None
        and not fwd_still_patched
        and can_fallback_restore_forward(mod, "boltz2")
    ):
        _restore_orig_forward(mod, orig)
    if not removed_pm and fwd_still_patched:
        return PatchResult("boltz2", active=False, reason="owned_by_other_plugin")
    _reset_diff_graph_runner(mod)
    try:
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE
        GLOBAL_TORCH_SLAB_CACHE.invalidate(mod)
    except ImportError:
        pass
    return PatchResult("boltz2", active=False, reason="unpatched")


class Boltz2Plugin(UpstreamPlugin):
    name = "boltz2"
    trigger_modules = (
        "boltz.model.modules.trunk",
        "boltz.model.modules.trunkv2",
        "boltz.model.layers.pairformer",
        "boltz.model.modules.affinity",
        "boltz.model.modules.transformers",
        "boltz.model.modules.transformersv2",
        "boltz.model.modules.encoders",
        "boltz.model.modules.encodersv2",
        "boltz.model.modules.diffusionv2",
        "boltz.model.loss.diffusionv2",
    )

    def __init__(self) -> None:
        super().__init__()
        self._enable_frozen_bwd = True
        self._precision_mode = "exact"
        self._allow_inference_cache = False

    @guarded_plugin_patch
    def patch(
        self,
        *,
        strict: bool = False,
        enable_frozen_bwd: bool = True,
        precision_mode: str | None = None,
        allow_inference_cache: bool = False,
    ) -> PatchResult:
        eff_precision_mode = _resolve_torch_plugin_precision_mode(precision_mode, strict=strict)
        eff_source = current_patch_source()
        already_active = self._active
        prev_source, upgrading_source, should_apply_config = begin_plugin_config_upgrade(
            self, eff_source=eff_source, already_active=already_active
        )

        prev_cfg = (self._enable_frozen_bwd, self._precision_mode, self._allow_inference_cache)
        if should_apply_config:
            self._enable_frozen_bwd = bool(enable_frozen_bwd)
            self._precision_mode = eff_precision_mode
            self._allow_inference_cache = bool(allow_inference_cache)
        config_changed = already_active and should_apply_config and (
            (self._enable_frozen_bwd, self._precision_mode, self._allow_inference_cache) != prev_cfg
        )
        patched: list[str] = []
        target_classes = (
            ("boltz.model.layers.pairformer", "PairformerModule"),
            ("boltz.model.layers.pairformer", "PairformerNoSeqModule"),
            ("boltz.model.modules.trunk", "PairformerModule"),
            ("boltz.model.modules.trunk", "PairformerNoSeqModule"),
            ("boltz.model.modules.trunkv2", "PairformerModule"),
            ("boltz.model.modules.trunkv2", "PairformerNoSeqModule"),
            ("boltz.model.modules.trunkv2", "MSAModule"),
            ("boltz.model.modules.trunk", "MSAModule"),
        )
        seen_classes: set[int] = set()
        found_any = False
        saw_explicit_api = False
        # A later import can reveal new classes after an explicit install.
        install_source = higher_patch_source(prev_source, eff_source)
        with patch_source_scope(install_source), PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in target_classes:
                cls, opted_out = resolve_candidate_class(mod_name, cls_name)
                saw_explicit_api = saw_explicit_api or opted_out
                if cls is None:
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if detect_boltz2_module(inst) is not None and not is_instance_method_patched(inst, "forward"):
                            with patch_source_scope(cls_src):
                                res = patch_module(
                                    inst,
                                    enable_frozen_bwd=self._enable_frozen_bwd,
                                    precision_mode=self._precision_mode,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                with _WS_LOCK:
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

            for mod_name, cls_name in (
                ("boltz.model.modules.transformers", "DiffusionTransformer"),
                ("boltz.model.modules.transformersv2", "DiffusionTransformer"),
                ("boltz.model.modules.diffusionv2", "DiffusionTransformer"),
            ):
                cls, opted_out = resolve_candidate_class(mod_name, cls_name)
                saw_explicit_api = saw_explicit_api or opted_out
                if cls is None:
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_diff_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_diff_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if (
                            detect_diffusion_transformer_module(inst, attn_mask_bias=-1e6) is not None
                            and not is_instance_method_patched(inst, "forward")
                        ):
                            with patch_source_scope(cls_src):
                                res = patch_diffusion_transformer_module(
                                    inst,
                                    plugin_name=self.name,
                                    orig_registry=_ORIGINAL_INST_FORWARDS,
                                    attn_mask_bias=-1e6,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                with _WS_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
                            record_decline(self.name, "diff_transformer_detect", res.reason or "patch_inactive")
                            _record_receiver_decline(
                                self.name,
                                "diff_transformer_detect",
                                res.reason or "patch_inactive",
                                inst=inst,
                                orig_fn=orig_fn,
                                args=args,
                                kwargs=kwargs,
                            )
                        elif not is_instance_method_patched(inst, "forward"):
                            det_reason = "training_mode" if getattr(inst, "training", False) else "spec_not_matched"
                            record_decline(self.name, "diff_transformer_detect", det_reason)
                            _record_receiver_decline(
                                self.name,
                                "diff_transformer_detect",
                                det_reason,
                                inst=inst,
                                orig_fn=orig_fn,
                                args=args,
                                kwargs=kwargs,
                            )
                        return orig_fn(inst, *args, **kwargs)
                    return _cls_diff_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_diff_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

            for mod_name, cls_name in (
                ("boltz.model.modules.encodersv2", "AtomTransformer"),
                ("boltz.model.modules.encoders", "AtomTransformer"),
                ("boltz.model.modules.transformersv2", "AtomTransformer"),
            ):
                cls, opted_out = resolve_candidate_class(mod_name, cls_name)
                saw_explicit_api = saw_explicit_api or opted_out
                if cls is None:
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner is not None:
                    continue

                def _make_atom_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_atom_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if (
                            detect_atom_transformer_module(inst, default_kv_mode="none", attn_mask_bias=-1e6) is not None
                            and not is_instance_method_patched(inst, "forward")
                        ):
                            with patch_source_scope(cls_src):
                                res = patch_atom_transformer_module(
                                    inst,
                                    plugin_name=self.name,
                                    orig_registry=_ORIGINAL_INST_FORWARDS,
                                    default_kv_mode="none",
                                    attn_mask_bias=-1e6,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                with _WS_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
                        return orig_fn(inst, *args, **kwargs)
                    return _cls_atom_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_atom_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

            for mod_name, cls_name in (
                ("boltz.model.modules.diffusionv2", "AtomDiffusion"),
                ("boltz.model.modules.diffusion", "AtomDiffusion"),
            ):
                cls, opted_out = resolve_candidate_class(mod_name, cls_name)
                saw_explicit_api = saw_explicit_api or opted_out
                if cls is None:
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                if PATCH_MANAGER.get_owner(cls, "forward") is None:
                    def _make_adiff_wrapper(
                        orig_fn: Any,
                        _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                    ) -> Any:
                        @functools.wraps(orig_fn)
                        def _cls_adiff_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                            skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                            if skip:
                                return orig_fn(inst, *args, **kwargs)
                            needs_patch = not is_instance_method_patched(inst, "forward") or (
                                callable(getattr(inst, "preconditioned_network_forward", None))
                                and not is_instance_method_patched(inst, "preconditioned_network_forward")
                            )
                            if needs_patch:
                                with patch_source_scope(cls_src):
                                    res = patch_atom_diffusion_module(
                                        inst,
                                        plugin_name=self.name,
                                        orig_registry=_ORIGINAL_INST_FORWARDS,
                                    )
                                if res.active:
                                    with _WS_LOCK:
                                        _AUTO_PATCHED_INSTANCES.add(inst)
                                    return inst.forward(*args, **kwargs)
                            if native_trunk_enabled() and not getattr(inst, "training", False):
                                with _enter_boltz2_hoist_scope(inst, orig_fn, args, kwargs):
                                    return orig_fn(inst, *args, **kwargs)
                            return orig_fn(inst, *args, **kwargs)

                        return _cls_adiff_forward

                    PATCH_MANAGER.patch_attr_with(
                        cls,
                        "forward",
                        _make_adiff_wrapper,
                        owner_plugin=self.name,
                        allow_same_owner=True,
                    )
                    sym = f"{mod_name}.{cls_name}.forward"
                    if sym not in self._patched_symbols:
                        self._patched_symbols.append(sym)
                    patched.append(sym)

                if hasattr(cls, "sample") and PATCH_MANAGER.get_owner(cls, "sample") is None:
                    def _make_adiff_sample_wrapper(
                        orig_sample_fn: Any,
                        _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                    ) -> Any:
                        @functools.wraps(orig_sample_fn)
                        def _cls_adiff_sample(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                            skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst, "sample")
                            if skip:
                                return orig_sample_fn(inst, *args, **kwargs)
                            needs_patch = not is_instance_method_patched(inst, "forward") or (
                                callable(getattr(inst, "preconditioned_network_forward", None))
                                and not is_instance_method_patched(inst, "preconditioned_network_forward")
                            )
                            if needs_patch:
                                with patch_source_scope(cls_src):
                                    res = patch_atom_diffusion_module(
                                        inst,
                                        plugin_name=self.name,
                                        orig_registry=_ORIGINAL_INST_FORWARDS,
                                    )
                                if res.active:
                                    with _WS_LOCK:
                                        _AUTO_PATCHED_INSTANCES.add(inst)
                            with _diff_rollout_scope(inst):
                                if native_trunk_enabled() and not getattr(inst, "training", False):
                                    with _enter_boltz2_hoist_scope(inst, orig_sample_fn, args, kwargs):
                                        return orig_sample_fn(inst, *args, **kwargs)
                                return orig_sample_fn(inst, *args, **kwargs)

                        return _cls_adiff_sample

                    PATCH_MANAGER.patch_attr_with(
                        cls,
                        "sample",
                        _make_adiff_sample_wrapper,
                        owner_plugin=self.name,
                        allow_same_owner=True,
                    )
                    s_sym = f"{mod_name}.{cls_name}.sample"
                    if s_sym not in self._patched_symbols:
                        self._patched_symbols.append(s_sym)
                    patched.append(s_sym)

                if (
                    hasattr(cls, "preconditioned_network_forward")
                    and PATCH_MANAGER.get_owner(cls, "preconditioned_network_forward") is None
                ):
                    def _make_adiff_precond_wrapper(
                        orig_precond_fn: Any,
                        _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                    ) -> Any:
                        @functools.wraps(orig_precond_fn)
                        def _cls_adiff_precond(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                            skip, cls_src = should_skip_lazy_autopatch(
                                _cls_ref, inst, "preconditioned_network_forward"
                            )
                            if skip:
                                return orig_precond_fn(inst, *args, **kwargs)
                            if not is_instance_method_patched(inst, "preconditioned_network_forward"):
                                with patch_source_scope(cls_src):
                                    res = patch_atom_diffusion_module(
                                        inst,
                                        plugin_name=self.name,
                                        orig_registry=_ORIGINAL_INST_FORWARDS,
                                    )
                                if res.active and is_instance_method_patched(
                                    inst, "preconditioned_network_forward", owner_plugin=self.name
                                ):
                                    with _WS_LOCK:
                                        _AUTO_PATCHED_INSTANCES.add(inst)
                                    return inst.preconditioned_network_forward(*args, **kwargs)
                            if native_trunk_enabled() and not getattr(inst, "training", False):
                                with _enter_boltz2_hoist_scope(inst, orig_precond_fn, args, kwargs):
                                    return orig_precond_fn(inst, *args, **kwargs)
                            return orig_precond_fn(inst, *args, **kwargs)

                        return _cls_adiff_precond

                    PATCH_MANAGER.patch_attr_with(
                        cls,
                        "preconditioned_network_forward",
                        _make_adiff_precond_wrapper,
                        owner_plugin=self.name,
                        allow_same_owner=True,
                    )
                    p_sym = f"{mod_name}.{cls_name}.preconditioned_network_forward"
                    if p_sym not in self._patched_symbols:
                        self._patched_symbols.append(p_sym)
                    patched.append(p_sym)

            wra_candidates = (
                ("boltz.model.loss.diffusionv2", "weighted_rigid_align"),
                ("boltz.model.modules.diffusionv2", "weighted_rigid_align"),
            )
            wra_targets = tuple(
                pair for pair in wra_candidates if not should_skip_candidate_module(pair[0])
            )
            if len(wra_targets) < len(wra_candidates):
                saw_explicit_api = True
            kabsch_added = (
                _patch_weighted_rigid_align_symbols(
                    self.name,
                    wra_targets,
                    self._patched_symbols,
                )
                if wra_targets
                else []
            )
            if kabsch_added:
                found_any = True
                patched.extend(kabsch_added)

        if not found_any and not already_active:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            reason = "boltz2_not_installed"
            if strict:
                raise RuntimeError(f"Boltz-2 plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)

        def _cleanup(inst: Any) -> None:
            if not is_instance_method_patched(inst, "forward", owner_plugin=self.name):
                _ORIGINAL_INST_FORWARDS.pop(inst, None)
            _reset_diff_graph_runner(inst)

        self._active = True
        finalize_plugin_provenance(
            self,
            eff_source=eff_source,
            prev_source=prev_source,
            upgrading_source=upgrading_source,
            config_changed=config_changed,
            refresh_fn=lambda **kw: refresh_lazy_plugin_instances(
                self.name,
                auto_instances=_AUTO_PATCHED_INSTANCES,
                lock=_WS_LOCK,
                extra_registries=(_ORIGINAL_INST_FORWARDS,),
                attrs=("forward", "sample", "preconditioned_network_forward"),
                unpatch_fn=unpatch_module,
                cleanup_autopth=_cleanup,
                **kw,
            ),
            detail=(
                f"precision_mode={self._precision_mode}, enable_frozen_bwd={self._enable_frozen_bwd}, "
                f"allow_inference_cache={self._allow_inference_cache}"
            ),
        )
        if already_active:
            return PatchResult(
                self.name,
                active=True,
                reason="patched" if (patched or upgrading_source or config_changed) else "already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        return PatchResult(self.name, active=True, reason="patched", patched_symbols=tuple(patched))

    def unpatch(self) -> PatchResult:
        with _WS_LOCK:
            insts = list(_AUTO_PATCHED_INSTANCES)
            _AUTO_PATCHED_INSTANCES.clear()
        for inst in insts:
            if not is_instance_method_patched(inst, "forward") or is_instance_method_patched(
                inst, "forward", owner_plugin=self.name
            ):
                _reset_diff_graph_runner(inst)
            unpatch_module(inst)
        clear_boltz2_workspaces()
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        self._clear_patch_source()
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(Boltz2Plugin())


def patch_boltz2(
    *,
    strict: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str | None = None,
    allow_inference_cache: bool = False,
) -> PatchResult:
    return PLUGIN.patch(
        strict=strict,
        enable_frozen_bwd=enable_frozen_bwd,
        precision_mode=precision_mode,
        allow_inference_cache=allow_inference_cache,
    )


def unpatch_boltz2() -> PatchResult:
    return PLUGIN.unpatch()
