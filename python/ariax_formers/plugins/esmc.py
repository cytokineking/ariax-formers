# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch PyTorch plugin for standalone **ESMC**, **ESM3** (partial stack),
and **ESM2 / SaProt** (HuggingFace ``transformers`` & ``fair-esm``) with
eval-time **PEFT LoRA** effective-weight merging.

Design invariants:
  1. ZERO eager ``import torch``, ``import jax``, or ``import numpy`` at module
     import time so ``import ariax_formers.plugins`` stays pure-stdlib.
  2. Never mutates upstream parameters (including PEFT ``lora_A`` / ``lora_B`` /
     ``base_layer.weight``); merged effective weights live strictly inside the
     packed native slab cache keyed by active adapter names, scales, and tensor
     versions (bounded multi-adapter LRU per module).
  3. **ESM3 partial-stack acceleration**: runs geometric-attention prefix blocks
     (e.g. ``blocks[0]`` in ``esm3-sm-open-v1``) in unmodified stock PyTorch and
     dispatches ``blocks[prefix_blocks:]`` (e.g. ``blocks[1:48]``, 97.9% of
     compute!) natively to ``torch.ops.ariax_formers.esmc_fwd`` / ``esmc_bwd``.
  4. **Boolean ``attention_mask``** support for ``esm 3.4.1.post1`` / ``3.5.1``
     and HuggingFace 2D/4D additive padding masks.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import functools
import importlib
import inspect
import logging
import math
import os
import subprocess
import sys
import threading
import types
from typing import Any, Mapping, Sequence
import weakref

from ariax_formers.core.contract import (
    CallContract,
    bind_strict,
    is_verify_declined,
    maybe_verify_output,
    one_of,
    record_decline,
    record_dispatch,
)
from ariax_formers.core.env import (
    get_env_bool,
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
)
from ariax_formers.plugins._patch_helpers import (
    begin_plugin_config_upgrade,
    can_fallback_restore_forward,
    finalize_plugin_provenance,
    guarded_plugin_patch,
    is_autopatch_receiver_opted_out,
    resolve_candidate_class,
    should_skip_lazy_autopatch,
)
from ariax_formers.plugins.boltz2 import (
    _autograd_active,
    _capture_orig_forward,
    _get_workspace,
    _restore_orig_forward,
)

_LOG = logging.getLogger(__name__)
_STATE_LOCK = threading.RLock()
_MOD_PACK_LOCKS: weakref.WeakKeyDictionary[Any, threading.Lock] = weakref.WeakKeyDictionary()
_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_PATCHED_SPECS: weakref.WeakKeyDictionary[Any, EsmcStandaloneSpec] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SLAB_CACHE: weakref.WeakKeyDictionary[Any, OrderedDict[tuple[Any, ...], Any]] = (
    weakref.WeakKeyDictionary()
)
_SLAB_PRE_LOAD_HOOKS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_SLAB_STATE_DICT_HOOKS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_STAGED_RESIDENCY: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_STAGED_PRE_LOAD_HOOKS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_STAGED_STATE_DICT_HOOKS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_NATIVE_BUILD_UNAVAILABLE_KEYS: set[tuple[str, str]] = set()
_MAX_ADAPTER_SLABS_PER_MODULE = 8
_RESIDENCY_AUTO_VRAM_THRESHOLD_BYTES = 34 * (1 << 30)
_RESIDENCY_TOTAL_RELOADS = 0
_RESIDENCY_TOTAL_PARKS = 0
_RESIDENCY_PEAK_EMBED_BYTES = 0
_FORBIDDEN_SUB8_W8_TOKENS = ("e4m0", "e4m2", "int4", "fp4", "nf4", "mxfp4", "sub8")
_ESMC_SHIM_COMBINE_TLS = threading.local()


def current_esmc_shim_combine_request() -> dict[str, Any] | None:
    """Return active post-LN ESMC shim combine request on this thread, if any."""
    stack = getattr(_ESMC_SHIM_COMBINE_TLS, "stack", None)
    if not stack:
        return None
    return stack[-1]


@contextlib.contextmanager
def esmc_shim_combine_context(
    esm_s_combine: Any,
    *,
    apply_softmax: bool = False,
    ln_weight: Any | None = None,
    ln_bias: Any | None = None,
    ln_eps: float = 1e-5,
    post_final_ln: bool = True,
) -> Any:
    """Scope streaming post-LN + post-final-LN ``LanguageModelShim`` combine weights."""
    req: dict[str, Any] = {
        "weights": esm_s_combine,
        "apply_softmax": bool(apply_softmax),
        "ln_weight": ln_weight,
        "ln_bias": ln_bias,
        "ln_eps": float(ln_eps),
        "post_final_ln": bool(post_final_ln),
    }
    stack = getattr(_ESMC_SHIM_COMBINE_TLS, "stack", None)
    if stack is None:
        stack = []
        _ESMC_SHIM_COMBINE_TLS.stack = stack
    stack.append(req)
    try:
        yield
    finally:
        stack.pop()


def _can_fuse_esmc_final_ln(norm_mod: Any, spec: EsmcStandaloneSpec) -> bool:
    """Return True iff *norm_mod* is an affine ``nn.LayerNorm`` matching ``spec.ln_eps``."""
    import torch
    import torch.nn as nn

    if not isinstance(norm_mod, nn.LayerNorm):
        return False
    if not bool(getattr(norm_mod, "elementwise_affine", True)):
        return False
    if not isinstance(getattr(norm_mod, "weight", None), torch.Tensor):
        return False
    return abs(float(getattr(norm_mod, "eps", 1e-5)) - float(spec.ln_eps)) <= 1e-12


def _to_fp32_on_ref_device(t: Any, ref: Any) -> Any:
    import torch

    if isinstance(ref.device, torch.device) and t.device != ref.device:
        return t.to(device=ref.device, dtype=torch.float32)
    return t.float()


def _apply_deferred_esmc_final_ln_combine(
    x_normed_raw: Any,
    s_comb: Any,
    w_last: Any,
    combine_req: Mapping[str, Any],
    default_ln_eps: float,
) -> Any:
    import torch.nn.functional as F

    h_last = x_normed_raw.float()
    cln_w = combine_req["ln_weight"]
    if cln_w is not None:
        cln_b = combine_req["ln_bias"]
        comb_eps = float(combine_req["ln_eps"])
        eff_eps = comb_eps if comb_eps > 0.0 else float(default_ln_eps)
        cln_w_f = _to_fp32_on_ref_device(cln_w, h_last)
        cln_b_f = _to_fp32_on_ref_device(cln_b, h_last) if cln_b is not None else None
        h_last = F.layer_norm(h_last, (int(h_last.shape[-1]),), cln_w_f, cln_b_f, eff_eps)
    w_last_f = _to_fp32_on_ref_device(w_last, s_comb)
    return s_comb.float() + w_last_f * h_last


def _combine_stock_hidden_states(
    hidden_states: Any,
    combine_req: Mapping[str, Any],
    *,
    default_ln_eps: float,
) -> Any | None:
    """Combine stock hidden states using *combine_req* for ``AFM_VERIFY=1``."""
    import torch
    import torch.nn.functional as F

    if not isinstance(hidden_states, (tuple, list)) or not hidden_states:
        return None
    weights = combine_req["weights"]
    first_h = hidden_states[0]
    if not isinstance(weights, torch.Tensor) or not isinstance(first_h, torch.Tensor):
        return None
    cw_f = _to_fp32_on_ref_device(weights, first_h)
    if cw_f.ndim != 1:
        return None
    eff_cw = torch.softmax(cw_f, dim=0) if combine_req["apply_softmax"] else cw_f
    n_w = int(eff_cw.shape[0])
    if len(hidden_states) != n_w:
        return None
    cln_w = combine_req["ln_weight"]
    cln_b = combine_req["ln_bias"]
    comb_eps = float(combine_req["ln_eps"])
    eff_eps = comb_eps if comb_eps > 0.0 else float(default_ln_eps)
    c_dim = int(first_h.shape[-1])
    cln_w_f = _to_fp32_on_ref_device(cln_w, first_h) if cln_w is not None else None
    cln_b_f = _to_fp32_on_ref_device(cln_b, first_h) if cln_b is not None else None
    acc: Any | None = None
    for i in range(n_w):
        hi = hidden_states[i]
        if not isinstance(hi, torch.Tensor):
            return None
        hf = hi.float()
        if cln_w_f is not None:
            hf = F.layer_norm(hf, (c_dim,), cln_w_f, cln_b_f, eff_eps)
        term = hf * eff_cw[i]
        acc = term if acc is None else (acc + term)
    return acc


def _resolve_esmc_combine_request(mod: Any) -> dict[str, Any] | None:
    """Resolve active streaming combine request (shim TLS -> module attr -> esmfold2 TLS)."""
    import torch

    shim_req = current_esmc_shim_combine_request()
    if shim_req is not None:
        return shim_req
    attr_cw = getattr(mod, "_afm_esm_s_combine", None)
    if isinstance(attr_cw, torch.Tensor):
        return {
            "weights": attr_cw,
            "apply_softmax": bool(getattr(mod, "_afm_esm_s_combine_softmax", False)),
            "ln_weight": None,
            "ln_bias": None,
            "ln_eps": 1e-5,
            "post_final_ln": False,
        }
    try:
        from ariax_formers.plugins import esmfold2 as _ef2_mod

        ef2_req = _ef2_mod.current_esmc_combine_request()
    except Exception:
        ef2_req = None
    if ef2_req is None:
        return None
    cw, apply_sm = ef2_req
    return {
        "weights": cw,
        "apply_softmax": bool(apply_sm),
        "ln_weight": None,
        "ln_bias": None,
        "ln_eps": 1e-5,
        "post_final_ln": False,
    }


def _get_module_pack_lock(mod: Any) -> threading.Lock:
    with _STATE_LOCK:
        lk = _MOD_PACK_LOCKS.get(mod)
        if lk is None:
            lk = threading.Lock()
            _MOD_PACK_LOCKS[mod] = lk
        return lk


def _available_host_memory_bytes() -> int | None:
    """Return available host RAM in bytes via ``/proc/meminfo`` (Linux) or ``os.sysconf``."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except (OSError, ValueError):
        pass
    sysconf = getattr(os, "sysconf", None)
    if callable(sysconf):
        try:
            avail_pages = int(sysconf("SC_AVPHYS_PAGES"))
            page_size = int(sysconf("SC_PAGE_SIZE"))
            if avail_pages > 0 and page_size > 0:
                return avail_pages * page_size
        except (ValueError, OSError):
            pass
    return None


def _check_host_mem_for_staging(need_bytes: int, *, min_ratio: float = 1.5) -> tuple[bool, str]:
    avail = _available_host_memory_bytes()
    if avail is None:
        return True, "ok"
    required = int(math.ceil(max(0, int(need_bytes)) * float(min_ratio)))
    if avail < required:
        return False, f"insufficient_host_ram:{avail}<{required}"
    return True, "ok"


def _active_esmc_slab_storage_ptr(mod: Any) -> int | None:
    backing = getattr(mod, "_afm_esmc_slab_backing", None) or getattr(
        mod, "_afm_esmfold2_slab_backing", None
    )
    if backing is None:
        return None
    try:
        ptr = int(backing.storage_ptr)
        return ptr if ptr != 0 else None
    except Exception:
        return None


def _storage_range_overlaps(
    seen_ranges: list[tuple[int, int, int]],
    s_ptr: int,
    start_b: int,
    end_b: int,
) -> bool:
    for r_ptr, r_start, r_end in seen_ranges:
        if r_ptr == s_ptr and start_b < r_end and r_start < end_b:
            return True
    return False


def _tensor_byte_range(p: Any) -> tuple[int, int]:
    es = int(p.element_size())
    start_b = int(p.storage_offset()) * es
    end_b = start_b + int(p.numel()) * es
    return start_b, end_b


@dataclass(frozen=True)
class EsmcStandaloneSpec:
    """Detected structural spec for ESMC, ESM3 partial-stack, HF EsmcModel, or ESM2/SaProt."""

    kind: str  # "esmc" | "esm3_partial" | "hf_esmc_model" | "esm2_hf_model" | "esm2_hf" | "esm2_fair"
    n_total_layers: int
    prefix_blocks: int
    n_native_layers: int
    d_model: int
    n_heads: int
    head_dim: int
    ff_hidden: int
    residue_scaling_factor: float
    rope_base: float
    ln_eps: float
    attn_ln_has_bias: bool
    ffn_ln_has_bias: bool
    has_final_norm: bool
    return_style: str  # "quad" | "triple" | "pair" | "tensor" | "hf_base" | "fair_dict"
    op_flags: int
    has_lora: bool = False
    is_hf_esmc: bool = False


def _safe_tensor_token(t: Any) -> tuple[tuple[Any, ...], bool]:
    """Return ``((id, ptr, ver, dtype, shape), has_inference)`` without failing on InferenceTensor."""
    is_inf = False
    is_inf_fn = getattr(t, "is_inference", None)
    if callable(is_inf_fn):
        try:
            is_inf = bool(is_inf_fn())
        except RuntimeError:
            is_inf = True
    ver: int | None = None
    if not is_inf:
        try:
            ver = int(t._version)
        except Exception:
            is_inf = True
    return (
        (id(t), int(t.data_ptr()), ver, str(t.dtype), tuple(int(s) for s in t.shape)),
        bool(is_inf or ver is None),
    )


def _detach_non_inf(t: Any, *, dtype: Any | None = None) -> Any:
    is_inf = False
    is_inf_fn = getattr(t, "is_inference", None)
    if callable(is_inf_fn):
        try:
            is_inf = bool(is_inf_fn())
        except RuntimeError:
            is_inf = True
    base = t.detach().clone() if is_inf else t.detach()
    return base if dtype is None else base.to(dtype=dtype)


def _is_lora_linear_wrapper(mod: Any) -> bool:
    import torch.nn as nn

    base = getattr(mod, "base_layer", None)
    if not isinstance(base, nn.Linear):
        return False
    lora_a = getattr(mod, "lora_A", None)
    lora_b = getattr(mod, "lora_B", None)
    return isinstance(lora_a, (Mapping, nn.ModuleDict)) and isinstance(lora_b, (Mapping, nn.ModuleDict))


def _resolve_active_adapter_names(mod: Any, lora_a: Any, lora_b: Any) -> list[str]:
    active = getattr(mod, "active_adapters", None)
    if active is None:
        single = getattr(mod, "active_adapter", None)
        if isinstance(single, str):
            active = [single]
        elif isinstance(single, (list, tuple)):
            active = list(single)
        else:
            active = []
    if callable(active):
        active = active()
    out: list[str] = []
    for name in active:
        if isinstance(name, str) and name in lora_a and name in lora_b:
            out.append(name)
    return out


def _extract_param_ref(
    t: Any,
    *,
    materialize: bool,
    preserve_params: bool = False,
) -> Any:
    if not materialize:
        return t
    if preserve_params:
        is_inf = False
        is_inf_fn = getattr(t, "is_inference", None)
        if callable(is_inf_fn):
            try:
                is_inf = bool(is_inf_fn())
            except RuntimeError:
                is_inf = True
        if not is_inf:
            return t
    return _detach_non_inf(t)


def _extract_effective_linear(
    mod: Any,
    *,
    materialize: bool = True,
    preserve_params: bool = False,
) -> tuple[Any, Any | None, tuple[Any, ...], bool, bool, bool] | None:
    """Extract ``(w_eff, b_eff, version_token, has_inf, is_lora, has_req_grad)`` without mutation.

    Supports plain ``nn.Linear`` and duck-typed PEFT ``LoraLayer`` wrappers
    (zero ``import peft`` dependency).
    """
    import torch
    import torch.nn as nn

    if isinstance(mod, nn.Linear):
        w_tok, w_inf = _safe_tensor_token(mod.weight)
        b = mod.bias
        req_grad = bool(mod.weight.requires_grad)
        if b is not None:
            b_tok, b_inf = _safe_tensor_token(b)
            tok: tuple[Any, ...] = ("lin", w_tok, b_tok)
            has_inf = w_inf or b_inf
            req_grad = req_grad or bool(b.requires_grad)
        else:
            tok = ("lin", w_tok, None)
            has_inf = w_inf
        return (
            _extract_param_ref(mod.weight, materialize=materialize, preserve_params=preserve_params),
            (None if b is None else _extract_param_ref(b, materialize=materialize, preserve_params=preserve_params)),
            tok,
            has_inf,
            False,
            req_grad,
        )

    if not _is_lora_linear_wrapper(mod):
        return None

    base: nn.Linear = mod.base_layer
    base_w = base.weight
    base_b = base.bias
    bw_tok, bw_inf = _safe_tensor_token(base_w)
    bb_tok, bb_inf = (_safe_tensor_token(base_b) if base_b is not None else (None, False))
    req_grad = bool(base_w.requires_grad) or (base_b is not None and bool(base_b.requires_grad))

    merged = bool(getattr(mod, "merged", False))
    disabled = bool(getattr(mod, "disable_adapters", False))
    if merged and disabled:
        # PEFT unmerges adapters on forward when merged=True and disable_adapters=True;
        # returning base_w verbatim would silently retain merged adapter weights.
        return None
    if merged or disabled:
        tok = ("lora_base", merged, disabled, bw_tok, bb_tok)
        return (
            _extract_param_ref(base_w, materialize=materialize, preserve_params=preserve_params),
            (None if base_b is None else _extract_param_ref(base_b, materialize=materialize, preserve_params=preserve_params)),
            tok,
            bw_inf or bb_inf,
            True,
            req_grad,
        )

    lora_a = mod.lora_A
    lora_b = mod.lora_B
    scaling_map = getattr(mod, "scaling", {})
    use_dora = getattr(mod, "use_dora", {})
    adapters = _resolve_active_adapter_names(mod, lora_a, lora_b)

    w_eff = _detach_non_inf(base_w, dtype=torch.float32) if materialize else base_w
    has_inf = bw_inf or bb_inf
    adapter_toks: list[Any] = []
    for name in adapters:
        if isinstance(use_dora, Mapping) and bool(use_dora.get(name, False)):
            return None
        mod_a = lora_a[name]
        mod_b = lora_b[name]
        a_w = mod_a.weight if isinstance(mod_a, nn.Module) and hasattr(mod_a, "weight") else mod_a
        b_w = mod_b.weight if isinstance(mod_b, nn.Module) and hasattr(mod_b, "weight") else mod_b
        if not (isinstance(a_w, torch.Tensor) and isinstance(b_w, torch.Tensor)):
            return None
        if isinstance(mod_b, nn.Module):
            mb_bias = getattr(mod_b, "bias", None)
            if isinstance(mb_bias, torch.Tensor):
                # Fail open without host sync if lora_B carries a bias parameter.
                return None
        if a_w.ndim != 2 or b_w.ndim != 2 or int(b_w.shape[1]) != int(a_w.shape[0]):
            return None
        if (int(b_w.shape[0]), int(a_w.shape[1])) != tuple(int(s) for s in base_w.shape):
            return None
        raw_scale = scaling_map.get(name, 1.0) if isinstance(scaling_map, Mapping) else 1.0
        scale = float(raw_scale)
        if not math.isfinite(scale):
            return None
        at, a_inf = _safe_tensor_token(a_w)
        bt, b_inf = _safe_tensor_token(b_w)
        has_inf = has_inf or a_inf or b_inf
        req_grad = req_grad or bool(a_w.requires_grad) or bool(b_w.requires_grad)
        adapter_toks.append((name, scale, at, bt))
        if materialize:
            with torch.inference_mode(False), torch.no_grad():
                delta = _detach_non_inf(b_w, dtype=torch.float32) @ _detach_non_inf(a_w, dtype=torch.float32)
                w_eff = w_eff + scale * delta

    tok = ("lora_merged", bw_tok, bb_tok, tuple(adapter_toks))
    b_eff = None if base_b is None else (_detach_non_inf(base_b) if materialize else base_b)
    return w_eff, b_eff, tok, has_inf, True, req_grad


def _extract_raw_tensor_entry(t: Any) -> tuple[Any, tuple[Any, ...], bool, bool] | None:
    import torch

    if not isinstance(t, torch.Tensor):
        return None
    tok, has_inf = _safe_tensor_token(t)
    return _detach_non_inf(t), tok, has_inf, bool(t.requires_grad)


def _extract_esmc_block_dict(
    blk: Any,
    *,
    materialize: bool = True,
    preserve_params: bool = False,
) -> tuple[dict[str, Any], tuple[Any, ...], bool, bool, bool] | None:
    """Extract one ESMC/ESM3 non-geometric block dict (supports PEFT LoRA)."""
    import torch
    import torch.nn as nn

    if not isinstance(blk, nn.Module) or getattr(blk, "geom_attn", None) is not None:
        return None
    attn = getattr(blk, "attn", None)
    if not isinstance(attn, nn.Module):
        attn = blk

    toks: list[Any] = []
    has_inf = False
    is_lora = False
    req_grad = False

    def _add_lin(obj: Any) -> tuple[Any, Any | None] | None:
        nonlocal has_inf, is_lora, req_grad
        res = _extract_effective_linear(obj, materialize=materialize, preserve_params=preserve_params)
        if res is None:
            return None
        w, b, tok, inf, lora, rg = res
        toks.append(tok)
        has_inf = has_inf or inf
        is_lora = is_lora or lora
        req_grad = req_grad or rg
        return w, b

    def _add_raw(t: Any) -> Any | None:
        nonlocal has_inf, req_grad
        if not isinstance(t, torch.Tensor):
            return None
        tok, inf = _safe_tensor_token(t)
        toks.append(tok)
        has_inf = has_inf or inf
        req_grad = req_grad or bool(t.requires_grad)
        return _extract_param_ref(t, materialize=materialize, preserve_params=preserve_params)

    attn_ln_w = None
    attn_ln_b = None
    w_qkv = None
    ln_qkv = getattr(attn, "layernorm_qkv", None)
    if isinstance(ln_qkv, nn.Sequential) and len(ln_qkv) >= 2 and hasattr(ln_qkv[0], "weight"):
        attn_ln_w = _add_raw(ln_qkv[0].weight)
        lb = getattr(ln_qkv[0], "bias", None)
        attn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
        qkv_pair = _add_lin(ln_qkv[1])
        if qkv_pair is not None:
            w_qkv = qkv_pair[0]
            if qkv_pair[1] is not None:
                return None
    elif (
        isinstance(ln_qkv, nn.Module)
        and isinstance(getattr(ln_qkv, "layer_norm_weight", None), torch.Tensor)
        and isinstance(getattr(ln_qkv, "weight", None), torch.Tensor)
    ):
        attn_ln_w = _add_raw(ln_qkv.layer_norm_weight)
        lb = getattr(ln_qkv, "layer_norm_bias", None)
        attn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
        w_qkv = _add_raw(ln_qkv.weight)
    else:
        for nm in ("attn_ln", "norm1", "input_layernorm", "layer_norm", "pre_norm", "norm"):
            ln0 = getattr(attn, nm, None) or getattr(blk, nm, None)
            if isinstance(ln0, nn.Module) and isinstance(getattr(ln0, "weight", None), torch.Tensor):
                attn_ln_w = _add_raw(ln0.weight)
                lb = getattr(ln0, "bias", None)
                attn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
                break
        if attn_ln_w is None and isinstance(ln_qkv, nn.Module) and isinstance(getattr(ln_qkv, "weight", None), torch.Tensor):
            attn_ln_w = _add_raw(ln_qkv.weight)
            lb = getattr(ln_qkv, "bias", None)
            attn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
        for qk_name in ("qkv_proj", "w_qkv", "wqkv", "qkv"):
            cand = getattr(attn, qk_name, None)
            qkv_pair = _add_lin(cand)
            if qkv_pair is not None:
                w_qkv = qkv_pair[0]
                if qkv_pair[1] is not None:
                    return None
                break
            if isinstance(cand, torch.Tensor):
                w_qkv = _add_raw(cand)
                break

    q_ln = getattr(attn, "q_ln", None) or getattr(attn, "norm_q", None) or getattr(attn, "ln_q", None)
    k_ln = getattr(attn, "k_ln", None) or getattr(attn, "norm_k", None) or getattr(attn, "ln_k", None)
    if isinstance(q_ln, nn.Module) and getattr(q_ln, "bias", None) is not None:
        return None
    if isinstance(k_ln, nn.Module) and getattr(k_ln, "bias", None) is not None:
        return None
    q_ln_w = _add_raw(q_ln.weight if isinstance(q_ln, nn.Module) else q_ln)
    k_ln_w = _add_raw(k_ln.weight if isinstance(k_ln, nn.Module) else k_ln)

    w_o = None
    for o_name in ("out_proj", "o_proj", "proj"):
        cand = getattr(attn, o_name, None)
        o_pair = _add_lin(cand)
        if o_pair is not None:
            w_o = o_pair[0]
            if o_pair[1] is not None:
                return None
            break
        if isinstance(cand, torch.Tensor):
            w_o = _add_raw(cand)
            break

    ffn = getattr(blk, "ffn", None)
    if not isinstance(ffn, nn.Module):
        ffn = getattr(blk, "mlp", None)
    if not isinstance(ffn, nn.Module):
        return None

    ffn_ln_w = None
    ffn_ln_b = None
    w_12 = None
    w_3 = None
    if isinstance(ffn, nn.Sequential) and len(ffn) >= 4 and hasattr(ffn[0], "weight"):
        ffn_ln_w = _add_raw(ffn[0].weight)
        lb = getattr(ffn[0], "bias", None)
        ffn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
        p12 = _add_lin(ffn[1])
        p3 = _add_lin(ffn[3])
        if p12 is not None:
            w_12 = p12[0]
            if p12[1] is not None:
                return None
        if p3 is not None:
            w_3 = p3[0]
            if p3[1] is not None:
                return None
    else:
        if isinstance(getattr(ffn, "layer_norm_weight", None), torch.Tensor):
            ffn_ln_w = _add_raw(ffn.layer_norm_weight)
            lb = getattr(ffn, "layer_norm_bias", None)
            ffn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
        else:
            for nm in ("layer_norm", "layernorm", "norm", "ln"):
                fln = getattr(ffn, nm, None)
                if isinstance(fln, nn.Module) and isinstance(getattr(fln, "weight", None), torch.Tensor):
                    ffn_ln_w = _add_raw(fln.weight)
                    lb = getattr(fln, "bias", None)
                    ffn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
                    break
            if ffn_ln_w is None:
                for nm in ("ffn_ln", "norm2", "post_attention_layernorm", "mlp_ln"):
                    fln = getattr(blk, nm, None)
                    if isinstance(fln, nn.Module) and isinstance(getattr(fln, "weight", None), torch.Tensor):
                        ffn_ln_w = _add_raw(fln.weight)
                        lb = getattr(fln, "bias", None)
                        ffn_ln_b = _add_raw(lb) if isinstance(lb, torch.Tensor) else None
                        break
        for n12 in ("fc1_weight", "w12", "fc1", "gate_up_proj", "w1"):
            cand = getattr(ffn, n12, None)
            p12 = _add_lin(cand)
            if p12 is not None:
                w_12 = p12[0]
                if p12[1] is not None:
                    return None
                break
            if isinstance(cand, torch.Tensor):
                w_12 = _add_raw(cand)
                break
        for n3 in ("fc2_weight", "w3", "fc2", "down_proj", "w2"):
            cand = getattr(ffn, n3, None)
            p3 = _add_lin(cand)
            if p3 is not None:
                w_3 = p3[0]
                if p3[1] is not None:
                    return None
                break
            if isinstance(cand, torch.Tensor):
                w_3 = _add_raw(cand)
                break

    if any(t is None for t in (attn_ln_w, w_qkv, q_ln_w, k_ln_w, w_o, ffn_ln_w, w_12, w_3)):
        return None
    d = int(w_o.shape[0])
    if (
        d < 64
        or (d % 64) != 0
        or tuple(w_o.shape) != (d, d)
        or tuple(w_qkv.shape) != (3 * d, d)
        or tuple(attn_ln_w.shape) != (d,)
        or tuple(q_ln_w.shape) != (d,)
        or tuple(k_ln_w.shape) != (d,)
        or tuple(ffn_ln_w.shape) != (d,)
        or w_12.ndim != 2
        or w_3.ndim != 2
        or int(w_12.shape[1]) != d
        or int(w_3.shape[0]) != d
        or int(w_12.shape[0]) != 2 * int(w_3.shape[1])
        or int(w_3.shape[1]) <= 0
        or (int(w_3.shape[1]) % 16) != 0
    ):
        return None
    entry: dict[str, Any] = {
        "attn_ln_w": attn_ln_w,
        "w_qkv": w_qkv,
        "q_ln_w": q_ln_w,
        "k_ln_w": k_ln_w,
        "w_o": w_o,
        "ffn_ln_w": ffn_ln_w,
        "w_12": w_12,
        "w_3": w_3,
    }
    if attn_ln_b is not None:
        entry["attn_ln_b"] = attn_ln_b
    if ffn_ln_b is not None:
        entry["ffn_ln_b"] = ffn_ln_b
    return entry, tuple(toks), has_inf, is_lora, req_grad


def _build_esm2_layer_entry(
    *,
    an_w: Any,
    an_b: Any | None,
    q_w: Any,
    q_b: Any | None,
    k_w: Any,
    k_b: Any | None,
    v_w: Any,
    v_b: Any | None,
    o_w: Any,
    o_b: Any | None,
    fn_w: Any,
    fn_b: Any | None,
    up_w: Any,
    up_b: Any | None,
    dn_w: Any,
    dn_b: Any | None,
    materialize: bool,
) -> dict[str, Any]:
    import torch

    def _cat3(a: Any, b: Any, c: Any) -> Any:
        if not materialize:
            return a
        if a.dtype == b.dtype == c.dtype:
            return torch.cat((a, b, c), dim=0).contiguous()
        return torch.cat((a.float(), b.float(), c.float()), dim=0).contiguous()

    def _zero_like_bias(w: Any) -> Any:
        return torch.zeros((int(w.shape[0]),), dtype=torch.float32, device=w.device)

    d_model = int(o_w.shape[0])
    if materialize:
        qb = q_b if q_b is not None else _zero_like_bias(q_w)
        kb = k_b if k_b is not None else _zero_like_bias(k_w)
        vb = v_b if v_b is not None else _zero_like_bias(v_w)
        w_qkv = _cat3(q_w, k_w, v_w)
        b_qkv = _cat3(qb, kb, vb)
        out: dict[str, Any] = {
            "attn_ln_w": an_w,
            "attn_ln_b": an_b if an_b is not None else torch.zeros((d_model,), dtype=torch.float32, device=an_w.device),
            "w_qkv": w_qkv,
            "b_qkv": b_qkv,
            "w_o": o_w,
            "b_o": o_b if o_b is not None else _zero_like_bias(o_w),
            "ffn_ln_w": fn_w,
            "ffn_ln_b": fn_b if fn_b is not None else torch.zeros((d_model,), dtype=torch.float32, device=fn_w.device),
            "w_12": up_w,
            "b_up": up_b if up_b is not None else _zero_like_bias(up_w),
            "w_3": dn_w,
            "b_down": dn_b if dn_b is not None else _zero_like_bias(dn_w),
        }
    else:
        out = {
            "attn_ln_w": an_w,
            "w_qkv_shape": (3 * int(q_w.shape[0]), int(q_w.shape[1])),
            "w_o": o_w,
            "ffn_ln_w": fn_w,
            "w_12": up_w,
            "w_3": dn_w,
        }
    return out


def _extract_esm2_hf_block_dict(
    blk: Any,
    *,
    materialize: bool = True,
    preserve_params: bool = False,
) -> tuple[dict[str, Any], tuple[Any, ...], bool, bool, bool] | None:
    """Extract one HuggingFace ``EsmLayer`` (Pre-LN + rotary only, PEFT LoRA aware)."""
    import torch
    import torch.nn as nn

    if not isinstance(blk, nn.Module):
        return None
    attn = getattr(blk, "attention", None)
    if not isinstance(attn, nn.Module):
        return None
    self_attn = getattr(attn, "self", None)
    attn_out = getattr(attn, "output", None)
    inter = getattr(blk, "intermediate", None)
    out_mod = getattr(blk, "output", None)
    if not all(isinstance(m, nn.Module) for m in (self_attn, attn_out, inter, out_mod)):
        return None
    # Require rotary embeddings (ESM2 / SaProt), non-decoder, and Pre-LN layout (reject ESM-1b / Post-LN).
    if bool(getattr(blk, "is_decoder", False)) or bool(getattr(self_attn, "is_decoder", False)):
        return None
    pos_type = getattr(self_attn, "position_embedding_type", None)
    if getattr(self_attn, "rotary_embeddings", None) is None and pos_type != "rotary":
        return None
    attn_ln = getattr(self_attn, "LayerNorm", None)
    if not isinstance(attn_ln, nn.Module) or not isinstance(getattr(attn_ln, "weight", None), torch.Tensor):
        attn_ln = getattr(attn, "LayerNorm", None)
    ffn_ln = getattr(blk, "LayerNorm", None)
    if not (
        isinstance(attn_ln, nn.Module)
        and isinstance(getattr(attn_ln, "weight", None), torch.Tensor)
        and isinstance(ffn_ln, nn.Module)
        and isinstance(getattr(ffn_ln, "weight", None), torch.Tensor)
    ):
        return None

    toks: list[Any] = []
    has_inf = False
    is_lora = False
    req_grad = False

    def _lin(obj: Any) -> tuple[Any, Any | None] | None:
        nonlocal has_inf, is_lora, req_grad
        res = _extract_effective_linear(obj, materialize=materialize, preserve_params=preserve_params)
        if res is None:
            return None
        w, b, tok, inf, lora, rg = res
        toks.append(tok)
        has_inf = has_inf or inf
        is_lora = is_lora or lora
        req_grad = req_grad or rg
        return w, b

    def _raw(t: Any) -> Any | None:
        nonlocal has_inf, req_grad
        if not isinstance(t, torch.Tensor):
            return None
        tok, inf = _safe_tensor_token(t)
        toks.append(tok)
        has_inf = has_inf or inf
        req_grad = req_grad or bool(t.requires_grad)
        return _extract_param_ref(t, materialize=materialize, preserve_params=preserve_params)

    an_w = _raw(attn_ln.weight)
    an_b = _raw(attn_ln.bias) if isinstance(getattr(attn_ln, "bias", None), torch.Tensor) else None
    fn_w = _raw(ffn_ln.weight)
    fn_b = _raw(ffn_ln.bias) if isinstance(getattr(ffn_ln, "bias", None), torch.Tensor) else None
    pq = _lin(getattr(self_attn, "query", None))
    pk = _lin(getattr(self_attn, "key", None))
    pv = _lin(getattr(self_attn, "value", None))
    po = _lin(getattr(attn_out, "dense", None))
    pup = _lin(getattr(inter, "dense", None))
    pdn = _lin(getattr(out_mod, "dense", None))
    if None in (an_w, fn_w, pq, pk, pv, po, pup, pdn):
        return None
    assert pq is not None and pk is not None and pv is not None and po is not None and pup is not None and pdn is not None
    d = int(po[0].shape[0])
    if (
        int(pq[0].shape[0]) != d
        or int(pk[0].shape[0]) != d
        or int(pv[0].shape[0]) != d
        or int(pq[0].shape[1]) != d
        or int(po[0].shape[1]) != d
        or int(pup[0].shape[1]) != d
        or int(pdn[0].shape[0]) != d
        or int(pup[0].shape[0]) != int(pdn[0].shape[1])
    ):
        return None
    entry = _build_esm2_layer_entry(
        an_w=an_w, an_b=an_b,
        q_w=pq[0], q_b=pq[1], k_w=pk[0], k_b=pk[1], v_w=pv[0], v_b=pv[1],
        o_w=po[0], o_b=po[1],
        fn_w=fn_w, fn_b=fn_b,
        up_w=pup[0], up_b=pup[1], dn_w=pdn[0], dn_b=pdn[1],
        materialize=materialize,
    )
    return entry, tuple(toks), has_inf, is_lora, req_grad


def _extract_hf_esmc_block_dict(
    blk: Any,
    *,
    materialize: bool = True,
    preserve_params: bool = False,
) -> tuple[dict[str, Any], tuple[Any, ...], bool, bool, bool] | None:
    """Extract one HuggingFace ``EsmcLayer`` (RoPE, full-dim QK-LN, SwiGLU, PEFT LoRA aware)."""
    import torch
    import torch.nn as nn

    if not isinstance(blk, nn.Module):
        return None
    attn = getattr(blk, "self_attn", None)
    mlp = getattr(blk, "mlp", None)
    attn_ln = getattr(blk, "input_layernorm", None)
    ffn_ln = getattr(blk, "post_attention_layernorm", None)
    if not all(isinstance(m, nn.Module) for m in (attn, mlp, attn_ln, ffn_ln)):
        return None
    if not isinstance(getattr(attn_ln, "weight", None), torch.Tensor):
        return None
    if not isinstance(getattr(ffn_ln, "weight", None), torch.Tensor):
        return None
    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    if not isinstance(q_norm, nn.Module) or not isinstance(k_norm, nn.Module):
        return None
    if getattr(q_norm, "bias", None) is not None or getattr(k_norm, "bias", None) is not None:
        return None

    toks: list[Any] = []
    has_inf = False
    is_lora = False
    req_grad = False

    def _lin(obj: Any) -> tuple[Any, Any | None] | None:
        nonlocal has_inf, is_lora, req_grad
        res = _extract_effective_linear(obj, materialize=materialize, preserve_params=preserve_params)
        if res is None:
            return None
        w, b, tok, inf, lora, rg = res
        toks.append(tok)
        has_inf = has_inf or inf
        is_lora = is_lora or lora
        req_grad = req_grad or rg
        return w, b

    def _raw(t: Any) -> Any | None:
        nonlocal has_inf, req_grad
        if not isinstance(t, torch.Tensor):
            return None
        tok, inf = _safe_tensor_token(t)
        toks.append(tok)
        has_inf = has_inf or inf
        req_grad = req_grad or bool(t.requires_grad)
        return _extract_param_ref(t, materialize=materialize, preserve_params=preserve_params)

    def _cat_rows(tensors: tuple[Any, ...]) -> Any:
        if not materialize:
            return tensors[0]
        if all(t.dtype == tensors[0].dtype for t in tensors[1:]):
            return torch.cat(tensors, dim=0).contiguous()
        return torch.cat(tuple(t.float() for t in tensors), dim=0).contiguous()

    an_w = _raw(attn_ln.weight)
    an_b = _raw(attn_ln.bias) if isinstance(getattr(attn_ln, "bias", None), torch.Tensor) else None
    fn_w = _raw(ffn_ln.weight)
    fn_b = _raw(ffn_ln.bias) if isinstance(getattr(ffn_ln, "bias", None), torch.Tensor) else None
    q_ln_w = _raw(getattr(q_norm, "weight", None))
    k_ln_w = _raw(getattr(k_norm, "weight", None))
    pq = _lin(getattr(attn, "q_proj", None))
    pk = _lin(getattr(attn, "k_proj", None))
    pv = _lin(getattr(attn, "v_proj", None))
    po = _lin(getattr(attn, "o_proj", None))
    pg = _lin(getattr(mlp, "gate_proj", None))
    pu = _lin(getattr(mlp, "up_proj", None))
    pd = _lin(getattr(mlp, "down_proj", None))
    if None in (an_w, fn_w, q_ln_w, k_ln_w, pq, pk, pv, po, pg, pu, pd):
        return None
    assert pq is not None and pk is not None and pv is not None and po is not None
    assert pg is not None and pu is not None and pd is not None
    # Native ESMC kernel requires bias-free QKV/O/MLP projections and MHA (no GQA/MQA).
    if any(p[1] is not None for p in (pq, pk, pv, po, pg, pu, pd)):
        return None
    d = int(po[0].shape[0])
    ff = int(pd[0].shape[1])
    if (
        d < 64
        or (d % 64) != 0
        or ff <= 0
        or (ff % 16) != 0
        or tuple(po[0].shape) != (d, d)
        or tuple(pq[0].shape) != (d, d)
        or tuple(pk[0].shape) != (d, d)
        or tuple(pv[0].shape) != (d, d)
        or tuple(an_w.shape) != (d,)
        or tuple(fn_w.shape) != (d,)
        or tuple(q_ln_w.shape) != (d,)
        or tuple(k_ln_w.shape) != (d,)
        or tuple(pg[0].shape) != (ff, d)
        or tuple(pu[0].shape) != (ff, d)
        or tuple(pd[0].shape) != (d, ff)
    ):
        return None
    # EsmcMLP uses F.silu(gate_proj(x)) * up_proj(x) -> SwiGLU [gate; up].
    entry: dict[str, Any] = {
        "attn_ln_w": an_w,
        "w_qkv": _cat_rows((pq[0], pk[0], pv[0])),
        "q_ln_w": q_ln_w,
        "k_ln_w": k_ln_w,
        "w_o": po[0],
        "ffn_ln_w": fn_w,
        "w_12": _cat_rows((pg[0], pu[0])),
        "w_3": pd[0],
    }
    if an_b is not None:
        entry["attn_ln_b"] = an_b
    if fn_b is not None:
        entry["ffn_ln_b"] = fn_b
    return entry, tuple(toks), has_inf, is_lora, req_grad


def _extract_esm2_fair_block_dict(
    blk: Any,
    *,
    materialize: bool = True,
    preserve_params: bool = False,
) -> tuple[dict[str, Any], tuple[Any, ...], bool, bool, bool] | None:
    """Extract one ``fair-esm`` ``TransformerLayer`` (RoPE Pre-LN, PEFT LoRA aware)."""
    import torch
    import torch.nn as nn

    if not isinstance(blk, nn.Module):
        return None
    attn = getattr(blk, "self_attn", None)
    attn_ln = getattr(blk, "self_attn_layer_norm", None)
    ffn_ln = getattr(blk, "final_layer_norm", None)
    if not (
        isinstance(attn, nn.Module)
        and isinstance(attn_ln, nn.Module)
        and isinstance(getattr(attn_ln, "weight", None), torch.Tensor)
        and isinstance(ffn_ln, nn.Module)
        and isinstance(getattr(ffn_ln, "weight", None), torch.Tensor)
    ):
        return None
    if getattr(attn, "rot_emb", None) is None:
        return None

    toks: list[Any] = []
    has_inf = False
    is_lora = False
    req_grad = False

    def _lin(obj: Any) -> tuple[Any, Any | None] | None:
        nonlocal has_inf, is_lora, req_grad
        res = _extract_effective_linear(obj, materialize=materialize, preserve_params=preserve_params)
        if res is None:
            return None
        w, b, tok, inf, lora, rg = res
        toks.append(tok)
        has_inf = has_inf or inf
        is_lora = is_lora or lora
        req_grad = req_grad or rg
        return w, b

    def _raw(t: Any) -> Any | None:
        nonlocal has_inf, req_grad
        if not isinstance(t, torch.Tensor):
            return None
        tok, inf = _safe_tensor_token(t)
        toks.append(tok)
        has_inf = has_inf or inf
        req_grad = req_grad or bool(t.requires_grad)
        return _extract_param_ref(t, materialize=materialize, preserve_params=preserve_params)

    an_w = _raw(attn_ln.weight)
    an_b = _raw(attn_ln.bias) if isinstance(getattr(attn_ln, "bias", None), torch.Tensor) else None
    fn_w = _raw(ffn_ln.weight)
    fn_b = _raw(ffn_ln.bias) if isinstance(getattr(ffn_ln, "bias", None), torch.Tensor) else None
    pq = _lin(getattr(attn, "q_proj", None))
    pk = _lin(getattr(attn, "k_proj", None))
    pv = _lin(getattr(attn, "v_proj", None))
    po = _lin(getattr(attn, "out_proj", None))
    pup = _lin(getattr(blk, "fc1", None))
    pdn = _lin(getattr(blk, "fc2", None))
    if None in (an_w, fn_w, pq, pk, pv, po, pup, pdn):
        return None
    assert pq is not None and pk is not None and pv is not None and po is not None and pup is not None and pdn is not None
    d = int(po[0].shape[0])
    if (
        int(pq[0].shape[0]) != d
        or int(pk[0].shape[0]) != d
        or int(pv[0].shape[0]) != d
        or int(pq[0].shape[1]) != d
        or int(po[0].shape[1]) != d
        or int(pup[0].shape[1]) != d
        or int(pdn[0].shape[0]) != d
        or int(pup[0].shape[0]) != int(pdn[0].shape[1])
    ):
        return None
    entry = _build_esm2_layer_entry(
        an_w=an_w, an_b=an_b,
        q_w=pq[0], q_b=pq[1], k_w=pk[0], k_b=pk[1], v_w=pv[0], v_b=pv[1],
        o_w=po[0], o_b=po[1],
        fn_w=fn_w, fn_b=fn_b,
        up_w=pup[0], up_b=pup[1], dn_w=pdn[0], dn_b=pdn[1],
        materialize=materialize,
    )
    return entry, tuple(toks), has_inf, is_lora, req_grad


def _is_empty_head_mask(head_mask: Any) -> bool:
    """Return True when *head_mask* is ``None`` or a list/tuple containing only ``None``."""
    if head_mask is None:
        return True
    if isinstance(head_mask, (list, tuple)):
        return not any(h is not None for h in head_mask)
    return False


_ESMC_CONTRACT = CallContract(
    name="esmc.stack",
    accepted_params={
        "x": ("x", "hidden_states"),
        "sequence_id": ("sequence_id",),
        "attention_mask": ("attention_mask",),
        "layers_to_collect": ("layers_to_collect",),
        "output_hidden_states": ("output_hidden_states",),
        "seqlen_offset": ("seqlen_offset",),
    },
    noop_params={
        "affine": None,
        "affine_mask": None,
        "frames": None,
        "frames_mask": None,
        "chain_id": None,
        "output_attentions": one_of(None, False),
        "sequence_id_padding_mask": None,
    },
    allow_unknown_kwargs=False,
)

_ESM3_PARTIAL_CONTRACT = CallContract(
    name="esmc.esm3_partial",
    accepted_params={
        "x": ("x", "hidden_states"),
        "sequence_id": ("sequence_id",),
        "affine": ("affine",),
        "affine_mask": ("affine_mask",),
        "frames": ("frames",),
        "frames_mask": ("frames_mask",),
        "chain_id": ("chain_id",),
        "attention_mask": ("attention_mask",),
        "layers_to_collect": ("layers_to_collect",),
        "output_hidden_states": ("output_hidden_states",),
    },
    noop_params={
        "output_attentions": one_of(None, False),
        "sequence_id_padding_mask": None,
    },
    allow_unknown_kwargs=False,
)

_ESM2_HF_CONTRACT = CallContract(
    name="esmc.esm2_hf",
    accepted_params={
        "hidden_states": ("hidden_states",),
        "attention_mask": ("attention_mask",),
        "position_embeddings": ("position_embeddings",),
        "output_hidden_states": ("output_hidden_states",),
        "return_dict": ("return_dict",),
    },
    noop_params={
        "head_mask": _is_empty_head_mask,
        "encoder_hidden_states": None,
        "encoder_attention_mask": None,
        "past_key_values": None,
        "use_cache": one_of(None, False, True),
        "output_attentions": one_of(None, False),
        "is_causal": one_of(None, False),
        "cache_position": None,
        "num_items_in_batch": None,
        "output_router_logits": one_of(None, False),
        "tie_last_hidden_states": one_of(None, True),
    },
    allow_unknown_kwargs=False,
)

_ESM2_HF_MODEL_CONTRACT = CallContract(
    name="esmc.esm2_hf_model",
    accepted_params={
        "input_ids": ("input_ids",),
        "attention_mask": ("attention_mask",),
        "position_ids": ("position_ids",),
        "inputs_embeds": ("inputs_embeds",),
        "output_hidden_states": ("output_hidden_states",),
        "return_dict": ("return_dict",),
    },
    noop_params={
        "token_type_ids": None,
        "head_mask": _is_empty_head_mask,
        "encoder_hidden_states": None,
        "encoder_attention_mask": None,
        "past_key_values": None,
        "use_cache": one_of(None, False, True),
        "output_attentions": one_of(None, False),
        "cache_position": None,
        "num_items_in_batch": None,
        "tie_last_hidden_states": one_of(None, True),
        "is_causal": one_of(None, False),
    },
    allow_unknown_kwargs=False,
)

_HF_ESMC_MODEL_CONTRACT = CallContract(
    name="esmc.hf_esmc_model",
    accepted_params={
        "input_ids": ("input_ids",),
        "attention_mask": ("attention_mask",),
        "position_ids": ("position_ids",),
        "sequence_id": ("sequence_id",),
        "output_hidden_states": ("output_hidden_states",),
        "return_dict": ("return_dict",),
        "seqlen_offset": ("seqlen_offset",),
    },
    noop_params={
        "output_attentions": one_of(None, False),
        "tie_last_hidden_states": one_of(None, True),
        "use_cache": one_of(None, False, True),
        "is_causal": one_of(None, False),
    },
    allow_unknown_kwargs=False,
)

_ESM2_FAIR_CONTRACT = CallContract(
    name="esmc.esm2_fair",
    accepted_params={
        "tokens": ("tokens",),
        "repr_layers": ("repr_layers",),
    },
    noop_params={
        "need_head_weights": False,
        "return_contacts": False,
    },
    allow_unknown_kwargs=False,
)


def _infer_esmc_return_style(
    mod: Any,
    has_final_norm: bool,
    is_hf: bool,
    *,
    prefix_blocks: int = 0,
) -> str:
    """Resolve exact ESMC ``TransformerStack`` return contract.

    Both ``esm.layers.transformer_stack.TransformerStack`` and
    ``transformers.models.esmc.modeling_esmc.TransformerStack`` return a 4-tuple
    ``(post_norm, pre_norm, hidden_states, attentions)``. Explicit
    ``_afm_return_style`` overrides are honored for synthetic test fixtures.
    """
    _ = is_hf
    explicit = getattr(mod, "_afm_return_style", None)
    if explicit in ("quad", "triple", "pair", "tensor"):
        return str(explicit)
    mod_name = type(mod).__module__ or ""
    cls_name = type(mod).__name__ or ""
    if (
        cls_name in ("EsmcTransformerStack", "TransformerStack")
        or mod_name.startswith("esm.models.esmc")
        or mod_name.startswith("esm.layers.transformer_stack")
        or mod_name.startswith("transformers.models.esmc")
        or mod_name.startswith("esm.")
        or prefix_blocks > 0
    ):
        return "quad"
    return "quad" if has_final_norm else "tensor"


def _detect_esmc_or_esm3(mod: Any) -> EsmcStandaloneSpec | None:
    import torch
    import torch.nn as nn

    blocks = getattr(mod, "blocks", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        blocks = getattr(mod, "layers", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        return None

    prefix_blocks = 0
    while prefix_blocks < len(blocks) and getattr(blocks[prefix_blocks], "geom_attn", None) is not None:
        prefix_blocks += 1
    if prefix_blocks >= len(blocks):
        return None
    tail = list(blocks[prefix_blocks:])
    res0 = _extract_esmc_block_dict(tail[0], materialize=False)
    if res0 is None:
        return None
    e0, _t0, _i0, lora0, _r0 = res0
    d_model = int(e0["w_o"].shape[0])
    ff_hidden = int(e0["w_3"].shape[1])
    attn_ln_b = "attn_ln_b" in e0
    ffn_ln_b = "ffn_ln_b" in e0
    any_lora = lora0
    for blk in tail[1:]:
        ri = _extract_esmc_block_dict(blk, materialize=False)
        if ri is None:
            return None
        ei, _ti, _ii, lorai, _ri = ri
        if (
            int(ei["w_o"].shape[0]) != d_model
            or int(ei["w_3"].shape[1]) != ff_hidden
            or ("attn_ln_b" in ei) != attn_ln_b
            or ("ffn_ln_b" in ei) != ffn_ln_b
        ):
            return None
        any_lora = any_lora or lorai

    n_total = len(blocks)
    n_native = len(tail)
    blk_ref = tail[0]
    rs: float | None = None
    for owner in (blk_ref, mod):
        for attr_name in ("residue_scaling_factor", "scaling_factor"):
            rs_attr = getattr(owner, attr_name, None)
            if (
                not isinstance(rs_attr, bool)
                and isinstance(rs_attr, (int, float))
                and math.isfinite(float(rs_attr))
                and float(rs_attr) > 0.0
            ):
                rs = float(rs_attr)
                break
        if rs is not None:
            break
    if rs is None:
        if (
            getattr(blk_ref, "use_scaling_factor", None) is False
            or getattr(mod, "use_scaling_factor", None) is False
        ):
            rs = 1.0
        else:
            rs = math.sqrt(float(n_total) / 36.0)

    eps = 1e-5
    attn_ref = getattr(blk_ref, "attn", blk_ref)
    q_ln_ref = getattr(attn_ref, "q_ln", None) or getattr(attn_ref, "norm_q", None)
    if isinstance(q_ln_ref, nn.Module) and isinstance(getattr(q_ln_ref, "eps", None), (int, float)):
        eps = float(q_ln_ref.eps)
    rope_base = 10000.0
    rot = getattr(attn_ref, "rotary", None)
    if rot is not None and isinstance(getattr(rot, "base", None), (int, float)):
        rope_base = float(rot.base)

    is_hf = isinstance(getattr(getattr(blk_ref, "ffn", None), "fc1_weight", None), torch.Tensor)
    is_hf_esmc = is_hf or str(getattr(type(mod), "__module__", "") or "").startswith("transformers.models.esmc")
    has_final_norm = isinstance(getattr(mod, "norm", None), nn.Module)
    ret_style = _infer_esmc_return_style(mod, has_final_norm, is_hf, prefix_blocks=prefix_blocks)
    kind = "esm3_partial" if prefix_blocks > 0 else "esmc"
    return EsmcStandaloneSpec(
        kind=kind,
        n_total_layers=n_total,
        prefix_blocks=prefix_blocks,
        n_native_layers=n_native,
        d_model=d_model,
        n_heads=d_model // 64,
        head_dim=64,
        ff_hidden=ff_hidden,
        residue_scaling_factor=rs,
        rope_base=rope_base,
        ln_eps=eps,
        attn_ln_has_bias=attn_ln_b,
        ffn_ln_has_bias=ffn_ln_b,
        has_final_norm=has_final_norm,
        return_style=ret_style,
        op_flags=0,
        has_lora=any_lora,
        is_hf_esmc=is_hf_esmc,
    )


def _detect_esm2_hf(mod: Any) -> EsmcStandaloneSpec | None:
    import torch.nn as nn
    from ariax_formers.torch.ops import ESM2_OP_FLAGS

    layers = getattr(mod, "layer", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        return None
    res0 = _extract_esm2_hf_block_dict(layers[0], materialize=False)
    if res0 is None:
        return None
    e0, _t0, _i0, lora0, _r0 = res0
    d_model = int(e0["w_o"].shape[0])
    ff_hidden = int(e0["w_3"].shape[1])
    any_lora = lora0
    for blk in layers[1:]:
        ri = _extract_esm2_hf_block_dict(blk, materialize=False)
        if ri is None:
            return None
        ei, _ti, _ii, lorai, _ri = ri
        if int(ei["w_o"].shape[0]) != d_model or int(ei["w_3"].shape[1]) != ff_hidden:
            return None
        any_lora = any_lora or lorai
    sa0 = layers[0].attention.self
    n_heads = int(getattr(sa0, "num_attention_heads", getattr(sa0, "num_heads", 0)))
    if n_heads <= 0 or (d_model % n_heads) != 0:
        return None
    head_dim = d_model // n_heads
    eps = 1e-5
    ln0 = getattr(sa0, "LayerNorm", None) or getattr(layers[0].attention, "LayerNorm", None)
    if isinstance(ln0, nn.Module) and isinstance(getattr(ln0, "eps", None), (int, float)):
        eps = float(ln0.eps)
    has_final_norm = isinstance(getattr(mod, "emb_layer_norm_after", None), nn.Module)
    return EsmcStandaloneSpec(
        kind="esm2_hf",
        n_total_layers=len(layers),
        prefix_blocks=0,
        n_native_layers=len(layers),
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        ff_hidden=ff_hidden,
        residue_scaling_factor=1.0,
        rope_base=10000.0,
        ln_eps=eps,
        attn_ln_has_bias=True,
        ffn_ln_has_bias=True,
        has_final_norm=has_final_norm,
        return_style="hf_base",
        op_flags=int(ESM2_OP_FLAGS),
        has_lora=any_lora,
    )


def _detect_esm2_fair(mod: Any) -> EsmcStandaloneSpec | None:
    import torch.nn as nn
    from ariax_formers.torch.ops import ESM2_OP_FLAGS

    layers = getattr(mod, "layers", None)
    if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
        return None
    if getattr(mod, "embed_tokens", None) is None or not hasattr(mod, "padding_idx"):
        return None
    res0 = _extract_esm2_fair_block_dict(layers[0], materialize=False)
    if res0 is None:
        return None
    e0, _t0, _i0, lora0, _r0 = res0
    d_model = int(e0["w_o"].shape[0])
    ff_hidden = int(e0["w_3"].shape[1])
    any_lora = lora0
    for blk in layers[1:]:
        ri = _extract_esm2_fair_block_dict(blk, materialize=False)
        if ri is None:
            return None
        ei, _ti, _ii, lorai, _ri = ri
        if int(ei["w_o"].shape[0]) != d_model or int(ei["w_3"].shape[1]) != ff_hidden:
            return None
        any_lora = any_lora or lorai
    sa0 = layers[0].self_attn
    n_heads = int(getattr(sa0, "num_heads", getattr(mod, "attention_heads", 0)))
    if n_heads <= 0 or (d_model % n_heads) != 0:
        return None
    head_dim = d_model // n_heads
    eps = 1e-5
    ln0 = getattr(layers[0], "self_attn_layer_norm", None)
    if isinstance(ln0, nn.Module) and isinstance(getattr(ln0, "eps", None), (int, float)):
        eps = float(ln0.eps)
    has_final_norm = isinstance(getattr(mod, "emb_layer_norm_after", None), nn.Module)
    return EsmcStandaloneSpec(
        kind="esm2_fair",
        n_total_layers=len(layers),
        prefix_blocks=0,
        n_native_layers=len(layers),
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        ff_hidden=ff_hidden,
        residue_scaling_factor=1.0,
        rope_base=10000.0,
        ln_eps=eps,
        attn_ln_has_bias=True,
        ffn_ln_has_bias=True,
        has_final_norm=has_final_norm,
        return_style="fair_dict",
        op_flags=int(ESM2_OP_FLAGS),
        has_lora=any_lora,
    )


def _detect_hf_esmc_model(mod: Any) -> EsmcStandaloneSpec | None:
    """Detect HuggingFace ``transformers.models.esmc.modeling_esmc.EsmcModel``."""
    import torch.nn as nn

    if getattr(mod, "padding_idx", None) is not None:
        return None
    layers = getattr(mod, "layers", None)
    embed_tokens = getattr(mod, "embed_tokens", None)
    norm_mod = getattr(mod, "norm", None)
    if (
        not isinstance(layers, nn.ModuleList)
        or len(layers) == 0
        or not isinstance(embed_tokens, nn.Embedding)
        or not isinstance(norm_mod, nn.Module)
    ):
        return None
    cfg = getattr(mod, "config", None)
    if cfg is not None:
        hidden_act = str(getattr(cfg, "hidden_act", "silu"))
        if hidden_act != "silu":
            return None
        rope_params = getattr(cfg, "rope_parameters", None)
        if isinstance(rope_params, Mapping) and str(rope_params.get("rope_type", "default")) != "default":
            return None
    res0 = _extract_hf_esmc_block_dict(layers[0], materialize=False)
    if res0 is None:
        return None
    e0, _t0, _i0, lora0, _r0 = res0
    d_model = int(e0["w_o"].shape[0])
    ff_hidden = int(e0["w_3"].shape[1])
    attn_ln_b = "attn_ln_b" in e0
    ffn_ln_b = "ffn_ln_b" in e0
    any_lora = lora0
    for blk in layers[1:]:
        ri = _extract_hf_esmc_block_dict(blk, materialize=False)
        if ri is None:
            return None
        ei, _ti, _ii, lorai, _ri = ri
        if (
            int(ei["w_o"].shape[0]) != d_model
            or int(ei["w_3"].shape[1]) != ff_hidden
            or ("attn_ln_b" in ei) != attn_ln_b
            or ("ffn_ln_b" in ei) != ffn_ln_b
        ):
            return None
        any_lora = any_lora or lorai
    blk0 = layers[0]
    attn0 = blk0.self_attn
    head_dim_raw = getattr(attn0, "head_dim", None)
    head_dim = int(head_dim_raw) if isinstance(head_dim_raw, int) and head_dim_raw > 0 else 64
    if head_dim <= 0 or (d_model % head_dim) != 0:
        return None
    n_heads = d_model // head_dim
    n_layers = len(layers)
    rs: float | None = None
    for owner in (blk0, mod):
        for attr_name in ("scaling_factor", "residue_scaling_factor"):
            rs_attr = getattr(owner, attr_name, None)
            if (
                not isinstance(rs_attr, bool)
                and isinstance(rs_attr, (int, float))
                and math.isfinite(float(rs_attr))
                and float(rs_attr) > 0.0
            ):
                rs = float(rs_attr)
                break
        if rs is not None:
            break
    if rs is None:
        rs = math.sqrt(float(n_layers) / 36.0)
    eps = 1e-5
    ln0 = getattr(blk0, "input_layernorm", None)
    if isinstance(ln0, nn.Module) and isinstance(getattr(ln0, "eps", None), (int, float)):
        eps = float(ln0.eps)
    rope_base = 10000.0
    if cfg is not None:
        rope_params = getattr(cfg, "rope_parameters", None)
        if isinstance(rope_params, Mapping) and isinstance(rope_params.get("rope_theta"), (int, float)):
            rope_base = float(rope_params["rope_theta"])
        elif isinstance(getattr(cfg, "rope_theta", None), (int, float)):
            rope_base = float(cfg.rope_theta)
    rot = getattr(mod, "rotary_emb", None)
    if rot is not None and isinstance(getattr(rot, "base", None), (int, float)):
        rope_base = float(rot.base)
    return EsmcStandaloneSpec(
        kind="hf_esmc_model",
        n_total_layers=n_layers,
        prefix_blocks=0,
        n_native_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        ff_hidden=ff_hidden,
        residue_scaling_factor=rs,
        rope_base=rope_base,
        ln_eps=eps,
        attn_ln_has_bias=attn_ln_b,
        ffn_ln_has_bias=ffn_ln_b,
        has_final_norm=True,
        return_style="hf_esmc_base",
        op_flags=0,
        has_lora=any_lora,
        is_hf_esmc=True,
    )


def _detect_esm2_hf_model(mod: Any) -> EsmcStandaloneSpec | None:
    """Detect HuggingFace ``transformers.models.esm.modeling_esm.EsmModel`` (incl. SaProt)."""
    import torch.nn as nn

    if getattr(mod, "padding_idx", None) is not None:
        return None
    encoder = getattr(mod, "encoder", None)
    embeddings = getattr(mod, "embeddings", None)
    if not isinstance(encoder, nn.Module) or not isinstance(embeddings, nn.Module):
        return None
    cfg = getattr(mod, "config", None)
    if cfg is not None:
        if bool(getattr(cfg, "is_decoder", False)) or bool(getattr(cfg, "add_cross_attention", False)):
            return None
        if str(getattr(cfg, "position_embedding_type", "rotary")) != "rotary":
            return None
    if str(getattr(embeddings, "position_embedding_type", "rotary")) != "rotary":
        return None
    enc_spec = _detect_esm2_hf(encoder)
    if enc_spec is None:
        return None
    return EsmcStandaloneSpec(
        kind="esm2_hf_model",
        n_total_layers=enc_spec.n_total_layers,
        prefix_blocks=0,
        n_native_layers=enc_spec.n_native_layers,
        d_model=enc_spec.d_model,
        n_heads=enc_spec.n_heads,
        head_dim=enc_spec.head_dim,
        ff_hidden=enc_spec.ff_hidden,
        residue_scaling_factor=enc_spec.residue_scaling_factor,
        rope_base=enc_spec.rope_base,
        ln_eps=enc_spec.ln_eps,
        attn_ln_has_bias=enc_spec.attn_ln_has_bias,
        ffn_ln_has_bias=enc_spec.ffn_ln_has_bias,
        has_final_norm=enc_spec.has_final_norm,
        return_style="hf_esm2_model",
        op_flags=enc_spec.op_flags,
        has_lora=enc_spec.has_lora,
    )


def detect_esmc_module(mod: Any) -> EsmcStandaloneSpec | None:
    """Detect ESMC, ESM3 partial-stack, HF EsmcModel, HF EsmModel, HF ESM2/SaProt, or fair-esm ESM2."""
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return None
    spec = _detect_esm2_fair(mod)
    if spec is not None:
        return spec
    spec = _detect_esm2_hf(mod)
    if spec is not None:
        return spec
    spec = _detect_esm2_hf_model(mod)
    if spec is not None:
        return spec
    spec = _detect_hf_esmc_model(mod)
    if spec is not None:
        return spec
    return _detect_esmc_or_esm3(mod)


def _extract_native_layers(
    mod: Any,
    spec: EsmcStandaloneSpec,
    *,
    materialize: bool = True,
    preserve_params: bool = False,
) -> tuple[list[dict[str, Any]], tuple[Any, ...], bool, bool] | None:
    if spec.kind in ("esmc", "esm3_partial"):
        blocks = getattr(mod, "blocks", None) or getattr(mod, "layers", None)
        tail = list(blocks[spec.prefix_blocks:])
        fn = _extract_esmc_block_dict
    elif spec.kind == "hf_esmc_model":
        tail = list(mod.layers)
        fn = _extract_hf_esmc_block_dict
    elif spec.kind == "esm2_hf_model":
        tail = list(mod.encoder.layer)
        fn = _extract_esm2_hf_block_dict
    elif spec.kind == "esm2_hf":
        tail = list(mod.layer)
        fn = _extract_esm2_hf_block_dict
    else:
        tail = list(mod.layers)
        fn = _extract_esm2_fair_block_dict

    layers_out: list[dict[str, Any]] = []
    ver_toks: list[Any] = []
    has_inf = False
    any_req_grad = False
    for blk in tail:
        res = fn(blk, materialize=materialize, preserve_params=preserve_params)
        if res is None:
            return None
        entry, tok, inf, _lora, rg = res
        layers_out.append(entry)
        ver_toks.append(tok)
        has_inf = has_inf or inf
        any_req_grad = any_req_grad or rg
    return layers_out, tuple(ver_toks), has_inf, any_req_grad


def _is_native_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    if "out of memory" in msg:
        return True
    try:
        import torch

        oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if isinstance(oom_cls, type) and isinstance(exc, oom_cls):
            return True
    except Exception:
        pass
    return False


def _is_native_build_or_load_error(exc: BaseException) -> bool:
    if _is_native_oom_error(exc):
        return False
    if isinstance(exc, (OSError, ImportError, subprocess.SubprocessError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return any(
            tok in msg
            for tok in (
                "python.h",
                "compile failed",
                "link failed",
                "host compiler",
                "no such file or directory",
                "cannot open shared object",
                "undefined symbol",
                "dlopen",
                "nvcc",
                "ninja",
                "g++",
                "clang++",
                "build failed",
            )
        )
    return False


def _native_build_cache_key(device: Any) -> tuple[str, str]:
    return (str(device), os.environ.get("AFM_TORCH_EXT_SO", "").strip())


def _memoize_native_build_failure(device: Any, exc: BaseException | None) -> None:
    key = _native_build_cache_key(device)
    with _STATE_LOCK:
        first_time = key not in _NATIVE_BUILD_UNAVAILABLE_KEYS
        _NATIVE_BUILD_UNAVAILABLE_KEYS.add(key)
    if first_time:
        _LOG.warning(
            "ariax-formers native CUDA extension unavailable on %s; failing open to stock PyTorch (%s)",
            device,
            exc if exc is not None else "no prebuilt or buildable extension",
        )


def _align256(n: int) -> int:
    return (int(n) + 255) & ~255


def _alloc_slab_field(cur: int, nbytes: int) -> tuple[int, int]:
    if nbytes <= 0:
        return -1, cur
    off = _align256(cur)
    return off, off + int(nbytes)


def _zero_copy_slab_views_enabled() -> bool:
    """Return ``True`` unless ``AFM_ZERO_COPY_SLAB_VIEWS`` is explicitly disabled."""
    raw = os.environ.get("AFM_ZERO_COPY_SLAB_VIEWS", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


@dataclass
class _EsmFold2SlabParamEntry:
    param_ref: weakref.ReferenceType[Any]
    orig_dtype: Any
    orig_device: Any
    orig_shape: tuple[int, ...]
    orig_stride: tuple[int, ...]
    orig_requires_grad: bool
    view_ptr: int
    view_ver: int
    mutated: bool = False
    rematerialized: bool = False


@dataclass
class _EsmFold2SlabBacking:
    slab: Any
    storage_ptr: int
    entries: list[_EsmFold2SlabParamEntry]


@dataclass
class _EsmcStagedResidencyState:
    slab_bytes: int
    device: Any
    host_slab: Any
    device_slab: Any | None
    param_records: list[tuple[str, weakref.ReferenceType[Any], Any, tuple[int, ...], tuple[int, ...], bool, int | None, Any | None]]
    parked: bool = False
    w8_enabled: bool = False
    w8_format: str = "bf16"
    reloads: int = 0
    parks: int = 0
    peak_embed_bytes: int = 0
    ver_tok: tuple[Any, ...] | None = None


def _afm_precision_mode() -> str:
    return os.environ.get("AFM_PRECISION", "exact").strip().lower() or "exact"


def _afm_w8_scope() -> str:
    return os.environ.get("AFM_W8", "").strip().lower()


def _esmc_w8_format_name() -> str:
    raw = os.environ.get("AFM_W8_FORMAT", "e4m3_g32").strip().lower() or "e4m3_g32"
    if any(tok in raw for tok in _FORBIDDEN_SUB8_W8_TOKENS):
        raise ValueError(f"Sub-8-bit quantization format rejected: {raw!r}")
    if raw not in ("int8_g128", "e4m3_g32", "e4m3_g32_bf16", "e4m3_g32_ue8m0"):
        return "e4m3_g32"
    return raw


def _esmc_w8_enabled(*, any_req_grad: bool = False, grad_active: bool = False) -> bool:
    """Precision firewall: W8A16 requires AFM_PRECISION=fast AND explicit AFM_W8 opt-in."""
    if any_req_grad or grad_active:
        return False
    if _afm_precision_mode() != "fast":
        return False
    return _afm_w8_scope() in ("esmc", "all")


def _native_w8_bridge_ready(device: Any, fmt_name: str) -> bool:
    """Return True iff the active native bridge exports W8 v1 ops and cap bit."""
    dev_type = getattr(device, "type", None)
    if dev_type == "mps":
        try:
            from ariax_formers.metal import _mps_dispatch

            return bool(_mps_dispatch.w8_bridge_ready(device, fmt_name))
        except Exception:
            return False
    if dev_type != "cuda":
        return False
    from ariax_formers.torch.build import get_loaded_torch_ext

    ext = get_loaded_torch_ext()
    if ext is None:
        return False
    if not (
        callable(getattr(ext, "afm_torch_w8_pack_v1", None))
        and callable(getattr(ext, "afm_torch_w8_fwd_v1", None))
    ):
        return False
    cap_fn = getattr(ext, "afm_torch_esmc_capabilities", None) or getattr(
        ext, "afm_esmc_capabilities_v2", None
    )
    if not callable(cap_fn):
        return False
    need_bit = (1 << 11) if fmt_name == "int8_g128" else (1 << 12)
    try:
        return bool(int(cap_fn()) & need_bit)
    except Exception:
        return False


def _resolve_esmc_residency_mode(
    spec: EsmcStandaloneSpec,
    device: Any,
    *,
    any_req_grad: bool = False,
    grad_active: bool = False,
    free_vram_bytes: int | None = None,
) -> str:
    """Resolve ``AFM_ESMC_RESIDENCY`` (``resident`` vs ``staged``) safely."""
    if any_req_grad or grad_active:
        return "resident"
    raw = os.environ.get("AFM_ESMC_RESIDENCY", "").strip().lower()
    if raw == "resident":
        return "resident"
    if raw == "staged":
        return "staged"
    if raw not in ("", "auto"):
        return "resident"
    if int(spec.d_model) < 2048 and int(spec.n_native_layers) < 60:
        return "resident"
    free_b = free_vram_bytes
    if free_b is None and getattr(device, "type", None) == "cuda":
        try:
            import torch

            if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
                free_b, _total_b = torch.cuda.mem_get_info(device)
        except Exception:
            free_b = None
    if free_b is not None and int(free_b) < _RESIDENCY_AUTO_VRAM_THRESHOLD_BYTES:
        return "staged"
    return "resident"


def _copy_tensor_to_host_slab(slab: Any) -> Any:
    import torch

    cpu_copy = _alloc_aligned_host_u8(int(slab.numel()))
    cpu_copy.copy_(slab.detach().to(device="cpu", dtype=torch.uint8).contiguous())
    if getattr(slab, "is_cuda", False) and torch.cuda.is_available():
        try:
            pinned = cpu_copy.pin_memory()
            return pinned
        except Exception:
            pass
    return cpu_copy


def _register_esmc_staged_state_dict_hook(mod: Any) -> None:
    """Restore parked / W8-staged params seamlessly during ``state_dict()``."""
    import torch

    if mod in _STAGED_STATE_DICT_HOOKS:
        return
    reg_post = getattr(mod, "register_state_dict_post_hook", None)
    reg_legacy = getattr(mod, "_register_state_dict_hook", None)
    reg_fn = reg_post if callable(reg_post) else (reg_legacy if callable(reg_legacy) else None)
    if reg_fn is None:
        return

    def _restore_staged_sd_hook(
        module: Any,
        state_dict: dict[str, Any],
        prefix: str,
        _local_metadata: Any,
    ) -> None:
        state = _STAGED_RESIDENCY.get(module)
        if state is None:
            return None
        seen_sd_by_id: dict[int, Any] = {}
        for name, pref, orig_dt, orig_shape, _orig_st, _orig_req, bf16_off, host_orig in state.param_records:
            full_key = f"{prefix}{name}"
            if full_key not in state_dict and name in state_dict:
                full_key = name
            if full_key not in state_dict:
                continue
            if state.parked or state.w8_enabled or int(state_dict[full_key].numel()) == 0:
                p_obj = pref()
                pid = id(p_obj) if p_obj is not None else (id(host_orig) if host_orig is not None else None)
                if pid is not None and pid in seen_sd_by_id:
                    state_dict[full_key] = seen_sd_by_id[pid]
                elif host_orig is not None:
                    restored_t = host_orig.detach().clone().to(dtype=orig_dt)
                    state_dict[full_key] = restored_t
                    if pid is not None:
                        seen_sd_by_id[pid] = restored_t
                elif bf16_off is not None and not state.w8_enabled:
                    restored_t = _slab_view(state.host_slab, bf16_off, orig_shape, orig_dt).clone()
                    state_dict[full_key] = restored_t
                    if pid is not None:
                        seen_sd_by_id[pid] = restored_t
        return None

    try:
        handle = reg_fn(_restore_staged_sd_hook)
        if handle is not None:
            _STAGED_STATE_DICT_HOOKS[mod] = handle
    except Exception:
        pass


def _register_esmc_staged_pre_load_hook(mod: Any) -> None:
    register_pre = getattr(mod, "register_load_state_dict_pre_hook", None)
    if not callable(register_pre) or mod in _STAGED_PRE_LOAD_HOOKS:
        return
    mod_ref = weakref.ref(mod)

    def _restore_on_load(*_args: Any, **_kwargs: Any) -> None:
        m = mod_ref()
        if m is not None:
            _restore_esmc_staged_params(m)

    try:
        handle = register_pre(_restore_on_load)
        if handle is not None:
            _STAGED_PRE_LOAD_HOOKS[mod] = handle
    except Exception:
        pass


def _stage_esmc_module_for_residency(
    mod: Any,
    spec: EsmcStandaloneSpec,
    device: Any,
    *,
    slab: Any,
    offs: Mapping[str, int] | None = None,
    w8_enabled: bool = False,
    w8_format: str = "bf16",
    host_orig_params: Mapping[str, Any] | None = None,
) -> _EsmcStagedResidencyState:
    """Register single-owner staged residency backing for a frozen ESMC tower."""
    import torch

    if w8_enabled and any(bool(p.requires_grad) for p in mod.parameters()):
        raise RuntimeError("w8_staged_refused_requires_grad")
    host_slab = _copy_tensor_to_host_slab(slab)

    # Map id(param) -> slab offset when zero-copy layout is available (avoids double host RAM).
    # Fall back to host-stage plan with allow_bf16_norms=True so BF16 norms don't force
    # duplicating the giant BF16 linear projections on host.
    id_to_off: dict[int, int] = {}
    if not w8_enabled and offs is not None and _is_zero_copy_esmc_spec(spec):
        plan = _collect_hf_esmc_view_plan(mod, spec, offs, expected_device=device)
        if plan is not None:
            for p_obj, abs_off, _sh, _dt in plan[0]:
                id_to_off[id(p_obj)] = int(abs_off)
        else:
            stage_plan = _collect_hf_esmc_host_stage_plan(
                mod,
                spec,
                offs,
                expected_device=device,
                allow_bf16_norms=True,
                allow_req_grad=False,
            )
            if stage_plan is not None:
                for p_obj, abs_off, _sh, _dt in stage_plan[1]:
                    id_to_off[id(p_obj)] = int(abs_off)

    param_records: list[tuple[str, weakref.ReferenceType[Any], Any, tuple[int, ...], tuple[int, ...], bool, int | None, Any | None]] = []
    host_orig_by_id: dict[int, Any] = {}
    for name, p in mod.named_parameters(remove_duplicate=False):
        pid = id(p)
        bf16_off = id_to_off.get(pid)
        if pid in host_orig_by_id:
            host_orig: Any | None = host_orig_by_id[pid]
        else:
            host_orig = None
            if host_orig_params is not None and name in host_orig_params:
                host_orig = host_orig_params[name].detach().to(device="cpu").contiguous()
            elif bf16_off is None:
                host_orig = p.detach().to(device="cpu").contiguous().clone()
            if host_orig is not None:
                host_orig_by_id[pid] = host_orig
        param_records.append((
            name,
            weakref.ref(p),
            p.dtype,
            tuple(int(s) for s in p.shape),
            tuple(int(s) for s in p.stride()),
            bool(p.requires_grad),
            bf16_off,
            host_orig,
        ))

    post_ver_tok: tuple[Any, ...] | None = None
    if not w8_enabled:
        post_meta = _extract_native_layers(mod, spec, materialize=False)
        if post_meta is not None and not post_meta[2]:
            post_ver_tok = post_meta[1]

    state = _EsmcStagedResidencyState(
        slab_bytes=int(slab.numel()),
        device=device,
        host_slab=host_slab,
        device_slab=slab,
        param_records=param_records,
        parked=False,
        w8_enabled=bool(w8_enabled),
        w8_format=str(w8_format if w8_enabled else "bf16"),
        ver_tok=post_ver_tok,
    )
    with _STATE_LOCK:
        _STAGED_RESIDENCY[mod] = state
    _register_esmc_staged_state_dict_hook(mod)
    _register_esmc_staged_pre_load_hook(mod)
    return state


def _park_esmc_staged_slab(mod: Any) -> int:
    """Evict active ESMC tower slab from GPU RAM while keeping pinned host copy intact."""
    import torch

    global _RESIDENCY_TOTAL_PARKS, _RESIDENCY_PEAK_EMBED_BYTES

    with _STATE_LOCK:
        state = _STAGED_RESIDENCY.get(mod)
    if state is None or state.parked:
        return 0

    is_cuda = getattr(state.device, "type", None) == "cuda" and torch.cuda.is_available()
    if is_cuda:
        try:
            torch.cuda.current_stream(state.device).synchronize()
        except Exception:
            pass
        try:
            cur_peak = int(torch.cuda.max_memory_allocated(state.device))
            state.peak_embed_bytes = max(state.peak_embed_bytes, cur_peak)
        except Exception:
            pass
    else:
        state.peak_embed_bytes = max(state.peak_embed_bytes, int(state.slab_bytes))

    for attr_name in ("_afm_esmc_slab_backing", "_afm_esmfold2_slab_backing"):
        try:
            delattr(mod, attr_name)
        except Exception:
            pass
    with _STATE_LOCK:
        _SLAB_CACHE.pop(mod, None)

    with torch.inference_mode(False), torch.no_grad():
        for _name, pref, orig_dt, _orig_shape, _orig_st, _orig_req, bf16_off, host_orig in state.param_records:
            p = pref()
            if p is None:
                continue
            if bf16_off is not None or host_orig is not None:
                p.data = torch.empty((0,), dtype=orig_dt, device=state.device)

    freed = int(state.slab_bytes)
    state.device_slab = None
    state.parked = True
    state.parks += 1
    with _STATE_LOCK:
        _RESIDENCY_TOTAL_PARKS += 1
        _RESIDENCY_PEAK_EMBED_BYTES = max(_RESIDENCY_PEAK_EMBED_BYTES, state.peak_embed_bytes)
    if is_cuda:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return freed


def _reload_esmc_staged_slab(mod: Any) -> Any:
    """Reload a parked ESMC tower slab from pinned host RAM back onto its execution device."""
    import torch

    global _RESIDENCY_TOTAL_RELOADS

    with _STATE_LOCK:
        state = _STAGED_RESIDENCY.get(mod)
    if state is None:
        return None
    if not state.parked and state.device_slab is not None:
        return state.device_slab

    is_cuda = getattr(state.device, "type", None) == "cuda" and torch.cuda.is_available()
    with torch.inference_mode(False), torch.no_grad():
        if is_cuda:
            from ariax_formers.torch.ops import _alloc_aligned_cuda_u8

            dev_slab = _alloc_aligned_cuda_u8(int(state.slab_bytes), state.device)
            dev_slab.copy_(state.host_slab, non_blocking=bool(state.host_slab.is_pinned()))
        else:
            dev_slab = _alloc_aligned_host_u8(int(state.slab_bytes))
            dev_slab.copy_(state.host_slab)

        entries: list[_EsmFold2SlabParamEntry] = []
        restored_by_id: dict[int, Any] = {}
        for _name, pref, orig_dt, orig_shape, _orig_st, orig_req, bf16_off, host_orig in state.param_records:
            p = pref()
            if p is None:
                continue
            pid = id(p)
            if pid in restored_by_id:
                p.data = restored_by_id[pid]
                continue
            if not state.w8_enabled and bf16_off is not None:
                view_t = _slab_view(dev_slab, bf16_off, orig_shape, orig_dt)
                p.data = view_t
                restored_by_id[pid] = view_t
                tok, _is_inf = _safe_tensor_token(p)
                ver = tok[2]
                entries.append(
                    _EsmFold2SlabParamEntry(
                        param_ref=weakref.ref(p),
                        orig_dtype=orig_dt,
                        orig_device=state.device,
                        orig_shape=orig_shape,
                        orig_stride=tuple(int(s) for s in view_t.stride()),
                        orig_requires_grad=orig_req,
                        view_ptr=int(p.data_ptr()),
                        view_ver=0 if ver is None else int(ver),
                    )
                )
            elif host_orig is not None:
                reloaded_t = host_orig.to(device=state.device, dtype=orig_dt).contiguous().clone()
                p.data = reloaded_t
                restored_by_id[pid] = reloaded_t

    if entries:
        backing_obj = _EsmFold2SlabBacking(
            slab=dev_slab,
            storage_ptr=int(dev_slab.untyped_storage().data_ptr()),
            entries=entries,
        )
        mod._afm_esmfold2_slab_backing = backing_obj  # type: ignore[attr-defined]
        mod._afm_esmc_slab_backing = backing_obj  # type: ignore[attr-defined]
        _register_esmc_slab_state_dict_hook(mod)
        _register_esmc_slab_cache_pre_load_hook(mod)

    state.device_slab = dev_slab
    state.parked = False
    state.reloads += 1
    with _STATE_LOCK:
        _RESIDENCY_TOTAL_RELOADS += 1
    return dev_slab


def _ensure_esmc_staged_reloaded(mod: Any) -> Any:
    with _STATE_LOCK:
        state = _STAGED_RESIDENCY.get(mod)
    if state is not None and state.parked:
        return _reload_esmc_staged_slab(mod)
    return state.device_slab if state is not None else None


def _restore_esmc_staged_params(mod: Any) -> int:
    """Restore standalone original parameters and release staged residency hooks."""
    import torch

    with _STATE_LOCK:
        state = _STAGED_RESIDENCY.get(mod)
    if state is None:
        for hook_map in (_STAGED_PRE_LOAD_HOOKS, _STAGED_STATE_DICT_HOOKS):
            h = hook_map.pop(mod, None)
            if h is not None and callable(getattr(h, "remove", None)):
                try:
                    h.remove()
                except Exception:
                    pass
        return 0
    # Allocate every replacement tensor BEFORE mutating live params or clearing recovery state,
    # so mid-restore OOM leaves backup state and hooks intact for retry.
    pending_restores: list[tuple[Any, Any, bool]] = []
    restored_by_id: dict[int, Any] = {}
    with torch.inference_mode(False), torch.no_grad():
        for _name, pref, orig_dt, orig_shape, _orig_st, orig_req, bf16_off, host_orig in state.param_records:
            p = pref()
            if p is None:
                continue
            pid = id(p)
            if pid in restored_by_id:
                pending_restores.append((p, restored_by_id[pid], orig_req))
                continue
            src_cpu: Any | None = None
            if host_orig is not None:
                src_cpu = host_orig
            elif bf16_off is not None and not state.w8_enabled:
                src_cpu = _slab_view(state.host_slab, bf16_off, orig_shape, orig_dt)
            if src_cpu is not None:
                restored_t = src_cpu.to(device=state.device, dtype=orig_dt).contiguous().clone()
                restored_by_id[pid] = restored_t
                pending_restores.append((p, restored_t, orig_req))
        for p, restored_t, orig_req in pending_restores:
            p.data = restored_t
            if p.requires_grad != orig_req:
                p.requires_grad_(orig_req)
    with _STATE_LOCK:
        _STAGED_RESIDENCY.pop(mod, None)
    for hook_map in (_STAGED_PRE_LOAD_HOOKS, _STAGED_STATE_DICT_HOOKS):
        h = hook_map.pop(mod, None)
        if h is not None and callable(getattr(h, "remove", None)):
            try:
                h.remove()
            except Exception:
                pass
    for attr_name in ("_afm_esmc_slab_backing", "_afm_esmfold2_slab_backing"):
        try:
            delattr(mod, attr_name)
        except Exception:
            pass
    state.device_slab = None
    state.parked = False
    return len(restored_by_id)


def esmc_residency_stats(mod: Any | None = None) -> dict[str, Any]:
    """Return VRAM lifecycle stats for staged/W8 ESMC towers (Gate G1 telemetry)."""
    with _STATE_LOCK:
        if mod is not None:
            state = _STAGED_RESIDENCY.get(mod)
            if state is None:
                return {
                    "peak_embed_gib": float(_RESIDENCY_PEAK_EMBED_BYTES) / float(1 << 30),
                    "parked_bytes": 0,
                    "reloads": 0,
                    "parks": 0,
                    "w8_enabled": False,
                    "w8_format": "bf16",
                    "residency_mode": "resident",
                    "parked": False,
                }
            return {
                "peak_embed_gib": float(state.peak_embed_bytes) / float(1 << 30),
                "parked_bytes": int(state.slab_bytes) if state.parked else 0,
                "reloads": int(state.reloads),
                "parks": int(state.parks),
                "w8_enabled": bool(state.w8_enabled),
                "w8_format": str(state.w8_format),
                "residency_mode": "staged",
                "parked": bool(state.parked),
            }
        parked_b = sum(int(st.slab_bytes) for st in _STAGED_RESIDENCY.values() if st.parked)
        any_w8 = any(bool(st.w8_enabled) for st in _STAGED_RESIDENCY.values())
        any_staged = len(_STAGED_RESIDENCY) > 0
        fmt = next((st.w8_format for st in _STAGED_RESIDENCY.values() if st.w8_enabled), "bf16")
        return {
            "peak_embed_gib": float(_RESIDENCY_PEAK_EMBED_BYTES) / float(1 << 30),
            "parked_bytes": int(parked_b),
            "reloads": int(_RESIDENCY_TOTAL_RELOADS),
            "parks": int(_RESIDENCY_TOTAL_PARKS),
            "w8_enabled": bool(any_w8),
            "w8_format": str(fmt),
            "residency_mode": "staged" if any_staged else "resident",
            "parked": bool(parked_b > 0),
        }


def _resolve_esmc_slab_layout_offsets(
    d_model: int,
    ff_hidden: int,
    *,
    n_layers: int = 1,
    n_heads: int = 0,
    attn_ln_has_bias: bool = True,
    ffn_ln_has_bias: bool = True,
    act_is_gelu: bool = False,
    no_qk_ln: bool = False,
    has_proj_bias: bool = False,
    device: Any | None = None,
) -> dict[str, int]:
    """Query native Track I ``afm_torch_esmc_slab_layout`` when present, else exact C++ mirror."""
    import torch

    try:
        from ariax_formers.torch import ops as torch_ops

        ext = None
        if device is not None:
            maybe_ext = getattr(torch_ops, "_maybe_cuda_ext", None)
            if callable(maybe_ext):
                ext = maybe_ext(torch.empty((0,), device=device))
        layout_fn = getattr(ext, "afm_torch_esmc_slab_layout", None) if ext is not None else None
        if callable(layout_fn):
            res = layout_fn([
                int(n_layers),
                int(d_model),
                int(n_heads),
                int(ff_hidden),
                int(attn_ln_has_bias),
                int(ffn_ln_has_bias),
                int(act_is_gelu),
                int(no_qk_ln),
                int(has_proj_bias),
            ])
            if isinstance(res, (tuple, list)) and len(res) >= 3:
                data_off, stride_b, offs_list = int(res[0]), int(res[1]), [int(x) for x in res[2]]
                if len(offs_list) >= 10:
                    return {
                        "data_offset": data_off,
                        "block_stride_bytes": stride_b,
                        "attn_ln_w": offs_list[0],
                        "attn_ln_b": offs_list[1] if attn_ln_has_bias else -1,
                        "w_qkv": offs_list[2],
                        "q_ln_w": -1 if no_qk_ln else offs_list[3],
                        "k_ln_w": -1 if no_qk_ln else offs_list[4],
                        "w_o": offs_list[5],
                        "ffn_ln_w": offs_list[6],
                        "ffn_ln_b": offs_list[7] if ffn_ln_has_bias else -1,
                        "w_12": offs_list[8],
                        "w_3": offs_list[9],
                    }
    except Exception:
        pass

    d = int(d_model)
    ff = int(ff_hidden)
    ff_in = ff if act_is_gelu else (2 * ff)
    cur = 0
    out: dict[str, int] = {}
    out["attn_ln_w"], cur = _alloc_slab_field(cur, d * 4)
    out["attn_ln_b"], cur = _alloc_slab_field(cur, d * 4 if attn_ln_has_bias else 0)
    out["w_qkv"], cur = _alloc_slab_field(cur, 3 * d * d * 2)
    _, cur = _alloc_slab_field(cur, 0)  # w_qkv_scale
    out["q_ln_w"], cur = _alloc_slab_field(cur, 0 if no_qk_ln else d * 4)
    out["k_ln_w"], cur = _alloc_slab_field(cur, 0 if no_qk_ln else d * 4)
    out["w_o"], cur = _alloc_slab_field(cur, d * d * 2)
    _, cur = _alloc_slab_field(cur, 0)  # w_o_scale
    out["ffn_ln_w"], cur = _alloc_slab_field(cur, d * 4)
    out["ffn_ln_b"], cur = _alloc_slab_field(cur, d * 4 if ffn_ln_has_bias else 0)
    out["w_12"], cur = _alloc_slab_field(cur, ff_in * d * 2)
    _, cur = _alloc_slab_field(cur, 0)  # w_12_scale
    out["w_3"], cur = _alloc_slab_field(cur, d * ff * 2)
    _, cur = _alloc_slab_field(cur, 0)  # w_3_scale
    _, cur = _alloc_slab_field(cur, 3 * d * 4 if has_proj_bias else 0)
    _, cur = _alloc_slab_field(cur, d * 4 if has_proj_bias else 0)
    _, cur = _alloc_slab_field(cur, ff_in * 4 if has_proj_bias else 0)
    _, cur = _alloc_slab_field(cur, d * 4 if has_proj_bias else 0)
    out["block_stride_bytes"] = _align256(cur)
    out["data_offset"] = 256
    return out


def _slab_view(slab: Any, offset: int, shape: tuple[int, ...], dtype: Any) -> Any:
    import torch

    itemsize = torch.empty((), dtype=dtype).element_size()
    nbytes = math.prod(int(d) for d in shape) * itemsize
    if offset < 0 or (offset % itemsize) != 0:
        raise ValueError(f"Misaligned slab view: offset={offset}, itemsize={itemsize}")
    if offset + nbytes > int(slab.numel()):
        raise ValueError(f"Slab view out of bounds: {offset}+{nbytes} > {slab.numel()}")
    return slab.narrow(0, offset, nbytes).view(dtype).view(shape)


def _rematerialize_esmfold2_slab_backing(mod: Any) -> int:
    """Restore standalone tensor storage for any parameter backed by an ESMC/ESMFold2 slab."""
    import torch

    backing = getattr(mod, "_afm_esmc_slab_backing", None) or getattr(
        mod, "_afm_esmfold2_slab_backing", None
    )
    if backing is None:
        return 0
    slab_storage_ptr = int(backing.storage_ptr)
    # Two-phase commit: clone all slab-backed tensors before mutating params or dropping backing.
    pending: list[tuple[Any, Any, Any, bool, bool]] = []
    dead_entries: list[Any] = []
    with torch.inference_mode(False), torch.no_grad():
        for entry in backing.entries:
            p = entry.param_ref()
            if p is None:
                dead_entries.append(entry)
                continue
            try:
                cur_storage = int(p.untyped_storage().data_ptr())
            except Exception:
                continue
            if cur_storage == slab_storage_ptr:
                _tok, is_inf = _safe_tensor_token(p)
                cur_ver = _tok[2]
                mutated = bool(is_inf or cur_ver is None or int(cur_ver) != entry.view_ver)
                cur_req = bool(p.requires_grad)
                pending.append((entry, p, p.detach().clone(), cur_req, mutated))
        for entry in dead_entries:
            entry.mutated = True
        for entry, p, cloned, cur_req, mutated in pending:
            if mutated:
                entry.mutated = True
            p.data = cloned
            if p.requires_grad != cur_req:
                p.requires_grad_(cur_req)
            if not entry.mutated:
                entry.rematerialized = True
    for attr_name in ("_afm_esmc_slab_backing", "_afm_esmfold2_slab_backing"):
        try:
            delattr(mod, attr_name)
        except Exception:
            pass
    return len(pending)


def _register_esmc_slab_state_dict_hook(mod: Any) -> None:
    """Clone slab-backed tensors ONLY during ``state_dict()`` to protect ``safetensors`` / ``save_pretrained()``."""
    import torch

    if mod in _SLAB_STATE_DICT_HOOKS:
        return
    reg_post = getattr(mod, "register_state_dict_post_hook", None)
    reg_legacy = getattr(mod, "_register_state_dict_hook", None)
    reg_fn = reg_post if callable(reg_post) else (reg_legacy if callable(reg_legacy) else None)
    if reg_fn is None:
        return

    def _clone_shared_slab_hook(
        module: Any,
        state_dict: dict[str, Any],
        _prefix: str,
        _local_metadata: Any,
    ) -> None:
        slab_ptr = _active_esmc_slab_storage_ptr(module)
        if slab_ptr is None:
            return None
        for k, v in list(state_dict.items()):
            if isinstance(v, torch.Tensor) and int(v.numel()) > 0:
                try:
                    if int(v.untyped_storage().data_ptr()) == slab_ptr:
                        state_dict[k] = v.detach().clone()
                except Exception:
                    continue
        return None

    try:
        handle = reg_fn(_clone_shared_slab_hook)
        if handle is not None:
            _SLAB_STATE_DICT_HOOKS[mod] = handle
    except Exception:
        pass


def _register_esmc_slab_cache_pre_load_hook(mod: Any) -> None:
    register_pre = getattr(mod, "register_load_state_dict_pre_hook", None)
    if not callable(register_pre) or mod in _SLAB_PRE_LOAD_HOOKS:
        return
    mod_ref = weakref.ref(mod)

    def _clear_cache(*_args: Any, **_kwargs: Any) -> None:
        m = mod_ref()
        if m is None:
            return
        _rematerialize_esmfold2_slab_backing(m)
        with _STATE_LOCK:
            _SLAB_CACHE.pop(m, None)

    try:
        handle = register_pre(_clear_cache)
        if handle is not None:
            _SLAB_PRE_LOAD_HOOKS[mod] = handle
    except Exception:
        pass


def _bind_esmfold2_slab_views(
    mod: Any,
    slab: Any,
    *,
    cfg: Any | None = None,
    spec: Any | None = None,
    root_model: Any | None = None,
    offsets: Mapping[str, int] | None = None,
    pair_views: Sequence[tuple[Any, int, tuple[int, ...], Any]] | None = None,
    fp8_mode: int = 0,
) -> bool:
    """Rebind frozen BF16/FP32 params as zero-copy views into *slab* (standalone Layer-2)."""
    import torch
    import torch.nn as nn

    if not _zero_copy_slab_views_enabled() or int(fp8_mode) != 0:
        return False
    if not isinstance(slab, torch.Tensor) or slab.dtype != torch.uint8:
        return False
    if slab.is_inference() or int(slab.data_ptr()) % 256 != 0:
        return False
    plan_items: list[tuple[Any, int, tuple[int, ...], Any]] = []
    if pair_views is not None:
        plan_items.extend(pair_views)
    else:
        eff_spec = spec if spec is not None else detect_esmc_module(mod)
        blocks = getattr(mod, "blocks", None)
        if eff_spec is None or not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
            return False
        d = int(getattr(cfg, "d_model", eff_spec.d_model))
        ff = int(getattr(cfg, "ff_hidden", eff_spec.ff_hidden))
        n_heads = int(getattr(cfg, "n_heads", eff_spec.n_heads))
        offs = (
            dict(offsets)
            if offsets is not None
            else _resolve_esmc_slab_layout_offsets(
                d,
                ff,
                n_layers=len(blocks),
                n_heads=n_heads,
                attn_ln_has_bias=bool(eff_spec.attn_ln_has_bias),
                ffn_ln_has_bias=bool(eff_spec.ffn_ln_has_bias),
                act_is_gelu=False,
                no_qk_ln=False,
                has_proj_bias=False,
                device=slab.device,
            )
        )
        need_bytes = int(offs["data_offset"]) + len(blocks) * int(offs["block_stride_bytes"])
        if int(slab.numel()) < need_bytes:
            return False
        for i, blk in enumerate(blocks):
            attn = getattr(blk, "attn", None)
            ln_qkv = getattr(attn, "layernorm_qkv", None)
            ffn = getattr(blk, "ffn", None)
            if attn is None or ln_qkv is None or ffn is None or len(ln_qkv) < 2 or len(ffn) < 4:
                return False
            base = int(offs["data_offset"]) + i * int(offs["block_stride_bytes"])
            mat_specs: tuple[tuple[Any, str, tuple[int, ...]], ...] = (
                (getattr(ln_qkv[1], "weight", None), "w_qkv", (3 * d, d)),
                (getattr(getattr(attn, "out_proj", None), "weight", None), "w_o", (d, d)),
                (getattr(ffn[1], "weight", None), "w_12", (2 * ff, d)),
                (getattr(ffn[3], "weight", None), "w_3", (d, ff)),
            )
            for p_obj, field_name, exp_shape in mat_specs:
                if not isinstance(p_obj, nn.Parameter):
                    return False
                plan_items.append((p_obj, base + int(offs[field_name]), exp_shape, torch.bfloat16))
            norm_specs: tuple[tuple[Any, str], ...] = (
                (getattr(ln_qkv[0], "weight", None), "attn_ln_w"),
                (getattr(ln_qkv[0], "bias", None), "attn_ln_b"),
                (getattr(getattr(attn, "q_ln", None), "weight", None), "q_ln_w"),
                (getattr(getattr(attn, "k_ln", None), "weight", None), "k_ln_w"),
                (getattr(ffn[0], "weight", None), "ffn_ln_w"),
                (getattr(ffn[0], "bias", None), "ffn_ln_b"),
            )
            for p_obj, field_name in norm_specs:
                if p_obj is None:
                    continue
                off_val = int(offs.get(field_name, -1))
                if isinstance(p_obj, nn.Parameter) and p_obj.dtype == torch.float32 and off_val >= 0:
                    plan_items.append((p_obj, base + off_val, (d,), torch.float32))
    if not plan_items:
        return False

    cand_ids = {id(p) for p, _, _, _ in plan_items}
    active_slab_ptr = _active_esmc_slab_storage_ptr(mod)
    seen_storage: set[int] = set()
    seen_ranges: list[tuple[int, int, int]] = []
    for p, _off, exp_shape, exp_dtype in plan_items:
        if (
            not isinstance(p, torch.Tensor)
            or p.requires_grad
            or p.dtype != exp_dtype
            or p.device != slab.device
            or p.is_inference()
            or tuple(int(x) for x in p.shape) != exp_shape
            or not p.is_contiguous()
        ):
            return False
        s_ptr = int(p.untyped_storage().data_ptr())
        sb, eb = _tensor_byte_range(p)
        if active_slab_ptr is not None and s_ptr == active_slab_ptr:
            if _storage_range_overlaps(seen_ranges, s_ptr, sb, eb):
                return False
        elif s_ptr in seen_storage:
            return False
        seen_storage.add(s_ptr)
        seen_ranges.append((s_ptr, sb, eb))

    check_root = root_model if root_model is not None else mod
    for p in check_root.parameters():
        if id(p) in cand_ids:
            continue
        try:
            s_ptr = int(p.untyped_storage().data_ptr())
            if s_ptr in seen_storage:
                if active_slab_ptr is not None and s_ptr == active_slab_ptr:
                    sb, eb = _tensor_byte_range(p)
                    if not _storage_range_overlaps(seen_ranges, s_ptr, sb, eb):
                        continue
                return False
        except Exception:
            continue

    planned_views: list[tuple[Any, Any, tuple[int, ...], tuple[int, ...], bool]] = []
    try:
        with torch.inference_mode(False), torch.no_grad():
            for p, off, exp_shape, exp_dtype in plan_items:
                v = _slab_view(slab, off, exp_shape, exp_dtype)
                if not v.is_contiguous() or tuple(int(x) for x in v.shape) != exp_shape:
                    return False
                planned_views.append((
                    p,
                    v,
                    tuple(int(s) for s in p.shape),
                    tuple(int(s) for s in p.stride()),
                    bool(p.requires_grad),
                ))
            entries: list[_EsmFold2SlabParamEntry] = []
            for p, v, orig_shape, orig_stride, orig_req in planned_views:
                p.data = v
                tok, _is_inf = _safe_tensor_token(p)
                ver = tok[2]
                entries.append(
                    _EsmFold2SlabParamEntry(
                        param_ref=weakref.ref(p),
                        orig_dtype=p.dtype,
                        orig_device=p.device,
                        orig_shape=orig_shape,
                        orig_stride=orig_stride,
                        orig_requires_grad=orig_req,
                        view_ptr=int(p.data_ptr()),
                        view_ver=0 if ver is None else int(ver),
                    )
                )
    except Exception:
        return False

    backing_obj = _EsmFold2SlabBacking(
        slab=slab,
        storage_ptr=int(slab.untyped_storage().data_ptr()),
        entries=entries,
    )
    mod._afm_esmfold2_slab_backing = backing_obj  # type: ignore[attr-defined]
    mod._afm_esmc_slab_backing = backing_obj  # type: ignore[attr-defined]
    _register_esmc_slab_cache_pre_load_hook(mod)
    _register_esmc_slab_state_dict_hook(mod)
    if slab.is_cuda and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return True


def _is_zero_copy_esmc_spec(spec: EsmcStandaloneSpec) -> bool:
    """Return True iff *spec* is eligible for BF16/FP32 slab zero-copy view binding."""
    from ariax_formers.torch.ops import EsmcFlag

    disallowed = int(EsmcFlag.NO_QK_LN | EsmcFlag.PROJ_BIAS | EsmcFlag.ACT_GELU)
    return (
        spec.kind in ("hf_esmc_model", "esmc")
        and not spec.has_lora
        and int(spec.prefix_blocks) == 0
        and not (int(spec.op_flags) & disallowed)
    )


def _get_zero_copy_esmc_blocks(mod: Any, spec: EsmcStandaloneSpec) -> Any | None:
    import torch.nn as nn

    if spec.kind == "hf_esmc_model":
        layers = getattr(mod, "layers", None)
    elif spec.kind == "esmc":
        layers = getattr(mod, "blocks", None)
        if not isinstance(layers, nn.ModuleList) or len(layers) == 0:
            layers = getattr(mod, "layers", None)
    else:
        return None
    if not isinstance(layers, nn.ModuleList) or len(layers) != int(spec.n_native_layers):
        return None
    return layers


def _extract_zero_copy_block_plans(
    blk: Any,
    spec: EsmcStandaloneSpec,
    offs: Mapping[str, int],
    d: int,
    ff: int,
) -> tuple[
    tuple[tuple[Any, int, tuple[int, ...]], ...],
    tuple[tuple[Any, str], ...],
] | None:
    import torch.nn as nn

    if spec.kind == "hf_esmc_model":
        attn = getattr(blk, "self_attn", None)
        mlp = getattr(blk, "mlp", None)
        attn_ln = getattr(blk, "input_layernorm", None)
        ffn_ln = getattr(blk, "post_attention_layernorm", None)
        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        if not all(isinstance(m, nn.Module) for m in (attn, mlp, attn_ln, ffn_ln, q_norm, k_norm)):
            return None
        qkv_slice_bytes = d * d * 2
        ff_slice_bytes = ff * d * 2
        raw_lins: tuple[tuple[Any, int, tuple[int, ...]], ...] = (
            (getattr(attn, "q_proj", None), int(offs["w_qkv"]), (d, d)),
            (getattr(attn, "k_proj", None), int(offs["w_qkv"]) + qkv_slice_bytes, (d, d)),
            (getattr(attn, "v_proj", None), int(offs["w_qkv"]) + 2 * qkv_slice_bytes, (d, d)),
            (getattr(attn, "o_proj", None), int(offs["w_o"]), (d, d)),
            (getattr(mlp, "gate_proj", None), int(offs["w_12"]), (ff, d)),
            (getattr(mlp, "up_proj", None), int(offs["w_12"]) + ff_slice_bytes, (ff, d)),
            (getattr(mlp, "down_proj", None), int(offs["w_3"]), (d, ff)),
        )
        lin_params: list[tuple[Any, int, tuple[int, ...]]] = []
        for lin_obj, rel_off, exp_shape in raw_lins:
            if not isinstance(lin_obj, nn.Linear) or not isinstance(lin_obj.weight, nn.Parameter):
                return None
            if lin_obj.bias is not None:
                return None
            lin_params.append((lin_obj.weight, rel_off, exp_shape))
        norm_plan: tuple[tuple[Any, str], ...] = (
            (getattr(attn_ln, "weight", None), "attn_ln_w"),
            (getattr(attn_ln, "bias", None), "attn_ln_b"),
            (getattr(q_norm, "weight", None), "q_ln_w"),
            (getattr(k_norm, "weight", None), "k_ln_w"),
            (getattr(ffn_ln, "weight", None), "ffn_ln_w"),
            (getattr(ffn_ln, "bias", None), "ffn_ln_b"),
        )
        return tuple(lin_params), norm_plan

    if spec.kind == "esmc":
        if getattr(blk, "geom_attn", None) is not None:
            return None
        attn = getattr(blk, "attn", None)
        ffn = getattr(blk, "ffn", None)
        if not isinstance(attn, nn.Module) or not isinstance(ffn, nn.Module):
            return None
        ln_qkv = getattr(attn, "layernorm_qkv", None)
        out_proj = getattr(attn, "out_proj", None)
        q_ln = getattr(attn, "q_ln", None)
        k_ln = getattr(attn, "k_ln", None)
        if not all(isinstance(m, nn.Module) for m in (ln_qkv, out_proj, q_ln, k_ln)):
            return None
        if getattr(q_ln, "bias", None) is not None or getattr(k_ln, "bias", None) is not None:
            return None
        if not isinstance(out_proj, nn.Linear) or not isinstance(out_proj.weight, nn.Parameter) or out_proj.bias is not None:
            return None

        if isinstance(ln_qkv, nn.Sequential) and len(ln_qkv) >= 2:
            if not isinstance(ln_qkv[0], nn.Module) or not isinstance(ln_qkv[1], nn.Linear) or ln_qkv[1].bias is not None:
                return None
            attn_ln_w = getattr(ln_qkv[0], "weight", None)
            attn_ln_b = getattr(ln_qkv[0], "bias", None)
            w_qkv = ln_qkv[1].weight
        else:
            # EvolutionaryScale/transformers _PyTorchLayerNormLinear / te.LayerNormLinear
            if getattr(ln_qkv, "bias", None) is not None:
                return None
            attn_ln_w = getattr(ln_qkv, "layer_norm_weight", None)
            attn_ln_b = getattr(ln_qkv, "layer_norm_bias", None)
            w_qkv = getattr(ln_qkv, "weight", None)

        if isinstance(ffn, nn.Sequential) and len(ffn) >= 4:
            if (
                not isinstance(ffn[0], nn.Module)
                or not isinstance(ffn[1], nn.Linear)
                or ffn[1].bias is not None
                or not isinstance(ffn[3], nn.Linear)
                or ffn[3].bias is not None
            ):
                return None
            ffn_ln_w = getattr(ffn[0], "weight", None)
            ffn_ln_b = getattr(ffn[0], "bias", None)
            w_12 = ffn[1].weight
            w_3 = ffn[3].weight
        else:
            # EvolutionaryScale/transformers _PyTorchLayerNormMLP / te.LayerNormMLP
            if getattr(ffn, "fc1_bias", None) is not None or getattr(ffn, "fc2_bias", None) is not None:
                return None
            ffn_ln_w = getattr(ffn, "layer_norm_weight", None)
            ffn_ln_b = getattr(ffn, "layer_norm_bias", None)
            w_12 = getattr(ffn, "fc1_weight", None)
            w_3 = getattr(ffn, "fc2_weight", None)

        if not all(isinstance(p, nn.Parameter) for p in (w_qkv, out_proj.weight, w_12, w_3)):
            return None
        lin_plan = (
            (w_qkv, int(offs["w_qkv"]), (3 * d, d)),
            (out_proj.weight, int(offs["w_o"]), (d, d)),
            (w_12, int(offs["w_12"]), (2 * ff, d)),
            (w_3, int(offs["w_3"]), (d, ff)),
        )
        norm_plan = (
            (attn_ln_w, "attn_ln_w"),
            (attn_ln_b, "attn_ln_b"),
            (getattr(q_ln, "weight", None), "q_ln_w"),
            (getattr(k_ln, "weight", None), "k_ln_w"),
            (ffn_ln_w, "ffn_ln_w"),
            (ffn_ln_b, "ffn_ln_b"),
        )
        return lin_plan, norm_plan

    return None


def _collect_hf_esmc_view_plan(
    mod: Any,
    spec: EsmcStandaloneSpec,
    offs: Mapping[str, int],
    *,
    expected_device: Any | None = None,
) -> tuple[list[tuple[Any, int, tuple[int, ...], Any]], list[list[tuple[Any, int, tuple[int, ...], Any]]]] | None:
    """Return ``(flat_views, per_layer_views)`` for eligible frozen BF16 ``hf_esmc_model`` or ``esmc``."""
    import torch
    import torch.nn as nn

    if not _is_zero_copy_esmc_spec(spec):
        return None
    layers = _get_zero_copy_esmc_blocks(mod, spec)
    if layers is None:
        return None
    is_esmc_stack = spec.kind == "esmc"
    d = int(spec.d_model)
    ff = int(spec.ff_hidden)
    flat_views: list[tuple[Any, int, tuple[int, ...], Any]] = []
    per_layer_views: list[list[tuple[Any, int, tuple[int, ...], Any]]] = []
    active_slab_ptr = _active_esmc_slab_storage_ptr(mod)
    seen_storage: set[int] = set()
    seen_ranges: list[tuple[int, int, int]] = []
    cand_ids: set[int] = set()

    for i, blk in enumerate(layers):
        blk_plans = _extract_zero_copy_block_plans(blk, spec, offs, d, ff)
        if blk_plans is None:
            return None
        lin_plan, norm_plan = blk_plans
        base = int(offs["data_offset"]) + i * int(offs["block_stride_bytes"])
        layer_items: list[tuple[Any, int, tuple[int, ...], Any]] = []
        for p_lin, rel_off, exp_shape in lin_plan:
            if not isinstance(p_lin, nn.Parameter):
                return None
            layer_items.append((p_lin, base + rel_off, exp_shape, torch.bfloat16))
        for p_obj, field_name in norm_plan:
            off_val = int(offs.get(field_name, -1))
            if p_obj is None:
                if is_esmc_stack and off_val >= 0:
                    return None
                continue
            if off_val < 0:
                if is_esmc_stack:
                    return None
                continue
            if isinstance(p_obj, nn.Parameter) and p_obj.dtype == torch.float32:
                layer_items.append((p_obj, base + off_val, (d,), torch.float32))
            else:
                return None

        for p, _abs_off, exp_shape, exp_dtype in layer_items:
            if (
                p.requires_grad
                or p.dtype != exp_dtype
                or (expected_device is not None and p.device != expected_device)
                or p.is_inference()
                or tuple(int(x) for x in p.shape) != exp_shape
                or not p.is_contiguous()
            ):
                return None
            s_ptr = int(p.untyped_storage().data_ptr())
            sb, eb = _tensor_byte_range(p)
            if active_slab_ptr is not None and s_ptr == active_slab_ptr:
                if _storage_range_overlaps(seen_ranges, s_ptr, sb, eb):
                    return None
            elif s_ptr in seen_storage:
                return None
            seen_storage.add(s_ptr)
            seen_ranges.append((s_ptr, sb, eb))
            cand_ids.add(id(p))
            flat_views.append((p, _abs_off, exp_shape, exp_dtype))
        per_layer_views.append(layer_items)

    for p in mod.parameters():
        if id(p) in cand_ids:
            continue
        try:
            s_ptr = int(p.untyped_storage().data_ptr())
            if s_ptr in seen_storage:
                if active_slab_ptr is not None and s_ptr == active_slab_ptr:
                    sb, eb = _tensor_byte_range(p)
                    if not _storage_range_overlaps(seen_ranges, s_ptr, sb, eb):
                        continue
                return None
        except Exception:
            continue
    return flat_views, per_layer_views


def _collect_hf_esmc_host_stage_plan(
    mod: Any,
    spec: EsmcStandaloneSpec,
    offs: Mapping[str, int],
    *,
    expected_device: Any | None = None,
    allow_bf16_norms: bool = False,
    allow_req_grad: bool = False,
) -> tuple[
    list[tuple[Any, int, tuple[int, ...], Any, Any]],
    list[tuple[Any, int, tuple[int, ...], Any]],
    list[list[tuple[Any, int, tuple[int, ...], Any]]],
] | None:
    """Collect host-staging items plus eligible zero-copy bind items for ``hf_esmc_model`` or ``esmc``.

    When *allow_bf16_norms* is True, BF16 norm weights are staged into ``cpu_slab``
    cast to FP32 so ``pack_layer_fn`` sees the slab's FP32 layout, while remaining
    untouched in-place on *mod* (preserving their BF16 dtype). All giant BF16
    linear projections (99.9%+ of VRAM) are dropped before slab allocation and
    rebound as zero-copy views into ``target_slab``.
    """
    import torch
    import torch.nn as nn

    if not _is_zero_copy_esmc_spec(spec):
        return None
    layers = _get_zero_copy_esmc_blocks(mod, spec)
    if layers is None:
        return None
    is_esmc_stack = spec.kind == "esmc"
    d = int(spec.d_model)
    ff = int(spec.ff_hidden)
    stage_items: list[tuple[Any, int, tuple[int, ...], Any, Any]] = []
    bind_flat: list[tuple[Any, int, tuple[int, ...], Any]] = []
    bind_per_layer: list[list[tuple[Any, int, tuple[int, ...], Any]]] = []
    active_slab_ptr = _active_esmc_slab_storage_ptr(mod)
    seen_storage: set[int] = set()
    seen_ranges: list[tuple[int, int, int]] = []
    cand_ids: set[int] = set()

    for i, blk in enumerate(layers):
        blk_plans = _extract_zero_copy_block_plans(blk, spec, offs, d, ff)
        if blk_plans is None:
            return None
        lin_plan, norm_plan = blk_plans
        base = int(offs["data_offset"]) + i * int(offs["block_stride_bytes"])
        layer_stage: list[tuple[Any, int, tuple[int, ...], Any, Any]] = []
        layer_bind: list[tuple[Any, int, tuple[int, ...], Any]] = []
        for p_lin, rel_off, exp_shape in lin_plan:
            if not isinstance(p_lin, nn.Parameter):
                return None
            layer_stage.append((p_lin, base + rel_off, exp_shape, torch.bfloat16, torch.bfloat16))
        for p_obj, field_name in norm_plan:
            off_val = int(offs.get(field_name, -1))
            if p_obj is None:
                if is_esmc_stack and off_val >= 0:
                    return None
                continue
            if off_val < 0:
                if is_esmc_stack:
                    return None
                continue
            if isinstance(p_obj, nn.Parameter) and p_obj.dtype == torch.float32:
                layer_stage.append((p_obj, base + off_val, (d,), torch.float32, torch.float32))
            elif allow_bf16_norms and isinstance(p_obj, nn.Parameter) and p_obj.dtype == torch.bfloat16:
                layer_stage.append((p_obj, base + off_val, (d,), torch.float32, torch.bfloat16))
            else:
                return None

        for p, abs_off, exp_shape, slab_dt, orig_dt in layer_stage:
            if (
                (p.requires_grad and not allow_req_grad)
                or p.dtype != orig_dt
                or (expected_device is not None and p.device != expected_device)
                or p.is_inference()
                or tuple(int(x) for x in p.shape) != exp_shape
                or not p.is_contiguous()
            ):
                return None
            s_ptr = int(p.untyped_storage().data_ptr())
            sb, eb = _tensor_byte_range(p)
            if active_slab_ptr is not None and s_ptr == active_slab_ptr:
                if _storage_range_overlaps(seen_ranges, s_ptr, sb, eb):
                    return None
            elif s_ptr in seen_storage:
                return None
            seen_storage.add(s_ptr)
            seen_ranges.append((s_ptr, sb, eb))
            cand_ids.add(id(p))
            stage_items.append((p, abs_off, exp_shape, slab_dt, orig_dt))
            if orig_dt == slab_dt:
                bind_item = (p, abs_off, exp_shape, slab_dt)
                bind_flat.append(bind_item)
                layer_bind.append(bind_item)
        bind_per_layer.append(layer_bind)

    for p in mod.parameters():
        if id(p) in cand_ids:
            continue
        try:
            s_ptr = int(p.untyped_storage().data_ptr())
            if s_ptr in seen_storage:
                if active_slab_ptr is not None and s_ptr == active_slab_ptr:
                    sb, eb = _tensor_byte_range(p)
                    if not _storage_range_overlaps(seen_ranges, s_ptr, sb, eb):
                        continue
                return None
        except Exception:
            continue
    return stage_items, bind_flat, bind_per_layer


def _has_native_cuda_ext() -> bool:
    """Return True iff the currently loaded torch extension provides native CUDA kernels."""
    from ariax_formers.torch.build import get_loaded_torch_ext

    ext = get_loaded_torch_ext()
    if ext is None:
        return False
    has_cuda_fn = getattr(ext, "afm_torch_has_cuda", None)
    if not callable(has_cuda_fn):
        return False
    try:
        return int(has_cuda_fn()) == 1
    except Exception:
        return False


def _is_ref_slab(slab: Any) -> bool:
    """Return True if *slab* carries the ``pack_ref_slab`` header magic (never native CUDA layout)."""
    import torch

    if not isinstance(slab, torch.Tensor) or slab.dtype != torch.uint8:
        return False
    if slab.device.type == "cuda":
        try:
            if (
                callable(getattr(torch.cuda, "is_current_stream_capturing", None))
                and torch.cuda.is_current_stream_capturing()
            ):
                return False
        except RuntimeError:
            pass
    try:
        from ariax_formers.torch.ops import _REF_SLAB_MAGIC

        magic = _REF_SLAB_MAGIC
        if int(slab.numel()) < len(magic):
            return False
        head = bytes(slab.narrow(0, 0, len(magic)).detach().to(device="cpu").tolist())
        return head == magic
    except Exception:
        return slab.device.type == "cuda"


def _bind_hf_esmc_slab_views(
    mod: Any,
    spec: EsmcStandaloneSpec,
    slab: Any,
) -> bool:
    """Rebind frozen BF16 ``hf_esmc_model`` or ``esmc`` linear/norm params as zero-copy views into *slab*."""
    import torch

    if not _is_zero_copy_esmc_spec(spec):
        return False
    if not isinstance(slab, torch.Tensor) or slab.dtype != torch.uint8:
        return False
    if slab.is_inference() or int(slab.data_ptr()) % 256 != 0:
        return False
    if slab.device.type == "cuda" and (not _has_native_cuda_ext() or _is_ref_slab(slab)):
        return False
    offs = _resolve_esmc_slab_layout_offsets(
        int(spec.d_model),
        int(spec.ff_hidden),
        n_layers=int(spec.n_native_layers),
        n_heads=int(spec.n_heads),
        attn_ln_has_bias=bool(spec.attn_ln_has_bias),
        ffn_ln_has_bias=bool(spec.ffn_ln_has_bias),
        act_is_gelu=False,
        no_qk_ln=False,
        has_proj_bias=False,
        device=slab.device,
    )
    need_bytes = int(offs["data_offset"]) + int(spec.n_native_layers) * int(offs["block_stride_bytes"])
    if int(slab.numel()) < need_bytes:
        return False
    plan = _collect_hf_esmc_view_plan(mod, spec, offs, expected_device=slab.device)
    if plan is None:
        return False
    ok = _bind_esmfold2_slab_views(mod, slab, pair_views=plan[0], fp8_mode=0)
    if ok:
        _register_esmc_slab_cache_pre_load_hook(mod)
    return ok


def _alloc_aligned_host_u8(nbytes: int) -> Any:
    import torch

    raw = torch.empty((int(nbytes) + 256,), dtype=torch.uint8, device="cpu")
    rem = int(raw.data_ptr()) % 256
    off = 0 if rem == 0 else (256 - rem)
    return raw.narrow(0, off, int(nbytes))


class _EsmcRollbackToCpuError(RuntimeError):
    """Raised when GPU restoration OOM forces a full-module rollback to CPU."""


def _pack_hf_esmc_host_staged_slab(
    mod: Any,
    spec: EsmcStandaloneSpec,
    device: Any,
    *,
    offs: Mapping[str, int],
    slab_bytes: int,
    alloc_slab_fn: Any,
    pack_layer_fn: Any,
    allow_bf16_norms: bool = True,
    allow_req_grad: bool = False,
) -> Any:
    """Zero-spike host-staged slab packer with atomic OOM rollback.

    Stages all 36 layers into one flat CPU buffer (``0 B`` extra GPU RAM), releases
    the original BF16/FP32 device parameter storages, allocates the single monolithic
    device slab (``net peak delta ~ 1 layer`` instead of ``+11.94 GiB``!), stream-packs
    one layer at a time via *pack_layer_fn*, and binds zero-copy views back onto *mod*.
    Any allocation/copy failure atomically restores every original parameter from host
    staging before re-raising.
    """
    import torch

    n_layers = int(spec.n_native_layers)
    d = int(spec.d_model)
    ff = int(spec.ff_hidden)
    need_bytes = max(
        int(slab_bytes),
        int(offs["data_offset"]) + n_layers * int(offs["block_stride_bytes"]),
    )
    orig_plan = _collect_hf_esmc_view_plan(mod, spec, offs, expected_device=device)
    if orig_plan is not None:
        stage_items: list[tuple[Any, int, tuple[int, ...], Any, Any]] = [
            (p, abs_off, exp_shape, exp_dt, exp_dt) for p, abs_off, exp_shape, exp_dt in orig_plan[0]
        ]
        per_layer_views = orig_plan[1]
    else:
        stage_plan = _collect_hf_esmc_host_stage_plan(
            mod,
            spec,
            offs,
            expected_device=device,
            allow_bf16_norms=allow_bf16_norms,
            allow_req_grad=allow_req_grad,
        )
        if stage_plan is None:
            raise RuntimeError("hf_esmc_zero_copy_ineligible")
        stage_items, _bind_flat, per_layer_views = stage_plan

    ram_ok, ram_reason = _check_host_mem_for_staging(need_bytes, min_ratio=1.5)
    if not ram_ok:
        raise RuntimeError(ram_reason)

    # Stage 1: Copy all params sequentially into a single host CPU byte buffer (0 B extra GPU).
    cpu_slab = _alloc_aligned_host_u8(need_bytes)
    orig_meta: list[tuple[Any, int, tuple[int, ...], Any, tuple[int, ...], bool]] = []
    for p, abs_off, exp_shape, slab_dtype, orig_dtype in stage_items:
        src_bytes = p.detach().to(device="cpu", dtype=slab_dtype).contiguous().view(torch.uint8).reshape(-1)
        cpu_slab.narrow(0, abs_off, int(src_bytes.numel())).copy_(src_bytes)
        if orig_dtype == slab_dtype:
            orig_meta.append((
                p,
                abs_off,
                exp_shape,
                orig_dtype,
                tuple(int(s) for s in p.stride()),
                bool(p.requires_grad),
            ))
        del src_bytes

    oom_types: tuple[type[BaseException], ...] = (
        (RuntimeError, torch.cuda.OutOfMemoryError)
        if hasattr(torch.cuda, "OutOfMemoryError")
        else (RuntimeError,)
    )

    def _restore_from_host() -> bool:
        cpu_ptr = int(cpu_slab.untyped_storage().data_ptr())
        gpu_oom = False
        with torch.inference_mode(False), torch.no_grad():
            for p_r, abs_off_r, shape_r, dt_r, _stride_r, req_r in orig_meta:
                if not gpu_oom:
                    try:
                        restored = _slab_view(cpu_slab, abs_off_r, shape_r, dt_r).to(
                            device=device, dtype=dt_r
                        ).contiguous()
                        if int(restored.untyped_storage().data_ptr()) == cpu_ptr:
                            restored = restored.clone()
                        p_r.data = restored
                        if p_r.requires_grad != req_r:
                            p_r.requires_grad_(req_r)
                        continue
                    except oom_types as r_exc:
                        if _is_native_oom_error(r_exc):
                            gpu_oom = True
                            break
                        raise
            if gpu_oom:
                # GPU restore OOM'd mid-way: restore ALL staged params AND move the
                # entire module (embeddings, unstaged norms, buffers) cleanly to CPU
                # so zero parameters or submodules remain stranded across devices.
                if device.type == "cuda" and torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                for p_r, abs_off_r, shape_r, dt_r, _stride_r, req_r in orig_meta:
                    restored_cpu = _slab_view(cpu_slab, abs_off_r, shape_r, dt_r).contiguous().clone()
                    p_r.data = restored_cpu
                    if p_r.requires_grad != req_r:
                        p_r.requires_grad_(req_r)
                mod.to("cpu")
        return gpu_oom

    # Stage 2 & 3 inside rollback try: synchronize stream, release old backing/storages,
    # allocate monolithic slab, stream-pack 1 layer at a time, then bind zero-copy views.
    target_slab = None
    ld_dev: dict[str, Any] | None = None
    pending_binds: list[tuple[Any, Any, tuple[int, ...], Any, tuple[int, ...], bool]] | None = None
    entries: list[_EsmFold2SlabParamEntry] | None = None
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.current_stream(device).synchronize()
            except Exception:
                pass
        with _STATE_LOCK:
            _SLAB_CACHE.pop(mod, None)
        for attr_name in ("_afm_esmc_slab_backing", "_afm_esmfold2_slab_backing"):
            try:
                delattr(mod, attr_name)
            except Exception:
                pass
        with torch.inference_mode(False), torch.no_grad():
            for p_r, _off_r, _sh_r, dt_r, _st_r, _req_r in orig_meta:
                p_r.data = torch.empty((0,), dtype=dt_r, device=device)
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

        with torch.inference_mode(False), torch.no_grad():
            target_slab = alloc_slab_fn(need_bytes, device)
        if not isinstance(target_slab, torch.Tensor) or target_slab.dtype != torch.uint8:
            raise RuntimeError("invalid_target_slab")
        if target_slab.is_inference() or int(target_slab.data_ptr()) % 256 != 0:
            raise RuntimeError("misaligned_target_slab")
        if int(target_slab.numel()) < need_bytes:
            raise RuntimeError("target_slab_too_small")

        field_specs: tuple[tuple[str, tuple[int, ...], Any], ...] = (
            ("w_qkv", (3 * d, d), torch.bfloat16),
            ("w_o", (d, d), torch.bfloat16),
            ("w_12", (2 * ff, d), torch.bfloat16),
            ("w_3", (d, ff), torch.bfloat16),
            ("attn_ln_w", (d,), torch.float32),
            ("attn_ln_b", (d,), torch.float32),
            ("q_ln_w", (d,), torch.float32),
            ("k_ln_w", (d,), torch.float32),
            ("ffn_ln_w", (d,), torch.float32),
            ("ffn_ln_b", (d,), torch.float32),
        )
        for i in range(n_layers):
            base = int(offs["data_offset"]) + i * int(offs["block_stride_bytes"])
            ld_dev = {}
            with torch.inference_mode(False), torch.no_grad():
                for fname, fshape, fdt in field_specs:
                    rel = int(offs.get(fname, -1))
                    if rel < 0:
                        continue
                    ld_dev[fname] = _slab_view(cpu_slab, base + rel, fshape, fdt).to(
                        device=device, dtype=fdt
                    ).contiguous()
            pack_layer_fn(ld_dev, target_slab, i)
            ld_dev = None

        # Defer parameter rebinding until every layer packed cleanly into target_slab.
        entries = []
        with torch.inference_mode(False), torch.no_grad():
            pending_binds = []
            for i in range(n_layers):
                for p_i, abs_off_i, exp_shape_i, exp_dt_i in per_layer_views[i]:
                    v = _slab_view(target_slab, abs_off_i, exp_shape_i, exp_dt_i)
                    orig_st = tuple(int(s) for s in v.stride())
                    pending_binds.append((p_i, v, exp_shape_i, exp_dt_i, orig_st, bool(p_i.requires_grad)))
            for p_i, v, exp_shape_i, exp_dt_i, orig_st, orig_req_i in pending_binds:
                p_i.data = v
                tok, _is_inf = _safe_tensor_token(p_i)
                ver = tok[2]
                entries.append(
                    _EsmFold2SlabParamEntry(
                        param_ref=weakref.ref(p_i),
                        orig_dtype=exp_dt_i,
                        orig_device=device,
                        orig_shape=exp_shape_i,
                        orig_stride=orig_st,
                        orig_requires_grad=orig_req_i,
                        view_ptr=int(p_i.data_ptr()),
                        view_ver=0 if ver is None else int(ver),
                    )
                )
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.current_stream(device).synchronize()
            except Exception:
                pass
        backing_obj = _EsmFold2SlabBacking(
            slab=target_slab,
            storage_ptr=int(target_slab.untyped_storage().data_ptr()),
            entries=entries,
        )
        mod._afm_esmfold2_slab_backing = backing_obj  # type: ignore[attr-defined]
        mod._afm_esmc_slab_backing = backing_obj  # type: ignore[attr-defined]
        _register_esmc_slab_cache_pre_load_hook(mod)
        _register_esmc_slab_state_dict_hook(mod)
    except BaseException as exc:
        pending_binds = None
        entries = None
        ld_dev = None
        target_slab = None
        for attr_name in ("_afm_esmc_slab_backing", "_afm_esmfold2_slab_backing"):
            try:
                delattr(mod, attr_name)
            except Exception:
                pass
        if exc.__traceback__ is not None:
            import traceback

            traceback.clear_frames(exc.__traceback__)
        if device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        rolled_back_to_cpu = _restore_from_host()
        del cpu_slab
        if rolled_back_to_cpu:
            raise _EsmcRollbackToCpuError(
                f"ESMC host-staged pack failed and GPU restore OOM forced full-module rollback to CPU: {exc}"
            ) from exc
        raise

    del cpu_slab
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    return target_slab


def _get_or_pack_slab_with_reason(
    mod: Any,
    spec: EsmcStandaloneSpec,
    device: Any,
) -> tuple[tuple[Any, bool] | None, str]:
    """Return ``((slab, any_req_grad), "ok")`` or ``(None, reason)`` without crashing on build errors."""
    from ariax_formers.torch.build import (
        detect_cuda_arch_id,
        get_loaded_torch_ext,
        load_torch_ext,
    )
    from ariax_formers.torch.ops import pack_esmc_slab

    if device.type == "cuda":
        key = _native_build_cache_key(device)
        with _STATE_LOCK:
            if key in _NATIVE_BUILD_UNAVAILABLE_KEYS:
                return None, "native_build_unavailable"
        if get_loaded_torch_ext() is None:
            try:
                ext = load_torch_ext(allow_build=True)
            except (RuntimeError, OSError, ImportError, subprocess.SubprocessError) as exc:
                if _is_native_oom_error(exc):
                    return None, "slab_unavailable"
                _memoize_native_build_failure(device, exc)
                return None, "native_build_unavailable"
            if ext is None:
                _memoize_native_build_failure(device, None)
                return None, "native_build_unavailable"

    with _get_module_pack_lock(mod):
        # Reload parked staged parameters BEFORE metadata inspection or any fallback.
        with _STATE_LOCK:
            existing_st = _STAGED_RESIDENCY.get(mod)
        reloaded_existing_slab = None
        just_reloaded = False
        if existing_st is not None and existing_st.parked:
            reloaded_existing_slab = _reload_esmc_staged_slab(mod)
            just_reloaded = reloaded_existing_slab is not None
        elif existing_st is not None:
            reloaded_existing_slab = existing_st.device_slab

        ext_meta = _extract_native_layers(mod, spec, materialize=False)
        if ext_meta is None:
            return None, "slab_unavailable"
        _meta_layers, ver_tok, has_inf, any_req_grad = ext_meta
        if just_reloaded and existing_st is not None and not has_inf:
            existing_st.ver_tok = ver_tok
        eff_arch = 0 if device.type == "cpu" else detect_cuda_arch_id(device)
        if device.type == "cuda" and eff_arch is None:
            return None, "slab_unavailable"
        eff_arch = 0 if eff_arch is None else int(eff_arch)
        import torch as _torch_res

        grad_active_res = _autograd_active(_torch_res)
        effective_req_grad_res = bool(any_req_grad and (grad_active_res or getattr(mod, "training", False)))
        residency_mode = _resolve_esmc_residency_mode(
            spec,
            device,
            any_req_grad=effective_req_grad_res,
            grad_active=grad_active_res,
        )
        want_w8 = _esmc_w8_enabled(any_req_grad=any_req_grad, grad_active=grad_active_res)
        w8_fmt = _esmc_w8_format_name() if want_w8 else "bf16"
        w8_active = bool(want_w8 and _native_w8_bridge_ready(device, w8_fmt))
        if want_w8:
            if not w8_active:
                return None, "w8_bridge_unavailable"
            ext_w8 = get_loaded_torch_ext()
            if not (
                ext_w8 is not None
                and callable(getattr(ext_w8, "afm_torch_esmc_pack_w8_slab", None))
                and callable(getattr(ext_w8, "afm_torch_esmc_fwd_w8", None))
            ):
                return None, "w8_esmc_stack_unsupported"

        cache_key_prefix = (
            str(device),
            spec.kind,
            spec.prefix_blocks,
            spec.n_native_layers,
            spec.d_model,
            spec.n_heads,
            spec.ff_hidden,
            spec.op_flags,
            eff_arch,
        )
        cache_key = (*cache_key_prefix, ver_tok)

        if (
            existing_st is not None
            and reloaded_existing_slab is not None
            and existing_st.device == device
            and existing_st.w8_enabled == want_w8
            and (not want_w8 or existing_st.w8_format == w8_fmt)
        ):
            if residency_mode == "staged":
                return (reloaded_existing_slab, False), "ok"
            if (
                not any_req_grad
                and not has_inf
                and not existing_st.w8_enabled
                and (
                    just_reloaded
                    or (existing_st.ver_tok is not None and existing_st.ver_tok == ver_tok)
                )
            ):
                with _STATE_LOCK:
                    per_mod = _SLAB_CACHE.get(mod)
                    if per_mod is None:
                        per_mod = OrderedDict()
                        _SLAB_CACHE[mod] = per_mod
                    per_mod[cache_key] = reloaded_existing_slab
                    per_mod.move_to_end(cache_key)
                    while len(per_mod) > _MAX_ADAPTER_SLABS_PER_MODULE:
                        per_mod.popitem(last=False)
                return (reloaded_existing_slab, False), "ok"

        if not has_inf and residency_mode != "staged":
            with _STATE_LOCK:
                per_mod = _SLAB_CACHE.get(mod)
                if per_mod is not None and cache_key in per_mod:
                    slab = per_mod[cache_key]
                    per_mod.move_to_end(cache_key)
                    return (slab, any_req_grad), "ok"

        # Zero-spike host-staged CUDA pack for frozen BF16 hf_esmc_model / esmc (reclaims +11.94 GiB peak!).
        if device.type == "cuda" and spec.kind in ("hf_esmc_model", "esmc"):
            import torch as _torch_hs

            hs_autograd = _autograd_active(_torch_hs)
            hs_allow_rg = not hs_autograd
            hs_skip_reason: str | None = None
            if spec.has_lora:
                hs_skip_reason = "has_lora"
            elif not _is_zero_copy_esmc_spec(spec):
                hs_skip_reason = "zero_copy_ineligible_spec"
            elif any_req_grad and not hs_allow_rg:
                hs_skip_reason = "requires_grad_with_autograd_active"
            elif has_inf:
                hs_skip_reason = "has_inference_tensor_params"
            elif not _zero_copy_slab_views_enabled():
                hs_skip_reason = "zero_copy_disabled"
            else:
                in_capture_cuda = False
                try:
                    from ariax_formers.torch.weight_cache import is_in_graph_capture

                    in_capture_cuda = bool(is_in_graph_capture())
                except Exception:
                    pass
                if not in_capture_cuda:
                    try:
                        if callable(getattr(_torch_hs.cuda, "is_current_stream_capturing", None)):
                            in_capture_cuda = bool(_torch_hs.cuda.is_current_stream_capturing())
                    except RuntimeError:
                        pass
                if in_capture_cuda:
                    hs_skip_reason = "in_graph_capture"
                else:
                    try:
                        from ariax_formers.torch.ops import (
                            EsmcFlag,
                            EsmcSeqIdKind,
                            _alloc_aligned_cuda_u8,
                        )

                        ext = get_loaded_torch_ext()
                        if ext is None:
                            ext = load_torch_ext(allow_build=False)
                        if ext is None or int(ext.afm_torch_has_cuda()) != 1:
                            hs_skip_reason = "cuda_ext_unavailable"
                        else:
                            offs = _resolve_esmc_slab_layout_offsets(
                                int(spec.d_model),
                                int(spec.ff_hidden),
                                n_layers=int(spec.n_native_layers),
                                n_heads=int(spec.n_heads),
                                attn_ln_has_bias=bool(spec.attn_ln_has_bias),
                                ffn_ln_has_bias=bool(spec.ffn_ln_has_bias),
                                act_is_gelu=False,
                                no_qk_ln=False,
                                has_proj_bias=False,
                                device=device,
                            )
                            eligible_hs = (
                                _collect_hf_esmc_view_plan(mod, spec, offs, expected_device=device) is not None
                                or _collect_hf_esmc_host_stage_plan(
                                    mod,
                                    spec,
                                    offs,
                                    expected_device=device,
                                    allow_bf16_norms=True,
                                    allow_req_grad=hs_allow_rg,
                                )
                                is not None
                            )
                            if not eligible_hs:
                                hs_skip_reason = "view_plan_ineligible"
                            else:
                                sz = ext.afm_torch_esmc_query_sizes(
                                    int(spec.n_native_layers), int(spec.d_model), int(spec.n_heads), int(spec.ff_hidden),
                                    1, 8, 0, int(EsmcSeqIdKind.NONE),
                                    False, False, float(spec.residue_scaling_factor), float(spec.rope_base),
                                    float(spec.ln_eps), bool(spec.attn_ln_has_bias), bool(spec.ffn_ln_has_bias),
                                    False, False, eff_arch, int(spec.op_flags), 0,
                                )
                                slab_bytes_hs = int(sz["slab_bytes"])
                                ram_ok, ram_reason = _check_host_mem_for_staging(slab_bytes_hs, min_ratio=1.5)
                                if not ram_ok:
                                    hs_skip_reason = ram_reason
                                else:
                                    pack_fn = (
                                        getattr(ext, "afm_torch_esmc_pack_slab_v2", ext.afm_torch_esmc_pack_slab)
                                        if (int(spec.op_flags) & int(EsmcFlag.NO_QK_LN | EsmcFlag.PROJ_BIAS))
                                        else ext.afm_torch_esmc_pack_slab
                                    )

                                    def _pack_one_layer(ld_dev: dict[str, Any], gpu_slab: Any, layer_idx: int) -> None:
                                        pack_fn(
                                            [ld_dev], gpu_slab, int(layer_idx), int(spec.n_native_layers),
                                            int(spec.d_model), int(spec.n_heads), int(spec.ff_hidden),
                                            0, float(spec.residue_scaling_factor), float(spec.rope_base),
                                            float(spec.ln_eps), bool(spec.attn_ln_has_bias), bool(spec.ffn_ln_has_bias),
                                            eff_arch, int(spec.op_flags), 0,
                                        )

                                    any_req_grad_saved = bool(any_req_grad)
                                    # Release temporary metadata references before dropping device storages.
                                    del ext_meta, _meta_layers
                                    slab = _pack_hf_esmc_host_staged_slab(
                                        mod,
                                        spec,
                                        device,
                                        offs=offs,
                                        slab_bytes=slab_bytes_hs,
                                        alloc_slab_fn=_alloc_aligned_cuda_u8,
                                        pack_layer_fn=_pack_one_layer,
                                        allow_bf16_norms=True,
                                        allow_req_grad=hs_allow_rg,
                                    )
                                    if residency_mode == "staged" and not any_req_grad_saved:
                                        _stage_esmc_module_for_residency(
                                            mod,
                                            spec,
                                            device,
                                            slab=slab,
                                            offs=offs,
                                            w8_enabled=False,
                                            w8_format="bf16",
                                        )
                                        return (slab, False), "ok"
                                    post_meta = _extract_native_layers(mod, spec, materialize=False)
                                    store_key_hs = (*cache_key_prefix, post_meta[1]) if (post_meta is not None and not post_meta[2]) else None
                                    if store_key_hs is not None:
                                        with _STATE_LOCK:
                                            per_mod = _SLAB_CACHE.get(mod)
                                            if per_mod is None:
                                                per_mod = OrderedDict()
                                                _SLAB_CACHE[mod] = per_mod
                                            per_mod[store_key_hs] = slab
                                            per_mod.move_to_end(store_key_hs)
                                            while len(per_mod) > _MAX_ADAPTER_SLABS_PER_MODULE:
                                                per_mod.popitem(last=False)
                                    return (slab, any_req_grad_saved), "ok"
                    except _EsmcRollbackToCpuError:
                        raise
                    except (RuntimeError, OSError, ImportError, subprocess.SubprocessError, ValueError, TypeError, NotImplementedError) as exc:
                        if get_env_bool("AFM_VERBOSE"):
                            print(f"[ariax-formers:esmc] host-staged pack failed: {exc}", file=sys.stderr, flush=True)
                        if _is_native_build_or_load_error(exc):
                            _memoize_native_build_failure(device, exc)
                            return None, "native_build_unavailable"
                        return None, "slab_unavailable"
            if hs_skip_reason is not None and get_env_bool("AFM_VERBOSE"):
                print(f"[ariax-formers:esmc] skipped host-staged pack: {hs_skip_reason}", file=sys.stderr, flush=True)

        mat = _extract_native_layers(mod, spec, materialize=True)
        if mat is None:
            return None, "slab_unavailable"
        mat_layers, mat_tok, mat_inf, mat_rg = mat
        try:
            slab = pack_esmc_slab(
                mat_layers,
                device=device,
                d_model=spec.d_model,
                n_heads=spec.n_heads,
                ff_hidden=spec.ff_hidden,
                fp8_weight_mode=0,
                residue_scaling_factor=spec.residue_scaling_factor,
                rope_base=spec.rope_base,
                ln_eps=spec.ln_eps,
                attn_ln_has_bias=spec.attn_ln_has_bias,
                ffn_ln_has_bias=spec.ffn_ln_has_bias,
                arch_id=eff_arch,
                op_flags=spec.op_flags,
                vram_budget_bytes=0,
            )
        except (RuntimeError, OSError, ImportError, subprocess.SubprocessError, ValueError, TypeError, NotImplementedError) as exc:
            if device.type == "cuda" and _is_native_build_or_load_error(exc):
                _memoize_native_build_failure(device, exc)
                return None, "native_build_unavailable"
            return None, "slab_unavailable"
        store_key: tuple[Any, ...] | None = cache_key if (not mat_inf and mat_tok == ver_tok) else None
        # Only bind zero-copy views on CUDA native binary-layout slabs; CPU or CPU-only
        # bridges use pack_ref_slab and must NEVER be rebound onto live parameters.
        if (
            device.type == "cuda"
            and _has_native_cuda_ext()
            and not _is_ref_slab(slab)
            and _is_zero_copy_esmc_spec(spec)
            and not mat_rg
            and not mat_inf
        ):
            in_capture = False
            try:
                from ariax_formers.torch.weight_cache import is_in_graph_capture

                in_capture = bool(is_in_graph_capture())
            except Exception:
                pass
            if not in_capture and device.type == "cuda":
                try:
                    import torch

                    if callable(getattr(torch.cuda, "is_current_stream_capturing", None)):
                        in_capture = bool(torch.cuda.is_current_stream_capturing())
                except RuntimeError:
                    pass
            if not in_capture and _bind_hf_esmc_slab_views(mod, spec, slab):
                # Parameter data_ptr()s now point into slab; re-key cache on post-bind tokens
                # so subsequent calls hit _SLAB_CACHE instead of repacking a duplicate slab.
                post_meta = _extract_native_layers(mod, spec, materialize=False)
                if post_meta is not None and not post_meta[2]:
                    store_key = (*cache_key_prefix, post_meta[1])
                else:
                    store_key = None
        if store_key is not None and residency_mode != "staged":
            with _STATE_LOCK:
                per_mod = _SLAB_CACHE.get(mod)
                if per_mod is None:
                    per_mod = OrderedDict()
                    _SLAB_CACHE[mod] = per_mod
                per_mod[store_key] = slab
                per_mod.move_to_end(store_key)
                while len(per_mod) > _MAX_ADAPTER_SLABS_PER_MODULE:
                    per_mod.popitem(last=False)
        if residency_mode == "staged" and not mat_rg and not mat_inf:
            _stage_esmc_module_for_residency(
                mod,
                spec,
                device,
                slab=slab,
                offs=None,
                w8_enabled=False,
                w8_format="bf16",
            )
        return (slab, mat_rg), "ok"


def _get_or_pack_slab(
    mod: Any,
    spec: EsmcStandaloneSpec,
    device: Any,
) -> tuple[Any, bool] | None:
    """Return ``(slab, any_req_grad)`` using bounded multi-adapter LRU cache."""
    packed, _reason = _get_or_pack_slab_with_reason(mod, spec, device)
    return packed


def _merge_attention_mask_to_seq_id(
    x: Any,
    sequence_id: Any | None,
    attention_mask: Any | None,
) -> tuple[bool, Any | None]:
    """Convert bool / int 2D or HF 4D additive ``attention_mask`` into ``sequence_id`` (-1 pad).

    100% CUDA-Graph capture safe: performs zero host syncs (no ``.item()`` calls).
    Ambiguous 2D floating-point masks (could be binary 0/1 or additive 0/-1e9) fail
    open unless tagged via ``_afm_mask_kind`` (``"binary"`` or ``"additive"``).
    Returns ``(ok, merged_sequence_id)``; ``ok=False`` triggers fail-open.
    """
    import torch

    bsz, seq_len = int(x.shape[0]), int(x.shape[1])
    if sequence_id is not None:
        if (
            not isinstance(sequence_id, torch.Tensor)
            or sequence_id.is_floating_point()
            or tuple(int(s) for s in sequence_id.shape) != (bsz, seq_len)
        ):
            return False, None
        if sequence_id.dtype in (torch.bool, torch.uint8):
            # In esm 3.x MultiHeadAttention, bool sequence_id uses equality
            # (seq_id[:, :, None] == seq_id[:, None, :]): True attends to True,
            # False attends to False. Casting True->1, False->0 (both >= 0)
            # preserves exact equality semantics for both valid & pad positions
            # with zero host syncs. uint8 sequence_id is also promoted to int32
            # so downstream dispatch never confuses it with KEY_MASK_U8.
            sid_eff = sequence_id.to(device=x.device, dtype=torch.int32)
        else:
            sid_eff = sequence_id
    else:
        sid_eff = None
    if attention_mask is None:
        return True, sid_eff
    if not isinstance(attention_mask, torch.Tensor) or (_autograd_active(torch) and attention_mask.requires_grad):
        return False, None

    if attention_mask.ndim == 4:
        # HuggingFace extended additive mask [B, 1, 1, L] (0 = keep, negative = mask).
        if (
            int(attention_mask.shape[0]) != bsz
            or int(attention_mask.shape[1]) != 1
            or int(attention_mask.shape[2]) != 1
            or int(attention_mask.shape[3]) != seq_len
            or not attention_mask.is_floating_point()
        ):
            return False, None
        valid_b = attention_mask[:, 0, 0, :] > -1e-3
    elif attention_mask.ndim == 2:
        if tuple(int(s) for s in attention_mask.shape) != (bsz, seq_len):
            return False, None
        if attention_mask.dtype == torch.bool:
            valid_b = attention_mask
        elif attention_mask.is_floating_point():
            mask_kind = getattr(attention_mask, "_afm_mask_kind", None)
            if mask_kind == "binary":
                valid_b = attention_mask > 0.5
            elif mask_kind == "additive":
                valid_b = attention_mask > -1e-3
            else:
                return False, None
        else:
            valid_b = attention_mask != 0
    else:
        return False, None

    if valid_b.device != x.device:
        valid_b = valid_b.to(device=x.device)
    if sid_eff is not None:
        base_sid = sid_eff.to(device=x.device, dtype=torch.int32)
        neg_one = torch.full_like(base_sid, -1)
        return True, torch.where(valid_b, base_sid, neg_one)
    zeros = torch.zeros((bsz, seq_len), dtype=torch.int32, device=x.device)
    neg_one = torch.full((bsz, seq_len), -1, dtype=torch.int32, device=x.device)
    return True, torch.where(valid_b, zeros, neg_one)


_ESMC_HOOK_DICT_ATTRS = (
    "_forward_pre_hooks",
    "_forward_hooks",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_full_backward_hooks",
    "_full_backward_pre_hooks",
)


def _is_transformers_output_capturing_hook(hook: Any) -> bool:
    """Return True iff *hook* is transformers' lazy ``OutputRecorder`` hook."""
    mod_name = getattr(hook, "__module__", "") or ""
    fn_name = getattr(hook, "__name__", "") or ""
    qual_name = getattr(hook, "__qualname__", "") or ""
    return (
        mod_name == "transformers.utils.output_capturing"
        and fn_name == "output_capturing_hook"
        and "output_capturing_hook" in qual_name
    )


def _get_tf_active_collector() -> Any | None:
    import sys

    oc_mod = sys.modules.get("transformers.utils.output_capturing")
    if oc_mod is None:
        return None
    var = getattr(oc_mod, "_active_collector", None)
    getter = getattr(var, "get", None)
    if not callable(getter):
        return None
    try:
        return getter()
    except Exception:
        return "__error__"


def _tf_output_collector_active() -> bool:
    """Return True when transformers' ``@capture_outputs`` has an active recording task."""
    collected = _get_tf_active_collector()
    if collected is None:
        return False
    if collected == "__error__":
        return True
    if isinstance(collected, Mapping):
        return len(collected) > 0
    return True


def _tf_collector_hidden_states_only() -> bool:
    """Return True when ``_active_collector`` is inactive or records only ``hidden_states``."""
    collected = _get_tf_active_collector()
    if collected is None:
        return True
    if collected == "__error__" or not isinstance(collected, Mapping):
        return False
    if len(collected) == 0:
        return True
    return set(collected.keys()).issubset({"hidden_states"})


def _populate_tf_hidden_states_collector(hidden_states: Sequence[Any] | None) -> bool:
    """Populate transformers 5.x ``_active_collector['hidden_states']`` if active."""
    if hidden_states is None:
        return False
    collected = _get_tf_active_collector()
    if collected is None:
        return True
    if not isinstance(collected, dict) or not set(collected.keys()).issubset({"hidden_states"}):
        return False
    if "hidden_states" not in collected:
        return True
    target = collected["hidden_states"]
    if isinstance(target, list):
        target.clear()
        target.extend(hidden_states)
        return True
    return False


def _esmc_has_live_descendant_hooks(
    inst: Any,
    *,
    allow_inactive_tf_output_hooks: bool = False,
) -> bool:
    """Return True if any child block/attn/norm carries a blocking live PyTorch hook."""
    targets: list[Any] = []
    blocks: list[Any] = []
    enc = getattr(inst, "encoder", None)
    roots = (inst, enc) if enc is not None else (inst,)
    if enc is not None:
        targets.append(enc)
    for root in roots:
        for attr_name in ("blocks", "layers", "layer"):
            seq = getattr(root, attr_name, None)
            if seq is not None:
                try:
                    blocks.extend(seq)
                except TypeError:
                    pass
                if blocks:
                    break
        if blocks:
            break
    targets.extend(blocks)
    for blk in blocks:
        attn = getattr(blk, "attention", None)
        if attn is not None:
            attn_self = getattr(attn, "self", None)
            if attn_self is not None:
                targets.append(attn_self)
        self_attn = getattr(blk, "self_attn", None)
        if self_attn is not None:
            targets.append(self_attn)
    for root in roots:
        for norm_name in ("norm", "emb_layer_norm_after"):
            norm_mod = getattr(root, norm_name, None)
            if norm_mod is not None:
                targets.append(norm_mod)
    for mod in targets:
        d = getattr(mod, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for attr in _ESMC_HOOK_DICT_ATTRS:
            hooks = d.get(attr)
            if not hooks:
                continue
            if attr == "_forward_hooks" and allow_inactive_tf_output_hooks:
                hook_vals = hooks.values() if isinstance(hooks, Mapping) else hooks
                if all(_is_transformers_output_capturing_hook(h) for h in hook_vals):
                    continue
            return True
    return False


def _is_default_rope_position_embeddings(
    pos_emb: Any,
    bsz: int,
    seq_len: int,
    head_dim: int,
    rope_base: float,
    device: Any,
) -> bool:
    """Verify HF transformers 5.x ``position_embeddings=(cos, sin)`` matches default arange(L) RoPE."""
    import torch

    if pos_emb is None:
        return True
    if not (isinstance(pos_emb, tuple) and len(pos_emb) == 2):
        return False
    cos, sin = pos_emb
    if not (isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)):
        return False
    if cos.device != device or sin.device != device:
        return False
    if _autograd_active(torch) and (cos.requires_grad or sin.requires_grad):
        return False
    if cos.shape != sin.shape or cos.ndim != 3:
        return False
    if int(cos.shape[0]) not in (1, bsz) or int(cos.shape[1]) != seq_len or int(cos.shape[2]) != head_dim:
        return False
    if cos.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    inv_freq = 1.0 / (
        float(rope_base) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim))
    )
    pos = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(0)
    freqs = pos[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    ref_cos = emb.cos().to(dtype=cos.dtype)
    ref_sin = emb.sin().to(dtype=sin.dtype)
    if int(cos.shape[0]) == bsz:
        ref_cos = ref_cos.expand(bsz, -1, -1)
        ref_sin = ref_sin.expand(bsz, -1, -1)
    tol = 1e-2 if cos.dtype in (torch.bfloat16, torch.float16) else 1e-4
    return bool(
        torch.allclose(cos.detach(), ref_cos, atol=tol, rtol=tol)
        and torch.allclose(sin.detach(), ref_sin, atol=tol, rtol=tol)
    )


@dataclass
class _FallbackBaseModelOutput:
    last_hidden_state: Any
    hidden_states: tuple[Any, ...] | None = None

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return getattr(self, key)
        if key == 0:
            return self.last_hidden_state
        if key == 1 and self.hidden_states is not None:
            return self.hidden_states
        raise IndexError(key)


@dataclass
class _FallbackBaseModelOutputWithPooling:
    last_hidden_state: Any
    pooler_output: Any = None
    hidden_states: tuple[Any, ...] | None = None

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return getattr(self, key)
        if key == 0:
            return self.last_hidden_state
        if key == 1:
            return self.pooler_output
        if key == 2 and self.hidden_states is not None:
            return self.hidden_states
        raise IndexError(key)


def _format_esmc_return(
    style: str,
    x_normed: Any,
    x_unnormed: Any,
    all_hidden: Sequence[Any] | None,
    out_dtype: Any,
    layers_to_collect: Any,
    *,
    n_layers: int | None = None,
) -> Any:
    def _cast_list(items: Sequence[Any] | None, start: int) -> list[Any]:
        if layers_to_collect is not None:
            wanted = {int(i) for i in layers_to_collect}
            eff_n = int(n_layers) if n_layers is not None else (max(0, len(items) - 1) if items is not None else -1)
            out: list[Any] = []
            if items is not None and eff_n > 0:
                max_raw = min(eff_n, len(items))
                for i in range(max_raw):
                    if i in wanted:
                        h = items[i]
                        out.append(h if h.dtype == out_dtype else h.to(dtype=out_dtype))
            if eff_n >= 0 and eff_n in wanted:
                out.append(x_normed)
            return out
        if items is None:
            return []
        return [h if h.dtype == out_dtype else h.to(dtype=out_dtype) for h in items[start:]]

    if style == "quad":
        return x_normed, x_unnormed, tuple(_cast_list(all_hidden, 1)), None
    if style == "triple":
        return x_normed, x_unnormed, _cast_list(all_hidden, 1)
    if style == "pair":
        return x_normed, _cast_list(all_hidden, 0)
    return x_normed


def _call_prefix_block(
    blk: Any,
    x: Any,
    orig_kwargs: Mapping[str, Any],
    *,
    merged_sid: Any | None = None,
) -> Any | None:
    """Invoke an ESM3 geometric prefix block mirroring upstream ``TransformerStack`` ABI.

    Translates ``affine`` -> ``frames`` and ``affine_mask`` -> ``frames_mask``,
    defaults ``chain_id`` when required by the geometric block signature, and
    propagates merged ``sequence_id`` if the block does not accept ``attention_mask``.
    """
    import inspect
    import torch

    raw = dict(orig_kwargs)
    sig = None
    try:
        sig = inspect.signature(blk.forward)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if merged_sid is not None and "attention_mask" not in params and "sequence_id" in params:
            if "sequence_id" not in raw or orig_kwargs.get("attention_mask") is not None:
                raw["sequence_id"] = merged_sid
        if "frames" in params and "frames" not in raw and "affine" in raw:
            raw["frames"] = raw["affine"]
        if "frames_mask" in params and "frames_mask" not in raw and "affine_mask" in raw:
            raw["frames_mask"] = raw["affine_mask"]
        for opt_param in ("sequence_id", "frames", "frames_mask"):
            if (
                opt_param in params
                and opt_param not in raw
                and params[opt_param].default is inspect.Parameter.empty
            ):
                raw[opt_param] = None
        if "chain_id" in params and raw.get("chain_id") is None:
            cid_param = params["chain_id"]
            if (
                cid_param.default is inspect.Parameter.empty
                or raw.get("frames") is not None
                or raw.get("affine") is not None
            ):
                raw["chain_id"] = torch.zeros(
                    (int(x.shape[0]), int(x.shape[1])),
                    dtype=torch.int64,
                    device=x.device,
                )
        if has_varkw:
            kw = raw
        else:
            kw = {k: v for k, v in raw.items() if k in params}
        out = blk(x, **kw)
    else:
        if "frames" not in raw and "affine" in raw:
            raw["frames"] = raw.pop("affine")
        if "frames_mask" not in raw and "affine_mask" in raw:
            raw["frames_mask"] = raw.pop("affine_mask")
        out = blk(x, **raw)
    if isinstance(out, tuple) and len(out) > 0:
        out = out[0]
    return out


def _esmc_rope_seqlen_offset_supported(device: Any) -> bool:
    """Return True iff the active bridge supports ``AFM_ESMC_CAP_ROPE_SEQLEN_OFFSET``."""
    if getattr(device, "type", None) != "cuda":
        return True
    from ariax_formers.torch.build import get_loaded_torch_ext, load_torch_ext

    ext = get_loaded_torch_ext()
    if ext is None:
        cache_key = _native_build_cache_key(device)
        with _STATE_LOCK:
            unavailable = cache_key in _NATIVE_BUILD_UNAVAILABLE_KEYS
        if not unavailable:
            try:
                ext = load_torch_ext(allow_build=False)
            except Exception:
                ext = None
    if ext is None:
        return False
    cap_fn = getattr(ext, "afm_torch_esmc_capabilities_v2", None) or getattr(
        ext, "afm_torch_esmc_capabilities", None
    )
    if not callable(cap_fn):
        return False
    try:
        return bool(int(cap_fn()) & (1 << 1))
    except Exception:
        return False


def _esmc_key_mask_u8_supported(device: Any) -> bool:
    """Return True iff the active bridge/ops layer supports ``AFM_ESMC_SEQID_KEY_MASK_U8``."""
    from ariax_formers.torch.ops import EsmcSeqIdKind

    if getattr(EsmcSeqIdKind, "KEY_MASK_U8", None) is None:
        return False
    if getattr(device, "type", None) != "cuda":
        return True
    from ariax_formers.torch.build import get_loaded_torch_ext, load_torch_ext

    ext = get_loaded_torch_ext()
    if ext is None:
        cache_key = _native_build_cache_key(device)
        with _STATE_LOCK:
            unavailable = cache_key in _NATIVE_BUILD_UNAVAILABLE_KEYS
        if not unavailable:
            try:
                ext = load_torch_ext(allow_build=False)
            except Exception:
                ext = None
    if ext is None:
        return False
    cap_fn = getattr(ext, "afm_torch_esmc_capabilities", None) or getattr(
        ext, "afm_esmc_capabilities_v2", None
    )
    if not callable(cap_fn):
        return False
    try:
        return bool(int(cap_fn()) & 1)
    except Exception:
        return False


def _extract_key_mask_u8(
    attention_mask: Any,
    bsz: int,
    seq_len: int,
    device: Any,
) -> tuple[bool, Any | None]:
    """Convert HF ``[B, L]`` int/bool or ``[B, 1, 1, L]`` additive mask to ``uint8[B, L]``.

    100% CUDA-Graph capture safe: performs ZERO host syncs (no ``.item()`` calls).
    Returns ``(ok, key_mask_u8)`` where ``1`` = valid key and ``0`` = masked key.
    """
    import torch

    if attention_mask is None:
        return True, None
    if not isinstance(attention_mask, torch.Tensor) or (
        _autograd_active(torch) and attention_mask.requires_grad
    ):
        return False, None

    if attention_mask.ndim == 4:
        sh = tuple(int(s) for s in attention_mask.shape)
        if sh[0] not in (1, bsz) or sh[1] != 1 or sh[2] != 1 or sh[3] != seq_len:
            return False, None
        m = attention_mask[:, 0, 0, :]
        if m.dtype == torch.bool:
            valid_b = m
        elif m.is_floating_point():
            valid_b = m > -1e-3
        else:
            valid_b = m != 0
    elif attention_mask.ndim == 2:
        sh = tuple(int(s) for s in attention_mask.shape)
        if sh[0] not in (1, bsz) or sh[1] != seq_len:
            return False, None
        if attention_mask.dtype == torch.bool:
            valid_b = attention_mask
        elif attention_mask.is_floating_point():
            mask_kind = getattr(attention_mask, "_afm_mask_kind", None)
            if mask_kind == "binary":
                valid_b = attention_mask > 0.5
            elif mask_kind == "additive":
                valid_b = attention_mask > -1e-3
            else:
                return False, None
        else:
            valid_b = attention_mask != 0
    else:
        return False, None

    if int(valid_b.shape[0]) == 1 and bsz > 1:
        valid_b = valid_b.expand(bsz, seq_len)
    return True, valid_b.to(device=device, dtype=torch.uint8).contiguous()


def _esmc_mps_routing_active(device: Any) -> bool:
    """Return True iff MPS native Metal routing is enabled for *device*."""
    if getattr(device, "type", None) != "mps":
        return False
    try:
        from ariax_formers.core import backends as afm_backends, env as afm_env

        if afm_env.is_disabled():
            return False
        afm_backend = afm_backends.configured_backend()
        if afm_backend in ("cuda", "tpu", "cpu"):
            return False
        mps_opt_in = afm_backend == "metal" or afm_env.mps_enabled()
        return bool(afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in))
    except Exception:
        return False


def _try_run_mps_esmc_stack(
    mod: Any,
    x: Any,
    spec: EsmcStandaloneSpec,
    *,
    key_mask: Any | None = None,
    seq_id: Any | None = None,
    collect_all: bool,
    save_for_bwd: bool,
    combine_weights: Any | None = None,
    combine_apply_softmax: bool = False,
    combine_ln_weight: Any | None = None,
    combine_ln_bias: Any | None = None,
    combine_ln_eps: float = 1e-5,
    combine_post_final_ln: bool = False,
    final_ln_g: Any | None = None,
    final_ln_b: Any | None = None,
    seqlen_offset: int = 0,
) -> tuple[Any, Any | None] | None:
    """Attempt native single-encoder MPS dispatch for ESM-C / ESM2 / ESM3 stacks.

    ``key_mask`` (``uint8`` extracted from ``attention_mask``) and ``seq_id``
    (explicit ``sequence_id`` converted to ``int32`` with range validation) are
    passed as distinct arguments so a ``uint8`` ``sequence_id`` is never
    reinterpreted as ``key_mask_u8``.

    Supports frozen-weight input-gradient execution via
    ``_mps_dispatch.esmc_stack_frozen_bwd_fwd`` when autograd is active,
    ``not mod.training``, ``not collect_all``, no stream combine, and all
    extracted layer/norm parameters are frozen. Returns ``(x_tail, s_combine_or_none)``
    on success, or ``None`` (clean fail-open to upstream PyTorch).
    """
    import torch

    grad_active = bool(_autograd_active(torch) or save_for_bwd)
    if (
        getattr(mod, "training", False)
        or collect_all
        or x.device.type != "mps"
        or x.ndim != 3
        or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or spec.head_dim not in (64, 128)
        or not _esmc_mps_routing_active(x.device)
    ):
        return None
    if key_mask is not None and seq_id is not None:
        return None
    if combine_ln_bias is not None and combine_ln_weight is None:
        return None
    if final_ln_b is not None and final_ln_g is None:
        return None
    c_dim = int(x.shape[-1])
    if combine_ln_weight is not None and (
        not isinstance(combine_ln_weight, torch.Tensor)
        or combine_ln_weight.ndim != 1
        or int(combine_ln_weight.shape[0]) != c_dim
    ):
        return None
    if combine_ln_bias is not None and (
        not isinstance(combine_ln_bias, torch.Tensor)
        or combine_ln_bias.ndim != 1
        or int(combine_ln_bias.shape[0]) != c_dim
    ):
        return None
    use_combine_ln_opt = (combine_ln_weight is not None) or bool(combine_post_final_ln)
    if grad_active:
        if combine_weights is not None or use_combine_ln_opt:
            return None
        if final_ln_g is not None and bool(getattr(final_ln_g, "requires_grad", False)):
            return None
        if final_ln_b is not None and bool(getattr(final_ln_b, "requires_grad", False)):
            return None
    try:
        from ariax_formers.metal import _mps_dispatch

        if use_combine_ln_opt and not _mps_dispatch.esmc_stack_supports_combine_ln():
            return None

        km_u8 = None
        sid_i32 = None
        if key_mask is not None:
            if not isinstance(key_mask, torch.Tensor):
                return None
            if key_mask.numel() > 0:
                if key_mask.dtype != torch.uint8:
                    return None
                km_u8 = key_mask
        elif seq_id is not None:
            if not isinstance(seq_id, torch.Tensor) or seq_id.is_floating_point():
                return None
            if seq_id.numel() > 0:
                if seq_id.dtype == torch.int32:
                    sid_i32 = seq_id
                elif seq_id.dtype in (torch.bool, torch.uint8, torch.int8, torch.int16):
                    sid_i32 = seq_id.to(dtype=torch.int32)
                elif seq_id.dtype == torch.int64:
                    i32_min = int(torch.iinfo(torch.int32).min)
                    i32_max = int(torch.iinfo(torch.int32).max)
                    if int(seq_id.min().item()) < i32_min or int(seq_id.max().item()) > i32_max:
                        return None
                    sid_i32 = seq_id.to(dtype=torch.int32)
                else:
                    return None

        want_w8_params = (not grad_active) and (not use_combine_ln_opt) and _esmc_w8_enabled(
            any_req_grad=False,
            grad_active=grad_active,
        )
        ext_layers = _extract_native_layers(
            mod, spec, materialize=True, preserve_params=want_w8_params
        )
        if ext_layers is None:
            return None
        layers, _tok, _inf, any_req_grad = ext_layers
        if not layers or (grad_active and any_req_grad):
            return None
        rs = float(spec.residue_scaling_factor)
        inv_rs = (1.0 / rs) if rs > 0.0 else 1.0
        for ld in layers:
            ld.setdefault("attn_res_scale", inv_rs)
            ld.setdefault("ffn_res_scale", inv_rs)
        ffn_gelu = spec.kind in ("esm2_hf_model", "esm2_hf", "esm2_fair")
        norm_kind = _mps_dispatch.NORM_NONE if ffn_gelu else _mps_dispatch.NORM_FULL_DIM_LN
        if grad_active and bool(x.requires_grad):
            y_bwd = _mps_dispatch.esmc_stack_frozen_bwd_fwd(
                x,
                layers,
                n_heads=int(spec.n_heads),
                head_dim=int(spec.head_dim),
                key_mask_u8=km_u8,
                seq_id_i32=sid_i32,
                final_ln_g=final_ln_g,
                final_ln_b=final_ln_b,
                norm_kind=norm_kind,
                rope_interleaved=False,
                causal=False,
                ffn_gelu=ffn_gelu,
                rope_base=float(spec.rope_base),
                eps=float(spec.ln_eps),
                seqlen_offset=int(seqlen_offset),
                owner=mod,
            )
            if y_bwd is None:
                return None
            return y_bwd, None
        cw_eff: Any | None = None
        if combine_weights is not None:
            cw_f = combine_weights.to(device=x.device, dtype=torch.float32)
            cw_eff = torch.softmax(cw_f, dim=0) if combine_apply_softmax else cw_f
        if (not grad_active) and (not use_combine_ln_opt) and _esmc_w8_enabled(
            any_req_grad=any_req_grad,
            grad_active=grad_active,
        ):
            w8_fmt = _esmc_w8_format_name()
            if _mps_dispatch.w8_bridge_ready(x.device, w8_fmt):
                w8_res = _mps_dispatch.esmc_stack_w8_fwd(
                    x,
                    layers,
                    n_heads=int(spec.n_heads),
                    head_dim=int(spec.head_dim),
                    key_mask_u8=km_u8,
                    seq_id_i32=sid_i32,
                    norm_kind=norm_kind,
                    rope_interleaved=False,
                    causal=False,
                    ffn_gelu=ffn_gelu,
                    rope_base=float(spec.rope_base),
                    eps=float(spec.ln_eps),
                    seqlen_offset=int(seqlen_offset),
                    s_combine_weights=cw_eff,
                    fmt=w8_fmt,
                    owner=mod,
                )
                if w8_res is not None:
                    return w8_res
        call_kw: dict[str, Any] = {
            "n_heads": int(spec.n_heads),
            "head_dim": int(spec.head_dim),
            "key_mask_u8": km_u8,
            "seq_id_i32": sid_i32,
            "norm_kind": norm_kind,
            "rope_interleaved": False,
            "causal": False,
            "ffn_gelu": ffn_gelu,
            "rope_base": float(spec.rope_base),
            "eps": float(spec.ln_eps),
            "seqlen_offset": int(seqlen_offset),
            "s_combine_weights": cw_eff,
            "owner": mod,
        }
        if final_ln_g is not None:
            call_kw["final_ln_g"] = final_ln_g
            call_kw["final_ln_b"] = final_ln_b
        if use_combine_ln_opt:
            call_kw["combine_ln_g"] = combine_ln_weight
            call_kw["combine_ln_b"] = combine_ln_bias
            call_kw["combine_ln_eps"] = float(combine_ln_eps)
            call_kw["combine_post_final_ln"] = bool(combine_post_final_ln)
        return _mps_dispatch.esmc_stack_fwd(x, layers, **call_kw)
    except Exception:
        return None


def _run_esmc_stack_op(
    x: Any,
    sequence_id: Any | None,
    slab: Any,
    spec: EsmcStandaloneSpec,
    *,
    collect_all: bool,
    save_for_bwd: bool,
    x_out_is_fp32: bool,
    combine_weights: Any | None = None,
    combine_out_is_fp32: bool = True,
    seqlen_offset: int = 0,
) -> tuple[Any, Any]:
    import torch
    from ariax_formers.torch.ops import EsmcSeqIdKind

    off = int(seqlen_offset)
    if sequence_id is not None and sequence_id.numel() > 0:
        if sequence_id.dtype == torch.uint8:
            km_kind = getattr(EsmcSeqIdKind, "KEY_MASK_U8", None)
            if km_kind is None:
                raise RuntimeError("EsmcSeqIdKind.KEY_MASK_U8 unavailable in active torch bridge")
            sid_kind = int(km_kind)
            sid_arg = sequence_id.contiguous()
        elif sequence_id.dtype == torch.int32:
            sid_kind = int(EsmcSeqIdKind.I32)
            sid_arg = sequence_id.contiguous()
        elif sequence_id.dtype == torch.int64:
            sid_kind = int(EsmcSeqIdKind.I64)
            sid_arg = sequence_id.contiguous()
        else:
            sid_kind = int(EsmcSeqIdKind.I32)
            sid_arg = sequence_id.to(dtype=torch.int32).contiguous()
    else:
        sid_kind = int(EsmcSeqIdKind.NONE)
        sid_arg = torch.empty((0,), dtype=torch.int64, device=x.device)
    ws = _get_workspace(x.device)
    if combine_weights is not None and not collect_all and not save_for_bwd:
        from ariax_formers.torch.build import get_loaded_torch_ext

        ext = get_loaded_torch_ext()
        comb_fn = getattr(ext, "afm_torch_esmc_fwd_combine", None) if ext is not None else None
        if callable(comb_fn):
            cw = combine_weights.to(device=x.device, dtype=torch.float32).contiguous()
            if off > 0:
                try:
                    x_out, comb_out = comb_fn(
                        x,
                        sid_arg,
                        slab,
                        ws,
                        cw,
                        int(spec.n_native_layers),
                        int(spec.n_heads),
                        int(spec.ff_hidden),
                        0,
                        sid_kind,
                        float(spec.residue_scaling_factor),
                        float(spec.rope_base),
                        float(spec.ln_eps),
                        bool(spec.attn_ln_has_bias),
                        bool(spec.ffn_ln_has_bias),
                        bool(x_out_is_fp32),
                        bool(combine_out_is_fp32),
                        int(spec.op_flags),
                        0,
                        seqlen_offset=off,
                    )
                    return x_out, comb_out
                except TypeError:
                    pass  # Older bridge signature without seqlen_offset: fall through to esmc_fwd.
            else:
                x_out, comb_out = comb_fn(
                    x,
                    sid_arg,
                    slab,
                    ws,
                    cw,
                    int(spec.n_native_layers),
                    int(spec.n_heads),
                    int(spec.ff_hidden),
                    0,
                    sid_kind,
                    float(spec.residue_scaling_factor),
                    float(spec.rope_base),
                    float(spec.ln_eps),
                    bool(spec.attn_ln_has_bias),
                    bool(spec.ffn_ln_has_bias),
                    bool(x_out_is_fp32),
                    bool(combine_out_is_fp32),
                    int(spec.op_flags),
                    0,
                )
                return x_out, comb_out
        # Honest fallback when Track W16-I hasn't wired afm_torch_esmc_fwd_combine yet.
        x_out, all_h, _tape = torch.ops.ariax_formers.esmc_fwd(
            x,
            sid_arg,
            slab,
            ws,
            int(spec.n_native_layers),
            int(spec.n_heads),
            int(spec.ff_hidden),
            0,
            sid_kind,
            True,
            False,
            float(spec.residue_scaling_factor),
            float(spec.rope_base),
            float(spec.ln_eps),
            bool(spec.attn_ln_has_bias),
            bool(spec.ffn_ln_has_bias),
            bool(x_out_is_fp32),
            int(spec.op_flags),
            0,
            off,
        )
        cw = combine_weights.to(device=all_h.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
        comb_out = (all_h.float() * cw).sum(dim=0)
        if not combine_out_is_fp32:
            comb_out = comb_out.to(dtype=x.dtype)
        return x_out, comb_out
    x_out, all_h, _tape = torch.ops.ariax_formers.esmc_fwd(
        x,
        sid_arg,
        slab,
        ws,
        int(spec.n_native_layers),
        int(spec.n_heads),
        int(spec.ff_hidden),
        0,
        sid_kind,
        bool(collect_all),
        bool(save_for_bwd),
        float(spec.residue_scaling_factor),
        float(spec.rope_base),
        float(spec.ln_eps),
        bool(spec.attn_ln_has_bias),
        bool(spec.ffn_ln_has_bias),
        bool(x_out_is_fp32),
        int(spec.op_flags),
        0,
        off,
    )
    return x_out, all_h


def _is_unmasked_hf_attention_mask(
    attention_mask: Any,
    bsz: int,
    seq_len: int,
) -> bool:
    """Return True iff HF ESM2 *attention_mask* has zero masked positions.

    Upstream HF ``EsmSelfAttention`` masks **keys only**, whereas the native
    C-ABI ``sequence_id`` path performs symmetric query+key isolation. On any
    padded batch (or during CUDA graph capture), fail open to preserve exact
    upstream key-only semantics.
    """
    import torch

    if attention_mask is None:
        return True
    if not isinstance(attention_mask, torch.Tensor) or (_autograd_active(torch) and attention_mask.requires_grad):
        return False
    if attention_mask.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    if attention_mask.ndim == 2 and tuple(int(s) for s in attention_mask.shape) == (bsz, seq_len):
        if attention_mask.dtype == torch.bool:
            return bool(attention_mask.all().item())
        return bool((attention_mask == 1).all().item())
    if attention_mask.ndim == 4 and tuple(int(s) for s in attention_mask.shape) == (bsz, 1, 1, seq_len):
        m = attention_mask[:, 0, 0, :]
        if m.dtype == torch.bool:
            return bool(m.all().item())
        if m.is_floating_point():
            return bool((m == 0).all().item())
    return False


def _hf_esm2_skips_embeddings_on_inputs_embeds(orig_attr: Any) -> bool:
    tf_mod = sys.modules.get("transformers")
    tf_ver = getattr(tf_mod, "__version__", None) if tf_mod is not None else None
    if not tf_ver:
        try:
            import importlib.metadata

            tf_ver = importlib.metadata.version("transformers")
        except Exception:
            tf_ver = None
    if isinstance(tf_ver, str):
        head = tf_ver.split(".", 1)[0].strip()
        if head.isdigit() and int(head) >= 5:
            return True
    target = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr
    try:
        src = inspect.getsource(target)
    except (OSError, TypeError):
        return False
    norm = "".join(src.split())
    return ("ifinputs_embedsisNone:" in norm) or ("ifinputs_embedsisnotNone:" in norm)


def _call_orig_unbound_or_attr(orig_attr: Any, inst: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    _ensure_esmc_staged_reloaded(inst)
    if isinstance(orig_attr, (classmethod, staticmethod)):
        return orig_attr.__get__(inst, type(inst))(*args, **kwargs)
    return orig_attr(inst, *args, **kwargs)


def _bind_target_for_contract(orig_attr: Any) -> tuple[Any, bool]:
    """Return ``(fn, expects_self)`` for ``CallContract.bind_strict``."""
    if isinstance(orig_attr, (classmethod, staticmethod)):
        return orig_attr.__func__, isinstance(orig_attr, classmethod)
    return orig_attr, True


def _resolve_esmc_patch_target(mod: Any) -> Any | None:
    """Resolve an ESMC stack target from the module itself, ``ESMCModel``, or ``ESMCForMaskedLM``."""
    import torch.nn as nn

    t1 = getattr(mod, "transformer", None)
    t2 = getattr(getattr(mod, "esmc", None), "transformer", None)
    for cand in (mod, t1, t2):
        if cand is None or not isinstance(cand, nn.Module):
            continue
        if cand in _ORIGINAL_INST_FORWARDS or detect_esmc_module(cand) is not None:
            return cand
    return None


_WRAPPER_ROPE_OFFSET_LOCAL = threading.local()
_TARGET_SEQ_OFFSET_WRAPPERS: weakref.WeakKeyDictionary[Any, weakref.WeakSet[Any]] = (
    weakref.WeakKeyDictionary()
)
_FALLBACK_ROTARY_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = (
    weakref.WeakKeyDictionary()
)


def _get_fallback_rotary_lock(mod: Any, *, create: bool = True) -> threading.RLock | None:
    with _STATE_LOCK:
        lock = _FALLBACK_ROTARY_LOCKS.get(mod)
        if lock is None and create:
            lock = threading.RLock()
            _FALLBACK_ROTARY_LOCKS[mod] = lock
        return lock


def _orig_declares_seqlen_offset(orig_attr: Any) -> bool:
    try:
        params = inspect.signature(orig_attr).parameters
    except (TypeError, ValueError):
        return False
    return "seqlen_offset" in params


def _orig_accepts_seqlen_offset_kwarg(orig_attr: Any) -> bool:
    try:
        params = inspect.signature(orig_attr).parameters
    except (TypeError, ValueError):
        return False
    return "seqlen_offset" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _signature_with_seqlen_offset(orig_attr: Any, *, drop_self: bool) -> inspect.Signature | None:
    try:
        sig = inspect.signature(orig_attr)
    except (TypeError, ValueError):
        return None
    params = list(sig.parameters.values())
    if (
        drop_self
        and params
        and params[0].kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ):
        params = params[1:]
    if any(p.name == "seqlen_offset" for p in params):
        return sig.replace(parameters=params)
    kw_param = inspect.Parameter("seqlen_offset", inspect.Parameter.KEYWORD_ONLY, default=0)
    if params and params[-1].kind == inspect.Parameter.VAR_KEYWORD:
        params.insert(len(params) - 1, kw_param)
    else:
        params.append(kw_param)
    return sig.replace(parameters=params)


def _push_wrapper_seqlen_offset(target: Any, offset: int) -> None:
    stack = getattr(_WRAPPER_ROPE_OFFSET_LOCAL, "stack", None)
    if stack is None:
        stack = []
        _WRAPPER_ROPE_OFFSET_LOCAL.stack = stack
    stack.append((id(target), offset))


def _pop_wrapper_seqlen_offset() -> None:
    stack = getattr(_WRAPPER_ROPE_OFFSET_LOCAL, "stack", None)
    if stack:
        stack.pop()


def _active_wrapper_seqlen_offset(target: Any) -> int | None:
    stack = getattr(_WRAPPER_ROPE_OFFSET_LOCAL, "stack", None)
    if not stack:
        return None
    tid = id(target)
    for k, off in reversed(stack):
        if k == tid:
            return off
    return None


@contextlib.contextmanager
def _fallback_rotary_seqlen_offset(mod: Any, offset: int) -> Any:
    if offset == 0:
        yield
        return
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError(f"seqlen_offset must be an int, got {offset!r}")
    if offset < 0:
        raise ValueError(f"seqlen_offset must be >= 0, got {offset!r}")
    rotary_mods: list[tuple[Any, Any]] = []
    if hasattr(mod, "modules"):
        for sub in mod.modules():
            if "rotary" in type(sub).__name__.lower():
                fwd = getattr(sub, "forward", None)
                if fwd is not None and _orig_accepts_seqlen_offset_kwarg(fwd):
                    rotary_mods.append((sub, fwd))
    if not rotary_mods:
        raise TypeError(
            f"{type(mod).__name__}.forward fallback does not support non-zero seqlen_offset={offset}"
        )
    saved: list[tuple[Any, bool, Any]] = []
    try:
        for sub, orig_fwd in rotary_mods:
            had_dict = "forward" in getattr(sub, "__dict__", {})
            prev_attr = sub.__dict__.get("forward") if had_dict else None

            def _make_rot(fn: Any, off: int) -> Any:
                def _rot_fwd(q: Any, k: Any, seqlen_offset: int = 0) -> Any:
                    return fn(q, k, seqlen_offset=seqlen_offset + off)

                return _rot_fwd

            sub.forward = _make_rot(orig_fwd, offset)
            saved.append((sub, had_dict, prev_attr))
        yield
    finally:
        for sub, had_dict, prev_attr in reversed(saved):
            if had_dict:
                sub.__dict__["forward"] = prev_attr
            else:
                sub.__dict__.pop("forward", None)


def _install_wrapper_seqlen_offset(wrapper: Any, target: Any) -> None:
    """Expose keyword-only ``seqlen_offset: int = 0`` on outer ESMC wrappers (e.g. ``ESMCModel``)."""
    import torch.nn as nn

    if not isinstance(wrapper, nn.Module) or wrapper is target:
        return
    if is_instance_method_patched(wrapper, "forward"):
        return
    if _orig_declares_seqlen_offset(getattr(wrapper, "forward", None)):
        return

    try:
        wrapper_dict = object.__getattribute__(wrapper, "__dict__")
    except AttributeError:
        wrapper_dict = None
    has_inst_fwd = isinstance(wrapper_dict, dict) and "forward" in wrapper_dict
    raw_inst_fwd = wrapper_dict["forward"] if has_inst_fwd else None
    is_plain_inst_attr = (
        has_inst_fwd
        and not isinstance(raw_inst_fwd, (classmethod, staticmethod))
        and not (isinstance(raw_inst_fwd, types.MethodType) and raw_inst_fwd.__self__ is wrapper)
    )

    def _make_wrapper_fwd(orig_attr: Any) -> Any:
        _bind_fn, wants_self = _bind_target_for_contract(orig_attr)

        def _invoke_orig(self: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
            if is_plain_inst_attr:
                _ensure_esmc_staged_reloaded(self)
                return orig_attr(*args, **kwargs)
            return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

        def _wrapped_outer(self: Any, *args: Any, **kwargs: Any) -> Any:
            raw_off = kwargs.pop("seqlen_offset", 0)
            if raw_off is None:
                return _invoke_orig(self, args, kwargs)
            if isinstance(raw_off, bool) or not isinstance(raw_off, int):
                raise TypeError(f"seqlen_offset must be an int, got {raw_off!r}")
            if raw_off < 0:
                raise ValueError(f"seqlen_offset must be >= 0, got {raw_off!r}")
            if raw_off == 0:
                return _invoke_orig(self, args, kwargs)
            _push_wrapper_seqlen_offset(target, raw_off)
            try:
                return _invoke_orig(self, args, kwargs)
            finally:
                _pop_wrapper_seqlen_offset()

        sig = _signature_with_seqlen_offset(
            orig_attr, drop_self=(wants_self and not is_plain_inst_attr)
        )
        if sig is not None:
            _wrapped_outer.__signature__ = sig  # type: ignore[attr-defined]
        return _wrapped_outer

    if patch_instance_method(wrapper, "forward", _make_wrapper_fwd, owner_plugin="esmc", strict=False):
        with _STATE_LOCK:
            wset = _TARGET_SEQ_OFFSET_WRAPPERS.get(target)
            if wset is None:
                wset = weakref.WeakSet()
                _TARGET_SEQ_OFFSET_WRAPPERS[target] = wset
            wset.add(wrapper)


def _install_esmc_outer_wrappers(orig_mod: Any, target: Any) -> None:
    if orig_mod is target:
        return
    if getattr(orig_mod, "transformer", None) is target:
        _install_wrapper_seqlen_offset(orig_mod, target)
    else:
        esmc_inner = getattr(orig_mod, "esmc", None)
        if esmc_inner is not None and getattr(esmc_inner, "transformer", None) is target:
            _install_wrapper_seqlen_offset(esmc_inner, target)
            _install_wrapper_seqlen_offset(orig_mod, target)


def patch_module(
    mod: Any,
    *,
    strict: bool = False,
) -> PatchResult:
    """Attach a reversible zero-patch wrapper onto an ESMC, ESM3, or ESM2/SaProt module."""
    import torch
    import torch.nn as nn

    orig_mod = mod
    target = _resolve_esmc_patch_target(mod)
    if target is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match ESMC/ESM3/ESM2 structural signature")
        return PatchResult("esmc", active=False, reason="structural_signature_mismatch")
    mod = target
    if mod in _ORIGINAL_INST_FORWARDS:
        if is_instance_method_patched(mod, "forward", owner_plugin="esmc"):
            spec_existing = _PATCHED_SPECS.get(mod)
            if spec_existing is None:
                spec_existing = detect_esmc_module(mod)
                if spec_existing is not None:
                    _PATCHED_SPECS[mod] = spec_existing
            if spec_existing is not None and spec_existing.kind == "esmc":
                _install_esmc_outer_wrappers(orig_mod, mod)
            return PatchResult("esmc", active=True, reason="already_patched", patched_symbols=(f"{type(mod).__name__}.forward",))
        _ORIGINAL_INST_FORWARDS.pop(mod, None)
        _PATCHED_SPECS.pop(mod, None)
    spec = detect_esmc_module(mod)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match ESMC/ESM3/ESM2 structural signature")
        return PatchResult("esmc", active=False, reason="structural_signature_mismatch")

    _ORIGINAL_INST_FORWARDS[mod] = _capture_orig_forward(mod)
    _PATCHED_SPECS[mod] = spec

    if spec.kind in ("esmc", "esm3_partial"):
        contract = _ESM3_PARTIAL_CONTRACT if spec.kind == "esm3_partial" else _ESMC_CONTRACT

        def _make_esmc_wrapper(orig_attr: Any) -> Any:
            bind_fn, wants_self = _bind_target_for_contract(orig_attr)
            orig_declares_seqlen = _orig_declares_seqlen_offset(bind_fn)
            orig_accepts_seqlen = _orig_accepts_seqlen_offset_kwarg(bind_fn)

            def _wrapped_esmc(self: Any, *args: Any, **kwargs: Any) -> Any:
                orig_kwargs = kwargs
                explicit_off: Any = None
                orig_kw_off: Any = kwargs.get("seqlen_offset") if spec.kind == "esmc" else None
                if spec.kind == "esmc" and not orig_declares_seqlen and "seqlen_offset" in kwargs:
                    orig_kwargs = dict(kwargs)
                    explicit_off = orig_kwargs.pop("seqlen_offset")
                wrapper_off = _active_wrapper_seqlen_offset(self) if spec.kind == "esmc" else None
                if explicit_off is not None:
                    fallback_off = explicit_off
                elif orig_kw_off is not None and orig_kw_off != 0:
                    fallback_off = orig_kw_off
                elif wrapper_off is not None:
                    fallback_off = wrapper_off
                else:
                    fallback_off = 0 if orig_kw_off is None else orig_kw_off

                def _call_orig_esmc() -> Any:
                    if orig_accepts_seqlen:
                        if fallback_off != 0 and (
                            explicit_off is not None
                            or (
                                wrapper_off is not None
                                and (orig_kw_off is None or (orig_kw_off == 0 and not isinstance(orig_kw_off, bool)))
                            )
                        ):
                            if isinstance(fallback_off, bool) or not isinstance(fallback_off, int):
                                raise TypeError(f"seqlen_offset must be an int, got {fallback_off!r}")
                            if fallback_off < 0:
                                raise ValueError(f"seqlen_offset must be >= 0, got {fallback_off!r}")
                            call_kwargs = dict(orig_kwargs)
                            call_kwargs["seqlen_offset"] = fallback_off
                            return _call_orig_unbound_or_attr(orig_attr, self, args, call_kwargs)
                        return _call_orig_unbound_or_attr(orig_attr, self, args, orig_kwargs)
                    fb_lock = _get_fallback_rotary_lock(self)
                    with (fb_lock if fb_lock is not None else contextlib.nullcontext()):
                        if fallback_off != 0:
                            with _fallback_rotary_seqlen_offset(self, fallback_off):
                                return _call_orig_unbound_or_attr(orig_attr, self, args, orig_kwargs)
                        return _call_orig_unbound_or_attr(orig_attr, self, args, orig_kwargs)

                if not native_trunk_enabled() or self.training:
                    return _call_orig_esmc()
                bound = bind_strict(
                    bind_fn,
                    self if wants_self else None,
                    args,
                    orig_kwargs,
                    contract=contract,
                )
                if bound is None:
                    record_decline("esmc", spec.kind, "contract_mismatch")
                    return _call_orig_esmc()
                ohs_val = bound.values.get("output_hidden_states")
                out_attn_val = bool(bound.noop_values.get("output_attentions", False))
                allow_tf_hooks = (not out_attn_val) and _tf_collector_hidden_states_only()
                if _esmc_has_live_descendant_hooks(self, allow_inactive_tf_output_hooks=allow_tf_hooks):
                    record_decline("esmc", spec.kind, "descendant_hook")
                    return _call_orig_esmc()
                x = bound.values.get("x")
                sequence_id = bound.values.get("sequence_id")
                attention_mask = bound.values.get("attention_mask")
                if not isinstance(x, torch.Tensor) or x.ndim != 3:
                    return _call_orig_esmc()
                if int(x.shape[-1]) != spec.d_model:
                    return _call_orig_esmc()
                if x.is_cuda and x.dtype not in (torch.bfloat16, torch.float32):
                    record_decline("esmc", spec.kind, f"unsupported_dtype:{x.dtype}")
                    return _call_orig_esmc()
                if x.is_cuda and spec.head_dim != 64:
                    record_decline("esmc", spec.kind, f"unsupported_head_dim:{spec.head_dim}")
                    return _call_orig_esmc()

                bound_off = bound.values.get("seqlen_offset")
                if explicit_off is not None:
                    seqlen_offset_raw = explicit_off
                elif bound_off is not None and bound_off != 0:
                    seqlen_offset_raw = bound_off
                elif wrapper_off is not None:
                    seqlen_offset_raw = wrapper_off
                else:
                    seqlen_offset_raw = bound_off
                if (
                    wrapper_off is not None
                    and explicit_off is not None
                    and explicit_off != wrapper_off
                ):
                    record_decline("esmc", spec.kind, "invalid_seqlen_offset")
                    return _call_orig_esmc()
                if seqlen_offset_raw is None:
                    seqlen_offset = 0
                elif (
                    isinstance(seqlen_offset_raw, bool)
                    or not isinstance(seqlen_offset_raw, int)
                    or seqlen_offset_raw < 0
                    or seqlen_offset_raw > (1 << 23)
                    or (seqlen_offset_raw + int(x.shape[1])) > (1 << 23)
                ):
                    record_decline("esmc", spec.kind, "invalid_seqlen_offset")
                    return _call_orig_esmc()
                else:
                    seqlen_offset = seqlen_offset_raw
                if x.is_cuda and seqlen_offset > 0 and not _esmc_rope_seqlen_offset_supported(x.device):
                    record_decline("esmc", spec.kind, "rope_seqlen_offset_unsupported")
                    return _call_orig_esmc()

                used_key_mask = (
                    spec.is_hf_esmc
                    and sequence_id is None
                    and attention_mask is not None
                    and _esmc_key_mask_u8_supported(x.device)
                )
                if used_key_mask:
                    ok_mask, merged_sid = _extract_key_mask_u8(
                        attention_mask, int(x.shape[0]), int(x.shape[1]), x.device
                    )
                else:
                    ok_mask, merged_sid = _merge_attention_mask_to_seq_id(x, sequence_id, attention_mask)
                if not ok_mask:
                    record_decline("esmc", spec.kind, "unsupported_attention_mask")
                    return _call_orig_esmc()

                if x.device.type == "mps":
                    grad_active_mps = _autograd_active(torch)
                    combine_req_m = (
                        _resolve_esmc_combine_request(self)
                        if (not grad_active_mps and spec.kind == "esmc")
                        else None
                    )
                    used_stream_combine_m = combine_req_m is not None
                    if used_stream_combine_m:
                        if (
                            spec.return_style == "tensor"
                            or not isinstance(combine_req_m["weights"], torch.Tensor)
                            or (
                                combine_req_m["ln_bias"] is not None
                                and combine_req_m["ln_weight"] is None
                            )
                        ):
                            record_decline("esmc", spec.kind, "mps_unsupported")
                            return _call_orig_esmc()
                    layers_to_collect_raw = bound.values.get("layers_to_collect")
                    layers_to_collect_mps: Any = (
                        {int(i) for i in layers_to_collect_raw}
                        if layers_to_collect_raw is not None
                        else None
                    )
                    explicit_ohs_mps = "output_hidden_states" in bound.explicit_names
                    output_hidden_states_mps = bool(ohs_val) if ohs_val is not None else False
                    if used_stream_combine_m:
                        collect_all_mps = False
                    elif layers_to_collect_mps is not None:
                        collect_all_mps = any(0 <= i < spec.n_total_layers for i in layers_to_collect_mps)
                    elif output_hidden_states_mps:
                        collect_all_mps = True
                    elif explicit_ohs_mps:
                        collect_all_mps = False
                    elif spec.is_hf_esmc:
                        collect_all_mps = False
                        layers_to_collect_mps = ()
                    else:
                        collect_all_mps = spec.return_style in ("quad", "triple", "pair")
                    if grad_active_mps and (used_stream_combine_m or collect_all_mps):
                        return _call_orig_esmc()
                    verify_op_m = f"{spec.kind}_combine" if used_stream_combine_m else spec.kind
                    if is_verify_declined("esmc", verify_op_m, self):
                        record_decline("esmc", spec.kind, "verify_mismatch_cached")
                        return _call_orig_esmc()
                    if spec.kind == "esm3_partial" and grad_active_mps and x.requires_grad:
                        blocks_chk_mps = getattr(self, "blocks", None) or getattr(self, "layers", None)
                        for pblk in blocks_chk_mps[: spec.prefix_blocks]:
                            if any(bool(p.requires_grad) for p in pblk.parameters()):
                                return _call_orig_esmc()
                    x_cur_mps = x
                    if spec.kind == "esm3_partial" and not collect_all_mps:
                        blocks_mps = getattr(self, "blocks", None) or getattr(self, "layers", None)
                        blk_kw_mps = {
                            k: v
                            for k, v in bound.values.items()
                            if k in ("sequence_id", "affine", "affine_mask", "frames", "frames_mask", "chain_id", "attention_mask")
                            and v is not None
                        }
                        for pblk in blocks_mps[: spec.prefix_blocks]:
                            x_cur_mps = _call_prefix_block(
                                pblk,
                                x_cur_mps,
                                blk_kw_mps,
                                merged_sid=None if used_key_mask else merged_sid,
                            )
                            if not isinstance(x_cur_mps, torch.Tensor):
                                return _call_orig_esmc()
                    norm_mod_m = getattr(self, "norm", None)
                    if (
                        grad_active_mps
                        and spec.has_final_norm
                        and isinstance(norm_mod_m, nn.Module)
                        and any(bool(p.requires_grad) for p in norm_mod_m.parameters())
                    ):
                        record_decline("esmc", spec.kind, "mps_trainable_final_norm")
                        return _call_orig_esmc()
                    has_final_norm_mod_m = (
                        isinstance(norm_mod_m, nn.Module)
                        and spec.has_final_norm
                        and isinstance(getattr(norm_mod_m, "weight", None), torch.Tensor)
                    )
                    comb_post_final_ln_m = bool(
                        used_stream_combine_m and combine_req_m["post_final_ln"]
                    )
                    if comb_post_final_ln_m and spec.has_final_norm and not has_final_norm_mod_m:
                        record_decline("esmc", spec.kind, "mps_unsupported")
                        return _call_orig_esmc()
                    needs_unnormed_m = spec.return_style in ("quad", "triple")
                    fuse_final_ln_m = bool(
                        comb_post_final_ln_m
                        and spec.has_final_norm
                        and not needs_unnormed_m
                        and _can_fuse_esmc_final_ln(norm_mod_m, spec)
                    )
                    defer_final_ln_comb_m = bool(
                        comb_post_final_ln_m and spec.has_final_norm and not fuse_final_ln_m
                    )
                    w_last_m: Any | None = None
                    mps_kw: dict[str, Any] = {
                        "key_mask": merged_sid if used_key_mask else None,
                        "seq_id": None if used_key_mask else merged_sid,
                        "collect_all": collect_all_mps,
                        "save_for_bwd": bool(grad_active_mps and x_cur_mps.requires_grad),
                        "seqlen_offset": seqlen_offset,
                    }
                    if used_stream_combine_m:
                        if defer_final_ln_comb_m:
                            cw_f_m = _to_fp32_on_ref_device(combine_req_m["weights"], x_cur_mps)
                            eff_cw_m = (
                                torch.softmax(cw_f_m, dim=0)
                                if combine_req_m["apply_softmax"]
                                else cw_f_m.clone()
                            )
                            if eff_cw_m.ndim != 1 or int(eff_cw_m.shape[0]) != spec.n_native_layers + 1:
                                record_decline("esmc", spec.kind, "mps_unsupported")
                                return _call_orig_esmc()
                            w_last_m = eff_cw_m[-1]
                            eff_cw_metal_m = eff_cw_m.clone()
                            eff_cw_metal_m[-1] = 0.0
                            mps_kw["combine_weights"] = eff_cw_metal_m
                            mps_kw["combine_apply_softmax"] = False
                            if combine_req_m["ln_weight"] is not None:
                                mps_kw["combine_ln_weight"] = combine_req_m["ln_weight"]
                                mps_kw["combine_ln_bias"] = combine_req_m["ln_bias"]
                                mps_kw["combine_ln_eps"] = combine_req_m["ln_eps"]
                                mps_kw["combine_post_final_ln"] = False
                        else:
                            mps_kw["combine_weights"] = combine_req_m["weights"]
                            mps_kw["combine_apply_softmax"] = combine_req_m["apply_softmax"]
                            if combine_req_m["ln_weight"] is not None or fuse_final_ln_m:
                                mps_kw["combine_ln_weight"] = combine_req_m["ln_weight"]
                                mps_kw["combine_ln_bias"] = combine_req_m["ln_bias"]
                                mps_kw["combine_ln_eps"] = combine_req_m["ln_eps"]
                                mps_kw["combine_post_final_ln"] = fuse_final_ln_m
                            if fuse_final_ln_m:
                                mps_kw["final_ln_g"] = norm_mod_m.weight
                                mps_kw["final_ln_b"] = getattr(norm_mod_m, "bias", None)
                    mps_res = _try_run_mps_esmc_stack(
                        self,
                        x_cur_mps,
                        spec,
                        **mps_kw,
                    )
                    if mps_res is None:
                        record_decline("esmc", spec.kind, "mps_unsupported")
                        return _call_orig_esmc()
                    x_tail_m, s_comb_m = mps_res
                    if used_stream_combine_m and s_comb_m is None:
                        record_decline("esmc", spec.kind, "mps_unsupported")
                        return _call_orig_esmc()
                    out_dtype_m = x.dtype
                    if fuse_final_ln_m:
                        x_normed_m = x_tail_m.to(dtype=out_dtype_m)
                        x_unnormed_m = x_normed_m
                    elif isinstance(norm_mod_m, nn.Module) and spec.has_final_norm:
                        norm_w_dt = getattr(getattr(norm_mod_m, "weight", None), "dtype", None)
                        x_for_nm = x_tail_m if (norm_w_dt is None or x_tail_m.dtype == norm_w_dt) else x_tail_m.to(dtype=norm_w_dt)
                        x_normed_raw_m = norm_mod_m(x_for_nm)
                        x_normed_m = x_normed_raw_m.to(dtype=out_dtype_m)
                        x_unnormed_m = x_tail_m.to(dtype=out_dtype_m)
                        if defer_final_ln_comb_m:
                            s_comb_m = _apply_deferred_esmc_final_ln_combine(
                                x_normed_raw_m, s_comb_m, w_last_m, combine_req_m, float(spec.ln_eps)
                            )
                    else:
                        x_normed_m = x_tail_m.to(dtype=out_dtype_m)
                        x_unnormed_m = x_tail_m.to(dtype=out_dtype_m)
                    if used_stream_combine_m:
                        if spec.return_style == "quad":
                            cand_m = (x_normed_m, x_unnormed_m, (s_comb_m,), None)
                        elif spec.return_style == "triple":
                            cand_m = (x_normed_m, x_unnormed_m, [s_comb_m])
                        elif spec.return_style == "pair":
                            cand_m = (x_normed_m, [s_comb_m])
                        else:
                            cand_m = x_normed_m
                    else:
                        cand_m = _format_esmc_return(
                            spec.return_style,
                            x_normed_m,
                            x_unnormed_m,
                            None,
                            out_dtype_m,
                            layers_to_collect_mps,
                            n_layers=spec.n_total_layers,
                        )
                    if used_stream_combine_m:
                        def _verify_ref_m() -> Any:
                            raw_r = _call_orig_esmc()
                            if not isinstance(raw_r, tuple):
                                return raw_r
                            if spec.return_style == "quad" and len(raw_r) == 4:
                                sc_r = _combine_stock_hidden_states(
                                    raw_r[2], combine_req_m, default_ln_eps=float(spec.ln_eps)
                                )
                                return raw_r if sc_r is None else (raw_r[0], raw_r[1], (sc_r,), raw_r[3])
                            if spec.return_style == "triple" and len(raw_r) == 3:
                                sc_r = _combine_stock_hidden_states(
                                    raw_r[2], combine_req_m, default_ln_eps=float(spec.ln_eps)
                                )
                                return raw_r if sc_r is None else (raw_r[0], raw_r[1], [sc_r])
                            if spec.return_style == "pair" and len(raw_r) == 2:
                                sc_r = _combine_stock_hidden_states(
                                    raw_r[1], combine_req_m, default_ln_eps=float(spec.ln_eps)
                                )
                                return raw_r if sc_r is None else (raw_r[0], [sc_r])
                            return raw_r
                    else:
                        def _verify_ref_m() -> Any:
                            if grad_active_mps:
                                with torch.no_grad():
                                    return _call_orig_esmc()
                            return _call_orig_esmc()
                    out_m = maybe_verify_output(
                        "esmc",
                        verify_op_m,
                        self,
                        _verify_ref_m,
                        cand_m,
                    )
                    if is_verify_declined("esmc", verify_op_m, self):
                        if grad_active_mps:
                            # Re-run stock forward in caller's original grad mode so autograd stays connected.
                            return _call_orig_esmc()
                        return out_m
                    record_dispatch("esmc", spec.kind, "mps")
                    return out_m

                packed, pack_reason = _get_or_pack_slab_with_reason(self, spec, x.device)
                if packed is None:
                    record_decline("esmc", spec.kind, pack_reason)
                    return _call_orig_esmc()
                slab, tail_req_grad = packed
                grad_active = _autograd_active(torch)
                save_for_bwd = False
                try:
                    if grad_active and tail_req_grad:
                        return _call_orig_esmc()
                    if spec.kind == "esm3_partial":
                        blocks = getattr(self, "blocks", None) or getattr(self, "layers", None)
                        if grad_active and x.requires_grad:
                            for pblk in blocks[: spec.prefix_blocks]:
                                if any(p.requires_grad for p in pblk.parameters()):
                                    return _call_orig_esmc()

                    layers_to_collect_raw = bound.values.get("layers_to_collect")
                    layers_to_collect: Any = (
                        {int(i) for i in layers_to_collect_raw}
                        if layers_to_collect_raw is not None
                        else None
                    )
                    explicit_ohs = "output_hidden_states" in bound.explicit_names
                    output_hidden_states = bool(ohs_val) if ohs_val is not None else False
                    explicit_no_hidden = explicit_ohs and (not output_hidden_states)
                    if layers_to_collect is not None:
                        collect_all = any(0 <= i < spec.n_total_layers for i in layers_to_collect)
                    elif output_hidden_states:
                        collect_all = True
                    elif explicit_no_hidden:
                        collect_all = False
                    elif spec.is_hf_esmc:
                        # Pinned transformers.models.esmc.modeling_esmc.TransformerStack semantics:
                        # omitting layers_to_collect yields empty hidden states ().
                        collect_all = False
                        layers_to_collect = ()
                    else:
                        collect_all = spec.return_style in ("quad", "triple", "pair")
                    save_for_bwd = bool(grad_active and x.requires_grad)
                    if save_for_bwd and collect_all:
                        return _call_orig_esmc()

                    # Run geometric prefix blocks (e.g. ESM3 blocks[0]) in unmodified stock PyTorch.
                    x_cur = x
                    prefix_hiddens: list[Any] = [x] if collect_all else []
                    if spec.kind == "esm3_partial":
                        blocks = getattr(self, "blocks", None) or getattr(self, "layers", None)
                        blk_kwargs = {
                            k: v
                            for k, v in bound.values.items()
                            if k in ("sequence_id", "affine", "affine_mask", "frames", "frames_mask", "chain_id", "attention_mask")
                            and v is not None
                        }
                        for pblk in blocks[: spec.prefix_blocks]:
                            x_cur = _call_prefix_block(pblk, x_cur, blk_kwargs, merged_sid=merged_sid)
                            if not isinstance(x_cur, torch.Tensor):
                                return _call_orig_esmc()
                            if collect_all:
                                prefix_hiddens.append(x_cur)

                    norm_mod = getattr(self, "norm", None)
                    norm_w_dtype = (
                        norm_mod.weight.dtype
                        if isinstance(norm_mod, nn.Module) and isinstance(getattr(norm_mod, "weight", None), torch.Tensor)
                        else None
                    )
                    x_out_fp32 = bool(x_cur.dtype == torch.float32 or norm_w_dtype == torch.float32)
                    if is_verify_declined("esmc", spec.kind, self):
                        record_decline("esmc", spec.kind, "verify_mismatch_cached")
                        return _call_orig_esmc()
                    try:
                        x_tail, ah_tail = _run_esmc_stack_op(
                            x_cur,
                            merged_sid,
                            slab,
                            spec,
                            collect_all=collect_all,
                            save_for_bwd=save_for_bwd,
                            x_out_is_fp32=x_out_fp32,
                            seqlen_offset=seqlen_offset,
                        )
                    except (RuntimeError, NotImplementedError, ValueError, TypeError):
                        record_decline("esmc", spec.kind, "native_op_error")
                        return _call_orig_esmc()
                    out_dtype = x.dtype
                    if isinstance(norm_mod, nn.Module) and spec.has_final_norm:
                        x_for_norm = (
                            x_tail
                            if (norm_w_dtype is None or x_tail.dtype == norm_w_dtype)
                            else x_tail.to(dtype=norm_w_dtype)
                        )
                        x_normed = norm_mod(x_for_norm)
                        x_normed = x_normed if x_normed.dtype == out_dtype else x_normed.to(dtype=out_dtype)
                    else:
                        x_normed = x_tail if x_tail.dtype == out_dtype else x_tail.to(dtype=out_dtype)
                    x_unnormed = x_tail if x_tail.dtype == out_dtype else x_tail.to(dtype=out_dtype)
                    all_h_list: list[Any] | None = None
                    if collect_all:
                        if spec.kind == "esm3_partial":
                            all_h_list = list(prefix_hiddens) + [ah_tail[i] for i in range(1, int(ah_tail.shape[0]))]
                        else:
                            all_h_list = [ah_tail[i] for i in range(int(ah_tail.shape[0]))]
                        if _tf_output_collector_active():
                            tf_hiddens = [
                                t if t.dtype == out_dtype else t.to(dtype=out_dtype)
                                for t in all_h_list[1:]
                            ]
                            if not _populate_tf_hidden_states_collector(tf_hiddens):
                                record_decline("esmc", spec.kind, "tf_collector_unsupported")
                                return _call_orig_esmc()
                        if (
                            layers_to_collect is None
                            and spec.return_style == "pair"
                            and spec.has_final_norm
                            and all_h_list
                        ):
                            all_h_list[-1] = x_normed
                    cand_out = _format_esmc_return(
                        spec.return_style,
                        x_normed,
                        x_unnormed,
                        all_h_list,
                        out_dtype,
                        layers_to_collect,
                        n_layers=spec.n_total_layers,
                    )
                    out = maybe_verify_output(
                        "esmc",
                        spec.kind,
                        self,
                        _call_orig_esmc,
                        cand_out,
                    )
                    if not is_verify_declined("esmc", spec.kind, self):
                        record_dispatch("esmc", spec.kind, x_cur.device.type)
                    return out
                finally:
                    if not save_for_bwd and not grad_active and self in _STAGED_RESIDENCY:
                        _park_esmc_staged_slab(self)

            if spec.kind == "esmc":
                sig = _signature_with_seqlen_offset(orig_attr, drop_self=wants_self)
                if sig is not None:
                    _wrapped_esmc.__signature__ = sig  # type: ignore[attr-defined]
            return _wrapped_esmc

        patch_instance_method(mod, "forward", _make_esmc_wrapper, owner_plugin="esmc")
        if spec.kind == "esmc":
            _install_esmc_outer_wrappers(orig_mod, mod)
        return PatchResult(
            "esmc",
            active=True,
            reason=f"patched_{spec.kind}",
            patched_symbols=(f"{type(mod).__name__}.forward",),
        )

    if spec.kind == "hf_esmc_model":
        def _make_hf_esmc_model_wrapper(orig_attr: Any) -> Any:
            bind_fn, wants_self = _bind_target_for_contract(orig_attr)
            orig_declares_seqlen = _orig_declares_seqlen_offset(bind_fn)
            try:
                orig_sig: inspect.Signature | None = inspect.signature(bind_fn)
            except (TypeError, ValueError):
                orig_sig = None
            orig_has_position_ids = orig_sig is not None and "position_ids" in orig_sig.parameters

            def _wrapped_hf_esmc_model(self: Any, *args: Any, **kwargs: Any) -> Any:
                orig_kwargs = kwargs
                explicit_off: Any = None
                if not orig_declares_seqlen and "seqlen_offset" in kwargs:
                    orig_kwargs = dict(kwargs)
                    explicit_off = orig_kwargs.pop("seqlen_offset")
                fallback_off = 0 if explicit_off is None else explicit_off

                def _fallback_hf_esmc() -> Any:
                    _ensure_esmc_staged_reloaded(self)
                    if explicit_off is not None:
                        if isinstance(explicit_off, bool) or not isinstance(explicit_off, int):
                            raise TypeError(f"seqlen_offset must be an int, got {explicit_off!r}")
                        if explicit_off < 0:
                            raise ValueError(f"seqlen_offset must be >= 0, got {explicit_off!r}")
                    if orig_declares_seqlen:
                        return _call_orig_unbound_or_attr(orig_attr, self, args, orig_kwargs)
                    if fallback_off != 0 and orig_has_position_ids and orig_sig is not None:
                        try:
                            ba = (
                                orig_sig.bind_partial(self, *args, **orig_kwargs)
                                if wants_self
                                else orig_sig.bind_partial(*args, **orig_kwargs)
                            )
                        except TypeError:
                            return _call_orig_unbound_or_attr(orig_attr, self, args, orig_kwargs)
                        cur_pos = ba.arguments.get("position_ids")
                        if isinstance(cur_pos, torch.Tensor):
                            ba.arguments["position_ids"] = cur_pos + fallback_off
                            call_args = ba.args[1:] if wants_self else ba.args
                            return _call_orig_unbound_or_attr(orig_attr, self, call_args, dict(ba.kwargs))
                        if cur_pos is None:
                            seq_t = ba.arguments.get("input_ids")
                            if not isinstance(seq_t, torch.Tensor):
                                seq_t = ba.arguments.get("inputs_embeds")
                            if isinstance(seq_t, torch.Tensor) and seq_t.ndim >= 2:
                                bsz, seq_len = int(seq_t.shape[0]), int(seq_t.shape[1])
                                ba.arguments["position_ids"] = (
                                    torch.arange(
                                        fallback_off,
                                        fallback_off + seq_len,
                                        device=seq_t.device,
                                        dtype=torch.long,
                                    )
                                    .unsqueeze(0)
                                    .expand(bsz, -1)
                                )
                                call_args = ba.args[1:] if wants_self else ba.args
                                return _call_orig_unbound_or_attr(orig_attr, self, call_args, dict(ba.kwargs))
                    fb_lock = _get_fallback_rotary_lock(self)
                    with (fb_lock if fb_lock is not None else contextlib.nullcontext()):
                        if fallback_off != 0:
                            with _fallback_rotary_seqlen_offset(self, fallback_off):
                                return _call_orig_unbound_or_attr(orig_attr, self, args, orig_kwargs)
                        return _call_orig_unbound_or_attr(orig_attr, self, args, orig_kwargs)

                if not native_trunk_enabled() or self.training:
                    return _fallback_hf_esmc()
                bound = bind_strict(
                    bind_fn,
                    self if wants_self else None,
                    args,
                    orig_kwargs,
                    contract=_HF_ESMC_MODEL_CONTRACT,
                )
                if bound is None:
                    record_decline("esmc", "hf_esmc_model", "contract_mismatch")
                    return _fallback_hf_esmc()
                cfg = getattr(self, "config", None)
                if bool(bound.noop_values.get("use_cache", False)) and bool(getattr(cfg, "is_decoder", False)):
                    record_decline("esmc", "hf_esmc_model", "disallowed_noop_kwarg:use_cache")
                    return _fallback_hf_esmc()
                cfg = getattr(self, "config", None)
                out_attn = bound.noop_values.get("output_attentions")
                if out_attn is None and cfg is not None:
                    out_attn = bool(getattr(cfg, "output_attentions", False))
                if out_attn:
                    record_decline("esmc", "hf_esmc_model", "output_attentions")
                    return _fallback_hf_esmc()
                tie_last = bound.noop_values.get("tie_last_hidden_states")
                if tie_last is None and cfg is not None:
                    tie_last = getattr(cfg, "tie_last_hidden_states", True)
                if tie_last is False:
                    record_decline("esmc", "hf_esmc_model", "tie_last_hidden_states_false")
                    return _fallback_hf_esmc()
                # Our wrapper runs outside EsmcModel.forward's @capture_outputs, so inactive
                # transformers OutputRecorder hooks are bypassed even for output_hidden_states=True;
                # only decline when an outer collector or genuine user hook is active.
                if _esmc_has_live_descendant_hooks(
                    self,
                    allow_inactive_tf_output_hooks=not _tf_output_collector_active(),
                ):
                    record_decline("esmc", "hf_esmc_model", "descendant_hook")
                    return _fallback_hf_esmc()
                input_ids = bound.values.get("input_ids")
                if (
                    not isinstance(input_ids, torch.Tensor)
                    or input_ids.ndim != 2
                    or input_ids.is_floating_point()
                    or input_ids.dtype == torch.bool
                ):
                    return _fallback_hf_esmc()
                position_ids = bound.values.get("position_ids")
                if position_ids is not None:
                    record_decline("esmc", "hf_esmc_model", "custom_position_ids")
                    return _fallback_hf_esmc()
                seqlen_offset_raw = explicit_off if explicit_off is not None else bound.values.get("seqlen_offset")
                if seqlen_offset_raw is None:
                    seqlen_offset = 0
                elif (
                    isinstance(seqlen_offset_raw, bool)
                    or not isinstance(seqlen_offset_raw, int)
                    or seqlen_offset_raw < 0
                    or seqlen_offset_raw > (1 << 23)
                    or (seqlen_offset_raw + int(input_ids.shape[1])) > (1 << 23)
                ):
                    record_decline("esmc", "hf_esmc_model", "invalid_seqlen_offset")
                    return _fallback_hf_esmc()
                else:
                    seqlen_offset = seqlen_offset_raw
                if (
                    self.embed_tokens.weight.device.type == "cuda"
                    and seqlen_offset > 0
                    and not _esmc_rope_seqlen_offset_supported(self.embed_tokens.weight.device)
                ):
                    record_decline("esmc", "hf_esmc_model", "rope_seqlen_offset_unsupported")
                    return _fallback_hf_esmc()
                grad_active = _autograd_active(torch)
                if grad_active and any(p.requires_grad for p in self.embed_tokens.parameters()):
                    return _fallback_hf_esmc()

                if self.embed_tokens.weight.device.type == "mps":
                    x_m = self.embed_tokens(input_ids)
                    seq_id_m = bound.values.get("sequence_id")
                    attn_m = None if seq_id_m is not None else bound.values.get("attention_mask")
                    used_key_mask_m = (
                        seq_id_m is None and attn_m is not None and _esmc_key_mask_u8_supported(x_m.device)
                    )
                    if used_key_mask_m:
                        ok_m, merged_sid_m = _extract_key_mask_u8(attn_m, int(x_m.shape[0]), int(x_m.shape[1]), x_m.device)
                    else:
                        ok_m, merged_sid_m = _merge_attention_mask_to_seq_id(x_m, seq_id_m, attn_m)
                    if not ok_m:
                        record_decline("esmc", "hf_esmc_model", "unsupported_attention_mask")
                        return _fallback_hf_esmc()
                    ohs_m = bound.values.get("output_hidden_states")
                    if ohs_m is None and cfg is not None:
                        ohs_m = getattr(cfg, "output_hidden_states", False)
                    combine_req_m = _resolve_esmc_combine_request(self) if not grad_active else None
                    used_stream_combine_m = combine_req_m is not None
                    if used_stream_combine_m and (
                        not isinstance(combine_req_m["weights"], torch.Tensor)
                        or (
                            combine_req_m["ln_bias"] is not None
                            and combine_req_m["ln_weight"] is None
                        )
                    ):
                        record_decline("esmc", "hf_esmc_model", "mps_unsupported")
                        return _fallback_hf_esmc()
                    norm_mod_m = getattr(self, "norm", None)
                    has_final_norm_mod_m = (
                        isinstance(norm_mod_m, nn.Module)
                        and spec.has_final_norm
                        and isinstance(getattr(norm_mod_m, "weight", None), torch.Tensor)
                    )
                    comb_post_final_ln_m = bool(
                        used_stream_combine_m and combine_req_m["post_final_ln"]
                    )
                    if comb_post_final_ln_m and spec.has_final_norm and not has_final_norm_mod_m:
                        record_decline("esmc", "hf_esmc_model", "mps_unsupported")
                        return _fallback_hf_esmc()
                    fuse_final_ln_m = bool(
                        comb_post_final_ln_m
                        and spec.has_final_norm
                        and _can_fuse_esmc_final_ln(norm_mod_m, spec)
                    )
                    defer_final_ln_comb_m = bool(
                        comb_post_final_ln_m and spec.has_final_norm and not fuse_final_ln_m
                    )
                    w_last_m: Any | None = None
                    mps_kw_m: dict[str, Any] = {
                        "key_mask": merged_sid_m if used_key_mask_m else None,
                        "seq_id": None if used_key_mask_m else merged_sid_m,
                        "collect_all": (bool(ohs_m) and not used_stream_combine_m),
                        "save_for_bwd": grad_active,
                        "seqlen_offset": seqlen_offset,
                    }
                    if defer_final_ln_comb_m:
                        cw_f_m = _to_fp32_on_ref_device(combine_req_m["weights"], x_m)
                        eff_cw_m = (
                            torch.softmax(cw_f_m, dim=0)
                            if combine_req_m["apply_softmax"]
                            else cw_f_m.clone()
                        )
                        if eff_cw_m.ndim != 1 or int(eff_cw_m.shape[0]) != spec.n_native_layers + 1:
                            record_decline("esmc", "hf_esmc_model", "mps_unsupported")
                            return _fallback_hf_esmc()
                        w_last_m = eff_cw_m[-1]
                        eff_cw_metal_m = eff_cw_m.clone()
                        eff_cw_metal_m[-1] = 0.0
                        mps_kw_m["combine_weights"] = eff_cw_metal_m
                        mps_kw_m["combine_apply_softmax"] = False
                        if combine_req_m["ln_weight"] is not None:
                            mps_kw_m["combine_ln_weight"] = combine_req_m["ln_weight"]
                            mps_kw_m["combine_ln_bias"] = combine_req_m["ln_bias"]
                            mps_kw_m["combine_ln_eps"] = combine_req_m["ln_eps"]
                            mps_kw_m["combine_post_final_ln"] = False
                    else:
                        mps_kw_m["combine_weights"] = combine_req_m["weights"] if combine_req_m is not None else None
                        mps_kw_m["combine_apply_softmax"] = combine_req_m["apply_softmax"] if combine_req_m is not None else False
                        if used_stream_combine_m and (
                            combine_req_m["ln_weight"] is not None or fuse_final_ln_m
                        ):
                            mps_kw_m["combine_ln_weight"] = combine_req_m["ln_weight"]
                            mps_kw_m["combine_ln_bias"] = combine_req_m["ln_bias"]
                            mps_kw_m["combine_ln_eps"] = combine_req_m["ln_eps"]
                            mps_kw_m["combine_post_final_ln"] = fuse_final_ln_m
                        if fuse_final_ln_m:
                            mps_kw_m["final_ln_g"] = norm_mod_m.weight
                            mps_kw_m["final_ln_b"] = getattr(norm_mod_m, "bias", None)
                    mps_res = _try_run_mps_esmc_stack(
                        self,
                        x_m,
                        spec,
                        **mps_kw_m,
                    )
                    if mps_res is None:
                        record_decline("esmc", "hf_esmc_model", "mps_unsupported")
                        return _fallback_hf_esmc()
                    x_tail_m, s_comb_m = mps_res
                    if used_stream_combine_m and s_comb_m is None:
                        record_decline("esmc", "hf_esmc_model", "mps_unsupported")
                        return _fallback_hf_esmc()
                    out_dtype_m = x_m.dtype
                    if fuse_final_ln_m:
                        x_normed_m = x_tail_m.to(dtype=out_dtype_m)
                    elif isinstance(norm_mod_m, nn.Module) and spec.has_final_norm:
                        norm_w_dt = getattr(getattr(norm_mod_m, "weight", None), "dtype", None)
                        x_for_nm = x_tail_m if (norm_w_dt is None or x_tail_m.dtype == norm_w_dt) else x_tail_m.to(dtype=norm_w_dt)
                        x_normed_raw_m = norm_mod_m(x_for_nm)
                        x_normed_m = x_normed_raw_m.to(dtype=out_dtype_m)
                        if defer_final_ln_comb_m:
                            s_comb_m = _apply_deferred_esmc_final_ln_combine(
                                x_normed_raw_m, s_comb_m, w_last_m, combine_req_m, float(spec.ln_eps)
                            )
                    else:
                        x_normed_m = x_tail_m.to(dtype=out_dtype_m)
                    all_h_tup_m: tuple[Any, ...] | None = (s_comb_m,) if used_stream_combine_m else None
                    ret_dict_m = bound.values.get("return_dict")
                    if ret_dict_m is None:
                        ret_dict_m = getattr(cfg, "return_dict", True) if cfg is not None else True
                    return_dict_m = True if ret_dict_m is None else bool(ret_dict_m)
                    cand_m: Any = (x_normed_m, all_h_tup_m) if used_stream_combine_m else (x_normed_m,)
                    if return_dict_m:
                        out_cls_m = None
                        try:
                            mo_m = importlib.import_module("transformers.modeling_outputs")
                            out_cls_m = getattr(mo_m, "BaseModelOutput", None)
                        except (ImportError, ModuleNotFoundError):
                            out_cls_m = None
                        cand_m = (
                            out_cls_m(last_hidden_state=x_normed_m, hidden_states=all_h_tup_m)
                            if out_cls_m is not None
                            else _FallbackBaseModelOutput(last_hidden_state=x_normed_m, hidden_states=all_h_tup_m)
                        )
                    verify_op_m = "hf_esmc_model_combine" if used_stream_combine_m else "hf_esmc_model"
                    if used_stream_combine_m:
                        def _verify_ref_hf_m() -> Any:
                            raw_r = _fallback_hf_esmc()
                            if isinstance(raw_r, tuple) and len(raw_r) == 2:
                                sc_r = _combine_stock_hidden_states(
                                    raw_r[1], combine_req_m, default_ln_eps=float(spec.ln_eps)
                                )
                                return raw_r if sc_r is None else (raw_r[0], (sc_r,))
                            lhs_r = getattr(raw_r, "last_hidden_state", None)
                            hs_r = getattr(raw_r, "hidden_states", None)
                            if lhs_r is not None and hs_r is not None:
                                sc_r = _combine_stock_hidden_states(
                                    hs_r, combine_req_m, default_ln_eps=float(spec.ln_eps)
                                )
                                if sc_r is not None:
                                    return type(raw_r)(last_hidden_state=lhs_r, hidden_states=(sc_r,))
                            return raw_r
                    else:
                        _verify_ref_hf_m = _fallback_hf_esmc
                    out_m = maybe_verify_output("esmc", verify_op_m, self, _verify_ref_hf_m, cand_m)
                    if not is_verify_declined("esmc", verify_op_m, self):
                        record_dispatch("esmc", "hf_esmc_model", "mps")
                    return out_m

                packed, pack_reason = _get_or_pack_slab_with_reason(self, spec, self.embed_tokens.weight.device)
                if packed is None:
                    record_decline("esmc", "hf_esmc_model", pack_reason)
                    return _fallback_hf_esmc()
                slab, tail_req_grad = packed
                save_for_bwd = False
                try:
                    if grad_active and tail_req_grad:
                        return _fallback_hf_esmc()

                    x = self.embed_tokens(input_ids)
                    if x.is_cuda and (spec.head_dim != 64 or x.dtype not in (torch.bfloat16, torch.float32)):
                        record_decline("esmc", "hf_esmc_model", f"unsupported_dtype_or_head_dim:{x.dtype}")
                        return _fallback_hf_esmc()
                    sequence_id = bound.values.get("sequence_id")
                    # Match HF EsmcModel: when sequence_id is provided, attention_mask is ignored.
                    attention_mask = None if sequence_id is not None else bound.values.get("attention_mask")
                    if sequence_id is None and attention_mask is not None and _esmc_key_mask_u8_supported(x.device):
                        ok_mask, merged_sid = _extract_key_mask_u8(
                            attention_mask, int(x.shape[0]), int(x.shape[1]), x.device
                        )
                    else:
                        ok_mask, merged_sid = _merge_attention_mask_to_seq_id(x, sequence_id, attention_mask)
                    if not ok_mask:
                        record_decline("esmc", "hf_esmc_model", "unsupported_attention_mask")
                        return _fallback_hf_esmc()

                    ohs_raw = bound.values.get("output_hidden_states")
                    if ohs_raw is None and cfg is not None:
                        ohs_raw = getattr(cfg, "output_hidden_states", False)
                    output_hidden_states = bool(ohs_raw)
                    save_for_bwd = bool(grad_active and x.requires_grad)
                    if save_for_bwd and output_hidden_states:
                        return _fallback_hf_esmc()

                    norm_mod = getattr(self, "norm", None)
                    norm_w_dtype = (
                        norm_mod.weight.dtype
                        if isinstance(norm_mod, nn.Module) and isinstance(getattr(norm_mod, "weight", None), torch.Tensor)
                        else None
                    )
                    x_out_fp32 = bool(x.dtype == torch.float32 or norm_w_dtype == torch.float32)
                    combine_req: tuple[Any, bool] | None = None
                    if not save_for_bwd:
                        attr_cw = getattr(self, "_afm_esm_s_combine", None)
                        if isinstance(attr_cw, torch.Tensor):
                            combine_req = (attr_cw, bool(getattr(self, "_afm_esm_s_combine_softmax", False)))
                        else:
                            try:
                                from ariax_formers.plugins import esmfold2 as _ef2_mod

                                combine_req = _ef2_mod.current_esmc_combine_request()
                            except Exception:
                                combine_req = None
                    verify_op = "hf_esmc_model_combine" if combine_req is not None else "hf_esmc_model"
                    if is_verify_declined("esmc", verify_op, self):
                        record_decline("esmc", verify_op, "verify_mismatch_cached")
                        return _fallback_hf_esmc()
                    used_stream_combine = False
                    try:
                        if combine_req is not None:
                            from ariax_formers.plugins import esmfold2 as _ef2_mod

                            cw_t, cw_sm = combine_req
                            x_tail, ah_tail = _ef2_mod._run_esmfold2_esmc_combine(
                                x,
                                merged_sid,
                                slab,
                                spec,
                                cw_t,
                                save_for_bwd=False,
                                x_out_is_fp32=x_out_fp32,
                                apply_softmax=cw_sm,
                                seqlen_offset=seqlen_offset,
                            )
                            used_stream_combine = True
                        else:
                            x_tail, ah_tail = _run_esmc_stack_op(
                                x,
                                merged_sid,
                                slab,
                                spec,
                                collect_all=output_hidden_states,
                                save_for_bwd=save_for_bwd,
                                x_out_is_fp32=x_out_fp32,
                                seqlen_offset=seqlen_offset,
                            )
                    except (RuntimeError, NotImplementedError, ValueError, TypeError):
                        record_decline("esmc", "hf_esmc_model", "native_op_error")
                        return _fallback_hf_esmc()
                    out_dtype = x.dtype
                    if isinstance(norm_mod, nn.Module) and spec.has_final_norm:
                        x_for_norm = (
                            x_tail
                            if (norm_w_dtype is None or x_tail.dtype == norm_w_dtype)
                            else x_tail.to(dtype=norm_w_dtype)
                        )
                        x_normed = norm_mod(x_for_norm)
                        x_normed = x_normed if x_normed.dtype == out_dtype else x_normed.to(dtype=out_dtype)
                    else:
                        x_normed = x_tail if x_tail.dtype == out_dtype else x_tail.to(dtype=out_dtype)
                    all_h_tup: tuple[Any, ...] | None = None
                    if used_stream_combine:
                        all_h_tup = (ah_tail,)
                    elif output_hidden_states:
                        n_ah = int(ah_tail.shape[0])
                        if n_ah > 0:
                            all_h_tup = tuple(
                                ah_tail[i] if ah_tail[i].dtype == out_dtype else ah_tail[i].to(dtype=out_dtype)
                                for i in range(n_ah - 1)
                            ) + (x_normed,)
                        else:
                            all_h_tup = (x_normed,)
                    ret_dict_raw = bound.values.get("return_dict")
                    if ret_dict_raw is None:
                        ret_dict_raw = getattr(cfg, "return_dict", True) if cfg is not None else True
                    return_dict = True if ret_dict_raw is None else bool(ret_dict_raw)
                    cand_out: Any = (x_normed, all_h_tup) if (output_hidden_states or used_stream_combine) else (x_normed,)
                    if return_dict:
                        out_cls = None
                        try:
                            mo = importlib.import_module("transformers.modeling_outputs")
                            out_cls = getattr(mo, "BaseModelOutput", None)
                        except (ImportError, ModuleNotFoundError):
                            out_cls = None
                        if out_cls is not None:
                            cand_out = out_cls(last_hidden_state=x_normed, hidden_states=all_h_tup)
                        else:
                            cand_out = _FallbackBaseModelOutput(last_hidden_state=x_normed, hidden_states=all_h_tup)
                    verify_op = "hf_esmc_model_combine" if used_stream_combine else "hf_esmc_model"
                    if used_stream_combine and combine_req is not None:
                        _comb_req_dict = {
                            "weights": combine_req[0],
                            "apply_softmax": bool(combine_req[1]),
                            "ln_weight": None,
                            "ln_bias": None,
                            "ln_eps": float(spec.ln_eps),
                            "post_final_ln": False,
                        }

                        def _verify_ref_hf() -> Any:
                            raw_r = _fallback_hf_esmc()
                            if isinstance(raw_r, tuple) and len(raw_r) == 2:
                                sc_r = _combine_stock_hidden_states(
                                    raw_r[1], _comb_req_dict, default_ln_eps=float(spec.ln_eps)
                                )
                                return raw_r if sc_r is None else (raw_r[0], (sc_r,))
                            lhs_r = getattr(raw_r, "last_hidden_state", None)
                            hs_r = getattr(raw_r, "hidden_states", None)
                            if lhs_r is not None and hs_r is not None:
                                sc_r = _combine_stock_hidden_states(
                                    hs_r, _comb_req_dict, default_ln_eps=float(spec.ln_eps)
                                )
                                if sc_r is not None:
                                    return type(raw_r)(last_hidden_state=lhs_r, hidden_states=(sc_r,))
                            return raw_r
                    else:
                        _verify_ref_hf = _fallback_hf_esmc
                    out = maybe_verify_output(
                        "esmc",
                        verify_op,
                        self,
                        _verify_ref_hf,
                        cand_out,
                    )
                    if not is_verify_declined("esmc", verify_op, self):
                        record_dispatch("esmc", "hf_esmc_model", x.device.type)
                    return out
                finally:
                    if not save_for_bwd and not grad_active and self in _STAGED_RESIDENCY:
                        _park_esmc_staged_slab(self)

            sig = _signature_with_seqlen_offset(orig_attr, drop_self=wants_self)
            if sig is not None:
                _wrapped_hf_esmc_model.__signature__ = sig  # type: ignore[attr-defined]
            return _wrapped_hf_esmc_model

        patch_instance_method(mod, "forward", _make_hf_esmc_model_wrapper, owner_plugin="esmc")
        return PatchResult(
            "esmc",
            active=True,
            reason="patched_hf_esmc_model",
            patched_symbols=(f"{type(mod).__name__}.forward",),
        )

    if spec.kind == "esm2_hf_model":
        def _make_esm2_hf_model_wrapper(orig_attr: Any) -> Any:
            bind_fn, wants_self = _bind_target_for_contract(orig_attr)

            def _wrapped_esm2_hf_model(self: Any, *args: Any, **kwargs: Any) -> Any:
                if not native_trunk_enabled() or self.training:
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                bound = bind_strict(
                    bind_fn,
                    self if wants_self else None,
                    args,
                    kwargs,
                    contract=_ESM2_HF_MODEL_CONTRACT,
                )
                if bound is None:
                    record_decline("esmc", "esm2_hf_model", "contract_mismatch")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                cfg = getattr(self, "config", None)
                if bool(bound.noop_values.get("use_cache", False)) and bool(getattr(cfg, "is_decoder", False)):
                    record_decline("esmc", "esm2_hf_model", "disallowed_noop_kwarg:use_cache")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                cfg = getattr(self, "config", None)
                out_attn = bound.noop_values.get("output_attentions")
                if out_attn is None and cfg is not None:
                    out_attn = bool(getattr(cfg, "output_attentions", False))
                if out_attn:
                    record_decline("esmc", "esm2_hf_model", "output_attentions")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                # Runs outside EsmModel.forward's @capture_outputs so inactive OutputRecorder
                # hooks are bypassed even for output_hidden_states=True; only decline when an
                # outer collector or genuine user hook is active.
                if _esmc_has_live_descendant_hooks(
                    self,
                    allow_inactive_tf_output_hooks=not _tf_output_collector_active(),
                ):
                    record_decline("esmc", "esm2_hf_model", "descendant_hook")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                position_ids = bound.values.get("position_ids")
                if position_ids is not None:
                    record_decline("esmc", "esm2_hf_model", "custom_position_ids")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                input_ids = bound.values.get("input_ids")
                inputs_embeds = bound.values.get("inputs_embeds")
                if (input_ids is None) == (inputs_embeds is None):
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if input_ids is not None:
                    if (
                        not isinstance(input_ids, torch.Tensor)
                        or input_ids.ndim != 2
                        or input_ids.is_floating_point()
                        or input_ids.dtype == torch.bool
                    ):
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
                    embed_dev = input_ids.device
                else:
                    if (
                        not isinstance(inputs_embeds, torch.Tensor)
                        or inputs_embeds.ndim != 3
                        or int(inputs_embeds.shape[-1]) != spec.d_model
                    ):
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    bsz, seq_len = int(inputs_embeds.shape[0]), int(inputs_embeds.shape[1])
                    embed_dev = inputs_embeds.device

                grad_active = _autograd_active(torch)
                pooler = getattr(self, "pooler", None)
                if grad_active and (
                    any(p.requires_grad for p in self.embeddings.parameters())
                    or (isinstance(pooler, nn.Module) and any(p.requires_grad for p in pooler.parameters()))
                ):
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                attention_mask = bound.values.get("attention_mask")
                key_mask: Any | None = None
                if attention_mask is not None:
                    if _esmc_key_mask_u8_supported(embed_dev):
                        ok_km, key_mask = _extract_key_mask_u8(attention_mask, bsz, seq_len, embed_dev)
                        if not ok_km:
                            record_decline("esmc", "esm2_hf_model", "unsupported_attention_mask")
                            return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    elif not _is_unmasked_hf_attention_mask(attention_mask, bsz, seq_len):
                        record_decline("esmc", "esm2_hf_model", "key_only_padding_mask")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                if embed_dev.type == "mps":
                    if inputs_embeds is not None and _hf_esm2_skips_embeddings_on_inputs_embeds(orig_attr):
                        x_m = inputs_embeds
                    else:
                        emb_am_m = (
                            (attention_mask[:, 0, 0, :] > -1e-3).to(device=embed_dev, dtype=torch.long)
                            if (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4)
                            else attention_mask
                        )
                        import inspect as _inspect_m

                        emb_kw_m: dict[str, Any] = {}
                        try:
                            emb_params_m = _inspect_m.signature(self.embeddings.forward).parameters
                        except (TypeError, ValueError):
                            emb_params_m = {}
                        has_varkw_m = any(p.kind == _inspect_m.Parameter.VAR_KEYWORD for p in emb_params_m.values())
                        if "input_ids" in emb_params_m or has_varkw_m or not emb_params_m:
                            emb_kw_m["input_ids"] = input_ids
                        if "attention_mask" in emb_params_m or has_varkw_m:
                            emb_kw_m["attention_mask"] = emb_am_m
                        if "position_ids" in emb_params_m or has_varkw_m:
                            emb_kw_m["position_ids"] = None
                        if "inputs_embeds" in emb_params_m or has_varkw_m:
                            emb_kw_m["inputs_embeds"] = inputs_embeds
                        x_m = self.embeddings(**emb_kw_m)
                    ohs_m = bound.values.get("output_hidden_states")
                    if ohs_m is None and cfg is not None:
                        ohs_m = getattr(cfg, "output_hidden_states", False)
                    mps_res = _try_run_mps_esmc_stack(
                        self, x_m, spec, key_mask=key_mask, seq_id=None, collect_all=bool(ohs_m), save_for_bwd=grad_active
                    )
                    if mps_res is None:
                        record_decline("esmc", "esm2_hf_model", "mps_unsupported")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    x_tail_m, _ = mps_res
                    norm_mod_m = getattr(self.encoder, "emb_layer_norm_after", None)
                    out_dtype_m = x_m.dtype
                    if isinstance(norm_mod_m, nn.Module) and spec.has_final_norm:
                        norm_w_dt = getattr(getattr(norm_mod_m, "weight", None), "dtype", None)
                        x_for_nm = x_tail_m if (norm_w_dt is None or x_tail_m.dtype == norm_w_dt) else x_tail_m.to(dtype=norm_w_dt)
                        last_h_m = norm_mod_m(x_for_nm).to(dtype=out_dtype_m)
                    else:
                        last_h_m = x_tail_m.to(dtype=out_dtype_m)
                    pooled_m = pooler(last_h_m) if callable(pooler) else None
                    ret_dict_m = bound.values.get("return_dict")
                    if ret_dict_m is None:
                        ret_dict_m = getattr(cfg, "return_dict", True) if cfg is not None else True
                    return_dict_m = True if ret_dict_m is None else bool(ret_dict_m)
                    cand_m: Any = (last_h_m, pooled_m)
                    if return_dict_m:
                        out_cls_m = None
                        try:
                            mo_m = importlib.import_module("transformers.modeling_outputs")
                            out_cls_m = getattr(mo_m, "BaseModelOutputWithPoolingAndCrossAttentions", None)
                        except (ImportError, ModuleNotFoundError):
                            out_cls_m = None
                        cand_m = (
                            out_cls_m(last_hidden_state=last_h_m, pooler_output=pooled_m, hidden_states=None)
                            if out_cls_m is not None
                            else _FallbackBaseModelOutputWithPooling(last_hidden_state=last_h_m, pooler_output=pooled_m, hidden_states=None)
                        )
                    out_m = maybe_verify_output(
                        "esmc", "esm2_hf_model", self,
                        lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs), cand_m,
                    )
                    if not is_verify_declined("esmc", "esm2_hf_model", self):
                        record_dispatch("esmc", "esm2_hf_model", "mps")
                    return out_m

                packed, pack_reason = _get_or_pack_slab_with_reason(self, spec, embed_dev)
                if packed is None:
                    record_decline("esmc", "esm2_hf_model", pack_reason)
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                slab, tail_req_grad = packed
                save_for_bwd = False
                try:
                    if grad_active and tail_req_grad:
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                    if inputs_embeds is not None and _hf_esm2_skips_embeddings_on_inputs_embeds(orig_attr):
                        x = inputs_embeds
                    else:
                        emb_attn_mask = (
                            (attention_mask[:, 0, 0, :] > -1e-3).to(device=embed_dev, dtype=torch.long)
                            if (isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 4)
                            else attention_mask
                        )
                        import inspect as _inspect

                        emb_kw: dict[str, Any] = {}
                        try:
                            emb_params = _inspect.signature(self.embeddings.forward).parameters
                        except (TypeError, ValueError):
                            emb_params = {}
                        has_emb_varkw = any(p.kind == _inspect.Parameter.VAR_KEYWORD for p in emb_params.values())
                        if "input_ids" in emb_params or has_emb_varkw or not emb_params:
                            emb_kw["input_ids"] = input_ids
                        if "attention_mask" in emb_params or has_emb_varkw:
                            emb_kw["attention_mask"] = emb_attn_mask
                        if "position_ids" in emb_params or has_emb_varkw:
                            emb_kw["position_ids"] = None
                        if "inputs_embeds" in emb_params or has_emb_varkw:
                            emb_kw["inputs_embeds"] = inputs_embeds
                        x = self.embeddings(**emb_kw)
                    if not isinstance(x, torch.Tensor) or x.ndim != 3 or int(x.shape[-1]) != spec.d_model:
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    if x.is_cuda and (spec.head_dim != 64 or x.dtype not in (torch.bfloat16, torch.float32)):
                        record_decline("esmc", "esm2_hf_model", f"unsupported_dtype_or_head_dim:{x.dtype}")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                    ohs_raw = bound.values.get("output_hidden_states")
                    if ohs_raw is None and cfg is not None:
                        ohs_raw = getattr(cfg, "output_hidden_states", False)
                    output_hidden_states = bool(ohs_raw)
                    save_for_bwd = bool(grad_active and x.requires_grad)
                    if save_for_bwd and output_hidden_states:
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                    norm_mod = getattr(self.encoder, "emb_layer_norm_after", None)
                    norm_w_dtype = (
                        norm_mod.weight.dtype
                        if isinstance(norm_mod, nn.Module) and isinstance(getattr(norm_mod, "weight", None), torch.Tensor)
                        else None
                    )
                    x_out_fp32 = bool(x.dtype == torch.float32 or norm_w_dtype == torch.float32)
                    if is_verify_declined("esmc", "esm2_hf_model", self):
                        record_decline("esmc", "esm2_hf_model", "verify_mismatch_cached")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    try:
                        x_tail, ah_tail = _run_esmc_stack_op(
                            x,
                            key_mask,
                            slab,
                            spec,
                            collect_all=output_hidden_states,
                            save_for_bwd=save_for_bwd,
                            x_out_is_fp32=x_out_fp32,
                        )
                    except (RuntimeError, NotImplementedError, ValueError, TypeError):
                        record_decline("esmc", "esm2_hf_model", "native_op_error")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    out_dtype = x.dtype
                    if isinstance(norm_mod, nn.Module) and spec.has_final_norm:
                        x_for_norm = (
                            x_tail
                            if (norm_w_dtype is None or x_tail.dtype == norm_w_dtype)
                            else x_tail.to(dtype=norm_w_dtype)
                        )
                        last_normed = norm_mod(x_for_norm)
                        last_h = last_normed if last_normed.dtype == out_dtype else last_normed.to(dtype=out_dtype)
                    else:
                        last_h = x_tail if x_tail.dtype == out_dtype else x_tail.to(dtype=out_dtype)
                    all_h_tup: tuple[Any, ...] | None = None
                    if output_hidden_states:
                        n_ah = int(ah_tail.shape[0])
                        if spec.has_final_norm and n_ah > 0:
                            all_h_tup = tuple(
                                ah_tail[i] if ah_tail[i].dtype == out_dtype else ah_tail[i].to(dtype=out_dtype)
                                for i in range(n_ah - 1)
                            ) + (last_h,)
                        else:
                            all_h_tup = tuple(
                                ah_tail[i] if ah_tail[i].dtype == out_dtype else ah_tail[i].to(dtype=out_dtype)
                                for i in range(n_ah)
                            )
                    pooled = pooler(last_h) if callable(pooler) else None
                    ret_dict_raw = bound.values.get("return_dict")
                    if ret_dict_raw is None:
                        ret_dict_raw = getattr(cfg, "return_dict", True) if cfg is not None else True
                    return_dict = True if ret_dict_raw is None else bool(ret_dict_raw)
                    cand_out: Any = (last_h, pooled, all_h_tup) if output_hidden_states else (last_h, pooled)
                    if return_dict:
                        out_cls = None
                        try:
                            mo = importlib.import_module("transformers.modeling_outputs")
                            out_cls = getattr(mo, "BaseModelOutputWithPoolingAndCrossAttentions", None)
                        except (ImportError, ModuleNotFoundError):
                            out_cls = None
                        if out_cls is not None:
                            cand_out = out_cls(
                                last_hidden_state=last_h,
                                pooler_output=pooled,
                                hidden_states=all_h_tup,
                            )
                        else:
                            cand_out = _FallbackBaseModelOutputWithPooling(
                                last_hidden_state=last_h,
                                pooler_output=pooled,
                                hidden_states=all_h_tup,
                            )
                    out = maybe_verify_output(
                        "esmc",
                        "esm2_hf_model",
                        self,
                        lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs),
                        cand_out,
                    )
                    if not is_verify_declined("esmc", "esm2_hf_model", self):
                        record_dispatch("esmc", "esm2_hf_model", x.device.type)
                    return out
                finally:
                    if not save_for_bwd and not grad_active and self in _STAGED_RESIDENCY:
                        _park_esmc_staged_slab(self)

            return _wrapped_esm2_hf_model

        patch_instance_method(mod, "forward", _make_esm2_hf_model_wrapper, owner_plugin="esmc")
        return PatchResult(
            "esmc",
            active=True,
            reason="patched_esm2_hf_model",
            patched_symbols=(f"{type(mod).__name__}.forward",),
        )

    if spec.kind == "esm2_hf":
        def _make_esm2_hf_wrapper(orig_attr: Any) -> Any:
            bind_fn, wants_self = _bind_target_for_contract(orig_attr)

            def _wrapped_esm2_hf(self: Any, *args: Any, **kwargs: Any) -> Any:
                if not native_trunk_enabled() or self.training:
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                bound = bind_strict(
                    bind_fn,
                    self if wants_self else None,
                    args,
                    kwargs,
                    contract=_ESM2_HF_CONTRACT,
                )
                if bound is None:
                    record_decline("esmc", "esm2_hf", "contract_mismatch")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                cfg = getattr(self, "config", None)
                if bool(bound.noop_values.get("use_cache", False)) and bool(getattr(cfg, "is_decoder", False)):
                    record_decline("esmc", "esm2_hf", "disallowed_noop_kwarg:use_cache")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                output_hidden_states = bool(bound.values.get("output_hidden_states", False))
                output_attentions = bool(bound.noop_values.get("output_attentions", False))
                allow_tf_hooks = (not output_attentions) and _tf_collector_hidden_states_only()
                if _esmc_has_live_descendant_hooks(self, allow_inactive_tf_output_hooks=allow_tf_hooks):
                    record_decline("esmc", "esm2_hf", "descendant_hook")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                hidden_states = bound.values.get("hidden_states")
                attention_mask = bound.values.get("attention_mask")
                position_embeddings = bound.values.get("position_embeddings")
                if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 3:
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if int(hidden_states.shape[-1]) != spec.d_model:
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if hidden_states.is_cuda and (spec.head_dim != 64 or hidden_states.dtype not in (torch.bfloat16, torch.float32)):
                    record_decline("esmc", "esm2_hf", f"unsupported_dtype_or_head_dim:{hidden_states.dtype}")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if not _is_default_rope_position_embeddings(
                    position_embeddings,
                    int(hidden_states.shape[0]),
                    int(hidden_states.shape[1]),
                    spec.head_dim,
                    spec.rope_base,
                    hidden_states.device,
                ):
                    record_decline("esmc", "esm2_hf", "custom_position_embeddings")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                key_mask_hf: Any | None = None
                if attention_mask is not None:
                    if _esmc_key_mask_u8_supported(hidden_states.device):
                        ok_km, key_mask_hf = _extract_key_mask_u8(
                            attention_mask,
                            int(hidden_states.shape[0]),
                            int(hidden_states.shape[1]),
                            hidden_states.device,
                        )
                        if not ok_km:
                            record_decline("esmc", "esm2_hf", "unsupported_attention_mask")
                            return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    elif not _is_unmasked_hf_attention_mask(
                        attention_mask, int(hidden_states.shape[0]), int(hidden_states.shape[1])
                    ):
                        record_decline("esmc", "esm2_hf", "key_only_padding_mask")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if hidden_states.device.type == "mps":
                    grad_active_m = _autograd_active(torch)
                    mps_res = _try_run_mps_esmc_stack(
                        self, hidden_states, spec, key_mask=key_mask_hf, seq_id=None,
                        collect_all=output_hidden_states, save_for_bwd=grad_active_m,
                    )
                    if mps_res is None:
                        record_decline("esmc", "esm2_hf", "mps_unsupported")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    x_tail_m, _ = mps_res
                    norm_mod_m = getattr(self, "emb_layer_norm_after", None)
                    out_dtype_m = hidden_states.dtype
                    if isinstance(norm_mod_m, nn.Module) and spec.has_final_norm:
                        norm_w_dt = getattr(getattr(norm_mod_m, "weight", None), "dtype", None)
                        x_for_nm = x_tail_m if (norm_w_dt is None or x_tail_m.dtype == norm_w_dt) else x_tail_m.to(dtype=norm_w_dt)
                        last_h_m = norm_mod_m(x_for_nm).to(dtype=out_dtype_m)
                    else:
                        last_h_m = x_tail_m.to(dtype=out_dtype_m)
                    ret_dict_m = bound.values.get("return_dict", True)
                    return_dict_m = True if ret_dict_m is None else bool(ret_dict_m)
                    cand_m: Any = (last_h_m,)
                    if return_dict_m:
                        out_cls_m = None
                        try:
                            mo_m = importlib.import_module("transformers.modeling_outputs")
                            out_cls_m = getattr(mo_m, "BaseModelOutputWithPastAndCrossAttentions", None) or getattr(
                                mo_m, "BaseModelOutputWithCrossAttentions", None
                            )
                        except (ImportError, ModuleNotFoundError):
                            out_cls_m = None
                        cand_m = (
                            out_cls_m(last_hidden_state=last_h_m, hidden_states=None)
                            if out_cls_m is not None
                            else _FallbackBaseModelOutput(last_hidden_state=last_h_m, hidden_states=None)
                        )
                    out_m = maybe_verify_output(
                        "esmc", "esm2_hf", self,
                        lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs), cand_m,
                    )
                    if not is_verify_declined("esmc", "esm2_hf", self):
                        record_dispatch("esmc", "esm2_hf", "mps")
                    return out_m

                packed, pack_reason = _get_or_pack_slab_with_reason(self, spec, hidden_states.device)
                if packed is None:
                    record_decline("esmc", "esm2_hf", pack_reason)
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                slab, req_grad = packed
                grad_active = _autograd_active(torch)
                save_for_bwd = False
                try:
                    if grad_active and req_grad:
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    save_for_bwd = bool(grad_active and hidden_states.requires_grad)
                    if save_for_bwd and output_hidden_states:
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                    norm_mod = getattr(self, "emb_layer_norm_after", None)
                    norm_w_dtype = (
                        norm_mod.weight.dtype
                        if isinstance(norm_mod, nn.Module) and isinstance(getattr(norm_mod, "weight", None), torch.Tensor)
                        else None
                    )
                    x_out_fp32 = bool(hidden_states.dtype == torch.float32 or norm_w_dtype == torch.float32)
                    if is_verify_declined("esmc", "esm2_hf", self):
                        record_decline("esmc", "esm2_hf", "verify_mismatch_cached")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    try:
                        x_tail, ah_tail = _run_esmc_stack_op(
                            hidden_states,
                            key_mask_hf,
                            slab,
                            spec,
                            collect_all=output_hidden_states,
                            save_for_bwd=save_for_bwd,
                            x_out_is_fp32=x_out_fp32,
                        )
                    except (RuntimeError, NotImplementedError, ValueError, TypeError):
                        record_decline("esmc", "esm2_hf", "native_op_error")
                        return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                    out_dtype = hidden_states.dtype
                    if isinstance(norm_mod, nn.Module) and spec.has_final_norm:
                        x_for_norm = (
                            x_tail
                            if (norm_w_dtype is None or x_tail.dtype == norm_w_dtype)
                            else x_tail.to(dtype=norm_w_dtype)
                        )
                        last_normed = norm_mod(x_for_norm)
                        last_h = last_normed if last_normed.dtype == out_dtype else last_normed.to(dtype=out_dtype)
                    else:
                        last_h = x_tail if x_tail.dtype == out_dtype else x_tail.to(dtype=out_dtype)
                    if output_hidden_states:
                        n_ah = int(ah_tail.shape[0])
                        if _tf_output_collector_active():
                            tf_hiddens = [
                                ah_tail[i] if ah_tail[i].dtype == out_dtype else ah_tail[i].to(dtype=out_dtype)
                                for i in range(1, n_ah)
                            ]
                            if not _populate_tf_hidden_states_collector(tf_hiddens):
                                record_decline("esmc", "esm2_hf", "tf_collector_unsupported")
                                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                        if spec.has_final_norm and n_ah > 0:
                            all_h_tup = tuple(
                                ah_tail[i] if ah_tail[i].dtype == out_dtype else ah_tail[i].to(dtype=out_dtype)
                                for i in range(n_ah - 1)
                            ) + (last_h,)
                        else:
                            all_h_tup = tuple(
                                ah_tail[i] if ah_tail[i].dtype == out_dtype else ah_tail[i].to(dtype=out_dtype)
                                for i in range(n_ah)
                            )
                    else:
                        all_h_tup = None
                    ret_dict_raw = bound.values.get("return_dict", True)
                    return_dict = True if ret_dict_raw is None else bool(ret_dict_raw)
                    cand_out: Any = (last_h, all_h_tup) if output_hidden_states else (last_h,)
                    if return_dict:
                        out_cls = None
                        try:
                            mo = importlib.import_module("transformers.modeling_outputs")
                            out_cls = getattr(mo, "BaseModelOutputWithPastAndCrossAttentions", None) or getattr(
                                mo, "BaseModelOutputWithCrossAttentions", None
                            )
                        except (ImportError, ModuleNotFoundError):
                            out_cls = None
                        if out_cls is not None:
                            cand_out = out_cls(last_hidden_state=last_h, hidden_states=all_h_tup)
                        else:
                            cand_out = _FallbackBaseModelOutput(last_hidden_state=last_h, hidden_states=all_h_tup)
                    out = maybe_verify_output(
                        "esmc",
                        "esm2_hf",
                        self,
                        lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs),
                        cand_out,
                    )
                    if not is_verify_declined("esmc", "esm2_hf", self):
                        record_dispatch("esmc", "esm2_hf", hidden_states.device.type)
                    return out
                finally:
                    if not save_for_bwd and not grad_active and self in _STAGED_RESIDENCY:
                        _park_esmc_staged_slab(self)

            return _wrapped_esm2_hf

        patch_instance_method(mod, "forward", _make_esm2_hf_wrapper, owner_plugin="esmc")
        return PatchResult(
            "esmc",
            active=True,
            reason="patched_esm2_hf",
            patched_symbols=(f"{type(mod).__name__}.forward",),
        )

    # spec.kind == "esm2_fair"
    def _make_esm2_fair_wrapper(orig_attr: Any) -> Any:
        bind_fn, wants_self = _bind_target_for_contract(orig_attr)

        def _wrapped_esm2_fair(self: Any, *args: Any, **kwargs: Any) -> Any:
            if not native_trunk_enabled() or self.training:
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            if _esmc_has_live_descendant_hooks(self):
                record_decline("esmc", "esm2_fair", "descendant_hook")
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            bound = bind_strict(
                bind_fn,
                self if wants_self else None,
                args,
                kwargs,
                contract=_ESM2_FAIR_CONTRACT,
            )
            if bound is None:
                record_decline("esmc", "esm2_fair", "contract_mismatch")
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            tokens = bound.values.get("tokens")
            repr_layers = bound.values.get("repr_layers", ())
            if repr_layers is None:
                repr_layers = ()
            if not isinstance(tokens, torch.Tensor) or tokens.ndim != 2:
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            if tokens.is_cuda and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            padding_mask = tokens.eq(self.padding_idx)
            key_mask_fair: Any | None = None
            if _esmc_key_mask_u8_supported(tokens.device):
                key_mask_fair = (~padding_mask).to(dtype=torch.uint8).contiguous()
            elif bool(padding_mask.any().item()):
                # Older bridge lacks AFM_ESMC_SEQID_KEY_MASK_U8; fail open on padded batches.
                record_decline("esmc", "esm2_fair", "key_only_padding_mask")
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            if tokens.device.type == "mps":
                repr_set_m = {int(i) for i in repr_layers}
                x_m = getattr(self, "embed_scale", 1.0) * self.embed_tokens(tokens)
                if bool(getattr(self, "token_dropout", False)) and hasattr(self, "mask_idx"):
                    x_m = x_m.masked_fill((tokens == self.mask_idx).unsqueeze(-1), 0.0)
                    mask_ratio_train = 0.15 * 0.8
                    src_lengths = (~padding_mask).sum(-1)
                    mask_ratio_observed = (tokens == self.mask_idx).sum(-1).to(x_m.dtype) / src_lengths.clamp(min=1)
                    x_m = x_m * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]
                need_inter = any(idx != spec.n_total_layers for idx in repr_set_m)
                mps_res = _try_run_mps_esmc_stack(
                    self, x_m, spec, key_mask=key_mask_fair, seq_id=None,
                    collect_all=need_inter, save_for_bwd=_autograd_active(torch),
                )
                if mps_res is None:
                    record_decline("esmc", "esm2_fair", "mps_unsupported")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                x_tail_m, _ = mps_res
                norm_mod_m = getattr(self, "emb_layer_norm_after", None)
                out_dtype_m = x_m.dtype
                if isinstance(norm_mod_m, nn.Module) and spec.has_final_norm:
                    norm_w_dt = getattr(getattr(norm_mod_m, "weight", None), "dtype", None)
                    x_for_nm = x_tail_m if (norm_w_dt is None or x_tail_m.dtype == norm_w_dt) else x_tail_m.to(dtype=norm_w_dt)
                    x_final_m = norm_mod_m(x_for_nm).to(dtype=out_dtype_m)
                else:
                    x_final_m = x_tail_m.to(dtype=out_dtype_m)
                reps_m: dict[int, Any] = {}
                if spec.n_total_layers in repr_set_m:
                    reps_m[spec.n_total_layers] = x_final_m
                res_m: dict[str, Any] = {"representations": reps_m}
                lm_head_m = getattr(self, "lm_head", None)
                if callable(lm_head_m):
                    res_m["logits"] = lm_head_m(x_final_m)
                out_m = maybe_verify_output(
                    "esmc", "esm2_fair", self,
                    lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs), res_m,
                )
                if not is_verify_declined("esmc", "esm2_fair", self):
                    record_dispatch("esmc", "esm2_fair", "mps")
                return out_m

            packed, pack_reason = _get_or_pack_slab_with_reason(self, spec, tokens.device)
            if packed is None:
                record_decline("esmc", "esm2_fair", pack_reason)
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            slab, req_grad = packed
            grad_active = _autograd_active(torch)
            save_for_bwd_fair = False
            try:
                if grad_active and req_grad:
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                x = getattr(self, "embed_scale", 1.0) * self.embed_tokens(tokens)
                if bool(getattr(self, "token_dropout", False)) and hasattr(self, "mask_idx"):
                    x = x.masked_fill((tokens == self.mask_idx).unsqueeze(-1), 0.0)
                    mask_ratio_train = 0.15 * 0.8
                    src_lengths = (~padding_mask).sum(-1)
                    mask_ratio_observed = (tokens == self.mask_idx).sum(-1).to(x.dtype) / src_lengths.clamp(min=1)
                    x = x * (1 - mask_ratio_train) / (1 - mask_ratio_observed)[:, None, None]
                if x.is_cuda and (spec.head_dim != 64 or x.dtype not in (torch.bfloat16, torch.float32)):
                    record_decline("esmc", "esm2_fair", f"unsupported_dtype_or_head_dim:{x.dtype}")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

                repr_set = {int(i) for i in repr_layers}
                collect_all = bool(repr_set)
                norm_mod = getattr(self, "emb_layer_norm_after", None)
                norm_w_dtype = (
                    norm_mod.weight.dtype
                    if isinstance(norm_mod, nn.Module) and isinstance(getattr(norm_mod, "weight", None), torch.Tensor)
                    else None
                )
                x_out_fp32 = bool(x.dtype == torch.float32 or norm_w_dtype == torch.float32)
                if is_verify_declined("esmc", "esm2_fair", self):
                    record_decline("esmc", "esm2_fair", "verify_mismatch_cached")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                save_for_bwd_fair = bool(grad_active and x.requires_grad)
                try:
                    x_tail, ah_tail = _run_esmc_stack_op(
                        x,
                        key_mask_fair,
                        slab,
                        spec,
                        collect_all=collect_all,
                        save_for_bwd=save_for_bwd_fair,
                        x_out_is_fp32=x_out_fp32,
                    )
                except (RuntimeError, NotImplementedError, ValueError, TypeError):
                    record_decline("esmc", "esm2_fair", "native_op_error")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                out_dtype = x.dtype
                if isinstance(norm_mod, nn.Module) and spec.has_final_norm:
                    x_for_norm = (
                        x_tail
                        if (norm_w_dtype is None or x_tail.dtype == norm_w_dtype)
                        else x_tail.to(dtype=norm_w_dtype)
                    )
                    x_final = norm_mod(x_for_norm).to(dtype=out_dtype)
                else:
                    x_final = x_tail if x_tail.dtype == out_dtype else x_tail.to(dtype=out_dtype)
                representations: dict[int, Any] = {}
                if collect_all:
                    for idx in sorted(repr_set):
                        if idx == spec.n_total_layers:
                            representations[idx] = x_final
                        elif 0 <= idx < int(ah_tail.shape[0]):
                            representations[idx] = ah_tail[idx].to(dtype=out_dtype)
                result: dict[str, Any] = {"representations": representations}
                lm_head = getattr(self, "lm_head", None)
                if callable(lm_head):
                    result["logits"] = lm_head(x_final)
                out = maybe_verify_output(
                    "esmc",
                    "esm2_fair",
                    self,
                    lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs),
                    result,
                )
                if not is_verify_declined("esmc", "esm2_fair", self):
                    record_dispatch("esmc", "esm2_fair", x.device.type)
                return out
            finally:
                if not save_for_bwd_fair and not grad_active and self in _STAGED_RESIDENCY:
                    _park_esmc_staged_slab(self)

        return _wrapped_esm2_fair

    patch_instance_method(mod, "forward", _make_esm2_fair_wrapper, owner_plugin="esmc")
    return PatchResult(
        "esmc",
        active=True,
        reason="patched_esm2_fair",
        patched_symbols=(f"{type(mod).__name__}.forward",),
    )


def unpatch_module(mod: Any) -> PatchResult:
    target = _resolve_esmc_patch_target(mod)
    if target is None:
        return PatchResult("esmc", active=False, reason="not_patched")
    mod = target
    fb_lock = _get_fallback_rotary_lock(mod, create=False)
    with (fb_lock if fb_lock is not None else contextlib.nullcontext()):
        if mod not in _ORIGINAL_INST_FORWARDS and not is_instance_method_patched(mod, "forward"):
            return PatchResult("esmc", active=False, reason="not_patched")
        # Restore staged/slab-backed parameters BEFORE popping patch state, hooks, or cache so
        # an OOM mid-restore preserves full recovery state for retry.
        _restore_esmc_staged_params(mod)
        _rematerialize_esmfold2_slab_backing(mod)
        with _STATE_LOCK:
            outer_wrappers = list(_TARGET_SEQ_OFFSET_WRAPPERS.pop(mod, ()))
        for w_mod in outer_wrappers:
            unpatch_instance_method(w_mod, "forward", "esmc")
        orig = _ORIGINAL_INST_FORWARDS.pop(mod, None)
        _PATCHED_SPECS.pop(mod, None)
        restored = unpatch_instance_method(mod, "forward", "esmc")
        if orig is None and not restored:
            return PatchResult("esmc", active=False, reason="not_patched")
        if (
            not restored
            and orig is not None
            and not is_instance_method_patched(mod, "forward")
            and can_fallback_restore_forward(mod, "esmc")
        ):
            _restore_orig_forward(mod, orig)
        for hook_map in (
            _SLAB_PRE_LOAD_HOOKS,
            _SLAB_STATE_DICT_HOOKS,
            _STAGED_PRE_LOAD_HOOKS,
            _STAGED_STATE_DICT_HOOKS,
        ):
            handle = hook_map.pop(mod, None)
            if handle is not None and callable(getattr(handle, "remove", None)):
                try:
                    handle.remove()
                except Exception:
                    pass
        with _STATE_LOCK:
            _SLAB_CACHE.pop(mod, None)
        return PatchResult("esmc", active=False, reason="unpatched")


class EsmcPlugin(UpstreamPlugin):
    """Standalone reversible zero-patch plugin for ESMC, ESM3, and ESM2/SaProt."""

    name = "esmc"
    trigger_modules = (
        "esm.models.esmc.layers",
        "esm.layers.transformer_stack",
        "transformers.models.esmc.modeling_esmc",
        "esm.models.esm3",
        "transformers.models.esm.modeling_esm",
        "esm.model.esm2",
    )

    def __init__(self) -> None:
        super().__init__()

    @guarded_plugin_patch
    def patch(self, *, strict: bool = False) -> PatchResult:
        eff_source = current_patch_source()
        already_active = self._active
        prev_source, upgrading_source, _ = begin_plugin_config_upgrade(
            self, eff_source=eff_source, already_active=already_active
        )
        # Incrementally inspect all trigger modules on every patch() call so importing
        # esm.models.esmc first and transformers.models.esm.modeling_esm later patches BOTH.
        newly_patched: list[str] = []
        existing_syms = set(self._patched_symbols)
        seen_classes: set[int] = set()
        found_any = False
        saw_explicit_api = False

        # A later import can reveal new classes after an explicit install.
        install_source = higher_patch_source(prev_source, eff_source)
        with patch_source_scope(install_source), PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in (
                ("esm.models.esmc.layers", "EsmcTransformerStack"),
                ("esm.layers.transformer_stack", "TransformerStack"),
                ("transformers.models.esmc.modeling_esmc", "TransformerStack"),
                ("transformers.models.esmc.modeling_esmc", "EsmcModel"),
                ("transformers.models.esm.modeling_esm", "EsmEncoder"),
                ("transformers.models.esm.modeling_esm", "EsmModel"),
                ("esm.model.esm2", "ESM2"),
            ):
                cls, opted_out = resolve_candidate_class(mod_name, cls_name)
                saw_explicit_api = saw_explicit_api or opted_out
                if cls is None:
                    continue
                found_any = True
                if id(cls) in seen_classes:
                    continue
                seen_classes.add(id(cls))
                sym = f"{mod_name}.{cls_name}.forward"
                cur_owner = PATCH_MANAGER.get_owner(cls, "forward")
                if cur_owner == self.name and sym in existing_syms:
                    continue
                if cur_owner is not None and cur_owner != self.name:
                    # Avoid double-patching collision if another plugin already owns TransformerStack.
                    continue

                def _make_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if (
                            not is_instance_method_patched(inst, "forward")
                            and detect_esmc_module(inst) is not None
                        ):
                            with patch_source_scope(cls_src):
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
                if sym not in existing_syms:
                    self._patched_symbols.append(sym)
                    existing_syms.add(sym)
                newly_patched.append(sym)

            # Also hook esm.models.esm3.ESM3 wrapper by lazily patching inst.transformer.
            esm3_cls, opted_out = resolve_candidate_class("esm.models.esm3", "ESM3")
            saw_explicit_api = saw_explicit_api or opted_out
            if esm3_cls is not None and id(esm3_cls) not in seen_classes:
                found_any = True
                seen_classes.add(id(esm3_cls))
                sym = "esm.models.esm3.ESM3.forward"
                cur_owner = PATCH_MANAGER.get_owner(esm3_cls, "forward")
                if not (cur_owner == self.name and sym in existing_syms) and (
                    cur_owner is None or cur_owner == self.name
                ):
                    def _make_esm3_wrapper(
                        orig_esm3: Any,
                        _cls_ref: weakref.ReferenceType[type] = weakref.ref(esm3_cls),
                    ) -> Any:
                        @functools.wraps(orig_esm3)
                        def _esm3_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                            tr = getattr(inst, "transformer", None)
                            skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                            if skip or (
                                tr is not None and is_autopatch_receiver_opted_out(tr, cls_src)
                            ):
                                return orig_esm3(inst, *args, **kwargs)
                            if (
                                tr is not None
                                and not is_instance_method_patched(tr, "forward")
                                and detect_esmc_module(tr) is not None
                            ):
                                with patch_source_scope(cls_src):
                                    res = patch_module(tr)
                                if res.active:
                                    with _STATE_LOCK:
                                        _AUTO_PATCHED_INSTANCES.add(tr)
                            return orig_esm3(inst, *args, **kwargs)

                        return _esm3_forward

                    PATCH_MANAGER.patch_attr_with(
                        esm3_cls,
                        "forward",
                        _make_esm3_wrapper,
                        owner_plugin=self.name,
                        allow_same_owner=True,
                    )
                    if sym not in existing_syms:
                        self._patched_symbols.append(sym)
                        existing_syms.add(sym)
                    newly_patched.append(sym)

        if not found_any and not already_active:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            reason = "esmc_or_esm2_not_installed"
            if strict:
                raise RuntimeError(f"ESMC plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)
        self._active = True
        finalize_plugin_provenance(
            self,
            eff_source=eff_source,
            prev_source=prev_source,
            upgrading_source=upgrading_source,
        )
        if already_active and not newly_patched and not upgrading_source:
            return PatchResult(
                self.name,
                active=True,
                reason="already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        return PatchResult(
            self.name,
            active=True,
            reason="patched",
            patched_symbols=tuple(self._patched_symbols),
        )

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            insts = list(_AUTO_PATCHED_INSTANCES)
        for inst in insts:
            unpatch_module(inst)
            with _STATE_LOCK:
                _AUTO_PATCHED_INSTANCES.discard(inst)
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        with _STATE_LOCK:
            _SLAB_CACHE.clear()
        self._active = False
        self._clear_patch_source()
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(EsmcPlugin())


def patch_esmc(*, strict: bool = False) -> PatchResult:
    """Install reversible zero-patch hooks for ESMC, ESM3, and ESM2/SaProt."""
    return PLUGIN.patch(strict=strict)


def unpatch_esmc() -> PatchResult:
    """Remove ESMC/ESM3/ESM2 zero-patch hooks and restore original methods."""
    return PLUGIN.unpatch()


__all__ = [
    "EsmcPlugin",
    "EsmcStandaloneSpec",
    "PLUGIN",
    "detect_esmc_module",
    "esmc_residency_stats",
    "patch_esmc",
    "patch_module",
    "unpatch_esmc",
    "unpatch_module",
]
