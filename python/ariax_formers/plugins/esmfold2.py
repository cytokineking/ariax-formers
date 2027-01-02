# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch PyTorch plugin for **ESMFold2** ``C_z=256`` TriMul+SwiGLU pair trunk.

Strictly targets ESMFold2's recurrent pair-only trunk (``C_z=256``, ``C_s=0``,
``SKIP_TRIATTN | TRANS_SWIGLU``, 48 blocks Full / 24 blocks Fast) and explicitly
**rejects** ESMFold v1 (``C_z=128``, ``C_s=1024``, ReLU, TriAttn present).
"""
from __future__ import annotations

import contextlib
from collections import OrderedDict
from dataclasses import dataclass
import functools
import inspect
import math
import sys
import threading
import types
from typing import Any, Mapping
import weakref

from ariax_formers.core.contract import (
    CallContract,
    any_value,
    bind_strict,
    bind_strict_reason,
    is_verify_declined,
    maybe_verify_output,
    one_of,
    record_decline,
    record_dispatch,
)
from ariax_formers.core.env import (
    get_env_bool,
    hoist_inference_tensors_enabled,
    native_trunk_enabled,
)
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    PATCH_SOURCE_AUTO_PTH,
    PATCH_SOURCE_EXPLICIT,
    current_patch_source,
    get_instance_patch_source,
    higher_patch_source,
    is_instance_autopatch_opted_out,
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
    is_autopatch_receiver_opted_out,
    promote_autopth_instance,
    refresh_lazy_plugin_instances,
    resolve_candidate_class,
    should_skip_lazy_autopatch,
)
from ariax_formers.plugins.boltz2 import (
    _APB_ATTRS,
    _TA_END_ATTRS,
    _TA_START_ATTRS,
    _TM_IN_ATTRS,
    _TM_OUT_ATTRS,
    _TS_ATTRS,
    _TZ_ATTRS,
    _autograd_active,
    _bf16_denoiser_enabled,
    _can_accelerate_module,
    _capture_orig_forward,
    _classify_single_mask_all_valid,
    _detect_bias_flags,
    _extract_transition,
    _extract_trimul,
    _get_bound_mask_tag,
    _get_layers,
    _get_linear,
    _get_norm,
    _get_or_build_diff_bias_proj_slab_v2,
    _get_pair_bias_hoist_cache,
    _get_sub,
    _get_workspace,
    _has_diff_precompute_op,
    _hoist_cache_get_or_compute,
    _infer_norm_eps,
    _infer_trans_factor,
    _is_pair_mask_supported_for_native,
    _is_stream_capturing_device,
    _is_swiglu_transition,
    _mask_tensor_to_binary_bool,
    _mask_tensor_version_token,
    _module_has_live_descendant_hooks,
    _norm_has_offset,
    _op_flag_bit,
    _patch_weighted_rigid_align_symbols,
    _prec_forbids_frozen_bwd,
    _prepare_cuda_bf16_inputs,
    _put_linear,
    _put_norm,
    _resolve_op_mask_flags,
    _resolve_op_mask_flags_and_class,
    _resolve_precision_mode_flags,
    _resolve_torch_plugin_precision_mode,
    _PRECISION_MODE_ATTRS,
    _restore_orig_forward,
    _restore_tensor_dtype,
    _strip_raw_apb_pair_weights,
    _supported_batch_and_masks,
    _transition_hidden_dim,
    _try_atom_swa_transformer_fwd,
    _try_diff_precompute_biases,
    _unwrap_trimul_engine,
    _wrap_weighted_rigid_align,
)

_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SLAB_OWNERS: weakref.WeakSet[Any] = weakref.WeakSet()
_MODULE_CACHES: weakref.WeakKeyDictionary[Any, list[Any]] = weakref.WeakKeyDictionary()
_SCANNED_SWA_CONTAINERS: weakref.WeakSet[Any] = weakref.WeakSet()
_STATE_LOCK = threading.RLock()


def _record_slab_owner(inst: Any, cache: Any | None = None) -> None:
    """Track *inst* (and any non-global *cache*) so ``unpatch`` evicts slabs and hooks."""
    try:
        with _STATE_LOCK:
            _SLAB_OWNERS.add(inst)
            if cache is not None:
                from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

                if cache is not GLOBAL_TORCH_SLAB_CACHE:
                    caches = _MODULE_CACHES.get(inst)
                    if caches is None:
                        _MODULE_CACHES[inst] = [cache]
                    elif all(existing is not cache for existing in caches):
                        caches.append(cache)
    except TypeError:
        pass


def _evict_module_caches(target: Any) -> None:
    """Evict cached slabs, hooks, and hoisted bias entries owned by *target*."""
    with _STATE_LOCK:
        _SLAB_OWNERS.discard(target)
        custom_caches = _MODULE_CACHES.pop(target, ())
    caches: list[Any] = list(custom_caches)
    try:
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

        if all(c is not GLOBAL_TORCH_SLAB_CACHE for c in caches):
            caches.append(GLOBAL_TORCH_SLAB_CACHE)
    except ImportError:
        pass
    seen_cache_ids: set[int] = set()
    for c in caches:
        cid = id(c)
        if cid in seen_cache_ids:
            continue
        seen_cache_ids.add(cid)
        evict_fn = getattr(c, "evict_module", None)
        if callable(evict_fn):
            try:
                evict_fn(target, remove_hook=True)
                continue
            except TypeError:
                pass
            except Exception:
                continue
        inv_fn = getattr(c, "invalidate", None)
        if callable(inv_fn):
            try:
                inv_fn(target)
            except Exception:
                pass
    try:
        from ariax_formers.plugins import boltz2 as _b2

        with _b2._DIFF_PROJ_SLAB_LOCK:
            _b2._DIFF_PROJ_SLAB_CACHE.pop(target, None)
        hcache = _b2._GLOBAL_PAIR_BIAS_CACHE
        if hcache is not None and not isinstance(hcache, _b2._FallbackPairBiasHoistCache):
            hcache.reset(target)
    except Exception:
        pass


def _call_orig_without_inference_cache(
    orig_fn: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> Any:
    """Invoke *orig_fn* for verification without mutating the caller's ``inference_cache``."""
    if "inference_cache" in kwargs:
        v_kwargs = dict(kwargs)
        v_kwargs["inference_cache"] = None
        return orig_fn(inst, *args, **v_kwargs)
    try:
        sig = inspect.signature(orig_fn)
        if "inference_cache" in sig.parameters:
            ba = sig.bind_partial(inst, *args, **kwargs)
            if "inference_cache" in ba.arguments and ba.arguments["inference_cache"] is not None:
                ba.arguments["inference_cache"] = None
                return orig_fn(*ba.args, **ba.kwargs)
    except (TypeError, ValueError):
        pass
    return orig_fn(inst, *args, **kwargs)


@dataclass(frozen=True)
class ESMFold2ModuleSpec:
    """Detected structural spec for an ESMFold2 recurrent pair-only trunk."""

    variant: str  # "full" (48) | "fast" (24) | "custom"
    n_blocks: int
    c_z: int
    c_z_mid: int
    pair_trans_hidden: int
    trans_factor: int
    op_flags: int
    norm_has_offset: bool
    eps_norm: float


def _unwrap_esmfold2_target(mod: Any) -> Any:
    """Return ``mod.trunk`` or ``mod.folding_trunk`` when given a wrapper model."""
    import torch.nn as nn

    if _get_layers(mod) is not None:
        return mod
    for attr in ("trunk", "folding_trunk"):
        trunk = getattr(mod, attr, None)
        if isinstance(trunk, nn.Module) and _get_layers(trunk) is not None:
            return trunk
    return mod


def _resolve_esmfold2_mlp_swiglu(tz: Any) -> tuple[Any, Any] | None:
    """Return ``(gate_up_proj, down_proj)`` for HF ``EsmFold2Transition.mlp`` (SwiGLU)."""
    mlp = _get_sub(tz, ("mlp",))
    if mlp is None:
        return None
    gate_up = _get_linear(mlp, ("gate_up_proj",))
    down = _get_linear(mlp, ("down_proj",))
    if (
        gate_up is not None
        and down is not None
        and int(gate_up.out_features) == 2 * int(down.in_features)
        and int(gate_up.in_features) == int(down.out_features)
    ):
        return gate_up, down
    return None


def _is_esmfold2_swiglu_transition(tz: Any) -> bool:
    return _resolve_esmfold2_mlp_swiglu(tz) is not None or _is_swiglu_transition(tz)


def _esmfold2_transition_hidden_dim(tz: Any) -> int | None:
    pair = _resolve_esmfold2_mlp_swiglu(tz)
    if pair is not None:
        return int(pair[1].in_features)
    return _transition_hidden_dim(tz)


def _extract_esmfold2_transition(dst: dict[str, Any], prefix: str, tz: Any) -> None:
    from ariax_formers.plugins.boltz2 import _get_norm, _put_linear, _put_norm

    pair = _resolve_esmfold2_mlp_swiglu(tz)
    if pair is None:
        _extract_transition(dst, prefix, tz)
        return
    gate_up, down = pair
    ln = _get_norm(tz, ("norm", "layer_norm", "ln", "norm_in"))
    _put_norm(dst, f"{prefix}.ln", ln)
    # EsmFold2SwiGLU.forward: gate, up = gate_up_proj(x).chunk(2, dim=-1); down_proj(up * silu(gate)).
    w_a, w_b = gate_up.weight.chunk(2, dim=0)
    dst[f"{prefix}.a.w"] = w_a
    dst[f"{prefix}.b.w"] = w_b
    if getattr(gate_up, "bias", None) is not None:
        b_a, b_b = gate_up.bias.chunk(2, dim=0)
        dst[f"{prefix}.a.b"] = b_a
        dst[f"{prefix}.b.b"] = b_b
    _put_linear(dst, f"{prefix}.o", down)


def detect_esmfold2_module(mod: Any) -> ESMFold2ModuleSpec | None:
    """Strictly match ESMFold2 ``C_z=256`` TriMul+SwiGLU pair-only trunk (reject ESMFold v1)."""
    from ariax_formers.torch.ops import OpFlag

    target = _unwrap_esmfold2_target(mod)
    layers = _get_layers(target)
    if layers is None:
        return None
    blk = layers[0]
    tm_out = _get_sub(blk, _TM_OUT_ATTRS)
    tm_in = _get_sub(blk, _TM_IN_ATTRS)
    tz = _get_sub(blk, _TZ_ATTRS)
    if not (tm_out and tm_in and tz):
        return None

    # Strictly reject TriAttn (ESMFold v1) and any single-track layers.
    if _get_sub(blk, _TA_START_ATTRS) is not None or _get_sub(blk, _TA_END_ATTRS) is not None:
        return None
    if _get_sub(blk, _APB_ATTRS) is not None or _get_sub(blk, _TS_ATTRS) is not None:
        return None
    if _get_sub(blk, ("seq_attn", "sequence_to_pair", "pair_to_sequence")) is not None:
        return None

    # Require SwiGLU pair transition (ESMFold v1 uses ReLU).
    if not _is_esmfold2_swiglu_transition(tz):
        return None

    o_lin = _get_linear(_unwrap_trimul_engine(tm_out), ("proj_out", "linear_z", "proj_emit", "o"))
    if o_lin is None:
        return None
    c_z = int(o_lin.out_features)
    c_z_mid = int(o_lin.in_features)
    # ESMFold2 requires C_z == 256 (strictly distinct from ESMFold v1 C_z == 128).
    if c_z != 256:
        return None
    pt_h = _esmfold2_transition_hidden_dim(tz)
    pt_hidden = int(pt_h) if pt_h is not None else 0
    if pt_hidden <= 0:
        return None

    tf = _infer_trans_factor(pt_hidden, c_z)
    if tf is None:
        return None
    flags = int(OpFlag.SKIP_TRIATTN | OpFlag.TRANS_SWIGLU)
    flags |= _detect_bias_flags(layers, has_tm=True, has_ta=False)
    n_blocks = len(layers)
    variant = "full" if n_blocks == 48 else ("fast" if n_blocks == 24 else "custom")
    return ESMFold2ModuleSpec(
        variant=variant,
        n_blocks=n_blocks,
        c_z=c_z,
        c_z_mid=c_z_mid,
        pair_trans_hidden=pt_hidden,
        trans_factor=tf,
        op_flags=flags,
        norm_has_offset=_norm_has_offset(tm_out),
        eps_norm=_infer_norm_eps(tm_out, 1e-5),
    )


def _extract_esmfold2_tensors(mod: nn.Module) -> dict[str, torch.Tensor]:
    layers = _get_layers(mod)
    assert layers is not None
    tensors: dict[str, torch.Tensor] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        _extract_trimul(tensors, f"{p}.tm_out", _get_sub(blk, _TM_OUT_ATTRS))  # type: ignore[arg-type]
        _extract_trimul(tensors, f"{p}.tm_in", _get_sub(blk, _TM_IN_ATTRS))  # type: ignore[arg-type]
        _extract_esmfold2_transition(tensors, f"{p}.tz", _get_sub(blk, _TZ_ATTRS))  # type: ignore[arg-type]
    return tensors


_ESMFOLD2_TRUNK_CONTRACT = CallContract(
    name="esmfold2.trunk",
    accepted_params={
        "z": ("z", "pair", "pair_feats", "pair_states"),
        "pair_mask": ("pair_mask", "pair_attention_mask", "mask"),
        "no_recycles": ("no_recycles", "num_recycles"),
    },
    noop_params={
        # Outside a rowpair shard, upstream FoldingTrunk.forward documents inplace as a no-op
        # (Biohub__esm/esm/models/esmfold2/layers.py:3869-3872).
        "inplace": one_of(False, True, None),
    },
    allow_unknown_kwargs=False,
)


def _rowpair_layout_active() -> bool:
    """Return True when Biohub ESMFold2 multi-GPU ``rowpair`` layout is active (zero eager imports)."""
    rp = sys.modules.get("esm.models.esmfold2.rowpair")
    if rp is None:
        return False
    fn = getattr(rp, "current_layout", None)
    if not callable(fn):
        return False
    try:
        return fn() is not None
    except Exception:
        return True


def _is_plain_instance_forward(target: Any) -> bool:
    """Return True if ``target.__dict__['forward']`` is a plain callable (no ``self`` arg)."""
    try:
        d = object.__getattribute__(target, "__dict__")
    except AttributeError:
        return False
    if not isinstance(d, dict) or "forward" not in d:
        return False
    raw = d["forward"]
    if isinstance(raw, (classmethod, staticmethod)):
        return False
    if isinstance(raw, types.MethodType) and raw.__self__ is target:
        return False
    return True


def _call_orig_unbound_or_attr(
    orig_attr: Any,
    inst: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    is_instance_attr: bool = False,
) -> Any:
    if isinstance(orig_attr, (classmethod, staticmethod)):
        return orig_attr.__get__(inst, type(inst))(*args, **kwargs)
    if is_instance_attr:
        return orig_attr(*args, **kwargs)
    return orig_attr(inst, *args, **kwargs)


def _resolve_static_recycles(
    target: Any,
    sig: inspect.Signature | None,
    raw_rec: Any,
) -> tuple[bool, int]:
    """Return ``(ok, n_passes)`` for static recycle handling (zero tensor sync)."""
    has_rec_param = sig is not None and ("no_recycles" in sig.parameters or "num_recycles" in sig.parameters)
    if raw_rec is None:
        if has_rec_param:
            cfg = getattr(target, "config", None)
            max_rec = getattr(cfg, "max_recycles", None)
            if isinstance(max_rec, int) and not isinstance(max_rec, bool) and max_rec >= 0:
                return True, max_rec + 1
        return True, 1
    if isinstance(raw_rec, int) and not isinstance(raw_rec, bool) and raw_rec >= 0:
        return True, raw_rec + 1
    return False, 1


_ESMFOLD2_MAX_BATCH = 64


def _supported_esmfold2_batch_and_masks(z: Any, *, pair_mask: Any = None) -> bool:
    if z.ndim not in (3, 4):
        return False
    bsz = 1 if z.ndim == 3 else int(z.shape[0])
    if bsz < 1 or bsz > _ESMFOLD2_MAX_BATCH:
        return False
    seq_len = int(z.shape[-2])
    if seq_len <= 0 or int(z.shape[-3]) != seq_len:
        return False
    if pair_mask is not None:
        if (
            pair_mask.ndim not in (2, 3)
            or (pair_mask.ndim == 3 and int(pair_mask.shape[0]) not in (1, bsz))
            or int(pair_mask.shape[-2]) != seq_len
            or int(pair_mask.shape[-1]) != seq_len
        ):
            return False
    return True


def _dispatch_esmfold2_trunk_call(
    self: Any,
    spec: ESMFold2ModuleSpec,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    bind_fn: Any,
    wants_self: bool,
    fallback: Any,
    active_cache: Any,
    slab_op_flags: int,
    assume_all_valid_mask: bool = False,
    eff_enable_frozen_bwd: bool = True,
    allow_inference_cache: bool = False,
) -> tuple[bool, Any]:
    """Run one accelerated ESMFold2 trunk call without mutating ``self.__dict__``.

    Returns ``(used_native, result)``.
    """
    if _rowpair_layout_active():
        record_decline("esmfold2", "trunk", "rowpair_sharded_layout")
        return False, fallback()
    import torch
    from ariax_formers.torch.build import detect_cuda_arch_id
    from ariax_formers.torch.ops import (
        ModelKind,
        OpFlag,
        _compute_pf_t0_tape_bytes,
        pack_pairformer_slab,
        resolve_pf_vram_budget_bytes,
    )

    bound = bind_strict(
        bind_fn,
        self if wants_self else None,
        args,
        kwargs,
        contract=_ESMFOLD2_TRUNK_CONTRACT,
    )
    if bound is None:
        record_decline("esmfold2", "trunk", "contract_mismatch")
        return False, fallback()
    z = bound.values.get("z")
    raw_mask = bound.values.get("pair_mask")
    if not isinstance(z, torch.Tensor):
        record_decline("esmfold2", "trunk", "non_tensor_z")
        return False, fallback()
    if raw_mask is not None and not isinstance(raw_mask, torch.Tensor):
        record_decline("esmfold2", "trunk", "non_tensor_pair_mask")
        return False, fallback()
    if z.device.type == "cuda" and z.dtype not in (torch.bfloat16, torch.float32):
        record_decline("esmfold2", "trunk", f"unsupported_dtype:{z.dtype}")
        return False, fallback()
    rec_ok, n_passes = _resolve_static_recycles(
        self, bound.signature, bound.values.get("no_recycles")
    )
    if not rec_ok:
        record_decline("esmfold2", "trunk", "unsupported_recycles")
        return False, fallback()
    pm_was_none = raw_mask is None
    if raw_mask is None:
        pair_mask = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device)
    elif (
        (raw_mask.ndim == z.ndim - 2 and tuple(raw_mask.shape) == tuple(z.shape[:-2]))
        or (z.ndim == 4 and raw_mask.ndim == 1 and int(raw_mask.shape[0]) == int(z.shape[-2]))
    ):
        rm_f = raw_mask.to(dtype=z.dtype) if raw_mask.dtype == torch.bool else raw_mask
        pair_mask = rm_f.unsqueeze(-1) * rm_f.unsqueeze(-2)
        tag = getattr(raw_mask, "_afm_mask_kind", None)
        if isinstance(tag, str):
            try:
                pair_mask._afm_mask_kind = tag  # type: ignore[attr-defined]
            except (AttributeError, TypeError):
                pass
    else:
        if raw_mask.dtype == torch.bool:
            pair_mask = raw_mask.to(dtype=z.dtype)
            tag = getattr(raw_mask, "_afm_mask_kind", None)
            if isinstance(tag, str):
                try:
                    pair_mask._afm_mask_kind = tag  # type: ignore[attr-defined]
                except (AttributeError, TypeError):
                    pass
        else:
            pair_mask = raw_mask
    if not _supported_esmfold2_batch_and_masks(z, pair_mask=pair_mask):
        record_decline("esmfold2", "trunk", "unsupported_batch_or_mask_shape")
        return False, fallback()
    if _autograd_active(torch) and pair_mask.requires_grad:
        record_decline("esmfold2", "trunk", "pair_mask_requires_grad")
        return False, fallback()
    ok, acc_reason = _can_accelerate_module(self, z, allow_frozen_input_grad=eff_enable_frozen_bwd)
    if not ok:
        record_decline("esmfold2", "trunk", acc_reason or "module_ineligible")
        return False, fallback()
    save_for_bwd = bool(eff_enable_frozen_bwd and _autograd_active(torch) and z.requires_grad)
    mask_flags, mask_class = _resolve_op_mask_flags_and_class(
        pair_mask=pair_mask,
        pair_mask_was_none=pm_was_none,
        assume_all_valid_mask=assume_all_valid_mask,
        has_seq_mask=False,
        allow_separable_padded=False,
        allow_uncached_inference_scan=True,
    )
    if not _is_pair_mask_supported_for_native(mask_class):
        record_decline("esmfold2", "trunk", f"unsupported_pair_mask:{mask_class}")
        return False, fallback()
    if z.device.type == "mps":
        if self.training or (_autograd_active(torch) and not save_for_bwd):
            record_decline("esmfold2", "trunk", "mps_training_or_grad_disabled")
            return False, fallback()
        mps_op = "pairformer_fwd" if save_for_bwd else "pair_only_fwd"
        if is_verify_declined("esmfold2", mps_op, self):
            record_decline("esmfold2", "trunk", "verify_mismatch_cached")
            return False, fallback()
        try:
            from ariax_formers.metal import _mps_dispatch

            mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                "esmfold2",
                self,
                {"z": z, "pair_mask": pair_mask, "_n_passes": n_passes},
                weights=_extract_esmfold2_tensors(self),
                n_blocks=spec.n_blocks,
                op_flags=slab_op_flags,
                eps=spec.eps_norm,
                norm_has_offset=spec.norm_has_offset,
                allow_frozen_input_grad=save_for_bwd,
            )
        except Exception:
            mps_res = None
        if mps_res is None:
            record_decline(
                "esmfold2",
                "trunk",
                "mps_frozen_bwd_unsupported" if save_for_bwd else "mps_unsupported",
            )
            return False, fallback()

        def _mps_verify_fallback() -> Any:
            with torch.no_grad():
                return fallback()

        out_m = maybe_verify_output(
            "esmfold2",
            mps_op,
            self,
            _mps_verify_fallback if save_for_bwd else fallback,
            mps_res,
        )
        if is_verify_declined("esmfold2", mps_op, self):
            return False, fallback() if save_for_bwd else out_m
        record_dispatch("esmfold2", mps_op, "mps")
        return True, out_m
    if z.device.type == "cuda":
        arch_raw = detect_cuda_arch_id(z.device)
        if arch_raw is None:
            record_decline("esmfold2", "trunk", "unsupported_cuda_arch")
            return False, fallback()
        eff_arch = int(arch_raw)
    else:
        eff_arch = 0
    call_flags = slab_op_flags | mask_flags
    if mask_flags != int(OpFlag.MASK_ALL_VALID):
        call_flags |= int(OpFlag.MASK_PRESERVE_INVALID_RESIDUAL)
    orig_z_dtype = z.dtype
    cast_bf16 = z.device.type == "cuda" and z.dtype == torch.float32
    z_in = z.to(dtype=torch.bfloat16) if cast_bf16 else z
    pair_mask_in = (
        pair_mask.to(dtype=torch.bfloat16)
        if cast_bf16 and pair_mask.dtype != torch.bfloat16
        else pair_mask
    )
    try:
        _record_slab_owner(self, active_cache)
        entry = active_cache.get_or_build(
            self,
            list(self.parameters()),
            device=z.device,
            arch_id=eff_arch,
            precision_policy="bf16_ref" if z.device.type == "cpu" else "bf16",
            model_kind=int(ModelKind.ESMFOLD2),
            op_flags=slab_op_flags,
            allow_inference_cache=bool(allow_inference_cache),
            builder=lambda: pack_pairformer_slab(
                _extract_esmfold2_tensors(self),
                device=z.device,
                model_kind=int(ModelKind.ESMFOLD2),
                op_flags=slab_op_flags,
                n_blocks=spec.n_blocks,
                c_z=spec.c_z,
                c_z_mid=spec.c_z_mid,
                c_s=0,
                c_m=0,
                h_tri=0,
                d_tri=0,
                h_s=0,
                d_s=0,
                h_m=0,
                d_m=0,
                trans_factor=spec.trans_factor,
                eps_norm=spec.eps_norm,
                norm_has_offset=spec.norm_has_offset,
                arch_id=eff_arch,
                attn_mask_bias=-1e9,
            ),
        )
        ws = _get_workspace(z_in.device)
        z_cur = z_in
        if save_for_bwd:
            if is_verify_declined("esmfold2", "pairformer_fwd", self):
                record_decline("esmfold2", "trunk", "verify_mismatch_cached")
                return False, fallback()
            empty_s_dtype = torch.bfloat16 if z_in.dtype == torch.float32 else z_in.dtype
            empty_s = torch.empty((0,), dtype=empty_s_dtype, device=z_in.device)
            empty_sm = torch.empty((0,), dtype=z_in.dtype, device=z_in.device)
            pf_flags = call_flags & ~int(OpFlag.SINGLE_APB)
            if z_in.device.type == "cuda":
                bsz = int(z_in.shape[0]) if z_in.ndim == 4 else 1
                min_t0 = _compute_pf_t0_tape_bytes(
                    num_blocks=spec.n_blocks,
                    seq_len=int(z_in.shape[-2]),
                    c_z=spec.c_z,
                    b_samples=bsz,
                ) * n_passes
                budget_b = resolve_pf_vram_budget_bytes(
                    "auto", z_in.device, min_t0_bytes=min_t0
                )
                pass_budget_b = (
                    (budget_b // n_passes) if (budget_b > 0 and n_passes > 1) else budget_b
                )
            else:
                pass_budget_b = 0
            for _ in range(n_passes):
                _, z_cur, _ = torch.ops.ariax_formers.pairformer_fwd(
                    empty_s, z_cur, empty_sm, pair_mask_in, entry.slab, ws,
                    int(ModelKind.ESMFOLD2), pf_flags, spec.n_blocks, spec.c_z_mid,
                    0, 0, 0, 0, spec.pair_trans_hidden, 0,
                    spec.eps_norm, -1e9, spec.norm_has_offset, True, pass_budget_b,
                )
            if z_cur.dtype != orig_z_dtype:
                z_cur = z_cur.to(dtype=orig_z_dtype)

            def _pf_verify_fallback() -> Any:
                with torch.no_grad():
                    return fallback()

            out = maybe_verify_output(
                "esmfold2", "pairformer_fwd", self, _pf_verify_fallback, z_cur
            )
            if is_verify_declined("esmfold2", "pairformer_fwd", self):
                return False, fallback()
            record_dispatch("esmfold2", "pairformer_fwd", z.device.type)
            return True, out
        else:
            if is_verify_declined("esmfold2", "pair_only_fwd", self):
                record_decline("esmfold2", "trunk", "verify_mismatch_cached")
                return False, fallback()
            for _ in range(n_passes):
                z_cur, _ = torch.ops.ariax_formers.pair_only_fwd(
                    z_cur, pair_mask_in, entry.slab, ws,
                    int(ModelKind.ESMFOLD2), call_flags, spec.n_blocks, spec.c_z_mid,
                    0, 0, spec.pair_trans_hidden,
                    spec.eps_norm, spec.norm_has_offset, False,
                )
            if z_cur.dtype != orig_z_dtype:
                z_cur = z_cur.to(dtype=orig_z_dtype)
            out = maybe_verify_output("esmfold2", "pair_only_fwd", self, fallback, z_cur)
            if is_verify_declined("esmfold2", "pair_only_fwd", self):
                return False, out
            record_dispatch("esmfold2", "pair_only_fwd", z.device.type)
            return True, out
    except (RuntimeError, NotImplementedError, ValueError, TypeError):
        record_decline("esmfold2", "trunk", "native_op_error")
        return False, fallback()


def patch_module(
    mod: Any,
    *,
    strict: bool = False,
    cache: Any | None = None,
    assume_all_valid_mask: bool = False,
    enable_frozen_bwd: bool = True,
    precision_mode: str = "exact",
    allow_inference_cache: bool = False,
) -> PatchResult:
    """Attach a reversible zero-patch wrapper onto an ESMFold2 pair trunk (or HF ``.trunk``)."""
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    prec_flags = _resolve_precision_mode_flags(precision_mode)
    eff_enable_frozen_bwd = bool(enable_frozen_bwd) and not _prec_forbids_frozen_bwd(prec_flags)
    target = _unwrap_esmfold2_target(mod)
    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    if is_instance_method_patched(target, "forward", owner_plugin="esmfold2"):
        if not promote_autopth_instance(
            target, "esmfold2", auto_instances=_AUTO_PATCHED_INSTANCES, lock=_STATE_LOCK, unpatch_fn=unpatch_module
        ):
            return PatchResult("esmfold2", active=True, reason="already_patched", patched_symbols=(f"{type(target).__name__}.forward",))
    elif target in _ORIGINAL_INST_FORWARDS:
        _ORIGINAL_INST_FORWARDS.pop(target, None)
    if is_instance_method_patched(target, "forward"):
        return PatchResult("esmfold2", active=False, reason="already_owned_by_other_plugin")
    spec = detect_esmfold2_module(target)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match ESMFold2 C_z=256 TriMul+SwiGLU trunk")
        return PatchResult("esmfold2", active=False, reason="structural_signature_mismatch")
    slab_op_flags = spec.op_flags | prec_flags
    is_plain_inst_attr = _is_plain_instance_forward(target)

    _ORIGINAL_INST_FORWARDS[target] = _capture_orig_forward(target)

    def _make_inst_wrapper(orig_attr: Any) -> Any:
        bind_fn = orig_attr.__func__ if isinstance(orig_attr, (classmethod, staticmethod)) else orig_attr
        wants_self = (not isinstance(orig_attr, staticmethod)) and (not is_plain_inst_attr)

        def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            _, out = _dispatch_esmfold2_trunk_call(
                self,
                spec,
                args,
                kwargs,
                bind_fn=bind_fn,
                wants_self=wants_self,
                fallback=lambda: _call_orig_unbound_or_attr(
                    orig_attr, self, args, kwargs, is_instance_attr=is_plain_inst_attr
                ),
                active_cache=active_cache,
                slab_op_flags=slab_op_flags,
                assume_all_valid_mask=assume_all_valid_mask,
                eff_enable_frozen_bwd=eff_enable_frozen_bwd,
                allow_inference_cache=allow_inference_cache,
            )
            return out

        return _wrapped

    installed = patch_instance_method(target, "forward", _make_inst_wrapper, owner_plugin="esmfold2", strict=False)
    if not installed:
        _ORIGINAL_INST_FORWARDS.pop(target, None)
        return PatchResult("esmfold2", active=False, reason="already_owned_by_other_plugin")
    if cache is not None and active_cache is not GLOBAL_TORCH_SLAB_CACHE:
        _record_slab_owner(target, active_cache)
    return PatchResult(
        "esmfold2",
        active=True,
        reason=f"patched_{spec.variant}",
        patched_symbols=(f"{type(target).__name__}.forward",),
    )


def unpatch_module(mod: Any) -> PatchResult:
    target = _unwrap_esmfold2_target(mod)
    orig = _ORIGINAL_INST_FORWARDS.pop(target, None)
    restored = unpatch_instance_method(target, "forward", "esmfold2")
    fwd_still_patched = is_instance_method_patched(target, "forward")
    if not restored and fwd_still_patched:
        with _STATE_LOCK:
            _AUTO_PATCHED_INSTANCES.discard(target)
        return PatchResult("esmfold2", active=False, reason="owned_by_other_plugin")
    try:
        from ariax_formers.plugins import boltz2 as _b2

        _b2._reset_diff_graph_runner(target)
    except Exception:
        pass
    try:
        from ariax_formers.plugins.esmc import _rematerialize_esmfold2_slab_backing as _remat

        _remat(target)
    except Exception:
        pass
    with _STATE_LOCK:
        was_slab_owner = target in _SLAB_OWNERS or target in _MODULE_CACHES
    if orig is None and not restored and not was_slab_owner:
        return PatchResult("esmfold2", active=False, reason="not_patched")
    if (
        not restored
        and orig is not None
        and not fwd_still_patched
        and can_fallback_restore_forward(target, "esmfold2")
    ):
        _restore_orig_forward(target, orig)
    _evict_module_caches(target)
    return PatchResult("esmfold2", active=False, reason="unpatched")


class ESMFold2Plugin(UpstreamPlugin):
    name = "esmfold2"
    trigger_modules = (
        "esmfold2.model.trunk",
        "esm.models.esmfold2",
        "esm.models.esmfold2.layers",
        "transformers.models.esmfold2.modeling_esmfold2",
        "transformers.models.esmfold2.modeling_esmfold2_common",
        "transformers.models.esmfold2.generation_esmfold2",
        "transformers.models.esm.modeling_esmfold",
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

        import importlib

        prev_cfg = (self._enable_frozen_bwd, self._precision_mode, self._allow_inference_cache)
        if should_apply_config:
            self._enable_frozen_bwd = bool(enable_frozen_bwd)
            self._precision_mode = eff_precision_mode
            self._allow_inference_cache = bool(allow_inference_cache)
        config_changed = already_active and should_apply_config and (
            (self._enable_frozen_bwd, self._precision_mode, self._allow_inference_cache) != prev_cfg
        )
        patched: list[str] = []
        existing_syms = set(self._patched_symbols)
        seen_classes: set[int] = set()
        found_any = False
        saw_explicit_api = False
        # A later import can reveal new classes after an explicit install.
        install_source = higher_patch_source(prev_source, eff_source)
        with patch_source_scope(install_source), PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in (
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2PairUpdateStack"),
                ("transformers.models.esmfold2.modeling_esmfold2", "FoldingTrunk"),
                ("transformers.models.esmfold2.modeling_esmfold2_common", "FoldingTrunk"),
                ("esmfold2.model.trunk", "PairTrunk"),
                ("esmfold2.model.trunk", "FoldingTrunk"),
                ("esm.models.esmfold2", "PairTrunk"),
                ("esm.models.esmfold2.layers", "FoldingTrunk"),
                ("transformers.models.esm.modeling_esmfold", "EsmFoldingTrunk"),
            ):
                if (
                    mod_name == "transformers.models.esm.modeling_esmfold"
                    and PATCH_MANAGER.is_installing("hf_esmfold")
                ):
                    continue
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
                    continue

                def _make_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        target = _unwrap_esmfold2_target(inst)
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip or (
                            target is not inst and is_autopatch_receiver_opted_out(target, cls_src)
                        ):
                            return orig_fn(inst, *args, **kwargs)
                        if (
                            detect_esmfold2_module(inst) is not None
                            and not is_instance_method_patched(target, "forward")
                        ):
                            if (
                                target in _ORIGINAL_INST_FORWARDS
                                and not is_instance_method_patched(target, "forward", owner_plugin=self.name)
                            ):
                                _ORIGINAL_INST_FORWARDS.pop(target, None)
                            # The target may be a child without a class patch of its own.
                            with patch_source_scope(cls_src):
                                res = patch_module(
                                    inst,
                                    enable_frozen_bwd=self._enable_frozen_bwd,
                                    precision_mode=self._precision_mode,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                with _STATE_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(target)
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
                patched.append(sym)

            # Hook Biohub & HuggingFace ESMFold2 DiffusionTransformer, +-64 SWA atom stacks, and Kabsch SVD.
            for mod_name, cls_name in (
                ("esm.models.esmfold2.layers", "DiffusionTransformer"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2DiffusionTransformer"),
                ("transformers.models.esmfold2.modeling_esmfold2_common", "DiffusionTransformer"),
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
                    continue

                def _make_ef2_diff_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_ef2_diff_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if is_instance_method_patched(inst, "forward"):
                            return orig_fn(inst, *args, **kwargs)
                        with patch_source_scope(cls_src):
                            handled, out = _dispatch_esmfold2_diff_call(
                                inst, orig_fn, args, kwargs, plugin_name=self.name, _invoke_fallback=False
                            )
                        if handled:
                            return out
                        return orig_fn(inst, *args, **kwargs)
                    return _cls_ef2_diff_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_ef2_diff_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                if sym not in existing_syms:
                    self._patched_symbols.append(sym)
                    existing_syms.add(sym)
                patched.append(sym)

            # Structural + explicit class discovery for Biohub / HF +-64 SWA atom stacks.
            swa_targets: list[tuple[str, str]] = [
                ("esm.models.esmfold2.layers", "SWAAtomTransformer"),
                ("esm.models.esmfold2.layers", "AtomEncoder"),
                ("esm.models.esmfold2.layers", "AtomDecoder"),
                ("esm.models.esmfold2.layers", "AtomTransformer"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2AtomEncoder"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2AtomDecoder"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2AtomLayer"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2AtomAttentionEncoder"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2AtomAttentionDecoder"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2AtomTransformer"),
                ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2SWAAtomTransformer"),
                ("transformers.models.esmfold2.modeling_esmfold2", "SWAAtomTransformer"),
                ("transformers.models.esmfold2.modeling_esmfold2_common", "SWAAtomTransformer"),
                ("transformers.models.esmfold2.modeling_esmfold2_common", "AtomEncoder"),
                ("transformers.models.esmfold2.modeling_esmfold2_common", "AtomDecoder"),
            ]
            _ef2_pkg_prefixes = ("esm.models.esmfold2", "transformers.models.esmfold2")
            for scan_mod_name in (
                "esm.models.esmfold2",
                "esm.models.esmfold2.layers",
                "transformers.models.esmfold2.modeling_esmfold2",
                "transformers.models.esmfold2.modeling_esmfold2_common",
                "transformers.models.esmfold2.modeling_esmfold2_atom",
            ):
                if should_skip_candidate_module(scan_mod_name):
                    saw_explicit_api = True
                    continue
                try:
                    scan_mod = importlib.import_module(scan_mod_name)
                except (ImportError, ModuleNotFoundError):
                    continue
                for attr_name, obj in list(vars(scan_mod).items()):
                    if not isinstance(obj, type) or not hasattr(obj, "forward"):
                        continue
                    obj_mod = str(getattr(obj, "__module__", "") or "")
                    if obj_mod != scan_mod.__name__ and not obj_mod.startswith(_ef2_pkg_prefixes):
                        continue
                    low = attr_name.lower()
                    if "atom" in low or "swa" in low or "window" in low or "sliding" in low:
                        pair = (scan_mod_name, attr_name)
                        if pair not in swa_targets:
                            swa_targets.append(pair)

            swa_patched_count = 0
            for mod_name, cls_name in swa_targets:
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
                    swa_patched_count += 1
                    continue
                if cur_owner is not None and cur_owner != self.name:
                    continue

                def _make_ef2_swa_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_ef2_swa_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if is_instance_method_patched(inst, "forward"):
                            return orig_fn(inst, *args, **kwargs)
                        handled = False
                        out: Any = None
                        try:
                            if detect_esmfold2_atom_swa_module(inst) is not None:
                                with patch_source_scope(cls_src):
                                    handled, out = _dispatch_esmfold2_atom_swa_call(
                                        inst, orig_fn, args, kwargs, plugin_name=self.name, _invoke_fallback=False
                                    )
                            else:
                                with patch_source_scope(cls_src):
                                    _lazy_patch_child_swa_modules(inst, plugin_name=self.name)
                        except Exception:
                            handled = False
                        if handled:
                            return out
                        return orig_fn(inst, *args, **kwargs)
                    return _cls_ef2_swa_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_ef2_swa_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                if sym not in existing_syms:
                    self._patched_symbols.append(sym)
                    existing_syms.add(sym)
                patched.append(sym)
                swa_patched_count += 1
            if swa_patched_count == 0 and found_any and get_env_bool("AFM_VERBOSE"):
                print(
                    f"[ariax-formers:esmfold2] No SWA atom classes matched during patch() "
                    f"(checked {len(swa_targets)} targets).",
                    file=sys.stderr,
                    flush=True,
                )

            wra_candidates = (
                ("esm.models.esmfold2.layers", "_weighted_rigid_align"),
                ("esm.models.esmfold2.layers", "weighted_rigid_align"),
                ("transformers.models.esmfold2.modeling_esmfold2", "_weighted_rigid_align"),
                ("transformers.models.esmfold2.generation_esmfold2", "_weighted_rigid_align"),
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
                existing_syms.update(kabsch_added)
                patched.extend(kabsch_added)

            dsh_mod_name = "transformers.models.esmfold2.modeling_esmfold2_common"
            if should_skip_candidate_module(dsh_mod_name):
                saw_explicit_api = True
                dsh_mod = None
            else:
                try:
                    dsh_mod = importlib.import_module(dsh_mod_name)
                except (ImportError, ModuleNotFoundError):
                    dsh_mod = None
            dsh_cls = getattr(dsh_mod, "DiffusionStructureHead", None) if dsh_mod is not None else None
            if isinstance(dsh_cls, type):
                if should_skip_candidate_module(dsh_mod_name, target_cls=dsh_cls):
                    saw_explicit_api = True
                else:
                    raw_dsh_attr = next(
                        (
                            base.__dict__["_weighted_rigid_align"]
                            for base in dsh_cls.__mro__
                            if "_weighted_rigid_align" in base.__dict__
                        ),
                        None,
                    )
                    dsh_callable = (
                        raw_dsh_attr.__func__
                        if isinstance(raw_dsh_attr, staticmethod)
                        else raw_dsh_attr
                    )
                    sym = f"{dsh_mod_name}.DiffusionStructureHead._weighted_rigid_align"
                    cur_owner = PATCH_MANAGER.get_owner(dsh_cls, "_weighted_rigid_align")
                    if callable(dsh_callable) and (
                        cur_owner is None or (cur_owner == self.name and sym not in existing_syms)
                    ):
                        def _make_dsh_wra(orig_desc: Any) -> Any:
                            if isinstance(orig_desc, staticmethod):
                                return staticmethod(_wrap_weighted_rigid_align(orig_desc.__func__, self.name))
                            return _wrap_weighted_rigid_align(orig_desc, self.name)

                        PATCH_MANAGER.patch_attr_with(
                            dsh_cls,
                            "_weighted_rigid_align",
                            _make_dsh_wra,
                            owner_plugin=self.name,
                            allow_same_owner=True,
                        )
                        if sym not in existing_syms:
                            self._patched_symbols.append(sym)
                            existing_syms.add(sym)
                        patched.append(sym)
                        found_any = True
                    elif cur_owner == self.name:
                        found_any = True

        if not found_any and not already_active:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            reason = "esmfold2_not_installed"
            if strict:
                raise RuntimeError(f"ESMFold2 plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)

        def _cleanup(inst: Any) -> None:
            _ORIGINAL_INST_FORWARDS.pop(inst, None)
            try:
                from ariax_formers.plugins import boltz2 as _b2

                _b2._reset_diff_graph_runner(inst)
            except Exception:
                pass
            _evict_module_caches(inst)

        def _refresh_auto(**kw: Any) -> int:
            n = refresh_lazy_plugin_instances(
                self.name,
                auto_instances=_AUTO_PATCHED_INSTANCES,
                lock=_STATE_LOCK,
                extra_registries=(_ORIGINAL_INST_FORWARDS, _SLAB_OWNERS, _MODULE_CACHES),
                unpatch_fn=unpatch_module,
                cleanup_autopth=_cleanup,
                **kw,
            )
            if n:
                with _STATE_LOCK:
                    _SCANNED_SWA_CONTAINERS.clear()
            return n

        self._active = True
        finalize_plugin_provenance(
            self,
            eff_source=eff_source,
            prev_source=prev_source,
            upgrading_source=upgrading_source,
            config_changed=config_changed,
            refresh_fn=_refresh_auto,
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
        with _STATE_LOCK:
            seen_ids: set[int] = set()
            insts: list[Any] = []
            for obj in (
                *list(_AUTO_PATCHED_INSTANCES),
                *list(_SLAB_OWNERS),
                *list(_MODULE_CACHES.keys()),
            ):
                # Direct patch_module() callers can own slabs too. Their caches
                # stay registered until the corresponding unpatch_module().
                if (
                    obj not in _AUTO_PATCHED_INSTANCES
                    and get_instance_patch_source(obj, "forward") == PATCH_SOURCE_EXPLICIT
                ):
                    continue
                oid = id(obj)
                if oid not in seen_ids:
                    seen_ids.add(oid)
                    insts.append(obj)
            _AUTO_PATCHED_INSTANCES.clear()
            _SCANNED_SWA_CONTAINERS.clear()
        for inst in insts:
            unpatch_module(inst)
        try:
            from ariax_formers.plugins import boltz2 as _b2

            for inst in insts:
                if not is_instance_method_patched(inst, "forward") or is_instance_method_patched(
                    inst, "forward", owner_plugin=self.name
                ):
                    _b2._reset_diff_graph_runner(inst)
        except Exception:
            pass
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        self._clear_patch_source()
        return PatchResult(self.name, active=False, reason="unpatched")


# ---------------------------------------------------------------------------
# Standalone Layer-2 ESMFold2 DiffusionTransformer & +-64 SWA Atom stacks
# ---------------------------------------------------------------------------

def _is_zero_ef2_beta(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return float(v) == 0.0
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(v, torch_mod.Tensor):
        # Never read meta tensors or trigger GPU->CPU syncs (CUDA/MPS/other non-CPU) on the hot path.
        if (
            v.numel() != 1
            or bool(getattr(v, "is_meta", False))
            or bool(getattr(v, "is_cuda", False))
            or getattr(getattr(v, "device", None), "type", None) != "cpu"
        ):
            return False
        try:
            return float(v.detach().item()) == 0.0
        except Exception:
            return False
    return False


def _is_supported_ef2_inference_cache(v: Any) -> bool:
    if v is None:
        return True
    if not isinstance(v, Mapping):
        return False
    if "pair_bias_rows" in v:
        return False
    return True


_EF2_DIFF_NOOP_PARAMS: dict[str, Any] = {
    "use_cache": one_of(None, False),
    "return_intermediates": one_of(None, False),
    "output_attentions": one_of(None, False),
    "output_hidden_states": one_of(None, False),
    "return_dict": one_of(None, False),
    "return_attention": one_of(None, False),
    "chunk_size": any_value,
    "inplace_safe": one_of(None, False, True),
    "enable_efficient_fusion": one_of(None, False, True),
    "use_checkpoint": one_of(None, False),
    "activation_checkpointing": one_of(None, False),
    "gradient_checkpointing": one_of(None, False),
    "use_reentrant": one_of(None, False, True),
    "causal": one_of(None, False),
    "n_queries": None,
    "n_keys": None,
    "position_embeddings": None,
    "rope": None,
    "sequence_id": None,
    "pair_mask": None,
    "cache_position": None,
    "past_key_values": None,
    "past_key_value": None,
    "multiplicity": lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= 1,
    "beta": _is_zero_ef2_beta,
    "num_diffusion_samples": lambda v: v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 1),
    "inference_cache": _is_supported_ef2_inference_cache,
}

_EF2_DIFF_TRANSFORMER_CONTRACT = CallContract(
    name="esmfold2.diff_transformer",
    accepted_params={
        "a": ("a", "x", "hidden_states", "single_repr"),
        "s_cond": (
            "s_cond",
            "s",
            "s_c",
            "cond",
            "conditioning",
            "single_conditioning",
            "single_cond",
            "token_hidden_states",
            "single_states",
        ),
        "z_bias": ("z_bias", "z", "pair_bias", "attention_bias", "attention_biases", "bias", "pair_repr", "pair_states"),
        "seq_mask": ("seq_mask", "mask", "attention_mask", "token_mask", "padding_mask"),
    },
    noop_params=_EF2_DIFF_NOOP_PARAMS,
    allow_unknown_kwargs=False,
)

# HF EsmFold2DiffusionTransformer uses (token_hidden_states, single_states, pair_states, ...).
_EF2_DIFF_TRANSFORMER_TOKEN_A_CONTRACT = CallContract(
    name="esmfold2.diff_transformer.token_a",
    accepted_params={
        "a": ("a", "x", "hidden_states", "single_repr", "token_hidden_states"),
        "s_cond": (
            "s_cond",
            "s",
            "s_c",
            "cond",
            "conditioning",
            "single_conditioning",
            "single_cond",
            "single_states",
        ),
        "z_bias": ("z_bias", "z", "pair_bias", "attention_bias", "attention_biases", "bias", "pair_repr", "pair_states"),
        "seq_mask": ("seq_mask", "mask", "attention_mask", "token_mask", "padding_mask"),
    },
    noop_params=_EF2_DIFF_NOOP_PARAMS,
    allow_unknown_kwargs=False,
)


def _select_ef2_diff_contract(orig_fn: Any) -> CallContract:
    try:
        params = inspect.signature(orig_fn).parameters
    except (TypeError, ValueError):
        return _EF2_DIFF_TRANSFORMER_CONTRACT
    if "token_hidden_states" in params and "single_states" in params and "hidden_states" not in params:
        return _EF2_DIFF_TRANSFORMER_TOKEN_A_CONTRACT
    return _EF2_DIFF_TRANSFORMER_CONTRACT

_EF2_ATOM_SWA_CONTRACT = CallContract(
    name="esmfold2.atom_swa",
    accepted_params={
        "a": ("a", "x", "hidden_states"),
        "mod_6way": ("mod_6way", "c_l", "c", "adaln_mod", "cond"),
        "rope_cos": ("rope_cos", "cos"),
        "rope_sin": ("rope_sin", "sin"),
        "atom_mask": ("atom_mask", "mask"),
    },
    noop_params={
        "use_cache": one_of(None, False),
        "output_attentions": one_of(None, False),
        "return_dict": one_of(None, False),
        "chunk_size": any_value,
        "inplace_safe": one_of(None, False, True),
    },
    allow_unknown_kwargs=False,
)

# HF transformers 5.27.1 EsmFold2AtomLayer:
# (hidden_states, atom_conditioning, attention_mask, position_embeddings=(cos, sin)) -> Tensor
_EF2_ATOM_SWA_HF_CONTRACT = CallContract(
    name="esmfold2.atom_swa.hf",
    accepted_params={
        "a": ("hidden_states", "a", "x"),
        "atom_conditioning": ("atom_conditioning", "c_l", "cond"),
        "attention_mask": ("attention_mask", "atom_mask", "mask"),
        "position_embeddings": ("position_embeddings",),
    },
    noop_params={
        "use_cache": one_of(None, False),
        "output_attentions": one_of(None, False),
        "output_hidden_states": one_of(None, False),
        "return_dict": one_of(None, False),
        "chunk_size": any_value,
        "inplace_safe": one_of(None, False, True),
    },
    allow_unknown_kwargs=False,
)


# Biohub esm.models.esmfold2.layers.SWAAtomTransformer:
# (q_l, c_l, attention_params, return_intermediates=False, inference_cache=None) -> Tensor | tuple[Tensor, list[Tensor]]
_EF2_ATOM_SWA_BIOHUB_CONTRACT = CallContract(
    name="esmfold2.atom_swa.biohub",
    accepted_params={
        "a": ("q_l", "a", "x", "hidden_states"),
        "c_l": ("c_l", "c", "cond"),
        "attention_params": ("attention_params",),
    },
    noop_params={
        "return_intermediates": one_of(None, False),
        "inference_cache": _is_supported_ef2_inference_cache,
    },
    allow_unknown_kwargs=False,
)


def _select_ef2_atom_swa_contract(orig_fn: Any) -> CallContract:
    try:
        params = inspect.signature(orig_fn).parameters
    except (TypeError, ValueError):
        return _EF2_ATOM_SWA_CONTRACT
    if "attention_params" in params and "c_l" in params:
        return _EF2_ATOM_SWA_BIOHUB_CONTRACT
    if "atom_conditioning" in params and "position_embeddings" in params:
        return _EF2_ATOM_SWA_HF_CONTRACT
    return _EF2_ATOM_SWA_CONTRACT


@dataclass(frozen=True)
class ESMFold2DiffSpec:
    """Detected structural spec for an ESMFold2 ``DiffusionTransformer``."""

    n_blocks: int
    c_s: int
    c_z: int
    h_s: int
    d_s: int
    single_trans_hidden: int
    trans_factor: int
    eps_norm: float
    precomputed_bias: bool
    dialect: str = "legacy"  # "legacy" | "biohub" | "hf"
    has_q_bias: bool = False
    has_go_bias: bool = False
    returns_tuple: bool = False
    c_s_cond: int = 0

    def __post_init__(self) -> None:
        if self.c_s_cond <= 0:
            object.__setattr__(self, "c_s_cond", int(self.c_s))


@dataclass(frozen=True)
class ESMFold2AtomSWASpec:
    """Detected structural spec for an ESMFold2 ``+-64`` SWA + 3D RoPE Atom stack."""

    n_blocks: int
    c_atom: int
    h_s: int
    d_s: int
    half_window: int
    single_trans_hidden: int
    eps_norm: float
    dialect: str = "biohub"  # "biohub" | "hf"
    has_qk_norm: bool = False
    has_q_bias: bool = False
    has_go_bias: bool = False
    has_gate: bool = False
    has_rope_3d: bool = True


_SWA_ADALN6_ATTRS = ("adaln_modulation", "adaLN_modulation", "adaln_linear", "adaln6", "mod_proj", "mod")
_SWA_UNSUPPORTED_ROPE = frozenset({"interleaved", "complex", "alibi", "xpos", "yarn", "sinusoidal"})
_SWA_SUPPORTED_ROPE = frozenset({"", "none", "rot_half", "half_d", "full_d", "3d", "neox", "esmfold2", "rope3d"})
_SWA_SUPPORTED_ACTS = frozenset({"", "none", "gate_first", "value_first", "swiglu", "silu", "swish"})


def _get_diff_layers(mod: Any) -> Any | None:
    import torch.nn as nn

    for attr in ("blocks", "layers"):
        sub = getattr(mod, attr, None)
        if isinstance(sub, nn.ModuleList) and len(sub) > 0:
            return sub
    return None


def _is_biohub_functional_adaln(obj: Any) -> bool:
    """Return True for Biohub functional ``AdaptiveLayerNorm`` (1D ``s_scale`` + ``s_gate`` + ``s_shift``)."""
    import torch

    if obj is None:
        return False
    ln_sub = _get_norm(obj, ("ln_s", "norm_s", "layer_norm_s", "layernorm_s", "s_norm", "cond_norm", "norm"))
    if ln_sub is not None:
        return False
    raw_scale = getattr(obj, "s_scale", None)
    s_gate = _get_linear(obj, ("s_gate",))
    s_shift = _get_linear(obj, ("s_shift",))
    return (
        isinstance(raw_scale, torch.Tensor)
        and raw_scale.ndim == 1
        and s_gate is not None
        and s_shift is not None
    )


def _get_ef2_adaln_parts(obj: Any) -> tuple[Any | None, Any | None, Any | None]:
    import torch

    if obj is None:
        return None, None, None
    if _is_biohub_functional_adaln(obj):
        # Biohub layers.py:617-633: s_scale is the 1D LayerNorm weight for F.layer_norm(s, ...),
        # s_gate is the sigmoid gate linear (gamma), and s_shift is the shift linear (beta).
        return getattr(obj, "s_scale"), _get_linear(obj, ("s_gate",)), _get_linear(obj, ("s_shift",))
    ln_s = _get_norm(obj, ("ln_s", "norm_s", "layer_norm_s", "layernorm_s", "s_norm", "cond_norm", "norm"))
    gamma: Any = _get_linear(obj, ("gamma", "proj_gamma", "linear_s", "s_scale", "gate_proj", "s_gate"))
    if gamma is None:
        raw_scale = getattr(obj, "s_scale", None)
        if isinstance(raw_scale, torch.Tensor):
            gamma = raw_scale
    beta = _get_linear(obj, ("beta", "proj_beta", "linear_s_nobias", "s_bias", "shift_proj", "s_shift"))
    return ln_s, gamma, beta


def _ef2_gamma_dims(gamma: Any, default_c_s: int) -> tuple[int, int] | None:
    import torch
    import torch.nn as nn

    if isinstance(gamma, nn.Linear):
        return int(gamma.in_features), int(gamma.out_features)
    if isinstance(gamma, torch.Tensor):
        if gamma.ndim == 2:
            return int(gamma.shape[1]), int(gamma.shape[0])
        if gamma.ndim == 1 and int(gamma.shape[0]) == default_c_s:
            return int(gamma.shape[0]), int(gamma.shape[0])
    return None


def _validate_ef2_biohub_adaln(
    ad: Any,
    og: Any,
    *,
    c_s: int,
    c_s_cond: int | None,
    eps: float | None,
) -> tuple[int, float] | None:
    import torch

    if ad is None or og is None:
        return None
    ln_s, gamma, beta = _get_ef2_adaln_parts(ad)
    gdims = _ef2_gamma_dims(gamma, c_s)
    if ln_s is None or gdims is None or beta is None:
        return None
    if beta.bias is not None:
        return None
    cand_cond, g_out = gdims
    if g_out != c_s or int(beta.in_features) != cand_cond or int(beta.out_features) != c_s:
        return None
    if c_s_cond is not None and cand_cond != c_s_cond:
        return None
    if int(og.in_features) != cand_cond or int(og.out_features) != c_s:
        return None
    if isinstance(ln_s, torch.Tensor):
        if ln_s.ndim != 1 or int(ln_s.shape[0]) != cand_cond:
            return None
        if getattr(ad, "s_scale_bias", None) is not None:
            return None
        d_model_attr = getattr(ad, "d_model", None)
        d_cond_attr = getattr(ad, "d_cond", None)
        if d_model_attr is not None and int(d_model_attr) != c_s:
            return None
        if d_cond_attr is not None and int(d_cond_attr) != cand_cond:
            return None
    else:
        if getattr(ln_s, "bias", None) is not None:
            return None
    a_norm = getattr(ad, "a_norm", None)
    if a_norm is not None and (getattr(a_norm, "weight", None) is not None or getattr(a_norm, "bias", None) is not None):
        return None
    cur_eps = float(getattr(ln_s, "eps", getattr(ad, "eps", 1e-5)))
    if eps is not None and not math.isclose(cur_eps, eps, rel_tol=1e-6, abs_tol=1e-12):
        return None
    return cand_cond, cur_eps


def _detect_biohub_esmfold2_diff(mod: Any) -> ESMFold2DiffSpec | None:
    import torch.nn as nn

    attn_blocks = getattr(mod, "attn_blocks", None)
    trans_blocks = getattr(mod, "transition_blocks", None)
    if not (
        isinstance(attn_blocks, nn.ModuleList)
        and isinstance(trans_blocks, nn.ModuleList)
        and len(attn_blocks) > 0
        and len(attn_blocks) == len(trans_blocks)
    ):
        return None
    c_s = 0
    c_z = 0
    h_s = 0
    d_s = 0
    c_s_cond: int | None = None
    st_hidden = 0
    tf = 0
    eps: float | None = None
    precomp = False
    has_q_bias = False
    has_go_bias = False
    mod_eps = float(getattr(mod, "eps", 1e-5))
    for blk_idx, (attn_b, trans_b) in enumerate(zip(attn_blocks, trans_blocks)):
        kb = getattr(attn_b, "_kernel_backend", None)
        if kb not in (None, "fused"):
            return None
        q_lin = _get_linear(attn_b, ("q_proj", "proj_q", "linear_q"))
        kv_lin = _get_linear(attn_b, ("kv_proj", "proj_kv"))
        k_lin = _get_linear(attn_b, ("k_proj", "proj_k", "linear_k"))
        v_lin = _get_linear(attn_b, ("v_proj", "proj_v", "linear_v"))
        g_lin = _get_linear(attn_b, ("g_proj", "gate_proj", "proj_g", "linear_g"))
        o_lin = _get_linear(attn_b, ("out_proj", "o_proj", "proj_o", "linear_o"))
        if q_lin is None or g_lin is None or o_lin is None:
            return None
        if kv_lin is None and (k_lin is None or v_lin is None):
            return None
        if kv_lin is not None and kv_lin.bias is not None:
            return None
        if kv_lin is None and ((k_lin is not None and k_lin.bias is not None) or (v_lin is not None and v_lin.bias is not None)):
            return None
        b_cs = int(q_lin.in_features)
        b_hd = int(q_lin.out_features)
        if b_cs <= 0 or b_hd <= 0 or int(o_lin.in_features) != b_hd or int(o_lin.out_features) != b_cs:
            return None
        if int(g_lin.in_features) != b_cs or int(g_lin.out_features) != b_hd:
            return None
        if kv_lin is not None and (int(kv_lin.in_features) != b_cs or int(kv_lin.out_features) != 2 * b_hd):
            return None
        if kv_lin is None and (
            k_lin is None or v_lin is None
            or int(k_lin.in_features) != b_cs or int(k_lin.out_features) != b_hd
            or int(v_lin.in_features) != b_cs or int(v_lin.out_features) != b_hd
        ):
            return None
        z_lin = _get_linear(attn_b, ("proj_z", "linear_z", "pair_bias_proj", "z", "b_proj"))
        b_hs = int(getattr(attn_b, "num_heads", getattr(attn_b, "n_heads", getattr(attn_b, "no_heads", 0))) or 0)
        if b_hs <= 0 and z_lin is not None:
            b_hs = int(z_lin.out_features)
        if b_hs <= 0 or (b_hd % b_hs) != 0:
            return None
        b_ds = b_hd // b_hs
        attn_scale = getattr(attn_b, "scale", None)
        if isinstance(attn_scale, (int, float)) and not isinstance(attn_scale, bool):
            if not math.isclose(float(attn_scale), b_ds ** -0.5, rel_tol=1e-5, abs_tol=1e-7):
                return None
        b_precomp = z_lin is None
        b_cz = 0
        if not b_precomp:
            assert z_lin is not None
            if z_lin.bias is not None or int(z_lin.out_features) != b_hs or int(z_lin.in_features) <= 0:
                return None
            b_cz = int(z_lin.in_features)
        b_q_bias = q_lin.bias is not None
        b_go_bias = (g_lin.bias is not None) or (o_lin.bias is not None)

        a_adaln = _get_sub(attn_b, ("adaln", "condition_norm", "norm_a"))
        t_adaln = _get_sub(trans_b, ("adaln", "condition_norm", "norm_a"))
        a_og = _get_linear(attn_b, ("out_gate", "output_gate", "og", "proj_og"))
        t_og = _get_linear(trans_b, ("output_gate", "out_gate", "og", "proj_og"))
        a_val = _validate_ef2_biohub_adaln(a_adaln, a_og, c_s=b_cs, c_s_cond=c_s_cond, eps=eps)
        if a_val is None:
            return None
        b_cond, b_eps = a_val
        t_val = _validate_ef2_biohub_adaln(t_adaln, t_og, c_s=b_cs, c_s_cond=b_cond, eps=b_eps)
        if t_val is None:
            return None
        if not b_precomp:
            ln_z = _get_norm(attn_b, ("norm_z", "layer_norm_z", "ln_z", "pair_norm"))
            if ln_z is not None:
                z_eps = float(getattr(ln_z, "eps", mod_eps))
                if not math.isclose(z_eps, b_eps, rel_tol=1e-6, abs_tol=1e-12):
                    return None

        lin_swish = _get_linear(trans_b, ("lin_swish", "gate_up_proj", "w12", "fc_in", "fc12"))
        lin_out = _get_linear(trans_b, ("lin_out", "down_proj", "w3", "fc3", "linear_o"))
        if lin_swish is not None and lin_out is not None:
            if (
                lin_swish.bias is not None
                or lin_out.bias is not None
                or int(lin_swish.in_features) != b_cs
                or int(lin_out.out_features) != b_cs
                or int(lin_swish.out_features) != 2 * int(lin_out.in_features)
            ):
                return None
            b_st_h = int(lin_out.in_features)
        else:
            ta = _get_linear(trans_b, ("fc1", "w_a", "linear_a", "a"))
            tb = _get_linear(trans_b, ("fc2", "w_b", "linear_b", "b"))
            to = _get_linear(trans_b, ("fc3", "w_out", "linear_o", "o"))
            if ta is None or tb is None or to is None:
                return None
            if (
                int(ta.in_features) != b_cs
                or int(tb.in_features) != b_cs
                or int(ta.out_features) != int(tb.out_features)
                or int(to.in_features) != int(ta.out_features)
                or int(to.out_features) != b_cs
            ):
                return None
            b_st_h = int(ta.out_features)
        if b_st_h <= 0 or (b_st_h % b_cs) != 0:
            return None
        b_tf = b_st_h // b_cs
        if b_tf not in (2, 4):
            return None

        if blk_idx == 0:
            c_s, c_z, h_s, d_s = b_cs, b_cz, b_hs, b_ds
            c_s_cond, st_hidden, tf, eps = b_cond, b_st_h, b_tf, b_eps
            precomp, has_q_bias, has_go_bias = b_precomp, b_q_bias, b_go_bias
        elif (
            b_cs != c_s
            or b_cz != c_z
            or b_hs != h_s
            or b_ds != d_s
            or b_cond != c_s_cond
            or b_st_h != st_hidden
            or b_tf != tf
            or b_precomp != precomp
            or b_q_bias != has_q_bias
            or b_go_bias != has_go_bias
        ):
            return None
    assert c_s_cond is not None and eps is not None
    return ESMFold2DiffSpec(
        n_blocks=len(attn_blocks),
        c_s=c_s,
        c_z=c_z,
        h_s=h_s,
        d_s=d_s,
        single_trans_hidden=st_hidden,
        trans_factor=tf,
        eps_norm=eps,
        precomputed_bias=precomp,
        dialect="biohub",
        has_q_bias=has_q_bias,
        has_go_bias=has_go_bias,
        returns_tuple=True,
        c_s_cond=c_s_cond,
    )


def _detect_hf_esmfold2_diff(mod: Any) -> ESMFold2DiffSpec | None:
    layers = _get_diff_layers(mod)
    if layers is None:
        return None
    blk = layers[0]
    attn = _get_sub(blk, ("self_attn", "attention", "attention_pair_bias"))
    mlp = _get_sub(blk, ("mlp",))
    in_ln = _get_sub(blk, ("input_layernorm",))
    post_ln = _get_sub(blk, ("post_attention_layernorm",))
    attn_gate = _get_linear(blk, ("attn_gate", "output_gate", "out_gate"))
    mlp_gate = _get_linear(blk, ("mlp_gate", "output_gate", "out_gate"))
    if None in (attn, mlp, in_ln, post_ln, attn_gate, mlp_gate):
        return None
    q_lin = _get_linear(attn, ("q_proj", "proj_q", "linear_q"))
    k_lin = _get_linear(attn, ("k_proj", "proj_k", "linear_k"))
    v_lin = _get_linear(attn, ("v_proj", "proj_v", "linear_v"))
    g_lin = _get_linear(attn, ("gate_proj", "g_proj", "proj_g", "linear_g"))
    o_lin = _get_linear(attn, ("o_proj", "out_proj", "proj_o", "linear_o"))
    gate_up = _get_linear(mlp, ("gate_up_proj", "lin_swish", "w12", "fc12"))
    down = _get_linear(mlp, ("down_proj", "lin_out", "w3"))
    if None in (q_lin, k_lin, v_lin, g_lin, o_lin, gate_up, down):
        return None
    assert q_lin is not None and o_lin is not None and gate_up is not None and down is not None
    c_s = int(q_lin.in_features)
    hd = int(q_lin.out_features)
    if c_s <= 0 or hd <= 0 or int(o_lin.in_features) != hd or int(o_lin.out_features) != c_s:
        return None
    if int(gate_up.out_features) != 2 * int(down.in_features):
        return None
    st_hidden = int(down.in_features)
    if st_hidden <= 0 or (st_hidden % c_s) != 0:
        return None
    tf = st_hidden // c_s
    if tf not in (2, 4):
        return None
    z_lin = _get_linear(blk, ("pair_bias_proj", "proj_z", "linear_z")) or _get_linear(attn, ("pair_bias_proj", "proj_z", "linear_z"))
    h_s = int(getattr(attn, "num_heads", getattr(attn, "n_heads", getattr(attn, "no_heads", 0))) or 0)
    if h_s <= 0 and z_lin is not None:
        h_s = int(z_lin.out_features)
    if h_s <= 0 or (hd % h_s) != 0:
        return None
    d_s = hd // h_s
    ln_s, gamma, beta = _get_ef2_adaln_parts(in_ln)
    # HF EsmFold2DiffusionTransformer check (do not reject beta.bias here; Biohub-only guard lives in _validate_ef2_biohub_adaln).
    gdims = _ef2_gamma_dims(gamma, c_s)
    if ln_s is None or gdims is None or beta is None:
        return None
    c_s_cond, g_out = gdims
    if g_out != c_s or int(beta.in_features) != c_s_cond or int(beta.out_features) != c_s:
        return None
    c_z = int(z_lin.in_features) if z_lin is not None else 0
    eps = float(getattr(ln_s, "eps", getattr(mod, "eps", 1e-5)))
    return ESMFold2DiffSpec(
        n_blocks=len(layers),
        c_s=c_s,
        c_z=c_z,
        h_s=h_s,
        d_s=d_s,
        single_trans_hidden=st_hidden,
        trans_factor=tf,
        eps_norm=eps,
        precomputed_bias=(z_lin is None),
        dialect="hf",
        has_q_bias=q_lin.bias is not None,
        has_go_bias=(g_lin.bias is not None) or (o_lin.bias is not None),
        returns_tuple=False,
        c_s_cond=c_s_cond,
    )


def detect_esmfold2_diff_module(mod: Any) -> ESMFold2DiffSpec | None:
    """Detect Legacy, Biohub ``esm``, or HF ``transformers.models.esmfold2`` ``DiffusionTransformer``."""
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return None
    bh = _detect_biohub_esmfold2_diff(mod)
    if bh is not None:
        return bh
    hf = _detect_hf_esmfold2_diff(mod)
    if hf is not None:
        return hf
    layers = _get_diff_layers(mod)
    if layers is None:
        return None
    blk = layers[0]
    attn = _get_sub(blk, ("attention", "attention_pair_bias", "self_attn"))
    trans = _get_sub(blk, ("transition", "transition_s", "conditioned_transition"))
    if attn is None or trans is None:
        return None
    q_lin = _get_linear(attn, ("proj_q", "linear_q", "q", "q_proj"))
    k_lin = _get_linear(attn, ("proj_k", "linear_k", "k", "k_proj"))
    v_lin = _get_linear(attn, ("proj_v", "linear_v", "v", "v_proj"))
    g_lin = _get_linear(attn, ("proj_g", "linear_g", "g", "g_proj"))
    o_lin = _get_linear(attn, ("proj_o", "linear_o", "o", "o_proj"))
    z_lin = _get_linear(attn, ("proj_z", "linear_z", "z", "b_proj"))
    if None in (q_lin, k_lin, v_lin, g_lin, o_lin):
        return None
    assert q_lin is not None and o_lin is not None
    c_s = int(q_lin.in_features)
    hd = int(q_lin.out_features)
    if c_s <= 0 or hd <= 0 or int(o_lin.in_features) != hd or int(o_lin.out_features) != c_s:
        return None
    h_s = int(getattr(attn, "num_heads", getattr(attn, "n_heads", getattr(attn, "no_heads", 0))))
    if h_s <= 0 and z_lin is not None:
        h_s = int(z_lin.out_features)
    if h_s <= 0 or (hd % h_s) != 0:
        return None
    d_s = hd // h_s
    c_z = int(z_lin.in_features) if z_lin is not None else 0
    a_adaln = _get_sub(attn, ("adaln", "condition_norm", "norm_a"))
    t_adaln = _get_sub(trans, ("adaln", "condition_norm", "norm_a"))
    t_og = _get_linear(trans, ("og", "proj_og", "linear_og", "output_gate"))
    a_og = _get_linear(attn, ("og", "proj_og", "linear_og", "output_gate"))
    if a_adaln is None or t_adaln is None or t_og is None or a_og is None:
        return None
    t_a = _get_linear(trans, ("fc1", "w_a", "linear_a", "proj_a", "a"))
    t_b = _get_linear(trans, ("fc2", "w_b", "linear_b", "proj_b", "b"))
    t_o = _get_linear(trans, ("fc3", "w_out", "linear_o", "proj_out", "o"))
    if t_a is None or t_b is None or t_o is None:
        return None
    st_hidden = int(t_a.out_features)
    if st_hidden <= 0 or (st_hidden % c_s) != 0:
        return None
    tf = st_hidden // c_s
    if tf not in (2, 4):
        return None
    eps = float(getattr(mod, "eps", getattr(attn, "eps", 1e-5)))
    return ESMFold2DiffSpec(
        n_blocks=len(layers),
        c_s=c_s,
        c_z=c_z,
        h_s=h_s,
        d_s=d_s,
        single_trans_hidden=st_hidden,
        trans_factor=tf,
        eps_norm=eps,
        precomputed_bias=(z_lin is None),
        dialect="legacy",
        has_q_bias=q_lin.bias is not None,
        has_go_bias=(g_lin.bias is not None) or (o_lin.bias is not None),
        returns_tuple=False,
        c_s_cond=c_s,
    )


def _extract_ef2_adaln(dst: dict[str, Any], prefix: str, adaln: Any) -> None:
    import torch
    import torch.nn as nn

    ln_s, gamma, beta = _get_ef2_adaln_parts(adaln)
    if isinstance(ln_s, torch.Tensor):
        dst[f"{prefix}.ln_s.w"] = ln_s
    else:
        _put_norm(dst, f"{prefix}.ln_s", ln_s)
    if isinstance(gamma, nn.Linear):
        _put_linear(dst, f"{prefix}.gamma", gamma)
    elif isinstance(gamma, torch.Tensor):
        if gamma.ndim == 2:
            dst[f"{prefix}.gamma.w"] = gamma
        elif gamma.ndim == 1:
            dst[f"{prefix}.gamma.w"] = torch.diag(gamma.detach().float()).to(dtype=gamma.dtype)
        s_scale_b = getattr(adaln, "s_scale_bias", None)
        if isinstance(s_scale_b, torch.Tensor):
            dst[f"{prefix}.gamma.b"] = s_scale_b
    _put_linear(dst, f"{prefix}.beta", beta)


def _extract_ef2_diff_tensors(mod: Any, spec: ESMFold2DiffSpec) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if spec.dialect == "biohub":
        for i, (attn, trans) in enumerate(zip(mod.attn_blocks, mod.transition_blocks)):
            p = f"b{i}"
            if not spec.precomputed_bias:
                _put_norm(out, f"{p}.apb.ln_z", _get_norm(attn, ("norm_z", "layer_norm_z", "ln_z", "pair_norm")))
                _put_linear(out, f"{p}.apb.z", _get_linear(attn, ("proj_z", "linear_z", "pair_bias_proj", "z", "b_proj")))
            _put_linear(out, f"{p}.apb.q", _get_linear(attn, ("q_proj", "proj_q", "linear_q")))
            kv_lin = _get_linear(attn, ("kv_proj", "proj_kv"))
            if kv_lin is not None:
                wk, wv = kv_lin.weight.chunk(2, dim=0)
                out[f"{p}.apb.k.w"] = wk
                out[f"{p}.apb.v.w"] = wv
                if kv_lin.bias is not None:
                    bk, bv = kv_lin.bias.chunk(2, dim=0)
                    out[f"{p}.apb.k.b"] = bk
                    out[f"{p}.apb.v.b"] = bv
            else:
                _put_linear(out, f"{p}.apb.k", _get_linear(attn, ("k_proj", "proj_k", "linear_k")))
                _put_linear(out, f"{p}.apb.v", _get_linear(attn, ("v_proj", "proj_v", "linear_v")))
            _put_linear(out, f"{p}.apb.g", _get_linear(attn, ("g_proj", "gate_proj", "proj_g", "linear_g")))
            _put_linear(out, f"{p}.apb.o", _get_linear(attn, ("out_proj", "o_proj", "proj_o", "linear_o")))
            _put_linear(out, f"{p}.apb.og", _get_linear(attn, ("out_gate", "output_gate", "og", "proj_og")))
            _extract_ef2_adaln(out, f"{p}.apb.adaln", _get_sub(attn, ("adaln", "condition_norm", "norm_a")))

            lin_swish = _get_linear(trans, ("lin_swish", "gate_up_proj", "w12", "fc_in", "fc12"))
            lin_out = _get_linear(trans, ("lin_out", "down_proj", "w3", "fc3", "linear_o"))
            if lin_swish is not None and lin_out is not None:
                wa, wb = lin_swish.weight.chunk(2, dim=0)
                out[f"{p}.ct.a.w"] = wa
                out[f"{p}.ct.b.w"] = wb
                if lin_swish.bias is not None:
                    ba, bb = lin_swish.bias.chunk(2, dim=0)
                    out[f"{p}.ct.a.b"] = ba
                    out[f"{p}.ct.b.b"] = bb
                _put_linear(out, f"{p}.ct.o", lin_out)
            else:
                _put_linear(out, f"{p}.ct.a", _get_linear(trans, ("fc1", "w_a", "linear_a", "a")))
                _put_linear(out, f"{p}.ct.b", _get_linear(trans, ("fc2", "w_b", "linear_b", "b")))
                _put_linear(out, f"{p}.ct.o", _get_linear(trans, ("fc3", "w_out", "linear_o", "o")))
            _put_linear(out, f"{p}.ct.og", _get_linear(trans, ("output_gate", "out_gate", "og", "proj_og")))
            _extract_ef2_adaln(out, f"{p}.ct.adaln", _get_sub(trans, ("adaln", "condition_norm", "norm_a")))
        return out

    layers = _get_diff_layers(mod)
    assert layers is not None
    if spec.dialect == "hf":
        for i, blk in enumerate(layers):
            p = f"b{i}"
            attn = _get_sub(blk, ("self_attn", "attention", "attention_pair_bias"))
            mlp = _get_sub(blk, ("mlp",))
            assert attn is not None and mlp is not None
            if not spec.precomputed_bias:
                _put_norm(out, f"{p}.apb.ln_z", _get_norm(blk, ("pair_norm", "norm_z")) or _get_norm(attn, ("pair_norm", "norm_z")))
                _put_linear(out, f"{p}.apb.z", _get_linear(blk, ("pair_bias_proj", "proj_z", "linear_z")) or _get_linear(attn, ("pair_bias_proj", "proj_z", "linear_z")))
            _put_linear(out, f"{p}.apb.q", _get_linear(attn, ("q_proj", "proj_q", "linear_q")))
            _put_linear(out, f"{p}.apb.k", _get_linear(attn, ("k_proj", "proj_k", "linear_k")))
            _put_linear(out, f"{p}.apb.v", _get_linear(attn, ("v_proj", "proj_v", "linear_v")))
            _put_linear(out, f"{p}.apb.g", _get_linear(attn, ("gate_proj", "g_proj", "proj_g", "linear_g")))
            _put_linear(out, f"{p}.apb.o", _get_linear(attn, ("o_proj", "out_proj", "proj_o", "linear_o")))
            _put_linear(out, f"{p}.apb.og", _get_linear(blk, ("attn_gate", "output_gate", "out_gate")))
            _extract_ef2_adaln(out, f"{p}.apb.adaln", _get_sub(blk, ("input_layernorm",)))

            gate_up = _get_linear(mlp, ("gate_up_proj", "lin_swish", "w12", "fc12"))
            down = _get_linear(mlp, ("down_proj", "lin_out", "w3"))
            assert gate_up is not None and down is not None
            wa, wb = gate_up.weight.chunk(2, dim=0)
            out[f"{p}.ct.a.w"] = wa
            out[f"{p}.ct.b.w"] = wb
            if gate_up.bias is not None:
                ba, bb = gate_up.bias.chunk(2, dim=0)
                out[f"{p}.ct.a.b"] = ba
                out[f"{p}.ct.b.b"] = bb
            _put_linear(out, f"{p}.ct.o", down)
            _put_linear(out, f"{p}.ct.og", _get_linear(blk, ("mlp_gate", "output_gate", "out_gate")))
            _extract_ef2_adaln(out, f"{p}.ct.adaln", _get_sub(blk, ("post_attention_layernorm",)))
        return out

    for i, blk in enumerate(layers):
        p = f"b{i}"
        attn = _get_sub(blk, ("attention", "attention_pair_bias", "self_attn"))
        trans = _get_sub(blk, ("transition", "transition_s", "conditioned_transition"))
        assert attn is not None and trans is not None
        if not spec.precomputed_bias:
            _put_norm(out, f"{p}.apb.ln_z", _get_norm(attn, ("norm_z", "layer_norm_z", "ln_z")))
            _put_linear(out, f"{p}.apb.z", _get_linear(attn, ("proj_z", "linear_z", "z", "b_proj")))
        _put_linear(out, f"{p}.apb.q", _get_linear(attn, ("proj_q", "linear_q", "q", "q_proj")))
        _put_linear(out, f"{p}.apb.k", _get_linear(attn, ("proj_k", "linear_k", "k", "k_proj")))
        _put_linear(out, f"{p}.apb.v", _get_linear(attn, ("proj_v", "linear_v", "v", "v_proj")))
        _put_linear(out, f"{p}.apb.g", _get_linear(attn, ("proj_g", "linear_g", "g", "g_proj")))
        _put_linear(out, f"{p}.apb.o", _get_linear(attn, ("proj_o", "linear_o", "o", "o_proj")))
        _put_linear(out, f"{p}.apb.og", _get_linear(attn, ("og", "proj_og", "linear_og", "output_gate")))
        _extract_ef2_adaln(out, f"{p}.apb.adaln", _get_sub(attn, ("adaln", "condition_norm", "norm_a")))
        _put_linear(out, f"{p}.ct.a", _get_linear(trans, ("fc1", "w_a", "linear_a", "proj_a", "a")))
        _put_linear(out, f"{p}.ct.b", _get_linear(trans, ("fc2", "w_b", "linear_b", "proj_b", "b")))
        _put_linear(out, f"{p}.ct.o", _get_linear(trans, ("fc3", "w_out", "linear_o", "proj_out", "o")))
        _put_linear(out, f"{p}.ct.og", _get_linear(trans, ("og", "proj_og", "linear_og", "output_gate")))
        _extract_ef2_adaln(out, f"{p}.ct.adaln", _get_sub(trans, ("adaln", "condition_norm", "norm_a")))
    return out


def _diff_has_pair_norm_bias(inst: Any, spec: ESMFold2DiffSpec) -> bool:
    """Return True if any attention block defines a ``pair_norm``/``ln_z`` bias (zero GPU sync)."""
    if spec.dialect == "biohub":
        for attn_b in inst.attn_blocks:
            ln_z = _get_norm(attn_b, ("norm_z", "layer_norm_z", "ln_z", "pair_norm"))
            if ln_z is not None and getattr(ln_z, "bias", None) is not None:
                return True
        return False
    layers = _get_diff_layers(inst)
    if layers is None:
        return False
    if spec.dialect == "hf":
        for blk in layers:
            attn = _get_sub(blk, ("self_attn", "attention", "attention_pair_bias"))
            ln_z = _get_norm(blk, ("pair_norm", "norm_z")) or _get_norm(attn, ("pair_norm", "norm_z"))
            if ln_z is not None and getattr(ln_z, "bias", None) is not None:
                return True
        return False
    for blk in layers:
        attn = _get_sub(blk, ("attention", "attention_pair_bias", "self_attn"))
        ln_z = _get_norm(attn, ("norm_z", "layer_norm_z", "ln_z", "pair_norm"))
        if ln_z is not None and getattr(ln_z, "bias", None) is not None:
            return True
    return False


def _get_swa_mod_linear(obj: Any) -> Any | None:
    import torch.nn as nn

    lin = _get_linear(obj, _SWA_ADALN6_ATTRS)
    if lin is not None:
        return lin
    for attr in _SWA_ADALN6_ATTRS:
        sub = getattr(obj, attr, None)
        if not isinstance(sub, nn.Sequential):
            continue
        found: nn.Linear | None = None
        ok = True
        for child in sub:
            if isinstance(child, nn.Linear):
                if found is not None:
                    ok = False
                    break
                found = child
            elif not isinstance(child, (nn.SiLU, nn.Identity)):
                ok = False
                break
        if ok and found is not None:
            return found
    return None


def _swa_resolve_half_window(mod: Any, blk: Any, attn: Any | None) -> int | None:
    objs: list[Any] = []
    mod_cls_low = type(mod).__name__.lower()
    for o in (mod, blk, attn):
        if o is None:
            continue
        objs.append(o)
        acfg = getattr(o, "atom_config", None)
        if acfg is not None:
            objs.append(acfg)
        cfg = getattr(o, "config", None)
        if cfg is not None:
            objs.append(cfg)
            if acfg is None:
                if "decoder" in mod_cls_low:
                    sub_cfg = getattr(cfg, "atom_decoder_config", None)
                elif "encoder" in mod_cls_low:
                    sub_cfg = getattr(cfg, "atom_encoder_config", None)
                else:
                    sub_cfg = None
                if sub_cfg is not None:
                    objs.append(sub_cfg)
    resolved: set[int] = set()
    for attr in ("half_window", "swa_half_window"):
        for o in objs:
            hw_attr = getattr(o, attr, None)
            if hw_attr is not None:
                if isinstance(hw_attr, bool) or not isinstance(hw_attr, int) or hw_attr <= 0:
                    return -1
                resolved.add(int(hw_attr))
    for l_attr, r_attr in (
        ("left_window", "right_window"),
        ("sliding_window_left", "sliding_window_right"),
        ("window_left", "window_right"),
    ):
        for o in objs:
            lw = getattr(o, l_attr, None)
            rw = getattr(o, r_attr, None)
            if lw is not None or rw is not None:
                if (
                    isinstance(lw, bool) or isinstance(rw, bool)
                    or not isinstance(lw, int) or not isinstance(rw, int)
                    or lw <= 0 or lw != rw
                ):
                    return -1
                resolved.add(int(lw))
    for attr in (
        "window_size",
        "sliding_window",
        "local_window",
        "swa_window",
        "atom_window_size",
        "atom_sliding_window",
        "swa_window_size",
        "attn_window",
        "local_window_size",
    ):
        for o in objs:
            win_attr = getattr(o, attr, None)
            if win_attr is not None:
                if isinstance(win_attr, (tuple, list)) and len(win_attr) == 2:
                    lw, rw = win_attr
                    if (
                        isinstance(lw, bool) or isinstance(rw, bool)
                        or not isinstance(lw, int) or not isinstance(rw, int)
                        or lw <= 0 or lw != rw
                    ):
                        return -1
                    resolved.add(int(lw))
                elif isinstance(win_attr, bool) or not isinstance(win_attr, int) or win_attr <= 0:
                    return -1
                else:
                    resolved.add(int(win_attr) // 2 if int(win_attr) >= 128 else int(win_attr))
    if not resolved:
        return None
    if len(resolved) > 1:
        return -1
    return next(iter(resolved))


def _swa_rope_convention_supported(mod: Any, blk: Any, attn: Any) -> bool:
    for obj in (mod, blk, attn):
        for attr in ("rope_style", "rope_convention", "rope_layout", "rope_type"):
            val = getattr(obj, attr, None)
            if val is None:
                continue
            s_val = str(val).strip().lower()
            if s_val in _SWA_UNSUPPORTED_ROPE or (s_val and s_val not in _SWA_SUPPORTED_ROPE):
                return False
        if bool(getattr(obj, "rope_interleaved", False)):
            return False
    return True


def _swa_inspect_block(mod: Any, blk: Any) -> dict[str, Any] | None:
    import torch

    attn = _get_sub(blk, ("self_attn", "attention", "attn"))
    mlp = _get_sub(blk, ("mlp", "transition", "ffn"))
    if attn is None or mlp is None:
        return None
    if not _swa_rope_convention_supported(mod, blk, attn):
        return None
    mod_lin = _get_swa_mod_linear(blk)
    if mod_lin is None:
        mod_lin = _get_swa_mod_linear(mod)
    if mod_lin is None:
        if not (bool(getattr(blk, "use_ada_ln_zero", False)) or bool(getattr(mod, "use_ada_ln_zero", False))):
            return None
    qkvg_lin = _get_linear(attn, ("qkvg_proj", "proj_qkvg", "qkvg"))
    qkv_lin = _get_linear(attn, ("qkv_proj", "qkv", "proj_qkv", "Wqkv"))
    q_lin = _get_linear(attn, ("q_proj", "proj_q", "linear_q", "q"))
    k_lin = _get_linear(attn, ("k_proj", "proj_k", "linear_k", "k"))
    v_lin = _get_linear(attn, ("v_proj", "proj_v", "linear_v", "v"))
    g_lin = _get_linear(attn, ("gate_proj", "g_proj", "proj_g", "g"))
    o_lin = _get_linear(attn, ("out_proj", "o_proj", "proj_o", "o"))
    if o_lin is None:
        return None
    if qkvg_lin is not None:
        if qkvg_lin.bias is not None:
            return None
        c_atom = int(qkvg_lin.in_features)
        if int(qkvg_lin.out_features) % 4 != 0:
            return None
        hd = int(qkvg_lin.out_features) // 4
        has_q_bias = False
        has_go_bias = o_lin.bias is not None
        has_gate = True
    elif qkv_lin is not None:
        if qkv_lin.bias is not None:
            return None
        c_atom = int(qkv_lin.in_features)
        if int(qkv_lin.out_features) % 3 != 0:
            return None
        hd = int(qkv_lin.out_features) // 3
        has_q_bias = False
        has_go_bias = (g_lin is not None and g_lin.bias is not None) or (o_lin.bias is not None)
        has_gate = g_lin is not None
    elif q_lin is not None and k_lin is not None and v_lin is not None:
        if k_lin.bias is not None or v_lin.bias is not None:
            return None
        c_atom = int(q_lin.in_features)
        hd = int(q_lin.out_features)
        if (
            int(k_lin.in_features) != c_atom or int(k_lin.out_features) != hd
            or int(v_lin.in_features) != c_atom or int(v_lin.out_features) != hd
        ):
            return None
        has_q_bias = q_lin.bias is not None
        has_go_bias = (g_lin is not None and g_lin.bias is not None) or (o_lin.bias is not None)
        has_gate = g_lin is not None
    else:
        return None
    if c_atom <= 0 or hd <= 0 or int(o_lin.in_features) != hd or int(o_lin.out_features) != c_atom:
        return None
    if c_atom != hd:
        return None
    if g_lin is not None and (int(g_lin.in_features) != c_atom or int(g_lin.out_features) != hd):
        return None
    if mod_lin is not None and int(mod_lin.out_features) != 6 * c_atom:
        return None
    # HF EsmFold2AtomLayer and Biohub SWAAtomBlock use parameterless RMSNorm matching atom_swa_transformer_fwd.
    for ln_attr in ("input_layernorm", "post_attention_layernorm", "attn_norm", "ffn_norm"):
        ln_mod = getattr(blk, ln_attr, None)
        if ln_mod is not None:
            if ln_attr in ("attn_norm", "ffn_norm") and "rms" not in type(ln_mod).__name__.lower():
                return None
            ln_w = getattr(ln_mod, "weight", None)
            ln_b = getattr(ln_mod, "bias", None)
            if ln_w is not None or ln_b is not None:
                return None
    h_s = int(getattr(attn, "num_heads", getattr(attn, "n_heads", getattr(mod, "num_heads", 0))) or 0)
    if h_s <= 0:
        for cfg_src in (
            attn,
            getattr(attn, "atom_config", None),
            getattr(blk, "atom_config", None),
            getattr(mod, "atom_config", None),
            getattr(attn, "config", None),
            getattr(mod, "config", None),
        ):
            if cfg_src is None:
                continue
            cand_h = int(getattr(cfg_src, "num_attention_heads", getattr(cfg_src, "num_heads", 0)) or 0)
            if cand_h > 0:
                h_s = cand_h
                break
            cand_hd = int(getattr(cfg_src, "head_dim", 0) or 0)
            if cand_hd > 0 and (hd % cand_hd) == 0:
                h_s = hd // cand_hd
                break
    if h_s <= 0 or (hd % h_s) != 0:
        return None
    d_s = hd // h_s
    if d_s <= 0 or (d_s % 2) != 0:
        return None
    attn_scale = getattr(attn, "scale", None)
    if attn_scale is not None and not math.isclose(float(attn_scale), d_s ** -0.5, rel_tol=1e-6, abs_tol=1e-9):
        return None
    qn = getattr(attn, "q_norm", None)
    kn = getattr(attn, "k_norm", None)
    if (qn is None) != (kn is None):
        return None
    if qn is not None and kn is not None:
        # Compact CUDA SWA runs parameterless Q/K RMSNorm (no learned scale/bias).
        if not (isinstance(qn, torch.nn.Module) and isinstance(kn, torch.nn.Module)):
            return None
        for nm in (qn, kn):
            nm_cls = type(nm).__name__.lower()
            if isinstance(nm, torch.nn.LayerNorm) or ("layernorm" in nm_cls and "rms" not in nm_cls):
                return None
            if getattr(nm, "weight", None) is not None or getattr(nm, "bias", None) is not None:
                return None
            if any(True for _ in nm.parameters()):
                return None
        has_qk_norm = True
    elif hasattr(attn, "use_qk_rmsnorm") or hasattr(attn, "use_qk_norm"):
        has_qk_norm = bool(getattr(attn, "use_qk_rmsnorm", False) or getattr(attn, "use_qk_norm", False))
    elif _get_linear(attn, ("Wqkv",)) is not None:
        # Biohub SWA3DRoPEAttention always applies functional qk_norm(x) = F.rms_norm(x, (head_dim,)).
        has_qk_norm = True
    else:
        has_qk_norm = False
    act_name = str(
        getattr(mlp, "activation_name", getattr(mlp, "act_name", getattr(mlp, "swiglu_order", getattr(mlp, "_swiglu_order", ""))))
        or ""
    ).strip().lower()
    if act_name and act_name not in _SWA_SUPPORTED_ACTS:
        return None
    gu = _get_linear(mlp, ("gate_up_proj", "lin_swish", "w12", "fc12", "w_up"))
    fc1 = _get_linear(mlp, ("fc1", "w_a", "a"))
    fc2 = _get_linear(mlp, ("fc2", "w_b", "b"))
    dn = _get_linear(mlp, ("down_proj", "lin_out", "w3", "fc3", "w_down"))
    if dn is None or int(dn.out_features) != c_atom:
        return None
    st_h = int(dn.in_features)
    if st_h <= 0:
        return None
    if gu is not None:
        if int(gu.in_features) != c_atom or int(gu.out_features) != 2 * st_h:
            return None
    elif fc1 is not None and fc2 is not None:
        if (
            int(fc1.in_features) != c_atom or int(fc1.out_features) != st_h
            or int(fc2.in_features) != c_atom or int(fc2.out_features) != st_h
        ):
            return None
    else:
        return None
    eps_src = None
    for o in (
        mod,
        blk,
        attn,
        getattr(blk, "input_layernorm", None),
        getattr(blk, "atom_config", None),
        getattr(mod, "atom_config", None),
        getattr(blk, "config", None),
        getattr(mod, "config", None),
    ):
        if o is None:
            continue
        for ea in ("eps", "rms_norm_eps", "layer_norm_eps"):
            ev = getattr(o, ea, None)
            if ev is not None:
                eps_src = float(ev)
                break
        if eps_src is not None:
            break
    if eps_src is None:
        # Biohub SWAAtomBlock uses nn.RMSNorm(..., eps=None) -> F.rms_norm(..., eps=None) (FP32 finfo.eps).
        eps = math.ldexp(1.0, -23) if getattr(blk, "attn_norm", None) is not None else 1e-6
    else:
        eps = eps_src
    return {
        "c_atom": c_atom,
        "h_s": h_s,
        "d_s": d_s,
        "single_trans_hidden": st_h,
        "eps": eps,
        "has_qk_norm": has_qk_norm,
        "has_q_bias": has_q_bias,
        "has_go_bias": has_go_bias,
        "has_gate": has_gate,
    }


def _get_swa_mod_module(obj: Any) -> Any | None:
    import torch.nn as nn

    for attr in _SWA_ADALN6_ATTRS:
        sub = getattr(obj, attr, None)
        if isinstance(sub, nn.Linear):
            return sub
        if isinstance(sub, nn.Sequential):
            found = _get_swa_mod_linear(obj)
            if found is not None:
                return sub
    return None


def _get_swa_layers_for_detect(mod: Any) -> list[Any] | None:
    layers = _get_diff_layers(mod)
    if layers is not None:
        return layers
    # Support single-block HF EsmFold2AtomLayer (no .layers container).
    if _get_sub(mod, ("self_attn", "attention", "attn")) is not None and _get_sub(mod, ("mlp", "transition", "ffn")) is not None:
        return [mod]
    return None


def detect_esmfold2_atom_swa_module(mod: Any) -> ESMFold2AtomSWASpec | None:
    """Strictly detect Biohub ``SWAAtomTransformer`` or HF ``EsmFold2AtomLayer`` (``+-64`` SWA + 3D RoPE)."""
    import torch.nn as nn

    if not isinstance(mod, nn.Module):
        return None
    # EsmFold2AtomEncoder/Decoder fuse atom<->token scatter/gather around .layers;
    # patch their child EsmFold2AtomLayer blocks instead of replacing the outer forward.
    try:
        sig_params = inspect.signature(mod.forward).parameters
        if "atom_to_token" in sig_params or "num_tokens" in sig_params:
            return None
    except (TypeError, ValueError, AttributeError):
        pass
    layers = _get_swa_layers_for_detect(mod)
    if layers is None:
        return None
    blk0 = layers[0]
    attn0 = _get_sub(blk0, ("self_attn", "attention", "attn"))
    hw0 = _swa_resolve_half_window(mod, blk0, attn0)
    if hw0 != 64:
        return None
    b0 = _swa_inspect_block(mod, blk0)
    if b0 is None:
        return None
    for blk_i in layers[1:]:
        attn_i = _get_sub(blk_i, ("self_attn", "attention", "attn"))
        hw_i = _swa_resolve_half_window(mod, blk_i, attn_i)
        if hw_i is not None and hw_i != 64:
            return None
        bi = _swa_inspect_block(mod, blk_i)
        if bi is None:
            return None
        if (
            bi["c_atom"] != b0["c_atom"]
            or bi["h_s"] != b0["h_s"]
            or bi["d_s"] != b0["d_s"]
            or bi["single_trans_hidden"] != b0["single_trans_hidden"]
            or bi["has_qk_norm"] != b0["has_qk_norm"]
            or bi["has_q_bias"] != b0["has_q_bias"]
            or bi["has_go_bias"] != b0["has_go_bias"]
            or bi["has_gate"] != b0["has_gate"]
            or not math.isclose(bi["eps"], b0["eps"], rel_tol=1e-6, abs_tol=1e-12)
        ):
            return None
    cls_mod = str(getattr(type(mod), "__module__", "") or "")
    dialect = "hf" if "transformers" in cls_mod else "biohub"
    return ESMFold2AtomSWASpec(
        n_blocks=len(layers),
        c_atom=b0["c_atom"],
        h_s=b0["h_s"],
        d_s=b0["d_s"],
        half_window=64,
        single_trans_hidden=b0["single_trans_hidden"],
        eps_norm=b0["eps"],
        dialect=dialect,
        has_qk_norm=bool(b0["has_qk_norm"]),
        has_q_bias=bool(b0["has_q_bias"]),
        has_go_bias=bool(b0["has_go_bias"]),
        has_gate=bool(b0["has_gate"]),
        has_rope_3d=True,
    )


def _extract_esmfold2_atom_swa_tensors(mod: Any, spec: ESMFold2AtomSWASpec) -> dict[str, Any]:
    _ = spec
    layers = _get_swa_layers_for_detect(mod)
    assert layers is not None
    out: dict[str, Any] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        attn = _get_sub(blk, ("self_attn", "attention", "attn"))
        mlp = _get_sub(blk, ("mlp", "transition", "ffn"))
        assert attn is not None and mlp is not None
        qkvg = _get_linear(attn, ("qkvg_proj", "proj_qkvg", "qkvg"))
        qkv = _get_linear(attn, ("qkv_proj", "qkv", "proj_qkv", "Wqkv"))
        if qkvg is not None:
            qw, kw, vw, gw = qkvg.weight.chunk(4, dim=0)
            out[f"{p}.apb.q.w"] = qw
            out[f"{p}.apb.k.w"] = kw
            out[f"{p}.apb.v.w"] = vw
            out[f"{p}.apb.g.w"] = gw
            if qkvg.bias is not None:
                qb, kb, vb, gb = qkvg.bias.chunk(4, dim=0)
                out[f"{p}.apb.q.b"] = qb
                out[f"{p}.apb.k.b"] = kb
                out[f"{p}.apb.v.b"] = vb
                out[f"{p}.apb.g.b"] = gb
            _put_linear(out, f"{p}.apb.qkvg", qkvg)
        elif qkv is not None:
            qw, kw, vw = qkv.weight.chunk(3, dim=0)
            out[f"{p}.apb.q.w"] = qw
            out[f"{p}.apb.k.w"] = kw
            out[f"{p}.apb.v.w"] = vw
            if qkv.bias is not None:
                qb, kb, vb = qkv.bias.chunk(3, dim=0)
                out[f"{p}.apb.q.b"] = qb
                out[f"{p}.apb.k.b"] = kb
                out[f"{p}.apb.v.b"] = vb
            _put_linear(out, f"{p}.apb.g", _get_linear(attn, ("gate_proj", "g_proj", "proj_g", "g")))
        else:
            _put_linear(out, f"{p}.apb.q", _get_linear(attn, ("q_proj", "proj_q", "linear_q", "q")))
            _put_linear(out, f"{p}.apb.k", _get_linear(attn, ("k_proj", "proj_k", "linear_k", "k")))
            _put_linear(out, f"{p}.apb.v", _get_linear(attn, ("v_proj", "proj_v", "linear_v", "v")))
            _put_linear(out, f"{p}.apb.g", _get_linear(attn, ("gate_proj", "g_proj", "proj_g", "g")))
        _put_linear(out, f"{p}.apb.o", _get_linear(attn, ("out_proj", "o_proj", "proj_o", "o")))
        qn = getattr(attn, "q_norm", None)
        kn = getattr(attn, "k_norm", None)
        if qn is not None and kn is not None:
            _put_norm(out, f"{p}.apb.q_norm", qn)
            _put_norm(out, f"{p}.apb.k_norm", kn)
        mod_lin = _get_swa_mod_linear(blk)
        if mod_lin is not None:
            _put_linear(out, f"{p}.adaln6", mod_lin)
            _put_linear(out, f"{p}.mod", mod_lin)
        gu = _get_linear(mlp, ("gate_up_proj", "lin_swish", "w12", "fc12", "w_up"))
        dn = _get_linear(mlp, ("down_proj", "lin_out", "w3", "fc3", "w_down"))
        if gu is not None and dn is not None:
            wa, wb = gu.weight.chunk(2, dim=0)
            out[f"{p}.ct.a.w"] = wa
            out[f"{p}.ct.b.w"] = wb
            if gu.bias is not None:
                ba, bb = gu.bias.chunk(2, dim=0)
                out[f"{p}.ct.a.b"] = ba
                out[f"{p}.ct.b.b"] = bb
            _put_linear(out, f"{p}.ct.o", dn)
        else:
            _put_linear(out, f"{p}.ct.a", _get_linear(mlp, ("fc1", "w_a", "a")))
            _put_linear(out, f"{p}.ct.b", _get_linear(mlp, ("fc2", "w_b", "b")))
            _put_linear(out, f"{p}.ct.o", dn)
    return out


def _lazy_patch_child_swa_modules(container: Any, *, plugin_name: str = "esmfold2") -> int:
    """Lazily discover and instance-patch nested ``+-64`` SWA atom stacks inside *container*."""
    import torch.nn as nn

    if not isinstance(container, nn.Module):
        return 0
    with _STATE_LOCK:
        if container in _SCANNED_SWA_CONTAINERS:
            return 0
        _SCANNED_SWA_CONTAINERS.add(container)
    patched_count = 0
    candidate_names: list[str] = []
    for sub in container.modules():
        if sub is container or is_instance_method_patched(sub, "forward"):
            continue
        if current_patch_source() == PATCH_SOURCE_AUTO_PTH and is_instance_autopatch_opted_out(sub):
            continue
        if detect_esmfold2_atom_swa_module(sub) is None:
            cname = type(sub).__name__
            low = cname.lower()
            if ("atom" in low or "swa" in low or "window" in low or "sliding" in low) and len(candidate_names) < 8:
                if cname not in candidate_names:
                    candidate_names.append(cname)
            continue

        def _make_inst_swa_wrapper(orig_attr: Any) -> Any:
            def _inst_swa_fwd(self_sub: Any, *a: Any, **kw: Any) -> Any:
                orig_fn = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr
                _, out = _dispatch_esmfold2_atom_swa_call(
                    self_sub, orig_fn, a, kw, plugin_name=plugin_name
                )
                return out

            return _inst_swa_fwd

        if patch_instance_method(sub, "forward", _make_inst_swa_wrapper, owner_plugin=plugin_name, strict=False):
            with _STATE_LOCK:
                _AUTO_PATCHED_INSTANCES.add(sub)
            patched_count += 1
    if patched_count == 0 and get_env_bool("AFM_VERBOSE"):
        print(
            f"[ariax-formers:esmfold2] No child SWA atom stacks matched inside "
            f"{type(container).__name__} (unmatched candidates={candidate_names}).",
            file=sys.stderr,
            flush=True,
        )
    return patched_count


def _mps_routing_active() -> bool:
    from ariax_formers.core import backends as afm_backends
    from ariax_formers.core import env as afm_env

    if afm_env.is_disabled() or afm_env.mps_explicitly_disabled():
        return False
    afm_backend = afm_backends.configured_backend()
    if afm_backend in ("cuda", "tpu", "cpu"):
        return False
    mps_opt_in = afm_backend == "metal" or afm_env.mps_enabled()
    return bool(afm_backends.is_mps_torch_routing_enabled(auto_build=mps_opt_in))


_EF2_MASK_NONEMPTY_MAX = 256
_EF2_MASK_NONEMPTY_LOCK = threading.Lock()
_EF2_MASK_NONEMPTY_CACHE: OrderedDict[tuple[Any, ...], tuple[bool, Any]] = OrderedDict()


def _ef2_cached_gpu_mask_non_empty(t: Any) -> bool | None:
    """Return cached ``bool(t.any().item())`` keyed by versioned tensor identity (zero per-step sync)."""
    ver = _mask_tensor_version_token(t)
    if ver is None or ver < 0:
        return None
    try:
        key = (
            id(t),
            int(t.data_ptr()),
            ver,
            tuple(int(d) for d in t.shape),
            tuple(int(s) for s in t.stride()),
            t.dtype,
            t.device,
        )
    except Exception:
        return None
    with _EF2_MASK_NONEMPTY_LOCK:
        cached = _EF2_MASK_NONEMPTY_CACHE.get(key)
        if cached is not None:
            val_c, ref_c = cached
            if ref_c is not None and ref_c() is t:
                _EF2_MASK_NONEMPTY_CACHE.move_to_end(key)
                return val_c
            _EF2_MASK_NONEMPTY_CACHE.pop(key, None)
    try:
        non_empty = bool(t.any().item())
    except Exception:
        return None
    try:
        ref_obj = weakref.ref(t)
    except TypeError:
        return non_empty
    with _EF2_MASK_NONEMPTY_LOCK:
        _EF2_MASK_NONEMPTY_CACHE[key] = (non_empty, ref_obj)
        _EF2_MASK_NONEMPTY_CACHE.move_to_end(key)
        while len(_EF2_MASK_NONEMPTY_CACHE) > _EF2_MASK_NONEMPTY_MAX:
            _EF2_MASK_NONEMPTY_CACHE.popitem(last=False)
    return non_empty


def _dispatch_esmfold2_diff_call(
    inst: Any,
    orig_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    plugin_name: str = "esmfold2",
    _invoke_fallback: bool = True,
) -> tuple[bool, Any]:
    """Standalone Layer-2 dispatch for ESMFold2 DiffusionTransformer (zero inner graph runner)."""
    def _fb() -> tuple[bool, Any]:
        return (False, orig_fn(inst, *args, **kwargs)) if _invoke_fallback else (False, None)

    prep_reason = ""
    try:
        import torch
        from ariax_formers.plugins.boltz2 import _get_or_build_stripped_diff_precomp_slab
        from ariax_formers.torch.build import detect_cuda_arch_id
        from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE, is_in_graph_capture

        spec = detect_esmfold2_diff_module(inst)
        if spec is None:
            prep_ok = False
            prep_reason = "spec_not_matched"
        elif not native_trunk_enabled():
            prep_ok = False
            prep_reason = "disabled_by_env"
        elif getattr(inst, "training", False):
            prep_ok = False
            prep_reason = "training_mode"
        elif _rowpair_layout_active():
            prep_ok = False
            prep_reason = "rowpair_sharded_layout"
        else:
            prep_ok = True
    except Exception:
        record_decline(plugin_name, "diff_transformer", "prep_error")
        return _fb()
    if not prep_ok:
        record_decline(plugin_name, "diff_transformer", prep_reason)
        return _fb()

    try:
        contract = _select_ef2_diff_contract(orig_fn)
        bound, bind_reason = bind_strict_reason(
            orig_fn, inst, args, kwargs, contract=contract
        )
        if bound is None:
            if get_env_bool("AFM_VERBOSE"):
                try:
                    pnames = list(inspect.signature(orig_fn).parameters.keys())
                except (TypeError, ValueError):
                    pnames = []
                print(
                    f"[ariax-formers:esmfold2] diff_transformer decline={bind_reason} "
                    f"contract={contract.name} params={pnames}",
                    file=sys.stderr,
                    flush=True,
                )
            record_decline(plugin_name, "diff_transformer", f"contract_mismatch:{bind_reason}")
            return _fb()
        if is_verify_declined(plugin_name, "diff_transformer_fwd", inst):
            record_decline(plugin_name, "diff_transformer_fwd", "verify_mismatch_cached")
            return _fb()
        if _module_has_live_descendant_hooks(inst):
            record_decline(plugin_name, "diff_transformer", "descendant_hook")
            return _fb()
        a = bound.values.get("a")
        s_cond = bound.values.get("s_cond")
        z_bias = bound.values.get("z_bias")
        seq_mask = bound.values.get("seq_mask")
        if not (isinstance(a, torch.Tensor) and isinstance(s_cond, torch.Tensor)):
            record_decline(plugin_name, "diff_transformer", "non_tensor_inputs")
            return _fb()
        if a.ndim not in (2, 3) or int(a.shape[-1]) != int(spec.c_s):
            record_decline(plugin_name, "diff_transformer", "unsupported_a_shape")
            return _fb()
        seq_len_ef2 = int(a.shape[-2])
        b_samples = int(a.shape[0]) if a.ndim == 3 else 1
        if int(s_cond.shape[-1]) != int(spec.c_s_cond):
            record_decline(plugin_name, "diff_transformer", "s_cond_dim_mismatch")
            return _fb()
        if s_cond.ndim == 2:
            if int(s_cond.shape[0]) != seq_len_ef2:
                record_decline(plugin_name, "diff_transformer", "s_cond_shape_mismatch")
                return _fb()
        elif s_cond.ndim == 3:
            if int(s_cond.shape[1]) != seq_len_ef2 or int(s_cond.shape[0]) not in (1, b_samples):
                record_decline(plugin_name, "diff_transformer", "batched_s_cond_unsupported")
                return _fb()
        else:
            record_decline(plugin_name, "diff_transformer", "s_cond_shape_mismatch")
            return _fb()
        if (
            spec.dialect == "biohub"
            and not spec.precomputed_bias
            and "beta" in bound.explicit_names
            and bound.noop_values.get("beta") is None
        ):
            record_decline(plugin_name, "diff_transformer", "unsupported_beta_none")
            return _fb()
        num_diff_s = bound.noop_values.get("num_diffusion_samples")
        if spec.dialect == "biohub" and not spec.precomputed_bias:
            eff_samples = 1 if num_diff_s is None else int(num_diff_s)
            if a.ndim != 3 or b_samples != eff_samples:
                record_decline(plugin_name, "diff_transformer", "num_diffusion_samples_mismatch")
                return _fb()
        elif num_diff_s is not None and a.ndim == 3 and (b_samples % int(num_diff_s)) != 0:
            record_decline(plugin_name, "diff_transformer", "num_diffusion_samples_mismatch")
            return _fb()
        if seq_mask is not None:
            if not isinstance(seq_mask, torch.Tensor):
                record_decline(plugin_name, "diff_transformer", "non_tensor_seq_mask")
                return _fb()
            if seq_mask.device != a.device:
                record_decline(plugin_name, "diff_transformer", "seq_mask_device_mismatch")
                return _fb()
            if (
                seq_mask.dtype != torch.bool
                and not seq_mask.is_floating_point()
                and seq_mask.dtype not in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
            ):
                record_decline(plugin_name, "diff_transformer", f"unsupported_seq_mask_dtype:{seq_mask.dtype}")
                return _fb()
            if seq_mask.ndim == 1:
                if int(seq_mask.shape[0]) != seq_len_ef2:
                    record_decline(plugin_name, "diff_transformer", "unsupported_seq_mask_shape")
                    return _fb()
            elif seq_mask.ndim == 2:
                if int(seq_mask.shape[0]) != 1 or int(seq_mask.shape[1]) != seq_len_ef2:
                    record_decline(plugin_name, "diff_transformer", "batched_seq_mask_unsupported")
                    return _fb()
            else:
                record_decline(plugin_name, "diff_transformer", "unsupported_seq_mask_shape")
                return _fb()
            if _is_stream_capturing_device(seq_mask.device) or is_in_graph_capture():
                if _get_bound_mask_tag(seq_mask) != "all_valid":
                    record_decline(plugin_name, "diff_transformer", "unclassified_mask_during_capture")
                    return _fb()
            elif seq_mask.device.type == "cpu":
                sm_bin = _mask_tensor_to_binary_bool(seq_mask)
                if sm_bin is None:
                    record_decline(plugin_name, "diff_transformer", "non_binary_seq_mask")
                    return _fb()
                if not bool(sm_bin.any().item()):
                    record_decline(plugin_name, "diff_transformer", "all_zero_seq_mask")
                    return _fb()
            else:
                sm_cls = _classify_single_mask_all_valid(seq_mask)
                if sm_cls == "all_valid":
                    pass
                elif sm_cls == "non_binary":
                    record_decline(plugin_name, "diff_transformer", "non_binary_seq_mask")
                    return _fb()
                elif sm_cls == "opaque":
                    non_empty = _ef2_cached_gpu_mask_non_empty(seq_mask)
                    if non_empty is not True:
                        record_decline(
                            plugin_name,
                            "diff_transformer",
                            "all_zero_seq_mask" if non_empty is False else "unclassified_inference_seq_mask",
                        )
                        return _fb()
                elif sm_cls is None:
                    record_decline(plugin_name, "diff_transformer", "unclassified_inference_seq_mask")
                    return _fb()
                else:
                    record_decline(plugin_name, "diff_transformer", "unclassified_seq_mask")
                    return _fb()
        # Decouple list[Tensor] precomputed attention_biases acceptance from spec.precomputed_bias:
        # HF transformers 5.27.1 EsmFold2DiffusionTransformer keeps pair_bias_proj AND passes
        # attention_biases: list[Tensor].
        is_bias_list = isinstance(z_bias, (list, tuple))
        if not (isinstance(z_bias, torch.Tensor) or is_bias_list):
            record_decline(plugin_name, "diff_transformer", "unsupported_z_bias_type")
            return _fb()
        if spec.dialect == "biohub" and isinstance(z_bias, torch.Tensor):
            if z_bias.ndim == 3:
                record_decline(plugin_name, "diff_transformer", "biohub_rank3_pair_bias_unsupported")
                return _fb()
            if z_bias.ndim != 4:
                record_decline(plugin_name, "diff_transformer", "unsupported_z_shape")
                return _fb()
        if is_bias_list:
            if len(z_bias) != spec.n_blocks or not all(isinstance(t, torch.Tensor) for t in z_bias):
                record_decline(plugin_name, "diff_transformer", "per_block_bias_list_mismatch")
                return _fb()
            b0 = z_bias[0]
            if b0.ndim not in (3, 4):
                record_decline(plugin_name, "diff_transformer", "unsupported_bias_list_ndim")
                return _fb()
            bias_h = int(b0.shape[0]) if b0.ndim == 3 else int(b0.shape[1])
            if bias_h != spec.h_s:
                record_decline(plugin_name, "diff_transformer", "bias_head_count_mismatch")
                return _fb()
        eff_precomp = bool(spec.precomputed_bias or is_bias_list)
        has_pair_norm_bias = False
        if not eff_precomp:
            assert isinstance(z_bias, torch.Tensor)
            if (
                z_bias.ndim not in (3, 4)
                or int(z_bias.shape[-1]) != int(spec.c_z)
                or tuple(int(d) for d in z_bias.shape[-3:-1]) != (seq_len_ef2, seq_len_ef2)
            ):
                record_decline(plugin_name, "diff_transformer", "unsupported_z_shape")
                return _fb()
            if z_bias.ndim == 4 and int(z_bias.shape[0]) != 1:
                # diff_transformer_fwd accepts only shared z_in [L, L, C_z] or [1, L, L, C_z].
                record_decline(plugin_name, "diff_transformer", "batched_z_unsupported")
                return _fb()
            has_pair_norm_bias = _diff_has_pair_norm_bias(inst, spec)
        if _autograd_active(torch) and (
            a.requires_grad
            or s_cond.requires_grad
            or (isinstance(z_bias, torch.Tensor) and z_bias.requires_grad)
            or (is_bias_list and any(isinstance(t, torch.Tensor) and t.requires_grad for t in z_bias))
            or any(p.requires_grad for p in inst.parameters())
        ):
            record_decline(plugin_name, "diff_transformer", "autograd_active")
            return _fb()

        allow_fp32_cast = _bf16_denoiser_enabled()
        dtype_ok, (a_in, s_cond_in), (orig_a_dt, _), dt_reason = _prepare_cuda_bf16_inputs(
            (a, s_cond), allow_cast_fp32=allow_fp32_cast
        )
        if not dtype_ok:
            record_decline(plugin_name, "diff_transformer", dt_reason)
            return _fb()
        z_check = tuple(z_bias) if is_bias_list else (z_bias,)
        for zt in z_check:
            if a_in.is_cuda:
                if zt.dtype != torch.bfloat16 and not (allow_fp32_cast and zt.dtype == torch.float32):
                    record_decline(plugin_name, "diff_transformer", f"unsupported_dtype:{zt.dtype}")
                    return _fb()
            elif zt.dtype not in (torch.float32, torch.bfloat16):
                record_decline(plugin_name, "diff_transformer", f"unsupported_dtype:{zt.dtype}")
                return _fb()

        def _cast_z_ef2(t: Any) -> Any:
            if a_in.is_cuda and t.dtype == torch.float32 and allow_fp32_cast:
                return t.to(dtype=torch.bfloat16)
            return t

        orig_z_bias = z_bias
        b_samples = int(a_in.shape[0]) if a_in.ndim == 3 else 1
        if a_in.device.type == "mps":
            if torch.is_grad_enabled() or not _mps_routing_active():
                record_decline(plugin_name, "diff_transformer", "mps_unsupported")
                return _fb()
            if (
                a_in.dtype not in (torch.float32, torch.bfloat16)
                or s_cond_in.dtype != a_in.dtype
                or s_cond_in.device != a_in.device
            ):
                record_decline(plugin_name, "diff_transformer", "mps_unsupported")
                return _fb()
            if any(zt.device != a_in.device or zt.dtype != a_in.dtype for zt in z_check):
                record_decline(plugin_name, "diff_transformer", "mps_unsupported")
                return _fb()
            z_raw_m: Any = None
            hbias_m: Any = None
            if not eff_precomp:
                z_raw_m = orig_z_bias
            elif is_bias_list:
                for ti in orig_z_bias:
                    if ti.ndim == 4 and int(ti.shape[0]) != 1 and (int(ti.shape[0]) != b_samples or ti.stride(0) != 0):
                        record_decline(plugin_name, "diff_transformer", "batched_per_block_bias_unsupported")
                        return _fb()
                hbias_m = torch.stack(
                    [t[0] if t.ndim == 4 else t for t in orig_z_bias],
                    dim=0,
                ).contiguous()
            elif orig_z_bias.ndim == 4:
                if int(orig_z_bias.shape[0]) == spec.n_blocks and int(orig_z_bias.shape[1]) == spec.h_s:
                    hbias_m = orig_z_bias.contiguous()
                elif int(orig_z_bias.shape[0]) == 1 and spec.n_blocks > 1:
                    hbias_m = orig_z_bias.expand(spec.n_blocks, -1, -1, -1).contiguous()
                else:
                    record_decline(plugin_name, "diff_transformer", "mps_unsupported")
                    return _fb()
            elif orig_z_bias.ndim == 5:
                ok_bhll = (
                    int(orig_z_bias.shape[0]) in (1, b_samples)
                    and int(orig_z_bias.shape[1]) == spec.n_blocks
                    and (
                        (
                            int(orig_z_bias.shape[2]) == spec.h_s
                            and int(orig_z_bias.shape[3]) == seq_len_ef2
                            and int(orig_z_bias.shape[4]) == seq_len_ef2
                        )
                        or (
                            int(orig_z_bias.shape[2]) == seq_len_ef2
                            and int(orig_z_bias.shape[3]) == seq_len_ef2
                            and int(orig_z_bias.shape[4]) == spec.h_s
                        )
                    )
                )
                if not ok_bhll:
                    record_decline(plugin_name, "diff_transformer", "mps_unsupported")
                    return _fb()
                hbias_m = orig_z_bias.contiguous()
            elif (
                orig_z_bias.ndim == 3
                and tuple(int(x) for x in orig_z_bias.shape) == (spec.h_s, seq_len_ef2, seq_len_ef2)
            ):
                hbias_m = orig_z_bias.unsqueeze(0).expand(spec.n_blocks, -1, -1, -1).contiguous()
            else:
                record_decline(plugin_name, "diff_transformer", "mps_unsupported")
                return _fb()
            sm_m = seq_mask
            if isinstance(sm_m, torch.Tensor) and sm_m.dtype != torch.float32:
                sm_m = sm_m.to(dtype=torch.float32)
            a_sq_m = a_in.ndim == 2
            a_m = a_in.unsqueeze(0) if a_sq_m else a_in
            s_m = s_cond_in.unsqueeze(0) if s_cond_in.ndim == 2 else s_cond_in
            try:
                from ariax_formers.metal import _mps_dispatch

                mps_out = _mps_dispatch.dispatch_plugin_diff_transformer(
                    inst,
                    a_m,
                    s_m,
                    weights=_extract_ef2_diff_tensors(inst, spec),
                    n_blocks=spec.n_blocks,
                    n_heads=spec.h_s,
                    head_dim=spec.d_s,
                    z=z_raw_m,
                    hoisted_bias=hbias_m,
                    seq_mask=sm_m,
                    is_double_gated=bool(getattr(spec, "is_double_gated", False)),
                    has_qk_norm=bool(getattr(spec, "has_qk_norm", False)),
                    has_post_lnorm=bool(getattr(spec, "has_post_lnorm", False)),
                    eps=spec.eps_norm,
                )
            except Exception:
                mps_out = None
            if mps_out is None:
                record_decline(plugin_name, "diff_transformer", "mps_unsupported")
                return _fb()
            a_out_m = mps_out.squeeze(0) if a_sq_m else mps_out
            a_out_m = _restore_tensor_dtype(a_out_m, orig_a_dt)
            cand_m = (a_out_m, []) if spec.returns_tuple else a_out_m
            out_m = maybe_verify_output(
                plugin_name,
                "diff_transformer_fwd",
                inst,
                lambda: _call_orig_without_inference_cache(orig_fn, inst, args, kwargs),
                cand_m,
            )
            if not is_verify_declined(plugin_name, "diff_transformer_fwd", inst):
                record_dispatch(plugin_name, "diff_transformer_fwd", "mps")
            return True, out_m

        if seq_mask is None:
            seq_mask = torch.ones((int(a_in.shape[-2]),), dtype=a_in.dtype, device=a_in.device)

        if a_in.device.type == "cuda":
            arch_raw = detect_cuda_arch_id(a_in.device)
            if arch_raw is None:
                record_decline(plugin_name, "diff_transformer", "unsupported_cuda_arch")
                return _fb()
            eff_arch = int(arch_raw)
        else:
            eff_arch = 0

        op_flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU)
        if spec.has_q_bias:
            op_flags |= int(OpFlag.SINGLE_Q_BIAS)
        if spec.has_go_bias:
            op_flags |= int(OpFlag.SINGLE_GO_BIAS)
        z_bias_arg: Any = None
        if eff_precomp:
            op_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS)
            if is_bias_list:
                # Validate batch broadcast for 4D per-block biases before caching.
                for ti in orig_z_bias:
                    if ti.ndim == 4 and int(ti.shape[0]) != 1 and (int(ti.shape[0]) != b_samples or ti.stride(0) != 0):
                        record_decline(plugin_name, "diff_transformer", "batched_per_block_bias_unsupported")
                        return _fb()
                hcache = _get_pair_bias_hoist_cache()
                _record_slab_owner(inst, GLOBAL_TORCH_SLAB_CACHE)
                # Key on ORIGINAL un-cast z_bias[0] (+ z_bias[1:]); cast & stack strictly on miss!
                z_bias_arg = _hoist_cache_get_or_compute(
                    hcache,
                    inst,
                    f"ef2_list_bias:{a_in.dtype}:{int(a_in.shape[-2])}",
                    orig_z_bias[0],
                    lambda: torch.stack(
                        [
                            _cast_z_ef2(t[0] if (t.ndim == 4 and int(t.shape[0]) != 1) else (t[0] if t.ndim == 4 else t))
                            for t in orig_z_bias
                        ],
                        dim=0,
                    ).contiguous(),
                    extra_sources=tuple(orig_z_bias[1:]),
                    n_blocks=spec.n_blocks,
                    h_s=spec.h_s,
                    allow_inference=hoist_inference_tensors_enabled(),
                    source_layout=2,
                )
                op_flags |= int(OpFlag.SINGLE_PER_BLOCK_BIAS)
            elif orig_z_bias.ndim == 4:
                op_flags |= int(OpFlag.SINGLE_PER_BLOCK_BIAS)
                z_bias_arg = _cast_z_ef2(orig_z_bias)
            else:
                z_bias_arg = _cast_z_ef2(orig_z_bias)

        s_cond_arg = s_cond_in
        if (
            a_in.ndim == 3
            and b_samples > 1
            and (s_cond_in.ndim == 2 or (s_cond_in.ndim == 3 and int(s_cond_in.shape[0]) == 1))
        ):
            if eff_precomp and not spec.has_go_bias and (spec.c_s & 7) == 0 and (spec.single_trans_hidden & 7) == 0:
                op_flags |= int(OpFlag.DIFF_SCOND_BROADCAST_B)
            else:
                s_base = s_cond_in.unsqueeze(0) if s_cond_in.ndim == 2 else s_cond_in
                s_cond_arg = s_base.expand(b_samples, -1, -1).contiguous()
        slab_flags = op_flags & ~int(OpFlag.DIFF_SCOND_BROADCAST_B)
        params = list(inst.parameters())
        prec_pol = "bf16_ref" if a_in.device.type == "cpu" else "bf16"
        eff_c_z = 0 if eff_precomp else spec.c_z
        pack_kwargs: dict[str, Any] = dict(
            device=a_in.device,
            model_kind=int(ModelKind.DIFFUSION),
            op_flags=slab_flags,
            n_blocks=spec.n_blocks,
            c_z=eff_c_z,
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
            seq_len_hint=int(a_in.shape[-2]),
            attn_mask_bias=-1e9,
            c_s_cond=spec.c_s_cond,
        )
        ws = _get_workspace(a_in.device)
        _record_slab_owner(inst, GLOBAL_TORCH_SLAB_CACHE)
        z_arg: Any = z_bias_arg
        call_flags = op_flags
        dispatch_slab: Any = None
        if not eff_precomp and _has_diff_precompute_op():
            proj_info = (
                _get_or_build_diff_bias_proj_slab_v2(
                    inst,
                    lambda: _extract_ef2_diff_tensors(inst, spec),
                    n_blocks=spec.n_blocks,
                    c_z=spec.c_z,
                    h_s=spec.h_s,
                    norm_kind=0,
                    eps_norm=spec.eps_norm,
                    device=a_in.device,
                    arch_id=eff_arch,
                )
                if a_in.is_cuda
                else None
            )
            if proj_info is not None:
                proj_slab_v2, proj_flags_v2 = proj_info
                hoisted = _hoist_cache_get_or_compute(
                    _get_pair_bias_hoist_cache(),
                    inst,
                    f"ef2_precomp:{int(slab_flags)}",
                    orig_z_bias,
                    lambda: _try_diff_precompute_biases(
                        _cast_z_ef2(orig_z_bias),
                        None,
                        ws,
                        model_kind=int(ModelKind.DIFFUSION),
                        op_flags=slab_flags,
                        n_blocks=spec.n_blocks,
                        h_s=spec.h_s,
                        eps_norm=spec.eps_norm,
                        use_e4m3=False,
                        projection_slab=proj_slab_v2,
                        source_layout=0,
                        z_channels=spec.c_z,
                        proj_flags=proj_flags_v2,
                        norm_kind=0,
                        mask_bias=-1e9,
                    ),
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
                    stripped_entry = _get_or_build_stripped_diff_precomp_slab(
                        inst,
                        params,
                        lambda: _extract_ef2_diff_tensors(inst, spec),
                        cache=GLOBAL_TORCH_SLAB_CACHE,
                        pack_fn=pack_pairformer_slab,
                        pack_kwargs=pack_kwargs,
                        device=a_in.device,
                        arch_id=eff_arch,
                        precision_policy=prec_pol,
                        model_kind=int(ModelKind.DIFFUSION),
                        precomp_slab_flags=precomp_slab_flags,
                        allow_inference_cache=False,
                        capturing=bool(is_in_graph_capture()),
                    )
                    if stripped_entry is not None:
                        z_arg = hoisted[0] if isinstance(hoisted, tuple) else hoisted
                        call_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
                        dispatch_slab = stripped_entry.slab

        if dispatch_slab is None:
            if not eff_precomp and has_pair_norm_bias:
                record_decline(plugin_name, "diff_transformer", "pair_norm_bias_requires_precomp")
                return _fb()

            def _extract_slab_weights() -> dict[str, Any]:
                w = _extract_ef2_diff_tensors(inst, spec)
                if eff_precomp and not spec.precomputed_bias:
                    return _strip_raw_apb_pair_weights(w)
                return w

            _record_slab_owner(inst, GLOBAL_TORCH_SLAB_CACHE)
            entry = GLOBAL_TORCH_SLAB_CACHE.get_or_build(
                inst,
                params,
                device=a_in.device,
                arch_id=eff_arch,
                precision_policy=prec_pol,
                model_kind=int(ModelKind.DIFFUSION),
                op_flags=slab_flags,
                builder=lambda: pack_pairformer_slab(
                    _extract_slab_weights(),
                    **pack_kwargs,
                ),
            )
            dispatch_slab = entry.slab
            if not eff_precomp:
                z_arg = _cast_z_ef2(orig_z_bias)
                if _has_diff_precompute_op():
                    hoisted_v1 = _hoist_cache_get_or_compute(
                        _get_pair_bias_hoist_cache(),
                        inst,
                        f"ef2_precomp_v1:{int(slab_flags)}",
                        orig_z_bias,
                        lambda: _try_diff_precompute_biases(
                            _cast_z_ef2(orig_z_bias),
                            entry.slab,
                            ws,
                            model_kind=int(ModelKind.DIFFUSION),
                            op_flags=slab_flags,
                            n_blocks=spec.n_blocks,
                            h_s=spec.h_s,
                            eps_norm=spec.eps_norm,
                            use_e4m3=False,
                            projection_slab=None,
                            source_layout=None,
                            z_channels=0,
                            proj_flags=5,
                            norm_kind=0,
                            mask_bias=-1e9,
                        ),
                        slab=entry.slab,
                        use_e4m3=False,
                        n_blocks=spec.n_blocks,
                        h_s=spec.h_s,
                        allow_inference=hoist_inference_tensors_enabled(),
                        source_layout=0,
                    )
                    if hoisted_v1 is not None:
                        precomp_slab_flags = int(slab_flags) | int(
                            OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS
                        )
                        stripped_entry = _get_or_build_stripped_diff_precomp_slab(
                            inst,
                            params,
                            lambda: _extract_ef2_diff_tensors(inst, spec),
                            cache=GLOBAL_TORCH_SLAB_CACHE,
                            pack_fn=pack_pairformer_slab,
                            pack_kwargs=pack_kwargs,
                            device=a_in.device,
                            arch_id=eff_arch,
                            precision_policy=prec_pol,
                            model_kind=int(ModelKind.DIFFUSION),
                            precomp_slab_flags=precomp_slab_flags,
                            allow_inference_cache=False,
                            capturing=bool(is_in_graph_capture()),
                        )
                        if stripped_entry is not None:
                            z_arg = hoisted_v1[0] if isinstance(hoisted_v1, tuple) else hoisted_v1
                            call_flags |= int(OpFlag.SINGLE_PRECOMPUTED_BIAS | OpFlag.SINGLE_PER_BLOCK_BIAS)
                            dispatch_slab = stripped_entry.slab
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
            seq_mask,
            dispatch_slab,
            ws,
            int(ModelKind.DIFFUSION),
            call_flags,
            spec.n_blocks,
            spec.h_s,
            spec.d_s,
            spec.single_trans_hidden,
            spec.eps_norm,
            -1e9,
            False,
        )
        a_out = _restore_tensor_dtype(a_out, orig_a_dt)
    except Exception:
        record_decline(plugin_name, "diff_transformer", "native_op_error")
        return _fb()
    cand = (a_out, []) if spec.returns_tuple else a_out
    out = maybe_verify_output(
        plugin_name,
        "diff_transformer_fwd",
        inst,
        lambda: _call_orig_without_inference_cache(orig_fn, inst, args, kwargs),
        cand,
    )
    if not is_verify_declined(plugin_name, "diff_transformer_fwd", inst):
        record_dispatch(plugin_name, "diff_transformer_fwd", a_in.device.type)
    # On verify mismatch, maybe_verify_output already ran orig_fn and returned ref_out.
    return True, out


_SWA_MASK_CACHE_MAX = 64
_SWA_MASK_CACHE_LOCK = threading.RLock()
_SWA_MASK_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}
_SWA_MASK_CACHE_SEQ = 0
_SWA_MASK_CACHE_STATS: dict[str, int] = {
    "validations": 0,
    "hits": 0,
    "misses": 0,
    "evictions": 0,
}


def get_swa_mask_cache_stats() -> dict[str, int]:
    """Return telemetry for the cached 4D SWA band-equivalence mask validator."""
    with _SWA_MASK_CACHE_LOCK:
        out = dict(_SWA_MASK_CACHE_STATS)
        out["entries"] = len(_SWA_MASK_CACHE)
        return out


def reset_swa_mask_cache() -> None:
    """Clear all cached 4D SWA mask validation entries and counters."""
    with _SWA_MASK_CACHE_LOCK:
        _SWA_MASK_CACHE.clear()
        for k in _SWA_MASK_CACHE_STATS:
            _SWA_MASK_CACHE_STATS[k] = 0


def _evict_swa_mask_on_gc(key: tuple[Any, ...], entry_uid: int) -> None:
    with _SWA_MASK_CACHE_LOCK:
        cur = _SWA_MASK_CACHE.get(key)
        if cur is not None and int(cur.get("uid", -1)) == int(entry_uid):
            _SWA_MASK_CACHE.pop(key, None)
            _SWA_MASK_CACHE_STATS["evictions"] += 1


def _validate_4d_swa_mask(
    attn_mask: Any,
    n_atoms_s: int,
    half_window: int,
    *,
    torch_mod: Any,
) -> tuple[bool, bool, Any, str]:
    """Validate a CPU or CUDA 4D SWA mask once and cache ``(is_band_equiv, has_valid_mask, key_valid_u8)``.

    Uses a single vectorized on-device check with exactly ONE scalar ``.item()``
    transfer on cache miss and ZERO GPU->CPU syncs on all subsequent layers/steps.
    """
    global _SWA_MASK_CACHE_SEQ
    if tuple(int(d) for d in attn_mask.shape[-2:]) != (n_atoms_s, n_atoms_s) or int(attn_mask.shape[1]) != 1:
        return False, False, None, "unsupported_attention_mask"

    from ariax_formers.torch.weight_cache import _safe_version

    is_inf, ver = _safe_version(attn_mask)
    # Never cache versionless inference tensors by id(): in-place edits would serve stale results.
    ver_key: Any = None if (is_inf or ver is None) else int(ver)

    cache_key: tuple[Any, ...] | None = None
    if ver_key is not None:
        cache_key = (
            int(attn_mask.data_ptr()),
            ver_key,
            tuple(int(d) for d in attn_mask.shape),
            tuple(int(s) for s in attn_mask.stride()),
            int(attn_mask.storage_offset()),
            str(attn_mask.dtype),
            str(attn_mask.device),
            int(half_window),
        )
        with _SWA_MASK_CACHE_LOCK:
            hit = _SWA_MASK_CACHE.get(cache_key)
            if hit is not None:
                mref = hit.get("ref")
                if mref is not None and mref() is attn_mask:
                    _SWA_MASK_CACHE_STATS["hits"] += 1
                    _SWA_MASK_CACHE_SEQ += 1
                    hit["seq"] = _SWA_MASK_CACHE_SEQ
                    return (
                        bool(hit["is_band_equiv"]),
                        bool(hit["has_valid_mask"]),
                        hit["key_valid_u8"],
                        "" if hit["is_band_equiv"] else "non_swa_attention_mask",
                    )
                _SWA_MASK_CACHE.pop(cache_key, None)
                _SWA_MASK_CACHE_STATS["evictions"] += 1
            _SWA_MASK_CACHE_STATS["misses"] += 1

    # Never call .item() during CUDA Graph capture.
    if bool(getattr(attn_mask, "is_cuda", False)) and torch_mod.cuda.is_available():
        try:
            if bool(torch_mod.cuda.is_current_stream_capturing()):
                return False, False, None, "swa_mask_validation_during_capture"
        except Exception:
            pass

    idx_s = torch_mod.arange(n_atoms_s, device=attn_mask.device, dtype=torch_mod.long)
    band_ok = (idx_s.unsqueeze(1) - idx_s.unsqueeze(0)).abs() <= int(half_window)
    bad_vals = None
    if attn_mask.dtype == torch_mod.bool:
        m4 = attn_mask[:, 0]
    elif attn_mask.is_floating_point():
        raw_m4 = attn_mask[:, 0]
        m4 = raw_m4 > -1e4
        bad_vals = (m4 & (raw_m4 != 0)) | torch_mod.isnan(raw_m4)
    else:
        m4 = attn_mask[:, 0] != 0

    key_valid = m4.any(dim=1)  # [B_m, N]
    expected_m4 = band_ok.unsqueeze(0) & key_valid.unsqueeze(1)
    mismatch = (m4 != expected_m4).any()
    if bad_vals is not None:
        mismatch = mismatch | bad_vals.any()
    has_invalid = (~key_valid).any()
    packed = int(
        (mismatch.to(dtype=torch_mod.uint8) | (has_invalid.to(dtype=torch_mod.uint8) << 1)).item()
    )
    is_band_equiv = (packed & 1) == 0
    has_valid_mask = (packed & 2) != 0
    key_valid_u8 = key_valid.to(dtype=torch_mod.uint8) if (is_band_equiv and has_valid_mask) else None

    with _SWA_MASK_CACHE_LOCK:
        _SWA_MASK_CACHE_STATS["validations"] += 1
        if cache_key is not None:
            _SWA_MASK_CACHE_SEQ += 1
            entry_uid = _SWA_MASK_CACHE_SEQ
            try:
                mask_ref = weakref.ref(
                    attn_mask,
                    lambda _r, _k=cache_key, _u=entry_uid: _evict_swa_mask_on_gc(_k, _u),
                )
            except TypeError:
                mask_ref = None
            if mask_ref is not None:
                while len(_SWA_MASK_CACHE) >= _SWA_MASK_CACHE_MAX:
                    oldest_k = min(_SWA_MASK_CACHE.items(), key=lambda kv: int(kv[1]["seq"]))[0]
                    _SWA_MASK_CACHE.pop(oldest_k, None)
                    _SWA_MASK_CACHE_STATS["evictions"] += 1
                _SWA_MASK_CACHE[cache_key] = {
                    "is_band_equiv": is_band_equiv,
                    "has_valid_mask": has_valid_mask,
                    "key_valid_u8": key_valid_u8,
                    "ref": mask_ref,
                    "uid": entry_uid,
                    "seq": entry_uid,
                }

    return (
        is_band_equiv,
        has_valid_mask,
        key_valid_u8,
        "" if is_band_equiv else "non_swa_attention_mask",
    )


def _extract_prefix_valid_varlen_mask(
    indices: Any,
    cu_seqlens: Any,
    bsz_s: int,
    n_atoms_s: int,
    device: Any,
    *,
    torch_mod: Any,
) -> tuple[bool, Any | None, bool, str]:
    """Validate Biohub varlen ``(indices, cu_seqlens)`` as identity or prefix-valid tail-padded.

    Returns ``(ok, atom_mask_u8_or_none, zero_invalid_attn_only, decline_reason)``.
    """
    if indices.ndim != 1 or cu_seqlens.ndim != 1:
        return False, None, False, "swa_invalid_varlen_params"
    if int(cu_seqlens.numel()) != bsz_s + 1:
        return False, None, False, "swa_nonprefix_varlen_unsupported"
    if indices.dtype not in (torch_mod.int32, torch_mod.int64) or cu_seqlens.dtype not in (
        torch_mod.int32,
        torch_mod.int64,
    ):
        return False, None, False, "swa_invalid_varlen_params"
    total_idx = int(indices.numel())
    cu_list = [int(v) for v in cu_seqlens.detach().tolist()]
    if cu_list[0] != 0 or cu_list[-1] != total_idx:
        return False, None, False, "swa_nonprefix_varlen_unsupported"
    lens: list[int] = []
    for b in range(bsz_s):
        len_b = cu_list[b + 1] - cu_list[b]
        if len_b < 0 or len_b > n_atoms_s:
            return False, None, False, "swa_nonprefix_varlen_unsupported"
        lens.append(len_b)
    if all(len_b == n_atoms_s for len_b in lens):
        exp_idx = torch_mod.arange(bsz_s * n_atoms_s, device=indices.device, dtype=indices.dtype)
        if not torch_mod.equal(indices, exp_idx):
            return False, None, False, "swa_nonprefix_varlen_unsupported"
        return True, None, False, ""
    if total_idx == 0:
        exp_prefix = torch_mod.empty((0,), device=indices.device, dtype=indices.dtype)
    else:
        parts = [
            torch_mod.arange(len_b, device=indices.device, dtype=indices.dtype) + (b * n_atoms_s)
            for b, len_b in enumerate(lens)
            if len_b > 0
        ]
        exp_prefix = (
            torch_mod.cat(parts, dim=0)
            if parts
            else torch_mod.empty((0,), device=indices.device, dtype=indices.dtype)
        )
    if not torch_mod.equal(indices, exp_prefix):
        return False, None, False, "swa_nonprefix_varlen_unsupported"
    pos = torch_mod.arange(n_atoms_s, device=device, dtype=torch_mod.int64).unsqueeze(0)
    lens_t = torch_mod.tensor(lens, device=device, dtype=torch_mod.int64).unsqueeze(1)
    atom_mask = (pos < lens_t).to(dtype=torch_mod.uint8)
    return True, atom_mask, True, ""


def _dispatch_esmfold2_atom_swa_call(
    inst: Any,
    orig_fn: Any,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    plugin_name: str = "esmfold2",
    _invoke_fallback: bool = True,
) -> tuple[bool, Any]:
    """Standalone Layer-2 dispatch for ESMFold2 ``+-64`` SWA + 3D RoPE atom stacks."""
    def _fb() -> tuple[bool, Any]:
        return (False, orig_fn(inst, *args, **kwargs)) if _invoke_fallback else (False, None)

    class _DeclineAtomSwa(Exception):
        def __init__(self, reason: str) -> None:
            self.reason = reason

    def _decline_early(reason: str) -> Any:
        raise _DeclineAtomSwa(reason)

    decline_reason: str | None = None
    out_t: Any = None
    try:
        import torch
        from ariax_formers.torch import ops as torch_ops
        from ariax_formers.torch.build import detect_cuda_arch_id
        from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

        spec = detect_esmfold2_atom_swa_module(inst)
        if spec is None:
            _decline_early("spec_not_matched")
        if not native_trunk_enabled():
            _decline_early("disabled_by_env")
        if getattr(inst, "training", False):
            _decline_early("training_mode")
        if not callable(getattr(torch_ops, "atom_swa_transformer_fwd", None)):
            _decline_early("atom_swa_op_unavailable")
        swa_contract = _select_ef2_atom_swa_contract(orig_fn)
        bound, bind_reason = bind_strict_reason(
            orig_fn, inst, args, kwargs, contract=swa_contract
        )
        if bound is None:
            _decline_early(f"contract_mismatch:{bind_reason}")
        if is_verify_declined(plugin_name, "atom_swa_transformer_fwd", inst):
            _decline_early("verify_mismatch_cached")
        if _module_has_live_descendant_hooks(inst):
            _decline_early("descendant_hook")
        a_probe = bound.values.get("a")
        if isinstance(a_probe, torch.Tensor) and a_probe.device.type == "mps":
            _decline_early("mps_unsupported_atom_swa")
        zero_invalid_attn_only = False
        if swa_contract is _EF2_ATOM_SWA_HF_CONTRACT:
            a = bound.values.get("a")
            atom_cond = bound.values.get("atom_conditioning")
            pos_emb = bound.values.get("position_embeddings")
            attn_mask = bound.values.get("attention_mask")
            if not (isinstance(a, torch.Tensor) and isinstance(atom_cond, torch.Tensor)):
                _decline_early("non_tensor_inputs")
            if not isinstance(pos_emb, (tuple, list)) or len(pos_emb) != 2 or not all(isinstance(t, torch.Tensor) for t in pos_emb):
                _decline_early("invalid_position_embeddings")
            rope_cos, rope_sin = pos_emb
            if _autograd_active(torch) and (
                a.requires_grad
                or atom_cond.requires_grad
                or rope_cos.requires_grad
                or rope_sin.requires_grad
                or any(p.requires_grad for p in inst.parameters())
            ):
                _decline_early("autograd_active")
            if a.ndim != 3 or int(a.shape[-1]) != int(spec.c_atom):
                _decline_early("unsupported_shape")
            bsz_s, n_atoms_s, _ = (int(d) for d in a.shape)
            if attn_mask is None:
                if n_atoms_s > int(spec.half_window) + 1:
                    _decline_early("swa_missing_local_band_mask")
                atom_mask = None
            elif not isinstance(attn_mask, torch.Tensor):
                _decline_early("unsupported_attention_mask")
            elif attn_mask.ndim in (1, 2):
                if int(attn_mask.shape[-1]) != n_atoms_s:
                    _decline_early("unsupported_attention_mask")
                if n_atoms_s > int(spec.half_window) + 1:
                    _decline_early("swa_missing_local_band_mask")
                atom_mask = attn_mask
            elif attn_mask.ndim == 4:
                is_band_equiv, _has_valid_mask, key_valid_u8, fail_reason = _validate_4d_swa_mask(
                    attn_mask, n_atoms_s, int(spec.half_window), torch_mod=torch
                )
                if not is_band_equiv:
                    _decline_early(fail_reason)
                atom_mask = key_valid_u8
            else:
                _decline_early("unsupported_attention_mask")
            swa_layers = _get_swa_layers_for_detect(inst)
            assert swa_layers is not None
            import torch.nn as _nn
            import torch.nn.functional as _F

            mod_list: list[Any] = []
            for blk_i in swa_layers:
                m_mod = _get_swa_mod_module(blk_i)
                if m_mod is None:
                    m_mod = _get_swa_mod_module(inst)
                if m_mod is None:
                    _decline_early("missing_adaln_linear")
                cond_in = _F.silu(atom_cond) if isinstance(m_mod, _nn.Linear) else atom_cond
                mod_list.append(m_mod(cond_in))
            mod_6way = mod_list[0] if len(mod_list) == 1 else torch.stack(mod_list, dim=0)
            if mod_6way.shape[-1] != 6 * spec.c_atom or int(mod_6way.shape[-2]) != n_atoms_s:
                _decline_early("unsupported_mod6_shape")
            if mod_6way.ndim == 3 and int(mod_6way.shape[0]) not in (1, bsz_s):
                _decline_early("unsupported_mod6_shape")
        elif swa_contract is _EF2_ATOM_SWA_BIOHUB_CONTRACT:
            from ariax_formers.torch.weight_cache import is_in_graph_capture

            a = bound.values.get("a")
            c_l = bound.values.get("c_l")
            attn_params = bound.values.get("attention_params")
            if not (isinstance(a, torch.Tensor) and isinstance(c_l, torch.Tensor)):
                _decline_early("non_tensor_inputs")
            if spec.dialect == "biohub":
                if a.dtype == torch.float32:
                    _decline_early("biohub_swa_fp32_qkv_bf16_cast_mismatch")
                if a.dtype != c_l.dtype:
                    _decline_early("biohub_swa_mixed_input_dtypes")
            if not isinstance(attn_params, tuple) or len(attn_params) not in (2, 5):
                _decline_early("invalid_attention_params")
            rope_cos, rope_sin = attn_params[0], attn_params[1]
            if not (isinstance(rope_cos, torch.Tensor) and isinstance(rope_sin, torch.Tensor)):
                _decline_early("invalid_position_embeddings")
            if _autograd_active(torch) and (
                a.requires_grad
                or c_l.requires_grad
                or rope_cos.requires_grad
                or rope_sin.requires_grad
                or any(p.requires_grad for p in inst.parameters())
            ):
                _decline_early("autograd_active")
            if a.ndim != 3 or int(a.shape[-1]) != int(spec.c_atom):
                _decline_early("unsupported_shape")
            bsz_s, n_atoms_s, _ = (int(d) for d in a.shape)
            if c_l.ndim not in (2, 3) or int(c_l.shape[-1]) != int(spec.c_atom) or int(c_l.shape[0]) not in (1, bsz_s):
                _decline_early("unsupported_c_l_shape")
            if c_l.ndim == 3 and int(c_l.shape[1]) != n_atoms_s:
                _decline_early("unsupported_c_l_shape")
            if (
                rope_cos.ndim != 3
                or tuple(int(d) for d in rope_cos.shape) != tuple(int(d) for d in rope_sin.shape)
                or int(rope_cos.shape[0]) not in (1, bsz_s)
                or int(rope_cos.shape[1]) != n_atoms_s
                or int(rope_cos.shape[2]) != (int(spec.d_s) // 2)
                or rope_cos.dtype != rope_sin.dtype
                or rope_cos.dtype not in (torch.float32, torch.bfloat16)
                or (spec.dialect == "biohub" and rope_cos.dtype != a.dtype)
                or rope_cos.device != a.device
                or rope_sin.device != a.device
            ):
                _decline_early("invalid_position_embeddings")
            if a.is_cuda and (
                (int(spec.single_trans_hidden) % int(spec.c_atom)) != 0
                or (int(spec.single_trans_hidden) // int(spec.c_atom)) not in (2, 4)
            ):
                _decline_early("unsupported_ffn_expansion")
            atom_mask = None
            if len(attn_params) == 5:
                indices, cu_seqlens = attn_params[2], attn_params[3]
                if not (isinstance(indices, torch.Tensor) and isinstance(cu_seqlens, torch.Tensor)):
                    _decline_early("swa_invalid_varlen_params")
                if bool(getattr(indices, "is_meta", False)) or bool(getattr(cu_seqlens, "is_meta", False)):
                    _decline_early("swa_varlen_meta_unverified")
                if (indices.is_cuda or cu_seqlens.is_cuda) and is_in_graph_capture():
                    _decline_early("swa_varlen_validation_during_capture")
                ok_varlen, varlen_mask, zero_invalid_attn_only, varlen_reason = (
                    _extract_prefix_valid_varlen_mask(
                        indices, cu_seqlens, bsz_s, n_atoms_s, a.device, torch_mod=torch
                    )
                )
                if not ok_varlen:
                    _decline_early(varlen_reason)
                atom_mask = varlen_mask
            rope_cos = rope_cos.contiguous()
            rope_sin = rope_sin.contiguous()
            swa_layers = _get_swa_layers_for_detect(inst)
            assert swa_layers is not None
            import torch.nn as _nn
            import torch.nn.functional as _F

            mod_list_bh: list[Any] = []
            for blk_i in swa_layers:
                m_mod = _get_swa_mod_module(blk_i)
                if m_mod is None:
                    m_mod = _get_swa_mod_module(inst)
                if m_mod is None:
                    _decline_early("missing_adaln_linear")
                cond_in = _F.silu(c_l) if isinstance(m_mod, _nn.Linear) else c_l
                m_i = m_mod(cond_in)
                if m_i.ndim == 2:
                    m_i = m_i.unsqueeze(1).expand(-1, n_atoms_s, -1).contiguous()
                mod_list_bh.append(m_i)
            mod_6way = mod_list_bh[0] if len(mod_list_bh) == 1 else torch.stack(mod_list_bh, dim=0)
            if mod_6way.shape[-1] != 6 * spec.c_atom or int(mod_6way.shape[-2]) != n_atoms_s:
                _decline_early("unsupported_mod6_shape")
        else:
            a = bound.values.get("a")
            mod_6way = bound.values.get("mod_6way")
            rope_cos = bound.values.get("rope_cos")
            rope_sin = bound.values.get("rope_sin")
            atom_mask = bound.values.get("atom_mask")
            if not all(isinstance(t, torch.Tensor) for t in (a, mod_6way, rope_cos, rope_sin)):
                _decline_early("non_tensor_inputs")
            if _autograd_active(torch) and (
                a.requires_grad or mod_6way.requires_grad or any(p.requires_grad for p in inst.parameters())
            ):
                _decline_early("autograd_active")
        dtype_ok, (a_in, mod_in), (orig_a_dt, _), dt_reason = _prepare_cuda_bf16_inputs(
            (a, mod_6way), allow_cast_fp32=_bf16_denoiser_enabled()
        )
        if not dtype_ok:
            _decline_early(dt_reason)
        eff_arch = int(detect_cuda_arch_id(a_in.device) or 0) if a_in.is_cuda else 0
        op_flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU) | _op_flag_bit("ATOM_SWA_ROPE")
        if spec.has_qk_norm:
            op_flags |= _op_flag_bit("DIFF_QK_NORM")
        if spec.has_q_bias:
            op_flags |= int(OpFlag.SINGLE_Q_BIAS)
        if spec.has_go_bias:
            op_flags |= int(OpFlag.SINGLE_GO_BIAS)
        _record_slab_owner(inst, GLOBAL_TORCH_SLAB_CACHE)
        entry = GLOBAL_TORCH_SLAB_CACHE.get_or_build(
            inst,
            list(inst.parameters()),
            device=a_in.device,
            arch_id=eff_arch,
            precision_policy="bf16_ref" if a_in.device.type == "cpu" else "bf16",
            model_kind=int(ModelKind.DIFFUSION),
            op_flags=op_flags,
            builder=lambda: pack_pairformer_slab(
                _extract_esmfold2_atom_swa_tensors(inst, spec),
                device=a_in.device,
                model_kind=int(ModelKind.DIFFUSION),
                op_flags=op_flags,
                n_blocks=spec.n_blocks,
                c_z=0,
                c_z_mid=0,
                c_s=spec.c_atom,
                c_m=0,
                h_tri=0,
                d_tri=0,
                h_s=spec.h_s,
                d_s=spec.d_s,
                h_m=0,
                d_m=0,
                trans_factor=max(1, spec.single_trans_hidden // spec.c_atom),
                eps_norm=spec.eps_norm,
                norm_has_offset=False,
                arch_id=eff_arch,
            ),
        )
        ws = _get_workspace(a_in.device)
        mask_arg = (
            atom_mask
            if isinstance(atom_mask, torch.Tensor)
            else torch.ones(a_in.shape[:-1], dtype=torch.uint8, device=a_in.device)
        )
        if zero_invalid_attn_only:
            res = torch_ops.atom_swa_transformer_fwd(
                a_in,
                mod_in,
                rope_cos,
                rope_sin,
                mask_arg,
                entry.slab,
                ws,
                op_flags=op_flags,
                n_blocks=spec.n_blocks,
                h_s=spec.h_s,
                d_s=spec.d_s,
                half_window=spec.half_window,
                single_trans_hidden=spec.single_trans_hidden,
                eps_norm=spec.eps_norm,
                has_gate=spec.has_gate,
                zero_invalid_attn_only=True,
            )
        else:
            res = _try_atom_swa_transformer_fwd(
                a_in,
                mod_in,
                rope_cos,
                rope_sin,
                mask_arg,
                entry.slab,
                ws,
                op_flags=op_flags,
                n_blocks=spec.n_blocks,
                h_s=spec.h_s,
                d_s=spec.d_s,
                half_window=spec.half_window,
                single_trans_hidden=spec.single_trans_hidden,
                eps_norm=spec.eps_norm,
                has_gate=spec.has_gate,
            )
        if res is None:
            _decline_early("native_op_returned_none")
        out_t = _restore_tensor_dtype(res[0] if isinstance(res, tuple) else res, orig_a_dt)
    except _DeclineAtomSwa as _exc:
        decline_reason = _exc.reason
    except Exception:
        decline_reason = "native_op_error"
    if decline_reason is not None:
        record_decline(plugin_name, "atom_swa_transformer_fwd", decline_reason)
        return _fb()
    out_v = maybe_verify_output(
        plugin_name,
        "atom_swa_transformer_fwd",
        inst,
        lambda: _call_orig_without_inference_cache(orig_fn, inst, args, kwargs),
        out_t,
    )
    if not is_verify_declined(plugin_name, "atom_swa_transformer_fwd", inst):
        record_dispatch(plugin_name, "atom_swa_transformer_fwd", a_in.device.type)
    # On verify mismatch, maybe_verify_output already ran orig_fn and returned ref_out.
    return True, out_v


PLUGIN = register_plugin(ESMFold2Plugin())


def patch_esmfold2(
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


def unpatch_esmfold2() -> PatchResult:
    return PLUGIN.unpatch()


def _bind_esmfold2_slab_views(*args: Any, **kwargs: Any) -> bool:
    """Delegate zero-copy BF16 slab view binding to standalone ``esmc``."""
    from ariax_formers.plugins.esmc import _bind_esmfold2_slab_views as _impl

    return bool(_impl(*args, **kwargs))


def _rematerialize_esmfold2_slab_backing(mod: Any) -> int:
    """Restore standalone tensor storage for slab-backed parameters on *mod*."""
    from ariax_formers.plugins.esmc import _rematerialize_esmfold2_slab_backing as _impl

    return int(_impl(mod))


_ESMC_COMBINE_TLS = threading.local()


def current_esmc_combine_request() -> tuple[Any, bool] | None:
    """Return active ``(esm_s_combine, apply_softmax)`` request on this thread, if any."""
    stack = getattr(_ESMC_COMBINE_TLS, "stack", None)
    if not stack:
        return None
    return stack[-1]


@contextlib.contextmanager
def esmc_combine_context(esm_s_combine: Any, *, apply_softmax: bool = False) -> Any:
    """Scope streaming ``esm_s_combine`` weights for nested ``hf_esmc_model`` calls."""
    stack = getattr(_ESMC_COMBINE_TLS, "stack", None)
    if stack is None:
        stack = []
        _ESMC_COMBINE_TLS.stack = stack
    stack.append((esm_s_combine, bool(apply_softmax)))
    try:
        yield
    finally:
        stack.pop()


def _run_esmfold2_esmc_combine(
    x: Any,
    sequence_id: Any | None,
    slab: Any,
    spec: Any,
    esm_s_combine: Any | None,
    *,
    save_for_bwd: bool = False,
    x_out_is_fp32: bool = True,
    apply_softmax: bool = False,
    seqlen_offset: int = 0,
) -> tuple[Any, Any]:
    """Run ESMC inside ESMFold2 with streaming ``esm_s_combine`` weights.

    Uses ``esmc._run_esmc_stack_op(..., combine_weights=..., combine_out_is_fp32=True)``
    when streaming combine is applicable (no grad tape required); falls back cleanly
    to standard ``output_hidden_states`` (``collect_all=True``) + FP32 weighted sum
    otherwise.
    """
    import torch
    from ariax_formers.plugins import esmc as _esmc_plugin

    off = int(seqlen_offset)
    off_kw = {"seqlen_offset": off} if off else {}
    if esm_s_combine is not None and not save_for_bwd:
        cw = esm_s_combine.to(device=x.device, dtype=torch.float32)
        if apply_softmax:
            cw = torch.softmax(cw, dim=0)
        try:
            return _esmc_plugin._run_esmc_stack_op(
                x,
                sequence_id,
                slab,
                spec,
                collect_all=False,
                save_for_bwd=False,
                x_out_is_fp32=bool(x_out_is_fp32),
                combine_weights=cw.contiguous(),
                combine_out_is_fp32=True,
                **off_kw,
            )
        except (RuntimeError, NotImplementedError, ValueError, TypeError):
            pass

    x_out, all_h = _esmc_plugin._run_esmc_stack_op(
        x,
        sequence_id,
        slab,
        spec,
        collect_all=True,
        save_for_bwd=bool(save_for_bwd),
        x_out_is_fp32=bool(x_out_is_fp32),
        **off_kw,
    )
    if esm_s_combine is None:
        return x_out, all_h
    cw = esm_s_combine.to(device=all_h.device, dtype=torch.float32)
    if apply_softmax:
        cw = torch.softmax(cw, dim=0)
    comb_out = (all_h.float() * cw.reshape(-1, 1, 1, 1)).sum(dim=0)
    return x_out, comb_out
