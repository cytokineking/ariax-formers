# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.1
"""Zero-patch PyTorch plugin for **ESMFold2** ``C_z=256`` TriMul+SwiGLU pair trunk.

Strictly targets ESMFold2's recurrent pair-only trunk (``C_z=256``, ``C_s=0``,
``SKIP_TRIATTN | TRANS_SWIGLU``, 48 blocks Full / 24 blocks Fast) and explicitly
**rejects** ESMFold v1 (``C_z=128``, ``C_s=1024``, ReLU, TriAttn present).
"""
from __future__ import annotations

import contextlib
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
    is_instance_method_patched,
    patch_instance_method,
    unpatch_instance_method,
)
from ariax_formers.plugins import PatchResult, UpstreamPlugin, register_plugin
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
    _is_swiglu_transition,
    _mask_tensor_to_binary_bool,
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
)

_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_SCANNED_SWA_CONTAINERS: weakref.WeakSet[Any] = weakref.WeakSet()
_STATE_LOCK = threading.RLock()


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
    allow_unknown_kwargs=False,
)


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
    import torch
    from ariax_formers.torch.build import detect_cuda_arch_id
    from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab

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
        return False, fallback()
    if raw_mask is not None and not isinstance(raw_mask, torch.Tensor):
        return False, fallback()
    if z.device.type == "cuda" and z.dtype not in (torch.bfloat16, torch.float32):
        record_decline("esmfold2", "trunk", f"unsupported_dtype:{z.dtype}")
        return False, fallback()
    rec_ok, n_passes = _resolve_static_recycles(
        self, bound.signature, bound.values.get("no_recycles")
    )
    if not rec_ok:
        return False, fallback()
    pm_was_none = raw_mask is None
    if raw_mask is None:
        pair_mask = torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device)
    elif raw_mask.ndim == z.ndim - 2 and tuple(raw_mask.shape) == tuple(z.shape[:-2]):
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
    if not _supported_batch_and_masks(z, pair_mask=pair_mask):
        return False, fallback()
    if _autograd_active(torch) and pair_mask.requires_grad:
        return False, fallback()
    ok, _ = _can_accelerate_module(self, z, allow_frozen_input_grad=eff_enable_frozen_bwd)
    if not ok:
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
        return False, fallback()
    if z.device.type == "cuda":
        arch_raw = detect_cuda_arch_id(z.device)
        if arch_raw is None:
            record_decline("esmfold2", "trunk", "unsupported_cuda_arch")
            return False, fallback()
        eff_arch = int(arch_raw)
    else:
        eff_arch = 0
    call_flags = slab_op_flags | mask_flags
    try:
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
        ws = _get_workspace(z.device)
        z_cur = z
        if save_for_bwd:
            if is_verify_declined("esmfold2", "pairformer_fwd", self):
                return False, fallback()
            empty_s_dtype = torch.bfloat16 if z.dtype == torch.float32 else z.dtype
            empty_s = torch.empty((0,), dtype=empty_s_dtype, device=z.device)
            empty_sm = torch.empty((0,), dtype=z.dtype, device=z.device)
            pf_flags = call_flags & ~int(OpFlag.SINGLE_APB)
            for _ in range(n_passes):
                _, z_cur, _ = torch.ops.ariax_formers.pairformer_fwd(
                    empty_s, z_cur, empty_sm, pair_mask, entry.slab, ws,
                    int(ModelKind.ESMFOLD2), pf_flags, spec.n_blocks, spec.c_z_mid,
                    0, 0, 0, 0, spec.pair_trans_hidden, 0,
                    spec.eps_norm, -1e9, spec.norm_has_offset, True,
                )
            out = maybe_verify_output("esmfold2", "pairformer_fwd", self, fallback, z_cur)
            if is_verify_declined("esmfold2", "pairformer_fwd", self):
                return False, out
            record_dispatch("esmfold2", "pairformer_fwd", z.device.type)
            return True, out
        else:
            if is_verify_declined("esmfold2", "pair_only_fwd", self):
                return False, fallback()
            for _ in range(n_passes):
                z_cur, _ = torch.ops.ariax_formers.pair_only_fwd(
                    z_cur, pair_mask, entry.slab, ws,
                    int(ModelKind.ESMFOLD2), call_flags, spec.n_blocks, spec.c_z_mid,
                    0, 0, spec.pair_trans_hidden,
                    spec.eps_norm, spec.norm_has_offset, False,
                )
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
    if target in _ORIGINAL_INST_FORWARDS:
        return PatchResult("esmfold2", active=True, reason="already_patched", patched_symbols=(f"{type(target).__name__}.forward",))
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
    if orig is None and not restored:
        return PatchResult("esmfold2", active=False, reason="not_patched")
    if not restored and orig is not None:
        _restore_orig_forward(target, orig)
    try:
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE
        GLOBAL_TORCH_SLAB_CACHE.invalidate(target)
    except ImportError:
        pass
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

    def patch(
        self,
        *,
        strict: bool = False,
        enable_frozen_bwd: bool = True,
        precision_mode: str | None = None,
        allow_inference_cache: bool = False,
    ) -> PatchResult:
        if not native_trunk_enabled():
            return PatchResult(self.name, active=False, reason="disabled_by_env")
        from ariax_formers.plugins import check_plugin_backend_eligibility

        inelig = check_plugin_backend_eligibility(self.name, strict=strict)
        if inelig is not None:
            return inelig
        eff_precision_mode = _resolve_torch_plugin_precision_mode(precision_mode)

        import importlib

        self._enable_frozen_bwd = bool(enable_frozen_bwd)
        self._precision_mode = eff_precision_mode
        self._allow_inference_cache = bool(allow_inference_cache)
        patched: list[str] = []
        seen_classes: set[int] = set()
        found_any = bool(self._active)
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
            if cur_owner is not None and cur_owner != self.name:
                continue

            def _make_wrapper(orig_fn: Any) -> Any:
                @functools.wraps(orig_fn)
                def _cls_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                    target = _unwrap_esmfold2_target(inst)
                    if (
                        detect_esmfold2_module(inst) is not None
                        and target not in _ORIGINAL_INST_FORWARDS
                        and not is_instance_method_patched(target, "forward")
                    ):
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
            sym = f"{mod_name}.{cls_name}.forward"
            self._patched_symbols.append(sym)
            patched.append(sym)

        # Hook Biohub & HuggingFace ESMFold2 DiffusionTransformer, +-64 SWA atom stacks, and Kabsch SVD.
        for mod_name, cls_name in (
            ("esm.models.esmfold2.layers", "DiffusionTransformer"),
            ("transformers.models.esmfold2.modeling_esmfold2", "EsmFold2DiffusionTransformer"),
            ("transformers.models.esmfold2.modeling_esmfold2_common", "DiffusionTransformer"),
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
            if cur_owner is not None and cur_owner != self.name:
                continue

            def _make_ef2_diff_wrapper(orig_fn: Any) -> Any:
                @functools.wraps(orig_fn)
                def _cls_ef2_diff_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                    if is_instance_method_patched(inst, "forward"):
                        return orig_fn(inst, *args, **kwargs)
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
            sym = f"{mod_name}.{cls_name}.forward"
            self._patched_symbols.append(sym)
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
            if cur_owner is not None and cur_owner != self.name:
                continue

            def _make_ef2_swa_wrapper(orig_fn: Any) -> Any:
                @functools.wraps(orig_fn)
                def _cls_ef2_swa_forward(inst: Any, *args: Any, **kwargs: Any) -> Any:
                    if is_instance_method_patched(inst, "forward"):
                        return orig_fn(inst, *args, **kwargs)
                    handled = False
                    out: Any = None
                    try:
                        if detect_esmfold2_atom_swa_module(inst) is not None:
                            handled, out = _dispatch_esmfold2_atom_swa_call(
                                inst, orig_fn, args, kwargs, plugin_name=self.name, _invoke_fallback=False
                            )
                        else:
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
            sym = f"{mod_name}.{cls_name}.forward"
            self._patched_symbols.append(sym)
            patched.append(sym)
            swa_patched_count += 1
        if swa_patched_count == 0 and found_any and get_env_bool("AFM_VERBOSE"):
            print(
                f"[ariax-formers:esmfold2] No SWA atom classes matched during patch() "
                f"(checked {len(swa_targets)} targets).",
                file=sys.stderr,
                flush=True,
            )

        kabsch_added = _patch_weighted_rigid_align_symbols(
            self.name,
            (
                ("esm.models.esmfold2.layers", "_weighted_rigid_align"),
                ("esm.models.esmfold2.layers", "weighted_rigid_align"),
                ("transformers.models.esmfold2.modeling_esmfold2", "_weighted_rigid_align"),
                ("transformers.models.esmfold2.generation_esmfold2", "_weighted_rigid_align"),
            ),
            self._patched_symbols,
        )
        if kabsch_added:
            found_any = True
            patched.extend(kabsch_added)

        if not found_any:
            reason = "esmfold2_not_installed"
            if strict:
                raise RuntimeError(f"ESMFold2 plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)
        self._active = True
        return PatchResult(self.name, active=True, reason="patched", patched_symbols=tuple(patched))

    def unpatch(self) -> PatchResult:
        with _STATE_LOCK:
            insts = list(_AUTO_PATCHED_INSTANCES)
            _AUTO_PATCHED_INSTANCES.clear()
            _SCANNED_SWA_CONTAINERS.clear()
        for inst in insts:
            unpatch_module(inst)
        try:
            from ariax_formers.plugins import boltz2 as _b2

            for inst in insts:
                _b2._reset_diff_graph_runner(inst)
        except Exception:
            pass
        PATCH_MANAGER.unpatch_plugin(self.name)
        self._patched_symbols.clear()
        self._active = False
        return PatchResult(self.name, active=False, reason="unpatched")


# ---------------------------------------------------------------------------
# Standalone Layer-2 ESMFold2 DiffusionTransformer & +-64 SWA Atom stacks
# ---------------------------------------------------------------------------

_EF2_DIFF_NOOP_PARAMS: dict[str, Any] = {
    "use_cache": one_of(None, False),
    "return_intermediates": one_of(None, False, True),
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
    "beta": lambda v: v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) == 0.0),
    "num_diffusion_samples": lambda v: v is None or (isinstance(v, int) and not isinstance(v, bool) and v >= 1),
    "inference_cache": None,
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


def _select_ef2_atom_swa_contract(orig_fn: Any) -> CallContract:
    try:
        params = inspect.signature(orig_fn).parameters
    except (TypeError, ValueError):
        return _EF2_ATOM_SWA_CONTRACT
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
    functional_adaln: bool = False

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


def _get_ef2_adaln_parts(obj: Any) -> tuple[Any | None, Any | None, Any | None]:
    import torch

    if obj is None:
        return None, None, None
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


def _matches_biohub_functional_diff(mod: Any, spec: ESMFold2DiffSpec) -> bool:
    """Validate the esm 3.4.1.post1 layout before accepting a missing LN module."""
    import torch.nn as nn

    c, cond, z = spec.c_s, spec.c_s_cond, spec.c_z
    h, d, hidden = spec.h_s, spec.d_s, spec.single_trans_hidden
    if not (z > 0 and h * d == c and d <= 64 and spec.eps_norm == 1e-5):
        return False

    def linear(layer: Any, inputs: int, outputs: int, bias: bool = False) -> bool:
        return (
            type(layer) is nn.Linear
            and layer.weight.shape == (outputs, inputs)
            and (layer.bias is not None) == bias
        )

    for attn, tr in zip(mod.attn_blocks, mod.transition_blocks):
        for layer in (attn, tr):
            norm = getattr(layer, "adaln", None)
            scale = getattr(norm, "s_scale", None)
            if not (
                isinstance(scale, nn.Parameter) and scale.shape == (cond,)
                and getattr(norm, "d_model", None) == c and getattr(norm, "d_cond", None) == cond
                and getattr(norm, "eps", None) == spec.eps_norm
                and set(norm._modules) == {"s_gate", "s_shift"}
                and linear(norm.s_gate, cond, c, bias=True) and linear(norm.s_shift, cond, c)
            ):
                return False
        if not (
            set(attn._modules) == {
                "adaln", "q_proj", "kv_proj", "g_proj", "out_proj", "out_gate",
                "pair_norm", "pair_bias_proj",
            }
            and set(tr._modules) == {"adaln", "lin_swish", "lin_out", "output_gate"}
            and getattr(attn, "_kernel_backend", None) in (None, "fused")
            and getattr(attn, "num_heads", None) == h and getattr(attn, "head_dim", None) == d
            and getattr(attn, "scale", None) == d**-0.5
            and type(attn.pair_norm) is nn.LayerNorm and attn.pair_norm.normalized_shape == (z,)
            and attn.pair_norm.eps == spec.eps_norm
            and attn.pair_norm.weight is not None and attn.pair_norm.bias is not None
            and linear(attn.pair_bias_proj, z, h)
            and linear(attn.q_proj, c, c, bias=True) and linear(attn.kv_proj, c, 2 * c)
            and linear(attn.g_proj, c, c) and linear(attn.out_proj, c, c)
            and linear(attn.out_gate, cond, c, bias=True)
            and linear(tr.lin_swish, c, 2 * hidden) and linear(tr.lin_out, hidden, c)
            and linear(tr.output_gate, cond, c, bias=True)
        ):
            return False
    return True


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
    a0 = attn_blocks[0]
    t0 = trans_blocks[0]
    q_lin = _get_linear(a0, ("q_proj", "proj_q", "linear_q"))
    kv_lin = _get_linear(a0, ("kv_proj", "proj_kv"))
    k_lin = _get_linear(a0, ("k_proj", "proj_k", "linear_k"))
    v_lin = _get_linear(a0, ("v_proj", "proj_v", "linear_v"))
    g_lin = _get_linear(a0, ("g_proj", "gate_proj", "proj_g", "linear_g"))
    o_lin = _get_linear(a0, ("out_proj", "o_proj", "proj_o", "linear_o"))
    if q_lin is None or g_lin is None or o_lin is None:
        return None
    if kv_lin is None and (k_lin is None or v_lin is None):
        return None
    c_s = int(q_lin.in_features)
    hd = int(q_lin.out_features)
    if c_s <= 0 or hd <= 0 or int(o_lin.in_features) != hd or int(o_lin.out_features) != c_s:
        return None
    if kv_lin is not None and int(kv_lin.out_features) != 2 * hd:
        return None
    z_lin = _get_linear(a0, ("proj_z", "linear_z", "pair_bias_proj", "z", "b_proj"))
    h_s = int(getattr(a0, "num_heads", getattr(a0, "n_heads", getattr(a0, "no_heads", 0))) or 0)
    if h_s <= 0 and z_lin is not None:
        h_s = int(z_lin.out_features)
    if h_s <= 0 or (hd % h_s) != 0:
        return None
    d_s = hd // h_s
    c_z = int(z_lin.in_features) if z_lin is not None else 0
    precomp = z_lin is None
    a_adaln = _get_sub(a0, ("adaln", "condition_norm", "norm_a"))
    t_adaln = _get_sub(t0, ("adaln", "condition_norm", "norm_a"))
    a_og = _get_linear(a0, ("out_gate", "output_gate", "og", "proj_og"))
    t_og = _get_linear(t0, ("output_gate", "out_gate", "og", "proj_og"))
    if a_adaln is None or t_adaln is None or a_og is None or t_og is None:
        return None
    ln_s, gamma, beta = _get_ef2_adaln_parts(a_adaln)
    gdims = _ef2_gamma_dims(gamma, c_s)
    if gdims is None or beta is None:
        return None
    c_s_cond, g_out = gdims
    if g_out != c_s or int(beta.in_features) != c_s_cond or int(beta.out_features) != c_s:
        return None
    lin_swish = _get_linear(t0, ("lin_swish", "gate_up_proj", "w12", "fc_in", "fc12"))
    lin_out = _get_linear(t0, ("lin_out", "down_proj", "w3", "fc3", "linear_o"))
    if lin_swish is not None and lin_out is not None:
        if int(lin_swish.out_features) != 2 * int(lin_out.in_features):
            return None
        st_hidden = int(lin_out.in_features)
    else:
        ta = _get_linear(t0, ("fc1", "w_a", "linear_a", "a"))
        tb = _get_linear(t0, ("fc2", "w_b", "linear_b", "b"))
        to = _get_linear(t0, ("fc3", "w_out", "linear_o", "o"))
        if ta is None or tb is None or to is None:
            return None
        st_hidden = int(ta.out_features)
    if st_hidden <= 0 or (st_hidden % c_s) != 0:
        return None
    tf = st_hidden // c_s
    if tf not in (2, 4):
        return None
    norm = a_adaln if ln_s is None else ln_s
    eps = float(getattr(norm, "eps", getattr(mod, "eps", 1e-5)))
    spec = ESMFold2DiffSpec(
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
        has_q_bias=q_lin.bias is not None,
        has_go_bias=(g_lin.bias is not None) or (o_lin.bias is not None),
        returns_tuple=True,
        c_s_cond=c_s_cond,
        functional_adaln=ln_s is None,
    )
    if spec.functional_adaln and not _matches_biohub_functional_diff(mod, spec):
        return None
    return spec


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


def _extract_ef2_adaln(
    dst: dict[str, Any], prefix: str, adaln: Any, *, functional: bool = False
) -> None:
    import torch
    import torch.nn as nn

    if functional:
        # s_scale weights F.layer_norm(s), not a diagonal gamma projection.
        dst[f"{prefix}.ln_s.w"] = adaln.s_scale
        gamma, beta = adaln.s_gate, adaln.s_shift
    else:
        ln_s, gamma, beta = _get_ef2_adaln_parts(adaln)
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
            _extract_ef2_adaln(
                out, f"{p}.apb.adaln", _get_sub(attn, ("adaln", "condition_norm", "norm_a")),
                functional=spec.functional_adaln,
            )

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
            _extract_ef2_adaln(
                out, f"{p}.ct.adaln", _get_sub(trans, ("adaln", "condition_norm", "norm_a")),
                functional=spec.functional_adaln,
            )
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
    qkv_lin = _get_linear(attn, ("qkv_proj", "qkv", "proj_qkv"))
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
    # HF EsmFold2AtomLayer uses parameterless RMSNorm matching atom_swa_transformer_fwd.
    for ln_attr in ("input_layernorm", "post_attention_layernorm"):
        ln_mod = getattr(blk, ln_attr, None)
        if ln_mod is not None:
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
    qn = getattr(attn, "q_norm", None)
    kn = getattr(attn, "k_norm", None)
    if (qn is None) != (kn is None):
        return None
    if qn is not None and kn is not None:
        qw = getattr(qn, "weight", None)
        kw = getattr(kn, "weight", None)
        if isinstance(qw, torch.Tensor) and int(qw.numel()) != d_s:
            return None
        if isinstance(kw, torch.Tensor) and int(kw.numel()) != d_s:
            return None
        has_qk_norm = True
    else:
        has_qk_norm = bool(getattr(attn, "use_qk_rmsnorm", False) or getattr(attn, "use_qk_norm", False))
    act_name = str(
        getattr(mlp, "activation_name", getattr(mlp, "act_name", getattr(mlp, "swiglu_order", getattr(mlp, "_swiglu_order", ""))))
        or ""
    ).strip().lower()
    if act_name and act_name not in _SWA_SUPPORTED_ACTS:
        return None
    gu = _get_linear(mlp, ("gate_up_proj", "lin_swish", "w12", "fc12"))
    fc1 = _get_linear(mlp, ("fc1", "w_a", "a"))
    fc2 = _get_linear(mlp, ("fc2", "w_b", "b"))
    dn = _get_linear(mlp, ("down_proj", "lin_out", "w3", "fc3"))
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
    eps = 1e-6 if eps_src is None else eps_src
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
        qkv = _get_linear(attn, ("qkv_proj", "qkv", "proj_qkv"))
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
        gu = _get_linear(mlp, ("gate_up_proj", "lin_swish", "w12", "fc12"))
        dn = _get_linear(mlp, ("down_proj", "lin_out", "w3", "fc3"))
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


def _biohub_functional_decline(spec: ESMFold2DiffSpec, bound: Any) -> str | None:
    """Biohub repeats one raw pair tensor and key mask across diffusion samples."""
    import torch
    from ariax_formers.torch.weight_cache import is_in_graph_capture

    a, s = bound.values["a"], bound.values["s_cond"]
    z, mask = bound.values["z_bias"], bound.values.get("seq_mask")
    if bound.noop_values.get("return_intermediates"):
        return "return_intermediates"
    if bound.noop_values.get("beta", 0.0) is None:
        return "unsupported_beta"
    if is_in_graph_capture():
        return "graph_capture"
    samples = bound.noop_values.get("num_diffusion_samples", 1)
    if (
        a.ndim != 3 or a.shape[0] != samples or bound.noop_values.get("multiplicity", 1) != 1
        or a.shape[1] == 0 or a.shape[2] != spec.c_s or s.shape[:2] != a.shape[:2] or s.ndim != 3
    ):
        return "unsupported_sample_layout"
    # Rank-3 z in esm is a scalar bias per pair, not Ariax's raw [L, L, C_z].
    length = a.shape[1]
    if not isinstance(z, torch.Tensor) or z.shape != (1, length, length, spec.c_z):
        return "unsupported_pair_layout"
    if a.device.type not in ("cuda", "cpu") or s.device != a.device or z.device != a.device:
        return "unsupported_device"
    if a.dtype not in (torch.float32, torch.bfloat16) or s.dtype != a.dtype:
        return "unsupported_activation_dtype"
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.shape != (1, length) or mask.device != a.device:
            return "unsupported_mask_layout"
        # An empty key set need not give the same softmax with finite and hard masking.
        if _classify_single_mask_all_valid(mask) != "all_valid":
            binary = _mask_tensor_to_binary_bool(mask)
            if binary is None or not bool(binary.any()):
                return "unsupported_key_mask"
    return None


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
        a = bound.values.get("a")
        s_cond = bound.values.get("s_cond")
        z_bias = bound.values.get("z_bias")
        seq_mask = bound.values.get("seq_mask")
        if not (isinstance(a, torch.Tensor) and isinstance(s_cond, torch.Tensor)):
            record_decline(plugin_name, "diff_transformer", "non_tensor_inputs")
            return _fb()
        if int(s_cond.shape[-1]) != int(spec.c_s_cond):
            record_decline(plugin_name, "diff_transformer", "s_cond_dim_mismatch")
            return _fb()
        if spec.functional_adaln:
            reason = _biohub_functional_decline(spec, bound)
            if reason:
                record_decline(plugin_name, "diff_transformer", reason)
                return _fb()
        # Decouple list[Tensor] precomputed attention_biases acceptance from spec.precomputed_bias:
        # HF transformers 5.27.1 EsmFold2DiffusionTransformer keeps pair_bias_proj AND passes
        # attention_biases: list[Tensor].
        is_bias_list = isinstance(z_bias, (list, tuple))
        if not (isinstance(z_bias, torch.Tensor) or is_bias_list):
            record_decline(plugin_name, "diff_transformer", "unsupported_z_bias_type")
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
        if spec.functional_adaln and a.is_cuda and not allow_fp32_cast and a.dtype == torch.float32:
            record_decline(plugin_name, "diff_transformer", "cuda_dtype_not_bf16")
            return _fb()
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
        b_samples = int(a_in.shape[0]) if a_in.ndim == 3 else 1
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
                if a_in.is_cuda or spec.functional_adaln
                else None
            )
            if proj_info is not None:
                if spec.functional_adaln and a_in.is_cuda:
                    from ariax_formers.torch.ops import _maybe_cuda_ext

                    ext = _maybe_cuda_ext(a_in)
                    required = (
                        "afm_torch_bias_projection_pack_v2",
                        "afm_torch_diff_precompute_biases_v2",
                        "afm_torch_diff_transformer_fwd",
                    )
                    if not all(callable(getattr(ext, name, None)) for name in required):
                        record_decline(plugin_name, "diff_transformer", "projection_v2_unavailable")
                        return _fb()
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

        # The raw diffusion slab has norm_has_offset=False. Biohub's affine
        # pair_norm requires the V2 projection (scale + offset) and stripped slab.
        if dispatch_slab is None and spec.functional_adaln:
            record_decline(plugin_name, "diff_transformer", "affine_pair_projection_unavailable")
            return _fb()
        if dispatch_slab is None:
            def _extract_slab_weights() -> dict[str, Any]:
                w = _extract_ef2_diff_tensors(inst, spec)
                if eff_precomp and not spec.precomputed_bias:
                    return _strip_raw_apb_pair_weights(w)
                return w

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
        if is_verify_declined(plugin_name, "diff_transformer_fwd", inst):
            record_decline(plugin_name, "diff_transformer_fwd", "verify_mismatch_cached")
            return _fb()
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
        lambda: orig_fn(inst, *args, **kwargs),
        cand,
    )
    if not is_verify_declined(plugin_name, "diff_transformer_fwd", inst):
        record_dispatch(plugin_name, "diff_transformer_fwd", a_in.device.type)
        return True, out
    return False, out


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

    try:
        import torch
        from ariax_formers.torch import ops as torch_ops
        from ariax_formers.torch.build import detect_cuda_arch_id
        from ariax_formers.torch.ops import ModelKind, OpFlag, pack_pairformer_slab
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

        spec = detect_esmfold2_atom_swa_module(inst)
        if spec is None:
            record_decline(plugin_name, "atom_swa_transformer_fwd", "spec_not_matched")
            return _fb()
        if not native_trunk_enabled():
            record_decline(plugin_name, "atom_swa_transformer_fwd", "disabled_by_env")
            return _fb()
        if getattr(inst, "training", False):
            record_decline(plugin_name, "atom_swa_transformer_fwd", "training_mode")
            return _fb()
        if not callable(getattr(torch_ops, "atom_swa_transformer_fwd", None)):
            record_decline(plugin_name, "atom_swa_transformer_fwd", "atom_swa_op_unavailable")
            return _fb()
        swa_contract = _select_ef2_atom_swa_contract(orig_fn)
        bound, bind_reason = bind_strict_reason(
            orig_fn, inst, args, kwargs, contract=swa_contract
        )
        if bound is None:
            record_decline(plugin_name, "atom_swa_transformer_fwd", f"contract_mismatch:{bind_reason}")
            return _fb()
        if swa_contract is _EF2_ATOM_SWA_HF_CONTRACT:
            a = bound.values.get("a")
            atom_cond = bound.values.get("atom_conditioning")
            pos_emb = bound.values.get("position_embeddings")
            attn_mask = bound.values.get("attention_mask")
            if not (isinstance(a, torch.Tensor) and isinstance(atom_cond, torch.Tensor)):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "non_tensor_inputs")
                return _fb()
            if not isinstance(pos_emb, (tuple, list)) or len(pos_emb) != 2 or not all(isinstance(t, torch.Tensor) for t in pos_emb):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "invalid_position_embeddings")
                return _fb()
            rope_cos, rope_sin = pos_emb
            if _autograd_active(torch) and (
                a.requires_grad
                or atom_cond.requires_grad
                or rope_cos.requires_grad
                or rope_sin.requires_grad
                or any(p.requires_grad for p in inst.parameters())
            ):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "autograd_active")
                return _fb()
            if a.ndim != 3 or int(a.shape[-1]) != int(spec.c_atom):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "unsupported_shape")
                return _fb()
            bsz_s, n_atoms_s, _ = (int(d) for d in a.shape)
            if attn_mask is None:
                if n_atoms_s > int(spec.half_window) + 1:
                    record_decline(plugin_name, "atom_swa_transformer_fwd", "swa_missing_local_band_mask")
                    return _fb()
                atom_mask = None
            elif not isinstance(attn_mask, torch.Tensor):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "unsupported_attention_mask")
                return _fb()
            elif attn_mask.ndim in (1, 2):
                if int(attn_mask.shape[-1]) != n_atoms_s:
                    record_decline(plugin_name, "atom_swa_transformer_fwd", "unsupported_attention_mask")
                    return _fb()
                if n_atoms_s > int(spec.half_window) + 1:
                    record_decline(plugin_name, "atom_swa_transformer_fwd", "swa_missing_local_band_mask")
                    return _fb()
                atom_mask = attn_mask
            elif attn_mask.ndim == 4:
                is_band_equiv, _has_valid_mask, key_valid_u8, fail_reason = _validate_4d_swa_mask(
                    attn_mask, n_atoms_s, int(spec.half_window), torch_mod=torch
                )
                if not is_band_equiv:
                    record_decline(plugin_name, "atom_swa_transformer_fwd", fail_reason)
                    return _fb()
                atom_mask = key_valid_u8
            else:
                record_decline(plugin_name, "atom_swa_transformer_fwd", "unsupported_attention_mask")
                return _fb()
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
                    record_decline(plugin_name, "atom_swa_transformer_fwd", "missing_adaln_linear")
                    return _fb()
                cond_in = _F.silu(atom_cond) if isinstance(m_mod, _nn.Linear) else atom_cond
                mod_list.append(m_mod(cond_in))
            mod_6way = mod_list[0] if len(mod_list) == 1 else torch.stack(mod_list, dim=0)
            if mod_6way.shape[-1] != 6 * spec.c_atom or int(mod_6way.shape[-2]) != n_atoms_s:
                record_decline(plugin_name, "atom_swa_transformer_fwd", "unsupported_mod6_shape")
                return _fb()
            if mod_6way.ndim == 3 and int(mod_6way.shape[0]) not in (1, bsz_s):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "unsupported_mod6_shape")
                return _fb()
        else:
            a = bound.values.get("a")
            mod_6way = bound.values.get("mod_6way")
            rope_cos = bound.values.get("rope_cos")
            rope_sin = bound.values.get("rope_sin")
            atom_mask = bound.values.get("atom_mask")
            if not all(isinstance(t, torch.Tensor) for t in (a, mod_6way, rope_cos, rope_sin)):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "non_tensor_inputs")
                return _fb()
            if _autograd_active(torch) and (
                a.requires_grad or mod_6way.requires_grad or any(p.requires_grad for p in inst.parameters())
            ):
                record_decline(plugin_name, "atom_swa_transformer_fwd", "autograd_active")
                return _fb()
        dtype_ok, (a_in, mod_in), (orig_a_dt, _), dt_reason = _prepare_cuda_bf16_inputs(
            (a, mod_6way), allow_cast_fp32=_bf16_denoiser_enabled()
        )
        if not dtype_ok:
            record_decline(plugin_name, "atom_swa_transformer_fwd", dt_reason)
            return _fb()
        eff_arch = int(detect_cuda_arch_id(a_in.device) or 0) if a_in.is_cuda else 0
        op_flags = int(OpFlag.SINGLE_APB | OpFlag.SINGLE_ADALN | OpFlag.TRANS_SWIGLU) | _op_flag_bit("ATOM_SWA_ROPE")
        if spec.has_qk_norm:
            op_flags |= _op_flag_bit("DIFF_QK_NORM")
        if spec.has_q_bias:
            op_flags |= int(OpFlag.SINGLE_Q_BIAS)
        if spec.has_go_bias:
            op_flags |= int(OpFlag.SINGLE_GO_BIAS)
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
            record_decline(plugin_name, "atom_swa_transformer_fwd", "native_op_returned_none")
            return _fb()
        out_t = _restore_tensor_dtype(res[0] if isinstance(res, tuple) else res, orig_a_dt)
    except Exception:
        record_decline(plugin_name, "atom_swa_transformer_fwd", "native_op_error")
        return _fb()
    out_v = maybe_verify_output(
        plugin_name,
        "atom_swa_transformer_fwd",
        inst,
        lambda: orig_fn(inst, *args, **kwargs),
        out_t,
    )
    if not is_verify_declined(plugin_name, "atom_swa_transformer_fwd", inst):
        record_dispatch(plugin_name, "atom_swa_transformer_fwd", a_in.device.type)
        return True, out_v
    return False, out_v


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
) -> tuple[Any, Any]:
    """Run ESMC inside ESMFold2 with streaming ``esm_s_combine`` weights.

    Uses ``esmc._run_esmc_stack_op(..., combine_weights=..., combine_out_is_fp32=True)``
    when streaming combine is applicable (no grad tape required); falls back cleanly
    to standard ``output_hidden_states`` (``collect_all=True``) + FP32 weighted sum
    otherwise.
    """
    import torch
    from ariax_formers.plugins import esmc as _esmc_plugin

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
    )
    if esm_s_combine is None:
        return x_out, all_h
    cw = esm_s_combine.to(device=all_h.device, dtype=torch.float32)
    if apply_softmax:
        cw = torch.softmax(cw, dim=0)
    comb_out = (all_h.float() * cw.reshape(-1, 1, 1, 1)).sum(dim=0)
    return x_out, comb_out
