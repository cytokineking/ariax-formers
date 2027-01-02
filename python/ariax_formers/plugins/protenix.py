# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch PyTorch plugin for **Protenix v1 & v2** (and **DISCO**).

Auto-detects **Protenix v1** (``C_z=128, H_tri=4, D_tri=32``) versus
**Protenix v2** (``C_z=256, H_tri=8, D_tri=32``) directly from weight shapes.
Also hooks **DISCO** (``disco.model.modules.*``), whose ``PairformerStack``,
``DiffusionTransformer``, ``AtomTransformer``, and ``DiffusionModule`` /
``JointDiffusionModule`` share the Protenix/AF3 module anatomy (with
``default_kv_mode="none"`` on DISCO's self-KV ``AtomTransformer``).
Supports both ``PairformerStack`` and ``MSAModule``, preserves ``state_dict()``
and parameter identity verbatim, and fails open during training or autograd.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import functools
import logging
import random
import sys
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
from ariax_formers.plugins.boltz2 import (
    _APB_ATTRS,
    _OPM_ATTRS,
    _PWA_ATTRS,
    _TA_END_ATTRS,
    _TA_START_ATTRS,
    _TM_ATTRS,
    _TM_IN_ATTRS,
    _TM_OUT_ATTRS,
    _TS_ATTRS,
    _TZ_ATTRS,
    _attach_weak_wrapped,
    _autograd_active,
    _bind_contract_or_varargs,
    _can_accelerate_module,
    _capture_orig_forward,
    _capture_orig_kind,
    _check_block_unsupported_flags,
    _detect_bias_flags,
    _extract_apb,
    _extract_opm,
    _extract_pwa,
    _extract_transition,
    _extract_triattn,
    _extract_trimul,
    _get_apb_z_norm_and_linear,
    _get_blk_sub,
    _get_layers,
    _get_linear,
    _get_linear_with_sub,
    _get_orig_sig_target,
    _get_sub,
    _get_workspace,
    _infer_norm_eps,
    _infer_trans_factor,
    _invoke_orig_attr,
    _is_capturing_uncached,
    _is_combined_all_valid_mask_flags,
    _is_pair_mask_supported_for_native,
    _is_swiglu_transition,
    _norm_has_offset,
    _patch_weighted_rigid_align_symbols,
    _prec_forbids_frozen_bwd,
    _prepare_cuda_bf16_inputs,
    _prepare_dict_msa_inputs,
    _resolve_cuda_arch_for_device,
    _resolve_op_mask_flags,
    _resolve_op_mask_flags_and_class,
    _resolve_precision_mode_flags,
    _resolve_torch_plugin_precision_mode,
    _PRECISION_MODE_ATTRS,
    _restore_orig_forward,
    _restore_tensor_dtype,
    _supported_batch_and_masks,
    _tag_all_valid_mask,
    _transition_hidden_dim,
    _validate_trans_factor,
    detect_atom_transformer_module,
    detect_diffusion_transformer_module,
    patch_atom_transformer_module,
    patch_diffusion_transformer_module,
)

logger = logging.getLogger("ariax_formers.plugins.protenix")

_PROTENIX_MSA_DICT_ALLOWED_KWARGS: frozenset[str] = frozenset(
    {
        "input_feature_dict",
        "z",
        "s_inputs",
        "pair_mask",
        "use_memory_efficient_kernel",
        "use_deepspeed_evo_attention",
        "use_lma",
        "inplace_safe",
        "chunk_size",
        "triangle_multiplicative",
        "triangle_attention",
        "use_cuequivariance_multiplicative_update",
        "use_cuequivariance_attention",
        "use_triton",
        "use_trifast",
        "use_kernels",
    }
)

_PX_NOOP_PARAMS: dict[str, Any] = {
    "use_memory_efficient_kernel": one_of(False, True, None),
    "inplace_safe": one_of(False, True, None),
    "chunk_size": any_value,
    "triangle_multiplicative": one_of("torch", "cuequivariance", None),
    "triangle_attention": one_of("torch", "cuequivariance", "triattention", None),
    "use_cuequivariance_multiplicative_update": one_of(False, True, None),
    "use_cuequivariance_attention": one_of(False, True, None),
    "use_triton": one_of(False, True, None),
    "use_trifast": one_of(False, True, None),
    "use_kernels": one_of(False, True, None),
}
_PX_DEFAULT_ONLY_PARAMS: dict[str, Any] = {
    "use_deepspeed_evo_attention": one_of(False, None),
    "use_lma": one_of(False, None),
}

_PX_PAIRFORMER_CONTRACT = CallContract(
    name="protenix.PairformerStack.forward",
    accepted_params={
        "s": ("s",),
        "z": ("z",),
        "pair_mask": ("pair_mask",),
        "seq_mask": ("seq_mask",),
    },
    noop_params=_PX_NOOP_PARAMS,
    default_only_params=_PX_DEFAULT_ONLY_PARAMS,
    max_positional=4,
)

_PX_PAIRFORMER_NOSEQ_CONTRACT = CallContract(
    name="protenix.PairformerNoSeq.forward",
    accepted_params={
        "s": ("s",),
        "z": ("z",),
        "pair_mask": ("pair_mask",),
        "seq_mask": ("seq_mask",),
    },
    noop_params=_PX_NOOP_PARAMS,
    default_only_params=_PX_DEFAULT_ONLY_PARAMS,
    max_positional=3,
)

_PX_MSA_DICT_CONTRACT = CallContract(
    name="protenix.MSAModule.forward[dict]",
    accepted_params={
        "input_feature_dict": ("input_feature_dict", "feats"),
        "z": ("z",),
        "s_inputs": ("s_inputs", "emb"),
        "pair_mask": ("pair_mask",),
    },
    noop_params=_PX_NOOP_PARAMS,
    default_only_params=_PX_DEFAULT_ONLY_PARAMS,
    max_positional=4,
)

_PX_MSA_DIRECT_CONTRACT = CallContract(
    name="protenix.MSAModule.forward[direct]",
    accepted_params={
        "m": ("m", "input_feature_dict"),
        "z": ("z",),
        "msa_mask": ("msa_mask", "s_inputs"),
        "pair_mask": ("pair_mask",),
    },
    noop_params=_PX_NOOP_PARAMS,
    default_only_params=_PX_DEFAULT_ONLY_PARAMS,
    max_positional=4,
)

_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_MODULE_CACHES: weakref.WeakKeyDictionary[Any, list[Any]] = weakref.WeakKeyDictionary()
_KABSCH_ALIAS_MODULES: tuple[str, ...] = ("protenix.model.loss",)
_KABSCH_WRAPPED_PAIRS: list[tuple[Any, Any]] = []
_STATE_LOCK = threading.RLock()


def _record_module_cache(mod: Any, cache_obj: Any) -> None:
    if cache_obj is None:
        return
    with _STATE_LOCK:
        caches = _MODULE_CACHES.get(mod)
        if caches is None:
            _MODULE_CACHES[mod] = [cache_obj]
        elif all(existing is not cache_obj for existing in caches):
            caches.append(cache_obj)


def _evict_module_from_cache(cache_obj: Any, mod: Any) -> None:
    if cache_obj is None:
        return
    evict_fn = getattr(cache_obj, "evict_module", None)
    if callable(evict_fn):
        evict_fn(mod, remove_hook=True)
        return
    inv_fn = getattr(cache_obj, "invalidate", None)
    if callable(inv_fn):
        inv_fn(mod)


def _evict_module_caches(mod: Any, extra_caches: list[Any] | None = None) -> None:
    seen: set[int] = set()
    candidates: list[Any] = list(extra_caches) if extra_caches else []
    try:
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

        candidates.append(GLOBAL_TORCH_SLAB_CACHE)
    except ImportError:
        pass
    for cache_obj in candidates:
        cid = id(cache_obj)
        if cid in seen:
            continue
        seen.add(cid)
        _evict_module_from_cache(cache_obj, mod)
    b2 = sys.modules.get("ariax_formers.plugins.boltz2")
    if b2 is not None:
        try:
            proj_lock = getattr(b2, "_DIFF_PROJ_SLAB_LOCK", None)
            proj_cache = getattr(b2, "_DIFF_PROJ_SLAB_CACHE", None)
            if proj_cache is not None:
                if proj_lock is not None:
                    with proj_lock:
                        proj_cache.pop(mod, None)
                else:
                    proj_cache.pop(mod, None)
            hcache = getattr(b2, "_GLOBAL_PAIR_BIAS_CACHE", None)
            fb_cls = getattr(b2, "_FallbackPairBiasHoistCache", None)
            if hcache is not None and (fb_cls is None or not isinstance(hcache, fb_cls)):
                hcache.reset(mod)
            reset_runner = getattr(b2, "_reset_diff_graph_runner", None)
            if callable(reset_runner):
                reset_runner(mod)
        except Exception:
            pass


@dataclass(frozen=True)
class ProtenixModuleSpec:
    """Detected structural spec for a Protenix v1 or v2 module."""

    kind: str  # "pairformer" | "msa"
    variant: str  # "v1" | "v2"
    model_kind: int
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


def detect_protenix_module(mod: Any) -> ProtenixModuleSpec | None:
    """Detect Protenix v1 (``C_z=128, H=4, D=32``) or v2 (``C_z=256, H=8, D=32``)."""
    from ariax_formers.torch.ops import ModelKind, OpFlag

    layers = _get_layers(mod)
    if layers is None:
        return None
    blk = layers[0]
    tm_out = _get_blk_sub(blk, _TM_OUT_ATTRS)
    tm_in = _get_blk_sub(blk, _TM_IN_ATTRS)
    ta_start = _get_blk_sub(blk, _TA_START_ATTRS)
    ta_end = _get_blk_sub(blk, _TA_END_ATTRS)
    tz = _get_blk_sub(blk, _TZ_ATTRS)
    if not (tm_out and tm_in and ta_start and ta_end and tz and _is_swiglu_transition(tz)):
        return None

    o_lin = _get_linear(tm_out, ("proj_out", "linear_z", "o"))
    ta_b = _get_linear(ta_start, ("linear_b", "proj_z", "b", "linear", "linear_z"))
    ta_q = _get_linear_with_sub(ta_start, ("linear_q", "proj_q", "q"), ("mha",))
    if o_lin is None or ta_b is None or ta_q is None:
        return None

    c_z = int(o_lin.out_features)
    c_z_mid = int(o_lin.in_features)
    h_tri = int(ta_b.out_features)
    d_tri = int(ta_q.out_features) // max(1, h_tri)

    # Auto-detect Protenix v1 vs v2 strictly from weight shapes.
    # Supports Protenix v1 (c_z=128, H=4, D=32) and v2 (c_z=256 with hidden_scale_up
    # H=8, D=32 OR default hidden_scale_up=False H=4, D=32; general HD%32==0, H<=16, D<=64).
    if c_z_mid not in (64, 128, 256):
        return None
    hd_tri = h_tri * d_tri
    if hd_tri <= 0 or (hd_tri & 31) != 0 or h_tri > 16 or d_tri not in (16, 32, 64):
        return None
    if c_z == 256:
        variant = "v2"
        model_kind = int(ModelKind.PROTENIX_V2)
    elif c_z == 128 and h_tri == 4 and d_tri == 32:
        variant = "v1"
        model_kind = int(ModelKind.PROTENIX_V1)
    else:
        return None

    pt_h = _transition_hidden_dim(tz)
    pt_hidden = int(pt_h) if pt_h is not None else 0
    if pt_hidden <= 0 or int(ta_q.out_features) != h_tri * d_tri:
        return None
    tf = _infer_trans_factor(pt_hidden, c_z)
    if tf is None:
        return None
    has_off = _norm_has_offset(tm_out)
    eps = _infer_norm_eps(tm_out, 1e-5)

    opm = _get_blk_sub(blk, _OPM_ATTRS)
    pwa = _get_blk_sub(blk, _PWA_ATTRS)
    apb = _get_sub(blk, _APB_ATTRS)
    ts = _get_sub(blk, _TS_ATTRS)
    flags_ok, _ = _check_block_unsupported_flags(
        mod,
        layers,
        is_pairformer=(opm is None and pwa is None and (apb is not None or ts is not None)),
    )
    if not flags_ok:
        return None
    n_blocks = len(layers)
    # Validate pair stack uniformity across ALL blocks before accepting.
    for b_i in layers[1:]:
        b_tmo = _get_blk_sub(b_i, _TM_OUT_ATTRS)
        b_tmi = _get_blk_sub(b_i, _TM_IN_ATTRS)
        b_tas = _get_blk_sub(b_i, _TA_START_ATTRS)
        b_tae = _get_blk_sub(b_i, _TA_END_ATTRS)
        b_tz = _get_blk_sub(b_i, _TZ_ATTRS)
        if not (b_tmo and b_tmi and b_tas and b_tae and b_tz and _is_swiglu_transition(b_tz)):
            return None
        bo = _get_linear(b_tmo, ("proj_out", "linear_z", "o"))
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
        opm_a = _get_linear(opm, ("proj_a", "linear_a", "linear_1", "a"))
        opm_b = _get_linear(opm, ("proj_b", "linear_b", "linear_2", "b"))
        opm_o = _get_linear(opm, ("proj_o", "linear_o", "linear_out", "o"))
        pwa_v = _get_linear(pwa, ("proj_v", "linear_v", "linear_no_bias_mv", "v"))
        pwa_b = _get_linear(pwa, ("proj_z", "linear_b", "linear_no_bias_z", "b"))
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
            boa = _get_linear(b_opm, ("proj_a", "linear_a", "linear_1", "a"))
            bob = _get_linear(b_opm, ("proj_b", "linear_b", "linear_2", "b"))
            boo = _get_linear(b_opm, ("proj_o", "linear_o", "linear_out", "o"))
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
            bpv = _get_linear(b_pwa, ("proj_v", "linear_v", "linear_no_bias_mv", "v"))
            bpb = _get_linear(b_pwa, ("proj_z", "linear_b", "linear_no_bias_z", "b"))
            if bpv is None or bpb is None or int(bpb.out_features) != h_msa or int(bpv.out_features) != h_msa * d_msa:
                return None
            if tm is not None:
                if b_tm is None or not _is_swiglu_transition(b_tm) or _transition_hidden_dim(b_tm) != mt_hidden:
                    return None
            elif b_tm is not None:
                return None
        # Verified real Protenix OuterProductMean divides linear_out(outer) by norm -> OPM_BIAS_AFTER_MEAN=0.
        msa_flags = int(OpFlag.TRANS_SWIGLU)
        last_blk = layers[-1]
        skip_last_m = bool(
            getattr(mod, "skip_last_m_update", False)
            or getattr(last_blk, "is_last_block", False)
            or (_get_blk_sub(last_blk, _PWA_ATTRS) is None and _get_blk_sub(last_blk, _TM_ATTRS) is None)
        )
        if skip_last_m:
            msa_flags |= int(OpFlag.MSA_SKIP_LAST_M_UPDATE)
        msa_flags |= _detect_bias_flags(layers, has_tm=True, has_ta=True, has_opm=True, has_apb=False)
        return ProtenixModuleSpec(
            kind="msa",
            variant=variant,
            model_kind=int(ModelKind.MSA_PAIRFORMER),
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
            op_flags=msa_flags,
            norm_has_offset=has_off,
            eps_norm=eps,
        )

    if apb is None or ts is None:
        # Pair-only Protenix TemplateEmbedder / PairformerStack with c_s=0.
        if apb is None and ts is None:
            for b_i in layers[1:]:
                if (
                    _get_sub(b_i, _APB_ATTRS) is not None
                    or _get_sub(b_i, _TS_ATTRS) is not None
                    or _get_blk_sub(b_i, _OPM_ATTRS) is not None
                    or _get_blk_sub(b_i, _PWA_ATTRS) is not None
                ):
                    return None
            po_flags = int(OpFlag.TRANS_SWIGLU) | _detect_bias_flags(
                layers, has_tm=True, has_ta=True, has_opm=False, has_apb=False
            )
            return ProtenixModuleSpec(
                kind="pairformer_noseq",
                variant=variant,
                model_kind=model_kind,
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
                op_flags=po_flags,
                norm_has_offset=has_off,
                eps_norm=eps,
            )
        return None
    if not _is_swiglu_transition(ts):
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
        b_apb = _get_sub(b_i, _APB_ATTRS)
        b_ts = _get_sub(b_i, _TS_ATTRS)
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
    return ProtenixModuleSpec(
        kind="pairformer",
        variant=variant,
        model_kind=model_kind,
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
    )


def _extract_protenix_tensors(
    mod: nn.Module,
    spec: ProtenixModuleSpec,
    *,
    pair_only: bool = False,
) -> dict[str, torch.Tensor]:
    layers = _get_layers(mod)
    assert layers is not None
    tensors: dict[str, torch.Tensor] = {}
    for i, blk in enumerate(layers):
        p = f"b{i}"
        if spec.kind == "msa":
            opm = _get_blk_sub(blk, _OPM_ATTRS)
            if opm is not None:
                _extract_opm(tensors, f"{p}.opm", opm)
            pwa = _get_blk_sub(blk, _PWA_ATTRS)
            if pwa is not None:
                _extract_pwa(tensors, f"{p}.pwa", pwa)
            tm = _get_blk_sub(blk, _TM_ATTRS)
            if tm is not None:
                _extract_transition(tensors, f"{p}.tm", tm)
        _extract_trimul(tensors, f"{p}.tm_out", _get_blk_sub(blk, _TM_OUT_ATTRS))  # type: ignore[arg-type]
        _extract_trimul(tensors, f"{p}.tm_in", _get_blk_sub(blk, _TM_IN_ATTRS))  # type: ignore[arg-type]
        _extract_triattn(tensors, f"{p}.ta_start", _get_blk_sub(blk, _TA_START_ATTRS))  # type: ignore[arg-type]
        _extract_triattn(tensors, f"{p}.ta_end", _get_blk_sub(blk, _TA_END_ATTRS))  # type: ignore[arg-type]
        _extract_transition(tensors, f"{p}.tz", _get_blk_sub(blk, _TZ_ATTRS))  # type: ignore[arg-type]
        if spec.kind == "pairformer" and not pair_only:
            _extract_apb(tensors, f"{p}.apb", _get_blk_sub(blk, _APB_ATTRS), blk=blk)  # type: ignore[arg-type]
            _extract_transition(tensors, f"{p}.ts", _get_blk_sub(blk, _TS_ATTRS))  # type: ignore[arg-type]
    return tensors


def _bind_forward_args(sig: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | None:
    if sig is None:
        return None
    try:
        bound = sig.bind_partial(*args, **kwargs)
    except TypeError:
        return None
    return dict(bound.arguments)


def _preflight_dict_msa_for_sampling(
    mod: Any,
    feats: Mapping[str, Any],
    z_in: Any,
    emb: Any,
    raw_n_msa: int,
    *,
    msa_proj_names: tuple[str, ...],
    s_proj_names: tuple[str, ...],
    subsample_flag_attr: str,
    assume_all_valid_mask: bool,
) -> tuple[bool, str]:
    """Verify every non-RNG eligibility condition BEFORE stochastic MSA sampling."""
    import torch
    import torch.nn as nn

    from ariax_formers.plugins.boltz2 import _get_linear, _tag_all_valid_mask

    msa_proj = _get_linear(mod, msa_proj_names)
    if msa_proj is None:
        return False, "missing_msa_proj"
    s_proj = _get_linear(mod, s_proj_names) if emb is not None else None
    if emb is not None and (not isinstance(emb, torch.Tensor) or s_proj is None):
        return False, "invalid_s_inputs_or_proj"
    if bool(getattr(mod, subsample_flag_attr, False)):
        return False, "msa_subsampling_enabled"
    msa = feats.get("msa")
    if not isinstance(msa, torch.Tensor) or msa.ndim not in (2, 3, 4):
        return False, "missing_or_invalid_msa"
    grad_on = _autograd_active(torch)
    if grad_on:
        for req_k in (
            "msa",
            "has_deletion",
            "deletion_value",
            "deletion_mean",
            "profile",
            "msa_mask",
            "msa_paired",
        ):
            req_t = feats.get(req_k)
            if isinstance(req_t, torch.Tensor) and req_t.requires_grad:
                return False, f"msa_feature_requires_grad:{req_k}"

    in_dim = int(msa_proj.in_features)
    has_del = feats.get("has_deletion")
    del_val = feats.get("deletion_value")
    msa_paired = feats.get("msa_paired")
    extra_dim = 0
    expected_lead = (*z_in.shape[:-3], raw_n_msa, int(z_in.shape[-2]))
    for ext_t in (has_del, del_val):
        if isinstance(ext_t, torch.Tensor):
            ext_nd = ext_t.unsqueeze(-1) if ext_t.ndim == z_in.ndim - 1 else ext_t
            if tuple(ext_nd.shape[:-1]) != expected_lead:
                return False, "msa_extra_shape_mismatch"
            extra_dim += int(ext_nd.shape[-1])
    use_paired = bool(getattr(mod, "use_paired_feature", False))
    if isinstance(msa_paired, torch.Tensor):
        cand_paired = msa_paired.unsqueeze(-1) if msa_paired.ndim == z_in.ndim - 1 else msa_paired
        if use_paired:
            if tuple(cand_paired.shape[:-1]) != expected_lead:
                return False, "msa_paired_shape_mismatch"
            extra_dim += int(cand_paired.shape[-1])

    is_int_msa = not msa.is_floating_point() and msa.dtype != torch.bool
    if is_int_msa:
        if msa.ndim != z_in.ndim - 1:
            return False, "msa_ndim_mismatch"
        num_tokens = in_dim - extra_dim
        if num_tokens <= 0:
            return False, "msa_num_tokens_invalid"
        if raw_n_msa > 4096 or (raw_n_msa * int(z_in.shape[-2]) * num_tokens) > (1 << 25):
            return False, "msa_expanded_too_large"
        if tuple(msa.shape) != expected_lead:
            return False, "msa_shape_mismatch"
    else:
        if msa.ndim != z_in.ndim:
            return False, "msa_ndim_mismatch"
        cur_dim = int(msa.shape[-1]) + extra_dim
        if cur_dim != in_dim and not use_paired and isinstance(msa_paired, torch.Tensor):
            cand_paired = msa_paired.unsqueeze(-1) if msa_paired.ndim == z_in.ndim - 1 else msa_paired
            if cur_dim + int(cand_paired.shape[-1]) == in_dim:
                if tuple(cand_paired.shape[:-1]) != expected_lead:
                    return False, "msa_paired_shape_mismatch"
                cur_dim += int(cand_paired.shape[-1])
        if cur_dim != in_dim:
            return False, "msa_feature_dim_mismatch"
        if tuple(msa.shape[:-1]) != expected_lead:
            return False, "msa_shape_mismatch"

    if emb is not None and isinstance(s_proj, nn.Linear):
        if int(emb.shape[-1]) != int(s_proj.in_features):
            return False, "s_inputs_dim_mismatch"
        if tuple(emb.shape[:-1]) != tuple((*z_in.shape[:-3], int(z_in.shape[-2]))):
            return False, "s_inputs_shape_mismatch"

    raw_mm = feats.get("msa_mask")
    mm_was_none = raw_mm is None
    if raw_mm is None:
        msa_mask = _tag_all_valid_mask(torch.ones(expected_lead, dtype=z_in.dtype, device=z_in.device))
    elif isinstance(raw_mm, torch.Tensor):
        msa_mask = raw_mm.to(dtype=z_in.dtype) if raw_mm.dtype == torch.bool else raw_mm
    else:
        return False, "invalid_msa_mask"

    raw_pm = feats.get("pair_mask")
    pm_was_none = False
    if isinstance(raw_pm, torch.Tensor):
        pair_mask = raw_pm.to(dtype=z_in.dtype) if raw_pm.dtype == torch.bool else raw_pm
    elif isinstance(feats.get("token_pad_mask"), torch.Tensor):
        tp = feats["token_pad_mask"]
        tp_f = tp.to(dtype=z_in.dtype) if tp.dtype == torch.bool else tp
        pair_mask = tp_f.unsqueeze(-1) * tp_f.unsqueeze(-2)
    elif raw_pm is None:
        pm_was_none = True
        pair_mask = _tag_all_valid_mask(torch.ones(z_in.shape[:-1], dtype=z_in.dtype, device=z_in.device))
    else:
        return False, "invalid_pair_mask"

    if grad_on and (msa_mask.requires_grad or pair_mask.requires_grad):
        return False, "mask_requires_grad"
    if msa_mask.ndim < 2 or not _supported_batch_and_masks(z_in, msa_mask=msa_mask, pair_mask=pair_mask):
        return False, "unsupported_batch_or_mask_shape"
    ok, acc_reason = _can_accelerate_module(mod, z_in, msa_mask, pair_mask)
    if not ok:
        return False, acc_reason
    _, mask_class = _resolve_op_mask_flags_and_class(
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
        return False, f"mask:{mask_class}"
    return True, "ok"


def _apply_or_decline_protenix_msa_configs(
    mod: Any,
    feats_eff: dict[str, Any],
    raw_n_msa: int,
    *,
    decline_nontrivial: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Honor real Protenix ``msa_configs`` sampling without corrupting rows or RNG.

    Returns ``(effective_feats, reason)``; ``effective_feats is None`` signals a
    clean fail-open BEFORE consuming RNG. When *decline_nontrivial* is True,
    any non-identity sampling configuration declines without invoking the sampler
    or consuming RNG.
    """
    import torch

    cfg = getattr(mod, "msa_configs", None)
    if not isinstance(cfg, Mapping):
        for flag_attr in ("msa_sampling", "use_msa_sampling", "subsample_msa", "enable_msa_subsampling"):
            if bool(getattr(mod, flag_attr, False)):
                limit: int | None = None
                for sz_attr in ("n_msa", "num_subsampled_msa", "msa_sample_size"):
                    cand = getattr(mod, sz_attr, None)
                    if isinstance(cand, int) and not isinstance(cand, bool):
                        limit = cand
                        break
                if limit is None or limit <= 0 or raw_n_msa > limit:
                    return None, "msa_subsampling_enabled"
        return feats_eff, "ok"

    strategy = cfg.get("strategy", "random")
    if strategy not in ("random", "topk"):
        return None, "unsupported_msa_strategy"
    cutoff = cfg.get("train_cutoff" if mod.training else "test_cutoff")
    lowerb = cfg.get("train_lowerb" if mod.training else "test_lowerb")
    if (
        not isinstance(cutoff, int)
        or isinstance(cutoff, bool)
        or not isinstance(lowerb, int)
        or isinstance(lowerb, bool)
    ):
        return None, "incomplete_msa_configs"
    if strategy == "topk" and cutoff >= raw_n_msa and lowerb >= raw_n_msa:
        return feats_eff, "ok"
    if cutoff <= 0 or lowerb <= 0:
        return None, "invalid_msa_configs"
    if raw_n_msa > 4096:
        return None, "msa_too_large"
    if decline_nontrivial:
        return None, "mps_msa_sampling_unsupported"
    utils_mod = sys.modules.get("protenix.model.utils")
    sampler = getattr(utils_mod, "sample_msa_feature_dict_random_without_replacement", None)
    if not callable(sampler):
        return None, "msa_sampler_unavailable"
    req_keys = ("msa", "has_deletion", "deletion_value")
    if not all(isinstance(feats_eff.get(k), torch.Tensor) for k in req_keys):
        return None, "msa_sampler_missing_keys"
    dim_dict: dict[str, int] = {k: -2 for k in req_keys}
    for opt_k in ("msa_mask", "msa_paired"):
        opt_t = feats_eff.get(opt_k)
        if isinstance(opt_t, torch.Tensor) and opt_t.ndim >= 2 and int(opt_t.shape[-2]) == raw_n_msa:
            dim_dict[opt_k] = -2
    try:
        sampled = sampler(
            feat_dict=feats_eff,
            dim_dict=dim_dict,
            cutoff=cutoff,
            lower_bound=lowerb,
            strategy=strategy,
        )
    except Exception:
        return None, "msa_sampler_failed"
    merged = dict(feats_eff)
    merged.update(sampled)
    return merged, "ok"


def _snapshot_rng_state(device: Any) -> dict[str, Any]:
    """Capture CPU, optional CUDA, Python, and loaded NumPy RNG states."""
    import torch

    snap: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state(),
        "py": random.getstate(),
        "cuda": None,
        "np": None,
    }
    if getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        try:
            snap["cuda"] = (device, torch.cuda.get_rng_state(device))
        except Exception:
            snap["cuda"] = None
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and hasattr(np_mod, "random"):
        try:
            snap["np"] = np_mod.random.get_state()
        except Exception:
            snap["np"] = None
    return snap


def _restore_rng_state(snap: Mapping[str, Any]) -> None:
    """Restore RNG state captured by :func:`_snapshot_rng_state`."""
    import torch

    try:
        torch.set_rng_state(snap["torch_cpu"])
    except Exception:
        pass
    cuda_info = snap.get("cuda")
    if cuda_info is not None and torch.cuda.is_available():
        try:
            dev, cuda_state = cuda_info
            torch.cuda.set_rng_state(cuda_state, dev)
        except Exception:
            pass
    try:
        random.setstate(snap["py"])
    except Exception:
        pass
    np_state = snap.get("np")
    np_mod = sys.modules.get("numpy")
    if np_state is not None and np_mod is not None and hasattr(np_mod, "random"):
        try:
            np_mod.random.set_state(np_state)
        except Exception:
            pass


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
    """Attach a deepcopy-safe, reversible zero-patch wrapper onto a Protenix v1/v2 module."""
    import torch
    from ariax_formers.torch.ops import (
        OpFlag,
        _is_native_pf_bwd_supported,
        pack_pairformer_slab,
        resolve_pf_vram_budget_bytes,
    )
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    prec_flags = _resolve_precision_mode_flags(precision_mode, strict=True)
    eff_enable_frozen_bwd = bool(enable_frozen_bwd) and not _prec_forbids_frozen_bwd(prec_flags)
    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    if is_instance_method_patched(mod, "forward", owner_plugin="protenix") and not promote_autopth_instance(
        mod, "protenix", auto_instances=_AUTO_PATCHED_INSTANCES, lock=_STATE_LOCK, unpatch_fn=unpatch_module
    ):
        return PatchResult("protenix", active=True, reason="already_patched", patched_symbols=(f"{type(mod).__name__}.forward",))
    spec = detect_protenix_module(mod)
    if spec is None:
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match Protenix v1/v2 signature")
        return PatchResult("protenix", active=False, reason="structural_signature_mismatch")
    slab_op_flags = spec.op_flags | prec_flags

    orig_kind = _capture_orig_kind(mod, "forward")
    orig_token = _capture_orig_forward(mod)
    captured_orig: list[Any] = []

    def _wrapper_factory(orig_attr: Any) -> Any:
        captured_orig.append(orig_attr)
        target_for_meta = orig_attr.__func__ if isinstance(orig_attr, types.MethodType) else orig_attr
        try:
            import inspect as _inspect

            orig_sig_params = list(_inspect.signature(target_for_meta).parameters.keys())
        except (TypeError, ValueError):
            orig_sig_params = []
        has_s_param = "s" in orig_sig_params

        def _wrapped(self_mod: Any, *args: Any, **kwargs: Any) -> Any:
            bind_fn, bind_inst = _get_orig_sig_target(orig_attr, orig_kind, self_mod)
            rng_snap_box: list[dict[str, Any] | None] = [None]

            def _restore_pending_rng() -> None:
                snap = rng_snap_box[0]
                if snap is not None:
                    _restore_rng_state(snap)

            def _orig_call() -> Any:
                _restore_pending_rng()
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            def _orig_call_verify() -> Any:
                _restore_pending_rng()
                return _invoke_orig_attr(
                    orig_attr, orig_kind, self_mod, args, sanitize_verify_kwargs(kwargs)
                )

            def _decline(op_name: str, reason: str) -> Any:
                _restore_pending_rng()
                record_decline("protenix", op_name, reason)
                return _invoke_orig_attr(orig_attr, orig_kind, self_mod, args, kwargs)

            if spec.kind in ("pairformer", "pairformer_noseq"):
                contract = (
                    _PX_PAIRFORMER_NOSEQ_CONTRACT
                    if (spec.kind == "pairformer_noseq" and not has_s_param)
                    else _PX_PAIRFORMER_CONTRACT
                )
                bound_vals, bind_reason = _bind_contract_or_varargs(bind_fn, bind_inst, args, kwargs, contract=contract)
                if bound_vals is None:
                    op_lbl = "pair_only_fwd" if spec.kind == "pairformer_noseq" else "pairformer_fwd"
                    return _decline(op_lbl, f"contract:{bind_reason}")
                s = bound_vals.get("s")
                z = bound_vals.get("z")
                pair_mask = bound_vals.get("pair_mask")
                seq_mask = bound_vals.get("seq_mask")
                # Pair-only TemplateEmbedder path: s=None or PairformerNoSeq (c_s=0) -> pair_only_fwd.
                if s is None and isinstance(z, torch.Tensor):
                    op_name = "pair_only_fwd"
                    if is_verify_declined("protenix", op_name, self_mod):
                        return _decline(op_name, "verify_mismatch_cached")
                    if pair_mask is not None and not isinstance(pair_mask, torch.Tensor):
                        return _decline(op_name, "non_tensor_pair_mask")
                    pm_was_none = pair_mask is None
                    if pair_mask is None:
                        pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
                    elif pair_mask.dtype == torch.bool:
                        pair_mask = pair_mask.to(dtype=z.dtype)
                    if not _supported_batch_and_masks(z, pair_mask=pair_mask):
                        return _decline(op_name, "unsupported_batch_or_mask_shape")
                    if _autograd_active(torch) and pair_mask.requires_grad:
                        return _decline(op_name, "mask_requires_grad")
                    ok, acc_reason = _can_accelerate_module(self_mod, z, allow_frozen_input_grad=False)
                    if not ok:
                        return _decline(op_name, acc_reason)
                    dtype_ok, (z_in,), (orig_z_dt,), dt_reason = _prepare_cuda_bf16_inputs(
                        (z,), allow_cast_fp32=False
                    )
                    if not dtype_ok:
                        return _decline(op_name, dt_reason)
                    if z_in.device.type == "mps":
                        if self_mod.training or _autograd_active(torch):
                            return _decline(op_name, "mps_training_or_grad_disabled")
                        _mps_mask_flags, mps_mask_class = _resolve_op_mask_flags_and_class(
                            pair_mask=pair_mask,
                            pair_mask_was_none=pm_was_none,
                            assume_all_valid_mask=assume_all_valid_mask,
                            has_seq_mask=False,
                            allow_separable_padded=False,
                            allow_uncached_inference_scan=True,
                        )
                        if not _is_pair_mask_supported_for_native(mps_mask_class):
                            return _decline(op_name, f"mask:{mps_mask_class}")
                        try:
                            from ariax_formers.metal import _mps_dispatch

                            po_flags_m = slab_op_flags & ~int(
                                OpFlag.SINGLE_APB | OpFlag.SINGLE_Q_BIAS | OpFlag.SINGLE_GO_BIAS
                            )
                            mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                                "pair_only",
                                self_mod,
                                {
                                    "z": z_in,
                                    "pair_mask": pair_mask,
                                    "return_none_s_tuple": bool(has_s_param),
                                },
                                weights=_extract_protenix_tensors(self_mod, spec, pair_only=True),
                                n_blocks=spec.n_blocks,
                                op_flags=po_flags_m,
                                h_tri=spec.h_tri,
                                d_tri=spec.d_tri,
                                eps=spec.eps_norm,
                                norm_has_offset=spec.norm_has_offset,
                                attn_mask_bias=-1e9,
                            )
                        except Exception:
                            mps_res = None
                        if mps_res is None:
                            return _decline(op_name, "mps_unsupported")
                        if has_s_param and isinstance(mps_res, tuple) and len(mps_res) == 2:
                            cand_m: Any = (None, _restore_tensor_dtype(mps_res[1], orig_z_dt))
                        else:
                            cand_m = _restore_tensor_dtype(mps_res, orig_z_dt)
                        out_m = maybe_verify_output("protenix", op_name, self_mod, _orig_call_verify, cand_m)
                        if not is_verify_declined("protenix", op_name, self_mod):
                            record_dispatch("protenix", op_name, "mps")
                        return out_m
                    eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                    if eff_arch is None:
                        return _decline(op_name, "unsupported_cuda_arch")
                    mask_flags, mask_class = _resolve_op_mask_flags_and_class(
                        pair_mask=pair_mask,
                        pair_mask_was_none=pm_was_none,
                        assume_all_valid_mask=assume_all_valid_mask,
                        has_seq_mask=False,
                        allow_separable_padded=False,
                        allow_uncached_inference_scan=True,
                    )
                    if not _is_pair_mask_supported_for_native(mask_class):
                        return _decline(op_name, f"mask:{mask_class}")
                    po_slab_flags = slab_op_flags & ~int(
                        OpFlag.SINGLE_APB | OpFlag.SINGLE_Q_BIAS | OpFlag.SINGLE_GO_BIAS
                    )
                    call_flags = po_slab_flags | mask_flags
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
                        model_kind=spec.model_kind,
                        op_flags=po_slab_flags,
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
                            model_kind=spec.model_kind,
                            op_flags=po_slab_flags,
                            allow_inference_cache=bool(allow_inference_cache),
                            builder=lambda: pack_pairformer_slab(
                                _extract_protenix_tensors(self_mod, spec, pair_only=True),
                                device=z_in.device,
                                model_kind=spec.model_kind,
                                op_flags=po_slab_flags,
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
                                attn_mask_bias=-1e9,
                            ),
                        )
                        ws = _get_workspace(z_in.device)
                        z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
                            z_in, pair_mask, entry.slab, ws,
                            spec.model_kind, call_flags, spec.n_blocks, spec.c_z_mid,
                            spec.h_tri, spec.d_tri, spec.pair_trans_hidden,
                            spec.eps_norm, spec.norm_has_offset, False,
                        )
                        z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                    except Exception as exc:
                        logger.debug("protenix %s native dispatch failed, falling back: %s", op_name, exc)
                        return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
                    cand_out = (None, z_out) if has_s_param else z_out
                    out = maybe_verify_output("protenix", op_name, self_mod, _orig_call_verify, cand_out)
                    if not is_verify_declined("protenix", op_name, self_mod):
                        record_dispatch("protenix", op_name, "cuda" if z_in.is_cuda else "cpu")
                    return out

                op_name = "pairformer_fwd"
                if is_verify_declined("protenix", op_name, self_mod):
                    return _decline(op_name, "verify_mismatch_cached")
                if not (isinstance(s, torch.Tensor) and isinstance(z, torch.Tensor)):
                    return _decline(op_name, "non_tensor_inputs")
                if (pair_mask is not None and not isinstance(pair_mask, torch.Tensor)) or (
                    seq_mask is not None and not isinstance(seq_mask, torch.Tensor)
                ):
                    return _decline(op_name, "non_tensor_masks")
                pm_was_none = pair_mask is None
                sm_was_none = seq_mask is None
                if pair_mask is None:
                    pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
                if seq_mask is None:
                    seq_mask = _tag_all_valid_mask(torch.ones(s.shape[:-1], dtype=s.dtype, device=s.device))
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
                    if self_mod.training or _autograd_active(torch):
                        return _decline(op_name, "mps_training_or_grad_disabled")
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
                    try:
                        from ariax_formers.metal import _mps_dispatch

                        mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
                            "pairformer",
                            self_mod,
                            {"s": s_in, "z": z_in, "pair_mask": pair_mask, "seq_mask": seq_mask},
                            weights=_extract_protenix_tensors(self_mod, spec),
                            n_blocks=spec.n_blocks,
                            op_flags=slab_op_flags,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            h_s=spec.h_s,
                            d_s=spec.d_s,
                            eps=spec.eps_norm,
                            norm_has_offset=spec.norm_has_offset,
                            attn_mask_bias=-1e9,
                        )
                    except Exception:
                        mps_res = None
                    if mps_res is None:
                        return _decline(op_name, "mps_unsupported")
                    s_out_m = _restore_tensor_dtype(mps_res[0], orig_s_dt)
                    z_out_m = _restore_tensor_dtype(mps_res[1], orig_z_dt)
                    out_m = maybe_verify_output("protenix", op_name, self_mod, _orig_call_verify, (s_out_m, z_out_m))
                    if not is_verify_declined("protenix", op_name, self_mod):
                        record_dispatch("protenix", op_name, "mps")
                    return out_m
                eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                if eff_arch is None:
                    return _decline(op_name, "unsupported_cuda_arch")
                want_bwd = bool(
                    torch.is_grad_enabled()
                    and not torch.is_inference_mode_enabled()
                    and (z_in.requires_grad or s_in.requires_grad)
                )
                if want_bwd and not _is_native_pf_bwd_supported(
                    model_kind=spec.model_kind,
                    op_flags=slab_op_flags,
                    c_z=spec.c_z,
                    h_tri=spec.h_tri,
                    d_tri=spec.d_tri,
                ):
                    return _decline(op_name, "native_bwd_unsupported")
                save_for_bwd = bool(eff_enable_frozen_bwd and want_bwd)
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
                prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
                params = list(self_mod.parameters())
                blocked, cap_reason = _is_capturing_uncached(
                    self_mod,
                    params,
                    device=z_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=spec.model_kind,
                    op_flags=slab_op_flags,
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
                        model_kind=spec.model_kind,
                        op_flags=slab_op_flags,
                        allow_inference_cache=bool(allow_inference_cache),
                        builder=lambda: pack_pairformer_slab(
                            _extract_protenix_tensors(self_mod, spec),
                            device=z_in.device,
                            model_kind=spec.model_kind,
                            op_flags=slab_op_flags,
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
                            attn_mask_bias=-1e9,
                        ),
                    )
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
                        s_in, z_in, seq_mask, pair_mask, entry.slab, ws,
                        spec.model_kind, call_flags, spec.n_blocks, spec.c_z_mid,
                        spec.h_tri, spec.d_tri, spec.h_s, spec.d_s,
                        spec.pair_trans_hidden, spec.single_trans_hidden,
                        spec.eps_norm, -1e9, spec.norm_has_offset, save_for_bwd, budget_b,
                    )
                    s_out = _restore_tensor_dtype(s_out, orig_s_dt)
                    z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                except Exception as exc:
                    logger.debug("protenix %s native dispatch failed, falling back: %s", op_name, exc)
                    return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
                out = maybe_verify_output("protenix", op_name, self_mod, _orig_call_verify, (s_out, z_out))
                if not is_verify_declined("protenix", op_name, self_mod):
                    record_dispatch("protenix", op_name, "cuda" if z_in.is_cuda else "cpu")
                return out

            # MSAModule: direct tensor signature (m, z, msa_mask, pair_mask) -> (m_out, z_out)
            # OR real upstream Protenix dict-input signature (input_feature_dict, z, s_inputs, pair_mask) -> z_out.
            op_name = "msa_module_fwd"
            if is_verify_declined("protenix", op_name, self_mod):
                return _decline(op_name, "verify_mismatch_cached")
            first_probe = args[0] if len(args) > 0 else kwargs.get("input_feature_dict", kwargs.get("feats"))
            dict_call = isinstance(first_probe, Mapping)
            if dict_call:
                bound_vals, bind_reason = _bind_contract_or_varargs(
                    bind_fn, bind_inst, args, kwargs, contract=_PX_MSA_DICT_CONTRACT
                )
                if bound_vals is None:
                    return _decline(op_name, f"contract:{bind_reason}")
                first_arg = bound_vals.get("input_feature_dict")
                z = bound_vals.get("z")
                s_inputs = bound_vals.get("s_inputs")
                raw_pm = bound_vals.get("pair_mask")
                if not isinstance(first_arg, Mapping) or not isinstance(z, torch.Tensor):
                    return _decline(op_name, "non_tensor_inputs")
                if self_mod.training:
                    return _decline(op_name, "training_or_trainable")
                if _autograd_active(torch):
                    if any(p.requires_grad for p in self_mod.parameters()):
                        return _decline(op_name, "param_requires_grad")
                    if z.requires_grad or (isinstance(s_inputs, torch.Tensor) and s_inputs.requires_grad):
                        return _decline(op_name, "input_requires_grad")
                if z.is_cuda and spec.c_opm != 32:
                    return _decline(op_name, "cuda_opm_dim_unsupported")
                dtype_ok, (z_in,), (orig_z_dt,), dt_reason = _prepare_cuda_bf16_inputs(
                    (z,), allow_cast_fp32=False
                )
                if not dtype_ok:
                    return _decline(op_name, dt_reason)
                feats_eff = dict(first_arg)
                if raw_pm is not None and feats_eff.get("pair_mask") is None:
                    feats_eff["pair_mask"] = raw_pm
                raw_msa = feats_eff.get("msa")
                if not isinstance(raw_msa, torch.Tensor) or raw_msa.ndim not in (2, 3, 4):
                    return _decline(op_name, "missing_or_invalid_msa")
                is_int_msa = not raw_msa.is_floating_point() and raw_msa.dtype != torch.bool
                if not is_int_msa and raw_msa.ndim < 3:
                    return _decline(op_name, "missing_or_invalid_msa")
                raw_n_msa = int(raw_msa.shape[-2]) if is_int_msa else int(raw_msa.shape[-3])
                if raw_n_msa <= 0 or raw_n_msa > 4096 or (raw_n_msa * int(z_in.shape[-2])) > 2_097_152:
                    return _decline(op_name, "msa_too_large_or_empty")
                if z_in.device.type == "mps":
                    if (
                        self_mod.training
                        or _autograd_active(torch)
                        or (
                            bool(torch.is_grad_enabled())
                            and (z_in.requires_grad or (isinstance(s_inputs, torch.Tensor) and s_inputs.requires_grad))
                        )
                    ):
                        return _decline(op_name, "mps_training_or_grad_disabled")
                    if bool(getattr(self_mod, "enable_msa_subsampling", False)):
                        return _decline(op_name, "msa_subsampling_enabled")
                    feats_sampled_m, samp_reason_m = _apply_or_decline_protenix_msa_configs(
                        self_mod, feats_eff, raw_n_msa, decline_nontrivial=True
                    )
                    if feats_sampled_m is None:
                        return _decline(op_name, samp_reason_m)
                    pre_ok_m, pre_reason_m = _preflight_dict_msa_for_sampling(
                        self_mod,
                        feats_sampled_m,
                        z_in,
                        s_inputs,
                        raw_n_msa,
                        msa_proj_names=("linear_no_bias_m", "msa_proj"),
                        s_proj_names=("linear_no_bias_s", "s_proj"),
                        subsample_flag_attr="enable_msa_subsampling",
                        assume_all_valid_mask=assume_all_valid_mask,
                    )
                    if not pre_ok_m:
                        return _decline(op_name, pre_reason_m)
                    prep_m = _prepare_dict_msa_inputs(
                        self_mod,
                        feats_sampled_m,
                        z_in,
                        s_inputs,
                        msa_proj_names=("linear_no_bias_m", "msa_proj"),
                        s_proj_names=("linear_no_bias_s", "s_proj"),
                        subsample_flag_attr="enable_msa_subsampling",
                        subsample_size_attr="msa_sample_size",
                    )
                    if prep_m is None:
                        return _decline(op_name, "msa_dict_prep_declined")
                    m_m, mm_m, pm_m, mm_none_m, pm_none_m = prep_m
                    if m_m.dtype != z_in.dtype or z_in.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                        return _decline(op_name, "mps_dtype_mismatch")
                    if not _supported_batch_and_masks(z_in, m=m_m, msa_mask=mm_m, pair_mask=pm_m):
                        return _decline(op_name, "unsupported_batch_or_mask_shape")
                    ok_m, acc_m = _can_accelerate_module(self_mod, m_m, z_in, mm_m, pm_m)
                    if not ok_m:
                        return _decline(op_name, acc_m)
                    _mps_mask_flags, mps_mask_class = _resolve_op_mask_flags_and_class(
                        pair_mask=pm_m,
                        msa_mask=mm_m,
                        pair_mask_was_none=pm_none_m,
                        msa_mask_was_none=mm_none_m,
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
                            m_m,
                            z_in,
                            weights=_extract_protenix_tensors(self_mod, spec),
                            n_blocks=spec.n_blocks,
                            h_pwa=spec.h_msa,
                            d_pwa=spec.d_msa,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            msa_mask=None if mm_none_m else mm_m,
                            pair_mask=None if pm_none_m else pm_m,
                            opm_after_pwa=bool(slab_op_flags & int(getattr(OpFlag, "MSA_OPM_AFTER_PWA", 0))),
                            skip_last_msa=bool(slab_op_flags & int(getattr(OpFlag, "MSA_SKIP_LAST_M_UPDATE", 0))),
                            opm_bias_after_mean=False,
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
                    _m_out_m, z_out_m = mps_res
                    z_out_m = _restore_tensor_dtype(z_out_m, orig_z_dt)
                    out_m = maybe_verify_output("protenix", op_name, self_mod, _orig_call_verify, z_out_m)
                    if not is_verify_declined("protenix", op_name, self_mod):
                        record_dispatch("protenix", op_name, "mps")
                    return out_m
                eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                if eff_arch is None:
                    return _decline(op_name, "unsupported_cuda_arch")
                # Perform ALL non-RNG eligibility checks (including boltz2's exact expanded
                # N_msa * L * num_tokens limit, mask validity, _can_accelerate_module, and
                # slab availability/capture) BEFORE any RNG-consuming msa_configs sampling.
                pre_ok, pre_reason = _preflight_dict_msa_for_sampling(
                    self_mod,
                    feats_eff,
                    z_in,
                    s_inputs,
                    raw_n_msa,
                    msa_proj_names=("linear_no_bias_m", "msa_proj"),
                    s_proj_names=("linear_no_bias_s", "s_proj"),
                    subsample_flag_attr="enable_msa_subsampling",
                    assume_all_valid_mask=assume_all_valid_mask,
                )
                if not pre_ok:
                    return _decline(op_name, pre_reason)
                prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
                params = list(self_mod.parameters())
                blocked, cap_reason = _is_capturing_uncached(
                    self_mod,
                    params,
                    device=z_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=spec.model_kind,
                    op_flags=slab_op_flags,
                    cache=active_cache,
                )
                if blocked:
                    return _decline(op_name, cap_reason)
                pre_entry = None
                try:
                    pre_entry = active_cache.get_or_build(
                        self_mod,
                        params,
                        device=z_in.device,
                        arch_id=eff_arch,
                        precision_policy=prec_pol,
                        model_kind=spec.model_kind,
                        op_flags=slab_op_flags,
                        allow_inference_cache=bool(allow_inference_cache),
                        builder=lambda: pack_pairformer_slab(
                            _extract_protenix_tensors(self_mod, spec),
                            device=z_in.device,
                            model_kind=spec.model_kind,
                            op_flags=slab_op_flags,
                            n_blocks=spec.n_blocks,
                            c_z=spec.c_z,
                            c_z_mid=spec.c_z_mid,
                            c_s=0,
                            c_m=spec.c_m,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            h_s=0,
                            d_s=0,
                            h_m=spec.h_msa,
                            d_m=spec.d_msa,
                            trans_factor=spec.trans_factor,
                            eps_norm=spec.eps_norm,
                            norm_has_offset=spec.norm_has_offset,
                            arch_id=eff_arch,
                            c_opm=spec.c_opm,
                            opm_eps=1e-3,
                        ),
                    )
                except Exception as exc:
                    return _decline(op_name, f"slab_build_error:{type(exc).__name__}")
                rng_snap_box[0] = _snapshot_rng_state(z_in.device)
                feats_sampled, samp_reason = _apply_or_decline_protenix_msa_configs(
                    self_mod, feats_eff, raw_n_msa
                )
                if feats_sampled is None:
                    return _decline(op_name, samp_reason)
                prep = _prepare_dict_msa_inputs(
                    self_mod,
                    feats_sampled,
                    z_in,
                    s_inputs,
                    msa_proj_names=("linear_no_bias_m", "msa_proj"),
                    s_proj_names=("linear_no_bias_s", "s_proj"),
                    subsample_flag_attr="enable_msa_subsampling",
                    subsample_size_attr="msa_sample_size",
                )
                if prep is None:
                    return _decline(op_name, "msa_dict_prep_declined")
                m, msa_mask, pair_mask, mm_was_none, pm_was_none = prep
                orig_m_dt = m.dtype
                m_in = m
            else:
                bound_vals, bind_reason = _bind_contract_or_varargs(
                    bind_fn, bind_inst, args, kwargs, contract=_PX_MSA_DIRECT_CONTRACT
                )
                if bound_vals is None:
                    return _decline(op_name, f"contract:{bind_reason}")
                m = bound_vals.get("m")
                z = bound_vals.get("z")
                msa_mask = bound_vals.get("msa_mask")
                pair_mask = bound_vals.get("pair_mask")
                if not (isinstance(m, torch.Tensor) and isinstance(z, torch.Tensor)):
                    return _decline(op_name, "non_tensor_inputs")
                if (msa_mask is not None and not isinstance(msa_mask, torch.Tensor)) or (
                    pair_mask is not None and not isinstance(pair_mask, torch.Tensor)
                ):
                    return _decline(op_name, "non_tensor_masks")
                mm_was_none = msa_mask is None
                pm_was_none = pair_mask is None
                if msa_mask is None:
                    msa_mask = _tag_all_valid_mask(torch.ones(m.shape[:-1], dtype=m.dtype, device=m.device))
                elif msa_mask.dtype == torch.bool:
                    msa_mask = msa_mask.to(dtype=z.dtype)
                if pair_mask is None:
                    pair_mask = _tag_all_valid_mask(torch.ones(z.shape[:-1], dtype=z.dtype, device=z.device))
                elif pair_mask.dtype == torch.bool:
                    pair_mask = pair_mask.to(dtype=z.dtype)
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
                    if not _supported_batch_and_masks(z_in, m=m_in, msa_mask=msa_mask, pair_mask=pair_mask):
                        return _decline(op_name, "unsupported_batch_or_mask_shape")
                    ok_m, acc_m = _can_accelerate_module(self_mod, m_in, z_in, msa_mask, pair_mask)
                    if not ok_m:
                        return _decline(op_name, acc_m)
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
                            weights=_extract_protenix_tensors(self_mod, spec),
                            n_blocks=spec.n_blocks,
                            h_pwa=spec.h_msa,
                            d_pwa=spec.d_msa,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            msa_mask=None if mm_was_none else msa_mask,
                            pair_mask=None if pm_was_none else pair_mask,
                            opm_after_pwa=bool(slab_op_flags & int(getattr(OpFlag, "MSA_OPM_AFTER_PWA", 0))),
                            skip_last_msa=bool(slab_op_flags & int(getattr(OpFlag, "MSA_SKIP_LAST_M_UPDATE", 0))),
                            opm_bias_after_mean=False,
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
                    out_m = maybe_verify_output("protenix", op_name, self_mod, _orig_call_verify, (m_out_m, z_out_m))
                    if not is_verify_declined("protenix", op_name, self_mod):
                        record_dispatch("protenix", op_name, "mps")
                    return out_m
                eff_arch = _resolve_cuda_arch_for_device(z_in.device)
                if eff_arch is None:
                    return _decline(op_name, "unsupported_cuda_arch")
                prec_pol = "bf16_ref" if z_in.device.type == "cpu" else "bf16"
                params = list(self_mod.parameters())
                blocked, cap_reason = _is_capturing_uncached(
                    self_mod,
                    params,
                    device=z_in.device,
                    arch_id=eff_arch,
                    precision_policy=prec_pol,
                    model_kind=spec.model_kind,
                    op_flags=slab_op_flags,
                    cache=active_cache,
                )
                if blocked:
                    return _decline(op_name, cap_reason)
                pre_entry = None
            if not _supported_batch_and_masks(z_in, m=m_in, msa_mask=msa_mask, pair_mask=pair_mask):
                return _decline(op_name, "unsupported_batch_or_mask_shape")
            if z_in.is_cuda and spec.c_opm != 32:
                return _decline(op_name, "cuda_opm_dim_unsupported")
            ok, acc_reason = _can_accelerate_module(self_mod, m_in, z_in, msa_mask, pair_mask)
            if not ok:
                return _decline(op_name, acc_reason)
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
            try:
                entry = (
                    pre_entry
                    if pre_entry is not None
                    else active_cache.get_or_build(
                        self_mod,
                        params,
                        device=z_in.device,
                        arch_id=eff_arch,
                        precision_policy=prec_pol,
                        model_kind=spec.model_kind,
                        op_flags=slab_op_flags,
                        allow_inference_cache=bool(allow_inference_cache),
                        builder=lambda: pack_pairformer_slab(
                            _extract_protenix_tensors(self_mod, spec),
                            device=z_in.device,
                            model_kind=spec.model_kind,
                            op_flags=slab_op_flags,
                            n_blocks=spec.n_blocks,
                            c_z=spec.c_z,
                            c_z_mid=spec.c_z_mid,
                            c_s=0,
                            c_m=spec.c_m,
                            h_tri=spec.h_tri,
                            d_tri=spec.d_tri,
                            h_s=0,
                            d_s=0,
                            h_m=spec.h_msa,
                            d_m=spec.d_msa,
                            trans_factor=spec.trans_factor,
                            eps_norm=spec.eps_norm,
                            norm_has_offset=spec.norm_has_offset,
                            arch_id=eff_arch,
                            c_opm=spec.c_opm,
                            opm_eps=1e-3,
                        ),
                    )
                )
                ws = _get_workspace(z_in.device)
                m_out, z_out, _ = torch.ops.ariax_formers.msa_module_fwd(
                    m_in, z_in, msa_mask, pair_mask, entry.slab, ws,
                    spec.model_kind, call_flags, spec.n_blocks, spec.c_z_mid,
                    spec.c_opm, spec.h_tri, spec.d_tri, spec.h_msa, spec.d_msa,
                    spec.pair_trans_hidden, spec.msa_trans_hidden,
                    spec.eps_norm, 1e-3, spec.norm_has_offset, False,
                )
                z_out = _restore_tensor_dtype(z_out, orig_z_dt)
                m_out = _restore_tensor_dtype(m_out, orig_m_dt)
            except Exception as exc:
                logger.debug("protenix %s native dispatch failed, falling back: %s", op_name, exc)
                return _decline(op_name, f"dispatch_error:{type(exc).__name__}")
            cand_out = z_out if dict_call else (m_out, z_out)
            out = maybe_verify_output("protenix", op_name, self_mod, _orig_call_verify, cand_out)
            if not is_verify_declined("protenix", op_name, self_mod):
                record_dispatch("protenix", op_name, "cuda" if z_in.is_cuda else "cpu")
            return out

        if callable(target_for_meta):
            try:
                functools.update_wrapper(_wrapped, target_for_meta)
            except Exception:
                pass
        return _wrapped

    if not is_instance_method_patched(mod, "forward", owner_plugin="protenix"):
        unpatch_instance_method(mod, "forward", "protenix")
    installed = patch_instance_method(
        mod, "forward", _wrapper_factory, owner_plugin="protenix", strict=strict
    )
    if not installed:
        return PatchResult("protenix", active=False, reason="patch_ownership_conflict")
    if captured_orig:
        _attach_weak_wrapped(mod, "forward", captured_orig[0], orig_kind)
    _ORIGINAL_INST_FORWARDS[mod] = orig_token
    _record_module_cache(mod, active_cache)
    return PatchResult(
        "protenix",
        active=True,
        reason=f"patched_{spec.variant}_{spec.kind}",
        patched_symbols=(f"{type(mod).__name__}.forward",),
    )


def _enter_protenix_hoist_scope(inst: Any, fn: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Enter a parent-scope pair-bias hoist context on Protenix ``DiffusionModule`` calls."""
    import contextlib

    try:
        from ariax_formers.torch.diffusion_graph import (
            hoist_scope_context,
            resolve_parent_hoist_inputs,
        )

        z_pair, extra_bias = resolve_parent_hoist_inputs(fn, inst, args, kwargs)
        if z_pair is None:
            return contextlib.nullcontext()
        return hoist_scope_context(z_pair, parent_module=inst, extra_bias=extra_bias)
    except Exception:
        return contextlib.nullcontext()


def unpatch_module(mod: Any) -> PatchResult:
    removed_pm = unpatch_instance_method(mod, "forward", "protenix")
    orig = _ORIGINAL_INST_FORWARDS.pop(mod, None)
    with _STATE_LOCK:
        tracked_caches = _MODULE_CACHES.pop(mod, None)
        _AUTO_PATCHED_INSTANCES.discard(mod)
    if not removed_pm and orig is None and not tracked_caches:
        return PatchResult("protenix", active=False, reason="not_patched")
    fwd_still_patched = is_instance_method_patched(mod, "forward")
    if (
        not removed_pm
        and orig is not None
        and not fwd_still_patched
        and can_fallback_restore_forward(mod, "protenix")
    ):
        _restore_orig_forward(mod, orig)
    if not removed_pm and fwd_still_patched:
        return PatchResult("protenix", active=False, reason="owned_by_other_plugin")
    _evict_module_caches(mod, tracked_caches)
    return PatchResult("protenix", active=False, reason="unpatched")


class ProtenixPlugin(UpstreamPlugin):
    name = "protenix"
    trigger_modules = (
        "protenix.model.modules.pairformer",
        "protenix.model.modules.diffusion",
        "protenix.model.modules.transformer",
        "protenix.model.utils",
        "protenix.metrics.rmsd",
        "disco.model.modules.pairformer",
        "disco.model.modules.transformer",
        "disco.model.modules.diffusion",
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
        new_kabsch_pairs: list[tuple[Any, Any]] = []
        seen_classes: set[int] = set()
        found_any = False
        saw_explicit_api = False
        # A later import can reveal new classes after an explicit install.
        install_source = higher_patch_source(prev_source, eff_source)
        with patch_source_scope(install_source), PATCH_MANAGER.transaction(self.name):
            for mod_name, cls_name in (
                ("protenix.model.modules.pairformer", "PairformerStack"),
                ("protenix.model.modules.pairformer", "MSAModule"),
                ("disco.model.modules.pairformer", "PairformerStack"),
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

                def _make_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if detect_protenix_module(inst) is not None and not is_instance_method_patched(inst, "forward"):
                            with patch_source_scope(cls_src):
                                res = patch_module(
                                    inst,
                                    enable_frozen_bwd=self._enable_frozen_bwd,
                                    precision_mode=self._precision_mode,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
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

            for mod_name, cls_name in (
                ("protenix.model.modules.diffusion", "DiffusionTransformer"),
                ("protenix.model.modules.transformer", "DiffusionTransformer"),
                ("disco.model.modules.transformer", "DiffusionTransformer"),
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
                            detect_diffusion_transformer_module(inst, attn_mask_bias=-1e9) is not None
                            and not is_instance_method_patched(inst, "forward")
                        ):
                            with patch_source_scope(cls_src):
                                res = patch_diffusion_transformer_module(
                                    inst,
                                    plugin_name=self.name,
                                    orig_registry=_ORIGINAL_INST_FORWARDS,
                                    attn_mask_bias=-1e9,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                from ariax_formers.torch.weight_cache import (
                                    GLOBAL_TORCH_SLAB_CACHE,
                                )

                                _record_module_cache(inst, GLOBAL_TORCH_SLAB_CACHE)
                                with _STATE_LOCK:
                                    _AUTO_PATCHED_INSTANCES.add(inst)
                                return inst.forward(*args, **kwargs)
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

            for mod_name, cls_name, dkv_mode in (
                ("protenix.model.modules.transformer", "AtomTransformer", "chained"),
                ("protenix.model.modules.diffusion", "AtomTransformer", "chained"),
                ("disco.model.modules.transformer", "AtomTransformer", "none"),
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
                    _dkv: str = dkv_mode,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_atom_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        if (
                            detect_atom_transformer_module(inst, default_kv_mode=_dkv, attn_mask_bias=-1e9) is not None
                            and not is_instance_method_patched(inst, "forward")
                        ):
                            with patch_source_scope(cls_src):
                                res = patch_atom_transformer_module(
                                    inst,
                                    plugin_name=self.name,
                                    orig_registry=_ORIGINAL_INST_FORWARDS,
                                    default_kv_mode=_dkv,
                                    attn_mask_bias=-1e9,
                                    allow_inference_cache=self._allow_inference_cache,
                                )
                            if res.active:
                                from ariax_formers.torch.weight_cache import (
                                    GLOBAL_TORCH_SLAB_CACHE,
                                )

                                _record_module_cache(inst, GLOBAL_TORCH_SLAB_CACHE)
                                with _STATE_LOCK:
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
                ("protenix.model.modules.diffusion", "DiffusionModule"),
                ("protenix.model.modules.transformer", "DiffusionModule"),
                ("disco.model.modules.diffusion", "DiffusionModule"),
                ("disco.model.modules.diffusion", "JointDiffusionModule"),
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

                def _make_diff_scope_wrapper(
                    orig_fn: Any,
                    _cls_ref: weakref.ReferenceType[type] = weakref.ref(cls),
                ) -> Any:
                    @functools.wraps(orig_fn)
                    def _cls_diff_scope_forward(inst: nn.Module, *args: Any, **kwargs: Any) -> Any:
                        skip, _ = should_skip_lazy_autopatch(_cls_ref, inst)
                        if skip:
                            return orig_fn(inst, *args, **kwargs)
                        import torch as _torch

                        if (
                            not native_trunk_enabled()
                            or getattr(inst, "training", False)
                            or _autograd_active(_torch)
                        ):
                            return orig_fn(inst, *args, **kwargs)
                        with _enter_protenix_hoist_scope(inst, orig_fn, args, kwargs):
                            return orig_fn(inst, *args, **kwargs)

                    return _cls_diff_scope_forward

                PATCH_MANAGER.patch_attr_with(
                    cls,
                    "forward",
                    _make_diff_scope_wrapper,
                    owner_plugin=self.name,
                    allow_same_owner=True,
                )
                sym = f"{mod_name}.{cls_name}.forward"
                if sym not in self._patched_symbols:
                    self._patched_symbols.append(sym)
                patched.append(sym)

            kabsch_added: list[str] = []
            if should_skip_candidate_module("protenix.metrics.rmsd"):
                saw_explicit_api = True
                rmsd_wra = None
            else:
                pre_rmsd_mod = sys.modules.get("protenix.metrics.rmsd")
                pre_rmsd_wra = (
                    getattr(pre_rmsd_mod, "weighted_rigid_align", None)
                    if pre_rmsd_mod is not None
                    else None
                )
                kabsch_added = _patch_weighted_rigid_align_symbols(
                    self.name,
                    (("protenix.metrics.rmsd", "weighted_rigid_align"),),
                    self._patched_symbols,
                )
                rmsd_mod = sys.modules.get("protenix.metrics.rmsd")
                rmsd_wra = (
                    getattr(rmsd_mod, "weighted_rigid_align", None)
                    if rmsd_mod is not None
                    else None
                )
                if (
                    "protenix.metrics.rmsd.weighted_rigid_align" in kabsch_added
                    and callable(rmsd_wra)
                ):
                    orig_rmsd_wra = (
                        pre_rmsd_wra if callable(pre_rmsd_wra) else getattr(rmsd_wra, "__wrapped__", None)
                    )
                    if callable(orig_rmsd_wra) and orig_rmsd_wra is not rmsd_wra:
                        new_kabsch_pairs.append((orig_rmsd_wra, rmsd_wra))
            if should_skip_candidate_module("protenix.model.loss"):
                saw_explicit_api = True
            else:
                loss_mod = sys.modules.get("protenix.model.loss")
                loss_wra = getattr(loss_mod, "weighted_rigid_align", None) if loss_mod is not None else None
                if loss_mod is not None and callable(loss_wra) and (rmsd_wra is None or loss_wra is not rmsd_wra):
                    def _loaded_only(name: str) -> Any:
                        loaded = sys.modules.get(name)
                        if loaded is None:
                            raise ModuleNotFoundError(name)
                        return loaded

                    kabsch_added.extend(
                        _patch_weighted_rigid_align_symbols(
                            self.name,
                            (("protenix.model.loss", "weighted_rigid_align"),),
                            self._patched_symbols,
                            import_fn=_loaded_only,
                        )
                    )
            if kabsch_added:
                found_any = True
                patched.extend(kabsch_added)

        if new_kabsch_pairs:
            with _STATE_LOCK:
                _KABSCH_WRAPPED_PAIRS.extend(new_kabsch_pairs)

        if not found_any and not already_active:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            reason = "protenix_not_installed"
            if strict:
                raise RuntimeError(f"Protenix plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)

        def _cleanup(inst: Any) -> None:
            _ORIGINAL_INST_FORWARDS.pop(inst, None)
            with _STATE_LOCK:
                tracked = _MODULE_CACHES.pop(inst, None)
            _evict_module_caches(inst, tracked)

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
                lock=_STATE_LOCK,
                extra_registries=(_ORIGINAL_INST_FORWARDS,),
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
        with _STATE_LOCK:
            insts = list(_AUTO_PATCHED_INSTANCES)
            _AUTO_PATCHED_INSTANCES.clear()
        for inst in insts:
            unpatch_module(inst)
        with _STATE_LOCK:
            rem_caches = [(inst, list(caches)) for inst, caches in _MODULE_CACHES.items()]
        stale_insts = [
            inst
            for inst, _ in rem_caches
            if not is_instance_method_patched(inst, "forward", owner_plugin=self.name)
        ]
        if stale_insts:
            with _STATE_LOCK:
                for inst in stale_insts:
                    _MODULE_CACHES.pop(inst, None)
        for inst, caches in rem_caches:
            if not is_instance_method_patched(inst, "forward") or is_instance_method_patched(
                inst, "forward", owner_plugin=self.name
            ):
                _evict_module_caches(inst, caches)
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
        with _STATE_LOCK:
            kabsch_pairs = list(_KABSCH_WRAPPED_PAIRS)
            _KABSCH_WRAPPED_PAIRS.clear()
        for alias_mod_name in _KABSCH_ALIAS_MODULES:
            alias_mod = sys.modules.get(alias_mod_name)
            if alias_mod is None:
                continue
            cur_wra = getattr(alias_mod, "weighted_rigid_align", None)
            for orig_fn, wrapper_fn in reversed(kabsch_pairs):
                if cur_wra is wrapper_fn:
                    setattr(alias_mod, "weighted_rigid_align", orig_fn)
                    break
        self._patched_symbols.clear()
        self._active = False
        self._clear_patch_source()
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(ProtenixPlugin())


def patch_protenix(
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


def unpatch_protenix() -> PatchResult:
    return PLUGIN.unpatch()
