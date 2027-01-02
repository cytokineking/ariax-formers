# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
"""Zero-patch PyTorch plugin for HuggingFace **ESMFold** (``EsmForProteinFolding``).

Targets ``transformers.models.esm.modeling_esmfold`` (``EsmFoldingTrunk`` +
``EsmFoldTriangularSelfAttentionBlock``, ``C_z=128``, ``H_tri=4``, ``D_tri=32``,
``TRIMUL_HAS_BIAS=1``, ReLU pair MLP ``TRANS_SWIGLU=0``) — strictly distinct
from **ESMFold2** (``C_z=256``, ``SKIP_TRIATTN | TRANS_SWIGLU``).

Implements:
  1. The 3 verified ``ESMFold-Fast`` CUDAGraph unblockers on ``EsmFoldingTrunk``:
     - Static ``recycle_idx`` loop (fixed ``range(num_recycles)`` iteration,
       no dynamic host branching or gradient toggling on ``.item()``).
     - Zero-``.item()`` ``attention_mask`` / ``residx`` handling (purely
       on-device tensor construction of ``pair_mask`` and residue indices).
     - Per-sequence-length CUDA Graph cache keyed by ``L`` (plus ``device``,
       ``dtype``, ``num_recycles``).
  2. Pair-stack acceleration inside ``EsmFoldTriangularSelfAttentionBlock``
     (``TriMulOut -> TriMulIn -> TriAttnStart -> TriAttnEnd -> PairMLP ReLU``)
     via ``torch.ops.ariax_formers.pair_only_fwd`` with clean fail-open during
     training, autograd, or unsupported batch/shape envelopes.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
import copy
import dataclasses
from dataclasses import dataclass
import functools
import importlib
import os
import threading
from typing import Any
import weakref

from ariax_formers.core.contract import (
    CallContract,
    any_value,
    bind_strict,
    is_verify_declined,
    maybe_verify_output,
    one_of,
    record_decline,
    record_dispatch,
)
from ariax_formers.core.env import native_trunk_enabled
from ariax_formers.core.patch_manager import (
    PATCH_MANAGER,
    current_patch_source,
    higher_patch_source,
    get_instance_patch_owner,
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
    should_skip_lazy_autopatch,
)
from ariax_formers.plugins.boltz2 import (
    _autograd_active,
    _bind_contract_or_varargs,
    _can_accelerate_module,
    _capture_orig_forward,
    _get_linear,
    _get_norm,
    _get_workspace,
    _infer_norm_eps,
    _put_linear,
    _put_norm,
    _restore_orig_forward,
    _supported_batch_and_masks,
)

_ORIGINAL_INST_FORWARDS: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_ORIGINAL_SUB_FORWARDS: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_AUTO_PATCHED_INSTANCES: weakref.WeakSet[Any] = weakref.WeakSet()
_torch_ops: Any = None
_wc_module_weight_epoch: Any = None
_wc_safe_version: Any = None


def _ensure_torch_helpers() -> None:
    """Lazy-bind torch helpers once on first runtime call (zero eager torch import)."""
    global _torch_ops, _wc_module_weight_epoch, _wc_safe_version
    if _torch_ops is None:
        from ariax_formers.torch import ops as torch_ops
        from ariax_formers.torch.weight_cache import (
            _module_weight_epoch as wc_epoch,
            _safe_version as wc_safe_ver,
        )
        _torch_ops = torch_ops
        _wc_module_weight_epoch = wc_epoch
        _wc_safe_version = wc_safe_ver

_ESM2_SLAB_VERSION_GUARD_SINGLETON: Any = None


def _on_esm2_bwd_hook(_grad: Any) -> None:
    _stat_inc("esm2_bwd_calls")


@dataclass
class _Esm2FastPlan:
    """Weakref-safe single-pass validation plan eliminating per-call ESM2 signature sweeps."""

    dev: Any
    env_budget_raw: str
    epoch: int
    block_list: Any
    blocks_tuple: tuple[Any, ...]
    after_ln: Any
    slab: Any
    ws: Any
    eff_flags: int
    eff_budget: int
    is_decoder: bool
    flat_checks: tuple[tuple[Any, str, Any, int, int, Any, Any], ...]
    none_checks: tuple[tuple[Any, str], ...]
    child_checks: tuple[tuple[dict[str, Any], str, Any], ...]
    extra_params: tuple[Any, ...]
    backing: Any
    watched_slab_params: tuple[tuple[Any, Any, int], ...]


_ESM2_LOAD_HOOK_HANDLES: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_ESM2_PRE_LOAD_HOOK_HANDLES: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_ESM2_MASK_CACHES: weakref.WeakKeyDictionary[Any, dict[Any, Any]] = weakref.WeakKeyDictionary()
_ESM2_FAST_PLANS: weakref.WeakKeyDictionary[Any, _Esm2FastPlan] = weakref.WeakKeyDictionary()
_MAX_TRUNK_GRAPHS_PER_MOD = 4
_TRUNK_GRAPH_CACHES: weakref.WeakKeyDictionary[Any, OrderedDict[tuple[Any, ...], dict[str, Any]]] = (
    weakref.WeakKeyDictionary()
)
_TRUNK_GRAPH_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_ESM2_VRAM_BUDGET_CACHE: dict[str, int] = {}
_ESM2_CACHE_LOCK = threading.RLock()
_ACTIVE_PAIR_STACK = threading.local()

_STATS_LOCK = threading.RLock()
_STATS: dict[str, Any] = {
    "pair_stack_calls": 0,
    "trunk_calls": 0,
    "graph_captures": 0,
    "graph_hits": 0,
    "zero_item_mask_builds": 0,
    "static_recycle_loops": 0,
    "esm2_native_calls": 0,
    "esm2_bwd_calls": 0,
    "esm2_fallbacks": 0,
    "last_esm2_fallback_reason": "",
}


def _stat_inc(key: str, delta: int = 1) -> None:
    with _STATS_LOCK:
        _STATS[key] = int(_STATS.get(key, 0)) + int(delta)


def _record_esm2_fallback(reason: str) -> None:
    with _STATS_LOCK:
        _STATS["esm2_fallbacks"] = int(_STATS.get("esm2_fallbacks", 0)) + 1
        _STATS["last_esm2_fallback_reason"] = str(reason)


def reset_hf_esmfold_stats() -> None:
    with _STATS_LOCK:
        for k in _STATS:
            _STATS[k] = "" if k == "last_esm2_fallback_reason" else 0


def get_hf_esmfold_stats() -> dict[str, Any]:
    with _STATS_LOCK:
        return dict(_STATS)


def _get_active_block_map() -> dict[int, bool]:
    m = getattr(_ACTIVE_PAIR_STACK, "blocks", None)
    if m is None:
        m = {}
        _ACTIVE_PAIR_STACK.blocks = m
    return m


def _extract_hf_mlp_parts(mlp_pair: Any) -> tuple[Any | None, Any | None, Any | None, bool]:
    """Return ``(norm, w1, w2, is_relu)`` from ``EsmFoldResidueMLP``."""
    import torch.nn as nn

    seq = getattr(mlp_pair, "mlp", None)
    if not isinstance(seq, nn.Sequential):
        return None, None, None, False
    norm = None
    linears: list[nn.Linear] = []
    has_relu = False
    for child in seq:
        if norm is None and isinstance(child, nn.LayerNorm):
            norm = child
        elif isinstance(child, nn.Linear):
            linears.append(child)
        elif isinstance(child, nn.ReLU):
            has_relu = True
    if norm is None or len(linears) != 2 or not has_relu:
        return None, None, None, False
    return norm, linears[0], linears[1], True


def _extract_hf_trimul(dst: dict[str, Any], prefix: str, tm: Any) -> None:
    _put_norm(dst, f"{prefix}.ln_in", _get_norm(tm, ("layer_norm_in", "norm_in", "ln_in")))
    _put_norm(dst, f"{prefix}.ln_out", _get_norm(tm, ("layer_norm_out", "norm_out", "ln_out")))
    _put_linear(dst, f"{prefix}.pa", _get_linear(tm, ("linear_a_p", "proj_a_in", "pa")))
    _put_linear(dst, f"{prefix}.ga", _get_linear(tm, ("linear_a_g", "proj_a_gate", "ga")))
    _put_linear(dst, f"{prefix}.pb", _get_linear(tm, ("linear_b_p", "proj_b_in", "pb")))
    _put_linear(dst, f"{prefix}.gb", _get_linear(tm, ("linear_b_g", "proj_b_gate", "gb")))
    _put_linear(dst, f"{prefix}.o", _get_linear(tm, ("linear_z", "proj_out", "o")))
    _put_linear(dst, f"{prefix}.go", _get_linear(tm, ("linear_g", "proj_out_gate", "go")))


def _extract_hf_triattn(dst: dict[str, Any], prefix: str, ta: Any) -> None:
    _put_norm(dst, f"{prefix}.ln", _get_norm(ta, ("layer_norm", "norm", "ln")))
    src = getattr(ta, "mha", None) if getattr(ta, "mha", None) is not None else ta
    _put_linear(dst, f"{prefix}.q", _get_linear(src, ("linear_q", "proj_q", "q")))
    _put_linear(dst, f"{prefix}.k", _get_linear(src, ("linear_k", "proj_k", "k")))
    _put_linear(dst, f"{prefix}.v", _get_linear(src, ("linear_v", "proj_v", "v")))
    _put_linear(dst, f"{prefix}.g", _get_linear(src, ("linear_g", "proj_g", "g")))
    _put_linear(dst, f"{prefix}.b", _get_linear(ta, ("linear", "linear_b", "proj_z", "b")))
    _put_linear(dst, f"{prefix}.o", _get_linear(src, ("linear_o", "proj_o", "o")))


def _extract_hf_block_tensors(blk: Any) -> dict[str, Any]:
    dst: dict[str, Any] = {}
    _extract_hf_trimul(dst, "b0.tm_out", blk.tri_mul_out)
    _extract_hf_trimul(dst, "b0.tm_in", blk.tri_mul_in)
    _extract_hf_triattn(dst, "b0.ta_start", blk.tri_att_start)
    _extract_hf_triattn(dst, "b0.ta_end", blk.tri_att_end)
    norm, w1, w2, _ = _extract_hf_mlp_parts(blk.mlp_pair)
    _put_norm(dst, "b0.tz.ln", norm)
    _put_linear(dst, "b0.tz.w1", w1)
    _put_linear(dst, "b0.tz.w2", w2)
    return dst


def _any_nonzero_bias(lins: list[Any]) -> bool:
    for lin in lins:
        if lin is not None and getattr(lin, "bias", None) is not None:
            b = lin.bias.detach()
            if getattr(b, "is_meta", False) or bool((b != 0).any().item()):
                return True
    return False


@dataclass(frozen=True)
class HFEsmFoldBlockSpec:
    """Detected structural spec for one ``EsmFoldTriangularSelfAttentionBlock`` pair stack."""

    c_z: int
    c_z_mid: int
    h_tri: int
    d_tri: int
    pair_trans_hidden: int
    trans_factor: int
    op_flags: int
    norm_has_offset: bool
    eps_norm: float
    mlp_is_residual: bool


@dataclass(frozen=True)
class HFEsmFoldTrunkSpec:
    """Detected structural spec for a HuggingFace ``EsmFoldingTrunk``."""

    n_blocks: int
    c_z: int
    c_z_mid: int
    h_tri: int
    d_tri: int
    pair_trans_hidden: int
    op_flags: int


def detect_hf_esmfold_block(blk: Any) -> HFEsmFoldBlockSpec | None:
    """Strictly match HF ESMFold v1 ``C_z=128`` TriMul(bias)+TriAttn+ReLU pair stack."""
    from ariax_formers.torch.ops import OpFlag

    tm_out = getattr(blk, "tri_mul_out", None)
    tm_in = getattr(blk, "tri_mul_in", None)
    ta_start = getattr(blk, "tri_att_start", None)
    ta_end = getattr(blk, "tri_att_end", None)
    mlp_pair = getattr(blk, "mlp_pair", None)
    if not (tm_out and tm_in and ta_start and ta_end and mlp_pair):
        return None

    o_lin = _get_linear(tm_out, ("linear_z", "proj_out", "o"))
    ta_b = _get_linear(ta_start, ("linear", "linear_b", "proj_z", "b"))
    ta_src = getattr(ta_start, "mha", None) or ta_start
    ta_q = _get_linear(ta_src, ("linear_q", "proj_q", "q"))
    norm, w1, w2, is_relu = _extract_hf_mlp_parts(mlp_pair)
    if not (o_lin and ta_b and ta_q and norm and w1 and w2 and is_relu):
        return None

    c_z = int(o_lin.out_features)
    c_z_mid = int(o_lin.in_features)
    # Strictly ESMFold v1 (C_z=128, ReLU); reject ESMFold2 (C_z=256, SwiGLU).
    if c_z != 128:
        return None
    h_tri = int(ta_b.out_features)
    if h_tri <= 0 or (int(ta_q.out_features) % h_tri) != 0:
        return None
    d_tri = int(ta_q.out_features) // h_tri
    pt_hidden = int(w1.out_features)
    if pt_hidden <= 0 or (pt_hidden % c_z) != 0:
        return None
    tf = pt_hidden // c_z
    if tf not in (2, 4):
        return None

    # TRANS_SWIGLU is explicitly 0 (ReLU); TRIMUL_HAS_BIAS=1 when bias present.
    flags = int(OpFlag.NONE)
    tm_bias_lins = [
        _get_linear(tm, (n,))
        for tm in (tm_out, tm_in)
        for n in (
            "linear_a_p", "linear_a_g", "linear_b_p", "linear_b_g",
            "linear_z", "linear_g", "proj_a_in", "proj_a_gate",
            "proj_b_in", "proj_b_gate", "proj_out", "proj_out_gate",
        )
    ]
    if _any_nonzero_bias(tm_bias_lins) or any(getattr(lin, "bias", None) is not None for lin in tm_bias_lins if lin is not None):
        flags |= int(OpFlag.TRIMUL_HAS_BIAS)
    ta_bias_lins = [
        _get_linear(getattr(ta, "mha", None) or ta, (n,))
        for ta in (ta_start, ta_end)
        for n in ("linear_g", "linear_o", "proj_g", "proj_o")
    ]
    if _any_nonzero_bias(ta_bias_lins):
        flags |= int(OpFlag.TRIATTN_HAS_BIAS)

    ln_in = _get_norm(tm_out, ("layer_norm_in", "norm_in", "ln_in"))
    has_off = True if ln_in is None else getattr(ln_in, "bias", None) is not None
    eps = _infer_norm_eps(ln_in if ln_in is not None else tm_out, 1e-5)
    mlp_is_residual = bool(getattr(mlp_pair, "is_residual", True))
    return HFEsmFoldBlockSpec(
        c_z=c_z,
        c_z_mid=c_z_mid,
        h_tri=h_tri,
        d_tri=d_tri,
        pair_trans_hidden=pt_hidden,
        trans_factor=tf,
        op_flags=flags,
        norm_has_offset=has_off,
        eps_norm=eps,
        mlp_is_residual=mlp_is_residual,
    )


def detect_hf_esmfold_trunk(trunk: Any) -> HFEsmFoldTrunkSpec | None:
    """Detect a HuggingFace ``EsmFoldingTrunk`` containing ``blocks``."""
    import torch.nn as nn

    blocks = getattr(trunk, "blocks", None)
    if not isinstance(blocks, nn.ModuleList) or len(blocks) == 0:
        return None
    spec0 = detect_hf_esmfold_block(blocks[0])
    if spec0 is None:
        return None
    return HFEsmFoldTrunkSpec(
        n_blocks=len(blocks),
        c_z=spec0.c_z,
        c_z_mid=spec0.c_z_mid,
        h_tri=spec0.h_tri,
        d_tri=spec0.d_tri,
        pair_trans_hidden=spec0.pair_trans_hidden,
        op_flags=spec0.op_flags,
    )


def _call_orig_unbound_or_attr(orig_attr: Any, inst: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    if isinstance(orig_attr, (classmethod, staticmethod)):
        return orig_attr.__get__(inst, type(inst))(*args, **kwargs)
    return orig_attr(inst, *args, **kwargs)


def _bind_target_for_contract(orig_attr: Any) -> tuple[Any, bool]:
    if isinstance(orig_attr, (classmethod, staticmethod)):
        return orig_attr.__func__, isinstance(orig_attr, classmethod)
    return orig_attr, True


_HF_BLOCK_CONTRACT = CallContract(
    name="hf_esmfold.block",
    accepted_params={
        "sequence_state": ("sequence_state",),
        "pairwise_state": ("pairwise_state",),
        "mask": ("mask",),
        "chunk_size": ("chunk_size",),
    },
    # EsmFoldingTrunk.forward passes residue_index=residx into **__kwargs
    # (name-mangled _EsmFoldTriangularSelfAttentionBlock__kwargs in transformers 5.x),
    # which EsmFoldTriangularSelfAttentionBlock.forward ignores.
    noop_params={
        "residue_index": any_value,
    },
    allow_unknown_kwargs=False,
)

_HF_TRUNK_CONTRACT = CallContract(
    name="hf_esmfold.trunk",
    accepted_params={
        "seq_feats": ("seq_feats",),
        "pair_feats": ("pair_feats",),
        "true_aa": ("true_aa",),
        "residx": ("residx",),
        "mask": ("mask",),
        "no_recycles": ("no_recycles",),
    },
    allow_unknown_kwargs=False,
)


def run_esmfold_pair_stack(
    blk: Any,
    z: Any,
    pair_mask: Any,
    *,
    spec: HFEsmFoldBlockSpec | None = None,
    cache: Any | None = None,
    precision_mode: str = "exact",
) -> Any:
    """Run one ESMFold pair stack via ``ariax_formers::pair_only_fwd``."""
    import torch
    from ariax_formers.torch.build import detect_cuda_arch_id
    from ariax_formers.torch.ops import ModelKind, pack_pairformer_slab
    from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

    eff_spec = spec if spec is not None else detect_hf_esmfold_block(blk)
    if eff_spec is None:
        raise ValueError(f"Block {type(blk).__name__} does not match HF ESMFold v1 pair stack")
    orig_dtype = z.dtype
    if z.device.type == "mps":
        from ariax_formers.metal import _mps_dispatch

        mps_res = _mps_dispatch.dispatch_plugin_pair_stack(
            "pair_only",
            blk,
            {"z": z, "pair_mask": pair_mask},
            weights=_extract_hf_block_tensors(blk),
            n_blocks=1,
            op_flags=eff_spec.op_flags,
            h_tri=eff_spec.h_tri,
            d_tri=eff_spec.d_tri,
            eps=eff_spec.eps_norm,
            norm_has_offset=eff_spec.norm_has_offset,
            attn_mask_bias=-1e9,
        )
        if mps_res is None:
            record_decline("hf_esmfold", "pair_only_fwd", "mps_unsupported")
            raise RuntimeError("HF ESMFold MPS native dispatch unsupported")
        _stat_inc("pair_stack_calls")
        record_dispatch("hf_esmfold", "pair_only_fwd", "mps")
        return mps_res if mps_res.dtype == orig_dtype else mps_res.to(dtype=orig_dtype)
    if z.device.type == "cuda":
        arch_raw = detect_cuda_arch_id(z.device)
        if arch_raw is None:
            record_decline("hf_esmfold", "pair_only_fwd", "unsupported_cuda_arch")
            raise RuntimeError(f"Unsupported CUDA architecture on device {z.device}")
        eff_arch = int(arch_raw)
        if orig_dtype == torch.float16:
            record_decline("hf_esmfold", "pair_only_fwd", "unsupported_dtype_float16")
            raise RuntimeError("HF ESMFold native kernel does not support float16 CUDA inputs")
        if orig_dtype == torch.float32:
            if precision_mode == "exact":
                record_decline("hf_esmfold", "pair_only_fwd", "fp32_exact_mode")
                raise RuntimeError("HF ESMFold CUDA native kernel requires BF16 when precision_mode='exact'")
            z_in = z.to(dtype=torch.bfloat16)
            pm_in = pair_mask.to(dtype=torch.bfloat16)
        elif orig_dtype == torch.bfloat16:
            z_in = z
            pm_in = pair_mask
        else:
            record_decline("hf_esmfold", "pair_only_fwd", f"unsupported_dtype_{orig_dtype}")
            raise RuntimeError(f"Unsupported dtype {orig_dtype}")
    else:
        eff_arch = 0
        z_in = z
        pm_in = pair_mask

    active_cache = GLOBAL_TORCH_SLAB_CACHE if cache is None else cache
    sub_params = [
        p
        for sub in (blk.tri_mul_out, blk.tri_mul_in, blk.tri_att_start, blk.tri_att_end, blk.mlp_pair)
        for p in sub.parameters()
    ]
    entry = active_cache.get_or_build(
        blk,
        sub_params,
        device=z_in.device,
        arch_id=eff_arch,
        precision_policy="bf16_ref" if z_in.device.type == "cpu" else "bf16",
        model_kind=int(ModelKind.AF3),
        op_flags=eff_spec.op_flags,
        builder=lambda: pack_pairformer_slab(
            _extract_hf_block_tensors(blk),
            device=z_in.device,
            model_kind=int(ModelKind.AF3),
            op_flags=eff_spec.op_flags,
            n_blocks=1,
            c_z=eff_spec.c_z,
            c_z_mid=eff_spec.c_z_mid,
            c_s=0,
            c_m=0,
            h_tri=eff_spec.h_tri,
            d_tri=eff_spec.d_tri,
            h_s=0,
            d_s=0,
            h_m=0,
            d_m=0,
            trans_factor=eff_spec.trans_factor,
            eps_norm=eff_spec.eps_norm,
            norm_has_offset=eff_spec.norm_has_offset,
            arch_id=eff_arch,
            attn_mask_bias=-1e9,
        ),
    )
    ws = _get_workspace(z_in.device)
    z_out, _ = torch.ops.ariax_formers.pair_only_fwd(
        z_in,
        pm_in,
        entry.slab,
        ws,
        int(ModelKind.AF3),
        eff_spec.op_flags,
        1,
        eff_spec.c_z_mid,
        eff_spec.h_tri,
        eff_spec.d_tri,
        eff_spec.pair_trans_hidden,
        eff_spec.eps_norm,
        eff_spec.norm_has_offset,
        False,
    )
    _stat_inc("pair_stack_calls")
    record_dispatch("hf_esmfold", "pair_only_fwd", z_in.device.type)
    return z_out if z_out.dtype == orig_dtype else z_out.to(dtype=orig_dtype)


def _clone_output_tree(obj: Any, _memo: dict[int, Any] | None = None) -> Any:
    """Recursively clone every ``torch.Tensor`` leaf so graph replays cannot alias caller outputs."""
    import torch

    if _memo is None:
        _memo = {}
    if isinstance(obj, torch.Tensor):
        oid = id(obj)
        if oid not in _memo:
            _memo[oid] = obj.clone()
        return _memo[oid]
    t = type(obj)
    if t is dict:
        return {k: _clone_output_tree(v, _memo) for k, v in obj.items()}
    if t is list:
        return [_clone_output_tree(v, _memo) for v in obj]
    if t is tuple:
        return tuple(_clone_output_tree(v, _memo) for v in obj)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        return t(*(_clone_output_tree(v, _memo) for v in obj))
    if isinstance(obj, dict):
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            field_vals = {
                f.name: _clone_output_tree(getattr(obj, f.name), _memo)
                for f in dataclasses.fields(obj)
                if f.init
            }
            try:
                cloned = t(**field_vals)
            except TypeError:
                cloned = copy.copy(obj)
            for f in dataclasses.fields(obj):
                if not f.init:
                    object.__setattr__(cloned, f.name, _clone_output_tree(getattr(obj, f.name), _memo))
            for k, v in list(obj.items()):
                cloned[k] = _clone_output_tree(v, _memo)
            return cloned
        cloned = copy.copy(obj)
        for k, v in list(obj.items()):
            cloned[k] = _clone_output_tree(v, _memo)
        return cloned
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        cloned = copy.copy(obj)
        for f in dataclasses.fields(obj):
            object.__setattr__(cloned, f.name, _clone_output_tree(getattr(obj, f.name), _memo))
        return cloned
    return obj


def _opt_input_sig(t: Any) -> tuple[Any, ...]:
    import torch

    if t is None:
        return ("none",)
    if isinstance(t, torch.Tensor):
        return ("tensor", tuple(int(d) for d in t.shape), str(t.dtype), str(t.device))
    return ("other", type(t).__name__)


def build_pair_mask_zero_item(mask: Any, seq_len: int, device: Any, dtype: Any) -> Any:
    """Build 2D ``pair_mask`` purely on-device with zero ``.item()`` host syncs."""
    import torch

    _stat_inc("zero_item_mask_builds")
    if mask is None:
        return torch.ones((1, seq_len, seq_len), device=device, dtype=dtype)
    m = mask.to(device=device, dtype=dtype)
    if m.ndim == 3:
        return m
    if m.ndim == 1:
        m = m.unsqueeze(0)
    return m[:, :, None] * m[:, None, :]


def build_residx_zero_item(residx: Any, batch_size: int, seq_len: int, device: Any) -> Any:
    """Normalize residue indices purely on-device with zero ``.item()`` host syncs."""
    import torch

    if residx is None:
        return torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    return residx.to(device=device, dtype=torch.long)


def _patch_block(blk: Any, *, cache: Any | None = None, precision_mode: str = "exact") -> PatchResult:
    import torch
    from ariax_formers.torch.build import detect_cuda_arch_id

    if blk in _ORIGINAL_INST_FORWARDS:
        if is_instance_method_patched(blk, "forward", owner_plugin="hf_esmfold"):
            if not promote_autopth_instance(blk, "hf_esmfold", unpatch_fn=_unpatch_block):
                return PatchResult("hf_esmfold", active=True, reason="already_patched", patched_symbols=(f"{type(blk).__name__}.forward",))
        else:
            _ORIGINAL_INST_FORWARDS.pop(blk, None)
            _ORIGINAL_SUB_FORWARDS.pop(blk, None)
    spec = detect_hf_esmfold_block(blk)
    if spec is None:
        return PatchResult("hf_esmfold", active=False, reason="block_signature_mismatch")

    # Store non-retaining capture tokens so WeakKeyDictionary never pins blk or submodules.
    _ORIGINAL_INST_FORWARDS[blk] = _capture_orig_forward(blk)
    _ORIGINAL_SUB_FORWARDS[blk] = {
        "tri_mul_out": _capture_orig_forward(blk.tri_mul_out),
        "tri_mul_in": _capture_orig_forward(blk.tri_mul_in),
        "tri_att_start": _capture_orig_forward(blk.tri_att_start),
        "tri_att_end": _capture_orig_forward(blk.tri_att_end),
        "mlp_pair": _capture_orig_forward(blk.mlp_pair),
    }
    blk_id = id(blk)
    blk_ref = weakref.ref(blk)

    def _make_tm_out_hook(orig_attr: Any) -> Any:
        def _tm_out_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
            if _get_active_block_map().get(blk_id, False):
                blk_live = blk_ref()
                z = args[0] if len(args) > 0 else kwargs.get("z")
                mask = args[1] if len(args) > 1 else kwargs.get("mask")
                if blk_live is not None and isinstance(z, torch.Tensor):
                    if mask is not None and (mask.ndim == 3 or mask.ndim == z.ndim - 1):
                        pm = mask.to(device=z.device, dtype=z.dtype)
                    else:
                        pm = build_pair_mask_zero_item(mask, int(z.shape[-2]), z.device, z.dtype)
                    try:
                        z_final = run_esmfold_pair_stack(
                            blk_live, z, pm, spec=spec, cache=cache, precision_mode=precision_mode
                        )
                        return z_final - z
                    except (RuntimeError, NotImplementedError, ValueError, TypeError):
                        # Clear active flag immediately so subsequent sub-hooks in this block run stock too.
                        _get_active_block_map().pop(blk_id, None)
                        record_decline("hf_esmfold", "pair_only_fwd", "native_op_error")
            return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

        return _tm_out_hook

    def _make_zero_hook(orig_attr: Any) -> Any:
        def _zero_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
            if _get_active_block_map().get(blk_id, False):
                z = args[0] if len(args) > 0 else kwargs.get("z")
                if isinstance(z, torch.Tensor):
                    return torch.zeros_like(z)
            return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

        return _zero_hook

    def _make_mlp_hook(orig_attr: Any) -> Any:
        def _mlp_pair_hook(self: Any, *args: Any, **kwargs: Any) -> Any:
            if _get_active_block_map().get(blk_id, False):
                z = args[0] if len(args) > 0 else kwargs.get("x", kwargs.get("z"))
                if isinstance(z, torch.Tensor):
                    return z if spec.mlp_is_residual else torch.zeros_like(z)
            return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

        return _mlp_pair_hook

    def _make_blk_fwd(orig_attr: Any) -> Any:
        bind_fn, wants_self = _bind_target_for_contract(orig_attr)

        def _blk_fwd(self: Any, *args: Any, **kwargs: Any) -> Any:
            bound_vals, _bind_reason = _bind_contract_or_varargs(
                bind_fn,
                self if wants_self else None,
                args,
                kwargs,
                contract=_HF_BLOCK_CONTRACT,
            )
            if bound_vals is None:
                record_decline("hf_esmfold", "block", "contract_mismatch")
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            sequence_state = bound_vals.get("sequence_state")
            pairwise_state = bound_vals.get("pairwise_state")
            mask = bound_vals.get("mask")
            can_acc, _ = _can_accelerate_module(self, sequence_state, pairwise_state, mask)
            if not can_acc or not isinstance(pairwise_state, torch.Tensor):
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            if pairwise_state.device.type == "cuda":
                if detect_cuda_arch_id(pairwise_state.device) is None:
                    record_decline("hf_esmfold", "block", "unsupported_cuda_arch")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                try:
                    min_l = int(os.environ.get("AFM_HF_ESMFOLD_MIN_L", "0"))
                except ValueError:
                    min_l = 288
                if pairwise_state.ndim >= 3 and int(pairwise_state.shape[-2]) < min_l:
                    record_decline("hf_esmfold", "block", "below_min_seq_len")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if pairwise_state.dtype == torch.float16:
                    record_decline("hf_esmfold", "block", "unsupported_dtype_float16")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if pairwise_state.dtype == torch.float32 and precision_mode == "exact":
                    record_decline("hf_esmfold", "block", "fp32_exact_mode")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                if pairwise_state.dtype not in (torch.bfloat16, torch.float32):
                    record_decline("hf_esmfold", "block", f"unsupported_dtype_{pairwise_state.dtype}")
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            if mask is not None and (mask.ndim == 3 or mask.ndim == pairwise_state.ndim - 1):
                pm = mask.to(device=pairwise_state.device, dtype=pairwise_state.dtype)
            else:
                pm = build_pair_mask_zero_item(mask, int(pairwise_state.shape[-2]), pairwise_state.device, pairwise_state.dtype)
            if not _supported_batch_and_masks(pairwise_state, pair_mask=pm):
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

            if is_verify_declined("hf_esmfold", "pair_only_fwd", self):
                record_decline("hf_esmfold", "pair_only_fwd", "verify_mismatch_cached")
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            active_map = _get_active_block_map()
            active_map[blk_id] = True
            try:
                cand_out = _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            finally:
                active_map.pop(blk_id, None)
            return maybe_verify_output(
                "hf_esmfold",
                "pair_only_fwd",
                self,
                lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs),
                cand_out,
            )

        return _blk_fwd

    patch_instance_method(blk.tri_mul_out, "forward", _make_tm_out_hook, owner_plugin="hf_esmfold")
    patch_instance_method(blk.tri_mul_in, "forward", _make_zero_hook, owner_plugin="hf_esmfold")
    patch_instance_method(blk.tri_att_start, "forward", _make_zero_hook, owner_plugin="hf_esmfold")
    patch_instance_method(blk.tri_att_end, "forward", _make_zero_hook, owner_plugin="hf_esmfold")
    patch_instance_method(blk.mlp_pair, "forward", _make_mlp_hook, owner_plugin="hf_esmfold")
    patch_instance_method(blk, "forward", _make_blk_fwd, owner_plugin="hf_esmfold")
    return PatchResult("hf_esmfold", active=True, reason="patched_block", patched_symbols=(f"{type(blk).__name__}.forward",))


def _unpatch_block(blk: Any) -> None:
    orig_blk = _ORIGINAL_INST_FORWARDS.pop(blk, None)
    orig_subs = _ORIGINAL_SUB_FORWARDS.pop(blk, None)
    restored_blk = unpatch_instance_method(blk, "forward", "hf_esmfold")
    if (
        not restored_blk
        and orig_blk is not None
        and not is_instance_method_patched(blk, "forward")
        and can_fallback_restore_forward(blk, "hf_esmfold")
    ):
        _restore_orig_forward(blk, orig_blk)
    for sub_name in ("tri_mul_out", "tri_mul_in", "tri_att_start", "tri_att_end", "mlp_pair"):
        sub = getattr(blk, sub_name, None)
        if sub is None:
            continue
        restored_sub = unpatch_instance_method(sub, "forward", "hf_esmfold")
        if (
            not restored_sub
            and orig_subs is not None
            and sub_name in orig_subs
            and not is_instance_method_patched(sub, "forward")
            and can_fallback_restore_forward(sub, "hf_esmfold")
        ):
            _restore_orig_forward(sub, orig_subs[sub_name])
    try:
        from ariax_formers.torch.weight_cache import GLOBAL_TORCH_SLAB_CACHE

        GLOBAL_TORCH_SLAB_CACHE.invalidate(blk)
    except ImportError:
        pass


def patch_module(
    mod: Any,
    *,
    strict: bool = False,
    cache: Any | None = None,
    enable_cudagraph: bool = True,
    precision_mode: str = "exact",
) -> PatchResult:
    """Patch an ``EsmForProteinFolding``, ``EsmFoldingTrunk``, or single block instance."""
    import torch

    # Support top-level EsmForProteinFolding wrapper via `.trunk`.
    trunk = getattr(mod, "trunk", None)
    if trunk is not None and detect_hf_esmfold_trunk(trunk) is not None:
        return patch_module(
            trunk,
            strict=strict,
            cache=cache,
            enable_cudagraph=enable_cudagraph,
            precision_mode=precision_mode,
        )

    if mod in _ORIGINAL_INST_FORWARDS:
        if is_instance_method_patched(mod, "forward", owner_plugin="hf_esmfold"):
            if not promote_autopth_instance(
                mod,
                "hf_esmfold",
                auto_instances=_AUTO_PATCHED_INSTANCES,
                lock=_ESM2_CACHE_LOCK,
                unpatch_fn=unpatch_module,
            ):
                return PatchResult(
                    "hf_esmfold",
                    active=True,
                    reason="already_patched",
                    patched_symbols=(f"{type(mod).__name__}.forward",),
                )
        else:
            _ORIGINAL_INST_FORWARDS.pop(mod, None)

    trunk_spec = detect_hf_esmfold_trunk(mod)
    if trunk_spec is None:
        blk_res = _patch_block(mod, cache=cache, precision_mode=precision_mode)
        if blk_res.active:
            return blk_res
        if strict:
            raise ValueError(f"Module {type(mod).__name__} does not match HF ESMFold v1 trunk or block")
        return PatchResult("hf_esmfold", active=False, reason="structural_signature_mismatch")

    patched_syms: list[str] = []
    for blk in mod.blocks:
        res = _patch_block(blk, cache=cache, precision_mode=precision_mode)
        if res.active:
            patched_syms.extend(res.patched_symbols)

    _ORIGINAL_INST_FORWARDS[mod] = _capture_orig_forward(mod)

    def _make_trunk_wrapper(orig_attr: Any) -> Any:
        bind_fn, wants_self = _bind_target_for_contract(orig_attr)

        def _trunk_weight_generation(inst: Any) -> tuple[Any, ...] | None:
            from ariax_formers.torch.weight_cache import _module_weight_epoch, _safe_version

            epoch = _module_weight_epoch(inst)
            params_fn = getattr(inst, "parameters", None)
            if not callable(params_fn):
                return (epoch, ())
            vers: list[tuple[int, int]] = []
            for p in params_fn():
                is_inf, ver = _safe_version(p)
                if is_inf or ver is None:
                    return None
                vers.append((int(p.data_ptr()), int(ver)))
            return (epoch, tuple(vers))

        def _run_static_recycle_step(
            inst: Any,
            seq_feats: Any,
            pair_feats: Any,
            true_aa: Any,
            residx: Any,
            mask: Any,
            no_recycles: int | None,
        ) -> Any:
            # Unblocker #1: static recycle loop with zero `.item()` branching.
            _stat_inc("static_recycle_loops")
            b = int(seq_feats.shape[0])
            seq_len = int(seq_feats.shape[1])
            clean_residx = build_residx_zero_item(residx, b, seq_len, seq_feats.device)
            clean_mask = (
                torch.ones((b, seq_len), device=seq_feats.device, dtype=seq_feats.dtype)
                if mask is None
                else mask.to(device=seq_feats.device, dtype=seq_feats.dtype)
            )
            # Match upstream modeling_esmfold.py: pass None when caller omitted no_recycles
            # so upstream runs config.max_recycles passes (NOT max_recycles + 1).
            pass_val = None if no_recycles is None else int(no_recycles)
            return _call_orig_unbound_or_attr(
                orig_attr,
                inst,
                (seq_feats, pair_feats, true_aa, clean_residx, clean_mask),
                {"no_recycles": pass_val},
            )

        def _wrapped_trunk_fwd(self: Any, *args: Any, **kwargs: Any) -> Any:
            _stat_inc("trunk_calls")
            bound_vals, _bind_reason = _bind_contract_or_varargs(
                bind_fn,
                self if wants_self else None,
                args,
                kwargs,
                contract=_HF_TRUNK_CONTRACT,
            )
            if bound_vals is None:
                record_decline("hf_esmfold", "trunk", "contract_mismatch")
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            seq_feats = bound_vals.get("seq_feats")
            pair_feats = bound_vals.get("pair_feats")
            true_aa = bound_vals.get("true_aa")
            residx = bound_vals.get("residx")
            mask = bound_vals.get("mask")
            no_recycles = bound_vals.get("no_recycles")

            can_acc, _ = _can_accelerate_module(self, seq_feats, pair_feats, mask)
            if not can_acc or not isinstance(seq_feats, torch.Tensor) or not isinstance(pair_feats, torch.Tensor):
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
            if is_verify_declined("hf_esmfold", "trunk", self):
                record_decline("hf_esmfold", "trunk", "verify_mismatch_cached")
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

            # Match upstream transformers/models/esm/modeling_esmfold.py verbatim:
            #   if no_recycles is None: no_recycles = self.config.max_recycles  -> max_recycles passes
            #   else: no_recycles += 1                                          -> k + 1 passes
            if no_recycles is None:
                cfg = getattr(self, "config", None)
                cfg_rec = getattr(cfg, "max_recycles", None)
                if not (isinstance(cfg_rec, int) and not isinstance(cfg_rec, bool) and cfg_rec >= 0):
                    return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)
                n_passes = int(cfg_rec)
                pass_recycles: int | None = None
            elif isinstance(no_recycles, int) and not isinstance(no_recycles, bool) and no_recycles >= 0:
                n_passes = int(no_recycles) + 1
                pass_recycles = int(no_recycles)
            else:
                return _call_orig_unbound_or_attr(orig_attr, self, args, kwargs)

            b = int(seq_feats.shape[0])
            seq_len = int(seq_feats.shape[1])
            weight_gen = _trunk_weight_generation(self)
            key = (
                b,
                seq_len,
                tuple(int(d) for d in seq_feats.shape),
                str(seq_feats.dtype),
                str(seq_feats.device),
                tuple(int(d) for d in pair_feats.shape),
                str(pair_feats.dtype),
                str(pair_feats.device),
                n_passes,
                _opt_input_sig(mask),
                _opt_input_sig(residx),
                _opt_input_sig(true_aa),
                weight_gen,
            )
            with _ESM2_CACHE_LOCK:
                graph_cache = _TRUNK_GRAPH_CACHES.get(self)
                if graph_cache is None:
                    graph_cache = OrderedDict()
                    _TRUNK_GRAPH_CACHES[self] = graph_cache
                runner_lock = _TRUNK_GRAPH_LOCKS.get(self)
                if runner_lock is None:
                    runner_lock = threading.RLock()
                    _TRUNK_GRAPH_LOCKS[self] = runner_lock

            if (
                not enable_cudagraph
                or weight_gen is None
                or not seq_feats.is_cuda
                or not pair_feats.is_cuda
                or not torch.cuda.is_available()
                or pair_feats.device != seq_feats.device
                or any(
                    (t is not None and (not isinstance(t, torch.Tensor) or t.device != seq_feats.device))
                    for t in (mask, residx, true_aa)
                )
            ):
                with _ESM2_CACHE_LOCK:
                    if enable_cudagraph and weight_gen is not None and key in graph_cache:
                        graph_cache.move_to_end(key)
                        _stat_inc("graph_hits")
                    elif weight_gen is not None:
                        graph_cache[key] = {"cpu_fallback": True}
                        graph_cache.move_to_end(key)
                        while len(graph_cache) > _MAX_TRUNK_GRAPHS_PER_MOD:
                            graph_cache.popitem(last=False)
                        _stat_inc("graph_captures")
                cand_out = _run_static_recycle_step(self, seq_feats, pair_feats, true_aa, residx, mask, pass_recycles)
                return maybe_verify_output(
                    "hf_esmfold",
                    "trunk",
                    self,
                    lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs),
                    cand_out,
                    gen_key=weight_gen,
                )

            with runner_lock:
                with _ESM2_CACHE_LOCK:
                    cached = graph_cache.get(key)
                    if cached is not None and ("graph" in cached or cached.get("graph_failed")):
                        graph_cache.move_to_end(key)
                if cached is not None and cached.get("graph_failed"):
                    failed_verify_cand = _run_static_recycle_step(self, seq_feats, pair_feats, true_aa, residx, mask, pass_recycles)
                    cached_mode = "failed"
                elif cached is not None and "graph" in cached:
                    cached["seq_feats"].copy_(seq_feats)
                    cached["pair_feats"].copy_(pair_feats)
                    if cached["true_aa"] is not None:
                        if true_aa is not None:
                            cached["true_aa"].copy_(true_aa)
                        else:
                            cached["true_aa"].zero_()
                    if cached["residx"] is not None:
                        if residx is not None:
                            cached["residx"].copy_(residx)
                        else:
                            cached["residx"].copy_(build_residx_zero_item(None, b, seq_len, seq_feats.device))
                    if cached["mask"] is not None:
                        if mask is not None:
                            cached["mask"].copy_(mask)
                        else:
                            cached["mask"].fill_(1)
                    cached["graph"].replay()
                    _stat_inc("graph_hits")
                    return _clone_output_tree(cached["out"])
                else:
                    cached_mode = "miss"
                    failed_verify_cand = None

                if cached_mode == "miss":
                    warmup_out: Any = None
                    side_stream: Any = None
                    cur_stream: Any = None
                    try:
                        s_buf = seq_feats.detach().clone().contiguous()
                        p_buf = pair_feats.detach().clone().contiguous()
                        aa_buf = true_aa.detach().clone().contiguous() if isinstance(true_aa, torch.Tensor) else None
                        r_buf = build_residx_zero_item(residx, b, seq_len, seq_feats.device).clone().contiguous()
                        m_buf = (
                            mask.detach().clone().contiguous()
                            if isinstance(mask, torch.Tensor)
                            else torch.ones((b, seq_len), device=seq_feats.device, dtype=seq_feats.dtype)
                        )
                        cur_stream = torch.cuda.current_stream(seq_feats.device)
                        side_stream = torch.cuda.Stream(device=seq_feats.device)
                        side_stream.wait_stream(cur_stream)
                        with torch.cuda.stream(side_stream):
                            warmup_out = _run_static_recycle_step(self, s_buf, p_buf, aa_buf, r_buf, m_buf, pass_recycles)
                        cur_stream.wait_stream(side_stream)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=side_stream):
                            out_buf = _run_static_recycle_step(self, s_buf, p_buf, aa_buf, r_buf, m_buf, pass_recycles)
                        cur_stream.wait_stream(side_stream)
                        graph.replay()
                        with _ESM2_CACHE_LOCK:
                            graph_cache[key] = {
                                "graph": graph,
                                "stream": side_stream,
                                "seq_feats": s_buf,
                                "pair_feats": p_buf,
                                "true_aa": aa_buf,
                                "residx": r_buf,
                                "mask": m_buf,
                                "out": out_buf,
                            }
                            graph_cache.move_to_end(key)
                            while len(graph_cache) > _MAX_TRUNK_GRAPHS_PER_MOD:
                                graph_cache.popitem(last=False)
                        _stat_inc("graph_captures")
                        failed_verify_cand = _clone_output_tree(out_buf)
                    except Exception:
                        # Negative-cache this shape key so capture is never retried, and reuse
                        # warmup_out directly instead of running all 48*N blocks a second time!
                        if cur_stream is not None and side_stream is not None:
                            try:
                                cur_stream.wait_stream(side_stream)
                            except Exception:
                                pass
                        with _ESM2_CACHE_LOCK:
                            graph_cache[key] = {"graph_failed": True}
                            graph_cache.move_to_end(key)
                            while len(graph_cache) > _MAX_TRUNK_GRAPHS_PER_MOD:
                                graph_cache.popitem(last=False)
                        failed_verify_cand = (
                            warmup_out
                            if warmup_out is not None
                            else _run_static_recycle_step(self, seq_feats, pair_feats, true_aa, residx, mask, pass_recycles)
                        )
            return maybe_verify_output(
                "hf_esmfold",
                "trunk",
                self,
                lambda: _call_orig_unbound_or_attr(orig_attr, self, args, kwargs),
                failed_verify_cand,
                gen_key=weight_gen,
            )

        return _wrapped_trunk_fwd

    patch_instance_method(mod, "forward", _make_trunk_wrapper, owner_plugin="hf_esmfold")
    patched_syms.append(f"{type(mod).__name__}.forward")
    return PatchResult(
        "hf_esmfold",
        active=True,
        reason="patched_trunk",
        patched_symbols=tuple(patched_syms),
    )


# ---------------------------------------------------------------------------
# HuggingFace ESM2 (facebook/esm2_t36_3B_UR50D, esm2_t33_650M, ...) adapter
# ---------------------------------------------------------------------------

_ESM2_HEAD_DIM = 64


@dataclass(frozen=True)
class Esm2EncoderSpec:
    """Detected structural signature for a HuggingFace ``EsmEncoder``."""

    n_layers: int
    d_model: int
    n_heads: int
    head_dim: int
    ff_hidden: int
    ln_eps: float
    rope_base: float
    has_emb_layer_norm_after: bool
    emb_layer_norm_before: bool
    position_embedding_type: str
    hidden_act: str
    native_compatible: bool


def _resolve_hf_esm2_encoder(model_or_encoder: Any) -> Any | None:
    import torch.nn as nn

    if not isinstance(model_or_encoder, nn.Module):
        return None
    if isinstance(getattr(model_or_encoder, "layer", None), nn.ModuleList):
        return model_or_encoder
    enc = getattr(model_or_encoder, "encoder", None)
    if isinstance(enc, nn.Module) and isinstance(getattr(enc, "layer", None), nn.ModuleList):
        return enc
    esm_sub = getattr(model_or_encoder, "esm", None)
    if isinstance(esm_sub, nn.Module):
        enc2 = getattr(esm_sub, "encoder", None)
        if isinstance(enc2, nn.Module) and isinstance(getattr(enc2, "layer", None), nn.ModuleList):
            return enc2
    return None


def _is_hf_esm2_layer(blk: Any) -> bool:
    import torch.nn as nn

    if not isinstance(blk, nn.Module):
        return False
    attn = getattr(blk, "attention", None)
    if not isinstance(attn, nn.Module):
        return False
    self_attn = getattr(attn, "self", None)
    attn_out = getattr(attn, "output", None)
    attn_ln = getattr(attn, "LayerNorm", None)
    ffn_ln = getattr(blk, "LayerNorm", None)
    inter = getattr(blk, "intermediate", None)
    out = getattr(blk, "output", None)
    if not all(isinstance(m, nn.Module) for m in (self_attn, attn_out, attn_ln, ffn_ln, inter, out)):
        return False
    # Reject ESMC / QK-LN blocks.
    if getattr(self_attn, "q_ln", None) is not None or getattr(self_attn, "k_ln", None) is not None:
        return False
    required_lins = (
        getattr(self_attn, "query", None),
        getattr(self_attn, "key", None),
        getattr(self_attn, "value", None),
        getattr(attn_out, "dense", None),
        getattr(inter, "dense", None),
        getattr(out, "dense", None),
    )
    if not all(isinstance(m, nn.Linear) for m in required_lins):
        return False
    return isinstance(getattr(attn_ln, "weight", None), nn.Parameter) and isinstance(
        getattr(ffn_ln, "weight", None), nn.Parameter
    )


def detect_hf_esm2_encoder(model_or_encoder: Any) -> Esm2EncoderSpec | None:
    """Strictly match a HuggingFace ``EsmModel`` / ``EsmForMaskedLM`` / ``EsmEncoder``."""
    import torch.nn as nn

    encoder = _resolve_hf_esm2_encoder(model_or_encoder)
    if encoder is None:
        return None
    layers = encoder.layer
    if len(layers) == 0 or not all(_is_hf_esm2_layer(blk) for blk in layers):
        return None

    blk0 = layers[0]
    d_model = int(blk0.attention.self.query.out_features)
    ff_hidden = int(blk0.intermediate.dense.out_features)
    cfg = getattr(model_or_encoder, "config", None) or getattr(encoder, "config", None)
    n_heads_raw = getattr(blk0.attention.self, "num_attention_heads", None)
    if n_heads_raw is None and cfg is not None:
        n_heads_raw = getattr(cfg, "num_attention_heads", None)
    n_heads = int(n_heads_raw) if n_heads_raw is not None else (d_model // _ESM2_HEAD_DIM if d_model % _ESM2_HEAD_DIM == 0 else 0)
    if n_heads <= 0 or (d_model % n_heads) != 0:
        return None
    head_dim = d_model // n_heads
    attn_hd = getattr(blk0.attention.self, "attention_head_size", None)
    if attn_hd is not None and int(attn_hd) != head_dim:
        return None

    ln_eps = float(getattr(blk0.attention.LayerNorm, "eps", getattr(cfg, "layer_norm_eps", 1e-5) if cfg is not None else 1e-5))
    rot = getattr(blk0.attention.self, "rotary_embeddings", None)
    rope_base = float(getattr(rot, "base", 10000.0))
    emb_ln_before = bool(getattr(cfg, "emb_layer_norm_before", False)) if cfg is not None else False
    pos_type = str(getattr(cfg, "position_embedding_type", "rotary")) if cfg is not None else "rotary"
    hidden_act = str(getattr(cfg, "hidden_act", "gelu")) if cfg is not None else "gelu"
    after_ln = getattr(encoder, "emb_layer_norm_after", None)
    has_after_ln = isinstance(after_ln, nn.Module) and hasattr(after_ln, "weight")

    # Verify uniform layer shapes across all blocks.
    for blk in layers[1:]:
        if (
            int(blk.attention.self.query.out_features) != d_model
            or int(blk.intermediate.dense.out_features) != ff_hidden
            or int(blk.output.dense.out_features) != d_model
        ):
            return None

    native_ok = (
        head_dim == _ESM2_HEAD_DIM
        and d_model >= _ESM2_HEAD_DIM
        and (d_model % _ESM2_HEAD_DIM) == 0
        and ff_hidden > 0
        and (ff_hidden % 16) == 0
        and not emb_ln_before
        and pos_type == "rotary"
        and hidden_act == "gelu"
    )
    return Esm2EncoderSpec(
        n_layers=len(layers),
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
        ff_hidden=ff_hidden,
        ln_eps=ln_eps,
        rope_base=rope_base,
        has_emb_layer_norm_after=has_after_ln,
        emb_layer_norm_before=emb_ln_before,
        position_embedding_type=pos_type,
        hidden_act=hidden_act,
        native_compatible=native_ok,
    )


def _cat_opt_bias(q_lin: Any, k_lin: Any, v_lin: Any) -> Any | None:
    import torch

    biases = (q_lin.bias, k_lin.bias, v_lin.bias)
    if all(b is None for b in biases):
        return None
    parts = []
    for lin in (q_lin, k_lin, v_lin):
        if lin.bias is not None:
            parts.append(lin.bias.detach().to(dtype=torch.float32))
        else:
            parts.append(torch.zeros((int(lin.out_features),), dtype=torch.float32, device=lin.weight.device))
    return torch.cat(parts, dim=0)


def _align256(n: int) -> int:
    return (int(n) + 255) & ~255


def _alloc_field(cur: int, nbytes: int) -> tuple[int, int]:
    if nbytes == 0:
        return 0, cur
    cur = _align256(cur)
    off = cur
    cur = _align256(cur + int(nbytes))
    return off, cur


def _compute_esmc_bf16_block_offsets(
    d_model: int,
    ff_hidden: int,
    *,
    attn_ln_has_bias: bool = True,
    ffn_ln_has_bias: bool = True,
    act_is_gelu: bool = True,
    no_qk_ln: bool = True,
    has_proj_bias: bool = True,
) -> dict[str, int]:
    """Exact mirror of ``esmc_engine.cpp:esmc_compute_block_offsets`` for BF16 slabs."""
    d = int(d_model)
    ff = int(ff_hidden)
    ff_in = ff if act_is_gelu else (2 * ff)
    cur = 0
    out: dict[str, int] = {}
    out["attn_ln_w"], cur = _alloc_field(cur, d * 4)
    out["attn_ln_b"], cur = _alloc_field(cur, d * 4 if attn_ln_has_bias else 0)
    out["w_qkv"], cur = _alloc_field(cur, 3 * d * d * 2)
    out["w_qkv_scale"], cur = _alloc_field(cur, 0)
    out["q_ln_w"], cur = _alloc_field(cur, 0 if no_qk_ln else d * 4)
    out["k_ln_w"], cur = _alloc_field(cur, 0 if no_qk_ln else d * 4)
    out["w_o"], cur = _alloc_field(cur, d * d * 2)
    out["w_o_scale"], cur = _alloc_field(cur, 0)
    out["ffn_ln_w"], cur = _alloc_field(cur, d * 4)
    out["ffn_ln_b"], cur = _alloc_field(cur, d * 4 if ffn_ln_has_bias else 0)
    out["w_12"], cur = _alloc_field(cur, ff_in * d * 2)
    out["w_12_scale"], cur = _alloc_field(cur, 0)
    out["w_3"], cur = _alloc_field(cur, d * ff * 2)
    out["w_3_scale"], cur = _alloc_field(cur, 0)
    out["b_qkv"], cur = _alloc_field(cur, 3 * d * 4 if has_proj_bias else 0)
    out["b_o"], cur = _alloc_field(cur, d * 4 if has_proj_bias else 0)
    out["b_up"], cur = _alloc_field(cur, ff_in * 4 if has_proj_bias else 0)
    out["b_down"], cur = _alloc_field(cur, d * 4 if has_proj_bias else 0)
    out["block_stride_bytes"] = _align256(cur)
    out["data_offset"] = 256
    return out


def _alloc_aligned_u8(nbytes: int, device: Any) -> Any:
    import torch

    if nbytes <= 0:
        return torch.empty((0,), dtype=torch.uint8, device=device)
    buf = torch.empty((int(nbytes),), dtype=torch.uint8, device=device)
    if int(buf.data_ptr()) % 256 == 0:
        return buf
    padded = torch.empty((int(nbytes) + 256,), dtype=torch.uint8, device=device)
    rem = int(padded.data_ptr()) % 256
    off = 0 if rem == 0 else 256 - rem
    return padded.narrow(0, off, int(nbytes))


def _resolve_esm2_flags_and_budget(
    op_flags: int,
    vram_budget_bytes: int,
    device: Any,
) -> tuple[int, int]:
    """Enable ``EsmcFlag.TAPE_AUTO`` by default with a safe VRAM budget."""
    import torch
    from ariax_formers.torch.ops import ESM2_OP_FLAGS, EsmcFlag
    from ariax_formers.torch.weight_cache import is_in_graph_capture

    tape_mask = int(EsmcFlag.TAPE_AUTO) | int(EsmcFlag.TAPE_RESIDENT)
    raw_flags = int(op_flags)
    want_resident = bool(raw_flags & int(EsmcFlag.TAPE_RESIDENT))
    base_flags = (raw_flags | int(ESM2_OP_FLAGS)) & ~tape_mask
    if want_resident:
        return base_flags | int(EsmcFlag.TAPE_RESIDENT), 0
    explicit_budget = int(vram_budget_bytes)
    if explicit_budget > 0:
        return base_flags | int(EsmcFlag.TAPE_AUTO), explicit_budget
    env_raw = os.environ.get("AFM_ESMC_VRAM_BUDGET_MB", "").strip()
    if env_raw:
        try:
            env_mb = int(env_raw)
        except ValueError:
            env_mb = -1
        if env_mb == 0:
            return base_flags, 0
        if env_mb > 0:
            return base_flags | int(EsmcFlag.TAPE_AUTO), env_mb << 20
    dev = torch.device(device)
    dev_key = str(dev)
    budget = 3 << 30
    if dev.type == "cuda" and torch.cuda.is_available():
        with _ESM2_CACHE_LOCK:
            cached_b = _ESM2_VRAM_BUDGET_CACHE.get(dev_key)
        if cached_b is not None:
            budget = cached_b
        elif not is_in_graph_capture():
            try:
                free_b, _total_b = torch.cuda.mem_get_info(dev)
                budget = max(1, min(4 << 30, int(free_b * 0.30)))
                with _ESM2_CACHE_LOCK:
                    _ESM2_VRAM_BUDGET_CACHE[dev_key] = budget
            except Exception:
                budget = 3 << 30
    return base_flags | int(EsmcFlag.TAPE_AUTO), budget


def _extract_one_hf_esm2_layer(
    blk: Any,
    spec: Esm2EncoderSpec,
    *,
    device: Any | None = None,
    cast_for_native: bool = False,
) -> dict[str, Any]:
    """Extract a single HF ESM2 layer dict (used for streaming 1-layer-at-a-time packing)."""
    import torch

    q_lin = blk.attention.self.query
    k_lin = blk.attention.self.key
    v_lin = blk.attention.self.value
    o_lin = blk.attention.output.dense
    up_lin = blk.intermediate.dense
    dn_lin = blk.output.dense
    a_ln = blk.attention.LayerNorm
    f_ln = blk.LayerNorm
    tgt_dev = device if device is not None else a_ln.weight.device
    w_qkv = torch.cat((q_lin.weight.detach(), k_lin.weight.detach(), v_lin.weight.detach()), dim=0)
    w_o = o_lin.weight.detach()
    w_12 = up_lin.weight.detach()
    w_3 = dn_lin.weight.detach()
    if cast_for_native:
        w_qkv = w_qkv.to(device=tgt_dev, dtype=torch.bfloat16)
        w_o = w_o.to(device=tgt_dev, dtype=torch.bfloat16)
        w_12 = w_12.to(device=tgt_dev, dtype=torch.bfloat16)
        w_3 = w_3.to(device=tgt_dev, dtype=torch.bfloat16)
    b_qkv = _cat_opt_bias(q_lin, k_lin, v_lin)
    entry: dict[str, Any] = {
        "attn_ln_w": a_ln.weight.detach().to(device=tgt_dev, dtype=torch.float32).contiguous(),
        "attn_ln_b": (
            a_ln.bias.detach().to(device=tgt_dev, dtype=torch.float32).contiguous()
            if a_ln.bias is not None
            else torch.zeros((spec.d_model,), dtype=torch.float32, device=tgt_dev)
        ),
        "w_qkv": w_qkv.contiguous(),
        "b_qkv": None if b_qkv is None else b_qkv.to(device=tgt_dev, dtype=torch.float32).contiguous(),
        "w_o": w_o.contiguous(),
        "b_o": None if o_lin.bias is None else o_lin.bias.detach().to(device=tgt_dev, dtype=torch.float32).contiguous(),
        "ffn_ln_w": f_ln.weight.detach().to(device=tgt_dev, dtype=torch.float32).contiguous(),
        "ffn_ln_b": (
            f_ln.bias.detach().to(device=tgt_dev, dtype=torch.float32).contiguous()
            if f_ln.bias is not None
            else torch.zeros((spec.d_model,), dtype=torch.float32, device=tgt_dev)
        ),
        "w_12": w_12.contiguous(),
        "b_up": None if up_lin.bias is None else up_lin.bias.detach().to(device=tgt_dev, dtype=torch.float32).contiguous(),
        "w_3": w_3.contiguous(),
        "b_down": None if dn_lin.bias is None else dn_lin.bias.detach().to(device=tgt_dev, dtype=torch.float32).contiguous(),
    }
    return entry


@dataclass
class _Esm2SlabParamEntry:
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
class _Esm2SlabBacking:
    slab: Any
    storage_ptr: int
    entries: list[_Esm2SlabParamEntry]


def _iter_esm2_linear_weights(encoder: Any) -> list[tuple[int, str, Any]]:
    out: list[tuple[int, str, Any]] = []
    for i, blk in enumerate(encoder.layer):
        out.append((i, "q", blk.attention.self.query.weight))
        out.append((i, "k", blk.attention.self.key.weight))
        out.append((i, "v", blk.attention.self.value.weight))
        out.append((i, "o", blk.attention.output.dense.weight))
        out.append((i, "up", blk.intermediate.dense.weight))
        out.append((i, "dn", blk.output.dense.weight))
    return out


def _rematerialize_esm2_slab_backing(encoder: Any) -> int:
    """Restore standalone tensor storage for any parameter backed by the packed slab."""
    import torch
    from ariax_formers.torch.weight_cache import _safe_version

    backing = getattr(encoder, "_afm_esm2_slab_backing", None)
    if backing is None:
        return 0
    if hasattr(encoder, "_afm_esm2_slab_backing"):
        delattr(encoder, "_afm_esm2_slab_backing")
    with _ESM2_CACHE_LOCK:
        _ESM2_FAST_PLANS.pop(encoder, None)
    slab_storage_ptr = int(backing.storage_ptr)
    restored = 0
    with torch.inference_mode(False), torch.no_grad():
        for entry in backing.entries:
            p = entry.param_ref()
            if p is None:
                entry.mutated = True
                continue
            try:
                cur_storage = int(p.untyped_storage().data_ptr())
            except Exception:
                continue
            if cur_storage == slab_storage_ptr:
                is_inf, cur_ver = _safe_version(p)
                if is_inf or cur_ver is None or int(cur_ver) != entry.view_ver:
                    entry.mutated = True
                cur_req = bool(p.requires_grad)
                cloned = p.detach().clone()
                p.data = cloned
                if p.requires_grad != cur_req:
                    p.requires_grad_(cur_req)
                if not entry.mutated:
                    entry.rematerialized = True
                restored += 1
    return restored


def _get_esm2_slab_version_guard() -> Any:
    """Return a cached zero-VRAM autograd guard catching aliased slab mutations."""
    _ensure_torch_helpers()
    global _ESM2_SLAB_VERSION_GUARD_SINGLETON
    if _ESM2_SLAB_VERSION_GUARD_SINGLETON is not None:
        return _ESM2_SLAB_VERSION_GUARD_SINGLETON
    import torch

    class _Esm2SlabVersionGuard(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x_out: Any,
            watched: tuple[tuple[_Esm2SlabParamEntry, Any, int], ...],
        ) -> Any:
            ctx.watched = watched
            return x_out.view_as(x_out)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> tuple[Any, None]:
            for entry, p, saved_ver in ctx.watched:
                if entry.mutated:
                    raise RuntimeError(
                        "one of the variables needed for gradient computation has been "
                        "modified by an inplace operation: ESM2 shared-slab parameter "
                        "was mutated before rematerialization"
                    )
                if entry.rematerialized:
                    continue
                is_inf, cur_ver = _wc_safe_version(p)
                if is_inf or cur_ver is None or int(cur_ver) != saved_ver:
                    raise RuntimeError(
                        "one of the variables needed for gradient computation has been "
                        "modified by an inplace operation: ESM2 shared-slab parameter "
                        f"version changed (expected {saved_ver}, got {cur_ver})"
                    )
            return grad_out, None

    _ESM2_SLAB_VERSION_GUARD_SINGLETON = _Esm2SlabVersionGuard
    return _Esm2SlabVersionGuard


def _clear_esm2_fast_plan(encoder: Any) -> None:
    with _ESM2_CACHE_LOCK:
        _ESM2_FAST_PLANS.pop(encoder, None)


def _resolve_esm2_owner_dict(mod: Any, key: str, val: Any) -> tuple[dict[str, Any], str] | None:
    md = getattr(mod, "__dict__", None)
    if not isinstance(md, dict):
        return None
    pd = md.get("_parameters")
    if isinstance(pd, dict):
        if val is None:
            if key in pd:
                return pd, key
        elif pd.get(key) is val:
            return pd, key
    if val is not None and md.get(key) is val:
        return md, key
    if val is None and key in md and md[key] is None:
        return md, key
    return None


def _resolve_esm2_child_dict(parent: Any, key: str, child: Any) -> tuple[dict[str, Any], str, Any] | None:
    md = getattr(parent, "__dict__", None)
    if not isinstance(md, dict):
        return None
    mods = md.get("_modules")
    if isinstance(mods, dict) and mods.get(key) is child:
        return mods, key, child
    if md.get(key) is child:
        return md, key, child
    return None


def _build_esm2_fast_plan(
    enc: Any,
    slab: Any,
    ws: Any,
    eff_flags: int,
    eff_budget: int,
    env_budget_raw: str,
    dev: Any,
) -> _Esm2FastPlan | None:
    _ensure_torch_helpers()
    flat_checks: list[tuple[Any, str, Any, int, int, Any, Any]] = []
    none_checks: list[tuple[Any, str]] = []
    child_checks: list[tuple[dict[str, Any], str, Any]] = []
    seen_ids: set[int] = set()
    layer_list = getattr(enc, "layer", None)
    if layer_list is None:
        return None
    try:
        blocks_tuple = tuple(layer_list)
    except TypeError:
        return None
    for blk in blocks_tuple:
        attn = blk.attention
        attn_self = attn.self
        attn_out = attn.output
        inter = blk.intermediate
        out_mod = blk.output
        for parent, key, child in (
            (blk, "attention", attn),
            (attn, "LayerNorm", attn.LayerNorm),
            (attn, "self", attn_self),
            (attn_self, "query", attn_self.query),
            (attn_self, "key", attn_self.key),
            (attn_self, "value", attn_self.value),
            (attn, "output", attn_out),
            (attn_out, "dense", attn_out.dense),
            (blk, "LayerNorm", blk.LayerNorm),
            (blk, "intermediate", inter),
            (inter, "dense", inter.dense),
            (blk, "output", out_mod),
            (out_mod, "dense", out_mod.dense),
        ):
            resolved = _resolve_esm2_child_dict(parent, key, child)
            if resolved is None:
                return None
            child_checks.append(resolved)
        mods_and_attrs = (
            (attn.LayerNorm, "weight"),
            (attn.LayerNorm, "bias"),
            (attn_self.query, "weight"),
            (attn_self.query, "bias"),
            (attn_self.key, "weight"),
            (attn_self.key, "bias"),
            (attn_self.value, "weight"),
            (attn_self.value, "bias"),
            (attn_out.dense, "weight"),
            (attn_out.dense, "bias"),
            (blk.LayerNorm, "weight"),
            (blk.LayerNorm, "bias"),
            (inter.dense, "weight"),
            (inter.dense, "bias"),
            (out_mod.dense, "weight"),
            (out_mod.dense, "bias"),
        )
        for mod, key in mods_and_attrs:
            p = getattr(mod, key, None)
            owner = _resolve_esm2_owner_dict(mod, key, p)
            if owner is None:
                return None
            if p is None:
                none_checks.append(owner)
                continue
            is_inf, ver = _wc_safe_version(p)
            if is_inf or ver is None or not p.is_contiguous():
                return None
            seen_ids.add(id(p))
            flat_checks.append(
                (owner[0], owner[1], p, int(ver), int(p.data_ptr()), p.dtype, p.shape)
            )
    extra_params = tuple(p for p in enc.parameters() if id(p) not in seen_ids)
    backing = getattr(enc, "_afm_esm2_slab_backing", None)
    watched_list: list[tuple[Any, Any, int]] = []
    if backing is not None:
        for entry in backing.entries:
            if entry.mutated:
                return None
            p = entry.param_ref()
            if p is None:
                entry.mutated = True
                return None
            is_inf, ver = _wc_safe_version(p)
            if is_inf or ver is None:
                entry.mutated = True
                return None
            if int(ver) != entry.view_ver:
                entry.mutated = True
                return None
            watched_list.append((entry, p, entry.view_ver))
    is_decoder = bool(getattr(getattr(enc, "config", None), "is_decoder", False))
    after_ln = getattr(enc, "emb_layer_norm_after", None)
    return _Esm2FastPlan(
        dev=dev,
        env_budget_raw=env_budget_raw,
        epoch=_wc_module_weight_epoch(enc),
        block_list=layer_list,
        blocks_tuple=blocks_tuple,
        after_ln=after_ln,
        slab=slab,
        ws=ws,
        eff_flags=eff_flags,
        eff_budget=eff_budget,
        is_decoder=is_decoder,
        flat_checks=tuple(flat_checks),
        none_checks=tuple(none_checks),
        child_checks=tuple(child_checks),
        extra_params=extra_params,
        backing=backing,
        watched_slab_params=tuple(watched_list),
    )


def _esm2_fast_plan_valid(
    plan: _Esm2FastPlan, enc: Any, dev: Any, grad_on: bool
) -> bool:
    enc_d = enc.__dict__
    if (
        plan.dev != dev
        or enc_d.get("_afm_weight_epoch", 0) != plan.epoch
        or os.environ.get("AFM_ESMC_VRAM_BUDGET_MB", "") != plan.env_budget_raw
        or enc_d.get("_afm_esm2_slab_backing") is not plan.backing
        or not enc_d.get("_afm_esm2_slab_cache")
    ):
        return False
    mods = enc_d.get("_modules")
    if isinstance(mods, dict):
        bl = mods.get("layer")
        al = mods.get("emb_layer_norm_after") if "emb_layer_norm_after" in mods else enc_d.get("emb_layer_norm_after")
    else:
        bl = getattr(enc, "layer", None)
        al = getattr(enc, "emb_layer_norm_after", None)
    if bl is not plan.block_list or tuple(bl) != plan.blocks_tuple or al is not plan.after_ln:
        return False
    for md, k, obj in plan.child_checks:
        if md.get(k) is not obj:
            return False
    if grad_on:
        for ep in plan.extra_params:
            if ep.requires_grad:
                return False
    try:
        if grad_on:
            for d, k, p, v, ptr, dt, sh in plan.flat_checks:
                if (
                    d.get(k) is not p
                    or p._version != v
                    or p.data_ptr() != ptr
                    or p.dtype is not dt
                    or p.requires_grad
                    or p.shape != sh
                    or not p.is_contiguous()
                ):
                    return False
        else:
            for d, k, p, v, ptr, dt, sh in plan.flat_checks:
                if (
                    d.get(k) is not p
                    or p._version != v
                    or p.data_ptr() != ptr
                    or p.dtype is not dt
                    or p.shape != sh
                    or not p.is_contiguous()
                ):
                    return False
        for d, k in plan.none_checks:
            if d.get(k) is not None:
                return False
    except RuntimeError:
        return False
    return True


def _make_esm2_pre_load_state_dict_hook(encoder: Any) -> Any:
    """Return a weakref-safe ``load_state_dict`` pre-hook that detaches slab views before copy."""
    enc_ref = weakref.ref(encoder)

    def _esm2_pre_load_state_dict(*_args: Any, **_kwargs: Any) -> None:
        enc = enc_ref()
        if enc is None:
            return
        _clear_esm2_fast_plan(enc)
        _rematerialize_esm2_slab_backing(enc)
        sc = getattr(enc, "_afm_esm2_slab_cache", None)
        if isinstance(sc, dict):
            with _ESM2_CACHE_LOCK:
                sc.clear()

    return _esm2_pre_load_state_dict


def _bind_esm2_slab_views(
    encoder: Any,
    slab: Any,
    spec: Esm2EncoderSpec,
    *,
    root_model: Any | None = None,
) -> bool:
    """Rebind frozen BF16 ESM2 linear weights to exact zero-copy views inside *slab*.

    Checks exact BF16 dtype, device match, 256B alignment, non-inference,
    non-``requires_grad``, and strict non-tied storage uniqueness across the
    encoder (and optional *root_model*). Leaves parameters untouched on any
    mismatch.
    """
    import torch
    from ariax_formers.torch.weight_cache import _safe_version

    if not isinstance(slab, torch.Tensor) or slab.dtype != torch.uint8:
        return False
    if int(slab.data_ptr()) % 256 != 0:
        return False
    offs = _compute_esmc_bf16_block_offsets(
        spec.d_model,
        spec.ff_hidden,
        attn_ln_has_bias=True,
        ffn_ln_has_bias=True,
        act_is_gelu=True,
        no_qk_ln=True,
        has_proj_bias=True,
    )
    need_bytes = offs["data_offset"] + spec.n_layers * offs["block_stride_bytes"]
    if int(slab.numel()) < need_bytes:
        return False

    cands = _iter_esm2_linear_weights(encoder)
    if not cands:
        return False
    cand_ids = {id(p) for _, _, p in cands}
    seen_storage: set[int] = set()
    d = int(spec.d_model)
    ff = int(spec.ff_hidden)
    expected_shapes = {
        "q": (d, d),
        "k": (d, d),
        "v": (d, d),
        "o": (d, d),
        "up": (ff, d),
        "dn": (d, ff),
    }
    for _li, tag, p in cands:
        if (
            not isinstance(p, torch.Tensor)
            or p.requires_grad
            or p.dtype != torch.bfloat16
            or p.device != slab.device
            or p.is_inference()
            or tuple(p.shape) != expected_shapes[tag]
            or not p.is_contiguous()
        ):
            return False
        s_ptr = int(p.untyped_storage().data_ptr())
        if s_ptr in seen_storage:
            return False
        seen_storage.add(s_ptr)

    # Ensure no other parameter in encoder or root_model shares storage with any rebound weight.
    check_root = root_model if root_model is not None else encoder
    for p in check_root.parameters():
        if id(p) in cand_ids:
            continue
        try:
            if int(p.untyped_storage().data_ptr()) in seen_storage:
                return False
        except Exception:
            continue

    # Prepare all zero-copy views atomically before mutating any .data pointer.
    planned: list[tuple[Any, Any, tuple[int, ...], tuple[int, ...], bool]] = []
    qkv_bytes = 3 * d * d * 2
    wo_bytes = d * d * 2
    w12_bytes = ff * d * 2
    w3_bytes = d * ff * 2
    with torch.inference_mode(False), torch.no_grad():
        for i, blk in enumerate(encoder.layer):
            base = offs["data_offset"] + i * offs["block_stride_bytes"]
            qkv_v = slab.narrow(0, base + offs["w_qkv"], qkv_bytes).view(torch.bfloat16).view(3 * d, d)
            wo_v = slab.narrow(0, base + offs["w_o"], wo_bytes).view(torch.bfloat16).view(d, d)
            w12_v = slab.narrow(0, base + offs["w_12"], w12_bytes).view(torch.bfloat16).view(ff, d)
            w3_v = slab.narrow(0, base + offs["w_3"], w3_bytes).view(torch.bfloat16).view(d, ff)
            pairs = (
                (blk.attention.self.query.weight, qkv_v.narrow(0, 0, d)),
                (blk.attention.self.key.weight, qkv_v.narrow(0, d, d)),
                (blk.attention.self.value.weight, qkv_v.narrow(0, 2 * d, d)),
                (blk.attention.output.dense.weight, wo_v),
                (blk.intermediate.dense.weight, w12_v),
                (blk.output.dense.weight, w3_v),
            )
            for p, v in pairs:
                assert v.is_contiguous() and tuple(v.shape) == tuple(p.shape)
                planned.append((p, v, tuple(int(s) for s in p.shape), tuple(int(s) for s in p.stride()), bool(p.requires_grad)))

        entries: list[_Esm2SlabParamEntry] = []
        for p, v, orig_shape, orig_stride, orig_req in planned:
            p.data = v
            _is_inf, ver = _safe_version(p)
            entries.append(
                _Esm2SlabParamEntry(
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
    encoder._afm_esm2_slab_backing = _Esm2SlabBacking(  # type: ignore[attr-defined]
        slab=slab,
        storage_ptr=int(slab.untyped_storage().data_ptr()),
        entries=entries,
    )
    return True


def _pack_esm2_slab_streaming(
    encoder: Any,
    spec: Esm2EncoderSpec,
    device: Any,
    *,
    fp8_weight_mode: int,
    op_flags: int,
    vram_budget_bytes: int,
) -> Any:
    """Stream 1 layer at a time into a 256B-aligned CUDA slab (eliminates 1.35 GiB QKV peak)."""
    import torch
    from ariax_formers.torch.build import detect_cuda_arch_id, load_torch_ext
    from ariax_formers.torch.ops import EsmcSeqIdKind, pack_esmc_slab
    from ariax_formers.torch.weight_cache import _ensure_non_inference_slab

    dev = torch.device(device)
    if dev.type == "cuda":
        ext = load_torch_ext(allow_build=True)
        pack_v2_fn = getattr(ext, "afm_torch_esmc_pack_slab_v2", None) if ext is not None else None
        if ext is not None and pack_v2_fn is not None and int(ext.afm_torch_has_cuda()) == 1:
            arch_raw = detect_cuda_arch_id(dev)
            if arch_raw is None:
                raise RuntimeError(f"Unsupported CUDA architecture on device {dev}")
            eff_arch = int(arch_raw)
            sz = ext.afm_torch_esmc_query_sizes(
                spec.n_layers,
                int(spec.d_model),
                int(spec.n_heads),
                int(spec.ff_hidden),
                1,
                8,
                int(fp8_weight_mode),
                int(EsmcSeqIdKind.NONE),
                False,
                False,
                1.0,
                float(spec.rope_base),
                float(spec.ln_eps),
                True,
                True,
                False,
                False,
                eff_arch,
                int(op_flags),
                int(vram_budget_bytes),
            )
            with torch.inference_mode(False), torch.no_grad():
                slab = _alloc_aligned_u8(int(sz["slab_bytes"]), dev)
                for idx, blk in enumerate(encoder.layer):
                    ld = _extract_one_hf_esm2_layer(blk, spec, device=dev, cast_for_native=True)
                    pack_v2_fn(
                        [ld],
                        slab,
                        idx,
                        spec.n_layers,
                        int(spec.d_model),
                        int(spec.n_heads),
                        int(spec.ff_hidden),
                        int(fp8_weight_mode),
                        1.0,
                        float(spec.rope_base),
                        float(spec.ln_eps),
                        True,
                        True,
                        eff_arch,
                        int(op_flags),
                        int(vram_budget_bytes),
                    )
                    del ld
                return _ensure_non_inference_slab(slab)

    with torch.inference_mode(False), torch.no_grad():
        layers = extract_hf_esm2_weights(encoder)
        slab = pack_esmc_slab(
            layers,
            device=dev,
            d_model=spec.d_model,
            n_heads=spec.n_heads,
            ff_hidden=spec.ff_hidden,
            fp8_weight_mode=int(fp8_weight_mode),
            residue_scaling_factor=1.0,
            rope_base=spec.rope_base,
            ln_eps=spec.ln_eps,
            attn_ln_has_bias=True,
            ffn_ln_has_bias=True,
            op_flags=int(op_flags),
            vram_budget_bytes=int(vram_budget_bytes),
        )
        return _ensure_non_inference_slab(slab)


def extract_hf_esm2_weights(encoder: Any) -> list[dict[str, Any]]:
    """Extract real HuggingFace ESM2 layer dicts for ``pack_esmc_slab`` / ``AfmEsmcLayerRawV2``.

    Accepts ``EsmForMaskedLM``, ``EsmModel``, or ``EsmEncoder`` directly and preserves
    exact parameter mapping:
      - ``attention.LayerNorm.{weight,bias}`` -> ``attn_ln_{w,b}``
      - ``attention.self.{query,key,value}.{weight,bias}`` -> ``w_qkv``, ``b_qkv``
      - ``attention.output.dense.{weight,bias}`` -> ``w_o``, ``b_o``
      - ``LayerNorm.{weight,bias}`` -> ``ffn_ln_{w,b}``
      - ``intermediate.dense.{weight,bias}`` -> ``w_12``, ``b_up``
      - ``output.dense.{weight,bias}`` -> ``w_3``, ``b_down``
    """
    import torch

    enc = _resolve_hf_esm2_encoder(encoder)
    if enc is None:
        raise ValueError(f"Expected HF EsmForMaskedLM/EsmModel/EsmEncoder, got {type(encoder).__name__}")
    spec = detect_hf_esm2_encoder(enc)
    if spec is None:
        raise ValueError(f"Module {type(enc).__name__} does not match HF ESM2 encoder layout")

    out: list[dict[str, Any]] = []
    with torch.inference_mode(False), torch.no_grad():
        for blk in enc.layer:
            out.append(_extract_one_hf_esm2_layer(blk, spec))
    return out


def _is_empty_head_mask(head_mask: Any) -> bool:
    """Return True when *head_mask* is ``None`` or a list/tuple of only ``None``s."""
    if head_mask is None:
        return True
    if isinstance(head_mask, (list, tuple)):
        return all(m is None for m in head_mask)
    return False


def _hf_esm2_mask_to_seq_id(
    attention_mask: Any,
    bsz: int,
    seq_len: int,
    device: Any,
    *,
    mask_cache: dict[Any, Any] | None = None,
) -> tuple[bool, Any]:
    """Check whether HF ESM2 *attention_mask* is strictly unmasked (exact native parity).

    HuggingFace ``EsmSelfAttention`` masks **keys only**, whereas the C-ABI
    ``sequence_id`` path performs symmetric query+key isolation. Therefore only
    unmasked inputs (``None``, all-1/all-True 2D ``[B, L]``, or all-0.0/all-True
    4D ``[B, 1, 1, L]``) are eligible for the native kernel; any masked or
    non-zero additive-bias position falls back cleanly to stock.

    When *mask_cache* is supplied outside CUDA graph capture, repeated calls with
    the exact same live tensor object (verified via ``weakref`` + ``_version`` +
    shape/stride/dtype/device) bypass ``.all().item()`` host synchronization.
    """
    import torch
    from ariax_formers.torch.weight_cache import _safe_version, is_in_graph_capture

    _ = device
    if attention_mask is None:
        return True, None
    if not isinstance(attention_mask, torch.Tensor):
        return False, None
    if attention_mask.requires_grad:
        return False, None
    in_capture = bool(attention_mask.is_cuda and is_in_graph_capture())
    if in_capture:
        return False, None

    cache_key: tuple[Any, ...] | None = None
    mask_ref: weakref.ReferenceType[Any] | None = None
    if mask_cache is not None:
        is_inf, ver = _safe_version(attention_mask)
        if not is_inf and ver is not None:
            cache_key = (
                int(attention_mask.data_ptr()),
                int(ver),
                tuple(int(s) for s in attention_mask.shape),
                tuple(int(s) for s in attention_mask.stride()),
                str(attention_mask.dtype),
                str(attention_mask.device),
            )
            with _ESM2_CACHE_LOCK:
                hit = mask_cache.get(cache_key)
                if hit is not None:
                    ref_obj, cached_ok = hit
                    if ref_obj() is attention_mask:
                        return bool(cached_ok), None
                    mask_cache.pop(cache_key, None)
            try:
                mask_ref = weakref.ref(attention_mask)
            except TypeError:
                mask_ref = None

    ok = False
    if attention_mask.ndim == 2 and tuple(attention_mask.shape) == (bsz, seq_len):
        if attention_mask.dtype == torch.bool:
            ok = bool(attention_mask.all().item())
        else:
            ok = bool((attention_mask == 1).all().item())
    elif attention_mask.ndim == 4 and tuple(attention_mask.shape) == (bsz, 1, 1, seq_len):
        m = attention_mask[:, 0, 0, :]
        if m.dtype == torch.bool:
            ok = bool(m.all().item())
        elif m.is_floating_point():
            ok = bool((m == 0).all().item())

    if mask_cache is not None and cache_key is not None and mask_ref is not None:
        with _ESM2_CACHE_LOCK:
            if len(mask_cache) >= 64:
                # Evict dead refs first, otherwise oldest entry.
                dead = [k for k, (r, _) in mask_cache.items() if r() is None]
                for dk in dead:
                    mask_cache.pop(dk, None)
                if len(mask_cache) >= 64:
                    mask_cache.pop(next(iter(mask_cache)), None)
            mask_cache[cache_key] = (mask_ref, ok)
    return ok, None


def _esm2_param_signature(encoder: Any) -> tuple[tuple[Any, ...], bool]:
    """Snapshot raw ESM2 layer parameter identities, versions, strides, dtypes, and weight epoch."""
    from ariax_formers.torch.weight_cache import _module_weight_epoch, _safe_version

    epoch = _module_weight_epoch(encoder)
    sig: list[Any] = []
    has_inf = False
    for blk in encoder.layer:
        for p in (
            blk.attention.LayerNorm.weight,
            blk.attention.LayerNorm.bias,
            blk.attention.self.query.weight,
            blk.attention.self.query.bias,
            blk.attention.self.key.weight,
            blk.attention.self.key.bias,
            blk.attention.self.value.weight,
            blk.attention.self.value.bias,
            blk.attention.output.dense.weight,
            blk.attention.output.dense.bias,
            blk.LayerNorm.weight,
            blk.LayerNorm.bias,
            blk.intermediate.dense.weight,
            blk.intermediate.dense.bias,
            blk.output.dense.weight,
            blk.output.dense.bias,
        ):
            if p is None:
                sig.append(None)
                continue
            is_inf, ver = _safe_version(p)
            if is_inf:
                has_inf = True
            sig.append(
                (
                    int(p.data_ptr()),
                    0 if (is_inf or ver is None) else int(ver),
                    int(epoch),
                    is_inf,
                    tuple(int(d) for d in p.shape),
                    tuple(int(s) for s in p.stride()),
                    str(p.dtype),
                )
            )
    return tuple(sig), has_inf


def _esm2_on_load_state_dict(mod: Any, _incompatible: Any) -> None:
    """Stateless ``load_state_dict`` post-hook restoring backing, bumping epoch & clearing slabs."""
    _clear_esm2_fast_plan(mod)
    _rematerialize_esm2_slab_backing(mod)
    from ariax_formers.torch.weight_cache import _bump_module_weight_epoch

    _bump_module_weight_epoch(mod)
    sc = getattr(mod, "_afm_esm2_slab_cache", None)
    if isinstance(sc, dict):
        with _ESM2_CACHE_LOCK:
            sc.clear()


def _wrap_esm2_encoder_output(last_hidden_state: Any, all_hidden_states: tuple[Any, ...] | None, return_dict: bool) -> Any:
    if not return_dict:
        if all_hidden_states is not None:
            return (last_hidden_state, all_hidden_states)
        return (last_hidden_state,)
    try:
        from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions

        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=last_hidden_state,
            hidden_states=all_hidden_states,
        )
    except (ImportError, ModuleNotFoundError):
        return _Esm2EncoderOutput(
            last_hidden_state=last_hidden_state,
            hidden_states=all_hidden_states,
        )


@dataclass
class _Esm2EncoderOutput:
    last_hidden_state: Any
    hidden_states: tuple[Any, ...] | None = None

    def __getitem__(self, idx: int) -> Any:
        if idx == 0:
            return self.last_hidden_state
        if idx == 1 and self.hidden_states is not None:
            return self.hidden_states
        raise IndexError(idx)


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


def accelerate_hf_esm2(
    model: Any,
    *,
    fp8_weight_mode: int = 0,
    op_flags: int = 0,
    vram_budget_bytes: int = 0,
    share_weight_slab: bool = False,
    strict: bool = False,
) -> PatchResult:
    """Wrap a HuggingFace ESM2 model/encoder to run via fused ``afm_esmc_*`` (NO_QK_LN + PROJ_BIAS + exact GELU).

    Supports ``facebook/esm2_t36_3B_UR50D`` (d=2560, H=40, head_dim=64) and
    ``facebook/esm2_t33_650M_UR50D`` (d=1280, H=20, head_dim=64) for both forward
    and frozen-weight ``dx_in`` backward. Enables ``EsmcFlag.TAPE_AUTO`` with a
    safe VRAM budget by default (``AFM_ESMC_VRAM_BUDGET_MB=0`` opts back to T0).
    When ``share_weight_slab=True`` on frozen BF16 CUDA encoders with non-tied
    weights, streams 1 layer at a time into the slab and rebinds layer Linear
    weights to exact zero-copy slab views (-5.27 GiB on ESM2-3B).
    """
    import torch
    from ariax_formers.plugins.boltzgen import _get_non_inference_workspace, _wraps_non_retaining

    if not native_trunk_enabled():
        return PatchResult("hf_esm2", active=False, reason="disabled_by_env")
    encoder = _resolve_hf_esm2_encoder(model)
    if encoder is None:
        if strict:
            raise ValueError(f"Module {type(model).__name__} has no HF EsmEncoder")
        return PatchResult("hf_esm2", active=False, reason="encoder_not_found")
    if encoder in _ORIGINAL_INST_FORWARDS:
        if is_instance_method_patched(encoder, "forward", owner_plugin="hf_esm2"):
            return PatchResult(
                "hf_esm2",
                active=True,
                reason="already_patched",
                patched_symbols=(f"{type(encoder).__name__}.forward",),
            )
        _ORIGINAL_INST_FORWARDS.pop(encoder, None)
    spec = detect_hf_esm2_encoder(model)
    if spec is None:
        if strict:
            raise ValueError(f"Encoder {type(encoder).__name__} does not match HF ESM2 layout")
        return PatchResult("hf_esm2", active=False, reason="structural_signature_mismatch")
    if not spec.native_compatible:
        if spec.emb_layer_norm_before:
            reason = "unsupported_emb_layer_norm_before"
        elif spec.position_embedding_type != "rotary":
            reason = f"unsupported_position_embedding_{spec.position_embedding_type}"
        elif spec.hidden_act != "gelu":
            reason = f"unsupported_hidden_act_{spec.hidden_act}"
        elif spec.head_dim != _ESM2_HEAD_DIM:
            reason = f"unsupported_head_dim_{spec.head_dim}"
        else:
            reason = "unsupported_geometry"
        if strict:
            raise ValueError(f"HF ESM2 encoder incompatible with fused D=64 kernel: {reason}")
        return PatchResult("hf_esm2", active=False, reason=reason)

    saved_fwd = _capture_orig_forward(encoder)
    _ORIGINAL_INST_FORWARDS[encoder] = saved_fwd
    if saved_fwd[0] == "bound_method":
        orig_unbound: Any = saved_fwd[1]
        orig_attr_fn: Any = None
        orig_wrap_target: Any = orig_unbound
    elif saved_fwd[0] == "attr":
        orig_unbound = None
        orig_attr_fn = saved_fwd[1]
        orig_wrap_target = orig_attr_fn
    else:
        orig_unbound = type(encoder).forward
        orig_attr_fn = None
        orig_wrap_target = orig_unbound

    _ensure_torch_helpers()
    encoder._afm_esm2_slab_cache = {}  # type: ignore[attr-defined]
    mask_cache: dict[Any, Any] = {}
    with _ESM2_CACHE_LOCK:
        _ESM2_MASK_CACHES[encoder] = mask_cache
    register_pre = getattr(encoder, "register_load_state_dict_pre_hook", None)
    if callable(register_pre) and encoder not in _ESM2_PRE_LOAD_HOOK_HANDLES:
        pre_handle = register_pre(_make_esm2_pre_load_state_dict_hook(encoder))
        if pre_handle is not None:
            _ESM2_PRE_LOAD_HOOK_HANDLES[encoder] = pre_handle
    register_post = getattr(encoder, "register_load_state_dict_post_hook", None)
    if callable(register_post) and encoder not in _ESM2_LOAD_HOOK_HANDLES:
        handle = register_post(_esm2_on_load_state_dict)
        if handle is not None:
            _ESM2_LOAD_HOOK_HANDLES[encoder] = handle

    root_ref = weakref.ref(model) if model is not encoder else None
    env_share_slab = os.environ.get("AFM_ESM2_SHARE_WEIGHT_SLAB", "").strip() == "1"
    use_share_slab = bool((share_weight_slab or env_share_slab) and int(fp8_weight_mode) == 0)

    def _get_slab(enc: Any, dev: torch.device) -> tuple[Any, int, int]:
        eff_flags, eff_budget = _resolve_esm2_flags_and_budget(op_flags, vram_budget_bytes, dev)
        tape_mask = int(_torch_ops.EsmcFlag.TAPE_AUTO) | int(_torch_ops.EsmcFlag.TAPE_RESIDENT)
        cfg_key = (str(dev), int(fp8_weight_mode), int(eff_flags) & ~tape_mask)
        param_sig, has_inf = _esm2_param_signature(enc)
        slab_cache = getattr(enc, "_afm_esm2_slab_cache", None)
        if not has_inf and isinstance(slab_cache, dict):
            with _ESM2_CACHE_LOCK:
                entry = slab_cache.get(cfg_key)
                if entry is not None and entry[0] == param_sig:
                    slab = entry[1]
                    if (
                        isinstance(slab, torch.Tensor)
                        and slab.dtype == torch.uint8
                        and slab.device == dev
                        and slab.numel() > 0
                    ):
                        return slab, eff_flags, eff_budget
        # Rematerialize before repacking so any mutated slab-backed view preserves
        # its new value and avoids src == dst D2D copy aliasing.
        _clear_esm2_fast_plan(enc)
        if getattr(enc, "_afm_esm2_slab_backing", None) is not None:
            _rematerialize_esm2_slab_backing(enc)
            param_sig, has_inf = _esm2_param_signature(enc)
        slab = _pack_esm2_slab_streaming(
            enc,
            spec,
            dev,
            fp8_weight_mode=int(fp8_weight_mode),
            op_flags=int(eff_flags) & ~tape_mask,
            vram_budget_bytes=0,
        )
        if use_share_slab and not has_inf and dev.type == "cuda":
            root_obj = None if root_ref is None else root_ref()
            if _bind_esm2_slab_views(enc, slab, spec, root_model=root_obj):
                # Re-snapshot signature AFTER rebinding .data to exact slab views.
                param_sig, has_inf = _esm2_param_signature(enc)
        if not has_inf and isinstance(slab_cache, dict):
            with _ESM2_CACHE_LOCK:
                slab_cache[cfg_key] = (param_sig, slab)
        return slab, eff_flags, eff_budget

    def _make_esm2_enc_wrapper(orig_attr: Any) -> Any:
        bind_fn, wants_self = _bind_target_for_contract(orig_attr)
        esm2_contract = CallContract(
            name="hf_esm2.encoder",
            accepted_params={
                "hidden_states": ("hidden_states", "x"),
                "attention_mask": ("attention_mask",),
                "head_mask": ("head_mask",),
                "encoder_hidden_states": ("encoder_hidden_states",),
                "encoder_attention_mask": ("encoder_attention_mask",),
                "past_key_values": ("past_key_values",),
                "use_cache": ("use_cache",),
                "output_attentions": ("output_attentions",),
                "output_hidden_states": ("output_hidden_states",),
                "return_dict": ("return_dict",),
            },
            noop_params={
                "position_embeddings": None,
                "cache_position": None,
                "is_causal": one_of(None, False),
                "num_items_in_batch": None,
                "output_router_logits": one_of(None, False),
                "tie_last_hidden_states": one_of(None, True),
            },
            allow_unknown_kwargs=False,
        )

        def _esm2_enc_fwd(self: Any, *raw_args: Any, **raw_kwargs: Any) -> Any:
            enc = self

            def _fallback_orig() -> Any:
                return _call_orig_unbound_or_attr(orig_attr, enc, raw_args, dict(raw_kwargs))

            bound = bind_strict(
                bind_fn,
                enc if wants_self else None,
                raw_args,
                raw_kwargs,
                contract=esm2_contract,
            )
            if bound is None:
                _record_esm2_fallback("contract_mismatch")
                record_decline("hf_esm2", "esm2_forward", "contract_mismatch")
                return _fallback_orig()

            hidden_states = bound.values.get("hidden_states")
            attention_mask = bound.values.get("attention_mask")
            head_mask = bound.values.get("head_mask")
            encoder_hidden_states = bound.values.get("encoder_hidden_states")
            encoder_attention_mask = bound.values.get("encoder_attention_mask")
            past_key_values = bound.values.get("past_key_values")
            use_cache = bound.values.get("use_cache")
            output_attentions = bool(bound.values.get("output_attentions", False))
            output_hidden_states = bool(bound.values.get("output_hidden_states", False))
            ret_dict_raw = bound.values.get("return_dict", True)
            return_dict = True if ret_dict_raw is None else bool(ret_dict_raw)

            grad_on = _autograd_active(torch)
            is_hs_tensor = isinstance(hidden_states, torch.Tensor)
            save_bwd = bool(is_hs_tensor and grad_on and hidden_states.requires_grad)
            norm_head_mask = None if (head_mask is None or _is_empty_head_mask(head_mask)) else head_mask

            if is_hs_tensor and hidden_states.device.type == "mps":
                is_decoder_m = bool(getattr(getattr(enc, "config", None), "is_decoder", False))
                mps_fb_reason = ""
                if not _mps_routing_active():
                    mps_fb_reason = "mps_unsupported"
                elif is_verify_declined("hf_esm2", "esm2_forward", enc):
                    mps_fb_reason = "verify_mismatch_cached"
                elif int(fp8_weight_mode) != 0:
                    mps_fb_reason = "mps_unsupported"
                elif hidden_states.ndim != 3:
                    mps_fb_reason = "bad_hidden_states"
                elif hidden_states.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    mps_fb_reason = f"unsupported_dtype_{hidden_states.dtype}"
                elif spec.head_dim not in (64, 128):
                    mps_fb_reason = "mps_unsupported"
                elif getattr(enc, "training", False):
                    mps_fb_reason = "training_mode"
                elif norm_head_mask is not None:
                    mps_fb_reason = "non_empty_head_mask"
                elif encoder_hidden_states is not None or encoder_attention_mask is not None:
                    mps_fb_reason = "cross_attention"
                elif past_key_values is not None:
                    mps_fb_reason = "past_key_values"
                elif bool(use_cache) and is_decoder_m:
                    mps_fb_reason = "decoder_use_cache"
                elif output_attentions:
                    mps_fb_reason = "output_attentions"
                elif output_hidden_states:
                    mps_fb_reason = "mps_unsupported"
                elif save_bwd or torch.is_grad_enabled() or (grad_on and any(p.requires_grad for p in enc.parameters())):
                    mps_fb_reason = "mps_unsupported"
                if mps_fb_reason:
                    _record_esm2_fallback(mps_fb_reason)
                    record_decline("hf_esm2", "esm2_forward", mps_fb_reason)
                    return _fallback_orig()
                bsz_m, seq_len_m, _ = hidden_states.shape
                mask_ok_m, seq_id_m = _hf_esm2_mask_to_seq_id(
                    attention_mask, int(bsz_m), int(seq_len_m), hidden_states.device, mask_cache=mask_cache
                )
                if not mask_ok_m:
                    _record_esm2_fallback("unsupported_attention_mask")
                    record_decline("hf_esm2", "esm2_forward", "unsupported_attention_mask")
                    return _fallback_orig()
                mps_res: Any = None
                try:
                    from ariax_formers.core import backends as afm_backends
                    from ariax_formers.core import env as afm_env
                    from ariax_formers.metal import _mps_dispatch

                    mps_opt_in = not afm_env.mps_explicitly_disabled() and (
                        afm_backends.configured_backend() == "metal"
                        or afm_env.mps_enabled()
                    )
                    ext_m = _mps_dispatch._get_ext(require=False, auto_build=mps_opt_in)
                    if ext_m is not None and hasattr(ext_m, "esmc_stack_fwd"):
                        layers_m = extract_hf_esm2_weights(enc)
                        if layers_m:
                            mps_res = _mps_dispatch.esmc_stack_fwd(
                                hidden_states.contiguous(),
                                layers_m,
                                n_heads=int(spec.n_heads),
                                head_dim=int(spec.head_dim),
                                seq_id_i32=seq_id_m,
                                norm_kind=_mps_dispatch.NORM_NONE,
                                rope_interleaved=False,
                                causal=False,
                                ffn_gelu=True,
                                rope_base=float(spec.rope_base),
                                eps=float(spec.ln_eps),
                                owner=enc,
                            )
                except Exception:
                    mps_res = None
                if mps_res is None:
                    _record_esm2_fallback("mps_unsupported")
                    record_decline("hf_esm2", "esm2_forward", "mps_unsupported")
                    return _fallback_orig()
                x_out_m, _ = mps_res
                out_dtype_m = hidden_states.dtype
                after_ln_m = getattr(enc, "emb_layer_norm_after", None)
                if spec.has_emb_layer_norm_after and after_ln_m is not None:
                    w_ln_m = getattr(after_ln_m, "weight", None)
                    x_for_ln_m = (
                        x_out_m
                        if (not isinstance(w_ln_m, torch.Tensor) or x_out_m.dtype == w_ln_m.dtype)
                        else x_out_m.to(dtype=w_ln_m.dtype)
                    )
                    last_h_raw_m = after_ln_m(x_for_ln_m)
                    last_h_m = last_h_raw_m if last_h_raw_m.dtype == out_dtype_m else last_h_raw_m.to(dtype=out_dtype_m)
                else:
                    last_h_m = x_out_m if x_out_m.dtype == out_dtype_m else x_out_m.to(dtype=out_dtype_m)
                cand_out_m = _wrap_esm2_encoder_output(last_h_m, None, bool(return_dict))
                out_m = maybe_verify_output("hf_esm2", "esm2_forward", enc, _fallback_orig, cand_out_m)
                if not is_verify_declined("hf_esm2", "esm2_forward", enc):
                    _stat_inc("esm2_native_calls")
                    record_dispatch("hf_esm2", "esm2_forward", "mps")
                return out_m

            with _ESM2_CACHE_LOCK:
                fast_plan: _Esm2FastPlan | None = _ESM2_FAST_PLANS.get(enc)
            fast_hit = (
                fast_plan is not None
                and is_hs_tensor
                and hidden_states.ndim == 3
                and hidden_states.dtype in (torch.bfloat16, torch.float32)
                and not enc.__dict__.get("training", False)
                and norm_head_mask is None
                and encoder_hidden_states is None
                and encoder_attention_mask is None
                and past_key_values is None
                and not (bool(use_cache) and fast_plan.is_decoder)
                and not output_attentions
                and not (output_hidden_states and save_bwd)
                and _esm2_fast_plan_valid(fast_plan, enc, hidden_states.device, grad_on)
            )
            if fast_hit and fast_plan is not None:
                if attention_mask is None:
                    mask_ok, seq_id = True, None
                else:
                    bsz, seq_len, _ = hidden_states.shape
                    mask_ok, seq_id = _hf_esm2_mask_to_seq_id(
                        attention_mask, int(bsz), int(seq_len), hidden_states.device, mask_cache=mask_cache
                    )
                if not mask_ok:
                    _record_esm2_fallback("unsupported_attention_mask")
                    return _fallback_orig()
                slab = fast_plan.slab
                eff_flags = fast_plan.eff_flags
                eff_budget = fast_plan.eff_budget
                ws = fast_plan.ws
                watched_slab_params = fast_plan.watched_slab_params if save_bwd else ()
                after_ln = fast_plan.after_ln
            else:
                is_decoder = bool(getattr(getattr(enc, "config", None), "is_decoder", False))
                fb_reason = ""
                if not is_hs_tensor or hidden_states.ndim != 3:
                    fb_reason = "bad_hidden_states"
                elif hidden_states.dtype not in (torch.bfloat16, torch.float32):
                    fb_reason = f"unsupported_dtype_{hidden_states.dtype}"
                elif getattr(enc, "training", False):
                    fb_reason = "training_mode"
                elif norm_head_mask is not None:
                    fb_reason = "non_empty_head_mask"
                elif encoder_hidden_states is not None or encoder_attention_mask is not None:
                    fb_reason = "cross_attention"
                elif past_key_values is not None:
                    fb_reason = "past_key_values"
                elif bool(use_cache) and is_decoder:
                    fb_reason = "decoder_use_cache"
                elif bool(output_attentions):
                    fb_reason = "output_attentions"
                elif bool(output_hidden_states) and save_bwd:
                    fb_reason = "output_hidden_states_with_grad"
                elif grad_on and any(p.requires_grad for p in enc.parameters()):
                    fb_reason = "trainable_weights"
                if fb_reason:
                    if fb_reason in ("training_mode", "trainable_weights") and getattr(enc, "_afm_esm2_slab_backing", None) is not None:
                        _clear_esm2_fast_plan(enc)
                        _rematerialize_esm2_slab_backing(enc)
                        sc = getattr(enc, "_afm_esm2_slab_cache", None)
                        if isinstance(sc, dict):
                            with _ESM2_CACHE_LOCK:
                                sc.clear()
                    _record_esm2_fallback(fb_reason)
                    return _fallback_orig()
                bsz, seq_len, _ = hidden_states.shape
                mask_ok, seq_id = _hf_esm2_mask_to_seq_id(
                    attention_mask, int(bsz), int(seq_len), hidden_states.device, mask_cache=mask_cache
                )
                if not mask_ok:
                    _record_esm2_fallback("unsupported_attention_mask")
                    return _fallback_orig()

                env_raw = os.environ.get("AFM_ESMC_VRAM_BUDGET_MB", "")
                try:
                    slab, eff_flags, eff_budget = _get_slab(enc, hidden_states.device)
                except (RuntimeError, NotImplementedError, ValueError, TypeError):
                    _record_esm2_fallback("slab_pack_failed")
                    record_decline("hf_esm2", "esm2_forward", "slab_pack_failed")
                    return _fallback_orig()
                ws = _get_non_inference_workspace(hidden_states.device)
                watched_slab_params = ()
                if save_bwd:
                    backing = getattr(enc, "_afm_esm2_slab_backing", None)
                    if backing is not None:
                        watched_list: list[tuple[Any, Any, int]] = []
                        for entry in backing.entries:
                            p = entry.param_ref()
                            if p is None:
                                entry.mutated = True
                                continue
                            is_inf, ver = _wc_safe_version(p)
                            if is_inf or ver is None:
                                entry.mutated = True
                                watched_list.append((entry, p, entry.view_ver))
                                continue
                            if int(ver) != entry.view_ver:
                                entry.mutated = True
                            watched_list.append((entry, p, int(ver)))
                        watched_slab_params = tuple(watched_list)
                if enc.__dict__.get("_afm_esm2_slab_cache"):
                    built_plan = _build_esm2_fast_plan(
                        enc, slab, ws, eff_flags, eff_budget, env_raw, hidden_states.device
                    )
                    with _ESM2_CACHE_LOCK:
                        if built_plan is not None:
                            _ESM2_FAST_PLANS[enc] = built_plan
                        else:
                            _ESM2_FAST_PLANS.pop(enc, None)
                after_ln = getattr(enc, "emb_layer_norm_after", None)

            out_fp32 = bool(hidden_states.dtype == torch.float32 or save_bwd)
            if is_verify_declined("hf_esm2", "esm2_forward", enc):
                _record_esm2_fallback("verify_mismatch_cached")
                record_decline("hf_esm2", "esm2_forward", "verify_mismatch_cached")
                return _fallback_orig()
            try:
                x_out, all_hid, _tape = _torch_ops.esm2_forward(
                    hidden_states.contiguous(),
                    slab,
                    ws,
                    n_layers=spec.n_layers,
                    n_heads=spec.n_heads,
                    ff_hidden=spec.ff_hidden,
                    sequence_id=seq_id,
                    fp8_weight_mode=int(fp8_weight_mode),
                    collect_all_hidden=bool(output_hidden_states),
                    save_for_bwd=save_bwd,
                    rope_base=spec.rope_base,
                    ln_eps=spec.ln_eps,
                    x_out_is_fp32=out_fp32,
                    op_flags=eff_flags,
                    vram_budget_bytes=eff_budget,
                )
            except (RuntimeError, NotImplementedError, ValueError, TypeError):
                _record_esm2_fallback("native_op_error")
                record_decline("hf_esm2", "esm2_forward", "native_op_error")
                return _fallback_orig()
            if save_bwd and watched_slab_params and x_out.requires_grad:
                x_out = _get_esm2_slab_version_guard().apply(x_out, watched_slab_params)
            if save_bwd and x_out.requires_grad:
                x_out.register_hook(_on_esm2_bwd_hook)
            out_dtype = hidden_states.dtype
            if spec.has_emb_layer_norm_after and after_ln is not None:
                w = getattr(after_ln, "weight", None)
                x_for_ln = (
                    x_out
                    if (not isinstance(w, torch.Tensor) or x_out.dtype == w.dtype)
                    else x_out.to(dtype=w.dtype)
                )
                last_h_raw = after_ln(x_for_ln)
                last_h = last_h_raw if last_h_raw.dtype == out_dtype else last_h_raw.to(dtype=out_dtype)
            else:
                last_h = x_out if x_out.dtype == out_dtype else x_out.to(dtype=out_dtype)
            hid_tuple: tuple[Any, ...] | None = None
            if output_hidden_states and isinstance(all_hid, torch.Tensor) and all_hid.ndim == 4:
                ah_cast = all_hid if all_hid.dtype == out_dtype else all_hid.to(dtype=out_dtype)
                hid_tuple = tuple(ah_cast[i] for i in range(spec.n_layers)) + (last_h,)
            cand_out = _wrap_esm2_encoder_output(last_h, hid_tuple, bool(return_dict))
            out = maybe_verify_output("hf_esm2", "esm2_forward", enc, _fallback_orig, cand_out)
            if not is_verify_declined("hf_esm2", "esm2_forward", enc):
                _stat_inc("esm2_native_calls")
                record_dispatch("hf_esm2", "esm2_forward", hidden_states.device.type)
            return out

        return _esm2_enc_fwd

    patch_instance_method(encoder, "forward", _make_esm2_enc_wrapper, owner_plugin="hf_esm2")
    return PatchResult(
        "hf_esm2",
        active=True,
        reason="patched_esm2_encoder",
        patched_symbols=(f"{type(encoder).__name__}.forward",),
    )


def unpatch_module(mod: Any) -> PatchResult:
    """Restore original ``forward`` on a patched HF ESMFold model, trunk, block, or ESM2 encoder."""
    trunk = getattr(mod, "trunk", None)
    if trunk is not None and trunk in _ORIGINAL_INST_FORWARDS:
        return unpatch_module(trunk)
    enc = _resolve_hf_esm2_encoder(mod)
    if enc is not None and enc in _ORIGINAL_INST_FORWARDS:
        orig_enc = _ORIGINAL_INST_FORWARDS.pop(enc, None)
        restored_enc = unpatch_instance_method(enc, "forward", "hf_esm2")
        if (
            not restored_enc
            and orig_enc is not None
            and not is_instance_method_patched(enc, "forward")
            and can_fallback_restore_forward(enc, "hf_esm2")
        ):
            _restore_orig_forward(enc, orig_enc)
        pre_handle = _ESM2_PRE_LOAD_HOOK_HANDLES.pop(enc, None)
        if pre_handle is not None:
            try:
                pre_handle.remove()
            except Exception:
                pass
        handle = _ESM2_LOAD_HOOK_HANDLES.pop(enc, None)
        if handle is not None:
            try:
                handle.remove()
            except Exception:
                pass
        _clear_esm2_fast_plan(enc)
        _rematerialize_esm2_slab_backing(enc)
        with _ESM2_CACHE_LOCK:
            _ESM2_MASK_CACHES.pop(enc, None)
        sc = getattr(enc, "_afm_esm2_slab_cache", None)
        if isinstance(sc, dict):
            with _ESM2_CACHE_LOCK:
                sc.clear()
        if hasattr(enc, "_afm_esm2_slab_cache"):
            delattr(enc, "_afm_esm2_slab_cache")
        return PatchResult("hf_esm2", active=False, reason="unpatched")

    orig = _ORIGINAL_INST_FORWARDS.pop(mod, None)
    with _ESM2_CACHE_LOCK:
        _AUTO_PATCHED_INSTANCES.discard(mod)
    restored = unpatch_instance_method(mod, "forward", "hf_esmfold")
    if orig is None and not restored:
        return PatchResult("hf_esmfold", active=False, reason="not_patched")
    fwd_still_patched = is_instance_method_patched(mod, "forward")
    if (
        not restored
        and orig is not None
        and not fwd_still_patched
        and can_fallback_restore_forward(mod, "hf_esmfold")
    ):
        _restore_orig_forward(mod, orig)
    if not restored and fwd_still_patched:
        return PatchResult("hf_esmfold", active=False, reason="owned_by_other_plugin")
    blocks = getattr(mod, "blocks", None)
    if blocks is not None:
        for blk in blocks:
            _unpatch_block(blk)
    else:
        _unpatch_block(mod)
    with _ESM2_CACHE_LOCK:
        _TRUNK_GRAPH_CACHES.pop(mod, None)
    return PatchResult("hf_esmfold", active=False, reason="unpatched")


class HFEsmFoldPlugin(UpstreamPlugin):
    """Reversible zero-patch plugin for HuggingFace ``EsmForProteinFolding``."""

    name = "hf_esmfold"
    trigger_modules = ("transformers.models.esm.modeling_esmfold",)

    def __init__(self) -> None:
        super().__init__()
        self._enable_cudagraph = True

    @guarded_plugin_patch
    def patch(self, *, strict: bool = False, enable_cudagraph: bool = True) -> PatchResult:
        eff_source = current_patch_source()
        already_active = self._active
        prev_source, upgrading_source, should_apply_config = begin_plugin_config_upgrade(
            self, eff_source=eff_source, already_active=already_active
        )
        prev_cg = self._enable_cudagraph
        if should_apply_config:
            self._enable_cudagraph = bool(enable_cudagraph)
        config_changed = already_active and should_apply_config and (
            self._enable_cudagraph != prev_cg
        )

        def _cleanup(inst: Any) -> None:
            _ORIGINAL_INST_FORWARDS.pop(inst, None)
            _ORIGINAL_SUB_FORWARDS.pop(inst, None)
            with _ESM2_CACHE_LOCK:
                _TRUNK_GRAPH_CACHES.pop(inst, None)

        def _finalize() -> None:
            finalize_plugin_provenance(
                self,
                eff_source=eff_source,
                prev_source=prev_source,
                upgrading_source=upgrading_source,
                config_changed=config_changed,
                refresh_fn=lambda **kw: refresh_lazy_plugin_instances(
                    self.name,
                    auto_instances=_AUTO_PATCHED_INSTANCES,
                    lock=_ESM2_CACHE_LOCK,
                    extra_registries=(_ORIGINAL_INST_FORWARDS,),
                    unpatch_fn=unpatch_module,
                    cleanup_autopth=_cleanup,
                    **kw,
                ),
                detail=f"enable_cudagraph={self._enable_cudagraph}",
            )

        if should_skip_candidate_module("transformers.models.esm.modeling_esmfold"):
            if not already_active:
                return PatchResult(self.name, active=False, reason="explicit_api")
            _finalize()
            return PatchResult(
                self.name,
                active=True,
                reason="patched" if (upgrading_source or config_changed) else "already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )

        try:
            mod = importlib.import_module("transformers.models.esm.modeling_esmfold")
        except (ImportError, ModuleNotFoundError):
            if already_active:
                _finalize()
                return PatchResult(
                    self.name,
                    active=True,
                    reason="patched" if (upgrading_source or config_changed) else "already_patched",
                    patched_symbols=tuple(self._patched_symbols),
                )
            reason = "transformers_esmfold_not_installed"
            if strict:
                raise RuntimeError(f"HF ESMFold plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)

        patched: list[str] = []
        saw_explicit_api = False
        trunk_cls = getattr(mod, "EsmFoldingTrunk", None)
        if isinstance(trunk_cls, type) and hasattr(trunk_cls, "forward"):
            if should_skip_candidate_module(
                "transformers.models.esm.modeling_esmfold", target_cls=trunk_cls
            ):
                saw_explicit_api = True
            else:
                cur_owner = PATCH_MANAGER.get_owner(trunk_cls, "forward")
                sym = "transformers.models.esm.modeling_esmfold.EsmFoldingTrunk.forward"
                if cur_owner is None or (cur_owner == self.name and sym not in self._patched_symbols):
                    def _make_trunk_cls_fwd(
                        orig: Any,
                        _cls_ref: weakref.ReferenceType[type] = weakref.ref(trunk_cls),
                    ) -> Any:
                        @functools.wraps(orig)
                        def _trunk_cls_fwd(inst: Any, *args: Any, **kwargs: Any) -> Any:
                            skip, cls_src = should_skip_lazy_autopatch(_cls_ref, inst)
                            if skip:
                                return orig(inst, *args, **kwargs)
                            if (
                                detect_hf_esmfold_trunk(inst) is not None
                                and not is_instance_method_patched(inst, "forward")
                            ):
                                with patch_source_scope(cls_src):
                                    res = patch_module(inst, enable_cudagraph=self._enable_cudagraph)
                                if res.active:
                                    with _ESM2_CACHE_LOCK:
                                        _AUTO_PATCHED_INSTANCES.add(inst)
                                    return inst.forward(*args, **kwargs)
                            return orig(inst, *args, **kwargs)

                        return _trunk_cls_fwd

                    PATCH_MANAGER.patch_attr_with(
                        trunk_cls,
                        "forward",
                        _make_trunk_cls_fwd,
                        owner_plugin=self.name,
                        allow_same_owner=True,
                        source=higher_patch_source(prev_source, eff_source),
                    )
                    if sym not in self._patched_symbols:
                        self._patched_symbols.append(sym)
                    patched.append(sym)

        if not patched and not already_active:
            if saw_explicit_api:
                return PatchResult(self.name, active=False, reason="explicit_api")
            reason = "esmfold_trunk_class_missing"
            if strict:
                raise RuntimeError(f"HF ESMFold plugin unavailable: {reason}")
            return PatchResult(self.name, active=False, reason=reason)

        self._active = True
        _finalize()
        if already_active:
            return PatchResult(
                self.name,
                active=True,
                reason="patched" if (patched or upgrading_source or config_changed) else "already_patched",
                patched_symbols=tuple(self._patched_symbols),
            )
        return PatchResult(self.name, active=True, reason="patched", patched_symbols=tuple(patched))

    def unpatch(self) -> PatchResult:
        with _ESM2_CACHE_LOCK:
            candidates = list(_AUTO_PATCHED_INSTANCES)
            _AUTO_PATCHED_INSTANCES.clear()
        for inst in candidates:
            if get_instance_patch_owner(inst, "forward") == "hf_esm2":
                continue
            unpatch_module(inst)
        PATCH_MANAGER.unpatch_plugin(self.name)
        with _ESM2_CACHE_LOCK:
            for inst in list(_TRUNK_GRAPH_CACHES.keys()):
                if not is_instance_method_patched(inst, "forward"):
                    _TRUNK_GRAPH_CACHES.pop(inst, None)
        for blk in list(_ORIGINAL_SUB_FORWARDS.keys()):
            if not is_instance_method_patched(blk, "forward"):
                _ORIGINAL_SUB_FORWARDS.pop(blk, None)
        self._patched_symbols.clear()
        self._active = False
        self._clear_patch_source()
        return PatchResult(self.name, active=False, reason="unpatched")


PLUGIN = register_plugin(HFEsmFoldPlugin())


def patch_hf_esmfold(*, strict: bool = False, enable_cudagraph: bool = True) -> PatchResult:
    """Install reversible zero-patch plugin for HF ``EsmForProteinFolding``."""
    return PLUGIN.patch(strict=strict, enable_cudagraph=enable_cudagraph)


def unpatch_hf_esmfold() -> PatchResult:
    """Remove HF ESMFold plugin hooks and restore original class forwards."""
    return PLUGIN.unpatch()


__all__ = [
    "Esm2EncoderSpec",
    "HFEsmFoldBlockSpec",
    "HFEsmFoldPlugin",
    "HFEsmFoldTrunkSpec",
    "accelerate_hf_esm2",
    "build_pair_mask_zero_item",
    "build_residx_zero_item",
    "detect_hf_esm2_encoder",
    "detect_hf_esmfold_block",
    "detect_hf_esmfold_trunk",
    "extract_hf_esm2_weights",
    "get_hf_esmfold_stats",
    "patch_hf_esmfold",
    "patch_module",
    "reset_hf_esmfold_stats",
    "run_esmfold_pair_stack",
    "unpatch_hf_esmfold",
    "unpatch_module",
]
